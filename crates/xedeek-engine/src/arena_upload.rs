//! Declarative two-pass `DeviceArena` reservation (Pass 1) and scoped [`CheckpointSource`] → device
//! upload (Pass 2) shared by every model, `flash_next`, `DFlash2`, and `MTP` loader.

use std::borrow::Cow;

use bytemuck::Pod;
use xedeek_core::TensorDType;
use xedeek_hf::{
    load_linear, load_norm_f32, probe_linear_dtype, CheckpointSource, PackedLinear,
    SafetensorsLoader,
};
use xedeek_l0::{
    ArenaAlloc, DeviceArena, ImmediateList, L0Context, L0Error, DEFAULT_ARENA_ALIGNMENT,
};

use crate::causal_target::{
    upload_bytes_arena, upload_f32_arena, with_upload_ring, DevSlice, UploadStagingRing, ZERO_ALLOC,
};
use crate::linear_dispatch::{upload_packed_linear_arena, LinearWeight, WeightQuant};
use crate::EngineError;

/// Reserves `bytes` in `arena` when `cond` is `true`, otherwise returns [`ZERO_ALLOC`].
#[inline]
pub(crate) fn reserve_if(
    arena: &mut DeviceArena,
    cond: bool,
    bytes: usize,
) -> Result<ArenaAlloc, EngineError> {
    if cond {
        Ok(arena.reserve(bytes)?)
    } else {
        Ok(ZERO_ALLOC)
    }
}

/// Resolves an optional `ArenaAlloc` into [`DevSlice::null()`] when `alloc == ZERO_ALLOC`.
#[inline]
pub(crate) fn opt_slice(arena: &DeviceArena, alloc: ArenaAlloc) -> Result<DevSlice, EngineError> {
    if alloc == ZERO_ALLOC {
        Ok(DevSlice::null())
    } else {
        Ok(DevSlice::from_alloc(arena, alloc)?)
    }
}

/// Resolves `N` optional `ArenaAlloc` handles into [`DevSlice`]s.
pub(crate) fn slices_from<const N: usize>(
    arena: &DeviceArena,
    allocs: [ArenaAlloc; N],
) -> Result<[DevSlice; N], EngineError> {
    let mut out = [DevSlice::null(); N];
    for (dst, alloc) in out.iter_mut().zip(allocs) {
        *dst = opt_slice(arena, alloc)?;
    }
    Ok(out)
}

pub(crate) fn check_packed_shape(
    key: &str,
    packed: &PackedLinear,
    rows: usize,
    cols: usize,
) -> Result<(), EngineError> {
    let got = [packed.rows(), packed.cols()];
    if got != [rows, cols] {
        return Err(EngineError::InvalidInput(format!(
            "{key}.weight expected [{rows}, {cols}], got {got:?}"
        )));
    }
    Ok(())
}

/// Output of [`run_two_pass`]: materialized `DeviceArena`, constructed loader output, and
/// tracked NVFP4 / FP16 / `Q8_0` scratch flags.
#[expect(
    clippy::struct_excessive_bools,
    reason = "independent pass-2 workspace allocation requirement flags read by model loaders"
)]
pub(crate) struct TwoPassResult<T> {
    pub(crate) arena: DeviceArena,
    pub(crate) value: T,
    pub(crate) need_qkv_planar: bool,
    pub(crate) need_nvfp4_seq: bool,
    pub(crate) need_f16_dense: bool,
    pub(crate) need_mlp_up: bool,
}

/// Runs a single declarative loader closure twice:
/// 1. Pass 1 (`Reserve`): probes metadata & reserves exact `VRAM_ARENA_ALIGN` slabs (zero weight reads).
/// 2. `arena.materialize(ctx)` allocates one contiguous VRAM arena.
/// 3. Pass 2 (`Upload`): streams weights via [`UploadStagingRing`] using the recorded `ArenaAlloc` tape.
pub(crate) fn run_two_pass<T>(
    ctx: &L0Context,
    list: &mut ImmediateList,
    mut arena: DeviceArena,
    source: Option<&CheckpointSource>,
    fp8_block: (usize, usize),
    mut build: impl FnMut(&mut WeightPass<'_>) -> Result<T, EngineError>,
) -> Result<TwoPassResult<T>, EngineError> {
    let mut tape = Vec::new();
    {
        let mut p1 = WeightPass {
            arena: &mut arena,
            source,
            fp8_block,
            prefix: String::new(),
            tape: &mut tape,
            cursor: 0,
            upload: None,
            need_qkv_planar: false,
            need_nvfp4_seq: false,
            need_f16_dense: false,
            need_mlp_up: false,
        };
        let _ = build(&mut p1)?;
    }
    arena.materialize(ctx)?;
    let (value, flags) = with_upload_ring(ctx, list, |ring, list| {
        let mut p2 = WeightPass {
            arena: &mut arena,
            source,
            fp8_block,
            prefix: String::new(),
            tape: &mut tape,
            cursor: 0,
            upload: Some((list, ring)),
            need_qkv_planar: false,
            need_nvfp4_seq: false,
            need_f16_dense: false,
            need_mlp_up: false,
        };
        let value = build(&mut p2)?;
        if p2.cursor != p2.tape.len() {
            return Err(EngineError::Runtime(format!(
                "WeightPass tape mismatch: consumed {} of {} allocations",
                p2.cursor,
                p2.tape.len()
            )));
        }
        Ok((
            value,
            (
                p2.need_qkv_planar,
                p2.need_nvfp4_seq,
                p2.need_f16_dense,
                p2.need_mlp_up,
            ),
        ))
    })?;
    Ok(TwoPassResult {
        arena,
        value,
        need_qkv_planar: flags.0,
        need_nvfp4_seq: flags.1,
        need_f16_dense: flags.2,
        need_mlp_up: flags.3,
    })
}

/// Declarative two-pass arena builder passed to [`run_two_pass`] closures.
///
/// In Pass 1 (`is_upload() == false`), every method only reserves bytes in `DeviceArena` and
/// returns zeroed placeholder slices/weights without reading tensor data. In Pass 2
/// (`is_upload() == true`), the exact same sequence pops each `ArenaAlloc` from the tape and
/// streams weights to VRAM via [`UploadStagingRing`].
#[expect(
    clippy::struct_excessive_bools,
    reason = "independent pass-1/2 workspace requirement flags set by model loaders"
)]
pub(crate) struct WeightPass<'a> {
    arena: &'a mut DeviceArena,
    source: Option<&'a CheckpointSource>,
    fp8_block: (usize, usize),
    prefix: String,
    tape: &'a mut Vec<ArenaAlloc>,
    cursor: usize,
    upload: Option<(&'a mut ImmediateList, &'a mut UploadStagingRing)>,
    pub(crate) need_qkv_planar: bool,
    pub(crate) need_nvfp4_seq: bool,
    pub(crate) need_f16_dense: bool,
    pub(crate) need_mlp_up: bool,
}

impl<'a> WeightPass<'a> {
    #[inline]
    pub(crate) const fn is_upload(&self) -> bool {
        self.upload.is_some()
    }

    #[inline]
    pub(crate) fn source(&self) -> Result<&'a CheckpointSource, EngineError> {
        self.source
            .ok_or_else(|| EngineError::Runtime("WeightPass has no CheckpointSource".into()))
    }

    #[inline]
    pub(crate) fn loader(&self) -> Result<&'a SafetensorsLoader, EngineError> {
        self.source()?.as_safetensors().ok_or_else(|| {
            EngineError::Runtime("Safetensors checkpoint required for this model family".into())
        })
    }

    #[inline]
    pub(crate) const fn fp8_block(&self) -> (usize, usize) {
        self.fp8_block
    }

    pub(crate) fn key<'k>(&self, rel: &'k str) -> Cow<'k, str> {
        if self.prefix.is_empty() {
            Cow::Borrowed(rel)
        } else {
            Cow::Owned(format!("{}.{rel}", self.prefix))
        }
    }

    /// Runs `f` with a dotted tensor key prefix (restored on exit).
    pub(crate) fn with_prefix<R>(
        &mut self,
        prefix: &str,
        f: impl FnOnce(&mut Self) -> Result<R, EngineError>,
    ) -> Result<R, EngineError> {
        let prev = std::mem::replace(&mut self.prefix, prefix.to_owned());
        let res = f(self);
        self.prefix = prev;
        res
    }

    /// Reserves `bytes` in Pass 1 or pops the matching [`ArenaAlloc`] in Pass 2.
    pub(crate) fn step_alloc(&mut self, bytes: usize) -> Result<ArenaAlloc, EngineError> {
        if self.upload.is_none() {
            let a = reserve_if(self.arena, bytes > 0, bytes)?;
            self.tape.push(a);
            Ok(a)
        } else {
            let a = *self.tape.get(self.cursor).ok_or_else(|| {
                EngineError::Runtime(format!(
                    "WeightPass tape underflow at cursor {} (len {})",
                    self.cursor,
                    self.tape.len()
                ))
            })?;
            self.cursor += 1;
            Ok(a)
        }
    }

    /// Reserves `bytes` in Pass 1 and resolves to [`DevSlice`] in Pass 2 without uploading data.
    pub(crate) fn alloc_slice(&mut self, bytes: usize) -> Result<DevSlice, EngineError> {
        let a = self.step_alloc(bytes)?;
        if self.upload.is_none() {
            Ok(DevSlice::null())
        } else {
            opt_slice(self.arena, a)
        }
    }

    /// Reserves `bytes` in Pass 1 and uploads `data` in Pass 2.
    pub(crate) fn upload_alloc(
        &mut self,
        alloc: ArenaAlloc,
        data: &[u8],
    ) -> Result<DevSlice, EngineError> {
        let dst = opt_slice(self.arena, alloc)?;
        if let Some((list, ring)) = self.upload.as_mut() {
            if alloc != ZERO_ALLOC {
                upload_bytes_arena(self.arena, list, ring, dst, data)?;
            }
        }
        Ok(dst)
    }

    /// Runs a custom Pass-2-only closure with raw `(arena, list, ring)` access.
    pub(crate) fn upload_with<R>(
        &mut self,
        f: impl FnOnce(
            &mut DeviceArena,
            &mut ImmediateList,
            &mut UploadStagingRing,
        ) -> Result<R, EngineError>,
    ) -> Result<Option<R>, EngineError> {
        if let Some((list, ring)) = self.upload.as_mut() {
            Ok(Some(f(self.arena, list, ring)?))
        } else {
            Ok(None)
        }
    }

    /// Uploads an already-resident byte slice (reserves `data.len()` in Pass 1, uploads in Pass 2).
    pub(crate) fn bytes(&mut self, data: &[u8]) -> Result<DevSlice, EngineError> {
        let a = self.step_alloc(data.len())?;
        if self.upload.is_none() {
            return Ok(DevSlice::null());
        }
        self.upload_alloc(a, data)
    }

    /// Uploads an already-resident typed [`Pod`] slice.
    pub(crate) fn slice<T: Pod>(&mut self, data: &[T]) -> Result<DevSlice, EngineError> {
        self.bytes(bytemuck::cast_slice(data))
    }

    /// Uploads an optional already-resident typed [`Pod`] slice (`None` -> [`DevSlice::null()`]).
    pub(crate) fn opt_slice<T: Pod>(
        &mut self,
        data: Option<&[T]>,
    ) -> Result<DevSlice, EngineError> {
        self.bytes(data.map_or(&[], bytemuck::cast_slice))
    }

    /// Reserves `bytes` in Pass 1; in Pass 2 calls `load()` and uploads the returned bytes.
    pub(crate) fn custom_bytes(
        &mut self,
        bytes: usize,
        load: impl FnOnce() -> Result<Vec<u8>, EngineError>,
    ) -> Result<DevSlice, EngineError> {
        let a = self.step_alloc(bytes)?;
        if self.upload.is_none() || a == ZERO_ALLOC {
            return Ok(DevSlice::null());
        }
        let data = load()?;
        self.upload_alloc(a, &data)
    }

    /// Reserves `elems * 4` bytes in Pass 1; in Pass 2 calls `load()` and uploads the `Vec<f32>`.
    pub(crate) fn custom_f32s(
        &mut self,
        elems: usize,
        load: impl FnOnce() -> Result<Vec<f32>, EngineError>,
    ) -> Result<DevSlice, EngineError> {
        let a = self.step_alloc(elems * 4)?;
        if self.upload.is_none() || a == ZERO_ALLOC {
            return Ok(DevSlice::null());
        }
        let data = load()?;
        self.upload_alloc(a, bytemuck::cast_slice(&data))
    }

    /// Reserves `elems * 4` bytes in Pass 1; in Pass 2 loads and uploads an RMSNorm weight.
    pub(crate) fn norm(
        &mut self,
        rel: &str,
        zero_centered: bool,
        elems: usize,
    ) -> Result<DevSlice, EngineError> {
        let a = self.step_alloc(elems * 4)?;
        if self.upload.is_none() || a == ZERO_ALLOC {
            return Ok(DevSlice::null());
        }
        let key = self.key(rel);
        let w = self.source()?.load_norm_f32(&key, zero_centered)?;
        self.upload_alloc(a, bytemuck::cast_slice(&w))
    }

    /// Conditional [`Self::norm`] (`cond == false` -> [`DevSlice::null()`]).
    pub(crate) fn norm_if(
        &mut self,
        cond: bool,
        rel: &str,
        zero_centered: bool,
        elems: usize,
    ) -> Result<DevSlice, EngineError> {
        self.norm(rel, zero_centered, if cond { elems } else { 0 })
    }

    /// Reserves `elems * 4` bytes in Pass 1; in Pass 2 loads and uploads an FP32 tensor.
    pub(crate) fn f32(&mut self, rel: &str, elems: usize) -> Result<DevSlice, EngineError> {
        let a = self.step_alloc(elems * 4)?;
        if self.upload.is_none() || a == ZERO_ALLOC {
            return Ok(DevSlice::null());
        }
        let key = self.key(rel);
        let (_, w) = self.source()?.load_f32(&key)?;
        let dst = DevSlice::from_alloc(self.arena, a)?;
        let (list, ring) = self.upload.as_mut().expect("upload mode");
        upload_f32_arena(self.arena, list, ring, dst, &w)?;
        Ok(dst)
    }

    /// Conditional [`Self::f32`].
    pub(crate) fn f32_if(
        &mut self,
        cond: bool,
        rel: &str,
        elems: usize,
    ) -> Result<DevSlice, EngineError> {
        self.f32(rel, if cond { elems } else { 0 })
    }

    /// Reserves `elems * 2` bytes in Pass 1; in Pass 2 loads and uploads an FP16 tensor.
    pub(crate) fn f16(&mut self, rel: &str, elems: usize) -> Result<DevSlice, EngineError> {
        let a = self.step_alloc(elems * 2)?;
        if self.upload.is_none() || a == ZERO_ALLOC {
            return Ok(DevSlice::null());
        }
        let key = self.key(rel);
        let (_, bytes) = self.source()?.load_tensor_f16_bytes(&key)?;
        self.upload_alloc(a, &bytes)
    }

    /// Conditional [`Self::f16`].
    pub(crate) fn f16_if(
        &mut self,
        cond: bool,
        rel: &str,
        elems: usize,
    ) -> Result<DevSlice, EngineError> {
        self.f16(rel, if cond { elems } else { 0 })
    }

    /// Like [`Self::f16`] but returns the host FP16 bytes in Pass 2 (empty `Vec` in Pass 1).
    pub(crate) fn f16_and_keep(
        &mut self,
        rel: &str,
        elems: usize,
    ) -> Result<(DevSlice, Vec<u8>), EngineError> {
        let a = self.step_alloc(elems * 2)?;
        if self.upload.is_none() || a == ZERO_ALLOC {
            return Ok((DevSlice::null(), Vec::new()));
        }
        let key = self.key(rel);
        let (_, bytes) = self.source()?.load_tensor_f16_bytes(&key)?;
        let ds = self.upload_alloc(a, &bytes)?;
        Ok((ds, bytes))
    }

    /// Like [`Self::f32_if`] but returns the host `Vec<f32>` in Pass 2 (`None` in Pass 1).
    pub(crate) fn f32_and_keep_if(
        &mut self,
        cond: bool,
        rel: &str,
        elems: usize,
    ) -> Result<(DevSlice, Option<Vec<f32>>), EngineError> {
        let a = self.step_alloc(if cond { elems * 4 } else { 0 })?;
        if self.upload.is_none() || a == ZERO_ALLOC {
            return Ok((DevSlice::null(), None));
        }
        let key = self.key(rel);
        let (_, v) = self.source()?.load_f32(&key)?;
        let ds = self.upload_alloc(a, bytemuck::cast_slice(&v))?;
        Ok((ds, Some(v)))
    }

    /// Uploads a [`PackedLinear`] into materialized `(aw, as_)` allocations.
    fn upload_packed_allocs(
        &mut self,
        aw: ArenaAlloc,
        as_: ArenaAlloc,
        packed: &PackedLinear,
    ) -> Result<LinearWeight, EngineError> {
        let [w, s] = slices_from(self.arena, [aw, as_])?;
        let (list, ring) = self.upload.as_mut().expect("upload mode");
        let lw = upload_packed_linear_arena(self.arena, list, ring, packed, w, s)?;
        self.need_f16_dense |= lw.quant == WeightQuant::F16;
        Ok(lw)
    }

    /// Probes dtype in Pass 1, loads and uploads a quantized linear layer in Pass 2.
    pub(crate) fn linear_probed(
        &mut self,
        rel: &str,
        fallback: TensorDType,
        rows: usize,
        cols: usize,
    ) -> Result<LinearWeight, EngineError> {
        let (aw, as_) = if self.upload.is_none() {
            let key = self.key(rel);
            let q =
                WeightQuant::from_tensor_dtype(self.source()?.probe_linear_dtype(&key, fallback)?)?;
            (
                self.step_alloc(q.qweight_bytes(rows, cols))?,
                self.step_alloc(q.scale_bytes(rows, cols))?,
            )
        } else {
            (self.step_alloc(0)?, self.step_alloc(0)?)
        };
        if self.upload.is_none() {
            return Ok(LinearWeight::default());
        }
        let key = self.key(rel);
        let packed = self.source()?.load_linear(&key, fallback, self.fp8_block)?;
        check_packed_shape(&key, &packed, rows, cols)?;
        self.upload_packed_allocs(aw, as_, &packed)
    }

    /// Reserves for an explicit [`WeightQuant`] in Pass 1 and loads via `load_linear` in Pass 2.
    pub(crate) fn linear_fixed(
        &mut self,
        rel: &str,
        quant: WeightQuant,
        fallback: TensorDType,
        rows: usize,
        cols: usize,
    ) -> Result<LinearWeight, EngineError> {
        let aw = self.step_alloc(quant.qweight_bytes(rows, cols))?;
        let as_ = self.step_alloc(quant.scale_bytes(rows, cols))?;
        if self.upload.is_none() {
            return Ok(LinearWeight::default());
        }
        let key = self.key(rel);
        let packed = self.source()?.load_linear(&key, fallback, self.fp8_block)?;
        check_packed_shape(&key, &packed, rows, cols)?;
        self.upload_packed_allocs(aw, as_, &packed)
    }

    /// Reserves for an already-loaded [`PackedLinear`] in Pass 1 and uploads it in Pass 2.
    pub(crate) fn packed(&mut self, packed: &PackedLinear) -> Result<LinearWeight, EngineError> {
        let aw = self.step_alloc(packed.qweight_bytes().len())?;
        let as_ = self.step_alloc(packed.scale_bytes().len())?;
        if self.upload.is_none() {
            return Ok(LinearWeight::default());
        }
        self.upload_packed_allocs(aw, as_, packed)
    }

    /// Reserves for an optional already-loaded [`PackedLinear`].
    pub(crate) fn opt_packed(
        &mut self,
        packed: Option<&PackedLinear>,
    ) -> Result<LinearWeight, EngineError> {
        match packed {
            Some(p) => self.packed(p),
            None => Ok(LinearWeight::default()),
        }
    }

    /// Reserves for `(quant, rows, cols)` in Pass 1; in Pass 2 calls `load()` and uploads.
    pub(crate) fn custom_packed(
        &mut self,
        quant: WeightQuant,
        rows: usize,
        cols: usize,
        load: impl FnOnce() -> Result<PackedLinear, EngineError>,
    ) -> Result<LinearWeight, EngineError> {
        let aw = self.step_alloc(quant.qweight_bytes(rows, cols))?;
        let as_ = self.step_alloc(quant.scale_bytes(rows, cols))?;
        if self.upload.is_none() {
            return Ok(LinearWeight::default());
        }
        let packed = load()?;
        self.upload_packed_allocs(aw, as_, &packed)
    }

    /// Probes dtype in Pass 1; in Pass 2 calls `load()` and uploads the returned [`PackedLinear`].
    pub(crate) fn custom_packed_probed(
        &mut self,
        rel: &str,
        fallback: TensorDType,
        rows: usize,
        cols: usize,
        load: impl FnOnce() -> Result<PackedLinear, EngineError>,
    ) -> Result<LinearWeight, EngineError> {
        let (aw, as_) = if self.upload.is_none() {
            let key = self.key(rel);
            let q =
                WeightQuant::from_tensor_dtype(self.source()?.probe_linear_dtype(&key, fallback)?)?;
            (
                self.step_alloc(q.qweight_bytes(rows, cols))?,
                self.step_alloc(q.scale_bytes(rows, cols))?,
            )
        } else {
            (self.step_alloc(0)?, self.step_alloc(0)?)
        };
        if self.upload.is_none() {
            return Ok(LinearWeight::default());
        }
        let packed = load()?;
        self.upload_packed_allocs(aw, as_, &packed)
    }

    /// Uploads raw `(qweight_bytes, scale_bytes)` directly as a [`LinearWeight`].
    pub(crate) fn raw_linear(
        &mut self,
        quant: WeightQuant,
        rows: usize,
        cols: usize,
        w_bytes: &[u8],
        s_bytes: &[u8],
    ) -> Result<LinearWeight, EngineError> {
        let w = self.bytes(w_bytes)?;
        let s = self.bytes(s_bytes)?;
        self.need_f16_dense |= quant == WeightQuant::F16;
        Ok(LinearWeight {
            quant,
            w,
            s,
            global_scale: 1.0,
            out_features: rows as i32,
            in_features: cols as i32,
        })
    }

    /// Reserves and uploads two already-loaded [`PackedLinear`]s either concatenated into one
    /// contiguous `(w, s)` slab (when `concat == true`) or as separate slabs.
    pub(crate) fn packed_concat(
        &mut self,
        first: &PackedLinear,
        second: &PackedLinear,
        concat: bool,
    ) -> Result<(DevSlice, DevSlice, LinearWeight), EngineError> {
        if !concat {
            let fw = self.bytes(first.qweight_bytes())?;
            let fs = self.bytes(first.scale_bytes())?;
            self.need_f16_dense |= first.dtype() == TensorDType::F16;
            let sec = self.packed(second)?;
            return Ok((fw, fs, sec));
        }
        let (fw_b, fs_b) = (first.qweight_bytes(), first.scale_bytes());
        let aw = self.step_alloc(fw_b.len() + second.qweight_bytes().len())?;
        let as_ = self.step_alloc(fs_b.len() + second.scale_bytes().len())?;
        if self.upload.is_none() {
            return Ok((DevSlice::null(), DevSlice::null(), LinearWeight::default()));
        }
        let fw = self.upload_alloc(aw, fw_b)?;
        let fs = self.upload_alloc(as_, fs_b)?;
        let sw = fw.offset_bytes(fw_b.len());
        let ss = fs.offset_bytes(fs_b.len());
        let (list, ring) = self.upload.as_mut().expect("upload mode");
        let sec = upload_packed_linear_arena(self.arena, list, ring, second, sw, ss)?;
        self.need_f16_dense |= first.dtype() == TensorDType::F16 || sec.quant == WeightQuant::F16;
        Ok((fw, fs, sec))
    }

    /// Uploads a [`PackedLinear`] at explicit materialized `(w, s)` slices.
    pub(crate) fn packed_at(
        &mut self,
        w: DevSlice,
        s: DevSlice,
        packed: &PackedLinear,
    ) -> Result<(WeightQuant, f32), EngineError> {
        if let Some((list, ring)) = self.upload.as_mut() {
            upload_bytes_arena(self.arena, list, ring, w, packed.qweight_bytes())?;
            upload_bytes_arena(self.arena, list, ring, s, packed.scale_bytes())?;
        }
        let quant = WeightQuant::from_tensor_dtype(packed.dtype())?;
        self.need_f16_dense |= quant == WeightQuant::F16;
        Ok((quant, packed.global_scale()))
    }
}

/// Scoped Pass-2 uploader retained for `eagle3.rs` compatibility.
pub(crate) struct ArenaUploader<'a> {
    pub(crate) arena: &'a mut DeviceArena,
    pub(crate) list: &'a mut ImmediateList,
    pub(crate) ring: &'a mut UploadStagingRing,
    pub(crate) loader: &'a SafetensorsLoader,
    pub(crate) fp8_block: (usize, usize),
}

impl<'a> ArenaUploader<'a> {
    pub(crate) fn new(
        arena: &'a mut DeviceArena,
        list: &'a mut ImmediateList,
        ring: &'a mut UploadStagingRing,
        loader: &'a SafetensorsLoader,
        fp8_block: (usize, usize),
    ) -> Self {
        Self {
            arena,
            list,
            ring,
            loader,
            fp8_block,
        }
    }

    pub(crate) fn bytes(
        &mut self,
        alloc: ArenaAlloc,
        data: &[u8],
    ) -> Result<DevSlice, EngineError> {
        let dst = opt_slice(self.arena, alloc)?;
        if alloc != ZERO_ALLOC {
            upload_bytes_arena(self.arena, self.list, self.ring, dst, data)?;
        }
        Ok(dst)
    }

    pub(crate) fn norm(
        &mut self,
        key: &str,
        zero_centered: bool,
        alloc: ArenaAlloc,
    ) -> Result<DevSlice, EngineError> {
        if alloc == ZERO_ALLOC {
            return Ok(DevSlice::null());
        }
        let w = load_norm_f32(self.loader, key, zero_centered)?;
        self.bytes(alloc, bytemuck::cast_slice(&w))
    }

    pub(crate) fn linear(
        &mut self,
        alloc: LinearAlloc,
        key: &str,
        fallback: TensorDType,
    ) -> Result<LinearWeight, EngineError> {
        let packed = load_linear(self.loader, key, fallback, self.fp8_block)?;
        let [w, s] = slices_from(self.arena, [alloc.w, alloc.s])?;
        upload_packed_linear_arena(self.arena, self.list, self.ring, &packed, w, s)
    }
}

/// Pass-1 arena reservation for a quantized [`LinearWeight`] (retained for `eagle3.rs`).
#[derive(Debug, Clone, Copy)]
pub(crate) struct LinearAlloc {
    pub(crate) w: ArenaAlloc,
    pub(crate) s: ArenaAlloc,
}

impl LinearAlloc {
    pub(crate) fn reserve(
        arena: &mut DeviceArena,
        quant: WeightQuant,
        rows: usize,
        cols: usize,
    ) -> Result<Self, EngineError> {
        Ok(Self {
            w: arena.reserve(quant.qweight_bytes(rows, cols))?,
            s: arena.reserve(quant.scale_bytes(rows, cols))?,
        })
    }

    pub(crate) fn reserve_probed(
        arena: &mut DeviceArena,
        loader: &SafetensorsLoader,
        prefix: &str,
        fallback: TensorDType,
        rows: usize,
        cols: usize,
    ) -> Result<Self, EngineError> {
        let quant = WeightQuant::from_tensor_dtype(probe_linear_dtype(loader, prefix, fallback))?;
        Self::reserve(arena, quant, rows, cols)
    }
}

// --- Declarative two-pass DeviceArena workspace layouts ---

/// Opaque Pass-1 reservation handle for one slice inside an [`ArenaPlanner`].
///
/// A `0`-byte reservation produces a null slot ([`Self::is_null`]), which resolves to
/// [`DevSlice::null()`] in Pass 2 without consuming bytes in the underlying [`DeviceArena`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SliceSlot {
    alloc: ArenaAlloc,
}

impl SliceSlot {
    /// Returns the empty `0`-byte placeholder slot.
    #[inline]
    pub(crate) const fn null() -> Self {
        Self { alloc: ZERO_ALLOC }
    }

    /// Returns `true` when this slot represents a `0`-byte skipped reservation.
    #[inline]
    #[cfg(test)]
    pub(crate) const fn is_null(self) -> bool {
        self.alloc.size == 0 && self.alloc.offset == 0 && self.alloc.slab_idx == 0
    }

    /// Returns the underlying [`ArenaAlloc`] handle recorded during Pass 1.
    #[inline]
    #[cfg(test)]
    pub(crate) const fn alloc(self) -> ArenaAlloc {
        self.alloc
    }

    /// Returns the reserved byte size (`0` for null slots).
    #[inline]
    #[cfg(test)]
    pub(crate) const fn size(self) -> usize {
        self.alloc.size
    }

    /// Returns the byte offset within the backing slab (`0` for null slots).
    #[inline]
    #[cfg(test)]
    pub(crate) const fn offset(self) -> usize {
        self.alloc.offset
    }

    /// Returns the backing slab index (`0` for null slots).
    #[inline]
    #[cfg(test)]
    pub(crate) const fn slab_idx(self) -> usize {
        self.alloc.slab_idx
    }
}

/// Pass-2 resolver mapping Pass-1 [`SliceSlot`] handles into materialized [`DevSlice`]s.
///
/// Implemented for [`DeviceArena`] and [`MaterializedArena`] in production, and for synthetic
/// offline resolvers in unit tests so full Pass-1 -> Pass-2 layouts can be verified without a GPU.
pub(crate) trait SliceResolver {
    /// Resolves `slot` into a materialized [`DevSlice`] (`DevSlice::null()` for `0`-byte slots).
    fn resolve_slot(&self, slot: SliceSlot) -> Result<DevSlice, EngineError>;
}

impl SliceResolver for DeviceArena {
    #[inline]
    fn resolve_slot(&self, slot: SliceSlot) -> Result<DevSlice, EngineError> {
        if slot.alloc == ZERO_ALLOC {
            Ok(DevSlice::null())
        } else {
            Ok(DevSlice::from_alloc(self, slot.alloc)?)
        }
    }
}

/// Pass-1 declarative [`DeviceArena`] planner.
///
/// Reserves fixed named layouts and dynamic per-layer slice groups offline (with zero Level Zero
/// driver calls), then allocates all backing slabs in a single [`Self::materialize`] call.
pub(crate) struct ArenaPlanner {
    arena: DeviceArena,
}

impl ArenaPlanner {
    /// Wraps an unmaterialized [`DeviceArena`].
    #[inline]
    pub(crate) const fn new(arena: DeviceArena) -> Self {
        Self { arena }
    }

    /// Creates a planner backed by [`DeviceArena::new()`] (`2 GiB` default slab ceiling).
    #[inline]
    pub(crate) fn default_arena() -> Self {
        Self::new(DeviceArena::new())
    }

    /// Creates a planner backed by [`DeviceArena::for_device`].
    #[inline]
    pub(crate) fn for_device(ctx: &L0Context) -> Self {
        Self::new(DeviceArena::for_device(ctx))
    }

    /// Reserves `bytes` with the arena's default `256 B` alignment (`0` yields [`SliceSlot::null`]).
    #[inline]
    pub(crate) fn reserve(&mut self, bytes: usize) -> Result<SliceSlot, EngineError> {
        self.reserve_aligned(bytes, DEFAULT_ARENA_ALIGNMENT)
    }

    /// Reserves `bytes` with `max(align, 256)` alignment (`align` must be a non-zero power of two).
    ///
    /// A `0`-byte reservation still validates `align` and yields [`SliceSlot::null`] without
    /// consuming slab bytes.
    #[inline]
    pub(crate) fn reserve_aligned(
        &mut self,
        bytes: usize,
        align: usize,
    ) -> Result<SliceSlot, EngineError> {
        if !align.is_power_of_two() {
            return Err(EngineError::L0(L0Error::InvalidArgument(format!(
                "alignment ({align}) must be a power of two"
            ))));
        }
        if bytes == 0 {
            return Ok(SliceSlot::null());
        }
        Ok(SliceSlot {
            alloc: self.arena.reserve_aligned(bytes, align)?,
        })
    }

    /// Reserves all fields of declarative layout `L` in deterministic declaration order.
    #[inline]
    pub(crate) fn reserve_layout<L: ArenaLayout>(
        &mut self,
        spec: L::Spec,
    ) -> Result<L::Plan, EngineError> {
        L::plan(self, spec)
    }

    /// Borrows the underlying [`DeviceArena`] (e.g. to inspect reserved slab sizes offline).
    #[inline]
    #[cfg(test)]
    pub(crate) const fn arena(&self) -> &DeviceArena {
        &self.arena
    }

    /// Total bytes reserved across all slabs in Pass 1.
    #[inline]
    #[cfg(test)]
    pub(crate) fn total_reserved_bytes(&self) -> usize {
        self.arena.total_reserved_bytes()
    }

    /// Number of slabs reserved in Pass 1.
    #[inline]
    #[cfg(test)]
    pub(crate) fn slab_count(&self) -> usize {
        self.arena.slab_count()
    }

    /// Pass 2: materializes all reserved slabs in GPU VRAM and returns a [`MaterializedArena`].
    #[inline]
    pub(crate) fn materialize(mut self, ctx: &L0Context) -> Result<MaterializedArena, EngineError> {
        self.arena.materialize(ctx)?;
        Ok(MaterializedArena { arena: self.arena })
    }
}

/// Pass-2 materialized [`DeviceArena`] ready to resolve Pass-1 plans into named [`DevSlice`]s.
pub(crate) struct MaterializedArena {
    arena: DeviceArena,
}

impl MaterializedArena {
    /// Resolves a Pass-1 plan `L::Plan` into its named [`DevSlice`] layout `L`.
    #[inline]
    pub(crate) fn resolve_layout<L: ArenaLayout>(&self, plan: L::Plan) -> Result<L, EngineError> {
        L::resolve(plan, self)
    }

    /// Resolves a `Vec` of Pass-1 plans (e.g. per-layer KV or recurrent states) into `Vec<L>`.
    pub(crate) fn resolve_vec<L: ArenaLayout>(
        &self,
        plans: Vec<L::Plan>,
    ) -> Result<Vec<L>, EngineError> {
        plans.into_iter().map(|p| L::resolve(p, self)).collect()
    }

    /// Consumes the wrapper and returns the owning materialized [`DeviceArena`].
    #[inline]
    pub(crate) fn into_arena(self) -> DeviceArena {
        self.arena
    }
}

impl SliceResolver for MaterializedArena {
    #[inline]
    fn resolve_slot(&self, slot: SliceSlot) -> Result<DevSlice, EngineError> {
        self.arena.resolve_slot(slot)
    }
}

/// Declarative two-pass arena layout binding named byte sizes (`Spec`), Pass-1 reservation
/// tokens (`Plan`), and Pass-2 materialized [`DevSlice`] fields (`Self`).
pub(crate) trait ArenaLayout: Sized {
    /// Named byte-size specification consumed in Pass 1 (intentionally omits `Default` so
    /// every field must be explicitly sized at compile time).
    type Spec;
    /// Named Pass-1 [`SliceSlot`] reservation plan.
    type Plan: Copy;

    /// Pass 1: reserves every field in `planner` in deterministic declaration order.
    fn plan(planner: &mut ArenaPlanner, spec: Self::Spec) -> Result<Self::Plan, EngineError>;

    /// Pass 2: resolves every [`SliceSlot`] in `plan` into its matching [`DevSlice`] field.
    fn resolve(plan: Self::Plan, resolver: &impl SliceResolver) -> Result<Self, EngineError>;

    /// Convenience one-shot helper for standalone single-layout arenas: plans `spec`,
    /// materializes `arena` on `ctx`, and returns `(arena, Self)`.
    fn allocate(
        ctx: &L0Context,
        arena: DeviceArena,
        spec: Self::Spec,
    ) -> Result<(DeviceArena, Self), EngineError> {
        let mut planner = ArenaPlanner::new(arena);
        let plan = Self::plan(&mut planner, spec)?;
        let materialized = planner.materialize(ctx)?;
        let slices = materialized.resolve_layout::<Self>(plan)?;
        Ok((materialized.into_arena(), slices))
    }
}

/// Offline test-only introspection for verifying field sizing, alignment, and non-overlap.
#[cfg(test)]
pub(crate) trait InspectPlan {
    /// Returns every `(field_name, SliceSlot)` pair in exact declaration / reservation order.
    fn named_slots(&self) -> Vec<(&'static str, SliceSlot)>;
}

/// Declares a type-safe two-pass [`DeviceArena`] workspace/state layout.
///
/// Generates three named structs sharing the exact same field list:
/// - `$slices`: Pass-2 materialized struct where every field is a [`DevSlice`].
/// - `$spec`: Pass-1 byte-size struct where every field is a `usize` (no `Default` impl, so
///   omitting any field is a compile error).
/// - `$plan`: Pass-1 reservation struct where every field is a [`SliceSlot`].
///
/// Fields are reserved in exact declaration order using `256 B` default alignment, or an explicit
/// power-of-two alignment via `field @ align(N)`. Zero-byte entries produce null [`SliceSlot`]s
/// that resolve to [`DevSlice::null()`].
macro_rules! define_arena_workspace {
    (@reserve $planner:ident, $bytes:expr) => {
        $planner.reserve($bytes)?
    };
    (@reserve $planner:ident, $bytes:expr, $align:expr) => {
        $planner.reserve_aligned($bytes, $align)?
    };
    (
        $(#[$meta:meta])*
        $vis:vis struct $slices:ident {
            spec: $spec:ident,
            plan: $plan:ident,
            fields: {
                $(
                    $(#[$fmeta:meta])*
                    $field:ident $(@ align($align:expr))?
                ),+ $(,)?
            }
        }
    ) => {
        $(#[$meta])*
        #[derive(Debug, Clone, Copy)]
        $vis struct $slices {
            $(
                $(#[$fmeta])*
                $vis $field: $crate::causal_target::DevSlice,
            )+
        }

        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        $vis struct $spec {
            $(
                $vis $field: usize,
            )+
        }

        #[derive(Debug, Clone, Copy, PartialEq, Eq)]
        $vis struct $plan {
            $(
                $vis $field: $crate::workspace_layout::SliceSlot,
            )+
        }

        impl $crate::workspace_layout::ArenaLayout for $slices {
            type Spec = $spec;
            type Plan = $plan;

            fn plan(
                planner: &mut $crate::workspace_layout::ArenaPlanner,
                spec: Self::Spec,
            ) -> Result<Self::Plan, $crate::EngineError> {
                Ok($plan {
                    $(
                        $field: $crate::workspace_layout::define_arena_workspace!(
                            @reserve planner, spec.$field $(, $align)?
                        ),
                    )+
                })
            }

            fn resolve(
                plan: Self::Plan,
                resolver: &impl $crate::workspace_layout::SliceResolver,
            ) -> Result<Self, $crate::EngineError> {
                Ok(Self {
                    $(
                        $field: resolver.resolve_slot(plan.$field)?,
                    )+
                })
            }
        }

        #[cfg(test)]
        impl $crate::workspace_layout::InspectPlan for $plan {
            fn named_slots(&self) -> Vec<(&'static str, $crate::workspace_layout::SliceSlot)> {
                vec![
                    $(
                        (stringify!($field), self.$field),
                    )+
                ]
            }
        }
    };
}

pub(crate) use define_arena_workspace;

#[cfg(test)]
pub(crate) mod test_support {
    use std::collections::BTreeMap;

    use xedeek_l0::{L0Error, DEFAULT_ARENA_ALIGNMENT};

    use super::{ArenaPlanner, InspectPlan, SliceResolver, SliceSlot};
    use crate::causal_target::DevSlice;
    use crate::EngineError;

    /// Synthetic offline [`SliceResolver`] assigning deterministic non-overlapping GPU base
    /// addresses (`0x1000_0000` stride per slab) so Pass-2 resolution can be tested without L0.
    pub(crate) struct SyntheticResolver {
        slab_bases: Vec<u64>,
        slab_limit: usize,
    }

    impl SyntheticResolver {
        pub(crate) fn for_planner(planner: &ArenaPlanner, slab_limit: usize) -> Self {
            let count = planner.slab_count();
            let slab_bases = (0..count)
                .map(|i| 0x1_0000_0000u64 + (i as u64) * 0x1_0000_0000u64)
                .collect();
            Self {
                slab_bases,
                slab_limit,
            }
        }
    }

    impl SliceResolver for SyntheticResolver {
        fn resolve_slot(&self, slot: SliceSlot) -> Result<DevSlice, EngineError> {
            if slot.is_null() {
                return Ok(DevSlice::null());
            }
            let base = *self.slab_bases.get(slot.slab_idx()).ok_or_else(|| {
                EngineError::L0(L0Error::InvalidArgument(format!(
                    "slab_idx {} out of range ({})",
                    slot.slab_idx(),
                    self.slab_bases.len()
                )))
            })?;
            let end = slot.offset().checked_add(slot.size()).ok_or_else(|| {
                EngineError::L0(L0Error::InvalidArgument("arena offset overflow".into()))
            })?;
            if end > self.slab_limit {
                return Err(EngineError::L0(L0Error::InvalidArgument(format!(
                    "slice [{}, {end}) exceeds slab limit {}",
                    slot.offset(),
                    self.slab_limit
                ))));
            }
            Ok(DevSlice {
                addr: base + (slot.offset() as u64),
                alloc: slot.alloc(),
                inner_off: 0,
                arena_id: None,
            })
        }
    }

    /// Asserts that all slots in `named_slots`:
    /// 1. Match `expected_sizes` in exact order,
    /// 2. Use null slots for `0`-byte entries and non-null `256 B`-aligned slots for non-zero entries,
    /// 3. Never overlap within any backing slab.
    pub(crate) fn assert_slots_well_formed(
        named_slots: &[(&'static str, SliceSlot)],
        expected_sizes: &[usize],
    ) {
        assert_eq!(
            named_slots.len(),
            expected_sizes.len(),
            "slot count mismatch"
        );
        let mut by_slab: BTreeMap<usize, Vec<(&'static str, usize, usize)>> = BTreeMap::new();
        for (&(name, slot), &expected) in named_slots.iter().zip(expected_sizes.iter()) {
            assert_eq!(slot.size(), expected, "field `{name}` size mismatch");
            if expected == 0 {
                assert!(slot.is_null(), "0-byte field `{name}` must be null");
            } else {
                assert!(!slot.is_null(), "non-zero field `{name}` must not be null");
                assert_eq!(
                    slot.offset() % DEFAULT_ARENA_ALIGNMENT,
                    0,
                    "field `{name}` offset {} is not {DEFAULT_ARENA_ALIGNMENT}B aligned",
                    slot.offset()
                );
                let aligned_end =
                    slot.offset() + expected.next_multiple_of(DEFAULT_ARENA_ALIGNMENT);
                by_slab.entry(slot.slab_idx()).or_default().push((
                    name,
                    slot.offset(),
                    aligned_end,
                ));
            }
        }
        for (slab_idx, mut spans) in by_slab {
            spans.sort_by_key(|&(_, start, _)| start);
            for pair in spans.windows(2) {
                let (n0, _s0, e0) = pair[0];
                let (n1, s1, _e1) = pair[1];
                assert!(
                    e0 <= s1,
                    "slab {slab_idx}: field `{n0}` end ({e0}) overlaps `{n1}` start ({s1})"
                );
            }
        }
    }

    /// Convenience wrapper checking an [`InspectPlan`] against `expected_sizes`.
    pub(crate) fn assert_plan_well_formed(plan: &impl InspectPlan, expected_sizes: &[usize]) {
        assert_slots_well_formed(&plan.named_slots(), expected_sizes);
    }
}

#[cfg(test)]
mod tests {
    use xedeek_l0::{DeviceArena, DEFAULT_ARENA_ALIGNMENT, DEFAULT_MAX_SLAB_BYTES};

    use super::test_support::{
        assert_plan_well_formed, assert_slots_well_formed, SyntheticResolver,
    };
    use super::{ArenaLayout, ArenaPlanner, InspectPlan, SliceResolver, SliceSlot};
    use crate::causal_target::ZERO_ALLOC;

    define_arena_workspace! {
        /// Sample workspace with default alignment, optional zero-byte field, and custom alignment.
        pub(crate) struct SampleSlices {
            spec: SampleSpec,
            plan: SamplePlan,
            fields: {
                d_first,
                d_optional,
                d_aligned @ align(4096),
                d_tail,
            }
        }
    }

    define_arena_workspace! {
        /// Sample per-layer dynamic group.
        pub(crate) struct LayerPairSlices {
            spec: LayerPairSpec,
            plan: LayerPairPlan,
            fields: {
                k_buf,
                v_buf,
            }
        }
    }

    #[test]
    fn declarative_layout_alignment_non_overlap_and_null_handling() {
        let mut planner = ArenaPlanner::default_arena();
        let spec = SampleSpec {
            d_first: 100, // rounds to 256
            d_optional: 0,
            d_aligned: 512, // aligned to 4096
            d_tail: 17,     // rounds to 256
        };
        let plan = planner.reserve_layout::<SampleSlices>(spec).unwrap();

        assert_plan_well_formed(&plan, &[100, 0, 512, 17]);
        assert_eq!(plan.d_first.offset(), 0);
        assert!(plan.d_optional.is_null());
        assert_eq!(plan.d_aligned.offset(), 4096);
        assert_eq!(plan.d_aligned.offset() % 4096, 0);
        assert_eq!(plan.d_tail.offset(), 4096 + 512);
        assert_eq!(
            planner.total_reserved_bytes(),
            4096 + 512 + DEFAULT_ARENA_ALIGNMENT
        );

        let resolver = SyntheticResolver::for_planner(&planner, DEFAULT_MAX_SLAB_BYTES);
        let slices = SampleSlices::resolve(plan, &resolver).unwrap();
        assert_eq!(slices.d_first.addr, 0x1_0000_0000);
        assert_eq!(slices.d_optional.addr, 0);
        assert_eq!(slices.d_optional.alloc, ZERO_ALLOC);
        assert_eq!(slices.d_aligned.addr, 0x1_0000_0000 + 4096);
        assert_eq!(slices.d_tail.addr, 0x1_0000_0000 + 4096 + 512);
    }

    #[test]
    fn matches_legacy_reserve_many_byte_for_byte() {
        define_arena_workspace! {
            pub(crate) struct LegacyParitySlices {
                spec: LegacyParitySpec,
                plan: LegacyParityPlan,
                fields: {
                    a,
                    b,
                    c,
                    d,
                    e,
                }
            }
        }
        let sizes = [1024, 0, 333, 65_536, 48];
        let mut legacy_arena = DeviceArena::new();
        let legacy_allocs = sizes.map(|sz| {
            if sz > 0 {
                legacy_arena.reserve(sz).unwrap()
            } else {
                ZERO_ALLOC
            }
        });

        let mut planner = ArenaPlanner::default_arena();
        let plan = planner
            .reserve_layout::<LegacyParitySlices>(LegacyParitySpec {
                a: sizes[0],
                b: sizes[1],
                c: sizes[2],
                d: sizes[3],
                e: sizes[4],
            })
            .unwrap();

        assert_eq!(
            planner.total_reserved_bytes(),
            legacy_arena.total_reserved_bytes()
        );
        assert_eq!(planner.slab_count(), legacy_arena.slab_count());
        let slots = plan.named_slots();
        for ((_, slot), expected_alloc) in slots.iter().zip(legacy_allocs.iter()) {
            assert_eq!(slot.alloc(), *expected_alloc);
        }

        let resolver = SyntheticResolver::for_planner(&planner, DEFAULT_MAX_SLAB_BYTES);
        let resolved = LegacyParitySlices::resolve(plan, &resolver).unwrap();
        assert_ne!(resolved.a.addr, 0);
        assert_eq!(resolved.b.addr, 0);
        assert_eq!(resolved.b.alloc, ZERO_ALLOC);
        assert!(resolved.c.addr > resolved.a.addr);
        assert!(resolved.d.addr > resolved.c.addr);
        assert!(resolved.e.addr > resolved.d.addr);
    }

    #[test]
    fn multi_slab_packing_and_dynamic_groups_never_overlap() {
        // Small 4 KiB slab ceiling forces reservations across multiple slabs.
        let arena = DeviceArena::with_max_slab_bytes(4096).unwrap();
        let mut planner = ArenaPlanner::new(arena);

        let fixed_plan = planner
            .reserve_layout::<SampleSlices>(SampleSpec {
                d_first: 2048,
                d_optional: 0,
                d_aligned: 4096, // forces new slab
                d_tail: 1024,    // forces third slab
            })
            .unwrap();

        let mut layer_plans = Vec::new();
        for _ in 0..3 {
            layer_plans.push(
                planner
                    .reserve_layout::<LayerPairSlices>(LayerPairSpec {
                        k_buf: 1536,
                        v_buf: 1536,
                    })
                    .unwrap(),
            );
        }

        assert!(planner.slab_count() >= 4);

        let mut all_slots = fixed_plan.named_slots();
        let mut expected = vec![2048, 0, 4096, 1024];
        for lp in &layer_plans {
            all_slots.extend(lp.named_slots());
            expected.extend_from_slice(&[1536, 1536]);
        }
        assert_slots_well_formed(&all_slots, &expected);

        let resolver = SyntheticResolver::for_planner(&planner, 4096);
        let fixed = SampleSlices::resolve(fixed_plan, &resolver).unwrap();
        assert_ne!(fixed.d_first.addr, fixed.d_aligned.addr);
        assert_eq!(fixed.d_optional.addr, 0);
        for lp in layer_plans {
            let pair = LayerPairSlices::resolve(lp, &resolver).unwrap();
            assert_ne!(pair.k_buf.addr, 0);
            assert_ne!(pair.v_buf.addr, 0);
            assert_ne!(pair.k_buf.addr, pair.v_buf.addr);
        }
    }

    #[test]
    fn error_handling_invalid_alignment_overflow_and_unmaterialized_resolve() {
        let mut planner = ArenaPlanner::default_arena();
        assert!(planner.reserve_aligned(256, 0).is_err());
        assert!(planner.reserve_aligned(256, 300).is_err());
        assert!(planner.reserve_aligned(0, 300).is_err());
        assert!(planner.reserve_aligned(0, 4096).unwrap().is_null());

        let tiny = DeviceArena::with_max_slab_bytes(1024).unwrap();
        let mut tiny_planner = ArenaPlanner::new(tiny);
        assert!(tiny_planner.reserve(2048).is_err());

        // Resolving a non-null slot against an unmaterialized DeviceArena must error,
        // while resolving a null slot always yields DevSlice::null().
        let slot = tiny_planner.reserve(256).unwrap();
        assert!(tiny_planner.arena().resolve_slot(slot).is_err());
        assert_eq!(
            tiny_planner
                .arena()
                .resolve_slot(SliceSlot::null())
                .unwrap()
                .addr,
            0
        );
    }
}
