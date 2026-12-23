//! Declarative two-pass `DeviceArena` reservation (Pass 1) and scoped [`CheckpointSource`] → device
//! upload (Pass 2) shared by every model, `flash_next`, `DFlash2`, and `MTP` loader.

use std::borrow::Cow;

use bytemuck::Pod;
use xedeek_core::TensorDType;
use xedeek_hf::{
    load_linear, load_norm_f32, probe_linear_dtype, CheckpointSource, PackedLinear,
    SafetensorsLoader,
};
use xedeek_l0::{ArenaAlloc, DeviceArena, ImmediateList, L0Context};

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

/// Reserves `N` contiguous slabs in `arena` from an array of byte sizes.
pub(crate) fn reserve_many<const N: usize>(
    arena: &mut DeviceArena,
    sizes: [usize; N],
) -> Result<[ArenaAlloc; N], EngineError> {
    let mut out = [ZERO_ALLOC; N];
    for (dst, sz) in out.iter_mut().zip(sizes) {
        *dst = reserve_if(arena, sz > 0, sz)?;
    }
    Ok(out)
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

/// Reserves `N` slabs (0-byte entries yield [`DevSlice::null()`]), materializes `arena`,
/// and returns `(arena, [DevSlice; N])`.
pub(crate) fn alloc_arena_slices<const N: usize>(
    ctx: &L0Context,
    mut arena: DeviceArena,
    sizes: [usize; N],
) -> Result<(DeviceArena, [DevSlice; N]), EngineError> {
    let allocs = reserve_many(&mut arena, sizes)?;
    arena.materialize(ctx)?;
    let slices = slices_from(&arena, allocs)?;
    Ok((arena, slices))
}

/// Reserves a dynamic slice of slabs (0-byte entries yield [`DevSlice::null()`]), materializes
/// `arena`, and returns `(arena, Vec<DevSlice>)`.
pub(crate) fn alloc_arena_vec(
    ctx: &L0Context,
    mut arena: DeviceArena,
    sizes: &[usize],
) -> Result<(DeviceArena, Vec<DevSlice>), EngineError> {
    let mut allocs = Vec::with_capacity(sizes.len());
    for &sz in sizes {
        allocs.push(reserve_if(&mut arena, sz > 0, sz)?);
    }
    arena.materialize(ctx)?;
    let slices = allocs
        .into_iter()
        .map(|a| opt_slice(&arena, a))
        .collect::<Result<Vec<_>, EngineError>>()?;
    Ok((arena, slices))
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
