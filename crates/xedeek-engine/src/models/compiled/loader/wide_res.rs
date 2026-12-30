//! Streaming two-pass Safetensors loader for WideResidual (`NemoChonk`) models with parallel
//! `BF16 -> Q8_0` / `W4A16_G128` repacking, bounded CPU/PCIe pipeline overlap,
//! `MemoryClass::L3ResidentState` arena, auto-sized native `MXFP4_G32` hot VRAM pool, and
//! zero-dequant host RAM cold store.

use bytemuck::cast_slice;
use xedeek_core::arch::{ChannelMixerSpec, LayerPlan, TensorNamingSpec, TokenMixerSpec};
use xedeek_core::model_registry::WeightPrecision;
use xedeek_core::quant::q8::{quantize_q8_group_into_tile, Q8G128Spec};
use xedeek_core::quant::w4a16::{quantize_w4a16_group_into_tile, W4A16G128Spec};
use xedeek_core::{MemoryClass, ModelConfig, NemoChonkFfnKind, NemoChonkMixerKind, TensorDType};
use xedeek_gpu::{DeviceArena, ImmediateList, KernelUnit, DEFAULT_ARENA_ALIGNMENT};
use xedeek_model_io::{
    load_conv1d_tap_major_f32, load_fused_qkv_q8_padded_k, load_nemochonk_mxfp4_experts_layer,
    pack_f32_linear, CheckpointSource, PackedLinear, PackedNemoChonkMxfp4Experts,
    SafetensorsLoader,
};

use crate::arena_upload::{check_packed_shape, run_two_pass, ArenaPlanner, WeightPass};
use crate::causal_target::{DevSlice, ExpertQuant};
use crate::kv::nvme_cache::NVME_STAGE_CAP_BYTES;
use crate::linear_dispatch::{LinearWeight, WeightQuant};
use crate::model_loader::load_embed_and_lm_head;
use crate::moe::{
    alloc_hot_experts, upload_expert_planes, HotExpertSlices, MoeActivation, MoeExecConfig,
    MoeExecMode, MoeExecutor, OwnedLayerExperts,
};
use crate::policy::hot_order::{init_eplb_residency, seed_layer_hot_order, PersistedHotOrder};
use crate::policy::{ExpertResidencyConfig, ExpertResidencyTracker};
use crate::spec_driver::MtpAdaptiveKController;
use crate::EngineError;

use super::super::budget::plan_wide_res_vram_budget;
use super::super::wide_prefix::nemochonk_nvme_fingerprint;
use super::super::{
    args, compiled_ws_spec_wide_res, ChannelMixerWeights, CompiledKvStore, CompiledLayerWeights,
    CompiledWsSlices, DenseMlpWeights, DsaLayerWeights, EmbeddedMtpState, GdpLayerWeights,
    LatentMoeWeights, MtpDeviceWeights, NemoChonkDims, TokenMixerWeights, WideResConn,
    NEMOCHONK_MTP_MAX_K,
};
use super::{BackendParts, LoadCtx};

pub(super) const WIDE_RES_KERNEL_UNITS: &[KernelUnit] = &[
    KernelUnit::GatedDeltanet,
    KernelUnit::GqaRope,
    KernelUnit::NormsRope,
    KernelUnit::EmbedSample,
    KernelUnit::MoeW4a16,
    KernelUnit::Mxfp4,
    KernelUnit::NemoChonk,
];

pub(super) const WIDE_RES_W4A16_KERNEL_UNITS: &[KernelUnit] = &[
    KernelUnit::GatedDeltanet,
    KernelUnit::GqaRope,
    KernelUnit::NormsRope,
    KernelUnit::EmbedSample,
    KernelUnit::W4a16Gemv,
    KernelUnit::MoeW4a16,
    KernelUnit::Mxfp4,
    KernelUnit::NemoChonk,
];

const COLD_LOAD_PIPELINE_DEPTH: usize = 2;

/// Model-agnostic semantic sensitivity role governing mixed-precision projection quantization.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ProjectionSensitivityRole {
    /// Large feed-forward, attention QKV/O, GDP QKV/O, and shared-expert matmuls.
    LargeMatmul,
    /// Sensitive recurrent/bottleneck/draft projections (`gdp.w_dbg`, MoE `down_proj`/`up_proj`,
    /// MTP `linear_e`/`linear_h`): compressed in `W4`, kept `Q8_0` in `W4Conservative` and `Q8`/`Auto`.
    SensitiveGating,
    /// Always kept `Q8_0` (DSA Lightning Indexer projections).
    Indexer,
}

/// Single-source-of-truth quantization policy for every WideResidual dense projection.
#[inline]
pub(crate) const fn dense_proj_quant(
    precision: WeightPrecision,
    role: ProjectionSensitivityRole,
    rows: usize,
    cols: usize,
) -> WeightQuant {
    let want_w4 = matches!(
        (precision, role),
        (
            WeightPrecision::W4,
            ProjectionSensitivityRole::LargeMatmul | ProjectionSensitivityRole::SensitiveGating
        ) | (
            WeightPrecision::W4Conservative,
            ProjectionSensitivityRole::LargeMatmul
        )
    );
    if want_w4 && rows > 0 && cols > 0 && rows.is_multiple_of(16) && cols.is_multiple_of(128) {
        WeightQuant::W4A16G128
    } else {
        WeightQuant::Q8G128
    }
}

/// Formats the truthful effective weight precision label for WideResidual (`NemoChonk`) models.
#[must_use]
pub(crate) fn format_wide_res_weight_precision(precision: WeightPrecision) -> String {
    match precision {
        WeightPrecision::Auto => "auto [online RTN: BF16 -> Q8_0]".into(),
        WeightPrecision::Q8 => "q8 [online RTN: BF16 -> Q8_0]".into(),
        WeightPrecision::W4 => "w4 [online RTN: BF16 -> W4A16_G128]".into(),
        WeightPrecision::W4Conservative => {
            "w4-conservative [online RTN: BF16 -> W4A16_G128 (conservative)]".into()
        }
        WeightPrecision::Native => "native".into(),
    }
}

#[inline]
const fn quant_to_dtype(q: WeightQuant) -> TensorDType {
    match q {
        WeightQuant::W4A16G128 => TensorDType::W4A16G128,
        _ => TensorDType::Q8_0,
    }
}

#[must_use]
pub(crate) fn cold_load_worker_count() -> usize {
    let t = xedeek_sys::detect_cpu_topology();
    t.physical_cores.min(t.cpu_order.len().max(1)).max(1)
}

#[inline]
const fn align_up(n: usize) -> usize {
    n.next_multiple_of(DEFAULT_ARENA_ALIGNMENT)
}

#[inline]
const fn lin_aligned_bytes(q: WeightQuant, r: usize, c: usize) -> usize {
    align_up(q.qweight_bytes(r, c)) + align_up(q.scale_bytes(r, c))
}

#[inline]
fn resolve_part_row<'a>(
    parts: &'a [(&'a [u8], usize)],
    mut row: usize,
) -> Option<(&'a [u8], usize)> {
    for &(bytes, rows) in parts {
        if row < rows {
            return Some((bytes, row));
        }
        row -= rows;
    }
    None
}

fn pack_bf16_parts_g128_parallel(
    parts: &[(&[u8], usize)],
    (src_stride, col_off, cols, out_rows, pad_k, workers): (
        usize,
        usize,
        usize,
        usize,
        usize,
        usize,
    ),
    pack_per_u32: usize,
    quantize_group: fn(&[f32], &mut [u32], &mut [u16], usize, usize),
) -> Result<(Vec<u32>, Vec<u16>), EngineError> {
    const TILE_N: usize = 16;
    const GROUP_SIZE: usize = 128;
    let bad = |m: &str| EngineError::InvalidInput(m.into());
    if out_rows == 0
        || !out_rows.is_multiple_of(TILE_N)
        || pad_k == 0
        || !pad_k.is_multiple_of(GROUP_SIZE)
        || cols > pad_k
        || col_off.checked_add(cols).is_none_or(|e| e > src_stride)
    {
        return Err(bad("G128 BF16 invalid shape"));
    }
    let mut src_rows = 0usize;
    for &(bytes, rows) in parts {
        if rows.checked_mul(src_stride).and_then(|n| n.checked_mul(2)) != Some(bytes.len()) {
            return Err(bad("G128 BF16 part len mismatch"));
        }
        src_rows = src_rows
            .checked_add(rows)
            .ok_or_else(|| bad("G128 BF16 row overflow"))?;
    }
    if src_rows > out_rows {
        return Err(bad("G128 BF16 rows > out_rows"));
    }
    let subs_per_group = GROUP_SIZE / pack_per_u32;
    let (n_tiles, n_kg) = (out_rows / TILE_N, pad_k / GROUP_SIZE);
    let (qw_t, sc_t) = (n_kg * subs_per_group * TILE_N, n_kg * TILE_N);
    let (mut qw, mut sc) = (
        vec![0u32; out_rows * pad_k / pack_per_u32],
        vec![0u16; out_rows * n_kg],
    );
    let pack = |t0: usize, qwc: &mut [u32], scc: &mut [u16]| {
        let mut grp = [0.0f32; GROUP_SIZE];
        for (i, (qt, st)) in qwc
            .chunks_exact_mut(qw_t)
            .zip(scc.chunks_exact_mut(sc_t))
            .enumerate()
        {
            for lane in 0..TILE_N {
                let res = resolve_part_row(parts, (t0 + i) * TILE_N + lane);
                for kg in 0..n_kg {
                    let k0 = kg * GROUP_SIZE;
                    let active = cols.saturating_sub(k0).min(GROUP_SIZE);
                    if res.is_none() || active < GROUP_SIZE {
                        grp.fill(0.0);
                    }
                    if let Some((bytes, row)) = res.filter(|_| active > 0) {
                        let base = row * src_stride + col_off + k0;
                        for (dst, &b) in grp[..active]
                            .iter_mut()
                            .zip(&bytes.as_chunks::<2>().0[base..base + active])
                        {
                            *dst = half::bf16::from_le_bytes(b).to_f32();
                        }
                    }
                    quantize_group(&grp, qt, st, kg, lane);
                }
            }
        }
    };
    let eff = if n_tiles < 4 || workers <= 1 {
        1
    } else {
        workers.min(n_tiles / 2).max(1)
    };
    if eff == 1 {
        pack(0, &mut qw, &mut sc);
    } else {
        let tpw = n_tiles.div_ceil(eff);
        std::thread::scope(|s| {
            for (wi, (qc, scc)) in qw
                .chunks_mut(tpw * qw_t)
                .zip(sc.chunks_mut(tpw * sc_t))
                .enumerate()
            {
                s.spawn(move || pack(wi * tpw, qc, scc));
            }
        });
    }
    Ok((qw, sc))
}

/// Quantizes and packs vertically concatenated row-major BF16 slices into canonical `Q8_0`
/// group-128 tiled `(qweight, scales)` bit-identically to `quantize_pack_q8_g128`.
pub(crate) fn pack_bf16_parts_q8_parallel(
    parts: &[(&[u8], usize)],
    src_stride: usize,
    col_off: usize,
    cols: usize,
    out_rows: usize,
    pad_k: usize,
    workers: usize,
) -> Result<(Vec<u32>, Vec<u16>), EngineError> {
    pack_bf16_parts_g128_parallel(
        parts,
        (src_stride, col_off, cols, out_rows, pad_k, workers),
        Q8G128Spec::PACK_PER_U32,
        quantize_q8_group_into_tile,
    )
}

/// Quantizes and packs vertically concatenated row-major BF16 slices into canonical `W4A16_G128`
/// tiled `(qweight, scales)` bit-identically to `quantize_pack_w4a16_g128`.
pub(crate) fn pack_bf16_parts_w4a16_parallel(
    parts: &[(&[u8], usize)],
    src_stride: usize,
    col_off: usize,
    cols: usize,
    out_rows: usize,
    pad_k: usize,
    workers: usize,
) -> Result<(Vec<u32>, Vec<u16>), EngineError> {
    pack_bf16_parts_g128_parallel(
        parts,
        (src_stride, col_off, cols, out_rows, pad_k, workers),
        W4A16G128Spec::PACK_PER_U32,
        quantize_w4a16_group_into_tile,
    )
}

/// Bounded producer-consumer pipeline overlapping CPU packing with sequential PCIe H2D upload.
pub(crate) fn run_bounded_pipeline<I, O, E>(
    items: I,
    depth: usize,
    prepare: impl Fn(I::Item) -> Result<O, E> + Sync,
    mut consume: impl FnMut(O) -> Result<(), E>,
) -> Result<(), E>
where
    I: IntoIterator + Send,
    I::Item: Send,
    O: Send,
    E: Send,
{
    std::thread::scope(|scope| {
        let (tx, rx) = std::sync::mpsc::sync_channel::<Result<O, E>>(depth.max(1));
        let prep = &prepare;
        scope.spawn(move || {
            for item in items {
                let res = prep(item);
                let err = res.is_err();
                if tx.send(res).is_err() || err {
                    break;
                }
            }
        });
        let res = (|| {
            while let Ok(msg) = rx.recv() {
                consume(msg?)?;
            }
            Ok(())
        })();
        drop(rx);
        res
    })
}

fn bf16_2d(ld: &SafetensorsLoader, key: &str) -> Result<Option<(usize, usize)>, EngineError> {
    if !ld.has(key) {
        return Ok(None);
    }
    let (_, _, info) = ld.tensor_info(key)?;
    Ok((info.dtype == "BF16" && info.shape.len() == 2).then(|| (info.shape[0], info.shape[1])))
}

fn pack_bf16_lin(
    dt: TensorDType,
    parts: &[(&[u8], usize)],
    (stride, col_off, cols, rows, pad_k, w): (usize, usize, usize, usize, usize, usize),
) -> Result<PackedLinear, EngineError> {
    if dt == TensorDType::W4A16G128 {
        let (qw, sc) =
            pack_bf16_parts_w4a16_parallel(parts, stride, col_off, cols, rows, pad_k, w)?;
        Ok(args!(PackedLinear::W4a16; rows: rows, cols: pad_k, qw: qw, sc: sc))
    } else {
        let (qw, sc) = pack_bf16_parts_q8_parallel(parts, stride, col_off, cols, rows, pad_k, w)?;
        Ok(args!(PackedLinear::Q8; rows: rows, cols: pad_k, qw: qw, sc: sc))
    }
}

fn load_lin(
    src: &CheckpointSource,
    ld: &SafetensorsLoader,
    key: &str,
    dt: TensorDType,
    (r, c, w): (usize, usize, usize),
) -> Result<PackedLinear, EngineError> {
    let wk = format!("{key}.weight");
    let side = ld.has(&format!("{key}.weight_scale_inv")) || ld.has(&format!("{key}.qweight"));
    if !side && bf16_2d(ld, &wk)? == Some((r, c)) {
        let (_, raw) = ld.load_raw_bytes(&wk)?;
        return pack_bf16_lin(dt, &[(&raw, r)], (c, 0, c, r, c, w));
    }
    let pk = src.load_linear(key, dt, (1, 1))?;
    check_packed_shape(key, &pk, r, c)?;
    Ok(pk)
}

fn load_fused_qkv_fallback(
    ld: &SafetensorsLoader,
    ks: [&str; 3],
    pad_k: usize,
    dt: TensorDType,
) -> Result<PackedLinear, EngineError> {
    if dt == TensorDType::Q8_0 {
        return Ok(load_fused_qkv_q8_padded_k(ld, ks[0], ks[1], ks[2], pad_k)?);
    }
    let mut loaded = Vec::with_capacity(3);
    let mut total_rows = 0usize;
    for k in ks {
        let (shape, data) = ld.load_f32(&format!("{k}.weight"))?;
        if shape.len() != 2 || shape[1] > pad_k {
            return Err(EngineError::InvalidInput(format!("{k}.weight bad shape")));
        }
        total_rows += shape[0];
        loaded.push((shape[0], shape[1], data));
    }
    let mut buf = vec![0.0f32; total_rows * pad_k];
    let mut row_off = 0usize;
    for (rows, cols, data) in loaded {
        for r in 0..rows {
            buf[(row_off + r) * pad_k..(row_off + r) * pad_k + cols]
                .copy_from_slice(&data[r * cols..(r + 1) * cols]);
        }
        row_off += rows;
    }
    Ok(pack_f32_linear(&buf, total_rows, pad_k, dt)?)
}

fn load_fused_qkv(
    ld: &SafetensorsLoader,
    ks: [&str; 3],
    pad_k: usize,
    dt: TensorDType,
    w: usize,
) -> Result<PackedLinear, EngineError> {
    let [qk, kk, vk] = ks.map(|k| format!("{k}.weight"));
    let (q, k, v) = (bf16_2d(ld, &qk)?, bf16_2d(ld, &kk)?, bf16_2d(ld, &vk)?);
    let Some(((qr, qc), (kr, kc), (vr, vc))) = q.zip(k).zip(v).map(|((a, b), c)| (a, b, c)) else {
        return load_fused_qkv_fallback(ld, ks, pad_k, dt);
    };
    if qc != kc || qc != vc {
        return load_fused_qkv_fallback(ld, ks, pad_k, dt);
    }
    let (r0, r1, r2) = std::thread::scope(|s| {
        let jq = s.spawn(|| ld.load_raw_bytes(&qk));
        let jk = s.spawn(|| ld.load_raw_bytes(&kk));
        let vr_res = ld.load_raw_bytes(&vk);
        (
            jq.join().expect("q read"),
            jk.join().expect("k read"),
            vr_res,
        )
    });
    let ((_, qb), (_, kb), (_, vb)) = (r0?, r1?, r2?);
    pack_bf16_lin(
        dt,
        &[(&qb, qr), (&kb, kr), (&vb, vr)],
        (qc, 0, qc, qr + kr + vr, pad_k, w),
    )
}

fn load_idx_w_proj(
    ld: &SafetensorsLoader,
    pfx: &str,
    piw: usize,
    dim: usize,
    w: usize,
) -> Result<PackedLinear, EngineError> {
    let key = format!("{pfx}.indexer.weights_proj.weight");
    if let Some((r, _)) = bf16_2d(ld, &key)?.filter(|&(r, c)| c == dim && r <= piw) {
        let (_, raw) = ld.load_raw_bytes(&key)?;
        return pack_bf16_lin(TensorDType::Q8_0, &[(&raw, r)], (dim, 0, dim, piw, dim, w));
    }
    let (_, raw) = ld.load_f32(&key)?;
    let mut pad = vec![0.0f32; piw * dim];
    if raw.len() > pad.len() {
        return Err(EngineError::Runtime(format!("{key} len overflow")));
    }
    pad[..raw.len()].copy_from_slice(&raw);
    Ok(pack_f32_linear(&pad, piw, dim, TensorDType::Q8_0)?)
}

fn load_mtp_pair(
    ld: &SafetensorsLoader,
    dim: usize,
    dt: TensorDType,
    w: usize,
) -> Result<[PackedLinear; 2], EngineError> {
    let key = "mtp_linear.weight";
    if bf16_2d(ld, key)? == Some((dim, 2 * dim)) {
        let (_, raw) = ld.load_raw_bytes(key)?;
        return Ok([
            pack_bf16_lin(dt, &[(&raw, dim)], (2 * dim, 0, dim, dim, dim, w))?,
            pack_bf16_lin(dt, &[(&raw, dim)], (2 * dim, dim, dim, dim, dim, w))?,
        ]);
    }
    let (_, full) = ld.load_f32(key)?;
    if full.len() != 2 * dim * dim {
        return Err(EngineError::Runtime(format!("{key} len mismatch")));
    }
    let split = |off: usize| -> Result<PackedLinear, EngineError> {
        let mut half = vec![0.0f32; dim * dim];
        for r in 0..dim {
            half[r * dim..(r + 1) * dim]
                .copy_from_slice(&full[r * 2 * dim + off..r * 2 * dim + off + dim]);
        }
        Ok(pack_f32_linear(&half, dim, dim, dt)?)
    };
    Ok([split(0)?, split(dim)?])
}

#[inline]
fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn load_wide_vec(
    ld: &SafetensorsLoader,
    key: &str,
    f: impl Fn(f32) -> f32,
) -> Result<Vec<u8>, EngineError> {
    let (_, v) = ld.load_f32(key)?;
    if v.len() != 3 {
        return Err(EngineError::Runtime(format!("{key} len != 3")));
    }
    Ok(cast_slice(&[f(v[0]), f(v[1]), f(v[2])]).to_vec())
}

fn load_fused_gdp_conv(ld: &SafetensorsLoader, pfx: &str) -> Result<Vec<u8>, EngineError> {
    let (kq, cq, qt) = load_conv1d_tap_major_f32(ld, &format!("{pfx}.q_conv1d.weight"))?;
    let (kk, ck, kt) = load_conv1d_tap_major_f32(ld, &format!("{pfx}.k_conv1d.weight"))?;
    let (kv, cv, vt) = load_conv1d_tap_major_f32(ld, &format!("{pfx}.v_conv1d.weight"))?;
    if (kq, kk, kv) != (4, 4, 4) {
        return Err(EngineError::Runtime(format!("{pfx} expected conv_k=4")));
    }
    let tot = cq + ck + cv;
    let mut out = vec![0.0f32; 4 * tot];
    for t in 0..4 {
        let d = &mut out[t * tot..(t + 1) * tot];
        d[..cq].copy_from_slice(&qt[t * cq..(t + 1) * cq]);
        d[cq..cq + ck].copy_from_slice(&kt[t * ck..(t + 1) * ck]);
        d[cq + ck..].copy_from_slice(&vt[t * cv..(t + 1) * cv]);
    }
    Ok(cast_slice(&out).to_vec())
}

#[derive(Default)]
struct StageData {
    bufs: Vec<Vec<u8>>,
    packed: Vec<PackedLinear>,
    ex: Option<PackedNemoChonkMxfp4Experts>,
}

/// Single-source-of-truth visitor driving Pass-1 sizing, Producer parallel packing, and Pass-2 H2D upload.
enum StageIo<'a, 'b> {
    Prep {
        src: &'a CheckpointSource,
        ld: &'a SafetensorsLoader,
        w: usize,
        weight_precision: WeightPrecision,
        out: StageData,
    },
    Pass {
        p: &'a mut WeightPass<'b>,
        weight_precision: WeightPrecision,
        data: Option<(StageData, usize, usize)>,
    },
}

impl StageIo<'_, '_> {
    #[inline]
    const fn weight_precision(&self) -> WeightPrecision {
        match *self {
            Self::Prep {
                weight_precision, ..
            }
            | Self::Pass {
                weight_precision, ..
            } => weight_precision,
        }
    }

    fn buf(
        &mut self,
        len: usize,
        load: impl FnOnce(&CheckpointSource, &SafetensorsLoader) -> Result<Vec<u8>, EngineError>,
    ) -> Result<DevSlice, EngineError> {
        match self {
            Self::Prep { src, ld, out, .. } => {
                if len > 0 {
                    out.bufs.push(load(src, ld)?);
                }
                Ok(DevSlice::null())
            }
            Self::Pass { p, data, .. } => {
                let a = p.step_alloc(len)?;
                let Some((d, bi, _)) = data.as_mut().filter(|_| len > 0) else {
                    return Ok(DevSlice::null());
                };
                let b = &d.bufs[*bi];
                *bi += 1;
                p.upload_alloc(a, b)
            }
        }
    }

    fn last_buf_idx(&self) -> usize {
        match self {
            Self::Pass {
                data: Some((_, bi, _)),
                ..
            } => bi.saturating_sub(1),
            _ => 0,
        }
    }

    fn norm(&mut self, key: &str, elems: usize) -> Result<DevSlice, EngineError> {
        self.buf(elems * 4, |src, _| {
            Ok(cast_slice(&src.load_norm_f32(key, false)?).to_vec())
        })
    }

    fn wide_vec(&mut self, key: &str, f: impl Fn(f32) -> f32) -> Result<DevSlice, EngineError> {
        self.buf(12, |_, ld| load_wide_vec(ld, key, f))
    }

    fn emit_lin(
        p: &mut WeightPass<'_>,
        quant: WeightQuant,
        r: usize,
        c: usize,
        pk: Option<&PackedLinear>,
    ) -> Result<LinearWeight, EngineError> {
        let (aw, as_) = (
            p.step_alloc(quant.qweight_bytes(r, c))?,
            p.step_alloc(quant.scale_bytes(r, c))?,
        );
        let Some(pk) = pk else {
            return Ok(LinearWeight::default());
        };
        Ok(
            args!(LinearWeight; quant: WeightQuant::from_tensor_dtype(pk.dtype())?,
            w: p.upload_alloc(aw, pk.qweight_bytes())?, s: p.upload_alloc(as_, pk.scale_bytes())?,
            global_scale: pk.global_scale(), out_features: pk.rows() as i32, in_features: pk.cols() as i32),
        )
    }

    fn lin(
        &mut self,
        role: ProjectionSensitivityRole,
        r: usize,
        c: usize,
        load: impl FnOnce(
            &CheckpointSource,
            &SafetensorsLoader,
            TensorDType,
            usize,
        ) -> Result<PackedLinear, EngineError>,
    ) -> Result<LinearWeight, EngineError> {
        let quant = dense_proj_quant(self.weight_precision(), role, r, c);
        match self {
            Self::Prep {
                src, ld, w, out, ..
            } => {
                out.packed.push(load(src, ld, quant_to_dtype(quant), *w)?);
                Ok(LinearWeight::default())
            }
            Self::Pass { p, data, .. } => {
                let pk = data.as_mut().map(|(d, _, li)| {
                    let cur = *li;
                    *li += 1;
                    &d.packed[cur]
                });
                Self::emit_lin(p, quant, r, c, pk)
            }
        }
    }

    fn proj(
        &mut self,
        role: ProjectionSensitivityRole,
        key: &str,
        r: usize,
        c: usize,
    ) -> Result<LinearWeight, EngineError> {
        self.lin(role, r, c, |src, ld, dt, w| {
            load_lin(src, ld, key, dt, (r, c, w))
        })
    }

    fn qkv(
        &mut self,
        role: ProjectionSensitivityRole,
        ks: [&str; 3],
        r: usize,
        c: usize,
    ) -> Result<LinearWeight, EngineError> {
        self.lin(role, r, c, |_, ld, dt, w| load_fused_qkv(ld, ks, c, dt, w))
    }

    fn mtp_pair(&mut self, dim: usize) -> Result<[LinearWeight; 2], EngineError> {
        let quant = dense_proj_quant(
            self.weight_precision(),
            ProjectionSensitivityRole::SensitiveGating,
            dim,
            dim,
        );
        match self {
            Self::Prep { ld, w, out, .. } => {
                out.packed
                    .extend(load_mtp_pair(ld, dim, quant_to_dtype(quant), *w)?);
                Ok([LinearWeight::default(); 2])
            }
            Self::Pass { p, data, .. } => {
                let mut next = || {
                    let pk = data.as_mut().map(|(d, _, li)| {
                        *li += 1;
                        &d.packed[*li - 1]
                    });
                    Self::emit_lin(p, quant, dim, dim, pk)
                };
                Ok([next()?, next()?])
            }
        }
    }

    fn experts(
        &mut self,
        pfx: &str,
        d: &NemoChonkDims,
        (moe_idx, hot_cap, rw_idx, rb_idx): (Option<usize>, usize, usize, Option<usize>),
        res: Option<&mut ExpertResidencyTracker>,
        persisted: Option<&PersistedHotOrder>,
        cold_dst: Option<&mut Option<OwnedLayerExperts>>,
    ) -> Result<HotExpertSlices, EngineError> {
        let (lens, eq) = (
            d.expert_lens(),
            (ExpertQuant::Mxfp4G32, ExpertQuant::Mxfp4G32),
        );
        match self {
            Self::Prep { ld, out, .. } => {
                out.ex = Some(load_nemochonk_mxfp4_experts_layer(
                    ld,
                    pfx,
                    d.num_experts,
                    d.moe_inter,
                    d.latent,
                )?);
                Ok(HotExpertSlices::default())
            }
            Self::Pass { p, data, .. } => {
                let hot_alloc = alloc_hot_experts(p, hot_cap, lens, eq)?;
                let Some((sd, ..)) = data.as_mut() else {
                    return Ok(HotExpertSlices::default());
                };
                let ex = sd
                    .ex
                    .take()
                    .ok_or_else(|| EngineError::Runtime("missing MXFP4".into()))?;
                if hot_cap > 0 {
                    let (mi, r) = (
                        moe_idx.ok_or_else(|| EngineError::Runtime("missing moe_idx".into()))?,
                        res.ok_or_else(|| EngineError::Runtime("missing residency".into()))?,
                    );
                    if hot_cap == d.num_experts {
                        r.init_hot_order(
                            mi as u32,
                            &(0..d.num_experts as u32).collect::<Vec<_>>(),
                        )?;
                    } else {
                        let rb = rb_idx.map(|i| cast_slice::<u8, f32>(&sd.bufs[i]));
                        seed_layer_hot_order(
                            r,
                            mi,
                            d.num_experts,
                            d.dim,
                            &sd.bufs[rw_idx],
                            rb,
                            persisted,
                        )?;
                    }
                    let owners = r.slot_owner(mi as u32)?;
                    let pl = [
                        cast_slice(&ex.w1_qw),
                        &ex.w1_sc,
                        cast_slice(&ex.w2_qw),
                        &ex.w2_sc,
                    ];
                    p.upload_with(|a, l, rt| {
                        upload_expert_planes(
                            a,
                            l,
                            rt,
                            &hot_alloc,
                            pl,
                            lens,
                            Some(owners),
                            d.num_experts,
                        )
                    })?;
                }
                if let Some(dst) = cold_dst {
                    *dst = Some(OwnedLayerExperts::from_mxfp4(
                        ex.w1_qw, ex.w1_sc, ex.w2_qw, ex.w2_sc,
                    ));
                }
                Ok(if hot_cap > 0 {
                    hot_alloc
                } else {
                    HotExpertSlices::default()
                })
            }
        }
    }
}

fn visit_conn(io: &mut StageIo<'_, '_>, pfx: &str, max_f: f32) -> Result<WideResConn, EngineError> {
    let read_w = io.wide_vec(&format!("{pfx}.reader.read_logit"), sigmoid)?;
    let write_w = io.wide_vec(&format!("{pfx}.writer.write_logit"), |x| 2.0 * sigmoid(x))?;
    let ret_w = io.wide_vec(&format!("{pfx}.writer.discount.retention_logit"), |x| {
        1.0 - max_f / (1.0 + x.exp())
    })?;
    Ok(args!(WideResConn; read_w: read_w, write_w: write_w, ret_w: ret_w))
}

fn visit_gdp(
    io: &mut StageIo<'_, '_>,
    p: &str,
    d: &NemoChonkDims,
) -> Result<GdpLayerWeights, EngineError> {
    let k = |s| format!("{p}.{s}");
    let wqkv = io.qkv(
        ProjectionSensitivityRole::LargeMatmul,
        [&k("wq"), &k("wk"), &k("wv")],
        d.gdp_heads * 704,
        d.dim,
    )?;
    let w_dbg = io.qkv(
        ProjectionSensitivityRole::SensitiveGating,
        [&k("w_decay"), &k("w_beta"), &k("wo_gate")],
        d.gdp_heads * 68,
        d.dim,
    )?;
    let qkv_conv_w = io.buf(4 * d.gdp_heads * 704 * 4, |_, ld| {
        load_fused_gdp_conv(ld, p)
    })?;
    let a_log = io.buf(d.gdp_heads * 4, |src, _| {
        Ok(cast_slice(&src.load_f32(&k("decay.A_log"))?.1).to_vec())
    })?;
    let dt_bias = io.buf(d.gdp_heads * 4, |src, _| {
        Ok(cast_slice(&src.load_f32(&k("decay.dt_bias"))?.1).to_vec())
    })?;
    let o_norm = io.norm(&k("o_norm.weight"), d.gdp_heads * 64)?;
    let wo = io.proj(
        ProjectionSensitivityRole::LargeMatmul,
        &k("wo"),
        d.dim,
        d.gdp_heads * 64,
    )?;
    Ok(
        args!(GdpLayerWeights; wqkv: wqkv, w_dbg: w_dbg, qkv_conv_w: qkv_conv_w, a_log: a_log, dt_bias: dt_bias, o_norm: o_norm, wo: wo),
    )
}

fn visit_dsa(
    io: &mut StageIo<'_, '_>,
    p: &str,
    d: &NemoChonkDims,
) -> Result<DsaLayerWeights, EngineError> {
    let (qd, piw, k) = (
        d.n_heads * d.head_dim,
        d.idx_heads.next_multiple_of(16),
        |s| format!("{p}.{s}"),
    );
    let wqkv = io.qkv(
        ProjectionSensitivityRole::LargeMatmul,
        [&k("wq"), &k("wk"), &k("wv")],
        qd + 2 * d.head_dim,
        d.dim,
    )?;
    let wo = io.proj(ProjectionSensitivityRole::LargeMatmul, &k("wo"), d.dim, qd)?;
    let idx_q_norm_w = io.norm(&k("indexer.q_input_norm.weight"), d.dim)?;
    let idx_q_norm_b = io.norm(&k("indexer.q_input_norm.bias"), d.dim)?;
    let idx_k_norm_w = io.norm(&k("indexer.k_norm.weight"), d.idx_dim)?;
    let idx_k_norm_b = io.norm(&k("indexer.k_norm.bias"), d.idx_dim)?;
    let idx_wq_b = io.proj(
        ProjectionSensitivityRole::Indexer,
        &k("indexer.wq_b"),
        d.idx_heads * d.idx_dim,
        d.dim,
    )?;
    let idx_wk = io.proj(
        ProjectionSensitivityRole::Indexer,
        &k("indexer.wk"),
        d.idx_dim,
        d.dim,
    )?;
    let idx_weights_proj = io.lin(
        ProjectionSensitivityRole::Indexer,
        piw,
        d.dim,
        |_, ld, _, w| load_idx_w_proj(ld, p, piw, d.dim, w),
    )?;
    Ok(
        args!(DsaLayerWeights; wqkv: wqkv, wo: wo, idx_q_norm_w: idx_q_norm_w, idx_q_norm_b: idx_q_norm_b,
        idx_k_norm_w: idx_k_norm_w, idx_k_norm_b: idx_k_norm_b, idx_wq_b: idx_wq_b, idx_wk: idx_wk, idx_weights_proj: idx_weights_proj),
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "single-source Latent MoE visitor"
)]
fn visit_moe(
    io: &mut StageIo<'_, '_>,
    ld: &SafetensorsLoader,
    p: &str,
    d: &NemoChonkDims,
    (wide_r, moe_idx, hot_cap): (bool, Option<usize>, usize),
    res: Option<&mut ExpertResidencyTracker>,
    persisted: Option<&PersistedHotOrder>,
    cold_dst: Option<&mut Option<OwnedLayerExperts>>,
) -> Result<LatentMoeWeights, EngineError> {
    let k = |s| format!("{p}.{s}");
    let shortcut_read_w = if wide_r {
        io.wide_vec(&k("shortcut_moe_reader.read_logit"), sigmoid)?
    } else {
        DevSlice::null()
    };
    let shortcut_norm = io.norm(&k("shortcut_moe_pre_norm.weight"), d.dim)?;
    let router_w = io.buf(d.num_experts * d.dim * 2, |src, _| {
        Ok(src.load_tensor_f16_bytes(&k("gate.weight"))?.1)
    })?;
    let (rw_idx, bk) = (io.last_buf_idx(), k("router_biases"));
    let has_b = ld.has(&bk);
    let router_bias = io.buf(usize::from(has_b) * d.num_experts * 4, |src, _| {
        Ok(cast_slice(&src.load_f32(&bk)?.1).to_vec())
    })?;
    let rb_idx = has_b.then(|| io.last_buf_idx());
    let down_proj = io.proj(
        ProjectionSensitivityRole::SensitiveGating,
        &k("routed_expert_down_proj"),
        d.latent,
        d.dim,
    )?;
    let expert_norm = io.norm(&k("routed_expert_norm.weight"), d.latent)?;
    let up_proj = io.proj(
        ProjectionSensitivityRole::SensitiveGating,
        &k("routed_expert_up_proj"),
        d.dim,
        d.latent,
    )?;
    let shared_w1 = io.proj(
        ProjectionSensitivityRole::LargeMatmul,
        &k("shared_experts.w1"),
        d.moe_inter,
        d.dim,
    )?;
    let shared_w2 = io.proj(
        ProjectionSensitivityRole::LargeMatmul,
        &k("shared_experts.w2"),
        d.dim,
        d.moe_inter,
    )?;
    let hot = io.experts(
        p,
        d,
        (moe_idx, hot_cap, rw_idx, rb_idx),
        res,
        persisted,
        cold_dst,
    )?;
    Ok(
        args!(LatentMoeWeights; moe_layer_idx: moe_idx, shortcut_read_w: shortcut_read_w, shortcut_norm: shortcut_norm,
        router_w: router_w, router_bias: router_bias, down_proj: down_proj, expert_norm: expert_norm,
        up_proj: up_proj, shared_w1: shared_w1, shared_w2: shared_w2, hot: hot),
    )
}

fn visit_block(
    io: &mut StageIo<'_, '_>,
    ld: &SafetensorsLoader,
    (cfg, layer, d): (&ModelConfig, &LayerPlan, &NemoChonkDims),
    (moe_idx, hot_cap): (Option<usize>, usize),
    res: Option<&mut ExpertResidencyTracker>,
    persisted: Option<&PersistedHotOrder>,
    cold_dst: Option<&mut Option<OwnedLayerExperts>>,
) -> Result<([DevSlice; 2], [WideResConn; 2], CompiledLayerWeights), EngineError> {
    let blk = cfg.nemochonk.blocks[layer.layer_idx as usize];
    let (mp, fp) = (
        format!("layers.{}", blk.mixer_sublayer),
        format!("layers.{}", blk.ffn_sublayer),
    );
    let attn_conn = visit_conn(
        io,
        &format!("{mp}.attention_connection"),
        d.wide_residual_max_forget,
    )?;
    let attn_norm = io.norm(&format!("{mp}.attention_norm.weight"), d.dim)?;
    let ap = format!("{mp}.attention");
    let token_mixer = match layer.token_mixer {
        TokenMixerSpec::Gdp { .. } => TokenMixerWeights::Gdp(visit_gdp(io, &ap, d)?),
        TokenMixerSpec::Gqa { .. } => TokenMixerWeights::Dsa(visit_dsa(io, &ap, d)?),
        ref o => {
            return Err(EngineError::InvalidInput(format!(
                "unsupported mixer {o:?}"
            )))
        }
    };
    let (ffn_conn, ffn_norm, channel_mixer) =
        if matches!(layer.channel_mixer, ChannelMixerSpec::None) {
            (
                WideResConn::default(),
                DevSlice::null(),
                ChannelMixerWeights::None,
            )
        } else {
            let fc = visit_conn(
                io,
                &format!("{fp}.ffn_connection"),
                d.wide_residual_max_forget,
            )?;
            let fnm = io.norm(&format!("{fp}.ffn_norm.weight"), d.dim)?;
            let cm = match layer.channel_mixer {
                ChannelMixerSpec::DenseMlp { .. } => {
                    ChannelMixerWeights::Dense(DenseMlpWeights::Relu2 {
                        w1: io.proj(
                            ProjectionSensitivityRole::LargeMatmul,
                            &format!("{fp}.ffn.ffn.w1"),
                            d.dense_inter,
                            d.dim,
                        )?,
                        w2: io.proj(
                            ProjectionSensitivityRole::LargeMatmul,
                            &format!("{fp}.ffn.ffn.w2"),
                            d.dim,
                            d.dense_inter,
                        )?,
                    })
                }
                ChannelMixerSpec::SparseMoe { .. } => ChannelMixerWeights::LatentMoe(visit_moe(
                    io,
                    ld,
                    &fp,
                    d,
                    (true, moe_idx, hot_cap),
                    res,
                    persisted,
                    cold_dst,
                )?),
                ChannelMixerSpec::None => unreachable!(),
            };
            (fc, fnm, cm)
        };
    Ok((
        [attn_norm, ffn_norm],
        [attn_conn, ffn_conn],
        args!(CompiledLayerWeights; token_mixer: token_mixer, channel_mixer: channel_mixer),
    ))
}

fn visit_mtp(
    io: &mut StageIo<'_, '_>,
    ld: &SafetensorsLoader,
    d: &NemoChonkDims,
    cold_dst: Option<&mut Option<OwnedLayerExperts>>,
) -> Result<MtpDeviceWeights, EngineError> {
    let (norm_e, norm_h) = (
        io.norm("mtp_norm_e.weight", d.dim)?,
        io.norm("mtp_norm_h.weight", d.dim)?,
    );
    let [linear_e, linear_h] = io.mtp_pair(d.dim)?;
    let out_norm = io.norm("mtp_norm.weight", d.dim)?;
    let attn_norm = io.norm("mtp_layers.0.attention_norm.weight", d.dim)?;
    let dsa = visit_dsa(io, "mtp_layers.0.attention", d)?;
    let ffn_norm = io.norm("mtp_layers.0.ffn_norm.weight", d.dim)?;
    let moe = visit_moe(
        io,
        ld,
        "mtp_layers.0",
        d,
        (false, None, 0),
        None,
        None,
        cold_dst,
    )?;
    Ok(
        args!(MtpDeviceWeights; norm_e: norm_e, norm_h: norm_h, linear_e: linear_e, linear_h: linear_h,
        out_norm: out_norm, attn_norm: attn_norm, dsa: dsa, ffn_norm: ffn_norm, moe: moe),
    )
}

/// Computes exact dense weight VRAM footprint for auto-sizing `hot_cap`.
pub(crate) fn estimate_dense_bytes(
    cfg: &ModelConfig,
    d: &NemoChonkDims,
    weight_precision: WeightPrecision,
) -> usize {
    use ProjectionSensitivityRole::{Indexer, LargeMatmul, SensitiveGating};
    let (a, dim, qd) = (align_up, d.dim, d.n_heads * d.head_dim);
    let q = |role: ProjectionSensitivityRole, r: usize, c: usize| {
        lin_aligned_bytes(dense_proj_quant(weight_precision, role, r, c), r, c)
    };
    let dsa = q(LargeMatmul, qd + 2 * d.head_dim, dim)
        + q(LargeMatmul, dim, qd)
        + 2 * a(dim * 4)
        + 2 * a(d.idx_dim * 4)
        + q(Indexer, d.idx_heads * d.idx_dim, dim)
        + q(Indexer, d.idx_dim, dim)
        + q(Indexer, d.idx_heads.next_multiple_of(16), dim);
    let moe = a(d.num_experts * dim * 2)
        + a(d.num_experts * 4)
        + q(SensitiveGating, d.latent, dim)
        + a(d.latent * 4)
        + q(SensitiveGating, dim, d.latent)
        + q(LargeMatmul, d.moe_inter, dim)
        + q(LargeMatmul, dim, d.moe_inter);
    let gdp = q(LargeMatmul, d.gdp_heads * 704, dim)
        + q(SensitiveGating, d.gdp_heads * 68, dim)
        + a(4 * d.gdp_heads * 704 * 4)
        + 2 * a(d.gdp_heads * 4)
        + a(d.gdp_heads * 64 * 4)
        + q(LargeMatmul, dim, d.gdp_heads * 64);
    let mut tot = a(12) + a(dim * 4);
    for &blk in cfg.nemochonk.blocks.iter().take(d.num_blocks) {
        tot += 3 * a(12)
            + a(dim * 4)
            + match blk.mixer {
                NemoChonkMixerKind::Gdp => gdp,
                NemoChonkMixerKind::Dsa => dsa,
            };
        tot += match blk.ffn {
            NemoChonkFfnKind::None => 0,
            NemoChonkFfnKind::Dense => {
                3 * a(12)
                    + a(dim * 4)
                    + q(LargeMatmul, d.dense_inter, dim)
                    + q(LargeMatmul, dim, d.dense_inter)
            }
            NemoChonkFfnKind::Moe => 4 * a(12) + 2 * a(dim * 4) + moe,
        };
    }
    tot + usize::from(d.has_mtp) * (6 * a(dim * 4) + 2 * q(SensitiveGating, dim, dim) + dsa + moe)
}

#[derive(Clone, Copy)]
enum StageKind {
    Tail,
    Block(usize, Option<usize>),
    Mtp,
}

enum StageOut {
    Tail(DevSlice, DevSlice),
    Block([DevSlice; 2], [WideResConn; 2], CompiledLayerWeights),
    Mtp(MtpDeviceWeights),
}

type WideVisitMut<'a> = (
    Option<&'a mut ExpertResidencyTracker>,
    Option<&'a PersistedHotOrder>,
    Option<&'a mut [Option<OwnedLayerExperts>]>,
    Option<&'a mut Option<OwnedLayerExperts>>,
);

fn visit_stage(
    st: StageKind,
    io: &mut StageIo<'_, '_>,
    (ld, lc, d, hot_cap): (&SafetensorsLoader, &LoadCtx<'_>, &NemoChonkDims, usize),
    (res, persisted, cold_opts, mtp_cold): WideVisitMut<'_>,
) -> Result<StageOut, EngineError> {
    match st {
        StageKind::Tail => Ok(StageOut::Tail(
            io.wide_vec("wide_residual_readout.read_logit", sigmoid)?,
            io.norm("norm.weight", d.dim)?,
        )),
        StageKind::Block(i, m_idx) => {
            let cold = cold_opts.and_then(|v| m_idx.map(|c| &mut v[c]));
            let (ns, cs, lw) = visit_block(
                io,
                ld,
                (lc.cfg, &lc.plan.layers[i], d),
                (m_idx, hot_cap),
                res,
                persisted,
                cold,
            )?;
            Ok(StageOut::Block(ns, cs, lw))
        }
        StageKind::Mtp => Ok(StageOut::Mtp(visit_mtp(io, ld, d, mtp_cold)?)),
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "unified two-pass pipelined WideResidual loader"
)]
pub(super) fn load_wide_res_parts(
    lc: &LoadCtx<'_>,
    list: &mut ImmediateList,
    state_bytes: usize,
    has_mtp: bool,
    fp_str: &str,
) -> Result<BackendParts, EngineError> {
    let ld = lc
        .src
        .as_safetensors()
        .ok_or_else(|| EngineError::Runtime("WideResidual requires Safetensors".into()))?;
    let dims = NemoChonkDims::from_config_with_kv(
        lc.cfg,
        lc.max_ctx,
        lc.chunk_m,
        has_mtp,
        lc.opts.kv_quant,
    );
    let spill_root = lc
        .opts
        .kv_cache_dir
        .clone()
        .unwrap_or_else(std::env::temp_dir);
    let dsa_kv = super::super::ops::dsa::alloc_dsa_tiered_kv_device(
        lc.cfg,
        dims.total_dsa_layers(),
        (lc.ctx, list),
        (lc.max_ctx, &spill_root),
        lc.opts,
    )?;
    let naming = TensorNamingSpec {
        embed_key: "tok_embeddings.weight".into(),
        lm_head_key: Some("output.weight".into()),
        ..Default::default()
    };
    let lm_b = if has_mtp { NEMOCHONK_MTP_MAX_K + 1 } else { 1 };
    let (embed, lm_head) = load_embed_and_lm_head(
        lc.src,
        lc.ctx,
        list,
        Some(&naming),
        TensorDType::Q8_0,
        (1, 1),
        lc.cfg,
        lm_b,
    )?;
    let mut ws_p = ArenaPlanner::default_arena();
    let _ = ws_p.reserve_layout::<CompiledWsSlices>(compiled_ws_spec_wide_res(
        lc.cfg, lc.max_ctx, lc.chunk_m, has_mtp,
    ))?;
    let weight_precision = lc.opts.weight_precision;
    let dense_bytes = estimate_dense_bytes(lc.cfg, &dims, weight_precision);
    let fixed_vram = lm_head.vram_bytes()
        + dsa_kv.vram_bytes()
        + (state_bytes + ws_p.total_reserved_bytes() + dense_bytes + 128 * 1024 * 1024) as u64;
    if let Ok(b) = super::super::budget::plan_nemochonk_memory_budget(
        lc.cfg,
        lc.max_ctx,
        lc.chunk_m,
        has_mtp,
        lc.opts.kv_quant,
        lc.opts.qsa_nvme_threshold_tokens,
        lc.opts.qsa_cold_window_pages,
    ) {
        tracing::info!(
            max_ctx = b.max_ctx,
            dsa_layers = b.total_dsa_layers,
            vram_cap_tokens = b.vram_kv_cap_tokens,
            dsa_vram_mib = format_args!("{:.1}", b.vram_dsa_total_bytes() as f64 / 1_048_576.0),
            state_ws_vram_mib =
                format_args!("{:.1}", b.vram_state_and_ws_bytes() as f64 / 1_048_576.0),
            host_usm_kv_mib = format_args!("{:.1}", b.host_usm_kv_bytes as f64 / 1_048_576.0),
            nvme_cold_kv_mib = format_args!("{:.1}", b.nvme_cold_kv_bytes as f64 / 1_048_576.0),
            "WideResidual DSA tiered Q8_0 KV budget planned"
        );
    }
    let (vram_cap_bytes, hot_cap) = plan_wide_res_vram_budget(
        lc.ctx.device_info().total_vram_bytes,
        fixed_vram,
        (dims.num_moe * dims.expert_lens().total_bytes()) as u64,
        dims.num_experts,
        lc.opts,
    );
    let effective_weight_precision = format_wide_res_weight_precision(weight_precision);
    tracing::info!(
        weight_precision = %effective_weight_precision,
        dense_mib = dense_bytes / (1024 * 1024),
        hot_cap,
        num_experts = dims.num_experts,
        vram_cap_mib = vram_cap_bytes / (1024 * 1024),
        "planned WideResidual dense mixed-precision VRAM budget"
    );
    let hot_dir = lc
        .opts
        .hot_order_cache_dir
        .as_deref()
        .or(lc.opts.kv_cache_dir.as_deref());
    let (hot_order_path, persisted, mut residency) = init_eplb_residency(
        hot_dir.filter(|_| dims.num_moe > 0 && hot_cap > 0 && hot_cap < dims.num_experts),
        fp_str,
        dims.num_moe,
        dims.num_experts,
        super::super::pod!(ExpertResidencyConfig; num_layers = dims.num_moe.max(1) as u32, num_experts = dims.num_experts as u32, hot_capacity = hot_cap as u32),
    )?;
    let mut tasks = Vec::with_capacity(lc.plan.layers.len() + 2);
    tasks.push(StageKind::Tail);
    let mut mi = 0usize;
    for (i, l) in lc.plan.layers.iter().enumerate() {
        let m = matches!(l.channel_mixer, ChannelMixerSpec::SparseMoe { .. }).then(|| {
            mi += 1;
            mi - 1
        });
        tasks.push(StageKind::Block(i, m));
    }
    if has_mtp {
        tasks.push(StageKind::Mtp);
    }
    let (mut cold_opts, mut mtp_cold): (Vec<Option<OwnedLayerExperts>>, Option<OwnedLayerExperts>) =
        ((0..dims.num_moe).map(|_| None).collect(), None);
    // Keep dual-phase prefill+decode weights L3-cacheable (`PAT=0 WB + 2 MiB`) for prefill broadcast.
    let (workers, arena) = (
        cold_load_worker_count(),
        DeviceArena::new_with_class(MemoryClass::L3ResidentState),
    );
    let tp = run_two_pass(lc.ctx, list, arena, Some(lc.src), (1, 1), |p| {
        let nl = lc.plan.layers.len();
        let (mut rw, mut fnm, mut mtp_w) = (DevSlice::null(), DevSlice::null(), None);
        let (mut nw, mut conns, mut layers) = (
            Vec::with_capacity(nl * 2 + 1),
            Vec::with_capacity(nl),
            Vec::with_capacity(nl),
        );
        let mut emit = |st: StageKind,
                        p: &mut WeightPass<'_>,
                        data: Option<StageData>|
         -> Result<(), EngineError> {
            let mut io = StageIo::Pass {
                p,
                weight_precision,
                data: data.map(|d| (d, 0, 0)),
            };
            match visit_stage(
                st,
                &mut io,
                (ld, lc, &dims, hot_cap),
                (
                    Some(&mut residency),
                    persisted.as_ref(),
                    Some(&mut cold_opts),
                    Some(&mut mtp_cold),
                ),
            )? {
                StageOut::Tail(r, f) => (rw, fnm) = (r, f),
                StageOut::Block(ns, cs, lw) => {
                    nw.extend_from_slice(&ns);
                    conns.push(cs);
                    layers.push(lw);
                }
                StageOut::Mtp(m) => mtp_w = Some(m),
            }
            Ok(())
        };
        if p.is_upload() {
            run_bounded_pipeline(
                tasks.iter().copied(),
                COLD_LOAD_PIPELINE_DEPTH,
                |st| -> Result<(StageKind, StageData), EngineError> {
                    let mut io = args!(StageIo::Prep; src: lc.src, ld: ld, w: workers, weight_precision: weight_precision, out: StageData::default());
                    let _ = visit_stage(
                        st,
                        &mut io,
                        (ld, lc, &dims, hot_cap),
                        (None, None, None, None),
                    )?;
                    let StageIo::Prep { out, .. } = io else {
                        unreachable!()
                    };
                    Ok((st, out))
                },
                |(st, data)| emit(st, p, Some(data)),
            )?;
        } else {
            for &st in &tasks {
                emit(st, p, None)?;
            }
        }
        nw.push(fnm);
        Ok((rw, nw, conns, layers, mtp_w))
    })?;
    let (wide_readout_w, norm_weights, wide_conns, layers, mtp_w) = tp.value;
    let cold_layers = cold_opts
        .into_iter()
        .enumerate()
        .map(|(i, c)| {
            c.ok_or_else(|| EngineError::Runtime(format!("missing cold MXFP4 layer {i}")))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let mtp_draft_k = lc.opts.mtp_draft_k.clamp(1, NEMOCHONK_MTP_MAX_K);
    let mtp = mtp_w.map(|w| -> Result<_, EngineError> {
        let cold = mtp_cold.ok_or_else(|| EngineError::Runtime("missing MTP cold".into()))?;
        let ctrl = MtpAdaptiveKController::new(lc.opts.mtp_adaptive_k, mtp_draft_k).with_initial_timings(39.0, 55.0, 14.0, 4.9, 4.5);
        Ok(Box::new(args!(EmbeddedMtpState; w: w, cold: cold, seq_pos: 0, ctrl: ctrl, draft_k: mtp_draft_k)))
    }).transpose()?;
    let moe_cfg = MoeExecConfig {
        num_moe_layers: dims.num_moe,
        hidden: dims.latent,
        activation: args!(MoeActivation::ClampedRelu2; clamp_scale: lc.cfg.nemochonk.relu2_clamp_scale),
        mode: args!(MoeExecMode::SplitPhase; max_groups: dims.max_groups(), eplb_max_m: 4),
        ..MoeExecConfig::from_model_cfg(
            lc.cfg,
            hot_cap,
            (ExpertQuant::Mxfp4G32, ExpertQuant::Mxfp4G32),
            dims.prefill_chunk_m,
            lc.opts.enable_eplb && hot_cap > 0 && hot_cap < dims.num_experts,
        )
    };
    let moe_exec = MoeExecutor::new(
        lc.ctx,
        list,
        moe_cfg,
        residency,
        cold_layers,
        lc.opts.cpu_threads,
        Vec::new(),
    )?;
    let nvme_stage_bytes = dims
        .dsa_kv_bytes()
        .max(dims.dsa_ik_bytes())
        .max(dims.gdp_rec_bytes())
        .clamp(256, NVME_STAGE_CAP_BYTES);
    Ok(args!(BackendParts;
        weight_arena: tp.arena, norm_weights: norm_weights, layers: layers, lm_head: Some(lm_head),
        embed_tokens_f16: embed,
        kv_store: CompiledKvStore::Tiered(Box::new(dsa_kv)),
        static_bufs: Vec::new(), nvfp4_seq: None, qkv_rows: dims.max_qkv_dim(), ws_flags: None,
        attn_res: None, wide_conns: wide_conns, wide_readout_w: wide_readout_w,
        dhc_hc: Vec::new(), dhc_final: super::super::DhcFinalWeights::default(),
        dhc_ws: None, ple: None, prefill_plan: crate::kv::PrefillPlan::Chunked(lc.chunk_m),
        step_bytes: None, batch_scratch: None, mtp: mtp,
        moe_exec: Some(moe_exec), hot_order_path: hot_order_path, weight_label: "mxfp4_g32",
        effective_weight_precision: effective_weight_precision,
        hf_fingerprint: fp_str.to_owned(), nvme_fp: nemochonk_nvme_fingerprint(fp_str, &dims, weight_precision),
        nvme_stage_bytes: nvme_stage_bytes, vram_cap_bytes: vram_cap_bytes))
}
