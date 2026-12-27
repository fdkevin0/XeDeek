//! Streaming two-pass [`ModelPlan`]-driven Safetensors loader for Mistral 5 (`NemoChonk`)
//! with parallel `BF16 -> Q8_0` repacking, bounded CPU/PCIe pipeline overlap, auto-sized native
//! `MXFP4_G32` hot VRAM pool, and zero-dequant host RAM cold store.

use std::path::Path;
use std::time::Instant;

use bytemuck::cast_slice;
use xedeek_core::arch::{
    ChannelMixerSpec, EngineRoute, ModelPlan, TensorNamingSpec, TokenMixerSpec,
};
use xedeek_core::quant::q8::{quantize_q8_group_into_tile, Q8G128Spec};
use xedeek_core::{ModelConfig, NemoChonkFfnKind, NemoChonkMixerKind, TensorDType};
use xedeek_hf::{
    load_conv1d_tap_major_f32, load_fused_qkv_q8_padded_k, load_nemochonk_mxfp4_experts_layer,
    pack_f32_linear, CheckpointSource, PackedLinear, PackedNemoChonkMxfp4Experts,
    SafetensorsLoader,
};
use xedeek_l0::{
    DeviceArena, KernelCatalog, KernelUnit, L0Context, L0Runtime, PinnedHostBuffer,
    DEFAULT_ARENA_ALIGNMENT,
};

use crate::arena_upload::{check_packed_shape, run_two_pass, WeightPass};
use crate::causal_target::{DevSlice, ExpertQuant};
use crate::kv::nvme_cache::{NvmeStateCache, NVME_STAGE_CAP_BYTES};
use crate::linear_dispatch::{LinearWeight, WeightQuant};
use crate::model_loader::{load_embed_and_lm_head, open_routed_checkpoint, plan_moe_vram_budget};
use crate::moe::{
    alloc_hot_experts, upload_expert_planes, HotExpertSlices, MoeActivation, MoeExecConfig,
    MoeExecMode, MoeExecutor, OwnedLayerExperts,
};
use crate::policy::hot_order::{init_eplb_residency, seed_layer_hot_order, PersistedHotOrder};
use crate::policy::{ExpertResidencyConfig, ExpertResidencyTracker};
use crate::spec_driver::MtpAdaptiveKController;
use crate::EngineError;

use super::nvme_prefix::nemochonk_nvme_fingerprint;
use super::{
    plan_state_arena, plan_workspace_arena, DenseFfnWeights, DsaStateSlices, DsaWeights,
    GdpSnapSlices, GdpStateSlices, GdpWeights, MoeWeights, MtpDeviceWeights, MtpLayerDevice,
    NemoChonkBlockWeights, NemoChonkDims, NemoChonkFfnWeights, NemoChonkLoadOptions,
    NemoChonkMixerWeights, NemoChonkTarget, NemoChonkWorkspace, NemoChonkWsSlices,
    StateArenaSlices, WideResConn, NEMOCHONK_MTP_MAX_K,
};

/// Bounded in-flight block stages between CPU weight packing and PCIe H2D upload.
const COLD_LOAD_PIPELINE_DEPTH: usize = 2;

/// Physical CPU worker count for parallel `BF16 -> Q8_0` packing (honors cpuset, avoids SMT thrash).
#[must_use]
pub(crate) fn cold_load_worker_count() -> usize {
    let topo = xedeek_cpu_moe::detect_cpu_topology();
    topo.physical_cores.min(topo.cpu_order.len().max(1)).max(1)
}

#[inline]
const fn align_up(n: usize) -> usize {
    n.next_multiple_of(DEFAULT_ARENA_ALIGNMENT)
}

#[inline]
const fn q8_linear_bytes(rows: usize, cols: usize) -> usize {
    align_up(WeightQuant::Q8G128.qweight_bytes(rows, cols))
        + align_up(WeightQuant::Q8G128.scale_bytes(rows, cols))
}

#[inline]
fn resolve_part_row<'a>(parts: &'a [(&'a [u8], usize)], row: usize) -> Option<(&'a [u8], usize)> {
    let mut off = 0usize;
    for &(bytes, rows) in parts {
        if row < off + rows {
            return Some((bytes, row - off));
        }
        off += rows;
    }
    None
}

#[inline]
fn fill_bf16_group(
    resolved: Option<(&[u8], usize)>,
    src_stride: usize,
    col_off: usize,
    cols: usize,
    kg: usize,
    grp: &mut [f32; Q8G128Spec::GROUP_SIZE],
) {
    let Some((part_bytes, local_row)) = resolved else {
        grp.fill(0.0);
        return;
    };
    let k0 = kg * Q8G128Spec::GROUP_SIZE;
    let active = cols.saturating_sub(k0).min(Q8G128Spec::GROUP_SIZE);
    let pairs = part_bytes.as_chunks::<2>().0;
    if active == Q8G128Spec::GROUP_SIZE {
        let base = local_row * src_stride + col_off + k0;
        for (dst, &b) in grp
            .iter_mut()
            .zip(&pairs[base..base + Q8G128Spec::GROUP_SIZE])
        {
            *dst = half::bf16::from_le_bytes(b).to_f32();
        }
        return;
    }
    grp.fill(0.0);
    if active > 0 {
        let base = local_row * src_stride + col_off + k0;
        for (dst, &b) in grp[..active].iter_mut().zip(&pairs[base..base + active]) {
            *dst = half::bf16::from_le_bytes(b).to_f32();
        }
    }
}

/// Quantizes and packs one or more vertically concatenated row-major BF16 byte slices into
/// canonical `Q8_0` group-128 tiled `(qweight, scales)` using bounded physical-core worker threads.
///
/// Output is bit-for-bit identical to [`xedeek_core::quant::q8::quantize_pack_q8_g128`].
pub(crate) fn pack_bf16_parts_q8_parallel(
    parts: &[(&[u8], usize)],
    src_stride: usize,
    col_off: usize,
    cols: usize,
    out_rows: usize,
    pad_k: usize,
    workers: usize,
) -> Result<(Vec<u32>, Vec<u16>), EngineError> {
    if out_rows == 0
        || !out_rows.is_multiple_of(Q8G128Spec::TILE_N)
        || pad_k == 0
        || !pad_k.is_multiple_of(Q8G128Spec::GROUP_SIZE)
    {
        return Err(EngineError::InvalidInput(format!(
            "Q8_0 BF16 pack requires out_rows ({out_rows}) % 16 == 0 and pad_k ({pad_k}) % 128 == 0"
        )));
    }
    if cols > pad_k || col_off.checked_add(cols).is_none_or(|end| end > src_stride) {
        return Err(EngineError::InvalidInput(format!(
            "Q8_0 BF16 pack invalid column slice col_off={col_off} cols={cols} src_stride={src_stride} pad_k={pad_k}"
        )));
    }
    let mut total_src_rows = 0usize;
    for &(bytes, rows) in parts {
        let expected = rows
            .checked_mul(src_stride)
            .and_then(|n| n.checked_mul(2))
            .ok_or_else(|| EngineError::InvalidInput("Q8_0 BF16 source size overflow".into()))?;
        if bytes.len() != expected {
            return Err(EngineError::InvalidInput(format!(
                "Q8_0 BF16 part byte len {} != expected {expected}",
                bytes.len()
            )));
        }
        total_src_rows = total_src_rows
            .checked_add(rows)
            .ok_or_else(|| EngineError::InvalidInput("Q8_0 BF16 row sum overflow".into()))?;
    }
    if total_src_rows > out_rows {
        return Err(EngineError::InvalidInput(format!(
            "Q8_0 BF16 total source rows {total_src_rows} exceeds out_rows {out_rows}"
        )));
    }

    let num_tiles = out_rows / Q8G128Spec::TILE_N;
    let num_kg = pad_k / Q8G128Spec::GROUP_SIZE;
    let qw_per_tile = num_kg * Q8G128Spec::SUBS_PER_GROUP * Q8G128Spec::TILE_N;
    let sc_per_tile = num_kg * Q8G128Spec::TILE_N;
    let mut qweight = vec![0u32; Q8G128Spec::qweight_u32_count(out_rows, pad_k)];
    let mut scales = vec![0u16; Q8G128Spec::scale_f16_count(out_rows, pad_k)];

    let pack_range = |tile_start: usize, qw_chunk: &mut [u32], sc_chunk: &mut [u16]| {
        let mut grp = [0.0f32; Q8G128Spec::GROUP_SIZE];
        for (local_nt, (qw_tile, sc_tile)) in qw_chunk
            .chunks_exact_mut(qw_per_tile)
            .zip(sc_chunk.chunks_exact_mut(sc_per_tile))
            .enumerate()
        {
            let nt = tile_start + local_nt;
            for lane in 0..Q8G128Spec::TILE_N {
                let row = nt * Q8G128Spec::TILE_N + lane;
                let resolved = resolve_part_row(parts, row);
                for kg in 0..num_kg {
                    fill_bf16_group(resolved, src_stride, col_off, cols, kg, &mut grp);
                    quantize_q8_group_into_tile(&grp, qw_tile, sc_tile, kg, lane);
                }
            }
        }
    };

    let eff_workers = if num_tiles < 4 || workers <= 1 {
        1
    } else {
        workers.min(num_tiles / 2).max(1)
    };
    if eff_workers == 1 {
        pack_range(0, &mut qweight, &mut scales);
    } else {
        let tiles_per_worker = num_tiles.div_ceil(eff_workers);
        std::thread::scope(|scope| {
            for (w_idx, (qw_chunk, sc_chunk)) in qweight
                .chunks_mut(tiles_per_worker * qw_per_tile)
                .zip(scales.chunks_mut(tiles_per_worker * sc_per_tile))
                .enumerate()
            {
                let tile_start = w_idx * tiles_per_worker;
                scope.spawn(move || pack_range(tile_start, qw_chunk, sc_chunk));
            }
        });
    }
    Ok((qweight, scales))
}

/// Streams `items` through a bounded producer-consumer pipeline (`depth >= 1`) so CPU packing
/// overlaps with sequential PCIe H2D upload while preserving exact item order and bounding
/// peak staging host RAM.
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
        let prepare_ref = &prepare;
        scope.spawn(move || {
            for item in items {
                let res = prepare_ref(item);
                let is_err = res.is_err();
                if tx.send(res).is_err() || is_err {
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

fn load_q8_linear_fast(
    source: &CheckpointSource,
    loader: &SafetensorsLoader,
    key: &str,
    rows: usize,
    cols: usize,
    workers: usize,
) -> Result<PackedLinear, EngineError> {
    let w_key = format!("{key}.weight");
    let has_quant_sidecar =
        loader.has(&format!("{key}.weight_scale_inv")) || loader.has(&format!("{key}.qweight"));
    if !has_quant_sidecar && loader.has(&w_key) {
        let (_, _, info) = loader.tensor_info(&w_key)?;
        if info.dtype == "BF16" && info.shape == [rows, cols] {
            let (_, raw) = loader.load_raw_bytes(&w_key)?;
            let (qw, sc) =
                pack_bf16_parts_q8_parallel(&[(&raw, rows)], cols, 0, cols, rows, cols, workers)?;
            return Ok(PackedLinear::Q8 { rows, cols, qw, sc });
        }
    }
    let packed = source.load_linear(key, TensorDType::Q8_0, (1, 1))?;
    check_packed_shape(key, &packed, rows, cols)?;
    Ok(packed)
}

fn load_fused_qkv_q8_fast(
    loader: &SafetensorsLoader,
    q_pfx: &str,
    k_pfx: &str,
    v_pfx: &str,
    pad_k: usize,
    workers: usize,
) -> Result<PackedLinear, EngineError> {
    let (qk, kk, vk) = (
        format!("{q_pfx}.weight"),
        format!("{k_pfx}.weight"),
        format!("{v_pfx}.weight"),
    );
    let can_bf16 = if loader.has(&qk) && loader.has(&kk) && loader.has(&vk) {
        let ((_, _, qi), (_, _, ki), (_, _, vi)) = (
            loader.tensor_info(&qk)?,
            loader.tensor_info(&kk)?,
            loader.tensor_info(&vk)?,
        );
        qi.dtype == "BF16"
            && ki.dtype == "BF16"
            && vi.dtype == "BF16"
            && qi.shape.len() == 2
            && ki.shape.len() == 2
            && vi.shape.len() == 2
            && qi.shape[1] == ki.shape[1]
            && qi.shape[1] == vi.shape[1]
    } else {
        false
    };
    if !can_bf16 {
        return Ok(load_fused_qkv_q8_padded_k(
            loader, q_pfx, k_pfx, v_pfx, pad_k,
        )?);
    }
    let (q_res, k_res, v_res) = std::thread::scope(|s| {
        let jq = s.spawn(|| loader.load_raw_bytes(&qk));
        let jk = s.spawn(|| loader.load_raw_bytes(&kk));
        let v_res = loader.load_raw_bytes(&vk);
        (
            jq.join().expect("q read panic"),
            jk.join().expect("k read panic"),
            v_res,
        )
    });
    let ((qi, q_raw), (ki, k_raw), (vi, v_raw)) = (q_res?, k_res?, v_res?);
    let cols = qi.shape[1];
    let total_rows = qi.shape[0] + ki.shape[0] + vi.shape[0];
    let (qw, sc) = pack_bf16_parts_q8_parallel(
        &[
            (&q_raw, qi.shape[0]),
            (&k_raw, ki.shape[0]),
            (&v_raw, vi.shape[0]),
        ],
        cols,
        0,
        cols,
        total_rows,
        pad_k,
        workers,
    )?;
    Ok(PackedLinear::Q8 {
        rows: total_rows,
        cols: pad_k,
        qw,
        sc,
    })
}

fn load_idx_weights_proj_fast(
    loader: &SafetensorsLoader,
    pfx: &str,
    padded_iw: usize,
    dim: usize,
    workers: usize,
) -> Result<PackedLinear, EngineError> {
    let key = format!("{pfx}.indexer.weights_proj.weight");
    if loader.has(&key) {
        let (_, _, info) = loader.tensor_info(&key)?;
        if info.dtype == "BF16"
            && info.shape.len() == 2
            && info.shape[1] == dim
            && info.shape[0] <= padded_iw
        {
            let (_, raw) = loader.load_raw_bytes(&key)?;
            let (qw, sc) = pack_bf16_parts_q8_parallel(
                &[(&raw, info.shape[0])],
                dim,
                0,
                dim,
                padded_iw,
                dim,
                workers,
            )?;
            return Ok(PackedLinear::Q8 {
                rows: padded_iw,
                cols: dim,
                qw,
                sc,
            });
        }
    }
    let (_, raw) = loader.load_f32(&key)?;
    let mut padded = vec![0.0f32; padded_iw * dim];
    if raw.len() > padded.len() {
        return Err(EngineError::Runtime(format!(
            "{key} length {} exceeds padded capacity {}",
            raw.len(),
            padded.len()
        )));
    }
    padded[..raw.len()].copy_from_slice(&raw);
    Ok(pack_f32_linear(&padded, padded_iw, dim, TensorDType::Q8_0)?)
}

fn load_mtp_linear_pair_fast(
    loader: &SafetensorsLoader,
    dim: usize,
    workers: usize,
) -> Result<(PackedLinear, PackedLinear), EngineError> {
    let key = "mtp_linear.weight";
    if loader.has(key) {
        let (_, _, info) = loader.tensor_info(key)?;
        if info.dtype == "BF16" && info.shape == [dim, 2 * dim] {
            let (_, raw) = loader.load_raw_bytes(key)?;
            let (ew, es) =
                pack_bf16_parts_q8_parallel(&[(&raw, dim)], 2 * dim, 0, dim, dim, dim, workers)?;
            let (hw, hs) =
                pack_bf16_parts_q8_parallel(&[(&raw, dim)], 2 * dim, dim, dim, dim, dim, workers)?;
            return Ok((
                PackedLinear::Q8 {
                    rows: dim,
                    cols: dim,
                    qw: ew,
                    sc: es,
                },
                PackedLinear::Q8 {
                    rows: dim,
                    cols: dim,
                    qw: hw,
                    sc: hs,
                },
            ));
        }
    }
    let (_, full) = loader.load_f32(key)?;
    if full.len() != 2 * dim * dim {
        return Err(EngineError::Runtime(format!(
            "{key} expected {} elements, got {}",
            2 * dim * dim,
            full.len()
        )));
    }
    let split_half = |col_off: usize| -> Result<PackedLinear, EngineError> {
        let mut half = vec![0.0f32; dim * dim];
        for r in 0..dim {
            let s = r * 2 * dim + col_off;
            half[r * dim..(r + 1) * dim].copy_from_slice(&full[s..s + dim]);
        }
        Ok(pack_f32_linear(&half, dim, dim, TensorDType::Q8_0)?)
    };
    Ok((split_half(0)?, split_half(dim)?))
}

fn load_wide_vec(
    loader: &SafetensorsLoader,
    key: &str,
    map: impl Fn(f32) -> f32,
) -> Result<Vec<u8>, EngineError> {
    let (_, v) = loader.load_f32(key)?;
    if v.len() != 3 {
        return Err(EngineError::Runtime(format!(
            "{key} expected 3 elements, got {}",
            v.len()
        )));
    }
    Ok(cast_slice(&[map(v[0]), map(v[1]), map(v[2])]).to_vec())
}

#[inline]
fn sigmoid_f32(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

fn load_norm_bytes(source: &CheckpointSource, key: &str) -> Result<Vec<u8>, EngineError> {
    Ok(cast_slice(&source.load_norm_f32(key, false)?).to_vec())
}

fn load_f32_bytes(source: &CheckpointSource, key: &str) -> Result<Vec<u8>, EngineError> {
    Ok(cast_slice(&source.load_f32(key)?.1).to_vec())
}

fn load_fused_gdp_conv_w(loader: &SafetensorsLoader, pfx: &str) -> Result<Vec<u8>, EngineError> {
    let (kq, cq, qt) = load_conv1d_tap_major_f32(loader, &format!("{pfx}.q_conv1d.weight"))?;
    let (kk, ck, kt) = load_conv1d_tap_major_f32(loader, &format!("{pfx}.k_conv1d.weight"))?;
    let (kv, cv, vt) = load_conv1d_tap_major_f32(loader, &format!("{pfx}.v_conv1d.weight"))?;
    if (kq, kk, kv) != (4, 4, 4) {
        return Err(EngineError::Runtime(format!(
            "{pfx} expected conv_k=4, got ({kq}, {kk}, {kv})"
        )));
    }
    let total_c = cq + ck + cv;
    let mut out = vec![0.0f32; 4 * total_c];
    for tap in 0..4 {
        let dst = &mut out[tap * total_c..(tap + 1) * total_c];
        dst[..cq].copy_from_slice(&qt[tap * cq..(tap + 1) * cq]);
        dst[cq..cq + ck].copy_from_slice(&kt[tap * ck..(tap + 1) * ck]);
        dst[cq + ck..].copy_from_slice(&vt[tap * cv..(tap + 1) * cv]);
    }
    Ok(cast_slice(&out).to_vec())
}

// --- Prepared CPU-side weight bundles for bounded producer-consumer Pass 2 ---

struct PreparedWideConn {
    read_w: Vec<u8>,
    write_w: Vec<u8>,
    ret_w: Vec<u8>,
}

struct PreparedGdp {
    wqkv: PackedLinear,
    w_dbg: PackedLinear,
    qkv_conv_w: Vec<u8>,
    a_log: Vec<u8>,
    dt_bias: Vec<u8>,
    o_norm: Vec<u8>,
    wo: PackedLinear,
}

struct PreparedDsa {
    wqkv: PackedLinear,
    wo: PackedLinear,
    idx_q_norm_w: Vec<u8>,
    idx_q_norm_b: Vec<u8>,
    idx_k_norm_w: Vec<u8>,
    idx_k_norm_b: Vec<u8>,
    idx_wq_b: PackedLinear,
    idx_wk: PackedLinear,
    idx_weights_proj: PackedLinear,
}

enum PreparedMixer {
    Gdp(Box<PreparedGdp>),
    Dsa(Box<PreparedDsa>),
}

struct PreparedMoe {
    shortcut_read_w: Option<Vec<u8>>,
    shortcut_norm: Vec<u8>,
    router_w: Vec<u8>,
    router_bias: Option<Vec<f32>>,
    down_proj: PackedLinear,
    expert_norm: Vec<u8>,
    up_proj: PackedLinear,
    shared_w1: PackedLinear,
    shared_w2: PackedLinear,
    experts: PackedNemoChonkMxfp4Experts,
}

enum PreparedFfn {
    None,
    Dense {
        conn: PreparedWideConn,
        norm: Vec<u8>,
        w1: PackedLinear,
        w2: PackedLinear,
    },
    Moe {
        conn: PreparedWideConn,
        norm: Vec<u8>,
        moe: Box<PreparedMoe>,
    },
}

struct PreparedBlock {
    attn_conn: PreparedWideConn,
    attn_norm: Vec<u8>,
    mixer: PreparedMixer,
    ffn: PreparedFfn,
}

struct PreparedMtp {
    norm_e: Vec<u8>,
    norm_h: Vec<u8>,
    linear_e: PackedLinear,
    linear_h: PackedLinear,
    out_norm: Vec<u8>,
    attn_norm: Vec<u8>,
    dsa: PreparedDsa,
    ffn_norm: Vec<u8>,
    moe: PreparedMoe,
}

enum PreparedStage {
    Tail {
        readout_w: Vec<u8>,
        final_norm: Vec<u8>,
    },
    Block(Box<PreparedBlock>),
    Mtp(Box<PreparedMtp>),
}

fn prepare_wide_conn(
    loader: &SafetensorsLoader,
    prefix: &str,
    max_forget: f32,
) -> Result<PreparedWideConn, EngineError> {
    Ok(PreparedWideConn {
        read_w: load_wide_vec(loader, &format!("{prefix}.reader.read_logit"), sigmoid_f32)?,
        write_w: load_wide_vec(loader, &format!("{prefix}.writer.write_logit"), |x| {
            2.0 * sigmoid_f32(x)
        })?,
        ret_w: load_wide_vec(
            loader,
            &format!("{prefix}.writer.discount.retention_logit"),
            |x| 1.0 - max_forget / (1.0 + x.exp()),
        )?,
    })
}

fn prepare_gdp(
    source: &CheckpointSource,
    loader: &SafetensorsLoader,
    pfx: &str,
    d: &NemoChonkDims,
    workers: usize,
) -> Result<PreparedGdp, EngineError> {
    let wqkv = load_fused_qkv_q8_fast(
        loader,
        &format!("{pfx}.wq"),
        &format!("{pfx}.wk"),
        &format!("{pfx}.wv"),
        d.dim,
        workers,
    )?;
    let w_dbg = load_fused_qkv_q8_fast(
        loader,
        &format!("{pfx}.w_decay"),
        &format!("{pfx}.w_beta"),
        &format!("{pfx}.wo_gate"),
        d.dim,
        workers,
    )?;
    let qkv_conv_w = load_fused_gdp_conv_w(loader, pfx)?;
    let a_log = load_f32_bytes(source, &format!("{pfx}.decay.A_log"))?;
    let dt_bias = load_f32_bytes(source, &format!("{pfx}.decay.dt_bias"))?;
    let o_norm = load_norm_bytes(source, &format!("{pfx}.o_norm.weight"))?;
    let wo = load_q8_linear_fast(
        source,
        loader,
        &format!("{pfx}.wo"),
        d.dim,
        d.gdp_heads * 64,
        workers,
    )?;
    Ok(PreparedGdp {
        wqkv,
        w_dbg,
        qkv_conv_w,
        a_log,
        dt_bias,
        o_norm,
        wo,
    })
}

fn prepare_dsa(
    source: &CheckpointSource,
    loader: &SafetensorsLoader,
    pfx: &str,
    d: &NemoChonkDims,
    workers: usize,
) -> Result<PreparedDsa, EngineError> {
    let q_dim = d.n_heads * d.head_dim;
    let padded_iw = d.idx_heads.next_multiple_of(16);
    Ok(PreparedDsa {
        wqkv: load_fused_qkv_q8_fast(
            loader,
            &format!("{pfx}.wq"),
            &format!("{pfx}.wk"),
            &format!("{pfx}.wv"),
            d.dim,
            workers,
        )?,
        wo: load_q8_linear_fast(source, loader, &format!("{pfx}.wo"), d.dim, q_dim, workers)?,
        idx_q_norm_w: load_norm_bytes(source, &format!("{pfx}.indexer.q_input_norm.weight"))?,
        idx_q_norm_b: load_norm_bytes(source, &format!("{pfx}.indexer.q_input_norm.bias"))?,
        idx_k_norm_w: load_norm_bytes(source, &format!("{pfx}.indexer.k_norm.weight"))?,
        idx_k_norm_b: load_norm_bytes(source, &format!("{pfx}.indexer.k_norm.bias"))?,
        idx_wq_b: load_q8_linear_fast(
            source,
            loader,
            &format!("{pfx}.indexer.wq_b"),
            d.idx_heads * d.idx_dim,
            d.dim,
            workers,
        )?,
        idx_wk: load_q8_linear_fast(
            source,
            loader,
            &format!("{pfx}.indexer.wk"),
            d.idx_dim,
            d.dim,
            workers,
        )?,
        idx_weights_proj: load_idx_weights_proj_fast(loader, pfx, padded_iw, d.dim, workers)?,
    })
}

fn prepare_moe(
    source: &CheckpointSource,
    loader: &SafetensorsLoader,
    d: &NemoChonkDims,
    prefix: &str,
    has_wide_reader: bool,
    workers: usize,
) -> Result<PreparedMoe, EngineError> {
    let shortcut_read_w = if has_wide_reader {
        Some(load_wide_vec(
            loader,
            &format!("{prefix}.shortcut_moe_reader.read_logit"),
            sigmoid_f32,
        )?)
    } else {
        None
    };
    let shortcut_norm = load_norm_bytes(source, &format!("{prefix}.shortcut_moe_pre_norm.weight"))?;
    let (_, router_w) = source.load_tensor_f16_bytes(&format!("{prefix}.gate.weight"))?;
    let bias_key = format!("{prefix}.router_biases");
    let router_bias = if loader.has(&bias_key) {
        Some(source.load_f32(&bias_key)?.1)
    } else {
        None
    };
    let down_proj = load_q8_linear_fast(
        source,
        loader,
        &format!("{prefix}.routed_expert_down_proj"),
        d.latent,
        d.dim,
        workers,
    )?;
    let expert_norm = load_norm_bytes(source, &format!("{prefix}.routed_expert_norm.weight"))?;
    let up_proj = load_q8_linear_fast(
        source,
        loader,
        &format!("{prefix}.routed_expert_up_proj"),
        d.dim,
        d.latent,
        workers,
    )?;
    let shared_w1 = load_q8_linear_fast(
        source,
        loader,
        &format!("{prefix}.shared_experts.w1"),
        d.moe_inter,
        d.dim,
        workers,
    )?;
    let shared_w2 = load_q8_linear_fast(
        source,
        loader,
        &format!("{prefix}.shared_experts.w2"),
        d.dim,
        d.moe_inter,
        workers,
    )?;
    let experts =
        load_nemochonk_mxfp4_experts_layer(loader, prefix, d.num_experts, d.moe_inter, d.latent)?;
    Ok(PreparedMoe {
        shortcut_read_w,
        shortcut_norm,
        router_w,
        router_bias,
        down_proj,
        expert_norm,
        up_proj,
        shared_w1,
        shared_w2,
        experts,
    })
}

fn prepare_trunk_block(
    source: &CheckpointSource,
    loader: &SafetensorsLoader,
    cfg: &ModelConfig,
    layer: &xedeek_core::arch::LayerPlan,
    d: &NemoChonkDims,
    workers: usize,
) -> Result<PreparedBlock, EngineError> {
    let blk = cfg.nemochonk.blocks[layer.layer_idx as usize];
    let mp = format!("layers.{}", blk.mixer_sublayer);
    let attn_conn = prepare_wide_conn(
        loader,
        &format!("{mp}.attention_connection"),
        d.wide_residual_max_forget,
    )?;
    let attn_norm = load_norm_bytes(source, &format!("{mp}.attention_norm.weight"))?;
    let ap = format!("{mp}.attention");
    let mixer = match layer.token_mixer {
        TokenMixerSpec::Gdp { .. } => {
            PreparedMixer::Gdp(Box::new(prepare_gdp(source, loader, &ap, d, workers)?))
        }
        TokenMixerSpec::Gqa { .. } => {
            PreparedMixer::Dsa(Box::new(prepare_dsa(source, loader, &ap, d, workers)?))
        }
        ref other => {
            return Err(EngineError::InvalidInput(format!(
                "unsupported NemoChonk token mixer {other:?}"
            )))
        }
    };
    let fp = format!("layers.{}", blk.ffn_sublayer);
    let ffn = match layer.channel_mixer {
        ChannelMixerSpec::None => PreparedFfn::None,
        ChannelMixerSpec::DenseMlp { .. } => PreparedFfn::Dense {
            conn: prepare_wide_conn(
                loader,
                &format!("{fp}.ffn_connection"),
                d.wide_residual_max_forget,
            )?,
            norm: load_norm_bytes(source, &format!("{fp}.ffn_norm.weight"))?,
            w1: load_q8_linear_fast(
                source,
                loader,
                &format!("{fp}.ffn.ffn.w1"),
                d.dense_inter,
                d.dim,
                workers,
            )?,
            w2: load_q8_linear_fast(
                source,
                loader,
                &format!("{fp}.ffn.ffn.w2"),
                d.dim,
                d.dense_inter,
                workers,
            )?,
        },
        ChannelMixerSpec::SparseMoe { .. } => PreparedFfn::Moe {
            conn: prepare_wide_conn(
                loader,
                &format!("{fp}.ffn_connection"),
                d.wide_residual_max_forget,
            )?,
            norm: load_norm_bytes(source, &format!("{fp}.ffn_norm.weight"))?,
            moe: Box::new(prepare_moe(source, loader, d, &fp, true, workers)?),
        },
    };
    Ok(PreparedBlock {
        attn_conn,
        attn_norm,
        mixer,
        ffn,
    })
}

fn prepare_mtp(
    source: &CheckpointSource,
    loader: &SafetensorsLoader,
    d: &NemoChonkDims,
    workers: usize,
) -> Result<PreparedMtp, EngineError> {
    let (linear_e, linear_h) = load_mtp_linear_pair_fast(loader, d.dim, workers)?;
    Ok(PreparedMtp {
        norm_e: load_norm_bytes(source, "mtp_norm_e.weight")?,
        norm_h: load_norm_bytes(source, "mtp_norm_h.weight")?,
        linear_e,
        linear_h,
        out_norm: load_norm_bytes(source, "mtp_norm.weight")?,
        attn_norm: load_norm_bytes(source, "mtp_layers.0.attention_norm.weight")?,
        dsa: prepare_dsa(source, loader, "mtp_layers.0.attention", d, workers)?,
        ffn_norm: load_norm_bytes(source, "mtp_layers.0.ffn_norm.weight")?,
        moe: prepare_moe(source, loader, d, "mtp_layers.0", false, workers)?,
    })
}

// --- Unified Pass-1 (reserve) & Pass-2 (upload) emitters ---

#[inline]
fn emit_bytes(
    p: &mut WeightPass<'_>,
    len: usize,
    data: Option<&[u8]>,
) -> Result<DevSlice, EngineError> {
    let a = p.step_alloc(len)?;
    if !p.is_upload() || len == 0 {
        return Ok(DevSlice::null());
    }
    let bytes =
        data.ok_or_else(|| EngineError::Runtime("missing prepared byte buffer in Pass 2".into()))?;
    p.upload_alloc(a, bytes)
}

#[inline]
fn emit_q8(
    p: &mut WeightPass<'_>,
    rows: usize,
    cols: usize,
    data: Option<&PackedLinear>,
) -> Result<LinearWeight, EngineError> {
    let aw = p.step_alloc(WeightQuant::Q8G128.qweight_bytes(rows, cols))?;
    let as_ = p.step_alloc(WeightQuant::Q8G128.scale_bytes(rows, cols))?;
    if !p.is_upload() {
        return Ok(LinearWeight::default());
    }
    let packed =
        data.ok_or_else(|| EngineError::Runtime("missing prepared Q8_0 linear in Pass 2".into()))?;
    let quant = WeightQuant::from_tensor_dtype(packed.dtype())?;
    let w = p.upload_alloc(aw, packed.qweight_bytes())?;
    let s = p.upload_alloc(as_, packed.scale_bytes())?;
    Ok(LinearWeight {
        quant,
        w,
        s,
        global_scale: packed.global_scale(),
        out_features: packed.rows() as i32,
        in_features: packed.cols() as i32,
    })
}

fn emit_wide_conn(
    p: &mut WeightPass<'_>,
    data: Option<&PreparedWideConn>,
) -> Result<WideResConn, EngineError> {
    Ok(WideResConn {
        read_w: emit_bytes(p, 12, data.map(|c| c.read_w.as_slice()))?,
        write_w: emit_bytes(p, 12, data.map(|c| c.write_w.as_slice()))?,
        ret_w: emit_bytes(p, 12, data.map(|c| c.ret_w.as_slice()))?,
    })
}

fn emit_gdp(
    p: &mut WeightPass<'_>,
    d: &NemoChonkDims,
    state: GdpStateSlices,
    data: Option<&PreparedGdp>,
) -> Result<GdpWeights, EngineError> {
    Ok(GdpWeights {
        wqkv: emit_q8(p, d.gdp_heads * 704, d.dim, data.map(|g| &g.wqkv))?,
        w_dbg: emit_q8(p, d.gdp_heads * 68, d.dim, data.map(|g| &g.w_dbg))?,
        qkv_conv_w: emit_bytes(
            p,
            4 * d.gdp_heads * 704 * 4,
            data.map(|g| g.qkv_conv_w.as_slice()),
        )?,
        a_log: emit_bytes(p, d.gdp_heads * 4, data.map(|g| g.a_log.as_slice()))?,
        dt_bias: emit_bytes(p, d.gdp_heads * 4, data.map(|g| g.dt_bias.as_slice()))?,
        o_norm: emit_bytes(p, d.gdp_heads * 64 * 4, data.map(|g| g.o_norm.as_slice()))?,
        wo: emit_q8(p, d.dim, d.gdp_heads * 64, data.map(|g| &g.wo))?,
        state,
    })
}

fn emit_dsa(
    p: &mut WeightPass<'_>,
    d: &NemoChonkDims,
    state: DsaStateSlices,
    data: Option<&PreparedDsa>,
) -> Result<DsaWeights, EngineError> {
    let q_dim = d.n_heads * d.head_dim;
    let padded_iw = d.idx_heads.next_multiple_of(16);
    Ok(DsaWeights {
        wqkv: emit_q8(p, q_dim + 2 * d.head_dim, d.dim, data.map(|ds| &ds.wqkv))?,
        wo: emit_q8(p, d.dim, q_dim, data.map(|ds| &ds.wo))?,
        idx_q_norm_w: emit_bytes(p, d.dim * 4, data.map(|ds| ds.idx_q_norm_w.as_slice()))?,
        idx_q_norm_b: emit_bytes(p, d.dim * 4, data.map(|ds| ds.idx_q_norm_b.as_slice()))?,
        idx_k_norm_w: emit_bytes(p, d.idx_dim * 4, data.map(|ds| ds.idx_k_norm_w.as_slice()))?,
        idx_k_norm_b: emit_bytes(p, d.idx_dim * 4, data.map(|ds| ds.idx_k_norm_b.as_slice()))?,
        idx_wq_b: emit_q8(
            p,
            d.idx_heads * d.idx_dim,
            d.dim,
            data.map(|ds| &ds.idx_wq_b),
        )?,
        idx_wk: emit_q8(p, d.idx_dim, d.dim, data.map(|ds| &ds.idx_wk))?,
        idx_weights_proj: emit_q8(p, padded_iw, d.dim, data.map(|ds| &ds.idx_weights_proj))?,
        state,
    })
}

fn emit_mxfp4_experts(
    p: &mut WeightPass<'_>,
    d: &NemoChonkDims,
    (moe_layer_idx, hot_cap): (Option<usize>, usize),
    (seed_rw, seed_rb): (&[u8], Option<&[f32]>),
    prepared_ex: Option<PackedNemoChonkMxfp4Experts>,
    (residency, persisted, cold_dst): (
        Option<&mut ExpertResidencyTracker>,
        Option<&PersistedHotOrder>,
        &mut Option<OwnedLayerExperts>,
    ),
) -> Result<HotExpertSlices, EngineError> {
    let lens = d.expert_lens();
    let hot = alloc_hot_experts(
        p,
        hot_cap,
        lens,
        (ExpertQuant::Mxfp4G32, ExpertQuant::Mxfp4G32),
    )?;
    if !p.is_upload() {
        return Ok(HotExpertSlices::default());
    }
    let ex = prepared_ex
        .ok_or_else(|| EngineError::Runtime("missing prepared MXFP4 experts in Pass 2".into()))?;
    if hot_cap > 0 {
        let moe_idx = moe_layer_idx.ok_or_else(|| {
            EngineError::Runtime("hot MoE layer requires a trunk moe_layer_idx".into())
        })?;
        let res = residency.ok_or_else(|| {
            EngineError::Runtime("missing residency tracker for hot MoE layer".into())
        })?;
        if hot_cap == d.num_experts {
            let id_order: Vec<u32> = (0..d.num_experts as u32).collect();
            res.init_hot_order(moe_idx as u32, &id_order)?;
        } else {
            seed_layer_hot_order(
                res,
                moe_idx,
                d.num_experts,
                d.dim,
                seed_rw,
                seed_rb,
                persisted,
            )?;
        }
        let owners = res.slot_owner(moe_idx as u32)?;
        let planes = [
            cast_slice::<u32, u8>(&ex.w1_qw),
            ex.w1_sc.as_slice(),
            cast_slice::<u32, u8>(&ex.w2_qw),
            ex.w2_sc.as_slice(),
        ];
        p.upload_with(|a, l, r| {
            upload_expert_planes(a, l, r, &hot, planes, lens, Some(owners), d.num_experts)?;
            Ok(())
        })?;
    }
    *cold_dst = Some(OwnedLayerExperts::from_mxfp4(
        ex.w1_qw, ex.w1_sc, ex.w2_qw, ex.w2_sc,
    ));
    Ok(if hot_cap > 0 {
        hot
    } else {
        HotExpertSlices::default()
    })
}

fn emit_moe(
    p: &mut WeightPass<'_>,
    loader: &SafetensorsLoader,
    d: &NemoChonkDims,
    (prefix, has_wide_reader, moe_layer_idx, hot_cap): (&str, bool, Option<usize>, usize),
    data: Option<PreparedMoe>,
    store: (
        Option<&mut ExpertResidencyTracker>,
        Option<&PersistedHotOrder>,
        &mut Option<OwnedLayerExperts>,
    ),
) -> Result<MoeWeights, EngineError> {
    let has_bias = loader.has(&format!("{prefix}.router_biases"));
    let m = data.as_ref();
    let shortcut_read_w = if has_wide_reader {
        emit_bytes(p, 12, m.and_then(|x| x.shortcut_read_w.as_deref()))?
    } else {
        DevSlice::null()
    };
    let shortcut_norm = emit_bytes(p, d.dim * 4, m.map(|x| x.shortcut_norm.as_slice()))?;
    let router_w = emit_bytes(
        p,
        d.num_experts * d.dim * 2,
        m.map(|x| x.router_w.as_slice()),
    )?;
    let router_bias = emit_bytes(
        p,
        if has_bias { d.num_experts * 4 } else { 0 },
        m.and_then(|x| x.router_bias.as_deref()).map(cast_slice),
    )?;
    let down_proj = emit_q8(p, d.latent, d.dim, m.map(|x| &x.down_proj))?;
    let expert_norm = emit_bytes(p, d.latent * 4, m.map(|x| x.expert_norm.as_slice()))?;
    let up_proj = emit_q8(p, d.dim, d.latent, m.map(|x| &x.up_proj))?;
    let shared_w1 = emit_q8(p, d.moe_inter, d.dim, m.map(|x| &x.shared_w1))?;
    let shared_w2 = emit_q8(p, d.dim, d.moe_inter, m.map(|x| &x.shared_w2))?;
    let (seed_rw, seed_rb, prepared_ex) = match data {
        Some(x) => (x.router_w, x.router_bias, Some(x.experts)),
        None => (Vec::new(), None, None),
    };
    let hot = emit_mxfp4_experts(
        p,
        d,
        (moe_layer_idx, hot_cap),
        (&seed_rw, seed_rb.as_deref()),
        prepared_ex,
        store,
    )?;
    Ok(MoeWeights {
        moe_layer_idx,
        shortcut_read_w,
        shortcut_norm,
        router_w,
        router_bias,
        down_proj,
        expert_norm,
        up_proj,
        shared_w1,
        shared_w2,
        hot,
    })
}

fn emit_trunk_ffn(
    p: &mut WeightPass<'_>,
    loader: &SafetensorsLoader,
    (fp, channel_mixer, d): (&str, &ChannelMixerSpec, &NemoChonkDims),
    moe_idx: &mut usize,
    (hot_cap, residency, persisted, cold_layers): (
        usize,
        &mut ExpertResidencyTracker,
        Option<&PersistedHotOrder>,
        &mut [Option<OwnedLayerExperts>],
    ),
    pffn: Option<PreparedFfn>,
) -> Result<NemoChonkFfnWeights, EngineError> {
    match channel_mixer {
        ChannelMixerSpec::None => Ok(NemoChonkFfnWeights::None),
        ChannelMixerSpec::DenseMlp { .. } => {
            let dense = match pffn.as_ref() {
                Some(PreparedFfn::Dense { conn, norm, w1, w2 }) => Some((conn, norm, w1, w2)),
                None => None,
                Some(_) => {
                    return Err(EngineError::Runtime(
                        "prepared FFN mismatch (expected Dense)".into(),
                    ))
                }
            };
            Ok(NemoChonkFfnWeights::Dense {
                conn: emit_wide_conn(p, dense.map(|x| x.0))?,
                norm: emit_bytes(p, d.dim * 4, dense.map(|x| x.1.as_slice()))?,
                weights: DenseFfnWeights {
                    w1: emit_q8(p, d.dense_inter, d.dim, dense.map(|x| x.2))?,
                    w2: emit_q8(p, d.dim, d.dense_inter, dense.map(|x| x.3))?,
                },
            })
        }
        ChannelMixerSpec::SparseMoe { .. } => {
            let cur = *moe_idx;
            *moe_idx += 1;
            let (conn, norm, moe) = match pffn {
                Some(PreparedFfn::Moe { conn, norm, moe }) => (Some(conn), Some(norm), Some(*moe)),
                None => (None, None, None),
                Some(_) => {
                    return Err(EngineError::Runtime(
                        "prepared FFN mismatch (expected MoE)".into(),
                    ))
                }
            };
            let conn = emit_wide_conn(p, conn.as_ref())?;
            let norm = emit_bytes(p, d.dim * 4, norm.as_deref())?;
            let weights = emit_moe(
                p,
                loader,
                d,
                (fp, true, Some(cur), hot_cap),
                moe,
                (Some(&mut *residency), persisted, &mut cold_layers[cur]),
            )?;
            Ok(NemoChonkFfnWeights::Moe {
                conn,
                norm,
                weights,
            })
        }
    }
}

fn emit_trunk_block(
    p: &mut WeightPass<'_>,
    loader: &SafetensorsLoader,
    (cfg, layer, d): (&ModelConfig, &xedeek_core::arch::LayerPlan, &NemoChonkDims),
    state: &StateArenaSlices,
    indices: &mut (usize, usize, usize),
    (hot_cap, residency, persisted, cold_layers): (
        usize,
        &mut ExpertResidencyTracker,
        Option<&PersistedHotOrder>,
        &mut [Option<OwnedLayerExperts>],
    ),
    prepared: Option<PreparedBlock>,
) -> Result<NemoChonkBlockWeights, EngineError> {
    let blk = cfg.nemochonk.blocks[layer.layer_idx as usize];
    let b = prepared.as_ref();
    let attn_conn = emit_wide_conn(p, b.map(|x| &x.attn_conn))?;
    let attn_norm = emit_bytes(p, d.dim * 4, b.map(|x| x.attn_norm.as_slice()))?;
    let mixer = match layer.token_mixer {
        TokenMixerSpec::Gdp { .. } => {
            let st = state.0[indices.0];
            indices.0 += 1;
            let pg = match b.map(|x| &x.mixer) {
                Some(PreparedMixer::Gdp(g)) => Some(g.as_ref()),
                None => None,
                Some(_) => {
                    return Err(EngineError::Runtime(
                        "prepared mixer mismatch (expected GDP)".into(),
                    ))
                }
            };
            NemoChonkMixerWeights::Gdp(emit_gdp(p, d, st, pg)?)
        }
        TokenMixerSpec::Gqa { .. } => {
            let st = state.1[indices.1];
            indices.1 += 1;
            let pd = match b.map(|x| &x.mixer) {
                Some(PreparedMixer::Dsa(ds)) => Some(ds.as_ref()),
                None => None,
                Some(_) => {
                    return Err(EngineError::Runtime(
                        "prepared mixer mismatch (expected DSA)".into(),
                    ))
                }
            };
            NemoChonkMixerWeights::Dsa(emit_dsa(p, d, st, pd)?)
        }
        ref other => {
            return Err(EngineError::InvalidInput(format!(
                "unsupported NemoChonk token mixer {other:?}"
            )))
        }
    };
    let fp = format!("layers.{}", blk.ffn_sublayer);
    let ffn = emit_trunk_ffn(
        p,
        loader,
        (&fp, &layer.channel_mixer, d),
        &mut indices.2,
        (hot_cap, residency, persisted, cold_layers),
        prepared.map(|x| x.ffn),
    )?;
    Ok(NemoChonkBlockWeights {
        attn_conn,
        attn_norm,
        mixer,
        ffn,
    })
}

fn emit_mtp(
    p: &mut WeightPass<'_>,
    loader: &SafetensorsLoader,
    d: &NemoChonkDims,
    mtp_state: Option<DsaStateSlices>,
    mtp_cold: &mut Option<OwnedLayerExperts>,
    prepared: Option<PreparedMtp>,
) -> Result<Option<MtpDeviceWeights>, EngineError> {
    if !d.has_mtp {
        return Ok(None);
    }
    let st = mtp_state
        .ok_or_else(|| EngineError::Runtime("missing allocated DSA state for MTP layer".into()))?;
    let m = prepared.as_ref();
    Ok(Some(MtpDeviceWeights {
        norm_e: emit_bytes(p, d.dim * 4, m.map(|x| x.norm_e.as_slice()))?,
        norm_h: emit_bytes(p, d.dim * 4, m.map(|x| x.norm_h.as_slice()))?,
        linear_e: emit_q8(p, d.dim, d.dim, m.map(|x| &x.linear_e))?,
        linear_h: emit_q8(p, d.dim, d.dim, m.map(|x| &x.linear_h))?,
        out_norm: emit_bytes(p, d.dim * 4, m.map(|x| x.out_norm.as_slice()))?,
        attn_norm: emit_bytes(p, d.dim * 4, m.map(|x| x.attn_norm.as_slice()))?,
        dsa: emit_dsa(p, d, st, m.map(|x| &x.dsa))?,
        ffn_norm: emit_bytes(p, d.dim * 4, m.map(|x| x.ffn_norm.as_slice()))?,
        moe: emit_moe(
            p,
            loader,
            d,
            ("mtp_layers.0", false, None, 0),
            prepared.map(|x| x.moe),
            (None, None, mtp_cold),
        )?,
    }))
}

/// Computes the exact dense weight VRAM footprint used to auto-size `hot_cap`.
fn estimate_dense_bytes(cfg: &ModelConfig, d: &NemoChonkDims) -> usize {
    let dim = d.dim;
    let q_dim = d.n_heads * d.head_dim;
    let dsa_bytes = q8_linear_bytes(q_dim + 2 * d.head_dim, dim)
        + q8_linear_bytes(dim, q_dim)
        + 2 * align_up(dim * 4)
        + 2 * align_up(d.idx_dim * 4)
        + q8_linear_bytes(d.idx_heads * d.idx_dim, dim)
        + q8_linear_bytes(d.idx_dim, dim)
        + q8_linear_bytes(d.idx_heads.next_multiple_of(16), dim);
    let moe_bytes = align_up(d.num_experts * dim * 2)
        + align_up(d.num_experts * 4)
        + q8_linear_bytes(d.latent, dim)
        + align_up(d.latent * 4)
        + q8_linear_bytes(dim, d.latent)
        + q8_linear_bytes(d.moe_inter, dim)
        + q8_linear_bytes(dim, d.moe_inter);
    let gdp_bytes = q8_linear_bytes(d.gdp_heads * 704, dim)
        + q8_linear_bytes(d.gdp_heads * 68, dim)
        + align_up(4 * d.gdp_heads * 704 * 4)
        + 2 * align_up(d.gdp_heads * 4)
        + align_up(d.gdp_heads * 64 * 4)
        + q8_linear_bytes(dim, d.gdp_heads * 64);

    let mut total = align_up(12) + align_up(dim * 4);
    for &blk in cfg.nemochonk.blocks.iter().take(d.num_blocks) {
        total += 3 * align_up(12) + align_up(dim * 4);
        total += match blk.mixer {
            NemoChonkMixerKind::Gdp => gdp_bytes,
            NemoChonkMixerKind::Dsa => dsa_bytes,
        };
        total += match blk.ffn {
            NemoChonkFfnKind::None => 0,
            NemoChonkFfnKind::Dense => {
                3 * align_up(12)
                    + align_up(dim * 4)
                    + q8_linear_bytes(d.dense_inter, dim)
                    + q8_linear_bytes(dim, d.dense_inter)
            }
            NemoChonkFfnKind::Moe => 4 * align_up(12) + 2 * align_up(dim * 4) + moe_bytes,
        };
    }
    if d.has_mtp {
        total += 6 * align_up(dim * 4) + 2 * q8_linear_bytes(dim, dim) + dsa_bytes + moe_bytes;
    }
    total
}

fn alloc_state_and_workspace(
    ctx: &L0Context,
    runtime: &mut L0Runtime,
    d: &NemoChonkDims,
) -> Result<
    (
        DeviceArena,
        StateArenaSlices,
        DeviceArena,
        NemoChonkWorkspace,
    ),
    EngineError,
> {
    let (st_planner, (gdp_p, dsa_p, mtp_p)) = plan_state_arena(d)?;
    let st_mat = st_planner.materialize(ctx)?;
    let state_slices = (
        st_mat.resolve_vec::<GdpStateSlices>(gdp_p)?,
        st_mat.resolve_vec::<DsaStateSlices>(dsa_p)?,
        mtp_p
            .map(|p| st_mat.resolve_layout::<DsaStateSlices>(p))
            .transpose()?,
    );
    let mut state_arena = st_mat.into_arena();
    {
        let list = runtime.compute()?;
        state_arena.for_each_slab_mut(|slab| list.fill_zero(slab, None, &[]))?;
        list.synchronize()?;
    }
    let (ws_planner, fixed_p, snaps_p) = plan_workspace_arena(d)?;
    let ws_mat = ws_planner.materialize(ctx)?;
    let ws = NemoChonkWorkspace {
        s: ws_mat.resolve_layout::<NemoChonkWsSlices>(fixed_p)?,
        d_gdp_snaps: ws_mat.resolve_vec::<GdpSnapSlices>(snaps_p)?,
        h_embed_stage: PinnedHostBuffer::alloc_aligned(ctx, d.prefill_chunk_m.max(6) * d.dim * 2)?,
        h_gdp_ckpt_stage: PinnedHostBuffer::alloc_aligned(
            ctx,
            d.gdp_rec_bytes().max(d.gdp_conv_bytes()).max(256),
        )?,
    };
    Ok((state_arena, state_slices, ws_mat.into_arena(), ws))
}

type LoadedWeightBundle = (
    DeviceArena,
    DevSlice,
    DevSlice,
    Vec<NemoChonkBlockWeights>,
    Option<MtpLayerDevice>,
    MoeExecutor,
);

type BudgetResidency = (
    u64,
    usize,
    Option<std::path::PathBuf>,
    Option<PersistedHotOrder>,
    ExpertResidencyTracker,
);

fn plan_budget_and_residency(
    ctx: &L0Context,
    (cfg, dims, fixed_other): (&ModelConfig, &NemoChonkDims, u64),
    fingerprint: &str,
    opts: &NemoChonkLoadOptions,
) -> Result<BudgetResidency, EngineError> {
    let fixed_vram = fixed_other + (estimate_dense_bytes(cfg, dims) + 128 * 1024 * 1024) as u64;
    let (vram_cap_bytes, hot_cap) = plan_moe_vram_budget(
        ctx,
        fixed_vram,
        (dims.num_moe * dims.expert_lens().total_bytes()) as u64,
        dims.num_experts,
        opts.hot_experts_per_layer,
        opts.vram_cap_bytes,
        opts.vram_headroom_bytes,
        0,
    );
    let (hot_order_path, persisted, residency) = init_eplb_residency(
        opts.kv_cache_dir
            .as_deref()
            .filter(|_| dims.num_moe > 0 && hot_cap > 0 && hot_cap < dims.num_experts),
        fingerprint,
        dims.num_moe,
        dims.num_experts,
        ExpertResidencyConfig {
            num_layers: dims.num_moe.max(1) as u32,
            num_experts: dims.num_experts as u32,
            hot_capacity: hot_cap as u32,
            ..Default::default()
        },
    )?;
    Ok((
        vram_cap_bytes,
        hot_cap,
        hot_order_path,
        persisted,
        residency,
    ))
}

enum StageTask {
    Tail,
    Block(usize),
    Mtp,
}

type PassOutput = (
    DevSlice,
    DevSlice,
    Vec<NemoChonkBlockWeights>,
    Option<MtpDeviceWeights>,
);

fn run_pass_reserve(
    p: &mut WeightPass<'_>,
    loader: &SafetensorsLoader,
    (cfg, plan, dims): (&ModelConfig, &ModelPlan, &NemoChonkDims),
    state_slices: &StateArenaSlices,
    (hot_cap, residency, persisted, cold_opts, mtp_cold): (
        usize,
        &mut ExpertResidencyTracker,
        Option<&PersistedHotOrder>,
        &mut [Option<OwnedLayerExperts>],
        &mut Option<OwnedLayerExperts>,
    ),
) -> Result<PassOutput, EngineError> {
    let readout_w = emit_bytes(p, 12, None)?;
    let final_norm = emit_bytes(p, dims.dim * 4, None)?;
    let mut blocks = Vec::with_capacity(plan.layers.len());
    let mut indices = (0usize, 0usize, 0usize);
    for layer in &plan.layers {
        blocks.push(emit_trunk_block(
            p,
            loader,
            (cfg, layer, dims),
            state_slices,
            &mut indices,
            (hot_cap, residency, persisted, cold_opts),
            None,
        )?);
    }
    let mtp_w = emit_mtp(p, loader, dims, state_slices.2, mtp_cold, None)?;
    Ok((readout_w, final_norm, blocks, mtp_w))
}

fn run_pass_upload_pipelined(
    p: &mut WeightPass<'_>,
    (source, loader): (&CheckpointSource, &SafetensorsLoader),
    (cfg, plan, dims): (&ModelConfig, &ModelPlan, &NemoChonkDims),
    state_slices: &StateArenaSlices,
    (hot_cap, residency, persisted, cold_opts, mtp_cold): (
        usize,
        &mut ExpertResidencyTracker,
        Option<&PersistedHotOrder>,
        &mut [Option<OwnedLayerExperts>],
        &mut Option<OwnedLayerExperts>,
    ),
    workers: usize,
) -> Result<PassOutput, EngineError> {
    let mut tasks = Vec::with_capacity(plan.layers.len() + 2);
    tasks.push(StageTask::Tail);
    for idx in 0..plan.layers.len() {
        tasks.push(StageTask::Block(idx));
    }
    if dims.has_mtp {
        tasks.push(StageTask::Mtp);
    }
    let mut readout_w = DevSlice::null();
    let mut final_norm = DevSlice::null();
    let mut blocks = Vec::with_capacity(plan.layers.len());
    let mut mtp_w = None;
    let mut indices = (0usize, 0usize, 0usize);
    let mut next_block_idx = 0usize;

    run_bounded_pipeline(
        tasks,
        COLD_LOAD_PIPELINE_DEPTH,
        |task| -> Result<PreparedStage, EngineError> {
            match task {
                StageTask::Tail => Ok(PreparedStage::Tail {
                    readout_w: load_wide_vec(
                        loader,
                        "wide_residual_readout.read_logit",
                        sigmoid_f32,
                    )?,
                    final_norm: load_norm_bytes(source, "norm.weight")?,
                }),
                StageTask::Block(idx) => Ok(PreparedStage::Block(Box::new(prepare_trunk_block(
                    source,
                    loader,
                    cfg,
                    &plan.layers[idx],
                    dims,
                    workers,
                )?))),
                StageTask::Mtp => Ok(PreparedStage::Mtp(Box::new(prepare_mtp(
                    source, loader, dims, workers,
                )?))),
            }
        },
        |stage| match stage {
            PreparedStage::Tail {
                readout_w: rw,
                final_norm: fnm,
            } => {
                readout_w = emit_bytes(p, 12, Some(&rw))?;
                final_norm = emit_bytes(p, dims.dim * 4, Some(&fnm))?;
                Ok(())
            }
            PreparedStage::Block(blk) => {
                let layer = &plan.layers[next_block_idx];
                next_block_idx += 1;
                blocks.push(emit_trunk_block(
                    p,
                    loader,
                    (cfg, layer, dims),
                    state_slices,
                    &mut indices,
                    (hot_cap, residency, persisted, cold_opts),
                    Some(*blk),
                )?);
                Ok(())
            }
            PreparedStage::Mtp(mtp) => {
                mtp_w = emit_mtp(p, loader, dims, state_slices.2, mtp_cold, Some(*mtp))?;
                Ok(())
            }
        },
    )?;
    Ok((readout_w, final_norm, blocks, mtp_w))
}

fn load_weights_and_exec(
    ctx: &L0Context,
    runtime: &mut L0Runtime,
    (source, loader): (&CheckpointSource, &SafetensorsLoader),
    (cfg, plan, dims): (&ModelConfig, &ModelPlan, &NemoChonkDims),
    state_slices: &StateArenaSlices,
    (hot_cap, mut residency, persisted): (
        usize,
        ExpertResidencyTracker,
        Option<&PersistedHotOrder>,
    ),
    opts: &NemoChonkLoadOptions,
) -> Result<LoadedWeightBundle, EngineError> {
    let mut cold_opts: Vec<Option<OwnedLayerExperts>> = (0..dims.num_moe).map(|_| None).collect();
    let mut mtp_cold: Option<OwnedLayerExperts> = None;
    let workers = cold_load_worker_count();
    let tp = run_two_pass(
        ctx,
        runtime.compute()?,
        DeviceArena::new(),
        Some(source),
        (1, 1),
        |p| {
            if p.is_upload() {
                run_pass_upload_pipelined(
                    p,
                    (source, loader),
                    (cfg, plan, dims),
                    state_slices,
                    (
                        hot_cap,
                        &mut residency,
                        persisted,
                        &mut cold_opts,
                        &mut mtp_cold,
                    ),
                    workers,
                )
            } else {
                run_pass_reserve(
                    p,
                    loader,
                    (cfg, plan, dims),
                    state_slices,
                    (
                        hot_cap,
                        &mut residency,
                        persisted,
                        &mut cold_opts,
                        &mut mtp_cold,
                    ),
                )
            }
        },
    )?;
    let (readout_w, final_norm, blocks, mtp_w) = tp.value;
    let cold_layers = cold_opts
        .into_iter()
        .enumerate()
        .map(|(i, c)| {
            c.ok_or_else(|| EngineError::Runtime(format!("missing loaded cold MXFP4 layer {i}")))
        })
        .collect::<Result<Vec<_>, _>>()?;
    let mtp = mtp_w
        .map(|w| {
            let cold = mtp_cold.ok_or_else(|| {
                EngineError::Runtime("missing loaded MTP cold MXFP4 layer".into())
            })?;
            Ok::<_, EngineError>(MtpLayerDevice { w, cold })
        })
        .transpose()?;
    let moe_cfg = MoeExecConfig {
        num_moe_layers: dims.num_moe,
        hidden: dims.latent,
        activation: MoeActivation::ClampedRelu2 {
            clamp_scale: cfg.nemochonk.relu2_clamp_scale,
        },
        mode: MoeExecMode::SplitPhase {
            max_groups: dims.max_groups(),
            eplb_max_m: 4,
        },
        ..MoeExecConfig::from_model_cfg(
            cfg,
            hot_cap,
            (ExpertQuant::Mxfp4G32, ExpertQuant::Mxfp4G32),
            dims.prefill_chunk_m,
            opts.enable_eplb && hot_cap > 0 && hot_cap < dims.num_experts,
        )
    };
    let moe_exec = MoeExecutor::new(
        ctx,
        runtime.compute()?,
        moe_cfg,
        residency,
        cold_layers,
        opts.cpu_threads,
        Vec::new(),
    )?;
    Ok((tp.arena, readout_w, final_norm, blocks, mtp, moe_exec))
}

fn init_runtime_and_head(
    source: &CheckpointSource,
    cfg: &ModelConfig,
    dims: &NemoChonkDims,
    opts: &NemoChonkLoadOptions,
) -> Result<
    (
        L0Context,
        L0Runtime,
        KernelCatalog,
        Vec<u8>,
        crate::lm_head::LmHeadDevice,
    ),
    EngineError,
> {
    let ctx = L0Context::new()?;
    let mut runtime = L0Runtime::new(ctx.clone());
    let catalog = KernelCatalog::load_units_from_dir(
        &ctx,
        &opts.kernels_dir,
        &[
            KernelUnit::GatedDeltanet,
            KernelUnit::NormsRope,
            KernelUnit::EmbedSample,
            KernelUnit::MoeW4a16,
            KernelUnit::Mxfp4,
            KernelUnit::NemoChonk,
        ],
    )?;
    let naming = TensorNamingSpec {
        embed_key: "tok_embeddings.weight".to_owned(),
        lm_head_key: Some("output.weight".to_owned()),
        ..TensorNamingSpec::default()
    };
    let lm_batch = if dims.has_mtp {
        NEMOCHONK_MTP_MAX_K + 1
    } else {
        1
    };
    let (embed_tokens_f16, lm_head) = load_embed_and_lm_head(
        source,
        &ctx,
        runtime.compute()?,
        Some(&naming),
        TensorDType::Q8_0,
        (1, 1),
        cfg,
        lm_batch,
    )?;
    Ok((ctx, runtime, catalog, embed_tokens_f16, lm_head))
}

fn open_nemochonk_nvme_cache(
    ctx: &L0Context,
    manifest_fp: &str,
    dims: &NemoChonkDims,
    opts: &NemoChonkLoadOptions,
) -> Result<(NvmeStateCache, Option<PinnedHostBuffer>), EngineError> {
    let stage_bytes = dims
        .dsa_kv_bytes()
        .max(dims.dsa_ik_bytes())
        .max(dims.gdp_rec_bytes())
        .clamp(256, NVME_STAGE_CAP_BYTES);
    NvmeStateCache::open_staged(
        (
            opts.kv_cache_dir.as_deref(),
            opts.kv_cache_disk_gb,
            opts.kv_cache_ttl_hours,
        ),
        nemochonk_nvme_fingerprint(manifest_fp, dims),
        ctx,
        stage_bytes,
    )
}

impl NemoChonkTarget {
    /// Loads a Mistral 5 (`NemoChonk`) HuggingFace Safetensors directory into hybrid VRAM + host RAM.
    pub fn load(hf_dir: &Path, opts: &NemoChonkLoadOptions) -> Result<Self, EngineError> {
        let t0 = Instant::now();
        let (manifest, source, plan, model_name) =
            open_routed_checkpoint(hf_dir, EngineRoute::NemoChonkSpecialized, "nemochonk-nano")?;
        let loader = source
            .as_safetensors()
            .ok_or_else(|| EngineError::Runtime("nemochonk-nano requires Safetensors".into()))?;
        let cfg = manifest.config;
        let has_mtp =
            opts.load_mtp && manifest.has_embedded_mtp && loader.has("mtp_layers.0.gate.weight");
        let dims = NemoChonkDims::from_config(&cfg, opts.max_ctx, opts.prefill_chunk_m, has_mtp);
        let (ctx, mut runtime, catalog, embed_tokens_f16, lm_head) =
            init_runtime_and_head(&source, &cfg, &dims, opts)?;
        let (state_arena, state_slices, ws_arena, ws) =
            alloc_state_and_workspace(&ctx, &mut runtime, &dims)?;
        let fixed_other = lm_head.vram_bytes()
            + (state_arena.total_reserved_bytes() + ws_arena.total_reserved_bytes()) as u64;
        let (vram_cap_bytes, hot_cap, hot_order_path, persisted, residency) =
            plan_budget_and_residency(
                &ctx,
                (&cfg, &dims, fixed_other),
                &manifest.fingerprint,
                opts,
            )?;
        let (nvme_cache, h_nvme_stage) =
            open_nemochonk_nvme_cache(&ctx, &manifest.fingerprint, &dims, opts)?;
        tracing::info!(
            model = %model_name, num_blocks = dims.num_blocks, num_gdp = dims.num_gdp,
            num_dsa = dims.num_dsa, num_moe = dims.num_moe, has_mtp = dims.has_mtp,
            hot_cap, num_experts = dims.num_experts,
            persisted_hot_order = persisted.is_some(),
            nvme_l2 = nvme_cache.enabled(),
            vram_cap_gib = format_args!("{:.2}", vram_cap_bytes as f64 / (1024.0 * 1024.0 * 1024.0)),
            "loading NemoChonk-Nano hybrid MXFP4_G32 weights"
        );
        let (weight_arena, readout_w, final_norm, blocks, mtp, moe_exec) = load_weights_and_exec(
            &ctx,
            &mut runtime,
            (&source, loader),
            (&cfg, &plan, &dims),
            &state_slices,
            (hot_cap, residency, persisted.as_ref()),
            opts,
        )?;
        let vram_used_bytes = lm_head.vram_bytes()
            + (weight_arena.total_reserved_bytes()
                + state_arena.total_reserved_bytes()
                + ws_arena.total_reserved_bytes()) as u64;
        let load_ms = t0.elapsed().as_secs_f64() * 1000.0;
        tracing::info!(
            model = %model_name,
            vram_used_gib = format_args!("{:.2}", vram_used_bytes as f64 / (1024.0 * 1024.0 * 1024.0)),
            hot_cap, load_ms = format_args!("{load_ms:.1}"),
            "NemoChonkTarget ready"
        );
        let mtp_draft_k = opts.mtp_draft_k.clamp(1, NEMOCHONK_MTP_MAX_K);
        let mtp_ctrl = MtpAdaptiveKController::new(opts.mtp_adaptive_k, mtp_draft_k)
            .with_initial_timings(39.0, 55.0, 14.0, 4.9, 4.5);
        Ok(Self {
            model_name,
            cfg,
            runtime,
            catalog,
            embed_tokens_f16,
            max_ctx: dims.max_ctx,
            prefill_chunk_m: dims.prefill_chunk_m,
            weight_arena,
            state_arena,
            ws_arena,
            readout_w,
            final_norm,
            lm_head,
            blocks,
            moe_exec,
            hot_order_path,
            mtp,
            mtp_seq_pos: 0,
            mtp_ctrl,
            mtp_draft_k,
            ws,
            vram_used_bytes,
            vram_cap_bytes,
            load_ms,
            seq_pos: 0,
            cached_tokens: Vec::new(),
            gdp_checkpoint_len: 0,
            gdp_checkpoint_bytes: Vec::new(),
            mtp_checkpoint_len: 0,
            mtp_checkpoint_h_last: Vec::new(),
            nvme_cache,
            h_nvme_stage,
        })
    }
}

#[cfg(test)]
mod tests {
    use xedeek_core::{
        ModelConfig, ModelFamily, NemoChonkBlock, NemoChonkConfig, NemoChonkFfnKind,
        NemoChonkMixerKind,
    };

    use super::super::NemoChonkDims;
    use super::estimate_dense_bytes;

    fn test_dims(has_mtp: bool) -> (ModelConfig, NemoChonkDims) {
        let mut nc = NemoChonkConfig {
            num_blocks: 10,
            num_sublayers: 18,
            gdp_num_heads: 24,
            gdp_qk_head_dim: 128,
            gdp_v_head_dim: 64,
            dsa_topk: 2048,
            dsa_idx_heads: 4,
            dsa_idx_head_dim: 128,
            moe_latent_dim: 768,
            ..NemoChonkConfig::default()
        };
        for (i, slot) in nc.blocks.iter_mut().enumerate().take(10) {
            *slot = NemoChonkBlock {
                mixer: if i == 4 || i == 9 {
                    NemoChonkMixerKind::Dsa
                } else {
                    NemoChonkMixerKind::Gdp
                },
                ffn: match i {
                    0 => NemoChonkFfnKind::Dense,
                    9 => NemoChonkFfnKind::None,
                    _ => NemoChonkFfnKind::Moe,
                },
                mixer_sublayer: (i * 2) as u8,
                ffn_sublayer: (i * 2 + 1) as u8,
            };
        }
        let mut cfg = ModelConfig::qwen38_flash_next();
        cfg.family = ModelFamily::NemoChonk;
        cfg.num_hidden_layers = nc.num_blocks;
        cfg.hidden_size = 3072;
        cfg.intermediate_size = 9216;
        cfg.moe.moe_intermediate_size = 1536;
        cfg.num_attention_heads = 16;
        cfg.num_key_value_heads = 1;
        cfg.head_dim = 256;
        cfg.moe.num_experts = 128;
        cfg.moe.num_experts_per_tok = 8;
        cfg.mtp.depth = if has_mtp { 3 } else { 0 };
        cfg.max_position_embeddings = 32_768;
        cfg.nemochonk = nc;
        cfg.validate().unwrap();
        let dims = NemoChonkDims::from_config(&cfg, 4096, 64, has_mtp);
        (cfg, dims)
    }

    #[test]
    fn estimate_dense_bytes_increases_with_mtp() {
        let (cfg_no, dims_no) = test_dims(false);
        let (cfg_yes, dims_yes) = test_dims(true);
        let (b_no, b_yes) = (
            estimate_dense_bytes(&cfg_no, &dims_no),
            estimate_dense_bytes(&cfg_yes, &dims_yes),
        );
        assert!(b_no > 0);
        assert!(b_yes > b_no);
    }
}
