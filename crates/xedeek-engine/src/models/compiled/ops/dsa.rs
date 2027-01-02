//! Stateless Dynamic Sparse Attention (`DSA` NoPE MQA-1 with Lightning Indexer, `O(1)` tiled
//! score/top-K selection, and `Q8_0` paged VRAM + Host-USM + NVMe `ColdBlockPool` KV backing)
//! shared by trunk `FusedOp::DsaAttention` and embedded Depth-3 MTP.

use std::cmp::Reverse;
use std::collections::BinaryHeap;
use std::path::Path;

use bytemuck::cast_slice;
use xedeek_core::quant::kv_q4::KvQuantMode;
use xedeek_core::{AttnGateType, ModelConfig};
use xedeek_gpu::{
    AttnKernels, ComputeSink, DeviceArena, DeviceBuffer, DsaIndexerScoresArgs, EventPool,
    FusedQknormRopeKvwriteParams, Gqa256Params, GqaSparseDecode256Params,
    GqaUsmSparseDecode256Params, ImmediateList, KernelCatalog, L0Context, L0Runtime,
    LayerNormF16Args, MiscKernels, NemoChonkKernels, PagedKvBufs, PinnedHostBuffer,
};

use crate::causal_target::{DevSlice, MAX_VERIFY_M};
use crate::kv::cold_pool::ColdBlockPool;
use crate::kv::paged::{kv_page_byte_strides, KvSlotAllocator, QsaLayerKvBuffers};
use crate::kv::tiered::host_sparse::{
    alloc_host_sparse_kv_slot, host_sparse_kv_vram_cap_for_layers, HostSparseKvPlan,
    QsaHostSparseKv,
};
use crate::kv::working_set::gather_kv_byte_pairs;
use crate::kv::KV_PAGE_TOKENS;
use crate::linear_dispatch::LinearWeight;
use crate::state::StateArena;
use crate::telemetry::op_profiler::OP_TAG_DSA_ATTN;
use crate::EngineError;

use super::super::ops::qsa::TieredKvDevice;
use super::super::{
    args, ws_slot, CompiledDispatchCtx, CompiledLoadOptions, CompiledWsSlices, DsaLayerWeights,
    TokenMixerWeights, WsSlot, DSA_IDENTITY_ROPE_HALF_ROT, DSA_IDENTITY_ROPE_POSITIONS,
    DSA_SCORE_TILE_TOKENS,
};

/// IEEE-754 FP32 -> order-preserving `u32` key matching `nc_float_to_ordered_u32` in ESIMD.
#[inline]
#[must_use]
pub(crate) const fn dsa_score_order_key(score: f32) -> u32 {
    let u = score.to_bits();
    if (u & 0x8000_0000) != 0 {
        !u
    } else {
        u ^ 0x8000_0000
    }
}

/// Computes the maximum KV tokens per indexer tile that fit inside `d_idx_scores` for `q_len` rows.
///
/// For `d_idx_scores = 128 * 8192 * 4 = 4 MiB` (`1,048,576` floats):
/// - `q_len = 1` (decode): `1,048,576` tokens (`1M`) in a single GPU tile;
/// - `q_len = 4` (MTP verify): `262,144` tokens (`256K`) in a single GPU tile;
/// - `q_len = 128` (prefill): `8,192` tokens per tile across arbitrary `max_ctx`.
#[inline]
#[must_use]
pub(crate) const fn dsa_score_tile_tokens(score_buf_bytes: usize, q_len: usize) -> usize {
    let q = if q_len == 0 { 1 } else { q_len };
    let cap = (score_buf_bytes / 4) / q;
    if cap == 0 {
        1
    } else {
        cap
    }
}

type TopKHeap = BinaryHeap<Reverse<(u32, Reverse<i32>)>>;

enum IndexerTopKResult {
    Dense,
    DeviceTopK,
    HostTopK(Vec<i32>),
}

/// Exact multi-tile running top-K selector matching `launch_dsa_radix_topk` bit-for-bit.
///
/// Ranks candidates by `(dsa_score_order_key(score) DESC, token_id ASC)` and emits the top-K
/// causal token IDs sorted in ascending token-ID order (or `0..causal_len` padded with `-1`
/// when `causal_len <= topk`).
pub(crate) struct TiledTopKMerger {
    q_len: usize,
    pos_start: usize,
    topk: usize,
    heaps: Vec<TopKHeap>,
}

impl TiledTopKMerger {
    #[must_use]
    pub(crate) fn new(q_len: usize, pos_start: usize, topk: usize) -> Self {
        let heaps = (0..q_len)
            .map(|_| BinaryHeap::with_capacity(topk.saturating_add(1)))
            .collect();
        Self {
            q_len,
            pos_start,
            topk,
            heaps,
        }
    }

    /// Incorporates one tile of `[q_len, tile_len]` scores covering KV positions
    /// `[tile_start .. tile_start + tile_len)`.
    pub(crate) fn merge_tile(&mut self, tile_start: usize, tile_len: usize, tile_scores: &[f32]) {
        if self.topk == 0 || tile_len == 0 {
            return;
        }
        for (q_idx, heap) in self.heaps.iter_mut().enumerate().take(self.q_len) {
            let causal_end = self.pos_start + q_idx + 1;
            if tile_start >= causal_end {
                continue;
            }
            let valid_len = tile_len.min(causal_end - tile_start);
            let row = &tile_scores[q_idx * tile_len..q_idx * tile_len + valid_len];
            for (local_k, &score) in row.iter().enumerate() {
                let tok_id = (tile_start + local_k) as i32;
                let cand = (dsa_score_order_key(score), Reverse(tok_id));
                if heap.len() < self.topk {
                    heap.push(Reverse(cand));
                } else if let Some(mut worst) = heap.peek_mut() {
                    if cand > worst.0 {
                        *worst = Reverse(cand);
                    }
                }
            }
        }
    }

    /// Writes `[q_len, topk]` selected causal token IDs (ascending per row) into `out`.
    pub(crate) fn finish_into(&mut self, out: &mut [i32]) {
        for (q_idx, heap) in self.heaps.iter_mut().enumerate().take(self.q_len) {
            let causal_len = self.pos_start + q_idx + 1;
            let dst = &mut out[q_idx * self.topk..(q_idx + 1) * self.topk];
            if causal_len <= self.topk {
                for (i, slot) in dst.iter_mut().enumerate() {
                    *slot = if i < causal_len { i as i32 } else { -1 };
                }
                heap.clear();
                continue;
            }
            let n = heap.len().min(self.topk);
            for slot in dst.iter_mut().take(n) {
                *slot = heap.pop().map_or(-1, |Reverse((_, Reverse(id)))| id);
            }
            dst[n..].fill(-1);
            dst[..n].sort_unstable();
            heap.clear();
        }
    }
}

/// Allocates a [`TieredKvDevice`] for all `num_dsa_layers` (`8` trunk + `1` MTP = `9`) DSA layers
/// with `Q8_0` (or configured `kv_quant`) paged VRAM capped at `host_sparse_kv_vram_cap_for_layers`
/// and automatic Host-USM + `ColdBlockPool` (`DirectBlockIo` NVMe) cold paging beyond the VRAM cap.
pub(crate) fn alloc_dsa_tiered_kv_device(
    cfg: &ModelConfig,
    num_dsa_layers: usize,
    (ctx, list): (&L0Context, &mut ImmediateList),
    (max_ctx, spill_root): (usize, &Path),
    opts: &CompiledLoadOptions,
) -> Result<TieredKvDevice, EngineError> {
    let floor = host_sparse_kv_vram_cap_for_layers(num_dsa_layers);
    let host_sparse = !opts.zero_host_kv && max_ctx > floor;
    let plan_ctx = if opts.zero_host_kv {
        max_ctx.min(floor)
    } else {
        max_ctx
    };
    let plan = HostSparseKvPlan::plan_with_layers_quant(
        cfg,
        num_dsa_layers,
        plan_ctx,
        host_sparse,
        opts.kv_quant,
    )?;
    let (vl, dev) = (plan.vram_layout, |n| DeviceBuffer::alloc_aligned(ctx, n));
    let kv_layers: Vec<_> = (0..vl.num_kv_layers)
        .map(|_| {
            Ok(args!(QsaLayerKvBuffers;
                k_pages: dev(vl.data_bytes_per_layer)?,
                v_pages: dev(vl.v_data_bytes_per_layer)?,
                k_scales: dev(vl.scale_elems_per_layer * 2)?,
                v_scales: dev(vl.v_scale_elems_per_layer * 2)?))
        })
        .collect::<Result<_, EngineError>>()?;
    let pt_vals: Vec<i32> = (0..vl.max_pages as i32).collect();
    let pt_b: &[u8] = cast_slice(&pt_vals);
    let mut pt_stage = PinnedHostBuffer::alloc_aligned(ctx, pt_b.len().max(64))?;
    pt_stage.write_bytes(pt_b)?;
    let mut d_pt = dev(vl.page_table_bytes.max(64))?;
    list.copy_h2d(&mut d_pt, &pt_stage, pt_b.len(), None, &[])?;
    list.synchronize()?;
    let host_sparse_kv = vec![plan
        .host_sparse_kv
        .then(|| {
            alloc_host_sparse_kv_slot(
                cfg,
                ctx,
                list,
                &plan,
                max_ctx,
                spill_root,
                opts.qsa_nvme_threshold_tokens,
                opts.qsa_cold_window_pages,
                opts.l4_working_set,
                None,
            )
        })
        .transpose()?];
    Ok(args!(TieredKvDevice;
        kv_layers: kv_layers,
        kv_quant: opts.kv_quant,
        qsa_vram_cap_tokens: plan.vram_cap_tokens,
        kv_alloc: KvSlotAllocator::new(vl.max_pages)?,
        kv_pool: None,
        d_kv_page_tables: vec![d_pt],
        host_sparse_kv: host_sparse_kv,
        mflashkv_overlay: None,
        ev_qsa_sync: EventPool::new(ctx, 1)?.create_event()?,
        h_dsa_stage: None,
        cow_scratch: None))
}

/// Uploads `O(1)` static DSA constants (`d_rope_cos = 1.0f`, `d_rope_sin = 0.0f`, and
/// `d_misc = [dsa_topk; chunk_m]`) into `ws_arena` once at model load.
pub(crate) fn init_dsa_ws_constants(
    ctx: &L0Context,
    list: &mut ImmediateList,
    ws_arena: &mut DeviceArena,
    ws: &CompiledWsSlices,
    dsa_topk: usize,
    chunk_m: usize,
) -> Result<(), EngineError> {
    let rope_elems = DSA_IDENTITY_ROPE_POSITIONS * DSA_IDENTITY_ROPE_HALF_ROT;
    let cos = vec![1.0f32; rope_elems];
    let sin = vec![0.0f32; rope_elems];
    let counts = vec![dsa_topk as i32; chunk_m];
    let stage_bytes = (rope_elems * 4).max(chunk_m * 4).max(64);
    let mut stage = PinnedHostBuffer::alloc_aligned(ctx, stage_bytes)?;
    for (dst, bytes) in [
        (ws.d_rope_cos, cast_slice(&cos)),
        (ws.d_rope_sin, cast_slice(&sin)),
        (ws.d_misc, cast_slice(&counts)),
    ] {
        stage.as_bytes_mut()[..bytes.len()].copy_from_slice(bytes);
        dst.copy_h2d(ws_arena, list, &stage, 0, bytes.len(), None, &[])?;
        list.synchronize()?;
    }
    Ok(())
}

/// Borrowed GPU arena bundle for stateless DSA and Latent MoE kernel dispatch.
pub(crate) struct DsaExecEnv<'a> {
    pub(crate) catalog: &'a KernelCatalog,
    pub(crate) cfg: &'a ModelConfig,
    pub(crate) weight_arena: &'a DeviceArena,
    pub(crate) ws_arena: &'a mut DeviceArena,
    pub(crate) ws: &'a CompiledWsSlices,
}

impl<'a> DsaExecEnv<'a> {
    pub(crate) fn from_ctx(ctx: &'a mut CompiledDispatchCtx<'_>) -> Self {
        args!(Self; catalog: ctx.catalog, cfg: ctx.cfg, weight_arena: ctx.weight_arena, ws_arena: ctx.ws_arena, ws: ctx.ws)
    }

    pub(crate) fn lin<S: ComputeSink + ?Sized>(
        &mut self,
        sink: &mut S,
        w: &LinearWeight,
        io: (DevSlice, DevSlice),
        m: i32,
    ) -> Result<(), EngineError> {
        Ok(w.linear_f16(self.catalog, sink, self.weight_arena, self.ws_arena, io, m)?)
    }
}

/// Resolves the FP16 Lightning Indexer K cache slice from `StateArena` for a DSA layer.
pub(crate) fn resolve_dsa_ik_state(
    state_arena: &StateArena,
    ik_id: usize,
    slot: usize,
) -> Result<DevSlice, EngineError> {
    state_arena
        .slice(ik_id, slot)
        .ok_or_else(|| EngineError::Runtime(format!("missing DSA IK StateArena id={ik_id}")))
}

/// Writes `Q8_0`/`K8V4`/`Q4_0` paged MQA-1 K/V via `GqaRope::qknorm_prope_kvwrite` using an `O(1)`
/// identity NoPE table (`cos=1, sin=0`) and page-table base shift `(pos_start / 64) * 4`.
fn dispatch_dsa_kvwrite_q8<S: ComputeSink + ?Sized>(
    env: &DsaExecEnv<'_>,
    sink: &mut S,
    dst_kv: PagedKvBufs,
    kv_quant: KvQuantMode,
    (m, pos_start): (i32, i32),
) -> Result<(), EngineError> {
    let base_page = (pos_start as usize) / KV_PAGE_TOKENS;
    let pos_rem = (pos_start as usize) % KV_PAGE_TOKENS;
    let p = FusedQknormRopeKvwriteParams {
        qkv: env.ws.d_qkv.addr(),
        q_norm: 0,
        k_norm: 0,
        rope_cos: env.ws.d_rope_cos.addr(),
        rope_sin: env.ws.d_rope_sin.addr(),
        q_out: env.ws.d_q_rot.addr(),
        k_pages: dst_kv.k_pages,
        k_scales: dst_kv.k_scales,
        v_pages: dst_kv.v_pages,
        v_scales: dst_kv.v_scales,
        page_table: dst_kv.page_table + (base_page * 4) as u64,
        pos_start_imm: pos_rem as i32,
        n_heads: env.cfg.num_attention_heads as i32,
        n_kv_heads: 1,
        ..Default::default()
    };
    Ok(AttnKernels::new(env.catalog).qknorm_prope_kvwrite(sink, &p, m, kv_quant, None, &[])?)
}

/// Writes DSA quantized paged K/V and FP16 Lightning Indexer K cache for `[pos_start..pos_start+m]`
/// (used by both full DSA mixer and embedded MTP KV-only prefill).
pub(crate) fn run_dsa_kv_and_indexer_k<S: ComputeSink + ?Sized>(
    env: &mut DsaExecEnv<'_>,
    sink: &mut S,
    dsa: &DsaLayerWeights,
    (dst_kv, kv_quant, ik_cache): (PagedKvBufs, KvQuantMode, DevSlice),
    (x_in, m, pos_start): (DevSlice, i32, i32),
) -> Result<(), EngineError> {
    let (id, ws) = (env.cfg.nemochonk.dsa_idx_head_dim as i32, *env.ws);
    env.lin(sink, &dsa.wqkv, (x_in, ws.d_qkv), m)?;
    sink.append_barrier()?;
    dispatch_dsa_kvwrite_q8(env, sink, dst_kv, kv_quant, (m, pos_start))?;
    env.lin(sink, &dsa.idx_wk, (x_in, ws.d_idx_k_raw), m)?;
    sink.append_barrier()?;
    let ik_dst = ik_cache
        .offset_bytes((pos_start as usize) * (id as usize) * 2)
        .addr();
    let ln = args!(LayerNormF16Args; x: ws.d_idx_k_raw.addr(), w: dsa.idx_k_norm_w.addr(),
        b: dsa.idx_k_norm_b.addr(), out: ik_dst, m: m, dim: id, eps: env.cfg.nemochonk.dsa_idx_norm_eps);
    Ok(MiscKernels::new(env.catalog).layernorm_f16(sink, &ln, None, &[])?)
}

fn dispatch_dsa_indexer_prep<S: ComputeSink + ?Sized>(
    env: &mut DsaExecEnv<'_>,
    sink: &mut S,
    dsa: &DsaLayerWeights,
    x_in: DevSlice,
    m: i32,
) -> Result<(), EngineError> {
    let nc_cfg = env.cfg.nemochonk;
    let (dim, ws) = (env.cfg.hidden_size as i32, *env.ws);
    let ln = args!(LayerNormF16Args; x: x_in.addr(), w: dsa.idx_q_norm_w.addr(),
        b: dsa.idx_q_norm_b.addr(), out: ws.d_idx_q_norm.addr(), m: m, dim: dim, eps: nc_cfg.dsa_idx_norm_eps);
    MiscKernels::new(env.catalog).layernorm_f16(sink, &ln, None, &[])?;
    sink.append_barrier()?;
    env.lin(sink, &dsa.idx_wq_b, (ws.d_idx_q_norm, ws.d_idx_q), m)?;
    env.lin(sink, &dsa.idx_weights_proj, (x_in, ws.d_idx_w), m)?;
    sink.append_barrier()?;
    Ok(())
}

fn dispatch_dsa_indexer_tile<S: ComputeSink + ?Sized>(
    env: &DsaExecEnv<'_>,
    sink: &mut S,
    ik_cache: DevSlice,
    (m, pos_start): (i32, i32),
    (tile_start, tile_len): (usize, usize),
) -> Result<(), EngineError> {
    let nc_cfg = env.cfg.nemochonk;
    let (ih, id, ws) = (
        nc_cfg.dsa_idx_heads as i32,
        nc_cfg.dsa_idx_head_dim as i32,
        *env.ws,
    );
    let sc = args!(DsaIndexerScoresArgs;
        iq: ws.d_idx_q.addr(),
        ik_cache: ik_cache.offset_bytes(tile_start * (id as usize) * 2).addr(),
        iw: ws.d_idx_w.addr(),
        scores_out: ws.d_idx_scores.addr(),
        q_len: m,
        kv_len: tile_len as i32,
        start_pos: pos_start - (tile_start as i32),
        score_stride: tile_len as i32,
        iw_stride: (ih as usize).next_multiple_of(16) as i32,
        inv_sqrt_hd: ((ih * id) as f32).sqrt().recip());
    Ok(NemoChonkKernels::new(env.catalog).dsa_indexer_scores(sink, &sc, None, &[])?)
}

fn dsa_score_buf_bytes(ws: &CompiledWsSlices) -> usize {
    let n = ws.d_idx_scores.alloc_bytes();
    if n == 0 {
        DSA_SCORE_TILE_TOKENS * 4
    } else {
        n
    }
}

fn run_dsa_indexer_topk_sink<S: ComputeSink + ?Sized>(
    env: &mut DsaExecEnv<'_>,
    sink: &mut S,
    dsa: &DsaLayerWeights,
    ik_cache: DevSlice,
    (x_in, m, pos_start): (DevSlice, i32, i32),
) -> Result<bool, EngineError> {
    let (total_len, dsa_topk) = (
        (pos_start + m) as usize,
        env.cfg.nemochonk.dsa_topk as usize,
    );
    if total_len <= dsa_topk {
        return Ok(false);
    }
    dispatch_dsa_indexer_prep(env, sink, dsa, x_in, m)?;
    let tile_cap = dsa_score_tile_tokens(dsa_score_buf_bytes(env.ws), m as usize);
    let nc = NemoChonkKernels::new(env.catalog);
    if total_len <= tile_cap {
        dispatch_dsa_indexer_tile(env, sink, ik_cache, (m, pos_start), (0, total_len))?;
        sink.append_barrier()?;
        nc.dsa_radix_topk(
            sink,
            env.ws.d_idx_scores.addr(),
            env.ws.d_idx_topk.addr(),
            m,
            pos_start,
            total_len as i32,
            dsa_topk as i32,
            None,
            &[],
        )?;
        return Ok(true);
    }
    let mut tile_start = 0usize;
    while tile_start < total_len {
        let tile_len = (total_len - tile_start).min(tile_cap);
        if tile_start > 0 {
            sink.append_barrier()?;
        }
        dispatch_dsa_indexer_tile(env, sink, ik_cache, (m, pos_start), (tile_start, tile_len))?;
        tile_start += tile_len;
    }
    Ok(true)
}

fn ensure_dsa_stage<'a>(
    slot: &'a mut Option<PinnedHostBuffer>,
    runtime: &mut L0Runtime,
    min_bytes: usize,
) -> Result<&'a mut PinnedHostBuffer, EngineError> {
    let need = min_bytes.max(64);
    if slot.as_ref().is_none_or(|b| b.len() < need) {
        runtime.synchronize_active()?;
        *slot = Some(runtime.alloc_pinned_aligned(need)?);
    }
    slot.as_mut()
        .ok_or_else(|| EngineError::Runtime("missing DSA staging buffer".into()))
}

/// Runs tiled DSA Lightning Indexer + exact running top-K on a live `L0Runtime`.
fn run_dsa_indexer_topk_live(
    env: &mut DsaExecEnv<'_>,
    runtime: &mut L0Runtime,
    h_stage: &mut Option<PinnedHostBuffer>,
    dsa: &DsaLayerWeights,
    ik_cache: DevSlice,
    (x_in, m, pos_start, force_topk): (DevSlice, i32, i32, bool),
) -> Result<IndexerTopKResult, EngineError> {
    let (total_len, dsa_topk) = (
        (pos_start + m) as usize,
        env.cfg.nemochonk.dsa_topk as usize,
    );
    if !force_topk && total_len <= dsa_topk {
        return Ok(IndexerTopKResult::Dense);
    }
    let tile_cap = dsa_score_tile_tokens(dsa_score_buf_bytes(env.ws), m as usize);
    {
        let list = runtime.compute()?;
        if total_len > dsa_topk {
            dispatch_dsa_indexer_prep(env, list, dsa, x_in, m)?;
        }
        if total_len <= tile_cap {
            if total_len > dsa_topk {
                dispatch_dsa_indexer_tile(env, list, ik_cache, (m, pos_start), (0, total_len))?;
                list.append_barrier()?;
            }
            NemoChonkKernels::new(env.catalog).dsa_radix_topk(
                list,
                env.ws.d_idx_scores.addr(),
                env.ws.d_idx_topk.addr(),
                m,
                pos_start,
                total_len as i32,
                dsa_topk as i32,
                None,
                &[],
            )?;
            return Ok(IndexerTopKResult::DeviceTopK);
        }
    }
    let m_u = m as usize;
    let score_bytes = m_u * tile_cap * 4;
    let topk_bytes = m_u * dsa_topk * 4;
    let stage = ensure_dsa_stage(h_stage, runtime, score_bytes.max(topk_bytes))?;
    let mut merger = TiledTopKMerger::new(m_u, pos_start as usize, dsa_topk);
    let mut tile_start = 0usize;
    while tile_start < total_len {
        let tile_len = (total_len - tile_start).min(tile_cap);
        let tile_bytes = m_u * tile_len * 4;
        {
            let list = runtime.compute()?;
            dispatch_dsa_indexer_tile(env, list, ik_cache, (m, pos_start), (tile_start, tile_len))?;
            list.append_barrier()?;
            env.ws
                .d_idx_scores
                .copy_d2h(env.ws_arena, list, stage, 0, tile_bytes, None, &[])?;
            list.synchronize()?;
        }
        let scores: &[f32] = cast_slice(&stage.as_bytes()[..tile_bytes]);
        merger.merge_tile(tile_start, tile_len, scores);
        tile_start += tile_len;
    }
    let mut host_ids = vec![-1i32; m_u * dsa_topk];
    merger.finish_into(&mut host_ids);
    stage.as_bytes_mut()[..topk_bytes].copy_from_slice(cast_slice(&host_ids));
    {
        let list = runtime.compute()?;
        env.ws
            .d_idx_topk
            .copy_h2d(env.ws_arena, list, stage, 0, topk_bytes, None, &[])?;
        // Sync before returning so the CCS/BCS H2D copy completes before `stage` can be reused.
        list.synchronize()?;
    }
    Ok(IndexerTopKResult::HostTopK(host_ids))
}

fn dispatch_dsa_vram_attn<S: ComputeSink + ?Sized>(
    env: &DsaExecEnv<'_>,
    sink: &mut S,
    kv: PagedKvBufs,
    kv_quant: KvQuantMode,
    (m, pos_start, is_sparse, row_counts_addr): (i32, i32, bool, u64),
) -> Result<(), EngineError> {
    let (nh, dsa_topk, ws) = (
        env.cfg.num_attention_heads as i32,
        env.cfg.nemochonk.dsa_topk as i32,
        *env.ws,
    );
    let attn = AttnKernels::new(env.catalog);
    if !is_sparse {
        let p = Gqa256Params {
            q_rot: ws.d_q_rot.addr(),
            attn_gate: 0,
            k_pages: kv.k_pages,
            k_scales: kv.k_scales,
            v_pages: kv.v_pages,
            v_scales: kv.v_scales,
            page_table: kv.page_table,
            out: ws.d_attn_out.addr(),
            m,
            pos_start_imm: pos_start,
            n_heads: nh,
            n_kv_heads: 1,
            ..Default::default()
        };
        if (m as usize) > MAX_VERIFY_M {
            return Ok(attn.gqa_prefill_256(sink, &p, AttnGateType::None, kv_quant)?);
        }
        return Ok(attn.gqa_decode_256_split(
            sink,
            &p,
            AttnGateType::None,
            kv_quant,
            ws.d_gqa_split_scratch.addr(),
            None,
            None,
            &[],
        )?);
    }
    let sp = GqaSparseDecode256Params {
        q_rot: ws.d_q_rot.addr(),
        attn_gate: 0,
        k_pages: kv.k_pages,
        k_scales: kv.k_scales,
        v_pages: kv.v_pages,
        v_scales: kv.v_scales,
        page_table: kv.page_table,
        row_slots: ws.d_idx_topk.addr(),
        row_counts: row_counts_addr,
        out: ws.d_attn_out.addr(),
        m,
        n_heads: nh,
        n_kv_heads: 1,
        row_slot_stride: dsa_topk,
        ..Default::default()
    };
    if (m as usize) > MAX_VERIFY_M {
        return Ok(attn.gqa_sparse_decode_256(
            sink,
            &sp,
            AttnGateType::None,
            kv_quant,
            None,
            &[],
        )?);
    }
    Ok(attn.gqa_sparse_decode_256_split(
        sink,
        &sp,
        AttnGateType::None,
        kv_quant,
        ws.d_gqa_split_scratch.addr(),
        None,
        &[],
    )?)
}

fn dispatch_dsa_usm_attn(
    env: &DsaExecEnv<'_>,
    list: &mut ImmediateList,
    (vram, host): (PagedKvBufs, PagedKvBufs),
    kv_quant: KvQuantMode,
    (q_off, out_off, m, vram_cap): (u64, u64, i32, usize),
    (row_slots, row_counts, stride): (u64, u64, i32),
) -> Result<(), EngineError> {
    let (nh, ws) = (env.cfg.num_attention_heads as i32, *env.ws);
    let p = GqaUsmSparseDecode256Params {
        q_rot: ws.d_q_rot.addr() + q_off,
        attn_gate: 0,
        k_pages_v: vram.k_pages,
        k_scales_v: vram.k_scales,
        v_pages_v: vram.v_pages,
        v_scales_v: vram.v_scales,
        page_table_v: vram.page_table,
        k_pages_h: host.k_pages,
        k_scales_h: host.k_scales,
        v_pages_h: host.v_pages,
        v_scales_h: host.v_scales,
        page_table_h: host.page_table,
        row_slots,
        row_counts,
        out: ws.d_attn_out.addr() + out_off,
        m,
        n_heads: nh,
        n_kv_heads: 1,
        row_slot_stride: stride,
        vram_cap_tokens: vram_cap as i32,
        ..Default::default()
    };
    let attn = AttnKernels::new(env.catalog);
    if (m as usize) > MAX_VERIFY_M {
        return Ok(attn.gqa_usm_sparse_decode_256(
            list,
            &p,
            AttnGateType::None,
            kv_quant,
            None,
            &[],
        )?);
    }
    Ok(attn.gqa_usm_sparse_decode_256_split(
        list,
        &p,
        AttnGateType::None,
        kv_quant,
        ws.d_gqa_split_scratch.addr(),
        None,
        &[],
    )?)
}

fn prepare_transition_row_counts_live(
    env: &mut DsaExecEnv<'_>,
    runtime: &mut L0Runtime,
    h_stage: &mut Option<PinnedHostBuffer>,
    (m, pos_start, dsa_topk): (usize, usize, usize),
) -> Result<u64, EngineError> {
    if pos_start + 1 >= dsa_topk {
        return Ok(env.ws.d_misc.addr());
    }
    let counts: Vec<i32> = (0..m)
        .map(|t| (pos_start + t + 1).min(dsa_topk) as i32)
        .collect();
    let bytes = m * 4;
    let stage = ensure_dsa_stage(h_stage, runtime, bytes)?;
    stage.as_bytes_mut()[..bytes].copy_from_slice(cast_slice(&counts));
    let list = runtime.compute()?;
    env.ws
        .d_qsa_count
        .copy_h2d(env.ws_arena, list, stage, 0, bytes, None, &[])?;
    list.synchronize()?;
    Ok(env.ws.d_qsa_count.addr())
}

fn read_dsa_topk_d2h(
    env: &DsaExecEnv<'_>,
    runtime: &mut L0Runtime,
    h_stage: &mut Option<PinnedHostBuffer>,
    m: usize,
    dsa_topk: usize,
) -> Result<Vec<i32>, EngineError> {
    let bytes = m * dsa_topk * 4;
    let stage = ensure_dsa_stage(h_stage, runtime, bytes)?;
    {
        let list = runtime.compute()?;
        env.ws
            .d_idx_topk
            .copy_d2h(env.ws_arena, list, stage, 0, bytes, None, &[])?;
        list.synchronize()?;
    }
    Ok(cast_slice::<u8, i32>(&stage.as_bytes()[..bytes]).to_vec())
}

fn collect_unique_cold_pages(ids: &[i32], vram_cap: usize) -> Vec<usize> {
    let mut pages: Vec<usize> = ids
        .iter()
        .filter_map(|&p| {
            (p >= 0 && (p as usize) >= vram_cap).then_some((p as usize) / KV_PAGE_TOKENS)
        })
        .collect();
    pages.sort_unstable();
    pages.dedup();
    pages
}

fn pack_dsa_nvme_stage_row(
    hsk: &mut QsaHostSparseKv,
    (dsa_idx, vram_cap, dims, strides): (usize, usize, (usize, usize), (usize, usize)),
    row: &[i32],
    remapped: &mut [i32],
) -> Result<PagedKvBufs, EngineError> {
    let pool = hsk
        .cold_pool
        .as_mut()
        .ok_or_else(|| EngineError::Runtime("missing DSA ColdBlockPool".into()))?;
    let mut cold_pos = Vec::new();
    let mut cold_map = std::collections::HashMap::new();
    for &p in row {
        if p >= 0 && (p as usize) >= vram_cap {
            cold_map.entry(p).or_insert_with(|| {
                cold_pos.push(p);
                cold_pos.len() - 1
            });
        }
    }
    let host_ro = [
        hsk.host_k_pages[dsa_idx].as_bytes(),
        hsk.host_v_pages[dsa_idx].as_bytes(),
        hsk.host_k_scales[dsa_idx].as_bytes(),
        hsk.host_v_scales[dsa_idx].as_bytes(),
    ];
    let mut st_b = [
        hsk.stage_k_pages.as_bytes_mut(),
        hsk.stage_v_pages.as_bytes_mut(),
        hsk.stage_k_scales.as_bytes_mut(),
        hsk.stage_v_scales.as_bytes_mut(),
    ];
    let (pk, ps) = strides;
    let (mut dk, mut dv, mut dks, mut dvs) =
        (vec![0u8; pk], vec![0u8; pk], vec![0u8; ps], vec![0u8; ps]);
    for (dst_idx, &p) in cold_pos.iter().enumerate() {
        let (lp, toff) = ((p as usize) / KV_PAGE_TOKENS, (p as usize) % KV_PAGE_TOKENS);
        pool.read_logical_planes(
            dsa_idx,
            lp,
            1,
            host_ro,
            &mut [&mut dk, &mut dv, &mut dks, &mut dvs],
        )?;
        gather_kv_byte_pairs([&dk, &dv, &dks, &dvs], &mut st_b, &[(toff, dst_idx)], dims)?;
    }
    let vram_base = pool.vram_cap_pages() * KV_PAGE_TOKENS;
    for (&p, dst) in row.iter().zip(remapped.iter_mut()) {
        *dst = if p < 0 || (p as usize) < vram_cap {
            p
        } else {
            (vram_base + cold_map[&p]) as i32
        };
    }
    hsk.kv_bufs(None, true)
}

fn prepare_dsa_nvme_chunk(
    hsk: &mut QsaHostSparseKv,
    (dsa_idx, pos_start, dsa_topk, vram_cap): (usize, usize, usize, usize),
    (dims, strides, lru_cap): ((usize, usize), (usize, usize), usize),
    raw_ids: &[i32],
    range: std::ops::Range<usize>,
    pages: &[usize],
) -> Result<(PagedKvBufs, Vec<i32>, Vec<i32>, bool), EngineError> {
    let chunk_m = range.len();
    let mut remapped = vec![-1i32; chunk_m * dsa_topk];
    let mut counts = vec![0i32; chunk_m];
    if pages.len() > lru_cap {
        let c = dsa_topk.min(pos_start + range.start + 1);
        counts[0] = c as i32;
        let row = &raw_ids[range.start * dsa_topk..range.start * dsa_topk + c];
        let kv =
            pack_dsa_nvme_stage_row(hsk, (dsa_idx, vram_cap, dims, strides), row, &mut remapped)?;
        return Ok((kv, remapped, counts, true));
    }
    let pool = hsk
        .cold_pool
        .as_mut()
        .ok_or_else(|| EngineError::Runtime("missing DSA ColdBlockPool".into()))?;
    let mut host_b = [
        hsk.host_k_pages[dsa_idx].as_bytes_mut(),
        hsk.host_v_pages[dsa_idx].as_bytes_mut(),
        hsk.host_k_scales[dsa_idx].as_bytes_mut(),
        hsk.host_v_scales[dsa_idx].as_bytes_mut(),
    ];
    pool.ensure_layer_pages_resident(dsa_idx, pages, &mut host_b)?;
    for (lr, r) in range.enumerate() {
        let c = (pos_start + r + 1).min(dsa_topk);
        counts[lr] = c as i32;
        let src_row = &raw_ids[r * dsa_topk..r * dsa_topk + c];
        pool.remap_positions_for_decode(
            dsa_idx,
            src_row,
            vram_cap,
            &mut remapped[lr * dsa_topk..lr * dsa_topk + c],
        )?;
    }
    Ok((hsk.kv_bufs(Some(dsa_idx), true)?, remapped, counts, false))
}

fn run_dsa_nvme_sparse_attn(
    env: &mut DsaExecEnv<'_>,
    runtime: &mut L0Runtime,
    tkv: &mut TieredKvDevice,
    (dsa_idx, m, pos_start, vram_cap): (usize, usize, usize, usize),
    host_ids_opt: Option<Vec<i32>>,
) -> Result<(), EngineError> {
    let dsa_topk = env.cfg.nemochonk.dsa_topk as usize;
    let raw_ids = match host_ids_opt {
        Some(v) => v,
        None => read_dsa_topk_d2h(env, runtime, &mut tkv.h_dsa_stage, m, dsa_topk)?,
    };
    let (vram, kv_quant, q_row_bytes) = (
        tkv.paged_bufs(dsa_idx, 0),
        tkv.kv_quant,
        (env.cfg.q_dim() as usize) * 2,
    );
    let dims = (1usize, env.cfg.head_dim as usize);
    let strides = kv_page_byte_strides(kv_quant, 1, env.cfg.head_dim as usize);
    let _ = ensure_dsa_stage(&mut tkv.h_dsa_stage, runtime, m * dsa_topk * 4 + m * 4)?;
    let (hsk, up_stage) = (
        tkv.host_sparse_kv[0]
            .as_mut()
            .ok_or_else(|| EngineError::Runtime("missing DSA host_sparse_kv".into()))?,
        tkv.h_dsa_stage
            .as_mut()
            .ok_or_else(|| EngineError::Runtime("missing DSA staging buffer".into()))?,
    );
    let lru_cap = hsk.cold_pool.as_ref().map_or(0, ColdBlockPool::lru_cap);
    let all_pages = collect_unique_cold_pages(&raw_ids, vram_cap);
    let single_batch = all_pages.len() <= lru_cap;

    for ci in 0..if single_batch { 1 } else { m } {
        if ci > 0 {
            runtime.synchronize_active()?;
        }
        let range = if single_batch { 0..m } else { ci..ci + 1 };
        let chunk_m = range.len();
        let sub_pages;
        let pages = if single_batch {
            all_pages.as_slice()
        } else {
            sub_pages = collect_unique_cold_pages(
                &raw_ids[range.start * dsa_topk..range.end * dsa_topk],
                vram_cap,
            );
            sub_pages.as_slice()
        };
        let (host_kv, remapped, counts, used_stage) = prepare_dsa_nvme_chunk(
            hsk,
            (dsa_idx, pos_start, dsa_topk, vram_cap),
            (dims, strides, lru_cap),
            &raw_ids,
            range.clone(),
            pages,
        )?;
        let (idx_b, cnt_b) = (chunk_m * dsa_topk * 4, chunk_m * 4);
        up_stage.as_bytes_mut()[..idx_b].copy_from_slice(cast_slice(&remapped));
        up_stage.as_bytes_mut()[idx_b..idx_b + cnt_b].copy_from_slice(cast_slice(&counts));
        let list = runtime.compute()?;
        env.ws
            .d_idx_topk
            .copy_h2d(env.ws_arena, list, up_stage, 0, idx_b, None, &[])?;
        env.ws
            .d_qsa_count
            .copy_h2d(env.ws_arena, list, up_stage, idx_b, cnt_b, None, &[])?;
        list.synchronize()?;
        let row_off = (range.start * q_row_bytes) as u64;
        dispatch_dsa_usm_attn(
            env,
            list,
            (vram, host_kv),
            kv_quant,
            (row_off, row_off, chunk_m as i32, vram_cap),
            (
                env.ws.d_idx_topk.addr(),
                env.ws.d_qsa_count.addr(),
                dsa_topk as i32,
            ),
        )?;
        if used_stage {
            runtime.synchronize_active()?;
        }
    }
    Ok(())
}

/// Offline / stateless DSA mixer dispatcher (`wqkv` + Q8_0 paged KV write + IK write +
/// optional tiled indexer top-K + `GqaRope` MQA-256 attention + `wo`).
pub(crate) fn run_dsa_mixer_sink<S: ComputeSink + ?Sized>(
    env: &mut DsaExecEnv<'_>,
    sink: &mut S,
    dsa: &DsaLayerWeights,
    (kv_bufs, kv_quant, ik_cache): (PagedKvBufs, KvQuantMode, DevSlice),
    (x_in, y_out, m, pos_start): (DevSlice, DevSlice, i32, i32),
) -> Result<(), EngineError> {
    run_dsa_kv_and_indexer_k(
        env,
        sink,
        dsa,
        (kv_bufs, kv_quant, ik_cache),
        (x_in, m, pos_start),
    )?;
    sink.append_barrier()?;
    let is_sparse = run_dsa_indexer_topk_sink(env, sink, dsa, ik_cache, (x_in, m, pos_start))?;
    if is_sparse {
        sink.append_barrier()?;
    }
    let row_counts_addr = if (pos_start as usize) + 1 >= env.cfg.nemochonk.dsa_topk as usize {
        env.ws.d_misc.addr()
    } else {
        env.ws.d_qsa_count.addr()
    };
    dispatch_dsa_vram_attn(
        env,
        sink,
        kv_bufs,
        kv_quant,
        (m, pos_start, is_sparse, row_counts_addr),
    )?;
    sink.append_barrier()?;
    env.lin(sink, &dsa.wo, (env.ws.d_attn_out, y_out), m)
}

/// Live tiered DSA mixer dispatcher supporting in-VRAM `Q8_0` paged KV, Host-USM overflow,
/// `ColdBlockPool` (`DirectBlockIo` NVMe) cold paging, and multi-tile exact top-K merging.
pub(crate) fn run_dsa_mixer_live(
    env: &mut DsaExecEnv<'_>,
    runtime: &mut L0Runtime,
    tkv: &mut TieredKvDevice,
    (dsa, dsa_idx, ik_cache, allow_vram_prefix): (&DsaLayerWeights, usize, DevSlice, bool),
    (x_in, y_out, m, pos_start): (DevSlice, DevSlice, i32, i32),
) -> Result<(), EngineError> {
    let kv_quant = tkv.kv_quant;
    let migrated = tkv.is_host_migrated(0);
    let dst_kv = if migrated {
        let hsk = tkv.host_sparse_kv[0]
            .as_ref()
            .ok_or_else(|| EngineError::Runtime("missing DSA host_sparse_kv".into()))?;
        hsk.kv_bufs(Some(dsa_idx), false)?
    } else {
        tkv.paged_bufs(dsa_idx, 0)
    };
    {
        let list = runtime.compute()?;
        run_dsa_kv_and_indexer_k(
            env,
            list,
            dsa,
            (dst_kv, kv_quant, ik_cache),
            (x_in, m, pos_start),
        )?;
        list.append_barrier()?;
    }
    let sparse_res = run_dsa_indexer_topk_live(
        env,
        runtime,
        &mut tkv.h_dsa_stage,
        dsa,
        ik_cache,
        (x_in, m, pos_start, migrated),
    )?;
    let (m_u, pos_u, dsa_topk) = (
        m as usize,
        pos_start as usize,
        env.cfg.nemochonk.dsa_topk as usize,
    );
    if migrated {
        let cached_end = tkv.host_sparse_kv[0]
            .as_ref()
            .and_then(|h| h.slot_caches.get(dsa_idx))
            .map_or(0, |sc| (sc.max_cached_pos() + 1).max(0) as usize);
        let vram_cap = if allow_vram_prefix {
            tkv.qsa_vram_cap_tokens.min(cached_end).min(pos_u)
        } else {
            0
        };
        let is_nvme = tkv.host_sparse_kv[0]
            .as_ref()
            .is_some_and(QsaHostSparseKv::is_nvme_streaming);
        if is_nvme {
            let host_ids = match sparse_res {
                IndexerTopKResult::HostTopK(v) => Some(v),
                IndexerTopKResult::Dense | IndexerTopKResult::DeviceTopK => None,
            };
            run_dsa_nvme_sparse_attn(env, runtime, tkv, (dsa_idx, m_u, pos_u, vram_cap), host_ids)?;
        } else {
            let row_counts_addr = prepare_transition_row_counts_live(
                env,
                runtime,
                &mut tkv.h_dsa_stage,
                (m_u, pos_u, dsa_topk),
            )?;
            let vram = tkv.paged_bufs(dsa_idx, 0);
            let list = runtime.compute()?;
            list.append_barrier()?;
            dispatch_dsa_usm_attn(
                env,
                list,
                (vram, dst_kv),
                kv_quant,
                (0, 0, m, vram_cap),
                (env.ws.d_idx_topk.addr(), row_counts_addr, dsa_topk as i32),
            )?;
        }
    } else {
        let (is_sparse, row_counts_addr) = match sparse_res {
            IndexerTopKResult::Dense => (false, env.ws.d_misc.addr()),
            IndexerTopKResult::DeviceTopK | IndexerTopKResult::HostTopK(_) => (
                true,
                prepare_transition_row_counts_live(
                    env,
                    runtime,
                    &mut tkv.h_dsa_stage,
                    (m_u, pos_u, dsa_topk),
                )?,
            ),
        };
        let list = runtime.compute()?;
        if is_sparse {
            list.append_barrier()?;
        }
        dispatch_dsa_vram_attn(
            env,
            list,
            dst_kv,
            kv_quant,
            (m, pos_start, is_sparse, row_counts_addr),
        )?;
    }
    let list = runtime.compute()?;
    list.append_barrier()?;
    env.lin(list, &dsa.wo, (env.ws.d_attn_out, y_out), m)
}

pub(crate) fn dispatch_dsa_attention_sink<S: ComputeSink + ?Sized>(
    ctx: &mut CompiledDispatchCtx<'_>,
    sink: &mut S,
    (layer, dsa_idx, src, dst): (u16, u16, WsSlot, WsSlot),
) -> Result<(), EngineError> {
    let TokenMixerWeights::Dsa(dsa) = ctx.layers[layer as usize].token_mixer else {
        return Err(EngineError::Runtime(format!("layer {layer} missing DSA")));
    };
    let (slot, pos_start) = ctx.batch.slot_pos_at(0);
    let ik_id = *ctx
        .dsa_planes
        .get(dsa_idx as usize)
        .ok_or_else(|| EngineError::Runtime(format!("DSA plane {dsa_idx} OOB")))?;
    let ik_cache = resolve_dsa_ik_state(ctx.state_arena, ik_id, slot)?;
    let kv_bufs = ctx.kv.resolve(ctx.state_arena, dsa_idx as usize, slot)?;
    let kv_quant = ctx.kv.kv_quant();
    let (x_in, y_out, m) = (
        ws_slot(ctx.ws, src),
        ws_slot(ctx.ws, dst),
        ctx.batch.m() as i32,
    );
    sink.set_profile_tag(OP_TAG_DSA_ATTN);
    let mut env = DsaExecEnv::from_ctx(ctx);
    run_dsa_mixer_sink(
        &mut env,
        sink,
        &dsa,
        (kv_bufs, kv_quant, ik_cache),
        (x_in, y_out, m, pos_start as i32),
    )
}

pub(crate) fn dispatch_dsa_attention_live(
    ctx: &mut CompiledDispatchCtx<'_>,
    runtime: &mut L0Runtime,
    tkv: &mut TieredKvDevice,
    (layer, dsa_idx, src, dst): (u16, u16, WsSlot, WsSlot),
) -> Result<(), EngineError> {
    let TokenMixerWeights::Dsa(dsa) = ctx.layers[layer as usize].token_mixer else {
        return Err(EngineError::Runtime(format!("layer {layer} missing DSA")));
    };
    let (slot, pos_start) = ctx.batch.slot_pos_at(0);
    let ik_id = *ctx
        .dsa_planes
        .get(dsa_idx as usize)
        .ok_or_else(|| EngineError::Runtime(format!("DSA plane {dsa_idx} OOB")))?;
    let ik_cache = resolve_dsa_ik_state(ctx.state_arena, ik_id, slot)?;
    let (x_in, y_out, m) = (
        ws_slot(ctx.ws, src),
        ws_slot(ctx.ws, dst),
        ctx.batch.m() as i32,
    );
    runtime.compute()?.set_profile_tag(OP_TAG_DSA_ATTN);
    let mut env = DsaExecEnv::from_ctx(ctx);
    run_dsa_mixer_live(
        &mut env,
        runtime,
        tkv,
        (&dsa, dsa_idx as usize, ik_cache, true),
        (x_in, y_out, m, pos_start as i32),
    )
}
