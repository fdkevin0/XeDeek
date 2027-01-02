//! Stateless Quadratic Sparse Attention (`QSA-256`), split-K GQA-256, tiered VRAM/Host-USM/NVMe
//! KV backing (`TieredKvDevice`), and 3-layer `MFlashKV` lookahead scheduling.

use std::sync::Arc;

use crate::kv::mflashkv::MFlashKvOverlay;
use xedeek_core::quant::kv_q4::KvQuantMode;
use xedeek_core::{AttnGateType, ModelConfig};
use xedeek_gpu::{
    AttnKernels, ComputeSink, DevBufMut, DeviceArena, DeviceBuffer, Event, ImmediateList,
    KernelCatalog, L0Result, PagedKvBufs, PinnedHostBuffer, QsaIndexerPrepQkParams,
    QsaIndexerScoreTopkParams, TypedResidual, W4a16Kernels,
};

use crate::causal_target::DevSlice;
use crate::kv::paged::{
    dispatch_gqa_256, dispatch_qknorm_prope_kvwrite, KvSlotAllocator, QsaLayerKvBuffers,
};
use crate::kv::tiered::host_sparse::{
    ensure_slot_kv_backing, sparse_budget, FlashNextKvPool, QsaHostSparseKv,
};
use crate::kv::tiered::sparse_qsa::{
    mirror_vram_kv_pages_to_host as tiered_mirror_vram_kv,
    restore_vram_kv_prefix_from_host as tiered_restore_vram_kv, run_host_sparse_qsa,
    run_in_vram_sparse_qsa, stage_host_sparse_kv_layer, SlotPageTable,
};
use crate::kv::tiered::sparse_qsa_nvme::{SparseAttnRow, TieredKvEnv};
use crate::kv::KV_PAGE_TOKENS;
use crate::linear_dispatch::{
    dispatch_qkv_nvfp4_arena, LinearWeight, LinearWeightRef, WeightQuant,
};
use crate::telemetry::op_profiler::OP_TAG_QSA_ALL;
use crate::EngineError;

use super::super::{CompiledEngine, CompiledKvStore, CompiledWsSlices, ExecBatch};
use super::dhc::dispatch_linear_or_hc_inject;

/// Device weight slices for a Quadratic Sparse Attention (`QSA-256`) token-mixer layer.
#[derive(Debug, Clone, Copy, Default)]
pub struct QsaLayerDeviceWeights {
    pub(crate) qsa_idx: usize,
    pub(crate) qkv_quant: WeightQuant,
    pub(crate) qkv_w: DevSlice,
    pub(crate) qkv_s: DevSlice,
    pub(crate) qkv_gs: [f32; 3],
    pub(crate) gate_concat: bool,
    pub(crate) idx_concat: bool,
    pub(crate) gate_quant: WeightQuant,
    pub(crate) gate_w: DevSlice,
    pub(crate) gate_s: DevSlice,
    pub(crate) gate_gs: f32,
    pub(crate) q_norm: DevSlice,
    pub(crate) k_norm: DevSlice,
    pub(crate) o_proj: LinearWeight,
    pub(crate) idx_qk_quant: WeightQuant,
    pub(crate) idx_qk_w: DevSlice,
    pub(crate) idx_qk_s: DevSlice,
    pub(crate) idx_qk_gs: f32,
    pub(crate) idx_q_norm: DevSlice,
    pub(crate) idx_k_norm: DevSlice,
    pub(crate) idx_wt: DevSlice,
}

/// Tiered VRAM + optional Host-USM/NVMe sparse KV cache for `QSA-256` models.
pub(crate) struct TieredKvDevice {
    pub(crate) kv_layers: Vec<QsaLayerKvBuffers>,
    pub(crate) kv_quant: KvQuantMode,
    pub(crate) qsa_vram_cap_tokens: usize,
    pub(crate) kv_alloc: KvSlotAllocator,
    pub(crate) kv_pool: Option<FlashNextKvPool>,
    pub(crate) d_kv_page_tables: Vec<DeviceBuffer>,
    pub(crate) host_sparse_kv: Vec<Option<QsaHostSparseKv>>,
    pub(crate) mflashkv_overlay: Option<Arc<MFlashKvOverlay>>,
    pub(crate) ev_qsa_sync: Event,
    /// Reusable pinned host staging buffer for tiled DSA score D2H / top-K H2D transfers.
    pub(crate) h_dsa_stage: Option<PinnedHostBuffer>,
    /// Lazy 1-page device scratch buffer for same-buffer D2D COW tail copies (`max_batch_size > 1`).
    pub(crate) cow_scratch: Option<DeviceBuffer>,
}

impl TieredKvDevice {
    pub(crate) fn vram_bytes(&self) -> u64 {
        let kv_b: usize = self
            .kv_layers
            .iter()
            .map(|l| l.k_pages.len() + l.v_pages.len() + l.k_scales.len() + l.v_scales.len())
            .sum();
        let pt_b: usize = self.d_kv_page_tables.iter().map(DeviceBuffer::len).sum();
        (kv_b + pt_b) as u64
    }

    pub(crate) fn page_table_slot(&self, slot: usize) -> &[i32] {
        self.kv_pool
            .as_ref()
            .map_or_else(|| self.kv_alloc.page_table(), |p| p.pool.page_table(slot))
    }

    pub(crate) fn can_fit_slot(&self, slot: usize, total_tokens: usize) -> bool {
        let vram_need = total_tokens.min(self.qsa_vram_cap_tokens);
        self.kv_pool
            .as_ref()
            .map_or(vram_need <= self.qsa_vram_cap_tokens, |p| {
                p.pool.can_fit_tokens(slot, vram_need)
            })
    }

    pub(crate) fn paged_bufs(&self, qsa_idx: usize, slot: usize) -> PagedKvBufs {
        self.kv_layers[qsa_idx].paged_bufs(self.d_kv_page_tables[slot].device_addr())
    }

    pub(crate) fn sync_page_table_slot(
        &mut self,
        slot: usize,
        list: &mut ImmediateList,
    ) -> Result<(), EngineError> {
        let Some(pool) = self.kv_pool.as_mut() else {
            return Ok(());
        };
        pool.sync_page_table_slot(slot, &mut self.d_kv_page_tables[slot], list)
    }

    pub(crate) fn is_host_migrated(&self, slot: usize) -> bool {
        self.host_sparse_kv
            .get(slot)
            .and_then(Option::as_ref)
            .is_some_and(|h| h.migrated)
    }

    pub(crate) fn set_working_set_frozen(&mut self, frozen: bool) {
        for hsk in self.host_sparse_kv.iter_mut().flatten() {
            hsk.set_working_set_frozen(frozen);
        }
    }
}

/// Dispatches QSA input projections (`qkv`, optional `attn_gate`, optional `idx_qk`),
/// returning `(has_gate, has_idx)`.
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "single flat QSA QKV+gate+indexer projection dispatcher"
)]
pub(crate) fn dispatch_qsa_qkv_gate_idx<S: ComputeSink + ?Sized>(
    cat: &KernelCatalog,
    sink: &mut S,
    cfg: &ModelConfig,
    w_arena: &DeviceArena,
    ws_arena: &mut DeviceArena,
    ws: &CompiledWsSlices,
    qsa: &QsaLayerDeviceWeights,
    replay_idx: Option<DevBufMut<'_, u16>>,
    m: i32,
    use_planar_qkv: bool,
) -> L0Result<(bool, bool)> {
    let (has_gate, has_idx, m_u) = (
        qsa.gate_w.addr() != 0 && cfg.mixer.attn_gate_type != AttnGateType::None,
        qsa.idx_qk_w.addr() != 0,
        m as usize,
    );
    let (q_dim, qkv_dim, idx_dim, h) = (
        cfg.q_dim() as i32,
        cfg.qkv_dim() as i32,
        ((cfg.mixer.qsa_indexer_heads + 1) * cfg.mixer.qsa_indexer_head_dim) as i32,
        cfg.hidden_size as i32,
    );
    let nvfp4 = qsa.qkv_quant == WeightQuant::Nvfp4G16;
    sink.set_profile_tag(OP_TAG_QSA_ALL);
    if nvfp4 {
        let planar = (use_planar_qkv && ws.d_qkv_planar.addr() != 0).then_some(ws.d_qkv_planar);
        dispatch_qkv_nvfp4_arena(
            cat,
            ws_arena,
            sink,
            ws.d_norm.addr(),
            qsa.qkv_w.addr(),
            qsa.qkv_s.addr(),
            qsa.qkv_gs,
            ws.d_qkv,
            planar,
            m,
            q_dim,
            (qkv_dim - q_dim) / 2,
            h,
        )?;
    }
    let mut scope = ws_arena.disjoint_scope();
    let x = ws.d_norm.borrow_ref::<u16>(&mut scope, m_u * h as usize)?;
    let y_gate = has_gate
        .then(|| {
            ws.d_attn_gate
                .borrow_mut::<u16>(&mut scope, m_u * q_dim as usize)
        })
        .transpose()?;
    let y_idx = match replay_idx {
        Some(buf) => Some(buf),
        None => has_idx
            .then(|| {
                ws.d_qsa_idx_qk_f16
                    .borrow_mut::<u16>(&mut scope, m_u * idx_dim as usize)
            })
            .transpose()?,
    };
    let dense = |sink: &mut S, y: DevBufMut<'_, u16>, (q, w, s, gs, n)| {
        LinearWeightRef::from_slices(q, w_arena, w, s, gs, n, h)?.dispatch(
            cat,
            sink,
            x,
            y,
            TypedResidual::None,
            m,
        )
    };
    if !nvfp4 {
        let y_qkv = ws
            .d_qkv
            .borrow_mut::<u16>(&mut scope, m_u * qkv_dim as usize)?;
        if qsa.qkv_quant == WeightQuant::W4A16G128 {
            let (y1, n1) = y_gate
                .as_ref()
                .filter(|_| qsa.gate_concat)
                .map_or((0, 0), |g| (g.device_addr(), q_dim));
            let (y2, n2) = y_idx
                .as_ref()
                .filter(|_| qsa.idx_concat)
                .map_or((0, 0), |i| (i.device_addr(), idx_dim));
            let a = super::super::args!(xedeek_gpu::W4a16LinearSplitArgs; x: x.device_addr(),
                qweight: qsa.qkv_w.addr(), scales: qsa.qkv_s.addr(), y0: y_qkv.device_addr(), n0: qkv_dim,
                y1: y1, n1: n1, y2: y2, n2: n2, m: m, k: h);
            W4a16Kernels::new(cat).w4a16_linear_split(sink, &a, None, &[])?;
        } else {
            dense(
                sink,
                y_qkv,
                (qsa.qkv_quant, qsa.qkv_w, qsa.qkv_s, qsa.qkv_gs[0], qkv_dim),
            )?;
        }
    }
    for (concat, out, spec) in [
        (
            qsa.gate_concat,
            y_gate,
            (qsa.gate_quant, qsa.gate_w, qsa.gate_s, qsa.gate_gs, q_dim),
        ),
        (
            qsa.idx_concat,
            y_idx,
            (
                qsa.idx_qk_quant,
                qsa.idx_qk_w,
                qsa.idx_qk_s,
                qsa.idx_qk_gs,
                idx_dim,
            ),
        ),
    ] {
        if let (false, Some(out)) = (concat, out) {
            dense(sink, out, spec)?;
        }
    }
    Ok((has_gate, has_idx))
}

/// Dispatches QSA indexer `prep_qk` + `score_topk` (single-row prefill or batched decode/verify).
#[expect(
    clippy::too_many_arguments,
    reason = "shared QSA indexer prep+score helper"
)]
pub(crate) fn dispatch_qsa_indexer<S: ComputeSink + ?Sized>(
    cat: &KernelCatalog,
    sink: &mut S,
    cfg: &ModelConfig,
    ws: &CompiledWsSlices,
    qsa: &QsaLayerDeviceWeights,
    (idx_qk, k_idx_cache): (u64, DevSlice),
    (m, pos, budget, max_blocks): (i32, i32, i32, i32),
    batched: bool,
) -> L0Result<()> {
    let (comp, eps, attn) = (
        cfg.mixer.qsa_compress.max(1) as i32,
        cfg.rms_norm_eps,
        AttnKernels::new(cat),
    );
    let mut sp = super::super::pod!(QsaIndexerScoreTopkParams; q_idx = ws.d_qsa_q_idx.addr(),
        k_idx = k_idx_cache.addr(), head_weights = qsa.idx_wt.addr(), scores_scratch = ws.d_qsa_scores.addr(),
        out_indices = ws.d_qsa_indices.addr(), out_count = ws.d_qsa_count.addr(),
        compress = comp, budget = budget, use_relu = 1, scale = 1.0 / (128.0_f32).sqrt());
    let mut prep = super::super::pod!(QsaIndexerPrepQkParams; qk_f16 = idx_qk,
        q_norm = qsa.idx_q_norm.opt_addr().unwrap_or(0), k_norm = qsa.idx_k_norm.opt_addr().unwrap_or(0),
        q_idx_out = ws.d_qsa_q_idx.addr(), k_idx_cache = k_idx_cache.opt_addr().unwrap_or(0),
        m = m, pos_start_imm = pos, compress = comp, eps = eps);
    if batched {
        prep.k_idx_causal_out = ws.d_qsa_k_idx_causal.addr();
        attn.qsa_indexer_prep_qk_batched(sink, &prep)?;
        sink.append_barrier()?;
        (
            sp.k_idx_causal,
            sp.m,
            sp.pos_start_imm,
            sp.score_stride,
            sp.out_stride,
        ) = (ws.d_qsa_k_idx_causal.addr(), m, pos, max_blocks, budget);
        attn.qsa_indexer_score_topk_batched(sink, &sp, 0)
    } else {
        attn.qsa_indexer_prep_qk(sink, &prep)?;
        sink.append_barrier()?;
        sp.kv_len_imm = pos + m;
        attn.qsa_indexer_score_topk(sink, &sp, 0)
    }
}

/// Dispatches dense QSA `qknorm_prope_kvwrite[_with_idx]` + GQA-256 (`prefill` or `decode[_split]`).
pub(crate) fn dispatch_dense_qsa_attn<S: ComputeSink + ?Sized>(
    (cat, cfg, w_arena, ws, kv_quant): (
        &KernelCatalog,
        &ModelConfig,
        &DeviceArena,
        &CompiledWsSlices,
        KvQuantMode,
    ),
    sink: &mut S,
    qsa: &QsaLayerDeviceWeights,
    (qkv_addr, q_rot_addr, gate_addr, attn_out_addr, idx_qk_addr): (
        u64,
        u64,
        Option<u64>,
        u64,
        u64,
    ),
    (k_idx_cache, kv, rope): (DevSlice, PagedKvBufs, (u64, u64)),
    (max_ctx, sparse_bud, m, pos_start): (usize, usize, i32, i32),
    (has_idx, use_split_gqa): (bool, bool),
) -> Result<(), EngineError> {
    let idx =
        (has_idx && k_idx_cache.addr() != 0 && max_ctx > sparse_bud && cfg.mixer.qsa_compress > 0)
            .then_some((idx_qk_addr, qsa.idx_q_norm, qsa.idx_k_norm, k_idx_cache));
    dispatch_qknorm_prope_kvwrite(
        cat,
        sink,
        w_arena,
        cfg,
        (qsa.q_norm, qsa.k_norm),
        rope,
        (qkv_addr, q_rot_addr),
        (kv, kv_quant),
        idx,
        (m, pos_start),
    )?;
    sink.append_barrier()?;
    Ok(dispatch_gqa_256(
        cat,
        sink,
        cfg,
        (kv, kv_quant),
        (
            q_rot_addr,
            gate_addr,
            attn_out_addr,
            ws.d_gqa_split_scratch.addr(),
        ),
        (m, pos_start),
        cfg.mixer.attn_gate_type,
        use_split_gqa,
    )?)
}

#[inline]
pub(crate) fn qsa_row_strides(c: &ModelConfig) -> [usize; 3] {
    [
        c.q_dim() as usize * 2,
        c.qkv_dim() as usize * 2,
        ((c.mixer.qsa_indexer_heads + 1) * c.mixer.qsa_indexer_head_dim) as usize * 2,
    ]
}

#[inline]
pub(crate) fn qsa_row_addrs(
    [q_b, qkv_b, idx_b]: [usize; 3],
    ws: &CompiledWsSlices,
    has_gate: bool,
    idx_qk_base: Option<u64>,
    row_idx: usize,
) -> (u64, u64, Option<u64>, u64, u64) {
    let q_off = row_idx * q_b;
    let idx_qk = idx_qk_base.map_or(
        ws.d_qsa_idx_qk_f16.offset_bytes(row_idx * idx_b).addr(),
        |b| b + (row_idx * idx_b) as u64,
    );
    (
        ws.d_qkv.offset_bytes(row_idx * qkv_b).addr(),
        ws.d_q_rot.offset_bytes(q_off).addr(),
        has_gate.then_some(ws.d_attn_gate.offset_bytes(q_off).addr()),
        ws.d_attn_out.offset_bytes(q_off).addr(),
        idx_qk,
    )
}

macro_rules! tiered_env {
    ($e:expr, $tkv:expr, $slot:expr) => {{
        let d_pt = $tkv.d_kv_page_tables[$slot].device_addr();
        tiered_env!($e, $tkv, $slot, d_pt)
    }};
    ($e:expr, $tkv:expr, $slot:expr, $d_pt:expr) => {{
        let ws = $e.ws;
        let hsk = $tkv.host_sparse_kv[$slot]
            .as_mut()
            .ok_or_else(|| EngineError::Runtime("missing host_sparse_kv".into()))?;
        TieredKvEnv {
            cfg: &$e.cfg, kv_quant: $tkv.kv_quant, qsa_vram_cap_tokens: $tkv.qsa_vram_cap_tokens,
            catalog: &$e.catalog, runtime: &mut $e.runtime, ws_arena: &mut $e.ws_arena,
            ev_qsa_sync: &$tkv.ev_qsa_sync,
            scratch: [ws.d_qsa_indices, ws.d_qsa_count, ws.d_mlp_out],
            scratch_meta: (
                ws.d_q_rot.addr().saturating_sub(ws.d_mlp_out.addr()) as usize,
                ws.d_gqa_split_scratch.addr(),
            ),
            kv_layers: &mut $tkv.kv_layers, d_kv_page_table: $d_pt, hsk,
        }
    }};
}

impl CompiledEngine {
    #[inline]
    pub(crate) fn sparse_budget_for_engine(&self) -> usize {
        let cap = match &self.kv_store {
            CompiledKvStore::Tiered(tkv) => tkv.qsa_vram_cap_tokens,
            _ => self.vram_kv_tokens,
        };
        sparse_budget(&self.cfg, cap)
    }

    pub(crate) fn vram_cap_split(&self, slot: usize, pos: usize, len: usize) -> Option<usize> {
        let CompiledKvStore::Tiered(tkv) = &self.kv_store else {
            return None;
        };
        let cap = tkv.qsa_vram_cap_tokens;
        (tkv.host_sparse_kv
            .get(slot)
            .and_then(Option::as_ref)
            .is_some_and(|h| !h.migrated)
            && pos < cap
            && pos + len > cap)
            .then(|| cap - pos)
    }

    pub(crate) fn ensure_tiered_kv_backing_slot(
        &mut self,
        slot: usize,
        pos_start: usize,
        m: usize,
    ) -> Result<(), EngineError> {
        if let CompiledKvStore::Tiered(tkv) = &self.kv_store {
            let cap_end = (pos_start + m).min(tkv.qsa_vram_cap_tokens);
            let cap_start = pos_start.min(cap_end);
            self.radix_evict_for_write(slot, cap_start, cap_end);
        }
        let CompiledKvStore::Tiered(tkv) = &mut self.kv_store else {
            return Ok(());
        };
        let will_migrate = pos_start + m > tkv.qsa_vram_cap_tokens
            && tkv.host_sparse_kv[slot]
                .as_ref()
                .is_some_and(|h| !h.migrated);
        if will_migrate {
            if let Some(pc) = self.prefix_cache.as_mut() {
                pc.await_pending_snapshot_for_slot(slot)?;
            }
        }
        let CompiledKvStore::Tiered(tkv) = &mut self.kv_store else {
            return Ok(());
        };
        ensure_slot_kv_backing(
            &self.cfg,
            tkv.kv_quant,
            (self.max_ctx, tkv.qsa_vram_cap_tokens),
            &mut tkv.kv_layers,
            &mut tkv.cow_scratch,
            tkv.kv_pool.as_mut(),
            &mut tkv.kv_alloc,
            &mut tkv.d_kv_page_tables[slot],
            tkv.host_sparse_kv[slot].as_mut(),
            &mut self.runtime,
            slot,
            (pos_start, m),
        )
    }

    pub(crate) fn maybe_trigger_qsa_lookahead(
        &mut self,
        slot: usize,
        layer: usize,
        pos: usize,
    ) -> Result<(), EngineError> {
        let top_k = self.sparse_budget_for_engine().div_ceil(KV_PAGE_TOKENS);
        if let CompiledKvStore::Tiered(tkv) = &mut self.kv_store {
            if let Some(hsk) = tkv.host_sparse_kv.get_mut(slot).and_then(Option::as_mut) {
                if let (Some(la), Some(pool)) = (hsk.lookahead.as_mut(), hsk.cold_pool.as_mut()) {
                    let _ = la.on_trigger_layer(
                        layer,
                        hsk.decode_step,
                        pos + 1,
                        None,
                        top_k,
                        None,
                        pool,
                    )?;
                }
            }
        }
        Ok(())
    }

    fn with_tiered_kv<R>(
        &mut self,
        f: impl FnOnce(&mut Self, &mut TieredKvDevice) -> Result<R, EngineError>,
    ) -> Result<Option<R>, EngineError> {
        let CompiledKvStore::Tiered(mut tkv) =
            std::mem::replace(&mut self.kv_store, CompiledKvStore::empty_arena())
        else {
            return Ok(None);
        };
        let res = f(self, &mut tkv);
        self.kv_store = CompiledKvStore::Tiered(tkv);
        res.map(Some)
    }

    pub(crate) fn restore_vram_kv_prefix_from_host(
        &mut self,
        valid_end: usize,
    ) -> Result<(), EngineError> {
        self.with_tiered_kv(|e, tkv| {
            if tkv.host_sparse_kv[0].is_some() {
                let max_pages = tkv.kv_alloc.max_pages();
                tiered_restore_vram_kv(&mut tiered_env!(e, tkv, 0), max_pages, valid_end)?;
            }
            Ok(())
        })?;
        Ok(())
    }

    fn run_sparse_qsa_inner(
        &mut self,
        tkv: &mut TieredKvDevice,
        slot: usize,
        qsa: &QsaLayerDeviceWeights,
        (row, (qkv, idx_qk, k_idx)): (SparseAttnRow, (u64, u64, DevSlice)),
        host_mode: Option<(bool, bool)>,
    ) -> Result<(), EngineError> {
        let (ws, rope, max_ctx, budget, kv_quant) = (
            self.ws,
            self.rope_addrs_slot(slot),
            self.max_ctx,
            sparse_budget(&self.cfg, tkv.qsa_vram_cap_tokens),
            tkv.kv_quant,
        );
        let (cat, w_arena, cfg) = (&self.catalog, &self.weight_arena, &self.cfg);
        let kv_write =
            move |list: &mut ImmediateList, dst: PagedKvBufs, run_idx: bool, bud: usize| {
                let (mi, pi) = (row.m as i32, row.pos_start as i32);
                dispatch_qknorm_prope_kvwrite(
                    cat,
                    list,
                    w_arena,
                    cfg,
                    (qsa.q_norm, qsa.k_norm),
                    rope,
                    (qkv, row.q_rot),
                    (dst, kv_quant),
                    None,
                    (mi, pi),
                )?;
                if run_idx {
                    let max_blk = max_ctx
                        .div_ceil(cfg.mixer.qsa_compress.max(1) as usize)
                        .max(1) as i32;
                    dispatch_qsa_indexer(
                        cat,
                        list,
                        cfg,
                        &ws,
                        qsa,
                        (idx_qk, k_idx),
                        (mi, pi, bud as i32, max_blk),
                        true,
                    )?;
                }
                Ok(())
            };
        if let Some((has_idx, use_vram_prefix)) = host_mode {
            run_host_sparse_qsa(
                &mut tiered_env!(self, tkv, slot),
                qsa.qsa_idx,
                row,
                has_idx,
                use_vram_prefix,
                kv_write,
            )
        } else {
            let vram = tkv.paged_bufs(qsa.qsa_idx, slot);
            let sc = (
                ws.d_qsa_indices.addr(),
                ws.d_qsa_count.addr(),
                ws.d_gqa_split_scratch.addr(),
            );
            run_in_vram_sparse_qsa(
                (cat, cfg, kv_quant),
                self.runtime.compute()?,
                vram,
                sc,
                row,
                budget,
                kv_write,
            )
        }
    }

    fn projected_sparse_row(
        &self,
        qsa: &QsaLayerDeviceWeights,
        idx_qk_src: u64,
        pos_start: usize,
        rows: std::ops::Range<usize>,
    ) -> (SparseAttnRow, (u64, u64, DevSlice), bool) {
        let (c, k_idx) = (&self.cfg, self.qsa_k_idx_slot(qsa.qsa_idx, 0));
        let has_idx =
            c.mixer.qsa_indexer_heads > 0 && qsa.idx_qk_w.addr() != 0 && k_idx.addr() != 0;
        let has_gate = qsa.gate_w.addr() != 0 && c.mixer.attn_gate_type != AttnGateType::None;
        let mut st = qsa_row_strides(c);
        st[2] *= usize::from(has_idx);
        let (qkv, q_rot, gate, attn_out, idx_qk) =
            qsa_row_addrs(st, &self.ws, has_gate, Some(idx_qk_src), rows.start);
        (
            super::super::args!(SparseAttnRow; q_rot: q_rot, gate: gate, attn_out: attn_out, pos_start: pos_start + rows.start, m: rows.len()),
            (qkv, idx_qk, k_idx),
            has_idx,
        )
    }

    /// Runs live QSA layer across dense in-VRAM, sparse in-VRAM, host-sparse, and batched modes.
    pub(crate) fn run_live_qsa_layer(
        &mut self,
        qsa: &QsaLayerDeviceWeights,
        batch: ExecBatch<'_>,
        replay_idx_qk: Option<DevBufMut<'_, u16>>,
        flags: (bool, bool, bool, usize),
        fuse_hc: (bool, u64, i32),
    ) -> Result<(), EngineError> {
        self.with_tiered_kv(|e, tkv| {
            e.run_live_qsa_with_tkv(tkv, qsa, batch, replay_idx_qk, flags, fuse_hc)
        })?
        .ok_or_else(|| EngineError::Runtime("QsaAttention requires TieredKvDevice".into()))
    }

    fn run_qsa_o_proj(
        &mut self,
        qsa: &QsaLayerDeviceWeights,
        m_i: i32,
        fuse_hc: (bool, u64, i32),
    ) -> Result<(), EngineError> {
        let ws = self.ws;
        dispatch_linear_or_hc_inject(
            (&self.catalog, &self.weight_arena, &mut self.ws_arena, &ws),
            self.runtime.compute()?,
            ws.d_attn_out,
            &qsa.o_proj,
            m_i,
            fuse_hc,
        )
    }

    fn dispatch_dense_qsa_slot(
        &mut self,
        tkv: &TieredKvDevice,
        qsa: &QsaLayerDeviceWeights,
        slot: usize,
        addrs: (u64, u64, Option<u64>, u64, u64),
        (k_idx, bud, rows, pos): (DevSlice, usize, i32, i32),
        (has_idx, use_split): (bool, bool),
    ) -> Result<(), EngineError> {
        let (ws, rope) = (self.ws, self.rope_addrs_slot(slot));
        dispatch_dense_qsa_attn(
            (
                &self.catalog,
                &self.cfg,
                &self.weight_arena,
                &ws,
                tkv.kv_quant,
            ),
            self.runtime.compute()?,
            qsa,
            addrs,
            (k_idx, tkv.paged_bufs(qsa.qsa_idx, slot), rope),
            (self.max_ctx, bud, rows, pos),
            (has_idx, use_split),
        )
    }

    fn run_verify_or_tile_qsa(
        &mut self,
        tkv: &mut TieredKvDevice,
        qsa: &QsaLayerDeviceWeights,
        (pos_start, m, vram_prefix_m, bud): (usize, usize, usize, usize),
        (has_gate, has_idx, idx_qk_dst): (bool, bool, u64),
    ) -> Result<(), EngineError> {
        let (ws, qi) = (self.ws, qsa.qsa_idx);
        let host_mig = tkv.is_host_migrated(0);
        let vram_m = if host_mig { vram_prefix_m.min(m) } else { m };
        if host_mig && vram_m > 0 {
            tkv.kv_alloc.ensure_tokens(pos_start + vram_m)?;
        }
        let k_idx = self.qsa_k_idx_slot(qi, 0);
        let dense_m = if has_idx && k_idx.addr() != 0 {
            bud.saturating_sub(pos_start).min(vram_m)
        } else {
            vram_m
        };
        if dense_m > 0 {
            let addrs = (
                ws.d_qkv.addr(),
                ws.d_q_rot.addr(),
                has_gate.then_some(ws.d_attn_gate.addr()),
                ws.d_attn_out.addr(),
                idx_qk_dst,
            );
            self.dispatch_dense_qsa_slot(
                tkv,
                qsa,
                0,
                addrs,
                (k_idx, bud, dense_m as i32, pos_start as i32),
                (has_idx, true),
            )?;
        }
        if dense_m < vram_m {
            let (row, qkv_idx, _) =
                self.projected_sparse_row(qsa, idx_qk_dst, pos_start, dense_m..vram_m);
            self.run_sparse_qsa_inner(tkv, 0, qsa, (row, qkv_idx), None)?;
        }
        if host_mig {
            if vram_m > 0 {
                tiered_mirror_vram_kv(&mut tiered_env!(self, tkv, 0), qi, pos_start, vram_m)?;
            }
            if m > vram_m {
                let (row, qkv_idx, hi) =
                    self.projected_sparse_row(qsa, idx_qk_dst, pos_start, vram_m..m);
                self.run_sparse_qsa_inner(tkv, 0, qsa, (row, qkv_idx), Some((hi, true)))?;
            }
        }
        Ok(())
    }

    fn run_migrated_prefill_qsa(
        &mut self,
        tkv: &mut TieredKvDevice,
        qsa: &QsaLayerDeviceWeights,
        (slot, rm, pos_start, bud): (usize, usize, usize, usize),
        (has_gate, has_idx): (bool, bool),
    ) -> Result<(), EngineError> {
        let (ws, qi, m_i) = (self.ws, qsa.qsa_idx, rm as i32);
        let k_idx = self.qsa_k_idx_slot(qi, slot);
        if rm > crate::causal_target::MAX_VERIFY_M {
            let host_kv = tkv.host_sparse_kv[slot]
                .as_ref()
                .ok_or_else(|| EngineError::Runtime("missing host_sparse_kv".into()))?
                .kv_bufs(Some(qi), false)?;
            let (rope, list) = (self.rope_addrs_slot(slot), self.runtime.compute()?);
            dispatch_qknorm_prope_kvwrite(
                &self.catalog,
                list,
                &self.weight_arena,
                &self.cfg,
                (qsa.q_norm, qsa.k_norm),
                rope,
                (ws.d_qkv.addr(), ws.d_q_rot.addr()),
                (host_kv, tkv.kv_quant),
                None,
                (m_i, pos_start as i32),
            )?;
            if has_idx {
                dispatch_qsa_indexer(
                    &self.catalog,
                    list,
                    &self.cfg,
                    &ws,
                    qsa,
                    (ws.d_qsa_idx_qk_f16.addr(), k_idx),
                    (m_i, pos_start as i32, bud as i32, 0),
                    false,
                )?;
            }
            let n_base =
                self.stage_host_sparse_layer(tkv, slot, qi, pos_start, rm, has_idx)? as i32;
            dispatch_gqa_256(
                &self.catalog,
                self.runtime.compute()?,
                &self.cfg,
                (tkv.paged_bufs(qi, slot), tkv.kv_quant),
                (
                    ws.d_q_rot.addr(),
                    has_gate.then_some(ws.d_attn_gate.addr()),
                    ws.d_attn_out.addr(),
                    ws.d_gqa_split_scratch.addr(),
                ),
                (m_i, n_base),
                self.cfg.mixer.attn_gate_type,
                false,
            )?;
        } else if slot == 0 && tkv.kv_pool.is_none() {
            let (row, qkv_idx, hi) =
                self.projected_sparse_row(qsa, ws.d_qsa_idx_qk_f16.addr(), pos_start, 0..rm);
            self.run_sparse_qsa_inner(tkv, 0, qsa, (row, qkv_idx), Some((hi, true)))?;
        } else {
            let st = qsa_row_strides(&self.cfg);
            for ti in 0..rm {
                self.run_sparse_row_m1(
                    tkv,
                    qsa,
                    qsa_row_addrs(st, &ws, has_gate, None, ti),
                    k_idx,
                    (slot, pos_start + ti, true),
                )?;
            }
        }
        Ok(())
    }

    fn run_live_qsa_with_tkv(
        &mut self,
        tkv: &mut TieredKvDevice,
        qsa: &QsaLayerDeviceWeights,
        batch: ExecBatch<'_>,
        replay_idx_qk: Option<DevBufMut<'_, u16>>,
        (use_planar, use_split_gqa, target_tile, vram_prefix_m): (bool, bool, bool, usize),
        fuse_hc: (bool, u64, i32),
    ) -> Result<(), EngineError> {
        let (m, ws, qi) = (batch.m(), self.ws, qsa.qsa_idx);
        let (m_i, idx_qk_dst) = (
            m as i32,
            replay_idx_qk
                .as_ref()
                .map_or(ws.d_qsa_idx_qk_f16.addr(), DevBufMut::device_addr),
        );
        let is_verify_or_tile = replay_idx_qk.is_some() || target_tile;
        let (has_gate, has_idx) = dispatch_qsa_qkv_gate_idx(
            &self.catalog,
            self.runtime.compute()?,
            &self.cfg,
            &self.weight_arena,
            &mut self.ws_arena,
            &ws,
            qsa,
            replay_idx_qk,
            m_i,
            use_planar && !is_verify_or_tile,
        )?;
        let bud = sparse_budget(&self.cfg, tkv.qsa_vram_cap_tokens);
        if is_verify_or_tile {
            let ExecBatch::Single { pos_start, .. } = batch else {
                return Err(EngineError::Runtime(
                    "target QSA verify requires Single batch".into(),
                ));
            };
            self.run_verify_or_tile_qsa(
                tkv,
                qsa,
                (pos_start, m, vram_prefix_m, bud),
                (has_gate, has_idx, idx_qk_dst),
            )?;
            return self.run_qsa_o_proj(qsa, m_i, fuse_hc);
        }
        if let ExecBatch::Single {
            slot,
            m: rm,
            pos_start,
        } = batch
        {
            if rm > 1 && tkv.is_host_migrated(slot) {
                self.run_migrated_prefill_qsa(
                    tkv,
                    qsa,
                    (slot, rm, pos_start, bud),
                    (has_gate, has_idx),
                )?;
                return self.run_qsa_o_proj(qsa, m_i, (false, 0, 0));
            }
        }
        let (st, (iters, rows)) = (qsa_row_strides(&self.cfg), batch.iters_per_m());
        for bi in 0..iters {
            let (slot, pos) = batch.slot_pos_at(bi);
            let (a, k_idx, host_mig) = (
                qsa_row_addrs(st, &ws, has_gate, None, bi),
                self.qsa_k_idx_slot(qi, slot),
                tkv.is_host_migrated(slot),
            );
            if rows == 1 && (host_mig || (has_idx && k_idx.addr() != 0 && pos >= bud)) {
                self.run_sparse_row_m1(tkv, qsa, a, k_idx, (slot, pos, host_mig))?;
            } else {
                self.dispatch_dense_qsa_slot(
                    tkv,
                    qsa,
                    slot,
                    a,
                    (k_idx, bud, rows, pos as i32),
                    (has_idx, use_split_gqa || iters > 1),
                )?;
            }
        }
        self.run_qsa_o_proj(qsa, m_i, fuse_hc)
    }

    fn run_sparse_row_m1(
        &mut self,
        tkv: &mut TieredKvDevice,
        qsa: &QsaLayerDeviceWeights,
        a: (u64, u64, Option<u64>, u64, u64),
        k_idx: DevSlice,
        (slot, pos_start, host_mig): (usize, usize, bool),
    ) -> Result<(), EngineError> {
        let row = super::super::args!(SparseAttnRow; q_rot: a.1, gate: a.2, attn_out: a.3, pos_start: pos_start, m: 1);
        let hi =
            self.cfg.mixer.qsa_indexer_heads > 0 && qsa.idx_qk_w.addr() != 0 && k_idx.addr() != 0;
        self.run_sparse_qsa_inner(
            tkv,
            slot,
            qsa,
            (row, (a.0, a.4, k_idx)),
            host_mig.then_some((hi, false)),
        )
    }

    fn stage_host_sparse_layer(
        &mut self,
        tkv: &mut TieredKvDevice,
        slot: usize,
        qi: usize,
        pos_start: usize,
        rows_m: usize,
        use_idx: bool,
    ) -> Result<usize, EngineError> {
        let d_pt = tkv.d_kv_page_tables[slot].device_addr();
        let pt = if slot == 0 && tkv.kv_pool.is_none() {
            SlotPageTable::Contiguous
        } else if let Some(pool) = tkv.kv_pool.as_mut() {
            let stage = pool
                .h_pt_stage
                .get_mut(slot)
                .ok_or(EngineError::InvalidKvPlan(
                    "KV page table slot out of range",
                ))?;
            SlotPageTable::Pooled {
                pool: &mut pool.pool,
                stage,
                d_pt: &mut tkv.d_kv_page_tables[slot],
                slot,
            }
        } else {
            SlotPageTable::HostSlice(tkv.kv_alloc.page_table())
        };
        stage_host_sparse_kv_layer(
            &mut tiered_env!(self, tkv, slot, d_pt),
            qi,
            pos_start,
            rows_m,
            use_idx,
            pt,
        )
    }
}
