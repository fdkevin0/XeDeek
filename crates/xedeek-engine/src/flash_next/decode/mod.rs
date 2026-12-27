//! Single-token (`M=1`) and batched (`M=B`) heterogeneous decode pipelines and unified
//! [`ComputeSink`]-generic layer forward dispatch (`dispatch_flash_layers`) for `FlashNextRunner`.

mod batch;
pub(crate) mod moe;

pub use batch::forward_batch_decode_slots;

use xedeek_core::quant::kv_q4::KvQuantMode;
use xedeek_core::ModelConfig;
use xedeek_l0::{
    AttnGateType, ComputeSink, DevBufMut, DeviceArena, ImmediateList, KernelCatalog, PagedKvBufs,
};

use crate::causal_target::{DenseNvfp4SeqBuf, ExpertQuant};
use crate::flash_next::kernels::{dispatch_qsa_indexer, dispatch_qsa_qkv_gate_idx};
use crate::flash_next::model_config_types::{DevSlice, LinearWeight, MAX_FLASH_NEXT_BATCH_SIZE};
use crate::flash_next::model_types::{
    LayerDeviceWeights, LoadedModel, QsaLayerDeviceWeights, TokenMixerDeviceWeights,
    WorkspaceSlices,
};
use crate::flash_next::runtime_ops::{
    dispatch_hc_input_norm, ensure_kv_backing_for_range_slot, run_last_token_lm_head, run_ple,
    stage_token_embeddings_slot,
};
use crate::gdn::{
    dispatch_gdn_core, GdnDispatchEnv, GdnLayerWeights, GdnRecurrentMode, GdnStepArgs,
};
use crate::kv::paged::{dispatch_gqa_256, dispatch_qknorm_prope_kvwrite};
use crate::kv::tiered::host_sparse::sparse_budget;
use crate::kv::tiered::sparse_qsa::{
    mirror_vram_kv_pages_to_host as tiered_mirror_vram_kv,
    restore_vram_kv_prefix_from_host as tiered_restore_vram_kv, run_host_sparse_qsa,
    run_in_vram_sparse_qsa, stage_host_sparse_kv_layer, SlotPageTable,
};
use crate::kv::tiered::sparse_qsa_nvme::{SparseAttnRow, TieredKvEnv};
use crate::linear_dispatch::WeightQuant;
use crate::moe::MoePass;
pub use crate::ple::runtime::DecodeSlotInput;
use crate::ple::runtime::{PleStage, PleTarget};
use crate::telemetry::op_profiler::{
    OP_TAG_GDN_AB_CONV, OP_TAG_GDN_OUT, OP_TAG_GDN_QKV_Z, OP_TAG_GDN_RECURRENT, OP_TAG_HC_INJECT,
};
use crate::telemetry::step_metrics::StepEvent;
use crate::EngineError;

use self::moe::run_flash_moe_step;

macro_rules! tiered_kv_env {
    ($m:expr, $d_pt:expr, $hsk:expr) => {{
        let ws = $m.ws;
        TieredKvEnv {
            cfg: &$m.config,
            kv_quant: $m.kv_quant,
            qsa_vram_cap_tokens: $m.qsa_vram_cap_tokens,
            catalog: &$m.catalog,
            runtime: &mut $m.runtime,
            ws_arena: &mut $m.workspace_arena,
            ev_qsa_sync: &$m.staging.ev_qsa_sync,
            scratch: [ws.qsa_indices, ws.qsa_count, ws.attn_proj],
            scratch_meta: (
                ws.q_rot.addr().saturating_sub(ws.attn_proj.addr()) as usize,
                ws.gqa_split_scratch.addr(),
            ),
            kv_layers: &mut $m.kv_layers,
            d_kv_page_table: $d_pt,
            hsk: $hsk,
        }
    }};
    ($m:expr, $slot:expr) => {{
        let s = &mut $m.slots[$slot];
        let d_pt = s.d_kv_page_table.device_addr();
        let hsk = s
            .host_sparse_kv
            .as_mut()
            .ok_or_else(|| EngineError::Runtime("missing host_sparse_kv".into()))?;
        tiered_kv_env!($m, d_pt, hsk)
    }};
}

#[inline]
pub(crate) fn sparse_budget_for(model: &LoadedModel) -> usize {
    sparse_budget(&model.config, model.qsa_vram_cap_tokens)
}

#[inline]
fn qsa_row_strides(c: &ModelConfig) -> [usize; 3] {
    [
        c.q_dim() as usize * 2,
        c.qkv_dim() as usize * 2,
        ((c.mixer.qsa_indexer_heads + 1) * c.mixer.qsa_indexer_head_dim) as usize * 2,
    ]
}

/// Computes `(qkv, q_rot, gate, attn_out, idx_qk)` device addresses for row `row_idx`.
#[inline]
fn qsa_row_addrs(
    [q_b, qkv_b, idx_b]: [usize; 3],
    ws: &WorkspaceSlices,
    has_gate: bool,
    idx_qk_base: Option<u64>,
    row_idx: usize,
) -> (u64, u64, Option<u64>, u64, u64) {
    let q_off = row_idx * q_b;
    let idx_qk = idx_qk_base.map_or(
        ws.qsa_idx_qk_f16.offset_bytes(row_idx * idx_b).addr(),
        |b| b + (row_idx * idx_b) as u64,
    );
    (
        ws.qkv.offset_bytes(row_idx * qkv_b).addr(),
        ws.q_rot.offset_bytes(q_off).addr(),
        has_gate.then_some(ws.attn_gate.offset_bytes(q_off).addr()),
        ws.attn_out.offset_bytes(q_off).addr(),
        idx_qk,
    )
}

fn projected_sparse_row(
    m: &LoadedModel,
    qsa: &QsaLayerDeviceWeights,
    idx_qk_src: u64,
    pos_start: usize,
    rows: std::ops::Range<usize>,
) -> (SparseAttnRow, (u64, u64, DevSlice), bool) {
    let (c, k_idx) = (&m.config, m.slots[0].qsa_k_idx[qsa.qsa_idx]);
    let has_idx = c.mixer.qsa_indexer_heads > 0 && qsa.idx_qk_w.addr() != 0 && k_idx.addr() != 0;
    let has_gate = qsa.gate_w.addr() != 0 && c.mixer.attn_gate_type != AttnGateType::None;
    let mut st = qsa_row_strides(c);
    st[2] *= usize::from(has_idx);
    let (qkv, q_rot, gate, attn_out, idx_qk) =
        qsa_row_addrs(st, &m.ws, has_gate, Some(idx_qk_src), rows.start);
    let row = SparseAttnRow {
        q_rot,
        gate,
        attn_out,
        pos_start: pos_start + rows.start,
        m: rows.len(),
    };
    (row, (qkv, idx_qk, k_idx), has_idx)
}

fn run_sparse_qsa(
    m: &mut LoadedModel,
    slot: usize,
    qsa: &QsaLayerDeviceWeights,
    (row, (qkv, idx_qk, k_idx)): (SparseAttnRow, (u64, u64, DevSlice)),
    host_mode: Option<(bool, bool)>,
) -> Result<(), EngineError> {
    let (ws, rope, max_ctx, budget, kv_quant) = (
        m.ws,
        m.rope_addrs_slot(slot),
        m.max_ctx,
        sparse_budget_for(m),
        m.kv_quant,
    );
    let (cat, w_arena, cfg) = (&m.catalog, &m.weight_arena, &m.config);
    let kv_write = move |list: &mut ImmediateList, dst: PagedKvBufs, run_idx: bool, bud: usize| {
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
        let mut env = tiered_kv_env!(m, slot);
        run_host_sparse_qsa(
            &mut env,
            qsa.qsa_idx,
            row,
            has_idx,
            use_vram_prefix,
            kv_write,
        )
    } else {
        let pt = m.slots[slot].d_kv_page_table.device_addr();
        let vram = m.kv_layers[qsa.qsa_idx].paged_bufs(pt);
        let sc = (
            ws.qsa_indices.addr(),
            ws.qsa_count.addr(),
            ws.gqa_split_scratch.addr(),
        );
        run_in_vram_sparse_qsa(
            (cat, cfg, kv_quant),
            m.runtime.compute()?,
            vram,
            sc,
            row,
            budget,
            kv_write,
        )
    }
}

fn run_sparse_qsa_row_slot(
    m: &mut LoadedModel,
    slot: usize,
    qsa: &QsaLayerDeviceWeights,
    (qkv, q_rot, gate, attn_out, idx_qk): (u64, u64, Option<u64>, u64, u64),
    k_idx: DevSlice,
    pos_start: usize,
    host_migrated: bool,
) -> Result<(), EngineError> {
    let row = SparseAttnRow {
        q_rot,
        gate,
        attn_out,
        pos_start,
        m: 1,
    };
    let has_idx =
        m.config.mixer.qsa_indexer_heads > 0 && qsa.idx_qk_w.addr() != 0 && k_idx.addr() != 0;
    run_sparse_qsa(
        m,
        slot,
        qsa,
        (row, (qkv, idx_qk, k_idx)),
        host_migrated.then_some((has_idx, false)),
    )
}

fn run_host_sparse_qsa_rows(
    m: &mut LoadedModel,
    qsa: &QsaLayerDeviceWeights,
    idx_qk_src: u64,
    pos_start: usize,
    rows_m: usize,
    vram_m: usize,
) -> Result<(), EngineError> {
    if rows_m > vram_m {
        let (row, qkv_idx, has_idx) =
            projected_sparse_row(m, qsa, idx_qk_src, pos_start, vram_m..rows_m);
        run_sparse_qsa(m, 0, qsa, (row, qkv_idx), Some((has_idx, true)))?;
    }
    Ok(())
}

pub(crate) fn restore_vram_kv_prefix_from_host(
    m: &mut LoadedModel,
    valid_end: usize,
) -> Result<(), EngineError> {
    if m.slots[0].host_sparse_kv.is_none() {
        return Ok(());
    }
    let max_pages = m.kv_alloc.max_pages();
    tiered_restore_vram_kv(&mut tiered_kv_env!(m, 0), max_pages, valid_end)
}

fn stage_host_sparse_kv_layer_slot(
    m: &mut LoadedModel,
    slot: usize,
    qi: usize,
    pos_start: usize,
    rows_m: usize,
    use_idx: bool,
) -> Result<usize, EngineError> {
    let s = &mut m.slots[slot];
    let d_pt = s.d_kv_page_table.device_addr();
    let hsk = s
        .host_sparse_kv
        .as_mut()
        .ok_or_else(|| EngineError::Runtime("missing host_sparse_kv".into()))?;
    let pt = if slot == 0 && m.kv_pool.is_none() {
        SlotPageTable::Contiguous
    } else if let Some(pool) = m.kv_pool.as_mut() {
        let stage = pool
            .h_pt_stage
            .get_mut(slot)
            .ok_or(EngineError::InvalidKvPlan(
                "KV page table slot out of range",
            ))?;
        SlotPageTable::Pooled {
            pool: &mut pool.pool,
            stage,
            d_pt: &mut s.d_kv_page_table,
            slot,
        }
    } else {
        SlotPageTable::HostSlice(m.kv_alloc.page_table())
    };
    let mut env = tiered_kv_env!(m, d_pt, hsk);
    stage_host_sparse_kv_layer(&mut env, qi, pos_start, rows_m, use_idx, pt)
}

/// Output readout mode for [`forward_single_token`] (`M=1` decode).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LogitReadout {
    /// Skip LM head and synchronize state updates only.
    Skip,
    /// Compute LM head and return argmax token ID only.
    ArgmaxOnly,
    /// Compute LM head and return both argmax token ID and full FP32 logits.
    FullLogits,
}

impl LogitReadout {
    /// Builds a [`LogitReadout`] from `(compute_logits, want_logits)`.
    #[must_use]
    pub const fn from_flags(compute_logits: bool, want_logits: bool) -> Self {
        match (compute_logits, want_logits) {
            (false, _) => Self::Skip,
            (true, true) => Self::FullLogits,
            (true, false) => Self::ArgmaxOnly,
        }
    }
}

/// Execution phase for [`forward_single_token`] (`M=1` forward).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SingleTokenPhase {
    /// Autoregressive decode step (records LM-head timing in step tracker).
    Decode,
    /// Single-token prompt prefill step.
    Prefill,
}

/// Typed options for [`forward_single_token`] (`M=1` forward).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SingleTokenDecodeOpts {
    /// Whether to skip the LM head, return argmax only, or copy full FP32 logits.
    pub readout: LogitReadout,
    /// Whether this step belongs to prompt prefill or decode.
    pub phase: SingleTokenPhase,
    /// Whether asynchronous TinyLFU EPLB expert swaps are permitted during this step.
    pub allow_eplb: bool,
}

impl SingleTokenDecodeOpts {
    /// Standard decode step with EPLB enabled (`ArgmaxOnly` or `FullLogits`).
    #[must_use]
    pub const fn decode(want_logits: bool) -> Self {
        Self {
            readout: LogitReadout::from_flags(true, want_logits),
            phase: SingleTokenPhase::Decode,
            allow_eplb: true,
        }
    }
    /// Standard greedy decode step (`ArgmaxOnly`, EPLB enabled).
    #[must_use]
    pub const fn decode_greedy() -> Self {
        Self::decode(false)
    }
    /// Decode step with EPLB disabled (used by profiling and parity tests).
    #[must_use]
    pub const fn decode_no_eplb(want_logits: bool) -> Self {
        Self {
            allow_eplb: false,
            ..Self::decode(want_logits)
        }
    }
    /// Single-token prefill step (EPLB disabled).
    #[must_use]
    pub const fn prefill(compute_logits: bool, want_logits: bool) -> Self {
        Self {
            readout: LogitReadout::from_flags(compute_logits, want_logits),
            phase: SingleTokenPhase::Prefill,
            allow_eplb: false,
        }
    }
}

/// Borrowed pure-compute dispatch context shared by production [`LoadedModel`] forward passes
/// and offline [`xedeek_l0::RecordingComputeSink`] tests.
pub(crate) struct FlashDispatchCtx<'a> {
    pub(crate) catalog: &'a KernelCatalog,
    pub(crate) cfg: &'a ModelConfig,
    pub(crate) weight_arena: &'a DeviceArena,
    pub(crate) ws_arena: &'a mut DeviceArena,
    pub(crate) ws: WorkspaceSlices,
    pub(crate) nvfp4_seq: Option<&'a DenseNvfp4SeqBuf>,
    pub(crate) rope_addrs_per_slot: [(u64, u64); MAX_FLASH_NEXT_BATCH_SIZE],
    pub(crate) kv_quant: KvQuantMode,
    pub(crate) gu_quant: ExpertQuant,
    pub(crate) dn_quant: ExpertQuant,
    pub(crate) d_slot_table: u64,
    pub(crate) max_ctx: usize,
    pub(crate) sparse_budget: usize,
    pub(crate) moe_top_p: f32,
    pub(crate) moe_min_k: i32,
}

impl FlashDispatchCtx<'_> {
    #[inline]
    pub(crate) fn rope_addrs_for_slot(&self, slot: usize) -> (u64, u64) {
        self.rope_addrs_per_slot
            .get(slot)
            .copied()
            .unwrap_or(self.rope_addrs_per_slot[0])
    }

    fn hc_input_norm<S: ComputeSink + ?Sized>(
        &mut self,
        sink: &mut S,
        hc: &crate::flash_next::model_types::HcLayerWeights,
        m: usize,
    ) -> Result<(), EngineError> {
        let base = (self.catalog, self.cfg, self.weight_arena, &self.ws);
        let slices = (hc.hc_pre, Some(hc.hc_res), hc.norm, self.ws.x_hc);
        dispatch_hc_input_norm(base, sink, self.ws_arena, &hc.dhc, slices, m, true)
    }

    fn qsa_qkv<S: ComputeSink + ?Sized>(
        &mut self,
        sink: &mut S,
        qsa: &QsaLayerDeviceWeights,
        replay_idx: Option<DevBufMut<'_, u16>>,
        m: i32,
        use_planar: bool,
    ) -> Result<(bool, bool), EngineError> {
        Ok(dispatch_qsa_qkv_gate_idx(
            self.catalog,
            sink,
            self.cfg,
            self.weight_arena,
            self.ws_arena,
            &self.ws,
            qsa,
            replay_idx,
            m,
            use_planar,
        )?)
    }
}

/// Borrows a zero-overhead [`FlashDispatchCtx`] and compute [`ImmediateList`] from `model`.
#[inline]
pub(crate) fn with_model_ctx<R>(
    model: &mut LoadedModel,
    f: impl FnOnce(&mut FlashDispatchCtx<'_>, &mut ImmediateList) -> Result<R, EngineError>,
) -> Result<R, EngineError> {
    let (rope_addrs_per_slot, sparse_budget, d_slot_table, (gu_quant, dn_quant)) = (
        model.rope_addrs_all_slots(),
        sparse_budget_for(model),
        model.moe.d_slot_table_addr(),
        model.moe.quants(),
    );
    let mut ctx = FlashDispatchCtx {
        catalog: &model.catalog,
        cfg: &model.config,
        weight_arena: &model.weight_arena,
        ws_arena: &mut model.workspace_arena,
        ws: model.ws,
        nvfp4_seq: model.nvfp4_seq.as_ref(),
        rope_addrs_per_slot,
        kv_quant: model.kv_quant,
        gu_quant,
        dn_quant,
        d_slot_table,
        max_ctx: model.max_ctx,
        sparse_budget,
        moe_top_p: model.moe_top_p,
        moe_min_k: model.moe_min_k,
    };
    f(&mut ctx, model.runtime.compute()?)
}

/// Execution geometry shared by [`dispatch_flash_layer_pre_moe`] and [`dispatch_flash_layers`].
#[derive(Clone, Copy)]
pub(crate) enum FlashExecMode<'a> {
    Contiguous {
        slot: usize,
        m: usize,
        pos_start: usize,
        allow_fuse_hc: bool,
        use_fused_ab_conv: bool,
        use_chunked_gdn: bool,
        use_planar_qkv: bool,
        use_split_gqa: bool,
    },
    BatchSlots {
        slots: &'a [DecodeSlotInput],
    },
}

impl FlashExecMode<'_> {
    #[inline]
    pub(crate) const fn m(self) -> usize {
        match self {
            Self::Contiguous { m, .. } => m,
            Self::BatchSlots { slots } => slots.len(),
        }
    }
    #[inline]
    const fn allow_fuse_hc(self) -> bool {
        matches!(
            self,
            Self::Contiguous {
                allow_fuse_hc: true,
                ..
            }
        )
    }
}

/// Layer lifecycle stage callback for [`FlashLayerBackend`].
#[derive(Clone, Copy)]
pub(crate) enum LayerStage {
    BeforeLayer,
    AfterLayer0,
}

/// Static monomorphized backend for [`dispatch_flash_layers`] and [`dispatch_flash_layer_pre_moe`].
pub(crate) trait FlashLayerBackend {
    type Sink: ComputeSink + ?Sized;

    fn with_ctx<R>(
        &mut self,
        f: impl FnOnce(&mut FlashDispatchCtx<'_>, &mut Self::Sink) -> Result<R, EngineError>,
    ) -> Result<R, EngineError>;
    fn kv_bufs(&self, qsa_idx: usize, slot: usize) -> PagedKvBufs;
    fn gdn_state_addrs(&self, gdn: &GdnLayerWeights, slot: usize) -> (u64, u64);
    fn qsa_k_idx(&self, qsa_idx: usize, slot: usize) -> DevSlice;
    fn on_stage(
        &mut self,
        _stage: LayerStage,
        _dl: &LayerDeviceWeights,
        _layer: usize,
    ) -> Result<(), EngineError> {
        Ok(())
    }
    fn run_gdn_layer(
        &mut self,
        gdn: &GdnLayerWeights,
        mode: FlashExecMode<'_>,
        fuse_hc: (bool, u64, i32),
    ) -> Result<(), EngineError> {
        dispatch_gdn_layer_default(self, gdn, mode, fuse_hc)
    }
    fn run_qsa_layer(
        &mut self,
        qsa: &QsaLayerDeviceWeights,
        mode: FlashExecMode<'_>,
        fuse_hc: (bool, u64, i32),
    ) -> Result<(), EngineError> {
        dispatch_qsa_layer_default(self, qsa, mode, fuse_hc)
    }
    fn try_sparse_qsa_row(
        &mut self,
        _qsa: &QsaLayerDeviceWeights,
        _slot: usize,
        _pos: usize,
        _has_idx: bool,
        _addrs: (u64, u64, Option<u64>, u64, u64),
    ) -> Result<bool, EngineError> {
        Ok(false)
    }
    fn run_moe_layer(
        &mut self,
        dl: &LayerDeviceWeights,
        layer: usize,
        m: usize,
    ) -> Result<(), EngineError>;
}

/// Mode-specific hooks for [`LiveFlashBackend`] (zero duplicate boilerplate across decode, batch, prefill, verify).
pub(crate) trait LiveModeHook {
    fn run_gdn(
        &mut self,
        _model: &mut LoadedModel,
        _gdn: &GdnLayerWeights,
        _mode: FlashExecMode<'_>,
        _fuse_hc: (bool, u64, i32),
    ) -> Result<bool, EngineError> {
        Ok(false)
    }
    fn run_qsa(
        &mut self,
        _model: &mut LoadedModel,
        _qsa: &QsaLayerDeviceWeights,
        _mode: FlashExecMode<'_>,
        _fuse_hc: (bool, u64, i32),
    ) -> Result<bool, EngineError> {
        Ok(false)
    }
    fn run_moe(
        &mut self,
        model: &mut LoadedModel,
        layer: usize,
        m: usize,
    ) -> Result<(), EngineError>;
}

impl<F: FnMut(&mut LoadedModel, usize, usize) -> Result<(), EngineError>> LiveModeHook for F {
    fn run_moe(
        &mut self,
        model: &mut LoadedModel,
        layer: usize,
        m: usize,
    ) -> Result<(), EngineError> {
        self(model, layer, m)
    }
}

/// Unified live [`FlashLayerBackend`] shared across `M=1` decode, `M=B` batch decode,
/// chunked/LBL prefill, and `M=1..8` speculative verify.
pub(crate) struct LiveFlashBackend<'a, H: LiveModeHook> {
    pub(crate) model: &'a mut LoadedModel,
    pub(crate) ple_target: PleTarget<'a>,
    pub(crate) ple_overlap: bool,
    pub(crate) lookahead_slot_pos: Option<(usize, usize)>,
    pub(crate) hook: H,
}

impl<H: LiveModeHook> FlashLayerBackend for LiveFlashBackend<'_, H> {
    type Sink = ImmediateList;

    fn with_ctx<R>(
        &mut self,
        f: impl FnOnce(&mut FlashDispatchCtx<'_>, &mut ImmediateList) -> Result<R, EngineError>,
    ) -> Result<R, EngineError> {
        with_model_ctx(self.model, f)
    }
    fn kv_bufs(&self, qsa_idx: usize, slot: usize) -> PagedKvBufs {
        self.model.kv_layers[qsa_idx]
            .paged_bufs(self.model.slots[slot].d_kv_page_table.device_addr())
    }
    fn gdn_state_addrs(&self, gdn: &GdnLayerWeights, slot: usize) -> (u64, u64) {
        (
            self.model.gdn_conv_slot(gdn, slot).addr(),
            self.model.gdn_rec_addr(gdn, slot),
        )
    }
    fn qsa_k_idx(&self, qsa_idx: usize, slot: usize) -> DevSlice {
        self.model.slots[slot].qsa_k_idx[qsa_idx]
    }
    fn on_stage(
        &mut self,
        stage: LayerStage,
        dl: &LayerDeviceWeights,
        layer: usize,
    ) -> Result<(), EngineError> {
        match stage {
            LayerStage::BeforeLayer => {
                if let Some((slot, pos)) = self.lookahead_slot_pos {
                    maybe_trigger_qsa_lookahead(self.model, slot, layer, pos)?;
                }
                if self.model.ple.is_some()
                    && dl.attn_hc.dhc.active
                    && layer == self.model.config.residual.ple_layer as usize
                {
                    run_ple(
                        self.model,
                        self.ple_target,
                        if self.ple_overlap {
                            PleStage::Gpu
                        } else {
                            PleStage::Full
                        },
                    )?;
                }
            }
            LayerStage::AfterLayer0 if self.ple_overlap => {
                run_ple(self.model, self.ple_target, PleStage::Host)?;
            }
            LayerStage::AfterLayer0 => {}
        }
        Ok(())
    }
    fn run_gdn_layer(
        &mut self,
        gdn: &GdnLayerWeights,
        mode: FlashExecMode<'_>,
        fuse_hc: (bool, u64, i32),
    ) -> Result<(), EngineError> {
        if !self.hook.run_gdn(self.model, gdn, mode, fuse_hc)? {
            dispatch_gdn_layer_default(self, gdn, mode, fuse_hc)?;
        }
        Ok(())
    }
    fn run_qsa_layer(
        &mut self,
        qsa: &QsaLayerDeviceWeights,
        mode: FlashExecMode<'_>,
        fuse_hc: (bool, u64, i32),
    ) -> Result<(), EngineError> {
        if !self.hook.run_qsa(self.model, qsa, mode, fuse_hc)? {
            dispatch_qsa_layer_default(self, qsa, mode, fuse_hc)?;
        }
        Ok(())
    }
    fn try_sparse_qsa_row(
        &mut self,
        qsa: &QsaLayerDeviceWeights,
        slot: usize,
        pos: usize,
        has_idx: bool,
        addrs: (u64, u64, Option<u64>, u64, u64),
    ) -> Result<bool, EngineError> {
        let k_idx = self.model.slots[slot].qsa_k_idx[qsa.qsa_idx];
        let host_mig = self.model.slots[slot]
            .host_sparse_kv
            .as_ref()
            .is_some_and(|h| h.migrated);
        if !(host_mig || has_idx && k_idx.addr() != 0 && pos >= sparse_budget_for(self.model)) {
            return Ok(false);
        }
        run_sparse_qsa_row_slot(self.model, slot, qsa, addrs, k_idx, pos, host_mig)?;
        Ok(true)
    }
    fn run_moe_layer(
        &mut self,
        _dl: &LayerDeviceWeights,
        layer: usize,
        m: usize,
    ) -> Result<(), EngineError> {
        self.hook.run_moe(self.model, layer, m)
    }
}

fn maybe_trigger_qsa_lookahead(
    model: &mut LoadedModel,
    slot: usize,
    layer: usize,
    pos: usize,
) -> Result<(), EngineError> {
    let top_k_pages = sparse_budget_for(model).div_ceil(crate::kv::KV_PAGE_TOKENS);
    let Some(hsk) = model.slots[slot].host_sparse_kv.as_mut() else {
        return Ok(());
    };
    let (Some(la), Some(pool)) = (hsk.lookahead.as_mut(), hsk.cold_pool.as_mut()) else {
        return Ok(());
    };
    let _ = la.on_trigger_layer(
        layer,
        hsk.decode_step,
        pos + 1,
        None,
        top_k_pages,
        None,
        pool,
    )?;
    Ok(())
}

/// Runs [`dispatch_flash_layers`] on a live [`LoadedModel`] with PLE prefetch/overlap handling.
pub(crate) fn run_live_flash_layers<H: LiveModeHook>(
    model: &mut LoadedModel,
    ple_target: PleTarget<'_>,
    ple_prefetch_always: bool,
    mode: FlashExecMode<'_>,
    hook: H,
) -> Result<(), EngineError> {
    let (layers, ple_overlap) = (
        std::sync::Arc::clone(&model.layers),
        model.ple_overlap_active(),
    );
    if ple_overlap || (ple_prefetch_always && model.ple.is_some()) {
        run_ple(model, ple_target, PleStage::Prefetch)?;
    }
    let lookahead_slot_pos = match mode {
        FlashExecMode::Contiguous {
            slot,
            m: 1,
            pos_start,
            ..
        } if model
            .slots
            .get(slot)
            .and_then(|s| s.host_sparse_kv.as_ref())
            .is_some_and(crate::kv::tiered::host_sparse::QsaHostSparseKv::has_active_lookahead) =>
        {
            Some((slot, pos_start))
        }
        _ => None,
    };
    let mut backend = LiveFlashBackend {
        model,
        ple_target,
        ple_overlap,
        lookahead_slot_pos,
        hook,
    };
    let res = dispatch_flash_layers(&mut backend, &layers, mode);
    if let Some((slot, _)) = lookahead_slot_pos {
        if let Some(hsk) = backend.model.slots[slot].host_sparse_kv.as_mut() {
            if res.is_ok() {
                hsk.decode_step = hsk.decode_step.wrapping_add(1);
            } else {
                hsk.cancel_lookahead();
            }
        }
    }
    res
}

/// Injects one `[m, hidden]` block output back into `ws.x_hc` using DHC or static `h_post`.
pub(crate) fn dispatch_inject_hc_block<S: ComputeSink + ?Sized>(
    ctx: &FlashDispatchCtx<'_>,
    sink: &mut S,
    dhc_active: bool,
    block_out: DevSlice,
    hc_post_static: DevSlice,
    m: usize,
) -> Result<(), EngineError> {
    let (h, misc) = (
        ctx.cfg.hidden_size as usize,
        xedeek_l0::MiscKernels::new(ctx.catalog),
    );
    sink.set_profile_tag(OP_TAG_HC_INJECT);
    for ti in 0..if dhc_active { 1 } else { m } {
        let (xhc, bo) = (
            ctx.ws.x_hc.offset_bytes(ti * 8 * h).addr(),
            block_out.offset_bytes(ti * 2 * h).addr(),
        );
        let (post, bn) = if dhc_active {
            (ctx.ws.hc_post.addr(), m as i32)
        } else {
            (hc_post_static.addr(), 1)
        };
        misc.hc_block_inject(sink, xhc, bo, post, xhc, h as i32, bn, None)?;
    }
    Ok(())
}

/// Launches fused `w4a16_linear_hc_inject` directly into `ws.x_hc` or standard `linear_f16` into `ws.attn_proj`.
fn dispatch_linear_or_hc_inject<S: ComputeSink + ?Sized>(
    ctx: &mut FlashDispatchCtx<'_>,
    sink: &mut S,
    x: DevSlice,
    weight: &LinearWeight,
    m: i32,
    (fuse_hc, hc_post, hc_post_stride): (bool, u64, i32),
) -> Result<(), EngineError> {
    if fuse_hc {
        let args = xedeek_l0::W4a16HcInjectArgs {
            x: x.addr(),
            qweight: weight.w.addr(),
            scales: weight.s.addr(),
            x_hc: ctx.ws.x_hc.addr(),
            hc_post,
            hc_post_stride,
            m,
            n: weight.out_features,
            k: weight.in_features,
        };
        Ok(
            xedeek_l0::W4a16Kernels::new(ctx.catalog).w4a16_linear_hc_inject(
                sink,
                &args,
                None,
                &[],
            )?,
        )
    } else {
        Ok(weight.linear_f16(
            ctx.catalog,
            sink,
            ctx.weight_arena,
            ctx.ws_arena,
            (x, ctx.ws.attn_proj),
            m,
        )?)
    }
}

/// Unified [`ComputeSink`]-generic GDN mixer (`qkv_z -> ab_conv -> recurrent -> out_proj`)
/// across `M=1` decode, `M=B` multi-slot batch decode, chunked prefill, and speculative verify.
pub(crate) fn dispatch_gdn_mixer<S: ComputeSink + ?Sized>(
    ctx: &mut FlashDispatchCtx<'_>,
    sink: &mut S,
    gdn: &GdnLayerWeights,
    args: GdnStepArgs<'_>,
    fuse_hc: (bool, u64, i32),
) -> Result<(), EngineError> {
    let ws = ctx.ws;
    let mut env = GdnDispatchEnv {
        catalog: ctx.catalog,
        cfg: ctx.cfg,
        weight_arena: ctx.weight_arena,
        ws_arena: ctx.ws_arena,
        ws: [ws.norm, ws.gdn_qkv, ws.gdn_qkv_conv, ws.gdn_z, ws.gdn_out],
        gate_type: ctx.cfg.effective_gdn_gate_type(),
        profile_tags: Some([OP_TAG_GDN_QKV_Z, OP_TAG_GDN_AB_CONV, OP_TAG_GDN_RECURRENT]),
    };
    let m = dispatch_gdn_core(&mut env, sink, gdn, args)?;
    sink.set_profile_tag(OP_TAG_GDN_OUT);
    dispatch_linear_or_hc_inject(ctx, sink, ws.gdn_out, &gdn.out, m, fuse_hc)
}

/// Dispatches dense QSA `qknorm_prope_kvwrite[_with_idx]` + GQA (`prefill_256` or `decode_256[_split]`).
#[expect(
    clippy::too_many_arguments,
    reason = "shared dense QSA KV-write + GQA dispatch"
)]
pub(crate) fn dispatch_dense_qsa_attn<S: ComputeSink + ?Sized>(
    ctx: &FlashDispatchCtx<'_>,
    sink: &mut S,
    qsa: &QsaLayerDeviceWeights,
    (qkv_addr, q_rot_addr, gate_addr, attn_out_addr, idx_qk_addr): (
        u64,
        u64,
        Option<u64>,
        u64,
        u64,
    ),
    k_idx_cache: DevSlice,
    kv: PagedKvBufs,
    slot: usize,
    (m, pos_start): (i32, i32),
    has_idx: bool,
    use_split_gqa: bool,
) -> Result<(), EngineError> {
    let idx = (has_idx
        && k_idx_cache.addr() != 0
        && ctx.max_ctx > ctx.sparse_budget
        && ctx.cfg.mixer.qsa_compress > 0)
        .then_some((idx_qk_addr, qsa.idx_q_norm, qsa.idx_k_norm, k_idx_cache));
    dispatch_qknorm_prope_kvwrite(
        ctx.catalog,
        sink,
        ctx.weight_arena,
        ctx.cfg,
        (qsa.q_norm, qsa.k_norm),
        ctx.rope_addrs_for_slot(slot),
        (qkv_addr, q_rot_addr),
        (kv, ctx.kv_quant),
        idx,
        (m, pos_start),
    )?;
    Ok(dispatch_gqa_256(
        ctx.catalog,
        sink,
        ctx.cfg,
        (kv, ctx.kv_quant),
        (
            q_rot_addr,
            gate_addr,
            attn_out_addr,
            ctx.ws.gqa_split_scratch.addr(),
        ),
        (m, pos_start),
        ctx.cfg.mixer.attn_gate_type,
        use_split_gqa,
    )?)
}

fn dispatch_gdn_layer_default<B: FlashLayerBackend + ?Sized>(
    backend: &mut B,
    gdn: &GdnLayerWeights,
    mode: FlashExecMode<'_>,
    fuse_hc: (bool, u64, i32),
) -> Result<(), EngineError> {
    let (mut conv, mut rec, mut pos) = (
        [0u64; MAX_FLASH_NEXT_BATCH_SIZE],
        [0u64; MAX_FLASH_NEXT_BATCH_SIZE],
        [0i32; MAX_FLASH_NEXT_BATCH_SIZE],
    );
    let (n, step_m, fused, rec_mode) = match mode {
        FlashExecMode::Contiguous {
            slot,
            m,
            pos_start,
            use_fused_ab_conv,
            use_chunked_gdn,
            ..
        } => {
            (conv[0], rec[0]) = backend.gdn_state_addrs(gdn, slot);
            pos[0] = pos_start as i32;
            (
                1,
                m as i32,
                use_fused_ab_conv,
                if use_chunked_gdn {
                    GdnRecurrentMode::Chunked
                } else {
                    GdnRecurrentMode::Standard
                },
            )
        }
        FlashExecMode::BatchSlots { slots } => {
            for (bi, inp) in slots.iter().enumerate() {
                (conv[bi], rec[bi]) = backend.gdn_state_addrs(gdn, inp.slot_id);
                pos[bi] = inp.pos as i32;
            }
            (slots.len(), 1, false, GdnRecurrentMode::Standard)
        }
    };
    backend.with_ctx(|ctx, sink| {
        let a = GdnStepArgs {
            replay_qkv: None,
            a_dst: ctx.ws.gdn_a.addr(),
            b_dst: ctx.ws.gdn_b.addr(),
            conv_states: &conv[..n],
            rec_states: &rec[..n],
            positions: &pos[..n],
            step_m,
            use_fused_ab_conv: fused,
            rec_mode,
        };
        dispatch_gdn_mixer(ctx, sink, gdn, a, fuse_hc)
    })
}

fn dispatch_qsa_layer_default<B: FlashLayerBackend + ?Sized>(
    backend: &mut B,
    qsa: &QsaLayerDeviceWeights,
    mode: FlashExecMode<'_>,
    fuse_hc: (bool, u64, i32),
) -> Result<(), EngineError> {
    let m = mode.m() as i32;
    let planar = matches!(
        mode,
        FlashExecMode::Contiguous {
            use_planar_qkv: true,
            ..
        }
    );
    let (has_gate, has_idx, ws, st) = backend.with_ctx(|ctx, sink| {
        let (hg, hi) = ctx.qsa_qkv(sink, qsa, None, m, planar)?;
        Ok((hg, hi, ctx.ws, qsa_row_strides(ctx.cfg)))
    })?;
    let mut run_row = |slot, pos, rows, split, bi| -> Result<(), EngineError> {
        let addrs = qsa_row_addrs(st, &ws, has_gate, None, bi);
        if rows == 1 && backend.try_sparse_qsa_row(qsa, slot, pos, has_idx, addrs)? {
            return Ok(());
        }
        let (kv, k_idx) = (
            backend.kv_bufs(qsa.qsa_idx, slot),
            backend.qsa_k_idx(qsa.qsa_idx, slot),
        );
        backend.with_ctx(|ctx, sink| {
            dispatch_dense_qsa_attn(
                ctx,
                sink,
                qsa,
                addrs,
                k_idx,
                kv,
                slot,
                (rows, pos as i32),
                has_idx,
                split,
            )
        })
    };
    match mode {
        FlashExecMode::Contiguous {
            slot,
            pos_start,
            use_split_gqa,
            ..
        } => run_row(slot, pos_start, m, use_split_gqa, 0)?,
        FlashExecMode::BatchSlots { slots } => {
            for (bi, inp) in slots.iter().enumerate() {
                run_row(inp.slot_id, inp.pos, 1, true, bi)?;
            }
        }
    }
    backend.with_ctx(|ctx, sink| {
        dispatch_linear_or_hc_inject(ctx, sink, ws.attn_out, &qsa.o_proj, m, fuse_hc)
    })
}

/// Unified pre-MoE layer pipeline (`PLE -> Attn HC/DHC norm -> GDN/QSA -> Post-attn HC inject -> MLP HC/DHC norm`).
pub(crate) fn dispatch_flash_layer_pre_moe<B: FlashLayerBackend>(
    backend: &mut B,
    dl: &LayerDeviceWeights,
    layer: usize,
    mode: FlashExecMode<'_>,
) -> Result<(), EngineError> {
    let m = mode.m();
    backend.on_stage(LayerStage::BeforeLayer, dl, layer)?;
    let fuse_hc = backend.with_ctx(|ctx, sink| {
        ctx.hc_input_norm(sink, &dl.attn_hc, m)?;
        let fuse = mode.allow_fuse_hc()
            && ctx.cfg.residual.hc_count == 4
            && dl.mixer.out_proj().quant == WeightQuant::W4A16G128;
        Ok((
            fuse,
            dl.attn_hc.post_addr(ctx.ws.hc_post),
            dl.attn_hc.post_stride(),
        ))
    })?;
    match &dl.mixer {
        TokenMixerDeviceWeights::Gdn(gdn) => backend.run_gdn_layer(gdn, mode, fuse_hc)?,
        TokenMixerDeviceWeights::Qsa(qsa) => backend.run_qsa_layer(qsa, mode, fuse_hc)?,
    }
    backend.with_ctx(|ctx, sink| {
        if !fuse_hc.0 {
            let (dhc, ap, hp) = (dl.attn_hc.dhc.active, ctx.ws.attn_proj, dl.attn_hc.hc_post);
            dispatch_inject_hc_block(ctx, sink, dhc, ap, hp, m)?;
        }
        ctx.hc_input_norm(sink, &dl.mlp_hc, m)
    })
}

/// Unified 7-stage Flash-Next layer loop shared across `M=1` decode, `M=B` batch decode,
/// chunked prefill, `M=1..8` speculative verify, and offline [`xedeek_l0::RecordingComputeSink`] tests.
pub(crate) fn dispatch_flash_layers<B: FlashLayerBackend>(
    backend: &mut B,
    layers: &[LayerDeviceWeights],
    mode: FlashExecMode<'_>,
) -> Result<(), EngineError> {
    let m = mode.m();
    for (l, dl) in layers.iter().enumerate() {
        dispatch_flash_layer_pre_moe(backend, dl, l, mode)?;
        backend.run_moe_layer(dl, l, m)?;
        if l == 0 {
            backend.on_stage(LayerStage::AfterLayer0, dl, 0)?;
        }
    }
    Ok(())
}

/// Live `LoadedModel` QSA runner supporting dense in-VRAM and sparse/host-migrated KV.
pub(crate) fn run_target_qsa(
    model: &mut LoadedModel,
    qsa: &QsaLayerDeviceWeights,
    replay_idx_qk: Option<DevBufMut<'_, u16>>,
    (m, pos_start, vram_prefix_m): (usize, usize, usize),
    fuse_hc: (bool, u64, i32),
) -> Result<(), EngineError> {
    let (m_i32, sparse_budget, qi) = (m as i32, sparse_budget_for(model), qsa.qsa_idx);
    let idx_qk_dst = replay_idx_qk
        .as_ref()
        .map_or(model.ws.qsa_idx_qk_f16.addr(), DevBufMut::device_addr);
    let (has_gate, has_idx) = with_model_ctx(model, |ctx, list| {
        ctx.qsa_qkv(list, qsa, replay_idx_qk, m_i32, false)
    })?;
    let host_mig = model.slots[0]
        .host_sparse_kv
        .as_ref()
        .is_some_and(|h| h.migrated);
    let vram_m = if host_mig { vram_prefix_m.min(m) } else { m };
    if host_mig && vram_m > 0 {
        model.kv_alloc.ensure_tokens(pos_start + vram_m)?;
    }
    let k_idx_cache = model.slots[0].qsa_k_idx[qi];
    let dense_m = if has_idx && k_idx_cache.addr() != 0 {
        sparse_budget.saturating_sub(pos_start).min(vram_m)
    } else {
        vram_m
    };
    if dense_m > 0 {
        let kv = model.kv_layers[qi].paged_bufs(model.slots[0].d_kv_page_table.device_addr());
        let ws = model.ws;
        let addrs = (
            ws.qkv.addr(),
            ws.q_rot.addr(),
            has_gate.then_some(ws.attn_gate.addr()),
            ws.attn_out.addr(),
            idx_qk_dst,
        );
        with_model_ctx(model, |ctx, list| {
            let mp = (dense_m as i32, pos_start as i32);
            dispatch_dense_qsa_attn(ctx, list, qsa, addrs, k_idx_cache, kv, 0, mp, has_idx, true)
        })?;
    }
    if dense_m < vram_m {
        let (row, qkv_idx, _) =
            projected_sparse_row(model, qsa, idx_qk_dst, pos_start, dense_m..vram_m);
        run_sparse_qsa(model, 0, qsa, (row, qkv_idx), None)?;
    }
    if host_mig {
        if vram_m > 0 {
            tiered_mirror_vram_kv(&mut tiered_kv_env!(model, 0), qi, pos_start, vram_m)?;
        }
        run_host_sparse_qsa_rows(model, qsa, idx_qk_dst, pos_start, m, vram_m)?;
    }
    let attn_out = model.ws.attn_out;
    with_model_ctx(model, |ctx, list| {
        dispatch_linear_or_hc_inject(ctx, list, attn_out, &qsa.o_proj, m_i32, fuse_hc)
    })
}

/// Runs host-sparse QSA prefill for `slot` across `[pos_start..pos_start + m)`.
pub(crate) fn run_prefill_qsa_host_sparse(
    model: &mut LoadedModel,
    slot: usize,
    qsa: &QsaLayerDeviceWeights,
    (pos_start, m): (usize, usize),
) -> Result<(), EngineError> {
    let (ws, m_i, pos_i, qi) = (model.ws, m as i32, pos_start as i32, qsa.qsa_idx);
    let k_idx = model.slots[slot].qsa_k_idx[qi];
    let (has_g, has_ix) =
        with_model_ctx(model, |ctx, list| ctx.qsa_qkv(list, qsa, None, m_i, true))?;
    if m > crate::causal_target::MAX_VERIFY_M {
        let (rope, bud) = (model.rope_addrs_slot(slot), sparse_budget_for(model) as i32);
        let host_kv = model.slots[slot]
            .host_sparse_kv
            .as_ref()
            .ok_or_else(|| EngineError::Runtime("missing host_sparse_kv".into()))?
            .kv_bufs(Some(qi), false)?;
        let list = model.runtime.compute()?;
        dispatch_qknorm_prope_kvwrite(
            &model.catalog,
            list,
            &model.weight_arena,
            &model.config,
            (qsa.q_norm, qsa.k_norm),
            rope,
            (ws.qkv.addr(), ws.q_rot.addr()),
            (host_kv, model.kv_quant),
            None,
            (m_i, pos_i),
        )?;
        if has_ix {
            dispatch_qsa_indexer(
                &model.catalog,
                list,
                &model.config,
                &ws,
                qsa,
                (ws.qsa_idx_qk_f16.addr(), k_idx),
                (m_i, pos_i, bud, 0),
                false,
            )?;
        }
        let n_base = stage_host_sparse_kv_layer_slot(model, slot, qi, pos_start, m, has_ix)? as i32;
        let vram_kv =
            model.kv_layers[qi].paged_bufs(model.slots[slot].d_kv_page_table.device_addr());
        let io = (
            ws.q_rot.addr(),
            has_g.then_some(ws.attn_gate.addr()),
            ws.attn_out.addr(),
            ws.gqa_split_scratch.addr(),
        );
        let list = model.runtime.compute()?;
        dispatch_gqa_256(
            &model.catalog,
            list,
            &model.config,
            (vram_kv, model.kv_quant),
            io,
            (m_i, n_base),
            model.config.mixer.attn_gate_type,
            false,
        )?;
    } else if slot == 0 && model.kv_pool.is_none() {
        run_host_sparse_qsa_rows(model, qsa, ws.qsa_idx_qk_f16.addr(), pos_start, m, 0)?;
    } else {
        let st = qsa_row_strides(&model.config);
        for ti in 0..m {
            let addrs = qsa_row_addrs(st, &ws, has_g, None, ti);
            run_sparse_qsa_row_slot(model, slot, qsa, addrs, k_idx, pos_start + ti, true)?;
        }
    }
    with_model_ctx(model, |ctx, list| {
        dispatch_linear_or_hc_inject(ctx, list, ws.attn_out, &qsa.o_proj, m_i, (false, 0, 0))
    })
}

/// Executes a single-token (`M=1`) forward pass on slot `0` at logical sequence position `pos`.
pub fn forward_single_token(
    model: &mut LoadedModel,
    tok_id: i32,
    pos: usize,
    opts: SingleTokenDecodeOpts,
) -> Result<(i32, Option<Vec<f32>>), EngineError> {
    forward_single_token_slot(model, 0, tok_id, pos, opts)
}

/// Executes a single-token (`M=1`) forward pass on `slot` at logical sequence position `pos`.
pub fn forward_single_token_slot(
    model: &mut LoadedModel,
    slot: usize,
    tok_id: i32,
    pos: usize,
    opts: SingleTokenDecodeOpts,
) -> Result<(i32, Option<Vec<f32>>), EngineError> {
    if slot >= model.max_batch_size.max(1) {
        return Err(EngineError::Runtime(format!(
            "forward_single_token_slot slot={slot} >= max_batch_size={}",
            model.max_batch_size
        )));
    }
    let clamped_tok = tok_id.clamp(0, model.config.vocab_size.saturating_sub(1) as i32);
    let is_prefill = opts.phase == SingleTokenPhase::Prefill;
    ensure_kv_backing_for_range_slot(model, slot, pos, 1)?;
    model.ensure_mrope_pos_slot(slot, pos + 1)?;
    model
        .step_tracker
        .record(StepEvent::GpuPass(&model.step_bytes, pos));
    stage_token_embeddings_slot(model, slot, &[clamped_tok], pos)?;
    run_layers_m1_slot(model, slot, clamped_tok, pos, opts.allow_eplb, is_prefill)?;

    let prev1 = if pos >= 1 {
        model.slots[slot].tok_hist[1]
    } else {
        0
    };
    model.slots[slot].tok_hist = [prev1, clamped_tok];
    let want_logits = match opts.readout {
        LogitReadout::Skip => {
            model.runtime.compute()?.synchronize()?;
            return Ok((0, None));
        }
        LogitReadout::ArgmaxOnly => false,
        LogitReadout::FullLogits => true,
    };
    let (last_hc, t_lm) = (model.ws.x_hc, std::time::Instant::now());
    let out = run_last_token_lm_head(model, last_hc, want_logits);
    if !is_prefill {
        model.step_tracker.record(StepEvent::LmHead(t_lm.elapsed()));
    }
    out
}

pub(super) fn run_layers_m1_slot(
    model: &mut LoadedModel,
    slot: usize,
    clamped_tok: i32,
    pos: usize,
    allow_eplb: bool,
    is_prefill: bool,
) -> Result<(), EngineError> {
    let tok = [clamped_tok];
    run_live_flash_layers(
        model,
        PleTarget::Slot(slot, &tok, pos),
        false,
        FlashExecMode::Contiguous {
            slot,
            m: 1,
            pos_start: pos,
            allow_fuse_hc: true,
            use_fused_ab_conv: true,
            use_chunked_gdn: false,
            use_planar_qkv: false,
            use_split_gqa: true,
        },
        move |model: &mut LoadedModel, layer, _| {
            let pass = if is_prefill {
                MoePass::Prefill
            } else if allow_eplb {
                MoePass::Decode
            } else {
                MoePass::DecodeNoEplb
            };
            run_flash_moe_step(model, layer, 1, false, pass)
        },
    )
}

#[cfg(test)]
mod offline_tests;
