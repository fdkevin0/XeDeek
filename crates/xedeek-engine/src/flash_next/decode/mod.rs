//! Single-token (`M=1`) and batched (`M=B`) heterogeneous decode pipelines and unified
//! [`ComputeSink`]-generic layer forward dispatch (`dispatch_flash_layers`) for `FlashNextRunner`.

mod batch;
pub(crate) mod moe;
pub(crate) mod sparse_qsa;
pub(crate) mod sparse_qsa_nvme;

pub use batch::forward_batch_decode_slots;
#[cfg(test)]
pub(crate) use moe::supports_fused_verify_mb;

use xedeek_core::{AttnGateType, ModelConfig};
use xedeek_l0::{
    ComputeSink, DevBufMut, DeviceArena, GdnKernels, ImmediateList, KernelCatalog, PagedKvBufs,
};

use crate::causal_target::{DenseNvfp4SeqBuf, ExpertQuant};
use crate::flash_next::kernels::{
    dispatch_gqa_256, dispatch_qknorm_prope_kvwrite, dispatch_qsa_qkv_gate_idx,
};
use crate::flash_next::model_config_types::{
    DevSlice, LinearWeight, MAX_FLASH_NEXT_BATCH_SIZE, OP_TAG_GDN_AB_CONV, OP_TAG_GDN_OUT,
    OP_TAG_GDN_QKV_Z, OP_TAG_GDN_RECURRENT, OP_TAG_HC_INJECT,
};
use crate::flash_next::model_types::{
    GdnLayerDeviceWeights, LayerDeviceWeights, LoadedModel, QsaLayerDeviceWeights,
    TokenMixerDeviceWeights, WorkspaceSlices,
};
use crate::flash_next::runtime_ops::{
    dispatch_hc_input_norm, ensure_kv_backing_for_range_slot, stage_token_embeddings,
};
pub use crate::flash_next::runtime_ple_lm::DecodeSlotInput;
use crate::flash_next::runtime_ple_lm::{run_last_token_lm_head, run_ple, PleStage, PleTarget};
use crate::flash_next::sparse_qsa::{
    mirror_vram_kv_pages_to_host, run_host_sparse_qsa_rows, run_in_vram_sparse_qsa,
    run_sparse_qsa_row_slot, sparse_budget_for,
};
use crate::linear_dispatch::WeightQuant;
use crate::EngineError;

use self::moe::{run_flash_moe_step, FlashMoeRoutes};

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
    pub(crate) rope_addrs: (u64, u64),
    pub(crate) gu_quant: ExpertQuant,
    pub(crate) dn_quant: ExpertQuant,
    pub(crate) d_slot_table: u64,
    pub(crate) max_ctx: usize,
    pub(crate) sparse_budget: usize,
    pub(crate) moe_top_p: f32,
    pub(crate) moe_min_k: i32,
}

impl FlashDispatchCtx<'_> {
    fn hc_input_norm<S: ComputeSink + ?Sized>(
        &mut self,
        sink: &mut S,
        hc: &crate::flash_next::model_types::HcLayerWeights,
        m: usize,
    ) -> Result<(), EngineError> {
        let base = (self.catalog, self.cfg, self.weight_arena, &self.ws);
        dispatch_hc_input_norm(
            base,
            sink,
            self.ws_arena,
            &hc.dhc,
            (hc.hc_pre, Some(hc.hc_res), hc.norm, self.ws.x_hc),
            m,
            true,
        )
    }
}

/// Borrows a zero-overhead [`FlashDispatchCtx`] and compute [`ImmediateList`] from `model`.
#[inline]
pub(crate) fn with_model_ctx<R>(
    model: &mut LoadedModel,
    f: impl FnOnce(&mut FlashDispatchCtx<'_>, &mut ImmediateList) -> Result<R, EngineError>,
) -> Result<R, EngineError> {
    let (rope_addrs, sparse_budget, d_slot_table) = (
        model.rope_addrs(),
        sparse_budget_for(model),
        model.d_slot_table.device_addr(),
    );
    let mut ctx = FlashDispatchCtx {
        catalog: &model.catalog,
        cfg: &model.config,
        weight_arena: &model.weight_arena,
        ws_arena: &mut model.workspace_arena,
        ws: model.ws,
        nvfp4_seq: model.nvfp4_seq.as_ref(),
        rope_addrs,
        gu_quant: model.gu_quant,
        dn_quant: model.dn_quant,
        d_slot_table,
        max_ctx: model.max_ctx,
        sparse_budget,
        moe_top_p: model.moe_top_p,
        moe_min_k: model.moe_min_k,
    };
    f(&mut ctx, model.runtime.compute()?)
}

/// Dispatch mode for GDN recurrent state update across decode, prefill, and speculative verify.
#[derive(Debug, Clone, Copy)]
pub(crate) enum GdnRecurrentMode {
    Standard,
    Chunked,
    PingPongM2(u64, u64),
    PingPongBatched(u64, u64),
}

/// Input layout for [`dispatch_gdn_mixer`].
pub(crate) struct GdnStepArgs<'a> {
    pub(crate) replay_qkv: Option<DevBufMut<'a, u16>>,
    pub(crate) a_dst: u64,
    pub(crate) b_dst: u64,
    pub(crate) conv_states: &'a [u64],
    pub(crate) rec_states: &'a [u64],
    pub(crate) positions: &'a [i32],
    pub(crate) step_m: i32,
    pub(crate) use_fused_ab_conv: bool,
    pub(crate) rec_mode: GdnRecurrentMode,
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
    fn gdn_state_addrs(&self, gdn: &GdnLayerDeviceWeights, slot: usize) -> (u64, u64);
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
        gdn: &GdnLayerDeviceWeights,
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
        _gdn: &GdnLayerDeviceWeights,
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
    fn gdn_state_addrs(&self, gdn: &GdnLayerDeviceWeights, slot: usize) -> (u64, u64) {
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
            LayerStage::BeforeLayer
                if self.model.ple.is_some()
                    && dl.attn_hc.dhc.active
                    && layer == self.model.config.ple_layer as usize =>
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
            LayerStage::AfterLayer0 if self.ple_overlap => {
                run_ple(self.model, self.ple_target, PleStage::Host)?;
            }
            _ => {}
        }
        Ok(())
    }
    fn run_gdn_layer(
        &mut self,
        gdn: &GdnLayerDeviceWeights,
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
    let mut backend = LiveFlashBackend {
        model,
        ple_target,
        ple_overlap,
        hook,
    };
    dispatch_flash_layers(&mut backend, &layers, mode)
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
pub(crate) fn dispatch_linear_or_hc_inject<S: ComputeSink + ?Sized>(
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
    gdn: &GdnLayerDeviceWeights,
    mut a: GdnStepArgs<'_>,
    fuse_hc: (bool, u64, i32),
) -> Result<(), EngineError> {
    let (cfg, ws) = (ctx.cfg, ctx.ws);
    let has_z = gdn.z.is_some() && cfg.effective_gdn_gate_type() != AttnGateType::None;
    let m = (a.positions.len() as i32) * a.step_m;
    let (m_u, h_u, qkv_u) = (
        m as usize,
        cfg.hidden_size as usize,
        gdn.qkv.out_features as usize,
    );
    let qkv_dst = a
        .replay_qkv
        .as_ref()
        .map_or(ws.gdn_qkv.addr(), DevBufMut::device_addr);

    sink.set_profile_tag(OP_TAG_GDN_QKV_Z);
    {
        let mut scope = ctx.ws_arena.disjoint_scope();
        let x = ws.norm.borrow_ref::<u16>(&mut scope, m_u * h_u)?;
        let y_qkv = match a.replay_qkv.take() {
            Some(buf) => buf,
            None => ws.gdn_qkv.borrow_mut::<u16>(&mut scope, m_u * qkv_u)?,
        };
        let z_w = has_z.then_some(gdn.z.as_ref()).flatten();
        let y_z = z_w
            .map(|zw| {
                ws.gdn_z
                    .borrow_mut::<u16>(&mut scope, m_u * zw.out_features as usize)
            })
            .transpose()?;
        crate::linear_dispatch::dispatch_gdn_qkv_z(
            ctx.catalog,
            sink,
            ctx.weight_arena,
            &gdn.qkv,
            z_w,
            x,
            y_qkv,
            y_z,
            m,
        )?;
    }

    let (hidden, gdn_qkv, gdn_v, gdn_vh) = (
        cfg.hidden_size as i32,
        cfg.gdn_qkv_dim() as i32,
        cfg.gdn_v_dim() as usize,
        cfg.gdn_num_v_heads as i32,
    );
    let gdn_k = GdnKernels::new(ctx.catalog);
    sink.set_profile_tag(OP_TAG_GDN_AB_CONV);
    if a.use_fused_ab_conv {
        let p = xedeek_l0::GdnAbConv1dSiluParams {
            x: ws.norm.addr(),
            wa: gdn.a_w.addr(),
            wb: gdn.b_w.addr(),
            out_a: a.a_dst,
            out_b: a.b_dst,
            qkv_in: qkv_dst,
            conv_w: gdn.conv_w.addr(),
            conv_state: a.conv_states[0],
            qkv_out: ws.gdn_qkv_conv.addr(),
            num_v_heads: gdn_vh,
            hidden,
            channels: gdn_qkv,
            ring_pos_imm: a.positions[0],
            ..Default::default()
        };
        gdn_k.gdn_ab_conv1d_silu_fused(sink, &p, a.step_m, None, &[])?;
    } else {
        gdn_k.gdn_ab_proj_f16(
            sink,
            ws.norm.addr(),
            gdn.a_w.addr(),
            gdn.b_w.addr(),
            a.a_dst,
            a.b_dst,
            gdn_vh,
            hidden,
            m,
        )?;
    }
    dispatch_gdn_conv_and_recurrent(ctx, sink, gdn, &a, (qkv_dst, has_z, gdn_qkv, gdn_v, gdn_vh))?;
    sink.set_profile_tag(OP_TAG_GDN_OUT);
    dispatch_linear_or_hc_inject(ctx, sink, ws.gdn_out, &gdn.out, m, fuse_hc)
}

fn dispatch_gdn_conv_and_recurrent<S: ComputeSink + ?Sized>(
    ctx: &FlashDispatchCtx<'_>,
    sink: &mut S,
    gdn: &GdnLayerDeviceWeights,
    a: &GdnStepArgs<'_>,
    (qkv_dst, has_z, gdn_qkv, gdn_v, gdn_vh): (u64, bool, i32, usize, i32),
) -> Result<(), EngineError> {
    let (cfg, ws, gdn_k) = (ctx.cfg, ctx.ws, GdnKernels::new(ctx.catalog));
    let (gdn_kh, eps, q_scale, gate_type) = (
        cfg.gdn_num_k_heads as i32,
        cfg.rms_norm_eps,
        1.0f32 / (cfg.gdn_head_dim as f32).sqrt(),
        cfg.effective_gdn_gate_type(),
    );
    let (gqkv_b, gvh_b, gv_b) = (gdn_qkv as usize * 2, gdn_vh as usize * 2, gdn_v * 2);
    for (bi, &pos) in a.positions.iter().enumerate() {
        let qkv_conv = ws.gdn_qkv_conv.offset_bytes(bi * gqkv_b).addr();
        if !a.use_fused_ab_conv {
            let c = xedeek_l0::GdnConv1dArgs {
                qkv_in: qkv_dst + (bi * gqkv_b) as u64,
                conv_w: gdn.conv_w.addr(),
                conv_bias: None,
                conv_state: a.conv_states[bi],
                qkv_out: qkv_conv,
                m: a.step_m,
                channels: gdn_qkv,
                ring_pos_imm: pos,
                ring_pos_dev: None,
            };
            gdn_k.gdn_conv1d_silu(sink, &c, None, &[])?;
        }
        let z = if has_z {
            ws.gdn_z.offset_bytes(bi * gv_b).addr()
        } else {
            0
        };
        let (rec_src, rec_dst) = match a.rec_mode {
            GdnRecurrentMode::PingPongM2(s, d) | GdnRecurrentMode::PingPongBatched(s, d) => (s, d),
            _ => (a.rec_states[bi], a.rec_states[bi]),
        };
        let rec = xedeek_l0::GdnRecurrentBatchedParams {
            qkv_conv,
            z,
            a: a.a_dst + (bi * gvh_b) as u64,
            b: a.b_dst + (bi * gvh_b) as u64,
            a_log: gdn.a_log.addr(),
            dt_bias: gdn.dt_bias.addr(),
            norm_w: gdn.norm_w.addr(),
            rec_src,
            rec_dst,
            out: ws.gdn_out.offset_bytes(bi * gv_b).addr(),
            m: a.step_m,
            num_v_heads: gdn_vh,
            eps,
            q_scale,
            ..Default::default()
        };
        sink.set_profile_tag(OP_TAG_GDN_RECURRENT);
        match a.rec_mode {
            GdnRecurrentMode::Standard => {
                gdn_k.gdn_recurrent_step(sink, &rec, gdn_kh, gate_type, None, &[])?;
            }
            GdnRecurrentMode::PingPongM2(..) => {
                gdn_k.gdn_recurrent_m2_pingpong(sink, &rec, gdn_kh, gate_type, None, &[])?;
            }
            GdnRecurrentMode::PingPongBatched(..) => {
                gdn_k.gdn_recurrent_batched_pingpong(sink, &rec, gdn_kh, gate_type, None, &[])?;
            }
            GdnRecurrentMode::Chunked => {
                let p = xedeek_l0::GdnChunkedPrefillParams {
                    qkv_conv: rec.qkv_conv,
                    z: rec.z,
                    a: rec.a,
                    b: rec.b,
                    a_log: rec.a_log,
                    dt_bias: rec.dt_bias,
                    norm_w: rec.norm_w,
                    rec_state: rec.rec_src,
                    out: rec.out,
                    m: rec.m,
                    num_v_heads: rec.num_v_heads,
                    eps: rec.eps,
                    q_scale: rec.q_scale,
                    ..Default::default()
                };
                gdn_k.gdn_chunked_prefill(sink, &p, gdn_kh, gate_type)?;
            }
        }
    }
    Ok(())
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
    (m, pos_start): (i32, i32),
    has_idx: bool,
    use_split_gqa: bool,
) -> Result<(), EngineError> {
    let idx = (has_idx
        && k_idx_cache.addr() != 0
        && ctx.max_ctx > ctx.sparse_budget
        && ctx.cfg.qsa_compress > 0)
        .then_some((idx_qk_addr, qsa.idx_q_norm, qsa.idx_k_norm, k_idx_cache));
    dispatch_qknorm_prope_kvwrite(
        ctx.catalog,
        sink,
        ctx.weight_arena,
        ctx.cfg,
        (qsa.q_norm, qsa.k_norm),
        ctx.rope_addrs,
        (qkv_addr, q_rot_addr),
        kv,
        idx,
        (m, pos_start),
    )?;
    Ok(dispatch_gqa_256(
        ctx.catalog,
        sink,
        ctx.cfg,
        kv,
        (
            q_rot_addr,
            gate_addr,
            attn_out_addr,
            ctx.ws.gqa_split_scratch.addr(),
        ),
        (m, pos_start),
        use_split_gqa,
    )?)
}

fn dispatch_gdn_layer_default<B: FlashLayerBackend + ?Sized>(
    backend: &mut B,
    gdn: &GdnLayerDeviceWeights,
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
    let (m, use_planar) = (
        mode.m() as i32,
        matches!(
            mode,
            FlashExecMode::Contiguous {
                use_planar_qkv: true,
                ..
            }
        ),
    );
    let (has_gate, has_idx, ws, q_b, qkv_b, idx_b) = backend.with_ctx(|ctx, sink| {
        let (hg, hi) = dispatch_qsa_qkv_gate_idx(
            ctx.catalog,
            sink,
            ctx.cfg,
            ctx.weight_arena,
            ctx.ws_arena,
            &ctx.ws,
            qsa,
            None,
            m,
            use_planar,
        )?;
        let c = ctx.cfg;
        Ok((
            hg,
            hi,
            ctx.ws,
            c.q_dim() as usize * 2,
            c.qkv_dim() as usize * 2,
            ((c.qsa_indexer_heads + 1) * c.qsa_indexer_head_dim) as usize * 2,
        ))
    })?;
    let mut run_row = |slot, pos, rows, split, bi| -> Result<(), EngineError> {
        let addrs = (
            ws.qkv.offset_bytes(bi * qkv_b).addr(),
            ws.q_rot.offset_bytes(bi * q_b).addr(),
            has_gate.then_some(ws.attn_gate.offset_bytes(bi * q_b).addr()),
            ws.attn_out.offset_bytes(bi * q_b).addr(),
            ws.qsa_idx_qk_f16.offset_bytes(bi * idx_b).addr(),
        );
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
            && ctx.cfg.hc_count == 4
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
            dispatch_inject_hc_block(
                ctx,
                sink,
                dl.attn_hc.dhc.active,
                ctx.ws.attn_proj,
                dl.attn_hc.hc_post,
                m,
            )?;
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
        Ok(dispatch_qsa_qkv_gate_idx(
            ctx.catalog,
            list,
            ctx.cfg,
            ctx.weight_arena,
            ctx.ws_arena,
            &ctx.ws,
            qsa,
            replay_idx_qk,
            m_i32,
            false,
        )?)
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
        let (kv, ws) = (
            model.kv_layers[qi].paged_bufs(model.slots[0].d_kv_page_table.device_addr()),
            model.ws,
        );
        let addrs = (
            ws.qkv.addr(),
            ws.q_rot.addr(),
            has_gate.then_some(ws.attn_gate.addr()),
            ws.attn_out.addr(),
            idx_qk_dst,
        );
        with_model_ctx(model, |ctx, list| {
            dispatch_dense_qsa_attn(
                ctx,
                list,
                qsa,
                addrs,
                k_idx_cache,
                kv,
                (dense_m as i32, pos_start as i32),
                has_idx,
                true,
            )
        })?;
    }
    if dense_m < vram_m {
        run_in_vram_sparse_qsa(model, qsa, idx_qk_dst, pos_start, dense_m..vram_m)?;
    }
    if host_mig {
        mirror_vram_kv_pages_to_host(model, qi, pos_start, vram_m)?;
        run_host_sparse_qsa_rows(model, qsa, idx_qk_dst, pos_start, m, vram_m)?;
    }
    let attn_out = model.ws.attn_out;
    with_model_ctx(model, |ctx, list| {
        dispatch_linear_or_hc_inject(ctx, list, attn_out, &qsa.o_proj, m_i32, fuse_hc)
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
    model.ensure_mrope_pos(pos + 1)?;
    model.step_tracker.record_gpu_pass(&model.step_bytes, pos);
    stage_token_embeddings(model, &[clamped_tok], pos)?;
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
        model.step_tracker.record_lm_head(t_lm.elapsed());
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
    let (tok, mut promo_ev_pending) = ([clamped_tok], false);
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
            let eplb = allow_eplb && model.enable_eplb;
            let routes = if is_prefill {
                FlashMoeRoutes::Prefill
            } else {
                FlashMoeRoutes::Decode {
                    promo_pending: eplb.then_some(&mut promo_ev_pending),
                }
            };
            run_flash_moe_step(model, layer, 1, None, None, routes)
        },
    )
}

#[cfg(test)]
mod offline_tests;
