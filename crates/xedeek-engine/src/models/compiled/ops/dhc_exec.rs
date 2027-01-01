//! Live DHC-4 (`Qwen4` / `FlashNext`) execution paths over static `CompiledProgram` tapes:
//! `M=1` decode, `M=B` continuous batching, and chunked/LBL/PageTail prefill.

use std::time::Instant;

use xedeek_gpu::{DeviceBuffer, L0Context, PinnedHostBuffer};

use crate::causal_target::{DevSlice, ExpertQuant};
use crate::gdn::gdn_layer_state_bytes;
use crate::kv::MAX_FUSED_VERIFY_M;
use crate::lm_head::{BatchLmOut, LmHeadWsSlices, TargetLmCtx};
use crate::moe::{
    max_lbl_window_tokens, HotExpertSlices, LblHostWorkspace, MoeGpuCtx, MoePass, GPU_VERIFY_TOPK,
    LBL_WINDOW_TOKENS, PREFILL_CHUNK_M,
};
use crate::ple::runtime::{DecodeSlotInput, PleStage, PleTarget};
use crate::telemetry::step_metrics::StepEvent;
use crate::EngineError;

use super::super::{
    args, ChannelMixerWeights, CompiledDispatchCtx, CompiledEngine, CompiledKvStore,
    CompiledLayerWeights, CompiledLmMode, CompiledStaticAddrs, DhcExecFlags, ExecBatch, FusedOp,
    SparseOverrideSource, TokenMixerWeights, WsSlot,
};
use super::dhc::{
    dhc_mixer_fuses_hc, dispatch_hc_input_norm, dispatch_inject_moe_residual,
    fill_replicated_embeddings, make_packed_step, run_live_dhc_moe,
};
use super::{dispatch_fused_op, CompiledBackend};

/// Collects MoE hot-expert weight slices in compact `moe_idx` order (`0..num_moe_layers`) across
/// `PackedMoe` (DHC), `Moe` (Paged/MLA/Nemotron-H), and `LatentMoe` (WideResidual) layers.
pub(crate) fn collect_moe_hot_slices(layers: &[CompiledLayerWeights]) -> Vec<HotExpertSlices> {
    layers
        .iter()
        .filter_map(|l| match l.channel_mixer {
            ChannelMixerWeights::PackedMoe(ref pm) => Some(pm.hot_experts),
            ChannelMixerWeights::Moe(ref mw) => Some(mw.experts),
            ChannelMixerWeights::LatentMoe(ref lm) if lm.moe_layer_idx.is_some() => Some(lm.hot),
            _ => None,
        })
        .collect()
}

/// Borrowed view of host [`CompiledEngine`] resources needed by `Qwen4MtpRunner`.
pub(crate) struct MtpHostRef<'a> {
    pub(crate) cfg: xedeek_core::ModelConfig,
    pub(crate) model_dir: &'a std::path::Path,
    pub(crate) catalog: &'a xedeek_gpu::KernelCatalog,
    pub(crate) runtime: &'a mut xedeek_gpu::L0Runtime,
    pub(crate) weight_arena: &'a xedeek_gpu::DeviceArena,
    pub(crate) ws_arena: &'a mut xedeek_gpu::DeviceArena,
    pub(crate) ws: super::super::CompiledWsSlices,
    pub(crate) lm_head: crate::linear_dispatch::LinearWeight,
    pub(crate) embed_tokens_f16: &'a [u8],
    pub(crate) moe: Option<&'a mut crate::moe::MoeExecutor>,
}

/// Host Top-K staging scratch shared by batched `M = B` decode and `M = 2..=8` verify.
pub(crate) struct BatchDecodeScratch {
    pub(crate) h_topk_vals: PinnedHostBuffer,
    pub(crate) h_topk_ids: PinnedHostBuffer,
}

impl BatchDecodeScratch {
    pub(crate) fn alloc(ctx: &L0Context, topk_bytes: usize) -> Result<Self, EngineError> {
        Ok(Self {
            h_topk_vals: PinnedHostBuffer::alloc_aligned(ctx, topk_bytes)?,
            h_topk_ids: PinnedHostBuffer::alloc_aligned(ctx, topk_bytes)?,
        })
    }

    pub(crate) fn alloc_with_runtime(
        rt: &xedeek_gpu::L0Runtime,
        topk_bytes: usize,
    ) -> Result<Self, EngineError> {
        Ok(Self {
            h_topk_vals: rt.alloc_pinned_aligned(topk_bytes)?,
            h_topk_ids: rt.alloc_pinned_aligned(topk_bytes)?,
        })
    }
}

pub(crate) use super::gdn::GdnVerifyMode;

/// Returns whether `m` is eligible for `M=1..4` fused verify epilogues.
#[must_use]
pub(crate) const fn supports_fused_verify_m1_4(m: usize) -> bool {
    m >= 1 && m <= MAX_FUSED_VERIFY_M
}

/// Output readout mode for single-token forward (`M=1`).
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
    /// Derives [`LogitReadout`] from `(compute_logits, want_logits)`.
    #[must_use]
    pub const fn from_flags(compute_logits: bool, want_logits: bool) -> Self {
        match (compute_logits, want_logits) {
            (false, _) => Self::Skip,
            (true, true) => Self::FullLogits,
            (true, false) => Self::ArgmaxOnly,
        }
    }
}

/// Execution phase for single-token forward (`M=1`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SingleTokenPhase {
    /// Autoregressive decode step.
    Decode,
    /// Single-token prompt prefill step.
    Prefill,
}

/// Typed options for [`CompiledEngine::forward_dhc_single_token_slot`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SingleTokenDecodeOpts {
    /// LM-head readout mode.
    pub readout: LogitReadout,
    /// Decode vs single-token prefill phase.
    pub phase: SingleTokenPhase,
    /// Whether async EPLB hot/cold expert promotions are permitted.
    pub allow_eplb: bool,
}

impl SingleTokenDecodeOpts {
    /// Decode options with EPLB enabled and optional full FP32 logits.
    #[must_use]
    pub const fn decode(want_logits: bool) -> Self {
        args!(Self; readout: LogitReadout::from_flags(true, want_logits), phase: SingleTokenPhase::Decode, allow_eplb: true)
    }
    /// Greedy decode options (`argmax` only, EPLB enabled).
    #[must_use]
    pub const fn decode_greedy() -> Self {
        Self::decode(false)
    }
    /// Single-token prefill options (`allow_eplb = false`).
    #[must_use]
    pub const fn prefill(compute_logits: bool, want_logits: bool) -> Self {
        args!(Self; readout: LogitReadout::from_flags(compute_logits, want_logits), phase: SingleTokenPhase::Prefill, allow_eplb: false)
    }
}

/// Returns whether prefill should use Layer-by-Layer (`LBL`) MoE coalescing for the remaining segment.
#[must_use]
pub(crate) const fn should_use_lbl_window(
    seg_rem: usize,
    chunk_cap: usize,
    max_lbl_w: usize,
    all_layers_resident: bool,
) -> bool {
    !all_layers_resident && seg_rem > PREFILL_CHUNK_M && max_lbl_w > chunk_cap
}

macro_rules! dhc_lm_ctx {
    ($self:expr) => {{
        let ws = $self.ws;
        TargetLmCtx {
            cat: &$self.catalog,
            list: $self.runtime.compute()?,
            weight_arena: &$self.weight_arena,
            ws_arena: &mut $self.ws_arena,
            lm: $self.dhc_final.lm_head,
            ws: LmHeadWsSlices {
                norm: ws.d_norm,
                logits_f16: ws.d_logits_f16,
                logits_f32: ws.d_logits,
                out_token: ws.d_out_token,
                argmax_vals: ws.d_argmax_vals,
                argmax_idxs: ws.d_argmax_idxs,
            },
        }
    }};
}

macro_rules! lbl_moe_step {
    ($self:expr, $l:expr, $m:expr) => {{
        let (ws, mlp_hc, pm) = ($self.ws, $self.dhc_hc[$l][1], $self.layers[$l].packed_moe($l as u16)?);
        let moe = $self.moe.exec.as_mut().ok_or_else(|| EngineError::Runtime("missing MoeExecutor".into()))?;
        let step = make_packed_step(&$self.cfg, &ws, (moe.quants(), $self.nvfp4_seq.as_ref()), ($self.moe.top_p, $self.moe.min_k), (&mlp_hc, pm), ($l, $m, false));
        let gpu = args!(MoeGpuCtx; weight_arena: &mut $self.weight_arena, ws_arena: &mut $self.ws_arena, runtime: &mut $self.runtime, catalog: &$self.catalog);
        (ws, mlp_hc, *pm, moe, step, gpu)
    }};
}

impl CompiledEngine {
    pub(crate) fn mtp_host(&mut self) -> MtpHostRef<'_> {
        args!(MtpHostRef; cfg: self.cfg, model_dir: &self.model_dir,
            catalog: &self.catalog, runtime: &mut self.runtime, weight_arena: &self.weight_arena,
            ws_arena: &mut self.ws_arena, ws: self.ws, lm_head: self.dhc_final.lm_head,
            embed_tokens_f16: &self.embed_tokens_f16, moe: self.moe.exec.as_mut())
    }

    pub(crate) fn dhc_xhc_row_slice(&self, row: usize) -> DevSlice {
        self.ws
            .d_xhc
            .offset_bytes(row * 8 * self.cfg.hidden_size as usize)
    }

    pub(crate) fn record_step_event(&mut self, ev: StepEvent<'_>) {
        self.step_tracker.record(ev);
    }

    pub(crate) fn wait_pending_moe_promo(&mut self) -> Result<(), EngineError> {
        if let Some(mx) = self.moe.exec.as_mut() {
            mx.wait_pending_promo()?;
        }
        Ok(())
    }

    pub(crate) fn truncate_tiered_kv_pool_slot0(&mut self, cur_pos: usize) {
        if let CompiledKvStore::Tiered(tkv) = &mut self.kv_store {
            if let Some(pool) = tkv.kv_pool.as_mut() {
                pool.pool.truncate_to_tokens(0, cur_pos);
            }
        }
    }

    pub(crate) fn ensure_gdn_rec_alt(&mut self) -> Result<(), EngineError> {
        if self.num_gdn_layers == 0 || self.gdn_rec_alt.is_some() {
            return Ok(());
        }
        let bytes = self.num_gdn_layers * gdn_layer_state_bytes(&self.cfg).1;
        self.gdn_rec_alt = Some(self.runtime.alloc_device_aligned(bytes)?);
        Ok(())
    }

    pub(crate) fn gdn_plane_slot0(&self, plane_idx: usize) -> Result<DevSlice, EngineError> {
        let p = self
            .planes
            .gdn
            .ok_or_else(|| EngineError::Runtime("missing GDN planes".into()))?;
        self.state_arena
            .slice(p[plane_idx], 0)
            .ok_or_else(|| EngineError::Runtime("missing GDN slot 0".into()))
    }

    pub(crate) fn gdn_rec_pingpong_addrs(&self, gdn_idx: usize) -> Result<(u64, u64), EngineError> {
        let alt = self
            .gdn_rec_alt
            .as_ref()
            .ok_or_else(|| EngineError::Runtime("GDN ping-pong buffer unallocated".into()))?;
        let off = (gdn_idx * gdn_layer_state_bytes(&self.cfg).1) as u64;
        let (prim, sec) = (
            self.gdn_plane_slot0(1)?.addr() + off,
            alt.device_addr() + off,
        );
        Ok(if self.gdn_rec_swapped {
            (sec, prim)
        } else {
            (prim, sec)
        })
    }

    pub(crate) fn sync_gdn_rec_to_primary(&mut self) -> Result<(), EngineError> {
        if !self.gdn_rec_swapped || self.num_gdn_layers == 0 {
            return Ok(());
        }
        let alt = self
            .gdn_rec_alt
            .as_ref()
            .ok_or_else(|| EngineError::Runtime("GDN ping-pong buffer unallocated".into()))?;
        let rec = self.gdn_plane_slot0(1)?;
        let len = self.num_gdn_layers * gdn_layer_state_bytes(&self.cfg).1;
        self.state_arena
            .copy_slice_d2d_from_buf(rec, self.runtime.compute()?, alt, 0, len)?;
        self.gdn_rec_swapped = false;
        Ok(())
    }

    pub(crate) fn packed_moe_hot_slices(&self) -> Vec<HotExpertSlices> {
        collect_moe_hot_slices(&self.layers)
    }

    pub(crate) fn apply_prompt_hot_fill(
        &mut self,
        from_sketch: bool,
        prompt_tokens: usize,
    ) -> Result<(), EngineError> {
        let hot = self.packed_moe_hot_slices();
        if let Some(moe) = self.moe.exec.as_mut() {
            moe.apply_prompt_hot_fill(
                from_sketch,
                prompt_tokens,
                &mut self.weight_arena,
                &mut self.runtime,
                |l| hot[l],
            )?;
        }
        Ok(())
    }

    pub(crate) fn stage_dhc_embeddings_slot(
        &mut self,
        slot: usize,
        toks: &[i32],
        pos_start: usize,
    ) -> Result<(), EngineError> {
        let m = toks.len();
        if m == 0 || m > self.prefill_plan.chunk_size() {
            return Err(EngineError::Runtime(format!(
                "stage_dhc_embeddings_slot invalid m={m}"
            )));
        }
        let emb_b = (self.cfg.hidden_size as usize) * 2;
        self.step_tracker
            .record(StepEvent::EmbedRead((m * emb_b) as u64));
        let mm = (pos_start != usize::MAX)
            .then(|| self.slot_multimodal.get(slot).and_then(Option::as_ref))
            .flatten();
        fill_replicated_embeddings(
            &self.embed_tokens_f16,
            &self.cfg,
            mm,
            toks,
            pos_start,
            self.h_embed_stage.as_bytes_mut(),
            None,
        )?;
        let list = self.runtime.compute()?;
        Ok(self.ws.d_xhc.copy_h2d(
            &mut self.ws_arena,
            list,
            &self.h_embed_stage,
            0,
            m * 4 * emb_b,
            None,
            &[],
        )?)
    }

    pub(crate) fn run_dhc_final_collapse_rows(
        &mut self,
        x_hc: DevSlice,
        m: usize,
    ) -> Result<(), EngineError> {
        let (f, ws) = (self.dhc_final, self.ws);
        dispatch_hc_input_norm(
            (&self.catalog, &self.cfg, &self.weight_arena, &ws),
            self.runtime.compute()?,
            &mut self.ws_arena,
            &f.final_dhc,
            (f.mean_hc_weights, None, f.final_norm, x_hc, ws.d_norm),
            m,
            false,
        )
    }

    pub(crate) fn dhc_last_token_lm_head(
        &mut self,
        last_x_hc: DevSlice,
        want_logits: bool,
    ) -> Result<(i32, Option<Vec<f32>>), EngineError> {
        self.run_dhc_final_collapse_rows(last_x_hc, 1)?;
        let vocab = self.cfg.active_lm_head_vocab as usize;
        let (Some(h_out), Some(h_log)) = (self.h_out_tok.as_mut(), self.h_logits.as_mut()) else {
            return Err(EngineError::Runtime(
                "DHC LM host staging unallocated".into(),
            ));
        };
        dhc_lm_ctx!(self).readout_last_token((h_out, h_log), vocab, want_logits)
    }

    pub(crate) fn dhc_readout_batch_lm_masked(
        &mut self,
        scratch: &mut BatchDecodeScratch,
        m: usize,
        record_metrics: bool,
        t_lm: Instant,
        prepare_mask: &mut dyn FnMut(&mut Vec<u32>) -> Option<usize>,
        (out_vals, out_ids): (&mut [f32], &mut [i32]),
    ) -> Result<(), EngineError> {
        let active_vocab = self.cfg.active_lm_head_vocab as usize;
        let ws = self.ws;
        let mut lm_ctx = TargetLmCtx {
            cat: &self.catalog,
            list: self.runtime.compute()?,
            weight_arena: &self.weight_arena,
            ws_arena: &mut self.ws_arena,
            lm: self.dhc_final.lm_head,
            ws: LmHeadWsSlices {
                norm: ws.d_norm,
                logits_f16: ws.d_logits_f16,
                logits_f32: ws.d_logits,
                out_token: ws.d_out_token,
                argmax_vals: ws.d_argmax_vals,
                argmax_idxs: ws.d_argmax_idxs,
            },
        };
        lm_ctx.readout_batch_masked(
            &mut self.bitmask_staging,
            (&mut scratch.h_topk_vals, &mut scratch.h_topk_ids),
            m,
            active_vocab,
            prepare_mask,
            out_vals,
            out_ids,
        )?;
        if record_metrics {
            self.step_tracker.record(StepEvent::LmHead(t_lm.elapsed()));
        }
        Ok(())
    }

    pub(crate) fn dhc_readout_batch_lm(
        &mut self,
        scratch: &mut BatchDecodeScratch,
        m: usize,
        record_metrics: bool,
        t_lm: Instant,
        out: BatchLmOut<'_>,
    ) -> Result<(), EngineError> {
        dhc_lm_ctx!(self).readout_batch(
            (&mut scratch.h_topk_vals, &mut scratch.h_topk_ids),
            m,
            out,
        )?;
        if record_metrics {
            self.step_tracker.record(StepEvent::LmHead(t_lm.elapsed()));
        }
        Ok(())
    }

    pub(crate) fn dhc_flags(
        &self,
        [a, b, c, d, e, f, g]: [bool; 7],
        gdn_verify_mode: Option<GdnVerifyMode>,
    ) -> DhcExecFlags {
        args!(DhcExecFlags; allow_fuse_hc: a, use_fused_ab_conv: b, use_chunked_gdn: c,
            use_planar_qkv: d, use_split_gqa: e, target_tile: f, use_batch_moe: g,
            gdn_verify_mode: gdn_verify_mode,
            moe_quants: self.moe.exec.as_ref().map_or((ExpertQuant::W4A16G128, ExpertQuant::W4A16G128), crate::moe::MoeExecutor::quants))
    }

    fn dhc_static_addrs(&self) -> CompiledStaticAddrs {
        let mut rope =
            [(self.ws.d_rope_cos.addr(), self.ws.d_rope_sin.addr()); crate::MAX_VERIFY_M];
        for (dst, mm) in rope.iter_mut().zip(&self.slot_multimodal) {
            if let Some(m) = mm.as_ref() {
                *dst = m.rope_addrs();
            }
        }
        args!(CompiledStaticAddrs; rope_addrs_per_slot: rope, page_table: 0,
            slot_table: self.moe.exec.as_ref().map_or(0, crate::moe::MoeExecutor::d_slot_table_addr))
    }

    pub(crate) fn run_dhc_op_non_qsa(
        &mut self,
        op: FusedOp,
        batch: ExecBatch<'_>,
        pass: MoePass,
        flags: DhcExecFlags,
    ) -> Result<(), EngineError> {
        let (addrs, exp_b) = (
            self.dhc_static_addrs(),
            self.step_bytes.as_ref().map_or(0, |sb| sb.expert_bytes),
        );
        let mut dctx = super::super::dispatch_ctx!(
            self,
            addrs,
            batch,
            CompiledLmMode::Skip,
            pass,
            false,
            false,
            false,
            &[],
            None,
            flags
        );
        if let FusedOp::DhcMoeBlock { layer, .. } = op {
            let moe = self
                .moe
                .exec
                .as_mut()
                .ok_or_else(|| EngineError::Runtime("missing MoeExecutor".into()))?;
            self.moe.total_layer_tokens += batch.m() as u64;
            return run_live_dhc_moe(
                &mut dctx,
                &mut self.runtime,
                moe,
                Some((&mut self.step_tracker, exp_b)),
                layer as usize,
            );
        }
        let mut backend: CompiledBackend<'_> = CompiledBackend::Live(
            &mut self.runtime,
            self.moe.exec.as_mut(),
            &mut self.spec.aux,
            &mut self.moe.total_layer_tokens,
            None,
            None,
            None,
        );
        dispatch_fused_op(op, &mut dctx, &mut backend)
    }

    pub(crate) fn run_dhc_ops_loop(
        &mut self,
        batch: ExecBatch<'_>,
        ple_t: PleTarget<'_>,
        ple_prefetch_always: bool,
        lookahead: Option<(usize, usize)>,
        (pass, flags): (MoePass, DhcExecFlags),
        mut on_op: impl FnMut(&mut Self, FusedOp) -> Result<bool, EngineError>,
    ) -> Result<(), EngineError> {
        let overlap = self.ple_overlap_active();
        if overlap || (ple_prefetch_always && self.ple.is_some()) {
            self.run_ple_stage(ple_t, PleStage::Prefetch)?;
        }
        let ops: Vec<FusedOp> = self.program.ops_for_m(batch.m()).to_vec();
        for op in ops {
            if on_op(self, op)? {
                continue;
            }
            match op {
                FusedOp::EmbedLookup { .. }
                | FusedOp::DhcFinalCollapse { .. }
                | FusedOp::LmHeadArgmax { .. } => {}
                FusedOp::PleInject { layer } => {
                    if self.ple.is_some()
                        && self
                            .dhc_hc
                            .get(layer as usize)
                            .is_some_and(|h| h[0].dhc.active)
                    {
                        self.run_ple_stage(
                            ple_t,
                            if overlap {
                                PleStage::Gpu
                            } else {
                                PleStage::Full
                            },
                        )?;
                    }
                }
                FusedOp::DhcInputMix {
                    layer,
                    is_mlp: false,
                    ..
                } => {
                    if let Some((slot, pos)) = lookahead {
                        self.maybe_trigger_qsa_lookahead(slot, layer as usize, pos)?;
                    }
                    self.run_dhc_op_non_qsa(op, batch, pass, flags)?;
                }
                FusedOp::DhcMoeBlock { layer, .. } => {
                    self.run_dhc_op_non_qsa(op, batch, pass, flags)?;
                    if layer == 0 && overlap {
                        self.run_ple_stage(ple_t, PleStage::Host)?;
                    }
                }
                other => self.run_dhc_op_non_qsa(other, batch, pass, flags)?,
            }
        }
        Ok(())
    }

    fn dispatch_live_qsa_op(
        &mut self,
        layer: u16,
        batch: ExecBatch<'_>,
        flags: DhcExecFlags,
    ) -> Result<(), EngineError> {
        let l = layer as usize;
        let TokenMixerWeights::Qsa(qsa) = self.layers[l].token_mixer else {
            return Err(EngineError::Runtime(format!("layer {l} missing QSA")));
        };
        let (ahc, fuse) = (
            self.dhc_hc[l][0],
            dhc_mixer_fuses_hc(&self.cfg, &self.layers[l], flags.allow_fuse_hc),
        );
        self.run_live_qsa_layer(
            &qsa,
            batch,
            None,
            (
                flags.use_planar_qkv,
                flags.use_split_gqa,
                flags.target_tile,
                0,
            ),
            (fuse, ahc.post_addr(self.ws.d_hc_post), ahc.post_stride()),
        )
    }

    fn run_dhc_program_live(
        &mut self,
        batch: ExecBatch<'_>,
        ple_t: PleTarget<'_>,
        ple_prefetch_always: bool,
        pass: MoePass,
        flags: DhcExecFlags,
    ) -> Result<(), EngineError> {
        let lookahead = match (batch, &self.kv_store) {
            (
                ExecBatch::Single {
                    slot,
                    m: 1,
                    pos_start,
                },
                CompiledKvStore::Tiered(tkv),
            ) if tkv
                .host_sparse_kv
                .get(slot)
                .and_then(Option::as_ref)
                .is_some_and(
                    crate::kv::tiered::host_sparse::QsaHostSparseKv::has_active_lookahead,
                ) =>
            {
                Some((slot, pos_start))
            }
            _ => None,
        };
        let res = self.run_dhc_ops_loop(
            batch,
            ple_t,
            ple_prefetch_always,
            lookahead,
            (pass, flags),
            |e, op| {
                if let FusedOp::QsaAttention { layer, .. } = op {
                    e.dispatch_live_qsa_op(layer, batch, flags)?;
                    return Ok(true);
                }
                Ok(false)
            },
        );
        if let (Some((slot, _)), CompiledKvStore::Tiered(tkv)) = (lookahead, &mut self.kv_store) {
            if let Some(hsk) = tkv.host_sparse_kv[slot].as_mut() {
                if res.is_ok() {
                    hsk.decode_step = hsk.decode_step.wrapping_add(1);
                } else {
                    hsk.cancel_lookahead();
                }
            }
        }
        res
    }

    fn run_dhc_layer_pre_moe(
        &mut self,
        layer: usize,
        clamped: &[i32],
        pos_start: usize,
    ) -> Result<(), EngineError> {
        let (m, l) = (clamped.len(), layer as u16);
        let tt = self.prefill_plan.is_target_tile(m);
        let flags = self.dhc_flags([tt, tt, m > 1 && !tt, !tt, tt, tt, tt], None);
        let batch = args!(ExecBatch::Single; slot: 0, m: m, pos_start: pos_start);
        if layer == self.cfg.residual.ple_layer as usize
            && self.ple.is_some()
            && self.dhc_hc[layer][0].dhc.active
        {
            self.run_ple_stage(PleTarget::Slot(0, clamped, pos_start), PleStage::Full)?;
        }
        let mix = |is_mlp| args!(FusedOp::DhcInputMix; layer: l, is_mlp: is_mlp, src: WsSlot::Xhc, dst: WsSlot::Norm, post: WsSlot::HcPost);
        self.run_dhc_op_non_qsa(mix(false), batch, MoePass::Prefill, flags)?;
        match self.layers[layer].token_mixer {
            TokenMixerWeights::Gdn(g) => self.run_dhc_op_non_qsa(
                args!(FusedOp::GdnRecurrent; layer: l, gdn_idx: g.gdn_idx as u16, src: WsSlot::Norm, acc: WsSlot::Xhc),
                batch,
                MoePass::Prefill,
                flags,
            )?,
            TokenMixerWeights::Qsa(_) => self.dispatch_live_qsa_op(l, batch, flags)?,
            _ => {}
        }
        for op in [
            args!(FusedOp::DhcBlockInject; layer: l, block_out: WsSlot::MlpOut),
            mix(true),
        ] {
            self.run_dhc_op_non_qsa(op, batch, MoePass::Prefill, flags)?;
        }
        Ok(())
    }

    fn prepare_dhc_slot(
        &mut self,
        slot: usize,
        toks: &[i32],
        pos_start: usize,
    ) -> Result<Vec<i32>, EngineError> {
        let (m, vmax) = (toks.len(), self.cfg.vocab_size.saturating_sub(1) as i32);
        self.ensure_tiered_kv_backing_slot(slot, pos_start, m)?;
        self.ensure_mrope_pos_slot(slot, pos_start + m)?;
        let clamped: Vec<i32> = toks.iter().map(|&t| t.clamp(0, vmax)).collect();
        self.stage_dhc_embeddings_slot(slot, &clamped, pos_start)?;
        Ok(clamped)
    }

    fn push_slot_tok_m1(&mut self, slot: usize, pos: usize, tok: i32) {
        self.slot_tok_hist[slot] = [
            if pos >= 1 {
                self.slot_tok_hist[slot][1]
            } else {
                0
            },
            tok,
        ];
    }

    /// Executes a single-token (`M=1`) forward pass on `slot` for DHC-4 models.
    pub fn forward_dhc_single_token_slot(
        &mut self,
        slot: usize,
        tok_id: i32,
        pos: usize,
        opts: SingleTokenDecodeOpts,
    ) -> Result<(i32, Option<Vec<f32>>), EngineError> {
        if slot >= self.max_slots {
            return Err(EngineError::Runtime(format!(
                "slot={slot} >= max_slots={}",
                self.max_slots
            )));
        }
        let clamped = self.prepare_dhc_slot(slot, &[tok_id], pos)?;
        let is_prefill = opts.phase == SingleTokenPhase::Prefill;
        if let Some(sb) = self.step_bytes.as_ref() {
            self.step_tracker.record(StepEvent::GpuPass(sb, pos));
        }
        let pass = match (is_prefill, opts.allow_eplb) {
            (true, _) => MoePass::Prefill,
            (false, true) => MoePass::Decode,
            (false, false) => MoePass::DecodeNoEplb,
        };
        let flags = self.dhc_flags([true, true, false, false, true, false, false], None);
        self.run_dhc_program_live(
            args!(ExecBatch::Single; slot: slot, m: 1, pos_start: pos),
            PleTarget::Slot(slot, &clamped, pos),
            false,
            pass,
            flags,
        )?;
        self.push_slot_tok_m1(slot, pos, clamped[0]);
        let want_logits = match opts.readout {
            LogitReadout::Skip => {
                self.runtime.compute()?.synchronize()?;
                return Ok((0, None));
            }
            LogitReadout::ArgmaxOnly => false,
            LogitReadout::FullLogits => true,
        };
        let t_lm = Instant::now();
        let out = self.dhc_last_token_lm_head(self.ws.d_xhc, want_logits);
        if !is_prefill {
            self.step_tracker.record(StepEvent::LmHead(t_lm.elapsed()));
        }
        out
    }

    pub(crate) fn prefill_dhc_chunk_slot(
        &mut self,
        slot: usize,
        toks: &[i32],
        pos_start: usize,
        compute_logits: bool,
        want_logits: bool,
    ) -> Result<(i32, Option<Vec<f32>>), EngineError> {
        let m = toks.len();
        if m == 0 || m > self.prefill_plan.chunk_size() || slot >= self.max_slots {
            return Err(EngineError::Runtime(format!(
                "invalid chunk len={m} slot={slot}"
            )));
        }
        if m == 1 {
            return self.forward_dhc_single_token_slot(
                slot,
                toks[0],
                pos_start,
                SingleTokenDecodeOpts::prefill(compute_logits, want_logits),
            );
        }
        if let Some(first) = self.vram_cap_split(slot, pos_start, m) {
            self.prefill_dhc_chunk_slot(slot, &toks[..first], pos_start, false, false)?;
            return self.prefill_dhc_chunk_slot(
                slot,
                &toks[first..],
                pos_start + first,
                compute_logits,
                want_logits,
            );
        }
        let (clamped, tt) = (
            self.prepare_dhc_slot(slot, toks, pos_start)?,
            self.prefill_plan.is_target_tile(m),
        );
        let flags = self.dhc_flags([tt, tt, m > 1 && !tt, !tt, tt, tt, tt], None);
        self.run_dhc_program_live(
            args!(ExecBatch::Single; slot: slot, m: m, pos_start: pos_start),
            PleTarget::Slot(slot, &clamped, pos_start),
            true,
            MoePass::Prefill,
            flags,
        )?;
        self.advance_slot_tok_hist(slot, &clamped);
        if !compute_logits {
            self.runtime.compute()?.synchronize()?;
            return Ok((0, None));
        }
        let last_off = (m - 1) * 8 * self.cfg.hidden_size as usize;
        self.dhc_last_token_lm_head(self.ws.d_xhc.offset_bytes(last_off), want_logits)
    }

    pub(crate) fn prefill_dhc_chunk_slot_masked_topk64(
        &mut self,
        slot: usize,
        toks: &[i32],
        pos_start: usize,
        prepare_mask: &mut dyn FnMut(&mut Vec<u32>) -> Option<usize>,
        out_vals: &mut [f32],
        out_ids: &mut [i32],
    ) -> Result<(), EngineError> {
        let m = toks.len();
        if m == 0 || m > self.prefill_plan.chunk_size() || slot >= self.max_slots {
            return Err(EngineError::Runtime(format!(
                "invalid masked chunk len={m} slot={slot}"
            )));
        }
        if m == 1 {
            return self.forward_dhc_batch_decode_masked(
                &[slot],
                toks,
                &[pos_start],
                prepare_mask,
                out_vals,
                out_ids,
            );
        }
        if let Some(first) = self.vram_cap_split(slot, pos_start, m) {
            self.prefill_dhc_chunk_slot(slot, &toks[..first], pos_start, false, false)?;
            return self.prefill_dhc_chunk_slot_masked_topk64(
                slot,
                &toks[first..],
                pos_start + first,
                prepare_mask,
                out_vals,
                out_ids,
            );
        }
        let (clamped, tt) = (
            self.prepare_dhc_slot(slot, toks, pos_start)?,
            self.prefill_plan.is_target_tile(m),
        );
        let flags = self.dhc_flags([tt, tt, !tt, !tt, tt, tt, tt], None);
        self.run_dhc_program_live(
            args!(ExecBatch::Single; slot: slot, m: m, pos_start: pos_start),
            PleTarget::Slot(slot, &clamped, pos_start),
            true,
            MoePass::Prefill,
            flags,
        )?;
        self.advance_slot_tok_hist(slot, &clamped);
        let t_lm = Instant::now();
        let last_off = (m - 1) * 8 * self.cfg.hidden_size as usize;
        self.run_dhc_final_collapse_rows(self.ws.d_xhc.offset_bytes(last_off), 1)?;
        let mut scratch = match self.batch_scratch.take() {
            Some(s) => s,
            None => BatchDecodeScratch::alloc_with_runtime(
                &self.runtime,
                self.max_slots.max(1) * GPU_VERIFY_TOPK * 4,
            )?,
        };
        let res = self.dhc_readout_batch_lm_masked(
            &mut scratch,
            1,
            true,
            t_lm,
            prepare_mask,
            (out_vals, out_ids),
        );
        self.batch_scratch = Some(scratch);
        res
    }

    /// Prefills `token_ids` on DHC-4 models (supporting chunked, LBL, PageTail, and `on_hc` hooks).
    pub(crate) fn prefill_dhc_with_hc(
        &mut self,
        token_ids: &[i32],
        pos_start: usize,
        compute_logits: bool,
        want_logits: bool,
        mut on_hc: impl FnMut(&mut Self, usize, &[i32]) -> Result<(), EngineError>,
    ) -> Result<(i32, Option<Vec<f32>>), EngineError> {
        if token_ids.is_empty() {
            return Err(EngineError::Runtime(
                "prefill_dhc requires non-empty prompt".into(),
            ));
        }
        let chunk_cap = self.prefill_plan.chunk_size();
        let gpu_only = self
            .moe
            .exec
            .as_ref()
            .is_none_or(|m| m.has_indirect_experts() || m.all_layers_resident());
        let max_lbl = if gpu_only {
            0
        } else {
            max_lbl_window_tokens(
                self.cfg.hidden_size as usize,
                self.cfg.moe.num_experts_per_tok as usize,
                self.ws.d_xhc.alloc_bytes(),
                self.ws.d_pair_out.alloc_bytes(),
            )
        };
        let wide_end = self.prefill_plan.wide_end(pos_start + token_ids.len());
        let (mut off, mut last_out) = (0usize, (0i32, None));
        while off < token_ids.len() {
            let (cur_pos, rem) = (pos_start + off, token_ids.len() - off);
            let seg_rem = self.vram_cap_split(0, cur_pos, rem).unwrap_or(rem);
            let use_lbl = should_use_lbl_window(seg_rem, chunk_cap, max_lbl, gpu_only);
            let take = seg_rem.min(match wide_end {
                Some(end) if cur_pos >= end => MAX_FUSED_VERIFY_M,
                Some(end) => chunk_cap.min(end - cur_pos),
                None if use_lbl => max_lbl,
                None => chunk_cap,
            });
            let (comp, want, chunk) = (
                off + take == token_ids.len() && compute_logits,
                off + take == token_ids.len() && want_logits,
                &token_ids[off..off + take],
            );
            last_out = if use_lbl {
                self.run_lbl_window(chunk, cur_pos, comp, want, &mut on_hc)?
            } else {
                let output = self.prefill_dhc_chunk_slot(0, chunk, cur_pos, comp, want)?;
                on_hc(self, cur_pos, chunk)?;
                output
            };
            off += take;
        }
        if compute_logits {
            self.apply_prompt_hot_fill(false, pos_start + token_ids.len())?;
        }
        Ok(last_out)
    }

    pub(crate) fn forward_dhc_batch_decode_masked(
        &mut self,
        slots: &[usize],
        tokens: &[i32],
        positions: &[usize],
        prepare_mask: &mut dyn FnMut(&mut Vec<u32>) -> Option<usize>,
        out_vals: &mut [f32],
        out_ids: &mut [i32],
    ) -> Result<(), EngineError> {
        let b = slots.len();
        if b == 0 || b > self.max_slots || (b > 1 && self.max_slots <= 1) {
            return Err(EngineError::Runtime(format!(
                "invalid batch b={b} (max_slots={})",
                self.max_slots
            )));
        }
        if out_vals.len() < b * GPU_VERIFY_TOPK || out_ids.len() < b * GPU_VERIFY_TOPK {
            return Err(EngineError::Runtime("TopK64 output slice too small".into()));
        }
        let vmax = self.cfg.vocab_size.saturating_sub(1) as i32;
        let (mut clamped, mut dec_inputs, mut max_pos) =
            (Vec::with_capacity(b), Vec::with_capacity(b), 0usize);
        for i in 0..b {
            let (sid, tok, pos) = (slots[i], tokens[i].clamp(0, vmax), positions[i]);
            self.ensure_tiered_kv_backing_slot(sid, pos, 1)?;
            self.ensure_mrope_pos_slot(sid, pos + 1)?;
            clamped.push(tok);
            dec_inputs.push(args!(DecodeSlotInput; slot_id: sid, tok_id: tok, pos: pos));
            max_pos = max_pos.max(pos);
        }
        if let Some(sb) = self.step_bytes.as_ref() {
            self.step_tracker.record(StepEvent::GpuPass(sb, max_pos));
        }
        self.stage_dhc_embeddings_slot(0, &clamped, usize::MAX)?;
        let (batch, ple_t, flags) = if b == 1 {
            (
                args!(ExecBatch::Single; slot: slots[0], m: 1, pos_start: positions[0]),
                PleTarget::Slot(slots[0], &clamped[..1], positions[0]),
                self.dhc_flags([true, true, false, false, true, false, false], None),
            )
        } else {
            (
                ExecBatch::Multi { slots, positions },
                PleTarget::Batch(&dec_inputs),
                self.dhc_flags([false, false, false, false, true, false, true], None),
            )
        };
        self.run_dhc_program_live(batch, ple_t, false, MoePass::Decode, flags)?;
        for i in 0..b {
            self.push_slot_tok_m1(slots[i], positions[i], clamped[i]);
        }
        let t_lm = Instant::now();
        self.run_dhc_final_collapse_rows(self.ws.d_xhc, b)?;
        let mut scratch = match self.batch_scratch.take() {
            Some(s) => s,
            None => BatchDecodeScratch::alloc_with_runtime(
                &self.runtime,
                self.max_slots.max(1) * GPU_VERIFY_TOPK * 4,
            )?,
        };
        let res = self.dhc_readout_batch_lm_masked(
            &mut scratch,
            b,
            true,
            t_lm,
            prepare_mask,
            (out_vals, out_ids),
        );
        self.batch_scratch = Some(scratch);
        res
    }

    fn transfer_lbl_chunk(
        &mut self,
        lbl_ws: &mut LblHostWorkspace,
        (co, cm, has_sh, mlp_dhc): (usize, usize, bool, bool),
        to_dev: bool,
    ) -> Result<(), EngineError> {
        let (h, ws, a, l) = (
            self.cfg.hidden_size as usize,
            self.ws,
            &mut self.ws_arena,
            self.runtime.compute()?,
        );
        let mut xfer =
            |dev: DevSlice, host: &mut PinnedHostBuffer, st| -> Result<(), EngineError> {
                if to_dev {
                    dev.copy_h2d(a, l, host, co * st, cm * st, None, &[])?;
                } else {
                    dev.copy_d2h(a, l, host, co * st, cm * st, None, &[])?;
                }
                Ok(())
            };
        xfer(ws.d_xhc, &mut lbl_ws.x_hc, 8 * h)?;
        if mlp_dhc {
            xfer(ws.d_hc_post, &mut lbl_ws.mlp_post, 16)?;
        }
        if has_sh {
            xfer(ws.d_shared_out, &mut lbl_ws.shared_out, 2 * h)?;
            xfer(ws.d_shared_hc_post, &mut lbl_ws.shared_hc_post, 16)?;
        }
        Ok(())
    }

    fn run_lbl_window(
        &mut self,
        toks: &[i32],
        pos_start: usize,
        compute_logits: bool,
        want_logits: bool,
        on_hc: &mut impl FnMut(&mut Self, usize, &[i32]) -> Result<(), EngineError>,
    ) -> Result<(i32, Option<Vec<f32>>), EngineError> {
        self.ensure_tiered_kv_backing_slot(0, pos_start, toks.len())?;
        let cap = self.prefill_plan.chunk_size();
        let want = toks
            .len()
            .div_ceil(cap)
            .saturating_mul(cap)
            .clamp(cap, LBL_WINDOW_TOKENS);
        let mut lbl_ws = if let Some(mut ws) = self.lbl_ws.take().filter(|w| w.cap_w >= want) {
            ws.chunk_has_hot.resize(want.div_ceil(cap), false);
            ws
        } else {
            self.runtime.compute()?.synchronize()?;
            LblHostWorkspace::alloc(
                &self.runtime,
                want,
                cap,
                self.cfg.hidden_size as usize,
                (self.cfg.moe.num_experts_per_tok as usize).max(1),
            )?
        };
        let win = (toks.len(), cap, pos_start, toks.len().div_ceil(cap));
        let res = (|| -> Result<(i32, Option<Vec<f32>>), EngineError> {
            let (h, nl, ple_l, win_hist) = (
                self.cfg.hidden_size as usize,
                self.layers.len(),
                self.cfg.residual.ple_layer as usize,
                self.slot_tok_hist[0],
            );
            fill_replicated_embeddings(
                &self.embed_tokens_f16,
                &self.cfg,
                self.slot_multimodal[0].as_ref(),
                toks,
                pos_start,
                lbl_ws.x_hc.as_bytes_mut(),
                Some(&mut lbl_ws.clamped_toks),
            )?;
            if let Some(rp) = self.ple.as_deref_mut() {
                rp.cache.begin_direct_prefetch_tokens(
                    &rp.backing,
                    &rp.meta,
                    win_hist,
                    &lbl_ws.clamped_toks[..toks.len().min(64)],
                    pos_start,
                )?;
            }
            if nl > 0 {
                if ple_l == 0 {
                    self.slot_tok_hist[0] = win_hist;
                }
                for c in 0..win.3 {
                    self.lbl_phase_a(&mut lbl_ws, win, 0, c, true)?;
                }
            }
            for l in 0..nl {
                self.lbl_commit_layer(&mut lbl_ws, win, (l, nl, ple_l, win_hist), toks, on_hc)?;
            }
            self.slot_tok_hist[0] = win_hist;
            self.advance_slot_tok_hist(0, &lbl_ws.clamped_toks[..win.0]);
            if !compute_logits {
                self.runtime.compute()?.synchronize()?;
                return Ok((0, None));
            }
            let last_cm = (win.0 - (win.3 - 1) * cap).min(cap);
            self.dhc_last_token_lm_head(
                self.ws.d_xhc.offset_bytes((last_cm - 1) * 8 * h),
                want_logits,
            )
        })();
        self.lbl_ws = Some(lbl_ws);
        res
    }

    fn lbl_commit_layer(
        &mut self,
        lbl_ws: &mut LblHostWorkspace,
        win @ (win_m, cap, pos_start, chunks): (usize, usize, usize, usize),
        (l, nl, ple_l, win_hist): (usize, usize, usize, [i32; 2]),
        toks: &[i32],
        on_hc: &mut impl FnMut(&mut Self, usize, &[i32]) -> Result<(), EngineError>,
    ) -> Result<(), EngineError> {
        let (h, is_last) = (self.cfg.hidden_size as usize, l + 1 == nl);
        let (ws, mlp_hc, pm, moe, step, mut gpu) = lbl_moe_step!(self, l, cap);
        let (gpu_wrote, has_cpu) = moe.run_lbl_phase_b(
            step.cfg,
            l,
            &pm.hot_experts,
            &step.io,
            &mut gpu,
            lbl_ws,
            (win_m, cap, chunks),
        )?;
        let (has_sh, mlp_dhc) = (pm.shared_expert().is_some(), mlp_hc.dhc.active);
        for c in 0..chunks {
            let (co, cm, gw) = (
                c * cap,
                (win_m - c * cap).min(cap),
                gpu_wrote || lbl_ws.chunk_has_hot[c],
            );
            self.transfer_lbl_chunk(lbl_ws, (co, cm, has_sh, mlp_dhc), true)?;
            let (a, cl) = (&mut self.ws_arena, self.runtime.compute()?);
            for (ok, dst, src) in [
                (gw, ws.d_moe_out, &lbl_ws.hot_out),
                (
                    has_cpu,
                    if gw { ws.d_y_cpu } else { ws.d_moe_out },
                    &lbl_ws.y_cpu,
                ),
            ] {
                if ok {
                    dst.copy_h2d(a, cl, src, co * 2 * h, cm * 2 * h, None, &[])?;
                }
            }
            dispatch_inject_moe_residual(
                (&self.catalog, h, &ws),
                cl,
                &mlp_hc,
                &pm,
                (cm, gw || has_cpu, has_cpu && gw, false),
            )?;
            if is_last {
                on_hc(self, pos_start + co, &toks[co..co + cm])?;
            } else {
                if c == 0 && l + 1 == ple_l {
                    self.slot_tok_hist[0] = win_hist;
                }
                self.lbl_phase_a(lbl_ws, win, l + 1, c, false)?;
            }
        }
        Ok(())
    }

    fn lbl_phase_a(
        &mut self,
        lbl_ws: &mut LblHostWorkspace,
        (win_m, cap, pos_start, chunks): (usize, usize, usize, usize),
        layer: usize,
        c: usize,
        upload_xhc: bool,
    ) -> Result<(), EngineError> {
        let (h, co, ws) = (self.cfg.hidden_size as usize, c * cap, self.ws);
        let cm = (win_m - co).min(cap);
        if upload_xhc {
            let (a, cl) = (&mut self.ws_arena, self.runtime.compute()?);
            ws.d_xhc
                .copy_h2d(a, cl, &lbl_ws.x_hc, co * 8 * h, cm * 8 * h, None, &[])?;
        }
        self.run_dhc_layer_pre_moe(layer, &lbl_ws.clamped_toks[co..co + cm], pos_start + co)?;
        if layer == self.cfg.residual.ple_layer as usize {
            self.advance_slot_tok_hist(0, &lbl_ws.clamped_toks[co..co + cm]);
        }
        let (_, mlp_hc, pm, moe, step, mut gpu) = lbl_moe_step!(self, layer, cm);
        moe.lbl_phase_a_route_and_d2h(&step, &mut gpu, lbl_ws, (co, c + 1 == chunks))?;
        self.transfer_lbl_chunk(
            lbl_ws,
            (co, cm, pm.shared_expert().is_some(), mlp_hc.dhc.active),
            false,
        )
    }
}
