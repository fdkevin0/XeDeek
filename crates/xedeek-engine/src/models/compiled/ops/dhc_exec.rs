//! Live DHC-4 (`Qwen4` / `FlashNext`) execution paths over static `CompiledProgram` tapes:
//! `M=1` decode, `M=B` continuous batching, chunked/LBL/PageTail prefill, and `M=1..=8` MTP verify.

use std::time::Instant;

use xedeek_l0::DeviceBuffer;

use crate::gdn::{gdn_layer_state_bytes, GdnDispatchEnv, GdnRecurrentMode, GdnStepArgs};
use crate::kv::MAX_FUSED_VERIFY_M;
use crate::lm_head::{BatchLmOut, LmHeadWsSlices, TargetLmCtx};
use crate::moe::{max_lbl_window_tokens, HotExpertSlices, MoePass, GPU_VERIFY_TOPK};
use crate::ple::runtime::{DecodeSlotInput, PleStage, PleTarget};
use crate::telemetry::op_profiler::{
    OP_TAG_GDN_AB_CONV, OP_TAG_GDN_OUT, OP_TAG_GDN_QKV_Z, OP_TAG_GDN_RECURRENT,
};
use crate::telemetry::step_metrics::StepEvent;
use crate::EngineError;

use super::super::{
    args, ChannelMixerWeights, CompiledDispatchCtx, CompiledEngine, CompiledKvStore,
    CompiledLmMode, CompiledStaticAddrs, DhcExecFlags, ExecBatch, FusedOp, SparseOverrideSource,
    TokenMixerWeights, WsSlot,
};
use super::dhc::{
    dhc_mixer_fuses_hc, dispatch_hc_input_norm, dispatch_linear_or_hc_inject,
    fill_replicated_embeddings, run_lbl_window, run_live_dhc_moe, should_use_lbl_window,
};
use super::mtp_verify::{
    supports_fused_verify_m1_4, BatchDecodeScratch, GdnVerifyMode, VerifyWorkspace,
};
use super::ple::{ple_overlap_active, run_ple_stage};
use super::qsa::{
    ensure_tiered_kv_backing_slot, maybe_trigger_qsa_lookahead, run_live_qsa_layer, vram_cap_split,
};
use super::{dispatch_fused_op, CompiledBackend};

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
    /// Derives [`LogitReadout`] from `(compute_logits, want_logits)` booleans.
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
        Self {
            readout: LogitReadout::from_flags(true, want_logits),
            phase: SingleTokenPhase::Decode,
            allow_eplb: true,
        }
    }
    /// Greedy decode options (`argmax` only, EPLB enabled).
    #[must_use]
    pub const fn decode_greedy() -> Self {
        Self::decode(false)
    }
    /// Decode options with EPLB disabled (for deterministic parity / op profiling).
    #[must_use]
    pub const fn decode_no_eplb(want_logits: bool) -> Self {
        Self {
            allow_eplb: false,
            ..Self::decode(want_logits)
        }
    }
    /// Single-token prefill options (`allow_eplb = false`).
    #[must_use]
    pub const fn prefill(compute_logits: bool, want_logits: bool) -> Self {
        Self {
            readout: LogitReadout::from_flags(compute_logits, want_logits),
            phase: SingleTokenPhase::Prefill,
            allow_eplb: false,
        }
    }
}

impl CompiledEngine {
    pub(crate) fn ensure_gdn_rec_alt(&mut self) -> Result<(), EngineError> {
        if self.num_gdn_layers == 0 || self.gdn_rec_alt.is_some() {
            return Ok(());
        }
        let (_, rec_b) = gdn_layer_state_bytes(&self.cfg);
        self.gdn_rec_alt = Some(DeviceBuffer::alloc_aligned(
            self.runtime.context(),
            self.num_gdn_layers * rec_b,
        )?);
        Ok(())
    }

    pub(crate) fn gdn_rec_pingpong_addrs(&self, gdn_idx: usize) -> Result<(u64, u64), EngineError> {
        let alt = self
            .gdn_rec_alt
            .as_ref()
            .ok_or_else(|| EngineError::Runtime("GDN ping-pong buffer unallocated".into()))?;
        let [_, rec_id] = self
            .planes
            .gdn
            .ok_or_else(|| EngineError::Runtime("missing GDN planes".into()))?;
        let (_, rec_b) = gdn_layer_state_bytes(&self.cfg);
        let off = (gdn_idx * rec_b) as u64;
        let primary_addr = self
            .state_arena
            .slice(rec_id, 0)
            .ok_or_else(|| EngineError::Runtime("missing GDN rec slot 0".into()))?
            .addr()
            + off;
        let alt_addr = alt.device_addr() + off;
        Ok(if self.gdn_rec_swapped {
            (alt_addr, primary_addr)
        } else {
            (primary_addr, alt_addr)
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
        let [_, rec_id] = self
            .planes
            .gdn
            .ok_or_else(|| EngineError::Runtime("missing GDN planes".into()))?;
        let (_, rec_b) = gdn_layer_state_bytes(&self.cfg);
        let rec_slice = self
            .state_arena
            .slice(rec_id, 0)
            .ok_or_else(|| EngineError::Runtime("missing GDN rec slot 0".into()))?;
        let list = self.runtime.compute()?;
        rec_slice.copy_d2d_from_buf(
            self.state_arena.arena_mut(),
            list,
            alt,
            0,
            self.num_gdn_layers * rec_b,
            None,
            &[],
        )?;
        self.gdn_rec_swapped = false;
        Ok(())
    }

    pub(crate) fn apply_prompt_hot_fill(
        &mut self,
        from_sketch: bool,
        prompt_tokens: usize,
    ) -> Result<(), EngineError> {
        let hot: Vec<_> = self
            .layers
            .iter()
            .map(|l| match l.channel_mixer {
                ChannelMixerWeights::PackedMoe(ref pm) => pm.hot_experts,
                _ => HotExpertSlices::default(),
            })
            .collect();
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
                "stage_dhc_embeddings_slot invalid batch size {m}"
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
        self.ws.d_xhc.copy_h2d(
            &mut self.ws_arena,
            list,
            &self.h_embed_stage,
            0,
            m * 4 * emb_b,
            None,
            &[],
        )?;
        Ok(())
    }

    pub(crate) fn run_dhc_final_collapse_rows(
        &mut self,
        x_hc: crate::causal_target::DevSlice,
        m: usize,
    ) -> Result<(), EngineError> {
        let (fn_w, mh, fdhc, ws) = (
            self.dhc_final.final_norm,
            self.dhc_final.mean_hc_weights,
            self.dhc_final.final_dhc,
            self.ws,
        );
        dispatch_hc_input_norm(
            (&self.catalog, &self.cfg, &self.weight_arena, &ws),
            self.runtime.compute()?,
            &mut self.ws_arena,
            &fdhc,
            (mh, None, fn_w, x_hc, ws.d_norm),
            m,
            false,
        )
    }

    pub(crate) fn dhc_last_token_lm_head(
        &mut self,
        last_x_hc: crate::causal_target::DevSlice,
        want_logits: bool,
    ) -> Result<(i32, Option<Vec<f32>>), EngineError> {
        self.run_dhc_final_collapse_rows(last_x_hc, 1)?;
        let vocab = self.cfg.active_lm_head_vocab as usize;
        let ws = self.ws;
        let (Some(h_out), Some(h_log)) = (self.h_out_tok.as_mut(), self.h_logits.as_mut()) else {
            return Err(EngineError::Runtime("DHC LM host staging unallocated".into()));
        };
        let mut lm = TargetLmCtx {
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
        lm.readout_last_token((h_out, h_log), vocab, want_logits)
    }

    pub(crate) fn dhc_readout_batch_lm(
        &mut self,
        scratch: &mut BatchDecodeScratch,
        m: usize,
        record_metrics: bool,
        t_lm: Instant,
        out: BatchLmOut<'_>,
    ) -> Result<(), EngineError> {
        let ws = self.ws;
        let mut lm = TargetLmCtx {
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
        lm.readout_batch((&mut scratch.h_topk_vals, &mut scratch.h_topk_ids), m, out)?;
        if record_metrics {
            self.step_tracker.record(StepEvent::LmHead(t_lm.elapsed()));
        }
        Ok(())
    }

    fn dhc_static_addrs(&self) -> CompiledStaticAddrs {
        let mut rope = [(self.ws.d_rope_cos.addr(), self.ws.d_rope_sin.addr()); crate::MAX_VERIFY_M];
        for (dst, mm) in rope.iter_mut().zip(&self.slot_multimodal) {
            if let Some(m) = mm.as_ref() {
                *dst = m.rope_addrs();
            }
        }
        args!(CompiledStaticAddrs; rope_addrs_per_slot: rope, page_table: 0,
            slot_table: self.moe.exec.as_ref().map_or(0, crate::moe::MoeExecutor::d_slot_table_addr))
    }

    fn run_dhc_op_non_qsa(
        &mut self,
        op: FusedOp,
        batch: ExecBatch<'_>,
        pass: MoePass,
        flags: DhcExecFlags,
    ) -> Result<(), EngineError> {
        let addrs = self.dhc_static_addrs();
        let gdn_alt = self.gdn_rec_alt.as_ref().map_or(0, DeviceBuffer::device_addr);
        let exp_b = self.step_bytes.as_ref().map_or(0, |sb| sb.expert_bytes);
        let mut dctx = args!(CompiledDispatchCtx;
            catalog: &self.catalog, cfg: &self.cfg, weight_arena: &mut self.weight_arena,
            state_arena: &self.state_arena, ws_arena: &mut self.ws_arena, norm_weights: &self.norm_weights,
            wide_conns: &self.wide_conns, wide_readout_w: self.wide_readout_w,
            dhc_hc: &self.dhc_hc, dhc_final: self.dhc_final, dhc_exec: flags,
            gdn_rec_alt_addr: gdn_alt, gdn_rec_swapped: self.gdn_rec_swapped,
            layers: &self.layers, kv: self.kv_store.view(0),
            gdn_planes: self.planes.gdn, qsa_k_idx_planes: &self.planes.qsa_k_idx,
            gdp_planes: &self.planes.gdp, dsa_planes: &self.planes.dsa,
            ws: &self.ws, nvfp4_seq: self.nvfp4_seq.as_ref(), addrs: addrs,
            sparse_overrides: SparseOverrideSource::None,
            pad_k: self.pad_k, prefill_chunk_m: self.prefill_chunk_m, batch: batch,
            lm_mode: CompiledLmMode::Skip, moe_pass: pass, moe_top_p: self.moe.top_p,
            moe_min_k: self.moe.min_k, capture_aux: false, record_gdn_replay: false,
            record_gdp_snaps: false, probe_blocks: &[], spec_rollback: None,
            attn_res: None, mutable_patches: None);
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
        );
        dispatch_fused_op(op, &mut dctx, &mut backend)
    }

    fn run_dhc_program_live(
        &mut self,
        batch: ExecBatch<'_>,
        ple_target: PleTarget<'_>,
        ple_prefetch_always: bool,
        pass: MoePass,
        flags: DhcExecFlags,
    ) -> Result<(), EngineError> {
        let overlap = ple_overlap_active(self);
        if overlap || (ple_prefetch_always && self.ple.is_some()) {
            run_ple_stage(self, ple_target, PleStage::Prefetch)?;
        }
        let lookahead = match batch {
            ExecBatch::Single {
                slot,
                m: 1,
                pos_start,
            } => match &self.kv_store {
                CompiledKvStore::Tiered(tkv)
                    if tkv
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
            },
            _ => None,
        };
        let ops: Vec<FusedOp> = self.program.ops_for_m(batch.m()).to_vec();
        let res = (|| -> Result<(), EngineError> {
            for op in ops {
                match op {
                    FusedOp::EmbedLookup { .. }
                    | FusedOp::DhcFinalCollapse { .. }
                    | FusedOp::LmHeadArgmax { .. } => {}
                    FusedOp::PleInject { layer } => {
                        let l = layer as usize;
                        if self.ple.is_some()
                            && self.dhc_hc.get(l).is_some_and(|h| h[0].dhc.active)
                        {
                            run_ple_stage(
                                self,
                                ple_target,
                                if overlap { PleStage::Gpu } else { PleStage::Full },
                            )?;
                        }
                    }
                    FusedOp::DhcInputMix {
                        layer,
                        is_mlp: false,
                        ..
                    } => {
                        if let Some((slot, pos)) = lookahead {
                            maybe_trigger_qsa_lookahead(self, slot, layer as usize, pos)?;
                        }
                        self.run_dhc_op_non_qsa(op, batch, pass, flags)?;
                    }
                    FusedOp::QsaAttention { layer, .. } => {
                        let l = layer as usize;
                        let TokenMixerWeights::Qsa(qsa) = self.layers[l].token_mixer else {
                            return Err(EngineError::Runtime(format!("layer {l} missing QSA")));
                        };
                        let attn_hc = self.dhc_hc[l][0];
                        let fuse = dhc_mixer_fuses_hc(&self.cfg, &self.layers[l], flags.allow_fuse_hc);
                        let fuse_hc = (
                            fuse,
                            attn_hc.post_addr(self.ws.d_hc_post),
                            attn_hc.post_stride(),
                        );
                        run_live_qsa_layer(
                            self,
                            &qsa,
                            batch,
                            None,
                            (flags.use_planar_qkv, flags.use_split_gqa, flags.target_tile, 0),
                            fuse_hc,
                        )?;
                    }
                    FusedOp::DhcMoeBlock { layer, .. } => {
                        self.run_dhc_op_non_qsa(op, batch, pass, flags)?;
                        if layer == 0 && overlap {
                            run_ple_stage(self, ple_target, PleStage::Host)?;
                        }
                    }
                    other => self.run_dhc_op_non_qsa(other, batch, pass, flags)?,
                }
            }
            Ok(())
        })();
        if let Some((slot, _)) = lookahead {
            if let CompiledKvStore::Tiered(tkv) = &mut self.kv_store {
                if let Some(hsk) = tkv.host_sparse_kv[slot].as_mut() {
                    if res.is_ok() {
                        hsk.decode_step = hsk.decode_step.wrapping_add(1);
                    } else {
                        hsk.cancel_lookahead();
                    }
                }
            }
        }
        res
    }

    pub(crate) fn run_dhc_layer_pre_moe(
        &mut self,
        layer: usize,
        clamped: &[i32],
        pos_start: usize,
    ) -> Result<(), EngineError> {
        let m = clamped.len();
        let target_tile = self.prefill_plan.is_target_tile(m);
        let flags = DhcExecFlags {
            allow_fuse_hc: target_tile,
            use_fused_ab_conv: target_tile,
            use_chunked_gdn: m > 1 && !target_tile,
            use_planar_qkv: !target_tile,
            use_split_gqa: target_tile,
            target_tile,
            use_batch_moe: target_tile,
            gdn_verify_mode: None,
            moe_quants: self.moe.exec.as_ref().map_or(
                (
                    crate::causal_target::ExpertQuant::W4A16G128,
                    crate::causal_target::ExpertQuant::W4A16G128,
                ),
                crate::moe::MoeExecutor::quants,
            ),
        };
        let batch = ExecBatch::Single {
            slot: 0,
            m,
            pos_start,
        };
        let l_u16 = layer as u16;
        if self.ple.is_some()
            && self.dhc_hc[layer][0].dhc.active
            && layer == self.cfg.residual.ple_layer as usize
        {
            run_ple_stage(self, PleTarget::Slot(0, clamped, pos_start), PleStage::Full)?;
        }
        self.run_dhc_op_non_qsa(
            args!(FusedOp::DhcInputMix; layer: l_u16, is_mlp: false, src: WsSlot::Xhc, dst: WsSlot::Norm, post: WsSlot::HcPost),
            batch,
            MoePass::Prefill,
            flags,
        )?;
        match self.layers[layer].token_mixer {
            TokenMixerWeights::Gdn(g) => {
                self.run_dhc_op_non_qsa(
                    args!(FusedOp::GdnRecurrent; layer: l_u16, gdn_idx: g.gdn_idx as u16, src: WsSlot::Norm, acc: WsSlot::Xhc),
                    batch,
                    MoePass::Prefill,
                    flags,
                )?;
            }
            TokenMixerWeights::Qsa(qsa) => {
                let attn_hc = self.dhc_hc[layer][0];
                let fuse = dhc_mixer_fuses_hc(&self.cfg, &self.layers[layer], flags.allow_fuse_hc);
                let fuse_hc = (
                    fuse,
                    attn_hc.post_addr(self.ws.d_hc_post),
                    attn_hc.post_stride(),
                );
                run_live_qsa_layer(
                    self,
                    &qsa,
                    batch,
                    None,
                    (flags.use_planar_qkv, flags.use_split_gqa, target_tile, 0),
                    fuse_hc,
                )?;
            }
            _ => {}
        }
        self.run_dhc_op_non_qsa(
            args!(FusedOp::DhcBlockInject; layer: l_u16, block_out: WsSlot::MlpOut),
            batch,
            MoePass::Prefill,
            flags,
        )?;
        self.run_dhc_op_non_qsa(
            args!(FusedOp::DhcInputMix; layer: l_u16, is_mlp: true, src: WsSlot::Xhc, dst: WsSlot::Norm, post: WsSlot::HcPost),
            batch,
            MoePass::Prefill,
            flags,
        )
    }

    pub(crate) fn run_dhc_verify_chunk(
        &mut self,
        vws: &mut VerifyWorkspace,
        rows: &[i32],
        pos_start: usize,
        replay_row: usize,
        vram_prefix_m: usize,
    ) -> Result<(), EngineError> {
        let m = rows.len();
        let gdn_mode = vws.gdn_verify_mode();
        let allow_fuse = supports_fused_verify_m1_4(m);
        let flags = DhcExecFlags {
            allow_fuse_hc: allow_fuse,
            use_fused_ab_conv: allow_fuse,
            use_chunked_gdn: false,
            use_planar_qkv: false,
            use_split_gqa: true,
            target_tile: true,
            use_batch_moe: m > 1,
            gdn_verify_mode: Some(gdn_mode),
            moe_quants: self.moe.exec.as_ref().map_or(
                (
                    crate::causal_target::ExpertQuant::W4A16G128,
                    crate::causal_target::ExpertQuant::W4A16G128,
                ),
                crate::moe::MoeExecutor::quants,
            ),
        };
        let batch = ExecBatch::Single {
            slot: 0,
            m,
            pos_start,
        };
        let ple_target = PleTarget::Slot(0, rows, pos_start);
        let overlap = ple_overlap_active(self);
        if overlap || self.ple.is_some() {
            run_ple_stage(self, ple_target, PleStage::Prefetch)?;
        }
        let pass = MoePass::VerifyAt(replay_row);
        let ops: Vec<FusedOp> = self.program.ops_for_m(m).to_vec();
        for op in ops {
            match op {
                FusedOp::EmbedLookup { .. }
                | FusedOp::DhcFinalCollapse { .. }
                | FusedOp::LmHeadArgmax { .. } => {}
                FusedOp::PleInject { layer } => {
                    if self.ple.is_some()
                        && self.dhc_hc.get(layer as usize).is_some_and(|h| h[0].dhc.active)
                    {
                        run_ple_stage(
                            self,
                            ple_target,
                            if overlap { PleStage::Gpu } else { PleStage::Full },
                        )?;
                    }
                }
                FusedOp::GdnRecurrent { layer, gdn_idx, .. } => {
                    let l = layer as usize;
                    let gl = gdn_idx as usize;
                    if gdn_mode != GdnVerifyMode::PingPongM2 {
                        vws.wait_gdn_snapshot_for_layer(self, gl)?;
                    }
                    let TokenMixerWeights::Gdn(gdn) = self.layers[l].token_mixer else {
                        return Err(EngineError::Runtime(format!("layer {l} missing GDN")));
                    };
                    let replay = (gdn_mode != GdnVerifyMode::PingPongM2).then_some(replay_row);
                    let rec_mode = match gdn_mode {
                        GdnVerifyMode::Standard => GdnRecurrentMode::Standard,
                        GdnVerifyMode::PingPongM2 => {
                            let (s, d) = self.gdn_rec_pingpong_addrs(gl)?;
                            GdnRecurrentMode::PingPongM2(s, d)
                        }
                        GdnVerifyMode::PingPongBatched => {
                            let (s, d) = self.gdn_rec_pingpong_addrs(gl)?;
                            GdnRecurrentMode::PingPongBatched(s, d)
                        }
                    };
                    let [conv_id, rec_id] = self
                        .planes
                        .gdn
                        .ok_or_else(|| EngineError::Runtime("missing GDN planes".into()))?;
                    let (conv_b, rec_b) = gdn_layer_state_bytes(&self.cfg);
                    let conv_addr = self
                        .state_arena
                        .slice(conv_id, 0)
                        .ok_or_else(|| EngineError::Runtime("missing GDN conv".into()))?
                        .addr()
                        + (gl * conv_b) as u64;
                    let rec_addr = if self.gdn_rec_swapped {
                        self.gdn_rec_alt
                            .as_ref()
                            .ok_or_else(|| EngineError::Runtime("missing gdn_rec_alt".into()))?
                            .device_addr()
                            + (gl * rec_b) as u64
                    } else {
                        self.state_arena
                            .slice(rec_id, 0)
                            .ok_or_else(|| EngineError::Runtime("missing GDN rec".into()))?
                            .addr()
                            + (gl * rec_b) as u64
                    };
                    let (replay_qkv, a_dst, b_dst) = vws.gdn_replay_targets(self, gl, replay, m)?;
                    let ws = self.ws;
                    let cs = [conv_addr];
                    let rs = [rec_addr];
                    let ps = [pos_start as i32];
                    let mut env = GdnDispatchEnv {
                        catalog: &self.catalog,
                        cfg: &self.cfg,
                        weight_arena: &self.weight_arena,
                        ws_arena: &mut self.ws_arena,
                        ws: [
                            ws.d_norm,
                            ws.d_gdn_qkv,
                            ws.d_gdn_qkv_conv,
                            ws.d_gdn_z,
                            ws.d_gdn_out,
                        ],
                        gate_type: self.cfg.effective_gdn_gate_type(),
                        profile_tags: Some([
                            OP_TAG_GDN_QKV_Z,
                            OP_TAG_GDN_AB_CONV,
                            OP_TAG_GDN_RECURRENT,
                        ]),
                    };
                    let sa = GdnStepArgs {
                        replay_qkv,
                        a_dst,
                        b_dst,
                        conv_states: &cs,
                        rec_states: &rs,
                        positions: &ps,
                        step_m: m as i32,
                        use_fused_ab_conv: allow_fuse,
                        rec_mode,
                    };
                    let list = self.runtime.compute()?;
                    let mi = crate::gdn::dispatch_gdn_core(&mut env, list, &gdn, sa)?;
                    list.set_profile_tag(OP_TAG_GDN_OUT);
                    let attn_hc = self.dhc_hc[l][0];
                    let fuse = dhc_mixer_fuses_hc(&self.cfg, &self.layers[l], allow_fuse);
                    dispatch_linear_or_hc_inject(
                        (&self.catalog, &self.weight_arena, &mut self.ws_arena, &ws),
                        list,
                        ws.d_gdn_out,
                        &gdn.out,
                        mi,
                        (
                            fuse,
                            attn_hc.post_addr(ws.d_hc_post),
                            attn_hc.post_stride(),
                        ),
                    )?;
                }
                FusedOp::QsaAttention { layer, .. } => {
                    let l = layer as usize;
                    let TokenMixerWeights::Qsa(qsa) = self.layers[l].token_mixer else {
                        return Err(EngineError::Runtime(format!("layer {l} missing QSA")));
                    };
                    let replay_idx = vws.qsa_idx_qk_replay_dst(
                        self,
                        qsa.qsa_idx,
                        qsa.idx_qk_w.addr() != 0,
                        replay_row,
                        m,
                    )?;
                    let attn_hc = self.dhc_hc[l][0];
                    let fuse = dhc_mixer_fuses_hc(&self.cfg, &self.layers[l], allow_fuse);
                    run_live_qsa_layer(
                        self,
                        &qsa,
                        batch,
                        replay_idx,
                        (false, true, true, vram_prefix_m),
                        (
                            fuse,
                            attn_hc.post_addr(self.ws.d_hc_post),
                            attn_hc.post_stride(),
                        ),
                    )?;
                }
                FusedOp::DhcMoeBlock { layer, .. } => {
                    self.run_dhc_op_non_qsa(op, batch, pass, flags)?;
                    if layer == 0 && overlap {
                        run_ple_stage(self, ple_target, PleStage::Host)?;
                    }
                }
                other => self.run_dhc_op_non_qsa(other, batch, pass, flags)?,
            }
        }
        Ok(())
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
                "forward_dhc_single_token_slot slot={slot} >= max_slots={}",
                self.max_slots
            )));
        }
        let clamped_tok = tok_id.clamp(0, self.cfg.vocab_size.saturating_sub(1) as i32);
        let is_prefill = opts.phase == SingleTokenPhase::Prefill;
        ensure_tiered_kv_backing_slot(self, slot, pos, 1)?;
        self.ensure_mrope_pos_slot(slot, pos + 1)?;
        if let Some(sb) = self.step_bytes.as_ref() {
            self.step_tracker.record(StepEvent::GpuPass(sb, pos));
        }
        self.stage_dhc_embeddings_slot(slot, &[clamped_tok], pos)?;
        let pass = if is_prefill {
            MoePass::Prefill
        } else if opts.allow_eplb {
            MoePass::Decode
        } else {
            MoePass::DecodeNoEplb
        };
        let flags = DhcExecFlags {
            allow_fuse_hc: true,
            use_fused_ab_conv: true,
            use_chunked_gdn: false,
            use_planar_qkv: false,
            use_split_gqa: true,
            target_tile: false,
            use_batch_moe: false,
            gdn_verify_mode: None,
            moe_quants: self.moe.exec.as_ref().map_or(
                (
                    crate::causal_target::ExpertQuant::W4A16G128,
                    crate::causal_target::ExpertQuant::W4A16G128,
                ),
                crate::moe::MoeExecutor::quants,
            ),
        };
        let tok = [clamped_tok];
        self.run_dhc_program_live(
            ExecBatch::Single {
                slot,
                m: 1,
                pos_start: pos,
            },
            PleTarget::Slot(slot, &tok, pos),
            false,
            pass,
            flags,
        )?;
        let prev1 = if pos >= 1 { self.slot_tok_hist[slot][1] } else { 0 };
        self.slot_tok_hist[slot] = [prev1, clamped_tok];
        let want_logits = match opts.readout {
            LogitReadout::Skip => {
                self.runtime.compute()?.synchronize()?;
                return Ok((0, None));
            }
            LogitReadout::ArgmaxOnly => false,
            LogitReadout::FullLogits => true,
        };
        let (last_hc, t_lm) = (self.ws.d_xhc, Instant::now());
        let out = self.dhc_last_token_lm_head(last_hc, want_logits);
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
        let max_c = self.prefill_plan.chunk_size();
        if toks.is_empty() || toks.len() > max_c || slot >= self.max_slots {
            return Err(EngineError::Runtime(format!(
                "prefill_dhc_chunk_slot invalid len={} (1..={max_c}), slot={slot}",
                toks.len()
            )));
        }
        if toks.len() == 1 {
            return self.forward_dhc_single_token_slot(
                slot,
                toks[0],
                pos_start,
                SingleTokenDecodeOpts::prefill(compute_logits, want_logits),
            );
        }
        if let Some(first) = vram_cap_split(self, slot, pos_start, toks.len()) {
            self.prefill_dhc_chunk_slot(slot, &toks[..first], pos_start, false, false)?;
            return self.prefill_dhc_chunk_slot(
                slot,
                &toks[first..],
                pos_start + first,
                compute_logits,
                want_logits,
            );
        }
        let m = toks.len();
        ensure_tiered_kv_backing_slot(self, slot, pos_start, m)?;
        self.ensure_mrope_pos_slot(slot, pos_start + m)?;
        let (hidden, vmax) = (
            self.cfg.hidden_size as usize,
            self.cfg.vocab_size.saturating_sub(1) as i32,
        );
        let clamped: Vec<i32> = toks.iter().map(|&t| t.clamp(0, vmax)).collect();
        self.stage_dhc_embeddings_slot(slot, &clamped, pos_start)?;
        let target_tile = self.prefill_plan.is_target_tile(m);
        let flags = DhcExecFlags {
            allow_fuse_hc: target_tile,
            use_fused_ab_conv: target_tile,
            use_chunked_gdn: m > 1 && !target_tile,
            use_planar_qkv: !target_tile,
            use_split_gqa: target_tile,
            target_tile,
            use_batch_moe: target_tile,
            gdn_verify_mode: None,
            moe_quants: self.moe.exec.as_ref().map_or(
                (
                    crate::causal_target::ExpertQuant::W4A16G128,
                    crate::causal_target::ExpertQuant::W4A16G128,
                ),
                crate::moe::MoeExecutor::quants,
            ),
        };
        self.run_dhc_program_live(
            ExecBatch::Single { slot, m, pos_start },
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
        let last_hc = self.ws.d_xhc.offset_bytes((m - 1) * 8 * hidden);
        self.dhc_last_token_lm_head(last_hc, want_logits)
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
            let seg_rem = vram_cap_split(self, 0, cur_pos, rem).unwrap_or(rem);
            let use_lbl = should_use_lbl_window(seg_rem, chunk_cap, max_lbl, gpu_only);
            let take = seg_rem.min(match wide_end {
                Some(end) if cur_pos >= end => MAX_FUSED_VERIFY_M,
                Some(end) => chunk_cap.min(end - cur_pos),
                None if use_lbl => max_lbl,
                None => chunk_cap,
            });
            let is_last = off + take == token_ids.len();
            let (comp, want, chunk) = (
                is_last && compute_logits,
                is_last && want_logits,
                &token_ids[off..off + take],
            );
            last_out = if use_lbl {
                run_lbl_window(self, chunk, cur_pos, comp, want, &mut on_hc)?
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

    pub(crate) fn forward_dhc_batch_decode(
        &mut self,
        slots: &[usize],
        tokens: &[i32],
        positions: &[usize],
        out_vals: &mut [f32],
        out_ids: &mut [i32],
    ) -> Result<(), EngineError> {
        let b = slots.len();
        if b == 0 || b > self.max_slots || self.max_slots <= 1 {
            return Err(EngineError::Runtime(format!(
                "forward_dhc_batch_decode invalid b={b} (max_slots={})",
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
            ensure_tiered_kv_backing_slot(self, sid, pos, 1)?;
            self.ensure_mrope_pos_slot(sid, pos + 1)?;
            clamped.push(tok);
            dec_inputs.push(DecodeSlotInput {
                slot_id: sid,
                tok_id: tok,
                pos,
            });
            max_pos = max_pos.max(pos);
        }
        if let Some(sb) = self.step_bytes.as_ref() {
            self.step_tracker.record(StepEvent::GpuPass(sb, max_pos));
        }
        self.stage_dhc_embeddings_slot(0, &clamped, usize::MAX)?;
        if b == 1 {
            let flags = DhcExecFlags {
                allow_fuse_hc: true,
                use_fused_ab_conv: true,
                use_chunked_gdn: false,
                use_planar_qkv: false,
                use_split_gqa: true,
                target_tile: false,
                use_batch_moe: false,
                gdn_verify_mode: None,
                moe_quants: self.moe.exec.as_ref().map_or(
                    (
                        crate::causal_target::ExpertQuant::W4A16G128,
                        crate::causal_target::ExpertQuant::W4A16G128,
                    ),
                    crate::moe::MoeExecutor::quants,
                ),
            };
            self.run_dhc_program_live(
                ExecBatch::Single {
                    slot: slots[0],
                    m: 1,
                    pos_start: positions[0],
                },
                PleTarget::Slot(slots[0], &clamped[..1], positions[0]),
                false,
                MoePass::Decode,
                flags,
            )?;
        } else {
            let flags = DhcExecFlags {
                allow_fuse_hc: false,
                use_fused_ab_conv: false,
                use_chunked_gdn: false,
                use_planar_qkv: false,
                use_split_gqa: true,
                target_tile: false,
                use_batch_moe: true,
                gdn_verify_mode: None,
                moe_quants: self.moe.exec.as_ref().map_or(
                    (
                        crate::causal_target::ExpertQuant::W4A16G128,
                        crate::causal_target::ExpertQuant::W4A16G128,
                    ),
                    crate::moe::MoeExecutor::quants,
                ),
            };
            self.run_dhc_program_live(
                ExecBatch::Multi { slots, positions },
                PleTarget::Batch(&dec_inputs),
                false,
                MoePass::Decode,
                flags,
            )?;
        }
        for i in 0..b {
            let (sid, pos) = (slots[i], positions[i]);
            let prev = if pos >= 1 { self.slot_tok_hist[sid][1] } else { 0 };
            self.slot_tok_hist[sid] = [prev, clamped[i]];
        }
        let t_lm = Instant::now();
        self.run_dhc_final_collapse_rows(self.ws.d_xhc, b)?;
        let mut scratch = self
            .batch_scratch
            .take()
            .ok_or_else(|| EngineError::Runtime("batch_scratch not initialized".into()))?;
        let res = self.dhc_readout_batch_lm(
            &mut scratch,
            b,
            true,
            t_lm,
            BatchLmOut::TopK64(out_vals, out_ids),
        );
        self.batch_scratch = Some(scratch);
        res
    }
}
