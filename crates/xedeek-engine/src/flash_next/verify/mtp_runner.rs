//! Runtime execution for native Qwen4 MTP (`NEXTN`) speculative drafting (`k=1..=3`).

use std::path::Path;

use bytemuck::cast_slice;
use xedeek_core::ModelConfig;
use xedeek_l0::{
    Dflash2Kernels, Dflash2TopkCandidatesArgs, ImmediateList, MiscKernels, PagedKvBufs,
    TypedResidual,
};

use crate::causal_target::ExpertByteLens;
use crate::drafters::dflash2::loader::DFLASH2_TOPK;
use crate::flash_next::decode::moe::{
    dispatch_flash_router, dispatch_inject_moe_residual, dispatch_resident_flash_moe,
    dispatch_shared_expert, FlashRouterTarget,
};
use crate::flash_next::decode::{
    dispatch_dense_qsa_attn, dispatch_inject_hc_block, FlashDispatchCtx,
};
use crate::flash_next::kernels::dispatch_qsa_qkv_gate_idx;
use crate::flash_next::model_types::{DevSlice, LoadedModel};
use crate::flash_next::runtime_ops::dispatch_dynamic_hc_input;
use crate::moe::{
    eval_and_upload_cold_dev, ColdBatchRoutes, ColdEvalWork, ColdMoeSpec, ColdUploadBufs,
    BATCH_ROUTED_KEFF_OFF, BATCH_ROUTED_WTS_OFF, GPU_VERIFY_TOPK, MAX_ROUTED_EXPERTS_CAP,
    SIZEOF_BATCH_ROUTED_PACK,
};
use crate::EngineError;

use super::mtp_loader::{load_mtp_hf_dir, MtpDeviceWeights, MtpScratch, MTP_MAX_M};

/// Owning source of `[m, 4 * hidden]` FP16 target HC hidden states for MTP input fusion.
#[derive(Clone, Copy)]
pub(crate) enum MtpTargetHcSrc {
    ModelWs(DevSlice),
    Pending,
    SelfRow,
}

/// Maximum autoregressive speculative draft steps per round for native Qwen4 MTP (`M = k + 1 <= 4`).
pub(crate) const MTP_MAX_DRAFT_K: usize = 3;
/// Number of rounds to keep using Target's resident full-vocab LM head after observing an OOV token.
pub(crate) const MTP_OOV_FALLBACK_ROUNDS: u8 = 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MtpLmHeadMode {
    Pruned,
    TargetFullVocab,
}

#[derive(Debug, Clone, Default)]
pub(crate) struct MtpVocabFallback {
    oov_rounds_remaining: u8,
    full_vocab_steps: u64,
}

impl MtpVocabFallback {
    pub(crate) fn reset(&mut self) {
        self.oov_rounds_remaining = 0;
    }

    #[must_use]
    pub(crate) fn is_in_pruned_vocab(vmap: &[i32], tok: i32) -> bool {
        vmap.is_empty() || vmap.binary_search(&tok).is_ok()
    }

    pub(crate) fn observe_target_tokens(&mut self, vmap: &[i32], committed: &[i32]) {
        if !vmap.is_empty() && !committed.is_empty() {
            self.oov_rounds_remaining = if committed
                .iter()
                .any(|&t| !Self::is_in_pruned_vocab(vmap, t))
            {
                MTP_OOV_FALLBACK_ROUNDS
            } else {
                self.oov_rounds_remaining.saturating_sub(1)
            };
        }
    }

    #[must_use]
    pub(crate) fn select_lm_head(&self, vmap: &[i32], tok: i32, compat: bool) -> MtpLmHeadMode {
        let oov = !Self::is_in_pruned_vocab(vmap, tok) || self.oov_rounds_remaining > 0;
        if !vmap.is_empty() && compat && oov {
            MtpLmHeadMode::TargetFullVocab
        } else {
            MtpLmHeadMode::Pruned
        }
    }

    pub(crate) fn record_mode(&mut self, mode: MtpLmHeadMode) {
        self.full_vocab_steps = self
            .full_vocab_steps
            .saturating_add(u64::from(mode == MtpLmHeadMode::TargetFullVocab));
    }
}

/// LM-head readout mode for a single MTP draft step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MtpReadoutMode {
    /// Fast GPU argmax only (no top-1 probability needed; fixed-`k` greedy).
    GreedyArgmax,
    /// Greedy argmax plus top-1 softmax probability via 32-WG 2-stage GPU Top-16 (dynamic MTP K).
    GreedyWithProb,
    /// Full Top-64 logits + token IDs for stochastic Leviathan sampling.
    TopK64,
}

pub(crate) enum MtpDraftOutput {
    Greedy { tok: i32, prob: f32 },
    TopK64(Box<([f32; GPU_VERIFY_TOPK], [i32; GPU_VERIFY_TOPK])>),
}

/// Native Qwen4 MTP (`NEXTN`) drafter running 100% resident on Target's `L0Runtime`.
pub struct Qwen4MtpRunner {
    cfg: ModelConfig,
    w: MtpDeviceWeights,
    s: MtpScratch,
    max_ctx: usize,
    vram_bytes: u64,
    kv_len: usize,
    last_out_row: usize,
    has_pending_hc: bool,
    vocab_fallback: MtpVocabFallback,
}

impl Qwen4MtpRunner {
    /// Loads Qwen4 Native MTP weights directly from `mtp_dir` into `model`'s `L0Context`.
    pub fn load_for_model(
        model: &mut LoadedModel,
        mtp_dir: impl AsRef<Path>,
        max_ctx: usize,
    ) -> Result<Self, EngineError> {
        xedeek_hf::precision::require_w4_draft(model.weight_precision)?;
        let (ctx, target_cfg, target_dir) = (
            model.runtime.context().clone(),
            model.config,
            model.model_dir.clone(),
        );
        let (cfg, w, s, max_ctx, vram_bytes) = load_mtp_hf_dir(
            &ctx,
            model.runtime.compute()?,
            mtp_dir.as_ref(),
            &target_dir,
            &target_cfg,
            max_ctx,
        )?;
        Ok(Self {
            cfg,
            w,
            s,
            max_ctx,
            vram_bytes,
            kv_len: 0,
            last_out_row: 0,
            has_pending_hc: false,
            vocab_fallback: MtpVocabFallback::default(),
        })
    }

    /// Current number of tokens written into MTP's 1-layer QSA KV cache.
    #[must_use]
    pub const fn kv_len(&self) -> usize {
        self.kv_len
    }

    /// Rolls back MTP's local QSA KV cache length to `new_len`.
    pub fn truncate_kv(&mut self, new_len: usize) {
        self.kv_len = self.kv_len.min(new_len);
    }

    /// Returns `true` if `tok` is within Target vocabulary bounds.
    #[must_use]
    pub fn is_valid_draft_token(&self, tok: i32) -> bool {
        tok >= 0 && (tok as usize) < (self.cfg.vocab_size as usize)
    }

    /// Updates OOV fallback state after Target commits `committed_toks`.
    pub fn observe_target_tokens(&mut self, committed_toks: &[i32]) {
        self.vocab_fallback
            .observe_target_tokens(&self.w.vocab_map, committed_toks);
    }

    /// Remaining local KV token slots before MTP's 1-layer QSA cache reaches capacity.
    #[must_use]
    pub const fn remaining_ctx(&self) -> usize {
        self.max_ctx.saturating_sub(self.kv_len)
    }

    /// Total GPU VRAM bytes allocated by MTP (weights + 1L KV + scratch).
    #[must_use]
    pub const fn vram_bytes(&self) -> u64 {
        self.vram_bytes
    }

    /// Returns `true` if `s.d.last_target_hc` holds a pending target hidden state.
    #[must_use]
    pub const fn has_pending_hc(&self) -> bool {
        self.has_pending_hc
    }

    /// Resets MTP KV state for a fresh sequence starting at global position `kv_base_pos`.
    pub fn reset_context(&mut self, kv_base_pos: usize) {
        self.reset_kv_for_bypass(kv_base_pos);
        self.vocab_fallback.reset();
    }

    /// Resets MTP's local QSA KV cache after a `k = 0` bypass step while preserving OOV fallback state.
    pub(crate) fn reset_kv_for_bypass(&mut self, _kv_base_pos: usize) {
        (self.kv_len, self.last_out_row, self.has_pending_hc) = (0, 0, false);
    }

    /// Saves a single `[1, 8192]` FP16 `target_hc_hidden` slice from `model.ws.x_hc` at `row_idx`.
    pub fn save_last_target_hc(
        &mut self,
        model: &mut LoadedModel,
        row_idx: usize,
    ) -> Result<(), EngineError> {
        let row_b = 4 * (self.cfg.hidden_size as usize) * 2;
        let list = model.runtime.compute()?;
        model
            .ws
            .x_hc
            .offset_bytes(row_idx * row_b)
            .copy_d2d_to_slice(
                &model.workspace_arena,
                &mut self.s.arena,
                self.s.d.last_target_hc,
                list,
                row_b,
                None,
                &[],
            )?;
        self.has_pending_hc = true;
        Ok(())
    }

    /// Feeds `toks` paired with `hc` (from `model.workspace_arena`) into MTP's 1-layer QSA KV cache (no LM head).
    pub fn prefill_context(
        &mut self,
        model: &mut LoadedModel,
        toks: &[i32],
        hc: DevSlice,
    ) -> Result<(), EngineError> {
        let row_b = 4 * (self.cfg.hidden_size as usize) * 2;
        for (i, chunk) in toks.chunks(MTP_MAX_M).enumerate() {
            let sl = hc.offset_bytes(i * MTP_MAX_M * row_b);
            let _ = self.forward_chunk(model, chunk, MtpTargetHcSrc::ModelWs(sl), None)?;
        }
        Ok(())
    }

    /// Feeds the previously saved `last_target_hc` paired with `next_tok` into MTP KV (no LM head).
    pub fn feed_pending_hc(
        &mut self,
        model: &mut LoadedModel,
        next_tok: i32,
    ) -> Result<(), EngineError> {
        if std::mem::take(&mut self.has_pending_hc) {
            let _ = self.forward_chunk(model, &[next_tok], MtpTargetHcSrc::Pending, None)?;
        }
        Ok(())
    }

    /// Runs one MTP draft chunk from `ModelWs`, `Pending`, or `SelfRow` and returns LM-head output.
    pub(crate) fn draft(
        &mut self,
        model: &mut LoadedModel,
        toks: &[i32],
        src: MtpTargetHcSrc,
        readout: MtpReadoutMode,
    ) -> Result<MtpDraftOutput, EngineError> {
        if toks.is_empty() || toks.len() > MTP_MAX_M {
            return Err(EngineError::Runtime(format!(
                "MTP draft invalid len {}",
                toks.len()
            )));
        }
        match src {
            MtpTargetHcSrc::Pending => {
                if !std::mem::take(&mut self.has_pending_hc) {
                    return Err(EngineError::Runtime("MTP draft without pending hc".into()));
                }
            }
            MtpTargetHcSrc::ModelWs(_) => self.has_pending_hc = false,
            // Safe to alias `x_hc`: `embed_and_fuse_chunk_input` writes `hc_norm8k` before `x_hc`.
            MtpTargetHcSrc::SelfRow => {}
        }
        self.forward_chunk(model, toks, src, Some(readout))?
            .ok_or_else(|| EngineError::Runtime("MTP draft produced no output".into()))
    }

    fn embed_and_fuse_chunk_input(
        &mut self,
        model: &mut LoadedModel,
        toks: &[i32],
        src: MtpTargetHcSrc,
    ) -> Result<(), EngineError> {
        let (m, mi, eps) = (toks.len(), toks.len() as i32, self.cfg.rms_norm_eps);
        let (h, hi) = (self.cfg.hidden_size as usize, self.cfg.hidden_size as i32);
        let (vmax, emb_b) = (self.cfg.vocab_size.saturating_sub(1) as i32, h * 2);
        let (raw, stage) = (
            model.embed_tokens_f16.as_slice(),
            self.s.h_embed_stage.as_bytes_mut(),
        );
        for (ti, &tok) in toks.iter().enumerate() {
            let off = (tok.clamp(0, vmax) as usize) * emb_b;
            stage[ti * emb_b..(ti + 1) * emb_b].copy_from_slice(&raw[off..off + emb_b]);
        }
        let (cat, list, w, d) = (&model.catalog, model.runtime.compute()?, &self.w, self.s.d);
        let (wa, sa, misc) = (&w.weight_arena, &mut self.s.arena, MiscKernels::new(cat));
        d.embed
            .copy_h2d(sa, list, &self.s.h_embed_stage, 0, m * emb_b, None, &[])?;
        {
            let mut sc = sa.disjoint_scope();
            let x = d.embed.borrow_ref::<u16>(&mut sc, m * h)?;
            let y = d.embed_norm.borrow_mut::<u16>(&mut sc, m * h)?;
            misc.rmsnorm(
                list,
                x,
                w.pre_fc_norm[0].as_typed_ref::<f32>(wa, h)?,
                y,
                mi,
                hi,
                eps,
                None,
                &[],
            )?;
        }
        // Safe to reuse `d.embed` for `fc_embed` output once RMSNorm has written `d.embed_norm`.
        w.fc[0].linear_f16(cat, list, wa, sa, (d.embed_norm, d.embed), mi)?;
        let hc_n = m * 4 * h;
        {
            let mut sc = sa.disjoint_scope();
            let x = match src {
                MtpTargetHcSrc::ModelWs(sl) => {
                    sl.as_typed_ref::<u16>(&model.workspace_arena, hc_n)?
                }
                MtpTargetHcSrc::Pending => d.last_target_hc.borrow_ref::<u16>(&mut sc, hc_n)?,
                MtpTargetHcSrc::SelfRow => d
                    .x_hc
                    .offset_bytes(self.last_out_row * 4 * emb_b)
                    .borrow_ref::<u16>(&mut sc, hc_n)?,
            };
            let y = d.hc_norm8k.borrow_mut::<u16>(&mut sc, hc_n)?;
            misc.rmsnorm(
                list,
                x,
                w.pre_fc_norm[1].as_typed_ref::<f32>(wa, 4 * h)?,
                y,
                mi,
                4 * hi,
                eps,
                None,
                &[],
            )?;
        }
        w.fc[1].linear_f16(cat, list, wa, sa, (d.hc_norm8k, d.x_hc), mi * 4)?;
        misc.hc_block_inject(
            list,
            d.x_hc.addr(),
            d.embed.addr(),
            w.d_ones_post.addr(),
            d.x_hc.addr(),
            hi,
            mi,
            None,
        )?;
        Ok(())
    }

    fn with_mtp_ctx<R>(
        &self,
        model: &mut LoadedModel,
        f: impl FnOnce(&mut FlashDispatchCtx<'_>, &mut ImmediateList) -> Result<R, EngineError>,
    ) -> Result<R, EngineError> {
        let mut ws = model.ws;
        ws.base.x_hc = self.s.d.x_hc;
        let mut ctx = FlashDispatchCtx {
            catalog: &model.catalog,
            cfg: &self.cfg,
            weight_arena: &self.w.weight_arena,
            ws_arena: &mut model.workspace_arena,
            ws,
            nvfp4_seq: None,
            rope_addrs: (ws.rope_cos.addr(), ws.rope_sin.addr()),
            gu_quant: self.w.moe_quants[0],
            dn_quant: self.w.moe_quants[1],
            d_slot_table: self.w.d_slot_table.addr(),
            max_ctx: self.max_ctx,
            sparse_budget: self.max_ctx,
            moe_top_p: 0.0,
            moe_min_k: 0,
        };
        f(&mut ctx, model.runtime.compute()?)
    }

    fn forward_chunk(
        &mut self,
        model: &mut LoadedModel,
        toks: &[i32],
        target_hc: MtpTargetHcSrc,
        readout: Option<MtpReadoutMode>,
    ) -> Result<Option<MtpDraftOutput>, EngineError> {
        let (m, pos_local) = (toks.len(), self.kv_len);
        if pos_local + m > self.max_ctx {
            return Err(EngineError::InvalidKvPlan(
                "MTP KV cache capacity exhausted",
            ));
        }
        self.embed_and_fuse_chunk_input(model, toks, target_hc)?;
        let (mi, d) = (m as i32, self.s.d);
        let kv = PagedKvBufs {
            k_pages: d.k_pages.addr(),
            k_scales: d.k_scales.addr(),
            v_pages: d.v_pages.addr(),
            v_scales: d.v_scales.addr(),
            page_table: d.page_table.addr(),
        };
        let qsa = self
            .w
            .layer
            .qsa()
            .ok_or_else(|| EngineError::Runtime("MTP layer missing QSA mixer".into()))?;
        self.with_mtp_ctx(model, |ctx, list| {
            let ws = ctx.ws;
            let base = (ctx.catalog, ctx.cfg, ctx.weight_arena, &ws);
            dispatch_dynamic_hc_input(
                base,
                list,
                ctx.ws_arena,
                &self.w.layer.attn_hc.dhc,
                (ws.x_hc, ws.norm, Some(ws.hc_post.addr())),
                mi,
            )?;
            let (has_g, _) = dispatch_qsa_qkv_gate_idx(
                ctx.catalog,
                list,
                ctx.cfg,
                ctx.weight_arena,
                ctx.ws_arena,
                &ws,
                qsa,
                None,
                mi,
                false,
            )?;
            let addrs = (
                ws.qkv.addr(),
                ws.q_rot.addr(),
                has_g.then_some(ws.attn_gate.addr()),
                ws.attn_out.addr(),
                0,
            );
            dispatch_dense_qsa_attn(
                ctx,
                list,
                qsa,
                addrs,
                DevSlice::null(),
                kv,
                (mi, pos_local as i32),
                false,
                true,
            )?;
            qsa.o_proj.linear_f16(
                ctx.catalog,
                list,
                ctx.weight_arena,
                ctx.ws_arena,
                (ws.attn_out, ws.attn_proj),
                mi,
            )?;
            dispatch_inject_hc_block(ctx, list, true, ws.attn_proj, DevSlice::null(), m)?;
            dispatch_dynamic_hc_input(
                (ctx.catalog, ctx.cfg, ctx.weight_arena, &ws),
                list,
                ctx.ws_arena,
                &self.w.layer.mlp_hc.dhc,
                (ws.x_hc, ws.norm, Some(ws.hc_post.addr())),
                mi,
            )
        })?;
        self.kv_len += m;
        self.run_mtp_moe(model, m)?;
        self.last_out_row = m - 1;
        let Some(readout) = readout else {
            // Ensure async H2D from `h_embed_stage` / `h_y_cpu` completes before the next prefill subchunk rewrites them.
            model.runtime.compute()?.synchronize()?;
            return Ok(None);
        };
        let last_off = (m - 1) * 8 * self.cfg.hidden_size as usize;
        self.with_mtp_ctx(model, |ctx, list| {
            dispatch_dynamic_hc_input(
                (ctx.catalog, ctx.cfg, ctx.weight_arena, &ctx.ws),
                list,
                ctx.ws_arena,
                &self.w.final_dhc,
                (ctx.ws.x_hc.offset_bytes(last_off), ctx.ws.norm, None),
                1,
            )
        })?;
        self.run_mtp_lm_head(model, toks[m - 1], readout).map(Some)
    }

    fn run_mtp_lm_head(
        &mut self,
        model: &mut LoadedModel,
        tok: i32,
        readout: MtpReadoutMode,
    ) -> Result<MtpDraftOutput, EngineError> {
        let compat = model.lm_head.in_features == self.cfg.hidden_size as i32
            && model.lm_head.out_features > 0;
        let mode = self
            .vocab_fallback
            .select_lm_head(&self.w.vocab_map, tok, compat);
        self.vocab_fallback.record_mode(mode);
        let full = mode == MtpLmHeadMode::TargetFullVocab;
        let (cat, ws, list, d) = (&model.catalog, model.ws, model.runtime.compute()?, self.s.d);
        let (logits, vocab) = if full {
            let lm = model.lm_head;
            lm.linear_f16(
                cat,
                list,
                &model.weight_arena,
                &mut model.workspace_arena,
                (ws.norm, ws.logits_f16),
                1,
            )?;
            (ws.logits_f16.addr(), lm.out_features)
        } else {
            let lm = self.w.lm_head;
            let x = ws
                .norm
                .as_typed_ref::<u16>(&model.workspace_arena, lm.in_features as usize)?;
            let out = d
                .logits_f16
                .as_typed_mut::<u16>(&mut self.s.arena, lm.out_features as usize)?;
            lm.borrow(&self.w.weight_arena)?
                .dispatch(cat, list, x, out, TypedResidual::None, 1)?;
            (d.logits_f16.addr(), lm.out_features)
        };
        self.readout_mtp_logits(model, logits, vocab, full, readout)
    }

    fn readout_mtp_logits(
        &mut self,
        model: &mut LoadedModel,
        logits: u64,
        vocab: i32,
        full: bool,
        readout: MtpReadoutMode,
    ) -> Result<MtpDraftOutput, EngineError> {
        let (cat, ws, list, d) = (&model.catalog, model.ws, model.runtime.compute()?, self.s.d);
        match readout {
            MtpReadoutMode::GreedyWithProb => {
                // 32-WG 2-stage Top-16 kernel (with on-GPU vocab mapping) avoids 1-WG Top-64 tail latency on `m = 1`.
                let vm = (!full).then(|| self.w.d_vocab_map.opt_addr()).flatten();
                Dflash2Kernels::new(cat).dflash2_topk_candidates(
                    list,
                    &Dflash2TopkCandidatesArgs {
                        is_f16: true,
                        logits,
                        out_vals: d.topk_vals.addr(),
                        out_ids: d.topk_ids.addr(),
                        draft_vocab_map: vm,
                        scratch_vals: d.topk16_scratch_vals.addr(),
                        scratch_ids: d.topk16_scratch_ids.addr(),
                        block_size: 1,
                        vocab,
                    },
                )?;
                let (vals, ids) = sync_topk_host(&mut self.s, list, DFLASH2_TOPK * 4, 4)?;
                Ok(MtpDraftOutput::Greedy {
                    tok: ids[0],
                    prob: crate::policy::topk_softmax_prob(vals, 0),
                })
            }
            MtpReadoutMode::TopK64 => {
                let nb = GPU_VERIFY_TOPK * 4;
                MiscKernels::new(cat).gpu_topk64_logits_f16(
                    list,
                    logits,
                    d.topk_vals.addr(),
                    d.topk_ids.addr(),
                    1,
                    vocab,
                    None,
                    &[],
                )?;
                let (vals_s, raw_ids) = sync_topk_host(&mut self.s, list, nb, nb)?;
                let mut vals = [0.0f32; GPU_VERIFY_TOPK];
                vals.copy_from_slice(vals_s);
                let vmap = &self.w.vocab_map;
                let map_p = !full && !vmap.is_empty();
                let ids = std::array::from_fn(|i| {
                    let r = raw_ids[i];
                    if map_p && r >= 0 {
                        vmap.get(r as usize).copied().unwrap_or(r)
                    } else {
                        r
                    }
                });
                Ok(MtpDraftOutput::TopK64(Box::new((vals, ids))))
            }
            MtpReadoutMode::GreedyArgmax => {
                let v_u = vocab as usize;
                {
                    let mut sc = self.s.arena.disjoint_scope();
                    let logits_buf = if full {
                        ws.logits_f16
                            .as_typed_ref::<u16>(&model.workspace_arena, v_u)?
                    } else {
                        d.logits_f16.borrow_ref::<u16>(&mut sc, v_u)?
                    };
                    let vm = (!full && self.w.d_vocab_map.addr() != 0)
                        .then(|| {
                            self.w
                                .d_vocab_map
                                .as_typed_ref::<i32>(&self.w.weight_arena, v_u)
                        })
                        .transpose()?;
                    let out_tok = d.topk_ids.borrow_mut::<i32>(&mut sc, 1)?;
                    crate::lm_head::dispatch_f16_argmax(
                        cat,
                        list,
                        logits_buf,
                        out_tok,
                        vm,
                        ws.argmax_vals.addr(),
                        ws.argmax_idxs.addr(),
                        1,
                        vocab,
                        !full,
                    )?;
                }
                let (_, ids) = sync_topk_host(&mut self.s, list, 0, 4)?;
                Ok(MtpDraftOutput::Greedy {
                    tok: ids[0],
                    prob: 1.0,
                })
            }
        }
    }

    fn run_mtp_moe(&mut self, model: &mut LoadedModel, m: usize) -> Result<(), EngineError> {
        let (pa, dm) = (
            self.s.d.batch_routed_pack.addr(),
            self.s.d.batch_meta.addr(),
        );
        if self.w.host_experts.is_none() {
            // MTP writes directly into `ws.moe_out` (`residual_add: None`, `fuse_hc: false`) before HC inject.
            self.with_mtp_ctx(model, |ctx, list| {
                dispatch_resident_flash_moe(
                    ctx,
                    list,
                    &self.w.layer,
                    (0, m),
                    Some((pa, dm)),
                    (0, 0),
                    (false, false),
                )
            })?;
            return Ok(());
        }
        self.run_mtp_host_cpu_moe(model, m, pa, dm)
    }

    fn run_mtp_host_cpu_moe(
        &mut self,
        model: &mut LoadedModel,
        m: usize,
        pa: u64,
        dm: u64,
    ) -> Result<(), EngineError> {
        let act_b = m * (self.cfg.hidden_size as usize) * 2;
        model.staging.ev_route.reset()?;
        self.with_mtp_ctx(model, |ctx, list| {
            dispatch_flash_router(
                ctx,
                list,
                &self.w.layer,
                0,
                m,
                FlashRouterTarget::Batch(pa, dm, false, false),
            )
        })?;
        {
            let list = model.runtime.compute()?;
            model.ws.norm.copy_d2h(
                &model.workspace_arena,
                list,
                &mut model.staging.h_x_norm,
                0,
                act_b,
                None,
                &[],
            )?;
            self.s.d.batch_routed_pack.copy_d2h(
                &self.s.arena,
                list,
                &mut self.s.h_batch_routed_pack,
                0,
                SIZEOF_BATCH_ROUTED_PACK,
                Some(&model.staging.ev_route),
                &[],
            )?;
        }
        // Overlap GPU shared_expert with host route wait + CPU routed expert evaluation.
        self.with_mtp_ctx(model, |ctx, list| {
            dispatch_shared_expert(ctx, list, &self.w.layer, m as i32, false, false)
        })?;
        model
            .staging
            .ev_route
            .wait_bounded_spin_us(xedeek_l0::event::ROUTE_SPIN_BUDGET_US)?;
        eval_mtp_cold_moe(
            model,
            &self.cfg,
            &self.w,
            self.s.h_batch_routed_pack.as_bytes(),
            m,
        )?;
        self.with_mtp_ctx(model, |ctx, list| {
            dispatch_inject_moe_residual(ctx, list, &self.w.layer, m, true, false)
        })
    }
}

fn sync_topk_host<'a>(
    s: &'a mut MtpScratch,
    list: &mut ImmediateList,
    vals_nb: usize,
    ids_nb: usize,
) -> Result<(&'a [f32], &'a [i32]), EngineError> {
    for (src, dst, nb) in [
        (s.d.topk_vals, &mut s.h_topk_vals, vals_nb),
        (s.d.topk_ids, &mut s.h_topk_ids, ids_nb),
    ] {
        src.copy_d2h(&s.arena, list, dst, 0, nb, None, &[])?;
    }
    list.synchronize()?;
    Ok((
        cast_slice(&s.h_topk_vals.as_bytes()[..vals_nb]),
        cast_slice(&s.h_topk_ids.as_bytes()[..ids_nb]),
    ))
}

fn eval_mtp_cold_moe(
    model: &mut LoadedModel,
    cfg: &ModelConfig,
    w: &MtpDeviceWeights,
    rp: &[u8],
    m: usize,
) -> Result<(), EngineError> {
    let (h, inter, tk, num_e) = (
        cfg.hidden_size as usize,
        cfg.moe_intermediate_size as usize,
        cfg.num_experts_per_tok as usize,
        cfg.num_experts as i32,
    );
    let (ids, wts, keff): (&[i32], &[f32], &[i32]) = (
        cast_slice(&rp[..BATCH_ROUTED_WTS_OFF]),
        cast_slice(&rp[BATCH_ROUTED_WTS_OFF..BATCH_ROUTED_KEFF_OFF]),
        cast_slice(&rp[BATCH_ROUTED_KEFF_OFF..SIZEOF_BATCH_ROUTED_PACK]),
    );
    let (cap, mut eids, mut m1_w, mut n, mut cold) = (
        tk.min(MAX_ROUTED_EXPERTS_CAP),
        [0; MAX_ROUTED_EXPERTS_CAP],
        [0.0; MAX_ROUTED_EXPERTS_CAP],
        0,
        ColdBatchRoutes::new(),
    );
    for (tok, &kr) in keff.iter().enumerate().take(m) {
        let (ke, base) = ((kr.max(0) as usize).min(cap), tok * tk);
        for (&e, &wt) in ids[base..base + ke]
            .iter()
            .zip(&wts[base..base + ke])
            .filter(|(&e, _)| (0..num_e).contains(&e))
        {
            if m == 1 {
                (eids[n], m1_w[n], n) = (e as usize, wt, n + 1);
            } else {
                cold.push(tok, e as usize, wt);
            }
        }
    }
    let work = if m == 1 {
        (n > 0).then_some(ColdEvalWork::M1 {
            eids: &eids[..n],
            wts: &m1_w[..n],
        })
    } else {
        (cold.stats().2 > 0).then_some(ColdEvalWork::Batch { m, cold: &cold })
    };
    if let Some(work) = work {
        let Some(ref host) = w.host_experts else {
            return Err(EngineError::Runtime(
                "cpu_offload on GPU MTP experts".into(),
            ));
        };
        let [gq, dq] = w.moe_quants;
        let spec = ColdMoeSpec {
            gu_quant: gq,
            dn_quant: dq,
            hidden: h,
            inter,
            ..Default::default()
        };
        let src = host.source(ExpertByteLens::compute(gq, dq, h, inter));
        let mut bufs = ColdUploadBufs {
            h_x_norm: &model.staging.h_x_norm,
            h_y_cpu: &mut model.staging.h_y_cpu,
            ws_arena: &mut model.workspace_arena,
            list: model.runtime.compute()?,
            d_dst: model.ws.moe_out,
        };
        eval_and_upload_cold_dev(&model.cpu_engine, &src, spec, work, None, &mut bufs)?;
    } else {
        let act_b = m * h * 2;
        model.staging.h_y_cpu.as_bytes_mut()[..act_b].fill(0);
        let list = model.runtime.compute()?;
        model.ws.moe_out.copy_h2d(
            &mut model.workspace_arena,
            list,
            &model.staging.h_y_cpu,
            0,
            act_b,
            None,
            &[],
        )?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::MtpLmHeadMode::{Pruned, TargetFullVocab};
    use super::*;

    #[test]
    fn oov_vocab_fallback_uses_pruned_in_vocab_and_switches_to_target_on_oov() {
        let vm = vec![10, 20, 30, 40];
        let mut fb = MtpVocabFallback::default();

        assert_eq!(fb.select_lm_head(&vm, 20, true), Pruned);
        assert_eq!(fb.select_lm_head(&vm, 999, true), TargetFullVocab);
        fb.record_mode(TargetFullVocab);
        assert_eq!(fb.full_vocab_steps, 1);

        fb.observe_target_tokens(&vm, &[20, 12345]);
        assert_eq!(fb.select_lm_head(&vm, 20, true), TargetFullVocab);
        fb.observe_target_tokens(&vm, &[10]);
        fb.observe_target_tokens(&vm, &[20]);
        fb.observe_target_tokens(&vm, &[30]);
        assert_eq!(fb.select_lm_head(&vm, 30, true), TargetFullVocab);
        fb.observe_target_tokens(&vm, &[40]);
        assert_eq!(fb.select_lm_head(&vm, 40, true), Pruned);
        assert_eq!(fb.select_lm_head(&[], 999, true), Pruned);
        assert_eq!(fb.select_lm_head(&vm, 999, false), Pruned);
    }
}
