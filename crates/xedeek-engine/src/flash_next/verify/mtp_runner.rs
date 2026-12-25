//! Runtime execution for native Qwen4 MTP (`NEXTN`) speculative drafting (`k=1..=3`).

use std::path::Path;

use bytemuck::cast_slice;
use xedeek_core::ModelConfig;
use xedeek_l0::{
    AttnGateType, AttnKernels, Dflash2Kernels, Dflash2TopkCandidatesArgs, GqaDecode256Args,
    ImmediateList, MiscKernels, PagedKvBufs, QknormPropeKvwriteParams, TypedResidual, W4a16Kernels,
};

use crate::causal_target::ExpertByteLens;
use crate::dflash2::loader::DFLASH2_TOPK;
use crate::flash_next::kernels::dispatch_qsa_qkv_gate_idx_arena;
use crate::flash_next::model_types::{DevSlice, LoadedModel};
use crate::flash_next::runtime_ops::run_dynamic_hc_input;
use crate::moe::{
    build_batch_hot_meta_dev, dispatch_grouped_moe_pair, dispatch_m1_moe_pair,
    dispatch_router_512_topk, eval_and_upload_cold_dev, ColdBatchRoutes, ColdEvalWork, ColdMoeSpec,
    ColdUploadBufs, GroupedMoeDispatch, GroupedMoeIo, HotExpertSlices, M1MoeDispatch,
    MoeActivation, Router512Dispatch, Router512Mode, BATCH_ROUTED_KEFF_OFF, BATCH_ROUTED_WTS_OFF,
    GPU_VERIFY_TOPK, MAX_ROUTED_EXPERTS_CAP, SIZEOF_BATCH_ROUTED_PACK,
};
use crate::EngineError;

use super::mtp_loader::{
    load_mtp_hf_dir, MtpDeviceWeights, MtpRoutedExperts, MtpScratch, MTP_MAX_M,
};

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
            .copy_d2d_to_arena(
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
        if self.has_pending_hc {
            let _ = self.forward_chunk(model, &[next_tok], MtpTargetHcSrc::Pending, None)?;
            self.has_pending_hc = false;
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
                if !self.has_pending_hc {
                    return Err(EngineError::Runtime("MTP draft without pending hc".into()));
                }
                self.has_pending_hc = false;
            }
            MtpTargetHcSrc::ModelWs(_) => self.has_pending_hc = false,
            // Safe to alias `x_hc`: `embed_and_fuse_chunk_input` writes `hc_norm8k` before `x_hc`.
            MtpTargetHcSrc::SelfRow => {}
        }
        self.forward_chunk(model, toks, src, Some(readout))?
            .ok_or_else(|| EngineError::Runtime("MTP draft produced no output".into()))
    }

    fn dhc_input(
        &self,
        m: &mut LoadedModel,
        idx: usize,
        (x, out, post): (u64, u64, Option<u64>),
        n: i32,
    ) -> Result<(), EngineError> {
        let s = |addr| DevSlice {
            addr,
            ..DevSlice::null()
        };
        run_dynamic_hc_input(
            m,
            &self.w.dhc[idx],
            Some(&self.w.weight_arena),
            s(x),
            s(out),
            post,
            n,
        )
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
            d.x_hc.addr,
            d.embed.addr,
            w.d_ones_post.addr,
            d.x_hc.addr,
            hi,
            mi,
            None,
        )?;
        Ok(())
    }

    fn run_mtp_attention_block(
        &mut self,
        model: &mut LoadedModel,
        m: usize,
        pos_local: usize,
    ) -> Result<(), EngineError> {
        let (mi, pl, hi) = (m as i32, pos_local as i32, self.cfg.hidden_size as i32);
        let (nh, nkv, gt) = (
            self.cfg.num_attention_heads as i32,
            self.cfg.num_key_value_heads as i32,
            self.cfg.attn_gate_type,
        );
        let (x_hc, norm_sl) = (self.s.d.x_hc.addr, model.ws.norm);
        self.dhc_input(
            model,
            0,
            (x_hc, norm_sl.addr, Some(model.ws.hc_post.addr)),
            mi,
        )?;
        let has_gate = self.w.qsa.gate_w.addr != 0 && gt != AttnGateType::None;
        let (cat, ws, list, w) = (&model.catalog, model.ws, model.runtime.compute()?, &self.w);
        let (wa, wsa, qsa) = (&w.weight_arena, &mut model.workspace_arena, &w.qsa);
        dispatch_qsa_qkv_gate_idx_arena(
            cat,
            wa,
            wsa,
            list,
            qsa,
            norm_sl,
            ws.qkv,
            None,
            has_gate.then_some(ws.attn_gate),
            None,
            mi,
            self.cfg.q_dim() as i32,
            self.cfg.kv_dim() as i32,
            0,
            hi,
        )?;
        let (attn, d) = (AttnKernels::new(cat), self.s.d);
        let kv = PagedKvBufs {
            k_pages: d.k_pages.addr,
            k_scales: d.k_scales.addr,
            v_pages: d.v_pages.addr,
            v_scales: d.v_scales.addr,
            page_table: d.page_table.addr,
        };
        attn.qknorm_prope_kvwrite(
            list,
            &QknormPropeKvwriteParams {
                qkv: ws.qkv.addr,
                q_norm: qsa.q_norm.opt_addr().unwrap_or(0),
                k_norm: qsa.k_norm.opt_addr().unwrap_or(0),
                rope_cos: ws.rope_cos.addr,
                rope_sin: ws.rope_sin.addr,
                q_out: ws.q_rot.addr,
                k_pages: kv.k_pages,
                k_scales: kv.k_scales,
                v_pages: kv.v_pages,
                v_scales: kv.v_scales,
                page_table: kv.page_table,
                pos_start_imm: pl,
                n_heads: nh,
                n_kv_heads: nkv,
                eps: self.cfg.rms_norm_eps,
                ..Default::default()
            },
            mi,
            None,
            &[],
        )?;
        attn.gqa_decode_256_split(
            list,
            &GqaDecode256Args {
                q_rot: ws.q_rot.addr,
                attn_gate: has_gate.then_some(ws.attn_gate.addr),
                kv,
                attn_out: ws.attn_out.addr,
                m: mi,
                pos_start_imm: pl,
                pos_start_dev: None,
                n_heads: nh,
                n_kv_heads: nkv,
                gate_type: gt,
            },
            ws.gqa_split_scratch.addr,
            None,
            None,
            &[],
        )?;
        qsa.o_proj
            .linear_f16(cat, list, wa, wsa, (ws.attn_out, ws.attn_proj), mi)?;
        MiscKernels::new(cat).hc_block_inject(
            list,
            x_hc,
            ws.attn_proj.addr,
            ws.hc_post.addr,
            x_hc,
            hi,
            mi,
            None,
        )?;
        Ok(())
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
        let (mi, emb_b, x_hc, norm) = (
            m as i32,
            (self.cfg.hidden_size as usize) * 2,
            self.s.d.x_hc.addr,
            model.ws.norm.addr,
        );
        self.embed_and_fuse_chunk_input(model, toks, target_hc)?;
        self.run_mtp_attention_block(model, m, pos_local)?;
        self.kv_len += m;
        self.dhc_input(model, 1, (x_hc, norm, Some(model.ws.hc_post.addr)), mi)?;
        self.run_mtp_moe(model, m)?;
        self.last_out_row = m - 1;
        let Some(readout) = readout else {
            // Ensure async H2D from `h_embed_stage` / `h_y_cpu` completes before the next prefill subchunk rewrites them.
            model.runtime.compute()?.synchronize()?;
            return Ok(None);
        };
        self.dhc_input(
            model,
            2,
            (x_hc + ((m - 1) * 4 * emb_b) as u64, norm, None),
            1,
        )?;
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
            (ws.logits_f16.addr, lm.out_features)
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
            (d.logits_f16.addr, lm.out_features)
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
                        out_vals: d.topk_vals.addr,
                        out_ids: d.topk_ids.addr,
                        draft_vocab_map: vm,
                        scratch_vals: d.topk16_scratch_vals.addr,
                        scratch_ids: d.topk16_scratch_ids.addr,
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
                    d.topk_vals.addr,
                    d.topk_ids.addr,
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
                    let vm = (!full && self.w.d_vocab_map.addr != 0)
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
                        ws.argmax_vals.addr,
                        ws.argmax_idxs.addr,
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

    fn launch_mtp_router(
        &self,
        model: &mut LoadedModel,
        m: usize,
        mlp_post: u64,
        has_sh: bool,
        mode: Router512Mode,
    ) -> Result<(u64, u64, u64), EngineError> {
        let base = self.s.d.batch_routed_pack.addr;
        let (wts, keff) = (
            base + BATCH_ROUTED_WTS_OFF as u64,
            base + BATCH_ROUTED_KEFF_OFF as u64,
        );
        let (ws, w) = (&model.ws, &self.w);
        dispatch_router_512_topk(
            &model.catalog,
            model.runtime.compute()?,
            &Router512Dispatch {
                x: ws.norm.addr,
                router_w: w.router_w.addr,
                router_bias: w.router_bias.opt_addr(),
                router_logits: ws.router_logits.addr,
                out_ids: base,
                out_wts: wts,
                out_keff: Some(keff),
                m,
                shared_gate_w: w.shared_gate_w.opt_addr(),
                hc_post: Some((mlp_post, true)),
                shared_hc_post: has_sh.then_some(ws.shared_hc_post.addr),
                mode,
                ..Router512Dispatch::from_config(&self.cfg)
            },
        )?;
        Ok((base, wts, keff))
    }

    fn launch_mtp_shared_expert(&self, model: &mut LoadedModel, m: i32) -> Result<(), EngineError> {
        let [gu, dn] = self.w.shared;
        if gu.w.addr == 0 {
            return Ok(());
        }
        let (cat, ws, list) = (&model.catalog, model.ws, model.runtime.compute()?);
        let (si, h) = (
            self.cfg.shared_inter.max(128) as i32,
            self.cfg.hidden_size as i32,
        );
        W4a16Kernels::new(cat).fused_w4a16_gate_up_silu(
            list,
            ws.norm.addr,
            gu.w.addr,
            gu.s.addr,
            ws.shared_mid.addr,
            m,
            si,
            h,
        )?;
        dn.linear_f16(
            cat,
            list,
            &self.w.weight_arena,
            &mut model.workspace_arena,
            (ws.shared_mid, ws.shared_out),
            m,
        )?;
        Ok(())
    }

    fn run_mtp_moe_cpu_offload(
        &mut self,
        model: &mut LoadedModel,
        m: usize,
        has_sh: bool,
        mlp_post: u64,
    ) -> Result<(), EngineError> {
        let act_b = m * (self.cfg.hidden_size as usize) * 2;
        model.staging.ev_route.reset()?;
        self.launch_mtp_router(model, m, mlp_post, has_sh, Router512Mode::Chunked)?;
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
        self.launch_mtp_shared_expert(model, m as i32)?;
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
        )
    }

    fn run_mtp_moe_gpu_resident(
        &self,
        model: &mut LoadedModel,
        m: usize,
        has_sh: bool,
        mlp_post: u64,
        (hot, st): (HotExpertSlices, DevSlice),
    ) -> Result<(), EngineError> {
        let (h, inter, tk) = (
            self.cfg.hidden_size as i32,
            self.cfg.moe_intermediate_size as i32,
            self.cfg.num_experts_per_tok as i32,
        );
        let [gq, dq] = self.w.moe_quants;
        let (quants, weights) = ((gq, dq), hot.addrs());
        let activation = MoeActivation::SwiGlu {
            gate_cap: self.cfg.swiglu_gate_cap,
            up_cap: self.cfg.swiglu_up_cap,
        };
        let (hs, hw) = (
            model.ws.hot_pack.addr,
            model
                .ws
                .hot_pack
                .offset_bytes(MAX_ROUTED_EXPERTS_CAP * 4)
                .addr,
        );
        let mode = if m == 1 {
            Router512Mode::M1HotPack {
                d_slot_row: st.addr,
                hot_slots: hs,
                hot_wts: hw,
            }
        } else {
            Router512Mode::Chunked
        };
        let (pack, wts, keff) = self.launch_mtp_router(model, m, mlp_post, has_sh, mode)?;
        self.launch_mtp_shared_expert(model, m as i32)?;
        let (cat, ws, list) = (&model.catalog, &model.ws, model.runtime.compute()?);
        // MTP writes directly into `ws.moe_out` (`residual_add: None`) before HC dual-block inject.
        if m == 1 {
            return Ok(dispatch_m1_moe_pair(
                cat,
                list,
                &M1MoeDispatch {
                    quants,
                    activation,
                    weights,
                    x: ws.norm.addr,
                    mid: ws.moe_mid.addr,
                    y: ws.moe_out.addr,
                    active_ids: hs,
                    active_wts: hw,
                    num_active: tk,
                    hidden: h,
                    inter,
                    ..Default::default()
                },
                None,
            )?);
        }
        let meta = build_batch_hot_meta_dev(
            cat,
            list,
            (pack, wts, Some(keff)),
            st.addr,
            self.s.d.batch_meta.addr,
            (m, tk as usize),
        )?;
        Ok(dispatch_grouped_moe_pair(
            cat,
            list,
            &GroupedMoeDispatch {
                quants,
                activation,
                weights,
                meta,
                io: GroupedMoeIo {
                    x: ws.norm.addr,
                    mid: ws.moe_mid.addr,
                    pair_out: ws.moe_pair_out.addr,
                    y: ws.moe_out.addr,
                    ..Default::default()
                },
                m: m as i32,
                hidden: h,
                inter,
                ..Default::default()
            },
            None,
        )?)
    }

    fn run_mtp_moe(&mut self, model: &mut LoadedModel, m: usize) -> Result<(), EngineError> {
        let (has_sh, mlp_post) = (self.w.shared[0].w.addr != 0, model.ws.hc_post.addr);
        if let MtpRoutedExperts::GpuResident(hot, st) = self.w.experts {
            self.run_mtp_moe_gpu_resident(model, m, has_sh, mlp_post, (hot, st))?;
        } else {
            self.run_mtp_moe_cpu_offload(model, m, has_sh, mlp_post)?;
        }
        let (cat, ws, list, x_hc) = (
            &model.catalog,
            &model.ws,
            model.runtime.compute()?,
            self.s.d.x_hc.addr,
        );
        let sh_p = has_sh.then_some(if self.w.shared_gate_w.addr != 0 {
            ws.shared_hc_post.addr
        } else {
            mlp_post
        });
        MiscKernels::new(cat).hc_dual_block_inject_with_residual(
            list,
            x_hc,
            ws.moe_out.addr,
            mlp_post,
            has_sh.then_some(ws.shared_out.addr),
            sh_p,
            x_hc,
            self.cfg.hidden_size as i32,
            m as i32,
            None,
        )?;
        Ok(())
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
        let MtpRoutedExperts::HostCpu(ref host) = w.experts else {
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
