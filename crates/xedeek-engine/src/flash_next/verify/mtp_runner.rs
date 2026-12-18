//! Runtime execution for native Qwen4 MTP (`NEXTN`) speculative drafting (`k=1..=3`).

use std::path::Path;

use bytemuck::{cast_slice, cast_slice_mut};
use xedeek_core::ModelConfig;
use xedeek_cpu_moe::MoeWeightFormat;
use xedeek_l0::{AttnGateType, Dflash2Kernels, ImmediateList, KernelCatalog, MoeKernels};

use crate::dflash2::loader::DFLASH2_TOPK;
use crate::flash_next::kernels::{
    fused_w4a16_gate_up_silu, hc_block_inject, hc_dual_block_inject_with_residual,
    moe_down_grouped_accum, moe_gate_up_swiglu_grouped, moe_router_512_topk_with_hot_pack,
};
use crate::flash_next::model_types::{DevSlice, DynamicHcDeviceWeights, LoadedModel};
use crate::flash_next::moe_exec::{
    eval_cold_experts_batch, eval_cold_experts_m1, ColdMoeSpec, MAX_COLD_GROUPS,
};
use crate::flash_next::moe_packs::{
    BATCH_ROUTED_KEFF_OFF, BATCH_ROUTED_WTS_OFF, DEV_HOT_META_GROUP_CNT_OFF,
    DEV_HOT_META_GROUP_PAIRS_OFF, DEV_HOT_META_GROUP_SLOTS_OFF, DEV_HOT_META_GROUP_TOKS_OFF,
    DEV_HOT_META_GROUP_WTS_OFF, DEV_HOT_META_TOK_CNT_OFF, DEV_HOT_META_TOK_PAIRS_OFF,
    GPU_VERIFY_TOPK, MAX_ROUTED_EXPERTS_CAP, SIZEOF_BATCH_ROUTED_PACK,
};
use crate::flash_next::runtime_ops::run_dynamic_hc_input;
use crate::EngineError;

use super::mtp_loader::{
    load_mtp_hf_dir, MtpDeviceWeights, MtpRoutedExperts, MtpScratch, MTP_MAX_M,
};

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
    #[must_use]
    pub(crate) const fn new() -> Self {
        Self {
            oov_rounds_remaining: 0,
            full_vocab_steps: 0,
        }
    }
    pub(crate) fn reset(&mut self) {
        self.oov_rounds_remaining = 0;
    }
    #[must_use]
    pub(crate) fn is_in_pruned_vocab(vmap: &[i32], tok: i32) -> bool {
        vmap.is_empty() || vmap.binary_search(&tok).is_ok()
    }
    pub(crate) fn observe_target_tokens(&mut self, vmap: &[i32], committed: &[i32]) {
        if vmap.is_empty() || committed.is_empty() {
            return;
        }
        let any_oov = committed
            .iter()
            .any(|&t| !Self::is_in_pruned_vocab(vmap, t));
        self.oov_rounds_remaining = if any_oov {
            MTP_OOV_FALLBACK_ROUNDS
        } else {
            self.oov_rounds_remaining.saturating_sub(1)
        };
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
        let inc = u64::from(mode == MtpLmHeadMode::TargetFullVocab);
        self.full_vocab_steps = self.full_vocab_steps.saturating_add(inc);
    }
    #[cfg(test)]
    #[must_use]
    pub(crate) const fn full_vocab_steps(&self) -> u64 {
        self.full_vocab_steps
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
    kv_base_pos: usize,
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
        let ctx = model.runtime.context().clone();
        let target_cfg = model.config;
        let target_dir = model.model_dir.clone();
        let list = model.runtime.compute()?;
        let p = mtp_dir.as_ref();
        let (cfg, w, s, max_ctx, vram_bytes) =
            load_mtp_hf_dir(&ctx, list, p, &target_dir, &target_cfg, max_ctx)?;
        Ok(Self {
            cfg,
            w,
            s,
            max_ctx,
            vram_bytes,
            kv_base_pos: 0,
            kv_len: 0,
            last_out_row: 0,
            has_pending_hc: false,
            vocab_fallback: MtpVocabFallback::new(),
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

    /// Returns `true` if `s.d_last_target_hc` holds a pending target hidden state.
    #[must_use]
    pub const fn has_pending_hc(&self) -> bool {
        self.has_pending_hc
    }

    /// Resets MTP KV state for a fresh sequence starting at global position `kv_base_pos`.
    pub fn reset_context(&mut self, kv_base_pos: usize) {
        self.reset_kv_for_bypass(kv_base_pos);
        self.vocab_fallback.reset();
    }

    /// Resets MTP's local QSA KV cache after a `k = 0` bypass step so the next recovery probe
    /// starts cleanly from `kv_base_pos` without a RoPE/KV gap while preserving OOV fallback state.
    pub(crate) fn reset_kv_for_bypass(&mut self, kv_base_pos: usize) {
        self.kv_base_pos = kv_base_pos;
        self.kv_len = 0;
        self.last_out_row = 0;
        self.has_pending_hc = false;
    }

    /// Saves a single `[1, 8192]` FP16 `target_hc_hidden` slice from `model.ws.x_hc` at `row_idx`.
    pub fn save_last_target_hc(
        &mut self,
        model: &mut LoadedModel,
        row_idx: usize,
    ) -> Result<(), EngineError> {
        let row_b = 4 * (self.cfg.hidden_size as usize) * 2;
        let src = model.ws.x_hc.offset_bytes(row_idx * row_b);
        let slab = model.workspace_arena.slab(src.alloc.slab_idx)?;
        let list = model.runtime.compute()?;
        let off = src.alloc.offset + src.inner_off;
        list.copy_d2d_at(&mut self.s.d_last_target_hc, 0, slab, off, row_b, None, &[])?;
        self.has_pending_hc = true;
        Ok(())
    }

    /// Feeds `toks` paired with `target_hc_addr` into MTP's 1-layer QSA KV cache (no LM head).
    pub fn prefill_context(
        &mut self,
        model: &mut LoadedModel,
        toks: &[i32],
        hc: u64,
    ) -> Result<(), EngineError> {
        let row_b = (4 * (self.cfg.hidden_size as usize) * 2) as u64;
        for (i, chunk) in toks.chunks(MTP_MAX_M).enumerate() {
            let addr = hc + (i * MTP_MAX_M) as u64 * row_b;
            let _ = self.forward_chunk(model, chunk, addr, None)?;
        }
        Ok(())
    }

    /// Feeds the previously saved `d_last_target_hc` paired with `next_tok` into MTP KV (no LM head).
    pub fn feed_pending_hc(
        &mut self,
        model: &mut LoadedModel,
        next_tok: i32,
    ) -> Result<(), EngineError> {
        if self.has_pending_hc {
            let hc = self.s.d_last_target_hc.device_addr();
            let _ = self.forward_chunk(model, &[next_tok], hc, None)?;
            self.has_pending_hc = false;
        }
        Ok(())
    }

    fn forward_draft(
        &mut self,
        m: &mut LoadedModel,
        toks: &[i32],
        hc: u64,
        readout: MtpReadoutMode,
    ) -> Result<MtpDraftOutput, EngineError> {
        self.forward_chunk(m, toks, hc, Some(readout))?
            .ok_or_else(|| EngineError::Runtime("MTP draft produced no output".into()))
    }

    pub(crate) fn draft_from_pending_hc(
        &mut self,
        m: &mut LoadedModel,
        tok: i32,
        readout: MtpReadoutMode,
    ) -> Result<MtpDraftOutput, EngineError> {
        if !self.has_pending_hc {
            return Err(EngineError::Runtime(
                "MTP draft_from_pending_hc without pending hc".into(),
            ));
        }
        let hc = self.s.d_last_target_hc.device_addr();
        self.has_pending_hc = false;
        self.forward_draft(m, &[tok], hc, readout)
    }

    pub(crate) fn draft_from_verify_hc(
        &mut self,
        m: &mut LoadedModel,
        toks: &[i32],
        hc: u64,
        readout: MtpReadoutMode,
    ) -> Result<MtpDraftOutput, EngineError> {
        if toks.is_empty() || toks.len() > MTP_MAX_M {
            let n = toks.len();
            return Err(EngineError::Runtime(format!(
                "MTP verify_hc invalid len {n}"
            )));
        }
        self.has_pending_hc = false;
        self.forward_draft(m, toks, hc, readout)
    }

    pub(crate) fn draft_step_from_self_hc(
        &mut self,
        m: &mut LoadedModel,
        prev_tok: i32,
        readout: MtpReadoutMode,
    ) -> Result<MtpDraftOutput, EngineError> {
        let row_b = (4 * (self.cfg.hidden_size as usize) * 2) as u64;
        // Safe to alias `d_x_hc`: `forward_chunk` writes into `d_hc_norm8k` before overwriting `d_x_hc`.
        let hc = self.s.d_x_hc.device_addr() + (self.last_out_row as u64) * row_b;
        self.forward_draft(m, &[prev_tok], hc, readout)
    }

    fn forward_chunk(
        &mut self,
        model: &mut LoadedModel,
        toks: &[i32],
        target_hc_addr: u64,
        readout: Option<MtpReadoutMode>,
    ) -> Result<Option<MtpDraftOutput>, EngineError> {
        let m = toks.len();
        debug_assert!((1..=MTP_MAX_M).contains(&m));
        let pos_local = self.kv_len;
        if pos_local + m > self.max_ctx {
            return Err(EngineError::InvalidKvPlan(
                "MTP KV cache capacity exhausted",
            ));
        }
        let mi = m as i32;
        let h = self.cfg.hidden_size as usize;
        let hi = h as i32;
        let eps = self.cfg.rms_norm_eps;
        let vmax = self.cfg.vocab_size.saturating_sub(1) as i32;
        let emb_b = h * 2;

        let raw = model.embed_tokens_f16.as_slice();
        let stage = self.s.h_embed_stage.as_bytes_mut();
        for (ti, &tok) in toks.iter().enumerate() {
            let src = (tok.clamp(0, vmax) as usize) * emb_b;
            stage[ti * emb_b..(ti + 1) * emb_b].copy_from_slice(&raw[src..src + emb_b]);
        }

        let x_hc = self.s.d_x_hc.device_addr();
        let d_emb = self.s.d_embed.device_addr();
        let d_emb_n = self.s.d_embed_norm.device_addr();
        let d_fc_e = self.s.d_fc_embed_out.device_addr();
        let d_hc_n = self.s.d_hc_norm8k.device_addr();
        {
            let cat = &model.catalog;
            let list = model.runtime.compute()?;
            let w = &self.w;
            let ev = &[];
            let (de, he) = (&mut self.s.d_embed, &self.s.h_embed_stage);
            list.copy_h2d(de, he, m * emb_b, None, ev)?;
            let misc = xedeek_l0::MiscKernels::new(cat);
            let rms = |l: &mut ImmediateList, x, nw, y, d| {
                misc.rmsnorm(l, x, nw, y, mi, d, eps, None, ev)
            };
            rms(list, d_emb, w.pre_fc_norm_embed.addr, d_emb_n, hi)?;
            w.fc_embed.linear_f16(cat, list, d_emb_n, d_fc_e, mi)?;
            let nw = w.pre_fc_norm_hidden.addr;
            rms(list, target_hc_addr, nw, d_hc_n, 4 * hi)?;
            w.fc_hidden.linear_f16(cat, list, d_hc_n, x_hc, mi * 4)?;
            hc_inj(cat, list, x_hc, d_fc_e, w.d_ones_post.addr, hi, mi)?;
        }

        let norm = model.ws.norm.addr;
        let post = Some(model.ws.hc_post.addr);
        dhc_input(model, &self.w.attn_dhc, x_hc, norm, post, mi)?;
        let gt = self.cfg.attn_gate_type;
        let has_gate = self.w.gate.w.addr != 0 && gt != AttnGateType::None;
        let q_dim = self.cfg.q_dim() as i32;
        let qkv_dim = self.cfg.qkv_dim() as i32;
        let nh = self.cfg.num_attention_heads as i32;
        let nkv = self.cfg.num_key_value_heads as i32;
        {
            let (cat, ws, list, w) = (&model.catalog, &model.ws, model.runtime.compute()?, &self.w);
            let (y1, n1) = if w.qsa_gate_concat && has_gate {
                (ws.attn_gate.addr, q_dim)
            } else {
                (0, 0)
            };
            let ev = &[];
            let (qw, qs, qkv, qr) = (w.qkv_w.addr, w.qkv_s.addr, ws.qkv.addr, ws.q_rot.addr);
            let w4 = xedeek_l0::W4a16Kernels::new(cat);
            w4.w4a16_linear_split(
                list,
                &xedeek_l0::W4a16LinearSplitArgs {
                    x: norm,
                    qweight: qw,
                    scales: qs,
                    y0: qkv,
                    n0: qkv_dim,
                    y1,
                    n1,
                    y2: 0,
                    n2: 0,
                    m: mi,
                    k: hi,
                },
                None,
                ev,
            )?;
            if has_gate && !w.qsa_gate_concat {
                w.gate.linear_f16(cat, list, norm, ws.attn_gate.addr, mi)?;
            }
            let attn = xedeek_l0::AttnKernels::new(cat);
            let kv = xedeek_l0::PagedKvBufs {
                k_pages: self.s.kv.k_pages.device_addr(),
                k_scales: self.s.kv.k_scales.device_addr(),
                v_pages: self.s.kv.v_pages.device_addr(),
                v_scales: self.s.kv.v_scales.device_addr(),
                page_table: self.s.d_page_table.device_addr(),
            };
            let pl = pos_local as i32;
            attn.qknorm_prope_kvwrite(
                list,
                &xedeek_l0::QknormPropeKvwriteArgs {
                    qkv,
                    q_norm: w.q_norm.opt_addr(),
                    k_norm: w.k_norm.opt_addr(),
                    rope_cos: ws.rope_cos.addr,
                    rope_sin: ws.rope_sin.addr,
                    q_out: qr,
                    kv,
                    m: mi,
                    pos_start_imm: pl,
                    pos_start_dev: None,
                    n_heads: nh,
                    n_kv_heads: nkv,
                    eps,
                },
                None,
                ev,
            )?;
            let g = has_gate.then_some(ws.attn_gate.addr);
            let (sc, ao) = (ws.gqa_split_scratch.addr, ws.attn_out.addr);
            attn.gqa_decode_256_split(
                list,
                &xedeek_l0::GqaDecode256Args {
                    q_rot: qr,
                    attn_gate: g,
                    kv,
                    attn_out: ao,
                    m: mi,
                    pos_start_imm: pl,
                    pos_start_dev: None,
                    n_heads: nh,
                    n_kv_heads: nkv,
                    gate_type: gt,
                },
                sc,
                None,
                None,
                ev,
            )?;
            w.o_proj.linear_f16(cat, list, ao, ws.attn_proj.addr, mi)?;
            hc_inj(cat, list, x_hc, ws.attn_proj.addr, ws.hc_post.addr, hi, mi)?;
        }
        self.kv_len += m;

        dhc_input(model, &self.w.mlp_dhc, x_hc, norm, post, mi)?;
        self.run_mtp_moe(model, m)?;
        self.last_out_row = m - 1;
        let Some(readout) = readout else {
            // Ensure async H2D from `h_embed_stage` / `h_y_cpu` completes before the next prefill subchunk rewrites them.
            model.runtime.compute()?.synchronize()?;
            return Ok(None);
        };

        let last_hc = x_hc + ((m - 1) * 4 * emb_b) as u64;
        dhc_input(model, &self.w.final_dhc, last_hc, norm, None, 1)?;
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

        let cat = &model.catalog;
        let ws = &model.ws;
        let list = model.runtime.compute()?;
        let (lm, logits, map_p) = if full {
            (model.lm_head, ws.logits_f16.addr, false)
        } else {
            (
                self.w.lm_head,
                self.s.d_logits_f16.device_addr(),
                !self.w.vocab_map.is_empty(),
            )
        };
        let vocab = lm.out_features;
        match readout {
            MtpReadoutMode::GreedyWithProb => {
                // Use the 32-WG 2-stage Top-16 kernel (with on-GPU vocab mapping) instead of the
                // 1-WG Top-64 kernel to eliminate single-Xe-core tail latency on `m = 1` drafts.
                lm.linear_f16(cat, list, ws.norm.addr, logits, 1)?;
                let vm = (!full).then(|| self.w.d_vocab_map.opt_addr()).flatten();
                Dflash2Kernels::new(cat).dflash2_topk_candidates(
                    list,
                    true,
                    logits,
                    self.s.d_topk_vals.device_addr(),
                    self.s.d_topk_ids.device_addr(),
                    vm,
                    self.s.d_topk16_scratch_vals.device_addr(),
                    self.s.d_topk16_scratch_ids.device_addr(),
                    1,
                    vocab,
                )?;
                let nb = DFLASH2_TOPK * 4;
                list.copy_d2h(&mut self.s.h_topk_vals, &self.s.d_topk_vals, nb, None, &[])?;
                list.copy_d2h(&mut self.s.h_topk_ids, &self.s.d_topk_ids, 4, None, &[])?;
                list.synchronize()?;
                let vals_s: &[f32] = cast_slice(&self.s.h_topk_vals.as_bytes()[..nb]);
                let tok = cast_slice::<u8, i32>(&self.s.h_topk_ids.as_bytes()[..4])[0];
                let prob = crate::policy::topk_softmax_prob(vals_s, 0);
                Ok(MtpDraftOutput::Greedy { tok, prob })
            }
            MtpReadoutMode::TopK64 => {
                let nb = GPU_VERIFY_TOPK * 4;
                crate::lm_head::dispatch_lm_head_topk64_f16(
                    cat,
                    list,
                    &lm,
                    ws.norm.addr,
                    logits,
                    self.s.d_topk_vals.device_addr(),
                    self.s.d_topk_ids.device_addr(),
                    1,
                    vocab,
                )?;
                list.copy_d2h(&mut self.s.h_topk_vals, &self.s.d_topk_vals, nb, None, &[])?;
                list.copy_d2h(&mut self.s.h_topk_ids, &self.s.d_topk_ids, nb, None, &[])?;
                list.synchronize()?;
                let vals_s: &[f32] = cast_slice(&self.s.h_topk_vals.as_bytes()[..nb]);
                let raw_ids: &[i32] = cast_slice(&self.s.h_topk_ids.as_bytes()[..nb]);
                let map_id = |r: i32| {
                    if map_p && r >= 0 {
                        self.w.vocab_map.get(r as usize).copied().unwrap_or(r)
                    } else {
                        r
                    }
                };
                let mut vals = [0.0f32; GPU_VERIFY_TOPK];
                vals.copy_from_slice(vals_s);
                let mut ids = [0i32; GPU_VERIFY_TOPK];
                for (dst, &r) in ids.iter_mut().zip(raw_ids) {
                    *dst = map_id(r);
                }
                Ok(MtpDraftOutput::TopK64(Box::new((vals, ids))))
            }
            MtpReadoutMode::GreedyArgmax => {
                lm.linear_f16(cat, list, ws.norm.addr, logits, 1)?;
                let vm = (!full).then(|| self.w.d_vocab_map.opt_addr()).flatten();
                crate::lm_head::dispatch_f16_argmax(
                    cat,
                    list,
                    logits,
                    self.s.d_argmax_out.device_addr(),
                    vm,
                    ws.argmax_vals.addr,
                    ws.argmax_idxs.addr,
                    1,
                    vocab,
                    !full,
                )?;
                list.copy_d2h(&mut self.s.h_argmax_out, &self.s.d_argmax_out, 4, None, &[])?;
                list.synchronize()?;
                let tok = cast_slice::<u8, i32>(&self.s.h_argmax_out.as_bytes()[..4])[0];
                Ok(MtpDraftOutput::Greedy { tok, prob: 1.0 })
            }
        }
    }

    fn launch_mtp_router(
        &self,
        model: &mut LoadedModel,
        m: usize,
        mlp_post: u64,
        has_sh: bool,
        hot: Option<(u64, u64, u64)>,
    ) -> Result<(u64, u64, u64), EngineError> {
        let base = self.s.d_batch_routed_pack.device_addr();
        let wts = base + BATCH_ROUTED_WTS_OFF as u64;
        let keff = base + BATCH_ROUTED_KEFF_OFF as u64;
        let (st, hs, hw) = match hot {
            Some((a, b, c)) => (Some(a), Some(b), Some(c)),
            None => (None, None, None),
        };
        let (cat, ws, list, w, c) = (
            &model.catalog,
            &model.ws,
            model.runtime.compute()?,
            &self.w,
            &self.cfg,
        );
        let (x, rw, rb, rl) = (
            ws.norm.addr,
            w.router_w.addr,
            w.router_bias.opt_addr(),
            ws.router_logits.addr,
        );
        let (ne, h, tk, mi) = (
            c.num_experts as i32,
            c.hidden_size as i32,
            c.num_experts_per_tok as i32,
            m as i32,
        );
        let (sig, norm_p, rsc) = (c.router_use_sigmoid, c.norm_topk_prob, c.route_scale);
        let (shg, mp, shp, kf) = (
            w.shared_gate_w.opt_addr(),
            Some(mlp_post),
            has_sh.then_some(ws.shared_hc_post.addr),
            Some(keff),
        );
        moe_router_512_topk_with_hot_pack(
            cat, list, x, rw, rb, rl, base, wts, kf, ne, h, tk, sig, norm_p, rsc, 1.0, tk, shg, mp,
            shp, mi, false, st, hs, hw, None,
        )?;
        Ok((base, wts, keff))
    }

    fn launch_mtp_shared_expert(
        &self,
        model: &mut LoadedModel,
        m: i32,
        h: i32,
    ) -> Result<(), EngineError> {
        if self.w.shared_gu.w.addr == 0 {
            return Ok(());
        }
        let (cat, ws, list) = (&model.catalog, &model.ws, model.runtime.compute()?);
        let si = self.cfg.shared_inter.max(128) as i32;
        let (x, guw, gus, mid) = (
            ws.norm.addr,
            self.w.shared_gu.w.addr,
            self.w.shared_gu.s.addr,
            ws.shared_mid.addr,
        );
        fused_w4a16_gate_up_silu(cat, list, x, guw, gus, mid, m, si, h)?;
        self.w
            .shared_dn
            .linear_f16(cat, list, mid, ws.shared_out.addr, m)?;
        Ok(())
    }

    fn run_mtp_moe_cpu_offload(
        &mut self,
        model: &mut LoadedModel,
        m: usize,
        has_sh: bool,
        mlp_post: u64,
    ) -> Result<(), EngineError> {
        let h = self.cfg.hidden_size as usize;
        let inter = self.cfg.moe_intermediate_size as usize;
        let tk = self.cfg.num_experts_per_tok as usize;
        let num_e = self.cfg.num_experts as i32;
        let act_b = m * h * 2;
        model.ev_route.reset()?;
        self.launch_mtp_router(model, m, mlp_post, has_sh, None)?;
        {
            let list = model.runtime.compute()?;
            let arena = &model.workspace_arena;
            model
                .ws
                .norm
                .copy_d2h(arena, list, &mut model.h_x_norm, 0, act_b, None, &[])?;
            let (dst, src) = (&mut self.s.h_batch_routed_pack, &self.s.d_batch_routed_pack);
            list.copy_d2h(
                dst,
                src,
                SIZEOF_BATCH_ROUTED_PACK,
                Some(&model.ev_route),
                &[],
            )?;
        }
        // Overlap GPU shared_expert with host route wait + CPU routed expert evaluation.
        self.launch_mtp_shared_expert(model, m as i32, h as i32)?;
        model
            .ev_route
            .wait_bounded_spin_us(xedeek_l0::event::ROUTE_SPIN_BUDGET_US)?;

        let x: &[u16] = cast_slice(&model.h_x_norm.as_bytes()[..act_b]);
        let y: &mut [u16] = cast_slice_mut(&mut model.h_y_cpu.as_bytes_mut()[..act_b]);
        let rp = self.s.h_batch_routed_pack.as_bytes();
        let ids_all: &[i32] = cast_slice(&rp[..BATCH_ROUTED_WTS_OFF]);
        let wts_all: &[f32] = cast_slice(&rp[BATCH_ROUTED_WTS_OFF..BATCH_ROUTED_KEFF_OFF]);
        let keff_all: &[i32] = cast_slice(&rp[BATCH_ROUTED_KEFF_OFF..SIZEOF_BATCH_ROUTED_PACK]);
        let cap = tk.min(MAX_ROUTED_EXPERTS_CAP);
        let spec = ColdMoeSpec::from_cpu_fmts(self.w.gu_fmt, self.w.dn_fmt, h, inter);
        let source = &self.w.experts;

        if m == 1 {
            let k_eff = (keff_all[0].max(0) as usize).min(cap);
            let mut eids = [0usize; MAX_ROUTED_EXPERTS_CAP];
            let mut wts = [0.0f32; MAX_ROUTED_EXPERTS_CAP];
            let mut n = 0usize;
            for (&eid, &wt) in ids_all[..k_eff].iter().zip(&wts_all[..k_eff]) {
                if (0..num_e).contains(&eid) {
                    eids[n] = eid as usize;
                    wts[n] = wt;
                    n += 1;
                }
            }
            if n == 0 {
                y.fill(0);
            } else {
                eval_cold_experts_m1(
                    &model.cpu_engine,
                    &source,
                    spec,
                    &eids[..n],
                    &wts[..n],
                    x,
                    y,
                )?;
            }
        } else {
            let mut eids = [0usize; MAX_COLD_GROUPS];
            let mut toks = [[0usize; 8]; MAX_COLD_GROUPS];
            let mut wts = [[0.0f32; 8]; MAX_COLD_GROUPS];
            let mut cnts = [0usize; MAX_COLD_GROUPS];
            let mut n_groups = 0usize;
            for (tok, &k_raw) in keff_all.iter().enumerate().take(m) {
                let k_eff = (k_raw.max(0) as usize).min(cap);
                let base = tok * tk;
                for (&eid, &wt) in ids_all[base..base + k_eff]
                    .iter()
                    .zip(&wts_all[base..base + k_eff])
                {
                    if !(0..num_e).contains(&eid) {
                        continue;
                    }
                    let eu = eid as usize;
                    let idx = if let Some(p) = eids[..n_groups].iter().position(|&e| e == eu) {
                        p
                    } else if n_groups < MAX_COLD_GROUPS {
                        let p = n_groups;
                        eids[p] = eu;
                        cnts[p] = 0;
                        n_groups += 1;
                        p
                    } else {
                        continue;
                    };
                    let c = cnts[idx];
                    if c < 8 {
                        toks[idx][c] = tok;
                        wts[idx][c] = wt;
                        cnts[idx] = c + 1;
                    }
                }
            }
            if n_groups == 0 {
                y.fill(0);
            } else {
                eval_cold_experts_batch(
                    &model.cpu_engine,
                    &source,
                    spec,
                    m,
                    n_groups,
                    |i| {
                        let c = cnts[i];
                        (eids[i], &toks[i][..c], &wts[i][..c])
                    },
                    x,
                    y,
                )?;
            }
        }
        let list = model.runtime.compute()?;
        let arena = &mut model.workspace_arena;
        model
            .ws
            .moe_out
            .copy_h2d(arena, list, &model.h_y_cpu, 0, act_b, None, &[])?;
        Ok(())
    }

    fn run_mtp_moe(&mut self, model: &mut LoadedModel, m: usize) -> Result<(), EngineError> {
        let h = self.cfg.hidden_size as i32;
        let inter = self.cfg.moe_intermediate_size as i32;
        let tk = self.cfg.num_experts_per_tok as i32;
        let has_sh = self.w.shared_gu.w.addr != 0;
        let has_shg = self.w.shared_gate_w.addr != 0;
        let mlp_post = model.ws.hc_post.addr;

        if let MtpRoutedExperts::GpuResident([gu_qw, gu_sc, dn_qw, dn_sc, st]) = self.w.experts {
            let (gc, uc) = (self.cfg.swiglu_gate_cap, self.cfg.swiglu_up_cap);
            let (gq, gs, dq, ds) = (gu_qw.addr, gu_sc.addr, dn_qw.addr, dn_sc.addr);
            let w3_gu = self.w.gu_fmt == MoeWeightFormat::W3A16G64;
            let w3_dn = self.w.dn_fmt == MoeWeightFormat::W3A16G64;
            if m == 1 {
                let hs = model.ws.hot_pack.addr;
                let hw = model
                    .ws
                    .hot_pack
                    .offset_bytes(MAX_ROUTED_EXPERTS_CAP * 4)
                    .addr;
                self.launch_mtp_router(model, 1, mlp_post, has_sh, Some((st.addr, hs, hw)))?;
                self.launch_mtp_shared_expert(model, 1, h)?;
                let (cat, ws, list) = (&model.catalog, &model.ws, model.runtime.compute()?);
                let (n, mid, out) = (ws.norm.addr, ws.moe_mid.addr, ws.moe_out.addr);
                let q_of = |w3| {
                    if w3 {
                        crate::causal_target::ExpertQuant::W3A16G64
                    } else {
                        crate::causal_target::ExpertQuant::W4A16G128
                    }
                };
                crate::linear_dispatch::dispatch_moe_gu_m1(
                    cat,
                    list,
                    q_of(w3_gu),
                    n,
                    gq,
                    gs,
                    0,
                    hs,
                    mid,
                    tk,
                    inter,
                    h,
                    gc,
                    uc,
                )?;
                crate::linear_dispatch::dispatch_moe_dn_m1(
                    cat,
                    list,
                    q_of(w3_dn),
                    mid,
                    dq,
                    ds,
                    0,
                    hs,
                    hw,
                    out,
                    tk,
                    h,
                    inter,
                    None,
                    0,
                )?;
            } else {
                let (pack, wts, keff) = self.launch_mtp_router(model, m, mlp_post, has_sh, None)?;
                self.launch_mtp_shared_expert(model, m as i32, h)?;
                let (cat, ws, list) = (&model.catalog, &model.ws, model.runtime.compute()?);
                let dm = self.s.d_batch_meta.device_addr();
                let [gs_, gc_, gt_, gp_, gw_, tc_, tp_] = [
                    DEV_HOT_META_GROUP_SLOTS_OFF,
                    DEV_HOT_META_GROUP_CNT_OFF,
                    DEV_HOT_META_GROUP_TOKS_OFF,
                    DEV_HOT_META_GROUP_PAIRS_OFF,
                    DEV_HOT_META_GROUP_WTS_OFF,
                    DEV_HOT_META_TOK_CNT_OFF,
                    DEV_HOT_META_TOK_PAIRS_OFF,
                ]
                .map(|o| dm + o as u64);
                let (mi, ng) = (m as i32, (m as i32) * tk);
                let (n, mid, pair, out) = (
                    ws.norm.addr,
                    ws.moe_mid.addr,
                    ws.moe_pair_out.addr,
                    ws.moe_out.addr,
                );
                MoeKernels::new(cat).moe_build_batch_hot_meta_dev(
                    list,
                    pack,
                    wts,
                    Some(keff),
                    st.addr,
                    dm,
                    mi,
                    tk,
                    None,
                    &[],
                )?;
                moe_gate_up_swiglu_grouped(
                    cat, list, w3_gu, n, gq, gs, gs_, gc_, gt_, gp_, mid, ng, inter, h, gc, uc,
                )?;
                moe_down_grouped_accum(
                    cat, list, w3_dn, mid, dq, ds, gs_, gc_, gp_, gw_, tc_, tp_, pair, out, mi, tk,
                    ng, h, inter, None,
                )?;
            }
        } else {
            self.run_mtp_moe_cpu_offload(model, m, has_sh, mlp_post)?;
        }

        let (cat, ws, list) = (&model.catalog, &model.ws, model.runtime.compute()?);
        let x_hc = self.s.d_x_hc.device_addr();
        let sh_out = has_sh.then_some(ws.shared_out.addr);
        let sh_p = has_sh.then_some(if has_shg {
            ws.shared_hc_post.addr
        } else {
            mlp_post
        });
        hc_dual_block_inject_with_residual(
            cat,
            list,
            x_hc,
            ws.moe_out.addr,
            mlp_post,
            sh_out,
            sh_p,
            x_hc,
            h,
            m as i32,
            None,
        )?;
        Ok(())
    }
}

fn hc_inj(
    cat: &KernelCatalog,
    list: &mut ImmediateList,
    x_hc: u64,
    out: u64,
    post: u64,
    h: i32,
    m: i32,
) -> Result<(), EngineError> {
    hc_block_inject(cat, list, x_hc, out, post, x_hc, h, m, None)?;
    Ok(())
}

fn dhc_input(
    m: &mut LoadedModel,
    dhc: &DynamicHcDeviceWeights,
    x: u64,
    out: u64,
    post: Option<u64>,
    n: i32,
) -> Result<(), EngineError> {
    let s = |addr| DevSlice {
        addr,
        ..DevSlice::null()
    };
    run_dynamic_hc_input(m, dhc, s(x), s(out), post, n)
}

#[cfg(test)]
mod tests {
    use super::MtpLmHeadMode::{Pruned, TargetFullVocab};
    use super::*;

    #[test]
    fn oov_vocab_fallback_uses_pruned_in_vocab_and_switches_to_target_on_oov() {
        let vm = vec![10, 20, 30, 40];
        let mut fb = MtpVocabFallback::new();

        assert_eq!(fb.select_lm_head(&vm, 20, true), Pruned);
        assert_eq!(fb.select_lm_head(&vm, 999, true), TargetFullVocab);
        fb.record_mode(TargetFullVocab);
        assert_eq!(fb.full_vocab_steps(), 1);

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
