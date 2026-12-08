//! Runtime execution for native Qwen4 MTP (`NEXTN`) speculative drafting (`k=1..=3`).
//!
//! Implements the exact Qwen4 MTP forward pass:
//! 1. `e = fc_embedding(RMSNorm_2048(embed_tokens[tok]))`
//! 2. `h_n = RMSNorm_8192(target_hc_hidden).view(M, 4, 2048)`
//! 3. `x_hc = (e[:, None, :] + fc_hidden(h_n)).view(M, 8192)`
//! 4. `hc_out = mtp.layers.0(x_hc)` (DHC4 + QSA + 256E resident MoE + shared_expert)
//! 5. `h_out = mtp.hyper_connection_mixer.mix(hc_out)`
//! 6. `logits_32k = pruned_lm_head(h_out)` -> `vocab_map[argmax / topk64]`

use std::path::Path;

use xedeek_core::ModelConfig;
use xedeek_cpu_moe::{CpuExpertBatchGroup, CpuExpertView, MoeWeightFormat};
use xedeek_l0::AttnGateType;

use crate::dflash2::kernels::moe_build_batch_hot_meta_dev;
use crate::flash_next::kernels::{
    fused_w4a16_gate_up_silu, hc_block_inject, hc_dual_block_inject_with_residual,
    moe_down_grouped_accum, moe_gate_up_swiglu_grouped, moe_router_512_topk,
    moe_router_512_topk_with_hot_pack, moe_w3a16_down_accum, moe_w4a16_gate_up_swiglu,
};
use crate::flash_next::model_types::{DevSlice, DynamicHcDeviceWeights, LoadedModel};
use crate::flash_next::moe_packs::{
    RoutedPack, BATCH_ROUTED_KEFF_OFF, BATCH_ROUTED_WTS_OFF, DEV_HOT_META_GROUP_CNT_OFF,
    DEV_HOT_META_GROUP_PAIRS_OFF, DEV_HOT_META_GROUP_SLOTS_OFF, DEV_HOT_META_GROUP_TOKS_OFF,
    DEV_HOT_META_GROUP_WTS_OFF, DEV_HOT_META_TOK_CNT_OFF, DEV_HOT_META_TOK_PAIRS_OFF,
    GPU_VERIFY_TOPK, MAX_ROUTED_EXPERTS_CAP, SIZEOF_BATCH_ROUTED_PACK,
};
use crate::EngineError;

use super::mtp_loader::{
    load_mtp_hf_dir, MtpDeviceWeights, MtpRoutedExperts, MtpScratch, MTP_MAX_M,
};

/// Maximum autoregressive speculative draft steps per round for native Qwen4 MTP (`M = k + 1 <= 4`).
pub(crate) const MTP_MAX_DRAFT_K: usize = 3;
/// Number of rounds to keep using Target's resident full-vocab LM head after observing an OOV token
/// before returning to MTP's faster pruned LM head.
pub(crate) const MTP_OOV_FALLBACK_ROUNDS: u8 = 4;

/// Draft LM-head selection mode for one MTP proposal step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MtpLmHeadMode {
    /// Fast pruned-vocabulary MTP LM head (`vocab_map` 32K/48K -> target IDs).
    Pruned,
    /// Zero-extra-VRAM fallback to Target's resident full-vocabulary LM head.
    TargetFullVocab,
}

/// Pure OOV-triggered full-vocab fallback policy for pruned-vocabulary MTP drafting.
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

    /// Returns `true` if `tok` is covered by `vocab_map` (or `vocab_map` is empty / unpruned).
    #[must_use]
    pub(crate) fn is_in_pruned_vocab(vocab_map: &[i32], tok: i32) -> bool {
        vocab_map.is_empty() || vocab_map.binary_search(&tok).is_ok()
    }

    /// Observes Target-committed tokens from the latest step/round and arms (or decays)
    /// full-vocab LM-head fallback when any committed token is OOV wrt `vocab_map`.
    pub(crate) fn observe_target_tokens(&mut self, vocab_map: &[i32], committed: &[i32]) {
        if vocab_map.is_empty() || committed.is_empty() {
            return;
        }
        if committed
            .iter()
            .any(|&tok| !Self::is_in_pruned_vocab(vocab_map, tok))
        {
            self.oov_rounds_remaining = MTP_OOV_FALLBACK_ROUNDS;
        } else {
            self.oov_rounds_remaining = self.oov_rounds_remaining.saturating_sub(1);
        }
    }

    /// Selects whether the next draft proposal seeded by `seed_tok` should use MTP's fast
    /// pruned LM head or fall back to Target's resident full-vocab LM head.
    #[must_use]
    pub(crate) fn select_lm_head(
        &self,
        vocab_map: &[i32],
        seed_tok: i32,
        target_lm_head_compatible: bool,
    ) -> MtpLmHeadMode {
        if vocab_map.is_empty() || !target_lm_head_compatible {
            return MtpLmHeadMode::Pruned;
        }
        if !Self::is_in_pruned_vocab(vocab_map, seed_tok) || self.oov_rounds_remaining > 0 {
            MtpLmHeadMode::TargetFullVocab
        } else {
            MtpLmHeadMode::Pruned
        }
    }

    pub(crate) fn record_mode(&mut self, mode: MtpLmHeadMode) {
        if mode == MtpLmHeadMode::TargetFullVocab {
            self.full_vocab_steps = self.full_vocab_steps.saturating_add(1);
        }
    }

    #[cfg(test)]
    #[must_use]
    pub(crate) const fn full_vocab_steps(&self) -> u64 {
        self.full_vocab_steps
    }
}

/// Outcome of a single MTP draft proposal step.
pub(crate) enum MtpDraftOutput {
    /// Greedy argmax target token ID.
    Greedy(i32),
    /// Stochastic Top-64 logits + target-vocab-mapped token IDs.
    TopK64(Box<([f32; GPU_VERIFY_TOPK], [i32; GPU_VERIFY_TOPK])>),
}

/// Native Qwen4 MTP (`NEXTN`) drafter running 100% resident on Target's `L0Runtime`.
pub struct Qwen4MtpRunner {
    cfg: ModelConfig,
    w: MtpDeviceWeights,
    s: MtpScratch,
    max_ctx: usize,
    vram_bytes: u64,
    /// Global position offset corresponding to MTP KV slot 0 (usually `0`; non-zero after
    /// non-L1 prefix restore or `B>=2 -> 1` resume so MTP attends only over valid KV).
    kv_base_pos: usize,
    /// Number of valid tokens currently written into MTP's 1-layer QSA KV cache.
    kv_len: usize,
    /// Row index inside `s.d_x_hc` holding the most recent `forward_chunk` output hidden state.
    last_out_row: usize,
    /// Whether `s.d_last_target_hc` holds a valid `[1, 8192]` FP16 hidden state for the next draft.
    has_pending_hc: bool,
    /// OOV-triggered full-vocab LM-head fallback controller.
    vocab_fallback: MtpVocabFallback,
}

impl Qwen4MtpRunner {
    /// Loads Qwen4 Native MTP weights directly from `mtp_dir` (which may be the Target HF directory
    /// itself when embedded in `model_extra_tensors.safetensors`) into `model`'s `L0Context`.
    pub fn load_for_model(
        model: &mut LoadedModel,
        mtp_dir: impl AsRef<Path>,
        max_ctx: usize,
    ) -> Result<Self, EngineError> {
        let ctx = model.runtime.context().clone();
        let target_cfg = model.config;
        let target_dir = model.model_dir.clone();
        let list = model.runtime.compute()?;
        let (cfg, w, s, kv_max_ctx, vram_bytes) = load_mtp_hf_dir(
            &ctx,
            list,
            mtp_dir.as_ref(),
            &target_dir,
            &target_cfg,
            max_ctx,
        )?;
        Ok(Self {
            cfg,
            w,
            s,
            max_ctx: kv_max_ctx,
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

    /// Rolls back MTP's local QSA KV cache length to `new_len` (discarding speculative tail slots).
    pub fn truncate_kv(&mut self, new_len: usize) {
        self.kv_len = self.kv_len.min(new_len);
    }

    /// Returns `true` if `tok` is within Target vocabulary bounds (MTP embeds from Target's full
    /// `embed_tokens` table and falls back to Target's resident full-vocab `lm_head` on OOV).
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

    /// Resets MTP KV state for a fresh sequence starting at global position `kv_base_pos`.
    pub fn reset_context(&mut self, kv_base_pos: usize) {
        self.kv_base_pos = kv_base_pos;
        self.kv_len = 0;
        self.last_out_row = 0;
        self.has_pending_hc = false;
        self.vocab_fallback.reset();
    }

    /// Returns `true` if `s.d_last_target_hc` holds a pending target hidden state.
    #[must_use]
    pub const fn has_pending_hc(&self) -> bool {
        self.has_pending_hc
    }

    /// Saves a single `[1, 8192]` FP16 `target_hc_hidden` slice from `model.ws.x_hc` at `row_idx`.
    pub fn save_last_target_hc(
        &mut self,
        model: &mut LoadedModel,
        row_idx: usize,
    ) -> Result<(), EngineError> {
        let row_bytes = 4 * (self.cfg.hidden_size as usize) * 2;
        let src = model.ws.x_hc.offset_bytes(row_idx * row_bytes);
        let src_slab = model.workspace_arena.slab(src.alloc.slab_idx)?;
        let src_off = src.alloc.offset + src.inner_off;
        let list = model.runtime.compute()?;
        list.copy_d2d_at(
            &mut self.s.d_last_target_hc,
            0,
            src_slab,
            src_off,
            row_bytes,
            None,
            &[],
        )?;
        self.has_pending_hc = true;
        Ok(())
    }

    /// Feeds `toks` (`1..=M`) paired with `target_hc_addr` (`[M, 8192]` FP16) into MTP's 1-layer
    /// QSA KV cache without computing LM head logits.
    pub fn prefill_context(
        &mut self,
        model: &mut LoadedModel,
        toks: &[i32],
        target_hc_addr: u64,
    ) -> Result<(), EngineError> {
        if toks.is_empty() {
            return Ok(());
        }
        let row_bytes = (4 * (self.cfg.hidden_size as usize) * 2) as u64;
        let mut off = 0usize;
        while off < toks.len() {
            let take = (toks.len() - off).min(MTP_MAX_M);
            let hc_addr = target_hc_addr + (off as u64) * row_bytes;
            let _ = self.forward_chunk(model, &toks[off..off + take], hc_addr, false, false)?;
            off += take;
        }
        Ok(())
    }

    /// Feeds the previously saved `d_last_target_hc` paired with `next_tok` into MTP KV (no LM head).
    pub fn feed_pending_hc(
        &mut self,
        model: &mut LoadedModel,
        next_tok: i32,
    ) -> Result<(), EngineError> {
        if !self.has_pending_hc {
            return Ok(());
        }
        let hc_addr = self.s.d_last_target_hc.device_addr();
        let _ = self.forward_chunk(model, &[next_tok], hc_addr, false, false)?;
        self.has_pending_hc = false;
        Ok(())
    }

    /// Drafts 1 token from the saved `d_last_target_hc` paired with `cur_tok`.
    pub(crate) fn draft_from_pending_hc(
        &mut self,
        model: &mut LoadedModel,
        cur_tok: i32,
        pure_greedy: bool,
    ) -> Result<MtpDraftOutput, EngineError> {
        if !self.has_pending_hc {
            return Err(EngineError::Runtime(
                "MTP draft_from_pending_hc called without pending hc".into(),
            ));
        }
        let hc_addr = self.s.d_last_target_hc.device_addr();
        self.has_pending_hc = false;
        self.forward_chunk(model, &[cur_tok], hc_addr, true, !pure_greedy)?
            .ok_or_else(|| {
                EngineError::Runtime("MTP draft_from_pending_hc produced no output".into())
            })
    }

    /// Feeds `toks` (`1..=MTP_MAX_M` committed tokens) paired with `target_hc_addr`
    /// (`[toks.len(), 8192]` FP16, e.g. `model.ws.x_hc.addr` right after `verify_batch_*`) and
    /// drafts 1 token from the last position.
    pub(crate) fn draft_from_verify_hc(
        &mut self,
        model: &mut LoadedModel,
        toks: &[i32],
        target_hc_addr: u64,
        pure_greedy: bool,
    ) -> Result<MtpDraftOutput, EngineError> {
        if toks.is_empty() || toks.len() > MTP_MAX_M {
            return Err(EngineError::Runtime(format!(
                "MTP draft_from_verify_hc invalid len {}",
                toks.len()
            )));
        }
        self.has_pending_hc = false;
        self.forward_chunk(model, toks, target_hc_addr, true, !pure_greedy)?
            .ok_or_else(|| {
                EngineError::Runtime("MTP draft_from_verify_hc produced no output".into())
            })
    }

    /// Runs an autoregressive MTP continuation step (`j >= 1`), feeding the previous draft token
    /// paired with MTP's own last output hidden state (`s.d_x_hc[last_out_row]`).
    pub(crate) fn draft_step_from_self_hc(
        &mut self,
        model: &mut LoadedModel,
        prev_draft_tok: i32,
        pure_greedy: bool,
    ) -> Result<MtpDraftOutput, EngineError> {
        let row_bytes = (4 * (self.cfg.hidden_size as usize) * 2) as u64;
        // Safe to alias `d_x_hc`: `forward_chunk` reads `target_hc_addr` into `d_hc_norm8k`
        // completely on the in-order compute list before `fc_hidden` overwrites `d_x_hc`.
        let self_hc_addr = self.s.d_x_hc.device_addr() + (self.last_out_row as u64) * row_bytes;
        self.forward_chunk(model, &[prev_draft_tok], self_hc_addr, true, !pure_greedy)?
            .ok_or_else(|| {
                EngineError::Runtime("MTP draft_step_from_self_hc produced no output".into())
            })
    }

    /// Executes 1 chunk (`1 <= m <= MTP_MAX_M`) of Qwen4 MTP forward math on `model.runtime`.
    fn forward_chunk(
        &mut self,
        model: &mut LoadedModel,
        toks: &[i32],
        target_hc_addr: u64,
        compute_logits: bool,
        want_topk64: bool,
    ) -> Result<Option<MtpDraftOutput>, EngineError> {
        let m = toks.len();
        debug_assert!((1..=MTP_MAX_M).contains(&m));
        let pos_local = self.kv_len;
        if pos_local + m > self.max_ctx {
            return Err(EngineError::InvalidKvPlan(
                "MTP KV cache capacity exhausted",
            ));
        }
        let m_i32 = m as i32;
        let hidden = self.cfg.hidden_size as usize;
        let hidden_i32 = hidden as i32;
        let eps = self.cfg.rms_norm_eps;
        let vocab_max = self.cfg.vocab_size.saturating_sub(1) as i32;

        // 1. Stage `[m, hidden]` FP16 embeddings from Target's host embed table.
        let raw = model.embed_tokens_f16.as_slice();
        let emb_bytes = hidden * 2;
        let stage = self.s.h_embed_stage.as_bytes_mut();
        for (ti, &tok) in toks.iter().enumerate() {
            let clamped = tok.clamp(0, vocab_max) as usize;
            let src_off = clamped * emb_bytes;
            stage[ti * emb_bytes..(ti + 1) * emb_bytes]
                .copy_from_slice(&raw[src_off..src_off + emb_bytes]);
        }

        let list = model.runtime.compute()?;
        list.copy_h2d(
            &mut self.s.d_embed,
            &self.s.h_embed_stage,
            m * emb_bytes,
            None,
            &[],
        )?;

        // 2. Input fusion `_fuse_residual_linear_shared`:
        //    e = fc_embed(RMSNorm_2048(embed))
        //    h_n = RMSNorm_8192(target_hc_hidden).view(m * 4, 2048)
        //    x_hc = fc_hidden(h_n).view(m, 4, 2048) + e[:, None, :]
        let misc = xedeek_l0::MiscKernels::new(&model.catalog);
        let w4 = xedeek_l0::W4a16Kernels::new(&model.catalog);
        misc.rmsnorm(
            list,
            self.s.d_embed.device_addr(),
            self.w.pre_fc_norm_embed.addr,
            self.s.d_embed_norm.device_addr(),
            m_i32,
            hidden_i32,
            eps,
            None,
            &[],
        )?;
        w4.w4a16_linear(
            list,
            self.s.d_embed_norm.device_addr(),
            self.w.fc_embed_w.addr,
            self.w.fc_embed_s.addr,
            self.s.d_fc_embed_out.device_addr(),
            m_i32,
            hidden_i32,
            hidden_i32,
            None,
            None,
            &[],
        )?;
        misc.rmsnorm(
            list,
            target_hc_addr,
            self.w.pre_fc_norm_hidden.addr,
            self.s.d_hc_norm8k.device_addr(),
            m_i32,
            4 * hidden_i32,
            eps,
            None,
            &[],
        )?;
        w4.w4a16_linear(
            list,
            self.s.d_hc_norm8k.device_addr(),
            self.w.fc_hidden_w.addr,
            self.w.fc_hidden_s.addr,
            self.s.d_x_hc.device_addr(),
            m_i32 * 4,
            hidden_i32,
            hidden_i32,
            None,
            None,
            &[],
        )?;
        hc_block_inject(
            &model.catalog,
            list,
            self.s.d_x_hc.device_addr(),
            self.s.d_fc_embed_out.device_addr(),
            self.w.d_ones_post.addr,
            self.s.d_x_hc.device_addr(),
            hidden_i32,
            m_i32,
            None,
        )?;

        // 3. Layer 0 Attention: DHC4 input mix -> QKV+Gate -> QK-Norm/pRoPE/KVWrite -> GQA -> O -> DHC4 inject.
        run_mtp_dhc_input(
            model,
            &self.w.attn_dhc,
            self.s.d_x_hc.device_addr(),
            model.ws.norm.addr,
            Some(model.ws.hc_post.addr),
            m_i32,
            hidden_i32,
            eps,
        )?;
        let gate_type = self.cfg.attn_gate_type;
        let has_gate = self.w.gate_w.addr != 0 && gate_type != AttnGateType::None;
        let q_dim = self.cfg.q_dim() as i32;
        let qkv_dim = self.cfg.qkv_dim() as i32;
        let n_heads = self.cfg.num_attention_heads as i32;
        let n_kv = self.cfg.num_key_value_heads as i32;
        let list = model.runtime.compute()?;
        let (y1, n1) = if self.w.qsa_gate_concat && has_gate {
            (model.ws.attn_gate.addr, q_dim)
        } else {
            (0, 0)
        };
        xedeek_l0::W4a16Kernels::new(&model.catalog).w4a16_linear_split(
            list,
            model.ws.norm.addr,
            self.w.qkv_w.addr,
            self.w.qkv_s.addr,
            model.ws.qkv.addr,
            qkv_dim,
            y1,
            n1,
            0,
            0,
            m_i32,
            hidden_i32,
            None,
            &[],
        )?;
        if has_gate && !self.w.qsa_gate_concat {
            xedeek_l0::W4a16Kernels::new(&model.catalog).w4a16_linear(
                list,
                model.ws.norm.addr,
                self.w.gate_w.addr,
                self.w.gate_s.addr,
                model.ws.attn_gate.addr,
                m_i32,
                q_dim,
                hidden_i32,
                None,
                None,
                &[],
            )?;
        }
        let attn = xedeek_l0::AttnKernels::new(&model.catalog);
        attn.qknorm_prope_kvwrite(
            list,
            model.ws.qkv.addr,
            self.w.q_norm.opt_addr(),
            self.w.k_norm.opt_addr(),
            model.ws.rope_cos.addr,
            model.ws.rope_sin.addr,
            model.ws.q_rot.addr,
            self.s.kv.k_pages.device_addr(),
            self.s.kv.k_scales.device_addr(),
            self.s.kv.v_pages.device_addr(),
            self.s.kv.v_scales.device_addr(),
            self.s.d_page_table.device_addr(),
            m_i32,
            pos_local as i32,
            None,
            n_heads,
            n_kv,
            eps,
            None,
            &[],
        )?;
        attn.gqa_decode_256_split(
            list,
            model.ws.q_rot.addr,
            has_gate.then_some(model.ws.attn_gate.addr),
            self.s.kv.k_pages.device_addr(),
            self.s.kv.k_scales.device_addr(),
            self.s.kv.v_pages.device_addr(),
            self.s.kv.v_scales.device_addr(),
            self.s.d_page_table.device_addr(),
            model.ws.gqa_split_scratch.addr,
            model.ws.attn_out.addr,
            m_i32,
            pos_local as i32,
            None,
            n_heads,
            n_kv,
            gate_type,
            None,
            None,
            &[],
        )?;
        xedeek_l0::W4a16Kernels::new(&model.catalog).w4a16_linear(
            list,
            model.ws.attn_out.addr,
            self.w.o_w.addr,
            self.w.o_s.addr,
            model.ws.attn_proj.addr,
            m_i32,
            hidden_i32,
            q_dim,
            None,
            None,
            &[],
        )?;
        hc_block_inject(
            &model.catalog,
            list,
            self.s.d_x_hc.device_addr(),
            model.ws.attn_proj.addr,
            model.ws.hc_post.addr,
            self.s.d_x_hc.device_addr(),
            hidden_i32,
            m_i32,
            None,
        )?;
        self.kv_len += m;

        // 4. Layer 0 MLP: DHC4 input mix -> 256E resident MoE + shared_expert -> DHC4 dual inject.
        run_mtp_dhc_input(
            model,
            &self.w.mlp_dhc,
            self.s.d_x_hc.device_addr(),
            model.ws.norm.addr,
            Some(model.ws.hc_post.addr),
            m_i32,
            hidden_i32,
            eps,
        )?;
        self.run_mtp_moe(model, m)?;
        self.last_out_row = m - 1;

        if !compute_logits {
            return Ok(None);
        }

        // 5. Final `mtp.hyper_connection_mixer` + LM head (only on the LAST token `m - 1`).
        //    Uses MTP's fast pruned LM head on the hot in-vocab path, and falls back with 0 B
        //    extra VRAM to Target's resident full-vocab `lm_head` whenever OOV tokens are active.
        let last_hc_addr = self.s.d_x_hc.device_addr() + ((m - 1) * 4 * hidden * 2) as u64;
        run_mtp_dhc_input(
            model,
            &self.w.final_dhc,
            last_hc_addr,
            model.ws.norm.addr,
            None,
            1,
            hidden_i32,
            eps,
        )?;
        let last_tok = toks[m - 1];
        let target_lm_compat =
            model.lm_head.in_features == hidden_i32 && model.lm_head.out_features > 0;
        let lm_mode =
            self.vocab_fallback
                .select_lm_head(&self.w.vocab_map, last_tok, target_lm_compat);
        self.vocab_fallback.record_mode(lm_mode);
        let use_target_full = lm_mode == MtpLmHeadMode::TargetFullVocab;

        let list = model.runtime.compute()?;
        let (logits_addr, active_vocab, map_via_pruned) = if use_target_full {
            model.lm_head.linear_f16(
                &model.catalog,
                list,
                model.ws.norm.addr,
                model.ws.logits_f16.addr,
                1,
            )?;
            (model.ws.logits_f16.addr, model.lm_head.out_features, false)
        } else {
            let pruned_vocab = self.cfg.active_lm_head_vocab as i32;
            xedeek_l0::W4a16Kernels::new(&model.catalog).w4a16_linear(
                list,
                model.ws.norm.addr,
                self.w.lm_head_w.addr,
                self.w.lm_head_s.addr,
                self.s.d_logits_f16.device_addr(),
                1,
                pruned_vocab,
                hidden_i32,
                None,
                None,
                &[],
            )?;
            (
                self.s.d_logits_f16.device_addr(),
                pruned_vocab,
                !self.w.vocab_map.is_empty(),
            )
        };

        if want_topk64 {
            xedeek_l0::MiscKernels::new(&model.catalog).gpu_topk64_logits_f16(
                list,
                logits_addr,
                self.s.d_topk_vals.device_addr(),
                self.s.d_topk_ids.device_addr(),
                1,
                active_vocab,
                None,
                &[],
            )?;
            let n_bytes = GPU_VERIFY_TOPK * 4;
            list.copy_d2h(
                &mut self.s.h_topk_vals,
                &self.s.d_topk_vals,
                n_bytes,
                None,
                &[],
            )?;
            list.copy_d2h(
                &mut self.s.h_topk_ids,
                &self.s.d_topk_ids,
                n_bytes,
                None,
                &[],
            )?;
            list.synchronize()?;
            let mut vals = [0.0f32; GPU_VERIFY_TOPK];
            let mut ids = [0i32; GPU_VERIFY_TOPK];
            for (i, c) in self.s.h_topk_vals.as_bytes()[..n_bytes]
                .as_chunks::<4>()
                .0
                .iter()
                .enumerate()
            {
                vals[i] = f32::from_le_bytes(*c);
            }
            for (i, c) in self.s.h_topk_ids.as_bytes()[..n_bytes]
                .as_chunks::<4>()
                .0
                .iter()
                .enumerate()
            {
                let raw_id = i32::from_le_bytes(*c);
                ids[i] = if map_via_pruned && raw_id >= 0 {
                    self.w
                        .vocab_map
                        .get(raw_id as usize)
                        .copied()
                        .unwrap_or(raw_id)
                } else {
                    raw_id
                };
            }
            Ok(Some(MtpDraftOutput::TopK64(Box::new((vals, ids)))))
        } else {
            if use_target_full {
                if active_vocab >= 32_768
                    && (active_vocab % 64) == 0
                    && logits_addr.is_multiple_of(64)
                {
                    xedeek_l0::MiscKernels::new(&model.catalog).gpu_argmax_f16_2stage(
                        list,
                        logits_addr,
                        self.s.d_argmax_out.device_addr(),
                        None,
                        model.ws.argmax_vals.addr,
                        model.ws.argmax_idxs.addr,
                        1,
                        active_vocab,
                        None,
                        &[],
                    )?;
                } else {
                    xedeek_l0::MiscKernels::new(&model.catalog).gpu_argmax_f16_single(
                        list,
                        logits_addr,
                        self.s.d_argmax_out.device_addr(),
                        None,
                        1,
                        active_vocab,
                        None,
                        &[],
                    )?;
                }
            } else {
                xedeek_l0::MiscKernels::new(&model.catalog).gpu_argmax_f16_2stage(
                    list,
                    logits_addr,
                    self.s.d_argmax_out.device_addr(),
                    self.w.d_vocab_map.opt_addr(),
                    self.s.d_argmax_vals.device_addr(),
                    self.s.d_argmax_idxs.device_addr(),
                    1,
                    active_vocab,
                    None,
                    &[],
                )?;
            }
            list.copy_d2h(&mut self.s.h_argmax_out, &self.s.d_argmax_out, 4, None, &[])?;
            list.synchronize()?;
            let raw = self.s.h_argmax_out.as_bytes();
            let tok = i32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]);
            Ok(Some(MtpDraftOutput::Greedy(tok)))
        }
    }

    fn launch_mtp_shared_expert(
        &self,
        model: &mut LoadedModel,
        m: i32,
        hidden: i32,
    ) -> Result<(), EngineError> {
        if self.w.shared_gu_w.addr == 0 {
            return Ok(());
        }
        let sh_inter = self.cfg.shared_inter.max(128) as i32;
        let list = model.runtime.compute()?;
        fused_w4a16_gate_up_silu(
            &model.catalog,
            list,
            model.ws.norm.addr,
            self.w.shared_gu_w.addr,
            self.w.shared_gu_s.addr,
            model.ws.shared_mid.addr,
            m,
            sh_inter,
            hidden,
        )?;
        xedeek_l0::W4a16Kernels::new(&model.catalog).w4a16_linear(
            list,
            model.ws.shared_mid.addr,
            self.w.shared_dn_w.addr,
            self.w.shared_dn_s.addr,
            model.ws.shared_out.addr,
            m,
            hidden,
            sh_inter,
            None,
            None,
            &[],
        )?;
        Ok(())
    }

    fn run_mtp_moe_cpu_offload(
        &mut self,
        model: &mut LoadedModel,
        m: usize,
        hidden: i32,
        inter: i32,
        top_k: i32,
        num_e: i32,
        has_shared: bool,
        mlp_post: u64,
    ) -> Result<(), EngineError> {
        let hidden_u = hidden as usize;
        let inter_u = inter as usize;
        let top_k_u = top_k as usize;
        let act_bytes = m * hidden_u * 2;
        {
            let list = model.runtime.compute()?;
            let ev_route = &model.ev_route;
            ev_route.reset()?;
            if m == 1 {
                moe_router_512_topk(
                    &model.catalog,
                    list,
                    model.ws.norm.addr,
                    self.w.router_w.addr,
                    self.w.router_bias.opt_addr(),
                    model.ws.router_logits.addr,
                    model.ws.routed_pack.addr,
                    model
                        .ws
                        .routed_pack
                        .offset_bytes(MAX_ROUTED_EXPERTS_CAP * 4)
                        .addr,
                    Some(
                        model
                            .ws
                            .routed_pack
                            .offset_bytes(MAX_ROUTED_EXPERTS_CAP * 8)
                            .addr,
                    ),
                    num_e,
                    hidden,
                    top_k,
                    self.cfg.router_use_sigmoid,
                    self.cfg.norm_topk_prob,
                    self.cfg.route_scale,
                    1.0,
                    top_k,
                    self.w.shared_gate_w.opt_addr(),
                    Some(mlp_post),
                    has_shared.then_some(model.ws.shared_hc_post.addr),
                    1,
                    false,
                )?;
                model.ws.norm.copy_d2h(
                    &model.workspace_arena,
                    list,
                    &mut model.h_x_norm,
                    0,
                    act_bytes,
                    None,
                    &[],
                )?;
                model.ws.routed_pack.copy_d2h(
                    &model.workspace_arena,
                    list,
                    &mut model.h_routed_pack,
                    0,
                    std::mem::size_of::<RoutedPack>(),
                    Some(ev_route),
                    &[],
                )?;
            } else {
                let pack_addr = self.s.d_batch_routed_pack.device_addr();
                let wts_addr = pack_addr + BATCH_ROUTED_WTS_OFF as u64;
                let keff_addr = pack_addr + BATCH_ROUTED_KEFF_OFF as u64;
                moe_router_512_topk(
                    &model.catalog,
                    list,
                    model.ws.norm.addr,
                    self.w.router_w.addr,
                    self.w.router_bias.opt_addr(),
                    model.ws.router_logits.addr,
                    pack_addr,
                    wts_addr,
                    Some(keff_addr),
                    num_e,
                    hidden,
                    top_k,
                    self.cfg.router_use_sigmoid,
                    self.cfg.norm_topk_prob,
                    self.cfg.route_scale,
                    1.0,
                    top_k,
                    self.w.shared_gate_w.opt_addr(),
                    Some(mlp_post),
                    has_shared.then_some(model.ws.shared_hc_post.addr),
                    m as i32,
                    false,
                )?;
                model.ws.norm.copy_d2h(
                    &model.workspace_arena,
                    list,
                    &mut model.h_x_norm,
                    0,
                    act_bytes,
                    None,
                    &[],
                )?;
                list.copy_d2h(
                    &mut self.s.h_batch_routed_pack,
                    &self.s.d_batch_routed_pack,
                    SIZEOF_BATCH_ROUTED_PACK,
                    Some(ev_route),
                    &[],
                )?;
            }
        }
        // Overlap GPU shared_expert with the host route wait + CPU routed expert evaluation.
        self.launch_mtp_shared_expert(model, m as i32, hidden)?;
        model
            .ev_route
            .wait_bounded_spin_us(xedeek_l0::event::ROUTE_SPIN_BUDGET_US)?;

        let x_u16: &[u16] = bytemuck::cast_slice(&model.h_x_norm.as_bytes()[..act_bytes]);
        let y_u16: &mut [u16] =
            bytemuck::cast_slice_mut(&mut model.h_y_cpu.as_bytes_mut()[..act_bytes]);
        if m == 1 {
            let rp: RoutedPack = *bytemuck::from_bytes(
                &model.h_routed_pack.as_bytes()[..std::mem::size_of::<RoutedPack>()],
            );
            let k_eff = (rp.k_eff.max(0) as usize)
                .min(top_k_u)
                .min(MAX_ROUTED_EXPERTS_CAP);
            let mut views: Vec<CpuExpertView<'_>> = Vec::with_capacity(k_eff);
            let mut wts = Vec::with_capacity(k_eff);
            for (&eid, &wt) in rp.ids[..k_eff].iter().zip(rp.wts[..k_eff].iter()) {
                if eid >= 0 && eid < num_e {
                    views.push(self.w.experts.cpu_view(eid as usize)?);
                    wts.push(wt);
                }
            }
            if views.is_empty() {
                y_u16.fill(0);
            } else {
                model.cpu_engine.eval_cold_experts_f16(
                    self.w.gu_fmt,
                    self.w.dn_fmt,
                    x_u16,
                    &views,
                    &wts,
                    hidden_u,
                    inter_u,
                    y_u16,
                )?;
            }
        } else {
            let rp = self.s.h_batch_routed_pack.as_bytes();
            let ids_all: &[i32] = bytemuck::cast_slice(&rp[..BATCH_ROUTED_WTS_OFF]);
            let wts_all: &[f32] =
                bytemuck::cast_slice(&rp[BATCH_ROUTED_WTS_OFF..BATCH_ROUTED_KEFF_OFF]);
            let keff_all: &[i32] =
                bytemuck::cast_slice(&rp[BATCH_ROUTED_KEFF_OFF..SIZEOF_BATCH_ROUTED_PACK]);
            let mut group_eids: Vec<usize> = Vec::with_capacity(m * top_k_u);
            let mut groups: Vec<CpuExpertBatchGroup<'_>> = Vec::with_capacity(m * top_k_u);
            for (tok, &keff_raw) in keff_all.iter().enumerate().take(m) {
                let k_eff = (keff_raw.max(0) as usize)
                    .min(top_k_u)
                    .min(MAX_ROUTED_EXPERTS_CAP);
                let base = tok * top_k_u;
                for k in 0..k_eff {
                    let eid = ids_all[base + k];
                    if eid < 0 || eid >= num_e {
                        continue;
                    }
                    let eu = eid as usize;
                    let wt = wts_all[base + k];
                    if let Some(pos) = group_eids.iter().position(|&e| e == eu) {
                        let g = &mut groups[pos];
                        if g.num_tokens < 8 {
                            g.token_indices[g.num_tokens] = tok;
                            g.route_weights[g.num_tokens] = wt;
                            g.num_tokens += 1;
                        }
                    } else {
                        let mut token_indices = [0usize; 8];
                        let mut route_weights = [0.0f32; 8];
                        token_indices[0] = tok;
                        route_weights[0] = wt;
                        group_eids.push(eu);
                        groups.push(CpuExpertBatchGroup {
                            expert: self.w.experts.cpu_view(eu)?,
                            num_tokens: 1,
                            token_indices,
                            route_weights,
                        });
                    }
                }
            }
            if groups.is_empty() {
                y_u16.fill(0);
            } else {
                model.cpu_engine.eval_cold_experts_batch_f16(
                    self.w.gu_fmt,
                    self.w.dn_fmt,
                    x_u16,
                    m,
                    &groups,
                    hidden_u,
                    inter_u,
                    y_u16,
                )?;
            }
        }

        let list = model.runtime.compute()?;
        model.ws.moe_out.copy_h2d(
            &mut model.workspace_arena,
            list,
            &model.h_y_cpu,
            0,
            act_bytes,
            None,
            &[],
        )?;
        Ok(())
    }

    fn run_mtp_moe(&mut self, model: &mut LoadedModel, m: usize) -> Result<(), EngineError> {
        let hidden = self.cfg.hidden_size as i32;
        let inter = self.cfg.moe_intermediate_size as i32;
        let top_k = self.cfg.num_experts_per_tok as i32;
        let num_e = self.cfg.num_experts as i32;
        let has_shared = self.w.shared_gu_w.addr != 0;
        let has_sh_gate = self.w.shared_gate_w.addr != 0;
        let mlp_post = model.ws.hc_post.addr;

        if let MtpRoutedExperts::GpuResident {
            hot_gu_qw,
            hot_gu_sc,
            hot_dn_qw,
            hot_dn_sc,
            d_slot_table,
        } = self.w.experts
        {
            if m == 1 {
                let hot_slots = model.ws.hot_pack.addr;
                let hot_wts = model
                    .ws
                    .hot_pack
                    .offset_bytes(MAX_ROUTED_EXPERTS_CAP * 4)
                    .addr;
                {
                    let list = model.runtime.compute()?;
                    moe_router_512_topk_with_hot_pack(
                        &model.catalog,
                        list,
                        model.ws.norm.addr,
                        self.w.router_w.addr,
                        self.w.router_bias.opt_addr(),
                        model.ws.router_logits.addr,
                        model.ws.routed_pack.addr,
                        model
                            .ws
                            .routed_pack
                            .offset_bytes(MAX_ROUTED_EXPERTS_CAP * 4)
                            .addr,
                        Some(
                            model
                                .ws
                                .routed_pack
                                .offset_bytes(MAX_ROUTED_EXPERTS_CAP * 8)
                                .addr,
                        ),
                        num_e,
                        hidden,
                        top_k,
                        self.cfg.router_use_sigmoid,
                        self.cfg.norm_topk_prob,
                        self.cfg.route_scale,
                        1.0,
                        top_k,
                        self.w.shared_gate_w.opt_addr(),
                        Some(mlp_post),
                        has_shared.then_some(model.ws.shared_hc_post.addr),
                        1,
                        false,
                        Some(d_slot_table.addr),
                        Some(hot_slots),
                        Some(hot_wts),
                        None,
                    )?;
                }
                self.launch_mtp_shared_expert(model, 1, hidden)?;
                let list = model.runtime.compute()?;
                match self.w.gu_fmt {
                    MoeWeightFormat::W3A16G64 => xedeek_l0::MoeKernels::new(&model.catalog)
                        .moe_w3a16_gate_up_swiglu(
                            list,
                            model.ws.norm.addr,
                            hot_gu_qw.addr,
                            hot_gu_sc.addr,
                            hot_slots,
                            model.ws.moe_mid.addr,
                            top_k,
                            inter,
                            hidden,
                            self.cfg.swiglu_gate_cap,
                            self.cfg.swiglu_up_cap,
                            0,
                            None,
                            &[],
                        )?,
                    MoeWeightFormat::W4A16G128 => moe_w4a16_gate_up_swiglu(
                        &model.catalog,
                        list,
                        model.ws.norm.addr,
                        hot_gu_qw.addr,
                        hot_gu_sc.addr,
                        hot_slots,
                        model.ws.moe_mid.addr,
                        top_k,
                        inter,
                        hidden,
                        self.cfg.swiglu_gate_cap,
                        self.cfg.swiglu_up_cap,
                        0,
                    )?,
                }
                match self.w.dn_fmt {
                    MoeWeightFormat::W3A16G64 => moe_w3a16_down_accum(
                        &model.catalog,
                        list,
                        model.ws.moe_mid.addr,
                        hot_dn_qw.addr,
                        hot_dn_sc.addr,
                        hot_slots,
                        hot_wts,
                        model.ws.moe_out.addr,
                        top_k,
                        hidden,
                        inter,
                        None,
                        0,
                    )?,
                    MoeWeightFormat::W4A16G128 => xedeek_l0::MoeKernels::new(&model.catalog)
                        .moe_w4a16_down_accum(
                            list,
                            model.ws.moe_mid.addr,
                            hot_dn_qw.addr,
                            hot_dn_sc.addr,
                            hot_slots,
                            hot_wts,
                            model.ws.moe_out.addr,
                            top_k,
                            hidden,
                            inter,
                            None,
                            0,
                            None,
                            &[],
                        )?,
                }
            } else {
                let pack_addr = self.s.d_batch_routed_pack.device_addr();
                let wts_addr = pack_addr + BATCH_ROUTED_WTS_OFF as u64;
                let keff_addr = pack_addr + BATCH_ROUTED_KEFF_OFF as u64;
                {
                    let list = model.runtime.compute()?;
                    moe_router_512_topk(
                        &model.catalog,
                        list,
                        model.ws.norm.addr,
                        self.w.router_w.addr,
                        self.w.router_bias.opt_addr(),
                        model.ws.router_logits.addr,
                        pack_addr,
                        wts_addr,
                        Some(keff_addr),
                        num_e,
                        hidden,
                        top_k,
                        self.cfg.router_use_sigmoid,
                        self.cfg.norm_topk_prob,
                        self.cfg.route_scale,
                        1.0,
                        top_k,
                        self.w.shared_gate_w.opt_addr(),
                        Some(mlp_post),
                        has_shared.then_some(model.ws.shared_hc_post.addr),
                        m as i32,
                        false,
                    )?;
                }
                self.launch_mtp_shared_expert(model, m as i32, hidden)?;
                let dm = self.s.d_batch_meta.device_addr();
                let n_grp = (m as i32) * top_k;
                let list = model.runtime.compute()?;
                moe_build_batch_hot_meta_dev(
                    &model.catalog,
                    list,
                    pack_addr,
                    wts_addr,
                    Some(keff_addr),
                    d_slot_table.addr,
                    dm,
                    m as i32,
                    top_k,
                )?;
                moe_gate_up_swiglu_grouped(
                    &model.catalog,
                    list,
                    self.w.gu_fmt == MoeWeightFormat::W3A16G64,
                    model.ws.norm.addr,
                    hot_gu_qw.addr,
                    hot_gu_sc.addr,
                    dm + DEV_HOT_META_GROUP_SLOTS_OFF as u64,
                    dm + DEV_HOT_META_GROUP_CNT_OFF as u64,
                    dm + DEV_HOT_META_GROUP_TOKS_OFF as u64,
                    dm + DEV_HOT_META_GROUP_PAIRS_OFF as u64,
                    model.ws.moe_mid.addr,
                    n_grp,
                    inter,
                    hidden,
                    self.cfg.swiglu_gate_cap,
                    self.cfg.swiglu_up_cap,
                )?;
                moe_down_grouped_accum(
                    &model.catalog,
                    list,
                    self.w.dn_fmt == MoeWeightFormat::W3A16G64,
                    model.ws.moe_mid.addr,
                    hot_dn_qw.addr,
                    hot_dn_sc.addr,
                    dm + DEV_HOT_META_GROUP_SLOTS_OFF as u64,
                    dm + DEV_HOT_META_GROUP_CNT_OFF as u64,
                    dm + DEV_HOT_META_GROUP_PAIRS_OFF as u64,
                    dm + DEV_HOT_META_GROUP_WTS_OFF as u64,
                    dm + DEV_HOT_META_TOK_CNT_OFF as u64,
                    dm + DEV_HOT_META_TOK_PAIRS_OFF as u64,
                    model.ws.moe_pair_out.addr,
                    model.ws.moe_out.addr,
                    m as i32,
                    top_k,
                    n_grp,
                    hidden,
                    inter,
                    None,
                )?;
            }
        } else {
            self.run_mtp_moe_cpu_offload(
                model, m, hidden, inter, top_k, num_e, has_shared, mlp_post,
            )?;
        }

        let list = model.runtime.compute()?;
        let sh_post = has_shared.then_some(if has_sh_gate {
            model.ws.shared_hc_post.addr
        } else {
            mlp_post
        });
        if has_shared {
            hc_dual_block_inject_with_residual(
                &model.catalog,
                list,
                self.s.d_x_hc.device_addr(),
                model.ws.moe_out.addr,
                mlp_post,
                Some(model.ws.shared_out.addr),
                sh_post,
                self.s.d_x_hc.device_addr(),
                hidden,
                m as i32,
                None,
            )?;
        } else {
            hc_block_inject(
                &model.catalog,
                list,
                self.s.d_x_hc.device_addr(),
                model.ws.moe_out.addr,
                mlp_post,
                self.s.d_x_hc.device_addr(),
                hidden,
                m as i32,
                None,
            )?;
        }
        Ok(())
    }
}

fn run_mtp_dhc_input(
    model: &mut LoadedModel,
    dhc: &DynamicHcDeviceWeights,
    x_hc_addr: u64,
    out_mixed_addr: u64,
    out_post: Option<u64>,
    m: i32,
    hidden: i32,
    eps: f32,
) -> Result<(), EngineError> {
    let list = model.runtime.compute()?;
    let ws = &model.ws;
    if dhc.supports_fused_2k(hidden, m) {
        return dhc
            .fused_2k(
                &model.catalog,
                list,
                x_hc_addr,
                ws.hc_normed.addr,
                ws.hc_mid_pad.addr,
                out_mixed_addr,
                out_post,
                hidden,
                eps,
                m,
            )
            .map_err(EngineError::from);
    }
    let x_hc_slice = DevSlice {
        addr: x_hc_addr,
        ..DevSlice::null()
    };
    let out_slice = DevSlice {
        addr: out_mixed_addr,
        ..DevSlice::null()
    };
    crate::flash_next::runtime_ops::run_dynamic_hc_input(
        model, dhc, x_hc_slice, out_slice, out_post, m,
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn oov_vocab_fallback_uses_pruned_in_vocab_and_switches_to_target_on_oov() {
        let vocab_map = vec![10, 20, 30, 40];
        let mut fb = MtpVocabFallback::new();

        // Hot in-vocab path uses MTP's fast pruned LM head.
        assert_eq!(
            fb.select_lm_head(&vocab_map, 20, true),
            MtpLmHeadMode::Pruned
        );

        // Direct OOV seed token immediately switches to Target's resident full-vocab LM head.
        assert_eq!(
            fb.select_lm_head(&vocab_map, 999, true),
            MtpLmHeadMode::TargetFullVocab
        );
        fb.record_mode(MtpLmHeadMode::TargetFullVocab);
        assert_eq!(fb.full_vocab_steps(), 1);

        // Observing a Target-committed OOV token arms fallback for MTP_OOV_FALLBACK_ROUNDS rounds
        // even when the next seed token happens to be in-vocab, then decays cleanly back to Pruned.
        fb.observe_target_tokens(&vocab_map, &[20, 12345]);
        assert_eq!(
            fb.select_lm_head(&vocab_map, 20, true),
            MtpLmHeadMode::TargetFullVocab
        );
        fb.observe_target_tokens(&vocab_map, &[10]);
        fb.observe_target_tokens(&vocab_map, &[20]);
        fb.observe_target_tokens(&vocab_map, &[30]);
        assert_eq!(
            fb.select_lm_head(&vocab_map, 30, true),
            MtpLmHeadMode::TargetFullVocab
        );
        fb.observe_target_tokens(&vocab_map, &[40]);
        assert_eq!(
            fb.select_lm_head(&vocab_map, 40, true),
            MtpLmHeadMode::Pruned
        );

        // Unpruned MTP (empty vocab_map) or incompatible Target LM head stays on Pruned path.
        assert_eq!(fb.select_lm_head(&[], 999, true), MtpLmHeadMode::Pruned);
        assert_eq!(
            fb.select_lm_head(&vocab_map, 999, false),
            MtpLmHeadMode::Pruned
        );
    }
}
