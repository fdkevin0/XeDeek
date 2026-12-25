//! Runtime execution for native Qwen4 MTP (`NEXTN`) speculative drafting (`k=1..=3`).

use std::path::Path;

use bytemuck::cast_slice;
use xedeek_core::ModelConfig;
use xedeek_l0::{
    AttnGateType, DeviceArena, Dflash2Kernels, Dflash2TopkCandidatesArgs, ImmediateList,
    KernelCatalog, MiscKernels, TypedResidual, W4a16Kernels,
};

use crate::causal_target::cpu_moe_fmt_to_expert_quant;

use crate::dflash2::loader::DFLASH2_TOPK;
use crate::flash_next::model_types::{DevSlice, DynamicHcDeviceWeights, LoadedModel};
use crate::flash_next::runtime_ops::run_dynamic_hc_input;
use crate::moe::{
    build_batch_hot_meta_dev, dispatch_grouped_moe_pair, dispatch_m1_moe_pair,
    dispatch_router_512_topk, eval_and_upload_cold_dev, ColdBatchRoutes, ColdEvalWork, ColdMoeSpec,
    ColdUploadBufs, GroupedMoeDispatch, GroupedMoeIo, HotExpertAddrs, M1MoeDispatch, MoeActivation,
    Router512Dispatch, Router512Mode, BATCH_ROUTED_KEFF_OFF, BATCH_ROUTED_WTS_OFF, GPU_VERIFY_TOPK,
    MAX_ROUTED_EXPERTS_CAP, SIZEOF_BATCH_ROUTED_PACK,
};
use crate::EngineError;

use super::mtp_loader::{
    load_mtp_hf_dir, MtpDeviceWeights, MtpRoutedExperts, MtpScratch, MTP_MAX_M,
};

/// Owning source of `[m, 4 * hidden]` FP16 target HC hidden states for MTP input fusion.
#[derive(Clone, Copy)]
enum MtpTargetHcSrc {
    ModelWs(DevSlice),
    Pending,
    SelfRow(usize),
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
        xedeek_hf::precision::require_w4_draft(model.weight_precision)?;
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

    /// Feeds `toks` paired with `hc` (from `model.workspace_arena`) into MTP's 1-layer QSA KV cache (no LM head).
    pub fn prefill_context(
        &mut self,
        model: &mut LoadedModel,
        toks: &[i32],
        hc: DevSlice,
    ) -> Result<(), EngineError> {
        let row_b = 4 * (self.cfg.hidden_size as usize) * 2;
        for (i, chunk) in toks.chunks(MTP_MAX_M).enumerate() {
            let slice = hc.offset_bytes(i * MTP_MAX_M * row_b);
            let _ = self.forward_chunk(model, chunk, MtpTargetHcSrc::ModelWs(slice), None)?;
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
            let _ = self.forward_chunk(model, &[next_tok], MtpTargetHcSrc::Pending, None)?;
            self.has_pending_hc = false;
        }
        Ok(())
    }

    fn forward_draft(
        &mut self,
        m: &mut LoadedModel,
        toks: &[i32],
        hc: MtpTargetHcSrc,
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
        self.has_pending_hc = false;
        self.forward_draft(m, &[tok], MtpTargetHcSrc::Pending, readout)
    }

    pub(crate) fn draft_from_verify_hc(
        &mut self,
        m: &mut LoadedModel,
        toks: &[i32],
        hc: DevSlice,
        readout: MtpReadoutMode,
    ) -> Result<MtpDraftOutput, EngineError> {
        if toks.is_empty() || toks.len() > MTP_MAX_M {
            let n = toks.len();
            return Err(EngineError::Runtime(format!(
                "MTP verify_hc invalid len {n}"
            )));
        }
        self.has_pending_hc = false;
        self.forward_draft(m, toks, MtpTargetHcSrc::ModelWs(hc), readout)
    }

    pub(crate) fn draft_step_from_self_hc(
        &mut self,
        m: &mut LoadedModel,
        prev_tok: i32,
        readout: MtpReadoutMode,
    ) -> Result<MtpDraftOutput, EngineError> {
        // Safe to alias `d_x_hc`: `forward_chunk` writes into `d_hc_norm8k` before overwriting `d_x_hc`.
        self.forward_draft(
            m,
            &[prev_tok],
            MtpTargetHcSrc::SelfRow(self.last_out_row),
            readout,
        )
    }

    fn embed_and_fuse_chunk_input(
        &mut self,
        model: &mut LoadedModel,
        toks: &[i32],
        target_hc: MtpTargetHcSrc,
    ) -> Result<(), EngineError> {
        let m = toks.len();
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
        let d_fc_e = self.s.d_fc_embed_out.device_addr();
        let cat = &model.catalog;
        let list = model.runtime.compute()?;
        let w = &self.w;
        let ev = &[];
        let (de, he) = (&mut self.s.d_embed, &self.s.h_embed_stage);
        list.copy_h2d(de, he, m * emb_b, None, ev)?;
        let misc = MiscKernels::new(cat);
        let h_u = self.cfg.hidden_size as usize;
        let emb_ref = self.s.d_embed.typed_subslice_ref::<u16>(0, m * h_u)?;
        let emb_nw = w
            .pre_fc_norm_embed
            .as_typed_ref::<f32>(&w.weight_arena, h_u)?;
        let emb_out = self.s.d_embed_norm.typed_subslice_mut::<u16>(0, m * h_u)?;
        misc.rmsnorm(list, emb_ref, emb_nw, emb_out, mi, hi, eps, None, ev)?;
        {
            let x = self
                .s
                .d_embed_norm
                .typed_subslice_ref::<u16>(0, m * (w.fc_embed.in_features as usize))?;
            let out = self
                .s
                .d_fc_embed_out
                .typed_subslice_mut::<u16>(0, m * (w.fc_embed.out_features as usize))?;
            w.fc_embed.borrow(&w.weight_arena)?.dispatch(
                cat,
                list,
                x,
                out,
                TypedResidual::None,
                mi,
            )?;
        }
        let hc_elems = m * 4 * h_u;
        let hc_ref = match target_hc {
            MtpTargetHcSrc::ModelWs(sl) => {
                sl.as_typed_ref::<u16>(&model.workspace_arena, hc_elems)?
            }
            MtpTargetHcSrc::Pending => self
                .s
                .d_last_target_hc
                .typed_subslice_ref::<u16>(0, hc_elems)?,
            MtpTargetHcSrc::SelfRow(row) => self
                .s
                .d_x_hc
                .typed_subslice_ref::<u16>(row * 4 * emb_b, hc_elems)?,
        };
        let hc_nw = w
            .pre_fc_norm_hidden
            .as_typed_ref::<f32>(&w.weight_arena, 4 * h_u)?;
        let hc_out = self.s.d_hc_norm8k.typed_subslice_mut::<u16>(0, hc_elems)?;
        misc.rmsnorm(list, hc_ref, hc_nw, hc_out, mi, 4 * hi, eps, None, ev)?;
        {
            let rows = m * 4;
            let x = self
                .s
                .d_hc_norm8k
                .typed_subslice_ref::<u16>(0, rows * (w.fc_hidden.in_features as usize))?;
            let out = self
                .s
                .d_x_hc
                .typed_subslice_mut::<u16>(0, rows * (w.fc_hidden.out_features as usize))?;
            w.fc_hidden.borrow(&w.weight_arena)?.dispatch(
                cat,
                list,
                x,
                out,
                TypedResidual::None,
                mi * 4,
            )?;
        }
        hc_inj(cat, list, x_hc, d_fc_e, w.d_ones_post.addr, hi, mi)?;
        Ok(())
    }

    fn run_mtp_qkv_proj(
        &self,
        model: &mut LoadedModel,
        norm: DevSlice,
        mi: i32,
        has_gate: bool,
    ) -> Result<(), EngineError> {
        let (hi, q_dim, qkv_dim) = (
            self.cfg.hidden_size as i32,
            self.cfg.q_dim() as i32,
            self.cfg.qkv_dim() as i32,
        );
        let (cat, ws, list, w) = (&model.catalog, model.ws, model.runtime.compute()?, &self.w);
        let (y1, n1) = if w.qsa_gate_concat && has_gate {
            (ws.attn_gate.addr, q_dim)
        } else {
            (0, 0)
        };
        let w4 = xedeek_l0::W4a16Kernels::new(cat);
        w4.w4a16_linear_split(
            list,
            &xedeek_l0::W4a16LinearSplitArgs {
                x: norm.addr,
                qweight: w.qkv_w.addr,
                scales: w.qkv_s.addr,
                y0: ws.qkv.addr,
                n0: qkv_dim,
                y1,
                n1,
                y2: 0,
                n2: 0,
                m: mi,
                k: hi,
            },
            None,
            &[],
        )?;
        if has_gate && !w.qsa_gate_concat {
            w.gate.linear_f16(
                cat,
                list,
                &w.weight_arena,
                &mut model.workspace_arena,
                (norm, ws.attn_gate),
                mi,
            )?;
        }
        Ok(())
    }

    fn run_mtp_attention_block(
        &mut self,
        model: &mut LoadedModel,
        m: usize,
        pos_local: usize,
    ) -> Result<(), EngineError> {
        let mi = m as i32;
        let hi = self.cfg.hidden_size as i32;
        let eps = self.cfg.rms_norm_eps;
        let x_hc = self.s.d_x_hc.device_addr();
        let norm_slice = model.ws.norm;
        dhc_input(
            model,
            &self.w.attn_dhc,
            &self.w.weight_arena,
            x_hc,
            norm_slice.addr,
            Some(model.ws.hc_post.addr),
            mi,
        )?;
        let gt = self.cfg.attn_gate_type;
        let has_gate = self.w.gate.w.addr != 0 && gt != AttnGateType::None;
        self.run_mtp_qkv_proj(model, norm_slice, mi, has_gate)?;

        let nh = self.cfg.num_attention_heads as i32;
        let nkv = self.cfg.num_key_value_heads as i32;
        let (cat, ws, list, w) = (&model.catalog, model.ws, model.runtime.compute()?, &self.w);
        let ev = &[];
        let (qkv, qr) = (ws.qkv.addr, ws.q_rot.addr);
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
            &xedeek_l0::QknormPropeKvwriteParams {
                qkv,
                q_norm: w.q_norm.opt_addr().unwrap_or(0),
                k_norm: w.k_norm.opt_addr().unwrap_or(0),
                rope_cos: ws.rope_cos.addr,
                rope_sin: ws.rope_sin.addr,
                q_out: qr,
                k_pages: kv.k_pages,
                k_scales: kv.k_scales,
                v_pages: kv.v_pages,
                v_scales: kv.v_scales,
                page_table: kv.page_table,
                pos_start_imm: pl,
                n_heads: nh,
                n_kv_heads: nkv,
                eps,
                ..Default::default()
            },
            mi,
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
        w.o_proj.linear_f16(
            cat,
            list,
            &w.weight_arena,
            &mut model.workspace_arena,
            (ws.attn_out, ws.attn_proj),
            mi,
        )?;
        hc_inj(cat, list, x_hc, ws.attn_proj.addr, ws.hc_post.addr, hi, mi)?;
        Ok(())
    }

    fn forward_chunk(
        &mut self,
        model: &mut LoadedModel,
        toks: &[i32],
        target_hc: MtpTargetHcSrc,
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
        let emb_b = (self.cfg.hidden_size as usize) * 2;
        let x_hc = self.s.d_x_hc.device_addr();
        let norm = model.ws.norm.addr;
        let post = Some(model.ws.hc_post.addr);

        self.embed_and_fuse_chunk_input(model, toks, target_hc)?;
        self.run_mtp_attention_block(model, m, pos_local)?;
        self.kv_len += m;

        dhc_input(
            model,
            &self.w.mlp_dhc,
            &self.w.weight_arena,
            x_hc,
            norm,
            post,
            mi,
        )?;
        self.run_mtp_moe(model, m)?;
        self.last_out_row = m - 1;
        let Some(readout) = readout else {
            // Ensure async H2D from `h_embed_stage` / `h_y_cpu` completes before the next prefill subchunk rewrites them.
            model.runtime.compute()?.synchronize()?;
            return Ok(None);
        };

        let last_hc = x_hc + ((m - 1) * 4 * emb_b) as u64;
        dhc_input(
            model,
            &self.w.final_dhc,
            &self.w.weight_arena,
            last_hc,
            norm,
            None,
            1,
        )?;
        self.run_mtp_lm_head(model, toks[m - 1], readout).map(Some)
    }

    fn dispatch_mtp_lm_linear(
        &mut self,
        model: &mut LoadedModel,
        full: bool,
    ) -> Result<(u64, i32), EngineError> {
        let cat = &model.catalog;
        let ws = model.ws;
        let list = model.runtime.compute()?;
        if full {
            let lm = model.lm_head;
            lm.linear_f16(
                cat,
                list,
                &model.weight_arena,
                &mut model.workspace_arena,
                (ws.norm, ws.logits_f16),
                1,
            )?;
            Ok((ws.logits_f16.addr, lm.out_features))
        } else {
            let lm = self.w.lm_head;
            let x = ws
                .norm
                .as_typed_ref::<u16>(&model.workspace_arena, lm.in_features as usize)?;
            let out = self
                .s
                .d_logits_f16
                .typed_subslice_mut::<u16>(0, lm.out_features as usize)?;
            let logits_addr = out.device_addr();
            lm.borrow(&self.w.weight_arena)?
                .dispatch(cat, list, x, out, TypedResidual::None, 1)?;
            Ok((logits_addr, lm.out_features))
        }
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
        let map_p = !full && !self.w.vocab_map.is_empty();
        let (logits, vocab) = self.dispatch_mtp_lm_linear(model, full)?;

        let cat = &model.catalog;
        let ws = model.ws;
        let list = model.runtime.compute()?;
        match readout {
            MtpReadoutMode::GreedyWithProb => {
                // Use the 32-WG 2-stage Top-16 kernel (with on-GPU vocab mapping) instead of the
                // 1-WG Top-64 kernel to eliminate single-Xe-core tail latency on `m = 1` drafts.
                let vm = (!full).then(|| self.w.d_vocab_map.opt_addr()).flatten();
                Dflash2Kernels::new(cat).dflash2_topk_candidates(
                    list,
                    &Dflash2TopkCandidatesArgs {
                        is_f16: true,
                        logits,
                        out_vals: self.s.d_topk_vals.device_addr(),
                        out_ids: self.s.d_topk_ids.device_addr(),
                        draft_vocab_map: vm,
                        scratch_vals: self.s.d_topk16_scratch_vals.device_addr(),
                        scratch_ids: self.s.d_topk16_scratch_ids.device_addr(),
                        block_size: 1,
                        vocab,
                    },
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
            MtpReadoutMode::TopK64 => self.readout_mtp_topk64(cat, list, logits, vocab, map_p),
            MtpReadoutMode::GreedyArgmax => {
                let v_u = vocab as usize;
                let logits_buf = if full {
                    ws.logits_f16
                        .as_typed_ref::<u16>(&model.workspace_arena, v_u)?
                } else {
                    self.s.d_logits_f16.typed_subslice_ref::<u16>(0, v_u)?
                };
                let vm = if !full && self.w.d_vocab_map.addr != 0 {
                    Some(
                        self.w
                            .d_vocab_map
                            .as_typed_ref::<i32>(&self.w.weight_arena, v_u)?,
                    )
                } else {
                    None
                };
                let out_tok = self.s.d_argmax_out.typed_subslice_mut::<i32>(0, 1)?;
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
                list.copy_d2h(&mut self.s.h_argmax_out, &self.s.d_argmax_out, 4, None, &[])?;
                list.synchronize()?;
                let tok = cast_slice::<u8, i32>(&self.s.h_argmax_out.as_bytes()[..4])[0];
                Ok(MtpDraftOutput::Greedy { tok, prob: 1.0 })
            }
        }
    }

    fn readout_mtp_topk64(
        &mut self,
        cat: &KernelCatalog,
        list: &mut ImmediateList,
        logits: u64,
        vocab: i32,
        map_p: bool,
    ) -> Result<MtpDraftOutput, EngineError> {
        let nb = GPU_VERIFY_TOPK * 4;
        MiscKernels::new(cat).gpu_topk64_logits_f16(
            list,
            logits,
            self.s.d_topk_vals.device_addr(),
            self.s.d_topk_ids.device_addr(),
            1,
            vocab,
            None,
            &[],
        )?;
        list.copy_d2h(&mut self.s.h_topk_vals, &self.s.d_topk_vals, nb, None, &[])?;
        list.copy_d2h(&mut self.s.h_topk_ids, &self.s.d_topk_ids, nb, None, &[])?;
        list.synchronize()?;
        let vals_s: &[f32] = cast_slice(&self.s.h_topk_vals.as_bytes()[..nb]);
        let raw_ids: &[i32] = cast_slice(&self.s.h_topk_ids.as_bytes()[..nb]);
        let mut vals = [0.0f32; GPU_VERIFY_TOPK];
        vals.copy_from_slice(vals_s);
        let mut ids = [0i32; GPU_VERIFY_TOPK];
        for (dst, &r) in ids.iter_mut().zip(raw_ids) {
            *dst = if map_p && r >= 0 {
                self.w.vocab_map.get(r as usize).copied().unwrap_or(r)
            } else {
                r
            };
        }
        Ok(MtpDraftOutput::TopK64(Box::new((vals, ids))))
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
        let mode = match hot {
            Some((d_slot_row, hot_slots, hot_wts)) => Router512Mode::M1HotPack {
                d_slot_row,
                hot_slots,
                hot_wts,
            },
            None => Router512Mode::Chunked,
        };
        let (ws, w, c) = (&model.ws, &self.w, &self.cfg);
        let d = Router512Dispatch {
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
            ..Router512Dispatch::from_config(c)
        };
        dispatch_router_512_topk(&model.catalog, model.runtime.compute()?, &d)?;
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
        let (cat, ws, list) = (&model.catalog, model.ws, model.runtime.compute()?);
        let si = self.cfg.shared_inter.max(128) as i32;
        let (x, guw, gus, mid) = (
            ws.norm.addr,
            self.w.shared_gu.w.addr,
            self.w.shared_gu.s.addr,
            ws.shared_mid.addr,
        );
        W4a16Kernels::new(cat).fused_w4a16_gate_up_silu(list, x, guw, gus, mid, m, si, h)?;
        self.w.shared_dn.linear_f16(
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
        let h = self.cfg.hidden_size as usize;
        let inter = self.cfg.moe_intermediate_size as usize;
        let tk = self.cfg.num_experts_per_tok as usize;
        let num_e = self.cfg.num_experts as i32;
        let act_b = m * h * 2;
        model.staging.ev_route.reset()?;
        self.launch_mtp_router(model, m, mlp_post, has_sh, None)?;
        {
            let list = model.runtime.compute()?;
            let arena = &model.workspace_arena;
            model.ws.norm.copy_d2h(
                arena,
                list,
                &mut model.staging.h_x_norm,
                0,
                act_b,
                None,
                &[],
            )?;
            let (dst, src) = (&mut self.s.h_batch_routed_pack, &self.s.d_batch_routed_pack);
            list.copy_d2h(
                dst,
                src,
                SIZEOF_BATCH_ROUTED_PACK,
                Some(&model.staging.ev_route),
                &[],
            )?;
        }
        // Overlap GPU shared_expert with host route wait + CPU routed expert evaluation.
        self.launch_mtp_shared_expert(model, m as i32, h as i32)?;
        model
            .staging
            .ev_route
            .wait_bounded_spin_us(xedeek_l0::event::ROUTE_SPIN_BUDGET_US)?;

        let rp = self.s.h_batch_routed_pack.as_bytes();
        let ids_all: &[i32] = cast_slice(&rp[..BATCH_ROUTED_WTS_OFF]);
        let wts_all: &[f32] = cast_slice(&rp[BATCH_ROUTED_WTS_OFF..BATCH_ROUTED_KEFF_OFF]);
        let keff_all: &[i32] = cast_slice(&rp[BATCH_ROUTED_KEFF_OFF..SIZEOF_BATCH_ROUTED_PACK]);
        let cap = tk.min(MAX_ROUTED_EXPERTS_CAP);
        let spec = ColdMoeSpec {
            gu_quant: cpu_moe_fmt_to_expert_quant(self.w.gu_fmt),
            dn_quant: cpu_moe_fmt_to_expert_quant(self.w.dn_fmt),
            hidden: h,
            inter,
            ..Default::default()
        };
        let list = model.runtime.compute()?;
        let mut bufs = ColdUploadBufs {
            h_x_norm: &model.staging.h_x_norm,
            h_y_cpu: &mut model.staging.h_y_cpu,
            ws_arena: &mut model.workspace_arena,
            list,
            d_dst: model.ws.moe_out,
        };
        let (mut eids, mut wts, mut n, mut cold) = (
            [0; MAX_ROUTED_EXPERTS_CAP],
            [0.0; MAX_ROUTED_EXPERTS_CAP],
            0,
            ColdBatchRoutes::new(),
        );
        for (tok, &k_raw) in keff_all.iter().enumerate().take(m) {
            let (ke, base) = ((k_raw.max(0) as usize).min(cap), tok * tk);
            for (&eid, &wt) in ids_all[base..base + ke]
                .iter()
                .zip(&wts_all[base..base + ke])
                .filter(|(&e, _)| (0..num_e).contains(&e))
            {
                if m == 1 {
                    (eids[n], wts[n], n) = (eid as usize, wt, n + 1);
                } else {
                    cold.push(tok, eid as usize, wt);
                }
            }
        }
        let work = if m == 1 {
            (n > 0).then_some(ColdEvalWork::M1 {
                eids: &eids[..n],
                wts: &wts[..n],
            })
        } else {
            (cold.stats().2 > 0).then_some(ColdEvalWork::Batch { m, cold: &cold })
        };
        if let Some(w) = work {
            let source = &self.w.experts;
            eval_and_upload_cold_dev(&model.cpu_engine, &source, spec, w, None, &mut bufs)?;
        } else {
            bufs.h_y_cpu.as_bytes_mut()[..act_b].fill(0);
            bufs.d_dst
                .copy_h2d(bufs.ws_arena, bufs.list, bufs.h_y_cpu, 0, act_b, None, &[])?;
        }
        Ok(())
    }

    fn run_mtp_moe_gpu_resident(
        &self,
        model: &mut LoadedModel,
        m: usize,
        has_sh: bool,
        mlp_post: u64,
        [gu_qw, gu_sc, dn_qw, dn_sc, st]: [DevSlice; 5],
    ) -> Result<(), EngineError> {
        let (h, inter, tk) = (
            self.cfg.hidden_size as i32,
            self.cfg.moe_intermediate_size as i32,
            self.cfg.num_experts_per_tok as i32,
        );
        let activation = MoeActivation::SwiGlu {
            gate_cap: self.cfg.swiglu_gate_cap,
            up_cap: self.cfg.swiglu_up_cap,
        };
        let weights = HotExpertAddrs {
            gu_qw: gu_qw.addr,
            gu_sc: gu_sc.addr,
            dn_qw: dn_qw.addr,
            dn_sc: dn_sc.addr,
            ..Default::default()
        };
        let quants = (
            cpu_moe_fmt_to_expert_quant(self.w.gu_fmt),
            cpu_moe_fmt_to_expert_quant(self.w.dn_fmt),
        );
        let (hs, hw) = (
            model.ws.hot_pack.addr,
            model
                .ws
                .hot_pack
                .offset_bytes(MAX_ROUTED_EXPERTS_CAP * 4)
                .addr,
        );
        let (pack, wts, keff) = self.launch_mtp_router(
            model,
            m,
            mlp_post,
            has_sh,
            (m == 1).then_some((st.addr, hs, hw)),
        )?;
        self.launch_mtp_shared_expert(model, m as i32, h)?;
        let (cat, ws, list) = (&model.catalog, &model.ws, model.runtime.compute()?);
        if m == 1 {
            let d = M1MoeDispatch {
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
            };
            return Ok(dispatch_m1_moe_pair(cat, list, &d, None)?);
        }
        let dm = self.s.d_batch_meta.device_addr();
        let meta = build_batch_hot_meta_dev(
            cat,
            list,
            (pack, wts, Some(keff)),
            st.addr,
            dm,
            (m, tk as usize),
        )?;
        let io = GroupedMoeIo {
            x: ws.norm.addr,
            mid: ws.moe_mid.addr,
            pair_out: ws.moe_pair_out.addr,
            y: ws.moe_out.addr,
            ..Default::default()
        };
        let d = GroupedMoeDispatch {
            quants,
            activation,
            weights,
            meta,
            io,
            m: m as i32,
            hidden: h,
            inter,
            ..Default::default()
        };
        Ok(dispatch_grouped_moe_pair(cat, list, &d, None)?)
    }

    fn run_mtp_moe(&mut self, model: &mut LoadedModel, m: usize) -> Result<(), EngineError> {
        let h = self.cfg.hidden_size as i32;
        let has_sh = self.w.shared_gu.w.addr != 0;
        let has_shg = self.w.shared_gate_w.addr != 0;
        let mlp_post = model.ws.hc_post.addr;

        if let MtpRoutedExperts::GpuResident(slices) = self.w.experts {
            self.run_mtp_moe_gpu_resident(model, m, has_sh, mlp_post, slices)?;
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
        MiscKernels::new(cat).hc_dual_block_inject_with_residual(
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
    MiscKernels::new(cat).hc_block_inject(list, x_hc, out, post, x_hc, h, m, None)?;
    Ok(())
}

fn dhc_input(
    m: &mut LoadedModel,
    dhc: &DynamicHcDeviceWeights,
    weight_arena: &DeviceArena,
    x: u64,
    out: u64,
    post: Option<u64>,
    n: i32,
) -> Result<(), EngineError> {
    let s = |addr| DevSlice {
        addr,
        ..DevSlice::null()
    };
    run_dynamic_hc_input(m, dhc, Some(weight_arena), s(x), s(out), post, n)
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
