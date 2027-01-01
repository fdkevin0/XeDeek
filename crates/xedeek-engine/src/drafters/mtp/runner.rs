//! Runtime execution for embedded 1-layer DHC-4 MTP (`NEXTN`) speculative drafting (`k=1..=3`).

use std::path::Path;

use bytemuck::cast_slice;
use xedeek_core::ModelConfig;
use xedeek_gpu::{
    Dflash2Kernels, Dflash2TopkCandidatesArgs, ImmediateList, MiscKernels, PagedKvBufs,
    TypedResidual,
};

use crate::causal_target::DevSlice;
use crate::drafters::dflash2::loader::DFLASH2_TOPK;
use crate::lm_head::GpuBitmaskStaging;
use crate::models::compiled::ops::dhc::{
    dispatch_dynamic_hc_input, dispatch_inject_hc_block, dispatch_inject_moe_residual,
    dispatch_resident_dhc_moe, make_packed_step,
};
use crate::models::compiled::ops::qsa::{dispatch_dense_qsa_attn, dispatch_qsa_qkv_gate_idx};
use crate::models::compiled::CompiledEngine;
use crate::moe::{MoeGpuCtx, GPU_VERIFY_TOPK};
use crate::EngineError;

use super::loader::{load_mtp_hf_dir, MtpDeviceWeights, MtpScratch, MTP_MAX_M};

/// Owning source of `[m, 4 * hidden]` FP16 target HC hidden states for MTP input fusion.
#[derive(Clone, Copy)]
pub(crate) enum MtpTargetHcSrc {
    ModelWs(DevSlice),
    Pending,
    SelfRow,
}

/// Maximum autoregressive speculative draft steps per round for embedded MTP (`M = k + 1 <= 4`).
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
    GreedyArgmax,
    GreedyWithProb,
    TopK64,
}

pub(crate) enum MtpDraftOutput {
    Greedy { tok: i32, prob: f32 },
    TopK64(Box<([f32; GPU_VERIFY_TOPK], [i32; GPU_VERIFY_TOPK])>),
}

/// Embedded 1-layer DHC-4 MTP (`NEXTN`) drafter running 100% resident on Target's `L0Runtime`.
pub(crate) struct EmbeddedMtpRunner {
    cfg: ModelConfig,
    w: MtpDeviceWeights,
    s: MtpScratch,
    bitmask_staging: GpuBitmaskStaging,
    max_ctx: usize,
    vram_bytes: u64,
    kv_len: usize,
    last_out_row: usize,
    has_pending_hc: bool,
    vocab_fallback: MtpVocabFallback,
}

impl EmbeddedMtpRunner {
    /// Loads embedded MTP weights directly from `mtp_dir` into `model`'s `L0Context`.
    pub(crate) fn load_for_model(
        model: &mut CompiledEngine,
        mtp_dir: impl AsRef<Path>,
        max_ctx: usize,
    ) -> Result<Self, EngineError> {
        let h = model.mtp_host();
        let (ctx, target_cfg, target_dir) = (
            h.runtime.context().clone(),
            h.cfg,
            h.model_dir.to_path_buf(),
        );
        let (cfg, w, s, max_ctx, vram_bytes) = load_mtp_hf_dir(
            &ctx,
            h.runtime.compute()?,
            mtp_dir.as_ref(),
            &target_dir,
            &target_cfg,
            max_ctx,
        )?;
        Ok(Self {
            cfg,
            w,
            s,
            bitmask_staging: GpuBitmaskStaging::new(&ctx),
            max_ctx,
            vram_bytes,
            kv_len: 0,
            last_out_row: 0,
            has_pending_hc: false,
            vocab_fallback: MtpVocabFallback::default(),
        })
    }

    pub(super) const fn kv_len(&self) -> usize {
        self.kv_len
    }

    pub(super) fn truncate_kv(&mut self, new_len: usize) {
        self.kv_len = self.kv_len.min(new_len);
    }

    pub(super) const fn vram_bytes(&self) -> u64 {
        self.vram_bytes
    }

    pub(super) const fn has_pending_hc(&self) -> bool {
        self.has_pending_hc
    }

    pub(super) fn is_valid_draft_token(&self, tok: i32) -> bool {
        tok >= 0 && (tok as usize) < (self.cfg.vocab_size as usize)
    }

    pub(super) fn observe_target_tokens(&mut self, committed_toks: &[i32]) {
        self.vocab_fallback
            .observe_target_tokens(&self.w.vocab_map, committed_toks);
    }

    pub(super) const fn remaining_ctx(&self) -> usize {
        self.max_ctx.saturating_sub(self.kv_len)
    }

    pub(super) fn reset_context(&mut self, keep_oov: bool) {
        (self.kv_len, self.last_out_row, self.has_pending_hc) = (0, 0, false);
        if !keep_oov {
            self.vocab_fallback.reset();
        }
    }

    pub(crate) fn save_last_target_hc(
        &mut self,
        model: &mut CompiledEngine,
        row_idx: usize,
    ) -> Result<(), EngineError> {
        let row_b = 4 * (self.cfg.hidden_size as usize) * 2;
        let h = model.mtp_host();
        let list = h.runtime.compute()?;
        h.ws.d_xhc.offset_bytes(row_idx * row_b).copy_d2d_to_slice(
            h.ws_arena,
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

    pub(crate) fn prefill_context(
        &mut self,
        model: &mut CompiledEngine,
        toks: &[i32],
        hc: DevSlice,
    ) -> Result<(), EngineError> {
        let row_b = 4 * (self.cfg.hidden_size as usize) * 2;
        for (i, chunk) in toks.chunks(MTP_MAX_M).enumerate() {
            let sl = hc.offset_bytes(i * MTP_MAX_M * row_b);
            let _ = self.forward_chunk(model, chunk, MtpTargetHcSrc::ModelWs(sl), None, None)?;
        }
        Ok(())
    }

    pub(crate) fn feed_pending_hc(
        &mut self,
        model: &mut CompiledEngine,
        next_tok: i32,
    ) -> Result<(), EngineError> {
        if std::mem::take(&mut self.has_pending_hc) {
            let _ = self.forward_chunk(model, &[next_tok], MtpTargetHcSrc::Pending, None, None)?;
        }
        Ok(())
    }

    pub(crate) fn step_no_readout(
        &mut self,
        model: &mut CompiledEngine,
        toks: &[i32],
        src: MtpTargetHcSrc,
    ) -> Result<(), EngineError> {
        if toks.is_empty() || toks.len() > MTP_MAX_M {
            return Err(EngineError::Runtime(format!(
                "MTP step_no_readout invalid len {}",
                toks.len()
            )));
        }
        match src {
            MtpTargetHcSrc::Pending => {
                if !std::mem::take(&mut self.has_pending_hc) {
                    return Err(EngineError::Runtime("MTP step without pending hc".into()));
                }
            }
            MtpTargetHcSrc::ModelWs(_) => self.has_pending_hc = false,
            MtpTargetHcSrc::SelfRow => {}
        }
        let _ = self.forward_chunk(model, toks, src, None, None)?;
        Ok(())
    }

    pub(crate) fn draft(
        &mut self,
        model: &mut CompiledEngine,
        toks: &[i32],
        src: MtpTargetHcSrc,
        readout: MtpReadoutMode,
        bitmask: Option<&[u32]>,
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
            MtpTargetHcSrc::SelfRow => {}
        }
        self.forward_chunk(model, toks, src, Some(readout), bitmask)?
            .ok_or_else(|| EngineError::Runtime("MTP draft produced no output".into()))
    }

    fn embed_and_fuse_chunk_input(
        &mut self,
        model: &mut CompiledEngine,
        toks: &[i32],
        src: MtpTargetHcSrc,
    ) -> Result<(), EngineError> {
        let (m, mi, eps) = (toks.len(), toks.len() as i32, self.cfg.rms_norm_eps);
        let (h, hi) = (self.cfg.hidden_size as usize, self.cfg.hidden_size as i32);
        let (vmax, emb_b) = (self.cfg.vocab_size.saturating_sub(1) as i32, h * 2);
        let host = model.mtp_host();
        let (raw, stage) = (host.embed_tokens_f16, self.s.h_embed_stage.as_bytes_mut());
        for (ti, &tok) in toks.iter().enumerate() {
            let off = (tok.clamp(0, vmax) as usize) * emb_b;
            stage[ti * emb_b..(ti + 1) * emb_b].copy_from_slice(&raw[off..off + emb_b]);
        }
        let (cat, list, w, d) = (host.catalog, host.runtime.compute()?, &self.w, self.s.d);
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
        w.fc[0].linear_f16(cat, list, wa, sa, (d.embed_norm, d.embed), mi)?;
        let hc_n = m * 4 * h;
        {
            let mut sc = sa.disjoint_scope();
            let x = match src {
                MtpTargetHcSrc::ModelWs(sl) => sl.as_typed_ref::<u16>(host.ws_arena, hc_n)?,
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

    #[expect(
        clippy::too_many_lines,
        reason = "single linear 1-layer MTP forward chunk"
    )]
    fn forward_chunk(
        &mut self,
        model: &mut CompiledEngine,
        toks: &[i32],
        target_hc: MtpTargetHcSrc,
        readout: Option<MtpReadoutMode>,
        bitmask: Option<&[u32]>,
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
        let qsa = &self.w.layer.qsa;
        {
            let h = model.mtp_host();
            let mut ws = h.ws;
            ws.d_xhc = d.x_hc;
            let (cat, wa, wsa, list) = (
                h.catalog,
                &self.w.weight_arena,
                h.ws_arena,
                h.runtime.compute()?,
            );
            dispatch_dynamic_hc_input(
                (cat, &self.cfg, wa, &ws),
                list,
                wsa,
                &self.w.layer.attn_hc.dhc,
                (ws.d_xhc, ws.d_norm, Some(ws.d_hc_post.addr())),
                mi,
            )?;
            let (has_g, _) = dispatch_qsa_qkv_gate_idx(
                cat, list, &self.cfg, wa, wsa, &ws, qsa, None, mi, false,
            )?;
            let addrs = (
                ws.d_qkv.addr(),
                ws.d_q_rot.addr(),
                has_g.then_some(ws.d_attn_gate.addr()),
                ws.d_attn_out.addr(),
                0,
            );
            dispatch_dense_qsa_attn(
                (
                    cat,
                    &self.cfg,
                    wa,
                    &ws,
                    xedeek_core::quant::kv_q4::KvQuantMode::Q8_0,
                ),
                list,
                qsa,
                addrs,
                (
                    DevSlice::null(),
                    kv,
                    (ws.d_rope_cos.addr(), ws.d_rope_sin.addr()),
                ),
                (self.max_ctx, self.max_ctx, mi, pos_local as i32),
                (false, true),
            )?;
            qsa.o_proj
                .linear_f16(cat, list, wa, wsa, (ws.d_attn_out, ws.d_mlp_out), mi)?;
            dispatch_inject_hc_block(
                (cat, self.cfg.hidden_size as usize, &ws),
                list,
                true,
                ws.d_mlp_out,
                DevSlice::null(),
                m,
            )?;
            dispatch_dynamic_hc_input(
                (cat, &self.cfg, wa, &ws),
                list,
                wsa,
                &self.w.layer.mlp_hc.dhc,
                (ws.d_xhc, ws.d_norm, Some(ws.d_hc_post.addr())),
                mi,
            )?;
        }
        self.kv_len += m;
        self.run_mtp_moe(model, m)?;
        self.last_out_row = m - 1;
        let Some(readout) = readout else {
            model.mtp_host().runtime.compute()?.synchronize()?;
            return Ok(None);
        };
        let last_off = (m - 1) * 8 * self.cfg.hidden_size as usize;
        {
            let h = model.mtp_host();
            let mut ws = h.ws;
            ws.d_xhc = d.x_hc;
            dispatch_dynamic_hc_input(
                (h.catalog, &self.cfg, &self.w.weight_arena, &ws),
                h.runtime.compute()?,
                h.ws_arena,
                &self.w.final_dhc,
                (ws.d_xhc.offset_bytes(last_off), ws.d_norm, None),
                1,
            )?;
        }
        self.run_mtp_lm_head(model, toks[m - 1], readout, bitmask)
            .map(Some)
    }

    fn run_mtp_lm_head(
        &mut self,
        model: &mut CompiledEngine,
        tok: i32,
        readout: MtpReadoutMode,
        bitmask: Option<&[u32]>,
    ) -> Result<MtpDraftOutput, EngineError> {
        let h = model.mtp_host();
        let compat =
            h.lm_head.in_features == self.cfg.hidden_size as i32 && h.lm_head.out_features > 0;
        let mode = self
            .vocab_fallback
            .select_lm_head(&self.w.vocab_map, tok, compat);
        let mut full = mode == MtpLmHeadMode::TargetFullVocab;
        let mut pruned_mask = Vec::new();
        let mut use_pruned_mask = false;
        if let Some(target_mask) = bitmask {
            if !full && !self.w.vocab_map.is_empty() {
                if project_mask_to_pruned_vocab(target_mask, &self.w.vocab_map, &mut pruned_mask) {
                    use_pruned_mask = true;
                } else if compat {
                    full = true;
                }
            }
        }
        self.vocab_fallback.record_mode(if full {
            MtpLmHeadMode::TargetFullVocab
        } else {
            MtpLmHeadMode::Pruned
        });
        let (cat, ws, list, d) = (h.catalog, h.ws, h.runtime.compute()?, self.s.d);
        let (logits, vocab) = if full {
            h.lm_head.linear_f16(
                cat,
                list,
                h.weight_arena,
                h.ws_arena,
                (ws.d_norm, ws.d_logits_f16),
                1,
            )?;
            (ws.d_logits_f16.addr(), h.lm_head.out_features)
        } else {
            let lm = self.w.lm_head;
            let x = ws
                .d_norm
                .as_typed_ref::<u16>(h.ws_arena, lm.in_features as usize)?;
            let out = d
                .logits_f16
                .as_typed_mut::<u16>(&mut self.s.arena, lm.out_features as usize)?;
            lm.borrow(&self.w.weight_arena)?
                .dispatch(cat, list, x, out, TypedResidual::None, 1)?;
            (d.logits_f16.addr(), lm.out_features)
        };
        let eff_mask = if use_pruned_mask {
            Some(pruned_mask.as_slice())
        } else if full || self.w.vocab_map.is_empty() {
            bitmask
        } else {
            Some(pruned_mask.as_slice())
        };
        let eff_readout = if eff_mask.is_some() {
            MtpReadoutMode::TopK64
        } else {
            readout
        };
        self.readout_mtp_logits(model, logits, vocab, full, eff_readout, eff_mask)
    }

    fn upload_mtp_bitmask(
        &mut self,
        list: &mut xedeek_gpu::ImmediateList,
        vocab: i32,
        full: bool,
        bitmask: Option<&[u32]>,
    ) -> Result<Option<(u64, i32)>, EngineError> {
        let Some(words) = bitmask else {
            return Ok(None);
        };
        let active_v = if full {
            (self.cfg.active_lm_head_vocab as usize).min(vocab as usize)
        } else {
            vocab as usize
        };
        self.bitmask_staging
            .prepare_and_upload(list, 1, (vocab as usize, active_v), &mut |dst| {
                dst.clear();
                dst.extend_from_slice(words);
                Some(words.len())
            })
    }

    fn readout_mtp_logits(
        &mut self,
        model: &mut CompiledEngine,
        logits: u64,
        vocab: i32,
        full: bool,
        readout: MtpReadoutMode,
        bitmask: Option<&[u32]>,
    ) -> Result<MtpDraftOutput, EngineError> {
        let h = model.mtp_host();
        let (cat, ws, list, d) = (h.catalog, h.ws, h.runtime.compute()?, self.s.d);
        match readout {
            MtpReadoutMode::GreedyWithProb => {
                let a = Dflash2TopkCandidatesArgs {
                    is_f16: true,
                    logits,
                    out_vals: d.topk_vals.addr(),
                    out_ids: d.topk_ids.addr(),
                    draft_vocab_map: (!full).then(|| self.w.d_vocab_map.opt_addr()).flatten(),
                    scratch_vals: d.topk16_scratch_vals.addr(),
                    scratch_ids: d.topk16_scratch_ids.addr(),
                    block_size: 1,
                    vocab,
                };
                Dflash2Kernels::new(cat).dflash2_topk_candidates(list, &a)?;
                let (vals, ids) = sync_topk_host(&mut self.s, list, DFLASH2_TOPK * 4, 4)?;
                Ok(MtpDraftOutput::Greedy {
                    tok: ids[0],
                    prob: crate::policy::topk_softmax_prob(vals, 0),
                })
            }
            MtpReadoutMode::TopK64 => {
                let nb = GPU_VERIFY_TOPK * 4;
                let gpu_mask = self.upload_mtp_bitmask(list, vocab, full, bitmask)?;
                MiscKernels::new(cat).gpu_topk64_logits_f16(
                    list,
                    logits,
                    d.topk_vals.addr(),
                    d.topk_ids.addr(),
                    1,
                    vocab,
                    gpu_mask,
                    None,
                    &[],
                )?;
                let (vals_s, raw_ids) = sync_topk_host(&mut self.s, list, nb, nb)?;
                let mut vals = [0.0f32; GPU_VERIFY_TOPK];
                vals.copy_from_slice(vals_s);
                let (vmap, map_p) = (&self.w.vocab_map, !full && !self.w.vocab_map.is_empty());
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
                        ws.d_logits_f16.as_typed_ref::<u16>(h.ws_arena, v_u)?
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
                        ws.d_argmax_vals.addr(),
                        ws.d_argmax_idxs.addr(),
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

    fn run_mtp_moe(&mut self, model: &mut CompiledEngine, m: usize) -> Result<(), EngineError> {
        let h = model.mtp_host();
        let mut ws = h.ws;
        ws.d_xhc = self.s.d.x_hc;
        let Some(host) = self.w.host_experts.as_ref() else {
            let (pa, dm) = (
                self.s.d.batch_routed_pack.addr(),
                self.s.d.batch_meta.addr(),
            );
            return dispatch_resident_dhc_moe(
                (h.catalog, &self.cfg, &self.w.weight_arena, h.ws_arena, &ws),
                h.runtime.compute()?,
                &self.w.layer.mlp_hc,
                &self.w.layer.moe,
                ((self.w.moe_quants[0], self.w.moe_quants[1]), None, 0.0, 0),
                (0, m, self.w.d_slot_table.addr()),
                Some((pa, dm)),
                (0, 0),
                (false, false),
            )
            .map(|_| ());
        };
        let step = make_packed_step(
            &self.cfg,
            &ws,
            ((self.w.moe_quants[0], self.w.moe_quants[1]), None),
            (1.0, self.cfg.moe.num_experts_per_tok as i32),
            (&self.w.layer.mlp_hc, &self.w.layer.moe),
            (0, m, false),
        );
        let mut gpu = MoeGpuCtx {
            weight_arena: &mut self.w.weight_arena,
            ws_arena: h.ws_arena,
            runtime: h.runtime,
            catalog: h.catalog,
        };
        let pack = (
            &self.s.arena,
            self.s.d.batch_routed_pack,
            self.s.d.batch_meta,
            &mut self.s.h_batch_routed_pack,
        );
        h.moe
            .ok_or_else(|| EngineError::Runtime("missing MoeExecutor for MTP offload".into()))?
            .exec_external_cold_packed(&step, &mut gpu, self.w.d_slot_table.addr(), pack, host)?;
        dispatch_inject_moe_residual(
            (h.catalog, self.cfg.hidden_size as usize, &ws),
            h.runtime.compute()?,
            &self.w.layer.mlp_hc,
            &self.w.layer.moe,
            (m, true, false, false),
        )
    }
}

fn project_mask_to_pruned_vocab(
    target_mask: &[u32],
    vocab_map: &[i32],
    dst: &mut Vec<u32>,
) -> bool {
    dst.clear();
    dst.resize(vocab_map.len().div_ceil(32), 0u32);
    let mut any = false;
    for (i, &tid) in vocab_map.iter().enumerate() {
        if let Ok(u) = usize::try_from(tid) {
            if target_mask
                .get(u >> 5)
                .is_some_and(|&w| ((w >> (u & 31)) & 1) != 0)
            {
                dst[i >> 5] |= 1u32 << (i & 31);
                any = true;
            }
        }
    }
    any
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
