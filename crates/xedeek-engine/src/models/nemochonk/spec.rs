//! Embedded Depth-3 MoE MTP (`mtp_layers.0`) lossless speculative decoding for [`NemoChonkTarget`].
//!
//! Combines:
//! - GPU-resident hidden-state handoff (`ws.s.d_last_h` -> `ws.s.d_mtp_h_a` <-> `ws.s.d_mtp_h_b`) with
//!   zero per-step hidden D2H/H2D roundtrips in the decode loop
//! - Exact `O(1)` async D2D GDP `rec_state` + `conv_state` rollback (`~0.06 ms`)
//! - L1 prefix cache restoration preserving both GDP checkpoints and MTP KV + `h_last`
//! - Lossless greedy and stochastic Leviathan verification via [`crate::spec_driver::verify_round`]
//! - Dual-loop Bellman optimal-stopping dynamic burst length (`k in 0..=3`) via
//!   [`crate::spec_driver::MtpAdaptiveKController`]

use std::time::Instant;

use xedeek_l0::MiscKernels;
use xedeek_runtime::api::GenerateRequest;

use crate::causal_target::{
    CustomSpecOutput, DevSlice, PrefixRestore, SpeculativeStats, MAX_VERIFY_M,
};
use crate::lm_head::LM_VERIFY_TOPK;
use crate::model_loader::stage_embed_to_dev;
use crate::policy::PromptLookupIndex;
use crate::spec_driver::{
    copy_recent_window, initial_recent, ms_since, run_spec_loop_auto, sample_mtp_topk_draft,
    CommitAccounting, CoupledSampler, CoupledSamplingMode, DraftRoundCtx, DraftStepDecision,
    DraftedBurst, MtpDraftSession, RoundReport, SpecIndexes, SpecLoopState, SpecSession,
    VerifyCommit,
};
use crate::EngineError;

use super::forward::{
    dispatch_shared_expert_ffn, dispatch_shortcut_moe_route, finish_routed_moe,
    run_dsa_kv_and_indexer_k, run_dsa_mixer, LiveNemoChonkBackend, NemoChonkDispatchCtx,
};
use super::{MtpDeviceWeights, NemoChonkMtpOutput, NemoChonkTarget, NEMOCHONK_MTP_MAX_K};

enum MtpReadout<'a> {
    None,
    TopK64(&'a mut [f32], &'a mut [i32]),
    GreedyTop1(&'a mut (i32, f32)),
}

struct MtpPrefillOut {
    first_vals: [f32; LM_VERIFY_TOPK],
    first_ids: [i32; LM_VERIFY_TOPK],
    last_h: Vec<u8>,
}

/// Pending true trunk `(token, hidden)` pairs waiting to be fed into MTP before the next draft.
enum PendingMtpSync {
    /// Lives directly in `ws.s.d_last_h[0..len]` on GPU (zero copy).
    OnDeviceLastH {
        pos_start: usize,
        tokens: [i32; MAX_VERIFY_M],
        len: usize,
    },
    /// Lives in host RAM (used right after prefill for the single carry vector, or across `k=0` bypass).
    OnHost {
        pos_start: usize,
        tokens: Vec<i32>,
        h_f16: Vec<u8>,
    },
}

impl NemoChonkTarget {
    fn validate_mtp_range(&self, op: &str, m: usize, pos_start: usize) -> Result<(), EngineError> {
        if m == 0 || m > self.prefill_chunk_m {
            return Err(EngineError::Runtime(format!(
                "{op} invalid m={m} (max={})",
                self.prefill_chunk_m
            )));
        }
        if pos_start + m > self.max_ctx {
            return Err(EngineError::Runtime(format!(
                "MTP position {} exceeds max_ctx={}",
                pos_start + m,
                self.max_ctx
            )));
        }
        Ok(())
    }

    fn mtp_weights(&self) -> Result<MtpDeviceWeights, EngineError> {
        self.mtp
            .as_ref()
            .map(|m| m.w)
            .ok_or_else(|| EngineError::Runtime("MTP layer not loaded".into()))
    }

    /// Projects `tokens` + `h_prev` through Megatron MTP input norms and linear mix into `ws.s.d_mtp_x`.
    fn run_mtp_input_mix(
        &mut self,
        w: &MtpDeviceWeights,
        tokens: &[i32],
        h_prev: DevSlice,
    ) -> Result<(), EngineError> {
        let (m_i32, dim, ws) = (
            tokens.len() as i32,
            self.cfg.hidden_size as usize,
            self.ws.s,
        );
        let list = self.runtime.compute()?;
        stage_embed_to_dev(
            &self.embed_tokens_f16,
            self.cfg.vocab_size,
            dim,
            tokens,
            &mut self.ws.h_embed_stage,
            &mut self.ws_arena,
            list,
            ws.d_embed,
        )?;
        let mut ctx = NemoChonkDispatchCtx {
            catalog: &self.catalog,
            cfg: &self.cfg,
            weight_arena: &mut self.weight_arena,
            ws_arena: &mut self.ws_arena,
            ws: &ws,
        };
        ctx.norm(
            list,
            (ws.d_embed, w.norm_e, ws.d_attn_in),
            (m_i32, dim as i32),
        )?;
        ctx.lin(list, &w.linear_e, (ws.d_attn_in, ws.d_mtp_x), false, m_i32)?;
        ctx.norm(list, (h_prev, w.norm_h, ws.d_attn_in), (m_i32, dim as i32))?;
        ctx.lin(list, &w.linear_h, (ws.d_attn_in, ws.d_mtp_x), true, m_i32)
    }

    /// Populates only MTP's persistent DSA KV + indexer-K caches (`k_cache`, `v_cache`, `ik_cache`)
    /// for positions `pos_start..pos_start+m`, skipping attention readout and MoE FFN because
    /// `mtp_layers.0` is single-layer and no downstream state reads its intermediate FFN outputs.
    fn prefill_mtp_kv_only(
        &mut self,
        tokens: &[i32],
        h_prev: DevSlice,
        pos_start: usize,
    ) -> Result<(), EngineError> {
        let m = tokens.len();
        self.validate_mtp_range("prefill_mtp_kv_only", m, pos_start)?;
        let w = self.mtp_weights()?;
        self.run_mtp_input_mix(&w, tokens, h_prev)?;
        let (m_i32, dim, ws) = (m as i32, self.cfg.hidden_size as i32, self.ws.s);
        let list = self.runtime.compute()?;
        let mut ctx = NemoChonkDispatchCtx {
            catalog: &self.catalog,
            cfg: &self.cfg,
            weight_arena: &mut self.weight_arena,
            ws_arena: &mut self.ws_arena,
            ws: &ws,
        };
        ctx.norm(list, (ws.d_mtp_x, w.attn_norm, ws.d_attn_in), (m_i32, dim))?;
        run_dsa_kv_and_indexer_k(&mut ctx, list, &w.dsa, (m_i32, pos_start as i32))?;
        // Synchronize before returning so callers can safely reuse `h_embed_stage`, `d_last_h`,
        // and `d_mtp_h_a` on the next chunk or subsequent full MTP draft step.
        list.synchronize()?;
        self.mtp_seq_pos = pos_start + m;
        Ok(())
    }

    /// Runs the embedded Depth-3 MoE MTP layer directly from GPU `h_prev` -> GPU `out_h`
    /// (`out_h` may safely differ from `ws.s.d_last_h` so trunk verify hiddens remain intact).
    fn forward_mtp_device(
        &mut self,
        tokens: &[i32],
        h_prev: DevSlice,
        out_h: DevSlice,
        pos_start: usize,
        readout: MtpReadout<'_>,
    ) -> Result<i32, EngineError> {
        let m = tokens.len();
        self.validate_mtp_range("forward_mtp_device", m, pos_start)?;
        let w = self.mtp_weights()?;
        let (m_i32, dim, ws) = (m as i32, self.cfg.hidden_size as usize, self.ws.s);
        let elems = m * dim;
        self.run_mtp_input_mix(&w, tokens, h_prev)?;

        let mtp_owned = self
            .mtp
            .take()
            .ok_or_else(|| EngineError::Runtime("MTP layer vanished".into()))?;
        let mut dummy_probes = Vec::new();
        let step_res = {
            let mut ctx = NemoChonkDispatchCtx {
                catalog: &self.catalog,
                cfg: &self.cfg,
                weight_arena: &mut self.weight_arena,
                ws_arena: &mut self.ws_arena,
                ws: &ws,
            };
            let mut backend = LiveNemoChonkBackend {
                runtime: &mut self.runtime,
                moe_exec: &mut self.moe_exec,
                h_embed_stage: &mut self.ws.h_embed_stage,
                probes: &mut dummy_probes,
            };
            let mut run = || -> Result<(), EngineError> {
                {
                    let list = backend.runtime.compute()?;
                    ctx.norm(
                        list,
                        (ws.d_mtp_x, w.moe.shortcut_norm, ws.d_shortcut_in),
                        (m_i32, dim as i32),
                    )?;
                }
                dispatch_shortcut_moe_route(&mut ctx, &mut backend, &w.moe, m)?;
                {
                    let list = backend.runtime.compute()?;
                    ctx.norm(
                        list,
                        (ws.d_mtp_x, w.attn_norm, ws.d_attn_in),
                        (m_i32, dim as i32),
                    )?;
                    run_dsa_mixer(&mut ctx, list, &w.dsa, (m_i32, pos_start as i32))?;
                    {
                        let mut scope = ctx.ws_arena.disjoint_scope();
                        let a = ws.d_mtp_x.borrow_ref::<u16>(&mut scope, elems)?;
                        let b = ws.d_mixer_out.borrow_ref::<u16>(&mut scope, elems)?;
                        let out = ws.d_mtp_res.borrow_mut::<u16>(&mut scope, elems)?;
                        MiscKernels::new(ctx.catalog).residual_add_f16(
                            list,
                            a,
                            b,
                            out,
                            m_i32,
                            dim as i32,
                            None,
                            &[],
                        )?;
                    }
                    ctx.norm(
                        list,
                        (ws.d_mtp_res, w.ffn_norm, ws.d_ffn_in),
                        (m_i32, dim as i32),
                    )?;
                    dispatch_shared_expert_ffn(&mut ctx, list, &w.moe, m)?;
                }
                let _ = finish_routed_moe(
                    &mut ctx,
                    &mut backend,
                    &w.moe,
                    Some(&mtp_owned.cold),
                    m,
                    false,
                )?;
                let list = backend.runtime.compute()?;
                let misc = MiscKernels::new(ctx.catalog);
                for add_slice in [ws.d_routed_out, ws.d_shared_out] {
                    let mut scope = ctx.ws_arena.disjoint_scope();
                    let acc = ws.d_mtp_res.borrow_mut::<u16>(&mut scope, elems)?;
                    let src = add_slice.borrow_ref::<u16>(&mut scope, elems)?;
                    misc.residual_add_f16_inplace(list, acc, src, m_i32, dim as i32, None, &[])?;
                }
                ctx.norm(list, (ws.d_mtp_res, w.out_norm, out_h), (m_i32, dim as i32))
            };
            run()
        };
        self.mtp = Some(mtp_owned);
        step_res?;

        self.mtp_seq_pos = pos_start + m;
        self.readout_mtp_last_h(out_h, m, readout)
    }

    fn readout_mtp_last_h(
        &mut self,
        out_h: DevSlice,
        m: usize,
        readout: MtpReadout<'_>,
    ) -> Result<i32, EngineError> {
        let dim = self.cfg.hidden_size as usize;
        match readout {
            MtpReadout::None => Ok(-1),
            MtpReadout::TopK64(vals, ids) => {
                let list = self.runtime.compute()?;
                let last_h = out_h
                    .offset_bytes((m - 1) * dim * 2)
                    .as_typed_ref::<u16>(&self.ws_arena, dim)?;
                self.lm_head
                    .forward_verify_topk64(&self.catalog, list, last_h, 1, vals, ids)?;
                Ok(ids[0])
            }
            MtpReadout::GreedyTop1(out) => {
                let list = self.runtime.compute()?;
                let last_h = out_h
                    .offset_bytes((m - 1) * dim * 2)
                    .as_typed_ref::<u16>(&self.ws_arena, dim)?;
                let (tok, prob, _max_logit) = self.lm_head.forward_last_token_argmax_top1_prob(
                    &self.catalog,
                    list,
                    last_h,
                )?;
                *out = (tok, prob);
                Ok(tok)
            }
        }
    }

    /// Runs one step of the embedded Depth-3 MoE MTP layer (`mtp_layers.0`) with Megatron norms,
    /// single-stream residual DSA MQA-1, and Shortcut Latent MoE (cold `MXFP4_G32` on CPU).
    pub fn forward_mtp_step(
        &mut self,
        tokens: &[i32],
        h_prev_f16: &[u8],
        pos_start: usize,
        want_logits: bool,
    ) -> Result<NemoChonkMtpOutput, EngineError> {
        let (m, dim) = (tokens.len(), self.cfg.hidden_size as usize);
        let n_b = m * dim * 2;
        if h_prev_f16.len() != n_b {
            return Err(EngineError::Runtime(format!(
                "forward_mtp_step h_prev bytes={} expected {n_b}",
                h_prev_f16.len(),
            )));
        }
        self.upload_host_h_to_dev(self.ws.s.d_mtp_h_a, h_prev_f16)?;
        let _ = self.forward_mtp_device(
            tokens,
            self.ws.s.d_mtp_h_a,
            self.ws.s.d_last_h,
            pos_start,
            MtpReadout::None,
        )?;
        let h_out_bytes = self.copy_last_h_slice_d2h(0, m)?;
        let list = self.runtime.compute()?;
        let last_h = self
            .ws
            .s
            .d_last_h
            .offset_bytes((m - 1) * dim * 2)
            .as_typed_ref::<u16>(&self.ws_arena, dim)?;
        let (pred_token, logits) =
            self.lm_head
                .forward_last_token(&self.catalog, list, last_h, want_logits)?;
        Ok(NemoChonkMtpOutput {
            pred_token,
            hidden_f16: h_out_bytes,
            logits,
        })
    }

    fn copy_last_h_slice_d2h(
        &mut self,
        token_offset: usize,
        count: usize,
    ) -> Result<Vec<u8>, EngineError> {
        let dim = self.cfg.hidden_size as usize;
        let bytes = count * dim * 2;
        let list = self.runtime.compute()?;
        self.ws
            .s
            .d_last_h
            .offset_bytes(token_offset * dim * 2)
            .copy_d2h(
                &self.ws_arena,
                list,
                &mut self.ws.h_embed_stage,
                0,
                bytes,
                None,
                &[],
            )?;
        list.synchronize()?;
        Ok(self.ws.h_embed_stage.as_bytes()[..bytes].to_vec())
    }

    fn upload_host_h_to_dev(&mut self, dst: DevSlice, h_f16: &[u8]) -> Result<(), EngineError> {
        let list = self.runtime.compute()?;
        self.ws.h_embed_stage.as_bytes_mut()[..h_f16.len()].copy_from_slice(h_f16);
        dst.copy_h2d(
            &mut self.ws_arena,
            list,
            &self.ws.h_embed_stage,
            0,
            h_f16.len(),
            None,
            &[],
        )?;
        list.synchronize()?;
        Ok(())
    }

    /// Restores matching L1 GDP + MTP prefix if exact, otherwise resets all states to 0.
    fn restore_or_reset_for_spec(
        &mut self,
        prompt_ids: &[i32],
    ) -> Result<(PrefixRestore, Option<Vec<u8>>), EngineError> {
        let dim_bytes = (self.cfg.hidden_size as usize) * 2;
        let max_restore = prompt_ids
            .len()
            .saturating_sub(1)
            .min(self.mtp_checkpoint_len);
        if max_restore > 0
            && self.mtp_checkpoint_len > 0
            && self.mtp_checkpoint_len == self.gdp_checkpoint_len
            && self.mtp_checkpoint_h_last.len() == dim_bytes
        {
            let r = self.try_restore_prefix_impl(prompt_ids, max_restore)?;
            if r.cached_tokens == self.mtp_checkpoint_len && r.cached_tokens < prompt_ids.len() {
                self.mtp_seq_pos = r.cached_tokens - 1;
                return Ok((r, Some(self.mtp_checkpoint_h_last.clone())));
            }
        }
        self.reset_recurrent_and_kv_state()?;
        Ok((PrefixRestore::default(), None))
    }

    /// Prefills `prompt_ids[start_off..]` in trunk AND MTP KV caches (aligned through `P - 1`),
    /// returning first-token Top-64 logits/IDs and the final trunk hidden state vector.
    fn prefill_prompt_with_mtp(
        &mut self,
        prompt_ids: &[i32],
        start_off: usize,
        carry_h_f16: Option<Vec<u8>>,
    ) -> Result<MtpPrefillOut, EngineError> {
        let dim = self.cfg.hidden_size as usize;
        let dim_bytes = dim * 2;
        let (chunk_m, total, ws) = (self.prefill_chunk_m, prompt_ids.len(), self.ws.s);
        let mut off = start_off;
        let mut topk_vals = [0.0f32; LM_VERIFY_TOPK];
        let mut topk_ids = [0i32; LM_VERIFY_TOPK];
        let mut has_carry = false;

        if let Some(prev_h) = carry_h_f16 {
            self.upload_host_h_to_dev(ws.d_mtp_h_b, &prev_h)?;
            has_carry = true;
        }

        let mut last_h: Option<Vec<u8>> = None;
        while off < total {
            let end = (off + chunk_m).min(total);
            let chunk = &prompt_ids[off..end];
            let m = chunk.len();
            let is_last = end == total;

            let _ = self.run_trunk_and_readout(chunk, off, true, false, &[])?;

            if has_carry {
                // Assemble `[prev_chunk_last_h, d_last_h[0..m-1]]` on-device into `d_mtp_h_a`
                // so all `m` tokens populate MTP KV in one batched GPU-only call.
                let list = self.runtime.compute()?;
                ws.d_mtp_h_b.copy_d2d_same_arena(
                    &mut self.ws_arena,
                    ws.d_mtp_h_a,
                    list,
                    dim_bytes,
                    None,
                    &[],
                )?;
                if m > 1 {
                    ws.d_last_h.copy_d2d_same_arena(
                        &mut self.ws_arena,
                        ws.d_mtp_h_a.offset_bytes(dim_bytes),
                        list,
                        (m - 1) * dim_bytes,
                        None,
                        &[],
                    )?;
                }
                self.prefill_mtp_kv_only(chunk, ws.d_mtp_h_a, off - 1)?;
            } else if m > 1 {
                self.prefill_mtp_kv_only(&chunk[1..], ws.d_last_h, off)?;
            }

            if is_last {
                let last_h_buf = ws
                    .d_last_h
                    .offset_bytes((m - 1) * dim_bytes)
                    .as_typed_ref::<u16>(&self.ws_arena, dim)?;
                let list = self.runtime.compute()?;
                self.lm_head.forward_verify_topk64(
                    &self.catalog,
                    list,
                    last_h_buf,
                    1,
                    &mut topk_vals,
                    &mut topk_ids,
                )?;
                last_h = Some(self.copy_last_h_slice_d2h(m - 1, 1)?);
            } else {
                // Keep chunk carry hidden state GPU-resident across chunks (`0` D2H/H2D syncs).
                let list = self.runtime.compute()?;
                ws.d_last_h
                    .offset_bytes((m - 1) * dim_bytes)
                    .copy_d2d_same_arena(
                        &mut self.ws_arena,
                        ws.d_mtp_h_b,
                        list,
                        dim_bytes,
                        None,
                        &[],
                    )?;
                has_carry = true;
            }
            off = end;
        }

        let last_h = last_h.ok_or_else(|| {
            EngineError::Runtime("prefill_prompt_with_mtp produced no trunk hidden state".into())
        })?;
        Ok(MtpPrefillOut {
            first_vals: topk_vals,
            first_ids: topk_ids,
            last_h,
        })
    }

    /// Runs MTP sync on `pending` and returns `out_h_dev_addr` for Depth-1 (using KV-only
    /// population for prefix tokens `0..len-1` so only the final token runs cold CPU MoE).
    fn sync_pending_mtp_and_draft_first(
        &mut self,
        pending: PendingMtpSync,
        readout: MtpReadout<'_>,
    ) -> Result<DevSlice, EngineError> {
        let (dim_bytes, ws) = ((self.cfg.hidden_size as usize) * 2, self.ws.s);
        match pending {
            PendingMtpSync::OnDeviceLastH {
                pos_start,
                tokens,
                len,
            } => {
                if len > 1 {
                    self.prefill_mtp_kv_only(&tokens[..len - 1], ws.d_last_h, pos_start)?;
                }
                let _ = self.forward_mtp_device(
                    &tokens[len - 1..len],
                    ws.d_last_h.offset_bytes((len - 1) * dim_bytes),
                    ws.d_mtp_h_a,
                    pos_start + len - 1,
                    readout,
                )?;
                Ok(ws.d_mtp_h_a)
            }
            PendingMtpSync::OnHost {
                pos_start,
                tokens,
                h_f16,
            } => {
                let total = tokens.len();
                let prefix_len = total.checked_sub(1).ok_or_else(|| {
                    EngineError::Runtime("PendingMtpSync::OnHost must be non-empty".into())
                })?;
                let mut off = 0usize;
                while off < prefix_len {
                    let end = (off + self.prefill_chunk_m).min(prefix_len);
                    self.upload_host_h_to_dev(
                        ws.d_last_h,
                        &h_f16[off * dim_bytes..end * dim_bytes],
                    )?;
                    self.prefill_mtp_kv_only(&tokens[off..end], ws.d_last_h, pos_start + off)?;
                    off = end;
                }
                self.upload_host_h_to_dev(
                    ws.d_mtp_h_b,
                    &h_f16[prefix_len * dim_bytes..total * dim_bytes],
                )?;
                let _ = self.forward_mtp_device(
                    &tokens[prefix_len..total],
                    ws.d_mtp_h_b,
                    ws.d_mtp_h_a,
                    pos_start + prefix_len,
                    readout,
                )?;
                Ok(ws.d_mtp_h_a)
            }
        }
    }

    /// Runs lossless speculative decoding (greedy or stochastic) using the embedded Depth-3 MoE MTP layer.
    pub(crate) fn generate_spec_mtp(
        &mut self,
        req: &GenerateRequest,
        max_gen: usize,
        on_batch: &mut dyn FnMut(&[i32]) -> bool,
    ) -> Result<CustomSpecOutput, EngineError> {
        let prompt_ids = &req.prompt_ids;
        if prompt_ids.is_empty() || max_gen == 0 {
            return Ok(CustomSpecOutput::default());
        }

        self.mtp_ctrl.reset_for_request();
        let greedy = req.sampling.is_pure_greedy();
        let mut coupled = (!greedy).then(|| {
            CoupledSampler::new(
                req.sampling.clone(),
                CoupledSamplingMode::GumbelMax,
                prompt_ids,
            )
        });
        let mut recent = initial_recent(prompt_ids, &req.sampling, max_gen);
        let mut stats = SpeculativeStats::default();

        // 1. L1 prefix restore (GDP + MTP) or clean reset + chunked trunk & MTP prefill.
        let t_pre = Instant::now();
        let (restore, carry_h) = self.restore_or_reset_for_spec(prompt_ids)?;
        let MtpPrefillOut {
            first_vals,
            first_ids,
            last_h: last_prompt_h,
        } = self.prefill_prompt_with_mtp(prompt_ids, restore.cached_tokens, carry_h)?;
        stats.prefill_ms = ms_since(t_pre);

        // Save L1 checkpoint right after prompt prefill so subsequent turns restore both GDP & MTP.
        let _ = self.save_prefix_checkpoint_impl(prompt_ids);
        if self.gdp_checkpoint_len == prompt_ids.len() {
            self.mtp_checkpoint_len = prompt_ids.len();
            self.mtp_checkpoint_h_last.clone_from(&last_prompt_h);
        }

        let cur_tok = match coupled.as_mut() {
            Some(c) => {
                let t = c.sample_from_topk(prompt_ids.len() - 1, &first_vals, &first_ids);
                recent.push(t);
                t
            }
            None => first_ids[0],
        };

        let mut lookup = PromptLookupIndex::new();
        let mut idx = SpecIndexes::prompt_lookup_only(&mut lookup, false);
        let mut generated = Vec::with_capacity(max_gen);
        idx.begin(prompt_ids, &mut generated, cur_tok);
        let keep_going = on_batch(&[cur_tok]);
        if !keep_going {
            stats.cancelled = true;
        }
        if !keep_going || req.is_eos_token(cur_tok) || generated.len() >= max_gen {
            return Ok(CustomSpecOutput {
                generated,
                stats,
                cache_tier: restore.cache_tier,
                cached_tokens: restore.cached_tokens,
                restore_ms: restore.restore_ms,
            });
        }

        // 2. Main Depth-3 MoE MTP speculative decode loop via unified `run_spec_loop`.
        let t_dec = Instant::now();
        let mtp_dynamic = self.mtp_ctrl.is_enabled();
        let mut session = (
            self,
            NemoChonkMtpState::new(
                req.sampling.penalty_window,
                mtp_dynamic,
                PendingMtpSync::OnHost {
                    pos_start: prompt_ids.len() - 1,
                    tokens: vec![cur_tok],
                    h_f16: last_prompt_h,
                },
            ),
        );
        let loop_state = SpecLoopState {
            cur_tok,
            cur_pos: prompt_ids.len(),
            max_gen,
            stops: req.stop_tokens(),
            sampler: None,
            recent: &mut recent,
            generated: &mut generated,
            stats: &mut stats,
        };
        let _ = run_spec_loop_auto(
            &mut session,
            &mut idx,
            loop_state,
            coupled.as_mut(),
            on_batch,
            || false,
        )?;

        stats.decode_ms = ms_since(t_dec);
        Ok(CustomSpecOutput {
            generated,
            stats,
            cache_tier: restore.cache_tier,
            cached_tokens: restore.cached_tokens,
            restore_ms: restore.restore_ms,
        })
    }
}

struct NemoChonkMtpState {
    penalty_window: usize,
    mtp_dynamic: bool,
    pending: Option<PendingMtpSync>,
    draft_rec: Vec<i32>,
    d_vals: [f32; LM_VERIFY_TOPK],
    d_ids: [i32; LM_VERIFY_TOPK],
    round_probs: [f32; NEMOCHONK_MTP_MAX_K],
    last_avail_k: usize,
    last_is_probe: bool,
    last_d1_ms: f64,
    last_d_self_ms: f64,
    last_d_self_steps: usize,
}

impl NemoChonkMtpState {
    fn new(penalty_window: usize, mtp_dynamic: bool, pending: PendingMtpSync) -> Self {
        Self {
            penalty_window,
            mtp_dynamic,
            pending: Some(pending),
            draft_rec: Vec::new(),
            d_vals: [0.0f32; LM_VERIFY_TOPK],
            d_ids: [0i32; LM_VERIFY_TOPK],
            round_probs: [0.0f32; NEMOCHONK_MTP_MAX_K],
            last_avail_k: 0,
            last_is_probe: false,
            last_d1_ms: 0.0,
            last_d_self_ms: 0.0,
            last_d_self_steps: 0,
        }
    }

    fn draft_readout<'a>(
        &'a mut self,
        is_sampling: bool,
        greedy_top1: &'a mut (i32, f32),
    ) -> MtpReadout<'a> {
        if is_sampling {
            MtpReadout::TopK64(&mut self.d_vals, &mut self.d_ids)
        } else {
            MtpReadout::GreedyTop1(greedy_top1)
        }
    }
}

impl NemoChonkTarget {
    fn mtp_draft_round(
        &mut self,
        st: &mut NemoChonkMtpState,
        ctx: &mut DraftRoundCtx<'_, '_, '_>,
    ) -> Result<Option<DraftedBurst>, EngineError> {
        let ctx_k = self.max_ctx.saturating_sub(ctx.cur_pos + 1);
        let avail_k = if ctx.rem_gen >= 2 && ctx_k >= 1 {
            self.mtp_draft_k.min(ctx.rem_gen - 1).min(ctx_k)
        } else {
            0
        };
        let (budget_k, is_probe) = if avail_k > 0 {
            self.mtp_ctrl.plan_max_k(avail_k)
        } else {
            (0, false)
        };
        st.last_avail_k = avail_k;
        st.last_is_probe = is_probe;
        if budget_k == 0 {
            return Ok(None);
        }

        let td0 = Instant::now();
        let is_sampling = ctx.coupled.is_some() || ctx.sampler.is_some();
        if ctx.coupled.is_none() && ctx.sampler.is_some() {
            copy_recent_window(&mut st.draft_rec, ctx.recent, st.penalty_window);
        }
        let pending = st
            .pending
            .take()
            .ok_or_else(|| EngineError::Runtime("missing pending MTP sync state".into()))?;
        let mut greedy_top1 = (0i32, 0.0f32);
        let h1_dev = self.sync_pending_mtp_and_draft_first(
            pending,
            st.draft_readout(is_sampling, &mut greedy_top1),
        )?;
        st.last_d1_ms = ms_since(td0);
        let committed_mtp_pos = self.mtp_seq_pos;

        ctx.batch[0] = ctx.cur_tok;
        let (mut k, mut d_self_ms, mut d_self_steps) = (0usize, 0.0f64, 0usize);
        let mut session = MtpDraftSession::new();
        let (mut cur_h_dev, mut write_to_b) = (h1_dev, true);

        for step in 0..budget_k {
            if step > 0 {
                let prev_tok = ctx.batch[step];
                if ctx.stops.contains(prev_tok) {
                    break;
                }
                let ts0 = Instant::now();
                let out_h = if write_to_b {
                    self.ws.s.d_mtp_h_b
                } else {
                    self.ws.s.d_mtp_h_a
                };
                let _ = self.forward_mtp_device(
                    &[prev_tok],
                    cur_h_dev,
                    out_h,
                    committed_mtp_pos + step - 1,
                    st.draft_readout(is_sampling, &mut greedy_top1),
                )?;
                d_self_ms += ms_since(ts0);
                d_self_steps += 1;
                cur_h_dev = out_h;
                write_to_b = !write_to_b;
            }

            let (tok, prob) = if is_sampling {
                sample_mtp_topk_draft(
                    ctx,
                    step,
                    (&st.d_vals, &st.d_ids),
                    &mut st.draft_rec,
                    st.penalty_window,
                )?
            } else {
                greedy_top1
            };

            let decision = if st.mtp_dynamic {
                self.mtp_ctrl.evaluate_step(&mut session, prob, budget_k)
            } else {
                DraftStepDecision::Continue
            };
            if decision == DraftStepDecision::StopDrop {
                break;
            }
            ctx.batch[step + 1] = tok;
            st.round_probs[step] = prob;
            k = step + 1;
            if decision == DraftStepDecision::StopKeep {
                break;
            }
        }
        self.mtp_seq_pos = committed_mtp_pos;
        st.last_d_self_ms = d_self_ms;
        st.last_d_self_steps = d_self_steps;

        Ok(Some(DraftedBurst {
            k,
            planned_k: budget_k,
            used_lookup: false,
        }))
    }

    fn mtp_commit_or_rollback(
        &mut self,
        st: &mut NemoChonkMtpState,
        commit: &VerifyCommit<'_>,
    ) -> Result<CommitAccounting, EngineError> {
        let emitted = commit.emitted_tokens;
        // The last token is the next input, even when it was an accepted stop.
        self.rollback_gdp_after_verify(commit.pos_before, emitted.len() - 1, commit.k)?;
        self.seq_pos = commit.pos_before + emitted.len();
        self.cached_tokens.truncate(self.seq_pos);
        let mut tokens = [0i32; MAX_VERIFY_M];
        tokens[..emitted.len()].copy_from_slice(emitted);
        st.pending = Some(PendingMtpSync::OnDeviceLastH {
            pos_start: commit.pos_before,
            tokens,
            len: emitted.len(),
        });
        Ok(CommitAccounting::VerifyAll)
    }

    fn mtp_on_spec_round_complete(
        &mut self,
        st: &NemoChonkMtpState,
        summary: &RoundReport,
        stats: &mut SpeculativeStats,
    ) {
        stats.total_draft_proposed += summary.k;
        stats.total_draft_accepted += summary.accepted;
        stats.k_choice_counts[summary.k.min(8)] += 1;
        self.mtp_ctrl.observe_spec_round(
            &st.round_probs[..summary.k],
            summary.accepted,
            st.last_d1_ms,
            st.last_d_self_ms,
            st.last_d_self_steps,
            summary.verify_ms,
            st.last_is_probe,
        );
    }

    fn mtp_prepare_target_only_topk(
        &mut self,
        st: &mut NemoChonkMtpState,
        cur_tok: i32,
        pos: usize,
    ) -> Result<(), EngineError> {
        // Preserve any un-synced GPU hidden state before `forward_verify_topk64` overwrites `d_last_h`.
        match st.pending.take() {
            Some(PendingMtpSync::OnDeviceLastH {
                pos_start,
                tokens,
                len,
            }) => {
                let h = self.copy_last_h_slice_d2h(0, len)?;
                st.pending = Some(PendingMtpSync::OnHost {
                    pos_start,
                    tokens: tokens[..len].to_vec(),
                    h_f16: h,
                });
            }
            other => st.pending = other,
        }
        self.forward_verify_topk64(&[cur_tok], pos, &mut st.d_vals, &mut st.d_ids)
    }

    fn mtp_on_target_only_step(
        &mut self,
        st: &NemoChonkMtpState,
        step_ms: f64,
        stats: &mut SpeculativeStats,
    ) {
        stats.k_choice_counts[0] += 1;
        self.mtp_ctrl
            .observe_bypass_round(step_ms, st.last_avail_k > 0);
    }
}

impl SpecSession for (&mut NemoChonkTarget, NemoChonkMtpState) {
    #[inline]
    fn max_ctx(&self) -> usize {
        self.0.max_ctx
    }

    fn draft_round(
        &mut self,
        ctx: &mut DraftRoundCtx<'_, '_, '_>,
    ) -> Result<Option<DraftedBurst>, EngineError> {
        self.0.mtp_draft_round(&mut self.1, ctx)
    }

    fn verify_batch(
        &mut self,
        batch: &[i32],
        pos: usize,
        _greedy: bool,
        vvals: &mut [f32],
        vids: &mut [i32],
    ) -> Result<(), EngineError> {
        self.0.forward_verify_topk64(batch, pos, vvals, vids)
    }

    fn commit_or_rollback(
        &mut self,
        commit: &VerifyCommit<'_>,
    ) -> Result<CommitAccounting, EngineError> {
        self.0.mtp_commit_or_rollback(&mut self.1, commit)
    }

    fn decode_target_only_step(
        &mut self,
        cur_tok: i32,
        pos: usize,
        sampler: Option<&mut xedeek_runtime::sampler::TokenSampler>,
        recent: &[i32],
    ) -> Result<i32, EngineError> {
        self.0
            .mtp_prepare_target_only_topk(&mut self.1, cur_tok, pos)?;
        Ok(match sampler {
            Some(smp) => smp.sample_from_topk(&self.1.d_vals, &self.1.d_ids, recent),
            None => self.1.d_ids[0],
        })
    }

    fn decode_target_only_coupled(
        &mut self,
        cur_tok: i32,
        pos: usize,
        coupled: &mut CoupledSampler,
    ) -> Result<i32, EngineError> {
        self.0
            .mtp_prepare_target_only_topk(&mut self.1, cur_tok, pos)?;
        Ok(coupled.sample_from_topk(pos, &self.1.d_vals, &self.1.d_ids))
    }

    fn on_spec_round_complete(&mut self, summary: &RoundReport, stats: &mut SpeculativeStats) {
        self.0.mtp_on_spec_round_complete(&self.1, summary, stats);
    }

    fn on_target_only_step(
        &mut self,
        step_ms: f64,
        _emitted_tok: i32,
        _pos_after: usize,
        stats: &mut SpeculativeStats,
    ) {
        self.0.mtp_on_target_only_step(&self.1, step_ms, stats);
    }

    fn on_target_only_continue(&mut self, emitted_tok: i32) -> Result<(), EngineError> {
        let h_new = self.0.copy_last_h_slice_d2h(0, 1)?;
        if let Some(PendingMtpSync::OnHost { tokens, h_f16, .. }) = self.1.pending.as_mut() {
            tokens.push(emitted_tok);
            h_f16.extend_from_slice(&h_new);
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::causal_target::AdaptiveKMode;
    use crate::policy::{SpecGateState, SpecRuntimeGateConfig};
    use crate::spec_driver::MtpAdaptiveKController;
    use xedeek_runtime::api::StopTokens;
    use xedeek_runtime::sampler::SamplingParams;

    struct NemoChonkOfflineSpecSim {
        max_ctx: usize,
        draft_k: usize,
        draft_penalty: f32,
        ctrl: MtpAdaptiveKController,
        pending: Option<PendingMtpSync>,
        d_vals: [f32; LM_VERIFY_TOPK],
        d_ids: [i32; LM_VERIFY_TOPK],
        round_probs: [f32; NEMOCHONK_MTP_MAX_K],
        last_avail_k: usize,
        last_is_probe: bool,
        host_carry_transitions: usize,
        step_v_ms: f64,
    }

    impl NemoChonkOfflineSpecSim {
        fn new(
            prompt_len: usize,
            first_tok: i32,
            draft_penalty: f32,
            ctrl: MtpAdaptiveKController,
            step_v_ms: f64,
        ) -> Self {
            Self {
                max_ctx: 256,
                draft_k: NEMOCHONK_MTP_MAX_K,
                draft_penalty,
                ctrl,
                pending: Some(PendingMtpSync::OnHost {
                    pos_start: prompt_len - 1,
                    tokens: vec![first_tok],
                    h_f16: vec![1u8; 8],
                }),
                d_vals: [f32::NEG_INFINITY; LM_VERIFY_TOPK],
                d_ids: [0i32; LM_VERIFY_TOPK],
                round_probs: [0.0f32; NEMOCHONK_MTP_MAX_K],
                last_avail_k: 0,
                last_is_probe: false,
                host_carry_transitions: 0,
                step_v_ms,
            }
        }

        fn fill_topk(tok: i32, pos: usize, penalty: f32, vals: &mut [f32], ids: &mut [i32]) {
            vals.fill(f32::NEG_INFINITY);
            ids.fill(0);
            let base = ((tok.unsigned_abs() as usize * 11 + pos * 7 + 1) % 90) as i32 + 1;
            let cands = [
                (base, 3.4 - penalty),
                ((base + 5) % 90 + 1, 2.8),
                ((base + 13) % 90 + 1, 2.3),
                ((base + 29) % 90 + 1, 1.7),
            ];
            let mut sorted = cands;
            sorted.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
            for (i, &(id, v)) in sorted.iter().enumerate() {
                ids[i] = id;
                vals[i] = v;
            }
        }
    }

    impl SpecSession for NemoChonkOfflineSpecSim {
        fn max_ctx(&self) -> usize {
            self.max_ctx
        }

        fn draft_round(
            &mut self,
            ctx: &mut DraftRoundCtx<'_, '_, '_>,
        ) -> Result<Option<DraftedBurst>, EngineError> {
            let ctx_k = self.max_ctx.saturating_sub(ctx.cur_pos + 1);
            let avail_k = if ctx.rem_gen >= 2 && ctx_k >= 1 {
                self.draft_k.min(ctx.rem_gen - 1).min(ctx_k)
            } else {
                0
            };
            let (budget_k, is_probe) = if avail_k > 0 {
                self.ctrl.plan_max_k(avail_k)
            } else {
                (0, false)
            };
            self.last_avail_k = avail_k;
            self.last_is_probe = is_probe;
            if budget_k == 0 {
                return Ok(None);
            }
            let _consumed = self
                .pending
                .take()
                .ok_or_else(|| EngineError::Runtime("missing pending MTP sync".into()))?;
            ctx.batch[0] = ctx.cur_tok;
            let mut k = 0usize;
            let mut session = MtpDraftSession::new();
            let mut draft_rec = Vec::new();
            for step in 0..budget_k {
                Self::fill_topk(
                    ctx.batch[step],
                    ctx.cur_pos + step,
                    self.draft_penalty,
                    &mut self.d_vals,
                    &mut self.d_ids,
                );
                let (tok, prob) = if ctx.coupled.is_some() || ctx.sampler.is_some() {
                    sample_mtp_topk_draft(
                        ctx,
                        step,
                        (&self.d_vals, &self.d_ids),
                        &mut draft_rec,
                        0,
                    )?
                } else {
                    (self.d_ids[0], 0.90)
                };
                let decision = if self.ctrl.is_enabled() {
                    self.ctrl.evaluate_step(&mut session, prob, budget_k)
                } else {
                    DraftStepDecision::Continue
                };
                if decision == DraftStepDecision::StopDrop {
                    break;
                }
                ctx.batch[step + 1] = tok;
                self.round_probs[step] = prob;
                k = step + 1;
                if decision == DraftStepDecision::StopKeep {
                    break;
                }
            }
            Ok(Some(DraftedBurst {
                k,
                planned_k: budget_k,
                used_lookup: false,
            }))
        }

        fn verify_batch(
            &mut self,
            batch: &[i32],
            pos: usize,
            _greedy: bool,
            vvals: &mut [f32],
            vids: &mut [i32],
        ) -> Result<(), EngineError> {
            for (r, &tok) in batch.iter().enumerate() {
                let off = r * LM_VERIFY_TOPK;
                Self::fill_topk(
                    tok,
                    pos + r,
                    0.0,
                    &mut vvals[off..off + LM_VERIFY_TOPK],
                    &mut vids[off..off + LM_VERIFY_TOPK],
                );
            }
            Ok(())
        }

        fn commit_or_rollback(
            &mut self,
            commit: &VerifyCommit<'_>,
        ) -> Result<CommitAccounting, EngineError> {
            let mut tokens = [0i32; MAX_VERIFY_M];
            tokens[..commit.emitted_tokens.len()].copy_from_slice(commit.emitted_tokens);
            self.pending = Some(PendingMtpSync::OnDeviceLastH {
                pos_start: commit.pos_before,
                tokens,
                len: commit.emitted_tokens.len(),
            });
            Ok(CommitAccounting::VerifyAll)
        }

        fn decode_target_only_step(
            &mut self,
            cur_tok: i32,
            pos: usize,
            _sampler: Option<&mut xedeek_runtime::sampler::TokenSampler>,
            _recent: &[i32],
        ) -> Result<i32, EngineError> {
            self.spill_pending_to_host();
            Self::fill_topk(cur_tok, pos, 0.0, &mut self.d_vals, &mut self.d_ids);
            Ok(self.d_ids[0])
        }

        fn decode_target_only_coupled(
            &mut self,
            cur_tok: i32,
            pos: usize,
            coupled: &mut CoupledSampler,
        ) -> Result<i32, EngineError> {
            self.spill_pending_to_host();
            Self::fill_topk(cur_tok, pos, 0.0, &mut self.d_vals, &mut self.d_ids);
            Ok(coupled.sample_from_topk(pos, &self.d_vals, &self.d_ids))
        }

        fn on_spec_round_complete(&mut self, summary: &RoundReport, stats: &mut SpeculativeStats) {
            stats.total_draft_proposed += summary.k;
            stats.total_draft_accepted += summary.accepted;
            stats.k_choice_counts[summary.k.min(8)] += 1;
            self.ctrl.observe_spec_round(
                &self.round_probs[..summary.k],
                summary.accepted,
                4.9,
                4.5 * summary.k.saturating_sub(1) as f64,
                summary.k.saturating_sub(1),
                self.step_v_ms,
                self.last_is_probe,
            );
        }

        fn on_target_only_step(
            &mut self,
            _step_ms: f64,
            _emitted_tok: i32,
            _pos_after: usize,
            stats: &mut SpeculativeStats,
        ) {
            stats.k_choice_counts[0] += 1;
            self.ctrl.observe_bypass_round(39.0, self.last_avail_k > 0);
        }

        fn on_target_only_continue(&mut self, emitted_tok: i32) -> Result<(), EngineError> {
            if let Some(PendingMtpSync::OnHost { tokens, h_f16, .. }) = self.pending.as_mut() {
                tokens.push(emitted_tok);
                h_f16.extend_from_slice(&[2u8; 8]);
            }
            Ok(())
        }
    }

    impl NemoChonkOfflineSpecSim {
        fn spill_pending_to_host(&mut self) {
            match self.pending.take() {
                Some(PendingMtpSync::OnDeviceLastH {
                    pos_start,
                    tokens,
                    len,
                }) => {
                    self.host_carry_transitions += 1;
                    self.pending = Some(PendingMtpSync::OnHost {
                        pos_start,
                        tokens: tokens[..len].to_vec(),
                        h_f16: vec![1u8; len * 8],
                    });
                }
                other => self.pending = other,
            }
        }
    }

    fn nemochonk_target_only_topk_seq(
        prompt: &[i32],
        max_gen: usize,
        sampling: &SamplingParams,
    ) -> Vec<i32> {
        let (mut vals, mut ids) = ([f32::NEG_INFINITY; LM_VERIFY_TOPK], [0i32; LM_VERIFY_TOPK]);
        let mut coupled = (!sampling.is_pure_greedy())
            .then(|| CoupledSampler::new(sampling.clone(), CoupledSamplingMode::GumbelMax, prompt));
        NemoChonkOfflineSpecSim::fill_topk(
            *prompt.last().unwrap(),
            prompt.len() - 1,
            0.0,
            &mut vals,
            &mut ids,
        );
        let first = match coupled.as_mut() {
            Some(c) => c.sample_from_topk(prompt.len() - 1, &vals, &ids),
            None => ids[0],
        };
        let mut out = vec![first];
        let (mut cur, mut pos) = (first, prompt.len());
        while out.len() < max_gen {
            NemoChonkOfflineSpecSim::fill_topk(cur, pos, 0.0, &mut vals, &mut ids);
            let next = match coupled.as_mut() {
                Some(c) => c.sample_from_topk(pos, &vals, &ids),
                None => ids[0],
            };
            out.push(next);
            cur = next;
            pos += 1;
        }
        out
    }

    fn run_nemochonk_sim(
        prompt: &[i32],
        max_gen: usize,
        sampling: &SamplingParams,
        draft_penalty: f32,
        ctrl: MtpAdaptiveKController,
        step_v_ms: f64,
    ) -> (Vec<i32>, SpeculativeStats, NemoChonkOfflineSpecSim) {
        let (mut vals, mut ids) = ([f32::NEG_INFINITY; LM_VERIFY_TOPK], [0i32; LM_VERIFY_TOPK]);
        let mut coupled = (!sampling.is_pure_greedy())
            .then(|| CoupledSampler::new(sampling.clone(), CoupledSamplingMode::GumbelMax, prompt));
        let mut recent = initial_recent(prompt, sampling, max_gen);
        NemoChonkOfflineSpecSim::fill_topk(
            *prompt.last().unwrap(),
            prompt.len() - 1,
            0.0,
            &mut vals,
            &mut ids,
        );
        let first = match coupled.as_mut() {
            Some(c) => {
                let t = c.sample_from_topk(prompt.len() - 1, &vals, &ids);
                recent.push(t);
                t
            }
            None => ids[0],
        };
        let mut sim =
            NemoChonkOfflineSpecSim::new(prompt.len(), first, draft_penalty, ctrl, step_v_ms);
        let mut lookup = PromptLookupIndex::new();
        let mut idx = SpecIndexes::prompt_lookup_only(&mut lookup, false);
        let mut generated = Vec::with_capacity(max_gen);
        let mut stats = SpeculativeStats::default();
        idx.begin(prompt, &mut generated, first);
        let st = SpecLoopState {
            cur_tok: first,
            cur_pos: prompt.len(),
            max_gen,
            stops: StopTokens::new(-1, &[]),
            sampler: None,
            recent: &mut recent,
            generated: &mut generated,
            stats: &mut stats,
        };
        let _ = run_spec_loop_auto(&mut sim, &mut idx, st, coupled.as_mut(), |_| true, || false)
            .unwrap();
        (generated, stats, sim)
    }

    #[test]
    fn nemochonk_mtp_coupled_sampling_parity_and_spec_gate_host_carry_bypass() {
        let (prompt, max_gen) = ([7, 13, 19, 23, 29], 24);
        let sampling = SamplingParams {
            temperature: 1.10,
            top_p: 0.95,
            top_k: 32,
            repetition_penalty: 1.12,
            penalty_window: 16,
            seed: 0xC00C_95B0,
            ..SamplingParams::greedy()
        };
        let expected = nemochonk_target_only_topk_seq(&prompt, max_gen, &sampling);

        // 1. Coupled stochastic MTP with mild draft shift matches target-only Top-64 trajectory bit-exact.
        let ctrl_ok = MtpAdaptiveKController::new(AdaptiveKMode::Calibrated, 3)
            .with_initial_timings(39.0, 55.0, 14.0, 4.9, 4.5);
        let (gen_ok, stats_ok, _) =
            run_nemochonk_sim(&prompt, max_gen, &sampling, 0.25, ctrl_ok, 55.0);
        assert_eq!(gen_ok, expected);
        assert!(stats_ok.total_draft_accepted > 0);

        // 2. High-rejection draft trips SpecRuntimeGate -> PendingMtpSync spills GPU->Host across
        //    ordinary M=1 bypass steps while preserving 100% lossless coupled token parity.
        let ctrl_trip = MtpAdaptiveKController::new(AdaptiveKMode::Calibrated, 3)
            .with_initial_timings(39.0, 55.0, 14.0, 4.9, 4.5)
            .with_gate_config(SpecRuntimeGateConfig {
                max_k: 3,
                min_k: 1,
                baseline_itl_ms: Some(39.0),
                min_warmup_rounds: 2,
                consec_zero_trip: 3,
                cooldown_steps: 4,
                max_reprobe_failures: 1,
                ..SpecRuntimeGateConfig::default()
            });
        let (gen_trip, stats_trip, sim_trip) =
            run_nemochonk_sim(&prompt, max_gen, &sampling, 5.0, ctrl_trip, 75.0);
        assert_eq!(gen_trip, expected);
        assert!(sim_trip.host_carry_transitions >= 1);
        assert!(stats_trip.k_choice_counts[0] >= 4);
        assert!(matches!(
            sim_trip.ctrl.gate_state(),
            SpecGateState::CircuitOpen { .. } | SpecGateState::Disabled
        ));

        // 3. Greedy fast path (temperature == 0) remains bit-exact with zero CoupledSampler overhead.
        let greedy = SamplingParams::greedy();
        let expected_greedy = nemochonk_target_only_topk_seq(&prompt, 16, &greedy);
        let ctrl_g = MtpAdaptiveKController::new(AdaptiveKMode::Off, 3)
            .with_initial_timings(39.0, 55.0, 14.0, 4.9, 4.5);
        let (gen_g, stats_g, _) = run_nemochonk_sim(&prompt, 16, &greedy, 0.0, ctrl_g, 55.0);
        assert_eq!(gen_g, expected_greedy);
        assert_eq!(stats_g.total_draft_accepted, stats_g.total_draft_proposed);
    }
}
