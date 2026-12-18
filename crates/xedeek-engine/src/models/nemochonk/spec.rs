//! Embedded Depth-3 MoE MTP (`mtp_layers.0`) lossless speculative decoding for [`NemoChonkTarget`].
//!
//! Combines:
//! - GPU-resident hidden-state handoff (`ws.d_last_h` -> `ws.d_mtp_h_a` <-> `ws.d_mtp_h_b`) with
//!   zero per-step hidden D2H/H2D roundtrips in the decode loop
//! - Exact `O(1)` async D2D GDP `rec_state` + `conv_state` rollback (`~0.06 ms`)
//! - L1 prefix cache restoration preserving both GDP checkpoints and MTP KV + `h_last`
//! - Lossless greedy and stochastic Leviathan verification via [`crate::spec_driver::verify_round`]
//! - Dual-loop Bellman optimal-stopping dynamic burst length (`k in 0..=3`) via
//!   [`crate::flash_next::verify::mtp_k::MtpAdaptiveKController`]

use std::time::Instant;

use xedeek_runtime::api::GenerateRequest;
use xedeek_runtime::sampler::DraftDist;

use crate::causal_target::{CustomSpecOutput, PrefixRestore, SpeculativeStats, MAX_VERIFY_M};
use crate::flash_next::verify::mtp_k::{DraftStepDecision, MtpDraftSession};
use crate::lm_head::LM_VERIFY_TOPK;
use crate::policy::PromptLookupIndex;
use crate::spec_driver::{
    copy_recent_window, initial_recent, is_eos_tok, ms_since, new_sampler, verify_round,
    SpecIndexes,
};
use crate::EngineError;

use super::state::{NemoChonkTarget, NEMOCHONK_MTP_MAX_K};

#[inline]
fn topk_top1_prob(vals: &[f32]) -> f32 {
    if vals.is_empty() || !vals[0].is_finite() {
        return 0.0;
    }
    let max_v = vals[0];
    let sum: f64 = vals
        .iter()
        .filter(|v| v.is_finite())
        .map(|&v| f64::from(v - max_v).exp())
        .sum();
    (1.0 / sum.max(1.0)) as f32
}

struct MtpPrefillOut {
    first_vals: [f32; LM_VERIFY_TOPK],
    first_ids: [i32; LM_VERIFY_TOPK],
    last_h: Vec<u8>,
}

/// Pending true trunk `(token, hidden)` pairs waiting to be fed into MTP before the next draft.
enum PendingMtpSync {
    /// Lives directly in `ws.d_last_h[0..len]` on GPU (zero copy).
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
    fn copy_last_h_slice_d2h(
        &mut self,
        token_offset: usize,
        count: usize,
    ) -> Result<Vec<u8>, EngineError> {
        let dim = self.cfg.hidden_size as usize;
        let bytes = count * dim * 2;
        let list = self.runtime.compute()?;
        self.ws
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

    fn upload_host_h_to_dev(
        &mut self,
        dst: crate::causal_target::DevSlice,
        h_f16: &[u8],
    ) -> Result<(), EngineError> {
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
        let restore = if max_restore > 0
            && self.mtp_checkpoint_len > 0
            && self.mtp_checkpoint_len == self.gdp_checkpoint_len
            && self.mtp_checkpoint_h_last.len() == dim_bytes
        {
            let r = self.try_restore_prefix_impl(prompt_ids, max_restore)?;
            if r.cached_tokens == self.mtp_checkpoint_len && r.cached_tokens < prompt_ids.len() {
                self.mtp_seq_pos = r.cached_tokens - 1;
                (r, Some(self.mtp_checkpoint_h_last.clone()))
            } else {
                self.reset_recurrent_and_kv_state()?;
                (PrefixRestore::default(), None)
            }
        } else {
            self.reset_recurrent_and_kv_state()?;
            (PrefixRestore::default(), None)
        };
        Ok(restore)
    }

    /// Prefills `prompt_ids[start_off..]` in trunk AND MTP (keeping MTP KV aligned through `P - 1`),
    /// returning first-token Top-64 logits/IDs and the final trunk hidden state vector.
    fn prefill_prompt_with_mtp(
        &mut self,
        prompt_ids: &[i32],
        start_off: usize,
        mut carry_h_f16: Option<Vec<u8>>,
    ) -> Result<MtpPrefillOut, EngineError> {
        let dim = self.cfg.hidden_size as usize;
        let chunk_m = self.prefill_chunk_m;
        let total = prompt_ids.len();
        let mut off = start_off;
        let mut topk_vals = [0.0f32; LM_VERIFY_TOPK];
        let mut topk_ids = [0i32; LM_VERIFY_TOPK];

        while off < total {
            let end = (off + chunk_m).min(total);
            let chunk = &prompt_ids[off..end];
            let m = chunk.len();
            let is_last = end == total;

            let _ = self.run_trunk_and_readout(chunk, off, true, false, &[])?;

            if let Some(prev_h) = carry_h_f16.take() {
                self.upload_host_h_to_dev(self.ws.d_mtp_h_b, &prev_h)?;
                let _ = self.forward_mtp_device(
                    &[chunk[0]],
                    self.ws.d_mtp_h_b.addr,
                    self.ws.d_mtp_h_a.addr,
                    off - 1,
                    None,
                )?;
            }
            if m > 1 {
                let _ = self.forward_mtp_device(
                    &chunk[1..],
                    self.ws.d_last_h.addr,
                    self.ws.d_mtp_h_a.addr,
                    off,
                    None,
                )?;
            }

            if is_last {
                let last_h_addr = self.ws.d_last_h.offset_bytes((m - 1) * dim * 2).addr;
                let list = self.runtime.compute()?;
                self.lm_head.forward_verify_topk64(
                    &self.catalog,
                    list,
                    last_h_addr,
                    1,
                    &mut topk_vals,
                    &mut topk_ids,
                )?;
            }

            carry_h_f16 = Some(self.copy_last_h_slice_d2h(m - 1, 1)?);
            off = end;
        }

        let last_h = carry_h_f16.ok_or_else(|| {
            EngineError::Runtime("prefill_prompt_with_mtp produced no trunk hidden state".into())
        })?;
        Ok(MtpPrefillOut {
            first_vals: topk_vals,
            first_ids: topk_ids,
            last_h,
        })
    }

    /// Runs MTP sync on `pending` and returns `(d1_topk_vals, d1_topk_ids, out_h_dev_addr)` for Depth-1.
    fn sync_pending_mtp_and_draft_first(
        &mut self,
        pending: PendingMtpSync,
        out_vals: &mut [f32; LM_VERIFY_TOPK],
        out_ids: &mut [i32; LM_VERIFY_TOPK],
    ) -> Result<u64, EngineError> {
        let dim = self.cfg.hidden_size as usize;
        match pending {
            PendingMtpSync::OnDeviceLastH {
                pos_start,
                tokens,
                len,
            } => {
                let _ = self.forward_mtp_device(
                    &tokens[..len],
                    self.ws.d_last_h.addr,
                    self.ws.d_mtp_h_a.addr,
                    pos_start,
                    Some((out_vals, out_ids)),
                )?;
                Ok(self.ws.d_mtp_h_a.offset_bytes((len - 1) * dim * 2).addr)
            }
            PendingMtpSync::OnHost {
                pos_start,
                tokens,
                h_f16,
            } => {
                let total = tokens.len();
                let chunk_m = self.prefill_chunk_m;
                let mut off = 0usize;
                let mut last_len = 1usize;
                while off < total {
                    let end = (off + chunk_m).min(total);
                    let len = end - off;
                    let is_last = end == total;
                    let slice_bytes = &h_f16[off * dim * 2..end * dim * 2];
                    if len == 1 {
                        self.upload_host_h_to_dev(self.ws.d_mtp_h_b, slice_bytes)?;
                        let _ = self.forward_mtp_device(
                            &tokens[off..end],
                            self.ws.d_mtp_h_b.addr,
                            self.ws.d_mtp_h_a.addr,
                            pos_start + off,
                            is_last.then_some((out_vals.as_mut_slice(), out_ids.as_mut_slice())),
                        )?;
                    } else {
                        self.upload_host_h_to_dev(self.ws.d_last_h, slice_bytes)?;
                        let _ = self.forward_mtp_device(
                            &tokens[off..end],
                            self.ws.d_last_h.addr,
                            self.ws.d_mtp_h_a.addr,
                            pos_start + off,
                            is_last.then_some((out_vals.as_mut_slice(), out_ids.as_mut_slice())),
                        )?;
                    }
                    last_len = len;
                    off = end;
                }
                Ok(self
                    .ws
                    .d_mtp_h_a
                    .offset_bytes((last_len - 1) * dim * 2)
                    .addr)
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
        let mut sampler = new_sampler(req);
        let mut recent = initial_recent(prompt_ids, &req.sampling, max_gen);
        let mut draft_rec = Vec::new();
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

        let mut cur_tok = match sampler.as_mut() {
            Some(smp) => {
                let t = smp.sample_from_topk(&first_vals, &first_ids, &recent);
                recent.push(t);
                t
            }
            None => first_ids[0],
        };

        let mut lookup = PromptLookupIndex::new();
        let mut idx = SpecIndexes::prompt_lookup_only(&mut lookup, false);
        let mut generated = Vec::with_capacity(max_gen);
        idx.begin(prompt_ids, &mut generated, cur_tok);
        stats.total_emitted = 1;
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

        // 2. Main Depth-3 MoE MTP speculative decode loop.
        let t_dec = Instant::now();
        let mut cur_pos = prompt_ids.len();
        let mut pending = PendingMtpSync::OnHost {
            pos_start: prompt_ids.len() - 1,
            tokens: vec![cur_tok],
            h_f16: last_prompt_h,
        };
        let mut batch = [0i32; MAX_VERIFY_M];
        let mut ddists = [DraftDist::default(); MAX_VERIFY_M];
        let mut d_vals = [0.0f32; LM_VERIFY_TOPK];
        let mut d_ids = [0i32; LM_VERIFY_TOPK];
        let mut v_vals = [0.0f32; (NEMOCHONK_MTP_MAX_K + 1) * LM_VERIFY_TOPK];
        let mut v_ids = [0i32; (NEMOCHONK_MTP_MAX_K + 1) * LM_VERIFY_TOPK];
        let mut round_probs = [0.0f32; NEMOCHONK_MTP_MAX_K];
        let mtp_dynamic = self.mtp_ctrl.is_enabled();

        while generated.len() < max_gen && cur_pos < self.max_ctx {
            let rem = max_gen - generated.len();
            let ctx_k = self.max_ctx.saturating_sub(cur_pos + 1);
            let avail_k = if rem >= 2 && ctx_k >= 1 {
                self.mtp_draft_k.min(rem - 1).min(ctx_k)
            } else {
                0
            };
            let (budget_k, is_probe) = if avail_k > 0 {
                self.mtp_ctrl.plan_max_k(avail_k)
            } else {
                (0, false)
            };

            // Bypass / final-token M=1 decode path.
            if budget_k == 0 {
                let tb0 = Instant::now();
                // Preserve any un-synced GPU hidden state before `forward_verify_topk64` overwrites `d_last_h`.
                if let PendingMtpSync::OnDeviceLastH {
                    pos_start,
                    tokens,
                    len,
                } = pending
                {
                    let h = self.copy_last_h_slice_d2h(0, len)?;
                    pending = PendingMtpSync::OnHost {
                        pos_start,
                        tokens: tokens[..len].to_vec(),
                        h_f16: h,
                    };
                }
                self.forward_verify_topk64(
                    &[cur_tok],
                    cur_pos,
                    &mut v_vals[..LM_VERIFY_TOPK],
                    &mut v_ids[..LM_VERIFY_TOPK],
                )?;
                let next_tok = match sampler.as_mut() {
                    Some(smp) => {
                        let t = smp.sample_from_topk(
                            &v_vals[..LM_VERIFY_TOPK],
                            &v_ids[..LM_VERIFY_TOPK],
                            &recent,
                        );
                        recent.push(t);
                        t
                    }
                    None => v_ids[0],
                };
                let step_ms = ms_since(tb0);
                stats.verify_ms += step_ms;
                stats.verify_rounds += 1;
                stats.k_choice_counts[0] += 1;
                stats.total_emitted += 1;
                self.mtp_ctrl.observe_bypass_round(step_ms, avail_k > 0);

                generated.push(next_tok);
                let hit_eos = req.is_eos_token(next_tok);
                if !on_batch(&[next_tok]) {
                    stats.cancelled = true;
                    break;
                }
                cur_tok = next_tok;
                cur_pos += 1;
                if hit_eos || generated.len() >= max_gen || cur_pos >= self.max_ctx {
                    break;
                }
                let h_new = self.copy_last_h_slice_d2h(0, 1)?;
                if let PendingMtpSync::OnHost { tokens, h_f16, .. } = &mut pending {
                    tokens.push(next_tok);
                    h_f16.extend_from_slice(&h_new);
                }
                continue;
            }

            // Draft 1..=budget_k tokens with embedded Depth-3 MoE MTP.
            let td0 = Instant::now();
            if !greedy {
                copy_recent_window(&mut draft_rec, &recent, req.sampling.penalty_window);
            }
            let h1_dev = self.sync_pending_mtp_and_draft_first(pending, &mut d_vals, &mut d_ids)?;
            let d1_ms = ms_since(td0);
            let committed_mtp_pos = self.mtp_seq_pos;

            batch[0] = cur_tok;
            let mut k = 0usize;
            let mut d_self_ms = 0.0f64;
            let mut d_self_steps = 0usize;
            let mut session = MtpDraftSession::new();
            let mut cur_h_dev = h1_dev;
            let mut write_to_b = true;

            for step in 0..budget_k {
                if step > 0 {
                    let prev_tok = batch[step];
                    if req.is_eos_token(prev_tok) || is_eos_tok(req.eos_id, prev_tok) {
                        break;
                    }
                    let ts0 = Instant::now();
                    let out_h_dev = if write_to_b {
                        self.ws.d_mtp_h_b.addr
                    } else {
                        self.ws.d_mtp_h_a.addr
                    };
                    let _ = self.forward_mtp_device(
                        &[prev_tok],
                        cur_h_dev,
                        out_h_dev,
                        committed_mtp_pos + step - 1,
                        Some((&mut d_vals, &mut d_ids)),
                    )?;
                    d_self_ms += ms_since(ts0);
                    d_self_steps += 1;
                    cur_h_dev = out_h_dev;
                    write_to_b = !write_to_b;
                }

                let (tok, prob) = match sampler.as_mut() {
                    Some(smp) => {
                        let dist = smp.build_draft_dist_from_topk(&d_vals, &d_ids, &draft_rec);
                        let t = smp.sample_from_draft_dist(&dist);
                        let p = dist.prob_of(t) as f32;
                        ddists[step] = dist;
                        if req.sampling.penalty_window > 0 {
                            draft_rec.push(t);
                        }
                        (t, p)
                    }
                    None => (d_ids[0], topk_top1_prob(&d_vals)),
                };

                let decision = if mtp_dynamic {
                    self.mtp_ctrl.evaluate_step(&mut session, prob, budget_k)
                } else {
                    DraftStepDecision::Continue
                };
                if decision == DraftStepDecision::StopDrop {
                    break;
                }
                batch[step + 1] = tok;
                round_probs[step] = prob;
                k = step + 1;
                if decision == DraftStepDecision::StopKeep {
                    break;
                }
            }
            self.mtp_seq_pos = committed_mtp_pos;
            stats.draft_ms += ms_since(td0);

            // Trunk batched verification (`M = k + 1 <= 4`) + exact GDP rollback if `accepted < k`.
            let m = k + 1;
            let tv0 = Instant::now();
            self.forward_verify_topk64(
                &batch[..m],
                cur_pos,
                &mut v_vals[..m * LM_VERIFY_TOPK],
                &mut v_ids[..m * LM_VERIFY_TOPK],
            )?;

            let emit_start = generated.len();
            let verified = verify_round(
                &mut idx,
                k,
                &batch,
                &v_vals[..m * LM_VERIFY_TOPK],
                &v_ids[..m * LM_VERIFY_TOPK],
                &ddists,
                sampler.as_mut(),
                &mut recent,
                &mut generated,
                max_gen,
                req.eos_id,
                cur_tok,
            );
            // Enforce secondary stop/EOS token IDs if `req.eos_ids` contains additional stop IDs.
            let mut hit_eos = verified.hit_eos;
            if let Some(rel_eos) = generated[emit_start..]
                .iter()
                .position(|&t| req.is_eos_token(t))
            {
                let cut = emit_start + rel_eos + 1;
                if cut < generated.len() {
                    let trimmed = generated.len() - cut;
                    generated.truncate(cut);
                    if !greedy {
                        recent.truncate(recent.len().saturating_sub(trimmed));
                    }
                }
                hit_eos = true;
            }
            let emitted_now = generated.len() - emit_start;
            let accepted = verified.accepted.min(emitted_now.saturating_sub(1));

            if accepted < k {
                self.rollback_gdp_after_verify(cur_pos, accepted, k)?;
            }
            self.seq_pos = cur_pos + accepted + 1;
            self.cached_tokens.truncate(self.seq_pos);

            let verify_ms = ms_since(tv0);
            stats.verify_ms += verify_ms;
            stats.verify_rounds += 1;
            stats.total_draft_proposed += k;
            stats.total_draft_accepted += accepted;
            stats.total_emitted += emitted_now;
            stats.k_choice_counts[k.min(8)] += 1;
            self.mtp_ctrl.observe_spec_round(
                &round_probs[..k],
                accepted,
                d1_ms,
                d_self_ms,
                d_self_steps,
                verify_ms,
                is_probe,
            );

            let mut commit_toks = [0i32; MAX_VERIFY_M];
            let commit_len = emitted_now.min(MAX_VERIFY_M);
            commit_toks[..commit_len]
                .copy_from_slice(&generated[emit_start..emit_start + commit_len]);
            pending = PendingMtpSync::OnDeviceLastH {
                pos_start: cur_pos,
                tokens: commit_toks,
                len: commit_len,
            };

            if !on_batch(&generated[emit_start..]) {
                stats.cancelled = true;
                break;
            }
            cur_tok = generated[generated.len() - 1];
            cur_pos += accepted + 1;
            if hit_eos {
                break;
            }
        }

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
