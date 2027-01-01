//! Batched autoregressive decode (`k = 1`) and per-slot speculative verification (`k = 1 + K`).

use xedeek_runtime::api::TokenBatch;
use xedeek_runtime::sampler::DraftDist;

use crate::causal_target::{
    requires_full_logits, send_stream_event, SpeculativeStats, MAX_VERIFY_M,
};
use crate::lm_head::LM_VERIFY_TOPK;
use crate::EngineError;

use super::slot::{ActiveSlot, SlotPhase};
use super::types::{
    BatchSlotBackend, DecodeBatchItem, DraftProposal, StepBatch, StepItem, StepItemKind,
};

struct PlannedSpecVerify {
    slot_id: usize,
    pos_start: usize,
    tokens: Vec<i32>,
    draft_dists: Vec<DraftDist>,
    used_lookup: bool,
}

/// Reusable Top-K verification/decode output scratch buffers owned by `SlotPool`.
pub(super) struct DecodeScratch {
    topk_vals: [f32; MAX_VERIFY_M * LM_VERIFY_TOPK],
    topk_ids: [i32; MAX_VERIFY_M * LM_VERIFY_TOPK],
}

impl DecodeScratch {
    pub(super) const fn new() -> Self {
        Self {
            topk_vals: [0.0f32; MAX_VERIFY_M * LM_VERIFY_TOPK],
            topk_ids: [0i32; MAX_VERIFY_M * LM_VERIFY_TOPK],
        }
    }

    pub(super) fn step_decode_and_spec<G>(
        &mut self,
        slots: &mut [Option<ActiveSlot<G>>],
        backend: &mut impl BatchSlotBackend,
        batch: &mut StepBatch,
    ) {
        let max_ctx = backend.max_ctx();
        let mut decoding_ids = [0usize; MAX_VERIFY_M];
        let n_dec = collect_decoding_slots(slots, &mut decoding_ids);
        if n_dec == 0 {
            return;
        }
        let mut remaining_budget = batch.token_budget.saturating_sub(batch.total_tokens);
        let mut spec_plans: Vec<PlannedSpecVerify> = Vec::new();
        let mut decode_inputs = [DecodeBatchItem {
            slot_id: 0,
            tok_id: 0,
            pos: 0,
        }; MAX_VERIFY_M];
        let mut decode_count = 0usize;

        for (idx, &slot_id) in decoding_ids[..n_dec].iter().enumerate() {
            if remaining_budget == 0 {
                break;
            }
            if self.try_step_slot_jump_forward(
                slots,
                backend,
                slot_id,
                n_dec,
                batch,
                &mut remaining_budget,
            ) {
                continue;
            }
            let slot_budget = remaining_budget.saturating_sub(n_dec - idx - 1).max(1);
            match try_propose_slot_spec(slots, backend, slot_id, slot_budget, max_ctx) {
                Some(Ok(prop)) => {
                    let pos = match slots[slot_id].as_ref().map(|s| &s.phase) {
                        Some(SlotPhase::Decoding { pos, .. }) => *pos,
                        _ => continue,
                    };
                    let m = prop.tokens.len();
                    remaining_budget -= m;
                    batch.total_tokens += m;
                    batch.items.push(StepItem {
                        slot_id,
                        kind: StepItemKind::SpecVerify {
                            pos_start: pos,
                            tokens: prop.tokens.clone(),
                            used_lookup: prop.used_lookup,
                        },
                    });
                    spec_plans.push(PlannedSpecVerify {
                        slot_id,
                        pos_start: pos,
                        tokens: prop.tokens,
                        draft_dists: prop.draft_dists,
                        used_lookup: prop.used_lookup,
                    });
                }
                Some(Err((cur_tok, pos))) => {
                    remaining_budget -= 1;
                    batch.total_tokens += 1;
                    batch.items.push(StepItem {
                        slot_id,
                        kind: StepItemKind::Decode {
                            tok_id: cur_tok,
                            pos,
                        },
                    });
                    decode_inputs[decode_count] = DecodeBatchItem {
                        slot_id,
                        tok_id: cur_tok,
                        pos,
                    };
                    decode_count += 1;
                }
                None => {}
            }
        }
        for plan in &spec_plans {
            self.execute_spec_verify(slots, backend, plan);
        }
        if decode_count > 0 {
            self.execute_decode_batch(slots, backend, &decode_inputs[..decode_count]);
        }
    }

    fn ingest_slot_forced_span<G>(
        &mut self,
        slots: &mut [Option<ActiveSlot<G>>],
        backend: &mut impl BatchSlotBackend,
        slot_id: usize,
        ingest: &[i32],
        pos: usize,
    ) -> Option<i32> {
        let chunk_cap = backend.max_prefill_chunk_m().max(1);
        let mut off = 0usize;
        let mut next_tok = 0i32;
        while off < ingest.len() {
            let end = (off + chunk_cap).min(ingest.len());
            let chunk = &ingest[off..end];
            if end < ingest.len() {
                if let Err(err) =
                    backend.prefill_chunk_slot(slot_id, chunk, pos + off, false, false)
                {
                    if let Some(failed) = slots[slot_id].take() {
                        failed.fail(backend, err);
                    }
                    return None;
                }
                off = end;
                continue;
            }
            let mut mask_words = Vec::new();
            let mask_stride = slots[slot_id]
                .as_mut()
                .and_then(ActiveSlot::active_bitmask_u32)
                .map(|w| {
                    mask_words.extend_from_slice(w);
                    w.len()
                });
            let masked_res = backend.prefill_chunk_slot_masked_topk64(
                slot_id,
                chunk,
                pos + off,
                &mut |dst| {
                    let stride = mask_stride?;
                    dst.clear();
                    dst.extend_from_slice(&mask_words);
                    Some(stride)
                },
                &mut self.topk_vals[..LM_VERIFY_TOPK],
                &mut self.topk_ids[..LM_VERIFY_TOPK],
            );
            match masked_res {
                Ok(true) => {
                    if let Some(slot) = slots[slot_id].as_mut() {
                        next_tok = slot.sample_masked_topk(
                            &self.topk_vals[..LM_VERIFY_TOPK],
                            &self.topk_ids[..LM_VERIFY_TOPK],
                        );
                    }
                }
                Ok(false) => {
                    match backend.prefill_chunk_slot(slot_id, chunk, pos + off, true, true) {
                        Ok((argmax, logits_opt)) => {
                            if let Some(slot) = slots[slot_id].as_mut() {
                                next_tok = match logits_opt {
                                    Some(logits) => slot.sample_masked_logits(logits),
                                    None => argmax,
                                };
                            }
                        }
                        Err(err) => {
                            if let Some(failed) = slots[slot_id].take() {
                                failed.fail(backend, err);
                            }
                            return None;
                        }
                    }
                }
                Err(err) => {
                    if let Some(failed) = slots[slot_id].take() {
                        failed.fail(backend, err);
                    }
                    return None;
                }
            }
            off = end;
        }
        Some(next_tok)
    }

    fn try_step_slot_jump_forward<G>(
        &mut self,
        slots: &mut [Option<ActiveSlot<G>>],
        backend: &mut impl BatchSlotBackend,
        slot_id: usize,
        n_dec: usize,
        batch: &mut StepBatch,
        remaining_budget: &mut usize,
    ) -> bool {
        let max_ctx = backend.max_ctx();
        let min_forced = if n_dec > 1 { 2 } else { 1 };
        let (cur_tok, pos, forced, terminated) = {
            let Some(slot) = slots[slot_id].as_mut() else {
                return false;
            };
            if !slot.has_grammar_mask() || requires_full_logits(&slot.req.sampling) {
                return false;
            }
            let SlotPhase::Decoding { cur_tok, pos, .. } = slot.phase else {
                return false;
            };
            let (forced, terminated) = slot.harvest_forced_tokens(max_ctx, min_forced);
            if forced.is_empty() {
                return false;
            }
            (cur_tok, pos, forced, terminated)
        };
        let Some(slot) = slots[slot_id].as_mut() else {
            return true;
        };
        slot.metrics.generated.extend_from_slice(&forced);
        if slot.sampler.is_some() {
            slot.recent.extend_from_slice(&forced);
        }
        slot.observe_committed(&forced);
        let send_err = !send_stream_event(
            &slot.tx,
            TokenBatch::from_tokens(forced.clone()),
            &slot.cancel,
        );
        let cancelled = send_err || slot.cancel.is_cancelled();
        if cancelled || terminated {
            if let Some(done) = slots[slot_id].take() {
                done.finish(backend, cancelled);
            }
            return true;
        }
        let mut ingest = Vec::with_capacity(1 + forced.len());
        ingest.push(cur_tok);
        ingest.extend_from_slice(&forced);
        let Some(next_tok) = self.ingest_slot_forced_span(slots, backend, slot_id, &ingest, pos)
        else {
            return true;
        };
        let consumed = ingest.len();
        *remaining_budget = remaining_budget.saturating_sub(consumed);
        batch.total_tokens += consumed;
        batch.items.push(StepItem {
            slot_id,
            kind: StepItemKind::Prefill {
                pos_start: pos,
                len: consumed,
                is_last: true,
                hit_checkpoint: false,
            },
        });
        let Some(slot) = slots[slot_id].as_mut() else {
            return true;
        };
        slot.metrics.generated.push(next_tok);
        if slot.sampler.is_some() {
            slot.recent.push(next_tok);
        }
        slot.observe_committed(&[next_tok]);
        let send_err = !send_stream_event(
            &slot.tx,
            TokenBatch::from_tokens(vec![next_tok]),
            &slot.cancel,
        );
        backend.mark_slot_step_emitted(slot_id);
        if let Some(stats) = slot.spec_stats.as_mut() {
            stats.verify_rounds += 1;
            stats.total_emitted += 1 + forced.len();
            stats.k_choice_counts[forced.len().min(8)] += 1;
        } else if let SlotPhase::Decoding { decode_steps, .. } = &mut slot.phase {
            *decode_steps += 1;
            slot.metrics.k_hist[forced.len().min(8)] += 1;
        }
        let next_pos = pos + consumed;
        if let SlotPhase::Decoding { cur_tok, pos, .. } = &mut slot.phase {
            *cur_tok = next_tok;
            *pos = next_pos;
        }
        let cancelled = send_err || slot.cancel.is_cancelled();
        if cancelled
            || slot.req.is_eos_token(next_tok)
            || (!slot.req.has_eos() && slot.is_grammar_complete())
            || slot.metrics.generated.len() >= slot.max_gen
            || next_pos >= max_ctx
        {
            if let Some(done) = slots[slot_id].take() {
                done.finish(backend, cancelled);
            }
        }
        true
    }

    fn execute_spec_verify<G>(
        &mut self,
        slots: &mut [Option<ActiveSlot<G>>],
        backend: &mut impl BatchSlotBackend,
        plan: &PlannedSpecVerify,
    ) {
        let max_ctx = backend.max_ctx();
        let m = plan.tokens.len();
        let k = m - 1;
        let Some(greedy) = slots[plan.slot_id].as_ref().map(|s| s.sampler.is_none()) else {
            return;
        };
        if let Err(err) = backend.verify_slot_spec(
            plan.slot_id,
            &plan.tokens,
            plan.pos_start,
            greedy,
            &mut self.topk_vals[..m * LM_VERIFY_TOPK],
            &mut self.topk_ids[..m * LM_VERIFY_TOPK],
        ) {
            if let Some(failed) = slots[plan.slot_id].take() {
                failed.fail(backend, err);
            }
            return;
        }
        let Some(slot) = slots[plan.slot_id].as_mut() else {
            return;
        };
        let (emitted, accepted, hit_eos) =
            verify_draft_tokens(slot, plan, &self.topk_vals, &self.topk_ids, max_ctx);
        if let Err(err) =
            backend.commit_slot_spec(plan.slot_id, plan.pos_start, &emitted, k, plan.used_lookup)
        {
            if let Some(failed) = slots[plan.slot_id].take() {
                failed.fail(backend, err);
            }
            return;
        }
        let Some(slot) = slots[plan.slot_id].as_mut() else {
            return;
        };
        if let Some(drafter) = slot.drafter.as_deref_mut() {
            drafter.on_verify_result(k, accepted, &emitted);
            drafter.observe_committed(&emitted);
        }
        let send_err = !send_stream_event(
            &slot.tx,
            TokenBatch::from_tokens(emitted.clone()),
            &slot.cancel,
        );
        backend.mark_slot_step_emitted(plan.slot_id);
        record_spec_verify_stats(slot, k, accepted, emitted.len(), plan.used_lookup);

        let next_tok = emitted.last().copied().unwrap_or(plan.tokens[0]);
        let next_pos = plan.pos_start + emitted.len();
        if let SlotPhase::Decoding { cur_tok, pos, .. } = &mut slot.phase {
            *cur_tok = next_tok;
            *pos = next_pos;
        }
        let cancelled = send_err || slot.cancel.is_cancelled();
        if cancelled
            || hit_eos
            || slot.metrics.generated.len() >= slot.max_gen
            || next_pos >= max_ctx
        {
            if let Some(done) = slots[plan.slot_id].take() {
                done.finish(backend, cancelled);
            }
        }
    }

    fn execute_decode_batch<G>(
        &mut self,
        slots: &mut [Option<ActiveSlot<G>>],
        backend: &mut impl BatchSlotBackend,
        batch: &[DecodeBatchItem],
    ) {
        let b = batch.len();
        let single_greedy = b == 1
            && slots[batch[0].slot_id]
                .as_ref()
                .is_some_and(|s| s.sampler.is_none());
        let single_greedy_tok = if single_greedy {
            match backend.decode_single_slot_greedy(batch[0]) {
                Ok(tok) => Some(tok),
                Err(err) => {
                    if let Some(slot) = slots[batch[0].slot_id].take() {
                        slot.fail(backend, EngineError::Runtime(err.to_string()));
                    }
                    return;
                }
            }
        } else {
            if let Err(err) = backend.decode_batch_slots_masked(
                batch,
                &mut |dst| prepare_batch_bitmasks(slots, batch, dst),
                &mut self.topk_vals[..b * LM_VERIFY_TOPK],
                &mut self.topk_ids[..b * LM_VERIFY_TOPK],
            ) {
                for inp in batch {
                    if let Some(slot) = slots[inp.slot_id].take() {
                        slot.fail(backend, EngineError::Runtime(err.to_string()));
                    }
                }
                return;
            }
            None
        };
        self.apply_decode_step_result(slots, backend, batch, single_greedy_tok);
    }

    fn apply_decode_step_result<G>(
        &mut self,
        slots: &mut [Option<ActiveSlot<G>>],
        backend: &mut impl BatchSlotBackend,
        batch: &[DecodeBatchItem],
        single_greedy_tok: Option<i32>,
    ) {
        let max_ctx = backend.max_ctx();
        for (bi, inp) in batch.iter().enumerate() {
            let Some(slot) = slots[inp.slot_id].as_mut() else {
                continue;
            };
            let next_tok = if let Some(tok) = single_greedy_tok {
                tok
            } else {
                let r = bi * LM_VERIFY_TOPK;
                slot.sample_masked_topk(
                    &self.topk_vals[r..r + LM_VERIFY_TOPK],
                    &self.topk_ids[r..r + LM_VERIFY_TOPK],
                )
            };
            slot.metrics.generated.push(next_tok);
            if slot.sampler.is_some() {
                slot.recent.push(next_tok);
            }
            slot.observe_committed(&[next_tok]);
            let send_err = !send_stream_event(
                &slot.tx,
                TokenBatch::from_tokens(vec![next_tok]),
                &slot.cancel,
            );
            backend.mark_slot_step_emitted(inp.slot_id);
            if let Some(stats) = slot.spec_stats.as_mut() {
                stats.verify_rounds += 1;
                stats.total_emitted += 1;
                stats.k_choice_counts[0] += 1;
            } else if let SlotPhase::Decoding { decode_steps, .. } = &mut slot.phase {
                *decode_steps += 1;
                slot.metrics.k_hist[0] += 1;
            }
            let cancelled = send_err || slot.cancel.is_cancelled();
            let next_pos = inp.pos + 1;
            if let SlotPhase::Decoding { cur_tok, pos, .. } = &mut slot.phase {
                *cur_tok = next_tok;
                *pos = next_pos;
            }
            if cancelled
                || slot.req.is_eos_token(next_tok)
                || (!slot.req.has_eos() && slot.is_grammar_complete())
                || slot.metrics.generated.len() >= slot.max_gen
                || next_pos >= max_ctx
            {
                if let Some(done) = slots[inp.slot_id].take() {
                    done.finish(backend, cancelled);
                }
            }
        }
    }
}

fn collect_decoding_slots<G>(
    slots: &[Option<ActiveSlot<G>>],
    out: &mut [usize; MAX_VERIFY_M],
) -> usize {
    let mut n = 0usize;
    for slot in slots.iter().flatten() {
        if n >= MAX_VERIFY_M {
            break;
        }
        if matches!(slot.phase, SlotPhase::Decoding { .. }) {
            out[n] = slot.slot_id;
            n += 1;
        }
    }
    n
}

fn try_propose_slot_spec<G>(
    slots: &mut [Option<ActiveSlot<G>>],
    backend: &mut impl BatchSlotBackend,
    slot_id: usize,
    slot_budget: usize,
    max_ctx: usize,
) -> Option<Result<DraftProposal, (i32, usize)>> {
    let slot = slots[slot_id].as_mut()?;
    let SlotPhase::Decoding { cur_tok, pos, .. } = slot.phase else {
        return None;
    };
    if slot.has_grammar_mask() {
        return Some(Err((cur_tok, pos)));
    }
    let policy_k = slot.draft_policy().max_draft_k().min(MAX_VERIFY_M - 1);
    let rem_gen = slot.max_gen.saturating_sub(slot.metrics.generated.len());
    let mut avail_k = policy_k
        .min(rem_gen.saturating_sub(1))
        .min(max_ctx.saturating_sub(pos + 1))
        .min(slot_budget.saturating_sub(1));
    while avail_k > 0 && !backend.can_fit_slot(slot_id, pos + 1 + avail_k) {
        avail_k -= 1;
    }
    if avail_k >= 1 {
        if let Some(drafter) = slot.drafter.as_deref_mut() {
            match drafter.propose(
                slot_id,
                cur_tok,
                pos,
                avail_k,
                &slot.recent,
                slot.sampler.as_mut(),
            ) {
                Ok(Some(p))
                    if p.tokens.len() >= 2
                        && p.tokens.len() <= 1 + avail_k
                        && p.tokens[0] == cur_tok =>
                {
                    return Some(Ok(p));
                }
                Ok(_) => {}
                Err(err) => {
                    if let Some(failed) = slots[slot_id].take() {
                        failed.fail(backend, err);
                    }
                    return None;
                }
            }
        }
    }
    Some(Err((cur_tok, pos)))
}

fn verify_draft_tokens<G>(
    slot: &mut ActiveSlot<G>,
    plan: &PlannedSpecVerify,
    topk_vals: &[f32],
    topk_ids: &[i32],
    max_ctx: usize,
) -> (Vec<i32>, usize, bool) {
    let m = plan.tokens.len();
    let k = m - 1;
    let mut emitted = Vec::with_capacity(m);
    let (mut accepted, mut all_accepted, mut hit_eos) = (0usize, true, false);
    for (i, &draft_tok) in plan.tokens[1..].iter().enumerate() {
        let r = i * LM_VERIFY_TOPK;
        let (acc, tok) = match slot.sampler.as_mut() {
            Some(smp) => {
                let dd = plan
                    .draft_dists
                    .get(i)
                    .copied()
                    .unwrap_or_else(|| DraftDist::point_mass(draft_tok));
                let res = smp.verify_draft_from_topk(
                    &topk_vals[r..r + LM_VERIFY_TOPK],
                    &topk_ids[r..r + LM_VERIFY_TOPK],
                    draft_tok,
                    &dd,
                    &slot.recent,
                );
                (res.accepted, res.token)
            }
            None => (topk_ids[r] == draft_tok, topk_ids[r]),
        };
        emitted.push(tok);
        slot.metrics.generated.push(tok);
        if slot.sampler.is_some() {
            slot.recent.push(tok);
        }
        accepted += usize::from(acc);
        hit_eos = slot.req.is_eos_token(tok);
        if !acc
            || hit_eos
            || slot.metrics.generated.len() >= slot.max_gen
            || plan.pos_start + emitted.len() >= max_ctx
        {
            all_accepted = false;
            break;
        }
    }
    if all_accepted
        && slot.metrics.generated.len() < slot.max_gen
        && plan.pos_start + emitted.len() < max_ctx
    {
        let r = k * LM_VERIFY_TOPK;
        let bonus = match slot.sampler.as_mut() {
            Some(smp) => smp.sample_from_topk(
                &topk_vals[r..r + LM_VERIFY_TOPK],
                &topk_ids[r..r + LM_VERIFY_TOPK],
                &slot.recent,
            ),
            None => topk_ids[r],
        };
        emitted.push(bonus);
        slot.metrics.generated.push(bonus);
        if slot.sampler.is_some() {
            slot.recent.push(bonus);
        }
        hit_eos = slot.req.is_eos_token(bonus);
    }
    (emitted, accepted, hit_eos)
}

fn record_spec_verify_stats<G>(
    slot: &mut ActiveSlot<G>,
    k: usize,
    accepted: usize,
    emitted_len: usize,
    used_lookup: bool,
) {
    let stats = slot.spec_stats.get_or_insert_with(|| {
        let decode_steps = match slot.phase {
            SlotPhase::Decoding { decode_steps, .. } => decode_steps,
            SlotPhase::Prefilling { .. } => 0,
        };
        let mut s = SpeculativeStats {
            prefill_ms: slot.metrics.prefill_ms,
            verify_rounds: decode_steps,
            total_emitted: slot.metrics.generated.len().saturating_sub(emitted_len + 1),
            ..Default::default()
        };
        s.k_choice_counts[0] = decode_steps as u64;
        s
    });
    stats.verify_rounds += 1;
    stats.total_draft_proposed += k;
    stats.total_draft_accepted += accepted;
    stats.total_emitted += emitted_len;
    stats.k_choice_counts[k.min(8)] += 1;
    if used_lookup {
        stats.lookup_rounds += 1;
        stats.lookup_accepted += accepted;
    }
}

fn prepare_batch_bitmasks<G>(
    slots: &mut [Option<ActiveSlot<G>>],
    batch: &[DecodeBatchItem],
    dst: &mut Vec<u32>,
) -> Option<usize> {
    let mut max_stride = 0usize;
    for inp in batch {
        if let Some(row) = slots[inp.slot_id]
            .as_mut()
            .and_then(ActiveSlot::active_bitmask_u32)
        {
            max_stride = max_stride.max(row.len());
        }
    }
    if max_stride == 0 {
        return None;
    }
    dst.clear();
    dst.resize(batch.len() * max_stride, 0u32);
    for (bi, inp) in batch.iter().enumerate() {
        let row_dst = &mut dst[bi * max_stride..(bi + 1) * max_stride];
        let row_src = slots[inp.slot_id]
            .as_mut()
            .and_then(ActiveSlot::active_bitmask_u32);
        if let Some(words) = row_src {
            row_dst[..words.len()].copy_from_slice(words);
        } else {
            row_dst.fill(u32::MAX);
        }
    }
    Some(max_stride)
}
