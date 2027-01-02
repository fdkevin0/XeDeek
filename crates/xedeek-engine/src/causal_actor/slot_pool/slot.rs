//! Per-slot lifecycle state (`ActiveSlot`, `SlotPhase`), request admission, and chunked prefill.

use std::time::Instant;

use xedeek_runtime::sampler::{StructuredOutputMask, TokenSampler};

use crate::causal_target::{
    fill_custom_spec, sample_masked_topk_with_fallback, send_stream_event, CustomSpecOutput,
    PrefixRestore, SpeculativeStats,
};
use crate::kv::MIN_EXACT_PREFIX_LEN;
use crate::multimodal::required_cached_prefix_len;
use crate::prefix_cache::rewind::lcp_with_spans;
use crate::spec_driver::harvest_forced_tokens;
use crate::EngineError;
use tokio::sync::{mpsc, oneshot};
use tokio_util::sync::CancellationToken;
use xedeek_runtime::api::{
    GenMetrics, GenerateRequest, InferenceError, MultimodalEmbedding, MultimodalSpanKey,
    PromptCachePlan, TokenBatch,
};

use super::types::{
    finish_pending, BatchSlotBackend, DraftPolicy, PendingRequest, SlotDrafter, StepBatch,
    StepItem, StepItemKind, TokenBudget,
};

pub(super) enum SlotPhase {
    Prefilling {
        cursor: usize,
        t_pre: Instant,
    },
    Decoding {
        cur_tok: i32,
        pos: usize,
        t_dec: Instant,
        decode_steps: usize,
    },
}

pub(super) struct ActiveSlot<G> {
    pub(super) slot_id: usize,
    pub(super) req: GenerateRequest,
    pub(super) max_gen: usize,
    pub(super) tx: mpsc::Sender<TokenBatch>,
    pub(super) cancel: CancellationToken,
    pub(super) reply: oneshot::Sender<Result<GenMetrics, InferenceError>>,
    pub(super) guard: G,
    pub(super) phase: SlotPhase,
    pub(super) sampler: Option<TokenSampler>,
    pub(super) mask: Option<StructuredOutputMask>,
    pub(super) pending_advance: Option<u32>,
    pub(super) recent: Vec<i32>,
    pub(super) metrics: GenMetrics,
    pub(super) spec_stats: Option<SpeculativeStats>,
    pub(super) drafter: Option<Box<dyn SlotDrafter>>,
    pub(super) multimodal_spans: Vec<MultimodalSpanKey>,
}

impl<G> ActiveSlot<G> {
    pub(super) fn is_cancelled_or_closed(&self) -> bool {
        self.cancel.is_cancelled() || self.tx.is_closed()
    }

    pub(super) const fn has_grammar_mask(&self) -> bool {
        self.mask.is_some()
    }

    pub(super) fn is_grammar_complete(&self) -> bool {
        self.mask
            .as_ref()
            .is_some_and(StructuredOutputMask::is_complete)
    }

    pub(super) fn active_bitmask_u32(&mut self) -> Option<&[u32]> {
        if let Some(tok) = self.pending_advance.take() {
            if let Some(ref mut mask) = self.mask {
                let _ = mask.advance_token(tok);
            }
        }
        self.mask
            .as_ref()
            .and_then(StructuredOutputMask::bitmask_u32)
    }

    pub(super) fn harvest_forced_tokens(
        &mut self,
        max_ctx: usize,
        min_forced: usize,
    ) -> (Vec<i32>, bool) {
        if let Some(tok) = self.pending_advance.take() {
            if let Some(ref mut mask) = self.mask {
                let _ = mask.advance_token(tok);
            }
        }
        let SlotPhase::Decoding { pos, .. } = self.phase else {
            return (Vec::new(), false);
        };
        let Some(ref mut mask) = self.mask else {
            return (Vec::new(), false);
        };
        if min_forced > 1 && mask.compute_ff_tokens().len() < min_forced {
            return (Vec::new(), false);
        }
        let rem_gen = self.max_gen.saturating_sub(self.metrics.generated.len());
        let rem_ctx = max_ctx.saturating_sub(pos);
        harvest_forced_tokens(
            mask,
            rem_gen,
            rem_ctx,
            self.req.stop_tokens(),
            self.req.has_eos(),
        )
    }

    pub(super) fn sample_masked_logits(&mut self, mut logits: Vec<f32>) -> i32 {
        if let Some(ref mask) = self.mask {
            mask.mask_logits(&mut logits);
        }
        let tok = match self.sampler.as_mut() {
            Some(smp) => smp.sample(&mut logits, &self.recent),
            None => crate::causal_target::argmax_tie_smallest(&logits),
        };
        self.record_grammar_token(tok);
        tok
    }

    pub(super) fn record_grammar_token(&mut self, tok: i32) {
        if self.mask.is_none() {
            return;
        }
        let id = tok.max(0) as u32;
        if self.req.has_eos() {
            self.pending_advance = Some(id);
        } else if let Some(ref mut mask) = self.mask {
            let _ = mask.advance_token(id);
        }
    }

    pub(super) fn sample_masked_topk(&mut self, topk_vals: &[f32], topk_ids: &[i32]) -> i32 {
        let Some(ref mut smp) = self.sampler else {
            return topk_ids[0];
        };
        let tok = sample_masked_topk_with_fallback(
            smp,
            self.mask.as_ref(),
            self.req.eos_id,
            topk_vals,
            topk_ids,
            &self.recent,
        );
        self.record_grammar_token(tok);
        tok
    }

    pub(super) fn draft_policy(&self) -> DraftPolicy {
        self.drafter
            .as_deref()
            .map_or(DraftPolicy::None, SlotDrafter::policy)
    }

    pub(super) fn observe_committed(&mut self, tokens: &[i32]) {
        if let Some(d) = self.drafter.as_deref_mut() {
            d.observe_committed(tokens);
        }
    }

    pub(super) fn finish(mut self, backend: &mut impl BatchSlotBackend, cancelled: bool) {
        backend.record_recent_prompt(&self.req.prompt_ids, &self.multimodal_spans);
        if let SlotPhase::Decoding {
            t_dec,
            decode_steps,
            ..
        } = self.phase
        {
            let decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
            if let Some(mut stats) = self.spec_stats.take() {
                stats.prefill_ms = self.metrics.prefill_ms;
                stats.decode_ms += decode_ms;
                stats.cancelled = cancelled;
                let out = CustomSpecOutput {
                    generated: std::mem::take(&mut self.metrics.generated),
                    stats,
                    cache_tier: self.metrics.cache_tier,
                    cached_tokens: self.metrics.cached_tokens.max(0) as usize,
                    restore_ms: self.metrics.prefix_restore_ms,
                };
                fill_custom_spec(&mut self.metrics, out);
            } else {
                self.metrics.decode_ms = decode_ms;
                self.metrics.verify_rounds = decode_steps;
                let emitted = self.metrics.generated.len().saturating_sub(1);
                if decode_steps > 0 {
                    let steps = decode_steps as f64;
                    self.metrics.ms_per_step = decode_ms / steps;
                    self.metrics.tokens_per_step = (emitted as f64) / steps;
                }
                self.metrics.tok_s =
                    crate::compute_decode_tok_s(self.metrics.generated.len(), decode_ms);
            }
        }
        self.metrics.cancelled = cancelled;
        let prompt_new = self
            .req
            .prompt_ids
            .len()
            .saturating_sub(self.metrics.cached_tokens.max(0) as usize);
        backend.finish_slot_metrics(self.slot_id, &mut self.metrics, prompt_new);
        let _ = backend.reset_slot(self.slot_id);
        drop(self.guard);
        let _ = self.reply.send(Ok(self.metrics));
    }

    pub(super) fn fail(self, backend: &mut impl BatchSlotBackend, err: EngineError) {
        backend.discard_slot_metrics(self.slot_id);
        let _ = backend.reset_slot(self.slot_id);
        drop(self.guard);
        let _ = self.reply.send(Err(err.into_server_error()));
    }
}

fn prepare_slot_admission(
    backend: &mut impl BatchSlotBackend,
    slot_id: usize,
    req: &mut GenerateRequest,
    max_gen: usize,
    need_logits: bool,
    allow_l1: bool,
) -> Result<
    (
        PrefixRestore,
        Vec<MultimodalSpanKey>,
        Option<StructuredOutputMask>,
    ),
    EngineError,
> {
    req.multimodal_inputs.sort_by_key(|m| m.token_offset);
    let spans: Vec<MultimodalSpanKey> = req
        .multimodal_inputs
        .iter()
        .map(MultimodalEmbedding::span_key)
        .collect();
    let outcome =
        backend.try_restore_prefix_slot(slot_id, &req.prompt_ids, &spans, need_logits, allow_l1)?;
    let required = required_cached_prefix_len(&req.multimodal_inputs);
    if required > outcome.cached_tokens {
        return Err(EngineError::MultimodalPrefixEvicted {
            required,
            actual: outcome.cached_tokens,
        });
    }
    let mask = backend.create_structured_mask(&req.sampling.response_format, req.eos_id)?;
    if !req.multimodal_inputs.is_empty() {
        backend.set_multimodal_inputs_slot(
            slot_id,
            req.prompt_ids.len(),
            max_gen,
            req.multimodal_inputs.clone(),
        )?;
    }
    Ok((outcome, spans, mask))
}

pub(super) fn admit_one_slot<G>(
    slots: &mut [Option<ActiveSlot<G>>],
    backend: &mut impl BatchSlotBackend,
    slot_id: usize,
    mut item: PendingRequest<G>,
    max_gen: usize,
    allow_l1: bool,
) {
    let max_ctx = backend.max_ctx();
    let prompt_len = item.req.prompt_ids.len();
    let greedy = item.req.sampling.is_pure_greedy();
    if !allow_l1 {
        backend.invalidate_l1();
    }
    let t_pre = Instant::now();
    backend.begin_slot_metrics(slot_id);
    let (outcome, multimodal_spans, mask) =
        match prepare_slot_admission(backend, slot_id, &mut item.req, max_gen, !greedy, allow_l1) {
            Ok(v) => v,
            Err(err) => {
                backend.discard_slot_metrics(slot_id);
                let _ = backend.reset_slot(slot_id);
                finish_pending(item, Err(err.into_server_error()));
                return;
            }
        };

    let mut drafter = backend.attach_slot_drafter(slot_id, &item.req);
    if let Some(d) = drafter.as_deref_mut() {
        if outcome.cached_tokens > 0 {
            d.observe_committed(&item.req.prompt_ids[..outcome.cached_tokens]);
        }
    }

    let mut metrics = GenMetrics {
        cache_tier: outcome.cache_tier,
        cached_tokens: outcome.cached_tokens as i32,
        prefix_restore_ms: outcome.restore_ms,
        ..Default::default()
    };
    let sampler = (!greedy).then(|| TokenSampler::new(item.req.sampling.clone()));
    let mut recent = if greedy {
        Vec::new()
    } else {
        item.req.prompt_ids.clone()
    };

    let phase = if outcome.cached_tokens == prompt_len {
        let first_tok = outcome.exact_next_token.unwrap_or(0);
        metrics.prefill_ms = outcome.restore_ms;
        metrics.generated.push(first_tok);
        if !greedy {
            recent.push(first_tok);
        }
        if let Some(d) = drafter.as_deref_mut() {
            d.observe_committed(&[first_tok]);
        }
        let send_err = !send_stream_event(
            &item.tx,
            TokenBatch::from_tokens(vec![first_tok]),
            &item.cancel,
        );
        backend.mark_slot_first_token(slot_id, outcome.cached_tokens, 0);
        let cancelled = send_err || item.cancel.is_cancelled();
        if cancelled
            || item.req.is_eos_token(first_tok)
            || metrics.generated.len() >= max_gen
            || prompt_len >= max_ctx
        {
            backend.record_recent_prompt(&item.req.prompt_ids, &multimodal_spans);
            metrics.cancelled = cancelled;
            backend.finish_slot_metrics(slot_id, &mut metrics, 0);
            let _ = backend.reset_slot(slot_id);
            finish_pending(item, Ok(metrics));
            return;
        }
        SlotPhase::Decoding {
            cur_tok: first_tok,
            pos: prompt_len,
            t_dec: Instant::now(),
            decode_steps: 0,
        }
    } else {
        SlotPhase::Prefilling {
            cursor: outcome.cached_tokens,
            t_pre,
        }
    };
    slots[slot_id] = Some(ActiveSlot {
        slot_id,
        req: item.req,
        max_gen,
        tx: item.tx,
        cancel: item.cancel,
        reply: item.reply,
        guard: item.guard,
        phase,
        sampler,
        mask,
        pending_advance: None,
        recent,
        metrics,
        spec_stats: None,
        drafter,
        multimodal_spans,
    });
}

fn find_peer_radix_checkpoint<G>(
    slots: &[Option<ActiveSlot<G>>],
    slot_id: usize,
    cursor: usize,
    backend: &impl BatchSlotBackend,
) -> Option<usize> {
    let active = slots[slot_id].as_ref()?;
    let prompt_len = active.req.prompt_ids.len();
    let mut best: Option<usize> = None;
    let mut consider = |raw: usize| {
        if raw > cursor && raw >= MIN_EXACT_PREFIX_LEN && raw < prompt_len {
            let aligned = backend.align_radix_checkpoint(raw, prompt_len);
            if aligned > cursor && aligned >= MIN_EXACT_PREFIX_LEN && aligned < prompt_len {
                best = Some(best.map_or(aligned, |b| b.min(aligned)));
            }
        }
    };
    consider(active.req.cache_plan.sys_prefix_len);
    for other in slots.iter().flatten() {
        if other.slot_id == slot_id
            || !matches!(other.phase, SlotPhase::Prefilling { cursor: 0, .. })
        {
            continue;
        }
        let raw = lcp_with_spans(
            &active.req.prompt_ids,
            &active.multimodal_spans,
            &other.req.prompt_ids,
            &other.multimodal_spans,
        )
        .min(prompt_len.saturating_sub(1));
        consider(raw);
    }
    best
}

enum DeferredShare {
    Continue(usize),
    Finished,
}

fn try_deferred_radix_share<G>(
    slots: &mut [Option<ActiveSlot<G>>],
    backend: &mut impl BatchSlotBackend,
    slot_id: usize,
    cursor: usize,
    t_pre: Instant,
) -> DeferredShare {
    let Some(slot) = slots[slot_id].as_mut() else {
        return DeferredShare::Finished;
    };
    if cursor != 0 || slot.metrics.cached_tokens != 0 {
        return DeferredShare::Continue(cursor);
    }
    let (prompt_len, greedy) = (slot.req.prompt_ids.len(), slot.sampler.is_none());
    match backend.try_share_radix_prefix_slot(
        slot_id,
        &slot.req.prompt_ids,
        &slot.multimodal_spans,
        !greedy,
    ) {
        Ok(outcome) if outcome.cached_tokens > 0 => {
            slot.metrics.cache_tier = outcome.cache_tier;
            slot.metrics.cached_tokens = outcome.cached_tokens as i32;
            slot.metrics.prefix_restore_ms += outcome.restore_ms;
            let restored_end = outcome.cached_tokens.min(prompt_len);
            let restored_toks = slot.req.prompt_ids[..restored_end].to_vec();
            slot.observe_committed(&restored_toks);
            if restored_end == prompt_len {
                finish_prefill_first_token(
                    slots,
                    backend,
                    slot_id,
                    t_pre,
                    outcome.exact_next_token.unwrap_or(0),
                    None,
                    false,
                );
                return DeferredShare::Finished;
            }
            slot.phase = SlotPhase::Prefilling {
                cursor: restored_end,
                t_pre,
            };
            DeferredShare::Continue(restored_end)
        }
        Ok(_) => DeferredShare::Continue(cursor),
        Err(err) => {
            if let Some(failed) = slots[slot_id].take() {
                failed.fail(backend, err);
            }
            DeferredShare::Finished
        }
    }
}

fn plan_prefill_chunk_take(
    prompt_len: usize,
    cursor: usize,
    chunk_limit: usize,
    cache_plan: &PromptCachePlan,
    save_mid_cp: bool,
    peer_radix_cp: Option<usize>,
) -> (usize, bool, bool) {
    let mut take = (prompt_len - cursor).min(chunk_limit);
    let mut hit_cp = if save_mid_cp {
        let next_cp = crate::kv::build_checkpoints(prompt_len, cursor, 0, cache_plan)
            .into_iter()
            .next();
        if let Some(cp) = next_cp.filter(|&cp| cp <= cursor + take) {
            take = cp - cursor;
            true
        } else {
            false
        }
    } else {
        false
    };
    let hit_radix_cp = if let Some(cp) =
        peer_radix_cp.filter(|&cp| cp > cursor && cp <= cursor + take && cp < prompt_len)
    {
        if cp < cursor + take {
            hit_cp = false;
        }
        take = cp - cursor;
        true
    } else {
        false
    };
    (take, hit_cp, hit_radix_cp)
}

fn commit_prefill_chunk_progress<G>(
    slot: &mut ActiveSlot<G>,
    backend: &mut impl BatchSlotBackend,
    (slot_id, cursor, take): (usize, usize, usize),
    (is_last, hit_cp, hit_radix_cp): (bool, bool, bool),
    t_pre: Instant,
) -> bool {
    let chunk_end = cursor + take;
    if let Some(d) = slot.drafter.as_deref_mut() {
        d.observe_committed(&slot.req.prompt_ids[cursor..chunk_end]);
    }
    if hit_cp && !is_last {
        let _ = backend.save_prefix_checkpoint_slot(
            slot_id,
            &slot.req.prompt_ids[..chunk_end],
            &slot.multimodal_spans,
            None,
            &slot.req.cache_plan,
        );
    } else if hit_radix_cp && !is_last {
        // `has_cache_key: true, allow_nvme_spill: false` pins L1 Radix only (zero L2 NVMe I/O).
        let radix_only = PromptCachePlan {
            has_cache_key: true,
            allow_nvme_spill: false,
            ..PromptCachePlan::default()
        };
        let _ = backend.save_prefix_checkpoint_slot(
            slot_id,
            &slot.req.prompt_ids[..chunk_end],
            &slot.multimodal_spans,
            None,
            &radix_only,
        );
    }
    if !is_last {
        slot.phase = SlotPhase::Prefilling {
            cursor: chunk_end,
            t_pre,
        };
        return false;
    }
    true
}

pub(super) fn step_one_prefill_chunk<G>(
    slots: &mut [Option<ActiveSlot<G>>],
    budget: TokenBudget,
    backend: &mut impl BatchSlotBackend,
    batch: &mut StepBatch,
) {
    let decoding_count = slots
        .iter()
        .flatten()
        .filter(|s| matches!(s.phase, SlotPhase::Decoding { .. }))
        .count();
    let Some(slot_id) = slots.iter().position(|s| {
        matches!(
            s.as_ref().map(|a| &a.phase),
            Some(SlotPhase::Prefilling { .. })
        )
    }) else {
        return;
    };
    // Reserve 1 token per already-decoding slot so prefill chunks never starve active decode.
    let prefill_budget = batch.token_budget.saturating_sub(decoding_count);
    if prefill_budget == 0 {
        return;
    }
    let Some(&SlotPhase::Prefilling {
        cursor: init_cursor,
        t_pre,
    }) = slots[slot_id].as_ref().map(|s| &s.phase)
    else {
        return;
    };
    let DeferredShare::Continue(cursor) =
        try_deferred_radix_share(slots, backend, slot_id, init_cursor, t_pre)
    else {
        return;
    };
    let peer_radix_cp = find_peer_radix_checkpoint(slots, slot_id, cursor, backend);
    let Some(slot) = slots[slot_id].as_mut() else {
        return;
    };
    let (prompt_len, greedy) = (slot.req.prompt_ids.len(), slot.sampler.is_none());
    let chunk_limit = if decoding_count > 0 {
        budget.mixed_prefill_chunk
    } else {
        budget.idle_prefill_chunk
    }
    .min(backend.max_prefill_chunk_m().max(1))
    .min(prefill_budget);
    if chunk_limit == 0 {
        return;
    }
    let (take, hit_cp, hit_radix_cp) = plan_prefill_chunk_take(
        prompt_len,
        cursor,
        chunk_limit,
        &slot.req.cache_plan,
        backend.save_mid_prefill_checkpoints(),
        peer_radix_cp,
    );
    let is_last = cursor + take == prompt_len;
    let (argmax_tok, logits_opt) = match backend.prefill_chunk_slot(
        slot_id,
        &slot.req.prompt_ids[cursor..cursor + take],
        cursor,
        is_last,
        is_last && !greedy,
    ) {
        Ok(v) => v,
        Err(err) => {
            if let Some(failed) = slots[slot_id].take() {
                failed.fail(backend, err);
            }
            return;
        }
    };
    batch.items.push(StepItem {
        slot_id,
        kind: StepItemKind::Prefill {
            pos_start: cursor,
            len: take,
            is_last,
            hit_checkpoint: hit_cp,
        },
    });
    batch.total_tokens += take;

    if let Some(slot) = slots[slot_id].as_mut() {
        if !commit_prefill_chunk_progress(
            slot,
            backend,
            (slot_id, cursor, take),
            (is_last, hit_cp, hit_radix_cp),
            t_pre,
        ) {
            return;
        }
    }
    finish_prefill_first_token(slots, backend, slot_id, t_pre, argmax_tok, logits_opt, true);
}

fn finish_prefill_first_token<G>(
    slots: &mut [Option<ActiveSlot<G>>],
    backend: &mut impl BatchSlotBackend,
    slot_id: usize,
    t_pre: Instant,
    argmax_tok: i32,
    logits_opt: Option<Vec<f32>>,
    save_checkpoint: bool,
) {
    let Some(slot) = slots[slot_id].as_mut() else {
        return;
    };
    let prompt_len = slot.req.prompt_ids.len();
    slot.metrics.prefill_ms = if save_checkpoint {
        t_pre.elapsed().as_secs_f64() * 1000.0
    } else {
        slot.metrics.prefix_restore_ms
    };
    let first_tok = match (slot.sampler.as_mut(), logits_opt) {
        (Some(smp), Some(mut logits)) => {
            if let Some(ref mask) = slot.mask {
                mask.mask_logits(&mut logits);
            }
            let tok = smp.sample(&mut logits, &slot.recent);
            slot.record_grammar_token(tok);
            tok
        }
        _ => argmax_tok,
    };
    slot.metrics.generated.push(first_tok);
    if slot.sampler.is_some() {
        slot.recent.push(first_tok);
    }
    slot.observe_committed(&[first_tok]);
    if save_checkpoint {
        let _ = backend.save_prefix_checkpoint_slot(
            slot_id,
            &slot.req.prompt_ids,
            &slot.multimodal_spans,
            Some(argmax_tok),
            &slot.req.cache_plan,
        );
    }
    let send_err = !send_stream_event(
        &slot.tx,
        TokenBatch::from_tokens(vec![first_tok]),
        &slot.cancel,
    );
    let cached = slot.metrics.cached_tokens.max(0) as usize;
    backend.mark_slot_first_token(slot_id, cached, prompt_len.saturating_sub(cached));
    let cancelled = send_err || slot.cancel.is_cancelled();
    if cancelled
        || slot.req.is_eos_token(first_tok)
        || (!slot.req.has_eos() && slot.is_grammar_complete())
        || slot.metrics.generated.len() >= slot.max_gen
        || prompt_len >= backend.max_ctx()
    {
        if let Some(done) = slots[slot_id].take() {
            done.finish(backend, cancelled);
        }
    } else {
        slot.phase = SlotPhase::Decoding {
            cur_tok: first_tok,
            pos: prompt_len,
            t_dec: Instant::now(),
            decode_steps: 0,
        };
    }
}
