//! Unified iteration-level continuous-batching slot pool (`SlotPool`) shared by
//! `ManagedCausalEngine` and `FlashNextRunner` on the immortal `xedeek-gpu` OS thread.
//!
//! Interleaves chunked prefill (`CB_PREFILL_CHUNK_M = 256` when decoding slots are active,
//! up to `idle_prefill_chunk_m` when idle) with batched `M = B, k = 0` decode, immediately
//! reaps cancelled/closed streams, and supports smooth `B == 1` speculative <-> `B >= 2`
//! batched decode transitions.

use std::collections::VecDeque;
use std::time::Instant;

use tokio::sync::{mpsc, oneshot};
use tokio_util::sync::CancellationToken;
use xedeek_runtime::api::{
    GenMetrics, GenerateRequest, InferenceError, MultimodalEmbedding, MultimodalSpanKey,
    PromptCachePlan, TokenBatch,
};
use xedeek_runtime::sampler::TokenSampler;

use crate::causal_target::{
    fill_custom_spec, requires_full_logits, send_stream_event, CustomSpecOutput, PrefixRestore,
    SpeculativeStats, MAX_VERIFY_M,
};
use crate::lm_head::LM_VERIFY_TOPK;
use crate::multimodal::required_cached_prefix_len;
use crate::spec_driver::SpecContinuation;
use crate::EngineError;

/// Maximum prompt tokens prefilled per chunk when interleaving prefill with active decode slots.
/// Default continuous-batching prefill chunk size (re-exported from `causal_target`).
pub use crate::causal_target::CB_PREFILL_CHUNK_M;

/// One active slot's input for a batched `M = B` decode step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct DecodeBatchItem {
    pub(crate) slot_id: usize,
    pub(crate) tok_id: i32,
    pub(crate) pos: usize,
}

/// Extracted lone Slot-0 decoding state ready to resume `B == 1` speculative decoding.
pub(crate) struct LoneSlot0SpecResume<G> {
    pub(crate) req: GenerateRequest,
    pub(crate) max_gen: usize,
    pub(crate) tx: mpsc::Sender<TokenBatch>,
    pub(crate) cancel: CancellationToken,
    pub(crate) reply: oneshot::Sender<Result<GenMetrics, InferenceError>>,
    pub(crate) guard: G,
    pub(crate) cur_tok: i32,
    pub(crate) cur_pos: usize,
    pub(crate) generated: Vec<i32>,
    pub(crate) recent: Vec<i32>,
    pub(crate) sampler: Option<TokenSampler>,
    pub(crate) stats: SpeculativeStats,
    pub(crate) cache_tier: i32,
    pub(crate) cached_tokens: usize,
    pub(crate) restore_ms: f64,
}

/// Queued generation request waiting for admission into [`SlotPool`].
pub(crate) struct PendingRequest<G> {
    pub(crate) req: GenerateRequest,
    pub(crate) tx: mpsc::Sender<TokenBatch>,
    pub(crate) cancel: CancellationToken,
    pub(crate) reply: oneshot::Sender<Result<GenMetrics, InferenceError>>,
    pub(crate) guard: G,
}

impl<G> PendingRequest<G> {
    pub(crate) fn requires_exclusive_slot(&self) -> bool {
        requires_full_logits(&self.req.sampling)
    }
}

/// Drops `guard` strictly before sending `res` so post-`generate` `enter_idle` never sees a stale count.
pub(crate) fn finish_pending<G>(item: PendingRequest<G>, res: Result<GenMetrics, InferenceError>) {
    let PendingRequest { reply, guard, .. } = item;
    drop(guard);
    let _ = reply.send(res);
}

/// Hardware-independent continuous-batching backend seam implemented by `RunnerState`,
/// [`CausalTargetBatchAdapter`], and unit-test doubles.
pub(crate) trait BatchSlotBackend {
    fn max_ctx(&self) -> usize;
    fn max_prefill_chunk_m(&self) -> usize {
        usize::MAX
    }
    fn save_mid_prefill_checkpoints(&self) -> bool {
        false
    }
    fn can_fit_slot(&self, slot: usize, total_tokens: usize) -> bool;
    fn reset_slot(&mut self, slot: usize) -> Result<(), EngineError>;
    fn try_restore_prefix_slot(
        &mut self,
        slot: usize,
        prompt_ids: &[i32],
        multimodal_spans: &[MultimodalSpanKey],
        need_logits: bool,
        allow_l1: bool,
    ) -> Result<PrefixRestore, EngineError>;
    fn set_multimodal_inputs_slot(
        &mut self,
        _slot: usize,
        _prompt_len: usize,
        _max_gen: usize,
        inputs: Vec<MultimodalEmbedding>,
    ) -> Result<(), EngineError> {
        if inputs.is_empty() {
            Ok(())
        } else {
            Err(EngineError::InvalidInput(
                "multimodal inputs are not supported by this backend".into(),
            ))
        }
    }
    fn save_prefix_checkpoint_slot(
        &mut self,
        slot: usize,
        prompt_ids: &[i32],
        multimodal_spans: &[MultimodalSpanKey],
        next_tok: Option<i32>,
        cache_plan: &PromptCachePlan,
    ) -> Result<(), EngineError>;
    fn prefill_chunk_slot(
        &mut self,
        slot: usize,
        toks: &[i32],
        pos_start: usize,
        compute_logits: bool,
        want_logits: bool,
    ) -> Result<(i32, Option<Vec<f32>>), EngineError>;
    fn decode_batch_slots(
        &mut self,
        inputs: &[DecodeBatchItem],
        out_topk_vals: &mut [f32],
        out_topk_ids: &mut [i32],
    ) -> Result<(), EngineError>;
    fn decode_single_slot_greedy(&mut self, inp: DecodeBatchItem) -> Result<i32, EngineError> {
        let mut vals = [0.0f32; LM_VERIFY_TOPK];
        let mut ids = [0i32; LM_VERIFY_TOPK];
        self.decode_batch_slots(&[inp], &mut vals, &mut ids)?;
        Ok(ids[0])
    }
    fn record_recent_prompt(
        &mut self,
        _prompt_ids: &[i32],
        _multimodal_spans: &[MultimodalSpanKey],
    ) {
    }
    fn invalidate_l1(&mut self) {}
    fn begin_slot_metrics(&mut self, _slot: usize) {}
    fn adopt_slot_metrics(&mut self, _slot: usize, _prompt_new_tokens: usize) {}
    fn restore_slot0_metrics(&mut self) {}
    fn mark_slot_first_token(&mut self, _slot: usize, _cached_tokens: usize, _new_tokens: usize) {}
    fn mark_slot_step_emitted(&mut self, _slot: usize) {}
    fn finish_slot_metrics(
        &mut self,
        _slot: usize,
        _metrics: &mut GenMetrics,
        _prompt_new_tokens: usize,
    ) {
    }
    fn discard_slot_metrics(&mut self, _slot: usize) {}
}

enum SlotPhase {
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

struct ActiveSlot<G> {
    slot_id: usize,
    req: GenerateRequest,
    max_gen: usize,
    tx: mpsc::Sender<TokenBatch>,
    cancel: CancellationToken,
    reply: oneshot::Sender<Result<GenMetrics, InferenceError>>,
    guard: G,
    phase: SlotPhase,
    sampler: Option<TokenSampler>,
    recent: Vec<i32>,
    metrics: GenMetrics,
    spec_stats: Option<SpeculativeStats>,
    multimodal_spans: Vec<MultimodalSpanKey>,
}

impl<G> ActiveSlot<G> {
    fn is_cancelled_or_closed(&self) -> bool {
        self.cancel.is_cancelled() || self.tx.is_closed()
    }

    fn finish(mut self, backend: &mut impl BatchSlotBackend, cancelled: bool) {
        backend.record_recent_prompt(&self.req.prompt_ids, &self.multimodal_spans);
        if let SlotPhase::Decoding {
            t_dec,
            decode_steps,
            ..
        } = self.phase
        {
            let decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
            if let Some(mut stats) = self.spec_stats.take() {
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

    fn fail(self, backend: &mut impl BatchSlotBackend, err: EngineError) {
        backend.discard_slot_metrics(self.slot_id);
        let _ = backend.reset_slot(self.slot_id);
        drop(self.guard);
        let _ = self.reply.send(Err(err.into_server_error()));
    }
}

/// Fixed-capacity continuous-batching slot pool (`0..max_slots`, `max_slots <= 8`)
/// driven by the immortal `xedeek-gpu` thread.
pub(crate) struct SlotPool<G> {
    slots: Vec<Option<ActiveSlot<G>>>,
    prefill_chunk_m: usize,
    idle_prefill_chunk_m: usize,
    topk_vals: [f32; MAX_VERIFY_M * LM_VERIFY_TOPK],
    topk_ids: [i32; MAX_VERIFY_M * LM_VERIFY_TOPK],
}

impl<G> SlotPool<G> {
    /// Creates an empty [`SlotPool`] supporting up to `max_slots` concurrent active sequences.
    #[must_use]
    pub(crate) fn new(max_slots: usize) -> Self {
        let cap = max_slots.clamp(1, MAX_VERIFY_M);
        Self {
            slots: (0..cap).map(|_| None).collect(),
            prefill_chunk_m: CB_PREFILL_CHUNK_M,
            idle_prefill_chunk_m: CB_PREFILL_CHUNK_M,
            topk_vals: [0.0f32; MAX_VERIFY_M * LM_VERIFY_TOPK],
            topk_ids: [0i32; MAX_VERIFY_M * LM_VERIFY_TOPK],
        }
    }

    /// Configures the chunk size used when no slots are actively decoding (`decoding_slots == 0`).
    #[must_use]
    pub(crate) fn with_idle_prefill_chunk_m(mut self, chunk_m: usize) -> Self {
        self.idle_prefill_chunk_m = chunk_m.max(1);
        self
    }

    /// Overrides the interleaved prefill chunk size (for deterministic unit testing).
    #[cfg(test)]
    pub(crate) fn with_prefill_chunk_m(mut self, chunk_m: usize) -> Self {
        let c = chunk_m.max(1);
        self.prefill_chunk_m = c;
        self.idle_prefill_chunk_m = self.idle_prefill_chunk_m.min(c);
        self
    }

    /// Number of currently occupied slots.
    #[must_use]
    pub(crate) fn active_count(&self) -> usize {
        self.slots.iter().filter(|s| s.is_some()).count()
    }

    /// Lowest-indexed free slot ID, if any.
    #[must_use]
    pub(crate) fn first_free_slot(&self) -> Option<usize> {
        self.slots.iter().position(Option::is_none)
    }

    /// Adopts a `B == 1` speculative continuation directly into `slot_id` in `Decoding` phase.
    pub(crate) fn adopt_spec_continuation(
        &mut self,
        backend: &mut impl BatchSlotBackend,
        slot_id: usize,
        pending: PendingRequest<G>,
        max_gen: usize,
        cont: SpecContinuation,
    ) {
        let prompt_new = pending
            .req
            .prompt_ids
            .len()
            .saturating_sub(cont.cached_tokens);
        backend.adopt_slot_metrics(slot_id, prompt_new);
        let metrics = GenMetrics {
            generated: cont.generated,
            cache_tier: cont.cache_tier,
            cached_tokens: cont.cached_tokens as i32,
            prefix_restore_ms: cont.restore_ms,
            prefill_ms: cont.stats.prefill_ms,
            ..Default::default()
        };
        self.slots[slot_id] = Some(ActiveSlot {
            slot_id,
            req: pending.req,
            max_gen,
            tx: pending.tx,
            cancel: pending.cancel,
            reply: pending.reply,
            guard: pending.guard,
            phase: SlotPhase::Decoding {
                cur_tok: cont.cur_tok,
                pos: cont.cur_pos,
                t_dec: cont.t_dec,
                decode_steps: 0,
            },
            sampler: cont.sampler,
            recent: cont.recent,
            metrics,
            spec_stats: Some(cont.stats),
            multimodal_spans: Vec::new(),
        });
    }

    /// If Slot `0` is the sole active slot and is in `Decoding` phase, extracts it so the
    /// runner can resume `B == 1` speculative decoding cleanly.
    pub(crate) fn take_lone_slot0_for_spec(
        &mut self,
        backend: &mut impl BatchSlotBackend,
    ) -> Option<LoneSlot0SpecResume<G>> {
        if self.active_count() != 1
            || !self
                .slots
                .first()
                .and_then(Option::as_ref)
                .is_some_and(|s| {
                    matches!(s.phase, SlotPhase::Decoding { .. })
                        && s.req.multimodal_inputs.is_empty()
                })
        {
            return None;
        }
        let mut slot = self.slots[0].take()?;
        let SlotPhase::Decoding {
            cur_tok,
            pos,
            t_dec,
            decode_steps,
        } = slot.phase
        else {
            return None;
        };
        backend.restore_slot0_metrics();
        let mut stats = slot.spec_stats.take().unwrap_or_else(|| SpeculativeStats {
            prefill_ms: slot.metrics.prefill_ms,
            verify_rounds: decode_steps,
            total_emitted: slot.metrics.generated.len().saturating_sub(1),
            k_choice_counts: slot.metrics.k_hist,
            ..Default::default()
        });
        stats.decode_ms += t_dec.elapsed().as_secs_f64() * 1000.0;
        Some(LoneSlot0SpecResume {
            req: slot.req,
            max_gen: slot.max_gen,
            tx: slot.tx,
            cancel: slot.cancel,
            reply: slot.reply,
            guard: slot.guard,
            cur_tok,
            cur_pos: pos,
            generated: slot.metrics.generated,
            recent: slot.recent,
            sampler: slot.sampler,
            stats,
            cache_tier: slot.metrics.cache_tier,
            cached_tokens: slot.metrics.cached_tokens.max(0) as usize,
            restore_ms: slot.metrics.prefix_restore_ms,
        })
    }

    /// Immediately reaps any active slot whose client disconnected or cancelled, reclaiming its KV pages.
    pub(crate) fn reap_cancelled(&mut self, backend: &mut impl BatchSlotBackend) -> usize {
        let mut reaped = 0usize;
        for slot_opt in &mut self.slots {
            if slot_opt
                .as_ref()
                .is_some_and(ActiveSlot::is_cancelled_or_closed)
            {
                if let Some(slot) = slot_opt.take() {
                    slot.finish(backend, true);
                    reaped += 1;
                }
            }
        }
        reaped
    }

    /// Cancels and reclaims all active slots (used on engine shutdown).
    pub(crate) fn cancel_all(&mut self, backend: &mut impl BatchSlotBackend) {
        for slot_opt in &mut self.slots {
            if let Some(slot) = slot_opt.take() {
                slot.finish(backend, true);
            }
        }
    }

    /// Admits queued requests into free slots whenever both a slot and sufficient shared KV pages exist.
    pub(crate) fn admit_from_pending(
        &mut self,
        backend: &mut impl BatchSlotBackend,
        pending: &mut VecDeque<PendingRequest<G>>,
    ) {
        let max_ctx = backend.max_ctx();
        while let Some(slot_id) = self.first_free_slot() {
            let Some(front) = pending.front() else {
                break;
            };
            let prompt_len = front.req.prompt_ids.len();
            let max_gen = front.req.max_tokens.min(max_ctx.saturating_sub(prompt_len));
            if max_gen == 0 || front.cancel.is_cancelled() || front.tx.is_closed() {
                let item = pending.pop_front().expect("front exists");
                let cancelled = item.cancel.is_cancelled() || item.tx.is_closed();
                finish_pending(
                    item,
                    Ok(GenMetrics {
                        cancelled,
                        ..Default::default()
                    }),
                );
                continue;
            }
            if front.requires_exclusive_slot() || !backend.can_fit_slot(slot_id, prompt_len) {
                break;
            }
            let item = pending.pop_front().expect("front exists");
            let allow_l1 = self.active_count() == 0 && slot_id == 0 && pending.is_empty();
            self.admit_one_slot(backend, slot_id, item, max_gen, allow_l1);
        }
    }

    fn prepare_slot_admission(
        backend: &mut impl BatchSlotBackend,
        slot_id: usize,
        req: &mut GenerateRequest,
        max_gen: usize,
        need_logits: bool,
        allow_l1: bool,
    ) -> Result<(PrefixRestore, Vec<MultimodalSpanKey>), EngineError> {
        req.multimodal_inputs.sort_by_key(|m| m.token_offset);
        let spans: Vec<MultimodalSpanKey> = req
            .multimodal_inputs
            .iter()
            .map(MultimodalEmbedding::span_key)
            .collect();
        let outcome = backend.try_restore_prefix_slot(
            slot_id,
            &req.prompt_ids,
            &spans,
            need_logits,
            allow_l1,
        )?;
        let required = required_cached_prefix_len(&req.multimodal_inputs);
        if required > outcome.cached_tokens {
            return Err(EngineError::MultimodalPrefixEvicted {
                required,
                actual: outcome.cached_tokens,
            });
        }
        if !req.multimodal_inputs.is_empty() {
            backend.set_multimodal_inputs_slot(
                slot_id,
                req.prompt_ids.len(),
                max_gen,
                req.multimodal_inputs.clone(),
            )?;
        }
        Ok((outcome, spans))
    }

    fn admit_one_slot(
        &mut self,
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
        let (outcome, multimodal_spans) = match Self::prepare_slot_admission(
            backend,
            slot_id,
            &mut item.req,
            max_gen,
            !greedy,
            allow_l1,
        ) {
            Ok(v) => v,
            Err(err) => {
                backend.discard_slot_metrics(slot_id);
                let _ = backend.reset_slot(slot_id);
                finish_pending(item, Err(err.into_server_error()));
                return;
            }
        };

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
        self.slots[slot_id] = Some(ActiveSlot {
            slot_id,
            req: item.req,
            max_gen,
            tx: item.tx,
            cancel: item.cancel,
            reply: item.reply,
            guard: item.guard,
            phase,
            sampler,
            recent,
            metrics,
            spec_stats: None,
            multimodal_spans,
        });
    }

    /// Executes one iteration: reap cancelled -> at most 1 prefill chunk -> 1 batched `M = B, k = 0`
    /// decode step across all currently decoding slots.
    pub(crate) fn step_once(&mut self, backend: &mut impl BatchSlotBackend) {
        self.reap_cancelled(backend);
        if self.active_count() > 1 {
            backend.invalidate_l1();
        }
        self.step_one_prefill_chunk(backend);
        self.reap_cancelled(backend);
        self.step_decode_batch(backend);
    }

    fn step_one_prefill_chunk(&mut self, backend: &mut impl BatchSlotBackend) {
        let has_decoding_slots = self
            .slots
            .iter()
            .flatten()
            .any(|s| matches!(s.phase, SlotPhase::Decoding { .. }));
        let Some(slot_id) = self.slots.iter().position(|s| {
            matches!(
                s.as_ref().map(|a| &a.phase),
                Some(SlotPhase::Prefilling { .. })
            )
        }) else {
            return;
        };
        let Some(slot) = self.slots[slot_id].as_mut() else {
            return;
        };
        let SlotPhase::Prefilling { cursor, t_pre } = slot.phase else {
            return;
        };
        let prompt_len = slot.req.prompt_ids.len();
        let chunk_limit = if has_decoding_slots {
            self.prefill_chunk_m
        } else {
            self.idle_prefill_chunk_m
        }
        .min(backend.max_prefill_chunk_m().max(1));
        let mut take = (prompt_len - cursor).min(chunk_limit);
        let hit_cp = if backend.save_mid_prefill_checkpoints() {
            let next_cp = crate::kv::build_checkpoints(prompt_len, cursor, 0, &slot.req.cache_plan)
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
        let is_last = cursor + take == prompt_len;
        let greedy = slot.sampler.is_none();
        let (argmax_tok, logits_opt) = match backend.prefill_chunk_slot(
            slot_id,
            &slot.req.prompt_ids[cursor..cursor + take],
            cursor,
            is_last,
            is_last && !greedy,
        ) {
            Ok(v) => v,
            Err(err) => {
                if let Some(failed) = self.slots[slot_id].take() {
                    failed.fail(backend, err);
                }
                return;
            }
        };
        if hit_cp && !is_last {
            let _ = backend.save_prefix_checkpoint_slot(
                slot_id,
                &slot.req.prompt_ids[..cursor + take],
                &slot.multimodal_spans,
                None,
                &slot.req.cache_plan,
            );
        }
        if !is_last {
            slot.phase = SlotPhase::Prefilling {
                cursor: cursor + take,
                t_pre,
            };
            return;
        }
        self.finish_prefill_first_token(backend, slot_id, t_pre, argmax_tok, logits_opt);
    }

    fn finish_prefill_first_token(
        &mut self,
        backend: &mut impl BatchSlotBackend,
        slot_id: usize,
        t_pre: Instant,
        argmax_tok: i32,
        logits_opt: Option<Vec<f32>>,
    ) {
        let Some(slot) = self.slots[slot_id].as_mut() else {
            return;
        };
        let prompt_len = slot.req.prompt_ids.len();
        slot.metrics.prefill_ms = t_pre.elapsed().as_secs_f64() * 1000.0;
        let first_tok = match (slot.sampler.as_mut(), logits_opt) {
            (Some(smp), Some(mut logits)) => smp.sample(&mut logits, &slot.recent),
            _ => argmax_tok,
        };
        slot.metrics.generated.push(first_tok);
        if slot.sampler.is_some() {
            slot.recent.push(first_tok);
        }
        let _ = backend.save_prefix_checkpoint_slot(
            slot_id,
            &slot.req.prompt_ids,
            &slot.multimodal_spans,
            Some(argmax_tok),
            &slot.req.cache_plan,
        );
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
            || slot.metrics.generated.len() >= slot.max_gen
            || prompt_len >= backend.max_ctx()
        {
            if let Some(done) = self.slots[slot_id].take() {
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

    fn collect_decoding_batch(&self, inputs: &mut [DecodeBatchItem; MAX_VERIFY_M]) -> usize {
        let mut b = 0usize;
        for slot in self.slots.iter().flatten() {
            if b >= MAX_VERIFY_M {
                break;
            }
            if let SlotPhase::Decoding { cur_tok, pos, .. } = slot.phase {
                inputs[b] = DecodeBatchItem {
                    slot_id: slot.slot_id,
                    tok_id: cur_tok,
                    pos,
                };
                b += 1;
            }
        }
        b
    }

    fn step_decode_batch(&mut self, backend: &mut impl BatchSlotBackend) {
        let mut inputs = [DecodeBatchItem {
            slot_id: 0,
            tok_id: 0,
            pos: 0,
        }; MAX_VERIFY_M];
        let b = self.collect_decoding_batch(&mut inputs);
        if b == 0 {
            return;
        }
        let batch = &inputs[..b];
        let single_greedy = b == 1
            && self.slots[batch[0].slot_id]
                .as_ref()
                .is_some_and(|s| s.sampler.is_none());
        let single_greedy_tok = if single_greedy {
            match backend.decode_single_slot_greedy(batch[0]) {
                Ok(tok) => Some(tok),
                Err(err) => {
                    if let Some(slot) = self.slots[batch[0].slot_id].take() {
                        slot.fail(backend, EngineError::Runtime(err.to_string()));
                    }
                    return;
                }
            }
        } else {
            if let Err(err) = backend.decode_batch_slots(
                batch,
                &mut self.topk_vals[..b * LM_VERIFY_TOPK],
                &mut self.topk_ids[..b * LM_VERIFY_TOPK],
            ) {
                for inp in batch {
                    if let Some(slot) = self.slots[inp.slot_id].take() {
                        slot.fail(backend, EngineError::Runtime(err.to_string()));
                    }
                }
                return;
            }
            None
        };
        self.apply_decode_step_result(backend, batch, single_greedy_tok);
    }

    fn apply_decode_step_result(
        &mut self,
        backend: &mut impl BatchSlotBackend,
        batch: &[DecodeBatchItem],
        single_greedy_tok: Option<i32>,
    ) {
        let max_ctx = backend.max_ctx();
        for (bi, inp) in batch.iter().enumerate() {
            let Some(slot) = self.slots[inp.slot_id].as_mut() else {
                continue;
            };
            let next_tok = if let Some(tok) = single_greedy_tok {
                tok
            } else {
                let r = bi * LM_VERIFY_TOPK;
                match slot.sampler.as_mut() {
                    Some(smp) => smp.sample_from_topk(
                        &self.topk_vals[r..r + LM_VERIFY_TOPK],
                        &self.topk_ids[r..r + LM_VERIFY_TOPK],
                        &slot.recent,
                    ),
                    None => self.topk_ids[r],
                }
            };
            slot.metrics.generated.push(next_tok);
            if slot.sampler.is_some() {
                slot.recent.push(next_tok);
            }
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
                || slot.metrics.generated.len() >= slot.max_gen
                || next_pos >= max_ctx
            {
                if let Some(done) = self.slots[inp.slot_id].take() {
                    done.finish(backend, cancelled);
                }
            }
        }
    }
}

#[cfg(test)]
pub(crate) mod test_support {
    use super::*;
    use crate::kv::paged::MultiSlotPagePool;
    use xedeek_runtime::sampler::SamplingParams;

    pub(crate) struct FakeBatchBackend {
        pub(crate) max_ctx: usize,
        pub(crate) kv: MultiSlotPagePool,
        pub(crate) l1_invalidations: usize,
        pub(crate) allow_l1_calls: Vec<(usize, bool)>,
        pub(crate) prefill_chunks: Vec<(usize, usize, usize)>,
        pub(crate) decode_batches: Vec<Vec<(usize, i32, usize)>>,
        pub(crate) active_multimodal: Vec<Option<usize>>,
    }

    impl FakeBatchBackend {
        pub(crate) fn new(max_pages: usize, per_slot_pages: usize, max_slots: usize) -> Self {
            Self {
                max_ctx: per_slot_pages * 64,
                kv: MultiSlotPagePool::new(max_pages, per_slot_pages, max_slots).unwrap(),
                l1_invalidations: 0,
                allow_l1_calls: Vec::new(),
                prefill_chunks: Vec::new(),
                decode_batches: Vec::new(),
                active_multimodal: vec![None; max_slots],
            }
        }
    }

    impl BatchSlotBackend for FakeBatchBackend {
        fn max_ctx(&self) -> usize {
            self.max_ctx
        }
        fn can_fit_slot(&self, slot: usize, total_tokens: usize) -> bool {
            self.kv.can_fit_tokens(slot, total_tokens)
        }
        fn reset_slot(&mut self, slot: usize) -> Result<(), EngineError> {
            self.kv.reset_slot(slot);
            if let Some(m) = self.active_multimodal.get_mut(slot) {
                *m = None;
            }
            Ok(())
        }
        fn try_restore_prefix_slot(
            &mut self,
            slot: usize,
            _prompt_ids: &[i32],
            _multimodal_spans: &[MultimodalSpanKey],
            _need_logits: bool,
            allow_l1: bool,
        ) -> Result<PrefixRestore, EngineError> {
            self.allow_l1_calls.push((slot, allow_l1));
            self.kv.reset_slot(slot);
            Ok(PrefixRestore::default())
        }
        fn set_multimodal_inputs_slot(
            &mut self,
            slot: usize,
            _prompt_len: usize,
            _max_gen: usize,
            inputs: Vec<MultimodalEmbedding>,
        ) -> Result<(), EngineError> {
            self.active_multimodal[slot] = (!inputs.is_empty()).then_some(inputs.len());
            Ok(())
        }
        fn save_prefix_checkpoint_slot(
            &mut self,
            _slot: usize,
            _prompt_ids: &[i32],
            _multimodal_spans: &[MultimodalSpanKey],
            _next_tok: Option<i32>,
            _cache_plan: &PromptCachePlan,
        ) -> Result<(), EngineError> {
            Ok(())
        }
        fn prefill_chunk_slot(
            &mut self,
            slot: usize,
            toks: &[i32],
            pos_start: usize,
            _compute_logits: bool,
            _want_logits: bool,
        ) -> Result<(i32, Option<Vec<f32>>), EngineError> {
            self.kv.ensure_tokens(slot, pos_start + toks.len())?;
            self.prefill_chunks.push((slot, pos_start, toks.len()));
            Ok((100 + slot as i32, None))
        }
        fn decode_batch_slots(
            &mut self,
            inputs: &[DecodeBatchItem],
            out_topk_vals: &mut [f32],
            out_topk_ids: &mut [i32],
        ) -> Result<(), EngineError> {
            let mut rec = Vec::with_capacity(inputs.len());
            for (bi, inp) in inputs.iter().enumerate() {
                self.kv.ensure_tokens(inp.slot_id, inp.pos + 1)?;
                rec.push((inp.slot_id, inp.tok_id, inp.pos));
                out_topk_vals[bi * LM_VERIFY_TOPK] = 10.0;
                out_topk_ids[bi * LM_VERIFY_TOPK] = inp.tok_id + 1;
            }
            self.decode_batches.push(rec);
            Ok(())
        }
        fn invalidate_l1(&mut self) {
            self.l1_invalidations += 1;
        }
    }

    pub(crate) type TestReqTuple = (
        PendingRequest<()>,
        mpsc::Receiver<TokenBatch>,
        CancellationToken,
        oneshot::Receiver<Result<GenMetrics, InferenceError>>,
    );

    pub(crate) fn make_pending_req(prompt_ids: Vec<i32>, max_tokens: usize) -> TestReqTuple {
        let (tx, rx) = mpsc::channel(32);
        let cancel = CancellationToken::new();
        let (reply_tx, reply_rx) = oneshot::channel();
        let pending = PendingRequest {
            req: GenerateRequest {
                prompt_ids,
                max_tokens,
                eos_id: -1,
                stop_token_ids: Vec::new(),
                sampling: SamplingParams::greedy(),
                cache_plan: PromptCachePlan::default(),
                multimodal_inputs: Vec::new(),
            },
            tx,
            cancel: cancel.clone(),
            reply: reply_tx,
            guard: (),
        };
        (pending, rx, cancel, reply_rx)
    }
}

#[cfg(test)]
mod tests {
    use super::test_support::{make_pending_req, FakeBatchBackend};
    use super::*;

    #[test]
    fn slot_pool_interleaves_chunked_prefill_batches_decode_and_reclaims_cancelled() {
        let mut backend = FakeBatchBackend::new(6, 3, 2);
        let mut pool = SlotPool::new(2).with_prefill_chunk_m(2);
        let mut pending = VecDeque::new();

        let (p0, _rx0, _c0, mut r0) = make_pending_req(vec![10, 11, 12, 13], 3);
        let (p1, _rx1, _c1, mut r1) = make_pending_req(vec![100, 101], 3);
        pending.push_back(p0);
        pending.push_back(p1);

        pool.admit_from_pending(&mut backend, &mut pending);
        assert_eq!(pool.active_count(), 2);
        assert_eq!(backend.allow_l1_calls, vec![(0, false), (1, false)]);
        assert!(backend.l1_invalidations >= 2);

        pool.step_once(&mut backend);
        assert_eq!(backend.prefill_chunks, vec![(0, 0, 2)]);
        assert_eq!(backend.decode_batches.len(), 0);

        pool.step_once(&mut backend);
        assert_eq!(backend.prefill_chunks, vec![(0, 0, 2), (0, 2, 2)]);
        assert_eq!(backend.decode_batches.len(), 1);
        assert_eq!(backend.decode_batches[0].len(), 1);

        pool.step_once(&mut backend);
        assert_eq!(backend.prefill_chunks.len(), 3);
        assert_eq!(backend.decode_batches[1].len(), 2);
        assert_eq!(
            r0.try_recv().unwrap().unwrap().generated,
            vec![100, 101, 102]
        );
        assert_eq!(pool.active_count(), 1);

        pool.step_once(&mut backend);
        assert_eq!(
            r1.try_recv().unwrap().unwrap().generated,
            vec![101, 102, 103]
        );
        assert_eq!(pool.active_count(), 0);
        assert_eq!(backend.kv.free_pages(), 6);

        let (p2, _rx2, cancel, mut r2) = make_pending_req(vec![50, 51], 5);
        pending.push_back(p2);
        pool.admit_from_pending(&mut backend, &mut pending);
        pool.step_once(&mut backend);
        assert_eq!(pool.active_count(), 1);
        assert_eq!(backend.kv.free_pages(), 5);

        cancel.cancel();
        assert_eq!(pool.reap_cancelled(&mut backend), 1);
        assert_eq!(pool.active_count(), 0);
        assert_eq!(backend.kv.free_pages(), 6);
        assert!(r2.try_recv().unwrap().unwrap().cancelled);
    }

    #[test]
    fn slot_pool_adopts_spec_continuation_and_hands_back_lone_slot0() {
        let mut backend = FakeBatchBackend::new(16, 8, 4);
        let mut pool = SlotPool::new(4).with_prefill_chunk_m(8);
        let mut pending = VecDeque::new();

        let (req0, _rx0, _c0, _rep0) = make_pending_req(vec![1, 2], 5);
        pool.adopt_spec_continuation(
            &mut backend,
            0,
            req0,
            5,
            SpecContinuation {
                cur_tok: 50,
                cur_pos: 3,
                generated: vec![50],
                recent: vec![1, 2, 50],
                t_dec: Instant::now(),
                sampler: None,
                stats: SpeculativeStats {
                    prefill_ms: 1.0,
                    ..Default::default()
                },
                cache_tier: 0,
                cached_tokens: 0,
                restore_ms: 0.0,
            },
        );
        let (req1, _rx1, _c1, mut rep1) = make_pending_req(vec![7, 8], 1);
        pending.push_back(req1);
        pool.admit_from_pending(&mut backend, &mut pending);
        assert_eq!(pool.active_count(), 2);

        pool.step_once(&mut backend);
        assert_eq!(pool.active_count(), 1);
        assert_eq!(rep1.try_recv().unwrap().unwrap().generated, vec![101]);

        let resume = pool
            .take_lone_slot0_for_spec(&mut backend)
            .expect("lone slot 0 ready for spec resume");
        assert_eq!(pool.active_count(), 0);
        assert_eq!(resume.cur_tok, 51);
        assert_eq!(resume.cur_pos, 4);
        assert_eq!(resume.generated, vec![50, 51]);
        assert_eq!(resume.stats.prefill_ms.to_bits(), 1.0f64.to_bits());
    }

    fn first_token_continuation(cur_tok: i32, sampler: Option<TokenSampler>) -> SpecContinuation {
        SpecContinuation {
            cur_tok,
            cur_pos: 2,
            generated: vec![cur_tok],
            recent: vec![3, 4, cur_tok],
            sampler,
            t_dec: Instant::now(),
            stats: SpeculativeStats {
                prefill_ms: 2.5,
                ..Default::default()
            },
            cache_tier: 0,
            cached_tokens: 0,
            restore_ms: 0.0,
        }
    }

    #[test]
    fn slot_handoff_keeps_the_next_seeded_draw_after_prefill() {
        let mut backend = FakeBatchBackend::new(16, 8, 2);
        let mut pool = SlotPool::new(2);
        let (mut req, _rx, _, _rep) = make_pending_req(vec![3, 4], 5);
        req.req.sampling.temperature = 1.0;
        req.req.sampling.seed = 42;
        let mut sampler = TokenSampler::new(req.req.sampling.clone());
        let first = sampler.sample(&mut [0.0; 16], &[]);
        pool.adopt_spec_continuation(
            &mut backend,
            0,
            req,
            5,
            first_token_continuation(first, Some(sampler)),
        );
        let resume = pool.take_lone_slot0_for_spec(&mut backend).unwrap();
        let next = resume
            .sampler
            .unwrap()
            .sample(&mut [0.0; 16], &resume.recent);
        assert_eq!((first, next), (8, 6));
    }

    #[test]
    fn secondary_stop_after_handoff_finishes_with_prefill_metrics() {
        let mut backend = FakeBatchBackend::new(16, 8, 2);
        let mut pool = SlotPool::new(2);
        let (mut req, _rx, _, mut rep) = make_pending_req(vec![3, 4], 5);
        req.req.stop_token_ids = vec![51];
        pool.adopt_spec_continuation(&mut backend, 0, req, 5, first_token_continuation(50, None));
        pool.step_once(&mut backend);
        let metrics = rep.try_recv().unwrap().unwrap();
        assert_eq!(metrics.generated, vec![50, 51]);
        assert_eq!(metrics.prefill_ms.to_bits(), 2.5f64.to_bits());
        assert_eq!(metrics.verify_rounds, 1);
        assert!(!metrics.cancelled);
        assert_eq!(pool.active_count(), 0);
    }

    #[test]
    fn slot_pool_uses_full_chunk_when_idle_and_256_when_decoding() {
        let mut backend = FakeBatchBackend::new(32, 16, 4);
        let mut pool = SlotPool::new(4).with_idle_prefill_chunk_m(512);
        let mut pending = VecDeque::new();

        let (req0, _rx0, _c0, _rep0) = make_pending_req(vec![1; 512], 5);
        pending.push_back(req0);
        pool.admit_from_pending(&mut backend, &mut pending);
        assert_eq!(pool.active_count(), 1);
        assert_eq!(backend.allow_l1_calls, vec![(0, true)]);

        pool.step_once(&mut backend);
        assert_eq!(backend.prefill_chunks, vec![(0, 0, 512)]);
        assert_eq!(backend.decode_batches, vec![vec![(0, 100, 512)]]);

        let (req1, _rx1, _c1, _rep1) = make_pending_req(vec![2; 512], 3);
        pending.push_back(req1);
        pool.admit_from_pending(&mut backend, &mut pending);
        assert_eq!(pool.active_count(), 2);
        assert!(backend.l1_invalidations >= 1);

        pool.step_once(&mut backend);
        assert_eq!(backend.prefill_chunks, vec![(0, 0, 512), (1, 0, 256)]);
        assert_eq!(
            backend.decode_batches,
            vec![vec![(0, 100, 512)], vec![(0, 101, 513)]]
        );

        pool.step_once(&mut backend);
        assert_eq!(
            backend.prefill_chunks,
            vec![(0, 0, 512), (1, 0, 256), (1, 256, 256)]
        );
        assert_eq!(
            backend.decode_batches,
            vec![
                vec![(0, 100, 512)],
                vec![(0, 101, 513)],
                vec![(0, 102, 514), (1, 101, 512)],
            ]
        );
    }

    #[test]
    fn grammar_waits_even_when_a_slot_is_free() {
        let mut backend = FakeBatchBackend::new(16, 8, 2);
        let mut pool = SlotPool::new(2);
        let (text, _rx0, _, _rep0) = make_pending_req(vec![1], 3);
        let (mut grammar, _rx1, _, _rep1) = make_pending_req(vec![2], 4);
        grammar.req.sampling.response_format = xedeek_runtime::api::ResponseFormatMode::JsonObject;
        let mut pending = VecDeque::from([text, grammar]);
        pool.admit_from_pending(&mut backend, &mut pending);
        assert_eq!(pool.active_count(), 1);
        assert_eq!(pending.front().unwrap().req.prompt_ids, [2]);
    }

    #[test]
    fn admit_from_pending_batches_concurrent_multimodal_slots_and_clears_independently() {
        let mut backend = FakeBatchBackend::new(16, 8, 4);
        let mut pool = SlotPool::new(4).with_prefill_chunk_m(8);
        let mut pending = VecDeque::new();

        let mk_mm = |offset: usize, hash: u8| MultimodalEmbedding {
            token_offset: offset,
            grid_thw: [1, 2, 2],
            content_hash: [hash; 16],
            payload: xedeek_runtime::api::MultimodalPayload::Encoded(std::sync::Arc::from(
                [0u16; 4],
            )),
        };

        let (mut mm0, _rx0, _c0, mut rep0) = make_pending_req(vec![10, 11, 12, 13], 2);
        mm0.req.multimodal_inputs.push(mk_mm(1, 0x11));
        let (mut mm1, _rx1, _c1, mut rep1) = make_pending_req(vec![20, 21, 22, 23], 3);
        mm1.req.multimodal_inputs.push(mk_mm(2, 0x22));
        let (text2, _rx2, _c2, mut rep2) = make_pending_req(vec![30, 31], 2);
        pending.push_back(mm0);
        pending.push_back(mm1);
        pending.push_back(text2);

        pool.admit_from_pending(&mut backend, &mut pending);
        assert_eq!((pool.active_count(), pending.len()), (3, 0));
        assert_eq!(
            backend.active_multimodal,
            vec![Some(1), Some(1), None, None]
        );

        // Step 1: prefill slot 0 + decode slot 0 (reaches max_gen=2 -> finishes & clears slot 0 only).
        pool.step_once(&mut backend);
        assert_eq!(rep0.try_recv().unwrap().unwrap().generated, vec![100, 101]);
        assert_eq!(backend.active_multimodal, vec![None, Some(1), None, None]);

        // Step 2: prefill slot 1 + decode slot 1 (2/3 tokens).
        pool.step_once(&mut backend);
        assert_eq!(backend.active_multimodal, vec![None, Some(1), None, None]);

        // Step 3: prefill slot 2 + batched decode slots 1 and 2 (both finish & clear).
        pool.step_once(&mut backend);
        assert_eq!(
            rep1.try_recv().unwrap().unwrap().generated,
            vec![101, 102, 103]
        );
        assert_eq!(rep2.try_recv().unwrap().unwrap().generated, vec![102, 103]);
        assert_eq!(pool.active_count(), 0);
        assert_eq!(backend.active_multimodal, vec![None, None, None, None]);

        // CachedPrefixSkip without restored prefix fails cleanly with MultimodalPrefixEvicted.
        let (mut skip_req, _rx3, _c3, mut rep3) = make_pending_req(vec![40, 41, 42], 2);
        skip_req.req.multimodal_inputs.push(MultimodalEmbedding {
            token_offset: 1,
            grid_thw: [1, 2, 2],
            content_hash: [0x33; 16],
            payload: xedeek_runtime::api::MultimodalPayload::CachedPrefixSkip,
        });
        pending.push_back(skip_req);
        pool.admit_from_pending(&mut backend, &mut pending);
        assert_eq!(pool.active_count(), 0);
        assert!(matches!(
            rep3.try_recv().unwrap(),
            Err(InferenceError::MultimodalPrefixEvicted {
                required: 2,
                actual: 0
            })
        ));
    }
}
