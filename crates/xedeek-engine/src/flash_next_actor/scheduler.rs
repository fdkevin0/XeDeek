//! Iteration-level continuous-batching slot pool (`FlashSlotPool`) for [`super::runner::FlashNextRunner`].
//!
//! Runs on the immortal `xedeek-gpu` OS thread when `max_batch_size > 1`:
//! - Uses full `FLASH_CB_IDLE_PREFILL_CHUNK_M = 512` chunks when no slots are actively decoding,
//!   and interleaves `FLASH_CB_PREFILL_CHUNK_M = 256` chunked prefill with 1 batched `M = B, k = 0`
//!   decode step whenever at least one other slot is decoding.
//! - Reaps cancelled/closed streams immediately before each GPU step, reclaiming KV pages and `SlotId`.
//! - Supports smooth `B == 1` DFlash2 spec-decode <-> `B >= 2, k = 0` batched decode transitions.

use std::collections::VecDeque;
use std::time::Instant;

use tokio::sync::{mpsc, oneshot};
use tokio_util::sync::CancellationToken;
use xedeek_runtime::api::{
    GenMetrics, GenerateRequest, InferenceError, PromptCachePlan, TokenBatch,
};
use xedeek_runtime::sampler::TokenSampler;

use super::fill_spec_metrics;
use crate::flash_next::decode::DecodeSlotInput;
use crate::flash_next::model_config_types::MAX_FLASH_NEXT_BATCH_SIZE;
use crate::flash_next::prep::budget::PREFILL_CHUNK_M;
use crate::flash_next::spec_decode::SpeculativeStats;
use crate::flash_next::verify::verify_ws::GPU_VERIFY_TOPK;
use crate::prefix_cache::spec_runner::{SpecRunOutput, YieldedSpecState};
use crate::prefix_cache::CacheLookupOutcome;
use crate::EngineError;

/// Maximum prompt tokens prefilled per chunk when interleaving prefill with active decode slots.
pub const FLASH_CB_PREFILL_CHUNK_M: usize = 256;

/// Maximum prompt tokens prefilled per chunk when no slots are actively decoding (`decoding_slots == 0`).
pub const FLASH_CB_IDLE_PREFILL_CHUNK_M: usize = PREFILL_CHUNK_M;

/// Queued generation request waiting for admission into [`FlashSlotPool`].
pub(crate) struct FlashPendingRequest<G> {
    pub(crate) req: GenerateRequest,
    pub(crate) tx: mpsc::Sender<TokenBatch>,
    pub(crate) cancel: CancellationToken,
    pub(crate) reply: oneshot::Sender<Result<GenMetrics, InferenceError>>,
    pub(crate) guard: G,
}

/// Extracted lone Slot-0 decoding state ready to resume `B == 1` DFlash2 speculative decoding.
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

/// Hardware-independent backend seam implemented by `RunnerState` and unit-test doubles.
pub(crate) trait FlashBatchBackend {
    fn max_ctx(&self) -> usize;
    fn max_prefill_chunk_m(&self) -> usize {
        PREFILL_CHUNK_M
    }
    fn can_fit_slot(&self, slot: usize, total_tokens: usize) -> bool;
    fn reset_slot(&mut self, slot: usize) -> Result<(), EngineError>;
    fn try_restore_prefix_slot(
        &mut self,
        slot: usize,
        prompt_ids: &[i32],
        need_logits: bool,
        allow_l1: bool,
    ) -> Result<CacheLookupOutcome, EngineError>;
    fn save_prefix_checkpoint_slot(
        &mut self,
        slot: usize,
        prompt_ids: &[i32],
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
        inputs: &[DecodeSlotInput],
        out_topk_vals: &mut [f32],
        out_topk_ids: &mut [i32],
    ) -> Result<(), EngineError>;
    fn decode_single_slot_greedy(&mut self, inp: DecodeSlotInput) -> Result<i32, EngineError> {
        let mut vals = [0.0f32; GPU_VERIFY_TOPK];
        let mut ids = [0i32; GPU_VERIFY_TOPK];
        self.decode_batch_slots(&[inp], &mut vals, &mut ids)?;
        Ok(ids[0])
    }
    fn record_recent_prompt(&mut self, prompt_ids: &[i32]);
    fn invalidate_l1(&mut self);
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

struct ActiveFlashSlot<G> {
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
}

impl<G> ActiveFlashSlot<G> {
    fn is_cancelled_or_closed(&self) -> bool {
        self.cancel.is_cancelled() || self.tx.is_closed()
    }

    fn finish(mut self, backend: &mut impl FlashBatchBackend, cancelled: bool) {
        backend.record_recent_prompt(&self.req.prompt_ids);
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
                let out = SpecRunOutput {
                    generated: std::mem::take(&mut self.metrics.generated),
                    stats,
                    cache_tier: self.metrics.cache_tier,
                    cached_tokens: self.metrics.cached_tokens.max(0) as usize,
                    restore_ms: self.metrics.prefix_restore_ms,
                };
                fill_spec_metrics(&mut self.metrics, out);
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
        let _ = self.reply.send(Ok(self.metrics));
    }

    fn fail(self, backend: &mut impl FlashBatchBackend, err: EngineError) {
        backend.discard_slot_metrics(self.slot_id);
        let _ = backend.reset_slot(self.slot_id);
        let _ = self.reply.send(Err(err.into_server_error()));
    }
}

/// Fixed-capacity continuous-batching slot pool (`0..max_slots`, `max_slots <= 8`)
/// driven by `FlashNextRunner`'s immortal `xedeek-gpu` thread.
pub(crate) struct FlashSlotPool<G> {
    slots: Vec<Option<ActiveFlashSlot<G>>>,
    prefill_chunk_m: usize,
    idle_prefill_chunk_m: usize,
}

impl<G> FlashSlotPool<G> {
    #[must_use]
    pub(crate) fn new(max_slots: usize) -> Self {
        let cap = max_slots.clamp(1, MAX_FLASH_NEXT_BATCH_SIZE);
        let mut slots = Vec::with_capacity(cap);
        for _ in 0..cap {
            slots.push(None);
        }
        Self {
            slots,
            prefill_chunk_m: FLASH_CB_PREFILL_CHUNK_M,
            idle_prefill_chunk_m: FLASH_CB_IDLE_PREFILL_CHUNK_M,
        }
    }

    #[cfg(test)]
    pub(crate) fn with_prefill_chunk_m(mut self, chunk_m: usize) -> Self {
        self.prefill_chunk_m = chunk_m.max(1);
        self
    }

    #[must_use]
    pub(crate) fn active_count(&self) -> usize {
        self.slots.iter().filter(|s| s.is_some()).count()
    }

    #[must_use]
    pub(crate) fn first_free_slot(&self) -> Option<usize> {
        self.slots.iter().position(Option::is_none)
    }

    /// Adopts a yielded `B == 1` DFlash2 speculative continuation directly into `slot_id` in `Decoding` phase.
    pub(crate) fn adopt_spec_continuation(
        &mut self,
        backend: &mut impl FlashBatchBackend,
        slot_id: usize,
        pending: FlashPendingRequest<G>,
        max_gen: usize,
        cont: YieldedSpecState,
    ) {
        let prompt_new = pending
            .req
            .prompt_ids
            .len()
            .saturating_sub(cont.cached_tokens);
        backend.adopt_slot_metrics(slot_id, prompt_new);
        let greedy = pending.req.sampling.is_pure_greedy();
        let sampler = (!greedy).then(|| TokenSampler::new(pending.req.sampling.clone()));
        let metrics = GenMetrics {
            generated: cont.generated,
            cache_tier: cont.cache_tier,
            cached_tokens: cont.cached_tokens as i32,
            prefix_restore_ms: cont.restore_ms,
            prefill_ms: cont.stats.prefill_ms,
            ..Default::default()
        };
        self.slots[slot_id] = Some(ActiveFlashSlot {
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
                t_dec: Instant::now(),
                decode_steps: 0,
            },
            sampler,
            recent: cont.recent_tokens,
            metrics,
            spec_stats: Some(cont.stats),
        });
    }

    /// If Slot `0` is the sole active slot and is in `Decoding` phase, extracts it so the
    /// runner can resume `B == 1` DFlash2 speculative decoding cleanly.
    pub(crate) fn take_lone_slot0_for_spec(
        &mut self,
        backend: &mut impl FlashBatchBackend,
    ) -> Option<LoneSlot0SpecResume<G>> {
        if self.active_count() != 1 {
            return None;
        }
        let is_slot0_decoding = matches!(
            self.slots
                .first()
                .and_then(Option::as_ref)
                .map(|s| &s.phase),
            Some(SlotPhase::Decoding { .. })
        );
        if !is_slot0_decoding {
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
            verify_rounds: decode_steps,
            total_emitted: slot.metrics.generated.len().saturating_sub(1),
            k_choice_counts: slot.metrics.k_hist,
            ..Default::default()
        });
        stats.prefill_ms = if stats.prefill_ms > 0.0 {
            stats.prefill_ms
        } else {
            slot.metrics.prefill_ms
        };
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

    /// Immediately reaps any active slot whose client disconnected or cancelled, reclaiming its
    /// KV pages and `SlotId` before the next GPU step.
    pub(crate) fn reap_cancelled(&mut self, backend: &mut impl FlashBatchBackend) -> usize {
        let mut reaped = 0usize;
        for slot_opt in &mut self.slots {
            if slot_opt
                .as_ref()
                .is_some_and(ActiveFlashSlot::is_cancelled_or_closed)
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
    pub(crate) fn cancel_all(&mut self, backend: &mut impl FlashBatchBackend) {
        for slot_opt in &mut self.slots {
            if let Some(slot) = slot_opt.take() {
                slot.finish(backend, true);
            }
        }
    }

    /// Admits queued requests into free slots whenever both a slot and sufficient shared KV pages exist.
    pub(crate) fn admit_from_pending(
        &mut self,
        backend: &mut impl FlashBatchBackend,
        pending: &mut VecDeque<FlashPendingRequest<G>>,
    ) {
        let max_ctx = backend.max_ctx();
        while let Some(slot_id) = self.first_free_slot() {
            let Some(front) = pending.front() else {
                break;
            };
            // Multimodal requests must wait for active text slots to drain and run exclusively on Slot 0.
            if !front.req.multimodal_inputs.is_empty() {
                break;
            }
            let prompt_len = front.req.prompt_ids.len();
            let max_gen = front.req.max_tokens.min(max_ctx.saturating_sub(prompt_len));
            if max_gen == 0 || front.cancel.is_cancelled() || front.tx.is_closed() {
                let item = pending.pop_front().expect("front exists");
                let _ = item.reply.send(Ok(GenMetrics {
                    cancelled: item.cancel.is_cancelled() || item.tx.is_closed(),
                    ..Default::default()
                }));
                continue;
            }
            if !backend.can_fit_slot(slot_id, prompt_len) {
                break;
            }
            let item = pending.pop_front().expect("front exists");
            let greedy = item.req.sampling.is_pure_greedy();
            let allow_l1 = self.active_count() == 0 && slot_id == 0 && pending.is_empty();
            if !allow_l1 {
                backend.invalidate_l1();
            }
            let t_pre = Instant::now();
            backend.begin_slot_metrics(slot_id);
            let outcome = match backend.try_restore_prefix_slot(
                slot_id,
                &item.req.prompt_ids,
                !greedy,
                allow_l1,
            ) {
                Ok(o) => o,
                Err(err) => {
                    backend.discard_slot_metrics(slot_id);
                    let _ = backend.reset_slot(slot_id);
                    let _ = item.reply.send(Err(err.into_server_error()));
                    continue;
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

            if outcome.cached_tokens == prompt_len {
                let first_tok = outcome.exact_next_token.unwrap_or(0);
                metrics.prefill_ms = outcome.restore_ms;
                metrics.generated.push(first_tok);
                if !greedy {
                    recent.push(first_tok);
                }
                let send_err = !crate::causal_target::send_stream_event(
                    &item.tx,
                    TokenBatch::from_tokens(vec![first_tok]),
                    &item.cancel,
                );
                backend.mark_slot_first_token(slot_id, outcome.cached_tokens, 0);
                let hit_eos = item.req.eos_id >= 0 && first_tok == item.req.eos_id;
                if send_err
                    || item.cancel.is_cancelled()
                    || hit_eos
                    || metrics.generated.len() >= max_gen
                {
                    backend.record_recent_prompt(&item.req.prompt_ids);
                    metrics.cancelled = send_err || item.cancel.is_cancelled();
                    backend.finish_slot_metrics(slot_id, &mut metrics, 0);
                    let _ = backend.reset_slot(slot_id);
                    let _ = item.reply.send(Ok(metrics));
                    continue;
                }
                self.slots[slot_id] = Some(ActiveFlashSlot {
                    slot_id,
                    req: item.req,
                    max_gen,
                    tx: item.tx,
                    cancel: item.cancel,
                    reply: item.reply,
                    guard: item.guard,
                    phase: SlotPhase::Decoding {
                        cur_tok: first_tok,
                        pos: prompt_len,
                        t_dec: Instant::now(),
                        decode_steps: 0,
                    },
                    sampler,
                    recent,
                    metrics,
                    spec_stats: None,
                });
            } else {
                self.slots[slot_id] = Some(ActiveFlashSlot {
                    slot_id,
                    req: item.req,
                    max_gen,
                    tx: item.tx,
                    cancel: item.cancel,
                    reply: item.reply,
                    guard: item.guard,
                    phase: SlotPhase::Prefilling {
                        cursor: outcome.cached_tokens,
                        t_pre,
                    },
                    sampler,
                    recent,
                    metrics,
                    spec_stats: None,
                });
            }
        }
    }

    /// Executes one iteration: reap cancelled -> at most 1 prefill chunk (`<= 512` tokens when no
    /// slots are decoding, `<= 256` tokens when interleaving with active decode slots) -> 1 batched
    /// `M = B, k = 0` decode step across all decoding slots.
    pub(crate) fn step_once(&mut self, backend: &mut impl FlashBatchBackend) {
        self.reap_cancelled(backend);
        if self.active_count() > 1 {
            backend.invalidate_l1();
        }

        // 1. Interleave at most ONE prefill chunk: use `FLASH_CB_PREFILL_CHUNK_M = 256` when any
        //    other slot is actively decoding to bound ITL, or full `FLASH_CB_IDLE_PREFILL_CHUNK_M = 512`
        //    when `decoding_slots == 0` to avoid redundant cold-MoE scans.
        let has_decoding_slots = self
            .slots
            .iter()
            .flatten()
            .any(|s| matches!(s.phase, SlotPhase::Decoding { .. }));
        let prefill_slot_id = self.slots.iter().enumerate().find_map(|(idx, s)| {
            matches!(
                s.as_ref().map(|a| &a.phase),
                Some(SlotPhase::Prefilling { .. })
            )
            .then_some(idx)
        });
        if let Some(slot_id) = prefill_slot_id {
            self.step_prefill_slot(backend, slot_id, has_decoding_slots);
        }

        // Reap again in case a stream dropped during prefill.
        self.reap_cancelled(backend);

        // 2. Run ONE batched M = B decode step across all currently decoding slots.
        let mut inputs = Vec::with_capacity(self.slots.len());
        for slot in self.slots.iter().flatten() {
            if let SlotPhase::Decoding { cur_tok, pos, .. } = slot.phase {
                inputs.push(DecodeSlotInput {
                    slot_id: slot.slot_id,
                    tok_id: cur_tok,
                    pos,
                });
            }
        }
        if inputs.is_empty() {
            return;
        }

        let b = inputs.len();
        let single_greedy = b == 1
            && self.slots[inputs[0].slot_id]
                .as_ref()
                .is_some_and(|s| s.sampler.is_none());
        let mut topk_vals = if single_greedy {
            Vec::new()
        } else {
            vec![0.0f32; b * GPU_VERIFY_TOPK]
        };
        let mut topk_ids = if single_greedy {
            Vec::new()
        } else {
            vec![0i32; b * GPU_VERIFY_TOPK]
        };
        let mut single_greedy_tok = 0i32;
        if single_greedy {
            match backend.decode_single_slot_greedy(inputs[0]) {
                Ok(tok) => single_greedy_tok = tok,
                Err(err) => {
                    if let Some(slot) = self.slots[inputs[0].slot_id].take() {
                        slot.fail(backend, EngineError::Runtime(err.to_string()));
                    }
                    return;
                }
            }
        } else if let Err(err) = backend.decode_batch_slots(&inputs, &mut topk_vals, &mut topk_ids)
        {
            for inp in inputs {
                if let Some(slot) = self.slots[inp.slot_id].take() {
                    slot.fail(backend, EngineError::Runtime(err.to_string()));
                }
            }
            return;
        }

        for (bi, inp) in inputs.iter().enumerate() {
            let Some(slot) = self.slots[inp.slot_id].as_mut() else {
                continue;
            };
            let next_tok = if single_greedy {
                single_greedy_tok
            } else {
                let row_vals = &topk_vals[bi * GPU_VERIFY_TOPK..(bi + 1) * GPU_VERIFY_TOPK];
                let row_ids = &topk_ids[bi * GPU_VERIFY_TOPK..(bi + 1) * GPU_VERIFY_TOPK];
                if let Some(smp) = slot.sampler.as_mut() {
                    smp.sample_from_topk(row_vals, row_ids, &slot.recent)
                } else {
                    row_ids[0]
                }
            };
            slot.metrics.generated.push(next_tok);
            if slot.sampler.is_some() {
                slot.recent.push(next_tok);
            }
            let send_err = !crate::causal_target::send_stream_event(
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
            let hit_eos = slot.req.eos_id >= 0 && next_tok == slot.req.eos_id;
            let reached_limit = slot.metrics.generated.len() >= slot.max_gen;
            let cancelled = send_err || slot.cancel.is_cancelled();
            if cancelled || hit_eos || reached_limit {
                if let Some(done) = self.slots[inp.slot_id].take() {
                    done.finish(backend, cancelled);
                }
            } else if let SlotPhase::Decoding { cur_tok, pos, .. } = &mut slot.phase {
                *cur_tok = next_tok;
                *pos += 1;
            }
        }
    }

    fn step_prefill_slot(
        &mut self,
        backend: &mut impl FlashBatchBackend,
        slot_id: usize,
        has_decoding_slots: bool,
    ) {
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
        let take = (prompt_len - cursor).min(chunk_limit);
        let is_last = cursor + take == prompt_len;
        let greedy = slot.sampler.is_none();
        let res = backend.prefill_chunk_slot(
            slot_id,
            &slot.req.prompt_ids[cursor..cursor + take],
            cursor,
            is_last,
            is_last && !greedy,
        );
        match res {
            Err(err) => {
                if let Some(failed) = self.slots[slot_id].take() {
                    failed.fail(backend, err);
                }
            }
            Ok((argmax_tok, logits_opt)) => {
                if !is_last {
                    slot.phase = SlotPhase::Prefilling {
                        cursor: cursor + take,
                        t_pre,
                    };
                    return;
                }
                slot.metrics.prefill_ms = t_pre.elapsed().as_secs_f64() * 1000.0;
                let first_tok =
                    if let (Some(smp), Some(mut logits)) = (slot.sampler.as_mut(), logits_opt) {
                        smp.sample(&mut logits, &slot.recent)
                    } else {
                        argmax_tok
                    };
                slot.metrics.generated.push(first_tok);
                if slot.sampler.is_some() {
                    slot.recent.push(first_tok);
                }
                let _ = backend.save_prefix_checkpoint_slot(
                    slot_id,
                    &slot.req.prompt_ids,
                    Some(argmax_tok),
                    &slot.req.cache_plan,
                );
                let send_err = !crate::causal_target::send_stream_event(
                    &slot.tx,
                    TokenBatch::from_tokens(vec![first_tok]),
                    &slot.cancel,
                );
                let cached = slot.metrics.cached_tokens.max(0) as usize;
                backend.mark_slot_first_token(slot_id, cached, prompt_len.saturating_sub(cached));
                let hit_eos = slot.req.eos_id >= 0 && first_tok == slot.req.eos_id;
                let cancelled = send_err || slot.cancel.is_cancelled();
                if cancelled || hit_eos || slot.metrics.generated.len() >= slot.max_gen {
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
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kv::paged::MultiSlotPagePool;
    use xedeek_runtime::sampler::SamplingParams;

    struct FakeFlashBackend {
        max_ctx: usize,
        kv: MultiSlotPagePool,
        l1_invalidations: usize,
        allow_l1_calls: Vec<(usize, bool)>,
        prefill_chunks: Vec<(usize, usize, usize)>,
        decode_batches: Vec<Vec<(usize, i32, usize)>>,
        reset_calls: Vec<usize>,
    }

    impl FakeFlashBackend {
        fn new(max_pages: usize, per_slot_pages: usize, max_slots: usize) -> Self {
            Self {
                max_ctx: per_slot_pages * 64,
                kv: MultiSlotPagePool::new(max_pages, per_slot_pages, max_slots).unwrap(),
                l1_invalidations: 0,
                allow_l1_calls: Vec::new(),
                prefill_chunks: Vec::new(),
                decode_batches: Vec::new(),
                reset_calls: Vec::new(),
            }
        }
    }

    impl FlashBatchBackend for FakeFlashBackend {
        fn max_ctx(&self) -> usize {
            self.max_ctx
        }

        fn can_fit_slot(&self, slot: usize, total_tokens: usize) -> bool {
            self.kv.can_fit_tokens(slot, total_tokens)
        }

        fn reset_slot(&mut self, slot: usize) -> Result<(), EngineError> {
            self.kv.reset_slot(slot);
            self.reset_calls.push(slot);
            Ok(())
        }

        fn try_restore_prefix_slot(
            &mut self,
            slot: usize,
            _prompt_ids: &[i32],
            _need_logits: bool,
            allow_l1: bool,
        ) -> Result<CacheLookupOutcome, EngineError> {
            self.allow_l1_calls.push((slot, allow_l1));
            self.kv.reset_slot(slot);
            Ok(CacheLookupOutcome::default())
        }

        fn save_prefix_checkpoint_slot(
            &mut self,
            _slot: usize,
            _prompt_ids: &[i32],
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
            inputs: &[DecodeSlotInput],
            out_topk_vals: &mut [f32],
            out_topk_ids: &mut [i32],
        ) -> Result<(), EngineError> {
            let mut rec = Vec::with_capacity(inputs.len());
            for (bi, inp) in inputs.iter().enumerate() {
                self.kv.ensure_tokens(inp.slot_id, inp.pos + 1)?;
                rec.push((inp.slot_id, inp.tok_id, inp.pos));
                out_topk_vals[bi * GPU_VERIFY_TOPK] = 10.0;
                out_topk_ids[bi * GPU_VERIFY_TOPK] = inp.tok_id + 1;
            }
            self.decode_batches.push(rec);
            Ok(())
        }

        fn record_recent_prompt(&mut self, _prompt_ids: &[i32]) {}

        fn invalidate_l1(&mut self) {
            self.l1_invalidations += 1;
        }
    }

    type TestReqTuple = (
        FlashPendingRequest<()>,
        mpsc::Receiver<TokenBatch>,
        CancellationToken,
        oneshot::Receiver<Result<GenMetrics, InferenceError>>,
    );

    fn make_req(prompt_ids: Vec<i32>, max_tokens: usize) -> TestReqTuple {
        let (tx, rx) = mpsc::channel(32);
        let cancel = CancellationToken::new();
        let (reply_tx, reply_rx) = oneshot::channel();
        let pending = FlashPendingRequest {
            req: GenerateRequest {
                prompt_ids,
                max_tokens,
                eos_id: -1,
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

    #[test]
    fn flash_slot_pool_interleaves_prefill_batches_decode_and_reclaims_cancelled() {
        let mut backend = FakeFlashBackend::new(16, 8, 4);
        let mut pool = FlashSlotPool::new(4).with_prefill_chunk_m(4);
        let mut pending = VecDeque::new();

        let (req0, _rx0, _c0, mut rep0) = make_req(vec![1, 2, 3], 3);
        let (req1, _rx1, cancel1, mut rep1) = make_req(vec![10, 11, 12, 13, 14, 15], 4);
        pending.push_back(req0);
        pending.push_back(req1);

        pool.admit_from_pending(&mut backend, &mut pending);
        assert_eq!(pool.active_count(), 2);
        assert!(pending.is_empty());
        assert_eq!(backend.allow_l1_calls, vec![(0, false), (1, false)]);
        assert!(backend.l1_invalidations >= 2);

        // Step 1: Slot 0 prefills 3 tokens (finishes prefill, emits 100), then Slot 0 decodes (emits 101).
        pool.step_once(&mut backend);
        assert_eq!(backend.prefill_chunks, vec![(0, 0, 3)]);
        assert_eq!(backend.decode_batches, vec![vec![(0, 100, 3)]]);

        // Step 2: Slot 1 prefills chunk 1 (4 tokens), interleaved with Slot 0 decode (emits 102 -> finishes).
        pool.step_once(&mut backend);
        assert_eq!(backend.prefill_chunks, vec![(0, 0, 3), (1, 0, 4)]);
        assert_eq!(backend.decode_batches.len(), 2);
        assert_eq!(pool.active_count(), 1);
        let m0 = rep0.try_recv().unwrap().unwrap();
        assert_eq!(m0.generated, vec![100, 101, 102]);
        assert!(!m0.cancelled);

        // Cancel Slot 1 mid-prefill: next reap must immediately free its KV pages and SlotId.
        cancel1.cancel();
        let reaped = pool.reap_cancelled(&mut backend);
        assert_eq!(reaped, 1);
        assert_eq!(pool.active_count(), 0);
        assert_eq!(backend.kv.free_pages(), 16);
        let m1 = rep1.try_recv().unwrap().unwrap();
        assert!(m1.cancelled);
    }

    #[test]
    fn flash_slot_pool_adopts_spec_continuation_and_hands_back_lone_slot0() {
        let mut backend = FakeFlashBackend::new(16, 8, 4);
        let mut pool = FlashSlotPool::new(4).with_prefill_chunk_m(8);
        let mut pending = VecDeque::new();

        let (req0, _rx0, _c0, _rep0) = make_req(vec![1, 2], 5);
        pool.adopt_spec_continuation(
            &mut backend,
            0,
            req0,
            5,
            YieldedSpecState {
                cur_tok: 50,
                cur_pos: 3,
                generated: vec![50],
                recent_tokens: vec![1, 2, 50],
                stats: SpeculativeStats::default(),
                cache_tier: 0,
                cached_tokens: 0,
                restore_ms: 0.0,
            },
        );
        let (req1, _rx1, _c1, mut rep1) = make_req(vec![7, 8], 1);
        pending.push_back(req1);
        pool.admit_from_pending(&mut backend, &mut pending);
        assert_eq!(pool.active_count(), 2);

        // Step 1: Slot 1 finishes prefill + emits its 1 token and exits; Slot 0 decodes 50 -> 51.
        pool.step_once(&mut backend);
        assert_eq!(pool.active_count(), 1);
        let m1 = rep1.try_recv().unwrap().unwrap();
        assert_eq!(m1.generated, vec![101]);

        // Now only Slot 0 remains in Decoding phase: extract it to resume B==1 DFlash2 spec-decode!
        let resume = pool
            .take_lone_slot0_for_spec(&mut backend)
            .expect("lone slot 0 ready for spec resume");
        assert_eq!(pool.active_count(), 0);
        assert_eq!(resume.cur_tok, 51);
        assert_eq!(resume.cur_pos, 4);
        assert_eq!(resume.generated, vec![50, 51]);
    }

    #[test]
    fn flash_slot_pool_populates_step_metrics_on_completed_b2_slots() {
        use crate::flash_next::prep::ple_real::RealPleCacheStats;
        use crate::flash_next::step_metrics::{
            EngineStepTracker, PrecomputedStepBytes, StepDelta, StepResourceSnapshot,
        };
        use crate::policy::{ExpertResidencyConfig, ExpertResidencyTracker, SwapDecision};
        use std::time::Duration;
        use xedeek_core::{quant::kv_q4::KvQuantMode, ModelConfig};
        use xedeek_l0::L0Counters;
        use xedeek_runtime::telemetry::RequestResourceSnapshot;

        struct MetricsFakeBackend {
            inner: FakeFlashBackend,
            bytes: PrecomputedStepBytes,
            residency: ExpertResidencyTracker,
            l0: L0Counters,
            proc: RequestResourceSnapshot,
            step_tracker: EngineStepTracker,
            slot_trackers: [Option<EngineStepTracker>; MAX_FLASH_NEXT_BATCH_SIZE],
            total_ddr5_bytes: u64,
            total_decode_promos: u64,
            total_pcie_h2d: u64,
            total_majflt: u64,
        }

        impl MetricsFakeBackend {
            fn snap(&self) -> StepResourceSnapshot {
                StepResourceSnapshot::capture_with_proc(
                    &self.residency,
                    1,
                    self.l0,
                    RealPleCacheStats::default(),
                    self.proc,
                )
            }
        }

        impl FlashBatchBackend for MetricsFakeBackend {
            fn max_ctx(&self) -> usize {
                self.inner.max_ctx()
            }
            fn can_fit_slot(&self, slot: usize, total_tokens: usize) -> bool {
                self.inner.can_fit_slot(slot, total_tokens)
            }
            fn reset_slot(&mut self, slot: usize) -> Result<(), EngineError> {
                self.inner.reset_slot(slot)
            }
            fn try_restore_prefix_slot(
                &mut self,
                slot: usize,
                prompt_ids: &[i32],
                need_logits: bool,
                allow_l1: bool,
            ) -> Result<CacheLookupOutcome, EngineError> {
                self.inner
                    .try_restore_prefix_slot(slot, prompt_ids, need_logits, allow_l1)
            }
            fn save_prefix_checkpoint_slot(
                &mut self,
                slot: usize,
                prompt_ids: &[i32],
                next_tok: Option<i32>,
                cache_plan: &PromptCachePlan,
            ) -> Result<(), EngineError> {
                self.inner
                    .save_prefix_checkpoint_slot(slot, prompt_ids, next_tok, cache_plan)
            }
            fn prefill_chunk_slot(
                &mut self,
                slot: usize,
                toks: &[i32],
                pos_start: usize,
                compute_logits: bool,
                want_logits: bool,
            ) -> Result<(i32, Option<Vec<f32>>), EngineError> {
                let before = self.snap();
                self.step_tracker.clear_step_counters();
                let res = self.inner.prefill_chunk_slot(
                    slot,
                    toks,
                    pos_start,
                    compute_logits,
                    want_logits,
                );
                // Slot 0 prefills 100% hot ([0, 1], 0 promos); Slot 1 prefills 0% hot ([2, 3], 1 promo).
                if slot == 0 {
                    self.residency.record_prefill_token(0, &[0, 1], 2)?;
                    self.step_tracker.record_moe_step(
                        false,
                        false,
                        2,
                        0,
                        0,
                        self.bytes.expert_bytes,
                    );
                } else {
                    self.residency.record_prefill_token(0, &[2, 3], 2)?;
                    self.residency.commit_swap(
                        &SwapDecision {
                            layer_idx: 0,
                            promote_expert: 2,
                            evict_expert: 1,
                            vram_slot: 1,
                            promote_freq: 10,
                            evict_freq: 1,
                        },
                        true,
                    )?;
                    self.step_tracker.record_moe_step(
                        false,
                        false,
                        0,
                        2,
                        2,
                        self.bytes.expert_bytes,
                    );
                    self.total_ddr5_bytes += 2 * self.bytes.expert_bytes;
                }
                self.step_tracker
                    .record_gpu_pass(&self.bytes, pos_start + toks.len() - 1);
                let embed_b = (toks.len() as u64) * self.bytes.embed_bytes_per_tok;
                self.step_tracker.record_embed_read(embed_b);
                self.total_ddr5_bytes += embed_b;
                let counters = self.step_tracker.take_step_counters();
                let after = self.snap();
                let delta = StepDelta::between(&before, &after, counters);
                if let Some(tr) = self.slot_trackers[slot].as_mut() {
                    tr.record_step_delta(&delta, &self.bytes, 0, 0, 1, true, toks.len());
                }
                res
            }
            fn decode_batch_slots(
                &mut self,
                inputs: &[DecodeSlotInput],
                out_topk_vals: &mut [f32],
                out_topk_ids: &mut [i32],
            ) -> Result<(), EngineError> {
                let before = self.snap();
                self.step_tracker.clear_step_counters();
                self.inner
                    .decode_batch_slots(inputs, out_topk_vals, out_topk_ids)?;
                let b = inputs.len();
                // Route 1 expert per participating token (hot=0, cold=4) so true mean_active_experts == 1.0.
                let ids: Vec<i32> = inputs
                    .iter()
                    .enumerate()
                    .map(|(i, _)| if i % 2 == 0 { 0 } else { 4 })
                    .collect();
                self.residency.record_decode_round(0, &ids, b, 1)?;
                // Odd extensive counts (1 promo, 1001 PCIe bytes, 3 majflt) exercise exact remainder conservation.
                self.residency.commit_swap(
                    &SwapDecision {
                        layer_idx: 0,
                        promote_expert: 5,
                        evict_expert: 0,
                        vram_slot: 0,
                        promote_freq: 12,
                        evict_freq: 2,
                    },
                    false,
                )?;
                self.residency.commit_swap(
                    &SwapDecision {
                        layer_idx: 0,
                        promote_expert: 0,
                        evict_expert: 5,
                        vram_slot: 0,
                        promote_freq: 14,
                        evict_freq: 3,
                    },
                    false,
                )?;
                // 2 swaps per step when b==1, 1 swap on b==2 would vary; 2 swaps per step => 6 total, plus add odd H2D & majflt.
                self.total_decode_promos += 2;
                self.l0.h2d_bytes += 1001;
                self.total_pcie_h2d += 1001;
                self.proc.majflt += 3;
                self.total_majflt += 3;
                self.step_tracker.record_gpu_pass(&self.bytes, 16);
                self.step_tracker
                    .record_route_wait(Duration::from_millis(2));
                self.step_tracker.record_cpu_cold(Duration::from_millis(4));
                self.step_tracker.record_lm_head(Duration::from_millis(1));
                self.step_tracker.record_moe_step(
                    true,
                    true,
                    1,
                    1,
                    b as u64,
                    self.bytes.expert_bytes,
                );
                self.total_ddr5_bytes += self.bytes.expert_bytes;
                let counters = self.step_tracker.take_step_counters();
                let after = self.snap();
                let delta = StepDelta::between(&before, &after, counters);
                for (bi, inp) in inputs.iter().enumerate() {
                    if let Some(tr) = self.slot_trackers[inp.slot_id].as_mut() {
                        tr.record_step_delta(&delta, &self.bytes, 0, bi, b, false, 0);
                    }
                }
                Ok(())
            }
            fn record_recent_prompt(&mut self, prompt_ids: &[i32]) {
                self.inner.record_recent_prompt(prompt_ids);
            }
            fn invalidate_l1(&mut self) {
                self.inner.invalidate_l1();
            }
            fn begin_slot_metrics(&mut self, slot: usize) {
                self.slot_trackers[slot] = Some(EngineStepTracker::begin_slot());
            }
            fn mark_slot_first_token(
                &mut self,
                slot: usize,
                cached_tokens: usize,
                new_tokens: usize,
            ) {
                if let Some(tr) = self.slot_trackers[slot].as_mut() {
                    tr.account_prefill_untracked(&self.bytes, cached_tokens, new_tokens);
                    tr.mark_first_token();
                }
            }
            fn mark_slot_step_emitted(&mut self, slot: usize) {
                if let Some(tr) = self.slot_trackers[slot].as_mut() {
                    tr.mark_step_emitted();
                }
            }
            fn finish_slot_metrics(
                &mut self,
                slot: usize,
                metrics: &mut GenMetrics,
                prompt_new_tokens: usize,
            ) {
                if let Some(mut tr) = self.slot_trackers[slot].take() {
                    tr.finish_into_metrics(
                        metrics,
                        &self.bytes,
                        &self.residency,
                        self.l0,
                        RealPleCacheStats::default(),
                        0,
                        prompt_new_tokens,
                        0.0,
                    );
                }
            }
            fn discard_slot_metrics(&mut self, slot: usize) {
                self.slot_trackers[slot] = None;
            }
        }

        let cfg = ModelConfig::qwen38_flash_next();
        let mut bytes = PrecomputedStepBytes::compute(
            &cfg,
            KvQuantMode::Q8_0,
            10_000_000_000,
            72_000_000,
            16_384,
            &[2; 48],
            2_000_000,
            34,
        );
        bytes.n_layers = 1;
        let mut residency = ExpertResidencyTracker::new(ExpertResidencyConfig {
            num_layers: 1,
            num_experts: 8,
            hot_capacity: 2,
            cooldown_steps: 0,
            ..Default::default()
        })
        .unwrap();
        residency.init_hot_order(0, &[0, 1]).unwrap();

        let mut backend = MetricsFakeBackend {
            inner: FakeFlashBackend::new(16, 8, 4),
            bytes,
            residency,
            l0: L0Counters::default(),
            proc: RequestResourceSnapshot::default(),
            step_tracker: EngineStepTracker::default(),
            slot_trackers: std::array::from_fn(|_| None),
            total_ddr5_bytes: 0,
            total_decode_promos: 0,
            total_pcie_h2d: 0,
            total_majflt: 0,
        };
        let mut pool = FlashSlotPool::new(4).with_prefill_chunk_m(8);
        let mut pending = VecDeque::new();

        let (req0, _rx0, _c0, mut rep0) = make_req(vec![1, 2, 3], 3);
        let (req1, _rx1, _c1, mut rep1) = make_req(vec![4, 5, 6], 3);
        pending.push_back(req0);
        pending.push_back(req1);

        pool.admit_from_pending(&mut backend, &mut pending);
        // Step 1: Slot 0 prefills + decodes 1 token (gen=2).
        pool.step_once(&mut backend);
        // Step 2: Slot 1 prefills (while Slot 0 is active!) + B=2 batched decode (Slot 0 finishes gen=3, Slot 1 gen=2).
        pool.step_once(&mut backend);
        // Step 3: Slot 1 decodes 1 token (Slot 1 finishes gen=3).
        pool.step_once(&mut backend);

        assert_eq!(pool.active_count(), 0);
        let m0 = rep0.try_recv().unwrap().unwrap();
        let m1 = rep1.try_recv().unwrap().unwrap();

        // Step timing, k_hist[0], waterfall, and unsplit true bus DDR5 GB/s.
        assert_eq!(m0.verify_rounds, 2);
        assert_eq!(m0.k_hist[0], 2);
        assert!(m0.ms_per_step > 0.0);
        assert!((m0.tokens_per_step - 1.0).abs() < 1e-6);
        assert!((m0.route_wait_ms - 4.0).abs() < 1e-6);
        assert!((m0.cpu_cold_ms - 8.0).abs() < 1e-6);
        assert!((m0.lm_head_ms - 2.0).abs() < 1e-6);
        assert!((m0.ddr5_gb_s - 0.5).abs() < 1e-6);

        assert_eq!(m1.verify_rounds, 2);
        assert_eq!(m1.k_hist[0], 2);
        assert!(m1.ms_per_step > 0.0);
        assert!((m1.tokens_per_step - 1.0).abs() < 1e-6);
        assert!((m1.route_wait_ms - 4.0).abs() < 1e-6);
        assert!((m1.cpu_cold_ms - 8.0).abs() < 1e-6);
        assert!((m1.lm_head_ms - 2.0).abs() < 1e-6);
        assert!((m1.ddr5_gb_s - 0.5).abs() < 1e-6);

        // Zero cross-slot prefill contamination.
        assert!((m0.prefill_vram_hit_rate - 1.0).abs() < 1e-6);
        assert_eq!(m0.prefill_promotions, 0);
        assert!((m1.prefill_vram_hit_rate - 0.0).abs() < 1e-6);
        assert_eq!(m1.prefill_promotions, 1);

        // Uninflated mean_active_experts (1 expert routed per token per layer, NOT 2x).
        assert!((m0.mean_active_experts - 1.0).abs() < 1e-6);
        assert!((m1.mean_active_experts - 1.0).abs() < 1e-6);

        // Exact integer conservation of extensive counts across concurrent B=2 slots.
        assert_eq!(
            m0.hw.ddr5_read_bytes + m1.hw.ddr5_read_bytes,
            backend.total_ddr5_bytes
        );
        assert_eq!(
            m0.decode_promotions + m1.decode_promotions,
            backend.total_decode_promos
        );
        assert_eq!(
            m0.hw.pcie_h2d_bytes + m1.hw.pcie_h2d_bytes,
            backend.total_pcie_h2d
        );
        assert_eq!(m0.hw.majflt + m1.hw.majflt, backend.total_majflt);
    }

    #[test]
    fn flash_slot_pool_uses_full_chunk_when_idle_and_256_when_decoding() {
        let mut backend = FakeFlashBackend::new(32, 16, 4);
        let mut pool = FlashSlotPool::new(4);
        let mut pending = VecDeque::new();

        // 1. With 0 decoding slots, a 512-token prompt prefills in a single 512-token chunk.
        let (req0, _rx0, _c0, _rep0) = make_req(vec![1; 512], 5);
        pending.push_back(req0);
        pool.admit_from_pending(&mut backend, &mut pending);
        assert_eq!(pool.active_count(), 1);

        pool.step_once(&mut backend);
        assert_eq!(backend.prefill_chunks, vec![(0, 0, 512)]);
        assert_eq!(backend.decode_batches, vec![vec![(0, 100, 512)]]);

        // 2. With >= 1 active decoding slot (Slot 0), a 512-token prompt on Slot 1 prefills in
        //    256-token chunks interleaved with Slot 0 decode steps.
        let (req1, _rx1, _c1, _rep1) = make_req(vec![2; 512], 3);
        pending.push_back(req1);
        pool.admit_from_pending(&mut backend, &mut pending);
        assert_eq!(pool.active_count(), 2);

        // First interleaved step: Slot 1 prefills [0..256], Slot 0 decodes token 101 at pos 513.
        pool.step_once(&mut backend);
        assert_eq!(backend.prefill_chunks, vec![(0, 0, 512), (1, 0, 256)]);
        assert_eq!(
            backend.decode_batches,
            vec![vec![(0, 100, 512)], vec![(0, 101, 513)]]
        );

        // Second interleaved step: Slot 1 prefills [256..512] and joins Slot 0 in B=2 decode.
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
    fn flash_slot_pool_supports_b8_and_zero_proc_storm_decode_metrics() {
        use crate::flash_next::prep::ple_real::RealPleCacheStats;
        use crate::flash_next::step_metrics::{
            EngineStepTracker, PrecomputedStepBytes, StepDelta, StepResourceSnapshot,
        };
        use crate::policy::{ExpertResidencyConfig, ExpertResidencyTracker};
        use std::time::Duration;
        use xedeek_core::{quant::kv_q4::KvQuantMode, ModelConfig};
        use xedeek_l0::L0Counters;
        use xedeek_runtime::telemetry::RequestResourceSnapshot;

        struct InProcessStepBackend {
            inner: FakeFlashBackend,
            bytes: PrecomputedStepBytes,
            residency: ExpertResidencyTracker,
            l0: L0Counters,
            proc_now: RequestResourceSnapshot,
            batch_proc_cursor: Option<RequestResourceSnapshot>,
            proc_snapshot_calls: usize,
            decode_proc_snapshot_calls: usize,
            step_tracker: EngineStepTracker,
            slot_trackers: [Option<EngineStepTracker>; MAX_FLASH_NEXT_BATCH_SIZE],
        }

        impl InProcessStepBackend {
            fn snap_in_process(&self) -> StepResourceSnapshot {
                StepResourceSnapshot::capture_in_process(
                    &self.residency,
                    1,
                    self.l0,
                    RealPleCacheStats::default(),
                )
            }

            fn flush_batch_proc_across_active(&mut self) {
                self.proc_snapshot_calls += 1;
                let now = self.proc_now;
                if let Some(prev) = self.batch_proc_cursor.replace(now) {
                    let active_slots: Vec<usize> = self
                        .slot_trackers
                        .iter()
                        .enumerate()
                        .filter_map(|(idx, tr)| tr.is_some().then_some(idx))
                        .collect();
                    let n = active_slots.len();
                    for (bi, s) in active_slots.into_iter().enumerate() {
                        if let Some(tr) = self.slot_trackers[s].as_mut() {
                            tr.record_proc_delta(&prev, &now, bi, n);
                        }
                    }
                }
            }
        }

        impl FlashBatchBackend for InProcessStepBackend {
            fn max_ctx(&self) -> usize {
                self.inner.max_ctx()
            }
            fn can_fit_slot(&self, slot: usize, total_tokens: usize) -> bool {
                self.inner.can_fit_slot(slot, total_tokens)
            }
            fn reset_slot(&mut self, slot: usize) -> Result<(), EngineError> {
                self.inner.reset_slot(slot)
            }
            fn try_restore_prefix_slot(
                &mut self,
                slot: usize,
                prompt_ids: &[i32],
                need_logits: bool,
                allow_l1: bool,
            ) -> Result<CacheLookupOutcome, EngineError> {
                self.inner
                    .try_restore_prefix_slot(slot, prompt_ids, need_logits, allow_l1)
            }
            fn save_prefix_checkpoint_slot(
                &mut self,
                slot: usize,
                prompt_ids: &[i32],
                next_tok: Option<i32>,
                cache_plan: &PromptCachePlan,
            ) -> Result<(), EngineError> {
                self.inner
                    .save_prefix_checkpoint_slot(slot, prompt_ids, next_tok, cache_plan)
            }
            fn prefill_chunk_slot(
                &mut self,
                slot: usize,
                toks: &[i32],
                pos_start: usize,
                compute_logits: bool,
                want_logits: bool,
            ) -> Result<(i32, Option<Vec<f32>>), EngineError> {
                let before = self.snap_in_process();
                self.step_tracker.clear_step_counters();
                let res = self.inner.prefill_chunk_slot(
                    slot,
                    toks,
                    pos_start,
                    compute_logits,
                    want_logits,
                );
                self.step_tracker
                    .record_gpu_pass(&self.bytes, pos_start + toks.len() - 1);
                let counters = self.step_tracker.take_step_counters();
                let after = self.snap_in_process();
                let delta = StepDelta::between(&before, &after, counters);
                if let Some(tr) = self.slot_trackers[slot].as_mut() {
                    tr.record_step_delta(&delta, &self.bytes, 0, 0, 1, true, toks.len());
                }
                res
            }
            fn decode_batch_slots(
                &mut self,
                inputs: &[DecodeSlotInput],
                out_topk_vals: &mut [f32],
                out_topk_ids: &mut [i32],
            ) -> Result<(), EngineError> {
                let before = self.snap_in_process();
                self.step_tracker.clear_step_counters();
                self.inner
                    .decode_batch_slots(inputs, out_topk_vals, out_topk_ids)?;
                let b = inputs.len();
                // 3 hot (id=0) + 1 cold (id=4) per token => exact 75% decode_vram_hit_rate for any b.
                let ids: Vec<i32> = std::iter::repeat_n([0, 0, 0, 4], b).flatten().collect();
                self.residency.record_decode_round(0, &ids, b, 4)?;
                self.step_tracker.record_gpu_pass(&self.bytes, 32);
                self.step_tracker
                    .record_route_wait(Duration::from_millis(3));
                self.step_tracker.record_cpu_cold(Duration::from_millis(5));
                self.step_tracker.record_lm_head(Duration::from_millis(1));
                self.step_tracker.record_moe_step(
                    true,
                    true,
                    1,
                    2,
                    (b / 4).max(1) as u64,
                    self.bytes.expert_bytes,
                );
                // Advance simulated OS counters without reading /proc inside decode_batch_slots (<250ms TTL).
                self.proc_now.io_read_bytes += 1003;
                self.proc_now.ccs_cycles = Some(self.proc_now.ccs_cycles.unwrap_or(0) + 750);
                self.proc_now.ccs_total_cycles =
                    Some(self.proc_now.ccs_total_cycles.unwrap_or(0) + 1000);
                self.proc_now.gpu_energy_joules =
                    Some(self.proc_now.gpu_energy_joules.unwrap_or(0.0) + 0.5);
                let counters = self.step_tracker.take_step_counters();
                let after = self.snap_in_process();
                let delta = StepDelta::between(&before, &after, counters);
                for (bi, inp) in inputs.iter().enumerate() {
                    if let Some(tr) = self.slot_trackers[inp.slot_id].as_mut() {
                        tr.record_step_delta(&delta, &self.bytes, 0, bi, b, false, 0);
                    }
                }
                Ok(())
            }
            fn record_recent_prompt(&mut self, prompt_ids: &[i32]) {
                self.inner.record_recent_prompt(prompt_ids);
            }
            fn invalidate_l1(&mut self) {
                self.inner.invalidate_l1();
            }
            fn begin_slot_metrics(&mut self, slot: usize) {
                if self.batch_proc_cursor.is_none() {
                    self.proc_snapshot_calls += 1;
                    self.batch_proc_cursor = Some(self.proc_now);
                }
                self.slot_trackers[slot] = Some(EngineStepTracker::begin_slot());
            }
            fn mark_slot_first_token(
                &mut self,
                slot: usize,
                cached_tokens: usize,
                new_tokens: usize,
            ) {
                if let Some(tr) = self.slot_trackers[slot].as_mut() {
                    tr.account_prefill_untracked(&self.bytes, cached_tokens, new_tokens);
                    tr.mark_first_token();
                }
            }
            fn mark_slot_step_emitted(&mut self, slot: usize) {
                if let Some(tr) = self.slot_trackers[slot].as_mut() {
                    tr.mark_step_emitted();
                }
            }
            fn finish_slot_metrics(
                &mut self,
                slot: usize,
                metrics: &mut GenMetrics,
                prompt_new_tokens: usize,
            ) {
                let active_cnt = self.slot_trackers.iter().filter(|t| t.is_some()).count();
                let needs_flush = self.slot_trackers[slot]
                    .as_ref()
                    .is_some_and(|tr| !tr.has_proc_sample() || active_cnt == 1);
                if needs_flush {
                    self.flush_batch_proc_across_active();
                }
                if let Some(mut tr) = self.slot_trackers[slot].take() {
                    tr.finish_into_metrics(
                        metrics,
                        &self.bytes,
                        &self.residency,
                        self.l0,
                        RealPleCacheStats::default(),
                        0,
                        prompt_new_tokens,
                        0.0,
                    );
                }
                if self.slot_trackers.iter().all(Option::is_none) {
                    self.batch_proc_cursor = None;
                }
            }
            fn discard_slot_metrics(&mut self, slot: usize) {
                self.slot_trackers[slot] = None;
                if self.slot_trackers.iter().all(Option::is_none) {
                    self.batch_proc_cursor = None;
                }
            }
        }

        let cfg = ModelConfig::qwen38_flash_next();
        let mut bytes = PrecomputedStepBytes::compute(
            &cfg,
            KvQuantMode::Q8_0,
            10_000_000_000,
            72_000_000,
            16_384,
            &[2; 48],
            2_000_000,
            34,
        );
        bytes.n_layers = 1;
        let mut residency = ExpertResidencyTracker::new(ExpertResidencyConfig {
            num_layers: 1,
            num_experts: 8,
            hot_capacity: 2,
            cooldown_steps: 0,
            ..Default::default()
        })
        .unwrap();
        residency.init_hot_order(0, &[0, 1]).unwrap();

        let mut backend = InProcessStepBackend {
            inner: FakeFlashBackend::new(64, 8, 8),
            bytes,
            residency,
            l0: L0Counters::default(),
            proc_now: RequestResourceSnapshot {
                io_read_bytes: 500,
                ccs_cycles: Some(1_000),
                ccs_total_cycles: Some(2_000),
                gpu_energy_joules: Some(10.0),
                ..Default::default()
            },
            batch_proc_cursor: None,
            proc_snapshot_calls: 0,
            decode_proc_snapshot_calls: 0,
            step_tracker: EngineStepTracker::default(),
            slot_trackers: std::array::from_fn(|_| None),
        };
        let mut pool = FlashSlotPool::new(8).with_prefill_chunk_m(8);
        let mut pending = VecDeque::new();
        let mut rxs = Vec::new();
        let mut replies = Vec::new();
        let mut push_req = |p: Vec<i32>| {
            let (req, rx, _c, rep) = make_req(p, 10);
            pending.push_back(req);
            rxs.push(rx);
            replies.push(rep);
        };
        push_req(vec![1, 2]);
        push_req(vec![2, 3]);
        push_req(vec![3, 4]);
        push_req(vec![4, 5]);
        push_req(vec![5, 6]);
        push_req(vec![6, 7]);
        push_req(vec![7, 8]);
        push_req(vec![8, 9]);

        pool.admit_from_pending(&mut backend, &mut pending);
        assert_eq!(pool.active_count(), 8);
        assert!(pending.is_empty());
        // Single shared cursor seed for the entire 8-request admission burst.
        assert_eq!(backend.proc_snapshot_calls, 1);

        // Steps 1..8: prefill 1 slot/step (reaching B=8 on step 8); steps 9..16 drain all 8 slots.
        std::iter::repeat_with(|| pool.step_once(&mut backend))
            .take(16)
            .for_each(drop);
        assert_eq!(
            backend.inner.decode_batches[7].len(),
            8,
            "step 8 must decode all 8 slots together"
        );
        assert_eq!(pool.active_count(), 0);
        assert!(backend.batch_proc_cursor.is_none());
        assert_eq!(backend.decode_proc_snapshot_calls, 0);
        // 1 seed on admission + 1 flush on first finishing slot (short <250ms run) + 1 tail flush on final slot.
        assert_eq!(backend.proc_snapshot_calls, 3);

        let all_metrics: Vec<GenMetrics> = replies
            .into_iter()
            .map(|mut r| r.try_recv().unwrap().unwrap())
            .collect();
        let m7 = &all_metrics[7];
        assert_eq!(m7.verify_rounds, 9);
        assert!((m7.route_wait_ms - 27.0).abs() < 1e-6);
        assert!((m7.cpu_cold_ms - 45.0).abs() < 1e-6);
        assert!((m7.lm_head_ms - 9.0).abs() < 1e-6);
        assert!((m7.ddr5_gb_s - 0.8).abs() < 1e-6);
        assert!((m7.decode_vram_hit_rate - 0.75).abs() < 1e-6);

        // Exact 1.0x conservation of extensive OS/GPU counters across all 8 concurrent slots (16 steps).
        let total_joules: f64 = all_metrics.iter().map(|m| m.hw.gpu_joules).sum();
        let total_nvme_read: u64 = all_metrics.iter().map(|m| m.hw.nvme_read_bytes).sum();
        assert!(
            (total_joules - 8.0).abs() < 1e-9,
            "expected exact 1.0x 8.0 J total, got {total_joules}"
        );
        assert_eq!(
            total_nvme_read,
            16 * 1003,
            "expected exact 1.0x nvme_read_bytes conservation"
        );
        // Every slot (even <250ms runs) gets accurate gpu_ccs_busy_ratio == 0.75.
        assert!(all_metrics
            .iter()
            .all(|m| (m.hw.gpu_ccs_busy_ratio - 0.75).abs() < 1e-6));
        drop(rxs);
    }

    #[test]
    fn admit_from_pending_stops_before_multimodal_request() {
        let mut backend = FakeFlashBackend::new(16, 8, 4);
        let mut pool = FlashSlotPool::new(4);
        let mut pending = VecDeque::new();

        let (text_req, _rx0, _c0, _rep0) = make_req(vec![1, 2, 3], 4);
        let (mut mm_req, _rx1, _c1, _rep1) = make_req(vec![10, 11, 12, 13], 4);
        mm_req
            .req
            .multimodal_inputs
            .push(xedeek_runtime::api::MultimodalEmbedding {
                token_offset: 1,
                grid_thw: [1, 2, 2],
                embeddings_f16: vec![0u16; 4],
            });
        let (trailing_text, _rx2, _c2, _rep2) = make_req(vec![20, 21], 4);
        pending.push_back(text_req);
        pending.push_back(mm_req);
        pending.push_back(trailing_text);

        pool.admit_from_pending(&mut backend, &mut pending);
        assert_eq!(
            pool.active_count(),
            1,
            "only leading text request should be admitted"
        );
        assert_eq!(
            pending.len(),
            2,
            "multimodal and trailing requests must remain queued"
        );
        assert_eq!(pending.front().unwrap().req.multimodal_inputs.len(), 1);

        // Subsequent call with multimodal at front must admit nothing.
        pool.admit_from_pending(&mut backend, &mut pending);
        assert_eq!(pool.active_count(), 1);
        assert_eq!(pending.len(), 2);
    }
}
