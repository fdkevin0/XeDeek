//! Iteration-level continuous batching slot pool (`SlotPool`) for `ManagedCausalEngine`.
//!
//! Runs on the immortal `xedeek-gpu` OS thread: interleaves chunked prefill (`CB_PREFILL_CHUNK_M = 256`)
//! with batched `M = B` decode (`k = 0`), immediately reclaims cancelled/closed streams, and adopts
//! yielded `B == 1` speculative continuations when a second concurrent request arrives.

use std::collections::VecDeque;
use std::time::Instant;

use tokio::sync::{mpsc, oneshot};
use tokio_util::sync::CancellationToken;
use xedeek_runtime::api::{GenMetrics, GenerateRequest, InferenceError, TokenBatch};
use xedeek_runtime::sampler::TokenSampler;

use crate::causal_target::{fill_custom_spec, send_stream_event, CausalTarget, CustomSpecOutput};
use crate::causal_target::{SpeculativeStats, MAX_VERIFY_M};
use crate::lm_head::LM_VERIFY_TOPK;
use crate::EngineError;

/// Maximum prompt tokens prefilled per chunk when interleaving prefill with active decode slots.
pub const CB_PREFILL_CHUNK_M: usize = 256;

/// Live single-sequence speculative state handed off into [`SlotPool`] when `B` grows from `1` to `>= 2`.
pub(crate) struct SpecContinuation {
    pub(crate) cur_tok: i32,
    pub(crate) cur_pos: usize,
    pub(crate) generated: Vec<i32>,
    pub(crate) recent: Vec<i32>,
    pub(crate) t_dec: Instant,
    pub(crate) stats: SpeculativeStats,
    pub(crate) cache_tier: i32,
    pub(crate) cached_tokens: i32,
    pub(crate) prefix_restore_ms: f64,
    pub(crate) prefill_ms: f64,
}

/// Queued generation request waiting for admission into [`SlotPool`].
pub(crate) struct PendingRequest<G> {
    pub(crate) req: GenerateRequest,
    pub(crate) tx: mpsc::Sender<TokenBatch>,
    pub(crate) cancel: CancellationToken,
    pub(crate) reply: oneshot::Sender<Result<GenMetrics, InferenceError>>,
    pub(crate) guard: G,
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
    },
}

struct ActiveSlot<G> {
    slot_id: usize,
    req: GenerateRequest,
    max_gen: usize,
    tx: mpsc::Sender<TokenBatch>,
    cancel: CancellationToken,
    reply: oneshot::Sender<Result<GenMetrics, InferenceError>>,
    _guard: G,
    phase: SlotPhase,
    sampler: Option<TokenSampler>,
    recent: Vec<i32>,
    metrics: GenMetrics,
    spec_stats: Option<SpeculativeStats>,
}

impl<G> ActiveSlot<G> {
    fn is_cancelled_or_closed(&self) -> bool {
        self.cancel.is_cancelled() || self.tx.is_closed()
    }

    fn finish(mut self, target: &mut impl CausalTarget, cancelled: bool) {
        target.reset_slot(self.slot_id).ok();
        if let SlotPhase::Decoding { t_dec, .. } = self.phase {
            let decode_ms = t_dec.elapsed().as_secs_f64() * 1000.0;
            if let Some(mut stats) = self.spec_stats.take() {
                stats.decode_ms = decode_ms;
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
                self.metrics.tok_s =
                    crate::compute_decode_tok_s(self.metrics.generated.len(), decode_ms);
            }
        }
        self.metrics.cancelled = cancelled;
        let _ = self.reply.send(Ok(self.metrics));
    }

    fn fail(self, target: &mut impl CausalTarget, err: EngineError) {
        target.reset_slot(self.slot_id).ok();
        let _ = self.reply.send(Err(err.into_server_error()));
    }
}

/// Fixed-capacity continuous-batching slot pool (`0..max_slots`) driven by the `xedeek-gpu` thread.
pub(crate) struct SlotPool<G> {
    slots: Vec<Option<ActiveSlot<G>>>,
    prefill_chunk_m: usize,
}

impl<G> SlotPool<G> {
    /// Creates an empty [`SlotPool`] supporting up to `max_slots` concurrent active sequences.
    #[must_use]
    pub(crate) fn new(max_slots: usize) -> Self {
        let cap = max_slots.clamp(1, MAX_VERIFY_M);
        let mut slots = Vec::with_capacity(cap);
        for _ in 0..cap {
            slots.push(None);
        }
        Self {
            slots,
            prefill_chunk_m: CB_PREFILL_CHUNK_M,
        }
    }

    /// Overrides the chunked-prefill size (primarily for deterministic unit testing).
    #[cfg(test)]
    pub(crate) fn with_prefill_chunk_m(mut self, chunk_m: usize) -> Self {
        self.prefill_chunk_m = chunk_m.max(1);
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
        slot_id: usize,
        pending: PendingRequest<G>,
        max_gen: usize,
        cont: SpecContinuation,
    ) {
        let greedy = pending.req.sampling.is_pure_greedy();
        let sampler = (!greedy).then(|| TokenSampler::new(pending.req.sampling.clone()));
        let metrics = GenMetrics {
            generated: cont.generated,
            cache_tier: cont.cache_tier,
            cached_tokens: cont.cached_tokens,
            prefix_restore_ms: cont.prefix_restore_ms,
            prefill_ms: cont.prefill_ms,
            ..Default::default()
        };
        self.slots[slot_id] = Some(ActiveSlot {
            slot_id,
            req: pending.req,
            max_gen,
            tx: pending.tx,
            cancel: pending.cancel,
            reply: pending.reply,
            _guard: pending.guard,
            phase: SlotPhase::Decoding {
                cur_tok: cont.cur_tok,
                pos: cont.cur_pos,
                t_dec: cont.t_dec,
            },
            sampler,
            recent: cont.recent,
            metrics,
            spec_stats: Some(cont.stats),
        });
    }

    /// Immediately reaps any active slot whose client disconnected or cancelled, reclaiming its KV pages.
    pub(crate) fn reap_cancelled(&mut self, target: &mut impl CausalTarget) -> usize {
        let mut reaped = 0usize;
        for slot_opt in &mut self.slots {
            if slot_opt
                .as_ref()
                .is_some_and(ActiveSlot::is_cancelled_or_closed)
            {
                if let Some(slot) = slot_opt.take() {
                    slot.finish(target, true);
                    reaped += 1;
                }
            }
        }
        reaped
    }

    /// Cancels and reclaims all active slots (used on engine shutdown).
    pub(crate) fn cancel_all(&mut self, target: &mut impl CausalTarget) {
        for slot_opt in &mut self.slots {
            if let Some(slot) = slot_opt.take() {
                slot.finish(target, true);
            }
        }
    }

    /// Admits queued requests into free slots whenever both a slot and sufficient shared KV pages exist.
    pub(crate) fn admit_from_pending(
        &mut self,
        target: &mut impl CausalTarget,
        max_ctx: usize,
        pending: &mut VecDeque<PendingRequest<G>>,
    ) {
        while let Some(slot_id) = self.first_free_slot() {
            let Some(front) = pending.front() else {
                break;
            };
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
            if !target.can_fit_slot(slot_id, prompt_len) {
                break;
            }
            let item = pending.pop_front().expect("front exists");
            let greedy = item.req.sampling.is_pure_greedy();
            let max_restore = if greedy {
                prompt_len
            } else {
                prompt_len.saturating_sub(1)
            };
            let t_pre = Instant::now();
            let restore = match target.try_restore_prefix_slot(
                slot_id,
                &item.req.prompt_ids,
                max_restore,
                !greedy,
            ) {
                Ok(r) => r,
                Err(err) => {
                    target.reset_slot(slot_id).ok();
                    let _ = item.reply.send(Err(err.into_server_error()));
                    continue;
                }
            };
            if restore.cached_tokens == 0 {
                if let Err(err) = target.reset_slot(slot_id) {
                    let _ = item.reply.send(Err(err.into_server_error()));
                    continue;
                }
            }
            let mut metrics = GenMetrics {
                cache_tier: restore.cache_tier,
                cached_tokens: restore.cached_tokens as i32,
                prefix_restore_ms: restore.restore_ms,
                ..Default::default()
            };
            let sampler = (!greedy).then(|| TokenSampler::new(item.req.sampling.clone()));
            let mut recent = if greedy {
                Vec::new()
            } else {
                item.req.prompt_ids.clone()
            };

            if restore.cached_tokens == prompt_len {
                let first_tok = restore.exact_next_token.unwrap_or(0);
                metrics.prefill_ms = restore.restore_ms;
                metrics.generated.push(first_tok);
                if !greedy {
                    recent.push(first_tok);
                }
                let send_err = !send_stream_event(
                    &item.tx,
                    TokenBatch::from_tokens(vec![first_tok]),
                    &item.cancel,
                );
                let hit_eos = item.req.eos_id >= 0 && first_tok == item.req.eos_id;
                if send_err
                    || item.cancel.is_cancelled()
                    || hit_eos
                    || metrics.generated.len() >= max_gen
                {
                    target.reset_slot(slot_id).ok();
                    metrics.cancelled = send_err || item.cancel.is_cancelled();
                    let _ = item.reply.send(Ok(metrics));
                    continue;
                }
                self.slots[slot_id] = Some(ActiveSlot {
                    slot_id,
                    req: item.req,
                    max_gen,
                    tx: item.tx,
                    cancel: item.cancel,
                    reply: item.reply,
                    _guard: item.guard,
                    phase: SlotPhase::Decoding {
                        cur_tok: first_tok,
                        pos: prompt_len,
                        t_dec: Instant::now(),
                    },
                    sampler,
                    recent,
                    metrics,
                    spec_stats: None,
                });
            } else {
                self.slots[slot_id] = Some(ActiveSlot {
                    slot_id,
                    req: item.req,
                    max_gen,
                    tx: item.tx,
                    cancel: item.cancel,
                    reply: item.reply,
                    _guard: item.guard,
                    phase: SlotPhase::Prefilling {
                        cursor: restore.cached_tokens,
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

    /// Executes one iteration of chunked prefill (at most one chunk) + one batched decode step
    /// across all currently decoding slots.
    pub(crate) fn step_once(
        &mut self,
        target: &mut impl CausalTarget,
        max_ctx: usize,
        vvals: &mut [f32],
        vids: &mut [i32],
    ) {
        self.step_one_prefill_chunk(target, max_ctx);
        self.step_decode_batch(target, max_ctx, vvals, vids);
    }

    fn step_one_prefill_chunk(&mut self, target: &mut impl CausalTarget, max_ctx: usize) {
        let Some(idx) = self.slots.iter().position(|s| {
            matches!(
                s.as_ref().map(|a| &a.phase),
                Some(SlotPhase::Prefilling { .. })
            )
        }) else {
            return;
        };
        let mut slot = self.slots[idx].take().expect("slot present");
        let SlotPhase::Prefilling { cursor, t_pre } = slot.phase else {
            unreachable!()
        };
        let prompt_len = slot.req.prompt_ids.len();
        let next_cp = crate::kv::build_checkpoints(prompt_len, cursor, 0, &slot.req.cache_plan)
            .into_iter()
            .next();
        let mut take = (prompt_len - cursor).min(self.prefill_chunk_m);
        let hit_cp = next_cp.is_some_and(|cp| cp <= cursor + take);
        if let Some(cp) = next_cp.filter(|&cp| cp <= cursor + take) {
            take = cp - cursor;
        }
        let is_last = cursor + take == prompt_len;
        let greedy = slot.sampler.is_none();

        let res = target.prefill_chunk_slot(
            slot.slot_id,
            &slot.req.prompt_ids[cursor..cursor + take],
            cursor,
            is_last,
            is_last && !greedy,
        );
        let (argmax_tok, logits_opt) = match res {
            Ok(v) => v,
            Err(err) => {
                slot.fail(target, err);
                return;
            }
        };

        if hit_cp {
            let _ = target
                .save_prefix_checkpoint_slot(slot.slot_id, &slot.req.prompt_ids[..cursor + take]);
        }

        if !is_last {
            slot.phase = SlotPhase::Prefilling {
                cursor: cursor + take,
                t_pre,
            };
            self.slots[idx] = Some(slot);
            return;
        }

        let _ = target.save_prefix_checkpoint_slot(slot.slot_id, &slot.req.prompt_ids);
        slot.metrics.prefill_ms = t_pre.elapsed().as_secs_f64() * 1000.0;
        let first_tok = match (slot.sampler.as_mut(), logits_opt) {
            (Some(smp), Some(mut logits)) => smp.sample(&mut logits, &slot.recent),
            _ => argmax_tok,
        };
        slot.metrics.generated.push(first_tok);
        if slot.sampler.is_some() {
            slot.recent.push(first_tok);
        }
        let send_err = !send_stream_event(
            &slot.tx,
            TokenBatch::from_tokens(vec![first_tok]),
            &slot.cancel,
        );
        let cancelled = send_err || slot.cancel.is_cancelled();
        let hit_eos = slot.req.eos_id >= 0 && first_tok == slot.req.eos_id;
        if cancelled
            || hit_eos
            || slot.metrics.generated.len() >= slot.max_gen
            || prompt_len >= max_ctx
        {
            slot.finish(target, cancelled);
            return;
        }
        slot.phase = SlotPhase::Decoding {
            cur_tok: first_tok,
            pos: prompt_len,
            t_dec: Instant::now(),
        };
        self.slots[idx] = Some(slot);
    }

    fn step_decode_batch(
        &mut self,
        target: &mut impl CausalTarget,
        max_ctx: usize,
        vvals: &mut [f32],
        vids: &mut [i32],
    ) {
        let mut dec_indices = [0usize; MAX_VERIFY_M];
        let mut slot_ids = [0usize; MAX_VERIFY_M];
        let mut cur_toks = [0i32; MAX_VERIFY_M];
        let mut positions = [0usize; MAX_VERIFY_M];
        let mut b = 0usize;

        for (idx, slot_opt) in self.slots.iter().enumerate() {
            if b >= MAX_VERIFY_M {
                break;
            }
            if let Some(slot) = slot_opt {
                if let SlotPhase::Decoding { cur_tok, pos, .. } = slot.phase {
                    dec_indices[b] = idx;
                    slot_ids[b] = slot.slot_id;
                    cur_toks[b] = cur_tok;
                    positions[b] = pos;
                    b += 1;
                }
            }
        }
        if b == 0 {
            return;
        }

        let need = b * LM_VERIFY_TOPK;
        if let Err(err) = target.decode_batch_topk64(
            &slot_ids[..b],
            &cur_toks[..b],
            &positions[..b],
            &mut vvals[..need],
            &mut vids[..need],
        ) {
            for &idx in &dec_indices[..b] {
                if let Some(slot) = self.slots[idx].take() {
                    slot.fail(target, EngineError::Runtime(err.to_string()));
                }
            }
            return;
        }

        for i in 0..b {
            let idx = dec_indices[i];
            let Some(mut slot) = self.slots[idx].take() else {
                continue;
            };
            let r = i * LM_VERIFY_TOPK;
            let next_tok = match slot.sampler.as_mut() {
                Some(smp) => smp.sample_from_topk(
                    &vvals[r..r + LM_VERIFY_TOPK],
                    &vids[r..r + LM_VERIFY_TOPK],
                    &slot.recent,
                ),
                None => vids[r],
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
            let cancelled = send_err || slot.cancel.is_cancelled();
            let hit_eos = slot.req.eos_id >= 0 && next_tok == slot.req.eos_id;
            let next_pos = positions[i] + 1;
            if let SlotPhase::Decoding { cur_tok, pos, .. } = &mut slot.phase {
                *cur_tok = next_tok;
                *pos = next_pos;
            }
            if cancelled
                || hit_eos
                || slot.metrics.generated.len() >= slot.max_gen
                || next_pos >= max_ctx
            {
                slot.finish(target, cancelled);
            } else {
                self.slots[idx] = Some(slot);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kv::paged::MultiSlotPagePool;
    use xedeek_runtime::api::PromptCachePlan;
    use xedeek_runtime::sampler::SamplingParams;
    use xedeek_runtime::telemetry::ModelRuntimeInfo;

    struct MockBatchedTarget {
        kv: MultiSlotPagePool,
        prefill_chunks: usize,
        batch_sizes: Vec<usize>,
    }

    impl MockBatchedTarget {
        fn new(max_pages: usize, per_slot_pages: usize, max_slots: usize) -> Self {
            Self {
                kv: MultiSlotPagePool::new(max_pages, per_slot_pages, max_slots).unwrap(),
                prefill_chunks: 0,
                batch_sizes: Vec::new(),
            }
        }
    }

    impl CausalTarget for MockBatchedTarget {
        fn runtime_info(&self) -> ModelRuntimeInfo {
            ModelRuntimeInfo {
                model_name: "mock-cb".into(),
                max_ctx: 256,
                ..Default::default()
            }
        }
        fn load_ms(&self) -> f64 {
            1.0
        }
        fn enter_idle(&mut self) -> Result<(), EngineError> {
            Ok(())
        }
        fn reset_state(&mut self) -> Result<(), EngineError> {
            self.kv.reset_slot(0);
            Ok(())
        }
        fn prefill(
            &mut self,
            prompt: &[i32],
            pos: usize,
            _: bool,
            _: bool,
        ) -> Result<(i32, Option<Vec<f32>>), EngineError> {
            self.prefill_chunk_slot(0, prompt, pos, true, false)
        }
        fn decode_one(
            &mut self,
            tok: i32,
            pos: usize,
            _: bool,
        ) -> Result<(i32, Option<Vec<f32>>), EngineError> {
            self.kv.ensure_tokens(0, pos + 1)?;
            Ok((tok + 1, None))
        }
        fn max_batch_size(&self) -> usize {
            self.kv.max_slots()
        }
        fn can_fit_slot(&self, slot: usize, total_tokens: usize) -> bool {
            self.kv.can_fit_tokens(slot, total_tokens)
        }
        fn reset_slot(&mut self, slot: usize) -> Result<(), EngineError> {
            self.kv.reset_slot(slot);
            Ok(())
        }
        fn prefill_chunk_slot(
            &mut self,
            slot: usize,
            chunk: &[i32],
            pos_start: usize,
            _: bool,
            _: bool,
        ) -> Result<(i32, Option<Vec<f32>>), EngineError> {
            self.prefill_chunks += 1;
            self.kv.ensure_tokens(slot, pos_start + chunk.len())?;
            Ok((chunk.last().copied().unwrap_or(0) + 1, None))
        }
        fn decode_batch_topk64(
            &mut self,
            slots: &[usize],
            tokens: &[i32],
            positions: &[usize],
            out_vals: &mut [f32],
            out_ids: &mut [i32],
        ) -> Result<(), EngineError> {
            self.batch_sizes.push(slots.len());
            for i in 0..slots.len() {
                self.kv.ensure_tokens(slots[i], positions[i] + 1)?;
                out_vals[i * LM_VERIFY_TOPK] = 1.0;
                out_ids[i * LM_VERIFY_TOPK] = tokens[i] + 1;
            }
            Ok(())
        }
    }

    fn make_pending(
        prompt: Vec<i32>,
        max_tokens: usize,
        cancel: CancellationToken,
    ) -> (
        PendingRequest<()>,
        mpsc::Receiver<TokenBatch>,
        oneshot::Receiver<Result<GenMetrics, InferenceError>>,
    ) {
        let (tx, rx) = mpsc::channel(16);
        let (reply_tx, reply_rx) = oneshot::channel();
        let req = GenerateRequest {
            prompt_ids: prompt,
            cache_plan: PromptCachePlan::default(),
            max_tokens,
            eos_id: -1,
            sampling: SamplingParams::greedy(),
            multimodal_inputs: Vec::new(),
        };
        (
            PendingRequest {
                req,
                tx,
                cancel,
                reply: reply_tx,
                guard: (),
            },
            rx,
            reply_rx,
        )
    }

    #[test]
    fn slot_pool_interleaves_chunked_prefill_batches_decode_and_reclaims_cancelled() {
        let mut target = MockBatchedTarget::new(6, 3, 2);
        let mut pool = SlotPool::new(2).with_prefill_chunk_m(2);
        let mut pending = VecDeque::new();
        let mut vvals = [0.0f32; MAX_VERIFY_M * LM_VERIFY_TOPK];
        let mut vids = [0i32; MAX_VERIFY_M * LM_VERIFY_TOPK];

        let (p0, _rx0, mut r0) = make_pending(vec![10, 11, 12, 13], 3, CancellationToken::new());
        let (p1, _rx1, mut r1) = make_pending(vec![100, 101], 3, CancellationToken::new());
        pending.push_back(p0);
        pending.push_back(p1);

        pool.admit_from_pending(&mut target, 256, &mut pending);
        assert_eq!(pool.active_count(), 2);

        // Step 1: slot 0 prefills chunk 1 (tokens 0..2), no decode slots yet.
        pool.step_once(&mut target, 256, &mut vvals, &mut vids);
        assert_eq!(target.prefill_chunks, 1);
        assert_eq!(target.batch_sizes, [] as [usize; 0]);

        // Step 2: slot 0 finishes prefill (tokens 2..4 -> emits 14) and decodes 15.
        pool.step_once(&mut target, 256, &mut vvals, &mut vids);
        assert_eq!(target.prefill_chunks, 2);
        assert_eq!(target.batch_sizes, vec![1]);

        // Step 3: slot 1 finishes prefill (emits 102) and BOTH slots decode together (B = 2)!
        pool.step_once(&mut target, 256, &mut vvals, &mut vids);
        assert_eq!(target.prefill_chunks, 3);
        assert_eq!(target.batch_sizes, vec![1, 2]);
        let m0 = r0.try_recv().unwrap().unwrap();
        assert_eq!(m0.generated, vec![14, 15, 16]);
        assert_eq!(pool.active_count(), 1);

        // Step 4: slot 1 completes its final token and releases its KV pages.
        pool.step_once(&mut target, 256, &mut vvals, &mut vids);
        let m1 = r1.try_recv().unwrap().unwrap();
        assert_eq!(m1.generated, vec![102, 103, 104]);
        assert_eq!(pool.active_count(), 0);
        assert_eq!(target.kv.free_pages(), 6);

        // Mid-stream cancellation immediately reaps slot and reclaims KV pages.
        let cancel = CancellationToken::new();
        let (p2, _rx2, mut r2) = make_pending(vec![50, 51], 5, cancel.clone());
        pending.push_back(p2);
        pool.admit_from_pending(&mut target, 256, &mut pending);
        pool.step_once(&mut target, 256, &mut vvals, &mut vids);
        assert_eq!(pool.active_count(), 1);
        assert_eq!(target.kv.free_pages(), 5);

        cancel.cancel();
        assert_eq!(pool.reap_cancelled(&mut target), 1);
        assert_eq!(pool.active_count(), 0);
        assert_eq!(target.kv.free_pages(), 6);
        let m2 = r2.try_recv().unwrap().unwrap();
        assert!(m2.cancelled);
    }

    #[test]
    fn slot_pool_adopts_spec_continuation_into_batched_decode() {
        let mut target = MockBatchedTarget::new(6, 3, 2);
        let mut pool = SlotPool::new(2);
        let mut pending = VecDeque::new();
        let mut vvals = [0.0f32; MAX_VERIFY_M * LM_VERIFY_TOPK];
        let mut vids = [0i32; MAX_VERIFY_M * LM_VERIFY_TOPK];

        let (p0, _rx0, mut r0) = make_pending(vec![1, 2], 4, CancellationToken::new());
        let (p1, _rx1, mut r1) = make_pending(vec![20, 21], 2, CancellationToken::new());
        target.kv.ensure_tokens(0, 4).unwrap();
        pool.adopt_spec_continuation(
            0,
            p0,
            4,
            SpecContinuation {
                cur_tok: 4,
                cur_pos: 4,
                generated: vec![3, 4],
                recent: Vec::new(),
                t_dec: Instant::now(),
                stats: SpeculativeStats {
                    verify_rounds: 1,
                    total_emitted: 2,
                    ..Default::default()
                },
                cache_tier: 0,
                cached_tokens: 0,
                prefix_restore_ms: 0.0,
                prefill_ms: 1.0,
            },
        );
        pending.push_back(p1);
        pool.admit_from_pending(&mut target, 256, &mut pending);
        assert_eq!(pool.active_count(), 2);

        // Slot 1 prefills (emits 22), then BOTH slots decode in one B=2 step (5 and 23).
        pool.step_once(&mut target, 256, &mut vvals, &mut vids);
        assert_eq!(target.batch_sizes, vec![2]);
        let m1 = r1.try_recv().unwrap().unwrap();
        assert_eq!(m1.generated, vec![22, 23]);

        // Slot 0 finishes its final token (6).
        pool.step_once(&mut target, 256, &mut vvals, &mut vids);
        let m0 = r0.try_recv().unwrap().unwrap();
        assert_eq!(m0.generated, vec![3, 4, 5, 6]);
        assert_eq!(target.kv.free_pages(), 6);
    }
}
