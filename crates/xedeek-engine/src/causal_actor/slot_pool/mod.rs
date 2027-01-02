//! Unified iteration-level token-budget continuous-batching scheduler (`SlotPool` + [`StepBatch`])
//! shared by `ManagedCausalEngine` and offline deterministic simulation tests.
//!
//! Unifies chunked prefill (`k <= idle_prefill_chunk`, e.g. `512` when idle / `256` mixed),
//! standard autoregressive decode (`k = 1`), and per-slot speculative verification (`k = 1 + K`)
//! into a single [`StepBatch`] scheduled under a strict [`TokenBudget`], natively supporting
//! concurrent `B > 1` multi-slot coexistence with per-slot [`DraftPolicy`] / [`SlotDrafter`]
//! handles.

mod decode;
mod slot;
#[cfg(test)]
pub(crate) mod test_support;
#[cfg(test)]
mod tests;
mod types;

use std::collections::VecDeque;

use xedeek_runtime::api::{GenMetrics, MultimodalEmbedding, MultimodalSpanKey};

use crate::causal_target::MAX_VERIFY_M;

use decode::DecodeScratch;
use slot::ActiveSlot;
pub use types::{
    finish_pending, BatchSlotBackend, DecodeBatchItem, DraftPolicy, DraftProposal, PendingRequest,
    PromptLookupSlotDrafter, SlotDrafter, StepBatch, StepItem, StepItemKind, TokenBudget,
    CB_PREFILL_CHUNK_M,
};

/// Fixed-capacity unified token-budget continuous-batching scheduler (`0..max_slots`, `<= 8`)
/// supporting concurrent chunked prefill, batched `k = 1` decode, and per-slot `k = 1 + K`
/// speculative verification.
pub struct SlotPool<G> {
    slots: Vec<Option<ActiveSlot<G>>>,
    budget: TokenBudget,
    scratch: DecodeScratch,
}

impl<G> SlotPool<G> {
    /// Creates an empty [`SlotPool`] supporting up to `max_slots` concurrent active sequences.
    #[must_use]
    pub fn new(max_slots: usize) -> Self {
        let cap = max_slots.clamp(1, MAX_VERIFY_M);
        Self {
            slots: (0..cap).map(|_| None).collect(),
            budget: TokenBudget::for_slots(cap),
            scratch: DecodeScratch::new(),
        }
    }

    /// Configures the chunk size used when no slots are actively decoding (`decoding_slots == 0`).
    #[must_use]
    pub fn with_idle_prefill_chunk_m(mut self, chunk_m: usize) -> Self {
        let c = chunk_m.max(1);
        self.budget.idle_prefill_chunk = c;
        self.budget.max_step_tokens = self
            .budget
            .max_step_tokens
            .max(c + self.slots.len() * MAX_VERIFY_M);
        self
    }

    /// Overrides the interleaved prefill chunk size used when decode/spec slots are active.
    #[must_use]
    pub fn with_prefill_chunk_m(mut self, chunk_m: usize) -> Self {
        let c = chunk_m.max(1);
        self.budget.mixed_prefill_chunk = c;
        self.budget.idle_prefill_chunk = self.budget.idle_prefill_chunk.min(c);
        self
    }

    /// Configures an explicit hard ceiling on total tokens scheduled in a single [`StepBatch`].
    #[must_use]
    pub fn with_token_budget(mut self, max_step_tokens: usize) -> Self {
        let cap = max_step_tokens.max(1);
        self.budget.max_step_tokens = cap;
        self.budget.idle_prefill_chunk = self.budget.idle_prefill_chunk.min(cap);
        self.budget.mixed_prefill_chunk = self.budget.mixed_prefill_chunk.min(cap);
        self
    }

    /// Active [`TokenBudget`] configuration.
    #[must_use]
    pub const fn token_budget(&self) -> TokenBudget {
        self.budget
    }

    /// Maximum concurrent slot capacity.
    #[must_use]
    pub fn max_slots(&self) -> usize {
        self.slots.len()
    }

    /// Number of currently occupied slots.
    #[must_use]
    pub fn active_count(&self) -> usize {
        self.slots.iter().filter(|s| s.is_some()).count()
    }

    /// Returns `true` when `slot_id` is currently occupied by an active request.
    #[must_use]
    pub fn is_slot_active(&self, slot_id: usize) -> bool {
        self.slots.get(slot_id).is_some_and(Option::is_some)
    }

    /// Returns the active [`DraftPolicy`] attached to `slot_id` (`DraftPolicy::None` if idle).
    #[must_use]
    pub fn slot_draft_policy(&self, slot_id: usize) -> DraftPolicy {
        self.slots
            .get(slot_id)
            .and_then(Option::as_ref)
            .map_or(DraftPolicy::None, ActiveSlot::draft_policy)
    }

    /// Lowest-indexed free slot ID, if any.
    #[must_use]
    pub fn first_free_slot(&self) -> Option<usize> {
        self.slots.iter().position(Option::is_none)
    }

    /// Immediately reaps any active slot whose client disconnected or cancelled, reclaiming its KV pages.
    pub fn reap_cancelled(&mut self, backend: &mut impl BatchSlotBackend) -> usize {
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
    pub fn cancel_all(&mut self, backend: &mut impl BatchSlotBackend) {
        for slot_opt in &mut self.slots {
            if let Some(slot) = slot_opt.take() {
                slot.finish(backend, true);
            }
        }
    }

    /// Admits queued requests into free slots whenever both a slot and sufficient shared KV pages exist.
    pub fn admit_from_pending(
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
            let mut spans: Vec<MultimodalSpanKey> = front
                .req
                .multimodal_inputs
                .iter()
                .map(MultimodalEmbedding::span_key)
                .collect();
            spans.sort_by_key(|s| s.token_offset);
            if front.requires_exclusive_slot()
                || (self.active_count() == 0
                    && backend.prefers_exclusive_single_request(&front.req, pending.len()))
                || !backend.can_fit_request_slot(slot_id, &front.req.prompt_ids, &spans)
            {
                break;
            }
            let item = pending.pop_front().expect("front exists");
            let allow_l1 = self.active_count() == 0 && slot_id == 0 && pending.is_empty();
            slot::admit_one_slot(&mut self.slots, backend, slot_id, item, max_gen, allow_l1);
        }
    }

    /// Executes one unified token-budget scheduling iteration:
    /// reap cancelled -> chunked prefill (within remaining token budget) -> concurrent per-slot
    /// speculative verification (`k = 1 + K`) and batched standard decode (`k = 1`).
    pub fn step_once(&mut self, backend: &mut impl BatchSlotBackend) -> StepBatch {
        self.reap_cancelled(backend);
        if self.active_count() > 1 {
            backend.invalidate_l1();
        }
        let mut batch = StepBatch {
            items: Vec::with_capacity(self.slots.len()),
            total_tokens: 0,
            token_budget: self.budget.max_step_tokens,
        };
        slot::step_one_prefill_chunk(&mut self.slots, self.budget, backend, &mut batch);
        self.reap_cancelled(backend);
        self.scratch
            .step_decode_and_spec(&mut self.slots, backend, &mut batch);
        debug_assert!(batch.total_tokens <= batch.token_budget);
        batch
    }
}
