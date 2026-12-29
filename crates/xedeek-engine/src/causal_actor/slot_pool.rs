//! Unified iteration-level token-budget continuous-batching scheduler (`SlotPool` + [`StepBatch`])
//! shared by `ManagedCausalEngine` and offline deterministic simulation tests.
//!
//! Unifies chunked prefill (`k <= idle_prefill_chunk`, e.g. `512` when idle / `256` mixed),
//! standard autoregressive decode (`k = 1`), and per-slot speculative verification (`k = 1 + K`)
//! into a single [`StepBatch`] scheduled under a strict [`TokenBudget`], natively supporting
//! concurrent `B > 1` multi-slot coexistence with per-slot [`DraftPolicy`] / [`SlotDrafter`]
//! handles.

use std::collections::VecDeque;
use std::time::Instant;

use tokio::sync::{mpsc, oneshot};
use tokio_util::sync::CancellationToken;
use xedeek_runtime::api::{
    GenMetrics, GenerateRequest, InferenceError, MultimodalEmbedding, MultimodalSpanKey,
    PromptCachePlan, TokenBatch,
};
use xedeek_runtime::sampler::{DraftDist, TokenSampler};

use crate::causal_target::{
    fill_custom_spec, requires_full_logits, send_stream_event, CustomSpecOutput, PrefixRestore,
    SpeculativeStats, MAX_VERIFY_M,
};
use crate::lm_head::LM_VERIFY_TOPK;
use crate::multimodal::required_cached_prefix_len;
use crate::policy::PromptLookupIndex;
use crate::EngineError;

/// Default continuous-batching prefill chunk size (re-exported from `causal_target`).
pub use crate::causal_target::CB_PREFILL_CHUNK_M;
/// Per-slot speculative drafting policy (re-exported from `state`).
pub use crate::state::DraftPolicy;

/// Unified per-step token budget governing chunked prefill, decode (`k = 1`), and
/// speculative verification (`k = 1 + K`) inside a single [`StepBatch`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TokenBudget {
    /// Hard upper bound on total tokens scheduled across all slots in a single step.
    pub max_step_tokens: usize,
    /// Maximum prompt prefill chunk tokens when decoding/verifying slots are also active.
    pub mixed_prefill_chunk: usize,
    /// Maximum prompt prefill chunk tokens when no slots are actively decoding.
    pub idle_prefill_chunk: usize,
}

impl TokenBudget {
    /// Default token budget sizing for up to `max_slots` concurrent slots.
    #[must_use]
    pub const fn for_slots(max_slots: usize) -> Self {
        let cap = if max_slots == 0 {
            1
        } else if max_slots > MAX_VERIFY_M {
            MAX_VERIFY_M
        } else {
            max_slots
        };
        Self {
            max_step_tokens: CB_PREFILL_CHUNK_M + cap * MAX_VERIFY_M,
            mixed_prefill_chunk: CB_PREFILL_CHUNK_M,
            idle_prefill_chunk: CB_PREFILL_CHUNK_M,
        }
    }
}

/// Work kind scheduled for one active slot inside a unified [`StepBatch`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StepItemKind {
    /// Prompt prefill chunk (`len` tokens starting at `pos_start`).
    Prefill {
        /// Starting logical token offset inside the prompt.
        pos_start: usize,
        /// Number of prompt tokens processed in this chunk.
        len: usize,
        /// `true` when this chunk completes the prompt and emits the first generated token.
        is_last: bool,
        /// `true` when this chunk aligns with a mid-prefill prefix cache checkpoint.
        hit_checkpoint: bool,
    },
    /// Standard single-token autoregressive decode (`k = 1`).
    Decode {
        /// Input token ID fed at `pos`.
        tok_id: i32,
        /// Logical token position.
        pos: usize,
    },
    /// Speculative verification burst (`k = 1 + draft_k` tokens: `[anchor, d_1, ..., d_K]`).
    SpecVerify {
        /// Logical token position of the anchor token `tokens[0]`.
        pos_start: usize,
        /// Anchor token followed by `K >= 1` candidate draft tokens (`len == 1 + K`).
        tokens: Vec<i32>,
        /// `true` when the candidate burst came from zero-VRAM prompt-lookup drafting.
        used_lookup: bool,
    },
}

/// One slot's scheduled work item inside a unified [`StepBatch`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StepItem {
    /// Active slot index (`0..max_slots`).
    pub slot_id: usize,
    /// Work kind executed for `slot_id` in this step.
    pub kind: StepItemKind,
}

impl StepItem {
    /// Number of target forward tokens consumed by this item.
    #[must_use]
    pub fn token_count(&self) -> usize {
        match &self.kind {
            StepItemKind::Prefill { len, .. } => *len,
            StepItemKind::Decode { .. } => 1,
            StepItemKind::SpecVerify { tokens, .. } => tokens.len(),
        }
    }
}

/// Unified iteration-level token-budget batch combining prefill chunks, standard decode (`k = 1`),
/// and speculative verification (`k = 1 + K`) across `B >= 1` concurrent slots.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct StepBatch {
    /// Scheduled work items executed during this iteration.
    pub items: Vec<StepItem>,
    /// Sum of [`StepItem::token_count`] across [`Self::items`] (`<= token_budget`).
    pub total_tokens: usize,
    /// Active token budget ceiling enforced for this iteration.
    pub token_budget: usize,
}

impl StepBatch {
    /// Total prompt prefill tokens scheduled in this batch.
    #[must_use]
    pub fn prefill_tokens(&self) -> usize {
        self.items
            .iter()
            .filter_map(|it| match it.kind {
                StepItemKind::Prefill { len, .. } => Some(len),
                _ => None,
            })
            .sum()
    }

    /// Total standard `k = 1` decode tokens scheduled in this batch.
    #[must_use]
    pub fn decode_tokens(&self) -> usize {
        self.items
            .iter()
            .filter(|it| matches!(it.kind, StepItemKind::Decode { .. }))
            .count()
    }

    /// Total speculative verification tokens (`1 + K` per spec slot) scheduled in this batch.
    #[must_use]
    pub fn spec_verify_tokens(&self) -> usize {
        self.items
            .iter()
            .filter_map(|it| match &it.kind {
                StepItemKind::SpecVerify { tokens, .. } => Some(tokens.len()),
                _ => None,
            })
            .sum()
    }

    /// Number of slots executing [`StepItemKind::SpecVerify`] in this batch.
    #[must_use]
    pub fn spec_verify_slots(&self) -> usize {
        self.items
            .iter()
            .filter(|it| matches!(it.kind, StepItemKind::SpecVerify { .. }))
            .count()
    }
}

/// One active slot's input for a batched `M = B` standard decode step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecodeBatchItem {
    /// Active slot index (`0..max_slots`).
    pub slot_id: usize,
    /// Input token ID fed at `pos`.
    pub tok_id: i32,
    /// Logical token position.
    pub pos: usize,
}

/// Candidate speculative burst proposed for a single slot (`tokens[0] == cur_tok`,
/// `tokens[1..] == draft_tokens`, `len == 1 + K` with `1 <= K < MAX_VERIFY_M`).
#[derive(Debug, Clone)]
pub struct DraftProposal {
    /// Anchor token followed by `K` candidate draft tokens.
    pub tokens: Vec<i32>,
    /// Optional per-draft-token distributions for lossless stochastic verification.
    pub draft_dists: Vec<DraftDist>,
    /// `true` when produced by zero-VRAM prompt-lookup n-gram matching.
    pub used_lookup: bool,
}

/// Optional per-slot speculative drafter handle attached to an active slot in [`SlotPool`].
pub trait SlotDrafter: Send {
    /// Returns this drafter's active [`DraftPolicy`].
    fn policy(&self) -> DraftPolicy;

    /// Observes committed tokens (restored prefix, prefilled prompt chunk, or emitted decode tokens).
    fn observe_committed(&mut self, _tokens: &[i32]) {}

    /// Proposes up to `max_draft_k` candidate tokens following `(cur_tok, pos)`.
    /// Returning `Ok(None)` falls back cleanly to standard `k = 1` decode for this step.
    fn propose(
        &mut self,
        slot_id: usize,
        cur_tok: i32,
        pos: usize,
        max_draft_k: usize,
        recent: &[i32],
        sampler: Option<&mut TokenSampler>,
    ) -> Result<Option<DraftProposal>, EngineError>;

    /// Notifies the drafter of verification outcome (`proposed_k`, `accepted`, `emitted_tokens`).
    fn on_verify_result(&mut self, _proposed_k: usize, _accepted: usize, _emitted_tokens: &[i32]) {}
}

/// Zero-VRAM per-slot prompt-lookup n-gram drafter backed by [`PromptLookupIndex`].
pub struct PromptLookupSlotDrafter {
    max_draft_k: usize,
    min_match_k: usize,
    index: PromptLookupIndex,
}

impl PromptLookupSlotDrafter {
    /// Creates a per-slot prompt-lookup drafter proposing up to `max_draft_k` (`1..=7`) tokens.
    #[must_use]
    pub fn new(max_draft_k: usize) -> Self {
        Self {
            max_draft_k: max_draft_k.clamp(1, MAX_VERIFY_M - 1),
            min_match_k: 1,
            index: PromptLookupIndex::new(),
        }
    }
}

impl SlotDrafter for PromptLookupSlotDrafter {
    fn policy(&self) -> DraftPolicy {
        DraftPolicy::PromptLookup {
            max_draft_k: self.max_draft_k,
        }
    }

    fn observe_committed(&mut self, tokens: &[i32]) {
        for &tok in tokens {
            self.index.push(tok);
        }
    }

    fn propose(
        &mut self,
        _slot_id: usize,
        cur_tok: i32,
        _pos: usize,
        max_draft_k: usize,
        _recent: &[i32],
        sampler: Option<&mut TokenSampler>,
    ) -> Result<Option<DraftProposal>, EngineError> {
        let cap = self.max_draft_k.min(max_draft_k).min(MAX_VERIFY_M - 1);
        if cap == 0 {
            return Ok(None);
        }
        let mut draft = [0i32; MAX_VERIFY_M - 1];
        let k = self.index.match_draft(cap, cap, &mut draft[..cap]);
        if k < self.min_match_k {
            return Ok(None);
        }
        let mut tokens = Vec::with_capacity(1 + k);
        tokens.push(cur_tok);
        tokens.extend_from_slice(&draft[..k]);
        let draft_dists = if sampler.is_some() {
            draft[..k]
                .iter()
                .copied()
                .map(DraftDist::point_mass)
                .collect()
        } else {
            Vec::new()
        };
        Ok(Some(DraftProposal {
            tokens,
            draft_dists,
            used_lookup: true,
        }))
    }
}

/// Queued generation request waiting for admission into [`SlotPool`].
pub struct PendingRequest<G> {
    /// Generation parameters, prompt token IDs, and cache plan.
    pub req: GenerateRequest,
    /// Bounded stream channel for emitting generated token batches.
    pub tx: mpsc::Sender<TokenBatch>,
    /// Cancellation token for client disconnect or stream backpressure.
    pub cancel: CancellationToken,
    /// Oneshot reply delivering final [`GenMetrics`] or an [`InferenceError`].
    pub reply: oneshot::Sender<Result<GenMetrics, InferenceError>>,
    /// RAII in-flight guard released strictly before sending `reply`.
    pub guard: G,
}

impl<G> PendingRequest<G> {
    /// Returns `true` when full-vocabulary logits are required (logprobs or structured grammar).
    #[must_use]
    pub fn requires_exclusive_slot(&self) -> bool {
        requires_full_logits(&self.req.sampling)
    }
}

/// Drops `guard` strictly before sending `res` so post-`generate` `enter_idle` never sees a stale count.
pub fn finish_pending<G>(item: PendingRequest<G>, res: Result<GenMetrics, InferenceError>) {
    let PendingRequest { reply, guard, .. } = item;
    drop(guard);
    let _ = reply.send(res);
}

/// Hardware-independent unified scheduler backend seam implemented by `EngineState`,
/// deterministic simulation harnesses, and unit-test doubles.
pub trait BatchSlotBackend {
    /// Maximum context length in tokens supported per slot.
    fn max_ctx(&self) -> usize;
    /// Maximum prompt tokens processed in a single prefill chunk.
    fn max_prefill_chunk_m(&self) -> usize {
        usize::MAX
    }
    /// Returns `true` when the scheduler should align chunks to mid-prefill cache checkpoints.
    fn save_mid_prefill_checkpoints(&self) -> bool {
        false
    }
    /// Returns `true` when an idle single-request queue should execute through an exclusive
    /// external whole-request speculative path instead of admitting into the pool.
    fn prefers_exclusive_single_request(&self, _req: &GenerateRequest, _queue_len: usize) -> bool {
        false
    }
    /// Returns `true` when `slot` can fit `total_tokens` in the shared KV page pool.
    fn can_fit_slot(&self, slot: usize, total_tokens: usize) -> bool;
    /// Resets per-slot KV, recurrent, multimodal, and drafter state and reclaims its pages.
    fn reset_slot(&mut self, slot: usize) -> Result<(), EngineError>;
    /// Optionally attaches a per-slot speculative [`SlotDrafter`] handle upon admission.
    fn attach_slot_drafter(
        &mut self,
        _slot: usize,
        _req: &GenerateRequest,
    ) -> Option<Box<dyn SlotDrafter>> {
        None
    }
    /// Attempts to restore a cached prompt prefix into `slot`.
    fn try_restore_prefix_slot(
        &mut self,
        slot: usize,
        prompt_ids: &[i32],
        multimodal_spans: &[MultimodalSpanKey],
        need_logits: bool,
        allow_l1: bool,
    ) -> Result<PrefixRestore, EngineError>;
    /// Attaches per-slot multimodal embeddings (empty clears state).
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
    /// Persists a prefix checkpoint for `slot`.
    fn save_prefix_checkpoint_slot(
        &mut self,
        slot: usize,
        prompt_ids: &[i32],
        multimodal_spans: &[MultimodalSpanKey],
        next_tok: Option<i32>,
        cache_plan: &PromptCachePlan,
    ) -> Result<(), EngineError>;
    /// Prefills `toks` into `slot` starting at `pos_start`.
    fn prefill_chunk_slot(
        &mut self,
        slot: usize,
        toks: &[i32],
        pos_start: usize,
        compute_logits: bool,
        want_logits: bool,
    ) -> Result<(i32, Option<Vec<f32>>), EngineError>;
    /// Runs batched `M = inputs.len()` standard `k = 1` decode across active decoding slots.
    fn decode_batch_slots(
        &mut self,
        inputs: &[DecodeBatchItem],
        out_topk_vals: &mut [f32],
        out_topk_ids: &mut [i32],
    ) -> Result<(), EngineError>;
    /// Optional single-slot greedy decode fast path.
    fn decode_single_slot_greedy(&mut self, inp: DecodeBatchItem) -> Result<i32, EngineError> {
        let mut vals = [0.0f32; LM_VERIFY_TOPK];
        let mut ids = [0i32; LM_VERIFY_TOPK];
        self.decode_batch_slots(&[inp], &mut vals, &mut ids)?;
        Ok(ids[0])
    }
    /// Verifies `tokens` (`len == 1 + K`, `1 <= K < MAX_VERIFY_M`) for `slot` starting at
    /// `pos_start`, writing Top-64 logits/IDs per row into `out_topk_vals` / `out_topk_ids`.
    fn verify_slot_spec(
        &mut self,
        _slot: usize,
        _tokens: &[i32],
        _pos_start: usize,
        _greedy: bool,
        _out_topk_vals: &mut [f32],
        _out_topk_ids: &mut [i32],
    ) -> Result<(), EngineError> {
        Err(EngineError::Runtime(
            "verify_slot_spec not supported by this backend".into(),
        ))
    }
    /// Commits `emitted_tokens` starting at `pos_before` on `slot` and rolls back any
    /// speculative KV/recurrent state written for rejected tokens beyond `pos_before + emitted.len()`.
    fn commit_slot_spec(
        &mut self,
        _slot: usize,
        _pos_before: usize,
        _emitted_tokens: &[i32],
        _proposed_k: usize,
        _used_lookup: bool,
    ) -> Result<(), EngineError> {
        Ok(())
    }
    /// Records completed prompt tokens into recent-prompt LCP tracking.
    fn record_recent_prompt(
        &mut self,
        _prompt_ids: &[i32],
        _multimodal_spans: &[MultimodalSpanKey],
    ) {
    }
    /// Invalidates L1 prefix residency tracking when multiple slots coexist.
    fn invalidate_l1(&mut self) {}
    /// Allocates per-slot telemetry tracker.
    fn begin_slot_metrics(&mut self, _slot: usize) {}
    /// Marks first token emitted on `slot`.
    fn mark_slot_first_token(&mut self, _slot: usize, _cached_tokens: usize, _new_tokens: usize) {}
    /// Marks decode or verify step emitted on `slot`.
    fn mark_slot_step_emitted(&mut self, _slot: usize) {}
    /// Flushes `slot` telemetry into `metrics`.
    fn finish_slot_metrics(
        &mut self,
        _slot: usize,
        _metrics: &mut GenMetrics,
        _prompt_new_tokens: usize,
    ) {
    }
    /// Discards `slot` telemetry on error.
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
    drafter: Option<Box<dyn SlotDrafter>>,
    multimodal_spans: Vec<MultimodalSpanKey>,
}

impl<G> ActiveSlot<G> {
    fn is_cancelled_or_closed(&self) -> bool {
        self.cancel.is_cancelled() || self.tx.is_closed()
    }

    fn draft_policy(&self) -> DraftPolicy {
        self.drafter
            .as_deref()
            .map_or(DraftPolicy::None, SlotDrafter::policy)
    }

    fn observe_committed(&mut self, tokens: &[i32]) {
        if let Some(d) = self.drafter.as_deref_mut() {
            d.observe_committed(tokens);
        }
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

    fn fail(self, backend: &mut impl BatchSlotBackend, err: EngineError) {
        backend.discard_slot_metrics(self.slot_id);
        let _ = backend.reset_slot(self.slot_id);
        drop(self.guard);
        let _ = self.reply.send(Err(err.into_server_error()));
    }
}

struct PlannedSpecVerify {
    slot_id: usize,
    pos_start: usize,
    tokens: Vec<i32>,
    draft_dists: Vec<DraftDist>,
    used_lookup: bool,
}

/// Fixed-capacity unified token-budget continuous-batching scheduler (`0..max_slots`, `<= 8`)
/// supporting concurrent chunked prefill, batched `k = 1` decode, and per-slot `k = 1 + K`
/// speculative verification.
pub struct SlotPool<G> {
    slots: Vec<Option<ActiveSlot<G>>>,
    budget: TokenBudget,
    topk_vals: [f32; MAX_VERIFY_M * LM_VERIFY_TOPK],
    topk_ids: [i32; MAX_VERIFY_M * LM_VERIFY_TOPK],
}

impl<G> SlotPool<G> {
    /// Creates an empty [`SlotPool`] supporting up to `max_slots` concurrent active sequences.
    #[must_use]
    pub fn new(max_slots: usize) -> Self {
        let cap = max_slots.clamp(1, MAX_VERIFY_M);
        Self {
            slots: (0..cap).map(|_| None).collect(),
            budget: TokenBudget::for_slots(cap),
            topk_vals: [0.0f32; MAX_VERIFY_M * LM_VERIFY_TOPK],
            topk_ids: [0i32; MAX_VERIFY_M * LM_VERIFY_TOPK],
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
            if front.requires_exclusive_slot()
                || (self.active_count() == 0
                    && backend.prefers_exclusive_single_request(&front.req, pending.len()))
                || !backend.can_fit_slot(slot_id, prompt_len)
            {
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
            drafter,
            multimodal_spans,
        });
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
        self.step_one_prefill_chunk(backend, &mut batch);
        self.reap_cancelled(backend);
        self.step_decode_and_spec(backend, &mut batch);
        debug_assert!(batch.total_tokens <= batch.token_budget);
        batch
    }

    fn step_one_prefill_chunk(
        &mut self,
        backend: &mut impl BatchSlotBackend,
        batch: &mut StepBatch,
    ) {
        let decoding_count = self
            .slots
            .iter()
            .flatten()
            .filter(|s| matches!(s.phase, SlotPhase::Decoding { .. }))
            .count();
        let Some(slot_id) = self.slots.iter().position(|s| {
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
        let Some(slot) = self.slots[slot_id].as_mut() else {
            return;
        };
        let SlotPhase::Prefilling { cursor, t_pre } = slot.phase else {
            return;
        };
        let prompt_len = slot.req.prompt_ids.len();
        let chunk_limit = if decoding_count > 0 {
            self.budget.mixed_prefill_chunk
        } else {
            self.budget.idle_prefill_chunk
        }
        .min(backend.max_prefill_chunk_m().max(1))
        .min(prefill_budget);
        if chunk_limit == 0 {
            return;
        }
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

        if let Some(slot) = self.slots[slot_id].as_mut() {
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
            }
            if !is_last {
                slot.phase = SlotPhase::Prefilling {
                    cursor: chunk_end,
                    t_pre,
                };
                return;
            }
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
        slot.observe_committed(&[first_tok]);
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

    fn collect_decoding_slots(&self, out: &mut [usize; MAX_VERIFY_M]) -> usize {
        let mut n = 0usize;
        for slot in self.slots.iter().flatten() {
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

    fn try_propose_slot_spec(
        &mut self,
        backend: &mut impl BatchSlotBackend,
        slot_id: usize,
        slot_budget: usize,
        max_ctx: usize,
    ) -> Option<Result<DraftProposal, (i32, usize)>> {
        let slot = self.slots[slot_id].as_mut()?;
        let SlotPhase::Decoding { cur_tok, pos, .. } = slot.phase else {
            return None;
        };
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
                        if let Some(failed) = self.slots[slot_id].take() {
                            failed.fail(backend, err);
                        }
                        return None;
                    }
                }
            }
        }
        Some(Err((cur_tok, pos)))
    }

    fn step_decode_and_spec(&mut self, backend: &mut impl BatchSlotBackend, batch: &mut StepBatch) {
        let max_ctx = backend.max_ctx();
        let mut decoding_ids = [0usize; MAX_VERIFY_M];
        let n_dec = self.collect_decoding_slots(&mut decoding_ids);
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
            let slot_budget = remaining_budget.saturating_sub(n_dec - idx - 1).max(1);
            match self.try_propose_slot_spec(backend, slot_id, slot_budget, max_ctx) {
                Some(Ok(prop)) => {
                    let pos = match self.slots[slot_id].as_ref().map(|s| &s.phase) {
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
            self.execute_spec_verify(backend, plan);
        }
        if decode_count > 0 {
            self.execute_decode_batch(backend, &decode_inputs[..decode_count]);
        }
    }

    fn verify_draft_tokens(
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

    fn record_spec_verify_stats(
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

    fn execute_spec_verify(
        &mut self,
        backend: &mut impl BatchSlotBackend,
        plan: &PlannedSpecVerify,
    ) {
        let max_ctx = backend.max_ctx();
        let m = plan.tokens.len();
        let k = m - 1;
        let Some(greedy) = self.slots[plan.slot_id]
            .as_ref()
            .map(|s| s.sampler.is_none())
        else {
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
            if let Some(failed) = self.slots[plan.slot_id].take() {
                failed.fail(backend, err);
            }
            return;
        }
        let Some(slot) = self.slots[plan.slot_id].as_mut() else {
            return;
        };
        let (emitted, accepted, hit_eos) =
            Self::verify_draft_tokens(slot, plan, &self.topk_vals, &self.topk_ids, max_ctx);
        if let Err(err) =
            backend.commit_slot_spec(plan.slot_id, plan.pos_start, &emitted, k, plan.used_lookup)
        {
            if let Some(failed) = self.slots[plan.slot_id].take() {
                failed.fail(backend, err);
            }
            return;
        }
        let Some(slot) = self.slots[plan.slot_id].as_mut() else {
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
        Self::record_spec_verify_stats(slot, k, accepted, emitted.len(), plan.used_lookup);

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
            if let Some(done) = self.slots[plan.slot_id].take() {
                done.finish(backend, cancelled);
            }
        }
    }

    fn execute_decode_batch(
        &mut self,
        backend: &mut impl BatchSlotBackend,
        batch: &[DecodeBatchItem],
    ) {
        let b = batch.len();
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
        pub(crate) verify_calls: Vec<(usize, usize, Vec<i32>)>,
        pub(crate) active_multimodal: Vec<Option<usize>>,
        pub(crate) slot_policies: Vec<DraftPolicy>,
        pub(crate) drafter_wrong_after: Option<usize>,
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
                verify_calls: Vec::new(),
                active_multimodal: vec![None; max_slots],
                slot_policies: vec![DraftPolicy::None; max_slots],
                drafter_wrong_after: None,
            }
        }
    }

    struct FixedOffsetDrafter {
        max_draft_k: usize,
        wrong_after: Option<usize>,
    }

    impl SlotDrafter for FixedOffsetDrafter {
        fn policy(&self) -> DraftPolicy {
            DraftPolicy::Neural {
                max_draft_k: self.max_draft_k,
            }
        }

        fn propose(
            &mut self,
            _slot_id: usize,
            cur_tok: i32,
            _pos: usize,
            max_draft_k: usize,
            _recent: &[i32],
            _sampler: Option<&mut TokenSampler>,
        ) -> Result<Option<DraftProposal>, EngineError> {
            let k = self.max_draft_k.min(max_draft_k);
            if k == 0 {
                return Ok(None);
            }
            let mut tokens = Vec::with_capacity(1 + k);
            tokens.push(cur_tok);
            for i in 1..=k {
                let wrong = self.wrong_after.is_some_and(|w| i > w);
                tokens.push(if wrong { 9999 } else { cur_tok + i as i32 });
            }
            Ok(Some(DraftProposal {
                tokens,
                draft_dists: Vec::new(),
                used_lookup: false,
            }))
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
        fn attach_slot_drafter(
            &mut self,
            slot: usize,
            _req: &GenerateRequest,
        ) -> Option<Box<dyn SlotDrafter>> {
            match self.slot_policies.get(slot).copied().unwrap_or_default() {
                DraftPolicy::None => None,
                DraftPolicy::PromptLookup { max_draft_k } => {
                    Some(Box::new(PromptLookupSlotDrafter::new(max_draft_k)))
                }
                DraftPolicy::Neural { max_draft_k } => Some(Box::new(FixedOffsetDrafter {
                    max_draft_k,
                    wrong_after: self.drafter_wrong_after,
                })),
            }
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
        fn verify_slot_spec(
            &mut self,
            slot: usize,
            tokens: &[i32],
            pos_start: usize,
            _greedy: bool,
            out_topk_vals: &mut [f32],
            out_topk_ids: &mut [i32],
        ) -> Result<(), EngineError> {
            self.kv.ensure_tokens(slot, pos_start + tokens.len())?;
            self.verify_calls.push((slot, pos_start, tokens.to_vec()));
            for (i, &tok) in tokens.iter().enumerate() {
                out_topk_vals[i * LM_VERIFY_TOPK] = 10.0;
                out_topk_ids[i * LM_VERIFY_TOPK] = tok + 1;
            }
            Ok(())
        }
        fn commit_slot_spec(
            &mut self,
            slot: usize,
            pos_before: usize,
            emitted_tokens: &[i32],
            _proposed_k: usize,
            _used_lookup: bool,
        ) -> Result<(), EngineError> {
            self.kv
                .truncate_to_tokens(slot, pos_before + emitted_tokens.len());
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

        let b1 = pool.step_once(&mut backend);
        assert_eq!(b1.prefill_tokens(), 2);
        assert_eq!(backend.prefill_chunks, vec![(0, 0, 2)]);
        assert_eq!(backend.decode_batches.len(), 0);

        let b2 = pool.step_once(&mut backend);
        assert_eq!((b2.prefill_tokens(), b2.decode_tokens()), (2, 1));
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
    fn unified_step_batch_coexists_multi_slot_spec_decode_and_prefill_within_budget() {
        let mut backend = FakeBatchBackend::new(32, 16, 4);
        backend.slot_policies = vec![
            DraftPolicy::Neural { max_draft_k: 3 },
            DraftPolicy::Neural { max_draft_k: 2 },
            DraftPolicy::None,
            DraftPolicy::None,
        ];
        backend.drafter_wrong_after = Some(1);
        let mut pool = SlotPool::new(4).with_token_budget(16);
        let mut pending = VecDeque::new();

        let (r0, _rx0, _c0, mut rep0) = make_pending_req(vec![1, 2], 8);
        let (r1, _rx1, _c1, mut rep1) = make_pending_req(vec![3, 4], 7);
        let (r2, _rx2, _c2, mut rep2) = make_pending_req(vec![5, 6], 4);
        let (r3, _rx3, _c3, mut rep3) = make_pending_req(vec![7; 20], 2);
        pending.extend([r0, r1, r2, r3]);

        pool.admit_from_pending(&mut backend, &mut pending);
        assert_eq!(pool.active_count(), 4);
        assert_eq!(
            pool.slot_draft_policy(0),
            DraftPolicy::Neural { max_draft_k: 3 }
        );
        assert_eq!(
            pool.slot_draft_policy(1),
            DraftPolicy::Neural { max_draft_k: 2 }
        );
        assert_eq!(pool.slot_draft_policy(2), DraftPolicy::None);

        // Step 1: Slot 0 prefills (2 toks) -> emits 100 -> immediately runs SpecVerify (1+3=4 toks).
        let b1 = pool.step_once(&mut backend);
        assert!(b1.total_tokens <= b1.token_budget);
        assert_eq!((b1.prefill_tokens(), b1.spec_verify_slots()), (2, 1));

        // Step 2: Slot 1 prefills (2 toks) -> Slot 0 + Slot 1 BOTH run SpecVerify concurrently!
        let b2 = pool.step_once(&mut backend);
        assert!(b2.total_tokens <= b2.token_budget);
        assert_eq!(b2.spec_verify_slots(), 2);

        // Step 3: Slot 2 prefills (2 toks) -> Slot 0 + Slot 1 SpecVerify + Slot 2 Decode coexist!
        let b3 = pool.step_once(&mut backend);
        assert!(b3.total_tokens <= b3.token_budget);
        assert_eq!((b3.decode_tokens(), b3.spec_verify_slots()), (1, 2));

        // Step 4+: Slot 3 prefills bounded by budget alongside active slots until all complete.
        let b4 = pool.step_once(&mut backend);
        assert!(b4.total_tokens <= b4.token_budget);
        let b5 = pool.step_once(&mut backend);
        assert!(b5.total_tokens <= b5.token_budget);
        let b6 = pool.step_once(&mut backend);
        assert!(b6.total_tokens <= b6.token_budget);
        assert_eq!(pool.active_count(), 0);
        assert_eq!(backend.kv.free_pages(), 32);

        let m0 = rep0.try_recv().unwrap().unwrap();
        let m1 = rep1.try_recv().unwrap().unwrap();
        let m2 = rep2.try_recv().unwrap().unwrap();
        let m3 = rep3.try_recv().unwrap().unwrap();
        assert_eq!(m0.generated, vec![100, 101, 102, 103, 104, 105, 106, 107]);
        assert_eq!(m1.generated, vec![101, 102, 103, 104, 105, 106, 107]);
        assert_eq!(m2.generated, vec![102, 103, 104, 105]);
        assert_eq!(m3.generated, vec![103, 104]);
        assert!(m0.spec_proposed_tokens > 0 && m0.spec_accepted_tokens > 0);
        assert!(m1.spec_proposed_tokens > 0 && m1.spec_accepted_tokens > 0);
    }

    #[test]
    fn prompt_lookup_slot_drafter_rolls_back_rejected_kv_pages_losslessly() {
        let mut backend = FakeBatchBackend::new(8, 4, 2);
        backend.slot_policies = vec![
            DraftPolicy::PromptLookup { max_draft_k: 3 },
            DraftPolicy::None,
        ];
        let mut pool = SlotPool::new(2).with_token_budget(64);
        let mut pending = VecDeque::new();

        // Repeated 8-token suffix `[1..=7, 100]` followed by `[101, 999, 103]` exercises match + rollback.
        let prompt = vec![1, 2, 3, 4, 5, 6, 7, 100, 101, 999, 103, 1, 2, 3, 4, 5, 6, 7];
        let (r0, _rx0, _c0, mut rep0) = make_pending_req(prompt, 5);
        pending.push_back(r0);
        pool.admit_from_pending(&mut backend, &mut pending);

        let b1 = pool.step_once(&mut backend);
        assert_eq!(b1.spec_verify_slots(), 1);
        let b2 = pool.step_once(&mut backend);
        let b3 = pool.step_once(&mut backend);
        assert!(b2.total_tokens <= b2.token_budget && b3.total_tokens <= b3.token_budget);
        let m0 = rep0.try_recv().unwrap().unwrap();
        assert_eq!(m0.generated, vec![100, 101, 102, 103, 104]);
        assert_eq!((m0.spec_proposed_tokens, m0.spec_accepted_tokens), (3, 1));
        assert_eq!(pool.active_count(), 0);
        assert_eq!(backend.kv.free_pages(), 8);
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
