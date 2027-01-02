//! Public scheduler types, per-slot speculative drafter contracts, and backend seam
//! for `SlotPool`.

use tokio::sync::{mpsc, oneshot};
use tokio_util::sync::CancellationToken;
use xedeek_runtime::api::{
    GenMetrics, GenerateRequest, InferenceError, MultimodalEmbedding, MultimodalSpanKey,
    PromptCachePlan, TokenBatch,
};
use xedeek_runtime::sampler::{DraftDist, ResponseFormatMode, StructuredOutputMask, TokenSampler};

use crate::causal_target::{requires_full_logits, PrefixRestore, MAX_VERIFY_M};
use crate::lm_head::LM_VERIFY_TOPK;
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

/// Optional per-slot speculative drafter handle attached to an active slot in `SlotPool`.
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

/// Queued generation request waiting for admission into `SlotPool`.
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
    /// Returns `true` when full-vocabulary logits are required (`logprobs` or `logit_bias`).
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
    /// Returns `true` when `slot` can fit `prompt_ids` (accounting for shared Radix pages).
    fn can_fit_request_slot(
        &self,
        slot: usize,
        prompt_ids: &[i32],
        _multimodal_spans: &[MultimodalSpanKey],
    ) -> bool {
        self.can_fit_slot(slot, prompt_ids.len())
    }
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
    /// Aligns a candidate Radix shared-prefix checkpoint offset to the backend's prefill plan.
    fn align_radix_checkpoint(&self, cp: usize, _prompt_len: usize) -> usize {
        cp
    }
    /// Deferred zero-copy Radix prefix share for a waiting `cursor == 0` slot before prefill.
    fn try_share_radix_prefix_slot(
        &mut self,
        _slot: usize,
        _prompt_ids: &[i32],
        _multimodal_spans: &[MultimodalSpanKey],
        _need_logits: bool,
    ) -> Result<PrefixRestore, EngineError> {
        Ok(PrefixRestore::default())
    }
    /// Prefills `toks` into `slot` starting at `pos_start`.
    fn prefill_chunk_slot(
        &mut self,
        slot: usize,
        toks: &[i32],
        pos_start: usize,
        compute_logits: bool,
        want_logits: bool,
    ) -> Result<(i32, Option<Vec<f32>>), EngineError>;
    /// Prefills `toks` into `slot` starting at `pos_start`, skipping `lm_head` on interior tokens
    /// and computing GPU-masked Top-64 logits only on the final token (`Ok(false)` falls back).
    fn prefill_chunk_slot_masked_topk64(
        &mut self,
        _slot: usize,
        _toks: &[i32],
        _pos_start: usize,
        _prepare_mask: &mut dyn FnMut(&mut Vec<u32>) -> Option<usize>,
        _out_topk_vals: &mut [f32],
        _out_topk_ids: &mut [i32],
    ) -> Result<bool, EngineError> {
        Ok(false)
    }
    /// Builds an optional per-slot [`StructuredOutputMask`] reusing the backend's cached
    /// `TokTrie` factory (`Ok(None)` when unconstrained or no vocabulary pieces are registered).
    fn create_structured_mask(
        &mut self,
        _mode: &ResponseFormatMode,
        _eos_id: i32,
    ) -> Result<Option<StructuredOutputMask>, EngineError> {
        Ok(None)
    }
    /// Runs batched `M = inputs.len()` standard `k = 1` decode across active decoding slots.
    fn decode_batch_slots(
        &mut self,
        inputs: &[DecodeBatchItem],
        out_topk_vals: &mut [f32],
        out_topk_ids: &mut [i32],
    ) -> Result<(), EngineError>;
    /// Runs batched `M = inputs.len()` standard `k = 1` decode with an optional per-row GPU
    /// bitmask prepared via `prepare_mask` after GPU trunk/LM-head submission.
    fn decode_batch_slots_masked(
        &mut self,
        inputs: &[DecodeBatchItem],
        _prepare_mask: &mut dyn FnMut(&mut Vec<u32>) -> Option<usize>,
        out_topk_vals: &mut [f32],
        out_topk_ids: &mut [i32],
    ) -> Result<(), EngineError> {
        self.decode_batch_slots(inputs, out_topk_vals, out_topk_ids)
    }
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
