//! `rewind_keep` in-place L1 prefix rewind policy and shared prefix-comparison helpers.
//!
//! When an OpenAI/Agent client strips a bounded trailing suffix (such as `<think>...</think>`
//! reasoning tokens) while the shared prefix still dominates the live conversation, rewinding
//! L1 KV in place avoids an expensive multi-GB D2H/NVMe park copy and cold prefill.

use xedeek_runtime::api::MultimodalSpanKey;

use super::store::MIN_EXACT_PREFIX_LEN;
use crate::kv::nvme::spans_match_prefix;
use crate::kv::PrefillPlan;

/// Evaluates whether the L1 resident sequence matches `(prompt_ids, query_spans)` without mutating state.
#[must_use]
pub(crate) fn eval_l1_match(
    resident_tokens: &[i32],
    resident_spans: &[MultimodalSpanKey],
    resident_next_argmax: Option<i32>,
    prompt_ids: &[i32],
    query_spans: &[MultimodalSpanKey],
    need_logits: bool,
    allow_l1: bool,
) -> (usize, Option<i32>) {
    let len = resident_tokens.len();
    let exact = len == prompt_ids.len();
    let exact_next_token = resident_next_argmax.filter(|_| exact && !need_logits);
    let matches = allow_l1
        && len >= MIN_EXACT_PREFIX_LEN
        && (!exact || exact_next_token.is_some())
        && prompt_ids.starts_with(resident_tokens)
        && spans_match_prefix(query_spans, len, resident_spans);
    if matches {
        (len, exact_next_token)
    } else {
        (0, None)
    }
}

/// Default maximum discarded trailing suffix (in tokens) eligible for `rewind_keep`.
pub const DEFAULT_REWIND_MAX_DISCARD_TOKENS: usize = 2048;

/// Default minimum shared-prefix dominance ratio (`keep / resident >= 0.50`).
pub const DEFAULT_REWIND_MIN_KEEP_RATIO: f64 = 0.50;

/// Configuration for the `rewind_keep` in-place L1 rewind fast path.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RewindKeepConfig {
    /// Minimum shared prefix length (in tokens) required to rewind in place.
    pub min_keep_tokens: usize,
    /// Maximum discarded trailing suffix (in tokens) eligible for in-place rewind.
    pub max_discard_tokens: usize,
    /// Minimum fraction of the live resident sequence that the shared prefix must dominate
    /// (`keep_tokens / resident_tokens >= min_keep_ratio`, clamped to `(0.0, 1.0]`).
    pub min_keep_ratio: f64,
}

impl Default for RewindKeepConfig {
    fn default() -> Self {
        Self {
            min_keep_tokens: MIN_EXACT_PREFIX_LEN,
            max_discard_tokens: DEFAULT_REWIND_MAX_DISCARD_TOKENS,
            min_keep_ratio: DEFAULT_REWIND_MIN_KEEP_RATIO,
        }
    }
}

impl RewindKeepConfig {
    /// Returns `true` when rewinding from `resident_len` to `keep_tokens` satisfies
    /// the minimum prefix, bounded-suffix, and prefix-dominance invariants.
    #[must_use]
    pub fn allows_rewind(&self, resident_len: usize, keep_tokens: usize) -> bool {
        if keep_tokens == 0
            || keep_tokens >= resident_len
            || keep_tokens < self.min_keep_tokens.max(MIN_EXACT_PREFIX_LEN)
        {
            return false;
        }
        let discarded = resident_len - keep_tokens;
        if discarded > self.max_discard_tokens {
            return false;
        }
        let ratio = if self.min_keep_ratio.is_finite() {
            self.min_keep_ratio.clamp(0.0, 1.0)
        } else {
            DEFAULT_REWIND_MIN_KEEP_RATIO
        };
        (keep_tokens as f64) + 1e-12 >= (resident_len as f64) * ratio
    }

    /// Returns `true` when both the `rewind_keep` policy thresholds and `layout`'s algebraic
    /// state invariants permit an exact in-place rewind from `high_water_tokens` to `keep_tokens`.
    #[must_use]
    pub fn allows_state_rewind(
        &self,
        layout: &crate::state::StateLayout,
        high_water_tokens: usize,
        keep_tokens: usize,
    ) -> bool {
        self.allows_rewind(high_water_tokens, keep_tokens)
            && layout.can_rewind_in_place(keep_tokens, high_water_tokens)
    }
}

/// Outcome of evaluating live L1 VRAM residency against an incoming prompt.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum L1RewindDecision {
    /// Full resident sequence matches (`prompt_ids.starts_with(resident_tokens)`).
    ExactOrAppend {
        cached_tokens: usize,
        exact_next_token: Option<i32>,
    },
    /// Shared prefix dominates and only a bounded trailing suffix is discarded;
    /// rewind live L1 KV/state in place at zero copy cost instead of parking to L2 NVMe.
    RewindInPlace {
        keep_tokens: usize,
        discarded_tokens: usize,
    },
    /// L1 cannot serve this prompt.
    Miss,
}

impl L1RewindDecision {
    /// Number of reusable prefix tokens (`0` on miss).
    #[must_use]
    pub(crate) const fn cached_tokens(self) -> usize {
        match self {
            Self::ExactOrAppend { cached_tokens, .. } => cached_tokens,
            Self::RewindInPlace { keep_tokens, .. } => keep_tokens,
            Self::Miss => 0,
        }
    }
}

/// Computes the longest common prefix length of two prompts, clamped at the first mismatched
/// multimodal span offset so two different images of identical resolution never share an LCP.
#[must_use]
pub(crate) fn lcp_with_spans(
    prev_ids: &[i32],
    prev_spans: &[MultimodalSpanKey],
    query_ids: &[i32],
    query_spans: &[MultimodalSpanKey],
) -> usize {
    let mut lcp = prev_ids
        .iter()
        .zip(query_ids.iter())
        .take_while(|(a, b)| a == b)
        .count();
    let mut pi = prev_spans.iter().filter(|s| s.token_offset < lcp);
    let mut qi = query_spans.iter().filter(|s| s.token_offset < lcp);
    loop {
        match (pi.next(), qi.next()) {
            (Some(p), Some(q)) if p == q => {}
            (Some(p), Some(q)) => {
                lcp = lcp.min(p.token_offset.min(q.token_offset));
                break;
            }
            (Some(p), None) => {
                lcp = lcp.min(p.token_offset);
                break;
            }
            (None, Some(q)) => {
                lcp = lcp.min(q.token_offset);
                break;
            }
            (None, None) => break,
        }
    }
    lcp
}

/// Inputs describing live L1 residency for [`eval_l1_rewind_decision`].
pub(crate) struct L1ResidentView<'a> {
    pub(crate) tokens: &'a [i32],
    pub(crate) spans: &'a [MultimodalSpanKey],
    pub(crate) prompt_len: usize,
    pub(crate) next_argmax: Option<i32>,
}

/// Evaluates exact/append L1 reuse first, then falls back to `rewind_keep` in-place rewind
/// when the host supports it and the shared prefix dominates the live sequence.
#[must_use]
pub(crate) fn eval_l1_rewind_decision(
    resident: &L1ResidentView<'_>,
    (prompt_ids, query_spans): (&[i32], &[MultimodalSpanKey]),
    plan: PrefillPlan,
    rewind_cfg: RewindKeepConfig,
    need_logits: bool,
    allow_l1: bool,
    host_can_rewind: impl FnOnce(usize, usize) -> bool,
) -> L1RewindDecision {
    if !allow_l1 || resident.tokens.len() < MIN_EXACT_PREFIX_LEN || prompt_ids.is_empty() {
        return L1RewindDecision::Miss;
    }
    let append_compat =
        plan.accepts_resident(resident.prompt_len, resident.tokens.len(), prompt_ids.len());
    let (exact_len, exact_next_token) = eval_l1_match(
        resident.tokens,
        resident.spans,
        resident.next_argmax,
        prompt_ids,
        query_spans,
        need_logits,
        append_compat,
    );
    if exact_len > 0 {
        return L1RewindDecision::ExactOrAppend {
            cached_tokens: exact_len,
            exact_next_token,
        };
    }

    let lcp = lcp_with_spans(resident.tokens, resident.spans, prompt_ids, query_spans);
    // In-place rewind never has a verified `next_argmax` for the truncated boundary, so
    // leave at least the final prompt token to be evaluated for logits/argmax.
    let keep_raw = lcp.min(prompt_ids.len().saturating_sub(1));
    let keep = plan.checkpoint(keep_raw, prompt_ids.len());
    if !rewind_cfg.allows_rewind(resident.tokens.len(), keep) {
        return L1RewindDecision::Miss;
    }
    if !spans_match_prefix(query_spans, keep, resident.spans) {
        return L1RewindDecision::Miss;
    }
    if !host_can_rewind(resident.tokens.len(), keep) {
        return L1RewindDecision::Miss;
    }
    L1RewindDecision::RewindInPlace {
        keep_tokens: keep,
        discarded_tokens: resident.tokens.len() - keep,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_tokens(start: i32, len: usize) -> Vec<i32> {
        (start..start + len as i32).collect()
    }

    #[test]
    fn rewind_keep_accepts_bounded_think_strip_and_rejects_excess_discard_or_low_dominance() {
        let cfg = RewindKeepConfig {
            min_keep_tokens: 16,
            max_discard_tokens: 64,
            min_keep_ratio: 0.60,
        };
        // 160 shared tokens + 40 discarded `<think>` suffix -> keep ratio 0.80, discard 40 <= 64.
        let mut resident_toks = mk_tokens(1, 160);
        resident_toks.extend(mk_tokens(9000, 40));
        let mut next_turn = mk_tokens(1, 160);
        next_turn.extend(mk_tokens(5000, 24));
        let view = L1ResidentView {
            tokens: &resident_toks,
            spans: &[],
            prompt_len: 160,
            next_argmax: Some(42),
        };

        let hit = eval_l1_rewind_decision(
            &view,
            (&next_turn, &[]),
            PrefillPlan::Chunked(512),
            cfg,
            false,
            true,
            |res, keep| res == 200 && keep == 160,
        );
        assert_eq!(
            hit,
            L1RewindDecision::RewindInPlace {
                keep_tokens: 160,
                discarded_tokens: 40,
            }
        );

        // Host declining rewind (e.g. GDN recurrent layers) must return Miss.
        let blocked = eval_l1_rewind_decision(
            &view,
            (&next_turn, &[]),
            PrefillPlan::Chunked(512),
            cfg,
            false,
            true,
            |_, _| false,
        );
        assert_eq!(blocked, L1RewindDecision::Miss);

        // Discarding 100 tokens exceeds `max_discard_tokens = 64` -> Miss.
        let mut long_suffix = mk_tokens(1, 160);
        long_suffix.extend(mk_tokens(9000, 100));
        let long_view = L1ResidentView {
            tokens: &long_suffix,
            spans: &[],
            prompt_len: 160,
            next_argmax: None,
        };
        assert_eq!(
            eval_l1_rewind_decision(
                &long_view,
                (&next_turn, &[]),
                PrefillPlan::Chunked(512),
                cfg,
                false,
                true,
                |_, _| true,
            ),
            L1RewindDecision::Miss
        );

        // Low prefix dominance (40 / 80 = 0.50 < 0.60) -> Miss even though 40 <= max_discard.
        let mut low_dom_res = mk_tokens(1, 40);
        low_dom_res.extend(mk_tokens(9000, 40));
        let mut low_dom_q = mk_tokens(1, 40);
        low_dom_q.extend(mk_tokens(5000, 20));
        let low_view = L1ResidentView {
            tokens: &low_dom_res,
            spans: &[],
            prompt_len: 40,
            next_argmax: None,
        };
        assert_eq!(
            eval_l1_rewind_decision(
                &low_view,
                (&low_dom_q, &[]),
                PrefillPlan::Chunked(512),
                cfg,
                false,
                true,
                |_, _| true,
            ),
            L1RewindDecision::Miss
        );
    }

    #[test]
    fn rewind_keep_respects_page_tail_alignment_and_leaves_final_token() {
        let cfg = RewindKeepConfig {
            min_keep_tokens: 16,
            max_discard_tokens: 256,
            min_keep_ratio: 0.50,
        };
        // Exact prefix strictly shorter than resident must leave 1 token for logit evaluation.
        let resident_toks = mk_tokens(1, 100);
        let shorter_prompt = mk_tokens(1, 80);
        let view = L1ResidentView {
            tokens: &resident_toks,
            spans: &[],
            prompt_len: 100,
            next_argmax: Some(7),
        };
        assert_eq!(
            eval_l1_rewind_decision(
                &view,
                (&shorter_prompt, &[]),
                PrefillPlan::Chunked(512),
                cfg,
                false,
                true,
                |_, _| true,
            ),
            L1RewindDecision::RewindInPlace {
                keep_tokens: 79,
                discarded_tokens: 21,
            }
        );

        // Under `PrefillPlan::PageTail`, rewind before the open page snaps to 512-token chunks.
        let mut res_big = mk_tokens(1, 600);
        res_big.extend(mk_tokens(9000, 40));
        let mut q_big = mk_tokens(1, 600);
        q_big.extend(mk_tokens(5000, 100));
        let big_view = L1ResidentView {
            tokens: &res_big,
            spans: &[],
            prompt_len: 600,
            next_argmax: None,
        };
        assert_eq!(
            eval_l1_rewind_decision(
                &big_view,
                (&q_big, &[]),
                PrefillPlan::PageTail,
                cfg,
                false,
                true,
                |_, _| true,
            ),
            L1RewindDecision::RewindInPlace {
                keep_tokens: 512,
                discarded_tokens: 128,
            }
        );
    }
}
