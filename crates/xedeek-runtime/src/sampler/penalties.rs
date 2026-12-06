//! Repetition, presence, and frequency penalty application over full logits or top-K candidates.

use crate::sampler::top_kp::Candidate;
use crate::sampler::SamplingParams;

#[inline]
fn penalty_flags(params: &SamplingParams) -> (bool, bool, bool) {
    let has_rep = params.repetition_penalty.is_finite()
        && params.repetition_penalty > 0.0
        && (params.repetition_penalty - 1.0).abs() > 1e-6;
    let has_pres = params.presence_penalty.is_finite() && params.presence_penalty.abs() > 1e-6;
    let has_freq = params.frequency_penalty.is_finite() && params.frequency_penalty.abs() > 1e-6;
    (has_rep, has_pres, has_freq)
}

#[inline]
fn penalize_logit(
    logit: &mut f32,
    count: usize,
    params: &SamplingParams,
    has_rep: bool,
    has_pres: bool,
    has_freq: bool,
) {
    if has_rep {
        if *logit > 0.0 {
            *logit /= params.repetition_penalty;
        } else {
            *logit *= params.repetition_penalty;
        }
    }
    if has_pres {
        *logit -= params.presence_penalty;
    }
    if has_freq {
        *logit -= params.frequency_penalty * (count as f32);
    }
}

/// Applies HF repetition penalty and OpenAI presence/frequency penalties in place to `logits`.
///
/// Only the trailing `params.penalty_window` entries of `recent_tokens` are inspected, and
/// out-of-range token IDs (`< 0` or `>= logits.len()`) are ignored.
pub fn apply_penalties_slice(
    params: &SamplingParams,
    logits: &mut [f32],
    recent_tokens: &[i32],
    scratch: &mut Vec<i32>,
) {
    if logits.is_empty() || recent_tokens.is_empty() || params.penalty_window == 0 {
        return;
    }
    let (has_rep, has_pres, has_freq) = penalty_flags(params);
    if !has_rep && !has_pres && !has_freq {
        return;
    }

    let window_len = recent_tokens.len().min(params.penalty_window);
    let window = &recent_tokens[recent_tokens.len() - window_len..];
    let vocab = logits.len();

    scratch.clear();
    scratch.extend(
        window
            .iter()
            .copied()
            .filter(|&tok| tok >= 0 && (tok as usize) < vocab),
    );
    if scratch.is_empty() {
        return;
    }
    scratch.sort_unstable();

    let mut i = 0;
    while i < scratch.len() {
        let tok = scratch[i];
        let mut j = i + 1;
        while j < scratch.len() && scratch[j] == tok {
            j += 1;
        }
        let count = j - i;
        penalize_logit(
            &mut logits[tok as usize],
            count,
            params,
            has_rep,
            has_pres,
            has_freq,
        );
        i = j;
    }
}

/// Applies repetition, presence, and frequency penalties to a pre-extracted candidate list.
pub fn apply_penalties_candidates(
    params: &SamplingParams,
    candidates: &mut [Candidate],
    recent_tokens: &[i32],
    scratch: &mut Vec<i32>,
) {
    if candidates.is_empty() || recent_tokens.is_empty() || params.penalty_window == 0 {
        return;
    }
    let (has_rep, has_pres, has_freq) = penalty_flags(params);
    if !has_rep && !has_pres && !has_freq {
        return;
    }

    let window_len = recent_tokens.len().min(params.penalty_window);
    let window = &recent_tokens[recent_tokens.len() - window_len..];

    scratch.clear();
    scratch.extend(window.iter().copied().filter(|&tok| tok >= 0));
    if scratch.is_empty() {
        return;
    }
    scratch.sort_unstable();

    for cand in candidates.iter_mut() {
        let lo = scratch.partition_point(|&t| t < cand.id);
        let hi = scratch.partition_point(|&t| t <= cand.id);
        let count = hi - lo;
        if count == 0 {
            continue;
        }
        penalize_logit(&mut cand.val, count, params, has_rep, has_pres, has_freq);
    }
}
