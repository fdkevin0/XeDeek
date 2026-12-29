//! Repetition, presence, and frequency penalty application over full logits or top-K candidates.

use crate::sampler::top_kp::Candidate;
use crate::sampler::SamplingParams;

#[inline]
fn prepare_window(
    params: &SamplingParams,
    recent_tokens: &[i32],
    max_vocab: Option<usize>,
    scratch: &mut Vec<i32>,
) -> Option<(bool, bool, bool)> {
    if recent_tokens.is_empty() || params.penalty_window == 0 {
        return None;
    }
    let has_rep = params.repetition_penalty.is_finite()
        && params.repetition_penalty > 0.0
        && (params.repetition_penalty - 1.0).abs() > 1e-6;
    let has_pres = params.presence_penalty.is_finite() && params.presence_penalty.abs() > 1e-6;
    let has_freq = params.frequency_penalty.is_finite() && params.frequency_penalty.abs() > 1e-6;
    if !has_rep && !has_pres && !has_freq {
        return None;
    }
    let window = &recent_tokens[recent_tokens.len().saturating_sub(params.penalty_window)..];
    scratch.clear();
    scratch.extend(
        window
            .iter()
            .copied()
            .filter(|&tok| tok >= 0 && max_vocab.is_none_or(|v| (tok as usize) < v)),
    );
    if scratch.is_empty() {
        return None;
    }
    scratch.sort_unstable();
    Some((has_rep, has_pres, has_freq))
}

#[inline]
fn penalize_logit(
    logit: &mut f32,
    count: usize,
    params: &SamplingParams,
    (has_rep, has_pres, has_freq): (bool, bool, bool),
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
    if logits.is_empty() {
        return;
    }
    let Some(flags) = prepare_window(params, recent_tokens, Some(logits.len()), scratch) else {
        return;
    };
    let mut i = 0;
    while i < scratch.len() {
        let tok = scratch[i];
        let j = i + scratch[i..].partition_point(|&t| t == tok);
        penalize_logit(&mut logits[tok as usize], j - i, params, flags);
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
    if candidates.is_empty() {
        return;
    }
    let Some(flags) = prepare_window(params, recent_tokens, None, scratch) else {
        return;
    };
    for cand in candidates.iter_mut() {
        let count =
            scratch.partition_point(|&t| t <= cand.id) - scratch.partition_point(|&t| t < cand.id);
        if count > 0 {
            penalize_logit(&mut cand.val, count, params, flags);
        }
    }
}

/// Adds finite per-token-ID logit biases in place to `logits`, ignoring out-of-range IDs.
pub fn apply_logit_bias_slice(params: &SamplingParams, logits: &mut [f32]) {
    if params.logit_bias.is_empty() || logits.is_empty() {
        return;
    }
    for (&token_id, &bias) in &params.logit_bias {
        if bias.is_finite() {
            if let Some(slot) = logits.get_mut(token_id as usize) {
                *slot += bias;
            }
        }
    }
}

/// Adds finite per-token-ID logit biases in place to pre-extracted candidates.
pub fn apply_logit_bias_candidates(params: &SamplingParams, candidates: &mut [Candidate]) {
    if params.logit_bias.is_empty() || candidates.is_empty() {
        return;
    }
    for cand in candidates.iter_mut() {
        if let Ok(token_id) = u32::try_from(cand.id) {
            if let Some(&bias) = params.logit_bias.get(&token_id) {
                if bias.is_finite() {
                    cand.val += bias;
                }
            }
        }
    }
}
