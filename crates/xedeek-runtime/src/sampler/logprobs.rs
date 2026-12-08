//! Numerically stable full-vocabulary log-softmax and OpenAI `top_logprobs` extraction.

use serde::{Deserialize, Serialize};

/// Maximum number of top alternative log-probabilities accepted by the OpenAI API (`20`).
pub const MAX_TOP_LOGPROBS: u8 = 20;

/// Selected token log-probability and optional top-K alternative token log-probabilities.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TokenLogprob {
    /// Sampled token ID.
    pub token_id: u32,
    /// Natural log-probability `ln(p(token_id))` from full-vocabulary log-softmax (`<= 0.0`).
    pub logprob: f32,
    /// Up to `top_k` highest-probability `(token_id, logprob)` pairs ordered by
    /// descending probability (deterministic tie-break: ascending `token_id`).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub top_logprobs: Vec<(u32, f32)>,
}

/// Computes the exact natural log-probability of `sampled_id` and up to `top_k` highest-probability
/// alternatives from `logits` using max-shifted `f64` log-softmax.
///
/// Non-finite logits (`NaN`, `±inf`) are excluded from the partition function and from
/// `top_logprobs` (e.g. grammar-masked tokens set to `-inf` never pollute top alternatives).
/// Ties among equal logits are broken deterministically in favor of smaller token IDs.
#[must_use]
pub fn compute_token_logprob(logits: &[f32], sampled_id: u32, top_k: usize) -> TokenLogprob {
    let max_logit = logits
        .iter()
        .copied()
        .filter(|v| v.is_finite())
        .map(f64::from)
        .fold(f64::NEG_INFINITY, f64::max);

    if !max_logit.is_finite() {
        return TokenLogprob {
            token_id: sampled_id,
            logprob: f32::NEG_INFINITY,
            top_logprobs: Vec::new(),
        };
    }

    let k = top_k.min(logits.len());
    // Maintain a tiny sorted top-K buffer (descending logit, ascending token_id) in O(V * K)
    // without allocating a full-vocabulary copy (K <= 20 for OpenAI).
    let mut top: Vec<(f32, u32)> = Vec::with_capacity(k);
    let mut sum_exp = 0.0f64;

    for (idx, &v) in logits.iter().enumerate() {
        if !v.is_finite() {
            continue;
        }
        sum_exp += (f64::from(v) - max_logit).exp();
        if k == 0 {
            continue;
        }
        let id = idx as u32;
        let beats_new = |(lv, lid): (f32, u32)| lv.total_cmp(&v).then_with(|| id.cmp(&lid)).is_gt();
        if top.len() == k && beats_new(top[k - 1]) {
            continue;
        }
        let pos = top.partition_point(|&entry| beats_new(entry));
        if top.len() == k {
            top.pop();
        }
        top.insert(pos, (v, id));
    }

    let log_sum_exp = max_logit + sum_exp.ln();
    let to_lp = |v: f32| ((f64::from(v) - log_sum_exp).min(0.0)) as f32;
    let logprob = logits
        .get(sampled_id as usize)
        .copied()
        .filter(|v| v.is_finite())
        .map_or(f32::NEG_INFINITY, to_lp);
    let top_logprobs = top.into_iter().map(|(v, id)| (id, to_lp(v))).collect();

    TokenLogprob {
        token_id: sampled_id,
        logprob,
        top_logprobs,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn probabilities_sum_to_one_and_top_k_breaks_ties_deterministically() {
        let res = compute_token_logprob(&[1.0f32, 3.0, 3.0, 2.0, -1.0], 3, 5);
        assert_eq!(res.token_id, 3);
        let ids: Vec<u32> = res.top_logprobs.iter().map(|&(id, _)| id).collect();
        assert_eq!(ids, vec![1, 2, 3, 0, 4]);
        assert!((res.top_logprobs[0].1 - res.top_logprobs[1].1).abs() < 1e-7);
        assert!((res.logprob - res.top_logprobs[2].1).abs() < 1e-7);
        let prob_sum: f64 = res
            .top_logprobs
            .iter()
            .map(|&(_, lp)| f64::from(lp).exp())
            .sum();
        assert!((prob_sum - 1.0).abs() < 1e-6, "prob_sum={prob_sum}");
    }

    #[test]
    fn shift_invariance_under_extreme_logits() {
        let base = [-2.0f32, 0.5, 4.25, 1.75];
        let r0 = compute_token_logprob(&base, 2, 3);
        let r_hi = compute_token_logprob(&base.map(|v| v + 1e6), 2, 3);
        let r_lo = compute_token_logprob(&base.map(|v| v - 1e6), 2, 3);
        assert!(r_hi.logprob.is_finite() && r_hi.logprob <= 0.0);
        assert!(r_lo.logprob.is_finite() && r_lo.logprob <= 0.0);
        assert!((r0.logprob - r_hi.logprob).abs() < 1e-5);
        assert!((r0.logprob - r_lo.logprob).abs() < 1e-5);
        assert_eq!(r0.top_logprobs.len(), 3);
        assert_eq!((r_hi.top_logprobs[0].0, r_lo.top_logprobs[0].0), (2, 2));
    }

    #[test]
    fn handles_top_k_zero_and_masked_non_finite_logits() {
        let logits = [f32::NEG_INFINITY, 2.0, f32::NAN, 2.0, f32::NEG_INFINITY];
        let r0 = compute_token_logprob(&logits, 1, 0);
        assert_eq!(r0.top_logprobs, Vec::<(u32, f32)>::new());
        assert!((r0.logprob - -(2.0f32.ln())).abs() < 1e-6);

        let r_top = compute_token_logprob(&logits, 1, 5);
        let ids: Vec<u32> = r_top.top_logprobs.iter().map(|&(id, _)| id).collect();
        assert_eq!(ids, vec![1, 3]);
    }
}
