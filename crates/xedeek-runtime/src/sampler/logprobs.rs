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
    let mut max_logit = f64::NEG_INFINITY;
    for &v in logits {
        if v.is_finite() {
            let vf = f64::from(v);
            if vf > max_logit {
                max_logit = vf;
            }
        }
    }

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
        if top.len() == k {
            let last = top[k - 1];
            match v.total_cmp(&last.0) {
                std::cmp::Ordering::Less => continue,
                std::cmp::Ordering::Equal if id >= last.1 => continue,
                std::cmp::Ordering::Equal | std::cmp::Ordering::Greater => {}
            }
        }
        let pos = top.partition_point(|&(lv, lid)| match lv.total_cmp(&v) {
            std::cmp::Ordering::Greater => true,
            std::cmp::Ordering::Equal => lid < id,
            std::cmp::Ordering::Less => false,
        });
        if top.len() == k {
            top.pop();
        }
        top.insert(pos, (v, id));
    }

    let log_sum_exp = max_logit + sum_exp.ln();
    let sampled_idx = sampled_id as usize;
    let logprob = if sampled_idx < logits.len() && logits[sampled_idx].is_finite() {
        ((f64::from(logits[sampled_idx]) - log_sum_exp).min(0.0)) as f32
    } else {
        f32::NEG_INFINITY
    };

    let top_logprobs = top
        .into_iter()
        .map(|(v, id)| (id, ((f64::from(v) - log_sum_exp).min(0.0)) as f32))
        .collect();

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
        let logits = [1.0f32, 3.0, 3.0, 2.0, -1.0];
        let res = compute_token_logprob(&logits, 3, 5);
        assert_eq!(res.token_id, 3);
        assert_eq!(res.top_logprobs.len(), 5);

        // Descending logit order, ties broken by smaller token_id: 1, 2, 3, 0, 4.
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
        let shifted_hi = [1e6 - 2.0, 1e6 + 0.5, 1e6 + 4.25, 1e6 + 1.75];
        let shifted_lo = [-1e6 - 2.0, -1e6 + 0.5, -1e6 + 4.25, -1e6 + 1.75];

        let r0 = compute_token_logprob(&base, 2, 3);
        let r_hi = compute_token_logprob(&shifted_hi, 2, 3);
        let r_lo = compute_token_logprob(&shifted_lo, 2, 3);

        assert!(r_hi.logprob.is_finite() && r_hi.logprob <= 0.0);
        assert!(r_lo.logprob.is_finite() && r_lo.logprob <= 0.0);
        assert!((r0.logprob - r_hi.logprob).abs() < 1e-5);
        assert!((r0.logprob - r_lo.logprob).abs() < 1e-5);
        assert_eq!(r0.top_logprobs.len(), 3);
        assert_eq!(r_hi.top_logprobs[0].0, 2);
        assert_eq!(r_lo.top_logprobs[0].0, 2);
    }

    #[test]
    fn handles_top_k_zero_and_masked_non_finite_logits() {
        let logits = [f32::NEG_INFINITY, 2.0, f32::NAN, 2.0, f32::NEG_INFINITY];
        let r0 = compute_token_logprob(&logits, 1, 0);
        assert_eq!(r0.top_logprobs, Vec::<(u32, f32)>::new());
        assert!((r0.logprob - -(2.0f32.ln())).abs() < 1e-6);

        let r_top = compute_token_logprob(&logits, 1, 5);
        assert_eq!(r_top.top_logprobs.len(), 2);
        assert_eq!(r_top.top_logprobs[0].0, 1);
        assert_eq!(r_top.top_logprobs[1].0, 3);
    }
}
