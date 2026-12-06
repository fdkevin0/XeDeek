//! Exact lossless Leviathan speculative rejection sampling.

use crate::sampler::top_kp::Candidate;
use crate::sampler::{DraftDist, SpecVerifyResult};

/// Verifies `draft_token` against the normalized target distribution `(candidates[..keep], probs[..keep])`
/// and draft proposal `draft_dist`.
///
/// - Accepts `draft_token` with probability `min(1, p(draft_token) / q(draft_token))`.
/// - On rejection, resamples from `norm(max(0, p(x) - q(x)))` (falling back to `p(x)` if numerical
///   underflow yields `Z <= 1e-12`).
pub fn verify_from_distribution<F>(
    candidates: &[Candidate],
    probs: &[f64],
    keep: usize,
    draft_token: i32,
    draft_dist: &DraftDist,
    mut uniform01: F,
) -> SpecVerifyResult
where
    F: FnMut() -> f64,
{
    let keep = keep.min(candidates.len()).min(probs.len());
    if keep == 0 {
        return SpecVerifyResult {
            accepted: false,
            token: 0,
        };
    }

    let mut p_x = 0.0f64;
    for i in 0..keep {
        if candidates[i].id == draft_token {
            p_x = probs[i];
            break;
        }
    }
    let q_x = draft_dist.prob_of(draft_token);
    let accept_prob = if q_x > 0.0 { (p_x / q_x).min(1.0) } else { 0.0 };
    if uniform01() < accept_prob {
        return SpecVerifyResult {
            accepted: true,
            token: draft_token,
        };
    }

    let mut z = 0.0f64;
    for i in 0..keep {
        z += (probs[i] - draft_dist.prob_of(candidates[i].id)).max(0.0);
    }
    if z > 1e-12 {
        let u2 = uniform01() * z;
        let mut acc = 0.0f64;
        let mut last_pos = -1i32;
        for i in 0..keep {
            let r = (probs[i] - draft_dist.prob_of(candidates[i].id)).max(0.0);
            if r <= 0.0 {
                continue;
            }
            last_pos = candidates[i].id;
            acc += r;
            if u2 < acc {
                return SpecVerifyResult {
                    accepted: false,
                    token: candidates[i].id,
                };
            }
        }
        if last_pos >= 0 {
            return SpecVerifyResult {
                accepted: false,
                token: last_pos,
            };
        }
    }

    let u_fb = uniform01();
    let mut acc = 0.0f64;
    for i in 0..keep {
        acc += probs[i];
        if u_fb < acc {
            return SpecVerifyResult {
                accepted: false,
                token: candidates[i].id,
            };
        }
    }
    SpecVerifyResult {
        accepted: false,
        token: candidates[keep - 1].id,
    }
}
