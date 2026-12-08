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

    let cands = &candidates[..keep];
    let ps = &probs[..keep];
    let p_x = cands
        .iter()
        .position(|c| c.id == draft_token)
        .map_or(0.0, |i| ps[i]);
    let q_x = draft_dist.prob_of(draft_token);
    if q_x > 0.0 && uniform01() < (p_x / q_x).min(1.0) {
        return SpecVerifyResult {
            accepted: true,
            token: draft_token,
        };
    }

    let residual = |i: usize| (ps[i] - draft_dist.prob_of(cands[i].id)).max(0.0);
    let z: f64 = (0..keep).map(residual).sum();
    if z > 1e-12 {
        let u2 = uniform01() * z;
        let (mut acc, mut last_pos) = (0.0f64, None);
        for (i, c) in cands.iter().enumerate() {
            let r = residual(i);
            if r <= 0.0 {
                continue;
            }
            last_pos = Some(c.id);
            acc += r;
            if u2 < acc {
                return SpecVerifyResult {
                    accepted: false,
                    token: c.id,
                };
            }
        }
        if let Some(token) = last_pos {
            return SpecVerifyResult {
                accepted: false,
                token,
            };
        }
    }

    let u_fb = uniform01();
    let mut acc = 0.0f64;
    let token = cands
        .iter()
        .zip(ps)
        .find_map(|(c, &p)| {
            acc += p;
            (u_fb < acc).then_some(c.id)
        })
        .unwrap_or(cands[keep - 1].id);
    SpecVerifyResult {
        accepted: false,
        token,
    }
}
