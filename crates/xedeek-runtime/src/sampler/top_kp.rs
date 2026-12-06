//! NaN-safe candidate ordering, `argmax`, top-K heap selection, and exact top-P truncation.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use crate::sampler::SamplingParams;

/// A `(token_id, logit)` pair used during candidate selection and sorting.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Candidate {
    /// Vocabulary token ID.
    pub id: i32,
    /// Logit score.
    pub val: f32,
}

/// Strict total descending comparator: higher finite logit first, smaller token ID breaks ties,
/// and `NaN` always ranks after all non-`NaN` values.
///
/// Uses [`f32::total_cmp`] for total ordering across `NaN` logits without undefined behavior.
#[must_use]
#[inline]
pub fn desc_cmp(a: &Candidate, b: &Candidate) -> Ordering {
    a.val
        .is_nan()
        .cmp(&b.val.is_nan())
        .then_with(|| b.val.total_cmp(&a.val))
        .then_with(|| a.id.cmp(&b.id))
}

/// Wrapper whose [`Ord`] places the *worst* candidate at the top of a [`BinaryHeap`].
#[derive(Debug, Clone, Copy)]
struct WorstFirst(Candidate);

impl PartialEq for WorstFirst {
    fn eq(&self, other: &Self) -> bool {
        desc_cmp(&self.0, &other.0) == Ordering::Equal
    }
}

impl Eq for WorstFirst {}

impl PartialOrd for WorstFirst {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for WorstFirst {
    fn cmp(&self, other: &Self) -> Ordering {
        // Worse candidate (later in descending order) compares Greater so BinaryHeap::peek()
        // exposes the current worst element in the top-K set.
        desc_cmp(&self.0, &other.0)
    }
}

/// Deterministic `argmax` returning the index of the highest logit (smaller ID wins ties;
/// `NaN` values are ignored).
#[must_use]
pub fn argmax(logits: &[f32]) -> i32 {
    let mut best_idx = 0i32;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best_idx = i as i32;
        }
    }
    best_idx
}

/// Converts sorted `candidates` into a normalized, top-p truncated probability distribution in
/// `probs[0..keep]`, returning `keep`.
pub fn finalize_candidates_distribution(
    params: &SamplingParams,
    candidates: &[Candidate],
    probs: &mut Vec<f64>,
) -> usize {
    let count = candidates.len();
    if count == 0 {
        probs.clear();
        return 0;
    }

    let use_top_p = params.top_p < 1.0 - 1e-7;
    let max_logit = candidates[0].val;
    probs.resize(count, 0.0);

    if !max_logit.is_finite() {
        probs[0] = 1.0;
        return 1;
    }

    let inv_temp = 1.0 / f64::from(params.temperature);
    let mut sum = 0.0f64;
    for (p, c) in probs.iter_mut().zip(candidates.iter()) {
        let w = if c.val.is_nan() {
            0.0
        } else {
            (f64::from(c.val - max_logit) * inv_temp).exp()
        };
        *p = w;
        sum += w;
    }

    if sum <= 0.0 || !sum.is_finite() {
        probs[0] = 1.0;
        return 1;
    }

    let inv_sum = 1.0 / sum;
    for p in probs.iter_mut() {
        *p *= inv_sum;
    }

    let mut keep = count;
    if use_top_p {
        let threshold = f64::from(params.top_p);
        let mut cum = 0.0f64;
        keep = 0;
        for (i, &p) in probs.iter().enumerate() {
            cum += p;
            keep = i + 1;
            if cum >= threshold {
                break;
            }
        }
        if keep < count {
            let renorm: f64 = probs[..keep].iter().sum();
            let inv_renorm = 1.0 / renorm;
            for p in &mut probs[..keep] {
                *p *= inv_renorm;
            }
        }
    }

    keep
}

/// Populates `candidates[0..keep]` and normalized `probs[0..keep]` representing the exact
/// truncated target distribution `p(x)` after temperature, `top_k`, and `top_p`.
pub fn build_target_distribution(
    params: &SamplingParams,
    logits: &[f32],
    candidates: &mut Vec<Candidate>,
    probs: &mut Vec<f64>,
) -> usize {
    const FAST_TOP_P: usize = 256;
    let vocab = logits.len();
    if vocab == 0 {
        candidates.clear();
        probs.clear();
        return 0;
    }

    let use_top_k = params.top_k > 0 && params.top_k < vocab;
    let use_top_p = params.top_p < 1.0 - 1e-7;

    // Fast exact two-stage prefix selection for top_k == 0 && top_p < 1.0:
    // collects exact top-256 in L1D + exact full-vocab Z without sorting 248K entries when
    // top-256 covers top_p.
    if !use_top_k && use_top_p && vocab > FAST_TOP_P {
        let mut top_buf = [Candidate { id: 0, val: 0.0 }; 2 * FAST_TOP_P];
        let mut max_logit = f32::NEG_INFINITY;
        for (i, &v) in logits[..FAST_TOP_P].iter().enumerate() {
            top_buf[i] = Candidate {
                id: i as i32,
                val: v,
            };
            if v > max_logit {
                max_logit = v;
            }
        }
        top_buf[..FAST_TOP_P].select_nth_unstable_by(FAST_TOP_P - 1, desc_cmp);
        let mut cutoff = top_buf[FAST_TOP_P - 1];
        let mut buf_len = FAST_TOP_P;

        for (i, &v) in logits.iter().enumerate().skip(FAST_TOP_P) {
            let cand = Candidate {
                id: i as i32,
                val: v,
            };
            if desc_cmp(&cand, &cutoff) == Ordering::Less {
                if v > max_logit {
                    max_logit = v;
                }
                top_buf[buf_len] = cand;
                buf_len += 1;
                if buf_len == top_buf.len() {
                    top_buf[..buf_len].select_nth_unstable_by(FAST_TOP_P - 1, desc_cmp);
                    buf_len = FAST_TOP_P;
                    cutoff = top_buf[FAST_TOP_P - 1];
                }
            }
        }
        if buf_len > FAST_TOP_P {
            top_buf[..buf_len].select_nth_unstable_by(FAST_TOP_P - 1, desc_cmp);
        }
        top_buf[..FAST_TOP_P].sort_unstable_by(desc_cmp);

        if !max_logit.is_finite() {
            candidates.clear();
            candidates.push(top_buf[0]);
            probs.clear();
            probs.push(1.0);
            return 1;
        }

        let inv_temp = 1.0 / f64::from(params.temperature);
        let mut z0 = 0.0f64;
        let mut z1 = 0.0f64;
        let mut z2 = 0.0f64;
        let mut z3 = 0.0f64;
        let (chunks, rem) = logits.as_chunks::<4>();
        for ch in chunks {
            if !ch[0].is_nan() {
                z0 += (f64::from(ch[0] - max_logit) * inv_temp).exp();
            }
            if !ch[1].is_nan() {
                z1 += (f64::from(ch[1] - max_logit) * inv_temp).exp();
            }
            if !ch[2].is_nan() {
                z2 += (f64::from(ch[2] - max_logit) * inv_temp).exp();
            }
            if !ch[3].is_nan() {
                z3 += (f64::from(ch[3] - max_logit) * inv_temp).exp();
            }
        }
        let mut z_sum = (z0 + z1) + (z2 + z3);
        for &v in rem {
            if !v.is_nan() {
                z_sum += (f64::from(v - max_logit) * inv_temp).exp();
            }
        }

        if z_sum <= 0.0 || !z_sum.is_finite() {
            candidates.clear();
            candidates.push(top_buf[0]);
            probs.clear();
            probs.push(1.0);
            return 1;
        }

        let inv_z = 1.0 / z_sum;
        let threshold = f64::from(params.top_p);
        let mut top_probs = [0.0f64; FAST_TOP_P];
        let mut cum = 0.0f64;
        let mut keep = 0usize;
        for j in 0..FAST_TOP_P {
            let p = if top_buf[j].val.is_nan() {
                0.0
            } else {
                (f64::from(top_buf[j].val - max_logit) * inv_temp).exp() * inv_z
            };
            top_probs[j] = p;
            cum += p;
            if cum >= threshold {
                keep = j + 1;
                break;
            }
        }

        if keep > 0 {
            candidates.clear();
            candidates.extend_from_slice(&top_buf[..keep]);
            probs.resize(keep, 0.0);
            let inv_renorm = 1.0 / cum;
            for j in 0..keep {
                probs[j] = top_probs[j] * inv_renorm;
            }
            return keep;
        }
    }

    if use_top_k {
        let k = params.top_k;
        let mut heap: BinaryHeap<WorstFirst> = BinaryHeap::with_capacity(k);
        for (i, &v) in logits[..k].iter().enumerate() {
            heap.push(WorstFirst(Candidate {
                id: i as i32,
                val: v,
            }));
        }
        for (i, &v) in logits.iter().enumerate().skip(k) {
            let cand = Candidate {
                id: i as i32,
                val: v,
            };
            if let Some(&WorstFirst(worst)) = heap.peek() {
                if desc_cmp(&cand, &worst) == Ordering::Less {
                    heap.pop();
                    heap.push(WorstFirst(cand));
                }
            }
        }
        candidates.clear();
        candidates.extend(heap.into_iter().map(|w| w.0));
        candidates.sort_unstable_by(desc_cmp);
        return finalize_candidates_distribution(params, candidates, probs);
    }

    candidates.clear();
    candidates.reserve(vocab);
    let mut max_logit = f32::NEG_INFINITY;
    let mut best_idx = 0usize;
    for (i, &v) in logits.iter().enumerate() {
        candidates.push(Candidate {
            id: i as i32,
            val: v,
        });
        if v > max_logit {
            max_logit = v;
            best_idx = i;
        }
    }
    if use_top_p {
        candidates.sort_unstable_by(desc_cmp);
        return finalize_candidates_distribution(params, candidates, probs);
    }

    // Full-vocab softmax without sorting when both top_k and top_p are disabled.
    probs.resize(vocab, 0.0);
    if !max_logit.is_finite() {
        candidates[0] = candidates[best_idx];
        probs[0] = 1.0;
        return 1;
    }
    let inv_temp = 1.0 / f64::from(params.temperature);
    let mut sum = 0.0f64;
    for (p, c) in probs.iter_mut().zip(candidates.iter()) {
        let w = if c.val.is_nan() {
            0.0
        } else {
            (f64::from(c.val - max_logit) * inv_temp).exp()
        };
        *p = w;
        sum += w;
    }
    if sum <= 0.0 || !sum.is_finite() {
        candidates[0] = candidates[best_idx];
        probs[0] = 1.0;
        return 1;
    }
    let inv_sum = 1.0 / sum;
    for p in probs.iter_mut() {
        *p *= inv_sum;
    }
    vocab
}
