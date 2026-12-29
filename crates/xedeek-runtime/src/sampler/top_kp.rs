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
#[must_use]
#[inline]
pub fn desc_cmp(a: &Candidate, b: &Candidate) -> Ordering {
    a.val
        .is_nan()
        .cmp(&b.val.is_nan())
        .then_with(|| b.val.total_cmp(&a.val))
        .then_with(|| a.id.cmp(&b.id))
}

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
        desc_cmp(&self.0, &other.0)
    }
}

/// Deterministic `argmax` returning the index of the highest logit (smaller ID wins ties;
/// `NaN` values are ignored).
#[must_use]
pub fn argmax(logits: &[f32]) -> i32 {
    let (mut best_idx, mut best_val) = (0i32, f32::NEG_INFINITY);
    for (i, &v) in logits.iter().enumerate() {
        if v > best_val {
            (best_val, best_idx) = (v, i as i32);
        }
    }
    best_idx
}

#[inline]
fn exp_weight(val: f32, max_logit: f32, inv_temp: f64) -> f64 {
    if val.is_nan() {
        0.0
    } else {
        (f64::from(val - max_logit) * inv_temp).exp()
    }
}

fn renorm(probs: &mut [f64], sum: f64) {
    let inv = 1.0 / sum;
    for p in probs {
        *p *= inv;
    }
}

fn softmax_candidates(
    candidates: &[Candidate],
    max_logit: f32,
    temperature: f32,
    probs: &mut Vec<f64>,
) -> bool {
    probs.resize(candidates.len(), 0.0);
    if !max_logit.is_finite() {
        return false;
    }
    let inv_temp = 1.0 / f64::from(temperature);
    let mut sum = 0.0f64;
    for (p, c) in probs.iter_mut().zip(candidates) {
        let w = exp_weight(c.val, max_logit, inv_temp);
        *p = w;
        sum += w;
    }
    if sum <= 0.0 || !sum.is_finite() {
        return false;
    }
    renorm(probs, sum);
    true
}

/// Converts sorted `candidates` into a normalized, `min_p`- and `top_p`-truncated probability
/// distribution in `probs[0..keep]`, returning `keep`.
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
    if !softmax_candidates(candidates, candidates[0].val, params.temperature, probs) {
        probs[0] = 1.0;
        return 1;
    }
    let mut keep = count;
    if params.min_p.is_finite() && params.min_p > 0.0 {
        let min_prob = probs[0] * f64::from(params.min_p);
        let min_keep = probs[..keep]
            .iter()
            .take_while(|&&p| p >= min_prob)
            .count()
            .max(1);
        if min_keep < keep {
            keep = min_keep;
            let sum: f64 = probs[..keep].iter().sum();
            if sum > 0.0 && sum.is_finite() {
                renorm(&mut probs[..keep], sum);
            }
        }
    }
    if params.top_p >= 1.0 - 1e-7 {
        return keep;
    }

    let threshold = f64::from(params.top_p);
    let mut cum = 0.0f64;
    let top_p_keep = probs[..keep]
        .iter()
        .enumerate()
        .find_map(|(i, &p)| {
            cum += p;
            (cum >= threshold).then_some(i + 1)
        })
        .unwrap_or(keep);
    if top_p_keep < keep {
        renorm(&mut probs[..top_p_keep], cum);
    }
    top_p_keep
}

fn try_fast_top_p_prefix(
    params: &SamplingParams,
    logits: &[f32],
    candidates: &mut Vec<Candidate>,
    probs: &mut Vec<f64>,
) -> Option<usize> {
    const FAST_TOP_P: usize = 256;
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
    let (mut cutoff, mut buf_len) = (top_buf[FAST_TOP_P - 1], FAST_TOP_P);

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

    let set_point_mass = |cands: &mut Vec<Candidate>, ps: &mut Vec<f64>| {
        cands.clear();
        cands.push(top_buf[0]);
        ps.clear();
        ps.push(1.0);
        Some(1)
    };
    if !max_logit.is_finite() {
        return set_point_mass(candidates, probs);
    }

    let inv_temp = 1.0 / f64::from(params.temperature);
    let mut z = [0.0f64; 4];
    let (chunks, rem) = logits.as_chunks::<4>();
    for ch in chunks {
        for (acc, &v) in z.iter_mut().zip(ch) {
            *acc += exp_weight(v, max_logit, inv_temp);
        }
    }
    let mut z_sum = (z[0] + z[1]) + (z[2] + z[3]);
    for &v in rem {
        z_sum += exp_weight(v, max_logit, inv_temp);
    }
    if z_sum <= 0.0 || !z_sum.is_finite() {
        return set_point_mass(candidates, probs);
    }

    let (inv_z, threshold) = (1.0 / z_sum, f64::from(params.top_p));
    let mut top_probs = [0.0f64; FAST_TOP_P];
    let mut cum = 0.0f64;
    for j in 0..FAST_TOP_P {
        let p = exp_weight(top_buf[j].val, max_logit, inv_temp) * inv_z;
        top_probs[j] = p;
        cum += p;
        if cum >= threshold {
            let keep = j + 1;
            candidates.clear();
            candidates.extend_from_slice(&top_buf[..keep]);
            probs.clear();
            probs.extend_from_slice(&top_probs[..keep]);
            renorm(probs, cum);
            return Some(keep);
        }
    }
    None
}

/// Populates `candidates[0..keep]` and normalized `probs[0..keep]` representing the exact
/// truncated target distribution `p(x)` after temperature, `top_k`, and `top_p`.
pub fn build_target_distribution(
    params: &SamplingParams,
    logits: &[f32],
    candidates: &mut Vec<Candidate>,
    probs: &mut Vec<f64>,
) -> usize {
    let vocab = logits.len();
    if vocab == 0 {
        candidates.clear();
        probs.clear();
        return 0;
    }
    let use_top_k = params.top_k > 0 && params.top_k < vocab;
    let use_top_p = params.top_p < 1.0 - 1e-7;
    let use_min_p = params.min_p.is_finite() && params.min_p > 0.0;

    if !use_top_k && use_top_p && !use_min_p && vocab > 256 {
        if let Some(keep) = try_fast_top_p_prefix(params, logits, candidates, probs) {
            return keep;
        }
    }

    if use_top_k {
        let k = params.top_k;
        let mut heap: BinaryHeap<WorstFirst> = logits[..k]
            .iter()
            .enumerate()
            .map(|(i, &val)| WorstFirst(Candidate { id: i as i32, val }))
            .collect();
        for (i, &val) in logits.iter().enumerate().skip(k) {
            let cand = Candidate { id: i as i32, val };
            if heap
                .peek()
                .is_some_and(|&WorstFirst(worst)| desc_cmp(&cand, &worst) == Ordering::Less)
            {
                heap.pop();
                heap.push(WorstFirst(cand));
            }
        }
        candidates.clear();
        candidates.extend(heap.into_iter().map(|w| w.0));
        candidates.sort_unstable_by(desc_cmp);
        return finalize_candidates_distribution(params, candidates, probs);
    }

    candidates.clear();
    candidates.reserve(vocab);
    let (mut max_logit, mut best_idx) = (f32::NEG_INFINITY, 0usize);
    for (i, &val) in logits.iter().enumerate() {
        candidates.push(Candidate { id: i as i32, val });
        if val > max_logit {
            (max_logit, best_idx) = (val, i);
        }
    }
    if use_top_p || use_min_p {
        candidates.sort_unstable_by(desc_cmp);
        return finalize_candidates_distribution(params, candidates, probs);
    }
    if !softmax_candidates(candidates, max_logit, params.temperature, probs) {
        candidates[0] = candidates[best_idx];
        probs[0] = 1.0;
        return 1;
    }
    vocab
}
