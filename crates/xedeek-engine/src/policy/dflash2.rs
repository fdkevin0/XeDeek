//! DFlash2 draft policies, path selector, ring KV / factored RoPE, and N-gram suffix drafters.

use crate::policy::{AdaptiveKController, PolicyError};
use half::f16;
use std::borrow::Cow;
use xedeek_runtime::sampler::DraftDist;

const NGRAM_RING_CAP: usize = 16_384;
const NGRAM_RING_MASK: usize = NGRAM_RING_CAP - 1;
const NGRAM_WAYS: usize = 4;

/// Rolling history capacity for [`PromptLookupIndex`].
pub const PROMPT_LOOKUP_HIST_CAP: usize = NGRAM_RING_CAP;
/// Maximum history and hash table capacity for [`ChainLookupIndex`].
pub const CHAIN_HIST_CAP: usize = NGRAM_RING_CAP;
/// Default minimum suffix match length for [`ChainLookupIndex::extend_after_draft`].
pub const CHAIN_DEFAULT_MIN_MATCH_LEN: usize = 5;
/// Maximum supported top-K candidates per step.
pub const DFLASH2_SELECTOR_MAX_TOP_K: usize = 32;
/// Maximum supported draft block steps.
pub const DFLASH2_SELECTOR_MAX_STEPS: usize = 16;
/// Maximum marginal verify slope (ms/tok) trusted by [`dflash2_survival_cutoff`].
pub const MAX_SURVIVAL_SLOPE_MS: f64 = 3.0;
/// Maximum survival cutoff when `draft_conf <= 0.10`.
pub const LOW_CONF_SURVIVAL_CAP: f64 = 0.15;

#[derive(Clone, Debug)]
struct NgramRingIndex<const N: usize> {
    hist: Vec<i32>,
    count: u32,
    gen_id: u16,
    table_hash: Vec<u64>,
    table_pos: Vec<[u32; NGRAM_WAYS]>,
    table_gen: Vec<u16>,
}

impl<const N: usize> Default for NgramRingIndex<N> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const N: usize> NgramRingIndex<N> {
    fn new() -> Self {
        const { assert!(N >= 1 && N <= 4, "NgramRingIndex requires 1 <= N <= 4") };
        Self {
            hist: vec![0; NGRAM_RING_CAP],
            count: 0,
            gen_id: 1,
            table_hash: vec![0; NGRAM_RING_CAP],
            table_pos: vec![[0; NGRAM_WAYS]; NGRAM_RING_CAP],
            table_gen: vec![0; NGRAM_RING_CAP],
        }
    }

    fn reset(&mut self) {
        self.count = 0;
        self.gen_id = self.gen_id.wrapping_add(1);
        if self.gen_id == 0 {
            self.table_gen.fill(0);
            self.gen_id = 1;
        }
    }

    fn push(&mut self, tok: i32) {
        self.hist[(self.count as usize) & NGRAM_RING_MASK] = tok;
        self.count = self.count.wrapping_add(1);
        if self.count >= N as u32 {
            let key: [i32; N] = core::array::from_fn(|i| self.at(self.count - N as u32 + i as u32));
            let h = hash_ngram(key);
            let slot = (h as usize) & NGRAM_RING_MASK;
            if self.table_gen[slot] == self.gen_id && self.table_hash[slot] == h {
                self.table_pos[slot].rotate_right(1);
                self.table_pos[slot][0] = self.count;
            } else {
                self.table_hash[slot] = h;
                self.table_pos[slot] = [self.count, 0, 0, 0];
                self.table_gen[slot] = self.gen_id;
            }
        }
    }

    #[inline]
    fn at(&self, abs_idx: u32) -> i32 {
        self.hist[(abs_idx as usize) & NGRAM_RING_MASK]
    }

    fn best_suffix_match(
        &self,
        key: [i32; N],
        bounds: SuffixMatchBounds,
        seq_at: impl Fn(u32) -> i32,
    ) -> Option<u32> {
        let h = hash_ngram(key);
        let slot = (h as usize) & NGRAM_RING_MASK;
        if self.table_gen[slot] != self.gen_id || self.table_hash[slot] != h {
            return None;
        }
        let win_lo = self.count.saturating_sub(NGRAM_RING_CAP as u32);
        let (mut best_cand, mut best_ml) = (0u32, 0u32);
        for &cand in &self.table_pos[slot] {
            if cand == 0
                || cand >= bounds.cand_end
                || cand < bounds.min_ml
                || cand - bounds.min_ml < win_lo
                || ((bounds.cand_end - cand) as usize) < bounds.min_avail
            {
                continue;
            }
            let cap = bounds.max_check.min(cand - win_lo);
            let mut ml = 0u32;
            while ml < cap && self.at(cand - 1 - ml) == seq_at(bounds.total_len - 1 - ml) {
                ml += 1;
            }
            if ml >= bounds.min_ml && ml > best_ml {
                (best_ml, best_cand) = (ml, cand);
                if ml >= bounds.max_check {
                    break;
                }
            }
        }
        (best_cand != 0).then_some(best_cand)
    }

    fn copy_from(&self, start: u32, out: &mut [i32]) -> usize {
        for (j, dst) in out.iter_mut().enumerate() {
            *dst = self.at(start + j as u32);
        }
        out.len()
    }
}

#[derive(Clone, Copy)]
struct SuffixMatchBounds {
    min_ml: u32,
    max_check: u32,
    cand_end: u32,
    min_avail: usize,
    total_len: u32,
}

#[inline]
fn hash_ngram<const N: usize>(tokens: [i32; N]) -> u64 {
    const MULTS: [u64; 4] = [
        0x9E37_79B9_7F4A_7C15,
        0xBF58_476D_1CE4_E5B9,
        0x94D0_49BB_1331_11EB,
        0x9E37_79B9_7F4A_7C15,
    ];
    let mut h = u64::from(tokens[0] as u32).wrapping_mul(MULTS[0]);
    for (i, &tok) in tokens.iter().enumerate().skip(1) {
        h = (h ^ u64::from(tok as u32)).wrapping_mul(MULTS[i & 3]);
    }
    h ^ (h >> 31)
}

/// Zero-VRAM $O(1)$ suffix 4-gram Prompt-Lookup drafter.
#[derive(Clone, Debug, Default)]
pub struct PromptLookupIndex {
    ring: NgramRingIndex<4>,
}

impl PromptLookupIndex {
    /// Allocates a new 16,384-token rolling 4-gram lookup table.
    #[must_use]
    pub fn new() -> Self {
        Self {
            ring: NgramRingIndex::new(),
        }
    }

    /// Resets the rolling history and invalidates hash entries in $O(1)$.
    pub fn reset(&mut self) {
        self.ring.reset();
    }

    /// Appends `tok` to the rolling ring and indexes its trailing 4-gram.
    pub fn push(&mut self, tok: i32) {
        self.ring.push(tok);
    }

    /// Returns bucketed draft length in `{bucket_k, 7}` (or `remaining` on tail), or `0` on miss.
    pub fn match_draft(&self, bucket_k: usize, remaining: usize, out_drafts: &mut [i32]) -> usize {
        let n = self.ring.count;
        if remaining < 2 || n < 10 || out_drafts.is_empty() {
            return 0;
        }
        let min_need = bucket_k.min(remaining);
        let key = [
            self.ring.at(n - 4),
            self.ring.at(n - 3),
            self.ring.at(n - 2),
            self.ring.at(n - 1),
        ];
        let Some(best_cand) = self.ring.best_suffix_match(
            key,
            SuffixMatchBounds {
                min_ml: 8,
                max_check: 24,
                cand_end: n - 1,
                min_avail: min_need,
                total_len: n,
            },
            |i| self.ring.at(i),
        ) else {
            return 0;
        };
        let avail = (n - 1 - best_cand) as usize;
        let out_k = if avail >= 7 && remaining >= 7 {
            7
        } else if avail >= min_need {
            min_need
        } else {
            return 0;
        };
        let write_n = out_k.min(out_drafts.len());
        self.ring.copy_from(best_cand, &mut out_drafts[..write_n])
    }
}

/// Zero-VRAM $O(1)$ 3-gram suffix matcher for chaining free continuation tokens onto a draft burst.
#[derive(Clone, Debug, Default)]
pub struct ChainLookupIndex {
    ring: NgramRingIndex<3>,
}

impl ChainLookupIndex {
    /// Allocates a fresh 16,384-token rolling 3-gram ring index.
    #[must_use]
    pub fn new() -> Self {
        Self {
            ring: NgramRingIndex::new(),
        }
    }

    /// Resets the history and invalidates table slots in $O(1)$.
    pub fn reset(&mut self) {
        self.ring.reset();
    }

    /// Appends one committed token to the rolling ring and indexes its trailing 3-gram.
    pub fn push(&mut self, tok: i32) {
        self.ring.push(tok);
    }

    /// Matches the trailing suffix of `[committed..., draft_tokens...]` against prior committed history.
    pub fn extend_after_draft(
        &self,
        draft_tokens: &[i32],
        out_append: &mut [i32],
        min_match_len: usize,
    ) -> usize {
        if draft_tokens.is_empty() || out_append.is_empty() {
            return 0;
        }
        let count = self.ring.count;
        let min_ml = min_match_len.max(3) as u32;
        let total_len = count.saturating_add(draft_tokens.len() as u32);
        if total_len < min_ml || count < min_ml.saturating_add(1) {
            return 0;
        }
        let seq_at = |idx: u32| {
            if idx < count {
                self.ring.at(idx)
            } else {
                draft_tokens[(idx - count) as usize]
            }
        };
        let key = [
            seq_at(total_len - 3),
            seq_at(total_len - 2),
            seq_at(total_len - 1),
        ];
        let Some(best_cand) = self.ring.best_suffix_match(
            key,
            SuffixMatchBounds {
                min_ml,
                max_check: 16,
                cand_end: count,
                min_avail: 0,
                total_len,
            },
            seq_at,
        ) else {
            return 0;
        };
        let out_n = out_append.len().min((count - best_cand) as usize);
        self.ring.copy_from(best_cand, &mut out_append[..out_n])
    }
}

/// Numerically stable softmax probability of `chosen_idx` over a top-K score slice.
#[must_use]
pub fn topk_softmax_prob(scores: &[f32], chosen_idx: usize) -> f32 {
    let Some(&chosen) = scores.get(chosen_idx) else {
        return 0.0;
    };
    let max_v = scores.iter().copied().fold(scores[0], f32::max);
    let denom: f32 = scores.iter().map(|&s| (s - max_v).exp()).sum();
    if denom.is_finite() && denom > 0.0 {
        (chosen - max_v).exp() / denom
    } else {
        0.0
    }
}

/// Truncates a draft burst at the first position `t >= min_k` where cumulative probability `< draft_conf`.
///
/// ```
/// use xedeek_engine::policy::truncate_draft_by_confidence;
///
/// let probs = [0.90f32, 0.80, 0.05, 0.95, 0.95];
/// assert_eq!(truncate_draft_by_confidence(&probs, 0.10, 1), 2);
/// assert_eq!(truncate_draft_by_confidence(&probs, 0.0, 1), 5);
/// ```
#[must_use]
pub fn truncate_draft_by_confidence(step_probs: &[f32], draft_conf: f32, min_k: usize) -> usize {
    if step_probs.is_empty() || draft_conf <= 0.0 {
        return step_probs.len();
    }
    let keep_min = min_k.clamp(1, step_probs.len());
    let mut cum_prob = 1.0f32;
    for (t, &p) in step_probs.iter().enumerate() {
        cum_prob *= p.clamp(0.0, 1.0);
        if t >= keep_min && cum_prob < draft_conf {
            return t;
        }
    }
    step_probs.len()
}

/// Circular (ring) context KV layout for DFlash2.
///
/// ```
/// use xedeek_engine::policy::DFlash2RingKvLayout;
///
/// let ring = DFlash2RingKvLayout::create(262_144, 2048).unwrap();
/// assert_eq!(ring.kv_ring_cap, 2048);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DFlash2RingKvLayout {
    /// Maximum target context length.
    pub max_ctx: usize,
    /// Configured model sliding window (`0` means unbounded).
    pub sliding_window: usize,
    /// Physical ring buffer capacity in token slots.
    pub kv_ring_cap: usize,
}

impl DFlash2RingKvLayout {
    /// Creates a ring KV layout capped at `min(max_ctx, sliding_window, 2048)`.
    pub fn create(max_ctx: usize, sliding_window: u32) -> Result<Self, PolicyError> {
        if max_ctx == 0 {
            return Err(PolicyError::InvalidArgument(
                "DFlash2RingKvLayout requires max_ctx > 0",
            ));
        }
        let win_cap = if sliding_window > 0 {
            (sliding_window as usize).min(2048)
        } else {
            2048
        };
        Ok(Self {
            max_ctx,
            sliding_window: sliding_window as usize,
            kv_ring_cap: max_ctx.min(win_cap),
        })
    }
}

/// 2D factored RoPE cos/sin table reconstructing `pos = hi * 1024 + lo` via angle addition.
#[derive(Clone, Debug)]
pub struct DFlash2FactoredRope {
    /// Number of low-index rows (`min(max_ctx, 1024)`).
    pub lo_rows: usize,
    /// Number of high-index rows (`ceil(max_ctx / 1024)`).
    pub hi_rows: usize,
    /// Half of `head_dim`.
    pub half_dim: usize,
    /// Contiguous `[lo_rows, 2, half_dim]` table.
    pub lo: Vec<f32>,
    /// Contiguous `[hi_rows, 2, half_dim]` table.
    pub hi: Vec<f32>,
}

impl DFlash2FactoredRope {
    const BLOCK: usize = 1024;
    const fn calc_lo_rows(max_ctx: usize) -> usize {
        if max_ctx < Self::BLOCK {
            max_ctx
        } else {
            Self::BLOCK
        }
    }

    /// Number of `f32` elements in `lo`.
    #[must_use]
    pub const fn lo_elems(max_ctx: usize, head_dim: usize) -> usize {
        Self::calc_lo_rows(max_ctx) * head_dim
    }

    /// Number of `f32` elements in `hi`.
    #[must_use]
    pub const fn hi_elems(max_ctx: usize, head_dim: usize) -> usize {
        max_ctx.div_ceil(Self::BLOCK) * head_dim
    }

    /// Builds the 2D factored RoPE table in FP64 and downcasts to FP32.
    pub fn build(max_ctx: usize, rope_theta: f32, head_dim: usize) -> Result<Self, PolicyError> {
        if max_ctx == 0 || head_dim == 0 || !head_dim.is_multiple_of(2) {
            return Err(PolicyError::InvalidArgument(
                "DFlash2FactoredRope::build requires max_ctx > 0 and positive even head_dim",
            ));
        }
        let (lo_rows, hi_rows, half_dim) = (
            Self::calc_lo_rows(max_ctx),
            max_ctx.div_ceil(Self::BLOCK),
            head_dim / 2,
        );
        let inv_freq: Vec<f64> = (0..half_dim)
            .map(|i| 1.0 / f64::from(rope_theta).powf((2.0 * i as f64) / head_dim as f64))
            .collect();
        let fill = |rows: usize, step: f64| {
            let mut tbl = vec![0.0f32; rows * head_dim];
            for r in 0..rows {
                let (pos, base) = ((r as f64) * step, r * head_dim);
                for (i, &freq) in inv_freq.iter().enumerate() {
                    let ang = pos * freq;
                    tbl[base + i] = ang.cos() as f32;
                    tbl[base + half_dim + i] = ang.sin() as f32;
                }
            }
            tbl
        };
        Ok(Self {
            lo_rows,
            hi_rows,
            half_dim,
            lo: fill(lo_rows, 1.0),
            hi: fill(hi_rows, Self::BLOCK as f64),
        })
    }
}

/// Result returned by [`DFlash2PathSelector::select_greedy`].
#[derive(Clone, Debug, Default, PartialEq)]
pub struct DFlash2SelectionResult {
    /// Selected optimal token IDs `[num_steps]`.
    pub token_ids: Vec<i32>,
    /// Chosen candidate column index in `[0..top_k)` per step.
    pub cand_indices: Vec<usize>,
    /// Total path score `sum_t S_t(a_t, b_t)`.
    pub total_score: f32,
}

/// Host-pinned DFlash2 pairwise bilinear path selector (`0 MB` GPU VRAM).
#[derive(Clone, Debug)]
pub struct DFlash2PathSelector<'a> {
    codebook_a: Cow<'a, [u16]>,
    codebook_b: Cow<'a, [u16]>,
    vocab_size: usize,
    rank: usize,
    q_buf: Vec<f32>,
    b_buf: Vec<f32>,
    a_tmp: Vec<f32>,
}

impl<'a> DFlash2PathSelector<'a> {
    /// Creates a selector borrowing or owning FP16 codebooks `[vocab_size, rank]`.
    pub fn new(
        codebook_a: impl Into<Cow<'a, [u16]>>,
        codebook_b: impl Into<Cow<'a, [u16]>>,
        vocab_size: usize,
        rank: usize,
    ) -> Result<Self, PolicyError> {
        let (a, b) = (codebook_a.into(), codebook_b.into());
        let needed = vocab_size
            .checked_mul(rank)
            .ok_or(PolicyError::InvalidArgument("vocab_size * rank overflow"))?;
        if vocab_size == 0 || rank == 0 || a.len() < needed || b.len() < needed {
            return Err(PolicyError::InvalidArgument(
                "DFlash2PathSelector: positive vocab/rank and full codebooks required",
            ));
        }
        Ok(Self {
            codebook_a: a,
            codebook_b: b,
            vocab_size,
            rank,
            q_buf: vec![0.0; DFLASH2_SELECTOR_MAX_TOP_K * rank],
            b_buf: vec![0.0; DFLASH2_SELECTOR_MAX_TOP_K * rank],
            a_tmp: vec![0.0; rank],
        })
    }

    /// Bilinear codebook projection rank.
    #[must_use]
    pub const fn rank(&self) -> usize {
        self.rank
    }

    fn check_token(&self, id: i32, msg: &'static str) -> Result<usize, PolicyError> {
        if id < 0 || (id as usize) >= self.vocab_size {
            Err(PolicyError::OutOfRange(msg))
        } else {
            Ok(id as usize)
        }
    }

    /// Computes conditioned candidate scores `U_t(b) + <A(prev_token_id) * hidden_gate, B(b)>`.
    fn score_conditioned_step(
        &mut self,
        prev_token_id: i32,
        cand_ids: &[i32],
        unary_scores: &[f32],
        hidden_gate: &[f32],
        out_scores: &mut [f32],
    ) -> Result<(), PolicyError> {
        let top_k = cand_ids.len();
        if top_k == 0
            || top_k > DFLASH2_SELECTOR_MAX_TOP_K
            || unary_scores.len() < top_k
            || hidden_gate.len() < self.rank
            || out_scores.len() < top_k
        {
            return Err(PolicyError::InvalidArgument(
                "score_conditioned_step: invalid slice lengths",
            ));
        }
        let prev = self.check_token(prev_token_id, "prev_token_id out of range")?;
        for &id in cand_ids {
            self.check_token(id, "candidate token ID out of range")?;
        }
        decode_fp16_row(
            &self.codebook_a[prev * self.rank..(prev + 1) * self.rank],
            &mut self.a_tmp,
        );
        for (q, (&a, &h)) in self.q_buf[..self.rank]
            .iter_mut()
            .zip(self.a_tmp.iter().zip(hidden_gate))
        {
            *q = a * h;
        }
        for j in 0..top_k {
            let b_row = &mut self.b_buf[..self.rank];
            let c = cand_ids[j] as usize;
            decode_fp16_row(&self.codebook_b[c * self.rank..(c + 1) * self.rank], b_row);
            out_scores[j] = unary_scores[j] + dot_f32(&self.q_buf[..self.rank], b_row);
        }
        Ok(())
    }

    fn validate_selection_inputs(
        &self,
        anchor_token_id: i32,
        cand_ids: &[i32],
        unary_scores: &[f32],
        hidden_gates: &[f32],
        (num_steps, top_k, candidate_limit): (usize, usize, usize),
    ) -> Result<(), PolicyError> {
        if num_steps == 0
            || num_steps > DFLASH2_SELECTOR_MAX_STEPS
            || top_k == 0
            || top_k > DFLASH2_SELECTOR_MAX_TOP_K
        {
            return Err(PolicyError::InvalidArgument(
                "DFlash2PathSelector: invalid num_steps or top_k",
            ));
        }
        let total_cands = num_steps * top_k;
        if cand_ids.len() < total_cands
            || unary_scores.len() < total_cands
            || hidden_gates.len() < num_steps * self.rank
        {
            return Err(PolicyError::InvalidArgument(
                "DFlash2PathSelector: input slice shorter than num_steps * top_k/rank",
            ));
        }
        self.check_token(anchor_token_id, "anchor_token_id out of range")?;
        for &id in &cand_ids[..total_cands] {
            self.check_token(id, "candidate token ID out of range")?;
        }
        if candidate_limit == 0 {
            return Err(PolicyError::InvalidArgument(
                "DFlash2PathSelector: candidate_limit must be positive",
            ));
        }
        Ok(())
    }

    /// Fast $O(\text{num\_steps} \cdot \text{top\_k} \cdot \text{rank})$ greedy path selector.
    #[expect(
        clippy::too_many_arguments,
        reason = "public hot-path selector API matching engine caller slices"
    )]
    pub fn select_greedy(
        &mut self,
        anchor_token_id: i32,
        cand_ids: &[i32],
        unary_scores: &[f32],
        hidden_gates: &[f32],
        num_steps: usize,
        top_k: usize,
        candidate_limit: usize,
        mut out_step_probs: Option<&mut [f32]>,
    ) -> Result<DFlash2SelectionResult, PolicyError> {
        self.validate_selection_inputs(
            anchor_token_id,
            cand_ids,
            unary_scores,
            hidden_gates,
            (num_steps, top_k, candidate_limit),
        )?;
        let n_cands = top_k.min(candidate_limit);
        let (mut token_ids, mut cand_indices) =
            (Vec::with_capacity(num_steps), Vec::with_capacity(num_steps));
        let (mut total_score, mut prev_tok, mut step_scores) = (
            0.0f32,
            anchor_token_id,
            [0.0f32; DFLASH2_SELECTOR_MAX_TOP_K],
        );
        for t in 0..num_steps {
            let (curr_ids, u_t) = (&cand_ids[t * top_k..], &unary_scores[t * top_k..]);
            self.score_conditioned_step(
                prev_tok,
                &curr_ids[..n_cands],
                &u_t[..n_cands],
                &hidden_gates[t * self.rank..(t + 1) * self.rank],
                &mut step_scores[..n_cands],
            )?;
            let (best_j, best_score) = argmax_score(&step_scores[..n_cands]);
            cand_indices.push(best_j);
            token_ids.push(curr_ids[best_j]);
            if let Some(probs) = out_step_probs.as_deref_mut().filter(|p| t < p.len()) {
                probs[t] = topk_softmax_prob(&step_scores[..n_cands], best_j);
            }
            total_score += best_score;
            prev_tok = curr_ids[best_j];
        }
        Ok(DFlash2SelectionResult {
            token_ids,
            cand_indices,
            total_score,
        })
    }
}

fn argmax_score(scores: &[f32]) -> (usize, f32) {
    let (mut best_j, mut best_score) = (0usize, f32::NEG_INFINITY);
    for (j, &s) in scores.iter().enumerate() {
        if s > best_score {
            (best_j, best_score) = (j, s);
        }
    }
    (best_j, best_score)
}

#[inline]
fn decode_fp16_row(src: &[u16], dst: &mut [f32]) {
    for (d, &bits) in dst.iter_mut().zip(src) {
        *d = f16::from_bits(bits).to_f32();
    }
}

#[inline]
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let (mut s, (ac, ar), (bc, br)) = ([0.0f32; 4], a.as_chunks::<4>(), b.as_chunks::<4>());
    for (x, y) in ac.iter().zip(bc) {
        for i in 0..4 {
            s[i] += x[i] * y[i];
        }
    }
    ((s[0] + s[1]) + (s[2] + s[3])) + ar.iter().zip(br).map(|(&x, &y)| x * y).sum::<f32>()
}

/// Abstract top-K draft sampler seam decoupling `xedeek-engine::policy` from `xedeek-runtime::sampler`.
pub trait DraftStepSampler {
    /// Builds a normalized [`DraftDist`] from top-K scores and IDs without advancing RNG.
    fn build_draft_dist_from_topk(
        &mut self,
        topk_vals: &[f32],
        topk_ids: &[i32],
        recent_tokens: &[i32],
    ) -> DraftDist;
    /// Draws one token ID from `dist`.
    fn sample_from_draft_dist(&mut self, dist: &DraftDist) -> i32;
}

/// Computes the adaptive survival pruning cutoff from the controller's hot marginal verify slope.
#[must_use]
pub fn dflash2_survival_cutoff(
    controller: &AdaptiveKController,
    observed_k: usize,
    draft_conf: f32,
) -> f32 {
    let raw_slope = controller.rls_slope_ms();
    if draft_conf <= 0.0 || !raw_slope.is_finite() || raw_slope <= 0.0 {
        return draft_conf;
    }
    let slope = raw_slope.min(MAX_SURVIVAL_SLOPE_MS);
    let intercept =
        controller.bucket_median_verify_ms(observed_k) - slope * (observed_k + 1) as f64;
    if !intercept.is_finite() || intercept <= 0.0 {
        return draft_conf;
    }
    let cutoff = slope * controller.expected_emitted(observed_k)
        / controller.bucket_median_round_ms(observed_k);
    if !cutoff.is_finite() {
        return draft_conf;
    }
    let upper = if draft_conf <= 0.10 {
        LOW_CONF_SURVIVAL_CAP
    } else {
        1.0
    };
    cutoff.clamp(f64::from(draft_conf), upper) as f32
}

/// Unary softmax probability `u_prob(token_id)` within a top-K candidate row.
#[must_use]
pub fn topk_token_unary_prob(unary_scores: &[f32], cand_ids: &[i32], token_id: i32) -> f32 {
    let n = unary_scores.len().min(cand_ids.len());
    cand_ids[..n]
        .iter()
        .position(|&id| id == token_id)
        .map_or(0.0, |j| topk_softmax_prob(&unary_scores[..n], j))
}

/// Pre-sampling step-`t` distribution concentration `E_{X_t ~ q_t}[u_prob(X_t)]`.
#[must_use]
pub fn dflash2_step_concentration(
    unary_scores: &[f32],
    cand_ids: &[i32],
    step_dist: &DraftDist,
) -> f32 {
    let n = unary_scores
        .len()
        .min(cand_ids.len())
        .min(DFLASH2_SELECTOR_MAX_TOP_K);
    if n == 0 || step_dist.count == 0 {
        return 0.0;
    }
    let max_u = unary_scores[..n]
        .iter()
        .copied()
        .fold(unary_scores[0], f32::max);
    let (mut u_probs, mut denom) = ([0.0f32; DFLASH2_SELECTOR_MAX_TOP_K], 0.0f32);
    for (dst, &u) in u_probs[..n].iter_mut().zip(&unary_scores[..n]) {
        *dst = (u - max_u).exp();
        denom += *dst;
    }
    if !denom.is_finite() || denom <= 0.0 {
        return 0.0;
    }
    let inv_denom = 1.0 / denom;
    let m_cnt = step_dist.count.min(DraftDist::MAX_ENTRIES);
    let expected_u: f64 = step_dist.ids[..m_cnt]
        .iter()
        .zip(&step_dist.probs[..m_cnt])
        .filter_map(|(&id, &q)| {
            cand_ids[..n]
                .iter()
                .position(|&c| c == id)
                .map(|j| q * f64::from(u_probs[j] * inv_denom))
        })
        .sum();
    expected_u.clamp(0.0, 1.0) as f32
}

/// Sequentially samples up to `max_steps` stochastic draft tokens with bilinear conditioning and survival pruning.
#[expect(
    clippy::too_many_arguments,
    reason = "public hot-path engine API taking preallocated scratch/output slices"
)]
pub fn sample_dflash2_stochastic_draft<S: DraftStepSampler>(
    sampler: &mut S,
    mut selector: Option<&mut DFlash2PathSelector<'_>>,
    anchor_token: i32,
    topk_unary_vals: &[f32],
    topk_ids: &[i32],
    selector_gates: Option<&[f32]>,
    max_steps: usize,
    top_k: usize,
    survival_cutoff: f32,
    draft_recent_tokens: &mut Vec<i32>,
    track_recent_tokens: bool,
    out_draft_tokens: &mut [i32],
    out_draft_dists: &mut [DraftDist],
    min_k: usize,
) -> usize {
    if max_steps == 0
        || top_k == 0
        || topk_unary_vals.len() < max_steps * top_k
        || topk_ids.len() < max_steps * top_k
        || out_draft_tokens.len() < max_steps
        || out_draft_dists.len() < max_steps
    {
        return 0;
    }
    let keep_min = min_k.clamp(1, max_steps);
    let (mut cond_scores, mut prev_tok, mut prefix_survival) =
        ([0.0f32; DFLASH2_SELECTOR_MAX_TOP_K], anchor_token, 1.0f32);
    for t in 0..max_steps {
        let u_row = &topk_unary_vals[t * top_k..(t + 1) * top_k];
        let id_row = &topk_ids[t * top_k..(t + 1) * top_k];
        let use_cond = match (selector.as_deref_mut(), selector_gates) {
            (Some(sel), Some(gates)) if top_k <= DFLASH2_SELECTOR_MAX_TOP_K => {
                let rank = sel.rank();
                gates.len() >= (t + 1) * rank
                    && sel
                        .score_conditioned_step(
                            prev_tok,
                            id_row,
                            u_row,
                            &gates[t * rank..(t + 1) * rank],
                            &mut cond_scores[..top_k],
                        )
                        .is_ok()
            }
            _ => false,
        };
        let score_row = if use_cond {
            &cond_scores[..top_k]
        } else {
            u_row
        };
        let dist_t = sampler.build_draft_dist_from_topk(score_row, id_row, draft_recent_tokens);
        if t >= keep_min
            && survival_cutoff > 0.0
            && prefix_survival * dflash2_step_concentration(score_row, id_row, &dist_t)
                < survival_cutoff
        {
            out_draft_dists[t] = dist_t;
            return t;
        }
        let d_tok = sampler.sample_from_draft_dist(&dist_t);
        out_draft_dists[t] = dist_t;
        out_draft_tokens[t] = d_tok;
        if track_recent_tokens {
            draft_recent_tokens.push(d_tok);
        }
        if survival_cutoff > 0.0 {
            prefix_survival *= topk_token_unary_prob(score_row, id_row, d_tok).clamp(0.0, 1.0);
        }
        prev_tok = d_tok;
    }
    max_steps
}
