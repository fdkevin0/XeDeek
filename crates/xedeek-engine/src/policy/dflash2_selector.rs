//! DFlash2 pairwise bilinear path selector (greedy conditioned scoring).

use crate::policy::dflash2_draft_policy::topk_softmax_prob;
use crate::policy::error::PolicyError;
use half::f16;
use std::borrow::Cow;

/// Maximum supported top-K candidates per step.
pub const DFLASH2_SELECTOR_MAX_TOP_K: usize = 32;
/// Maximum supported draft block steps.
pub const DFLASH2_SELECTOR_MAX_STEPS: usize = 16;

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
        let a = codebook_a.into();
        let b = codebook_b.into();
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

    /// Configured vocabulary size.
    #[must_use]
    pub const fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    /// Bilinear codebook projection rank.
    #[must_use]
    pub const fn rank(&self) -> usize {
        self.rank
    }

    /// Computes conditioned candidate scores `U_t(b) + <A(prev_token_id) * hidden_gate, B(b)>`.
    pub fn score_conditioned_step(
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
        if prev_token_id < 0 || (prev_token_id as usize) >= self.vocab_size {
            return Err(PolicyError::OutOfRange("prev_token_id out of range"));
        }
        for &id in cand_ids {
            if id < 0 || (id as usize) >= self.vocab_size {
                return Err(PolicyError::OutOfRange("candidate token ID out of range"));
            }
        }

        decode_fp16_row(
            &self.codebook_a[row_range(prev_token_id as usize, self.rank)],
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
            decode_fp16_row(
                &self.codebook_b[row_range(cand_ids[j] as usize, self.rank)],
                b_row,
            );
            out_scores[j] = unary_scores[j] + dot_f32(&self.q_buf[..self.rank], b_row);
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
        self.validate_inputs(
            anchor_token_id,
            cand_ids,
            unary_scores,
            hidden_gates,
            num_steps,
            top_k,
        )?;
        if candidate_limit == 0 {
            return Err(PolicyError::InvalidArgument(
                "DFlash2PathSelector: candidate_limit must be positive",
            ));
        }
        let num_candidates = top_k.min(candidate_limit);
        let mut token_ids = Vec::with_capacity(num_steps);
        let mut cand_indices = Vec::with_capacity(num_steps);
        let mut total_score = 0.0f32;
        let mut step_scores = [0.0f32; DFLASH2_SELECTOR_MAX_TOP_K];

        let mut prev_tok = anchor_token_id;
        for t in 0..num_steps {
            let curr_ids = &cand_ids[t * top_k..(t + 1) * top_k];
            let u_t = &unary_scores[t * top_k..(t + 1) * top_k];
            let h_t = &hidden_gates[t * self.rank..(t + 1) * self.rank];

            self.score_conditioned_step(
                prev_tok,
                &curr_ids[..num_candidates],
                &u_t[..num_candidates],
                h_t,
                &mut step_scores[..num_candidates],
            )?;

            let mut best_score = f32::NEG_INFINITY;
            let mut best_j = 0usize;
            for (j, &s) in step_scores[..num_candidates].iter().enumerate() {
                if s > best_score {
                    best_score = s;
                    best_j = j;
                }
            }
            cand_indices.push(best_j);
            token_ids.push(curr_ids[best_j]);
            if let Some(probs) = out_step_probs.as_deref_mut() {
                if t < probs.len() {
                    probs[t] = topk_softmax_prob(&step_scores[..num_candidates], best_j);
                }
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

    fn validate_inputs(
        &self,
        anchor_token_id: i32,
        cand_ids: &[i32],
        unary_scores: &[f32],
        hidden_gates: &[f32],
        num_steps: usize,
        top_k: usize,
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
        if anchor_token_id < 0 || (anchor_token_id as usize) >= self.vocab_size {
            return Err(PolicyError::OutOfRange("anchor_token_id out of range"));
        }
        for &id in &cand_ids[..total_cands] {
            if id < 0 || (id as usize) >= self.vocab_size {
                return Err(PolicyError::OutOfRange("candidate token ID out of range"));
            }
        }
        Ok(())
    }
}

#[inline]
const fn row_range(token_id: usize, rank: usize) -> core::ops::Range<usize> {
    let start = token_id * rank;
    start..start + rank
}

#[inline]
fn decode_fp16_row(src: &[u16], dst: &mut [f32]) {
    for (d, &bits) in dst.iter_mut().zip(src) {
        *d = f16::from_bits(bits).to_f32();
    }
}

#[inline]
fn dot_f32(a: &[f32], b: &[f32]) -> f32 {
    let mut s0 = 0.0f32;
    let mut s1 = 0.0f32;
    let mut s2 = 0.0f32;
    let mut s3 = 0.0f32;
    let (a_chunks, a_rem) = a.as_chunks::<4>();
    let (b_chunks, b_rem) = b.as_chunks::<4>();
    for (ac, bc) in a_chunks.iter().zip(b_chunks) {
        s0 += ac[0] * bc[0];
        s1 += ac[1] * bc[1];
        s2 += ac[2] * bc[2];
        s3 += ac[3] * bc[3];
    }
    let mut sum = (s0 + s1) + (s2 + s3);
    for (&x, &y) in a_rem.iter().zip(b_rem) {
        sum += x * y;
    }
    sum
}
