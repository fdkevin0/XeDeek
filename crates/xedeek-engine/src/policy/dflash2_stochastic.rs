//! Stochastic DFlash2 drafting with strictly `F_{t-1}`-measurable RLS survival pruning.

use crate::policy::adaptive_k::AdaptiveKController;
use crate::policy::dflash2_draft_policy::topk_softmax_prob;
use crate::policy::dflash2_selector::{DFlash2PathSelector, DFLASH2_SELECTOR_MAX_TOP_K};

/// Normalized draft distribution emitted per step (mirrors `xedeek_runtime::sampler::DraftDist`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct DraftDistribution {
    /// Active entries in `ids` and `probs` (`<= MAX_ENTRIES`).
    pub count: usize,
    /// Candidate token IDs.
    pub ids: [i32; Self::MAX_ENTRIES],
    /// Normalized probabilities corresponding to `ids`.
    pub probs: [f64; Self::MAX_ENTRIES],
}

impl Default for DraftDistribution {
    fn default() -> Self {
        Self {
            count: 0,
            ids: [0; Self::MAX_ENTRIES],
            probs: [0.0; Self::MAX_ENTRIES],
        }
    }
}

impl DraftDistribution {
    /// Maximum supported entries in a draft proposal distribution (`64`).
    pub const MAX_ENTRIES: usize = 64;

    /// Constructs a degenerate point-mass distribution placing probability `1.0` on `token_id`.
    #[must_use]
    pub fn point_mass(token_id: i32) -> Self {
        let mut d = Self {
            count: 1,
            ..Self::default()
        };
        d.ids[0] = token_id;
        d.probs[0] = 1.0;
        d
    }

    /// Returns the stored probability for `token_id`, or `0.0` if absent.
    #[must_use]
    pub fn prob_of(&self, token_id: i32) -> f64 {
        self.ids[..self.count.min(Self::MAX_ENTRIES)]
            .iter()
            .position(|&id| id == token_id)
            .map_or(0.0, |i| self.probs[i])
    }
}

/// Abstract top-K draft sampler seam decoupling `xedeek-engine::policy` from `xedeek-runtime::sampler`.
pub trait DraftStepSampler {
    /// Builds a normalized [`DraftDistribution`] from top-K scores and IDs without advancing RNG.
    fn build_draft_dist_from_topk(
        &mut self,
        topk_vals: &[f32],
        topk_ids: &[i32],
        recent_tokens: &[i32],
    ) -> DraftDistribution;

    /// Draws one token ID from `dist`.
    fn sample_from_draft_dist(&mut self, dist: &DraftDistribution) -> i32;
}

/// Maximum marginal verify slope (ms/tok) trusted by [`dflash2_survival_cutoff`],
/// preventing cold-MoE / paging jitter in `rls_slope_ms` from over-pruning draft tokens.
pub const MAX_SURVIVAL_SLOPE_MS: f64 = 3.0;
/// Maximum survival cutoff when `draft_conf <= 0.10`, keeping confident `k=5..7`
/// bursts alive when the draft pass has already paid `B=8` cost.
pub const LOW_CONF_SURVIVAL_CAP: f64 = 0.15;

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
    step_dist: &DraftDistribution,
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
    let mut u_probs = [0.0f32; DFLASH2_SELECTOR_MAX_TOP_K];
    let mut denom = 0.0f32;
    for (dst, &u) in u_probs[..n].iter_mut().zip(&unary_scores[..n]) {
        *dst = (u - max_u).exp();
        denom += *dst;
    }
    if !denom.is_finite() || denom <= 0.0 {
        return 0.0;
    }
    let inv_denom = 1.0 / denom;
    let m_cnt = step_dist.count.min(DraftDistribution::MAX_ENTRIES);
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

/// Sequentially samples up to `max_steps` stochastic draft tokens with bilinear
/// transition conditioning and strictly `F_{t-1}`-measurable survival pruning.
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
    out_draft_dists: &mut [DraftDistribution],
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
    let mut cond_scores = [0.0f32; DFLASH2_SELECTOR_MAX_TOP_K];
    let (mut prev_tok, mut prefix_survival) = (anchor_token, 1.0f32);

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
