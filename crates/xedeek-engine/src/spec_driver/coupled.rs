//! Lossless coupled draft / Gumbel-Max stochastic speculative sampling (`temperature > 0`).
//!
//! Shares a deterministic counter-based Philox-4x32-10 RNG stream indexed by `(seed, step_pos)`
//! and a bounded [`PenaltyHistoryRing`] with O(1) speculative rollback between draft proposal
//! and target verification:
//! - [`CoupledSamplingMode::GumbelMax`]: draft and target share the exact Gumbel(0, 1) noise
//!   vector `G(seed, step_pos, token_id)`. By the Gumbel-Max / exponential-race theorem, the
//!   emitted token is always `argmax_v (ln p(v) + G_v) ~ p(v)` — **strictly 100% lossless**
//!   with exact trajectory equivalence to target-only Gumbel-Max decode and high acceptance
//!   (`1.0` when `q == p`, `>= WeightedJaccard(p, q)` in general).
//! - [`CoupledSamplingMode::PhiloxLeviathan`]: shares Philox uniforms indexed by `(seed, step_pos)`
//!   with exact Leviathan maximal coupling (`sum_v min(p(v), q(v))`).

use xedeek_runtime::sampler::{DraftDist, SamplingParams, SpecVerifyResult, TokenSampler};

const PHILOX_M0: u32 = 0xD251_1F53;
const PHILOX_M1: u32 = 0xCD9E_8D57;
const PHILOX_W0: u32 = 0x9E37_79B9;
const PHILOX_W1: u32 = 0xBB67_AE85;
const PHILOX_ROUNDS: usize = 10;
const INV_2_POW_53: f64 = 1.0 / ((1u64 << 53) as f64);
const DEFAULT_SEED: u64 = 0x9E37_79B9_7F4A_7C15;

/// Counter-based Philox-4x32-10 deterministic PRNG (Salmon et al. 2011).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Philox4x32 {
    key: [u32; 2],
}

impl Philox4x32 {
    /// Creates a Philox generator keyed by `seed` (mapping `0` to a fixed non-zero default).
    #[must_use]
    pub const fn new(seed: u64) -> Self {
        let s = if seed == 0 { DEFAULT_SEED } else { seed };
        Self {
            key: [s as u32, (s >> 32) as u32],
        }
    }

    /// Evaluates 10 rounds of Philox-4x32 on `counter`.
    #[must_use]
    pub const fn block(self, mut c: [u32; 4]) -> [u32; 4] {
        let mut k = self.key;
        let mut r = 0;
        while r < PHILOX_ROUNDS {
            let p0 = (PHILOX_M0 as u64) * (c[0] as u64);
            let p1 = (PHILOX_M1 as u64) * (c[2] as u64);
            c = [
                ((p1 >> 32) as u32) ^ c[1] ^ k[0],
                p1 as u32,
                ((p0 >> 32) as u32) ^ c[3] ^ k[1],
                p0 as u32,
            ];
            k[0] = k[0].wrapping_add(PHILOX_W0);
            k[1] = k[1].wrapping_add(PHILOX_W1);
            r += 1;
        }
        c
    }

    /// Returns a deterministic 53-bit uniform `f64` strictly in `(0.0, 1.0)` for `(step_pos, stream_id)`.
    #[must_use]
    pub fn uniform_open01(self, step_pos: usize, stream_id: u32) -> f64 {
        let pos_u64 = step_pos as u64;
        let w = self.block([pos_u64 as u32, (pos_u64 >> 32) as u32, stream_id, 0]);
        let u53 = ((u64::from(w[0]) << 21) ^ u64::from(w[1] >> 11)) & ((1u64 << 53) - 1);
        ((u53 as f64) + 0.5) * INV_2_POW_53
    }

    /// Returns deterministic standard Gumbel(0, 1) noise `-ln(-ln(U))` for `(step_pos, token_id)`.
    #[must_use]
    pub fn gumbel(self, step_pos: usize, token_id: i32) -> f64 {
        let u = self.uniform_open01(step_pos, token_id as u32);
        -(-u.ln()).ln()
    }
}

/// Bounded penalty history ring with O(1) speculative `mark()` / `rollback()` so draft proposal
/// and target verification always observe identical repetition/frequency/presence windows.
#[derive(Debug, Clone)]
pub struct PenaltyHistoryRing {
    window: usize,
    tokens: Vec<i32>,
}

impl PenaltyHistoryRing {
    /// Seeds a history ring retaining the trailing `window` tokens of `initial_prompt`.
    #[must_use]
    pub fn new(window: usize, initial_prompt: &[i32]) -> Self {
        let mut tokens = Vec::new();
        if window > 0 && !initial_prompt.is_empty() {
            let start = initial_prompt.len().saturating_sub(window);
            tokens.reserve(window * 2);
            tokens.extend_from_slice(&initial_prompt[start..]);
        }
        Self { window, tokens }
    }

    /// Configured penalty window size (`0` disables penalty history tracking).
    #[must_use]
    pub const fn window(&self) -> usize {
        self.window
    }

    /// Saves a rollback cursor before pushing speculative draft tokens.
    #[must_use]
    pub const fn mark(&self) -> usize {
        self.tokens.len()
    }

    /// Rolls back speculative tokens pushed since `mark`.
    pub fn rollback(&mut self, mark: usize) {
        self.tokens.truncate(mark);
    }

    /// Appends one token (speculative or committed) to the history ring.
    pub fn push(&mut self, tok: i32) {
        if self.window > 0 {
            self.tokens.push(tok);
        }
    }

    /// Compacts committed history outside speculative bursts to keep memory `O(window)`.
    pub fn compact(&mut self) {
        if self.window > 0 && self.tokens.len() > self.window.saturating_mul(4) {
            let drain = self.tokens.len() - self.window;
            self.tokens.drain(..drain);
        }
    }

    /// Returns the active trailing penalty window slice (length `<= window`).
    #[must_use]
    pub fn window_slice(&self) -> &[i32] {
        if self.window == 0 {
            return &[];
        }
        let start = self.tokens.len().saturating_sub(self.window);
        &self.tokens[start..]
    }
}

/// Coupling strategy used by [`CoupledSampler`] when `temperature > 0`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CoupledSamplingMode {
    /// Shared Philox Gumbel-Max noise `argmax_v (ln p(v) + G(seed, pos, v))` on both draft and
    /// target: strictly lossless (`~ p(v)`) with exact trajectory equivalence and zero extra
    /// distribution transfer needed at verification.
    #[default]
    GumbelMax,
    /// Shared Philox uniform streams with exact Leviathan maximal coupling (`sum min(p, q)`).
    PhiloxLeviathan,
}

fn draw_categorical_dist(dist: &DraftDist, u: f64) -> i32 {
    let keep = dist.count.min(DraftDist::MAX_ENTRIES);
    if keep == 0 {
        return 0;
    }
    if keep == 1 {
        return dist.ids[0];
    }
    let mut acc = 0.0f64;
    for i in 0..keep {
        acc += dist.probs[i];
        if u < acc {
            return dist.ids[i];
        }
    }
    dist.ids[keep - 1]
}

fn draw_gumbel_max_dist(rng: Philox4x32, step_pos: usize, dist: &DraftDist) -> i32 {
    let keep = dist.count.min(DraftDist::MAX_ENTRIES);
    if keep == 0 {
        return 0;
    }
    if keep == 1 {
        return dist.ids[0];
    }
    let (mut best_id, mut best_score) = (dist.ids[0], f64::NEG_INFINITY);
    for i in 0..keep {
        let p = dist.probs[i];
        if !p.is_finite() || p <= 0.0 {
            continue;
        }
        let id = dist.ids[i];
        let score = p.ln() + rng.gumbel(step_pos, id);
        if score
            .total_cmp(&best_score)
            .then_with(|| best_id.cmp(&id))
            .is_gt()
        {
            best_score = score;
            best_id = id;
        }
    }
    best_id
}

fn verify_leviathan_philox(
    target: &DraftDist,
    draft_tok: i32,
    draft_dist: &DraftDist,
    rng: Philox4x32,
    step_pos: usize,
) -> SpecVerifyResult {
    let keep = target.count.min(DraftDist::MAX_ENTRIES);
    if keep == 0 {
        return SpecVerifyResult {
            accepted: false,
            token: 0,
        };
    }
    let p_x = target.prob_of(draft_tok);
    let q_x = draft_dist.prob_of(draft_tok);
    if q_x > 0.0 && rng.uniform_open01(step_pos, 1) < (p_x / q_x).min(1.0) {
        return SpecVerifyResult {
            accepted: true,
            token: draft_tok,
        };
    }
    let residual = |id: i32, p: f64| (p - draft_dist.prob_of(id)).max(0.0);
    let z: f64 = target.ids[..keep]
        .iter()
        .zip(&target.probs[..keep])
        .map(|(&id, &p)| residual(id, p))
        .sum();
    if z > 1e-12 {
        let u2 = rng.uniform_open01(step_pos, 2) * z;
        let (mut acc, mut last_pos) = (0.0f64, None);
        for (&id, &p) in target.ids[..keep].iter().zip(&target.probs[..keep]) {
            let r = residual(id, p);
            if r <= 0.0 {
                continue;
            }
            last_pos = Some(id);
            acc += r;
            if u2 < acc {
                return SpecVerifyResult {
                    accepted: false,
                    token: id,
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
    SpecVerifyResult {
        accepted: false,
        token: draw_categorical_dist(target, rng.uniform_open01(step_pos, 3)),
    }
}

/// Deterministic coupled stochastic sampler sharing a [`Philox4x32`] noise stream and
/// [`PenaltyHistoryRing`] between draft proposal and target verification.
#[derive(Debug)]
pub struct CoupledSampler {
    params: SamplingParams,
    mode: CoupledSamplingMode,
    rng: Philox4x32,
    prep: TokenSampler,
    history: PenaltyHistoryRing,
    topk_vals: Vec<f32>,
    topk_ids: Vec<i32>,
}

impl CoupledSampler {
    /// Creates a new coupled sampler initialized with `initial_prompt`'s trailing penalty window.
    #[must_use]
    pub fn new(params: SamplingParams, mode: CoupledSamplingMode, initial_prompt: &[i32]) -> Self {
        let rng = Philox4x32::new(params.seed);
        let history = PenaltyHistoryRing::new(params.penalty_window, initial_prompt);
        let prep = TokenSampler::new(params.clone());
        Self {
            params,
            mode,
            rng,
            prep,
            history,
            topk_vals: Vec::with_capacity(DraftDist::MAX_ENTRIES),
            topk_ids: Vec::with_capacity(DraftDist::MAX_ENTRIES),
        }
    }

    /// Configured sampling parameters.
    #[must_use]
    pub const fn params(&self) -> &SamplingParams {
        &self.params
    }

    /// Active coupling mode.
    #[must_use]
    pub const fn mode(&self) -> CoupledSamplingMode {
        self.mode
    }

    /// Saves a rollback cursor on the shared [`PenaltyHistoryRing`] before drafting a burst.
    #[must_use]
    pub const fn history_mark(&self) -> usize {
        self.history.mark()
    }

    /// Rolls back speculative draft tokens from the shared [`PenaltyHistoryRing`].
    pub fn rollback_history(&mut self, mark: usize) {
        self.history.rollback(mark);
    }

    /// Appends a committed token to the shared [`PenaltyHistoryRing`].
    pub fn push_history(&mut self, tok: i32) {
        self.history.push(tok);
    }

    /// Compacts committed history outside speculative bursts.
    pub fn compact_history(&mut self) {
        self.history.compact();
    }

    /// Returns the current active penalty window slice.
    #[must_use]
    pub fn history_window(&self) -> &[i32] {
        self.history.window_slice()
    }

    fn build_dist(&mut self, topk_vals: &[f32], topk_ids: &[i32]) -> DraftDist {
        self.prep
            .build_draft_dist_from_topk(topk_vals, topk_ids, self.history.window_slice())
    }

    fn draw_from_dist(&self, step_pos: usize, dist: &DraftDist) -> i32 {
        match self.mode {
            CoupledSamplingMode::GumbelMax => draw_gumbel_max_dist(self.rng, step_pos, dist),
            CoupledSamplingMode::PhiloxLeviathan => {
                draw_categorical_dist(dist, self.rng.uniform_open01(step_pos, 0))
            }
        }
    }

    /// Proposes one draft token at `step_pos` from top-K draft logits using the shared Philox
    /// noise stream and [`PenaltyHistoryRing`], returning `(draft_tok, draft_dist)` and pushing
    /// `draft_tok` into the speculative history ring.
    pub fn draft_from_topk(
        &mut self,
        step_pos: usize,
        topk_vals: &[f32],
        topk_ids: &[i32],
    ) -> (i32, DraftDist) {
        let dist = self.build_dist(topk_vals, topk_ids);
        let tok = self.draw_from_dist(step_pos, &dist);
        self.history.push(tok);
        (tok, dist)
    }

    /// Verifies `draft_tok` at `step_pos` against target top-K logits using the exact same
    /// Philox stream and [`PenaltyHistoryRing`], committing the emitted token to history.
    pub fn verify_from_topk(
        &mut self,
        step_pos: usize,
        topk_vals: &[f32],
        topk_ids: &[i32],
        draft_tok: i32,
        draft_dist: &DraftDist,
    ) -> SpecVerifyResult {
        let target = self.build_dist(topk_vals, topk_ids);
        let res = if self.params.is_greedy_temperature() || target.count <= 1 {
            let best = target.ids[0];
            SpecVerifyResult {
                accepted: best == draft_tok,
                token: best,
            }
        } else {
            match self.mode {
                CoupledSamplingMode::GumbelMax => {
                    let target_tok = draw_gumbel_max_dist(self.rng, step_pos, &target);
                    SpecVerifyResult {
                        accepted: target_tok == draft_tok,
                        token: target_tok,
                    }
                }
                CoupledSamplingMode::PhiloxLeviathan => {
                    verify_leviathan_philox(&target, draft_tok, draft_dist, self.rng, step_pos)
                }
            }
        };
        self.history.push(res.token);
        res
    }

    /// Samples a bonus or target-only token at `step_pos` from top-K logits and commits it to history.
    pub fn sample_from_topk(
        &mut self,
        step_pos: usize,
        topk_vals: &[f32],
        topk_ids: &[i32],
    ) -> i32 {
        let dist = self.build_dist(topk_vals, topk_ids);
        let tok = self.draw_from_dist(step_pos, &dist);
        self.history.push(tok);
        tok
    }

    /// Samples a single token at `step_pos` from full-vocabulary `logits` over the top-64
    /// candidates using the exact same Philox stream and penalty ring, committing it to history.
    pub fn sample_full_logits(&mut self, step_pos: usize, logits: &mut [f32]) -> i32 {
        if logits.is_empty() {
            return 0;
        }
        let k = logits.len().min(DraftDist::MAX_ENTRIES);
        let mut pairs: Vec<(i32, f32)> = logits
            .iter()
            .enumerate()
            .map(|(i, &v)| (i as i32, v))
            .collect();
        let cmp = |a: &(i32, f32), b: &(i32, f32)| {
            a.1.is_nan()
                .cmp(&b.1.is_nan())
                .then_with(|| b.1.total_cmp(&a.1))
                .then_with(|| a.0.cmp(&b.0))
        };
        if pairs.len() > k {
            pairs.select_nth_unstable_by(k - 1, cmp);
            pairs.truncate(k);
        }
        pairs.sort_unstable_by(cmp);
        self.topk_ids.clear();
        self.topk_vals.clear();
        for (id, val) in pairs {
            self.topk_ids.push(id);
            self.topk_vals.push(val);
        }
        let dist = self.prep.build_draft_dist_from_topk(
            &self.topk_vals,
            &self.topk_ids,
            self.history.window_slice(),
        );
        let tok = self.draw_from_dist(step_pos, &dist);
        self.history.push(tok);
        tok
    }
}
