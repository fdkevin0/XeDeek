//! Hybrid VRAM <-> DDR5 MoE expert residency tracking and layer water-filling.

use xedeek_core::ModelConfig;

use crate::policy::PolicyError;

/// Sentinel value padding unused entries in `[num_layers * top_k]` sketches.
pub const INVALID_SKETCH_EXPERT: u16 = 0xffff;
/// Maximum representable routed experts (`INVALID_SKETCH_EXPERT` is reserved as sentinel).
const MAX_REPRESENTABLE_EXPERTS: u32 = INVALID_SKETCH_EXPERT as u32;
/// Lifetime hit-count halving window in tokens (`32K`).
pub const DISK_HALVE_TOKENS: u64 = 32_768;
/// Number of tokens aggregated per prefill deduplication block.
pub const PREFILL_BLOCK_TOKENS: u32 = 4;
/// Number of 4-token blocks tracked in the trailing prefill window (`4,096` tokens).
pub const PREFILL_WINDOW_BLOCKS: u32 = 1024;
/// Maximum experts retained per layer in a persisted prefix sketch.
pub const MAX_SKETCH_EXPERTS: usize = 32;
/// Minimum adaptive swaps emitted per layer by `plan_prompt_hot_fill` on warm startups.
pub const MIN_PROMPT_FILL_SWAPS: usize = 8;
/// Minimum per-layer prompt hot-fill swap cap during cold start (unpersisted heuristic seed).
pub const COLD_START_PROMPT_FILL_MIN_SWAPS: usize = 24;
/// Recent decode hit rate below which EPLB scales up to [`COLD_START_DEEP_ROUND_SWAPS`].
pub const COLD_START_DEEP_HIT_THRESHOLD: f64 = 0.55;
/// Recent decode hit rate below which EPLB scales up to [`COLD_START_WARM_ROUND_SWAPS`].
pub const COLD_START_WARM_HIT_THRESHOLD: f64 = 0.65;
/// Global per-round EPLB swap burst cap when recent decode hit rate is `< 55%`.
pub const COLD_START_DEEP_ROUND_SWAPS: u32 = 8;
/// Global per-round EPLB swap burst cap when recent decode hit rate is in `[55%, 65%)`.
pub const COLD_START_WARM_ROUND_SWAPS: u32 = 4;

const fn cmin(a: usize, b: usize) -> usize {
    if a < b {
        a
    } else {
        b
    }
}
const fn cmax(a: usize, b: usize) -> usize {
    if a > b {
        a
    } else {
        b
    }
}

/// Computes `min(lcap / 2, (prompt_tokens / 128).max(8))`, bounded by `lcap`.
#[must_use]
pub const fn adaptive_prompt_fill_swaps(lcap: usize, prompt_tokens: usize) -> usize {
    cmin(lcap / 2, cmax(prompt_tokens / 128, MIN_PROMPT_FILL_SWAPS))
}

/// Computes per-layer prompt hot-fill swap budget, expanding to `min(lcap / 2, 24)` during cold start.
#[must_use]
pub const fn prompt_fill_swap_budget(
    lcap: usize,
    prompt_tokens: usize,
    is_cold_start: bool,
) -> usize {
    let base = adaptive_prompt_fill_swaps(lcap, prompt_tokens);
    if is_cold_start {
        cmax(base, cmin(lcap / 2, COLD_START_PROMPT_FILL_MIN_SWAPS))
    } else {
        base
    }
}

/// Configuration for [`ExpertResidencyTracker`].
#[derive(Clone, Debug)]
pub struct ExpertResidencyConfig {
    /// Number of MoE layers (default `48`).
    pub num_layers: u32,
    /// Number of routed experts per layer (default `128`).
    pub num_experts: u32,
    /// Default hot VRAM slot capacity per layer (default `96`).
    pub hot_capacity: u32,
    /// Optional per-layer hot VRAM slot capacities (`[num_layers]`).
    pub per_layer_hot_capacity: Vec<u32>,
    /// Decode steps between TinyLFU frequency halvings (default `384`).
    pub halve_interval: u32,
    /// Minimum decode steps between per-layer rebalance evaluations (default `6`).
    pub rebalance_interval: u32,
    /// Steps an evicted or promoted expert stays pinned against reverse swaps (default `16`).
    pub cooldown_steps: u64,
    /// Maximum swaps emitted per `plan_rebalance` call (default `2`).
    pub max_swaps_per_rebalance: usize,
    /// Multiplicative TinyLFU hysteresis ratio (`>= 1.0`, default `1.5`).
    /// A candidate must beat the resident and reach at least
    /// `ceil(hysteresis_ratio * resident_hits) + min_freq_margin` hits.
    /// Cold-seeded prefill windows use a separate fill threshold for unused slots.
    pub hysteresis_ratio: f32,
    /// Additive minimum frequency margin for TinyLFU promotions (default `5`).
    pub min_freq_margin: u32,
}

impl Default for ExpertResidencyConfig {
    fn default() -> Self {
        Self {
            num_layers: 48,
            num_experts: 128,
            hot_capacity: 96,
            per_layer_hot_capacity: Vec::new(),
            halve_interval: 384,
            rebalance_interval: 6,
            cooldown_steps: 16,
            max_swaps_per_rebalance: 2,
            hysteresis_ratio: 1.5,
            min_freq_margin: 5,
        }
    }
}

/// Planned or committed promotion/eviction pair for a single VRAM slot.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SwapDecision {
    /// Target MoE layer index.
    pub layer_idx: u32,
    /// Cold DDR5 expert moving into VRAM.
    pub promote_expert: u32,
    /// Hot VRAM expert moving to DDR5.
    pub evict_expert: u32,
    /// Reassigned VRAM slot index in `[0, hot_capacity)`.
    pub vram_slot: i16,
    /// Promotion score at decision time.
    pub promote_freq: u16,
    /// Eviction score at decision time.
    pub evict_freq: u16,
}

/// Per-layer routing hit and promotion counters.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct LayerResidencyStats {
    /// Total routed expert visits (`prefill + decode`).
    pub total_routed: u64,
    /// Total visits served from hot VRAM.
    pub vram_hits: u64,
    /// Total visits falling back to CPU DDR5.
    pub cpu_misses: u64,
    /// Swaps committed during prefill warm-up.
    pub prefill_promotions: u64,
    /// Swaps committed during decode.
    pub decode_promotions: u64,
    /// Decode visits.
    pub decode_routed: u64,
    /// Decode VRAM hits.
    pub decode_vram_hits: u64,
    /// Prefill visits.
    pub prefill_routed: u64,
    /// Prefill VRAM hits.
    pub prefill_vram_hits: u64,
    /// Count of previously-promoted hot VRAM slots later evicted.
    pub evicted_promoted_count: u64,
    /// Sum of hot VRAM hits earned by previously-promoted slots before eviction.
    pub evicted_promoted_hits_sum: u64,
}

impl LayerResidencyStats {
    /// Overall VRAM hit rate in `[0.0, 1.0]`.
    #[must_use]
    pub fn hit_rate(&self) -> f64 {
        if self.total_routed > 0 {
            (self.vram_hits as f64) / (self.total_routed as f64)
        } else {
            0.0
        }
    }
}

#[derive(Clone, Copy, Debug)]
struct Candidate {
    expert_id: u32,
    freq: u16,
    tie_hits: u32,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum SwapMode {
    TinyLfu { respect_cooldown: bool },
    PrefillWindow,
    Sketch,
}

impl SwapMode {
    const fn for_prompt_hot_fill(st: &LayerState, from_sketch: bool) -> Self {
        if from_sketch {
            Self::Sketch
        } else if st.prefill_window_blocks > 0 {
            Self::PrefillWindow
        } else {
            Self::TinyLfu {
                respect_cooldown: false,
            }
        }
    }
}

#[derive(Clone, Debug)]
struct LayerState {
    hot_capacity: u32,
    freq: Vec<u16>,
    cooldown_until: Vec<u64>,
    slot_table: Vec<i16>,
    slot_owner: Vec<u32>,
    slot_in_flight: Vec<u8>,
    slot_hits_since_promo: Vec<u32>,
    slot_was_promoted: Vec<u8>,
    expert_in_flight: Vec<u8>,
    non_promotable: Vec<bool>,
    total_expert_hits: Vec<u32>,
    lifetime_expert_hits: Vec<u64>,
    prefill_window_hits: Vec<u16>,
    prefill_ring_bits: Vec<u64>,
    sketch_ids: [u16; MAX_SKETCH_EXPERTS],
    sketch_count: usize,
    prefill_cur_block_toks: u32,
    prefill_window_blocks: u32,
    prefill_ring_head: u32,
    prefill_prior_tokens: u32,
    step_count: u64,
    last_rebalance_step: u64,
    is_cold_seeded: bool,
    stats: LayerResidencyStats,
}

impl LayerState {
    fn new(num_experts: usize, hot_capacity: u32, ring_words: usize) -> Self {
        let cap = hot_capacity as usize;
        let mut slot_table = vec![-1i16; num_experts];
        for (s, dst) in slot_table.iter_mut().enumerate().take(cap) {
            *dst = s as i16;
        }
        Self {
            hot_capacity,
            freq: vec![0; num_experts],
            cooldown_until: vec![0; num_experts],
            slot_table,
            slot_owner: (0..cap as u32).collect(),
            slot_in_flight: vec![0; cap],
            slot_hits_since_promo: vec![0; cap],
            slot_was_promoted: vec![0; cap],
            expert_in_flight: vec![0; num_experts],
            non_promotable: vec![false; num_experts],
            total_expert_hits: vec![0; num_experts],
            lifetime_expert_hits: vec![0; num_experts],
            prefill_window_hits: vec![0; num_experts],
            prefill_ring_bits: vec![0; (PREFILL_WINDOW_BLOCKS as usize) * ring_words],
            sketch_ids: [0; MAX_SKETCH_EXPERTS],
            sketch_count: 0,
            prefill_cur_block_toks: 0,
            prefill_window_blocks: 0,
            prefill_ring_head: 0,
            prefill_prior_tokens: 0,
            step_count: 0,
            last_rebalance_step: 0,
            is_cold_seeded: false,
            stats: LayerResidencyStats::default(),
        }
    }

    fn clear_prefill_window(&mut self) {
        if self.prefill_window_blocks > 0 {
            self.prefill_window_hits.fill(0);
            (self.prefill_window_blocks, self.prefill_ring_head) = (0, 0);
        }
        (self.prefill_cur_block_toks, self.prefill_prior_tokens) = (0, 0);
    }

    fn record_hit(&mut self, e: usize, is_prefill: bool) -> bool {
        self.total_expert_hits[e] += 1;
        self.lifetime_expert_hits[e] += 1;
        self.stats.total_routed += 1;
        if is_prefill {
            self.stats.prefill_routed += 1;
        } else {
            self.stats.decode_routed += 1;
        }
        let slot = self.slot_table[e];
        if slot >= 0 {
            self.stats.vram_hits += 1;
            if is_prefill {
                self.stats.prefill_vram_hits += 1;
            } else {
                self.stats.decode_vram_hits += 1;
            }
            let su = slot as usize;
            if self.slot_was_promoted[su] != 0 {
                self.slot_hits_since_promo[su] = self.slot_hits_since_promo[su].saturating_add(1);
            }
            true
        } else {
            self.stats.cpu_misses += 1;
            false
        }
    }

    fn account_evicted_slot(&mut self, slot: usize, mark_promoted: u8) {
        if self.slot_was_promoted[slot] != 0 {
            self.stats.evicted_promoted_count += 1;
            self.stats.evicted_promoted_hits_sum += u64::from(self.slot_hits_since_promo[slot]);
        }
        self.slot_was_promoted[slot] = mark_promoted;
        self.slot_hits_since_promo[slot] = 0;
    }

    fn prefill_virtual_freq(&self, expert_id: usize, halve_interval: u32) -> u16 {
        let hits = u32::from(self.prefill_window_hits[expert_id]);
        if hits == 0 || self.prefill_window_blocks == 0 {
            return 0;
        }
        let prior_blocks =
            u64::from(self.prefill_prior_tokens).div_ceil(u64::from(PREFILL_BLOCK_TOKENS));
        let win_blocks = (prior_blocks + u64::from(self.prefill_window_blocks))
            .min(u64::from(PREFILL_WINDOW_BLOCKS)) as u32;
        let eff_h = win_blocks.min(halve_interval);
        if eff_h == win_blocks {
            return hits.min(u32::from(u16::MAX)) as u16;
        }
        ((f64::from(hits) / f64::from(win_blocks)) * f64::from(eff_h))
            .round()
            .clamp(0.0, f64::from(u16::MAX)) as u16
    }

    fn sketch_virtual_freq(rank: usize, halve_interval: u32) -> u16 {
        let p_block = 0.40 * (4.0 / ((rank as f64) + 4.0)).powf(0.63);
        (p_block * f64::from(halve_interval))
            .round()
            .clamp(0.0, f64::from(u16::MAX)) as u16
    }
}

fn passes_hysteresis(
    cfg: &ExpertResidencyConfig,
    st: &LayerState,
    mode: SwapMode,
    cold_freq: u16,
    hot_freq: u16,
) -> bool {
    if mode == SwapMode::PrefillWindow && st.is_cold_seeded && hot_freq == 0 {
        return cold_freq >= if st.prefill_window_blocks <= 2 { 1 } else { 2 };
    }
    let min_req = ((cfg.hysteresis_ratio * f32::from(hot_freq)).ceil() as u32)
        .saturating_add(cfg.min_freq_margin);
    cold_freq > hot_freq && u32::from(cold_freq) >= min_req
}

fn sketch_scores_for_expert(st: &LayerState, expert_id: usize, halve_interval: u32) -> (u16, u32) {
    let mut vf = 0u16;
    let mut tie = 0u32;
    for (r, &raw_id) in st.sketch_ids.iter().enumerate().take(st.sketch_count) {
        if usize::from(raw_id) == expert_id {
            vf = vf.max(LayerState::sketch_virtual_freq(r, halve_interval));
            tie = tie.max((MAX_SKETCH_EXPERTS - r) as u32);
        }
    }
    (vf, tie)
}

fn for_each_candidate(
    cfg: &ExpertResidencyConfig,
    st: &LayerState,
    mode: SwapMode,
    mut on_cold: impl FnMut(Candidate),
    mut on_hot: impl FnMut(Candidate),
) {
    if mode == SwapMode::Sketch && st.sketch_count == 0 {
        return;
    }
    let check_cd = matches!(
        mode,
        SwapMode::TinyLfu {
            respect_cooldown: true
        }
    );
    for e in 0..(cfg.num_experts as usize) {
        if (check_cd && st.step_count < st.cooldown_until[e])
            || st.expert_in_flight[e] != 0
            || st.non_promotable[e]
        {
            continue;
        }
        let slot = st.slot_table[e];
        if slot >= 0 && st.slot_in_flight[slot as usize] != 0 {
            continue;
        }
        let (cold_gate, hot_f, tie) = match mode {
            SwapMode::TinyLfu { .. } => (st.freq[e], st.freq[e], 0),
            SwapMode::PrefillWindow => {
                let vf = st.prefill_virtual_freq(e, cfg.halve_interval);
                (vf, st.freq[e].max(vf), u32::from(st.prefill_window_hits[e]))
            }
            SwapMode::Sketch => {
                let (svf, stie) = sketch_scores_for_expert(st, e, cfg.halve_interval);
                (svf, st.freq[e].max(svf), stie)
            }
        };
        if slot < 0 {
            if cold_gate > 0 {
                let freq = if mode == SwapMode::Sketch {
                    hot_f
                } else {
                    cold_gate
                };
                on_cold(Candidate {
                    expert_id: e as u32,
                    freq,
                    tie_hits: tie,
                });
            }
        } else {
            on_hot(Candidate {
                expert_id: e as u32,
                freq: hot_f,
                tie_hits: tie,
            });
        }
    }
}

fn emit_swaps(
    cfg: &ExpertResidencyConfig,
    layer_idx: u32,
    st: &LayerState,
    mode: SwapMode,
    max_swaps: usize,
    (cold_buf, hot_buf): (&mut Vec<Candidate>, &mut Vec<Candidate>),
    out_swaps: &mut Vec<SwapDecision>,
) {
    cold_buf.clear();
    hot_buf.clear();
    for_each_candidate(cfg, st, mode, |c| cold_buf.push(c), |h| hot_buf.push(h));
    let limit = max_swaps.min(cold_buf.len().min(hot_buf.len()));
    if limit == 0 {
        return;
    }
    cold_buf.sort_unstable_by(|a, b| {
        b.freq
            .cmp(&a.freq)
            .then_with(|| b.tie_hits.cmp(&a.tie_hits))
            .then_with(|| a.expert_id.cmp(&b.expert_id))
    });
    hot_buf.sort_unstable_by(|a, b| {
        a.freq
            .cmp(&b.freq)
            .then_with(|| a.tie_hits.cmp(&b.tie_hits))
            .then_with(|| b.expert_id.cmp(&a.expert_id))
    });
    for (cold, hot) in cold_buf[..limit].iter().zip(&hot_buf[..limit]) {
        if !passes_hysteresis(cfg, st, mode, cold.freq, hot.freq) {
            break;
        }
        out_swaps.push(SwapDecision {
            layer_idx,
            promote_expert: cold.expert_id,
            evict_expert: hot.expert_id,
            vram_slot: st.slot_table[hot.expert_id as usize],
            promote_freq: cold.freq,
            evict_freq: hot.freq,
        });
    }
}

fn expert_at<T: Copy>(slice: &[T], eid: u32) -> Result<T, PolicyError> {
    slice
        .get(eid as usize)
        .copied()
        .ok_or(PolicyError::OutOfRange("expert_id out of range"))
}

/// An exclusive, validated promotion. Preparing it leaves the live mapping untouched.
#[must_use]
pub(crate) struct PreparedSwap<'a> {
    decision: SwapDecision,
    layer: &'a mut LayerState,
    cooldown_until: u64,
    min_margin: u32,
}

impl PreparedSwap<'_> {
    pub(crate) const fn decision(&self) -> SwapDecision {
        self.decision
    }

    /// Project the post-transfer mapping into `scratch` without changing the active routing table.
    pub(crate) fn slot_row<'a>(&self, scratch: &'a mut Vec<i16>) -> &'a mut [i16] {
        scratch.resize(self.layer.slot_table.len(), -1);
        scratch.copy_from_slice(&self.layer.slot_table);
        scratch[self.decision.evict_expert as usize] = -1;
        scratch[self.decision.promote_expert as usize] = self.decision.vram_slot;
        scratch.as_mut_slice()
    }

    pub(crate) fn begin(self) {
        let (st, swap) = (self.layer, self.decision);
        let (slot, ee) = (swap.vram_slot as usize, swap.evict_expert as usize);
        st.account_evicted_slot(slot, 0);
        st.slot_table[ee] = -1;
        st.slot_in_flight[slot] = 1;
        st.expert_in_flight[swap.promote_expert as usize] = 1;
        st.cooldown_until[ee] = self.cooldown_until;
    }

    pub(crate) fn commit(self, is_prefill: bool) {
        let (st, swap) = (self.layer, self.decision);
        let slot = swap.vram_slot as usize;
        st.account_evicted_slot(slot, 1);
        let (pe, ee) = (swap.promote_expert as usize, swap.evict_expert as usize);
        let gentle_seed = u32::from(st.freq[ee])
            .saturating_add(self.min_margin)
            .min(u32::from(u16::MAX)) as u16;
        st.freq[pe] = st.freq[pe].max(gentle_seed);
        st.slot_table[ee] = -1;
        st.slot_table[pe] = swap.vram_slot;
        st.slot_owner[slot] = swap.promote_expert;
        st.cooldown_until[pe] = self.cooldown_until;
        st.cooldown_until[ee] = self.cooldown_until;
        if is_prefill {
            st.stats.prefill_promotions += 1;
        } else {
            st.stats.decode_promotions += 1;
        }
    }
}

/// Single-pool age-halved TinyLFU tracker for hybrid VRAM <-> DDR5 MoE execution.
#[derive(Clone, Debug)]
pub struct ExpertResidencyTracker {
    cfg: ExpertResidencyConfig,
    ring_words: usize,
    layers: Vec<LayerState>,
    cold_buf: Vec<Candidate>,
    hot_buf: Vec<Candidate>,
    seen_buf: Vec<bool>,
    lifetime_total_routed: u64,
    recent_decode_routed: u64,
    recent_decode_hits: u64,
    step_budget_step: u64,
    step_budget_swaps: u32,
}

impl ExpertResidencyTracker {
    /// Creates a new tracker validating `cfg`.
    pub fn new(cfg: ExpertResidencyConfig) -> Result<Self, PolicyError> {
        let max_hot_cap = i16::MAX as u32;
        if cfg.num_layers == 0
            || cfg.num_experts == 0
            || cfg.num_experts > MAX_REPRESENTABLE_EXPERTS
            || cfg.hot_capacity > cfg.num_experts
            || cfg.hot_capacity > max_hot_cap
            || (!cfg.per_layer_hot_capacity.is_empty()
                && cfg.per_layer_hot_capacity.len() != cfg.num_layers as usize)
            || cfg.halve_interval == 0
            || cfg.rebalance_interval == 0
            || !cfg.hysteresis_ratio.is_finite()
            || cfg.hysteresis_ratio < 1.0
        {
            return Err(PolicyError::InvalidArgument(
                "invalid ExpertResidencyConfig",
            ));
        }
        if cfg
            .per_layer_hot_capacity
            .iter()
            .any(|&cap| cap > cfg.num_experts || cap > max_hot_cap)
        {
            return Err(PolicyError::InvalidArgument(
                "per_layer_hot_capacity > num_experts",
            ));
        }
        let num_experts = cfg.num_experts as usize;
        let ring_words = num_experts.div_ceil(64);
        let layers = (0..cfg.num_layers as usize)
            .map(|l| {
                LayerState::new(
                    num_experts,
                    cfg.per_layer_hot_capacity
                        .get(l)
                        .copied()
                        .unwrap_or(cfg.hot_capacity),
                    ring_words,
                )
            })
            .collect();
        Ok(Self {
            cfg,
            ring_words,
            layers,
            cold_buf: Vec::with_capacity(num_experts),
            hot_buf: Vec::with_capacity(num_experts),
            seen_buf: vec![false; num_experts],
            lifetime_total_routed: 0,
            recent_decode_routed: 0,
            recent_decode_hits: 0,
            step_budget_step: u64::MAX,
            step_budget_swaps: 0,
        })
    }

    /// Returns the number of MoE layers tracked.
    #[must_use]
    pub const fn num_layers(&self) -> u32 {
        self.cfg.num_layers
    }

    #[must_use]
    pub(crate) const fn num_experts(&self) -> u32 {
        self.cfg.num_experts
    }

    /// Marks `expert_ids` in `layer_idx` as permanently non-promotable (e.g. MoNE pruned novices).
    pub fn set_non_promotable(
        &mut self,
        layer_idx: u32,
        expert_ids: &[u32],
    ) -> Result<(), PolicyError> {
        let num_experts = self.cfg.num_experts;
        let st = self.layer_mut(layer_idx)?;
        st.non_promotable.fill(false);
        for &e in expert_ids {
            if e >= num_experts {
                return Err(PolicyError::OutOfRange("expert_id out of range"));
            }
            st.non_promotable[e as usize] = true;
        }
        Ok(())
    }

    /// Returns `true` if `expert_id` in `layer_idx` is permanently non-promotable.
    #[must_use]
    pub fn is_non_promotable(&self, layer_idx: u32, expert_id: usize) -> bool {
        self.layers
            .get(layer_idx as usize)
            .and_then(|st| st.non_promotable.get(expert_id))
            .copied()
            .unwrap_or(false)
    }

    /// Returns the per-expert non-promotable mask for `layer_idx` (empty if no experts are masked).
    #[must_use]
    pub fn non_promotable_slice(&self, layer_idx: u32) -> &[bool] {
        self.layers
            .get(layer_idx as usize)
            .filter(|st| st.non_promotable.iter().any(|&v| v))
            .map_or(&[], |st| st.non_promotable.as_slice())
    }

    /// Seeds initial VRAM slot mapping from `hot_order` with gentle `[9..16]` empirical priors.
    pub fn init_hot_order(&mut self, layer_idx: u32, hot_order: &[u32]) -> Result<(), PolicyError> {
        self.init_hot_order_inner(layer_idx, hot_order, true)
    }

    /// Seeds initial VRAM slot mapping from a cold-start heuristic `hot_order` with zero frequency prior.
    pub fn init_heuristic_hot_order(
        &mut self,
        layer_idx: u32,
        hot_order: &[u32],
    ) -> Result<(), PolicyError> {
        self.init_hot_order_inner(layer_idx, hot_order, false)
    }

    fn init_hot_order_inner(
        &mut self,
        layer_idx: u32,
        hot_order: &[u32],
        with_prior: bool,
    ) -> Result<(), PolicyError> {
        let num_experts = self.cfg.num_experts;
        let st = self
            .layers
            .get_mut(layer_idx as usize)
            .ok_or(PolicyError::OutOfRange("layer index out of range"))?;
        let cap = st.hot_capacity as usize;
        if hot_order.len() < cap {
            return Err(PolicyError::InvalidArgument(
                "hot_order shorter than hot_capacity",
            ));
        }
        let seen = &mut self.seen_buf;
        seen.fill(false);
        for &e in &hot_order[..cap] {
            if e >= num_experts || seen[e as usize] || st.non_promotable[e as usize] {
                return Err(PolicyError::InvalidArgument(
                    "invalid, duplicate, or non-promotable expert ID in hot_order",
                ));
            }
            seen[e as usize] = true;
        }
        st.slot_table.fill(-1);
        st.freq.fill(0);
        st.cooldown_until.fill(0);
        st.slot_in_flight.fill(0);
        st.slot_hits_since_promo.fill(0);
        st.slot_was_promoted.fill(0);
        st.expert_in_flight.fill(0);
        st.sketch_count = 0;
        st.is_cold_seeded = !with_prior;
        st.clear_prefill_window();
        let denom = st.hot_capacity.max(1);
        for (s, &e) in hot_order[..cap].iter().enumerate() {
            st.slot_table[e as usize] = s as i16;
            st.slot_owner[s] = e;
            st.freq[e as usize] = if with_prior {
                (16 - ((s as u32) * 8) / denom) as u16
            } else {
                0
            };
        }
        Ok(())
    }

    pub(crate) fn reset_prefill_window(&mut self, prior_prompt_tokens: u32) {
        for st in &mut self.layers {
            st.clear_prefill_window();
            st.prefill_prior_tokens = prior_prompt_tokens;
        }
    }

    /// Records one decode verify round's accepted routed expert IDs for `layer_idx`.
    pub fn record_decode_round(
        &mut self,
        layer_idx: u32,
        accepted_routes: &[i32],
        num_tokens: usize,
        top_k: usize,
    ) -> Result<(), PolicyError> {
        if num_tokens == 0 || top_k == 0 || accepted_routes.is_empty() {
            return Ok(());
        }
        let (num_experts, halve_interval) =
            (self.cfg.num_experts, u64::from(self.cfg.halve_interval));
        let st = self
            .layers
            .get_mut(layer_idx as usize)
            .ok_or(PolicyError::OutOfRange("layer index out of range"))?;
        let max_routes = accepted_routes.len().min(num_tokens.saturating_mul(top_k));
        let seen = &mut self.seen_buf;
        seen.fill(false);
        let (mut routed, mut hits) = (0u64, 0u64);
        for &eid in &accepted_routes[..max_routes] {
            if eid < 0 || (eid as u32) >= num_experts {
                continue;
            }
            let e = eid as usize;
            routed += 1;
            if !seen[e] {
                seen[e] = true;
                st.freq[e] = st.freq[e].saturating_add(1);
            }
            hits += u64::from(st.record_hit(e, false));
        }
        if routed == 0 {
            return Ok(());
        }
        st.step_count += 1;
        if st.is_cold_seeded
            && st.step_count >= 32
            && st.stats.decode_routed > 0
            && (st.stats.decode_vram_hits as f64) / (st.stats.decode_routed as f64)
                >= COLD_START_WARM_HIT_THRESHOLD
        {
            st.is_cold_seeded = false;
        }
        if st.step_count.is_multiple_of(halve_interval) {
            st.freq.iter_mut().for_each(|f| *f >>= 1);
        }
        self.recent_decode_routed += routed;
        self.recent_decode_hits += hits;
        let recent_cap = 64u64 * u64::from(self.cfg.num_layers.max(1)) * (top_k.max(1) as u64);
        if self.recent_decode_routed >= recent_cap {
            self.recent_decode_routed >>= 1;
            self.recent_decode_hits >>= 1;
        }
        self.lifetime_total_routed += routed;
        self.maybe_halve_lifetime_hits(top_k as u32);
        Ok(())
    }

    /// Records one prefill token's routed expert IDs into the trailing 4-token block window.
    pub fn record_prefill_token(
        &mut self,
        layer_idx: u32,
        expert_ids: &[i32],
        nominal_top_k: u32,
    ) -> Result<(), PolicyError> {
        let (num_experts, ring_words) = (self.cfg.num_experts, self.ring_words);
        let st = self.layer_mut(layer_idx)?;
        let (mut routed, mut slot_base) = (0u64, 0usize);
        for &eid in expert_ids {
            if eid < 0 || (eid as u32) >= num_experts {
                continue;
            }
            if routed == 0 {
                slot_base = (st.prefill_ring_head as usize) * ring_words;
                if st.prefill_cur_block_toks == 0 {
                    if st.prefill_window_blocks == PREFILL_WINDOW_BLOCKS {
                        for w in 0..ring_words {
                            let mut bits = st.prefill_ring_bits[slot_base + w];
                            while bits != 0 {
                                st.prefill_window_hits[w * 64 + bits.trailing_zeros() as usize] -=
                                    1;
                                bits &= bits - 1;
                            }
                            st.prefill_ring_bits[slot_base + w] = 0;
                        }
                    } else {
                        st.prefill_window_blocks += 1;
                        st.prefill_ring_bits[slot_base..slot_base + ring_words].fill(0);
                    }
                }
            }
            let e = eid as usize;
            routed += 1;
            let _ = st.record_hit(e, true);
            let mask = 1u64 << (e & 63);
            let word = &mut st.prefill_ring_bits[slot_base + (e >> 6)];
            if (*word & mask) == 0 {
                *word |= mask;
                st.prefill_window_hits[e] += 1;
            }
        }
        if routed == 0 {
            return Ok(());
        }
        st.prefill_cur_block_toks += 1;
        if st.prefill_cur_block_toks == PREFILL_BLOCK_TOKENS {
            st.prefill_cur_block_toks = 0;
            st.prefill_ring_head = (st.prefill_ring_head + 1) & (PREFILL_WINDOW_BLOCKS - 1);
        }
        self.lifetime_total_routed += routed;
        self.maybe_halve_lifetime_hits(if nominal_top_k > 0 {
            nominal_top_k
        } else {
            expert_ids.len() as u32
        });
        Ok(())
    }

    /// Evaluates TinyLFU residency for `layer_idx` and emits up to `max_swaps_per_rebalance` swaps.
    pub fn plan_rebalance(
        &mut self,
        layer_idx: u32,
        out_swaps: &mut Vec<SwapDecision>,
    ) -> Result<(), PolicyError> {
        out_swaps.clear();
        let st = self
            .layers
            .get_mut(layer_idx as usize)
            .ok_or(PolicyError::OutOfRange("layer index out of range"))?;
        if st.hot_capacity == 0
            || st.hot_capacity >= self.cfg.num_experts
            || self.cfg.max_swaps_per_rebalance == 0
            || st.step_count - st.last_rebalance_step < u64::from(self.cfg.rebalance_interval)
        {
            return Ok(());
        }
        st.last_rebalance_step = st.step_count;
        emit_swaps(
            &self.cfg,
            layer_idx,
            st,
            SwapMode::TinyLfu {
                respect_cooldown: true,
            },
            self.cfg.max_swaps_per_rebalance,
            (&mut self.cold_buf, &mut self.hot_buf),
            out_swaps,
        );
        Ok(())
    }

    /// Post-prefill or post-sketch-restore VRAM fill capped at `max_swaps` (and `hot_capacity`).
    pub fn plan_prompt_hot_fill(
        &mut self,
        layer_idx: u32,
        max_swaps: usize,
        out_swaps: &mut Vec<SwapDecision>,
        from_sketch: bool,
    ) -> Result<(), PolicyError> {
        out_swaps.clear();
        let st = self
            .layers
            .get_mut(layer_idx as usize)
            .ok_or(PolicyError::OutOfRange("layer index out of range"))?;
        if st.hot_capacity == 0 || st.hot_capacity >= self.cfg.num_experts || max_swaps == 0 {
            return Ok(());
        }
        emit_swaps(
            &self.cfg,
            layer_idx,
            st,
            SwapMode::for_prompt_hot_fill(st, from_sketch),
            max_swaps.min(st.hot_capacity as usize),
            (&mut self.cold_buf, &mut self.hot_buf),
            out_swaps,
        );
        if !out_swaps.is_empty() {
            st.last_rebalance_step = st.step_count;
        }
        Ok(())
    }

    /// Returns `true` if any layer has a cold expert meeting `plan_prompt_hot_fill`'s hysteresis gate.
    #[must_use]
    pub fn has_prompt_hot_fill_candidates(&self, from_sketch: bool) -> bool {
        self.layers.iter().any(|st| {
            if st.hot_capacity == 0 || st.hot_capacity >= self.cfg.num_experts {
                return false;
            }
            let mode = SwapMode::for_prompt_hot_fill(st, from_sketch);
            let (mut max_cold, mut min_hot, mut any_hot) = (0u16, u16::MAX, false);
            for_each_candidate(
                &self.cfg,
                st,
                mode,
                |c| max_cold = max_cold.max(c.freq),
                |h| {
                    min_hot = min_hot.min(h.freq);
                    any_hot = true;
                },
            );
            any_hot && max_cold > 0 && passes_hysteresis(&self.cfg, st, mode, max_cold, min_hot)
        })
    }

    /// Checks ownership before any DMA. The exclusive layer borrow keeps the decision
    /// valid until the caller publishes it, or drops it on a submission error.
    pub(crate) fn prepare_swap(
        &mut self,
        swap: &SwapDecision,
    ) -> Result<PreparedSwap<'_>, PolicyError> {
        let (cooldown, min_margin) = (self.cfg.cooldown_steps, self.cfg.min_freq_margin);
        let st = self.layer_mut(swap.layer_idx)?;
        let (pe, ee, slot) = (
            swap.promote_expert as usize,
            swap.evict_expert as usize,
            swap.vram_slot as usize,
        );
        if pe >= st.slot_table.len() || ee >= st.slot_table.len() || slot >= st.slot_owner.len() {
            return Err(PolicyError::InvalidArgument("invalid SwapDecision"));
        }
        if st.slot_table[ee] != swap.vram_slot
            || st.slot_table[pe] != -1
            || st.slot_in_flight[slot] != 0
            || st.expert_in_flight[pe] != 0
            || st.non_promotable[pe]
        {
            return Err(PolicyError::InvalidState(
                "stale or conflicting SwapDecision",
            ));
        }
        Ok(PreparedSwap {
            decision: *swap,
            cooldown_until: st.step_count + cooldown,
            min_margin,
            layer: st,
        })
    }

    /// Phase 1 of async swap: detaches `evict_expert` from `vram_slot` while DMA runs.
    pub fn begin_swap(&mut self, swap: &SwapDecision) -> Result<(), PolicyError> {
        self.prepare_swap(swap)?.begin();
        Ok(())
    }

    /// Phase 2 of async swap: attaches `promote_expert` once H2D DMA completes.
    pub fn finish_swap(&mut self, swap: &SwapDecision) -> Result<(), PolicyError> {
        let (num_experts, cooldown) = (self.cfg.num_experts, self.cfg.cooldown_steps);
        let st = self.layer_mut(swap.layer_idx)?;
        if swap.promote_expert >= num_experts
            || swap.vram_slot < 0
            || (swap.vram_slot as u32) >= st.hot_capacity
        {
            return Err(PolicyError::InvalidArgument(
                "invalid SwapDecision in finish_swap",
            ));
        }
        let (slot, pe) = (swap.vram_slot as usize, swap.promote_expert as usize);
        if st.slot_in_flight[slot] == 0 || st.expert_in_flight[pe] == 0 {
            return Err(PolicyError::InvalidState(
                "finish_swap called without matching begin_swap",
            ));
        }
        st.slot_table[pe] = swap.vram_slot;
        st.slot_owner[slot] = swap.promote_expert;
        st.slot_in_flight[slot] = 0;
        st.slot_was_promoted[slot] = 1;
        st.slot_hits_since_promo[slot] = 0;
        st.expert_in_flight[pe] = 0;
        st.cooldown_until[pe] = st.step_count + cooldown;
        st.stats.decode_promotions += 1;
        Ok(())
    }

    /// Atomically commits `swap` synchronously, applying `gentle_seed` floor and cooldowns.
    pub fn commit_swap(
        &mut self,
        swap: &SwapDecision,
        is_prefill: bool,
    ) -> Result<(), PolicyError> {
        self.prepare_swap(swap)?.commit(is_prefill);
        Ok(())
    }

    /// Extracts a `[num_layers * top_k]` hot expert sketch padded with [`INVALID_SKETCH_EXPERT`].
    pub fn extract_hot_sketch(&self, out_sketch: &mut Vec<u16>, top_k: usize) {
        out_sketch.clear();
        if top_k == 0 {
            return;
        }
        out_sketch.resize(self.layers.len() * top_k, INVALID_SKETCH_EXPERT);
        let num_experts = self.cfg.num_experts as usize;
        let mut active = Vec::with_capacity(num_experts);
        for (l, st) in self.layers.iter().enumerate() {
            active.clear();
            active.extend(
                st.total_expert_hits[..num_experts]
                    .iter()
                    .enumerate()
                    .filter_map(|(e, &h)| (h > 0).then_some(e as u32)),
            );
            active.sort_unstable_by(|&a, &b| {
                st.total_expert_hits[b as usize]
                    .cmp(&st.total_expert_hits[a as usize])
                    .then_with(|| st.freq[b as usize].cmp(&st.freq[a as usize]))
                    .then_with(|| a.cmp(&b))
            });
            for (dst, &eid) in out_sketch[l * top_k..(l + 1) * top_k]
                .iter_mut()
                .zip(&active)
            {
                *dst = eid as u16;
            }
        }
    }

    /// Records a `[num_layers * top_k]` prefix-cache expert sketch without mutating `freq`.
    pub fn seed_hot_sketch(&mut self, sketch: &[u16], top_k: usize) -> u32 {
        if top_k == 0 || sketch.len() != (self.cfg.num_layers as usize) * top_k {
            return 0;
        }
        let (cap_k, num_experts) = (top_k.min(MAX_SKETCH_EXPERTS), self.cfg.num_experts as usize);
        let mut cold_sketched = 0u32;
        let seen = &mut self.seen_buf;
        for (l, st) in self.layers.iter_mut().enumerate() {
            st.sketch_count = 0;
            seen.fill(false);
            for &raw in sketch[l * top_k..(l + 1) * top_k]
                .iter()
                .take_while(|&&r| r != INVALID_SKETCH_EXPERT)
            {
                let e = usize::from(raw);
                if e >= num_experts || seen[e] {
                    continue;
                }
                seen[e] = true;
                if st.sketch_count < cap_k {
                    st.sketch_ids[st.sketch_count] = raw;
                    st.sketch_count += 1;
                }
                cold_sketched += u32::from(st.slot_table[e] < 0);
            }
        }
        cold_sketched
    }

    pub(crate) fn seed_lifetime_counts(&mut self, counts: &[u64], max_total_cap: u64) {
        let num_experts = self.cfg.num_experts as usize;
        if counts.len() != (self.cfg.num_layers as usize) * num_experts {
            return;
        }
        let total_sum: f64 = counts.iter().map(|&c| c as f64).sum();
        let scale = (max_total_cap > 0 && total_sum > max_total_cap as f64)
            .then_some((max_total_cap as f64) / total_sum);
        let mut seeded_total = 0u64;
        for (l, st) in self.layers.iter_mut().enumerate() {
            for (dst, &src) in st
                .lifetime_expert_hits
                .iter_mut()
                .zip(&counts[l * num_experts..])
            {
                let v = scale.map_or(src, |s| ((src as f64) * s) as u64);
                *dst = v;
                seeded_total += v;
            }
        }
        self.lifetime_total_routed = seeded_total;
    }

    /// Physical VRAM slot index for `(layer_idx, expert_id)`, or `-1` if cold in DDR5.
    pub fn slot_of(&self, layer_idx: u32, expert_id: u32) -> Result<i16, PolicyError> {
        expert_at(&self.layer(layer_idx)?.slot_table, expert_id)
    }

    pub(crate) fn slot_owner(&self, layer_idx: u32) -> Result<&[u32], PolicyError> {
        Ok(&self.layer(layer_idx)?.slot_owner)
    }

    /// Returns the TinyLFU frequency counter for `(layer_idx, expert_id)`.
    pub fn freq(&self, layer_idx: u32, expert_id: u32) -> Result<u16, PolicyError> {
        expert_at(&self.layer(layer_idx)?.freq, expert_id)
    }

    #[must_use]
    pub(crate) fn lifetime_expert_hits(&self, layer_idx: u32, eid: u32) -> u64 {
        self.layers
            .get(layer_idx as usize)
            .and_then(|st| st.lifetime_expert_hits.get(eid as usize))
            .copied()
            .unwrap_or(0)
    }

    #[must_use]
    pub(crate) const fn lifetime_total_routed(&self) -> u64 {
        self.lifetime_total_routed
    }

    /// Per-layer routing statistics.
    pub fn stats(&self, layer_idx: u32) -> Result<&LayerResidencyStats, PolicyError> {
        Ok(&self.layer(layer_idx)?.stats)
    }

    fn recent_decode_hit_rate(&self) -> f64 {
        if self.recent_decode_routed > 0 {
            (self.recent_decode_hits as f64) / (self.recent_decode_routed as f64)
        } else {
            0.0
        }
    }

    /// Returns `true` while cold-seeded layers are still below the warmed hit-rate threshold.
    #[must_use]
    pub fn is_cold_warmup(&self) -> bool {
        self.layers.iter().any(|st| st.is_cold_seeded)
            && (self.recent_decode_routed == 0
                || self.recent_decode_hit_rate() < COLD_START_WARM_HIT_THRESHOLD)
    }

    /// Computes the per-round global EPLB swap cap (bursts to `8` or `4` under low hit rates).
    #[must_use]
    pub fn adaptive_round_swap_budget(&self, steady_max: u32) -> u32 {
        if steady_max == 0 || self.recent_decode_routed == 0 {
            return steady_max;
        }
        let hit_rate = self.recent_decode_hit_rate();
        if hit_rate < COLD_START_DEEP_HIT_THRESHOLD {
            steady_max.max(COLD_START_DEEP_ROUND_SWAPS)
        } else if hit_rate < COLD_START_WARM_HIT_THRESHOLD {
            steady_max.max(COLD_START_WARM_ROUND_SWAPS)
        } else {
            steady_max
        }
    }

    /// Number of swaps already scheduled during `step_id`.
    #[must_use]
    pub const fn step_swaps_scheduled(&self, step_id: u64) -> u32 {
        if step_id == self.step_budget_step {
            self.step_budget_swaps
        } else {
            0
        }
    }

    /// Records `count` swaps scheduled during `step_id`.
    pub fn record_step_swap(&mut self, step_id: u64, count: u32) {
        if step_id == self.step_budget_step {
            self.step_budget_swaps += count;
        } else {
            (self.step_budget_step, self.step_budget_swaps) = (step_id, count);
        }
    }

    fn maybe_halve_lifetime_hits(&mut self, top_k: u32) {
        if top_k == 0 {
            return;
        }
        let threshold = DISK_HALVE_TOKENS * u64::from(self.cfg.num_layers) * u64::from(top_k);
        if self.lifetime_total_routed >= threshold {
            for st in &mut self.layers {
                st.lifetime_expert_hits.iter_mut().for_each(|c| *c >>= 1);
            }
            self.lifetime_total_routed >>= 1;
        }
    }

    fn layer(&self, layer_idx: u32) -> Result<&LayerState, PolicyError> {
        self.layers
            .get(layer_idx as usize)
            .ok_or(PolicyError::OutOfRange("layer index out of range"))
    }

    fn layer_mut(&mut self, layer_idx: u32) -> Result<&mut LayerState, PolicyError> {
        self.layers
            .get_mut(layer_idx as usize)
            .ok_or(PolicyError::OutOfRange("layer index out of range"))
    }
}

/// Exact greedy marginal-hit water-filling across layers from `[num_layers, num_experts]` hit counts.
#[must_use]
pub fn compute_greedy_waterfill_caps(
    counts: &[u64],
    num_layers: usize,
    num_experts: usize,
    total_slots: u64,
    min_cap: u32,
    max_cap: u32,
    min_hits_per_layer: u64,
) -> Vec<u32> {
    if num_layers == 0
        || num_experts == 0
        || min_cap > max_cap
        || (max_cap as usize) > num_experts
        || counts.len() < num_layers * num_experts
    {
        return Vec::new();
    }
    let mut sorted = Vec::with_capacity(num_layers * num_experts);
    for l in 0..num_layers {
        let row = &counts[l * num_experts..(l + 1) * num_experts];
        if row.iter().copied().sum::<u64>() < min_hits_per_layer {
            return Vec::new();
        }
        let start = sorted.len();
        sorted.extend_from_slice(row);
        sorted[start..start + num_experts].sort_unstable_by(|a, b| b.cmp(a));
    }
    let lo_total = (num_layers as u64) * u64::from(min_cap);
    let target = total_slots.clamp(lo_total, (num_layers as u64) * u64::from(max_cap));
    let mut caps = vec![min_cap; num_layers];
    for _ in 0..(target - lo_total) {
        let Some(l) = (0..num_layers)
            .filter(|&l| caps[l] < max_cap)
            .max_by(|&a, &b| {
                sorted[a * num_experts + caps[a] as usize]
                    .cmp(&sorted[b * num_experts + caps[b] as usize])
                    .then_with(|| caps[b].cmp(&caps[a]))
                    .then_with(|| b.cmp(&a))
            })
        else {
            break;
        };
        caps[l] += 1;
    }
    caps
}

fn solve_clamped_waterfill(
    weights: &[f32],
    target: u64,
    min_cap: u32,
    max_cap: u32,
    caps: &mut [u32],
    fixed: &mut [bool],
    ideal: &mut [f64],
) {
    let n = weights.len();
    loop {
        let (mut fixed_sum, mut rem_w, mut unfixed) = (0u64, 0.0f64, 0usize);
        for i in 0..n {
            if fixed[i] {
                fixed_sum += u64::from(caps[i]);
            } else {
                rem_w += f64::from(weights[i]).max(1e-6);
                unfixed += 1;
            }
        }
        if unfixed == 0 {
            break;
        }
        let rem_slots = target.saturating_sub(fixed_sum) as f64;
        let mut clamped_any = false;
        for i in 0..n {
            if fixed[i] {
                continue;
            }
            let val = rem_slots * (f64::from(weights[i]).max(1e-6) / rem_w);
            ideal[i] = val;
            if val <= f64::from(min_cap) || val >= f64::from(max_cap) {
                caps[i] = if val <= f64::from(min_cap) {
                    min_cap
                } else {
                    max_cap
                };
                fixed[i] = true;
                clamped_any = true;
            }
        }
        if !clamped_any {
            break;
        }
    }
}

fn floor_unfixed_caps(
    ideal: &[f64],
    fixed: &[bool],
    min_cap: u32,
    max_cap: u32,
    caps: &mut [u32],
    frac: &mut [f64],
) -> u64 {
    let mut cur_sum = 0u64;
    for i in 0..caps.len() {
        if !fixed[i] {
            let fl = ideal[i]
                .floor()
                .clamp(f64::from(min_cap), f64::from(max_cap)) as u32;
            caps[i] = fl;
            frac[i] = ideal[i] - f64::from(fl);
        }
        cur_sum += u64::from(caps[i]);
    }
    cur_sum
}

fn reconcile_waterfill_remainder(
    target: u64,
    min_cap: u32,
    max_cap: u32,
    frac: &[f64],
    caps: &mut [u32],
    mut cur_sum: u64,
) {
    let grow = cur_sum < target;
    let mut order: Vec<usize> = (0..caps.len())
        .filter(|&i| {
            if grow {
                caps[i] < max_cap
            } else {
                caps[i] > min_cap
            }
        })
        .collect();
    order.sort_by(|&a, &b| {
        if grow {
            frac[b].total_cmp(&frac[a]).then_with(|| a.cmp(&b))
        } else {
            frac[a].total_cmp(&frac[b]).then_with(|| b.cmp(&a))
        }
    });
    let mut idx = 0usize;
    while cur_sum != target && !order.is_empty() {
        let l = order[idx % order.len()];
        if grow && caps[l] < max_cap {
            caps[l] += 1;
            cur_sum += 1;
        } else if !grow && caps[l] > min_cap {
            caps[l] -= 1;
            cur_sum -= 1;
        }
        idx += 1;
    }
}

/// Distributes `total_slots` proportionally to `weights` within `[min_cap, max_cap]`.
pub fn compute_nonuniform_layer_caps(
    weights: &[f32],
    total_slots: u64,
    min_cap: u32,
    max_cap: u32,
) -> Result<Vec<u32>, PolicyError> {
    let n = weights.len();
    if n == 0 {
        return Ok(Vec::new());
    }
    if min_cap > max_cap {
        return Err(PolicyError::InvalidArgument(
            "compute_nonuniform_layer_caps: min_cap > max_cap",
        ));
    }
    let target = total_slots.clamp(
        (n as u64) * u64::from(min_cap),
        (n as u64) * u64::from(max_cap),
    );
    let (mut caps, mut fixed, mut ideal) = (vec![0u32; n], vec![false; n], vec![0.0f64; n]);
    solve_clamped_waterfill(
        weights, target, min_cap, max_cap, &mut caps, &mut fixed, &mut ideal,
    );
    let mut frac = vec![0.0f64; n];
    let cur_sum = floor_unfixed_caps(&ideal, &fixed, min_cap, max_cap, &mut caps, &mut frac);
    if cur_sum != target {
        reconcile_waterfill_remainder(target, min_cap, max_cap, &frac, &mut caps, cur_sum);
    }
    Ok(caps)
}

/// Plans per-layer hot expert capacities using empirical hit counts, falling back to uniform caps.
pub fn plan_nonuniform_hot_caps(
    cfg: &ModelConfig,
    hot_cap: usize,
    nonuniform_slots: bool,
    persisted_hot_counts: Option<&[u64]>,
) -> Result<Vec<u32>, PolicyError> {
    let (nl, total_e) = (cfg.num_hidden_layers as usize, cfg.moe.num_experts as usize);
    let clamped = hot_cap.min(total_e);
    let uniform = vec![clamped as u32; nl];
    if !nonuniform_slots || clamped == 0 || clamped >= total_e || nl == 0 {
        return Ok(uniform);
    }
    let min_cap = if clamped >= 64 {
        64
    } else {
        (clamped / 2).max(1) as u32
    };
    let raw_max = if clamped >= 64 {
        ((clamped * 3 / 2) as u32).max(192)
    } else {
        (clamped * 2) as u32
    };
    let max_cap = raw_max.min(cfg.moe.num_experts);
    let total_slots = (nl as u64) * (clamped as u64);

    if let Some(c) = persisted_hot_counts.filter(|c| c.len() == nl * total_e && min_cap <= max_cap)
    {
        let emp = compute_greedy_waterfill_caps(c, nl, total_e, total_slots, min_cap, max_cap, 64);
        if !emp.is_empty() {
            return Ok(emp);
        }
    }
    Ok(uniform)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record_repeated_routes(tracker: &mut ExpertResidencyTracker, routes: &[i32], rounds: usize) {
        for _ in 0..rounds {
            tracker
                .record_decode_round(0, routes, 1, routes.len())
                .unwrap();
        }
    }

    #[test]
    fn tracker_supports_more_than_512_experts_without_fixed_stack_ceiling() {
        let mut tracker = ExpertResidencyTracker::new(ExpertResidencyConfig {
            num_layers: 1,
            num_experts: 1024,
            hot_capacity: 64,
            min_freq_margin: 2,
            rebalance_interval: 1,
            ..Default::default()
        })
        .unwrap();
        let initial: Vec<u32> = (0..64).collect();
        tracker.init_heuristic_hot_order(0, &initial).unwrap();
        assert_eq!(tracker.slot_of(0, 63).unwrap(), 63);
        assert_eq!(tracker.slot_of(0, 999).unwrap(), -1);

        record_repeated_routes(&mut tracker, &[999, 1023], 8);
        let mut swaps = Vec::new();
        tracker.plan_rebalance(0, &mut swaps).unwrap();
        assert_eq!(swaps.len(), 2);
        assert_eq!(swaps[0].promote_expert, 999);
        assert_eq!(swaps[1].promote_expert, 1023);

        let mut scratch = Vec::new();
        let row = tracker
            .prepare_swap(&swaps[0])
            .unwrap()
            .slot_row(&mut scratch);
        assert_eq!(row.len(), 1024);
        assert_eq!(row[999], swaps[0].vram_slot);
        tracker.commit_swap(&swaps[0], false).unwrap();
        assert_eq!(tracker.slot_of(0, 999).unwrap(), swaps[0].vram_slot);

        let mut sketch = Vec::new();
        tracker.extract_hot_sketch(&mut sketch, 4);
        assert_eq!(sketch[0], 999);
        assert_eq!(sketch[1], 1023);
        assert_eq!(tracker.seed_hot_sketch(&sketch, 4), 1);
    }

    #[test]
    fn promotions_require_the_full_hysteresis_ratio_plus_margin() {
        let mut tracker = ExpertResidencyTracker::new(ExpertResidencyConfig {
            num_layers: 1,
            num_experts: 2,
            hot_capacity: 1,
            min_freq_margin: 1,
            rebalance_interval: 1,
            ..Default::default()
        })
        .unwrap();
        let mut swaps = Vec::new();
        tracker.record_decode_round(0, &[0, 1], 1, 2).unwrap();
        tracker.record_decode_round(0, &[1], 1, 1).unwrap();
        tracker.plan_rebalance(0, &mut swaps).unwrap();
        assert!(swaps.is_empty(), "2 hits fall short of 1.5 × 1 + 1");

        tracker.record_decode_round(0, &[1], 1, 1).unwrap();
        tracker.plan_rebalance(0, &mut swaps).unwrap();
        assert_eq!(swaps.len(), 1);

        tracker.record_decode_round(0, &[0, 1], 1, 2).unwrap();
        assert!(
            tracker.has_prompt_hot_fill_candidates(false),
            "4 hits meet 1.5 × 2 + 1"
        );
    }
}
