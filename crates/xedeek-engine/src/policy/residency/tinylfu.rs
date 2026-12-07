//! Unified Single-Pool Round-Time Age-Halved TinyLFU expert residency tracker.

use crate::policy::error::PolicyError;
use crate::policy::residency::config::{
    ExpertResidencyConfig, LayerResidencyStats, SwapDecision, COLD_START_DEEP_HIT_THRESHOLD,
    COLD_START_DEEP_ROUND_SWAPS, COLD_START_WARM_HIT_THRESHOLD, COLD_START_WARM_ROUND_SWAPS,
    DISK_HALVE_TOKENS, MAX_EXPERTS, PREFILL_BLOCK_TOKENS, PREFILL_WINDOW_BLOCKS,
};
use crate::policy::residency::layer::{
    emit_swaps, layer_has_swap_candidate, LayerState, SwapMode, SwapScratch,
};

/// Single-pool age-halved TinyLFU tracker for hybrid VRAM <-> DDR5 MoE execution.
#[derive(Clone, Debug)]
pub struct ExpertResidencyTracker {
    pub(crate) cfg: ExpertResidencyConfig,
    ring_words: usize,
    pub(crate) layers: Vec<LayerState>,
    scratch: SwapScratch,
    pub(crate) lifetime_total_routed: u64,
    recent_decode_routed: u64,
    recent_decode_hits: u64,
    step_budget_step: u64,
    step_budget_swaps: u32,
}

impl ExpertResidencyTracker {
    /// Creates a new tracker validating `cfg`.
    pub fn new(cfg: ExpertResidencyConfig) -> Result<Self, PolicyError> {
        cfg.validate()?;
        let num_experts = cfg.num_experts as usize;
        let ring_words = num_experts.div_ceil(64);
        let mut layers = Vec::with_capacity(cfg.num_layers as usize);
        for l in 0..(cfg.num_layers as usize) {
            let cap = if cfg.per_layer_hot_capacity.is_empty() {
                cfg.hot_capacity
            } else {
                cfg.per_layer_hot_capacity[l]
            };
            layers.push(LayerState::new(num_experts, cap, ring_words));
        }
        Ok(Self {
            cfg,
            ring_words,
            layers,
            scratch: SwapScratch::with_capacity(num_experts),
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

    /// Returns the total number of experts per layer.
    #[must_use]
    pub const fn num_experts(&self) -> u32 {
        self.cfg.num_experts
    }

    /// Seeds initial VRAM slot mapping from `hot_order` (most-hot first) with gentle `[9..16]` priors
    /// backed by a persisted empirical profile (`XDHOT02`).
    pub fn init_hot_order(&mut self, layer_idx: u32, hot_order: &[u32]) -> Result<(), PolicyError> {
        self.init_hot_order_inner(layer_idx, hot_order, true)
    }

    /// Seeds initial VRAM slot mapping from a cold-start heuristic `hot_order` (e.g. router norm
    /// when no persisted `XDHOT02` exists) with zero frequency prior so prompt hot-fill and early
    /// decode EPLB can replace unobserved heuristic slots immediately.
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
        with_empirical_prior: bool,
    ) -> Result<(), PolicyError> {
        let num_experts = self.cfg.num_experts;
        let st = self.layer_state_mut(layer_idx)?;
        let cap = st.hot_capacity as usize;
        if hot_order.len() < cap {
            return Err(PolicyError::InvalidArgument(
                "hot_order shorter than hot_capacity",
            ));
        }
        let mut seen = [false; MAX_EXPERTS];
        for &e in &hot_order[..cap] {
            if e >= num_experts || seen[e as usize] {
                return Err(PolicyError::InvalidArgument(
                    "invalid or duplicate expert ID in hot_order",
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
        st.is_cold_seeded = !with_empirical_prior;
        st.clear_prefill_window();

        let denom = st.hot_capacity.max(1);
        for (s, &e) in hot_order[..cap].iter().enumerate() {
            st.slot_table[e as usize] = s as i16;
            st.slot_owner[s] = e;
            st.freq[e as usize] = if with_empirical_prior {
                (16 - ((s as u32) * 8) / denom) as u16
            } else {
                0
            };
        }
        Ok(())
    }

    /// Ranks experts by descending activation frequency for `layer_idx` and calls [`Self::init_hot_order`].
    pub fn load_layer_profile(
        &mut self,
        layer_idx: u32,
        expert_freq: &[f32],
    ) -> Result<(), PolicyError> {
        let num_experts = self.cfg.num_experts as usize;
        let _ = self.layer_state(layer_idx)?;
        if expert_freq.len() != num_experts {
            return Err(PolicyError::InvalidArgument(
                "load_layer_profile: length mismatch",
            ));
        }
        for &f in expert_freq {
            if !f.is_finite() || f < 0.0 {
                return Err(PolicyError::InvalidArgument(
                    "negative or non-finite frequency in expert profile",
                ));
            }
        }
        let mut order: Vec<u32> = (0..num_experts as u32).collect();
        order.sort_by(|&a, &b| {
            expert_freq[b as usize]
                .total_cmp(&expert_freq[a as usize])
                .then_with(|| a.cmp(&b))
        });
        self.init_hot_order(layer_idx, &order)
    }

    /// Resets the bounded trailing 4-token block prefill window across all layers.
    pub fn reset_prefill_window(&mut self, prior_prompt_tokens: u32) {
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
        let num_experts = self.cfg.num_experts;
        let halve_interval = u64::from(self.cfg.halve_interval);
        let st = self.layer_state_mut(layer_idx)?;

        let max_routes = accepted_routes.len().min(num_tokens.saturating_mul(top_k));
        let mut seen = [false; MAX_EXPERTS];
        let mut routed_this_round = 0u64;
        let mut hits_this_round = 0u64;

        for &eid in &accepted_routes[..max_routes] {
            if eid < 0 || (eid as u32) >= num_experts {
                continue;
            }
            let e = eid as usize;
            st.total_expert_hits[e] += 1;
            st.lifetime_expert_hits[e] += 1;
            st.stats.total_routed += 1;
            st.stats.decode_routed += 1;
            routed_this_round += 1;
            if !seen[e] {
                seen[e] = true;
                st.freq[e] = st.freq[e].saturating_add(1);
            }
            let slot = st.slot_table[e];
            if slot >= 0 {
                st.stats.vram_hits += 1;
                st.stats.decode_vram_hits += 1;
                hits_this_round += 1;
                let su = slot as usize;
                if st.slot_was_promoted[su] != 0 {
                    st.slot_hits_since_promo[su] = st.slot_hits_since_promo[su].saturating_add(1);
                }
            } else {
                st.stats.cpu_misses += 1;
            }
        }

        if routed_this_round == 0 {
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
            for f in &mut st.freq {
                *f >>= 1;
            }
        }
        self.recent_decode_routed += routed_this_round;
        self.recent_decode_hits += hits_this_round;
        let recent_window_cap =
            64u64 * u64::from(self.cfg.num_layers.max(1)) * (top_k.max(1) as u64);
        if self.recent_decode_routed >= recent_window_cap {
            self.recent_decode_routed >>= 1;
            self.recent_decode_hits >>= 1;
        }
        self.lifetime_total_routed += routed_this_round;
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
        let num_experts = self.cfg.num_experts;
        let ring_words = self.ring_words;
        let st = self.layer_state_mut(layer_idx)?;
        let mut routed_this_tok = 0u64;
        let mut slot_base = 0usize;

        for &eid in expert_ids {
            if eid < 0 || (eid as u32) >= num_experts {
                continue;
            }
            if routed_this_tok == 0 {
                slot_base = (st.prefill_ring_head as usize) * ring_words;
                if st.prefill_cur_block_toks == 0 {
                    if st.prefill_window_blocks == PREFILL_WINDOW_BLOCKS {
                        for w in 0..ring_words {
                            let mut bits = st.prefill_ring_bits[slot_base + w];
                            while bits != 0 {
                                let b = bits.trailing_zeros() as usize;
                                st.prefill_window_hits[w * 64 + b] -= 1;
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
            st.total_expert_hits[e] += 1;
            st.lifetime_expert_hits[e] += 1;
            st.stats.total_routed += 1;
            st.stats.prefill_routed += 1;
            routed_this_tok += 1;
            let slot = st.slot_table[e];
            if slot >= 0 {
                st.stats.vram_hits += 1;
                st.stats.prefill_vram_hits += 1;
                let su = slot as usize;
                if st.slot_was_promoted[su] != 0 {
                    st.slot_hits_since_promo[su] = st.slot_hits_since_promo[su].saturating_add(1);
                }
            } else {
                st.stats.cpu_misses += 1;
            }
            let mask = 1u64 << (e & 63);
            let word = &mut st.prefill_ring_bits[slot_base + (e >> 6)];
            if (*word & mask) == 0 {
                *word |= mask;
                st.prefill_window_hits[e] += 1;
            }
        }

        if routed_this_tok == 0 {
            return Ok(());
        }
        st.prefill_cur_block_toks += 1;
        if st.prefill_cur_block_toks == PREFILL_BLOCK_TOKENS {
            st.prefill_cur_block_toks = 0;
            st.prefill_ring_head = (st.prefill_ring_head + 1) & (PREFILL_WINDOW_BLOCKS - 1);
        }

        self.lifetime_total_routed += routed_this_tok;
        let eff_top_k = if nominal_top_k > 0 {
            nominal_top_k
        } else {
            expert_ids.len() as u32
        };
        self.maybe_halve_lifetime_hits(eff_top_k);
        Ok(())
    }

    /// Evaluates TinyLFU residency for `layer_idx` and emits up to `max_swaps_per_rebalance` swaps.
    pub fn plan_rebalance(
        &mut self,
        layer_idx: u32,
        out_swaps: &mut Vec<SwapDecision>,
    ) -> Result<(), PolicyError> {
        out_swaps.clear();
        let idx = layer_idx as usize;
        if idx >= self.layers.len() {
            return Err(PolicyError::OutOfRange("layer index out of range"));
        }
        let st = &mut self.layers[idx];
        if st.hot_capacity == 0
            || st.hot_capacity >= self.cfg.num_experts
            || self.cfg.max_swaps_per_rebalance == 0
        {
            return Ok(());
        }
        if st.step_count - st.last_rebalance_step < u64::from(self.cfg.rebalance_interval) {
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
            &mut self.scratch,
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
        let idx = layer_idx as usize;
        if idx >= self.layers.len() {
            return Err(PolicyError::OutOfRange("layer index out of range"));
        }
        let st = &mut self.layers[idx];
        if st.hot_capacity == 0 || st.hot_capacity >= self.cfg.num_experts || max_swaps == 0 {
            return Ok(());
        }
        let capped = max_swaps.min(st.hot_capacity as usize);
        let mode = SwapMode::for_prompt_hot_fill(st, from_sketch);
        emit_swaps(
            &self.cfg,
            layer_idx,
            st,
            mode,
            capped,
            &mut self.scratch,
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
            st.hot_capacity > 0
                && st.hot_capacity < self.cfg.num_experts
                && layer_has_swap_candidate(
                    &self.cfg,
                    st,
                    SwapMode::for_prompt_hot_fill(st, from_sketch),
                )
        })
    }

    /// Physical VRAM slot index for `(layer_idx, expert_id)`, or `-1` if cold in DDR5.
    pub fn slot_of(&self, layer_idx: u32, expert_id: u32) -> Result<i16, PolicyError> {
        self.layer_state(layer_idx)?
            .slot_table
            .get(expert_id as usize)
            .copied()
            .ok_or(PolicyError::OutOfRange("expert_id out of range"))
    }

    /// Returns the slot owner array `[hot_capacity]` for `layer_idx`.
    pub fn slot_owner(&self, layer_idx: u32) -> Result<&[u32], PolicyError> {
        Ok(&self.layer_state(layer_idx)?.slot_owner)
    }

    /// Returns the TinyLFU frequency counter for `(layer_idx, expert_id)`.
    pub fn freq(&self, layer_idx: u32, expert_id: u32) -> Result<u16, PolicyError> {
        self.layer_state(layer_idx)?
            .freq
            .get(expert_id as usize)
            .copied()
            .ok_or(PolicyError::OutOfRange("expert_id out of range"))
    }

    /// Number of decode rounds observed on `layer_idx`.
    pub fn step_count(&self, layer_idx: u32) -> Result<u64, PolicyError> {
        Ok(self.layer_state(layer_idx)?.step_count)
    }

    /// Number of 4-token blocks currently in `layer_idx`'s prefill window.
    pub fn prefill_window_blocks(&self, layer_idx: u32) -> Result<u32, PolicyError> {
        Ok(self.layer_state(layer_idx)?.prefill_window_blocks)
    }

    /// Block-deduplicated prefill hit count for `(layer_idx, expert_id)`.
    pub fn prefill_window_hits(&self, layer_idx: u32, expert_id: u32) -> Result<u32, PolicyError> {
        self.layer_state(layer_idx)?
            .prefill_window_hits
            .get(expert_id as usize)
            .copied()
            .map(u32::from)
            .ok_or(PolicyError::OutOfRange("expert_id out of range"))
    }

    /// Per-expert total hits for `layer_idx`.
    pub fn total_expert_hits(&self, layer_idx: u32) -> Result<&[u32], PolicyError> {
        Ok(&self.layer_state(layer_idx)?.total_expert_hits)
    }

    /// Lifetime hits for `(layer_idx, expert_id)`, returning `0` if out of range.
    #[must_use]
    pub fn lifetime_expert_hits(&self, layer_idx: u32, eid: u32) -> u64 {
        self.layers
            .get(layer_idx as usize)
            .and_then(|st| st.lifetime_expert_hits.get(eid as usize))
            .copied()
            .unwrap_or(0)
    }

    /// Total lifetime routed visits across all layers.
    #[must_use]
    pub const fn lifetime_total_routed(&self) -> u64 {
        self.lifetime_total_routed
    }

    /// Per-layer routing statistics.
    pub fn stats(&self, layer_idx: u32) -> Result<&LayerResidencyStats, PolicyError> {
        Ok(&self.layer_state(layer_idx)?.stats)
    }

    /// Resets per-request stats, total hits, sketch, and prefill window for `layer_idx`.
    pub fn reset_stats(&mut self, layer_idx: u32) -> Result<(), PolicyError> {
        let st = self.layer_state_mut(layer_idx)?;
        st.stats = LayerResidencyStats::default();
        st.total_expert_hits.fill(0);
        st.sketch_count = 0;
        st.clear_prefill_window();
        Ok(())
    }

    /// Returns `true` if any layer is still running on an unpersisted cold-start heuristic seed.
    #[must_use]
    pub fn has_cold_seeded_layers(&self) -> bool {
        self.layers.iter().any(|st| st.is_cold_seeded)
    }

    /// Trailing exponentially-decayed decode VRAM hit rate in `[0.0, 1.0]` (`0.0` before decode).
    #[must_use]
    pub fn recent_decode_hit_rate(&self) -> f64 {
        if self.recent_decode_routed > 0 {
            (self.recent_decode_hits as f64) / (self.recent_decode_routed as f64)
        } else {
            0.0
        }
    }

    /// Returns `true` while cold-seeded layers are still below the warmed hit-rate threshold.
    #[must_use]
    pub fn is_cold_warmup(&self) -> bool {
        self.has_cold_seeded_layers()
            && (self.recent_decode_routed == 0
                || self.recent_decode_hit_rate() < COLD_START_WARM_HIT_THRESHOLD)
    }

    /// Computes the per-round global EPLB swap cap: bursts to `8` (`< 55%` hit) or `4` (`< 65%`
    /// hit) during cold start or severe domain shift, and tapers back to `steady_max` once warmed.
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
            self.step_budget_step = step_id;
            self.step_budget_swaps = count;
        }
    }

    fn maybe_halve_lifetime_hits(&mut self, top_k: u32) {
        if top_k == 0 {
            return;
        }
        let disk_halve_routes =
            DISK_HALVE_TOKENS * u64::from(self.cfg.num_layers) * u64::from(top_k);
        if self.lifetime_total_routed >= disk_halve_routes {
            for st in &mut self.layers {
                for c in &mut st.lifetime_expert_hits {
                    *c >>= 1;
                }
            }
            self.lifetime_total_routed >>= 1;
        }
    }

    pub(crate) fn layer_state(&self, layer_idx: u32) -> Result<&LayerState, PolicyError> {
        self.layers
            .get(layer_idx as usize)
            .ok_or(PolicyError::OutOfRange("layer index out of range"))
    }

    pub(crate) fn layer_state_mut(
        &mut self,
        layer_idx: u32,
    ) -> Result<&mut LayerState, PolicyError> {
        self.layers
            .get_mut(layer_idx as usize)
            .ok_or(PolicyError::OutOfRange("layer index out of range"))
    }
}
