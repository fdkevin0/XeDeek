//! Per-layer TinyLFU state, prefill 4-token block ring, and hysteresis swap planner.

use crate::policy::error::PolicyError;
use crate::policy::residency::config::{
    ExpertResidencyConfig, LayerResidencyStats, SwapDecision, MAX_EXPERTS, MAX_SKETCH_EXPERTS,
    PREFILL_BLOCK_TOKENS, PREFILL_WINDOW_BLOCKS,
};

#[derive(Clone, Copy, Debug)]
pub(crate) struct Candidate {
    pub expert_id: u32,
    pub freq: u16,
    pub tie_hits: u32,
}

#[derive(Clone, Debug)]
pub(crate) struct LayerState {
    pub hot_capacity: u32,
    pub freq: Vec<u16>,
    pub cooldown_until: Vec<u64>,
    pub slot_table: Vec<i16>,
    pub slot_owner: Vec<u32>,
    pub slot_in_flight: Vec<u8>,
    pub slot_hits_since_promo: Vec<u32>,
    pub slot_was_promoted: Vec<u8>,
    pub expert_in_flight: Vec<u8>,
    pub total_expert_hits: Vec<u32>,
    pub lifetime_expert_hits: Vec<u64>,
    pub prefill_window_hits: Vec<u16>,
    pub prefill_ring_bits: Vec<u64>,
    pub sketch_ids: [u16; MAX_SKETCH_EXPERTS],
    pub sketch_count: usize,
    pub prefill_cur_block_toks: u32,
    pub prefill_window_blocks: u32,
    pub prefill_ring_head: u32,
    pub prefill_prior_tokens: u32,
    pub step_count: u64,
    pub last_rebalance_step: u64,
    pub is_cold_seeded: bool,
    pub stats: LayerResidencyStats,
}

impl LayerState {
    pub fn new(num_experts: usize, hot_capacity: u32, ring_words: usize) -> Self {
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

    pub fn clear_prefill_window(&mut self) {
        if self.prefill_window_blocks > 0 {
            self.prefill_window_hits.fill(0);
            self.prefill_window_blocks = 0;
            self.prefill_ring_head = 0;
        }
        self.prefill_cur_block_toks = 0;
        self.prefill_prior_tokens = 0;
    }

    /// Records one routed visit for expert `e`, returning `true` on VRAM hit.
    pub fn record_hit(&mut self, e: usize, is_prefill: bool) -> bool {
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

    pub fn validate_swap_start(
        &self,
        swap: &SwapDecision,
        num_experts: u32,
        stale_msg: &'static str,
    ) -> Result<usize, PolicyError> {
        if swap.promote_expert >= num_experts
            || swap.evict_expert >= num_experts
            || swap.vram_slot < 0
            || (swap.vram_slot as u32) >= self.hot_capacity
        {
            return Err(PolicyError::InvalidArgument("invalid SwapDecision"));
        }
        let slot = swap.vram_slot as usize;
        if self.slot_table[swap.evict_expert as usize] != swap.vram_slot
            || self.slot_table[swap.promote_expert as usize] != -1
            || self.slot_in_flight[slot] != 0
            || self.expert_in_flight[swap.promote_expert as usize] != 0
        {
            return Err(PolicyError::InvalidState(stale_msg));
        }
        Ok(slot)
    }

    pub fn account_evicted_slot(&mut self, slot: usize, mark_promoted: u8) {
        if self.slot_was_promoted[slot] != 0 {
            self.stats.evicted_promoted_count += 1;
            self.stats.evicted_promoted_hits_sum += u64::from(self.slot_hits_since_promo[slot]);
        }
        self.slot_was_promoted[slot] = mark_promoted;
        self.slot_hits_since_promo[slot] = 0;
    }

    #[must_use]
    pub fn prefill_virtual_freq(&self, expert_id: usize, halve_interval: u32) -> u16 {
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
        let r = f64::from(hits) / f64::from(win_blocks);
        (r * f64::from(eff_h))
            .round()
            .clamp(0.0, f64::from(u16::MAX)) as u16
    }

    #[must_use]
    pub fn sketch_virtual_freq(rank: usize, halve_interval: u32) -> u16 {
        let p_block = 0.40 * (4.0 / ((rank as f64) + 4.0)).powf(0.63);
        (p_block * f64::from(halve_interval))
            .round()
            .clamp(0.0, f64::from(u16::MAX)) as u16
    }
}

#[derive(Clone, Debug)]
pub(crate) struct SwapScratch {
    pub cold: Vec<Candidate>,
    pub hot: Vec<Candidate>,
}

impl SwapScratch {
    pub fn with_capacity(num_experts: usize) -> Self {
        Self {
            cold: Vec::with_capacity(num_experts),
            hot: Vec::with_capacity(num_experts),
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum SwapMode {
    TinyLfu { respect_cooldown: bool },
    PrefillWindow,
    Sketch,
}

impl SwapMode {
    #[must_use]
    pub(crate) const fn for_prompt_hot_fill(st: &LayerState, from_sketch: bool) -> Self {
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

#[inline]
#[must_use]
fn passes_hysteresis_for_layer(
    cfg: &ExpertResidencyConfig,
    st: &LayerState,
    mode: SwapMode,
    cold_freq: u16,
    hot_freq: u16,
) -> bool {
    // On unpersisted heuristic-seeded layers, allow prompt-active cold experts (>= 2 blocks, or >= 1
    // on very short <= 2-block prompts) to replace unobserved `hot_freq == 0` slots immediately.
    if mode == SwapMode::PrefillWindow && st.is_cold_seeded && hot_freq == 0 {
        return cold_freq >= if st.prefill_window_blocks <= 2 { 1 } else { 2 };
    }
    let min_req =
        ((cfg.hysteresis_ratio * f32::from(hot_freq)) as u32).saturating_add(cfg.min_freq_margin);
    cold_freq > hot_freq && u32::from(cold_freq) >= min_req
}

fn for_each_candidate(
    cfg: &ExpertResidencyConfig,
    st: &LayerState,
    mode: SwapMode,
    mut on_cold: impl FnMut(Candidate),
    mut on_hot: impl FnMut(Candidate),
) {
    let (mut sketch_vf, mut sketch_tie) = ([0u16; MAX_EXPERTS], [0u32; MAX_EXPERTS]);
    if mode == SwapMode::Sketch {
        if st.sketch_count == 0 {
            return;
        }
        for (r, &raw_id) in st.sketch_ids.iter().enumerate().take(st.sketch_count) {
            let eid = raw_id as usize;
            sketch_vf[eid] =
                sketch_vf[eid].max(LayerState::sketch_virtual_freq(r, cfg.halve_interval));
            sketch_tie[eid] = sketch_tie[eid].max((MAX_SKETCH_EXPERTS - r) as u32);
        }
    }

    let check_cd = matches!(
        mode,
        SwapMode::TinyLfu {
            respect_cooldown: true
        }
    );
    for e in 0..(cfg.num_experts as usize) {
        if (check_cd && st.step_count < st.cooldown_until[e]) || st.expert_in_flight[e] != 0 {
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
            SwapMode::Sketch => (sketch_vf[e], st.freq[e].max(sketch_vf[e]), sketch_tie[e]),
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

pub(crate) fn emit_swaps(
    cfg: &ExpertResidencyConfig,
    layer_idx: u32,
    st: &LayerState,
    mode: SwapMode,
    max_swaps: usize,
    scratch: &mut SwapScratch,
    out_swaps: &mut Vec<SwapDecision>,
) {
    scratch.cold.clear();
    scratch.hot.clear();
    for_each_candidate(
        cfg,
        st,
        mode,
        |c| scratch.cold.push(c),
        |h| scratch.hot.push(h),
    );
    let limit = max_swaps.min(scratch.cold.len().min(scratch.hot.len()));
    if limit == 0 {
        return;
    }
    scratch.cold.sort_unstable_by(|a, b| {
        b.freq
            .cmp(&a.freq)
            .then_with(|| b.tie_hits.cmp(&a.tie_hits))
            .then_with(|| a.expert_id.cmp(&b.expert_id))
    });
    scratch.hot.sort_unstable_by(|a, b| {
        a.freq
            .cmp(&b.freq)
            .then_with(|| a.tie_hits.cmp(&b.tie_hits))
            .then_with(|| b.expert_id.cmp(&a.expert_id))
    });
    for (cold, hot) in scratch.cold[..limit].iter().zip(&scratch.hot[..limit]) {
        if !passes_hysteresis_for_layer(cfg, st, mode, cold.freq, hot.freq) {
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

#[must_use]
pub(crate) fn layer_has_swap_candidate(
    cfg: &ExpertResidencyConfig,
    st: &LayerState,
    mode: SwapMode,
) -> bool {
    let (mut max_cold, mut min_hot, mut any_hot) = (0u16, u16::MAX, false);
    for_each_candidate(
        cfg,
        st,
        mode,
        |c| max_cold = max_cold.max(c.freq),
        |h| {
            min_hot = min_hot.min(h.freq);
            any_hot = true;
        },
    );
    any_hot && max_cold > 0 && passes_hysteresis_for_layer(cfg, st, mode, max_cold, min_hot)
}
