//! Per-layer TinyLFU state, prefill 4-token block ring, and hysteresis swap planner.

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
        let mut slot_owner = vec![0u32; cap];
        for s in 0..cap {
            slot_table[s] = s as i16;
            slot_owner[s] = s as u32;
        }
        Self {
            hot_capacity,
            freq: vec![0; num_experts],
            cooldown_until: vec![0; num_experts],
            slot_table,
            slot_owner,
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
fn passes_hysteresis(cfg: &ExpertResidencyConfig, cold_freq: u16, hot_freq: u16) -> bool {
    let min_required =
        ((cfg.hysteresis_ratio * f32::from(hot_freq)) as u32).saturating_add(cfg.min_freq_margin);
    cold_freq > hot_freq && u32::from(cold_freq) >= min_required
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
    // On unpersisted heuristic-seeded layers, hot slots with `hot_freq == 0` have zero observed
    // prefill or decode hits; allow prompt-active cold experts (>= 2 blocks, or >= 1 on very
    // short <= 2-block prompts) to replace them without waiting for `min_freq_margin`.
    if mode == SwapMode::PrefillWindow && st.is_cold_seeded && hot_freq == 0 {
        let min_blocks = if st.prefill_window_blocks <= 2 { 1 } else { 2 };
        return cold_freq >= min_blocks;
    }
    passes_hysteresis(cfg, cold_freq, hot_freq)
}

fn for_each_candidate(
    cfg: &ExpertResidencyConfig,
    st: &LayerState,
    mode: SwapMode,
    mut on_cold: impl FnMut(Candidate),
    mut on_hot: impl FnMut(Candidate),
) {
    let mut sketch_vf = [0u16; MAX_EXPERTS];
    let mut sketch_tie = [0u32; MAX_EXPERTS];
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

    for e in 0..(cfg.num_experts as usize) {
        if matches!(
            mode,
            SwapMode::TinyLfu {
                respect_cooldown: true
            }
        ) && st.step_count < st.cooldown_until[e]
        {
            continue;
        }
        if st.expert_in_flight[e] != 0 {
            continue;
        }

        let slot = st.slot_table[e];
        if slot < 0 {
            let candidate = match mode {
                SwapMode::TinyLfu { .. } => (st.freq[e] > 0).then_some(Candidate {
                    expert_id: e as u32,
                    freq: st.freq[e],
                    tie_hits: 0,
                }),
                SwapMode::PrefillWindow => {
                    let vf = st.prefill_virtual_freq(e, cfg.halve_interval);
                    (vf > 0).then_some(Candidate {
                        expert_id: e as u32,
                        freq: vf,
                        tie_hits: u32::from(st.prefill_window_hits[e]),
                    })
                }
                SwapMode::Sketch => (sketch_vf[e] > 0).then_some(Candidate {
                    expert_id: e as u32,
                    freq: st.freq[e].max(sketch_vf[e]),
                    tie_hits: sketch_tie[e],
                }),
            };
            if let Some(c) = candidate {
                on_cold(c);
            }
        } else if st.slot_in_flight[slot as usize] == 0 {
            let candidate = match mode {
                SwapMode::TinyLfu { .. } => Candidate {
                    expert_id: e as u32,
                    freq: st.freq[e],
                    tie_hits: 0,
                },
                SwapMode::PrefillWindow => {
                    let vf = st.prefill_virtual_freq(e, cfg.halve_interval);
                    Candidate {
                        expert_id: e as u32,
                        freq: st.freq[e].max(vf),
                        tie_hits: u32::from(st.prefill_window_hits[e]),
                    }
                }
                SwapMode::Sketch => Candidate {
                    expert_id: e as u32,
                    freq: st.freq[e].max(sketch_vf[e]),
                    tie_hits: sketch_tie[e],
                },
            };
            on_hot(candidate);
        }
    }
}

pub(crate) fn select_swaps_from_scratch(
    cfg: &ExpertResidencyConfig,
    layer_idx: u32,
    st: &LayerState,
    mode: SwapMode,
    max_swaps: usize,
    scratch: &mut SwapScratch,
    out_swaps: &mut Vec<SwapDecision>,
) {
    let cold_scratch = &mut scratch.cold;
    let hot_scratch = &mut scratch.hot;
    if cold_scratch.is_empty() || hot_scratch.is_empty() {
        return;
    }
    let limit = max_swaps.min(cold_scratch.len().min(hot_scratch.len()));

    cold_scratch.sort_unstable_by(|a, b| {
        b.freq
            .cmp(&a.freq)
            .then_with(|| b.tie_hits.cmp(&a.tie_hits))
            .then_with(|| a.expert_id.cmp(&b.expert_id))
    });
    hot_scratch.sort_unstable_by(|a, b| {
        a.freq
            .cmp(&b.freq)
            .then_with(|| a.tie_hits.cmp(&b.tie_hits))
            .then_with(|| b.expert_id.cmp(&a.expert_id))
    });

    for (cold, hot) in cold_scratch[..limit].iter().zip(&hot_scratch[..limit]) {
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
    select_swaps_from_scratch(cfg, layer_idx, st, mode, max_swaps, scratch, out_swaps);
}

#[must_use]
pub(crate) fn layer_has_swap_candidate(
    cfg: &ExpertResidencyConfig,
    st: &LayerState,
    mode: SwapMode,
) -> bool {
    let mut max_cold = 0u16;
    let mut min_hot = u16::MAX;
    let mut any_hot = false;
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
