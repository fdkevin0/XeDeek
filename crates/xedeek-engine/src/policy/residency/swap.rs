//! Asynchronous/synchronous swap state machine and prefix hot-sketch operations.

use crate::policy::error::PolicyError;
use crate::policy::residency::config::{
    SwapDecision, INVALID_SKETCH_EXPERT, MAX_EXPERTS, MAX_SKETCH_EXPERTS,
};
use crate::policy::residency::tinylfu::ExpertResidencyTracker;

impl ExpertResidencyTracker {
    /// Phase 1 of async swap: detaches `evict_expert` from `vram_slot` while DMA runs.
    pub fn begin_swap(&mut self, swap: &SwapDecision) -> Result<(), PolicyError> {
        let num_experts = self.cfg.num_experts;
        let cooldown = self.cfg.cooldown_steps;
        let st = self.layer_state_mut(swap.layer_idx)?;
        if swap.promote_expert >= num_experts
            || swap.evict_expert >= num_experts
            || swap.vram_slot < 0
            || (swap.vram_slot as u32) >= st.hot_capacity
        {
            return Err(PolicyError::InvalidArgument("invalid SwapDecision"));
        }
        let slot = swap.vram_slot as usize;
        if st.slot_table[swap.evict_expert as usize] != swap.vram_slot
            || st.slot_table[swap.promote_expert as usize] != -1
            || st.slot_in_flight[slot] != 0
            || st.expert_in_flight[swap.promote_expert as usize] != 0
        {
            return Err(PolicyError::InvalidState(
                "stale or conflicting SwapDecision in begin_swap",
            ));
        }
        if st.slot_was_promoted[slot] != 0 {
            st.stats.evicted_promoted_count += 1;
            st.stats.evicted_promoted_hits_sum += u64::from(st.slot_hits_since_promo[slot]);
        }
        st.slot_was_promoted[slot] = 0;
        st.slot_hits_since_promo[slot] = 0;
        st.slot_table[swap.evict_expert as usize] = -1;
        st.slot_in_flight[slot] = 1;
        st.expert_in_flight[swap.promote_expert as usize] = 1;
        st.cooldown_until[swap.evict_expert as usize] = st.step_count + cooldown;
        Ok(())
    }

    /// Phase 2 of async swap: attaches `promote_expert` once H2D DMA completes.
    pub fn finish_swap(&mut self, swap: &SwapDecision) -> Result<(), PolicyError> {
        let num_experts = self.cfg.num_experts;
        let cooldown = self.cfg.cooldown_steps;
        let st = self.layer_state_mut(swap.layer_idx)?;
        if swap.promote_expert >= num_experts
            || swap.vram_slot < 0
            || (swap.vram_slot as u32) >= st.hot_capacity
        {
            return Err(PolicyError::InvalidArgument(
                "invalid SwapDecision in finish_swap",
            ));
        }
        let slot = swap.vram_slot as usize;
        if st.slot_in_flight[slot] == 0 || st.expert_in_flight[swap.promote_expert as usize] == 0 {
            return Err(PolicyError::InvalidState(
                "finish_swap called without matching begin_swap",
            ));
        }
        st.slot_table[swap.promote_expert as usize] = swap.vram_slot;
        st.slot_owner[slot] = swap.promote_expert;
        st.slot_in_flight[slot] = 0;
        st.slot_was_promoted[slot] = 1;
        st.slot_hits_since_promo[slot] = 0;
        st.expert_in_flight[swap.promote_expert as usize] = 0;
        st.cooldown_until[swap.promote_expert as usize] = st.step_count + cooldown;
        st.stats.decode_promotions += 1;
        Ok(())
    }

    /// Atomically commits `swap` synchronously, applying `gentle_seed` floor and cooldowns.
    pub fn commit_swap(
        &mut self,
        swap: &SwapDecision,
        is_prefill: bool,
    ) -> Result<(), PolicyError> {
        let num_experts = self.cfg.num_experts;
        let cooldown = self.cfg.cooldown_steps;
        let min_margin = self.cfg.min_freq_margin;
        let st = self.layer_state_mut(swap.layer_idx)?;
        if swap.promote_expert >= num_experts
            || swap.evict_expert >= num_experts
            || swap.vram_slot < 0
            || (swap.vram_slot as u32) >= st.hot_capacity
        {
            return Err(PolicyError::InvalidArgument("invalid SwapDecision"));
        }
        let slot = swap.vram_slot as usize;
        if st.slot_table[swap.evict_expert as usize] != swap.vram_slot
            || st.slot_table[swap.promote_expert as usize] != -1
            || st.slot_in_flight[slot] != 0
            || st.expert_in_flight[swap.promote_expert as usize] != 0
        {
            return Err(PolicyError::InvalidState(
                "stale SwapDecision does not match current residency",
            ));
        }
        if st.slot_was_promoted[slot] != 0 {
            st.stats.evicted_promoted_count += 1;
            st.stats.evicted_promoted_hits_sum += u64::from(st.slot_hits_since_promo[slot]);
        }
        st.slot_was_promoted[slot] = 1;
        st.slot_hits_since_promo[slot] = 0;
        let gentle_seed = u32::from(st.freq[swap.evict_expert as usize])
            .saturating_add(min_margin)
            .min(u32::from(u16::MAX)) as u16;
        st.freq[swap.promote_expert as usize] =
            st.freq[swap.promote_expert as usize].max(gentle_seed);
        st.slot_table[swap.evict_expert as usize] = -1;
        st.slot_table[swap.promote_expert as usize] = swap.vram_slot;
        st.slot_owner[slot] = swap.promote_expert;
        st.cooldown_until[swap.promote_expert as usize] = st.step_count + cooldown;
        st.cooldown_until[swap.evict_expert as usize] = st.step_count + cooldown;
        if is_prefill {
            st.stats.prefill_promotions += 1;
        } else {
            st.stats.decode_promotions += 1;
        }
        Ok(())
    }

    /// Extracts a `[num_layers * top_k]` hot expert sketch padded with [`INVALID_SKETCH_EXPERT`].
    pub fn extract_hot_sketch(&self, out_sketch: &mut Vec<u16>, top_k: usize) {
        if top_k == 0 {
            out_sketch.clear();
            return;
        }
        out_sketch.clear();
        out_sketch.resize(self.layers.len() * top_k, INVALID_SKETCH_EXPERT);
        let mut active = Vec::with_capacity(self.cfg.num_experts as usize);

        for (l, st) in self.layers.iter().enumerate() {
            active.clear();
            for (e, &hits) in st
                .total_expert_hits
                .iter()
                .enumerate()
                .take(self.cfg.num_experts as usize)
            {
                if hits > 0 {
                    active.push(e as u32);
                }
            }
            if active.is_empty() {
                continue;
            }
            active.sort_unstable_by(|&a, &b| {
                st.total_expert_hits[b as usize]
                    .cmp(&st.total_expert_hits[a as usize])
                    .then_with(|| st.freq[b as usize].cmp(&st.freq[a as usize]))
                    .then_with(|| a.cmp(&b))
            });
            let k = active.len().min(top_k);
            let row = &mut out_sketch[l * top_k..(l + 1) * top_k];
            for (dst, &eid) in row[..k].iter_mut().zip(&active[..k]) {
                *dst = eid as u16;
            }
        }
    }

    /// Records a `[num_layers * top_k]` prefix-cache expert sketch without mutating `freq`.
    pub fn seed_hot_sketch(&mut self, sketch: &[u16], top_k: usize) -> u32 {
        if top_k == 0 || sketch.len() != (self.cfg.num_layers as usize) * top_k {
            return 0;
        }
        let cap_k = top_k.min(MAX_SKETCH_EXPERTS);
        let mut cold_sketched = 0u32;
        for (l, st) in self.layers.iter_mut().enumerate() {
            st.sketch_count = 0;
            let mut seen = [false; MAX_EXPERTS];
            for &raw in &sketch[l * top_k..(l + 1) * top_k] {
                if raw == INVALID_SKETCH_EXPERT {
                    break;
                }
                let e = usize::from(raw);
                if e >= (self.cfg.num_experts as usize) || seen[e] {
                    continue;
                }
                seen[e] = true;
                if st.sketch_count < cap_k {
                    st.sketch_ids[st.sketch_count] = raw;
                    st.sketch_count += 1;
                }
                if st.slot_table[e] < 0 {
                    cold_sketched += 1;
                }
            }
        }
        cold_sketched
    }

    /// Seeds persisted `[num_layers, num_experts]` lifetime hit counts, scaling down if > `max_total_cap`.
    pub fn seed_lifetime_counts(&mut self, counts: &[u64], max_total_cap: u64) {
        let num_experts = self.cfg.num_experts as usize;
        if counts.len() != (self.cfg.num_layers as usize) * num_experts {
            return;
        }
        let total_sum: f64 = counts.iter().map(|&c| c as f64).sum();
        let should_scale = max_total_cap > 0 && total_sum > (max_total_cap as f64);
        let scale = if should_scale {
            (max_total_cap as f64) / total_sum
        } else {
            1.0
        };

        let mut seeded_total = 0u64;
        for (l, st) in self.layers.iter_mut().enumerate() {
            let row = &counts[l * num_experts..(l + 1) * num_experts];
            for (dst, &src) in st.lifetime_expert_hits.iter_mut().zip(row) {
                let v = if should_scale {
                    ((src as f64) * scale) as u64
                } else {
                    src
                };
                *dst = v;
                seeded_total += v;
            }
        }
        self.lifetime_total_routed = seeded_total;
    }
}
