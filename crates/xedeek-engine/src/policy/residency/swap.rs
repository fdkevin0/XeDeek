//! Asynchronous/synchronous swap state machine and prefix hot-sketch operations.

use crate::policy::error::PolicyError;
use crate::policy::residency::config::{
    SwapDecision, INVALID_SKETCH_EXPERT, MAX_EXPERTS, MAX_SKETCH_EXPERTS,
};
use crate::policy::residency::tinylfu::ExpertResidencyTracker;

impl ExpertResidencyTracker {
    /// Phase 1 of async swap: detaches `evict_expert` from `vram_slot` while DMA runs.
    pub fn begin_swap(&mut self, swap: &SwapDecision) -> Result<(), PolicyError> {
        let (num_experts, cooldown) = (self.cfg.num_experts, self.cfg.cooldown_steps);
        let st = self.layer_state_mut(swap.layer_idx)?;
        let slot = st.validate_swap_start(
            swap,
            num_experts,
            "stale or conflicting SwapDecision in begin_swap",
        )?;
        st.account_evicted_slot(slot, 0);
        st.slot_table[swap.evict_expert as usize] = -1;
        st.slot_in_flight[slot] = 1;
        st.expert_in_flight[swap.promote_expert as usize] = 1;
        st.cooldown_until[swap.evict_expert as usize] = st.step_count + cooldown;
        Ok(())
    }

    /// Phase 2 of async swap: attaches `promote_expert` once H2D DMA completes.
    pub fn finish_swap(&mut self, swap: &SwapDecision) -> Result<(), PolicyError> {
        let (num_experts, cooldown) = (self.cfg.num_experts, self.cfg.cooldown_steps);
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
        let pe = swap.promote_expert as usize;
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
        let (num_experts, cooldown, min_margin) = (
            self.cfg.num_experts,
            self.cfg.cooldown_steps,
            self.cfg.min_freq_margin,
        );
        let st = self.layer_state_mut(swap.layer_idx)?;
        let slot = st.validate_swap_start(
            swap,
            num_experts,
            "stale SwapDecision does not match current residency",
        )?;
        st.account_evicted_slot(slot, 1);
        let (pe, ee) = (swap.promote_expert as usize, swap.evict_expert as usize);
        let gentle_seed = u32::from(st.freq[ee])
            .saturating_add(min_margin)
            .min(u32::from(u16::MAX)) as u16;
        st.freq[pe] = st.freq[pe].max(gentle_seed);
        st.slot_table[ee] = -1;
        st.slot_table[pe] = swap.vram_slot;
        st.slot_owner[slot] = swap.promote_expert;
        st.cooldown_until[pe] = st.step_count + cooldown;
        st.cooldown_until[ee] = st.step_count + cooldown;
        if is_prefill {
            st.stats.prefill_promotions += 1;
        } else {
            st.stats.decode_promotions += 1;
        }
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
        for (l, st) in self.layers.iter_mut().enumerate() {
            st.sketch_count = 0;
            let mut seen = [false; MAX_EXPERTS];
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

    /// Seeds persisted `[num_layers, num_experts]` lifetime hit counts, scaling down if > `max_total_cap`.
    pub fn seed_lifetime_counts(&mut self, counts: &[u64], max_total_cap: u64) {
        let num_experts = self.cfg.num_experts as usize;
        if counts.len() != (self.cfg.num_layers as usize) * num_experts {
            return;
        }
        let total_sum: f64 = counts.iter().map(|&c| c as f64).sum();
        let scale = (max_total_cap > 0 && total_sum > max_total_cap as f64)
            .then(|| (max_total_cap as f64) / total_sum);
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
}
