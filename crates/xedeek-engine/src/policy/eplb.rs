//! Round-robin scheduling for accepted speculative routes.

use super::{ExpertResidencyTracker, PolicyError, SwapDecision};

const STEADY_SWAPS_PER_ROUND: u32 = 2;

pub(crate) struct EplbRounds {
    step_id: u64,
    next_layer: u32,
    candidates: Vec<SwapDecision>,
}

impl EplbRounds {
    pub(crate) const fn new() -> Self {
        Self {
            step_id: 0,
            next_layer: 0,
            candidates: Vec::new(),
        }
    }

    /// Call after recording the accepted prefix for every layer. Stop planning
    /// when the budget runs out so deferred layers keep their rebalance eligibility.
    pub(crate) fn plan(
        &mut self,
        residency: &mut ExpertResidencyTracker,
        selected: &mut Vec<SwapDecision>,
    ) -> Result<(), PolicyError> {
        selected.clear();
        let budget = residency.adaptive_round_swap_budget(STEADY_SWAPS_PER_ROUND);
        let step = self.step_id;
        self.step_id = step.wrapping_add(1);
        let layers = residency.num_layers();
        for _ in 0..layers {
            let scheduled = residency.step_swaps_scheduled(step);
            if scheduled >= budget {
                break;
            }
            let layer = self.next_layer % layers;
            self.next_layer = layer + 1;
            residency.plan_rebalance(layer, &mut self.candidates)?;
            let take = self.candidates.len().min((budget - scheduled) as usize);
            if take > 0 {
                selected.extend_from_slice(&self.candidates[..take]);
                residency.record_step_swap(step, take as u32);
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::policy::ExpertResidencyConfig;

    #[test]
    fn round_robin_serves_deferred_layers_before_newly_eligible_early_layers() {
        let mut tracker = ExpertResidencyTracker::new(ExpertResidencyConfig {
            num_layers: 4,
            num_experts: 8,
            hot_capacity: 5,
            rebalance_interval: 1,
            min_freq_margin: 1,
            ..Default::default()
        })
        .unwrap();
        let mut rounds = EplbRounds::new();
        let mut swaps = Vec::new();
        let routes = &[0, 1, 2, 6];
        tracker.record_decode_round(0, routes, 1, 4).unwrap();
        tracker.record_decode_round(1, routes, 1, 4).unwrap();
        tracker.record_decode_round(2, routes, 1, 4).unwrap();
        tracker.record_decode_round(3, routes, 1, 4).unwrap();
        rounds.plan(&mut tracker, &mut swaps).unwrap();
        assert_eq!(swaps.len(), 2);
        assert_eq!([swaps[0].layer_idx, swaps[1].layer_idx], [0, 1]);
        assert_eq!(tracker.step_swaps_scheduled(0), 2);
        tracker.commit_swap(&swaps[0], false).unwrap();
        tracker.commit_swap(&swaps[1], false).unwrap();

        tracker.record_decode_round(0, &[0, 1, 2, 7], 1, 4).unwrap();
        tracker.record_decode_round(1, &[0, 1, 2, 7], 1, 4).unwrap();
        rounds.plan(&mut tracker, &mut swaps).unwrap();
        assert_eq!(swaps.len(), 2);
        assert_eq!([swaps[0].layer_idx, swaps[1].layer_idx], [2, 3]);
        assert_eq!(tracker.step_swaps_scheduled(1), 2);

        rounds.plan(&mut tracker, &mut swaps).unwrap();
        assert_eq!(swaps.len(), 2);
        assert_eq!([swaps[0].layer_idx, swaps[1].layer_idx], [0, 1]);
        assert_eq!([swaps[0].promote_expert, swaps[1].promote_expert], [7, 7]);
    }

    #[test]
    fn cold_round_counts_individual_swaps_and_skips_empty_and_full_layers() {
        let mut tracker = ExpertResidencyTracker::new(ExpertResidencyConfig {
            num_layers: 7,
            num_experts: 4,
            per_layer_hot_capacity: vec![0, 2, 4, 2, 2, 2, 2],
            hot_capacity: 2,
            rebalance_interval: 1,
            min_freq_margin: 1,
            ..Default::default()
        })
        .unwrap();
        let mut rounds = EplbRounds::new();
        let mut swaps = Vec::new();
        tracker.record_decode_round(0, &[2, 3], 1, 2).unwrap();
        tracker.record_decode_round(1, &[2, 3], 1, 2).unwrap();
        tracker.record_decode_round(2, &[2, 3], 1, 2).unwrap();
        tracker.record_decode_round(3, &[2, 3], 1, 2).unwrap();
        tracker.record_decode_round(4, &[2, 3], 1, 2).unwrap();
        tracker.record_decode_round(5, &[2, 3], 1, 2).unwrap();
        tracker.record_decode_round(6, &[2, 3], 1, 2).unwrap();

        rounds.plan(&mut tracker, &mut swaps).unwrap();
        assert_eq!(swaps.len(), 8);
        assert_eq!([swaps[0].layer_idx, swaps[7].layer_idx], [1, 5]);
        assert_eq!(tracker.step_swaps_scheduled(0), 8);

        rounds.plan(&mut tracker, &mut swaps).unwrap();
        assert_eq!(swaps.len(), 2);
        assert_eq!([swaps[0].layer_idx, swaps[1].layer_idx], [6, 6]);
        assert_eq!([swaps[0].promote_expert, swaps[1].promote_expert], [2, 3]);
        assert_eq!(tracker.step_swaps_scheduled(1), 2);
    }
}
