//! Unit and property tests for [`ExpertResidencyTracker`] and layer water-filling.

use proptest::prelude::*;
use rand::{seq::SliceRandom, Rng, SeedableRng};
use rand_chacha::ChaCha20Rng;
use xedeek_engine::policy::residency::{
    adaptive_prompt_fill_swaps, prompt_fill_swap_budget, SwapDecision, COLD_START_DEEP_ROUND_SWAPS,
    COLD_START_WARM_ROUND_SWAPS, INVALID_SKETCH_EXPERT,
};
use xedeek_engine::policy::{
    compute_auto_l2_prefix_cache_bytes, compute_greedy_waterfill_caps, compute_l3_prefetch_experts,
    compute_mem_derived_floors, compute_nonuniform_layer_caps, parse_sysfs_cache_size_bytes,
    ExpertResidencyConfig, ExpertResidencyTracker,
};

fn mk(num_layers: u32, num_experts: u32, hot_capacity: u32) -> ExpertResidencyTracker {
    ExpertResidencyTracker::new(ExpertResidencyConfig {
        num_layers,
        num_experts,
        hot_capacity,
        ..Default::default()
    })
    .unwrap()
}

fn init_all(t: &mut ExpertResidencyTracker, order: &[u32]) {
    for l in 0..t.num_layers() {
        t.init_hot_order(l, order).unwrap();
    }
}

fn dec_n(t: &mut ExpertResidencyTracker, n: usize, routes: &[i32], toks: usize, top_k: usize) {
    for _ in 0..n {
        t.record_decode_round(0, routes, toks, top_k).unwrap();
    }
}

fn pref_n(t: &mut ExpertResidencyTracker, n: usize, routes: &[i32], top_k: u32) {
    for _ in 0..n {
        t.record_prefill_token(0, routes, top_k).unwrap();
    }
}

fn commit_all(t: &mut ExpertResidencyTracker, swaps: &[SwapDecision], is_prefill: bool) {
    for sw in swaps {
        t.commit_swap(sw, is_prefill).unwrap();
    }
}

fn check_slots(t: &ExpertResidencyTracker, l: u32, cases: &[(u32, i16)]) {
    for &(e, want) in cases {
        assert_eq!(t.slot_of(l, e).unwrap(), want);
    }
}

fn check_freqs(t: &ExpertResidencyTracker, l: u32, cases: &[(u32, u16)]) {
    for &(e, want) in cases {
        assert_eq!(t.freq(l, e).unwrap(), want);
    }
}

fn sw(
    promote: u32,
    evict: u32,
    vram_slot: i16,
    promote_freq: u16,
    evict_freq: u16,
) -> SwapDecision {
    SwapDecision {
        layer_idx: 0,
        promote_expert: promote,
        evict_expert: evict,
        vram_slot,
        promote_freq,
        evict_freq,
    }
}

struct ZipfSim {
    rng: ChaCha20Rng,
    cdf: Vec<f64>,
    clock: u64,
    cursor: u32,
    scratch: Vec<SwapDecision>,
}

impl ZipfSim {
    fn new() -> Self {
        let mut sum = 0.0;
        let cdf = (0..512)
            .map(|r| {
                sum += 1.0 / (f64::from(r) + 4.0).powf(1.32);
                sum
            })
            .collect();
        Self {
            rng: ChaCha20Rng::seed_from_u64(20_261_130),
            cdf,
            clock: 0,
            cursor: 0,
            scratch: Vec::new(),
        }
    }

    fn reset_clock(&mut self) {
        (self.clock, self.cursor) = (0, 0);
    }

    fn run(
        &mut self,
        t: &mut ExpertResidencyTracker,
        order: &[u32],
        rounds: usize,
        reset: bool,
    ) -> (f64, u64) {
        let nl = t.num_layers();
        if reset {
            for l in 0..nl {
                t.reset_stats(l).unwrap();
            }
        }
        let (max_cdf, mut ids, mut total_swaps) = (*self.cdf.last().unwrap(), [0i32; 50], 0u64);
        for _ in 0..rounds {
            self.clock += 1;
            for l in 0..nl {
                for tok in 0..5 {
                    let out = &mut ids[tok * 10..(tok + 1) * 10];
                    let mut picked = 0usize;
                    while picked < 10 {
                        let u = self.rng.random::<f64>() * max_cdf;
                        let r = self.cdf.partition_point(|&v| v < u).min(511);
                        let eid = order[r] as i32;
                        if !out[..picked].contains(&eid) {
                            out[picked] = eid;
                            picked += 1;
                        }
                    }
                }
                t.record_decode_round(l, &ids, 5, 10).unwrap();
            }
            for l in 0..nl {
                let sched = t.step_swaps_scheduled(self.clock);
                if sched >= 8 {
                    break;
                }
                if l < self.cursor {
                    continue;
                }
                t.plan_rebalance(l, &mut self.scratch).unwrap();
                let emitted = self.scratch.len().min((8 - sched) as usize) as u32;
                commit_all(t, &self.scratch[..emitted as usize], false);
                if emitted > 0 {
                    t.record_step_swap(self.clock, emitted);
                    total_swaps += u64::from(emitted);
                }
                if sched + emitted >= 8 {
                    self.cursor = (l + 1) % nl;
                    break;
                }
                if l + 1 >= nl {
                    self.cursor = 0;
                }
            }
        }
        let (r, h) = (0..nl).fold((0u64, 0u64), |(ra, ha), l| {
            let st = t.stats(l).unwrap();
            (ra + st.total_routed, ha + st.vram_hits)
        });
        ((h as f64) / (r as f64), total_swaps)
    }

    fn run_noisy(&mut self, t: &mut ExpertResidencyTracker, rounds: usize) {
        let mut pool: Vec<i32> = (0..128).collect();
        for _ in 0..rounds {
            pool.shuffle(&mut self.rng);
            t.record_decode_round(0, &pool[..8], 1, 8).unwrap();
            t.plan_rebalance(0, &mut self.scratch).unwrap();
            commit_all(t, &self.scratch, false);
        }
    }
}

fn domain_b_order() -> Vec<u32> {
    let mut order = Vec::with_capacity(512);
    for r in 0..66u32 {
        order.extend([r, 200 + r]);
    }
    order.extend(266..512);
    order.extend(66..200);
    order
}

#[test]
fn init_hot_order_hysteresis_and_halving_saturation() {
    let mut t = mk(2, 128, 96);
    check_slots(&t, 0, &[(0, 0), (95, 95), (96, -1)]);
    assert_eq!(t.freq(0, 0).unwrap(), 0);

    let rev: Vec<u32> = (0..128).rev().collect();
    t.init_hot_order(1, &rev).unwrap();
    check_slots(&t, 1, &[(127, 0), (32, 95), (31, -1)]);
    check_freqs(&t, 1, &[(127, 16), (80, 13), (32, 9), (31, 0)]);

    let mut h = mk(1, 8, 4);
    dec_n(&mut h, 383, &[0, 5], 1, 2);
    assert_eq!(h.freq(0, 0).unwrap(), 383);
    h.record_decode_round(0, &[0, 5], 1, 2).unwrap();
    assert_eq!(h.step_count(0).unwrap(), 384);
    assert_eq!(h.freq(0, 0).unwrap(), 192);
    dec_n(&mut h, 384, &[0], 1, 1);
    check_freqs(&h, 0, &[(5, 96), (0, u16::midpoint(192, 384))]);
}

#[test]
fn prefill_30k_scan_resistance_sketch_restore_and_two_phase_swap() {
    let order: Vec<u32> = (0..512).collect();
    let mut t = mk(4, 512, 121);
    init_all(&mut t, &order);
    pref_n(&mut t, 12, &[0, 120, 300, 301, 302], 0);

    let mut sketch = Vec::new();
    t.extract_hot_sketch(&mut sketch, 16);
    assert_eq!(sketch.len(), 64);
    assert_eq!(
        &sketch[..6],
        &[0, 120, 300, 301, 302, INVALID_SKETCH_EXPERT]
    );

    let mut restored = mk(4, 512, 121);
    init_all(&mut restored, &order);
    assert_eq!(restored.seed_hot_sketch(&sketch, 16), 3);
    assert_eq!(restored.freq(0, 300).unwrap(), 0);
    assert!(restored.has_prompt_hot_fill_candidates(true));

    let mut swaps = Vec::new();
    restored
        .plan_prompt_hot_fill(0, 8, &mut swaps, true)
        .unwrap();
    assert_eq!(swaps.len(), 3);
    assert_eq!((swaps[0].promote_expert, swaps[0].evict_expert), (300, 119));
    commit_all(&mut restored, &swaps, true);
    assert_eq!(restored.freq(0, 300).unwrap(), 14);
    assert_eq!(restored.stats(0).unwrap().prefill_promotions, 3);

    assert_eq!(adaptive_prompt_fill_swaps(119, 512), 8);
    assert_eq!(adaptive_prompt_fill_swaps(119, 4_096), 32);
    assert_eq!(adaptive_prompt_fill_swaps(119, 32_757), 59);
    assert_eq!(adaptive_prompt_fill_swaps(10, 32_757), 5);
    assert_eq!(adaptive_prompt_fill_swaps(1, 32_757), 0);

    let mut large = ExpertResidencyTracker::new(ExpertResidencyConfig {
        num_layers: 1,
        num_experts: 128,
        hot_capacity: 64,
        hysteresis_ratio: 1.0,
        min_freq_margin: 1,
        ..Default::default()
    })
    .unwrap();
    let cold_24: [i32; 24] = core::array::from_fn(|i| (64 + i) as i32);
    large.record_prefill_token(0, &cold_24, 0).unwrap();
    let cap_32k = adaptive_prompt_fill_swaps(64, 32_757);
    assert_eq!(cap_32k, 32);
    large
        .plan_prompt_hot_fill(0, cap_32k, &mut swaps, false)
        .unwrap();
    assert_eq!(swaps.len(), 24);

    let mut async_t = ExpertResidencyTracker::new(ExpertResidencyConfig {
        num_layers: 1,
        num_experts: 16,
        hot_capacity: 4,
        halve_interval: 4,
        rebalance_interval: 1,
        max_swaps_per_rebalance: 1,
        ..Default::default()
    })
    .unwrap();
    async_t.init_hot_order(0, &[0, 1, 2, 3]).unwrap();
    dec_n(&mut async_t, 3, &[10], 1, 1);
    let dec = sw(10, 3, 3, 3, 10);
    async_t.begin_swap(&dec).unwrap();
    check_slots(&async_t, 0, &[(3, -1), (10, -1)]);
    async_t.record_decode_round(0, &[0], 1, 1).unwrap();
    assert_eq!(async_t.freq(0, 10).unwrap(), 1);
    async_t.finish_swap(&dec).unwrap();
    assert_eq!(async_t.slot_of(0, 10).unwrap(), 3);
    assert_eq!(async_t.freq(0, 10).unwrap(), 1);
}

#[test]
fn simulation_ab_48l_zipf_and_cross_domain_switch_and_noisy_anti_thrash() {
    let domain_a: Vec<u32> = (0..512).collect();
    let mut sim = ZipfSim::new();
    let mut t = mk(48, 512, 120);
    init_all(&mut t, &domain_a);
    let (hit_a, swaps_a) = sim.run(&mut t, &domain_a, 300, false);
    assert!(hit_a > 0.80 && (swaps_a as f64) / 300.0 <= 2.0);

    let mut sw_t = mk(48, 512, 120);
    init_all(&mut sw_t, &domain_a);
    let domain_b = domain_b_order();
    sim.reset_clock();
    let _ = sim.run(&mut sw_t, &domain_a, 40, false);
    let (hit_0_50, _) = sim.run(&mut sw_t, &domain_b, 10, true);
    let _ = sim.run(&mut sw_t, &domain_b, 50, true);
    let (hit_300_500, _) = sim.run(&mut sw_t, &domain_b, 40, true);
    let (hit_500_1000, _) = sim.run(&mut sw_t, &domain_b, 100, true);
    assert!(
        hit_0_50 < 0.60 && hit_300_500 > 0.68 && hit_500_1000 > 0.76 && hit_500_1000 > hit_300_500
    );

    let mut noisy = mk(1, 128, 96);
    noisy
        .init_hot_order(0, &(0..128).collect::<Vec<_>>())
        .unwrap();
    sim.run_noisy(&mut noisy, 640);
    assert!(noisy.stats(0).unwrap().decode_promotions <= 8);
    assert!(noisy.stats(0).unwrap().hit_rate() > 0.72);
}

#[test]
fn hardware_formulas_waterfill_and_nonuniform_caps() {
    const MIB: u64 = 1024 * 1024;
    const GIB: u64 = 1024 * MIB;
    assert_eq!(parse_sysfs_cache_size_bytes("32768K\n"), 32 * MIB);
    assert_eq!(parse_sysfs_cache_size_bytes("96M"), 96 * MIB);
    assert_eq!(parse_sysfs_cache_size_bytes("1G"), GIB);
    assert_eq!(parse_sysfs_cache_size_bytes("65536"), 65536);
    assert_eq!(parse_sysfs_cache_size_bytes("invalid"), 0);

    assert_eq!(compute_l3_prefetch_experts(0, 2_200_000), 7);
    assert_eq!(compute_l3_prefetch_experts(32 * MIB, 2_176_000), 7);
    assert_eq!(compute_l3_prefetch_experts(32 * MIB, 2_652_897), 6);
    assert_eq!(compute_l3_prefetch_experts(96 * MIB, 2_176_000), 16);
    assert_eq!(compute_l3_prefetch_experts(8 * MIB, 2_652_897), 2);

    assert_eq!(compute_mem_derived_floors(16 * GIB), (4 * GIB, 6 * GIB));
    assert_eq!(
        compute_auto_l2_prefix_cache_bytes(64 * GIB, 62 * GIB, 8 * GIB),
        512 * MIB as usize
    );
    assert_eq!(
        compute_auto_l2_prefix_cache_bytes(512 * GIB, 60 * GIB, 60 * GIB),
        8 * GIB as usize
    );

    let counts = [
        10u64, 500, 1, 90, 5, 100, 15, 5, 400, 1, 300, 20, 60, 70, 5, 350, 80, 1,
    ];
    assert_eq!(
        compute_greedy_waterfill_caps(&counts, 3, 6, 7, 1, 4, 64),
        vec![3, 2, 2]
    );

    let caps = compute_nonuniform_layer_caps(&[0.5, 1.0, 1.5, 3.0], 400, 64, 192).unwrap();
    assert_eq!(caps[0], 64);
    assert!(caps[3] >= caps[2] && caps[2] >= caps[1] && caps[1] >= 64);
    assert_eq!(caps.iter().map(|&c| u64::from(c)).sum::<u64>(), 400);
}

#[test]
fn promoted_slot_hits_before_eviction_tracks_commit_and_async_swaps() {
    let mut t = ExpertResidencyTracker::new(ExpertResidencyConfig {
        num_layers: 1,
        num_experts: 8,
        hot_capacity: 2,
        cooldown_steps: 0,
        ..Default::default()
    })
    .unwrap();
    t.init_hot_order(0, &[0, 1]).unwrap();

    t.commit_swap(&sw(2, 1, 1, 10, 1), false).unwrap();
    let st = t.stats(0).unwrap();
    assert_eq!(
        (st.evicted_promoted_count, st.evicted_promoted_hits_sum),
        (0, 0)
    );

    t.record_decode_round(0, &[0, 2], 1, 2).unwrap();
    t.record_decode_round(0, &[2, 0], 1, 2).unwrap();
    dec_n(&mut t, 2, &[2], 1, 1);
    t.record_prefill_token(0, &[2], 1).unwrap();

    let s2 = sw(3, 2, 1, 20, 5);
    t.begin_swap(&s2).unwrap();
    let st = t.stats(0).unwrap();
    assert_eq!(
        (st.evicted_promoted_count, st.evicted_promoted_hits_sum),
        (1, 5)
    );
    t.finish_swap(&s2).unwrap();

    dec_n(&mut t, 2, &[3], 1, 1);
    t.commit_swap(&sw(4, 3, 1, 30, 10), false).unwrap();
    let st = t.stats(0).unwrap();
    assert_eq!(
        (st.evicted_promoted_count, st.evicted_promoted_hits_sum),
        (2, 7)
    );
}

#[test]
fn has_prompt_hot_fill_candidates_matches_plan_across_all_modes() {
    let cfg = ExpertResidencyConfig {
        num_layers: 1,
        num_experts: 8,
        hot_capacity: 2,
        min_freq_margin: 2,
        halve_interval: 64,
        ..Default::default()
    };
    let mut t = ExpertResidencyTracker::new(cfg.clone()).unwrap();
    assert!(!t.has_prompt_hot_fill_candidates(false));
    assert!(!t.has_prompt_hot_fill_candidates(true));
    let mut swaps = Vec::new();
    t.plan_prompt_hot_fill(0, 4, &mut swaps, false).unwrap();
    assert_eq!(swaps, Vec::new());

    dec_n(&mut t, 3, &[5], 1, 1);
    assert!(t.has_prompt_hot_fill_candidates(false));
    t.plan_prompt_hot_fill(0, 4, &mut swaps, false).unwrap();
    assert_eq!((swaps.len(), swaps[0].promote_expert), (1, 5));

    let mut pt = ExpertResidencyTracker::new(cfg).unwrap();
    pref_n(&mut pt, 9, &[6], 1);
    assert!(pt.has_prompt_hot_fill_candidates(false));
    pt.plan_prompt_hot_fill(0, 4, &mut swaps, false).unwrap();
    assert_eq!((swaps.len(), swaps[0].promote_expert), (1, 6));
}

#[test]
fn cold_start_heuristic_seed_enables_short_prompt_fill_and_adaptive_round_budget() {
    assert_eq!(prompt_fill_swap_budget(101, 256, false), 8);
    assert_eq!(prompt_fill_swap_budget(101, 256, true), 24);
    assert_eq!(prompt_fill_swap_budget(101, 4_096, true), 32);
    assert_eq!(prompt_fill_swap_budget(10, 256, true), 5);

    let cfg = ExpertResidencyConfig {
        num_layers: 1,
        num_experts: 8,
        hot_capacity: 2,
        ..Default::default()
    };
    let order = [0u32, 1, 2, 3, 4, 5, 6, 7];

    let mut persisted = ExpertResidencyTracker::new(cfg.clone()).unwrap();
    persisted.init_hot_order(0, &order).unwrap();
    assert!(!persisted.is_cold_warmup());
    assert_eq!(persisted.freq(0, 0).unwrap(), 16);
    pref_n(&mut persisted, 8, &[0, 5], 2);
    assert!(!persisted.has_prompt_hot_fill_candidates(false));

    let mut cold = ExpertResidencyTracker::new(cfg).unwrap();
    cold.init_heuristic_hot_order(0, &order).unwrap();
    assert!(cold.is_cold_warmup());
    check_freqs(&cold, 0, &[(0, 0), (1, 0)]);
    pref_n(&mut cold, 8, &[0, 5], 2);
    assert!(cold.has_prompt_hot_fill_candidates(false));
    let mut swaps = Vec::new();
    cold.plan_prompt_hot_fill(0, 2, &mut swaps, false).unwrap();
    assert_eq!(swaps.len(), 1);
    assert_eq!((swaps[0].promote_expert, swaps[0].evict_expert), (5, 1));

    assert_eq!(cold.adaptive_round_swap_budget(2), 2);
    cold.record_decode_round(0, &[0, 2, 3, 4, 5], 1, 5).unwrap();
    assert_eq!(
        cold.adaptive_round_swap_budget(2),
        COLD_START_DEEP_ROUND_SWAPS
    );
    cold.record_decode_round(0, &[0, 1, 0, 1, 0], 1, 5).unwrap();
    assert_eq!(
        cold.adaptive_round_swap_budget(2),
        COLD_START_WARM_ROUND_SWAPS
    );
    cold.record_decode_round(0, &[0, 1, 0, 1, 0], 1, 5).unwrap();
    assert_eq!(cold.adaptive_round_swap_budget(2), 2);
    assert!(!cold.is_cold_warmup());
}

proptest! {
    #[test]
    fn waterfill_and_nonuniform_caps_preserve_exact_slot_sum_and_bounds(
        weights in prop::collection::vec(0.01f32..10.0, 1..24),
        min_cap in 0u32..32,
        span in 0u32..64,
        total_slots in 0u64..2000,
    ) {
        let max_cap = min_cap + span;
        let n = weights.len() as u64;
        let expected = total_slots.clamp(n * u64::from(min_cap), n * u64::from(max_cap));
        let caps = compute_nonuniform_layer_caps(&weights, total_slots, min_cap, max_cap).unwrap();
        prop_assert_eq!(caps.len(), weights.len());
        prop_assert_eq!(caps.iter().map(|&c| u64::from(c)).sum::<u64>(), expected);
        prop_assert!(caps.iter().all(|&c| (min_cap..=max_cap).contains(&c)));
    }
}
