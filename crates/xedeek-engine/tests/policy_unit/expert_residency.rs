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

fn build_zipf_cdf(num_experts: usize, shift: f64, alpha: f64) -> Vec<f64> {
    let mut cdf = Vec::with_capacity(num_experts);
    let mut sum = 0.0;
    for r in 0..num_experts {
        sum += 1.0 / ((r as f64) + shift).powf(alpha);
        cdf.push(sum);
    }
    cdf
}

fn sample_distinct_top_k(
    rng: &mut ChaCha20Rng,
    cdf: &[f64],
    rank_to_expert: &[u32],
    out_ids: &mut [i32],
) {
    let max_cdf = *cdf.last().unwrap();
    let mut picked = 0usize;
    while picked < out_ids.len() {
        let u = rng.random::<f64>() * max_cdf;
        let r = cdf.partition_point(|&v| v < u).min(cdf.len() - 1);
        let eid = rank_to_expert[r] as i32;
        if !out_ids[..picked].contains(&eid) {
            out_ids[picked] = eid;
            picked += 1;
        }
    }
}

fn plan_and_commit_decode(
    tracker: &mut ExpertResidencyTracker,
    layer_idx: u32,
    swaps: &mut Vec<SwapDecision>,
) {
    tracker.plan_rebalance(layer_idx, swaps).unwrap();
    for &sw in swaps.iter() {
        tracker.commit_swap(&sw, false).unwrap();
    }
}

fn run_round_rebalance_48l(
    tracker: &mut ExpertResidencyTracker,
    step_id: u64,
    max_swaps_per_step: u32,
    layer_cursor: &mut u32,
    scratch: &mut Vec<SwapDecision>,
) -> u32 {
    let num_layers = tracker.num_layers();
    let mut total_emitted = 0u32;
    for l in 0..num_layers {
        let scheduled = tracker.step_swaps_scheduled(step_id);
        if scheduled >= max_swaps_per_step {
            break;
        }
        if l < *layer_cursor {
            continue;
        }
        tracker.plan_rebalance(l, scratch).unwrap();
        if scratch.is_empty() {
            if l + 1 >= num_layers {
                *layer_cursor = 0;
            }
            continue;
        }
        let max_emit = (max_swaps_per_step - scheduled) as usize;
        let mut emitted = 0u32;
        for &sw in scratch.iter().take(max_emit) {
            tracker.commit_swap(&sw, false).unwrap();
            emitted += 1;
        }
        if emitted > 0 {
            tracker.record_step_swap(step_id, emitted);
            total_emitted += emitted;
        }
        if scheduled + emitted >= max_swaps_per_step {
            *layer_cursor = (l + 1) % num_layers;
            break;
        }
        if l + 1 >= num_layers {
            *layer_cursor = 0;
        }
    }
    total_emitted
}

fn build_domain_b_order(num_experts: usize) -> Vec<u32> {
    let mut order = Vec::with_capacity(num_experts);
    let mut next_shared = 0u32;
    let mut next_cold_spec = 200u32;
    for r in 0..132u32 {
        if (r & 1) == 0 {
            order.push(next_shared);
            next_shared += 1;
        } else {
            order.push(next_cold_spec);
            next_cold_spec += 1;
        }
    }
    for e in next_cold_spec..(num_experts as u32) {
        order.push(e);
    }
    for e in next_shared..200u32 {
        order.push(e);
    }
    order
}

#[test]
fn init_hot_order_hysteresis_and_halving_saturation() {
    let mut tracker = ExpertResidencyTracker::new(ExpertResidencyConfig {
        num_layers: 2,
        num_experts: 128,
        hot_capacity: 96,
        ..Default::default()
    })
    .unwrap();
    assert_eq!(tracker.slot_of(0, 0).unwrap(), 0);
    assert_eq!(tracker.slot_of(0, 95).unwrap(), 95);
    assert_eq!(tracker.slot_of(0, 96).unwrap(), -1);
    assert_eq!(tracker.freq(0, 0).unwrap(), 0);

    let rev: Vec<u32> = (0..128).rev().collect();
    tracker.init_hot_order(1, &rev).unwrap();
    assert_eq!(tracker.slot_of(1, 127).unwrap(), 0);
    assert_eq!(tracker.slot_of(1, 32).unwrap(), 95);
    assert_eq!(tracker.slot_of(1, 31).unwrap(), -1);
    assert_eq!(tracker.freq(1, 127).unwrap(), 16);
    assert_eq!(tracker.freq(1, 80).unwrap(), 13);
    assert_eq!(tracker.freq(1, 32).unwrap(), 9);
    assert_eq!(tracker.freq(1, 31).unwrap(), 0);

    // 384-step halving and u16::MAX saturation:
    let mut h_tracker = ExpertResidencyTracker::new(ExpertResidencyConfig {
        num_layers: 1,
        num_experts: 8,
        hot_capacity: 4,
        halve_interval: 384,
        ..Default::default()
    })
    .unwrap();
    for _ in 0..383 {
        h_tracker.record_decode_round(0, &[0, 5], 1, 2).unwrap();
    }
    assert_eq!(h_tracker.freq(0, 0).unwrap(), 383);
    h_tracker.record_decode_round(0, &[0, 5], 1, 2).unwrap();
    assert_eq!(h_tracker.step_count(0).unwrap(), 384);
    assert_eq!(h_tracker.freq(0, 0).unwrap(), 192);
    for _ in 0..384 {
        h_tracker.record_decode_round(0, &[0], 1, 1).unwrap();
    }
    assert_eq!(h_tracker.freq(0, 5).unwrap(), 96);
    assert_eq!(h_tracker.freq(0, 0).unwrap(), u16::midpoint(192, 384));
}

#[test]
fn prefill_30k_scan_resistance_sketch_restore_and_two_phase_swap() {
    let cfg = ExpertResidencyConfig {
        num_layers: 4,
        num_experts: 512,
        hot_capacity: 121,
        ..Default::default()
    };
    let mut tracker = ExpertResidencyTracker::new(cfg.clone()).unwrap();
    let order: Vec<u32> = (0..512).collect();
    for l in 0..4 {
        tracker.init_hot_order(l, &order).unwrap();
    }
    for _ in 0..12 {
        tracker
            .record_prefill_token(0, &[0, 120, 300, 301, 302], 0)
            .unwrap();
    }

    let mut sketch = Vec::new();
    tracker.extract_hot_sketch(&mut sketch, 16);
    assert_eq!(sketch.len(), 64);
    assert_eq!(
        &sketch[..6],
        &[0, 120, 300, 301, 302, INVALID_SKETCH_EXPERT]
    );

    let mut restored = ExpertResidencyTracker::new(cfg).unwrap();
    for l in 0..4 {
        restored.init_hot_order(l, &order).unwrap();
    }
    assert_eq!(restored.seed_hot_sketch(&sketch, 16), 3);
    assert_eq!(restored.freq(0, 300).unwrap(), 0);
    assert!(restored.has_prompt_hot_fill_candidates(true));

    let mut swaps = Vec::new();
    restored
        .plan_prompt_hot_fill(0, 8, &mut swaps, true)
        .unwrap();
    assert_eq!(swaps.len(), 3);
    assert_eq!(swaps[0].promote_expert, 300);
    assert_eq!(swaps[0].evict_expert, 119);
    for sw in &swaps {
        restored.commit_swap(sw, true).unwrap();
    }
    assert_eq!(restored.freq(0, 300).unwrap(), 14);
    assert_eq!(restored.stats(0).unwrap().prefill_promotions, 3);

    // Adaptive prompt-fill cap: min(lcap / 2, (prompt_tokens / 128).max(8)), bounded by lcap.
    assert_eq!(adaptive_prompt_fill_swaps(119, 512), 8);
    assert_eq!(adaptive_prompt_fill_swaps(119, 4_096), 32);
    assert_eq!(adaptive_prompt_fill_swaps(119, 32_757), 59);
    assert_eq!(adaptive_prompt_fill_swaps(10, 32_757), 5);
    assert_eq!(adaptive_prompt_fill_swaps(1, 32_757), 0);

    let mut large_fill = ExpertResidencyTracker::new(ExpertResidencyConfig {
        num_layers: 1,
        num_experts: 128,
        hot_capacity: 64,
        hysteresis_ratio: 1.0,
        min_freq_margin: 1,
        ..Default::default()
    })
    .unwrap();
    let cold_24: [i32; 24] = core::array::from_fn(|i| (64 + i) as i32);
    large_fill.record_prefill_token(0, &cold_24, 0).unwrap();
    let cap_32k = adaptive_prompt_fill_swaps(64, 32_757);
    assert_eq!(cap_32k, 32);
    large_fill
        .plan_prompt_hot_fill(0, cap_32k, &mut swaps, false)
        .unwrap();
    assert_eq!(swaps.len(), 24);

    // Two-phase begin_swap / finish_swap.
    let mut async_tracker = ExpertResidencyTracker::new(ExpertResidencyConfig {
        num_layers: 1,
        num_experts: 16,
        hot_capacity: 4,
        halve_interval: 4,
        rebalance_interval: 1,
        max_swaps_per_rebalance: 1,
        ..Default::default()
    })
    .unwrap();
    async_tracker.init_hot_order(0, &[0, 1, 2, 3]).unwrap();
    for _ in 0..3 {
        async_tracker.record_decode_round(0, &[10], 1, 1).unwrap();
    }
    let sw = SwapDecision {
        layer_idx: 0,
        promote_expert: 10,
        evict_expert: 3,
        vram_slot: 3,
        promote_freq: 3,
        evict_freq: 10,
    };
    async_tracker.begin_swap(&sw).unwrap();
    assert_eq!(async_tracker.slot_of(0, 3).unwrap(), -1);
    assert_eq!(async_tracker.slot_of(0, 10).unwrap(), -1);
    async_tracker.record_decode_round(0, &[0], 1, 1).unwrap();
    assert_eq!(async_tracker.freq(0, 10).unwrap(), 1);
    async_tracker.finish_swap(&sw).unwrap();
    assert_eq!(async_tracker.slot_of(0, 10).unwrap(), 3);
    assert_eq!(async_tracker.freq(0, 10).unwrap(), 1);
}

#[test]
fn simulation_ab_48l_zipf_and_cross_domain_switch_and_noisy_anti_thrash() {
    // Simulation (a) + (b) on 48L x 512E:
    let cfg = ExpertResidencyConfig {
        num_layers: 48,
        num_experts: 512,
        hot_capacity: 120,
        ..Default::default()
    };
    let mut tracker = ExpertResidencyTracker::new(cfg.clone()).unwrap();
    let domain_a: Vec<u32> = (0..512).collect();
    for l in 0..48 {
        tracker.init_hot_order(l, &domain_a).unwrap();
    }
    let cdf = build_zipf_cdf(512, 4.0, 1.32);
    let mut rng = ChaCha20Rng::seed_from_u64(20_261_130);
    let mut round_ids = [0i32; 50];
    let mut scratch = Vec::new();
    let mut cursor = 0u32;
    let mut total_swaps = 0u64;

    for r in 0..300u64 {
        for l in 0..48u32 {
            for t in 0..5 {
                sample_distinct_top_k(
                    &mut rng,
                    &cdf,
                    &domain_a,
                    &mut round_ids[t * 10..(t + 1) * 10],
                );
            }
            tracker.record_decode_round(l, &round_ids, 5, 10).unwrap();
        }
        total_swaps += u64::from(run_round_rebalance_48l(
            &mut tracker,
            r + 1,
            8,
            &mut cursor,
            &mut scratch,
        ));
    }
    let (routed, hits) = (0..48u32).fold((0u64, 0u64), |(r, h), l| {
        let st = tracker.stats(l).unwrap();
        (r + st.total_routed, h + st.vram_hits)
    });
    assert!((hits as f64) / (routed as f64) > 0.80);
    assert!((total_swaps as f64) / 300.0 <= 2.0);

    // Simulation (b): sudden cross-domain switch:
    let mut sw_tracker = ExpertResidencyTracker::new(cfg).unwrap();
    for l in 0..48 {
        sw_tracker.init_hot_order(l, &domain_a).unwrap();
    }
    let domain_b = build_domain_b_order(512);
    let mut step_clock = 0u64;
    let mut cursor_b = 0u32;
    for _ in 0..40 {
        step_clock += 1;
        for l in 0..48u32 {
            for t in 0..5 {
                sample_distinct_top_k(
                    &mut rng,
                    &cdf,
                    &domain_a,
                    &mut round_ids[t * 10..(t + 1) * 10],
                );
            }
            sw_tracker
                .record_decode_round(l, &round_ids, 5, 10)
                .unwrap();
        }
        let _ =
            run_round_rebalance_48l(&mut sw_tracker, step_clock, 8, &mut cursor_b, &mut scratch);
    }
    let mut measure = |rounds: usize| -> f64 {
        for l in 0..48u32 {
            sw_tracker.reset_stats(l).unwrap();
        }
        for _ in 0..rounds {
            step_clock += 1;
            for l in 0..48u32 {
                for t in 0..5 {
                    sample_distinct_top_k(
                        &mut rng,
                        &cdf,
                        &domain_b,
                        &mut round_ids[t * 10..(t + 1) * 10],
                    );
                }
                sw_tracker
                    .record_decode_round(l, &round_ids, 5, 10)
                    .unwrap();
            }
            let _ = run_round_rebalance_48l(
                &mut sw_tracker,
                step_clock,
                8,
                &mut cursor_b,
                &mut scratch,
            );
        }
        let (r, h) = (0..48u32).fold((0u64, 0u64), |(ra, ha), l| {
            let st = sw_tracker.stats(l).unwrap();
            (ra + st.total_routed, ha + st.vram_hits)
        });
        (h as f64) / (r as f64)
    };
    let hit_0_50 = measure(10);
    let _ = measure(50);
    let hit_300_500 = measure(40);
    let hit_500_1000 = measure(100);
    assert!(hit_0_50 < 0.60);
    assert!(hit_300_500 > 0.68);
    assert!(hit_500_1000 > 0.76);
    assert!(hit_500_1000 > hit_300_500);

    // Uniform noisy anti-thrashing:
    let mut noisy = ExpertResidencyTracker::new(ExpertResidencyConfig {
        num_layers: 1,
        num_experts: 128,
        hot_capacity: 96,
        ..Default::default()
    })
    .unwrap();
    let id_order: Vec<u32> = (0..128).collect();
    noisy.init_hot_order(0, &id_order).unwrap();
    let mut pool: Vec<i32> = (0..128).collect();
    for _ in 0..640 {
        pool.shuffle(&mut rng);
        noisy.record_decode_round(0, &pool[..8], 1, 8).unwrap();
        plan_and_commit_decode(&mut noisy, 0, &mut scratch);
    }
    assert!(noisy.stats(0).unwrap().decode_promotions <= 8);
    assert!(noisy.stats(0).unwrap().hit_rate() > 0.72);
}

#[test]
fn hardware_formulas_waterfill_and_nonuniform_caps() {
    assert_eq!(parse_sysfs_cache_size_bytes("32768K\n"), 32 * 1024 * 1024);
    assert_eq!(parse_sysfs_cache_size_bytes("96M"), 96 * 1024 * 1024);
    assert_eq!(parse_sysfs_cache_size_bytes("1G"), 1024 * 1024 * 1024);
    assert_eq!(parse_sysfs_cache_size_bytes("65536"), 65536);
    assert_eq!(parse_sysfs_cache_size_bytes("invalid"), 0);

    const MIB: u64 = 1024 * 1024;
    const GIB: u64 = 1024 * MIB;
    assert_eq!(compute_l3_prefetch_experts(0, 2_200_000), 7);
    assert_eq!(compute_l3_prefetch_experts(32 * MIB, 2_176_000), 7);
    assert_eq!(compute_l3_prefetch_experts(32 * MIB, 2_652_897), 6);
    assert_eq!(compute_l3_prefetch_experts(96 * MIB, 2_176_000), 16);
    assert_eq!(compute_l3_prefetch_experts(8 * MIB, 2_652_897), 2);

    let (ple, collapse) = compute_mem_derived_floors(16 * GIB);
    assert_eq!(ple, 4 * GIB);
    assert_eq!(collapse, 6 * GIB);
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
    let wf = compute_greedy_waterfill_caps(&counts, 3, 6, 7, 1, 4, 64);
    assert_eq!(wf, vec![3, 2, 2]);

    let caps = compute_nonuniform_layer_caps(&[0.5, 1.0, 1.5, 3.0], 400, 64, 192).unwrap();
    assert_eq!(caps[0], 64);
    assert!(caps[3] >= caps[2] && caps[2] >= caps[1] && caps[1] >= 64);
    assert_eq!(caps.iter().map(|&c| u64::from(c)).sum::<u64>(), 400);
}

#[test]
fn promoted_slot_hits_before_eviction_tracks_commit_and_async_swaps() {
    let mut tracker = ExpertResidencyTracker::new(ExpertResidencyConfig {
        num_layers: 1,
        num_experts: 8,
        hot_capacity: 2,
        cooldown_steps: 0,
        ..Default::default()
    })
    .unwrap();
    tracker.init_hot_order(0, &[0, 1]).unwrap();

    // Evicting an initial (never-promoted) slot does not increment evicted_promoted_count.
    let sw1 = SwapDecision {
        layer_idx: 0,
        promote_expert: 2,
        evict_expert: 1,
        vram_slot: 1,
        promote_freq: 10,
        evict_freq: 1,
    };
    tracker.commit_swap(&sw1, false).unwrap();
    assert_eq!(tracker.stats(0).unwrap().evicted_promoted_count, 0);
    assert_eq!(tracker.stats(0).unwrap().evicted_promoted_hits_sum, 0);

    // Hit promoted expert 2 (slot 1) 4 times in decode and 1 time in prefill; hit initial expert 0 (slot 0) too.
    tracker.record_decode_round(0, &[0, 2], 1, 2).unwrap();
    tracker.record_decode_round(0, &[2, 0], 1, 2).unwrap();
    tracker.record_decode_round(0, &[2], 1, 1).unwrap();
    tracker.record_decode_round(0, &[2], 1, 1).unwrap();
    tracker.record_prefill_token(0, &[2], 1).unwrap();

    // Evicting promoted slot 1 via begin_swap + finish_swap records 5 hits.
    let sw2 = SwapDecision {
        layer_idx: 0,
        promote_expert: 3,
        evict_expert: 2,
        vram_slot: 1,
        promote_freq: 20,
        evict_freq: 5,
    };
    tracker.begin_swap(&sw2).unwrap();
    assert_eq!(tracker.stats(0).unwrap().evicted_promoted_count, 1);
    assert_eq!(tracker.stats(0).unwrap().evicted_promoted_hits_sum, 5);
    tracker.finish_swap(&sw2).unwrap();

    // Hit newly promoted expert 3 twice, then evict via commit_swap.
    tracker.record_decode_round(0, &[3], 1, 1).unwrap();
    tracker.record_decode_round(0, &[3], 1, 1).unwrap();
    let sw3 = SwapDecision {
        layer_idx: 0,
        promote_expert: 4,
        evict_expert: 3,
        vram_slot: 1,
        promote_freq: 30,
        evict_freq: 10,
    };
    tracker.commit_swap(&sw3, false).unwrap();
    assert_eq!(tracker.stats(0).unwrap().evicted_promoted_count, 2);
    assert_eq!(tracker.stats(0).unwrap().evicted_promoted_hits_sum, 7);
}

#[test]
fn has_prompt_hot_fill_candidates_matches_plan_across_all_modes() {
    let mut tracker = ExpertResidencyTracker::new(ExpertResidencyConfig {
        num_layers: 1,
        num_experts: 8,
        hot_capacity: 2,
        hysteresis_ratio: 1.5,
        min_freq_margin: 2,
        halve_interval: 64,
        ..Default::default()
    })
    .unwrap();

    // Initially zero frequencies -> no candidates in TinyLFU or Sketch mode.
    assert!(!tracker.has_prompt_hot_fill_candidates(false));
    assert!(!tracker.has_prompt_hot_fill_candidates(true));
    let mut swaps = Vec::new();
    tracker
        .plan_prompt_hot_fill(0, 4, &mut swaps, false)
        .unwrap();
    assert_eq!(swaps, Vec::new());

    // Record decode hits on cold expert 5 so TinyLFU hot-fill triggers.
    tracker.record_decode_round(0, &[5], 1, 1).unwrap();
    tracker.record_decode_round(0, &[5], 1, 1).unwrap();
    tracker.record_decode_round(0, &[5], 1, 1).unwrap();
    assert!(tracker.has_prompt_hot_fill_candidates(false));
    tracker
        .plan_prompt_hot_fill(0, 4, &mut swaps, false)
        .unwrap();
    assert_eq!(swaps.len(), 1);
    assert_eq!(swaps[0].promote_expert, 5);

    // Prefill window mode: fresh tracker with prefill block hits on cold expert 6.
    let mut prefill_tracker = ExpertResidencyTracker::new(ExpertResidencyConfig {
        num_layers: 1,
        num_experts: 8,
        hot_capacity: 2,
        hysteresis_ratio: 1.5,
        min_freq_margin: 2,
        halve_interval: 64,
        ..Default::default()
    })
    .unwrap();
    prefill_tracker.record_prefill_token(0, &[6], 1).unwrap();
    prefill_tracker.record_prefill_token(0, &[6], 1).unwrap();
    prefill_tracker.record_prefill_token(0, &[6], 1).unwrap();
    prefill_tracker.record_prefill_token(0, &[6], 1).unwrap();
    prefill_tracker.record_prefill_token(0, &[6], 1).unwrap();
    prefill_tracker.record_prefill_token(0, &[6], 1).unwrap();
    prefill_tracker.record_prefill_token(0, &[6], 1).unwrap();
    prefill_tracker.record_prefill_token(0, &[6], 1).unwrap();
    prefill_tracker.record_prefill_token(0, &[6], 1).unwrap();
    assert!(prefill_tracker.has_prompt_hot_fill_candidates(false));
    prefill_tracker
        .plan_prompt_hot_fill(0, 4, &mut swaps, false)
        .unwrap();
    assert_eq!(swaps.len(), 1);
    assert_eq!(swaps[0].promote_expert, 6);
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
        hysteresis_ratio: 1.5,
        min_freq_margin: 5,
        halve_interval: 384,
        ..Default::default()
    };
    let order = [0u32, 1, 2, 3, 4, 5, 6, 7];

    // Persisted XDHOT02 seed keeps [9..16] priors and resists a short 8-token (2-block) prompt.
    let mut persisted = ExpertResidencyTracker::new(cfg.clone()).unwrap();
    persisted.init_hot_order(0, &order).unwrap();
    assert!(!persisted.is_cold_warmup());
    assert_eq!(persisted.freq(0, 0).unwrap(), 16);
    persisted.record_prefill_token(0, &[0, 5], 2).unwrap();
    persisted.record_prefill_token(0, &[0, 5], 2).unwrap();
    persisted.record_prefill_token(0, &[0, 5], 2).unwrap();
    persisted.record_prefill_token(0, &[0, 5], 2).unwrap();
    persisted.record_prefill_token(0, &[0, 5], 2).unwrap();
    persisted.record_prefill_token(0, &[0, 5], 2).unwrap();
    persisted.record_prefill_token(0, &[0, 5], 2).unwrap();
    persisted.record_prefill_token(0, &[0, 5], 2).unwrap();
    assert!(!persisted.has_prompt_hot_fill_candidates(false));

    // Heuristic cold seed starts at freq=0 so prompt-active expert 5 replaces unobserved slot 1
    // while protecting prompt-active hot slot 0.
    let mut cold = ExpertResidencyTracker::new(cfg).unwrap();
    cold.init_heuristic_hot_order(0, &order).unwrap();
    assert!(cold.is_cold_warmup());
    assert_eq!(cold.freq(0, 0).unwrap(), 0);
    assert_eq!(cold.freq(0, 1).unwrap(), 0);
    cold.record_prefill_token(0, &[0, 5], 2).unwrap();
    cold.record_prefill_token(0, &[0, 5], 2).unwrap();
    cold.record_prefill_token(0, &[0, 5], 2).unwrap();
    cold.record_prefill_token(0, &[0, 5], 2).unwrap();
    cold.record_prefill_token(0, &[0, 5], 2).unwrap();
    cold.record_prefill_token(0, &[0, 5], 2).unwrap();
    cold.record_prefill_token(0, &[0, 5], 2).unwrap();
    cold.record_prefill_token(0, &[0, 5], 2).unwrap();
    assert!(cold.has_prompt_hot_fill_candidates(false));
    let mut swaps = Vec::new();
    cold.plan_prompt_hot_fill(0, 2, &mut swaps, false).unwrap();
    assert_eq!(swaps.len(), 1);
    assert_eq!(swaps[0].promote_expert, 5);
    assert_eq!(swaps[0].evict_expert, 1);

    // Adaptive round swap budget: 8 (< 55% hit) -> 4 (55%..65% hit) -> 2 (>= 65% steady state).
    assert_eq!(cold.adaptive_round_swap_budget(2), 2);
    // 1 hit out of 5 routed (20% < 55%) -> 8 swaps/round.
    cold.record_decode_round(0, &[0, 2, 3, 4, 5], 1, 5).unwrap();
    assert_eq!(
        cold.adaptive_round_swap_budget(2),
        COLD_START_DEEP_ROUND_SWAPS
    );
    // Add 5 hits (6/10 = 60%, in [55%, 65%)) -> 4 swaps/round.
    cold.record_decode_round(0, &[0, 1, 0, 1, 0], 1, 5).unwrap();
    assert_eq!(
        cold.adaptive_round_swap_budget(2),
        COLD_START_WARM_ROUND_SWAPS
    );
    // Add 5 more hits (11/15 = 73.3% >= 65%) -> steady-state 2 swaps/round.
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
        let expected_sum = total_slots.clamp(n * u64::from(min_cap), n * u64::from(max_cap));
        let caps = compute_nonuniform_layer_caps(&weights, total_slots, min_cap, max_cap).unwrap();
        prop_assert_eq!(caps.len(), weights.len());
        prop_assert_eq!(caps.iter().map(|&c| u64::from(c)).sum::<u64>(), expected_sum);
        for &c in &caps {
            prop_assert!(c >= min_cap && c <= max_cap);
        }
    }
}
