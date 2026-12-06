//! Unit and property tests for [`AdaptiveKController`], [`MedianRing`], and [`dflash2_survival_cutoff`].

use proptest::prelude::*;
use std::str::FromStr;
use xedeek_engine::policy::{
    dflash2_survival_cutoff, truncate_draft_by_confidence, AdaptiveKConfig, AdaptiveKController,
    AdaptiveKMode, MedianRing,
};

fn approx(a: f64, b: f64, eps: f64) -> bool {
    (a - b).abs() <= eps * b.abs().max(1.0)
}

#[test]
fn mode_parsing_and_formatting() {
    assert_eq!(AdaptiveKMode::from_str("off").unwrap(), AdaptiveKMode::Off);
    assert_eq!(
        AdaptiveKMode::from_str("streak").unwrap(),
        AdaptiveKMode::Streak
    );
    assert_eq!(
        AdaptiveKMode::from_str("calibrated").unwrap(),
        AdaptiveKMode::Calibrated
    );
    assert_eq!(AdaptiveKMode::Off.as_str(), "off");
    assert_eq!(AdaptiveKMode::Streak.as_str(), "streak");
    assert_eq!(AdaptiveKMode::Calibrated.as_str(), "calibrated");
    assert!(AdaptiveKMode::from_str("invalid").is_err());
}

#[test]
fn median_ring_rejects_outliers_and_invalid_samples() {
    let mut ring: MedianRing<5> = MedianRing::new();
    assert!(ring.is_empty());
    assert!(approx(ring.median(), 0.0, 1e-12));

    ring.push(0.0);
    ring.push(-5.0);
    ring.push(f64::NAN);
    ring.push(f64::INFINITY);
    assert!(ring.is_empty());

    ring.push(250.0);
    assert_eq!(ring.count(), 1);
    assert!(approx(ring.median(), 250.0, 1e-12));

    ring.push(22.0);
    assert!(approx(ring.median(), 136.0, 1e-12));

    ring.push(23.0);
    assert!(approx(ring.median(), 23.0, 1e-12));

    ring.push(21.0);
    ring.push(22.5);
    assert_eq!(ring.count(), 5);
    assert!(approx(ring.median(), 22.5, 1e-12));

    ring.push(21.5);
    assert_eq!(ring.count(), 5);
    assert!(approx(ring.median(), 22.0, 1e-12));
}

#[test]
fn expected_emitted_matches_geometric_closed_form() {
    assert!(approx(
        AdaptiveKController::expected_emitted_for_p(0, 0.8),
        1.0,
        1e-12
    ));
    assert!(approx(
        AdaptiveKController::expected_emitted_for_p(4, 0.0),
        1.0,
        1e-12
    ));
    assert!(approx(
        AdaptiveKController::expected_emitted_for_p(4, 1.0),
        5.0,
        1e-12
    ));
    assert!(approx(
        AdaptiveKController::expected_emitted_for_p(7, 1.0),
        8.0,
        1e-12
    ));
    assert!(approx(
        AdaptiveKController::expected_emitted_for_p(2, 0.5),
        1.75,
        1e-12
    ));
    assert!(approx(
        AdaptiveKController::expected_emitted_for_p(4, 0.8),
        3.3616,
        1e-12
    ));
}

#[test]
fn mode_off_and_streak_reproduce_upshift_and_dropback() {
    let mut off = AdaptiveKController::new(AdaptiveKConfig {
        mode: AdaptiveKMode::Off,
        base_k: 4,
        ..Default::default()
    });
    assert_eq!(off.num_buckets(), 1);
    assert!(off.is_cached_bucket(4));
    assert!(!off.is_cached_bucket(7));
    for _ in 0..4 {
        off.observe_neural_round(4, 4, 4.0, 20.0, true);
    }
    assert_eq!(off.current_k(), 4);
    assert_eq!(off.select_k(10), 4);
    assert_eq!(off.select_k(2), 2);

    let mut streak = AdaptiveKController::new(AdaptiveKConfig {
        mode: AdaptiveKMode::Streak,
        base_k: 4,
        ..Default::default()
    });
    assert_eq!(streak.num_buckets(), 2);
    assert!(streak.is_cached_bucket(4));
    assert!(streak.is_cached_bucket(7));
    assert!(!streak.is_cached_bucket(2));

    streak.observe_neural_round(4, 4, 0.0, 25.0, true);
    assert_eq!(streak.current_k(), 4);
    streak.observe_neural_round(4, 4, 0.0, 25.0, true);
    assert_eq!(streak.current_k(), 4);
    streak.observe_neural_round(4, 4, 0.0, 25.0, true);
    assert_eq!(streak.current_k(), 7);

    assert_eq!(streak.select_k(6), 4);
    assert_eq!(streak.select_k(7), 7);

    streak.observe_neural_round(7, 4, 0.0, 30.0, false);
    assert_eq!(streak.current_k(), 7);
    streak.observe_neural_round(7, 3, 0.0, 30.0, false);
    assert_eq!(streak.current_k(), 4);

    streak.observe_neural_round(4, 4, 0.0, 25.0, true);
    streak.observe_neural_round(4, 4, 0.0, 25.0, true);
    streak.observe_lookup_round(0);
    streak.observe_neural_round(4, 4, 0.0, 25.0, true);
    assert_eq!(streak.current_k(), 4);
}

#[test]
fn calibrated_controller_upshift_cooldown_downshift_and_rls() {
    let mut ctrl = AdaptiveKController::new(AdaptiveKConfig {
        mode: AdaptiveKMode::Calibrated,
        base_k: 4,
        min_k: 2,
        max_k: 7,
        hysteresis: 0.03,
        cooldown_rounds: 2,
        prior_accept_p: 0.70,
        prior_weight: 2.0,
        ..Default::default()
    });
    assert_eq!(ctrl.num_buckets(), 3);
    assert_eq!(ctrl.bucket(0), 2);
    assert_eq!(ctrl.bucket(1), 4);
    assert_eq!(ctrl.bucket(2), 7);

    ctrl.observe_neural_round(4, 4, 2.0, 60.0, true);
    assert_eq!(ctrl.current_k(), 7);
    assert_eq!(ctrl.cooldown_remaining(), 2);

    ctrl.observe_neural_round(7, 0, 3.5, 70.0, false);
    assert_eq!(ctrl.current_k(), 7);
    assert_eq!(ctrl.cooldown_remaining(), 1);

    ctrl.observe_neural_round(7, 0, 3.5, 70.0, false);
    assert_eq!(ctrl.current_k(), 7);
    assert_eq!(ctrl.cooldown_remaining(), 0);

    for _ in 0..10 {
        ctrl.observe_neural_round(7, 0, 3.5, 70.0, false);
    }
    assert_eq!(ctrl.current_k(), 2);
}

#[test]
fn huber_clamped_rls_resists_spikes_and_confounding() {
    let mut ctrl = AdaptiveKController::new(AdaptiveKConfig {
        mode: AdaptiveKMode::Calibrated,
        base_k: 5,
        min_k: 3,
        max_k: 7,
        hysteresis: 0.03,
        cooldown_rounds: 0,
        prior_accept_p: 0.72,
        prior_weight: 2.0,
        candidate_buckets: [3, 5, 7, 0, 0, 0, 0],
        num_candidate_buckets: 3,
        ..Default::default()
    });

    // V(M) = 22.0 + 5.42 * M
    ctrl.observe_neural_round(5, 4, 3.0, 54.52, false);
    ctrl.observe_neural_round(7, 6, 3.0, 65.36, false);
    ctrl.observe_neural_round(3, 3, 3.0, 43.68, true);
    ctrl.observe_neural_round(7, 6, 3.0, 65.36, false);
    ctrl.observe_neural_round(3, 3, 3.0, 43.68, true);
    ctrl.observe_neural_round(7, 6, 3.0, 65.36, false);
    ctrl.observe_neural_round(5, 4, 3.0, 54.52, false);
    assert!(ctrl.verify_rls_ready());
    assert_eq!(ctrl.verify_rls_samples(), 6);
    assert!(approx(ctrl.rls_slope_ms(), 5.42, 1e-4));

    // +250ms OS-preemption spike rejected by 1.75x stall gate.
    ctrl.observe_neural_round(3, 1, 3.0, 293.68, false);
    assert_eq!(ctrl.verify_rls_samples(), 6);
    assert!(approx(ctrl.rls_slope_ms(), 5.42, 1e-4));

    // Sub-1.75x stall bounded by Huber delta 10ms.
    ctrl.observe_neural_round(3, 1, 3.0, 73.68, false);
    assert_eq!(ctrl.verify_rls_samples(), 7);
    assert!(ctrl.rls_slope_ms() > 4.3 && ctrl.rls_slope_ms() < 5.42);

    // Cross-question baseline shift immunity:
    ctrl.reset();
    ctrl.record_verify_timing(4, 32.8);
    ctrl.record_verify_timing(6, 39.2);
    ctrl.record_verify_timing(8, 45.6);
    ctrl.reset_for_request();
    ctrl.record_verify_timing(4, 77.8);
    ctrl.record_verify_timing(6, 84.2);
    ctrl.record_verify_timing(8, 90.6);
    ctrl.reset_for_request();
    ctrl.record_verify_timing(6, 54.2);
    ctrl.record_verify_timing(8, 60.6);
    ctrl.record_verify_timing(4, 47.8);
    assert_eq!(ctrl.verify_rls_samples(), 6);
    assert!(ctrl.verify_rls_ready());
    assert!(approx(ctrl.rls_slope_ms(), 3.2, 1e-4));
}

#[test]
fn jensen_unbiased_expected_emitted_and_survival_cutoff() {
    let mut ctrl = AdaptiveKController::new(AdaptiveKConfig {
        mode: AdaptiveKMode::Calibrated,
        base_k: 5,
        min_k: 3,
        max_k: 7,
        hysteresis: 0.03,
        cooldown_rounds: 0,
        prior_accept_p: 0.72,
        prior_weight: 2.0,
        candidate_buckets: [2, 3, 5, 7, 0, 0, 0],
        num_candidate_buckets: 4,
        ..Default::default()
    });
    assert!(!ctrl.is_cached_bucket(2));

    ctrl.observe_neural_round(5, 5, 3.0, 75.0, true);
    for _ in 0..3 {
        ctrl.observe_neural_round(5, 1, 3.0, 75.0, false);
    }
    ctrl.observe_neural_round(5, 5, 3.0, 75.0, true);
    for _ in 0..3 {
        ctrl.observe_neural_round(5, 1, 3.0, 75.0, false);
    }
    let p_pool = ctrl.estimated_accept_prob();
    let pooled_e7 = AdaptiveKController::expected_emitted_for_p(7, p_pool);
    assert!(ctrl.expected_emitted(7) > pooled_e7);
    assert!(ctrl.utility(7) > ctrl.utility(3));
    assert!(ctrl.current_k() >= 5);

    let mut surv = AdaptiveKController::new(AdaptiveKConfig {
        mode: AdaptiveKMode::Calibrated,
        prior_accept_p: 1.0,
        ..Default::default()
    });
    for _ in 0..3 {
        surv.observe_neural_round(3, 3, 10.0, 40.0, true);
        surv.observe_neural_round(1, 1, 10.0, 32.0, true);
    }
    assert!(!surv.verify_rls_ready());
    assert!((f64::from(dflash2_survival_cutoff(&surv, 1, 0.05)) - 3.0 * 2.0 / 42.0).abs() < 1e-5);
    surv.observe_neural_round(3, 3, 10.0, 40.0, true);
    assert!(surv.verify_rls_ready());
    let cutoff = dflash2_survival_cutoff(&surv, 3, 0.05);
    assert!((cutoff - 0.15).abs() < 1e-5);
    assert_eq!(truncate_draft_by_confidence(&[0.8, 0.2, 0.7], cutoff, 1), 2);
}

#[test]
fn survival_cutoff_resists_inflated_rls_slope_and_draft_k_buckets() {
    let mut inflated = AdaptiveKController::new(AdaptiveKConfig {
        mode: AdaptiveKMode::Calibrated,
        base_k: 5,
        min_k: 4,
        max_k: 5,
        prior_accept_p: 0.45,
        candidate_buckets: [4, 5, 0, 0, 0, 0, 0],
        num_candidate_buckets: 2,
        verify_slope_override: 14.05,
        ..Default::default()
    });
    for _ in 0..4 {
        inflated.observe_neural_round(4, 2, 2.94, 71.56, false);
    }
    let cutoff = dflash2_survival_cutoff(&inflated, 4, 0.05);
    assert!(
        cutoff <= 0.15,
        "inflated rls_slope_ms=14.05 blew up cutoff={cutoff}"
    );
    assert_eq!(
        truncate_draft_by_confidence(&[0.70, 0.65, 0.65, 0.65], cutoff, 2),
        4
    );

    let cfg5 = AdaptiveKConfig::for_draft_k(AdaptiveKMode::Calibrated, 5, 8);
    let ctrl5 = AdaptiveKController::new(cfg5);
    assert_eq!(ctrl5.num_buckets(), 2);
    assert_eq!(ctrl5.bucket(0), 4);
    assert_eq!(ctrl5.bucket(1), 5);
    assert_eq!(ctrl5.current_k(), 5);

    let cfg7 = AdaptiveKConfig::for_draft_k(AdaptiveKMode::Calibrated, 7, 8);
    let ctrl7 = AdaptiveKController::new(cfg7);
    assert_eq!(ctrl7.num_buckets(), 3);
    assert_eq!(ctrl7.bucket(0), 4);
    assert_eq!(ctrl7.bucket(1), 5);
    assert_eq!(ctrl7.bucket(2), 7);
    assert_eq!(ctrl7.current_k(), 7);
}

#[test]
fn verify_slope_override_takes_precedence() {
    let mut ctrl = AdaptiveKController::new(AdaptiveKConfig {
        mode: AdaptiveKMode::Calibrated,
        base_k: 5,
        verify_slope_override: 4.25,
        ..Default::default()
    });
    assert!(approx(ctrl.rls_slope_ms(), 4.25, 1e-12));
    for _ in 0..3 {
        ctrl.record_verify_timing(3, 80.0);
        ctrl.record_verify_timing(8, 130.0);
    }
    assert!(approx(ctrl.rls_slope_ms(), 4.25, 1e-12));
}

#[test]
fn budgeted_observe_prevents_post_truncation_poisoning_and_sample0_spike() {
    let mut ctrl = AdaptiveKController::new(AdaptiveKConfig {
        mode: AdaptiveKMode::Calibrated,
        base_k: 5,
        min_k: 4,
        max_k: 5,
        candidate_buckets: [4, 5, 0, 0, 0, 0, 0],
        num_candidate_buckets: 2,
        cooldown_rounds: 0,
        ..Default::default()
    });
    // Sample 0 paging/compilation spike (400 ms) followed by normal round (35 ms) at k=2.
    ctrl.observe_neural_round_budgeted(5, 2, 2, 2.0, 400.0, true);
    ctrl.observe_neural_round_budgeted(5, 2, 1, 2.0, 35.0, false);
    // Histogram must record planned_k=5 (never truncated verified_k=2 or 1).
    assert_eq!(ctrl.k_choice_counts()[5], 2);
    assert_eq!(ctrl.k_choice_counts()[2], 0);
    assert_eq!(ctrl.k_choice_counts()[1], 0);
    // Truncated rounds must NOT populate round_ms[5] or round_ms[2].
    assert_eq!(ctrl.bucket_median_round_ms(5), 0.0);
    assert_eq!(ctrl.bucket_median_round_ms(2), 0.0);

    // Feed alternating k=4 and k=5 non-truncated rounds with true slope 2.0 ms/tok.
    for _ in 0..4 {
        ctrl.observe_neural_round_budgeted(4, 4, 3, 2.0, 39.0, false);
        ctrl.observe_neural_round_budgeted(5, 5, 4, 2.0, 41.0, false);
    }
    assert!(ctrl.verify_rls_ready());
    // Sample-0 400ms spike must not inflate slope near MAX_RLS_SLOPE_MS (15.0).
    assert!(
        ctrl.rls_slope_ms() < 3.0,
        "unexpected inflated slope {}",
        ctrl.rls_slope_ms()
    );
    assert!(ctrl.bucket_median_round_ms(5) > 0.0);
}

proptest! {
    #[test]
    fn adaptive_k_bounds_and_rls_clamps_hold_for_arbitrary_inputs(
        base_k in 1usize..=7,
        min_k in 1usize..=7,
        max_k in 1usize..=7,
        rounds in prop::collection::vec((0i32..=9, 0i32..=9, 0.0f64..100.0, 0.1f64..300.0, any::<bool>()), 1..40),
    ) {
        let mut ctrl = AdaptiveKController::new(AdaptiveKConfig {
            mode: AdaptiveKMode::Calibrated,
            base_k,
            min_k,
            max_k,
            cooldown_rounds: 1,
            ..Default::default()
        });
        for (pk, acc, d_ms, v_ms, all_acc) in rounds {
            ctrl.observe_neural_round(pk, acc, d_ms, v_ms, all_acc);
            let k = ctrl.current_k();
            prop_assert!((1..=AdaptiveKController::MAX_K).contains(&k));
            let slope = ctrl.rls_slope_ms();
            prop_assert!(slope.is_finite() && (1.0..=15.0).contains(&slope));
            prop_assert!(ctrl.select_k(1) == 1);
        }
    }
}
