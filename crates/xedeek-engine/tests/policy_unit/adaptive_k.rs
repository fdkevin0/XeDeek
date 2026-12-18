//! Unit and property tests for [`AdaptiveKController`], [`MedianRing`], and [`dflash2_survival_cutoff`].

use proptest::prelude::*;
use std::str::FromStr;
use xedeek_engine::policy::{
    dflash2_survival_cutoff, truncate_draft_by_confidence, AdaptiveKConfig, AdaptiveKController,
    AdaptiveKMode, MedianRing,
};

const MAX_K: usize = AdaptiveKController::MAX_K;

fn approx(a: f64, b: f64, eps: f64) {
    assert!((a - b).abs() <= eps * b.abs().max(1.0), "{a} != {b}");
}

fn new_ctrl(mode: AdaptiveKMode, base_k: usize) -> AdaptiveKController {
    AdaptiveKController::new(AdaptiveKConfig {
        mode,
        base_k,
        ..Default::default()
    })
}

fn cal_ctrl(base_k: usize, min_k: usize, max_k: usize, buckets: &[usize]) -> AdaptiveKController {
    let mut candidate_buckets = [0usize; 7];
    candidate_buckets[..buckets.len()].copy_from_slice(buckets);
    AdaptiveKController::new(AdaptiveKConfig {
        mode: AdaptiveKMode::Calibrated,
        base_k,
        min_k,
        max_k,
        cooldown_rounds: 0,
        candidate_buckets,
        num_candidate_buckets: buckets.len(),
        ..Default::default()
    })
}

fn obs_n(c: &mut AdaptiveKController, n: usize, r: (i32, i32, f64, f64, bool)) {
    for _ in 0..n {
        c.observe_neural_round(r.0, r.1, r.2, r.3, r.4);
    }
}

fn obs_seq(c: &mut AdaptiveKController, n: usize, rs: &[(i32, i32, f64, f64, bool)]) {
    for _ in 0..n {
        for &(pk, acc, d, v, all) in rs {
            c.observe_neural_round(pk, acc, d, v, all);
        }
    }
}

fn timings(c: &mut AdaptiveKController, n: usize, xs: &[(usize, f64)]) {
    for _ in 0..n {
        for &(m, ms) in xs {
            c.observe_neural_round((m - 1) as i32, 1, 0.0, ms, false);
        }
    }
}

fn push_ring<const N: usize>(r: &mut MedianRing<N>, xs: &[f64]) {
    for &x in xs {
        r.push(x);
    }
}

fn prior_expected_emitted(k: usize, p: f64) -> f64 {
    AdaptiveKController::new(AdaptiveKConfig {
        prior_accept_p: p,
        ..Default::default()
    })
    .expected_emitted(k)
}

fn check_prop(
    base_k: usize,
    min_k: usize,
    max_k: usize,
    rounds: Vec<(i32, i32, f64, f64, bool)>,
) -> Result<(), TestCaseError> {
    let mut c = AdaptiveKController::new(AdaptiveKConfig {
        mode: AdaptiveKMode::Calibrated,
        base_k,
        min_k,
        max_k,
        cooldown_rounds: 1,
        ..Default::default()
    });
    for (pk, acc, d, v, all) in rounds {
        c.observe_neural_round(pk, acc, d, v, all);
        prop_assert!((1..=MAX_K).contains(&c.select_k(MAX_K)));
        let s = c.rls_slope_ms();
        prop_assert!(s.is_finite() && (1.0..=15.0).contains(&s));
        prop_assert_eq!(c.select_k(1), 1);
    }
    Ok(())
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
    let mut r: MedianRing<5> = MedianRing::new();
    assert!(r.is_empty());
    approx(r.median(), 0.0, 1e-12);
    push_ring(&mut r, &[0.0, -5.0, f64::NAN, f64::INFINITY]);
    assert!(r.is_empty());

    r.push(250.0);
    assert_eq!(r.count(), 1);
    approx(r.median(), 250.0, 1e-12);
    r.push(22.0);
    approx(r.median(), 136.0, 1e-12);
    r.push(23.0);
    approx(r.median(), 23.0, 1e-12);
    push_ring(&mut r, &[21.0, 22.5]);
    assert_eq!(r.count(), 5);
    approx(r.median(), 22.5, 1e-12);
    r.push(21.5);
    assert_eq!(r.count(), 5);
    approx(r.median(), 22.0, 1e-12);
}

#[test]
fn expected_emitted_matches_geometric_closed_form() {
    approx(prior_expected_emitted(0, 0.8), 1.0, 1e-12);
    approx(prior_expected_emitted(4, 0.0), 1.0, 1e-12);
    approx(prior_expected_emitted(4, 1.0), 5.0, 1e-12);
    approx(prior_expected_emitted(7, 1.0), 8.0, 1e-12);
    approx(prior_expected_emitted(2, 0.5), 1.75, 1e-12);
    approx(prior_expected_emitted(4, 0.8), 3.3616, 1e-12);
}

#[test]
fn mode_off_and_streak_reproduce_upshift_and_dropback() {
    let mut off = new_ctrl(AdaptiveKMode::Off, 4);
    obs_n(&mut off, 4, (4, 4, 4.0, 20.0, true));
    assert_eq!(off.select_k(10), 4);
    assert_eq!(off.select_k(2), 2);

    let mut s = new_ctrl(AdaptiveKMode::Streak, 4);
    s.observe_neural_round(4, 4, 0.0, 25.0, true);
    assert_eq!(s.select_k(MAX_K), 4);
    s.observe_neural_round(4, 4, 0.0, 25.0, true);
    assert_eq!(s.select_k(MAX_K), 4);
    s.observe_neural_round(4, 4, 0.0, 25.0, true);
    assert_eq!(s.select_k(MAX_K), 7);
    assert_eq!(s.select_k(6), 4);
    assert_eq!(s.select_k(7), 7);

    s.observe_neural_round(7, 4, 0.0, 30.0, false);
    assert_eq!(s.select_k(MAX_K), 7);
    s.observe_neural_round(7, 3, 0.0, 30.0, false);
    assert_eq!(s.select_k(MAX_K), 4);

    obs_n(&mut s, 2, (4, 4, 0.0, 25.0, true));
    s.observe_lookup_round(0);
    s.observe_neural_round(4, 4, 0.0, 25.0, true);
    assert_eq!(s.select_k(MAX_K), 4);
}

#[test]
fn calibrated_controller_upshift_cooldown_downshift_and_rls() {
    let mut c = AdaptiveKController::new(AdaptiveKConfig {
        mode: AdaptiveKMode::Calibrated,
        cooldown_rounds: 2,
        prior_accept_p: 0.70,
        ..Default::default()
    });
    c.observe_neural_round(4, 4, 2.0, 60.0, true);
    assert_eq!(c.select_k(MAX_K), 7);
    c.observe_neural_round(7, 0, 3.5, 70.0, false);
    assert_eq!(c.select_k(MAX_K), 7);
    c.observe_neural_round(7, 0, 3.5, 70.0, false);
    assert_eq!(c.select_k(MAX_K), 7);
    obs_n(&mut c, 10, (7, 0, 3.5, 70.0, false));
    assert_eq!(c.select_k(MAX_K), 2);
}

#[test]
fn huber_clamped_rls_resists_spikes_and_confounding() {
    let mut c = cal_ctrl(5, 3, 7, &[3, 5, 7]);
    // V(M) = 22.0 + 5.42 * M
    obs_seq(
        &mut c,
        1,
        &[
            (5, 4, 3.0, 54.52, false),
            (7, 6, 3.0, 65.36, false),
            (3, 3, 3.0, 43.68, true),
            (7, 6, 3.0, 65.36, false),
            (3, 3, 3.0, 43.68, true),
            (7, 6, 3.0, 65.36, false),
            (5, 4, 3.0, 54.52, false),
        ],
    );
    approx(c.rls_slope_ms(), 5.42, 1e-4);

    // +250ms OS-preemption spike rejected by 1.75x stall gate; sub-1.75x bounded by Huber delta 10ms.
    c.observe_neural_round(3, 1, 3.0, 293.68, false);
    approx(c.rls_slope_ms(), 5.42, 1e-4);
    c.observe_neural_round(3, 1, 3.0, 73.68, false);
    assert!(c.rls_slope_ms() > 4.3 && c.rls_slope_ms() < 5.42);

    // Cross-question baseline shift immunity.
    let mut c2 = cal_ctrl(5, 3, 7, &[3, 5, 7]);
    timings(&mut c2, 1, &[(4, 32.8), (6, 39.2), (8, 45.6)]);
    c2.reset_for_request();
    timings(&mut c2, 1, &[(4, 77.8), (6, 84.2), (8, 90.6)]);
    c2.reset_for_request();
    timings(&mut c2, 1, &[(6, 54.2), (8, 60.6), (4, 47.8)]);
    approx(c2.rls_slope_ms(), 3.2, 1e-4);
}

#[test]
fn jensen_unbiased_expected_emitted_and_survival_cutoff() {
    let mut c = cal_ctrl(5, 3, 7, &[2, 3, 5, 7]);
    obs_seq(
        &mut c,
        2,
        &[
            (5, 5, 3.0, 75.0, true),
            (5, 1, 3.0, 75.0, false),
            (5, 1, 3.0, 75.0, false),
            (5, 1, 3.0, 75.0, false),
        ],
    );
    // Pooled p = (0.75 * 4 + 16) / (4 + 22) ~= 0.7308; Jensen-unbiased mixture strictly exceeds it.
    let p_pool = (0.75 * 4.0 + 16.0) / (4.0 + 22.0);
    assert!(c.expected_emitted(7) > prior_expected_emitted(7, p_pool));
    assert!(c.select_k(MAX_K) >= 5);

    let mut surv = AdaptiveKController::new(AdaptiveKConfig {
        mode: AdaptiveKMode::Calibrated,
        prior_accept_p: 1.0,
        ..Default::default()
    });
    obs_seq(
        &mut surv,
        3,
        &[(3, 3, 10.0, 40.0, true), (1, 1, 10.0, 32.0, true)],
    );
    assert!((f64::from(dflash2_survival_cutoff(&surv, 1, 0.05)) - 3.0 * 2.0 / 42.0).abs() < 1e-5);
    surv.observe_neural_round(3, 3, 10.0, 40.0, true);
    let cutoff = dflash2_survival_cutoff(&surv, 3, 0.05);
    assert!((cutoff - 0.15).abs() < 1e-5);
    assert_eq!(truncate_draft_by_confidence(&[0.8, 0.2, 0.7], cutoff, 1), 2);
}

#[test]
fn survival_cutoff_resists_inflated_rls_slope_and_draft_k_buckets() {
    let mut c = AdaptiveKController::new(AdaptiveKConfig {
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
    obs_n(&mut c, 4, (4, 2, 2.94, 71.56, false));
    let cutoff = dflash2_survival_cutoff(&c, 4, 0.05);
    assert!(
        cutoff <= 0.15,
        "inflated rls_slope_ms=14.05 blew up cutoff={cutoff}"
    );
    assert_eq!(
        truncate_draft_by_confidence(&[0.70, 0.65, 0.65, 0.65], cutoff, 2),
        4
    );

    let mut c5 = AdaptiveKController::new(AdaptiveKConfig::for_draft_k(
        AdaptiveKMode::Calibrated,
        5,
        8,
    ));
    assert_eq!(c5.select_k(MAX_K), 5);
    obs_n(&mut c5, 10, (5, 0, 3.0, 70.0, false));
    assert_eq!(c5.select_k(MAX_K), 4);

    let mut c7 = AdaptiveKController::new(AdaptiveKConfig::for_draft_k(
        AdaptiveKMode::Calibrated,
        7,
        8,
    ));
    assert_eq!(c7.select_k(MAX_K), 7);
    obs_n(&mut c7, 10, (7, 0, 3.0, 70.0, false));
    assert_eq!(c7.select_k(MAX_K), 4);
}

#[test]
fn verify_slope_override_takes_precedence() {
    let mut c = AdaptiveKController::new(AdaptiveKConfig {
        mode: AdaptiveKMode::Calibrated,
        base_k: 5,
        verify_slope_override: 4.25,
        ..Default::default()
    });
    approx(c.rls_slope_ms(), 4.25, 1e-12);
    timings(&mut c, 3, &[(3, 80.0), (8, 130.0)]);
    approx(c.rls_slope_ms(), 4.25, 1e-12);
}

#[test]
fn budgeted_observe_prevents_post_truncation_poisoning_and_sample0_spike() {
    let mut c = cal_ctrl(5, 4, 5, &[4, 5]);
    c.observe_neural_round_budgeted(5, 2, 2, 2.0, 400.0, true);
    c.observe_neural_round_budgeted(5, 2, 1, 2.0, 35.0, false);
    assert_eq!(c.k_choice_counts()[5], 2);
    assert_eq!(c.k_choice_counts()[2], 0);
    assert_eq!(c.k_choice_counts()[1], 0);
    assert_eq!(c.bucket_median_round_ms(5), 0.0);
    assert_eq!(c.bucket_median_round_ms(2), 0.0);

    obs_seq(
        &mut c,
        4,
        &[(4, 3, 2.0, 39.0, false), (5, 4, 2.0, 41.0, false)],
    );
    assert!(
        c.rls_slope_ms() < 3.0,
        "unexpected inflated slope {}",
        c.rls_slope_ms()
    );
    assert!(c.bucket_median_round_ms(5) > 0.0);
}

proptest! {
    #[test]
    fn adaptive_k_bounds_and_rls_clamps_hold_for_arbitrary_inputs(
        base_k in 1usize..=7,
        min_k in 1usize..=7,
        max_k in 1usize..=7,
        rounds in prop::collection::vec((0i32..=9, 0i32..=9, 0.0f64..100.0, 0.1f64..300.0, any::<bool>()), 1..40),
    ) {
        check_prop(base_k, min_k, max_k, rounds)?;
    }
}
