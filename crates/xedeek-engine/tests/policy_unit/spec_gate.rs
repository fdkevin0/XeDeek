//! Offline unit tests for [`SpecRuntimeGate`] (rolling acceptance + measured ITL feedback gate).

use xedeek_core::{ModelConfig, ModelFamily};
use xedeek_engine::policy::{
    evaluate_spec_roofline, SpecGatePlan, SpecGateState, SpecRooflineInput, SpecRuntimeGate,
    SpecRuntimeGateConfig, SpecStrategy,
};

fn observe_spec_n(
    gate: &mut SpecRuntimeGate,
    n: usize,
    k: usize,
    accepted: usize,
    draft_ms: f64,
    verify_ms: f64,
) {
    for _ in 0..n {
        gate.observe_spec_round(k, accepted, draft_ms, verify_ms);
    }
}

fn observe_ordinary_n(gate: &mut SpecRuntimeGate, n: usize, step_ms: f64) {
    for _ in 0..n {
        gate.observe_ordinary_step(step_ms);
    }
}

#[test]
fn runtime_gate_shrinks_k_then_circuit_breaks_and_recovers_on_reprobe() {
    let mut gate = SpecRuntimeGate::new(SpecRuntimeGateConfig {
        max_k: 4,
        min_k: 2,
        baseline_itl_ms: Some(10.0),
        window_size: 4,
        min_warmup_rounds: 4,
        shrink_speedup_threshold: 1.05,
        trip_speedup_threshold: 0.98,
        recover_speedup_threshold: 1.20,
        consec_zero_trip: 6,
        cooldown_steps: 4,
        max_reprobe_failures: 2,
    });
    assert_eq!(gate.state(), SpecGateState::Active { max_k: 4 });
    assert_eq!(
        gate.plan(7),
        SpecGatePlan::Draft {
            max_k: 4,
            is_probe: false
        }
    );

    // 4 rounds at k=4 with accepted=1 -> emitted=2, round_ms=22ms -> spec_itl=11ms > 10ms (0.91x) -> shrink to 3.
    observe_spec_n(&mut gate, 4, 4, 1, 6.0, 16.0);
    assert_eq!(gate.state(), SpecGateState::Active { max_k: 3 });

    // Still negative ROI at k=3 -> shrink to min_k=2.
    observe_spec_n(&mut gate, 4, 3, 1, 6.0, 16.0);
    assert_eq!(gate.state(), SpecGateState::Active { max_k: 2 });

    // Still negative ROI at min_k=2 -> trip circuit breaker to CircuitOpen(4).
    observe_spec_n(&mut gate, 4, 2, 1, 6.0, 16.0);
    assert_eq!(
        gate.state(),
        SpecGateState::CircuitOpen {
            remaining_cooldown: 4,
            reprobe_failures: 0
        }
    );
    assert_eq!(gate.plan(7), SpecGatePlan::BypassToOrdinary);

    // Ordinary M=1 steps measure live baseline ITL (9.5 ms) and advance cooldown to Reprobe.
    observe_ordinary_n(&mut gate, 3, 9.5);
    assert_eq!(gate.plan(7), SpecGatePlan::BypassToOrdinary);
    gate.observe_ordinary_step(9.5);
    assert_eq!(
        gate.state(),
        SpecGateState::Reprobe {
            reprobe_failures: 0
        }
    );
    assert_eq!(
        gate.plan(7),
        SpecGatePlan::Draft {
            max_k: 2,
            is_probe: true
        }
    );
    assert!((gate.baseline_itl_ms().unwrap() - 9.5).abs() < 1e-6);

    // Successful re-probe (k=2, accepted=2 -> emitted=3, 18ms -> 6ms/tok = 1.58x) restores Active(min_k=2).
    gate.observe_spec_round(2, 2, 3.0, 15.0);
    assert_eq!(gate.state(), SpecGateState::Active { max_k: 2 });

    // Sustained strong speedup + acceptance grows K back up to 3.
    observe_spec_n(&mut gate, 3, 2, 2, 3.0, 15.0);
    assert!(gate.rolling_accept_rate() >= 0.99);
    gate.observe_spec_round(2, 2, 3.0, 15.0);
    assert_eq!(gate.state(), SpecGateState::Active { max_k: 3 });
}

#[test]
fn runtime_gate_cleanly_disables_after_failed_reprobes_or_zero_cooldown() {
    let mut gate = SpecRuntimeGate::new(SpecRuntimeGateConfig {
        max_k: 3,
        min_k: 1,
        baseline_itl_ms: Some(10.0),
        consec_zero_trip: 3,
        cooldown_steps: 2,
        max_reprobe_failures: 2,
        ..SpecRuntimeGateConfig::default()
    });
    // 3 consecutive zero-accept rounds trip immediately even before warmup finishes.
    observe_spec_n(&mut gate, 3, 3, 0, 4.0, 12.0);
    assert_eq!(
        gate.state(),
        SpecGateState::CircuitOpen {
            remaining_cooldown: 2,
            reprobe_failures: 0
        }
    );

    // Cooldown 2 -> Reprobe #1 fails -> backoff cooldown 4 (2 << 1).
    observe_ordinary_n(&mut gate, 2, 10.0);
    assert_eq!(
        gate.state(),
        SpecGateState::Reprobe {
            reprobe_failures: 0
        }
    );
    gate.observe_spec_round(1, 0, 4.0, 12.0);
    assert_eq!(
        gate.state(),
        SpecGateState::CircuitOpen {
            remaining_cooldown: 4,
            reprobe_failures: 1
        }
    );

    // Cooldown 4 -> Reprobe #2 fails -> cleanly Disabled for remainder of request.
    observe_ordinary_n(&mut gate, 4, 10.0);
    gate.observe_spec_round(1, 0, 4.0, 12.0);
    assert_eq!(gate.state(), SpecGateState::Disabled);
    assert_eq!(gate.plan(7), SpecGatePlan::BypassToOrdinary);

    // Request reset re-enables speculation while preserving live baseline ITL.
    gate.reset_for_request();
    assert_eq!(gate.state(), SpecGateState::Active { max_k: 3 });
    assert!((gate.baseline_itl_ms().unwrap() - 10.0).abs() < 1e-6);

    // Zero cooldown cleanly disables on the very first trip.
    let mut one_shot = SpecRuntimeGate::new(SpecRuntimeGateConfig {
        max_k: 2,
        min_k: 1,
        baseline_itl_ms: Some(10.0),
        consec_zero_trip: 2,
        cooldown_steps: 0,
        ..SpecRuntimeGateConfig::default()
    });
    observe_spec_n(&mut one_shot, 2, 2, 0, 5.0, 12.0);
    assert_eq!(one_shot.state(), SpecGateState::Disabled);
}

#[test]
fn runtime_gate_seeds_from_roofline_and_rejects_stall_outliers() {
    let cfg = ModelConfig {
        family: ModelFamily::Qwen38Dense,
        num_hidden_layers: 64,
        hidden_size: 5120,
        intermediate_size: 17_408,
        num_attention_heads: 24,
        num_key_value_heads: 4,
        head_dim: 256,
        vocab_size: 248_320,
        ..ModelConfig::default()
    };
    let verdict = evaluate_spec_roofline(&SpecRooflineInput::from_model_config(
        &cfg,
        SpecStrategy::DFlash2,
        4,
        2 * 1024 * 1024 * 1024,
        15 * 1024 * 1024 * 1024,
    ));
    assert!(verdict.is_allow());
    let mut gate = SpecRuntimeGate::from_roofline(verdict, 4);
    let seeded_base = gate.baseline_itl_ms().unwrap();
    assert!(seeded_base > 10.0 && seeded_base.is_finite());

    // 3 healthy rounds + 1 massive 10x OS stall spike must not drop rolling speedup below 1.0.
    observe_spec_n(&mut gate, 3, 4, 3, 12.0, seeded_base * 1.2);
    gate.observe_spec_round(4, 3, 12.0, seeded_base * 15.0);
    assert_eq!(gate.state(), SpecGateState::Active { max_k: 4 });
    assert!(gate.rolling_speedup().unwrap() > 1.2);

    // Live ordinary stall spike is also filtered after 2 clean M=1 samples.
    observe_ordinary_n(&mut gate, 2, 20.0);
    gate.observe_ordinary_step(500.0);
    assert!((gate.baseline_itl_ms().unwrap() - 20.0).abs() < 1e-6);
}
