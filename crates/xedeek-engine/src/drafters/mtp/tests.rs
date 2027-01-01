use super::*;
use crate::models::compiled::CompiledLoadOptions;
use crate::policy::{SpecGateState, SpecRuntimeGateConfig};
use std::path::PathBuf;

#[test]
fn mtp_adaptive_k_controller_steps_probes_and_circuit_breaks() {
    let mut ctrl = MtpAdaptiveKController::new(AdaptiveKMode::Calibrated, 3).with_gate_config(
        SpecRuntimeGateConfig {
            max_k: 3,
            min_k: 1,
            baseline_itl_ms: Some(7.65),
            min_warmup_rounds: 2,
            consec_zero_trip: 3,
            cooldown_steps: 4,
            max_reprobe_failures: 1,
            ..SpecRuntimeGateConfig::default()
        },
    );
    assert!(ctrl.is_enabled());
    let (budget, is_probe) = ctrl.plan_max_k(3);
    assert!((1..=3).contains(&budget) && !is_probe);

    let mut s = MtpDraftSession::new();
    assert_eq!(
        ctrl.evaluate_step(&mut s, 0.95, 3),
        DraftStepDecision::Continue
    );
    assert_ne!(
        ctrl.evaluate_step(&mut s, 0.01, 3),
        DraftStepDecision::Continue
    );

    // 4 consecutive zero-acceptance slow rounds trip the circuit breaker into bypass.
    ctrl.observe_spec_round(&[0.9, 0.9, 0.9], 0, 1.5, 3.0, 2, 16.0, false);
    ctrl.observe_spec_round(&[0.9, 0.9, 0.9], 0, 1.5, 3.0, 2, 16.0, false);
    ctrl.observe_spec_round(&[0.9, 0.9, 0.9], 0, 1.5, 3.0, 2, 16.0, false);
    ctrl.observe_spec_round(&[0.9, 0.9, 0.9], 0, 1.5, 3.0, 2, 16.0, false);
    assert!(matches!(
        ctrl.gate_state(),
        SpecGateState::CircuitOpen { .. } | SpecGateState::Disabled
    ));
    assert_eq!(ctrl.plan_max_k(3).0, 0);
    ctrl.observe_bypass_round(7.65, true);
}

#[test]
#[ignore = "requires live Arc A770 GPU and embedded MTP model"]
fn mtp_resumes_after_local_kv_exhaustion() -> Result<(), EngineError> {
    let root = PathBuf::from(std::env::var_os("XEDEEK_TEST_MODEL_DIR").expect("model root"));
    let path = root.join("qwen4-35b-a3b");
    let opts = CompiledLoadOptions {
        hot_experts_per_layer: Some(128),
        enable_eplb: false,
        ..CompiledLoadOptions::default()
    };
    let mut model = CompiledEngine::load(&path, &opts)?;
    let prompt = [100; crate::kv::KV_PAGE_TOKENS];
    let mtp = EmbeddedMtpRunner::load_for_model(&mut model, &path, prompt.len())?;
    assert_eq!(mtp.remaining_ctx(), prompt.len());
    let mut decoder = SpeculativeDecoder {
        mtp: Box::new(mtp),
        mtp_ctrl: Box::new(MtpAdaptiveKController::new(AdaptiveKMode::Off, 1)),
        vws: VerifyWorkspace::new(),
        lookup: crate::policy::PromptLookupIndex::new(),
        use_prompt_lookup: false,
    };
    let (ids, stats) = decoder.generate(&mut model, &prompt, 16, -1, &SamplingParams::greedy())?;
    assert_eq!(ids.len(), 16);
    assert!(stats.k_choice_counts[0] > 0 && stats.k_choice_counts[1] > 1);
    Ok(())
}

#[test]
#[ignore = "requires live Arc A770 GPU and embedded MTP model"]
fn mtp_streams_the_full_vocab_first_draw_but_caches_the_target_argmax() -> Result<(), EngineError> {
    let dir = PathBuf::from(std::env::var_os("XEDEEK_TEST_MODEL_DIR").expect("model root"))
        .join("qwen4-35b-a3b");
    let opts = CompiledLoadOptions {
        hot_experts_per_layer: Some(128),
        enable_eplb: false,
        ..CompiledLoadOptions::default()
    };
    let mut model = CompiledEngine::load(&dir, &opts)?;
    let mut spec = SpeculativeDecoder::new(&mut model, &dir, SpecDecodeConfig::default())?;
    let prompt: [i32; 16] = std::array::from_fn(|i| 100 + i as i32);
    let sampling = SamplingParams {
        temperature: 3.0,
        seed: 42,
        ..SamplingParams::greedy()
    };
    let (argmax, logits) = model.prefill_dhc_with_hc(&prompt, 0, true, true, |_, _, _| Ok(()))?;
    let (first, _) = spec.generate(&mut model, &prompt, 1, -1, &sampling)?;
    let mut logits = logits.unwrap();
    let score = logits[first[0] as usize];
    let (_, cutoff, _) = logits.select_nth_unstable_by(63, |a, b| b.total_cmp(a));
    assert!(score < *cutoff);

    let (direct, stats) =
        spec.generate_stream(&mut model, &prompt, 4, first[0], &sampling, |_| true)?;
    assert_eq!((direct, stats.verify_rounds), (first.clone(), 0));
    let mut streamed = Vec::new();
    let cache_plan = PromptCachePlan::default();
    let req = GenerateRequest {
        prompt_ids: prompt.to_vec(),
        cache_plan: cache_plan.clone(),
        max_tokens: 4,
        eos_id: -1,
        stop_token_ids: first.clone(),
        sampling,
        multimodal_inputs: Vec::new(),
    };
    let CustomSpecRunOutcome::Finished(out) = spec.run_interruptible(
        &mut model,
        &req,
        4,
        &mut |batch| {
            streamed.extend_from_slice(batch);
            true
        },
        &mut || false,
    )?
    else {
        unreachable!("non-interruptible run never yields");
    };
    let (hit, _, _) = model.prefix_begin_spec_slot0(&prompt, &cache_plan, true)?;
    assert_eq!(
        (
            streamed,
            out.generated,
            out.stats.cancelled,
            out.stats.verify_rounds
        ),
        (first.clone(), first, false, 0)
    );
    assert_eq!(
        (hit.cached_tokens, hit.exact_next_token),
        (prompt.len(), Some(argmax))
    );
    Ok(())
}
