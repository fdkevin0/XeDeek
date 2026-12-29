use super::*;
use crate::models::compiled::CompiledLoadOptions;
use crate::policy::{SpecGateState, SpecRuntimeGateConfig};
use crate::spec_driver::{
    initial_recent, run_spec_loop_auto, CoupledSamplingMode, SpecLoopOutcome, SpecLoopState,
};
use std::path::PathBuf;

struct OfflineMtpHarness {
    vocab: usize,
    max_ctx: usize,
    draft_bias: f32,
    synth_verify_ms: f64,
    synth_draft_ms: f64,
    synth_base_ms: f64,
    ctrl: MtpAdaptiveKController,
    round: MtpRoundState,
    bypass_calls: usize,
}

impl OfflineMtpHarness {
    fn new(
        vocab: usize,
        draft_bias: f32,
        ctrl: MtpAdaptiveKController,
        timings: (f64, f64, f64),
    ) -> Self {
        Self {
            vocab,
            max_ctx: 256,
            draft_bias,
            synth_draft_ms: timings.0,
            synth_verify_ms: timings.1,
            synth_base_ms: timings.2,
            ctrl,
            round: MtpRoundState::default(),
            bypass_calls: 0,
        }
    }

    fn target_logits(&self, tok: i32, pos: usize) -> Vec<f32> {
        let mut logits = vec![-12.0f32; self.vocab];
        let a = ((tok.unsigned_abs() as usize * 13 + pos * 5 + 3) % (self.vocab - 4)) + 1;
        let b = ((a + 7) % (self.vocab - 4)) + 1;
        let c = ((a + 19) % (self.vocab - 4)) + 1;
        logits[a] = 3.1;
        logits[b] = 2.5;
        logits[c] = 1.9;
        logits
    }

    fn topk_row(
        &self,
        tok: i32,
        pos: usize,
        bias: f32,
    ) -> ([f32; GPU_VERIFY_TOPK], [i32; GPU_VERIFY_TOPK]) {
        let mut logits = self.target_logits(tok, pos);
        let mut pairs: Vec<(i32, f32)> = logits
            .drain(..)
            .enumerate()
            .map(|(i, v)| (i as i32, v))
            .collect();
        pairs.sort_by(|x, y| y.1.total_cmp(&x.1).then_with(|| x.0.cmp(&y.0)));
        if bias != 0.0 && !pairs.is_empty() {
            pairs[0].1 -= bias;
            pairs.sort_by(|x, y| y.1.total_cmp(&x.1).then_with(|| x.0.cmp(&y.0)));
        }
        let (mut vals, mut ids) = (
            [f32::NEG_INFINITY; GPU_VERIFY_TOPK],
            [0i32; GPU_VERIFY_TOPK],
        );
        for (i, &(id, v)) in pairs.iter().take(GPU_VERIFY_TOPK).enumerate() {
            vals[i] = v;
            ids[i] = id;
        }
        (vals, ids)
    }
}

impl SpecSession for OfflineMtpHarness {
    fn max_ctx(&self) -> usize {
        self.max_ctx
    }

    fn draft_round(
        &mut self,
        ctx: &mut DraftRoundCtx<'_, '_, '_>,
    ) -> Result<Option<DraftedBurst>, EngineError> {
        self.round = MtpRoundState::default();
        let avail_k = MTP_MAX_DRAFT_K
            .min(ctx.rem_gen.saturating_sub(1))
            .min(self.max_ctx.saturating_sub(ctx.cur_pos + 1));
        if avail_k == 0 {
            return Ok(None);
        }
        let (budget_k, is_probe) = self.ctrl.plan_max_k(avail_k);
        self.round.is_probe = is_probe;
        if budget_k == 0 {
            self.round.ctrl_bypass = true;
            return Ok(None);
        }
        ctx.batch[0] = ctx.cur_tok;
        let mut ak = 0usize;
        let mut session = MtpDraftSession::new();
        let mut draft_rec = Vec::new();
        for step in 0..budget_k {
            let prev = ctx.batch[step];
            let (vals, ids) = self.topk_row(prev, ctx.cur_pos + step, self.draft_bias);
            let (tok, prob) = if ctx.coupled.is_some() || ctx.sampler.is_some() {
                sample_mtp_topk_draft(ctx, step, (&vals, &ids), &mut draft_rec, 0)?
            } else {
                (ids[0], 0.92)
            };
            let decision = if self.ctrl.is_enabled() {
                self.ctrl.evaluate_step(&mut session, prob, budget_k)
            } else {
                DraftStepDecision::Continue
            };
            if decision == DraftStepDecision::StopDrop {
                break;
            }
            ctx.batch[step + 1] = tok;
            self.round.round_probs[step] = prob;
            ak = step + 1;
            if decision == DraftStepDecision::StopKeep {
                break;
            }
        }
        self.round.d1_ms = self.synth_draft_ms;
        self.round.d_self_ms = self.synth_draft_ms * ak.saturating_sub(1) as f64;
        self.round.d_self_steps = ak.saturating_sub(1);
        Ok(Some(DraftedBurst {
            k: ak,
            planned_k: budget_k,
            used_lookup: false,
        }))
    }

    fn verify_batch(
        &mut self,
        batch: &[i32],
        pos: usize,
        _greedy: bool,
        vvals: &mut [f32],
        vids: &mut [i32],
    ) -> Result<(), EngineError> {
        for (row, &tok) in batch.iter().enumerate() {
            let (vals, ids) = self.topk_row(tok, pos + row, 0.0);
            let off = row * GPU_VERIFY_TOPK;
            vvals[off..off + GPU_VERIFY_TOPK].copy_from_slice(&vals);
            vids[off..off + GPU_VERIFY_TOPK].copy_from_slice(&ids);
        }
        Ok(())
    }

    fn commit_or_rollback(
        &mut self,
        _commit: &VerifyCommit<'_>,
    ) -> Result<CommitAccounting, EngineError> {
        Ok(CommitAccounting::Split {
            draft_ms: 0.0,
            verify_ms: self.synth_verify_ms,
        })
    }

    fn decode_target_only_step(
        &mut self,
        cur_tok: i32,
        pos: usize,
        _sampler: Option<&mut TokenSampler>,
        _recent: &[i32],
    ) -> Result<i32, EngineError> {
        self.bypass_calls += 1;
        Ok(self.topk_row(cur_tok, pos, 0.0).1[0])
    }

    fn decode_target_only_coupled(
        &mut self,
        cur_tok: i32,
        pos: usize,
        coupled: &mut CoupledSampler,
    ) -> Result<i32, EngineError> {
        self.bypass_calls += 1;
        let mut logits = self.target_logits(cur_tok, pos);
        Ok(coupled.sample_full_logits(pos, &mut logits))
    }

    fn on_spec_round_complete(&mut self, report: &RoundReport, stats: &mut SpeculativeStats) {
        self.ctrl.observe_spec_round(
            &self.round.round_probs[..report.k.min(MTP_MAX_DRAFT_K)],
            report.accepted,
            self.round.d1_ms,
            self.round.d_self_ms,
            self.round.d_self_steps,
            self.synth_verify_ms,
            self.round.is_probe,
        );
        stats.k_choice_counts[report.k.min(stats.k_choice_counts.len() - 1)] += 1;
        stats.total_draft_proposed += report.k;
        stats.total_draft_accepted += report.accepted;
    }

    fn on_target_only_step(
        &mut self,
        _step_ms: f64,
        _emitted_tok: i32,
        _pos_after: usize,
        stats: &mut SpeculativeStats,
    ) {
        self.ctrl
            .observe_bypass_round(self.synth_base_ms, self.round.ctrl_bypass);
        stats.k_choice_counts[0] += 1;
    }
}

fn target_only_coupled_seq(
    vocab: usize,
    prompt: &[i32],
    first_tok: i32,
    max_gen: usize,
    sampling: &SamplingParams,
) -> Vec<i32> {
    let probe = OfflineMtpHarness::new(
        vocab,
        0.0,
        MtpAdaptiveKController::new(AdaptiveKMode::Off, 1),
        (1.0, 1.0, 1.0),
    );
    let mut recent = initial_recent(prompt, sampling, max_gen);
    recent.push(first_tok);
    let mut coupled =
        CoupledSampler::new(sampling.clone(), CoupledSamplingMode::GumbelMax, &recent);
    let mut out = vec![first_tok];
    let (mut cur, mut pos) = (first_tok, prompt.len());
    while out.len() < max_gen {
        let mut logits = probe.target_logits(cur, pos);
        let next = coupled.sample_full_logits(pos, &mut logits);
        out.push(next);
        cur = next;
        pos += 1;
    }
    out
}

fn run_mtp_harness_split(
    harness: &mut OfflineMtpHarness,
    prompt: &[i32],
    first_tok: i32,
    max_gen: usize,
    sampling: &SamplingParams,
    yield_after_rounds: usize,
) -> (Vec<i32>, SpeculativeStats) {
    let mut recent = initial_recent(prompt, sampling, max_gen);
    if !sampling.is_pure_greedy() {
        recent.push(first_tok);
    }
    let mut generated = vec![first_tok];
    let mut stats = SpeculativeStats::default();
    let (mut cur_tok, mut cur_pos) = (first_tok, prompt.len());
    let mut did_yield = false;
    loop {
        let rounds = std::cell::Cell::new(0usize);
        let mut coupled = (!sampling.is_pure_greedy()).then(|| {
            CoupledSampler::new(sampling.clone(), CoupledSamplingMode::GumbelMax, &recent)
        });
        let st = SpecLoopState {
            cur_tok,
            cur_pos,
            max_gen,
            stops: StopTokens::new(-1, &[]),
            sampler: None,
            recent: &mut recent,
            generated: &mut generated,
            stats: &mut stats,
        };
        let (out, next_tok, next_pos) = run_spec_loop_auto(
            harness,
            &mut SpecIndexes::disabled(),
            st,
            coupled.as_mut(),
            |_| {
                rounds.set(rounds.get() + 1);
                true
            },
            || yield_after_rounds > 0 && !did_yield && rounds.get() >= yield_after_rounds,
        )
        .unwrap();
        (cur_tok, cur_pos) = (next_tok, next_pos);
        if out == SpecLoopOutcome::Yielded {
            did_yield = true;
        } else {
            break;
        }
    }
    (generated, stats)
}

#[test]
fn embedded_mtp_coupled_sampling_parity_across_yield_resume_and_gate_circuit_break() {
    let (vocab, prompt, first_tok, max_gen) = (128, [4, 9, 15, 22, 31], 17, 26);
    let sampling = SamplingParams {
        temperature: 1.15,
        top_p: 0.92,
        top_k: 32,
        repetition_penalty: 1.18,
        penalty_window: 24,
        seed: 0x4E57_2026,
        ..SamplingParams::greedy()
    };
    let baseline = target_only_coupled_seq(vocab, &prompt, first_tok, max_gen, &sampling);

    let mut h_yield = OfflineMtpHarness::new(
        vocab,
        0.35,
        MtpAdaptiveKController::new(AdaptiveKMode::Off, 3),
        (0.85, 9.35, 7.65),
    );
    let (gen_yield, stats_yield) =
        run_mtp_harness_split(&mut h_yield, &prompt, first_tok, max_gen, &sampling, 2);
    assert_eq!(gen_yield, baseline);
    assert!(stats_yield.total_draft_accepted > 0);

    let gate_ctrl = MtpAdaptiveKController::new(AdaptiveKMode::Calibrated, 3).with_gate_config(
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
    let mut h_trip = OfflineMtpHarness::new(vocab, 8.0, gate_ctrl, (1.5, 16.0, 7.65));
    let (gen_trip, stats_trip) =
        run_mtp_harness_split(&mut h_trip, &prompt, first_tok, max_gen, &sampling, 0);
    assert_eq!(gen_trip, baseline);
    assert!(h_trip.bypass_calls >= 4);
    assert!(stats_trip.k_choice_counts[0] >= 4);
    assert!(matches!(
        h_trip.ctrl.gate_state(),
        SpecGateState::CircuitOpen { .. } | SpecGateState::Disabled
    ));

    let greedy = SamplingParams::greedy();
    let mut h_greedy_off = OfflineMtpHarness::new(
        vocab,
        0.0,
        MtpAdaptiveKController::new(AdaptiveKMode::Off, 3),
        (0.85, 9.35, 7.65),
    );
    let mut h_greedy_div = OfflineMtpHarness::new(
        vocab,
        6.0,
        MtpAdaptiveKController::new(AdaptiveKMode::Off, 2),
        (0.85, 9.35, 7.65),
    );
    let (g_a, s_a) = run_mtp_harness_split(&mut h_greedy_off, &prompt, first_tok, 16, &greedy, 0);
    let (g_b, _) = run_mtp_harness_split(&mut h_greedy_div, &prompt, first_tok, 16, &greedy, 0);
    assert_eq!(g_a, g_b);
    assert_eq!(s_a.total_draft_accepted, s_a.total_draft_proposed);
}

#[test]
#[ignore = "requires live Arc A770 GPU and embedded MTP model"]
fn mtp_resumes_after_local_kv_exhaustion() -> Result<(), EngineError> {
    let root = PathBuf::from(std::env::var_os("XEDEEK_TEST_MODEL_DIR").expect("model root"));
    let path = root.join("qwen4-35b-a3b");
    let opts = CompiledLoadOptions {
        weight_precision: xedeek_core::model_registry::WeightPrecision::W4,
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
    };
    let (ids, stats) = decoder.generate(&mut model, &prompt, 16, -1, &SamplingParams::greedy())?;
    assert_eq!(ids.len(), 16);
    assert!(stats.k_choice_counts[0] > 0);
    assert!(
        stats.k_choice_counts[1] > 1,
        "K counts {:?}",
        stats.k_choice_counts
    );
    Ok(())
}

#[test]
#[ignore = "requires live Arc A770 GPU and embedded MTP model"]
fn mtp_streams_the_full_vocab_first_draw_but_caches_the_target_argmax() -> Result<(), EngineError> {
    let dir = PathBuf::from(std::env::var_os("XEDEEK_TEST_MODEL_DIR").expect("model root"))
        .join("qwen4-35b-a3b");
    let opts = CompiledLoadOptions {
        weight_precision: xedeek_core::model_registry::WeightPrecision::W4,
        hot_experts_per_layer: Some(128),
        enable_eplb: false,
        ..CompiledLoadOptions::default()
    };
    let mut model = CompiledEngine::load(&dir, &opts)?;
    let mut spec = SpeculativeDecoder::new(&mut model, &dir, SpecDecodeConfig::default())?;
    let prompt = [
        100, 101, 102, 103, 104, 105, 106, 107, 108, 109, 110, 111, 112, 113, 114, 115,
    ];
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
    assert_eq!(direct, first);
    assert_eq!(stats.verify_rounds, 0);
    let mut streamed = Vec::new();
    let cache_plan = PromptCachePlan::default();
    let req = GenerateRequest {
        prompt_ids: prompt.to_vec(),
        cache_plan: cache_plan.clone(),
        max_tokens: 4,
        eos_id: -1,
        stop_token_ids: first.clone(),
        sampling: sampling.clone(),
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
    assert_eq!(streamed, first);
    assert_eq!(out.generated, first);
    assert!(!out.stats.cancelled);
    assert_eq!(out.stats.verify_rounds, 0);
    assert_eq!(hit.cached_tokens, prompt.len());
    assert_eq!(hit.exact_next_token, Some(argmax));
    Ok(())
}
