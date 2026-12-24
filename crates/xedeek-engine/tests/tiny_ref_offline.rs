//! Offline zero-GPU Tiny CPU Reference Transformer parity & serving invariant suite (Phase 0B).
//!
//! Asserts the three golden correctness invariants from Issue #87 plus multi-slot
//! `ManagedCausalEngine` serving guarantees without requiring an Arc GPU:
//! 1. `chunked_prefill + decode == token-by-token decode`
//! 2. `prefix_cache_hit (L1 & L2 NvmePrefixStore) == cold_prefill`
//! 3. `speculative_greedy == pure_greedy` (and stochastic Leviathan rollback continuity)
//! 4. Multi-slot continuous batching, mid-stream cancellation, logprobs/sampling, and lifecycle RPCs.

#![forbid(unsafe_code)]

mod tiny_ref;

use std::sync::Arc;

use tiny_ref::{
    argmax_id, run_speculative_greedy, run_speculative_stochastic, GreedyDraftPolicy, TinyConfig,
    TinyCpuModel, TinyCpuTarget, TinyWeights, VERIFY_TOPK,
};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;
use xedeek_core::probe::evaluate_f32_differential;
use xedeek_engine::{CausalTarget, ManagedCausalEngine};
use xedeek_runtime::api::{GenerateRequest, InferenceEngine, PromptCachePlan, StopTokens};
use xedeek_runtime::sampler::SamplingParams;

fn make_prompt(len: usize, salt: i32, vocab: usize) -> Vec<i32> {
    (0..len)
        .map(|i| ((i as i32 * 17 + salt * 31 + 5).rem_euclid(vocab as i32 - 4)) + 2)
        .collect()
}

fn greedy_req(prompt_ids: Vec<i32>, max_tokens: usize, eos_id: i32) -> GenerateRequest {
    GenerateRequest {
        prompt_ids,
        cache_plan: PromptCachePlan::default(),
        max_tokens,
        eos_id,
        stop_token_ids: Vec::new(),
        sampling: SamplingParams::greedy(),
        multimodal_inputs: Vec::new(),
    }
}

fn test_rt() -> tokio::runtime::Runtime {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("build tokio runtime")
}

#[test]
fn safetensors_roundtrip_loads_deterministic_non_degenerate_tiny_model() {
    let cfg = TinyConfig::default();
    let (dir_a, weights_a) = TinyWeights::synthetic(cfg, 0x5eed_cafe);
    let weights_reloaded = TinyWeights::load_from_dir(dir_a.path(), cfg);
    let (_dir_b, weights_b) = TinyWeights::synthetic(cfg, 0x5eed_cafe);

    let prompt = make_prompt(24, 1, cfg.vocab_size);
    let mut m_a = TinyCpuModel::new(Arc::new(weights_a), 1);
    let mut m_r = TinyCpuModel::new(Arc::new(weights_reloaded), 1);
    let mut m_b = TinyCpuModel::new(Arc::new(weights_b), 1);

    let la = m_a.forward_chunk_slot(0, &prompt, 0, false).pop().unwrap();
    let lr = m_r.forward_chunk_slot(0, &prompt, 0, false).pop().unwrap();
    let lb = m_b.forward_chunk_slot(0, &prompt, 0, false).pop().unwrap();

    assert_eq!(la.len(), cfg.vocab_size);
    assert!(la.iter().all(|v| v.is_finite()));
    assert_eq!(la, lr, "reloading same safetensors file must be bit-exact");
    assert_eq!(la, lb, "same seed must synthesize bit-exact safetensors");

    // Verify greedy rollout produces non-trivial diverse tokens (not stuck on one constant ID).
    let mut emitted = vec![argmax_id(&la)];
    let mut cur = emitted[0];
    for step in 0..15 {
        let logits = m_a.forward_token_slot(0, cur, prompt.len() + step);
        assert!(logits.iter().all(|v| v.is_finite()));
        cur = argmax_id(&logits);
        emitted.push(cur);
    }
    let unique: std::collections::BTreeSet<i32> = emitted.iter().copied().collect();
    assert!(
        unique.len() >= 4,
        "expected diverse non-degenerate greedy outputs, got {emitted:?}"
    );
}

#[test]
fn golden_invariant_chunked_prefill_plus_decode_matches_token_by_token() {
    let cfg = TinyConfig::default();
    let (_dir, weights) = TinyWeights::synthetic(cfg, 0x1001_u64);
    let weights = Arc::new(weights);
    let prompt = make_prompt(40, 3, cfg.vocab_size);
    let gen_steps = 12usize;

    // 1. Reference: pure token-by-token (M=1) prefill + decode.
    let mut ref_model = TinyCpuModel::new(Arc::clone(&weights), 1);
    let mut ref_prefill_last = Vec::new();
    for (pos, &tok) in prompt.iter().enumerate() {
        ref_prefill_last = ref_model.forward_token_slot(0, tok, pos);
    }
    let mut ref_ids = vec![argmax_id(&ref_prefill_last)];
    let mut ref_step_logits = vec![ref_prefill_last.clone()];
    for step in 0..(gen_steps - 1) {
        let tok = *ref_ids.last().unwrap();
        let logits = ref_model.forward_token_slot(0, tok, prompt.len() + step);
        ref_ids.push(argmax_id(&logits));
        ref_step_logits.push(logits);
    }

    // 2. Single-chunk prefill + decode.
    let mut chunk1 = TinyCpuModel::new(Arc::clone(&weights), 1);
    let c1_last = chunk1
        .forward_chunk_slot(0, &prompt, 0, false)
        .pop()
        .unwrap();
    let diff =
        evaluate_f32_differential(&c1_last, &ref_prefill_last, 1e-5, 0.999_999, "single_chunk");
    assert!(diff.passed, "single-chunk prefill logit drift: {diff:?}");
    let mut c1_ids = vec![argmax_id(&c1_last)];
    for step in 0..(gen_steps - 1) {
        let tok = *c1_ids.last().unwrap();
        let logits = chunk1.forward_token_slot(0, tok, prompt.len() + step);
        let d = evaluate_f32_differential(
            &logits,
            &ref_step_logits[step + 1],
            1e-5,
            0.999_999,
            "single_chunk_decode",
        );
        assert!(d.passed, "step {step} decode logit drift: {d:?}");
        c1_ids.push(argmax_id(&logits));
    }
    assert_eq!(c1_ids, ref_ids);

    // 3. Irregular multi-chunk prefill ([7, 13, 11, 9] = 40) + decode.
    let mut multi = TinyCpuModel::new(Arc::clone(&weights), 1);
    let mut off = 0usize;
    let mut multi_last = Vec::new();
    for chunk_len in [7usize, 13, 11, 9] {
        multi_last = multi
            .forward_chunk_slot(0, &prompt[off..off + chunk_len], off, false)
            .pop()
            .unwrap();
        off += chunk_len;
    }
    assert_eq!(off, prompt.len());
    let d_multi = evaluate_f32_differential(
        &multi_last,
        &ref_prefill_last,
        1e-5,
        0.999_999,
        "multi_chunk",
    );
    assert!(
        d_multi.passed,
        "multi-chunk prefill logit drift: {d_multi:?}"
    );
    let mut multi_ids = vec![argmax_id(&multi_last)];
    for step in 0..(gen_steps - 1) {
        let tok = *multi_ids.last().unwrap();
        let logits = multi.forward_token_slot(0, tok, prompt.len() + step);
        multi_ids.push(argmax_id(&logits));
    }
    assert_eq!(multi_ids, ref_ids);

    // 4. ManagedCausalEngine::forward_greedy_parity end-to-end on the actor thread.
    let engine = ManagedCausalEngine::new(TinyCpuTarget::new(weights, 1));
    let parity = engine
        .forward_greedy_parity(&prompt, gen_steps)
        .expect("forward_greedy_parity");
    assert_eq!(parity.generated_ids, ref_ids);
    let d_actor = evaluate_f32_differential(
        &parity.prefill_last_logits,
        &ref_prefill_last,
        1e-5,
        0.999_999,
        "managed_parity",
    );
    assert!(
        d_actor.passed,
        "ManagedCausalEngine parity logit drift: {d_actor:?}"
    );
}

#[test]
fn golden_invariant_prefix_cache_l1_and_l2_nvme_match_cold_prefill() {
    let cfg = TinyConfig::default();
    let (_model_dir, weights) = TinyWeights::synthetic(cfg, 0x2002_u64);
    let weights = Arc::new(weights);
    let cache_dir = tempfile::tempdir().expect("create nvme prefix cache tempdir");

    // 76-token shared base prompt covering > 1 full KV page (KV_PAGE_TOKENS = 64).
    let base_prompt = make_prompt(76, 7, cfg.vocab_size);
    let gen_steps = 5usize;
    let plan = PromptCachePlan {
        sys_prefix_len: 25,             // unaligned (< 64)
        turn_prefix_len: 64,            // exact page boundary
        explicit_breakpoints: vec![73], // unaligned across page 2
        ..PromptCachePlan::default()
    };

    // Cold reference run on an uncached target for each probe prompt.
    let cold_run = |prompt: &[i32]| -> (Vec<f32>, Vec<i32>) {
        let mut t = TinyCpuTarget::new(Arc::clone(&weights), 1);
        let (restore, logits, ids) =
            t.run_prefix_cached_greedy(prompt, gen_steps, &PromptCachePlan::default(), true);
        assert_eq!(restore.cache_tier, 0);
        assert_eq!(restore.cached_tokens, 0);
        (logits.unwrap(), ids)
    };

    // Prompt A: extends page-aligned 64-token prefix.
    let mut prompt_aligned = base_prompt[..64].to_vec();
    prompt_aligned.extend(make_prompt(8, 19, cfg.vocab_size));

    // Prompt B: extends unaligned 73-token prefix (straddling KV page 0 and KV page 1).
    let mut prompt_unaligned = base_prompt[..73].to_vec();
    prompt_unaligned.extend(make_prompt(6, 23, cfg.vocab_size));

    // Prompt C: extends unaligned 25-token system prefix.
    let mut prompt_short_sys = base_prompt[..25].to_vec();
    prompt_short_sys.extend(make_prompt(10, 29, cfg.vocab_size));

    let (cold_base_logits, cold_base_ids) = cold_run(&base_prompt);
    let (cold_aligned_logits, cold_aligned_ids) = cold_run(&prompt_aligned);
    let (cold_unaligned_logits, cold_unaligned_ids) = cold_run(&prompt_unaligned);
    let (cold_sys_logits, cold_sys_ids) = cold_run(&prompt_short_sys);

    // Populate L1 + L2 NVMe cache by running `base_prompt` with multi-breakpoint plan.
    let mut cached = TinyCpuTarget::new(Arc::clone(&weights), 1).with_nvme_store(cache_dir.path());
    let (r0, l0, ids0) = cached.run_prefix_cached_greedy(&base_prompt, gen_steps, &plan, true);
    assert_eq!(r0.cache_tier, 0);
    assert_eq!(ids0, cold_base_ids);
    assert_eq!(l0.unwrap(), cold_base_logits);
    assert!(
        cached.counters.checkpoint_saves >= 4,
        "expected breakpoints [25, 64, 73] + full prompt saved"
    );

    // L1 exact full-prompt hit (no logits requested -> skips prefill completely).
    let (r_exact, l_exact, ids_exact) = cached.run_prefix_cached_greedy(
        &base_prompt,
        gen_steps,
        &PromptCachePlan::default(),
        false,
    );
    assert_eq!(r_exact.cache_tier, 1);
    assert_eq!(r_exact.cached_tokens, base_prompt.len());
    assert!(l_exact.is_none());
    assert_eq!(ids_exact, cold_base_ids);

    // L1 page-aligned (64), unaligned (73), and short-sys (25) prefix hits.
    for (label, prompt, exp_cached, exp_logits, exp_ids) in [
        (
            "L1-aligned-64",
            &prompt_aligned,
            64usize,
            &cold_aligned_logits,
            &cold_aligned_ids,
        ),
        (
            "L1-unaligned-73",
            &prompt_unaligned,
            73usize,
            &cold_unaligned_logits,
            &cold_unaligned_ids,
        ),
        (
            "L1-unaligned-25",
            &prompt_short_sys,
            25usize,
            &cold_sys_logits,
            &cold_sys_ids,
        ),
    ] {
        let (r, logits, ids) =
            cached.run_prefix_cached_greedy(prompt, gen_steps, &PromptCachePlan::default(), true);
        assert_eq!(r.cache_tier, 1, "{label} expected L1 hit");
        assert_eq!(
            r.cached_tokens, exp_cached,
            "{label} cached_tokens mismatch"
        );
        assert_eq!(ids, *exp_ids, "{label} greedy token mismatch vs cold");
        let diff = evaluate_f32_differential(logits.as_ref().unwrap(), exp_logits, 0.0, 1.0, label);
        assert!(diff.passed, "{label} expected bit-exact logits: {diff:?}");
    }

    // Reopen L2 NvmePrefixStore cold (drops L1, reloads index & .blk files from disk).
    cached.reopen_l2_cold(cache_dir.path());
    for (label, prompt, exp_cached, exp_logits, exp_ids) in [
        (
            "L2-aligned-64",
            &prompt_aligned,
            64usize,
            &cold_aligned_logits,
            &cold_aligned_ids,
        ),
        (
            "L2-unaligned-73",
            &prompt_unaligned,
            73usize,
            &cold_unaligned_logits,
            &cold_unaligned_ids,
        ),
        (
            "L2-unaligned-25",
            &prompt_short_sys,
            25usize,
            &cold_sys_logits,
            &cold_sys_ids,
        ),
    ] {
        let (r, logits, ids) =
            cached.run_prefix_cached_greedy(prompt, gen_steps, &PromptCachePlan::default(), true);
        assert_eq!(r.cache_tier, 2, "{label} expected L2 disk hit");
        assert_eq!(
            r.cached_tokens, exp_cached,
            "{label} cached_tokens mismatch"
        );
        assert_eq!(ids, *exp_ids, "{label} greedy token mismatch vs cold");
        let diff = evaluate_f32_differential(logits.as_ref().unwrap(), exp_logits, 0.0, 1.0, label);
        assert!(
            diff.passed,
            "{label} expected bit-exact restored KV logits: {diff:?}"
        );
    }

    // Also verify L2 exact full-prompt hit after reopening cold from disk.
    cached.reopen_l2_cold(cache_dir.path());
    let (r_l2_exact, _, ids_l2_exact) = cached.run_prefix_cached_greedy(
        &base_prompt,
        gen_steps,
        &PromptCachePlan::default(),
        false,
    );
    assert_eq!(r_l2_exact.cache_tier, 2);
    assert_eq!(r_l2_exact.cached_tokens, base_prompt.len());
    assert_eq!(ids_l2_exact, cold_base_ids);

    // Clearing L1 on an L1-only target must revert cleanly to a cache miss.
    let mut l1_only = TinyCpuTarget::new(weights, 1);
    let _ = l1_only.run_prefix_cached_greedy(&base_prompt, 4, &plan, false);
    l1_only.clear_prefix_cache();
    let (r_after_clear, _, _) =
        l1_only.run_prefix_cached_greedy(&prompt_aligned, 4, &PromptCachePlan::default(), false);
    assert_eq!(r_after_clear.cache_tier, 0);
    assert_eq!(r_after_clear.cached_tokens, 0);
}

#[test]
fn golden_invariant_speculative_greedy_matches_pure_greedy_across_accept_reject_and_stops() {
    let cfg = TinyConfig::default();
    let (_dir, weights) = TinyWeights::synthetic(cfg, 0x3003_u64);
    let weights = Arc::new(weights);
    let prompt = make_prompt(32, 11, cfg.vocab_size);
    let max_gen = 16usize;

    // Pure greedy baseline via ManagedCausalEngine::forward_greedy_parity.
    let engine = ManagedCausalEngine::new(TinyCpuTarget::new(Arc::clone(&weights), 1));
    let pure_greedy = engine
        .forward_greedy_parity(&prompt, max_gen)
        .expect("pure greedy baseline")
        .generated_ids;
    assert_eq!(pure_greedy.len(), max_gen);

    let mut target = TinyCpuTarget::new(Arc::clone(&weights), 1);

    // 1. Oracle drafter (all drafts accepted).
    let oracle_out = run_speculative_greedy(
        &mut target,
        &pure_greedy,
        &prompt,
        max_gen,
        StopTokens::new(-1, &[]),
        GreedyDraftPolicy::Oracle { k: 4 },
    );
    assert_eq!(oracle_out.generated, pure_greedy);
    assert_eq!(oracle_out.total_accepted, oracle_out.total_drafted);
    assert_eq!(oracle_out.rollbacks, 0);

    // 2. Mid-burst mismatch (2 accepted, remaining 2 rejected + rolled back each round).
    let partial_out = run_speculative_greedy(
        &mut target,
        &pure_greedy,
        &prompt,
        max_gen,
        StopTokens::new(-1, &[]),
        GreedyDraftPolicy::MismatchAt {
            k: 4,
            mismatch_at: 2,
        },
    );
    assert_eq!(partial_out.generated, pure_greedy);
    assert!(partial_out.total_accepted > 0);
    assert!(partial_out.rollbacks > 0);

    // 3. Always-wrong drafter (0% acceptance, rollback on every drafted round).
    let reject_out = run_speculative_greedy(
        &mut target,
        &pure_greedy,
        &prompt,
        max_gen,
        StopTokens::new(-1, &[]),
        GreedyDraftPolicy::AlwaysWrong { k: 3 },
    );
    assert_eq!(reject_out.generated, pure_greedy);
    assert_eq!(reject_out.total_accepted, 0);
    assert!(reject_out.total_drafted > 0);
    assert_eq!(reject_out.rollbacks, reject_out.rounds.saturating_sub(1));

    // 4. Primary EOS truncation mid-burst (pick the 7th generated token as primary EOS).
    let stop_idx = 6usize;
    let primary_eos = pure_greedy[stop_idx];
    let first_occurrence = pure_greedy.iter().position(|&t| t == primary_eos).unwrap();
    let expected_truncated = &pure_greedy[..=first_occurrence];

    for policy in [
        GreedyDraftPolicy::Oracle { k: 4 },
        GreedyDraftPolicy::MismatchAt {
            k: 4,
            mismatch_at: 2,
        },
        GreedyDraftPolicy::AlwaysWrong { k: 4 },
    ] {
        let out = run_speculative_greedy(
            &mut target,
            &pure_greedy,
            &prompt,
            max_gen,
            StopTokens::new(primary_eos, &[]),
            policy,
        );
        assert_eq!(
            out.generated, expected_truncated,
            "primary EOS truncation failed under {policy:?}"
        );
    }

    // 5. Secondary stop token (`stop_token_ids`) truncation mid-burst with primary EOS disabled.
    let secondary_stop = pure_greedy[9];
    let first_sec = pure_greedy
        .iter()
        .position(|&t| t == secondary_stop)
        .unwrap();
    let expected_sec = &pure_greedy[..=first_sec];
    let sec_out = run_speculative_greedy(
        &mut target,
        &pure_greedy,
        &prompt,
        max_gen,
        StopTokens::new(-1, &[secondary_stop]),
        GreedyDraftPolicy::Oracle { k: 4 },
    );
    assert_eq!(sec_out.generated, expected_sec);

    // 6. Direct verify_batch_topk64 + commit_verify(1) rollback leaves bit-exact next-step logits.
    let mut clean = TinyCpuTarget::new(Arc::clone(&weights), 1);
    let mut rolled = TinyCpuTarget::new(weights, 1);
    let (tok0, _) = clean.prefill(&prompt, 0, true, false).unwrap();
    let (tok0_r, _) = rolled.prefill(&prompt, 0, true, false).unwrap();
    assert_eq!(tok0, tok0_r);

    // Clean path: decode just `tok0`, then decode `tok1` at `prompt.len() + 1`.
    let (tok1, _) = clean.decode_one(tok0, prompt.len(), false).unwrap();
    let (_, clean_logits_2) = clean.decode_one(tok1, prompt.len() + 1, true).unwrap();

    // Rolled path: verify `[tok0, wrong1, wrong2, wrong3]`, commit only `n_valid = 1`, then decode `tok1`.
    let mut vals = vec![0.0f32; 4 * VERIFY_TOPK];
    let mut ids = vec![0i32; 4 * VERIFY_TOPK];
    rolled
        .verify_batch_topk64(
            &[tok0, (tok1 + 7) % 256, (tok1 + 13) % 256, (tok1 + 19) % 256],
            prompt.len(),
            &[],
            false,
            &mut vals,
            &mut ids,
        )
        .unwrap();
    assert_eq!(ids[0], tok1);
    rolled.commit_verify(1).unwrap();
    assert_eq!(rolled.model.slots[0].len(), prompt.len() + 1);
    let (_, rolled_logits_2) = rolled.decode_one(tok1, prompt.len() + 1, true).unwrap();
    assert_eq!(
        rolled_logits_2.unwrap(),
        clean_logits_2.unwrap(),
        "post-rollback logits must be bit-identical to unspeculated decode"
    );
}

#[test]
fn golden_invariant_speculative_stochastic_leviathan_preserves_sampling_and_rollback() {
    let cfg = TinyConfig::default();
    let (_dir, weights) = TinyWeights::synthetic(cfg, 0x4004_u64);
    let weights = Arc::new(weights);
    let prompt = make_prompt(28, 17, cfg.vocab_size);
    let sampling = SamplingParams {
        temperature: 0.85,
        top_p: 0.9,
        top_k: 32,
        repetition_penalty: 1.15,
        seed: 4242,
        ..SamplingParams::default()
    };

    // 1. Exact oracle draft distribution (0 perturbation) must achieve 100% acceptance.
    let mut target_a = TinyCpuTarget::new(Arc::clone(&weights), 1);
    let mut draft_a = TinyCpuModel::new(Arc::clone(&weights), 1);
    let out_oracle =
        run_speculative_stochastic(&mut target_a, &mut draft_a, &prompt, 16, 4, &sampling, 0.0);
    assert_eq!(out_oracle.generated.len(), 16);
    assert_eq!(
        out_oracle.total_accepted, out_oracle.total_drafted,
        "identical draft and target distributions must accept 100% under Leviathan verification"
    );
    assert_eq!(out_oracle.rollbacks, 0);

    // 2. Perturbed draft distribution triggers rejections + KV rollbacks while remaining
    //    deterministic for identical seeds.
    let mut target_b1 = TinyCpuTarget::new(Arc::clone(&weights), 1);
    let mut draft_b1 = TinyCpuModel::new(Arc::clone(&weights), 1);
    let out_p1 = run_speculative_stochastic(
        &mut target_b1,
        &mut draft_b1,
        &prompt,
        16,
        4,
        &sampling,
        2.5,
    );

    let mut target_b2 = TinyCpuTarget::new(Arc::clone(&weights), 1);
    let mut draft_b2 = TinyCpuModel::new(Arc::clone(&weights), 1);
    let out_p2 = run_speculative_stochastic(
        &mut target_b2,
        &mut draft_b2,
        &prompt,
        16,
        4,
        &sampling,
        2.5,
    );

    assert_eq!(out_p1.generated.len(), 16);
    assert!(
        out_p1.rollbacks > 0,
        "perturbed draft logits should trigger at least one rejection & KV rollback"
    );
    assert_eq!(
        out_p1.generated, out_p2.generated,
        "seeded stochastic Leviathan verification must be deterministic"
    );
    assert_eq!(
        target_b1.model.slots[0].len(),
        draft_b1.slots[0].len(),
        "draft and target KV lengths must stay synchronized after rollback"
    );
}

#[test]
fn managed_causal_engine_multislot_batching_cancellation_logprobs_and_idle() {
    let cfg = TinyConfig::default();
    let (_dir, weights) = TinyWeights::synthetic(cfg, 0x5005_u64);
    let weights = Arc::new(weights);

    let prompts = [
        make_prompt(22, 1, cfg.vocab_size),
        make_prompt(35, 2, cfg.vocab_size),
        make_prompt(19, 3, cfg.vocab_size),
    ];
    let lengths = [12usize, 10, 14];

    // Solo single-slot reference outputs for each prompt.
    let solo_engine = ManagedCausalEngine::new(TinyCpuTarget::new(Arc::clone(&weights), 1));
    let expected: Vec<Vec<i32>> = prompts
        .iter()
        .zip(lengths.iter())
        .map(|(p, &n)| {
            solo_engine
                .forward_greedy_parity(p, n)
                .unwrap()
                .generated_ids
        })
        .collect();

    let rt = test_rt();
    let batched_engine = Arc::new(ManagedCausalEngine::new(TinyCpuTarget::new(
        Arc::clone(&weights),
        4,
    )));

    // 1. Concurrent multi-slot continuous batching (3 simultaneous requests on max_batch = 4).
    rt.block_on(async {
        let mut handles = Vec::new();
        for (i, (prompt, &max_toks)) in prompts.iter().zip(lengths.iter()).enumerate() {
            let eng = Arc::clone(&batched_engine);
            let req = greedy_req(prompt.clone(), max_toks, -1);
            handles.push(tokio::spawn(async move {
                let (tx, mut rx) = mpsc::channel(32);
                let cancel = CancellationToken::new();
                let metrics = eng.generate(req, tx, cancel).await.expect("generate ok");
                let mut streamed = Vec::new();
                while let Some(batch) = rx.recv().await {
                    streamed.extend_from_slice(&batch.tokens);
                }
                (i, metrics, streamed)
            }));
        }
        for h in handles {
            let (i, metrics, streamed) = h.await.expect("join concurrent task");
            assert!(!metrics.cancelled);
            assert_eq!(metrics.generated, expected[i], "slot {i} metrics mismatch");
            assert_eq!(streamed, expected[i], "slot {i} streamed tokens mismatch");
        }
    });

    // 2. Mid-stream cancellation via CancellationToken cleanly reclaims slot & preserves follow-up parity.
    rt.block_on(async {
        let (tx, mut rx) = mpsc::channel(1);
        let cancel = CancellationToken::new();
        let cancel_trigger = cancel.clone();
        let req = greedy_req(prompts[0].clone(), 32, -1);
        let gen_fut = batched_engine.generate(req, tx, cancel);
        let consumer = async {
            let mut got = 0usize;
            while let Some(batch) = rx.recv().await {
                got += batch.tokens.len();
                if got >= 2 {
                    cancel_trigger.cancel();
                    break;
                }
            }
            drop(rx);
            got
        };
        let (res, got) = tokio::join!(gen_fut, consumer);
        let metrics = res.expect("cancelled generate returns Ok(GenMetrics)");
        assert!(got >= 2);
        assert!(metrics.cancelled, "expected metrics.cancelled == true");
        assert!(metrics.generated.len() < 32);

        // Follow-up request after cancellation must still produce exact reference parity.
        let (tx2, mut rx2) = mpsc::channel(32);
        let metrics2 = batched_engine
            .generate(
                greedy_req(prompts[1].clone(), lengths[1], -1),
                tx2,
                CancellationToken::new(),
            )
            .await
            .expect("follow-up generate ok");
        let mut streamed2 = Vec::new();
        while let Some(b) = rx2.recv().await {
            streamed2.extend_from_slice(&b.tokens);
        }
        assert_eq!(metrics2.generated, expected[1]);
        assert_eq!(streamed2, expected[1]);
    });

    // 3. Seeded non-greedy sampling + logprobs: Some(5) streams finite sorted TokenLogprobs
    //    and is 100% deterministic across repeated runs.
    let run_logprobs = || {
        rt.block_on(async {
            let (tx, mut rx) = mpsc::channel(32);
            let req = GenerateRequest {
                prompt_ids: prompts[0].clone(),
                cache_plan: PromptCachePlan::default(),
                max_tokens: 6,
                eos_id: -1,
                stop_token_ids: Vec::new(),
                sampling: SamplingParams {
                    temperature: 0.7,
                    top_p: 0.9,
                    top_k: 24,
                    seed: 9001,
                    logprobs: Some(5),
                    ..SamplingParams::default()
                },
                multimodal_inputs: Vec::new(),
            };
            let metrics = batched_engine
                .generate(req, tx, CancellationToken::new())
                .await
                .expect("logprobs generate ok");
            let mut lps = Vec::new();
            while let Some(b) = rx.recv().await {
                lps.extend(b.logprobs);
            }
            (metrics.generated, lps)
        })
    };
    let (toks1, lps1) = run_logprobs();
    let (toks2, lps2) = run_logprobs();
    assert_eq!(toks1.len(), 6);
    assert_eq!(toks1, toks2, "seeded sampling must be reproducible");
    assert_eq!(lps1.len(), 6);
    assert_eq!(lps2.len(), 6);
    for (lp, &tok) in lps1.iter().zip(toks1.iter()) {
        assert_eq!(lp.token_id as i32, tok);
        assert!(lp.logprob.is_finite() && lp.logprob <= 0.0);
        assert_eq!(lp.top_logprobs.len(), 5);
        for w in lp.top_logprobs.windows(2) {
            assert!(w[0].1 >= w[1].1);
        }
    }

    // 4. Lifecycle RPCs (`enter_idle`, `clear_prefix_cache`, `with_target_mut`).
    batched_engine.enter_idle().expect("enter_idle");
    batched_engine
        .clear_prefix_cache()
        .expect("clear_prefix_cache");
    let counters = batched_engine
        .with_target_mut(|t| Ok(t.counters))
        .expect("with_target_mut");
    assert_eq!(counters.idle_calls, 1);
    assert!(counters.batch_decode_calls > 0);
}
