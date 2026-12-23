//! Offline hardware-independent integration tests exercising the tiny FP32 CPU reference
//! [`CpuRefCausalTarget`], real `xedeek-hf` Safetensors inspection/loading, [`ManagedCausalEngine`],
//! prefix caching, multi-slot batching, and speculative verification/rollback.

use tempfile::tempdir;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;
use xedeek_core::ModelFamily;
use xedeek_engine::cpu_ref::{
    write_synthetic_hf_dir, CpuRefCausalTarget, CpuRefSpecMode, TinyRefConfig,
};
use xedeek_engine::ManagedCausalEngine;
use xedeek_hf::inspect_hf_dir;
use xedeek_runtime::api::{
    GenMetrics, GenerateRequest, InferenceEngine, PromptCachePlan, TokenBatch,
};
use xedeek_runtime::sampler::SamplingParams;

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

fn max_abs_diff(a: &[f32], b: &[f32]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(x, y)| (x - y).abs())
        .fold(0.0f32, f32::max)
}

async fn run_engine_req(
    engine: &ManagedCausalEngine<CpuRefCausalTarget>,
    req: GenerateRequest,
) -> (GenMetrics, Vec<i32>) {
    let (tx, mut rx) = mpsc::channel::<TokenBatch>(64);
    let cancel = CancellationToken::new();
    let metrics = engine.generate(req, tx, cancel).await.expect("generate ok");
    let mut streamed = Vec::new();
    while let Some(batch) = rx.recv().await {
        streamed.extend_from_slice(&batch.tokens);
    }
    (metrics, streamed)
}

#[test]
fn synthetic_safetensors_loader_roundtrips_f32_f16_and_tied() {
    let dir_f32 = tempdir().expect("tempdir f32");
    let cfg_f32 = TinyRefConfig::default();
    write_synthetic_hf_dir(dir_f32.path(), &cfg_f32, 0x1001).expect("write f32");

    let manifest_f32 = inspect_hf_dir(dir_f32.path()).expect("inspect f32");
    assert_eq!(manifest_f32.config.family, ModelFamily::Qwen3Dense);
    assert_eq!(manifest_f32.config.hidden_size, 128);
    assert_eq!(manifest_f32.config.num_hidden_layers, 2);
    assert_eq!(manifest_f32.config.vocab_size, 256);
    assert!(manifest_f32.config.has_qk_norm);

    let target_f32 =
        CpuRefCausalTarget::from_hf_dir(dir_f32.path(), 256, 2).expect("load f32 target");
    assert_eq!(target_f32.config().head_dim, 64);

    let dir_f16_tied = tempdir().expect("tempdir f16 tied");
    let cfg_f16_tied = TinyRefConfig {
        f16_weights: true,
        tie_word_embeddings: true,
        ..TinyRefConfig::default()
    };
    write_synthetic_hf_dir(dir_f16_tied.path(), &cfg_f16_tied, 0x1002).expect("write f16 tied");

    let manifest_f16 = inspect_hf_dir(dir_f16_tied.path()).expect("inspect f16");
    assert_eq!(manifest_f16.config.family, ModelFamily::Qwen3Dense);
    assert!(manifest_f16.config.tie_word_embeddings);

    let mut target_f16 =
        CpuRefCausalTarget::from_hf_dir(dir_f16_tied.path(), 256, 1).expect("load f16 target");
    let (logits, gen) = target_f16
        .run_pure_decode_greedy(&[1, 5, 9, 13], 4)
        .expect("f16 pure decode");
    assert_eq!(logits.len(), 256);
    assert_eq!(gen.len(), 4);
}

#[test]
fn prefill_plus_decode_matches_pure_decode() {
    let dir = tempdir().expect("tempdir");
    write_synthetic_hf_dir(dir.path(), &TinyRefConfig::default(), 0x2001).expect("write fixture");
    let mut target = CpuRefCausalTarget::from_hf_dir(dir.path(), 256, 1).expect("load target");

    let short_prompt: Vec<i32> = (1..=13).map(|i| (i * 17) % 256).collect();
    let (pure_short_logits, pure_short_gen) = target
        .run_pure_decode_greedy(&short_prompt, 12)
        .expect("pure short");
    let (prefill_short_logits, prefill_short_gen) = target
        .run_chunked_prefill_greedy(&short_prompt, short_prompt.len(), 12)
        .expect("prefill short");
    assert_eq!(prefill_short_gen, pure_short_gen);
    assert!(max_abs_diff(&prefill_short_logits, &pure_short_logits) < 1e-5);

    let long_prompt: Vec<i32> = (0..70).map(|i| (i * 13 + 7) % 256).collect();
    let (pure_long_logits, pure_long_gen) = target
        .run_pure_decode_greedy(&long_prompt, 10)
        .expect("pure long");
    let (chunked_long_logits, chunked_long_gen) = target
        .run_chunked_prefill_greedy(&long_prompt, 32, 10)
        .expect("chunked long");
    assert_eq!(chunked_long_gen, pure_long_gen);
    assert!(max_abs_diff(&chunked_long_logits, &pure_long_logits) < 1e-5);

    let engine = ManagedCausalEngine::new(target);
    let parity = engine
        .forward_greedy_parity(&long_prompt, 10)
        .expect("forward_greedy_parity");
    assert_eq!(parity.generated_ids, pure_long_gen);
    assert!(max_abs_diff(&parity.prefill_last_logits, &pure_long_logits) < 1e-5);
}

#[tokio::test]
async fn prefix_cache_hit_matches_cold_prefill() {
    let dir = tempdir().expect("tempdir");
    write_synthetic_hf_dir(dir.path(), &TinyRefConfig::default(), 0x3001).expect("write fixture");
    let target = CpuRefCausalTarget::from_hf_dir(dir.path(), 256, 1).expect("load target");
    let engine = ManagedCausalEngine::new(target);

    let shared_prefix: Vec<i32> = (0..64).map(|i| (i * 11 + 3) % 256).collect();
    let mut prompt_a = shared_prefix.clone();
    prompt_a.extend((0..16).map(|i| (i * 5 + 100) % 256));
    let mut prompt_b = shared_prefix;
    prompt_b.extend((0..20).map(|i| (i * 7 + 40) % 256));

    // Warm prefix cache with prompt_a (saves the 64-token page block and full prompt_a).
    let (warm_a, streamed_a) = run_engine_req(&engine, greedy_req(prompt_a.clone(), 12, -1)).await;
    assert_eq!(warm_a.cache_tier, 0);
    assert_eq!(warm_a.cached_tokens, 0);
    assert_eq!(streamed_a, warm_a.generated);

    // Partial prefix hit on prompt_b (>= 64 shared tokens).
    let (hit_b, streamed_hit_b) =
        run_engine_req(&engine, greedy_req(prompt_b.clone(), 12, -1)).await;
    assert_eq!(hit_b.cache_tier, 1);
    assert_eq!(hit_b.cached_tokens, 64);
    assert_eq!(streamed_hit_b, hit_b.generated);

    // Exact full-prompt cache hit on prompt_a.
    let (exact_a, streamed_exact_a) =
        run_engine_req(&engine, greedy_req(prompt_a.clone(), 12, -1)).await;
    assert_eq!(exact_a.cache_tier, 1);
    assert_eq!(exact_a.cached_tokens, prompt_a.len() as i32);
    assert_eq!(exact_a.generated, warm_a.generated);
    assert_eq!(streamed_exact_a, warm_a.generated);

    // Clear prefix cache and run prompt_b cold; outputs must match bit-for-bit.
    engine.clear_prefix_cache().expect("clear prefix cache");
    let (cold_b, streamed_cold_b) = run_engine_req(&engine, greedy_req(prompt_b, 12, -1)).await;
    assert_eq!(cold_b.cache_tier, 0);
    assert_eq!(cold_b.cached_tokens, 0);
    assert_eq!(hit_b.generated, cold_b.generated);
    assert_eq!(streamed_hit_b, streamed_cold_b);
}

#[tokio::test]
async fn speculative_greedy_matches_pure_greedy_across_accept_reject_and_stops() {
    let dir = tempdir().expect("tempdir");
    write_synthetic_hf_dir(dir.path(), &TinyRefConfig::default(), 0x4001).expect("write fixture");

    let prompt: Vec<i32> = (0..72).map(|i| (i * 19 + 5) % 256).collect();
    let max_gen = 20;

    let pure_target = CpuRefCausalTarget::from_hf_dir(dir.path(), 256, 1).expect("load pure");
    let pure_engine = ManagedCausalEngine::new(pure_target);
    let (pure_metrics, pure_stream) =
        run_engine_req(&pure_engine, greedy_req(prompt.clone(), max_gen, -1)).await;
    assert_eq!(pure_metrics.generated.len(), max_gen);
    assert_eq!(pure_stream, pure_metrics.generated);

    // High-acceptance speculative path (no corruption).
    let spec_clean = CpuRefCausalTarget::from_hf_dir(dir.path(), 256, 1)
        .expect("load spec clean")
        .with_spec_mode(CpuRefSpecMode::ShadowDrafter {
            draft_k: 4,
            corrupt_period: 0,
            corrupt_slot: 0,
        });
    let spec_clean_engine = ManagedCausalEngine::new(spec_clean);
    let (clean_metrics, clean_stream) =
        run_engine_req(&spec_clean_engine, greedy_req(prompt.clone(), max_gen, -1)).await;
    assert_eq!(clean_metrics.generated, pure_metrics.generated);
    assert_eq!(clean_stream, pure_metrics.generated);
    assert!(clean_metrics.spec_proposed_tokens > 0);
    assert_eq!(
        clean_metrics.spec_accepted_tokens,
        clean_metrics.spec_proposed_tokens
    );

    // Forced mid-burst rejection every round to verify KV rollback and bonus-token parity.
    let spec_reject = CpuRefCausalTarget::from_hf_dir(dir.path(), 256, 1)
        .expect("load spec reject")
        .with_spec_mode(CpuRefSpecMode::ShadowDrafter {
            draft_k: 4,
            corrupt_period: 1,
            corrupt_slot: 1,
        });
    let spec_reject_engine = ManagedCausalEngine::new(spec_reject);
    let (reject_metrics, reject_stream) =
        run_engine_req(&spec_reject_engine, greedy_req(prompt.clone(), max_gen, -1)).await;
    assert_eq!(reject_metrics.generated, pure_metrics.generated);
    assert_eq!(reject_stream, pure_metrics.generated);
    assert!(reject_metrics.spec_proposed_tokens > reject_metrics.spec_accepted_tokens);
    assert!(reject_metrics.spec_accepted_tokens > 0);

    // Mid-burst stop-token termination parity (both primary eos_id and extra stop_token_ids).
    let stop_tok = pure_metrics.generated[7];
    let mut stop_req = greedy_req(prompt.clone(), max_gen, -1);
    stop_req.stop_token_ids = vec![stop_tok];
    let (pure_stop, _) = run_engine_req(&pure_engine, stop_req.clone()).await;
    let (spec_stop, spec_stop_stream) = run_engine_req(&spec_clean_engine, stop_req).await;
    assert_eq!(spec_stop.generated, pure_stop.generated);
    assert_eq!(spec_stop_stream, pure_stop.generated);
    assert_eq!(spec_stop.generated.last().copied(), Some(stop_tok));
    assert_eq!(spec_stop.generated.len(), 8);
}

#[tokio::test]
async fn multi_slot_concurrent_batch_matches_single_stream_greedy() {
    let dir = tempdir().expect("tempdir");
    write_synthetic_hf_dir(dir.path(), &TinyRefConfig::default(), 0x5001).expect("write fixture");

    let prompt_0: Vec<i32> = (0..19).map(|i| (i * 23 + 1) % 256).collect();
    let prompt_1: Vec<i32> = (0..25).map(|i| (i * 29 + 7) % 256).collect();

    let single_engine = ManagedCausalEngine::new(
        CpuRefCausalTarget::from_hf_dir(dir.path(), 256, 1).expect("load single"),
    );
    let (ref_0, _) = run_engine_req(&single_engine, greedy_req(prompt_0.clone(), 12, -1)).await;
    let (ref_1, _) = run_engine_req(&single_engine, greedy_req(prompt_1.clone(), 12, -1)).await;

    let batch_engine = ManagedCausalEngine::new(
        CpuRefCausalTarget::from_hf_dir(dir.path(), 256, 2).expect("load multi-slot"),
    );
    let ((out_0, stream_0), (out_1, stream_1)) = tokio::join!(
        run_engine_req(&batch_engine, greedy_req(prompt_0, 12, -1)),
        run_engine_req(&batch_engine, greedy_req(prompt_1, 12, -1)),
    );
    assert_eq!(out_0.generated, ref_0.generated);
    assert_eq!(stream_0, ref_0.generated);
    assert_eq!(out_1.generated, ref_1.generated);
    assert_eq!(stream_1, ref_1.generated);
}
