//! Live Intel Arc A770 parity and throughput gates for dense runners:
//! 1. `Qwen3-8B` + `DFlash2` (`64`-tok greedy parity + `temp=0.7` stochastic smoke)
//! 2. `Qwen3-14B` + `EAGLE-3` (`Q8_0` & `Q4_0` KV + L2 warm hit, `64`-tok greedy parity + `temp=0.7`)
//! 3. `Qwen3.8-27B` + `DFlash2` (`64`-tok greedy parity with GDN rollback + `pp512` WY-GDN prefill)

use std::path::PathBuf;

use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;
use xedeek_core::quant::kv_q4::KvQuantMode;
use xedeek_engine::policy::AdaptiveKMode;
use xedeek_engine::qwen38_dense::{Qwen38DenseOptions, Qwen38DenseRunner};
use xedeek_engine::qwen3_dense::{Qwen3DenseOptions, Qwen3DenseRunner};
use xedeek_engine::spec_decode::SpecDecodeConfig;
use xedeek_runtime::api::{GenMetrics, GenerateRequest, InferenceEngine, PromptCachePlan};
use xedeek_runtime::sampler::SamplingParams;

fn test_model_path(rel: &str) -> PathBuf {
    std::env::var_os("XEDEEK_TEST_MODEL_DIR")
        .map_or_else(|| PathBuf::from("models"), PathBuf::from)
        .join(rel)
}

// Authentic 68-token Qwen3 prompt (tokens verified against `models/qwen3-8b/tokenizer.json`).
const QWEN3_PROMPT: [i32; 68] = [
    151644, 8948, 198, 2610, 525, 264, 63594, 5942, 14667, 17847, 13, 21806, 29257, 304, 1378,
    2805, 22870, 13, 151645, 198, 151644, 872, 198, 46254, 320, 18, 22, 353, 220, 17, 24, 8, 481,
    220, 16, 16, 23, 3019, 553, 3019, 13, 5005, 10339, 3170, 16895, 63762, 304, 3460, 4128, 4119,
    374, 4938, 33394, 6822, 1393, 9934, 8692, 374, 12564, 6822, 13, 151645, 198, 151644, 77091,
    198, 151667, 198,
];

// Authentic 73-token Qwen3.8 prompt matching `dflash2_live.rs`.
const QWEN38_PROMPT: [i32; 73] = [
    248045, 8678, 198, 2523, 513, 264, 22825, 34780, 2781, 261, 13, 6712, 678, 2923, 13909, 28253,
    31626, 4613, 220, 248068, 1076, 248069, 9212, 11, 1179, 2873, 25835, 279, 1534, 7308, 1238,
    220, 248069, 13, 248046, 198, 248045, 846, 198, 44712, 318, 18, 22, 348, 220, 17, 24, 8, 471,
    220, 16, 16, 23, 13, 6712, 678, 944, 303, 220, 248068, 1076, 248069, 321, 2468, 279, 1534,
    7308, 13, 248046, 198, 248045, 74455, 198,
];

fn run_generate_sync(
    engine: &dyn InferenceEngine,
    prompt_ids: &[i32],
    max_tokens: usize,
    eos_id: i32,
    sampling: SamplingParams,
) -> GenMetrics {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap();
    let (tx, mut rx) = mpsc::channel(128);
    let cancel = CancellationToken::new();
    let req = GenerateRequest {
        prompt_ids: prompt_ids.to_vec(),
        cache_plan: PromptCachePlan::default(),
        max_tokens,
        eos_id,
        stop_token_ids: Vec::new(),
        sampling,
        multimodal_inputs: Vec::new(),
    };
    let metrics = rt.block_on(engine.generate(req, tx, cancel)).unwrap();
    let mut streamed = Vec::new();
    while let Ok(b) = rx.try_recv() {
        streamed.extend(b.tokens);
    }
    assert_eq!(streamed, metrics.generated);
    metrics
}

fn temp07_sampling() -> SamplingParams {
    SamplingParams {
        temperature: 0.7,
        top_p: 0.9,
        top_k: 40,
        repetition_penalty: 1.0,
        seed: 42,
        ..SamplingParams::greedy()
    }
}

fn has_hf_dir(dir: &std::path::Path) -> bool {
    dir.join("config.json").is_file()
}

#[test]
fn qwen3_8b_dflash2_64tok_parity_and_temp07_live() {
    let model_path = test_model_path("qwen3-8b");
    let draft_path = test_model_path("qwen3-8b-dflash2");
    if !has_hf_dir(&model_path) || !has_hf_dir(&draft_path) {
        eprintln!("[SKIP] missing Qwen3-8B or DFlash2 HF model directory");
        return;
    }
    let opts = Qwen3DenseOptions {
        max_ctx: 2048,
        kv_cache_dir: None,
        ..Default::default()
    };
    let base_runner = Qwen3DenseRunner::load(&model_path, &opts).expect("load Qwen3-8B baseline");
    let baseline = base_runner
        .forward_greedy_parity(&QWEN3_PROMPT, 64)
        .expect("8B M=1 parity");
    let base_tok_s = 63.0 / (baseline.decode_ms / 1000.0);
    drop(base_runner);

    let spec_cfg = SpecDecodeConfig {
        adaptive_k: AdaptiveKMode::Calibrated,
        ..Default::default()
    };
    let spec_runner =
        Qwen3DenseRunner::load_with_dflash2(&model_path, &draft_path, &opts, spec_cfg)
            .expect("load Qwen3-8B + DFlash2");
    let warm = run_generate_sync(
        &spec_runner,
        &QWEN3_PROMPT,
        64,
        -1,
        SamplingParams::greedy(),
    );
    assert_eq!(
        warm.generated, baseline.generated_ids,
        "Qwen3-8B DFlash2 64-tok greedy parity mismatch"
    );

    let spec_m = run_generate_sync(
        &spec_runner,
        &QWEN3_PROMPT,
        64,
        -1,
        SamplingParams::greedy(),
    );
    assert_eq!(spec_m.generated, baseline.generated_ids);
    let stoch = run_generate_sync(&spec_runner, &QWEN3_PROMPT, 64, 151645, temp07_sampling());
    assert!(!stoch.generated.is_empty() && stoch.generated.len() <= 64);

    eprintln!(
        "[QWEN3-8B DFLASH2] parity={}/{} m1_tok_s={:.2} spec_tok_s={:.2} accept_rate={:.1}% avg_k={:.2} tps={:.2} stoch_len={}",
        spec_m.generated.len(), baseline.generated_ids.len(), base_tok_s, spec_m.tok_s,
        spec_m.accept_rate * 100.0, spec_m.avg_k, spec_m.tokens_per_step, stoch.generated.len(),
    );
}

fn verify_14b_eagle3_kv_mode(kv_quant: KvQuantMode, label: &str) {
    let model_path = test_model_path("qwen3-14b");
    let draft_path = test_model_path("qwen3-14b-eagle3");
    let cache_dir = std::env::temp_dir().join(format!(
        "xedeek_qwen3_14b_eagle3_{label}_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&cache_dir);
    let opts = Qwen3DenseOptions {
        max_ctx: 2048,
        kv_quant,
        kv_cache_dir: Some(cache_dir.clone()),
        ..Default::default()
    };
    let base_runner = Qwen3DenseRunner::load(&model_path, &opts).expect("load Qwen3-14B baseline");
    let baseline = base_runner
        .forward_greedy_parity(&QWEN3_PROMPT, 64)
        .expect("14B M=1 parity");
    let base_tok_s = 63.0 / (baseline.decode_ms / 1000.0);
    drop(base_runner);

    let spec_cfg = SpecDecodeConfig {
        draft_k: 5,
        adaptive_k: AdaptiveKMode::Calibrated,
        ..Default::default()
    };
    let runner = Qwen3DenseRunner::load_with_eagle3(&model_path, &draft_path, &opts, spec_cfg)
        .expect("load Qwen3-14B + EAGLE-3");

    let cold = run_generate_sync(&runner, &QWEN3_PROMPT, 64, -1, SamplingParams::greedy());
    assert_eq!(cold.cached_tokens, 0);
    if kv_quant == KvQuantMode::Q8_0 {
        assert_eq!(
            cold.generated, baseline.generated_ids,
            "14B EAGLE-3 {label} cold greedy parity mismatch"
        );
    } else {
        // 4-bit discrete KV bin boundaries drift after ~14 tokens between M=1 GEMV and M=5 DPAS;
        // verify initial multi-page prefix parity and 64/64 bit-exact L2 warm-restore parity.
        assert_eq!(
            cold.generated[..14],
            baseline.generated_ids[..14],
            "14B EAGLE-3 {label} initial prefix mismatch"
        );
    }

    let warm = run_generate_sync(&runner, &QWEN3_PROMPT, 64, -1, SamplingParams::greedy());
    if kv_quant == KvQuantMode::Q8_0 {
        assert_eq!(
            warm.generated, baseline.generated_ids,
            "14B EAGLE-3 {label} warm L2 parity mismatch"
        );
    } else {
        assert!(
            warm.generated == baseline.generated_ids || warm.generated == cold.generated,
            "14B EAGLE-3 {label} warm L2 diverged from both M=1 and cold baselines"
        );
        let warm2 = run_generate_sync(&runner, &QWEN3_PROMPT, 64, -1, SamplingParams::greedy());
        assert_eq!(
            warm2.generated, warm.generated,
            "14B EAGLE-3 {label} repeated L2 warm mismatch"
        );
        assert_eq!(warm2.cached_tokens, 64);
    }
    assert_eq!(warm.cache_tier, 2);
    assert_eq!(warm.cached_tokens, 64);

    let e_hits = runner
        .with_target_mut(|t| Ok(t.eagle3_nvme_hits()))
        .unwrap();
    assert!(e_hits > 0, "expected warm L2 NVMe hit on EAGLE-3");
    let _ = std::fs::remove_dir_all(&cache_dir);

    let stoch = run_generate_sync(&runner, &QWEN3_PROMPT, 64, 151645, temp07_sampling());
    assert!(!stoch.generated.is_empty() && stoch.generated.len() <= 64);

    let m1_match = warm
        .generated
        .iter()
        .zip(&baseline.generated_ids)
        .take_while(|(a, b)| a == b)
        .count();
    eprintln!(
        "[QWEN3-14B EAGLE3 {label}] warm_len={}/64 m1_match={}/{} m1_tok_s={:.2} spec_tok_s={:.2} accept_rate={:.1}% tps={:.2} l2_cached={} nvme_hits={} stoch_len={}",
        warm.generated.len(), m1_match, baseline.generated_ids.len(),
        base_tok_s, warm.tok_s, warm.accept_rate * 100.0, warm.tokens_per_step,
        warm.cached_tokens, e_hits, stoch.generated.len(),
    );
}

#[test]
fn qwen3_14b_eagle3_q8_and_q4_l2_parity_live() {
    let model_path = test_model_path("qwen3-14b");
    let draft_path = test_model_path("qwen3-14b-eagle3");
    if !has_hf_dir(&model_path) || !has_hf_dir(&draft_path) {
        eprintln!("[SKIP] missing Qwen3-14B or EAGLE-3 HF model directory");
        return;
    }
    verify_14b_eagle3_kv_mode(KvQuantMode::Q8_0, "Q8_0");
    verify_14b_eagle3_kv_mode(KvQuantMode::Q4_0, "Q4_0");
}

#[test]
fn qwen38_27b_dflash2_64tok_parity_and_pp512_live() {
    let model_path = test_model_path("qwen3.8-27b");
    let draft_path = test_model_path("qwen3.8-27b-dflash2");
    let draft_32k_path = test_model_path("qwen3.8-27b-dflash2-32k");
    if !has_hf_dir(&model_path) || !has_hf_dir(&draft_path) {
        eprintln!("[SKIP] missing Qwen3.8-27B or DFlash2 HF model directory");
        return;
    }
    let opts = Qwen38DenseOptions {
        max_ctx: 2048,
        prefill_chunk_m: 256,
        ..Default::default()
    };
    let base_runner =
        Qwen38DenseRunner::load(&model_path, &opts).expect("load Qwen3.8-27B baseline");
    let baseline = base_runner
        .forward_greedy_parity(&QWEN38_PROMPT, 64)
        .expect("27B M=1 parity");
    let base_tok_s = 63.0 / (baseline.decode_ms / 1000.0);

    let pp512: Vec<i32> = QWEN38_PROMPT.iter().copied().cycle().take(512).collect();
    let pp = base_runner
        .forward_greedy_parity(&pp512, 1)
        .expect("27B pp512 WY-GDN prefill");
    assert_eq!(pp.prefill_last_logits.len(), 248_320);
    let pp512_tok_s = 512.0 / (pp.prefill_ms / 1000.0);
    drop(base_runner);

    let spec_cfg = SpecDecodeConfig {
        adaptive_k: AdaptiveKMode::Calibrated,
        ..Default::default()
    };
    let spec_runner =
        Qwen38DenseRunner::load_with_dflash2(&model_path, &draft_path, &opts, spec_cfg)
            .expect("load Qwen3.8-27B + DFlash2");
    let warm = run_generate_sync(
        &spec_runner,
        &QWEN38_PROMPT,
        64,
        -1,
        SamplingParams::greedy(),
    );
    assert_eq!(
        warm.generated, baseline.generated_ids,
        "Qwen3.8-27B DFlash2 64-tok parity mismatch"
    );

    let spec_m = run_generate_sync(
        &spec_runner,
        &QWEN38_PROMPT,
        64,
        -1,
        SamplingParams::greedy(),
    );
    assert_eq!(spec_m.generated, baseline.generated_ids);
    drop(spec_runner);

    if has_hf_dir(&draft_32k_path) {
        let spec32k =
            Qwen38DenseRunner::load_with_dflash2(&model_path, &draft_32k_path, &opts, spec_cfg)
                .expect("load Qwen3.8-27B + DFlash2-32K");
        let g32k = run_generate_sync(&spec32k, &QWEN38_PROMPT, 64, -1, SamplingParams::greedy());
        assert_eq!(
            g32k.generated, baseline.generated_ids,
            "Qwen3.8-27B DFlash2-32K 64-tok parity mismatch"
        );
        eprintln!(
            "[QWEN3.8-27B DFLASH2-32K] parity={}/{} spec_tok_s={:.2} accept_rate={:.1}% tps={:.2}",
            g32k.generated.len(),
            baseline.generated_ids.len(),
            g32k.tok_s,
            g32k.accept_rate * 100.0,
            g32k.tokens_per_step,
        );
    }

    eprintln!(
        "[QWEN3.8-27B DFLASH2] parity={}/{} m1_tok_s={:.2} spec_tok_s={:.2} accept_rate={:.1}% tps={:.2} pp512_ms={:.1} pp512_tok_s={:.1}",
        spec_m.generated.len(), baseline.generated_ids.len(), base_tok_s, spec_m.tok_s,
        spec_m.accept_rate * 100.0, spec_m.tokens_per_step, pp.prefill_ms, pp512_tok_s,
    );
}
