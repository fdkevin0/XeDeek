//! Live Intel Arc A770 parity and throughput gates for dense runners (`Qwen3-8B`, `Qwen3-14B`, `Qwen3.8-27B`).

mod common;

use common::{
    has_hf_dir, require_hf_pair, run_generate_greedy, run_generate_sync, temp07_sampling,
    test_model_path, tok_s, QWEN38_REASONING_PROMPT as QWEN38_PROMPT,
};
use xedeek_core::model_registry::WeightPrecision;
use xedeek_core::quant::kv_q4::KvQuantMode;
use xedeek_engine::paged_causal::PagedCausalOptions;
use xedeek_engine::policy::AdaptiveKMode;
use xedeek_engine::spec_decode::SpecDecodeConfig;
use xedeek_engine::PagedCausalRunner;
use xedeek_runtime::api::PromptCachePlan;

const QWEN3_PROMPT: [i32; 68] = [
    151644, 8948, 198, 2610, 525, 264, 63594, 5942, 14667, 17847, 13, 21806, 29257, 304, 1378,
    2805, 22870, 13, 151645, 198, 151644, 872, 198, 46254, 320, 18, 22, 353, 220, 17, 24, 8, 481,
    220, 16, 16, 23, 3019, 553, 3019, 13, 5005, 10339, 3170, 16895, 63762, 304, 3460, 4128, 4119,
    374, 4938, 33394, 6822, 1393, 9934, 8692, 374, 12564, 6822, 13, 151645, 198, 151644, 77091,
    198, 151667, 198,
];

#[test]
#[ignore = "requires live Intel Arc A770 GPU / local model weights"]
fn qwen3_8b_dflash2_64tok_parity_and_temp07_live() {
    let Some((model_path, draft_path)) = require_hf_pair("qwen3-8b", "qwen3-8b-dflash2") else {
        return;
    };
    let opts = PagedCausalOptions {
        weight_precision: WeightPrecision::W4,
        max_ctx: 2048,
        prefill_chunk_m: 512,
        kv_cache_dir: None,
        ..Default::default()
    };
    let base_runner = PagedCausalRunner::load(&model_path, &opts).expect("load Qwen3-8B baseline");
    let baseline = base_runner
        .forward_greedy_parity(&QWEN3_PROMPT, 64)
        .expect("8B M=1 parity");
    let base_tok_s = tok_s(63, baseline.decode_ms);
    drop(base_runner);

    let spec_cfg = SpecDecodeConfig {
        adaptive_k: AdaptiveKMode::Calibrated,
        ..Default::default()
    };
    let spec_runner =
        PagedCausalRunner::load_with_dflash2(&model_path, &draft_path, &opts, spec_cfg)
            .expect("load Qwen3-8B + DFlash2");
    assert_eq!(
        run_generate_greedy(&spec_runner, &QWEN3_PROMPT, 64, -1).generated,
        baseline.generated_ids
    );
    let spec_m = run_generate_greedy(&spec_runner, &QWEN3_PROMPT, 64, -1);
    assert_eq!(spec_m.generated, baseline.generated_ids);
    let stoch = run_generate_sync(
        &spec_runner,
        &QWEN3_PROMPT,
        PromptCachePlan::default(),
        64,
        151645,
        temp07_sampling(),
    )
    .0;
    assert!(!stoch.generated.is_empty() && stoch.generated.len() <= 64);
    eprintln!(
        "[QWEN3-8B DFLASH2] parity={}/{} m1_tok_s={base_tok_s:.2} spec_tok_s={:.2} accept_rate={:.1}% avg_k={:.2} tps={:.2} stoch_len={}",
        spec_m.generated.len(), baseline.generated_ids.len(), spec_m.tok_s,
        spec_m.accept_rate * 100.0, spec_m.avg_k, spec_m.tokens_per_step, stoch.generated.len(),
    );
}

fn verify_14b_eagle3_kv_mode(kv_quant: KvQuantMode, label: &str) {
    let (model_path, draft_path) = (
        test_model_path("qwen3-14b"),
        test_model_path("qwen3-14b-eagle3"),
    );
    let cache_dir = std::env::temp_dir().join(format!(
        "xedeek_qwen3_14b_eagle3_{label}_{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&cache_dir);
    let opts = PagedCausalOptions {
        weight_precision: WeightPrecision::W4,
        max_ctx: 2048,
        prefill_chunk_m: 512,
        kv_quant,
        kv_cache_dir: Some(cache_dir.clone()),
        ..Default::default()
    };
    let base_runner = PagedCausalRunner::load(&model_path, &opts).expect("load Qwen3-14B baseline");
    let baseline = base_runner
        .forward_greedy_parity(&QWEN3_PROMPT, 64)
        .expect("14B M=1 parity");
    let base_tok_s = tok_s(63, baseline.decode_ms);
    drop(base_runner);

    let spec_cfg = SpecDecodeConfig {
        draft_k: 5,
        adaptive_k: AdaptiveKMode::Calibrated,
        ..Default::default()
    };
    let runner = PagedCausalRunner::load_with_eagle3(&model_path, &draft_path, &opts, spec_cfg)
        .expect("load Qwen3-14B + EAGLE-3");

    let cold = run_generate_greedy(&runner, &QWEN3_PROMPT, 64, -1);
    assert_eq!(cold.cached_tokens, 0);
    if kv_quant == KvQuantMode::Q8_0 {
        assert_eq!(
            cold.generated, baseline.generated_ids,
            "14B EAGLE-3 {label} cold parity"
        );
    } else {
        assert_eq!(
            cold.generated[..14],
            baseline.generated_ids[..14],
            "14B EAGLE-3 {label} prefix"
        );
    }

    let warm = run_generate_greedy(&runner, &QWEN3_PROMPT, 64, -1);
    if kv_quant == KvQuantMode::Q8_0 {
        assert_eq!(
            warm.generated, baseline.generated_ids,
            "14B EAGLE-3 {label} warm L2 parity"
        );
    } else {
        assert!(warm.generated == baseline.generated_ids || warm.generated == cold.generated);
        let warm2 = run_generate_greedy(&runner, &QWEN3_PROMPT, 64, -1);
        assert_eq!(warm2.generated, warm.generated);
        assert_eq!(warm2.cached_tokens, 64);
    }
    assert_eq!((warm.cache_tier, warm.cached_tokens), (2, 64));

    let e_hits = runner
        .with_target_mut(|t| Ok(t.eagle3_nvme_hits()))
        .unwrap();
    assert!(e_hits > 0, "expected warm L2 NVMe hit on EAGLE-3");
    let _ = std::fs::remove_dir_all(&cache_dir);

    let stoch = run_generate_sync(
        &runner,
        &QWEN3_PROMPT,
        PromptCachePlan::default(),
        64,
        151645,
        temp07_sampling(),
    )
    .0;
    assert!(!stoch.generated.is_empty() && stoch.generated.len() <= 64);
    let m1_match = warm
        .generated
        .iter()
        .zip(&baseline.generated_ids)
        .take_while(|(a, b)| a == b)
        .count();
    eprintln!(
        "[QWEN3-14B EAGLE3 {label}] warm_len={}/64 m1_match={m1_match}/{} m1_tok_s={base_tok_s:.2} spec_tok_s={:.2} accept_rate={:.1}% tps={:.2} l2_cached={} nvme_hits={} stoch_len={}",
        warm.generated.len(), baseline.generated_ids.len(), warm.tok_s,
        warm.accept_rate * 100.0, warm.tokens_per_step, warm.cached_tokens, e_hits, stoch.generated.len(),
    );
}

#[test]
#[ignore = "requires live Intel Arc A770 GPU / local model weights"]
fn qwen3_14b_eagle3_q8_and_q4_l2_parity_live() {
    if require_hf_pair("qwen3-14b", "qwen3-14b-eagle3").is_none() {
        return;
    }
    verify_14b_eagle3_kv_mode(KvQuantMode::Q8_0, "Q8_0");
    verify_14b_eagle3_kv_mode(KvQuantMode::Q4_0, "Q4_0");
}

#[test]
#[ignore = "requires live Intel Arc A770 GPU / local model weights"]
fn qwen38_27b_dflash2_64tok_parity_and_pp512_live() {
    let Some((model_path, draft_path)) = require_hf_pair("qwen3.8-27b", "qwen3.8-27b-dflash2")
    else {
        return;
    };
    let draft_32k_path = test_model_path("qwen3.8-27b-dflash2-32k");
    let opts = PagedCausalOptions {
        weight_precision: WeightPrecision::W4,
        max_ctx: 2048,
        prefill_chunk_m: 256,
        ..Default::default()
    };
    let base_runner =
        PagedCausalRunner::load(&model_path, &opts).expect("load Qwen3.8-27B baseline");
    let baseline = base_runner
        .forward_greedy_parity(&QWEN38_PROMPT, 64)
        .expect("27B M=1 parity");
    let base_tok_s = tok_s(63, baseline.decode_ms);

    let pp512: Vec<i32> = QWEN38_PROMPT.iter().copied().cycle().take(512).collect();
    let pp = base_runner
        .forward_greedy_parity(&pp512, 1)
        .expect("27B pp512 WY-GDN prefill");
    assert_eq!(pp.prefill_last_logits.len(), 248_320);
    drop(base_runner);

    let spec_cfg = SpecDecodeConfig {
        adaptive_k: AdaptiveKMode::Calibrated,
        ..Default::default()
    };
    let spec_runner =
        PagedCausalRunner::load_with_dflash2(&model_path, &draft_path, &opts, spec_cfg)
            .expect("load Qwen3.8-27B + DFlash2");
    assert_eq!(
        run_generate_greedy(&spec_runner, &QWEN38_PROMPT, 64, -1).generated,
        baseline.generated_ids
    );
    let spec_m = run_generate_greedy(&spec_runner, &QWEN38_PROMPT, 64, -1);
    assert_eq!(spec_m.generated, baseline.generated_ids);
    drop(spec_runner);

    if has_hf_dir(&draft_32k_path) {
        let spec32k =
            PagedCausalRunner::load_with_dflash2(&model_path, &draft_32k_path, &opts, spec_cfg)
                .expect("load Qwen3.8-27B + DFlash2-32K");
        let g32k = run_generate_greedy(&spec32k, &QWEN38_PROMPT, 64, -1);
        assert_eq!(g32k.generated, baseline.generated_ids);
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
        "[QWEN3.8-27B DFLASH2] parity={}/{} m1_tok_s={base_tok_s:.2} spec_tok_s={:.2} accept_rate={:.1}% tps={:.2} pp512_ms={:.1} pp512_tok_s={:.1}",
        spec_m.generated.len(), baseline.generated_ids.len(), spec_m.tok_s,
        spec_m.accept_rate * 100.0, spec_m.tokens_per_step, pp.prefill_ms, tok_s(512, pp.prefill_ms),
    );
}

#[test]
#[ignore = "requires Qwen3-0.6B BF16 and an Intel GPU with the FP16 kernel pack"]
fn qwen3_0_6b_q8_matches_f16_live() {
    // Official Qwen3 template with thinking disabled. "What is the capital of France?"
    let prompt = [
        151644, 872, 198, 3838, 374, 279, 6722, 315, 9625, 30, 151645, 198, 151644, 77091, 198,
        151667, 271, 151668, 271,
    ];
    // "The capital of France is **Paris**.<|im_end|>"
    let expected = [785, 6722, 315, 9625, 374, 3070, 59604, 334, 13, 151645];
    let run = |weight_precision| {
        let opts = PagedCausalOptions {
            weight_precision,
            max_ctx: 128,
            ..Default::default()
        };
        PagedCausalRunner::load(test_model_path("qwen3-0.6b"), &opts)
            .unwrap()
            .forward_greedy_parity(&prompt, expected.len())
            .unwrap()
    };
    let native = run(WeightPrecision::Native);
    let q8 = run(WeightPrecision::Q8);
    let dot = |a: &[f32], b: &[f32]| {
        a.iter()
            .zip(b)
            .map(|(x, y)| f64::from(*x) * f64::from(*y))
            .sum::<f64>()
    };
    let (a, b) = (&native.prefill_last_logits, &q8.prefill_last_logits);
    let cosine = dot(a, b) / (dot(a, a) * dot(b, b)).sqrt();
    assert_eq!(native.generated_ids, expected);
    assert_eq!(q8.generated_ids, expected);
    assert!(cosine > 0.98, "Q8 vs native FP16 prefill cosine {cosine}");
}
