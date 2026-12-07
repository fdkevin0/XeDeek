//! Live Arc A770 parity & throughput gate for `HybridMoeRunner` on `Qwen3-30B-A3B`
//! (`128E/top8`, `W4A16`, `Q8_0` LM head, `head_dim=128` `PagedKvDevice`) + `DFlash2`.

use std::path::PathBuf;
use std::time::Instant;

use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;
use xedeek_engine::hybrid_moe::{HybridMoeOptions, HybridMoeRunner};
use xedeek_engine::policy::AdaptiveKMode;
use xedeek_engine::spec_decode::SpecDecodeConfig;
use xedeek_runtime::api::{GenMetrics, GenerateRequest, InferenceEngine, PromptCachePlan};
use xedeek_runtime::sampler::SamplingParams;
use xedeek_runtime::telemetry::{HostProber, TelemetryProbePaths};

fn test_model_dir() -> PathBuf {
    std::env::var_os("XEDEEK_TEST_MODEL_DIR").map_or_else(|| PathBuf::from("models"), PathBuf::from)
}
const EOS_ID: i32 = 151_645;
const GEN_STEPS: usize = 64;
const DFLASH_RESERVE_BYTES: u64 = 350 * 1024 * 1024;

// Canonical Qwen3 chat prompt (42 tokens from `models/qwen3-30b-a3b/tokenizer.json`).
const PROMPT_IDS: [i32; 42] = [
    151644, 8948, 198, 2610, 525, 264, 63594, 5942, 14667, 17847, 13, 151645, 198, 151644, 872,
    198, 5501, 10339, 3170, 16895, 63762, 304, 3460, 4128, 4119, 374, 11136, 4938, 33394, 6822,
    1393, 18735, 483, 374, 12564, 6822, 13, 151645, 198, 151644, 77091, 198,
];

fn run_dflash_greedy(runner: &HybridMoeRunner, prompt: &[i32], max_tokens: usize) -> GenMetrics {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("tokio runtime");
    let (tx, _rx) = mpsc::channel(64);
    let cancel = CancellationToken::new();
    let req = GenerateRequest {
        prompt_ids: prompt.to_vec(),
        cache_plan: PromptCachePlan::default(),
        max_tokens,
        eos_id: EOS_ID,
        stop_token_ids: Vec::new(),
        sampling: SamplingParams::greedy(),
        multimodal_inputs: Vec::new(),
    };
    rt.block_on(runner.generate(req, tx, cancel))
        .expect("DFlash2 generate")
}

fn assert_zero_gtt_spill(label: &str) {
    let ht = HostProber::new(TelemetryProbePaths::default()).sample(true);
    let spill = ht.drm_gtt_spill_mb.unwrap_or(0.0);
    eprintln!(
        "[{label}] vram_total={:?} vram_res={:?} sys_res={:?} drm_gtt_spill_mb={spill:.3}",
        ht.gpu_vram_total_bytes, ht.gpu_vram_resident_bytes, ht.gpu_system_resident_bytes
    );
    assert_eq!(spill, 0.0, "{label}: non-zero drm_gtt_spill_mb={spill}");
}

#[test]
fn hybrid_moe_qwen3_30b_a3b_hot128_and_hot96_dflash2_parity_live() {
    let model_dir = test_model_dir();
    let model_path = model_dir.join("qwen3-30b-a3b");
    let draft_path = model_dir.join("qwen3-30b-a3b-dflash2");
    if !model_path.join("config.json").is_file() || !draft_path.join("config.json").is_file() {
        eprintln!("[SKIP] missing Qwen3-30B-A3B or DFlash2 HF model directory");
        return;
    }

    let spec_cfg = SpecDecodeConfig {
        draft_k: 4,
        adaptive_k: AdaptiveKMode::Off,
        draft_conf: 0.0,
        lookup_chain: 3,
        use_prompt_lookup: true,
    };

    // 1. Pure 100% GPU-hot (`hot_cap = 128`, zero host sync per layer) + DFlash2 (`max_ctx = 1024`).
    let opts_128 = HybridMoeOptions {
        max_ctx: 1024,
        max_chunk_m: 128,
        hot_experts_per_layer: Some(128),
        enable_eplb: false,
        cpu_threads: 6,
        l2_cache_mb: 0,
        ..Default::default()
    };
    let runner_128 =
        HybridMoeRunner::load_with_dflash2(&model_path, &opts_128, &draft_path, spec_cfg)
            .expect("load hot128 + dflash2");
    assert_eq!(runner_128.runtime_info().hot_cap, 128);

    let base_128 = runner_128
        .forward_greedy_parity(&PROMPT_IDS, GEN_STEPS)
        .expect("hot128 M=1 baseline");
    assert!(
        base_128.prefill_last_logits.iter().all(|v| v.is_finite()),
        "hot128 prefill logits contain NaN/Inf"
    );
    let nz_logits = base_128
        .prefill_last_logits
        .iter()
        .filter(|&&v| v != 0.0)
        .count();
    assert!(
        nz_logits > 100_000,
        "expected full-vocab Q8_0 LM head logits (got only {nz_logits} non-zero)"
    );
    assert!(
        base_128.generated_ids.iter().any(|&t| t >= 128),
        "generated IDs suspiciously stuck below 128: {:?}",
        &base_128.generated_ids[..base_128.generated_ids.len().min(8)]
    );
    let m1_128_tok_s =
        ((base_128.generated_ids.len().saturating_sub(1)) as f64) / (base_128.decode_ms / 1000.0);

    let spec_128 = run_dflash_greedy(&runner_128, &PROMPT_IDS, GEN_STEPS);
    assert_eq!(
        spec_128.generated, base_128.generated_ids,
        "hot128 DFlash2 speculative greedy output diverged from M=1 baseline"
    );
    assert_zero_gtt_spill("HOT128+DFLASH2");
    eprintln!(
        "[HOT128] load_ms={:.1} M=1_decode={:.2} tok/s DFlash2={:.2} tok/s accept={:.1}% mean_emit={:.2} k_hist={:?}",
        runner_128.load_ms(),
        m1_128_tok_s,
        spec_128.tok_s,
        spec_128.accept_rate * 100.0,
        spec_128.tokens_per_step,
        spec_128.k_hist,
    );
    runner_128.enter_idle().expect("hot128 enter_idle");
    drop(runner_128);

    // 2. Heterogeneous GPU-hot (`hot_cap = 96`, `350 MiB` drafter reserve) || Zen 4 CPU `SpinPool` + DFlash2.
    let cache_dir =
        std::env::temp_dir().join(format!("xedeek_hybrid_moe_live_{}", std::process::id()));
    let opts_96 = HybridMoeOptions {
        max_ctx: 2048,
        max_chunk_m: 128,
        hot_experts_per_layer: Some(96),
        vram_extra_reserve_bytes: DFLASH_RESERVE_BYTES,
        enable_eplb: false,
        cpu_threads: 6,
        l2_cache_mb: 256,
        kv_cache_dir: Some(cache_dir.clone()),
        ..Default::default()
    };
    let runner_96 =
        HybridMoeRunner::load_with_dflash2(&model_path, &opts_96, &draft_path, spec_cfg)
            .expect("load hot96 + dflash2");
    assert_eq!(runner_96.runtime_info().hot_cap, 96);

    let base_96 = runner_96
        .forward_greedy_parity(&PROMPT_IDS, GEN_STEPS)
        .expect("hot96 M=1 baseline");
    let m1_96_tok_s =
        ((base_96.generated_ids.len().saturating_sub(1)) as f64) / (base_96.decode_ms / 1000.0);

    let spec_96 = run_dflash_greedy(&runner_96, &PROMPT_IDS, GEN_STEPS);
    assert_eq!(
        spec_96.generated, base_96.generated_ids,
        "hot96 DFlash2 speculative greedy output diverged from M=1 baseline"
    );
    assert_eq!(
        base_96.generated_ids, base_128.generated_ids,
        "hot96 M=1 diverged from hot128 M=1"
    );
    assert_zero_gtt_spill("HOT96+DFLASH2");

    let stats_96 = runner_96
        .with_target_mut(|t| Ok(t.runtime_stats()))
        .expect("runtime_stats");
    eprintln!(
        "[HOT96] load_ms={:.1} M=1_decode={:.2} tok/s DFlash2={:.2} tok/s accept={:.1}% mean_emit={:.2} hit_rate={:.1}%",
        runner_96.load_ms(),
        m1_96_tok_s,
        spec_96.tok_s,
        spec_96.accept_rate * 100.0,
        spec_96.tokens_per_step,
        stats_96.hit_rate() * 100.0,
    );
    runner_96.enter_idle().expect("hot96 enter_idle");
    drop(runner_96);

    // 3. Verify persisted `hot_order_*.bin` + async BCS EPLB + `moe_top_p` smoke on `hot_cap = 96`.
    let has_hot_bin = std::fs::read_dir(&cache_dir)
        .expect("read cache_dir")
        .filter_map(Result::ok)
        .any(|e| e.file_name().to_string_lossy().starts_with("hot_order_"));
    assert!(
        has_hot_bin,
        "expected persisted hot_order_*.bin in cache_dir"
    );

    let opts_eplb = HybridMoeOptions {
        enable_eplb: true,
        moe_top_p: 0.99,
        moe_min_k: 4,
        ..opts_96
    };
    let t_eplb0 = Instant::now();
    let runner_eplb =
        HybridMoeRunner::load_with_dflash2(&model_path, &opts_eplb, &draft_path, spec_cfg)
            .expect("load hot96 + eplb");
    let spec_eplb = run_dflash_greedy(&runner_eplb, &PROMPT_IDS, 32);
    assert_eq!(spec_eplb.generated.len(), 32);
    let eplb_stats = runner_eplb
        .with_target_mut(|t| Ok(t.runtime_stats()))
        .expect("eplb stats");
    eprintln!(
        "[HOT96+EPLB+TOPP] warm_total_ms={:.1} DFlash2={:.2} tok/s mean_k={:.2} hit_rate={:.1}% promo={}",
        t_eplb0.elapsed().as_secs_f64() * 1000.0,
        spec_eplb.tok_s,
        eplb_stats.mean_active_experts(),
        eplb_stats.hit_rate() * 100.0,
        eplb_stats.eplb_promotions,
    );
    assert_zero_gtt_spill("HOT96+EPLB");
    runner_eplb.enter_idle().expect("eplb enter_idle");
    let _ = std::fs::remove_dir_all(&cache_dir);
}
