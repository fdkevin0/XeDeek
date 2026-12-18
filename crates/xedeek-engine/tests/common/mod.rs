//! Shared helpers for `xedeek-engine` live and synthetic integration tests.

#![allow(
    dead_code,
    reason = "each integration test binary uses a subset of shared helpers"
)]

use std::path::{Path, PathBuf};
use std::process::Command;
use std::time::Instant;

use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;
use xedeek_runtime::api::{
    GenMetrics, GenerateRequest, InferenceEngine, PromptCachePlan, TokenBatch,
};
use xedeek_runtime::sampler::SamplingParams;
use xedeek_runtime::telemetry::{HostProber, TelemetryProbePaths};

/// Canonical 73-token `reasoning_math` Qwen3.8 prompt from `bench/prompts.json`.
pub const QWEN38_REASONING_PROMPT: [i32; 73] = [
    248045, 8678, 198, 2523, 513, 264, 22825, 34780, 2781, 261, 13, 6712, 678, 2923, 13909, 28253,
    31626, 4613, 220, 248068, 1076, 248069, 9212, 11, 1179, 2873, 25835, 279, 1534, 7308, 1238,
    220, 248069, 13, 248046, 198, 248045, 846, 198, 44712, 318, 18, 22, 348, 220, 17, 24, 8, 471,
    220, 16, 16, 23, 13, 6712, 678, 944, 303, 220, 248068, 1076, 248069, 321, 2468, 279, 1534,
    7308, 13, 248046, 198, 248045, 74455, 198,
];

/// Canonical 20-token short Qwen3.8 prompt shared by Gate 2, prefill, and prefix-cache tests.
pub const QWEN38_SHORT_PROMPT: [i32; 20] = [
    248045, 846, 198, 3710, 369, 279, 6511, 314, 9338, 30, 21134, 303, 799, 11316, 13, 248046, 198,
    248045, 74455, 198,
];

pub fn test_model_dir() -> PathBuf {
    std::env::var_os("XEDEEK_TEST_MODEL_DIR").map_or_else(|| PathBuf::from("models"), PathBuf::from)
}

pub fn test_model_path(rel: &str) -> PathBuf {
    test_model_dir().join(rel)
}

pub fn has_hf_dir(dir: &Path) -> bool {
    dir.join("config.json").is_file()
}

pub fn require_hf_model(rel: &str) -> Option<PathBuf> {
    let p = test_model_path(rel);
    if has_hf_dir(&p) {
        Some(p)
    } else {
        eprintln!("[SKIP] missing HF model directory: {}", p.display());
        None
    }
}

pub fn require_hf_pair(model_rel: &str, draft_rel: &str) -> Option<(PathBuf, PathBuf)> {
    let (m, d) = (test_model_path(model_rel), test_model_path(draft_rel));
    if has_hf_dir(&m) && has_hf_dir(&d) {
        Some((m, d))
    } else {
        eprintln!(
            "[SKIP] missing HF model/draft directory: {}, {}",
            m.display(),
            d.display()
        );
        None
    }
}

pub fn kernels_dir() -> PathBuf {
    xedeek_l0::resolve_kernels_path()
}

pub fn tok_s(tokens: usize, ms: f64) -> f64 {
    (tokens as f64) / (ms / 1000.0)
}

pub fn temp07_sampling() -> SamplingParams {
    SamplingParams {
        temperature: 0.7,
        top_p: 0.9,
        top_k: 40,
        repetition_penalty: 1.0,
        seed: 42,
        ..SamplingParams::greedy()
    }
}

pub fn generate_synthetic_fixture(
    moe_quant: &str,
    out_dir: &Path,
    out_golden: &Path,
    reuse_existing: bool,
) {
    if reuse_existing && has_hf_dir(out_dir) && out_golden.is_file() {
        return;
    }
    let script =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/golden/synthetic_flash_next.py");
    let status = Command::new("uv")
        .args([
            "run",
            "--with",
            "numpy",
            "python3",
            &script.to_string_lossy(),
            "--synthetic-flash-next",
            "--moe-quant",
            moe_quant,
            "--out-dir",
            &out_dir.to_string_lossy(),
            "--golden-out",
            &out_golden.to_string_lossy(),
        ])
        .status()
        .expect("spawn uv python3 synthetic converter");
    assert!(status.success(), "synthetic converter failed: {status}");
}

pub fn run_generate_sync(
    engine: &dyn InferenceEngine,
    prompt_ids: &[i32],
    cache_plan: PromptCachePlan,
    max_tokens: usize,
    eos_id: i32,
    sampling: SamplingParams,
) -> (GenMetrics, f64) {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("build tokio runtime");
    rt.block_on(async {
        let (tx, mut rx) = mpsc::channel::<TokenBatch>(128);
        let req = GenerateRequest {
            prompt_ids: prompt_ids.to_vec(),
            cache_plan,
            max_tokens,
            eos_id,
            stop_token_ids: Vec::new(),
            sampling,
            multimodal_inputs: Vec::new(),
        };
        let t0 = Instant::now();
        let gen_fut = engine.generate(req, tx, CancellationToken::new());
        let recv_fut = async {
            let (mut ttft_ms, mut streamed) = (None, Vec::new());
            while let Some(batch) = rx.recv().await {
                if ttft_ms.is_none() && !batch.tokens.is_empty() {
                    ttft_ms = Some(t0.elapsed().as_secs_f64() * 1000.0);
                }
                streamed.extend(batch.tokens);
            }
            (ttft_ms, streamed)
        };
        let (res, (ttft_ms, streamed)) = tokio::join!(gen_fut, recv_fut);
        let metrics = res.expect("InferenceEngine::generate");
        assert_eq!(metrics.generated, streamed, "streamed tokens mismatch");
        let eff_ttft = ttft_ms.unwrap_or(metrics.prefill_ms);
        (metrics, eff_ttft)
    })
}

pub fn run_generate_greedy(
    engine: &dyn InferenceEngine,
    prompt_ids: &[i32],
    max_tokens: usize,
    eos_id: i32,
) -> GenMetrics {
    run_generate_sync(
        engine,
        prompt_ids,
        PromptCachePlan::default(),
        max_tokens,
        eos_id,
        SamplingParams::greedy(),
    )
    .0
}

pub fn assert_logits_bit_exact(a: &[f32], b: &[f32], label: &str) {
    assert_eq!(a.len(), b.len(), "{label}: logit length mismatch");
    for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
        assert_eq!(
            x.to_bits(),
            y.to_bits(),
            "{label}: logit[{i}] mismatch: {x} (0x{:08x}) vs {y} (0x{:08x})",
            x.to_bits(),
            y.to_bits()
        );
    }
}

pub fn assert_zero_gtt_spill(label: &str) {
    let ht = HostProber::new(TelemetryProbePaths::default()).sample(true);
    let spill = ht.drm_gtt_spill_mb.unwrap_or(0.0);
    eprintln!(
        "[{label}] vram_total={:?} vram_res={:?} sys_res={:?} drm_gtt_spill_mb={spill:.3}",
        ht.gpu_vram_total_bytes, ht.gpu_vram_resident_bytes, ht.gpu_system_resident_bytes
    );
    assert_eq!(spill, 0.0, "{label}: non-zero drm_gtt_spill_mb={spill}");
}
