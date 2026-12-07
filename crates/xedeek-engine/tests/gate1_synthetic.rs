//! Gate 1 live Arc A770 parity & streaming test against synthetic Flash-Next FP64 golden reference.

use std::path::{Path, PathBuf};
use std::process::Command;

use serde::Deserialize;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;
use xedeek_engine::{FlashNextLoadOptions, FlashNextRunner};
use xedeek_runtime::api::{GenerateRequest, InferenceEngine, PromptCachePlan, TokenBatch};
use xedeek_runtime::sampler::SamplingParams;

#[derive(Debug, Deserialize)]
struct GoldenJson {
    prompt_ids: Vec<i32>,
    prefill_last_logits_head16: Vec<f32>,
    generated_ids: Vec<i32>,
}

fn kernels_dir() -> PathBuf {
    xedeek_l0::resolve_kernels_path()
}

fn generate_synthetic_fixture(moe_quant: &str, out_dir: &Path, out_golden: &Path) {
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

fn cosine_and_max_err(a: &[f32], b: &[f32]) -> (f64, f64) {
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    let mut max_err = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = f64::from(x);
        let yf = f64::from(y);
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
        max_err = max_err.max((xf - yf).abs());
    }
    let denom = na.sqrt() * nb.sqrt();
    let cos = if denom == 0.0 { 0.0 } else { dot / denom };
    (cos, max_err)
}

fn synthetic_loader_opts(hot_cap: usize, chunk_m: usize) -> FlashNextLoadOptions {
    FlashNextLoadOptions {
        kernels_dir: kernels_dir(),
        max_ctx: 256,
        hot_experts_per_layer: Some(hot_cap),
        vram_cap_bytes: None,
        nonuniform_slots: false,
        enable_eplb: false,
        cpu_threads: 4,
        prefill_chunk_m: chunk_m,
        pcie_miss_cap: 16,
        vram_extra_reserve_bytes: 0,
        ..FlashNextLoadOptions::default()
    }
}

fn verify_mode_and_streaming(moe_quant: &str, hot_cap: usize, chunk_m: usize) {
    let base = std::env::temp_dir().join(format!("xedeek_gate1_{moe_quant}"));
    std::fs::create_dir_all(&base).expect("create temp dir");
    let hf_dir = base.join("synth_flash_next_hf");
    let golden_path = base.join("synth_flash_next.json");
    generate_synthetic_fixture(moe_quant, &hf_dir, &golden_path);

    let golden: GoldenJson =
        serde_json::from_slice(&std::fs::read(&golden_path).expect("read golden"))
            .expect("parse golden json");
    let runner = FlashNextRunner::load(&hf_dir, &synthetic_loader_opts(hot_cap, chunk_m))
        .expect("load synthetic Flash-Next runner");
    let parity = runner
        .forward_greedy_parity(&golden.prompt_ids, golden.generated_ids.len())
        .expect("forward_greedy_parity");
    let (cos, max_err) = cosine_and_max_err(
        &parity.prefill_last_logits[..16],
        &golden.prefill_last_logits_head16,
    );
    eprintln!(
        "[GATE1 {moe_quant} hot={hot_cap} cm={chunk_m}] cos={cos:.8}, max_abs_err={max_err:.6}, load_ms={:.2}, prefill_ms={:.2}, decode_ms={:.2}, gen={:?}",
        runner.load_ms(),
        parity.prefill_ms,
        parity.decode_ms,
        parity.generated_ids
    );
    assert!(cos >= 0.99995, "cosine similarity {cos} < 0.99995");
    assert!(max_err < 0.05, "max abs logit err {max_err} >= 0.05");
    assert_eq!(parity.generated_ids, golden.generated_ids);

    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("build tokio runtime");
    let (tx, mut rx) = mpsc::channel::<TokenBatch>(16);
    let req = GenerateRequest {
        prompt_ids: golden.prompt_ids,
        cache_plan: PromptCachePlan::default(),
        max_tokens: golden.generated_ids.len(),
        eos_id: -1,
        stop_token_ids: Vec::new(),
        sampling: SamplingParams::greedy(),
        multimodal_inputs: Vec::new(),
    };
    let metrics = rt
        .block_on(runner.generate(req, tx, CancellationToken::new()))
        .expect("InferenceEngine::generate");
    assert_eq!(metrics.generated, golden.generated_ids);
    let mut streamed = Vec::new();
    while let Ok(batch) = rx.try_recv() {
        streamed.extend(batch.tokens);
    }
    assert_eq!(streamed, golden.generated_ids);
}

#[test]
fn gate1_synthetic_w3_gu_w4_dn_parity_and_streaming() {
    verify_mode_and_streaming("w3_gu_w4_dn", 8, 64);
    verify_mode_and_streaming("w3_gu_w4_dn", 20, 64);
    verify_mode_and_streaming("w3_gu_w4_dn", 0, 64);
    verify_mode_and_streaming("w3_gu_w4_dn", 8, 1);
}

#[test]
fn gate1_synthetic_w4a16_g128_parity_and_streaming() {
    verify_mode_and_streaming("w4a16_g128", 20, 1);
    verify_mode_and_streaming("w4a16_g128", 0, 64);
    verify_mode_and_streaming("w4a16_g128", 20, 64);
    verify_mode_and_streaming("w4a16_g128", 8, 64);
}
