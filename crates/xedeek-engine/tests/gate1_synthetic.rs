//! Gate 1 live Arc A770 parity & streaming test against synthetic Flash-Next FP64 golden reference.

mod common;

use common::{generate_synthetic_fixture, kernels_dir, run_generate_greedy};
use serde::Deserialize;
use xedeek_engine::{FlashNextLoadOptions, FlashNextRunner};

#[derive(Debug, Deserialize)]
struct GoldenJson {
    prompt_ids: Vec<i32>,
    prefill_last_logits_head16: Vec<f32>,
    generated_ids: Vec<i32>,
}

fn cosine_and_max_err(a: &[f32], b: &[f32]) -> (f64, f64) {
    let (mut dot, mut na, mut nb, mut max_err) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for (&x, &y) in a.iter().zip(b) {
        let (xf, yf) = (f64::from(x), f64::from(y));
        dot += xf * yf;
        na += xf * xf;
        nb += yf * yf;
        max_err = max_err.max((xf - yf).abs());
    }
    let denom = na.sqrt() * nb.sqrt();
    (if denom == 0.0 { 0.0 } else { dot / denom }, max_err)
}

fn verify_mode_and_streaming(moe_quant: &str, hot_cap: usize, chunk_m: usize) {
    let base = std::env::temp_dir().join(format!("xedeek_gate1_{moe_quant}"));
    std::fs::create_dir_all(&base).expect("create temp dir");
    let (hf_dir, golden_path) = (
        base.join("synth_flash_next_hf"),
        base.join("synth_flash_next.json"),
    );
    generate_synthetic_fixture(moe_quant, &hf_dir, &golden_path, false);

    let golden: GoldenJson =
        serde_json::from_slice(&std::fs::read(&golden_path).expect("read golden"))
            .expect("parse golden json");
    let opts = FlashNextLoadOptions {
        weight_precision: xedeek_core::model_registry::WeightPrecision::W4,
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
    };
    let runner = FlashNextRunner::load(&hf_dir, &opts).expect("load synthetic Flash-Next runner");
    let parity = runner
        .forward_greedy_parity(&golden.prompt_ids, golden.generated_ids.len())
        .expect("forward_greedy_parity");
    let (cos, max_err) = cosine_and_max_err(
        &parity.prefill_last_logits[..16],
        &golden.prefill_last_logits_head16,
    );
    eprintln!(
        "[GATE1 {moe_quant} hot={hot_cap} cm={chunk_m}] cos={cos:.8}, max_abs_err={max_err:.6}, load_ms={:.2}, prefill_ms={:.2}, decode_ms={:.2}, gen={:?}",
        runner.load_ms(), parity.prefill_ms, parity.decode_ms, parity.generated_ids
    );
    assert!(cos >= 0.99995, "cosine similarity {cos} < 0.99995");
    assert!(max_err < 0.05, "max abs logit err {max_err} >= 0.05");
    assert_eq!(parity.generated_ids, golden.generated_ids);

    // `run_generate_greedy` also asserts streamed token batches equal `metrics.generated`.
    let metrics = run_generate_greedy(&runner, &golden.prompt_ids, golden.generated_ids.len(), -1);
    assert_eq!(metrics.generated, golden.generated_ids);
}

#[test]
#[ignore = "requires live Intel Arc A770 GPU / local model weights"]
fn gate1_synthetic_w3_gu_w4_dn_parity_and_streaming() {
    for (hot_cap, chunk_m) in [(8, 64), (20, 64), (0, 64), (8, 1)] {
        verify_mode_and_streaming("w3_gu_w4_dn", hot_cap, chunk_m);
    }
}

#[test]
#[ignore = "requires live Intel Arc A770 GPU / local model weights"]
fn gate1_synthetic_w4a16_g128_parity_and_streaming() {
    for (hot_cap, chunk_m) in [(20, 1), (0, 64), (20, 64), (8, 64)] {
        verify_mode_and_streaming("w4a16_g128", hot_cap, chunk_m);
    }
}
