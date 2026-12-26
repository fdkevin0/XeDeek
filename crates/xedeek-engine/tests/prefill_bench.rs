//! Wave 3C-1 prefill throughput & optimization benchmark (`pp512 >= 480 tok/s`, `pp4096 >= 650 tok/s`).

mod common;

use common::{kernels_dir, require_hf_model, tok_s, QWEN38_SHORT_PROMPT};
use xedeek_engine::{FlashNextLoadOptions, FlashNextRunner};

#[test]
#[ignore = "requires live Intel Arc A770 GPU / local model weights"]
fn prefill_bench_r60_pp512_pp4096_live() {
    let Some(model_path) = require_hf_model("qwen3.8-flash-next") else {
        return;
    };
    let opts = FlashNextLoadOptions {
        weight_precision: xedeek_core::model_registry::WeightPrecision::W4,
        kernels_dir: kernels_dir(),
        max_ctx: 4608,
        hot_experts_per_layer: Some(123),
        vram_cap_bytes: Some((14.64_f64 * 1024.0 * 1024.0 * 1024.0) as u64),
        nonuniform_slots: true,
        enable_eplb: false,
        cpu_threads: 0,
        prefill_chunk_m: 512,
        pcie_miss_cap: 16,
        vram_extra_reserve_bytes: 0,
        ..FlashNextLoadOptions::default()
    };
    let runner = FlashNextRunner::load(&model_path, &opts).expect("load R60 model");
    let make_prompt = |len: usize| -> Vec<i32> {
        QWEN38_SHORT_PROMPT
            .iter()
            .copied()
            .cycle()
            .take(len)
            .collect()
    };

    let _ = runner
        .forward_greedy_parity(&QWEN38_SHORT_PROMPT, 1)
        .expect("warmup");
    let p512 = make_prompt(512);
    let out512_cold = runner.forward_greedy_parity(&p512, 1).expect("pp512_cold");
    eprintln!(
        "[PREFILL_BENCH] pp512 (cold): {:.2} ms ({:.2} tok/s)",
        out512_cold.prefill_ms,
        tok_s(512, out512_cold.prefill_ms)
    );

    let out512 = runner.forward_greedy_parity(&p512, 1).expect("pp512");
    let pp512_tok_s = tok_s(512, out512.prefill_ms);
    eprintln!(
        "[PREFILL_BENCH] pp512 (warm): {:.2} ms ({pp512_tok_s:.2} tok/s), first_tok={}",
        out512.prefill_ms, out512.generated_ids[0]
    );
    assert!(out512.prefill_last_logits.iter().all(|v| v.is_finite()));

    let out4096 = runner
        .forward_greedy_parity(&make_prompt(4096), 1)
        .expect("pp4096");
    let pp4096_tok_s = tok_s(4096, out4096.prefill_ms);
    eprintln!(
        "[PREFILL_BENCH] pp4096: {:.2} ms ({pp4096_tok_s:.2} tok/s), first_tok={}",
        out4096.prefill_ms, out4096.generated_ids[0]
    );
    assert!(out4096.prefill_last_logits.iter().all(|v| v.is_finite()));
    assert!(
        pp512_tok_s >= 480.0,
        "pp512 {pp512_tok_s:.2} tok/s < 480.0 tok/s target"
    );
    assert!(
        pp4096_tok_s >= 650.0,
        "pp4096 {pp4096_tok_s:.2} tok/s < 650.0 tok/s target"
    );
}
