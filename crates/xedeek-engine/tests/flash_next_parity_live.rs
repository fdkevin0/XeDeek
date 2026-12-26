//! Gate 2 live R60 180B greedy 32-token parity and zero-SYCL dynamic linkage verification.

mod common;

use std::process::Command;

use common::{kernels_dir, require_hf_model, tok_s, QWEN38_SHORT_PROMPT};
use xedeek_engine::{FlashNextLoadOptions, FlashNextRunner};

#[test]
fn gate2_zero_sycl_dynamic_linkage_ldd() {
    let exe = std::env::current_exe().expect("current_exe");
    let out = Command::new("ldd").arg(&exe).output().expect("run ldd");
    assert!(out.status.success(), "ldd failed: {}", out.status);
    let stdout = String::from_utf8_lossy(&out.stdout);
    assert!(
        !stdout.contains("libsycl"),
        "unexpected libsycl linkage in {}",
        exe.display()
    );
    assert!(
        !stdout.contains("libur_loader"),
        "unexpected libur_loader linkage in {}",
        exe.display()
    );
}

#[test]
#[ignore = "requires live Intel Arc A770 GPU / local model weights"]
fn gate2_r60_180b_greedy_32_token_parity_live() {
    let Some(model_path) = require_hf_model("qwen3.8-flash-next") else {
        return;
    };
    let opts = FlashNextLoadOptions {
        weight_precision: xedeek_core::model_registry::WeightPrecision::W4,
        kernels_dir: kernels_dir(),
        max_ctx: 512,
        hot_experts_per_layer: Some(123),
        vram_cap_bytes: Some((14.64_f64 * 1024.0 * 1024.0 * 1024.0) as u64),
        nonuniform_slots: true,
        enable_eplb: true,
        cpu_threads: 6,
        prefill_chunk_m: 64,
        pcie_miss_cap: 16,
        vram_extra_reserve_bytes: 0,
        ..FlashNextLoadOptions::default()
    };
    let runner = FlashNextRunner::load(&model_path, &opts).expect("load R60 model");
    let expected_32 = [
        248068, 198, 760, 1156, 16561, 264, 4145, 57879, 3296, 25, 328, 3710, 369, 279, 6511, 314,
        9338, 7285, 321, 7154, 264, 799, 1284, 17834, 4087, 13, 561, 4087, 369, 11751, 13, 353,
    ];
    let parity = runner
        .forward_greedy_parity(&QWEN38_SHORT_PROMPT, expected_32.len())
        .expect("R60 forward_greedy_parity");
    eprintln!(
        "[GATE2 R60] load_ms={:.2}, prefill_ms={:.2} ({:.2} tok/s), decode_ms={:.2} ({:.2} tok/s)",
        runner.load_ms(),
        parity.prefill_ms,
        tok_s(QWEN38_SHORT_PROMPT.len(), parity.prefill_ms),
        parity.decode_ms,
        tok_s(expected_32.len() - 1, parity.decode_ms),
    );
    assert!(
        parity.prefill_last_logits.iter().all(|v| v.is_finite()),
        "R60 prefill logits contain NaN/Inf"
    );
    assert_eq!(
        parity.generated_ids, expected_32,
        "R60 32-token greedy output diverged from golden baseline"
    );
}
