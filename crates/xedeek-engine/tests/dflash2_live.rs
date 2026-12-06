//! Live A770 DFlash2 speculative decoding parity and throughput benchmark (`k=5, lookup_chain=3`).

use std::path::PathBuf;
use std::time::Instant;

use xedeek_engine::decode::forward_single_token;
use xedeek_engine::loader::load_flash_next_model;
use xedeek_engine::model_types::FlashNextLoadOptions;
use xedeek_engine::policy::AdaptiveKMode;
use xedeek_engine::prefill::prefill_tokens;
use xedeek_engine::runtime_ops::reset_states;
use xedeek_engine::spec_decode::{SpecDecodeConfig, SpeculativeDecoder};
use xedeek_runtime::sampler::SamplingParams;

fn test_model_dir() -> PathBuf {
    std::env::var_os("XEDEEK_TEST_MODEL_DIR").map_or_else(|| PathBuf::from("models"), PathBuf::from)
}

// Canonical `reasoning_math` prompt from `bench/prompts.json` (73 tokens).
const REASONING_MATH_PROMPT: [i32; 73] = [
    248045, 8678, 198, 2523, 513, 264, 22825, 34780, 2781, 261, 13, 6712, 678, 2923, 13909, 28253,
    31626, 4613, 220, 248068, 1076, 248069, 9212, 11, 1179, 2873, 25835, 279, 1534, 7308, 1238,
    220, 248069, 13, 248046, 198, 248045, 846, 198, 44712, 318, 18, 22, 348, 220, 17, 24, 8, 471,
    220, 16, 16, 23, 13, 6712, 678, 944, 303, 220, 248068, 1076, 248069, 321, 2468, 279, 1534,
    7308, 13, 248046, 198, 248045, 74455, 198,
];

#[test]
fn dflash2_r60_180b_greedy_parity_and_throughput_live() {
    let model_dir = test_model_dir();
    let model_path = model_dir.join("qwen3.8-flash-next");
    let draft_path = model_dir.join("qwen3.8-flash-next-dflash2");
    if !model_path.join("config.json").is_file() || !draft_path.join("config.json").is_file() {
        eprintln!("[SKIP] missing Qwen3.8-Flash-Next or DFlash2 HF model directory");
        return;
    }

    let spec_cfg = SpecDecodeConfig {
        draft_k: 5,
        adaptive_k: AdaptiveKMode::Off,
        draft_conf: 0.05,
        lookup_chain: 3,
        use_prompt_lookup: true,
    };
    let eos_id = 248046;
    let gen_steps = 256usize;
    let prompt_ids = &REASONING_MATH_PROMPT;

    // 1. Lossless greedy parity gate (`enable_eplb: false` so M=1 and M=2..6 evaluate identical hot/cold residency).
    let mut parity_opts = FlashNextLoadOptions {
        max_ctx: 2048,
        vram_cap_bytes: Some((14.35_f64 * 1024.0 * 1024.0 * 1024.0) as u64),
        vram_extra_reserve_bytes: 640 * 1024 * 1024,
        nonuniform_slots: true,
        enable_eplb: false,
        cpu_threads: 6,
        prefill_chunk_m: 64,
        ..FlashNextLoadOptions::default()
    };
    let mut model =
        load_flash_next_model(&model_path, &parity_opts).expect("load R60 Target (parity)");
    let mut decoder =
        SpeculativeDecoder::new(&mut model, &draft_path, spec_cfg).expect("load DFlash2 drafter");

    reset_states(&mut model).expect("reset_states baseline");
    let t_base0 = Instant::now();
    let (first_tok, _) =
        prefill_tokens(&mut model, prompt_ids, 0, true, false).expect("prefill baseline");
    let mut baseline = Vec::with_capacity(gen_steps);
    baseline.push(first_tok);
    let mut cur = first_tok;
    let mut pos = prompt_ids.len();
    while baseline.len() < gen_steps && cur != eos_id {
        let (next, _) = forward_single_token(&mut model, cur, pos, true, false, true, false)
            .expect("forward_single_token baseline");
        baseline.push(next);
        cur = next;
        pos += 1;
    }
    let baseline_ms = t_base0.elapsed().as_secs_f64() * 1000.0;

    let (spec_parity, _) = decoder
        .generate(
            &mut model,
            prompt_ids,
            gen_steps,
            eos_id,
            &SamplingParams::greedy(),
        )
        .expect("dflash2 parity generate");
    assert_eq!(
        spec_parity, baseline,
        "DFlash2 speculative greedy output must be 100% bit-exact with M=1 forward_single_token"
    );
    drop(decoder);
    drop(model);

    // 2. Steady-state EPLB throughput gate (`k=5, adaptive=Calibrated, lookup_chain=3`).
    parity_opts.enable_eplb = true;
    let mut model =
        load_flash_next_model(&model_path, &parity_opts).expect("load R60 Target (eplb)");
    let mut decoder =
        SpeculativeDecoder::new(&mut model, &draft_path, spec_cfg).expect("load DFlash2 drafter");
    for _ in 0..3 {
        let _ = decoder
            .generate(
                &mut model,
                prompt_ids,
                gen_steps,
                eos_id,
                &SamplingParams::greedy(),
            )
            .expect("dflash2 residency warmup");
    }
    let (spec_tokens, stats) = decoder
        .generate(
            &mut model,
            prompt_ids,
            gen_steps,
            eos_id,
            &SamplingParams::greedy(),
        )
        .expect("dflash2 speculative generate");

    let spec_tok_s = ((spec_tokens.len().saturating_sub(1)) as f64) / (stats.decode_ms / 1000.0);
    let mean_emit = (stats.total_emitted as f64) / (stats.verify_rounds.max(1) as f64);
    let accept_rate = if stats.total_draft_proposed > 0 {
        (stats.total_draft_accepted as f64) / (stats.total_draft_proposed as f64)
    } else {
        0.0
    };
    eprintln!(
        "[DFLASH2 R60] parity={}/{} hot_cap={} dflash2_vram={:.1}MiB baseline_ms={:.1} prefill_ms={:.1} decode_ms={:.1} spec_tok_s={:.2} tok/s rounds={} emitted={} mean_emit={:.2} accept_rate={:.1}% draft_ms={:.1} verify_ms={:.1} k_hist={:?}",
        spec_parity.len(),
        baseline.len(),
        model.hot_cap,
        decoder.vram_bytes() as f64 / (1024.0 * 1024.0),
        baseline_ms,
        stats.prefill_ms,
        stats.decode_ms,
        spec_tok_s,
        stats.verify_rounds,
        stats.total_emitted,
        mean_emit,
        accept_rate * 100.0,
        stats.draft_ms,
        stats.verify_ms,
        stats.k_choice_counts,
    );

    assert_eq!(
        spec_tokens, baseline,
        "EPLB steady-state output drifted from M=1 baseline"
    );
    assert!(
        spec_tok_s > 86.0,
        "DFlash2 speculative decode {spec_tok_s:.2} tok/s below > 86 tok/s target"
    );
}
