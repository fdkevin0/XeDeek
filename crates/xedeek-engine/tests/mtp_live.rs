//! Live Arc A770 diagnostic, parity, and throughput benchmark for Qwen4 MTP (`NEXTN`).

use std::path::PathBuf;
use std::time::Instant;

use xedeek_engine::decode::forward_single_token;
use xedeek_engine::loader::load_flash_next_model;
use xedeek_engine::model_types::FlashNextLoadOptions;
use xedeek_engine::prefill::prefill_tokens;
use xedeek_engine::runtime_ops::reset_states;
use xedeek_engine::spec_decode::{SpecDecodeConfig, SpeculativeDecoder};
use xedeek_runtime::sampler::SamplingParams;

// Canonical `reasoning_math` prompt (73 tokens).
const REASONING_MATH_PROMPT: [i32; 73] = [
    248045, 8678, 198, 2523, 513, 264, 22825, 34780, 2781, 261, 13, 6712, 678, 2923, 13909, 28253,
    31626, 4613, 220, 248068, 1076, 248069, 9212, 11, 1179, 2873, 25835, 279, 1534, 7308, 1238,
    220, 248069, 13, 248046, 198, 248045, 846, 198, 44712, 318, 18, 22, 348, 220, 17, 24, 8, 471,
    220, 16, 16, 23, 13, 6712, 678, 944, 303, 220, 248068, 1076, 248069, 321, 2468, 279, 1534,
    7308, 13, 248046, 198, 248045, 74455, 198,
];

// Technical prose prompt (English).
const PROSE_PROMPT: [i32; 34] = [
    248045, 846, 198, 840, 20772, 279, 15517, 315, 6469, 14635, 4944, 59607, 11, 2670, 472, 5402,
    11, 444, 17, 6508, 11, 323, 4735, 3550, 304, 2797, 10913, 35664, 13, 248046, 198, 248045,
    74455, 198,
];

// Rust code generation prompt.
const CODE_PROMPT: [i32; 34] = [
    248045, 846, 198, 7985, 264, 5624, 11, 86814, 21783, 8130, 315, 458, 444, 10862, 6508, 448,
    507, 7, 16, 8, 633, 323, 2182, 7528, 1667, 902, 20031, 2038, 510, 248046, 198, 248045, 74455,
    198,
];

// Chinese technical prose prompt.
const ZH_PROSE_PROMPT: [i32; 39] = [
    248045, 846, 198, 96220, 98153, 98682, 97712, 95779, 98277, 103725, 111892, 96875, 118267,
    121966, 9616, 8068, 21473, 3588, 3574, 7313, 100043, 3709, 98249, 141614, 103725, 5205, 97622,
    103725, 103838, 95793, 121932, 103902, 111396, 1710, 248046, 198, 248045, 74455, 198,
];

// Chinese technical prose prompt with empty <think></think> to force immediate Chinese output.
const ZH_DIRECT_PROMPT: [i32; 43] = [
    248045, 846, 198, 96220, 98153, 98682, 97712, 95779, 98277, 103725, 111892, 96875, 118267,
    121966, 9616, 8068, 21473, 3588, 3574, 7313, 100043, 3709, 98249, 141614, 103725, 5205, 97622,
    103725, 103838, 95793, 121932, 103902, 111396, 1710, 248046, 198, 248045, 74455, 198, 248068,
    198, 248069, 198,
];

// Chinese + Rust code prompt.
const ZH_CODE_PROMPT: [i32; 42] = [
    248045, 846, 198, 139054, 32671, 220, 96674, 96125, 113711, 104596, 96520, 436, 34810, 220,
    111734, 97318, 3709, 97273, 496, 7, 16, 8, 220, 95726, 615, 220, 95793, 2113, 220, 97324, 3709,
    116812, 99986, 112853, 97707, 96620, 1710, 248046, 198, 248045, 74455, 198,
];

fn test_model_dir() -> PathBuf {
    std::env::var_os("XEDEEK_TEST_MODEL_DIR").map_or_else(|| PathBuf::from("models"), PathBuf::from)
}

#[test]
#[ignore = "requires live Arc A770 GPU and Qwen4-35B-A3B model + MTP draft"]
fn qwen4_mtp_live_parity_and_acceptance() {
    let model_dir = test_model_dir();
    let model_path = model_dir.join("qwen4-35b-a3b");
    let draft_path = model_path.clone();

    let opts = FlashNextLoadOptions {
        kernels_dir: xedeek_l0::resolve_kernels_path(),
        max_ctx: 16384,
        vram_extra_reserve_bytes: 460 * 1024 * 1024,
        max_batch_size: 1,
        ..FlashNextLoadOptions::default()
    };
    let mut model = load_flash_next_model(&model_path, &opts).expect("load target");
    let mut dec = SpeculativeDecoder::new(&mut model, &draft_path, SpecDecodeConfig::default())
        .expect("load MTP");
    assert!(dec.is_mtp(), "expected Qwen4 MTP backend");
    eprintln!(
        "Loaded: MTP vram={:.1} MiB",
        dec.vram_bytes() as f64 / (1024.0 * 1024.0)
    );

    // Warmup both baseline and MTP once to fault in PLE pages and warm GPU clocks.
    let _ = dec
        .generate(
            &mut model,
            &REASONING_MATH_PROMPT,
            16,
            -1,
            &SamplingParams::greedy(),
        )
        .expect("warmup");

    let golden_prompt: Vec<i32> = (100..108).collect();
    let cases: [(&str, &[i32], usize); 4] = [
        ("golden_syn8", &golden_prompt, 16),
        ("reasoning_math", &REASONING_MATH_PROMPT, 128),
        ("prose_en", &PROSE_PROMPT, 128),
        ("code_rs", &CODE_PROMPT, 128),
    ];

    for (name, prompt_ids, max_new) in cases {
        // Baseline M=1 greedy
        reset_states(&mut model).expect("reset base");
        let (mut cur, _) =
            prefill_tokens(&mut model, prompt_ids, 0, true, false).expect("prefill base");
        let mut base_out = vec![cur];
        let tb0 = Instant::now();
        for i in 1..max_new {
            let (nxt, _) = forward_single_token(
                &mut model,
                cur,
                prompt_ids.len() + i - 1,
                true,
                false,
                true,
                false,
            )
            .expect("decode base");
            base_out.push(nxt);
            cur = nxt;
        }
        let base_ms = tb0.elapsed().as_secs_f64() * 1000.0;
        let base_tps = (max_new - 1) as f64 / (base_ms / 1000.0);

        // MTP k=1 greedy
        let (mtp_out, stats) = dec
            .generate(
                &mut model,
                prompt_ids,
                max_new,
                -1,
                &SamplingParams::greedy(),
            )
            .expect("mtp generate");

        let first_diff = base_out
            .iter()
            .zip(mtp_out.iter())
            .position(|(a, b)| a != b);
        let alpha = if stats.total_draft_proposed > 0 {
            stats.total_draft_accepted as f64 / stats.total_draft_proposed as f64
        } else {
            0.0
        };
        let mean_emit = if stats.verify_rounds > 0 {
            stats.total_emitted as f64 / stats.verify_rounds as f64
        } else {
            0.0
        };
        let mtp_tps = (mtp_out.len().saturating_sub(1) as f64) / (stats.decode_ms / 1000.0);
        eprintln!(
            "[{name:14}] base={base_tps:6.2} tok/s ({:5.2}ms/tok) | mtp={mtp_tps:6.2} tok/s ({:.2}x) | alpha={alpha:.3} ({:2}/{:2}) emit={mean_emit:.3} | T_draft={:.3}ms T_verify={:.3}ms | parity={} diff={first_diff:?}",
            base_ms / (max_new - 1) as f64,
            mtp_tps / base_tps,
            stats.total_draft_accepted,
            stats.total_draft_proposed,
            stats.draft_ms / stats.verify_rounds.max(1) as f64,
            stats.verify_ms / stats.verify_rounds.max(1) as f64,
            base_out == mtp_out,
        );
    }
}

#[test]
#[ignore = "requires live Arc A770 GPU and Qwen4-35B-A3B model + MTP drafts"]
fn qwen4_mtp_ab_k1_k2_k3_bilingual() {
    let model_dir = test_model_dir();
    let model_path = model_dir.join("qwen4-35b-a3b");
    let drafts: [(&str, PathBuf); 1] = [("embedded-mtp", model_path.clone())];

    let opts = FlashNextLoadOptions {
        kernels_dir: xedeek_l0::resolve_kernels_path(),
        max_ctx: 16384,
        vram_extra_reserve_bytes: 520 * 1024 * 1024,
        max_batch_size: 1,
        ..FlashNextLoadOptions::default()
    };
    let mut model = load_flash_next_model(&model_path, &opts).expect("load target");

    let cases: [(&str, &[i32], usize); 5] = [
        ("code_rs", &CODE_PROMPT, 128),
        ("prose_en", &PROSE_PROMPT, 128),
        ("zh_code", &ZH_CODE_PROMPT, 128),
        ("zh_prose", &ZH_PROSE_PROMPT, 128),
        ("zh_direct", &ZH_DIRECT_PROMPT, 128),
    ];

    // Warmup GPU & PLE pages.
    reset_states(&mut model).expect("reset warmup");
    let (mut w_cur, _) =
        prefill_tokens(&mut model, &CODE_PROMPT, 0, true, false).expect("prefill warmup");
    for i in 1..16 {
        let (nxt, _) = forward_single_token(
            &mut model,
            w_cur,
            CODE_PROMPT.len() + i - 1,
            true,
            false,
            true,
            false,
        )
        .expect("decode warmup");
        w_cur = nxt;
    }

    // 1. M=1 greedy baseline for all 4 prompts.
    let mut baselines: Vec<(&str, Vec<i32>, f64)> = Vec::new();
    for (name, prompt_ids, max_new) in cases {
        reset_states(&mut model).expect("reset base");
        let (mut cur, _) =
            prefill_tokens(&mut model, prompt_ids, 0, true, false).expect("prefill base");
        let mut base_out = vec![cur];
        let tb0 = Instant::now();
        for i in 1..max_new {
            let (nxt, _) = forward_single_token(
                &mut model,
                cur,
                prompt_ids.len() + i - 1,
                true,
                false,
                true,
                false,
            )
            .expect("decode base");
            base_out.push(nxt);
            cur = nxt;
        }
        let base_ms = tb0.elapsed().as_secs_f64() * 1000.0;
        let base_tps = (max_new - 1) as f64 / (base_ms / 1000.0);
        let tpot_ms = base_ms / (max_new - 1) as f64;
        eprintln!("[BASE M=1   ] [{name:8}] {base_tps:6.2} tok/s | tpot={tpot_ms:5.2}ms");
        baselines.push((name, base_out, base_tps));
    }

    // 2. Sweep each draft archive across k=1, k=2, k=3.
    for (draft_label, draft_path) in &drafts {
        if !draft_path.is_dir() {
            eprintln!("[SKIP] {draft_label}: {} not found", draft_path.display());
            continue;
        }
        for k in [1usize, 2, 3] {
            let cfg = SpecDecodeConfig {
                draft_k: k,
                ..SpecDecodeConfig::default()
            };
            let mut dec = SpeculativeDecoder::new(&mut model, draft_path, cfg).expect("load MTP");
            assert!(dec.is_mtp());
            // Warmup once for this draft+k.
            let _ = dec
                .generate(&mut model, &CODE_PROMPT, 16, -1, &SamplingParams::greedy())
                .expect("warmup mtp");

            for ((name, prompt_ids, max_new), (_, base_out, base_tps)) in
                cases.iter().zip(baselines.iter())
            {
                let (mtp_out, stats) = dec
                    .generate(
                        &mut model,
                        prompt_ids,
                        *max_new,
                        -1,
                        &SamplingParams::greedy(),
                    )
                    .expect("mtp generate");
                let exact = base_out == &mtp_out;
                let first_diff = base_out
                    .iter()
                    .zip(mtp_out.iter())
                    .position(|(a, b)| a != b);
                let accept_rate = if stats.total_draft_proposed > 0 {
                    stats.total_draft_accepted as f64 / stats.total_draft_proposed as f64
                } else {
                    0.0
                };
                let avg_toks_per_step = if stats.verify_rounds > 0 {
                    stats.total_emitted as f64 / stats.verify_rounds as f64
                } else {
                    0.0
                };
                let dec_toks = mtp_out.len().saturating_sub(1).max(1) as f64;
                let tps = dec_toks / (stats.decode_ms / 1000.0);
                let tpot_ms = stats.decode_ms / dec_toks;
                eprintln!(
                    "[{draft_label:13} k={k} M={}] [{name:11}] {tps:6.2} tok/s ({:.2}x) | tpot={tpot_ms:5.2}ms | avg_tok/step={avg_toks_per_step:.3} | accept={:.1}% ({:3}/{:3}) | T_draft={:.2}ms T_verify={:.2}ms | parity={exact} diff={first_diff:?}",
                    k + 1,
                    tps / base_tps,
                    accept_rate * 100.0,
                    stats.total_draft_accepted,
                    stats.total_draft_proposed,
                    stats.draft_ms / stats.verify_rounds.max(1) as f64,
                    stats.verify_ms / stats.verify_rounds.max(1) as f64,
                );
            }
        }
    }
}
