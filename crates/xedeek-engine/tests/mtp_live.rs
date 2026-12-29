//! Live Arc A770 greedy parity and throughput checks for Qwen4 MTP (`NEXTN`).

mod common;

use std::path::Path;
use std::time::Instant;

use common::{
    kernels_dir, test_model_path, tok_s, QWEN38_REASONING_PROMPT as REASONING_MATH_PROMPT,
};
use xedeek_engine::spec_decode::{AdaptiveKMode, SpecDecodeConfig, SpeculativeDecoder};
use xedeek_engine::{
    CausalTarget, CompiledEngine, CompiledLoadOptions, CompiledRunner, PrefillParityMode,
    SingleTokenDecodeOpts,
};
use xedeek_frontend::tokenizer::ModelTokenizer;
use xedeek_model_io::resolve_tokenizer_path;
use xedeek_runtime::sampler::SamplingParams;

// The former prose_en and code_rs inputs decode to garbled text. Keep their exact IDs for regression.
const LEGACY_IDS_A: [i32; 34] = [
    248045, 846, 198, 840, 20772, 279, 15517, 315, 6469, 14635, 4944, 59607, 11, 2670, 472, 5402,
    11, 444, 17, 6508, 11, 323, 4735, 3550, 304, 2797, 10913, 35664, 13, 248046, 198, 248045,
    74455, 198,
];
const LEGACY_IDS_B: [i32; 34] = [
    248045, 846, 198, 7985, 264, 5624, 11, 86814, 21783, 8130, 315, 458, 444, 10862, 6508, 448,
    507, 7, 16, 8, 633, 323, 2182, 7528, 1667, 902, 20031, 2038, 510, 248046, 198, 248045, 74455,
    198,
];
const ZH_PROSE_PROMPT: [i32; 39] = [
    248045, 846, 198, 96220, 98153, 98682, 97712, 95779, 98277, 103725, 111892, 96875, 118267,
    121966, 9616, 8068, 21473, 3588, 3574, 7313, 100043, 3709, 98249, 141614, 103725, 5205, 97622,
    103725, 103838, 95793, 121932, 103902, 111396, 1710, 248046, 198, 248045, 74455, 198,
];
const ZH_DIRECT_PROMPT: [i32; 43] = [
    248045, 846, 198, 96220, 98153, 98682, 97712, 95779, 98277, 103725, 111892, 96875, 118267,
    121966, 9616, 8068, 21473, 3588, 3574, 7313, 100043, 3709, 98249, 141614, 103725, 5205, 97622,
    103725, 103838, 95793, 121932, 103902, 111396, 1710, 248046, 198, 248045, 74455, 198, 248068,
    198, 248069, 198,
];
const ZH_CODE_PROMPT: [i32; 42] = [
    248045, 846, 198, 139054, 32671, 220, 96674, 96125, 113711, 104596, 96520, 436, 34810, 220,
    111734, 97318, 3709, 97273, 496, 7, 16, 8, 220, 95726, 615, 220, 95793, 2113, 220, 97324, 3709,
    116812, 99986, 112853, 97707, 96620, 1710, 248046, 198, 248045, 74455, 198,
];

fn english_prompts(model_path: &Path) -> [Vec<i32>; 2] {
    let path = resolve_tokenizer_path(model_path, None).expect("locate Qwen4 tokenizer");
    let tokenizer =
        ModelTokenizer::from_checkpoint(&path, model_path, None).expect("load Qwen4 tokenizer");
    [
        "Explain how speculative decoding uses a draft model and a target model in one paragraph.",
        "Write a Rust function that finds the first repeated integer in a slice. Include a test.",
    ]
    .map(|text| {
        let mut body = serde_json::json!({"messages":[{"role":"user","content":text}]});
        let messages = tokenizer
            .prepare_chat(&mut body, &mut Vec::new(), false)
            .unwrap();
        tokenizer
            .encode_chat(&messages, false, None)
            .expect("encode Qwen4 chat prompt")
            .token_ids
    })
}

fn parity_cases([prose, code]: &[Vec<i32>; 2]) -> [(&'static str, &[i32], usize); 6] {
    [
        ("golden_syn8", &[100, 101, 102, 103, 104, 105, 106, 107], 16),
        ("reasoning_math", &REASONING_MATH_PROMPT, 128),
        ("legacy_ids_a", &LEGACY_IDS_A, 128),
        ("legacy_ids_b", &LEGACY_IDS_B, 128),
        ("prose_en", prose, 128),
        ("code_rs", code, 128),
    ]
}

fn parity_options() -> CompiledLoadOptions {
    CompiledLoadOptions {
        weight_precision: xedeek_core::model_registry::WeightPrecision::W4,
        kernels_dir: kernels_dir(),
        max_ctx: 16384,
        prefill_chunk_m: xedeek_engine::PREFILL_CHUNK_M,
        vram_extra_reserve_bytes: 460 * 1024 * 1024,
        max_batch_size: 1,
        ..CompiledLoadOptions::default()
    }
}

fn first_difference(a: &[i32], b: &[i32]) -> Option<usize> {
    (0..a.len().max(b.len())).find(|&i| a.get(i) != b.get(i))
}

macro_rules! run_m1_greedy {
    ($model:expr, $prompt:expr, $max_new:expr) => {{
        $model.reset_state().expect("reset base");
        let (mut cur, _) = $model
            .prefill($prompt, 0, true, false)
            .expect("prefill base");
        let mut out = vec![cur];
        let tb0 = Instant::now();
        out.extend((1..$max_new).map(|i| {
            let (nxt, _) = $model
                .forward_dhc_single_token_slot(
                    0,
                    cur,
                    $prompt.len() + i - 1,
                    SingleTokenDecodeOpts::decode_greedy(),
                )
                .expect("decode base");
            cur = nxt;
            nxt
        }));
        let ms = tb0.elapsed().as_secs_f64() * 1000.0;
        (out, ms, tok_s($max_new - 1, ms))
    }};
}

macro_rules! log_mtp_row {
    ($tag:expr, $name:expr, $base_out:expr, $base_tps:expr, $mtp_out:expr, $stats:expr) => {{
        let first_diff = first_difference($base_out, $mtp_out);
        let alpha = $stats.total_draft_accepted as f64 / $stats.total_draft_proposed.max(1) as f64;
        let emit = $stats.total_emitted as f64 / $stats.verify_rounds.max(1) as f64;
        let mtp_tps = tok_s($mtp_out.len().saturating_sub(1).max(1), $stats.decode_ms);
        eprintln!(
            "[{}] [{:14}] {mtp_tps:6.2} tok/s ({:.2}x) | alpha={alpha:.3} ({:3}/{:3}) emit={emit:.3} | T_draft={:.2}ms T_verify={:.2}ms | k={:?} | parity={} diff={first_diff:?}",
            $tag, $name, mtp_tps / $base_tps, $stats.total_draft_accepted, $stats.total_draft_proposed,
            $stats.draft_ms / $stats.verify_rounds.max(1) as f64,
            $stats.verify_ms / $stats.verify_rounds.max(1) as f64,
            &$stats.k_choice_counts[..4],
            first_diff.is_none(),
        );
    }};
}

#[test]
#[ignore = "requires Arc A770 and Qwen4 with embedded MTP"]
fn qwen4_cached_greedy_matches_cold_prefill_and_resumes_drafting() {
    use common::{assert_logits_bit_exact, run_generate_greedy};
    use xedeek_runtime::api::PromptCachePlan;

    let dir = test_model_path("qwen4-35b-a3b");
    let [prompt, _] = english_prompts(&dir);
    let cache = tempfile::tempdir().unwrap();
    let opts = CompiledLoadOptions {
        kv_cache_dir: Some(cache.path().to_owned()),
        kv_cache_disk_gb: 1.0,
        prefill_parity: PrefillParityMode::StrictBitwise,
        ..parity_options()
    };
    let load = || {
        CompiledRunner::load_with_spec(&dir, &opts, Some(&dir), SpecDecodeConfig::default())
            .unwrap()
    };
    let runner = load();
    let cold = runner.forward_greedy_parity(&prompt, 128).unwrap();
    assert_eq!(cold.generated_ids.len(), 128);
    assert_eq!(cold.prefill_last_logits.len(), 248_320);
    let len = prompt.len();
    let plan = PromptCachePlan::default();
    let _ = run_generate_greedy(&runner, &prompt[..len - 1], 1, -1);
    let partial = runner
        .forward_greedy_parity_cached(&prompt, &plan, 128)
        .unwrap();
    assert_eq!((partial.cache_tier, partial.cached_tokens), (1, len - 1));
    assert_logits_bit_exact(
        &cold.prefill_last_logits,
        &partial.parity.prefill_last_logits,
        "partial L1",
    );
    assert_eq!(partial.parity.generated_ids, cold.generated_ids);

    let disk = run_generate_greedy(&runner, &prompt, 1, -1);
    assert_eq!((disk.cache_tier, disk.cached_tokens), (2, len as i32));
    assert_eq!(disk.generated, cold.generated_ids[..1]);
    let exact = run_generate_greedy(&runner, &prompt, 128, -1);
    assert_eq!((exact.cache_tier, exact.cached_tokens), (1, len as i32));
    assert!(exact.spec_proposed_tokens > 0);
    assert_eq!(exact.generated, cold.generated_ids);

    // Include three already decoded rows in an otherwise fresh prompt.
    let seed = run_generate_greedy(&runner, &prompt[..20], 4, -1);
    let followup = [&prompt[..20], &seed.generated[..3], &prompt[20..]].concat();
    let reused = runner
        .forward_greedy_parity_cached(&followup, &plan, 8)
        .unwrap();
    assert_eq!((reused.cache_tier, reused.cached_tokens), (1, 23));
    let replay = runner.forward_greedy_parity(&followup, 8).unwrap();
    assert_logits_bit_exact(
        &replay.prefill_last_logits,
        &reused.parity.prefill_last_logits,
        "generated prefix",
    );
    assert_eq!(reused.parity.generated_ids, replay.generated_ids);

    let long: [i32; 674] = std::array::from_fn(|i| 100 + i as i32);
    let full = runner.forward_greedy_parity(&long, 8).unwrap();
    assert_eq!(
        full.prefill_last_logits.len(),
        cold.prefill_last_logits.len()
    );
    let _ = runner
        .forward_greedy_parity_cached(&long[..600], &plan, 1)
        .unwrap();
    runner.flush_nvme_cache().unwrap();
    drop(runner);

    // The 600-token snapshot split the second chunk in a different place.
    let restarted = load();
    let saved = run_generate_greedy(&restarted, &long[..600], 1, -1);
    assert_eq!((saved.cache_tier, saved.cached_tokens), (2, 600));
    let aligned = restarted
        .forward_greedy_parity_cached(&long, &PromptCachePlan::default(), 8)
        .unwrap();
    assert_eq!((aligned.cache_tier, aligned.cached_tokens), (2, 512));
    assert_logits_bit_exact(
        &full.prefill_last_logits,
        &aligned.parity.prefill_last_logits,
        "aligned L2",
    );
    assert_eq!(aligned.parity.generated_ids, full.generated_ids);
}

#[test]
#[ignore = "requires live Arc A770 GPU and Qwen4-35B-A3B model + MTP draft"]
fn qwen4_mtp_live_parity_and_acceptance() {
    let model_path = test_model_path("qwen4-35b-a3b");
    let english = english_prompts(&model_path);
    let mut model = CompiledEngine::load(&model_path, &parity_options()).expect("load target");
    let mut dec = SpeculativeDecoder::new(&mut model, &model_path, SpecDecodeConfig::default())
        .expect("load MTP");
    let _ = dec
        .generate(
            &mut model,
            &REASONING_MATH_PROMPT,
            16,
            -1,
            &SamplingParams::greedy(),
        )
        .expect("warmup");

    let cases = parity_cases(&english);
    let comparisons = cases.map(|(name, prompt_ids, max_new)| {
        let (base_out, _ms, base_tps) = run_m1_greedy!(model, prompt_ids, max_new);
        let (mtp_out, stats) = dec
            .generate(
                &mut model,
                prompt_ids,
                max_new,
                -1,
                &SamplingParams::greedy(),
            )
            .expect("mtp generate");
        log_mtp_row!("MTP dynamic", name, &base_out, base_tps, &mtp_out, &stats);
        assert_eq!(mtp_out.len(), max_new, "{name}");
        (base_out, mtp_out)
    });
    let differences = comparisons
        .each_ref()
        .map(|(base, mtp)| first_difference(base, mtp));
    assert_eq!(differences, [None; 6]);

    let mut reversed = cases;
    reversed.reverse();
    let mut replay = reversed.map(|(_, prompt, n)| run_m1_greedy!(model, prompt, n).0);
    replay.reverse();
    assert_eq!(
        replay.each_ref(),
        comparisons.each_ref().map(|(base, _)| base),
        "greedy replay"
    );
}

#[test]
#[ignore = "requires live Arc A770 GPU and Qwen4-35B-A3B model + MTP draft"]
fn qwen4_mtp_fixed_layout_parity() {
    let model_path = test_model_path("qwen4-35b-a3b");
    let english = english_prompts(&model_path);
    let opts = CompiledLoadOptions {
        weight_precision: xedeek_core::model_registry::WeightPrecision::W4,
        enable_eplb: false,
        hot_experts_per_layer: Some(237),
        cpu_threads: 6,
        moe_top_p: 1.0,
        ..parity_options()
    };
    check_draft_widths(&model_path, &opts, parity_cases(&english));
}

fn check_draft_widths<const N: usize>(
    model_path: &Path,
    opts: &CompiledLoadOptions,
    cases: [(&str, &[i32], usize); N],
) {
    let mut model = CompiledEngine::load(model_path, opts).expect("load target");
    let warmup = cases[0].1;
    let _ = run_m1_greedy!(model, warmup, 16);
    let baselines = cases.map(|(name, prompt, max_new)| {
        let (ids, ms, tps) = run_m1_greedy!(model, prompt, max_new);
        eprintln!(
            "[BASE M=1   ] [{name:8}] {tps:6.2} tok/s | tpot={:5.2}ms",
            ms / (max_new - 1) as f64
        );
        (name, prompt, ids, tps)
    });
    let expected = baselines.each_ref().map(|(_, _, ids, _)| ids);
    let greedy = SamplingParams::greedy();
    let mut check = |tag: &str, cfg, widths: std::ops::RangeInclusive<usize>| {
        let mut dec = SpeculativeDecoder::new(&mut model, model_path, cfg).expect("load MTP");
        let _ = dec
            .generate(&mut model, warmup, 16, -1, &greedy)
            .expect("warmup MTP");
        let actual = baselines.each_ref().map(|&(name, prompt, ref base, tps)| {
            let (out, stats) = dec
                .generate(&mut model, prompt, base.len(), -1, &greedy)
                .expect("MTP generate");
            log_mtp_row!(tag, name, base, tps, &out, &stats);
            // The last rounds can shrink to fit the remaining token budget.
            let counts = &stats.k_choice_counts;
            let max_k = counts
                .iter()
                .rposition(|&n| n > 0)
                .expect("no decode rounds");
            assert!(
                widths.contains(&max_k),
                "{tag} {name} expected peak K in {widths:?}, got {counts:?}"
            );
            out
        });
        assert_eq!(actual.each_ref(), expected, "{tag}");
    };
    let fixed = |draft_k| SpecDecodeConfig {
        draft_k,
        adaptive_k: AdaptiveKMode::Off,
        ..SpecDecodeConfig::default()
    };
    check("MTP K=1", fixed(1), 1..=1);
    check("MTP K=2", fixed(2), 2..=2);
    check("MTP K=3", fixed(3), 3..=3);
    check("MTP dynamic", SpecDecodeConfig::default(), 1..=3);

    // Replay in reverse order to catch state left behind by speculative requests.
    let mut cases = cases;
    cases.reverse();
    let mut replay = cases.map(|(_, prompt, n)| run_m1_greedy!(model, prompt, n).0);
    replay.reverse();
    assert_eq!(replay.each_ref(), expected, "greedy replay");
}

#[test]
#[ignore = "requires live Arc A770 GPU and Qwen4-35B-A3B model + MTP drafts"]
fn qwen4_mtp_ab_k1_k2_k3_bilingual() {
    let model_path = std::env::var_os("XEDEEK_QWEN4_MODEL_PATH").map_or_else(
        || test_model_path("qwen4-35b-a3b"),
        std::path::PathBuf::from,
    );
    let [prose, code] = english_prompts(&model_path);
    let opts = CompiledLoadOptions {
        vram_extra_reserve_bytes: 520 * 1024 * 1024,
        ..parity_options()
    };
    let cases: [(&str, &[i32], usize); 5] = [
        ("code_rs", &code, 128),
        ("prose_en", &prose, 128),
        ("zh_code", &ZH_CODE_PROMPT, 128),
        ("zh_prose", &ZH_PROSE_PROMPT, 128),
        ("zh_direct", &ZH_DIRECT_PROMPT, 128),
    ];
    check_draft_widths(&model_path, &opts, cases);
}

#[test]
#[ignore = "requires live Arc A770 GPU and Qwen4-35B-A3B model + MTP draft"]
fn qwen4_moe_top_p_ab() {
    let model_path = std::env::var_os("XEDEEK_QWEN4_MODEL_PATH").map_or_else(
        || test_model_path("qwen4-35b-a3b"),
        std::path::PathBuf::from,
    );
    let [prose, code] = english_prompts(&model_path);
    let opts = CompiledLoadOptions {
        weight_precision: xedeek_core::model_registry::WeightPrecision::W4,
        kernels_dir: kernels_dir(),
        max_ctx: 16384,
        prefill_chunk_m: xedeek_engine::PREFILL_CHUNK_M,
        vram_extra_reserve_bytes: 520 * 1024 * 1024,
        max_batch_size: 1,
        ..CompiledLoadOptions::default()
    };
    let mut model = CompiledEngine::load(&model_path, &opts).expect("load target");
    let mut dec = SpeculativeDecoder::new(
        &mut model,
        &model_path,
        SpecDecodeConfig {
            draft_k: 3,
            adaptive_k: AdaptiveKMode::Calibrated,
            ..Default::default()
        },
    )
    .expect("load MTP");
    let _ = dec
        .generate(&mut model, &code, 16, -1, &SamplingParams::greedy())
        .expect("warmup");

    let cases: [(&str, &[i32], usize); 4] = [
        ("code_rs", &code, 192),
        ("prose_en", &prose, 192),
        ("zh_code", &ZH_CODE_PROMPT, 192),
        ("reasoning_math", &REASONING_MATH_PROMPT, 192),
    ];

    let mut stock_m1 = Vec::new();
    for (top_p, min_k) in [(1.00f32, 8usize), (0.95, 6), (0.90, 5), (0.85, 4)] {
        model.set_moe_top_p(top_p, min_k);
        let tag = format!("p={top_p:.2} mk={min_k}");
        for (ci, &(name, prompt_ids, max_new)) in cases.iter().enumerate() {
            let (m1_out, m1_ms, m1_tps) = run_m1_greedy!(model, prompt_ids, max_new);
            if top_p >= 1.0 {
                stock_m1.push((m1_out.clone(), m1_tps));
            }
            let (ref ref_out, ref_tps) = stock_m1[ci];
            let m1_diff = first_difference(ref_out, &m1_out);
            eprintln!(
                "[M1  {tag}] [{name:14}] {m1_tps:6.2} tok/s ({:.2}x) | ms/stp={:5.2} | match_prefix={:?}",
                m1_tps / ref_tps,
                m1_ms / (max_new - 1) as f64,
                m1_diff,
            );
            let (mtp_out, stats) = dec
                .generate(
                    &mut model,
                    prompt_ids,
                    max_new,
                    -1,
                    &SamplingParams::greedy(),
                )
                .expect("mtp generate");
            log_mtp_row!(
                &format!("DYN {tag}"),
                name,
                ref_out,
                ref_tps,
                &mtp_out,
                &stats
            );
        }
    }
}
