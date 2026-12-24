//! Live A770 DFlash2 speculative decoding parity and throughput benchmark (`k=5, lookup_chain=3`).

mod common;

use std::time::Instant;

use common::{require_hf_pair, tok_s, QWEN38_REASONING_PROMPT};
use xedeek_engine::policy::AdaptiveKMode;
use xedeek_engine::spec_decode::{SpecDecodeConfig, SpeculativeDecoder};
use xedeek_engine::{
    forward_single_token, load_flash_next_model, prefill_tokens, reset_states,
    FlashNextLoadOptions, SingleTokenDecodeOpts,
};
use xedeek_runtime::sampler::SamplingParams;

#[test]
#[ignore = "requires Arc A770, Qwen4 and its external DFlash2 weights"]
fn qwen4_dflash2_keeps_the_auxiliary_tail_with_disk_caching() {
    use common::{run_generate_greedy, test_model_path};
    use xedeek_engine::FlashNextRunner;

    let target = test_model_path("qwen4-35b-a3b");
    let draft = test_model_path("qwen4-35b-a3b-dflash2");
    let dir = tempfile::tempdir().unwrap();
    let prompt: [i32; 520] = std::array::from_fn(|i| 100 + i as i32);
    let run = |kv_cache_dir| {
        let opts = FlashNextLoadOptions {
            weight_precision: xedeek_core::model_registry::WeightPrecision::W4,
            max_ctx: 4096,
            hot_experts_per_layer: Some(128),
            enable_eplb: false,
            kv_cache_dir,
            kv_cache_disk_gb: 1.0,
            ..FlashNextLoadOptions::default()
        };
        let runner = FlashNextRunner::load_with_spec(
            &target,
            &opts,
            Some(&draft),
            SpecDecodeConfig::default(),
        )
        .unwrap();
        let out = run_generate_greedy(&runner, &prompt, 64, -1);
        assert!(out.spec_proposed_tokens > 0);
        runner.flush_nvme_cache().unwrap();
        (
            out.generated,
            runner.prefix_cache_stats().unwrap().l2_entries,
        )
    };
    let (cold, disabled) = run(None);
    let (stored, enabled) = run(Some(dir.path().to_owned()));
    // A cut at 512 would leave DFlash2 just eight rows to build its 64-row context.
    assert_eq!((disabled, enabled), (0, 1));
    assert_eq!(stored, cold);
}

#[test]
fn dflash2_r60_180b_greedy_parity_and_throughput_live() {
    let Some((model_path, draft_path)) =
        require_hf_pair("qwen3.8-flash-next", "qwen3.8-flash-next-dflash2")
    else {
        return;
    };

    let spec_cfg = SpecDecodeConfig {
        draft_k: 5,
        adaptive_k: AdaptiveKMode::Off,
        draft_conf: 0.05,
        lookup_chain: 3,
        use_prompt_lookup: true,
    };
    let (eos_id, gen_steps, prompt_ids) = (248046, 256usize, &QWEN38_REASONING_PROMPT);

    // 1. Lossless greedy parity gate (`enable_eplb: false`).
    let mut parity_opts = FlashNextLoadOptions {
        weight_precision: xedeek_core::model_registry::WeightPrecision::W4,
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
    let (mut cur, _) =
        prefill_tokens(&mut model, prompt_ids, 0, true, false).expect("prefill baseline");
    let mut baseline = Vec::with_capacity(gen_steps);
    baseline.push(cur);
    let mut pos = prompt_ids.len();
    while baseline.len() < gen_steps && cur != eos_id {
        let (next, _) =
            forward_single_token(&mut model, cur, pos, SingleTokenDecodeOpts::decode_greedy())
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
        "DFlash2 speculative greedy output must be 100% bit-exact with M=1"
    );
    drop((decoder, model));

    // 2. Steady-state EPLB throughput gate.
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

    let spec_tok_s = tok_s(spec_tokens.len().saturating_sub(1), stats.decode_ms);
    let mean_emit = (stats.total_emitted as f64) / (stats.verify_rounds.max(1) as f64);
    let accept_rate = if stats.total_draft_proposed > 0 {
        (stats.total_draft_accepted as f64) / (stats.total_draft_proposed as f64)
    } else {
        0.0
    };
    eprintln!(
        "[DFLASH2 R60] parity={}/{} hot_cap={} dflash2_vram={:.1}MiB baseline_ms={:.1} prefill_ms={:.1} decode_ms={:.1} spec_tok_s={:.2} tok/s rounds={} emitted={} mean_emit={:.2} accept_rate={:.1}% draft_ms={:.1} verify_ms={:.1} k_hist={:?}",
        spec_parity.len(), baseline.len(), model.hot_cap,
        decoder.vram_bytes() as f64 / (1024.0 * 1024.0), baseline_ms,
        stats.prefill_ms, stats.decode_ms, spec_tok_s, stats.verify_rounds,
        stats.total_emitted, mean_emit, accept_rate * 100.0, stats.draft_ms, stats.verify_ms,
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
