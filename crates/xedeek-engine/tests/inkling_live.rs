//! Live Arc A770 parity & throughput gate for `InklingRunner` + 3L `DSparkMtpDrafter`.

mod common;

use std::time::Instant;

use common::{assert_zero_gtt_spill, require_hf_model, run_generate_greedy, tok_s};
use xedeek_engine::inkling::{InklingLoadOptions, InklingRunner};
use xedeek_engine::ManagedCausalEngine;

const GEN_STEPS: usize = 64;
const PROMPT_IDS: [i32; 45] = [
    200_002, 200_004, 1735, 149_914, 149_878, 149_911, 4123, 151_009, 156_464, 171_159, 13,
    154_710, 169_411, 149_881, 150_103, 150_921, 167_608, 13, 200_010, 200_000, 200_004, 100_887,
    151_661, 163_925, 180_594, 149_881, 150_729, 151_170, 151_208, 149_884, 157_529, 152_106, 12,
    103_823, 156_627, 150_419, 150_019, 2479, 149_884, 155_262, 156_627, 13, 200_010, 200_001,
    200_004,
];

#[test]
fn inkling_2_mini_m1_vs_dspark_mtp_parity_and_throughput_live() {
    let Some(model_path) = require_hf_model("inkling-2-mini") else {
        return;
    };
    let draft_path = model_path.join("mtp.safetensors");
    if !draft_path.is_file() {
        eprintln!("[SKIP] missing {}", draft_path.display());
        return;
    }

    let opts = InklingLoadOptions {
        max_ctx: 2048,
        moe_top_p: 1.0,
        moe_min_k: 8,
        dspark_mtp_path: Some(draft_path),
        ..InklingLoadOptions::default()
    };
    let t_load = Instant::now();
    let runner = InklingRunner::load(&model_path, &opts).expect("InklingRunner::load");
    let info = runner.config();
    eprintln!(
        "[Inkling load] {:.1} ms | layers={} hidden={} visits=48 active_vocab={}",
        t_load.elapsed().as_secs_f64() * 1000.0,
        info.num_hidden_layers,
        info.hidden_size,
        info.active_lm_head_vocab
    );
    assert_zero_gtt_spill("Inkling-2-Mini loaded");
    let engine = ManagedCausalEngine::new(runner);

    // 1. M=1 greedy baseline (64 tokens).
    let m1 = engine
        .forward_greedy_parity(&PROMPT_IDS, GEN_STEPS)
        .expect("M=1 forward_greedy_parity");
    assert_eq!(m1.generated_ids.len(), GEN_STEPS);
    let m1_tok_s = tok_s(GEN_STEPS - 1, m1.decode_ms);
    eprintln!(
        "[Inkling M=1] prefill={:.1} ms ({:.1} tok/s) | decode={:.1} ms ({m1_tok_s:.2} tok/s) | first16={:?}",
        m1.prefill_ms, tok_s(PROMPT_IDS.len(), m1.prefill_ms), m1.decode_ms, &m1.generated_ids[..16]
    );
    assert_ne!(
        &m1.generated_ids[..8],
        &PROMPT_IDS[21..29],
        "Inkling-2-Mini verbatim-echoed prompt"
    );

    // 2. Direct verify_batch (M=4, M=8) + restore_swa_kv 0-ULP check against M=1.
    let expected_ids = m1.generated_ids.clone();
    engine
        .with_target_mut(move |r| {
            for (n, mut out) in [(4usize, vec![0i32; 4]), (8, vec![0i32; 8])] {
                r.reset_state()?;
                let (first, _) = r.prefill_tokens(&PROMPT_IDS, 0, true, false)?;
                assert_eq!(first, expected_ids[0]);
                r.verify_batch(&expected_ids[..n], PROMPT_IDS.len(), &mut out)?;
                assert_eq!(
                    out,
                    expected_ids[1..=n],
                    "M={n} verify_batch 0-ULP mismatch"
                );
            }
            r.reset_state()?;
            let _ = r.prefill_tokens(&PROMPT_IDS, 0, true, false)?;
            let mixed = [
                expected_ids[0],
                expected_ids[1],
                expected_ids[2],
                expected_ids[3],
                expected_ids[4],
                12345,
                12346,
                12347,
            ];
            let mut out_mixed = [0i32; 8];
            r.verify_batch(&mixed, PROMPT_IDS.len(), &mut out_mixed)?;
            assert_eq!(&out_mixed[..5], &expected_ids[1..6]);
            r.restore_swa_kv(PROMPT_IDS.len() + 6, 2)?;
            let (resumed, _) = r.decode_one_token(expected_ids[5], PROMPT_IDS.len() + 5, false)?;
            assert_eq!(resumed, expected_ids[6], "restore_swa_kv resume mismatch");
            Ok(())
        })
        .expect("M=8 verify_batch + restore_swa_kv check");

    // 3. DSpark MTP speculative decode (64 tokens) parity against M=1.
    let spec = run_generate_greedy(&engine, &PROMPT_IDS, GEN_STEPS, -1);
    assert_eq!(
        spec.generated, m1.generated_ids,
        "DSpark MTP diverged from M=1"
    );
    let dspark_tok_s = tok_s(spec.generated.len().saturating_sub(1), spec.decode_ms);
    eprintln!(
        "[Inkling DSpark MTP] PARITY OK ({} tok) | prefill={:.1} ms | decode={:.1} ms ({dspark_tok_s:.2} tok/s, {:.2}x) | accept={:.3} ({}/{}) rounds={} draft={:.1}ms",
        spec.generated.len(), spec.prefill_ms, spec.decode_ms, dspark_tok_s / m1_tok_s,
        spec.accept_rate, spec.spec_accepted_tokens, spec.spec_proposed_tokens, spec.verify_rounds, spec.draft_ms,
    );

    // 4. Dynamic MoE top-p (`moe_top_p=0.85, min_k=4`) parity + mean k_eff.
    engine
        .with_target_mut(|r| {
            r.set_moe_top_p(0.85, 4);
            r.reset_moe_k_eff_stats()?;
            Ok(())
        })
        .expect("enable moe_top_p");
    let m1_dyn = engine
        .forward_greedy_parity(&PROMPT_IDS, GEN_STEPS)
        .expect("M=1 top_p=0.85");
    let mean_k_eff = engine
        .with_target_mut(InklingRunner::read_mean_moe_k_eff)
        .expect("read_mean_moe_k_eff");
    let spec_dyn = run_generate_greedy(&engine, &PROMPT_IDS, GEN_STEPS, -1);
    assert_eq!(
        spec_dyn.generated, m1_dyn.generated_ids,
        "DSpark MTP diverged under moe_top_p=0.85"
    );
    eprintln!(
        "[Inkling top_p=0.85/min_k=4] PARITY OK | mean_k_eff={mean_k_eff:.2} | DSpark={:.2} tok/s | accept={:.3} ({}/{})",
        tok_s(spec_dyn.generated.len().saturating_sub(1), spec_dyn.decode_ms),
        spec_dyn.accept_rate, spec_dyn.spec_accepted_tokens, spec_dyn.spec_proposed_tokens
    );
    assert!(
        (4.0..=8.0).contains(&mean_k_eff),
        "unexpected mean_k_eff={mean_k_eff}"
    );
    engine.enter_idle().expect("enter_idle");
    assert_zero_gtt_spill("Inkling-2-Mini post-test");
}
