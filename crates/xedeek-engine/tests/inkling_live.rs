//! Live Arc A770 parity & throughput gate for Inkling-2-Mini on `CompiledRunner`.

mod common;

use std::time::Instant;

use common::{assert_zero_gtt_spill, require_hf_model, tok_s};
use xedeek_engine::compiled::{CompiledEngine, CompiledLoadOptions};
use xedeek_engine::CompiledRunner;

const GEN_STEPS: usize = 64;
const PROMPT_IDS: [i32; 45] = [
    200_002, 200_004, 1735, 149_914, 149_878, 149_911, 4123, 151_009, 156_464, 171_159, 13,
    154_710, 169_411, 149_881, 150_103, 150_921, 167_608, 13, 200_010, 200_000, 200_004, 100_887,
    151_661, 163_925, 180_594, 149_881, 150_729, 151_170, 151_208, 149_884, 157_529, 152_106, 12,
    103_823, 156_627, 150_419, 150_019, 2479, 149_884, 155_262, 156_627, 13, 200_010, 200_001,
    200_004,
];

#[test]
#[ignore = "requires live Intel Arc A770 GPU / local model weights"]
fn inkling_2_mini_m1_parity_and_throughput_live() {
    let Some(model_path) = require_hf_model("inkling-2-mini") else {
        return;
    };

    let opts = CompiledLoadOptions {
        max_ctx: 2048,
        moe_top_p: 1.0,
        moe_min_k: 8,
        ..CompiledLoadOptions::default()
    };
    let t_load = Instant::now();
    let engine = CompiledRunner::load(&model_path, &opts).expect("CompiledRunner::load");
    let (nl, h, av) = engine
        .with_target_mut(|t| {
            let c = t.config();
            Ok((c.num_hidden_layers, c.hidden_size, c.active_lm_head_vocab))
        })
        .expect("read config");
    eprintln!(
        "[Inkling CompiledEngine load] {:.1} ms | layers={nl} hidden={h} visits=48 active_vocab={av}",
        t_load.elapsed().as_secs_f64() * 1000.0
    );
    assert_zero_gtt_spill("Inkling-2-Mini loaded");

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

    // 2. Dynamic MoE top-p (`moe_top_p=0.85, min_k=4`) telemetry + mean k_eff.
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
    assert_eq!(m1_dyn.generated_ids.len(), GEN_STEPS);
    let mean_k_eff = engine
        .with_target_mut(CompiledEngine::read_mean_moe_k_eff)
        .expect("read_mean_moe_k_eff");
    eprintln!("[Inkling top_p=0.85/min_k=4] mean_k_eff={mean_k_eff:.2}");
    assert!(
        (4.0..=8.0).contains(&mean_k_eff),
        "unexpected mean_k_eff={mean_k_eff}"
    );
    engine.enter_idle().expect("enter_idle");
    assert_zero_gtt_spill("Inkling-2-Mini post-test");
}
