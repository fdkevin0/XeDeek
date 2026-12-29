//! Live Arc A770 parity & throughput gate for `CompiledRunner` on `Qwen3-30B-A3B` + `DFlash2`.

mod common;

use std::time::Instant;

use common::{assert_zero_gtt_spill, require_hf_pair, run_generate_greedy, tok_s};
use xedeek_core::model_registry::WeightPrecision;
use xedeek_engine::compiled::CompiledLoadOptions;
use xedeek_engine::policy::AdaptiveKMode;
use xedeek_engine::spec_decode::SpecDecodeConfig;
use xedeek_engine::CompiledRunner;
use xedeek_runtime::api::InferenceEngine;

const EOS_ID: i32 = 151_645;
const GEN_STEPS: usize = 64;
const PROMPT_IDS: [i32; 42] = [
    151644, 8948, 198, 2610, 525, 264, 63594, 5942, 14667, 17847, 13, 151645, 198, 151644, 872,
    198, 5501, 10339, 3170, 16895, 63762, 304, 3460, 4128, 4119, 374, 11136, 4938, 33394, 6822,
    1393, 18735, 483, 374, 12564, 6822, 13, 151645, 198, 151644, 77091, 198,
];

#[test]
#[ignore = "requires live Intel Arc A770 GPU / local model weights"]
#[expect(
    clippy::too_many_lines,
    reason = "existing long integration test function"
)]
fn hybrid_moe_qwen3_30b_a3b_hot128_and_hot96_dflash2_parity_live() {
    let Some((model_path, draft_path)) = require_hf_pair("qwen3-30b-a3b", "qwen3-30b-a3b-dflash2")
    else {
        return;
    };
    let spec_cfg = SpecDecodeConfig {
        draft_k: 4,
        adaptive_k: AdaptiveKMode::Off,
        draft_conf: 0.0,
        lookup_chain: 3,
        use_prompt_lookup: true,
    };

    // 1. Pure 100% GPU-hot (`hot_cap = 128`) + DFlash2.
    let opts_128 = CompiledLoadOptions {
        weight_precision: WeightPrecision::W4,
        max_ctx: 1024,
        prefill_chunk_m: 128,
        hot_experts_per_layer: Some(128),
        enable_eplb: false,
        cpu_threads: 6,
        kv_cache_dir: None,
        ..Default::default()
    };
    let runner_128 =
        CompiledRunner::load_with_dflash2(&model_path, &draft_path, &opts_128, spec_cfg)
            .expect("load hot128 + dflash2");
    assert_eq!(runner_128.runtime_info().hot_cap, 128);
    let base_128 = runner_128
        .forward_greedy_parity(&PROMPT_IDS, GEN_STEPS)
        .expect("hot128 M=1");
    assert!(base_128.prefill_last_logits.iter().all(|v| v.is_finite()));
    assert!(
        base_128
            .prefill_last_logits
            .iter()
            .filter(|&&v| v != 0.0)
            .count()
            > 100_000
    );
    assert!(base_128.generated_ids.iter().any(|&t| t >= 128));
    let spec_128 = run_generate_greedy(&runner_128, &PROMPT_IDS, GEN_STEPS, EOS_ID);
    assert_eq!(spec_128.generated, base_128.generated_ids);
    assert_zero_gtt_spill("HOT128+DFLASH2");
    eprintln!(
        "[HOT128] load_ms={:.1} M=1_decode={:.2} tok/s DFlash2={:.2} tok/s accept={:.1}% mean_emit={:.2} k_hist={:?}",
        runner_128.load_ms(), tok_s(base_128.generated_ids.len().saturating_sub(1), base_128.decode_ms),
        spec_128.tok_s, spec_128.accept_rate * 100.0, spec_128.tokens_per_step, spec_128.k_hist,
    );
    runner_128.enter_idle().expect("hot128 enter_idle");
    drop(runner_128);

    // 2. Heterogeneous GPU-hot (`hot_cap = 96`) || Zen 4 CPU `SpinPool` + DFlash2.
    let cache_dir =
        std::env::temp_dir().join(format!("xedeek_hybrid_moe_live_{}", std::process::id()));
    let opts_96 = CompiledLoadOptions {
        weight_precision: WeightPrecision::W4,
        max_ctx: 2048,
        prefill_chunk_m: 128,
        hot_experts_per_layer: Some(96),
        vram_extra_reserve_bytes: 350 * 1024 * 1024,
        enable_eplb: false,
        cpu_threads: 6,
        kv_cache_dir: Some(cache_dir.clone()),
        ..Default::default()
    };
    let runner_96 = CompiledRunner::load_with_dflash2(&model_path, &draft_path, &opts_96, spec_cfg)
        .expect("load hot96 + dflash2");
    assert_eq!(runner_96.runtime_info().hot_cap, 96);
    let base_96 = runner_96
        .forward_greedy_parity(&PROMPT_IDS, GEN_STEPS)
        .expect("hot96 M=1");
    let spec_96 = run_generate_greedy(&runner_96, &PROMPT_IDS, GEN_STEPS, EOS_ID);
    assert_eq!(spec_96.generated, base_96.generated_ids);
    assert_eq!(base_96.generated_ids, base_128.generated_ids);
    assert_zero_gtt_spill("HOT96+DFLASH2");
    let stats_96 = runner_96
        .with_target_mut(|t| Ok(t.moe_runtime_stats()))
        .expect("moe_runtime_stats");
    eprintln!(
        "[HOT96] load_ms={:.1} M=1_decode={:.2} tok/s DFlash2={:.2} tok/s accept={:.1}% mean_emit={:.2} hit_rate={:.1}%",
        runner_96.load_ms(), tok_s(base_96.generated_ids.len().saturating_sub(1), base_96.decode_ms),
        spec_96.tok_s, spec_96.accept_rate * 100.0, spec_96.tokens_per_step, stats_96.hit_rate() * 100.0,
    );
    // Stop before the first draft so the final partial prompt batch has no later verify to drain it.
    let first = base_96.generated_ids[0];
    let early = run_generate_greedy(&runner_96, &PROMPT_IDS, 2, first);
    assert_eq!(early.generated, [first]);
    assert_eq!(early.verify_rounds, 0);
    let routed = runner_96
        .with_target_mut(|t| Ok(t.moe_runtime_stats().total_routed))
        .expect("prompt route count");
    assert_eq!(
        routed - stats_96.total_routed,
        PROMPT_IDS.len() as u64 * 48 * 8
    );
    runner_96.enter_idle().expect("hot96 enter_idle");
    drop(runner_96);

    // 3. Persisted `hot_order_*.bin` + async BCS EPLB + `moe_top_p` smoke on `hot_cap = 96`.
    let has_hot_bin = std::fs::read_dir(&cache_dir)
        .expect("read cache_dir")
        .filter_map(Result::ok)
        .any(|e| e.file_name().to_string_lossy().starts_with("hot_order_"));
    assert!(
        has_hot_bin,
        "expected persisted hot_order_*.bin in cache_dir"
    );

    let opts_eplb = CompiledLoadOptions {
        enable_eplb: true,
        moe_top_p: 0.99,
        moe_min_k: 4,
        ..opts_96
    };
    let t_eplb0 = Instant::now();
    let runner_eplb =
        CompiledRunner::load_with_dflash2(&model_path, &draft_path, &opts_eplb, spec_cfg)
            .expect("load hot96 + eplb");
    let spec_eplb = run_generate_greedy(&runner_eplb, &PROMPT_IDS, 32, EOS_ID);
    assert_eq!(spec_eplb.generated.len(), 32);
    let eplb_stats = runner_eplb
        .with_target_mut(|t| Ok(t.moe_runtime_stats()))
        .expect("eplb stats");
    eprintln!(
        "[HOT96+EPLB+TOPP] warm_total_ms={:.1} DFlash2={:.2} tok/s mean_k={:.2} hit_rate={:.1}% promo={}",
        t_eplb0.elapsed().as_secs_f64() * 1000.0, spec_eplb.tok_s,
        eplb_stats.mean_active_experts(), eplb_stats.hit_rate() * 100.0, eplb_stats.eplb_promotions,
    );
    assert_zero_gtt_spill("HOT96+EPLB");
    runner_eplb.enter_idle().expect("eplb enter_idle");
    let _ = std::fs::remove_dir_all(&cache_dir);
}

#[test]
#[ignore = "requires live Intel Arc A770 GPU and local NemoChonk checkpoint via XEDEEK_NEMOCHONK_DIR"]
#[expect(
    clippy::too_many_lines,
    reason = "existing long integration test function"
)]
fn nemochonk_nano_live_a770_golden_parity_and_mtp() {
    use std::path::PathBuf;
    use xedeek_engine::compiled::{CompiledEngine, CompiledLoadOptions};
    use xedeek_engine::CausalTarget;

    let model_dir = PathBuf::from(
        std::env::var("XEDEEK_NEMOCHONK_DIR")
            .expect("set XEDEEK_NEMOCHONK_DIR to local NemoChonk checkpoint directory"),
    );
    let kernels_dir = std::env::var("XEDEEK_KERNELS_DIR")
        .map_or_else(|_| xedeek_gpu::resolve_kernels_path(), PathBuf::from);

    let tmp_cache = tempfile::tempdir().expect("create temp hot_order dir");

    let opts = CompiledLoadOptions {
        kernels_dir,
        max_ctx: 4096,
        prefill_chunk_m: 64,
        hot_experts_per_layer: None,
        cpu_threads: 0,
        vram_cap_bytes: None,
        vram_headroom_bytes: 512 * 1024 * 1024,
        enable_eplb: false,
        load_mtp: true,
        kv_cache_dir: Some(tmp_cache.path().to_path_buf()),
        ..CompiledLoadOptions::default()
    };

    let mut target = CompiledEngine::load(&model_dir, &opts).expect("load CompiledEngine");
    let info = target.runtime_info();
    eprintln!(
        "[load] model={} hot_cap={}/{} vram={:.2}/{:.2} GiB load_ms={:.0} has_mtp={}",
        info.model_name,
        info.hot_cap,
        info.num_experts,
        (info.vram_used_bytes as f64) / (1024.0 * 1024.0 * 1024.0),
        (info.vram_cap_bytes as f64) / (1024.0 * 1024.0 * 1024.0),
        target.load_ms(),
        target.has_mtp(),
    );

    let prompt_ids: [i32; 29] = [
        1, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 2358, 23665, 37, 3, 14603, 1460,
        1032, 2098, 1549, 1032, 2362, 1063, 110870, 1724, 3756, 1327, 3824, 1046, 4,
    ];

    let t_pre = Instant::now();
    let pre = target
        .forward_with_probes(&prompt_ids, 0, true, &[0, 2, 3, 4, 39])
        .expect("prefill_with_probes");
    let pre_s = t_pre.elapsed().as_secs_f64();
    let logits = pre.logits.as_ref().expect("prefill logits");
    eprintln!(
        "[prefill] {:.3}s ({:.1} tok/s) | top1={} (logit={:.4}, golden=34 logit=31.1324) | logit[32536]={:.4} (golden=19.3964)",
        pre_s,
        (prompt_ids.len() as f64) / pre_s,
        pre.next_token,
        logits[pre.next_token as usize],
        logits[32536],
    );
    for p in &pre.probes {
        eprintln!(
            "[probe block_{}] streams_l2=[{:.3}, {:.3}, {:.3}] moe_top10={:?}",
            p.block_idx, p.streams_l2[0], p.streams_l2[1], p.streams_l2[2], p.moe_top_ids
        );
    }

    assert_eq!(pre.next_token, 34, "prefill top-1 must be [THINK] (id=34)");
    assert!(
        (logits[34] - 31.13238).abs() < 1.5,
        "prefill logit[34]={} drifted from golden 31.13238",
        logits[34]
    );
    assert!(
        (logits[32536] - 19.39635).abs() < 1.5,
        "prefill logit[32536]={} drifted from golden 19.39635",
        logits[32536]
    );

    let b39 = pre
        .probes
        .iter()
        .find(|p| p.block_idx == 39)
        .expect("block 39 probe");
    assert!(
        (b39.streams_l2[1] - 1244.5465).abs() < 40.0,
        "block 39 stream1 L2={} drifted from golden 1244.55",
        b39.streams_l2[1]
    );

    assert!(target.has_mtp(), "embedded MTP layer must be loaded");
    let mut mtp_in_ids = prompt_ids[1..].to_vec();
    mtp_in_ids.push(pre.next_token);
    let m1 = target
        .forward_mtp_step(&mtp_in_ids, &pre.hidden_f16, 0, true)
        .expect("mtp depth 1");
    let dim = target.config().hidden_size as usize;
    let last_h_slice = &m1.hidden_f16[(mtp_in_ids.len() - 1) * dim * 2..];
    let m2 = target
        .forward_mtp_step(&[m1.pred_token], last_h_slice, mtp_in_ids.len(), false)
        .expect("mtp depth 2");
    let m3 = target
        .forward_mtp_step(
            &[m2.pred_token],
            &m2.hidden_f16,
            mtp_in_ids.len() + 1,
            false,
        )
        .expect("mtp depth 3");
    eprintln!(
        "[mtp depth-3] got=[{}, {}, {}] | golden=[1073 ('I'), 9420 (\"'ll\"), 14852 (' respond')]",
        m1.pred_token, m2.pred_token, m3.pred_token,
    );
    assert_eq!(m1.pred_token, 1073, "MTP depth-1 must predict 'I' (1073)");

    let mut gen_ids = vec![pre.next_token];
    let t_dec = Instant::now();
    for step in 0..24usize {
        let cur = *gen_ids.last().expect("non-empty gen");
        let (next, _) = target
            .decode_one(cur, prompt_ids.len() + step, false)
            .expect("decode_one");
        gen_ids.push(next);
    }
    let dec_s = t_dec.elapsed().as_secs_f64();
    eprintln!(
        "[decode] 24 tokens in {:.3}s ({:.2} tok/s) | ids={:?}",
        dec_s,
        24.0 / dec_s,
        gen_ids
    );

    assert_eq!(
        gen_ids[1], 1073,
        "decode step 0 must match golden 'I' (1073)"
    );
    assert!(
        gen_ids.contains(&32536),
        "expected greedy token sequence to contain '391' (id=32536), got: {gen_ids:?}"
    );

    // 4. End-to-end Depth-3 MoE MTP speculative decode parity + GDP rollback verification.
    let spec_req = xedeek_runtime::api::GenerateRequest {
        prompt_ids: prompt_ids.to_vec(),
        cache_plan: xedeek_runtime::api::PromptCachePlan::default(),
        max_tokens: gen_ids.len(),
        eos_id: 2,
        stop_token_ids: Vec::new(),
        sampling: xedeek_runtime::sampler::SamplingParams::greedy(),
        multimodal_inputs: Vec::new(),
    };
    let mut streamed = Vec::new();
    let mut cb = |b: &[i32]| {
        streamed.extend_from_slice(b);
        true
    };
    let spec_out = target
        .generate_custom_speculative(&spec_req, gen_ids.len(), &mut cb)
        .expect("generate_custom_speculative")
        .expect("MTP speculative output");
    let st = &spec_out.stats;
    let accept_pct = if st.total_draft_proposed > 0 {
        100.0 * (st.total_draft_accepted as f64) / (st.total_draft_proposed as f64)
    } else {
        0.0
    };
    let spec_tok_s = if st.decode_ms > 0.0 {
        (spec_out.generated.len().saturating_sub(1) as f64) * 1000.0 / st.decode_ms
    } else {
        0.0
    };
    eprintln!(
        "[spec-mtp] {} tokens | {:.2} tok/s | rounds={} proposed={} accepted={} ({:.1}%) | draft={:.1}ms verify={:.1}ms k_hist={:?} | ids={:?}",
        spec_out.generated.len(),
        spec_tok_s,
        st.verify_rounds,
        st.total_draft_proposed,
        st.total_draft_accepted,
        accept_pct,
        st.draft_ms,
        st.verify_ms,
        st.k_choice_counts,
        spec_out.generated,
    );
    assert_eq!(streamed, spec_out.generated);
    // First 2 tokens (`[THINK]`, `'I'`) have wide logit margins (>4.0); step 2 (`' need'` vs `"'ll"`)
    // is a tight margin (~0.3 in Q8_0) that can tie-break between M=1 GEMV and M=4 XMX DPAS.
    assert_eq!(
        &spec_out.generated[..2],
        &gen_ids[..2],
        "Depth-3 MTP speculative decode must match M=1 greedy on wide-margin prefix"
    );
    assert!(
        spec_out.generated.contains(&32536),
        "expected Depth-3 MTP output to contain '391' (id=32536), got: {:?}",
        spec_out.generated
    );
    assert!(
        st.total_draft_accepted > 0,
        "expected positive MTP draft acceptance"
    );

    // The first accepted draft is a secondary stop. It counts as accepted without a bonus.
    let stop_req = xedeek_runtime::api::GenerateRequest {
        stop_token_ids: vec![1073],
        ..spec_req
    };
    let mut stopped_stream = Vec::new();
    let stopped = target
        .generate_custom_speculative(&stop_req, stop_req.max_tokens, &mut |batch| {
            stopped_stream.extend_from_slice(batch);
            true
        })
        .expect("MTP with a secondary stop")
        .expect("MTP speculative output");
    assert_eq!(stopped_stream, [34, 1073]);
    assert_eq!(stopped.generated, [34, 1073]);
    assert_eq!(stopped.stats.total_draft_accepted, 1);

    target.enter_idle().expect("enter_idle");
    let has_hot_order = std::fs::read_dir(tmp_cache.path())
        .expect("read tmp_cache")
        .filter_map(Result::ok)
        .any(|e| e.file_name().to_string_lossy().starts_with("hot_order_"));
    // Drop `target` before `tmp_cache` so `NemoChonkTarget::drop()` cannot recreate the directory.
    drop(target);
    assert!(
        has_hot_order,
        "expected persisted hot_order_*.bin after enter_idle"
    );
}
