//! Wave 4A L1/L2/L3 Prefix Cache verification (offline unit, synthetic 2L 0-ULP, and live R60 4K).

mod common;

use std::sync::Mutex;

use common::{
    assert_logits_bit_exact, generate_synthetic_fixture, kernels_dir, require_hf_pair,
    run_generate_sync, QWEN38_SHORT_PROMPT,
};
use xedeek_engine::build_checkpoints;
use xedeek_engine::policy::AdaptiveKMode;
use xedeek_engine::spec_decode::SpecDecodeConfig;
use xedeek_engine::{FlashNextLoadOptions, FlashNextRunner};
use xedeek_runtime::api::{GenMetrics, PromptCachePlan};
use xedeek_runtime::sampler::SamplingParams;

static GPU_TEST_LOCK: Mutex<()> = Mutex::new(());

fn run_greedy_cached(
    runner: &FlashNextRunner,
    prompt_ids: &[i32],
    cache_plan: PromptCachePlan,
    max_tokens: usize,
    eos_id: i32,
) -> (GenMetrics, f64) {
    run_generate_sync(
        runner,
        prompt_ids,
        cache_plan,
        max_tokens,
        eos_id,
        SamplingParams::greedy(),
    )
}

#[test]
fn prefix_cache_options_and_checkpoint_planning_unit() {
    let opts = FlashNextLoadOptions::default();
    assert!(opts.kv_cache_dir.is_none());
    assert!((opts.kv_cache_disk_gb - 32.0).abs() < 1e-9);
    assert!((opts.kv_cache_ttl_hours - 72.0).abs() < 1e-9);

    let plan = PromptCachePlan {
        sys_prefix_len: 4096,
        turn_prefix_len: 4160,
        explicit_breakpoints: vec![2048, 4096],
        has_cache_key: true,
        allow_nvme_spill: true,
    };
    assert_eq!(build_checkpoints(4200, 0, 0, &plan), vec![2048, 4096, 4160]);
    assert_eq!(build_checkpoints(4200, 4096, 0, &plan), vec![4160]);
    assert_eq!(
        build_checkpoints(4128, 0, 0, &PromptCachePlan::default()),
        [] as [usize; 0]
    );
    assert_eq!(
        build_checkpoints(4096, 0, 0, &PromptCachePlan::default()),
        [] as [usize; 0]
    );
}

#[test]
fn prefix_cache_synthetic_2l_bit_exact_l1_l2_l3_parity() {
    let _gpu_guard = GPU_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let base = std::env::temp_dir().join("xedeek_prefix_cache_synth_2l");
    let l3_dir = base.join("l3_nvme");
    let _ = std::fs::remove_dir_all(&l3_dir);
    std::fs::create_dir_all(&l3_dir).expect("create temp dir");
    let (hf_dir, golden_path) = (
        base.join("synth_flash_next_hf"),
        base.join("synth_flash_next.json"),
    );
    generate_synthetic_fixture("w3_gu_w4_dn", &hf_dir, &golden_path, true);

    let shared_64: Vec<i32> = (0..64).map(|i| 10 + ((i * 7) % 180)).collect();
    let suffix_a: Vec<i32> = (0..32).map(|i| 200 + ((i * 5) % 40)).collect();
    let suffix_b: Vec<i32> = (0..32).map(|i| 240 + ((i * 3) % 40)).collect();
    let prompt_a = [shared_64.as_slice(), &suffix_a].concat();
    let prompt_b = [shared_64.as_slice(), &suffix_b].concat();

    let cold_opts = FlashNextLoadOptions {
        weight_precision: xedeek_core::model_registry::WeightPrecision::W4,
        kernels_dir: kernels_dir(),
        max_ctx: 256,
        hot_experts_per_layer: Some(8),
        nonuniform_slots: false,
        enable_eplb: false,
        cpu_threads: 4,
        prefill_chunk_m: 64,
        pcie_miss_cap: 16,
        kv_cache_dir: None,
        ..FlashNextLoadOptions::default()
    };
    let cold_runner = FlashNextRunner::load(&hf_dir, &cold_opts).expect("load cold runner");
    let cold_b = cold_runner
        .forward_greedy_parity_cached(&prompt_b, &PromptCachePlan::default(), 8)
        .expect("cold prompt_b");
    assert_eq!((cold_b.cache_tier, cold_b.cached_tokens), (0, 0));
    drop(cold_runner);

    // 1. L1 VRAM in-place reuse parity.
    let l1_runner = FlashNextRunner::load(&hf_dir, &cold_opts).expect("load l1 runner");
    assert_eq!(
        run_greedy_cached(&l1_runner, &shared_64, PromptCachePlan::default(), 1, -1)
            .0
            .cache_tier,
        0
    );
    let l1_b = l1_runner
        .forward_greedy_parity_cached(&prompt_b, &PromptCachePlan::default(), 8)
        .expect("l1 prompt_b");
    assert_eq!(
        (l1_b.cache_tier, l1_b.cached_tokens, l1_b.restore_ms),
        (1, 64, 0.0)
    );
    assert_logits_bit_exact(
        &l1_b.parity.prefill_last_logits,
        &cold_b.parity.prefill_last_logits,
        "L1",
    );
    assert_eq!(l1_b.parity.generated_ids, cold_b.parity.generated_ids);
    drop(l1_runner);

    // 2. L2 NVMe DirectBlockIo parity (in-process hit + generate() GenMetrics).
    let cached_opts = FlashNextLoadOptions {
        kv_cache_dir: Some(l3_dir),
        ..cold_opts
    };
    let runner1 = FlashNextRunner::load(&hf_dir, &cached_opts).expect("load cached runner1");
    let sys_plan = PromptCachePlan {
        sys_prefix_len: shared_64.len(),
        allow_nvme_spill: true,
        ..PromptCachePlan::default()
    };
    assert_eq!(
        runner1
            .forward_greedy_parity_cached(&prompt_a, &sys_plan, 8)
            .expect("populate prompt_a")
            .cache_tier,
        0
    );
    let l2_b = runner1
        .forward_greedy_parity_cached(&prompt_b, &PromptCachePlan::default(), 8)
        .expect("l2 prompt_b");
    assert_eq!((l2_b.cache_tier, l2_b.cached_tokens), (2, 64));
    assert_logits_bit_exact(
        &l2_b.parity.prefill_last_logits,
        &cold_b.parity.prefill_last_logits,
        "L2",
    );
    assert_eq!(l2_b.parity.generated_ids, cold_b.parity.generated_ids);

    let (m_l2, _) = run_greedy_cached(&runner1, &prompt_b, PromptCachePlan::default(), 8, -1);
    assert_eq!((m_l2.cache_tier, m_l2.cached_tokens), (2, 96));
    assert_eq!(m_l2.generated, cold_b.parity.generated_ids);
    runner1.flush_nvme_cache().expect("flush L2 NVMe");
    drop(runner1);

    // 3. L2 NVMe persistent restart parity across runner drop/reload.
    let runner2 = FlashNextRunner::load(&hf_dir, &cached_opts).expect("reload runner2");
    let l2_restart_b = runner2
        .forward_greedy_parity_cached(&prompt_b, &PromptCachePlan::default(), 8)
        .expect("l2 restart");
    assert_eq!(
        (l2_restart_b.cache_tier, l2_restart_b.cached_tokens),
        (2, 64)
    );
    assert_logits_bit_exact(
        &l2_restart_b.parity.prefill_last_logits,
        &cold_b.parity.prefill_last_logits,
        "L2-restart",
    );
    assert_eq!(
        l2_restart_b.parity.generated_ids,
        cold_b.parity.generated_ids
    );
    let stats = runner2.prefix_cache_stats().expect("stats");
    assert_eq!(stats.l2_hits, 1);
    eprintln!(
        "[SYNTH_2L] L1/L2 NVMe 0-ULP parity PASS (inproc={:.2}ms, restart={:.2}ms, disk={}B)",
        l2_b.restore_ms, l2_restart_b.restore_ms, stats.l2_disk_bytes
    );
}

#[test]
fn prefix_cache_r60_180b_4k_l1_l2_l3_live() {
    let _gpu_guard = GPU_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let Some((model_path, draft_path)) = require_hf_pair("qwen3.8-flash-next", "dflash2") else {
        return;
    };
    let l3_dir = std::env::temp_dir().join("xedeek_prefix_cache_r60_l3");
    let _ = std::fs::remove_dir_all(&l3_dir);
    std::fs::create_dir_all(&l3_dir).expect("create l3 dir");

    let opts = FlashNextLoadOptions {
        weight_precision: xedeek_core::model_registry::WeightPrecision::W4,
        kernels_dir: kernels_dir(),
        max_ctx: 4608,
        vram_cap_bytes: Some((14.35_f64 * 1024.0 * 1024.0 * 1024.0) as u64),
        vram_extra_reserve_bytes: 640 * 1024 * 1024,
        nonuniform_slots: true,
        enable_eplb: false,
        cpu_threads: 6,
        prefill_chunk_m: 512,
        kv_cache_dir: Some(l3_dir),
        ..FlashNextLoadOptions::default()
    };
    let spec_cfg = SpecDecodeConfig {
        draft_k: 5,
        adaptive_k: AdaptiveKMode::Calibrated,
        draft_conf: 0.05,
        lookup_chain: 3,
        use_prompt_lookup: true,
    };

    let sys_4k: Vec<i32> = QWEN38_SHORT_PROMPT
        .iter()
        .copied()
        .cycle()
        .take(4096)
        .collect();
    let user_a = [
        248045, 846, 198, 44712, 318, 18, 22, 348, 220, 248046, 198, 248045, 74455, 198,
    ];
    let prompt_a = [sys_4k.as_slice(), &user_a].concat();
    let prompt_b_1tok = [sys_4k.as_slice(), &[248068]].concat();
    let prompt_c_1tok = [sys_4k.as_slice(), &[248045]].concat();
    let plan = PromptCachePlan {
        sys_prefix_len: 4096,
        allow_nvme_spill: true,
        ..PromptCachePlan::default()
    };

    let runner1 = FlashNextRunner::load_with_spec(&model_path, &opts, Some(&draft_path), spec_cfg)
        .expect("load runner1");
    let cold_b = runner1
        .forward_greedy_parity(&prompt_b_1tok, 24)
        .expect("cold baseline prompt_b_1tok");

    let (m1, ttft1) = run_greedy_cached(&runner1, &prompt_a, plan.clone(), 24, 248046);
    assert_eq!((m1.cache_tier, m1.cached_tokens), (0, 0));

    let (m2, ttft2) = run_greedy_cached(&runner1, &prompt_b_1tok, plan.clone(), 24, 248046);
    assert_eq!((m2.cache_tier, m2.cached_tokens), (2, 4096));
    assert_eq!(
        m2.generated, cold_b.generated_ids,
        "L2 4K DFlash2 greedy parity"
    );

    let mut prompt_l1 = prompt_b_1tok.clone();
    prompt_l1.extend_from_slice(&m2.generated[..m2.generated.len() - 1]);
    prompt_l1.push(198);
    let (m3, ttft3) =
        run_greedy_cached(&runner1, &prompt_l1, PromptCachePlan::default(), 16, 248046);
    assert_eq!(
        (m3.cache_tier, m3.cached_tokens, m3.prefix_restore_ms),
        (
            1,
            (prompt_b_1tok.len() + m2.generated.len() - 1) as i32,
            0.0
        )
    );
    runner1.flush_nvme_cache().expect("flush L2 NVMe");
    drop(runner1);

    let runner2 = FlashNextRunner::load_with_spec(&model_path, &opts, Some(&draft_path), spec_cfg)
        .expect("reload runner2");
    let cold_c = runner2
        .forward_greedy_parity(&prompt_c_1tok, 24)
        .expect("cold baseline prompt_c_1tok");
    let nvme_no_spill = PromptCachePlan {
        sys_prefix_len: 4096,
        allow_nvme_spill: false,
        ..PromptCachePlan::default()
    };
    let l2_m1_c = runner2
        .forward_greedy_parity_cached(&prompt_c_1tok, &nvme_no_spill, 24)
        .expect("L2 NVMe M=1 parity");
    assert_eq!((l2_m1_c.cache_tier, l2_m1_c.cached_tokens), (2, 4096));
    runner2.clear_prefix_cache().expect("invalidate L1");
    let (m4, ttft4) = run_greedy_cached(&runner2, &prompt_c_1tok, plan.clone(), 24, 248046);
    assert_eq!((m4.cache_tier, m4.cached_tokens), (2, 4096));

    runner2.clear_prefix_cache().expect("invalidate L1");
    let (m5, ttft5) = run_greedy_cached(&runner2, &prompt_b_1tok, plan, 24, 248046);
    assert_eq!(
        (m5.cache_tier, m5.cached_tokens),
        (2, prompt_b_1tok.len() as i32)
    );

    eprintln!(
        "[R60_4K_PREFIX_CACHE] cold_ttft={ttft1:.1}ms (prefill={:.1}ms) | L1={ttft3:.1}ms | L2_inproc={ttft2:.1}ms ({:.1}ms) | L2_restart={ttft4:.1}ms ({:.1}ms) | L2_exact={ttft5:.1}ms",
        m1.prefill_ms, m2.prefix_restore_ms, m4.prefix_restore_ms,
    );
    assert_eq!(l2_m1_c.parity.generated_ids, cold_c.generated_ids);
    assert_eq!(m4.generated, cold_c.generated_ids);
    assert_eq!(m5.generated, cold_b.generated_ids);
    assert!(ttft2 < 350.0 && ttft3 < 150.0 && ttft4 < 350.0 && ttft5 < 350.0);
}
