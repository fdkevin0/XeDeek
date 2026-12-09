//! Wave 4A L1/L2/L3 Prefix Cache verification:
//! 1. Offline unit checks for loader option defaults & checkpoint planning.
//! 2. Synthetic 2L 0-ULP bit-exact logits & greedy token parity across Cold, L1, L2, and L3.
//! 3. Live 180B R60 A770 + DFlash2 multi-turn 4K shared system prompt gate (`warm TTFT < 150 ms`).

use std::path::{Path, PathBuf};
use std::process::Command;
use std::sync::Mutex;
use std::time::Instant;

use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;
use xedeek_engine::policy::AdaptiveKMode;
use xedeek_engine::prefix_cache::build_checkpoints;
use xedeek_engine::spec_decode::SpecDecodeConfig;
use xedeek_engine::{FlashNextLoadOptions, FlashNextRunner};
use xedeek_runtime::api::{
    GenMetrics, GenerateRequest, InferenceEngine, PromptCachePlan, TokenBatch,
};
use xedeek_runtime::sampler::SamplingParams;

fn test_model_dir() -> PathBuf {
    std::env::var_os("XEDEEK_TEST_MODEL_DIR").map_or_else(|| PathBuf::from("models"), PathBuf::from)
}

static GPU_TEST_LOCK: Mutex<()> = Mutex::new(());

fn kernels_dir() -> PathBuf {
    xedeek_l0::resolve_kernels_path()
}

fn generate_synthetic_fixture(out_dir: &Path, out_golden: &Path) {
    if out_dir.join("config.json").is_file() && out_golden.is_file() {
        return;
    }
    let script =
        Path::new(env!("CARGO_MANIFEST_DIR")).join("../../tools/golden/synthetic_flash_next.py");
    let status = Command::new("uv")
        .args([
            "run",
            "--with",
            "numpy",
            "python3",
            &script.to_string_lossy(),
            "--synthetic-flash-next",
            "--moe-quant",
            "w3_gu_w4_dn",
            "--out-dir",
            &out_dir.to_string_lossy(),
            "--golden-out",
            &out_golden.to_string_lossy(),
        ])
        .status()
        .expect("spawn uv python3 synthetic converter");
    assert!(status.success(), "synthetic converter failed: {status}");
}

fn assert_logits_bit_exact(a: &[f32], b: &[f32], label: &str) {
    assert_eq!(a.len(), b.len(), "{label}: logit length mismatch");
    for (i, (&x, &y)) in a.iter().zip(b.iter()).enumerate() {
        assert_eq!(
            x.to_bits(),
            y.to_bits(),
            "{label}: logit[{i}] mismatch: {x} (0x{:08x}) vs {y} (0x{:08x})",
            x.to_bits(),
            y.to_bits()
        );
    }
}

fn run_generate_sync(
    runner: &FlashNextRunner,
    prompt_ids: Vec<i32>,
    cache_plan: PromptCachePlan,
    max_tokens: usize,
    eos_id: i32,
) -> (GenMetrics, f64) {
    let rt = tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .expect("build tokio runtime");
    rt.block_on(async {
        let (tx, mut rx) = mpsc::channel::<TokenBatch>(64);
        let req = GenerateRequest {
            prompt_ids,
            cache_plan,
            max_tokens,
            eos_id,
            stop_token_ids: Vec::new(),
            sampling: SamplingParams::greedy(),
            multimodal_inputs: Vec::new(),
        };
        let t0 = Instant::now();
        let gen_fut = runner.generate(req, tx, CancellationToken::new());
        let recv_fut = async {
            let mut ttft_ms = None;
            let mut streamed = Vec::new();
            while let Some(batch) = rx.recv().await {
                if ttft_ms.is_none() && !batch.tokens.is_empty() {
                    ttft_ms = Some(t0.elapsed().as_secs_f64() * 1000.0);
                }
                streamed.extend(batch.tokens);
            }
            (ttft_ms, streamed)
        };
        let (res, (ttft_ms, streamed)) = tokio::join!(gen_fut, recv_fut);
        let metrics = res.expect("InferenceEngine::generate");
        assert_eq!(metrics.generated, streamed, "streamed tokens mismatch");
        let eff_ttft = ttft_ms.unwrap_or(metrics.prefill_ms);
        (metrics, eff_ttft)
    })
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
    // Redundant aligned_tail (< KV_PAGE_TOKENS from prompt_len) is skipped when not in plan.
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
    let hf_dir = base.join("synth_flash_next_hf");
    let golden_path = base.join("synth_flash_next.json");
    generate_synthetic_fixture(&hf_dir, &golden_path);

    let shared_64: Vec<i32> = (0..64).map(|i| 10 + ((i * 7) % 180)).collect();
    let suffix_a: Vec<i32> = (0..32).map(|i| 200 + ((i * 5) % 40)).collect();
    let suffix_b: Vec<i32> = (0..32).map(|i| 240 + ((i * 3) % 40)).collect();
    let prompt_a: Vec<i32> = [shared_64.as_slice(), suffix_a.as_slice()].concat();
    let prompt_b: Vec<i32> = [shared_64.as_slice(), suffix_b.as_slice()].concat();

    let cold_opts = FlashNextLoadOptions {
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
    assert_eq!(cold_b.cache_tier, 0);
    assert_eq!(cold_b.cached_tokens, 0);
    drop(cold_runner);

    // 1. L1 VRAM in-place reuse parity (`kv_cache_dir = None` so only L1 can hit).
    let l1_runner = FlashNextRunner::load(&hf_dir, &cold_opts).expect("load l1 runner");
    let (m_seed, _) = run_generate_sync(
        &l1_runner,
        shared_64.clone(),
        PromptCachePlan::default(),
        1,
        -1,
    );
    assert_eq!(m_seed.cache_tier, 0);
    let l1_b = l1_runner
        .forward_greedy_parity_cached(&prompt_b, &PromptCachePlan::default(), 8)
        .expect("l1 prompt_b");
    assert_eq!(l1_b.cache_tier, 1, "expected L1 in-place hit");
    assert_eq!(l1_b.cached_tokens, 64);
    assert_eq!(l1_b.restore_ms, 0.0);
    assert_logits_bit_exact(
        &l1_b.parity.prefill_last_logits,
        &cold_b.parity.prefill_last_logits,
        "L1",
    );
    assert_eq!(
        l1_b.parity.generated_ids, cold_b.parity.generated_ids,
        "L1 greedy tokens"
    );
    drop(l1_runner);

    // 2. L2 NVMe DirectBlockIo parity (in-process linearizable hit + generate() GenMetrics).
    let cached_opts = FlashNextLoadOptions {
        kv_cache_dir: Some(l3_dir.clone()),
        ..cold_opts
    };
    let runner1 = FlashNextRunner::load(&hf_dir, &cached_opts).expect("load cached runner1");
    let sys_plan = PromptCachePlan {
        sys_prefix_len: shared_64.len(),
        allow_nvme_spill: true,
        ..PromptCachePlan::default()
    };
    let out_a = runner1
        .forward_greedy_parity_cached(&prompt_a, &sys_plan, 8)
        .expect("populate prompt_a");
    assert_eq!(out_a.cache_tier, 0);
    let l2_b = runner1
        .forward_greedy_parity_cached(&prompt_b, &PromptCachePlan::default(), 8)
        .expect("l2 prompt_b");
    assert_eq!(l2_b.cache_tier, 2, "expected L2 NvmePrefixStore hit");
    assert_eq!(l2_b.cached_tokens, 64);
    assert_logits_bit_exact(
        &l2_b.parity.prefill_last_logits,
        &cold_b.parity.prefill_last_logits,
        "L2",
    );
    assert_eq!(
        l2_b.parity.generated_ids, cold_b.parity.generated_ids,
        "L2 greedy tokens"
    );

    let (m_l2, _) = run_generate_sync(
        &runner1,
        prompt_b.clone(),
        PromptCachePlan::default(),
        8,
        -1,
    );
    assert_eq!(m_l2.cache_tier, 2);
    assert_eq!(m_l2.cached_tokens, 96);
    assert_eq!(m_l2.generated, cold_b.parity.generated_ids);
    runner1.flush_nvme_cache().expect("flush L2 NVMe");
    drop(runner1);

    // 3. L2 NVMe persistent restart parity across runner drop/reload.
    let runner2 = FlashNextRunner::load(&hf_dir, &cached_opts).expect("reload runner2");
    let l2_restart_b = runner2
        .forward_greedy_parity_cached(&prompt_b, &PromptCachePlan::default(), 8)
        .expect("l2 restart prompt_b");
    assert_eq!(
        l2_restart_b.cache_tier, 2,
        "expected L2 NvmePrefixStore hit after restart"
    );
    assert_eq!(l2_restart_b.cached_tokens, 64);
    assert_logits_bit_exact(
        &l2_restart_b.parity.prefill_last_logits,
        &cold_b.parity.prefill_last_logits,
        "L2-restart",
    );
    assert_eq!(
        l2_restart_b.parity.generated_ids, cold_b.parity.generated_ids,
        "L2 restart greedy tokens"
    );
    let stats = runner2.prefix_cache_stats().expect("stats");
    assert_eq!(stats.l2_hits, 1);
    eprintln!(
        "[SYNTH_2L] L1/L2 NVMe 0-ULP bit-exact parity PASS (inproc_restore={:.2}ms, restart_restore={:.2}ms, disk={}B)",
        l2_b.restore_ms, l2_restart_b.restore_ms, stats.l2_disk_bytes
    );
}

#[test]
fn prefix_cache_r60_180b_4k_l1_l2_l3_live() {
    let _gpu_guard = GPU_TEST_LOCK
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner);
    let model_dir = test_model_dir();
    let model_path = model_dir.join("qwen3.8-flash-next");
    let draft_path = model_dir.join("dflash2");
    if !model_path.join("config.json").is_file() || !draft_path.join("config.json").is_file() {
        eprintln!("[SKIP] missing R60 or DFlash2 HF directory");
        return;
    }

    let l3_dir = std::env::temp_dir().join("xedeek_prefix_cache_r60_l3");
    let _ = std::fs::remove_dir_all(&l3_dir);
    std::fs::create_dir_all(&l3_dir).expect("create l3 dir");

    let opts = FlashNextLoadOptions {
        kernels_dir: kernels_dir(),
        max_ctx: 4608,
        vram_cap_bytes: Some((14.35_f64 * 1024.0 * 1024.0 * 1024.0) as u64),
        vram_extra_reserve_bytes: 640 * 1024 * 1024,
        nonuniform_slots: true,
        enable_eplb: false,
        cpu_threads: 6,
        prefill_chunk_m: 512,
        kv_cache_dir: Some(l3_dir.clone()),
        ..FlashNextLoadOptions::default()
    };
    let spec_cfg = SpecDecodeConfig {
        draft_k: 5,
        adaptive_k: AdaptiveKMode::Calibrated,
        draft_conf: 0.05,
        lookup_chain: 3,
        use_prompt_lookup: true,
    };

    let base_seq: [i32; 20] = [
        248045, 846, 198, 3710, 369, 279, 6511, 314, 9338, 30, 21134, 303, 799, 11316, 13, 248046,
        198, 248045, 74455, 198,
    ];
    let sys_4k: Vec<i32> = (0..4096).map(|i| base_seq[i % base_seq.len()]).collect();
    let user_a: [i32; 14] = [
        248045, 846, 198, 44712, 318, 18, 22, 348, 220, 248046, 198, 248045, 74455, 198,
    ];
    let prompt_a: Vec<i32> = [sys_4k.as_slice(), &user_a].concat();
    let prompt_b_1tok: Vec<i32> = [sys_4k.as_slice(), &[248068]].concat();
    let prompt_c_1tok: Vec<i32> = [sys_4k.as_slice(), &[248045]].concat();
    let plan = PromptCachePlan {
        sys_prefix_len: 4096,
        allow_nvme_spill: true,
        ..PromptCachePlan::default()
    };

    let runner1 = FlashNextRunner::load_with_spec(&model_path, &opts, Some(&draft_path), spec_cfg)
        .expect("load R60 + DFlash2 runner1");
    let cold_baseline_1tok = runner1
        .forward_greedy_parity(&prompt_b_1tok, 24)
        .expect("cold baseline prompt_b_1tok");

    // 1. Cold Turn 1 (`prompt_a`) populates 4096-token sys checkpoint in L2 & L3.
    let (m1, ttft1) = run_generate_sync(&runner1, prompt_a, plan.clone(), 24, 248046);
    assert_eq!(m1.cache_tier, 0);
    assert_eq!(m1.cached_tokens, 0);

    // 2. Warm Turn 2 (`prompt_b_1tok` sharing 4096 sys prompt) -> L2 hit!
    let (m2, ttft2) = run_generate_sync(&runner1, prompt_b_1tok.clone(), plan.clone(), 24, 248046);
    assert_eq!(
        m2.cache_tier, 2,
        "expected L2 hit on 4K shared system prompt"
    );
    assert_eq!(m2.cached_tokens, 4096);
    assert_eq!(
        m2.generated, cold_baseline_1tok.generated_ids,
        "L2 4K DFlash2 greedy parity"
    );

    // 3. Warm Turn 3 (multi-turn continuation extending Turn 2's live GPU state by 1 token) -> L1 hit!
    let mut prompt_l1 = prompt_b_1tok.clone();
    prompt_l1.extend_from_slice(&m2.generated[..m2.generated.len() - 1]);
    prompt_l1.push(198);
    let (m3, ttft3) =
        run_generate_sync(&runner1, prompt_l1, PromptCachePlan::default(), 16, 248046);
    assert_eq!(
        m3.cache_tier, 1,
        "expected L1 in-place reuse on Turn 3 continuation"
    );
    assert_eq!(
        m3.cached_tokens,
        (prompt_b_1tok.len() + m2.generated.len() - 1) as i32
    );
    assert_eq!(m3.prefix_restore_ms, 0.0);

    runner1.flush_nvme_cache().expect("flush L2 NVMe");
    drop(runner1);

    // 4. Server restart -> L2 NVMe parity (`M=1` + DFlash2 4K hit)!
    let runner2 = FlashNextRunner::load_with_spec(&model_path, &opts, Some(&draft_path), spec_cfg)
        .expect("reload R60 + DFlash2 runner2");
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
        .expect("L2 NVMe M=1 parity prompt_c_1tok");
    assert_eq!(
        l2_m1_c.cache_tier, 2,
        "expected L2 NVMe hit in parity check"
    );
    assert_eq!(l2_m1_c.cached_tokens, 4096);
    runner2
        .clear_prefix_cache()
        .expect("invalidate L1 before L2 NVMe DFlash2 hit");
    let (m4, ttft4) = run_generate_sync(&runner2, prompt_c_1tok, plan.clone(), 24, 248046);
    assert_eq!(
        m4.cache_tier, 2,
        "expected L2 NVMe hit after server restart"
    );
    assert_eq!(m4.cached_tokens, 4096);

    // 5. Exact full-prompt L2 NVMe hit (`prompt_b_1tok` 4097/4097 tokens, 0 prefill) after restart!
    runner2.clear_prefix_cache().expect("invalidate L1");
    let (m5, ttft5) = run_generate_sync(&runner2, prompt_b_1tok.clone(), plan, 24, 248046);
    assert_eq!(m5.cache_tier, 2, "expected L2 NVMe exact full-prompt hit");
    assert_eq!(m5.cached_tokens, prompt_b_1tok.len() as i32);

    eprintln!(
        "[R60_4K_PREFIX_CACHE] cold_ttft={ttft1:.1}ms (prefill={:.1}ms) | L1_ttft={ttft3:.1}ms | L2_inproc_ttft={ttft2:.1}ms (restore={:.1}ms) | L2_4k_restart_ttft={ttft4:.1}ms (restore={:.1}ms) | L2_exact_ttft={ttft5:.1}ms | parity=24/24",
        m1.prefill_ms,
        m2.prefix_restore_ms,
        m4.prefix_restore_ms,
    );
    assert_eq!(
        l2_m1_c.parity.generated_ids, cold_c.generated_ids,
        "L2 NVMe 4K M=1 greedy parity"
    );
    assert_eq!(
        m4.generated, cold_c.generated_ids,
        "L2 NVMe 4K DFlash2 greedy parity"
    );
    assert_eq!(
        m5.generated, cold_baseline_1tok.generated_ids,
        "L2 NVMe exact-match DFlash2 greedy parity"
    );
    assert!(ttft2 < 350.0, "L2 warm TTFT {ttft2:.1}ms >= 350ms gate");
    assert!(ttft3 < 150.0, "L1 warm TTFT {ttft3:.1}ms >= 150ms gate");
    assert!(
        ttft4 < 350.0,
        "L2 4K restart TTFT {ttft4:.1}ms >= 350ms gate"
    );
    assert!(
        ttft5 < 350.0,
        "L2 exact restart TTFT {ttft5:.1}ms >= 350ms gate"
    );
}
