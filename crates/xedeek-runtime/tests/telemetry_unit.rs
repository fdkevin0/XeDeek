//! Unit tests for `xedeek-runtime::telemetry` covering histograms, Prometheus/JSON metrics,
//! `RecentPromptTracker`, and `SessionLogger` rotation/pruning.

use std::fs;
use std::path::Path;

use serde_json::{json, Value};
use tempfile::TempDir;
use xedeek_runtime::telemetry::{
    current_utc_date, AtomicHistogram, CompletedRequestRecord, DaemonLifecycleSnapshot,
    DaemonStateKind, HardwareCostMetrics, HostProber, ModelRuntimeInfo, RecentPromptTracker,
    ServerMetrics, SessionLogger, SessionRecord, TelemetryProbePaths, DASHBOARD_HTML,
};

#[test]
fn dashboard_html_is_embedded() {
    assert!(DASHBOARD_HTML.contains("XeDeek Observability"));
    assert!(DASHBOARD_HTML.contains("/api/metrics"));
}

#[test]
fn atomic_histogram_quantiles_and_prometheus() {
    let h = AtomicHistogram::new([0.01, 0.05, 0.1, 0.5, 1.0]);
    h.observe(0.005);
    h.observe(0.02);
    h.observe(0.08);
    h.observe(0.2);
    assert_eq!(h.count(), 4);
    assert!((h.sum() - 0.305).abs() < 1e-6);
    assert_eq!(h.cumulative_buckets(), vec![1, 2, 3, 4, 4, 4]);
    let p50 = h.quantile(0.5);
    assert!((p50 - 0.05).abs() < 1e-6);
}

#[test]
fn server_metrics_prometheus_and_json_roundtrip() {
    let info = ModelRuntimeInfo {
        model_name: "qwen3.8-flash-next".into(),
        max_ctx: 16384,
        hot_cap: 20,
        num_experts: 512,
        moe_quant: "w3a16_g64+w4a16_g128".into(),
        vram_used_bytes: 15_000_000_000,
        vram_cap_bytes: 16_000_000_000,
        dflash2_enabled: true,
    };
    let m = ServerMetrics::new(info, TelemetryProbePaths::default());
    m.begin_request_with_id("req-1", 512, 256);
    m.on_active_tokens_for("req-1", 8, Some(0.1));
    assert_eq!(m.active_requests(), 1);
    assert!((m.active_live_tok_s() - 80.0).abs() < 1e-6);

    m.end_request_with_id(
        "req-1",
        CompletedRequestRecord {
            timestamp: "2026-12-01T00:00:00Z".into(),
            client: "127.0.0.1".into(),
            stream: true,
            prompt_tokens: 512,
            cached_tokens: 256,
            gen_tokens: 32,
            ttft_ms: 42.5,
            decode_tok_s: 84.2,
            accept_rate: 0.75,
            vram_hit_rate: 0.92,
            temperature: 0.6,
            finish_reason: "stop".into(),
            wall_s: 0.45,
            queue_wait_ms: 1.5,
            prefill_ms: 40.0,
            decode_ms: 380.0,
            spec_proposed_tokens: 40,
            spec_accepted_tokens: 24,
            spec_verify_rounds: 8,
            cache_tier: 2,
            host_ram_gb_s: 28.5,
            hw: HardwareCostMetrics {
                nvme_read_bytes: 4096,
                nvme_write_bytes: 1024,
                majflt: 1,
                ddr5_read_bytes: 64_000_000,
                pcie_h2d_bytes: 512_000,
                pcie_d2h_bytes: 65_536,
                gpu_bcs_busy_ratio: 0.25,
                vram_read_bytes: 128_000_000,
                gpu_ccs_busy_ratio: 0.85,
                gpu_joules: 16.0,
                cpu_utime_ms: 120.0,
                cpu_stime_ms: 30.0,
                cpu_nivcsw: 4,
                cpu_dominated_layers_pct: 12.5,
                itl_p95_ms: 18.0,
                max_stall_ms: 24.5,
                batch_cold_dedup_ratio: 1.5,
                accept_len_hist: [1, 2, 3, 2, 0, 0, 0, 0, 0],
                eplb_hits_before_eviction: 14.5,
                spin_wait_fallback_rate: 0.05,
            },
            ..Default::default()
        },
    );

    assert_eq!(m.active_requests(), 0);
    let prom = m.render_prometheus();
    assert!(prom.contains("xedeek_model_info{model=\"qwen3.8-flash-next\""));
    assert!(prom
        .contains("xedeek_requests_total{model=\"qwen3.8-flash-next\",finish_reason=\"stop\"} 1"));
    assert!(prom.contains(
        "xedeek_prefix_cache_tier_hits_total{model=\"qwen3.8-flash-next\",tier=\"l2\"} 1"
    ));
    assert!(
        prom.contains("xedeek_time_to_first_token_seconds_count{model=\"qwen3.8-flash-next\"} 1")
    );
    assert!(
        prom.contains("xedeek_inter_token_latency_seconds_count{model=\"qwen3.8-flash-next\"} 0")
    );
    assert!(prom.contains("xedeek_request_prompt_tokens_count{model=\"qwen3.8-flash-next\"} 1"));
    assert!(prom.contains("xedeek_request_generation_tokens_count{model=\"qwen3.8-flash-next\"} 1"));
    assert!(
        prom.contains("xedeek_spec_accept_length_total{model=\"qwen3.8-flash-next\",len=\"0\"} 1")
    );
    assert!(
        prom.contains("xedeek_spec_accept_length_total{model=\"qwen3.8-flash-next\",len=\"1\"} 2")
    );
    assert!(
        prom.contains("xedeek_spec_accept_length_total{model=\"qwen3.8-flash-next\",len=\"2\"} 3")
    );
    assert!(
        prom.contains("xedeek_spec_accept_length_total{model=\"qwen3.8-flash-next\",len=\"3\"} 2")
    );
    assert!(prom.contains("xedeek_kv_cache_usage_ratio{model=\"qwen3.8-flash-next\"} 0"));
    assert!(prom.contains("xedeek_nvme_read_bytes_total 4096"));
    assert!(prom.contains("xedeek_nvme_write_bytes_total 1024"));
    assert!(prom.contains("xedeek_majflt_total 1"));
    assert!(prom.contains("xedeek_ddr5_read_bytes_total 64000000"));
    assert!(prom.contains("xedeek_pcie_h2d_bytes_total 512000"));
    assert!(prom.contains("xedeek_pcie_d2h_bytes_total 65536"));
    assert!(prom.contains("xedeek_vram_read_bytes_total 128000000"));
    assert!(prom.contains("xedeek_cpu_nivcsw_total 4"));
    assert!(prom.contains("xedeek_cpu_dominated_layers_pct 12.5"));
    assert!(prom.contains("xedeek_max_stall_milliseconds 24.5"));
    assert!(prom.contains("xedeek_batch_cold_dedup_ratio 1.5"));
    assert!(prom.contains("xedeek_eplb_hits_before_eviction 14.5"));
    assert!(prom.contains("xedeek_spin_wait_fallback_ratio 0.05"));

    let js = m.render_json();
    assert_eq!(js["runtime"]["model_name"], "qwen3.8-flash-next");
    assert_eq!(js["requests"]["total"], 1);
    assert_eq!(js["requests"]["stop"], 1);
    assert_eq!(js["cache_tiers"]["l2"], 1);
    assert_eq!(js["recent_requests"].as_array().unwrap().len(), 1);
    assert_eq!(js["cost_per_token"]["gpu_joules_per_tok"], 0.5);
    assert_eq!(js["cost_per_token"]["vram_read_bytes_per_tok"], 4_000_000.0);
    assert_eq!(js["physics"]["cpu_dominated_layers_pct"], 12.5);
    assert_eq!(js["physics"]["max_stall_ms"], 24.5);
    assert_eq!(js["physics"]["eplb_hits_before_eviction"], 14.5);
    assert_eq!(
        js["recent_requests"][0]["hw"]["per_token"]["ddr5_read_bytes"],
        2_000_000.0
    );
}

#[test]
fn dashboard_json_exposes_uncontaminated_last_ms_per_step_and_waterfall_ms_last() {
    let m = ServerMetrics::new(ModelRuntimeInfo::default(), TelemetryProbePaths::default());

    // Slow cold warmup request (120 ms/step across 4 rounds).
    m.end_request_with_id(
        "req-cold",
        CompletedRequestRecord {
            spec_verify_rounds: 4,
            ms_per_step: 120.0,
            decode_ms: 480.0,
            route_wait_ms: 80.0,
            cpu_cold_ms: 200.0,
            draft_ms: 40.0,
            lm_head_ms: 80.0,
            commit_ms: 40.0,
            submit_gap_ms: 40.0,
            ..Default::default()
        },
    );

    // Fast steady-state request (50 ms/step across 10 rounds).
    m.end_request_with_id(
        "req-hot",
        CompletedRequestRecord {
            spec_verify_rounds: 10,
            ms_per_step: 50.0,
            decode_ms: 500.0,
            route_wait_ms: 50.0,
            cpu_cold_ms: 150.0,
            draft_ms: 100.0,
            lm_head_ms: 100.0,
            commit_ms: 50.0,
            submit_gap_ms: 50.0,
            ..Default::default()
        },
    );

    let js = m.render_json();
    assert_eq!(js["last_ms_per_step"], 50.0);
    assert_eq!(js["waterfall_ms_last"]["route_wait"], 5.0);
    assert_eq!(js["waterfall_ms_last"]["cpu_cold"], 15.0);
    assert_eq!(js["waterfall_ms_last"]["draft"], 10.0);
    assert_eq!(js["waterfall_ms_last"]["lm_head"], 10.0);
    assert_eq!(js["waterfall_ms_last"]["commit"], 5.0);
    assert_eq!(js["waterfall_ms_last"]["submit_gap"], 5.0);
    assert_eq!(js["waterfall_ms_last"]["total_step"], 50.0);
    // Cumulative waterfall_ms remains backwards-compatible across all requests: (480 + 500) / 14 = 70.0.
    assert_eq!(js["waterfall_ms"]["total_step"], 70.0);
}

#[test]
fn recent_prompt_tracker_lcp_and_sliding_window() {
    let tracker = RecentPromptTracker::new();
    let p1 = [10, 20, 30, 40, 50];
    let r1 = tracker.match_and_record(&p1, 0);
    assert!(!r1.had_history);
    assert_eq!(r1.best_lcp, 0);
    assert_eq!(r1.first_diff_pos, None);

    let p2 = [10, 20, 30, 99, 50];
    let r2 = tracker.match_and_record(&p2, 0);
    assert!(r2.had_history);
    assert_eq!(r2.best_lcp, 3);
    assert_eq!(r2.first_diff_pos, Some(3));

    let r_exact = tracker.match_and_record(&p1, 0);
    assert_eq!(r_exact.best_lcp, 5);
    assert_eq!(r_exact.first_diff_pos, None);

    let sys: Vec<i32> = (1000..1020).collect();
    let old_turn: Vec<i32> = (2000..2320).collect();
    let mut full = sys.clone();
    full.extend_from_slice(&old_turn);
    let _ = tracker.match_and_record(&full, sys.len());

    let mut dropped = sys.clone();
    dropped.extend_from_slice(&old_turn[40..]);
    let r_slide = tracker.match_and_record(&dropped, sys.len());
    assert_eq!(r_slide.sliding_window_dropped_toks, Some(40));

    for i in 0..24 {
        let _ = tracker.match_and_record(&[i + 1, i + 100, i + 200], 0);
    }
    assert_eq!(tracker.len(), RecentPromptTracker::MAX_ENTRIES);
}

#[test]
fn session_logger_async_write_rotation_and_cross_day_pruning() {
    let disabled = SessionLogger::disabled();
    assert!(!disabled.enabled());
    assert!(!disabled.enqueue("{\"x\":1}".into()));

    let tmp = TempDir::new().unwrap();
    let log_dir = tmp.path().join("logs");
    {
        let logger = SessionLogger::new(&log_dir, 512);
        assert!(logger.enabled());
        let rec = SessionRecord {
            req_id: "chatcmpl-1".into(),
            ts: "2026-12-01T00:00:00Z".into(),
            client_ip: "127.0.0.1".into(),
            model: "xedeek".into(),
            stream: false,
            request: json!({"messages": []}),
            response: json!({"content": "hi"}),
            cache_debug: json!({"cached_tokens": 0}),
            metrics: json!({"ttft_ms": 12.5}),
        };
        assert!(logger.log_value(&rec));
        for i in 0..12 {
            assert!(logger.log_value(&json!({
                "req_id": format!("chatcmpl-rot-{i}"),
                "payload": "x".repeat(110),
            })));
        }
        logger.flush();
        assert_eq!(logger.written_count(), 13);
        assert!(logger.rotation_count() >= 1);
    }

    let today = current_utc_date();
    let active = log_dir.join(format!("sessions-{today}.jsonl"));
    let rot1 = log_dir.join(format!("sessions-{today}.jsonl.1"));
    assert!(active.exists());
    assert!(rot1.exists());
    for line in fs::read_to_string(&active).unwrap().lines() {
        let parsed: Value = serde_json::from_str(line).unwrap();
        assert!(parsed.is_object());
    }

    let tmp_prune = TempDir::new().unwrap();
    let pdir = tmp_prune.path();
    let write_dummy = |name: &str| {
        fs::write(pdir.join(name), vec![b'a'; 200]).unwrap();
    };
    write_dummy("sessions-2020-01-01.jsonl.1");
    write_dummy("sessions-2020-01-01.jsonl");
    write_dummy("sessions-2020-01-02.jsonl.2");
    write_dummy("sessions-2020-01-02.jsonl.1");
    write_dummy("sessions-2020-01-02.jsonl");
    let today_rot2 = format!("sessions-{today}.jsonl.2");
    write_dummy(&today_rot2);

    {
        let logger = SessionLogger::new(pdir, 500);
        assert!(logger.log_value(&json!({"req_id": "cross-day-1"})));
        logger.flush();
    }
    assert!(Path::new(&pdir.join(format!("sessions-{today}.jsonl"))).exists());
    assert!(pdir.join(&today_rot2).exists());
    assert!(pdir.join("sessions-2020-01-02.jsonl").exists());
    assert!(!pdir.join("sessions-2020-01-02.jsonl.1").exists());
    assert!(!pdir.join("sessions-2020-01-01.jsonl").exists());
}

#[test]
fn proc_and_xe_fdinfo_probe_fixtures_verify_nivcsw_and_gtt_spill() {
    let tmp = TempDir::new().unwrap();
    let root = tmp.path();
    let fdinfo_dir = root.join("fdinfo");
    let task_dir = root.join("task");
    let hwmon_dir = root.join("hwmon/hwmon0");
    let drm_dir = root.join("drm");
    fs::create_dir_all(&fdinfo_dir).unwrap();
    fs::create_dir_all(task_dir.join("100")).unwrap();
    fs::create_dir_all(task_dir.join("101")).unwrap();
    fs::create_dir_all(&hwmon_dir).unwrap();
    fs::create_dir_all(&drm_dir).unwrap();

    fs::write(
        root.join("meminfo"),
        "MemTotal: 65536000 kB\nMemAvailable: 32768000 kB\nCached: 8192000 kB\n",
    )
    .unwrap();
    fs::write(root.join("io"), "read_bytes: 1000\nwrite_bytes: 200\n").unwrap();
    fs::write(
        root.join("stat"),
        "100 (xedeek (worker)) S 1 100 100 0 -1 4194304 50 0 2 0 10 3 0 0 20 0 2 0 1000 0 0\n",
    )
    .unwrap();
    fs::write(
        task_dir.join("100/status"),
        "Name:\txedeek\nvoluntary_ctxt_switches:\t5\nnonvoluntary_ctxt_switches:\t2\n",
    )
    .unwrap();
    fs::write(
        task_dir.join("101/status"),
        "Name:\tmoe-1\nvoluntary_ctxt_switches:\t9\nnonvoluntary_ctxt_switches:\t11\n",
    )
    .unwrap();
    fs::write(
        fdinfo_dir.join("9"),
        "drm-client-id:\t42\ndrm-total-vram0:\t15074016 KiB\ndrm-resident-vram0:\t15074016 KiB\ndrm-resident-gtt:\t3331192 KiB\ndrm-resident-system:\t0 KiB\ndrm-cycles-ccs:\t1000\ndrm-total-cycles-ccs:\t2000\ndrm-cycles-bcs:\t100\ndrm-total-cycles-bcs:\t2000\n",
    )
    .unwrap();
    fs::write(hwmon_dir.join("name"), "xe\n").unwrap();
    fs::write(hwmon_dir.join("energy1_label"), "pkg\n").unwrap();
    fs::write(hwmon_dir.join("energy1_input"), "50000000\n").unwrap();

    let paths = TelemetryProbePaths {
        meminfo_path: root.join("meminfo"),
        proc_io_path: root.join("io"),
        proc_stat_path: root.join("stat"),
        proc_task_dir: task_dir.clone(),
        proc_status_path: root.join("status_fallback"),
        fdinfo_dir: fdinfo_dir.clone(),
        drm_class_dir: drm_dir,
        hwmon_class_dir: root.join("hwmon"),
    };

    let prober = HostProber::new(paths);
    let ht_healthy = prober.sample(true);
    assert_eq!(ht_healthy.drm_gtt_spill_mb, Some(0.0));
    assert_eq!(ht_healthy.gpu_vram_total_bytes, Some(15_074_016 * 1024));
    assert_eq!(ht_healthy.disk_write_bytes_total, 200);

    let snap_start = prober.snapshot_request();
    assert_eq!(snap_start.nivcsw, 13);

    fs::write(root.join("io"), "read_bytes: 9192\nwrite_bytes: 1224\n").unwrap();
    fs::write(
        root.join("stat"),
        "100 (xedeek (worker)) S 1 100 100 0 -1 4194304 50 0 5 0 14 5 0 0 20 0 2 0 1000 0 0\n",
    )
    .unwrap();
    fs::write(
        task_dir.join("101/status"),
        "Name:\tmoe-1\nvoluntary_ctxt_switches:\t9\nnonvoluntary_ctxt_switches:\t19\n",
    )
    .unwrap();
    fs::write(
        fdinfo_dir.join("9"),
        "drm-client-id:\t42\ndrm-total-vram0:\t15074016 KiB\ndrm-resident-vram0:\t15072992 KiB\ndrm-resident-gtt:\t3331192 KiB\ndrm-resident-system:\t1024 KiB\ndrm-cycles-ccs:\t1800\ndrm-total-cycles-ccs:\t3000\ndrm-cycles-bcs:\t300\ndrm-total-cycles-bcs:\t3000\n",
    )
    .unwrap();
    fs::write(hwmon_dir.join("energy1_input"), "62500000\n").unwrap();

    let snap_end = prober.snapshot_request();
    let delta = snap_end.delta_since(&snap_start);
    assert_eq!(delta.nvme_read_bytes, 8192);
    assert_eq!(delta.nvme_write_bytes, 1024);
    assert_eq!(delta.majflt, 3);
    assert!((delta.cpu_utime_ms - 40.0).abs() < 1e-6);
    assert!((delta.cpu_stime_ms - 20.0).abs() < 1e-6);
    assert_eq!(delta.cpu_nivcsw, 8);
    assert!((delta.gpu_ccs_busy_ratio - 0.8).abs() < 1e-6);
    assert!((delta.gpu_bcs_busy_ratio - 0.2).abs() < 1e-6);
    assert!((delta.gpu_joules - 12.5).abs() < 1e-6);

    let ht_spilled = prober.sample(true);
    assert!((ht_spilled.drm_gtt_spill_mb.unwrap() - 2.0).abs() < 1e-6);
    assert!((ht_spilled.gpu_bcs_busy_ratio.unwrap() - 0.2).abs() < 1e-6);
}

#[test]
fn dashboard_json_exposes_prewarm_complete_flag() {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;
    use xedeek_runtime::telemetry::RuntimeStatus;

    let prewarm = Arc::new(AtomicBool::new(true));
    let prewarm_reader = Arc::clone(&prewarm);
    let metrics = ServerMetrics::with_status_provider(
        ModelRuntimeInfo::default(),
        TelemetryProbePaths::default(),
        move || RuntimeStatus {
            prewarm_complete: prewarm_reader.load(Ordering::Relaxed),
            session_log_dropped: 0,
        },
    );
    assert!(metrics.prewarm_complete());
    assert_eq!(
        metrics.render_json()["prewarm_complete"],
        serde_json::json!(true)
    );

    prewarm.store(false, Ordering::Relaxed);
    assert!(!metrics.prewarm_complete());
    assert_eq!(
        metrics.render_json()["prewarm_complete"],
        serde_json::json!(false)
    );

    prewarm.store(true, Ordering::Relaxed);
    assert!(metrics.prewarm_complete());
    assert_eq!(
        metrics.render_json()["prewarm_complete"],
        serde_json::json!(true)
    );
}

#[test]
fn telemetry_probe_paths_for_pid_and_host_only() {
    use std::path::PathBuf;

    let pid_paths = TelemetryProbePaths::for_pid(4242);
    assert_eq!(pid_paths.meminfo_path, PathBuf::from("/proc/meminfo"));
    assert_eq!(pid_paths.proc_io_path, PathBuf::from("/proc/4242/io"));
    assert_eq!(pid_paths.proc_stat_path, PathBuf::from("/proc/4242/stat"));
    assert_eq!(pid_paths.proc_task_dir, PathBuf::from("/proc/4242/task"));
    assert_eq!(
        pid_paths.proc_status_path,
        PathBuf::from("/proc/4242/status")
    );
    assert_eq!(pid_paths.fdinfo_dir, PathBuf::from("/proc/4242/fdinfo"));
    assert_eq!(pid_paths.drm_class_dir, PathBuf::from("/sys/class/drm"));
    assert_eq!(pid_paths.hwmon_class_dir, PathBuf::from("/sys/class/hwmon"));

    let host_only = TelemetryProbePaths::host_only();
    assert_eq!(host_only.meminfo_path, PathBuf::from("/proc/meminfo"));
    assert!(host_only.proc_io_path.as_os_str().is_empty());
    assert!(host_only.proc_stat_path.as_os_str().is_empty());
    assert!(host_only.proc_task_dir.as_os_str().is_empty());
    assert!(host_only.proc_status_path.as_os_str().is_empty());
    assert!(host_only.fdinfo_dir.as_os_str().is_empty());
    assert_eq!(host_only.drm_class_dir, PathBuf::from("/sys/class/drm"));
    assert_eq!(host_only.hwmon_class_dir, PathBuf::from("/sys/class/hwmon"));

    // Verify host-only probing reports RAM + GPU hwmon sensors cleanly without any process paths.
    let tmp = TempDir::new().unwrap();
    let root = tmp.path();
    let hwmon_dir = root.join("hwmon/hwmon0");
    fs::create_dir_all(&hwmon_dir).unwrap();
    fs::write(
        root.join("meminfo"),
        "MemTotal: 65536000 kB\nMemAvailable: 50000000 kB\nCached: 4096000 kB\n",
    )
    .unwrap();
    fs::write(hwmon_dir.join("name"), "xe\n").unwrap();
    fs::write(hwmon_dir.join("temp1_label"), "pkg\n").unwrap();
    fs::write(hwmon_dir.join("temp1_input"), "41500\n").unwrap();
    fs::write(hwmon_dir.join("energy1_label"), "pkg\n").unwrap();
    fs::write(hwmon_dir.join("energy1_input"), "12000000\n").unwrap();

    let mut fixture_host_only = TelemetryProbePaths::host_only();
    fixture_host_only.meminfo_path = root.join("meminfo");
    fixture_host_only.drm_class_dir = root.join("drm_missing");
    fixture_host_only.hwmon_class_dir = root.join("hwmon");

    let prober = HostProber::new(fixture_host_only);
    let ht = prober.sample(true);
    assert_eq!(ht.mem_total_bytes, 65_536_000 * 1024);
    assert_eq!(ht.mem_available_bytes, 50_000_000 * 1024);
    assert_eq!(ht.gpu_temp_pkg_c, Some(41.5));
    assert_eq!(ht.gpu_energy_joules_total, Some(12.0));
    assert_eq!(ht.gpu_vram_resident_bytes, None);
    assert_eq!(ht.disk_read_bytes_total, 0);
}

#[test]
fn server_metrics_session_started_and_stopped_lifecycle() {
    use std::sync::atomic::{AtomicBool, Ordering};
    use std::sync::Arc;
    use xedeek_runtime::telemetry::RuntimeStatus;

    let metrics = ServerMetrics::with_status_provider(
        ModelRuntimeInfo::default(),
        TelemetryProbePaths::host_only(),
        || RuntimeStatus {
            prewarm_complete: false,
            session_log_dropped: 7,
        },
    );
    assert!(!metrics.prewarm_complete());
    assert_eq!(metrics.probe_paths(), TelemetryProbePaths::host_only());

    let session_prewarm = Arc::new(AtomicBool::new(false));
    let probe_reader = Arc::clone(&session_prewarm);
    let info = ModelRuntimeInfo {
        model_name: "qwen3.5-35b-a3b".into(),
        max_ctx: 32768,
        hot_cap: 16,
        num_experts: 256,
        moe_quant: "w4a16_g128".into(),
        vram_used_bytes: 12_000_000_000,
        vram_cap_bytes: 16_000_000_000,
        dflash2_enabled: true,
    };

    metrics.on_session_started(
        info.clone(),
        Some(12345),
        Some(Arc::new(move || probe_reader.load(Ordering::Relaxed))),
    );
    assert_eq!(metrics.runtime_info(), info);
    assert_eq!(metrics.probe_paths(), TelemetryProbePaths::for_pid(12345));
    assert!(!metrics.prewarm_complete());

    session_prewarm.store(true, Ordering::Relaxed);
    assert!(metrics.prewarm_complete());
    let js_started = metrics.render_json();
    assert_eq!(js_started["prewarm_complete"], json!(true));
    assert_eq!(
        js_started["counters"]["session_log_dropped_total"],
        json!(7)
    );

    // Add a stale in-flight request and ensure on_session_stopped cleans everything up.
    metrics.begin_request_with_id("stale-req", 128, 32);
    metrics.on_active_tokens_for("stale-req", 4, Some(0.1));
    assert_eq!(metrics.active_requests(), 1);

    metrics.on_session_stopped();
    assert_eq!(metrics.active_requests(), 0);
    assert_eq!(metrics.active_live_tok_s(), 0.0);
    assert_eq!(metrics.probe_paths(), TelemetryProbePaths::host_only());
    assert!(!metrics.prewarm_complete());
    let stopped_info = metrics.runtime_info();
    assert_eq!(stopped_info.model_name, "");
    assert_eq!(stopped_info.max_ctx, 0);
    assert_eq!(stopped_info.vram_used_bytes, 0);
    assert!(!stopped_info.dflash2_enabled);

    // Starting an in-process session (runner_pid = None) binds default /proc/self/* paths.
    metrics.on_session_started(info, None, None);
    assert_eq!(metrics.probe_paths(), TelemetryProbePaths::default());
}

#[test]
fn daemon_lifecycle_json_and_prometheus_output() {
    assert_eq!(DaemonStateKind::Unloaded.as_str(), "unloaded");
    assert_eq!(DaemonStateKind::Loading.as_str(), "loading");
    assert_eq!(DaemonStateKind::Ready.as_str(), "ready");
    assert_eq!(DaemonStateKind::Draining.as_str(), "draining");
    assert_eq!(DaemonStateKind::Unloading.as_str(), "unloading");
    assert_eq!(DaemonStateKind::Failed.as_str(), "failed");
    assert_eq!(DaemonStateKind::Draining.to_string(), "draining");

    let rt_json = serde_json::to_string(&DaemonStateKind::Loading).unwrap();
    assert_eq!(rt_json, "\"loading\"");
    let rt_parsed: DaemonStateKind = serde_json::from_str(&rt_json).unwrap();
    assert_eq!(rt_parsed, DaemonStateKind::Loading);

    let metrics = ServerMetrics::new(
        ModelRuntimeInfo::default(),
        TelemetryProbePaths::host_only(),
    );

    // Default state is Unloaded with gpu_idle = true.
    let js_unloaded = metrics.render_json();
    assert_eq!(js_unloaded["daemon"]["state"], "unloaded");
    assert_eq!(js_unloaded["daemon"]["active_model"], Value::Null);
    assert_eq!(js_unloaded["daemon"]["gpu_idle"], json!(true));
    let prom_unloaded = metrics.render_prometheus();
    assert!(prom_unloaded.contains("xedeek_daemon_state{state=\"unloaded\"} 1"));
    assert!(prom_unloaded.contains("xedeek_daemon_state{state=\"ready\"} 0"));
    assert!(prom_unloaded.contains("xedeek_daemon_gpu_idle 1"));

    // Transition to Loading.
    let loading = DaemonLifecycleSnapshot {
        state: DaemonStateKind::Loading,
        active_model: None,
        target_model: Some("qwen3.5-35b-a3b".into()),
        loading_stage: Some("loading_weights".into()),
        runner_pid: Some(9876),
        gpu_idle: false,
        keep_alive_remaining_s: None,
        last_error: None,
    };
    metrics.set_daemon_lifecycle(loading.clone());
    assert_eq!(metrics.daemon_lifecycle(), loading);
    let js_loading = metrics.render_json();
    assert_eq!(js_loading["daemon"]["state"], "loading");
    assert_eq!(js_loading["daemon"]["target_model"], "qwen3.5-35b-a3b");
    assert_eq!(js_loading["daemon"]["loading_stage"], "loading_weights");
    assert_eq!(js_loading["daemon"]["runner_pid"], 9876);
    assert_eq!(js_loading["daemon"]["gpu_idle"], json!(false));

    // Transition to Ready with keep-alive timer armed.
    metrics.set_daemon_lifecycle(DaemonLifecycleSnapshot {
        state: DaemonStateKind::Ready,
        active_model: Some("qwen3.5-35b-a3b".into()),
        target_model: None,
        loading_stage: None,
        runner_pid: Some(9876),
        gpu_idle: false,
        keep_alive_remaining_s: Some(300),
        last_error: None,
    });
    let prom_ready = metrics.render_prometheus();
    assert!(prom_ready.contains("xedeek_daemon_state{state=\"ready\"} 1"));
    assert!(prom_ready.contains("xedeek_daemon_state{state=\"loading\"} 0"));
    assert!(prom_ready.contains("xedeek_daemon_gpu_idle 0"));
    assert!(prom_ready.contains("xedeek_daemon_keep_alive_remaining_seconds 300"));

    // Transition to Failed with error message.
    // Raw internal diagnostics stay on the UDS snapshot (`daemon_lifecycle()`), while the
    // public TCP JSON payload (`render_json()`) redacts `last_error` to avoid leaking host paths.
    metrics.set_daemon_lifecycle(DaemonLifecycleSnapshot {
        state: DaemonStateKind::Failed,
        active_model: None,
        target_model: Some("broken-model".into()),
        loading_stage: None,
        runner_pid: None,
        gpu_idle: true,
        keep_alive_remaining_s: None,
        last_error: Some("failed to open /srv/models/secret/model.safetensors (OOM 137)".into()),
    });
    assert_eq!(
        metrics.daemon_lifecycle().last_error.as_deref(),
        Some("failed to open /srv/models/secret/model.safetensors (OOM 137)")
    );
    let js_failed = metrics.render_json();
    assert_eq!(js_failed["daemon"]["state"], "failed");
    assert_eq!(
        js_failed["daemon"]["last_error"],
        xedeek_runtime::telemetry::REDACTED_DAEMON_ERROR
    );
    assert!(!js_failed.to_string().contains("/srv/models/secret"));
    let prom_failed = metrics.render_prometheus();
    assert!(prom_failed.contains("xedeek_daemon_state{state=\"failed\"} 1"));
    assert!(prom_failed.contains("xedeek_daemon_state{state=\"ready\"} 0"));
}

#[test]
fn dashboard_html_supports_daemon_lifecycle_states() {
    assert!(DASHBOARD_HTML.contains("daemon-err-banner"));
    assert!(DASHBOARD_HTML.contains("UNLOADED"));
    assert!(DASHBOARD_HTML.contains("LOADING"));
    assert!(DASHBOARD_HTML.contains("DRAINING"));
    assert!(DASHBOARD_HTML.contains("READY"));
    assert!(DASHBOARD_HTML.contains("IDLE (gt-c0)"));
    assert!(DASHBOARD_HTML.contains("FAILED"));
    assert!(DASHBOARD_HTML.contains("0 MiB (unloaded)"));
    assert!(DASHBOARD_HTML.contains("http_503"));
}

#[test]
fn http_503_rejection_and_session_stop_last_gauge_reset() {
    let metrics = ServerMetrics::new(
        ModelRuntimeInfo::default(),
        TelemetryProbePaths::host_only(),
    );
    metrics.record_http_rejection(400);
    metrics.record_http_rejection(429);
    metrics.record_http_rejection(503);
    metrics.record_http_rejection(503);

    metrics.end_request_with_id(
        "r1",
        CompletedRequestRecord {
            ttft_ms: 55.0,
            decode_tok_s: 90.0,
            accept_rate: 0.8,
            vram_hit_rate: 0.91,
            decode_vram_hit_rate: 0.92,
            prefill_vram_hit_rate: 0.88,
            avg_k: 5.0,
            tokens_per_step: 4.0,
            spec_verify_rounds: 4,
            decode_promotions: 2,
            adaptive_k_rls_slope_ms: 2.5,
            l3_prefetch_recall: 0.75,
            host_ram_gb_s: 31.0,
            hw: HardwareCostMetrics {
                cpu_dominated_layers_pct: 18.0,
                itl_p95_ms: 14.0,
                max_stall_ms: 22.0,
                batch_cold_dedup_ratio: 1.4,
                eplb_hits_before_eviction: 9.0,
                spin_wait_fallback_rate: 0.1,
                ..Default::default()
            },
            ..Default::default()
        },
    );

    let prom = metrics.render_prometheus();
    assert!(prom.contains("xedeek_http_rejections_total{code=\"400\"} 1"));
    assert!(prom.contains("xedeek_http_rejections_total{code=\"429\"} 1"));
    assert!(prom.contains("xedeek_http_rejections_total{code=\"503\"} 2"));

    let js = metrics.render_json();
    assert_eq!(js["rejections"]["http_400"], 1);
    assert_eq!(js["rejections"]["http_429"], 1);
    assert_eq!(js["rejections"]["http_503"], 2);
    assert!(js["host"].get("gpu_vram_total_bytes").is_none());
    assert!(js["counters"].get("requests_by_finish").is_none());
    assert!(js["counters"].get("http_rejections").is_none());
    assert!(js["counters"].get("l3_hits_total").is_none());
    assert!(js.get("queued_requests").is_none());

    // Stopping the model session must reset all per-request last_* gauges.
    metrics.on_session_stopped();
    let js_stopped = metrics.render_json();
    assert_eq!(js_stopped["last"]["ttft_ms"], 0.0);
    assert_eq!(js_stopped["last"]["decode_tok_s"], 0.0);
    assert_eq!(js_stopped["last"]["accept_rate"], 0.0);
    assert_eq!(js_stopped["last"]["vram_hit_rate"], Value::Null);
    assert_eq!(js_stopped["last"]["eplb_swaps_per_round"], 0.0);
    assert_eq!(js_stopped["last"]["adaptive_k_rls_slope_ms"], 0.0);
    assert_eq!(js_stopped["last"]["l3_prefetch_recall_ratio"], Value::Null);
    assert_eq!(
        js_stopped["physics"]["cpu_dominated_layers_pct"],
        Value::Null
    );
    assert_eq!(js_stopped["physics"]["max_stall_ms"], 0.0);
    assert_eq!(js_stopped["physics"]["host_ram_gb_s"], 0.0);
    assert_eq!(
        js_stopped["physics"]["eplb_hits_before_eviction"],
        Value::Null
    );
    assert_eq!(
        js_stopped["physics"]["spin_wait_fallback_rate"],
        Value::Null
    );
}

#[test]
fn drm_sysfs_probe_finds_cards_beyond_card3_and_exports_helpers() {
    use xedeek_runtime::telemetry::{format_utc_rfc3339, parse_drm_fdinfo_size, probe_drm_fdinfo};

    assert_eq!(format_utc_rfc3339(0), "1970-01-01T00:00:00Z");
    assert_eq!(format_utc_rfc3339(1_700_000_000), "2023-11-14T22:13:20Z");
    assert_eq!(parse_drm_fdinfo_size("512 MiB"), Some(512 * 1024 * 1024));
    assert_eq!(parse_drm_fdinfo_size("1024 KiB"), Some(1024 * 1024));
    assert_eq!(parse_drm_fdinfo_size("bad unit"), None);

    let tmp = TempDir::new().unwrap();
    let root = tmp.path();
    let freq_dir = root.join("drm/card7/device/tile0/gt0/freq0");
    fs::create_dir_all(freq_dir.join("throttle")).unwrap();
    fs::write(freq_dir.join("act_freq"), "2400\n").unwrap();
    fs::write(freq_dir.join("throttle/status"), "1\n").unwrap();

    let fdinfo_dir = root.join("fdinfo");
    fs::create_dir_all(&fdinfo_dir).unwrap();
    fs::write(
        fdinfo_dir.join("3"),
        "drm-client-id:\t7\ndrm-resident-gtt:\t2048 KiB\n",
    )
    .unwrap();
    let agg = probe_drm_fdinfo(&fdinfo_dir);
    assert_eq!(agg.gtt_resident_bytes, Some(2048 * 1024));

    let mut paths = TelemetryProbePaths::host_only();
    paths.meminfo_path = root.join("missing_meminfo");
    paths.drm_class_dir = root.join("drm");
    paths.hwmon_class_dir = root.join("missing_hwmon");
    let prober = HostProber::new(paths);
    let ht = prober.sample(true);
    assert_eq!(ht.gpu_clock_mhz, Some(2400));
    assert_eq!(ht.gpu_throttled, Some(1));
}

#[test]
fn session_logger_does_not_increment_written_count_when_open_fails() {
    let tmp = TempDir::new().unwrap();
    let log_dir = tmp.path().join("logs");
    let logger = SessionLogger::new(&log_dir, 4096);
    assert!(logger.enabled());

    // Place a directory at the exact daily log filename so OpenOptions::open fails cleanly.
    let today = current_utc_date();
    fs::create_dir(log_dir.join(format!("sessions-{today}.jsonl"))).unwrap();

    assert!(logger.enqueue("{\"req_id\":\"fail-open\"}".into()));
    logger.flush();
    assert_eq!(logger.written_count(), 0);
}

#[test]
fn model_swap_resets_session_metrics_and_preserves_process_counters() {
    let info_a = ModelRuntimeInfo {
        model_name: "model-alpha".into(),
        max_ctx: 8192,
        ..Default::default()
    };
    let info_b = ModelRuntimeInfo {
        model_name: "model-beta".into(),
        max_ctx: 16384,
        ..Default::default()
    };
    let m = ServerMetrics::new(info_a.clone(), TelemetryProbePaths::host_only());

    // Record daemon-level rejections before/during model A.
    m.record_http_rejection(400);
    m.record_http_rejection(503);

    // Record a completed request under model A (including ITL, token counts, spec accept lengths).
    m.begin_request_with_id("req-a1", 512, 128);
    m.on_active_tokens_for("req-a1", 1, None);
    m.on_active_tokens_for("req-a1", 1, None);
    m.end_request_with_id(
        "req-a1",
        CompletedRequestRecord {
            prompt_tokens: 512,
            cached_tokens: 128,
            gen_tokens: 64,
            ttft_ms: 85.0,
            prefill_ms: 40.0,
            decode_ms: 1200.0,
            tpot_ms: 35.0,
            decode_tok_s: 28.5,
            wall_s: 1.3,
            queue_wait_ms: 15.0,
            finish_reason: "stop".into(),
            spec_proposed_tokens: 20,
            spec_accepted_tokens: 14,
            spec_verify_rounds: 5,
            cache_tier: 1,
            k_hist: [0, 0, 0, 0, 5, 0, 0, 0, 0],
            hw: HardwareCostMetrics {
                accept_len_hist: [1, 0, 2, 2, 0, 0, 0, 0, 0],
                vram_read_bytes: 50_000_000,
                ..Default::default()
            },
            ..Default::default()
        },
    );

    let prom_a = m.render_prometheus();
    assert!(
        prom_a.contains("xedeek_requests_total{model=\"model-alpha\",finish_reason=\"stop\"} 1")
    );
    assert!(prom_a.contains("xedeek_time_to_first_token_seconds_count{model=\"model-alpha\"} 1"));
    assert!(prom_a.contains("xedeek_request_prompt_tokens_count{model=\"model-alpha\"} 1"));
    assert!(prom_a.contains("xedeek_request_generation_tokens_count{model=\"model-alpha\"} 1"));
    assert!(prom_a.contains("xedeek_spec_accept_length_total{model=\"model-alpha\",len=\"2\"} 2"));
    assert!(prom_a.contains("xedeek_http_rejections_total{code=\"400\"} 1"));
    assert!(prom_a.contains("xedeek_http_rejections_total{code=\"503\"} 1"));

    // Hot-swap to model B via on_session_started.
    m.on_session_started(info_b, None, None);

    let prom_b = m.render_prometheus();
    assert!(!prom_b.contains("model=\"model-alpha\""));
    assert!(prom_b.contains("xedeek_model_info{model=\"model-beta\""));
    assert!(prom_b.contains("xedeek_requests_total{model=\"model-beta\",finish_reason=\"stop\"} 0"));
    assert!(prom_b.contains("xedeek_prompt_tokens_total{model=\"model-beta\"} 0"));
    assert!(prom_b.contains("xedeek_generated_tokens_total{model=\"model-beta\"} 0"));
    assert!(prom_b.contains("xedeek_spec_proposed_tokens_total{model=\"model-beta\"} 0"));
    assert!(prom_b.contains("xedeek_spec_accept_length_total{model=\"model-beta\",len=\"2\"} 0"));
    assert!(
        prom_b.contains("xedeek_prefix_cache_tier_hits_total{model=\"model-beta\",tier=\"l1\"} 0")
    );
    assert!(prom_b.contains("xedeek_time_to_first_token_seconds_count{model=\"model-beta\"} 0"));
    assert!(prom_b.contains("xedeek_time_per_output_token_seconds_count{model=\"model-beta\"} 0"));
    assert!(prom_b.contains("xedeek_inter_token_latency_seconds_count{model=\"model-beta\"} 0"));
    assert!(prom_b.contains("xedeek_request_duration_seconds_count{model=\"model-beta\"} 0"));
    assert!(prom_b.contains("xedeek_request_queue_time_seconds_count{model=\"model-beta\"} 0"));
    assert!(prom_b.contains("xedeek_request_prefill_time_seconds_count{model=\"model-beta\"} 0"));
    assert!(prom_b.contains("xedeek_request_decode_time_seconds_count{model=\"model-beta\"} 0"));
    assert!(prom_b.contains("xedeek_request_prompt_tokens_count{model=\"model-beta\"} 0"));
    assert!(prom_b.contains("xedeek_request_generation_tokens_count{model=\"model-beta\"} 0"));
    assert!(prom_b.contains("xedeek_vram_read_bytes_total 0"));
    // Process-level HTTP rejections must be preserved across model swaps.
    assert!(prom_b.contains("xedeek_http_rejections_total{code=\"400\"} 1"));
    assert!(prom_b.contains("xedeek_http_rejections_total{code=\"503\"} 1"));

    let js_b = m.render_json();
    assert_eq!(js_b["runtime"]["model_name"], "model-beta");
    assert_eq!(js_b["requests"]["total"], 0);
    assert_eq!(js_b["recent_requests"].as_array().unwrap().len(), 0);
    assert_eq!(js_b["slo"]["ttft_ms"]["p50"], 0.0);
    assert_eq!(js_b["last"]["ttft_ms"], 0.0);
    assert_eq!(js_b["rejections"]["http_400"], 1);
    assert_eq!(js_b["rejections"]["http_503"], 1);

    // Record a request under model B, then verify set_runtime_info with a new model also isolates.
    m.end_request_with_id(
        "req-b1",
        CompletedRequestRecord {
            prompt_tokens: 256,
            gen_tokens: 32,
            ttft_ms: 20.0,
            prefill_ms: 15.0,
            ..Default::default()
        },
    );
    assert_eq!(m.render_json()["requests"]["total"], 1);
    m.set_runtime_info(ModelRuntimeInfo {
        model_name: "model-gamma".into(),
        max_ctx: 4096,
        ..Default::default()
    });
    assert_eq!(m.render_json()["requests"]["total"], 0);
    assert!(m
        .render_prometheus()
        .contains("xedeek_time_to_first_token_seconds_count{model=\"model-gamma\"} 0"));
}

#[test]
fn refined_buckets_token_histograms_accept_len_and_kv_cache_usage_ratio() {
    assert_eq!(
        ServerMetrics::TPOT_BUCKETS,
        [
            0.005, 0.01, 0.0125, 0.015, 0.02, 0.025, 0.03, 0.035, 0.04, 0.05, 0.06, 0.075, 0.1,
            0.25, 0.5
        ]
    );
    assert_eq!(
        ServerMetrics::PHASE_BUCKETS,
        [0.01, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 120.0, 300.0]
    );

    let info = ModelRuntimeInfo {
        model_name: "qwen4-35b".into(),
        max_ctx: 4096,
        ..Default::default()
    };
    let m = ServerMetrics::new(info, TelemetryProbePaths::host_only());

    // Active KV usage with default max_ctx capacity (4096): 1000 prompt + 24 gen = 1024 -> 0.25.
    m.begin_request_with_id("kv-1", 1000, 0);
    m.on_active_tokens_for("kv-1", 24, Some(0.5));
    let prom_active = m.render_prometheus();
    assert!(
        prom_active.contains("xedeek_kv_cache_usage_ratio{model=\"qwen4-35b\"} 0.25"),
        "unexpected active KV ratio in:\n{prom_active}"
    );
    assert_eq!(m.render_json()["active"]["kv_cache_usage_ratio"], 0.25);

    // Setting explicit batch capacity (2 * 4096 = 8192) halves the ratio to 0.125.
    m.set_kv_cache_capacity_tokens(8192);
    assert_eq!(m.render_json()["active"]["kv_cache_usage_ratio"], 0.125);
    assert!(m
        .render_prometheus()
        .contains("xedeek_kv_cache_usage_ratio{model=\"qwen4-35b\"} 0.125"));

    // Complete request with long prefill (90s), 33ms TPOT (30 tok/s), 4096 prompt, 256 gen,
    // and accept_len_hist across 0..=8.
    m.end_request_with_id(
        "kv-1",
        CompletedRequestRecord {
            prompt_tokens: 4096,
            gen_tokens: 256,
            ttft_ms: 95_000.0,
            prefill_ms: 90_000.0,
            decode_ms: 8_415.0,
            tpot_ms: 33.0,
            wall_s: 105.0,
            hw: HardwareCostMetrics {
                accept_len_hist: [2, 3, 4, 5, 6, 7, 8, 9, 10],
                ..Default::default()
            },
            ..Default::default()
        },
    );

    // Record a second request with prefill_ms = 0.0 and ttft_ms = 50.0 to ensure prefill
    // histogram is strictly GPU compute prefill (does NOT fall back to ttft_ms).
    m.end_request_with_id(
        "kv-2",
        CompletedRequestRecord {
            prompt_tokens: 128,
            gen_tokens: 32,
            ttft_ms: 50.0,
            prefill_ms: 0.0,
            ..Default::default()
        },
    );

    let prom = m.render_prometheus();
    assert!(prom.contains("xedeek_kv_cache_usage_ratio{model=\"qwen4-35b\"} 0"));
    assert!(prom.contains(
        "xedeek_time_per_output_token_seconds_bucket{le=\"0.03\",model=\"qwen4-35b\"} 0"
    ));
    assert!(prom.contains(
        "xedeek_time_per_output_token_seconds_bucket{le=\"0.035\",model=\"qwen4-35b\"} 1"
    ));
    assert!(prom.contains(
        "xedeek_time_per_output_token_seconds_bucket{le=\"0.04\",model=\"qwen4-35b\"} 1"
    ));
    assert!(prom.contains(
        "xedeek_time_per_output_token_seconds_bucket{le=\"0.06\",model=\"qwen4-35b\"} 1"
    ));
    assert!(prom.contains(
        "xedeek_time_per_output_token_seconds_bucket{le=\"0.075\",model=\"qwen4-35b\"} 1"
    ));
    assert!(prom
        .contains("xedeek_request_prefill_time_seconds_bucket{le=\"60.0\",model=\"qwen4-35b\"} 0"));
    assert!(prom.contains(
        "xedeek_request_prefill_time_seconds_bucket{le=\"120.0\",model=\"qwen4-35b\"} 1"
    ));
    assert!(prom.contains(
        "xedeek_request_prefill_time_seconds_bucket{le=\"300.0\",model=\"qwen4-35b\"} 1"
    ));
    assert!(prom.contains("xedeek_request_prefill_time_seconds_count{model=\"qwen4-35b\"} 1"));
    assert!(prom.contains("xedeek_time_to_first_token_seconds_count{model=\"qwen4-35b\"} 2"));
    assert!(prom.contains("xedeek_request_prompt_tokens_count{model=\"qwen4-35b\"} 2"));
    assert!(prom.contains("xedeek_request_prompt_tokens_sum{model=\"qwen4-35b\"} 4224"));
    assert!(prom.contains("xedeek_request_generation_tokens_count{model=\"qwen4-35b\"} 2"));
    assert!(prom.contains("xedeek_request_generation_tokens_sum{model=\"qwen4-35b\"} 288"));
    assert!(prom.contains("xedeek_spec_accept_length_total{model=\"qwen4-35b\",len=\"0\"} 2"));
    assert!(prom.contains("xedeek_spec_accept_length_total{model=\"qwen4-35b\",len=\"4\"} 6"));
    assert!(prom.contains("xedeek_spec_accept_length_total{model=\"qwen4-35b\",len=\"8\"} 10"));
}
