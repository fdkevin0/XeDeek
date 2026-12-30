//! Unit tests for `xedeek-runtime::telemetry` covering histograms, Prometheus/JSON metrics,
//! `RecentPromptTracker`, and `SessionLogger` rotation/pruning.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;

use serde_json::{json, Value};
use tempfile::TempDir;
use xedeek_runtime::telemetry::{
    current_utc_date, format_utc_rfc3339, parse_drm_fdinfo_size, probe_drm_fdinfo, AtomicHistogram,
    CompletedRequestRecord, DaemonLifecycleSnapshot, DaemonStateKind, HostProber, ModelRuntimeInfo,
    RecentPromptTracker, RuntimeStatus, ServerMetrics, SessionLogger, SessionRecord,
    TelemetryProbePaths, REDACTED_DAEMON_ERROR,
};

fn end_req(m: &ServerMetrics, id: &str, f: impl FnOnce(&mut CompletedRequestRecord)) {
    let mut rec = CompletedRequestRecord::default();
    f(&mut rec);
    m.end_request_with_id(id, rec);
}

fn assert_has_lines(haystack: &str, lines: &str) {
    for line in lines.lines().map(str::trim).filter(|l| !l.is_empty()) {
        assert!(haystack.contains(line), "missing `{line}`");
    }
}

fn assert_prom_kv(prom: &str, spec: &str) {
    for pair in spec.split_whitespace() {
        let (metric, val) = pair.split_once('=').unwrap();
        let needle = format!("xedeek_{metric} {val}");
        assert!(prom.contains(&needle), "missing `{needle}`");
    }
}

fn assert_model_metrics(prom: &str, model: &str, spec: &str) {
    for pair in spec.split_whitespace() {
        let (metric, val) = pair.split_once('=').unwrap();
        let needle = format!("xedeek_{metric}{{model=\"{model}\"}} {val}");
        assert!(prom.contains(&needle), "missing `{needle}`");
    }
}

fn assert_buckets(prom: &str, model: &str, metric: &str, spec: &str) {
    for pair in spec.split_whitespace() {
        let (le, cnt) = pair.split_once('=').unwrap();
        let needle = format!("xedeek_{metric}_bucket{{le=\"{le}\",model=\"{model}\"}} {cnt}");
        assert!(prom.contains(&needle), "missing `{needle}`");
    }
}

fn assert_labels(prom: &str, metric: &str, label: &str, pairs: &[(&str, u64)]) {
    for &(k, v) in pairs {
        let needle = format!("xedeek_{metric}{{{label}=\"{k}\"}} {v}");
        assert!(prom.contains(&needle), "missing `{needle}`");
    }
}

fn assert_accept_lens(prom: &str, model: &str, pairs: &[(usize, u64)]) {
    for &(len, cnt) in pairs {
        let needle =
            format!("xedeek_spec_accept_length_total{{model=\"{model}\",len=\"{len}\"}} {cnt}");
        assert!(prom.contains(&needle), "missing `{needle}`");
    }
}

fn assert_json_subset(actual: &Value, expected: &Value) {
    match (actual, expected) {
        (Value::Object(act), Value::Object(exp)) => {
            for (k, v) in exp {
                let got = act.get(k).unwrap_or_else(|| panic!("missing key `{k}`"));
                assert_json_subset(got, v);
            }
        }
        _ => assert_eq!(actual, expected),
    }
}

fn assert_absent_keys(obj: &Value, keys: &[&str]) {
    for &k in keys {
        assert!(obj.get(k).is_none(), "unexpected key `{k}`");
    }
}

fn assert_approx(pairs: &[(f64, f64)]) {
    for &(actual, expected) in pairs {
        assert!(
            (actual - expected).abs() < 1e-6,
            "expected {expected}, got {actual}"
        );
    }
}

fn write_files(root: &Path, files: &[(&str, &str)]) {
    for &(rel, content) in files {
        let p = root.join(rel);
        if let Some(parent) = p.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        fs::write(p, content).unwrap();
    }
}

fn model_info(name: &str, max_ctx: i32) -> ModelRuntimeInfo {
    ModelRuntimeInfo {
        model_name: name.into(),
        max_ctx,
        ..Default::default()
    }
}

fn host_metrics(name: &str, max_ctx: i32) -> ServerMetrics {
    ServerMetrics::new(model_info(name, max_ctx), TelemetryProbePaths::host_only())
}

fn expected_probe_paths(proc_base: Option<&str>) -> TelemetryProbePaths {
    let join = |leaf: &str| proc_base.map_or_else(PathBuf::new, |b| Path::new(b).join(leaf));
    TelemetryProbePaths {
        meminfo_path: PathBuf::from("/proc/meminfo"),
        proc_io_path: join("io"),
        proc_stat_path: join("stat"),
        proc_task_dir: join("task"),
        proc_status_path: join("status"),
        fdinfo_dir: join("fdinfo"),
        drm_class_dir: PathBuf::from("/sys/class/drm"),
        hwmon_class_dir: PathBuf::from("/sys/class/hwmon"),
    }
}

#[test]
fn atomic_histogram_quantiles_and_prometheus() {
    let h = AtomicHistogram::new([0.01, 0.05, 0.1, 0.5, 1.0]);
    h.observe(0.005);
    h.observe(0.02);
    h.observe(0.08);
    h.observe(0.2);
    assert_eq!(h.count(), 4);
    assert_eq!(h.cumulative_buckets(), vec![1, 2, 3, 4, 4, 4]);
    assert_approx(&[(h.sum(), 0.305), (h.quantile(0.5), 0.05)]);
}

#[test]
fn server_metrics_prometheus_and_json_roundtrip() {
    let info = ModelRuntimeInfo {
        hot_cap: 20,
        num_experts: 512,
        moe_quant: "w3a16_g64+w4a16_g128".into(),
        vram_used_bytes: 15_000_000_000,
        vram_cap_bytes: 16_000_000_000,
        dflash2_enabled: true,
        ..model_info("qwen3.8-flash-next", 16384)
    };
    let m = ServerMetrics::new(info, TelemetryProbePaths::default());
    m.begin_request_with_id("req-1", 512, 256);
    m.on_active_tokens_for("req-1", 8, Some(0.1));
    assert_eq!(m.active_requests(), 1);
    assert_approx(&[(m.active_live_tok_s(), 80.0)]);

    end_req(&m, "req-1", |r| {
        r.timestamp = "2026-12-01T00:00:00Z".into();
        r.client = "127.0.0.1".into();
        r.finish_reason = "stop".into();
        (r.stream, r.temperature, r.cache_tier) = (true, 0.6, 2);
        (r.prompt_tokens, r.cached_tokens, r.gen_tokens) = (512, 256, 32);
        (
            r.ttft_ms,
            r.queue_wait_ms,
            r.prefill_ms,
            r.decode_ms,
            r.wall_s,
        ) = (42.5, 1.5, 40.0, 380.0, 0.45);
        (
            r.decode_tok_s,
            r.accept_rate,
            r.vram_hit_rate,
            r.host_ram_gb_s,
        ) = (84.2, 0.75, 0.92, 28.5);
        (
            r.spec_proposed_tokens,
            r.spec_accepted_tokens,
            r.spec_verify_rounds,
        ) = (40, 24, 8);
        let h = &mut r.hw;
        (h.nvme_read_bytes, h.nvme_write_bytes, h.majflt) = (4096, 1024, 1);
        (
            h.ddr5_read_bytes,
            h.pcie_h2d_bytes,
            h.pcie_d2h_bytes,
            h.vram_read_bytes,
        ) = (64_000_000, 512_000, 65_536, 128_000_000);
        (h.gpu_bcs_busy_ratio, h.gpu_ccs_busy_ratio, h.gpu_joules) = (0.25, 0.85, 16.0);
        (h.cpu_utime_ms, h.cpu_stime_ms, h.cpu_nivcsw) = (120.0, 30.0, 4);
        (h.cpu_dominated_layers_pct, h.itl_p95_ms, h.max_stall_ms) = (12.5, 18.0, 24.5);
        (
            h.batch_cold_dedup_ratio,
            h.eplb_hits_before_eviction,
            h.spin_wait_fallback_rate,
        ) = (1.5, 14.5, 0.05);
        h.accept_len_hist = [1, 2, 3, 2, 0, 0, 0, 0, 0];
    });

    assert_eq!(m.active_requests(), 0);
    let prom = m.render_prometheus();
    assert_has_lines(
        &prom,
        "xedeek_model_info{model=\"qwen3.8-flash-next\"\n\
         xedeek_requests_total{model=\"qwen3.8-flash-next\",finish_reason=\"stop\"} 1\n\
         xedeek_prefix_cache_tier_hits_total{model=\"qwen3.8-flash-next\",tier=\"l2\"} 1",
    );
    assert_accept_lens(
        &prom,
        "qwen3.8-flash-next",
        &[(0, 1), (1, 2), (2, 3), (3, 2)],
    );
    assert_prom_kv(
        &prom,
        "nvme_read_bytes_total=4096 nvme_write_bytes_total=1024 majflt_total=1 \
         ddr5_read_bytes_total=64000000 pcie_h2d_bytes_total=512000 pcie_d2h_bytes_total=65536 \
         vram_read_bytes_total=128000000 cpu_nivcsw_total=4 cpu_dominated_layers_pct=12.5 \
         max_stall_milliseconds=24.5 batch_cold_dedup_ratio=1.5 \
         eplb_hits_before_eviction=14.5 spin_wait_fallback_ratio=0.05",
    );
    assert_model_metrics(
        &prom,
        "qwen3.8-flash-next",
        "time_to_first_token_seconds_count=1 inter_token_latency_seconds_count=0 \
         request_prompt_tokens_count=1 request_generation_tokens_count=1 kv_cache_usage_ratio=0",
    );

    let js = m.render_json();
    assert_eq!(js["recent_requests"].as_array().unwrap().len(), 1);
    assert_json_subset(
        &js,
        &json!({
            "runtime": {"model_name": "qwen3.8-flash-next"},
            "requests": {"total": 1, "stop": 1},
            "cache_tiers": {"l2": 1},
            "cost_per_token": {"gpu_joules_per_tok": 0.5, "vram_read_bytes_per_tok": 4_000_000.0},
            "physics": {"cpu_dominated_layers_pct": 12.5, "max_stall_ms": 24.5, "eplb_hits_before_eviction": 14.5}
        }),
    );
    assert_eq!(
        js["recent_requests"][0]["hw"]["per_token"]["ddr5_read_bytes"],
        2_000_000.0
    );
}

#[test]
fn dashboard_json_exposes_uncontaminated_last_ms_per_step_and_waterfall_ms_last() {
    let m = ServerMetrics::new(ModelRuntimeInfo::default(), TelemetryProbePaths::default());
    end_req(&m, "req-cold", |r| {
        (r.spec_verify_rounds, r.ms_per_step) = (4, 120.0);
        (r.decode_ms, r.route_wait_ms, r.cpu_cold_ms, r.draft_ms) = (480.0, 80.0, 200.0, 40.0);
        (r.lm_head_ms, r.commit_ms, r.submit_gap_ms) = (80.0, 40.0, 40.0);
    });
    end_req(&m, "req-hot", |r| {
        (r.spec_verify_rounds, r.ms_per_step) = (10, 50.0);
        (r.decode_ms, r.route_wait_ms, r.cpu_cold_ms, r.draft_ms) = (500.0, 50.0, 150.0, 100.0);
        (r.lm_head_ms, r.commit_ms, r.submit_gap_ms) = (100.0, 50.0, 50.0);
    });
    assert_json_subset(
        &m.render_json(),
        &json!({
            "last_ms_per_step": 50.0,
            "waterfall_ms_last": {
                "route_wait": 5.0, "cpu_cold": 15.0, "draft": 10.0,
                "lm_head": 10.0, "commit": 5.0, "submit_gap": 5.0, "total_step": 50.0
            },
            "waterfall_ms": {"total_step": 70.0}
        }),
    );
}

#[test]
fn recent_prompt_tracker_lcp_and_sliding_window() {
    let tracker = RecentPromptTracker::new();
    let p1 = [10, 20, 30, 40, 50];
    let r1 = tracker.match_and_record(&p1, 0);
    assert!(!r1.had_history && r1.best_lcp == 0 && r1.first_diff_pos.is_none());

    let r2 = tracker.match_and_record(&[10, 20, 30, 99, 50], 0);
    assert!(r2.had_history && r2.best_lcp == 3 && r2.first_diff_pos == Some(3));

    let r_exact = tracker.match_and_record(&p1, 0);
    assert_eq!((r_exact.best_lcp, r_exact.first_diff_pos), (5, None));

    let sys: Vec<i32> = (1000..1020).collect();
    let old_turn: Vec<i32> = (2000..2320).collect();
    let full: Vec<i32> = sys.iter().chain(&old_turn).copied().collect();
    let _ = tracker.match_and_record(&full, sys.len());

    let dropped: Vec<i32> = sys.iter().chain(&old_turn[40..]).copied().collect();
    let dr = tracker.match_and_record(&dropped, sys.len());
    assert_eq!(dr.sliding_window_dropped_toks, Some(40));

    (0..24).for_each(|i| {
        let _ = tracker.match_and_record(&[i + 1, i + 100, i + 200], 0);
    });
    assert_eq!(tracker.len(), RecentPromptTracker::MAX_ENTRIES);
}

#[test]
fn session_logger_async_write_rotation_and_cross_day_pruning() {
    let disabled = SessionLogger::disabled();
    assert!(!disabled.enabled() && !disabled.enqueue("{\"x\":1}".into()));

    let tmp = TempDir::new().unwrap();
    let log_dir = tmp.path().join("logs");
    {
        let logger = SessionLogger::new(&log_dir, 512);
        assert!(logger.enabled());
        assert!(logger.log_value(&SessionRecord {
            req_id: "chatcmpl-1".into(),
            ts: "2026-12-01T00:00:00Z".into(),
            client_ip: "127.0.0.1".into(),
            model: "xedeek".into(),
            stream: false,
            request: json!({"messages": []}),
            response: json!({"content": "hi"}),
            cache_debug: json!({"cached_tokens": 0}),
            metrics: json!({"ttft_ms": 12.5}),
        }));
        let pad = "x".repeat(110);
        assert!((0..12)
            .all(|i| logger
                .log_value(&json!({"req_id": format!("chatcmpl-rot-{i}"), "payload": pad}))));
        logger.flush();
        assert_eq!(logger.written_count(), 13);
        assert!(logger.rotation_count() >= 1);
    }

    let today = current_utc_date();
    let active = log_dir.join(format!("sessions-{today}.jsonl"));
    assert!(active.exists() && log_dir.join(format!("sessions-{today}.jsonl.1")).exists());
    let text = fs::read_to_string(&active).unwrap();
    assert!(text
        .lines()
        .all(|l| serde_json::from_str::<Value>(l).unwrap().is_object()));

    let tmp_prune = TempDir::new().unwrap();
    let pdir = tmp_prune.path();
    let today_rot2 = format!("sessions-{today}.jsonl.2");
    let pad = "a".repeat(200);
    write_files(
        pdir,
        &[
            ("sessions-2020-01-01.jsonl.1", &pad),
            ("sessions-2020-01-01.jsonl", &pad),
            ("sessions-2020-01-02.jsonl.2", &pad),
            ("sessions-2020-01-02.jsonl.1", &pad),
            ("sessions-2020-01-02.jsonl", &pad),
            (&today_rot2, &pad),
        ],
    );
    {
        let logger = SessionLogger::new(pdir, 500);
        assert!(logger.log_value(&json!({"req_id": "cross-day-1"})));
        logger.flush();
    }
    assert!(
        pdir.join(format!("sessions-{today}.jsonl")).exists() && pdir.join(&today_rot2).exists()
    );
    assert!(pdir.join("sessions-2020-01-02.jsonl").exists());
    assert!(!pdir.join("sessions-2020-01-02.jsonl.1").exists());
    assert!(!pdir.join("sessions-2020-01-01.jsonl").exists());
}

#[test]
fn proc_and_xe_fdinfo_probe_fixtures_verify_nivcsw_and_gtt_spill() {
    let tmp = TempDir::new().unwrap();
    let root = tmp.path();
    fs::create_dir_all(root.join("drm")).unwrap();
    write_files(root, &[
        ("meminfo", "MemTotal: 65536000 kB\nMemAvailable: 32768000 kB\nCached: 8192000 kB\n"),
        ("io", "read_bytes: 1000\nwrite_bytes: 200\n"),
        ("stat", "100 (xedeek (worker)) S 1 100 100 0 -1 4194304 50 0 2 0 10 3 0 0 20 0 2 0 1000 0 0\n"),
        ("task/100/status", "Name:\txedeek\nvoluntary_ctxt_switches:\t5\nnonvoluntary_ctxt_switches:\t2\n"),
        ("task/101/status", "Name:\tmoe-1\nvoluntary_ctxt_switches:\t9\nnonvoluntary_ctxt_switches:\t11\n"),
        ("fdinfo/9", "drm-client-id:\t42\ndrm-total-vram0:\t15074016 KiB\ndrm-resident-vram0:\t15074016 KiB\ndrm-resident-gtt:\t3331192 KiB\ndrm-resident-system:\t0 KiB\ndrm-cycles-ccs:\t1000\ndrm-total-cycles-ccs:\t2000\ndrm-cycles-bcs:\t100\ndrm-total-cycles-bcs:\t2000\n"),
        ("hwmon/hwmon0/name", "xe\n"),
        ("hwmon/hwmon0/energy1_label", "pkg\n"),
        ("hwmon/hwmon0/energy1_input", "50000000\n"),
    ]);

    let prober = HostProber::new(TelemetryProbePaths {
        meminfo_path: root.join("meminfo"),
        proc_io_path: root.join("io"),
        proc_stat_path: root.join("stat"),
        proc_task_dir: root.join("task"),
        proc_status_path: root.join("status_fallback"),
        fdinfo_dir: root.join("fdinfo"),
        drm_class_dir: root.join("drm"),
        hwmon_class_dir: root.join("hwmon"),
    });
    let ht = prober.sample(true);
    assert_eq!(ht.drm_gtt_spill_mb, Some(0.0));
    assert_eq!(ht.gpu_vram_total_bytes, Some(15_074_016 * 1024));
    assert_eq!(ht.disk_write_bytes_total, 200);

    let snap_start = prober.snapshot_request();
    assert_eq!(snap_start.nivcsw, 13);

    write_files(root, &[
        ("io", "read_bytes: 9192\nwrite_bytes: 1224\n"),
        ("stat", "100 (xedeek (worker)) S 1 100 100 0 -1 4194304 50 0 5 0 14 5 0 0 20 0 2 0 1000 0 0\n"),
        ("task/101/status", "Name:\tmoe-1\nvoluntary_ctxt_switches:\t9\nnonvoluntary_ctxt_switches:\t19\n"),
        ("fdinfo/9", "drm-client-id:\t42\ndrm-total-vram0:\t15074016 KiB\ndrm-resident-vram0:\t15072992 KiB\ndrm-resident-gtt:\t3331192 KiB\ndrm-resident-system:\t1024 KiB\ndrm-cycles-ccs:\t1800\ndrm-total-cycles-ccs:\t3000\ndrm-cycles-bcs:\t300\ndrm-total-cycles-bcs:\t3000\n"),
        ("hwmon/hwmon0/energy1_input", "62500000\n"),
    ]);

    let d = prober.snapshot_request().delta_since(&snap_start);
    assert_eq!(
        (
            d.nvme_read_bytes,
            d.nvme_write_bytes,
            d.majflt,
            d.cpu_nivcsw
        ),
        (8192, 1024, 3, 8)
    );
    assert_approx(&[
        (d.cpu_utime_ms, 40.0),
        (d.cpu_stime_ms, 20.0),
        (d.gpu_ccs_busy_ratio, 0.8),
        (d.gpu_bcs_busy_ratio, 0.2),
        (d.gpu_joules, 12.5),
    ]);

    let ht2 = prober.sample(true);
    assert_approx(&[
        (ht2.drm_gtt_spill_mb.unwrap(), 2.0),
        (ht2.gpu_bcs_busy_ratio.unwrap(), 0.2),
    ]);
}

#[test]
fn telemetry_probe_paths_for_pid_and_host_only() {
    assert_eq!(
        TelemetryProbePaths::for_pid(4242),
        expected_probe_paths(Some("/proc/4242"))
    );
    assert_eq!(TelemetryProbePaths::host_only(), expected_probe_paths(None));

    let tmp = TempDir::new().unwrap();
    let root = tmp.path();
    write_files(
        root,
        &[
            (
                "meminfo",
                "MemTotal: 65536000 kB\nMemAvailable: 50000000 kB\nCached: 4096000 kB\n",
            ),
            ("hwmon/hwmon0/name", "xe\n"),
            ("hwmon/hwmon0/temp1_label", "pkg\n"),
            ("hwmon/hwmon0/temp1_input", "41500\n"),
            ("hwmon/hwmon0/energy1_label", "pkg\n"),
            ("hwmon/hwmon0/energy1_input", "12000000\n"),
        ],
    );
    let ht = HostProber::new(TelemetryProbePaths {
        meminfo_path: root.join("meminfo"),
        drm_class_dir: root.join("drm_missing"),
        hwmon_class_dir: root.join("hwmon"),
        ..TelemetryProbePaths::host_only()
    })
    .sample(true);
    assert_eq!(
        (ht.mem_total_bytes, ht.mem_available_bytes),
        (65_536_000 * 1024, 50_000_000 * 1024)
    );
    assert_eq!(
        (ht.gpu_temp_pkg_c, ht.gpu_energy_joules_total),
        (Some(41.5), Some(12.0))
    );
    assert_eq!(
        (ht.gpu_vram_resident_bytes, ht.disk_read_bytes_total),
        (None, 0)
    );
}

#[test]
fn server_metrics_session_started_and_stopped_lifecycle() {
    let m = ServerMetrics::with_status_provider(
        ModelRuntimeInfo::default(),
        TelemetryProbePaths::host_only(),
        || RuntimeStatus {
            prewarm_complete: false,
            session_log_dropped: 7,
        },
    );
    assert!(!m.prewarm_complete() && m.probe_paths() == TelemetryProbePaths::host_only());

    let prewarm = Arc::new(AtomicBool::new(false));
    let reader = Arc::clone(&prewarm);
    let info = ModelRuntimeInfo {
        model_name: "qwen3.5-35b-a3b".into(),
        max_ctx: 32768,
        hot_cap: 16,
        num_experts: 256,
        moe_quant: "w4a16_g128".into(),
        vram_used_bytes: 12_000_000_000,
        vram_cap_bytes: 16_000_000_000,
        dflash2_enabled: true,
        ..ModelRuntimeInfo::default()
    };

    m.on_session_started(
        info.clone(),
        Some(12345),
        Some(Arc::new(move || reader.load(Ordering::Relaxed))),
    );
    assert_eq!(m.runtime_info(), info);
    assert_eq!(m.probe_paths(), TelemetryProbePaths::for_pid(12345));
    assert!(!m.prewarm_complete());

    prewarm.store(true, Ordering::Relaxed);
    assert!(m.prewarm_complete());
    assert_json_subset(
        &m.render_json(),
        &json!({"prewarm_complete": true, "counters": {"session_log_dropped_total": 7}}),
    );

    m.begin_request_with_id("stale-req", 128, 32);
    m.on_active_tokens_for("stale-req", 4, Some(0.1));
    assert_eq!(m.active_requests(), 1);

    m.on_session_stopped();
    assert_eq!((m.active_requests(), m.active_live_tok_s()), (0, 0.0));
    assert_eq!(m.probe_paths(), TelemetryProbePaths::host_only());
    assert!(!m.prewarm_complete());
    let s = m.runtime_info();
    assert_eq!(
        (
            s.model_name.as_str(),
            s.max_ctx,
            s.vram_used_bytes,
            s.dflash2_enabled
        ),
        ("", 0, 0, false)
    );

    m.on_session_started(info, None, None);
    assert_eq!(m.probe_paths(), TelemetryProbePaths::default());
}

#[test]
fn daemon_lifecycle_json_and_prometheus_output() {
    let m = ServerMetrics::new(
        ModelRuntimeInfo::default(),
        TelemetryProbePaths::host_only(),
    );
    assert_json_subset(
        &m.render_json(),
        &json!({"daemon": {"state": "unloaded", "active_model": null, "gpu_idle": true}}),
    );
    let prom0 = m.render_prometheus();
    assert_labels(
        &prom0,
        "daemon_state",
        "state",
        &[("unloaded", 1), ("ready", 0)],
    );
    assert_prom_kv(&prom0, "daemon_gpu_idle=1");

    let loading = DaemonLifecycleSnapshot {
        state: DaemonStateKind::Loading,
        target_model: Some("qwen3.5-35b-a3b".into()),
        loading_stage: Some("loading_weights".into()),
        runner_pid: Some(9876),
        gpu_idle: false,
        ..Default::default()
    };
    m.set_daemon_lifecycle(loading.clone());
    assert_eq!(m.daemon_lifecycle(), loading);
    assert_json_subset(
        &m.render_json(),
        &json!({"daemon": {"state": "loading", "target_model": "qwen3.5-35b-a3b", "loading_stage": "loading_weights", "runner_pid": 9876, "gpu_idle": false}}),
    );

    m.set_daemon_lifecycle(DaemonLifecycleSnapshot {
        state: DaemonStateKind::Ready,
        active_model: Some("qwen3.5-35b-a3b".into()),
        runner_pid: Some(9876),
        gpu_idle: false,
        keep_alive_remaining_s: Some(300),
        ..Default::default()
    });
    let prom_r = m.render_prometheus();
    assert_labels(
        &prom_r,
        "daemon_state",
        "state",
        &[("ready", 1), ("loading", 0)],
    );
    assert_prom_kv(
        &prom_r,
        "daemon_gpu_idle=0 daemon_keep_alive_remaining_seconds=300",
    );

    let raw_err = "failed to open /srv/models/secret/model.safetensors (OOM 137)";
    m.set_daemon_lifecycle(DaemonLifecycleSnapshot {
        state: DaemonStateKind::Failed,
        target_model: Some("broken-model".into()),
        last_error: Some(raw_err.into()),
        ..Default::default()
    });
    assert_eq!(m.daemon_lifecycle().last_error.as_deref(), Some(raw_err));
    let js_failed = m.render_json();
    assert_json_subset(
        &js_failed,
        &json!({"daemon": {"state": "failed", "last_error": REDACTED_DAEMON_ERROR}}),
    );
    assert!(!js_failed.to_string().contains("/srv/models/secret"));
    assert_labels(
        &m.render_prometheus(),
        "daemon_state",
        "state",
        &[("failed", 1), ("ready", 0)],
    );
}

#[test]
fn http_503_rejection_and_session_stop_last_gauge_reset() {
    let m = ServerMetrics::new(
        ModelRuntimeInfo::default(),
        TelemetryProbePaths::host_only(),
    );
    m.record_http_rejection(400);
    m.record_http_rejection(429);
    m.record_http_rejection(503);
    m.record_http_rejection(503);

    end_req(&m, "r1", |r| {
        (r.ttft_ms, r.decode_tok_s, r.accept_rate, r.vram_hit_rate) = (55.0, 90.0, 0.8, 0.91);
        (
            r.decode_vram_hit_rate,
            r.prefill_vram_hit_rate,
            r.avg_k,
            r.tokens_per_step,
        ) = (0.92, 0.88, 5.0, 4.0);
        (
            r.spec_verify_rounds,
            r.decode_promotions,
            r.adaptive_k_rls_slope_ms,
        ) = (4, 2, 2.5);
        (r.l3_prefetch_recall, r.host_ram_gb_s) = (0.75, 31.0);
        let h = &mut r.hw;
        (h.cpu_dominated_layers_pct, h.itl_p95_ms, h.max_stall_ms) = (18.0, 14.0, 22.0);
        (
            h.batch_cold_dedup_ratio,
            h.eplb_hits_before_eviction,
            h.spin_wait_fallback_rate,
        ) = (1.4, 9.0, 0.1);
    });

    assert_labels(
        &m.render_prometheus(),
        "http_rejections_total",
        "code",
        &[("400", 1), ("429", 1), ("503", 2)],
    );

    let js = m.render_json();
    assert_json_subset(
        &js,
        &json!({"rejections": {"http_400": 1, "http_429": 1, "http_503": 2}}),
    );
    assert_absent_keys(&js["host"], &["gpu_vram_total_bytes"]);
    assert_absent_keys(
        &js["counters"],
        &[
            "requests_by_finish",
            "http_rejections",
            "l2_hits_total",
            "l3_hits_total",
        ],
    );
    assert_absent_keys(&js, &["queued_requests"]);

    m.on_session_stopped();
    assert_json_subset(
        &m.render_json(),
        &json!({
            "last": {
                "ttft_ms": 0.0, "decode_tok_s": 0.0, "accept_rate": 0.0, "vram_hit_rate": null,
                "eplb_swaps_per_round": 0.0, "adaptive_k_rls_slope_ms": 0.0, "l3_prefetch_recall_ratio": null
            },
            "physics": {
                "cpu_dominated_layers_pct": null, "max_stall_ms": 0.0, "host_ram_gb_s": 0.0,
                "eplb_hits_before_eviction": null, "spin_wait_fallback_rate": null
            }
        }),
    );
}

#[test]
fn drm_sysfs_probe_finds_cards_beyond_card3_and_exports_helpers() {
    assert_eq!(format_utc_rfc3339(0), "1970-01-01T00:00:00Z");
    assert_eq!(format_utc_rfc3339(1_700_000_000), "2023-11-14T22:13:20Z");
    assert_eq!(parse_drm_fdinfo_size("512 MiB"), Some(512 * 1024 * 1024));
    assert_eq!(parse_drm_fdinfo_size("1024 KiB"), Some(1024 * 1024));
    assert_eq!(parse_drm_fdinfo_size("bad unit"), None);

    let tmp = TempDir::new().unwrap();
    let root = tmp.path();
    write_files(
        root,
        &[
            ("drm/card7/device/tile0/gt0/freq0/act_freq", "2400\n"),
            ("drm/card7/device/tile0/gt0/freq0/throttle/status", "1\n"),
            (
                "fdinfo/3",
                "drm-client-id:\t7\ndrm-resident-gtt:\t2048 KiB\n",
            ),
        ],
    );
    assert_eq!(
        probe_drm_fdinfo(&root.join("fdinfo")).gtt_resident_bytes,
        Some(2048 * 1024)
    );

    let ht = HostProber::new(TelemetryProbePaths {
        meminfo_path: root.join("missing_meminfo"),
        drm_class_dir: root.join("drm"),
        hwmon_class_dir: root.join("missing_hwmon"),
        ..TelemetryProbePaths::host_only()
    })
    .sample(true);
    assert_eq!((ht.gpu_clock_mhz, ht.gpu_throttled), (Some(2400), Some(1)));
}

#[test]
fn session_logger_does_not_increment_written_count_when_open_fails() {
    let tmp = TempDir::new().unwrap();
    let log_dir = tmp.path().join("logs");
    let logger = SessionLogger::new(&log_dir, 4096);
    assert!(logger.enabled());

    fs::create_dir(log_dir.join(format!("sessions-{}.jsonl", current_utc_date()))).unwrap();
    assert!(logger.enqueue("{\"req_id\":\"fail-open\"}".into()));
    logger.flush();
    assert_eq!(logger.written_count(), 0);
}

#[test]
fn model_swap_resets_session_metrics_and_preserves_process_counters() {
    let m = host_metrics("model-alpha", 8192);
    m.record_http_rejection(400);
    m.record_http_rejection(503);

    m.begin_request_with_id("req-a1", 512, 128);
    m.on_active_tokens_for("req-a1", 1, None);
    m.on_active_tokens_for("req-a1", 1, None);
    end_req(&m, "req-a1", |r| {
        (r.prompt_tokens, r.cached_tokens, r.gen_tokens) = (512, 128, 64);
        (r.ttft_ms, r.prefill_ms, r.decode_ms, r.tpot_ms, r.wall_s) =
            (85.0, 40.0, 1200.0, 35.0, 1.3);
        (r.decode_tok_s, r.queue_wait_ms, r.cache_tier) = (28.5, 15.0, 1);
        (
            r.spec_proposed_tokens,
            r.spec_accepted_tokens,
            r.spec_verify_rounds,
        ) = (20, 14, 5);
        r.finish_reason = "stop".into();
        r.k_hist = [0, 0, 0, 0, 5, 0, 0, 0, 0];
        r.hw.accept_len_hist = [1, 0, 2, 2, 0, 0, 0, 0, 0];
        r.hw.vram_read_bytes = 50_000_000;
    });

    let prom_a = m.render_prometheus();
    assert_has_lines(
        &prom_a,
        "xedeek_requests_total{model=\"model-alpha\",finish_reason=\"stop\"} 1",
    );
    assert_accept_lens(&prom_a, "model-alpha", &[(2, 2)]);
    assert_labels(
        &prom_a,
        "http_rejections_total",
        "code",
        &[("400", 1), ("503", 1)],
    );
    assert_model_metrics(&prom_a, "model-alpha", "time_to_first_token_seconds_count=1 request_prompt_tokens_count=1 request_generation_tokens_count=1");

    m.on_session_started(model_info("model-beta", 16384), None, None);
    let prom_b = m.render_prometheus();
    assert!(!prom_b.contains("model=\"model-alpha\""));
    assert_has_lines(
        &prom_b,
        "xedeek_model_info{model=\"model-beta\"\n\
         xedeek_requests_total{model=\"model-beta\",finish_reason=\"stop\"} 0\n\
         xedeek_prefix_cache_tier_hits_total{model=\"model-beta\",tier=\"l1\"} 0",
    );
    assert_accept_lens(&prom_b, "model-beta", &[(2, 0)]);
    assert_prom_kv(&prom_b, "vram_read_bytes_total=0");
    assert_labels(
        &prom_b,
        "http_rejections_total",
        "code",
        &[("400", 1), ("503", 1)],
    );
    assert_model_metrics(
        &prom_b,
        "model-beta",
        "prompt_tokens_total=0 generated_tokens_total=0 spec_proposed_tokens_total=0 \
         time_to_first_token_seconds_count=0 time_per_output_token_seconds_count=0 \
         inter_token_latency_seconds_count=0 request_duration_seconds_count=0 \
         request_queue_time_seconds_count=0 request_prefill_time_seconds_count=0 \
         request_decode_time_seconds_count=0 request_prompt_tokens_count=0 \
         request_generation_tokens_count=0",
    );

    let js_b = m.render_json();
    assert_eq!(js_b["recent_requests"].as_array().unwrap().len(), 0);
    assert_json_subset(
        &js_b,
        &json!({
            "runtime": {"model_name": "model-beta"},
            "requests": {"total": 0},
            "slo": {"ttft_ms": {"p50": 0.0}},
            "last": {"ttft_ms": 0.0},
            "rejections": {"http_400": 1, "http_503": 1}
        }),
    );

    end_req(&m, "req-b1", |r| {
        (r.prompt_tokens, r.gen_tokens, r.ttft_ms, r.prefill_ms) = (256, 32, 20.0, 15.0);
    });
    assert_eq!(m.render_json()["requests"]["total"], 1);
    m.set_runtime_info(model_info("model-gamma", 4096));
    assert_eq!(m.render_json()["requests"]["total"], 0);
    assert_model_metrics(
        &m.render_prometheus(),
        "model-gamma",
        "time_to_first_token_seconds_count=0",
    );
}

#[test]
fn refined_buckets_token_histograms_accept_len_and_kv_cache_usage_ratio() {
    let m = host_metrics("qwen4-35b", 4096);
    m.begin_request_with_id("kv-1", 1000, 0);
    m.on_active_tokens_for("kv-1", 24, Some(0.5));
    assert_model_metrics(
        &m.render_prometheus(),
        "qwen4-35b",
        "kv_cache_usage_ratio=0.25",
    );
    assert_eq!(m.render_json()["active"]["kv_cache_usage_ratio"], 0.25);

    m.set_kv_cache_capacity_tokens(8192);
    assert_eq!(m.render_json()["active"]["kv_cache_usage_ratio"], 0.125);
    assert_model_metrics(
        &m.render_prometheus(),
        "qwen4-35b",
        "kv_cache_usage_ratio=0.125",
    );

    end_req(&m, "kv-1", |r| {
        (r.prompt_tokens, r.gen_tokens) = (4096, 256);
        (r.ttft_ms, r.prefill_ms, r.decode_ms, r.tpot_ms, r.wall_s) =
            (95_000.0, 90_000.0, 8_415.0, 33.0, 105.0);
        r.hw.accept_len_hist = [2, 3, 4, 5, 6, 7, 8, 9, 10];
    });
    end_req(&m, "kv-2", |r| {
        (r.prompt_tokens, r.gen_tokens, r.ttft_ms, r.prefill_ms) = (128, 32, 50.0, 0.0);
    });

    let prom = m.render_prometheus();
    assert_buckets(
        &prom,
        "qwen4-35b",
        "time_per_output_token_seconds",
        "0.03=0 0.035=1 0.04=1 0.06=1 0.075=1",
    );
    assert_buckets(
        &prom,
        "qwen4-35b",
        "request_prefill_time_seconds",
        "60.0=0 120.0=1 300.0=1",
    );
    assert_model_metrics(
        &prom,
        "qwen4-35b",
        "kv_cache_usage_ratio=0 request_prefill_time_seconds_count=1 \
         time_to_first_token_seconds_count=2 request_prompt_tokens_count=2 \
         request_prompt_tokens_sum=4224 request_generation_tokens_count=2 \
         request_generation_tokens_sum=288",
    );
    assert_accept_lens(&prom, "qwen4-35b", &[(0, 2), (4, 6), (8, 10)]);
}

#[test]
fn vision_cache_counters_expose_in_prometheus_json_and_reset_on_session_start() {
    let m = host_metrics("qwen4-vl-a", 8192);
    m.record_vision_cache_miss();
    m.record_vision_cache_hit();
    m.record_vision_cache_hit();

    assert_model_metrics(
        &m.render_prometheus(),
        "qwen4-vl-a",
        "vision_cache_hits_total=2 vision_cache_misses_total=1",
    );
    assert_json_subset(
        &m.render_json(),
        &json!({
            "counters": {
                "vision_cache_hits": 2,
                "vision_cache_misses": 1,
            }
        }),
    );

    m.on_session_started(model_info("qwen4-vl-b", 16384), None, None);
    assert_model_metrics(
        &m.render_prometheus(),
        "qwen4-vl-b",
        "vision_cache_hits_total=0 vision_cache_misses_total=0",
    );
    assert_json_subset(
        &m.render_json(),
        &json!({
            "counters": {
                "vision_cache_hits": 0,
                "vision_cache_misses": 0,
            }
        }),
    );
}
