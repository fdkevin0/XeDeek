//! Offline unit tests for `xedeek-runtime` telemetry: histograms, Prometheus/JSON metrics,
//! prompt tracker, session log rotation/pruning, proc/fdinfo/sysfs probing, and lifecycle resets.

use std::fs;
use std::path::Path;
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

fn end_req(m: &ServerMetrics, id: &str, fill: impl FnOnce(&mut CompletedRequestRecord)) {
    let mut r = CompletedRequestRecord::default();
    fill(&mut r);
    m.end_request_with_id(id, r);
}

fn assert_has_lines(prom: &str, expected: &str) {
    for line in expected.lines() {
        assert!(prom.contains(line), "missing `{line}` in:\n{prom}");
    }
}

fn assert_model_metrics(prom: &str, model: &str, pairs: &str) {
    for pair in pairs.split_whitespace() {
        let (k, v) = pair.split_once('=').unwrap();
        let needle = format!("xedeek_{k}{{model=\"{model}\"}} {v}");
        assert!(prom.contains(&needle), "missing `{needle}` in:\n{prom}");
    }
}

fn assert_labels(prom: &str, metric: &str, key: &str, pairs: &[(&str, u64)]) {
    for &(label, v) in pairs {
        let needle = format!("xedeek_{metric}{{{key}=\"{label}\"}} {v}");
        assert!(prom.contains(&needle), "missing `{needle}` in:\n{prom}");
    }
}

fn assert_json_subset(actual: &Value, expected: &Value) {
    match (actual, expected) {
        (Value::Object(a), Value::Object(e)) => {
            for (k, ev) in e {
                assert_json_subset(
                    a.get(k)
                        .unwrap_or_else(|| panic!("missing key {k:?} in {actual}")),
                    ev,
                );
            }
        }
        (a, e) => assert_eq!(a, e),
    }
}

fn assert_approx(pairs: &[(f64, f64)]) {
    for &(actual, expected) in pairs {
        assert!((actual - expected).abs() < 1e-6, "{actual} != {expected}");
    }
}

fn write_files(root: &Path, files: &[(&str, &str)]) {
    for &(rel, body) in files {
        let p = root.join(rel);
        fs::create_dir_all(p.parent().unwrap()).unwrap();
        fs::write(&p, body).unwrap();
    }
}

fn model_info(name: &str, max_ctx: i32) -> ModelRuntimeInfo {
    ModelRuntimeInfo {
        model_name: name.into(),
        max_ctx,
        ..ModelRuntimeInfo::default()
    }
}

#[test]
fn atomic_histogram_quantiles_and_prometheus() {
    let h = AtomicHistogram::new([0.01, 0.05, 0.1, 0.5, 1.0]);
    h.observe(0.005);
    h.observe(0.02);
    h.observe(0.08);
    h.observe(0.2);
    assert_eq!(
        (h.count(), h.cumulative_buckets()),
        (4, vec![1, 2, 3, 4, 4, 4])
    );
    assert_approx(&[(h.sum(), 0.305), (h.quantile(0.5), 0.05)]);
}

#[test]
fn server_metrics_prometheus_json_waterfall_kv_ratio_and_vision_cache() {
    let info = ModelRuntimeInfo {
        hot_cap: 20,
        num_experts: 512,
        moe_quant: "w3a16_g64+w4a16_g128".into(),
        dflash2_enabled: true,
        ..model_info("qwen4-35b", 4096)
    };
    let m = ServerMetrics::new(info, TelemetryProbePaths::host_only());
    m.begin_request_with_id("req-1", 1000, 256);
    m.on_active_tokens_for("req-1", 24, Some(0.5));
    assert_eq!(
        (
            m.active_requests(),
            m.render_json()["active"]["kv_cache_usage_ratio"].as_f64()
        ),
        (1, Some(0.25))
    );
    m.set_kv_cache_capacity_tokens(8192);
    assert_eq!(m.render_json()["active"]["kv_cache_usage_ratio"], 0.125);

    m.record_vision_cache_miss();
    m.record_vision_cache_hit();
    m.record_vision_cache_hit();

    end_req(&m, "req-1", |r| {
        (r.prompt_tokens, r.cached_tokens, r.gen_tokens, r.cache_tier) = (512, 256, 32, 2);
        (
            r.ttft_ms,
            r.prefill_ms,
            r.decode_ms,
            r.tpot_ms,
            r.ms_per_step,
        ) = (42.5, 40.0, 500.0, 33.0, 50.0);
        (
            r.spec_verify_rounds,
            r.route_wait_ms,
            r.cpu_cold_ms,
            r.draft_ms,
            r.lm_head_ms,
            r.commit_ms,
            r.submit_gap_ms,
        ) = (10, 50.0, 150.0, 100.0, 100.0, 50.0, 50.0);
        (
            r.hw.nvme_read_bytes,
            r.hw.ddr5_read_bytes,
            r.hw.vram_read_bytes,
            r.hw.gpu_joules,
        ) = (4096, 64_000_000, 128_000_000, 16.0);
        (
            r.hw.cpu_dominated_layers_pct,
            r.hw.max_stall_ms,
            r.hw.accept_len_hist,
        ) = (12.5, 24.5, [1, 2, 3, 2, 0, 0, 0, 0, 0]);
    });

    let prom = m.render_prometheus();
    assert_has_lines(
        &prom,
        "xedeek_requests_total{model=\"qwen4-35b\",finish_reason=\"stop\"} 1\n\
         xedeek_prefix_cache_tier_hits_total{model=\"qwen4-35b\",tier=\"l2\"} 1\n\
         xedeek_spec_accept_length_total{model=\"qwen4-35b\",len=\"2\"} 3",
    );
    assert_model_metrics(
        &prom,
        "qwen4-35b",
        "kv_cache_usage_ratio=0 time_to_first_token_seconds_count=1 \
         vision_cache_hits_total=2 vision_cache_misses_total=1",
    );
    let js = m.render_json();
    assert_json_subset(
        &js,
        &json!({
            "runtime": {"model_name": "qwen4-35b"},
            "requests": {"total": 1, "stop": 1},
            "cache_tiers": {"l2": 1},
            "counters": {"vision_cache_hits": 2, "vision_cache_misses": 1},
            "last_ms_per_step": 50.0,
            "waterfall_ms_last": {"route_wait": 5.0, "cpu_cold": 15.0, "draft": 10.0, "total_step": 50.0},
            "cost_per_token": {"gpu_joules_per_tok": 0.5, "vram_read_bytes_per_tok": 4_000_000.0},
            "physics": {"cpu_dominated_layers_pct": 12.5, "max_stall_ms": 24.5}
        }),
    );
    assert_eq!(
        js["recent_requests"][0]["hw"]["per_token"]["ddr5_read_bytes"],
        2_000_000.0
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
    let sys: Vec<i32> = (1000..1020).collect();
    let old_turn: Vec<i32> = (2000..2320).collect();
    let full: Vec<i32> = sys.iter().chain(&old_turn).copied().collect();
    let _ = tracker.match_and_record(&full, sys.len());
    let dropped: Vec<i32> = sys.iter().chain(&old_turn[40..]).copied().collect();
    assert_eq!(
        tracker
            .match_and_record(&dropped, sys.len())
            .sliding_window_dropped_toks,
        Some(40)
    );
    (0..24).for_each(|i| {
        let _ = tracker.match_and_record(&[i + 1, i + 100, i + 200], 0);
    });
    assert_eq!(tracker.len(), RecentPromptTracker::MAX_ENTRIES);
}

#[test]
fn session_logger_async_write_rotation_cross_day_pruning_and_open_failure() {
    assert!(!SessionLogger::disabled().enabled());
    let tmp = TempDir::new().unwrap();
    let log_dir = tmp.path().join("logs");
    {
        let logger = SessionLogger::new(&log_dir, 512);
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
        assert!((0..12).all(|i| logger.log_value(&json!({"req_id": format!("rot-{i}"), "p": pad}))));
        logger.flush();
        assert!(logger.written_count() == 13 && logger.rotation_count() >= 1);
    }
    let today = current_utc_date();
    let active = log_dir.join(format!("sessions-{today}.jsonl"));
    assert!(active.exists() && log_dir.join(format!("sessions-{today}.jsonl.1")).exists());
    assert!(fs::read_to_string(&active)
        .unwrap()
        .lines()
        .all(|l| serde_json::from_str::<Value>(l).unwrap().is_object()));

    let ptmp = TempDir::new().unwrap();
    let pad = "a".repeat(200);
    let today_rot2 = format!("sessions-{today}.jsonl.2");
    write_files(
        ptmp.path(),
        &[
            ("sessions-2020-01-01.jsonl", &pad),
            ("sessions-2020-01-02.jsonl.1", &pad),
            ("sessions-2020-01-02.jsonl", &pad),
            (&today_rot2, &pad),
        ],
    );
    let logger = SessionLogger::new(ptmp.path(), 500);
    assert!(logger.log_value(&json!({"req_id": "cross-day-1"})));
    logger.flush();
    assert!(
        ptmp.path().join(&today_rot2).exists()
            && ptmp.path().join("sessions-2020-01-02.jsonl").exists()
    );
    assert!(!ptmp.path().join("sessions-2020-01-01.jsonl").exists());

    let fail_tmp = TempDir::new().unwrap();
    let fail_dir = fail_tmp.path().join("logs");
    let fail_logger = SessionLogger::new(&fail_dir, 4096);
    fs::create_dir(fail_dir.join(format!("sessions-{today}.jsonl"))).unwrap();
    assert!(fail_logger.enqueue("{\"req_id\":\"fail-open\"}".into()));
    fail_logger.flush();
    assert_eq!(fail_logger.written_count(), 0);
}

#[test]
fn proc_xe_fdinfo_and_sysfs_probe_fixtures_verify_deltas_and_card7() {
    assert_eq!(format_utc_rfc3339(1_700_000_000), "2023-11-14T22:13:20Z");
    assert_eq!(parse_drm_fdinfo_size("512 MiB"), Some(512 * 1024 * 1024));
    assert_eq!(parse_drm_fdinfo_size("bad unit"), None);
    assert_eq!(
        TelemetryProbePaths::for_pid(4242).proc_io_path,
        Path::new("/proc/4242/io")
    );

    let tmp = TempDir::new().unwrap();
    let root = tmp.path();
    write_files(root, &[
        ("meminfo", "MemTotal: 65536000 kB\nMemAvailable: 32768000 kB\nCached: 8192000 kB\n"),
        ("io", "read_bytes: 1000\nwrite_bytes: 200\n"),
        ("stat", "100 (xedeek (worker)) S 1 100 100 0 -1 4194304 50 0 2 0 10 3 0 0 20 0 2 0 1000 0 0\n"),
        ("task/100/status", "Name:\txedeek\nnonvoluntary_ctxt_switches:\t2\n"),
        ("task/101/status", "Name:\tmoe-1\nnonvoluntary_ctxt_switches:\t11\n"),
        ("fdinfo/9", "drm-client-id:\t42\ndrm-total-vram0:\t15074016 KiB\ndrm-resident-vram0:\t15074016 KiB\ndrm-resident-gtt:\t3331192 KiB\ndrm-resident-system:\t0 KiB\ndrm-cycles-ccs:\t1000\ndrm-total-cycles-ccs:\t2000\ndrm-cycles-bcs:\t100\ndrm-total-cycles-bcs:\t2000\n"),
        ("drm/card7/device/tile0/gt0/freq0/act_freq", "2400\n"),
        ("drm/card7/device/tile0/gt0/freq0/throttle/status", "1\n"),
        ("hwmon/hwmon0/name", "xe\n"), ("hwmon/hwmon0/energy1_label", "pkg\n"), ("hwmon/hwmon0/energy1_input", "50000000\n"),
    ]);
    let prober = HostProber::new(TelemetryProbePaths {
        meminfo_path: root.join("meminfo"),
        proc_io_path: root.join("io"),
        proc_stat_path: root.join("stat"),
        proc_task_dir: root.join("task"),
        proc_status_path: root.join("missing"),
        fdinfo_dir: root.join("fdinfo"),
        drm_class_dir: root.join("drm"),
        hwmon_class_dir: root.join("hwmon"),
    });
    let ht = prober.sample(true);
    assert_eq!(
        (ht.drm_gtt_spill_mb, ht.gpu_clock_mhz, ht.gpu_throttled),
        (Some(0.0), Some(2400), Some(1))
    );
    assert_eq!(
        probe_drm_fdinfo(&root.join("fdinfo")).gtt_resident_bytes,
        Some(3_331_192 * 1024)
    );
    let snap = prober.snapshot_request();
    assert_eq!(snap.nivcsw, 13);

    write_files(root, &[
        ("io", "read_bytes: 9192\nwrite_bytes: 1224\n"),
        ("stat", "100 (xedeek (worker)) S 1 100 100 0 -1 4194304 50 0 5 0 14 5 0 0 20 0 2 0 1000 0 0\n"),
        ("task/101/status", "Name:\tmoe-1\nnonvoluntary_ctxt_switches:\t19\n"),
        ("fdinfo/9", "drm-client-id:\t42\ndrm-total-vram0:\t15074016 KiB\ndrm-resident-vram0:\t15072992 KiB\ndrm-resident-gtt:\t3331192 KiB\ndrm-resident-system:\t1024 KiB\ndrm-cycles-ccs:\t1800\ndrm-total-cycles-ccs:\t3000\ndrm-cycles-bcs:\t300\ndrm-total-cycles-bcs:\t3000\n"),
        ("hwmon/hwmon0/energy1_input", "62500000\n"),
    ]);
    let d = prober.snapshot_request().delta_since(&snap);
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
        (d.gpu_ccs_busy_ratio, 0.8),
        (d.gpu_bcs_busy_ratio, 0.2),
        (d.gpu_joules, 12.5),
    ]);
    assert_approx(&[(prober.sample(true).drm_gtt_spill_mb.unwrap(), 2.0)]);
}

#[test]
fn daemon_lifecycle_redaction_and_session_swap_reset_contracts() {
    let prewarm = Arc::new(AtomicBool::new(false));
    let reader = Arc::clone(&prewarm);
    let m = ServerMetrics::with_status_provider(
        model_info("model-alpha", 8192),
        TelemetryProbePaths::host_only(),
        || RuntimeStatus {
            prewarm_complete: false,
            session_log_dropped: 7,
        },
    );
    m.record_http_rejection(400);
    m.record_http_rejection(503);
    m.record_vision_cache_hit();
    end_req(&m, "r1", |r| {
        (r.prompt_tokens, r.gen_tokens, r.ttft_ms) = (512, 64, 85.0);
        r.hw.vram_read_bytes = 50_000_000;
    });
    assert_labels(
        &m.render_prometheus(),
        "http_rejections_total",
        "code",
        &[("400", 1), ("503", 1)],
    );

    // Swapping model resets session metrics & vision counters, preserves process HTTP rejections,
    // and updates runner PID probe paths & prewarm callback.
    m.on_session_started(
        model_info("model-beta", 16384),
        Some(12345),
        Some(Arc::new(move || reader.load(Ordering::Relaxed))),
    );
    assert!(!m.prewarm_complete() && m.probe_paths() == TelemetryProbePaths::for_pid(12345));
    prewarm.store(true, Ordering::Relaxed);
    assert!(m.prewarm_complete());
    let prom_b = m.render_prometheus();
    assert!(!prom_b.contains("model=\"model-alpha\""));
    assert_model_metrics(
        &prom_b,
        "model-beta",
        "time_to_first_token_seconds_count=0 vision_cache_hits_total=0",
    );
    assert_labels(
        &prom_b,
        "http_rejections_total",
        "code",
        &[("400", 1), ("503", 1)],
    );

    // Failed daemon error must be redacted in unauthenticated JSON output.
    let raw_err = "failed to open /srv/models/secret/model.safetensors (OOM 137)";
    m.set_daemon_lifecycle(DaemonLifecycleSnapshot {
        state: DaemonStateKind::Failed,
        target_model: Some("broken".into()),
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

    m.on_session_stopped();
    assert_eq!(
        (m.active_requests(), m.probe_paths()),
        (0, TelemetryProbePaths::host_only())
    );
    assert_json_subset(
        &m.render_json(),
        &json!({"last": {"ttft_ms": 0.0, "vram_hit_rate": null}}),
    );
}
