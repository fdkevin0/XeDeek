//! `xedeek-cli`: Safe Rust Ollama-like daemon supervisor, isolated model runner,
//! systemd user service installer, and CLI (`xedeek`).
//!
//! Enforces `#![forbid(unsafe_code)]` across all modules.

#![forbid(unsafe_code)]
#![warn(missing_docs)]
#![cfg_attr(not(test), warn(clippy::unwrap_used))]

pub mod bench;
pub mod calibrate;
pub mod cli;
pub mod client;
pub mod commands;
pub mod daemon;
pub mod doctor;
pub mod engine;
pub mod pull;
pub mod qualify;
pub mod systemd;
pub mod tui;

pub use daemon::{notify, runner};
pub use engine::{mock, traits};

pub use bench::{
    collect_bench_provenance, compute_decode_rate_and_tpot, format_bench_markdown,
    format_bench_serve_markdown, format_bench_serve_table, format_bench_table,
    format_op_profile_summary, parse_api_metrics_provenance, percentile_sorted, run_bench,
    run_bench_serve, run_bench_serve_with_memory_probe, run_bench_with_memory_probe,
    salted_prompt_ids, BenchConfig, BenchOutputFormat, BenchProvenance, BenchReport,
    BenchServeConfig, BenchServeReport, BenchServeSummaryConfig, CacheMode, DecodeBenchPoint,
    MetricSummary, PeakMemoryMetrics, PeakMemoryMonitor, PeakMemoryTracker, PerTokenBytes,
    PrefillBenchPoint, ServeProvenance, SpecSummary, WaterfallMs, BENCH_SCHEMA_VERSION,
    BENCH_SERVE_SCHEMA_VERSION,
};
pub use cli::{
    parse_duration_secs, BenchArgs, BenchServeArgs, BenchSubcommand, ChatArgs, Cli, Command,
    DaemonAction, DaemonInstallArgs, DaemonLogsArgs, DaemonRunArgs, DaemonUninstallArgs,
    DoctorArgs, PleQuantArg, PullArgs, QualifyArgs, RunnerArgs, TuiArgs, UnloadArgs, UseArgs,
};
pub use client::{
    format_connect_addr, send_chat_completion, ChatOutcome, DaemonControlClient, HttpDaemonClient,
};
pub use daemon::{run_daemon_foreground, start_daemon_supervisor, DaemonHandle};
pub use doctor::{
    build_hardware_profile, format_doctor_report, format_utc_rfc3339, run_doctor, DoctorReport,
    DoctorSummary, MIN_HEALTHY_GPU_D2D_GB_S, MIN_HEALTHY_HOST_RAM_GB_S, MIN_HEALTHY_PCIE_GB_S,
};
pub use engine::{
    apply_spec_override, build_mock_tokenizer, is_hf_model_dir, load_tokenizer_for_spec,
    session_config_from_spec, DefaultEngineBuilder, MockEngine, MockEngineConfig,
};
pub use notify::{notify_ready, notify_stopping};
pub use pull::{
    cmd_pull, format_pull_report, resolve_pull_model_name, run_pull, sanitize_model_dir_name,
    PullReport,
};
pub use qualify::{
    build_needle_haystack, count_replacement_chars, detect_looping, format_qualify_summary,
    normalize_base_url, run_qualify, run_qualify_with_memory_probe, sample_proc_memory,
    MemoryGatePolicy, MemorySummary, OpenAiQualifyClient, ProcMemorySample, PromptPanel,
    QualifyConfig, QualifyReport, ResponseMode,
};
pub use runner::{
    run_runner_subprocess, ProcessRunnerBackend, RunnerLaunchPayload,
    DEFAULT_RUNNER_STARTUP_TIMEOUT,
};
pub use systemd::{
    install_daemon_with, journalctl_logs, render_systemd_unit, systemctl_action, systemd_unit_path,
    uninstall_daemon_with, InstallReport, OsCommandRunner, SystemCommandRunner, SYSTEMD_UNIT_NAME,
};
pub use traits::ManagedEngine;
