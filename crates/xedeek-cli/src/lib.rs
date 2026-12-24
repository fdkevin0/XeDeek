//! `xedeek-cli`: Safe Rust Ollama-like daemon supervisor, isolated model runner,
//! systemd user service installer, and CLI (`xedeek`).
//!
//! Enforces `#![forbid(unsafe_code)]` across all modules.

#![forbid(unsafe_code)]
#![cfg_attr(not(test), warn(clippy::unwrap_used))]
#![warn(
    missing_docs,
    clippy::too_many_lines,
    clippy::too_many_arguments,
    clippy::struct_excessive_bools,
    clippy::fn_params_excessive_bools
)]

pub(crate) mod bench;
pub(crate) mod calibrate;
pub(crate) mod cli;
pub(crate) mod client;
/// User-facing CLI command handlers.
pub mod commands;
/// Daemon supervisor, UDS lifecycle manager, and runner subprocess.
pub mod daemon;
pub(crate) mod doctor;
pub(crate) mod engine;
#[cfg(feature = "hub")]
pub(crate) mod pull;
/// Live OpenAI server qualification harness (`xedeek qualify`).
pub mod qualify;
pub(crate) mod systemd;
/// Interactive `ratatui` terminal workbench (`xedeek tui`).
#[cfg(feature = "tui")]
pub mod tui;

pub use daemon::runner;
pub(crate) use engine::{mock, traits};

pub use bench::{
    format_bench_serve_markdown, run_bench_serve, run_bench_serve_with_memory_probe,
    BenchOutputFormat, BenchServeConfig, CacheMode, BENCH_SCHEMA_VERSION,
    BENCH_SERVE_SCHEMA_VERSION,
};
pub use cli::{
    BenchArgs, BenchServeArgs, BenchSubcommand, ChatArgs, Cli, Command, DaemonAction,
    DaemonInstallArgs, DaemonUninstallArgs, DoctorArgs, QualifyArgs, ServerTargetArgs, UseArgs,
};
pub use client::{send_chat_completion, ChatOutcome, DaemonControlClient, HttpDaemonClient};
pub use daemon::{start_daemon_supervisor, DaemonHandle};
pub use qualify::{
    format_qualify_summary, run_qualify, run_qualify_with_memory_probe, MemoryGatePolicy,
    ProcMemorySample, PromptPanel, QualifyConfig, QualifyReport, ResponseMode,
};
pub use runner::ProcessRunnerBackend;
pub use systemd::{
    install_daemon_with, journalctl_logs, systemctl_action, uninstall_daemon_with, OsCommandRunner,
    SystemCommandRunner,
};

/// Serializes `value` as pretty-printed JSON with a trailing newline and writes it atomically.
pub(crate) fn write_pretty_json<T: serde::Serialize>(
    value: &T,
    path: &std::path::Path,
    label: &str,
) -> anyhow::Result<()> {
    use anyhow::Context as _;
    let rendered = serde_json::to_string_pretty(value)
        .with_context(|| format!("failed to serialize {label}"))?;
    xedeek_core::write_atomic(path, format!("{rendered}\n").as_bytes())
        .with_context(|| format!("failed to write {label} to {}", path.display()))
}
