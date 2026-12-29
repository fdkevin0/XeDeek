//! `xedeek-cli`: Safe Rust Ollama-like daemon supervisor, isolated model runner,
//! systemd user service installer, and CLI (`xedeek`).
//!
//! Enforces `#![forbid(unsafe_code)]` across all modules.

#![forbid(unsafe_code)]
#![cfg_attr(not(test), warn(clippy::unwrap_used))]

pub(crate) mod bench;
pub(crate) mod calibrate;
/// Curated model short-alias catalog and hardware-aware model recommendations.
pub mod catalog;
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
/// Self-management (`xedeek self`) and shell completions (`xedeek completions`).
pub mod self_manage;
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
pub use catalog::{
    format_recommendations, probe_hardware_capacity, probe_hardware_capacity_from,
    read_host_ram_bytes_from, recommend_models, resolve_curated_alias, CuratedModel,
    HardwareCapacity, ModelRecommendation, RecommendationReport, CURATED_MODELS,
};
pub use cli::{
    BenchArgs, BenchServeArgs, BenchSubcommand, ChatArgs, Cli, Command, CompletionShell,
    CompletionsArgs, DaemonAction, DaemonInstallArgs, DaemonUninstallArgs, DoctorArgs, LsArgs,
    QualifyArgs, RunArgs, SelfAction, SelfInstallArgs, SelfUninstallArgs, SelfUpdateArgs,
    ServerTargetArgs, UseArgs,
};
pub use client::{
    send_chat_completion, send_chat_messages, ChatOutcome, DaemonControlClient, HttpDaemonClient,
};
pub use daemon::systemd::{
    install_daemon_with, journalctl_logs, systemctl_action, uninstall_daemon_with, OsCommandRunner,
    SystemCommandRunner,
};
pub use daemon::{start_daemon_supervisor, DaemonHandle};
pub use qualify::{
    format_qualify_summary, run_qualify, run_qualify_with_memory_probe, MemoryGatePolicy,
    ProcMemorySample, PromptPanel, QualifyConfig, QualifyReport, ResponseMode,
};
pub use runner::ProcessRunnerBackend;
pub use self_manage::{
    detect_missing_gpu_groups_from, format_self_install_report, format_self_uninstall_report,
    format_self_update_report, install_self_with, parse_sha256sums, prev_backup_path,
    uninstall_self_with, update_self_with, validate_release_tag, write_completions, SelfInstallEnv,
    SelfInstallReport, SelfUninstallReport, SelfUpdateEnv, SelfUpdateReport, SelfUpdateStatus,
    GITHUB_REPO_URL,
};

/// Compile-time XeDeek version (`XEDEEK_VERSION` override, falling back to `CARGO_PKG_VERSION`).
///
/// Defined in the leaf `xedeek-cli` crate so CalVer builds only recompile the CLI rather than
/// invalidating the entire Cargo workspace cache.
pub const XEDEEK_VERSION: &str = match option_env!("XEDEEK_VERSION") {
    Some(v) if !v.is_empty() => v,
    _ => env!("CARGO_PKG_VERSION"),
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

#[cfg(test)]
mod tests {
    use super::XEDEEK_VERSION;

    #[test]
    fn xedeek_version_matches_compile_time_env_or_pkg_version() {
        assert_ne!(XEDEEK_VERSION, "");
        assert_eq!(
            XEDEEK_VERSION,
            option_env!("XEDEEK_VERSION")
                .filter(|v| !v.is_empty())
                .unwrap_or(env!("CARGO_PKG_VERSION"))
        );
    }
}
