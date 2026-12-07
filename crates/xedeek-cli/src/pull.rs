//! CLI handler for `xedeek pull <repo_id>`: downloads a standard HuggingFace (or opt-in
//! ModelScope) repository into `<effective_models_dir>/<name>/` and registers a portable
//! relative-path entry in `$XDG_CONFIG_HOME/xedeek/models.json`.

use std::fmt::Write as _;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use xedeek_core::{DaemonConfig, ModelRegistry, ModelSpec, XdgPaths};
use xedeek_hf::{resolve_tokenizer_path, HfClient, RepoDownloadOptions, RepoDownloadProgress};

use crate::cli::PullArgs;

/// Structured report emitted by `xedeek --json pull <repo_id>`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct PullReport {
    /// Source HuggingFace or ModelScope repository ID.
    pub repo_id: String,
    /// Logical model alias and destination subdirectory name under `models_dir`.
    pub model_name: String,
    /// Resolved local directory populated with downloaded repository files.
    pub dest_dir: PathBuf,
    /// Whether `$XDG_CONFIG_HOME/xedeek/models.json` was updated with this model.
    pub registered: bool,
    /// Path to `models.json` when registered.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub registry_path: Option<PathBuf>,
    /// Repository-relative files freshly downloaded during this run.
    pub files_downloaded: Vec<String>,
    /// Repository-relative files skipped because matching local copies already existed.
    pub files_skipped: Vec<String>,
    /// Total bytes across all downloaded and skipped files.
    pub total_bytes: u64,
}

/// Sanitizes a user-supplied model name, HuggingFace repo ID (`Org/Model`), or local directory
/// basename into a safe single-component lowercase directory name under `models_dir`.
///
/// Rejects path traversal segments (`"."`, `".."`) and empty strings by returning `None`.
#[must_use]
pub fn sanitize_model_dir_name(raw: &str) -> Option<String> {
    let segment = raw
        .trim()
        .rsplit('/')
        .find(|part| !part.trim().is_empty())?
        .trim();
    if segment == "." || segment == ".." {
        return None;
    }

    let mut out = String::with_capacity(segment.len());
    let mut prev_dash = false;
    for ch in segment.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' || ch == '.' {
            out.push(ch.to_ascii_lowercase());
            prev_dash = false;
        } else if !prev_dash {
            out.push('-');
            prev_dash = true;
        }
    }
    let trimmed = out.trim_matches(|c| c == '-' || c == '.');
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_owned())
    }
}

/// Resolves the sanitized model alias for a `xedeek pull` invocation.
///
/// Prefers explicit `name` when provided; otherwise derives a lowercase, traversal-safe alias
/// from the `repo_id` basename (the segment after `/`).
///
/// # Errors
///
/// Returns an error if neither `name` nor `repo_id` yields a valid directory name.
pub fn resolve_pull_model_name(repo_id: &str, name: Option<&str>) -> Result<String> {
    let raw = name.unwrap_or(repo_id);
    let Some(sanitized) = sanitize_model_dir_name(raw) else {
        bail!("invalid model name derived from {raw:?}; pass a valid --name <ALIAS>");
    };
    Ok(sanitized)
}

/// Formats a [`PullReport`] as a concise human-readable terminal summary.
#[must_use]
pub fn format_pull_report(report: &PullReport) -> String {
    let mut out = String::new();
    let mib = (report.total_bytes as f64) / (1024.0 * 1024.0);
    let _ = writeln!(
        out,
        "Pulled {} -> {} ({} downloaded, {} skipped, {:.2} MiB)",
        report.repo_id,
        report.dest_dir.display(),
        report.files_downloaded.len(),
        report.files_skipped.len(),
        mib,
    );
    if report.registered {
        if let Some(ref reg_path) = report.registry_path {
            let _ = writeln!(
                out,
                "  Registered '{}' in {}",
                report.model_name,
                reg_path.display()
            );
        }
        let _ = writeln!(out, "  Next: xedeek use {}", report.model_name);
    }
    out
}

/// Executes the `xedeek pull` workflow and returns a structured [`PullReport`].
///
/// Progress lines are logged to `stderr` so `--json` stdout remains pure JSON.
///
/// # Errors
///
/// Returns an error if the alias/config is invalid, remote download fails, or registry saving
/// fails.
pub fn run_pull(args: &PullArgs, xdg: &XdgPaths) -> Result<PullReport> {
    let progress_cb = Arc::new(|p: &RepoDownloadProgress| {
        let status = if p.skipped { "skipped" } else { "downloaded" };
        let mib = (p.bytes as f64) / (1024.0 * 1024.0);
        eprintln!(
            "[{}/{}] {} {} ({mib:.2} MiB)",
            p.file_index, p.total_files, status, p.filename
        );
    });
    run_pull_with_progress(args, xdg, Some(progress_cb))
}

/// Executes the `xedeek pull` workflow with a caller-supplied progress callback (e.g. for TUI).
pub(crate) fn run_pull_with_progress(
    args: &PullArgs,
    xdg: &XdgPaths,
    progress_cb: Option<xedeek_hf::RepoProgressCallback>,
) -> Result<PullReport> {
    let model_name = resolve_pull_model_name(&args.repo_id, args.name.as_deref())?;
    let daemon_cfg_path = xdg.daemon_config_path();
    let daemon_cfg = DaemonConfig::load_or_default(&daemon_cfg_path)
        .with_context(|| format!("failed to load {}", daemon_cfg_path.display()))?;
    let models_dir = daemon_cfg.effective_models_dir(xdg);
    let dest_dir = models_dir.join(&model_name);

    let client = HfClient::new(
        format!("xedeek/{}", env!("CARGO_PKG_VERSION")),
        Duration::from_secs(args.timeout.max(1)),
    );
    let download_opts = RepoDownloadOptions {
        include_patterns: Vec::new(),
        skip_existing: !args.force,
        hf_endpoint: args.hf_endpoint.clone(),
        modelscope: args.modelscope,
        progress_cb,
    };
    let dl = client
        .download_repo(&args.repo_id, &dest_dir, &download_opts)
        .with_context(|| {
            format!(
                "failed to pull repository '{}' into {}",
                args.repo_id,
                dest_dir.display()
            )
        })?;

    let (registered, registry_path) = if args.no_register {
        (false, None)
    } else {
        let reg_path = xdg.models_registry_path();
        let mut reg = ModelRegistry::load_or_empty(&reg_path)
            .with_context(|| format!("failed to load {}", reg_path.display()))?;
        let mut spec = reg
            .get(&model_name)
            .cloned()
            .unwrap_or_else(|| ModelSpec::new(&model_name));
        spec.model = PathBuf::from(&model_name);
        if let Some(tok_abs) = resolve_tokenizer_path(&dest_dir, None) {
            if let Ok(rel) = tok_abs.strip_prefix(&models_dir) {
                spec.tokenizer = Some(rel.to_path_buf());
            }
        }
        reg.insert(model_name.clone(), spec)
            .with_context(|| format!("invalid model spec for '{model_name}'"))?;
        reg.save(&reg_path)
            .with_context(|| format!("failed to save {}", reg_path.display()))?;
        (true, Some(reg_path))
    };

    Ok(PullReport {
        repo_id: dl.repo_id,
        model_name,
        dest_dir: dl.dest_dir,
        registered,
        registry_path,
        files_downloaded: dl.files_downloaded,
        files_skipped: dl.files_skipped,
        total_bytes: dl.total_bytes,
    })
}

/// CLI entrypoint for `xedeek pull <repo_id>`.
#[expect(
    clippy::print_stdout,
    reason = "CLI pull command writes JSON or summary report to stdout"
)]
pub fn cmd_pull(args: &PullArgs, json: bool, xdg: &XdgPaths) -> Result<()> {
    let report = run_pull(args, xdg)?;
    if json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        print!("{}", format_pull_report(&report));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sanitize_model_dir_name_handles_repos_basenames_and_rejects_traversal() {
        assert_eq!(
            sanitize_model_dir_name("Qwen/Qwen4-35B-A3B").as_deref(),
            Some("qwen4-35b-a3b")
        );
        assert_eq!(
            sanitize_model_dir_name("  Qwen/Qwen3.8-Flash-Next/ ").as_deref(),
            Some("qwen3.8-flash-next")
        );
        assert_eq!(
            sanitize_model_dir_name("My Model (v1)").as_deref(),
            Some("my-model-v1")
        );
        assert_eq!(sanitize_model_dir_name(".."), None);
        assert_eq!(sanitize_model_dir_name("."), None);
        assert_eq!(sanitize_model_dir_name("   "), None);
        assert_eq!(sanitize_model_dir_name("///"), None);
    }

    #[test]
    fn resolve_pull_model_name_handles_explicit_alias_repo_basename_and_rejects_traversal() {
        assert_eq!(
            resolve_pull_model_name("Qwen/Qwen4-35B-A3B", None).expect("from repo"),
            "qwen4-35b-a3b"
        );
        assert_eq!(
            resolve_pull_model_name("Qwen/Qwen4-35B-A3B", Some("My-Custom_Alias"))
                .expect("from alias"),
            "my-custom_alias"
        );
        assert!(resolve_pull_model_name("Qwen/Qwen4-35B-A3B", Some("..")).is_err());
        assert!(resolve_pull_model_name("///", None).is_err());
    }
}
