//! CLI handler for `xedeek pull <repo_id[:quant]>`: downloads HuggingFace repositories into the
//! standard HF Hub cache (`$HUGGINGFACE_HUB_CACHE` / `$HF_HOME/hub` /
//! `$XDG_CACHE_HOME/huggingface/hub` / `~/.cache/huggingface/hub`), reuses complete cached
//! snapshots zero-copy, supports opt-in ModelScope (`--modelscope` / `ms:`), and registers
//! entries in `$XDG_CONFIG_HOME/xedeek/models.json`.

use std::collections::BTreeMap;
use std::fmt::{self, Write as _};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use xedeek_core::{ModelRegistry, ModelSpec};
use xedeek_model_io::{
    discover_cached_hf_model, has_gguf_extension, is_external_ple_filename, is_mmproj_filename,
    parse_split_gguf_name, resolve_tokenizer_path, select_companion_external_ple_file,
    select_gguf_repo_files, CachedHfModel, HfClient, RepoDownloadOptions, RepoDownloadProgress,
    RepoFileEntry, SplitGgufName, DEFAULT_HF_REVISION,
};
use xedeek_server::DaemonConfig;
use xedeek_sys::XdgPaths;

use crate::catalog::{resolve_curated_alias, CuratedModel};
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

fn ascii_slug(raw: &str, keep_dot_underscore: bool) -> String {
    let mut out = String::with_capacity(raw.len());
    let mut prev_dash = false;
    for ch in raw.chars() {
        if ch.is_ascii_alphanumeric() || (keep_dot_underscore && (ch == '_' || ch == '.')) {
            out.push(ch.to_ascii_lowercase());
            prev_dash = false;
        } else if !prev_dash {
            out.push('-');
            prev_dash = true;
        }
    }
    out.trim_matches(|c| c == '-' || (keep_dot_underscore && c == '.'))
        .to_owned()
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
    let trimmed = ascii_slug(segment, true);
    (!trimmed.is_empty()).then_some(trimmed)
}

/// Single available GGUF quantization group reported when a multi-quant repo is pulled without a selector.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GgufQuantListing {
    /// Display label (e.g. `"Qwen3-0.6B-Q4_K_M.gguf"` or `"Q4_K_M/Model-00001-of-00003.gguf (3 shards)"`).
    pub label: String,
    /// Ordered repository-relative files belonging to this quantization.
    pub files: Vec<String>,
    /// Total known remote byte size across all shards, if reported by Hub metadata.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub total_bytes: Option<u64>,
}

/// Structured error returned when a GGUF repository has multiple quantizations and no selector was provided.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MultipleGgufQuantsError {
    /// Error code for machine-readable `--json` diagnostics.
    pub error: String,
    /// Source repository ID.
    pub repo_id: String,
    /// Human-readable guidance message.
    pub message: String,
    /// Available GGUF quantizations and their byte sizes.
    pub available_quants: Vec<GgufQuantListing>,
}

impl fmt::Display for MultipleGgufQuantsError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(f, "{}", self.message)?;
        for q in &self.available_quants {
            match q.total_bytes {
                Some(b) => writeln!(
                    f,
                    "  - {} ({:.2} MiB)",
                    q.label,
                    (b as f64) / (1024.0 * 1024.0)
                )?,
                None => writeln!(f, "  - {}", q.label)?,
            }
        }
        write!(
            f,
            "Hint: pass `xedeek pull {}:Q4_K_M` (or `--quant <TAG>` / `--file <GLOB>`)",
            self.repo_id
        )
    }
}

impl std::error::Error for MultipleGgufQuantsError {}

/// Strips an optional `ms:` ModelScope prefix from `repo_arg`, returning `(clean_arg, is_modelscope)`.
#[must_use]
pub fn strip_modelscope_prefix(repo_arg: &str) -> (&str, bool) {
    let trimmed = repo_arg.trim();
    match trimmed
        .strip_prefix("ms:")
        .or_else(|| trimmed.strip_prefix("MS:"))
    {
        Some(rest) if !rest.starts_with("//") => (rest.trim(), true),
        _ => (trimmed, false),
    }
}

/// Splits `<org>/<repo>[:<QUANT>]` and `--quant` / `--file` into `(base_repo_id, optional_selector)`.
pub fn split_pull_repo_and_selector<'a>(
    repo_arg: &'a str,
    quant: Option<&'a str>,
    file: Option<&'a str>,
) -> Result<(&'a str, Option<&'a str>)> {
    let trimmed = repo_arg.trim();
    if trimmed.contains("://") {
        bail!("expected <org>/<repo>[:<QUANT>], not a full URL: {repo_arg:?}");
    }
    let flag_sel = quant.or(file).map(str::trim).filter(|s| !s.is_empty());
    if let Some((base, inline_raw)) = trimmed.split_once(':') {
        let inline = inline_raw.trim();
        if inline.is_empty() {
            bail!("empty GGUF quantization selector after ':' in {repo_arg:?}");
        }
        if flag_sel.is_some() {
            bail!(
                "cannot combine `<repo>:<QUANT>` suffix in {repo_arg:?} with `--quant` or `--file`"
            );
        }
        Ok((base, Some(inline)))
    } else {
        Ok((trimmed, flag_sel))
    }
}

/// Normalizes a GGUF selector (`:Q4_K_M`, `:UD-Q4_K_XL`, `*Q4_K_M*.gguf`, or shard filename)
/// into a hyphen-separated lowercase suffix (`"q4-k-m"`, `"ud-q4-k-xl"`).
#[must_use]
pub fn normalize_gguf_quant_suffix(raw_selector: &str, repo_alias_base: &str) -> Option<String> {
    let s = raw_selector.trim().trim_start_matches(':').trim();
    let without_shard = match parse_split_gguf_name(s) {
        Some(Ok(SplitGgufName { base, .. })) => base,
        _ if s.len() > 5 && s[s.len() - 5..].eq_ignore_ascii_case(".gguf") => &s[..s.len() - 5],
        _ => s,
    };
    let leaf = without_shard
        .rsplit('/')
        .find(|p| !p.trim().is_empty())
        .unwrap_or(without_shard);
    let slug = ascii_slug(leaf, false);
    if slug.is_empty() {
        return None;
    }
    let repo_stem = repo_alias_base
        .strip_suffix("-gguf")
        .unwrap_or(repo_alias_base);
    let repo_slug = ascii_slug(repo_stem, false);
    if !repo_slug.is_empty() {
        if let Some(stripped) = slug
            .strip_prefix(&format!("{repo_slug}-"))
            .filter(|r| !r.is_empty())
        {
            return Some(stripped.to_owned());
        }
    }
    Some(slug)
}

/// Resolves the sanitized model alias and download subdirectory name for `xedeek pull`.
///
/// Prefers explicit `name` when provided; otherwise derives a lowercase, traversal-safe alias
/// from `base_repo_id` and appends the normalized GGUF quantization suffix (e.g.
/// `qwen3-0.6b-gguf-q4-k-m`) when `selector` is set.
pub fn resolve_pull_model_name(
    base_repo_id: &str,
    selector: Option<&str>,
    name: Option<&str>,
) -> Result<String> {
    if let Some(explicit) = name {
        let Some(sanitized) = sanitize_model_dir_name(explicit) else {
            bail!("invalid model name derived from {explicit:?}; pass a valid --name <ALIAS>");
        };
        return Ok(sanitized);
    }
    let Some(base) = sanitize_model_dir_name(base_repo_id) else {
        bail!("invalid model name derived from {base_repo_id:?}; pass a valid --name <ALIAS>");
    };
    if let Some(sel) = selector {
        let Some(suffix) = normalize_gguf_quant_suffix(sel, &base) else {
            bail!("invalid GGUF selector {sel:?}; pass a valid --name <ALIAS>");
        };
        Ok(format!("{base}-{suffix}"))
    } else {
        Ok(base)
    }
}

struct QuantGroupAcc<'a> {
    label: String,
    items: Vec<(u32, &'a RepoFileEntry)>,
}

fn collect_gguf_quant_listings(repo_files: &[RepoFileEntry]) -> Vec<GgufQuantListing> {
    let mut grouped: BTreeMap<String, QuantGroupAcc<'_>> = BTreeMap::new();
    for entry in repo_files {
        let rfile = entry.rfilename.as_str();
        if !has_gguf_extension(Path::new(rfile))
            || is_mmproj_filename(rfile)
            || is_external_ple_filename(rfile)
        {
            continue;
        }
        let (key, label, idx) = match parse_split_gguf_name(rfile) {
            Some(Ok(SplitGgufName {
                base,
                index,
                count,
                ext,
            })) => (
                base.to_owned(),
                format!("{base}-00001-of-{count:05}{ext} ({count} shards)"),
                index,
            ),
            _ => (
                rfile[..rfile.len().saturating_sub(5)].to_owned(),
                rfile.to_owned(),
                1,
            ),
        };
        grouped
            .entry(key)
            .or_insert_with(|| QuantGroupAcc {
                label,
                items: Vec::new(),
            })
            .items
            .push((idx, entry));
    }
    grouped
        .into_values()
        .map(|mut acc| {
            acc.items.sort_by(|a, b| {
                a.0.cmp(&b.0)
                    .then_with(|| a.1.rfilename.cmp(&b.1.rfilename))
            });
            let total_bytes = acc
                .items
                .iter()
                .try_fold(0u64, |sum, (_, e)| e.size.map(|s| sum.saturating_add(s)));
            let files = acc
                .items
                .into_iter()
                .map(|(_, e)| e.rfilename.clone())
                .collect();
            GgufQuantListing {
                label: acc.label,
                files,
                total_bytes,
            }
        })
        .collect()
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

/// Resolves a `pull` target argument, expanding curated short aliases (e.g. `qwen4-35b`) to
/// their canonical HuggingFace repository ID while leaving `<org>/<repo>[:<quant>]` unchanged.
#[must_use]
pub fn expand_pull_curated_alias(repo_arg: &str) -> (&str, Option<&'static CuratedModel>) {
    let trimmed = repo_arg.trim();
    if !trimmed.contains('/') && !trimmed.contains(':') {
        if let Some(entry) = resolve_curated_alias(trimmed) {
            return (entry.hf_repo, Some(entry));
        }
    }
    (trimmed, None)
}

fn register_pulled_model(
    xdg: &XdgPaths,
    models_dir: &Path,
    dest_dir: &Path,
    model_name: &str,
    gguf_entry_rel: Option<&str>,
    relative_to_models_dir: bool,
) -> Result<PathBuf> {
    let reg_path = xdg.models_registry_path();
    let mut reg = ModelRegistry::load_or_empty(&reg_path)
        .with_context(|| format!("failed to load {}", reg_path.display()))?;
    let mut spec = reg
        .get(model_name)
        .cloned()
        .unwrap_or_else(|| ModelSpec::new(model_name));
    if let Some(entry_rel) = gguf_entry_rel {
        spec.model = if relative_to_models_dir {
            PathBuf::from(model_name).join(entry_rel)
        } else {
            dest_dir.join(entry_rel)
        };
        spec.tokenizer = None;
    } else {
        spec.model = if relative_to_models_dir {
            PathBuf::from(model_name)
        } else {
            dest_dir.to_path_buf()
        };
        if let Some(tok_abs) = resolve_tokenizer_path(dest_dir, None) {
            spec.tokenizer = if relative_to_models_dir {
                tok_abs.strip_prefix(models_dir).ok().map(Path::to_path_buf)
            } else {
                Some(tok_abs)
            };
        }
    }
    reg.insert(model_name.to_owned(), spec)
        .with_context(|| format!("invalid model spec for '{model_name}'"))?;
    reg.save(&reg_path)
        .with_context(|| format!("failed to save {}", reg_path.display()))?;
    Ok(reg_path)
}

fn finish_cached_pull(
    args: &PullArgs,
    xdg: &XdgPaths,
    models_dir: &Path,
    base_repo_id: &str,
    model_name: String,
    cached: CachedHfModel,
    progress_cb: Option<&xedeek_model_io::RepoProgressCallback>,
) -> Result<PullReport> {
    let total_files = cached.files.len();
    let mut files_skipped = Vec::with_capacity(total_files);
    let mut total_bytes = 0u64;
    for (idx, (filename, bytes)) in cached.files.into_iter().enumerate() {
        total_bytes = total_bytes.saturating_add(bytes);
        if let Some(cb) = progress_cb {
            cb(&RepoDownloadProgress {
                file_index: idx + 1,
                total_files,
                filename: filename.clone(),
                skipped: true,
                bytes,
            });
        }
        files_skipped.push(filename);
    }

    let gguf_entry_rel = if cached.is_gguf {
        cached
            .model_path
            .strip_prefix(&cached.snapshot_dir)
            .ok()
            .map(|p| p.to_string_lossy().replace('\\', "/"))
    } else {
        None
    };

    let (registered, registry_path) = if args.no_register {
        (false, None)
    } else {
        let reg_path = register_pulled_model(
            xdg,
            models_dir,
            &cached.snapshot_dir,
            &model_name,
            gguf_entry_rel.as_deref(),
            false,
        )?;
        (true, Some(reg_path))
    };

    Ok(PullReport {
        repo_id: base_repo_id.to_owned(),
        model_name,
        dest_dir: cached.snapshot_dir,
        registered,
        registry_path,
        files_downloaded: Vec::new(),
        files_skipped,
        total_bytes,
    })
}

fn plan_gguf_download(
    base_repo_id: &str,
    repo_files: &[RepoFileEntry],
    selector: Option<&str>,
) -> Result<(Vec<String>, Option<String>)> {
    let listings = collect_gguf_quant_listings(repo_files);
    if selector.is_none() && listings.len() > 1 {
        return Err(anyhow::Error::new(MultipleGgufQuantsError {
            error: "multiple_gguf_quantizations".to_owned(),
            repo_id: base_repo_id.to_owned(),
            message: format!(
                "repository '{base_repo_id}' contains {} GGUF quantizations; specify <repo>:<QUANT> or --quant:",
                listings.len()
            ),
            available_quants: listings,
        }));
    }
    let selected = select_gguf_repo_files(repo_files, selector)
        .with_context(|| format!("failed to select GGUF files in repository '{base_repo_id}'"))?;
    let entry_rel = selected[0].rfilename.clone();
    let mut patterns: Vec<String> = selected.into_iter().map(|e| e.rfilename).collect();
    let explicit_aux = selector.is_some_and(|s| {
        let l = s.to_ascii_lowercase();
        l.contains("mmproj") || l.contains("ngram") || l.contains("engram")
    });
    if !explicit_aux {
        if let Some(ple) = select_companion_external_ple_file(repo_files) {
            if let Some(Ok(SplitGgufName { base, .. })) = parse_split_gguf_name(&ple.rfilename) {
                let mut shards: Vec<(u32, String)> = repo_files
                    .iter()
                    .filter_map(|e| match parse_split_gguf_name(&e.rfilename) {
                        Some(Ok(s)) if s.base == base => Some((s.index, e.rfilename.clone())),
                        _ => None,
                    })
                    .collect();
                shards.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
                for (_, rfile) in shards {
                    if !patterns.contains(&rfile) {
                        patterns.push(rfile);
                    }
                }
            } else if !patterns.contains(&ple.rfilename) {
                patterns.push(ple.rfilename);
            }
        }
    }
    Ok((patterns, Some(entry_rel)))
}

struct PullPlan<'a> {
    models_dir: &'a Path,
    hf_cache_root: &'a Path,
    base_repo_id: &'a str,
    selector: Option<&'a str>,
    model_name: String,
    effective_modelscope: bool,
}

fn execute_remote_pull(
    args: &PullArgs,
    xdg: &XdgPaths,
    plan: PullPlan<'_>,
    progress_cb: Option<xedeek_model_io::RepoProgressCallback>,
) -> Result<PullReport> {
    let PullPlan {
        models_dir,
        hf_cache_root,
        base_repo_id,
        selector,
        model_name,
        effective_modelscope,
    } = plan;
    let client = HfClient::new(
        format!("xedeek/{}", crate::XEDEEK_VERSION),
        Duration::from_secs(args.timeout.max(1)),
    );
    let repo_files = client
        .list_repo_files(
            base_repo_id,
            args.hf_endpoint.as_deref(),
            effective_modelscope,
        )
        .with_context(|| format!("failed to list files in repository '{base_repo_id}'"))?;

    let has_safetensors = repo_files
        .iter()
        .any(|f| f.rfilename.ends_with(".safetensors"));
    let has_gguf = repo_files.iter().any(|f| {
        has_gguf_extension(Path::new(&f.rfilename))
            && !is_mmproj_filename(&f.rfilename)
            && !is_external_ple_filename(&f.rfilename)
    });
    let is_gguf_pull = selector.is_some() || (!has_safetensors && has_gguf);

    let (include_patterns, gguf_entry_rel) = if is_gguf_pull {
        plan_gguf_download(base_repo_id, &repo_files, selector)?
    } else {
        (Vec::new(), None)
    };

    let download_opts = RepoDownloadOptions {
        include_patterns,
        skip_existing: !args.force,
        hf_endpoint: args.hf_endpoint.clone(),
        modelscope: effective_modelscope,
        progress_cb,
    };
    let dl = if effective_modelscope {
        let dest_dir = models_dir.join(&model_name);
        client
            .download_repo(base_repo_id, &dest_dir, &download_opts)
            .with_context(|| {
                format!(
                    "failed to pull ModelScope repository '{base_repo_id}' into {}",
                    dest_dir.display()
                )
            })?
    } else {
        client
            .download_repo_to_hf_cache(
                base_repo_id,
                DEFAULT_HF_REVISION,
                hf_cache_root,
                &download_opts,
            )
            .with_context(|| {
                format!(
                    "failed to pull repository '{base_repo_id}' into HF Hub cache {}",
                    hf_cache_root.display()
                )
            })?
    };

    let (registered, registry_path) = if args.no_register {
        (false, None)
    } else {
        let reg_path = register_pulled_model(
            xdg,
            models_dir,
            &dl.dest_dir,
            &model_name,
            gguf_entry_rel.as_deref(),
            effective_modelscope,
        )?;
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

/// Executes the `xedeek pull` workflow with a caller-supplied progress callback (e.g. for TUI).
pub(crate) fn run_pull_with_progress(
    args: &PullArgs,
    xdg: &XdgPaths,
    progress_cb: Option<xedeek_model_io::RepoProgressCallback>,
) -> Result<PullReport> {
    let (repo_without_ms, ms_prefix) = strip_modelscope_prefix(&args.repo_id);
    let effective_modelscope = args.modelscope || ms_prefix;
    let (expanded_repo, curated) = expand_pull_curated_alias(repo_without_ms);
    let (base_repo_id, selector) =
        split_pull_repo_and_selector(expanded_repo, args.quant.as_deref(), args.file.as_deref())?;
    let default_name = args
        .name
        .as_deref()
        .or_else(|| curated.map(|entry| entry.alias));
    let model_name = resolve_pull_model_name(base_repo_id, selector, default_name)?;
    let daemon_cfg_path = xdg.daemon_config_path();
    let daemon_cfg = DaemonConfig::load_or_default(&daemon_cfg_path)
        .with_context(|| format!("failed to load {}", daemon_cfg_path.display()))?;
    let models_dir = daemon_cfg.effective_models_dir(xdg);
    let hf_cache_root = xdg.hf_hub_cache_dir();

    if !effective_modelscope && !args.force {
        if let Ok(Some(cached)) =
            discover_cached_hf_model(&hf_cache_root, base_repo_id, selector, DEFAULT_HF_REVISION)
        {
            return finish_cached_pull(
                args,
                xdg,
                &models_dir,
                base_repo_id,
                model_name,
                cached,
                progress_cb.as_ref(),
            );
        }
    }

    execute_remote_pull(
        args,
        xdg,
        PullPlan {
            models_dir: &models_dir,
            hf_cache_root: &hf_cache_root,
            base_repo_id,
            selector,
            model_name,
            effective_modelscope,
        },
        progress_cb,
    )
}

/// CLI entrypoint for `xedeek pull <repo_id[:quant]>`.
#[expect(
    clippy::print_stdout,
    reason = "CLI pull command writes JSON or summary report to stdout"
)]
pub fn cmd_pull(args: &PullArgs, json: bool, xdg: &XdgPaths) -> Result<()> {
    match run_pull(args, xdg) {
        Ok(report) => {
            if json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                print!("{}", format_pull_report(&report));
            }
            Ok(())
        }
        Err(err) => {
            if json {
                if let Some(multi) = err.downcast_ref::<MultipleGgufQuantsError>() {
                    println!("{}", serde_json::to_string_pretty(multi)?);
                }
            }
            Err(err)
        }
    }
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
            resolve_pull_model_name("Qwen/Qwen4-35B-A3B", None, None).expect("from repo"),
            "qwen4-35b-a3b"
        );
        assert_eq!(
            resolve_pull_model_name("Qwen/Qwen4-35B-A3B", None, Some("My-Custom_Alias"))
                .expect("from alias"),
            "my-custom_alias"
        );
        assert!(resolve_pull_model_name("Qwen/Qwen4-35B-A3B", None, Some("..")).is_err());
        assert!(resolve_pull_model_name("///", None, None).is_err());
    }

    #[test]
    fn gguf_selector_alias_isolation_and_colon_splitting() {
        assert_eq!(
            split_pull_repo_and_selector("unsloth/Qwen3-0.6B-GGUF:Q4_K_M", None, None).unwrap(),
            ("unsloth/Qwen3-0.6B-GGUF", Some("Q4_K_M"))
        );
        assert!(
            split_pull_repo_and_selector("unsloth/Qwen3-0.6B-GGUF:Q4_K_M", Some("Q8_0"), None)
                .is_err()
        );
        assert!(
            split_pull_repo_and_selector("https://huggingface.co/org/repo", None, None).is_err()
        );

        assert_eq!(
            resolve_pull_model_name("unsloth/Qwen3-0.6B-GGUF", Some("Q4_K_M"), None).unwrap(),
            "qwen3-0.6b-gguf-q4-k-m"
        );
        assert_eq!(
            resolve_pull_model_name("unsloth/Qwen3-0.6B-GGUF", Some("Q8_0"), None).unwrap(),
            "qwen3-0.6b-gguf-q8-0"
        );
        assert_eq!(
            resolve_pull_model_name("unsloth/Qwen3-0.6B-GGUF", Some("UD-Q4_K_XL"), None).unwrap(),
            "qwen3-0.6b-gguf-ud-q4-k-xl"
        );
        assert_eq!(
            resolve_pull_model_name("unsloth/Qwen3-0.6B-GGUF", Some("*Q4_K_M*.gguf"), None)
                .unwrap(),
            "qwen3-0.6b-gguf-q4-k-m"
        );
        assert_eq!(
            resolve_pull_model_name(
                "unsloth/Qwen3-0.6B-GGUF",
                Some("Qwen3-0.6B-Q4_K_M.gguf"),
                None
            )
            .unwrap(),
            "qwen3-0.6b-gguf-q4-k-m"
        );
        assert_eq!(
            resolve_pull_model_name(
                "unsloth/Qwen3-0.6B-GGUF",
                Some("Q4_K_M"),
                Some("qwen3-custom")
            )
            .unwrap(),
            "qwen3-custom"
        );
    }

    #[test]
    fn strip_modelscope_prefix_handles_ms_prefix_and_standard_hf_ids() {
        assert_eq!(
            strip_modelscope_prefix("ms:Qwen/Qwen3-8B"),
            ("Qwen/Qwen3-8B", true)
        );
        assert_eq!(
            strip_modelscope_prefix("MS:Qwen/Qwen3-8B-GGUF:Q4_K_M"),
            ("Qwen/Qwen3-8B-GGUF:Q4_K_M", true)
        );
        assert_eq!(
            strip_modelscope_prefix("Qwen/Qwen3-8B:Q4_K_M"),
            ("Qwen/Qwen3-8B:Q4_K_M", false)
        );
    }

    #[test]
    fn plan_gguf_download_prefers_q8_0_companion_ple_and_honors_explicit_file() {
        let mk = |rfilename: &str| RepoFileEntry {
            rfilename: rfilename.to_owned(),
            size: None,
        };
        let bf16 = "ngram/Qwen4-35B-A3B-ngram-BF16.gguf";
        let files = vec![
            mk("Qwen4-35B-A3B-IQ3_XXS.gguf"),
            mk("Qwen4-35B-A3B-Q4_K_M.gguf"),
            mk(bf16),
            mk("ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf"),
        ];

        let (repo, sel_q) = split_pull_repo_and_selector(
            "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF:IQ3_XXS",
            None,
            None,
        )
        .unwrap();
        let (patterns_auto, entry_auto) = plan_gguf_download(repo, &files, sel_q).unwrap();
        assert_eq!(entry_auto.as_deref(), Some("Qwen4-35B-A3B-IQ3_XXS.gguf"));
        assert_eq!(
            patterns_auto,
            vec![
                "Qwen4-35B-A3B-IQ3_XXS.gguf",
                "ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf"
            ]
        );

        let (repo_f, sel_f) = split_pull_repo_and_selector(
            "ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF",
            None,
            Some(bf16),
        )
        .unwrap();
        let (patterns_explicit, entry_explicit) =
            plan_gguf_download(repo_f, &files, sel_f).unwrap();
        assert_eq!(entry_explicit.as_deref(), Some(bf16));
        assert_eq!(patterns_explicit, vec![bf16]);

        let split_files = vec![
            mk("Qwen4-35B-A3B-IQ3_XXS.gguf"),
            mk("ngram/Qwen4-35B-A3B-ngram-BF16-00001-of-00002.gguf"),
            mk("ngram/Qwen4-35B-A3B-ngram-BF16-00002-of-00002.gguf"),
            mk("ngram/Qwen4-35B-A3B-ngram-Q8_0-00002-of-00002.gguf"),
            mk("ngram/Qwen4-35B-A3B-ngram-Q8_0-00001-of-00002.gguf"),
        ];
        let (patterns_split, _) = plan_gguf_download(repo, &split_files, Some("IQ3_XXS")).unwrap();
        assert_eq!(
            patterns_split,
            vec![
                "Qwen4-35B-A3B-IQ3_XXS.gguf",
                "ngram/Qwen4-35B-A3B-ngram-Q8_0-00001-of-00002.gguf",
                "ngram/Qwen4-35B-A3B-ngram-Q8_0-00002-of-00002.gguf"
            ]
        );
    }
}
