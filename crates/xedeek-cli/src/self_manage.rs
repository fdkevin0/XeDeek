//! Self-management subcommands (`xedeek self install|update|uninstall`) and shell
//! completion generation (`xedeek completions <bash|zsh|fish>`).

use std::collections::HashSet;
use std::ffi::OsStr;
use std::fmt::Write as _;
use std::fs;
use std::io::{Read, Write};
use std::path::{Component, Path, PathBuf};
use std::time::Duration;

use anyhow::{bail, Context, Result};
use clap::CommandFactory;
use flate2::read::GzDecoder;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use tar::Archive;
use ureq::Agent;
use xedeek_core::{write_atomic, AtomicTempFile};
use xedeek_model_io::build_native_tls_config;
use xedeek_server::DaemonConfig;
use xedeek_sys::XdgPaths;

use crate::cli::{
    Cli, CompletionShell, DaemonInstallArgs, DaemonUninstallArgs, SelfInstallArgs,
    SelfUninstallArgs, SelfUpdateArgs,
};
use crate::daemon::systemd::{
    install_daemon_with, query_systemd_active_state, stage_atomic_copy, systemctl_action,
    uninstall_daemon_with, SystemCommandRunner,
};

/// Canonical GitHub repository URL used for `xedeek self update` release discovery and downloads.
pub const GITHUB_REPO_URL: &str = "https://github.com/fdkevin0/XeDeek";

const MAX_RELEASE_TARBALL_BYTES: u64 = 512 * 1024 * 1024;
const MAX_CHECKSUMS_BYTES: u64 = 1024 * 1024;
const REQUIRED_GPU_GROUPS: &[&str] = &["render", "video"];
const PATH_EXPORT_MARKER: &str = "# Added by xedeek self install";

/// Injectable environment seam for [`install_self_with`].
#[derive(Debug, Clone)]
pub struct SelfInstallEnv<'a> {
    /// Path to the currently running `xedeek` executable.
    pub current_exe: &'a Path,
    /// User home directory (used for default `~/.local/bin` and shell RC path edits).
    pub home_dir: &'a Path,
    /// Ambient `PATH` environment value for checking whether the install directory is on `PATH`.
    pub path_env: Option<&'a OsStr>,
    /// Ambient `SHELL` environment value (e.g. `/bin/bash`, `/usr/bin/zsh`, `/usr/bin/fish`).
    pub shell: Option<&'a str>,
    /// GPU access groups (`render`, `video`) missing from the current user session.
    pub missing_gpu_groups: Vec<String>,
}

/// Structured summary returned by [`install_self_with`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SelfInstallReport {
    /// Final installed executable path (`<dir>/xedeek`).
    pub installed_exe: PathBuf,
    /// Whether `<dir>` is already present in `PATH`.
    pub in_path: bool,
    /// Shell RC file updated when `--modify-path` appended an export snippet.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub modified_rc_file: Option<PathBuf>,
    /// Missing Linux GPU access groups (`render`, `video`).
    pub missing_gpu_groups: Vec<String>,
    /// Actionable `usermod` guidance when GPU groups are missing.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub gpu_group_guidance: Option<String>,
    /// Installed `xedeek.service` path when `--with-daemon` was requested.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub daemon_unit_path: Option<PathBuf>,
}

/// Injectable environment seam for [`update_self_with`].
#[derive(Debug, Clone)]
pub struct SelfUpdateEnv<'a> {
    /// Base release URL (defaults to [`GITHUB_REPO_URL`]; loopback HTTP URL in tests).
    pub release_base_url: &'a str,
    /// Currently running XeDeek version (defaults to [`crate::XEDEEK_VERSION`]).
    pub current_version: &'a str,
    /// Target executable path to update atomically.
    pub target_exe: &'a Path,
    /// Whether `xedeek.service` is currently active and must be restarted + health-checked.
    pub service_active: bool,
    /// Optional daemon `/health` URL to probe after restarting an active service.
    pub health_url: Option<&'a str>,
    /// Number of `/health` probe attempts after service restart (`>= 1`).
    pub health_retries: usize,
    /// Delay between failed `/health` probe attempts (`Duration::ZERO` in offline tests).
    pub health_retry_delay: Duration,
}

/// Outcome state of a `xedeek self update` invocation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SelfUpdateStatus {
    /// Installed version already matches the target release tag.
    UpToDate,
    /// A newer (or different target) release is available (`--check` mode).
    UpdateAvailable,
    /// Binary was downloaded, verified, and atomically replaced on disk.
    Updated,
}

/// Structured summary returned by [`update_self_with`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SelfUpdateReport {
    /// Currently installed version prior to update.
    pub current_version: String,
    /// Target release tag (e.g. `v0.20261229.8`).
    pub target_tag: String,
    /// Outcome status (`up_to_date`, `update_available`, or `updated`).
    pub status: SelfUpdateStatus,
    /// SHA-256 hex digest verified for the downloaded archive, if downloaded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub verified_sha256: Option<String>,
    /// Path to the preserved `<exe>.prev` backup, if written.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub backup_path: Option<PathBuf>,
    /// `true` when an active `xedeek.service` was restarted and passed `/health`.
    pub service_restarted: bool,
}

/// Structured summary returned by [`uninstall_self_with`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SelfUninstallReport {
    /// Installed binary path that was removed, if it existed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub removed_exe: Option<PathBuf>,
    /// Backup `.prev` binary path that was removed, if it existed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub removed_backup: Option<PathBuf>,
    /// Whether `--purge` removed XDG config/state/cache/runtime directories.
    pub purged: bool,
}

/// Writes shell completion scripts for `xedeek` to `writer`.
pub fn write_completions(shell: CompletionShell, writer: &mut impl Write) {
    let mut cmd = Cli::command();
    let generator = match shell {
        CompletionShell::Bash => clap_complete::Shell::Bash,
        CompletionShell::Zsh => clap_complete::Shell::Zsh,
        CompletionShell::Fish => clap_complete::Shell::Fish,
    };
    clap_complete::generate(generator, &mut cmd, "xedeek", writer);
}

/// Computes the sibling `<exe>.prev` backup path for `exe`.
#[must_use]
pub fn prev_backup_path(exe: &Path) -> PathBuf {
    let mut os = exe.as_os_str().to_os_string();
    os.push(".prev");
    PathBuf::from(os)
}

/// Validates a CalVer release tag (`v0.YYYYMMDD.N` or similar `v<digit>...`) against path traversal
/// and unexpected URL/shell characters.
pub fn validate_release_tag(raw: &str) -> Result<&str> {
    let tag = raw.trim();
    if tag.is_empty()
        || tag.contains("..")
        || !tag.starts_with('v')
        || !tag.as_bytes().get(1).is_some_and(u8::is_ascii_digit)
        || !tag
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-'))
    {
        bail!("invalid release tag {raw:?}");
    }
    Ok(tag)
}

/// Normalizes a version or release tag by stripping a leading `v` for equality comparison.
#[must_use]
pub fn normalize_version(raw: &str) -> &str {
    let trimmed = raw.trim();
    trimmed.strip_prefix('v').unwrap_or(trimmed)
}

/// Parses a `SHA256SUMS.txt` manifest and returns the exact lowercase 64-hex SHA-256 digest
/// for `asset`.
pub fn parse_sha256sums(contents: &str, asset: &str) -> Result<String> {
    for line in contents.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }
        let mut parts = trimmed.split_whitespace();
        let Some(digest) = parts.next() else {
            continue;
        };
        let Some(raw_name) = parts.next() else {
            continue;
        };
        let name = raw_name.trim_start_matches('*').trim_start_matches("./");
        if name == asset {
            if digest.len() != 64 || !digest.bytes().all(|b| b.is_ascii_hexdigit()) {
                bail!("malformed SHA-256 digest for {asset} in SHA256SUMS.txt");
            }
            return Ok(digest.to_ascii_lowercase());
        }
    }
    bail!("asset '{asset}' not found in SHA256SUMS.txt")
}

/// Detects which of `["render", "video"]` exist in `etc_group_path` while missing from the
/// active supplementary GIDs in `proc_status_path` (`/proc/self/status`).
#[must_use]
pub fn detect_missing_gpu_groups_from(
    proc_status_path: &Path,
    etc_group_path: &Path,
) -> Vec<String> {
    let Ok(status_text) = fs::read_to_string(proc_status_path) else {
        return Vec::new();
    };
    let Ok(group_text) = fs::read_to_string(etc_group_path) else {
        return Vec::new();
    };

    let mut active_gids: HashSet<u32> = HashSet::new();
    for line in status_text.lines() {
        if let Some(rest) = line
            .strip_prefix("Groups:")
            .or_else(|| line.strip_prefix("Gid:"))
        {
            for tok in rest.split_whitespace() {
                if let Ok(gid) = tok.parse::<u32>() {
                    active_gids.insert(gid);
                }
            }
        }
    }

    let mut missing = Vec::new();
    for &wanted in REQUIRED_GPU_GROUPS {
        let group_gid = group_text.lines().find_map(|line| {
            let mut fields = line.split(':');
            let name = fields.next()?;
            let _pw = fields.next()?;
            let gid = fields.next()?.parse::<u32>().ok()?;
            (name == wanted).then_some(gid)
        });
        if let Some(gid) = group_gid {
            if !active_gids.contains(&gid) {
                missing.push(wanted.to_owned());
            }
        }
    }
    missing
}

/// Probes the current Linux process's `/proc/self/status` and `/etc/group` for missing
/// `render`/`video` group memberships.
#[must_use]
pub fn detect_missing_gpu_groups() -> Vec<String> {
    detect_missing_gpu_groups_from(Path::new("/proc/self/status"), Path::new("/etc/group"))
}

fn dir_in_path(dir: &Path, path_env: Option<&OsStr>) -> bool {
    let Some(raw) = path_env else {
        return false;
    };
    let canon_dir = fs::canonicalize(dir).unwrap_or_else(|_| dir.to_path_buf());
    std::env::split_paths(raw)
        .any(|entry| entry == dir || fs::canonicalize(&entry).is_ok_and(|c| c == canon_dir))
}

fn select_shell_rc(home_dir: &Path, shell: Option<&str>) -> (PathBuf, bool) {
    let shell_name = shell
        .and_then(|s| Path::new(s).file_name())
        .and_then(OsStr::to_str)
        .unwrap_or("sh");
    match shell_name {
        "zsh" => (home_dir.join(".zshrc"), false),
        "fish" => (home_dir.join(".config/fish/config.fish"), true),
        "bash" => (home_dir.join(".bashrc"), false),
        _ => (home_dir.join(".profile"), false),
    }
}

fn append_path_to_shell_rc(
    home_dir: &Path,
    install_dir: &Path,
    shell: Option<&str>,
) -> Result<Option<PathBuf>> {
    let (rc_path, is_fish) = select_shell_rc(home_dir, shell);
    let dir_str = install_dir.display().to_string();
    let export_line = if is_fish {
        format!("fish_add_path \"{dir_str}\"")
    } else {
        format!("export PATH=\"{dir_str}:$PATH\"")
    };

    let existing = fs::read_to_string(&rc_path).unwrap_or_default();
    if existing.contains(&export_line) {
        return Ok(None);
    }

    let mut updated = existing;
    if !updated.is_empty() && !updated.ends_with('\n') {
        updated.push('\n');
    }
    let _ = writeln!(updated, "{PATH_EXPORT_MARKER}\n{export_line}");
    write_atomic(&rc_path, updated.as_bytes())
        .with_context(|| format!("failed to update shell profile {}", rc_path.display()))?;
    Ok(Some(rc_path))
}

/// Atomically installs `env.current_exe` into `<dir>/xedeek`, optionally updates the user's
/// shell `PATH` snippet, checks Linux GPU group membership, and optionally installs `xedeek.service`.
pub fn install_self_with(
    args: &SelfInstallArgs,
    xdg: &XdgPaths,
    env: &SelfInstallEnv<'_>,
    runner: &dyn SystemCommandRunner,
) -> Result<SelfInstallReport> {
    let install_dir = args
        .dir
        .clone()
        .unwrap_or_else(|| env.home_dir.join(".local").join("bin"));
    let dest_exe = install_dir.join("xedeek");

    let same_target = env.current_exe == dest_exe
        || (dest_exe.exists()
            && fs::canonicalize(env.current_exe).ok() == fs::canonicalize(&dest_exe).ok());
    if !same_target {
        stage_atomic_copy(env.current_exe, &dest_exe, 0o755)?;
    }

    let in_path = dir_in_path(&install_dir, env.path_env);
    let modified_rc_file = if !in_path && args.modify_path {
        append_path_to_shell_rc(env.home_dir, &install_dir, env.shell)?
    } else {
        None
    };

    let gpu_group_guidance = (!env.missing_gpu_groups.is_empty())
        .then(|| "sudo usermod -aG render,video $USER".to_owned());

    let daemon_unit_path = if args.with_daemon {
        let daemon_args = DaemonInstallArgs {
            host: "127.0.0.1".into(),
            port: 8080,
            enable_linger: false,
            install_bin: false,
        };
        let rep = install_daemon_with(&daemon_args, xdg, &dest_exe, Some(env.home_dir), runner)?;
        Some(rep.unit_path)
    } else {
        None
    };

    Ok(SelfInstallReport {
        installed_exe: dest_exe,
        in_path,
        modified_rc_file,
        missing_gpu_groups: env.missing_gpu_groups.clone(),
        gpu_group_guidance,
        daemon_unit_path,
    })
}

fn build_http_agent(timeout: Duration, max_redirects: u32) -> Agent {
    let config = Agent::config_builder()
        .timeout_global(Some(timeout))
        .max_redirects(max_redirects)
        .http_status_as_error(false)
        .tls_config(build_native_tls_config())
        .build();
    Agent::new_with_config(config)
}

fn resolve_latest_release_tag(base_url: &str) -> Result<String> {
    let url = format!("{}/releases/latest", base_url.trim_end_matches('/'));
    let agent = build_http_agent(Duration::from_secs(30), 0);
    let mut resp = agent
        .get(&url)
        .header("User-Agent", &format!("xedeek/{}", crate::XEDEEK_VERSION))
        .call()
        .with_context(|| format!("failed to query latest release at {url}"))?;
    let status = resp.status().as_u16();

    if (300..400).contains(&status) {
        let loc = resp
            .headers()
            .get("location")
            .and_then(|v| v.to_str().ok())
            .with_context(|| format!("redirect from {url} missing Location header"))?;
        let candidate = loc.trim_end_matches('/').rsplit('/').next().unwrap_or("");
        return Ok(validate_release_tag(candidate)?.to_owned());
    }
    if (200..300).contains(&status) {
        let mut raw = Vec::new();
        resp.body_mut()
            .as_reader()
            .take(MAX_CHECKSUMS_BYTES)
            .read_to_end(&mut raw)
            .context("failed to read latest release response")?;
        let parsed: serde_json::Value = serde_json::from_slice(&raw)
            .with_context(|| format!("expected redirect or JSON release metadata from {url}"))?;
        let candidate = parsed["tag_name"]
            .as_str()
            .with_context(|| format!("release JSON from {url} missing `tag_name`"))?;
        return Ok(validate_release_tag(candidate)?.to_owned());
    }
    bail!("latest release query {url} returned HTTP {status}");
}

fn fetch_text_limited(agent: &Agent, url: &str, max_bytes: u64) -> Result<String> {
    let mut resp = agent
        .get(url)
        .header("User-Agent", &format!("xedeek/{}", crate::XEDEEK_VERSION))
        .call()
        .with_context(|| format!("HTTP GET {url} failed"))?;
    let status = resp.status().as_u16();
    if !(200..300).contains(&status) {
        bail!("HTTP GET {url} returned status {status}");
    }
    let mut buf = Vec::new();
    resp.body_mut()
        .as_reader()
        .take(max_bytes.saturating_add(1))
        .read_to_end(&mut buf)
        .with_context(|| format!("failed to read body from {url}"))?;
    if buf.len() as u64 > max_bytes {
        bail!("response from {url} exceeded {max_bytes} byte limit");
    }
    String::from_utf8(buf).with_context(|| format!("non-UTF-8 response from {url}"))
}

fn download_and_hash(agent: &Agent, url: &str, dest: &Path) -> Result<String> {
    let mut resp = agent
        .get(url)
        .header("User-Agent", &format!("xedeek/{}", crate::XEDEEK_VERSION))
        .call()
        .with_context(|| format!("HTTP GET {url} failed"))?;
    let status = resp.status().as_u16();
    if !(200..300).contains(&status) {
        bail!("HTTP GET {url} returned status {status}");
    }
    let mut out = fs::File::create(dest)
        .with_context(|| format!("failed to create temp archive {}", dest.display()))?;
    let mut hasher = Sha256::new();
    let mut reader = resp.body_mut().as_reader();
    let mut buf = vec![0u8; 64 * 1024];
    let mut total: u64 = 0;
    loop {
        let n = reader
            .read(&mut buf)
            .with_context(|| format!("failed reading archive stream from {url}"))?;
        if n == 0 {
            break;
        }
        total = total.saturating_add(n as u64);
        if total > MAX_RELEASE_TARBALL_BYTES {
            bail!("release archive from {url} exceeded {MAX_RELEASE_TARBALL_BYTES} byte limit");
        }
        hasher.update(&buf[..n]);
        out.write_all(&buf[..n])?;
    }
    out.flush()?;
    Ok(xedeek_core::hex_encode(&hasher.finalize()))
}

fn is_matching_xedeek_entry(path: &Path, expected_subdir: &str) -> bool {
    let comps: Vec<&OsStr> = path
        .components()
        .filter_map(|c| match c {
            Component::CurDir => None,
            Component::Normal(name) => Some(name),
            Component::ParentDir | Component::RootDir | Component::Prefix(_) => {
                Some(OsStr::new(".."))
            }
        })
        .collect();
    if comps.contains(&OsStr::new("..")) {
        return false;
    }
    match comps.as_slice() {
        [file] => *file == OsStr::new("xedeek"),
        [dir, file] => *dir == OsStr::new(expected_subdir) && *file == OsStr::new("xedeek"),
        _ => false,
    }
}

fn extract_xedeek_from_tar_gz(
    tar_gz_path: &Path,
    expected_tag: &str,
    staged_out: &mut AtomicTempFile,
) -> Result<u64> {
    let file = fs::File::open(tar_gz_path)
        .with_context(|| format!("failed to open archive {}", tar_gz_path.display()))?;
    let mut archive = Archive::new(GzDecoder::new(file));
    let expected_subdir = format!("xedeek-{expected_tag}-linux-x86_64");

    for entry_res in archive.entries().context("failed to read tar entries")? {
        let mut entry = entry_res.context("corrupt tar entry in release archive")?;
        if !entry.header().entry_type().is_file() {
            continue;
        }
        let path = entry.path().context("invalid path in tar entry")?;
        if is_matching_xedeek_entry(&path, &expected_subdir) {
            let written = std::io::copy(&mut entry, staged_out)
                .context("failed to extract xedeek binary from archive")?;
            if written == 0 {
                bail!("extracted xedeek binary from archive is empty");
            }
            return Ok(written);
        }
    }
    bail!("release archive did not contain a `xedeek` binary")
}

fn probe_health_until_ready(
    agent: &Agent,
    health_url: &str,
    retries: usize,
    delay: Duration,
) -> bool {
    let attempts = retries.max(1);
    for attempt in 0..attempts {
        if let Ok(resp) = agent.get(health_url).call() {
            if (200..300).contains(&resp.status().as_u16()) {
                return true;
            }
        }
        if attempt + 1 < attempts && !delay.is_zero() {
            std::thread::sleep(delay);
        }
    }
    false
}

/// Queries the target release, verifies SHA-256 checksum, extracts `xedeek` from the `.tar.gz`,
/// atomically swaps the executable with `<exe>.prev` backup, and restarts/health-checks an active
/// `xedeek.service` with automatic rollback on failure.
pub fn update_self_with(
    args: &SelfUpdateArgs,
    env: &SelfUpdateEnv<'_>,
    runner: &dyn SystemCommandRunner,
) -> Result<SelfUpdateReport> {
    let target_tag = match args.tag.as_deref() {
        Some(tag) => validate_release_tag(tag)?.to_owned(),
        None => resolve_latest_release_tag(env.release_base_url)?,
    };
    let up_to_date = normalize_version(env.current_version) == normalize_version(&target_tag);
    if args.check || up_to_date {
        return Ok(SelfUpdateReport {
            current_version: env.current_version.to_owned(),
            target_tag,
            status: if up_to_date {
                SelfUpdateStatus::UpToDate
            } else {
                SelfUpdateStatus::UpdateAvailable
            },
            verified_sha256: None,
            backup_path: None,
            service_restarted: false,
        });
    }

    let base = env.release_base_url.trim_end_matches('/');
    let asset = format!("xedeek-{target_tag}-linux-x86_64.tar.gz");
    let sums_url = format!("{base}/releases/download/{target_tag}/SHA256SUMS.txt");
    let asset_url = format!("{base}/releases/download/{target_tag}/{asset}");
    let agent = build_http_agent(Duration::from_secs(300), 10);

    let sums_text = fetch_text_limited(&agent, &sums_url, MAX_CHECKSUMS_BYTES)?;
    let expected_sha = parse_sha256sums(&sums_text, &asset)?;

    let target_dir = env
        .target_exe
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .context("target executable path has no parent directory")?;
    fs::create_dir_all(target_dir)
        .with_context(|| format!("failed to create {}", target_dir.display()))?;

    let tmp_archive = AtomicTempFile::new_in(target_dir, ".xedeek-dl-", ".tar.gz")
        .context("failed to create temporary download file")?;
    let actual_sha = download_and_hash(&agent, &asset_url, tmp_archive.path())?;
    if actual_sha != expected_sha {
        bail!("SHA-256 mismatch for {asset}: expected {expected_sha}, got {actual_sha}");
    }

    let mut staged_bin = AtomicTempFile::new_in(target_dir, ".xedeek-bin-", ".tmp")
        .context("failed to create staging binary file")?;
    extract_xedeek_from_tar_gz(tmp_archive.path(), &target_tag, &mut staged_bin)?;
    staged_bin
        .set_mode(0o755)
        .context("failed to set executable permissions on updated binary")?;

    let backup_path = prev_backup_path(env.target_exe);
    let had_existing = env.target_exe.exists();
    if had_existing {
        stage_atomic_copy(env.target_exe, &backup_path, 0o755)?;
    }

    staged_bin
        .persist(env.target_exe)
        .with_context(|| format!("failed to atomically swap {}", env.target_exe.display()))?;

    let mut service_restarted = false;
    if env.service_active {
        let restart_ok = systemctl_action("restart", runner).is_ok();
        let health_ok = restart_ok
            && env.health_url.is_none_or(|url| {
                let health_agent = build_http_agent(Duration::from_secs(5), 2);
                probe_health_until_ready(
                    &health_agent,
                    url,
                    env.health_retries,
                    env.health_retry_delay,
                )
            });
        if !health_ok {
            if had_existing && backup_path.exists() {
                stage_atomic_copy(&backup_path, env.target_exe, 0o755)
                    .context("failed to restore .prev backup during rollback")?;
                let _ = systemctl_action("restart", runner);
            }
            bail!(
                "xedeek.service health check failed after update to {target_tag}; rolled back to {}",
                backup_path.display()
            );
        }
        service_restarted = true;
    }

    Ok(SelfUpdateReport {
        current_version: env.current_version.to_owned(),
        target_tag,
        status: SelfUpdateStatus::Updated,
        verified_sha256: Some(actual_sha),
        backup_path: had_existing.then_some(backup_path),
        service_restarted,
    })
}

/// Removes the installed binary, `.prev` backup, systemd user unit (if present), and optionally
/// purges XDG config/state/cache/runtime directories.
pub fn uninstall_self_with(
    args: &SelfUninstallArgs,
    xdg: &XdgPaths,
    install_dir: &Path,
    runner: &dyn SystemCommandRunner,
) -> Result<SelfUninstallReport> {
    uninstall_daemon_with(&DaemonUninstallArgs { purge: args.purge }, xdg, runner)?;

    let exe_path = install_dir.join("xedeek");
    let removed_exe = if exe_path.exists() {
        fs::remove_file(&exe_path)
            .with_context(|| format!("failed to remove {}", exe_path.display()))?;
        Some(exe_path)
    } else {
        None
    };

    let backup_path = prev_backup_path(&install_dir.join("xedeek"));
    let removed_backup = if backup_path.exists() {
        fs::remove_file(&backup_path)
            .with_context(|| format!("failed to remove {}", backup_path.display()))?;
        Some(backup_path)
    } else {
        None
    };

    Ok(SelfUninstallReport {
        removed_exe,
        removed_backup,
        purged: args.purge,
    })
}

/// Formats [`SelfInstallReport`] as concise human-readable text.
#[must_use]
pub fn format_self_install_report(report: &SelfInstallReport) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "Installed {}", report.installed_exe.display());
    if let Some(ref rc) = report.modified_rc_file {
        let _ = writeln!(out, "Updated PATH in {}", rc.display());
    } else if !report.in_path {
        let dir = report
            .installed_exe
            .parent()
            .unwrap_or_else(|| Path::new("~/.local/bin"));
        let _ = writeln!(
            out,
            "Note: {} is not in PATH. Add `export PATH=\"{}:$PATH\"` or rerun with `--modify-path`.",
            dir.display(),
            dir.display()
        );
    }
    if let Some(ref guidance) = report.gpu_group_guidance {
        let _ = writeln!(
            out,
            "Note: missing Linux GPU group membership ({}). Run `{guidance}` and re-login.",
            report.missing_gpu_groups.join(", ")
        );
    }
    if let Some(ref unit) = report.daemon_unit_path {
        let _ = writeln!(out, "Installed systemd user unit: {}", unit.display());
    }
    out
}

/// Formats [`SelfUpdateReport`] as concise human-readable text.
#[must_use]
pub fn format_self_update_report(report: &SelfUpdateReport) -> String {
    let mut out = String::new();
    match report.status {
        SelfUpdateStatus::UpToDate => {
            let _ = writeln!(
                out,
                "xedeek {} is already up to date ({})",
                report.current_version, report.target_tag
            );
            return out;
        }
        SelfUpdateStatus::UpdateAvailable => {
            let _ = writeln!(
                out,
                "Update available: {} -> {} (run `xedeek self update`)",
                report.current_version, report.target_tag
            );
            return out;
        }
        SelfUpdateStatus::Updated => {}
    }
    let _ = writeln!(
        out,
        "Updated xedeek {} -> {}",
        report.current_version, report.target_tag
    );
    if let Some(ref sha) = report.verified_sha256 {
        let _ = writeln!(out, "Verified SHA-256: {sha}");
    }
    if let Some(ref prev) = report.backup_path {
        let _ = writeln!(out, "Previous binary preserved at {}", prev.display());
    }
    if report.service_restarted {
        let _ = writeln!(out, "Restarted xedeek.service and verified /health");
    }
    out
}

/// Formats [`SelfUninstallReport`] as concise human-readable text.
#[must_use]
pub fn format_self_uninstall_report(report: &SelfUninstallReport) -> String {
    let mut out = String::new();
    if let Some(ref exe) = report.removed_exe {
        let _ = writeln!(out, "Removed {}", exe.display());
    }
    if let Some(ref backup) = report.removed_backup {
        let _ = writeln!(out, "Removed {}", backup.display());
    }
    let _ = writeln!(out, "Cleaned up xedeek.service");
    if report.purged {
        let _ = writeln!(
            out,
            "Purged XeDeek XDG config/state/cache/runtime directories"
        );
    }
    out
}

/// Builds the daemon `/health` URL from `daemon.json` (used by `cmd_self_update`).
#[must_use]
pub fn daemon_health_url(xdg: &XdgPaths) -> String {
    let cfg = DaemonConfig::load_or_default(xdg.daemon_config_path()).unwrap_or_default();
    format!("{}/health", cfg.endpoint_url())
}

/// Returns `true` when `xedeek.service` is reported as `active` by `systemctl --user`.
#[must_use]
pub fn is_systemd_service_active() -> bool {
    query_systemd_active_state().as_deref() == Some("active")
}

#[cfg(test)]
mod tests {
    use tempfile::tempdir;

    use super::*;

    #[test]
    fn validates_release_tags_and_parses_sha256sums() {
        assert_eq!(
            validate_release_tag("v0.20261229.8").expect("valid tag"),
            "v0.20261229.8"
        );
        assert!(validate_release_tag("").is_err());
        assert!(validate_release_tag("v0..1").is_err());
        assert!(validate_release_tag("latest").is_err());
        assert!(validate_release_tag("v1;rm -rf /").is_err());
        assert_eq!(normalize_version("v0.20261229.8"), "0.20261229.8");
        assert_eq!(normalize_version("0.20261229.8"), "0.20261229.8");

        let digest = "a".repeat(64);
        let manifest = format!(
            "# comment\n{digest}  xedeek-v0.20261229.8-linux-x86_64.tar.gz\n{}\n",
            "b".repeat(64)
        );
        assert_eq!(
            parse_sha256sums(&manifest, "xedeek-v0.20261229.8-linux-x86_64.tar.gz").expect("match"),
            digest
        );
        assert!(parse_sha256sums(&manifest, "other.tar.gz").is_err());
    }

    #[test]
    fn detects_missing_render_and_video_groups_from_proc_fixtures() {
        let tmp = tempdir().expect("tempdir");
        let status = tmp.path().join("status");
        let groups = tmp.path().join("group");
        fs::write(
            &groups,
            "video:x:44:alice\nrender:x:109:alice\nusers:x:100:\n",
        )
        .expect("groups");

        fs::write(&status, "Gid:\t1000\t1000\t1000\t1000\nGroups:\t100 1000\n").expect("status");
        assert_eq!(
            detect_missing_gpu_groups_from(&status, &groups),
            vec!["render".to_owned(), "video".to_owned()]
        );

        fs::write(&status, "Groups:\t44 109 1000\n").expect("status");
        assert_eq!(
            detect_missing_gpu_groups_from(&status, &groups),
            Vec::<String>::new()
        );
    }

    #[test]
    fn generates_non_empty_shell_completions_for_bash_zsh_fish() {
        let mut bash = Vec::new();
        write_completions(CompletionShell::Bash, &mut bash);
        assert!(String::from_utf8(bash).expect("utf8").contains("xedeek"));

        let mut zsh = Vec::new();
        write_completions(CompletionShell::Zsh, &mut zsh);
        assert!(String::from_utf8(zsh)
            .expect("utf8")
            .contains("#compdef xedeek"));

        let mut fish = Vec::new();
        write_completions(CompletionShell::Fish, &mut fish);
        assert!(String::from_utf8(fish)
            .expect("utf8")
            .contains("complete -c xedeek"));
    }
}
