//! Systemd user service unit generator and `xedeek daemon {install,uninstall,start,stop,restart,logs}`.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

use anyhow::{bail, Context, Result};
use xedeek_core::{write_atomic, DaemonConfig, ModelRegistry, XdgPaths};

use crate::cli::{DaemonInstallArgs, DaemonLogsArgs, DaemonUninstallArgs};

/// Systemd user service unit filename.
pub const SYSTEMD_UNIT_NAME: &str = "xedeek.service";

/// Seam for executing external system commands (`systemctl`, `loginctl`, `journalctl`)
/// so Tier 1 tests can verify command invocations without touching the host's live systemd.
pub trait SystemCommandRunner: Send + Sync {
    /// Runs `program` with `args` and returns its exit status code.
    fn run(&self, program: &str, args: &[String]) -> Result<i32>;
}

/// Production [`SystemCommandRunner`] inheriting stdio for interactive CLI feedback.
#[derive(Debug, Default, Clone, Copy)]
pub struct OsCommandRunner;

impl SystemCommandRunner for OsCommandRunner {
    fn run(&self, program: &str, args: &[String]) -> Result<i32> {
        let status = Command::new(program)
            .args(args)
            .stdin(Stdio::inherit())
            .stdout(Stdio::inherit())
            .stderr(Stdio::inherit())
            .status()
            .with_context(|| format!("failed to execute `{program}`"))?;
        Ok(status.code().unwrap_or(1))
    }
}

/// Resolves the systemd user unit path (`<xdg_config_parent>/systemd/user/xedeek.service`).
#[must_use]
pub fn systemd_unit_path(xdg: &XdgPaths) -> PathBuf {
    let config_root = xdg.config_dir.parent().unwrap_or(xdg.config_dir.as_path());
    config_root
        .join("systemd")
        .join("user")
        .join(SYSTEMD_UNIT_NAME)
}

/// Renders the `xedeek.service` systemd user unit file pointing at `exe_path`.
#[must_use]
pub fn render_systemd_unit(exe_path: &Path) -> String {
    let raw = exe_path.display().to_string();
    let escaped = raw.replace('\\', "\\\\").replace('"', "\\\"");
    format!(
        "[Unit]\n\
         Description=XeDeek Inference Daemon\n\
         After=network-online.target\n\
         Wants=network-online.target\n\
         \n\
         [Service]\n\
         Type=notify\n\
         ExecStart=\"{escaped}\" daemon run\n\
         KillMode=control-group\n\
         LimitMEMLOCK=infinity\n\
         LimitNOFILE=65536\n\
         Restart=on-failure\n\
         RestartSec=3\n\
         TimeoutStopSec=30\n\
         \n\
         [Install]\n\
         WantedBy=default.target\n"
    )
}

/// Result summary returned by [`install_daemon_with`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InstallReport {
    /// Path where `xedeek.service` was written.
    pub unit_path: PathBuf,
    /// Executable path referenced in `ExecStart`.
    pub exe_path: PathBuf,
    /// Kernel packs (`xedeek_*.zebin_pack`) copied into `$XDG_DATA_HOME/xedeek/kernels/`.
    pub installed_kernel_packs: Vec<PathBuf>,
    /// Whether at least one `xedeek_*.zebin_pack` is available in `$XDG_DATA_HOME/xedeek/kernels/`
    /// after installation.
    pub has_kernel_pack: bool,
    /// Whether `daemon.json` was newly created (`false` if preserved).
    pub created_daemon_config: bool,
    /// Whether `models.json` was newly created (`false` if preserved).
    pub created_models_registry: bool,
}

fn is_kernel_pack_filename(name: &std::ffi::OsStr) -> bool {
    let Some(s) = name.to_str() else {
        return false;
    };
    s.starts_with("xedeek_") && s.ends_with(".zebin_pack")
}

fn stage_atomic_copy(src: &Path, dest: &Path, mode: u32) -> Result<()> {
    let dest_dir = dest
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .context("destination path has no parent directory")?;
    fs::create_dir_all(dest_dir)
        .with_context(|| format!("failed to create {}", dest_dir.display()))?;
    // Stage to a unique sibling temporary file and atomically persist so replacing
    // an active binary or mmap'd pack never fails with ETXTBSY or partial reads.
    let mut staged = tempfile::NamedTempFile::new_in(dest_dir)
        .with_context(|| format!("failed to create staging file in {}", dest_dir.display()))?;
    let mut src_file =
        fs::File::open(src).with_context(|| format!("failed to open {}", src.display()))?;
    std::io::copy(&mut src_file, staged.as_file_mut()).with_context(|| {
        format!(
            "failed to stage {} to {}",
            src.display(),
            staged.path().display()
        )
    })?;
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        staged
            .as_file()
            .set_permissions(fs::Permissions::from_mode(mode))
            .with_context(|| format!("failed to set permissions on {}", staged.path().display()))?;
    }
    #[cfg(not(unix))]
    let _ = mode;
    staged.persist(dest).map_err(|e| {
        anyhow::Error::new(e.error)
            .context(format!("failed to atomically replace {}", dest.display()))
    })?;
    Ok(())
}

fn collect_kernel_packs_in_dir(dir: &Path) -> Vec<PathBuf> {
    let Ok(entries) = fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut found = Vec::new();
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_file() && is_kernel_pack_filename(&entry.file_name()) {
            found.push(path);
        }
    }
    found.sort();
    found
}

/// Discovers `xedeek_*.zebin_pack` files located relative to `current_exe` (release archive
/// sibling, `<exe_dir>/kernels`, `<exe_dir>/../share/xedeek/kernels`, or `<repo>/kernels`).
fn discover_local_kernel_packs(current_exe: &Path) -> Vec<PathBuf> {
    let Some(exe_dir) = current_exe.parent() else {
        return Vec::new();
    };
    let candidate_dirs = [
        Some(exe_dir.to_path_buf()),
        Some(exe_dir.join("kernels")),
        exe_dir
            .parent()
            .map(|p| p.join("share").join("xedeek").join("kernels")),
        exe_dir
            .parent()
            .and_then(Path::parent)
            .map(|p| p.join("kernels")),
    ];
    let mut seen = std::collections::BTreeSet::new();
    let mut packs = Vec::new();
    for dir in candidate_dirs.into_iter().flatten() {
        for pack in collect_kernel_packs_in_dir(&dir) {
            if let Some(name) = pack.file_name().map(std::ffi::OsStr::to_os_string) {
                if seen.insert(name) {
                    packs.push(pack);
                }
            }
        }
    }
    packs
}

/// Installs the systemd user service and initializes default XDG configs without
/// overwriting existing user configurations.
pub fn install_daemon_with(
    args: &DaemonInstallArgs,
    xdg: &XdgPaths,
    current_exe: &Path,
    home_dir: Option<&Path>,
    runner: &dyn SystemCommandRunner,
) -> Result<InstallReport> {
    let kernels_dest_dir = xdg.data_dir.join("kernels");
    let mut installed_kernel_packs = Vec::new();

    let target_exe = if args.install_bin {
        let base_home = home_dir
            .map(Path::to_path_buf)
            .or_else(|| std::env::var_os("HOME").map(PathBuf::from))
            .context("cannot determine HOME directory for --install-bin")?;
        let dest = base_home.join(".local").join("bin").join("xedeek");
        if current_exe != dest {
            stage_atomic_copy(current_exe, &dest, 0o755)?;
        }
        for pack_src in discover_local_kernel_packs(current_exe) {
            if let Some(name) = pack_src.file_name() {
                let pack_dest = kernels_dest_dir.join(name);
                if pack_src != pack_dest {
                    stage_atomic_copy(&pack_src, &pack_dest, 0o644)?;
                    installed_kernel_packs.push(pack_dest);
                }
            }
        }
        dest
    } else {
        fs::canonicalize(current_exe).unwrap_or_else(|_| current_exe.to_path_buf())
    };
    let has_kernel_pack = !collect_kernel_packs_in_dir(&kernels_dest_dir).is_empty()
        || !discover_local_kernel_packs(&target_exe).is_empty();

    let daemon_cfg_path = xdg.daemon_config_path();
    let created_daemon_config = if daemon_cfg_path.exists() {
        false
    } else {
        let cfg = DaemonConfig {
            host: args.host.clone(),
            port: args.port,
            ..DaemonConfig::default()
        };
        cfg.save(&daemon_cfg_path).with_context(|| {
            format!(
                "failed to write default daemon config to {}",
                daemon_cfg_path.display()
            )
        })?;
        true
    };

    let models_path = xdg.models_registry_path();
    let created_models_registry = if models_path.exists() {
        false
    } else {
        ModelRegistry::new().save(&models_path).with_context(|| {
            format!(
                "failed to write default models registry to {}",
                models_path.display()
            )
        })?;
        true
    };

    let unit_path = systemd_unit_path(xdg);
    let unit_text = render_systemd_unit(&target_exe);
    write_atomic(&unit_path, unit_text.as_bytes())
        .with_context(|| format!("failed to write systemd unit to {}", unit_path.display()))?;

    run_checked(runner, "systemctl", &["--user", "daemon-reload"])?;
    run_checked(
        runner,
        "systemctl",
        &["--user", "enable", SYSTEMD_UNIT_NAME],
    )?;

    if args.enable_linger {
        run_checked(runner, "loginctl", &["enable-linger"])?;
    }

    Ok(InstallReport {
        unit_path,
        exe_path: target_exe,
        installed_kernel_packs,
        has_kernel_pack,
        created_daemon_config,
        created_models_registry,
    })
}

/// Uninstalls the systemd user service and optionally purges XDG directories.
pub fn uninstall_daemon_with(
    args: &DaemonUninstallArgs,
    xdg: &XdgPaths,
    runner: &dyn SystemCommandRunner,
) -> Result<()> {
    let _ = runner.run(
        "systemctl",
        &to_strings(&["--user", "disable", "--now", SYSTEMD_UNIT_NAME]),
    );

    let unit_path = systemd_unit_path(xdg);
    if unit_path.exists() {
        fs::remove_file(&unit_path)
            .with_context(|| format!("failed to remove {}", unit_path.display()))?;
    }

    let _ = runner.run("systemctl", &to_strings(&["--user", "daemon-reload"]));

    if args.purge {
        for dir in [
            &xdg.config_dir,
            &xdg.state_dir,
            &xdg.cache_dir,
            &xdg.runtime_dir,
        ] {
            if dir.exists() {
                fs::remove_dir_all(dir)
                    .with_context(|| format!("failed to remove {}", dir.display()))?;
            }
        }
    }
    Ok(())
}

/// Runs `systemctl --user <verb> xedeek.service`.
pub fn systemctl_action(verb: &str, runner: &dyn SystemCommandRunner) -> Result<()> {
    let code = runner.run(
        "systemctl",
        &to_strings(&["--user", verb, SYSTEMD_UNIT_NAME]),
    )?;
    if code != 0 {
        bail!("`systemctl --user {verb} {SYSTEMD_UNIT_NAME}` exited with status {code}");
    }
    Ok(())
}

/// Best-effort query of `systemctl --user is-active xedeek.service` without failing if
/// `systemctl` or the user systemd bus is unavailable.
#[must_use]
pub fn query_systemd_active_state() -> Option<String> {
    let output = Command::new("systemctl")
        .args(["--user", "is-active", SYSTEMD_UNIT_NAME])
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .output()
        .ok()?;
    let state = String::from_utf8_lossy(&output.stdout).trim().to_owned();
    (!state.is_empty()).then_some(state)
}

/// Runs `journalctl --user -u xedeek.service -n <lines> [-f]`.
pub fn journalctl_logs(args: &DaemonLogsArgs, runner: &dyn SystemCommandRunner) -> Result<()> {
    let mut cmd_args = vec![
        "--user".to_owned(),
        "-u".to_owned(),
        SYSTEMD_UNIT_NAME.to_owned(),
        "-n".to_owned(),
        args.lines.to_string(),
    ];
    if args.follow {
        cmd_args.push("-f".to_owned());
    }
    let code = runner.run("journalctl", &cmd_args)?;
    if code != 0 {
        bail!("`journalctl` exited with status {code}");
    }
    Ok(())
}

fn to_strings(slice: &[&str]) -> Vec<String> {
    slice.iter().map(|s| (*s).to_owned()).collect()
}

fn run_checked(runner: &dyn SystemCommandRunner, program: &str, args: &[&str]) -> Result<()> {
    let owned = to_strings(args);
    let code = runner.run(program, &owned)?;
    if code != 0 {
        bail!("`{program} {}` exited with status {code}", owned.join(" "));
    }
    Ok(())
}
