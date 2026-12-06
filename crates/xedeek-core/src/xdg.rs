//! XDG Base Directory path resolution for XeDeek v2 daemon, models, caches, and sockets.
//!
//! All path resolution accepts an explicit environment lookup seam via
//! [`XdgPaths::resolve_with`] so unit tests remain fully isolated from ambient host state.

use std::ffi::OsString;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::fnv1a_64;

/// Application subdirectory name under XDG base directories.
pub const XDG_APP_DIR: &str = "xedeek";

/// Default offline kernel-pack filename under `data_dir/kernels/`.
pub const KERNEL_PACK_FILENAME: &str = "xedeek_acm_g10.zebin_pack";

/// Environment variable overriding the base directory for resolving relative model asset paths.
pub const ENV_MODELS_DIR: &str = "XEDEEK_MODELS_DIR";

/// Maximum unhashed sanitized model ID length before truncating and appending a hash suffix.
const MAX_SANITIZED_MODEL_ID_LEN: usize = 96;

/// Resolved XDG Base Directory paths for XeDeek.
///
/// Layouts:
/// - `config_dir`: `$XDG_CONFIG_HOME/xedeek` (fallback `<HOME>/.config/xedeek`)
///   - `daemon.json`, `models.json`
/// - `state_dir`: `$XDG_STATE_HOME/xedeek` (fallback `<HOME>/.local/state/xedeek`)
///   - `calibration.json`, `hardware_profile.json`, `sessions/`
/// - `cache_dir`: `$XDG_CACHE_HOME/xedeek` (fallback `<HOME>/.cache/xedeek`)
///   - `kv_cache/<sanitized_model_id>/`
/// - `data_dir`: `$XDG_DATA_HOME/xedeek` (fallback `<HOME>/.local/share/xedeek`)
///   - `models/`, `kernels/xedeek_acm_g10.zebin_pack`
/// - `runtime_dir`: `$XDG_RUNTIME_DIR/xedeek` (fallback `/tmp/xedeek-<uid>` or `<state_dir>/run`)
///   - `daemon.sock`, `runner-<gen>.sock`
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct XdgPaths {
    /// Configuration directory (`daemon.json`, `models.json`).
    pub config_dir: PathBuf,
    /// Persistent state directory (`calibration.json`, `sessions/`).
    pub state_dir: PathBuf,
    /// Cache directory (`kv_cache/<sanitized_model_id>/`).
    pub cache_dir: PathBuf,
    /// Data directory (`kernels/xedeek_acm_g10.zebin_pack`).
    pub data_dir: PathBuf,
    /// Runtime socket directory (`daemon.sock`, `runner-<gen>.sock`).
    pub runtime_dir: PathBuf,
}

impl XdgPaths {
    /// Resolves XDG paths from the current process environment and effective UID.
    #[must_use]
    pub fn from_env() -> Self {
        Self::resolve_with(|key| std::env::var_os(key), current_uid())
    }

    /// Resolves XDG paths using an explicit environment lookup closure and optional UID.
    ///
    /// Per the XDG Base Directory Specification, `XDG_*` variables that are unset, empty, or
    /// relative are ignored in favor of `<HOME>` fallbacks. When `XDG_RUNTIME_DIR` is unavailable,
    /// `runtime_dir` falls back to `/tmp/xedeek-<uid>` when `uid` is `Some`, or
    /// `<state_dir>/run` when `uid` is `None`.
    #[must_use]
    pub fn resolve_with<F>(mut env: F, uid: Option<u32>) -> Self
    where
        F: FnMut(&str) -> Option<OsString>,
    {
        let home = non_empty_path(env("HOME")).unwrap_or_else(|| PathBuf::from("."));

        let config_dir = resolve_xdg_subdir(env("XDG_CONFIG_HOME"), &home, ".config");
        let state_dir = resolve_xdg_subdir(env("XDG_STATE_HOME"), &home, ".local/state");
        let cache_dir = resolve_xdg_subdir(env("XDG_CACHE_HOME"), &home, ".cache");
        let data_dir = resolve_xdg_subdir(env("XDG_DATA_HOME"), &home, ".local/share");

        let runtime_dir = match absolute_non_empty_path(env("XDG_RUNTIME_DIR")) {
            Some(dir) => dir.join(XDG_APP_DIR),
            None => match uid {
                Some(id) => PathBuf::from(format!("/tmp/{XDG_APP_DIR}-{id}")),
                None => state_dir.join("run"),
            },
        };

        Self {
            config_dir,
            state_dir,
            cache_dir,
            data_dir,
            runtime_dir,
        }
    }

    /// Path to `daemon.json` under [`Self::config_dir`].
    #[must_use]
    pub fn daemon_config_path(&self) -> PathBuf {
        self.config_dir.join("daemon.json")
    }

    /// Path to `models.json` under [`Self::config_dir`].
    #[must_use]
    pub fn models_registry_path(&self) -> PathBuf {
        self.config_dir.join("models.json")
    }

    /// Path to `calibration.json` under [`Self::state_dir`].
    #[must_use]
    pub fn calibration_path(&self) -> PathBuf {
        self.state_dir.join("calibration.json")
    }

    /// Path to `hardware_profile.json` under [`Self::state_dir`].
    #[must_use]
    pub fn hardware_profile_path(&self) -> PathBuf {
        self.state_dir.join("hardware_profile.json")
    }

    /// Path to the session log directory under [`Self::state_dir`].
    #[must_use]
    pub fn sessions_dir(&self) -> PathBuf {
        self.state_dir.join("sessions")
    }

    /// Root KV cache directory (`<cache_dir>/kv_cache`).
    #[must_use]
    pub fn kv_cache_root(&self) -> PathBuf {
        self.cache_dir.join("kv_cache")
    }

    /// Model-specific KV cache directory (`<cache_dir>/kv_cache/<sanitized_model_id>`).
    ///
    /// Uses [`sanitize_model_id`] so slashes, path traversal segments (`..`), and control
    /// characters can never escape `<cache_dir>/kv_cache`.
    #[must_use]
    pub fn kv_cache_dir_for_model(&self, model_id: &str) -> PathBuf {
        self.kv_cache_root().join(sanitize_model_id(model_id))
    }

    /// Path to the default models directory (`<data_dir>/models`, i.e. `$XDG_DATA_HOME/xedeek/models`).
    #[must_use]
    pub fn models_dir(&self) -> PathBuf {
        self.data_dir.join("models")
    }

    /// Resolves the effective models base directory using an explicit environment lookup seam.
    ///
    /// Precedence:
    /// 1. `XEDEEK_MODELS_DIR` environment variable (when set and non-empty).
    /// 2. `daemon_models_dir` from `daemon.json` (when `Some` and non-empty).
    /// 3. [`Self::models_dir`] (`$XDG_DATA_HOME/xedeek/models`).
    #[must_use]
    pub fn resolve_models_dir_with<F>(
        &self,
        mut env: F,
        daemon_models_dir: Option<&Path>,
    ) -> PathBuf
    where
        F: FnMut(&str) -> Option<OsString>,
    {
        if let Some(env_dir) = non_empty_path(env(ENV_MODELS_DIR)) {
            return env_dir;
        }
        if let Some(cfg_dir) = daemon_models_dir.filter(|p| !p.as_os_str().is_empty()) {
            return cfg_dir.to_path_buf();
        }
        self.models_dir()
    }

    /// Resolves the effective models base directory from the current process environment,
    /// `daemon_models_dir`, or [`Self::models_dir`].
    #[must_use]
    pub fn resolve_models_dir(&self, daemon_models_dir: Option<&Path>) -> PathBuf {
        self.resolve_models_dir_with(|key| std::env::var_os(key), daemon_models_dir)
    }

    /// Path to the kernels directory (`<data_dir>/kernels`).
    #[must_use]
    pub fn kernels_dir(&self) -> PathBuf {
        self.data_dir.join("kernels")
    }

    /// Path to the default offline kernel pack (`<data_dir>/kernels/xedeek_acm_g10.zebin_pack`).
    #[must_use]
    pub fn kernels_pack_path(&self) -> PathBuf {
        self.kernels_dir().join(KERNEL_PACK_FILENAME)
    }

    /// Path to the daemon control socket (`<runtime_dir>/daemon.sock`).
    #[must_use]
    pub fn daemon_socket_path(&self) -> PathBuf {
        self.runtime_dir.join("daemon.sock")
    }

    /// Path to an isolated runner generation socket (`<runtime_dir>/runner-<generation>.sock`).
    #[must_use]
    pub fn runner_socket_path(&self, generation: u64) -> PathBuf {
        self.runtime_dir.join(format!("runner-{generation}.sock"))
    }
}

/// Sanitizes an arbitrary model identifier into a single safe directory component.
///
/// Guarantees:
/// - Non-empty ASCII output containing only `[A-Za-z0-9._-]`.
/// - Never starts with `.` and never contains `..`, `/`, or `\`.
/// - Clean model IDs (e.g. `"qwen3.8-flash-next"`) pass through unchanged.
/// - Lossy sanitizations (slashes, traversal segments, non-ASCII, or overly long names) append an
///   8-hex-digit FNV-1a suffix derived from the original `model_id` to prevent collisions.
#[must_use]
pub fn sanitize_model_id(model_id: &str) -> String {
    let mut lossy = false;
    let mut sanitized = String::with_capacity(model_id.len().min(MAX_SANITIZED_MODEL_ID_LEN));

    for ch in model_id.chars() {
        let is_safe = ch.is_ascii_alphanumeric() || matches!(ch, '-' | '_' | '.');
        if is_safe {
            sanitized.push(ch);
        } else {
            sanitized.push('_');
            lossy = true;
        }
    }

    // Eliminate any `..` traversal sequence and strip leading dots (`.`, `..`, `.hidden`).
    while sanitized.contains("..") {
        sanitized = sanitized.replace("..", "_");
        lossy = true;
    }
    let leading_dots = sanitized.bytes().take_while(|&b| b == b'.').count();
    if leading_dots > 0 {
        sanitized.drain(..leading_dots);
        lossy = true;
    }

    if sanitized.len() > MAX_SANITIZED_MODEL_ID_LEN {
        sanitized.truncate(MAX_SANITIZED_MODEL_ID_LEN);
        lossy = true;
    }

    if sanitized.is_empty() {
        sanitized.push_str("default");
        lossy = true;
    }

    if lossy {
        let hash = (fnv1a_64(model_id.as_bytes()) >> 32) as u32;
        format!("{sanitized}_{hash:08x}")
    } else {
        sanitized
    }
}

fn non_empty_path(val: Option<OsString>) -> Option<PathBuf> {
    val.filter(|v| !v.is_empty()).map(PathBuf::from)
}

fn absolute_non_empty_path(val: Option<OsString>) -> Option<PathBuf> {
    non_empty_path(val).filter(|p| p.is_absolute())
}

fn resolve_xdg_subdir(xdg_val: Option<OsString>, home: &Path, fallback_rel: &str) -> PathBuf {
    match absolute_non_empty_path(xdg_val) {
        Some(dir) => dir.join(XDG_APP_DIR),
        None => home.join(fallback_rel).join(XDG_APP_DIR),
    }
}

#[cfg(unix)]
fn current_uid() -> Option<u32> {
    use std::os::unix::fs::MetadataExt;

    std::fs::metadata("/proc/self").ok().map(|m| m.uid())
}

#[cfg(not(unix))]
fn current_uid() -> Option<u32> {
    None
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;

    fn lookup_from<'a>(
        vars: &'a BTreeMap<&'a str, &'a str>,
    ) -> impl FnMut(&str) -> Option<OsString> + 'a {
        move |key| vars.get(key).map(OsString::from)
    }

    #[test]
    fn resolves_explicit_xdg_env_vars() {
        let vars = BTreeMap::from([
            ("HOME", "/home/alice"),
            ("XDG_CONFIG_HOME", "/etc/xdg-custom"),
            ("XDG_STATE_HOME", "/var/state-custom"),
            ("XDG_CACHE_HOME", "/var/cache-custom"),
            ("XDG_DATA_HOME", "/usr/share-custom"),
            ("XDG_RUNTIME_DIR", "/run/user/1000"),
        ]);

        let paths = XdgPaths::resolve_with(lookup_from(&vars), Some(1000));

        assert_eq!(paths.config_dir, PathBuf::from("/etc/xdg-custom/xedeek"));
        assert_eq!(paths.state_dir, PathBuf::from("/var/state-custom/xedeek"));
        assert_eq!(paths.cache_dir, PathBuf::from("/var/cache-custom/xedeek"));
        assert_eq!(paths.data_dir, PathBuf::from("/usr/share-custom/xedeek"));
        assert_eq!(paths.runtime_dir, PathBuf::from("/run/user/1000/xedeek"));

        assert_eq!(
            paths.daemon_config_path(),
            PathBuf::from("/etc/xdg-custom/xedeek/daemon.json")
        );
        assert_eq!(
            paths.models_registry_path(),
            PathBuf::from("/etc/xdg-custom/xedeek/models.json")
        );
        assert_eq!(
            paths.calibration_path(),
            PathBuf::from("/var/state-custom/xedeek/calibration.json")
        );
        assert_eq!(
            paths.hardware_profile_path(),
            PathBuf::from("/var/state-custom/xedeek/hardware_profile.json")
        );
        assert_eq!(
            paths.sessions_dir(),
            PathBuf::from("/var/state-custom/xedeek/sessions")
        );
        assert_eq!(
            paths.models_dir(),
            PathBuf::from("/usr/share-custom/xedeek/models")
        );
        assert_eq!(
            paths.kernels_pack_path(),
            PathBuf::from("/usr/share-custom/xedeek/kernels/xedeek_acm_g10.zebin_pack")
        );
        assert_eq!(
            paths.daemon_socket_path(),
            PathBuf::from("/run/user/1000/xedeek/daemon.sock")
        );
        assert_eq!(
            paths.runner_socket_path(7),
            PathBuf::from("/run/user/1000/xedeek/runner-7.sock")
        );
    }

    #[test]
    fn falls_back_to_home_and_tmp_uid_when_xdg_unset_or_relative() {
        let vars = BTreeMap::from([
            ("HOME", "/home/bob"),
            ("XDG_CONFIG_HOME", ""),
            ("XDG_STATE_HOME", "relative/state"),
            ("XDG_CACHE_HOME", "relative/cache"),
            ("XDG_DATA_HOME", ""),
            ("XDG_RUNTIME_DIR", "relative/run"),
        ]);

        let paths = XdgPaths::resolve_with(lookup_from(&vars), Some(4242));

        assert_eq!(paths.config_dir, PathBuf::from("/home/bob/.config/xedeek"));
        assert_eq!(
            paths.state_dir,
            PathBuf::from("/home/bob/.local/state/xedeek")
        );
        assert_eq!(paths.cache_dir, PathBuf::from("/home/bob/.cache/xedeek"));
        assert_eq!(
            paths.data_dir,
            PathBuf::from("/home/bob/.local/share/xedeek")
        );
        assert_eq!(paths.runtime_dir, PathBuf::from("/tmp/xedeek-4242"));
    }

    #[test]
    fn falls_back_to_state_run_when_runtime_dir_and_uid_unavailable() {
        let vars = BTreeMap::from([("HOME", "/home/carol")]);

        let paths = XdgPaths::resolve_with(lookup_from(&vars), None);

        assert_eq!(
            paths.runtime_dir,
            PathBuf::from("/home/carol/.local/state/xedeek/run")
        );
    }

    #[test]
    fn sanitize_model_id_preserves_safe_ids_and_blocks_traversal() {
        let vars = BTreeMap::from([("XDG_CACHE_HOME", "/var/cache")]);
        let paths = XdgPaths::resolve_with(lookup_from(&vars), Some(1000));

        assert_eq!(
            sanitize_model_id("qwen3.8-flash-next"),
            "qwen3.8-flash-next"
        );
        assert_eq!(
            paths.kv_cache_dir_for_model("qwen3.8-flash-next"),
            PathBuf::from("/var/cache/xedeek/kv_cache/qwen3.8-flash-next")
        );

        let traversal = sanitize_model_id("../../etc/passwd");
        assert!(!traversal.contains('/'));
        assert!(!traversal.contains('\\'));
        assert!(!traversal.contains(".."));
        assert!(!traversal.starts_with('.'));
        assert_eq!(
            paths.kv_cache_dir_for_model("../../etc/passwd").parent(),
            Some(Path::new("/var/cache/xedeek/kv_cache"))
        );

        let slash_a = sanitize_model_id("org/model");
        let slash_b = sanitize_model_id("org_model");
        assert_ne!(slash_a, slash_b);
        assert!(!slash_a.contains('/'));

        let empty = sanitize_model_id("");
        assert!(empty.starts_with("default_"));

        let dots_only = sanitize_model_id("...");
        assert!(!dots_only.starts_with('.'));
        assert!(!dots_only.contains(".."));
    }

    #[test]
    fn resolve_models_dir_enforces_env_then_daemon_then_xdg_precedence() {
        let base_vars = BTreeMap::from([("HOME", "/home/alice"), ("XDG_DATA_HOME", "/data/xdg")]);
        let paths = XdgPaths::resolve_with(lookup_from(&base_vars), Some(1000));

        // Tier 1: XEDEEK_MODELS_DIR wins over both daemon_models_dir and XDG default.
        let env_override = BTreeMap::from([(ENV_MODELS_DIR, "/mnt/fast-nvme/models")]);
        assert_eq!(
            paths.resolve_models_dir_with(
                lookup_from(&env_override),
                Some(Path::new("/srv/daemon-models"))
            ),
            PathBuf::from("/mnt/fast-nvme/models")
        );

        // Tier 2: Empty XEDEEK_MODELS_DIR falls through to daemon_models_dir.
        let empty_env = BTreeMap::from([(ENV_MODELS_DIR, "")]);
        assert_eq!(
            paths.resolve_models_dir_with(
                lookup_from(&empty_env),
                Some(Path::new("/srv/daemon-models"))
            ),
            PathBuf::from("/srv/daemon-models")
        );

        // Tier 3: Unset env and empty/None daemon_models_dir fall back to $XDG_DATA_HOME/xedeek/models.
        let no_env: BTreeMap<&str, &str> = BTreeMap::new();
        assert_eq!(
            paths.resolve_models_dir_with(lookup_from(&no_env), Some(Path::new(""))),
            PathBuf::from("/data/xdg/xedeek/models")
        );
        assert_eq!(
            paths.resolve_models_dir_with(lookup_from(&no_env), None),
            PathBuf::from("/data/xdg/xedeek/models")
        );

        // Fallback to <HOME>/.local/share/xedeek/models when XDG_DATA_HOME is unset.
        let home_only = BTreeMap::from([("HOME", "/home/bob")]);
        let home_paths = XdgPaths::resolve_with(lookup_from(&home_only), Some(1000));
        assert_eq!(
            home_paths.resolve_models_dir_with(lookup_from(&no_env), None),
            PathBuf::from("/home/bob/.local/share/xedeek/models")
        );
    }
}
