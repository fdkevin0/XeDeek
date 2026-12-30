//! XDG Base Directory path resolution for XeDeek v2 daemon, models, caches, and sockets.

use std::ffi::OsString;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use xedeek_core::fnv1a_64;

/// Application subdirectory name under XDG base directories.
pub const XDG_APP_DIR: &str = "xedeek";

/// Default offline kernel-pack filename under `data_dir/kernels/`.
pub const KERNEL_PACK_FILENAME: &str = "xedeek_acm_g10.zebin_pack";

/// Environment variable overriding the base directory for resolving relative model asset paths.
pub const ENV_MODELS_DIR: &str = "XEDEEK_MODELS_DIR";

/// Standard HuggingFace Hub cache directory override (`HUGGINGFACE_HUB_CACHE`).
pub const ENV_HUGGINGFACE_HUB_CACHE: &str = "HUGGINGFACE_HUB_CACHE";

/// Standard HuggingFace home directory override (`HF_HOME`; hub cache lives at `$HF_HOME/hub`).
pub const ENV_HF_HOME: &str = "HF_HOME";

/// Maximum unhashed sanitized model ID length before truncating and appending a hash suffix.
const MAX_SANITIZED_MODEL_ID_LEN: usize = 96;

/// Resolved XDG Base Directory paths for XeDeek.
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
    /// Runtime socket directory (`daemon.sock`, `runner-<pid>-<gen>.sock`).
    pub runtime_dir: PathBuf,
}

macro_rules! xdg_join_getters {
    ($($(#[$doc:meta])* $name:ident => $field:ident / $child:literal),* $(,)?) => {
        impl XdgPaths {
            $(
                $(#[$doc])*
                #[must_use]
                pub fn $name(&self) -> PathBuf {
                    self.$field.join($child)
                }
            )*
        }
    };
}

xdg_join_getters! {
    /// Path to `daemon.json` under [`Self::config_dir`].
    daemon_config_path => config_dir / "daemon.json",
    /// Path to `models.json` under [`Self::config_dir`].
    models_registry_path => config_dir / "models.json",
    /// Path to `calibration.json` under [`Self::state_dir`].
    calibration_path => state_dir / "calibration.json",
    /// Path to `hardware_profile.json` under [`Self::state_dir`].
    hardware_profile_path => state_dir / "hardware_profile.json",
    /// Path to the session log directory under [`Self::state_dir`].
    sessions_dir => state_dir / "sessions",
    /// Root KV cache directory (`<cache_dir>/kv_cache`).
    kv_cache_root => cache_dir / "kv_cache",
    /// Path to the default models directory (`<data_dir>/models`, i.e. `$XDG_DATA_HOME/xedeek/models`).
    models_dir => data_dir / "models",
    /// Path to the kernels directory (`<data_dir>/kernels`).
    kernels_dir => data_dir / "kernels",
    /// Path to the daemon control socket (`<runtime_dir>/daemon.sock`).
    daemon_socket_path => runtime_dir / "daemon.sock",
}

impl XdgPaths {
    /// Resolves XDG paths from the current process environment and effective UID.
    #[must_use]
    pub fn from_env() -> Self {
        Self::resolve_with(|key| std::env::var_os(key), current_uid())
    }

    /// Resolves XDG paths using an explicit environment lookup closure and optional UID.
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

    /// Model-specific KV cache directory (`<cache_dir>/kv_cache/<sanitized_model_id>`).
    #[must_use]
    pub fn kv_cache_dir_for_model(&self, model_id: &str) -> PathBuf {
        self.kv_cache_root().join(sanitize_model_id(model_id))
    }

    /// Resolves the effective models dir (`XEDEEK_MODELS_DIR` > `daemon_models_dir` > `self.models_dir()`).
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

    /// Resolves the standard HuggingFace Hub cache root using an explicit env lookup closure
    /// (`HUGGINGFACE_HUB_CACHE` -> `$HF_HOME/hub` -> `$XDG_CACHE_HOME/huggingface/hub` ->
    /// `~/.cache/huggingface/hub`), falling back to this `XdgPaths`' cache parent when all
    /// environment variables are absent.
    #[must_use]
    pub fn resolve_hf_hub_cache_dir_with<F>(&self, mut env: F) -> PathBuf
    where
        F: FnMut(&str) -> Option<OsString>,
    {
        if let Some(dir) = non_empty_path(env(ENV_HUGGINGFACE_HUB_CACHE)) {
            return dir;
        }
        if let Some(hf_home) = non_empty_path(env(ENV_HF_HOME)) {
            return hf_home.join("hub");
        }
        if let Some(xdg_cache) = absolute_non_empty_path(env("XDG_CACHE_HOME")) {
            return xdg_cache.join("huggingface").join("hub");
        }
        if let Some(home) = non_empty_path(env("HOME")) {
            return home.join(".cache").join("huggingface").join("hub");
        }
        self.cache_dir
            .parent()
            .unwrap_or_else(|| Path::new("."))
            .join("huggingface")
            .join("hub")
    }

    /// Resolves the standard HuggingFace Hub cache root from the current process environment.
    #[must_use]
    pub fn hf_hub_cache_dir(&self) -> PathBuf {
        self.resolve_hf_hub_cache_dir_with(|key| std::env::var_os(key))
    }

    /// Path to the default offline kernel pack (`<data_dir>/kernels/xedeek_acm_g10.zebin_pack`).
    #[must_use]
    pub fn kernels_pack_path(&self) -> PathBuf {
        self.kernels_dir().join(KERNEL_PACK_FILENAME)
    }

    /// Socket for this supervisor and generation. Daemons can share an XDG runtime directory.
    #[must_use]
    pub fn runner_socket_path(&self, generation: u64) -> PathBuf {
        self.runtime_dir
            .join(format!("runner-{}-{generation}.sock", std::process::id()))
    }
}

/// Resolves the standard HuggingFace Hub cache root using an explicit environment lookup closure:
/// `HUGGINGFACE_HUB_CACHE` -> `$HF_HOME/hub` -> `$XDG_CACHE_HOME/huggingface/hub` ->
/// `~/.cache/huggingface/hub`.
#[must_use]
pub fn resolve_hf_hub_cache_dir_with<F>(mut env: F) -> PathBuf
where
    F: FnMut(&str) -> Option<OsString>,
{
    if let Some(dir) = non_empty_path(env(ENV_HUGGINGFACE_HUB_CACHE)) {
        return dir;
    }
    if let Some(hf_home) = non_empty_path(env(ENV_HF_HOME)) {
        return hf_home.join("hub");
    }
    if let Some(xdg_cache) = absolute_non_empty_path(env("XDG_CACHE_HOME")) {
        return xdg_cache.join("huggingface").join("hub");
    }
    let home = non_empty_path(env("HOME")).unwrap_or_else(|| PathBuf::from("."));
    home.join(".cache").join("huggingface").join("hub")
}

/// Resolves the standard HuggingFace Hub cache root from the current process environment.
#[must_use]
pub fn resolve_hf_hub_cache_dir() -> PathBuf {
    resolve_hf_hub_cache_dir_with(|key| std::env::var_os(key))
}

/// Sanitizes an arbitrary model identifier into a single safe `[A-Za-z0-9._-]` directory component.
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
    use super::*;
    use crate::{env_from, eq_path};

    fn resolve(vars: &[(&str, &str)], uid: Option<u32>) -> XdgPaths {
        XdgPaths::resolve_with(env_from(vars), uid)
    }

    #[test]
    fn resolves_xdg_vars_fallbacks_and_models_dir_precedence() {
        let p = resolve(
            &[
                ("HOME", "/home/alice"),
                ("XDG_CONFIG_HOME", "/etc/xdg-custom"),
                ("XDG_STATE_HOME", "/var/state-custom"),
                ("XDG_CACHE_HOME", "/var/cache-custom"),
                ("XDG_DATA_HOME", "/usr/share-custom"),
                ("XDG_RUNTIME_DIR", "/run/user/1000"),
            ],
            Some(1000),
        );
        eq_path(p.daemon_config_path(), "/etc/xdg-custom/xedeek/daemon.json");
        eq_path(
            p.calibration_path(),
            "/var/state-custom/xedeek/calibration.json",
        );
        eq_path(
            p.kernels_pack_path(),
            "/usr/share-custom/xedeek/kernels/xedeek_acm_g10.zebin_pack",
        );
        eq_path(
            p.runner_socket_path(7),
            &format!("/run/user/1000/xedeek/runner-{}-7.sock", std::process::id()),
        );

        let fb = resolve(
            &[
                ("HOME", "/home/bob"),
                ("XDG_CONFIG_HOME", ""),
                ("XDG_STATE_HOME", "relative/state"),
                ("XDG_RUNTIME_DIR", "relative/run"),
            ],
            Some(4242),
        );
        eq_path(&fb.config_dir, "/home/bob/.config/xedeek");
        eq_path(&fb.state_dir, "/home/bob/.local/state/xedeek");
        eq_path(&fb.runtime_dir, "/tmp/xedeek-4242");
        eq_path(
            &resolve(&[("HOME", "/home/carol")], None).runtime_dir,
            "/home/carol/.local/state/xedeek/run",
        );

        let dm = Some(Path::new("/srv/daemon-models"));
        eq_path(
            p.resolve_models_dir_with(env_from(&[(ENV_MODELS_DIR, "/mnt/nvme/models")]), dm),
            "/mnt/nvme/models",
        );
        eq_path(
            p.resolve_models_dir_with(env_from(&[(ENV_MODELS_DIR, "")]), dm),
            "/srv/daemon-models",
        );
        eq_path(
            p.resolve_models_dir_with(env_from(&[]), None),
            "/usr/share-custom/xedeek/models",
        );
    }

    #[test]
    fn sanitize_model_id_preserves_safe_ids_and_blocks_traversal() {
        let p = resolve(&[("XDG_CACHE_HOME", "/var/cache")], Some(1000));
        assert_eq!(
            sanitize_model_id("qwen3.8-flash-next"),
            "qwen3.8-flash-next"
        );
        eq_path(
            p.kv_cache_dir_for_model("qwen3.8-flash-next"),
            "/var/cache/xedeek/kv_cache/qwen3.8-flash-next",
        );

        let traversal = sanitize_model_id("../../etc/passwd");
        assert!(
            !traversal.contains(['/', '\\'])
                && !traversal.contains("..")
                && !traversal.starts_with('.')
        );
        eq_path(
            p.kv_cache_dir_for_model("../../etc/passwd")
                .parent()
                .unwrap(),
            "/var/cache/xedeek/kv_cache",
        );

        let slash_a = sanitize_model_id("org/model");
        assert_ne!(slash_a, sanitize_model_id("org_model"));
        assert!(!slash_a.contains('/') && sanitize_model_id("").starts_with("default_"));
        let dots_only = sanitize_model_id("...");
        assert!(!dots_only.starts_with('.') && !dots_only.contains(".."));

        let decoded: XdgPaths = serde_json::from_str(&serde_json::to_string(&p).unwrap()).unwrap();
        assert_eq!(decoded, p);
    }

    #[test]
    fn hf_hub_cache_dir_precedence_and_empty_fallbacks() {
        eq_path(
            resolve_hf_hub_cache_dir_with(env_from(&[
                ("HUGGINGFACE_HUB_CACHE", "/nvme/hf-hub"),
                ("HF_HOME", "/nvme/hf-home"),
                ("XDG_CACHE_HOME", "/nvme/xdg-cache"),
                ("HOME", "/home/alice"),
            ])),
            "/nvme/hf-hub",
        );
        eq_path(
            resolve_hf_hub_cache_dir_with(env_from(&[
                ("HUGGINGFACE_HUB_CACHE", ""),
                ("HF_HOME", "/nvme/hf-home"),
                ("XDG_CACHE_HOME", "/nvme/xdg-cache"),
                ("HOME", "/home/alice"),
            ])),
            "/nvme/hf-home/hub",
        );
        eq_path(
            resolve_hf_hub_cache_dir_with(env_from(&[
                ("HF_HOME", ""),
                ("XDG_CACHE_HOME", "/nvme/xdg-cache"),
                ("HOME", "/home/alice"),
            ])),
            "/nvme/xdg-cache/huggingface/hub",
        );
        eq_path(
            resolve_hf_hub_cache_dir_with(env_from(&[
                ("XDG_CACHE_HOME", "relative/cache"),
                ("HOME", "/home/alice"),
            ])),
            "/home/alice/.cache/huggingface/hub",
        );

        let xdg = resolve(
            &[("HOME", "/home/bob"), ("XDG_CACHE_HOME", "/srv/cache")],
            Some(1000),
        );
        eq_path(
            xdg.resolve_hf_hub_cache_dir_with(env_from(&[])),
            "/srv/cache/huggingface/hub",
        );
        eq_path(
            xdg.resolve_hf_hub_cache_dir_with(env_from(&[("HF_HOME", "/mnt/hf")])),
            "/mnt/hf/hub",
        );
    }
}
