//! Daemon configuration (`daemon.json`) for XeDeek v2.
//!
//! Provides typed serde defaults, strict validation, atomic persistence, and XDG path
//! resolution helpers.

use std::ffi::OsString;
use std::path::{Path, PathBuf};

use schemars::JsonSchema;
use serde::{Deserialize, Serialize};

use crate::util::{ensure_valid, load_json, load_json_or, save_json_atomic};
use crate::xdg::{sanitize_model_id, XdgPaths};
use crate::CoreError;

/// Default HTTP bind host.
pub const DEFAULT_DAEMON_HOST: &str = "127.0.0.1";
/// Default HTTP bind port.
pub const DEFAULT_DAEMON_PORT: u16 = 8080;
/// Default Tier-1 GPU idle timeout (`gt-c0` entry) in seconds.
pub const DEFAULT_IDLE_TIMEOUT_SECS: u64 = 30;
/// Default Tier-2 model auto-unload timeout in seconds (`0` = never auto-unload).
pub const DEFAULT_KEEP_ALIVE_SECS: u64 = 0;
/// Default graceful request drain timeout in seconds.
pub const DEFAULT_DRAIN_TIMEOUT_SECS: u64 = 30;
/// Default NVMe KV prefix cache disk budget in GiB.
pub const DEFAULT_KV_CACHE_DISK_GB: f64 = 32.0;
/// Default NVMe KV prefix cache entry TTL in hours.
pub const DEFAULT_KV_CACHE_TTL_HOURS: f64 = 72.0;
/// Default maximum session log size in MiB.
pub const DEFAULT_SESSION_LOG_MAX_MB: u64 = 100;
/// Default continuous-batching maximum batch size.
pub const DEFAULT_MAX_BATCH_SIZE: usize = 1;
/// Default maximum queued inference requests.
pub const DEFAULT_MAX_QUEUED_REQUESTS: usize = 4;

fn default_host() -> String {
    DEFAULT_DAEMON_HOST.to_owned()
}

macro_rules! const_defaults {
    ($($fn_name:ident: $ty:ty = $val:expr),* $(,)?) => {
        $(const fn $fn_name() -> $ty { $val })*
    };
}

const_defaults! {
    default_port: u16 = DEFAULT_DAEMON_PORT,
    default_idle_timeout_secs: u64 = DEFAULT_IDLE_TIMEOUT_SECS,
    default_keep_alive_secs: u64 = DEFAULT_KEEP_ALIVE_SECS,
    default_drain_timeout_secs: u64 = DEFAULT_DRAIN_TIMEOUT_SECS,
    default_kv_cache_disk_gb: f64 = DEFAULT_KV_CACHE_DISK_GB,
    default_kv_cache_ttl_hours: f64 = DEFAULT_KV_CACHE_TTL_HOURS,
    default_session_log_max_mb: u64 = DEFAULT_SESSION_LOG_MAX_MB,
    default_max_batch_size: usize = DEFAULT_MAX_BATCH_SIZE,
    default_max_queued_requests: usize = DEFAULT_MAX_QUEUED_REQUESTS,
}

/// Top-level daemon configuration persisted in `$XDG_CONFIG_HOME/xedeek/daemon.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, JsonSchema)]
#[serde(default, deny_unknown_fields)]
#[schemars(title = "XeDeek Daemon Configuration")]
pub struct DaemonConfig {
    /// HTTP bind host address (default `"127.0.0.1"`).
    #[serde(default = "default_host")]
    #[schemars(length(min = 1))]
    pub host: String,
    /// HTTP bind port (default `8080`).
    #[serde(default = "default_port")]
    #[schemars(range(min = 1))]
    pub port: u16,
    /// Optional override path for the daemon control Unix socket (`daemon.sock`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub socket_path: Option<PathBuf>,
    /// Base directory for resolving relative model asset paths in `models.json`.
    ///
    /// Empty (the default) defers to `XEDEEK_MODELS_DIR` and then `$XDG_DATA_HOME/xedeek/models`.
    #[serde(default)]
    pub models_dir: PathBuf,
    /// Optional default model identifier to load on startup.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    #[schemars(length(min = 1))]
    pub default_model: Option<String>,
    /// Tier-1 GPU idle timeout in seconds before entering `gt-c0` residency (default `30`).
    #[serde(default = "default_idle_timeout_secs")]
    pub idle_timeout_secs: u64,
    /// Tier-2 idle timeout in seconds before full runner unload (`0` = never auto-unload).
    #[serde(default = "default_keep_alive_secs")]
    pub keep_alive_secs: u64,
    /// Graceful drain timeout in seconds during model switch or shutdown (default `30`).
    #[serde(default = "default_drain_timeout_secs")]
    pub drain_timeout_secs: u64,
    /// Optional override root directory for NVMe KV prefix caches.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kv_cache_dir: Option<PathBuf>,
    /// Maximum NVMe KV prefix cache disk budget in GiB (default `32.0`; `0.0` disables disk cache).
    #[serde(default = "default_kv_cache_disk_gb")]
    #[schemars(range(min = 0.0))]
    pub kv_cache_disk_gb: f64,
    /// NVMe KV prefix cache entry time-to-live in hours (default `72.0`).
    #[serde(default = "default_kv_cache_ttl_hours")]
    #[schemars(range(min = 0.0))]
    pub kv_cache_ttl_hours: f64,
    /// Optional override directory for session logs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub session_log_dir: Option<PathBuf>,
    /// Maximum retained session log size in MiB (default `100`).
    #[serde(default = "default_session_log_max_mb")]
    pub session_log_max_mb: u64,
    /// Default maximum continuous-batching concurrency (default `1`).
    #[serde(default = "default_max_batch_size")]
    #[schemars(range(min = 1))]
    pub max_batch_size: usize,
    /// Maximum queued inference requests awaiting a batch slot (default `4`).
    #[serde(default = "default_max_queued_requests")]
    pub max_queued_requests: usize,
    /// Whether to reject new requests immediately with HTTP 503 when the queue is full.
    #[serde(default)]
    pub fail_fast_on_full: bool,
    /// CPU thread count for hybrid MoE expert execution (`0` = auto-detect).
    #[serde(default)]
    pub moe_cpu_threads: usize,
}

impl Default for DaemonConfig {
    fn default() -> Self {
        Self {
            host: default_host(),
            port: default_port(),
            socket_path: None,
            models_dir: PathBuf::new(),
            default_model: None,
            idle_timeout_secs: default_idle_timeout_secs(),
            keep_alive_secs: default_keep_alive_secs(),
            drain_timeout_secs: default_drain_timeout_secs(),
            kv_cache_dir: None,
            kv_cache_disk_gb: default_kv_cache_disk_gb(),
            kv_cache_ttl_hours: default_kv_cache_ttl_hours(),
            session_log_dir: None,
            session_log_max_mb: default_session_log_max_mb(),
            max_batch_size: default_max_batch_size(),
            max_queued_requests: default_max_queued_requests(),
            fail_fast_on_full: false,
            moe_cpu_threads: 0,
        }
    }
}

impl DaemonConfig {
    /// Creates a [`DaemonConfig`] initialized with built-in defaults.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Validates all configuration invariants.
    ///
    /// # Errors
    ///
    /// Returns [`CoreError::Validation`] if any field violates range or non-emptiness constraints.
    pub fn validate(&self) -> Result<(), CoreError> {
        ensure_valid(
            !self.host.trim().is_empty(),
            "daemon.host must not be empty",
        )?;
        ensure_valid(self.port != 0, "daemon.port must be in 1..=65535")?;
        ensure_valid(
            self.models_dir.as_os_str().is_empty()
                || !self
                    .models_dir
                    .to_str()
                    .is_some_and(|s| s.trim().is_empty()),
            "daemon.models_dir must not be whitespace-only when set",
        )?;
        ensure_valid(
            self.default_model
                .as_deref()
                .is_none_or(|m| !m.trim().is_empty()),
            "daemon.default_model must not be empty when set",
        )?;
        ensure_valid(
            self.kv_cache_disk_gb.is_finite() && self.kv_cache_disk_gb >= 0.0,
            "daemon.kv_cache_disk_gb must be finite and >= 0",
        )?;
        ensure_valid(
            self.kv_cache_ttl_hours.is_finite() && self.kv_cache_ttl_hours >= 0.0,
            "daemon.kv_cache_ttl_hours must be finite and >= 0",
        )?;
        ensure_valid(
            self.max_batch_size != 0,
            "daemon.max_batch_size must be >= 1",
        )
    }

    fn from_json_str(text: &str) -> Result<Self, CoreError> {
        let cfg: Self = serde_json::from_str(text)?;
        cfg.validate()?;
        Ok(cfg)
    }

    /// Loads and validates a [`DaemonConfig`] from `path`.
    ///
    /// # Errors
    ///
    /// Returns [`CoreError::Io`], [`CoreError::Json`], or [`CoreError::Validation`].
    pub fn load(path: impl AsRef<Path>) -> Result<Self, CoreError> {
        load_json(path.as_ref(), Self::from_json_str)
    }

    /// Loads and validates `path`, returning [`DaemonConfig::default`] if the file does not exist.
    ///
    /// # Errors
    ///
    /// Returns [`CoreError::Io`] (for errors other than `NotFound`), [`CoreError::Json`], or
    /// [`CoreError::Validation`].
    pub fn load_or_default(path: impl AsRef<Path>) -> Result<Self, CoreError> {
        load_json_or(path.as_ref(), Self::default, Self::from_json_str)
    }

    /// Validates and atomically writes this configuration as pretty-printed JSON to `path`.
    ///
    /// # Errors
    ///
    /// Returns [`CoreError::Validation`], [`CoreError::Json`], or [`CoreError::Io`].
    pub fn save(&self, path: impl AsRef<Path>) -> Result<(), CoreError> {
        self.validate()?;
        save_json_atomic(path.as_ref(), self)
    }

    /// Returns the effective daemon socket path, falling back to `xdg.daemon_socket_path()`.
    #[must_use]
    pub fn effective_socket_path(&self, xdg: &XdgPaths) -> PathBuf {
        self.socket_path
            .clone()
            .unwrap_or_else(|| xdg.daemon_socket_path())
    }

    /// Returns the effective KV cache directory for `model_id`.
    ///
    /// Uses `self.kv_cache_dir/<sanitized_model_id>` when overridden, or
    /// `xdg.kv_cache_dir_for_model(model_id)` otherwise.
    #[must_use]
    pub fn effective_kv_cache_dir(&self, xdg: &XdgPaths, model_id: &str) -> PathBuf {
        match &self.kv_cache_dir {
            Some(dir) => dir.join(sanitize_model_id(model_id)),
            None => xdg.kv_cache_dir_for_model(model_id),
        }
    }

    fn daemon_models_dir(&self) -> Option<&Path> {
        (!self.models_dir.as_os_str().is_empty()).then_some(self.models_dir.as_path())
    }

    /// Returns the effective models base directory using an explicit environment lookup seam.
    ///
    /// Precedence: `XEDEEK_MODELS_DIR` > non-empty `self.models_dir` > `xdg.models_dir()`.
    #[must_use]
    pub fn effective_models_dir_with<F>(&self, xdg: &XdgPaths, env: F) -> PathBuf
    where
        F: FnMut(&str) -> Option<OsString>,
    {
        xdg.resolve_models_dir_with(env, self.daemon_models_dir())
    }

    /// Returns the effective models base directory from the current process environment,
    /// `self.models_dir`, or `xdg.models_dir()`.
    #[must_use]
    pub fn effective_models_dir(&self, xdg: &XdgPaths) -> PathBuf {
        xdg.resolve_models_dir(self.daemon_models_dir())
    }

    /// Returns the effective session log directory, falling back to `xdg.sessions_dir()`.
    #[must_use]
    pub fn effective_session_log_dir(&self, xdg: &XdgPaths) -> PathBuf {
        self.session_log_dir
            .clone()
            .unwrap_or_else(|| xdg.sessions_dir())
    }

    /// Returns the configured socket bind address (`host:port`, bracketing bare IPv6 literals).
    #[must_use]
    pub fn bind_addr(&self) -> String {
        format_host_port(&self.host, self.port)
    }

    /// Returns the local HTTP endpoint URL (mapping wildcard bind addresses to loopback).
    #[must_use]
    pub fn endpoint_url(&self) -> String {
        format!(
            "http://{}",
            format_host_port(connect_host(&self.host), self.port)
        )
    }

    /// Returns the effective idle keep-alive timeout in seconds, preferring `override_secs`.
    #[must_use]
    pub const fn effective_keep_alive_secs(&self, override_secs: Option<u64>) -> u64 {
        match override_secs {
            Some(secs) => secs,
            None => self.keep_alive_secs,
        }
    }

    /// Loads `path` (or defaults), updates the default idle keep-alive timeout, validates, and
    /// atomically saves `daemon.json`.
    ///
    /// # Errors
    ///
    /// Returns [`CoreError::Validation`], [`CoreError::Json`], or [`CoreError::Io`].
    pub fn save_keep_alive_secs(
        path: impl AsRef<Path>,
        keep_alive_secs: u64,
    ) -> Result<(), CoreError> {
        let path = path.as_ref();
        let mut cfg = Self::load_or_default(path)?;
        cfg.keep_alive_secs = keep_alive_secs;
        cfg.save(path)
    }

    /// Consumes this config and returns its configured `(host, port)` listener pair.
    #[must_use]
    pub fn into_listen_host_port(self) -> (String, u16) {
        (self.host, self.port)
    }

    /// Records the actual OS-assigned listener `addr` after binding (updating `port` when bound
    /// to ephemeral port `0`) and validates the resulting configuration.
    ///
    /// # Errors
    ///
    /// Returns [`CoreError::Validation`] if `addr.port() == 0` or config invariants fail.
    pub fn record_bound_addr(&mut self, addr: std::net::SocketAddr) -> Result<(), CoreError> {
        ensure_valid(addr.port() != 0, "bound listener port must be non-zero")?;
        self.port = addr.port();
        self.validate()
    }
}

fn connect_host(host: &str) -> &str {
    match host.trim() {
        "0.0.0.0" => "127.0.0.1",
        "::" | "[::]" => "::1",
        other => other,
    }
}

fn format_host_port(host: &str, port: u16) -> String {
    let h = host.trim();
    if h.contains(':') && !h.starts_with('[') {
        format!("[{h}]:{port}")
    } else {
        format!("{h}:{port}")
    }
}

#[cfg(test)]
mod tests {
    use std::fs;

    use super::*;
    use crate::util::{env_from, eq_path};

    fn assert_invalid(mutate: impl FnOnce(&mut DaemonConfig)) {
        let mut cfg = DaemonConfig::default();
        mutate(&mut cfg);
        assert!(cfg.validate().is_err());
    }

    #[test]
    fn default_config_is_valid_and_matches_expected_defaults() {
        let cfg = DaemonConfig::new();
        assert!(cfg.validate().is_ok());
        assert_eq!(cfg.host, "127.0.0.1");
        assert_eq!(cfg.port, 8080);
        assert_eq!(cfg.socket_path, None);
        assert_eq!(cfg.default_model, None);
        assert_eq!(cfg.idle_timeout_secs, 30);
        assert_eq!(cfg.keep_alive_secs, 0);
        assert_eq!(cfg.drain_timeout_secs, 30);
        assert_eq!(cfg.kv_cache_dir, None);
        assert!((cfg.kv_cache_disk_gb - 32.0).abs() < f64::EPSILON);
        assert!((cfg.kv_cache_ttl_hours - 72.0).abs() < f64::EPSILON);
        assert_eq!(cfg.session_log_dir, None);
        assert_eq!(cfg.session_log_max_mb, 100);
        assert_eq!(cfg.max_batch_size, 1);
        assert_eq!(cfg.max_queued_requests, 4);
        assert!(!cfg.fail_fast_on_full);
        assert_eq!(cfg.moe_cpu_threads, 0);
    }

    #[test]
    fn round_trips_via_atomic_save_and_load() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("daemon.json");

        let original = DaemonConfig {
            host: "0.0.0.0".into(),
            port: 9090,
            socket_path: Some(PathBuf::from("/run/xedeek/custom.sock")),
            models_dir: PathBuf::from("/srv/models"),
            default_model: Some("qwen3.8-flash-next".into()),
            idle_timeout_secs: 45,
            keep_alive_secs: 300,
            drain_timeout_secs: 15,
            kv_cache_dir: Some(PathBuf::from("/nvme/kv")),
            kv_cache_disk_gb: 64.0,
            kv_cache_ttl_hours: 24.0,
            session_log_dir: Some(PathBuf::from("/var/log/xedeek")),
            session_log_max_mb: 250,
            max_batch_size: 4,
            max_queued_requests: 16,
            fail_fast_on_full: true,
            moe_cpu_threads: 8,
        };

        original.save(&path).unwrap();
        assert_eq!(DaemonConfig::load(&path).unwrap(), original);
    }

    #[test]
    fn load_or_default_returns_defaults_for_missing_file_and_partial_json() {
        let dir = tempfile::tempdir().unwrap();
        let missing = dir.path().join("missing.json");
        assert_eq!(
            DaemonConfig::load_or_default(&missing).unwrap(),
            DaemonConfig::default()
        );

        let partial = dir.path().join("partial.json");
        fs::write(&partial, r#"{"port": 8081, "fail_fast_on_full": true}"#).unwrap();
        let loaded = DaemonConfig::load(&partial).unwrap();
        assert_eq!(loaded.port, 8081);
        assert!(loaded.fail_fast_on_full);
        assert_eq!(loaded.host, "127.0.0.1");
        assert_eq!(loaded.max_batch_size, 1);
    }

    #[test]
    fn rejects_invalid_fields_and_unknown_keys() {
        let dir = tempfile::tempdir().unwrap();
        let unknown_path = dir.path().join("unknown.json");
        fs::write(&unknown_path, r#"{"bogus_key": 123}"#).unwrap();
        assert!(DaemonConfig::load(&unknown_path).is_err());

        assert_invalid(|c| c.host = "   ".into());
        assert_invalid(|c| c.port = 0);
        assert_invalid(|c| c.max_batch_size = 0);
        assert_invalid(|c| c.kv_cache_disk_gb = -1.0);
        assert_invalid(|c| c.kv_cache_ttl_hours = f64::NAN);
        assert_invalid(|c| c.default_model = Some(" ".into()));
        assert_invalid(|c| c.models_dir = PathBuf::from("   "));
    }

    #[test]
    fn effective_paths_use_overrides_or_xdg_defaults() {
        let vars = [
            ("HOME", "/home/test"),
            ("XDG_STATE_HOME", "/state"),
            ("XDG_CACHE_HOME", "/cache"),
            ("XDG_DATA_HOME", "/data"),
            ("XDG_RUNTIME_DIR", "/run/user/1000"),
        ];
        let xdg = XdgPaths::resolve_with(env_from(&vars), Some(1000));

        let d = DaemonConfig::default();
        eq_path(
            d.effective_socket_path(&xdg),
            "/run/user/1000/xedeek/daemon.sock",
        );
        eq_path(
            d.effective_models_dir_with(&xdg, env_from(&[])),
            "/data/xedeek/models",
        );
        eq_path(
            d.effective_kv_cache_dir(&xdg, "qwen3-14b"),
            "/cache/xedeek/kv_cache/qwen3-14b",
        );
        eq_path(d.effective_session_log_dir(&xdg), "/state/xedeek/sessions");

        let o = DaemonConfig {
            socket_path: Some(PathBuf::from("/tmp/alt.sock")),
            models_dir: PathBuf::from("/srv/models"),
            kv_cache_dir: Some(PathBuf::from("/nvme/kv")),
            session_log_dir: Some(PathBuf::from("/tmp/sessions")),
            ..DaemonConfig::default()
        };
        eq_path(o.effective_socket_path(&xdg), "/tmp/alt.sock");
        eq_path(
            o.effective_models_dir_with(&xdg, env_from(&[])),
            "/srv/models",
        );
        eq_path(
            o.effective_models_dir_with(&xdg, env_from(&[(crate::ENV_MODELS_DIR, "/env/models")])),
            "/env/models",
        );
        eq_path(
            o.effective_kv_cache_dir(&xdg, "qwen3-14b"),
            "/nvme/kv/qwen3-14b",
        );
        eq_path(o.effective_session_log_dir(&xdg), "/tmp/sessions");
    }

    #[test]
    fn json_schema_reflects_strict_daemon_config_contract() {
        let schema = serde_json::to_value(schemars::schema_for!(DaemonConfig)).unwrap();
        assert_eq!(
            schema["$schema"],
            "https://json-schema.org/draft/2020-12/schema"
        );
        assert_eq!(schema["additionalProperties"], false);
        assert_eq!(schema["properties"]["host"]["default"], DEFAULT_DAEMON_HOST);
        assert_eq!(schema["properties"]["port"]["default"], DEFAULT_DAEMON_PORT);
        assert!(schema.get("required").is_none());
    }

    #[test]
    fn bind_addr_endpoint_url_and_effective_keep_alive_handle_wildcards_and_ipv6() {
        let check = |cfg: DaemonConfig, bind: &str, url: &str, def_ka: u64, ovr_ka: u64| {
            assert_eq!(cfg.bind_addr(), bind);
            assert_eq!(cfg.endpoint_url(), url);
            assert_eq!(cfg.effective_keep_alive_secs(None), def_ka);
            assert_eq!(cfg.effective_keep_alive_secs(Some(ovr_ka)), ovr_ka);
        };
        check(
            DaemonConfig::default(),
            "127.0.0.1:8080",
            "http://127.0.0.1:8080",
            0,
            300,
        );
        check(
            DaemonConfig {
                host: "0.0.0.0".into(),
                port: 9090,
                keep_alive_secs: 600,
                ..Default::default()
            },
            "0.0.0.0:9090",
            "http://127.0.0.1:9090",
            600,
            120,
        );
        let v6 = DaemonConfig {
            host: "::".into(),
            port: 8081,
            ..Default::default()
        };
        assert_eq!(v6.bind_addr(), "[::]:8081");
        assert_eq!(v6.endpoint_url(), "http://[::1]:8081");
    }
}
