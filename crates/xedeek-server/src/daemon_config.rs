//! Daemon configuration (`daemon.json`) for XeDeek v2.

use std::ffi::OsString;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use xedeek_core::util::{ensure_valid, load_json, load_json_or, save_json_atomic};
use xedeek_core::{define_config_with_defaults, CoreError, DcBoxConfig};
use xedeek_sys::{sanitize_model_id, XdgPaths};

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

define_config_with_defaults! {
    /// Top-level daemon configuration persisted in `$XDG_CONFIG_HOME/xedeek/daemon.json`.
    #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
    #[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
    #[serde(default, deny_unknown_fields)]
    #[cfg_attr(feature = "schema", schemars(title = "XeDeek Daemon Configuration"))]
    pub struct DaemonConfig {
        /// HTTP bind host address (default `"127.0.0.1"`).
        #[cfg_attr(feature = "schema", schemars(length(min = 1)))]
        pub host: String = DEFAULT_DAEMON_HOST.to_owned(),
        /// HTTP bind port (default `8080`).
        #[cfg_attr(feature = "schema", schemars(range(min = 1)))]
        pub port: u16 = DEFAULT_DAEMON_PORT,
        /// Optional override path for the daemon control Unix socket (`daemon.sock`).
        #[serde(skip_serializing_if = "Option::is_none")]
        pub socket_path: Option<PathBuf>,
        /// Base directory for resolving relative model asset paths in `models.json`.
        ///
        /// Empty (the default) defers to `XEDEEK_MODELS_DIR` and then `$XDG_DATA_HOME/xedeek/models`.
        pub models_dir: PathBuf,
        /// Optional default model identifier to load on startup.
        #[serde(skip_serializing_if = "Option::is_none")]
        #[cfg_attr(feature = "schema", schemars(length(min = 1)))]
        pub default_model: Option<String>,
        /// Optional CPU-only embedding model references (registered `models.json` IDs or local paths)
        /// loaded on startup with `0 B` GPU VRAM for `POST /v1/embeddings`.
        #[serde(skip_serializing_if = "Vec::is_empty")]
        pub embedding_models: Vec<String>,
        /// Tier-1 GPU idle timeout in seconds before entering `gt-c0` residency (default `30`).
        pub idle_timeout_secs: u64 = DEFAULT_IDLE_TIMEOUT_SECS,
        /// Tier-2 idle timeout in seconds before full runner unload (`0` = never auto-unload).
        pub keep_alive_secs: u64 = DEFAULT_KEEP_ALIVE_SECS,
        /// Graceful drain timeout in seconds during model switch or shutdown (default `30`).
        pub drain_timeout_secs: u64 = DEFAULT_DRAIN_TIMEOUT_SECS,
        /// Optional override root directory for NVMe KV prefix caches.
        #[serde(skip_serializing_if = "Option::is_none")]
        pub kv_cache_dir: Option<PathBuf>,
        /// Maximum NVMe KV prefix cache disk budget in GiB (default `32.0`; `0.0` disables disk cache).
        #[cfg_attr(feature = "schema", schemars(range(min = 0.0)))]
        pub kv_cache_disk_gb: f64 = DEFAULT_KV_CACHE_DISK_GB,
        /// NVMe KV prefix cache entry time-to-live in hours (default `72.0`).
        #[cfg_attr(feature = "schema", schemars(range(min = 0.0)))]
        pub kv_cache_ttl_hours: f64 = DEFAULT_KV_CACHE_TTL_HOURS,
        /// Optional override directory for session logs.
        #[serde(skip_serializing_if = "Option::is_none")]
        pub session_log_dir: Option<PathBuf>,
        /// Maximum retained session log size in MiB (default `100`).
        pub session_log_max_mb: u64 = DEFAULT_SESSION_LOG_MAX_MB,
        /// Default maximum continuous-batching concurrency (default `1`).
        #[cfg_attr(feature = "schema", schemars(range(min = 1)))]
        pub max_batch_size: usize = DEFAULT_MAX_BATCH_SIZE,
        /// Maximum queued inference requests awaiting a batch slot (default `4`).
        pub max_queued_requests: usize = DEFAULT_MAX_QUEUED_REQUESTS,
        /// Maximum milliseconds a queued request waits for a batch slot before HTTP 503 rejection (`0` = wait indefinitely).
        pub queue_wait_timeout_ms: u64,
        /// Whether to reject new requests immediately with HTTP 503 when the queue is full.
        pub fail_fast_on_full: bool,
        /// CPU thread count for hybrid MoE expert execution (`0` = auto-detect).
        pub moe_cpu_threads: usize,
        /// Default toggle enabling zero-Host-USM direct-to-NVMe cold KV spilling (`0 B` Host-USM KV cache).
        pub zero_host_kv: bool,
        /// Optional default `DC-Box` dual-channel sparse KV page selection configuration.
        #[serde(skip_serializing_if = "Option::is_none")]
        pub dc_box: Option<DcBoxConfig>,
    }
}

impl DaemonConfig {
    /// Creates a [`DaemonConfig`] initialized with built-in defaults.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Validates all configuration invariants.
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
            self.embedding_models.iter().all(|m| !m.trim().is_empty()),
            "daemon.embedding_models entries must not be empty",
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
        )?;
        ensure_valid(
            !self.zero_host_kv || self.kv_cache_disk_gb > 0.0,
            "daemon.zero_host_kv requires daemon.kv_cache_disk_gb > 0",
        )?;
        if let Some(dc_box) = &self.dc_box {
            dc_box.validate()?;
        }
        Ok(())
    }

    fn from_json_str(text: &str) -> Result<Self, CoreError> {
        let cfg: Self = serde_json::from_str(text)?;
        cfg.validate()?;
        Ok(cfg)
    }

    /// Loads and validates a [`DaemonConfig`] from `path`.
    pub fn load(path: impl AsRef<Path>) -> Result<Self, CoreError> {
        load_json(path.as_ref(), Self::from_json_str)
    }

    /// Loads and validates `path`, returning [`DaemonConfig::default`] if missing.
    pub fn load_or_default(path: impl AsRef<Path>) -> Result<Self, CoreError> {
        load_json_or(path.as_ref(), Self::default, Self::from_json_str)
    }

    /// Validates and atomically writes this configuration as pretty-printed JSON to `path`.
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

    /// Returns a copy with disk NVMe prefix-cache spilling disabled.
    #[must_use]
    pub fn without_disk_kv_cache(mut self) -> Self {
        self.kv_cache_disk_gb = 0.0;
        self
    }

    /// Returns the effective KV cache directory for `model_id`.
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

    /// Returns the effective models dir (`XEDEEK_MODELS_DIR` > `self.models_dir` > `xdg.models_dir()`).
    #[must_use]
    pub fn effective_models_dir_with<F>(&self, xdg: &XdgPaths, env: F) -> PathBuf
    where
        F: FnMut(&str) -> Option<OsString>,
    {
        xdg.resolve_models_dir_with(env, self.daemon_models_dir())
    }

    /// Returns the effective models base directory from the process environment or XDG defaults.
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

    /// Returns the raw session log directory string (empty when unset) and max byte cap.
    #[must_use]
    pub fn session_log_settings(&self) -> (String, usize) {
        let dir = self
            .session_log_dir
            .as_deref()
            .map_or_default(|p| p.display().to_string());
        let max_bytes = (self.session_log_max_mb.max(1) as usize) * 1024 * 1024;
        (dir, max_bytes)
    }

    /// Returns the configured HTTP bind host.
    #[must_use]
    pub fn host(&self) -> &str {
        &self.host
    }

    /// Returns the configured maximum continuous-batching concurrency (at least `1`).
    #[must_use]
    pub const fn effective_max_batch_size(&self) -> usize {
        if self.max_batch_size == 0 {
            1
        } else {
            self.max_batch_size
        }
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

    /// Loads `path` (or defaults), updates `keep_alive_secs`, validates, and atomically saves.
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

    /// Records the actual OS-assigned listener `addr` after binding and validates the config.
    pub fn record_bound_addr(&mut self, addr: std::net::SocketAddr) -> Result<(), CoreError> {
        ensure_valid(addr.port() != 0, "bound listener port must be non-zero")?;
        self.port = addr.port();
        self.validate()
    }

    /// Enables zero-Host-USM direct-to-NVMe cold KV spilling and validates the config.
    pub fn enable_zero_host_kv(&mut self) -> Result<(), CoreError> {
        self.zero_host_kv = true;
        self.validate()
    }

    /// Sets the default `DC-Box` sparse KV configuration and validates the config.
    pub fn set_dc_box(&mut self, dc_box: DcBoxConfig) -> Result<(), CoreError> {
        dc_box.validate()?;
        self.dc_box = Some(dc_box);
        self.validate()
    }

    /// Returns the configured CPU-only embedding model references.
    #[must_use]
    pub fn embedding_models(&self) -> &[String] {
        &self.embedding_models
    }

    /// Merges non-empty embedding model references without duplicates and validates the config.
    pub fn add_embedding_models(&mut self, refs: &[String]) -> Result<(), CoreError> {
        for model_ref in refs {
            let trimmed = model_ref.trim();
            if !trimmed.is_empty() && !self.embedding_models.iter().any(|m| m == trimmed) {
                self.embedding_models.push(trimmed.to_owned());
            }
        }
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

    fn eq_path(got: impl AsRef<Path>, want: &str) {
        assert_eq!(got.as_ref(), Path::new(want));
    }

    fn env_from<'a>(vars: &'a [(&'a str, &'a str)]) -> impl FnMut(&str) -> Option<OsString> + 'a {
        move |key| {
            vars.iter()
                .find_map(|&(k, v)| (k == key).then(|| OsString::from(v)))
        }
    }

    fn cfg_with(mutate: impl FnOnce(&mut DaemonConfig)) -> DaemonConfig {
        let mut cfg = DaemonConfig::default();
        mutate(&mut cfg);
        cfg
    }

    #[test]
    fn save_load_partial_and_validation() {
        let dir = tempfile::tempdir().unwrap();
        assert!(DaemonConfig::new().validate().is_ok());
        assert_eq!(
            DaemonConfig::load_or_default(dir.path().join("missing.json")).unwrap(),
            DaemonConfig::default()
        );

        let path = dir.path().join("daemon.json");
        let original = cfg_with(|c| {
            c.host = "0.0.0.0".into();
            c.port = 9090;
            c.socket_path = Some(PathBuf::from("/run/xedeek/custom.sock"));
            c.models_dir = PathBuf::from("/srv/models");
            c.default_model = Some("qwen3.8-flash-next".into());
            c.keep_alive_secs = 300;
            c.fail_fast_on_full = true;
            c.moe_cpu_threads = 8;
        });
        original.save(&path).unwrap();
        assert_eq!(DaemonConfig::load(&path).unwrap(), original);

        let partial = dir.path().join("partial.json");
        fs::write(&partial, r#"{"port": 8081, "fail_fast_on_full": true}"#).unwrap();
        let loaded = DaemonConfig::load(&partial).unwrap();
        assert_eq!(
            (loaded.port, loaded.fail_fast_on_full, loaded.host.as_str()),
            (8081, true, "127.0.0.1")
        );

        let unknown = dir.path().join("unknown.json");
        fs::write(&unknown, r#"{"bogus_key": 123}"#).unwrap();
        assert!(DaemonConfig::load(&unknown).is_err());

        assert!(cfg_with(|c| c.host = "   ".into()).validate().is_err());
        assert!(cfg_with(|c| c.port = 0).validate().is_err());
        assert!(cfg_with(|c| c.max_batch_size = 0).validate().is_err());
        assert!(cfg_with(|c| c.kv_cache_disk_gb = -1.0).validate().is_err());
        assert!(cfg_with(|c| c.kv_cache_ttl_hours = f64::NAN)
            .validate()
            .is_err());
        assert!(cfg_with(|c| c.default_model = Some(" ".into()))
            .validate()
            .is_err());
        assert!(cfg_with(|c| c.models_dir = PathBuf::from("   "))
            .validate()
            .is_err());
        assert!(cfg_with(|c| {
            c.zero_host_kv = true;
            c.kv_cache_disk_gb = 0.0;
        })
        .validate()
        .is_err());
        assert!(cfg_with(|c| c.zero_host_kv = true).validate().is_ok());

        let dc_path = dir.path().join("daemon_dcbox.json");
        let with_dc = cfg_with(|c| {
            c.dc_box = Some(DcBoxConfig {
                min_context_tokens: 8192,
                top_k_ub: 24,
                top_k_mid: 24,
                ..DcBoxConfig::default()
            });
        });
        with_dc.save(&dc_path).unwrap();
        assert_eq!(DaemonConfig::load(&dc_path).unwrap(), with_dc);

        let partial_dc = dir.path().join("partial_dcbox.json");
        fs::write(&partial_dc, r#"{"dc_box": {"min_context_tokens": 16384}}"#).unwrap();
        assert_eq!(
            DaemonConfig::load(&partial_dc).unwrap().dc_box,
            Some(DcBoxConfig {
                min_context_tokens: 16384,
                ..DcBoxConfig::default()
            })
        );
        assert!(cfg_with(|c| {
            c.dc_box = Some(DcBoxConfig {
                min_context_tokens: 0,
                ..DcBoxConfig::default()
            });
        })
        .validate()
        .is_err());
    }

    #[test]
    fn effective_paths_bind_addr_and_schema() {
        let xdg = XdgPaths::resolve_with(
            env_from(&[
                ("HOME", "/home/test"),
                ("XDG_STATE_HOME", "/state"),
                ("XDG_CACHE_HOME", "/cache"),
                ("XDG_DATA_HOME", "/data"),
                ("XDG_RUNTIME_DIR", "/run/user/1000"),
            ]),
            Some(1000),
        );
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

        let o = cfg_with(|c| {
            c.socket_path = Some(PathBuf::from("/tmp/alt.sock"));
            c.models_dir = PathBuf::from("/srv/models");
            c.kv_cache_dir = Some(PathBuf::from("/nvme/kv"));
            c.session_log_dir = Some(PathBuf::from("/tmp/sessions"));
            c.host = "0.0.0.0".into();
            c.port = 9090;
            c.keep_alive_secs = 600;
        });
        eq_path(o.effective_socket_path(&xdg), "/tmp/alt.sock");
        eq_path(
            o.effective_models_dir_with(&xdg, env_from(&[])),
            "/srv/models",
        );
        eq_path(
            o.effective_models_dir_with(
                &xdg,
                env_from(&[(xedeek_sys::ENV_MODELS_DIR, "/env/models")]),
            ),
            "/env/models",
        );
        eq_path(
            o.effective_kv_cache_dir(&xdg, "qwen3-14b"),
            "/nvme/kv/qwen3-14b",
        );
        eq_path(o.effective_session_log_dir(&xdg), "/tmp/sessions");

        assert_eq!(
            (d.bind_addr().as_str(), d.endpoint_url().as_str()),
            ("127.0.0.1:8080", "http://127.0.0.1:8080")
        );
        assert_eq!(
            (o.bind_addr().as_str(), o.endpoint_url().as_str()),
            ("0.0.0.0:9090", "http://127.0.0.1:9090")
        );
        assert_eq!(
            (
                o.effective_keep_alive_secs(None),
                o.effective_keep_alive_secs(Some(120))
            ),
            (600, 120)
        );
        let v6 = cfg_with(|c| {
            c.host = "::".into();
            c.port = 8081;
        });
        assert_eq!(
            (v6.bind_addr().as_str(), v6.endpoint_url().as_str()),
            ("[::]:8081", "http://[::1]:8081")
        );

        #[cfg(feature = "schema")]
        {
            let schema = serde_json::to_value(schemars::schema_for!(DaemonConfig)).unwrap();
            assert_eq!(schema["additionalProperties"], false);
            assert!(schema.get("required").is_none());
        }
    }
}
