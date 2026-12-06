//! HuggingFace Hub and opt-in ModelScope HTTP downloader and local cache resolver.
//!
//! Defaults to official `https://huggingface.co`, honors `HF_ENDPOINT`, `HF_TOKEN`, and
//! `HUGGING_FACE_HUB_TOKEN`, and validates that all URLs use `http://` or `https://`.

use std::fmt;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use serde::Serialize;
use serde_json::Value;
use ureq::http::Uri;
use ureq::tls::{Certificate, RootCerts, TlsConfig, TlsProvider};
use ureq::Agent;

use crate::HfError;

/// Default official HuggingFace Hub base endpoint.
pub const DEFAULT_HF_ENDPOINT: &str = "https://huggingface.co";
/// Opt-in ModelScope mirror base URL.
pub const MODELSCOPE_BASE_URL: &str = "https://modelscope.cn/models";
/// Opt-in ModelScope API base URL for repository file listings.
pub const MODELSCOPE_API_BASE_URL: &str = "https://modelscope.cn/api/v1/models";

/// Default model artifact filename patterns downloaded by [`HfClient::download_repo`]
/// when [`RepoDownloadOptions::include_patterns`] is empty.
pub const DEFAULT_REPO_INCLUDE_PATTERNS: &[&str] = &[
    "config.json",
    "configuration.json",
    "generation_config.json",
    "processor_config.json",
    "chat_template.jinja",
    "tokenizer.json",
    "tokenizer_config.json",
    "tokenizer-compat/tokenizer.json",
    "special_tokens_map.json",
    "vocab.json",
    "merges.txt",
    "*.safetensors",
    "model.safetensors.index.json",
    "encoding_*.py",
    "LICENSE*",
    "NOTICE*",
    "README.md",
    "README-tokenizer.md",
];

/// Single file entry returned by [`HfClient::list_repo_files`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct RepoFileEntry {
    /// Repository-relative POSIX path (validated against traversal).
    pub rfilename: String,
    /// Known remote byte size (LFS size when available), if reported by the Hub API.
    pub size: Option<u64>,
}

/// Per-file progress update passed to [`RepoDownloadOptions::progress_cb`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RepoDownloadProgress {
    /// 1-based index of the file being processed.
    pub file_index: usize,
    /// Total number of matched files in the download plan.
    pub total_files: usize,
    /// Repository-relative filename.
    pub filename: String,
    /// `true` when the existing local file matched and was skipped.
    pub skipped: bool,
    /// File size in bytes.
    pub bytes: u64,
}

/// Callback invoked after each file is skipped or downloaded by [`HfClient::download_repo`].
pub type RepoProgressCallback = Arc<dyn Fn(&RepoDownloadProgress) + Send + Sync>;

/// Options controlling [`HfClient::download_repo`].
#[derive(Clone)]
pub struct RepoDownloadOptions {
    /// Filename glob patterns to include (`*` / `?`). When empty, uses
    /// [`DEFAULT_REPO_INCLUDE_PATTERNS`].
    pub include_patterns: Vec<String>,
    /// Skip files that already exist locally with matching size (default: `true`).
    pub skip_existing: bool,
    /// Optional explicit HuggingFace endpoint override (defaults to `HF_ENDPOINT` / official Hub).
    pub hf_endpoint: Option<String>,
    /// Opt-in ModelScope mirror (`false` by default).
    pub modelscope: bool,
    /// Optional per-file completion/skip progress callback.
    pub progress_cb: Option<RepoProgressCallback>,
}

impl Default for RepoDownloadOptions {
    fn default() -> Self {
        Self {
            include_patterns: Vec::new(),
            skip_existing: true,
            hf_endpoint: None,
            modelscope: false,
            progress_cb: None,
        }
    }
}

impl fmt::Debug for RepoDownloadOptions {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RepoDownloadOptions")
            .field("include_patterns", &self.include_patterns)
            .field("skip_existing", &self.skip_existing)
            .field("hf_endpoint", &self.hf_endpoint)
            .field("modelscope", &self.modelscope)
            .field("has_progress_cb", &self.progress_cb.is_some())
            .finish()
    }
}

/// Summary returned by [`HfClient::download_repo`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct RepoDownloadReport {
    /// Source repository identifier (e.g. `"Qwen/Qwen3-30B-A3B"`).
    pub repo_id: String,
    /// Local destination directory populated with downloaded files.
    pub dest_dir: PathBuf,
    /// Repository-relative filenames freshly downloaded into `dest_dir`.
    pub files_downloaded: Vec<String>,
    /// Repository-relative filenames skipped because they already existed locally.
    pub files_skipped: Vec<String>,
    /// Total bytes across all downloaded and skipped files.
    pub total_bytes: u64,
}

/// Validates that `url` uses `http://` or `https://` with a non-empty host.
///
/// # Errors
///
/// Returns [`HfError::InvalidInput`] for any non-HTTP(S) scheme or missing host.
pub fn validate_http_url(url: &str) -> Result<&str, HfError> {
    let uri: Uri = url.parse().map_err(|_| {
        HfError::InvalidInput(format!(
            "unsupported or invalid URL (expected http/https): {url:?}"
        ))
    })?;
    let scheme = uri.scheme_str().unwrap_or("");
    let has_host = uri.host().is_some_and(|h| !h.is_empty());
    if (scheme != "http" && scheme != "https") || !has_host {
        return Err(HfError::InvalidInput(format!(
            "unsupported or invalid URL (expected http/https): {url:?}"
        )));
    }
    Ok(url)
}

/// Resolves the HuggingFace Hub endpoint using an explicit override or `HF_ENDPOINT`,
/// defaulting to [`DEFAULT_HF_ENDPOINT`].
///
/// # Errors
///
/// Returns [`HfError::InvalidInput`] if the resolved endpoint is not a valid HTTP(S) URL.
pub fn resolve_hf_endpoint(explicit: Option<&str>) -> Result<String, HfError> {
    let env_val = std::env::var("HF_ENDPOINT").ok();
    resolve_hf_endpoint_with(explicit, env_val.as_deref())
}

/// Testable seam for [`resolve_hf_endpoint`] with explicit `env_endpoint`.
///
/// # Errors
///
/// Returns [`HfError::InvalidInput`] if the resolved endpoint is not a valid HTTP(S) URL.
pub fn resolve_hf_endpoint_with(
    explicit: Option<&str>,
    env_endpoint: Option<&str>,
) -> Result<String, HfError> {
    let raw = explicit.or(env_endpoint).unwrap_or(DEFAULT_HF_ENDPOINT);
    let trimmed = raw.trim().trim_end_matches('/');
    validate_http_url(trimmed)?;
    Ok(trimmed.to_owned())
}

/// Builds the file-resolution base URL for a HuggingFace (or opt-in ModelScope) repository.
///
/// # Errors
///
/// Returns [`HfError::InvalidInput`] if the resulting URL is invalid.
pub fn resolve_repo_base_url(
    repo_id: &str,
    hf_endpoint: Option<&str>,
    modelscope: bool,
) -> Result<String, HfError> {
    validate_repo_id(repo_id)?;
    let url = if modelscope {
        format!("{MODELSCOPE_BASE_URL}/{repo_id}/resolve/master")
    } else {
        let endpoint = resolve_hf_endpoint(hf_endpoint)?;
        format!("{endpoint}/{repo_id}/resolve/main")
    };
    validate_http_url(&url)?;
    Ok(url)
}

/// Returns `true` if `url` points to `modelscope.cn` (where HF auth tokens must never be sent).
#[must_use]
pub fn is_modelscope_url(url: &str) -> bool {
    let Ok(uri) = url.parse::<Uri>() else {
        return false;
    };
    let host = uri.host().unwrap_or("").to_ascii_lowercase();
    host == "modelscope.cn" || host.ends_with(".modelscope.cn")
}

/// Resolves a local model directory or HuggingFace Hub cache snapshot directory (`"auto"`).
///
/// # Errors
///
/// Returns [`HfError::InvalidInput`] or [`HfError::MissingAsset`].
pub fn resolve_local_model_dir(local_dir: &str, repo_id: Option<&str>) -> Result<PathBuf, HfError> {
    let base = if local_dir == "auto" {
        let repo = repo_id
            .ok_or_else(|| HfError::InvalidInput("--local-dir auto requires --hf-repo".into()))?;
        validate_repo_id(repo)?;
        let hf_home = std::env::var_os("HF_HOME").map_or_else(
            || {
                let home =
                    std::env::var_os("HOME").map_or_else(|| PathBuf::from("."), PathBuf::from);
                home.join(".cache").join("huggingface")
            },
            PathBuf::from,
        );
        let hub_dir = std::env::var_os("HUGGINGFACE_HUB_CACHE")
            .map_or_else(|| hf_home.join("hub"), PathBuf::from);
        hub_dir.join(format!("models--{}", repo.replace('/', "--")))
    } else if let Some(rest) = local_dir.strip_prefix("~/") {
        let home = std::env::var_os("HOME").map_or_else(|| PathBuf::from("."), PathBuf::from);
        home.join(rest)
    } else {
        PathBuf::from(local_dir)
    };

    if !base.exists() {
        return Err(HfError::MissingAsset(format!(
            "local model directory does not exist: {}",
            base.display()
        )));
    }
    if base.join("config.json").is_file() {
        return Ok(base);
    }

    let snapshots_dir = base.join("snapshots");
    if snapshots_dir.is_dir() {
        let ref_main = base.join("refs").join("main");
        if ref_main.is_file() {
            if let Ok(rev) = fs::read_to_string(&ref_main) {
                let rev_trimmed = rev.trim();
                validate_safe_rel_path(rev_trimmed)?;
                let cand = snapshots_dir.join(rev_trimmed);
                if cand.join("config.json").is_file() {
                    return Ok(cand);
                }
            }
        }
        let mut snaps: Vec<(std::time::SystemTime, PathBuf)> = Vec::new();
        for entry in fs::read_dir(&snapshots_dir)? {
            let entry = entry?;
            let path = entry.path();
            if path.join("config.json").is_file() {
                let mtime = entry
                    .metadata()
                    .and_then(|m| m.modified())
                    .unwrap_or(std::time::SystemTime::UNIX_EPOCH);
                snaps.push((mtime, path));
            }
        }
        snaps.sort_by_key(|a| std::cmp::Reverse(a.0));
        if let Some((_, newest)) = snaps.into_iter().next() {
            return Ok(newest);
        }
    }

    Err(HfError::MissingAsset(format!(
        "no config.json found in {} (or its snapshots/)",
        base.display()
    )))
}

/// Blocking HTTP/HTTPS client for HuggingFace Hub range fetches and shard downloads.
#[derive(Clone)]
pub struct HfClient {
    agent: Agent,
    user_agent: String,
    auth_token: Option<String>,
    retries: usize,
}

impl HfClient {
    /// Creates a client honoring `HF_TOKEN` / `HUGGING_FACE_HUB_TOKEN` and system TLS roots.
    #[must_use]
    pub fn new(user_agent: impl Into<String>, timeout: Duration) -> Self {
        let token = std::env::var("HF_TOKEN")
            .ok()
            .filter(|s| !s.is_empty())
            .or_else(|| {
                std::env::var("HUGGING_FACE_HUB_TOKEN")
                    .ok()
                    .filter(|s| !s.is_empty())
            });
        Self::with_config(user_agent, timeout, token, 5)
    }

    /// Creates a client with explicit auth token and retry count (suitable for isolated tests).
    #[must_use]
    pub fn with_config(
        user_agent: impl Into<String>,
        timeout: Duration,
        auth_token: Option<String>,
        retries: usize,
    ) -> Self {
        let native_certs: Vec<Certificate<'static>> = rustls_native_certs::load_native_certs()
            .certs
            .into_iter()
            .map(|c| Certificate::from_der(c.as_ref()).to_owned())
            .collect();
        let _ = rustls::crypto::aws_lc_rs::default_provider().install_default();
        let tls = TlsConfig::builder()
            .provider(TlsProvider::Rustls)
            .root_certs(RootCerts::new_with_certs(&native_certs))
            .build();
        let config = Agent::config_builder()
            .timeout_global(Some(timeout))
            .tls_config(tls)
            .build();
        Self {
            agent: Agent::new_with_config(config),
            user_agent: user_agent.into(),
            auth_token,
            retries: retries.max(1),
        }
    }

    /// Fetches a URL (or inclusive `[start, end]` byte range) with retry/backoff and optional HF auth.
    ///
    /// Un-ranged fetches are capped at `64 MiB` to bound memory against untrusted endpoints.
    ///
    /// # Errors
    ///
    /// Returns [`HfError::InvalidInput`] for non-HTTP(S) URLs or [`HfError::Http`] on failure.
    pub fn http_get(&self, url: &str, byte_range: Option<(u64, u64)>) -> Result<Vec<u8>, HfError> {
        const MAX_HTTP_GET_BYTES: u64 = 64 * 1024 * 1024;
        validate_http_url(url)?;
        let expected_len = byte_range.map(|(lo, hi)| hi.saturating_sub(lo).saturating_add(1));
        let read_limit = expected_len.unwrap_or(MAX_HTTP_GET_BYTES);
        let mut last_err = String::new();

        for attempt in 1..=self.retries {
            let mut req = self.agent.get(url).header("User-Agent", &self.user_agent);
            if let Some(ref token) = self.auth_token {
                if !is_modelscope_url(url) {
                    req = req.header("Authorization", &format!("Bearer {token}"));
                }
            }
            if let Some((lo, hi)) = byte_range {
                req = req.header("Range", &format!("bytes={lo}-{hi}"));
            }

            match req.call() {
                Ok(mut resp) => {
                    let mut buf = Vec::new();
                    match resp
                        .body_mut()
                        .as_reader()
                        .take(read_limit.saturating_add(1))
                        .read_to_end(&mut buf)
                    {
                        Ok(_) => {
                            if let Some(exp) = expected_len {
                                if (buf.len() as u64) == exp {
                                    return Ok(buf);
                                }
                                last_err = format!(
                                    "Range read length mismatch from {url}: got {}B, expected {exp}B",
                                    buf.len()
                                );
                            } else if (buf.len() as u64) > MAX_HTTP_GET_BYTES {
                                return Err(HfError::Http(format!(
                                    "HTTP response from {url} exceeded {} MiB limit",
                                    MAX_HTTP_GET_BYTES / (1024 * 1024)
                                )));
                            } else {
                                return Ok(buf);
                            }
                        }
                        Err(e) => {
                            last_err = format!("body read failed for {url}: {e}");
                        }
                    }
                }
                Err(e) => {
                    last_err = format!("HTTP request failed for {url}: {e}");
                }
            }

            if attempt < self.retries {
                let backoff = Duration::from_secs((2 * attempt as u64).min(10));
                std::thread::sleep(backoff);
            }
        }

        Err(HfError::Http(format!(
            "HTTP fetch failed after {} attempts for {url}: {last_err}",
            self.retries
        )))
    }

    /// Streams a remote file directly to `dst` (resuming via HTTP `Range` when `resume` is true).
    ///
    /// Note: writes directly to `dst` rather than staging a `.part` file; use [`Self::download_repo`]
    /// for atomic `.part` -> rename staging.
    ///
    /// # Errors
    ///
    /// Returns [`HfError::InvalidInput`], [`HfError::Http`], or [`HfError::Io`].
    pub fn download_file(
        &self,
        url: &str,
        dst: impl AsRef<Path>,
        resume: bool,
    ) -> Result<u64, HfError> {
        validate_http_url(url)?;
        let dst = dst.as_ref();
        if let Some(parent) = dst.parent().filter(|p| !p.as_os_str().is_empty()) {
            fs::create_dir_all(parent)?;
        }

        let mut last_err = String::new();
        for attempt in 1..=self.retries {
            let existing = if resume && dst.is_file() {
                fs::metadata(dst).map_or(0, |m| m.len())
            } else {
                0
            };

            let mut req = self.agent.get(url).header("User-Agent", &self.user_agent);
            if let Some(ref token) = self.auth_token {
                if !is_modelscope_url(url) {
                    req = req.header("Authorization", &format!("Bearer {token}"));
                }
            }
            if resume && existing > 0 {
                req = req.header("Range", &format!("bytes={existing}-"));
            }

            match req.call() {
                Ok(mut resp) => {
                    let status = resp.status().as_u16();
                    let mut out = if resume && existing > 0 && status == 206 {
                        OpenOptions::new().append(true).open(dst)?
                    } else {
                        File::create(dst)?
                    };
                    let mut reader = resp.body_mut().as_reader();
                    let mut chunk = vec![0u8; 4 * 1024 * 1024];
                    let mut ok = true;
                    loop {
                        match reader.read(&mut chunk) {
                            Ok(0) => break,
                            Ok(n) => {
                                out.write_all(&chunk[..n])?;
                            }
                            Err(e) => {
                                last_err = format!("stream read error for {url}: {e}");
                                ok = false;
                                break;
                            }
                        }
                    }
                    if ok {
                        out.flush()?;
                        return Ok(fs::metadata(dst)?.len());
                    }
                }
                Err(e) => {
                    last_err = format!("download failed for {url}: {e}");
                }
            }

            if attempt < self.retries {
                let backoff = Duration::from_secs((2 * attempt as u64).min(15));
                std::thread::sleep(backoff);
            }
        }

        Err(HfError::Http(format!(
            "download failed after {} attempts for {url}: {last_err}",
            self.retries
        )))
    }

    /// Lists all files in a HuggingFace (or opt-in ModelScope) model repository, rejecting any
    /// unsafe path traversal entries returned by the server.
    ///
    /// # Errors
    ///
    /// Returns [`HfError::InvalidInput`], [`HfError::Http`], or [`HfError::Json`].
    pub fn list_repo_files(
        &self,
        repo_id: &str,
        hf_endpoint: Option<&str>,
        modelscope: bool,
    ) -> Result<Vec<RepoFileEntry>, HfError> {
        validate_repo_id(repo_id)?;
        let api_url = if modelscope {
            format!("{MODELSCOPE_API_BASE_URL}/{repo_id}/repo/files?Recursive=True")
        } else {
            let endpoint = resolve_hf_endpoint(hf_endpoint)?;
            format!("{endpoint}/api/models/{repo_id}?blobs=true")
        };
        let body = self.http_get(&api_url, None)?;
        let json: Value = serde_json::from_slice(&body)?;
        let mut entries = if modelscope {
            parse_modelscope_repo_files(&json)?
        } else {
            parse_hf_repo_files(&json)?
        };
        entries.sort_by(|a, b| a.rfilename.cmp(&b.rfilename));
        Ok(entries)
    }

    /// Downloads matching model artifacts from a HuggingFace (or opt-in ModelScope) repository
    /// into `dest_dir` using atomic `.tmp` writes and optional skip-if-existing checks.
    ///
    /// # Errors
    ///
    /// Returns [`HfError::InvalidInput`], [`HfError::Http`], [`HfError::Json`],
    /// [`HfError::MissingAsset`], or [`HfError::Io`].
    pub fn download_repo(
        &self,
        repo_id: &str,
        dest_dir: impl AsRef<Path>,
        opts: &RepoDownloadOptions,
    ) -> Result<RepoDownloadReport, HfError> {
        validate_repo_id(repo_id)?;
        let dest_dir = dest_dir.as_ref().to_path_buf();
        let all_files =
            self.list_repo_files(repo_id, opts.hf_endpoint.as_deref(), opts.modelscope)?;

        let matched: Vec<RepoFileEntry> = all_files
            .into_iter()
            .filter(|e| matches_include_patterns(&e.rfilename, &opts.include_patterns))
            .collect();
        if matched.is_empty() {
            return Err(HfError::MissingAsset(format!(
                "no matching model files found in repository {repo_id:?}"
            )));
        }

        fs::create_dir_all(&dest_dir)?;
        let base_url =
            resolve_repo_base_url(repo_id, opts.hf_endpoint.as_deref(), opts.modelscope)?;
        let total_files = matched.len();

        let mut files_downloaded = Vec::new();
        let mut files_skipped = Vec::new();
        let mut total_bytes = 0u64;

        for (idx, entry) in matched.into_iter().enumerate() {
            validate_safe_rel_path(&entry.rfilename)?;
            let dst = dest_dir.join(&entry.rfilename);

            if opts.skip_existing && dst.is_file() {
                let local_len = fs::metadata(&dst)?.len();
                let size_matches = match entry.size {
                    Some(expected) => local_len == expected,
                    None => local_len > 0,
                };
                if size_matches {
                    total_bytes = total_bytes.saturating_add(local_len);
                    files_skipped.push(entry.rfilename.clone());
                    if let Some(ref cb) = opts.progress_cb {
                        cb(&RepoDownloadProgress {
                            file_index: idx + 1,
                            total_files,
                            filename: entry.rfilename,
                            skipped: true,
                            bytes: local_len,
                        });
                    }
                    continue;
                }
            }

            let file_url = format!("{base_url}/{}", entry.rfilename);
            let bytes = self.download_file_atomic(&file_url, &dst)?;
            total_bytes = total_bytes.saturating_add(bytes);
            files_downloaded.push(entry.rfilename.clone());
            if let Some(ref cb) = opts.progress_cb {
                cb(&RepoDownloadProgress {
                    file_index: idx + 1,
                    total_files,
                    filename: entry.rfilename,
                    skipped: false,
                    bytes,
                });
            }
        }

        Ok(RepoDownloadReport {
            repo_id: repo_id.to_owned(),
            dest_dir,
            files_downloaded,
            files_skipped,
            total_bytes,
        })
    }

    /// Downloads `url` into a sibling temporary file and atomically persists it to `dst`.
    fn download_file_atomic(&self, url: &str, dst: &Path) -> Result<u64, HfError> {
        if dst.file_name().is_none() {
            return Err(HfError::InvalidInput(format!(
                "destination path has no filename: {}",
                dst.display()
            )));
        }
        let parent = dst
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        fs::create_dir_all(parent)?;
        let tmp = tempfile::Builder::new()
            .prefix(".xedeek-dl-")
            .suffix(".tmp")
            .tempfile_in(parent)?;
        let bytes = self.download_file(url, tmp.path(), false)?;
        tmp.persist(dst).map_err(|err| HfError::Io(err.error))?;
        Ok(bytes)
    }
}

/// Validates a Hub repository ID (`"org/model"` or `"model"`) against path traversal or URL injection.
fn validate_repo_id(repo_id: &str) -> Result<(), HfError> {
    let trimmed = repo_id.trim();
    if trimmed.is_empty()
        || trimmed != repo_id
        || trimmed.starts_with('/')
        || trimmed.ends_with('/')
        || trimmed.contains("..")
        || trimmed.contains('\\')
        || trimmed.contains('?')
        || trimmed.contains('#')
        || trimmed.contains('\0')
    {
        return Err(HfError::InvalidInput(format!(
            "invalid repository identifier: {repo_id:?}"
        )));
    }
    Ok(())
}

pub use crate::safetensors::validate_safe_rel_path;

fn parse_hf_repo_files(json: &Value) -> Result<Vec<RepoFileEntry>, HfError> {
    let siblings = json
        .get("siblings")
        .and_then(Value::as_array)
        .ok_or_else(|| {
            HfError::InvalidInput("HuggingFace model API response missing siblings array".into())
        })?;
    let mut out = Vec::with_capacity(siblings.len());
    for item in siblings {
        let Some(rfilename) = item.get("rfilename").and_then(Value::as_str) else {
            continue;
        };
        validate_safe_rel_path(rfilename)?;
        let size = item
            .get("lfs")
            .and_then(|l| l.get("size"))
            .and_then(Value::as_u64)
            .or_else(|| item.get("size").and_then(Value::as_u64));
        out.push(RepoFileEntry {
            rfilename: rfilename.to_owned(),
            size,
        });
    }
    Ok(out)
}

fn parse_modelscope_repo_files(json: &Value) -> Result<Vec<RepoFileEntry>, HfError> {
    let files = json
        .get("Data")
        .and_then(|d| d.get("Files"))
        .and_then(Value::as_array)
        .ok_or_else(|| {
            HfError::InvalidInput("ModelScope API response missing Data.Files array".into())
        })?;
    let mut out = Vec::with_capacity(files.len());
    for item in files {
        let kind = item.get("Type").and_then(Value::as_str).unwrap_or("blob");
        if kind != "blob" {
            continue;
        }
        let Some(rfilename) = item
            .get("Path")
            .or_else(|| item.get("Name"))
            .and_then(Value::as_str)
        else {
            continue;
        };
        validate_safe_rel_path(rfilename)?;
        let size = item.get("Size").and_then(Value::as_u64);
        out.push(RepoFileEntry {
            rfilename: rfilename.to_owned(),
            size,
        });
    }
    Ok(out)
}

fn matches_include_patterns(rfilename: &str, patterns: &[String]) -> bool {
    if patterns.is_empty() {
        DEFAULT_REPO_INCLUDE_PATTERNS
            .iter()
            .any(|pat| glob_match(pat, rfilename))
    } else {
        patterns.iter().any(|pat| glob_match(pat, rfilename))
    }
}

/// Matches a simple `*`/`?` glob against `text` (matching `/` as ordinary characters only when
/// explicitly present in `pattern` or matched by `*` for root-level files).
fn glob_match(pattern: &str, text: &str) -> bool {
    let p = pattern.as_bytes();
    let t = text.as_bytes();
    let (mut pi, mut ti) = (0usize, 0usize);
    let mut star_pi: Option<usize> = None;
    let mut star_ti = 0usize;

    while ti < t.len() {
        if pi < p.len() && (p[pi] == b'?' || p[pi] == t[ti]) {
            pi += 1;
            ti += 1;
        } else if pi < p.len() && p[pi] == b'*' {
            star_pi = Some(pi);
            pi += 1;
            star_ti = ti;
        } else if let Some(sp) = star_pi {
            pi = sp + 1;
            star_ti += 1;
            ti = star_ti;
        } else {
            return false;
        }
    }
    while pi < p.len() && p[pi] == b'*' {
        pi += 1;
    }
    pi == p.len()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resolve_repo_base_url_rejects_traversal_and_url_injection() {
        assert!(matches!(
            resolve_repo_base_url("../evil/repo", None, false),
            Err(HfError::InvalidInput(_))
        ));
        assert!(matches!(
            resolve_repo_base_url("org/repo?foo=1", None, false),
            Err(HfError::InvalidInput(_))
        ));
        assert!(resolve_repo_base_url("Qwen/Qwen3-30B-A3B", None, false).is_ok());
    }

    #[test]
    fn resolve_local_model_dir_rejects_invalid_repo_and_refs_main_traversal() {
        assert!(matches!(
            resolve_local_model_dir("auto", Some("../escape")),
            Err(HfError::InvalidInput(_))
        ));

        let tmp = tempfile::tempdir().expect("tempdir");
        let base = tmp.path().join("repo");
        fs::create_dir_all(base.join("snapshots")).expect("mkdir snapshots");
        fs::create_dir_all(base.join("refs")).expect("mkdir refs");
        fs::write(base.join("refs").join("main"), "../../outside\n").expect("write refs/main");
        let err = resolve_local_model_dir(&base.to_string_lossy(), None)
            .expect_err("must reject traversal in refs/main");
        assert!(matches!(err, HfError::InvalidInput(_)));
    }
}
