//! HuggingFace Hub and opt-in ModelScope HTTP downloader and standard HF Hub cache writer.
//!
//! Defaults to official `https://huggingface.co`, honors `HF_ENDPOINT`, `HF_TOKEN`, and
//! `HUGGING_FACE_HUB_TOKEN`, validates that all URLs use `http://` or `https://`, and writes
//! standard HuggingFace Hub cache layouts (`blobs/`, `refs/`, `snapshots/`) with HTTP Range
//! resume and atomic `.incomplete -> rename` commits.

use std::fmt;
use std::fs::{self, File, OpenOptions};
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use serde::Serialize;
use serde_json::Value;
use sha2::{Digest, Sha256};
use ureq::http::Uri;
use ureq::tls::{Certificate, RootCerts, TlsConfig, TlsProvider};
use ureq::Agent;

use crate::hf_cache::glob_match;
pub use crate::hf_cache::{
    discover_cached_hf_model, hf_repo_cache_dir, is_complete_safetensors_snapshot,
    link_snapshot_file, read_hf_ref, relative_blob_target, resolve_cached_snapshot_dir,
    sanitize_blob_id, sanitize_commit_hash, select_companion_external_ple_file,
    select_gguf_repo_files, sha256_file, validate_repo_id, write_hf_ref, CachedHfModel,
    RepoFileEntry, DEFAULT_HF_REVISION,
};
pub use crate::safetensors::validate_safe_rel_path;
use crate::HfError;

/// Default official HuggingFace Hub base endpoint.
pub const DEFAULT_HF_ENDPOINT: &str = "https://huggingface.co";
/// Opt-in ModelScope mirror base URL.
pub const MODELSCOPE_BASE_URL: &str = "https://modelscope.cn/models";
/// Opt-in ModelScope API base URL for repository file listings.
pub const MODELSCOPE_API_BASE_URL: &str = "https://modelscope.cn/api/v1/models";

/// Default model artifact filename patterns downloaded by [`HfClient::download_repo`] and
/// [`HfClient::download_repo_to_hf_cache`] when [`RepoDownloadOptions::include_patterns`] is empty.
pub const DEFAULT_REPO_INCLUDE_PATTERNS: &[&str] = &[
    "config.json",
    "params.json",
    "configuration.json",
    "generation_config.json",
    "processor_config.json",
    "chat_template.jinja",
    "tokenizer.json",
    "tekken.json",
    "tokenizer_config.json",
    "tokenizer-compat/tokenizer.json",
    "tokenizer-compat/chat_template.jinja",
    "special_tokens_map.json",
    "vocab.json",
    "merges.txt",
    "*.safetensors",
    "model.safetensors.index.json",
    "consolidated.safetensors.index.json",
    "encoding_*.py",
    "LICENSE*",
    "NOTICE*",
    "README.md",
    "README-tokenizer.md",
];

/// Single file entry returned by HuggingFace Hub `/api/models/<repo>?blobs=true`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct HfRepoFile {
    /// Repository-relative POSIX path (validated against traversal).
    pub rfilename: String,
    /// Known remote byte size (LFS size when available), if reported by the Hub API.
    pub size: Option<u64>,
    /// Content blob identifier (`lfs.sha256` for LFS files, else Git `blobId`) when reported.
    pub blob_id: Option<String>,
    /// `true` when [`Self::blob_id`] is an LFS SHA-256 hex digest.
    pub is_lfs_sha256: bool,
}

/// Parsed HuggingFace Hub repository manifest (`sha` commit hash + file descriptors).
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct HfRepoManifest {
    /// Resolved repository commit hash (`sha` field from Hub API), if present.
    pub commit_sha: Option<String>,
    /// Sorted file entries in the repository.
    pub files: Vec<HfRepoFile>,
}

impl HfRepoManifest {
    /// Converts all entries into lightweight [`RepoFileEntry`] values.
    #[must_use]
    pub fn to_repo_file_entries(&self) -> Vec<RepoFileEntry> {
        self.files
            .iter()
            .map(|f| RepoFileEntry {
                rfilename: f.rfilename.clone(),
                size: f.size,
            })
            .collect()
    }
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

/// Callback invoked after each file is skipped or downloaded by [`HfClient::download_repo`]
/// or [`HfClient::download_repo_to_hf_cache`].
pub type RepoProgressCallback = Arc<dyn Fn(&RepoDownloadProgress) + Send + Sync>;

/// Options controlling [`HfClient::download_repo`] and [`HfClient::download_repo_to_hf_cache`].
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

/// Summary returned by [`HfClient::download_repo`] and [`HfClient::download_repo_to_hf_cache`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct RepoDownloadReport {
    /// Source repository identifier (e.g. `"Qwen/Qwen3-30B-A3B"`).
    pub repo_id: String,
    /// Local destination directory (flat directory or HF Hub `snapshots/<commit>` directory).
    pub dest_dir: PathBuf,
    /// Repository-relative filenames freshly downloaded into `dest_dir`.
    pub files_downloaded: Vec<String>,
    /// Repository-relative filenames skipped because they already existed locally.
    pub files_skipped: Vec<String>,
    /// Total bytes across all downloaded and skipped files.
    pub total_bytes: u64,
}

/// Validates that `url` uses `http://` or `https://` with a non-empty host.
pub fn validate_http_url(url: &str) -> Result<&str, HfError> {
    let invalid = || {
        HfError::InvalidInput(format!(
            "unsupported or invalid URL (expected http/https): {url:?}"
        ))
    };
    let uri: Uri = url.parse().map_err(|_| invalid())?;
    let scheme = uri.scheme_str().unwrap_or("");
    let has_host = uri.host().is_some_and(|h| !h.is_empty());
    if !matches!(scheme, "http" | "https") || !has_host {
        return Err(invalid());
    }
    Ok(url)
}

/// Resolves the HuggingFace Hub endpoint using an explicit override or `HF_ENDPOINT`,
/// defaulting to [`DEFAULT_HF_ENDPOINT`].
pub fn resolve_hf_endpoint(explicit: Option<&str>) -> Result<String, HfError> {
    let env_val = std::env::var("HF_ENDPOINT").ok();
    resolve_hf_endpoint_with(explicit, env_val.as_deref())
}

/// Testable seam for [`resolve_hf_endpoint`] with explicit `env_endpoint`.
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

/// Builds a `ureq` Rustls [`TlsConfig`] backed by the host OS native root certificates.
#[must_use]
pub fn build_native_tls_config() -> TlsConfig {
    let native_certs: Vec<Certificate<'static>> = rustls_native_certs::load_native_certs()
        .certs
        .into_iter()
        .map(|c| Certificate::from_der(c.as_ref()).to_owned())
        .collect();
    let _ = rustls::crypto::aws_lc_rs::default_provider().install_default();
    TlsConfig::builder()
        .provider(TlsProvider::Rustls)
        .root_certs(RootCerts::new_with_certs(&native_certs))
        .build()
}

struct BlobDownloadOutcome {
    blob_id: String,
    bytes: u64,
    repo_commit: Option<String>,
}

/// Blocking HTTP/HTTPS client for HuggingFace Hub shard downloads.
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
        let token = ["HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"]
            .into_iter()
            .find_map(|k| std::env::var(k).ok().filter(|s| !s.is_empty()));
        Self::with_config(user_agent, timeout, token, 5)
    }

    fn build_get(&self, url: &str) -> ureq::RequestBuilder<ureq::typestate::WithoutBody> {
        let mut req = self.agent.get(url).header("User-Agent", &self.user_agent);
        if let Some(ref token) = self.auth_token {
            if !is_modelscope_url(url) {
                req = req.header("Authorization", &format!("Bearer {token}"));
            }
        }
        req
    }

    /// Creates a client with explicit auth token and retry count (suitable for isolated tests).
    #[must_use]
    pub fn with_config(
        user_agent: impl Into<String>,
        timeout: Duration,
        auth_token: Option<String>,
        retries: usize,
    ) -> Self {
        let config = Agent::config_builder()
            .timeout_global(Some(timeout))
            .tls_config(build_native_tls_config())
            .build();
        Self {
            agent: Agent::new_with_config(config),
            user_agent: user_agent.into(),
            auth_token,
            retries: retries.max(1),
        }
    }

    fn retry_get<T>(
        &self,
        url: &str,
        max_backoff_secs: u64,
        label: &str,
        mut on_body: impl FnMut(&mut ureq::Body) -> Result<T, HfError>,
    ) -> Result<T, HfError> {
        validate_http_url(url)?;
        let mut last_err = String::new();
        for attempt in 1..=self.retries {
            match self.build_get(url).call() {
                Ok(mut resp) => match on_body(resp.body_mut()) {
                    Ok(v) => return Ok(v),
                    Err(HfError::Http(msg)) if msg.contains("exceeded") => {
                        return Err(HfError::Http(msg));
                    }
                    Err(e) => last_err = e.to_string(),
                },
                Err(e) => last_err = format!("{label} failed for {url}: {e}"),
            }
            if attempt < self.retries {
                std::thread::sleep(Duration::from_secs(
                    (2 * attempt as u64).min(max_backoff_secs),
                ));
            }
        }
        Err(HfError::Http(format!(
            "{label} failed after {} attempts for {url}: {last_err}",
            self.retries
        )))
    }

    /// Fetches a URL with retry/backoff and optional HF auth (capped at `64 MiB`).
    pub fn http_get(&self, url: &str) -> Result<Vec<u8>, HfError> {
        const MAX_HTTP_GET_BYTES: u64 = 64 * 1024 * 1024;
        self.retry_get(url, 10, "HTTP fetch", |body| {
            let mut buf = Vec::new();
            body.as_reader()
                .take(MAX_HTTP_GET_BYTES.saturating_add(1))
                .read_to_end(&mut buf)?;
            if buf.len() as u64 > MAX_HTTP_GET_BYTES {
                return Err(HfError::Http(format!(
                    "HTTP response from {url} exceeded {} MiB limit",
                    MAX_HTTP_GET_BYTES / (1024 * 1024)
                )));
            }
            Ok(buf)
        })
    }

    /// Streams a remote file directly to `dst`.
    pub fn download_file(&self, url: &str, dst: impl AsRef<Path>) -> Result<u64, HfError> {
        let dst = dst.as_ref();
        if let Some(parent) = dst.parent().filter(|p| !p.as_os_str().is_empty()) {
            fs::create_dir_all(parent)?;
        }
        self.retry_get(url, 15, "download", |body| {
            let mut out = std::io::BufWriter::with_capacity(256 * 1024, File::create(dst)?);
            let bytes = std::io::copy(&mut body.as_reader(), &mut out)?;
            out.flush()?;
            Ok(bytes)
        })
    }

    /// Fetches the HuggingFace Hub repository manifest (`sha` commit hash and file/blob entries).
    pub fn fetch_hf_repo_manifest(
        &self,
        repo_id: &str,
        hf_endpoint: Option<&str>,
    ) -> Result<HfRepoManifest, HfError> {
        validate_repo_id(repo_id)?;
        let endpoint = resolve_hf_endpoint(hf_endpoint)?;
        let api_url = format!("{endpoint}/api/models/{repo_id}?blobs=true");
        let body = self.http_get(&api_url)?;
        let json: Value = serde_json::from_slice(&body)?;
        parse_hf_repo_manifest(&json)
    }

    /// Lists all files in a HuggingFace (or opt-in ModelScope) model repository, rejecting path traversal.
    pub fn list_repo_files(
        &self,
        repo_id: &str,
        hf_endpoint: Option<&str>,
        modelscope: bool,
    ) -> Result<Vec<RepoFileEntry>, HfError> {
        validate_repo_id(repo_id)?;
        if !modelscope {
            return Ok(self
                .fetch_hf_repo_manifest(repo_id, hf_endpoint)?
                .to_repo_file_entries());
        }
        let api_url = format!("{MODELSCOPE_API_BASE_URL}/{repo_id}/repo/files?Recursive=True");
        let body = self.http_get(&api_url)?;
        let json: Value = serde_json::from_slice(&body)?;
        let mut entries = parse_modelscope_repo_files(&json)?;
        entries.sort_by(|a, b| a.rfilename.cmp(&b.rfilename));
        Ok(entries)
    }

    /// Downloads matching model artifacts into a flat `dest_dir` using atomic `.tmp` writes
    /// (used for opt-in ModelScope pulls and explicit flat-directory downloads).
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
            let skipped_bytes = if opts.skip_existing && dst.is_file() {
                let len = fs::metadata(&dst)?.len();
                let ok = entry.size.map_or(len > 0, |exp| len == exp);
                ok.then_some(len)
            } else {
                None
            };
            let (skipped, bytes) = if let Some(len) = skipped_bytes {
                files_skipped.push(entry.rfilename.clone());
                (true, len)
            } else {
                let bytes =
                    self.download_file_atomic(&format!("{base_url}/{}", entry.rfilename), &dst)?;
                files_downloaded.push(entry.rfilename.clone());
                (false, bytes)
            };
            total_bytes = total_bytes.saturating_add(bytes);
            emit_progress(
                opts.progress_cb.as_ref(),
                idx + 1,
                total_files,
                entry.rfilename,
                skipped,
                bytes,
            );
        }

        Ok(RepoDownloadReport {
            repo_id: repo_id.to_owned(),
            dest_dir,
            files_downloaded,
            files_skipped,
            total_bytes,
        })
    }

    /// Downloads matching HuggingFace model files into the standard HF Hub cache layout:
    /// `<cache_root>/models--<org>--<repo>/{blobs,refs,snapshots}/`, preserving HTTP Range
    /// resume via `.incomplete -> rename` and returning `dest_dir = snapshots/<commit_hash>`.
    pub fn download_repo_to_hf_cache(
        &self,
        repo_id: &str,
        revision: &str,
        cache_root: impl AsRef<Path>,
        opts: &RepoDownloadOptions,
    ) -> Result<RepoDownloadReport, HfError> {
        validate_repo_id(repo_id)?;
        validate_safe_rel_path(revision)?;
        let manifest = self.fetch_hf_repo_manifest(repo_id, opts.hf_endpoint.as_deref())?;
        let matched: Vec<HfRepoFile> = manifest
            .files
            .iter()
            .filter(|e| matches_include_patterns(&e.rfilename, &opts.include_patterns))
            .cloned()
            .collect();
        if matched.is_empty() {
            return Err(HfError::MissingAsset(format!(
                "no matching model files found in repository {repo_id:?}"
            )));
        }

        let repo_dir = hf_repo_cache_dir(cache_root.as_ref(), repo_id)?;
        let blobs_dir = repo_dir.join("blobs");
        fs::create_dir_all(&blobs_dir)?;
        fs::create_dir_all(repo_dir.join("refs"))?;
        fs::create_dir_all(repo_dir.join("snapshots"))?;

        let endpoint = resolve_hf_endpoint(opts.hf_endpoint.as_deref())?;
        let base_url = format!("{endpoint}/{repo_id}/resolve/{revision}");
        validate_http_url(&base_url)?;

        let fallback_commit = deterministic_commit_hash(repo_id, revision, &manifest.files);
        let mut resolved_commit = manifest.commit_sha.clone();
        let existing_ref_commit = read_hf_ref(&repo_dir, revision)?;

        let total_files = matched.len();
        let mut files_downloaded = Vec::new();
        let mut files_skipped = Vec::new();
        let mut total_bytes = 0u64;
        let mut pending_links: Vec<(String, String)> = Vec::with_capacity(total_files);

        for (idx, entry) in matched.into_iter().enumerate() {
            validate_safe_rel_path(&entry.rfilename)?;
            let reusable = if opts.skip_existing {
                find_reusable_cached_blob(
                    &repo_dir,
                    &entry,
                    resolved_commit
                        .as_deref()
                        .or(existing_ref_commit.as_deref())
                        .or(Some(fallback_commit.as_str())),
                )?
            } else {
                None
            };

            let (skipped, bytes, blob_id) = if let Some((blob_id, len)) = reusable {
                files_skipped.push(entry.rfilename.clone());
                (true, len, blob_id)
            } else {
                let url = format!("{base_url}/{}", entry.rfilename);
                let out = self.download_blob_with_resume(
                    &url,
                    &blobs_dir,
                    repo_id,
                    revision,
                    &entry,
                    !opts.skip_existing,
                )?;
                if resolved_commit.is_none() {
                    resolved_commit = out.repo_commit;
                }
                files_downloaded.push(entry.rfilename.clone());
                (false, out.bytes, out.blob_id)
            };

            total_bytes = total_bytes.saturating_add(bytes);
            if let Some(ref commit) = resolved_commit {
                flush_pending_links(&repo_dir, commit, &mut pending_links)?;
                link_snapshot_file(&repo_dir, commit, &entry.rfilename, &blob_id)?;
            } else {
                pending_links.push((entry.rfilename.clone(), blob_id));
            }
            emit_progress(
                opts.progress_cb.as_ref(),
                idx + 1,
                total_files,
                entry.rfilename,
                skipped,
                bytes,
            );
        }

        let commit = resolved_commit
            .or(existing_ref_commit)
            .unwrap_or(fallback_commit);
        flush_pending_links(&repo_dir, &commit, &mut pending_links)?;
        write_hf_ref(&repo_dir, revision, &commit)?;

        Ok(RepoDownloadReport {
            repo_id: repo_id.to_owned(),
            dest_dir: repo_dir.join("snapshots").join(commit),
            files_downloaded,
            files_skipped,
            total_bytes,
        })
    }

    fn download_blob_with_resume(
        &self,
        url: &str,
        blobs_dir: &Path,
        repo_id: &str,
        revision: &str,
        entry: &HfRepoFile,
        force: bool,
    ) -> Result<BlobDownloadOutcome, HfError> {
        validate_http_url(url)?;
        let pending_id = entry
            .blob_id
            .clone()
            .unwrap_or_else(|| pending_incomplete_key(repo_id, revision, &entry.rfilename));
        let incomplete_path = blobs_dir.join(format!("{pending_id}.incomplete"));
        if force {
            let _ = fs::remove_file(&incomplete_path);
        }

        let mut last_err = String::new();
        let mut header_etag: Option<String> = None;
        let mut header_commit: Option<String> = None;

        for attempt in 1..=self.retries {
            let mut offset = fs::metadata(&incomplete_path).map_or(0u64, |m| m.len());
            if let Some(exp) = entry.size {
                if offset > exp {
                    let _ = fs::remove_file(&incomplete_path);
                    offset = 0;
                } else if offset == exp && offset > 0 {
                    if !entry.is_lfs_sha256
                        || entry.blob_id.as_deref() == sha256_file(&incomplete_path).ok().as_deref()
                    {
                        return finalize_blob(
                            &incomplete_path,
                            blobs_dir,
                            entry.blob_id.clone().or(header_etag),
                            header_commit,
                            offset,
                        );
                    }
                    let _ = fs::remove_file(&incomplete_path);
                    offset = 0;
                }
            }

            let mut req = self.build_get(url);
            if offset > 0 {
                req = req.header("Range", &format!("bytes={offset}-"));
            }

            match req.call() {
                Ok(mut resp) => {
                    let status = resp.status().as_u16();
                    let resp_etag = extract_header_blob_id(resp.headers());
                    let resp_commit = extract_header_commit(resp.headers());
                    if header_etag.is_none() {
                        header_etag = resp_etag;
                    }
                    if header_commit.is_none() {
                        header_commit = resp_commit;
                    }
                    let append = status == 206
                        && offset > 0
                        && content_range_matches_offset(resp.headers(), offset);
                    match write_response_to_incomplete(&incomplete_path, resp.body_mut(), append) {
                        Ok(written) => {
                            let final_len = if append { offset + written } else { written };
                            if entry.size.is_some_and(|exp| final_len != exp) {
                                last_err = format!(
                                    "truncated transfer for {url}: got {final_len} B, expected {:?} B",
                                    entry.size
                                );
                            } else {
                                return finalize_blob(
                                    &incomplete_path,
                                    blobs_dir,
                                    entry.blob_id.clone().or(header_etag),
                                    header_commit,
                                    final_len,
                                );
                            }
                        }
                        Err(e) => last_err = e.to_string(),
                    }
                }
                Err(ureq::Error::StatusCode(416)) => {
                    if offset > 0 && entry.size.is_none_or(|exp| exp == offset) {
                        return finalize_blob(
                            &incomplete_path,
                            blobs_dir,
                            entry.blob_id.clone().or(header_etag),
                            header_commit,
                            offset,
                        );
                    }
                    let _ = fs::remove_file(&incomplete_path);
                    last_err = format!("HTTP 416 Range Not Satisfiable for {url}; restarting");
                }
                Err(e) => last_err = format!("download failed for {url}: {e}"),
            }

            if attempt < self.retries {
                std::thread::sleep(Duration::from_secs((2 * attempt as u64).min(15)));
            }
        }

        Err(HfError::Http(format!(
            "download failed after {} attempts for {url}: {last_err}",
            self.retries
        )))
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
        let tmp = xedeek_core::AtomicTempFile::new_in(parent, ".xedeek-dl-", ".tmp")?;
        let bytes = self.download_file(url, tmp.path())?;
        tmp.persist(dst)?;
        Ok(bytes)
    }
}

fn emit_progress(
    cb: Option<&RepoProgressCallback>,
    file_index: usize,
    total_files: usize,
    filename: String,
    skipped: bool,
    bytes: u64,
) {
    if let Some(callback) = cb {
        callback(&RepoDownloadProgress {
            file_index,
            total_files,
            filename,
            skipped,
            bytes,
        });
    }
}

fn flush_pending_links(
    repo_dir: &Path,
    commit: &str,
    pending: &mut Vec<(String, String)>,
) -> Result<(), HfError> {
    for (rfilename, blob_id) in pending.drain(..) {
        link_snapshot_file(repo_dir, commit, &rfilename, &blob_id)?;
    }
    Ok(())
}

fn find_reusable_cached_blob(
    repo_dir: &Path,
    entry: &HfRepoFile,
    candidate_commit: Option<&str>,
) -> Result<Option<(String, u64)>, HfError> {
    let blobs_dir = repo_dir.join("blobs");
    if let Some(ref blob_id) = entry.blob_id {
        let blob_path = blobs_dir.join(blob_id);
        if blob_path.is_file() {
            let len = fs::metadata(&blob_path)?.len();
            if entry.size.map_or(len > 0, |exp| len == exp) {
                return Ok(Some((blob_id.clone(), len)));
            }
        }
        return Ok(None);
    }
    let Some(commit) = candidate_commit else {
        return Ok(None);
    };
    let snap_file = repo_dir
        .join("snapshots")
        .join(commit)
        .join(&entry.rfilename);
    if !snap_file.is_file() {
        return Ok(None);
    }
    let len = fs::metadata(&snap_file)?.len();
    if !entry.size.map_or(len > 0, |exp| len == exp) {
        return Ok(None);
    }
    if let Ok(canon_blob) = fs::canonicalize(&snap_file) {
        if let Ok(canon_blobs_dir) = fs::canonicalize(&blobs_dir) {
            if canon_blob.parent() == Some(canon_blobs_dir.as_path()) {
                if let Some(id) = canon_blob
                    .file_name()
                    .and_then(|s| s.to_str())
                    .and_then(sanitize_blob_id)
                {
                    return Ok(Some((id, len)));
                }
            }
        }
    }
    Ok(None)
}

fn write_response_to_incomplete(
    incomplete_path: &Path,
    body: &mut ureq::Body,
    append: bool,
) -> Result<u64, HfError> {
    let file = if append {
        OpenOptions::new()
            .create(true)
            .append(true)
            .open(incomplete_path)?
    } else {
        File::create(incomplete_path)?
    };
    let mut out = std::io::BufWriter::with_capacity(256 * 1024, file);
    let written = std::io::copy(&mut body.as_reader(), &mut out)?;
    out.flush()?;
    Ok(written)
}

fn finalize_blob(
    incomplete_path: &Path,
    blobs_dir: &Path,
    known_blob_id: Option<String>,
    repo_commit: Option<String>,
    bytes: u64,
) -> Result<BlobDownloadOutcome, HfError> {
    let blob_id = match known_blob_id {
        Some(id) => id,
        None => sha256_file(incomplete_path)?,
    };
    let final_path = blobs_dir.join(&blob_id);
    fs::rename(incomplete_path, &final_path)?;
    Ok(BlobDownloadOutcome {
        blob_id,
        bytes,
        repo_commit,
    })
}

fn extract_header_blob_id(headers: &ureq::http::HeaderMap) -> Option<String> {
    ["x-linked-etag", "etag"].into_iter().find_map(|name| {
        headers
            .get(name)
            .and_then(|v| v.to_str().ok())
            .and_then(sanitize_blob_id)
    })
}

fn extract_header_commit(headers: &ureq::http::HeaderMap) -> Option<String> {
    headers
        .get("x-repo-commit")
        .and_then(|v| v.to_str().ok())
        .and_then(sanitize_commit_hash)
}

fn content_range_matches_offset(headers: &ureq::http::HeaderMap, offset: u64) -> bool {
    let Some(val) = headers.get("content-range").and_then(|v| v.to_str().ok()) else {
        return true;
    };
    val.trim().starts_with(&format!("bytes {offset}-"))
}

fn pending_incomplete_key(repo_id: &str, revision: &str, rfilename: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(repo_id.as_bytes());
    hasher.update(b"\0");
    hasher.update(revision.as_bytes());
    hasher.update(b"\0");
    hasher.update(rfilename.as_bytes());
    xedeek_core::hex_encode(&hasher.finalize())
}

fn deterministic_commit_hash(repo_id: &str, revision: &str, files: &[HfRepoFile]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(b"xedeek-hf-commit-v1\0");
    hasher.update(repo_id.as_bytes());
    hasher.update(b"\0");
    hasher.update(revision.as_bytes());
    hasher.update(b"\0");
    for f in files {
        hasher.update(f.rfilename.as_bytes());
        hasher.update(b"\0");
        if let Some(sz) = f.size {
            hasher.update(sz.to_le_bytes());
        }
        if let Some(ref bid) = f.blob_id {
            hasher.update(bid.as_bytes());
        }
        hasher.update(b"\n");
    }
    let hex = xedeek_core::hex_encode(&hasher.finalize());
    hex[..40].to_owned()
}

fn parse_hf_repo_manifest(json: &Value) -> Result<HfRepoManifest, HfError> {
    let commit_sha = json
        .get("sha")
        .and_then(Value::as_str)
        .and_then(sanitize_commit_hash);
    let siblings = json
        .get("siblings")
        .and_then(Value::as_array)
        .ok_or_else(|| {
            HfError::InvalidInput("HuggingFace model API response missing siblings array".into())
        })?;
    let mut files = Vec::with_capacity(siblings.len());
    for item in siblings {
        let Some(rfilename) = item.get("rfilename").and_then(Value::as_str) else {
            continue;
        };
        validate_safe_rel_path(rfilename)?;
        let lfs = item.get("lfs");
        let size = lfs
            .and_then(|l| l.get("size"))
            .and_then(Value::as_u64)
            .or_else(|| item.get("size").and_then(Value::as_u64));
        let lfs_sha256 = lfs
            .and_then(|l| l.get("sha256"))
            .and_then(Value::as_str)
            .and_then(sanitize_blob_id);
        let git_blob = item
            .get("blobId")
            .and_then(Value::as_str)
            .and_then(sanitize_blob_id);
        let is_lfs_sha256 = lfs_sha256.is_some();
        files.push(HfRepoFile {
            rfilename: rfilename.to_owned(),
            size,
            blob_id: lfs_sha256.or(git_blob),
            is_lfs_sha256,
        });
    }
    files.sort_by(|a, b| a.rfilename.cmp(&b.rfilename));
    Ok(HfRepoManifest { commit_sha, files })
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
        if item.get("Type").and_then(Value::as_str).unwrap_or("blob") != "blob" {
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
        out.push(RepoFileEntry {
            rfilename: rfilename.to_owned(),
            size: item.get("Size").and_then(Value::as_u64),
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
}
