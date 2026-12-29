//! HuggingFace Hub and opt-in ModelScope HTTP downloader and local cache resolver.
//!
//! Defaults to official `https://huggingface.co`, honors `HF_ENDPOINT`, `HF_TOKEN`, and
//! `HUGGING_FACE_HUB_TOKEN`, and validates that all URLs use `http://` or `https://`.

use std::fmt;
use std::fs::{self, File};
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

    /// Lists all files in a HuggingFace (or opt-in ModelScope) model repository, rejecting path traversal.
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
        let body = self.http_get(&api_url)?;
        let json: Value = serde_json::from_slice(&body)?;
        let mut entries = if modelscope {
            parse_modelscope_repo_files(&json)?
        } else {
            parse_hf_repo_files(&json)?
        };
        entries.sort_by(|a, b| a.rfilename.cmp(&b.rfilename));
        Ok(entries)
    }

    /// Downloads matching model artifacts into `dest_dir` using atomic `.tmp` writes and optional skip checks.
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
            if let Some(ref cb) = opts.progress_cb {
                cb(&RepoDownloadProgress {
                    file_index: idx + 1,
                    total_files,
                    filename: entry.rfilename,
                    skipped,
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
        let tmp = xedeek_core::AtomicTempFile::new_in(parent, ".xedeek-dl-", ".tmp")?;
        let bytes = self.download_file(url, tmp.path())?;
        tmp.persist(dst)?;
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
        || trimmed.contains(['\\', '?', '#', '\0'])
    {
        return Err(HfError::InvalidInput(format!(
            "invalid repository identifier: {repo_id:?}"
        )));
    }
    Ok(())
}

pub use crate::safetensors::validate_safe_rel_path;

fn parse_repo_entries(
    items: &[Value],
    mut extract: impl FnMut(&Value) -> Option<(&str, Option<u64>)>,
) -> Result<Vec<RepoFileEntry>, HfError> {
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let Some((rfilename, size)) = extract(item) else {
            continue;
        };
        validate_safe_rel_path(rfilename)?;
        out.push(RepoFileEntry {
            rfilename: rfilename.to_owned(),
            size,
        });
    }
    Ok(out)
}

fn parse_hf_repo_files(json: &Value) -> Result<Vec<RepoFileEntry>, HfError> {
    let siblings = json
        .get("siblings")
        .and_then(Value::as_array)
        .ok_or_else(|| {
            HfError::InvalidInput("HuggingFace model API response missing siblings array".into())
        })?;
    parse_repo_entries(siblings, |item| {
        let rfilename = item.get("rfilename").and_then(Value::as_str)?;
        let size = item
            .get("lfs")
            .and_then(|l| l.get("size"))
            .and_then(Value::as_u64)
            .or_else(|| item.get("size").and_then(Value::as_u64));
        Some((rfilename, size))
    })
}

fn parse_modelscope_repo_files(json: &Value) -> Result<Vec<RepoFileEntry>, HfError> {
    let files = json
        .get("Data")
        .and_then(|d| d.get("Files"))
        .and_then(Value::as_array)
        .ok_or_else(|| {
            HfError::InvalidInput("ModelScope API response missing Data.Files array".into())
        })?;
    parse_repo_entries(files, |item| {
        if item.get("Type").and_then(Value::as_str).unwrap_or("blob") != "blob" {
            return None;
        }
        let rfilename = item
            .get("Path")
            .or_else(|| item.get("Name"))
            .and_then(Value::as_str)?;
        Some((rfilename, item.get("Size").and_then(Value::as_u64)))
    })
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

struct GgufRepoGroup {
    /// Repository-relative logical group key (`"Q4_K_M/Model-Q4_K_M"` or `"Qwen3-8B-Q4_K_M"`).
    key: String,
    /// Display label used in multi-quant diagnostics.
    label: String,
    /// Ordered files belonging to this single-file or split-shard GGUF quantization.
    files: Vec<RepoFileEntry>,
}

fn group_gguf_repo_files(
    repo_files: &[RepoFileEntry],
    allow_mmproj: bool,
) -> Result<Vec<GgufRepoGroup>, HfError> {
    let mut grouped: std::collections::BTreeMap<String, (String, Vec<(u32, RepoFileEntry)>)> =
        std::collections::BTreeMap::new();
    for entry in repo_files {
        validate_safe_rel_path(&entry.rfilename)?;
        let rfile = entry.rfilename.as_str();
        if rfile.len() < 5 || !rfile[rfile.len() - 5..].eq_ignore_ascii_case(".gguf") {
            continue;
        }
        if !allow_mmproj && crate::gguf::is_mmproj_filename(rfile) {
            continue;
        }
        match crate::gguf::parse_split_gguf_name(rfile) {
            Some(Ok(crate::gguf::SplitGgufName {
                base,
                index,
                count,
                ext,
            })) => {
                let label = format!("{base}-00001-of-{count:05}{ext} ({count} shards)");
                grouped
                    .entry(base.to_owned())
                    .or_insert_with(|| (label, Vec::new()))
                    .1
                    .push((index, entry.clone()));
            }
            Some(Err(e)) => return Err(e),
            None => {
                let stem = &rfile[..rfile.len() - 5];
                grouped
                    .entry(stem.to_owned())
                    .or_insert_with(|| (rfile.to_owned(), Vec::new()))
                    .1
                    .push((1, entry.clone()));
            }
        }
    }

    Ok(grouped
        .into_iter()
        .map(|(key, (label, mut items))| {
            items.sort_by(|a, b| {
                a.0.cmp(&b.0)
                    .then_with(|| a.1.rfilename.cmp(&b.1.rfilename))
            });
            GgufRepoGroup {
                key,
                label,
                files: items.into_iter().map(|(_, f)| f).collect(),
            }
        })
        .collect())
}

fn gguf_group_labels(groups: &[GgufRepoGroup]) -> String {
    groups
        .iter()
        .map(|g| g.label.as_str())
        .collect::<Vec<_>>()
        .join(", ")
}

fn pick_unique_gguf_group(
    matches: &[usize],
    groups: &mut Vec<GgufRepoGroup>,
    sel: &str,
) -> Option<Result<Vec<RepoFileEntry>, HfError>> {
    match matches {
        [] => None,
        &[idx] => Some(Ok(groups.swap_remove(idx).files)),
        many => {
            let matched: Vec<_> = many.iter().map(|&i| groups[i].label.as_str()).collect();
            Some(Err(HfError::InvalidInput(format!(
                "ambiguous GGUF selector {sel:?} matched multiple quantizations: {}",
                matched.join(", ")
            ))))
        }
    }
}

fn gguf_group_has_suffix(group: &GgufRepoGroup, sel_lower: &str, require_non_ud: bool) -> bool {
    let base = group
        .key
        .rsplit('/')
        .next()
        .unwrap_or(&group.key)
        .to_ascii_lowercase();
    for sep in ['-', '_', '.'] {
        let pat = format!("{sep}{sel_lower}");
        if let Some(prefix) = base.strip_suffix(&pat) {
            if require_non_ud && (prefix.ends_with("-ud") || prefix.ends_with("_ud")) {
                return false;
            }
            return true;
        }
    }
    false
}

fn select_gguf_group_by_selector(
    groups: &mut Vec<GgufRepoGroup>,
    sel: &str,
) -> Result<Vec<RepoFileEntry>, HfError> {
    let sel_lower = sel.to_ascii_lowercase();
    let sel_is_ud = sel_lower.starts_with("ud-") || sel_lower.starts_with("ud_");

    // Tier 1: Exact rfilename, basename, group key, or immediate parent folder match.
    let tier1: Vec<usize> = groups
        .iter()
        .enumerate()
        .filter_map(|(i, g)| {
            let key_lower = g.key.to_ascii_lowercase();
            let folder_match = key_lower
                .rsplit_once('/')
                .is_some_and(|(dir, base)| dir == sel_lower || base == sel_lower);
            let file_match = g.files.iter().any(|f| {
                let rf = f.rfilename.to_ascii_lowercase();
                let base = rf.rsplit('/').next().unwrap_or(&rf);
                rf == sel_lower || base == sel_lower
            });
            (key_lower == sel_lower || folder_match || file_match).then_some(i)
        })
        .collect();
    if let Some(res) = pick_unique_gguf_group(&tier1, groups, sel) {
        return res;
    }

    // Tier 2: Glob pattern if `sel` contains `*` or `?`.
    if sel_lower.contains(['*', '?']) {
        let glob_hits: Vec<usize> = groups
            .iter()
            .enumerate()
            .filter_map(|(i, g)| {
                g.files
                    .iter()
                    .any(|f| {
                        let rf = f.rfilename.to_ascii_lowercase();
                        let base = rf.rsplit('/').next().unwrap_or(&rf);
                        glob_match(&sel_lower, &rf) || glob_match(&sel_lower, base)
                    })
                    .then_some(i)
            })
            .collect();
        if let Some(res) = pick_unique_gguf_group(&glob_hits, groups, sel) {
            return res;
        }
    }

    // Tier 3: Exact delimiter-bounded stem suffix (`<model>-<QUANT>`), preferring non-`UD-` when
    // the user did not ask for `UD-*` so `:Q4_K_M` doesn't collide with `:UD-Q4_K_M`.
    if !sel_is_ud {
        let non_ud: Vec<usize> = groups
            .iter()
            .enumerate()
            .filter_map(|(i, g)| gguf_group_has_suffix(g, &sel_lower, true).then_some(i))
            .collect();
        if let Some(res) = pick_unique_gguf_group(&non_ud, groups, sel) {
            return res;
        }
    }
    let any_suffix: Vec<usize> = groups
        .iter()
        .enumerate()
        .filter_map(|(i, g)| gguf_group_has_suffix(g, &sel_lower, false).then_some(i))
        .collect();
    if let Some(res) = pick_unique_gguf_group(&any_suffix, groups, sel) {
        return res;
    }

    // Tier 4: Delimiter-bounded token anywhere in key (e.g. `Model.Q4_K_M.v2` or `Q4_K_M-split/...`).
    let token_hits: Vec<usize> = groups
        .iter()
        .enumerate()
        .filter_map(|(i, g)| {
            let kl = g.key.to_ascii_lowercase();
            kl.split(['/', '-', '_', '.'])
                .any(|tok| tok == sel_lower)
                .then_some(i)
        })
        .collect();
    if let Some(res) = pick_unique_gguf_group(&token_hits, groups, sel) {
        return res;
    }

    Err(HfError::MissingAsset(format!(
        "no GGUF quantization matching {sel:?} found (available: {})",
        gguf_group_labels(groups)
    )))
}

/// Selects all repository `.gguf` files (including multi-shard `*-XXXXX-of-YYYYY.gguf` and nested
/// shard folders) matching an optional `:QUANT` / `--quant` / `--file` `selector`.
///
/// Excludes `mmproj*.gguf` vision projectors unless `selector` explicitly mentions `mmproj` or
/// matches the projector filename directly.
pub fn select_gguf_repo_files(
    repo_files: &[RepoFileEntry],
    selector: Option<&str>,
) -> Result<Vec<RepoFileEntry>, HfError> {
    let clean_sel = selector
        .map(|s| s.trim().trim_start_matches(':').trim())
        .filter(|s| !s.is_empty());
    let allow_mmproj = clean_sel.is_some_and(|s| s.to_ascii_lowercase().contains("mmproj"));

    let mut groups = group_gguf_repo_files(repo_files, allow_mmproj)?;
    if groups.is_empty() {
        return Err(HfError::MissingAsset(
            "no LLM .gguf files found in repository".into(),
        ));
    }

    let Some(sel) = clean_sel else {
        if groups.len() == 1 {
            return Ok(groups.remove(0).files);
        }
        return Err(HfError::InvalidInput(format!(
            "repository contains {} GGUF quantizations; specify <repo>:<QUANT> or --quant (available: {})",
            groups.len(),
            gguf_group_labels(&groups)
        )));
    };

    select_gguf_group_by_selector(&mut groups, sel)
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
