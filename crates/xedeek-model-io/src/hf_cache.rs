//! Pure-Rust standard HuggingFace Hub local cache layout (`blobs/`, `refs/`, `snapshots/`),
//! relative symlink management, GGUF quantization selection, and zero-copy read-through snapshot
//! discovery.
//!
//! Layout follows the official HuggingFace Hub specification:
//! `<hf_hub_cache>/models--<org>--<repo>/`:
//! - `blobs/<etag_or_sha256>` (immutable content-addressed storage)
//! - `refs/<revision>` (resolved commit hash, e.g. `refs/main`)
//! - `snapshots/<commit_hash>/<rfilename>` -> relative symlink `../../blobs/<etag_or_sha256>`
//!   (adjusting `../` depth for nested `<rfilename>`, with hardlink/copy fallback)

use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, File};
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::UNIX_EPOCH;

use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};

use crate::gguf::shards::{
    discover_external_ple_shard, is_external_ple_filename, is_mmproj_filename,
    parse_split_gguf_name, resolve_gguf_shards, SplitGgufName,
};
use crate::safetensors::{
    hf_snapshot_blobs_dir, resolve_contained_shard_path, validate_safe_rel_path, SafetensorsLoader,
};
use crate::HfError;

/// Default HuggingFace Hub revision ref name.
pub const DEFAULT_HF_REVISION: &str = "main";

static LINK_TMP_SEQ: AtomicU64 = AtomicU64::new(0);

/// Single file entry returned by repository listings or local snapshot scans.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct RepoFileEntry {
    /// Repository-relative POSIX path (validated against traversal).
    pub rfilename: String,
    /// Known byte size (LFS size when available), if reported.
    pub size: Option<u64>,
}

/// Complete cached model discovered in a standard HuggingFace Hub cache directory.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CachedHfModel {
    /// Snapshot directory (`<hf_hub_cache>/models--<org>--<repo>/snapshots/<commit>`).
    pub snapshot_dir: PathBuf,
    /// Resolved model entrypoint (`snapshot_dir` for Safetensors, or primary `.gguf` shard path).
    pub model_path: PathBuf,
    /// `true` when the discovered checkpoint is GGUF rather than Safetensors.
    pub is_gguf: bool,
    /// Repository-relative filenames and byte sizes belonging to this cached model.
    pub files: Vec<(String, u64)>,
}

/// Validates a Hub repository ID (`"org/model"` or `"model"`) against path traversal or URL injection.
pub fn validate_repo_id(repo_id: &str) -> Result<(), HfError> {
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

/// Sanitizes an HTTP `ETag`/`X-Linked-Etag`, `blobId`, or LFS SHA-256 into a safe single filename
/// component suitable for `blobs/<id>`.
#[must_use]
pub fn sanitize_blob_id(raw: &str) -> Option<String> {
    let mut s = raw.trim();
    if let Some(rest) = s.strip_prefix("W/").or_else(|| s.strip_prefix("w/")) {
        s = rest.trim();
    }
    s = s.trim_matches('"').trim();
    if s.is_empty()
        || s.len() > 128
        || s.starts_with('.')
        || s.contains("..")
        || !s
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.'))
    {
        return None;
    }
    Some(s.to_owned())
}

/// Validates and trims a HuggingFace commit hash into a safe single directory component.
#[must_use]
pub fn sanitize_commit_hash(raw: &str) -> Option<String> {
    let s = raw.trim();
    if s.is_empty()
        || s.len() > 128
        || !s
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_'))
    {
        return None;
    }
    Some(s.to_owned())
}

/// Returns the standard HuggingFace Hub cache directory for `repo_id`:
/// `<cache_root>/models--<org>--<repo>`.
pub fn hf_repo_cache_dir(cache_root: &Path, repo_id: &str) -> Result<PathBuf, HfError> {
    validate_repo_id(repo_id)?;
    Ok(cache_root.join(format!("models--{}", repo_id.replace('/', "--"))))
}

/// Computes the relative symlink target from `snapshots/<commit>/<rfilename>` to
/// `blobs/<blob_id>`, accounting for nested directory depth in `rfilename`.
pub fn relative_blob_target(rfilename: &str, blob_id: &str) -> Result<PathBuf, HfError> {
    validate_safe_rel_path(rfilename)?;
    let clean_blob = sanitize_blob_id(blob_id)
        .ok_or_else(|| HfError::InvalidInput(format!("invalid HF blob identifier: {blob_id:?}")))?;
    let depth = rfilename.bytes().filter(|&b| b == b'/').count();
    let mut target = PathBuf::new();
    for _ in 0..(depth + 2) {
        target.push("..");
    }
    target.push("blobs");
    target.push(clean_blob);
    Ok(target)
}

/// Atomically links `snapshots/<commit_hash>/<rfilename>` to `blobs/<blob_id>` via a relative
/// symlink, falling back to hardlink or file copy on filesystems without symlink support.
pub fn link_snapshot_file(
    repo_dir: &Path,
    commit_hash: &str,
    rfilename: &str,
    blob_id: &str,
) -> Result<PathBuf, HfError> {
    let clean_commit = sanitize_commit_hash(commit_hash)
        .ok_or_else(|| HfError::InvalidInput(format!("invalid HF commit hash: {commit_hash:?}")))?;
    let clean_blob = sanitize_blob_id(blob_id)
        .ok_or_else(|| HfError::InvalidInput(format!("invalid HF blob identifier: {blob_id:?}")))?;
    let rel_target = relative_blob_target(rfilename, &clean_blob)?;

    let blob_path = repo_dir.join("blobs").join(&clean_blob);
    if !blob_path.is_file() {
        return Err(HfError::MissingAsset(format!(
            "cannot link snapshot file {rfilename:?}: missing blob {}",
            blob_path.display()
        )));
    }
    let snapshot_path = repo_dir
        .join("snapshots")
        .join(&clean_commit)
        .join(rfilename);
    let parent = snapshot_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(repo_dir);
    fs::create_dir_all(parent)?;

    if fs::read_link(&snapshot_path).ok().as_deref() == Some(rel_target.as_path()) {
        return Ok(snapshot_path);
    }

    let seq = LINK_TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_path = parent.join(format!(".xedeek-link-{}-{seq}.tmp", std::process::id()));
    let _ = fs::remove_file(&tmp_path);

    let created = create_relative_link_or_fallback(&rel_target, &blob_path, &tmp_path);
    if let Err(err) = created {
        let _ = fs::remove_file(&tmp_path);
        return Err(err.into());
    }
    if let Err(err) = fs::rename(&tmp_path, &snapshot_path) {
        let _ = fs::remove_file(&tmp_path);
        return Err(err.into());
    }
    Ok(snapshot_path)
}

fn create_relative_link_or_fallback(
    rel_target: &Path,
    blob_path: &Path,
    tmp_path: &Path,
) -> std::io::Result<()> {
    #[cfg(unix)]
    {
        if std::os::unix::fs::symlink(rel_target, tmp_path).is_ok() {
            return Ok(());
        }
    }
    #[cfg(not(unix))]
    let _ = rel_target;
    if fs::hard_link(blob_path, tmp_path).is_ok() {
        return Ok(());
    }
    fs::copy(blob_path, tmp_path)?;
    Ok(())
}

/// Atomically persists `<commit_hash>` into `<repo_dir>/refs/<revision>`.
pub fn write_hf_ref(
    repo_dir: &Path,
    revision: &str,
    commit_hash: &str,
) -> Result<PathBuf, HfError> {
    validate_safe_rel_path(revision)?;
    let clean_commit = sanitize_commit_hash(commit_hash)
        .ok_or_else(|| HfError::InvalidInput(format!("invalid HF commit hash: {commit_hash:?}")))?;
    let ref_path = repo_dir.join("refs").join(revision);
    let parent = ref_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or(repo_dir);
    fs::create_dir_all(parent)?;
    let mut tmp = xedeek_core::AtomicTempFile::new_in(parent, ".xedeek-ref-", ".tmp")?;
    std::io::Write::write_all(&mut tmp, clean_commit.as_bytes())?;
    tmp.persist(&ref_path)?;
    Ok(ref_path)
}

/// Reads and validates `<repo_dir>/refs/<revision>`, returning `Ok(None)` if absent.
pub fn read_hf_ref(repo_dir: &Path, revision: &str) -> Result<Option<String>, HfError> {
    validate_safe_rel_path(revision)?;
    let ref_path = repo_dir.join("refs").join(revision);
    if !ref_path.is_file() {
        return Ok(None);
    }
    let content = fs::read_to_string(&ref_path)?;
    Ok(sanitize_commit_hash(&content))
}

/// Computes lowercase hex SHA-256 over a file on disk using a bounded 64 KiB buffer.
pub fn sha256_file(path: &Path) -> Result<String, HfError> {
    let mut file = File::open(path)?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 64 * 1024];
    loop {
        let n = file.read(&mut buf)?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(xedeek_core::hex_encode(&hasher.finalize()))
}

/// Resolves an existing local snapshot directory `<cache_root>/models--<org>--<repo>/snapshots/<commit>`
/// via `refs/<revision>`, direct commit directory, or (for `"main"`) most recent valid snapshot.
pub fn resolve_cached_snapshot_dir(
    cache_root: &Path,
    repo_id: &str,
    revision: &str,
) -> Result<Option<PathBuf>, HfError> {
    validate_safe_rel_path(revision)?;
    let repo_dir = hf_repo_cache_dir(cache_root, repo_id)?;
    let snapshots_root = repo_dir.join("snapshots");
    if !snapshots_root.is_dir() {
        return Ok(None);
    }
    if let Some(commit) = read_hf_ref(&repo_dir, revision)? {
        let snap = snapshots_root.join(commit);
        if snap.is_dir() {
            return Ok(Some(snap));
        }
    }
    if let Some(commit) = sanitize_commit_hash(revision) {
        let snap = snapshots_root.join(commit);
        if snap.is_dir() {
            return Ok(Some(snap));
        }
    }
    if revision == DEFAULT_HF_REVISION {
        let mut best: Option<(u128, String, PathBuf)> = None;
        for entry in fs::read_dir(&snapshots_root)?.flatten() {
            let path = entry.path();
            if !path.is_dir() {
                continue;
            }
            let name = entry.file_name().to_string_lossy().into_owned();
            if sanitize_commit_hash(&name).is_none() {
                continue;
            }
            let mtime = entry
                .metadata()
                .ok()
                .and_then(|m| m.modified().ok())
                .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                .map_or(0u128, |d| d.as_nanos());
            let replace = match best {
                None => true,
                Some((bm, ref bn, _)) => (mtime, &name) > (bm, bn),
            };
            if replace {
                best = Some((mtime, name, path));
            }
        }
        return Ok(best.map(|(_, _, p)| p));
    }
    Ok(None)
}

#[derive(Deserialize)]
struct SnapshotIndex {
    weight_map: HashMap<String, String>,
}

/// Returns `true` when `snap_dir` contains a complete, readable Safetensors checkpoint (including
/// verifying every shard listed in `model.safetensors.index.json` / `consolidated.safetensors.index.json`).
#[must_use]
pub fn is_complete_safetensors_snapshot(snap_dir: &Path) -> bool {
    if !snap_dir.is_dir()
        || (!snap_dir.join("config.json").is_file() && !snap_dir.join("params.json").is_file())
    {
        return false;
    }
    let index_path = [
        snap_dir.join("model.safetensors.index.json"),
        snap_dir.join("consolidated.safetensors.index.json"),
    ]
    .into_iter()
    .find(|p| p.is_file());

    if let Some(idx_path) = index_path {
        let Ok(canonical_dir) = fs::canonicalize(snap_dir) else {
            return false;
        };
        let hf_blobs = hf_snapshot_blobs_dir(&canonical_dir);
        let Ok(text) = fs::read_to_string(&idx_path) else {
            return false;
        };
        let Ok(idx) = serde_json::from_str::<SnapshotIndex>(&text) else {
            return false;
        };
        if idx.weight_map.is_empty() {
            return false;
        }
        let unique_shards: HashSet<&str> = idx.weight_map.values().map(String::as_str).collect();
        for rel in unique_shards {
            let Ok(shard_path) =
                resolve_contained_shard_path(snap_dir, &canonical_dir, hf_blobs.as_deref(), rel)
            else {
                return false;
            };
            if !shard_path.is_file() || fs::metadata(&shard_path).map_or(0, |m| m.len()) == 0 {
                return false;
            }
        }
    } else {
        let single = [
            snap_dir.join("model.safetensors"),
            snap_dir.join("consolidated.safetensors"),
        ]
        .into_iter()
        .find(|p| p.is_file() && fs::metadata(p).map_or(0, |m| m.len()) > 0);
        if single.is_none() {
            return false;
        }
    }
    SafetensorsLoader::open(snap_dir).is_ok()
}

fn collect_snapshot_files_rec(
    root: &Path,
    cur: &Path,
    depth: usize,
    max_depth: usize,
    out: &mut Vec<(String, u64)>,
) {
    let Ok(entries) = fs::read_dir(cur) else {
        return;
    };
    for entry in entries.flatten() {
        let path = entry.path();
        if path.is_dir() {
            if depth < max_depth {
                collect_snapshot_files_rec(root, &path, depth + 1, max_depth, out);
            }
            continue;
        }
        if !path.is_file() {
            continue;
        }
        let Ok(rel) = path.strip_prefix(root) else {
            continue;
        };
        let rel_str = rel.to_string_lossy().replace('\\', "/");
        if validate_safe_rel_path(&rel_str).is_err() {
            continue;
        }
        let len = fs::metadata(&path).map_or(0, |m| m.len());
        out.push((rel_str, len));
    }
}

fn list_snapshot_files(snap_dir: &Path) -> Vec<(String, u64)> {
    let mut out = Vec::new();
    collect_snapshot_files_rec(snap_dir, snap_dir, 0, 3, &mut out);
    out.sort_by(|a, b| a.0.cmp(&b.0));
    out
}

fn try_discover_gguf_in_snapshot(
    snap_dir: &Path,
    all_files: &[(String, u64)],
    selector: Option<&str>,
) -> Option<CachedHfModel> {
    let entries: Vec<RepoFileEntry> = all_files
        .iter()
        .map(|(rfilename, size)| RepoFileEntry {
            rfilename: rfilename.clone(),
            size: Some(*size),
        })
        .collect();
    let selected = select_gguf_repo_files(&entries, selector).ok()?;
    let primary_path = snap_dir.join(&selected[0].rfilename);
    if resolve_gguf_shards(&primary_path).is_err() {
        return None;
    }
    let mut files: Vec<(String, u64)> = Vec::with_capacity(selected.len() + 1);
    let mut seen: HashSet<String> = HashSet::with_capacity(selected.len() + 1);
    for entry in &selected {
        let p = snap_dir.join(&entry.rfilename);
        let len = fs::metadata(&p).ok()?.len();
        if len == 0 {
            return None;
        }
        seen.insert(entry.rfilename.clone());
        files.push((entry.rfilename.clone(), len));
    }
    if let Some(ext_ple) = discover_external_ple_shard(&primary_path) {
        if let Ok(rel) = ext_ple.strip_prefix(snap_dir) {
            let rel_s = rel.to_string_lossy().replace('\\', "/");
            if seen.insert(rel_s.clone()) {
                let len = fs::metadata(&ext_ple).map_or(0, |m| m.len());
                files.push((rel_s, len));
            }
        }
    }
    files.sort_by(|a, b| a.0.cmp(&b.0));
    Some(CachedHfModel {
        snapshot_dir: snap_dir.to_path_buf(),
        model_path: primary_path,
        is_gguf: true,
        files,
    })
}

/// Discovers a complete Safetensors or GGUF model snapshot already present in `cache_root`
/// (`<cache_root>/models--<org>--<repo>/snapshots/<commit>/`) for zero-copy read-through reuse.
pub fn discover_cached_hf_model(
    cache_root: &Path,
    repo_id: &str,
    selector: Option<&str>,
    revision: &str,
) -> Result<Option<CachedHfModel>, HfError> {
    let Some(snap_dir) = resolve_cached_snapshot_dir(cache_root, repo_id, revision)? else {
        return Ok(None);
    };
    let all_files = list_snapshot_files(&snap_dir);
    if selector.is_some() {
        return Ok(try_discover_gguf_in_snapshot(
            &snap_dir, &all_files, selector,
        ));
    }
    if is_complete_safetensors_snapshot(&snap_dir) {
        return Ok(Some(CachedHfModel {
            snapshot_dir: snap_dir.clone(),
            model_path: snap_dir,
            is_gguf: false,
            files: all_files,
        }));
    }
    Ok(try_discover_gguf_in_snapshot(&snap_dir, &all_files, None))
}

/// Matches a simple `*`/`?` glob against `text`.
pub(crate) fn glob_match(pattern: &str, text: &str) -> bool {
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
    key: String,
    label: String,
    files: Vec<RepoFileEntry>,
}

fn group_gguf_repo_files(
    repo_files: &[RepoFileEntry],
    allow_mmproj: bool,
    allow_external_ple: bool,
) -> Result<Vec<GgufRepoGroup>, HfError> {
    let mut grouped: BTreeMap<String, (String, Vec<(u32, RepoFileEntry)>)> = BTreeMap::new();
    for entry in repo_files {
        validate_safe_rel_path(&entry.rfilename)?;
        let rfile = entry.rfilename.as_str();
        if rfile.len() < 5 || !rfile[rfile.len() - 5..].eq_ignore_ascii_case(".gguf") {
            continue;
        }
        if !allow_mmproj && is_mmproj_filename(rfile) {
            continue;
        }
        if !allow_external_ple && is_external_ple_filename(rfile) {
            continue;
        }
        match parse_split_gguf_name(rfile) {
            Some(Ok(SplitGgufName {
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
/// Excludes `mmproj*.gguf` vision projectors and standalone external `ngram`/`engram` PLE shards
/// unless `selector` explicitly targets them.
pub fn select_gguf_repo_files(
    repo_files: &[RepoFileEntry],
    selector: Option<&str>,
) -> Result<Vec<RepoFileEntry>, HfError> {
    let clean_sel = selector
        .map(|s| s.trim().trim_start_matches(':').trim())
        .filter(|s| !s.is_empty());
    let allow_mmproj = clean_sel.is_some_and(|s| s.to_ascii_lowercase().contains("mmproj"));
    let allow_external_ple = clean_sel.is_some_and(|s| {
        let lower = s.to_ascii_lowercase();
        lower.contains("ngram") || lower.contains("engram")
    });

    let mut groups = group_gguf_repo_files(repo_files, allow_mmproj, allow_external_ple)?;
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

const COMPANION_PLE_PRECISION_ORDER: &[&str] = &["q8_0", "bf16", "f16", "q5_1", "iq4_nl"];

fn companion_ple_precision_rank(rfilename: &str) -> usize {
    let rank_of = |s: &str| {
        let lower = s.to_ascii_lowercase();
        COMPANION_PLE_PRECISION_ORDER
            .iter()
            .position(|tag| lower.contains(tag))
            .unwrap_or(COMPANION_PLE_PRECISION_ORDER.len())
    };
    let leaf = rfilename.rsplit('/').next().unwrap_or(rfilename);
    let leaf_rank = rank_of(leaf);
    if leaf_rank < COMPANION_PLE_PRECISION_ORDER.len() {
        leaf_rank
    } else {
        rank_of(rfilename)
    }
}

/// Selects the highest-priority standalone external `ngram`/`engram` PLE shard in a GGUF
/// repository (`Q8_0 > BF16 > F16 > Q5_1 > IQ4_NL > other`), if present.
#[must_use]
pub fn select_companion_external_ple_file(repo_files: &[RepoFileEntry]) -> Option<RepoFileEntry> {
    repo_files
        .iter()
        .filter(|e| is_external_ple_filename(&e.rfilename))
        .min_by(|a, b| {
            companion_ple_precision_rank(&a.rfilename)
                .cmp(&companion_ple_precision_rank(&b.rfilename))
                .then_with(|| a.rfilename.cmp(&b.rfilename))
        })
        .cloned()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn entry(rfilename: &str) -> RepoFileEntry {
        RepoFileEntry {
            rfilename: rfilename.to_owned(),
            size: None,
        }
    }

    #[test]
    fn companion_external_ple_prefers_q8_0_over_bf16_and_f16() {
        let ista_files = vec![
            entry("Qwen4-35B-A3B-IQ3_XXS.gguf"),
            entry("ngram/Qwen4-35B-A3B-ngram-BF16.gguf"),
            entry("ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf"),
        ];
        assert_eq!(
            select_companion_external_ple_file(&ista_files)
                .as_ref()
                .map(|e| e.rfilename.as_str()),
            Some("ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf")
        );

        let engram_files = vec![
            entry("Model-IQ4_XS.gguf"),
            entry("engram/Model-engram-f16.gguf"),
            entry("engram/Model-engram-q8_0.gguf"),
        ];
        assert_eq!(
            select_companion_external_ple_file(&engram_files)
                .as_ref()
                .map(|e| e.rfilename.as_str()),
            Some("engram/Model-engram-q8_0.gguf")
        );

        let bf16_vs_f16 = vec![
            entry("ngram/Model-ngram-F16.gguf"),
            entry("ngram/Model-ngram-BF16.gguf"),
            entry("ngram/Model-ngram-Q5_1.gguf"),
        ];
        assert_eq!(
            select_companion_external_ple_file(&bf16_vs_f16)
                .as_ref()
                .map(|e| e.rfilename.as_str()),
            Some("ngram/Model-ngram-BF16.gguf")
        );

        let single_bf16 = vec![
            entry("Model-IQ3_XXS.gguf"),
            entry("ngram/Model-ngram-BF16.gguf"),
        ];
        assert_eq!(
            select_companion_external_ple_file(&single_bf16)
                .as_ref()
                .map(|e| e.rfilename.as_str()),
            Some("ngram/Model-ngram-BF16.gguf")
        );

        let split_ple = vec![
            entry("ngram/Model-ngram-BF16-00001-of-00002.gguf"),
            entry("ngram/Model-ngram-BF16-00002-of-00002.gguf"),
            entry("ngram/Model-ngram-Q8_0-00002-of-00002.gguf"),
            entry("ngram/Model-ngram-Q8_0-00001-of-00002.gguf"),
        ];
        assert_eq!(
            select_companion_external_ple_file(&split_ple)
                .as_ref()
                .map(|e| e.rfilename.as_str()),
            Some("ngram/Model-ngram-Q8_0-00001-of-00002.gguf")
        );
    }

    #[test]
    fn explicit_selector_still_honors_bf16_external_ple_file() {
        let bf16 = "ngram/Qwen4-35B-A3B-ngram-BF16.gguf";
        let files = vec![
            entry("Qwen4-35B-A3B-IQ3_XXS.gguf"),
            entry(bf16),
            entry("ngram/Qwen4-35B-A3B-ngram-Q8_0.gguf"),
        ];
        let picked = select_gguf_repo_files(&files, Some(bf16)).expect("explicit BF16");
        assert_eq!(picked.len(), 1);
        assert_eq!(picked[0].rfilename, bf16);
    }
}
