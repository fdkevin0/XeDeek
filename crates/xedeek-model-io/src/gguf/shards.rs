//! GGUF split-shard discovery, external PLE shard detection, and deterministic file fingerprinting.

use std::collections::BTreeSet;
use std::fs::{self, File};
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

use sha2::{Digest, Sha256};

use super::open_gguf_shard;
use crate::safetensors::{hf_snapshot_blobs_dir, resolve_contained_shard_path};
use crate::HfError;

/// Returns `true` if `name_or_rel` refers to a multimodal vision projector (`mmproj*.gguf`).
#[must_use]
pub fn is_mmproj_filename(name_or_rel: &str) -> bool {
    name_or_rel.split('/').any(|seg| {
        let lower = seg.to_ascii_lowercase();
        lower.starts_with("mmproj")
            || lower.contains("-mmproj")
            || lower.contains("_mmproj")
            || lower.contains(".mmproj")
    })
}

fn has_gguf_or_ple_ext(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("gguf") || e.eq_ignore_ascii_case("gguf_file"))
}

/// Returns `true` if `name_or_rel` refers to a standalone external `ngram`/`engram` PLE GGUF shard.
#[must_use]
pub fn is_external_ple_filename(name_or_rel: &str) -> bool {
    if !has_gguf_or_ple_ext(Path::new(name_or_rel)) {
        return false;
    }
    let lower = name_or_rel.to_ascii_lowercase();
    lower.split('/').any(|seg| {
        seg == "ngram"
            || seg == "engram"
            || seg.starts_with("ngram")
            || seg.starts_with("engram")
            || seg.contains("-ngram")
            || seg.contains("_ngram")
            || seg.contains("-engram")
            || seg.contains("_engram")
    })
}

pub(crate) fn ple_filename_precision_rank(name: &str) -> u8 {
    let lower = name.to_ascii_lowercase();
    if lower.contains("bf16") {
        0
    } else if lower.contains("f16") {
        1
    } else if lower.contains("q8_0") {
        2
    } else if lower.contains("q5_1") {
        3
    } else if lower.contains("iq4_nl") {
        4
    } else {
        5
    }
}

/// Discovers an optional external `ngram`/`engram` PLE GGUF shard (`per_layer_token_embd.weight`)
/// adjacent to `primary_path` (searching `<dir>/ngram/`, `<dir>/engram/`, `<dir>/`, and for quant
/// subdirectories like `UD-IQ3_XXS/`, `<parent>/ngram/` and `<parent>/engram/`).
#[must_use]
pub fn discover_external_ple_shard(primary_path: &Path) -> Option<PathBuf> {
    let parent = primary_path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    let primary_canon = fs::canonicalize(primary_path).ok();
    let mut search_dirs: Vec<(PathBuf, bool)> = vec![
        (parent.join("ngram"), false),
        (parent.join("engram"), false),
        (parent.to_path_buf(), true),
    ];
    if let Some(grandparent) = parent.parent().filter(|p| !p.as_os_str().is_empty()) {
        search_dirs.push((grandparent.join("ngram"), false));
        search_dirs.push((grandparent.join("engram"), false));
    }

    let mut candidates: Vec<(u8, String, PathBuf)> = Vec::new();
    for (dir, require_ple_name) in search_dirs {
        let Ok(entries) = fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let p = entry.path();
            if !p.is_file() {
                continue;
            }
            if !has_gguf_or_ple_ext(&p) {
                continue;
            }
            let fname = entry.file_name().to_string_lossy().into_owned();
            if require_ple_name && !is_external_ple_filename(&fname) {
                continue;
            }
            if primary_canon
                .as_ref()
                .is_some_and(|pc| fs::canonicalize(&p).ok().as_ref() == Some(pc))
            {
                continue;
            }
            candidates.push((ple_filename_precision_rank(&fname), fname, p));
        }
    }
    candidates.sort_by(|a, b| a.0.cmp(&b.0).then_with(|| a.1.cmp(&b.1)));
    for (_, _, cand) in candidates {
        if let Ok(shard) = open_gguf_shard(&cand) {
            if shard.tensors.len() == 1 && shard.tensors.contains_key("per_layer_token_embd.weight")
            {
                return Some(cand);
            }
        }
    }
    None
}

/// Returns `true` if `path` has a `.gguf` extension (case-insensitive).
#[must_use]
pub fn has_gguf_extension(path: &Path) -> bool {
    path.extension()
        .and_then(|s| s.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("gguf"))
}

/// Parsed components of a `llama.cpp` split GGUF filename (`<base>-XXXXX-of-YYYYY.gguf`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SplitGgufName<'a> {
    /// Stem prefix preceding `-XXXXX-of-YYYYY`.
    pub base: &'a str,
    /// 1-based shard index (`1..=count`).
    pub index: u32,
    /// Total shard count (`>= 1`).
    pub count: u32,
    /// Original `.gguf` extension slice preserving case.
    pub ext: &'a str,
}

/// Parses a `llama.cpp` split GGUF filename (`<prefix>-XXXXX-of-YYYYY.gguf`) into
/// `Some(Ok(SplitGgufName))`, returning `Some(Err)` if `-DDDDD-of-DDDDD` has invalid `0` or
/// out-of-range shard numbers, and `None` for non-split `.gguf` names.
pub fn parse_split_gguf_name(name_or_rel: &str) -> Option<Result<SplitGgufName<'_>, HfError>> {
    if name_or_rel.len() < 5 || !name_or_rel[name_or_rel.len() - 5..].eq_ignore_ascii_case(".gguf")
    {
        return None;
    }
    let ext = &name_or_rel[name_or_rel.len() - 5..];
    let stem = &name_or_rel[..name_or_rel.len() - 5];
    if stem.len() <= 15 {
        return None;
    }
    let split_pos = stem.len() - 15;
    if !stem.is_char_boundary(split_pos) {
        return None;
    }
    let tail = &stem[split_pos..];
    let bytes = tail.as_bytes();
    if bytes[0] != b'-'
        || !tail[6..10].eq_ignore_ascii_case("-of-")
        || !bytes[1..6].iter().all(u8::is_ascii_digit)
        || !bytes[10..15].iter().all(u8::is_ascii_digit)
    {
        return None;
    }
    let base = &stem[..split_pos];
    if base.is_empty() || base.ends_with('/') {
        return None;
    }
    let index: u32 = tail[1..6].parse().unwrap_or(0);
    let count: u32 = tail[10..15].parse().unwrap_or(0);
    if count == 0 || index == 0 || index > count {
        return Some(Err(HfError::InvalidInput(format!(
            "invalid split GGUF shard numbering in {name_or_rel:?} (idx={index}, count={count})"
        ))));
    }
    Some(Ok(SplitGgufName {
        base,
        index,
        count,
        ext,
    }))
}

/// Returns `true` if `path` is a `.gguf` file path or a non-Safetensors directory containing
/// at least one LLM `.gguf` file.
#[must_use]
pub fn is_gguf_model_path(path: &Path) -> bool {
    if has_gguf_extension(path) {
        return true;
    }
    if !path.is_dir() || path.join("config.json").is_file() || path.join("params.json").is_file() {
        return false;
    }
    fs::read_dir(path).is_ok_and(|entries| {
        entries.flatten().any(|e| {
            let p = e.path();
            has_gguf_extension(&p)
                && p.is_file()
                && !is_mmproj_filename(&e.file_name().to_string_lossy())
        })
    })
}

/// Resolves a single `.gguf` file, any shard of a `*-XXXXX-of-YYYYY.gguf` split set, or a
/// single-quantization directory into its ordered shard path list `1..=N`.
pub fn resolve_gguf_shards(path: &Path) -> Result<Vec<PathBuf>, HfError> {
    if has_gguf_extension(path) || path.is_file() {
        if !path.is_file() {
            return Err(HfError::MissingAsset(format!(
                "missing GGUF file {}",
                path.display()
            )));
        }
        let file_name = path.file_name().and_then(|s| s.to_str()).ok_or_else(|| {
            HfError::InvalidInput(format!("invalid GGUF path {}", path.display()))
        })?;
        let Some(split_res) = parse_split_gguf_name(file_name) else {
            return Ok(vec![path.to_path_buf()]);
        };
        let SplitGgufName {
            base, count, ext, ..
        } = split_res?;
        let parent = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        let canonical_dir = fs::canonicalize(parent)?;
        let hf_blobs = hf_snapshot_blobs_dir(&canonical_dir);
        let mut shards = Vec::with_capacity(count as usize);
        for i in 1..=count {
            let rel = format!("{base}-{i:05}-of-{count:05}{ext}");
            let shard_path =
                resolve_contained_shard_path(parent, &canonical_dir, hf_blobs.as_deref(), &rel)?;
            if !shard_path.is_file() {
                if count == 2 && i == 2 {
                    if let Some(ext_ple) = discover_external_ple_shard(path) {
                        shards.push(ext_ple);
                        continue;
                    }
                }
                return Err(HfError::MissingAsset(format!(
                    "missing split GGUF shard {i}/{count}: {}",
                    shard_path.display()
                )));
            }
            shards.push(shard_path);
        }
        return Ok(shards);
    }

    if !path.is_dir() {
        return Err(HfError::MissingAsset(format!(
            "missing model path {}",
            path.display()
        )));
    }

    let mut logical_candidates = BTreeSet::new();
    for entry in fs::read_dir(path)? {
        let entry = entry?;
        let p = entry.path();
        if !has_gguf_extension(&p) || !p.is_file() {
            continue;
        }
        let fname = entry
            .file_name()
            .into_string()
            .map_err(|_| HfError::InvalidInput("non-UTF-8 .gguf filename in directory".into()))?;
        if is_mmproj_filename(&fname) || is_external_ple_filename(&fname) {
            continue;
        }
        match parse_split_gguf_name(&fname) {
            Some(Ok(SplitGgufName {
                base, count, ext, ..
            })) => {
                logical_candidates.insert(format!("{base}-00001-of-{count:05}{ext}"));
            }
            Some(Err(e)) => return Err(e),
            None => {
                logical_candidates.insert(fname);
            }
        }
    }

    if logical_candidates.is_empty() {
        return Err(HfError::MissingAsset(format!(
            "no LLM .gguf files found in directory {}",
            path.display()
        )));
    }
    if logical_candidates.len() > 1 {
        let list: Vec<String> = logical_candidates.into_iter().collect();
        return Err(HfError::InvalidInput(format!(
            "directory {} contains {} GGUF quantizations ({}); pass an explicit .gguf file path",
            path.display(),
            list.len(),
            list.join(", ")
        )));
    }
    let only = logical_candidates.into_iter().next().expect("len == 1");
    let canonical_dir = fs::canonicalize(path)?;
    let hf_blobs = hf_snapshot_blobs_dir(&canonical_dir);
    let entry_path =
        resolve_contained_shard_path(path, &canonical_dir, hf_blobs.as_deref(), &only)?;
    resolve_gguf_shards(&entry_path)
}

fn hash_len_bytes(hasher: &mut Sha256, bytes: &[u8]) {
    hasher.update((bytes.len() as u64).to_le_bytes());
    hasher.update(bytes);
}

fn hash_file_prefix(file: &File, byte_count: u64) -> Result<[u8; 32], HfError> {
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 64 * 1024];
    let mut off = 0u64;
    while off < byte_count {
        let chunk = ((byte_count - off).min(buf.len() as u64)) as usize;
        file.read_exact_at(&mut buf[..chunk], off)?;
        hasher.update(&buf[..chunk]);
        off += chunk as u64;
    }
    Ok(hasher.finalize().into())
}

/// Computes a deterministic 64-hex-char SHA-256 fingerprint over an ordered list of GGUF shards
/// (`b"xedeek-gguf-v1\0"` + canonical shard paths + shard-0 metadata header digest + sorted
/// `(filename, byte_len, mtime_ns)`).
pub fn compute_gguf_fingerprint(shards: &[PathBuf]) -> Result<String, HfError> {
    let first = shards.first().ok_or_else(|| {
        HfError::MissingAsset("compute_gguf_fingerprint requires at least one shard".into())
    })?;
    let shard0 = open_gguf_shard(first)?;
    let header_digest = hash_file_prefix(&shard0.file, shard0.header_end)?;

    let mut hasher = Sha256::new();
    hasher.update(b"xedeek-gguf-v1\0");
    hasher.update((shards.len() as u64).to_le_bytes());
    let mut stat_rows = Vec::with_capacity(shards.len());
    for shard_path in shards {
        let canon = fs::canonicalize(shard_path).unwrap_or_else(|_| shard_path.clone());
        hash_len_bytes(&mut hasher, canon.to_string_lossy().as_bytes());
        let meta = fs::metadata(shard_path)?;
        let mtime_ns = meta
            .modified()
            .ok()
            .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
            .map_or(0u128, |d| d.as_nanos());
        let fname = shard_path
            .file_name()
            .map_or_else(String::new, |s| s.to_string_lossy().into_owned());
        stat_rows.push((fname, meta.len(), mtime_ns));
    }
    hasher.update(header_digest);
    stat_rows.sort_unstable_by(|a, b| a.0.cmp(&b.0));
    for (fname, byte_len, mtime_ns) in &stat_rows {
        hash_len_bytes(&mut hasher, fname.as_bytes());
        hasher.update(byte_len.to_le_bytes());
        hasher.update(mtime_ns.to_le_bytes());
    }
    Ok(xedeek_core::hex_encode(&hasher.finalize()))
}
