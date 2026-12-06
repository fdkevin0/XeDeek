//! Pure safe-Rust single-file and sharded safetensors reader & writer.
//!
//! Uses `FileExt::read_exact_at` (`pread` on Unix) so multiple `rayon` workers can read
//! tensor slices concurrently from large sharded checkpoints with zero `unsafe` and bounded RAM.

use std::collections::{BTreeMap, HashMap};
use std::fs::{self, File};
use std::io::{Read, Write};
use std::path::{Component, Path, PathBuf};
use std::sync::{Mutex, OnceLock};

use half::f16;
use rayon::prelude::*;
use serde::Deserialize;
use serde_json::{Map, Value};

use crate::quant_ext::{bf16_bytes_to_f32, fp8_e4m3fn_lut};
use crate::HfError;

/// Validates a repository-relative filename against directory traversal (`..`), absolute paths,
/// backslashes, or NUL bytes.
///
/// # Errors
///
/// Returns [`HfError::InvalidInput`] if `rel` could escape the destination directory.
pub fn validate_safe_rel_path(rel: &str) -> Result<(), HfError> {
    if rel.is_empty()
        || rel.starts_with('/')
        || rel.ends_with('/')
        || rel.contains('\\')
        || rel.contains('\0')
    {
        return Err(HfError::InvalidInput(format!(
            "unsafe repository file path: {rel:?}"
        )));
    }
    let path = Path::new(rel);
    if path.is_absolute() {
        return Err(HfError::InvalidInput(format!(
            "absolute repository file path rejected: {rel:?}"
        )));
    }
    for comp in path.components() {
        match comp {
            Component::Normal(_) => {}
            Component::ParentDir
            | Component::RootDir
            | Component::Prefix(_)
            | Component::CurDir => {
                return Err(HfError::InvalidInput(format!(
                    "path traversal rejected in repository file path: {rel:?}"
                )));
            }
        }
    }
    Ok(())
}

/// Absolute file byte span of a single tensor payload inside a local `.safetensors` shard.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorFileSpan {
    /// Local `.safetensors` shard path.
    pub path: PathBuf,
    /// Absolute file byte offset where the tensor payload begins (`data_base + data_offsets[0]`).
    pub byte_offset: u64,
    /// Payload length in bytes (`data_offsets[1] - data_offsets[0]`).
    pub byte_len: u64,
    /// Parsed safetensors descriptor (`dtype`, `shape`, `data_offsets`).
    pub info: SafetensorInfo,
}

/// Parsed descriptor for a single tensor inside a safetensors header.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SafetensorInfo {
    /// Safetensors dtype tag (e.g. `"BF16"`, `"F16"`, `"F32"`, `"F8_E4M3"`, `"I32"`, `"I64"`).
    pub dtype: String,
    /// Tensor dimensions.
    pub shape: Vec<usize>,
    /// `[start, end)` payload byte offsets relative to `data_base`.
    pub data_offsets: [u64; 2],
}

impl SafetensorInfo {
    /// Checked product of all dimensions in [`Self::shape`].
    ///
    /// # Errors
    ///
    /// Returns [`HfError::InvalidShape`] if multiplying the dimensions overflows `usize`.
    pub fn checked_numel(&self) -> Result<usize, HfError> {
        self.shape
            .iter()
            .copied()
            .try_fold(1usize, usize::checked_mul)
            .ok_or_else(|| {
                HfError::InvalidShape(format!(
                    "safetensors tensor shape element count overflow: {:?}",
                    self.shape
                ))
            })
    }

    /// Product of all dimensions in [`Self::shape`] (saturating on overflow).
    #[must_use]
    pub fn numel(&self) -> usize {
        self.shape
            .iter()
            .copied()
            .fold(1usize, usize::saturating_mul)
    }

    /// Payload length in bytes (`end - start`).
    #[must_use]
    pub const fn byte_len(&self) -> u64 {
        self.data_offsets[1].saturating_sub(self.data_offsets[0])
    }
}

/// Parsed safetensors file header with optional `__metadata__` map.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SafetensorsHeader {
    /// Optional string key-value metadata (`__metadata__`).
    pub metadata: BTreeMap<String, String>,
    /// Tensor descriptors keyed by tensor name.
    pub tensors: BTreeMap<String, SafetensorInfo>,
    /// Byte offset inside the file where tensor payload bytes begin (`8 + header_len`).
    pub data_base: u64,
}

#[derive(Deserialize)]
struct RawTensorEntry {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: [u64; 2],
}

#[derive(Deserialize)]
struct SafetensorsIndex {
    weight_map: HashMap<String, String>,
}

/// Parses a safetensors JSON header byte slice into a [`SafetensorsHeader`].
///
/// # Errors
///
/// Returns [`HfError::Json`] or [`HfError::InvalidInput`] on malformed header JSON.
pub fn parse_safetensors_header_bytes(
    header_json: &[u8],
    data_base: u64,
) -> Result<SafetensorsHeader, HfError> {
    let root: Map<String, Value> = serde_json::from_slice(header_json)?;
    let mut metadata = BTreeMap::new();
    let mut tensors = BTreeMap::new();

    for (key, val) in root {
        if key == "__metadata__" {
            if let Some(obj) = val.as_object() {
                for (mk, mv) in obj {
                    if let Some(s) = mv.as_str() {
                        metadata.insert(mk.clone(), s.to_owned());
                    }
                }
            }
            continue;
        }
        let raw: RawTensorEntry = serde_json::from_value(val)?;
        if raw.data_offsets[1] < raw.data_offsets[0] {
            return Err(HfError::InvalidInput(format!(
                "invalid safetensors data_offsets {:?} for tensor {key}",
                raw.data_offsets
            )));
        }
        let info = SafetensorInfo {
            dtype: raw.dtype,
            shape: raw.shape,
            data_offsets: raw.data_offsets,
        };
        info.checked_numel()?;
        tensors.insert(key, info);
    }

    Ok(SafetensorsHeader {
        metadata,
        tensors,
        data_base,
    })
}

/// Reads and parses only the JSON header of a local `.safetensors` file.
///
/// # Errors
///
/// Returns [`HfError::Io`], [`HfError::Json`], or [`HfError::InvalidInput`].
pub fn read_safetensors_header(path: impl AsRef<Path>) -> Result<SafetensorsHeader, HfError> {
    let mut fp = File::open(path)?;
    read_safetensors_header_from_file(&mut fp)
}

fn read_safetensors_header_from_file(fp: &mut File) -> Result<SafetensorsHeader, HfError> {
    let file_len = fp.metadata()?.len();
    let mut len_buf = [0u8; 8];
    fp.read_exact(&mut len_buf)?;
    let hlen = u64::from_le_bytes(len_buf);
    let hlen_usize = usize::try_from(hlen).map_err(|_| {
        HfError::InvalidInput(format!("safetensors header length overflow: {hlen}"))
    })?;
    // Guard against corrupt multi-GB header length before allocating.
    if hlen_usize > 256 * 1024 * 1024 {
        return Err(HfError::InvalidInput(format!(
            "safetensors header length {hlen_usize} exceeds 256 MiB safety limit"
        )));
    }
    let data_base = 8u64.checked_add(hlen).ok_or_else(|| {
        HfError::InvalidInput(format!("safetensors header length overflow: {hlen}"))
    })?;
    if data_base > file_len {
        return Err(HfError::InvalidInput(format!(
            "safetensors header end {data_base} exceeds file length {file_len}"
        )));
    }
    let mut hdr_bytes = vec![0u8; hlen_usize];
    fp.read_exact(&mut hdr_bytes)?;
    let header = parse_safetensors_header_bytes(&hdr_bytes, data_base)?;
    for (key, info) in &header.tensors {
        let end = header
            .data_base
            .checked_add(info.data_offsets[1])
            .ok_or_else(|| {
                HfError::InvalidInput(format!(
                    "safetensors data_offsets overflow for tensor {key}: {:?}",
                    info.data_offsets
                ))
            })?;
        if end > file_len {
            return Err(HfError::InvalidInput(format!(
                "safetensors tensor {key} end offset {end} exceeds file length {file_len}"
            )));
        }
    }
    Ok(header)
}

/// Decodes raw safetensors float payload (`BF16`, `F16`, `F32`, `F8_E4M3`) into `Vec<f32>`.
///
/// # Errors
///
/// Returns [`HfError::UnsupportedDtype`] or [`HfError::InvalidShape`].
pub fn decode_safetensors_f32(
    raw: &[u8],
    dtype: &str,
    expected_elems: usize,
    name: &str,
) -> Result<Vec<f32>, HfError> {
    const PAR_MIN_ELEMS: usize = 16_384;
    let out = match dtype {
        "BF16" => bf16_bytes_to_f32(raw)?,
        "F16" => {
            if !raw.len().is_multiple_of(2) {
                return Err(HfError::InvalidShape(format!(
                    "odd F16 byte length {} for {name}",
                    raw.len()
                )));
            }
            let pairs = raw.as_chunks::<2>().0;
            if pairs.len() >= PAR_MIN_ELEMS {
                pairs
                    .par_iter()
                    .map(|&b| f16::from_bits(u16::from_le_bytes(b)).to_f32())
                    .collect()
            } else {
                pairs
                    .iter()
                    .map(|&b| f16::from_bits(u16::from_le_bytes(b)).to_f32())
                    .collect()
            }
        }
        "F32" => {
            if !raw.len().is_multiple_of(4) {
                return Err(HfError::InvalidShape(format!(
                    "F32 byte length {} not divisible by 4 for {name}",
                    raw.len()
                )));
            }
            let quads = raw.as_chunks::<4>().0;
            if quads.len() >= PAR_MIN_ELEMS {
                quads.par_iter().map(|&b| f32::from_le_bytes(b)).collect()
            } else {
                quads.iter().map(|&b| f32::from_le_bytes(b)).collect()
            }
        }
        "F8_E4M3" => {
            let lut = fp8_e4m3fn_lut();
            if raw.len() >= PAR_MIN_ELEMS {
                raw.par_iter().map(|&b| lut[usize::from(b)]).collect()
            } else {
                raw.iter().map(|&b| lut[usize::from(b)]).collect()
            }
        }
        other => {
            return Err(HfError::UnsupportedDtype(format!(
                "unsupported safetensors float dtype {other:?} for {name}"
            )));
        }
    };
    if out.len() != expected_elems {
        return Err(HfError::InvalidShape(format!(
            "tensor {name} decoded element count {} != expected {expected_elems}",
            out.len()
        )));
    }
    Ok(out)
}

/// Decodes raw safetensors float payload (`BF16`, `F16`, `F32`, `F8_E4M3`) into IEEE-754 FP16 bits,
/// rejecting non-finite source values or FP16 overflow.
///
/// # Errors
///
/// Returns [`HfError::NonFinite`], [`HfError::UnsupportedDtype`], or [`HfError::InvalidShape`].
pub fn decode_safetensors_to_f16_bytes_checked(
    raw: &[u8],
    dtype: &str,
    expected_elems: usize,
    name: &str,
) -> Result<Vec<u8>, HfError> {
    let f32_vals = decode_safetensors_f32(raw, dtype, expected_elems, name)?;
    let mut out = Vec::with_capacity(f32_vals.len() * 2);
    for &v in &f32_vals {
        if !v.is_finite() {
            return Err(HfError::NonFinite(format!(
                "non-finite value in source tensor {name}"
            )));
        }
        let h = f16::from_f32(v);
        if !h.is_finite() {
            return Err(HfError::NonFinite(format!(
                "FP16 overflow in tensor {name} (value={v})"
            )));
        }
        out.extend_from_slice(&h.to_bits().to_le_bytes());
    }
    Ok(out)
}

/// A tensor payload descriptor passed to [`write_safetensors`].
#[derive(Debug, Clone)]
pub struct SafetensorsOutputTensor<'a> {
    /// Safetensors dtype tag (`"F16"`, `"F32"`, `"I32"`, `"I64"`, `"U8"`, etc.).
    pub dtype: &'static str,
    /// Logical tensor dimensions.
    pub shape: Vec<usize>,
    /// Raw little-endian tensor bytes.
    pub data: &'a [u8],
}

/// Writes a standard `.safetensors` file atomically (`<name>.tmp` -> rename) with lexically
/// sorted tensor keys and an 8-byte space-padded compact JSON header.
///
/// # Errors
///
/// Returns [`HfError::Io`] or [`HfError::Json`].
pub fn write_safetensors(
    path: impl AsRef<Path>,
    tensors: &BTreeMap<String, SafetensorsOutputTensor<'_>>,
    metadata: Option<&BTreeMap<String, String>>,
) -> Result<u64, HfError> {
    let path = path.as_ref();
    let mut header_json = String::from("{");
    let mut first_entry = true;

    if let Some(meta) = metadata {
        if !meta.is_empty() {
            header_json.push_str("\"__metadata__\":");
            header_json.push_str(&serde_json::to_string(meta)?);
            first_entry = false;
        }
    }

    #[derive(serde::Serialize)]
    struct HeaderEntry<'a> {
        dtype: &'a str,
        shape: &'a [usize],
        data_offsets: [u64; 2],
    }

    let mut offset = 0u64;
    for (name, tensor) in tensors {
        if !first_entry {
            header_json.push(',');
        }
        first_entry = false;
        let len = tensor.data.len() as u64;
        // Typed struct guarantees deterministic key order (`dtype`, `shape`, `data_offsets`)
        // independent of whether `serde_json/preserve_order` is enabled via feature unification.
        let entry = HeaderEntry {
            dtype: tensor.dtype,
            shape: &tensor.shape,
            data_offsets: [offset, offset + len],
        };
        header_json.push_str(&serde_json::to_string(name)?);
        header_json.push(':');
        header_json.push_str(&serde_json::to_string(&entry)?);
        offset += len;
    }
    header_json.push('}');

    let mut hdr_bytes = header_json.into_bytes();
    let pad = (8 - (hdr_bytes.len() % 8)) % 8;
    hdr_bytes.resize(hdr_bytes.len() + pad, b' ');

    let parent = path
        .parent()
        .filter(|p| !p.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent)?;
    let mut tmp = tempfile::Builder::new()
        .prefix(".xedeek-st-")
        .suffix(".tmp")
        .tempfile_in(parent)?;
    {
        let mut f = std::io::BufWriter::new(tmp.as_file_mut());
        f.write_all(&(hdr_bytes.len() as u64).to_le_bytes())?;
        f.write_all(&hdr_bytes)?;
        for tensor in tensors.values() {
            f.write_all(tensor.data)?;
        }
        f.flush()?;
    }
    tmp.persist(path).map_err(|err| HfError::Io(err.error))?;
    Ok(8 + hdr_bytes.len() as u64 + offset)
}

/// Unindexed companion shard emitted by AutoRound 0.18+ (e.g. holding `mtp.*` weights).
pub const EXTRA_TENSORS_FILENAME: &str = "model_extra_tensors.safetensors";

/// Standalone companion MTP shard filename (e.g. Inkling-2-Mini DSpark `mtp.safetensors`).
pub const MTP_TENSORS_FILENAME: &str = "mtp.safetensors";

struct LoadedShard {
    #[cfg(unix)]
    file: File,
    #[cfg(not(unix))]
    file: Mutex<File>,
    header: SafetensorsHeader,
}

impl LoadedShard {
    fn from_open_file(file: File, header: SafetensorsHeader) -> Self {
        Self {
            #[cfg(unix)]
            file,
            #[cfg(not(unix))]
            file: Mutex::new(file),
            header,
        }
    }

    fn tensor_keys(&self) -> impl Iterator<Item = &String> {
        self.header.tensors.keys()
    }

    fn data_base(&self) -> u64 {
        self.header.data_base
    }

    fn tensor_info(&self, name: &str, shard_path: &Path) -> Result<&SafetensorInfo, HfError> {
        self.header.tensors.get(name).ok_or_else(|| {
            HfError::MissingAsset(format!(
                "tensor {name} missing from shard {}",
                shard_path.display()
            ))
        })
    }

    fn read_exact_at(&self, offset: u64, dst: &mut [u8]) -> Result<(), HfError> {
        #[cfg(unix)]
        {
            use std::os::unix::fs::FileExt;
            self.file.read_exact_at(dst, offset)?;
        }
        #[cfg(not(unix))]
        {
            use std::io::{Seek, SeekFrom};
            let mut guard = self
                .file
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.seek(SeekFrom::Start(offset))?;
            guard.read_exact(dst)?;
        }
        Ok(())
    }
}

/// Returns the sibling HuggingFace Hub cache `blobs/` directory when `canonical_model_dir`
/// has the standard `<repo_cache>/snapshots/<rev>` layout (where shards legitimately symlink
/// into `../../blobs/<sha256>`).
fn hf_snapshot_blobs_dir(canonical_model_dir: &Path) -> Option<PathBuf> {
    let snapshots = canonical_model_dir.parent()?;
    if snapshots.file_name().and_then(|s| s.to_str()) != Some("snapshots") {
        return None;
    }
    let blobs = snapshots.parent()?.join("blobs");
    blobs.is_dir().then(|| fs::canonicalize(&blobs).ok())?
}

/// Validates a shard filename from `model.safetensors.index.json` against path traversal,
/// absolute paths, and symlink escapes outside `canonical_model_dir` (or HF cache `blobs/`).
fn resolve_contained_shard_path(
    model_dir: &Path,
    canonical_model_dir: &Path,
    hf_blobs_dir: Option<&Path>,
    rel: &str,
) -> Result<PathBuf, HfError> {
    validate_safe_rel_path(rel)?;
    let candidate = model_dir.join(rel);
    if fs::symlink_metadata(&candidate).is_ok() {
        let canonical = fs::canonicalize(&candidate)?;
        let allowed = canonical.starts_with(canonical_model_dir)
            || hf_blobs_dir.is_some_and(|blobs| canonical.starts_with(blobs));
        if !allowed {
            return Err(HfError::InvalidInput(format!(
                "safetensors shard path {rel:?} escapes model directory {}",
                model_dir.display()
            )));
        }
    }
    Ok(candidate)
}

struct ShardSlot {
    path: PathBuf,
    loaded: OnceLock<LoadedShard>,
    init_lock: Mutex<()>,
}

impl ShardSlot {
    fn lazy(path: PathBuf) -> Self {
        Self {
            path,
            loaded: OnceLock::new(),
            init_lock: Mutex::new(()),
        }
    }

    fn preloaded(path: PathBuf, file: File, header: SafetensorsHeader) -> Self {
        let loaded = OnceLock::new();
        let _ = loaded.set(LoadedShard::from_open_file(file, header));
        Self {
            path,
            loaded,
            init_lock: Mutex::new(()),
        }
    }

    fn path(&self) -> &Path {
        &self.path
    }

    fn get_or_load(&self) -> Result<&LoadedShard, HfError> {
        if let Some(shard) = self.loaded.get() {
            return Ok(shard);
        }
        let _guard = self
            .init_lock
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if let Some(shard) = self.loaded.get() {
            return Ok(shard);
        }
        let mut file = File::open(&self.path)?;
        let header = read_safetensors_header_from_file(&mut file)?;
        let _ = self.loaded.set(LoadedShard::from_open_file(file, header));
        self.loaded.get().ok_or_else(|| {
            HfError::MissingAsset(format!("shard header missing: {}", self.path.display()))
        })
    }
}

/// Lazy sharded or single-file safetensors reader supporting concurrent `rayon` reads.
///
/// Keeps one open `File` descriptor and parsed header per unique `.safetensors` shard in a
/// lock-free [`OnceLock`] so concurrent tensor reads execute direct `pread` syscalls without
/// per-tensor `open`/`close` or mutex contention.
pub struct SafetensorsLoader {
    model_dir: PathBuf,
    shards: Vec<ShardSlot>,
    weight_map: HashMap<String, usize>,
}

impl SafetensorsLoader {
    /// Opens a model directory containing either `model.safetensors.index.json` or `model.safetensors`.
    ///
    /// When `model.safetensors.index.json` is used and `model_extra_tensors.safetensors` is also
    /// present in `model_dir` (e.g. AutoRound `0.18.0` unindexed `mtp.*` weights), its tensors
    /// are merged without overwriting keys already present in the index.
    ///
    /// # Errors
    ///
    /// Returns [`HfError::MissingAsset`], [`HfError::Io`], or [`HfError::Json`].
    pub fn open(model_dir: impl AsRef<Path>) -> Result<Self, HfError> {
        let model_dir = model_dir.as_ref().to_path_buf();
        let index_path = model_dir.join("model.safetensors.index.json");
        let mut shards: Vec<ShardSlot> = Vec::new();
        let mut shard_ids: HashMap<PathBuf, usize> = HashMap::new();
        let mut weight_map: HashMap<String, usize> = if index_path.is_file() {
            let canonical_model_dir = fs::canonicalize(&model_dir)?;
            let hf_blobs_dir = hf_snapshot_blobs_dir(&canonical_model_dir);
            let text = fs::read_to_string(&index_path)?;
            let idx: SafetensorsIndex = serde_json::from_str(&text)?;
            let mut map = HashMap::with_capacity(idx.weight_map.len());
            let mut validated_rels: HashMap<String, PathBuf> = HashMap::new();
            for (k, rel) in idx.weight_map {
                let p = if let Some(existing) = validated_rels.get(&rel) {
                    existing.clone()
                } else {
                    let resolved = resolve_contained_shard_path(
                        &model_dir,
                        &canonical_model_dir,
                        hf_blobs_dir.as_deref(),
                        &rel,
                    )?;
                    validated_rels.insert(rel, resolved.clone());
                    resolved
                };
                let sid = *shard_ids.entry(p.clone()).or_insert_with(|| {
                    let id = shards.len();
                    shards.push(ShardSlot::lazy(p));
                    id
                });
                map.insert(k, sid);
            }
            map
        } else {
            let single = model_dir.join("model.safetensors");
            if !single.is_file() {
                return Err(HfError::MissingAsset(format!(
                    "no model.safetensors or model.safetensors.index.json found in {}",
                    model_dir.display()
                )));
            }
            let mut file = File::open(&single)?;
            let hdr = read_safetensors_header_from_file(&mut file)?;
            let sid = shards.len();
            let map = hdr.tensors.keys().map(|k| (k.clone(), sid)).collect();
            shard_ids.insert(single.clone(), sid);
            shards.push(ShardSlot::preloaded(single, file, hdr));
            map
        };

        let extra = model_dir.join(EXTRA_TENSORS_FILENAME);
        if extra.is_file() {
            let mut file = File::open(&extra)?;
            let hdr = read_safetensors_header_from_file(&mut file)?;
            let sid = if let Some(&existing) = shard_ids.get(&extra) {
                existing
            } else {
                let id = shards.len();
                shard_ids.insert(extra.clone(), id);
                shards.push(ShardSlot::preloaded(extra, file, hdr));
                id
            };
            let loaded_extra = shards[sid].get_or_load()?;
            for key in loaded_extra.tensor_keys() {
                weight_map.entry(key.clone()).or_insert(sid);
            }
        }

        Ok(Self {
            model_dir,
            shards,
            weight_map,
        })
    }

    /// Opens a single `.safetensors` file directly (e.g. `mtp.safetensors` or test fixtures).
    ///
    /// # Errors
    ///
    /// Returns [`HfError::MissingAsset`], [`HfError::Io`], or [`HfError::Json`].
    pub fn open_single_file(path: impl AsRef<Path>) -> Result<Self, HfError> {
        let path = path.as_ref().to_path_buf();
        if !path.is_file() {
            return Err(HfError::MissingAsset(format!(
                "missing safetensors file {}",
                path.display()
            )));
        }
        let mut file = File::open(&path)?;
        let hdr = read_safetensors_header_from_file(&mut file)?;
        let weight_map = hdr.tensors.keys().map(|k| (k.clone(), 0usize)).collect();
        let model_dir = path
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."))
            .to_path_buf();
        Ok(Self {
            model_dir,
            shards: vec![ShardSlot::preloaded(path, file, hdr)],
            weight_map,
        })
    }

    /// Opens either a HuggingFace checkpoint directory or a single `.safetensors` file.
    ///
    /// # Errors
    ///
    /// Returns [`HfError::MissingAsset`], [`HfError::Io`], or [`HfError::Json`].
    pub fn open_path(path: impl AsRef<Path>) -> Result<Self, HfError> {
        let path = path.as_ref();
        if path.is_file() {
            Self::open_single_file(path)
        } else {
            Self::open(path)
        }
    }

    fn resolve_tensor(
        &self,
        name: &str,
    ) -> Result<(&ShardSlot, &LoadedShard, &SafetensorInfo), HfError> {
        let &sid = self
            .weight_map
            .get(name)
            .ok_or_else(|| HfError::MissingAsset(format!("missing safetensor {name}")))?;
        let slot = &self.shards[sid];
        let loaded = slot.get_or_load()?;
        let info = loaded.tensor_info(name, slot.path())?;
        Ok((slot, loaded, info))
    }

    /// Returns the absolute file byte span for `name` (used for zero-copy mmap of PLE shards).
    ///
    /// # Errors
    ///
    /// Returns [`HfError::MissingAsset`], [`HfError::InvalidShape`], or [`HfError::Io`].
    pub fn tensor_file_span(&self, name: &str) -> Result<TensorFileSpan, HfError> {
        let (slot, loaded, info) = self.resolve_tensor(name)?;
        let byte_offset = loaded
            .data_base()
            .checked_add(info.data_offsets[0])
            .ok_or_else(|| HfError::InvalidShape(format!("offset overflow for {name}")))?;
        let byte_len = info.byte_len();
        Ok(TensorFileSpan {
            path: slot.path().to_path_buf(),
            byte_offset,
            byte_len,
            info: info.clone(),
        })
    }

    /// Root model directory backing this loader.
    #[must_use]
    pub fn model_dir(&self) -> &Path {
        &self.model_dir
    }

    /// Returns `true` if `name` is present in the checkpoint.
    #[must_use]
    pub fn has(&self, name: &str) -> bool {
        self.weight_map.contains_key(name)
    }

    /// Returns the first candidate tensor name present in the checkpoint.
    #[must_use]
    pub fn find_first<'a>(&self, candidates: &[&'a str]) -> Option<&'a str> {
        candidates.iter().copied().find(|&c| self.has(c))
    }

    /// Returns all tensor names present in the checkpoint in sorted order.
    #[must_use]
    pub fn tensor_names(&self) -> Vec<String> {
        let mut names: Vec<String> = self.weight_map.keys().cloned().collect();
        names.sort_unstable();
        names
    }

    /// Returns metadata for `name`, loading and caching its shard header on first access.
    ///
    /// # Errors
    ///
    /// Returns [`HfError::MissingAsset`] or [`HfError::Io`].
    pub fn tensor_info(&self, name: &str) -> Result<(PathBuf, u64, SafetensorInfo), HfError> {
        let (slot, loaded, info) = self.resolve_tensor(name)?;
        Ok((slot.path().to_path_buf(), loaded.data_base(), info.clone()))
    }

    /// Reads raw payload bytes plus [`SafetensorInfo`] for `name`.
    ///
    /// # Errors
    ///
    /// Returns [`HfError::MissingAsset`] or [`HfError::Io`].
    pub fn load_raw_bytes(&self, name: &str) -> Result<(SafetensorInfo, Vec<u8>), HfError> {
        let (_, loaded, info) = self.resolve_tensor(name)?;
        let len = usize::try_from(info.byte_len())
            .map_err(|_| HfError::InvalidShape(format!("tensor {name} byte_len exceeds usize")))?;
        let mut buf = vec![0u8; len];
        let offset = loaded
            .data_base()
            .checked_add(info.data_offsets[0])
            .ok_or_else(|| HfError::InvalidShape(format!("offset overflow for {name}")))?;
        loaded.read_exact_at(offset, &mut buf)?;
        Ok((info.clone(), buf))
    }

    /// Reads raw payload bytes directly into a `Vec<u32>` (little-endian) for `I32`/`U32` tensors
    /// with zero intermediate `Vec<u8>` copy.
    ///
    /// # Errors
    ///
    /// Returns [`HfError::MissingAsset`], [`HfError::UnsupportedDtype`], [`HfError::InvalidShape`], or [`HfError::Io`].
    pub fn load_u32_words(&self, name: &str) -> Result<(SafetensorInfo, Vec<u32>), HfError> {
        let (_, loaded, info) = self.resolve_tensor(name)?;
        if info.dtype != "I32" && info.dtype != "U32" {
            return Err(HfError::UnsupportedDtype(format!(
                "expected I32/U32 for {name}, got {:?}",
                info.dtype
            )));
        }
        let len = usize::try_from(info.byte_len())
            .map_err(|_| HfError::InvalidShape(format!("tensor {name} byte_len exceeds usize")))?;
        if !len.is_multiple_of(4) {
            return Err(HfError::InvalidShape(format!(
                "I32/U32 byte length {len} not divisible by 4 for {name}"
            )));
        }
        let mut buf = vec![0u32; len / 4];
        let offset = loaded
            .data_base()
            .checked_add(info.data_offsets[0])
            .ok_or_else(|| HfError::InvalidShape(format!("offset overflow for {name}")))?;
        loaded.read_exact_at(offset, bytemuck::cast_slice_mut(&mut buf))?;
        #[cfg(target_endian = "big")]
        for w in &mut buf {
            *w = u32::from_le(*w);
        }
        Ok((info.clone(), buf))
    }

    /// Reads raw payload bytes directly into a `Vec<u16>` (little-endian) for `F16`/`BF16`/`I16`/`U16`
    /// tensors with zero intermediate `Vec<u8>` copy.
    ///
    /// # Errors
    ///
    /// Returns [`HfError::MissingAsset`], [`HfError::InvalidShape`], or [`HfError::Io`].
    pub fn load_u16_words(&self, name: &str) -> Result<(SafetensorInfo, Vec<u16>), HfError> {
        let (_, loaded, info) = self.resolve_tensor(name)?;
        let len = usize::try_from(info.byte_len())
            .map_err(|_| HfError::InvalidShape(format!("tensor {name} byte_len exceeds usize")))?;
        if !len.is_multiple_of(2) {
            return Err(HfError::InvalidShape(format!(
                "16-bit byte length {len} not divisible by 2 for {name}"
            )));
        }
        let mut buf = vec![0u16; len / 2];
        let offset = loaded
            .data_base()
            .checked_add(info.data_offsets[0])
            .ok_or_else(|| HfError::InvalidShape(format!("offset overflow for {name}")))?;
        loaded.read_exact_at(offset, bytemuck::cast_slice_mut(&mut buf))?;
        #[cfg(target_endian = "big")]
        for w in &mut buf {
            *w = u16::from_le(*w);
        }
        Ok((info.clone(), buf))
    }

    /// Reads a byte sub-range `[rel_offset..rel_offset + dst.len()]` of tensor `name` directly
    /// from its cached shard descriptor without loading the entire tensor.
    ///
    /// # Errors
    ///
    /// Returns [`HfError::MissingAsset`], [`HfError::InvalidShape`], or [`HfError::Io`].
    pub fn read_tensor_range(
        &self,
        name: &str,
        rel_offset: u64,
        dst: &mut [u8],
    ) -> Result<(), HfError> {
        let (_, loaded, info) = self.resolve_tensor(name)?;
        let end = rel_offset
            .checked_add(dst.len() as u64)
            .ok_or_else(|| HfError::InvalidShape(format!("range overflow for {name}")))?;
        if end > info.byte_len() {
            return Err(HfError::InvalidShape(format!(
                "range end {end} exceeds byte_len {} for {name}",
                info.byte_len()
            )));
        }
        let offset = loaded
            .data_base()
            .checked_add(info.data_offsets[0])
            .and_then(|base| base.checked_add(rel_offset))
            .ok_or_else(|| HfError::InvalidShape(format!("offset overflow for {name}")))?;
        loaded.read_exact_at(offset, dst)
    }

    /// Loads `name` decoded as `Vec<f32>` along with its shape.
    ///
    /// # Errors
    ///
    /// Returns [`HfError`] on missing tensor, I/O error, or unsupported dtype.
    pub fn load_f32(&self, name: &str) -> Result<(Vec<usize>, Vec<f32>), HfError> {
        let (info, raw) = self.load_raw_bytes(name)?;
        let expected_elems = info.checked_numel()?;
        let vals = decode_safetensors_f32(&raw, &info.dtype, expected_elems, name)?;
        Ok((info.shape, vals))
    }

    /// Loads a byte-typed tensor (`U8`, `I8`, `F8_E4M3`, `F8_E5M2`, `F4`, `E2M1`).
    ///
    /// # Errors
    ///
    /// Returns [`HfError::UnsupportedDtype`] if the tensor is not byte-packed.
    pub fn load_u8(&self, name: &str) -> Result<(Vec<usize>, Vec<u8>), HfError> {
        let (info, raw) = self.load_raw_bytes(name)?;
        match info.dtype.as_str() {
            "U8" | "I8" | "F8_E4M3" | "F8_E5M2" | "F4" | "E2M1" => Ok((info.shape, raw)),
            other => Err(HfError::UnsupportedDtype(format!(
                "unsupported byte dtype {other:?} for {name}"
            ))),
        }
    }

    /// Loads an integer tensor (`I64`, `I32`, `U32`, `I16`, `U16`) widened to `Vec<i64>`.
    ///
    /// # Errors
    ///
    /// Returns [`HfError::UnsupportedDtype`] or [`HfError::InvalidShape`].
    pub fn load_i64(&self, name: &str) -> Result<(Vec<usize>, Vec<i64>), HfError> {
        let (info, raw) = self.load_raw_bytes(name)?;
        let vals = match info.dtype.as_str() {
            "I64" => raw
                .as_chunks::<8>()
                .0
                .iter()
                .map(|&b| i64::from_le_bytes(b))
                .collect(),
            "I32" => raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&b| i64::from(i32::from_le_bytes(b)))
                .collect(),
            "U32" => raw
                .as_chunks::<4>()
                .0
                .iter()
                .map(|&b| i64::from(u32::from_le_bytes(b)))
                .collect(),
            "I16" => raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&b| i64::from(i16::from_le_bytes(b)))
                .collect(),
            "U16" => raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&b| i64::from(u16::from_le_bytes(b)))
                .collect(),
            other => {
                return Err(HfError::UnsupportedDtype(format!(
                    "unsupported int dtype {other:?} for {name}"
                )));
            }
        };
        Ok((info.shape, vals))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn open_merges_unindexed_model_extra_tensors_without_overwriting_indexed_keys() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let dir = tmp.path();

        let indexed_vals = [1.0f32, 2.0, 3.0, 4.0];
        let extra_override_vals = [99.0f32, 99.0, 99.0, 99.0];
        let mtp_vals = [5.0f32, 6.0];

        let mut shard1 = BTreeMap::new();
        shard1.insert(
            "model.embed_tokens.weight".to_owned(),
            SafetensorsOutputTensor {
                dtype: "F32",
                shape: vec![2, 2],
                data: bytemuck::cast_slice(&indexed_vals),
            },
        );
        write_safetensors(dir.join("model-00001-of-00001.safetensors"), &shard1, None)
            .expect("write shard1");

        let mut extra = BTreeMap::new();
        extra.insert(
            "model.embed_tokens.weight".to_owned(),
            SafetensorsOutputTensor {
                dtype: "F32",
                shape: vec![2, 2],
                data: bytemuck::cast_slice(&extra_override_vals),
            },
        );
        extra.insert(
            "mtp.pre_fc_norm_embedding.weight".to_owned(),
            SafetensorsOutputTensor {
                dtype: "F32",
                shape: vec![2],
                data: bytemuck::cast_slice(&mtp_vals),
            },
        );
        write_safetensors(dir.join(EXTRA_TENSORS_FILENAME), &extra, None).expect("write extra");

        let index_json = serde_json::json!({
            "weight_map": {
                "model.embed_tokens.weight": "model-00001-of-00001.safetensors"
            }
        });
        fs::write(
            dir.join("model.safetensors.index.json"),
            serde_json::to_vec(&index_json).expect("serialize index"),
        )
        .expect("write index");

        let loader = SafetensorsLoader::open(dir).expect("open loader");
        assert!(loader.has("model.embed_tokens.weight"));
        assert!(loader.has("mtp.pre_fc_norm_embedding.weight"));

        let (_, got_embed) = loader
            .load_f32("model.embed_tokens.weight")
            .expect("load indexed");
        assert_eq!(got_embed, indexed_vals);

        let (mtp_sh, got_mtp) = loader
            .load_f32("mtp.pre_fc_norm_embedding.weight")
            .expect("load extra mtp");
        assert_eq!(mtp_sh, vec![2]);
        assert_eq!(got_mtp, mtp_vals);
        let span = loader
            .tensor_file_span("mtp.pre_fc_norm_embedding.weight")
            .expect("span");
        assert_eq!(
            span.path.file_name().and_then(|s| s.to_str()),
            Some(EXTRA_TENSORS_FILENAME)
        );
        assert_eq!(span.byte_len, 8);
    }

    #[test]
    fn open_rejects_index_path_traversal_and_absolute_paths() {
        let tmp = tempfile::tempdir().expect("tempdir");
        let dir = tmp.path();

        let rel_escape = serde_json::json!({
            "weight_map": { "w": "../secret.safetensors" }
        });
        fs::write(
            dir.join("model.safetensors.index.json"),
            serde_json::to_vec(&rel_escape).expect("serialize"),
        )
        .expect("write");
        let err = SafetensorsLoader::open(dir)
            .err()
            .expect("must reject relative traversal");
        assert!(matches!(err, HfError::InvalidInput(_)));

        let abs_escape = serde_json::json!({
            "weight_map": { "w": "/etc/passwd" }
        });
        fs::write(
            dir.join("model.safetensors.index.json"),
            serde_json::to_vec(&abs_escape).expect("serialize"),
        )
        .expect("write");
        let err = SafetensorsLoader::open(dir)
            .err()
            .expect("must reject absolute path");
        assert!(matches!(err, HfError::InvalidInput(_)));
    }

    #[cfg(unix)]
    #[test]
    fn open_rejects_symlink_escape_but_allows_hf_cache_blob_symlink() {
        use std::os::unix::fs::symlink;

        let tmp = tempfile::tempdir().expect("tempdir");
        let outside = tmp.path().join("outside.safetensors");
        let vals = [1.0f32, 2.0];
        let mut map = BTreeMap::new();
        map.insert(
            "w".to_owned(),
            SafetensorsOutputTensor {
                dtype: "F32",
                shape: vec![2],
                data: bytemuck::cast_slice(&vals),
            },
        );
        write_safetensors(&outside, &map, None).expect("write outside");

        let model_dir = tmp.path().join("model");
        fs::create_dir_all(&model_dir).expect("mkdir");
        symlink(&outside, model_dir.join("evil.safetensors")).expect("symlink");
        fs::write(
            model_dir.join("model.safetensors.index.json"),
            serde_json::to_vec(&serde_json::json!({
                "weight_map": { "w": "evil.safetensors" }
            }))
            .expect("serialize"),
        )
        .expect("write index");
        let err = SafetensorsLoader::open(&model_dir)
            .err()
            .expect("must reject symlink outside model_dir");
        assert!(matches!(err, HfError::InvalidInput(_)));

        // Standard HuggingFace Hub cache layout: <repo>/snapshots/<rev>/shard -> ../../blobs/<hash>
        let repo_cache = tmp.path().join("models--org--demo");
        let blobs_dir = repo_cache.join("blobs");
        let snap_dir = repo_cache.join("snapshots").join("rev1");
        fs::create_dir_all(&blobs_dir).expect("mkdir blobs");
        fs::create_dir_all(&snap_dir).expect("mkdir snap");
        let blob_file = blobs_dir.join("deadbeef");
        write_safetensors(&blob_file, &map, None).expect("write blob");
        symlink("../../blobs/deadbeef", snap_dir.join("model.safetensors")).expect("hf symlink");
        fs::write(
            snap_dir.join("model.safetensors.index.json"),
            serde_json::to_vec(&serde_json::json!({
                "weight_map": { "w": "model.safetensors" }
            }))
            .expect("serialize"),
        )
        .expect("write snap index");
        let loader = SafetensorsLoader::open(&snap_dir).expect("HF cache blob symlink allowed");
        let (_, loaded) = loader.load_f32("w").expect("load tensor");
        assert_eq!(loaded, vals);
    }

    #[test]
    fn read_header_rejects_oom_bomb_offsets_beyond_eof_and_shape_overflow() {
        let tmp = tempfile::tempdir().expect("tempdir");

        // 1 KB safetensors claiming a 100 GB payload offset -> rejected before allocation.
        let bomb_path = tmp.path().join("bomb.safetensors");
        let bomb_hdr =
            br#"{"w":{"dtype":"U8","shape":[100000000000],"data_offsets":[0,100000000000]}}"#;
        let mut bomb_bytes = Vec::new();
        bomb_bytes.extend_from_slice(&(bomb_hdr.len() as u64).to_le_bytes());
        bomb_bytes.extend_from_slice(bomb_hdr);
        fs::write(&bomb_path, &bomb_bytes).expect("write bomb");
        let err = read_safetensors_header(&bomb_path).expect_err("must reject offset beyond EOF");
        assert!(matches!(err, HfError::InvalidInput(_)));

        // Malicious shape whose product overflows usize -> rejected at parse time and in checked_numel.
        let overflow_hdr = format!(
            r#"{{"w":{{"dtype":"U8","shape":[{},2],"data_offsets":[0,0]}}}}"#,
            usize::MAX
        );
        let err = parse_safetensors_header_bytes(overflow_hdr.as_bytes(), 64)
            .expect_err("must reject shape overflow");
        assert!(matches!(err, HfError::InvalidShape(_)));

        let info = SafetensorInfo {
            dtype: "U8".to_owned(),
            shape: vec![usize::MAX, 2],
            data_offsets: [0, 0],
        };
        assert!(matches!(
            info.checked_numel(),
            Err(HfError::InvalidShape(_))
        ));
        assert_eq!(info.numel(), usize::MAX);
    }
}
