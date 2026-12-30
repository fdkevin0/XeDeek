//! Pure safe-Rust GGUF v2/v3 single-file and split-shard parser (`FileExt::read_exact_at`).
//!
//! Enforces `#![forbid(unsafe_code)]`, strict header/array/string DoS bounds, power-of-two
//! `general.alignment` (default `32`), symlink containment on split shards, and `< 4 MiB`
//! row-slice streaming reads via `pread`.

pub mod config;
pub mod dequant;
pub mod dequant_3bit;
pub mod dtype_scan;
pub mod extras;
pub mod mla_gdn;
pub mod mxfp4;
pub mod repack_lowbit;
pub mod resolve;
pub mod shards;
pub mod types;

pub use shards::*;
pub use types::*;

use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::io::{BufReader, Read};
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

use crate::quant_ext::align_up_u64;
use crate::HfError;

struct GgufShard {
    file: File,
    file_len: u64,
    version: u32,
    alignment: u64,
    header_end: u64,
    data_base: u64,
    metadata: BTreeMap<String, GgufValue>,
    tensors: HashMap<String, GgufTensorInfo>,
}

struct CountingReader<R> {
    inner: R,
    pos: u64,
    limit: u64,
}

impl<R: Read> CountingReader<R> {
    fn new(inner: R, limit: u64) -> Self {
        Self {
            inner,
            pos: 0,
            limit,
        }
    }

    fn remaining(&self) -> u64 {
        self.limit.saturating_sub(self.pos)
    }

    fn read_exact(&mut self, buf: &mut [u8]) -> Result<(), HfError> {
        let n = buf.len() as u64;
        if n > self.remaining() {
            return Err(HfError::InvalidInput(format!(
                "unexpected EOF in GGUF header at offset {} (needed {n} B, file_len={})",
                self.pos, self.limit
            )));
        }
        self.inner.read_exact(buf)?;
        self.pos += n;
        Ok(())
    }

    fn read_u8(&mut self) -> Result<u8, HfError> {
        let mut b = [0u8; 1];
        self.read_exact(&mut b)?;
        Ok(b[0])
    }

    fn read_u16(&mut self) -> Result<u16, HfError> {
        let mut b = [0u8; 2];
        self.read_exact(&mut b)?;
        Ok(u16::from_le_bytes(b))
    }

    fn read_u32(&mut self) -> Result<u32, HfError> {
        let mut b = [0u8; 4];
        self.read_exact(&mut b)?;
        Ok(u32::from_le_bytes(b))
    }

    fn read_u64(&mut self) -> Result<u64, HfError> {
        let mut b = [0u8; 8];
        self.read_exact(&mut b)?;
        Ok(u64::from_le_bytes(b))
    }

    fn read_bool(&mut self) -> Result<bool, HfError> {
        match self.read_u8()? {
            0 => Ok(false),
            1 => Ok(true),
            other => Err(HfError::InvalidInput(format!(
                "invalid GGUF bool byte 0x{other:02x} (expected 0 or 1)"
            ))),
        }
    }

    fn read_string(&mut self) -> Result<String, HfError> {
        let len = self.read_u64()?;
        if len > MAX_STRING_LEN {
            return Err(HfError::InvalidInput(format!(
                "GGUF string length {len} exceeds {MAX_STRING_LEN} B safety cap"
            )));
        }
        if len > self.remaining() {
            return Err(HfError::InvalidInput(format!(
                "GGUF string length {len} exceeds remaining file bytes {}",
                self.remaining()
            )));
        }
        let mut bytes = vec![0u8; len as usize];
        self.read_exact(&mut bytes)?;
        String::from_utf8(bytes)
            .map_err(|e| HfError::InvalidInput(format!("invalid UTF-8 in GGUF string: {e}")))
    }

    fn read_value(&mut self, vtype: u32) -> Result<GgufValue, HfError> {
        match vtype {
            0 => Ok(GgufValue::U8(self.read_u8()?)),
            1 => Ok(GgufValue::I8(self.read_u8()? as i8)),
            2 => Ok(GgufValue::U16(self.read_u16()?)),
            3 => Ok(GgufValue::I16(self.read_u16()? as i16)),
            4 => Ok(GgufValue::U32(self.read_u32()?)),
            5 => Ok(GgufValue::I32(self.read_u32()? as i32)),
            6 => Ok(GgufValue::F32(f32::from_bits(self.read_u32()?))),
            7 => Ok(GgufValue::Bool(self.read_bool()?)),
            8 => Ok(GgufValue::String(self.read_string()?)),
            9 => Ok(GgufValue::Array(self.read_array()?)),
            10 => Ok(GgufValue::U64(self.read_u64()?)),
            11 => Ok(GgufValue::I64(self.read_u64()? as i64)),
            12 => Ok(GgufValue::F64(f64::from_bits(self.read_u64()?))),
            other => Err(HfError::InvalidInput(format!(
                "unknown GGUF metadata value type {other}"
            ))),
        }
    }

    fn ensure_array_budget(&self, count: u64, min_elem_bytes: u64) -> Result<usize, HfError> {
        if count > MAX_ARRAY_LEN {
            return Err(HfError::InvalidInput(format!(
                "GGUF array length {count} exceeds {MAX_ARRAY_LEN} element safety cap"
            )));
        }
        let min_bytes = count
            .checked_mul(min_elem_bytes)
            .ok_or_else(|| HfError::InvalidInput("GGUF array byte length overflow".into()))?;
        if min_bytes > self.remaining() {
            return Err(HfError::InvalidInput(format!(
                "GGUF array requires at least {min_bytes} B, only {} B remain in file",
                self.remaining()
            )));
        }
        usize::try_from(count)
            .map_err(|_| HfError::InvalidInput("GGUF array length exceeds usize".into()))
    }

    fn read_typed_array<T>(
        &mut self,
        count: u64,
        elem_bytes: u64,
        mut read_one: impl FnMut(&mut Self) -> Result<T, HfError>,
    ) -> Result<Vec<T>, HfError> {
        let n = self.ensure_array_budget(count, elem_bytes)?;
        let mut v = Vec::with_capacity(n);
        for _ in 0..n {
            v.push(read_one(self)?);
        }
        Ok(v)
    }

    fn read_array(&mut self) -> Result<GgufArray, HfError> {
        let elem_type = self.read_u32()?;
        let count = self.read_u64()?;
        match elem_type {
            0 => {
                let n = self.ensure_array_budget(count, 1)?;
                let mut v = vec![0u8; n];
                self.read_exact(&mut v)?;
                Ok(GgufArray::U8(v))
            }
            1 => {
                let n = self.ensure_array_budget(count, 1)?;
                let mut raw = vec![0u8; n];
                self.read_exact(&mut raw)?;
                Ok(GgufArray::I8(raw.into_iter().map(|b| b as i8).collect()))
            }
            2 => Ok(GgufArray::U16(self.read_typed_array(
                count,
                2,
                Self::read_u16,
            )?)),
            3 => {
                Ok(GgufArray::I16(self.read_typed_array(count, 2, |r| {
                    Ok(r.read_u16()? as i16)
                })?))
            }
            4 => Ok(GgufArray::U32(self.read_typed_array(
                count,
                4,
                Self::read_u32,
            )?)),
            5 => {
                Ok(GgufArray::I32(self.read_typed_array(count, 4, |r| {
                    Ok(r.read_u32()? as i32)
                })?))
            }
            6 => Ok(GgufArray::F32(self.read_typed_array(count, 4, |r| {
                Ok(f32::from_bits(r.read_u32()?))
            })?)),
            7 => Ok(GgufArray::Bool(self.read_typed_array(
                count,
                1,
                Self::read_bool,
            )?)),
            8 => Ok(GgufArray::String(self.read_typed_array(
                count,
                8,
                Self::read_string,
            )?)),
            9 => Err(HfError::InvalidInput(
                "nested GGUF_TYPE_ARRAY inside GGUF_TYPE_ARRAY is unsupported".into(),
            )),
            10 => Ok(GgufArray::U64(self.read_typed_array(
                count,
                8,
                Self::read_u64,
            )?)),
            11 => {
                Ok(GgufArray::I64(self.read_typed_array(count, 8, |r| {
                    Ok(r.read_u64()? as i64)
                })?))
            }
            12 => Ok(GgufArray::F64(self.read_typed_array(count, 8, |r| {
                Ok(f64::from_bits(r.read_u64()?))
            })?)),
            other => Err(HfError::InvalidInput(format!(
                "unknown GGUF array element type {other}"
            ))),
        }
    }
}

fn read_gguf_header<R: Read>(
    rdr: &mut CountingReader<R>,
    path: &Path,
) -> Result<(u32, u64, u64), HfError> {
    let mut magic = [0u8; 4];
    rdr.read_exact(&mut magic)?;
    if magic != GGUF_MAGIC {
        return Err(HfError::InvalidInput(format!(
            "{} is not a GGUF file (bad magic {magic:?})",
            path.display()
        )));
    }
    let version = rdr.read_u32()?;
    if version == 2u32.swap_bytes() || version == 3u32.swap_bytes() {
        return Err(HfError::InvalidInput(format!(
            "big-endian GGUF v{} is unsupported on little-endian hosts ({})",
            version.swap_bytes(),
            path.display()
        )));
    }
    if !matches!(version, 2 | 3) {
        return Err(HfError::InvalidInput(format!(
            "unsupported GGUF version {version} in {} (expected v2 or v3)",
            path.display()
        )));
    }

    let tensor_count = rdr.read_u64()?;
    if tensor_count > MAX_TENSOR_COUNT {
        return Err(HfError::InvalidInput(format!(
            "GGUF tensor_count {tensor_count} exceeds {MAX_TENSOR_COUNT} safety cap"
        )));
    }
    let kv_count = rdr.read_u64()?;
    if kv_count > MAX_KV_COUNT {
        return Err(HfError::InvalidInput(format!(
            "GGUF metadata_kv_count {kv_count} exceeds {MAX_KV_COUNT} safety cap"
        )));
    }
    // Each KV entry takes at least 8 (key len) + 4 (type) + 1 (val) = 13 bytes.
    if kv_count.saturating_mul(13) > rdr.remaining() {
        return Err(HfError::InvalidInput(format!(
            "GGUF kv_count {kv_count} exceeds remaining file size in {}",
            path.display()
        )));
    }
    Ok((version, tensor_count, kv_count))
}

fn read_gguf_metadata_and_alignment<R: Read>(
    rdr: &mut CountingReader<R>,
    kv_count: u64,
    path: &Path,
) -> Result<(BTreeMap<String, GgufValue>, u64), HfError> {
    let mut metadata = BTreeMap::new();
    for _ in 0..kv_count {
        let key = rdr.read_string()?;
        if key.is_empty() {
            return Err(HfError::InvalidInput("empty GGUF metadata key".into()));
        }
        let vtype = rdr.read_u32()?;
        let val = rdr.read_value(vtype)?;
        if metadata.insert(key.clone(), val).is_some() {
            return Err(HfError::InvalidInput(format!(
                "duplicate GGUF metadata key `{key}` in {}",
                path.display()
            )));
        }
    }

    let alignment = match metadata.get("general.alignment") {
        Some(v) => {
            let a = v.as_u64().ok_or_else(|| {
                HfError::InvalidInput("GGUF `general.alignment` must be an unsigned integer".into())
            })?;
            if a == 0 || !a.is_power_of_two() || a > MAX_GGUF_ALIGNMENT {
                return Err(HfError::InvalidInput(format!(
                    "GGUF `general.alignment`={a} must be a non-zero power of two <= {MAX_GGUF_ALIGNMENT}"
                )));
            }
            a
        }
        None => DEFAULT_GGUF_ALIGNMENT,
    };
    Ok((metadata, alignment))
}

type RawGgufTensorEntry = (String, Vec<u64>, GgmlType, u64);

fn read_gguf_tensor_entries<R: Read>(
    rdr: &mut CountingReader<R>,
    tensor_count: u64,
    path: &Path,
) -> Result<Vec<RawGgufTensorEntry>, HfError> {
    // Each tensor descriptor requires at least 8 (name len) + 4 (n_dims) + 8 (ne0) + 4 (type) + 8 (off) = 32 B.
    if tensor_count.saturating_mul(32) > rdr.remaining() {
        return Err(HfError::InvalidInput(format!(
            "GGUF tensor_count {tensor_count} exceeds remaining file size in {}",
            path.display()
        )));
    }

    let mut raw_tensors = Vec::with_capacity(tensor_count as usize);
    for _ in 0..tensor_count {
        let name = rdr.read_string()?;
        if name.is_empty() {
            return Err(HfError::InvalidInput("empty GGUF tensor name".into()));
        }
        let n_dims = rdr.read_u32()?;
        if !(1..=4).contains(&n_dims) {
            return Err(HfError::InvalidShape(format!(
                "GGUF tensor `{name}` has invalid n_dims={n_dims} (expected 1..=4)"
            )));
        }
        let mut dims = Vec::with_capacity(n_dims as usize);
        for _ in 0..n_dims {
            let d = rdr.read_u64()?;
            if d == 0 {
                return Err(HfError::InvalidShape(format!(
                    "GGUF tensor `{name}` has zero dimension"
                )));
            }
            dims.push(d);
        }
        let ggml_type = GgmlType::from_u32(rdr.read_u32()?)?;
        let offset = rdr.read_u64()?;
        raw_tensors.push((name, dims, ggml_type, offset));
    }
    Ok(raw_tensors)
}

fn validate_gguf_tensor_map(
    raw_tensors: Vec<RawGgufTensorEntry>,
    data_base: u64,
    file_len: u64,
    path: &Path,
) -> Result<HashMap<String, GgufTensorInfo>, HfError> {
    let mut tensors = HashMap::with_capacity(raw_tensors.len());
    for (name, dims, ggml_type, offset) in raw_tensors {
        let row_b_u64 = ggml_type.row_bytes(dims[0], &name)?;
        let rows_u64 = dims[1..]
            .iter()
            .copied()
            .try_fold(1u64, u64::checked_mul)
            .ok_or_else(|| HfError::InvalidShape(format!("GGUF tensor `{name}` rows overflow")))?;
        let byte_len = rows_u64.checked_mul(row_b_u64).ok_or_else(|| {
            HfError::InvalidShape(format!("GGUF tensor `{name}` byte_len overflow"))
        })?;
        let abs_end = data_base
            .checked_add(offset)
            .and_then(|s| s.checked_add(byte_len))
            .ok_or_else(|| {
                HfError::InvalidInput(format!("GGUF tensor `{name}` file offset overflow"))
            })?;
        if abs_end > file_len {
            return Err(HfError::InvalidInput(format!(
                "GGUF tensor `{name}` payload end {abs_end} exceeds file length {file_len} in {}",
                path.display()
            )));
        }
        let row_bytes = usize::try_from(row_b_u64)
            .map_err(|_| HfError::InvalidShape(format!("tensor `{name}` row_bytes > usize")))?;
        let total_rows = usize::try_from(rows_u64)
            .map_err(|_| HfError::InvalidShape(format!("tensor `{name}` total_rows > usize")))?;
        let cols = usize::try_from(dims[0])
            .map_err(|_| HfError::InvalidShape(format!("tensor `{name}` ne[0] > usize")))?;
        let info = GgufTensorInfo {
            name: name.clone(),
            dims,
            ggml_type,
            offset,
            byte_len,
            row_bytes,
            total_rows,
            cols,
        };
        if tensors.insert(name.clone(), info).is_some() {
            return Err(HfError::InvalidInput(format!(
                "duplicate GGUF tensor `{name}` in {}",
                path.display()
            )));
        }
    }
    Ok(tensors)
}

fn open_gguf_shard(path: &Path) -> Result<GgufShard, HfError> {
    let file = File::open(path)?;
    let file_len = file.metadata()?.len();
    let mut rdr = CountingReader::new(BufReader::with_capacity(64 * 1024, &file), file_len);

    let (version, tensor_count, kv_count) = read_gguf_header(&mut rdr, path)?;
    let (metadata, alignment) = read_gguf_metadata_and_alignment(&mut rdr, kv_count, path)?;
    let raw_tensors = read_gguf_tensor_entries(&mut rdr, tensor_count, path)?;

    let header_end = rdr.pos;
    let data_base = align_up_u64(header_end, alignment);
    if !raw_tensors.is_empty() && data_base > file_len {
        return Err(HfError::InvalidInput(format!(
            "GGUF data_base {data_base} exceeds file length {file_len} in {}",
            path.display()
        )));
    }

    let tensors = validate_gguf_tensor_map(raw_tensors, data_base, file_len, path)?;
    Ok(GgufShard {
        file,
        file_len,
        version,
        alignment,
        header_end,
        data_base,
        metadata,
        tensors,
    })
}

/// Pure safe-Rust single-file and split-shard GGUF reader supporting concurrent `rayon` `pread`s.
pub struct GgufLoader {
    shard_paths: Vec<PathBuf>,
    shards: Vec<GgufShard>,
    tensor_to_shard: HashMap<String, usize>,
    total_bytes: u64,
}

impl std::fmt::Debug for GgufLoader {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GgufLoader")
            .field("shards", &self.shard_paths)
            .field("num_tensors", &self.tensor_to_shard.len())
            .field("total_bytes", &self.total_bytes)
            .finish_non_exhaustive()
    }
}

impl GgufLoader {
    /// Opens a single `.gguf` file, any shard of a `*-XXXXX-of-YYYYY.gguf` split set, or a
    /// directory containing a single GGUF quantization.
    pub fn open(path: impl AsRef<Path>) -> Result<Self, HfError> {
        let mut shard_paths = resolve_gguf_shards(path.as_ref())?;
        let mut shards = Vec::with_capacity(shard_paths.len());
        let mut tensor_to_shard = HashMap::new();
        let mut total_bytes = 0u64;
        let mut has_standalone_ple_shard = false;

        let initial_count = shard_paths.len();
        for (idx, spath) in shard_paths.iter().enumerate() {
            let shard = open_gguf_shard(spath)?;
            let is_standalone_ple = idx > 0
                && shard.tensors.len() == 1
                && shard.tensors.contains_key("per_layer_token_embd.weight");
            has_standalone_ple_shard |= is_standalone_ple;
            if initial_count > 1 && !is_standalone_ple {
                if let Some(sc) = shard
                    .metadata
                    .get("split.count")
                    .and_then(GgufValue::as_u64)
                {
                    if sc != initial_count as u64 {
                        return Err(HfError::InvalidInput(format!(
                            "GGUF shard {} declares split.count={sc}, expected {initial_count}",
                            spath.display()
                        )));
                    }
                }
                if let Some(sno) = shard.metadata.get("split.no").and_then(GgufValue::as_u64) {
                    if sno != idx as u64 {
                        return Err(HfError::InvalidInput(format!(
                            "GGUF shard {} declares split.no={sno}, expected {idx}",
                            spath.display()
                        )));
                    }
                }
            }
            for tname in shard.tensors.keys() {
                if tensor_to_shard.insert(tname.clone(), idx).is_some() {
                    return Err(HfError::InvalidInput(format!(
                        "duplicate tensor `{tname}` across split GGUF shards ({})",
                        spath.display()
                    )));
                }
            }
            total_bytes = total_bytes.saturating_add(shard.file_len);
            shards.push(shard);
        }

        // Single-file Qwen4 GGUF paired with an external `ngram/` or `engram/` PLE shard.
        if initial_count == 1
            && !tensor_to_shard.contains_key("per_layer_token_embd.weight")
            && matches!(
                shards[0]
                    .metadata
                    .get("general.architecture")
                    .and_then(GgufValue::as_str),
                Some("qwen4exp" | "qwen4moe")
            )
        {
            if let Some(ext_ple) = discover_external_ple_shard(&shard_paths[0]) {
                let shard = open_gguf_shard(&ext_ple)?;
                let sid = shards.len();
                for tname in shard.tensors.keys() {
                    tensor_to_shard.insert(tname.clone(), sid);
                }
                total_bytes = total_bytes.saturating_add(shard.file_len);
                shard_paths.push(ext_ple);
                shards.push(shard);
                has_standalone_ple_shard = true;
            }
        }

        if initial_count > 1 && !has_standalone_ple_shard {
            if let Some(expected_total) = shards[0]
                .metadata
                .get("split.tensors.count")
                .and_then(GgufValue::as_u64)
            {
                if expected_total != tensor_to_shard.len() as u64 {
                    return Err(HfError::InvalidInput(format!(
                        "split GGUF declares split.tensors.count={expected_total}, loaded {} tensors across {initial_count} shards",
                        tensor_to_shard.len()
                    )));
                }
            }
        }

        Ok(Self {
            shard_paths,
            shards,
            tensor_to_shard,
            total_bytes,
        })
    }

    /// Ordered shard file paths (`len >= 1`).
    #[must_use]
    pub fn shard_paths(&self) -> &[PathBuf] {
        &self.shard_paths
    }

    /// Path to shard 0 (holding primary model and tokenizer metadata).
    #[must_use]
    pub fn primary_path(&self) -> &Path {
        &self.shard_paths[0]
    }

    /// Sum of file byte sizes across all shards.
    #[must_use]
    pub const fn total_bytes(&self) -> u64 {
        self.total_bytes
    }

    /// GGUF format version of shard 0 (`2` or `3`).
    #[must_use]
    pub fn version(&self) -> u32 {
        self.shards[0].version
    }

    /// Effective power-of-two payload alignment of shard 0.
    #[must_use]
    pub fn alignment(&self) -> u64 {
        self.shards[0].alignment
    }

    /// Primary metadata map from shard 0.
    #[must_use]
    pub fn metadata(&self) -> &BTreeMap<String, GgufValue> {
        &self.shards[0].metadata
    }

    /// Looks up a metadata key in shard 0 (falling back to subsequent shards if absent).
    #[must_use]
    pub fn kv_val(&self, key: &str) -> Option<&GgufValue> {
        self.shards.iter().find_map(|s| s.metadata.get(key))
    }

    /// Looks up a string metadata key.
    #[must_use]
    pub fn kv_str(&self, key: &str) -> Option<&str> {
        self.kv_val(key).and_then(GgufValue::as_str)
    }

    /// Looks up an integer metadata key as `u32`.
    #[must_use]
    pub fn kv_u32(&self, key: &str) -> Option<u32> {
        self.kv_val(key).and_then(GgufValue::as_u32)
    }

    /// Looks up an integer metadata key as `u64`.
    #[must_use]
    pub fn kv_u64(&self, key: &str) -> Option<u64> {
        self.kv_val(key).and_then(GgufValue::as_u64)
    }

    /// Looks up a floating-point metadata key as `f32`.
    #[must_use]
    pub fn kv_f32(&self, key: &str) -> Option<f32> {
        self.kv_val(key).and_then(GgufValue::as_f32)
    }

    /// Looks up a boolean metadata key.
    #[must_use]
    pub fn kv_bool(&self, key: &str) -> Option<bool> {
        self.kv_val(key).and_then(GgufValue::as_bool)
    }

    /// Looks up a string array metadata key.
    #[must_use]
    pub fn kv_str_array(&self, key: &str) -> Option<&[String]> {
        self.kv_val(key).and_then(GgufValue::as_str_array)
    }

    /// Returns `true` if tensor `name` exists in any shard.
    #[must_use]
    pub fn has_tensor(&self, name: &str) -> bool {
        self.tensor_to_shard.contains_key(name)
    }

    /// Sorted list of all tensor names across all shards.
    #[must_use]
    pub fn tensor_names(&self) -> Vec<String> {
        let mut names: Vec<String> = self.tensor_to_shard.keys().cloned().collect();
        names.sort_unstable();
        names
    }

    fn resolve_tensor(&self, name: &str) -> Result<(&GgufShard, &GgufTensorInfo), HfError> {
        let &sid = self
            .tensor_to_shard
            .get(name)
            .ok_or_else(|| HfError::MissingAsset(format!("missing GGUF tensor `{name}`")))?;
        let shard = &self.shards[sid];
        let info = shard
            .tensors
            .get(name)
            .ok_or_else(|| HfError::MissingAsset(format!("missing GGUF tensor `{name}`")))?;
        Ok((shard, info))
    }

    /// Returns validated metadata for tensor `name`.
    pub fn tensor_info(&self, name: &str) -> Result<&GgufTensorInfo, HfError> {
        Ok(self.resolve_tensor(name)?.1)
    }

    /// Returns `(shard_path, absolute_byte_offset, info)` for zero-copy direct file I/O (e.g. `DirectPleReader`).
    pub fn tensor_file_span(&self, name: &str) -> Result<(&Path, u64, &GgufTensorInfo), HfError> {
        let &sid = self
            .tensor_to_shard
            .get(name)
            .ok_or_else(|| HfError::MissingAsset(format!("missing GGUF tensor `{name}`")))?;
        let shard = &self.shards[sid];
        let info = shard
            .tensors
            .get(name)
            .ok_or_else(|| HfError::MissingAsset(format!("missing GGUF tensor `{name}`")))?;
        let abs_off = shard.data_base.checked_add(info.offset).ok_or_else(|| {
            HfError::InvalidInput(format!("GGUF tensor `{name}` offset overflow"))
        })?;
        Ok((&self.shard_paths[sid], abs_off, info))
    }

    /// Reads the entire raw payload of tensor `name` via `pread`.
    pub fn read_tensor_bytes(&self, name: &str) -> Result<Vec<u8>, HfError> {
        let (shard, info) = self.resolve_tensor(name)?;
        let len = usize::try_from(info.byte_len)
            .map_err(|_| HfError::InvalidShape(format!("tensor `{name}` byte_len > usize")))?;
        let mut out = vec![0u8; len];
        shard
            .file
            .read_exact_at(&mut out, shard.data_base + info.offset)?;
        Ok(out)
    }

    /// Reads `row_count` contiguous rows `[row_start .. row_start + row_count)` of `name`
    /// directly into `dst` via `pread` (zero heap allocation, `< 4 MiB` tile streaming).
    pub fn read_tensor_rows_into(
        &self,
        name: &str,
        row_start: usize,
        row_count: usize,
        dst: &mut [u8],
    ) -> Result<(), HfError> {
        let (shard, info) = self.resolve_tensor(name)?;
        let row_end = row_start
            .checked_add(row_count)
            .ok_or_else(|| HfError::InvalidShape(format!("row range overflow for `{name}`")))?;
        if row_end > info.total_rows {
            return Err(HfError::InvalidShape(format!(
                "row slice [{row_start}..{row_end}) exceeds total_rows={} for `{name}`",
                info.total_rows
            )));
        }
        let expected_bytes = row_count
            .checked_mul(info.row_bytes)
            .ok_or_else(|| HfError::InvalidShape(format!("row byte len overflow for `{name}`")))?;
        if dst.len() != expected_bytes {
            return Err(HfError::InvalidShape(format!(
                "read_tensor_rows_into buffer len {} != expected {expected_bytes} for `{name}`",
                dst.len()
            )));
        }
        if expected_bytes == 0 {
            return Ok(());
        }
        let rel_off = (row_start as u64)
            .checked_mul(info.row_bytes as u64)
            .ok_or_else(|| HfError::InvalidShape(format!("row offset overflow for `{name}`")))?;
        let abs_off = shard
            .data_base
            .checked_add(info.offset)
            .and_then(|o| o.checked_add(rel_off))
            .ok_or_else(|| HfError::InvalidShape(format!("abs offset overflow for `{name}`")))?;
        shard.file.read_exact_at(dst, abs_off)?;
        Ok(())
    }

    /// Reads `row_count` contiguous rows `[row_start .. row_start + row_count)` of `name` via `pread`.
    pub fn read_tensor_rows_bytes(
        &self,
        name: &str,
        row_start: usize,
        row_count: usize,
    ) -> Result<Vec<u8>, HfError> {
        let (_, info) = self.resolve_tensor(name)?;
        let byte_len = row_count
            .checked_mul(info.row_bytes)
            .ok_or_else(|| HfError::InvalidShape(format!("row byte len overflow for `{name}`")))?;
        let mut out = vec![0u8; byte_len];
        self.read_tensor_rows_into(name, row_start, row_count, &mut out)?;
        Ok(out)
    }
}
