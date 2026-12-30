//! Pure safe-Rust GGUF v2/v3 single-file and split-shard parser (`FileExt::read_exact_at`).
//!
//! Enforces `#![forbid(unsafe_code)]`, strict header/array/string DoS bounds, power-of-two
//! `general.alignment` (default `32`), symlink containment on split shards, and `< 4 MiB`
//! row-slice streaming reads via `pread`.

pub mod config;
pub mod dequant;
pub mod dequant_3bit;
pub mod mla_gdn;
pub mod mxfp4;
pub mod resolve;

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs::{self, File};
use std::io::{BufReader, Read};
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

use sha2::{Digest, Sha256};

use crate::quant_ext::align_up_u64;
use crate::safetensors::{hf_snapshot_blobs_dir, resolve_contained_shard_path};
use crate::HfError;

/// Four-byte little-endian GGUF magic (`"GGUF"`).
pub const GGUF_MAGIC: [u8; 4] = *b"GGUF";
/// Default tensor payload alignment in bytes when `general.alignment` is omitted (`32`).
pub const DEFAULT_GGUF_ALIGNMENT: u64 = 32;
/// Maximum allowed `general.alignment` (`1 MiB`).
pub const MAX_GGUF_ALIGNMENT: u64 = 1 << 20;
/// Maximum allowed metadata KV entries per GGUF shard (`65,536`).
pub const MAX_KV_COUNT: u64 = 65_536;
/// Maximum allowed tensor descriptors per GGUF shard (`131,072`).
pub const MAX_TENSOR_COUNT: u64 = 131_072;
/// Maximum allowed single GGUF UTF-8 string byte length (`16 MiB`).
pub const MAX_STRING_LEN: u64 = 16 * 1024 * 1024;
/// Maximum allowed element count in a single GGUF metadata array (`2,097,152`).
pub const MAX_ARRAY_LEN: u64 = 2_097_152;

/// Complete GGML tensor storage type table (`enum ggml_type` in `ggml.h`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
#[allow(
    non_camel_case_types,
    reason = "Matches canonical upstream GGML quantization type names"
)]
pub enum GgmlType {
    /// 32-bit IEEE-754 float (`4 B/elem`).
    F32 = 0,
    /// 16-bit IEEE-754 binary16 (`2 B/elem`).
    F16 = 1,
    /// Symmetric 4-bit block-32 (`18 B / 32 elems`).
    Q4_0 = 2,
    /// Asymmetric 4-bit block-32 (`20 B / 32 elems`).
    Q4_1 = 3,
    /// Symmetric 5-bit block-32 (`22 B / 32 elems`).
    Q5_0 = 6,
    /// Asymmetric 5-bit block-32 (`24 B / 32 elems`).
    Q5_1 = 7,
    /// Symmetric 8-bit block-32 (`34 B / 32 elems`).
    Q8_0 = 8,
    /// Asymmetric 8-bit block-32 (`36 B / 32 elems`).
    Q8_1 = 9,
    /// 2-bit K-quant super-block-256 (`84 B / 256 elems`).
    Q2_K = 10,
    /// 3-bit K-quant super-block-256 (`110 B / 256 elems`).
    Q3_K = 11,
    /// 4-bit K-quant super-block-256 (`144 B / 256 elems`).
    Q4_K = 12,
    /// 5-bit K-quant super-block-256 (`176 B / 256 elems`).
    Q5_K = 13,
    /// 6-bit K-quant super-block-256 (`210 B / 256 elems`).
    Q6_K = 14,
    /// 8-bit K-quant super-block-256 (`292 B / 256 elems`).
    Q8_K = 15,
    /// 2.06 bpw importance-matrix codebook super-block-256 (`66 B / 256 elems`).
    IQ2_XXS = 16,
    /// 2.31 bpw importance-matrix codebook super-block-256 (`74 B / 256 elems`).
    IQ2_XS = 17,
    /// 3.06 bpw importance-matrix codebook super-block-256 (`98 B / 256 elems`).
    IQ3_XXS = 18,
    /// 1.56 bpw importance-matrix codebook super-block-256 (`50 B / 256 elems`).
    IQ1_S = 19,
    /// Non-linear 4-bit block-32 (`18 B / 32 elems`).
    IQ4_NL = 20,
    /// 3.44 bpw importance-matrix codebook super-block-256 (`110 B / 256 elems`).
    IQ3_S = 21,
    /// 2.56 bpw importance-matrix codebook super-block-256 (`82 B / 256 elems`).
    IQ2_S = 22,
    /// Non-linear 4.25 bpw super-block-256 (`136 B / 256 elems`).
    IQ4_XS = 23,
    /// Signed 8-bit integer (`1 B/elem`).
    I8 = 24,
    /// Signed 16-bit integer (`2 B/elem`).
    I16 = 25,
    /// Signed 32-bit integer (`4 B/elem`).
    I32 = 26,
    /// Signed 64-bit integer (`8 B/elem`).
    I64 = 27,
    /// 64-bit IEEE-754 float (`8 B/elem`).
    F64 = 28,
    /// 1.75 bpw importance-matrix codebook super-block-256 (`56 B / 256 elems`).
    IQ1_M = 29,
    /// 16-bit IEEE bfloat16 (`2 B/elem`).
    BF16 = 30,
    /// Ternary 1.69 bpw super-block-256 (`54 B / 256 elems`).
    TQ1_0 = 34,
    /// Ternary 2.06 bpw super-block-256 (`66 B / 256 elems`).
    TQ2_0 = 35,
    /// Microscaling FP4 E2M1 + UE8M0 block-32 (`17 B / 32 elems`).
    MXFP4 = 39,
    /// Scalar 2-bit block-64 (`18 B / 64 elems`, `GGML_TYPE_Q2_0`).
    Q2_0 = 42,
}

impl GgmlType {
    /// Converts a raw GGUF `u32` tensor type tag into a [`GgmlType`].
    pub fn from_u32(raw: u32) -> Result<Self, HfError> {
        match raw {
            0 => Ok(Self::F32),
            1 => Ok(Self::F16),
            2 => Ok(Self::Q4_0),
            3 => Ok(Self::Q4_1),
            6 => Ok(Self::Q5_0),
            7 => Ok(Self::Q5_1),
            8 => Ok(Self::Q8_0),
            9 => Ok(Self::Q8_1),
            10 => Ok(Self::Q2_K),
            11 => Ok(Self::Q3_K),
            12 => Ok(Self::Q4_K),
            13 => Ok(Self::Q5_K),
            14 => Ok(Self::Q6_K),
            15 => Ok(Self::Q8_K),
            16 => Ok(Self::IQ2_XXS),
            17 => Ok(Self::IQ2_XS),
            18 => Ok(Self::IQ3_XXS),
            19 => Ok(Self::IQ1_S),
            20 => Ok(Self::IQ4_NL),
            21 => Ok(Self::IQ3_S),
            22 => Ok(Self::IQ2_S),
            23 => Ok(Self::IQ4_XS),
            24 => Ok(Self::I8),
            25 => Ok(Self::I16),
            26 => Ok(Self::I32),
            27 => Ok(Self::I64),
            28 => Ok(Self::F64),
            29 => Ok(Self::IQ1_M),
            30 => Ok(Self::BF16),
            34 => Ok(Self::TQ1_0),
            35 => Ok(Self::TQ2_0),
            39 => Ok(Self::MXFP4),
            42 => Ok(Self::Q2_0),
            other => Err(HfError::UnsupportedDtype(format!(
                "unknown GGUF ggml_type discriminant {other}"
            ))),
        }
    }

    /// Canonical upstream GGML display name.
    #[must_use]
    pub const fn name(self) -> &'static str {
        match self {
            Self::F32 => "F32",
            Self::F16 => "F16",
            Self::Q4_0 => "Q4_0",
            Self::Q4_1 => "Q4_1",
            Self::Q5_0 => "Q5_0",
            Self::Q5_1 => "Q5_1",
            Self::Q8_0 => "Q8_0",
            Self::Q8_1 => "Q8_1",
            Self::Q2_K => "Q2_K",
            Self::Q3_K => "Q3_K",
            Self::Q4_K => "Q4_K",
            Self::Q5_K => "Q5_K",
            Self::Q6_K => "Q6_K",
            Self::Q8_K => "Q8_K",
            Self::IQ2_XXS => "IQ2_XXS",
            Self::IQ2_XS => "IQ2_XS",
            Self::IQ3_XXS => "IQ3_XXS",
            Self::IQ1_S => "IQ1_S",
            Self::IQ4_NL => "IQ4_NL",
            Self::IQ3_S => "IQ3_S",
            Self::IQ2_S => "IQ2_S",
            Self::IQ4_XS => "IQ4_XS",
            Self::I8 => "I8",
            Self::I16 => "I16",
            Self::I32 => "I32",
            Self::I64 => "I64",
            Self::F64 => "F64",
            Self::IQ1_M => "IQ1_M",
            Self::BF16 => "BF16",
            Self::TQ1_0 => "TQ1_0",
            Self::TQ2_0 => "TQ2_0",
            Self::MXFP4 => "MXFP4",
            Self::Q2_0 => "Q2_0",
        }
    }

    /// Number of contiguous elements (`ne[0]`) encoded in one quantization block (`blck_size`).
    #[must_use]
    pub const fn block_elems(self) -> usize {
        match self {
            Self::F32
            | Self::F16
            | Self::BF16
            | Self::I8
            | Self::I16
            | Self::I32
            | Self::I64
            | Self::F64 => 1,
            Self::Q4_0
            | Self::Q4_1
            | Self::Q5_0
            | Self::Q5_1
            | Self::Q8_0
            | Self::Q8_1
            | Self::IQ4_NL
            | Self::MXFP4 => 32,
            Self::Q2_0 => 64,
            Self::Q2_K
            | Self::Q3_K
            | Self::Q4_K
            | Self::Q5_K
            | Self::Q6_K
            | Self::Q8_K
            | Self::IQ2_XXS
            | Self::IQ2_XS
            | Self::IQ3_XXS
            | Self::IQ1_S
            | Self::IQ3_S
            | Self::IQ2_S
            | Self::IQ4_XS
            | Self::IQ1_M
            | Self::TQ1_0
            | Self::TQ2_0 => 256,
        }
    }

    /// Storage size in bytes of one quantization block (`type_size`).
    #[must_use]
    pub const fn block_bytes(self) -> usize {
        match self {
            Self::I8 => 1,
            Self::F16 | Self::BF16 | Self::I16 => 2,
            Self::F32 | Self::I32 => 4,
            Self::F64 | Self::I64 => 8,
            Self::MXFP4 => 17,
            Self::Q4_0 | Self::IQ4_NL | Self::Q2_0 => 18,
            Self::Q4_1 => 20,
            Self::Q5_0 => 22,
            Self::Q5_1 => 24,
            Self::Q8_0 => 34,
            Self::Q8_1 => 36,
            Self::IQ1_S => 50,
            Self::TQ1_0 => 54,
            Self::IQ1_M => 56,
            Self::IQ2_XXS | Self::TQ2_0 => 66,
            Self::IQ2_XS => 74,
            Self::IQ2_S => 82,
            Self::Q2_K => 84,
            Self::IQ3_XXS => 98,
            Self::Q3_K | Self::IQ3_S => 110,
            Self::IQ4_XS => 136,
            Self::Q4_K => 144,
            Self::Q5_K => 176,
            Self::Q6_K => 210,
            Self::Q8_K => 292,
        }
    }

    /// Returns `true` if XeDeek supports decoding/repacking weights of this GGML type.
    #[must_use]
    pub const fn is_supported_m1(self) -> bool {
        matches!(
            self,
            Self::F32
                | Self::F16
                | Self::BF16
                | Self::Q8_0
                | Self::Q4_0
                | Self::Q4_1
                | Self::Q5_0
                | Self::Q5_1
                | Self::Q4_K
                | Self::Q5_K
                | Self::Q6_K
                | Self::IQ4_NL
                | Self::IQ4_XS
                | Self::MXFP4
                | Self::Q3_K
                | Self::IQ3_XXS
                | Self::IQ3_S
                | Self::Q2_K
                | Self::Q2_0
                | Self::IQ2_XXS
                | Self::IQ2_XS
                | Self::IQ2_S
                | Self::IQ1_M
        )
    }

    /// Returns `true` for supported low-bit (`<= 3.5 bpw`) formats.
    #[must_use]
    pub const fn is_low_bit(self) -> bool {
        matches!(
            self,
            Self::Q3_K
                | Self::IQ3_XXS
                | Self::IQ3_S
                | Self::Q2_K
                | Self::Q2_0
                | Self::IQ2_XXS
                | Self::IQ2_XS
                | Self::IQ2_S
                | Self::IQ1_M
        )
    }

    /// Computes exact byte length of one contiguous `ne0` row (`ne0` must be divisible by `block_elems()`).
    pub fn row_bytes(self, ne0: u64, name: &str) -> Result<u64, HfError> {
        let blk_elems = self.block_elems() as u64;
        if ne0 == 0 || !ne0.is_multiple_of(blk_elems) {
            return Err(HfError::InvalidShape(format!(
                "GGUF tensor {name} ne[0]={ne0} is not a positive multiple of {} block_elems={blk_elems}",
                self.name()
            )));
        }
        (ne0 / blk_elems)
            .checked_mul(self.block_bytes() as u64)
            .ok_or_else(|| HfError::InvalidShape(format!("GGUF tensor {name} row_bytes overflow")))
    }
}

/// Homogeneous GGUF metadata array value.
#[derive(Debug, Clone, PartialEq)]
pub enum GgufArray {
    /// `GGUF_TYPE_UINT8` array.
    U8(Vec<u8>),
    /// `GGUF_TYPE_INT8` array.
    I8(Vec<i8>),
    /// `GGUF_TYPE_UINT16` array.
    U16(Vec<u16>),
    /// `GGUF_TYPE_INT16` array.
    I16(Vec<i16>),
    /// `GGUF_TYPE_UINT32` array.
    U32(Vec<u32>),
    /// `GGUF_TYPE_INT32` array.
    I32(Vec<i32>),
    /// `GGUF_TYPE_FLOAT32` array.
    F32(Vec<f32>),
    /// `GGUF_TYPE_BOOL` array.
    Bool(Vec<bool>),
    /// `GGUF_TYPE_STRING` array.
    String(Vec<String>),
    /// `GGUF_TYPE_UINT64` array.
    U64(Vec<u64>),
    /// `GGUF_TYPE_INT64` array.
    I64(Vec<i64>),
    /// `GGUF_TYPE_FLOAT64` array.
    F64(Vec<f64>),
}

impl GgufArray {
    /// Element count in this array.
    #[must_use]
    pub fn len(&self) -> usize {
        match self {
            Self::U8(v) => v.len(),
            Self::I8(v) => v.len(),
            Self::U16(v) => v.len(),
            Self::I16(v) => v.len(),
            Self::U32(v) => v.len(),
            Self::I32(v) => v.len(),
            Self::F32(v) => v.len(),
            Self::Bool(v) => v.len(),
            Self::String(v) => v.len(),
            Self::U64(v) => v.len(),
            Self::I64(v) => v.len(),
            Self::F64(v) => v.len(),
        }
    }

    /// Returns `true` when the array has zero elements.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }
}

/// Typed GGUF metadata key-value entry (`gguf_metadata_value_t`).
#[derive(Debug, Clone, PartialEq)]
pub enum GgufValue {
    /// `GGUF_TYPE_UINT8` (0).
    U8(u8),
    /// `GGUF_TYPE_INT8` (1).
    I8(i8),
    /// `GGUF_TYPE_UINT16` (2).
    U16(u16),
    /// `GGUF_TYPE_INT16` (3).
    I16(i16),
    /// `GGUF_TYPE_UINT32` (4).
    U32(u32),
    /// `GGUF_TYPE_INT32` (5).
    I32(i32),
    /// `GGUF_TYPE_FLOAT32` (6).
    F32(f32),
    /// `GGUF_TYPE_BOOL` (7).
    Bool(bool),
    /// `GGUF_TYPE_STRING` (8).
    String(String),
    /// `GGUF_TYPE_ARRAY` (9).
    Array(GgufArray),
    /// `GGUF_TYPE_UINT64` (10).
    U64(u64),
    /// `GGUF_TYPE_INT64` (11).
    I64(i64),
    /// `GGUF_TYPE_FLOAT64` (12).
    F64(f64),
}

impl GgufValue {
    /// Borrows a UTF-8 string value.
    #[must_use]
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s),
            _ => None,
        }
    }

    /// Converts any non-negative integer scalar into `u64`.
    #[must_use]
    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Self::U8(v) => Some(u64::from(v)),
            Self::U16(v) => Some(u64::from(v)),
            Self::U32(v) => Some(u64::from(v)),
            Self::U64(v) => Some(v),
            Self::I8(v) => u64::try_from(v).ok(),
            Self::I16(v) => u64::try_from(v).ok(),
            Self::I32(v) => u64::try_from(v).ok(),
            Self::I64(v) => u64::try_from(v).ok(),
            _ => None,
        }
    }

    /// Converts any non-negative integer scalar fitting in `u32`.
    #[must_use]
    pub fn as_u32(&self) -> Option<u32> {
        self.as_u64().and_then(|v| u32::try_from(v).ok())
    }

    /// Converts any integer scalar into `i64`.
    #[must_use]
    pub fn as_i64(&self) -> Option<i64> {
        match *self {
            Self::I8(v) => Some(i64::from(v)),
            Self::I16(v) => Some(i64::from(v)),
            Self::I32(v) => Some(i64::from(v)),
            Self::I64(v) => Some(v),
            Self::U8(v) => Some(i64::from(v)),
            Self::U16(v) => Some(i64::from(v)),
            Self::U32(v) => Some(i64::from(v)),
            Self::U64(v) => i64::try_from(v).ok(),
            _ => None,
        }
    }

    /// Converts any numeric (`F32`/`F64`/integer) scalar into `f32`.
    #[must_use]
    pub fn as_f32(&self) -> Option<f32> {
        match *self {
            Self::F32(v) => Some(v),
            Self::F64(v) => Some(v as f32),
            _ => self.as_i64().map(|v| v as f32),
        }
    }

    /// Converts any numeric (`F32`/`F64`/integer) scalar into `f64`.
    #[must_use]
    pub fn as_f64(&self) -> Option<f64> {
        match *self {
            Self::F64(v) => Some(v),
            Self::F32(v) => Some(f64::from(v)),
            _ => self.as_i64().map(|v| v as f64),
        }
    }

    /// Extracts a boolean value (or `0`/`1` integer).
    #[must_use]
    pub fn as_bool(&self) -> Option<bool> {
        match *self {
            Self::Bool(b) => Some(b),
            _ => match self.as_u64() {
                Some(0) => Some(false),
                Some(1) => Some(true),
                _ => None,
            },
        }
    }

    /// Borrows a string array slice (`GGUF_TYPE_ARRAY` of `STRING`).
    #[must_use]
    pub fn as_str_array(&self) -> Option<&[String]> {
        match self {
            Self::Array(GgufArray::String(v)) => Some(v),
            _ => None,
        }
    }

    /// Widens any integer array (`I32`, `U32`, `I16`, `U16`, `I8`, `U8`, `I64`, `U64`) to `Vec<i32>`.
    #[must_use]
    pub fn to_i32_vec(&self) -> Option<Vec<i32>> {
        match self {
            Self::Array(GgufArray::I32(v)) => Some(v.clone()),
            Self::Array(GgufArray::U32(v)) => v.iter().map(|&x| i32::try_from(x).ok()).collect(),
            Self::Array(GgufArray::I16(v)) => Some(v.iter().map(|&x| i32::from(x)).collect()),
            Self::Array(GgufArray::U16(v)) => Some(v.iter().map(|&x| i32::from(x)).collect()),
            Self::Array(GgufArray::I8(v)) => Some(v.iter().map(|&x| i32::from(x)).collect()),
            Self::Array(GgufArray::U8(v)) => Some(v.iter().map(|&x| i32::from(x)).collect()),
            Self::Array(GgufArray::I64(v)) => v.iter().map(|&x| i32::try_from(x).ok()).collect(),
            Self::Array(GgufArray::U64(v)) => v.iter().map(|&x| i32::try_from(x).ok()).collect(),
            _ => None,
        }
    }

    /// Widens any integer array (`I64`, `U64`, `I32`, `U32`, `I16`, `U16`, `I8`, `U8`) to `Vec<i64>`.
    #[must_use]
    pub fn to_i64_vec(&self) -> Option<Vec<i64>> {
        match self {
            Self::Array(GgufArray::I64(v)) => Some(v.clone()),
            Self::Array(GgufArray::U64(v)) => v.iter().map(|&x| i64::try_from(x).ok()).collect(),
            Self::Array(GgufArray::I32(v)) => Some(v.iter().map(|&x| i64::from(x)).collect()),
            Self::Array(GgufArray::U32(v)) => Some(v.iter().map(|&x| i64::from(x)).collect()),
            Self::Array(GgufArray::I16(v)) => Some(v.iter().map(|&x| i64::from(x)).collect()),
            Self::Array(GgufArray::U16(v)) => Some(v.iter().map(|&x| i64::from(x)).collect()),
            Self::Array(GgufArray::I8(v)) => Some(v.iter().map(|&x| i64::from(x)).collect()),
            Self::Array(GgufArray::U8(v)) => Some(v.iter().map(|&x| i64::from(x)).collect()),
            _ => None,
        }
    }

    /// Borrows or converts a boolean array (`Bool` or `0`/`1` integers) into `Vec<bool>`.
    #[must_use]
    pub fn to_bool_vec(&self) -> Option<Vec<bool>> {
        match self {
            Self::Array(GgufArray::Bool(v)) => Some(v.clone()),
            _ => self.to_i32_vec().and_then(|arr| {
                arr.into_iter()
                    .map(|v| match v {
                        0 => Some(false),
                        1 => Some(true),
                        _ => None,
                    })
                    .collect()
            }),
        }
    }

    /// Borrows or converts a float array (`F32` or `F64`) into `Vec<f32>`.
    #[must_use]
    pub fn to_f32_vec(&self) -> Option<Vec<f32>> {
        match self {
            Self::Array(GgufArray::F32(v)) => Some(v.clone()),
            Self::Array(GgufArray::F64(v)) => Some(v.iter().map(|&x| x as f32).collect()),
            _ => None,
        }
    }
}

/// Validated descriptor for one tensor inside a GGUF shard.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GgufTensorInfo {
    /// Tensor name (e.g. `"blk.0.attn_q.weight"`).
    pub name: String,
    /// GGML dimensions `ne[0..n_dims]` (`ne[0]` is contiguous `K`, `ne[1]` is `N`, `ne[2]` is `E`).
    pub dims: Vec<u64>,
    /// GGML block storage format.
    pub ggml_type: GgmlType,
    /// Relative byte offset from the owning shard's `data_base`.
    pub offset: u64,
    /// Total validated payload byte length.
    pub byte_len: u64,
    /// Byte length of one contiguous `ne[0]` row.
    pub row_bytes: usize,
    /// Product of outer dimensions `ne[1..]` (`1` for 1D tensors).
    pub total_rows: usize,
    /// Innermost contiguous element count `ne[0]`.
    pub cols: usize,
}

impl GgufTensorInfo {
    /// Checked total element count across all dimensions.
    pub fn numel(&self) -> Result<usize, HfError> {
        self.total_rows.checked_mul(self.cols).ok_or_else(|| {
            HfError::InvalidShape(format!("GGUF tensor {} numel overflow", self.name))
        })
    }
}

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

fn ple_filename_precision_rank(name: &str) -> u8 {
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
