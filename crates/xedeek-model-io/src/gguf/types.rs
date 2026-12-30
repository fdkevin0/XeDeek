//! Core GGUF constants, [`GgmlType`] storage table, typed metadata values, and tensor descriptors.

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
