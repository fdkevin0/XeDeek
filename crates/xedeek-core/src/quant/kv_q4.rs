//! Asymmetric per-group-32 4-bit KV cache quantization (`KV_Q4_G32`) and mode sizing.

use std::str::FromStr;

use crate::CoreError;

/// KV cache quantization mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum KvQuantMode {
    /// Per-head symmetric `i8[128]` + 1 `f16` scale (`130 B/head-tok`).
    Q8_0 = 0,
    /// Per-group-32 asymmetric `u4[128]` (64B planar lo/hi) + 4 `f16` scales + 4 `f16` zeros (`80 B/head-tok`).
    Q4_0 = 1,
}

impl KvQuantMode {
    /// Canonical CLI name (`"q8"` or `"q4"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Q8_0 => "q8",
            Self::Q4_0 => "q4",
        }
    }
}

impl std::fmt::Display for KvQuantMode {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(self.as_str())
    }
}

impl FromStr for KvQuantMode {
    type Err = CoreError;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        match s {
            "q8" | "q8_0" => Ok(Self::Q8_0),
            "q4" | "q4_0" | "q4_1" => Ok(Self::Q4_0),
            _ => Err(CoreError::InvalidKvQuantMode(s.to_owned())),
        }
    }
}

/// Layout constants and byte-size calculations for `KV_Q4_G32` and `KV_Q8_0`.
pub struct KvQ4G32Spec;

impl KvQ4G32Spec {
    /// Head dimension (`128`).
    pub const HEAD_DIM: usize = 128;
    /// Elements per asymmetric group (`32`).
    pub const GROUP_SIZE: usize = 32;
    /// Groups per head (`4`).
    pub const NUM_GROUPS: usize = Self::HEAD_DIM / Self::GROUP_SIZE;
    /// Packed nibble bytes per head-token (`64`).
    pub const DATA_BYTES_PER_HEAD_TOKEN: usize = Self::HEAD_DIM / 2;
    /// FP16 scale+zero half-words per head-token (`8`).
    pub const SCALE_HALVES_PER_HEAD_TOKEN: usize = Self::NUM_GROUPS * 2;

    /// Quantized payload bytes per head-token for `mode` and `head_dim`.
    #[must_use]
    pub const fn data_bytes_per_head_token(mode: KvQuantMode, head_dim: usize) -> usize {
        match mode {
            KvQuantMode::Q4_0 => head_dim / 2,
            KvQuantMode::Q8_0 => head_dim,
        }
    }

    /// Number of FP16 scale/zero half-words per head-token.
    #[must_use]
    pub const fn scale_halves_per_head_token(mode: KvQuantMode, head_dim: usize) -> usize {
        match mode {
            KvQuantMode::Q4_0 => (head_dim / Self::GROUP_SIZE) * 2,
            KvQuantMode::Q8_0 => 1,
        }
    }

    /// Total bytes per head-token including quantized data and FP16 scales/zeros.
    #[must_use]
    pub const fn bytes_per_head_token(mode: KvQuantMode, head_dim: usize) -> usize {
        Self::data_bytes_per_head_token(mode, head_dim)
            + Self::scale_halves_per_head_token(mode, head_dim) * core::mem::size_of::<u16>()
    }
}
