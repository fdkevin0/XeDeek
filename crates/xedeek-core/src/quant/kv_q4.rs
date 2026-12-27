//! Asymmetric per-group-32 4-bit KV cache quantization (`KV_Q4_G32`) and mode sizing.

use std::str::FromStr;

use crate::CoreError;

/// KV cache quantization mode.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u32)]
pub enum KvQuantMode {
    /// Per-head symmetric `i8[head_dim]` + 1 `f16` scale (`130 B` @ d=128, `258 B` @ d=256).
    Q8_0 = 0,
    /// Per-group-32 asymmetric `u4[head_dim]` planar lo/hi + `2 * (head_dim / 32)` `f16` scales/zeros (`80 B` @ d=128, `160 B` @ d=256).
    Q4_0 = 1,
    /// Asymmetric K in `Q8_0` (`130 B`/`258 B`) and V in `Q4_0` (`80 B`/`160 B`).
    K8V4 = 2,
}

impl KvQuantMode {
    /// Canonical CLI name (`"q8"`, `"q4"`, or `"k8v4"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Q8_0 => "q8",
            Self::Q4_0 => "q4",
            Self::K8V4 => "k8v4",
        }
    }

    /// Compact `0..3` table index matching the C++ `xedeek::KvQuantMode` discriminant.
    #[must_use]
    pub const fn index(self) -> usize {
        self as usize
    }

    /// Whether the K plane uses `Q4_G32` (`true` only for [`Self::Q4_0`]).
    #[must_use]
    pub const fn k_is_q4(self) -> bool {
        matches!(self, Self::Q4_0)
    }

    /// Whether the V plane uses `Q4_G32` (`true` for [`Self::Q4_0`] and [`Self::K8V4`]).
    #[must_use]
    pub const fn v_is_q4(self) -> bool {
        matches!(self, Self::Q4_0 | Self::K8V4)
    }

    /// Effective per-plane mode for K (`Q8_0` or `Q4_0`).
    #[must_use]
    pub const fn k_mode(self) -> Self {
        if self.k_is_q4() {
            Self::Q4_0
        } else {
            Self::Q8_0
        }
    }

    /// Effective per-plane mode for V (`Q8_0` or `Q4_0`).
    #[must_use]
    pub const fn v_mode(self) -> Self {
        if self.v_is_q4() {
            Self::Q4_0
        } else {
            Self::Q8_0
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
            "k8v4" | "k8_v4" => Ok(Self::K8V4),
            _ => Err(CoreError::InvalidKvQuantMode(s.to_owned())),
        }
    }
}

/// Layout constants and byte-size calculations for `KV_Q4_G32`, `KV_Q8_0`, and `KV_K8V4`.
pub struct KvQ4G32Spec;

impl KvQ4G32Spec {
    /// Standard head dimension (`128`).
    pub const HEAD_DIM: usize = 128;
    /// Extended head dimension (`256`, two contiguous 128-dim Q4 blocks).
    pub const HEAD_DIM_256: usize = 256;
    /// Elements per asymmetric group (`32`).
    pub const GROUP_SIZE: usize = 32;
    /// Groups per 128-dim head (`4`).
    pub const NUM_GROUPS: usize = Self::HEAD_DIM / Self::GROUP_SIZE;
    /// Packed nibble bytes per 128-dim head-token (`64`).
    pub const DATA_BYTES_PER_HEAD_TOKEN: usize = Self::HEAD_DIM / 2;
    /// FP16 scale+zero half-words per 128-dim head-token (`8`).
    pub const SCALE_HALVES_PER_HEAD_TOKEN: usize = Self::NUM_GROUPS * 2;

    /// Quantized K-plane payload bytes per head-token for `mode` and `head_dim`.
    #[must_use]
    pub const fn k_data_bytes_per_head_token(mode: KvQuantMode, head_dim: usize) -> usize {
        if mode.k_is_q4() {
            head_dim / 2
        } else {
            head_dim
        }
    }

    /// Quantized V-plane payload bytes per head-token for `mode` and `head_dim`.
    #[must_use]
    pub const fn v_data_bytes_per_head_token(mode: KvQuantMode, head_dim: usize) -> usize {
        if mode.v_is_q4() {
            head_dim / 2
        } else {
            head_dim
        }
    }

    /// K-plane FP16 scale/zero half-words per head-token.
    #[must_use]
    pub const fn k_scale_halves_per_head_token(mode: KvQuantMode, head_dim: usize) -> usize {
        if mode.k_is_q4() {
            (head_dim / Self::GROUP_SIZE) * 2
        } else {
            1
        }
    }

    /// V-plane FP16 scale/zero half-words per head-token.
    #[must_use]
    pub const fn v_scale_halves_per_head_token(mode: KvQuantMode, head_dim: usize) -> usize {
        if mode.v_is_q4() {
            (head_dim / Self::GROUP_SIZE) * 2
        } else {
            1
        }
    }

    /// Total K-plane bytes per head-token (data + FP16 scales/zeros).
    #[must_use]
    pub const fn k_bytes_per_head_token(mode: KvQuantMode, head_dim: usize) -> usize {
        Self::k_data_bytes_per_head_token(mode, head_dim)
            + Self::k_scale_halves_per_head_token(mode, head_dim) * core::mem::size_of::<u16>()
    }

    /// Total V-plane bytes per head-token (data + FP16 scales/zeros).
    #[must_use]
    pub const fn v_bytes_per_head_token(mode: KvQuantMode, head_dim: usize) -> usize {
        Self::v_data_bytes_per_head_token(mode, head_dim)
            + Self::v_scale_halves_per_head_token(mode, head_dim) * core::mem::size_of::<u16>()
    }

    /// Combined K+V bytes per head-token across both planes.
    #[must_use]
    pub const fn kv_bytes_per_head_token(mode: KvQuantMode, head_dim: usize) -> usize {
        Self::k_bytes_per_head_token(mode, head_dim) + Self::v_bytes_per_head_token(mode, head_dim)
    }

    /// Per-plane payload bytes per head-token (exact for symmetric `Q8_0`/`Q4_0`; upper bound for `K8V4`).
    #[must_use]
    pub const fn data_bytes_per_head_token(mode: KvQuantMode, head_dim: usize) -> usize {
        Self::k_data_bytes_per_head_token(mode, head_dim)
    }

    /// Per-plane FP16 scale/zero half-words per head-token (exact for symmetric `Q8_0`/`Q4_0`; upper bound for `K8V4`).
    #[must_use]
    pub const fn scale_halves_per_head_token(mode: KvQuantMode, head_dim: usize) -> usize {
        Self::v_scale_halves_per_head_token(mode, head_dim)
    }

    /// Total bytes per head-token for symmetric modes (`Q8_0`/`Q4_0`). For `K8V4`, prefer [`Self::kv_bytes_per_head_token`].
    #[must_use]
    pub const fn bytes_per_head_token(mode: KvQuantMode, head_dim: usize) -> usize {
        Self::data_bytes_per_head_token(mode, head_dim)
            + Self::scale_halves_per_head_token(mode, head_dim) * core::mem::size_of::<u16>()
    }
}
