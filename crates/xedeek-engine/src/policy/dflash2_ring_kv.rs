//! DFlash2 circular context KV ring layout and 2D factored RoPE table.
//!
//! Caps per-layer cached context K/V slots to `min(max_ctx, sliding_window, 2048)`
//! and decomposes RoPE angles into `pos = (pos >> 10) * 1024 + (pos & 1023)` so
//! 1M-context tables stay within ~1 MiB with `< 2e-7` FP32 error.

use crate::policy::error::PolicyError;

/// Default DFlash2 ring KV window cap in tokens.
pub const DFLASH2_DEFAULT_RING_CAP: usize = 2048;
/// Lo-table block size (`2^10`) for 2D factored RoPE.
pub const DFLASH2_ROPE_BLOCK_SIZE: usize = 1024;
/// Bitmask for low RoPE index (`pos & 1023`).
pub const DFLASH2_ROPE_BLOCK_MASK: usize = DFLASH2_ROPE_BLOCK_SIZE - 1;
/// Bitshift for high RoPE index (`pos >> 10`).
pub const DFLASH2_ROPE_BLOCK_SHIFT: u32 = 10;

/// Circular (ring) context KV layout for DFlash2.
///
/// # Example
///
/// ```
/// use xedeek_engine::policy::DFlash2RingKvLayout;
///
/// let ring = DFlash2RingKvLayout::create(262_144, 2048).unwrap();
/// assert_eq!(ring.kv_ring_cap, 2048);
/// assert_eq!(ring.ctx_begin(262_144), 260_096);
/// assert_eq!(ring.physical_slot(262_143), 2047);
/// ```
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DFlash2RingKvLayout {
    /// Maximum target context length.
    pub max_ctx: usize,
    /// Configured model sliding window (`0` means unbounded).
    pub sliding_window: usize,
    /// Physical ring buffer capacity in token slots.
    pub kv_ring_cap: usize,
}

impl DFlash2RingKvLayout {
    /// Creates a ring KV layout capped at `min(max_ctx, sliding_window, 2048)`.
    pub fn create(max_ctx: usize, sliding_window: u32) -> Result<Self, PolicyError> {
        if max_ctx == 0 {
            return Err(PolicyError::InvalidArgument(
                "DFlash2RingKvLayout requires max_ctx > 0",
            ));
        }
        let win_cap = if sliding_window > 0 {
            (sliding_window as usize).min(DFLASH2_DEFAULT_RING_CAP)
        } else {
            DFLASH2_DEFAULT_RING_CAP
        };
        let kv_ring_cap = max_ctx.min(win_cap);
        Ok(Self {
            max_ctx,
            sliding_window: sliding_window as usize,
            kv_ring_cap,
        })
    }

    /// Physical ring buffer capacity in token slots.
    #[must_use]
    pub const fn kv_ring_cap(&self) -> usize {
        self.kv_ring_cap
    }

    /// Effective context window in tokens.
    #[must_use]
    pub const fn effective_window(&self) -> usize {
        self.kv_ring_cap
    }

    /// Maps `logical_pos` to its physical ring slot in `[0, kv_ring_cap)`.
    ///
    /// Returns `0` defensively if `kv_ring_cap == 0`.
    #[must_use]
    pub const fn physical_slot(&self, logical_pos: usize) -> usize {
        if self.kv_ring_cap == 0 {
            return 0;
        }
        logical_pos % self.kv_ring_cap
    }

    /// Lowest logical token position still resident in the ring at `ctx_len`.
    #[must_use]
    pub const fn ctx_begin(&self, ctx_len: usize) -> usize {
        ctx_len.saturating_sub(self.kv_ring_cap)
    }

    /// Effective number of cached context tokens at `ctx_len`.
    #[must_use]
    pub const fn ctx_eff(&self, ctx_len: usize) -> usize {
        ctx_len - self.ctx_begin(ctx_len)
    }

    /// Total K+V ring buffer VRAM footprint in bytes across `n_layers` and `kv_dim`.
    #[must_use]
    pub const fn kv_vram_bytes(&self, n_layers: usize, kv_dim: usize, elem_bytes: usize) -> usize {
        2 * n_layers * self.kv_ring_cap * kv_dim * elem_bytes
    }
}

/// 2D factored RoPE cos/sin table reconstructing `pos = hi * 1024 + lo` via angle addition.
#[derive(Clone, Debug)]
pub struct DFlash2FactoredRope {
    /// Number of low-index rows (`min(max_ctx, 1024)`).
    pub lo_rows: usize,
    /// Number of high-index rows (`ceil(max_ctx / 1024)`).
    pub hi_rows: usize,
    /// Half of `head_dim`.
    pub half_dim: usize,
    /// Contiguous `[lo_rows, 2, half_dim]` table.
    pub lo: Vec<f32>,
    /// Contiguous `[hi_rows, 2, half_dim]` table.
    pub hi: Vec<f32>,
}

impl DFlash2FactoredRope {
    /// Low-index row count for `max_ctx`.
    #[must_use]
    pub const fn calc_lo_rows(max_ctx: usize) -> usize {
        if max_ctx < DFLASH2_ROPE_BLOCK_SIZE {
            max_ctx
        } else {
            DFLASH2_ROPE_BLOCK_SIZE
        }
    }

    /// High-index row count for `max_ctx`.
    #[must_use]
    pub const fn calc_hi_rows(max_ctx: usize) -> usize {
        max_ctx.div_ceil(DFLASH2_ROPE_BLOCK_SIZE)
    }

    /// Number of `f32` elements in `lo`.
    #[must_use]
    pub const fn lo_elems(max_ctx: usize, head_dim: usize) -> usize {
        Self::calc_lo_rows(max_ctx) * head_dim
    }

    /// Number of `f32` elements in `hi`.
    #[must_use]
    pub const fn hi_elems(max_ctx: usize, head_dim: usize) -> usize {
        Self::calc_hi_rows(max_ctx) * head_dim
    }

    /// Total table byte size (`(lo_elems + hi_elems) * 4`).
    #[must_use]
    pub const fn total_bytes(max_ctx: usize, head_dim: usize) -> usize {
        (Self::lo_elems(max_ctx, head_dim) + Self::hi_elems(max_ctx, head_dim)) * 4
    }

    /// Builds the 2D factored RoPE table in FP64 and downcasts to FP32.
    pub fn build(max_ctx: usize, rope_theta: f32, head_dim: usize) -> Result<Self, PolicyError> {
        if max_ctx == 0 || head_dim == 0 || !head_dim.is_multiple_of(2) {
            return Err(PolicyError::InvalidArgument(
                "DFlash2FactoredRope::build requires max_ctx > 0 and positive even head_dim",
            ));
        }
        let lo_rows = Self::calc_lo_rows(max_ctx);
        let hi_rows = Self::calc_hi_rows(max_ctx);
        let half_dim = head_dim / 2;
        let mut lo = vec![0.0f32; Self::lo_elems(max_ctx, head_dim)];
        let mut hi = vec![0.0f32; Self::hi_elems(max_ctx, head_dim)];

        let theta = f64::from(rope_theta);
        let d = head_dim as f64;
        let inv_freq: Vec<f64> = (0..half_dim)
            .map(|i| 1.0 / theta.powf((2.0 * i as f64) / d))
            .collect();

        for r in 0..lo_rows {
            let base = r * head_dim;
            for (i, &freq) in inv_freq.iter().enumerate() {
                let ang = (r as f64) * freq;
                lo[base + i] = ang.cos() as f32;
                lo[base + half_dim + i] = ang.sin() as f32;
            }
        }
        for q in 0..hi_rows {
            let base = q * head_dim;
            let pos_hi = (q as f64) * (DFLASH2_ROPE_BLOCK_SIZE as f64);
            for (i, &freq) in inv_freq.iter().enumerate() {
                let ang = pos_hi * freq;
                hi[base + i] = ang.cos() as f32;
                hi[base + half_dim + i] = ang.sin() as f32;
            }
        }

        Ok(Self {
            lo_rows,
            hi_rows,
            half_dim,
            lo,
            hi,
        })
    }

    /// Evaluates `(cos(pos * inv_freq[i]), sin(pos * inv_freq[i]))` with bounds checks.
    pub fn eval(&self, pos: usize, i: usize) -> Result<(f32, f32), PolicyError> {
        if i >= self.half_dim {
            return Err(PolicyError::OutOfRange("RoPE dim index >= half_dim"));
        }
        let row_stride = 2 * self.half_dim;
        let lo_idx = pos & DFLASH2_ROPE_BLOCK_MASK;
        let hi_idx = pos >> DFLASH2_ROPE_BLOCK_SHIFT;
        if lo_idx >= self.lo_rows || hi_idx >= self.hi_rows {
            return Err(PolicyError::OutOfRange("RoPE position out of range"));
        }
        let lo_base = lo_idx * row_stride;
        let hi_base = hi_idx * row_stride;
        let c_lo = self.lo[lo_base + i];
        let s_lo = self.lo[lo_base + self.half_dim + i];
        let c_hi = self.hi[hi_base + i];
        let s_hi = self.hi[hi_base + self.half_dim + i];
        Ok((c_hi * c_lo - s_hi * s_lo, s_hi * c_lo + c_hi * s_lo))
    }
}
