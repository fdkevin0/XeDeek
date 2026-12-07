//! Direct HuggingFace Layer-1 PLE N-gram table backing (zero-copy mmap or in-RAM compressed),
//! N-gram row index math, and 8-way set-associative (`16384 * 8`) FP16 dequantization cache.

use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Mutex;

use crate::policy::dequantize_ple_w4a16_row;
use xedeek_core::quant::{f16_bits_to_f32, f32_to_f16_bits};
use xedeek_cpu_moe::{DirectPleReader, DirectReadReq, ReadOnlyMmap, DIRECT_PLE_MAX_BATCH};
pub use xedeek_hf::PleMetaPacked as PleMetaBlob;
use xedeek_hf::{fp8_e4m3fn_lut, pack_ple_ram_table, HfPleDtype, HfPleMeta, PleRamQuant};

use crate::EngineError;

/// Default number of cache sets in [`RealPleCache`] (`16384`, ~45 MiB for `ple_dim = 160`).
pub const REAL_PLE_CACHE_SETS: usize = 16384;
/// Associativity (ways per set) in [`RealPleCache`] (`8`).
pub const REAL_PLE_CACHE_WAYS: usize = 8;
/// Minimum host RAM headroom kept free for OS, KV, and runtime when auto-sizing the bounded
/// user-space PLE cache under `DirectIoUring` (`12 GiB`).
pub const DIRECT_PLE_CACHE_RAM_FLOOR_BYTES: u64 = 12 * 1024 * 1024 * 1024;
/// Minimum target size for the bounded user-space PLE cache under `DirectIoUring` (`256 MiB`).
pub const DIRECT_PLE_CACHE_MIN_BYTES: u64 = 256 * 1024 * 1024;
/// Maximum target size for the bounded user-space PLE cache under `DirectIoUring` (`6 GiB`).
pub const DIRECT_PLE_CACHE_MAX_BYTES: u64 = 6 * 1024 * 1024 * 1024;
/// Default lookahead distance in tokens for `MADV_WILLNEED` shard prefetching.
pub const PLE_LOOKAHEAD_TOKENS: usize = 16;
/// Qwen4 multimodal image placeholder token ID whose PLE lookup rows are zeroed.
pub const QWEN4_IMAGE_TOKEN_ID: i32 = 248_056;

/// Row quantization format of an optional in-RAM compressed PLE N-gram table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PleCompressedFormat {
    /// Symmetric per-row `W4A16` (`ple_dim / 2 + 2` bytes/row).
    W4a16,
    /// Symmetric per-row `Q8_0` (`ple_dim` signed `i8` bytes + 2-byte LE FP16 scale).
    Q8_0,
}

impl PleCompressedFormat {
    /// Packed byte size of one table row for `ple_dim`.
    #[must_use]
    pub const fn row_bytes(self, ple_dim: usize) -> usize {
        match self {
            Self::W4a16 => ple_dim / 2 + 2,
            Self::Q8_0 => ple_dim + 2,
        }
    }
}

/// One contiguous shard mapping inside [`PleTableBacking::DirectHfMmap`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PleMmapSpan {
    /// Index into `DirectHfMmap::mmaps`.
    pub mmap_idx: usize,
    /// Byte offset inside that safetensors file where `row_start` begins.
    pub byte_offset: usize,
    /// Starting global row index covered by this shard.
    pub row_start: u64,
    /// Number of rows stored in this shard.
    pub row_count: u64,
    /// Byte stride per row (`2 * ple_dim` for BF16/F16, `ple_dim` for FP8).
    pub row_bytes: usize,
    /// Raw safetensors element dtype.
    pub dtype: HfPleDtype,
}

/// Backing store for Layer-1 PLE N-gram lookup rows (`0 B` extra disk in all modes).
pub enum PleTableBacking {
    /// Direct zero-copy `mmap` over HF `ngram_embedding.shard_*.safetensors` (BF16 / F16 / FP8).
    DirectHfMmap {
        /// Deduplicated read-only mmaps over the safetensors files containing PLE shards.
        mmaps: Vec<ReadOnlyMmap>,
        /// Sorted non-overlapping shard spans covering `0..total_rows`.
        spans: Vec<PleMmapSpan>,
        /// Scalar dequantization scale for `HfPleDtype::Fp8E4M3` (`1.0` otherwise).
        weight_scale: f32,
        /// Total global row count across all shards.
        total_rows: u64,
    },
    /// Batched `O_DIRECT` + `io_uring` shard reader (`0 B` Linux Page Cache pollution).
    DirectIoUring {
        /// Quarantined `O_DIRECT` + `io_uring` shard reader (`pread` fallback in sandboxes).
        reader: Mutex<DirectPleReader>,
        /// Sorted non-overlapping shard spans covering `0..total_rows`.
        spans: Vec<PleMmapSpan>,
        /// Maximum raw row byte stride across all shards.
        max_row_bytes: usize,
        /// Scalar dequantization scale for `HfPleDtype::Fp8E4M3` (`1.0` otherwise).
        weight_scale: f32,
        /// Total global row count across all shards.
        total_rows: u64,
    },
    /// Optional in-RAM per-row compressed PLE table (`ple_quant = "q8"` or `"w4"`).
    InRamCompressed {
        /// Per-row quantization format (`W4a16` or `Q8_0`).
        format: PleCompressedFormat,
        /// Byte stride per row.
        row_bytes: usize,
        /// Total global row count.
        total_rows: u64,
        /// Contiguous packed row bytes (`total_rows * row_bytes`).
        bytes: Vec<u8>,
    },
}

impl PleTableBacking {
    /// Opens a PLE table backing directly from HuggingFace shard metadata using `mode`.
    pub fn open_from_hf(ple: &HfPleMeta, mode: PleRamQuant) -> Result<Self, EngineError> {
        match mode {
            PleRamQuant::Bf16Direct => Self::open_direct_hf_mmap(ple),
            PleRamQuant::Q8_0 => {
                let bytes = pack_ple_ram_table(ple, PleRamQuant::Q8_0)?;
                Self::from_ram_compressed(
                    PleCompressedFormat::Q8_0,
                    ple.ple_dim,
                    ple.total_rows,
                    bytes,
                )
            }
            PleRamQuant::W4a16 => {
                let bytes = pack_ple_ram_table(ple, PleRamQuant::W4a16)?;
                Self::from_ram_compressed(
                    PleCompressedFormat::W4a16,
                    ple.ple_dim,
                    ple.total_rows,
                    bytes,
                )
            }
        }
    }

    /// Opens zero-copy read-only mmaps directly over HF `ngram_embedding.shard_*.safetensors`.
    pub fn open_direct_hf_mmap(ple: &HfPleMeta) -> Result<Self, EngineError> {
        if ple.ple_dim == 0 || !ple.ple_dim.is_multiple_of(2) {
            return Err(EngineError::InvalidPle("ple_dim must be positive and even"));
        }
        if ple.shards.is_empty() || ple.total_rows == 0 {
            return Err(EngineError::InvalidPle(
                "HF PLE metadata contains zero N-gram shards",
            ));
        }
        let mut path_to_idx: HashMap<PathBuf, usize> = HashMap::new();
        let mut mmaps: Vec<ReadOnlyMmap> = Vec::new();
        let mut spans: Vec<PleMmapSpan> = Vec::with_capacity(ple.shards.len());
        for shard in &ple.shards {
            let mmap_idx = if let Some(&idx) = path_to_idx.get(&shard.path) {
                idx
            } else {
                let mmap = ReadOnlyMmap::open(&shard.path)?;
                let idx = mmaps.len();
                mmaps.push(mmap);
                path_to_idx.insert(shard.path.clone(), idx);
                idx
            };
            let byte_offset = usize::try_from(shard.byte_offset)
                .map_err(|_| EngineError::InvalidPle("PLE shard byte_offset exceeds usize"))?;
            let byte_len = usize::try_from(shard.byte_len)
                .map_err(|_| EngineError::InvalidPle("PLE shard byte_len exceeds usize"))?;
            let row_bytes = shard.dtype.row_bytes(ple.ple_dim);
            let expected_len = (shard.row_count as usize)
                .checked_mul(row_bytes)
                .ok_or(EngineError::InvalidPle("PLE shard size overflow"))?;
            let end = byte_offset
                .checked_add(byte_len)
                .ok_or(EngineError::InvalidPle("PLE shard offset overflow"))?;
            if byte_len != expected_len || end > mmaps[mmap_idx].len() {
                return Err(EngineError::InvalidPle(
                    "PLE shard byte span exceeds safetensors file bounds",
                ));
            }
            spans.push(PleMmapSpan {
                mmap_idx,
                byte_offset,
                row_start: shard.row_start,
                row_count: shard.row_count,
                row_bytes,
                dtype: shard.dtype,
            });
        }
        spans.sort_unstable_by_key(|s| s.row_start);
        Ok(Self::DirectHfMmap {
            mmaps,
            spans,
            weight_scale: ple.weight_scale.unwrap_or(1.0),
            total_rows: ple.total_rows,
        })
    }

    /// Opens HF `ngram_embedding.shard_*.safetensors` with `O_DIRECT` + `io_uring` (`0 B` Page Cache).
    fn open_direct_io_uring(ple: &HfPleMeta) -> Result<Self, EngineError> {
        if ple.ple_dim == 0 || !ple.ple_dim.is_multiple_of(2) {
            return Err(EngineError::InvalidPle("ple_dim must be positive and even"));
        }
        if ple.shards.is_empty() || ple.total_rows == 0 {
            return Err(EngineError::InvalidPle(
                "HF PLE metadata contains zero N-gram shards",
            ));
        }
        let mut path_to_idx: HashMap<PathBuf, usize> = HashMap::new();
        let mut paths: Vec<PathBuf> = Vec::new();
        let mut spans: Vec<PleMmapSpan> = Vec::with_capacity(ple.shards.len());
        let mut max_row_bytes = 0usize;
        for shard in &ple.shards {
            let file_idx = if let Some(&idx) = path_to_idx.get(&shard.path) {
                idx
            } else {
                let idx = paths.len();
                paths.push(shard.path.clone());
                path_to_idx.insert(shard.path.clone(), idx);
                idx
            };
            let byte_offset = usize::try_from(shard.byte_offset)
                .map_err(|_| EngineError::InvalidPle("PLE shard byte_offset exceeds usize"))?;
            let byte_len = usize::try_from(shard.byte_len)
                .map_err(|_| EngineError::InvalidPle("PLE shard byte_len exceeds usize"))?;
            let row_bytes = shard.dtype.row_bytes(ple.ple_dim);
            max_row_bytes = max_row_bytes.max(row_bytes);
            let expected_len = (shard.row_count as usize)
                .checked_mul(row_bytes)
                .ok_or(EngineError::InvalidPle("PLE shard size overflow"))?;
            let _end = byte_offset
                .checked_add(byte_len)
                .ok_or(EngineError::InvalidPle("PLE shard offset overflow"))?;
            if byte_len != expected_len {
                return Err(EngineError::InvalidPle(
                    "PLE shard byte span does not match row_count * row_bytes",
                ));
            }
            spans.push(PleMmapSpan {
                mmap_idx: file_idx,
                byte_offset,
                row_start: shard.row_start,
                row_count: shard.row_count,
                row_bytes,
                dtype: shard.dtype,
            });
        }
        let reader = DirectPleReader::open(&paths, max_row_bytes.max(2), DIRECT_PLE_MAX_BATCH)?;
        for span in &spans {
            let span_bytes = span
                .row_count
                .checked_mul(span.row_bytes as u64)
                .ok_or(EngineError::InvalidPle("PLE shard size overflow"))?;
            let span_end = (span.byte_offset as u64)
                .checked_add(span_bytes)
                .ok_or(EngineError::InvalidPle("PLE shard offset overflow"))?;
            let file_len = reader
                .file_len(span.mmap_idx)
                .ok_or(EngineError::InvalidPle("PLE shard index out of bounds"))?;
            if span_end > file_len {
                return Err(EngineError::InvalidPle(
                    "PLE shard byte span exceeds safetensors file bounds",
                ));
            }
        }
        spans.sort_unstable_by_key(|s| s.row_start);
        Ok(Self::DirectIoUring {
            reader: Mutex::new(reader),
            spans,
            max_row_bytes,
            weight_scale: ple.weight_scale.unwrap_or(1.0),
            total_rows: ple.total_rows,
        })
    }

    /// Wraps a pre-packed in-RAM compressed PLE table (`Q8_0` or `W4a16`).
    pub fn from_ram_compressed(
        format: PleCompressedFormat,
        ple_dim: usize,
        total_rows: u64,
        bytes: Vec<u8>,
    ) -> Result<Self, EngineError> {
        if ple_dim == 0 || !ple_dim.is_multiple_of(2) {
            return Err(EngineError::InvalidPle("ple_dim must be positive and even"));
        }
        let row_bytes = format.row_bytes(ple_dim);
        let expected = (total_rows as usize)
            .checked_mul(row_bytes)
            .ok_or(EngineError::InvalidPle("PLE RAM table size overflow"))?;
        if bytes.len() != expected {
            return Err(EngineError::InvalidPle(
                "PLE RAM table byte length does not match total_rows * row_bytes",
            ));
        }
        Ok(Self::InRamCompressed {
            format,
            row_bytes,
            total_rows,
            bytes,
        })
    }

    /// Total number of N-gram rows covered by this backing.
    #[must_use]
    pub const fn total_rows(&self) -> u64 {
        match self {
            Self::DirectHfMmap { total_rows, .. }
            | Self::DirectIoUring { total_rows, .. }
            | Self::InRamCompressed { total_rows, .. } => *total_rows,
        }
    }

    /// Short human-readable mode tag for telemetry/logs (`"bf16-mmap"`, `"bf16-io-uring"`, `"q8-ram"`, `"w4-ram"`).
    #[must_use]
    pub const fn mode_name(&self) -> &'static str {
        match self {
            Self::DirectHfMmap { .. } => "bf16-mmap",
            Self::DirectIoUring { .. } => "bf16-io-uring",
            Self::InRamCompressed {
                format: PleCompressedFormat::Q8_0,
                ..
            } => "q8-ram",
            Self::InRamCompressed {
                format: PleCompressedFormat::W4a16,
                ..
            } => "w4-ram",
        }
    }

    /// Returns `(io_uring_active, direct_io_active)` when backed by [`Self::DirectIoUring`].
    #[must_use]
    fn direct_io_status(&self) -> Option<(bool, bool)> {
        let Self::DirectIoUring { reader, .. } = self else {
            return None;
        };
        let guard = reader
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        Some((guard.is_io_uring_active(), guard.is_direct_io_active()))
    }

    /// Issues a page-aligned `MADV_WILLNEED` hint for `global_row` when backed by HF shard mmaps.
    pub fn advise_row_willneed(&self, global_row: u64) {
        let Self::DirectHfMmap { mmaps, spans, .. } = self else {
            return;
        };
        let Some(span) = find_span(spans, global_row) else {
            return;
        };
        let local_row = (global_row - span.row_start) as usize;
        let byte_off = span.byte_offset + local_row * span.row_bytes;
        let page_off = byte_off & !4095usize;
        let mmap = &mmaps[span.mmap_idx];
        let end_off = mmap.len().min(byte_off + span.row_bytes);
        if end_off > page_off {
            let _ = mmap.advise_willneed(page_off, end_off - page_off);
        }
    }

    /// Decodes one N-gram row `global_row` into `dst[..ple_dim]` as IEEE-754 FP16 bits.
    pub fn decode_row_f16(
        &self,
        global_row: u64,
        ple_dim: usize,
        dst: &mut [u16],
    ) -> Result<(), EngineError> {
        if dst.len() < ple_dim {
            return Err(EngineError::InvalidPle("dst shorter than ple_dim"));
        }
        let dst = &mut dst[..ple_dim];
        match self {
            Self::DirectHfMmap {
                mmaps,
                spans,
                weight_scale,
                ..
            } => {
                let Some(span) = find_span(spans, global_row) else {
                    dst.fill(0);
                    return Ok(());
                };
                let local_row = (global_row - span.row_start) as usize;
                let byte_off = span.byte_offset + local_row * span.row_bytes;
                let src = mmaps[span.mmap_idx]
                    .as_bytes()
                    .get(byte_off..byte_off + span.row_bytes)
                    .ok_or(EngineError::InvalidPle("PLE shard row slice out of bounds"))?;
                decode_raw_ple_row_f16(src, span.dtype, *weight_scale, dst);
                Ok(())
            }
            Self::DirectIoUring {
                reader,
                spans,
                weight_scale,
                ..
            } => {
                let Some(span) = find_span(spans, global_row) else {
                    dst.fill(0);
                    return Ok(());
                };
                let local_row = global_row - span.row_start;
                let byte_off = (span.byte_offset as u64) + local_row * (span.row_bytes as u64);
                let req = DirectReadReq {
                    file_idx: span.mmap_idx,
                    byte_offset: byte_off,
                    byte_len: span.row_bytes,
                };
                let mut stack_raw = [0u8; 512];
                let mut heap_raw = Vec::new();
                let raw: &mut [u8] = if span.row_bytes <= stack_raw.len() {
                    &mut stack_raw[..span.row_bytes]
                } else {
                    heap_raw.resize(span.row_bytes, 0);
                    &mut heap_raw
                };
                {
                    let mut guard = reader
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    guard.read_batch(&[req], span.row_bytes, raw)?;
                }
                decode_raw_ple_row_f16(raw, span.dtype, *weight_scale, dst);
                Ok(())
            }
            Self::InRamCompressed {
                format,
                row_bytes,
                total_rows,
                bytes,
            } => {
                if global_row >= *total_rows {
                    dst.fill(0);
                    return Ok(());
                }
                let byte_off = (global_row as usize) * (*row_bytes);
                let src = bytes
                    .get(byte_off..byte_off + *row_bytes)
                    .ok_or(EngineError::InvalidPle("PLE RAM row slice out of bounds"))?;
                match format {
                    PleCompressedFormat::W4a16 => {
                        let mut stack_f32 = [0.0f32; 256];
                        let mut heap_f32 = Vec::new();
                        let f32_buf: &mut [f32] = if ple_dim <= stack_f32.len() {
                            &mut stack_f32[..ple_dim]
                        } else {
                            heap_f32.resize(ple_dim, 0.0);
                            &mut heap_f32
                        };
                        dequantize_ple_w4a16_row(src, f32_buf, ple_dim as u32, ple_dim as u32)?;
                        for (d, &val) in dst.iter_mut().zip(f32_buf.iter()) {
                            *d = f32_to_f16_bits(val);
                        }
                    }
                    PleCompressedFormat::Q8_0 => {
                        let scale_h = u16::from_le_bytes([src[ple_dim], src[ple_dim + 1]]);
                        let scale = f16_bits_to_f32(scale_h);
                        for (d, &q_byte) in dst.iter_mut().zip(&src[..ple_dim]) {
                            *d = f32_to_f16_bits(f32::from(q_byte as i8) * scale);
                        }
                    }
                }
                Ok(())
            }
        }
    }
}

#[inline]
fn find_span(spans: &[PleMmapSpan], global_row: u64) -> Option<&PleMmapSpan> {
    let idx = spans.partition_point(|s| s.row_start <= global_row);
    if idx == 0 {
        return None;
    }
    let span = &spans[idx - 1];
    (global_row < span.row_start + span.row_count).then_some(span)
}

#[inline]
fn decode_raw_ple_row_f16(src: &[u8], dtype: HfPleDtype, weight_scale: f32, dst: &mut [u16]) {
    match dtype {
        HfPleDtype::Bf16 => {
            for (d, c) in dst.iter_mut().zip(src.as_chunks::<2>().0) {
                let bf = u16::from_le_bytes(*c);
                *d = f32_to_f16_bits(f32::from_bits(u32::from(bf) << 16));
            }
        }
        HfPleDtype::F16 => {
            for (d, c) in dst.iter_mut().zip(src.as_chunks::<2>().0) {
                *d = u16::from_le_bytes(*c);
            }
        }
        HfPleDtype::Fp8E4M3 => {
            let lut = fp8_e4m3fn_lut();
            for (d, &b) in dst.iter_mut().zip(src.iter()) {
                *d = f32_to_f16_bits(lut[b as usize] * weight_scale);
            }
        }
    }
}

/// Initialized `O_DIRECT` + `io_uring` PLE table backing, bounded user-space FP16 cache,
/// and startup telemetry metadata returned by [`open_direct_io_uring_with_cache`].
pub(crate) struct DirectPleInit {
    pub(crate) backing: PleTableBacking,
    pub(crate) cache: RealPleCache,
    pub(crate) io_uring_active: bool,
    pub(crate) direct_io_active: bool,
    pub(crate) cache_sets: usize,
    pub(crate) cache_bytes: usize,
}

/// Opens HF PLE shards with `O_DIRECT` + `io_uring` (`0 B` OS Page Cache pollution) and
/// constructs a RAM-headroom-bounded user-space FP16 LRU cache.
pub(crate) fn open_direct_io_uring_with_cache(
    hf_ple: &HfPleMeta,
    avail_ram_bytes: Option<u64>,
) -> Result<DirectPleInit, EngineError> {
    let backing = PleTableBacking::open_direct_io_uring(hf_ple)?;
    let total_rows = backing.total_rows();
    let cache_sets = compute_direct_ple_cache_sets(hf_ple.ple_dim, total_rows, avail_ram_bytes);
    let cache = RealPleCache::with_sets(cache_sets, hf_ple.ple_dim, total_rows)?;
    let (io_uring_active, direct_io_active) = backing.direct_io_status().unwrap_or((false, false));
    let cache_bytes = cache.capacity_bytes();
    Ok(DirectPleInit {
        backing,
        cache,
        io_uring_active,
        direct_io_active,
        cache_sets,
        cache_bytes,
    })
}

/// Computes a power-of-two set count for the bounded user-space FP16 PLE cache under
/// [`PleTableBacking::DirectIoUring`] from remaining host RAM headroom.
///
/// Reserves [`DIRECT_PLE_CACHE_RAM_FLOOR_BYTES`] (`12 GiB`) for OS/KV/runtime, takes half of the
/// remaining headroom clamped to `[256 MiB, 6 GiB]`, and rounds down to a power of two (never
/// exceeding the full table row count).
#[must_use]
fn compute_direct_ple_cache_sets(
    ple_dim: usize,
    total_rows: u64,
    avail_ram_bytes: Option<u64>,
) -> usize {
    if ple_dim == 0 || total_rows == 0 {
        return 1;
    }
    let bytes_per_line = (2 * std::mem::size_of::<u64>()) + ple_dim * std::mem::size_of::<u16>();
    let bytes_per_set = REAL_PLE_CACHE_WAYS.saturating_mul(bytes_per_line).max(1);
    let target_bytes = match avail_ram_bytes {
        Some(avail) => {
            let headroom = avail.saturating_sub(DIRECT_PLE_CACHE_RAM_FLOOR_BYTES);
            (headroom / 2).clamp(DIRECT_PLE_CACHE_MIN_BYTES, DIRECT_PLE_CACHE_MAX_BYTES)
        }
        None => DIRECT_PLE_CACHE_MIN_BYTES,
    };
    let raw_sets = usize::try_from(target_bytes / (bytes_per_set as u64)).unwrap_or(usize::MAX);
    let pow2_sets = if raw_sets == 0 {
        1
    } else {
        1usize << (usize::BITS - 1 - raw_sets.leading_zeros())
    };
    let table_sets_u64 = total_rows.div_ceil(REAL_PLE_CACHE_WAYS as u64);
    let table_cap = usize::try_from(table_sets_u64)
        .ok()
        .and_then(usize::checked_next_power_of_two)
        .unwrap_or(usize::MAX)
        .max(1);
    pow2_sets.min(table_cap).max(1)
}

/// Token N-gram context window passed to [`compute_real_ple_global_rows`] and [`RealPleCache::stage_token_f16`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PleNgramWindow {
    /// Token at `pos - 2`.
    pub tok_prev2: i32,
    /// Token at `pos - 1`.
    pub tok_prev1: i32,
    /// Current token at `pos`.
    pub tok_cur: i32,
    /// Sequence position (`0`-based).
    pub pos: i32,
}

/// Computes the global PLE table row index per head for `window`.
///
/// The EOS of `tok_cur` itself does not cut its own context.
pub fn compute_real_ple_global_rows(
    meta: &PleMetaBlob,
    window: PleNgramWindow,
    out_rows: &mut [u64],
) -> Result<(), EngineError> {
    if out_rows.len() < meta.n_heads {
        return Err(EngineError::InvalidPle(
            "out_rows shorter than meta.n_heads",
        ));
    }
    let heads_per_ngram = meta.n_heads / 2;
    let eos = meta.eos_token_id;
    let t0 = i64::from(window.tok_cur);
    let p1 = i64::from(window.tok_prev1);
    let p2 = i64::from(window.tok_prev2);
    let t1 = if window.pos >= 1 && p1 >= 0 && p1 != eos {
        p1
    } else {
        eos
    };
    let t2 = if window.pos >= 2 && t1 != eos && p2 >= 0 && p2 != eos {
        p2
    } else {
        eos
    };
    let mix2 = (t0 as u64).wrapping_mul(meta.multipliers[0] as u64)
        ^ (t1 as u64).wrapping_mul(meta.multipliers[1] as u64);
    let mix3 = mix2 ^ (t2 as u64).wrapping_mul(meta.multipliers[2] as u64);
    for (h, dst) in out_rows[..meta.n_heads].iter_mut().enumerate() {
        let mixed = if h < heads_per_ngram { mix2 } else { mix3 };
        *dst = (mixed % (meta.vocab_sizes[h] as u64)) + (meta.offsets[h] as u64);
    }
    Ok(())
}

/// MSB flag on a cache line's `lru_tick` marking a row populated by async/batched direct I/O
/// that has not yet been consumed by its first lookup (preserves exact `lookups`/`hits` stats).
const PREFETCH_UNREAD_BIT: u64 = 1u64 << 63;

#[derive(Clone, Copy, Debug)]
struct PendingDirectRow {
    global_row: u64,
    dtype: HfPleDtype,
    row_bytes: usize,
}

/// Hit/miss counters for [`RealPleCache`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RealPleCacheStats {
    /// Total row fetches.
    pub lookups: u64,
    /// Cache hits.
    pub hits: u64,
}

/// 8-way set-associative FP16 cache for Layer-1 PLE N-gram tables.
///
/// Backing vectors (`tags`, `values`) are zero-initialized primitive slices so Linux maps them
/// lazily via `calloc` zero pages (`0 ms` startup latency, bounded physical RSS).
#[derive(Clone, Debug)]
pub struct RealPleCache {
    ple_dim: usize,
    total_rows: u64,
    set_mask: usize,
    zero_token_id: Option<i32>,
    /// Interleaved `[tag_plus_one, lru_tick]` pairs per line (`tag_plus_one == 0` means empty).
    tags: Vec<u64>,
    values: Vec<u16>,
    lru_clock: u64,
    stats: RealPleCacheStats,
    pending_direct: Vec<PendingDirectRow>,
    direct_reqs: Vec<DirectReadReq>,
    direct_rows: Vec<u64>,
    direct_raw_buf: Vec<u8>,
    direct_decode_tmp: Vec<u16>,
}

impl RealPleCache {
    /// Creates an 8-way FP16 cache with the default [`REAL_PLE_CACHE_SETS`] (`16384`) sets.
    pub fn new(ple_dim: usize, total_rows: u64) -> Result<Self, EngineError> {
        Self::with_sets(REAL_PLE_CACHE_SETS, ple_dim, total_rows)
    }

    /// Creates an 8-way FP16 cache with `num_sets` (must be a non-zero power of two).
    fn with_sets(num_sets: usize, ple_dim: usize, total_rows: u64) -> Result<Self, EngineError> {
        if ple_dim == 0 || !ple_dim.is_multiple_of(2) {
            return Err(EngineError::InvalidPle("ple_dim must be positive and even"));
        }
        if num_sets == 0 || !num_sets.is_power_of_two() {
            return Err(EngineError::InvalidPle(
                "PLE cache num_sets must be a non-zero power of two",
            ));
        }
        let lines = num_sets
            .checked_mul(REAL_PLE_CACHE_WAYS)
            .ok_or(EngineError::InvalidPle("PLE cache line count overflow"))?;
        let tag_len = lines
            .checked_mul(2)
            .ok_or(EngineError::InvalidPle("PLE cache tag buffer overflow"))?;
        let val_len = lines
            .checked_mul(ple_dim)
            .ok_or(EngineError::InvalidPle("PLE cache value buffer overflow"))?;
        Ok(Self {
            ple_dim,
            total_rows,
            set_mask: num_sets - 1,
            zero_token_id: Some(QWEN4_IMAGE_TOKEN_ID),
            tags: vec![0u64; tag_len],
            values: vec![0u16; val_len],
            lru_clock: 0,
            stats: RealPleCacheStats::default(),
            pending_direct: Vec::new(),
            direct_reqs: Vec::new(),
            direct_rows: Vec::new(),
            direct_raw_buf: Vec::new(),
            direct_decode_tmp: Vec::new(),
        })
    }

    /// Overrides the token ID whose staged PLE embeddings are zeroed without table lookup.
    #[must_use]
    pub const fn with_zero_token_id(mut self, token_id: Option<i32>) -> Self {
        self.zero_token_id = token_id;
        self
    }

    /// Token ID whose staged PLE embeddings are zeroed without table lookup, if any.
    #[must_use]
    pub const fn zero_token_id(&self) -> Option<i32> {
        self.zero_token_id
    }

    /// Number of complete rows covered by the attached table backing.
    #[must_use]
    pub const fn total_rows(&self) -> u64 {
        self.total_rows
    }

    /// Upper-bound virtual byte footprint of the tag + FP16 value arrays.
    #[must_use]
    fn capacity_bytes(&self) -> usize {
        self.tags
            .len()
            .saturating_mul(std::mem::size_of::<u64>())
            .saturating_add(self.values.len().saturating_mul(std::mem::size_of::<u16>()))
    }

    /// Returns lookup and hit statistics.
    #[must_use]
    pub const fn stats(&self) -> RealPleCacheStats {
        self.stats
    }

    /// Clears all cached rows and resets the LRU clock.
    pub fn clear(&mut self) {
        self.tags.fill(0);
        self.lru_clock = 0;
        self.pending_direct.clear();
    }

    #[inline]
    fn contains_row(&self, global_row: u64) -> bool {
        let Some(tag_key) = global_row.checked_add(1) else {
            return false;
        };
        let set_base = ((global_row as usize) & self.set_mask) * REAL_PLE_CACHE_WAYS;
        for w in 0..REAL_PLE_CACHE_WAYS {
            if self.tags[(set_base + w) * 2] == tag_key {
                return true;
            }
        }
        false
    }

    fn insert_prefetched_row(&mut self, global_row: u64, decoded_f16: &[u16]) {
        let Some(tag_key) = global_row.checked_add(1) else {
            return;
        };
        let set_base = ((global_row as usize) & self.set_mask) * REAL_PLE_CACHE_WAYS;
        let mut victim_way = 0usize;
        let mut oldest_tick = u64::MAX;
        let mut victim_is_unread = true;
        let mut found_empty = false;

        for w in 0..REAL_PLE_CACHE_WAYS {
            let line = set_base + w;
            let entry_tag = self.tags[line * 2];
            if entry_tag == tag_key {
                return;
            }
            if entry_tag == 0 {
                if !found_empty {
                    victim_way = w;
                    found_empty = true;
                }
            } else if !found_empty {
                let raw_tick = self.tags[line * 2 + 1];
                let is_unread = (raw_tick & PREFETCH_UNREAD_BIT) != 0;
                let eff_tick = raw_tick & !PREFETCH_UNREAD_BIT;
                if (!is_unread && victim_is_unread)
                    || (is_unread == victim_is_unread && eff_tick < oldest_tick)
                {
                    victim_way = w;
                    oldest_tick = eff_tick;
                    victim_is_unread = is_unread;
                }
            }
        }

        let line = set_base + victim_way;
        let dst_off = line * self.ple_dim;
        self.values[dst_off..dst_off + self.ple_dim].copy_from_slice(&decoded_f16[..self.ple_dim]);
        self.lru_clock += 1;
        self.tags[line * 2] = tag_key;
        self.tags[line * 2 + 1] = self.lru_clock | PREFETCH_UNREAD_BIT;
    }

    /// Fetches and decodes `global_row` from `backing` into IEEE-754 FP16 bits through the 8-way LRU cache.
    pub fn fetch_row_f16(
        &mut self,
        backing: &PleTableBacking,
        global_row: u64,
    ) -> Result<&[u16], EngineError> {
        let tag_key = global_row
            .checked_add(1)
            .ok_or(EngineError::InvalidPle("PLE global_row overflow"))?;
        let set_base = ((global_row as usize) & self.set_mask) * REAL_PLE_CACHE_WAYS;

        self.stats.lookups += 1;
        self.lru_clock += 1;
        let tick = self.lru_clock;

        let mut victim_way = 0usize;
        let mut oldest_tick = u64::MAX;
        let mut found_empty = false;
        for w in 0..REAL_PLE_CACHE_WAYS {
            let line = set_base + w;
            let entry_tag = self.tags[line * 2];
            if entry_tag == tag_key {
                let prev_tick = self.tags[line * 2 + 1];
                self.tags[line * 2 + 1] = tick;
                if (prev_tick & PREFETCH_UNREAD_BIT) == 0 {
                    self.stats.hits += 1;
                }
                let off = line * self.ple_dim;
                return Ok(&self.values[off..off + self.ple_dim]);
            }
            if entry_tag == 0 {
                if !found_empty {
                    victim_way = w;
                    found_empty = true;
                }
            } else if !found_empty {
                let eff_tick = self.tags[line * 2 + 1] & !PREFETCH_UNREAD_BIT;
                if eff_tick < oldest_tick {
                    oldest_tick = eff_tick;
                    victim_way = w;
                }
            }
        }

        let line = set_base + victim_way;
        let dst_off = line * self.ple_dim;
        let dst = &mut self.values[dst_off..dst_off + self.ple_dim];
        if global_row < self.total_rows {
            backing.decode_row_f16(global_row, self.ple_dim, dst)?;
        } else {
            dst.fill(0);
        }
        self.tags[line * 2] = tag_key;
        self.tags[line * 2 + 1] = tick;
        Ok(&self.values[dst_off..dst_off + self.ple_dim])
    }

    /// Submits non-blocking `O_DIRECT` + `io_uring` prefetches (or `MADV_WILLNEED` hints for
    /// [`PleTableBacking::DirectHfMmap`]) for cache-missing rows across `windows`.
    ///
    /// Intended to be called immediately before Layer 0 begins so NVMe DMA overlaps Layer-0
    /// GPU+CPU compute before [`Self::stage_windows_f16`] reaps completions.
    pub(crate) fn begin_direct_prefetch_windows(
        &mut self,
        backing: &PleTableBacking,
        meta: &PleMetaBlob,
        windows: &[PleNgramWindow],
    ) -> Result<(), EngineError> {
        match backing {
            PleTableBacking::DirectHfMmap { .. } => {
                self.prefetch_windows_willneed(backing, meta, windows);
                Ok(())
            }
            PleTableBacking::InRamCompressed { .. } => Ok(()),
            PleTableBacking::DirectIoUring { reader, spans, .. } => {
                if !self.pending_direct.is_empty() {
                    self.complete_direct_prefetch(backing)?;
                }
                self.direct_reqs.clear();
                self.pending_direct.clear();

                let mut stack_rows = [0u64; 32];
                let mut heap_rows = Vec::new();
                let rows: &mut [u64] = if meta.n_heads <= stack_rows.len() {
                    &mut stack_rows[..meta.n_heads]
                } else {
                    heap_rows.resize(meta.n_heads, 0);
                    &mut heap_rows
                };

                'windows: for &win in windows {
                    if self.zero_token_id == Some(win.tok_cur) {
                        continue;
                    }
                    compute_real_ple_global_rows(meta, win, rows)?;
                    for &gr in rows.iter() {
                        if gr >= self.total_rows || self.contains_row(gr) {
                            continue;
                        }
                        if self.pending_direct.iter().any(|p| p.global_row == gr) {
                            continue;
                        }
                        let Some(span) = find_span(spans, gr) else {
                            continue;
                        };
                        let local_row = gr - span.row_start;
                        let byte_offset =
                            (span.byte_offset as u64) + local_row * (span.row_bytes as u64);
                        self.direct_reqs.push(DirectReadReq {
                            file_idx: span.mmap_idx,
                            byte_offset,
                            byte_len: span.row_bytes,
                        });
                        self.pending_direct.push(PendingDirectRow {
                            global_row: gr,
                            dtype: span.dtype,
                            row_bytes: span.row_bytes,
                        });
                        if self.pending_direct.len() >= DIRECT_PLE_MAX_BATCH {
                            break 'windows;
                        }
                    }
                }

                if self.direct_reqs.is_empty() {
                    return Ok(());
                }
                let submit_res = {
                    let mut guard = reader
                        .lock()
                        .unwrap_or_else(std::sync::PoisonError::into_inner);
                    guard.submit_prefetch(&self.direct_reqs)
                };
                if let Err(err) = submit_res {
                    self.pending_direct.clear();
                    return Err(err.into());
                }
                Ok(())
            }
        }
    }

    /// Submits non-blocking `O_DIRECT` + `io_uring` prefetches (or `MADV_WILLNEED` hints for
    /// [`PleTableBacking::DirectHfMmap`]) for a contiguous token slice `(tok_hist, toks, pos_start)`.
    pub(crate) fn begin_direct_prefetch_tokens(
        &mut self,
        backing: &PleTableBacking,
        meta: &PleMetaBlob,
        tok_hist: [i32; 2],
        toks: &[i32],
        pos_start: usize,
    ) -> Result<(), EngineError> {
        if toks.is_empty() {
            return Ok(());
        }
        match backing {
            PleTableBacking::DirectHfMmap { .. } => {
                self.prefetch_tokens_willneed(backing, meta, tok_hist, toks, pos_start);
                Ok(())
            }
            PleTableBacking::InRamCompressed { .. } => Ok(()),
            PleTableBacking::DirectIoUring { .. } => {
                let max_toks = (DIRECT_PLE_MAX_BATCH / meta.n_heads.max(1)).max(1);
                let count = toks.len().min(max_toks);
                let mut stack_wins = [PleNgramWindow {
                    tok_prev2: 0,
                    tok_prev1: 0,
                    tok_cur: 0,
                    pos: 0,
                }; 64];
                let mut heap_wins = Vec::new();
                let windows: &mut [PleNgramWindow] = if count <= stack_wins.len() {
                    &mut stack_wins[..count]
                } else {
                    heap_wins.resize(
                        count,
                        PleNgramWindow {
                            tok_prev2: 0,
                            tok_prev1: 0,
                            tok_cur: 0,
                            pos: 0,
                        },
                    );
                    &mut heap_wins
                };
                for (ti, dst) in windows.iter_mut().enumerate() {
                    *dst = token_window(tok_hist, toks, pos_start, ti, toks[ti]);
                }
                self.begin_direct_prefetch_windows(backing, meta, windows)
            }
        }
    }

    /// Reaps any in-flight `O_DIRECT` + `io_uring` prefetch batch into the user-space FP16 cache.
    fn complete_direct_prefetch(&mut self, backing: &PleTableBacking) -> Result<(), EngineError> {
        let count = self.pending_direct.len();
        if count == 0 {
            return Ok(());
        }
        let PleTableBacking::DirectIoUring {
            reader,
            max_row_bytes,
            weight_scale,
            ..
        } = backing
        else {
            self.pending_direct.clear();
            return Ok(());
        };
        let raw_stride = (*max_row_bytes).max(2);
        let total_raw = count * raw_stride;
        if self.direct_raw_buf.len() < total_raw {
            self.direct_raw_buf.resize(total_raw, 0);
        }
        let collect_res = {
            let mut guard = reader
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            guard.collect_prefetch(raw_stride, &mut self.direct_raw_buf[..total_raw])
        };
        if let Err(err) = collect_res {
            self.pending_direct.clear();
            return Err(err.into());
        }
        if self.direct_decode_tmp.len() < self.ple_dim {
            self.direct_decode_tmp.resize(self.ple_dim, 0);
        }
        let ple_dim = self.ple_dim;
        for i in 0..count {
            let pending = self.pending_direct[i];
            let raw = &self.direct_raw_buf[i * raw_stride..i * raw_stride + pending.row_bytes];
            decode_raw_ple_row_f16(
                raw,
                pending.dtype,
                *weight_scale,
                &mut self.direct_decode_tmp[..ple_dim],
            );
            let mut tmp = [0u16; 256];
            let mut heap_tmp = Vec::new();
            let decoded: &[u16] = if ple_dim <= tmp.len() {
                tmp[..ple_dim].copy_from_slice(&self.direct_decode_tmp[..ple_dim]);
                &tmp[..ple_dim]
            } else {
                heap_tmp.extend_from_slice(&self.direct_decode_tmp[..ple_dim]);
                &heap_tmp
            };
            self.insert_prefetched_row(pending.global_row, decoded);
        }
        self.pending_direct.clear();
        Ok(())
    }

    /// Stages a slice of explicit [`PleNgramWindow`]s into `out_f16` (stride `stride_f16` u16/row).
    ///
    /// Under [`PleTableBacking::DirectIoUring`], reaps any in-flight Layer-0 prefetch first and
    /// batches any remaining cache misses into one `io_uring` `read_batch` per chunk.
    pub(crate) fn stage_windows_f16(
        &mut self,
        backing: &PleTableBacking,
        meta: &PleMetaBlob,
        windows: &[PleNgramWindow],
        stride_f16: usize,
        out_f16: &mut [u16],
    ) -> Result<(), EngineError> {
        let m = windows.len();
        if m == 0 {
            return Ok(());
        }
        let ple_dim = self.ple_dim;
        let total = meta.n_heads * ple_dim;
        let copy_elems = stride_f16.min(total);
        if out_f16.len() < m * stride_f16 {
            return Err(EngineError::InvalidPle(
                "out_f16 shorter than m * stride_f16",
            ));
        }

        if let PleTableBacking::DirectIoUring {
            reader,
            spans,
            max_row_bytes,
            weight_scale,
            ..
        } = backing
        {
            self.complete_direct_prefetch(backing)?;
            let n_heads = meta.n_heads;
            let raw_stride = (*max_row_bytes).max(2);
            let chunk_tokens = (DIRECT_PLE_MAX_BATCH / n_heads.max(1)).max(1);
            if self.direct_decode_tmp.len() < ple_dim {
                self.direct_decode_tmp.resize(ple_dim, 0);
            }

            let mut offset = 0usize;
            while offset < m {
                let end = (offset + chunk_tokens).min(m);
                let chunk = &windows[offset..end];
                let needed_rows = chunk.len() * n_heads;
                if self.direct_rows.len() < needed_rows {
                    self.direct_rows.resize(needed_rows, 0);
                }

                self.direct_reqs.clear();
                self.pending_direct.clear();
                for (ci, &win) in chunk.iter().enumerate() {
                    let row_base = ci * n_heads;
                    if self.zero_token_id == Some(win.tok_cur) {
                        self.direct_rows[row_base..row_base + n_heads].fill(u64::MAX);
                        continue;
                    }
                    compute_real_ple_global_rows(
                        meta,
                        win,
                        &mut self.direct_rows[row_base..row_base + n_heads],
                    )?;
                    for h in 0..n_heads {
                        let gr = self.direct_rows[row_base + h];
                        if gr >= self.total_rows || self.contains_row(gr) {
                            continue;
                        }
                        if self.pending_direct.iter().any(|p| p.global_row == gr) {
                            continue;
                        }
                        if self.pending_direct.len() >= DIRECT_PLE_MAX_BATCH {
                            continue;
                        }
                        let Some(span) = find_span(spans, gr) else {
                            continue;
                        };
                        let local_row = gr - span.row_start;
                        let byte_offset =
                            (span.byte_offset as u64) + local_row * (span.row_bytes as u64);
                        self.direct_reqs.push(DirectReadReq {
                            file_idx: span.mmap_idx,
                            byte_offset,
                            byte_len: span.row_bytes,
                        });
                        self.pending_direct.push(PendingDirectRow {
                            global_row: gr,
                            dtype: span.dtype,
                            row_bytes: span.row_bytes,
                        });
                    }
                }

                if !self.direct_reqs.is_empty() {
                    let count = self.direct_reqs.len();
                    let total_raw = count * raw_stride;
                    if self.direct_raw_buf.len() < total_raw {
                        self.direct_raw_buf.resize(total_raw, 0);
                    }
                    let read_res = {
                        let mut guard = reader
                            .lock()
                            .unwrap_or_else(std::sync::PoisonError::into_inner);
                        guard.read_batch(
                            &self.direct_reqs,
                            raw_stride,
                            &mut self.direct_raw_buf[..total_raw],
                        )
                    };
                    if let Err(err) = read_res {
                        self.pending_direct.clear();
                        return Err(err.into());
                    }
                    let mut tmp = [0u16; 256];
                    let mut heap_tmp = Vec::new();
                    for i in 0..count {
                        let pending = self.pending_direct[i];
                        let raw = &self.direct_raw_buf
                            [i * raw_stride..i * raw_stride + pending.row_bytes];
                        decode_raw_ple_row_f16(
                            raw,
                            pending.dtype,
                            *weight_scale,
                            &mut self.direct_decode_tmp[..ple_dim],
                        );
                        let decoded: &[u16] = if ple_dim <= tmp.len() {
                            tmp[..ple_dim].copy_from_slice(&self.direct_decode_tmp[..ple_dim]);
                            &tmp[..ple_dim]
                        } else {
                            heap_tmp.clear();
                            heap_tmp.extend_from_slice(&self.direct_decode_tmp[..ple_dim]);
                            &heap_tmp
                        };
                        self.insert_prefetched_row(pending.global_row, decoded);
                    }
                    self.pending_direct.clear();
                }

                for (ci, &win) in chunk.iter().enumerate() {
                    let dst_row = &mut out_f16
                        [(offset + ci) * stride_f16..(offset + ci) * stride_f16 + stride_f16];
                    if self.zero_token_id == Some(win.tok_cur) {
                        dst_row[..copy_elems].fill(0);
                        continue;
                    }
                    let row_base = ci * n_heads;
                    for h in 0..n_heads {
                        let gr = self.direct_rows[row_base + h];
                        let row = self.fetch_row_f16(backing, gr)?;
                        let dst_start = h * ple_dim;
                        if dst_start < copy_elems {
                            let take = ple_dim.min(copy_elems - dst_start);
                            dst_row[dst_start..dst_start + take].copy_from_slice(&row[..take]);
                        }
                    }
                }
                offset = end;
            }
            return Ok(());
        }

        if m > 1 {
            self.prefetch_windows_willneed(backing, meta, windows);
        }
        let mut stack_tmp = [0u16; 2048];
        let mut heap_tmp = Vec::new();
        for (ti, &win) in windows.iter().enumerate() {
            let dst_row = &mut out_f16[ti * stride_f16..ti * stride_f16 + stride_f16];
            if stride_f16 >= total {
                self.stage_token_f16(backing, meta, win, &mut dst_row[..total])?;
            } else {
                let tmp: &mut [u16] = if total <= stack_tmp.len() {
                    &mut stack_tmp[..total]
                } else {
                    heap_tmp.resize(total, 0);
                    &mut heap_tmp
                };
                self.stage_token_f16(backing, meta, win, tmp)?;
                dst_row[..copy_elems].copy_from_slice(&tmp[..copy_elems]);
            }
        }
        Ok(())
    }

    /// Stages all `meta.n_heads` FP16 PLE embeddings for one token into `out_f16`.
    pub fn stage_token_f16(
        &mut self,
        backing: &PleTableBacking,
        meta: &PleMetaBlob,
        window: PleNgramWindow,
        out_f16: &mut [u16],
    ) -> Result<(), EngineError> {
        let ple_dim = self.ple_dim;
        let total = meta.n_heads * ple_dim;
        if out_f16.len() < total {
            return Err(EngineError::InvalidPle(
                "out_f16 shorter than n_heads * ple_dim",
            ));
        }
        if matches!(backing, PleTableBacking::DirectIoUring { .. }) {
            return self.stage_windows_f16(backing, meta, &[window], total, out_f16);
        }
        if self.zero_token_id == Some(window.tok_cur) {
            out_f16[..total].fill(0);
            return Ok(());
        }
        let mut stack_rows = [0u64; 32];
        let mut heap_rows = Vec::new();
        let rows: &mut [u64] = if meta.n_heads <= stack_rows.len() {
            &mut stack_rows[..meta.n_heads]
        } else {
            heap_rows.resize(meta.n_heads, 0);
            &mut heap_rows
        };
        compute_real_ple_global_rows(meta, window, rows)?;
        for (h, &gr) in rows.iter().enumerate() {
            let row = self.fetch_row_f16(backing, gr)?;
            out_f16[h * ple_dim..(h + 1) * ple_dim].copy_from_slice(row);
        }
        Ok(())
    }

    /// Issues page-aligned `MADV_WILLNEED` hints for cache-missing rows across `toks`.
    fn prefetch_tokens_willneed(
        &self,
        backing: &PleTableBacking,
        meta: &PleMetaBlob,
        tok_hist: [i32; 2],
        toks: &[i32],
        pos_start: usize,
    ) {
        let mut stack_rows = [0u64; 32];
        let mut heap_rows = Vec::new();
        let rows: &mut [u64] = if meta.n_heads <= stack_rows.len() {
            &mut stack_rows[..meta.n_heads]
        } else {
            heap_rows.resize(meta.n_heads, 0);
            &mut heap_rows
        };
        for (ti, &tok_cur) in toks.iter().enumerate() {
            if self.zero_token_id == Some(tok_cur) {
                continue;
            }
            let win = token_window(tok_hist, toks, pos_start, ti, tok_cur);
            if compute_real_ple_global_rows(meta, win, rows).is_ok() {
                self.advise_rows_willneed(backing, rows);
            }
        }
    }

    /// Issues page-aligned `MADV_WILLNEED` hints for cache-missing rows across explicit `windows`.
    fn prefetch_windows_willneed(
        &self,
        backing: &PleTableBacking,
        meta: &PleMetaBlob,
        windows: &[PleNgramWindow],
    ) {
        let mut stack_rows = [0u64; 32];
        let mut heap_rows = Vec::new();
        let rows: &mut [u64] = if meta.n_heads <= stack_rows.len() {
            &mut stack_rows[..meta.n_heads]
        } else {
            heap_rows.resize(meta.n_heads, 0);
            &mut heap_rows
        };
        for &win in windows {
            if self.zero_token_id == Some(win.tok_cur) {
                continue;
            }
            if compute_real_ple_global_rows(meta, win, rows).is_ok() {
                self.advise_rows_willneed(backing, rows);
            }
        }
    }

    /// Stages a batch of tokens with `PLE_LOOKAHEAD_TOKENS` (`16`) `MADV_WILLNEED` lookahead
    /// (or batched `O_DIRECT` + `io_uring` reads under [`PleTableBacking::DirectIoUring`]).
    pub fn stage_batch_f16(
        &mut self,
        backing: &PleTableBacking,
        meta: &PleMetaBlob,
        tok_hist: [i32; 2],
        toks: &[i32],
        pos_start: usize,
        stride_f16: usize,
        out_f16: &mut [u16],
    ) -> Result<(), EngineError> {
        let m = toks.len();
        if m == 0 {
            return Ok(());
        }
        if matches!(backing, PleTableBacking::DirectIoUring { .. }) {
            let mut stack_wins = [PleNgramWindow {
                tok_prev2: 0,
                tok_prev1: 0,
                tok_cur: 0,
                pos: 0,
            }; 64];
            let mut heap_wins = Vec::new();
            let windows: &mut [PleNgramWindow] = if m <= stack_wins.len() {
                &mut stack_wins[..m]
            } else {
                heap_wins.resize(
                    m,
                    PleNgramWindow {
                        tok_prev2: 0,
                        tok_prev1: 0,
                        tok_cur: 0,
                        pos: 0,
                    },
                );
                &mut heap_wins
            };
            for (ti, dst) in windows.iter_mut().enumerate() {
                *dst = token_window(tok_hist, toks, pos_start, ti, toks[ti]);
            }
            return self.stage_windows_f16(backing, meta, windows, stride_f16, out_f16);
        }
        let total = meta.n_heads * self.ple_dim;
        let copy_elems = stride_f16.min(total);
        if out_f16.len() < m * stride_f16 {
            return Err(EngineError::InvalidPle(
                "out_f16 shorter than m * stride_f16",
            ));
        }
        let mut stack_rows = [0u64; 32];
        let mut heap_rows = Vec::new();
        let rows: &mut [u64] = if meta.n_heads <= stack_rows.len() {
            &mut stack_rows[..meta.n_heads]
        } else {
            heap_rows.resize(meta.n_heads, 0);
            &mut heap_rows
        };
        for ahead in 0..m.min(PLE_LOOKAHEAD_TOKENS) {
            if self.zero_token_id == Some(toks[ahead]) {
                continue;
            }
            if compute_real_ple_global_rows(
                meta,
                token_window(tok_hist, toks, pos_start, ahead, toks[ahead]),
                rows,
            )
            .is_ok()
            {
                self.advise_rows_willneed(backing, rows);
            }
        }
        let mut stack_tmp = [0u16; 2048];
        let mut heap_tmp = Vec::new();
        for (ti, &tok_cur) in toks.iter().enumerate() {
            if let Some(la) = ti.checked_add(PLE_LOOKAHEAD_TOKENS).filter(|&i| i < m) {
                if self.zero_token_id != Some(toks[la])
                    && compute_real_ple_global_rows(
                        meta,
                        token_window(tok_hist, toks, pos_start, la, toks[la]),
                        rows,
                    )
                    .is_ok()
                {
                    self.advise_rows_willneed(backing, rows);
                }
            }
            let win = token_window(tok_hist, toks, pos_start, ti, tok_cur);
            let dst_row = &mut out_f16[ti * stride_f16..ti * stride_f16 + stride_f16];
            if stride_f16 >= total {
                self.stage_token_f16(backing, meta, win, &mut dst_row[..total])?;
            } else {
                let tmp: &mut [u16] = if total <= stack_tmp.len() {
                    &mut stack_tmp[..total]
                } else {
                    heap_tmp.resize(total, 0);
                    &mut heap_tmp
                };
                self.stage_token_f16(backing, meta, win, tmp)?;
                dst_row[..copy_elems].copy_from_slice(&tmp[..copy_elems]);
            }
        }
        Ok(())
    }

    fn advise_rows_willneed(&self, backing: &PleTableBacking, rows: &[u64]) {
        for &gr in rows {
            if gr >= self.total_rows || self.contains_row(gr) {
                continue;
            }
            backing.advise_row_willneed(gr);
        }
    }
}

#[inline]
fn token_window(
    tok_hist: [i32; 2],
    toks: &[i32],
    pos_start: usize,
    ti: usize,
    tok_cur: i32,
) -> PleNgramWindow {
    let tok_prev1 = if ti >= 1 { toks[ti - 1] } else { tok_hist[1] };
    let tok_prev2 = if ti >= 2 {
        toks[ti - 2]
    } else if ti == 1 {
        tok_hist[1]
    } else {
        tok_hist[0]
    };
    PleNgramWindow {
        tok_prev2,
        tok_prev1,
        tok_cur,
        pos: (pos_start + ti) as i32,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::policy::pack_ple_w4a16_row;

    #[test]
    fn stage_token_f16_respects_zero_token_id_setting() {
        let ple_dim = 4usize;
        let n_heads = 2usize;
        let n_rows = 8usize;
        let row_bytes = PleCompressedFormat::W4a16.row_bytes(ple_dim);
        let mut packed = vec![0u8; row_bytes];
        pack_ple_w4a16_row(
            &[1.0f32, -2.0, 3.0, -4.0],
            &mut packed,
            ple_dim as u32,
            ple_dim as u32,
        )
        .unwrap();
        let mut bytes = Vec::with_capacity(n_rows * row_bytes);
        for _ in 0..n_rows {
            bytes.extend_from_slice(&packed);
        }
        let backing = PleTableBacking::from_ram_compressed(
            PleCompressedFormat::W4a16,
            ple_dim,
            n_rows as u64,
            bytes,
        )
        .unwrap();

        let meta = PleMetaBlob {
            ngram_size: 3,
            n_heads,
            hc_hidden: 16,
            conv_k: 4,
            eos_token_id: 2,
            multipliers: vec![131, 257, 521],
            vocab_sizes: vec![4, 4],
            offsets: vec![0, 4],
            norm_key_w: vec![1.0; 16],
            norm_query_w: vec![1.0; 16],
            norm_conv_w: vec![1.0; 16],
            conv_w: vec![0.0; 64],
        };
        let win = PleNgramWindow {
            tok_prev2: 10,
            tok_prev1: 20,
            tok_cur: QWEN4_IMAGE_TOKEN_ID,
            pos: 5,
        };

        let mut cache_default = RealPleCache::new(ple_dim, n_rows as u64).unwrap();
        assert_eq!(cache_default.zero_token_id(), Some(QWEN4_IMAGE_TOKEN_ID));
        let mut out_zeroed = vec![0xFFFFu16; n_heads * ple_dim];
        cache_default
            .stage_token_f16(&backing, &meta, win, &mut out_zeroed)
            .unwrap();
        assert_eq!(out_zeroed, vec![0u16; n_heads * ple_dim]);
        assert_eq!(cache_default.stats().lookups, 0);

        let mut cache_none = RealPleCache::new(ple_dim, n_rows as u64)
            .unwrap()
            .with_zero_token_id(None);
        let mut out_loaded = vec![0u16; n_heads * ple_dim];
        cache_none
            .stage_token_f16(&backing, &meta, win, &mut out_loaded)
            .unwrap();
        assert!(out_loaded.iter().any(|&bits| bits != 0));
        assert_eq!(cache_none.stats().lookups, n_heads as u64);
    }

    #[test]
    fn in_ram_q8_backing_dequantizes_accurately_and_caches_hits() {
        let ple_dim = 8usize;
        let row_bytes = PleCompressedFormat::Q8_0.row_bytes(ple_dim);
        let total_rows = 2u64;
        let mut bytes = vec![0u8; (total_rows as usize) * row_bytes];
        let scale_h = f32_to_f16_bits(0.01);
        let scale = f16_bits_to_f32(scale_h);
        let qs: [i8; 8] = [-127, -64, -1, 0, 1, 32, 64, 127];
        bytes[row_bytes..row_bytes + ple_dim].copy_from_slice(&qs.map(|v| v as u8));
        bytes[row_bytes + ple_dim..2 * row_bytes].copy_from_slice(&scale_h.to_le_bytes());

        let backing = PleTableBacking::from_ram_compressed(
            PleCompressedFormat::Q8_0,
            ple_dim,
            total_rows,
            bytes,
        )
        .unwrap();
        let mut cache = RealPleCache::new(ple_dim, total_rows).unwrap();
        let f16_row = cache.fetch_row_f16(&backing, 1).unwrap().to_vec();
        let max_err = f16_row
            .iter()
            .zip(qs.iter())
            .map(|(&bits, &q)| (f16_bits_to_f32(bits) - f32::from(q) * scale).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 0.002, "unexpected Q8_0 PLE error {max_err}");
        assert_eq!(
            cache.fetch_row_f16(&backing, 1).unwrap(),
            f16_row.as_slice()
        );
        assert_eq!(cache.stats().hits, 1);
    }

    #[test]
    fn direct_io_uring_matches_direct_hf_mmap_bit_exact_and_caches_hits() {
        use std::sync::atomic::{AtomicU64, Ordering};
        use xedeek_core::TensorDType;
        use xedeek_hf::HfPleShardSpan;

        static NEXT_ID: AtomicU64 = AtomicU64::new(0);
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "xedeek_ple_direct_parity_{}_{id}.bin",
            std::process::id()
        ));

        let ple_dim = 160usize;
        let row_bytes = ple_dim * 2;
        let total_rows = 48u64;
        let header_pad = 137usize;
        let payload: Vec<u8> = std::iter::repeat_n(0xA5u8, header_pad)
            .chain((0..(total_rows as usize) * ple_dim).flat_map(|i| {
                let val = ((i % 251) as f32 - 125.0) * 0.03125;
                let bf16 = (val.to_bits() >> 16) as u16;
                bf16.to_le_bytes()
            }))
            .collect();
        std::fs::write(&path, &payload).unwrap();

        let shard0_len = (24 * row_bytes) as u64;
        let shard1_off = (header_pad + 24 * row_bytes) as u64;
        let hf_ple = HfPleMeta {
            ple_dim,
            total_rows,
            conv_k: 4,
            proj_dtype: TensorDType::W4A16G128,
            eos_token_id: 2,
            weight_scale: None,
            shards: vec![
                HfPleShardSpan {
                    shard_index: 0,
                    path: path.clone(),
                    byte_offset: header_pad as u64,
                    byte_len: shard0_len,
                    row_start: 0,
                    row_count: 24,
                    dtype: HfPleDtype::Bf16,
                },
                HfPleShardSpan {
                    shard_index: 1,
                    path: path.clone(),
                    byte_offset: shard1_off,
                    byte_len: shard0_len,
                    row_start: 24,
                    row_count: 24,
                    dtype: HfPleDtype::Bf16,
                },
            ],
        };

        let mmap_backing = PleTableBacking::open_direct_hf_mmap(&hf_ple).unwrap();
        let direct_backing = PleTableBacking::open_direct_io_uring(&hf_ple).unwrap();
        assert_eq!(mmap_backing.mode_name(), "bf16-mmap");
        assert_eq!(direct_backing.mode_name(), "bf16-io-uring");
        assert!(direct_backing.direct_io_status().is_some());

        let meta = PleMetaBlob {
            ngram_size: 3,
            n_heads: 4,
            hc_hidden: 16,
            conv_k: 4,
            eos_token_id: 2,
            multipliers: vec![131, 257, 521],
            vocab_sizes: vec![12, 12, 12, 12],
            offsets: vec![0, 12, 24, 36],
            norm_key_w: vec![1.0; 16],
            norm_query_w: vec![1.0; 16],
            norm_conv_w: vec![1.0; 16],
            conv_w: vec![0.0; 64],
        };

        let mut mmap_cache = RealPleCache::with_sets(4, ple_dim, total_rows).unwrap();
        let mut direct_cache = RealPleCache::with_sets(4, ple_dim, total_rows).unwrap();
        let toks = [10i32, 20, 10, QWEN4_IMAGE_TOKEN_ID, 33];
        let stride = meta.n_heads * ple_dim;
        let mut out_mmap = vec![0xFFFFu16; toks.len() * stride];
        let mut out_direct = vec![0xFFFFu16; toks.len() * stride];

        mmap_cache
            .stage_batch_f16(
                &mmap_backing,
                &meta,
                [5, 6],
                &toks,
                10,
                stride,
                &mut out_mmap,
            )
            .unwrap();
        direct_cache
            .begin_direct_prefetch_tokens(&direct_backing, &meta, [5, 6], &toks, 10)
            .unwrap();
        direct_cache
            .stage_batch_f16(
                &direct_backing,
                &meta,
                [5, 6],
                &toks,
                10,
                stride,
                &mut out_direct,
            )
            .unwrap();

        assert_eq!(out_direct, out_mmap);
        assert_eq!(direct_cache.stats(), mmap_cache.stats());
        let pass1_stats = direct_cache.stats();

        // Second pass hits the user-space cache for every non-image token row.
        let mut out_mmap_2 = vec![0u16; toks.len() * stride];
        let mut out_direct_2 = vec![0u16; toks.len() * stride];
        mmap_cache
            .stage_batch_f16(
                &mmap_backing,
                &meta,
                [5, 6],
                &toks,
                10,
                stride,
                &mut out_mmap_2,
            )
            .unwrap();
        direct_cache
            .begin_direct_prefetch_tokens(&direct_backing, &meta, [5, 6], &toks, 10)
            .unwrap();
        direct_cache
            .stage_batch_f16(
                &direct_backing,
                &meta,
                [5, 6],
                &toks,
                10,
                stride,
                &mut out_direct_2,
            )
            .unwrap();

        assert_eq!(out_direct_2, out_mmap_2);
        assert_eq!(direct_cache.stats(), mmap_cache.stats());
        assert_eq!(
            direct_cache.stats().hits - pass1_stats.hits,
            direct_cache.stats().lookups - pass1_stats.lookups
        );

        // Verify 8-way LRU eviction with a 1-set cache: row 0 stays hot while oldest row 1 evicts.
        let mut tiny = RealPleCache::with_sets(1, ple_dim, total_rows).unwrap();
        let row0_ref = tiny.fetch_row_f16(&direct_backing, 0).unwrap().to_vec();
        let _ = tiny.fetch_row_f16(&direct_backing, 1).unwrap();
        let _ = tiny.fetch_row_f16(&direct_backing, 2).unwrap();
        let _ = tiny.fetch_row_f16(&direct_backing, 3).unwrap();
        let _ = tiny.fetch_row_f16(&direct_backing, 4).unwrap();
        let _ = tiny.fetch_row_f16(&direct_backing, 5).unwrap();
        let _ = tiny.fetch_row_f16(&direct_backing, 6).unwrap();
        let _ = tiny.fetch_row_f16(&direct_backing, 7).unwrap();
        assert_eq!(
            tiny.stats(),
            RealPleCacheStats {
                lookups: 8,
                hits: 0
            }
        );
        assert_eq!(
            tiny.fetch_row_f16(&direct_backing, 0).unwrap(),
            row0_ref.as_slice()
        );
        assert_eq!(
            tiny.stats(),
            RealPleCacheStats {
                lookups: 9,
                hits: 1
            }
        );
        let _ = tiny.fetch_row_f16(&direct_backing, 8).unwrap();
        assert_eq!(
            tiny.stats(),
            RealPleCacheStats {
                lookups: 10,
                hits: 1
            }
        );
        assert_eq!(
            tiny.fetch_row_f16(&direct_backing, 0).unwrap(),
            row0_ref.as_slice()
        );
        assert_eq!(
            tiny.stats(),
            RealPleCacheStats {
                lookups: 11,
                hits: 2
            }
        );
        let _ = tiny.fetch_row_f16(&direct_backing, 1).unwrap();
        assert_eq!(
            tiny.stats(),
            RealPleCacheStats {
                lookups: 12,
                hits: 2
            }
        );

        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn compute_direct_ple_cache_sets_scales_by_ram_headroom() {
        const GIB: u64 = 1024 * 1024 * 1024;
        let ple_dim = 160usize;
        let total_rows = 320_000_000u64;

        let sets_none = compute_direct_ple_cache_sets(ple_dim, total_rows, None);
        let sets_low = compute_direct_ple_cache_sets(ple_dim, total_rows, Some(10 * GIB));
        let sets_mid = compute_direct_ple_cache_sets(ple_dim, total_rows, Some(20 * GIB));
        let sets_91g_host = compute_direct_ple_cache_sets(ple_dim, total_rows, Some(27 * GIB));
        let sets_capped = compute_direct_ple_cache_sets(ple_dim, total_rows, Some(80 * GIB));
        let sets_tiny_table = compute_direct_ple_cache_sets(ple_dim, 16, Some(27 * GIB));

        assert_eq!(sets_none, 65_536);
        assert_eq!(sets_low, 65_536);
        assert_eq!(sets_mid, 1_048_576);
        assert_eq!(sets_91g_host, 2_097_152);
        assert_eq!(sets_capped, 2_097_152);
        assert_eq!(sets_tiny_table, 2);
        assert!(sets_91g_host.is_power_of_two());
    }
}
