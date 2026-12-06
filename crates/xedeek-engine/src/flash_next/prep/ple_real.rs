//! Direct HuggingFace Layer-1 PLE N-gram table backing (zero-copy mmap or in-RAM compressed),
//! N-gram row index math, and 8-way set-associative (`16384 * 8`) FP16 dequantization cache.

use std::collections::HashMap;
use std::path::PathBuf;

use crate::policy::dequantize_ple_w4a16_row;
use xedeek_core::quant::{f16_bits_to_f32, f32_to_f16_bits};
use xedeek_cpu_moe::ReadOnlyMmap;
pub use xedeek_hf::PleMetaPacked as PleMetaBlob;
use xedeek_hf::{fp8_e4m3fn_lut, pack_ple_ram_table, HfPleDtype, HfPleMeta, PleRamQuant};

use crate::EngineError;

/// Number of cache sets in [`RealPleCache`] (`16384`).
pub const REAL_PLE_CACHE_SETS: usize = 16384;
/// Associativity (ways per set) in [`RealPleCache`] (`8`).
pub const REAL_PLE_CACHE_WAYS: usize = 8;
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

/// Backing store for Layer-1 PLE N-gram lookup rows (`0 B` extra disk in both modes).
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
            Self::DirectHfMmap { total_rows, .. } | Self::InRamCompressed { total_rows, .. } => {
                *total_rows
            }
        }
    }

    /// Short human-readable mode tag for telemetry/logs (`"bf16-mmap"`, `"q8-ram"`, `"w4-ram"`).
    #[must_use]
    pub const fn mode_name(&self) -> &'static str {
        match self {
            Self::DirectHfMmap { .. } => "bf16-mmap",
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
                match span.dtype {
                    HfPleDtype::Bf16 => {
                        for (d, c) in dst.iter_mut().zip(src.as_chunks::<2>().0.iter()) {
                            let bits = u32::from(u16::from_le_bytes(*c)) << 16;
                            *d = f32_to_f16_bits(f32::from_bits(bits));
                        }
                    }
                    HfPleDtype::F16 => {
                        for (d, c) in dst.iter_mut().zip(src.as_chunks::<2>().0.iter()) {
                            *d = u16::from_le_bytes(*c);
                        }
                    }
                    HfPleDtype::Fp8E4M3 => {
                        let lut = fp8_e4m3fn_lut();
                        let scale = *weight_scale;
                        for (d, &b) in dst.iter_mut().zip(src.iter()) {
                            *d = f32_to_f16_bits(lut[usize::from(b)] * scale);
                        }
                    }
                }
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

#[derive(Clone, Copy, Debug, Default)]
struct RealPleCacheEntry {
    tag: u64,
    lru_tick: u64,
    valid: bool,
}

/// Hit/miss counters for [`RealPleCache`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct RealPleCacheStats {
    /// Total row fetches.
    pub lookups: u64,
    /// Cache hits.
    pub hits: u64,
}

/// 8-way set-associative (`16384 * 8`) FP16 cache for Layer-1 PLE N-gram tables.
#[derive(Clone, Debug)]
pub struct RealPleCache {
    ple_dim: usize,
    total_rows: u64,
    zero_token_id: Option<i32>,
    tags: Vec<RealPleCacheEntry>,
    values: Vec<u16>,
    lru_clock: u64,
    stats: RealPleCacheStats,
}

impl RealPleCache {
    /// Creates an 8-way FP16 cache sized for `(ple_dim, total_rows)`.
    pub fn new(ple_dim: usize, total_rows: u64) -> Result<Self, EngineError> {
        if ple_dim == 0 || !ple_dim.is_multiple_of(2) {
            return Err(EngineError::InvalidPle("ple_dim must be positive and even"));
        }
        let lines = REAL_PLE_CACHE_SETS * REAL_PLE_CACHE_WAYS;
        Ok(Self {
            ple_dim,
            total_rows,
            zero_token_id: Some(QWEN4_IMAGE_TOKEN_ID),
            tags: vec![RealPleCacheEntry::default(); lines],
            values: vec![0u16; lines * ple_dim],
            lru_clock: 0,
            stats: RealPleCacheStats::default(),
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

    /// Returns lookup and hit statistics.
    #[must_use]
    pub const fn stats(&self) -> RealPleCacheStats {
        self.stats
    }

    /// Clears all cached rows and resets the LRU clock.
    pub fn clear(&mut self) {
        self.tags.fill(RealPleCacheEntry::default());
        self.lru_clock = 0;
    }

    /// Fetches and decodes `global_row` from `backing` into IEEE-754 FP16 bits through the 8-way LRU cache.
    pub fn fetch_row_f16(
        &mut self,
        backing: &PleTableBacking,
        global_row: u64,
    ) -> Result<&[u16], EngineError> {
        let set_idx = (global_row as usize) & (REAL_PLE_CACHE_SETS - 1);
        let set_base = set_idx * REAL_PLE_CACHE_WAYS;

        self.stats.lookups += 1;
        self.lru_clock += 1;
        let tick = self.lru_clock;

        let mut victim_way = 0usize;
        let mut oldest_tick = u64::MAX;
        for w in 0..REAL_PLE_CACHE_WAYS {
            let entry = &mut self.tags[set_base + w];
            if entry.valid && entry.tag == global_row {
                entry.lru_tick = tick;
                self.stats.hits += 1;
                let off = (set_base + w) * self.ple_dim;
                return Ok(&self.values[off..off + self.ple_dim]);
            }
            if !entry.valid {
                victim_way = w;
                oldest_tick = 0;
            } else if entry.lru_tick < oldest_tick {
                oldest_tick = entry.lru_tick;
                victim_way = w;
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
        self.tags[line] = RealPleCacheEntry {
            tag: global_row,
            lru_tick: tick,
            valid: true,
        };
        Ok(&self.values[dst_off..dst_off + self.ple_dim])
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
    pub fn prefetch_tokens_willneed(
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
    pub fn prefetch_windows_willneed(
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

    /// Stages a batch of tokens with `PLE_LOOKAHEAD_TOKENS` (`16`) `MADV_WILLNEED` lookahead.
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
            if gr >= self.total_rows {
                continue;
            }
            let set_base = ((gr as usize) & (REAL_PLE_CACHE_SETS - 1)) * REAL_PLE_CACHE_WAYS;
            if self.tags[set_base..set_base + REAL_PLE_CACHE_WAYS]
                .iter()
                .any(|e| e.valid && e.tag == gr)
            {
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
}
