//! Direct HuggingFace Layer-1 PLE N-gram table backing (zero-copy mmap or in-RAM compressed),
//! N-gram row index math, and 8-way set-associative (`16384 * 8`) FP16 dequantization cache.

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard, PoisonError};

use crate::causal_target::DevSlice;
use crate::linear_dispatch::LinearWeight;
use crate::policy::dequantize_ple_w4a16_row;
use crate::policy::host_memory::{PLE_CACHE_SETS, PLE_CACHE_WAYS};
use crate::telemetry::PleCacheStats;
use crate::EngineError;
use xedeek_core::quant::nvfp4::NVFP4_E2M1_LUT;
use xedeek_core::quant::{f16_bits_to_f32, f32_to_f16_bits};
use xedeek_core::IMAGE_PAD_TOKEN_ID;
pub use xedeek_model_io::PleMetaPacked as PleMetaBlob;
use xedeek_model_io::{fp8_e4m3fn_lut, pack_ple_ram_table, HfPleDtype, HfPleMeta, PleRamQuant};
use xedeek_sys::{DirectPleReader, DirectReadReq, ReadOnlyMmap, DIRECT_PLE_MAX_BATCH};
use EngineError::InvalidPle as PleErr;

/// Default lookahead distance in tokens for `MADV_WILLNEED` shard prefetching.
pub const PLE_LOOKAHEAD_TOKENS: usize = 16;

/// Real Layer-1 GPU + direct HF PLE table weights and host backing.
pub struct PleTableState {
    pub(crate) backing: PleTableBacking,
    pub(crate) cache: PleCache,
    pub(crate) meta: PleMetaBlob,
    pub(crate) key_proj: LinearWeight,
    pub(crate) val_proj: LinearWeight,
    pub(crate) norm_key_w: DevSlice,
    pub(crate) norm_query_w: DevSlice,
    pub(crate) norm_conv_w: DevSlice,
    pub(crate) conv_w: DevSlice,
}

enum SmallBuf<T: Copy, const N: usize> {
    Stack([T; N], usize),
    Heap(Vec<T>),
}

impl<T: Copy, const N: usize> SmallBuf<T, N> {
    #[inline]
    fn new(len: usize, fill: T) -> Self {
        if len <= N {
            Self::Stack([fill; N], len)
        } else {
            Self::Heap(vec![fill; len])
        }
    }
    #[inline]
    fn as_slice(&self) -> &[T] {
        match self {
            Self::Stack(a, n) => &a[..*n],
            Self::Heap(v) => v,
        }
    }
    #[inline]
    fn as_mut_slice(&mut self) -> &mut [T] {
        match self {
            Self::Stack(a, n) => &mut a[..*n],
            Self::Heap(v) => v,
        }
    }
}

#[inline]
fn lock_reader(reader: &Mutex<DirectPleReader>) -> MutexGuard<'_, DirectPleReader> {
    reader.lock().unwrap_or_else(PoisonError::into_inner)
}

#[inline]
const fn check_ple_dim(ple_dim: usize) -> Result<(), EngineError> {
    if ple_dim == 0 || !ple_dim.is_multiple_of(2) {
        return Err(PleErr("ple_dim must be positive and even"));
    }
    Ok(())
}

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
    /// Byte stride per row (`2 * ple_dim` for BF16/F16, `ple_dim` for FP8, `ple_dim / 2` for NVFP4).
    pub row_bytes: usize,
    /// Raw safetensors element dtype.
    pub dtype: HfPleDtype,
    /// Index into `DirectHfMmap::mmaps` for companion `weight_scale` (`0` when `scale_row_bytes == 0`).
    pub scale_mmap_idx: usize,
    /// Byte offset inside `scale_mmap_idx` where `row_start`'s scales begin.
    pub scale_byte_offset: usize,
    /// Companion scale byte stride per row (`ple_dim / 16` for NVFP4, `0` otherwise).
    pub scale_row_bytes: usize,
}

impl PleMmapSpan {
    #[inline]
    const fn row_offset(&self, global_row: u64) -> u64 {
        (self.byte_offset as u64) + (global_row - self.row_start) * (self.row_bytes as u64)
    }
    #[inline]
    const fn scale_row_offset(&self, global_row: u64) -> u64 {
        (self.scale_byte_offset as u64)
            + (global_row - self.row_start) * (self.scale_row_bytes as u64)
    }
    #[inline]
    const fn read_req(&self, global_row: u64) -> DirectReadReq {
        DirectReadReq {
            file_idx: self.mmap_idx,
            byte_offset: self.row_offset(global_row),
            byte_len: self.row_bytes,
        }
    }
    #[inline]
    const fn scale_read_req(&self, global_row: u64) -> Option<DirectReadReq> {
        if self.scale_row_bytes > 0 {
            Some(DirectReadReq {
                file_idx: self.scale_mmap_idx,
                byte_offset: self.scale_row_offset(global_row),
                byte_len: self.scale_row_bytes,
            })
        } else {
            None
        }
    }
}

fn register_shard_path(
    idx_map: &mut HashMap<PathBuf, usize>,
    paths: &mut Vec<PathBuf>,
    path: &Path,
) -> usize {
    *idx_map.entry(path.to_path_buf()).or_insert_with(|| {
        paths.push(path.to_path_buf());
        paths.len() - 1
    })
}

fn build_ple_spans(
    ple: &HfPleMeta,
) -> Result<(Vec<PathBuf>, Vec<PleMmapSpan>, usize), EngineError> {
    check_ple_dim(ple.ple_dim)?;
    if ple.shards.is_empty() || ple.total_rows == 0 {
        return Err(PleErr("HF PLE metadata contains zero N-gram shards"));
    }
    let (mut idx_map, mut paths) = (HashMap::new(), Vec::new());
    let mut spans = Vec::with_capacity(ple.shards.len());
    let mut max_rb = 0usize;
    for s in &ple.shards {
        let mmap_idx = register_shard_path(&mut idx_map, &mut paths, &s.path);
        let off = usize::try_from(s.byte_offset).map_err(|_| PleErr("shard offset overflow"))?;
        let len = usize::try_from(s.byte_len).map_err(|_| PleErr("shard len overflow"))?;
        let rb = s.dtype.row_bytes(ple.ple_dim);
        let srb = s.dtype.scale_row_bytes(ple.ple_dim);
        max_rb = max_rb.max(rb).max(srb);
        let exp = (s.row_count as usize)
            .checked_mul(rb)
            .ok_or(PleErr("shard size overflow"))?;
        off.checked_add(len).ok_or(PleErr("shard end overflow"))?;
        if len != exp {
            return Err(PleErr("PLE shard byte span mismatch"));
        }
        let (scale_mmap_idx, scale_byte_offset) = if srb > 0 {
            if !ple.ple_dim.is_multiple_of(16) {
                return Err(PleErr("NVFP4 PLE requires ple_dim divisible by 16"));
            }
            let sc = s
                .scale_span
                .as_ref()
                .ok_or(PleErr("NVFP4 PLE shard missing scale_span"))?;
            let sc_idx = register_shard_path(&mut idx_map, &mut paths, &sc.path);
            let sc_off =
                usize::try_from(sc.byte_offset).map_err(|_| PleErr("scale offset overflow"))?;
            let sc_len = usize::try_from(sc.byte_len).map_err(|_| PleErr("scale len overflow"))?;
            let sc_exp = (s.row_count as usize)
                .checked_mul(srb)
                .ok_or(PleErr("scale size overflow"))?;
            sc_off
                .checked_add(sc_len)
                .ok_or(PleErr("scale end overflow"))?;
            if sc_len != sc_exp {
                return Err(PleErr("PLE scale shard byte span mismatch"));
            }
            (sc_idx, sc_off)
        } else {
            (0, 0)
        };
        spans.push(PleMmapSpan {
            mmap_idx,
            byte_offset: off,
            row_start: s.row_start,
            row_count: s.row_count,
            row_bytes: rb,
            dtype: s.dtype,
            scale_mmap_idx,
            scale_byte_offset,
            scale_row_bytes: srb,
        });
    }
    spans.sort_unstable_by_key(|s| s.row_start);
    Ok((paths, spans, max_rb))
}

fn validate_span_bounds(
    spans: &[PleMmapSpan],
    file_len: impl Fn(usize) -> Option<u64>,
) -> Result<(), EngineError> {
    let check = |idx: usize, off: usize, rows: u64, rb: usize| -> Result<(), EngineError> {
        let bytes = rows
            .checked_mul(rb as u64)
            .ok_or(PleErr("shard size overflow"))?;
        let end = (off as u64)
            .checked_add(bytes)
            .ok_or(PleErr("shard offset overflow"))?;
        if end > file_len(idx).ok_or(PleErr("shard index out of bounds"))? {
            return Err(PleErr("PLE shard exceeds safetensors file bounds"));
        }
        Ok(())
    };
    for s in spans {
        check(s.mmap_idx, s.byte_offset, s.row_count, s.row_bytes)?;
        if s.scale_row_bytes > 0 {
            check(
                s.scale_mmap_idx,
                s.scale_byte_offset,
                s.row_count,
                s.scale_row_bytes,
            )?;
        }
    }
    Ok(())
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
        let fmt = match mode {
            PleRamQuant::Bf16Direct => return Self::open_direct_hf_mmap(ple),
            PleRamQuant::Q8_0 => PleCompressedFormat::Q8_0,
            PleRamQuant::W4a16 => PleCompressedFormat::W4a16,
        };
        let bytes = pack_ple_ram_table(ple, mode)?;
        Self::from_ram_compressed(fmt, ple.ple_dim, ple.total_rows, bytes)
    }

    /// Opens zero-copy read-only mmaps directly over HF `ngram_embedding.shard_*.safetensors`.
    pub fn open_direct_hf_mmap(ple: &HfPleMeta) -> Result<Self, EngineError> {
        let (paths, spans, _) = build_ple_spans(ple)?;
        let mmaps: Vec<_> = paths
            .iter()
            .map(ReadOnlyMmap::open)
            .collect::<Result<_, _>>()?;
        validate_span_bounds(&spans, |i| mmaps.get(i).map(|m| m.len() as u64))?;
        Ok(Self::DirectHfMmap {
            mmaps,
            spans,
            weight_scale: ple.weight_scale.unwrap_or(1.0),
            total_rows: ple.total_rows,
        })
    }

    fn open_direct_io_uring(ple: &HfPleMeta) -> Result<Self, EngineError> {
        let (paths, spans, max_row_bytes) = build_ple_spans(ple)?;
        let reader = DirectPleReader::open(&paths, max_row_bytes.max(2), DIRECT_PLE_MAX_BATCH)?;
        validate_span_bounds(&spans, |i| reader.file_len(i))?;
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
        check_ple_dim(ple_dim)?;
        let row_bytes = format.row_bytes(ple_dim);
        let exp = (total_rows as usize)
            .checked_mul(row_bytes)
            .ok_or(PleErr("PLE RAM size overflow"))?;
        if bytes.len() != exp {
            return Err(PleErr("PLE RAM table byte length mismatch"));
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

    /// Short human-readable mode tag (`"bf16-mmap"`, `"nvfp4-mmap"`, `"bf16-io-uring"`, `"nvfp4-io-uring"`, `"q8-ram"`, `"w4-ram"`).
    #[must_use]
    pub fn mode_name(&self) -> &'static str {
        match self {
            Self::DirectHfMmap { spans, .. } => {
                if spans
                    .first()
                    .is_some_and(|s| s.dtype == HfPleDtype::Nvfp4E2M1)
                {
                    "nvfp4-mmap"
                } else {
                    "bf16-mmap"
                }
            }
            Self::DirectIoUring { spans, .. } => {
                if spans
                    .first()
                    .is_some_and(|s| s.dtype == HfPleDtype::Nvfp4E2M1)
                {
                    "nvfp4-io-uring"
                } else {
                    "bf16-io-uring"
                }
            }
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

    #[must_use]
    fn direct_io_status(&self) -> Option<(bool, bool)> {
        let Self::DirectIoUring { reader, .. } = self else {
            return None;
        };
        let g = lock_reader(reader);
        Some((g.is_io_uring_active(), g.is_direct_io_active()))
    }

    /// Issues a page-aligned `MADV_WILLNEED` hint for `global_row` when backed by HF shard mmaps.
    pub fn advise_row_willneed(&self, global_row: u64) {
        let Self::DirectHfMmap { mmaps, spans, .. } = self else {
            return;
        };
        let Some(s) = find_span(spans, global_row) else {
            return;
        };
        let advise = |idx: usize, off: usize, len: usize| {
            let (page, mmap) = (off & !4095usize, &mmaps[idx]);
            let end = mmap.len().min(off + len);
            if end > page {
                let _ = mmap.advise_willneed(page, end - page);
            }
        };
        advise(s.mmap_idx, s.row_offset(global_row) as usize, s.row_bytes);
        if s.scale_row_bytes > 0 {
            advise(
                s.scale_mmap_idx,
                s.scale_row_offset(global_row) as usize,
                s.scale_row_bytes,
            );
        }
    }

    /// Decodes one N-gram row `global_row` into `dst[..ple_dim]` as IEEE-754 FP16 bits.
    pub fn decode_row_f16(
        &self,
        global_row: u64,
        ple_dim: usize,
        dst: &mut [u16],
    ) -> Result<(), EngineError> {
        let dst = dst
            .get_mut(..ple_dim)
            .ok_or(PleErr("dst shorter than ple_dim"))?;
        match self {
            Self::DirectHfMmap {
                mmaps,
                spans,
                weight_scale,
                ..
            } => {
                let Some(s) = find_span(spans, global_row) else {
                    dst.fill(0);
                    return Ok(());
                };
                let off = s.row_offset(global_row) as usize;
                let src = mmaps[s.mmap_idx]
                    .as_bytes()
                    .get(off..off + s.row_bytes)
                    .ok_or(PleErr("PLE shard row out of bounds"))?;
                let scales = if s.scale_row_bytes > 0 {
                    let soff = s.scale_row_offset(global_row) as usize;
                    mmaps[s.scale_mmap_idx]
                        .as_bytes()
                        .get(soff..soff + s.scale_row_bytes)
                        .ok_or(PleErr("PLE scale row out of bounds"))?
                } else {
                    &[]
                };
                decode_raw_ple_row_f16(src, scales, s.dtype, *weight_scale, dst)?;
            }
            Self::DirectIoUring {
                reader,
                spans,
                weight_scale,
                ..
            } => {
                let Some(s) = find_span(spans, global_row) else {
                    dst.fill(0);
                    return Ok(());
                };
                if let Some(sc_req) = s.scale_read_req(global_row) {
                    let stride = s.row_bytes.max(s.scale_row_bytes);
                    let mut raw = SmallBuf::<u8, 512>::new(2 * stride, 0);
                    lock_reader(reader).read_batch(
                        &[s.read_req(global_row), sc_req],
                        stride,
                        raw.as_mut_slice(),
                    )?;
                    let buf = raw.as_slice();
                    decode_raw_ple_row_f16(
                        &buf[..s.row_bytes],
                        &buf[stride..stride + s.scale_row_bytes],
                        s.dtype,
                        *weight_scale,
                        dst,
                    )?;
                } else {
                    let mut raw = SmallBuf::<u8, 512>::new(s.row_bytes, 0);
                    lock_reader(reader).read_batch(
                        &[s.read_req(global_row)],
                        s.row_bytes,
                        raw.as_mut_slice(),
                    )?;
                    decode_raw_ple_row_f16(raw.as_slice(), &[], s.dtype, *weight_scale, dst)?;
                }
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
                let off = (global_row as usize) * (*row_bytes);
                let src = bytes
                    .get(off..off + *row_bytes)
                    .ok_or(PleErr("PLE RAM row out of bounds"))?;
                decode_compressed_ple_row_f16(*format, src, ple_dim, dst)?;
            }
        }
        Ok(())
    }
}

fn decode_compressed_ple_row_f16(
    format: PleCompressedFormat,
    src: &[u8],
    ple_dim: usize,
    dst: &mut [u16],
) -> Result<(), EngineError> {
    match format {
        PleCompressedFormat::W4a16 => {
            let mut f32_buf = SmallBuf::<f32, 256>::new(ple_dim, 0.0);
            dequantize_ple_w4a16_row(src, f32_buf.as_mut_slice(), ple_dim as u32, ple_dim as u32)?;
            for (d, &v) in dst.iter_mut().zip(f32_buf.as_slice()) {
                *d = f32_to_f16_bits(v);
            }
        }
        PleCompressedFormat::Q8_0 => {
            let scale = f16_bits_to_f32(u16::from_le_bytes([src[ple_dim], src[ple_dim + 1]]));
            for (d, &q) in dst.iter_mut().zip(&src[..ple_dim]) {
                *d = f32_to_f16_bits(f32::from(q as i8) * scale);
            }
        }
    }
    Ok(())
}

#[inline]
fn find_span(spans: &[PleMmapSpan], global_row: u64) -> Option<&PleMmapSpan> {
    let idx = spans.partition_point(|s| s.row_start <= global_row);
    let s = spans.get(idx.checked_sub(1)?)?;
    (global_row < s.row_start + s.row_count).then_some(s)
}

#[inline]
fn decode_raw_ple_row_f16(
    src: &[u8],
    scales: &[u8],
    dtype: HfPleDtype,
    weight_scale: f32,
    dst: &mut [u16],
) -> Result<(), EngineError> {
    match dtype {
        HfPleDtype::Bf16 => {
            for (d, c) in dst.iter_mut().zip(src.as_chunks::<2>().0) {
                *d = f32_to_f16_bits(f32::from_bits(u32::from(u16::from_le_bytes(*c)) << 16));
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
        HfPleDtype::Nvfp4E2M1 => {
            let fp8_lut = fp8_e4m3fn_lut();
            for (blk, &s_bits) in scales.iter().enumerate() {
                let scale = fp8_lut[usize::from(s_bits)] * weight_scale;
                let w_blk = &src[blk * 8..blk * 8 + 8];
                let d_blk = &mut dst[blk * 16..blk * 16 + 16];
                for j in 0..8 {
                    let byte = w_blk[j];
                    d_blk[2 * j] =
                        f32_to_f16_bits(NVFP4_E2M1_LUT[usize::from(byte & 0x0F)] * scale);
                    d_blk[2 * j + 1] =
                        f32_to_f16_bits(NVFP4_E2M1_LUT[usize::from((byte >> 4) & 0x0F)] * scale);
                }
            }
        }
        HfPleDtype::Ggml { type_id, .. } => {
            let gt = xedeek_model_io::gguf::GgmlType::from_u32(type_id)?;
            let mut f32_buf = SmallBuf::<f32, 256>::new(dst.len(), 0.0);
            xedeek_model_io::gguf::dequant::dequantize_ggml_row_to_f32(
                gt,
                src,
                dst.len(),
                f32_buf.as_mut_slice(),
                "per_layer_token_embd.weight",
            )?;
            for (d, &v) in dst.iter_mut().zip(f32_buf.as_slice()) {
                *d = f32_to_f16_bits(v);
            }
        }
    }
    Ok(())
}

/// Initialized `O_DIRECT` + `io_uring` PLE table backing, bounded FP16 cache, and telemetry.
pub(crate) struct DirectPleInit {
    pub(crate) backing: PleTableBacking,
    pub(crate) cache: PleCache,
    pub(crate) io_uring_active: bool,
    pub(crate) direct_io_active: bool,
    pub(crate) cache_sets: usize,
    pub(crate) cache_bytes: usize,
}

/// Opens HF PLE shards with `O_DIRECT` + `io_uring` and builds a bounded FP16 LRU cache.
pub(crate) fn open_direct_io_uring_with_cache(
    hf_ple: &HfPleMeta,
    cache_sets: usize,
) -> Result<DirectPleInit, EngineError> {
    let backing = PleTableBacking::open_direct_io_uring(hf_ple)?;
    let cache = PleCache::with_sets(cache_sets, hf_ple.ple_dim, backing.total_rows())?;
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

/// Token N-gram context window passed to [`compute_ple_global_rows`] and [`PleCache::stage_token_f16`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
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
pub fn compute_ple_global_rows(
    meta: &PleMetaBlob,
    window: PleNgramWindow,
    out_rows: &mut [u64],
) -> Result<(), EngineError> {
    let out = out_rows
        .get_mut(..meta.n_heads)
        .ok_or(PleErr("out_rows shorter than meta.n_heads"))?;
    let (half, eos) = (meta.n_heads / 2, meta.eos_token_id);
    let (t0, p1, p2) = (
        i64::from(window.tok_cur),
        i64::from(window.tok_prev1),
        i64::from(window.tok_prev2),
    );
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
    let m = &meta.multipliers;
    let mix2 = (t0 as u64).wrapping_mul(m[0] as u64) ^ (t1 as u64).wrapping_mul(m[1] as u64);
    let mix3 = mix2 ^ (t2 as u64).wrapping_mul(m[2] as u64);
    for (h, dst) in out.iter_mut().enumerate() {
        let mixed = if h < half { mix2 } else { mix3 };
        *dst = (mixed % (meta.vocab_sizes[h] as u64)) + (meta.offsets[h] as u64);
    }
    Ok(())
}

const PREFETCH_UNREAD_BIT: u64 = 1u64 << 63;

#[derive(Clone, Copy, Debug)]
struct PendingDirectRow {
    global_row: u64,
    dtype: HfPleDtype,
    w_req_idx: usize,
    w_bytes: usize,
    sc_req: Option<(usize, usize)>,
}

/// 8-way set-associative FP16 cache for Layer-1 PLE N-gram tables.
#[derive(Clone, Debug)]
pub struct PleCache {
    ple_dim: usize,
    total_rows: u64,
    set_mask: usize,
    zero_token_id: Option<i32>,
    tags: Vec<u64>,
    values: Vec<u16>,
    lru_clock: u64,
    stats: PleCacheStats,
    pending_direct: Vec<PendingDirectRow>,
    direct_reqs: Vec<DirectReadReq>,
    direct_raw_buf: Vec<u8>,
}

impl PleCache {
    /// Creates an 8-way FP16 cache with the default [`PLE_CACHE_SETS`] (`16384`) sets.
    pub fn new(ple_dim: usize, total_rows: u64) -> Result<Self, EngineError> {
        Self::with_sets(PLE_CACHE_SETS, ple_dim, total_rows)
    }

    fn with_sets(num_sets: usize, ple_dim: usize, total_rows: u64) -> Result<Self, EngineError> {
        check_ple_dim(ple_dim)?;
        if num_sets == 0 || !num_sets.is_power_of_two() {
            return Err(PleErr("PLE cache num_sets must be power of two"));
        }
        let lines = num_sets
            .checked_mul(PLE_CACHE_WAYS)
            .ok_or(PleErr("PLE cache overflow"))?;
        let tag_len = lines.checked_mul(2).ok_or(PleErr("PLE tag overflow"))?;
        let val_len = lines
            .checked_mul(ple_dim)
            .ok_or(PleErr("PLE value overflow"))?;
        Ok(Self {
            ple_dim,
            total_rows,
            set_mask: num_sets - 1,
            zero_token_id: Some(IMAGE_PAD_TOKEN_ID),
            tags: vec![0u64; tag_len],
            values: vec![0u16; val_len],
            lru_clock: 0,
            stats: PleCacheStats::default(),
            pending_direct: Vec::new(),
            direct_reqs: Vec::new(),
            direct_raw_buf: Vec::new(),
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

    #[must_use]
    fn capacity_bytes(&self) -> usize {
        self.tags
            .len()
            .saturating_mul(8)
            .saturating_add(self.values.len().saturating_mul(2))
    }

    /// Returns lookup and hit statistics.
    #[must_use]
    pub const fn stats(&self) -> PleCacheStats {
        self.stats
    }

    /// Clears all cached rows and resets the LRU clock.
    pub fn clear(&mut self) {
        self.tags.fill(0);
        self.lru_clock = 0;
        self.pending_direct.clear();
    }

    #[inline]
    fn probe_set(&self, global_row: u64, tk: u64, prefer_read: bool) -> Result<usize, usize> {
        let base = ((global_row as usize) & self.set_mask) * PLE_CACHE_WAYS;
        let (mut victim, mut oldest, mut v_unread, mut empty) = (base, u64::MAX, true, false);
        for w in 0..PLE_CACHE_WAYS {
            let line = base + w;
            let tag = self.tags[line * 2];
            if tag == tk {
                return Ok(line);
            }
            if tag == 0 {
                if !empty {
                    (victim, empty) = (line, true);
                }
            } else if !empty {
                let raw = self.tags[line * 2 + 1];
                let unread = prefer_read && (raw & PREFETCH_UNREAD_BIT) != 0;
                let eff = raw & !PREFETCH_UNREAD_BIT;
                if (!unread && v_unread) || (unread == v_unread && eff < oldest) {
                    (victim, oldest, v_unread) = (line, eff, unread);
                }
            }
        }
        Err(victim)
    }

    #[inline]
    fn contains_row(&self, global_row: u64) -> bool {
        global_row
            .checked_add(1)
            .is_some_and(|tk| self.probe_set(global_row, tk, false).is_ok())
    }

    fn enqueue_direct_windows(
        &mut self,
        spans: &[PleMmapSpan],
        meta: &PleMetaBlob,
        windows: &[PleNgramWindow],
    ) -> Result<(), EngineError> {
        self.direct_reqs.clear();
        self.pending_direct.clear();
        let mut rows = SmallBuf::<u64, 32>::new(meta.n_heads, 0);
        for &win in windows {
            if self.zero_token_id == Some(win.tok_cur) {
                continue;
            }
            compute_ple_global_rows(meta, win, rows.as_mut_slice())?;
            for &gr in rows.as_slice() {
                if gr >= self.total_rows
                    || self.contains_row(gr)
                    || self.pending_direct.iter().any(|p| p.global_row == gr)
                {
                    continue;
                }
                if let Some(s) = find_span(spans, gr) {
                    let needed = if s.scale_row_bytes > 0 { 2 } else { 1 };
                    if self.direct_reqs.len() + needed > DIRECT_PLE_MAX_BATCH {
                        return Ok(());
                    }
                    let w_req_idx = self.direct_reqs.len();
                    self.direct_reqs.push(s.read_req(gr));
                    let sc_req = s.scale_read_req(gr).map(|req| {
                        let idx = self.direct_reqs.len();
                        self.direct_reqs.push(req);
                        (idx, s.scale_row_bytes)
                    });
                    self.pending_direct.push(PendingDirectRow {
                        global_row: gr,
                        dtype: s.dtype,
                        w_req_idx,
                        w_bytes: s.row_bytes,
                        sc_req,
                    });
                }
            }
        }
        Ok(())
    }

    fn finish_direct_read(
        &mut self,
        raw_stride: usize,
        weight_scale: f32,
        read_fn: impl FnOnce(&[DirectReadReq], &mut [u8]) -> Result<(), xedeek_sys::SysError>,
    ) -> Result<(), EngineError> {
        let total_raw = self.direct_reqs.len() * raw_stride;
        if self.direct_raw_buf.len() < total_raw {
            self.direct_raw_buf.resize(total_raw, 0);
        }
        if let Err(err) = read_fn(&self.direct_reqs, &mut self.direct_raw_buf[..total_raw]) {
            self.pending_direct.clear();
            return Err(err.into());
        }
        let mut dec = SmallBuf::<u16, 256>::new(self.ple_dim, 0);
        for i in 0..self.pending_direct.len() {
            let p = self.pending_direct[i];
            let raw = &self.direct_raw_buf[p.w_req_idx * raw_stride..][..p.w_bytes];
            let scales = p.sc_req.map_or(&[][..], |(si, sl)| {
                &self.direct_raw_buf[si * raw_stride..][..sl]
            });
            decode_raw_ple_row_f16(raw, scales, p.dtype, weight_scale, dec.as_mut_slice())?;
            if let Some(tk) = p.global_row.checked_add(1) {
                if let Err(line) = self.probe_set(p.global_row, tk, true) {
                    let off = line * self.ple_dim;
                    self.values[off..off + self.ple_dim].copy_from_slice(dec.as_slice());
                    self.lru_clock += 1;
                    (self.tags[line * 2], self.tags[line * 2 + 1]) =
                        (tk, self.lru_clock | PREFETCH_UNREAD_BIT);
                }
            }
        }
        self.pending_direct.clear();
        Ok(())
    }

    /// Fetches and decodes `global_row` from `backing` into IEEE-754 FP16 bits through the 8-way LRU cache.
    pub fn fetch_row_f16(
        &mut self,
        backing: &PleTableBacking,
        global_row: u64,
    ) -> Result<&[u16], EngineError> {
        let tk = global_row
            .checked_add(1)
            .ok_or(PleErr("PLE global_row overflow"))?;
        self.stats.lookups += 1;
        self.lru_clock += 1;
        let tick = self.lru_clock;
        let line = match self.probe_set(global_row, tk, false) {
            Ok(line) => {
                if (self.tags[line * 2 + 1] & PREFETCH_UNREAD_BIT) == 0 {
                    self.stats.hits += 1;
                }
                self.tags[line * 2 + 1] = tick;
                line
            }
            Err(line) => {
                let off = line * self.ple_dim;
                let dst = &mut self.values[off..off + self.ple_dim];
                if global_row < self.total_rows {
                    backing.decode_row_f16(global_row, self.ple_dim, dst)?;
                } else {
                    dst.fill(0);
                }
                (self.tags[line * 2], self.tags[line * 2 + 1]) = (tk, tick);
                line
            }
        };
        let off = line * self.ple_dim;
        Ok(&self.values[off..off + self.ple_dim])
    }

    fn advise_window(
        &self,
        backing: &PleTableBacking,
        meta: &PleMetaBlob,
        win: PleNgramWindow,
        rows: &mut [u64],
    ) {
        if self.zero_token_id != Some(win.tok_cur)
            && compute_ple_global_rows(meta, win, rows).is_ok()
        {
            for &gr in &*rows {
                if gr < self.total_rows && !self.contains_row(gr) {
                    backing.advise_row_willneed(gr);
                }
            }
        }
    }

    /// Submits non-blocking `O_DIRECT` + `io_uring` prefetches (or `MADV_WILLNEED` hints) for `windows`.
    pub(crate) fn begin_direct_prefetch_windows(
        &mut self,
        backing: &PleTableBacking,
        meta: &PleMetaBlob,
        windows: &[PleNgramWindow],
    ) -> Result<(), EngineError> {
        match backing {
            PleTableBacking::DirectHfMmap { .. } => {
                let mut rows = SmallBuf::<u64, 32>::new(meta.n_heads, 0);
                for &win in windows {
                    self.advise_window(backing, meta, win, rows.as_mut_slice());
                }
            }
            PleTableBacking::InRamCompressed { .. } => {}
            PleTableBacking::DirectIoUring {
                reader,
                spans,
                max_row_bytes,
                weight_scale,
                ..
            } => {
                self.complete_direct_prefetch(reader, *max_row_bytes, *weight_scale)?;
                self.enqueue_direct_windows(spans, meta, windows)?;
                if !self.direct_reqs.is_empty() {
                    if let Err(err) = lock_reader(reader).submit_prefetch(&self.direct_reqs) {
                        self.pending_direct.clear();
                        return Err(err.into());
                    }
                }
            }
        }
        Ok(())
    }

    /// Submits non-blocking `O_DIRECT` + `io_uring` prefetches (or `MADV_WILLNEED` hints) for `toks`.
    pub(crate) fn begin_direct_prefetch_tokens(
        &mut self,
        backing: &PleTableBacking,
        meta: &PleMetaBlob,
        tok_hist: [i32; 2],
        toks: &[i32],
        pos_start: usize,
    ) -> Result<(), EngineError> {
        if toks.is_empty() || matches!(backing, PleTableBacking::InRamCompressed { .. }) {
            return Ok(());
        }
        let count = if let PleTableBacking::DirectIoUring { spans, .. } = backing {
            let reqs_per_head = if spans.iter().any(|s| s.scale_row_bytes > 0) {
                2
            } else {
                1
            };
            toks.len()
                .min((DIRECT_PLE_MAX_BATCH / (meta.n_heads * reqs_per_head).max(1)).max(1))
        } else {
            toks.len()
        };
        let wins = build_token_windows(tok_hist, toks, pos_start, count);
        self.begin_direct_prefetch_windows(backing, meta, wins.as_slice())
    }

    fn complete_direct_prefetch(
        &mut self,
        reader: &Mutex<DirectPleReader>,
        max_row_bytes: usize,
        weight_scale: f32,
    ) -> Result<(), EngineError> {
        if self.pending_direct.is_empty() {
            return Ok(());
        }
        let rs = max_row_bytes.max(2);
        self.finish_direct_read(rs, weight_scale, |_, b| {
            lock_reader(reader).collect_prefetch(rs, b).map(|_| ())
        })
    }

    fn stage_one_window(
        &mut self,
        backing: &PleTableBacking,
        meta: &PleMetaBlob,
        win: PleNgramWindow,
        rows: &mut [u64],
        dst: &mut [u16],
        copy_elems: usize,
    ) -> Result<(), EngineError> {
        if self.zero_token_id == Some(win.tok_cur) {
            dst[..copy_elems].fill(0);
            return Ok(());
        }
        compute_ple_global_rows(meta, win, rows)?;
        let pd = self.ple_dim;
        for (h, &gr) in rows.iter().enumerate() {
            let row = self.fetch_row_f16(backing, gr)?;
            let start = h * pd;
            if start < copy_elems {
                let take = pd.min(copy_elems - start);
                dst[start..start + take].copy_from_slice(&row[..take]);
            }
        }
        Ok(())
    }

    /// Stages a slice of explicit [`PleNgramWindow`]s into `out_f16` (stride `stride_f16` u16/row).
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
        let (nh, copy_elems) = (meta.n_heads, stride_f16.min(meta.n_heads * self.ple_dim));
        if out_f16.len() < m * stride_f16 {
            return Err(PleErr("out_f16 shorter than m * stride_f16"));
        }
        let mut rows = SmallBuf::<u64, 32>::new(nh, 0);

        if let PleTableBacking::DirectIoUring {
            reader,
            spans,
            max_row_bytes,
            weight_scale,
            ..
        } = backing
        {
            self.complete_direct_prefetch(reader, *max_row_bytes, *weight_scale)?;
            let reqs_per_head = if spans.iter().any(|s| s.scale_row_bytes > 0) {
                2
            } else {
                1
            };
            let (rs, chunk_toks) = (
                (*max_row_bytes).max(2),
                (DIRECT_PLE_MAX_BATCH / (nh * reqs_per_head).max(1)).max(1),
            );
            for (cidx, chunk) in windows.chunks(chunk_toks).enumerate() {
                self.enqueue_direct_windows(spans, meta, chunk)?;
                if !self.direct_reqs.is_empty() {
                    self.finish_direct_read(rs, *weight_scale, |r, b| {
                        lock_reader(reader).read_batch(r, rs, b)
                    })?;
                }
                let base = cidx * chunk_toks;
                for (ci, &win) in chunk.iter().enumerate() {
                    let dst = &mut out_f16[(base + ci) * stride_f16..][..stride_f16];
                    self.stage_one_window(
                        backing,
                        meta,
                        win,
                        rows.as_mut_slice(),
                        dst,
                        copy_elems,
                    )?;
                }
            }
            return Ok(());
        }

        if m > 1 && matches!(backing, PleTableBacking::DirectHfMmap { .. }) {
            for &win in &windows[..m.min(PLE_LOOKAHEAD_TOKENS)] {
                self.advise_window(backing, meta, win, rows.as_mut_slice());
            }
        }
        for (ti, &win) in windows.iter().enumerate() {
            if let Some(&la) = windows.get(ti + PLE_LOOKAHEAD_TOKENS) {
                self.advise_window(backing, meta, la, rows.as_mut_slice());
            }
            let dst = &mut out_f16[ti * stride_f16..][..stride_f16];
            self.stage_one_window(backing, meta, win, rows.as_mut_slice(), dst, copy_elems)?;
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
        self.stage_windows_f16(
            backing,
            meta,
            &[window],
            meta.n_heads * self.ple_dim,
            out_f16,
        )
    }

    /// Stages a batch of tokens with `PLE_LOOKAHEAD_TOKENS` (`16`) `MADV_WILLNEED` lookahead
    /// (or batched `O_DIRECT` + `io_uring` reads under [`PleTableBacking::DirectIoUring`]).
    #[expect(
        clippy::too_many_arguments,
        reason = "public API for batched PLE staging"
    )]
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
        let wins = build_token_windows(tok_hist, toks, pos_start, toks.len());
        self.stage_windows_f16(backing, meta, wins.as_slice(), stride_f16, out_f16)
    }
}

fn build_token_windows(
    hist: [i32; 2],
    toks: &[i32],
    pos_start: usize,
    count: usize,
) -> SmallBuf<PleNgramWindow, 64> {
    let mut w = SmallBuf::<PleNgramWindow, 64>::new(count, PleNgramWindow::default());
    for (ti, dst) in w.as_mut_slice().iter_mut().enumerate() {
        let tok_prev1 = if ti >= 1 { toks[ti - 1] } else { hist[1] };
        let tok_prev2 = match ti {
            0 => hist[0],
            1 => hist[1],
            _ => toks[ti - 2],
        };
        *dst = PleNgramWindow {
            tok_prev2,
            tok_prev1,
            tok_cur: toks[ti],
            pos: (pos_start + ti) as i32,
        };
    }
    w
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};
    use xedeek_core::TensorDType;
    use xedeek_model_io::HfPleShardSpan;

    fn test_meta(vocab_sizes: Vec<i64>, offsets: Vec<i64>) -> PleMetaBlob {
        PleMetaBlob {
            ngram_size: 3,
            n_heads: vocab_sizes.len(),
            hc_hidden: 16,
            conv_k: 4,
            eos_token_id: 2,
            multipliers: vec![131, 257, 521],
            vocab_sizes,
            offsets,
            norm_key_w: vec![1.0; 16],
            norm_query_w: vec![1.0; 16],
            norm_conv_w: vec![1.0; 16],
            conv_w: vec![0.0; 64],
        }
    }

    fn run_parity(
        mc: &mut PleCache,
        dc: &mut PleCache,
        (mb, db): (&PleTableBacking, &PleTableBacking),
        meta: &PleMetaBlob,
        toks: &[i32],
        stride: usize,
    ) {
        let (mut om, mut od) = (
            vec![0xFFFFu16; toks.len() * stride],
            vec![0xFFFFu16; toks.len() * stride],
        );
        mc.stage_batch_f16(mb, meta, [5, 6], toks, 10, stride, &mut om)
            .unwrap();
        dc.begin_direct_prefetch_tokens(db, meta, [5, 6], toks, 10)
            .unwrap();
        dc.stage_batch_f16(db, meta, [5, 6], toks, 10, stride, &mut od)
            .unwrap();
        assert_eq!((od, dc.stats()), (om, mc.stats()));
    }

    fn fetch_rows(c: &mut PleCache, b: &PleTableBacking, rows: &[u64]) {
        for &r in rows {
            let _ = c.fetch_row_f16(b, r).unwrap();
        }
    }

    fn fetch_expect(
        c: &mut PleCache,
        b: &PleTableBacking,
        r: u64,
        exp: Option<&[u16]>,
        l: u64,
        h: u64,
    ) {
        let got = c.fetch_row_f16(b, r).unwrap();
        if let Some(e) = exp {
            assert_eq!(got, e);
        }
        assert_eq!(
            c.stats(),
            PleCacheStats {
                lookups: l,
                hits: h
            }
        );
    }

    #[test]
    fn stage_token_f16_respects_zero_token_id_setting() {
        let mut packed = vec![0u8; PleCompressedFormat::W4a16.row_bytes(4)];
        packed[..2].copy_from_slice(&[0x59, 0x2C]);
        packed[2..4].copy_from_slice(&f32_to_f16_bits(0.5).to_le_bytes());
        let b = PleTableBacking::from_ram_compressed(
            PleCompressedFormat::W4a16,
            4,
            8,
            packed.repeat(8),
        )
        .unwrap();
        let meta = test_meta(vec![4, 4], vec![0, 4]);
        let win = PleNgramWindow {
            tok_prev2: 10,
            tok_prev1: 20,
            tok_cur: IMAGE_PAD_TOKEN_ID,
            pos: 5,
        };

        let (mut c0, mut out) = (PleCache::new(4, 8).unwrap(), vec![0xFFFFu16; 8]);
        assert_eq!(c0.zero_token_id(), Some(IMAGE_PAD_TOKEN_ID));
        c0.stage_token_f16(&b, &meta, win, &mut out).unwrap();
        assert_eq!((&out, c0.stats().lookups), (&vec![0u16; 8], 0));

        let mut c1 = PleCache::new(4, 8).unwrap().with_zero_token_id(None);
        c1.stage_token_f16(&b, &meta, win, &mut out).unwrap();
        assert!(out.iter().any(|&v| v != 0) && c1.stats().lookups == 2);
    }

    #[test]
    fn in_ram_q8_backing_dequantizes_accurately_and_caches_hits() {
        let rb = PleCompressedFormat::Q8_0.row_bytes(8);
        let (mut bytes, sh) = (vec![0u8; 2 * rb], f32_to_f16_bits(0.01));
        let qs: [i8; 8] = [-127, -64, -1, 0, 1, 32, 64, 127];
        bytes[rb..rb + 8].copy_from_slice(&qs.map(|v| v as u8));
        bytes[rb + 8..2 * rb].copy_from_slice(&sh.to_le_bytes());

        let b =
            PleTableBacking::from_ram_compressed(PleCompressedFormat::Q8_0, 8, 2, bytes).unwrap();
        let mut cache = PleCache::new(8, 2).unwrap();
        let row = cache.fetch_row_f16(&b, 1).unwrap().to_vec();
        let scale = f16_bits_to_f32(sh);
        let err = row
            .iter()
            .zip(qs)
            .map(|(&h, q)| (f16_bits_to_f32(h) - f32::from(q) * scale).abs())
            .fold(0.0f32, f32::max);
        assert!(err < 0.002, "unexpected Q8_0 PLE error {err}");
        assert_eq!(cache.fetch_row_f16(&b, 1).unwrap(), row.as_slice());
        assert_eq!(cache.stats().hits, 1);
    }

    #[test]
    fn direct_io_uring_matches_direct_hf_mmap_bit_exact_and_caches_hits() {
        static NEXT_ID: AtomicU64 = AtomicU64::new(0);
        let id = NEXT_ID.fetch_add(1, Ordering::Relaxed);
        let path =
            std::env::temp_dir().join(format!("xedeek_ple_direct_{}_{id}.bin", std::process::id()));
        let (dim, rows, pad) = (160usize, 48u64, 137usize);
        let body = (0..(rows as usize) * dim).flat_map(|i| {
            (((((i % 251) as f32 - 125.0) * 0.03125).to_bits() >> 16) as u16).to_le_bytes()
        });
        let payload: Vec<u8> = std::iter::repeat_n(0xA5u8, pad).chain(body).collect();
        std::fs::write(&path, &payload).unwrap();

        let slen = (24 * dim * 2) as u64;
        let shard = |idx, off, row_start| HfPleShardSpan {
            shard_index: idx,
            path: path.clone(),
            byte_offset: off,
            byte_len: slen,
            row_start,
            row_count: 24,
            dtype: HfPleDtype::Bf16,
            scale_span: None,
        };
        let hf_ple = HfPleMeta {
            ple_dim: dim,
            total_rows: rows,
            conv_k: 4,
            proj_dtype: TensorDType::W4A16G128,
            eos_token_id: 2,
            weight_scale: None,
            shards: vec![shard(0, pad as u64, 0), shard(1, pad as u64 + slen, 24)],
        };
        let mb = PleTableBacking::open_direct_hf_mmap(&hf_ple).unwrap();
        let db = PleTableBacking::open_direct_io_uring(&hf_ple).unwrap();
        assert_eq!(mb.mode_name(), "bf16-mmap");
        assert_eq!(db.mode_name(), "bf16-io-uring");
        assert!(db.direct_io_status().is_some());

        let meta = test_meta(vec![12; 4], vec![0, 12, 24, 36]);
        let mut mc = PleCache::with_sets(4, dim, rows).unwrap();
        let mut dc = PleCache::with_sets(4, dim, rows).unwrap();
        let (toks, stride) = ([10i32, 20, 10, IMAGE_PAD_TOKEN_ID, 33], meta.n_heads * dim);
        run_parity(&mut mc, &mut dc, (&mb, &db), &meta, &toks, stride);
        let p1 = dc.stats();
        run_parity(&mut mc, &mut dc, (&mb, &db), &meta, &toks, stride);
        assert_eq!(dc.stats().hits - p1.hits, dc.stats().lookups - p1.lookups);

        let mut tiny = PleCache::with_sets(1, dim, rows).unwrap();
        let r0 = tiny.fetch_row_f16(&db, 0).unwrap().to_vec();
        fetch_rows(&mut tiny, &db, &[1, 2, 3, 4, 5, 6, 7]);
        assert_eq!(
            tiny.stats(),
            PleCacheStats {
                lookups: 8,
                hits: 0
            }
        );
        fetch_expect(&mut tiny, &db, 0, Some(&r0), 9, 1);
        fetch_expect(&mut tiny, &db, 8, None, 10, 1);
        fetch_expect(&mut tiny, &db, 0, Some(&r0), 11, 2);
        fetch_expect(&mut tiny, &db, 1, None, 12, 2);
        let _ = std::fs::remove_file(&path);
    }

    #[test]
    fn nvfp4_ple_direct_io_uring_and_mmap_decode_exact_zero_vram() {
        use xedeek_model_io::HfPleScaleSpan;

        let dir = tempfile::tempdir().unwrap();
        let w_path = dir.path().join("ple_nvfp4_w.bin");
        let s_path = dir.path().join("ple_nvfp4_s.bin");
        let (dim, rows) = (16usize, 8u64);
        // Row 0..4: low nibble 0x2 (+1.0), high nibble 0xC (-2.0) -> byte 0xC2.
        // Scale byte: 0x40 (+2.0 in FP8 E4M3FN) for rows 0..4, 0x38 (+1.0) for rows 4..8; global = 0.25.
        let mut w_payload = vec![0xAAu8; 64];
        w_payload.extend_from_slice(&[0xC2u8; 32]);
        w_payload.extend_from_slice(&[0x22u8; 32]);
        let mut s_payload = vec![0x55u8; 16];
        s_payload.extend_from_slice(&[0x40u8; 4]);
        s_payload.extend_from_slice(&[0x38u8; 4]);
        std::fs::write(&w_path, &w_payload).unwrap();
        std::fs::write(&s_path, &s_payload).unwrap();

        let hf_ple = HfPleMeta {
            ple_dim: dim,
            total_rows: rows,
            conv_k: 4,
            proj_dtype: TensorDType::F16,
            eos_token_id: 2,
            weight_scale: Some(0.25),
            shards: vec![
                HfPleShardSpan {
                    shard_index: 0,
                    path: w_path.clone(),
                    byte_offset: 64,
                    byte_len: 32,
                    row_start: 0,
                    row_count: 4,
                    dtype: HfPleDtype::Nvfp4E2M1,
                    scale_span: Some(HfPleScaleSpan {
                        path: s_path.clone(),
                        byte_offset: 16,
                        byte_len: 4,
                    }),
                },
                HfPleShardSpan {
                    shard_index: 1,
                    path: w_path,
                    byte_offset: 96,
                    byte_len: 32,
                    row_start: 4,
                    row_count: 4,
                    dtype: HfPleDtype::Nvfp4E2M1,
                    scale_span: Some(HfPleScaleSpan {
                        path: s_path,
                        byte_offset: 20,
                        byte_len: 4,
                    }),
                },
            ],
        };

        let mb = PleTableBacking::open_direct_hf_mmap(&hf_ple).unwrap();
        let db = PleTableBacking::open_direct_io_uring(&hf_ple).unwrap();
        assert_eq!(mb.mode_name(), "nvfp4-mmap");
        assert_eq!(db.mode_name(), "nvfp4-io-uring");

        let mut mc = PleCache::with_sets(4, dim, rows).unwrap();
        let mut dc = PleCache::with_sets(4, dim, rows).unwrap();
        let r0_m = mc.fetch_row_f16(&mb, 0).unwrap().to_vec();
        let r0_d = dc.fetch_row_f16(&db, 0).unwrap().to_vec();
        assert_eq!(r0_m, r0_d);
        // Expected: +1.0 * 2.0 * 0.25 = +0.5, -2.0 * 2.0 * 0.25 = -1.0.
        assert!((f16_bits_to_f32(r0_d[0]) - 0.5).abs() < 1e-4);
        assert!((f16_bits_to_f32(r0_d[1]) + 1.0).abs() < 1e-4);

        let r5_d = dc.fetch_row_f16(&db, 5).unwrap().to_vec();
        // Expected: +1.0 * 1.0 * 0.25 = +0.25.
        assert!((f16_bits_to_f32(r5_d[0]) - 0.25).abs() < 1e-4);

        let (mut mc2, mut dc2) = (
            PleCache::with_sets(4, dim, rows).unwrap(),
            PleCache::with_sets(4, dim, rows).unwrap(),
        );
        let meta = test_meta(vec![4, 4], vec![0, 4]);
        let (toks, stride) = ([10i32, 20, IMAGE_PAD_TOKEN_ID, 33], meta.n_heads * dim);
        run_parity(&mut mc2, &mut dc2, (&mb, &db), &meta, &toks, stride);
    }

    fn write_gguf_ple_file(
        path: &std::path::Path,
        gt: xedeek_model_io::gguf::GgmlType,
        rows: u64,
        dim: u64,
        data: &[u8],
    ) {
        let mut out = Vec::new();
        out.extend_from_slice(b"GGUF");
        out.extend_from_slice(&3u32.to_le_bytes());
        out.extend_from_slice(&1u64.to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes());
        let name = b"per_layer_token_embd.weight";
        out.extend_from_slice(&(name.len() as u64).to_le_bytes());
        out.extend_from_slice(name);
        out.extend_from_slice(&2u32.to_le_bytes());
        out.extend_from_slice(&dim.to_le_bytes());
        out.extend_from_slice(&rows.to_le_bytes());
        out.extend_from_slice(&(gt as u32).to_le_bytes());
        out.extend_from_slice(&0u64.to_le_bytes());
        let pad = (32 - (out.len() % 32)) % 32;
        out.resize(out.len() + pad, 0);
        out.extend_from_slice(data);
        std::fs::write(path, out).unwrap();
    }

    fn make_q8_0_row_128(row_val: f32) -> Vec<u8> {
        let mut row = Vec::with_capacity(4 * 34);
        let d = f32_to_f16_bits(0.25).to_le_bytes();
        let q = ((row_val / 0.25).round() as i8) as u8;
        for _ in 0..4 {
            row.extend_from_slice(&d);
            row.extend(std::iter::repeat_n(q, 32));
        }
        row
    }

    #[test]
    fn direct_ple_reader_decodes_external_gguf_ple_shards_zero_vram() {
        use xedeek_model_io::gguf::{GgmlType, GgufLoader};

        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("Qwen4-35B-A3B-ngram-Q8_0.gguf");
        let mut payload = Vec::new();
        payload.extend_from_slice(&make_q8_0_row_128(1.5));
        payload.extend_from_slice(&make_q8_0_row_128(-2.25));
        payload.extend_from_slice(&make_q8_0_row_128(3.75));
        write_gguf_ple_file(&path, GgmlType::Q8_0, 3, 128, &payload);

        let gguf = GgufLoader::open(&path).unwrap();
        let (shard_path, byte_offset, info) = gguf
            .tensor_file_span("per_layer_token_embd.weight")
            .unwrap();
        let hf_ple = HfPleMeta {
            ple_dim: 128,
            total_rows: 3,
            conv_k: 4,
            proj_dtype: TensorDType::Q8_0,
            eos_token_id: 248_044,
            weight_scale: None,
            shards: vec![HfPleShardSpan {
                shard_index: 0,
                path: shard_path.to_path_buf(),
                byte_offset,
                byte_len: info.byte_len,
                row_start: 0,
                row_count: 3,
                dtype: HfPleDtype::Ggml {
                    type_id: GgmlType::Q8_0 as u32,
                    block_elems: GgmlType::Q8_0.block_elems() as u16,
                    block_bytes: GgmlType::Q8_0.block_bytes() as u16,
                },
                scale_span: None,
            }],
        };

        let direct = PleTableBacking::open_direct_io_uring(&hf_ple).unwrap();
        let mmap = PleTableBacking::open_direct_hf_mmap(&hf_ple).unwrap();
        let mut row_d = vec![0u16; 128];
        let mut row_m = vec![0u16; 128];
        direct.decode_row_f16(1, 128, &mut row_d).unwrap();
        mmap.decode_row_f16(1, 128, &mut row_m).unwrap();
        assert_eq!(row_d, row_m);
        assert_eq!(f16_bits_to_f32(row_d[0]), -2.25);

        let mut cache = PleCache::with_sets(4, 128, 3).unwrap();
        let cached = cache.fetch_row_f16(&direct, 2).unwrap();
        assert_eq!(f16_bits_to_f32(cached[127]), 3.75);
    }
}
