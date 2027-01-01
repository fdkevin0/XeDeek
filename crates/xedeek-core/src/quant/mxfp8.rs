//! Unified `MXFP8_G32` (`8.25 bpw`, FP8 E4M3FN + UE8M0 group-32) and `FP8_E4M3`
//! (`8.00 bpw`, FP8 E4M3FN + per-channel / per-tensor FP32 scale) tiled layouts for ESIMD, XMX
//! DPAS, and CPU execution.

use crate::quant::mxfp4::decode_ue8m0_to_f32;
use crate::quant::nvfp4::decode_fp8_e4m3_to_f32;
use crate::quant::{check_len_eq, ref_gemm_f16_x_f32_w, tiled_index, validate_tiled_shape};
use crate::CoreError;

const MXFP8_SHAPE_ERR: &str = "MXFP8_G32 requires N % 16 == 0, K % 32 == 0, and N,K > 0";
const FP8_SHAPE_ERR: &str = "FP8_E4M3 requires N % 16 == 0, K % 32 == 0, and N,K > 0";

/// Layout constants and index math for `MXFP8_G32`.
///
/// - `qweight`: `[N / 16, K / 32, 8, 16]` `u32` (4 FP8 E4M3FN bytes packed LSB-first per `u32`;
///   `128 u32` = `512 B` per `(n_tile, k_group)`).
/// - `scales`: `[N / 16, K / 32, 16]` `u8` (OCP `UE8M0` exponent-only scales; `16 B` per
///   `(n_tile, k_group)`).
pub struct Mxfp8G32Spec;

impl Mxfp8G32Spec {
    /// Number of `K` elements sharing a single UE8M0 scale (`32`).
    pub const GROUP_SIZE: usize = 32;
    /// Tiled `K` block width (`32`).
    pub const K_BLOCK: usize = 32;
    /// Number of FP8 E4M3FN weights packed LSB-first into each `u32` (`4`).
    pub const PACK_PER_U32: usize = 4;
    /// Output-channel tile width (`16` rows).
    pub const TILE_N: usize = 16;
    /// Number of `u32` sub-blocks per `G=32` group (`8`).
    pub const SUBS_PER_GROUP: usize = Self::GROUP_SIZE / Self::PACK_PER_U32;
    /// `u32` words in `qweight` per `(n_tile, k_group)` (`128` = `512 B`).
    pub const U32_PER_TILE_GROUP: usize = Self::SUBS_PER_GROUP * Self::TILE_N;
    /// `u8` scale bytes per `(n_tile, k_group)` (`16` = `16 B`).
    pub const SCALE_U8_PER_TILE_GROUP: usize = Self::TILE_N;

    /// Total `u32` elements in `qweight` for an `[n, k]` matrix.
    #[must_use]
    pub const fn qweight_u32_count(n: usize, k: usize) -> usize {
        n * k / Self::PACK_PER_U32
    }

    /// Total `u8` UE8M0 scales for an `[n, k]` matrix.
    #[must_use]
    pub const fn scale_u8_count(n: usize, k: usize) -> usize {
        n * (k / Self::GROUP_SIZE)
    }

    /// Combined byte size of `qweight` and `scales` (`8.25 bpw`).
    #[must_use]
    pub const fn total_weight_bytes(n: usize, k: usize) -> usize {
        Self::qweight_u32_count(n, k) * core::mem::size_of::<u32>() + Self::scale_u8_count(n, k)
    }

    /// Linear `u32` index into `qweight` for `(n, k_group, sub_in_group)`.
    #[must_use]
    pub const fn qweight_index(
        n: usize,
        k_group: usize,
        sub_in_group: usize,
        num_k_groups: usize,
    ) -> usize {
        tiled_index(
            n,
            k_group,
            sub_in_group,
            num_k_groups,
            Self::SUBS_PER_GROUP,
            Self::TILE_N,
        )
    }

    /// Linear `u8` index into `scales` for `(n, k_group)`.
    #[must_use]
    pub const fn scale_index(n: usize, k_group: usize, num_k_groups: usize) -> usize {
        tiled_index(n, k_group, 0, num_k_groups, 1, Self::TILE_N)
    }
}

/// Validates that `n > 0`, `k > 0`, `n % 16 == 0`, and `k % 32 == 0`.
pub fn validate_mxfp8_shape(n: usize, k: usize) -> Result<(), CoreError> {
    validate_tiled_shape(
        n,
        k,
        Mxfp8G32Spec::TILE_N,
        Mxfp8G32Spec::GROUP_SIZE,
        MXFP8_SHAPE_ERR,
    )
}

/// Zero-float byte-level repack of one FP8 E4M3FN weight row `[k]` into a `TILE_N = 16`
/// tile slice (`[k / 32, 8, 16]` `u32`) at `lane in 0..16`.
#[inline]
pub fn pack_fp8_e4m3_row_into_tile(fp8_row: &[u8], qw_tile: &mut [u32], lane: usize) {
    let num_groups = fp8_row.len() / Mxfp8G32Spec::GROUP_SIZE;
    debug_assert_eq!(fp8_row.len(), num_groups * Mxfp8G32Spec::GROUP_SIZE);
    for kg in 0..num_groups {
        let qw_base = kg * Mxfp8G32Spec::U32_PER_TILE_GROUP;
        let row_base = kg * Mxfp8G32Spec::GROUP_SIZE;
        for sub in 0..Mxfp8G32Spec::SUBS_PER_GROUP {
            let off = row_base + sub * Mxfp8G32Spec::PACK_PER_U32;
            let word = u32::from_le_bytes([
                fp8_row[off],
                fp8_row[off + 1],
                fp8_row[off + 2],
                fp8_row[off + 3],
            ]);
            qw_tile[qw_base + sub * Mxfp8G32Spec::TILE_N + lane] = word;
        }
    }
}

/// Zero-float byte-level repack of one `MXFP8_G32` row `[k]` (`fp8_row`) and `[k / 32]` (`sc_row`)
/// directly into a `TILE_N = 16` tile slice at `lane in 0..16`.
#[inline]
pub fn pack_mxfp8_g32_row_into_tile(
    fp8_row: &[u8],
    sc_row: &[u8],
    qw_tile: &mut [u32],
    sc_tile: &mut [u8],
    lane: usize,
) {
    for (kg, &sc_byte) in sc_row.iter().enumerate() {
        sc_tile[kg * Mxfp8G32Spec::TILE_N + lane] = sc_byte;
    }
    pack_fp8_e4m3_row_into_tile(fp8_row, qw_tile, lane);
}

/// Zero-float pure byte-level repack of row-major `MXFP8_G32` (`FP8_E4M3FN` weights `[n, k]` +
/// `UE8M0` scales `[n, k / 32]`) into canonical `TILE_N = 16` `(qweight, scales)` buffers.
pub fn pack_mxfp8_g32_from_raw(
    raw_fp8: &[u8],
    raw_ue8m0: &[u8],
    n: usize,
    k: usize,
) -> Result<(Vec<u32>, Vec<u8>), CoreError> {
    validate_mxfp8_shape(n, k)?;
    let num_groups = k / Mxfp8G32Spec::GROUP_SIZE;
    check_len_eq("raw_mxfp8_weights", raw_fp8.len(), n * k)?;
    check_len_eq("raw_mxfp8_scales", raw_ue8m0.len(), n * num_groups)?;

    let qw_tile_stride = num_groups * Mxfp8G32Spec::U32_PER_TILE_GROUP;
    let sc_tile_stride = num_groups * Mxfp8G32Spec::SCALE_U8_PER_TILE_GROUP;
    let mut qw = vec![0u32; Mxfp8G32Spec::qweight_u32_count(n, k)];
    let mut sc = vec![0u8; Mxfp8G32Spec::scale_u8_count(n, k)];

    for (nt, (qw_tile, sc_tile)) in qw
        .chunks_exact_mut(qw_tile_stride)
        .zip(sc.chunks_exact_mut(sc_tile_stride))
        .enumerate()
    {
        for lane in 0..Mxfp8G32Spec::TILE_N {
            let row = nt * Mxfp8G32Spec::TILE_N + lane;
            pack_mxfp8_g32_row_into_tile(
                &raw_fp8[row * k..(row + 1) * k],
                &raw_ue8m0[row * num_groups..(row + 1) * num_groups],
                qw_tile,
                sc_tile,
                lane,
            );
        }
    }
    Ok((qw, sc))
}

/// Zero-float byte-level repack of row-interleaved fused `w13` `MXFP8_G32` weights
/// (`[2 * inter, hidden]` where row `2 * r` is gate and row `2 * r + 1` is up) into canonical
/// `TILE_N = 16` tile-interleaved MoE layout (`[gate_tile_0, up_tile_0, gate_tile_1, up_tile_1, ...]`).
pub fn pack_mxfp8_g32_interleaved_w13_from_raw(
    raw_fp8: &[u8],
    raw_ue8m0: &[u8],
    inter: usize,
    hidden: usize,
) -> Result<(Vec<u32>, Vec<u8>), CoreError> {
    validate_mxfp8_shape(inter, hidden)?;
    let num_groups = hidden / Mxfp8G32Spec::GROUP_SIZE;
    let two_inter = inter * 2;
    check_len_eq("raw_mxfp8_w13_weights", raw_fp8.len(), two_inter * hidden)?;
    check_len_eq(
        "raw_mxfp8_w13_scales",
        raw_ue8m0.len(),
        two_inter * num_groups,
    )?;

    let qw_tile_stride = num_groups * Mxfp8G32Spec::U32_PER_TILE_GROUP;
    let sc_tile_stride = num_groups * Mxfp8G32Spec::SCALE_U8_PER_TILE_GROUP;
    let mut qw = vec![0u32; Mxfp8G32Spec::qweight_u32_count(two_inter, hidden)];
    let mut sc = vec![0u8; Mxfp8G32Spec::scale_u8_count(two_inter, hidden)];
    let num_tiles = inter / Mxfp8G32Spec::TILE_N;

    for nt in 0..num_tiles {
        let (g_qw, rest_qw) =
            qw[2 * nt * qw_tile_stride..(2 * nt + 2) * qw_tile_stride].split_at_mut(qw_tile_stride);
        let (g_sc, rest_sc) =
            sc[2 * nt * sc_tile_stride..(2 * nt + 2) * sc_tile_stride].split_at_mut(sc_tile_stride);
        for lane in 0..Mxfp8G32Spec::TILE_N {
            let r = nt * Mxfp8G32Spec::TILE_N + lane;
            let gr = 2 * r;
            let ur = gr + 1;
            pack_mxfp8_g32_row_into_tile(
                &raw_fp8[gr * hidden..(gr + 1) * hidden],
                &raw_ue8m0[gr * num_groups..(gr + 1) * num_groups],
                g_qw,
                g_sc,
                lane,
            );
            pack_mxfp8_g32_row_into_tile(
                &raw_fp8[ur * hidden..(ur + 1) * hidden],
                &raw_ue8m0[ur * num_groups..(ur + 1) * num_groups],
                rest_qw,
                rest_sc,
                lane,
            );
        }
    }
    Ok((qw, sc))
}

/// Packed `(qweight, scales)` pair for one `MXFP8_G32` linear projection.
pub type PackedMxfp8Buffers = (Vec<u32>, Vec<u8>);

/// Zero-float deinterleave + `TILE_N = 16` repack of a fused per-head `[Q_h, Gate_h]` `MXFP8_G32`
/// projection `[2 * n_heads * head_dim, k]` into separate `(q, gate)` `(qweight, scales)` pairs.
pub fn pack_mxfp8_g32_deinterleaved_q_gate(
    raw_fp8: &[u8],
    raw_ue8m0: &[u8],
    n_heads: usize,
    head_dim: usize,
    k: usize,
) -> Result<(PackedMxfp8Buffers, PackedMxfp8Buffers), CoreError> {
    let q_rows = n_heads * head_dim;
    validate_mxfp8_shape(q_rows, k)?;
    let num_groups = k / Mxfp8G32Spec::GROUP_SIZE;
    check_len_eq("raw_q_gate_fp8", raw_fp8.len(), 2 * q_rows * k)?;
    check_len_eq(
        "raw_q_gate_scales",
        raw_ue8m0.len(),
        2 * q_rows * num_groups,
    )?;

    let qw_tile_stride = num_groups * Mxfp8G32Spec::U32_PER_TILE_GROUP;
    let sc_tile_stride = num_groups * Mxfp8G32Spec::SCALE_U8_PER_TILE_GROUP;
    let mut q_qw = vec![0u32; Mxfp8G32Spec::qweight_u32_count(q_rows, k)];
    let mut q_sc = vec![0u8; Mxfp8G32Spec::scale_u8_count(q_rows, k)];
    let mut g_qw = vec![0u32; Mxfp8G32Spec::qweight_u32_count(q_rows, k)];
    let mut g_sc = vec![0u8; Mxfp8G32Spec::scale_u8_count(q_rows, k)];

    for dst_row in 0..q_rows {
        let h = dst_row / head_dim;
        let d = dst_row % head_dim;
        let nt = dst_row / Mxfp8G32Spec::TILE_N;
        let lane = dst_row % Mxfp8G32Spec::TILE_N;
        let src_q = (2 * h) * head_dim + d;
        let src_g = (2 * h + 1) * head_dim + d;
        pack_mxfp8_g32_row_into_tile(
            &raw_fp8[src_q * k..(src_q + 1) * k],
            &raw_ue8m0[src_q * num_groups..(src_q + 1) * num_groups],
            &mut q_qw[nt * qw_tile_stride..(nt + 1) * qw_tile_stride],
            &mut q_sc[nt * sc_tile_stride..(nt + 1) * sc_tile_stride],
            lane,
        );
        pack_mxfp8_g32_row_into_tile(
            &raw_fp8[src_g * k..(src_g + 1) * k],
            &raw_ue8m0[src_g * num_groups..(src_g + 1) * num_groups],
            &mut g_qw[nt * qw_tile_stride..(nt + 1) * qw_tile_stride],
            &mut g_sc[nt * sc_tile_stride..(nt + 1) * sc_tile_stride],
            lane,
        );
    }
    Ok(((q_qw, q_sc), (g_qw, g_sc)))
}

/// Unpacks tiled `MXFP8_G32` buffers back into dense row-major FP32 `W[n, k]`.
pub fn dequantize_unpack_mxfp8_g32(
    qweight: &[u32],
    scales: &[u8],
    n: usize,
    k: usize,
) -> Result<Vec<f32>, CoreError> {
    validate_mxfp8_shape(n, k)?;
    check_len_eq(
        "mxfp8_qweight",
        qweight.len(),
        Mxfp8G32Spec::qweight_u32_count(n, k),
    )?;
    check_len_eq(
        "mxfp8_scales",
        scales.len(),
        Mxfp8G32Spec::scale_u8_count(n, k),
    )?;

    let num_groups = k / Mxfp8G32Spec::GROUP_SIZE;
    let mut dst = vec![0.0f32; n * k];
    for row in 0..n {
        let out_row = &mut dst[row * k..(row + 1) * k];
        for kg in 0..num_groups {
            let s = decode_ue8m0_to_f32(scales[Mxfp8G32Spec::scale_index(row, kg, num_groups)]);
            let grp =
                &mut out_row[kg * Mxfp8G32Spec::GROUP_SIZE..(kg + 1) * Mxfp8G32Spec::GROUP_SIZE];
            for sub in 0..Mxfp8G32Spec::SUBS_PER_GROUP {
                let word = qweight[Mxfp8G32Spec::qweight_index(row, kg, sub, num_groups)];
                let bytes = word.to_le_bytes();
                let base = sub * Mxfp8G32Spec::PACK_PER_U32;
                for j in 0..Mxfp8G32Spec::PACK_PER_U32 {
                    grp[base + j] = decode_fp8_e4m3_to_f32(bytes[j]) * s;
                }
            }
        }
    }
    Ok(dst)
}

/// Exact CPU FP64-accumulated reference GEMM `Y[m, n] = X_f16[m, k] * W_mxfp8^T`.
pub fn ref_gemm_mxfp8_g32(
    x_f16: &[u16],
    qweight: &[u32],
    scales: &[u8],
    m: usize,
    n: usize,
    k: usize,
) -> Result<Vec<f32>, CoreError> {
    if m == 0 {
        return Err(CoreError::InvalidShape("ref_gemm_mxfp8_g32 requires M > 0"));
    }
    check_len_eq("x_f16", x_f16.len(), m * k)?;
    let w_f32 = dequantize_unpack_mxfp8_g32(qweight, scales, n, k)?;
    Ok(ref_gemm_f16_x_f32_w(x_f16, &w_f32, m, n, k))
}

/// Validates that `n > 0`, `k > 0`, `n % 16 == 0`, and `k % 32 == 0` for `FP8_E4M3`.
pub fn validate_fp8_e4m3_shape(n: usize, k: usize) -> Result<(), CoreError> {
    validate_tiled_shape(
        n,
        k,
        Mxfp8G32Spec::TILE_N,
        Mxfp8G32Spec::GROUP_SIZE,
        FP8_SHAPE_ERR,
    )
}

fn expand_fp8_scales(scales: &[f32], n: usize) -> Result<Vec<f32>, CoreError> {
    if scales.iter().any(|s| !s.is_finite()) {
        return Err(CoreError::Validation(
            "FP8_E4M3 weight scales must be finite".into(),
        ));
    }
    if scales.len() == 1 {
        Ok(vec![scales[0]; n])
    } else if scales.len() == n {
        Ok(scales.to_vec())
    } else {
        Err(CoreError::BufferLengthMismatch {
            what: "fp8_e4m3_scales",
            expected: n,
            actual: scales.len(),
        })
    }
}

/// Packed `(qweight, scales_f32)` pair for one `FP8_E4M3` per-channel / per-tensor linear projection.
pub type PackedFp8E4M3Buffers = (Vec<u32>, Vec<f32>);

/// Zero-float byte-level repack of row-major `FP8_E4M3FN` weights `[n, k]` + per-channel `[n]`
/// (or broadcast per-tensor `[1]`) FP32 scales into canonical `TILE_N = 16` `(qweight, scales)`.
pub fn pack_fp8_e4m3_from_raw(
    raw_fp8: &[u8],
    raw_scales: &[f32],
    n: usize,
    k: usize,
) -> Result<PackedFp8E4M3Buffers, CoreError> {
    validate_fp8_e4m3_shape(n, k)?;
    check_len_eq("raw_fp8_weights", raw_fp8.len(), n * k)?;
    let scales = expand_fp8_scales(raw_scales, n)?;

    let num_groups = k / Mxfp8G32Spec::GROUP_SIZE;
    let qw_tile_stride = num_groups * Mxfp8G32Spec::U32_PER_TILE_GROUP;
    let mut qw = vec![0u32; Mxfp8G32Spec::qweight_u32_count(n, k)];
    for (nt, qw_tile) in qw.chunks_exact_mut(qw_tile_stride).enumerate() {
        for lane in 0..Mxfp8G32Spec::TILE_N {
            let row = nt * Mxfp8G32Spec::TILE_N + lane;
            pack_fp8_e4m3_row_into_tile(&raw_fp8[row * k..(row + 1) * k], qw_tile, lane);
        }
    }
    Ok((qw, scales))
}

/// Zero-float deinterleave + `TILE_N = 16` repack of a fused per-head `[Q_h, Gate_h]` `FP8_E4M3`
/// projection `[2 * n_heads * head_dim, k]` into separate `(q, gate)` `(qweight, scales_f32)` pairs.
pub fn pack_fp8_e4m3_deinterleaved_q_gate(
    raw_fp8: &[u8],
    raw_scales: &[f32],
    n_heads: usize,
    head_dim: usize,
    k: usize,
) -> Result<(PackedFp8E4M3Buffers, PackedFp8E4M3Buffers), CoreError> {
    let q_rows = n_heads * head_dim;
    validate_fp8_e4m3_shape(q_rows, k)?;
    check_len_eq("raw_q_gate_fp8", raw_fp8.len(), 2 * q_rows * k)?;
    let full_scales = expand_fp8_scales(raw_scales, 2 * q_rows)?;

    let num_groups = k / Mxfp8G32Spec::GROUP_SIZE;
    let qw_tile_stride = num_groups * Mxfp8G32Spec::U32_PER_TILE_GROUP;
    let mut q_qw = vec![0u32; Mxfp8G32Spec::qweight_u32_count(q_rows, k)];
    let mut g_qw = vec![0u32; Mxfp8G32Spec::qweight_u32_count(q_rows, k)];
    let (mut q_sc, mut g_sc) = (vec![0.0f32; q_rows], vec![0.0f32; q_rows]);

    for dst_row in 0..q_rows {
        let h = dst_row / head_dim;
        let d = dst_row % head_dim;
        let nt = dst_row / Mxfp8G32Spec::TILE_N;
        let lane = dst_row % Mxfp8G32Spec::TILE_N;
        let src_q = (2 * h) * head_dim + d;
        let src_g = (2 * h + 1) * head_dim + d;
        q_sc[dst_row] = full_scales[src_q];
        g_sc[dst_row] = full_scales[src_g];
        pack_fp8_e4m3_row_into_tile(
            &raw_fp8[src_q * k..(src_q + 1) * k],
            &mut q_qw[nt * qw_tile_stride..(nt + 1) * qw_tile_stride],
            lane,
        );
        pack_fp8_e4m3_row_into_tile(
            &raw_fp8[src_g * k..(src_g + 1) * k],
            &mut g_qw[nt * qw_tile_stride..(nt + 1) * qw_tile_stride],
            lane,
        );
    }
    Ok(((q_qw, q_sc), (g_qw, g_sc)))
}

/// Unpacks tiled `FP8_E4M3` buffers + per-channel FP32 scales `[n]` back into dense row-major FP32.
pub fn dequantize_unpack_fp8_e4m3(
    qweight: &[u32],
    scales: &[f32],
    n: usize,
    k: usize,
) -> Result<Vec<f32>, CoreError> {
    validate_fp8_e4m3_shape(n, k)?;
    check_len_eq(
        "fp8_e4m3_qweight",
        qweight.len(),
        Mxfp8G32Spec::qweight_u32_count(n, k),
    )?;
    check_len_eq("fp8_e4m3_scales", scales.len(), n)?;

    let num_groups = k / Mxfp8G32Spec::GROUP_SIZE;
    let mut dst = vec![0.0f32; n * k];
    for row in 0..n {
        let s = scales[row];
        let out_row = &mut dst[row * k..(row + 1) * k];
        for kg in 0..num_groups {
            let grp =
                &mut out_row[kg * Mxfp8G32Spec::GROUP_SIZE..(kg + 1) * Mxfp8G32Spec::GROUP_SIZE];
            for sub in 0..Mxfp8G32Spec::SUBS_PER_GROUP {
                let word = qweight[Mxfp8G32Spec::qweight_index(row, kg, sub, num_groups)];
                let bytes = word.to_le_bytes();
                let base = sub * Mxfp8G32Spec::PACK_PER_U32;
                for j in 0..Mxfp8G32Spec::PACK_PER_U32 {
                    grp[base + j] = decode_fp8_e4m3_to_f32(bytes[j]) * s;
                }
            }
        }
    }
    Ok(dst)
}

/// Exact CPU FP64-accumulated reference GEMM `Y[m, n] = X_f16[m, k] * W_fp8_e4m3^T`.
pub fn ref_gemm_fp8_e4m3(
    x_f16: &[u16],
    qweight: &[u32],
    scales: &[f32],
    m: usize,
    n: usize,
    k: usize,
) -> Result<Vec<f32>, CoreError> {
    if m == 0 {
        return Err(CoreError::InvalidShape("ref_gemm_fp8_e4m3 requires M > 0"));
    }
    check_len_eq("x_f16", x_f16.len(), m * k)?;
    let w_f32 = dequantize_unpack_fp8_e4m3(qweight, scales, n, k)?;
    Ok(ref_gemm_f16_x_f32_w(x_f16, &w_f32, m, n, k))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::f32_to_f16_bits;

    fn make_raw_mxfp8(n: usize, k: usize) -> (Vec<u8>, Vec<u8>) {
        let raw_w = (0..(n * k))
            .map(|i| {
                let mag = ((i * 29 + 7) % 126) as u8;
                let sign = ((i * 3) & 1) as u8;
                (sign << 7) | mag
            })
            .collect();
        let raw_s = (0..(n * (k / 32)))
            .map(|i| 124u8 + ((i * 5) % 7) as u8)
            .collect();
        (raw_w, raw_s)
    }

    fn ref_raw_mxfp8(raw_w: &[u8], raw_s: &[u8], n: usize, k: usize) -> Vec<f32> {
        let ng = k / 32;
        let mut out = vec![0.0f32; n * k];
        for r in 0..n {
            for c in 0..k {
                let w = decode_fp8_e4m3_to_f32(raw_w[r * k + c]);
                let s = decode_ue8m0_to_f32(raw_s[r * ng + c / 32]);
                out[r * k + c] = w * s;
            }
        }
        out
    }

    #[test]
    fn mxfp8_g32_spec_and_bit_exact_roundtrip() {
        assert_eq!(Mxfp8G32Spec::GROUP_SIZE, 32);
        assert_eq!(Mxfp8G32Spec::K_BLOCK, 32);
        assert_eq!(Mxfp8G32Spec::PACK_PER_U32, 4);
        assert_eq!(Mxfp8G32Spec::TILE_N, 16);
        assert_eq!(Mxfp8G32Spec::U32_PER_TILE_GROUP, 128);
        assert_eq!(Mxfp8G32Spec::SCALE_U8_PER_TILE_GROUP, 16);
        assert_eq!(Mxfp8G32Spec::total_weight_bytes(32, 64), 32 * 64 + 64);

        let (n, k) = (32usize, 96usize);
        let (raw_w, raw_s) = make_raw_mxfp8(n, k);
        let (qw, sc) = pack_mxfp8_g32_from_raw(&raw_w, &raw_s, n, k).expect("pack");
        let unpacked = dequantize_unpack_mxfp8_g32(&qw, &sc, n, k).expect("unpack");
        let expected = ref_raw_mxfp8(&raw_w, &raw_s, n, k);
        assert_eq!(unpacked, expected);

        let x_f16: Vec<u16> = (0..(2 * k))
            .map(|i| f32_to_f16_bits(((i % 17) as f32 - 8.0) * 0.125))
            .collect();
        let y = ref_gemm_mxfp8_g32(&x_f16, &qw, &sc, 2, n, k).expect("ref_gemm");
        assert_eq!(y, ref_gemm_f16_x_f32_w(&x_f16, &expected, 2, n, k));
        assert!(validate_mxfp8_shape(16, 32).is_ok());
        assert!(validate_mxfp8_shape(16, 16).is_err());
    }

    #[test]
    fn mxfp8_g32_deinterleaved_q_gate_matches_sliced_rows() {
        let (n_heads, head_dim, k) = (2usize, 16usize, 64usize);
        let q_rows = n_heads * head_dim;
        let (raw_w, raw_s) = make_raw_mxfp8(2 * q_rows, k);
        let ((q_qw, q_sc), (g_qw, g_sc)) =
            pack_mxfp8_g32_deinterleaved_q_gate(&raw_w, &raw_s, n_heads, head_dim, k)
                .expect("deinterleave");
        let full = ref_raw_mxfp8(&raw_w, &raw_s, 2 * q_rows, k);
        let q_deq = dequantize_unpack_mxfp8_g32(&q_qw, &q_sc, q_rows, k).expect("q_deq");
        let g_deq = dequantize_unpack_mxfp8_g32(&g_qw, &g_sc, q_rows, k).expect("g_deq");
        assert_eq!(&q_deq[..16 * k], &full[..16 * k]);
        assert_eq!(&g_deq[..16 * k], &full[16 * k..32 * k]);
        assert_eq!(&q_deq[16 * k..], &full[32 * k..48 * k]);
        assert_eq!(&g_deq[16 * k..], &full[48 * k..]);
    }

    #[test]
    fn fp8_e4m3_per_channel_and_per_tensor_pack_unpack_and_deinterleave() {
        let (n, k) = (32usize, 96usize);
        let (raw_w, _) = make_raw_mxfp8(n, k);
        let ch_scales: Vec<f32> = (0..n).map(|r| 0.001 * (r as f32 + 1.5)).collect();
        let (qw, sc) = pack_fp8_e4m3_from_raw(&raw_w, &ch_scales, n, k).expect("pack ch");
        let unpacked = dequantize_unpack_fp8_e4m3(&qw, &sc, n, k).expect("unpack ch");
        let expected: Vec<f32> = (0..n)
            .flat_map(|r| {
                let sr = ch_scales[r];
                raw_w[r * k..(r + 1) * k]
                    .iter()
                    .map(move |&b| decode_fp8_e4m3_to_f32(b) * sr)
            })
            .collect();
        assert_eq!(unpacked, expected);

        let (qw_t, sc_t) = pack_fp8_e4m3_from_raw(&raw_w, &[0.001_125], n, k).expect("pack tensor");
        assert_eq!(sc_t, vec![0.001_125; n]);
        assert_eq!(qw_t, qw);
        let x_f16: Vec<u16> = (0..(2 * k))
            .map(|i| f32_to_f16_bits(((i % 13) as f32 - 6.0) * 0.125))
            .collect();
        assert_eq!(
            ref_gemm_fp8_e4m3(&x_f16, &qw, &sc, 2, n, k).expect("ref_gemm"),
            ref_gemm_f16_x_f32_w(&x_f16, &expected, 2, n, k)
        );
        assert!(pack_fp8_e4m3_from_raw(&raw_w, &[f32::NAN], n, k).is_err());

        let (n_heads, head_dim, qk) = (2usize, 16usize, 64usize);
        let q_rows = n_heads * head_dim;
        let (qg_w, _) = make_raw_mxfp8(2 * q_rows, qk);
        let qg_s: Vec<f32> = (0..2 * q_rows).map(|r| 0.002 * (r as f32 + 1.0)).collect();
        let ((q_qw, q_sc), (g_qw, g_sc)) =
            pack_fp8_e4m3_deinterleaved_q_gate(&qg_w, &qg_s, n_heads, head_dim, qk)
                .expect("deinterleave fp8");
        let full = dequantize_unpack_fp8_e4m3(
            &pack_fp8_e4m3_from_raw(&qg_w, &qg_s, 2 * q_rows, qk)
                .expect("full")
                .0,
            &qg_s,
            2 * q_rows,
            qk,
        )
        .expect("full deq");
        let q_deq = dequantize_unpack_fp8_e4m3(&q_qw, &q_sc, q_rows, qk).expect("q_deq");
        let g_deq = dequantize_unpack_fp8_e4m3(&g_qw, &g_sc, q_rows, qk).expect("g_deq");
        assert_eq!(&q_deq[..16 * qk], &full[..16 * qk]);
        assert_eq!(&g_deq[..16 * qk], &full[16 * qk..32 * qk]);
        assert_eq!(&q_deq[16 * qk..], &full[32 * qk..48 * qk]);
        assert_eq!(&g_deq[16 * qk..], &full[48 * qk..]);
    }

    #[test]
    fn mxfp8_g32_interleaved_w13_matches_separate_gate_up_tiles() {
        let (inter, k) = (32usize, 64usize);
        let (raw_w, raw_s) = make_raw_mxfp8(2 * inter, k);
        let (qw, sc) = pack_mxfp8_g32_interleaved_w13_from_raw(&raw_w, &raw_s, inter, k)
            .expect("pack interleaved w13");
        let unpacked = dequantize_unpack_mxfp8_g32(&qw, &sc, 2 * inter, k).expect("unpack w13");
        let full = dequantize_unpack_mxfp8_g32(
            &pack_mxfp8_g32_from_raw(&raw_w, &raw_s, 2 * inter, k)
                .expect("pack flat")
                .0,
            &pack_mxfp8_g32_from_raw(&raw_w, &raw_s, 2 * inter, k)
                .expect("pack flat")
                .1,
            2 * inter,
            k,
        )
        .expect("unpack flat");
        // Tile 0 (rows 0..16) = gate rows 0,2,..,30; Tile 1 (rows 16..32) = up rows 1,3,..,31.
        let expected_tile0_gate: Vec<f32> = (0..16)
            .flat_map(|r| full[(2 * r) * k..(2 * r + 1) * k].iter().copied())
            .collect();
        let expected_tile1_up: Vec<f32> = (0..16)
            .flat_map(|r| full[(2 * r + 1) * k..(2 * r + 2) * k].iter().copied())
            .collect();
        assert_eq!(&unpacked[..16 * k], expected_tile0_gate.as_slice());
        assert_eq!(&unpacked[16 * k..32 * k], expected_tile1_up.as_slice());
    }
}
