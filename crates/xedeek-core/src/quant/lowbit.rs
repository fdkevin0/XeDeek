//! Zero-float `TILE_N = 16`, `K_BLK = 256` tiled layouts, bit-level GGUF repackers, exact
//! unpackers, and CPU reference GEMMs for native low-bit formats:
//! `IQ4_XS`, `Q3_K`, `IQ3_XXS`, `IQ3_S`, `Q2_K`, `Q2_0`, `IQ2_XXS`, `IQ2_XS`, and `IQ2_S`.

use crate::quant::lowbit_luts::{
    decode_iq2xs_signs, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID, KMASK_IQ2XS,
    KVALUES_IQ4NL,
};
use crate::quant::{check_len_eq, f16_bits_to_f32, ref_gemm_f16_x_f32_w, validate_tiled_shape};
use crate::CoreError;

const LOWBIT_SHAPE_ERR: &str = "low-bit K-quant requires N % 16 == 0, K % 256 == 0, and N,K > 0";

macro_rules! define_lowbit_spec {
    ($(#[doc = $d:literal] $name:ident => ($u32g:expr, $scb:expr, $gguf_b:expr);)+) => {
        $(
            #[doc = $d]
            pub struct $name;
            impl $name {
                /// Super-block width along `K` (`256`).
                pub const GROUP_SIZE: usize = 256;
                /// Tiled `K` block width (`256`).
                pub const K_BLOCK: usize = 256;
                /// Output-channel tile width (`16` rows).
                pub const TILE_N: usize = 16;
                /// `u32` words per `(n_tile, k_group)`.
                pub const U32_PER_TILE_GROUP: usize = $u32g;
                /// Scale byte size per `(n_tile, k_group)`.
                pub const SCALE_U8_PER_TILE_GROUP: usize = $scb;
                /// Raw GGUF block byte size per `256` weights (`4 * 18 = 72` for `Q2_0`).
                pub const GGUF_BLOCK_BYTES: usize = $gguf_b;
            }
        )+
    };
}

define_lowbit_spec! {
    #[doc = "GGUF `IQ4_XS` (`4.250 bpw`): `512 u32` nibbles + `128 B` scales per `(nt, kb256)`."]
    Iq4XsSpec => (512, 128, 136);
    #[doc = "GGUF `Q3_K` (`3.4375 bpw`): `384 u32` split-plane `lo2`/`hi1` + `224 B` scales per `(nt, kb256)`."]
    Q3KSpec => (384, 224, 110);
    #[doc = "GGUF `IQ3_XXS` (`3.0625 bpw`): `384 u32` `(qs_lo, qs_hi, aux32)` + `32 B` `d_f16` per `(nt, kb256)`."]
    Iq3XxsSpec => (384, 32, 98);
    #[doc = "GGUF `IQ3_S` (`3.4375 bpw`): `416 u32` `(qs, signs, qh)` + `96 B` `(d_f16, sc)` per `(nt, kb256)`."]
    Iq3SSpec => (416, 96, 110);
    #[doc = "GGUF `Q2_K` (`2.625 bpw`): `256 u32` 2-bit words + `320 B` scales per `(nt, kb256)`."]
    Q2KSpec => (256, 320, 84);
    #[doc = "GGUF `Q2_0` (`2.250 bpw`): `256 u32` 2-bit words + `128 B` `4 × d_f16` per `(nt, kb256)`."]
    Q2_0Spec => (256, 128, 72);
    #[doc = "GGUF `IQ2_XXS` (`2.0625 bpw`): `256 u32` `(aux0, aux1)` + `32 B` `d_f16` per `(nt, kb256)`."]
    Iq2XxsSpec => (256, 32, 66);
    #[doc = "GGUF `IQ2_XS` (`2.3125 bpw`): `256 u32` packed `u16` pairs + `160 B` `(d_f16, sc)` per `(nt, kb256)`."]
    Iq2XsSpec => (256, 160, 74);
    #[doc = "GGUF `IQ2_S` (`2.5625 bpw`): `288 u32` `(qs, signs, qh)` + `160 B` `(d_f16, sc)` per `(nt, kb256)`."]
    Iq2SSpec => (288, 160, 82);
}

/// Validates that `n > 0`, `k > 0`, `n % 16 == 0`, and `k % 256 == 0`.
pub fn validate_lowbit_shape(n: usize, k: usize) -> Result<(), CoreError> {
    validate_tiled_shape(n, k, 16, 256, LOWBIT_SHAPE_ERR)
}

#[inline]
fn le_u32(b: &[u8]) -> u32 {
    u32::from_le_bytes([b[0], b[1], b[2], b[3]])
}

#[inline]
fn le_u16(b: &[u8]) -> u16 {
    u16::from_le_bytes([b[0], b[1]])
}

#[inline]
fn write_lane_u16(dst: &mut [u8], base: usize, lane: usize, src: &[u8]) {
    dst[base + 2 * lane] = src[0];
    dst[base + 2 * lane + 1] = src[1];
}

#[inline]
fn write_lane_u32_bytes(dst: &mut [u8], base: usize, lane: usize, src: &[u8]) {
    dst[base + 4 * lane..base + 4 * lane + 4].copy_from_slice(&src[..4]);
}

/// Zero-float bit-level repack of one 136-byte GGUF `block_iq4_xs` into `(qw_tile, sc_tile)`.
#[inline]
pub fn pack_iq4_xs_block_into_tile(
    blk: &[u8],
    qw_tile: &mut [u32],
    sc_tile: &mut [u8],
    kg: usize,
    lane: usize,
) {
    debug_assert_eq!(blk.len(), Iq4XsSpec::GGUF_BLOCK_BYTES);
    let sc_base = kg * Iq4XsSpec::SCALE_U8_PER_TILE_GROUP;
    write_lane_u16(sc_tile, sc_base, lane, &blk[0..2]);
    write_lane_u16(sc_tile, sc_base + 32, lane, &blk[2..4]);
    write_lane_u32_bytes(sc_tile, sc_base + 64, lane, &blk[4..8]);

    let qs = &blk[8..136];
    let qw_base = kg * Iq4XsSpec::U32_PER_TILE_GROUP;
    for ib in 0..8 {
        let q = &qs[ib * 16..(ib + 1) * 16];
        let mut w = [0u32; 4];
        for j in 0..8 {
            w[0] |= u32::from(q[j] & 0x0F) << (4 * j);
            w[1] |= u32::from(q[j + 8] & 0x0F) << (4 * j);
            w[2] |= u32::from(q[j] >> 4) << (4 * j);
            w[3] |= u32::from(q[j + 8] >> 4) << (4 * j);
        }
        let sb = qw_base + ib * 64;
        for (p, word) in w.into_iter().enumerate() {
            qw_tile[sb + p * 16 + lane] = word;
        }
    }
}

/// Zero-float bit-level repack of one 110-byte GGUF `block_q3_K` into `(qw_tile, sc_tile)`.
#[inline]
pub fn pack_q3_k_block_into_tile(
    blk: &[u8],
    qw_tile: &mut [u32],
    sc_tile: &mut [u8],
    kg: usize,
    lane: usize,
) {
    debug_assert_eq!(blk.len(), Q3KSpec::GGUF_BLOCK_BYTES);
    let hm = &blk[0..32];
    let qs_all = &blk[32..96];
    let sc_base = kg * Q3KSpec::SCALE_U8_PER_TILE_GROUP;
    write_lane_u16(sc_tile, sc_base, lane, &blk[108..110]);
    write_lane_u32_bytes(sc_tile, sc_base + 32, lane, &blk[96..100]);
    write_lane_u32_bytes(sc_tile, sc_base + 96, lane, &blk[100..104]);
    write_lane_u32_bytes(sc_tile, sc_base + 160, lane, &blk[104..108]);

    let qw_base = kg * Q3KSpec::U32_PER_TILE_GROUP;
    for chunk in 0..4 {
        let half = chunk / 2;
        let q = &qs_all[half * 32..(half + 1) * 32];
        let j0 = (chunk % 2) * 2;
        let j1 = j0 + 1;
        let m0 = 1u8 << (half * 4 + j0);
        let m1 = 1u8 << (half * 4 + j1);
        let (mut lo0, mut lo1, mut lo2, mut lo3) = (0u32, 0u32, 0u32, 0u32);
        let (mut hi0, mut hi1) = (0u32, 0u32);
        for l in 0..16 {
            lo0 |= u32::from((q[l] >> (j0 * 2)) & 3) << (2 * l);
            lo1 |= u32::from((q[l + 16] >> (j0 * 2)) & 3) << (2 * l);
            lo2 |= u32::from((q[l] >> (j1 * 2)) & 3) << (2 * l);
            lo3 |= u32::from((q[l + 16] >> (j1 * 2)) & 3) << (2 * l);
            hi0 |= u32::from((hm[l] & m0) != 0) << l;
            hi0 |= u32::from((hm[l + 16] & m0) != 0) << (16 + l);
            hi1 |= u32::from((hm[l] & m1) != 0) << l;
            hi1 |= u32::from((hm[l + 16] & m1) != 0) << (16 + l);
        }
        let cb = qw_base + chunk * 96;
        for (p, w) in [lo0, lo1, lo2, lo3, hi0, hi1].into_iter().enumerate() {
            qw_tile[cb + p * 16 + lane] = w;
        }
    }
}

/// Zero-float bit-level repack of one 98-byte GGUF `block_iq3_xxs` into `(qw_tile, sc_tile)`.
#[inline]
pub fn pack_iq3_xxs_block_into_tile(
    blk: &[u8],
    qw_tile: &mut [u32],
    sc_tile: &mut [u8],
    kg: usize,
    lane: usize,
) {
    debug_assert_eq!(blk.len(), Iq3XxsSpec::GGUF_BLOCK_BYTES);
    write_lane_u16(
        sc_tile,
        kg * Iq3XxsSpec::SCALE_U8_PER_TILE_GROUP,
        lane,
        &blk[0..2],
    );
    let qs = &blk[2..66];
    let aux = &blk[66..98];
    let qw_base = kg * Iq3XxsSpec::U32_PER_TILE_GROUP;
    for ib32 in 0..8 {
        let gb = qw_base + ib32 * 48;
        qw_tile[gb + lane] = le_u32(&qs[ib32 * 8..]);
        qw_tile[gb + 16 + lane] = le_u32(&qs[ib32 * 8 + 4..]);
        qw_tile[gb + 32 + lane] = le_u32(&aux[ib32 * 4..]);
    }
}

/// Zero-float bit-level repack of one 110-byte GGUF `block_iq3_s` into `(qw_tile, sc_tile)`.
#[inline]
pub fn pack_iq3_s_block_into_tile(
    blk: &[u8],
    qw_tile: &mut [u32],
    sc_tile: &mut [u8],
    kg: usize,
    lane: usize,
) {
    debug_assert_eq!(blk.len(), Iq3SSpec::GGUF_BLOCK_BYTES);
    let sc_base = kg * Iq3SSpec::SCALE_U8_PER_TILE_GROUP;
    write_lane_u16(sc_tile, sc_base, lane, &blk[0..2]);
    write_lane_u32_bytes(sc_tile, sc_base + 32, lane, &blk[106..110]);
    let qs = &blk[2..66];
    let qh = &blk[66..74];
    let signs = &blk[74..106];
    let qw_base = kg * Iq3SSpec::U32_PER_TILE_GROUP;
    for ib32 in 0..8 {
        let gb = qw_base + ib32 * 48;
        qw_tile[gb + lane] = le_u32(&qs[ib32 * 8..]);
        qw_tile[gb + 16 + lane] = le_u32(&qs[ib32 * 8 + 4..]);
        qw_tile[gb + 32 + lane] = le_u32(&signs[ib32 * 4..]);
    }
    qw_tile[qw_base + 384 + lane] = le_u32(&qh[0..4]);
    qw_tile[qw_base + 400 + lane] = le_u32(&qh[4..8]);
}

/// Zero-float bit-level repack of one 84-byte GGUF `block_q2_K` into `(qw_tile, sc_tile)`.
#[inline]
pub fn pack_q2_k_block_into_tile(
    blk: &[u8],
    qw_tile: &mut [u32],
    sc_tile: &mut [u8],
    kg: usize,
    lane: usize,
) {
    debug_assert_eq!(blk.len(), Q2KSpec::GGUF_BLOCK_BYTES);
    let scales = &blk[0..16];
    let qs_all = &blk[16..80];
    let sc_base = kg * Q2KSpec::SCALE_U8_PER_TILE_GROUP;
    write_lane_u16(sc_tile, sc_base, lane, &blk[80..82]);
    write_lane_u16(sc_tile, sc_base + 32, lane, &blk[82..84]);
    let qw_base = kg * Q2KSpec::U32_PER_TILE_GROUP;
    let mut is = 0usize;
    for half in 0..2 {
        let q = &qs_all[half * 32..(half + 1) * 32];
        for j in 0..4 {
            let shift = j * 2;
            for sub in 0..2 {
                let mut word = 0u32;
                let off = sub * 16;
                for l in 0..16 {
                    word |= u32::from((q[off + l] >> shift) & 3) << (2 * l);
                }
                qw_tile[qw_base + is * 16 + lane] = word;
                sc_tile[sc_base + 64 + is * 16 + lane] = scales[is];
                is += 1;
            }
        }
    }
}

/// Zero-float bit-level repack of four 18-byte GGUF `block_q2_0` blocks (`72 B / 256 elems`).
#[inline]
pub fn pack_q2_0_block_into_tile(
    blk72: &[u8],
    qw_tile: &mut [u32],
    sc_tile: &mut [u8],
    kg: usize,
    lane: usize,
) {
    debug_assert_eq!(blk72.len(), Q2_0Spec::GGUF_BLOCK_BYTES);
    let sc_base = kg * Q2_0Spec::SCALE_U8_PER_TILE_GROUP;
    let qw_base = kg * Q2_0Spec::U32_PER_TILE_GROUP;
    for b in 0..4 {
        let blk = &blk72[b * 18..(b + 1) * 18];
        write_lane_u16(sc_tile, sc_base + b * 32, lane, &blk[0..2]);
        for sub in 0..4 {
            qw_tile[qw_base + (b * 4 + sub) * 16 + lane] = le_u32(&blk[2 + sub * 4..]);
        }
    }
}

/// Zero-float bit-level repack of one 66-byte GGUF `block_iq2_xxs` into `(qw_tile, sc_tile)`.
#[inline]
pub fn pack_iq2_xxs_block_into_tile(
    blk: &[u8],
    qw_tile: &mut [u32],
    sc_tile: &mut [u8],
    kg: usize,
    lane: usize,
) {
    debug_assert_eq!(blk.len(), Iq2XxsSpec::GGUF_BLOCK_BYTES);
    write_lane_u16(
        sc_tile,
        kg * Iq2XxsSpec::SCALE_U8_PER_TILE_GROUP,
        lane,
        &blk[0..2],
    );
    let qs = &blk[2..66];
    let qw_base = kg * Iq2XxsSpec::U32_PER_TILE_GROUP;
    for ib32 in 0..8 {
        let gb = qw_base + ib32 * 32;
        qw_tile[gb + lane] = le_u32(&qs[ib32 * 8..]);
        qw_tile[gb + 16 + lane] = le_u32(&qs[ib32 * 8 + 4..]);
    }
}

/// Zero-float bit-level repack of one 74-byte GGUF `block_iq2_xs` into `(qw_tile, sc_tile)`.
#[inline]
pub fn pack_iq2_xs_block_into_tile(
    blk: &[u8],
    qw_tile: &mut [u32],
    sc_tile: &mut [u8],
    kg: usize,
    lane: usize,
) {
    debug_assert_eq!(blk.len(), Iq2XsSpec::GGUF_BLOCK_BYTES);
    let sc_base = kg * Iq2XsSpec::SCALE_U8_PER_TILE_GROUP;
    write_lane_u16(sc_tile, sc_base, lane, &blk[0..2]);
    let qs = &blk[2..66];
    let scales = &blk[66..74];
    let qw_base = kg * Iq2XsSpec::U32_PER_TILE_GROUP;
    for ib32 in 0..8 {
        let gb = qw_base + ib32 * 32;
        qw_tile[gb + lane] = le_u32(&qs[ib32 * 8..]);
        qw_tile[gb + 16 + lane] = le_u32(&qs[ib32 * 8 + 4..]);
        sc_tile[sc_base + 32 + ib32 * 16 + lane] = scales[ib32];
    }
}

/// Zero-float bit-level repack of one 82-byte GGUF `block_iq2_s` into `(qw_tile, sc_tile)`.
#[inline]
pub fn pack_iq2_s_block_into_tile(
    blk: &[u8],
    qw_tile: &mut [u32],
    sc_tile: &mut [u8],
    kg: usize,
    lane: usize,
) {
    debug_assert_eq!(blk.len(), Iq2SSpec::GGUF_BLOCK_BYTES);
    let sc_base = kg * Iq2SSpec::SCALE_U8_PER_TILE_GROUP;
    write_lane_u16(sc_tile, sc_base, lane, &blk[0..2]);
    let qs = &blk[2..34];
    let signs = &blk[34..66];
    let qh = &blk[66..74];
    let scales = &blk[74..82];
    let qw_base = kg * Iq2SSpec::U32_PER_TILE_GROUP;
    for ib32 in 0..8 {
        let gb = qw_base + ib32 * 32;
        qw_tile[gb + lane] = le_u32(&qs[ib32 * 4..]);
        qw_tile[gb + 16 + lane] = le_u32(&signs[ib32 * 4..]);
        sc_tile[sc_base + 32 + ib32 * 16 + lane] = scales[ib32];
    }
    qw_tile[qw_base + 256 + lane] = le_u32(&qh[0..4]);
    qw_tile[qw_base + 272 + lane] = le_u32(&qh[4..8]);
}

/// Zero-float tile-level row repacker shared by all 9 `K_BLK = 256` low-bit formats.
pub fn pack_lowbit_from_gguf_rows(
    raw_blocks: &[u8],
    (n, k): (usize, usize),
    (gguf_blk_bytes, u32_per_blk, sc_per_blk): (usize, usize, usize),
    pack_blk: fn(&[u8], &mut [u32], &mut [u8], usize, usize),
) -> Result<(Vec<u32>, Vec<u8>), CoreError> {
    validate_lowbit_shape(n, k)?;
    let num_groups = k / 256;
    let row_bytes = num_groups * gguf_blk_bytes;
    check_len_eq("raw_lowbit_blocks", raw_blocks.len(), n * row_bytes)?;

    let qw_tile_stride = num_groups * u32_per_blk;
    let sc_tile_stride = num_groups * sc_per_blk;
    let mut qw = vec![0u32; (n / 16) * qw_tile_stride];
    let mut sc = vec![0u8; (n / 16) * sc_tile_stride];

    for (nt, (qw_tile, sc_tile)) in qw
        .chunks_exact_mut(qw_tile_stride)
        .zip(sc.chunks_exact_mut(sc_tile_stride))
        .enumerate()
    {
        for lane in 0..16 {
            let row = nt * 16 + lane;
            let row_slice = &raw_blocks[row * row_bytes..(row + 1) * row_bytes];
            for kg in 0..num_groups {
                pack_blk(
                    &row_slice[kg * gguf_blk_bytes..(kg + 1) * gguf_blk_bytes],
                    qw_tile,
                    sc_tile,
                    kg,
                    lane,
                );
            }
        }
    }
    Ok((qw, sc))
}

/// Interleaves separate gate `[inter, k]` and up `[inter, k]` byte-scale tiled matrices into
/// `[gate_tile_0, up_tile_0, gate_tile_1, up_tile_1, ...]` for fused MoE Gate+Up kernels.
pub fn interleave_tiled_gate_up_u8(
    (g_qw, g_sc): (&[u32], &[u8]),
    (u_qw, u_sc): (&[u32], &[u8]),
    inter: usize,
    k: usize,
    (u32_blk, sc_blk): (usize, usize),
) -> Result<(Vec<u32>, Vec<u8>), CoreError> {
    validate_lowbit_shape(inter, k)?;
    let (num_tiles, num_groups) = (inter / 16, k / 256);
    let (qw_stride, sc_stride) = (num_groups * u32_blk, num_groups * sc_blk);
    let (exp_qw, exp_sc) = (num_tiles * qw_stride, num_tiles * sc_stride);
    check_len_eq("gate_qw", g_qw.len(), exp_qw)?;
    check_len_eq("up_qw", u_qw.len(), exp_qw)?;
    check_len_eq("gate_sc", g_sc.len(), exp_sc)?;
    check_len_eq("up_sc", u_sc.len(), exp_sc)?;

    let mut out_qw = Vec::with_capacity(exp_qw * 2);
    let mut out_sc = Vec::with_capacity(exp_sc * 2);
    for (g, u) in g_qw
        .chunks_exact(qw_stride)
        .zip(u_qw.chunks_exact(qw_stride))
    {
        out_qw.extend_from_slice(g);
        out_qw.extend_from_slice(u);
    }
    for (g, u) in g_sc
        .chunks_exact(sc_stride)
        .zip(u_sc.chunks_exact(sc_stride))
    {
        out_sc.extend_from_slice(g);
        out_sc.extend_from_slice(u);
    }
    Ok((out_qw, out_sc))
}

#[inline]
fn apply_iq3_pair_to_slice(out: &mut [f32], db: f32, g1: u32, g2: u32, signs: u8) {
    let b1 = g1.to_le_bytes();
    let b2 = g2.to_le_bytes();
    for j in 0..4 {
        let s1 = if (signs & KMASK_IQ2XS[j]) != 0 {
            -1.0f32
        } else {
            1.0f32
        };
        let s2 = if (signs & KMASK_IQ2XS[j + 4]) != 0 {
            -1.0f32
        } else {
            1.0f32
        };
        out[j] = db * f32::from(b1[j]) * s1;
        out[j + 4] = db * f32::from(b2[j]) * s2;
    }
}

#[inline]
fn apply_iq2_oct_to_slice(out: &mut [f32], dl: f32, grid_u64: u64, signs: u8) {
    let g = grid_u64.to_le_bytes();
    for j in 0..8 {
        let s = if (signs & KMASK_IQ2XS[j]) != 0 {
            -1.0f32
        } else {
            1.0f32
        };
        out[j] = dl * f32::from(g[j]) * s;
    }
}

/// Decodes one `K_BLK = 256` tile block `(qw_blk, sc_blk)` for `lane` into `out[0..256]`.
#[inline]
pub fn decode_iq4_xs_tile_blk(qw_blk: &[u32], sc_blk: &[u8], lane: usize, out: &mut [f32; 256]) {
    let d = f16_bits_to_f32(le_u16(&sc_blk[2 * lane..]));
    let sc_h = le_u16(&sc_blk[32 + 2 * lane..]);
    let sc_l = le_u32(&sc_blk[64 + 4 * lane..]);
    for ib in 0..8 {
        let lo = ((sc_l >> (4 * ib)) & 0x0F) as i32;
        let hi = i32::from((sc_h >> (2 * ib)) & 3) << 4;
        let dl = d * ((lo | hi) - 32) as f32;
        for p in 0..4 {
            let word = qw_blk[ib * 64 + p * 16 + lane];
            let base = ib * 32 + p * 8;
            for j in 0..8 {
                out[base + j] = dl * f32::from(KVALUES_IQ4NL[((word >> (4 * j)) & 0x0F) as usize]);
            }
        }
    }
}

/// Unpacks the 4 packed scale `u32` words (`16` unsigned 6-bit scales) from `Q3_K`'s `12`-byte
/// `(a0, a1, tmp)` scale payload.
#[inline]
#[must_use]
pub const fn unpack_q3_k_scale_words(a0: u32, a1: u32, tmp: u32) -> [u32; 4] {
    const KMASK1: u32 = 0x0303_0303;
    const KMASK2: u32 = 0x0f0f_0f0f;
    [
        (a0 & KMASK2) | ((tmp & KMASK1) << 4),
        (a1 & KMASK2) | (((tmp >> 2) & KMASK1) << 4),
        ((a0 >> 4) & KMASK2) | (((tmp >> 4) & KMASK1) << 4),
        ((a1 >> 4) & KMASK2) | (((tmp >> 6) & KMASK1) << 4),
    ]
}

/// Decodes one `Q3_K` `K_BLK = 256` tile block for `lane` into `out[0..256]`.
#[inline]
pub fn decode_q3_k_tile_blk(qw_blk: &[u32], sc_blk: &[u8], lane: usize, out: &mut [f32; 256]) {
    let d = f16_bits_to_f32(le_u16(&sc_blk[2 * lane..]));
    let aux = unpack_q3_k_scale_words(
        le_u32(&sc_blk[32 + 4 * lane..]),
        le_u32(&sc_blk[96 + 4 * lane..]),
        le_u32(&sc_blk[160 + 4 * lane..]),
    );
    for (chunk, &aux_c) in aux.iter().enumerate() {
        let cb = chunk * 96;
        let hi0 = qw_blk[cb + 64 + lane];
        let hi1 = qw_blk[cb + 80 + lane];
        for p in 0..4 {
            let sc_b = ((aux_c >> (8 * p)) & 0xFF) as i32;
            let dl = d * (sc_b - 32) as f32;
            let lo = qw_blk[cb + p * 16 + lane];
            let hi = if p < 2 {
                hi0 >> (16 * p)
            } else {
                hi1 >> (16 * (p - 2))
            };
            let base = chunk * 64 + p * 16;
            for l in 0..16 {
                let q3 = (((lo >> (2 * l)) & 3) | (((hi >> l) & 1) << 2)) as i32;
                out[base + l] = dl * (q3 - 4) as f32;
            }
        }
    }
}

/// Decodes one `IQ3_XXS` `K_BLK = 256` tile block for `lane` into `out[0..256]`.
#[inline]
pub fn decode_iq3_xxs_tile_blk(qw_blk: &[u32], sc_blk: &[u8], lane: usize, out: &mut [f32; 256]) {
    let d = f16_bits_to_f32(le_u16(&sc_blk[2 * lane..]));
    for ib32 in 0..8 {
        let gb = ib32 * 48;
        let qlo = qw_blk[gb + lane];
        let qhi = qw_blk[gb + 16 + lane];
        let aux32 = qw_blk[gb + 32 + lane];
        let db = d * (0.5 + (aux32 >> 28) as f32) * 0.5;
        for l in 0..4 {
            let qword = if l < 2 { qlo } else { qhi };
            let sh = (l & 1) * 16;
            let g1 = IQ3XXS_GRID[((qword >> sh) & 0xFF) as usize];
            let g2 = IQ3XXS_GRID[((qword >> (sh + 8)) & 0xFF) as usize];
            let signs = decode_iq2xs_signs(((aux32 >> (7 * l)) & 0x7F) as u8);
            apply_iq3_pair_to_slice(&mut out[ib32 * 32 + l * 8..][..8], db, g1, g2, signs);
        }
    }
}

/// Decodes one `IQ3_S` `K_BLK = 256` tile block for `lane` into `out[0..256]`.
#[inline]
pub fn decode_iq3_s_tile_blk(qw_blk: &[u32], sc_blk: &[u8], lane: usize, out: &mut [f32; 256]) {
    let d = f16_bits_to_f32(le_u16(&sc_blk[2 * lane..]));
    let sc_u32 = le_u32(&sc_blk[32 + 4 * lane..]);
    let qh_lo = qw_blk[384 + lane];
    let qh_hi = qw_blk[400 + lane];
    for ib32 in 0..8 {
        let sc_nib = ((sc_u32 >> (4 * ib32)) & 0x0F) as i32;
        let db = d * (1 + 2 * sc_nib) as f32;
        let qh = ((if ib32 < 4 { qh_lo } else { qh_hi } >> (8 * (ib32 & 3))) & 0xFF) as usize;
        let gb = ib32 * 48;
        let qlo = qw_blk[gb + lane];
        let qhi = qw_blk[gb + 16 + lane];
        let signs_w = qw_blk[gb + 32 + lane];
        for l in 0..4 {
            let qword = if l < 2 { qlo } else { qhi };
            let sh = (l & 1) * 16;
            let i1 = (((qword >> sh) & 0xFF) as usize) | ((qh << (8 - 2 * l)) & 256);
            let i2 = (((qword >> (sh + 8)) & 0xFF) as usize) | ((qh << (7 - 2 * l)) & 256);
            let signs = ((signs_w >> (8 * l)) & 0xFF) as u8;
            apply_iq3_pair_to_slice(
                &mut out[ib32 * 32 + l * 8..][..8],
                db,
                IQ3S_GRID[i1],
                IQ3S_GRID[i2],
                signs,
            );
        }
    }
}

/// Decodes one `Q2_K` `K_BLK = 256` tile block for `lane` into `out[0..256]`.
#[inline]
pub fn decode_q2_k_tile_blk(qw_blk: &[u32], sc_blk: &[u8], lane: usize, out: &mut [f32; 256]) {
    let d = f16_bits_to_f32(le_u16(&sc_blk[2 * lane..]));
    let dmin = f16_bits_to_f32(le_u16(&sc_blk[32 + 2 * lane..]));
    for is in 0..16 {
        let sc = sc_blk[64 + is * 16 + lane];
        let dl = d * f32::from(sc & 0x0F);
        let ml = dmin * f32::from(sc >> 4);
        let word = qw_blk[is * 16 + lane];
        for l in 0..16 {
            out[is * 16 + l] = dl * (((word >> (2 * l)) & 3) as f32) - ml;
        }
    }
}

/// Decodes one `Q2_0` `K_BLK = 256` tile block for `lane` into `out[0..256]`.
#[inline]
pub fn decode_q2_0_tile_blk(qw_blk: &[u32], sc_blk: &[u8], lane: usize, out: &mut [f32; 256]) {
    for is in 0..16 {
        let d = f16_bits_to_f32(le_u16(&sc_blk[(is >> 2) * 32 + 2 * lane..]));
        let word = qw_blk[is * 16 + lane];
        for l in 0..16 {
            out[is * 16 + l] = d * (((word >> (2 * l)) & 3) as f32) - d;
        }
    }
}

/// Decodes one `IQ2_XXS` `K_BLK = 256` tile block for `lane` into `out[0..256]`.
#[inline]
pub fn decode_iq2_xxs_tile_blk(qw_blk: &[u32], sc_blk: &[u8], lane: usize, out: &mut [f32; 256]) {
    let d = f16_bits_to_f32(le_u16(&sc_blk[2 * lane..]));
    for ib32 in 0..8 {
        let w0 = qw_blk[ib32 * 32 + lane];
        let w1 = qw_blk[ib32 * 32 + 16 + lane];
        let db = d * (0.5 + (w1 >> 28) as f32) * 0.25;
        for l in 0..4 {
            let idx = ((w0 >> (8 * l)) & 0xFF) as usize;
            let signs = decode_iq2xs_signs(((w1 >> (7 * l)) & 0x7F) as u8);
            apply_iq2_oct_to_slice(
                &mut out[ib32 * 32 + l * 8..][..8],
                db,
                IQ2XXS_GRID[idx],
                signs,
            );
        }
    }
}

/// Decodes one `IQ2_XS` `K_BLK = 256` tile block for `lane` into `out[0..256]`.
#[inline]
pub fn decode_iq2_xs_tile_blk(qw_blk: &[u32], sc_blk: &[u8], lane: usize, out: &mut [f32; 256]) {
    let d = f16_bits_to_f32(le_u16(&sc_blk[2 * lane..]));
    for ib32 in 0..8 {
        let sc = sc_blk[32 + ib32 * 16 + lane];
        let db = [
            d * (0.5 + f32::from(sc & 0x0F)) * 0.25,
            d * (0.5 + f32::from(sc >> 4)) * 0.25,
        ];
        let w0 = qw_blk[ib32 * 32 + lane];
        let w1 = qw_blk[ib32 * 32 + 16 + lane];
        for l in 0..4 {
            let pair = ((if l < 2 { w0 } else { w1 }) >> ((l & 1) * 16)) & 0xFFFF;
            let idx = (pair & 511) as usize;
            let signs = decode_iq2xs_signs((pair >> 9) as u8);
            apply_iq2_oct_to_slice(
                &mut out[ib32 * 32 + l * 8..][..8],
                db[l / 2],
                IQ2XS_GRID[idx],
                signs,
            );
        }
    }
}

/// Decodes one `IQ2_S` `K_BLK = 256` tile block for `lane` into `out[0..256]`.
#[inline]
pub fn decode_iq2_s_tile_blk(qw_blk: &[u32], sc_blk: &[u8], lane: usize, out: &mut [f32; 256]) {
    let d = f16_bits_to_f32(le_u16(&sc_blk[2 * lane..]));
    let qh_lo = qw_blk[256 + lane];
    let qh_hi = qw_blk[272 + lane];
    for ib32 in 0..8 {
        let sc = sc_blk[32 + ib32 * 16 + lane];
        let db = [
            d * (0.5 + f32::from(sc & 0x0F)) * 0.25,
            d * (0.5 + f32::from(sc >> 4)) * 0.25,
        ];
        let qh = ((if ib32 < 4 { qh_lo } else { qh_hi } >> (8 * (ib32 & 3))) & 0xFF) as usize;
        let qs_w = qw_blk[ib32 * 32 + lane];
        let signs_w = qw_blk[ib32 * 32 + 16 + lane];
        for l in 0..4 {
            let idx = (((qs_w >> (8 * l)) & 0xFF) as usize) | ((qh << (8 - 2 * l)) & 0x300);
            let signs = ((signs_w >> (8 * l)) & 0xFF) as u8;
            apply_iq2_oct_to_slice(
                &mut out[ib32 * 32 + l * 8..][..8],
                db[l / 2],
                IQ2S_GRID[idx],
                signs,
            );
        }
    }
}

/// Unpacks any `K_BLK = 256` tiled low-bit format into dense row-major FP32 `W[n, k]`.
pub fn dequantize_unpack_lowbit(
    qweight: &[u32],
    scales: &[u8],
    (n, k): (usize, usize),
    (u32_blk, sc_blk): (usize, usize),
    decode_blk: fn(&[u32], &[u8], usize, &mut [f32; 256]),
) -> Result<Vec<f32>, CoreError> {
    validate_lowbit_shape(n, k)?;
    let num_groups = k / 256;
    check_len_eq(
        "lowbit_qweight",
        qweight.len(),
        (n / 16) * num_groups * u32_blk,
    )?;
    check_len_eq(
        "lowbit_scales",
        scales.len(),
        (n / 16) * num_groups * sc_blk,
    )?;

    let mut dst = vec![0.0f32; n * k];
    let mut tmp = [0.0f32; 256];
    for row in 0..n {
        let (nt, lane) = (row / 16, row % 16);
        let out_row = &mut dst[row * k..(row + 1) * k];
        for kg in 0..num_groups {
            let qw_off = (nt * num_groups + kg) * u32_blk;
            let sc_off = (nt * num_groups + kg) * sc_blk;
            decode_blk(
                &qweight[qw_off..qw_off + u32_blk],
                &scales[sc_off..sc_off + sc_blk],
                lane,
                &mut tmp,
            );
            out_row[kg * 256..(kg + 1) * 256].copy_from_slice(&tmp);
        }
    }
    Ok(dst)
}

/// Exact CPU FP64-accumulated reference GEMM `Y[m, n] = X_f16[m, k] * W_lowbit^T`.
pub fn ref_gemm_lowbit(
    x_f16: &[u16],
    qweight: &[u32],
    scales: &[u8],
    (m, n, k): (usize, usize, usize),
    blk_strides: (usize, usize),
    decode_blk: fn(&[u32], &[u8], usize, &mut [f32; 256]),
) -> Result<Vec<f32>, CoreError> {
    if m == 0 {
        return Err(CoreError::InvalidShape("ref_gemm_lowbit requires M > 0"));
    }
    check_len_eq("x_f16", x_f16.len(), m * k)?;
    let w_f32 = dequantize_unpack_lowbit(qweight, scales, (n, k), blk_strides, decode_blk)?;
    Ok(ref_gemm_f16_x_f32_w(x_f16, &w_f32, m, n, k))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::f32_to_f16_bits;
    use crate::quant::lowbit_luts::{build_lowbit_lut_blob, LOWBIT_LUT_TOTAL_BYTES};

    fn make_raw_blocks(n: usize, k: usize, blk_b: usize, f16_offs: &[usize]) -> Vec<u8> {
        let nb = n * (k / 256);
        let mut raw = vec![0u8; nb * blk_b];
        for b in 0..nb {
            let blk = &mut raw[b * blk_b..(b + 1) * blk_b];
            for (i, slot) in blk.iter_mut().enumerate() {
                *slot = ((b * 37 + i * 17 + 9) & 0xFF) as u8;
            }
            for (idx, &off) in f16_offs.iter().enumerate() {
                let d = f32_to_f16_bits(0.03125 * (1.0 + ((b + idx) % 5) as f32));
                blk[off..off + 2].copy_from_slice(&d.to_le_bytes());
            }
        }
        raw
    }

    #[test]
    fn ksigns_parity_formula_and_lut_blob_are_exact() {
        const REF_KSIGNS: [u8; 16] = [
            0, 129, 130, 3, 132, 5, 6, 135, 136, 9, 10, 139, 12, 141, 142, 15,
        ];
        assert_eq!(decode_iq2xs_signs(0), REF_KSIGNS[0]);
        assert_eq!(decode_iq2xs_signs(1), REF_KSIGNS[1]);
        assert_eq!(decode_iq2xs_signs(7), REF_KSIGNS[7]);
        assert_eq!(decode_iq2xs_signs(15), REF_KSIGNS[15]);
        assert_eq!(decode_iq2xs_signs(127), 255);
        assert_eq!(build_lowbit_lut_blob().len(), LOWBIT_LUT_TOTAL_BYTES);
    }

    #[test]
    fn all_nine_lowbit_formats_zero_float_repack_and_interleave() {
        let (n, k) = (32usize, 512usize);
        let x_f16: Vec<u16> = (0..k)
            .map(|i| f32_to_f16_bits(((i % 19) as f32 - 9.0) * 0.0625))
            .collect();
        let check = |u32_blk: usize,
                     sc_blk: usize,
                     blk_b: usize,
                     f16_offs: &[usize],
                     pack: fn(&[u8], &mut [u32], &mut [u8], usize, usize),
                     dec: fn(&[u32], &[u8], usize, &mut [f32; 256])| {
            let raw = make_raw_blocks(n, k, blk_b, f16_offs);
            let (qw, sc) = pack_lowbit_from_gguf_rows(&raw, (n, k), (blk_b, u32_blk, sc_blk), pack)
                .expect("pack");
            assert_eq!(qw.len() * 4 + sc.len(), raw.len());
            let y =
                ref_gemm_lowbit(&x_f16, &qw, &sc, (1, n, k), (u32_blk, sc_blk), dec).expect("gemm");
            assert_eq!(y.len(), n);
            assert!(y.iter().all(|v| v.is_finite()));
            let (iqw, isc) =
                interleave_tiled_gate_up_u8((&qw, &sc), (&qw, &sc), n, k, (u32_blk, sc_blk))
                    .expect("inter");
            assert_eq!(iqw.len(), qw.len() * 2);
            assert_eq!(isc.len(), sc.len() * 2);
        };
        check(
            Iq4XsSpec::U32_PER_TILE_GROUP,
            Iq4XsSpec::SCALE_U8_PER_TILE_GROUP,
            136,
            &[0],
            pack_iq4_xs_block_into_tile,
            decode_iq4_xs_tile_blk,
        );
        check(
            Q3KSpec::U32_PER_TILE_GROUP,
            Q3KSpec::SCALE_U8_PER_TILE_GROUP,
            110,
            &[108],
            pack_q3_k_block_into_tile,
            decode_q3_k_tile_blk,
        );
        check(
            Iq3XxsSpec::U32_PER_TILE_GROUP,
            Iq3XxsSpec::SCALE_U8_PER_TILE_GROUP,
            98,
            &[0],
            pack_iq3_xxs_block_into_tile,
            decode_iq3_xxs_tile_blk,
        );
        check(
            Iq3SSpec::U32_PER_TILE_GROUP,
            Iq3SSpec::SCALE_U8_PER_TILE_GROUP,
            110,
            &[0],
            pack_iq3_s_block_into_tile,
            decode_iq3_s_tile_blk,
        );
        check(
            Q2KSpec::U32_PER_TILE_GROUP,
            Q2KSpec::SCALE_U8_PER_TILE_GROUP,
            84,
            &[80, 82],
            pack_q2_k_block_into_tile,
            decode_q2_k_tile_blk,
        );
        check(
            Q2_0Spec::U32_PER_TILE_GROUP,
            Q2_0Spec::SCALE_U8_PER_TILE_GROUP,
            72,
            &[0, 18, 36, 54],
            pack_q2_0_block_into_tile,
            decode_q2_0_tile_blk,
        );
        check(
            Iq2XxsSpec::U32_PER_TILE_GROUP,
            Iq2XxsSpec::SCALE_U8_PER_TILE_GROUP,
            66,
            &[0],
            pack_iq2_xxs_block_into_tile,
            decode_iq2_xxs_tile_blk,
        );
        check(
            Iq2XsSpec::U32_PER_TILE_GROUP,
            Iq2XsSpec::SCALE_U8_PER_TILE_GROUP,
            74,
            &[0],
            pack_iq2_xs_block_into_tile,
            decode_iq2_xs_tile_blk,
        );
        check(
            Iq2SSpec::U32_PER_TILE_GROUP,
            Iq2SSpec::SCALE_U8_PER_TILE_GROUP,
            82,
            &[0],
            pack_iq2_s_block_into_tile,
            decode_iq2_s_tile_blk,
        );
    }
}
