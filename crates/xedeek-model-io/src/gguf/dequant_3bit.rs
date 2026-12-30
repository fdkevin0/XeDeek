//! Exact upstream `llama.cpp` low-bit (`Q3_K`, `IQ3_XXS`, `IQ3_S`, `Q2_K`, `Q2_0`, `IQ2_XXS`,
//! `IQ2_XS`, `IQ2_S`, `IQ1_M`) row dequantizers (`ggml-common.h` / `ggml-quants.c`), sharing
//! canonical static codebooks from `xedeek_core::quant::lowbit_luts`.

use half::f16;
pub use xedeek_core::quant::lowbit_luts::{
    decode_iq2xs_signs, IQ1S_GRID, IQ2S_GRID, IQ2XS_GRID, IQ2XXS_GRID, IQ3S_GRID, IQ3XXS_GRID,
    KMASK_IQ2XS,
};

const IQ1S_DELTA: f32 = 0.125;

#[inline]
fn read_f16_f32(b: &[u8]) -> f32 {
    f16::from_le_bytes([b[0], b[1]]).to_f32()
}

#[inline]
fn apply_iq3_pair(out: &mut [f32], scale: f32, g1_u32: u32, g2_u32: u32, signs: u8) {
    let g1 = g1_u32.to_le_bytes();
    let g2 = g2_u32.to_le_bytes();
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
        out[j] = scale * f32::from(g1[j]) * s1;
        out[j + 4] = scale * f32::from(g2[j]) * s2;
    }
}

#[inline]
fn apply_iq2_oct(out: &mut [f32], scale: f32, grid_u64: u64, signs: u8) {
    let g = grid_u64.to_le_bytes();
    for j in 0..8 {
        let s = if (signs & KMASK_IQ2XS[j]) != 0 {
            -1.0f32
        } else {
            1.0f32
        };
        out[j] = scale * f32::from(g[j]) * s;
    }
}

/// Dequantizes a `Q2_0` row (`18 B / 64 elems`, `GGML_TYPE_Q2_0 = 42`).
#[inline]
pub(super) fn dequant_q2_0_row(raw_row: &[u8], dst: &mut [f32]) {
    for (blk, out) in raw_row
        .as_chunks::<18>()
        .0
        .iter()
        .zip(dst.as_chunks_mut::<64>().0)
    {
        let d = read_f16_f32(&blk[0..2]);
        let qs = &blk[2..18];
        for (j, slot) in out.iter_mut().enumerate() {
            let q = (qs[j / 4] >> ((j % 4) * 2)) & 0x03;
            *slot = (i32::from(q) - 1) as f32 * d;
        }
    }
}

/// Dequantizes a `Q2_K` row (`84 B / 256 elems`, `dequantize_row_q2_K`).
#[inline]
pub(super) fn dequant_q2_k_row(raw_row: &[u8], dst: &mut [f32]) {
    for (blk, out) in raw_row
        .as_chunks::<84>()
        .0
        .iter()
        .zip(dst.as_chunks_mut::<256>().0)
    {
        let scales = &blk[0..16];
        let qs_all = &blk[16..80];
        let d = read_f16_f32(&blk[80..82]);
        let dmin = read_f16_f32(&blk[82..84]);

        let mut is = 0usize;
        let mut y_off = 0usize;
        for half in 0..2 {
            let q = &qs_all[half * 32..(half + 1) * 32];
            for j in 0..4 {
                let shift = j * 2;
                let sc0 = scales[is];
                is += 1;
                let (dl0, ml0) = (d * f32::from(sc0 & 0x0F), dmin * f32::from(sc0 >> 4));
                for l in 0..16 {
                    out[y_off + l] = dl0 * f32::from((q[l] >> shift) & 3) - ml0;
                }
                y_off += 16;

                let sc1 = scales[is];
                is += 1;
                let (dl1, ml1) = (d * f32::from(sc1 & 0x0F), dmin * f32::from(sc1 >> 4));
                for l in 0..16 {
                    out[y_off + l] = dl1 * f32::from((q[l + 16] >> shift) & 3) - ml1;
                }
                y_off += 16;
            }
        }
    }
}

/// Unpacks the 16 signed 6-bit scales from `block_q3_K.scales[12]` matching `dequantize_row_q3_K`.
#[inline]
pub(super) fn unpack_q3_k_scales(raw: &[u8; 12]) -> [i8; 16] {
    let aux = xedeek_core::quant::lowbit::unpack_q3_k_scale_words(
        u32::from_le_bytes([raw[0], raw[1], raw[2], raw[3]]),
        u32::from_le_bytes([raw[4], raw[5], raw[6], raw[7]]),
        u32::from_le_bytes([raw[8], raw[9], raw[10], raw[11]]),
    );
    let mut out = [0i8; 16];
    for (i, word) in aux.iter().enumerate() {
        for (j, &b) in word.to_le_bytes().iter().enumerate() {
            out[i * 4 + j] = b as i8;
        }
    }
    out
}

/// Dequantizes a `Q3_K` row (`110 B / 256 elems`, `dequantize_row_q3_K`).
#[inline]
pub(super) fn dequant_q3_k_row(raw_row: &[u8], dst: &mut [f32]) {
    for (blk, out) in raw_row
        .as_chunks::<110>()
        .0
        .iter()
        .zip(dst.as_chunks_mut::<256>().0)
    {
        let hm = &blk[0..32];
        let qs_all = &blk[32..96];
        let raw_sc: &[u8; 12] = blk[96..108].try_into().expect("12-byte Q3_K scales");
        let scales = unpack_q3_k_scales(raw_sc);
        let d_all = read_f16_f32(&blk[108..110]);

        let mut is = 0usize;
        let mut y_off = 0usize;
        for half in 0..2 {
            let q = &qs_all[half * 32..(half + 1) * 32];
            for j in 0..4 {
                let shift = j * 2;
                let m = 1u8 << (half * 4 + j);
                let dl0 = d_all * (i32::from(scales[is]) - 32) as f32;
                is += 1;
                for l in 0..16 {
                    let qv = i32::from((q[l] >> shift) & 3) - if (hm[l] & m) != 0 { 0 } else { 4 };
                    out[y_off + l] = dl0 * (qv as f32);
                }
                y_off += 16;

                let dl1 = d_all * (i32::from(scales[is]) - 32) as f32;
                is += 1;
                for l in 0..16 {
                    let qv = i32::from((q[l + 16] >> shift) & 3)
                        - if (hm[l + 16] & m) != 0 { 0 } else { 4 };
                    out[y_off + l] = dl1 * (qv as f32);
                }
                y_off += 16;
            }
        }
    }
}

/// Dequantizes an `IQ3_XXS` row (`98 B / 256 elems`, `dequantize_row_iq3_xxs`).
#[inline]
pub(super) fn dequant_iq3_xxs_row(raw_row: &[u8], dst: &mut [f32]) {
    for (blk, out) in raw_row
        .as_chunks::<98>()
        .0
        .iter()
        .zip(dst.as_chunks_mut::<256>().0)
    {
        let d = read_f16_f32(&blk[0..2]);
        let qs_all = &blk[2..66];
        let scales_and_signs = &blk[66..98];

        for ib32 in 0..8 {
            let aux32 = u32::from_le_bytes([
                scales_and_signs[4 * ib32],
                scales_and_signs[4 * ib32 + 1],
                scales_and_signs[4 * ib32 + 2],
                scales_and_signs[4 * ib32 + 3],
            ]);
            let db = d * (0.5 + (aux32 >> 28) as f32) * 0.5;
            let qs = &qs_all[ib32 * 8..(ib32 + 1) * 8];
            let y_base = ib32 * 32;
            for l in 0..4 {
                let signs = decode_iq2xs_signs(((aux32 >> (7 * l)) & 127) as u8);
                let g1 = IQ3XXS_GRID[usize::from(qs[2 * l])];
                let g2 = IQ3XXS_GRID[usize::from(qs[2 * l + 1])];
                apply_iq3_pair(
                    &mut out[y_base + l * 8..y_base + (l + 1) * 8],
                    db,
                    g1,
                    g2,
                    signs,
                );
            }
        }
    }
}

/// Dequantizes an `IQ3_S` row (`110 B / 256 elems`, `dequantize_row_iq3_s`).
#[inline]
pub(super) fn dequant_iq3_s_row(raw_row: &[u8], dst: &mut [f32]) {
    for (blk, out) in raw_row
        .as_chunks::<110>()
        .0
        .iter()
        .zip(dst.as_chunks_mut::<256>().0)
    {
        let d = read_f16_f32(&blk[0..2]);
        let qs_all = &blk[2..66];
        let qh = &blk[66..74];
        let signs_all = &blk[74..106];
        let scales = &blk[106..110];

        for ib32 in 0..8 {
            let sc_nib = (scales[ib32 / 2] >> (4 * (ib32 % 2))) & 0x0F;
            let db = d * (1 + 2 * i32::from(sc_nib)) as f32;
            let qs = &qs_all[ib32 * 8..(ib32 + 1) * 8];
            let signs = &signs_all[ib32 * 4..(ib32 + 1) * 4];
            let qh_b = usize::from(qh[ib32]);
            let y_base = ib32 * 32;
            for l in 0..4 {
                let i1 = usize::from(qs[2 * l]) | ((qh_b << (8 - 2 * l)) & 256);
                let i2 = usize::from(qs[2 * l + 1]) | ((qh_b << (7 - 2 * l)) & 256);
                apply_iq3_pair(
                    &mut out[y_base + l * 8..y_base + (l + 1) * 8],
                    db,
                    IQ3S_GRID[i1],
                    IQ3S_GRID[i2],
                    signs[l],
                );
            }
        }
    }
}

/// Dequantizes an `IQ2_XXS` row (`66 B / 256 elems`, `dequantize_row_iq2_xxs`).
#[inline]
pub(super) fn dequant_iq2_xxs_row(raw_row: &[u8], dst: &mut [f32]) {
    for (blk, out) in raw_row
        .as_chunks::<66>()
        .0
        .iter()
        .zip(dst.as_chunks_mut::<256>().0)
    {
        let d = read_f16_f32(&blk[0..2]);
        let qs = &blk[2..66];
        for ib32 in 0..8 {
            let aux0 = u32::from_le_bytes([
                qs[ib32 * 8],
                qs[ib32 * 8 + 1],
                qs[ib32 * 8 + 2],
                qs[ib32 * 8 + 3],
            ]);
            let aux1 = u32::from_le_bytes([
                qs[ib32 * 8 + 4],
                qs[ib32 * 8 + 5],
                qs[ib32 * 8 + 6],
                qs[ib32 * 8 + 7],
            ]);
            let db = d * (0.5 + (aux1 >> 28) as f32) * 0.25;
            let y_base = ib32 * 32;
            for l in 0..4 {
                let idx = ((aux0 >> (8 * l)) & 0xFF) as usize;
                let signs = decode_iq2xs_signs(((aux1 >> (7 * l)) & 127) as u8);
                apply_iq2_oct(
                    &mut out[y_base + l * 8..y_base + (l + 1) * 8],
                    db,
                    IQ2XXS_GRID[idx],
                    signs,
                );
            }
        }
    }
}

/// Dequantizes an `IQ2_XS` row (`74 B / 256 elems`, `dequantize_row_iq2_xs`).
#[inline]
pub(super) fn dequant_iq2_xs_row(raw_row: &[u8], dst: &mut [f32]) {
    for (blk, out) in raw_row
        .as_chunks::<74>()
        .0
        .iter()
        .zip(dst.as_chunks_mut::<256>().0)
    {
        let d = read_f16_f32(&blk[0..2]);
        let qs = &blk[2..66];
        let scales = &blk[66..74];
        for ib32 in 0..8 {
            let db = [
                d * (0.5 + f32::from(scales[ib32] & 0x0F)) * 0.25,
                d * (0.5 + f32::from(scales[ib32] >> 4)) * 0.25,
            ];
            let y_base = ib32 * 32;
            for l in 0..4 {
                let q16 = u16::from_le_bytes([qs[ib32 * 8 + l * 2], qs[ib32 * 8 + l * 2 + 1]]);
                let idx = usize::from(q16 & 511);
                let signs = decode_iq2xs_signs((q16 >> 9) as u8);
                apply_iq2_oct(
                    &mut out[y_base + l * 8..y_base + (l + 1) * 8],
                    db[l / 2],
                    IQ2XS_GRID[idx],
                    signs,
                );
            }
        }
    }
}

/// Dequantizes an `IQ2_S` row (`82 B / 256 elems`, `dequantize_row_iq2_s`).
#[inline]
pub(super) fn dequant_iq2_s_row(raw_row: &[u8], dst: &mut [f32]) {
    for (blk, out) in raw_row
        .as_chunks::<82>()
        .0
        .iter()
        .zip(dst.as_chunks_mut::<256>().0)
    {
        let d = read_f16_f32(&blk[0..2]);
        let qs_all = &blk[2..34];
        let signs_all = &blk[34..66];
        let qh = &blk[66..74];
        let scales = &blk[74..82];
        for ib32 in 0..8 {
            let db = [
                d * (0.5 + f32::from(scales[ib32] & 0x0F)) * 0.25,
                d * (0.5 + f32::from(scales[ib32] >> 4)) * 0.25,
            ];
            let qs = &qs_all[ib32 * 4..(ib32 + 1) * 4];
            let signs = &signs_all[ib32 * 4..(ib32 + 1) * 4];
            let qh_b = usize::from(qh[ib32]);
            let y_base = ib32 * 32;
            for l in 0..4 {
                let idx = usize::from(qs[l]) | ((qh_b << (8 - 2 * l)) & 0x300);
                apply_iq2_oct(
                    &mut out[y_base + l * 8..y_base + (l + 1) * 8],
                    db[l / 2],
                    IQ2S_GRID[idx],
                    signs[l],
                );
            }
        }
    }
}

/// Dequantizes an `IQ1_M` row (`56 B / 256 elems`, `dequantize_row_iq1_m`).
#[inline]
pub(super) fn dequant_iq1_m_row(raw_row: &[u8], dst: &mut [f32]) {
    for (blk, out) in raw_row
        .as_chunks::<56>()
        .0
        .iter()
        .zip(dst.as_chunks_mut::<256>().0)
    {
        let qs_all = &blk[0..32];
        let qh_all = &blk[32..48];
        let sc = [
            u16::from_le_bytes([blk[48], blk[49]]),
            u16::from_le_bytes([blk[50], blk[51]]),
            u16::from_le_bytes([blk[52], blk[53]]),
            u16::from_le_bytes([blk[54], blk[55]]),
        ];
        let d_bits =
            (sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0) | ((sc[2] >> 4) & 0x0F00) | (sc[3] & 0xF000);
        let d = f16::from_bits(d_bits).to_f32();

        for ib in 0..8 {
            let sh = 6 * (ib % 2);
            let dl1 = d * (2 * i32::from((sc[ib / 2] >> sh) & 7) + 1) as f32;
            let dl2 = d * (2 * i32::from((sc[ib / 2] >> (sh + 3)) & 7) + 1) as f32;
            let qs = &qs_all[ib * 4..(ib + 1) * 4];
            let qh = &qh_all[ib * 2..(ib + 1) * 2];
            let idx = [
                usize::from(qs[0]) | ((usize::from(qh[0]) << 8) & 0x700),
                usize::from(qs[1]) | ((usize::from(qh[0]) << 4) & 0x700),
                usize::from(qs[2]) | ((usize::from(qh[1]) << 8) & 0x700),
                usize::from(qs[3]) | ((usize::from(qh[1]) << 4) & 0x700),
            ];
            let delta = [
                if (qh[0] & 0x08) != 0 {
                    -IQ1S_DELTA
                } else {
                    IQ1S_DELTA
                },
                if (qh[0] & 0x80) != 0 {
                    -IQ1S_DELTA
                } else {
                    IQ1S_DELTA
                },
                if (qh[1] & 0x08) != 0 {
                    -IQ1S_DELTA
                } else {
                    IQ1S_DELTA
                },
                if (qh[1] & 0x80) != 0 {
                    -IQ1S_DELTA
                } else {
                    IQ1S_DELTA
                },
            ];
            let y_base = ib * 32;
            for l in 0..4 {
                let dl = if l < 2 { dl1 } else { dl2 };
                let grid = IQ1S_GRID[idx[l]].to_le_bytes();
                for j in 0..8 {
                    out[y_base + l * 8 + j] = dl * (f32::from(grid[j] as i8) + delta[l]);
                }
            }
        }
    }
}
