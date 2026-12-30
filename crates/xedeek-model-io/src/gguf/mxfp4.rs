//! Lossless GGML `MXFP4` (`type 39`) expert weight & bias repacker for `gpt-oss` GGUFs.

use bytemuck::cast_slice;
use xedeek_core::quant::f32_to_f16_bits;
use xedeek_core::quant::mxfp4::{validate_mxfp4_shape, Mxfp4G32Spec};

use super::dequant::{dequantize_ggml_rows_to_f32, pack_planar16_nibbles_to_u32x4};
use super::{GgmlType, GgufLoader};
use crate::load::{concat_u32_and, par_collect_experts};
use crate::mxfp4::PackedMxfp4Experts;
use crate::HfError;

fn repack_mxfp4_row_into_tile(
    raw_row: &[u8],
    dst_row: usize,
    num_k_blocks: usize,
    qw: &mut [u32],
    sc: &mut [u8],
    tensor_name: &str,
) -> Result<(), HfError> {
    for kb in 0..num_k_blocks {
        for g in 0..Mxfp4G32Spec::GROUPS_PER_KBLOCK {
            let blk_idx = kb * Mxfp4G32Spec::GROUPS_PER_KBLOCK + g;
            let blk = &raw_row[blk_idx * 17..(blk_idx + 1) * 17];
            let e = blk[0];
            if e == 0xFF {
                return Err(HfError::UnsupportedDtype(format!(
                    "GGML MXFP4 block in `{tensor_name}` uses exponent e=0xFF (2^127), incompatible with OCP MX UE8M0"
                )));
            }
            sc[Mxfp4G32Spec::scale_index(dst_row, kb, g, num_k_blocks)] = e;
            for (sub_in_g, &word) in pack_planar16_nibbles_to_u32x4(&blk[1..17])
                .iter()
                .enumerate()
            {
                qw[Mxfp4G32Spec::qweight_index(dst_row, kb, g * 4 + sub_in_g, num_k_blocks)] = word;
            }
        }
    }
    Ok(())
}

/// Losslessly repacks a GGML `MXFP4` 2D matrix `[rows, cols]` (`block_mxfp4` planar nibbles)
/// into XeDeek's canonical tiled `Mxfp4G32Spec` `(qweight, scales)`, rejecting `e == 0xFF`.
pub fn repack_ggml_mxfp4_to_mxfp4_g32(
    raw: &[u8],
    rows: usize,
    cols: usize,
    tensor_name: &str,
) -> Result<(Vec<u32>, Vec<u8>), HfError> {
    validate_mxfp4_shape(rows, cols)?;
    let row_bytes = (cols / 32) * 17;
    if raw.len() != rows * row_bytes {
        return Err(HfError::InvalidShape(format!(
            "GGML MXFP4 `{tensor_name}` byte len {} != expected {}",
            raw.len(),
            rows * row_bytes
        )));
    }
    let num_k_blocks = cols / Mxfp4G32Spec::K_BLOCK;
    let mut qw = vec![0u32; Mxfp4G32Spec::qweight_u32_count(rows, cols)];
    let mut sc = vec![0u8; Mxfp4G32Spec::scale_u8_count(rows, cols)];
    for r in 0..rows {
        repack_mxfp4_row_into_tile(
            &raw[r * row_bytes..(r + 1) * row_bytes],
            r,
            num_k_blocks,
            &mut qw,
            &mut sc,
            tensor_name,
        )?;
    }
    Ok((qw, sc))
}

/// Losslessly repacks already de-interleaved GGML `MXFP4` `gate` (`[inter, cols]`) and `up`
/// (`[inter, cols]`) matrices into XeDeek's tile-interleaved `[gate_t0, up_t0, ...]` `Mxfp4G32Spec`.
pub fn repack_ggml_mxfp4_gate_up_to_mxfp4_g32(
    raw_gate: &[u8],
    raw_up: &[u8],
    inter: usize,
    cols: usize,
    tensor_name: &str,
) -> Result<(Vec<u32>, Vec<u8>), HfError> {
    validate_mxfp4_shape(inter, cols)?;
    let row_bytes = (cols / 32) * 17;
    let expected = inter * row_bytes;
    if raw_gate.len() != expected || raw_up.len() != expected {
        return Err(HfError::InvalidShape(format!(
            "GGML MXFP4 gate/up `{tensor_name}` byte len ({}, {}) != expected {expected}",
            raw_gate.len(),
            raw_up.len()
        )));
    }
    let num_k_blocks = cols / Mxfp4G32Spec::K_BLOCK;
    let mut qw = vec![0u32; Mxfp4G32Spec::qweight_u32_count(2 * inter, cols)];
    let mut sc = vec![0u8; Mxfp4G32Spec::scale_u8_count(2 * inter, cols)];
    for r in 0..inter {
        let (nt, lane) = (r / Mxfp4G32Spec::TILE_N, r % Mxfp4G32Spec::TILE_N);
        repack_mxfp4_row_into_tile(
            &raw_gate[r * row_bytes..(r + 1) * row_bytes],
            (2 * nt) * Mxfp4G32Spec::TILE_N + lane,
            num_k_blocks,
            &mut qw,
            &mut sc,
            tensor_name,
        )?;
        repack_mxfp4_row_into_tile(
            &raw_up[r * row_bytes..(r + 1) * row_bytes],
            (2 * nt + 1) * Mxfp4G32Spec::TILE_N + lane,
            num_k_blocks,
            &mut qw,
            &mut sc,
            tensor_name,
        )?;
    }
    Ok((qw, sc))
}

fn load_gguf_1d_or_2d_f32(gguf: &GgufLoader, name: &str) -> Result<Vec<f32>, HfError> {
    let info = gguf.tensor_info(name)?;
    let raw = gguf.read_tensor_bytes(name)?;
    dequantize_ggml_rows_to_f32(info.ggml_type, &raw, info.total_rows, info.cols, name)
}

fn tile_deinterleaved_gu_bias_f16(
    gate_bias: &[f32],
    up_bias: &[f32],
    num_experts: usize,
    inter: usize,
) -> Result<Vec<u8>, HfError> {
    if gate_bias.len() != num_experts * inter || up_bias.len() != num_experts * inter {
        return Err(HfError::InvalidShape(format!(
            "gpt-oss GGUF expert gate/up bias len ({}, {}) != {}",
            gate_bias.len(),
            up_bias.len(),
            num_experts * inter
        )));
    }
    let num_tiles = inter / Mxfp4G32Spec::TILE_N;
    let mut out_u16 = vec![0u16; num_experts * 2 * inter];
    for e in 0..num_experts {
        let g_src = &gate_bias[e * inter..(e + 1) * inter];
        let u_src = &up_bias[e * inter..(e + 1) * inter];
        let dst = &mut out_u16[e * 2 * inter..(e + 1) * 2 * inter];
        for nt in 0..num_tiles {
            let g_base = (2 * nt) * Mxfp4G32Spec::TILE_N;
            let u_base = (2 * nt + 1) * Mxfp4G32Spec::TILE_N;
            for lane in 0..Mxfp4G32Spec::TILE_N {
                let idx = nt * Mxfp4G32Spec::TILE_N + lane;
                dst[g_base + lane] = f32_to_f16_bits(g_src[idx]);
                dst[u_base + lane] = f32_to_f16_bits(u_src[idx]);
            }
        }
    }
    Ok(cast_slice::<u16, u8>(&out_u16).to_vec())
}

/// Streams and losslessly repacks all `num_experts` `MXFP4` (`type 39`) experts and optional
/// already-deinterleaved biases for one `gpt-oss` GGUF layer into [`PackedMxfp4Experts`].
pub fn stream_gguf_mxfp4_experts_layer(
    gguf: &GgufLoader,
    layer: usize,
    num_experts: usize,
    inter: usize,
    hidden: usize,
) -> Result<PackedMxfp4Experts, HfError> {
    let pfx = format!("blk.{layer}");
    let gate_exps = format!("{pfx}.ffn_gate_exps.weight");
    let up_exps = format!("{pfx}.ffn_up_exps.weight");
    let gu_exps = format!("{pfx}.ffn_gate_up_exps.weight");
    let dn_exps = format!("{pfx}.ffn_down_exps.weight");

    for key in [&gate_exps, &up_exps, &gu_exps, &dn_exps] {
        if gguf.has_tensor(key) {
            let dt = gguf.tensor_info(key)?.ggml_type;
            if dt != GgmlType::MXFP4 {
                return Err(HfError::UnsupportedDtype(format!(
                    "expected MXFP4 for gpt-oss `{key}`, got {}",
                    dt.name()
                )));
            }
        }
    }

    let gu_parts = if gguf.has_tensor(&gate_exps) && gguf.has_tensor(&up_exps) {
        par_collect_experts(num_experts, |e| {
            let raw_g = gguf.read_tensor_rows_bytes(&gate_exps, e * inter, inter)?;
            let raw_u = gguf.read_tensor_rows_bytes(&up_exps, e * inter, inter)?;
            repack_ggml_mxfp4_gate_up_to_mxfp4_g32(&raw_g, &raw_u, inter, hidden, &gate_exps)
        })?
    } else if gguf.has_tensor(&gu_exps) {
        par_collect_experts(num_experts, |e| {
            let base = e * 2 * inter;
            let raw_g = gguf.read_tensor_rows_bytes(&gu_exps, base, inter)?;
            let raw_u = gguf.read_tensor_rows_bytes(&gu_exps, base + inter, inter)?;
            repack_ggml_mxfp4_gate_up_to_mxfp4_g32(&raw_g, &raw_u, inter, hidden, &gu_exps)
        })?
    } else {
        return Err(HfError::MissingAsset(format!(
            "missing `{gate_exps}`/`{up_exps}` or `{gu_exps}` in gpt-oss GGUF"
        )));
    };

    let dn_parts = par_collect_experts(num_experts, |e| {
        let raw_d = gguf.read_tensor_rows_bytes(&dn_exps, e * hidden, hidden)?;
        repack_ggml_mxfp4_to_mxfp4_g32(&raw_d, hidden, inter, &dn_exps)
    })?;
    let ((gu_qw, gu_sc), (dn_qw, dn_sc)) = (concat_u32_and(gu_parts), concat_u32_and(dn_parts));

    let gate_b_key = format!("{pfx}.ffn_gate_exps.bias");
    let up_b_key = format!("{pfx}.ffn_up_exps.bias");
    let gu_b_key = format!("{pfx}.ffn_gate_up_exps.bias");
    let gu_bias_f16 = if gguf.has_tensor(&gate_b_key) && gguf.has_tensor(&up_b_key) {
        let gb = load_gguf_1d_or_2d_f32(gguf, &gate_b_key)?;
        let ub = load_gguf_1d_or_2d_f32(gguf, &up_b_key)?;
        Some(tile_deinterleaved_gu_bias_f16(
            &gb,
            &ub,
            num_experts,
            inter,
        )?)
    } else if gguf.has_tensor(&gu_b_key) {
        let gub = load_gguf_1d_or_2d_f32(gguf, &gu_b_key)?;
        if gub.len() != num_experts * 2 * inter {
            return Err(HfError::InvalidShape(format!(
                "`{gu_b_key}` len {} != {}",
                gub.len(),
                num_experts * 2 * inter
            )));
        }
        let (mut gb, mut ub) = (
            Vec::with_capacity(num_experts * inter),
            Vec::with_capacity(num_experts * inter),
        );
        for chunk in gub.chunks_exact(2 * inter) {
            gb.extend_from_slice(&chunk[..inter]);
            ub.extend_from_slice(&chunk[inter..]);
        }
        Some(tile_deinterleaved_gu_bias_f16(
            &gb,
            &ub,
            num_experts,
            inter,
        )?)
    } else {
        None
    };

    let dn_b_key = format!("{pfx}.ffn_down_exps.bias");
    let dn_bias_f16 = if gguf.has_tensor(&dn_b_key) {
        let db = load_gguf_1d_or_2d_f32(gguf, &dn_b_key)?;
        if db.len() != num_experts * hidden {
            return Err(HfError::InvalidShape(format!(
                "`{dn_b_key}` len {} != {}",
                db.len(),
                num_experts * hidden
            )));
        }
        let out_u16: Vec<u16> = db.into_iter().map(f32_to_f16_bits).collect();
        Some(cast_slice::<u16, u8>(&out_u16).to_vec())
    } else {
        None
    };

    Ok(PackedMxfp4Experts {
        gu_qw,
        gu_sc,
        gu_bias_f16,
        dn_qw,
        dn_sc,
        dn_bias_f16,
    })
}
