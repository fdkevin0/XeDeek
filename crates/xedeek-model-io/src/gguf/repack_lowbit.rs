//! Zero-float low-bit (`K_BLK = 256`) GGUF tile repacking (`Q6_K`, `Q5_K`, `IQ4_XS`..`IQ2_S`)
//! and per-layer mixed-RCO MoE routed-expert streaming packers (`W4A16_G32_ASYM`, `W3A16_G64`,
//! and all native low-bit formats).

use rayon::prelude::*;
use xedeek_core::quant::lowbit::{
    interleave_tiled_gate_up_u8, pack_iq2_s_block_into_tile, pack_iq2_xs_block_into_tile,
    pack_iq2_xxs_block_into_tile, pack_iq3_s_block_into_tile, pack_iq3_xxs_block_into_tile,
    pack_iq4_xs_block_into_tile, pack_q2_0_block_into_tile, pack_q2_k_block_into_tile,
    pack_q3_k_block_into_tile, validate_lowbit_shape, Iq2SSpec, Iq2XsSpec, Iq2XxsSpec, Iq3SSpec,
    Iq3XxsSpec, Iq4XsSpec, Q2KSpec, Q2_0Spec, Q3KSpec,
};
use xedeek_core::quant::q5_k::{pack_q5_k_block_into_tile, Q5KSpec};
use xedeek_core::quant::q6_k::{pack_q6_k_block_into_tile, Q6KSpec};
use xedeek_core::TensorDType;

use super::dequant::{stream_gguf_tiles, ColMap, RowMap, TilePacker, W3G64Packer, W4G32AsymPacker};
use super::{GgmlType, GgufLoader};
use crate::load::{concat_u32_and, par_collect_experts, PackedExpertBank, PackedLinear};
use crate::HfError;

type RawK256PackFn = fn(&[u8], &mut [u32], &mut [u8], usize, usize);
type PackedTilePair = (Vec<u32>, Vec<u16>);

/// Returns `(expected_ggml_type, gguf_blk_bytes, u32_per_blk, sc_per_blk, pack_fn)` for any
/// zero-float `K_BLK = 256` byte-scale format (`Q6_K`, `Q5_K`, `IQ4_XS`..`IQ2_S`).
#[must_use]
pub fn raw_k256_descriptor(
    dtype: TensorDType,
) -> Option<(GgmlType, usize, usize, usize, RawK256PackFn)> {
    Some(match dtype {
        TensorDType::Q6K => (
            GgmlType::Q6_K,
            Q6KSpec::GGUF_BLOCK_BYTES,
            Q6KSpec::U32_PER_TILE_GROUP,
            Q6KSpec::SCALE_U8_PER_TILE_GROUP,
            pack_q6_k_block_into_tile,
        ),
        TensorDType::Q5K => (
            GgmlType::Q5_K,
            Q5KSpec::GGUF_BLOCK_BYTES,
            Q5KSpec::U32_PER_TILE_GROUP,
            Q5KSpec::SCALE_U8_PER_TILE_GROUP,
            pack_q5_k_block_into_tile,
        ),
        TensorDType::Iq4Xs => (
            GgmlType::IQ4_XS,
            Iq4XsSpec::GGUF_BLOCK_BYTES,
            Iq4XsSpec::U32_PER_TILE_GROUP,
            Iq4XsSpec::SCALE_U8_PER_TILE_GROUP,
            pack_iq4_xs_block_into_tile,
        ),
        TensorDType::Q3K => (
            GgmlType::Q3_K,
            Q3KSpec::GGUF_BLOCK_BYTES,
            Q3KSpec::U32_PER_TILE_GROUP,
            Q3KSpec::SCALE_U8_PER_TILE_GROUP,
            pack_q3_k_block_into_tile,
        ),
        TensorDType::Iq3Xxs => (
            GgmlType::IQ3_XXS,
            Iq3XxsSpec::GGUF_BLOCK_BYTES,
            Iq3XxsSpec::U32_PER_TILE_GROUP,
            Iq3XxsSpec::SCALE_U8_PER_TILE_GROUP,
            pack_iq3_xxs_block_into_tile,
        ),
        TensorDType::Iq3S => (
            GgmlType::IQ3_S,
            Iq3SSpec::GGUF_BLOCK_BYTES,
            Iq3SSpec::U32_PER_TILE_GROUP,
            Iq3SSpec::SCALE_U8_PER_TILE_GROUP,
            pack_iq3_s_block_into_tile,
        ),
        TensorDType::Q2K => (
            GgmlType::Q2_K,
            Q2KSpec::GGUF_BLOCK_BYTES,
            Q2KSpec::U32_PER_TILE_GROUP,
            Q2KSpec::SCALE_U8_PER_TILE_GROUP,
            pack_q2_k_block_into_tile,
        ),
        TensorDType::Q2_0 => (
            GgmlType::Q2_0,
            Q2_0Spec::GGUF_BLOCK_BYTES,
            Q2_0Spec::U32_PER_TILE_GROUP,
            Q2_0Spec::SCALE_U8_PER_TILE_GROUP,
            pack_q2_0_block_into_tile,
        ),
        TensorDType::Iq2Xxs => (
            GgmlType::IQ2_XXS,
            Iq2XxsSpec::GGUF_BLOCK_BYTES,
            Iq2XxsSpec::U32_PER_TILE_GROUP,
            Iq2XxsSpec::SCALE_U8_PER_TILE_GROUP,
            pack_iq2_xxs_block_into_tile,
        ),
        TensorDType::Iq2Xs => (
            GgmlType::IQ2_XS,
            Iq2XsSpec::GGUF_BLOCK_BYTES,
            Iq2XsSpec::U32_PER_TILE_GROUP,
            Iq2XsSpec::SCALE_U8_PER_TILE_GROUP,
            pack_iq2_xs_block_into_tile,
        ),
        TensorDType::Iq2S => (
            GgmlType::IQ2_S,
            Iq2SSpec::GGUF_BLOCK_BYTES,
            Iq2SSpec::U32_PER_TILE_GROUP,
            Iq2SSpec::SCALE_U8_PER_TILE_GROUP,
            pack_iq2_s_block_into_tile,
        ),
        _ => return None,
    })
}

/// Zero-float `TILE_N = 16, K_BLK = 256` tile streamer shared across all 11 native K-quant / IQ
/// formats (`Q6_K`, `Q5_K`, `IQ4_XS`..`IQ2_S`), supporting `RowMap::{Identity, Rope, Gather}` and
/// `ColMap::{Identity, Slice}`.
pub fn stream_gguf_raw_k256_tiles(
    gguf: &GgufLoader,
    name: &str,
    (row_offset, rows): (usize, usize),
    pad_n: usize,
    (row_map, col_map): (RowMap<'_>, ColMap),
    dtype: TensorDType,
    parallel: bool,
) -> Result<(Vec<u32>, Vec<u8>, usize), HfError> {
    let (expected_type, blk_bytes, u32_per_blk, sc_per_blk, pack_blk) = raw_k256_descriptor(dtype)
        .ok_or_else(|| {
            HfError::UnsupportedDtype(format!(
                "unsupported raw K_BLK=256 target dtype {dtype:?} for `{name}`"
            ))
        })?;
    let info = gguf.tensor_info(name)?;
    if info.ggml_type != expected_type {
        return Err(HfError::UnsupportedGgmlType {
            tensor: name.to_owned(),
            ggml_type: info.ggml_type.name().to_owned(),
        });
    }
    row_map.validate(row_offset, rows, info.total_rows, name)?;
    if pad_n < rows {
        return Err(HfError::InvalidShape(format!(
            "GGUF `{name}` pad_n={pad_n} < rows={rows}"
        )));
    }
    col_map.validate(info.cols, name)?;
    let (col_blk_off, cols) = match col_map {
        ColMap::Identity => (0usize, info.cols),
        ColMap::Slice { col_off, cols } => {
            if !col_off.is_multiple_of(256) || !cols.is_multiple_of(256) {
                return Err(HfError::InvalidShape(format!(
                    "raw K_BLK=256 ColMap::Slice [{col_off}..+{cols}] on `{name}` must be 256-aligned"
                )));
            }
            (col_off / 256, cols)
        }
        ColMap::GdnVUntile(_) => {
            return Err(HfError::InvalidShape(format!(
                "raw K_BLK=256 `{name}` does not support ColMap::GdnVUntile (promote to Q8_0)"
            )));
        }
    };
    validate_lowbit_shape(pad_n, cols)?;

    let num_groups = cols / 256;
    let qw_per_tile = num_groups * u32_per_blk;
    let sc_per_tile = num_groups * sc_per_blk;
    let mut qw = vec![0u32; (pad_n / 16) * qw_per_tile];
    let mut sc = vec![0u8; (pad_n / 16) * sc_per_tile];
    let row_bytes = info.row_bytes;
    let byte_off = col_blk_off * blk_bytes;
    let byte_len = num_groups * blk_bytes;

    let fill_tile =
        |(nt, (qw_tile, sc_tile)): (usize, (&mut [u32], &mut [u8]))| -> Result<(), HfError> {
            let tile_row0 = nt * 16;
            if tile_row0 >= rows {
                return Ok(());
            }
            let valid = (rows - tile_row0).min(16);
            let mut single_raw = if row_map.is_identity() {
                Vec::new()
            } else {
                vec![0u8; row_bytes]
            };
            let contig = if row_map.is_identity() {
                gguf.read_tensor_rows_bytes(name, row_offset + tile_row0, valid)?
            } else {
                Vec::new()
            };
            for lane in 0..valid {
                let raw_row: &[u8] = if row_map.is_identity() {
                    &contig[lane * row_bytes..(lane + 1) * row_bytes]
                } else {
                    let src_row = row_offset + row_map.src_row(tile_row0 + lane);
                    gguf.read_tensor_rows_into(name, src_row, 1, &mut single_raw)?;
                    &single_raw
                };
                for (kg, blk) in raw_row[byte_off..byte_off + byte_len]
                    .chunks_exact(blk_bytes)
                    .enumerate()
                {
                    pack_blk(blk, qw_tile, sc_tile, kg, lane);
                }
            }
            Ok(())
        };

    if parallel {
        qw.par_chunks_exact_mut(qw_per_tile)
            .zip(sc.par_chunks_exact_mut(sc_per_tile))
            .enumerate()
            .try_for_each(fill_tile)?;
    } else {
        qw.chunks_exact_mut(qw_per_tile)
            .zip(sc.chunks_exact_mut(sc_per_tile))
            .enumerate()
            .try_for_each(fill_tile)?;
    }
    Ok((qw, sc, cols))
}

/// Zero-float bit-level `TILE_N = 16` streaming repack of any native dense `K_BLK = 256` format
/// (`Q6_K`, `Q5_K`, `IQ4_XS`, `Q3_K`, `IQ3_XXS`, `IQ3_S`).
pub fn stream_gguf_raw_k256_linear(
    gguf: &GgufLoader,
    name: &str,
    row_slice: (usize, usize),
    pad_n: usize,
    maps: (RowMap<'_>, ColMap),
    dtype: TensorDType,
) -> Result<PackedLinear, HfError> {
    let (qw, sc, cols) =
        stream_gguf_raw_k256_tiles(gguf, name, row_slice, pad_n, maps, dtype, true)?;
    Ok(match dtype {
        TensorDType::Q6K => PackedLinear::Q6k {
            rows: pad_n,
            cols,
            qw,
            sc,
        },
        TensorDType::Q5K => PackedLinear::Q5k {
            rows: pad_n,
            cols,
            qw,
            sc,
        },
        other => PackedLinear::LowBit {
            dtype: other,
            rows: pad_n,
            cols,
            qw,
            sc,
        },
    })
}

/// Zero-float pure bit-level `TILE_N = 16` streaming repack of GGUF `Q6_K` or `Q5_K` slices
/// (supporting both [`RowMap::Identity`] and [`RowMap::Rope`], zero FP32 intermediates).
pub fn stream_gguf_raw_kquant_linear(
    gguf: &GgufLoader,
    name: &str,
    row_slice: (usize, usize),
    pad_n: usize,
    row_map: RowMap<'_>,
    is_q6_k: bool,
) -> Result<PackedLinear, HfError> {
    let dtype = if is_q6_k {
        TensorDType::Q6K
    } else {
        TensorDType::Q5K
    };
    stream_gguf_raw_k256_linear(
        gguf,
        name,
        row_slice,
        pad_n,
        (row_map, ColMap::Identity),
        dtype,
    )
}

fn pack_gguf_expert_gate_up<P: TilePacker>(
    gguf: &GgufLoader,
    gate_slice: (&str, usize),
    up_slice: (&str, usize),
    moe_inter: usize,
    hidden: usize,
    packer: P,
    err_ctx: &str,
) -> Result<PackedTilePair, HfError> {
    let maps = (RowMap::Identity, ColMap::Identity);
    let (g_qw, g_sc, g_k) = stream_gguf_tiles(
        gguf,
        gate_slice.0,
        (gate_slice.1, moe_inter),
        (moe_inter, None),
        maps,
        packer,
        false,
    )?;
    let (u_qw, u_sc, u_k) = stream_gguf_tiles(
        gguf,
        up_slice.0,
        (up_slice.1, moe_inter),
        (moe_inter, None),
        maps,
        packer,
        false,
    )?;
    if g_k != hidden || u_k != hidden {
        return Err(HfError::InvalidShape(format!(
            "{err_ctx} gate/up cols ({g_k}, {u_k}) != hidden={hidden}"
        )));
    }
    packer.interleave_gate_up((&g_qw, &g_sc), (&u_qw, &u_sc), moe_inter, hidden)
}

fn stream_gguf_moe_gate_up_u16<P: TilePacker>(
    gguf: &GgufLoader,
    layer: usize,
    num_experts: usize,
    moe_inter: usize,
    hidden: usize,
    packer: P,
) -> Result<PackedExpertBank, HfError> {
    let pfx = format!("blk.{layer}");
    let gate_exps = format!("{pfx}.ffn_gate_exps.weight");
    let up_exps = format!("{pfx}.ffn_up_exps.weight");
    let gu_exps = format!("{pfx}.ffn_gate_up_exps.weight");
    let gu_parts = if gguf.has_tensor(&gate_exps) && gguf.has_tensor(&up_exps) {
        par_collect_experts(num_experts, |e| {
            pack_gguf_expert_gate_up(
                gguf,
                (&gate_exps, e * moe_inter),
                (&up_exps, e * moe_inter),
                moe_inter,
                hidden,
                packer,
                &format!("MoE layer {layer}"),
            )
        })?
    } else if gguf.has_tensor(&gu_exps) {
        par_collect_experts(num_experts, |e| {
            let base = e * 2 * moe_inter;
            pack_gguf_expert_gate_up(
                gguf,
                (&gu_exps, base),
                (&gu_exps, base + moe_inter),
                moe_inter,
                hidden,
                packer,
                &format!("MoE layer {layer}"),
            )
        })?
    } else {
        par_collect_experts(num_experts, |e| {
            let gk = format!("{pfx}.ffn_gate.{e}.weight");
            let uk = format!("{pfx}.ffn_up.{e}.weight");
            pack_gguf_expert_gate_up(
                gguf,
                (&gk, 0),
                (&uk, 0),
                moe_inter,
                hidden,
                packer,
                &format!("MoE layer {layer} expert {e}"),
            )
        })?
    };
    let (gu_qw, gu_sc) = concat_u32_and(gu_parts);
    Ok(packer.into_expert_bank(num_experts, 2 * moe_inter, hidden, gu_qw, gu_sc))
}

fn stream_gguf_moe_single_u16<P: TilePacker>(
    gguf: &GgufLoader,
    layer: usize,
    stem: &str,
    num_experts: usize,
    rows_per_expert: usize,
    cols: usize,
    packer: P,
) -> Result<PackedExpertBank, HfError> {
    let pfx = format!("blk.{layer}");
    let exps = format!("{pfx}.{stem}_exps.weight");
    let maps = (RowMap::Identity, ColMap::Identity);
    let stacked = gguf.has_tensor(&exps);
    let parts = par_collect_experts(num_experts, |e| {
        let (key, row_off) = if stacked {
            (exps.clone(), e * rows_per_expert)
        } else {
            (format!("{pfx}.{stem}.{e}.weight"), 0)
        };
        let (qw, sc, k) = stream_gguf_tiles(
            gguf,
            &key,
            (row_off, rows_per_expert),
            (rows_per_expert, None),
            maps,
            packer,
            false,
        )?;
        if k != cols {
            return Err(HfError::InvalidShape(format!(
                "MoE layer {layer} expert {e} {stem} cols {k} != expected {cols}"
            )));
        }
        Ok((qw, sc))
    })?;
    let (qw, sc) = concat_u32_and(parts);
    Ok(packer.into_expert_bank(num_experts, rows_per_expert, cols, qw, sc))
}

fn stream_gguf_moe_down_u16<P: TilePacker>(
    gguf: &GgufLoader,
    layer: usize,
    num_experts: usize,
    moe_inter: usize,
    hidden: usize,
    packer: P,
) -> Result<PackedExpertBank, HfError> {
    stream_gguf_moe_single_u16(
        gguf,
        layer,
        "ffn_down",
        num_experts,
        hidden,
        moe_inter,
        packer,
    )
}

fn stream_gguf_moe_gate_up_lowbit(
    gguf: &GgufLoader,
    layer: usize,
    num_experts: usize,
    moe_inter: usize,
    hidden: usize,
    dtype: TensorDType,
) -> Result<PackedExpertBank, HfError> {
    let spec = dtype
        .quant_spec()
        .ok_or_else(|| HfError::UnsupportedDtype(format!("missing QuantSpec for {dtype:?}")))?;
    let pfx = format!("blk.{layer}");
    let gate_exps = format!("{pfx}.ffn_gate_exps.weight");
    let up_exps = format!("{pfx}.ffn_up_exps.weight");
    let gu_exps = format!("{pfx}.ffn_gate_up_exps.weight");
    let maps = (RowMap::Identity, ColMap::Identity);
    let parts = par_collect_experts(num_experts, |e| {
        let ((gk, go), (uk, uo)) = if gguf.has_tensor(&gate_exps) && gguf.has_tensor(&up_exps) {
            (
                (gate_exps.clone(), e * moe_inter),
                (up_exps.clone(), e * moe_inter),
            )
        } else if gguf.has_tensor(&gu_exps) {
            let base = e * 2 * moe_inter;
            ((gu_exps.clone(), base), (gu_exps.clone(), base + moe_inter))
        } else {
            (
                (format!("{pfx}.ffn_gate.{e}.weight"), 0),
                (format!("{pfx}.ffn_up.{e}.weight"), 0),
            )
        };
        let (g_qw, g_sc, g_k) =
            stream_gguf_raw_k256_tiles(gguf, &gk, (go, moe_inter), moe_inter, maps, dtype, false)?;
        let (u_qw, u_sc, u_k) =
            stream_gguf_raw_k256_tiles(gguf, &uk, (uo, moe_inter), moe_inter, maps, dtype, false)?;
        if g_k != hidden || u_k != hidden {
            return Err(HfError::InvalidShape(format!(
                "MoE layer {layer} expert {e} gate/up cols ({g_k}, {u_k}) != hidden={hidden}"
            )));
        }
        Ok(interleave_tiled_gate_up_u8(
            (&g_qw, &g_sc),
            (&u_qw, &u_sc),
            moe_inter,
            hidden,
            (spec.u32_per_tile_group, spec.scale_elems_per_tile_group),
        )?)
    })?;
    let (qw, sc) = concat_u32_and(parts);
    Ok(PackedExpertBank::LowBit {
        dtype,
        num_experts,
        rows_per_expert: 2 * moe_inter,
        cols: hidden,
        qw,
        sc,
    })
}

fn stream_gguf_moe_single_lowbit(
    gguf: &GgufLoader,
    layer: usize,
    stem: &str,
    num_experts: usize,
    rows_per_expert: usize,
    cols: usize,
    dtype: TensorDType,
) -> Result<PackedExpertBank, HfError> {
    let pfx = format!("blk.{layer}");
    let exps = format!("{pfx}.{stem}_exps.weight");
    let stacked = gguf.has_tensor(&exps);
    let maps = (RowMap::Identity, ColMap::Identity);
    let parts = par_collect_experts(num_experts, |e| {
        let (key, row_off) = if stacked {
            (exps.clone(), e * rows_per_expert)
        } else {
            (format!("{pfx}.{stem}.{e}.weight"), 0)
        };
        let (qw, sc, k) = stream_gguf_raw_k256_tiles(
            gguf,
            &key,
            (row_off, rows_per_expert),
            rows_per_expert,
            maps,
            dtype,
            false,
        )?;
        if k != cols {
            return Err(HfError::InvalidShape(format!(
                "MoE layer {layer} expert {e} {stem} cols {k} != expected {cols}"
            )));
        }
        Ok((qw, sc))
    })?;
    let (qw, sc) = concat_u32_and(parts);
    Ok(PackedExpertBank::LowBit {
        dtype,
        num_experts,
        rows_per_expert,
        cols,
        qw,
        sc,
    })
}

fn stream_gguf_moe_single_mxfp4(
    gguf: &GgufLoader,
    layer: usize,
    stem: &str,
    num_experts: usize,
    rows_per_expert: usize,
    cols: usize,
) -> Result<PackedExpertBank, HfError> {
    let pfx = format!("blk.{layer}");
    let exps = format!("{pfx}.{stem}_exps.weight");
    let stacked = gguf.has_tensor(&exps);
    let parts = par_collect_experts(num_experts, |e| {
        let (key, row_off) = if stacked {
            (exps.clone(), e * rows_per_expert)
        } else {
            (format!("{pfx}.{stem}.{e}.weight"), 0)
        };
        let info = gguf.tensor_info(&key)?;
        if info.ggml_type != GgmlType::MXFP4 {
            return Err(HfError::UnsupportedDtype(format!(
                "expected MXFP4 for `{key}`, got {}",
                info.ggml_type.name()
            )));
        }
        if info.cols != cols {
            return Err(HfError::InvalidShape(format!(
                "MoE layer {layer} expert {e} {stem} cols {} != expected {cols}",
                info.cols
            )));
        }
        let raw = gguf.read_tensor_rows_bytes(&key, row_off, rows_per_expert)?;
        super::mxfp4::repack_ggml_mxfp4_to_mxfp4_g32(&raw, rows_per_expert, cols, &key)
    })?;
    let (qw, sc) = concat_u32_and(parts);
    Ok(PackedExpertBank::LowBit {
        dtype: TensorDType::Mxfp4G32,
        num_experts,
        rows_per_expert,
        cols,
        qw,
        sc,
    })
}

fn stream_gguf_moe_single_bank(
    gguf: &GgufLoader,
    layer: usize,
    stem: &str,
    num_experts: usize,
    rows_per_expert: usize,
    cols: usize,
    dtype: TensorDType,
) -> Result<PackedExpertBank, HfError> {
    match dtype {
        TensorDType::Mxfp4G32 => {
            stream_gguf_moe_single_mxfp4(gguf, layer, stem, num_experts, rows_per_expert, cols)
        }
        TensorDType::W4A16G32Asym => stream_gguf_moe_single_u16(
            gguf,
            layer,
            stem,
            num_experts,
            rows_per_expert,
            cols,
            W4G32AsymPacker,
        ),
        TensorDType::W3A16G64 => stream_gguf_moe_single_u16(
            gguf,
            layer,
            stem,
            num_experts,
            rows_per_expert,
            cols,
            W3G64Packer,
        ),
        dt if raw_k256_descriptor(dt).is_some() => {
            stream_gguf_moe_single_lowbit(gguf, layer, stem, num_experts, rows_per_expert, cols, dt)
        }
        other => Err(HfError::UnsupportedDtype(format!(
            "unsupported GGUF MoE `{stem}` dtype {other:?} on layer {layer}"
        ))),
    }
}

/// Streams single-projection `ReLU^2` MoE routed experts (`ffn_up_exps` + `ffn_down_exps`, NO
/// `ffn_gate_exps`) for `nemotron_h_moe` layers across `Mxfp4G32`, `W4A16G32Asym`, `W3A16G64`,
/// and native low-bit formats (including mixed `(Mxfp4G32, W4A16G32Asym)` layers).
pub fn stream_gguf_relu2_moe_experts_per_layer(
    gguf: &GgufLoader,
    layer: usize,
    num_experts: usize,
    moe_inter: usize,
    hidden: usize,
    up_dtype: TensorDType,
    dn_dtype: TensorDType,
) -> Result<(PackedExpertBank, PackedExpertBank), HfError> {
    let up_bank = stream_gguf_moe_single_bank(
        gguf,
        layer,
        "ffn_up",
        num_experts,
        moe_inter,
        hidden,
        up_dtype,
    )?;
    let dn_bank = stream_gguf_moe_single_bank(
        gguf,
        layer,
        "ffn_down",
        num_experts,
        hidden,
        moe_inter,
        dn_dtype,
    )?;
    Ok((up_bank, dn_bank))
}

fn stream_gguf_moe_down_lowbit(
    gguf: &GgufLoader,
    layer: usize,
    num_experts: usize,
    moe_inter: usize,
    hidden: usize,
    dtype: TensorDType,
) -> Result<PackedExpertBank, HfError> {
    stream_gguf_moe_single_lowbit(
        gguf,
        layer,
        "ffn_down",
        num_experts,
        hidden,
        moe_inter,
        dtype,
    )
}

/// Streams routed MoE experts for `layer` using per-layer `(gu_dtype, dn_dtype)` (supporting
/// mixed-format RCO layers across `W4A16_G32_ASYM`, `W3A16_G64`, and all 9 native low-bit formats).
pub fn stream_gguf_moe_experts_per_layer(
    gguf: &GgufLoader,
    layer: usize,
    num_experts: usize,
    moe_inter: usize,
    hidden: usize,
    gu_dtype: TensorDType,
    dn_dtype: TensorDType,
) -> Result<(PackedExpertBank, PackedExpertBank), HfError> {
    let gu_bank = match gu_dtype {
        TensorDType::W4A16G32Asym => stream_gguf_moe_gate_up_u16(
            gguf,
            layer,
            num_experts,
            moe_inter,
            hidden,
            W4G32AsymPacker,
        )?,
        TensorDType::W3A16G64 => {
            stream_gguf_moe_gate_up_u16(gguf, layer, num_experts, moe_inter, hidden, W3G64Packer)?
        }
        dt if raw_k256_descriptor(dt).is_some() => {
            stream_gguf_moe_gate_up_lowbit(gguf, layer, num_experts, moe_inter, hidden, dt)?
        }
        other => {
            return Err(HfError::UnsupportedDtype(format!(
                "unsupported GGUF MoE gate_up dtype {other:?} on layer {layer}"
            )))
        }
    };
    let dn_bank = match dn_dtype {
        TensorDType::W4A16G32Asym => {
            stream_gguf_moe_down_u16(gguf, layer, num_experts, moe_inter, hidden, W4G32AsymPacker)?
        }
        TensorDType::W3A16G64 => {
            stream_gguf_moe_down_u16(gguf, layer, num_experts, moe_inter, hidden, W3G64Packer)?
        }
        dt if raw_k256_descriptor(dt).is_some() => {
            stream_gguf_moe_down_lowbit(gguf, layer, num_experts, moe_inter, hidden, dt)?
        }
        other => {
            return Err(HfError::UnsupportedDtype(format!(
                "unsupported GGUF MoE down dtype {other:?} on layer {layer}"
            )))
        }
    };
    Ok((gu_bank, dn_bank))
}

/// Unified MoE routed-expert streamer for stacked 3D `ffn_{gate,up,down}_exps`, stacked fused
/// `ffn_gate_up_exps`, and split 2D `ffn_{gate,up,down}.{e}` layouts using any [`TilePacker`].
pub fn stream_gguf_moe_experts<P: TilePacker>(
    gguf: &GgufLoader,
    layer: usize,
    num_experts: usize,
    moe_inter: usize,
    hidden: usize,
    packer: P,
) -> Result<(PackedExpertBank, PackedExpertBank), HfError> {
    let gu = stream_gguf_moe_gate_up_u16(gguf, layer, num_experts, moe_inter, hidden, packer)?;
    let dn = stream_gguf_moe_down_u16(gguf, layer, num_experts, moe_inter, hidden, packer)?;
    Ok((gu, dn))
}
