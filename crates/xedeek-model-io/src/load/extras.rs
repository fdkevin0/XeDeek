//! Architecture-specific Safetensors loaders: Dynamic Hyper-Connections (DHC), PLE metadata,
//! pruned `lm_head` row extraction, and Multi-head Latent Attention (`kv_b_proj` + `W_uk_T`).

use std::path::Path;

use rayon::prelude::*;
use xedeek_core::quant::lowbit::{
    decode_iq3_s_tile_blk, decode_iq3_xxs_tile_blk, decode_iq4_xs_tile_blk, decode_q3_k_tile_blk,
    dequantize_unpack_lowbit,
};
use xedeek_core::quant::mxfp8::{dequantize_unpack_fp8_e4m3, dequantize_unpack_mxfp8_g32};
use xedeek_core::quant::nvfp4::dequantize_unpack_nvfp4_g16;
use xedeek_core::quant::q5_k::dequantize_unpack_q5_k;
use xedeek_core::quant::q6_k::dequantize_unpack_q6_k;
use xedeek_core::quant::w4a16::{dequantize_unpack_w4a16_g128, W4A16G128Spec};
use xedeek_core::quant::w4a16_g32_asym::dequantize_unpack_w4a16_g32_asym;
use xedeek_core::TensorDType;

use crate::load_linear::{load_linear, load_linear_inner, pack_f32_linear};
use crate::load_probe::probe_linear_dims;
use crate::load_tensor::{
    find_fp8_scale_key, load_conv1d_tap_major_f32, load_f32_or_fp8, load_linear_or_fp8_f32,
    load_norm_f32, load_tensor_f16_bytes,
};
use crate::load_types::PackedLinear;
use crate::prequant::{
    extract_pruned_fp8_lm_head_raw, load_nvfp4_matrix, load_prequant_matrix,
    loader_has_fp8_per_channel, loader_has_mxfp8, loader_has_nvfp4, loader_has_prequant,
};
use crate::quant_ext::{
    align_up_u64, gather_w4a16_rows, pack_real_ple_meta, quantize_pack_q8_g128,
    quantize_pack_q8_g128_bf16, unpack_q8_g128, DynamicHcPacked, PleMetaPacked,
};
use crate::safetensors::SafetensorsLoader;
use crate::HfError;

const fn w4_or_q8_dtype(use_q8: bool) -> TensorDType {
    if use_q8 {
        TensorDType::Q8_0
    } else {
        TensorDType::W4A16G128
    }
}

fn load_w4_or_q8_direct(
    loader: &SafetensorsLoader,
    prefix: &str,
    use_q8: bool,
) -> Result<(usize, usize, Vec<u8>, Vec<u8>), HfError> {
    let packed = load_linear_inner(
        loader,
        prefix,
        w4_or_q8_dtype(use_q8),
        false,
        !use_q8,
        find_fp8_scale_key(loader, prefix).is_some(),
        load_linear_or_fp8_f32,
    )?;
    Ok((
        packed.rows(),
        packed.cols(),
        packed.qweight_bytes().to_vec(),
        packed.scale_bytes().to_vec(),
    ))
}

fn load_dhc_up_padded(
    loader: &SafetensorsLoader,
    up_prefix: &str,
    hc_hidden: usize,
    lowrank: usize,
    use_q8: bool,
) -> Result<(usize, Vec<u8>, Vec<u8>), HfError> {
    if lowrank.is_multiple_of(W4A16G128Spec::GROUP_SIZE) {
        let (_, _, qw, sc) = load_w4_or_q8_direct(loader, up_prefix, use_q8)?;
        return Ok((lowrank, qw, sc));
    }
    let (ush, up) = load_linear_or_fp8_f32(loader, up_prefix)?;
    if ush != [hc_hidden, lowrank] {
        return Err(HfError::InvalidShape(format!(
            "DHC {up_prefix} expected [{hc_hidden}, {lowrank}], got {ush:?}"
        )));
    }
    let up_k_pad = align_up_u64(lowrank as u64, W4A16G128Spec::GROUP_SIZE as u64) as usize;
    let mut up_padded = vec![0.0f32; hc_hidden * up_k_pad];
    for r in 0..hc_hidden {
        up_padded[r * up_k_pad..r * up_k_pad + lowrank]
            .copy_from_slice(&up[r * lowrank..(r + 1) * lowrank]);
    }
    let dt = if use_q8 {
        TensorDType::Q8_0
    } else {
        TensorDType::W4A16G128
    };
    let packed = pack_f32_linear(&up_padded, hc_hidden, up_k_pad, dt)?;
    Ok((
        up_k_pad,
        packed.qweight_bytes().to_vec(),
        packed.scale_bytes().to_vec(),
    ))
}

/// Loads one Dynamic Hyper-Connections (`hc = 4`) block from `loader` at `prefix`.
pub fn load_dynamic_hc(
    loader: &SafetensorsLoader,
    prefix: &str,
    use_q8: bool,
    has_inject: bool,
) -> Result<DynamicHcPacked, HfError> {
    let (down_prefix, up_prefix) = (
        format!("{prefix}.input_mix_weight_down"),
        format!("{prefix}.input_mix_weight_up"),
    );
    let inject_prefix = format!("{prefix}.block_inject_weight");
    let Some((lr, h)) = probe_linear_dims(loader, &down_prefix)? else {
        return Err(HfError::MissingAsset(format!(
            "missing 2D DHC down weight for {down_prefix}"
        )));
    };
    let Some((uh, ulr)) = probe_linear_dims(loader, &up_prefix)? else {
        return Err(HfError::MissingAsset(format!(
            "missing 2D DHC up weight for {up_prefix}"
        )));
    };
    if lr != ulr || h != uh {
        return Err(HfError::InvalidShape(format!(
            "DHC {prefix} incompatible down [{lr}, {h}] vs up [{uh}, {ulr}]"
        )));
    }
    let (d_res, u_res) = rayon::join(
        || load_w4_or_q8_direct(loader, &down_prefix, use_q8),
        || load_dhc_up_padded(loader, &up_prefix, h, lr, use_q8),
    );
    let ((_, _, down_qw, down_sc), (up_k_pad, up_qw, up_sc)) = (d_res?, u_res?);
    let inject_f16 = has_inject
        .then(|| load_tensor_f16_bytes(loader, &format!("{inject_prefix}.weight")).map(|(_, b)| b))
        .transpose()?;
    Ok(DynamicHcPacked {
        dtype: w4_or_q8_dtype(use_q8),
        lowrank: lr,
        up_k_pad,
        down_qw,
        down_sc,
        up_qw,
        up_sc,
        inject_f16,
    })
}

/// Loads Layer-1 PLE hash metadata, RMSNorm `(1+w)` vectors, and tap-major causal conv1d weights.
pub fn load_ple_meta(
    loader: &SafetensorsLoader,
    layer_prefix: &str,
    ple_layer: u32,
    eos_token_id: i64,
) -> Result<PleMetaPacked, HfError> {
    let base = format!("{layer_prefix}{ple_layer}.ple");
    let (_, mult) = loader.load_i64(&format!("{base}.ple_embedding.layer_multipliers"))?;
    let (_, vsizes) = loader.load_i64(&format!("{base}.ple_embedding.ngram_heads_vocab_sizes"))?;
    let (_, offsets) = loader.load_i64(&format!("{base}.ple_embedding.ngram_heads_offsets"))?;
    let norm_key = load_norm_f32(loader, &format!("{base}.norm_key.weight"), true)?;
    let norm_query = load_norm_f32(loader, &format!("{base}.norm_query.weight"), true)?;
    let norm_conv = load_norm_f32(loader, &format!("{base}.norm_conv.weight"), true)?;
    let (conv_k, _, conv_tap) =
        load_conv1d_tap_major_f32(loader, &format!("{base}.conv1d.weight"))?;
    pack_real_ple_meta(
        eos_token_id,
        &mult,
        &vsizes,
        &offsets,
        &norm_key,
        &norm_query,
        &norm_conv,
        &conv_tap,
        conv_k,
    )
}

fn gather_f32_rows_and_pack_q8(
    w_f32: &[f32],
    total_rows: usize,
    cols: usize,
    row_ids: &[u32],
    label: &str,
) -> Result<PackedLinear, HfError> {
    let mut gathered = Vec::with_capacity(row_ids.len() * cols);
    for &rid in row_ids {
        let r = rid as usize;
        if r >= total_rows {
            return Err(HfError::InvalidInput(format!(
                "row_id {rid} out of bounds for {label} total_rows={total_rows}"
            )));
        }
        gathered.extend_from_slice(&w_f32[r * cols..(r + 1) * cols]);
    }
    let (qw, sc) = quantize_pack_q8_g128(&gathered, row_ids.len(), cols)?;
    Ok(PackedLinear::Q8 {
        rows: row_ids.len(),
        cols,
        qw,
        sc,
    })
}

fn extract_pruned_fp8_lm_head(
    loader: &SafetensorsLoader,
    w_key: &str,
    prefix: &str,
    row_ids: &[u32],
    is_mxfp8: bool,
) -> Result<PackedLinear, HfError> {
    extract_pruned_fp8_lm_head_raw(loader, w_key, prefix, row_ids, is_mxfp8)
        .map(PackedLinear::from_fp8_kind)
}

fn extract_pruned_lm_head_for_key<F>(
    loader: &SafetensorsLoader,
    w_key: &str,
    row_ids: &[u32],
    check_fp8_scale_inv: bool,
    load_f32_fallback: F,
) -> Result<PackedLinear, HfError>
where
    F: FnOnce(&SafetensorsLoader, &str) -> Result<(Vec<usize>, Vec<f32>), HfError>,
{
    let prefix = w_key.strip_suffix(".weight").unwrap_or(w_key);
    if loader_has_prequant(loader, prefix) {
        let m = load_prequant_matrix(loader, prefix, TensorDType::W4A16G128)?;
        let (qw, sc) = gather_w4a16_rows(&m.qw, &m.sc, row_ids, m.rows, m.cols)?;
        return Ok(PackedLinear::W4a16 {
            rows: row_ids.len(),
            cols: m.cols,
            qw,
            sc,
        });
    }
    if loader_has_mxfp8(loader, prefix) {
        return extract_pruned_fp8_lm_head(loader, w_key, prefix, row_ids, true);
    }
    if loader_has_fp8_per_channel(loader, prefix) {
        return extract_pruned_fp8_lm_head(loader, w_key, prefix, row_ids, false);
    }
    let has_scale_inv = check_fp8_scale_inv && loader.has(&format!("{prefix}.weight_scale_inv"));
    if !has_scale_inv {
        let (_, _, info) = loader.tensor_info(w_key)?;
        if info.dtype == "BF16" && info.shape.len() == 2 {
            let (total_rows, cols) = (info.shape[0], info.shape[1]);
            let row_bytes = cols * 2;
            let mut gathered_bf16 = vec![0u8; row_ids.len() * row_bytes];
            gathered_bf16
                .par_chunks_mut(row_bytes)
                .zip(row_ids.par_iter())
                .try_for_each(|(dst, &rid)| {
                    let r = rid as usize;
                    if r >= total_rows {
                        return Err(HfError::InvalidInput(format!(
                            "row_id {rid} out of bounds for {w_key} total_rows={total_rows}"
                        )));
                    }
                    loader.read_tensor_range(w_key, (r * row_bytes) as u64, dst)
                })?;
            let (qw, sc) = quantize_pack_q8_g128_bf16(&gathered_bf16, row_ids.len(), cols)?;
            return Ok(PackedLinear::Q8 {
                rows: row_ids.len(),
                cols,
                qw,
                sc,
            });
        }
    }
    let (shape, w_f32) = load_f32_fallback(loader, prefix)?;
    if shape.len() != 2 {
        return Err(HfError::InvalidShape(format!(
            "expected 2D lm_head for {w_key}, got {shape:?}"
        )));
    }
    gather_f32_rows_and_pack_q8(&w_f32, shape[0], shape[1], row_ids, w_key)
}

/// Extracts pruned `lm_head` rows directly from a local Safetensors target directory
/// (lossless `W4A16_G128` for pre-quantized checkpoints, `Q8_0` for MXFP8/BF16/F16/NVFP4).
pub(crate) fn extract_pruned_lm_head_from_safetensors(
    target_path: &Path,
    row_ids: &[u32],
    fp8_block: (usize, usize),
) -> Result<PackedLinear, HfError> {
    let loader = SafetensorsLoader::open(target_path)?;
    if loader_has_nvfp4(&loader, "lm_head") {
        let nv = load_nvfp4_matrix(&loader, "lm_head")?;
        let w_f32 = dequantize_unpack_nvfp4_g16(&nv.qw, &nv.sc, nv.global_scale, nv.rows, nv.cols)?;
        return gather_f32_rows_and_pack_q8(&w_f32, nv.rows, nv.cols, row_ids, "target lm_head");
    }
    if loader_has_prequant(&loader, "lm_head") {
        let m = load_prequant_matrix(&loader, "lm_head", TensorDType::W4A16G128)?;
        let (qw, sc) = gather_w4a16_rows(&m.qw, &m.sc, row_ids, m.rows, m.cols)?;
        return Ok(PackedLinear::W4a16 {
            rows: row_ids.len(),
            cols: m.cols,
            qw,
            sc,
        });
    }
    let w_key = loader
        .find_first(&[
            "lm_head.weight",
            "model.language_model.embed_tokens.weight",
            "model.embed_tokens.weight",
        ])
        .ok_or_else(|| {
            HfError::MissingAsset(format!(
                "target HF dir {} missing lm_head.weight / embed_tokens.weight",
                loader.model_dir().display()
            ))
        })?
        .to_owned();
    extract_pruned_lm_head_for_key(&loader, &w_key, row_ids, true, |l, p| {
        load_f32_or_fp8(l, p, Some(fp8_block))
    })
}

/// Packed MLA `kv_b_proj` (`W_uv` sliced in-place) + pre-transposed `W_uk_T` (`Q8_0_G64`).
#[derive(Debug, Clone)]
pub struct MlaKvBProjPacked {
    /// Tiled `kv_b_proj` (`W4A16_G128` or `Q8_0`) of shape `[H * (d_nope + d_v), kv_lora_rank]`.
    pub kv_b: PackedLinear,
    /// Transposed `W_uk_T` `Q8_0_G64` weights of shape `[H, kv_lora_rank, d_nope]`.
    pub w_uk_t_q8: Vec<i8>,
    /// Transposed `W_uk_T` `FP16` group-64 scales of shape `[H, kv_lora_rank, d_nope / 64]`.
    pub w_uk_t_sc: Vec<u16>,
}

/// Quantizes one 64-element FP32 group into `Q8_0_G64` (`i8` weights + FP16 group scale bits).
#[inline]
pub(crate) fn quantize_q8_g64_block(vals: &[f32; 64], dst: &mut [i8; 64]) -> u16 {
    let amax = vals.iter().fold(0.0f32, |a, &v| a.max(v.abs()));
    let sc_h = xedeek_core::quant::f32_to_f16_bits(if amax > 1e-12 { amax / 127.0 } else { 0.0 });
    let q_sc = xedeek_core::quant::f16_bits_to_f32(sc_h);
    let inv_sc = if q_sc > 0.0 { 1.0 / q_sc } else { 0.0 };
    for (d, &v) in dst.iter_mut().zip(vals) {
        *d = ((v * inv_sc).round_ties_even() as i32).clamp(-127, 127) as i8;
    }
    sc_h
}

/// Extracts `W_uk[h]` (`[d_nope, kv_lora_rank]`) per head from row-major FP32 `kv_b_proj`,
/// transposes each head to `W_uk_T[h, kv_lora_rank, d_nope]`, and quantizes in `Q8_0_G64` blocks.
pub fn pack_w_uk_t_q8_g64(
    w_kv_b_f32: &[f32],
    n_heads: usize,
    d_nope: usize,
    d_v: usize,
    kv_lora_rank: usize,
) -> Result<(Vec<i8>, Vec<u16>), HfError> {
    let expected = n_heads * (d_nope + d_v) * kv_lora_rank;
    if d_nope == 0
        || !d_nope.is_multiple_of(64)
        || kv_lora_rank == 0
        || w_kv_b_f32.len() != expected
    {
        return Err(HfError::InvalidShape(format!(
            "pack_w_uk_t_q8_g64 shape mismatch: len={}, expected={expected}, d_nope={d_nope}",
            w_kv_b_f32.len()
        )));
    }
    let (num_g, head_rows) = (d_nope / 64, d_nope + d_v);
    let (per_head_q8, per_head_sc) = (kv_lora_rank * d_nope, kv_lora_rank * num_g);
    let (mut out_q8, mut out_sc) = (
        vec![0i8; n_heads * per_head_q8],
        vec![0u16; n_heads * per_head_sc],
    );
    out_q8
        .par_chunks_mut(per_head_q8)
        .zip(out_sc.par_chunks_mut(per_head_sc))
        .enumerate()
        .for_each(|(h, (h_q8, h_sc))| {
            let row_base = h * head_rows;
            for r in 0..kv_lora_rank {
                for g in 0..num_g {
                    let vals = std::array::from_fn::<f32, 64, _>(|j| {
                        w_kv_b_f32[(row_base + g * 64 + j) * kv_lora_rank + r]
                    });
                    let dst: &mut [i8; 64] = (&mut h_q8
                        [r * d_nope + g * 64..r * d_nope + (g + 1) * 64])
                        .try_into()
                        .expect("64-element slice");
                    h_sc[r * num_g + g] = quantize_q8_g64_block(&vals, dst);
                }
            }
        });
    Ok((out_q8, out_sc))
}

fn dequantize_packed_linear_f32(linear: &PackedLinear, prefix: &str) -> Result<Vec<f32>, HfError> {
    let vals = match linear {
        PackedLinear::F16 {
            weights,
            rows,
            cols,
        } => crate::safetensors::decode_safetensors_f32(weights, "F16", rows * cols, prefix)?,
        PackedLinear::W4a16 { qw, sc, rows, cols } => {
            dequantize_unpack_w4a16_g128(qw, sc, *rows, *cols)?
        }
        PackedLinear::W4a16G32Asym { qw, sc, rows, cols } => {
            dequantize_unpack_w4a16_g32_asym(qw, sc, *rows, *cols)?
        }
        PackedLinear::Q8 { qw, sc, rows, cols } => unpack_q8_g128(qw, sc, *rows, *cols)?,
        PackedLinear::Nvfp4 {
            qw, sc, rows, cols, ..
        } => dequantize_unpack_nvfp4_g16(qw, sc, linear.global_scale(), *rows, *cols)?,
        PackedLinear::Mxfp8 { qw, sc, rows, cols } => {
            dequantize_unpack_mxfp8_g32(qw, sc, *rows, *cols)?
        }
        PackedLinear::Fp8E4M3 { qw, sc, rows, cols } => {
            dequantize_unpack_fp8_e4m3(qw, sc, *rows, *cols)?
        }
        PackedLinear::Q6k { qw, sc, rows, cols } => dequantize_unpack_q6_k(qw, sc, *rows, *cols)?,
        PackedLinear::Q5k { qw, sc, rows, cols } => dequantize_unpack_q5_k(qw, sc, *rows, *cols)?,
        PackedLinear::LowBit {
            dtype,
            qw,
            sc,
            rows,
            cols,
        } => {
            let dec = match dtype {
                TensorDType::Iq4Xs => decode_iq4_xs_tile_blk,
                TensorDType::Q3K => decode_q3_k_tile_blk,
                TensorDType::Iq3Xxs => decode_iq3_xxs_tile_blk,
                TensorDType::Iq3S => decode_iq3_s_tile_blk,
                other => {
                    return Err(HfError::UnsupportedDtype(format!(
                        "unsupported LowBit MLA kv_b dtype {other:?}"
                    )))
                }
            };
            let spec = dtype.quant_spec().ok_or_else(|| {
                HfError::UnsupportedDtype(format!("missing QuantSpec for {dtype:?}"))
            })?;
            dequantize_unpack_lowbit(
                qw,
                sc,
                (*rows, *cols),
                (spec.u32_per_tile_group, spec.scale_elems_per_tile_group),
                dec,
            )?
        }
    };
    Ok(vals)
}

/// Loads `kv_b_proj` and builds the pre-transposed `Q8_0_G64` `W_uk_T` matrix for `MlaAbsorbQ`.
#[expect(
    clippy::too_many_arguments,
    reason = "public MLA projection loader signature used by downstream engine loaders"
)]
pub fn load_mla_kv_b_proj(
    loader: &SafetensorsLoader,
    prefix: &str,
    fallback_dtype: TensorDType,
    fp8_block: (usize, usize),
    n_heads: usize,
    d_nope: usize,
    d_v: usize,
    kv_lora_rank: usize,
) -> Result<MlaKvBProjPacked, HfError> {
    let kv_b = load_linear(loader, prefix, fallback_dtype, fp8_block)?;
    let expected_rows = n_heads * (d_nope + d_v);
    if kv_b.rows() != expected_rows || kv_b.cols() != kv_lora_rank {
        return Err(HfError::InvalidShape(format!(
            "MLA kv_b_proj {prefix} shape [{}, {}] != [{expected_rows}, {kv_lora_rank}]",
            kv_b.rows(),
            kv_b.cols()
        )));
    }
    let w_f32 = dequantize_packed_linear_f32(&kv_b, prefix)?;
    let (w_uk_t_q8, w_uk_t_sc) = pack_w_uk_t_q8_g64(&w_f32, n_heads, d_nope, d_v, kv_lora_rank)?;
    Ok(MlaKvBProjPacked {
        kv_b,
        w_uk_t_q8,
        w_uk_t_sc,
    })
}
