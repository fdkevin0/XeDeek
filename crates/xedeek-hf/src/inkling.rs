//! Inkling-2-Mini & DSpark MTP weight loaders (MXFP8, NVFP4, BF16).

use std::path::Path;

use bytemuck::cast_slice;
use rayon::prelude::*;
use xedeek_core::quant::nvfp4::{
    interleave_nvfp4_gate_up, repack_row_major_nvfp4_g16, Nvfp4G16Spec,
};
use xedeek_core::{ModelConfig, TensorDType};

use crate::prequant::{
    load_linear_as_w4a16, load_nvfp4_matrix, loader_has_nvfp4, loader_has_prequant, MoeQuantMode,
};
use crate::quant_ext::{
    deinterleave_w13_gate_up, dequantize_mxfp8_e4m3_ue8m0, dequantize_nvfp4_e2m1,
    gather_w4a16_rows, interleave_gate_up, quantize_pack_w4a16_g128, quantize_pack_w4a16_g128_bf16,
    quantize_pack_w4a16_g128_mxfp8, quantize_pack_w4a16_g128_mxfp8_w13,
};
use crate::safetensors::{SafetensorsLoader, MTP_TENSORS_FILENAME};
use crate::HfError;

use crate::load::{
    assemble_expert_bank_w4_or_w3, concat_packed_linears, f32_slice_to_f16_bits, load_fused_qkv,
    load_linear, load_moe_experts_layer, load_tensor_f16_bytes, pack_bf16_linear, pack_f32_linear,
    PackedExpertBank, PackedLinear,
};

/// One packed layer of Inkling-2-Mini's 3-layer DSpark MTP drafter.
#[derive(Debug, Clone)]
pub struct DsparkLayerPacked {
    /// Input RMSNorm FP32 `[H]`.
    pub attn_norm: Vec<f32>,
    /// DFlare RMSNorm FP32 `[H]`.
    pub dflare_norm: Vec<f32>,
    /// Query RMSNorm FP32 `[head_dim]`.
    pub q_norm: Vec<f32>,
    /// Key RMSNorm FP32 `[head_dim]`.
    pub k_norm: Vec<f32>,
    /// Context key RMSNorm FP32 `[head_dim]`.
    pub k_norm_ctx: Vec<f32>,
    /// Post-attention RMSNorm FP32 `[H]`.
    pub mlp_norm: Vec<f32>,
    /// Fused QKV `W4A16_G128`.
    pub qkv: PackedLinear,
    /// Fused context KV `W4A16_G128`.
    pub kv_ctx: PackedLinear,
    /// Attention output projection `W4A16_G128`.
    pub o_proj: PackedLinear,
    /// Interleaved MLP gate+up `W4A16_G128`.
    pub gate_up: PackedLinear,
    /// MLP down projection `W4A16_G128`.
    pub down: PackedLinear,
}

/// Complete typed packed weights for Inkling-2-Mini's 3-layer DSpark MTP drafter (`mtp.safetensors`).
#[derive(Debug, Clone)]
pub struct DsparkMtpPacked {
    /// Validated 3-layer drafter config derived from target config + `mtp.safetensors`.
    pub config: ModelConfig,
    /// Markov RNN rank (`256`).
    pub rank: usize,
    /// Softmax-normalized fuse weights FP32 `[4, 4]`.
    pub fuse_alpha: Vec<f32>,
    /// Mask token embedding FP16 LE bytes `[H]`.
    pub mask_embed_f16: Vec<u8>,
    /// Final RMSNorm FP32 `[H]`.
    pub final_norm: Vec<f32>,
    /// Markov DFlare RMSNorm FP32 `[H]`.
    pub markov_dflare_norm: Vec<f32>,
    /// Pinned-DDR5 Markov W1 embedding table FP16 LE bytes `[V, rank]`.
    pub markov_w1_f16: Vec<u8>,
    /// Markov RNN `[state, prev_w1]` projection FP16 LE bytes `[3*rank, 2*rank]`.
    pub rnn_w_sp_f16: Vec<u8>,
    /// Markov RNN `normed_h` projection FP16 LE bytes `[3*rank, H]`.
    pub rnn_w_h_f16: Vec<u8>,
    /// Markov RNN `f_prev` projection FP16 LE bytes `[3*rank, H]`.
    pub rnn_w_f_f16: Vec<u8>,
    /// Markov RNN bias FP32 `[3*rank]`.
    pub rnn_bias: Vec<f32>,
    /// Markov hidden-out weight FP16 LE bytes `[H, rank]`.
    pub hidden_out_w_f16: Vec<u8>,
    /// Markov hidden-out bias FP32 `[H]`.
    pub hidden_out_b: Vec<f32>,
    /// Three DSpark transformer layers.
    pub layers: Vec<DsparkLayerPacked>,
}

/// Loads an Inkling-2-Mini weight tensor as FP32 (transparently dequantizing MXFP8 `F8_E4M3` +
/// UE8M0 `weight_scale`, or NVFP4 `U8` + `weight_scale` + `weight_scale_2`, or BF16/F16/F32).
///
/// # Errors
///
/// Returns [`HfError`] on missing tensor or invalid quantization metadata.
pub fn load_inkling_f32(
    loader: &SafetensorsLoader,
    weight_key: &str,
) -> Result<(Vec<usize>, Vec<f32>), HfError> {
    let (_, _, info) = loader.tensor_info(weight_key)?;
    if matches!(info.dtype.as_str(), "U8" | "F4" | "E2M1" | "F8_E4M3") {
        let stem = weight_key.strip_suffix(".weight").unwrap_or(weight_key);
        let scale_cands = [
            format!("{weight_key}_scale"),
            format!("{weight_key}.scale"),
            format!("{weight_key}_scale_inv"),
            format!("{stem}.weight_scale"),
        ];
        let scale_key = scale_cands
            .iter()
            .find(|k| loader.has(k))
            .ok_or_else(|| {
                HfError::MissingAsset(format!(
                    "quantized Inkling tensor {weight_key} ({}) missing scale tensor (probed {scale_cands:?})",
                    info.dtype
                ))
            })?;
        let (w_sh, raw_w) = loader.load_u8(weight_key)?;
        let (s_sh, raw_s) = loader.load_u8(scale_key)?;
        if w_sh.len() < 2 || s_sh.len() != w_sh.len() {
            return Err(HfError::InvalidShape(format!(
                "quantized Inkling tensor {weight_key} rank mismatch: w={w_sh:?}, s={s_sh:?}"
            )));
        }
        let outer: usize = w_sh[..w_sh.len() - 1].iter().copied().product();
        let w_last = w_sh[w_sh.len() - 1];
        let s_last = s_sh[s_sh.len() - 1];
        if w_last == s_last * 8 {
            let gs_cands = [
                format!("{weight_key}_scale_2"),
                format!("{weight_key}.scale_2"),
                format!("{stem}.weight_scale_2"),
            ];
            let gs = if let Some(gk) = gs_cands.iter().find(|k| loader.has(k)) {
                loader.load_f32(gk)?.1.first().copied().unwrap_or(1.0)
            } else {
                1.0
            };
            let k = w_last * 2;
            let mut out_sh = w_sh;
            if let Some(last) = out_sh.last_mut() {
                *last = k;
            }
            return Ok((out_sh, dequantize_nvfp4_e2m1(&raw_w, &raw_s, outer, k, gs)?));
        }
        if w_last == s_last * 32 {
            return Ok((
                w_sh,
                dequantize_mxfp8_e4m3_ue8m0(&raw_w, &raw_s, outer, w_last)?,
            ));
        }
        return Err(HfError::InvalidShape(format!(
            "unrecognized Inkling quantized scale ratio for {weight_key}: w={w_sh:?}, s={s_sh:?}"
        )));
    }
    loader.load_f32(weight_key)
}

/// Loads one Inkling-2-Mini linear projection (`NVFP4_G16` lossless if `weight_scale_2` present,
/// else `MXFP8` / `BF16` quantized into `W4A16_G128` or `Q8_0`).
///
/// # Errors
///
/// Returns [`HfError`] on missing tensors or shape mismatches.
pub fn load_inkling_linear(
    loader: &SafetensorsLoader,
    prefix: &str,
    fallback_dtype: TensorDType,
) -> Result<PackedLinear, HfError> {
    if loader_has_nvfp4(loader, prefix) {
        let m = load_nvfp4_matrix(loader, prefix)?;
        return Ok(PackedLinear::Nvfp4 {
            rows: m.rows,
            cols: m.cols,
            qw: m.qw,
            sc: m.sc,
            global_scales: vec![m.global_scale],
        });
    }
    if loader_has_prequant(loader, prefix) {
        let m = load_linear_as_w4a16(loader, prefix)?;
        return Ok(PackedLinear::W4a16 {
            rows: m.rows,
            cols: m.cols,
            qw: m.qw,
            sc: m.sc,
        });
    }
    let w_key = format!("{prefix}.weight");
    let (_, _, info) = loader.tensor_info(&w_key)?;
    if info.dtype == "BF16"
        && info.shape.len() == 2
        && matches!(fallback_dtype, TensorDType::W4A16G128 | TensorDType::Q8_0)
    {
        let (raw_info, raw_bf16) = loader.load_raw_bytes(&w_key)?;
        return pack_bf16_linear(
            &raw_bf16,
            raw_info.shape[0],
            raw_info.shape[1],
            fallback_dtype,
        );
    }
    let (shape, w_f32) = load_inkling_f32(loader, &w_key)?;
    if shape.len() != 2 {
        return Err(HfError::InvalidShape(format!(
            "expected 2D Inkling linear for {prefix}.weight, got {shape:?}"
        )));
    }
    pack_f32_linear(&w_f32, shape[0], shape[1], fallback_dtype)
}

/// Loads one Inkling-2-Mini fused MoE expert layer (`w13_weight` + `w2_weight` in NVFP4, MXFP8,
/// or BF16, or standard per-expert HF layout) into `(gate_up_bank, down_bank)`.
///
/// # Errors
///
/// Returns [`HfError`] on missing tensors or invalid shapes.
pub fn load_inkling_experts_layer(
    loader: &SafetensorsLoader,
    layer_prefix: &str,
    layer: usize,
    num_experts: usize,
    moe_inter: usize,
    hidden: usize,
) -> Result<(PackedExpertBank, PackedExpertBank), HfError> {
    let base = format!("{layer_prefix}{layer}.mlp.experts");
    let w13_key = format!("{base}.w13_weight");
    let w2_key = format!("{base}.w2_weight");
    if !loader.has(&w13_key) {
        return load_moe_experts_layer(
            loader,
            layer_prefix,
            layer,
            num_experts,
            moe_inter,
            hidden,
            MoeQuantMode::W4a16G128,
            (128, 128),
        );
    }

    let w13_s2 = format!("{base}.w13_weight_scale_2");
    let w13_amax = format!("{base}.w13_weight_amax");
    let w13_denom = format!("{base}.w13_weight_outer_scale_denominator");
    let has_w13_amax = loader.has(&w13_amax) && loader.has(&w13_denom);
    if loader.has(&w13_s2) || has_w13_amax {
        let (_, w13_raw) = loader.load_u8(&w13_key)?;
        let (_, w13_sc) = loader.load_u8(&format!("{base}.w13_weight_scale"))?;
        let w13_gs = load_inkling_nvfp4_global_scales(loader, &w13_key, num_experts)?;
        let (_, w2_raw) = loader.load_u8(&w2_key)?;
        let (_, w2_sc) = loader.load_u8(&format!("{base}.w2_weight_scale"))?;
        let w2_gs = load_inkling_nvfp4_global_scales(loader, &w2_key, num_experts)?;

        let w13_e_bytes = (2 * moe_inter) * (hidden / 2);
        let s13_e_bytes = (2 * moe_inter) * (hidden / Nvfp4G16Spec::GROUP_SIZE);
        let w2_e_bytes = hidden * (moe_inter / 2);
        let s2_e_bytes = hidden * (moe_inter / Nvfp4G16Spec::GROUP_SIZE);

        let gu_parts = (0..num_experts)
            .into_par_iter()
            .map(|e| {
                let rw = &w13_raw[e * w13_e_bytes..(e + 1) * w13_e_bytes];
                let rs = &w13_sc[e * s13_e_bytes..(e + 1) * s13_e_bytes];
                let (gw, gs_u8, uw, us_u8) = deinterleave_nvfp4_w13_rows(rw, rs, moe_inter, hidden);
                let (g_qw, g_sc) = repack_row_major_nvfp4_g16(&gw, &gs_u8, moe_inter, hidden)?;
                let (u_qw, u_sc) = repack_row_major_nvfp4_g16(&uw, &us_u8, moe_inter, hidden)?;
                let (qw, sc) =
                    interleave_nvfp4_gate_up(&g_qw, &g_sc, &u_qw, &u_sc, moe_inter, hidden)?;
                let g_scale = w13_gs.get(e).copied().unwrap_or(w13_gs[0]);
                Ok((qw, sc, [g_scale, g_scale]))
            })
            .collect::<Result<Vec<_>, HfError>>()?;
        let dn_parts = (0..num_experts)
            .into_par_iter()
            .map(|e| {
                let rw = &w2_raw[e * w2_e_bytes..(e + 1) * w2_e_bytes];
                let rs = &w2_sc[e * s2_e_bytes..(e + 1) * s2_e_bytes];
                let (qw, sc) = repack_row_major_nvfp4_g16(rw, rs, hidden, moe_inter)?;
                let d_scale = w2_gs.get(e).copied().unwrap_or(w2_gs[0]);
                Ok((qw, sc, d_scale))
            })
            .collect::<Result<Vec<_>, HfError>>()?;
        let mut gu_qw = Vec::new();
        let mut gu_sc = Vec::new();
        let mut gu_gs = Vec::with_capacity(num_experts * 2);
        for (q, s, g) in gu_parts {
            gu_qw.extend_from_slice(&q);
            gu_sc.extend_from_slice(&s);
            gu_gs.extend_from_slice(&g);
        }
        let mut dn_qw = Vec::new();
        let mut dn_sc = Vec::new();
        let mut dn_gs = Vec::with_capacity(num_experts);
        for (q, s, g) in dn_parts {
            dn_qw.extend_from_slice(&q);
            dn_sc.extend_from_slice(&s);
            dn_gs.push(g);
        }
        return Ok((
            PackedExpertBank::Nvfp4 {
                num_experts,
                rows_per_expert: 2 * moe_inter,
                cols: hidden,
                qw: gu_qw,
                sc: gu_sc,
                global_scales: gu_gs,
            },
            PackedExpertBank::Nvfp4 {
                num_experts,
                rows_per_expert: hidden,
                cols: moe_inter,
                qw: dn_qw,
                sc: dn_sc,
                global_scales: dn_gs,
            },
        ));
    }

    // Direct zero-Vec<f32> MXFP8 fused w13 / w2 -> W4A16_G128 fast path (saves ~8 GiB/layer on Inkling L20..23)
    let w13_scale_key = format!("{base}.w13_weight_scale");
    let w2_scale_key = format!("{base}.w2_weight_scale");
    if loader.has(&w13_scale_key) && loader.has(&w2_scale_key) {
        let (_, _, w13_info) = loader.tensor_info(&w13_key)?;
        let (_, _, s13_info) = loader.tensor_info(&w13_scale_key)?;
        let (_, _, w2_info) = loader.tensor_info(&w2_key)?;
        let (_, _, s2_info) = loader.tensor_info(&w2_scale_key)?;
        let is_mxfp8 = w13_info.dtype == "F8_E4M3"
            && w2_info.dtype == "F8_E4M3"
            && w13_info.shape.last().copied() == s13_info.shape.last().map(|s| s * 32)
            && w2_info.shape.last().copied() == s2_info.shape.last().map(|s| s * 32);
        if is_mxfp8 {
            let (w13_res, s13_res) = rayon::join(
                || loader.load_u8(&w13_key),
                || loader.load_u8(&w13_scale_key),
            );
            let ((_, w13_raw), (_, s13_raw)) = (w13_res?, s13_res?);
            let gu_w_e = 2 * moe_inter * hidden;
            let gu_s_e = 2 * moe_inter * (hidden / 32);
            let gu_parts = (0..num_experts)
                .into_par_iter()
                .map(|e| {
                    quantize_pack_w4a16_g128_mxfp8_w13(
                        &w13_raw[e * gu_w_e..(e + 1) * gu_w_e],
                        &s13_raw[e * gu_s_e..(e + 1) * gu_s_e],
                        moe_inter,
                        hidden,
                    )
                })
                .collect::<Result<Vec<_>, HfError>>()?;
            drop(w13_raw);
            drop(s13_raw);

            let (w2_res, s2_res) =
                rayon::join(|| loader.load_u8(&w2_key), || loader.load_u8(&w2_scale_key));
            let ((_, w2_raw), (_, s2_raw)) = (w2_res?, s2_res?);
            let dn_w_e = hidden * moe_inter;
            let dn_s_e = hidden * (moe_inter / 32);
            let dn_parts = (0..num_experts)
                .into_par_iter()
                .map(|e| {
                    quantize_pack_w4a16_g128_mxfp8(
                        &w2_raw[e * dn_w_e..(e + 1) * dn_w_e],
                        &s2_raw[e * dn_s_e..(e + 1) * dn_s_e],
                        hidden,
                        moe_inter,
                    )
                })
                .collect::<Result<Vec<_>, HfError>>()?;
            return Ok((
                assemble_expert_bank_w4_or_w3(
                    gu_parts,
                    num_experts,
                    2 * moe_inter,
                    hidden,
                    TensorDType::W4A16G128,
                ),
                assemble_expert_bank_w4_or_w3(
                    dn_parts,
                    num_experts,
                    hidden,
                    moe_inter,
                    TensorDType::W4A16G128,
                ),
            ));
        }
    }

    // Fallback BF16/F16/F32 fused w13 / w2 -> W4A16_G128
    let (_, w13_f32) = load_inkling_f32(loader, &w13_key)?;
    let (_, w2_f32) = load_inkling_f32(loader, &w2_key)?;
    let gu_elems = 2 * moe_inter * hidden;
    let dn_elems = hidden * moe_inter;
    let gu_parts = (0..num_experts)
        .into_par_iter()
        .map(|e| {
            let sl = &w13_f32[e * gu_elems..(e + 1) * gu_elems];
            let (g, u) = deinterleave_w13_gate_up(sl, 1, 2 * moe_inter, hidden)?;
            let wgu = interleave_gate_up(&g, &u, moe_inter, hidden)?;
            quantize_pack_w4a16_g128(&wgu, 2 * moe_inter, hidden)
        })
        .collect::<Result<Vec<_>, HfError>>()?;
    let dn_parts = (0..num_experts)
        .into_par_iter()
        .map(|e| {
            let sl = &w2_f32[e * dn_elems..(e + 1) * dn_elems];
            quantize_pack_w4a16_g128(sl, hidden, moe_inter)
        })
        .collect::<Result<Vec<_>, HfError>>()?;
    Ok((
        assemble_expert_bank_w4_or_w3(
            gu_parts,
            num_experts,
            2 * moe_inter,
            hidden,
            TensorDType::W4A16G128,
        ),
        assemble_expert_bank_w4_or_w3(
            dn_parts,
            num_experts,
            hidden,
            moe_inter,
            TensorDType::W4A16G128,
        ),
    ))
}

fn load_inkling_nvfp4_global_scales(
    loader: &SafetensorsLoader,
    name: &str,
    num_experts: usize,
) -> Result<Vec<f32>, HfError> {
    let amax_key = format!("{name}_amax");
    let denom_key = format!("{name}_outer_scale_denominator");
    if loader.has(&amax_key) && loader.has(&denom_key) {
        let (_, amax) = loader.load_f32(&amax_key)?;
        let denom = loader
            .load_f32(&denom_key)?
            .1
            .first()
            .copied()
            .unwrap_or(0.0);
        if denom == 0.0 {
            return Ok(vec![1.0f32; num_experts]);
        }
        return Ok(amax.into_iter().map(|a| a / denom).collect());
    }
    let s2_key = format!("{name}_scale_2");
    if loader.has(&s2_key) {
        let (_, gs) = loader.load_f32(&s2_key)?;
        if gs.len() == num_experts {
            return Ok(gs);
        }
        let scalar = gs.first().copied().unwrap_or(1.0);
        return Ok(vec![scalar; num_experts]);
    }
    Ok(vec![1.0f32; num_experts])
}

fn deinterleave_nvfp4_w13_rows(
    raw_w: &[u8],
    raw_s: &[u8],
    inter: usize,
    k: usize,
) -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>) {
    let w_row = k / 2;
    let s_row = k / Nvfp4G16Spec::GROUP_SIZE;
    let mut gw = vec![0u8; inter * w_row];
    let mut uw = vec![0u8; inter * w_row];
    let mut gs = vec![0u8; inter * s_row];
    let mut us = vec![0u8; inter * s_row];
    for r in 0..inter {
        gw[r * w_row..(r + 1) * w_row]
            .copy_from_slice(&raw_w[(2 * r) * w_row..(2 * r + 1) * w_row]);
        uw[r * w_row..(r + 1) * w_row]
            .copy_from_slice(&raw_w[(2 * r + 1) * w_row..(2 * r + 2) * w_row]);
        gs[r * s_row..(r + 1) * s_row]
            .copy_from_slice(&raw_s[(2 * r) * s_row..(2 * r + 1) * s_row]);
        us[r * s_row..(r + 1) * s_row]
            .copy_from_slice(&raw_s[(2 * r + 1) * s_row..(2 * r + 2) * s_row]);
    }
    (gw, gs, uw, us)
}

/// Loads Inkling-2-Mini's built-in 3-layer DSpark MTP drafter directly from `mtp.safetensors`
/// (or a directory containing `mtp.safetensors`) into a typed [`DsparkMtpPacked`] (0 B disk).
///
/// # Errors
///
/// Returns [`HfError`] on missing `mtp.safetensors`, shape mismatches, or I/O failures.
pub fn load_dspark_mtp_weights(
    path: impl AsRef<Path>,
    target_cfg: &ModelConfig,
) -> Result<DsparkMtpPacked, HfError> {
    let path = path.as_ref();
    let st_path = if path.is_dir() {
        path.join(MTP_TENSORS_FILENAME)
    } else {
        path.to_path_buf()
    };
    let loader = SafetensorsLoader::open_single_file(&st_path)?;
    let hidden = target_cfg.hidden_size as usize;

    let (fw_sh, fw_raw) = loader.load_f32("fuse_weight")?;
    if fw_sh != [4, 4] {
        return Err(HfError::InvalidShape(format!(
            "expected DSpark fuse_weight [4, 4], got {fw_sh:?}"
        )));
    }
    let mut fuse_alpha = vec![0.0f32; 16];
    for row in 0..4 {
        let sl = &fw_raw[row * 4..(row + 1) * 4];
        let max_v = sl.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut exps = [0.0f32; 4];
        let mut sum = 0.0f32;
        for (i, &v) in sl.iter().enumerate() {
            let e = (v - max_v).exp();
            exps[i] = e;
            sum += e;
        }
        for i in 0..4 {
            fuse_alpha[row * 4 + i] = exps[i] / sum;
        }
    }

    let (_, mask_embed_f16) = load_tensor_f16_bytes(&loader, "mask_embed")?;
    let (_, final_norm) = loader.load_f32("norm.weight")?;
    let (_, markov_dflare_norm) = loader.load_f32("markov_head.dflare_norm.weight")?;

    let (w1_sh, markov_w1_f16) = load_tensor_f16_bytes(&loader, "markov_head.markov_w1.weight")?;
    if w1_sh.len() != 2 {
        return Err(HfError::InvalidShape(format!(
            "expected 2D markov_w1, got {w1_sh:?}"
        )));
    }
    let rank = w1_sh[1];

    let (rp_sh, rp_f32) = loader.load_f32("markov_head.rnn_proj.weight")?;
    let expected_cols = 2 * rank + 2 * hidden;
    if rp_sh != [3 * rank, expected_cols] {
        return Err(HfError::InvalidShape(format!(
            "expected rnn_proj.weight [{}, {expected_cols}], got {rp_sh:?}",
            3 * rank
        )));
    }
    let out_dim = 3 * rank;
    let mut w_sp = Vec::with_capacity(out_dim * 2 * rank);
    let mut w_h = Vec::with_capacity(out_dim * hidden);
    let mut w_f = Vec::with_capacity(out_dim * hidden);
    for r in 0..out_dim {
        let row = &rp_f32[r * expected_cols..(r + 1) * expected_cols];
        w_sp.extend_from_slice(&row[..2 * rank]);
        w_h.extend_from_slice(&row[2 * rank..2 * rank + hidden]);
        w_f.extend_from_slice(&row[2 * rank + hidden..expected_cols]);
    }
    let rnn_w_sp_f16 = cast_slice::<u16, u8>(&f32_slice_to_f16_bits(&w_sp)).to_vec();
    let rnn_w_h_f16 = cast_slice::<u16, u8>(&f32_slice_to_f16_bits(&w_h)).to_vec();
    let rnn_w_f_f16 = cast_slice::<u16, u8>(&f32_slice_to_f16_bits(&w_f)).to_vec();
    let (_, rnn_bias) = loader.load_f32("markov_head.rnn_proj.bias")?;
    let (_, hidden_out_w_f16) = load_tensor_f16_bytes(&loader, "markov_head.hidden_out.weight")?;
    let (_, hidden_out_b) = loader.load_f32("markov_head.hidden_out.bias")?;

    let mut layers = Vec::with_capacity(3);
    let mut inter_size = 0u32;
    for l in 0..3 {
        let lp = format!("layers.{l}");
        let (_, attn_norm) = loader.load_f32(&format!("{lp}.input_layernorm.weight"))?;
        let (_, dflare_norm) = loader.load_f32(&format!("{lp}.dflare_norm.weight"))?;
        let (_, q_norm) = loader.load_f32(&format!("{lp}.self_attn.q_norm.weight"))?;
        let (_, k_norm) = loader.load_f32(&format!("{lp}.self_attn.k_norm.weight"))?;
        let (_, k_norm_ctx) = loader.load_f32(&format!("{lp}.self_attn.k_norm_ctx.weight"))?;
        let (_, mlp_norm) = loader.load_f32(&format!("{lp}.post_attention_layernorm.weight"))?;

        let qkv = load_fused_qkv(
            &loader,
            &format!("{lp}.self_attn.q_proj"),
            &format!("{lp}.self_attn.k_proj"),
            &format!("{lp}.self_attn.v_proj"),
            TensorDType::W4A16G128,
            (128, 128),
        )?;
        let k_ctx = load_linear(
            &loader,
            &format!("{lp}.self_attn.k_proj_ctx"),
            TensorDType::W4A16G128,
            (128, 128),
        )?;
        let v_ctx = load_linear(
            &loader,
            &format!("{lp}.self_attn.v_proj_ctx"),
            TensorDType::W4A16G128,
            (128, 128),
        )?;
        let kv_ctx = concat_packed_linears(&[k_ctx, v_ctx])?;
        let o_proj = load_linear(
            &loader,
            &format!("{lp}.self_attn.o_proj"),
            TensorDType::W4A16G128,
            (128, 128),
        )?;
        // `launch_inkling_dspark_swiglu` expects contiguous `[gate[0..inter], up[0..inter]]`
        // rows per token, not TILE_N=16 interleaved `load_fused_gate_up`.
        let gate = load_linear(
            &loader,
            &format!("{lp}.mlp.gate_proj"),
            TensorDType::W4A16G128,
            (128, 128),
        )?;
        let up = load_linear(
            &loader,
            &format!("{lp}.mlp.up_proj"),
            TensorDType::W4A16G128,
            (128, 128),
        )?;
        inter_size = gate.rows() as u32;
        let gate_up = concat_packed_linears(&[gate, up])?;
        let down = load_linear(
            &loader,
            &format!("{lp}.mlp.down_proj"),
            TensorDType::W4A16G128,
            (128, 128),
        )?;

        layers.push(DsparkLayerPacked {
            attn_norm,
            dflare_norm,
            q_norm,
            k_norm,
            k_norm_ctx,
            mlp_norm,
            qkv,
            kv_ctx,
            o_proj,
            gate_up,
            down,
        });
    }

    let mut config = *target_cfg;
    config.family = xedeek_core::ModelFamily::Qwen3Dense;
    config.num_hidden_layers = 3;
    config.intermediate_size = inter_size;

    Ok(DsparkMtpPacked {
        config,
        rank,
        fuse_alpha,
        mask_embed_f16,
        final_norm,
        markov_dflare_norm,
        markov_w1_f16,
        rnn_w_sp_f16,
        rnn_w_h_f16,
        rnn_w_f_f16,
        rnn_bias,
        hidden_out_w_f16,
        hidden_out_b,
        layers,
    })
}

/// Extracts and `W4A16_G128`-packs `row_ids` from an Inkling-2-Mini target HF directory's
/// `unembed.weight` / `lm_head.weight` directly (zero `Vec<f32>` on BF16 via parallel `pread`).
///
/// # Errors
///
/// Returns [`HfError`] on missing unembed weight, out-of-bounds `row_ids`, or quantization failure.
pub fn extract_inkling_pruned_lm_head(
    target_hf_dir: impl AsRef<Path>,
    row_ids: &[u32],
) -> Result<(Vec<u32>, Vec<u16>), HfError> {
    let loader = SafetensorsLoader::open(target_hf_dir.as_ref())?;
    let w_key = loader
        .find_first(&[
            "model.llm.unembed.weight",
            "model.unembed.weight",
            "lm_head.weight",
            "model.llm.embed.weight",
            "model.embed_tokens.weight",
        ])
        .ok_or_else(|| {
            HfError::MissingAsset(format!(
                "Inkling HF dir {} missing unembed/lm_head weight",
                loader.model_dir().display()
            ))
        })?
        .to_owned();
    let prefix = w_key.strip_suffix(".weight").unwrap_or(&w_key);
    if loader_has_prequant(&loader, prefix) {
        let m = load_linear_as_w4a16(&loader, prefix)?;
        return gather_w4a16_rows(&m.qw, &m.sc, row_ids, m.rows, m.cols);
    }
    let (_, _, info) = loader.tensor_info(&w_key)?;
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
                        "row_id {rid} out of bounds for Inkling unembed total_rows={total_rows}"
                    )));
                }
                loader.read_tensor_range(&w_key, (r * row_bytes) as u64, dst)
            })?;
        return quantize_pack_w4a16_g128_bf16(&gathered_bf16, row_ids.len(), cols);
    }
    let (shape, w_f32) = load_inkling_f32(&loader, &w_key)?;
    if shape.len() != 2 {
        return Err(HfError::InvalidShape(format!(
            "expected 2D Inkling unembed for {w_key}, got {shape:?}"
        )));
    }
    let (total_rows, cols) = (shape[0], shape[1]);
    let mut gathered = Vec::with_capacity(row_ids.len() * cols);
    for &rid in row_ids {
        let r = rid as usize;
        if r >= total_rows {
            return Err(HfError::InvalidInput(format!(
                "row_id {rid} out of bounds for Inkling unembed total_rows={total_rows}"
            )));
        }
        gathered.extend_from_slice(&w_f32[r * cols..(r + 1) * cols]);
    }
    quantize_pack_w4a16_g128(&gathered, row_ids.len(), cols)
}
