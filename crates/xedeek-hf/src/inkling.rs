//! Inkling-2-Mini & DSpark MTP weight loaders (MXFP8, NVFP4, BF16).

use std::path::Path;

use bytemuck::cast_slice;
use xedeek_core::quant::nvfp4::{
    interleave_nvfp4_gate_up, repack_row_major_nvfp4_g16, Nvfp4G16Spec,
};
use xedeek_core::{ModelConfig, TensorDType};

use crate::load::{
    assemble_expert_bank_nvfp4, assemble_expert_bank_w4_or_w3, concat_packed_linears,
    extract_pruned_lm_head_for_key, f32_slice_to_f16_bits, load_fused_qkv, load_linear,
    load_linear_with_fallback, load_moe_experts_layer, load_tensor_f16_bytes, par_collect_experts,
    PackedExpertBank, PackedLinear,
};
use crate::prequant::MoeQuantMode;
use crate::quant_ext::{
    deinterleave_w13_gate_up, dequantize_mxfp8_e4m3_ue8m0, dequantize_nvfp4_e2m1,
    interleave_gate_up, quantize_pack_w4a16_g128, quantize_pack_w4a16_g128_mxfp8,
    quantize_pack_w4a16_g128_mxfp8_w13,
};
use crate::safetensors::{SafetensorsLoader, MTP_TENSORS_FILENAME};
use crate::HfError;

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

/// Loads an Inkling-2-Mini weight tensor as FP32 (transparently dequantizing MXFP8, NVFP4, or float).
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
        let scale_key = scale_cands.iter().find(|k| loader.has(k)).ok_or_else(|| {
            HfError::MissingAsset(format!(
                "quantized Inkling tensor {weight_key} ({}) missing scale tensor",
                info.dtype
            ))
        })?;
        let ((w_sh, raw_w), (s_sh, raw_s)) =
            (loader.load_u8(weight_key)?, loader.load_u8(scale_key)?);
        if w_sh.len() < 2 || s_sh.len() != w_sh.len() {
            return Err(HfError::InvalidShape(format!(
                "quantized Inkling tensor {weight_key} rank mismatch: w={w_sh:?}, s={s_sh:?}"
            )));
        }
        let outer: usize = w_sh[..w_sh.len() - 1].iter().copied().product();
        let (w_last, s_last) = (w_sh[w_sh.len() - 1], s_sh[s_sh.len() - 1]);
        if w_last == s_last * 8 {
            let gs_cands = [
                format!("{weight_key}_scale_2"),
                format!("{weight_key}.scale_2"),
                format!("{stem}.weight_scale_2"),
            ];
            let gs = match gs_cands.iter().find(|k| loader.has(k)) {
                Some(gk) => loader.load_f32(gk)?.1.first().copied().unwrap_or(1.0),
                None => 1.0,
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
pub fn load_inkling_linear(
    loader: &SafetensorsLoader,
    prefix: &str,
    fallback_dtype: TensorDType,
) -> Result<PackedLinear, HfError> {
    load_linear_with_fallback(loader, prefix, fallback_dtype, false, |l, p| {
        load_inkling_f32(l, &format!("{p}.weight"))
    })
}

fn load_inkling_nvfp4_experts(
    loader: &SafetensorsLoader,
    base: &str,
    num_experts: usize,
    moe_inter: usize,
    hidden: usize,
) -> Result<(PackedExpertBank, PackedExpertBank), HfError> {
    let (w13_key, w2_key) = (format!("{base}.w13_weight"), format!("{base}.w2_weight"));
    let (_, w13_raw) = loader.load_u8(&w13_key)?;
    let (_, w13_sc) = loader.load_u8(&format!("{base}.w13_weight_scale"))?;
    let w13_gs = load_inkling_nvfp4_global_scales(loader, &w13_key, num_experts)?;
    let (_, w2_raw) = loader.load_u8(&w2_key)?;
    let (_, w2_sc) = loader.load_u8(&format!("{base}.w2_weight_scale"))?;
    let w2_gs = load_inkling_nvfp4_global_scales(loader, &w2_key, num_experts)?;
    let (w13_e, s13_e) = (
        2 * moe_inter * (hidden / 2),
        2 * moe_inter * (hidden / Nvfp4G16Spec::GROUP_SIZE),
    );
    let (w2_e, s2_e) = (
        hidden * (moe_inter / 2),
        hidden * (moe_inter / Nvfp4G16Spec::GROUP_SIZE),
    );
    let gu_parts = par_collect_experts(num_experts, |e| {
        let (gw, gs_u8, uw, us_u8) = deinterleave_nvfp4_w13_rows(
            &w13_raw[e * w13_e..(e + 1) * w13_e],
            &w13_sc[e * s13_e..(e + 1) * s13_e],
            moe_inter,
            hidden,
        );
        let (g_qw, g_sc) = repack_row_major_nvfp4_g16(&gw, &gs_u8, moe_inter, hidden)?;
        let (u_qw, u_sc) = repack_row_major_nvfp4_g16(&uw, &us_u8, moe_inter, hidden)?;
        let (qw, sc) = interleave_nvfp4_gate_up(&g_qw, &g_sc, &u_qw, &u_sc, moe_inter, hidden)?;
        let gs = w13_gs.get(e).copied().unwrap_or(w13_gs[0]);
        Ok((qw, sc, vec![gs, gs]))
    })?;
    let dn_parts = par_collect_experts(num_experts, |e| {
        let (qw, sc) = repack_row_major_nvfp4_g16(
            &w2_raw[e * w2_e..(e + 1) * w2_e],
            &w2_sc[e * s2_e..(e + 1) * s2_e],
            hidden,
            moe_inter,
        )?;
        Ok((qw, sc, vec![w2_gs.get(e).copied().unwrap_or(w2_gs[0])]))
    })?;
    Ok((
        assemble_expert_bank_nvfp4(gu_parts, num_experts, 2 * moe_inter, hidden),
        assemble_expert_bank_nvfp4(dn_parts, num_experts, hidden, moe_inter),
    ))
}

type W4ExpertPair = (Vec<(Vec<u32>, Vec<u16>)>, Vec<(Vec<u32>, Vec<u16>)>);

fn try_load_inkling_mxfp8_experts(
    loader: &SafetensorsLoader,
    base: &str,
    num_experts: usize,
    moe_inter: usize,
    hidden: usize,
) -> Result<Option<W4ExpertPair>, HfError> {
    let (w13_key, w2_key) = (format!("{base}.w13_weight"), format!("{base}.w2_weight"));
    let (w13_sc_key, w2_sc_key) = (
        format!("{base}.w13_weight_scale"),
        format!("{base}.w2_weight_scale"),
    );
    if !loader.has(&w13_sc_key) || !loader.has(&w2_sc_key) {
        return Ok(None);
    }
    let ((_, _, w13_i), (_, _, s13_i), (_, _, w2_i), (_, _, s2_i)) = (
        loader.tensor_info(&w13_key)?,
        loader.tensor_info(&w13_sc_key)?,
        loader.tensor_info(&w2_key)?,
        loader.tensor_info(&w2_sc_key)?,
    );
    if !(w13_i.dtype == "F8_E4M3"
        && w2_i.dtype == "F8_E4M3"
        && w13_i.shape.last().copied() == s13_i.shape.last().map(|s| s * 32)
        && w2_i.shape.last().copied() == s2_i.shape.last().map(|s| s * 32))
    {
        return Ok(None);
    }
    let (w13_r, s13_r) = rayon::join(|| loader.load_u8(&w13_key), || loader.load_u8(&w13_sc_key));
    let ((_, w13_raw), (_, s13_raw)) = (w13_r?, s13_r?);
    let (gu_w, gu_s) = (2 * moe_inter * hidden, 2 * moe_inter * (hidden / 32));
    let gu_parts = par_collect_experts(num_experts, |e| {
        quantize_pack_w4a16_g128_mxfp8_w13(
            &w13_raw[e * gu_w..(e + 1) * gu_w],
            &s13_raw[e * gu_s..(e + 1) * gu_s],
            moe_inter,
            hidden,
        )
    })?;
    drop((w13_raw, s13_raw));
    let (w2_r, s2_r) = rayon::join(|| loader.load_u8(&w2_key), || loader.load_u8(&w2_sc_key));
    let ((_, w2_raw), (_, s2_raw)) = (w2_r?, s2_r?);
    let (dn_w, dn_s) = (hidden * moe_inter, hidden * (moe_inter / 32));
    let dn_parts = par_collect_experts(num_experts, |e| {
        quantize_pack_w4a16_g128_mxfp8(
            &w2_raw[e * dn_w..(e + 1) * dn_w],
            &s2_raw[e * dn_s..(e + 1) * dn_s],
            hidden,
            moe_inter,
        )
    })?;
    Ok(Some((gu_parts, dn_parts)))
}

/// Loads one Inkling-2-Mini fused MoE expert layer (`w13_weight` + `w2_weight` in NVFP4, MXFP8,
/// or BF16, or standard per-expert HF layout) into `(gate_up_bank, down_bank)`.
pub fn load_inkling_experts_layer(
    loader: &SafetensorsLoader,
    layer_prefix: &str,
    layer: usize,
    num_experts: usize,
    moe_inter: usize,
    hidden: usize,
) -> Result<(PackedExpertBank, PackedExpertBank), HfError> {
    let base = format!("{layer_prefix}{layer}.mlp.experts");
    let (w13_key, w2_key) = (format!("{base}.w13_weight"), format!("{base}.w2_weight"));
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

    let has_nvfp4 = loader.has(&format!("{base}.w13_weight_scale_2"))
        || (loader.has(&format!("{base}.w13_weight_amax"))
            && loader.has(&format!("{base}.w13_weight_outer_scale_denominator")));
    if has_nvfp4 {
        return load_inkling_nvfp4_experts(loader, &base, num_experts, moe_inter, hidden);
    }

    let assemble_w4 = |gu, dn| {
        (
            assemble_expert_bank_w4_or_w3(
                gu,
                num_experts,
                2 * moe_inter,
                hidden,
                TensorDType::W4A16G128,
            ),
            assemble_expert_bank_w4_or_w3(
                dn,
                num_experts,
                hidden,
                moe_inter,
                TensorDType::W4A16G128,
            ),
        )
    };

    // Direct zero-Vec<f32> MXFP8 fused w13 / w2 -> W4A16_G128 fast path.
    if let Some((gu_parts, dn_parts)) =
        try_load_inkling_mxfp8_experts(loader, &base, num_experts, moe_inter, hidden)?
    {
        return Ok(assemble_w4(gu_parts, dn_parts));
    }

    let ((_, w13_f32), (_, w2_f32)) = (
        load_inkling_f32(loader, &w13_key)?,
        load_inkling_f32(loader, &w2_key)?,
    );
    let (gu_elems, dn_elems) = (2 * moe_inter * hidden, hidden * moe_inter);
    let gu_parts = par_collect_experts(num_experts, |e| {
        let (g, u) = deinterleave_w13_gate_up(
            &w13_f32[e * gu_elems..(e + 1) * gu_elems],
            1,
            2 * moe_inter,
            hidden,
        )?;
        quantize_pack_w4a16_g128(
            &interleave_gate_up(&g, &u, moe_inter, hidden)?,
            2 * moe_inter,
            hidden,
        )
    })?;
    let dn_parts = par_collect_experts(num_experts, |e| {
        quantize_pack_w4a16_g128(&w2_f32[e * dn_elems..(e + 1) * dn_elems], hidden, moe_inter)
    })?;
    Ok(assemble_w4(gu_parts, dn_parts))
}

fn load_inkling_nvfp4_global_scales(
    loader: &SafetensorsLoader,
    name: &str,
    num_experts: usize,
) -> Result<Vec<f32>, HfError> {
    let (amax_key, denom_key) = (
        format!("{name}_amax"),
        format!("{name}_outer_scale_denominator"),
    );
    if loader.has(&amax_key) && loader.has(&denom_key) {
        let (_, amax) = loader.load_f32(&amax_key)?;
        let denom = loader
            .load_f32(&denom_key)?
            .1
            .first()
            .copied()
            .unwrap_or(0.0);
        return Ok(if denom == 0.0 {
            vec![1.0f32; num_experts]
        } else {
            amax.into_iter().map(|a| a / denom).collect()
        });
    }
    let s2_key = format!("{name}_scale_2");
    if loader.has(&s2_key) {
        let (_, gs) = loader.load_f32(&s2_key)?;
        return Ok(if gs.len() == num_experts {
            gs
        } else {
            vec![gs.first().copied().unwrap_or(1.0); num_experts]
        });
    }
    Ok(vec![1.0f32; num_experts])
}

fn deinterleave_nvfp4_w13_rows(
    raw_w: &[u8],
    raw_s: &[u8],
    inter: usize,
    k: usize,
) -> (Vec<u8>, Vec<u8>, Vec<u8>, Vec<u8>) {
    let (w_row, s_row) = (k / 2, k / Nvfp4G16Spec::GROUP_SIZE);
    let (mut gw, mut uw) = (vec![0u8; inter * w_row], vec![0u8; inter * w_row]);
    let (mut gs, mut us) = (vec![0u8; inter * s_row], vec![0u8; inter * s_row]);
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

fn load_dspark_fuse_alpha(loader: &SafetensorsLoader) -> Result<Vec<f32>, HfError> {
    let (fw_sh, fw_raw) = loader.load_f32("fuse_weight")?;
    if fw_sh != [4, 4] {
        return Err(HfError::InvalidShape(format!(
            "expected DSpark fuse_weight [4, 4], got {fw_sh:?}"
        )));
    }
    let mut fuse_alpha = vec![0.0f32; 16];
    for (row_in, row_out) in fw_raw
        .as_chunks::<4>()
        .0
        .iter()
        .zip(fuse_alpha.as_chunks_mut::<4>().0.iter_mut())
    {
        let max_v = row_in.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0.0f32;
        for (dst, &v) in row_out.iter_mut().zip(row_in) {
            *dst = (v - max_v).exp();
            sum += *dst;
        }
        for v in row_out.iter_mut() {
            *v /= sum;
        }
    }
    Ok(fuse_alpha)
}

fn load_dspark_layer(
    loader: &SafetensorsLoader,
    layer_idx: usize,
) -> Result<(DsparkLayerPacked, u32), HfError> {
    let load_w4 = |pfx: String| load_linear(loader, &pfx, TensorDType::W4A16G128, (128, 128));
    let lp = format!("layers.{layer_idx}");
    let gate = load_w4(format!("{lp}.mlp.gate_proj"))?;
    let inter_size = gate.rows() as u32;
    let up = load_w4(format!("{lp}.mlp.up_proj"))?;
    let k_ctx = load_w4(format!("{lp}.self_attn.k_proj_ctx"))?;
    let v_ctx = load_w4(format!("{lp}.self_attn.v_proj_ctx"))?;
    let packed = DsparkLayerPacked {
        attn_norm: loader.load_f32(&format!("{lp}.input_layernorm.weight"))?.1,
        dflare_norm: loader.load_f32(&format!("{lp}.dflare_norm.weight"))?.1,
        q_norm: loader.load_f32(&format!("{lp}.self_attn.q_norm.weight"))?.1,
        k_norm: loader.load_f32(&format!("{lp}.self_attn.k_norm.weight"))?.1,
        k_norm_ctx: loader
            .load_f32(&format!("{lp}.self_attn.k_norm_ctx.weight"))?
            .1,
        mlp_norm: loader
            .load_f32(&format!("{lp}.post_attention_layernorm.weight"))?
            .1,
        qkv: load_fused_qkv(
            loader,
            &format!("{lp}.self_attn.q_proj"),
            &format!("{lp}.self_attn.k_proj"),
            &format!("{lp}.self_attn.v_proj"),
            TensorDType::W4A16G128,
            (128, 128),
        )?,
        kv_ctx: concat_packed_linears(&[k_ctx, v_ctx])?,
        o_proj: load_w4(format!("{lp}.self_attn.o_proj"))?,
        // `launch_inkling_dspark_swiglu` expects contiguous `[gate; up]` rows, not TILE_N=16 interleaved.
        gate_up: concat_packed_linears(&[gate, up])?,
        down: load_w4(format!("{lp}.mlp.down_proj"))?,
    };
    Ok((packed, inter_size))
}

/// Loads Inkling-2-Mini's built-in 3-layer DSpark MTP drafter directly from `mtp.safetensors`.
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

    let fuse_alpha = load_dspark_fuse_alpha(&loader)?;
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
    let (mut w_sp, mut w_h, mut w_f) = (
        Vec::with_capacity(out_dim * 2 * rank),
        Vec::with_capacity(out_dim * hidden),
        Vec::with_capacity(out_dim * hidden),
    );
    for row in rp_f32.chunks_exact(expected_cols) {
        w_sp.extend_from_slice(&row[..2 * rank]);
        w_h.extend_from_slice(&row[2 * rank..2 * rank + hidden]);
        w_f.extend_from_slice(&row[2 * rank + hidden..]);
    }
    let to_f16 = |v: &[f32]| cast_slice::<u16, u8>(&f32_slice_to_f16_bits(v)).to_vec();
    let (_, rnn_bias) = loader.load_f32("markov_head.rnn_proj.bias")?;
    let (_, hidden_out_w_f16) = load_tensor_f16_bytes(&loader, "markov_head.hidden_out.weight")?;
    let (_, hidden_out_b) = loader.load_f32("markov_head.hidden_out.bias")?;

    let mut layers = Vec::with_capacity(3);
    let mut inter_size = 0u32;
    for l in 0..3 {
        let (layer, inter) = load_dspark_layer(&loader, l)?;
        inter_size = inter;
        layers.push(layer);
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
        rnn_w_sp_f16: to_f16(&w_sp),
        rnn_w_h_f16: to_f16(&w_h),
        rnn_w_f_f16: to_f16(&w_f),
        rnn_bias,
        hidden_out_w_f16,
        hidden_out_b,
        layers,
    })
}

/// Extracts and `W4A16_G128`-packs `row_ids` from an Inkling-2-Mini target HF directory's
/// `unembed.weight` / `lm_head.weight` directly.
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
    extract_pruned_lm_head_for_key(&loader, &w_key, row_ids, false, |l, _| {
        load_inkling_f32(l, &w_key)
    })
}
