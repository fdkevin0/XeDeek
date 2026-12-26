//! Quantized (`MXFP8`, `NVFP4`, `BF16`) weight loaders and fused `w13`/`w2` MoE expert repacking.

use xedeek_core::quant::nvfp4::{
    interleave_nvfp4_gate_up, repack_row_major_nvfp4_g16, Nvfp4G16Spec,
};
use xedeek_core::TensorDType;

use crate::load::{
    assemble_expert_bank_nvfp4, assemble_expert_bank_w4_or_w3, load_linear_with_fallback,
    load_moe_experts_layer, par_collect_experts, PackedExpertBank, PackedLinear,
};
use crate::prequant::MoeQuantMode;
use crate::quant_ext::{
    deinterleave_w13_gate_up, dequantize_mxfp8_e4m3_ue8m0, dequantize_nvfp4_e2m1,
    interleave_gate_up, quantize_pack_w4a16_g128, quantize_pack_w4a16_g128_mxfp8,
    quantize_pack_w4a16_g128_mxfp8_w13,
};
use crate::safetensors::SafetensorsLoader;
use crate::HfError;

fn chunk<T>(s: &[T], e: usize, n: usize) -> &[T] {
    &s[e * n..(e + 1) * n]
}

fn find_scale_key(loader: &SafetensorsLoader, key: &str, suffixes: &[&str]) -> Option<String> {
    let stem = key.strip_suffix(".weight").unwrap_or(key);
    suffixes
        .iter()
        .map(|s| format!("{key}{s}"))
        .chain(std::iter::once(format!("{stem}.weight{}", suffixes[0])))
        .find(|k| loader.has(k))
}

fn load_u8_pair(
    loader: &SafetensorsLoader,
    a: &str,
    b: &str,
) -> Result<(Vec<u8>, Vec<u8>), HfError> {
    let (ra, rb) = rayon::join(|| loader.load_u8(a), || loader.load_u8(b));
    Ok((ra?.1, rb?.1))
}

fn split_even_odd_rows(raw: &[u8], inter: usize, row_bytes: usize) -> (Vec<u8>, Vec<u8>) {
    let (mut even, mut odd) = (vec![0u8; inter * row_bytes], vec![0u8; inter * row_bytes]);
    for r in 0..inter {
        even[r * row_bytes..(r + 1) * row_bytes].copy_from_slice(chunk(raw, 2 * r, row_bytes));
        odd[r * row_bytes..(r + 1) * row_bytes].copy_from_slice(chunk(raw, 2 * r + 1, row_bytes));
    }
    (even, odd)
}

/// Loads a weight tensor as FP32 (transparently dequantizing `MXFP8`, `NVFP4`, or float storage).
pub fn load_quantized_f32(
    loader: &SafetensorsLoader,
    weight_key: &str,
) -> Result<(Vec<usize>, Vec<f32>), HfError> {
    let (_, _, info) = loader.tensor_info(weight_key)?;
    if !matches!(info.dtype.as_str(), "U8" | "F4" | "E2M1" | "F8_E4M3") {
        return loader.load_f32(weight_key);
    }
    let scale_key = find_scale_key(loader, weight_key, &["_scale", ".scale", "_scale_inv"])
        .ok_or_else(|| {
            HfError::MissingAsset(format!(
                "quantized tensor {weight_key} ({}) missing scale tensor",
                info.dtype
            ))
        })?;
    let ((mut w_sh, raw_w), (s_sh, raw_s)) =
        (loader.load_u8(weight_key)?, loader.load_u8(&scale_key)?);
    if w_sh.len() < 2 || s_sh.len() != w_sh.len() {
        return Err(HfError::InvalidShape(format!(
            "quantized tensor {weight_key} rank mismatch: w={w_sh:?}, s={s_sh:?}"
        )));
    }
    let outer: usize = w_sh[..w_sh.len() - 1].iter().copied().product();
    let (w_last, s_last) = (w_sh[w_sh.len() - 1], s_sh[s_sh.len() - 1]);
    if w_last == s_last * 8 {
        let gs = find_scale_key(loader, weight_key, &["_scale_2", ".scale_2"])
            .map(|gk| Ok::<_, HfError>(loader.load_f32(&gk)?.1.first().copied().unwrap_or(1.0)))
            .transpose()?
            .unwrap_or(1.0);
        let k = w_last * 2;
        if let Some(last) = w_sh.last_mut() {
            *last = k;
        }
        return Ok((w_sh, dequantize_nvfp4_e2m1(&raw_w, &raw_s, outer, k, gs)?));
    }
    if w_last == s_last * 32 {
        return Ok((
            w_sh,
            dequantize_mxfp8_e4m3_ue8m0(&raw_w, &raw_s, outer, w_last)?,
        ));
    }
    Err(HfError::InvalidShape(format!(
        "unrecognized quantized scale ratio for {weight_key}: w={w_sh:?}, s={s_sh:?}"
    )))
}

/// Loads one linear projection (`NVFP4_G16` lossless if `weight_scale_2` is present,
/// else `MXFP8` / `BF16` quantized into `W4A16_G128` or `Q8_0`).
pub fn load_quantized_linear(
    loader: &SafetensorsLoader,
    prefix: &str,
    fallback_dtype: TensorDType,
) -> Result<PackedLinear, HfError> {
    load_linear_with_fallback(loader, prefix, fallback_dtype, false, |l, p| {
        load_quantized_f32(l, &format!("{p}.weight"))
    })
}

fn load_nvfp4_experts(
    loader: &SafetensorsLoader,
    (w13_k, w2_k): (&str, &str),
    (num_experts, moe_inter, hidden): (usize, usize, usize),
) -> Result<(PackedExpertBank, PackedExpertBank), HfError> {
    let (w13_raw, w13_sc) = load_u8_pair(loader, w13_k, &format!("{w13_k}_scale"))?;
    let w13_gs = load_nvfp4_global_scales(loader, w13_k, num_experts)?;
    let (w2_raw, w2_sc) = load_u8_pair(loader, w2_k, &format!("{w2_k}_scale"))?;
    let w2_gs = load_nvfp4_global_scales(loader, w2_k, num_experts)?;
    let (w13_row, s13_row) = (hidden / 2, hidden / Nvfp4G16Spec::GROUP_SIZE);
    let (w13_e, s13_e) = (2 * moe_inter * w13_row, 2 * moe_inter * s13_row);
    let (w2_e, s2_e) = (
        hidden * (moe_inter / 2),
        hidden * (moe_inter / Nvfp4G16Spec::GROUP_SIZE),
    );
    let gu = par_collect_experts(num_experts, |e| {
        let (gw, uw) = split_even_odd_rows(chunk(&w13_raw, e, w13_e), moe_inter, w13_row);
        let (gs_u8, us_u8) = split_even_odd_rows(chunk(&w13_sc, e, s13_e), moe_inter, s13_row);
        let (g_qw, g_sc) = repack_row_major_nvfp4_g16(&gw, &gs_u8, moe_inter, hidden)?;
        let (u_qw, u_sc) = repack_row_major_nvfp4_g16(&uw, &us_u8, moe_inter, hidden)?;
        let (qw, sc) = interleave_nvfp4_gate_up(&g_qw, &g_sc, &u_qw, &u_sc, moe_inter, hidden)?;
        let gs = w13_gs.get(e).copied().unwrap_or(w13_gs[0]);
        Ok((qw, sc, vec![gs, gs]))
    })?;
    let dn = par_collect_experts(num_experts, |e| {
        let (qw, sc) = repack_row_major_nvfp4_g16(
            chunk(&w2_raw, e, w2_e),
            chunk(&w2_sc, e, s2_e),
            hidden,
            moe_inter,
        )?;
        Ok((qw, sc, vec![w2_gs.get(e).copied().unwrap_or(w2_gs[0])]))
    })?;
    Ok((
        assemble_expert_bank_nvfp4(gu, num_experts, 2 * moe_inter, hidden),
        assemble_expert_bank_nvfp4(dn, num_experts, hidden, moe_inter),
    ))
}

type W4ExpertPair = (Vec<(Vec<u32>, Vec<u16>)>, Vec<(Vec<u32>, Vec<u16>)>);

fn try_load_mxfp8_experts(
    loader: &SafetensorsLoader,
    (w13_k, w2_k): (&str, &str),
    (num_experts, moe_inter, hidden): (usize, usize, usize),
) -> Result<Option<W4ExpertPair>, HfError> {
    let (s13_k, s2_k) = (format!("{w13_k}_scale"), format!("{w2_k}_scale"));
    if !loader.has(&s13_k) || !loader.has(&s2_k) {
        return Ok(None);
    }
    let is_mxfp8 = |wk: &str, sk: &str| -> Result<bool, HfError> {
        let ((_, _, wi), (_, _, si)) = (loader.tensor_info(wk)?, loader.tensor_info(sk)?);
        Ok(wi.dtype == "F8_E4M3" && wi.shape.last().copied() == si.shape.last().map(|s| s * 32))
    };
    if !is_mxfp8(w13_k, &s13_k)? || !is_mxfp8(w2_k, &s2_k)? {
        return Ok(None);
    }
    let (w13, s13) = load_u8_pair(loader, w13_k, &s13_k)?;
    let (gu_w, gu_s) = (2 * moe_inter * hidden, 2 * moe_inter * (hidden / 32));
    let gu = par_collect_experts(num_experts, |e| {
        quantize_pack_w4a16_g128_mxfp8_w13(
            chunk(&w13, e, gu_w),
            chunk(&s13, e, gu_s),
            moe_inter,
            hidden,
        )
    })?;
    drop((w13, s13));
    let (w2, s2) = load_u8_pair(loader, w2_k, &s2_k)?;
    let (dn_w, dn_s) = (hidden * moe_inter, hidden * (moe_inter / 32));
    let dn = par_collect_experts(num_experts, |e| {
        quantize_pack_w4a16_g128_mxfp8(chunk(&w2, e, dn_w), chunk(&s2, e, dn_s), hidden, moe_inter)
    })?;
    Ok(Some((gu, dn)))
}

/// Loads one fused MoE expert layer (`w13_weight` + `w2_weight` in `NVFP4`, `MXFP8`,
/// or `BF16`, or standard per-expert HF layout) into `(gate_up_bank, down_bank)`.
pub fn load_fused_w13_experts_layer(
    loader: &SafetensorsLoader,
    layer_prefix: &str,
    layer: usize,
    num_experts: usize,
    moe_inter: usize,
    hidden: usize,
) -> Result<(PackedExpertBank, PackedExpertBank), HfError> {
    let base = format!("{layer_prefix}{layer}.mlp.experts");
    let (w13_k, w2_k) = (format!("{base}.w13_weight"), format!("{base}.w2_weight"));
    if !loader.has(&w13_k) {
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
    let dims = (num_experts, moe_inter, hidden);
    if loader.has(&format!("{w13_k}_scale_2"))
        || (loader.has(&format!("{w13_k}_amax"))
            && loader.has(&format!("{w13_k}_outer_scale_denominator")))
    {
        return load_nvfp4_experts(loader, (&w13_k, &w2_k), dims);
    }

    // Direct zero-Vec<f32> MXFP8 fused w13 / w2 -> W4A16_G128 fast path.
    let (gu_parts, dn_parts) = if let Some(pair) =
        try_load_mxfp8_experts(loader, (&w13_k, &w2_k), dims)?
    {
        pair
    } else {
        let ((_, w13), (_, w2)) = (
            load_quantized_f32(loader, &w13_k)?,
            load_quantized_f32(loader, &w2_k)?,
        );
        let (gu_e, dn_e) = (2 * moe_inter * hidden, hidden * moe_inter);
        let gu = par_collect_experts(num_experts, |e| {
            let (g, u) = deinterleave_w13_gate_up(chunk(&w13, e, gu_e), 1, 2 * moe_inter, hidden)?;
            quantize_pack_w4a16_g128(
                &interleave_gate_up(&g, &u, moe_inter, hidden)?,
                2 * moe_inter,
                hidden,
            )
        })?;
        let dn = par_collect_experts(num_experts, |e| {
            quantize_pack_w4a16_g128(chunk(&w2, e, dn_e), hidden, moe_inter)
        })?;
        (gu, dn)
    };
    let dt = TensorDType::W4A16G128;
    Ok((
        assemble_expert_bank_w4_or_w3(gu_parts, num_experts, 2 * moe_inter, hidden, dt),
        assemble_expert_bank_w4_or_w3(dn_parts, num_experts, hidden, moe_inter, dt),
    ))
}

fn load_nvfp4_global_scales(
    loader: &SafetensorsLoader,
    name: &str,
    num_experts: usize,
) -> Result<Vec<f32>, HfError> {
    let (amax_k, denom_k) = (
        format!("{name}_amax"),
        format!("{name}_outer_scale_denominator"),
    );
    if loader.has(&amax_k) && loader.has(&denom_k) {
        let (_, amax) = loader.load_f32(&amax_k)?;
        let denom = loader.load_f32(&denom_k)?.1.first().copied().unwrap_or(0.0);
        return Ok(if denom == 0.0 {
            vec![1.0; num_experts]
        } else {
            amax.into_iter().map(|a| a / denom).collect()
        });
    }
    let s2_k = format!("{name}_scale_2");
    if loader.has(&s2_k) {
        let (_, gs) = loader.load_f32(&s2_k)?;
        return Ok(if gs.len() == num_experts {
            gs
        } else {
            vec![gs.first().copied().unwrap_or(1.0); num_experts]
        });
    }
    Ok(vec![1.0; num_experts])
}
