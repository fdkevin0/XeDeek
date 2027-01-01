//! Quantized (`MXFP8`, `NVFP4`, `BF16`) weight loaders and fused `w13`/`w2` MoE expert repacking.

use xedeek_core::quant::mxfp8::{
    pack_mxfp8_g32_from_raw, pack_mxfp8_g32_interleaved_w13_from_raw, Mxfp8G32Spec,
};
use xedeek_core::quant::nvfp4::{
    interleave_nvfp4_gate_up, repack_row_major_nvfp4_g16, Nvfp4G16Spec,
};
use xedeek_core::TensorDType;

use crate::load::{
    assemble_expert_bank_nvfp4, concat_u32_and, load_linear_with_fallback, load_moe_experts_layer,
    par_collect_experts, PackedExpertBank, PackedLinear,
};
use crate::prequant::MoeQuantMode;
use crate::quant_ext::{dequantize_mxfp8_e4m3_ue8m0, dequantize_nvfp4_e2m1};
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

/// Returns `true` when fused MoE expert weights (`{base}.w13_weight` + `{base}.w2_weight`)
/// carry native OCP `MXFP8_G32` (`F8_E4M3` + `U8` per-32 UE8M0 scale) tensors.
#[must_use]
pub fn loader_has_fused_mxfp8_experts(loader: &SafetensorsLoader, base: &str) -> bool {
    let (w13_k, w2_k) = (format!("{base}.w13_weight"), format!("{base}.w2_weight"));
    let is_mxfp8 = |wk: &str| {
        let sk = format!("{wk}_scale");
        let (Ok((_, _, wi)), Ok((_, _, si))) = (loader.tensor_info(wk), loader.tensor_info(&sk))
        else {
            return false;
        };
        wi.dtype == "F8_E4M3"
            && si.dtype == "U8"
            && wi.shape.len() == 3
            && si.shape.len() == 3
            && wi.shape[..2] == si.shape[..2]
            && wi.shape[2] == si.shape[2] * Mxfp8G32Spec::GROUP_SIZE
    };
    is_mxfp8(&w13_k) && is_mxfp8(&w2_k)
}

fn load_mxfp8_experts(
    loader: &SafetensorsLoader,
    (w13_k, w2_k): (&str, &str),
    (num_experts, moe_inter, hidden): (usize, usize, usize),
) -> Result<(PackedExpertBank, PackedExpertBank), HfError> {
    let (w13_raw, w13_sc) = load_u8_pair(loader, w13_k, &format!("{w13_k}_scale"))?;
    let gu_rows = 2 * moe_inter;
    let (w13_e, s13_e) = (
        gu_rows * hidden,
        gu_rows * (hidden / Mxfp8G32Spec::GROUP_SIZE),
    );
    let gu_parts = par_collect_experts(num_experts, |e| {
        Ok(pack_mxfp8_g32_interleaved_w13_from_raw(
            chunk(&w13_raw, e, w13_e),
            chunk(&w13_sc, e, s13_e),
            moe_inter,
            hidden,
        )?)
    })?;
    drop((w13_raw, w13_sc));

    let (w2_raw, w2_sc) = load_u8_pair(loader, w2_k, &format!("{w2_k}_scale"))?;
    let (w2_e, s2_e) = (
        hidden * moe_inter,
        hidden * (moe_inter / Mxfp8G32Spec::GROUP_SIZE),
    );
    let dn_parts = par_collect_experts(num_experts, |e| {
        Ok(pack_mxfp8_g32_from_raw(
            chunk(&w2_raw, e, w2_e),
            chunk(&w2_sc, e, s2_e),
            hidden,
            moe_inter,
        )?)
    })?;
    let ((gu_qw, gu_sc), (dn_qw, dn_sc)) = (concat_u32_and(gu_parts), concat_u32_and(dn_parts));
    Ok((
        PackedExpertBank::Mxfp8 {
            num_experts,
            rows_per_expert: gu_rows,
            cols: hidden,
            qw: gu_qw,
            sc: gu_sc,
        },
        PackedExpertBank::Mxfp8 {
            num_experts,
            rows_per_expert: hidden,
            cols: moe_inter,
            qw: dn_qw,
            sc: dn_sc,
        },
    ))
}

/// Loads one fused MoE expert layer (`w13_weight` + `w2_weight` in native `NVFP4` or `MXFP8_G32`,
/// or standard pre-quantized per-expert HF layout) into `(gate_up_bank, down_bank)`.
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
    if loader_has_fused_mxfp8_experts(loader, &base) {
        return load_mxfp8_experts(loader, (&w13_k, &w2_k), dims);
    }
    Err(HfError::UnsupportedDtype(format!(
        "fused MoE expert weights {w13_k} require native NVFP4 or MXFP8_G32 scales; online lossy W4 quantization is not supported"
    )))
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
