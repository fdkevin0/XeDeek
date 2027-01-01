//! Low-level Safetensors float, FP8, RMSNorm, FP16-byte, and causal conv1d decoders.

use bytemuck::cast_slice;
use half::f16;
use rayon::prelude::*;
use xedeek_core::quant::nvfp4::dequantize_unpack_nvfp4_g16;
use xedeek_core::quant::w4a16::dequantize_unpack_w4a16_g128;
use xedeek_core::TensorDType;

use crate::prequant::{
    load_nvfp4_matrix, load_prequant_matrix, loader_has_mxfp8, loader_has_nvfp4,
    loader_has_prequant,
};
use crate::quant_ext::{
    bf16_bytes_to_f16_bytes, dequant_fp8_block_generic, dequantize_mxfp8_e4m3_ue8m0, fp8_e4m3fn_lut,
};
use crate::safetensors::SafetensorsLoader;
use crate::HfError;

/// Converts a slice of `f32` values into IEEE-754 FP16 bits in parallel via `rayon`.
#[must_use]
pub fn f32_slice_to_f16_bits(vals: &[f32]) -> Vec<u16> {
    vals.par_iter()
        .map(|&v| f16::from_f32(v).to_bits())
        .collect()
}

pub(crate) fn par_map_to_f16_bytes<T: Sync>(
    src: &[T],
    to_f32: impl Fn(&T) -> f32 + Sync,
) -> Vec<u8> {
    let mut out = vec![0u8; src.len() * 2];
    out.par_chunks_mut(65_536)
        .zip(src.par_chunks(32_768))
        .for_each(|(dst, chunk)| {
            for (item, slot) in chunk.iter().zip(dst.as_chunks_mut::<2>().0.iter_mut()) {
                *slot = f16::from_f32(to_f32(item)).to_bits().to_le_bytes();
            }
        });
    out
}

fn dequant_fp8_tensor_with_scale(
    raw: &[u8],
    w_shape: &[usize],
    scale_shape: &[usize],
    scales: &[f32],
    key: &str,
) -> Result<Vec<f32>, HfError> {
    let numel: usize = w_shape.iter().product();
    if raw.len() != numel {
        return Err(HfError::InvalidShape(format!(
            "F8_E4M3 byte length {} mismatch for {key} ({w_shape:?})",
            raw.len()
        )));
    }
    if scales.len() == 1 {
        let (lut, s) = (fp8_e4m3fn_lut(), scales[0]);
        let mut out = vec![0.0f32; numel];
        out.par_chunks_mut(65_536)
            .zip(raw.par_chunks(65_536))
            .for_each(|(dst, src)| {
                for (&b, d) in src.iter().zip(dst.iter_mut()) {
                    *d = lut[usize::from(b)] * s;
                }
            });
        return Ok(out);
    }
    if let &[rows, cols] = w_shape {
        if let &[sb_r, sb_c] = scale_shape {
            if sb_r > 0 && sb_c > 0 {
                let (br, bc) = (rows.div_ceil(sb_r), cols.div_ceil(sb_c));
                if rows.div_ceil(br) == sb_r && cols.div_ceil(bc) == sb_c {
                    return dequant_fp8_block_generic(raw, scales, rows, cols, (br, bc));
                }
            }
        }
        if scale_shape == [rows] && cols > 0 {
            return dequant_fp8_block_generic(raw, scales, rows, cols, (1, cols));
        }
    }
    Err(HfError::InvalidShape(format!(
        "unsupported FP8 scale shape {scale_shape:?} for {key} ({w_shape:?})"
    )))
}

pub(crate) fn find_fp8_scale_key(loader: &SafetensorsLoader, prefix: &str) -> Option<String> {
    [".weight_scale_inv", ".weight_scale"]
        .into_iter()
        .map(|s| format!("{prefix}{s}"))
        .find(|k| loader.has(k))
}

pub(crate) fn load_f32_or_fp8(
    loader: &SafetensorsLoader,
    prefix: &str,
    explicit_block: Option<(usize, usize)>,
) -> Result<(Vec<usize>, Vec<f32>), HfError> {
    if loader_has_mxfp8(loader, prefix) {
        let (w_sh, w_raw) = loader.load_u8(&format!("{prefix}.weight"))?;
        let (_, s_raw) = loader.load_u8(&format!("{prefix}.weight_scale"))?;
        let vals = dequantize_mxfp8_e4m3_ue8m0(&w_raw, &s_raw, w_sh[0], w_sh[1])?;
        return Ok((w_sh, vals));
    }
    let w_key = format!("{prefix}.weight");
    let s_key = match explicit_block {
        Some(_) => {
            let inv = format!("{prefix}.weight_scale_inv");
            loader.has(&inv).then_some(inv)
        }
        None => find_fp8_scale_key(loader, prefix),
    };
    if let Some(s_key) = s_key {
        let (w_info, w_raw) = loader.load_raw_bytes(&w_key)?;
        if w_info.dtype == "F8_E4M3" {
            let (s_shape, scales) = loader.load_f32(&s_key)?;
            let vals = match explicit_block {
                Some(blk) if w_info.shape.len() == 2 => dequant_fp8_block_generic(
                    &w_raw,
                    &scales,
                    w_info.shape[0],
                    w_info.shape[1],
                    blk,
                )?,
                _ => {
                    dequant_fp8_tensor_with_scale(&w_raw, &w_info.shape, &s_shape, &scales, &w_key)?
                }
            };
            return Ok((w_info.shape, vals));
        }
    }
    loader.load_f32(&w_key)
}

pub(crate) fn load_linear_or_fp8_f32(
    loader: &SafetensorsLoader,
    prefix: &str,
) -> Result<(Vec<usize>, Vec<f32>), HfError> {
    if loader_has_prequant(loader, prefix) {
        let m = load_prequant_matrix(loader, prefix, TensorDType::W4A16G128)?;
        let vals = dequantize_unpack_w4a16_g128(&m.qw, &m.sc, m.rows, m.cols)?;
        return Ok((vec![m.rows, m.cols], vals));
    }
    load_f32_or_fp8(loader, prefix, None)
}

/// Loads a 1D RMSNorm weight tensor as `Vec<f32>`, optionally applying the `+1.0` shift.
pub fn load_norm_f32(
    loader: &SafetensorsLoader,
    key: &str,
    shift_plus_one: bool,
) -> Result<Vec<f32>, HfError> {
    let (_, mut vals) = loader.load_f32(key)?;
    if shift_plus_one {
        for v in &mut vals {
            *v += 1.0f32;
        }
    }
    Ok(vals)
}

/// Loads a float tensor (`BF16`/`F16`/`F32`/`F8_E4M3`) — or transparently dequantizes a
/// pre-quantized linear projection when `<prefix>.weight` is absent — as packed FP16 LE bytes.
pub fn load_tensor_f16_bytes(
    loader: &SafetensorsLoader,
    key: &str,
) -> Result<(Vec<usize>, Vec<u8>), HfError> {
    if !loader.has(key) {
        if let Some(prefix) = key.strip_suffix(".weight") {
            let prequant_f32 = if loader_has_nvfp4(loader, prefix) {
                let m = load_nvfp4_matrix(loader, prefix)?;
                Some((
                    vec![m.rows, m.cols],
                    dequantize_unpack_nvfp4_g16(&m.qw, &m.sc, m.global_scale, m.rows, m.cols)?,
                ))
            } else if loader_has_prequant(loader, prefix) {
                let m = load_prequant_matrix(loader, prefix, TensorDType::W4A16G128)?;
                Some((
                    vec![m.rows, m.cols],
                    dequantize_unpack_w4a16_g128(&m.qw, &m.sc, m.rows, m.cols)?,
                ))
            } else {
                None
            };
            if let Some((sh, vals)) = prequant_f32 {
                return Ok((
                    sh,
                    cast_slice::<u16, u8>(&f32_slice_to_f16_bits(&vals)).to_vec(),
                ));
            }
        }
    }
    let (info, raw) = loader.load_raw_bytes(key)?;
    let numel = info.numel();
    let check_bytes = |elem_bytes: usize| -> Result<(), HfError> {
        if raw.len() != numel * elem_bytes {
            return Err(HfError::InvalidShape(format!(
                "{} byte length {} mismatch for {key} ({:?})",
                info.dtype,
                raw.len(),
                info.shape
            )));
        }
        Ok(())
    };
    let out = match info.dtype.as_str() {
        "F16" => {
            check_bytes(2)?;
            raw
        }
        "BF16" => {
            check_bytes(2)?;
            bf16_bytes_to_f16_bytes(&raw)?
        }
        "F32" => {
            check_bytes(4)?;
            par_map_to_f16_bytes(raw.as_chunks::<4>().0, |&b| f32::from_le_bytes(b))
        }
        "F8_E4M3" => {
            check_bytes(1)?;
            if let Some(pfx) = key
                .strip_suffix(".weight")
                .filter(|p| loader_has_mxfp8(loader, p))
            {
                let (_, raw_s) = loader.load_u8(&format!("{pfx}.weight_scale"))?;
                let vals = dequantize_mxfp8_e4m3_ue8m0(&raw, &raw_s, info.shape[0], info.shape[1])?;
                cast_slice::<u16, u8>(&f32_slice_to_f16_bits(&vals)).to_vec()
            } else if let Some(s_key) = key
                .strip_suffix(".weight")
                .and_then(|pfx| find_fp8_scale_key(loader, pfx))
            {
                let (s_shape, scales) = loader.load_f32(&s_key)?;
                let vals =
                    dequant_fp8_tensor_with_scale(&raw, &info.shape, &s_shape, &scales, key)?;
                cast_slice::<u16, u8>(&f32_slice_to_f16_bits(&vals)).to_vec()
            } else {
                let lut = fp8_e4m3fn_lut();
                par_map_to_f16_bytes(&raw, |&b| lut[usize::from(b)])
            }
        }
        other => {
            return Err(HfError::UnsupportedDtype(format!(
                "unsupported safetensors float dtype {other:?} for {key}"
            )));
        }
    };
    Ok((info.shape, out))
}

/// Loads a causal conv1d weight tensor `[C, 1, K]` (or `[C, K]`) transposed to tap-major `[K, C]` FP32.
pub fn load_conv1d_tap_major_f32(
    loader: &SafetensorsLoader,
    key: &str,
) -> Result<(usize, usize, Vec<f32>), HfError> {
    let (shape, vals) = loader.load_f32(key)?;
    let (channels, conv_k) = match shape.as_slice() {
        [c, 1, k] | [c, k] => (*c, *k),
        _ => {
            return Err(HfError::InvalidShape(format!(
                "expected conv1d [C, 1, K] or [C, K] for {key}, got {shape:?}"
            )));
        }
    };
    let mut out = vec![0.0f32; conv_k * channels];
    for c in 0..channels {
        for k in 0..conv_k {
            out[k * channels + c] = vals[c * conv_k + k];
        }
    }
    Ok((conv_k, channels, out))
}
