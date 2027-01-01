//! Dense linear projection loaders, row concatenation, and fused QKV / Q-Gate / Gate-Up packers.

use xedeek_core::quant::mxfp8::pack_mxfp8_g32_from_raw;
use xedeek_core::quant::nvfp4::interleave_nvfp4_gate_up;
use xedeek_core::quant::w4a16::W4A16G128Spec;
use xedeek_core::TensorDType;

use crate::load_tensor::{load_f32_or_fp8, load_tensor_f16_bytes, par_map_to_f16_bytes};
use crate::load_types::PackedLinear;
use crate::prequant::{
    deinterleave_nvfp4_q_gate, deinterleave_w4a16_q_gate, load_deinterleaved_fp8_q_gate_raw,
    load_fp8_per_channel_matrix, load_nvfp4_matrix, load_prequant_matrix,
    loader_has_fp8_per_channel, loader_has_mxfp8, loader_has_nvfp4, loader_has_prequant,
};
use crate::quant_ext::{
    interleave_w4a16_gate_up, quantize_pack_q8_g128, quantize_pack_q8_g128_bf16,
};
use crate::safetensors::SafetensorsLoader;
use crate::HfError;

pub(crate) fn load_linear_inner<F>(
    loader: &SafetensorsLoader,
    prefix: &str,
    fallback_dtype: TensorDType,
    allow_nvfp4: bool,
    allow_prequant: bool,
    has_fp8_scale: bool,
    load_fallback: F,
) -> Result<PackedLinear, HfError>
where
    F: FnOnce(&SafetensorsLoader, &str) -> Result<(Vec<usize>, Vec<f32>), HfError>,
{
    if allow_nvfp4 && loader_has_nvfp4(loader, prefix) {
        return Ok(PackedLinear::from_nvfp4(load_nvfp4_matrix(loader, prefix)?));
    }
    if allow_prequant && loader_has_prequant(loader, prefix) {
        return Ok(PackedLinear::from_w4(load_prequant_matrix(
            loader,
            prefix,
            TensorDType::W4A16G128,
        )?));
    }
    if loader_has_mxfp8(loader, prefix) {
        let (w_sh, w_raw) = loader.load_u8(&format!("{prefix}.weight"))?;
        let (_, s_raw) = loader.load_u8(&format!("{prefix}.weight_scale"))?;
        let (qw, sc) = pack_mxfp8_g32_from_raw(&w_raw, &s_raw, w_sh[0], w_sh[1])?;
        return Ok(PackedLinear::Mxfp8 {
            rows: w_sh[0],
            cols: w_sh[1],
            qw,
            sc,
        });
    }
    if allow_nvfp4 && loader_has_fp8_per_channel(loader, prefix) {
        return Ok(PackedLinear::from_fp8(load_fp8_per_channel_matrix(
            loader, prefix,
        )?));
    }
    let w_key = format!("{prefix}.weight");
    if fallback_dtype == TensorDType::F16 && !has_fp8_scale {
        let (shape, weights) = load_tensor_f16_bytes(loader, &w_key)?;
        let &[rows, cols] = shape.as_slice() else {
            return Err(HfError::InvalidShape(format!(
                "expected 2D linear weight for {w_key}, got {shape:?}"
            )));
        };
        return Ok(PackedLinear::F16 {
            rows,
            cols,
            weights,
        });
    }
    if !has_fp8_scale && loader.has(&w_key) {
        let (_, _, info) = loader.tensor_info(&w_key)?;
        if info.dtype == "BF16" && info.shape.len() == 2 && fallback_dtype == TensorDType::Q8_0 {
            let (raw_info, raw_bf16) = loader.load_raw_bytes(&w_key)?;
            let (rows, cols) = (raw_info.shape[0], raw_info.shape[1]);
            let (qw, sc) = quantize_pack_q8_g128_bf16(&raw_bf16, rows, cols)?;
            return Ok(PackedLinear::Q8 { rows, cols, qw, sc });
        }
    }
    let (shape, w_f32) = load_fallback(loader, prefix)?;
    if shape.len() != 2 {
        return Err(HfError::InvalidShape(format!(
            "expected 2D linear weight for {prefix}.weight, got {shape:?}"
        )));
    }
    pack_f32_linear(&w_f32, shape[0], shape[1], fallback_dtype)
}

pub(crate) fn load_linear_with_fallback<F>(
    loader: &SafetensorsLoader,
    prefix: &str,
    fallback_dtype: TensorDType,
    check_fp8_scale_inv: bool,
    load_fallback: F,
) -> Result<PackedLinear, HfError>
where
    F: FnOnce(&SafetensorsLoader, &str) -> Result<(Vec<usize>, Vec<f32>), HfError>,
{
    let has_scale_inv = check_fp8_scale_inv && loader.has(&format!("{prefix}.weight_scale_inv"));
    load_linear_inner(
        loader,
        prefix,
        fallback_dtype,
        true,
        true,
        has_scale_inv,
        load_fallback,
    )
}

/// Loads one linear projection from `loader` at `prefix`, returning a typed [`PackedLinear`].
pub fn load_linear(
    loader: &SafetensorsLoader,
    prefix: &str,
    fallback_dtype: TensorDType,
    fp8_block: (usize, usize),
) -> Result<PackedLinear, HfError> {
    load_linear_with_fallback(loader, prefix, fallback_dtype, true, |l, p| {
        load_f32_or_fp8(l, p, Some(fp8_block))
    })
}

/// Packs a row-major FP32 matrix into `F16` or `Q8_0`.
pub fn pack_f32_linear(
    w_f32: &[f32],
    rows: usize,
    cols: usize,
    dtype: TensorDType,
) -> Result<PackedLinear, HfError> {
    match dtype {
        TensorDType::F16 => {
            if rows == 0 || cols == 0 || rows.checked_mul(cols) != Some(w_f32.len()) {
                return Err(HfError::InvalidShape(format!(
                    "invalid FP16 matrix [{rows}, {cols}] for {} elements",
                    w_f32.len()
                )));
            }
            Ok(PackedLinear::F16 {
                rows,
                cols,
                weights: par_map_to_f16_bytes(w_f32, |&v| v),
            })
        }
        TensorDType::Q8_0 => {
            let (qw, sc) = quantize_pack_q8_g128(w_f32, rows, cols)?;
            Ok(PackedLinear::Q8 { rows, cols, qw, sc })
        }
        other => Err(HfError::UnsupportedDtype(format!(
            "unsupported dense linear target dtype {other:?} (online lossy W4/W3 quantization is not supported)"
        ))),
    }
}

/// Loads and fuses three projections (`q_prefix`, `k_prefix`, `v_prefix`) along output rows.
pub fn load_fused_qkv(
    loader: &SafetensorsLoader,
    q_prefix: &str,
    k_prefix: &str,
    v_prefix: &str,
    fallback_dtype: TensorDType,
    fp8_block: (usize, usize),
) -> Result<PackedLinear, HfError> {
    let (q, (k, v)) = rayon::join(
        || load_linear(loader, q_prefix, fallback_dtype, fp8_block),
        || {
            rayon::join(
                || load_linear(loader, k_prefix, fallback_dtype, fp8_block),
                || load_linear(loader, v_prefix, fallback_dtype, fp8_block),
            )
        },
    );
    concat_packed_linears(&[q?, k?, v?])
}

fn validate_concat_parts(parts: &[PackedLinear]) -> Result<(&PackedLinear, usize), HfError> {
    let first = parts.first().ok_or_else(|| {
        HfError::InvalidShape("concat_packed_linears requires at least one matrix".into())
    })?;
    let (dtype, cols) = (first.dtype(), first.cols());
    for p in parts {
        if p.dtype() != dtype {
            return Err(HfError::InvalidInput(format!(
                "mixed dtypes in concat_packed_linears: {dtype:?} vs {:?}",
                p.dtype()
            )));
        }
        if p.cols() != cols {
            return Err(HfError::InvalidShape(format!(
                "concat_packed_linears column mismatch: expected {cols}, got {}",
                p.cols()
            )));
        }
        if dtype != TensorDType::F16 && !p.rows().is_multiple_of(W4A16G128Spec::TILE_N) {
            return Err(HfError::InvalidShape(format!(
                "concat_packed_linears row count {} must be a multiple of {}",
                p.rows(),
                W4A16G128Spec::TILE_N
            )));
        }
    }
    Ok((first, parts.iter().map(PackedLinear::rows).sum()))
}

/// Concatenates matrices along output rows without repacking individual tiles.
pub fn concat_packed_linears(parts: &[PackedLinear]) -> Result<PackedLinear, HfError> {
    let (first, rows) = validate_concat_parts(parts)?;
    let (dtype, cols) = (first.dtype(), first.cols());
    match first {
        PackedLinear::F16 { .. } => {
            let mut weights = Vec::with_capacity(rows * cols * 2);
            for p in parts {
                weights.extend_from_slice(p.qweight_bytes());
            }
            Ok(PackedLinear::F16 {
                rows,
                cols,
                weights,
            })
        }
        PackedLinear::W4a16 { .. }
        | PackedLinear::W4a16G32Asym { .. }
        | PackedLinear::Q8 { .. } => {
            let (mut qw, mut sc) = (Vec::new(), Vec::new());
            for p in parts {
                if let PackedLinear::W4a16 { qw: q, sc: s, .. }
                | PackedLinear::W4a16G32Asym { qw: q, sc: s, .. }
                | PackedLinear::Q8 { qw: q, sc: s, .. } = p
                {
                    qw.extend_from_slice(q);
                    sc.extend_from_slice(s);
                }
            }
            Ok(match dtype {
                TensorDType::Q8_0 => PackedLinear::Q8 { rows, cols, qw, sc },
                TensorDType::W4A16G32Asym => PackedLinear::W4a16G32Asym { rows, cols, qw, sc },
                _ => PackedLinear::W4a16 { rows, cols, qw, sc },
            })
        }
        PackedLinear::Mxfp8 { .. }
        | PackedLinear::Q6k { .. }
        | PackedLinear::Q5k { .. }
        | PackedLinear::LowBit { .. } => {
            let (mut qw, mut sc) = (Vec::new(), Vec::new());
            for p in parts {
                if let PackedLinear::Mxfp8 { qw: q, sc: s, .. }
                | PackedLinear::Q6k { qw: q, sc: s, .. }
                | PackedLinear::Q5k { qw: q, sc: s, .. }
                | PackedLinear::LowBit { qw: q, sc: s, .. } = p
                {
                    qw.extend_from_slice(q);
                    sc.extend_from_slice(s);
                }
            }
            Ok(match dtype {
                TensorDType::Mxfp8G32 => PackedLinear::Mxfp8 { rows, cols, qw, sc },
                TensorDType::Q6K => PackedLinear::Q6k { rows, cols, qw, sc },
                TensorDType::Q5K => PackedLinear::Q5k { rows, cols, qw, sc },
                other => PackedLinear::LowBit {
                    dtype: other,
                    rows,
                    cols,
                    qw,
                    sc,
                },
            })
        }
        PackedLinear::Fp8E4M3 { .. } => {
            let (mut qw, mut sc) = (Vec::new(), Vec::new());
            for p in parts {
                if let PackedLinear::Fp8E4M3 { qw: q, sc: s, .. } = p {
                    qw.extend_from_slice(q);
                    sc.extend_from_slice(s);
                }
            }
            Ok(PackedLinear::Fp8E4M3 { rows, cols, qw, sc })
        }
        PackedLinear::Nvfp4 { .. } => {
            let (mut qw, mut sc, mut global_scales) =
                (Vec::new(), Vec::new(), Vec::with_capacity(parts.len()));
            for p in parts {
                if let PackedLinear::Nvfp4 { qw: q, sc: s, .. } = p {
                    qw.extend_from_slice(q);
                    sc.extend_from_slice(s);
                    global_scales.push(p.global_scale());
                }
            }
            Ok(PackedLinear::Nvfp4 {
                rows,
                cols,
                qw,
                sc,
                global_scales,
            })
        }
    }
}

/// Loads `self_attn.q_proj` (`[n_heads, 2, head_dim, hidden]`) and de-interleaves it into
/// `(Q [n_heads * head_dim, hidden], AttnOutGate [n_heads * head_dim, hidden])`.
pub fn load_deinterleaved_q_gate(
    loader: &SafetensorsLoader,
    q_prefix: &str,
    n_heads: usize,
    head_dim: usize,
    fallback_dtype: TensorDType,
    fp8_block: (usize, usize),
) -> Result<(PackedLinear, PackedLinear), HfError> {
    load_deinterleaved_q_gate_inner(
        loader,
        q_prefix,
        n_heads,
        head_dim,
        None,
        fallback_dtype,
        fallback_dtype,
        Some(fp8_block),
    )
}

fn load_deinterleaved_fp8_q_gate(
    loader: &SafetensorsLoader,
    prefix: &str,
    n_heads: usize,
    head_dim: usize,
    expected_hidden: Option<usize>,
    is_mxfp8: bool,
) -> Result<(PackedLinear, PackedLinear), HfError> {
    let (q, g) = load_deinterleaved_fp8_q_gate_raw(
        loader,
        prefix,
        n_heads,
        head_dim,
        expected_hidden,
        is_mxfp8,
    )?;
    Ok((
        PackedLinear::from_fp8_kind(q),
        PackedLinear::from_fp8_kind(g),
    ))
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal Safetensors Q/Gate de-interleaver supporting distinct Q and Gate target dtypes"
)]
pub(crate) fn load_deinterleaved_q_gate_inner(
    loader: &SafetensorsLoader,
    q_prefix: &str,
    n_heads: usize,
    head_dim: usize,
    expected_hidden: Option<usize>,
    target_q: TensorDType,
    target_gate: TensorDType,
    explicit_fp8_block: Option<(usize, usize)>,
) -> Result<(PackedLinear, PackedLinear), HfError> {
    let prefix = q_prefix.strip_suffix(".weight").unwrap_or(q_prefix);
    if loader_has_nvfp4(loader, prefix) {
        let nv = load_nvfp4_matrix(loader, prefix)?;
        if let Some(exp_h) = expected_hidden.filter(|&h| h != nv.cols) {
            return Err(HfError::InvalidShape(format!(
                "q_proj {prefix} cols {} != expected hidden {exp_h}",
                nv.cols
            )));
        }
        let (q, g) = deinterleave_nvfp4_q_gate(&nv, n_heads, head_dim)?;
        return Ok((PackedLinear::from_nvfp4(q), PackedLinear::from_nvfp4(g)));
    }
    if loader_has_prequant(loader, prefix) {
        let m = load_prequant_matrix(loader, prefix, TensorDType::W4A16G128)?;
        if let Some(exp_h) = expected_hidden.filter(|&h| h != m.cols) {
            return Err(HfError::InvalidShape(format!(
                "q_proj {prefix} cols {} != expected hidden {exp_h}",
                m.cols
            )));
        }
        let (q, g) = deinterleave_w4a16_q_gate(&m, n_heads, head_dim)?;
        return Ok((PackedLinear::from_w4(q), PackedLinear::from_w4(g)));
    }
    if loader_has_mxfp8(loader, prefix) {
        return load_deinterleaved_fp8_q_gate(
            loader,
            prefix,
            n_heads,
            head_dim,
            expected_hidden,
            true,
        );
    }
    if loader_has_fp8_per_channel(loader, prefix) {
        return load_deinterleaved_fp8_q_gate(
            loader,
            prefix,
            n_heads,
            head_dim,
            expected_hidden,
            false,
        );
    }
    let (eff_q, eff_gate) = (target_q, target_gate);
    let (shape, q_f32) = load_f32_or_fp8(loader, prefix, explicit_fp8_block)?;
    let q_dim = n_heads * head_dim;
    if shape.len() != 2 || shape[0] != 2 * q_dim || expected_hidden.is_some_and(|h| shape[1] != h) {
        return Err(HfError::InvalidShape(format!(
            "q_proj {prefix} shape {shape:?} expected [{}, {:?}]",
            2 * q_dim,
            expected_hidden
        )));
    }
    let (hidden, head_elems) = (shape[1], head_dim * shape[1]);
    let (mut w_q, mut w_g) = (
        Vec::with_capacity(q_dim * hidden),
        Vec::with_capacity(q_dim * hidden),
    );
    for h in 0..n_heads {
        let base = h * 2 * head_elems;
        w_q.extend_from_slice(&q_f32[base..base + head_elems]);
        w_g.extend_from_slice(&q_f32[base + head_elems..base + 2 * head_elems]);
    }
    let (qp, gp) = rayon::join(
        || pack_f32_linear(&w_q, q_dim, hidden, eff_q),
        || pack_f32_linear(&w_g, q_dim, hidden, eff_gate),
    );
    Ok((qp?, gp?))
}

/// W4 and NVFP4 kernels read interleaved gate/up tiles. Q8 and FP16 kernels
/// take separate pointers into consecutive gate and up planes.
pub fn load_fused_gate_up(
    loader: &SafetensorsLoader,
    gate_prefix: &str,
    up_prefix: &str,
    fallback_dtype: TensorDType,
    fp8_block: (usize, usize),
) -> Result<PackedLinear, HfError> {
    let load = |prefix| load_linear(loader, prefix, fallback_dtype, fp8_block);
    let (gate, up) = rayon::join(|| load(gate_prefix), || load(up_prefix));
    let (gate, up) = (gate?, up?);
    let (inter, cols) = (gate.rows(), gate.cols());
    if (inter, cols) != (up.rows(), up.cols()) {
        return Err(HfError::InvalidShape(format!(
            "gate ({inter},{cols}) != up ({},{})",
            up.rows(),
            up.cols()
        )));
    }
    let rows = 2 * inter;
    match (&gate, &up) {
        (PackedLinear::W4a16 { qw: g, sc: gs, .. }, PackedLinear::W4a16 { qw: u, sc: us, .. }) => {
            let (qw, sc) = interleave_w4a16_gate_up(g, gs, u, us, inter, cols)?;
            Ok(PackedLinear::W4a16 { rows, cols, qw, sc })
        }
        (PackedLinear::Nvfp4 { qw: g, sc: gs, .. }, PackedLinear::Nvfp4 { qw: u, sc: us, .. }) => {
            let (qw, sc) = interleave_nvfp4_gate_up(g, gs, u, us, inter, cols)?;
            Ok(PackedLinear::Nvfp4 {
                rows,
                cols,
                qw,
                sc,
                global_scales: vec![gate.global_scale(), up.global_scale()],
            })
        }
        _ => concat_packed_linears(&[gate, up]),
    }
}
