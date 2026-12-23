//! Milestone-2 GGUF weight loaders for `Qwen38Dense` (`qwen35`/`qwen3next` hybrid GDN + Full-Attn)
//! and `MlaMoe` (`deepseek2`/`glm4moelite` Multi-head Latent Attention).

use rayon::prelude::*;
use xedeek_core::TensorDType;

use super::config::GgufArchMeta;
use super::dequant::dequantize_ggml_rows_to_f32;
use super::resolve::{resolve_gguf_tensor_slice, split_layer_key, stream_resolved_slice};
use super::GgufLoader;
use crate::load::{
    concat_packed_linears, pack_f32_linear, pack_w_uk_t_q8_g64, quantize_q8_g64_block,
    MlaKvBProjPacked, PackedLinear,
};
use crate::HfError;

/// Streams per-head `[n_heads, 2, head_dim, hidden]` GGUF `attn_q.weight` directly into
/// `(Q [n_heads * head_dim, hidden], AttnOutGate [n_heads * head_dim, hidden])` at
/// `(target_q, target_gate)` without intermediate double-quantization.
#[allow(
    clippy::too_many_arguments,
    reason = "Internal GGUF per-head Q/Gate splitter matching CheckpointSource::load_deinterleaved_q_gate"
)]
pub fn load_gguf_deinterleaved_q_gate(
    gguf: &GgufLoader,
    meta: &GgufArchMeta,
    name: &str,
    n_heads: usize,
    head_dim: usize,
    hidden: usize,
    target_q: TensorDType,
    target_gate: TensorDType,
) -> Result<(PackedLinear, PackedLinear), HfError> {
    let (gname, base_off, rows, _) = resolve_gguf_tensor_slice(gguf, meta, name)?
        .ok_or_else(|| HfError::MissingAsset(format!("missing GGUF Q+Gate tensor for `{name}`")))?;
    let info = gguf.tensor_info(&gname)?;
    let expected_rows = 2usize
        .checked_mul(n_heads)
        .and_then(|v| v.checked_mul(head_dim))
        .ok_or_else(|| HfError::InvalidShape(format!("Q+Gate row count overflow for `{gname}`")))?;
    if n_heads == 0
        || head_dim == 0
        || !head_dim.is_multiple_of(16)
        || rows != expected_rows
        || info.cols != hidden
    {
        return Err(HfError::InvalidShape(format!(
            "GGUF Q+Gate `{gname}` shape [{rows}, {}] incompatible with n_heads={n_heads}, head_dim={head_dim}, hidden={hidden}",
            info.cols
        )));
    }

    let head_pairs: Vec<(PackedLinear, PackedLinear)> = (0..n_heads)
        .into_par_iter()
        .map(|h| {
            let q_off = base_off + h * 2 * head_dim;
            let g_off = q_off + head_dim;
            let q_h = stream_resolved_slice(
                gguf, meta, &gname, q_off, head_dim, head_dim, None, true, target_q,
            )?;
            let g_h = stream_resolved_slice(
                gguf,
                meta,
                &gname,
                g_off,
                head_dim,
                head_dim,
                None,
                false,
                target_gate,
            )?;
            Ok((q_h, g_h))
        })
        .collect::<Result<Vec<_>, HfError>>()?;

    let mut q_parts = Vec::with_capacity(n_heads);
    let mut g_parts = Vec::with_capacity(n_heads);
    for (q_h, g_h) in head_pairs {
        q_parts.push(q_h);
        g_parts.push(g_h);
    }
    Ok((
        concat_packed_linears(&q_parts)?,
        concat_packed_linears(&g_parts)?,
    ))
}

/// Loads GGUF `blk.{l}.ssm_conv1d.weight` into tap-major `[conv_k, qkv_dim]` FP32 order.
///
/// Transposes `[qkv_dim, conv_k] -> [conv_k, qkv_dim]` when GGML `dims == [conv_k, qkv_dim]`
/// (`ne0 = conv_k` contiguous), and preserves memory order when `dims == [qkv_dim, conv_k]`
/// (`ne0 = qkv_dim` already tap-major).
pub fn load_gguf_conv1d_tap_major_f32(
    gguf: &GgufLoader,
    meta: &GgufArchMeta,
    name: &str,
    qkv_dim: usize,
    conv_k: usize,
) -> Result<Vec<f32>, HfError> {
    let (gname, row_off, rows, _) = resolve_gguf_tensor_slice(gguf, meta, name)?
        .ok_or_else(|| HfError::MissingAsset(format!("missing GGUF conv1d tensor for `{name}`")))?;
    let info = gguf.tensor_info(&gname)?;
    if qkv_dim == 0 || conv_k == 0 || row_off != 0 || rows != info.total_rows {
        return Err(HfError::InvalidShape(format!(
            "invalid GGUF conv1d slice for `{gname}` (qkv_dim={qkv_dim}, conv_k={conv_k})"
        )));
    }
    let (k_u64, c_u64) = (conv_k as u64, qkv_dim as u64);
    let needs_transpose = if info.dims.as_slice() == [k_u64, c_u64]
        || info.dims.as_slice() == [k_u64, 1, c_u64]
    {
        true
    } else if info.dims.as_slice() == [c_u64, k_u64] || info.dims.as_slice() == [c_u64, 1, k_u64] {
        false
    } else {
        return Err(HfError::InvalidShape(format!(
            "GGUF conv1d `{gname}` dims {:?} expected [{conv_k}, {qkv_dim}] or [{qkv_dim}, {conv_k}]",
            info.dims
        )));
    };

    let raw = gguf.read_tensor_bytes(&gname)?;
    let vals =
        dequantize_ggml_rows_to_f32(info.ggml_type, &raw, info.total_rows, info.cols, &gname)?;
    let mut tap_major = if needs_transpose {
        let mut out = vec![0.0f32; conv_k * qkv_dim];
        for c in 0..qkv_dim {
            for k in 0..conv_k {
                out[k * qkv_dim + c] = vals[c * conv_k + k];
            }
        }
        out
    } else {
        vals
    };

    if let Some(untile) = meta.gdn_v_untile() {
        let is_gdn =
            split_layer_key(&gname).is_none_or(|(l, _)| meta.config.is_gdn_layer(l as u32));
        if is_gdn {
            for tap in tap_major.chunks_exact_mut(qkv_dim) {
                let untiled = untile.untile_v_blocks(tap, untile.qk_rows(), untile.head_dim)?;
                tap.copy_from_slice(&untiled);
            }
        }
    }
    Ok(tap_major)
}

/// Loads GGUF `blk.{l}.ssm_a` (stored in GGUF as pre-negated `-exp(A_log) < 0.0`), untiles V-heads
/// when `gdn_num_v_heads > gdn_num_k_heads`, and inverts back to `A_log = ln(-ssm_a)` so ESIMD GDN
/// kernels (`-esimd::exp(a_log[vh])`) match HF exactly.
pub fn load_gguf_gdn_a_log_f32(
    gguf: &GgufLoader,
    meta: &GgufArchMeta,
    name: &str,
    n_v_heads: usize,
) -> Result<Vec<f32>, HfError> {
    let (gname, row_off, rows, _) =
        resolve_gguf_tensor_slice(gguf, meta, name)?.ok_or_else(|| {
            HfError::MissingAsset(format!("missing GGUF GDN `ssm_a` tensor for `{name}`"))
        })?;
    let info = gguf.tensor_info(&gname)?;
    if n_v_heads == 0
        || row_off != 0
        || rows != 1
        || info.dims.as_slice() != [n_v_heads as u64]
        || info.cols != n_v_heads
    {
        return Err(HfError::InvalidShape(format!(
            "GGUF `{gname}` dims {:?} expected 1D [{n_v_heads}]",
            info.dims
        )));
    }
    let raw = gguf.read_tensor_bytes(&gname)?;
    let mut ssm_a = dequantize_ggml_rows_to_f32(info.ggml_type, &raw, 1, n_v_heads, &gname)?;
    if let Some(untile) = meta.gdn_v_untile() {
        let is_gdn =
            split_layer_key(&gname).is_none_or(|(l, _)| meta.config.is_gdn_layer(l as u32));
        if is_gdn {
            ssm_a = untile.untile_v_blocks(&ssm_a, 0, 1)?;
        }
    }
    let mut a_log = Vec::with_capacity(n_v_heads);
    for (vh, &val) in ssm_a.iter().enumerate() {
        if !val.is_finite() || val >= 0.0 {
            return Err(HfError::InvalidInput(format!(
                "GGUF `{gname}[{vh}]` = {val} must be finite and strictly negative (-exp(A_log) < 0)"
            )));
        }
        let inv = (-val).ln();
        if !inv.is_finite() {
            return Err(HfError::InvalidInput(format!(
                "GGUF `{gname}[{vh}]` = {val} produced non-finite ln(-ssm_a) = {inv}"
            )));
        }
        a_log.push(inv);
    }
    Ok(a_log)
}

enum MlaKvBSource {
    Split { kb: String, vb: String },
    Fused(String),
}

fn resolve_mla_kv_b_layer_names(
    gguf: &GgufLoader,
    key_prefix: &str,
) -> Result<MlaKvBSource, HfError> {
    if let Some((l, _)) = split_layer_key(key_prefix) {
        let kb = format!("blk.{l}.attn_k_b.weight");
        let vb = format!("blk.{l}.attn_v_b.weight");
        let kvb = format!("blk.{l}.attn_kv_b.weight");
        let has_kb = gguf.has_tensor(&kb);
        let has_vb = gguf.has_tensor(&vb);
        if has_kb && has_vb {
            return Ok(MlaKvBSource::Split { kb, vb });
        }
        if has_kb != has_vb {
            return Err(HfError::MissingAsset(format!(
                "incomplete split MLA KV-B in layer {l}: `{kb}`={has_kb}, `{vb}`={has_vb}"
            )));
        }
        if gguf.has_tensor(&kvb) {
            return Ok(MlaKvBSource::Fused(kvb));
        }
        return Err(HfError::MissingAsset(format!(
            "missing GGUF MLA `{kb}`+`{vb}` or `{kvb}` for `{key_prefix}`"
        )));
    }

    let clean = key_prefix.strip_suffix(".weight").unwrap_or(key_prefix);
    let direct = format!("{clean}.weight");
    if gguf.has_tensor(&direct) {
        return Ok(MlaKvBSource::Fused(direct));
    }
    if gguf.has_tensor(key_prefix) {
        return Ok(MlaKvBSource::Fused(key_prefix.to_owned()));
    }
    Err(HfError::MissingAsset(format!(
        "missing GGUF MLA KV-B tensor for `{key_prefix}`"
    )))
}

/// Validates GGUF MLA `kv_b_proj` (`attn_k_b` + `attn_v_b`, or fused `attn_kv_b`) and returns
/// [`TensorDType::Q8_0`] (required by `launch_mla_expand_v_impl<true>`).
pub fn probe_gguf_mla_kv_b_dtype(
    gguf: &GgufLoader,
    key_prefix: &str,
) -> Result<TensorDType, HfError> {
    match resolve_mla_kv_b_layer_names(gguf, key_prefix)? {
        MlaKvBSource::Split { kb, vb } => {
            for name in [kb, vb] {
                let dt = gguf.tensor_info(&name)?.ggml_type;
                if !dt.is_supported_m1() {
                    return Err(HfError::UnsupportedGgmlType {
                        tensor: name,
                        ggml_type: dt.name().to_owned(),
                    });
                }
            }
        }
        MlaKvBSource::Fused(kvb) => {
            let dt = gguf.tensor_info(&kvb)?.ggml_type;
            if !dt.is_supported_m1() {
                return Err(HfError::UnsupportedGgmlType {
                    tensor: kvb,
                    ggml_type: dt.name().to_owned(),
                });
            }
        }
    }
    Ok(TensorDType::Q8_0)
}

/// Quantizes an already-transposed `W_uk^T` FP32 tensor of shape `[n_heads, kv_lora_rank, d_nope]`
/// directly into `Q8_0_G64` `(w_uk_t_q8, w_uk_t_sc)` without any `Q8_G128` round-trip.
fn pack_w_uk_t_direct_q8_g64(
    w_uk_t_f32: &[f32],
    n_heads: usize,
    kv_lora_rank: usize,
    d_nope: usize,
) -> Result<(Vec<i8>, Vec<u16>), HfError> {
    let total_rows = n_heads
        .checked_mul(kv_lora_rank)
        .ok_or_else(|| HfError::InvalidShape("W_uk_T row count overflow".into()))?;
    let expected = total_rows
        .checked_mul(d_nope)
        .ok_or_else(|| HfError::InvalidShape("W_uk_T element count overflow".into()))?;
    if n_heads == 0
        || kv_lora_rank == 0
        || d_nope == 0
        || !d_nope.is_multiple_of(64)
        || w_uk_t_f32.len() != expected
    {
        return Err(HfError::InvalidShape(format!(
            "pack_w_uk_t_direct_q8_g64 shape mismatch: len={}, expected={expected}, d_nope={d_nope}",
            w_uk_t_f32.len()
        )));
    }
    let num_g = d_nope / 64;
    let mut out_q8 = vec![0i8; expected];
    let mut out_sc = vec![0u16; total_rows * num_g];
    out_q8
        .par_chunks_mut(d_nope)
        .zip(out_sc.par_chunks_mut(num_g))
        .zip(w_uk_t_f32.par_chunks(d_nope))
        .for_each(|((row_q8, row_sc), src_row)| {
            for g in 0..num_g {
                let src_g: &[f32; 64] = src_row[g * 64..(g + 1) * 64]
                    .try_into()
                    .expect("64-element slice");
                let dst_g: &mut [i8; 64] = (&mut row_q8[g * 64..(g + 1) * 64])
                    .try_into()
                    .expect("64-element slice");
                row_sc[g] = quantize_q8_g64_block(src_g, dst_g);
            }
        });
    Ok((out_q8, out_sc))
}

fn dequant_full_gguf_f32(gguf: &GgufLoader, name: &str) -> Result<Vec<f32>, HfError> {
    let info = gguf.tensor_info(name)?;
    if !info.ggml_type.is_supported_m1() {
        return Err(HfError::UnsupportedGgmlType {
            tensor: name.to_owned(),
            ggml_type: info.ggml_type.name().to_owned(),
        });
    }
    let raw = gguf.read_tensor_bytes(name)?;
    dequantize_ggml_rows_to_f32(info.ggml_type, &raw, info.total_rows, info.cols, name)
}

/// Loads GGUF MLA `kv_b_proj` from either pre-split `blk.{l}.attn_k_b.weight` + `attn_v_b.weight`
/// (self-identifying orientation against `kv_lora_rank == 512` and quantizing `W_uk^T` directly to
/// `Q8_0_G64` with zero intermediate `Q8_G128` round-trip) or fused `blk.{l}.attn_kv_b.weight`,
/// packing `kv_b` as `PackedLinear::Q8`.
pub fn load_gguf_mla_kv_b_proj(
    gguf: &GgufLoader,
    key_prefix: &str,
    n_heads: usize,
    d_nope: usize,
    d_v: usize,
    kv_lora_rank: usize,
) -> Result<MlaKvBProjPacked, HfError> {
    if n_heads == 0
        || d_nope == 0
        || !d_nope.is_multiple_of(64)
        || d_v == 0
        || !d_v.is_multiple_of(16)
        || kv_lora_rank == 0
        || !kv_lora_rank.is_multiple_of(128)
    {
        return Err(HfError::InvalidShape(format!(
            "invalid MLA kv_b_proj dimensions (n_heads={n_heads}, d_nope={d_nope}, d_v={d_v}, kv_lora_rank={kv_lora_rank})"
        )));
    }
    let head_rows = d_nope + d_v;
    let total_kvb_rows = n_heads * head_rows;

    match resolve_mla_kv_b_layer_names(gguf, key_prefix)? {
        MlaKvBSource::Split {
            kb: kb_name,
            vb: vb_name,
        } => {
            let (h_u64, nope_u64, v_u64, lora_u64) = (
                n_heads as u64,
                d_nope as u64,
                d_v as u64,
                kv_lora_rank as u64,
            );
            let kb_dims = gguf.tensor_info(&kb_name)?.dims.clone();
            let vb_dims = gguf.tensor_info(&vb_name)?.dims.clone();

            let kb_is_transposed = if kb_dims.as_slice() == [nope_u64, lora_u64, h_u64] {
                true
            } else if kb_dims.as_slice() == [lora_u64, nope_u64, h_u64] {
                false
            } else {
                return Err(HfError::InvalidShape(format!(
                    "GGUF `{kb_name}` dims {kb_dims:?} expected [{d_nope}, {kv_lora_rank}, {n_heads}] or [{kv_lora_rank}, {d_nope}, {n_heads}]"
                )));
            };

            let vb_is_direct = if vb_dims.as_slice() == [lora_u64, v_u64, h_u64] {
                true
            } else if vb_dims.as_slice() == [v_u64, lora_u64, h_u64] {
                false
            } else {
                return Err(HfError::InvalidShape(format!(
                    "GGUF `{vb_name}` dims {vb_dims:?} expected [{kv_lora_rank}, {d_v}, {n_heads}] or [{d_v}, {kv_lora_rank}, {n_heads}]"
                )));
            };

            let (kb_res, vb_res) = rayon::join(
                || dequant_full_gguf_f32(gguf, &kb_name),
                || dequant_full_gguf_f32(gguf, &vb_name),
            );
            let (kb_f32, vb_f32) = (kb_res?, vb_res?);

            let mut w_kv_b_f32 = vec![0.0f32; total_kvb_rows * kv_lora_rank];
            let direct_w_uk_t = if kb_is_transposed {
                for h in 0..n_heads {
                    let src_h = &kb_f32[h * kv_lora_rank * d_nope..(h + 1) * kv_lora_rank * d_nope];
                    let dst_base = h * head_rows * kv_lora_rank;
                    for r in 0..kv_lora_rank {
                        let src_r = &src_h[r * d_nope..(r + 1) * d_nope];
                        for (d, &val) in src_r.iter().enumerate() {
                            w_kv_b_f32[dst_base + d * kv_lora_rank + r] = val;
                        }
                    }
                }
                Some(pack_w_uk_t_direct_q8_g64(
                    &kb_f32,
                    n_heads,
                    kv_lora_rank,
                    d_nope,
                )?)
            } else {
                let per_h = d_nope * kv_lora_rank;
                for h in 0..n_heads {
                    let dst_off = h * head_rows * kv_lora_rank;
                    w_kv_b_f32[dst_off..dst_off + per_h]
                        .copy_from_slice(&kb_f32[h * per_h..(h + 1) * per_h]);
                }
                None
            };

            if vb_is_direct {
                let per_h = d_v * kv_lora_rank;
                for h in 0..n_heads {
                    let dst_off = (h * head_rows + d_nope) * kv_lora_rank;
                    w_kv_b_f32[dst_off..dst_off + per_h]
                        .copy_from_slice(&vb_f32[h * per_h..(h + 1) * per_h]);
                }
            } else {
                for h in 0..n_heads {
                    let src_h = &vb_f32[h * kv_lora_rank * d_v..(h + 1) * kv_lora_rank * d_v];
                    let dst_base = (h * head_rows + d_nope) * kv_lora_rank;
                    for r in 0..kv_lora_rank {
                        let src_r = &src_h[r * d_v..(r + 1) * d_v];
                        for (vd, &val) in src_r.iter().enumerate() {
                            w_kv_b_f32[dst_base + vd * kv_lora_rank + r] = val;
                        }
                    }
                }
            }

            let (w_uk_t_q8, w_uk_t_sc) = match direct_w_uk_t {
                Some(pair) => pair,
                None => pack_w_uk_t_q8_g64(&w_kv_b_f32, n_heads, d_nope, d_v, kv_lora_rank)?,
            };
            let kv_b =
                pack_f32_linear(&w_kv_b_f32, total_kvb_rows, kv_lora_rank, TensorDType::Q8_0)?;
            Ok(MlaKvBProjPacked {
                kv_b,
                w_uk_t_q8,
                w_uk_t_sc,
            })
        }
        MlaKvBSource::Fused(kvb_name) => {
            let info = gguf.tensor_info(&kvb_name)?;
            let valid_2d = info.dims.as_slice() == [kv_lora_rank as u64, total_kvb_rows as u64];
            let valid_3d =
                info.dims.as_slice() == [kv_lora_rank as u64, head_rows as u64, n_heads as u64];
            if (!valid_2d && !valid_3d)
                || info.cols != kv_lora_rank
                || info.total_rows != total_kvb_rows
            {
                return Err(HfError::InvalidShape(format!(
                    "GGUF `{kvb_name}` dims {:?} expected [{kv_lora_rank}, {total_kvb_rows}] or [{kv_lora_rank}, {head_rows}, {n_heads}]",
                    info.dims
                )));
            }
            let w_kv_b_f32 = dequant_full_gguf_f32(gguf, &kvb_name)?;
            let (w_uk_res, kv_b_res) = rayon::join(
                || pack_w_uk_t_q8_g64(&w_kv_b_f32, n_heads, d_nope, d_v, kv_lora_rank),
                || pack_f32_linear(&w_kv_b_f32, total_kvb_rows, kv_lora_rank, TensorDType::Q8_0),
            );
            let (w_uk_t_q8, w_uk_t_sc) = w_uk_res?;
            Ok(MlaKvBProjPacked {
                kv_b: kv_b_res?,
                w_uk_t_q8,
                w_uk_t_sc,
            })
        }
    }
}
