//! Streaming zero-dequant `MXFP4_G32` expert loader and `K`-padded `Q8_0` linear loader
//! for OpenAI `gpt-oss` checkpoints (`openai/gpt-oss-20b`, `openai/gpt-oss-120b`).

use bytemuck::cast_slice;
use rayon::prelude::*;
use xedeek_core::quant::f32_to_f16_bits;
use xedeek_core::quant::mxfp4::{
    pack_mxfp4_from_hf_blocks, pack_mxfp4_gate_up_from_hf_blocks, Mxfp4G32Spec,
};
use xedeek_core::quant::q8::{quantize_pack_q8_g128, Q8G128Spec};

use crate::load::PackedLinear;
use crate::safetensors::SafetensorsLoader;
use crate::HfError;

/// Packed `MXFP4_G32` MoE expert weights and optional FP16 biases for one `gpt-oss` layer.
#[derive(Debug, Clone)]
pub struct PackedMxfp4Experts {
    /// Concatenated tiled `gate_up` `u32` weights across all `num_experts`.
    pub gu_qw: Vec<u32>,
    /// Concatenated tiled `gate_up` `UE8M0` `u8` scales across all `num_experts`.
    pub gu_sc: Vec<u8>,
    /// Optional tile-interleaved FP16 `gate_up` biases (`[E, inter / 16, 2, 16]` FP16 LE bytes).
    pub gu_bias_f16: Option<Vec<u8>>,
    /// Concatenated tiled `down` `u32` weights across all `num_experts`.
    pub dn_qw: Vec<u32>,
    /// Concatenated tiled `down` `UE8M0` `u8` scales across all `num_experts`.
    pub dn_sc: Vec<u8>,
    /// Optional FP16 `down` biases (`[E, hidden]` FP16 LE bytes).
    pub dn_bias_f16: Option<Vec<u8>>,
}

/// Loads and losslessly tiles all `num_experts` `MXFP4_G32` experts for one `gpt-oss` layer
/// directly from HuggingFace Safetensors (`mlp.experts.{gate_up_proj,down_proj}_{blocks,scales,bias}`).
///
/// # Errors
///
/// Returns [`HfError`] on missing tensors, invalid shapes, or I/O failures.
pub fn load_mxfp4_experts_layer(
    loader: &SafetensorsLoader,
    layer_prefix: &str,
    layer: usize,
    num_experts: usize,
    inter: usize,
    hidden: usize,
) -> Result<PackedMxfp4Experts, HfError> {
    let base = format!("{layer_prefix}{layer}.mlp.experts");
    let (gu_b_info, gu_b_raw) = loader.load_raw_bytes(&format!("{base}.gate_up_proj_blocks"))?;
    let (gu_s_info, gu_s_raw) = loader.load_raw_bytes(&format!("{base}.gate_up_proj_scales"))?;
    let (dn_b_info, dn_b_raw) = loader.load_raw_bytes(&format!("{base}.down_proj_blocks"))?;
    let (dn_s_info, dn_s_raw) = loader.load_raw_bytes(&format!("{base}.down_proj_scales"))?;

    let gu_groups = hidden / Mxfp4G32Spec::GROUP_SIZE;
    let dn_groups = inter / Mxfp4G32Spec::GROUP_SIZE;
    let exp_gu_b = [num_experts, 2 * inter, gu_groups, 16];
    let exp_gu_s = [num_experts, 2 * inter, gu_groups];
    let exp_dn_b = [num_experts, hidden, dn_groups, 16];
    let exp_dn_s = [num_experts, hidden, dn_groups];

    if gu_b_info.dtype != "U8" || gu_b_info.shape != exp_gu_b {
        return Err(HfError::InvalidShape(format!(
            "{base}.gate_up_proj_blocks expected U8 {exp_gu_b:?}, got {} {:?}",
            gu_b_info.dtype, gu_b_info.shape
        )));
    }
    if gu_s_info.dtype != "U8" || gu_s_info.shape != exp_gu_s {
        return Err(HfError::InvalidShape(format!(
            "{base}.gate_up_proj_scales expected U8 {exp_gu_s:?}, got {} {:?}",
            gu_s_info.dtype, gu_s_info.shape
        )));
    }
    if dn_b_info.dtype != "U8" || dn_b_info.shape != exp_dn_b {
        return Err(HfError::InvalidShape(format!(
            "{base}.down_proj_blocks expected U8 {exp_dn_b:?}, got {} {:?}",
            dn_b_info.dtype, dn_b_info.shape
        )));
    }
    if dn_s_info.dtype != "U8" || dn_s_info.shape != exp_dn_s {
        return Err(HfError::InvalidShape(format!(
            "{base}.down_proj_scales expected U8 {exp_dn_s:?}, got {} {:?}",
            dn_s_info.dtype, dn_s_info.shape
        )));
    }

    let gu_b_per_e = 2 * inter * gu_groups * 16;
    let gu_s_per_e = 2 * inter * gu_groups;
    let dn_b_per_e = hidden * dn_groups * 16;
    let dn_s_per_e = hidden * dn_groups;

    let gu_parts = (0..num_experts)
        .into_par_iter()
        .map(|e| {
            pack_mxfp4_gate_up_from_hf_blocks(
                &gu_b_raw[e * gu_b_per_e..(e + 1) * gu_b_per_e],
                &gu_s_raw[e * gu_s_per_e..(e + 1) * gu_s_per_e],
                inter,
                hidden,
            )
            .map_err(HfError::from)
        })
        .collect::<Result<Vec<_>, HfError>>()?;

    let dn_parts = (0..num_experts)
        .into_par_iter()
        .map(|e| {
            pack_mxfp4_from_hf_blocks(
                &dn_b_raw[e * dn_b_per_e..(e + 1) * dn_b_per_e],
                &dn_s_raw[e * dn_s_per_e..(e + 1) * dn_s_per_e],
                hidden,
                inter,
            )
            .map_err(HfError::from)
        })
        .collect::<Result<Vec<_>, HfError>>()?;

    let gu_qw_one = Mxfp4G32Spec::qweight_u32_count(2 * inter, hidden);
    let gu_sc_one = Mxfp4G32Spec::scale_u8_count(2 * inter, hidden);
    let mut gu_qw = Vec::with_capacity(num_experts * gu_qw_one);
    let mut gu_sc = Vec::with_capacity(num_experts * gu_sc_one);
    for (qw, sc) in gu_parts {
        gu_qw.extend_from_slice(&qw);
        gu_sc.extend_from_slice(&sc);
    }

    let dn_qw_one = Mxfp4G32Spec::qweight_u32_count(hidden, inter);
    let dn_sc_one = Mxfp4G32Spec::scale_u8_count(hidden, inter);
    let mut dn_qw = Vec::with_capacity(num_experts * dn_qw_one);
    let mut dn_sc = Vec::with_capacity(num_experts * dn_sc_one);
    for (qw, sc) in dn_parts {
        dn_qw.extend_from_slice(&qw);
        dn_sc.extend_from_slice(&sc);
    }

    let gu_bias_key = format!("{base}.gate_up_proj_bias");
    let gu_bias_f16 = if loader.has(&gu_bias_key) {
        let (sh, vals) = loader.load_f32(&gu_bias_key)?;
        if sh != [num_experts, 2 * inter] {
            return Err(HfError::InvalidShape(format!(
                "{gu_bias_key} expected [{num_experts}, {}], got {sh:?}",
                2 * inter
            )));
        }
        // De-interleave per-expert HF [g0, u0, g1, u1, ...] into tile-interleaved
        // [gate_tile(16), up_tile(16), ...] matching `pack_mxfp4_gate_up_from_hf_blocks`.
        let num_tiles = inter / Mxfp4G32Spec::TILE_N;
        let mut out_u16 = vec![0u16; num_experts * 2 * inter];
        for e in 0..num_experts {
            let src = &vals[e * 2 * inter..(e + 1) * 2 * inter];
            let dst = &mut out_u16[e * 2 * inter..(e + 1) * 2 * inter];
            for nt in 0..num_tiles {
                let g_base = (2 * nt) * Mxfp4G32Spec::TILE_N;
                let u_base = (2 * nt + 1) * Mxfp4G32Spec::TILE_N;
                for lane in 0..Mxfp4G32Spec::TILE_N {
                    let i = nt * Mxfp4G32Spec::TILE_N + lane;
                    dst[g_base + lane] = f32_to_f16_bits(src[2 * i]);
                    dst[u_base + lane] = f32_to_f16_bits(src[2 * i + 1]);
                }
            }
        }
        Some(cast_slice::<u16, u8>(&out_u16).to_vec())
    } else {
        None
    };

    let dn_bias_key = format!("{base}.down_proj_bias");
    let dn_bias_f16 = if loader.has(&dn_bias_key) {
        let (sh, vals) = loader.load_f32(&dn_bias_key)?;
        if sh != [num_experts, hidden] {
            return Err(HfError::InvalidShape(format!(
                "{dn_bias_key} expected [{num_experts}, {hidden}], got {sh:?}"
            )));
        }
        let out_u16: Vec<u16> = vals.into_iter().map(f32_to_f16_bits).collect();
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

/// Pads each row of a `[rows, cols]` `f32` matrix to `[rows, pad_k]` with trailing zeros and
/// quantizes to canonical `Q8G128` in parallel.
fn pack_f32_q8_padded_k(
    w_f32: &[f32],
    rows: usize,
    cols: usize,
    pad_k: usize,
) -> Result<PackedLinear, HfError> {
    if pad_k < cols || !pad_k.is_multiple_of(Q8G128Spec::GROUP_SIZE) {
        return Err(HfError::InvalidShape(format!(
            "pack_f32_q8_padded_k invalid pad_k={pad_k} for cols={cols}"
        )));
    }
    if pad_k == cols {
        let (qw, sc) = quantize_pack_q8_g128(w_f32, rows, cols)?;
        return Ok(PackedLinear::Q8 { rows, cols, qw, sc });
    }
    let mut padded = vec![0.0f32; rows * pad_k];
    padded
        .par_chunks_mut(pad_k)
        .zip(w_f32.par_chunks(cols))
        .for_each(|(dst, src)| {
            dst[..cols].copy_from_slice(src);
        });
    let (qw, sc) = quantize_pack_q8_g128(&padded, rows, pad_k)?;
    Ok(PackedLinear::Q8 {
        rows,
        cols: pad_k,
        qw,
        sc,
    })
}

/// Loads a float 2D linear `<prefix>.weight` (`[rows, cols]`), zero-pads columns to `pad_k`
/// (multiple of 128), and packs it into canonical `Q8_0` (`Q8G128`).
///
/// # Errors
///
/// Returns [`HfError`] on missing tensor or invalid shape.
pub fn load_linear_q8_padded_k(
    loader: &SafetensorsLoader,
    prefix: &str,
    pad_k: usize,
) -> Result<PackedLinear, HfError> {
    let w_key = format!("{prefix}.weight");
    let (sh, w_f32) = loader.load_f32(&w_key)?;
    if sh.len() != 2 {
        return Err(HfError::InvalidShape(format!(
            "expected 2D tensor for {w_key}, got {sh:?}"
        )));
    }
    pack_f32_q8_padded_k(&w_f32, sh[0], sh[1], pad_k)
}

/// Loads and concatenates `(q_proj, k_proj, v_proj)` float weights along output rows, zero-pads
/// input width to `pad_k` (multiple of 128), and packs into a single canonical `Q8_0` (`Q8G128`).
///
/// # Errors
///
/// Returns [`HfError`] on missing tensors or column mismatch.
pub fn load_fused_qkv_q8_padded_k(
    loader: &SafetensorsLoader,
    q_prefix: &str,
    k_prefix: &str,
    v_prefix: &str,
    pad_k: usize,
) -> Result<PackedLinear, HfError> {
    let (q_res, (k_res, v_res)) = rayon::join(
        || loader.load_f32(&format!("{q_prefix}.weight")),
        || {
            rayon::join(
                || loader.load_f32(&format!("{k_prefix}.weight")),
                || loader.load_f32(&format!("{v_prefix}.weight")),
            )
        },
    );
    let (q_sh, q_w) = q_res?;
    let (k_sh, k_w) = k_res?;
    let (v_sh, v_w) = v_res?;
    if q_sh.len() != 2
        || k_sh.len() != 2
        || v_sh.len() != 2
        || q_sh[1] != k_sh[1]
        || q_sh[1] != v_sh[1]
    {
        return Err(HfError::InvalidShape(format!(
            "fused QKV shape mismatch: q={q_sh:?} k={k_sh:?} v={v_sh:?}"
        )));
    }
    let cols = q_sh[1];
    let total_rows = q_sh[0] + k_sh[0] + v_sh[0];
    let mut fused = Vec::with_capacity(total_rows * cols);
    fused.extend_from_slice(&q_w);
    fused.extend_from_slice(&k_w);
    fused.extend_from_slice(&v_w);
    pack_f32_q8_padded_k(&fused, total_rows, cols, pad_k)
}

/// Loads and concatenates `(q_proj.bias, k_proj.bias, v_proj.bias)` into packed FP16 LE bytes.
///
/// Returns `Ok(None)` when none of the three bias tensors exist.
///
/// # Errors
///
/// Returns [`HfError`] if bias tensors are only partially present or unreadable.
pub fn load_fused_qkv_bias_f16(
    loader: &SafetensorsLoader,
    q_prefix: &str,
    k_prefix: &str,
    v_prefix: &str,
) -> Result<Option<Vec<u8>>, HfError> {
    let qb = format!("{q_prefix}.bias");
    let kb = format!("{k_prefix}.bias");
    let vb = format!("{v_prefix}.bias");
    if !loader.has(&qb) && !loader.has(&kb) && !loader.has(&vb) {
        return Ok(None);
    }
    let (_, qv) = loader.load_f32(&qb)?;
    let (_, kv) = loader.load_f32(&kb)?;
    let (_, vv) = loader.load_f32(&vb)?;
    let mut out = Vec::with_capacity(qv.len() + kv.len() + vv.len());
    out.extend(qv.into_iter().map(f32_to_f16_bits));
    out.extend(kv.into_iter().map(f32_to_f16_bits));
    out.extend(vv.into_iter().map(f32_to_f16_bits));
    Ok(Some(cast_slice::<u16, u8>(&out).to_vec()))
}
