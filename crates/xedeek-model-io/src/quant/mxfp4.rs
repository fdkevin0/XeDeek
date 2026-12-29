//! Streaming zero-dequant `MXFP4_G32` expert loader and `K`-padded `Q8_0` linear loader
//! for OpenAI `gpt-oss` checkpoints (`openai/gpt-oss-20b`, `openai/gpt-oss-120b`).

use bytemuck::cast_slice;
use rayon::prelude::*;
use xedeek_core::quant::f32_to_f16_bits;
use xedeek_core::quant::mxfp4::{
    pack_mxfp4_from_hf_blocks, pack_mxfp4_gate_up_from_hf_blocks, Mxfp4G32Spec,
};
use xedeek_core::quant::q8::Q8G128Spec;

use crate::load::{concat_u32_and, par_collect_experts, PackedLinear};
use crate::quant_ext::quantize_pack_q8_g128;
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

fn load_u8_checked(
    loader: &SafetensorsLoader,
    key: &str,
    expected_shape: &[usize],
) -> Result<Vec<u8>, HfError> {
    let (info, raw) = loader.load_raw_bytes(key)?;
    if info.dtype != "U8" || info.shape != expected_shape {
        return Err(HfError::InvalidShape(format!(
            "{key} expected U8 {expected_shape:?}, got {} {:?}",
            info.dtype, info.shape
        )));
    }
    Ok(raw)
}

/// Packed `MXFP4_G32` non-gated MoE expert weights (`w1` up + `w2` down) for one Mistral 5 (`NemoChonk`) layer.
#[derive(Debug, Clone)]
pub struct PackedNemoChonkMxfp4Experts {
    /// Concatenated tiled `w1` (`[inter, latent]`) `u32` weights across all `num_experts`.
    pub w1_qw: Vec<u32>,
    /// Concatenated tiled `w1` (`[inter, latent / 32]`) `UE8M0` `u8` scales across all `num_experts`.
    pub w1_sc: Vec<u8>,
    /// Concatenated tiled `w2` (`[latent, inter]`) `u32` weights across all `num_experts`.
    pub w2_qw: Vec<u32>,
    /// Concatenated tiled `w2` (`[latent, inter / 32]`) `UE8M0` `u8` scales across all `num_experts`.
    pub w2_sc: Vec<u8>,
}

/// Loads and losslessly tiles all `num_experts` native `MXFP4_G32` experts for one Mistral 5
/// (`NemoChonk`) layer (`{layer_prefix}.experts.{e}.{w1,w2}.{weight,weight_scale}`).
pub fn load_nemochonk_mxfp4_experts_layer(
    loader: &SafetensorsLoader,
    layer_prefix: &str,
    num_experts: usize,
    inter: usize,
    latent: usize,
) -> Result<PackedNemoChonkMxfp4Experts, HfError> {
    let w1_groups = latent / Mxfp4G32Spec::GROUP_SIZE;
    let w2_groups = inter / Mxfp4G32Spec::GROUP_SIZE;
    let w1_parts = par_collect_experts(num_experts, |e| {
        let base = format!("{layer_prefix}.experts.{e}.w1");
        let raw_w = load_u8_checked(loader, &format!("{base}.weight"), &[inter, latent / 2])?;
        let raw_s = load_u8_checked(loader, &format!("{base}.weight_scale"), &[inter, w1_groups])?;
        Ok(pack_mxfp4_from_hf_blocks(&raw_w, &raw_s, inter, latent)?)
    })?;
    let w2_parts = par_collect_experts(num_experts, |e| {
        let base = format!("{layer_prefix}.experts.{e}.w2");
        let raw_w = load_u8_checked(loader, &format!("{base}.weight"), &[latent, inter / 2])?;
        let raw_s = load_u8_checked(
            loader,
            &format!("{base}.weight_scale"),
            &[latent, w2_groups],
        )?;
        Ok(pack_mxfp4_from_hf_blocks(&raw_w, &raw_s, latent, inter)?)
    })?;
    let (w1_qw, w1_sc) = concat_u32_and(w1_parts);
    let (w2_qw, w2_sc) = concat_u32_and(w2_parts);
    Ok(PackedNemoChonkMxfp4Experts {
        w1_qw,
        w1_sc,
        w2_qw,
        w2_sc,
    })
}

/// Loads and losslessly tiles all `num_experts` `MXFP4_G32` experts for one `gpt-oss` layer.
pub fn load_mxfp4_experts_layer(
    loader: &SafetensorsLoader,
    layer_prefix: &str,
    layer: usize,
    num_experts: usize,
    inter: usize,
    hidden: usize,
) -> Result<PackedMxfp4Experts, HfError> {
    let base = format!("{layer_prefix}{layer}.mlp.experts");
    let (gu_groups, dn_groups) = (
        hidden / Mxfp4G32Spec::GROUP_SIZE,
        inter / Mxfp4G32Spec::GROUP_SIZE,
    );
    let gu_b_raw = load_u8_checked(
        loader,
        &format!("{base}.gate_up_proj_blocks"),
        &[num_experts, 2 * inter, gu_groups, 16],
    )?;
    let gu_s_raw = load_u8_checked(
        loader,
        &format!("{base}.gate_up_proj_scales"),
        &[num_experts, 2 * inter, gu_groups],
    )?;
    let dn_b_raw = load_u8_checked(
        loader,
        &format!("{base}.down_proj_blocks"),
        &[num_experts, hidden, dn_groups, 16],
    )?;
    let dn_s_raw = load_u8_checked(
        loader,
        &format!("{base}.down_proj_scales"),
        &[num_experts, hidden, dn_groups],
    )?;

    let (gu_b_e, gu_s_e) = (2 * inter * gu_groups * 16, 2 * inter * gu_groups);
    let (dn_b_e, dn_s_e) = (hidden * dn_groups * 16, hidden * dn_groups);
    let gu_parts = par_collect_experts(num_experts, |e| {
        Ok(pack_mxfp4_gate_up_from_hf_blocks(
            &gu_b_raw[e * gu_b_e..(e + 1) * gu_b_e],
            &gu_s_raw[e * gu_s_e..(e + 1) * gu_s_e],
            inter,
            hidden,
        )?)
    })?;
    let dn_parts = par_collect_experts(num_experts, |e| {
        Ok(pack_mxfp4_from_hf_blocks(
            &dn_b_raw[e * dn_b_e..(e + 1) * dn_b_e],
            &dn_s_raw[e * dn_s_e..(e + 1) * dn_s_e],
            hidden,
            inter,
        )?)
    })?;

    let (gu_qw, gu_sc) = concat_u32_and(gu_parts);
    let (dn_qw, dn_sc) = concat_u32_and(dn_parts);

    let gu_bias_key = format!("{base}.gate_up_proj_bias");
    let gu_bias_f16 = if loader.has(&gu_bias_key) {
        let (sh, vals) = loader.load_f32(&gu_bias_key)?;
        if sh != [num_experts, 2 * inter] {
            return Err(HfError::InvalidShape(format!(
                "{gu_bias_key} expected [{num_experts}, {}], got {sh:?}",
                2 * inter
            )));
        }
        let num_tiles = inter / Mxfp4G32Spec::TILE_N;
        let mut out_u16 = vec![0u16; num_experts * 2 * inter];
        for (src, dst) in vals
            .chunks_exact(2 * inter)
            .zip(out_u16.chunks_exact_mut(2 * inter))
        {
            for nt in 0..num_tiles {
                let (g_base, u_base) = (
                    2 * nt * Mxfp4G32Spec::TILE_N,
                    (2 * nt + 1) * Mxfp4G32Spec::TILE_N,
                );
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
        .for_each(|(dst, src)| dst[..cols].copy_from_slice(src));
    let (qw, sc) = quantize_pack_q8_g128(&padded, rows, pad_k)?;
    Ok(PackedLinear::Q8 {
        rows,
        cols: pad_k,
        qw,
        sc,
    })
}

/// Loads a float 2D linear `<prefix>.weight`, zero-pads columns to `pad_k`, and packs to `Q8_0`.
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
/// input width to `pad_k` (multiple of 128), and packs into canonical `Q8_0`.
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
    let ((q_sh, q_w), (k_sh, k_w), (v_sh, v_w)) = (q_res?, k_res?, v_res?);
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
pub fn load_fused_qkv_bias_f16(
    loader: &SafetensorsLoader,
    q_prefix: &str,
    k_prefix: &str,
    v_prefix: &str,
) -> Result<Option<Vec<u8>>, HfError> {
    let keys = [
        format!("{q_prefix}.bias"),
        format!("{k_prefix}.bias"),
        format!("{v_prefix}.bias"),
    ];
    if keys.iter().all(|k| !loader.has(k)) {
        return Ok(None);
    }
    let mut out = Vec::new();
    for k in &keys {
        let (_, vals) = loader.load_f32(k)?;
        out.extend(vals.into_iter().map(f32_to_f16_bits));
    }
    Ok(Some(cast_slice::<u16, u8>(&out).to_vec()))
}
