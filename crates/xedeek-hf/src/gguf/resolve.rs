//! Virtual HuggingFace -> GGUF tensor slice resolution, Pass-1 linear dtype probing, and
//! Pass-2 tile-streaming dense linear/fused-QKV/fused-Gate+Up loaders.

use bytemuck::cast_slice;
use rayon::prelude::*;
use xedeek_core::quant::f32_to_f16_bits;
use xedeek_core::quant::w4a16_g32_asym::interleave_w4a16_g32_asym_gate_up;
use xedeek_core::TensorDType;

use super::config::{dense_ggml_target_dtype, join_dense_dtype, GgufArchMeta};
use super::dequant::{
    dequantize_ggml_rows_to_f32, stream_gguf_linear_to_q8_g128,
    stream_gguf_linear_to_w4a16_g32_asym, stream_gguf_ssm_out_untiled_cols,
    stream_gguf_tensor_to_f16_bytes, unpermute_rope_1d, GdnVHeadUntile,
};
use super::GgufLoader;
use crate::load::{concat_packed_linears, PackedLinear};
use crate::HfError;

/// Parsed layer index and relative HF/GGUF suffix from a checkpoint key.
pub(super) fn split_layer_key(key: &str) -> Option<(usize, &str)> {
    for pfx in [
        "model.layers.",
        "model.language_model.layers.",
        "layers.",
        "blk.",
    ] {
        if let Some(rest) = key.strip_prefix(pfx) {
            let (idx_s, tail) = rest.split_once('.')?;
            let idx = idx_s.parse::<usize>().ok()?;
            return Some((idx, tail));
        }
    }
    None
}

/// Translates a direct GGUF tensor name or canonical HF tensor name into `(gguf_name, row_offset, rows, is_qk)`.
pub(super) fn resolve_gguf_tensor_slice(
    gguf: &GgufLoader,
    meta: &GgufArchMeta,
    key_or_prefix: &str,
) -> Result<Option<(String, usize, usize, bool)>, HfError> {
    let clean = key_or_prefix
        .strip_suffix(".weight")
        .unwrap_or(key_or_prefix);
    let direct_w = format!("{clean}.weight");
    if gguf.has_tensor(key_or_prefix) {
        let info = gguf.tensor_info(key_or_prefix)?;
        let is_qk =
            key_or_prefix.ends_with(".attn_q.weight") || key_or_prefix.ends_with(".attn_k.weight");
        return Ok(Some((key_or_prefix.to_owned(), 0, info.total_rows, is_qk)));
    }
    if gguf.has_tensor(&direct_w) {
        let info = gguf.tensor_info(&direct_w)?;
        let is_qk = clean.ends_with(".attn_q") || clean.ends_with(".attn_k");
        return Ok(Some((direct_w, 0, info.total_rows, is_qk)));
    }

    match clean {
        "lm_head" | "output" => {
            let target = if gguf.has_tensor("output.weight") {
                "output.weight"
            } else {
                "token_embd.weight"
            };
            if gguf.has_tensor(target) {
                let info = gguf.tensor_info(target)?;
                return Ok(Some((target.to_owned(), 0, info.total_rows, false)));
            }
            return Ok(None);
        }
        "model.embed_tokens"
        | "model.language_model.embed_tokens"
        | "embed_tokens"
        | "token_embd" => {
            if gguf.has_tensor("token_embd.weight") {
                let info = gguf.tensor_info("token_embd.weight")?;
                return Ok(Some((
                    "token_embd.weight".to_owned(),
                    0,
                    info.total_rows,
                    false,
                )));
            }
            return Ok(None);
        }
        "model.norm" | "model.language_model.norm" | "norm" | "output_norm" => {
            if gguf.has_tensor("output_norm.weight") {
                let info = gguf.tensor_info("output_norm.weight")?;
                return Ok(Some((
                    "output_norm.weight".to_owned(),
                    0,
                    info.total_rows,
                    false,
                )));
            }
            return Ok(None);
        }
        _ => {}
    }

    let Some((l, tail)) = split_layer_key(key_or_prefix) else {
        return Ok(None);
    };
    let tail_clean = tail.strip_suffix(".weight").unwrap_or(tail);
    let q_dim = meta.config.q_dim() as usize;
    let kv_dim = meta.config.kv_dim() as usize;
    let inter = meta.config.intermediate_size as usize;

    match tail_clean {
        "input_layernorm" | "attn_norm" => {
            let k = format!("blk.{l}.attn_norm.weight");
            Ok(gguf.has_tensor(&k).then(|| {
                (
                    k.clone(),
                    0,
                    gguf.tensor_info(&k).map_or(0, |i| i.total_rows),
                    false,
                )
            }))
        }
        "post_attention_layernorm" | "ffn_norm" | "post_attention_norm" => {
            let ffn = format!("blk.{l}.ffn_norm.weight");
            let post = format!("blk.{l}.post_attention_norm.weight");
            let found = if gguf.has_tensor(&ffn) {
                Some(ffn)
            } else if gguf.has_tensor(&post) {
                Some(post)
            } else {
                None
            };
            Ok(found.map(|k| {
                let rows = gguf.tensor_info(&k).map_or(0, |i| i.total_rows);
                (k, 0, rows, false)
            }))
        }
        "self_attn.q_norm" | "attn_q_norm" => {
            let k = format!("blk.{l}.attn_q_norm.weight");
            Ok(gguf.has_tensor(&k).then(|| {
                (
                    k.clone(),
                    0,
                    gguf.tensor_info(&k).map_or(0, |i| i.total_rows),
                    false,
                )
            }))
        }
        "self_attn.k_norm" | "attn_k_norm" => {
            let k = format!("blk.{l}.attn_k_norm.weight");
            Ok(gguf.has_tensor(&k).then(|| {
                (
                    k.clone(),
                    0,
                    gguf.tensor_info(&k).map_or(0, |i| i.total_rows),
                    false,
                )
            }))
        }
        "self_attn.q_proj" | "attn_q" => {
            let k = format!("blk.{l}.attn_q.weight");
            if gguf.has_tensor(&k) {
                return Ok(Some((k.clone(), 0, gguf.tensor_info(&k)?.total_rows, true)));
            }
            let fk = format!("blk.{l}.attn_qkv.weight");
            if gguf.has_tensor(&fk) {
                return Ok(Some((fk, 0, q_dim, true)));
            }
            Ok(None)
        }
        "self_attn.k_proj" | "attn_k" => {
            let k = format!("blk.{l}.attn_k.weight");
            if gguf.has_tensor(&k) {
                return Ok(Some((k.clone(), 0, gguf.tensor_info(&k)?.total_rows, true)));
            }
            let fk = format!("blk.{l}.attn_qkv.weight");
            if gguf.has_tensor(&fk) {
                return Ok(Some((fk, q_dim, kv_dim, true)));
            }
            Ok(None)
        }
        "self_attn.v_proj" | "attn_v" => {
            let k = format!("blk.{l}.attn_v.weight");
            if gguf.has_tensor(&k) {
                return Ok(Some((
                    k.clone(),
                    0,
                    gguf.tensor_info(&k)?.total_rows,
                    false,
                )));
            }
            let fk = format!("blk.{l}.attn_qkv.weight");
            if gguf.has_tensor(&fk) {
                return Ok(Some((fk, q_dim + kv_dim, kv_dim, false)));
            }
            Ok(None)
        }
        "self_attn.o_proj" | "attn_output" => {
            let k = format!("blk.{l}.attn_output.weight");
            Ok(gguf.has_tensor(&k).then(|| {
                (
                    k.clone(),
                    0,
                    gguf.tensor_info(&k).map_or(0, |i| i.total_rows),
                    false,
                )
            }))
        }
        "self_attn.o_proj.bias" | "attn_output.bias" => {
            let k = format!("blk.{l}.attn_output.bias");
            Ok(gguf.has_tensor(&k).then(|| {
                (
                    k.clone(),
                    0,
                    gguf.tensor_info(&k).map_or(0, |i| i.total_rows),
                    false,
                )
            }))
        }
        "self_attn.sinks" | "attn_sinks" => {
            let k = format!("blk.{l}.attn_sinks.weight");
            Ok(gguf.has_tensor(&k).then(|| {
                (
                    k.clone(),
                    0,
                    gguf.tensor_info(&k).map_or(0, |i| i.total_rows),
                    false,
                )
            }))
        }
        "mlp.gate_proj" | "ffn_gate" => {
            let k = format!("blk.{l}.ffn_gate.weight");
            if gguf.has_tensor(&k) {
                return Ok(Some((
                    k.clone(),
                    0,
                    gguf.tensor_info(&k)?.total_rows,
                    false,
                )));
            }
            let fk = format!("blk.{l}.ffn_gate_up.weight");
            if gguf.has_tensor(&fk) {
                return Ok(Some((fk, 0, inter, false)));
            }
            Ok(None)
        }
        "mlp.up_proj" | "ffn_up" => {
            let k = format!("blk.{l}.ffn_up.weight");
            if gguf.has_tensor(&k) {
                return Ok(Some((
                    k.clone(),
                    0,
                    gguf.tensor_info(&k)?.total_rows,
                    false,
                )));
            }
            let fk = format!("blk.{l}.ffn_gate_up.weight");
            if gguf.has_tensor(&fk) {
                return Ok(Some((fk, inter, inter, false)));
            }
            Ok(None)
        }
        "mlp.down_proj" | "ffn_down" => {
            let k = format!("blk.{l}.ffn_down.weight");
            Ok(gguf.has_tensor(&k).then(|| {
                (
                    k.clone(),
                    0,
                    gguf.tensor_info(&k).map_or(0, |i| i.total_rows),
                    false,
                )
            }))
        }
        "mlp.gate" | "mlp.router" | "ffn_gate_inp" => {
            let k = format!("blk.{l}.ffn_gate_inp.weight");
            Ok(gguf.has_tensor(&k).then(|| {
                (
                    k.clone(),
                    0,
                    gguf.tensor_info(&k).map_or(0, |i| i.total_rows),
                    false,
                )
            }))
        }
        "mlp.gate.bias" | "mlp.router.bias" | "ffn_gate_inp.bias" => {
            let k = format!("blk.{l}.ffn_gate_inp.bias");
            Ok(gguf.has_tensor(&k).then(|| {
                (
                    k.clone(),
                    0,
                    gguf.tensor_info(&k).map_or(0, |i| i.total_rows),
                    false,
                )
            }))
        }
        "mlp.gate.e_score_correction_bias" | "exp_probs_b.bias" | "exp_probs_b" => {
            let k = format!("blk.{l}.exp_probs_b.bias");
            Ok(gguf.has_tensor(&k).then(|| {
                (
                    k.clone(),
                    0,
                    gguf.tensor_info(&k).map_or(0, |i| i.total_rows),
                    false,
                )
            }))
        }
        // Qwen3.5 / Qwen3-Next Gated DeltaNet (`linear_attn.*` -> `blk.{l}.ssm_*` / `attn_qkv` / `attn_gate`)
        "linear_attn.in_proj_qkv" | "attn_qkv" => {
            let k = format!("blk.{l}.attn_qkv.weight");
            Ok(gguf.has_tensor(&k).then(|| {
                (
                    k.clone(),
                    0,
                    gguf.tensor_info(&k).map_or(0, |i| i.total_rows),
                    false,
                )
            }))
        }
        "linear_attn.in_proj_z" | "attn_gate" => {
            let k = format!("blk.{l}.attn_gate.weight");
            Ok(gguf.has_tensor(&k).then(|| {
                (
                    k.clone(),
                    0,
                    gguf.tensor_info(&k).map_or(0, |i| i.total_rows),
                    false,
                )
            }))
        }
        "linear_attn.in_proj_a" | "ssm_alpha" => {
            let k = format!("blk.{l}.ssm_alpha.weight");
            Ok(gguf.has_tensor(&k).then(|| {
                (
                    k.clone(),
                    0,
                    gguf.tensor_info(&k).map_or(0, |i| i.total_rows),
                    false,
                )
            }))
        }
        "linear_attn.in_proj_b" | "ssm_beta" => {
            let k = format!("blk.{l}.ssm_beta.weight");
            Ok(gguf.has_tensor(&k).then(|| {
                (
                    k.clone(),
                    0,
                    gguf.tensor_info(&k).map_or(0, |i| i.total_rows),
                    false,
                )
            }))
        }
        "linear_attn.conv1d" | "ssm_conv1d" => {
            let k = format!("blk.{l}.ssm_conv1d.weight");
            Ok(gguf.has_tensor(&k).then(|| {
                (
                    k.clone(),
                    0,
                    gguf.tensor_info(&k).map_or(0, |i| i.total_rows),
                    false,
                )
            }))
        }
        "linear_attn.A_log" | "ssm_a" => {
            let k = format!("blk.{l}.ssm_a");
            let kw = format!("blk.{l}.ssm_a.weight");
            let found = if gguf.has_tensor(&k) {
                Some(k)
            } else if gguf.has_tensor(&kw) {
                Some(kw)
            } else {
                None
            };
            Ok(found.map(|name| {
                let rows = gguf.tensor_info(&name).map_or(0, |i| i.total_rows);
                (name, 0, rows, false)
            }))
        }
        "linear_attn.dt_bias" | "ssm_dt.bias" | "ssm_dt" => {
            let k = format!("blk.{l}.ssm_dt.bias");
            Ok(gguf.has_tensor(&k).then(|| {
                (
                    k.clone(),
                    0,
                    gguf.tensor_info(&k).map_or(0, |i| i.total_rows),
                    false,
                )
            }))
        }
        "linear_attn.norm" | "ssm_norm" => {
            let k = format!("blk.{l}.ssm_norm.weight");
            Ok(gguf.has_tensor(&k).then(|| {
                (
                    k.clone(),
                    0,
                    gguf.tensor_info(&k).map_or(0, |i| i.total_rows),
                    false,
                )
            }))
        }
        "linear_attn.out_proj" | "ssm_out" => {
            let k = format!("blk.{l}.ssm_out.weight");
            Ok(gguf.has_tensor(&k).then(|| {
                (
                    k.clone(),
                    0,
                    gguf.tensor_info(&k).map_or(0, |i| i.total_rows),
                    false,
                )
            }))
        }
        // Unified MLA (`GLM-4.7-Flash` / `DeepSeek-V3`) projections, latent norms & shared experts
        "self_attn.q_a_proj" | "attn_q_a" => {
            let k = format!("blk.{l}.attn_q_a.weight");
            Ok(gguf.has_tensor(&k).then(|| {
                (
                    k.clone(),
                    0,
                    gguf.tensor_info(&k).map_or(0, |i| i.total_rows),
                    false,
                )
            }))
        }
        "self_attn.q_a_layernorm" | "attn_q_a_norm" => {
            let k = format!("blk.{l}.attn_q_a_norm.weight");
            Ok(gguf.has_tensor(&k).then(|| {
                (
                    k.clone(),
                    0,
                    gguf.tensor_info(&k).map_or(0, |i| i.total_rows),
                    false,
                )
            }))
        }
        "self_attn.q_b_proj" | "attn_q_b" => {
            let k = format!("blk.{l}.attn_q_b.weight");
            Ok(gguf.has_tensor(&k).then(|| {
                (
                    k.clone(),
                    0,
                    gguf.tensor_info(&k).map_or(0, |i| i.total_rows),
                    false,
                )
            }))
        }
        "self_attn.kv_a_proj_with_mqa" | "attn_kv_a_mqa" => {
            let k = format!("blk.{l}.attn_kv_a_mqa.weight");
            Ok(gguf.has_tensor(&k).then(|| {
                (
                    k.clone(),
                    0,
                    gguf.tensor_info(&k).map_or(0, |i| i.total_rows),
                    false,
                )
            }))
        }
        "self_attn.kv_a_layernorm" | "attn_kv_a_norm" => {
            let k = format!("blk.{l}.attn_kv_a_norm.weight");
            Ok(gguf.has_tensor(&k).then(|| {
                (
                    k.clone(),
                    0,
                    gguf.tensor_info(&k).map_or(0, |i| i.total_rows),
                    false,
                )
            }))
        }
        "self_attn.k_b_proj" | "attn_k_b" => {
            let k = format!("blk.{l}.attn_k_b.weight");
            Ok(gguf.has_tensor(&k).then(|| {
                (
                    k.clone(),
                    0,
                    gguf.tensor_info(&k).map_or(0, |i| i.total_rows),
                    false,
                )
            }))
        }
        "self_attn.v_b_proj" | "attn_v_b" => {
            let k = format!("blk.{l}.attn_v_b.weight");
            Ok(gguf.has_tensor(&k).then(|| {
                (
                    k.clone(),
                    0,
                    gguf.tensor_info(&k).map_or(0, |i| i.total_rows),
                    false,
                )
            }))
        }
        "self_attn.kv_b_proj" | "attn_kv_b" => {
            let k = format!("blk.{l}.attn_kv_b.weight");
            Ok(gguf.has_tensor(&k).then(|| {
                (
                    k.clone(),
                    0,
                    gguf.tensor_info(&k).map_or(0, |i| i.total_rows),
                    false,
                )
            }))
        }
        "mlp.shared_experts.gate_proj" | "mlp.shared_expert.gate_proj" | "ffn_gate_shexp" => {
            let k = format!("blk.{l}.ffn_gate_shexp.weight");
            Ok(gguf.has_tensor(&k).then(|| {
                (
                    k.clone(),
                    0,
                    gguf.tensor_info(&k).map_or(0, |i| i.total_rows),
                    false,
                )
            }))
        }
        "mlp.shared_experts.up_proj" | "mlp.shared_expert.up_proj" | "ffn_up_shexp" => {
            let k = format!("blk.{l}.ffn_up_shexp.weight");
            Ok(gguf.has_tensor(&k).then(|| {
                (
                    k.clone(),
                    0,
                    gguf.tensor_info(&k).map_or(0, |i| i.total_rows),
                    false,
                )
            }))
        }
        "mlp.shared_experts.down_proj" | "mlp.shared_expert.down_proj" | "ffn_down_shexp" => {
            let k = format!("blk.{l}.ffn_down_shexp.weight");
            Ok(gguf.has_tensor(&k).then(|| {
                (
                    k.clone(),
                    0,
                    gguf.tensor_info(&k).map_or(0, |i| i.total_rows),
                    false,
                )
            }))
        }
        _ => Ok(None),
    }
}

/// Returns `true` if `key` (canonical HF key or raw GGUF key) is present in `gguf`.
#[must_use]
pub fn gguf_has_virtual_key(gguf: &GgufLoader, meta: &GgufArchMeta, key: &str) -> bool {
    if gguf.has_tensor(key) {
        return true;
    }
    if let Some((l, tail)) = split_layer_key(key) {
        match tail {
            "self_attn.q_proj.bias" | "self_attn.k_proj.bias" | "self_attn.v_proj.bias" => {
                return gguf.has_tensor(&format!("blk.{l}.attn_q.bias"))
                    || gguf.has_tensor(&format!("blk.{l}.attn_k.bias"))
                    || gguf.has_tensor(&format!("blk.{l}.attn_v.bias"))
                    || gguf.has_tensor(&format!("blk.{l}.attn_qkv.bias"));
            }
            "mlp.experts.gate_up_proj_bias" => {
                return (gguf.has_tensor(&format!("blk.{l}.ffn_gate_exps.bias"))
                    && gguf.has_tensor(&format!("blk.{l}.ffn_up_exps.bias")))
                    || gguf.has_tensor(&format!("blk.{l}.ffn_gate_up_exps.bias"));
            }
            "mlp.experts.down_proj_bias" => {
                return gguf.has_tensor(&format!("blk.{l}.ffn_down_exps.bias"));
            }
            "self_attn.kv_b_proj" | "self_attn.kv_b_proj.weight" | "attn_kv_b" => {
                return gguf.has_tensor(&format!("blk.{l}.attn_kv_b.weight"))
                    || (gguf.has_tensor(&format!("blk.{l}.attn_k_b.weight"))
                        && gguf.has_tensor(&format!("blk.{l}.attn_v_b.weight")));
            }
            _ => {}
        }
    }
    resolve_gguf_tensor_slice(gguf, meta, key)
        .ok()
        .flatten()
        .is_some()
}

/// Probes the target [`TensorDType`] of a single dense linear projection in `gguf` (zero payload read).
pub fn probe_gguf_linear_dtype(
    gguf: &GgufLoader,
    meta: &GgufArchMeta,
    prefix: &str,
) -> Result<TensorDType, HfError> {
    let (gname, _, _, _) = resolve_gguf_tensor_slice(gguf, meta, prefix)?.ok_or_else(|| {
        HfError::MissingAsset(format!("missing GGUF linear tensor for `{prefix}`"))
    })?;
    let info = gguf.tensor_info(&gname)?;
    dense_ggml_target_dtype(info.ggml_type, &gname)
}

/// Probes the target [`TensorDType`] of a fused `(Q, K, V)` projection in `gguf`, joining mixed
/// dtypes (e.g. `Q4_K` Q/K + `Q6_K` V) to `Q8_0` and promoting layers with QKV bias to `Q8_0`.
pub fn probe_gguf_qkv_dtype(
    gguf: &GgufLoader,
    meta: &GgufArchMeta,
    q_prefix: &str,
    k_prefix: &str,
    v_prefix: &str,
) -> Result<TensorDType, HfError> {
    if let Some((l, _)) = split_layer_key(q_prefix) {
        let has_b = gguf.has_tensor(&format!("blk.{l}.attn_q.bias"))
            || gguf.has_tensor(&format!("blk.{l}.attn_k.bias"))
            || gguf.has_tensor(&format!("blk.{l}.attn_v.bias"))
            || gguf.has_tensor(&format!("blk.{l}.attn_qkv.bias"));
        if has_b {
            return Ok(TensorDType::Q8_0);
        }
    } else if meta.config.has_qkv_bias {
        return Ok(TensorDType::Q8_0);
    }
    let dq = probe_gguf_linear_dtype(gguf, meta, q_prefix)?;
    let dk = probe_gguf_linear_dtype(gguf, meta, k_prefix)?;
    let dv = probe_gguf_linear_dtype(gguf, meta, v_prefix)?;
    Ok(join_dense_dtype(join_dense_dtype(dq, dk), dv))
}

/// Probes the target [`TensorDType`] of a fused `(gate, up)` projection in `gguf`, joining mixed
/// dtypes to `Q8_0`.
pub fn probe_gguf_gate_up_dtype(
    gguf: &GgufLoader,
    meta: &GgufArchMeta,
    gate_prefix: &str,
    up_prefix: &str,
) -> Result<TensorDType, HfError> {
    let dg = probe_gguf_linear_dtype(gguf, meta, gate_prefix)?;
    let du = probe_gguf_linear_dtype(gguf, meta, up_prefix)?;
    Ok(join_dense_dtype(dg, du))
}

#[allow(
    clippy::too_many_arguments,
    reason = "Internal GGUF slice streamer taking resolved tensor slice coordinates and target dtype"
)]
pub(super) fn stream_resolved_slice(
    gguf: &GgufLoader,
    meta: &GgufArchMeta,
    gname: &str,
    row_off: usize,
    rows: usize,
    pad_n: usize,
    pad_k_opt: Option<usize>,
    is_qk: bool,
    target_dtype: TensorDType,
) -> Result<PackedLinear, HfError> {
    let unperm = if is_qk { meta.rope_unpermute() } else { None };
    match target_dtype {
        TensorDType::W4A16G32Asym => {
            stream_gguf_linear_to_w4a16_g32_asym(gguf, gname, row_off, rows, pad_n, unperm)
        }
        TensorDType::Q8_0 => {
            let cols = gguf.tensor_info(gname)?.cols;
            let pad_k = pad_k_opt.unwrap_or(cols);
            stream_gguf_linear_to_q8_g128(gguf, gname, row_off, rows, pad_n, pad_k, unperm)
        }
        other => Err(HfError::UnsupportedDtype(format!(
            "unsupported GGUF dense target dtype {other:?} for `{gname}`"
        ))),
    }
}

/// Streams and packs a single dense linear projection from `gguf`.
///
/// Automatically pads `lm_head` (`"lm_head"` / `"output"`) output rows `N` up to a multiple of `64`
/// while `meta.config.active_lm_head_vocab` stays locked to `real_vocab`.
pub fn load_gguf_linear(
    gguf: &GgufLoader,
    meta: &GgufArchMeta,
    prefix: &str,
    pad_k_opt: Option<usize>,
) -> Result<PackedLinear, HfError> {
    let (gname, row_off, rows, is_qk) =
        resolve_gguf_tensor_slice(gguf, meta, prefix)?.ok_or_else(|| {
            HfError::MissingAsset(format!("missing GGUF linear tensor for `{prefix}`"))
        })?;
    let clean = prefix.strip_suffix(".weight").unwrap_or(prefix);
    let is_lm_head = matches!(
        clean,
        "lm_head"
            | "output"
            | "token_embd"
            | "embed_tokens"
            | "model.embed_tokens"
            | "model.language_model.embed_tokens"
    );
    let pad_n = if is_lm_head {
        rows.next_multiple_of(64)
    } else {
        rows
    };
    let target_dtype = if pad_k_opt.is_some() {
        TensorDType::Q8_0
    } else {
        dense_ggml_target_dtype(gguf.tensor_info(&gname)?.ggml_type, &gname)?
    };
    if row_off == 0 {
        if let Some((untile, role)) = classify_gdn_linear_role(meta, &gname) {
            return stream_gdn_untiled_linear(
                gguf,
                meta,
                &gname,
                rows,
                pad_n,
                pad_k_opt,
                target_dtype,
                untile,
                role,
            );
        }
    }
    stream_resolved_slice(
        gguf,
        meta,
        &gname,
        row_off,
        rows,
        pad_n,
        pad_k_opt,
        is_qk,
        target_dtype,
    )
}

/// Streams and packs a single dense linear projection from `gguf` into an explicit `target_dtype`
/// (e.g. promoting `Q4_K` `attn_k` to `Q8_0` when joining a mixed `Q4_K`/`Q6_K` Full-Attn QKV block).
pub fn load_gguf_linear_with_target(
    gguf: &GgufLoader,
    meta: &GgufArchMeta,
    prefix: &str,
    target_dtype: TensorDType,
) -> Result<PackedLinear, HfError> {
    let (gname, row_off, rows, is_qk) =
        resolve_gguf_tensor_slice(gguf, meta, prefix)?.ok_or_else(|| {
            HfError::MissingAsset(format!("missing GGUF linear tensor for `{prefix}`"))
        })?;
    let clean = prefix.strip_suffix(".weight").unwrap_or(prefix);
    let is_lm_head = matches!(
        clean,
        "lm_head"
            | "output"
            | "token_embd"
            | "embed_tokens"
            | "model.embed_tokens"
            | "model.language_model.embed_tokens"
    );
    let pad_n = if is_lm_head {
        rows.next_multiple_of(64)
    } else {
        rows
    };
    if row_off == 0 {
        if let Some((untile, role)) = classify_gdn_linear_role(meta, &gname) {
            return stream_gdn_untiled_linear(
                gguf,
                meta,
                &gname,
                rows,
                pad_n,
                None,
                target_dtype,
                untile,
                role,
            );
        }
    }
    stream_resolved_slice(
        gguf,
        meta,
        &gname,
        row_off,
        rows,
        pad_n,
        None,
        is_qk,
        target_dtype,
    )
}

/// Streams, RoPE-unpermutes (on Q and K only, never V), joins precision, and fuses `(Q, K, V)`
/// from `gguf` into one [`PackedLinear`].
pub fn load_gguf_fused_qkv(
    gguf: &GgufLoader,
    meta: &GgufArchMeta,
    q_prefix: &str,
    k_prefix: &str,
    v_prefix: &str,
    pad_k_opt: Option<usize>,
) -> Result<PackedLinear, HfError> {
    let target_dtype = if pad_k_opt.is_some() {
        TensorDType::Q8_0
    } else {
        probe_gguf_qkv_dtype(gguf, meta, q_prefix, k_prefix, v_prefix)?
    };
    let (qn, qo, qr, _) = resolve_gguf_tensor_slice(gguf, meta, q_prefix)?
        .ok_or_else(|| HfError::MissingAsset(format!("missing GGUF Q tensor `{q_prefix}`")))?;
    let (kn, ko, kr, _) = resolve_gguf_tensor_slice(gguf, meta, k_prefix)?
        .ok_or_else(|| HfError::MissingAsset(format!("missing GGUF K tensor `{k_prefix}`")))?;
    let (vn, vo, vr, _) = resolve_gguf_tensor_slice(gguf, meta, v_prefix)?
        .ok_or_else(|| HfError::MissingAsset(format!("missing GGUF V tensor `{v_prefix}`")))?;

    let (q, (k, v)) = rayon::join(
        || stream_resolved_slice(gguf, meta, &qn, qo, qr, qr, pad_k_opt, true, target_dtype),
        || {
            rayon::join(
                || {
                    stream_resolved_slice(
                        gguf,
                        meta,
                        &kn,
                        ko,
                        kr,
                        kr,
                        pad_k_opt,
                        true,
                        target_dtype,
                    )
                },
                || {
                    stream_resolved_slice(
                        gguf,
                        meta,
                        &vn,
                        vo,
                        vr,
                        vr,
                        pad_k_opt,
                        false,
                        target_dtype,
                    )
                },
            )
        },
    );
    concat_packed_linears(&[q?, k?, v?])
}

/// Loads and concatenates `(q_bias, k_bias, v_bias)` from `gguf` as packed FP16 LE bytes,
/// applying RoPE 1D un-permutation on `q_bias` and `k_bias` when `needs_rope_unpermute == true`.
pub fn load_gguf_fused_qkv_bias_f16(
    gguf: &GgufLoader,
    meta: &GgufArchMeta,
    q_prefix: &str,
) -> Result<Option<Vec<u8>>, HfError> {
    let Some((l, _)) = split_layer_key(q_prefix) else {
        return Ok(None);
    };
    let qb_key = format!("blk.{l}.attn_q.bias");
    let kb_key = format!("blk.{l}.attn_k.bias");
    let vb_key = format!("blk.{l}.attn_v.bias");
    let qkvb_key = format!("blk.{l}.attn_qkv.bias");

    let q_dim = meta.config.q_dim() as usize;
    let kv_dim = meta.config.kv_dim() as usize;

    let (mut q_b, mut k_b, v_b) = if gguf.has_tensor(&qkvb_key) {
        let all = load_gguf_1d_f32_raw(gguf, &qkvb_key)?;
        if all.len() != q_dim + 2 * kv_dim {
            return Err(HfError::InvalidShape(format!(
                "`{qkvb_key}` len {} != {}",
                all.len(),
                q_dim + 2 * kv_dim
            )));
        }
        (
            all[..q_dim].to_vec(),
            all[q_dim..q_dim + kv_dim].to_vec(),
            all[q_dim + kv_dim..].to_vec(),
        )
    } else if gguf.has_tensor(&qb_key) || gguf.has_tensor(&kb_key) || gguf.has_tensor(&vb_key) {
        let load_or_zero = |k: &str, len: usize| -> Result<Vec<f32>, HfError> {
            if gguf.has_tensor(k) {
                let v = load_gguf_1d_f32_raw(gguf, k)?;
                if v.len() != len {
                    return Err(HfError::InvalidShape(format!(
                        "`{k}` len {} != expected {len}",
                        v.len()
                    )));
                }
                Ok(v)
            } else {
                Ok(vec![0.0f32; len])
            }
        };
        (
            load_or_zero(&qb_key, q_dim)?,
            load_or_zero(&kb_key, kv_dim)?,
            load_or_zero(&vb_key, kv_dim)?,
        )
    } else {
        return Ok(None);
    };

    if let Some(unperm) = meta.rope_unpermute() {
        q_b = unpermute_rope_1d(&q_b, unperm)?;
        k_b = unpermute_rope_1d(&k_b, unperm)?;
    }

    let mut out_u16 = Vec::with_capacity(q_dim + 2 * kv_dim);
    for v in q_b.into_iter().chain(k_b).chain(v_b) {
        out_u16.push(f32_to_f16_bits(v));
    }
    Ok(Some(cast_slice::<u16, u8>(&out_u16).to_vec()))
}

/// Streams, joins precision, and packs `(gate_proj, up_proj)` from `gguf`:
/// - `W4A16G32Asym`: tile-interleaved `[gate_t0, up_t0, ...]` (`TILE_N = 16`).
/// - `Q8_0`: sequential `[gate (0..inter), up (inter..2*inter)]` matching `q8_g128_gate_up_silu_f16`.
pub fn load_gguf_fused_gate_up(
    gguf: &GgufLoader,
    meta: &GgufArchMeta,
    gate_prefix: &str,
    up_prefix: &str,
) -> Result<PackedLinear, HfError> {
    let target_dtype = probe_gguf_gate_up_dtype(gguf, meta, gate_prefix, up_prefix)?;
    let (gn, go, gr, _) = resolve_gguf_tensor_slice(gguf, meta, gate_prefix)?.ok_or_else(|| {
        HfError::MissingAsset(format!("missing GGUF gate tensor `{gate_prefix}`"))
    })?;
    let (un, uo, ur, _) = resolve_gguf_tensor_slice(gguf, meta, up_prefix)?
        .ok_or_else(|| HfError::MissingAsset(format!("missing GGUF up tensor `{up_prefix}`")))?;
    if gr != ur {
        return Err(HfError::InvalidShape(format!(
            "GGUF gate rows ({gr}) != up rows ({ur}) for `{gate_prefix}`"
        )));
    }

    let (g_res, u_res) = rayon::join(
        || stream_resolved_slice(gguf, meta, &gn, go, gr, gr, None, false, target_dtype),
        || stream_resolved_slice(gguf, meta, &un, uo, ur, ur, None, false, target_dtype),
    );
    let (g, u) = (g_res?, u_res?);
    if g.cols() != u.cols() {
        return Err(HfError::InvalidShape(format!(
            "GGUF gate cols ({}) != up cols ({})",
            g.cols(),
            u.cols()
        )));
    }

    match (&g, &u) {
        (
            PackedLinear::W4a16G32Asym {
                rows,
                cols,
                qw: g_qw,
                sc: g_sm,
            },
            PackedLinear::W4a16G32Asym {
                qw: u_qw, sc: u_sm, ..
            },
        ) => {
            let (qw, sc) = interleave_w4a16_g32_asym_gate_up(g_qw, g_sm, u_qw, u_sm, *rows, *cols)?;
            Ok(PackedLinear::W4a16G32Asym {
                rows: 2 * *rows,
                cols: *cols,
                qw,
                sc,
            })
        }
        (PackedLinear::Q8 { .. }, PackedLinear::Q8 { .. }) => concat_packed_linears(&[g, u]),
        _ => unreachable!(),
    }
}

fn load_gguf_1d_f32_raw(gguf: &GgufLoader, gname: &str) -> Result<Vec<f32>, HfError> {
    let info = gguf.tensor_info(gname)?;
    let raw = gguf.read_tensor_bytes(gname)?;
    dequantize_ggml_rows_to_f32(info.ggml_type, &raw, info.total_rows, info.cols, gname)
}

/// Loads a tensor from `gguf` (via canonical HF key or raw GGUF key) as `Vec<f32>` along with its shape.
///
/// Note: GGUF `convert_hf_to_gguf.py` already folds `+1.0` into zero-centered RMSNorm weights, so
/// `load_gguf_norm_f32` intentionally ignores `hf_zero_centered`.
pub fn load_gguf_f32(
    gguf: &GgufLoader,
    meta: &GgufArchMeta,
    key: &str,
) -> Result<(Vec<usize>, Vec<f32>), HfError> {
    let (gname, row_off, rows, _) = resolve_gguf_tensor_slice(gguf, meta, key)?
        .ok_or_else(|| HfError::MissingAsset(format!("missing GGUF tensor for `{key}`")))?;
    let info = gguf.tensor_info(&gname)?;
    let raw = gguf.read_tensor_rows_bytes(&gname, row_off, rows)?;
    let mut vals = dequantize_ggml_rows_to_f32(info.ggml_type, &raw, rows, info.cols, &gname)?;
    if row_off == 0 && rows == info.total_rows {
        vals = untile_gdn_raw_slice(meta, &gname, rows, info.cols, 1, vals)?;
    }
    let shape = if info.dims.len() == 1 {
        vec![info.cols]
    } else {
        vec![rows, info.cols]
    };
    Ok((shape, vals))
}

/// Loads an RMSNorm weight vector from `gguf` as `Vec<f32>` (`+1.0` is already folded in GGUF).
pub fn load_gguf_norm_f32(
    gguf: &GgufLoader,
    meta: &GgufArchMeta,
    key: &str,
) -> Result<Vec<f32>, HfError> {
    Ok(load_gguf_f32(gguf, meta, key)?.1)
}

/// Streams a float/quantized tensor from `gguf` (via canonical HF key or raw GGUF key) into packed
/// IEEE-754 FP16 little-endian bytes (`< 4 MiB` scratch).
pub fn load_gguf_tensor_f16_bytes(
    gguf: &GgufLoader,
    meta: &GgufArchMeta,
    key: &str,
) -> Result<(Vec<usize>, Vec<u8>), HfError> {
    let (gname, row_off, rows, _) = resolve_gguf_tensor_slice(gguf, meta, key)?
        .ok_or_else(|| HfError::MissingAsset(format!("missing GGUF tensor for `{key}`")))?;
    let info = gguf.tensor_info(&gname)?;
    if row_off == 0 && rows == info.total_rows {
        let (shape, bytes) = stream_gguf_tensor_to_f16_bytes(gguf, &gname)?;
        let untiled = untile_gdn_raw_slice(meta, &gname, rows, info.cols, 2, bytes)?;
        return Ok((shape, untiled));
    }
    let raw = gguf.read_tensor_rows_bytes(&gname, row_off, rows)?;
    let vals = dequantize_ggml_rows_to_f32(info.ggml_type, &raw, rows, info.cols, &gname)?;
    let u16s: Vec<u16> = vals.into_par_iter().map(f32_to_f16_bits).collect();
    let shape = if info.dims.len() == 1 {
        vec![info.cols]
    } else {
        vec![rows, info.cols]
    };
    Ok((shape, cast_slice::<u16, u8>(&u16s).to_vec()))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GdnLinearRole {
    InProjQkv,
    InProjZ,
    OutProj,
}

fn classify_gdn_linear_role(
    meta: &GgufArchMeta,
    gname: &str,
) -> Option<(GdnVHeadUntile, GdnLinearRole)> {
    let untile = meta.gdn_v_untile()?;
    let (l, tail) = split_layer_key(gname)?;
    if !meta.config.is_gdn_layer(l as u32) {
        return None;
    }
    let role = match tail {
        "attn_qkv.weight" => GdnLinearRole::InProjQkv,
        "attn_gate.weight" => GdnLinearRole::InProjZ,
        "ssm_out.weight" => GdnLinearRole::OutProj,
        _ => return None,
    };
    Some((untile, role))
}

fn untile_gdn_raw_slice<T: Copy>(
    meta: &GgufArchMeta,
    gname: &str,
    rows: usize,
    cols: usize,
    elem_width: usize,
    vals: Vec<T>,
) -> Result<Vec<T>, HfError> {
    let Some(untile) = meta.gdn_v_untile() else {
        return Ok(vals);
    };
    let Some((l, tail)) = split_layer_key(gname) else {
        return Ok(vals);
    };
    if !meta.config.is_gdn_layer(l as u32) {
        return Ok(vals);
    }
    match tail {
        "ssm_a" | "ssm_a.weight" | "ssm_dt.bias" => untile.untile_v_blocks(&vals, 0, elem_width),
        "ssm_alpha.weight" | "ssm_beta.weight" => {
            untile.untile_v_blocks(&vals, 0, cols * elem_width)
        }
        "attn_gate.weight" => untile.untile_v_blocks(&vals, 0, untile.head_dim * cols * elem_width),
        "attn_qkv.weight" => untile.untile_v_blocks(
            &vals,
            untile.qk_rows() * cols * elem_width,
            untile.head_dim * cols * elem_width,
        ),
        "ssm_out.weight" => untile.untile_row_cols(&vals, rows, elem_width),
        _ => Ok(vals),
    }
}

#[allow(
    clippy::too_many_arguments,
    reason = "Internal GDN linear untiler forwarding resolved slice dimensions and target dtype"
)]
fn stream_gdn_untiled_linear(
    gguf: &GgufLoader,
    meta: &GgufArchMeta,
    gname: &str,
    rows: usize,
    pad_n: usize,
    pad_k_opt: Option<usize>,
    target_dtype: TensorDType,
    untile: GdnVHeadUntile,
    role: GdnLinearRole,
) -> Result<PackedLinear, HfError> {
    match role {
        GdnLinearRole::InProjQkv => {
            let (qk_r, v_r, hd) = (untile.qk_rows(), untile.v_rows(), untile.head_dim);
            if rows != qk_r + v_r || pad_n != rows || !hd.is_multiple_of(16) {
                return Err(HfError::InvalidShape(format!(
                    "GDN `{gname}` rows={rows} (pad_n={pad_n}) != expected qk+v={}",
                    qk_r + v_r
                )));
            }
            let qk_part = stream_resolved_slice(
                gguf,
                meta,
                gname,
                0,
                qk_r,
                qk_r,
                pad_k_opt,
                false,
                target_dtype,
            )?;
            let v_parts: Vec<PackedLinear> = (0..untile.num_v_heads)
                .into_par_iter()
                .map(|hf_vh| {
                    let row_off = qk_r + untile.gguf_vh_for_hf(hf_vh) * hd;
                    stream_resolved_slice(
                        gguf,
                        meta,
                        gname,
                        row_off,
                        hd,
                        hd,
                        pad_k_opt,
                        false,
                        target_dtype,
                    )
                })
                .collect::<Result<Vec<_>, HfError>>()?;
            let mut all = Vec::with_capacity(1 + untile.num_v_heads);
            all.push(qk_part);
            all.extend(v_parts);
            concat_packed_linears(&all)
        }
        GdnLinearRole::InProjZ => {
            let (v_r, hd) = (untile.v_rows(), untile.head_dim);
            if rows != v_r || pad_n != rows || !hd.is_multiple_of(16) {
                return Err(HfError::InvalidShape(format!(
                    "GDN `{gname}` rows={rows} (pad_n={pad_n}) != expected v_dim={v_r}"
                )));
            }
            let v_parts: Vec<PackedLinear> = (0..untile.num_v_heads)
                .into_par_iter()
                .map(|hf_vh| {
                    let row_off = untile.gguf_vh_for_hf(hf_vh) * hd;
                    stream_resolved_slice(
                        gguf,
                        meta,
                        gname,
                        row_off,
                        hd,
                        hd,
                        pad_k_opt,
                        false,
                        target_dtype,
                    )
                })
                .collect::<Result<Vec<_>, HfError>>()?;
            concat_packed_linears(&v_parts)
        }
        GdnLinearRole::OutProj => stream_gguf_ssm_out_untiled_cols(
            gguf,
            gname,
            rows,
            pad_n,
            pad_k_opt,
            target_dtype,
            untile,
        ),
    }
}
