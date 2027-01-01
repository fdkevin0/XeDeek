//! Virtual HuggingFace -> GGUF tensor slice resolution, Pass-1 linear dtype probing, and
//! Pass-2 tile-streaming dense linear/fused-QKV/fused-Gate+Up loaders with GDN V-head untiling.

use bytemuck::cast_slice;
use rayon::prelude::*;
use xedeek_core::quant::f32_to_f16_bits;
use xedeek_core::quant::w4a16_g32_asym::interleave_w4a16_g32_asym_gate_up;
use xedeek_core::{TensorDType, WeightQuant};

use super::config::{dense_ggml_target_dtype_for_family, join_dense_dtype, GgufArchMeta};
use super::dequant::{
    dequantize_ggml_rows_to_f32, stream_gguf_linear, stream_gguf_slice_to_f16_bytes,
    stream_gguf_tensor_to_f16_bytes, unpermute_rope_1d, ColMap, GdnVHeadUntile, Q8G128Packer,
    RowMap, W4G32AsymPacker,
};
use super::repack_lowbit::stream_gguf_raw_k256_linear;
use super::GgufLoader;
use crate::load::{concat_packed_linears, PackedLinear};
use crate::quant_ext::DynamicHcPacked;
use crate::HfError;

/// Parsed layer index and relative HF/GGUF suffix from a checkpoint key.
pub(super) fn split_layer_key(key: &str) -> Option<(usize, &str)> {
    for pfx in [
        "model.layers.",
        "model.language_model.layers.",
        "backbone.layers.",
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

/// Layer-key splitter that also maps embedded MTP `mtp.layers.<k>.*` to GGUF `blk.{nl + k}.*`.
pub(super) fn split_layer_key_for_meta<'a>(
    key: &'a str,
    meta: &GgufArchMeta,
) -> Option<(usize, &'a str)> {
    if let Some(rest) = key.strip_prefix("mtp.layers.") {
        let (idx_s, tail) = rest.split_once('.')?;
        let idx = idx_s.parse::<usize>().ok()?;
        return Some((meta.config.num_hidden_layers as usize + idx, tail));
    }
    split_layer_key(key)
}

/// Resolved GGUF tensor row/column slice returned by [`resolve_gguf_tensor_slice`].
pub(super) struct ResolvedGgufSlice {
    pub(super) name: String,
    pub(super) row_off: usize,
    pub(super) rows: usize,
    pub(super) is_qk: bool,
    pub(super) col_map: ColMap,
}

fn whole_gguf_slice(gguf: &GgufLoader, name: String, is_qk: bool) -> Option<ResolvedGgufSlice> {
    gguf.has_tensor(&name).then(|| {
        let rows = gguf.tensor_info(&name).map_or(0, |i| i.total_rows);
        ResolvedGgufSlice {
            name,
            row_off: 0,
            rows,
            is_qk,
            col_map: ColMap::Identity,
        }
    })
}

fn split_or_fused_gguf_slice(
    gguf: &GgufLoader,
    direct: String,
    fused: String,
    row_off: usize,
    rows: usize,
    is_qk: bool,
) -> Result<Option<ResolvedGgufSlice>, HfError> {
    if gguf.has_tensor(&direct) {
        let total_rows = gguf.tensor_info(&direct)?.total_rows;
        return Ok(Some(ResolvedGgufSlice {
            name: direct,
            row_off: 0,
            rows: total_rows,
            is_qk,
            col_map: ColMap::Identity,
        }));
    }
    if gguf.has_tensor(&fused) {
        return Ok(Some(ResolvedGgufSlice {
            name: fused,
            row_off,
            rows,
            is_qk,
            col_map: ColMap::Identity,
        }));
    }
    Ok(None)
}

fn resolve_gguf_layer_tensor_slice(
    gguf: &GgufLoader,
    meta: &GgufArchMeta,
    l: usize,
    tail_clean: &str,
) -> Result<Option<ResolvedGgufSlice>, HfError> {
    let q_dim = meta.config.q_dim() as usize;
    let kv_dim = meta.config.kv_dim() as usize;
    let inter = meta.config.intermediate_size as usize;

    let whole = |suffix: &str| whole_gguf_slice(gguf, format!("blk.{l}.{suffix}"), false);
    match tail_clean {
        "input_layernorm" | "attn_norm" | "norm" => Ok(whole("attn_norm.weight")),
        "post_attention_layernorm" | "ffn_norm" | "post_attention_norm" => {
            Ok(whole("ffn_norm.weight").or_else(|| whole("post_attention_norm.weight")))
        }
        "self_attn.q_norm" | "attn_q_norm" => Ok(whole("attn_q_norm.weight")),
        "self_attn.k_norm" | "attn_k_norm" => Ok(whole("attn_k_norm.weight")),
        "self_attn.q_proj" | "mixer.q_proj" | "attn_q" => split_or_fused_gguf_slice(
            gguf,
            format!("blk.{l}.attn_q.weight"),
            format!("blk.{l}.attn_qkv.weight"),
            0,
            q_dim,
            true,
        ),
        "self_attn.k_proj" | "mixer.k_proj" | "attn_k" => split_or_fused_gguf_slice(
            gguf,
            format!("blk.{l}.attn_k.weight"),
            format!("blk.{l}.attn_qkv.weight"),
            q_dim,
            kv_dim,
            true,
        ),
        "self_attn.v_proj" | "mixer.v_proj" | "attn_v" => split_or_fused_gguf_slice(
            gguf,
            format!("blk.{l}.attn_v.weight"),
            format!("blk.{l}.attn_qkv.weight"),
            q_dim + kv_dim,
            kv_dim,
            false,
        ),
        "self_attn.o_proj" | "mixer.o_proj" | "attn_output" => Ok(whole("attn_output.weight")),
        "self_attn.o_proj.bias" | "attn_output.bias" => Ok(whole("attn_output.bias")),
        "self_attn.sinks" | "attn_sinks" => Ok(whole("attn_sinks.weight")),
        "mlp.gate_proj" | "ffn_gate" => split_or_fused_gguf_slice(
            gguf,
            format!("blk.{l}.ffn_gate.weight"),
            format!("blk.{l}.ffn_gate_up.weight"),
            0,
            inter,
            false,
        ),
        "mlp.up_proj" | "mixer.up_proj" | "ffn_up" => split_or_fused_gguf_slice(
            gguf,
            format!("blk.{l}.ffn_up.weight"),
            format!("blk.{l}.ffn_gate_up.weight"),
            inter,
            inter,
            false,
        ),
        "mlp.down_proj" | "mixer.down_proj" | "ffn_down" => Ok(whole("ffn_down.weight")),
        "mlp.gate" | "mlp.router" | "mixer.gate" | "ffn_gate_inp" => {
            Ok(whole("ffn_gate_inp.weight"))
        }
        "mlp.gate.bias" | "mlp.router.bias" | "ffn_gate_inp.bias" => Ok(whole("ffn_gate_inp.bias")),
        "mlp.gate.e_score_correction_bias"
        | "mixer.gate.e_score_correction_bias"
        | "exp_probs_b.bias"
        | "exp_probs_b" => Ok(whole("exp_probs_b.bias")),
        _ => resolve_gguf_ext_layer_tensor_slice(gguf, meta, l, tail_clean),
    }
}

fn resolve_gguf_ext_layer_tensor_slice(
    gguf: &GgufLoader,
    meta: &GgufArchMeta,
    l: usize,
    tail_clean: &str,
) -> Result<Option<ResolvedGgufSlice>, HfError> {
    let whole = |suffix: &str| whole_gguf_slice(gguf, format!("blk.{l}.{suffix}"), false);
    let fused = |d: &str, f: &str, off: usize, rows: usize| {
        split_or_fused_gguf_slice(
            gguf,
            format!("blk.{l}.{d}"),
            format!("blk.{l}.{f}"),
            off,
            rows,
            false,
        )
    };
    let (qkv_d, v_d, vh) = (
        meta.config.gdn_qkv_dim() as usize,
        meta.config.gdn_v_dim() as usize,
        meta.config.mixer.gdn_num_v_heads as usize,
    );
    let (lr, hc) = (
        meta.config.residual.hc_lowrank as usize,
        meta.config.residual.hc_count as usize,
    );
    match tail_clean {
        // Qwen3.5 / Qwen3-Next / Qwen4 Gated DeltaNet (`linear_attn.*` -> `blk.{l}.ssm_*` / `attn_qkv[_gate]`)
        "linear_attn.in_proj_qkv" | "attn_qkv" => {
            fused("attn_qkv.weight", "attn_qkv_gate.weight", 0, qkv_d)
        }
        "linear_attn.in_proj_z" | "attn_gate" => {
            fused("attn_gate.weight", "attn_qkv_gate.weight", qkv_d, v_d)
        }
        "self_attn.attn_gate" => Ok(whole("attn_gate.weight")),
        "linear_attn.in_proj_b" | "ssm_beta" => {
            fused("ssm_beta.weight", "ssm_beta_alpha.weight", 0, vh)
        }
        "linear_attn.in_proj_a" | "ssm_alpha" => {
            fused("ssm_alpha.weight", "ssm_beta_alpha.weight", vh, vh)
        }
        "linear_attn.conv1d" | "mixer.conv1d" | "ssm_conv1d" => Ok(whole("ssm_conv1d.weight")),
        "mixer.conv1d.bias" | "ssm_conv1d.bias" => Ok(whole("ssm_conv1d.bias")),
        "linear_attn.A_log" | "mixer.A_log" | "mixer.ssm_a" | "ssm_a" => {
            Ok(whole("ssm_a").or_else(|| whole("ssm_a.weight")))
        }
        "mixer.D" | "mixer.ssm_d" | "ssm_d" => Ok(whole("ssm_d").or_else(|| whole("ssm_d.weight"))),
        "linear_attn.dt_bias" | "mixer.dt_bias" | "ssm_dt.bias" | "ssm_dt" => {
            Ok(whole("ssm_dt.bias"))
        }
        "linear_attn.norm" | "mixer.norm" | "ssm_norm" => Ok(whole("ssm_norm.weight")),
        "mixer.in_proj" | "ssm_in" => Ok(whole("ssm_in.weight")),
        "linear_attn.out_proj" | "mixer.out_proj" | "ssm_out" => Ok(whole("ssm_out.weight")),
        // Qwen4 DHC-4 Hyper-Connections (`attn_hyper_connection.*`, `mlp_hyper_connection.*`)
        "attn_hyper_connection.hc_norm" => Ok(whole("hc_attn_norm.weight")),
        "attn_hyper_connection.input_mix_weight_down" => {
            fused("hc_attn_down.weight", "hc_attn_down_inject.weight", 0, lr)
        }
        "attn_hyper_connection.block_inject_weight" => fused(
            "hc_attn_inject.weight",
            "hc_attn_down_inject.weight",
            lr,
            hc,
        ),
        "attn_hyper_connection.input_mix_weight_up" => Ok(whole("hc_attn_up.weight")),
        "mlp_hyper_connection.hc_norm" => Ok(whole("hc_ffn_norm.weight")),
        "mlp_hyper_connection.input_mix_weight_down" => {
            fused("hc_ffn_down.weight", "hc_ffn_down_inject.weight", 0, lr)
        }
        "mlp_hyper_connection.block_inject_weight" => {
            fused("hc_ffn_inject.weight", "hc_ffn_down_inject.weight", lr, hc)
        }
        "mlp_hyper_connection.input_mix_weight_up" => Ok(whole("hc_ffn_up.weight")),
        // Qwen4 QSA Lightning Indexer norms & split Q/K projections
        "self_attn.indexer.q_layernorm" => Ok(whole("indexer.q_norm.weight")),
        "self_attn.indexer.k_layernorm" => Ok(whole("indexer.k_norm.weight")),
        // Qwen4 Layer-1 PLE projections, norms, and causal conv1d
        "ple.key_proj" => Ok(whole("ple_key.weight")),
        "ple.value_proj" => Ok(whole("ple_value.weight")),
        "ple.norm_key" => Ok(whole("ple_norm_key.weight")),
        "ple.norm_query" => Ok(whole("ple_norm_query.weight")),
        "ple.norm_conv" => Ok(whole("ple_norm_conv.weight")),
        "ple.conv1d" => Ok(whole("ple_conv1d.weight")),
        // Shared expert sigmoid gate (`Qwen4` / `FlashNext`)
        "mlp.shared_expert_gate" | "ffn_gate_inp_shexp" => Ok(whole("ffn_gate_inp_shexp.weight")),
        // Unified MLA (`GLM-4.7-Flash` / `DeepSeek-V3`) projections, latent norms & shared experts
        "self_attn.q_a_proj" | "attn_q_a" => Ok(whole("attn_q_a.weight")),
        "self_attn.q_a_layernorm" | "attn_q_a_norm" => Ok(whole("attn_q_a_norm.weight")),
        "self_attn.q_b_proj" | "attn_q_b" => Ok(whole("attn_q_b.weight")),
        "self_attn.kv_a_proj_with_mqa" | "attn_kv_a_mqa" => Ok(whole("attn_kv_a_mqa.weight")),
        "self_attn.kv_a_layernorm" | "attn_kv_a_norm" => Ok(whole("attn_kv_a_norm.weight")),
        "self_attn.k_b_proj" | "attn_k_b" => Ok(whole("attn_k_b.weight")),
        "self_attn.v_b_proj" | "attn_v_b" => Ok(whole("attn_v_b.weight")),
        "self_attn.kv_b_proj" | "attn_kv_b" => Ok(whole("attn_kv_b.weight")),
        "mlp.shared_experts.gate_proj" | "mlp.shared_expert.gate_proj" | "ffn_gate_shexp" => {
            Ok(whole("ffn_gate_shexp.weight"))
        }
        "mlp.shared_experts.up_proj"
        | "mlp.shared_expert.up_proj"
        | "mixer.shared_experts.up_proj"
        | "ffn_up_shexp" => Ok(whole("ffn_up_shexp.weight")),
        "mlp.shared_experts.down_proj"
        | "mlp.shared_expert.down_proj"
        | "mixer.shared_experts.down_proj"
        | "ffn_down_shexp" => Ok(whole("ffn_down_shexp.weight")),
        _ => Ok(None),
    }
}

/// Translates a direct GGUF tensor name or canonical HF tensor name into a [`ResolvedGgufSlice`].
#[expect(
    clippy::too_many_lines,
    reason = "single authoritative HF->GGUF tensor name & slice routing table including embedded MTP"
)]
pub(super) fn resolve_gguf_tensor_slice(
    gguf: &GgufLoader,
    meta: &GgufArchMeta,
    key_or_prefix: &str,
) -> Result<Option<ResolvedGgufSlice>, HfError> {
    let clean = key_or_prefix
        .strip_suffix(".weight")
        .unwrap_or(key_or_prefix);
    let direct_w = format!("{clean}.weight");
    if gguf.has_tensor(key_or_prefix) {
        let info = gguf.tensor_info(key_or_prefix)?;
        let is_qk =
            key_or_prefix.ends_with(".attn_q.weight") || key_or_prefix.ends_with(".attn_k.weight");
        return Ok(Some(ResolvedGgufSlice {
            name: key_or_prefix.to_owned(),
            row_off: 0,
            rows: info.total_rows,
            is_qk,
            col_map: ColMap::Identity,
        }));
    }
    if gguf.has_tensor(&direct_w) {
        let info = gguf.tensor_info(&direct_w)?;
        let is_qk = clean.ends_with(".attn_q") || clean.ends_with(".attn_k");
        return Ok(Some(ResolvedGgufSlice {
            name: direct_w,
            row_off: 0,
            rows: info.total_rows,
            is_qk,
            col_map: ColMap::Identity,
        }));
    }

    match clean {
        "lm_head" | "output" => {
            let target = if gguf.has_tensor("output.weight") {
                "output.weight"
            } else {
                "token_embd.weight"
            };
            return Ok(whole_gguf_slice(gguf, target.to_owned(), false));
        }
        "model.embed_tokens"
        | "model.language_model.embed_tokens"
        | "backbone.embeddings"
        | "embed_tokens"
        | "token_embd" => {
            return Ok(whole_gguf_slice(
                gguf,
                "token_embd.weight".to_owned(),
                false,
            ));
        }
        "model.norm" | "model.language_model.norm" | "backbone.norm_f" | "norm" | "output_norm" => {
            return Ok(whole_gguf_slice(
                gguf,
                "output_norm.weight".to_owned(),
                false,
            ));
        }
        "model.hyper_connection_mixer.hc_norm"
        | "model.language_model.hyper_connection_mixer.hc_norm"
        | "hyper_connection_mixer.hc_norm"
        | "output_hc_norm" => {
            return Ok(whole_gguf_slice(
                gguf,
                "output_hc_norm.weight".to_owned(),
                false,
            ));
        }
        "model.hyper_connection_mixer.input_mix_weight_down"
        | "model.language_model.hyper_connection_mixer.input_mix_weight_down"
        | "hyper_connection_mixer.input_mix_weight_down"
        | "output_hc_down" => {
            return Ok(whole_gguf_slice(
                gguf,
                "output_hc_down.weight".to_owned(),
                false,
            ));
        }
        "model.hyper_connection_mixer.input_mix_weight_up"
        | "model.language_model.hyper_connection_mixer.input_mix_weight_up"
        | "hyper_connection_mixer.input_mix_weight_up"
        | "output_hc_up" => {
            return Ok(whole_gguf_slice(
                gguf,
                "output_hc_up.weight".to_owned(),
                false,
            ));
        }
        // GGUF embedded Qwen4/FlashNext MTP (`blk.{num_hidden_layers}.nextn.*`)
        "mtp.pre_fc_norm_embedding" => {
            let nl = meta.config.num_hidden_layers as usize;
            return Ok(whole_gguf_slice(
                gguf,
                format!("blk.{nl}.nextn.enorm.weight"),
                false,
            ));
        }
        "mtp.pre_fc_norm_hidden" => {
            let nl = meta.config.num_hidden_layers as usize;
            return Ok(whole_gguf_slice(
                gguf,
                format!("blk.{nl}.nextn.hnorm.weight"),
                false,
            ));
        }
        "mtp.fc_embedding" | "mtp.fc_hidden" => {
            let nl = meta.config.num_hidden_layers as usize;
            let name = format!("blk.{nl}.nextn.eh_proj.weight");
            if !gguf.has_tensor(&name) {
                return Ok(None);
            }
            let info = gguf.tensor_info(&name)?;
            let h = meta.config.hidden_size as usize;
            if info.cols != 2 * h {
                return Err(HfError::InvalidShape(format!(
                    "GGUF `{name}` cols={} != 2*hidden_size={}",
                    info.cols,
                    2 * h
                )));
            }
            let col_off = if clean == "mtp.fc_embedding" { 0 } else { h };
            return Ok(Some(ResolvedGgufSlice {
                name,
                row_off: 0,
                rows: info.total_rows,
                is_qk: false,
                col_map: ColMap::Slice { col_off, cols: h },
            }));
        }
        "mtp.hyper_connection_mixer.hc_norm" => {
            let nl = meta.config.num_hidden_layers as usize;
            return Ok(whole_gguf_slice(
                gguf,
                format!("blk.{nl}.nextn.hc_head_norm.weight"),
                false,
            ));
        }
        "mtp.hyper_connection_mixer.input_mix_weight_down" => {
            let nl = meta.config.num_hidden_layers as usize;
            return Ok(whole_gguf_slice(
                gguf,
                format!("blk.{nl}.nextn.hc_head_down.weight"),
                false,
            ));
        }
        "mtp.hyper_connection_mixer.input_mix_weight_up" => {
            let nl = meta.config.num_hidden_layers as usize;
            return Ok(whole_gguf_slice(
                gguf,
                format!("blk.{nl}.nextn.hc_head_up.weight"),
                false,
            ));
        }
        _ => {}
    }

    let Some((l, tail)) = split_layer_key_for_meta(key_or_prefix, meta) else {
        return Ok(None);
    };
    let tail_clean = tail.strip_suffix(".weight").unwrap_or(tail);
    resolve_gguf_layer_tensor_slice(gguf, meta, l, tail_clean)
}

/// Returns `true` if `key` (canonical HF key or raw GGUF key) is present in `gguf`.
#[must_use]
pub fn gguf_has_virtual_key(gguf: &GgufLoader, meta: &GgufArchMeta, key: &str) -> bool {
    if gguf.has_tensor(key) {
        return true;
    }
    if let Some((l, tail)) = split_layer_key_for_meta(key, meta) {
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
            "self_attn.indexer.index_qk_proj" | "self_attn.indexer.index_qk_proj.weight" => {
                return gguf.has_tensor(&format!("blk.{l}.indexer.q_proj.weight"))
                    && gguf.has_tensor(&format!("blk.{l}.indexer.k_proj.weight"));
            }
            _ => {}
        }
    }
    resolve_gguf_tensor_slice(gguf, meta, key)
        .ok()
        .flatten()
        .is_some()
}

fn split_indexer_qk_layer(key: &str, meta: &GgufArchMeta) -> Option<usize> {
    let (l, tail) = split_layer_key_for_meta(key, meta)?;
    let clean = tail.strip_suffix(".weight").unwrap_or(tail);
    (clean == "self_attn.indexer.index_qk_proj").then_some(l)
}

fn is_native_k256_dense(dt: TensorDType) -> bool {
    WeightQuant::from_tensor_dtype(dt).is_ok() && dt.quant_spec().is_some_and(|s| s.k_align >= 256)
}

fn align_gguf_dense_target(dt: TensorDType, cols: usize) -> TensorDType {
    let Some(spec) = dt.quant_spec() else {
        return dt;
    };
    let q8_align = TensorDType::Q8_0.quant_spec().map_or(128, |s| s.k_align);
    if is_native_k256_dense(dt) && !cols.is_multiple_of(spec.k_align) {
        if cols.is_multiple_of(q8_align) {
            TensorDType::Q8_0
        } else {
            TensorDType::F16
        }
    } else if matches!(dt, TensorDType::Q8_0) && !cols.is_multiple_of(spec.k_align) {
        TensorDType::F16
    } else {
        dt
    }
}

/// Probes the target [`TensorDType`] of a single dense linear projection in `gguf` (zero payload read).
pub fn probe_gguf_linear_dtype(
    gguf: &GgufLoader,
    meta: &GgufArchMeta,
    prefix: &str,
) -> Result<TensorDType, HfError> {
    if let Some(l) = split_indexer_qk_layer(prefix, meta) {
        let qk = format!("blk.{l}.indexer.q_proj.weight");
        let kk = format!("blk.{l}.indexer.k_proj.weight");
        let dq = dense_ggml_target_dtype_for_family(
            meta.config.family,
            gguf.tensor_info(&qk)?.ggml_type,
            &qk,
        )?;
        let dk = dense_ggml_target_dtype_for_family(
            meta.config.family,
            gguf.tensor_info(&kk)?.ggml_type,
            &kk,
        )?;
        return Ok(join_dense_dtype(dq, dk));
    }
    let slice = resolve_gguf_tensor_slice(gguf, meta, prefix)?.ok_or_else(|| {
        HfError::MissingAsset(format!("missing GGUF linear tensor for `{prefix}`"))
    })?;
    let info = gguf.tensor_info(&slice.name)?;
    let eff_cols = match slice.col_map {
        ColMap::Slice { cols, .. } => cols,
        _ => info.cols,
    };
    let dt = align_gguf_dense_target(
        dense_ggml_target_dtype_for_family(meta.config.family, info.ggml_type, &slice.name)?,
        eff_cols,
    );
    if is_native_k256_dense(dt)
        && matches!(
            classify_gdn_linear_role(meta, &slice),
            Some((_, GdnLinearRole::OutProj))
        )
    {
        return Ok(TensorDType::Q8_0);
    }
    Ok(dt)
}

/// Probes the target [`TensorDType`] of a fused `(Q, K, V)` projection in `gguf`, joining mixed
/// dtypes (e.g. `Q4_K` Q/K + `Q6_K` V) to `Q8_0` and promoting bias-carrying `W4A16G32Asym`
/// layers to `Q8_0` (while keeping native `Q6K`/`Q5K`/`Q8_0`/`F16`, which support bias natively).
pub fn probe_gguf_qkv_dtype(
    gguf: &GgufLoader,
    meta: &GgufArchMeta,
    q_prefix: &str,
    k_prefix: &str,
    v_prefix: &str,
) -> Result<TensorDType, HfError> {
    let dq = probe_gguf_linear_dtype(gguf, meta, q_prefix)?;
    let dk = probe_gguf_linear_dtype(gguf, meta, k_prefix)?;
    let dv = probe_gguf_linear_dtype(gguf, meta, v_prefix)?;
    let joined = join_dense_dtype(join_dense_dtype(dq, dk), dv);
    let has_bias = if let Some((l, _)) = split_layer_key(q_prefix) {
        gguf.has_tensor(&format!("blk.{l}.attn_q.bias"))
            || gguf.has_tensor(&format!("blk.{l}.attn_k.bias"))
            || gguf.has_tensor(&format!("blk.{l}.attn_v.bias"))
            || gguf.has_tensor(&format!("blk.{l}.attn_qkv.bias"))
    } else {
        meta.config.mixer.attn_bias.has_qkv()
    };
    if has_bias && matches!(joined, TensorDType::W4A16G32Asym) {
        return Ok(TensorDType::Q8_0);
    }
    Ok(joined)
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

pub(super) fn stream_resolved_slice_with_col_map(
    gguf: &GgufLoader,
    meta: &GgufArchMeta,
    slice: &ResolvedGgufSlice,
    pad_n: usize,
    pad_k_opt: Option<usize>,
    col_map: ColMap,
    target_dtype: TensorDType,
) -> Result<PackedLinear, HfError> {
    let eff_col_map = if col_map == ColMap::Identity {
        slice.col_map
    } else {
        col_map
    };
    let row_map = RowMap::from_rope(if slice.is_qk {
        meta.rope_unpermute()
    } else {
        None
    });
    stream_slice_with_maps(
        gguf,
        &slice.name,
        (slice.row_off, slice.rows),
        (pad_n, pad_k_opt),
        (row_map, eff_col_map),
        target_dtype,
    )
}

fn stream_slice_with_maps(
    gguf: &GgufLoader,
    name: &str,
    row_slice: (usize, usize),
    (pad_n, pad_k_opt): (usize, Option<usize>),
    (row_map, col_map): (RowMap<'_>, ColMap),
    target_dtype: TensorDType,
) -> Result<PackedLinear, HfError> {
    match target_dtype {
        TensorDType::W4A16G32Asym => stream_gguf_linear(
            gguf,
            name,
            row_slice,
            (pad_n, None),
            (row_map, col_map),
            W4G32AsymPacker,
        ),
        TensorDType::Q8_0 => stream_gguf_linear(
            gguf,
            name,
            row_slice,
            (pad_n, pad_k_opt),
            (row_map, col_map),
            Q8G128Packer,
        ),
        dt if is_native_k256_dense(dt) => {
            if matches!(col_map, ColMap::GdnVUntile(_)) || pad_k_opt.is_some() {
                return stream_gguf_linear(
                    gguf,
                    name,
                    row_slice,
                    (pad_n, pad_k_opt),
                    (row_map, col_map),
                    Q8G128Packer,
                );
            }
            stream_gguf_raw_k256_linear(gguf, name, row_slice, pad_n, (row_map, col_map), dt)
        }
        TensorDType::F16 => {
            let (cols, weights) =
                stream_gguf_slice_to_f16_bytes(gguf, name, row_slice, pad_n, (row_map, col_map))?;
            Ok(PackedLinear::F16 {
                rows: pad_n,
                cols,
                weights,
            })
        }
        other => Err(HfError::UnsupportedDtype(format!(
            "unsupported GGUF dense target dtype {other:?} for `{name}`"
        ))),
    }
}

/// Zero-float (when `output.weight` is `Q5_K`/`Q6_K`/`IQ4_XS`/`Q3_K`/`IQ3_*`/`Q4_K`/`Q4_0`/`Q4_1`)
/// pruned LM head extractor for GGUF embedded MTP speculative drafters.
pub fn extract_pruned_gguf_lm_head(
    gguf: &GgufLoader,
    meta: &GgufArchMeta,
    row_ids: &[u32],
) -> Result<PackedLinear, HfError> {
    let name = if gguf.has_tensor("output.weight") {
        "output.weight"
    } else {
        "token_embd.weight"
    };
    let info = gguf.tensor_info(name)?;
    let target = dense_ggml_target_dtype_for_family(meta.config.family, info.ggml_type, name)?;
    let pad_n = row_ids.len().next_multiple_of(16);
    stream_slice_with_maps(
        gguf,
        name,
        (0, row_ids.len()),
        (pad_n, None),
        (RowMap::Gather(row_ids), ColMap::Identity),
        target,
    )
}

pub(super) fn stream_resolved_slice(
    gguf: &GgufLoader,
    meta: &GgufArchMeta,
    slice: &ResolvedGgufSlice,
    pad_n: usize,
    pad_k_opt: Option<usize>,
    target_dtype: TensorDType,
) -> Result<PackedLinear, HfError> {
    stream_resolved_slice_with_col_map(
        gguf,
        meta,
        slice,
        pad_n,
        pad_k_opt,
        ColMap::Identity,
        target_dtype,
    )
}

fn load_gguf_linear_inner(
    gguf: &GgufLoader,
    meta: &GgufArchMeta,
    prefix: &str,
    pad_k_opt: Option<usize>,
    explicit_target: Option<TensorDType>,
) -> Result<PackedLinear, HfError> {
    if let Some(l) = split_indexer_qk_layer(prefix, meta) {
        let target_dtype = match (explicit_target, pad_k_opt) {
            (Some(dt), _) => dt,
            (None, Some(_)) => TensorDType::Q8_0,
            (None, None) => probe_gguf_linear_dtype(gguf, meta, prefix)?,
        };
        let qk = format!("blk.{l}.indexer.q_proj.weight");
        let kk = format!("blk.{l}.indexer.k_proj.weight");
        let q_slice = ResolvedGgufSlice {
            rows: gguf.tensor_info(&qk)?.total_rows,
            name: qk,
            row_off: 0,
            is_qk: false,
            col_map: ColMap::Identity,
        };
        let k_slice = ResolvedGgufSlice {
            rows: gguf.tensor_info(&kk)?.total_rows,
            name: kk,
            row_off: 0,
            is_qk: false,
            col_map: ColMap::Identity,
        };
        let (q_res, k_res) = rayon::join(
            || stream_resolved_slice(gguf, meta, &q_slice, q_slice.rows, pad_k_opt, target_dtype),
            || stream_resolved_slice(gguf, meta, &k_slice, k_slice.rows, pad_k_opt, target_dtype),
        );
        return concat_packed_linears(&[q_res?, k_res?]);
    }
    let slice = resolve_gguf_tensor_slice(gguf, meta, prefix)?.ok_or_else(|| {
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
    let pad_n = if is_lm_head && meta.config.family != xedeek_core::ModelFamily::FlashNextMoe {
        slice.rows.next_multiple_of(64)
    } else {
        slice.rows
    };
    let info = gguf.tensor_info(&slice.name)?;
    let eff_cols = match slice.col_map {
        ColMap::Slice { cols, .. } => cols,
        _ => info.cols,
    };
    let raw_target = match (explicit_target, pad_k_opt) {
        (Some(dt), _) => align_gguf_dense_target(dt, eff_cols),
        (None, Some(_)) => TensorDType::Q8_0,
        (None, None) => align_gguf_dense_target(
            dense_ggml_target_dtype_for_family(meta.config.family, info.ggml_type, &slice.name)?,
            eff_cols,
        ),
    };
    if let Some((untile, role)) = classify_gdn_linear_role(meta, &slice) {
        let target_dtype = if role == GdnLinearRole::OutProj && is_native_k256_dense(raw_target) {
            TensorDType::Q8_0
        } else {
            raw_target
        };
        return stream_gdn_untiled_linear(
            gguf,
            meta,
            &slice,
            (pad_n, pad_k_opt, target_dtype),
            untile,
            role,
        );
    }
    stream_resolved_slice(gguf, meta, &slice, pad_n, pad_k_opt, raw_target)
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
    load_gguf_linear_inner(gguf, meta, prefix, pad_k_opt, None)
}

/// Streams and packs a single dense linear projection from `gguf` into an explicit `target_dtype`
/// (e.g. promoting `Q4_K` `attn_k` to `Q8_0` when joining a mixed `Q4_K`/`Q6_K` Full-Attn QKV block).
pub fn load_gguf_linear_with_target(
    gguf: &GgufLoader,
    meta: &GgufArchMeta,
    prefix: &str,
    target_dtype: TensorDType,
) -> Result<PackedLinear, HfError> {
    load_gguf_linear_inner(gguf, meta, prefix, None, Some(target_dtype))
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
    let mut q_slice = resolve_gguf_tensor_slice(gguf, meta, q_prefix)?
        .ok_or_else(|| HfError::MissingAsset(format!("missing GGUF Q tensor `{q_prefix}`")))?;
    let mut k_slice = resolve_gguf_tensor_slice(gguf, meta, k_prefix)?
        .ok_or_else(|| HfError::MissingAsset(format!("missing GGUF K tensor `{k_prefix}`")))?;
    let mut v_slice = resolve_gguf_tensor_slice(gguf, meta, v_prefix)?
        .ok_or_else(|| HfError::MissingAsset(format!("missing GGUF V tensor `{v_prefix}`")))?;
    q_slice.is_qk = true;
    k_slice.is_qk = true;
    v_slice.is_qk = false;

    let (q, (k, v)) = rayon::join(
        || stream_resolved_slice(gguf, meta, &q_slice, q_slice.rows, pad_k_opt, target_dtype),
        || {
            rayon::join(
                || {
                    stream_resolved_slice(
                        gguf,
                        meta,
                        &k_slice,
                        k_slice.rows,
                        pad_k_opt,
                        target_dtype,
                    )
                },
                || {
                    stream_resolved_slice(
                        gguf,
                        meta,
                        &v_slice,
                        v_slice.rows,
                        pad_k_opt,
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
    let mut g_slice = resolve_gguf_tensor_slice(gguf, meta, gate_prefix)?.ok_or_else(|| {
        HfError::MissingAsset(format!("missing GGUF gate tensor `{gate_prefix}`"))
    })?;
    let mut u_slice = resolve_gguf_tensor_slice(gguf, meta, up_prefix)?
        .ok_or_else(|| HfError::MissingAsset(format!("missing GGUF up tensor `{up_prefix}`")))?;
    g_slice.is_qk = false;
    u_slice.is_qk = false;
    if g_slice.rows != u_slice.rows {
        return Err(HfError::InvalidShape(format!(
            "GGUF gate rows ({}) != up rows ({}) for `{gate_prefix}`",
            g_slice.rows, u_slice.rows
        )));
    }

    let (g_res, u_res) = rayon::join(
        || stream_resolved_slice(gguf, meta, &g_slice, g_slice.rows, None, target_dtype),
        || stream_resolved_slice(gguf, meta, &u_slice, u_slice.rows, None, target_dtype),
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
        (PackedLinear::Q8 { .. }, PackedLinear::Q8 { .. })
        | (PackedLinear::F16 { .. }, PackedLinear::F16 { .. })
        | (PackedLinear::Q6k { .. }, PackedLinear::Q6k { .. })
        | (PackedLinear::Q5k { .. }, PackedLinear::Q5k { .. })
        | (PackedLinear::LowBit { .. }, PackedLinear::LowBit { .. }) => {
            concat_packed_linears(&[g, u])
        }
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
    let slice = resolve_gguf_tensor_slice(gguf, meta, key)?
        .ok_or_else(|| HfError::MissingAsset(format!("missing GGUF tensor for `{key}`")))?;
    let info = gguf.tensor_info(&slice.name)?;
    let raw = gguf.read_tensor_rows_bytes(&slice.name, slice.row_off, slice.rows)?;
    let mut vals =
        dequantize_ggml_rows_to_f32(info.ggml_type, &raw, slice.rows, info.cols, &slice.name)?;
    vals = untile_gdn_raw_slice(meta, &slice, info.cols, 1, vals)?;
    let shape = if info.dims.len() == 1 {
        vec![info.cols]
    } else {
        vec![slice.rows, info.cols]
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
    let slice = resolve_gguf_tensor_slice(gguf, meta, key)?
        .ok_or_else(|| HfError::MissingAsset(format!("missing GGUF tensor for `{key}`")))?;
    let info = gguf.tensor_info(&slice.name)?;
    if slice.row_off == 0 && slice.rows == info.total_rows {
        let (shape, bytes) = stream_gguf_tensor_to_f16_bytes(gguf, &slice.name)?;
        let untiled = untile_gdn_raw_slice(meta, &slice, info.cols, 2, bytes)?;
        return Ok((shape, untiled));
    }
    let raw = gguf.read_tensor_rows_bytes(&slice.name, slice.row_off, slice.rows)?;
    let vals =
        dequantize_ggml_rows_to_f32(info.ggml_type, &raw, slice.rows, info.cols, &slice.name)?;
    let mut u16s: Vec<u16> = vals.into_par_iter().map(f32_to_f16_bits).collect();
    u16s = untile_gdn_raw_slice(meta, &slice, info.cols, 1, u16s)?;
    let shape = if info.dims.len() == 1 {
        vec![info.cols]
    } else {
        vec![slice.rows, info.cols]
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
    slice: &ResolvedGgufSlice,
) -> Option<(GdnVHeadUntile, GdnLinearRole)> {
    let untile = meta.gdn_v_untile()?;
    let (l, tail) = split_layer_key(&slice.name)?;
    if !meta.config.is_gdn_layer(l as u32) {
        return None;
    }
    let role = match tail {
        "attn_qkv.weight" if slice.row_off == 0 => GdnLinearRole::InProjQkv,
        "attn_gate.weight" if slice.row_off == 0 => GdnLinearRole::InProjZ,
        "attn_qkv_gate.weight"
            if slice.row_off == 0 && slice.rows == untile.qk_rows() + untile.v_rows() =>
        {
            GdnLinearRole::InProjQkv
        }
        "attn_qkv_gate.weight"
            if slice.row_off == untile.qk_rows() + untile.v_rows()
                && slice.rows == untile.v_rows() =>
        {
            GdnLinearRole::InProjZ
        }
        "ssm_out.weight" if slice.row_off == 0 => GdnLinearRole::OutProj,
        _ => return None,
    };
    Some((untile, role))
}

fn untile_gdn_raw_slice<T: Copy>(
    meta: &GgufArchMeta,
    slice: &ResolvedGgufSlice,
    cols: usize,
    elem_width: usize,
    vals: Vec<T>,
) -> Result<Vec<T>, HfError> {
    let Some(untile) = meta.gdn_v_untile() else {
        return Ok(vals);
    };
    let Some((l, tail)) = split_layer_key(&slice.name) else {
        return Ok(vals);
    };
    if !meta.config.is_gdn_layer(l as u32) {
        return Ok(vals);
    }
    match tail {
        "ssm_a" | "ssm_a.weight" | "ssm_dt.bias" if slice.row_off == 0 => {
            untile.untile_v_blocks(&vals, 0, elem_width)
        }
        "ssm_alpha.weight" | "ssm_beta.weight" if slice.row_off == 0 => {
            untile.untile_v_blocks(&vals, 0, cols * elem_width)
        }
        "ssm_beta_alpha.weight" if slice.rows == untile.num_v_heads => {
            untile.untile_v_blocks(&vals, 0, cols * elem_width)
        }
        "attn_gate.weight" if slice.row_off == 0 => {
            untile.untile_v_blocks(&vals, 0, untile.head_dim * cols * elem_width)
        }
        "attn_qkv.weight" if slice.row_off == 0 => untile.untile_v_blocks(
            &vals,
            untile.qk_rows() * cols * elem_width,
            untile.head_dim * cols * elem_width,
        ),
        "ssm_out.weight" if slice.row_off == 0 => {
            untile.untile_row_cols(&vals, slice.rows, elem_width)
        }
        _ => Ok(vals),
    }
}

fn stream_gdn_v_head_parts(
    gguf: &GgufLoader,
    meta: &GgufArchMeta,
    gname: &str,
    base_off: usize,
    pad_k_opt: Option<usize>,
    target_dtype: TensorDType,
    untile: GdnVHeadUntile,
) -> Result<Vec<PackedLinear>, HfError> {
    let hd = untile.head_dim;
    (0..untile.num_v_heads)
        .into_par_iter()
        .map(|hf_vh| {
            let slice = ResolvedGgufSlice {
                name: gname.to_owned(),
                row_off: base_off + untile.gguf_vh_for_hf(hf_vh) * hd,
                rows: hd,
                is_qk: false,
                col_map: ColMap::Identity,
            };
            stream_resolved_slice(gguf, meta, &slice, hd, pad_k_opt, target_dtype)
        })
        .collect()
}

fn stream_gdn_untiled_linear(
    gguf: &GgufLoader,
    meta: &GgufArchMeta,
    slice: &ResolvedGgufSlice,
    (pad_n, pad_k_opt, target_dtype): (usize, Option<usize>, TensorDType),
    untile: GdnVHeadUntile,
    role: GdnLinearRole,
) -> Result<PackedLinear, HfError> {
    let gname = &slice.name;
    let rows = slice.rows;
    match role {
        GdnLinearRole::InProjQkv => {
            let (qk_r, v_r, hd) = (untile.qk_rows(), untile.v_rows(), untile.head_dim);
            if rows != qk_r + v_r || pad_n != rows || !hd.is_multiple_of(16) {
                return Err(HfError::InvalidShape(format!(
                    "GDN `{gname}` rows={rows} (pad_n={pad_n}) != expected qk+v={}",
                    qk_r + v_r
                )));
            }
            let qk_slice = ResolvedGgufSlice {
                name: gname.to_owned(),
                row_off: slice.row_off,
                rows: qk_r,
                is_qk: false,
                col_map: ColMap::Identity,
            };
            let qk_part =
                stream_resolved_slice(gguf, meta, &qk_slice, qk_r, pad_k_opt, target_dtype)?;
            let v_parts = stream_gdn_v_head_parts(
                gguf,
                meta,
                gname,
                slice.row_off + qk_r,
                pad_k_opt,
                target_dtype,
                untile,
            )?;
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
            let v_parts = stream_gdn_v_head_parts(
                gguf,
                meta,
                gname,
                slice.row_off,
                pad_k_opt,
                target_dtype,
                untile,
            )?;
            concat_packed_linears(&v_parts)
        }
        GdnLinearRole::OutProj => stream_resolved_slice_with_col_map(
            gguf,
            meta,
            slice,
            pad_n,
            pad_k_opt,
            ColMap::GdnVUntile(untile),
            target_dtype,
        ),
    }
}

/// Loads one Dynamic Hyper-Connections (`hc = 4`) block from `gguf` into [`DynamicHcPacked`].
pub fn load_gguf_dynamic_hc(
    gguf: &GgufLoader,
    meta: &GgufArchMeta,
    prefix: &str,
    target_dtype: TensorDType,
    has_inject: bool,
) -> Result<DynamicHcPacked, HfError> {
    let down_key = format!("{prefix}.input_mix_weight_down");
    let up_key = format!("{prefix}.input_mix_weight_up");
    let inject_key = format!("{prefix}.block_inject_weight");
    let down_slice = resolve_gguf_tensor_slice(gguf, meta, &down_key)?
        .ok_or_else(|| HfError::MissingAsset(format!("missing GGUF DHC down `{down_key}`")))?;
    let up_slice = resolve_gguf_tensor_slice(gguf, meta, &up_key)?
        .ok_or_else(|| HfError::MissingAsset(format!("missing GGUF DHC up `{up_key}`")))?;
    let (lr, h) = (down_slice.rows, gguf.tensor_info(&down_slice.name)?.cols);
    let (uh, ulr) = (up_slice.rows, gguf.tensor_info(&up_slice.name)?.cols);
    if lr != ulr || h != uh {
        return Err(HfError::InvalidShape(format!(
            "GGUF DHC `{prefix}` incompatible down [{lr}, {h}] vs up [{uh}, {ulr}]"
        )));
    }
    let up_k_pad = match target_dtype {
        TensorDType::Q8_0 => {
            lr.next_multiple_of(target_dtype.quant_spec().map_or(128, |s| s.k_align))
        }
        _ => lr,
    };
    let (down_res, up_res) = rayon::join(
        || stream_resolved_slice(gguf, meta, &down_slice, lr, None, target_dtype),
        || {
            stream_resolved_slice(
                gguf,
                meta,
                &up_slice,
                uh,
                (up_k_pad != lr).then_some(up_k_pad),
                target_dtype,
            )
        },
    );
    let (down_p, up_p) = (down_res?, up_res?);
    let inject_f16 = has_inject
        .then(|| load_gguf_tensor_f16_bytes(gguf, meta, &inject_key).map(|(_, b)| b))
        .transpose()?;
    Ok(DynamicHcPacked {
        dtype: down_p.dtype(),
        lowrank: lr,
        up_k_pad,
        down_qw: down_p.qweight_bytes().to_vec(),
        down_sc: down_p.scale_bytes().to_vec(),
        up_qw: up_p.qweight_bytes().to_vec(),
        up_sc: up_p.scale_bytes().to_vec(),
        inject_f16,
    })
}
