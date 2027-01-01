//! GGUF `general.architecture` metadata inspection, role-level precision rules, unsupported-bias
//! guards, and multi-layer MoE quantization scanning.

use xedeek_core::{
    AttnBias, AttnGateType, ModelConfig, ModelFamily, RopeFreqs, RopeLlama3Params, RopeYarnParams,
    TensorDType, TokenMixerConfig,
};

pub use super::dtype_scan::{
    dense_ggml_target_dtype, dense_ggml_target_dtype_for_family, join_dense_dtype,
    moe_ggml_target_dtype, GgufArchMeta, GGUF_VIRTUAL_LAYER_PREFIX, MAX_GGUF_BLOCK_COUNT,
    MAX_GGUF_EXPERT_COUNT,
};
use super::dtype_scan::{
    kv_u32_or_nonzero_uniform_array, kv_u32_or_uniform_array, probe_gguf_single_moe_layer_dtypes,
    req_arch_u32, req_gguf_moe_inter_and_count, scan_all_moe_layers_expert_dtypes,
    validate_gguf_dense_layer_dtypes, validate_layer_biases, ScannedMoeQuants,
};
use super::extras::{
    populate_gguf_mla_config, populate_gguf_nemotron_h_config, populate_gguf_qwen38_config,
    populate_gguf_qwen4_config, populate_gguf_sigmoid_moe_config, GgufMlaDims,
};
pub use super::extras::{
    probe_gguf_flash_next_extras, probe_gguf_mtp_dhc, GgufFlashNextExtras, GgufMtpDhcTriple,
};
use super::{GgmlType, GgufLoader};
use crate::prequant::MoeQuantMode;
use crate::HfError;

fn parse_gguf_rope_scaling(
    gguf: &GgufLoader,
    arch: &str,
    family: ModelFamily,
) -> Result<(Option<RopeYarnParams>, Option<RopeLlama3Params>), HfError> {
    let stype = gguf.kv_str(&format!("{arch}.rope.scaling.type"));
    let factor = gguf.kv_f32(&format!("{arch}.rope.scaling.factor"));
    let orig_ctx = gguf
        .kv_u32(&format!("{arch}.rope.scaling.orig_ctx_len"))
        .or_else(|| gguf.kv_u32(&format!("{arch}.rope.scaling.original_context_length")));

    match stype {
        Some("yarn") => {
            let f = factor.unwrap_or(if family == ModelFamily::GptOssMoe {
                32.0
            } else {
                1.0
            });
            let beta_fast = gguf
                .kv_f32(&format!("{arch}.rope.scaling.yarn_beta_fast"))
                .unwrap_or(32.0);
            let beta_slow = gguf
                .kv_f32(&format!("{arch}.rope.scaling.yarn_beta_slow"))
                .unwrap_or(1.0);
            let mscale = gguf
                .kv_f32(&format!("{arch}.rope.scaling.yarn_log_multiplier"))
                .filter(|&v| v > 0.0)
                .unwrap_or(1.0);
            let mscale_all_dim = if family == ModelFamily::MlaMoe {
                mscale
            } else {
                0.0
            };
            Ok((
                Some(RopeYarnParams {
                    factor: f,
                    original_max_pos: orig_ctx.unwrap_or(4096),
                    beta_fast,
                    beta_slow,
                    truncate: family != ModelFamily::GptOssMoe,
                    mscale,
                    mscale_all_dim,
                }),
                None,
            ))
        }
        Some("llama3") => {
            let f = factor.unwrap_or(8.0);
            let low_freq = gguf
                .kv_f32(&format!("{arch}.rope.scaling.low_freq_factor"))
                .unwrap_or(1.0);
            let high_freq = gguf
                .kv_f32(&format!("{arch}.rope.scaling.high_freq_factor"))
                .unwrap_or(4.0);
            Ok((
                None,
                Some(RopeLlama3Params {
                    factor: f,
                    low_freq_factor: low_freq,
                    high_freq_factor: high_freq,
                    original_max_position_embeddings: orig_ctx.unwrap_or(8192) as usize,
                }),
            ))
        }
        Some("none") | None => {
            // `convert_hf_to_gguf.py` exports Llama-3.1/3.2/3.3 with `rope_freqs.weight` directly
            // (loaded into `ModelConfig.mixer.rope_freqs`) without setting `rope.scaling.type`.
            if gguf.has_tensor("rope_freqs.weight") {
                return Ok((None, None));
            }
            if let Some(f) = factor.filter(|&f| (f - 1.0).abs() > 1e-5) {
                return Err(HfError::InvalidInput(format!(
                    "GGUF `{arch}.rope.scaling.factor`={f} present without supported `rope.scaling.type` (`yarn` or `llama3`)"
                )));
            }
            Ok((None, None))
        }
        Some("linear") if factor.unwrap_or(1.0) <= 1.0 + 1e-5 => Ok((None, None)),
        Some(other) => Err(HfError::InvalidInput(format!(
            "unsupported GGUF `{arch}.rope.scaling.type` = {other:?} (supported: \"none\", \"yarn\", \"llama3\")"
        ))),
    }
}

fn resolve_gguf_family_defaults(arch: &str) -> Result<(ModelFamily, bool, u32, f32, f32), HfError> {
    match arch {
        "qwen3" | "qwen2" => Ok((ModelFamily::Qwen3Dense, false, 40_960, 1e-6, 1_000_000.0)),
        "llama" => Ok((ModelFamily::Qwen3Dense, true, 131_072, 1e-5, 10_000.0)),
        "qwen3moe" => Ok((ModelFamily::HybridMoe, false, 40_960, 1e-6, 1_000_000.0)),
        "minicpm5_moe" => Ok((ModelFamily::HybridMoe, false, 524_288, 1e-6, 5_000_000.0)),
        "gpt-oss" => Ok((ModelFamily::GptOssMoe, false, 131_072, 1e-5, 150_000.0)),
        "deepseek2" | "glm4moelite" => Ok((ModelFamily::MlaMoe, false, 163_840, 1e-5, 10_000.0)),
        "qwen35" | "qwen3next" => {
            Ok((ModelFamily::Qwen38Dense, false, 262_144, 1e-6, 10_000_000.0))
        }
        "qwen4exp" | "qwen4moe" => Ok((
            ModelFamily::FlashNextMoe,
            false,
            1_048_576,
            1e-6,
            10_000_000.0,
        )),
        "nemotron_h" | "nemotron_h_moe" => {
            Ok((ModelFamily::NemotronH, false, 1_048_576, 1e-5, 0.0))
        }
        "glm4moe" => Err(HfError::InvalidInput(
            "GGUF `general.architecture = \"glm4moe\"` (standard GQA MoE) is unsupported \
             (cannot map to `MlaMoe`, which is exclusively MLA `glm4_moe_lite`)"
                .into(),
        )),
        "qwen35moe" => Err(HfError::InvalidInput(
            "GGUF MoE hybrid GDN architecture \"qwen35moe\" is unsupported by `Qwen38Dense` \
             (dense `qwen35`/`qwen3next` checkpoints only)"
                .into(),
        )),
        other => Err(HfError::InvalidInput(format!(
            "unsupported GGUF `general.architecture` {other:?}"
        ))),
    }
}

fn parse_gguf_vocab_size(gguf: &GgufLoader, arch: &str) -> Result<u32, HfError> {
    if let Ok(emb) = gguf.tensor_info("token_embd.weight") {
        u32::try_from(emb.total_rows)
            .map_err(|_| HfError::InvalidShape("token_embd vocab_size > u32".into()))
    } else if let Some(v) = gguf.kv_u32(&format!("{arch}.vocab_size")) {
        Ok(v)
    } else if let Some(toks) = gguf.kv_str_array("tokenizer.ggml.tokens") {
        u32::try_from(toks.len())
            .map_err(|_| HfError::InvalidShape("tokenizer vocab_size > u32".into()))
    } else {
        Err(HfError::InvalidInput(
            "GGUF missing `token_embd.weight`, `{arch}.vocab_size`, and `tokenizer.ggml.tokens`"
                .into(),
        ))
    }
}

fn parse_gguf_rope_freqs(
    gguf: &GgufLoader,
    raw_rot_dim: u32,
) -> Result<Option<RopeFreqs>, HfError> {
    if !gguf.has_tensor("rope_freqs.weight") {
        return Ok(None);
    }
    let info = gguf.tensor_info("rope_freqs.weight")?;
    let half = (raw_rot_dim as usize) / 2;
    if info.ggml_type != GgmlType::F32
        || info.dims.as_slice() != [half as u64]
        || info.total_rows != 1
        || info.cols != half
    {
        return Err(HfError::InvalidShape(format!(
            "GGUF `rope_freqs.weight` must be 1D F32 [{half}], got {} {:?}",
            info.ggml_type.name(),
            info.dims
        )));
    }
    let raw = gguf.read_tensor_bytes("rope_freqs.weight")?;
    let vals: Vec<f32> = raw
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&b| f32::from_le_bytes(b))
        .collect();
    let freqs = RopeFreqs::new(&vals, raw_rot_dim as usize)
        .map_err(|e| HfError::InvalidInput(format!("invalid GGUF `rope_freqs.weight`: {e}")))?;
    Ok(Some(freqs))
}

fn parse_gguf_mla_dims(gguf: &GgufLoader, arch: &str) -> Result<(GgufMlaDims, u32), HfError> {
    let q_lora_rank =
        kv_u32_or_uniform_array(gguf, &format!("{arch}.attention.q_lora_rank"))?.unwrap_or(0);
    if q_lora_rank == 0 {
        return Err(HfError::InvalidInput(format!(
            "GGUF {arch:?} has `{arch}.attention.q_lora_rank` = 0; legacy un-compressed query MLA \
             (e.g. DeepSeek-V2-Lite) is unsupported by `CompiledEngine` (requires q_lora_rank > 0)"
        )));
    }
    if !q_lora_rank.is_multiple_of(128) {
        return Err(HfError::InvalidInput(format!(
            "GGUF `{arch}.attention.q_lora_rank`={q_lora_rank} must be a multiple of 128"
        )));
    }
    let kv_lora_rank = req_arch_u32(gguf, arch, "attention.kv_lora_rank")?;
    if kv_lora_rank != 512 {
        return Err(HfError::InvalidInput(format!(
            "GGUF `{arch}.attention.kv_lora_rank`={kv_lora_rank}; `CompiledEngine` requires kv_lora_rank=512"
        )));
    }
    let qk_rope_head_dim = gguf
        .kv_u32(&format!("{arch}.rope.dimension_count"))
        .unwrap_or(64);
    if qk_rope_head_dim != 64 {
        return Err(HfError::InvalidInput(format!(
            "GGUF `{arch}.rope.dimension_count`={qk_rope_head_dim}; `CompiledEngine` requires qk_rope_head_dim=64"
        )));
    }
    let key_len_mla = kv_u32_or_uniform_array(gguf, &format!("{arch}.attention.key_length_mla"))?
        .or(kv_u32_or_uniform_array(
            gguf,
            &format!("{arch}.attention.key_length"),
        )?)
        .ok_or_else(|| {
            HfError::InvalidInput(format!(
                "GGUF {arch:?} missing `{arch}.attention.key_length_mla` / `key_length`"
            ))
        })?;
    if key_len_mla <= qk_rope_head_dim || !(key_len_mla - qk_rope_head_dim).is_multiple_of(64) {
        return Err(HfError::InvalidInput(format!(
            "GGUF {arch:?} invalid MLA key_length={key_len_mla} for rope_dim={qk_rope_head_dim} (qk_nope_head_dim must be a positive multiple of 64)"
        )));
    }
    let qk_nope_head_dim = key_len_mla - qk_rope_head_dim;
    let v_head_dim = kv_u32_or_uniform_array(gguf, &format!("{arch}.attention.value_length_mla"))?
        .or(kv_u32_or_uniform_array(
            gguf,
            &format!("{arch}.attention.value_length"),
        )?)
        .ok_or_else(|| {
            HfError::InvalidInput(format!(
                "GGUF {arch:?} missing `{arch}.attention.value_length_mla` / `value_length`"
            ))
        })?;
    if v_head_dim == 0 || !v_head_dim.is_multiple_of(16) {
        return Err(HfError::InvalidInput(format!(
            "GGUF {arch:?} invalid MLA value_length={v_head_dim} (must be a positive multiple of 16)"
        )));
    }
    let head_dim = qk_nope_head_dim + qk_rope_head_dim;
    Ok((
        GgufMlaDims {
            q_lora_rank,
            kv_lora_rank,
            qk_nope_head_dim,
            qk_rope_head_dim,
            v_head_dim,
        },
        head_dim,
    ))
}

struct GgufCoreDims {
    num_hidden_layers: u32,
    hidden_size: u32,
    num_attention_heads: u32,
    num_key_value_heads: u32,
    head_dim: u32,
    full_attn_stride: u32,
    mla: GgufMlaDims,
}

fn parse_gguf_head_dim(
    gguf: &GgufLoader,
    arch: &str,
    family: ModelFamily,
    (num_hidden_layers, hidden_size, num_attention_heads, full_attn_stride): (u32, u32, u32, u32),
) -> Result<(GgufMlaDims, u32), HfError> {
    let (mla, head_dim) = match family {
        ModelFamily::MlaMoe => parse_gguf_mla_dims(gguf, arch)?,
        ModelFamily::Qwen38Dense | ModelFamily::FlashNextMoe => {
            let hd = kv_u32_or_nonzero_uniform_array(
                gguf,
                &format!("{arch}.attention.key_length"),
                num_hidden_layers,
                Some(full_attn_stride),
            )?
            .unwrap_or(256);
            if let Some(val_hd) = kv_u32_or_nonzero_uniform_array(
                gguf,
                &format!("{arch}.attention.value_length"),
                num_hidden_layers,
                Some(full_attn_stride),
            )? {
                if val_hd != hd {
                    return Err(HfError::InvalidInput(format!(
                        "GGUF `{arch}.attention.value_length` ({val_hd}) != `key_length` ({hd})"
                    )));
                }
            }
            (GgufMlaDims::default(), hd)
        }
        ModelFamily::NemotronH => {
            let hd = kv_u32_or_nonzero_uniform_array(
                gguf,
                &format!("{arch}.attention.key_length"),
                num_hidden_layers,
                None,
            )?
            .unwrap_or(128);
            if let Some(val_hd) = kv_u32_or_nonzero_uniform_array(
                gguf,
                &format!("{arch}.attention.value_length"),
                num_hidden_layers,
                None,
            )? {
                if val_hd != hd {
                    return Err(HfError::InvalidInput(format!(
                        "GGUF `{arch}.attention.value_length` ({val_hd}) != `key_length` ({hd})"
                    )));
                }
            }
            (GgufMlaDims::default(), hd)
        }
        _ => {
            let hd = kv_u32_or_uniform_array(gguf, &format!("{arch}.attention.key_length"))?
                .unwrap_or(hidden_size / num_attention_heads.max(1));
            if let Some(val_hd) =
                kv_u32_or_uniform_array(gguf, &format!("{arch}.attention.value_length"))?
            {
                if val_hd != hd {
                    return Err(HfError::InvalidInput(format!(
                        "GGUF `{arch}.attention.value_length` ({val_hd}) != `key_length` ({hd})"
                    )));
                }
            }
            (GgufMlaDims::default(), hd)
        }
    };
    match family {
        ModelFamily::Qwen3Dense | ModelFamily::HybridMoe | ModelFamily::NemotronH
            if head_dim != 128 =>
        {
            return Err(HfError::InvalidInput(format!(
                "GGUF {arch:?} has head_dim={head_dim}; {family:?} requires head_dim=128"
            )));
        }
        ModelFamily::GptOssMoe if head_dim != 64 => {
            return Err(HfError::InvalidInput(format!(
                "GGUF `gpt-oss` requires head_dim=64, got {head_dim}"
            )));
        }
        ModelFamily::Qwen38Dense | ModelFamily::FlashNextMoe if head_dim != 256 => {
            return Err(HfError::InvalidInput(format!(
                "GGUF {arch:?} has head_dim={head_dim}; {family:?} requires head_dim=256"
            )));
        }
        _ => {}
    }
    Ok((mla, head_dim))
}

fn parse_gguf_active_block_count(gguf: &GgufLoader, arch: &str) -> Result<u32, HfError> {
    let raw_block_count = req_arch_u32(gguf, arch, "block_count")?;
    if raw_block_count == 0 || raw_block_count > MAX_GGUF_BLOCK_COUNT.saturating_add(16) {
        return Err(HfError::InvalidInput(format!(
            "GGUF `{arch}.block_count`={raw_block_count} out of supported range 1..={MAX_GGUF_BLOCK_COUNT}"
        )));
    }
    let nextn_layers = gguf
        .kv_u32(&format!("{arch}.nextn_predict_layers"))
        .unwrap_or(0);
    if nextn_layers >= raw_block_count {
        return Err(HfError::InvalidInput(format!(
            "GGUF `{arch}.nextn_predict_layers`={nextn_layers} >= `{arch}.block_count`={raw_block_count}"
        )));
    }
    let num_hidden_layers = raw_block_count - nextn_layers;
    if num_hidden_layers == 0 || num_hidden_layers > MAX_GGUF_BLOCK_COUNT {
        return Err(HfError::InvalidInput(format!(
            "GGUF active `{arch}.block_count`={num_hidden_layers} (raw={raw_block_count}, nextn={nextn_layers}) out of supported range 1..={MAX_GGUF_BLOCK_COUNT}"
        )));
    }
    Ok(num_hidden_layers)
}

fn parse_full_attn_stride(
    gguf: &GgufLoader,
    arch: &str,
    num_hidden_layers: u32,
) -> Result<u32, HfError> {
    let s = gguf
        .kv_u32(&format!("{arch}.full_attention_interval"))
        .unwrap_or(4);
    if s == 0 || s > num_hidden_layers {
        return Err(HfError::InvalidInput(format!(
            "GGUF `{arch}.full_attention_interval`={s} invalid for active block_count={num_hidden_layers}"
        )));
    }
    if let Some(recr) = gguf
        .kv_val(&format!("{arch}.attention.recurrent_layers"))
        .and_then(super::GgufValue::to_bool_vec)
    {
        if recr.len() < num_hidden_layers as usize {
            return Err(HfError::InvalidInput(format!(
                "GGUF `{arch}.attention.recurrent_layers` len {} < block_count {num_hidden_layers}",
                recr.len()
            )));
        }
        for (idx, &is_rec) in recr.iter().take(num_hidden_layers as usize).enumerate() {
            let exp_rec = !((idx as u32) + 1).is_multiple_of(s);
            if is_rec != exp_rec {
                return Err(HfError::InvalidInput(format!(
                    "GGUF `{arch}.attention.recurrent_layers[{idx}]`={is_rec} conflicts with full_attention_interval={s}"
                )));
            }
        }
    }
    Ok(s)
}

fn parse_gguf_core_dims(
    gguf: &GgufLoader,
    arch: &str,
    family: ModelFamily,
) -> Result<GgufCoreDims, HfError> {
    let num_hidden_layers = parse_gguf_active_block_count(gguf, arch)?;
    let opt_expert_count = kv_u32_or_uniform_array(gguf, &format!("{arch}.expert_count"))?;
    if let Some(expert_count) = opt_expert_count {
        if expert_count > MAX_GGUF_EXPERT_COUNT {
            return Err(HfError::InvalidInput(format!(
                "GGUF `{arch}.expert_count`={expert_count} exceeds maximum supported {MAX_GGUF_EXPERT_COUNT}"
            )));
        }
    }
    if family == ModelFamily::Qwen38Dense
        && (opt_expert_count.unwrap_or(0) > 0
            || gguf.has_tensor("blk.0.ffn_gate_exps.weight")
            || gguf.has_tensor("blk.0.ffn_gate_inp.weight"))
    {
        return Err(HfError::InvalidInput(format!(
            "GGUF {arch:?} has MoE routed experts (`expert_count`={:?}), unsupported by dense `Qwen38Dense`",
            opt_expert_count.unwrap_or(0)
        )));
    }
    let full_attn_stride = if matches!(family, ModelFamily::Qwen38Dense | ModelFamily::FlashNextMoe)
    {
        parse_full_attn_stride(gguf, arch, num_hidden_layers)?
    } else {
        0
    };

    let hidden_size = req_arch_u32(gguf, arch, "embedding_length")?;
    let num_attention_heads = if matches!(
        family,
        ModelFamily::Qwen38Dense | ModelFamily::FlashNextMoe | ModelFamily::NemotronH
    ) {
        let key = format!("{arch}.attention.head_count");
        let stride_opt = (family != ModelFamily::NemotronH).then_some(full_attn_stride);
        kv_u32_or_nonzero_uniform_array(gguf, &key, num_hidden_layers, stride_opt)?
            .ok_or_else(|| HfError::InvalidInput(format!("GGUF missing required key `{key}`")))?
    } else {
        req_arch_u32(gguf, arch, "attention.head_count")?
    };
    let num_key_value_heads = match family {
        ModelFamily::MlaMoe => num_attention_heads,
        ModelFamily::Qwen38Dense | ModelFamily::FlashNextMoe => kv_u32_or_nonzero_uniform_array(
            gguf,
            &format!("{arch}.attention.head_count_kv"),
            num_hidden_layers,
            Some(full_attn_stride),
        )?
        .unwrap_or(num_attention_heads),
        ModelFamily::NemotronH => kv_u32_or_nonzero_uniform_array(
            gguf,
            &format!("{arch}.attention.head_count_kv"),
            num_hidden_layers,
            None,
        )?
        .unwrap_or(num_attention_heads),
        _ => kv_u32_or_uniform_array(gguf, &format!("{arch}.attention.head_count_kv"))?
            .unwrap_or(num_attention_heads),
    };
    let (mla, head_dim) = parse_gguf_head_dim(
        gguf,
        arch,
        family,
        (
            num_hidden_layers,
            hidden_size,
            num_attention_heads,
            full_attn_stride,
        ),
    )?;
    if family == ModelFamily::Qwen3Dense {
        if let Some(swa) = gguf
            .kv_u32(&format!("{arch}.attention.sliding_window"))
            .filter(|&w| w > 0)
        {
            return Err(HfError::InvalidInput(format!(
                "Qwen3Dense does not support sliding_window={swa} in {arch:?} GGUF"
            )));
        }
    }
    Ok(GgufCoreDims {
        num_hidden_layers,
        hidden_size,
        num_attention_heads,
        num_key_value_heads,
        head_dim,
        full_attn_stride,
        mla,
    })
}

fn populate_gguf_family_ffn_config(
    gguf: &GgufLoader,
    arch: &str,
    family: ModelFamily,
    dims: &GgufCoreDims,
    has_qkv_bias: bool,
    cfg: &mut ModelConfig,
) -> Result<ScannedMoeQuants, HfError> {
    match family {
        ModelFamily::Qwen3Dense => {
            cfg.intermediate_size = req_arch_u32(gguf, arch, "feed_forward_length")?;
            Ok((
                MoeQuantMode::W4a16G32Asym,
                TensorDType::W4A16G32Asym,
                TensorDType::W4A16G32Asym,
                Vec::new(),
            ))
        }
        ModelFamily::HybridMoe if arch == "minicpm5_moe" => {
            if !gguf.has_tensor("blk.0.attn_gate.weight") {
                return Err(HfError::InvalidInput(
                    "GGUF `minicpm5_moe` missing required `blk.0.attn_gate.weight`".into(),
                ));
            }
            cfg.mixer.attn_gate_type = AttnGateType::Sigmoid;
            populate_gguf_sigmoid_moe_config(gguf, arch, family, 1, 3.66, cfg)
        }
        ModelFamily::HybridMoe => {
            let (moe_inter, num_experts) = req_gguf_moe_inter_and_count(gguf, arch, None)?;
            cfg.intermediate_size = moe_inter;
            let moe = &mut cfg.moe;
            moe.moe_intermediate_size = moe_inter;
            moe.num_experts = num_experts;
            moe.num_experts_per_tok = req_arch_u32(gguf, arch, "expert_used_count")?;
            moe.norm_topk_prob = gguf
                .kv_bool(&format!("{arch}.expert_weights_norm"))
                .unwrap_or(true);
            moe.decoder_sparse_step = 1;
            if gguf
                .kv_u32(&format!("{arch}.expert_shared_count"))
                .unwrap_or(0)
                > 0
                || gguf.has_tensor("blk.0.ffn_gate_shexp.weight")
            {
                return Err(HfError::InvalidInput(format!(
                    "GGUF {arch:?} has shared experts (`ffn_*_shexp`), unsupported by HybridMoeTarget"
                )));
            }
            scan_all_moe_layers_expert_dtypes(
                gguf,
                family,
                0,
                cfg.num_hidden_layers,
                moe.num_experts,
            )
        }
        ModelFamily::GptOssMoe => {
            let (moe_inter, num_experts) = req_gguf_moe_inter_and_count(gguf, arch, Some(32))?;
            cfg.intermediate_size = moe_inter;
            let (m, moe) = (&mut cfg.mixer, &mut cfg.moe);
            moe.moe_intermediate_size = moe_inter;
            moe.num_experts = num_experts;
            moe.num_experts_per_tok = gguf
                .kv_u32(&format!("{arch}.expert_used_count"))
                .unwrap_or(4);
            moe.norm_topk_prob = true;
            moe.decoder_sparse_step = 1;
            moe.uses_bias_router = true;
            moe.swiglu_limit = gguf
                .kv_f32(&format!("{arch}.swiglu_clamp_exp"))
                .or_else(|| gguf.kv_f32(&format!("{arch}.swiglu_limit")))
                .unwrap_or(7.0);
            m.swa_window_size = gguf
                .kv_u32(&format!("{arch}.attention.sliding_window"))
                .unwrap_or(128);
            m.supports_mutable_m1_graph = cfg.head_dim == 64;
            m.global_attn_stride = 2;
            let has_bias = has_qkv_bias || gguf.has_tensor("blk.0.attn_output.bias");
            m.attn_bias = AttnBias::from_flags(has_bias, has_bias);
            scan_all_moe_layers_expert_dtypes(
                gguf,
                family,
                0,
                cfg.num_hidden_layers,
                moe.num_experts,
            )
        }
        ModelFamily::Qwen38Dense => {
            populate_gguf_qwen38_config(gguf, arch, dims.full_attn_stride, cfg)
        }
        ModelFamily::FlashNextMoe => {
            populate_gguf_qwen4_config(gguf, arch, dims.full_attn_stride, cfg)
        }
        ModelFamily::MlaMoe => populate_gguf_mla_config(gguf, arch, &dims.mla, cfg),
        ModelFamily::NemotronH => populate_gguf_nemotron_h_config(gguf, arch, cfg),
        _ => unreachable!(),
    }
}

fn resolve_gguf_rot_and_qk_norm(
    gguf: &GgufLoader,
    arch: &str,
    family: ModelFamily,
    dims: &GgufCoreDims,
    needs_rope_unpermute: bool,
) -> Result<(bool, u32, u32), HfError> {
    if family == ModelFamily::NemotronH {
        // Nemotron-H attention layers are strictly NoPE (ignore unused llama.cpp rope.dimension_count).
        return Ok((false, dims.head_dim, 0));
    }
    let has_qk_norm = match family {
        ModelFamily::MlaMoe => false,
        ModelFamily::Qwen38Dense | ModelFamily::FlashNextMoe => {
            let first_full = dims.full_attn_stride.saturating_sub(1);
            gguf.has_tensor(&format!("blk.{first_full}.attn_q_norm.weight"))
                && gguf.has_tensor(&format!("blk.{first_full}.attn_k_norm.weight"))
        }
        _ => {
            gguf.has_tensor("blk.0.attn_q_norm.weight")
                && gguf.has_tensor("blk.0.attn_k_norm.weight")
        }
    };
    if needs_rope_unpermute && has_qk_norm {
        return Err(HfError::InvalidInput(
            "GGUF checkpoint combines interleaved RoPE (`llama`) with `attn_q_norm`/`attn_k_norm`, which is unsupported"
                .into(),
        ));
    }
    let raw_rot_dim = if family == ModelFamily::MlaMoe {
        dims.mla.qk_rope_head_dim
    } else {
        gguf.kv_u32(&format!("{arch}.rope.dimension_count"))
            .unwrap_or(dims.head_dim)
    };
    if raw_rot_dim == 0 || raw_rot_dim > dims.head_dim || !raw_rot_dim.is_multiple_of(2) {
        return Err(HfError::InvalidInput(format!(
            "invalid GGUF `{arch}.rope.dimension_count`={raw_rot_dim} for head_dim={}",
            dims.head_dim
        )));
    }
    let partial_rotary_dim = if family != ModelFamily::MlaMoe && raw_rot_dim < dims.head_dim {
        raw_rot_dim
    } else {
        0
    };
    if matches!(family, ModelFamily::Qwen38Dense | ModelFamily::FlashNextMoe)
        && partial_rotary_dim != 64
    {
        return Err(HfError::InvalidInput(format!(
            "GGUF {arch:?} has `{arch}.rope.dimension_count`={raw_rot_dim} (partial_rotary_dim={partial_rotary_dim}); \
             {family:?} requires partial_rotary_dim=64"
        )));
    }
    Ok((has_qk_norm, raw_rot_dim, partial_rotary_dim))
}

/// Parses and validates architectural metadata from an open [`GgufLoader`].
pub fn parse_gguf_arch_meta(gguf: &GgufLoader) -> Result<GgufArchMeta, HfError> {
    let arch = gguf
        .kv_str("general.architecture")
        .ok_or_else(|| HfError::InvalidInput("GGUF missing `general.architecture`".into()))?;
    let (family, needs_rope_unpermute, def_max_pos, def_eps, def_theta) =
        resolve_gguf_family_defaults(arch)?;
    let dims = parse_gguf_core_dims(gguf, arch, family)?;

    let vocab_size = parse_gguf_vocab_size(gguf, arch)?;
    let (has_qk_norm, raw_rot_dim, partial_rotary_dim) =
        resolve_gguf_rot_and_qk_norm(gguf, arch, family, &dims, needs_rope_unpermute)?;
    let has_qkv_bias = validate_layer_biases(gguf, arch, family, dims.num_hidden_layers)?;
    let tie_word_embeddings = !gguf.has_tensor("output.weight");
    let (rope_yarn, rope_llama3) = parse_gguf_rope_scaling(gguf, arch, family)?;
    let rope_freqs = parse_gguf_rope_freqs(gguf, raw_rot_dim)?;

    let mut cfg = ModelConfig {
        family,
        num_hidden_layers: dims.num_hidden_layers,
        hidden_size: dims.hidden_size,
        num_attention_heads: dims.num_attention_heads,
        num_key_value_heads: dims.num_key_value_heads,
        head_dim: dims.head_dim,
        vocab_size,
        // Lock `active_lm_head_vocab` to real `vocab_size` so N-padded `0.0` rows never win argmax.
        active_lm_head_vocab: vocab_size,
        max_position_embeddings: gguf
            .kv_u32(&format!("{arch}.context_length"))
            .unwrap_or(def_max_pos),
        rms_norm_eps: gguf
            .kv_f32(&format!("{arch}.attention.layer_norm_rms_epsilon"))
            .unwrap_or(def_eps),
        rope_theta: if family == ModelFamily::NemotronH {
            0.0
        } else {
            gguf.kv_f32(&format!("{arch}.rope.freq_base"))
                .unwrap_or(def_theta)
        },
        tie_word_embeddings,
        mixer: TokenMixerConfig {
            has_qk_norm,
            attn_bias: AttnBias::from_flags(has_qkv_bias, false),
            partial_rotary_dim,
            rope_yarn,
            rope_llama3,
            rope_freqs,
            ..Default::default()
        },
        ..ModelConfig::default()
    };

    let (moe_quant, gu_dtype, dn_dtype, layer_moe_quants) =
        populate_gguf_family_ffn_config(gguf, arch, family, &dims, has_qkv_bias, &mut cfg)?;
    validate_gguf_dense_layer_dtypes(gguf, family, dims.num_hidden_layers)?;

    let mtp_moe_quants = if family == ModelFamily::FlashNextMoe
        && gguf
            .kv_u32(&format!("{arch}.nextn_predict_layers"))
            .unwrap_or(0)
            >= 1
        && gguf.has_tensor(&format!(
            "blk.{}.nextn.eh_proj.weight",
            dims.num_hidden_layers
        )) {
        probe_gguf_single_moe_layer_dtypes(gguf, dims.num_hidden_layers, cfg.moe.num_experts)?
    } else {
        None
    };

    let lm_head_dtype = if family == ModelFamily::GptOssMoe {
        TensorDType::Q8_0
    } else {
        let lm_name = if tie_word_embeddings {
            "token_embd.weight"
        } else {
            "output.weight"
        };
        if let Ok(info) = gguf.tensor_info(lm_name) {
            dense_ggml_target_dtype_for_family(family, info.ggml_type, lm_name)?
        } else {
            TensorDType::Q8_0
        }
    };

    cfg.validate()?;
    Ok(GgufArchMeta {
        arch: arch.to_owned(),
        config: cfg,
        needs_rope_unpermute,
        rot_dim: raw_rot_dim as usize,
        moe_quant,
        lm_head_dtype,
        gu_dtype,
        dn_dtype,
        layer_moe_quants,
        mtp_moe_quants,
    })
}
