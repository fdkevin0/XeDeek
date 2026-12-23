//! GGUF `general.architecture` metadata inspection, role-level precision rules, unsupported-bias
//! guards, multi-layer MoE quantization scanning, and virtual HF -> GGUF tensor resolution.

use bytemuck::cast_slice;
use rayon::prelude::*;
use xedeek_core::quant::f32_to_f16_bits;
use xedeek_core::quant::w4a16_g32_asym::interleave_w4a16_g32_asym_gate_up;
use xedeek_core::{
    ModelConfig, ModelFamily, RopeFreqs, RopeLlama3Params, RopeYarnParams, TensorDType,
};

use super::dequant::{
    dequantize_ggml_rows_to_f32, stream_gguf_linear_to_q8_g128,
    stream_gguf_linear_to_w4a16_g32_asym, stream_gguf_tensor_to_f16_bytes, unpermute_rope_1d,
    RopeRowUnpermute,
};
use super::{GgmlType, GgufLoader};
use crate::load::{concat_packed_linears, PackedLinear};
use crate::prequant::MoeQuantMode;
use crate::HfError;

/// Canonical virtual layer prefix emitted in `HfDirManifest::layer_prefix` for GGUF checkpoints
/// so engine loaders work uniformly across Safetensors and GGUF.
pub const GGUF_VIRTUAL_LAYER_PREFIX: &str = "model.layers.";
/// Maximum supported transformer layer count in GGUF metadata (`1..=1024`).
pub const MAX_GGUF_BLOCK_COUNT: u32 = 1024;
/// Maximum supported routed MoE expert count per layer in GGUF metadata (`0..=4096`).
pub const MAX_GGUF_EXPERT_COUNT: u32 = 4096;

/// Architectural and RoPE permutation metadata derived from a GGUF header.
#[derive(Debug, Clone, PartialEq)]
pub struct GgufArchMeta {
    /// Upstream `general.architecture` string (`"qwen3"`, `"qwen2"`, `"qwen3moe"`, `"llama"`, `"gpt-oss"`).
    pub arch: String,
    /// Validated XeDeek runtime model configuration.
    pub config: ModelConfig,
    /// Whether `attn_q` and `attn_k` rows require interleaved -> NeoX RoPE un-permutation (`"llama"`).
    pub needs_rope_unpermute: bool,
    /// Effective rotary width per head (`partial_rotary_dim` if `< head_dim` and `> 0`, else `head_dim`).
    pub rot_dim: usize,
    /// Effective routed MoE quantization mode (`W4a16G32Asym` for `HybridMoe`).
    pub moe_quant: MoeQuantMode,
    /// Effective `lm_head` packed dtype (`W4A16G32Asym` or `Q8_0`).
    pub lm_head_dtype: TensorDType,
    /// Effective routed MoE `gate_up` dtype (`Mxfp4G32` for `gpt-oss`, `W4A16G32Asym` otherwise).
    pub gu_dtype: TensorDType,
    /// Effective routed MoE `down` dtype (`Mxfp4G32` for `gpt-oss`, `W4A16G32Asym` otherwise).
    pub dn_dtype: TensorDType,
}

impl GgufArchMeta {
    /// Returns [`RopeRowUnpermute`] for Q and K projections when `needs_rope_unpermute == true`.
    #[must_use]
    pub fn rope_unpermute(&self) -> Option<RopeRowUnpermute> {
        if !self.needs_rope_unpermute {
            return None;
        }
        assert!(
            !(self.needs_rope_unpermute && self.config.has_qk_norm),
            "interleaved RoPE un-permutation must never combine with per-head QK-norm"
        );
        Some(RopeRowUnpermute {
            head_dim: self.config.head_dim as usize,
            rot_dim: self.rot_dim,
        })
    }
}

/// Maps a single dense linear GGUF tensor's [`GgmlType`] to its Milestone-1 target [`TensorDType`].
pub fn dense_ggml_target_dtype(
    ggml_type: GgmlType,
    tensor_name: &str,
) -> Result<TensorDType, HfError> {
    match ggml_type {
        GgmlType::Q4_K | GgmlType::Q4_0 | GgmlType::Q4_1 | GgmlType::IQ4_NL | GgmlType::IQ4_XS => {
            Ok(TensorDType::W4A16G32Asym)
        }
        GgmlType::F32
        | GgmlType::F16
        | GgmlType::BF16
        | GgmlType::Q8_0
        | GgmlType::Q6_K
        | GgmlType::Q5_K
        | GgmlType::Q5_0
        | GgmlType::Q5_1 => Ok(TensorDType::Q8_0),
        other => Err(HfError::UnsupportedGgmlType {
            tensor: tensor_name.to_owned(),
            ggml_type: other.name().to_owned(),
        }),
    }
}

/// Joins two dense target dtypes to their highest-precision upper bound (`Q8_0 > W4A16G32Asym`).
#[must_use]
pub const fn join_dense_dtype(a: TensorDType, b: TensorDType) -> TensorDType {
    if matches!(a, TensorDType::Q8_0) || matches!(b, TensorDType::Q8_0) {
        TensorDType::Q8_0
    } else {
        a
    }
}

fn kv_u32_or_uniform_array(gguf: &GgufLoader, key: &str) -> Result<Option<u32>, HfError> {
    let Some(val) = gguf.kv_val(key) else {
        return Ok(None);
    };
    if let Some(u) = val.as_u32() {
        return Ok(Some(u));
    }
    if let Some(arr) = val.to_i32_vec() {
        let Some(&first) = arr.first() else {
            return Ok(None);
        };
        if first < 0 || arr.iter().any(|&v| v != first) {
            return Err(HfError::InvalidInput(format!(
                "non-uniform per-layer GGUF metadata array `{key}` is unsupported in Milestone 1"
            )));
        }
        return Ok(Some(first as u32));
    }
    Err(HfError::InvalidInput(format!(
        "GGUF metadata `{key}` has unexpected non-integer type"
    )))
}

fn req_arch_u32(gguf: &GgufLoader, arch: &str, suffix: &str) -> Result<u32, HfError> {
    let key = format!("{arch}.{suffix}");
    kv_u32_or_uniform_array(gguf, &key)?
        .ok_or_else(|| HfError::InvalidInput(format!("GGUF missing required key `{key}`")))
}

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
            Ok((
                Some(RopeYarnParams {
                    factor: f,
                    original_max_pos: orig_ctx.unwrap_or(4096),
                    beta_fast,
                    beta_slow,
                    truncate: family != ModelFamily::GptOssMoe,
                    mscale,
                    mscale_all_dim: 0.0,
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
            // (loaded into `ModelConfig.rope_freqs`) without setting `rope.scaling.type`.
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

fn validate_layer_biases(
    gguf: &GgufLoader,
    arch: &str,
    family: ModelFamily,
    num_layers: u32,
) -> Result<bool, HfError> {
    for global_bad in ["output_norm.bias", "output.bias"] {
        if gguf.has_tensor(global_bad) {
            return Err(HfError::InvalidInput(format!(
                "unsupported bias tensor `{global_bad}` in {arch:?} GGUF checkpoint"
            )));
        }
    }

    let mut has_qkv_bias = false;
    for l in 0..num_layers {
        for norm_bad in [
            format!("blk.{l}.attn_norm.bias"),
            format!("blk.{l}.ffn_norm.bias"),
            format!("blk.{l}.post_attention_norm.bias"),
        ] {
            if gguf.has_tensor(&norm_bad) {
                return Err(HfError::InvalidInput(format!(
                    "unsupported normalization bias `{norm_bad}` in {arch:?} GGUF checkpoint"
                )));
            }
        }
        if family != ModelFamily::GptOssMoe {
            for bad_suffix in [
                "attn_output.bias",
                "ffn_gate.bias",
                "ffn_up.bias",
                "ffn_down.bias",
                "ffn_gate_up.bias",
                "ffn_gate_exps.bias",
                "ffn_up_exps.bias",
                "ffn_gate_up_exps.bias",
                "ffn_down_exps.bias",
            ] {
                let bname = format!("blk.{l}.{bad_suffix}");
                if gguf.has_tensor(&bname) {
                    return Err(HfError::InvalidInput(format!(
                        "unsupported bias tensor `{bname}` in {arch:?} GGUF checkpoint (refusing to drop bias weights silently)"
                    )));
                }
            }
        }
        let layer_qkv_b = gguf.has_tensor(&format!("blk.{l}.attn_q.bias"))
            || gguf.has_tensor(&format!("blk.{l}.attn_k.bias"))
            || gguf.has_tensor(&format!("blk.{l}.attn_v.bias"))
            || gguf.has_tensor(&format!("blk.{l}.attn_qkv.bias"));
        has_qkv_bias |= layer_qkv_b;
    }
    Ok(has_qkv_bias)
}

fn scan_all_moe_layers_expert_dtypes(
    gguf: &GgufLoader,
    family: ModelFamily,
    num_layers: u32,
    num_experts: u32,
) -> Result<(MoeQuantMode, TensorDType, TensorDType), HfError> {
    let mut saw_any = false;
    let mut all_mxfp4 = true;
    let mut inspect_expert_tensor = |key: &str| -> Result<(), HfError> {
        let dt = gguf.tensor_info(key)?.ggml_type;
        if !dt.is_supported_m1() {
            return Err(HfError::UnsupportedGgmlType {
                tensor: key.to_owned(),
                ggml_type: dt.name().to_owned(),
            });
        }
        saw_any = true;
        if dt != GgmlType::MXFP4 {
            all_mxfp4 = false;
        }
        Ok(())
    };

    for l in 0..num_layers {
        let pfx = format!("blk.{l}");
        let (ge, ue, gue, de) = (
            format!("{pfx}.ffn_gate_exps.weight"),
            format!("{pfx}.ffn_up_exps.weight"),
            format!("{pfx}.ffn_gate_up_exps.weight"),
            format!("{pfx}.ffn_down_exps.weight"),
        );
        if gguf.has_tensor(&ge) && gguf.has_tensor(&ue) {
            inspect_expert_tensor(&ge)?;
            inspect_expert_tensor(&ue)?;
        } else if gguf.has_tensor(&gue) {
            inspect_expert_tensor(&gue)?;
        } else if gguf.has_tensor(&format!("{pfx}.ffn_gate.0.weight")) {
            for e in 0..num_experts {
                inspect_expert_tensor(&format!("{pfx}.ffn_gate.{e}.weight"))?;
                inspect_expert_tensor(&format!("{pfx}.ffn_up.{e}.weight"))?;
            }
        }
        if gguf.has_tensor(&de) {
            inspect_expert_tensor(&de)?;
        } else if gguf.has_tensor(&format!("{pfx}.ffn_down.0.weight")) {
            for e in 0..num_experts {
                inspect_expert_tensor(&format!("{pfx}.ffn_down.{e}.weight"))?;
            }
        }
    }

    if family == ModelFamily::GptOssMoe {
        if saw_any && !all_mxfp4 {
            return Err(HfError::UnsupportedDtype(
                "gpt-oss GGUF routed experts must use native MXFP4 (type 39) in Milestone 1".into(),
            ));
        }
        return Ok((
            MoeQuantMode::W4a16G32Asym,
            TensorDType::Mxfp4G32,
            TensorDType::Mxfp4G32,
        ));
    }

    // No `Q8_0` MoE kernels exist on GPU or CPU; all non-MXFP4 MoE experts unify to `W4A16_G32_ASYM`.
    Ok((
        MoeQuantMode::W4a16G32Asym,
        TensorDType::W4A16G32Asym,
        TensorDType::W4A16G32Asym,
    ))
}

/// Parses and validates architectural metadata from an open [`GgufLoader`].
pub fn parse_gguf_arch_meta(gguf: &GgufLoader) -> Result<GgufArchMeta, HfError> {
    let arch = gguf
        .kv_str("general.architecture")
        .ok_or_else(|| HfError::InvalidInput("GGUF missing `general.architecture`".into()))?;

    let (family, needs_rope_unpermute, def_max_pos, def_eps, def_theta) = match arch {
        "qwen3" | "qwen2" => (ModelFamily::Qwen3Dense, false, 40_960, 1e-6, 1_000_000.0),
        "llama" => (ModelFamily::Qwen3Dense, true, 131_072, 1e-5, 10_000.0),
        "qwen3moe" => (ModelFamily::HybridMoe, false, 40_960, 1e-6, 1_000_000.0),
        "gpt-oss" => (ModelFamily::GptOssMoe, false, 131_072, 1e-5, 150_000.0),
        "glm4moe" => {
            return Err(HfError::InvalidInput(
                "GGUF `general.architecture = \"glm4moe\"` (standard GQA MoE) is unsupported \
                 (cannot map to `MlaMoe`, which is exclusively MLA `glm4_moe_lite`)"
                    .into(),
            ));
        }
        "deepseek2" | "glm4moelite" => {
            return Err(HfError::InvalidInput(format!(
                "GGUF MLA architecture {arch:?} is deferred to Milestone 2"
            )));
        }
        "qwen3next" | "qwen35" | "qwen35moe" => {
            return Err(HfError::InvalidInput(format!(
                "GGUF hybrid GDN architecture {arch:?} is deferred to Milestone 2"
            )));
        }
        other => {
            return Err(HfError::InvalidInput(format!(
                "unsupported GGUF `general.architecture` {other:?}"
            )));
        }
    };

    let num_hidden_layers = req_arch_u32(gguf, arch, "block_count")?;
    if num_hidden_layers == 0 || num_hidden_layers > MAX_GGUF_BLOCK_COUNT {
        return Err(HfError::InvalidInput(format!(
            "GGUF `{arch}.block_count`={num_hidden_layers} out of supported range 1..={MAX_GGUF_BLOCK_COUNT}"
        )));
    }
    if let Some(expert_count) = kv_u32_or_uniform_array(gguf, &format!("{arch}.expert_count"))? {
        if expert_count > MAX_GGUF_EXPERT_COUNT {
            return Err(HfError::InvalidInput(format!(
                "GGUF `{arch}.expert_count`={expert_count} exceeds maximum supported {MAX_GGUF_EXPERT_COUNT}"
            )));
        }
    }
    let hidden_size = req_arch_u32(gguf, arch, "embedding_length")?;
    let num_attention_heads = req_arch_u32(gguf, arch, "attention.head_count")?;
    let num_key_value_heads =
        kv_u32_or_uniform_array(gguf, &format!("{arch}.attention.head_count_kv"))?
            .unwrap_or(num_attention_heads);

    let head_dim = kv_u32_or_uniform_array(gguf, &format!("{arch}.attention.key_length"))?
        .unwrap_or(hidden_size / num_attention_heads.max(1));
    if let Some(val_hd) = kv_u32_or_uniform_array(gguf, &format!("{arch}.attention.value_length"))?
    {
        if val_hd != head_dim {
            return Err(HfError::InvalidInput(format!(
                "GGUF `{arch}.attention.value_length` ({val_hd}) != `key_length` ({head_dim})"
            )));
        }
    }

    match family {
        ModelFamily::Qwen3Dense | ModelFamily::HybridMoe if head_dim != 128 => {
            return Err(HfError::InvalidInput(format!(
                "GGUF {arch:?} has head_dim={head_dim}; Milestone 1 {family:?} requires head_dim=128 (head_dim=64 deferred to Milestone 2)"
            )));
        }
        ModelFamily::GptOssMoe if head_dim != 64 => {
            return Err(HfError::InvalidInput(format!(
                "GGUF `gpt-oss` requires head_dim=64, got {head_dim}"
            )));
        }
        _ => {}
    }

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

    let vocab_size = if let Ok(emb) = gguf.tensor_info("token_embd.weight") {
        u32::try_from(emb.total_rows)
            .map_err(|_| HfError::InvalidShape("token_embd vocab_size > u32".into()))?
    } else if let Some(v) = gguf.kv_u32(&format!("{arch}.vocab_size")) {
        v
    } else if let Some(toks) = gguf.kv_str_array("tokenizer.ggml.tokens") {
        u32::try_from(toks.len())
            .map_err(|_| HfError::InvalidShape("tokenizer vocab_size > u32".into()))?
    } else {
        return Err(HfError::InvalidInput(
            "GGUF missing `token_embd.weight`, `{arch}.vocab_size`, and `tokenizer.ggml.tokens`"
                .into(),
        ));
    };

    let has_qk_norm =
        gguf.has_tensor("blk.0.attn_q_norm.weight") && gguf.has_tensor("blk.0.attn_k_norm.weight");
    if needs_rope_unpermute && has_qk_norm {
        return Err(HfError::InvalidInput(
            "GGUF checkpoint combines interleaved RoPE (`llama`) with `attn_q_norm`/`attn_k_norm`, which is unsupported"
                .into(),
        ));
    }
    assert!(!(needs_rope_unpermute && has_qk_norm));

    let has_qkv_bias = validate_layer_biases(gguf, arch, family, num_hidden_layers)?;
    let tie_word_embeddings = !gguf.has_tensor("output.weight");

    let raw_rot_dim = gguf
        .kv_u32(&format!("{arch}.rope.dimension_count"))
        .unwrap_or(head_dim);
    if raw_rot_dim == 0 || raw_rot_dim > head_dim || !raw_rot_dim.is_multiple_of(2) {
        return Err(HfError::InvalidInput(format!(
            "invalid GGUF `{arch}.rope.dimension_count`={raw_rot_dim} for head_dim={head_dim}"
        )));
    }
    let partial_rotary_dim = if raw_rot_dim < head_dim {
        raw_rot_dim
    } else {
        0
    };
    let (rope_yarn, rope_llama3) = parse_gguf_rope_scaling(gguf, arch, family)?;
    let rope_freqs =
        if gguf.has_tensor("rope_freqs.weight") {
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
            Some(RopeFreqs::new(&vals, raw_rot_dim as usize).map_err(|e| {
                HfError::InvalidInput(format!("invalid GGUF `rope_freqs.weight`: {e}"))
            })?)
        } else {
            None
        };

    let mut cfg = ModelConfig {
        family,
        num_hidden_layers,
        hidden_size,
        num_attention_heads,
        num_key_value_heads,
        head_dim,
        vocab_size,
        // Lock `active_lm_head_vocab` to real `vocab_size` so N-padded `0.0` rows never win argmax.
        active_lm_head_vocab: vocab_size,
        max_position_embeddings: gguf
            .kv_u32(&format!("{arch}.context_length"))
            .unwrap_or(def_max_pos),
        rms_norm_eps: gguf
            .kv_f32(&format!("{arch}.attention.layer_norm_rms_epsilon"))
            .unwrap_or(def_eps),
        rope_theta: gguf
            .kv_f32(&format!("{arch}.rope.freq_base"))
            .unwrap_or(def_theta),
        tie_word_embeddings,
        has_qk_norm,
        has_qkv_bias,
        partial_rotary_dim,
        rope_yarn,
        rope_llama3,
        rope_freqs,
        ..ModelConfig::default()
    };

    let (moe_quant, gu_dtype, dn_dtype) = match family {
        ModelFamily::Qwen3Dense => {
            cfg.intermediate_size = req_arch_u32(gguf, arch, "feed_forward_length")?;
            (
                MoeQuantMode::W4a16G32Asym,
                TensorDType::W4A16G32Asym,
                TensorDType::W4A16G32Asym,
            )
        }
        ModelFamily::HybridMoe => {
            let moe_inter =
                kv_u32_or_uniform_array(gguf, &format!("{arch}.expert_feed_forward_length"))?
                    .or(kv_u32_or_uniform_array(
                        gguf,
                        &format!("{arch}.feed_forward_length"),
                    )?)
                    .ok_or_else(|| {
                        HfError::InvalidInput(format!(
                            "GGUF missing `{arch}.expert_feed_forward_length`"
                        ))
                    })?;
            cfg.intermediate_size = moe_inter;
            cfg.moe_intermediate_size = moe_inter;
            cfg.num_experts = req_arch_u32(gguf, arch, "expert_count")?;
            if cfg.num_experts == 0 || cfg.num_experts > MAX_GGUF_EXPERT_COUNT {
                return Err(HfError::InvalidInput(format!(
                    "GGUF `{arch}.expert_count`={} out of supported range 1..={MAX_GGUF_EXPERT_COUNT}",
                    cfg.num_experts
                )));
            }
            cfg.num_experts_per_tok = req_arch_u32(gguf, arch, "expert_used_count")?;
            cfg.norm_topk_prob = gguf
                .kv_bool(&format!("{arch}.expert_weights_norm"))
                .unwrap_or(true);
            cfg.decoder_sparse_step = 1;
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
            scan_all_moe_layers_expert_dtypes(gguf, family, num_hidden_layers, cfg.num_experts)?
        }
        ModelFamily::GptOssMoe => {
            let moe_inter =
                kv_u32_or_uniform_array(gguf, &format!("{arch}.expert_feed_forward_length"))?
                    .or(kv_u32_or_uniform_array(
                        gguf,
                        &format!("{arch}.feed_forward_length"),
                    )?)
                    .ok_or_else(|| {
                        HfError::InvalidInput("GGUF `gpt-oss` missing feed_forward_length".into())
                    })?;
            cfg.intermediate_size = moe_inter;
            cfg.moe_intermediate_size = moe_inter;
            cfg.num_experts = gguf.kv_u32(&format!("{arch}.expert_count")).unwrap_or(32);
            if cfg.num_experts == 0 || cfg.num_experts > MAX_GGUF_EXPERT_COUNT {
                return Err(HfError::InvalidInput(format!(
                    "GGUF `{arch}.expert_count`={} out of supported range 1..={MAX_GGUF_EXPERT_COUNT}",
                    cfg.num_experts
                )));
            }
            cfg.num_experts_per_tok = gguf
                .kv_u32(&format!("{arch}.expert_used_count"))
                .unwrap_or(4);
            cfg.norm_topk_prob = true;
            cfg.decoder_sparse_step = 1;
            cfg.swa_window_size = gguf
                .kv_u32(&format!("{arch}.attention.sliding_window"))
                .unwrap_or(128);
            cfg.global_attn_stride = 2;
            cfg.has_attention_bias = has_qkv_bias || gguf.has_tensor("blk.0.attn_output.bias");
            cfg.swiglu_limit = gguf
                .kv_f32(&format!("{arch}.swiglu_clamp_exp"))
                .or_else(|| gguf.kv_f32(&format!("{arch}.swiglu_limit")))
                .unwrap_or(7.0);
            scan_all_moe_layers_expert_dtypes(gguf, family, num_hidden_layers, cfg.num_experts)?
        }
        _ => unreachable!(),
    };

    // Check every dense layer's GGML types up-front in Pass 1 so unsupported 1–3 bit quants fail in `< 5 ms`.
    for l in 0..num_hidden_layers {
        let pfx = format!("blk.{l}");
        for suffix in [
            "attn_q.weight",
            "attn_k.weight",
            "attn_v.weight",
            "attn_qkv.weight",
            "attn_output.weight",
            "ffn_gate.weight",
            "ffn_up.weight",
            "ffn_gate_up.weight",
            "ffn_down.weight",
        ] {
            let tname = format!("{pfx}.{suffix}");
            if gguf.has_tensor(&tname) {
                let dt = gguf.tensor_info(&tname)?.ggml_type;
                let _ = dense_ggml_target_dtype(dt, &tname)?;
            }
        }
    }

    let lm_head_dtype = if family == ModelFamily::GptOssMoe {
        TensorDType::Q8_0
    } else {
        let lm_name = if tie_word_embeddings {
            "token_embd.weight"
        } else {
            "output.weight"
        };
        if let Ok(info) = gguf.tensor_info(lm_name) {
            dense_ggml_target_dtype(info.ggml_type, lm_name)?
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
    })
}

/// Parsed layer index and relative HF/GGUF suffix from a checkpoint key.
fn split_layer_key(key: &str) -> Option<(usize, &str)> {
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

/// Translates a direct GGUF tensor name or canonical HF tensor name into `(gguf_name, row_offset, rows)`.
fn resolve_gguf_tensor_slice(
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

fn stream_resolved_slice(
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
    let vals = dequantize_ggml_rows_to_f32(info.ggml_type, &raw, rows, info.cols, &gname)?;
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
        return stream_gguf_tensor_to_f16_bytes(gguf, &gname);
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
