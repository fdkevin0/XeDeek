//! GGUF `general.architecture` metadata inspection, role-level precision rules, unsupported-bias
//! guards, multi-layer MoE quantization scanning, and virtual HF -> GGUF tensor resolution.

use xedeek_core::{
    AttnGateType, ModelConfig, ModelFamily, RopeFreqs, RopeLlama3Params, RopeYarnParams,
    TensorDType,
};

use super::dequant::{GdnVHeadUntile, RopeRowUnpermute};
use super::{GgmlType, GgufLoader};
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
    /// Upstream `general.architecture` string (`"qwen3"`, `"qwen2"`, `"qwen3moe"`, `"llama"`, `"gpt-oss"`, `"qwen35"`, `"qwen3next"`, `"deepseek2"`, `"glm4moelite"`).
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

    /// Returns [`GdnVHeadUntile`] when `family.is_qwen38()` and `gdn_num_v_heads > gdn_num_k_heads`
    /// with `gdn_num_k_heads >= 2` (undoing `llama.cpp` `_reorder_v_heads` `[kv_ratio, nk, D]` tiling).
    #[must_use]
    pub const fn gdn_v_untile(&self) -> Option<GdnVHeadUntile> {
        if !self.config.family.is_qwen38() {
            return None;
        }
        let nk = self.config.gdn_num_k_heads as usize;
        let nv = self.config.gdn_num_v_heads as usize;
        let hd = self.config.gdn_head_dim as usize;
        if nk >= 2 && nv > nk && nv.is_multiple_of(nk) && hd > 0 {
            Some(GdnVHeadUntile {
                num_k_heads: nk,
                num_v_heads: nv,
                head_dim: hd,
            })
        } else {
            None
        }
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

/// Reads an optional `u32` scalar or per-layer integer array where `0` entries (e.g. GDN layers
/// omitting KV heads) are ignored and all non-zero entries across `0..num_layers` must agree.
fn kv_u32_or_nonzero_uniform_array(
    gguf: &GgufLoader,
    key: &str,
    num_layers: u32,
    require_full_attn_stride: Option<u32>,
) -> Result<Option<u32>, HfError> {
    let Some(val) = gguf.kv_val(key) else {
        return Ok(None);
    };
    if let Some(u) = val.as_u32() {
        return Ok(Some(u));
    }
    if let Some(arr) = val.to_i32_vec() {
        if arr.is_empty() {
            return Ok(None);
        }
        let n = num_layers as usize;
        if arr.len() < n {
            return Err(HfError::InvalidInput(format!(
                "GGUF per-layer metadata array `{key}` len {} < active block_count {n}",
                arr.len()
            )));
        }
        let active = &arr[..n];
        if active.iter().any(|&v| v < 0) {
            return Err(HfError::InvalidInput(format!(
                "GGUF per-layer metadata array `{key}` contains negative entries"
            )));
        }
        let Some(&nz) = active.iter().find(|&&v| v > 0) else {
            return Err(HfError::InvalidInput(format!(
                "GGUF per-layer metadata array `{key}` has no positive entries"
            )));
        };
        if active.iter().any(|&v| v != 0 && v != nz) {
            return Err(HfError::InvalidInput(format!(
                "non-uniform non-zero entries in GGUF per-layer metadata array `{key}`"
            )));
        }
        if let Some(stride) = require_full_attn_stride.filter(|&s| s > 0) {
            for (idx, &v) in active.iter().enumerate() {
                if ((idx as u32) + 1).is_multiple_of(stride) && v != nz {
                    return Err(HfError::InvalidInput(format!(
                        "GGUF `{key}[{idx}]`={v} on Full-Attn layer (expected {nz})"
                    )));
                }
            }
        }
        return Ok(Some(nz as u32));
    }
    Err(HfError::InvalidInput(format!(
        "GGUF metadata `{key}` has unexpected non-integer type"
    )))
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
            format!("blk.{l}.attn_q_norm.bias"),
            format!("blk.{l}.attn_k_norm.bias"),
            format!("blk.{l}.attn_q_a_norm.bias"),
            format!("blk.{l}.attn_kv_a_norm.bias"),
            format!("blk.{l}.ssm_norm.bias"),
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
                "attn_gate.bias",
                "attn_q_a.bias",
                "attn_q_b.bias",
                "attn_kv_a_mqa.bias",
                "attn_k_b.bias",
                "attn_v_b.bias",
                "attn_kv_b.bias",
                "ssm_alpha.bias",
                "ssm_beta.bias",
                "ssm_conv1d.bias",
                "ssm_out.bias",
                "ffn_gate.bias",
                "ffn_up.bias",
                "ffn_down.bias",
                "ffn_gate_up.bias",
                "ffn_gate_shexp.bias",
                "ffn_up_shexp.bias",
                "ffn_down_shexp.bias",
                "ffn_gate_inp.bias",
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
        if layer_qkv_b && matches!(family, ModelFamily::Qwen38Dense | ModelFamily::MlaMoe) {
            return Err(HfError::InvalidInput(format!(
                "unsupported QKV bias on `blk.{l}` in {arch:?} ({family:?}) GGUF checkpoint"
            )));
        }
        has_qkv_bias |= layer_qkv_b;
    }
    Ok(has_qkv_bias)
}

fn scan_all_moe_layers_expert_dtypes(
    gguf: &GgufLoader,
    family: ModelFamily,
    first_moe_layer: u32,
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

    for l in first_moe_layer..num_layers {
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
        "qwen35moe" => {
            return Err(HfError::InvalidInput(
                "GGUF MoE hybrid GDN architecture \"qwen35moe\" is unsupported by `Qwen38Dense` \
                 (dense `qwen35`/`qwen3next` checkpoints only)"
                    .into(),
            ));
        }
        "deepseek2" | "glm4moelite" => (ModelFamily::MlaMoe, false, 163_840, 1e-5, 10_000.0),
        "qwen35" | "qwen3next" => (ModelFamily::Qwen38Dense, false, 262_144, 1e-6, 10_000_000.0),
        other => {
            return Err(HfError::InvalidInput(format!(
                "unsupported GGUF `general.architecture` {other:?}"
            )));
        }
    };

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

    let full_attn_stride = if family == ModelFamily::Qwen38Dense {
        let s = gguf
            .kv_u32(&format!("{arch}.full_attention_interval"))
            .unwrap_or(4);
        if s == 0 || s > num_hidden_layers {
            return Err(HfError::InvalidInput(format!(
                "GGUF `{arch}.full_attention_interval`={s} invalid for active block_count={num_hidden_layers}"
            )));
        }
        s
    } else {
        0
    };

    let hidden_size = req_arch_u32(gguf, arch, "embedding_length")?;
    let num_attention_heads = if family == ModelFamily::Qwen38Dense {
        let key = format!("{arch}.attention.head_count");
        kv_u32_or_nonzero_uniform_array(gguf, &key, num_hidden_layers, Some(full_attn_stride))?
            .ok_or_else(|| HfError::InvalidInput(format!("GGUF missing required key `{key}`")))?
    } else {
        req_arch_u32(gguf, arch, "attention.head_count")?
    };

    let num_key_value_heads = match family {
        ModelFamily::MlaMoe => num_attention_heads,
        ModelFamily::Qwen38Dense => kv_u32_or_nonzero_uniform_array(
            gguf,
            &format!("{arch}.attention.head_count_kv"),
            num_hidden_layers,
            Some(full_attn_stride),
        )?
        .unwrap_or(num_attention_heads),
        _ => kv_u32_or_uniform_array(gguf, &format!("{arch}.attention.head_count_kv"))?
            .unwrap_or(num_attention_heads),
    };

    let (mla_q_lora, mla_kv_lora, mla_qk_nope, mla_qk_rope, mla_v_hd, head_dim) = if family
        == ModelFamily::MlaMoe
    {
        let q_lora =
            kv_u32_or_uniform_array(gguf, &format!("{arch}.attention.q_lora_rank"))?.unwrap_or(0);
        if q_lora == 0 {
            return Err(HfError::InvalidInput(format!(
                    "GGUF {arch:?} has `{arch}.attention.q_lora_rank` = 0; legacy un-compressed query MLA \
                     (e.g. DeepSeek-V2-Lite) is unsupported by `MlaMoeTarget` (requires q_lora_rank > 0)"
                )));
        }
        if !q_lora.is_multiple_of(128) {
            return Err(HfError::InvalidInput(format!(
                "GGUF `{arch}.attention.q_lora_rank`={q_lora} must be a multiple of 128"
            )));
        }
        let kv_lora = req_arch_u32(gguf, arch, "attention.kv_lora_rank")?;
        if kv_lora != 512 {
            return Err(HfError::InvalidInput(format!(
                    "GGUF `{arch}.attention.kv_lora_rank`={kv_lora}; `MlaMoeTarget` requires kv_lora_rank=512"
                )));
        }
        let qk_rope = gguf
            .kv_u32(&format!("{arch}.rope.dimension_count"))
            .unwrap_or(64);
        if qk_rope != 64 {
            return Err(HfError::InvalidInput(format!(
                    "GGUF `{arch}.rope.dimension_count`={qk_rope}; `MlaMoeTarget` requires qk_rope_head_dim=64"
                )));
        }
        let key_len_mla =
            kv_u32_or_uniform_array(gguf, &format!("{arch}.attention.key_length_mla"))?
                .or(kv_u32_or_uniform_array(
                    gguf,
                    &format!("{arch}.attention.key_length"),
                )?)
                .ok_or_else(|| {
                    HfError::InvalidInput(format!(
                        "GGUF {arch:?} missing `{arch}.attention.key_length_mla` / `key_length`"
                    ))
                })?;
        if key_len_mla <= qk_rope || !(key_len_mla - qk_rope).is_multiple_of(64) {
            return Err(HfError::InvalidInput(format!(
                    "GGUF {arch:?} invalid MLA key_length={key_len_mla} for rope_dim={qk_rope} (qk_nope_head_dim must be a positive multiple of 64)"
                )));
        }
        let qk_nope = key_len_mla - qk_rope;
        let v_hd = kv_u32_or_uniform_array(gguf, &format!("{arch}.attention.value_length_mla"))?
            .or(kv_u32_or_uniform_array(
                gguf,
                &format!("{arch}.attention.value_length"),
            )?)
            .ok_or_else(|| {
                HfError::InvalidInput(format!(
                    "GGUF {arch:?} missing `{arch}.attention.value_length_mla` / `value_length`"
                ))
            })?;
        if v_hd == 0 || !v_hd.is_multiple_of(16) {
            return Err(HfError::InvalidInput(format!(
                "GGUF {arch:?} invalid MLA value_length={v_hd} (must be a positive multiple of 16)"
            )));
        }
        (q_lora, kv_lora, qk_nope, qk_rope, v_hd, qk_nope + qk_rope)
    } else if family == ModelFamily::Qwen38Dense {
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
        (0, 0, 0, 0, 0, hd)
    } else {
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
        (0, 0, 0, 0, 0, hd)
    };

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
        ModelFamily::Qwen38Dense if head_dim != 256 => {
            return Err(HfError::InvalidInput(format!(
                "GGUF {arch:?} has head_dim={head_dim}; `Qwen38Dense` requires head_dim=256"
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

    let has_qk_norm = match family {
        ModelFamily::MlaMoe => false,
        ModelFamily::Qwen38Dense => {
            let first_full = full_attn_stride.saturating_sub(1);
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
    assert!(!(needs_rope_unpermute && has_qk_norm));

    let has_qkv_bias = validate_layer_biases(gguf, arch, family, num_hidden_layers)?;
    let tie_word_embeddings = !gguf.has_tensor("output.weight");

    let raw_rot_dim = if family == ModelFamily::MlaMoe {
        mla_qk_rope
    } else {
        gguf.kv_u32(&format!("{arch}.rope.dimension_count"))
            .unwrap_or(head_dim)
    };
    if raw_rot_dim == 0 || raw_rot_dim > head_dim || !raw_rot_dim.is_multiple_of(2) {
        return Err(HfError::InvalidInput(format!(
            "invalid GGUF `{arch}.rope.dimension_count`={raw_rot_dim} for head_dim={head_dim}"
        )));
    }
    let partial_rotary_dim = if family != ModelFamily::MlaMoe && raw_rot_dim < head_dim {
        raw_rot_dim
    } else {
        0
    };
    if family == ModelFamily::Qwen38Dense && partial_rotary_dim != 64 {
        return Err(HfError::InvalidInput(format!(
            "GGUF {arch:?} has `{arch}.rope.dimension_count`={raw_rot_dim} (partial_rotary_dim={partial_rotary_dim}); \
             `Qwen38Dense` requires partial_rotary_dim=64"
        )));
    }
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
            scan_all_moe_layers_expert_dtypes(gguf, family, 0, num_hidden_layers, cfg.num_experts)?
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
            scan_all_moe_layers_expert_dtypes(gguf, family, 0, num_hidden_layers, cfg.num_experts)?
        }
        ModelFamily::Qwen38Dense => {
            cfg.intermediate_size = req_arch_u32(gguf, arch, "feed_forward_length")?;
            cfg.full_attn_stride = full_attn_stride;
            cfg.gdn_conv_k = req_arch_u32(gguf, arch, "ssm.conv_kernel")?;
            cfg.gdn_num_k_heads = req_arch_u32(gguf, arch, "ssm.group_count")?;
            cfg.gdn_head_dim = req_arch_u32(gguf, arch, "ssm.state_size")?;
            cfg.gdn_num_v_heads = req_arch_u32(gguf, arch, "ssm.time_step_rank")?;
            if cfg.gdn_head_dim != 128 {
                return Err(HfError::InvalidInput(format!(
                    "GGUF `{arch}.ssm.state_size`={}; `Qwen38Dense` requires gdn_head_dim=128",
                    cfg.gdn_head_dim
                )));
            }
            if cfg.gdn_conv_k != 4 {
                return Err(HfError::InvalidInput(format!(
                    "GGUF `{arch}.ssm.conv_kernel`={}; `Qwen38Dense` requires gdn_conv_k=4",
                    cfg.gdn_conv_k
                )));
            }
            if let Some(inner) = gguf.kv_u32(&format!("{arch}.ssm.inner_size")) {
                let exp_inner = cfg.gdn_num_v_heads.saturating_mul(cfg.gdn_head_dim);
                if inner != exp_inner {
                    return Err(HfError::InvalidInput(format!(
                        "GGUF `{arch}.ssm.inner_size`={inner} != time_step_rank * state_size ({exp_inner})"
                    )));
                }
            }
            cfg.attn_gate_type = AttnGateType::Sigmoid;
            cfg.gdn_gate_type = AttnGateType::Swish;
            (
                MoeQuantMode::W4a16G32Asym,
                TensorDType::W4A16G32Asym,
                TensorDType::W4A16G32Asym,
            )
        }
        ModelFamily::MlaMoe => {
            let first_dense = gguf
                .kv_u32(&format!("{arch}.leading_dense_block_count"))
                .unwrap_or(1);
            if first_dense > num_hidden_layers {
                return Err(HfError::InvalidInput(format!(
                    "GGUF `{arch}.leading_dense_block_count`={first_dense} > block_count={num_hidden_layers}"
                )));
            }
            let moe_inter = req_arch_u32(gguf, arch, "expert_feed_forward_length")?;
            cfg.intermediate_size = if first_dense > 0 {
                req_arch_u32(gguf, arch, "feed_forward_length")?
            } else {
                kv_u32_or_uniform_array(gguf, &format!("{arch}.feed_forward_length"))?
                    .unwrap_or(moe_inter)
            };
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
            cfg.first_k_dense_replace = first_dense;
            cfg.n_group = gguf
                .kv_u32(&format!("{arch}.expert_group_count"))
                .unwrap_or(1)
                .max(1);
            cfg.topk_group = gguf
                .kv_u32(&format!("{arch}.expert_group_used_count"))
                .unwrap_or(1)
                .max(1);
            cfg.routed_scaling_factor = gguf
                .kv_f32(&format!("{arch}.expert_weights_scale"))
                .unwrap_or(1.0);

            let has_exp_bias = first_dense < num_hidden_layers
                && gguf.has_tensor(&format!("blk.{first_dense}.exp_probs_b.bias"));
            let gating_func = gguf.kv_u32(&format!("{arch}.expert_gating_func"));
            let is_sigmoid = match gating_func {
                Some(2) => true,
                None => has_exp_bias,
                Some(_) => false,
            };
            if !is_sigmoid {
                return Err(HfError::InvalidInput(format!(
                    "GGUF {arch:?} uses unsupported router gating (`{arch}.expert_gating_func`={gating_func:?}, \
                     `exp_probs_b.bias`={has_exp_bias}); `MlaMoeTarget` requires sigmoid `noaux_tc` routing"
                )));
            }
            cfg.router_use_sigmoid = true;

            let shexp_gate = format!("blk.{first_dense}.ffn_gate_shexp.weight");
            let n_shared_kv = gguf.kv_u32(&format!("{arch}.expert_shared_count"));
            if first_dense < num_hidden_layers && gguf.has_tensor(&shexp_gate) {
                let shexp_rows = u32::try_from(gguf.tensor_info(&shexp_gate)?.total_rows)
                    .map_err(|_| HfError::InvalidShape("ffn_gate_shexp rows > u32".into()))?;
                cfg.shared_inter = shexp_rows;
                cfg.num_shared_experts = n_shared_kv.unwrap_or(1).max(1);
            } else {
                let n_sh = n_shared_kv.unwrap_or(0);
                cfg.num_shared_experts = n_sh;
                cfg.shared_inter = if n_sh > 0 {
                    moe_inter.saturating_mul(n_sh)
                } else {
                    0
                };
            }

            cfg.q_lora_rank = mla_q_lora;
            cfg.kv_lora_rank = mla_kv_lora;
            cfg.qk_nope_head_dim = mla_qk_nope;
            cfg.qk_rope_head_dim = mla_qk_rope;
            cfg.v_head_dim = mla_v_hd;
            cfg.rope_interleave = true;
            cfg.mscale_all_dim = cfg.rope_yarn.map_or(0.0, |y| y.mscale_all_dim);

            scan_all_moe_layers_expert_dtypes(
                gguf,
                family,
                first_dense,
                num_hidden_layers,
                cfg.num_experts,
            )?
        }
        _ => unreachable!(),
    };

    if let Ok(emb) = gguf.tensor_info("token_embd.weight") {
        if !emb.ggml_type.is_supported_m1() {
            return Err(HfError::UnsupportedGgmlType {
                tensor: "token_embd.weight".into(),
                ggml_type: emb.ggml_type.name().to_owned(),
            });
        }
    }

    // Check every dense layer's GGML types up-front in Pass 1 so unsupported 1–3 bit quants fail in `< 5 ms`.
    for l in 0..num_hidden_layers {
        let pfx = format!("blk.{l}");
        for suffix in [
            "attn_q.weight",
            "attn_k.weight",
            "attn_v.weight",
            "attn_qkv.weight",
            "attn_gate.weight",
            "attn_output.weight",
            "attn_q_a.weight",
            "attn_q_b.weight",
            "attn_kv_a_mqa.weight",
            "attn_k_b.weight",
            "attn_v_b.weight",
            "attn_kv_b.weight",
            "ssm_alpha.weight",
            "ssm_beta.weight",
            "ssm_conv1d.weight",
            "ssm_out.weight",
            "ffn_gate.weight",
            "ffn_up.weight",
            "ffn_gate_up.weight",
            "ffn_down.weight",
            "ffn_gate_shexp.weight",
            "ffn_up_shexp.weight",
            "ffn_down_shexp.weight",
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
