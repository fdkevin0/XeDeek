//! GGUF `general.architecture` metadata inspection, role-level precision rules, unsupported-bias
//! guards, and multi-layer MoE quantization scanning.

use xedeek_core::{
    AttnBias, AttnGateType, ModelConfig, ModelFamily, RopeFreqs, RopeLlama3Params, RopeYarnParams,
    TensorDType, TokenMixerConfig,
};

use super::dequant::{GdnVHeadUntile, RopeRowUnpermute};
use super::{GgmlType, GgufLoader};
use crate::prequant::MoeQuantMode;
use crate::quant_ext::{HfDynamicHcMeta, HfPleDtype, HfPleMeta, HfPleShardSpan};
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
    /// Effective routed MoE quantization mode (`W4a16G32Asym` for `HybridMoe`/`MlaMoe`).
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
            !(self.needs_rope_unpermute && self.config.mixer.has_qk_norm),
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
        let nk = self.config.mixer.gdn_num_k_heads as usize;
        let nv = self.config.mixer.gdn_num_v_heads as usize;
        let hd = self.config.mixer.gdn_head_dim as usize;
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

/// Maps a single dense linear GGUF tensor's [`GgmlType`] to its target [`TensorDType`].
pub fn dense_ggml_target_dtype(
    ggml_type: GgmlType,
    tensor_name: &str,
) -> Result<TensorDType, HfError> {
    dense_ggml_target_dtype_for_family(ModelFamily::Qwen3Dense, ggml_type, tensor_name)
}

/// Maps a single dense linear GGUF tensor's [`GgmlType`] to its target [`TensorDType`],
/// keeping floating (`F16`/`BF16`) standalone projections as native `F16` on `FlashNextMoe`
/// (matching pre-quantized Safetensors behavior with zero online RTN).
pub fn dense_ggml_target_dtype_for_family(
    family: ModelFamily,
    ggml_type: GgmlType,
    tensor_name: &str,
) -> Result<TensorDType, HfError> {
    match ggml_type {
        GgmlType::Q4_K
        | GgmlType::Q4_0
        | GgmlType::Q4_1
        | GgmlType::IQ4_NL
        | GgmlType::IQ4_XS
        | GgmlType::Q3_K
        | GgmlType::IQ3_XXS
        | GgmlType::IQ3_S
        | GgmlType::Q2_K
        | GgmlType::Q2_0 => Ok(TensorDType::W4A16G32Asym),
        GgmlType::F16 | GgmlType::BF16 if family == ModelFamily::FlashNextMoe => {
            Ok(TensorDType::F16)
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

/// Joins two dense target dtypes to their highest-precision upper bound (`F16 > Q8_0 > W4A16G32Asym`).
#[must_use]
pub const fn join_dense_dtype(a: TensorDType, b: TensorDType) -> TensorDType {
    if matches!(a, TensorDType::F16) || matches!(b, TensorDType::F16) {
        TensorDType::F16
    } else if matches!(a, TensorDType::Q8_0) || matches!(b, TensorDType::Q8_0) {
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
                "non-uniform per-layer GGUF metadata array `{key}` is unsupported"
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
        if layer_qkv_b
            && matches!(
                family,
                ModelFamily::Qwen38Dense | ModelFamily::FlashNextMoe | ModelFamily::MlaMoe
            )
        {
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
    let mut has_low_bit = false;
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
        if dt.is_low_bit() {
            has_low_bit = true;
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
                "gpt-oss GGUF routed experts must use native MXFP4 (type 39)".into(),
            ));
        }
        return Ok((
            MoeQuantMode::W4a16G32Asym,
            TensorDType::Mxfp4G32,
            TensorDType::Mxfp4G32,
        ));
    }

    // 2/3-bit GGUF routed experts repack to `W3A16_G64` (`3.25 bpw`, fitting 256/256 Qwen4
    // experts in 16 GB VRAM); 4-bit+ non-MXFP4 MoE experts repack to `W4A16_G32_ASYM`.
    if has_low_bit {
        return Ok((
            MoeQuantMode::W3a16G64,
            TensorDType::W3A16G64,
            TensorDType::W3A16G64,
        ));
    }

    Ok((
        MoeQuantMode::W4a16G32Asym,
        TensorDType::W4A16G32Asym,
        TensorDType::W4A16G32Asym,
    ))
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

#[derive(Default)]
struct GgufMlaDims {
    q_lora_rank: u32,
    kv_lora_rank: u32,
    qk_nope_head_dim: u32,
    qk_rope_head_dim: u32,
    v_head_dim: u32,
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
        ModelFamily::Qwen3Dense | ModelFamily::HybridMoe if head_dim != 128 => {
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
    let num_attention_heads =
        if matches!(family, ModelFamily::Qwen38Dense | ModelFamily::FlashNextMoe) {
            let key = format!("{arch}.attention.head_count");
            kv_u32_or_nonzero_uniform_array(gguf, &key, num_hidden_layers, Some(full_attn_stride))?
                .ok_or_else(|| {
                    HfError::InvalidInput(format!("GGUF missing required key `{key}`"))
                })?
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

fn populate_gguf_sigmoid_moe_config(
    gguf: &GgufLoader,
    arch: &str,
    family: ModelFamily,
    default_first_dense: u32,
    default_scale: f32,
    cfg: &mut ModelConfig,
) -> Result<(MoeQuantMode, TensorDType, TensorDType), HfError> {
    let first_dense = gguf
        .kv_u32(&format!("{arch}.leading_dense_block_count"))
        .unwrap_or(default_first_dense);
    if first_dense > cfg.num_hidden_layers {
        return Err(HfError::InvalidInput(format!(
            "GGUF `{arch}.leading_dense_block_count`={first_dense} > block_count={}",
            cfg.num_hidden_layers
        )));
    }
    let moe_inter = req_arch_u32(gguf, arch, "expert_feed_forward_length")?;
    cfg.intermediate_size = if first_dense > 0 {
        req_arch_u32(gguf, arch, "feed_forward_length")?
    } else {
        kv_u32_or_uniform_array(gguf, &format!("{arch}.feed_forward_length"))?.unwrap_or(moe_inter)
    };
    let moe = &mut cfg.moe;
    moe.moe_intermediate_size = moe_inter;
    moe.num_experts = req_arch_u32(gguf, arch, "expert_count")?;
    if moe.num_experts == 0 || moe.num_experts > MAX_GGUF_EXPERT_COUNT {
        return Err(HfError::InvalidInput(format!(
            "GGUF `{arch}.expert_count`={} out of supported range 1..={MAX_GGUF_EXPERT_COUNT}",
            moe.num_experts
        )));
    }
    moe.num_experts_per_tok = req_arch_u32(gguf, arch, "expert_used_count")?;
    moe.norm_topk_prob = gguf
        .kv_bool(&format!("{arch}.expert_weights_norm"))
        .unwrap_or(true);
    moe.decoder_sparse_step = 1;
    moe.first_k_dense_replace = first_dense;
    moe.n_group = gguf
        .kv_u32(&format!("{arch}.expert_group_count"))
        .unwrap_or(1)
        .max(1);
    moe.topk_group = gguf
        .kv_u32(&format!("{arch}.expert_group_used_count"))
        .unwrap_or(1)
        .max(1);
    moe.routed_scaling_factor = gguf
        .kv_f32(&format!("{arch}.expert_weights_scale"))
        .unwrap_or(default_scale);

    let has_exp_bias = first_dense < cfg.num_hidden_layers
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
             `exp_probs_b.bias`={has_exp_bias}); `CompiledEngine` requires sigmoid `noaux_tc` routing"
        )));
    }
    moe.router_use_sigmoid = true;

    let shexp_gate = format!("blk.{first_dense}.ffn_gate_shexp.weight");
    let n_shared_kv = gguf.kv_u32(&format!("{arch}.expert_shared_count"));
    if first_dense < cfg.num_hidden_layers && gguf.has_tensor(&shexp_gate) {
        let shexp_rows = u32::try_from(gguf.tensor_info(&shexp_gate)?.total_rows)
            .map_err(|_| HfError::InvalidShape("ffn_gate_shexp rows > u32".into()))?;
        moe.shared_inter = shexp_rows;
        moe.num_shared_experts = n_shared_kv.unwrap_or(1).max(1);
    } else {
        let n_sh = n_shared_kv.unwrap_or(0);
        moe.num_shared_experts = n_sh;
        moe.shared_inter = if n_sh > 0 {
            moe_inter.saturating_mul(n_sh)
        } else {
            0
        };
    }

    scan_all_moe_layers_expert_dtypes(
        gguf,
        family,
        first_dense,
        cfg.num_hidden_layers,
        cfg.moe.num_experts,
    )
}

fn populate_gguf_mla_config(
    gguf: &GgufLoader,
    arch: &str,
    mla: &GgufMlaDims,
    cfg: &mut ModelConfig,
) -> Result<(MoeQuantMode, TensorDType, TensorDType), HfError> {
    let m = &mut cfg.mixer;
    m.q_lora_rank = mla.q_lora_rank;
    m.kv_lora_rank = mla.kv_lora_rank;
    m.qk_nope_head_dim = mla.qk_nope_head_dim;
    m.qk_rope_head_dim = mla.qk_rope_head_dim;
    m.v_head_dim = mla.v_head_dim;
    m.rope_interleave = true;
    m.mscale_all_dim = m.rope_yarn.map_or(0.0, |y| y.mscale_all_dim);
    populate_gguf_sigmoid_moe_config(gguf, arch, ModelFamily::MlaMoe, 1, 1.0, cfg)
}

fn populate_gguf_gdn_ssm_fields(
    gguf: &GgufLoader,
    arch: &str,
    full_attn_stride: u32,
    cfg: &mut ModelConfig,
) -> Result<(), HfError> {
    let m = &mut cfg.mixer;
    m.full_attn_stride = full_attn_stride;
    m.gdn_conv_k = req_arch_u32(gguf, arch, "ssm.conv_kernel")?;
    m.gdn_num_k_heads = req_arch_u32(gguf, arch, "ssm.group_count")?;
    m.gdn_head_dim = req_arch_u32(gguf, arch, "ssm.state_size")?;
    m.gdn_num_v_heads = req_arch_u32(gguf, arch, "ssm.time_step_rank")?;
    if m.gdn_head_dim != 128 {
        return Err(HfError::InvalidInput(format!(
            "GGUF `{arch}.ssm.state_size`={}; hybrid GDN requires gdn_head_dim=128",
            m.gdn_head_dim
        )));
    }
    if m.gdn_conv_k != 4 {
        return Err(HfError::InvalidInput(format!(
            "GGUF `{arch}.ssm.conv_kernel`={}; hybrid GDN requires gdn_conv_k=4",
            m.gdn_conv_k
        )));
    }
    if let Some(inner) = gguf.kv_u32(&format!("{arch}.ssm.inner_size")) {
        let exp_inner = m.gdn_num_v_heads.saturating_mul(m.gdn_head_dim);
        if inner != exp_inner {
            return Err(HfError::InvalidInput(format!(
                "GGUF `{arch}.ssm.inner_size`={inner} != time_step_rank * state_size ({exp_inner})"
            )));
        }
    }
    m.attn_gate_type = AttnGateType::Sigmoid;
    Ok(())
}

fn populate_gguf_qwen38_config(
    gguf: &GgufLoader,
    arch: &str,
    full_attn_stride: u32,
    cfg: &mut ModelConfig,
) -> Result<(MoeQuantMode, TensorDType, TensorDType), HfError> {
    cfg.intermediate_size = req_arch_u32(gguf, arch, "feed_forward_length")?;
    populate_gguf_gdn_ssm_fields(gguf, arch, full_attn_stride, cfg)?;
    cfg.mixer.gdn_gate_type = AttnGateType::Swish;
    Ok((
        MoeQuantMode::W4a16G32Asym,
        TensorDType::W4A16G32Asym,
        TensorDType::W4A16G32Asym,
    ))
}

fn populate_gguf_qwen4_config(
    gguf: &GgufLoader,
    arch: &str,
    full_attn_stride: u32,
    cfg: &mut ModelConfig,
) -> Result<(MoeQuantMode, TensorDType, TensorDType), HfError> {
    populate_gguf_gdn_ssm_fields(gguf, arch, full_attn_stride, cfg)?;
    let (moe_inter, num_experts) = req_gguf_moe_inter_and_count(gguf, arch, None)?;
    cfg.intermediate_size = moe_inter;

    let (m, r, moe) = (&mut cfg.mixer, &mut cfg.residual, &mut cfg.moe);
    m.gdn_gate_type = AttnGateType::Sigmoid;
    if let Some(secs) = gguf
        .kv_val(&format!("{arch}.rope.dimension_sections"))
        .and_then(super::GgufValue::to_i32_vec)
    {
        if secs.len() >= 3 && secs[..3].iter().all(|&v| v > 0) {
            m.mrope_section = [secs[0] as u32, secs[1] as u32, secs[2] as u32];
            m.mrope_interleaved = true;
        }
    }
    m.qsa_indexer_heads = gguf
        .kv_u32(&format!("{arch}.attention.indexer.head_count"))
        .unwrap_or(0);
    m.qsa_indexer_head_dim = gguf
        .kv_u32(&format!("{arch}.attention.indexer.key_length"))
        .unwrap_or(128);
    m.qsa_budget = gguf
        .kv_u32(&format!("{arch}.attention.indexer.top_k"))
        .unwrap_or(2048);
    m.qsa_compress = kv_u32_or_nonzero_uniform_array(
        gguf,
        &format!("{arch}.attention.compress_ratios"),
        cfg.num_hidden_layers,
        Some(full_attn_stride),
    )?
    .unwrap_or(4);

    let hc_count = gguf
        .kv_u32(&format!("{arch}.hyper_connection.count"))
        .unwrap_or(4);
    if hc_count != 4 {
        return Err(HfError::InvalidInput(format!(
            "GGUF `{arch}.hyper_connection.count`={hc_count}; FlashNextMoe requires hc_count=4"
        )));
    }
    r.hc_count = hc_count;
    r.hc_lowrank = gguf
        .kv_u32(&format!("{arch}.hyper_connection.low_rank"))
        .unwrap_or(256);

    let ple_layers = gguf
        .kv_val(&format!("{arch}.ple.layers"))
        .and_then(super::GgufValue::to_i32_vec)
        .unwrap_or_default();
    if let Some(&first_ple) = ple_layers.first() {
        if ple_layers.len() != 1 || first_ple < 0 || (first_ple as u32) >= cfg.num_hidden_layers {
            return Err(HfError::InvalidInput(format!(
                "GGUF `{arch}.ple.layers`={ple_layers:?} must specify a single valid layer index"
            )));
        }
        let ngram_size = gguf.kv_u32(&format!("{arch}.ple.ngram_size")).unwrap_or(3);
        let heads_per_ngram = gguf
            .kv_u32(&format!("{arch}.ple.heads_per_ngram"))
            .unwrap_or(8);
        let n_heads = gguf
            .kv_val(&format!("{arch}.ple.head_vocab_sizes"))
            .and_then(super::GgufValue::to_i64_vec)
            .map_or_else(
                || ngram_size.saturating_sub(1).saturating_mul(heads_per_ngram),
                |v| v.len() as u32,
            );
        r.ple_layer = first_ple as u32;
        r.ple_ngram = ngram_size;
        r.ple_heads = n_heads;
        r.ple_dim = gguf
            .kv_u32(&format!("{arch}.embedding_length_per_layer_input"))
            .unwrap_or(128);
    }

    moe.num_experts = num_experts;
    moe.num_experts_per_tok = req_arch_u32(gguf, arch, "expert_used_count")?;
    moe.moe_intermediate_size = moe_inter;
    moe.norm_topk_prob = gguf
        .kv_bool(&format!("{arch}.expert_weights_norm"))
        .unwrap_or(true);
    moe.decoder_sparse_step = 1;
    let shared_inter = gguf
        .kv_u32(&format!("{arch}.expert_shared_feed_forward_length"))
        .unwrap_or(0);
    if shared_inter > 0 {
        moe.num_shared_experts = 1;
        moe.shared_inter = shared_inter;
    } else if gguf.has_tensor("blk.0.ffn_gate_shexp.weight") {
        let rows = u32::try_from(gguf.tensor_info("blk.0.ffn_gate_shexp.weight")?.total_rows)
            .map_err(|_| HfError::InvalidShape("ffn_gate_shexp rows > u32".into()))?;
        moe.num_shared_experts = 1;
        moe.shared_inter = rows;
    }

    scan_all_moe_layers_expert_dtypes(
        gguf,
        ModelFamily::FlashNextMoe,
        0,
        cfg.num_hidden_layers,
        cfg.moe.num_experts,
    )
}

fn req_gguf_moe_inter_and_count(
    gguf: &GgufLoader,
    arch: &str,
    default_experts: Option<u32>,
) -> Result<(u32, u32), HfError> {
    let moe_inter = kv_u32_or_uniform_array(gguf, &format!("{arch}.expert_feed_forward_length"))?
        .or(kv_u32_or_uniform_array(
            gguf,
            &format!("{arch}.feed_forward_length"),
        )?)
        .ok_or_else(|| {
            HfError::InvalidInput(format!("GGUF missing `{arch}.expert_feed_forward_length`"))
        })?;
    let num_experts = match default_experts {
        Some(def) => gguf.kv_u32(&format!("{arch}.expert_count")).unwrap_or(def),
        None => req_arch_u32(gguf, arch, "expert_count")?,
    };
    if num_experts == 0 || num_experts > MAX_GGUF_EXPERT_COUNT {
        return Err(HfError::InvalidInput(format!(
            "GGUF `{arch}.expert_count`={num_experts} out of supported range 1..={MAX_GGUF_EXPERT_COUNT}"
        )));
    }
    Ok((moe_inter, num_experts))
}

fn populate_gguf_family_ffn_config(
    gguf: &GgufLoader,
    arch: &str,
    family: ModelFamily,
    dims: &GgufCoreDims,
    has_qkv_bias: bool,
    cfg: &mut ModelConfig,
) -> Result<(MoeQuantMode, TensorDType, TensorDType), HfError> {
    match family {
        ModelFamily::Qwen3Dense => {
            cfg.intermediate_size = req_arch_u32(gguf, arch, "feed_forward_length")?;
            Ok((
                MoeQuantMode::W4a16G32Asym,
                TensorDType::W4A16G32Asym,
                TensorDType::W4A16G32Asym,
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
            moe.swiglu_limit = gguf
                .kv_f32(&format!("{arch}.swiglu_clamp_exp"))
                .or_else(|| gguf.kv_f32(&format!("{arch}.swiglu_limit")))
                .unwrap_or(7.0);
            m.swa_window_size = gguf
                .kv_u32(&format!("{arch}.attention.sliding_window"))
                .unwrap_or(128);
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
        _ => unreachable!(),
    }
}

const GGUF_QUANTIZED_DENSE_SUFFIXES: &[&str] = &[
    "attn_q.weight",
    "attn_k.weight",
    "attn_v.weight",
    "attn_qkv.weight",
    "attn_qkv_gate.weight",
    "attn_gate.weight",
    "attn_output.weight",
    "attn_q_a.weight",
    "attn_q_b.weight",
    "attn_kv_a_mqa.weight",
    "attn_k_b.weight",
    "attn_v_b.weight",
    "attn_kv_b.weight",
    "ssm_out.weight",
    "indexer.q_proj.weight",
    "indexer.k_proj.weight",
    "hc_attn_down.weight",
    "hc_attn_down_inject.weight",
    "hc_attn_up.weight",
    "hc_ffn_down.weight",
    "hc_ffn_down_inject.weight",
    "hc_ffn_up.weight",
    "ple_key.weight",
    "ple_value.weight",
    "ffn_gate.weight",
    "ffn_up.weight",
    "ffn_gate_up.weight",
    "ffn_down.weight",
    "ffn_gate_shexp.weight",
    "ffn_up_shexp.weight",
    "ffn_down_shexp.weight",
];

/// Pass-1 header audit of online lossy RTN quantization performed when loading a GGUF checkpoint.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct GgufOnlineQuantAudit {
    /// `true` when at least one floating (`F32`/`F16`/`BF16`) dense linear or `lm_head` tensor
    /// will be quantized online to `Q8_0`.
    pub float_dense_to_q8: bool,
    /// `true` when at least one non-MXFP4 MoE expert tensor (`F32`/`F16`/`BF16`/`Q8_0`/`Q6_K`/`Q5_*`)
    /// will be quantized online to `W4A16_G32_ASYM`.
    pub high_prec_moe_to_w4: bool,
    /// First offending `(tensor_name, src_ggml_type, target_dtype)` triggering online RTN.
    pub first_online_rtn: Option<(String, &'static str, &'static str)>,
}

impl GgufOnlineQuantAudit {
    /// Returns `true` if loading this GGUF checkpoint performs any online lossy RTN quantization.
    #[must_use]
    pub const fn has_online_rtn(&self) -> bool {
        self.float_dense_to_q8 || self.high_prec_moe_to_w4
    }
}

/// Scans GGUF tensor headers (`< 1 ms`, zero payload reads) to determine whether any dense linear,
/// `lm_head`, or MoE expert tensor requires online lossy RTN quantization.
#[must_use]
pub fn audit_gguf_online_quant(gguf: &GgufLoader, meta: &GgufArchMeta) -> GgufOnlineQuantAudit {
    let mut audit = GgufOnlineQuantAudit::default();
    // On `FlashNextMoe` (`qwen4exp`), `F16`/`BF16` dense tensors load natively as `F16` without
    // online quantization (matching pre-quantized Safetensors behavior); only `F32` dense matrices
    // or high-precision MoE experts trigger online RTN.
    let quantizes_float_dense = |dt: GgmlType| {
        if meta.config.family == ModelFamily::FlashNextMoe {
            dt == GgmlType::F32
        } else {
            matches!(dt, GgmlType::F32 | GgmlType::F16 | GgmlType::BF16)
        }
    };
    let lm_name = if meta.config.tie_word_embeddings || !gguf.has_tensor("output.weight") {
        "token_embd.weight"
    } else {
        "output.weight"
    };
    if let Ok(info) = gguf.tensor_info(lm_name) {
        if quantizes_float_dense(info.ggml_type) {
            audit.float_dense_to_q8 = true;
            audit.first_online_rtn.get_or_insert((
                lm_name.to_owned(),
                info.ggml_type.name(),
                "Q8_0",
            ));
        }
    }
    for l in 0..meta.config.num_hidden_layers {
        let pfx = format!("blk.{l}");
        for suffix in GGUF_QUANTIZED_DENSE_SUFFIXES {
            let tname = format!("{pfx}.{suffix}");
            if let Ok(info) = gguf.tensor_info(&tname) {
                if quantizes_float_dense(info.ggml_type) {
                    audit.float_dense_to_q8 = true;
                    audit
                        .first_online_rtn
                        .get_or_insert((tname, info.ggml_type.name(), "Q8_0"));
                }
            }
        }
        if meta.config.has_moe() && meta.gu_dtype != TensorDType::Mxfp4G32 {
            let dst_label = if meta.gu_dtype == TensorDType::W3A16G64 {
                "W3A16_G64"
            } else {
                "W4A16_G32_ASYM"
            };
            let stacked_gu = gguf.has_tensor(&format!("{pfx}.ffn_gate_exps.weight"))
                || gguf.has_tensor(&format!("{pfx}.ffn_gate_up_exps.weight"));
            if stacked_gu {
                for suffix in [
                    "ffn_gate_exps.weight",
                    "ffn_up_exps.weight",
                    "ffn_gate_up_exps.weight",
                ] {
                    audit_gguf_moe_tensor(gguf, format!("{pfx}.{suffix}"), dst_label, &mut audit);
                }
            } else if gguf.has_tensor(&format!("{pfx}.ffn_gate.0.weight")) {
                for e in 0..meta.config.moe.num_experts {
                    audit_gguf_moe_tensor(
                        gguf,
                        format!("{pfx}.ffn_gate.{e}.weight"),
                        dst_label,
                        &mut audit,
                    );
                    audit_gguf_moe_tensor(
                        gguf,
                        format!("{pfx}.ffn_up.{e}.weight"),
                        dst_label,
                        &mut audit,
                    );
                }
            }
            let stacked_dn = format!("{pfx}.ffn_down_exps.weight");
            if gguf.has_tensor(&stacked_dn) {
                audit_gguf_moe_tensor(gguf, stacked_dn, dst_label, &mut audit);
            } else if gguf.has_tensor(&format!("{pfx}.ffn_down.0.weight")) {
                for e in 0..meta.config.moe.num_experts {
                    audit_gguf_moe_tensor(
                        gguf,
                        format!("{pfx}.ffn_down.{e}.weight"),
                        dst_label,
                        &mut audit,
                    );
                }
            }
        }
    }
    audit
}

fn audit_gguf_moe_tensor(
    gguf: &GgufLoader,
    tname: String,
    dst_label: &'static str,
    audit: &mut GgufOnlineQuantAudit,
) {
    if let Ok(info) = gguf.tensor_info(&tname) {
        if matches!(
            info.ggml_type,
            GgmlType::F32
                | GgmlType::F16
                | GgmlType::BF16
                | GgmlType::Q8_0
                | GgmlType::Q6_K
                | GgmlType::Q5_K
                | GgmlType::Q5_0
                | GgmlType::Q5_1
        ) {
            audit.high_prec_moe_to_w4 = true;
            if audit.first_online_rtn.is_none() {
                audit.first_online_rtn = Some((tname, info.ggml_type.name(), dst_label));
            }
        }
    }
}

/// Rejects GGUF checkpoints that would silently perform online lossy RTN quantization under
/// explicit `WeightPrecision::Native`.
pub fn require_native_gguf(gguf: &GgufLoader, meta: &GgufArchMeta) -> Result<(), HfError> {
    let audit = audit_gguf_online_quant(gguf, meta);
    if let Some((tensor, src_dt, dst_dt)) = audit.first_online_rtn {
        return Err(HfError::UnsupportedDtype(format!(
            "GGUF tensor `{tensor}` ({src_dt}) requires online RTN quantization to {dst_dt}, which is forbidden under weight_precision=native. Use an offline prequantized checkpoint (e.g. Q4_K/MXFP4 GGUF or AutoRound) or explicitly select --weight-precision auto (or --weight-precision q8)"
        )));
    }
    Ok(())
}

fn validate_gguf_dense_layer_dtypes(
    gguf: &GgufLoader,
    family: ModelFamily,
    num_hidden_layers: u32,
) -> Result<(), HfError> {
    if let Ok(emb) = gguf.tensor_info("token_embd.weight") {
        if !emb.ggml_type.is_supported_m1() {
            return Err(HfError::UnsupportedGgmlType {
                tensor: "token_embd.weight".into(),
                ggml_type: emb.ggml_type.name().to_owned(),
            });
        }
    }
    for global_t in ["output_hc_down.weight", "output_hc_up.weight"] {
        if gguf.has_tensor(global_t) {
            let dt = gguf.tensor_info(global_t)?.ggml_type;
            let _ = dense_ggml_target_dtype_for_family(family, dt, global_t)?;
        }
    }
    // Check every dense layer's GGML types up-front in Pass 1 so unsupported quants fail in `< 5 ms`.
    for l in 0..num_hidden_layers {
        let pfx = format!("blk.{l}");
        for suffix in GGUF_QUANTIZED_DENSE_SUFFIXES.iter().copied().chain([
            "ssm_alpha.weight",
            "ssm_beta.weight",
            "ssm_beta_alpha.weight",
            "ssm_conv1d.weight",
            "ple_conv1d.weight",
        ]) {
            let tname = format!("{pfx}.{suffix}");
            if gguf.has_tensor(&tname) {
                let dt = gguf.tensor_info(&tname)?.ggml_type;
                let _ = dense_ggml_target_dtype_for_family(family, dt, &tname)?;
            }
        }
    }
    Ok(())
}

fn resolve_gguf_rot_and_qk_norm(
    gguf: &GgufLoader,
    arch: &str,
    family: ModelFamily,
    dims: &GgufCoreDims,
    needs_rope_unpermute: bool,
) -> Result<(bool, u32, u32), HfError> {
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
        rope_theta: gguf
            .kv_f32(&format!("{arch}.rope.freq_base"))
            .unwrap_or(def_theta),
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

    let (moe_quant, gu_dtype, dn_dtype) =
        populate_gguf_family_ffn_config(gguf, arch, family, &dims, has_qkv_bias, &mut cfg)?;
    validate_gguf_dense_layer_dtypes(gguf, family, dims.num_hidden_layers)?;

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
    })
}

/// Pass-1 FlashNext/Qwen4 DHC-4, PLE shard, and embedded-MTP metadata probed from GGUF headers.
#[derive(Debug, Clone, Default)]
pub struct GgufFlashNextExtras {
    /// Per-layer attention DHC-4 descriptors.
    pub layer_dhc: Vec<Option<HfDynamicHcMeta>>,
    /// Per-layer MLP DHC-4 descriptors.
    pub layer_mlp_dhc: Vec<Option<HfDynamicHcMeta>>,
    /// Final output-head DHC-4 descriptor (`output_hc_*`).
    pub final_dhc: Option<HfDynamicHcMeta>,
    /// External/split Layer-1 PLE N-gram table metadata (`per_layer_token_embd.weight`), if present.
    pub ple_meta: Option<HfPleMeta>,
    /// `true` when an embedded `nextn` MTP layer (`blk.{num_layers}.nextn.eh_proj.weight`) exists.
    pub has_embedded_mtp: bool,
}

fn probe_gguf_dhc_block(
    gguf: &GgufLoader,
    down_candidates: &[String],
    up_name: &str,
    inject_separate: Option<&str>,
    lowrank: usize,
) -> Result<Option<HfDynamicHcMeta>, HfError> {
    let Some(down_name) = down_candidates.iter().find(|k| gguf.has_tensor(k)) else {
        return Ok(None);
    };
    if !gguf.has_tensor(up_name) {
        return Ok(None);
    }
    let d_dt = dense_ggml_target_dtype_for_family(
        ModelFamily::FlashNextMoe,
        gguf.tensor_info(down_name)?.ggml_type,
        down_name,
    )?;
    let u_dt = dense_ggml_target_dtype_for_family(
        ModelFamily::FlashNextMoe,
        gguf.tensor_info(up_name)?.ggml_type,
        up_name,
    )?;
    let dtype = join_dense_dtype(d_dt, u_dt);
    let up_k_pad = match dtype {
        TensorDType::Q8_0 => lowrank.next_multiple_of(128),
        _ => lowrank,
    };
    let has_inject = down_name.ends_with("_down_inject.weight")
        || inject_separate.is_some_and(|k| gguf.has_tensor(k));
    Ok(Some(HfDynamicHcMeta {
        dtype,
        lowrank,
        up_k_pad,
        has_inject,
    }))
}

fn probe_gguf_ple_meta(
    gguf: &GgufLoader,
    meta: &GgufArchMeta,
) -> Result<Option<HfPleMeta>, HfError> {
    let ple_l = meta.config.residual.ple_layer;
    let ple_key = format!("blk.{ple_l}.ple_key.weight");
    let ple_val = format!("blk.{ple_l}.ple_value.weight");
    if meta.config.residual.ple_dim == 0
        || !gguf.has_tensor("per_layer_token_embd.weight")
        || !gguf.has_tensor(&ple_key)
        || !gguf.has_tensor(&ple_val)
    {
        return Ok(None);
    }
    let (shard_path, byte_offset, info) = gguf.tensor_file_span("per_layer_token_embd.weight")?;
    if !info.ggml_type.is_supported_m1() {
        return Err(HfError::UnsupportedGgmlType {
            tensor: "per_layer_token_embd.weight".into(),
            ggml_type: info.ggml_type.name().to_owned(),
        });
    }
    let ple_dim = meta.config.residual.ple_dim as usize;
    if info.cols != ple_dim {
        return Err(HfError::InvalidShape(format!(
            "GGUF `per_layer_token_embd.weight` cols={} != ple_dim={ple_dim}",
            info.cols
        )));
    }
    let ple_dtype = match info.ggml_type {
        GgmlType::BF16 => HfPleDtype::Bf16,
        GgmlType::F16 => HfPleDtype::F16,
        other => HfPleDtype::Ggml {
            type_id: other as u32,
            block_elems: other.block_elems() as u16,
            block_bytes: other.block_bytes() as u16,
        },
    };
    let k_dt = dense_ggml_target_dtype_for_family(
        ModelFamily::FlashNextMoe,
        gguf.tensor_info(&ple_key)?.ggml_type,
        &ple_key,
    )?;
    let v_dt = dense_ggml_target_dtype_for_family(
        ModelFamily::FlashNextMoe,
        gguf.tensor_info(&ple_val)?.ggml_type,
        &ple_val,
    )?;
    let conv_k = gguf
        .kv_u32(&format!("{}.ple.conv_kernel", meta.arch))
        .unwrap_or(4) as usize;
    let eos_token_id = gguf
        .kv_val(&format!("{}.ple.eos_token_id", meta.arch))
        .and_then(super::GgufValue::as_i64)
        .unwrap_or(248_044);
    Ok(Some(HfPleMeta {
        proj_dtype: join_dense_dtype(k_dt, v_dt),
        conv_k,
        ple_dim,
        total_rows: info.total_rows as u64,
        shards: vec![HfPleShardSpan {
            shard_index: 0,
            path: shard_path.to_path_buf(),
            byte_offset,
            byte_len: info.byte_len,
            row_start: 0,
            row_count: info.total_rows as u64,
            dtype: ple_dtype,
            scale_span: None,
        }],
        weight_scale: None,
        eos_token_id,
    }))
}

/// Probes Pass-1 DHC-4, PLE N-gram shard spans, and MTP availability for `FlashNextMoe` GGUFs.
pub fn probe_gguf_flash_next_extras(
    gguf: &GgufLoader,
    meta: &GgufArchMeta,
) -> Result<GgufFlashNextExtras, HfError> {
    if meta.config.family != ModelFamily::FlashNextMoe {
        return Ok(GgufFlashNextExtras::default());
    }
    let nl = meta.config.num_hidden_layers as usize;
    let lr = meta.config.residual.hc_lowrank as usize;
    let mut layer_dhc = Vec::with_capacity(nl);
    let mut layer_mlp_dhc = Vec::with_capacity(nl);
    for l in 0..nl {
        layer_dhc.push(probe_gguf_dhc_block(
            gguf,
            &[
                format!("blk.{l}.hc_attn_down_inject.weight"),
                format!("blk.{l}.hc_attn_down.weight"),
            ],
            &format!("blk.{l}.hc_attn_up.weight"),
            Some(&format!("blk.{l}.hc_attn_inject.weight")),
            lr,
        )?);
        layer_mlp_dhc.push(probe_gguf_dhc_block(
            gguf,
            &[
                format!("blk.{l}.hc_ffn_down_inject.weight"),
                format!("blk.{l}.hc_ffn_down.weight"),
            ],
            &format!("blk.{l}.hc_ffn_up.weight"),
            Some(&format!("blk.{l}.hc_ffn_inject.weight")),
            lr,
        )?);
    }
    let final_dhc = probe_gguf_dhc_block(
        gguf,
        &["output_hc_down.weight".to_owned()],
        "output_hc_up.weight",
        None,
        lr,
    )?;
    let ple_meta = probe_gguf_ple_meta(gguf, meta)?;
    let has_embedded_mtp = gguf
        .kv_u32(&format!("{}.nextn_predict_layers", meta.arch))
        .unwrap_or(0)
        >= 1
        && gguf.has_tensor(&format!("blk.{nl}.nextn.eh_proj.weight"));

    Ok(GgufFlashNextExtras {
        layer_dhc,
        layer_mlp_dhc,
        final_dhc,
        ple_meta,
        has_embedded_mtp,
    })
}
