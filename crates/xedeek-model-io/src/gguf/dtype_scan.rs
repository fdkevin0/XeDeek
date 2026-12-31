//! GGUF dense and MoE quantization target mapping, bias validation, and multi-layer expert scanning.

use xedeek_core::{ModelConfig, ModelFamily, TensorDType};

use super::dequant::{GdnVHeadUntile, RopeRowUnpermute};
use super::{GgmlType, GgufLoader};
use crate::prequant::MoeQuantMode;
use crate::HfError;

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
        | GgmlType::Q2_K
        | GgmlType::Q2_0
        | GgmlType::IQ2_XXS
        | GgmlType::IQ2_XS
        | GgmlType::IQ2_S
        | GgmlType::IQ1_M => Ok(TensorDType::W4A16G32Asym),
        GgmlType::IQ4_XS => Ok(TensorDType::Iq4Xs),
        GgmlType::Q3_K => Ok(TensorDType::Q3K),
        GgmlType::IQ3_XXS => Ok(TensorDType::Iq3Xxs),
        GgmlType::IQ3_S => Ok(TensorDType::Iq3S),
        GgmlType::Q6_K => Ok(TensorDType::Q6K),
        GgmlType::Q5_K => Ok(TensorDType::Q5K),
        GgmlType::F16 | GgmlType::BF16
            if matches!(family, ModelFamily::FlashNextMoe | ModelFamily::NemotronH) =>
        {
            Ok(TensorDType::F16)
        }
        GgmlType::F32
        | GgmlType::F16
        | GgmlType::BF16
        | GgmlType::Q8_0
        | GgmlType::Q5_0
        | GgmlType::Q5_1 => Ok(TensorDType::Q8_0),
        other => Err(HfError::UnsupportedGgmlType {
            tensor: tensor_name.to_owned(),
            ggml_type: other.name().to_owned(),
        }),
    }
}

/// Maps a single GGUF MoE routed-expert [`GgmlType`] to its native [`TensorDType`].
pub fn moe_ggml_target_dtype(
    ggml_type: GgmlType,
    tensor_name: &str,
) -> Result<TensorDType, HfError> {
    match ggml_type {
        GgmlType::MXFP4 => Ok(TensorDType::Mxfp4G32),
        GgmlType::IQ4_XS => Ok(TensorDType::Iq4Xs),
        GgmlType::Q3_K => Ok(TensorDType::Q3K),
        GgmlType::IQ3_XXS => Ok(TensorDType::Iq3Xxs),
        GgmlType::IQ3_S => Ok(TensorDType::Iq3S),
        GgmlType::Q2_K => Ok(TensorDType::Q2K),
        GgmlType::Q2_0 => Ok(TensorDType::Q2_0),
        GgmlType::IQ2_XXS => Ok(TensorDType::Iq2Xxs),
        GgmlType::IQ2_XS => Ok(TensorDType::Iq2Xs),
        GgmlType::IQ2_S => Ok(TensorDType::Iq2S),
        GgmlType::IQ1_M => Ok(TensorDType::W3A16G64),
        GgmlType::Q4_K
        | GgmlType::Q4_0
        | GgmlType::Q4_1
        | GgmlType::IQ4_NL
        | GgmlType::Q5_0
        | GgmlType::Q5_1
        | GgmlType::Q5_K
        | GgmlType::Q6_K
        | GgmlType::Q8_0
        | GgmlType::F16
        | GgmlType::BF16
        | GgmlType::F32 => Ok(TensorDType::W4A16G32Asym),
        other => Err(HfError::UnsupportedGgmlType {
            tensor: tensor_name.to_owned(),
            ggml_type: other.name().to_owned(),
        }),
    }
}

/// Joins two dense target dtypes to their common kernel precision (`a == b` preserved;
/// `F16` dominates; mixed quantized dtypes promote to `Q8_0`).
#[must_use]
pub const fn join_dense_dtype(a: TensorDType, b: TensorDType) -> TensorDType {
    if a as u32 == b as u32 {
        a
    } else if matches!(a, TensorDType::F16) || matches!(b, TensorDType::F16) {
        TensorDType::F16
    } else {
        TensorDType::Q8_0
    }
}

pub(super) fn validate_layer_biases(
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
                if bad_suffix == "ssm_conv1d.bias" && family == ModelFamily::NemotronH {
                    continue;
                }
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
                ModelFamily::Qwen38Dense
                    | ModelFamily::FlashNextMoe
                    | ModelFamily::MlaMoe
                    | ModelFamily::NemotronH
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

pub(super) type ScannedMoeQuants = (
    MoeQuantMode,
    TensorDType,
    TensorDType,
    Vec<(TensorDType, TensorDType)>,
);

pub(super) fn probe_gguf_single_moe_layer_dtypes(
    gguf: &GgufLoader,
    layer: u32,
    num_experts: u32,
) -> Result<Option<(TensorDType, TensorDType)>, HfError> {
    let pfx = format!("blk.{layer}");
    let (ge, ue, gue, de) = (
        format!("{pfx}.ffn_gate_exps.weight"),
        format!("{pfx}.ffn_up_exps.weight"),
        format!("{pfx}.ffn_gate_up_exps.weight"),
        format!("{pfx}.ffn_down_exps.weight"),
    );
    let mut gu_dt = None;
    let mut dn_dt = None;
    let join_gu = |a: TensorDType, b: TensorDType| {
        if a == b {
            a
        } else {
            TensorDType::W4A16G32Asym
        }
    };
    if gguf.has_tensor(&ge) && gguf.has_tensor(&ue) {
        let g = moe_ggml_target_dtype(gguf.tensor_info(&ge)?.ggml_type, &ge)?;
        let u = moe_ggml_target_dtype(gguf.tensor_info(&ue)?.ggml_type, &ue)?;
        gu_dt = Some(join_gu(g, u));
    } else if gguf.has_tensor(&gue) {
        gu_dt = Some(moe_ggml_target_dtype(
            gguf.tensor_info(&gue)?.ggml_type,
            &gue,
        )?);
    } else if gguf.has_tensor(&ue) {
        gu_dt = Some(moe_ggml_target_dtype(
            gguf.tensor_info(&ue)?.ggml_type,
            &ue,
        )?);
    } else if gguf.has_tensor(&format!("{pfx}.ffn_gate.0.weight")) {
        let mut acc: Option<TensorDType> = None;
        for e in 0..num_experts {
            let gk = format!("{pfx}.ffn_gate.{e}.weight");
            let uk = format!("{pfx}.ffn_up.{e}.weight");
            let g = moe_ggml_target_dtype(gguf.tensor_info(&gk)?.ggml_type, &gk)?;
            let u = moe_ggml_target_dtype(gguf.tensor_info(&uk)?.ggml_type, &uk)?;
            let pair = join_gu(g, u);
            acc = Some(acc.map_or(pair, |prev| join_gu(prev, pair)));
        }
        gu_dt = acc;
    } else if gguf.has_tensor(&format!("{pfx}.ffn_up.0.weight")) {
        let mut acc: Option<TensorDType> = None;
        for e in 0..num_experts {
            let uk = format!("{pfx}.ffn_up.{e}.weight");
            let u = moe_ggml_target_dtype(gguf.tensor_info(&uk)?.ggml_type, &uk)?;
            acc = Some(acc.map_or(u, |prev| join_gu(prev, u)));
        }
        gu_dt = acc;
    }

    if gguf.has_tensor(&de) {
        dn_dt = Some(moe_ggml_target_dtype(
            gguf.tensor_info(&de)?.ggml_type,
            &de,
        )?);
    } else if gguf.has_tensor(&format!("{pfx}.ffn_down.0.weight")) {
        let mut acc: Option<TensorDType> = None;
        for e in 0..num_experts {
            let dk = format!("{pfx}.ffn_down.{e}.weight");
            let d = moe_ggml_target_dtype(gguf.tensor_info(&dk)?.ggml_type, &dk)?;
            acc = Some(acc.map_or(d, |prev| join_gu(prev, d)));
        }
        dn_dt = acc;
    }

    Ok(match (gu_dt, dn_dt) {
        (Some(g), Some(d)) => Some((g, d)),
        (Some(g), None) => Some((g, g)),
        (None, Some(d)) => Some((d, d)),
        (None, None) => None,
    })
}

pub(super) fn scan_all_moe_layers_expert_dtypes(
    gguf: &GgufLoader,
    family: ModelFamily,
    first_moe_layer: u32,
    num_layers: u32,
    num_experts: u32,
) -> Result<ScannedMoeQuants, HfError> {
    let mut per_layer =
        vec![(TensorDType::W4A16G32Asym, TensorDType::W4A16G32Asym); num_layers as usize];
    let mut saw_any = false;
    let mut all_mxfp4 = true;
    let mut first_pair: Option<(TensorDType, TensorDType)> = None;

    for l in first_moe_layer..num_layers {
        if let Some((g, d)) = probe_gguf_single_moe_layer_dtypes(gguf, l, num_experts)? {
            saw_any = true;
            if g != TensorDType::Mxfp4G32 || d != TensorDType::Mxfp4G32 {
                all_mxfp4 = false;
            }
            if first_pair.is_none() {
                first_pair = Some((g, d));
            }
            per_layer[l as usize] = (g, d);
        }
    }

    if family == ModelFamily::GptOssMoe {
        if saw_any && !all_mxfp4 {
            return Err(HfError::UnsupportedDtype(
                "gpt-oss GGUF routed experts must use native MXFP4 (type 39)".into(),
            ));
        }
        per_layer.fill((TensorDType::Mxfp4G32, TensorDType::Mxfp4G32));
        return Ok((
            MoeQuantMode::W4a16G32Asym,
            TensorDType::Mxfp4G32,
            TensorDType::Mxfp4G32,
            per_layer,
        ));
    }

    let (gu_dt, dn_dt) =
        first_pair.unwrap_or((TensorDType::W4A16G32Asym, TensorDType::W4A16G32Asym));
    let mode = if gu_dt == TensorDType::W3A16G64 && dn_dt == TensorDType::W3A16G64 {
        MoeQuantMode::W3a16G64
    } else {
        MoeQuantMode::W4a16G32Asym
    };
    Ok((mode, gu_dt, dn_dt, per_layer))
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
    "ssm_in.weight",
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

pub(super) fn validate_gguf_dense_layer_dtypes(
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
    /// Effective routed MoE `gate_up` dtype (`Mxfp4G32` for `gpt-oss`, first/dominant MoE layer otherwise).
    pub gu_dtype: TensorDType,
    /// Effective routed MoE `down` dtype (`Mxfp4G32` for `gpt-oss`, first/dominant MoE layer otherwise).
    pub dn_dtype: TensorDType,
    /// Per-layer routed MoE `(gate_up_dtype, down_dtype)` (`len == config.num_hidden_layers`,
    /// enabling mixed-format RCO models such as `Q2_0`+`Q4_K` or `IQ1_M`+`IQ2_XXS`).
    pub layer_moe_quants: Vec<(TensorDType, TensorDType)>,
    /// Optional embedded MTP layer (`blk.{num_hidden_layers}`) routed MoE `(gate_up, down)` dtypes.
    pub mtp_moe_quants: Option<(TensorDType, TensorDType)>,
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

pub(super) fn kv_u32_or_uniform_array(
    gguf: &GgufLoader,
    key: &str,
) -> Result<Option<u32>, HfError> {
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

pub(super) fn req_arch_u32(gguf: &GgufLoader, arch: &str, suffix: &str) -> Result<u32, HfError> {
    let key = format!("{arch}.{suffix}");
    kv_u32_or_uniform_array(gguf, &key)?
        .ok_or_else(|| HfError::InvalidInput(format!("GGUF missing required key `{key}`")))
}

/// Reads an optional `u32` scalar or per-layer integer array where `0` entries (e.g. GDN layers
/// omitting KV heads) are ignored and all non-zero entries across `0..num_layers` must agree.
pub(super) fn kv_u32_or_nonzero_uniform_array(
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

pub(super) fn req_gguf_moe_inter_and_count(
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
