//! Metadata-only Pass-1 Safetensors dtype and dimension probes.

use xedeek_core::quant::w4a16::W4A16G128Spec;
use xedeek_core::TensorDType;

use crate::prequant::{
    loader_has_fp8_per_channel, loader_has_mxfp8, loader_has_nvfp4, loader_has_prequant,
    MoeQuantMode,
};
use crate::safetensors::SafetensorsLoader;
use crate::HfError;

fn probe_prefixes_dtype(
    loader: &SafetensorsLoader,
    prefixes: &[&str],
    fallback_dtype: TensorDType,
) -> TensorDType {
    if prefixes.iter().all(|p| loader_has_nvfp4(loader, p)) {
        TensorDType::Nvfp4G16
    } else if prefixes.iter().any(|p| loader_has_prequant(loader, p)) {
        TensorDType::W4A16G128
    } else if prefixes.iter().all(|p| loader_has_mxfp8(loader, p)) {
        TensorDType::Mxfp8G32
    } else if prefixes
        .iter()
        .all(|p| loader_has_fp8_per_channel(loader, p))
    {
        TensorDType::Fp8E4M3
    } else {
        fallback_dtype
    }
}

/// Metadata-only Pass-1 probe returning the effective packed [`TensorDType`] of `prefix`.
#[must_use]
pub fn probe_linear_dtype(
    loader: &SafetensorsLoader,
    prefix: &str,
    fallback_dtype: TensorDType,
) -> TensorDType {
    probe_prefixes_dtype(loader, &[prefix], fallback_dtype)
}

/// Metadata-only Pass-1 probe for a fused `(Q, K, V)` projection.
#[must_use]
pub fn probe_qkv_dtype(
    loader: &SafetensorsLoader,
    q_prefix: &str,
    k_prefix: &str,
    v_prefix: &str,
    fallback_dtype: TensorDType,
) -> TensorDType {
    probe_prefixes_dtype(loader, &[q_prefix, k_prefix, v_prefix], fallback_dtype)
}

/// Metadata-only Pass-1 probe for a fused `(gate, up)` projection.
#[must_use]
pub fn probe_gate_up_dtype(
    loader: &SafetensorsLoader,
    gate_prefix: &str,
    up_prefix: &str,
    fallback_dtype: TensorDType,
) -> TensorDType {
    probe_prefixes_dtype(loader, &[gate_prefix, up_prefix], fallback_dtype)
}

/// Metadata-only Pass-1 probe for single-projection `ReLU^2` MoE routed expert `(up, down)` dtypes.
#[must_use]
pub fn probe_relu2_expert_dtypes(
    loader: &SafetensorsLoader,
    layer_prefix: &str,
    layer: usize,
    moe_quant: MoeQuantMode,
) -> (TensorDType, TensorDType) {
    let base = if loader_has_nvfp4(
        loader,
        &format!("{layer_prefix}{layer}.mixer.experts.0.up_proj"),
    ) || loader_has_prequant(
        loader,
        &format!("{layer_prefix}{layer}.mixer.experts.0.up_proj"),
    ) {
        format!("{layer_prefix}{layer}.mixer.experts")
    } else {
        format!("{layer_prefix}{layer}.mlp.experts")
    };
    let pick = |suffix, fb| {
        if loader_has_nvfp4(loader, &format!("{base}.0.{suffix}")) {
            TensorDType::Nvfp4G16
        } else {
            fb
        }
    };
    (
        pick("up_proj", moe_quant.gate_up_dtype()),
        pick("down_proj", moe_quant.down_dtype()),
    )
}

/// Metadata-only Pass-1 probe for layer `layer`'s MoE routed expert `(gate_up, down)` dtypes.
#[must_use]
pub fn probe_expert_dtypes(
    loader: &SafetensorsLoader,
    layer_prefix: &str,
    layer: usize,
    moe_quant: MoeQuantMode,
) -> (TensorDType, TensorDType) {
    let pick = |suffix, fb| {
        if loader_has_nvfp4(
            loader,
            &format!("{layer_prefix}{layer}.mlp.experts.0.{suffix}"),
        ) {
            TensorDType::Nvfp4G16
        } else {
            fb
        }
    };
    (
        pick("gate_proj", moe_quant.gate_up_dtype()),
        pick("down_proj", moe_quant.down_dtype()),
    )
}

pub(crate) fn probe_linear_dims(
    loader: &SafetensorsLoader,
    prefix: &str,
) -> Result<Option<(usize, usize)>, HfError> {
    let w_key = format!("{prefix}.weight");
    if loader.has(&w_key) {
        let sh = &loader.tensor_info(&w_key)?.2.shape;
        return Ok((sh.len() == 2).then(|| (sh[0], sh[1])));
    }
    let qw_key = format!("{prefix}.qweight");
    if loader.has(&qw_key) {
        let sh = &loader.tensor_info(&qw_key)?.2.shape;
        return Ok((sh.len() == 2).then(|| (sh[1], sh[0] * W4A16G128Spec::PACK_PER_U32)));
    }
    let wp_key = format!("{prefix}.weight_packed");
    if loader.has(&wp_key) {
        let sh = &loader.tensor_info(&wp_key)?.2.shape;
        let mult = if loader.has(&format!("{prefix}.weight_global_scale")) {
            2
        } else {
            W4A16G128Spec::PACK_PER_U32
        };
        return Ok((sh.len() == 2).then(|| (sh[0], sh[1] * mult)));
    }
    Ok(None)
}
