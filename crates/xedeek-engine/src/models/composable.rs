//! Tier-1 dense [`ModelPlan`] lowering for `Qwen3DenseRunner::load_from_plan`.

pub use xedeek_core::arch::EngineRoute;
use xedeek_core::arch::{ChannelMixerSpec, ModelPlan, ResidualSpec, ScheduleSpec, TokenMixerSpec};
use xedeek_core::{ModelConfig, ModelFamily};

use crate::EngineError;

/// Validates that `plan` is executable on Tier-1 `Qwen3DenseRunner` (linear standard-residual
/// GQA-128 + DenseMlp) and lowers it to a [`ModelConfig`] plus per-layer `(qk_norm, intermediate_size)`.
pub fn plan_to_dense_config(
    plan: &ModelPlan,
) -> Result<(ModelConfig, Vec<(bool, usize)>), EngineError> {
    plan.validate()?;
    if !matches!(plan.schedule, ScheduleSpec::Linear) {
        return Err(EngineError::InvalidInput(
            "Tier-1 dense execution requires ScheduleSpec::Linear".into(),
        ));
    }
    if !matches!(plan.residual, ResidualSpec::Standard) {
        return Err(EngineError::InvalidInput(
            "Tier-1 dense execution requires ResidualSpec::Standard".into(),
        ));
    }

    let mut layer_specs = Vec::with_capacity(plan.layers.len());
    let mut first_gqa: Option<(u32, u32, bool)> = None;
    let mut max_inter = 0u32;

    for (idx, layer) in plan.layers.iter().enumerate() {
        let (n_heads, n_kv_heads, qk_norm) = match layer.token_mixer {
            TokenMixerSpec::Gqa {
                n_heads,
                n_kv_heads,
                head_dim: 128,
                qk_norm,
                sinks: false,
                qsa_indexer: false,
                kv_source_layer: None,
                ..
            } => (n_heads, n_kv_heads, qk_norm),
            ref other => {
                return Err(EngineError::InvalidInput(format!(
                    "Tier-1 dense execution requires GQA-128 token mixers (layer {idx} has {other:?})"
                )));
            }
        };
        let ChannelMixerSpec::DenseMlp {
            intermediate_size, ..
        } = layer.channel_mixer
        else {
            return Err(EngineError::InvalidInput(format!(
                "Tier-1 dense execution requires DenseMlp channel mixers (layer {idx})"
            )));
        };
        let (h0, kv0, _) = *first_gqa.get_or_insert((n_heads, n_kv_heads, qk_norm));
        if n_heads != h0 || n_kv_heads != kv0 {
            return Err(EngineError::InvalidInput(format!(
                "layer {idx} GQA heads ({n_heads}/{n_kv_heads}) differ from layer 0 ({h0}/{kv0})"
            )));
        }
        max_inter = max_inter.max(intermediate_size);
        layer_specs.push((qk_norm, intermediate_size as usize));
    }

    let (n_heads, n_kv_heads, has_qk_norm) = first_gqa.unwrap_or((1, 1, false));
    let mut cfg = ModelConfig {
        family: ModelFamily::Qwen3Dense,
        num_hidden_layers: plan.layers.len() as u32,
        hidden_size: plan.dims.hidden_size,
        intermediate_size: max_inter,
        num_attention_heads: n_heads,
        num_key_value_heads: n_kv_heads,
        head_dim: 128,
        vocab_size: plan.dims.vocab_size,
        active_lm_head_vocab: plan.dims.active_vocab_size,
        max_position_embeddings: plan.dims.max_position_embeddings,
        rms_norm_eps: plan.dims.rms_norm_eps,
        rope_theta: plan.rope.theta,
        tie_word_embeddings: plan.dims.tie_word_embeddings,
        has_qk_norm,
        partial_rotary_dim: plan.rope.partial_rotary_dim,
        ..ModelConfig::default()
    };
    cfg.normalize_active_vocab();
    Ok((cfg, layer_specs))
}

#[cfg(test)]
mod tests {
    use xedeek_core::arch::{
        AttnWindow, ChannelMixerSpec, CoreDims, LayerPlan, ModelPlan, ModelQuantSpec, ResidualSpec,
        RopeSpec, ScheduleSpec, TensorNamingSpec, TokenMixerSpec,
    };
    use xedeek_core::AttnGateType;

    use super::plan_to_dense_config;

    fn dense_plan(layers: Vec<(u32, bool, u32)>, residual: ResidualSpec) -> ModelPlan {
        ModelPlan {
            dims: CoreDims {
                hidden_size: 2048,
                ..CoreDims::default()
            },
            rope: RopeSpec::default(),
            residual,
            schedule: ScheduleSpec::Linear,
            layers: layers
                .into_iter()
                .enumerate()
                .map(|(i, (hd, qk_norm, inter))| LayerPlan {
                    layer_idx: i as u32,
                    token_mixer: TokenMixerSpec::Gqa {
                        n_heads: 16,
                        n_kv_heads: 4,
                        head_dim: hd,
                        qk_norm,
                        attn_bias: false,
                        output_gate: AttnGateType::None,
                        window: AttnWindow::Full,
                        sinks: false,
                        qsa_indexer: false,
                        kv_source_layer: None,
                    },
                    channel_mixer: ChannelMixerSpec::DenseMlp {
                        intermediate_size: inter,
                        bias: false,
                    },
                })
                .collect(),
            ple_layers: vec![],
            logit_softcap: None,
            quant: ModelQuantSpec::default(),
            tensor_map: TensorNamingSpec::default(),
        }
    }

    #[test]
    fn lowers_per_layer_dense_plan_and_rejects_unsupported_ops() {
        let p = dense_plan(
            vec![(128, true, 4096), (128, false, 6144)],
            ResidualSpec::Standard,
        );
        let (cfg, layers) = plan_to_dense_config(&p).unwrap();
        assert_eq!(cfg.intermediate_size, 6144);
        assert_eq!(layers, vec![(true, 4096), (false, 6144)]);

        assert!(
            plan_to_dense_config(&dense_plan(vec![(64, false, 4096)], ResidualSpec::Standard))
                .is_err()
        );
        assert!(plan_to_dense_config(&dense_plan(
            vec![(128, false, 4096)],
            ResidualSpec::AttnRes { block_size: 2 }
        ))
        .is_err());
    }
}
