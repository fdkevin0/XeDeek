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

/// Validates that `plan` is executable on `HybridMoeTarget` (linear standard-residual GQA-128 +
/// uniform SparseMoE across all layers) and lowers it to a [`ModelConfig`].
pub fn plan_to_hybrid_moe_config(plan: &ModelPlan) -> Result<ModelConfig, EngineError> {
    plan.validate()?;
    if !matches!(plan.schedule, ScheduleSpec::Linear)
        || !matches!(plan.residual, ResidualSpec::Standard)
    {
        return Err(EngineError::InvalidInput(
            "HybridMoe execution requires ScheduleSpec::Linear and ResidualSpec::Standard".into(),
        ));
    }
    let mut first_gqa: Option<(u32, u32, bool)> = None;
    let mut first_moe: Option<(u32, u32, u32)> = None;
    for (idx, layer) in plan.layers.iter().enumerate() {
        let TokenMixerSpec::Gqa {
            n_heads,
            n_kv_heads,
            head_dim: 128,
            qk_norm,
            sinks: false,
            qsa_indexer: false,
            kv_source_layer: None,
            ..
        } = layer.token_mixer
        else {
            return Err(EngineError::InvalidInput(format!(
                "HybridMoe execution requires GQA-128 token mixers (layer {idx})"
            )));
        };
        let ChannelMixerSpec::SparseMoe {
            num_experts,
            top_k,
            moe_intermediate_size,
            tied_expert_layer: None,
            ..
        } = layer.channel_mixer
        else {
            return Err(EngineError::InvalidInput(format!(
                "HybridMoe execution requires untied SparseMoe channel mixers (layer {idx})"
            )));
        };
        let g = (n_heads, n_kv_heads, qk_norm);
        if *first_gqa.get_or_insert(g) != g {
            return Err(EngineError::InvalidInput(format!(
                "layer {idx} GQA spec differs from layer 0"
            )));
        }
        let m = (num_experts, top_k, moe_intermediate_size);
        if *first_moe.get_or_insert(m) != m {
            return Err(EngineError::InvalidInput(format!(
                "layer {idx} SparseMoe spec differs from layer 0"
            )));
        }
    }
    let (n_heads, n_kv_heads, has_qk_norm) = first_gqa.unwrap_or((1, 1, false));
    let (num_experts, num_experts_per_tok, moe_intermediate_size) = first_moe.unwrap_or((0, 0, 0));
    let mut cfg = ModelConfig {
        family: ModelFamily::HybridMoe,
        num_hidden_layers: plan.layers.len() as u32,
        hidden_size: plan.dims.hidden_size,
        num_attention_heads: n_heads,
        num_key_value_heads: n_kv_heads,
        head_dim: 128,
        num_experts,
        num_experts_per_tok,
        moe_intermediate_size,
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
    Ok(cfg)
}

struct MlaMoeLayerSpecs {
    n_heads: u32,
    q_lora_rank: u32,
    kv_lora_rank: u32,
    qk_nope_head_dim: u32,
    qk_rope_head_dim: u32,
    v_head_dim: u32,
    dense_inter: u32,
    first_moe_idx: u32,
    num_experts: u32,
    num_experts_per_tok: u32,
    moe_intermediate_size: u32,
}

fn collect_mla_moe_layer_specs(
    layers: &[xedeek_core::arch::LayerPlan],
) -> Result<MlaMoeLayerSpecs, EngineError> {
    let mut first_mla: Option<(u32, u32, u32, u32, u32, u32)> = None;
    let mut first_moe_idx: Option<usize> = None;
    let mut dense_inter = 0u32;
    let mut moe_spec: Option<(u32, u32, u32)> = None;

    for (idx, layer) in layers.iter().enumerate() {
        let TokenMixerSpec::Mla {
            n_heads,
            q_lora_rank,
            kv_lora_rank,
            qk_nope_head_dim,
            qk_rope_head_dim,
            v_head_dim,
        } = layer.token_mixer
        else {
            return Err(EngineError::InvalidInput(format!(
                "MlaMoe execution requires MLA token mixers (layer {idx})"
            )));
        };
        let mla = (
            n_heads,
            q_lora_rank,
            kv_lora_rank,
            qk_nope_head_dim,
            qk_rope_head_dim,
            v_head_dim,
        );
        if *first_mla.get_or_insert(mla) != mla {
            return Err(EngineError::InvalidInput(format!(
                "layer {idx} MLA dims differ from layer 0"
            )));
        }
        match layer.channel_mixer {
            ChannelMixerSpec::DenseMlp {
                intermediate_size, ..
            } => {
                if first_moe_idx.is_some() {
                    return Err(EngineError::InvalidInput(format!(
                        "MlaMoe dense layers must precede MoE layers (dense layer {idx})"
                    )));
                }
                dense_inter = dense_inter.max(intermediate_size);
            }
            ChannelMixerSpec::SparseMoe {
                num_experts,
                top_k,
                moe_intermediate_size,
                tied_expert_layer: None,
                ..
            } => {
                let _ = first_moe_idx.get_or_insert(idx);
                let ms = (num_experts, top_k, moe_intermediate_size);
                if *moe_spec.get_or_insert(ms) != ms {
                    return Err(EngineError::InvalidInput(format!(
                        "layer {idx} MLA SparseMoe spec differs from earlier MoE layer"
                    )));
                }
            }
            ChannelMixerSpec::SparseMoe { .. } => {
                return Err(EngineError::InvalidInput(format!(
                    "MlaMoe execution does not support tied expert layers (layer {idx})"
                )));
            }
        }
    }
    let (n_heads, q_lora_rank, kv_lora_rank, qk_nope_head_dim, qk_rope_head_dim, v_head_dim) =
        first_mla.unwrap_or((1, 0, 512, 192, 64, 256));
    let (num_experts, num_experts_per_tok, moe_intermediate_size) = moe_spec.ok_or_else(|| {
        EngineError::InvalidInput("MlaMoe execution requires at least one SparseMoe layer".into())
    })?;
    Ok(MlaMoeLayerSpecs {
        n_heads,
        q_lora_rank,
        kv_lora_rank,
        qk_nope_head_dim,
        qk_rope_head_dim,
        v_head_dim,
        dense_inter,
        first_moe_idx: first_moe_idx.unwrap_or(0) as u32,
        num_experts,
        num_experts_per_tok,
        moe_intermediate_size,
    })
}

/// Validates that `plan` is executable on `MlaMoeTarget` (linear standard-residual MLA token
/// mixers with leading dense MLP layers followed by SparseMoE layers) and lowers it to a
/// [`ModelConfig`].
pub fn plan_to_mla_moe_config(plan: &ModelPlan) -> Result<ModelConfig, EngineError> {
    plan.validate()?;
    if !matches!(plan.schedule, ScheduleSpec::Linear)
        || !matches!(plan.residual, ResidualSpec::Standard)
    {
        return Err(EngineError::InvalidInput(
            "MlaMoe execution requires ScheduleSpec::Linear and ResidualSpec::Standard".into(),
        ));
    }
    let specs = collect_mla_moe_layer_specs(&plan.layers)?;
    let mut cfg = ModelConfig {
        family: ModelFamily::MlaMoe,
        num_hidden_layers: plan.layers.len() as u32,
        hidden_size: plan.dims.hidden_size,
        intermediate_size: specs.dense_inter,
        num_attention_heads: specs.n_heads,
        num_key_value_heads: specs.n_heads,
        head_dim: specs.qk_nope_head_dim + specs.qk_rope_head_dim,
        q_lora_rank: specs.q_lora_rank,
        kv_lora_rank: specs.kv_lora_rank,
        qk_nope_head_dim: specs.qk_nope_head_dim,
        qk_rope_head_dim: specs.qk_rope_head_dim,
        v_head_dim: specs.v_head_dim,
        first_k_dense_replace: specs.first_moe_idx,
        num_experts: specs.num_experts,
        num_experts_per_tok: specs.num_experts_per_tok,
        moe_intermediate_size: specs.moe_intermediate_size,
        vocab_size: plan.dims.vocab_size,
        active_lm_head_vocab: plan.dims.active_vocab_size,
        max_position_embeddings: plan.dims.max_position_embeddings,
        rms_norm_eps: plan.dims.rms_norm_eps,
        rope_theta: plan.rope.theta,
        tie_word_embeddings: plan.dims.tie_word_embeddings,
        ..ModelConfig::default()
    };
    cfg.normalize_active_vocab();
    Ok(cfg)
}

#[cfg(test)]
mod tests {
    use xedeek_core::arch::{
        AttnWindow, ChannelMixerSpec, CoreDims, LayerPlan, ModelPlan, ModelQuantSpec, ResidualSpec,
        RopeSpec, ScheduleSpec, TensorNamingSpec, TokenMixerSpec,
    };
    use xedeek_core::{AttnGateType, TensorDType};

    use super::{plan_to_dense_config, plan_to_hybrid_moe_config, plan_to_mla_moe_config};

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

    #[test]
    fn lowers_hybrid_moe_and_mla_moe_plans_and_rejects_misordered_layers() {
        let mut hm = dense_plan(
            vec![(128, true, 4096), (128, true, 4096)],
            ResidualSpec::Standard,
        );
        let moe = ChannelMixerSpec::SparseMoe {
            num_experts: 64,
            top_k: 4,
            moe_intermediate_size: 1024,
            gu_dtype: TensorDType::W4A16G128,
            dn_dtype: TensorDType::W4A16G128,
            tied_expert_layer: None,
        };
        hm.layers[0].channel_mixer = moe.clone();
        hm.layers[1].channel_mixer = moe.clone();
        let hm_cfg = plan_to_hybrid_moe_config(&hm).unwrap();
        assert_eq!(
            (
                hm_cfg.num_experts,
                hm_cfg.num_experts_per_tok,
                hm_cfg.moe_intermediate_size
            ),
            (64, 4, 1024)
        );

        // MLA with 1 leading dense layer + 1 MoE layer lowers cleanly.
        let mla_tok = TokenMixerSpec::Mla {
            n_heads: 20,
            q_lora_rank: 768,
            kv_lora_rank: 512,
            qk_nope_head_dim: 192,
            qk_rope_head_dim: 64,
            v_head_dim: 256,
        };
        let mut mla = dense_plan(
            vec![(128, false, 4096), (128, false, 4096)],
            ResidualSpec::Standard,
        );
        mla.layers[0].token_mixer = mla_tok.clone();
        mla.layers[1].token_mixer = mla_tok;
        mla.layers[1].channel_mixer = moe;
        let mla_cfg = plan_to_mla_moe_config(&mla).unwrap();
        assert_eq!(mla_cfg.first_k_dense_replace, 1);
        assert_eq!(mla_cfg.kv_lora_rank, 512);
        assert_eq!(mla_cfg.num_experts, 64);

        // Dense layer after an MoE layer is rejected.
        mla.layers.swap(0, 1);
        assert!(plan_to_mla_moe_config(&mla).is_err());
    }
}
