//! Behavioral tests for `xedeek_core::arch::ModelPlan` validation, capabilities, and routing.

use xedeek_core::arch::{
    AttnWindow, ChannelMixerSpec, CoreDims, EngineRoute, LayerPlan, ModelPlan, ModelQuantSpec,
    ResidualSpec, RopeSpec, ScheduleSpec, TensorNamingSpec, TokenMixerSpec,
};
use xedeek_core::{AttnGateType, ModelFamily, TensorDType};

fn gqa(head_dim: u32, sinks: bool, qsa_indexer: bool) -> TokenMixerSpec {
    TokenMixerSpec::Gqa {
        n_heads: 16,
        n_kv_heads: 4,
        head_dim,
        qk_norm: true,
        attn_bias: false,
        output_gate: AttnGateType::None,
        window: AttnWindow::Full,
        sinks,
        qsa_indexer,
        kv_source_layer: None,
    }
}

fn gdn() -> TokenMixerSpec {
    TokenMixerSpec::Gdn {
        n_k_heads: 16,
        n_v_heads: 32,
        head_dim: 128,
        conv_k: 4,
        gate_type: AttnGateType::Sigmoid,
    }
}

fn mla() -> TokenMixerSpec {
    TokenMixerSpec::Mla {
        n_heads: 20,
        q_lora_rank: 768,
        kv_lora_rank: 512,
        qk_nope_head_dim: 192,
        qk_rope_head_dim: 64,
        v_head_dim: 256,
    }
}

fn dense() -> ChannelMixerSpec {
    ChannelMixerSpec::DenseMlp {
        intermediate_size: 4096,
        bias: false,
    }
}

fn moe(dt: TensorDType) -> ChannelMixerSpec {
    ChannelMixerSpec::SparseMoe {
        num_experts: 64,
        top_k: 4,
        moe_intermediate_size: 1024,
        gu_dtype: dt,
        dn_dtype: dt,
        tied_expert_layer: None,
    }
}

fn make_plan(
    layers: Vec<(TokenMixerSpec, ChannelMixerSpec)>,
    residual: ResidualSpec,
    schedule: ScheduleSpec,
    ple_layers: Vec<u32>,
) -> ModelPlan {
    ModelPlan {
        dims: CoreDims {
            hidden_size: 2048,
            ..CoreDims::default()
        },
        rope: RopeSpec::default(),
        residual,
        schedule,
        layers: layers
            .into_iter()
            .enumerate()
            .map(|(i, (token_mixer, channel_mixer))| LayerPlan {
                layer_idx: i as u32,
                token_mixer,
                channel_mixer,
            })
            .collect(),
        ple_layers,
        logit_softcap: None,
        quant: ModelQuantSpec::default(),
        tensor_map: TensorNamingSpec::default(),
    }
}

#[test]
fn capabilities_and_routes_match_all_model_families() {
    let cases = [
        (
            make_plan(
                vec![(gqa(128, false, false), dense())],
                ResidualSpec::Standard,
                ScheduleSpec::Linear,
                vec![],
            ),
            ModelFamily::Qwen3Dense,
            EngineRoute::ComposableTier1,
        ),
        (
            make_plan(
                vec![(gdn(), dense()), (gqa(256, false, false), dense())],
                ResidualSpec::Standard,
                ScheduleSpec::Linear,
                vec![],
            ),
            ModelFamily::Qwen38Dense,
            EngineRoute::ComposableTier1,
        ),
        (
            make_plan(
                vec![(gqa(128, false, false), moe(TensorDType::W4A16G128))],
                ResidualSpec::Standard,
                ScheduleSpec::Linear,
                vec![],
            ),
            ModelFamily::HybridMoe,
            EngineRoute::ComposableTier1,
        ),
        (
            make_plan(
                vec![
                    (gdn(), moe(TensorDType::W4A16G128)),
                    (gqa(256, false, true), moe(TensorDType::W4A16G128)),
                ],
                ResidualSpec::DynamicHc {
                    streams: 4,
                    lowrank: 64,
                    has_final_mixer: true,
                },
                ScheduleSpec::Linear,
                vec![0],
            ),
            ModelFamily::FlashNextMoe,
            EngineRoute::FlashNextSoL,
        ),
        (
            make_plan(
                vec![(mla(), moe(TensorDType::W4A16G128))],
                ResidualSpec::Standard,
                ScheduleSpec::Linear,
                vec![],
            ),
            ModelFamily::MlaMoe,
            EngineRoute::MlaSpecialized,
        ),
        (
            make_plan(
                vec![(gqa(64, true, false), moe(TensorDType::Mxfp4G32))],
                ResidualSpec::Standard,
                ScheduleSpec::Linear,
                vec![],
            ),
            ModelFamily::GptOssMoe,
            EngineRoute::GptOssSpecialized,
        ),
        (
            make_plan(
                vec![
                    (gqa(128, false, false), moe(TensorDType::W4A16G128)),
                    (gqa(128, false, false), moe(TensorDType::W4A16G128)),
                ],
                ResidualSpec::AttnRes { block_size: 2 },
                ScheduleSpec::Looped {
                    start: 0,
                    end: 2,
                    repeats: 2,
                },
                vec![],
            ),
            ModelFamily::InklingLoopedMoe,
            EngineRoute::InklingSoL,
        ),
    ];
    for (plan, fam, expected_route) in cases {
        plan.validate().expect("valid family plan");
        assert_eq!(plan.capabilities(), fam.capabilities());
        assert_eq!(plan.route(), expected_route);
    }
}

#[test]
fn validate_rejects_broken_invariants() {
    let base = make_plan(
        vec![(gqa(128, false, false), dense())],
        ResidualSpec::Standard,
        ScheduleSpec::Linear,
        vec![],
    );
    assert!(base.validate().is_ok());

    let mut bad = base.clone();
    bad.layers.clear();
    assert!(bad.validate().is_err());

    let mut bad = base.clone();
    bad.dims.hidden_size = 100;
    assert!(bad.validate().is_err());

    let mut bad = base.clone();
    bad.layers[0].layer_idx = 1;
    assert!(bad.validate().is_err());

    let mut bad = base.clone();
    bad.ple_layers = vec![0, 0];
    assert!(bad.validate().is_err());

    let mut bad = base;
    bad.schedule = ScheduleSpec::Looped {
        start: 1,
        end: 1,
        repeats: 2,
    };
    assert!(bad.validate().is_err());

    // MiMiMo expert-tied loop (`tied_expert_layer`) + HySparse2 cross-layer KV reuse (`kv_source_layer`).
    let mut mimimo = make_plan(
        vec![
            (gqa(128, false, false), moe(TensorDType::W4A16G128)),
            (
                TokenMixerSpec::Gqa {
                    n_heads: 16,
                    n_kv_heads: 4,
                    head_dim: 128,
                    qk_norm: true,
                    attn_bias: false,
                    output_gate: AttnGateType::None,
                    window: AttnWindow::Full,
                    sinks: false,
                    qsa_indexer: false,
                    kv_source_layer: Some(0),
                },
                ChannelMixerSpec::SparseMoe {
                    num_experts: 64,
                    top_k: 4,
                    moe_intermediate_size: 1024,
                    gu_dtype: TensorDType::W4A16G128,
                    dn_dtype: TensorDType::W4A16G128,
                    tied_expert_layer: Some(0),
                },
            ),
        ],
        ResidualSpec::Standard,
        ScheduleSpec::Linear,
        vec![],
    );
    mimimo
        .validate()
        .expect("valid expert-tied + KV-reuse plan");

    // Self-reference or forward reference must be rejected.
    if let ChannelMixerSpec::SparseMoe {
        ref mut tied_expert_layer,
        ..
    } = mimimo.layers[1].channel_mixer
    {
        *tied_expert_layer = Some(1);
    }
    assert!(mimimo.validate().is_err());
    if let ChannelMixerSpec::SparseMoe {
        ref mut tied_expert_layer,
        ..
    } = mimimo.layers[1].channel_mixer
    {
        *tied_expert_layer = Some(0);
    }
    if let TokenMixerSpec::Gqa {
        ref mut kv_source_layer,
        ..
    } = mimimo.layers[0].token_mixer
    {
        *kv_source_layer = Some(1);
    }
    assert!(mimimo.validate().is_err());
}
