//! Behavioral tests for `xedeek_core::arch::ModelPlan` validation, capabilities, and routing.

use xedeek_core::arch::{
    AttnWindow, ChannelMixerSpec, CoreDims, EngineRoute, LayerPlan, ModelPlan, ModelQuantSpec,
    ResidualSpec, RopeSpec, ScheduleSpec, TensorNamingSpec, TokenMixerSpec,
};
use xedeek_core::{
    AttnBias, AttnGateType, ModelConfig, ModelFamily, MoeConfig, NemoChonkBlock, NemoChonkConfig,
    NemoChonkFfnKind, NemoChonkMixerKind, RopeFreqs, RopeLlama3Params, TensorDType,
    TokenMixerConfig,
};

fn gqa(head_dim: u32, sinks: bool, qsa_indexer: bool) -> TokenMixerSpec {
    TokenMixerSpec::Gqa {
        n_heads: 16,
        n_kv_heads: 4,
        head_dim,
        qk_norm: true,
        attn_bias: false,
        has_o_bias: false,
        output_gate: AttnGateType::None,
        interleaved_q_gate: false,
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
        norm_topk_prob: true,
        route_scale: 1.0,
        swiglu_gate_cap: 0.0,
        swiglu_up_cap: 0.0,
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

fn assert_family_routes(cases: &[(ModelPlan, ModelFamily, EngineRoute)]) {
    for (plan, fam, expected_route) in cases {
        plan.validate().expect("valid family plan");
        assert_eq!(plan.capabilities(), fam.capabilities());
        assert_eq!(plan.route(), *expected_route);
        assert_eq!(EngineRoute::from_family(*fam), Some(*expected_route));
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
        (
            make_plan(
                vec![
                    (
                        TokenMixerSpec::Gdp {
                            n_heads: 4,
                            qk_head_dim: 128,
                            v_head_dim: 64,
                            conv_k: 4,
                        },
                        moe(TensorDType::Mxfp4G32),
                    ),
                    (gqa(256, false, true), ChannelMixerSpec::None),
                ],
                ResidualSpec::WideResidual { streams: 3 },
                ScheduleSpec::Linear,
                vec![],
            ),
            ModelFamily::NemoChonk,
            EngineRoute::NemoChonkSpecialized,
        ),
    ];
    assert_family_routes(&cases);
    assert_eq!(EngineRoute::from_family(ModelFamily::Eagle3Draft), None);
}

fn set_tied_expert(plan: &mut ModelPlan, layer: usize, src: Option<u32>) {
    let ChannelMixerSpec::SparseMoe {
        ref mut tied_expert_layer,
        ..
    } = plan.layers[layer].channel_mixer
    else {
        panic!("expected SparseMoe");
    };
    *tied_expert_layer = src;
}

fn set_kv_source(plan: &mut ModelPlan, layer: usize, src: Option<u32>) {
    let TokenMixerSpec::Gqa {
        ref mut kv_source_layer,
        ..
    } = plan.layers[layer].token_mixer
    else {
        panic!("expected Gqa");
    };
    *kv_source_layer = src;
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
                    has_o_bias: false,
                    output_gate: AttnGateType::None,
                    interleaved_q_gate: false,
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
                    norm_topk_prob: true,
                    route_scale: 1.0,
                    swiglu_gate_cap: 0.0,
                    swiglu_up_cap: 0.0,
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
    set_tied_expert(&mut mimimo, 1, Some(1));
    assert!(mimimo.validate().is_err());
    set_tied_expert(&mut mimimo, 1, Some(0));
    set_kv_source(&mut mimimo, 0, Some(1));
    assert!(mimimo.validate().is_err());
}

#[test]
fn from_config_populates_tier1_families_and_extended_fields() {
    let freqs = RopeFreqs::new(&[1.0; 64], 128).unwrap();
    let llama3 = RopeLlama3Params {
        factor: 8.0,
        low_freq_factor: 1.0,
        high_freq_factor: 4.0,
        original_max_position_embeddings: 8192,
    };
    let dense_cfg = ModelConfig {
        family: ModelFamily::Qwen3Dense,
        num_hidden_layers: 2,
        hidden_size: 2048,
        intermediate_size: 4096,
        num_attention_heads: 16,
        num_key_value_heads: 4,
        head_dim: 128,
        mixer: TokenMixerConfig {
            attn_bias: AttnBias::QkvOnly,
            rope_llama3: Some(llama3),
            rope_freqs: Some(freqs),
            ..TokenMixerConfig::default()
        },
        ..ModelConfig::default()
    };
    let dense_plan = ModelPlan::from_config(&dense_cfg).unwrap();
    assert_eq!(dense_plan.route(), EngineRoute::ComposableTier1);
    assert!(!dense_plan.dims.norm_add_one);
    assert_eq!(dense_plan.rope.llama3, Some(llama3));
    assert_eq!(dense_plan.rope.freqs, Some(freqs));
    assert!(matches!(
        dense_plan.layers[0].token_mixer,
        TokenMixerSpec::Gqa {
            attn_bias: true,
            has_o_bias: false,
            interleaved_q_gate: false,
            ..
        }
    ));

    let q38_cfg = ModelConfig {
        family: ModelFamily::Qwen38Dense,
        num_hidden_layers: 4,
        hidden_size: 2048,
        intermediate_size: 4096,
        num_attention_heads: 16,
        num_key_value_heads: 4,
        head_dim: 256,
        mixer: TokenMixerConfig {
            full_attn_stride: 4,
            gdn_num_k_heads: 16,
            gdn_num_v_heads: 32,
            gdn_head_dim: 128,
            gdn_conv_k: 4,
            partial_rotary_dim: 64,
            attn_gate_type: AttnGateType::Swish,
            gdn_gate_type: AttnGateType::Swish,
            ..TokenMixerConfig::default()
        },
        ..ModelConfig::default()
    };
    let q38_plan = ModelPlan::from_config(&q38_cfg).unwrap();
    assert_eq!(q38_plan.route(), EngineRoute::ComposableTier1);
    assert!(q38_plan.dims.norm_add_one);
    assert!(matches!(
        q38_plan.layers[0].token_mixer,
        TokenMixerSpec::Gdn { .. }
    ));
    assert!(matches!(
        q38_plan.layers[3].token_mixer,
        TokenMixerSpec::Gqa {
            head_dim: 256,
            interleaved_q_gate: true,
            output_gate: AttnGateType::Swish,
            ..
        }
    ));

    let moe_cfg = ModelConfig {
        family: ModelFamily::HybridMoe,
        num_hidden_layers: 2,
        hidden_size: 2048,
        intermediate_size: 768,
        num_attention_heads: 32,
        num_key_value_heads: 4,
        head_dim: 128,
        moe: MoeConfig {
            moe_intermediate_size: 768,
            num_experts: 128,
            num_experts_per_tok: 8,
            norm_topk_prob: false,
            route_scale: 2.0,
            swiglu_gate_cap: 4.0,
            swiglu_up_cap: 25.0,
            ..MoeConfig::default()
        },
        ..ModelConfig::default()
    };
    let moe_plan = ModelPlan::from_config(&moe_cfg).unwrap();
    assert_eq!(moe_plan.route(), EngineRoute::ComposableTier1);
    assert!(!moe_plan.dims.norm_add_one);
    let ChannelMixerSpec::SparseMoe {
        num_experts,
        top_k,
        norm_topk_prob,
        route_scale,
        swiglu_gate_cap,
        swiglu_up_cap,
        ..
    } = moe_plan.layers[0].channel_mixer
    else {
        panic!("expected SparseMoe");
    };
    assert_eq!((num_experts, top_k, norm_topk_prob), (128, 8, false));
    assert!((route_scale - 2.0).abs() < 1e-6);
    assert!((swiglu_gate_cap - 4.0).abs() < 1e-6);
    assert!((swiglu_up_cap - 25.0).abs() < 1e-6);
}

#[test]
fn from_config_lowers_nemochonk_blocks_and_routes() {
    let mut nc = NemoChonkConfig {
        num_blocks: 3,
        num_sublayers: 5,
        gdp_num_heads: 4,
        gdp_qk_head_dim: 128,
        gdp_v_head_dim: 64,
        gdp_num_householder: 3,
        gdp_conv_k: 4,
        dsa_topk: 128,
        dsa_idx_heads: 4,
        dsa_idx_head_dim: 128,
        moe_latent_dim: 256,
        ..NemoChonkConfig::default()
    };
    nc.blocks[0] = NemoChonkBlock {
        mixer: NemoChonkMixerKind::Gdp,
        ffn: NemoChonkFfnKind::Dense,
        mixer_sublayer: 0,
        ffn_sublayer: 1,
    };
    nc.blocks[1] = NemoChonkBlock {
        mixer: NemoChonkMixerKind::Gdp,
        ffn: NemoChonkFfnKind::Moe,
        mixer_sublayer: 2,
        ffn_sublayer: 3,
    };
    nc.blocks[2] = NemoChonkBlock {
        mixer: NemoChonkMixerKind::Dsa,
        ffn: NemoChonkFfnKind::None,
        mixer_sublayer: 4,
        ffn_sublayer: 0,
    };
    let cfg = ModelConfig {
        family: ModelFamily::NemoChonk,
        num_hidden_layers: 3,
        hidden_size: 512,
        intermediate_size: 512,
        num_attention_heads: 4,
        num_key_value_heads: 1,
        head_dim: 256,
        moe: MoeConfig {
            moe_intermediate_size: 256,
            num_experts: 16,
            num_experts_per_tok: 4,
            ..MoeConfig::default()
        },
        nemochonk: nc,
        ..ModelConfig::default()
    };
    let plan = ModelPlan::from_config(&cfg).unwrap();
    assert_eq!(plan.route(), EngineRoute::NemoChonkSpecialized);
    assert_eq!(plan.capabilities(), ModelFamily::NemoChonk.capabilities());
    assert_eq!(plan.residual, ResidualSpec::WideResidual { streams: 3 });
    assert!(matches!(
        plan.layers[0].token_mixer,
        TokenMixerSpec::Gdp {
            n_heads: 4,
            qk_head_dim: 128,
            v_head_dim: 64,
            conv_k: 4,
        }
    ));
    assert!(matches!(
        plan.layers[0].channel_mixer,
        ChannelMixerSpec::DenseMlp {
            intermediate_size: 512,
            ..
        }
    ));
    assert!(matches!(
        plan.layers[1].channel_mixer,
        ChannelMixerSpec::SparseMoe {
            num_experts: 16,
            top_k: 4,
            gu_dtype: TensorDType::Mxfp4G32,
            dn_dtype: TensorDType::Mxfp4G32,
            ..
        }
    ));
    assert!(matches!(
        plan.layers[2].token_mixer,
        TokenMixerSpec::Gqa {
            n_heads: 4,
            n_kv_heads: 1,
            head_dim: 256,
            qsa_indexer: true,
            ..
        }
    ));
    assert_eq!(plan.layers[2].channel_mixer, ChannelMixerSpec::None);
}
