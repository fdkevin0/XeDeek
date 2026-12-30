//! Behavioral tests for `xedeek_core::arch::ModelPlan` validation, capabilities, and routing.

use xedeek_core::arch::{
    AttnWindow, BackendCapabilities, ChannelMixerSpec, CoreDims, DraftSupport,
    EffectiveCapabilities, EngineRoute, LayerPlan, ModelPlan, ModelQuantSpec, ResidualSpec,
    RopeSpec, ScheduleSpec, StructuralCapabilities, TensorNamingSpec, TokenMixerSpec,
};
use xedeek_core::{
    AttnBias, AttnGateType, ModelConfig, ModelFamily, MoeConfig, MtpConfig, NemoChonkBlock,
    NemoChonkConfig, NemoChonkFfnKind, NemoChonkMixerKind, ResidualConfig, RopeFreqs,
    RopeLlama3Params, TensorDType, TokenMixerConfig,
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
        router_use_sigmoid: false,
        n_group: 1,
        topk_group: 1,
        routed_scaling_factor: 1.0,
        shared_inter: 0,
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
        sconv_taps: 0,
        mtp: MtpConfig::default(),
        logit_softcap: None,
        quant: ModelQuantSpec::default(),
        tensor_map: TensorNamingSpec::default(),
    }
}

fn assert_plan_route_and_caps(
    plan: &ModelPlan,
    expected_route: EngineRoute,
    expected_structural: StructuralCapabilities,
    expected_effective: EffectiveCapabilities,
) {
    plan.validate().expect("valid plan");
    assert_eq!(EngineRoute::from_plan(plan), Some(expected_route));
    assert_eq!(plan.route(), expected_route);
    let structural = plan.structural_capabilities();
    assert_eq!(structural, expected_structural);
    let effective = plan.effective_capabilities(expected_route);
    assert_eq!(effective, expected_effective);
    if !matches!(
        plan.residual,
        ResidualSpec::WideResidual { .. } | ResidualSpec::DynamicHc { .. }
    ) {
        assert_eq!(
            effective,
            structural.intersect(BackendCapabilities::for_route(expected_route))
        );
    }
}

fn s_caps(f: [bool; 5], draft: DraftSupport) -> StructuralCapabilities {
    StructuralCapabilities {
        supports_ple_quant: f[0],
        supports_kv_quant: f[1],
        supports_moe: f[2],
        supports_zero_host_kv: f[3],
        supports_inplace_rewind: f[4],
        draft_support: draft,
    }
}

fn e_caps(f: [bool; 7], batch: usize, draft: DraftSupport, chunk: usize) -> EffectiveCapabilities {
    EffectiveCapabilities {
        supports_ple_quant: f[0],
        supports_kv_quant: f[1],
        supports_vram_headroom: f[2],
        supports_moe_pruning: f[3],
        supports_zero_host_kv: f[4],
        supports_inplace_rewind: f[5],
        max_batch_size: batch,
        draft_support: draft,
        default_prefill_chunk_m: chunk,
        prefer_all_physical_cores_single_ccd: f[6],
    }
}

#[test]
fn tier1_and_flashnext_routes_and_capabilities_match_structural_math() {
    use DraftSupport::{DFlash2, Eagle3OrDFlash2, EmbeddedMtpOnly};
    let (lin, std) = (ScheduleSpec::Linear, ResidualSpec::Standard);

    let dense_plan = make_plan(vec![(gqa(128, false, false), dense())], std, lin, vec![]);
    assert_plan_route_and_caps(
        &dense_plan,
        EngineRoute::Compiled,
        s_caps([false, true, false, true, true], Eagle3OrDFlash2),
        e_caps(
            [false, true, false, false, true, true, false],
            8,
            Eagle3OrDFlash2,
            512,
        ),
    );

    let q38_plan = make_plan(
        vec![(gdn(), dense()), (gqa(256, false, false), dense())],
        std,
        lin,
        vec![],
    );
    assert_plan_route_and_caps(
        &q38_plan,
        EngineRoute::Compiled,
        s_caps([false, true, false, true, false], DFlash2),
        e_caps(
            [false, true, false, false, true, false, false],
            4,
            DFlash2,
            256,
        ),
    );

    let hmoe_plan = make_plan(
        vec![(gqa(128, false, false), moe(TensorDType::W4A16G128))],
        std,
        lin,
        vec![],
    );
    assert_plan_route_and_caps(
        &hmoe_plan,
        EngineRoute::Compiled,
        s_caps([false, true, true, true, true], DFlash2),
        e_caps(
            [false, true, true, true, true, true, false],
            8,
            DFlash2,
            256,
        ),
    );

    let fn_plan = make_plan(
        vec![
            (gdn(), moe(TensorDType::W4A16G128)),
            (gqa(256, false, true), moe(TensorDType::W4A16G128)),
        ],
        ResidualSpec::DynamicHc {
            streams: 4,
            lowrank: 64,
            has_final_mixer: true,
        },
        lin,
        vec![0],
    );
    assert_plan_route_and_caps(
        &fn_plan,
        EngineRoute::Compiled,
        s_caps([true, true, true, true, false], EmbeddedMtpOnly),
        e_caps(
            [true, false, false, true, true, false, false],
            8,
            EmbeddedMtpOnly,
            512,
        ),
    );
}

#[test]
fn specialized_routes_and_capabilities_intersect_structural_with_backend() {
    use DraftSupport::{EmbeddedMtp, None as NoDraft, Unsupported};
    let (lin, std) = (ScheduleSpec::Linear, ResidualSpec::Standard);

    let mla_plan = make_plan(vec![(mla(), moe(TensorDType::W4A16G128))], std, lin, vec![]);
    assert_plan_route_and_caps(
        &mla_plan,
        EngineRoute::Compiled,
        s_caps([false, false, true, true, true], NoDraft),
        e_caps(
            [false, false, true, true, true, true, false],
            8,
            NoDraft,
            256,
        ),
    );

    let oss_plan = make_plan(
        vec![(gqa(64, true, false), moe(TensorDType::Mxfp4G32))],
        std,
        lin,
        vec![],
    );
    assert_plan_route_and_caps(
        &oss_plan,
        EngineRoute::Compiled,
        s_caps([false, false, true, true, true], NoDraft),
        e_caps(
            [false, false, true, true, true, true, false],
            8,
            NoDraft,
            256,
        ),
    );

    let mut ink_plan = make_plan(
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
    );
    ink_plan.sconv_taps = 4;
    assert_plan_route_and_caps(
        &ink_plan,
        EngineRoute::Compiled,
        s_caps([false, true, true, true, false], Unsupported),
        e_caps(
            [false, true, true, true, true, false, false],
            4,
            Unsupported,
            256,
        ),
    );

    let gdp = TokenMixerSpec::Gdp {
        n_heads: 4,
        qk_head_dim: 128,
        v_head_dim: 64,
        conv_k: 4,
    };
    let nc_plan = make_plan(
        vec![
            (gdp, moe(TensorDType::Mxfp4G32)),
            (gqa(256, false, true), ChannelMixerSpec::None),
        ],
        ResidualSpec::WideResidual { streams: 3 },
        lin,
        vec![],
    );
    assert_plan_route_and_caps(
        &nc_plan,
        EngineRoute::Compiled,
        s_caps([false, false, true, false, false], EmbeddedMtp),
        e_caps(
            [false, false, true, false, false, false, true],
            1,
            EmbeddedMtp,
            128,
        ),
    );
}

fn base_dense_cfg() -> ModelConfig {
    ModelConfig {
        family: ModelFamily::GptOssMoe,
        num_hidden_layers: 2,
        hidden_size: 2048,
        intermediate_size: 4096,
        num_attention_heads: 16,
        num_key_value_heads: 4,
        head_dim: 128,
        ..ModelConfig::default()
    }
}

#[test]
fn from_config_routes_tier1_and_flashnext_independent_of_family_label() {
    let mut dense = base_dense_cfg();
    let dense_plan = ModelPlan::from_config(&dense).unwrap();
    assert_eq!(
        EngineRoute::from_plan(&dense_plan),
        Some(EngineRoute::Compiled)
    );
    dense.family = ModelFamily::Qwen3Dense;
    assert_eq!(ModelPlan::from_config(&dense).unwrap(), dense_plan);

    let q38 = ModelConfig {
        num_hidden_layers: 4,
        head_dim: 256,
        mixer: TokenMixerConfig {
            full_attn_stride: 4,
            gdn_num_k_heads: 8,
            gdn_num_v_heads: 16,
            gdn_head_dim: 128,
            gdn_conv_k: 4,
            partial_rotary_dim: 64,
            attn_gate_type: AttnGateType::Swish,
            ..TokenMixerConfig::default()
        },
        ..dense
    };
    let q38_plan = ModelPlan::from_config(&q38).unwrap();
    assert_eq!(
        EngineRoute::from_plan(&q38_plan),
        Some(EngineRoute::Compiled)
    );
    assert!(q38_plan.has_recurrent_state());
    assert!(
        q38_plan
            .effective_capabilities(EngineRoute::Compiled)
            .supports_kv_quant
    );

    let hmoe = ModelConfig {
        moe: MoeConfig {
            num_experts: 64,
            num_experts_per_tok: 4,
            moe_intermediate_size: 1024,
            ..MoeConfig::default()
        },
        ..dense
    };
    assert_eq!(
        EngineRoute::from_plan(&ModelPlan::from_config(&hmoe).unwrap()),
        Some(EngineRoute::Compiled)
    );

    let fn_plan = ModelPlan::from_config(&ModelConfig::qwen38_flash_next()).unwrap();
    assert_eq!(
        EngineRoute::from_plan(&fn_plan),
        Some(EngineRoute::Compiled)
    );
    assert!(fn_plan.has_recurrent_state());
}

#[test]
fn from_config_routes_inkling_and_mla_structurally() {
    let dense = base_dense_cfg();
    let ink = ModelConfig {
        num_hidden_layers: 4,
        residual: ResidualConfig {
            attnres_block_size: 2,
            loop_start_layer: 1,
            loop_end_layer: 3,
            loop_count: 2,
            ..ResidualConfig::default()
        },
        mixer: TokenMixerConfig {
            sconv_taps: 4,
            swa_window_size: 1024,
            global_attn_stride: 2,
            ..TokenMixerConfig::default()
        },
        moe: MoeConfig {
            num_experts: 64,
            num_experts_per_tok: 4,
            moe_intermediate_size: 1024,
            ..MoeConfig::default()
        },
        ..dense
    };
    let ink_plan = ModelPlan::from_config(&ink).unwrap();
    assert_eq!(
        EngineRoute::from_plan(&ink_plan),
        Some(EngineRoute::Compiled)
    );
    assert!(ink_plan.has_recurrent_state());

    let mla_cfg = ModelConfig {
        num_attention_heads: 20,
        num_key_value_heads: 20,
        head_dim: 256,
        mixer: TokenMixerConfig {
            q_lora_rank: 768,
            kv_lora_rank: 512,
            qk_nope_head_dim: 192,
            qk_rope_head_dim: 64,
            v_head_dim: 256,
            ..TokenMixerConfig::default()
        },
        moe: MoeConfig {
            num_experts: 64,
            num_experts_per_tok: 4,
            moe_intermediate_size: 1536,
            first_k_dense_replace: 1,
            ..MoeConfig::default()
        },
        ..dense
    };
    let mla_plan = ModelPlan::from_config(&mla_cfg).unwrap();
    assert_eq!(
        EngineRoute::from_plan(&mla_plan),
        Some(EngineRoute::Compiled)
    );
    assert!(!mla_plan.has_recurrent_state());
}

#[test]
fn from_config_routes_gptoss_and_eagle3_draft_structurally() {
    let dense = base_dense_cfg();
    let oss_cfg = ModelConfig {
        hidden_size: 2880,
        intermediate_size: 2880,
        num_attention_heads: 64,
        num_key_value_heads: 8,
        head_dim: 64,
        mixer: TokenMixerConfig {
            swa_window_size: 128,
            global_attn_stride: 2,
            attn_sinks: true,
            ..TokenMixerConfig::default()
        },
        moe: MoeConfig {
            num_experts: 32,
            num_experts_per_tok: 4,
            moe_intermediate_size: 2880,
            swiglu_limit: 7.0,
            ..MoeConfig::default()
        },
        ..dense
    };
    let oss_plan = ModelPlan::from_config(&oss_cfg).unwrap();
    assert_eq!(
        EngineRoute::from_plan(&oss_plan),
        Some(EngineRoute::Compiled)
    );
    assert!(!oss_plan.has_recurrent_state());

    let eagle3_cfg = ModelConfig {
        num_hidden_layers: 1,
        mtp: MtpConfig {
            qkv_input_dim: 4096,
            num_aux_layers: 3,
            aux_layer_ids: [2, 10, 18, 0, 0, 0, 0, 0],
            ..MtpConfig::default()
        },
        ..dense
    };
    let eagle3_plan = ModelPlan::from_config(&eagle3_cfg).unwrap();
    assert!(eagle3_plan.is_draft_only());
    assert_eq!(EngineRoute::from_plan(&eagle3_plan), None);
    assert_eq!(
        eagle3_plan.structural_capabilities().draft_support,
        DraftSupport::None
    );
}

#[test]
fn inplace_rewind_tracks_recurrent_state_primitives_exactly() {
    let pure = make_plan(
        vec![(gqa(128, false, false), dense())],
        ResidualSpec::Standard,
        ScheduleSpec::Linear,
        vec![],
    );
    assert!(!pure.has_recurrent_state());
    assert!(pure.structural_capabilities().supports_inplace_rewind);

    let mut with_sconv = pure.clone();
    with_sconv.sconv_taps = 4;
    assert!(with_sconv.has_recurrent_state());
    assert!(!with_sconv.structural_capabilities().supports_inplace_rewind);

    let mut with_ple = pure;
    with_ple.ple_layers = vec![0];
    assert!(with_ple.has_recurrent_state());
    assert!(!with_ple.structural_capabilities().supports_inplace_rewind);

    let with_gdn = make_plan(
        vec![(gdn(), dense())],
        ResidualSpec::Standard,
        ScheduleSpec::Linear,
        vec![],
    );
    assert!(with_gdn.has_recurrent_state());
    assert!(!with_gdn.structural_capabilities().supports_inplace_rewind);

    let with_gdp = make_plan(
        vec![(
            TokenMixerSpec::Gdp {
                n_heads: 4,
                qk_head_dim: 128,
                v_head_dim: 64,
                conv_k: 4,
            },
            dense(),
        )],
        ResidualSpec::Standard,
        ScheduleSpec::Linear,
        vec![],
    );
    assert!(with_gdp.has_recurrent_state());
    assert!(!with_gdp.structural_capabilities().supports_inplace_rewind);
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
                    router_use_sigmoid: false,
                    n_group: 1,
                    topk_group: 1,
                    routed_scaling_factor: 1.0,
                    shared_inter: 0,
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
#[expect(
    clippy::too_many_lines,
    reason = "existing long integration test function"
)]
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
    assert_eq!(dense_plan.route(), EngineRoute::Compiled);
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
    assert_eq!(q38_plan.route(), EngineRoute::Compiled);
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
    assert_eq!(moe_plan.route(), EngineRoute::Compiled);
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
    assert_eq!(EngineRoute::from_plan(&plan), Some(EngineRoute::Compiled));
    assert!(!plan.structural_capabilities().supports_kv_quant);
    assert!(
        !plan
            .effective_capabilities(EngineRoute::Compiled)
            .supports_kv_quant
    );
    assert!(plan.has_recurrent_state());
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

#[test]
fn minicpm5_moe_plan_derives_gated_gqa128_leading_dense_and_sigmoid_moe() {
    let cfg = ModelConfig {
        family: ModelFamily::HybridMoe,
        num_hidden_layers: 28,
        hidden_size: 2048,
        intermediate_size: 8192,
        num_attention_heads: 32,
        num_key_value_heads: 2,
        head_dim: 128,
        vocab_size: 130_560,
        active_lm_head_vocab: 130_560,
        max_position_embeddings: 524_288,
        rms_norm_eps: 1e-6,
        rope_theta: 5_000_000.0,
        tie_word_embeddings: false,
        mixer: TokenMixerConfig {
            has_qk_norm: false,
            attn_gate_type: AttnGateType::Sigmoid,
            ..TokenMixerConfig::default()
        },
        moe: MoeConfig {
            num_experts: 160,
            num_experts_per_tok: 16,
            moe_intermediate_size: 512,
            norm_topk_prob: true,
            decoder_sparse_step: 1,
            num_shared_experts: 1,
            shared_inter: 512,
            router_use_sigmoid: true,
            first_k_dense_replace: 1,
            n_group: 1,
            topk_group: 1,
            routed_scaling_factor: 3.66,
            ..MoeConfig::default()
        },
        ..ModelConfig::default()
    };
    let plan = ModelPlan::from_config(&cfg).unwrap();
    assert_eq!(plan.route(), EngineRoute::Compiled);
    assert!(!plan.dims.norm_add_one);
    assert_eq!(plan.rope.theta, 5_000_000.0);
    assert_eq!(plan.rope.partial_rotary_dim, 0);
    assert!(plan.structural_capabilities().supports_kv_quant);
    assert!(plan.structural_capabilities().supports_moe);
    assert!(plan.structural_capabilities().supports_inplace_rewind);
    assert!(matches!(
        plan.layers[0].token_mixer,
        TokenMixerSpec::Gqa {
            n_heads: 32,
            n_kv_heads: 2,
            head_dim: 128,
            qk_norm: false,
            output_gate: AttnGateType::Sigmoid,
            interleaved_q_gate: true,
            window: AttnWindow::Full,
            ..
        }
    ));
    assert_eq!(
        plan.layers[0].channel_mixer,
        ChannelMixerSpec::DenseMlp {
            intermediate_size: 8192,
            bias: false,
        }
    );
    assert_eq!(
        plan.layers[1].channel_mixer,
        ChannelMixerSpec::SparseMoe {
            num_experts: 160,
            top_k: 16,
            moe_intermediate_size: 512,
            gu_dtype: TensorDType::W4A16G128,
            dn_dtype: TensorDType::W4A16G128,
            norm_topk_prob: true,
            route_scale: 1.0,
            router_use_sigmoid: true,
            n_group: 1,
            topk_group: 1,
            routed_scaling_factor: 3.66,
            shared_inter: 512,
            swiglu_gate_cap: 0.0,
            swiglu_up_cap: 0.0,
            tied_expert_layer: None,
        }
    );
}
