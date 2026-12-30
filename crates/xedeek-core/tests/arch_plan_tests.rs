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

fn gdp() -> TokenMixerSpec {
    TokenMixerSpec::Gdp {
        n_heads: 4,
        qk_head_dim: 128,
        v_head_dim: 64,
        conv_k: 4,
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

fn s_caps(f: [bool; 5], draft_support: DraftSupport) -> StructuralCapabilities {
    StructuralCapabilities {
        supports_ple_quant: f[0],
        supports_kv_quant: f[1],
        supports_moe: f[2],
        supports_zero_host_kv: f[3],
        supports_inplace_rewind: f[4],
        draft_support,
    }
}

fn e_caps(
    f: [bool; 7],
    max_batch_size: usize,
    draft_support: DraftSupport,
    default_prefill_chunk_m: usize,
) -> EffectiveCapabilities {
    EffectiveCapabilities {
        supports_ple_quant: f[0],
        supports_kv_quant: f[1],
        supports_vram_headroom: f[2],
        supports_moe_pruning: f[3],
        supports_zero_host_kv: f[4],
        supports_inplace_rewind: f[5],
        max_batch_size,
        draft_support,
        default_prefill_chunk_m,
        prefer_all_physical_cores_single_ccd: f[6],
    }
}

fn assert_plan(plan: &ModelPlan, sc: StructuralCapabilities, ec: EffectiveCapabilities) {
    plan.validate().expect("valid plan");
    assert_eq!(
        (EngineRoute::from_plan(plan), plan.route()),
        (Some(EngineRoute::Compiled), EngineRoute::Compiled)
    );
    let got_s = plan.structural_capabilities();
    let got_e = plan.effective_capabilities(EngineRoute::Compiled);
    assert_eq!((got_s, got_e), (sc, ec));
    if !matches!(
        plan.residual,
        ResidualSpec::WideResidual { .. } | ResidualSpec::DynamicHc { .. }
    ) {
        assert_eq!(
            got_e,
            got_s.intersect(BackendCapabilities::for_route(EngineRoute::Compiled))
        );
    }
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
fn plan_families_dense_gdn_moe_and_dhc_capabilities() {
    use DraftSupport::{DFlash2, Eagle3OrDFlash2, EmbeddedMtpOnly};
    let (lin, std) = (ScheduleSpec::Linear, ResidualSpec::Standard);

    assert_plan(
        &make_plan(vec![(gqa(128, false, false), dense())], std, lin, vec![]),
        s_caps([false, true, false, true, true], Eagle3OrDFlash2),
        e_caps(
            [false, true, false, false, true, true, false],
            8,
            Eagle3OrDFlash2,
            512,
        ),
    );
    assert_plan(
        &make_plan(
            vec![(gdn(), dense()), (gqa(256, false, false), dense())],
            std,
            lin,
            vec![],
        ),
        s_caps([false, true, false, true, false], DFlash2),
        e_caps(
            [false, true, false, false, true, false, false],
            4,
            DFlash2,
            256,
        ),
    );
    assert_plan(
        &make_plan(
            vec![(gqa(128, false, false), moe(TensorDType::W4A16G128))],
            std,
            lin,
            vec![],
        ),
        s_caps([false, true, true, true, true], DFlash2),
        e_caps(
            [false, true, true, true, true, true, false],
            8,
            DFlash2,
            256,
        ),
    );
    assert_plan(
        &make_plan(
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
        ),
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
fn plan_families_mla_mxfp4_inkling_and_nemochonk_capabilities() {
    use DraftSupport::{EmbeddedMtp, None as NoDraft, Unsupported};
    let (lin, std) = (ScheduleSpec::Linear, ResidualSpec::Standard);

    assert_plan(
        &make_plan(vec![(mla(), moe(TensorDType::W4A16G128))], std, lin, vec![]),
        s_caps([false, false, true, true, true], NoDraft),
        e_caps(
            [false, false, true, true, true, true, false],
            8,
            NoDraft,
            256,
        ),
    );
    assert_plan(
        &make_plan(
            vec![(gqa(64, true, false), moe(TensorDType::Mxfp4G32))],
            std,
            lin,
            vec![],
        ),
        s_caps([false, false, true, true, true], NoDraft),
        e_caps(
            [false, false, true, true, true, true, false],
            8,
            NoDraft,
            256,
        ),
    );
    let mut ink = make_plan(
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
    ink.sconv_taps = 4;
    assert_plan(
        &ink,
        s_caps([false, true, true, true, false], Unsupported),
        e_caps(
            [false, true, true, true, true, false, false],
            4,
            Unsupported,
            256,
        ),
    );
    assert_plan(
        &make_plan(
            vec![
                (gdp(), moe(TensorDType::Mxfp4G32)),
                (gqa(256, false, true), ChannelMixerSpec::None),
            ],
            ResidualSpec::WideResidual { streams: 3 },
            lin,
            vec![],
        ),
        s_caps([false, false, true, false, false], EmbeddedMtp),
        e_caps(
            [false, false, true, false, false, false, true],
            1,
            EmbeddedMtp,
            128,
        ),
    );
}

#[test]
fn from_config_dense_and_recurrent_rewind_invariants() {
    let mut dense_cfg = base_dense_cfg();
    let dense_plan = ModelPlan::from_config(&dense_cfg).unwrap();
    dense_cfg.family = ModelFamily::Qwen3Dense;
    assert_eq!(ModelPlan::from_config(&dense_cfg).unwrap(), dense_plan);
    assert!(
        !dense_plan.has_recurrent_state()
            && dense_plan.structural_capabilities().supports_inplace_rewind
    );

    let mut with_sconv = dense_plan.clone();
    with_sconv.sconv_taps = 4;
    let mut with_ple = dense_plan.clone();
    with_ple.ple_layers = vec![0];
    let with_gdn = make_plan(
        vec![(gdn(), dense())],
        ResidualSpec::Standard,
        ScheduleSpec::Linear,
        vec![],
    );
    let with_gdp = make_plan(
        vec![(gdp(), dense())],
        ResidualSpec::Standard,
        ScheduleSpec::Linear,
        vec![],
    );
    assert!(
        with_sconv.has_recurrent_state()
            && !with_sconv.structural_capabilities().supports_inplace_rewind
    );
    assert!(
        with_ple.has_recurrent_state()
            && !with_ple.structural_capabilities().supports_inplace_rewind
    );
    assert!(
        with_gdn.has_recurrent_state()
            && !with_gdn.structural_capabilities().supports_inplace_rewind
    );
    assert!(
        with_gdp.has_recurrent_state()
            && !with_gdp.structural_capabilities().supports_inplace_rewind
    );
}

#[test]
fn from_config_routes_flash_next_inkling_and_mla() {
    let fn_plan = ModelPlan::from_config(&ModelConfig::qwen38_flash_next()).unwrap();
    assert_eq!(
        (
            EngineRoute::from_plan(&fn_plan),
            fn_plan.has_recurrent_state()
        ),
        (Some(EngineRoute::Compiled), true)
    );

    let ink = ModelConfig {
        num_hidden_layers: 4,
        residual: ResidualConfig {
            attnres_block_size: 2,
            loop_start_layer: 1,
            loop_end_layer: 3,
            loop_count: 2,
            ..Default::default()
        },
        mixer: TokenMixerConfig {
            sconv_taps: 4,
            swa_window_size: 1024,
            global_attn_stride: 2,
            ..Default::default()
        },
        moe: MoeConfig {
            num_experts: 64,
            num_experts_per_tok: 4,
            moe_intermediate_size: 1024,
            ..Default::default()
        },
        ..base_dense_cfg()
    };
    let ink_plan = ModelPlan::from_config(&ink).unwrap();
    assert_eq!(
        (
            EngineRoute::from_plan(&ink_plan),
            ink_plan.has_recurrent_state()
        ),
        (Some(EngineRoute::Compiled), true)
    );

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
            ..Default::default()
        },
        moe: MoeConfig {
            num_experts: 64,
            num_experts_per_tok: 4,
            moe_intermediate_size: 1536,
            first_k_dense_replace: 1,
            ..Default::default()
        },
        ..base_dense_cfg()
    };
    let mla_plan = ModelPlan::from_config(&mla_cfg).unwrap();
    assert_eq!(
        (
            EngineRoute::from_plan(&mla_plan),
            mla_plan.has_recurrent_state()
        ),
        (Some(EngineRoute::Compiled), false)
    );
}

#[test]
fn from_config_routes_gpt_oss_and_eagle3_draft_only() {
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
            ..Default::default()
        },
        moe: MoeConfig {
            num_experts: 32,
            num_experts_per_tok: 4,
            moe_intermediate_size: 2880,
            swiglu_limit: 7.0,
            ..Default::default()
        },
        ..base_dense_cfg()
    };
    assert_eq!(
        EngineRoute::from_plan(&ModelPlan::from_config(&oss_cfg).unwrap()),
        Some(EngineRoute::Compiled)
    );

    let eagle3 = ModelConfig {
        num_hidden_layers: 1,
        mtp: MtpConfig {
            qkv_input_dim: 4096,
            num_aux_layers: 3,
            aux_layer_ids: [2, 10, 18, 0, 0, 0, 0, 0],
            ..Default::default()
        },
        ..base_dense_cfg()
    };
    let e3_plan = ModelPlan::from_config(&eagle3).unwrap();
    assert!(e3_plan.is_draft_only() && EngineRoute::from_plan(&e3_plan).is_none());
    assert_eq!(
        e3_plan.structural_capabilities().draft_support,
        DraftSupport::None
    );
}

fn with_layer_refs(
    mut plan: ModelPlan,
    kv_src: (usize, Option<u32>),
    tied_exp: (usize, Option<u32>),
) -> ModelPlan {
    if let TokenMixerSpec::Gqa {
        ref mut kv_source_layer,
        ..
    } = plan.layers[kv_src.0].token_mixer
    {
        *kv_source_layer = kv_src.1;
    }
    if let ChannelMixerSpec::SparseMoe {
        ref mut tied_expert_layer,
        ..
    } = plan.layers[tied_exp.0].channel_mixer
    {
        *tied_expert_layer = tied_exp.1;
    }
    plan
}

#[test]
fn validate_rejects_broken_invariants_and_cyclic_layer_references() {
    let base = make_plan(
        vec![(gqa(128, false, false), dense())],
        ResidualSpec::Standard,
        ScheduleSpec::Linear,
        vec![],
    );
    assert!(base.validate().is_ok());

    let mut b1 = base.clone();
    b1.layers.clear();
    assert!(b1.validate().is_err());
    let mut b2 = base.clone();
    b2.dims.hidden_size = 100;
    assert!(b2.validate().is_err());
    let mut b3 = base.clone();
    b3.layers[0].layer_idx = 1;
    assert!(b3.validate().is_err());
    let mut b4 = base.clone();
    b4.ple_layers = vec![0, 0];
    assert!(b4.validate().is_err());
    let mut b5 = base;
    b5.schedule = ScheduleSpec::Looped {
        start: 1,
        end: 1,
        repeats: 2,
    };
    assert!(b5.validate().is_err());

    let mimimo = make_plan(
        vec![
            (gqa(128, false, false), moe(TensorDType::W4A16G128)),
            (gqa(128, false, false), moe(TensorDType::W4A16G128)),
        ],
        ResidualSpec::Standard,
        ScheduleSpec::Linear,
        vec![],
    );
    with_layer_refs(mimimo.clone(), (1, Some(0)), (1, Some(0)))
        .validate()
        .expect("valid expert-tied + KV-reuse plan");
    assert!(with_layer_refs(mimimo.clone(), (1, Some(0)), (1, Some(1)))
        .validate()
        .is_err());
    assert!(with_layer_refs(mimimo, (0, Some(1)), (1, Some(0)))
        .validate()
        .is_err());
}

#[test]
fn from_config_populates_dense_qwen38_and_moe_extended_fields() {
    let freqs = RopeFreqs::new(&[1.0; 64], 128).unwrap();
    let llama3 = RopeLlama3Params {
        factor: 8.0,
        low_freq_factor: 1.0,
        high_freq_factor: 4.0,
        original_max_position_embeddings: 8192,
    };
    let dense_plan = ModelPlan::from_config(&ModelConfig {
        family: ModelFamily::Qwen3Dense,
        mixer: TokenMixerConfig {
            attn_bias: AttnBias::QkvOnly,
            rope_llama3: Some(llama3),
            rope_freqs: Some(freqs),
            ..Default::default()
        },
        ..base_dense_cfg()
    })
    .unwrap();
    assert_eq!(
        (
            dense_plan.dims.norm_add_one,
            dense_plan.rope.llama3,
            dense_plan.rope.freqs
        ),
        (false, Some(llama3), Some(freqs))
    );
    assert!(matches!(
        dense_plan.layers[0].token_mixer,
        TokenMixerSpec::Gqa {
            attn_bias: true,
            has_o_bias: false,
            interleaved_q_gate: false,
            ..
        }
    ));

    let q38_plan = ModelPlan::from_config(&ModelConfig {
        family: ModelFamily::Qwen38Dense,
        num_hidden_layers: 4,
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
            ..Default::default()
        },
        ..base_dense_cfg()
    })
    .unwrap();
    assert!(
        q38_plan.dims.norm_add_one
            && matches!(q38_plan.layers[0].token_mixer, TokenMixerSpec::Gdn { .. })
    );
    assert!(matches!(
        q38_plan.layers[3].token_mixer,
        TokenMixerSpec::Gqa {
            head_dim: 256,
            interleaved_q_gate: true,
            output_gate: AttnGateType::Swish,
            ..
        }
    ));

    let moe_plan = ModelPlan::from_config(&ModelConfig {
        family: ModelFamily::HybridMoe,
        intermediate_size: 768,
        num_attention_heads: 32,
        moe: MoeConfig {
            moe_intermediate_size: 768,
            num_experts: 128,
            num_experts_per_tok: 8,
            norm_topk_prob: false,
            route_scale: 2.0,
            swiglu_gate_cap: 4.0,
            swiglu_up_cap: 25.0,
            ..Default::default()
        },
        ..base_dense_cfg()
    })
    .unwrap();
    assert!(matches!(
        moe_plan.layers[0].channel_mixer,
        ChannelMixerSpec::SparseMoe {
            num_experts: 128,
            top_k: 8,
            norm_topk_prob: false,
            ..
        }
    ));
}

#[test]
fn from_config_populates_nemochonk_wide_residual_and_sublayers() {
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
        ..Default::default()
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
    let nc_plan = ModelPlan::from_config(&ModelConfig {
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
            ..Default::default()
        },
        nemochonk: nc,
        ..ModelConfig::default()
    })
    .unwrap();
    assert_eq!(
        (nc_plan.residual, nc_plan.layers[2].channel_mixer.clone()),
        (
            ResidualSpec::WideResidual { streams: 3 },
            ChannelMixerSpec::None
        )
    );
    assert!(matches!(
        nc_plan.layers[0].token_mixer,
        TokenMixerSpec::Gdp { n_heads: 4, .. }
    ));
    assert!(matches!(
        nc_plan.layers[1].channel_mixer,
        ChannelMixerSpec::SparseMoe {
            gu_dtype: TensorDType::Mxfp4G32,
            ..
        }
    ));
    assert!(matches!(
        nc_plan.layers[2].token_mixer,
        TokenMixerSpec::Gqa {
            qsa_indexer: true,
            ..
        }
    ));
}

#[test]
fn from_config_populates_minicpm5_gated_gqa_and_sigmoid_moe() {
    let cpm_plan = ModelPlan::from_config(&ModelConfig {
        family: ModelFamily::HybridMoe,
        num_hidden_layers: 28,
        hidden_size: 2048,
        intermediate_size: 8192,
        num_attention_heads: 32,
        num_key_value_heads: 2,
        head_dim: 128,
        rope_theta: 5_000_000.0,
        mixer: TokenMixerConfig {
            has_qk_norm: false,
            attn_gate_type: AttnGateType::Sigmoid,
            ..Default::default()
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
            ..Default::default()
        },
        ..ModelConfig::default()
    })
    .unwrap();
    assert_eq!(
        (
            cpm_plan.route(),
            cpm_plan.rope.theta,
            cpm_plan.layers[0].channel_mixer.clone()
        ),
        (
            EngineRoute::Compiled,
            5_000_000.0,
            ChannelMixerSpec::DenseMlp {
                intermediate_size: 8192,
                bias: false
            }
        )
    );
    assert!(matches!(
        cpm_plan.layers[0].token_mixer,
        TokenMixerSpec::Gqa {
            qk_norm: false,
            output_gate: AttnGateType::Sigmoid,
            interleaved_q_gate: true,
            ..
        }
    ));
    assert!(matches!(
        cpm_plan.layers[1].channel_mixer,
        ChannelMixerSpec::SparseMoe {
            num_experts: 160,
            top_k: 16,
            router_use_sigmoid: true,
            shared_inter: 512,
            ..
        }
    ));
}
