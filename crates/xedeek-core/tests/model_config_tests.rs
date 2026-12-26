//! Unit tests for `ModelConfig`, `ModelFamily`, `WeightQuant`, `ExpertQuant`, `TensorDType`, `AttnGateType`, and `DFlash2Config`.

use xedeek_core::{
    AttnBias, AttnGateType, DFlash2Config, DraftSupport, ExpertQuant, ModelConfig, ModelFamily,
    ModelFamilyCapabilities, MoeConfig, MtpConfig, ResidualConfig, RopeLlama3Params,
    RopeYarnParams, TensorDType, TokenMixerConfig, WeightQuant, XdgPaths,
};

fn assert_invalid(mut cfg: ModelConfig, mutate: impl FnOnce(&mut ModelConfig)) {
    mutate(&mut cfg);
    assert!(cfg.validate().is_err());
}

fn assert_qkv(cfg: &ModelConfig, q: u32, kv: u32, qkv: u32) {
    assert_eq!((cfg.q_dim(), cfg.kv_dim(), cfg.qkv_dim()), (q, kv, qkv));
}

fn assert_near(got: f64, want: f64, tol: f64) {
    assert!((got - want).abs() < tol, "got={got}, want={want}");
}

fn assert_caps(
    f: ModelFamily,
    [ple, kv, hd, pr, all_cores]: [bool; 5],
    max_batch_size: usize,
    draft_support: DraftSupport,
    default_prefill_chunk_m: usize,
) {
    assert_eq!(
        f.capabilities(),
        ModelFamilyCapabilities {
            supports_ple_quant: ple,
            supports_kv_quant: kv,
            supports_vram_headroom: hd,
            supports_moe_pruning: pr,
            max_batch_size,
            draft_support,
            default_prefill_chunk_m,
            prefer_all_physical_cores_single_ccd: all_cores,
        }
    );
}

#[test]
fn dense_and_eagle3_config_dimensions_and_validation() {
    let dense = ModelConfig {
        num_hidden_layers: 40,
        hidden_size: 5120,
        intermediate_size: 17_408,
        num_attention_heads: 40,
        num_key_value_heads: 8,
        ..ModelConfig::default()
    };
    dense.validate().unwrap();
    assert_qkv(&dense, 5120, 1024, 7168);
    assert_eq!(dense.kv_bytes_per_token(), 83_200);
    assert!(
        !dense.family.is_eagle3()
            && !dense.residual.norm_before_residual
            && dense.mixer.has_qk_norm
    );
    assert_eq!(
        (dense.mtp.qkv_input_dim, dense.effective_qkv_in_dim()),
        (0, 5120)
    );
    assert_eq!(dense.eagle_fc_in_dim(), 0);

    let eagle3 = ModelConfig {
        family: ModelFamily::Eagle3Draft,
        num_hidden_layers: 1,
        active_lm_head_vocab: 32_000,
        mixer: TokenMixerConfig {
            has_qk_norm: false,
            ..dense.mixer
        },
        residual: ResidualConfig {
            norm_before_residual: true,
            ..dense.residual
        },
        mtp: MtpConfig {
            qkv_input_dim: 10_240,
            num_aux_layers: 3,
            aux_layer_ids: [2, 20, 37, 0, 0, 0, 0, 0],
            ..MtpConfig::default()
        },
        ..dense
    };
    eagle3.validate().unwrap();
    assert!(
        eagle3.family.is_eagle3()
            && eagle3.residual.norm_before_residual
            && !eagle3.mixer.has_qk_norm
    );
    assert_eq!(eagle3.effective_qkv_in_dim(), 10_240);
    assert_eq!(eagle3.eagle_fc_in_dim(), 15_360);
    assert_eq!(eagle3.kv_bytes_per_token(), 2 * 8 * 130);

    assert_invalid(dense, |c| c.active_lm_head_vocab = c.vocab_size + 1);
    assert_invalid(eagle3, |c| c.mtp.num_aux_layers = 0);
    assert_invalid(eagle3, |c| c.mtp.qkv_input_dim = c.hidden_size);
}

#[test]
fn flash_next_qwen4_looped_swa_and_role_ids() {
    let cfn = ModelConfig::qwen38_flash_next();
    cfn.validate().unwrap();
    assert_eq!(cfn.family, ModelFamily::FlashNextMoe);
    assert_eq!(cfn.num_full_attn_layers(), 12);
    assert!(cfn.is_gdn_layer(0) && cfn.is_gdn_layer(2) && !cfn.is_gdn_layer(3));
    assert_eq!(
        (cfn.moe.num_experts, cfn.moe.num_experts_per_tok),
        (512, 10)
    );
    assert_eq!(cfn.mixer.attn_gate_type, AttnGateType::Sigmoid);
    assert_eq!(cfn.effective_gdn_gate_type(), AttnGateType::Sigmoid);
    assert_invalid(cfn, |c| c.moe.num_experts_per_tok = c.moe.num_experts + 1);
    assert_invalid(cfn, |c| c.mixer.partial_rotary_dim = 63);

    let mut fb = ModelConfig::qwen4_35b_a3b();
    fb.validate().unwrap();
    fb.mixer.gdn_gate_type = AttnGateType::None;
    assert_eq!(fb.effective_gdn_gate_type(), AttnGateType::Sigmoid);
    fb.mixer.gdn_gate_type = AttnGateType::Swish;
    assert_eq!(fb.effective_gdn_gate_type(), AttnGateType::Swish);

    let ink = ModelConfig {
        family: ModelFamily::InklingLoopedMoe,
        num_hidden_layers: 24,
        hidden_size: 2304,
        intermediate_size: 1152,
        num_attention_heads: 24,
        num_key_value_heads: 8,
        residual: ResidualConfig {
            loop_start_layer: 6,
            loop_end_layer: 18,
            loop_count: 3,
            ..ResidualConfig::default()
        },
        moe: MoeConfig {
            num_experts: 128,
            num_experts_per_tok: 8,
            moe_intermediate_size: 1152,
            ..MoeConfig::default()
        },
        ..ModelConfig::default()
    };
    ink.validate().unwrap();
    assert!(ink.family.is_moe() && ink.family.is_looped());
    assert_eq!((ink.num_hidden_layers, ink.logical_num_layers()), (24, 48));
    assert_invalid(ink, |c| {
        c.residual.loop_start_layer = c.residual.loop_end_layer;
    });

    let goss = ModelConfig {
        family: ModelFamily::GptOssMoe,
        num_hidden_layers: 24,
        hidden_size: 2880,
        intermediate_size: 2880,
        num_attention_heads: 64,
        num_key_value_heads: 8,
        head_dim: 64,
        mixer: TokenMixerConfig {
            swa_window_size: 128,
            global_attn_stride: 2,
            ..TokenMixerConfig::default()
        },
        moe: MoeConfig {
            num_experts: 32,
            num_experts_per_tok: 4,
            moe_intermediate_size: 2880,
            ..MoeConfig::default()
        },
        ..ModelConfig::default()
    };
    goss.validate().unwrap();
    assert_eq!(goss.num_full_attn_layers(), 12);
    assert!(goss.family.is_moe() && goss.is_swa_layer(0) && !goss.is_swa_layer(1));
    assert!(goss.is_swa_layer(22) && !goss.is_swa_layer(23));
    assert_qkv(&goss, 4096, 512, 5120);

    assert_eq!(TensorDType::W3A16G64 as u32, 5);
    assert_eq!(TensorDType::Nvfp4G16 as u32, 6);
    assert_eq!(TensorDType::Mxfp4G32 as u32, 8);
    assert_eq!(TensorDType::W4A16G32Asym as u32, 9);
    assert_eq!(TensorDType::try_from(9).unwrap(), TensorDType::W4A16G32Asym);
    assert!(TensorDType::try_from(99).is_err() && AttnGateType::try_from(99).is_err());
}

#[test]
fn model_family_strings_capabilities_quant_and_xdg_serde() {
    assert_eq!(ModelFamily::FlashNextMoe.as_str(), "flash-next-moe");
    assert_eq!(ModelFamily::Qwen38Dense.as_str(), "qwen38-dense");
    assert_eq!(ModelFamily::HybridMoe.as_str(), "hybrid-moe");
    assert_eq!(ModelFamily::Qwen3Dense.as_str(), "qwen3-dense");
    assert_eq!(ModelFamily::InklingLoopedMoe.as_str(), "inkling-moe");
    assert_eq!(ModelFamily::Eagle3Draft.as_str(), "eagle3-draft");

    assert_caps(
        ModelFamily::FlashNextMoe,
        [true, false, false, true, false],
        8,
        DraftSupport::EmbeddedMtpOnly,
        256,
    );
    assert_caps(
        ModelFamily::Qwen38Dense,
        [false, false, false, false, false],
        4,
        DraftSupport::DFlash2,
        256,
    );
    assert_caps(
        ModelFamily::InklingLoopedMoe,
        [false, false, false, true, false],
        1,
        DraftSupport::Unsupported,
        256,
    );
    assert_caps(
        ModelFamily::Qwen3Dense,
        [false, true, false, false, false],
        8,
        DraftSupport::Eagle3OrDFlash2,
        512,
    );
    assert_caps(
        ModelFamily::HybridMoe,
        [false, true, true, true, false],
        8,
        DraftSupport::DFlash2,
        256,
    );
    assert_caps(
        ModelFamily::NemoChonk,
        [false, false, true, false, true],
        1,
        DraftSupport::EmbeddedMtp,
        128,
    );

    assert_eq!(
        WeightQuant::try_from(TensorDType::W4A16G128).unwrap(),
        WeightQuant::W4A16G128
    );
    assert_eq!(
        WeightQuant::try_from(TensorDType::W4A16G32Asym).unwrap(),
        WeightQuant::W4A16G32Asym
    );
    assert_eq!(WeightQuant::W4A16G32Asym.label(), "w4a16_g32_asym");
    assert_eq!(
        WeightQuant::W4A16G32Asym.total_weight_bytes(16, 64),
        16 * 64 * 5 / 8
    );
    assert_eq!(TensorDType::from(WeightQuant::Q8G128), TensorDType::Q8_0);
    assert!(WeightQuant::from_tensor_dtype(TensorDType::W3A16G64).is_err());
    assert_eq!(
        ExpertQuant::try_from(TensorDType::W3A16G64).unwrap(),
        ExpertQuant::W3A16G64
    );
    assert_eq!(
        ExpertQuant::try_from(TensorDType::W4A16G32Asym).unwrap(),
        ExpertQuant::W4A16G32Asym
    );
    assert_eq!(
        ExpertQuant::W4A16G32Asym.total_weight_bytes(16, 64),
        16 * 64 * 5 / 8
    );
    assert_eq!(
        TensorDType::from(ExpertQuant::Nvfp4G16),
        TensorDType::Nvfp4G16
    );
    assert_eq!(
        ExpertQuant::try_from(TensorDType::Mxfp4G32).unwrap(),
        ExpertQuant::Mxfp4G32
    );
    assert_eq!(
        TensorDType::from(ExpertQuant::Mxfp4G32),
        TensorDType::Mxfp4G32
    );
    assert_eq!(ExpertQuant::Mxfp4G32.label(), "mxfp4_g32");
    assert_eq!(
        ExpertQuant::Mxfp4G32.total_weight_bytes(16, 64),
        16 * 64 / 2 + 16 * (64 / 32)
    );
    assert!(ExpertQuant::from_tensor_dtype(TensorDType::Q8_0).is_err());

    let cfg_def = ModelConfig::default();
    assert_eq!(cfg_def.mixer.attn_bias, AttnBias::None);
    assert!(!AttnBias::None.has_qkv() && !AttnBias::None.has_o());
    assert!(AttnBias::QkvOnly.has_qkv() && !AttnBias::QkvOnly.has_o());
    assert!(AttnBias::All.has_qkv() && AttnBias::All.has_o());
    assert!(cfg_def.mixer.rope_llama3.is_none());
    let l3 = RopeLlama3Params {
        factor: 8.0,
        ..RopeLlama3Params::default()
    };
    assert!(l3.is_active());

    let paths = XdgPaths::resolve_with(|_| None, Some(1000));
    let decoded: XdgPaths = serde_json::from_str(&serde_json::to_string(&paths).unwrap()).unwrap();
    assert_eq!(decoded, paths);
}

#[test]
fn dflash2_config_flags_report_conv_and_causal_modes() {
    let base = DFlash2Config {
        block_size: 8,
        ..Default::default()
    };
    let v2 = DFlash2Config {
        conv_group_size: 16,
        has_selector: true,
        has_gated_conv: true,
        ..base
    };
    let v1_causal = DFlash2Config {
        causal_block_mask: true,
        ..base
    };
    assert!(v2.gated_conv_enabled() && !v2.causal_block_enabled());
    assert!(!base.gated_conv_enabled() && !base.causal_block_enabled());
    assert!(!v1_causal.gated_conv_enabled() && v1_causal.causal_block_enabled());
}

#[test]
fn mla_config_and_yarn_mscale_invariants() {
    let glm = ModelConfig {
        family: ModelFamily::MlaMoe,
        num_hidden_layers: 47,
        hidden_size: 2048,
        intermediate_size: 10_240,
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
        ..ModelConfig::default()
    };
    glm.validate().expect("glm mla config valid");
    assert!(glm.family.is_mla() && glm.is_dense_mlp_layer(0) && !glm.is_dense_mlp_layer(1));
    assert_eq!(glm.mla_qk_head_dim(), 256);
    assert_eq!(glm.kv_bytes_per_token(), 47 * 672);
    assert_near(
        f64::from(glm.mla_softmax_scale()),
        256.0_f64.powf(-0.5),
        1e-7,
    );

    let dsv3 = ModelConfig {
        num_hidden_layers: 61,
        head_dim: 192,
        mixer: TokenMixerConfig {
            qk_nope_head_dim: 128,
            v_head_dim: 128,
            mscale_all_dim: 1.0,
            rope_yarn: Some(RopeYarnParams {
                factor: 40.0,
                mscale_all_dim: 1.0,
                ..RopeYarnParams::default()
            }),
            ..glm.mixer
        },
        moe: MoeConfig {
            first_k_dense_replace: 3,
            ..glm.moe
        },
        ..glm
    };
    dsv3.validate().expect("deepseek mla config valid");
    assert!(
        dsv3.is_dense_mlp_layer(0) && dsv3.is_dense_mlp_layer(2) && !dsv3.is_dense_mlp_layer(3)
    );
    assert_eq!(dsv3.mla_qk_head_dim(), 192);
    assert_eq!(dsv3.kv_bytes_per_token(), 61 * 672);

    let yarn = dsv3.mixer.rope_yarn.expect("deepseek YaRN");
    let m = xedeek_core::yarn_get_mscale(40.0, 1.0);
    assert_near(m, 0.1 * 40.0f64.ln() + 1.0, 1e-12);
    assert_near(yarn.attention_factor(), 1.0, 1e-12);
    assert_near(yarn.softmax_scale_multiplier(), m * m, 1e-12);
    assert_near(
        f64::from(dsv3.mla_softmax_scale()),
        192.0_f64.powf(-0.5) * m * m,
        1e-6,
    );

    let gy = RopeYarnParams {
        factor: 32.0,
        mscale: 1.0,
        mscale_all_dim: 0.0,
        ..Default::default()
    };
    assert_near(
        gy.attention_factor(),
        xedeek_core::yarn_get_mscale(32.0, 1.0),
        1e-12,
    );
    assert_near(gy.softmax_scale_multiplier(), 1.0, 1e-12);
}
