//! Unit tests for `ModelConfig`, `ModelFamily`, `WeightQuant`, `ExpertQuant`, `TensorDType`, `AttnGateType`, and `DFlash2Config`.

use xedeek_core::{
    AttnGateType, DFlash2Config, ExpertQuant, ModelConfig, ModelFamily, TensorDType, WeightQuant,
    XdgPaths,
};

#[test]
fn qwen3_model_presets_match_legacy_dimensions() {
    let c06 = ModelConfig::qwen3_0_6b(24_576);
    c06.validate().unwrap();
    assert_eq!(c06.family, ModelFamily::Qwen3Dense);
    assert!(c06.tie_word_embeddings);
    assert_eq!(c06.hidden_size, 1024);
    assert_eq!(c06.q_dim(), 2048);
    assert_eq!(c06.kv_dim(), 1024);
    assert_eq!(c06.qkv_dim(), 4096);
    assert_eq!(c06.gqa_ratio(), 2);
    assert_eq!(c06.kv_bytes_per_token(), 28 * 2 * 8 * 130);

    let c8 = ModelConfig::qwen3_8b();
    c8.validate().unwrap();
    assert_eq!(c8.q_dim(), 4096);
    assert_eq!(c8.kv_dim(), 1024);
    assert_eq!(c8.qkv_dim(), 6144);
    assert_eq!(c8.kv_bytes_per_token(), 36 * 2 * 8 * 130);

    let c14 = ModelConfig::qwen3_14b();
    c14.validate().unwrap();
    assert_eq!(c14.q_dim(), 5120);
    assert_eq!(c14.kv_dim(), 1024);
    assert_eq!(c14.qkv_dim(), 7168);
    assert_eq!(c14.kv_bytes_per_token(), 83_200);
    assert!(!c14.family.is_eagle3());
    assert!(!c14.norm_before_residual);
    assert!(c14.has_qk_norm);
    assert_eq!(c14.qkv_input_dim, 0);
    assert_eq!(c14.effective_qkv_in_dim(), 5120);
    assert_eq!(c14.eagle_fc_in_dim(), 0);
}

#[test]
fn eagle3_preset_validates_dimensions() {
    let e14 = ModelConfig::qwen3_14b_eagle3(32_000, true);
    e14.validate().unwrap();
    assert_eq!(e14.num_hidden_layers, 1);
    assert_eq!(e14.family, ModelFamily::Eagle3Draft);
    assert!(e14.family.is_eagle3());
    assert!(e14.norm_before_residual);
    assert!(!e14.has_qk_norm);
    assert_eq!(e14.effective_qkv_in_dim(), 10_240);
    assert_eq!(e14.eagle_fc_in_dim(), 15_360);
    assert_eq!(e14.num_aux_layers, 3);
    assert_eq!(e14.aux_layer_ids, [2, 20, 37, 0, 0, 0, 0, 0]);
    assert_eq!(e14.kv_bytes_per_token(), 2 * 8 * 130);
}

#[test]
fn invalid_configs_are_rejected() {
    let mut bad = ModelConfig::qwen3_14b();
    bad.active_lm_head_vocab = bad.vocab_size + 1;
    assert!(bad.validate().is_err());

    let mut bad_aux = ModelConfig::qwen3_14b_eagle3(32_000, true);
    bad_aux.num_aux_layers = 0;
    assert!(bad_aux.validate().is_err());

    let mut bad_qkv = ModelConfig::qwen3_14b_eagle3(32_000, true);
    bad_qkv.qkv_input_dim = bad_qkv.hidden_size;
    assert!(bad_qkv.validate().is_err());

    let mut bad_moe = ModelConfig::qwen3_30b_a3b();
    bad_moe.num_experts_per_tok = bad_moe.num_experts + 1;
    assert!(bad_moe.validate().is_err());

    let mut bad_loop = ModelConfig::inkling2_mini();
    bad_loop.loop_start_layer = bad_loop.loop_end_layer;
    assert!(bad_loop.validate().is_err());

    let mut bad_q38 = ModelConfig::qwen38_27b();
    bad_q38.partial_rotary_dim = 63;
    assert!(bad_q38.validate().is_err());
}

#[test]
fn v3_moe_v4_inkling_v5_qwen38_presets_and_role_ids() {
    let m = ModelConfig::qwen3_30b_a3b();
    m.validate().unwrap();
    assert_eq!(m.family, ModelFamily::HybridMoe);
    assert!(m.family.is_moe());
    assert_eq!(m.num_experts, 128);
    assert_eq!(m.num_experts_per_tok, 8);
    assert_eq!(m.moe_intermediate_size, 768);
    assert_eq!(m.logical_num_layers(), 48);
    assert_eq!(m.q_dim(), 4096);
    assert_eq!(m.kv_dim(), 512);
    assert_eq!(m.kv_bytes_per_token(), 48 * 2 * 4 * 130);

    let ink = ModelConfig::inkling2_mini();
    ink.validate().unwrap();
    assert_eq!(ink.family, ModelFamily::InklingLoopedMoe);
    assert!(ink.family.is_moe());
    assert!(ink.family.is_looped());
    assert_eq!(ink.num_hidden_layers, 24);
    assert_eq!(ink.logical_num_layers(), 48);
    assert_eq!(ink.hidden_size, 2304);
    assert_eq!(ink.moe_intermediate_size, 1152);
    assert!((ink.swiglu_gate_cap - 4.0).abs() < 1e-6);
    assert!((ink.swiglu_up_cap - 25.0).abs() < 1e-6);
    assert!((ink.final_logit_softcap - 30.0).abs() < 1e-6);

    let c27 = ModelConfig::qwen38_27b();
    c27.validate().unwrap();
    assert_eq!(c27.family, ModelFamily::Qwen38Dense);
    assert_eq!(c27.num_full_attn_layers(), 16);
    assert!(c27.is_gdn_layer(0));
    assert!(c27.is_gdn_layer(2));
    assert!(!c27.is_gdn_layer(3));
    assert_eq!(c27.gdn_qkv_dim(), 10_240);
    assert_eq!(c27.gdn_v_dim(), 6144);
    assert_eq!(c27.attn_gate_type, AttnGateType::Swish);
    assert_eq!(c27.effective_gdn_gate_type(), AttnGateType::Swish);

    let cfn = ModelConfig::qwen38_flash_next();
    cfn.validate().unwrap();
    assert_eq!(cfn.family, ModelFamily::FlashNextMoe);
    assert_eq!(cfn.num_experts, 512);
    assert_eq!(cfn.num_experts_per_tok, 10);
    assert_eq!(cfn.num_full_attn_layers(), 12);
    assert_eq!(cfn.attn_gate_type, AttnGateType::Sigmoid);
    assert_eq!(cfn.effective_gdn_gate_type(), AttnGateType::Sigmoid);

    let mut fallback_cfg = ModelConfig::qwen4_35b_a3b();
    fallback_cfg.gdn_gate_type = AttnGateType::None;
    assert_eq!(
        fallback_cfg.effective_gdn_gate_type(),
        AttnGateType::Sigmoid
    );
    fallback_cfg.gdn_gate_type = AttnGateType::Swish;
    assert_eq!(fallback_cfg.effective_gdn_gate_type(), AttnGateType::Swish);

    assert_eq!(TensorDType::W3A16G64 as u32, 5);
    assert_eq!(TensorDType::Nvfp4G16 as u32, 6);
    assert_eq!(TensorDType::Mxfp4G32 as u32, 8);
    assert!(TensorDType::try_from(99).is_err());
    assert!(AttnGateType::try_from(99).is_err());

    let goss = ModelConfig::gpt_oss_20b();
    goss.validate().unwrap();
    assert_eq!(goss.family, ModelFamily::GptOssMoe);
    assert!(goss.family.is_moe());
    assert_eq!(goss.num_full_attn_layers(), 12);
    assert!(goss.is_swa_layer(0));
    assert!(!goss.is_swa_layer(1));
    assert!(goss.is_swa_layer(22));
    assert!(!goss.is_swa_layer(23));
    assert_eq!(goss.q_dim(), 4096);
    assert_eq!(goss.kv_dim(), 512);
    assert_eq!(goss.qkv_dim(), 5120);
}

#[test]
fn model_family_strings_capabilities_quant_and_xdg_serde() {
    assert_eq!(ModelFamily::FlashNextMoe.as_str(), "flash-next-moe");
    assert_eq!(ModelFamily::Qwen38Dense.as_str(), "qwen38-dense");
    assert_eq!(ModelFamily::HybridMoe.as_str(), "hybrid-moe");
    assert_eq!(ModelFamily::Qwen3Dense.as_str(), "qwen3-dense");
    assert_eq!(ModelFamily::InklingLoopedMoe.as_str(), "inkling-moe");
    assert_eq!(ModelFamily::Eagle3Draft.as_str(), "eagle3-draft");

    let fn_caps = ModelFamily::FlashNextMoe.capabilities();
    assert!(fn_caps.supports_ple_quant);
    assert!(!fn_caps.supports_kv_quant);
    assert!(fn_caps.supports_l2_cache);
    assert_eq!(fn_caps.max_batch_size, 8);

    let q38_caps = ModelFamily::Qwen38Dense.capabilities();
    assert!(!q38_caps.supports_ple_quant);
    assert!(q38_caps.supports_l2_cache);
    assert_eq!(q38_caps.max_batch_size, 4);

    let ink_caps = ModelFamily::InklingLoopedMoe.capabilities();
    assert!(ink_caps.supports_moe_pruning);
    assert_eq!(ink_caps.max_batch_size, 1);

    let hm_caps = ModelFamily::HybridMoe.capabilities();
    assert!(hm_caps.supports_kv_quant);
    assert!(hm_caps.supports_vram_headroom);
    assert!(hm_caps.supports_moe_pruning);
    assert_eq!(hm_caps.max_batch_size, 8);

    assert_eq!(
        WeightQuant::try_from(TensorDType::W4A16G128).unwrap(),
        WeightQuant::W4A16G128
    );
    assert_eq!(TensorDType::from(WeightQuant::Q8G128), TensorDType::Q8_0);
    assert!(WeightQuant::from_tensor_dtype(TensorDType::W3A16G64).is_err());
    assert_eq!(
        ExpertQuant::try_from(TensorDType::W3A16G64).unwrap(),
        ExpertQuant::W3A16G64
    );
    assert_eq!(
        TensorDType::from(ExpertQuant::Nvfp4G16),
        TensorDType::Nvfp4G16
    );
    assert!(ExpertQuant::from_tensor_dtype(TensorDType::Q8_0).is_err());

    let paths = XdgPaths::resolve_with(|_| None, Some(1000));
    let json = serde_json::to_string(&paths).unwrap();
    let decoded: XdgPaths = serde_json::from_str(&json).unwrap();
    assert_eq!(decoded, paths);
}

#[test]
fn dflash2_config_flags_report_conv_and_causal_modes() {
    let v2_gated = DFlash2Config {
        block_size: 8,
        conv_group_size: 16,
        has_selector: true,
        has_gated_conv: true,
        causal_block_mask: false,
        ..DFlash2Config::default()
    };
    assert!(v2_gated.gated_conv_enabled());
    assert!(!v2_gated.causal_block_enabled());

    let v1 = DFlash2Config {
        block_size: 8,
        ..DFlash2Config::default()
    };
    assert!(!v1.gated_conv_enabled());
    assert!(!v1.causal_block_enabled());

    let v1_causal = DFlash2Config {
        block_size: 8,
        causal_block_mask: true,
        ..DFlash2Config::default()
    };
    assert!(!v1_causal.gated_conv_enabled());
    assert!(v1_causal.causal_block_enabled());
}

#[test]
fn mla_presets_and_yarn_mscale_invariants() {
    let glm = ModelConfig::glm47_flash();
    glm.validate().expect("glm47_flash preset valid");
    assert_eq!(glm.family, ModelFamily::MlaMoe);
    assert!(glm.family.is_mla());
    assert!(glm.is_dense_mlp_layer(0));
    assert!(!glm.is_dense_mlp_layer(1));
    assert_eq!(glm.mla_qk_head_dim(), 256);
    assert_eq!(glm.kv_bytes_per_token(), 47 * 672);
    assert!((glm.mla_softmax_scale() - (256.0f32).powf(-0.5)).abs() < 1e-7);

    let dsv3 = ModelConfig::deepseek_v3();
    dsv3.validate().expect("deepseek_v3 preset valid");
    assert_eq!(dsv3.family, ModelFamily::MlaMoe);
    assert!(dsv3.family.is_mla());
    assert!(dsv3.is_dense_mlp_layer(0));
    assert!(dsv3.is_dense_mlp_layer(2));
    assert!(!dsv3.is_dense_mlp_layer(3));
    assert_eq!(dsv3.mla_qk_head_dim(), 192);
    assert_eq!(dsv3.kv_bytes_per_token(), 61 * 672);

    let yarn = dsv3.rope_yarn.expect("deepseek_v3 YaRN");
    let m = xedeek_core::yarn_get_mscale(40.0, 1.0);
    assert!((m - (0.1 * 40.0f64.ln() + 1.0)).abs() < 1e-12);
    assert!((yarn.attention_factor() - 1.0).abs() < 1e-12);
    assert!((yarn.softmax_scale_multiplier() - m * m).abs() < 1e-12);
    let expected_scale = ((192.0f64).powf(-0.5) * m * m) as f32;
    assert!((dsv3.mla_softmax_scale() - expected_scale).abs() < 1e-6);

    let gpt_oss_yarn = xedeek_core::RopeYarnParams {
        factor: 32.0,
        mscale: 1.0,
        mscale_all_dim: 0.0,
        ..Default::default()
    };
    assert!(
        (gpt_oss_yarn.attention_factor() - xedeek_core::yarn_get_mscale(32.0, 1.0)).abs() < 1e-12
    );
    assert!((gpt_oss_yarn.softmax_scale_multiplier() - 1.0).abs() < 1e-12);
}
