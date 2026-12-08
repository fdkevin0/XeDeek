//! Unit tests for `ModelConfig`, `ModelFamily`, `WeightQuant`, `ExpertQuant`, `TensorDType`, `AttnGateType`, and `DFlash2Config`.

use xedeek_core::{
    AttnGateType, DFlash2Config, ExpertQuant, ModelConfig, ModelFamily, ModelFamilyCapabilities,
    RopeYarnParams, TensorDType, WeightQuant, XdgPaths,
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

fn assert_caps(f: ModelFamily, [ple, kv, hd, l2, pr]: [bool; 5], max_batch_size: usize) {
    assert_eq!(
        f.capabilities(),
        ModelFamilyCapabilities {
            supports_ple_quant: ple,
            supports_kv_quant: kv,
            supports_vram_headroom: hd,
            supports_l2_cache: l2,
            supports_moe_pruning: pr,
            max_batch_size,
        }
    );
}

#[test]
fn qwen3_model_presets_match_legacy_dimensions() {
    let c06 = ModelConfig::qwen3_0_6b(24_576);
    c06.validate().unwrap();
    assert_eq!(c06.family, ModelFamily::Qwen3Dense);
    assert!(c06.tie_word_embeddings);
    assert_eq!((c06.hidden_size, c06.gqa_ratio()), (1024, 2));
    assert_qkv(&c06, 2048, 1024, 4096);
    assert_eq!(c06.kv_bytes_per_token(), 28 * 2 * 8 * 130);

    let c8 = ModelConfig::qwen3_8b();
    c8.validate().unwrap();
    assert_qkv(&c8, 4096, 1024, 6144);
    assert_eq!(c8.kv_bytes_per_token(), 36 * 2 * 8 * 130);

    let c14 = ModelConfig::qwen3_14b();
    c14.validate().unwrap();
    assert_qkv(&c14, 5120, 1024, 7168);
    assert_eq!(c14.kv_bytes_per_token(), 83_200);
    assert!(!c14.family.is_eagle3() && !c14.norm_before_residual && c14.has_qk_norm);
    assert_eq!((c14.qkv_input_dim, c14.effective_qkv_in_dim()), (0, 5120));
    assert_eq!(c14.eagle_fc_in_dim(), 0);
}

#[test]
fn eagle3_preset_validates_dimensions() {
    let e = ModelConfig::qwen3_14b_eagle3(32_000, true);
    e.validate().unwrap();
    assert_eq!(e.num_hidden_layers, 1);
    assert_eq!(e.family, ModelFamily::Eagle3Draft);
    assert!(e.family.is_eagle3() && e.norm_before_residual && !e.has_qk_norm);
    assert_eq!(e.effective_qkv_in_dim(), 10_240);
    assert_eq!(e.eagle_fc_in_dim(), 15_360);
    assert_eq!(e.num_aux_layers, 3);
    assert_eq!(e.aux_layer_ids, [2, 20, 37, 0, 0, 0, 0, 0]);
    assert_eq!(e.kv_bytes_per_token(), 2 * 8 * 130);
}

#[test]
fn invalid_configs_are_rejected() {
    let e3 = || ModelConfig::qwen3_14b_eagle3(32_000, true);
    assert_invalid(ModelConfig::qwen3_14b(), |c| {
        c.active_lm_head_vocab = c.vocab_size + 1;
    });
    assert_invalid(e3(), |c| c.num_aux_layers = 0);
    assert_invalid(e3(), |c| c.qkv_input_dim = c.hidden_size);
    assert_invalid(ModelConfig::qwen3_30b_a3b(), |c| {
        c.num_experts_per_tok = c.num_experts + 1;
    });
    assert_invalid(ModelConfig::inkling2_mini(), |c| {
        c.loop_start_layer = c.loop_end_layer;
    });
    assert_invalid(ModelConfig::qwen38_27b(), |c| c.partial_rotary_dim = 63);
}

#[test]
fn v3_moe_v4_inkling_v5_qwen38_presets_and_role_ids() {
    let m = ModelConfig::qwen3_30b_a3b();
    m.validate().unwrap();
    assert_eq!(m.family, ModelFamily::HybridMoe);
    assert!(m.family.is_moe());
    assert_eq!((m.num_experts, m.num_experts_per_tok), (128, 8));
    assert_eq!((m.moe_intermediate_size, m.logical_num_layers()), (768, 48));
    assert_eq!((m.q_dim(), m.kv_dim()), (4096, 512));
    assert_eq!(m.kv_bytes_per_token(), 48 * 2 * 4 * 130);

    let ink = ModelConfig::inkling2_mini();
    ink.validate().unwrap();
    assert_eq!(ink.family, ModelFamily::InklingLoopedMoe);
    assert!(ink.family.is_moe() && ink.family.is_looped());
    assert_eq!((ink.num_hidden_layers, ink.logical_num_layers()), (24, 48));
    assert_eq!((ink.hidden_size, ink.moe_intermediate_size), (2304, 1152));
    assert_near(f64::from(ink.swiglu_gate_cap), 4.0, 1e-6);
    assert_near(f64::from(ink.swiglu_up_cap), 25.0, 1e-6);
    assert_near(f64::from(ink.final_logit_softcap), 30.0, 1e-6);

    let c27 = ModelConfig::qwen38_27b();
    c27.validate().unwrap();
    assert_eq!(c27.family, ModelFamily::Qwen38Dense);
    assert_eq!(c27.num_full_attn_layers(), 16);
    assert!(c27.is_gdn_layer(0) && c27.is_gdn_layer(2) && !c27.is_gdn_layer(3));
    assert_eq!((c27.gdn_qkv_dim(), c27.gdn_v_dim()), (10_240, 6144));
    assert_eq!(c27.attn_gate_type, AttnGateType::Swish);
    assert_eq!(c27.effective_gdn_gate_type(), AttnGateType::Swish);

    let cfn = ModelConfig::qwen38_flash_next();
    cfn.validate().unwrap();
    assert_eq!(cfn.family, ModelFamily::FlashNextMoe);
    assert_eq!(cfn.num_full_attn_layers(), 12);
    assert_eq!((cfn.num_experts, cfn.num_experts_per_tok), (512, 10));
    assert_eq!(cfn.attn_gate_type, AttnGateType::Sigmoid);
    assert_eq!(cfn.effective_gdn_gate_type(), AttnGateType::Sigmoid);

    let mut fb = ModelConfig::qwen4_35b_a3b();
    fb.gdn_gate_type = AttnGateType::None;
    assert_eq!(fb.effective_gdn_gate_type(), AttnGateType::Sigmoid);
    fb.gdn_gate_type = AttnGateType::Swish;
    assert_eq!(fb.effective_gdn_gate_type(), AttnGateType::Swish);

    assert_eq!(TensorDType::W3A16G64 as u32, 5);
    assert_eq!(TensorDType::Nvfp4G16 as u32, 6);
    assert_eq!(TensorDType::Mxfp4G32 as u32, 8);
    assert!(TensorDType::try_from(99).is_err() && AttnGateType::try_from(99).is_err());

    let goss = ModelConfig::gpt_oss_20b();
    goss.validate().unwrap();
    assert_eq!(goss.family, ModelFamily::GptOssMoe);
    assert_eq!(goss.num_full_attn_layers(), 12);
    assert!(goss.family.is_moe() && goss.is_swa_layer(0) && !goss.is_swa_layer(1));
    assert!(goss.is_swa_layer(22) && !goss.is_swa_layer(23));
    assert_qkv(&goss, 4096, 512, 5120);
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
    );
    assert_caps(
        ModelFamily::Qwen38Dense,
        [false, false, false, true, false],
        4,
    );
    assert_caps(
        ModelFamily::InklingLoopedMoe,
        [false, false, false, false, true],
        1,
    );
    assert_caps(ModelFamily::HybridMoe, [false, true, true, true, true], 8);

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
fn mla_presets_and_yarn_mscale_invariants() {
    let glm = ModelConfig::glm47_flash();
    glm.validate().expect("glm47_flash preset valid");
    assert_eq!(glm.family, ModelFamily::MlaMoe);
    assert!(glm.family.is_mla() && glm.is_dense_mlp_layer(0) && !glm.is_dense_mlp_layer(1));
    assert_eq!(glm.mla_qk_head_dim(), 256);
    assert_eq!(glm.kv_bytes_per_token(), 47 * 672);
    assert_near(
        f64::from(glm.mla_softmax_scale()),
        256.0_f64.powf(-0.5),
        1e-7,
    );

    let dsv3 = ModelConfig::deepseek_v3();
    dsv3.validate().expect("deepseek_v3 preset valid");
    assert_eq!(dsv3.family, ModelFamily::MlaMoe);
    assert!(dsv3.family.is_mla() && dsv3.is_dense_mlp_layer(0) && dsv3.is_dense_mlp_layer(2));
    assert!(!dsv3.is_dense_mlp_layer(3));
    assert_eq!(dsv3.mla_qk_head_dim(), 192);
    assert_eq!(dsv3.kv_bytes_per_token(), 61 * 672);

    let yarn = dsv3.rope_yarn.expect("deepseek_v3 YaRN");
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
