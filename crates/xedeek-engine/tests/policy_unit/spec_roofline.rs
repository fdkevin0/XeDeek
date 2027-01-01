//! Offline unit tests for the first-principles speculative decoding roofline cost gate,
//! calibrated against `docs/BENCHMARKS.md` Layer 2 empirical speedups on Arc A770.

use xedeek_core::{ModelConfig, ModelFamily};
use xedeek_engine::policy::{
    evaluate_spec_roofline, resolve_vram_bandwidth_gb_s, SpecRooflineInput, SpecStrategy,
};

const GIB: u64 = 1024 * 1024 * 1024;

fn qwen3_8b_cfg() -> ModelConfig {
    ModelConfig {
        family: ModelFamily::Qwen3Dense,
        num_hidden_layers: 36,
        hidden_size: 4096,
        intermediate_size: 12_288,
        num_attention_heads: 32,
        num_key_value_heads: 8,
        head_dim: 128,
        vocab_size: 151_936,
        ..ModelConfig::default()
    }
}

fn qwen35_27b_cfg() -> ModelConfig {
    ModelConfig {
        family: ModelFamily::Qwen38Dense,
        num_hidden_layers: 64,
        hidden_size: 5120,
        intermediate_size: 17_408,
        num_attention_heads: 24,
        num_key_value_heads: 4,
        head_dim: 256,
        vocab_size: 248_320,
        ..ModelConfig::default()
    }
}

fn qwen4_35b_moe_cfg() -> ModelConfig {
    ModelConfig {
        family: ModelFamily::HybridMoe,
        num_hidden_layers: 40,
        hidden_size: 2048,
        intermediate_size: 512,
        num_attention_heads: 16,
        num_key_value_heads: 2,
        head_dim: 256,
        vocab_size: 248_320,
        moe: xedeek_core::MoeConfig {
            moe_intermediate_size: 512,
            num_experts: 256,
            num_experts_per_tok: 8,
            num_shared_experts: 1,
            ..Default::default()
        },
        ..ModelConfig::default()
    }
}

fn inkling_2_mini_cfg() -> ModelConfig {
    ModelConfig {
        family: ModelFamily::InklingLoopedMoe,
        num_hidden_layers: 12,
        hidden_size: 2304,
        intermediate_size: 512,
        num_attention_heads: 18,
        num_key_value_heads: 2,
        head_dim: 128,
        vocab_size: 131_072,
        moe: xedeek_core::MoeConfig {
            moe_intermediate_size: 512,
            num_experts: 64,
            num_experts_per_tok: 6,
            num_shared_experts: 1,
            ..Default::default()
        },
        ..ModelConfig::default()
    }
}

#[test]
fn roofline_gates_negative_speedup_paths_from_benchmarks() {
    // Qwen3-8B + DFlash2 (measured 0.63x) -> Skip.
    let qwen3_dflash = evaluate_spec_roofline(&SpecRooflineInput::from_model_config(
        &qwen3_8b_cfg(),
        SpecStrategy::DFlash2,
        4,
        2 * GIB,
        15 * GIB,
    ));
    assert!(!qwen3_dflash.is_allow());
    assert!(qwen3_dflash.predicted_speedup() < 1.0);

    // Qwen4-35B-A3B + external DFlash2 (measured 0.86x) -> Skip.
    let qwen4_dflash = evaluate_spec_roofline(&SpecRooflineInput::from_model_config(
        &qwen4_35b_moe_cfg(),
        SpecStrategy::DFlash2,
        4,
        2 * GIB,
        15 * GIB,
    ));
    assert!(!qwen4_dflash.is_allow());
    assert!(qwen4_dflash.predicted_speedup() < 1.0);

    // Flash-Next 180B + external DFlash2 (measured 0.70-0.75x) -> Skip.
    let flash_next_dflash = evaluate_spec_roofline(&SpecRooflineInput::from_model_config(
        &ModelConfig::qwen38_flash_next(),
        SpecStrategy::DFlash2,
        4,
        2 * GIB,
        15 * GIB,
    ));
    assert!(!flash_next_dflash.is_allow());
    assert!(flash_next_dflash.predicted_speedup() < 1.0);
}

#[test]
fn roofline_allows_positive_speedup_paths_from_benchmarks() {
    // Qwen3.5-27B + DFlash2 (measured 1.98x) -> Allow.
    let qwen35_dflash = evaluate_spec_roofline(&SpecRooflineInput::from_model_config(
        &qwen35_27b_cfg(),
        SpecStrategy::DFlash2,
        4,
        2 * GIB,
        15 * GIB,
    ));
    assert!(qwen35_dflash.is_allow());
    assert!(qwen35_dflash.predicted_speedup() > 1.2);

    // Qwen4-35B-A3B + Embedded MTP (measured 1.19-1.21x) -> Allow.
    let qwen4_mtp = evaluate_spec_roofline(&SpecRooflineInput::from_model_config(
        &qwen4_35b_moe_cfg(),
        SpecStrategy::EmbeddedMtp,
        2,
        0,
        15 * GIB,
    ));
    assert!(qwen4_mtp.is_allow());
    assert!(qwen4_mtp.predicted_speedup() > 1.1);

    // Flash-Next 180B + Embedded MTP (measured 1.10-1.29x) -> Allow.
    let flash_next_mtp = evaluate_spec_roofline(&SpecRooflineInput::from_model_config(
        &ModelConfig::qwen38_flash_next(),
        SpecStrategy::EmbeddedMtp,
        2,
        0,
        15 * GIB,
    ));
    assert!(flash_next_mtp.is_allow());
    assert!(flash_next_mtp.predicted_speedup() > 1.1);

    // Qwen3-8B + lightweight 1-layer EAGLE-3 -> Allow.
    let qwen3_eagle3 = evaluate_spec_roofline(&SpecRooflineInput::from_model_config(
        &qwen3_8b_cfg(),
        SpecStrategy::Eagle3,
        3,
        GIB / 2,
        15 * GIB,
    ));
    assert!(qwen3_eagle3.is_allow());
}

#[test]
fn roofline_speedup_is_monotonic_in_active_weight_bytes_and_handles_degenerate_inputs() {
    let fallback_bw = resolve_vram_bandwidth_gb_s(None, None);
    let small = evaluate_spec_roofline(&SpecRooflineInput {
        family: ModelFamily::Qwen3Dense,
        strategy: SpecStrategy::DFlash2,
        active_weight_bytes: 3 * GIB,
        total_weight_bytes: 3 * GIB,
        num_layers: 28,
        draft_k: 4,
        draft_vram_reserve_bytes: 2 * GIB,
        vram_cap_bytes: 15 * GIB,
        vram_bandwidth_gb_s: fallback_bw,
    });
    let large = evaluate_spec_roofline(&SpecRooflineInput {
        family: ModelFamily::Qwen3Dense,
        strategy: SpecStrategy::DFlash2,
        active_weight_bytes: 16 * GIB,
        total_weight_bytes: 16 * GIB,
        num_layers: 64,
        draft_k: 4,
        draft_vram_reserve_bytes: 2 * GIB,
        vram_cap_bytes: 15 * GIB,
        vram_bandwidth_gb_s: fallback_bw,
    });
    assert!(large.predicted_speedup() > small.predicted_speedup());

    // Zero bandwidth / zero bytes never produce NaN or infinity.
    let degenerate = evaluate_spec_roofline(&SpecRooflineInput {
        family: ModelFamily::Qwen3Dense,
        strategy: SpecStrategy::DFlash2,
        active_weight_bytes: 0,
        total_weight_bytes: 0,
        num_layers: 0,
        draft_k: 0,
        draft_vram_reserve_bytes: 0,
        vram_cap_bytes: 0,
        vram_bandwidth_gb_s: 0.0,
    });
    assert!(degenerate.predicted_speedup().is_finite());
    assert!(!degenerate.is_allow());
}

#[test]
fn roofline_bytes_reflect_weight_dtype_and_inkling_loop_count() {
    use xedeek_core::TensorDType;
    use xedeek_engine::policy::estimate_active_and_total_bytes_for_dtype;

    let dense = qwen3_8b_cfg();
    let (act_f32, _) = estimate_active_and_total_bytes_for_dtype(&dense, Some(TensorDType::F32));
    let (act_f16, _) = estimate_active_and_total_bytes_for_dtype(&dense, Some(TensorDType::F16));
    let (act_q8, _) = estimate_active_and_total_bytes_for_dtype(&dense, Some(TensorDType::Q8_0));
    let (act_q6, _) = estimate_active_and_total_bytes_for_dtype(&dense, Some(TensorDType::Q6K));
    let (act_w4, _) =
        estimate_active_and_total_bytes_for_dtype(&dense, Some(TensorDType::W4A16G128));
    let (act_w3, _) =
        estimate_active_and_total_bytes_for_dtype(&dense, Some(TensorDType::W3A16G64));
    let (act_q2, _) = estimate_active_and_total_bytes_for_dtype(&dense, Some(TensorDType::Q2K));
    assert!(act_f32 > act_f16);
    assert!(act_f16 > act_q8);
    assert!(act_q8 > act_q6);
    assert!(act_q6 > act_w4);
    assert!(act_w4 > act_w3);
    assert!(act_w3 > act_q2);

    let mut inkling_1x = inkling_2_mini_cfg();
    inkling_1x.num_hidden_layers = 24;
    inkling_1x.residual.loop_start_layer = 6;
    inkling_1x.residual.loop_end_layer = 18;
    inkling_1x.residual.loop_count = 1;
    let mut inkling_3x = inkling_1x;
    inkling_3x.residual.loop_count = 3;

    let (act_1x, tot_1x) =
        estimate_active_and_total_bytes_for_dtype(&inkling_1x, Some(TensorDType::W4A16G128));
    let (act_3x, tot_3x) =
        estimate_active_and_total_bytes_for_dtype(&inkling_3x, Some(TensorDType::W4A16G128));
    assert!(act_3x > act_1x);
    assert_eq!(tot_3x, tot_1x);

    // Looped-depth scaling must depend strictly on `residual.loop_count > 1`, not `ModelFamily`.
    let mut generic_loop_1x = dense;
    generic_loop_1x.residual.loop_start_layer = 4;
    generic_loop_1x.residual.loop_end_layer = 12;
    generic_loop_1x.residual.loop_count = 1;
    let mut generic_loop_3x = generic_loop_1x;
    generic_loop_3x.residual.loop_count = 3;
    let (g1, gt1) =
        estimate_active_and_total_bytes_for_dtype(&generic_loop_1x, Some(TensorDType::W4A16G128));
    let (g3, gt3) =
        estimate_active_and_total_bytes_for_dtype(&generic_loop_3x, Some(TensorDType::W4A16G128));
    assert!(g3 > g1);
    assert_eq!(gt3, gt1);
}
