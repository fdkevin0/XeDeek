//! Weight precision policy validation tests.

use xedeek_core::model_registry::WeightPrecision::{Native, Q8, W4};
use xedeek_core::ModelFamily::{
    Eagle3Draft, FlashNextMoe, GptOssMoe, HybridMoe, InklingLoopedMoe, MlaMoe, NemoChonk,
    Qwen38Dense, Qwen3Dense,
};
use xedeek_core::TensorDType::{F16, Q8_0, W4A16G128};
use xedeek_model_io::precision::{dense_targets, require_w4_draft, validate_precision};

#[test]
fn dense_targets_and_policy_validation_enforce_explicit_quantization() {
    assert_eq!(dense_targets(Native), (F16, F16));
    assert_eq!(dense_targets(W4), (W4A16G128, Q8_0));
    assert_eq!(dense_targets(Q8), (Q8_0, Q8_0));

    assert!(require_w4_draft(Native).is_err());
    assert!(require_w4_draft(Q8).is_err());
    require_w4_draft(W4).unwrap();

    validate_precision(Qwen3Dense, Native).unwrap();
    validate_precision(Qwen3Dense, W4).unwrap();
    validate_precision(Qwen3Dense, Q8).unwrap();
    validate_precision(Qwen38Dense, Native).unwrap();
    validate_precision(Qwen38Dense, W4).unwrap();
    assert!(validate_precision(Qwen38Dense, Q8).is_err());
    validate_precision(FlashNextMoe, Native).unwrap();
    validate_precision(FlashNextMoe, W4).unwrap();
    assert!(validate_precision(FlashNextMoe, Q8).is_err());
    validate_precision(HybridMoe, Native).unwrap();
    validate_precision(HybridMoe, W4).unwrap();
    assert!(validate_precision(HybridMoe, Q8).is_err());
    assert!(validate_precision(GptOssMoe, Native).is_err());
    assert!(validate_precision(GptOssMoe, W4).is_err());
    validate_precision(GptOssMoe, Q8).unwrap();
    assert!(validate_precision(NemoChonk, Native).is_err());
    assert!(validate_precision(NemoChonk, W4).is_err());
    validate_precision(NemoChonk, Q8).unwrap();
    assert!(validate_precision(MlaMoe, Native).is_err());
    assert!(validate_precision(MlaMoe, W4).is_err());
    validate_precision(MlaMoe, Q8).unwrap();
    assert!(validate_precision(InklingLoopedMoe, Native).is_err());
    assert!(validate_precision(InklingLoopedMoe, Q8).is_err());
    validate_precision(InklingLoopedMoe, W4).unwrap();
    assert!(validate_precision(Eagle3Draft, Native).is_err());
    assert!(validate_precision(Eagle3Draft, Q8).is_err());
    validate_precision(Eagle3Draft, W4).unwrap();
}
