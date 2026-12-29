//! Weight precision policy helpers shared across engine loaders.

use xedeek_core::{model_registry::WeightPrecision, ModelFamily, TensorDType};

use crate::HfError;

/// Floating-point fallback targets `(projection, output_head)` for a requested weight policy.
/// Already packed projections retain their checkpoint formats during loading.
#[must_use]
pub const fn dense_targets(precision: WeightPrecision) -> (TensorDType, TensorDType) {
    use TensorDType::{F16, Q8_0, W4A16G128};
    match precision {
        WeightPrecision::Native => (F16, F16),
        WeightPrecision::W4 => (W4A16G128, Q8_0),
        WeightPrecision::Q8 => (Q8_0, Q8_0),
    }
}

/// Rejects weight policies unsupported by `family` so loads never silently quantize.
pub fn validate_precision(family: ModelFamily, precision: WeightPrecision) -> Result<(), HfError> {
    use ModelFamily::{
        Eagle3Draft, FlashNextMoe, GptOssMoe, HybridMoe, InklingLoopedMoe, MlaMoe, NemoChonk,
        Qwen38Dense, Qwen3Dense,
    };
    use WeightPrecision::{Native, Q8, W4};
    let supported: &[WeightPrecision] = match family {
        Qwen3Dense => return Ok(()),
        Qwen38Dense | FlashNextMoe | HybridMoe => &[Native, W4],
        GptOssMoe | NemoChonk | MlaMoe => &[Q8],
        InklingLoopedMoe | Eagle3Draft => &[W4],
    };
    if !supported.contains(&precision) {
        let choices = supported
            .iter()
            .map(|p| p.as_str())
            .collect::<Vec<_>>()
            .join(", ");
        return Err(HfError::InvalidInput(format!(
            "{} does not support weight_precision={precision}. Select weight_precision from [{choices}] explicitly",
            family.as_str()
        )));
    }
    Ok(())
}

/// Rejects speculative draft loading unless `weight_precision=w4` is explicitly selected.
pub fn require_w4_draft(precision: WeightPrecision) -> Result<(), HfError> {
    if precision != WeightPrecision::W4 {
        return Err(HfError::InvalidInput(
            "Draft conversion requires weight_precision=w4. Disable speculation to keep the target's native weights."
                .into(),
        ));
    }
    Ok(())
}
