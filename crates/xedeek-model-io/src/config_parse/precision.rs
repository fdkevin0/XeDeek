//! Weight precision policy helpers shared across engine loaders.

use xedeek_core::{model_registry::WeightPrecision, ModelFamily, TensorDType};

use crate::HfError;

/// Floating-point fallback targets `(projection, output_head)` for a requested weight policy.
/// Already packed projections retain their checkpoint formats during loading.
#[must_use]
pub const fn dense_targets(precision: WeightPrecision) -> (TensorDType, TensorDType) {
    use TensorDType::{F16, Q8_0, W4A16G128};
    match precision {
        WeightPrecision::Auto | WeightPrecision::Native => (F16, F16),
        WeightPrecision::W4 | WeightPrecision::W4Conservative => (W4A16G128, Q8_0),
        WeightPrecision::Q8 => (Q8_0, Q8_0),
    }
}

/// Rejects weight policies unsupported by `family` so explicit `native` loads never silently quantize.
pub fn validate_precision(family: ModelFamily, precision: WeightPrecision) -> Result<(), HfError> {
    use ModelFamily::{
        Eagle3Draft, FlashNextMoe, GptOssMoe, HybridMoe, InklingLoopedMoe, MlaMoe, NemoChonk,
        Qwen38Dense, Qwen3Dense,
    };
    use WeightPrecision::{Auto, Native, W4Conservative, Q8, W4};
    if precision == Auto {
        return Ok(());
    }
    let supported: &[WeightPrecision] = match family {
        Qwen3Dense => &[Auto, Native, Q8, W4],
        Qwen38Dense | FlashNextMoe | HybridMoe => &[Auto, Native, W4],
        NemoChonk => &[Auto, Q8, W4, W4Conservative],
        GptOssMoe | MlaMoe => &[Auto, Q8],
        InklingLoopedMoe | Eagle3Draft => &[Auto, W4],
    };
    if !supported.contains(&precision) {
        let choices = supported
            .iter()
            .map(|p| p.as_str())
            .collect::<Vec<_>>()
            .join(", ");
        if precision == Native {
            return Err(HfError::InvalidInput(format!(
                "{} cannot run floating-point projections under weight_precision=native without online lossy quantization. Use an offline prequantized checkpoint (e.g. AutoRound) or explicitly select --weight-precision from [{choices}]",
                family.as_str()
            )));
        }
        return Err(HfError::InvalidInput(format!(
            "{} does not support weight_precision={precision}. Select weight_precision from [{choices}] explicitly",
            family.as_str()
        )));
    }
    Ok(())
}

/// Rejects speculative draft loading unless `weight_precision=w4` or `w4-conservative` is selected.
pub fn require_w4_draft(precision: WeightPrecision) -> Result<(), HfError> {
    if !matches!(
        precision,
        WeightPrecision::W4 | WeightPrecision::W4Conservative
    ) {
        return Err(HfError::InvalidInput(
            "Draft conversion requires weight_precision=w4 (or w4-conservative). Pass --weight-precision w4 or disable speculation (--no-spec) to keep the target's default/native weights."
                .into(),
        ));
    }
    Ok(())
}
