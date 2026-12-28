//! Configuration for `DC-Box` dual-channel sparse KV page selection (`daemon.json` & `models.json`).

use serde::{Deserialize, Serialize};

use crate::util::{define_config_with_defaults, ensure_valid};
use crate::CoreError;

/// Tokens per paged KV cache page (`64` tokens, aligned with ESIMD attention tiles).
pub const DC_BOX_PAGE_TOKENS: usize = 64;
/// Default minimum context length in tokens before `DC-Box` sparse page pruning activates.
pub const DEFAULT_DC_BOX_MIN_CONTEXT_TOKENS: usize = 4096;
/// Default number of initial `L0` sink pages (`64` tokens each) always retained.
pub const DEFAULT_DC_BOX_SINK_PAGES: usize = 1;
/// Default number of most-recent `L1_hot` local window pages (`64` tokens each) always retained.
pub const DEFAULT_DC_BOX_LOCAL_WINDOW_PAGES: usize = 4;
/// Default top-`k` candidate pages retained by exact Upper Bound (`ub`) score.
pub const DEFAULT_DC_BOX_TOP_K_UB: usize = 16;
/// Default top-`k` candidate pages retained by Midpoint (`midpoint`) score.
pub const DEFAULT_DC_BOX_TOP_K_MID: usize = 16;

define_config_with_defaults! {
    /// Opt-in, threshold-gated configuration for `DC-Box` dual-channel sparse KV page selection.
    ///
    /// Disabled (`Option<DcBoxConfig> = None`) by default so standard/short-context greedy decode
    /// executes exact full attention unchanged.
    #[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
    #[cfg_attr(feature = "schema", derive(schemars::JsonSchema))]
    #[serde(default, deny_unknown_fields)]
    pub struct DcBoxConfig {
        /// Minimum context length in tokens required before sparse page pruning activates.
        #[cfg_attr(feature = "schema", schemars(range(min = 1)))]
        pub min_context_tokens: usize = DEFAULT_DC_BOX_MIN_CONTEXT_TOKENS,
        /// Number of initial `L0` sink pages (`64` tokens each) always retained.
        pub sink_pages: usize = DEFAULT_DC_BOX_SINK_PAGES,
        /// Number of most-recent `L1_hot` local window pages (`64` tokens each) always retained.
        #[cfg_attr(feature = "schema", schemars(range(min = 1)))]
        pub local_window_pages: usize = DEFAULT_DC_BOX_LOCAL_WINDOW_PAGES,
        /// Top-`k` candidate pages retained by exact Upper Bound (`ub`) score.
        pub top_k_ub: usize = DEFAULT_DC_BOX_TOP_K_UB,
        /// Top-`k` candidate pages retained by Midpoint (`midpoint`) score.
        pub top_k_mid: usize = DEFAULT_DC_BOX_TOP_K_MID,
    }
}

impl DcBoxConfig {
    /// Validates configuration invariants.
    pub fn validate(&self) -> Result<(), CoreError> {
        ensure_valid(
            self.min_context_tokens > 0,
            "DcBoxConfig min_context_tokens must be > 0",
        )?;
        ensure_valid(
            self.local_window_pages > 0,
            "DcBoxConfig local_window_pages must be >= 1 to retain the active tail page",
        )?;
        ensure_valid(
            self.top_k_ub > 0 || self.top_k_mid > 0,
            "DcBoxConfig requires top_k_ub > 0 or top_k_mid > 0",
        )
    }

    /// Returns `true` when `total_tokens` crosses `min_context_tokens` and has cold candidate pages.
    #[must_use]
    pub const fn is_active(&self, total_tokens: usize) -> bool {
        if total_tokens < self.min_context_tokens {
            return false;
        }
        let total_pages = total_tokens.div_ceil(DC_BOX_PAGE_TOKENS);
        total_pages > self.sink_pages.saturating_add(self.local_window_pages)
    }

    /// Upper bound on pages retained per decode step (`L0 + L1_hot + top_k_ub + top_k_mid`).
    #[must_use]
    pub const fn max_selected_pages(&self) -> usize {
        self.sink_pages
            .saturating_add(self.local_window_pages)
            .saturating_add(self.top_k_ub)
            .saturating_add(self.top_k_mid)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dc_box_config_defaults_validation_and_serde_roundtrip() {
        let def = DcBoxConfig::default();
        assert!(def.validate().is_ok());
        assert_eq!(def.min_context_tokens, 4096);
        assert_eq!(def.sink_pages, 1);
        assert_eq!(def.local_window_pages, 4);
        assert_eq!(def.top_k_ub, 16);
        assert_eq!(def.top_k_mid, 16);
        assert_eq!(def.max_selected_pages(), 37);
        assert!(!def.is_active(4095));
        assert!(def.is_active(4096));

        let partial: DcBoxConfig = serde_json::from_str(r#"{"min_context_tokens": 8192}"#).unwrap();
        assert_eq!(partial.min_context_tokens, 8192);
        assert_eq!(partial.top_k_ub, DEFAULT_DC_BOX_TOP_K_UB);
        assert_eq!(partial.top_k_mid, DEFAULT_DC_BOX_TOP_K_MID);
        let serialized = serde_json::to_string(&partial).unwrap();
        assert_eq!(
            serde_json::from_str::<DcBoxConfig>(&serialized).unwrap(),
            partial
        );

        let empty: DcBoxConfig = serde_json::from_str("{}").unwrap();
        assert_eq!(empty, def);
        assert!(serde_json::from_str::<DcBoxConfig>(r#"{"unknown": 1}"#).is_err());

        assert!(DcBoxConfig {
            min_context_tokens: 0,
            ..def
        }
        .validate()
        .is_err());
        assert!(DcBoxConfig {
            local_window_pages: 0,
            ..def
        }
        .validate()
        .is_err());
        assert!(DcBoxConfig {
            top_k_ub: 0,
            top_k_mid: 0,
            ..def
        }
        .validate()
        .is_err());
        assert!(DcBoxConfig {
            top_k_ub: 0,
            top_k_mid: 8,
            ..def
        }
        .validate()
        .is_ok());
    }
}
