//! Statistical aggregation and deterministic salted prompts shared by
//! direct-engine `xedeek bench` and online `xedeek bench serve`.

use serde::{Deserialize, Serialize};
use xedeek_core::splitmix64;
use xedeek_runtime::telemetry::round_metric;

pub use crate::cli::{BenchOutputFormat, CacheMode};
pub use crate::qualify::memory::{PeakMemoryMetrics, ProcMemoryMonitor};

/// Distribution statistics (`mean`, sample `stddev`, `min`, `p50`, `p95`, `p99`, `max`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Serialize, Deserialize)]
pub struct MetricSummary {
    /// Arithmetic mean across finite samples.
    pub mean: f64,
    /// Unbiased sample standard deviation (`N - 1` denominator; `0.0` when `samples <= 1`).
    pub stddev: f64,
    /// Minimum observed value.
    pub min: f64,
    /// Median (50th percentile, linear interpolation).
    pub p50: f64,
    /// 95th percentile (linear interpolation).
    pub p95: f64,
    /// 99th percentile (linear interpolation).
    pub p99: f64,
    /// Maximum observed value.
    pub max: f64,
    /// Number of finite samples included in the summary.
    pub samples: usize,
}

impl MetricSummary {
    /// Computes distribution statistics over all finite values in `raw_samples`.
    #[must_use]
    pub fn from_samples(raw_samples: &[f64]) -> Self {
        let mut sorted: Vec<f64> = raw_samples
            .iter()
            .copied()
            .filter(|v| v.is_finite())
            .collect();
        if sorted.is_empty() {
            return Self::default();
        }
        sorted.sort_by(f64::total_cmp);
        let n = sorted.len();
        let mean = sorted.iter().sum::<f64>() / (n as f64);
        let stddev = if n >= 2 {
            let var = sorted.iter().map(|&v| (v - mean).powi(2)).sum::<f64>() / ((n - 1) as f64);
            var.sqrt()
        } else {
            0.0
        };
        Self {
            mean: round_metric(mean, 4),
            stddev: round_metric(stddev, 4),
            min: round_metric(sorted[0], 4),
            p50: round_metric(percentile_sorted(&sorted, 0.50), 4),
            p95: round_metric(percentile_sorted(&sorted, 0.95), 4),
            p99: round_metric(percentile_sorted(&sorted, 0.99), 4),
            max: round_metric(sorted[n - 1], 4),
            samples: n,
        }
    }
}

/// Linear-interpolated percentile over a non-empty sorted slice (`q` in `0.0..=1.0`).
#[must_use]
pub fn percentile_sorted(sorted: &[f64], q: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    let pos = q.clamp(0.0, 1.0) * ((sorted.len() - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = (lo + 1).min(sorted.len() - 1);
    sorted[lo] + (pos - (lo as f64)) * (sorted[hi] - sorted[lo])
}

/// Generates deterministic synthetic token IDs in `[100, 1099]` (safe across vocab sizes
/// and strictly below common Qwen special token IDs `>= 151_643`).
#[must_use]
pub fn salted_prompt_ids(
    len: usize,
    seed: u64,
    sweep_salt: u64,
    rep: usize,
    cache_mode: CacheMode,
) -> Vec<i32> {
    if len == 0 {
        return Vec::new();
    }
    let effective_rep = match cache_mode {
        CacheMode::Cold => rep as u64,
        CacheMode::Warm => 0,
    };
    let mut state = seed
        ^ sweep_salt.wrapping_mul(0x9E37_79B9_7F4A_7C15)
        ^ effective_rep.wrapping_mul(0xBF58_476D_1CE4_E5B9)
        ^ 0x5845_4445_454B_0001;

    (0..len)
        .map(|idx| {
            let v = match (cache_mode, idx) {
                (CacheMode::Cold, 0) => sweep_salt
                    .wrapping_mul(37)
                    .wrapping_add(effective_rep)
                    .wrapping_add(seed),
                (CacheMode::Cold, 1) => sweep_salt
                    .wrapping_mul(131)
                    .wrapping_add(effective_rep.wrapping_mul(17))
                    .wrapping_add(seed.rotate_left(13)),
                _ => splitmix64(&mut state),
            };
            100 + (v % 1_000) as i32
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn metric_summary_computes_exact_mean_stddev_and_percentiles() {
        let empty = MetricSummary::from_samples(&[]);
        assert_eq!(empty.samples, 0);
        assert_eq!(empty.mean, 0.0);

        let single = MetricSummary::from_samples(&[42.5]);
        assert_eq!(single.samples, 1);
        assert!((single.mean - 42.5).abs() < 1e-9);
        assert_eq!(single.stddev, 0.0);
        assert!((single.p50 - 42.5).abs() < 1e-9);
        assert!((single.p95 - 42.5).abs() < 1e-9);
        assert!((single.p99 - 42.5).abs() < 1e-9);

        let stats = MetricSummary::from_samples(&[50.0, 10.0, 30.0, f64::NAN, 40.0, 20.0]);
        assert_eq!(stats.samples, 5);
        assert!((stats.mean - 30.0).abs() < 1e-4);
        assert!((stats.stddev - 15.8114).abs() < 1e-4);
        assert!((stats.min - 10.0).abs() < 1e-4);
        assert!((stats.p50 - 30.0).abs() < 1e-4);
        assert!((stats.p95 - 48.0).abs() < 1e-4);
        assert!((stats.p99 - 49.6).abs() < 1e-4);
        assert!((stats.max - 50.0).abs() < 1e-4);
    }

    #[test]
    fn salted_prompts_eliminate_cold_prefix_overlap_and_preserve_warm_reuse() {
        let cold_s1_r0 = salted_prompt_ids(64, 42, 1, 0, CacheMode::Cold);
        let cold_s1_r1 = salted_prompt_ids(64, 42, 1, 1, CacheMode::Cold);
        let cold_s2_r0 = salted_prompt_ids(64, 42, 2, 0, CacheMode::Cold);

        assert_eq!(cold_s1_r0.len(), 64);
        assert_ne!(cold_s1_r0[0], cold_s1_r1[0]);
        assert_ne!(cold_s1_r0[0], cold_s2_r0[0]);
        assert_ne!(cold_s1_r0, cold_s1_r1);
        assert_ne!(cold_s1_r0, cold_s2_r0);
        assert!(cold_s1_r0.iter().all(|&t| (100..1100).contains(&t)));
        assert_eq!(cold_s1_r0, salted_prompt_ids(64, 42, 1, 0, CacheMode::Cold));

        let warm_r0 = salted_prompt_ids(64, 42, 1, 0, CacheMode::Warm);
        let warm_r1 = salted_prompt_ids(64, 42, 1, 1, CacheMode::Warm);
        assert_eq!(warm_r0, warm_r1);
    }
}
