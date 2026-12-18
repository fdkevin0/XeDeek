//! Shared probe statistics, deterministic PRNG, and differential correctness oracle primitives.

use serde::{Deserialize, Serialize};

/// Correctness verification outcome for a probed operator (NaN canary + differential oracle).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OpCorrectnessResult {
    /// Whether all correctness gates (`nan_count == 0`, diff/cosine or exact index) passed.
    pub passed: bool,
    /// Number of `NaN` or non-finite elements observed in the output.
    pub nan_count: usize,
    /// Maximum absolute element-wise difference vs. the reference oracle (`0.0` for exact ops).
    pub max_abs_diff: f32,
    /// Cosine similarity vs. the reference oracle (`1.0` for exact match).
    pub cos_sim: f32,
    /// Optional diagnostic note describing the oracle comparison or failure reason.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

/// Deterministic SplitMix64 PRNG step.
#[inline]
#[must_use]
pub const fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Draws a deterministic `f32` in `[lo, hi)` using [`splitmix64`] for finite bounds `lo < hi`.
#[inline]
#[must_use]
pub fn next_range_f32(state: &mut u64, lo: f32, hi: f32) -> f32 {
    let t = (splitmix64(state) >> 40) as f32 / (1u32 << 24) as f32;
    let width = hi - lo;
    let value = if width.is_finite() {
        lo + t * width
    } else {
        // Only opposite-sign finite endpoints can overflow the subtraction.
        (1.0 - t) * lo + t * hi
    };
    value.min(hi.next_down())
}

/// Parses a `kB` integer field (e.g. `"MemAvailable:"`, `"MemTotal:"`, `"Cached:"`) from
/// Linux `/proc/meminfo` text and returns its raw value in KiB.
#[must_use]
pub fn parse_meminfo_kb_field(meminfo: &str, field_prefix: &str) -> Option<u64> {
    meminfo.lines().find_map(|line| {
        line.strip_prefix(field_prefix)?
            .split_whitespace()
            .next()?
            .parse::<u64>()
            .ok()
    })
}

/// Computes `(median, min, p90)` from a non-empty sample slice (returns zeros if empty).
#[must_use]
pub fn percentile_stats(samples: &mut [f64]) -> (f64, f64, f64) {
    if samples.is_empty() {
        return (0.0, 0.0, 0.0);
    }
    samples.sort_unstable_by(f64::total_cmp);
    let n = samples.len();
    (samples[n / 2], samples[0], samples[(n * 9 / 10).min(n - 1)])
}

fn cosine_similarity(dot: f64, norm_a: f64, norm_r: f64) -> f32 {
    if norm_a == 0.0 && norm_r == 0.0 {
        1.0_f32
    } else if norm_a == 0.0 || norm_r == 0.0 {
        0.0_f32
    } else {
        (dot / (norm_a.sqrt() * norm_r.sqrt())).clamp(-1.0, 1.0) as f32
    }
}

/// Evaluates `actual` vs `reference` FP32 slices against NaN-canary, max-abs-diff, and cosine gates.
#[must_use]
pub fn evaluate_f32_differential(
    actual: &[f32],
    reference: &[f32],
    max_abs_tol: f32,
    min_cos_sim: f32,
    label: &str,
) -> OpCorrectnessResult {
    if actual.len() != reference.len() || actual.is_empty() {
        return OpCorrectnessResult {
            passed: false,
            nan_count: actual.len(),
            max_abs_diff: f32::INFINITY,
            cos_sim: 0.0,
            note: Some(format!(
                "{label}: length mismatch (actual={}, ref={})",
                actual.len(),
                reference.len()
            )),
        };
    }

    let (mut nan_count, mut max_abs_diff, mut dot, mut norm_a, mut norm_r) =
        (0usize, 0.0_f32, 0.0_f64, 0.0_f64, 0.0_f64);
    for (&a, &r) in actual.iter().zip(reference.iter()) {
        if !a.is_finite() || !r.is_finite() {
            nan_count += 1;
            continue;
        }
        max_abs_diff = max_abs_diff.max((a - r).abs());
        let (af, rf) = (f64::from(a), f64::from(r));
        dot += af * rf;
        norm_a += af * af;
        norm_r += rf * rf;
    }

    let cos_sim = if nan_count > 0 {
        0.0_f32
    } else {
        cosine_similarity(dot, norm_a, norm_r)
    };

    let passed = nan_count == 0 && max_abs_diff <= max_abs_tol && cos_sim >= min_cos_sim;
    let note = Some(if passed {
        format!("{label}: ok")
    } else {
        format!(
            "{label}: failed (nan={nan_count}, max_diff={max_abs_diff:.3e} > {max_abs_tol:.1e} or cos={cos_sim:.6} < {min_cos_sim:.4})"
        )
    });
    OpCorrectnessResult {
        passed,
        nan_count,
        max_abs_diff,
        cos_sim,
        note,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn splitmix64_is_deterministic_and_const_compatible() {
        const FIRST: u64 = {
            let mut s = 1;
            splitmix64(&mut s)
        };
        let mut s = 1;
        assert_eq!(splitmix64(&mut s), FIRST);
        assert_ne!(splitmix64(&mut s), FIRST);
    }

    #[test]
    fn percentile_stats_extracts_median_min_and_p90() {
        let mut samples = [9.0, 1.0, 5.0, 3.0, 7.0, 2.0, 8.0, 4.0, 6.0, 10.0];
        assert_eq!(percentile_stats(&mut samples), (6.0, 1.0, 10.0));
        assert_eq!(percentile_stats(&mut []), (0.0, 0.0, 0.0));
    }

    #[test]
    fn evaluate_f32_differential_enforces_nan_diff_cosine_and_length_gates() {
        let ok = evaluate_f32_differential(
            &[1.0, -2.0, 3.0],
            &[1.0005, -2.0, 2.9995],
            2e-3,
            0.9999,
            "ok",
        );
        assert!(ok.passed && ok.nan_count == 0 && ok.max_abs_diff < 1e-3 && ok.cos_sim > 0.9999);

        let zeros = evaluate_f32_differential(&[0.0, 0.0], &[0.0, 0.0], 1e-3, 0.9999, "zeros");
        assert!(zeros.passed && (zeros.cos_sim - 1.0).abs() < f32::EPSILON);

        let bad_nan = evaluate_f32_differential(&[1.0, f32::NAN], &[1.0, 2.0], 2e-3, 0.9999, "nan");
        assert!(!bad_nan.passed && bad_nan.nan_count == 1);

        let bad_diff = evaluate_f32_differential(&[1.0, 2.0], &[1.0, 2.5], 2e-3, 0.9999, "diff");
        assert!(!bad_diff.passed && bad_diff.max_abs_diff >= 0.49);

        let bad_len = evaluate_f32_differential(&[1.0], &[1.0, 2.0], 2e-3, 0.9999, "len");
        assert!(!bad_len.passed && bad_len.max_abs_diff.is_infinite());
    }

    #[test]
    fn next_range_f32_preserves_probe_sequence() {
        let mut state = 42;
        assert_eq!(next_range_f32(&mut state, -0.5, 0.5).to_bits(), 0x3e77_5cc8);
        assert_eq!(
            next_range_f32(&mut state, 0.01, 0.08).to_bits(),
            0x3cad_9e78
        );
    }

    #[test]
    fn next_range_f32_excludes_adjacent_upper_bound() {
        let value = next_range_f32(&mut 42, 1.0, 1.0 + f32::EPSILON);
        assert_eq!(value.to_bits(), 1.0_f32.to_bits());
    }

    #[test]
    fn next_range_f32_handles_width_above_f32_max() {
        let value = next_range_f32(&mut 42, f32::MIN, f32::MAX);
        assert_eq!(value.to_bits(), 0x7ef7_5cc7);
    }

    #[test]
    fn parse_meminfo_kb_field_extracts_matching_fields_and_rejects_malformed() {
        let sample = "\
MemTotal:       131072000 kB
MemAvailable:    65536000 kB
SwapCached:         12345 kB
Cached:           4096000 kB
";
        assert_eq!(
            parse_meminfo_kb_field(sample, "MemTotal:"),
            Some(131_072_000)
        );
        assert_eq!(
            parse_meminfo_kb_field(sample, "MemAvailable:"),
            Some(65_536_000)
        );
        assert_eq!(parse_meminfo_kb_field(sample, "Cached:"), Some(4_096_000));
        assert_eq!(parse_meminfo_kb_field(sample, "Missing:"), None);
        assert_eq!(
            parse_meminfo_kb_field("MemAvailable: not_a_number kB\n", "MemAvailable:"),
            None
        );
    }
}
