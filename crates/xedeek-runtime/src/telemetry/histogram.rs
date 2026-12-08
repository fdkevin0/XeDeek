//! Lock-free fixed-bucket Prometheus histogram with O(1) atomic observations
//! and linear-interpolated quantile estimation.

use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};

use prometheus_client::encoding::{EncodeMetric, MetricEncoder, NoLabelSet};
use prometheus_client::metrics::exemplar::Exemplar;
use prometheus_client::metrics::{MetricType, TypedMetric};

const SUM_SCALE: f64 = 1e6;

/// Lock-free fixed-bucket Prometheus histogram (`N` finite upper bounds plus `+Inf`).
///
/// Buckets store non-cumulative counts on [`Self::observe`] for O(1) single-atomic
/// updates, and accumulate monotonically during Prometheus exposition or
/// [`Self::quantile`] calculation.
///
/// # Example
///
/// ```
/// use xedeek_runtime::telemetry::AtomicHistogram;
///
/// let h = AtomicHistogram::new([0.01, 0.05, 0.1, 0.5, 1.0]);
/// h.observe(0.02);
/// h.observe(0.08);
/// assert_eq!(h.count(), 2);
/// assert!((h.sum() - 0.10).abs() < 1e-6);
/// assert!(h.quantile(0.5) >= 0.01 && h.quantile(0.5) <= 0.05);
/// ```
#[derive(Debug)]
pub struct AtomicHistogram<const N: usize> {
    bounds: [f64; N],
    buckets: Vec<AtomicU64>,
    sum_scaled: AtomicU64,
    count: AtomicU64,
}

impl<const N: usize> AtomicHistogram<N> {
    /// Creates a new lock-free histogram with sorted finite upper bounds `bounds`.
    #[must_use]
    pub fn new(bounds: [f64; N]) -> Self {
        Self {
            bounds,
            buckets: (0..=N).map(|_| AtomicU64::new(0)).collect(),
            sum_scaled: AtomicU64::new(0),
            count: AtomicU64::new(0),
        }
    }

    /// Records a single observation (non-finite values are ignored; negative values clamp to `0`).
    pub fn observe(&self, value: f64) {
        if !value.is_finite() {
            return;
        }
        let value = value.max(0.0);
        let idx = self.bounds.iter().position(|&b| value <= b).unwrap_or(N);
        self.buckets[idx].fetch_add(1, Ordering::Relaxed);
        let scaled = (value * SUM_SCALE).min(1e15).round() as u64;
        self.sum_scaled.fetch_add(scaled, Ordering::Relaxed);
        self.count.fetch_add(1, Ordering::Relaxed);
    }

    /// Returns total recorded observations.
    #[must_use]
    pub fn count(&self) -> u64 {
        self.count.load(Ordering::Relaxed)
    }

    /// Returns the sum of all recorded observations in native units.
    #[must_use]
    pub fn sum(&self) -> f64 {
        (self.sum_scaled.load(Ordering::Relaxed) as f64) / SUM_SCALE
    }

    /// Returns the finite upper bounds slice.
    #[must_use]
    pub const fn bounds(&self) -> &[f64; N] {
        &self.bounds
    }

    /// Resets all bucket counts, sum, and total observation count to zero.
    pub fn reset(&self) {
        for slot in &self.buckets {
            slot.store(0, Ordering::Relaxed);
        }
        self.sum_scaled.store(0, Ordering::Relaxed);
        self.count.store(0, Ordering::Relaxed);
    }

    /// Computes cumulative bucket counts (`N + 1` entries, ending with `+Inf`).
    #[must_use]
    pub fn cumulative_buckets(&self) -> Vec<u64> {
        let mut running = 0u64;
        self.buckets
            .iter()
            .map(|slot| {
                running += slot.load(Ordering::Relaxed);
                running
            })
            .collect()
    }

    /// Estimates Prometheus `histogram_quantile(q)` using linear interpolation.
    #[must_use]
    pub fn quantile(&self, q: f64) -> f64 {
        if N == 0 || !q.is_finite() {
            return 0.0;
        }
        let clamped_q = q.clamp(0.0, 1.0);
        let cum = self.cumulative_buckets();
        let total = cum[N];
        if total == 0 || clamped_q <= 0.0 {
            return 0.0;
        }
        let rank = clamped_q * (total as f64);
        let b = cum[..N].partition_point(|&c| (c as f64) < rank);
        if b >= N {
            return self.bounds[N - 1];
        }
        let (bucket_start, prev_count) = if b == 0 {
            (0.0, 0.0)
        } else {
            (self.bounds[b - 1], cum[b - 1] as f64)
        };
        let bucket_count = (cum[b] as f64) - prev_count;
        if bucket_count <= 0.0 {
            return bucket_start;
        }
        bucket_start + (self.bounds[b] - bucket_start) * ((rank - prev_count) / bucket_count)
    }

    /// Estimates quantile `q` converted from seconds to milliseconds.
    #[must_use]
    pub fn quantile_ms(&self, q: f64) -> f64 {
        self.quantile(q) * 1000.0
    }
}

impl<const N: usize> TypedMetric for AtomicHistogram<N> {
    const TYPE: MetricType = MetricType::Histogram;
}

impl<const N: usize> EncodeMetric for AtomicHistogram<N> {
    fn encode(&self, mut encoder: MetricEncoder) -> Result<(), std::fmt::Error> {
        let mut total = 0u64;
        let pairs: Vec<(f64, u64)> = self
            .bounds
            .iter()
            .copied()
            .chain(std::iter::once(f64::INFINITY))
            .zip(&self.buckets)
            .map(|(bound, slot)| {
                let c = slot.load(Ordering::Relaxed);
                total += c;
                (bound, c)
            })
            .collect();
        encoder.encode_histogram(
            self.sum(),
            total,
            &pairs,
            None::<&HashMap<usize, Exemplar<NoLabelSet, f64>>>,
        )
    }

    fn metric_type(&self) -> MetricType {
        Self::TYPE
    }
}
