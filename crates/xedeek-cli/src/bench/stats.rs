//! Statistical aggregation, deterministic salted prompts, and peak DRM/RSS memory tracking
//! shared by direct-engine `xedeek bench` and online `xedeek bench serve`.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use tokio::sync::oneshot;
use tokio::task::JoinHandle;
use xedeek_runtime::telemetry::round_metric;

pub use crate::cli::{BenchOutputFormat, CacheMode};
use crate::qualify::memory::{sample_proc_memory, MemoryProbeFn, ProcMemorySample};

const GIB_F64: f64 = 1024.0 * 1024.0 * 1024.0;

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
        let sum: f64 = sorted.iter().sum();
        let mean = sum / (n as f64);
        let stddev = if n >= 2 {
            let var = sorted
                .iter()
                .map(|&v| {
                    let d = v - mean;
                    d * d
                })
                .sum::<f64>()
                / ((n - 1) as f64);
            var.sqrt()
        } else {
            0.0
        };
        let min = sorted[0];
        let max = sorted[n - 1];
        let p50 = percentile_sorted(&sorted, 0.50);
        let p95 = percentile_sorted(&sorted, 0.95);
        let p99 = percentile_sorted(&sorted, 0.99);
        Self {
            mean: round_metric(mean, 4),
            stddev: round_metric(stddev, 4),
            min: round_metric(min, 4),
            p50: round_metric(p50, 4),
            p95: round_metric(p95, 4),
            p99: round_metric(p99, 4),
            max: round_metric(max, 4),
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
    let clamped = q.clamp(0.0, 1.0);
    let pos = clamped * ((sorted.len() - 1) as f64);
    let lo = pos.floor() as usize;
    let hi = (lo + 1).min(sorted.len() - 1);
    let frac = pos - (lo as f64);
    sorted[lo] + frac * (sorted[hi] - sorted[lo])
}

/// SplitMix64 step used for deterministic zero-allocation token generation.
#[inline]
const fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// Generates deterministic synthetic token IDs in `[100, 1099]` (safe across vocab sizes
/// and strictly below common Qwen special token IDs `>= 151_643`).
///
/// - In [`CacheMode::Cold`], mixes `(seed, sweep_salt, rep)` into both the PRNG seed and
///   a leading unique salt pair so consecutive sweep points (`pp512`, `pp4096`, `tg32`, ...)
///   and repetitions never collide in L1/L2/L3 prefix caches.
/// - In [`CacheMode::Warm`], ignores `rep` so warmup and all measured repetitions of a
///   sweep point share the identical prompt sequence.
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

    let mut out = Vec::with_capacity(len);
    for idx in 0..len {
        let tok = if cache_mode == CacheMode::Cold && idx == 0 {
            // Force token 0 to cycle distinctly across sweep points and reps to defeat
            // even 1-token prefix matching across consecutive benchmark points.
            let unique_tag = sweep_salt
                .wrapping_mul(37)
                .wrapping_add(effective_rep)
                .wrapping_add(seed);
            100 + (unique_tag % 1_000) as i32
        } else if cache_mode == CacheMode::Cold && idx == 1 {
            let unique_tag2 = sweep_salt
                .wrapping_mul(131)
                .wrapping_add(effective_rep.wrapping_mul(17))
                .wrapping_add(seed.rotate_left(13));
            100 + (unique_tag2 % 1_000) as i32
        } else {
            100 + (splitmix64(&mut state) % 1_000) as i32
        };
        out.push(tok);
    }
    out
}

/// Peak Linux DRM VRAM / GTT and host `VmRSS` memory metrics captured during a benchmark.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct PeakMemoryMetrics {
    /// Peak resident GPU VRAM (`drm-resident-vram0`) in GiB.
    pub peak_drm_vram_gib: f64,
    /// Peak resident GPU GTT (`drm-resident-gtt`) in GiB.
    pub peak_drm_gtt_gib: f64,
    /// Peak total resident DRM memory (`vram + gtt + system`) in GiB.
    pub peak_drm_total_gib: f64,
    /// Peak host process `VmRSS` in GiB.
    pub peak_rss_gib: f64,
    /// Peak combined DRM + RSS memory in GiB.
    pub peak_total_gib: f64,
    /// Number of samples collected.
    pub samples: usize,
    /// Source of memory telemetry (`"proc_self"`, `"proc_pid"`, or `"api_metrics"`).
    pub source: String,
}

/// Pure, deterministic peak memory tracker recording separate DRM VRAM, DRM GTT, and RSS peaks.
#[derive(Debug, Clone)]
pub struct PeakMemoryTracker {
    source: String,
    peak_vram_bytes: u64,
    peak_gtt_bytes: u64,
    peak_drm_total_bytes: u64,
    peak_rss_bytes: u64,
    peak_total_bytes: u64,
    samples: usize,
}

impl PeakMemoryTracker {
    /// Creates an empty tracker tagged with `source`.
    #[must_use]
    pub fn new(source: impl Into<String>) -> Self {
        Self {
            source: source.into(),
            peak_vram_bytes: 0,
            peak_gtt_bytes: 0,
            peak_drm_total_bytes: 0,
            peak_rss_bytes: 0,
            peak_total_bytes: 0,
            samples: 0,
        }
    }

    /// Incorporates a single [`ProcMemorySample`] into the peak watermarks.
    pub fn record(&mut self, snap: ProcMemorySample) {
        self.samples += 1;
        self.peak_vram_bytes = self.peak_vram_bytes.max(snap.drm_vram_resident_bytes);
        self.peak_gtt_bytes = self.peak_gtt_bytes.max(snap.drm_gtt_resident_bytes);
        self.peak_drm_total_bytes = self.peak_drm_total_bytes.max(snap.drm_resident_bytes);
        self.peak_rss_bytes = self.peak_rss_bytes.max(snap.rss_bytes);
        self.peak_total_bytes = self.peak_total_bytes.max(snap.total_bytes);
    }

    /// Returns the rounded [`PeakMemoryMetrics`] snapshot.
    #[must_use]
    pub fn summary(&self) -> PeakMemoryMetrics {
        PeakMemoryMetrics {
            peak_drm_vram_gib: round_metric(self.peak_vram_bytes as f64 / GIB_F64, 4),
            peak_drm_gtt_gib: round_metric(self.peak_gtt_bytes as f64 / GIB_F64, 4),
            peak_drm_total_gib: round_metric(self.peak_drm_total_bytes as f64 / GIB_F64, 4),
            peak_rss_gib: round_metric(self.peak_rss_bytes as f64 / GIB_F64, 4),
            peak_total_gib: round_metric(self.peak_total_bytes as f64 / GIB_F64, 4),
            samples: self.samples,
            source: self.source.clone(),
        }
    }
}

/// Background Tokio task polling DRM VRAM/GTT + `VmRSS` while a benchmark executes.
pub struct PeakMemoryMonitor {
    stop_tx: Option<oneshot::Sender<()>>,
    task: JoinHandle<PeakMemoryMetrics>,
}

impl PeakMemoryMonitor {
    /// Starts periodic `/proc/<pid>` sampling using [`sample_proc_memory`].
    #[must_use]
    pub fn spawn_proc(
        pid: u32,
        interval: Duration,
        proc_root: PathBuf,
        source: impl Into<String>,
    ) -> Self {
        let probe: MemoryProbeFn = Arc::new(move || sample_proc_memory(pid, &proc_root));
        Self::spawn_with_probe(interval, source, probe)
    }

    /// Starts periodic sampling with an injected probe closure (for deterministic tests).
    #[must_use]
    pub fn spawn_with_probe(
        interval: Duration,
        source: impl Into<String>,
        probe: MemoryProbeFn,
    ) -> Self {
        let effective_interval = interval.max(Duration::from_millis(50));
        let (stop_tx, mut stop_rx) = oneshot::channel();
        let mut tracker = PeakMemoryTracker::new(source);
        tracker.record(probe());

        let task = tokio::spawn(async move {
            let mut ticker = tokio::time::interval(effective_interval);
            ticker.tick().await;
            loop {
                tokio::select! {
                    biased;
                    _ = &mut stop_rx => {
                        tracker.record(probe());
                        break;
                    }
                    _ = ticker.tick() => {
                        tracker.record(probe());
                    }
                }
            }
            tracker.summary()
        });

        Self {
            stop_tx: Some(stop_tx),
            task,
        }
    }

    /// Stops sampling, collects one final reading, and returns the peak metrics.
    pub async fn stop_and_summary(mut self) -> PeakMemoryMetrics {
        if let Some(tx) = self.stop_tx.take() {
            let _ = tx.send(());
        }
        self.task.await.unwrap_or_default()
    }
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

        // Dataset [10, 20, 30, 40, 50]: mean=30, sample stddev=sqrt(250)=15.8114
        // p50=30, p95=48 (pos=3.8 -> 40 + 0.8*10), p99=49.6 (pos=3.96 -> 40 + 0.96*10)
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

        // Reproducible with identical inputs.
        assert_eq!(cold_s1_r0, salted_prompt_ids(64, 42, 1, 0, CacheMode::Cold));

        // Warm mode reuses the exact same sequence across repetitions.
        let warm_r0 = salted_prompt_ids(64, 42, 1, 0, CacheMode::Warm);
        let warm_r1 = salted_prompt_ids(64, 42, 1, 1, CacheMode::Warm);
        let warm_r2 = salted_prompt_ids(64, 42, 1, 2, CacheMode::Warm);
        assert_eq!(warm_r0, warm_r1);
        assert_eq!(warm_r1, warm_r2);
    }

    #[test]
    fn peak_memory_tracker_records_vram_gtt_and_rss_separately() {
        let gib = 1024 * 1024 * 1024u64;
        let mut tracker = PeakMemoryTracker::new("proc_pid");
        tracker.record(ProcMemorySample {
            drm_resident_bytes: 10 * gib,
            drm_vram_resident_bytes: 9 * gib,
            drm_gtt_resident_bytes: gib,
            drm_system_resident_bytes: 0,
            rss_bytes: 2 * gib,
            total_bytes: 12 * gib,
        });
        tracker.record(ProcMemorySample {
            drm_resident_bytes: 11 * gib,
            drm_vram_resident_bytes: 8 * gib,
            drm_gtt_resident_bytes: 3 * gib,
            drm_system_resident_bytes: 0,
            rss_bytes: 4 * gib,
            total_bytes: 15 * gib,
        });
        let summary = tracker.summary();
        assert_eq!(summary.samples, 2);
        assert_eq!(summary.source, "proc_pid");
        assert!((summary.peak_drm_vram_gib - 9.0).abs() < 1e-6);
        assert!((summary.peak_drm_gtt_gib - 3.0).abs() < 1e-6);
        assert!((summary.peak_drm_total_gib - 11.0).abs() < 1e-6);
        assert!((summary.peak_rss_gib - 4.0).abs() < 1e-6);
        assert!((summary.peak_total_gib - 15.0).abs() < 1e-6);
    }
}
