//! Linux DRM VRAM/GTT + `VmRSS` memory sampler shared by `xedeek qualify`, `xedeek bench`,
//! and `xedeek bench serve`.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use serde::{Deserialize, Serialize};
use tokio::sync::oneshot;
use tokio::task::JoinHandle;
use xedeek_runtime::telemetry::{parse_drm_fdinfo_size, probe_drm_fdinfo, round_metric};

const GIB_F64: f64 = 1024.0 * 1024.0 * 1024.0;

/// Single point-in-time Linux DRM residency and host `VmRSS` measurement for a process.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ProcMemorySample {
    /// Total resident DRM bytes across VRAM, GTT, and system-backed BOs.
    pub drm_resident_bytes: u64,
    /// Resident GPU VRAM (`drm-resident-vram0`) in bytes.
    pub drm_vram_resident_bytes: u64,
    /// Resident GPU GTT (`drm-resident-gtt`) in bytes.
    pub drm_gtt_resident_bytes: u64,
    /// Resident system-backed DRM BOs (`drm-resident-system`) in bytes.
    pub drm_system_resident_bytes: u64,
    /// Host process resident set size (`VmRSS`) in bytes.
    pub rss_bytes: u64,
    /// Combined `drm_resident_bytes + rss_bytes`.
    pub total_bytes: u64,
}

/// Peak memory summary emitted in the `memory` block of [`crate::qualify::QualifyReport`].
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct MemorySummary {
    /// Monitored server process ID.
    pub pid: u32,
    /// Number of memory samples collected during qualification.
    pub samples: usize,
    /// Peak resident DRM memory in GiB (rounded to 4 decimal places).
    pub peak_drm_vram_gib: f64,
    /// Peak host `VmRSS` in GiB (rounded to 4 decimal places).
    pub peak_rss_gib: f64,
    /// Peak combined DRM + RSS memory in GiB (rounded to 4 decimal places).
    pub peak_total_gib: f64,
    /// Whether any sample exceeded the configured `--memory-cap-gib`.
    pub cap_exceeded: bool,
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

/// Policy controlling whether DRM/RSS monitoring and cap checks run during qualification.
#[derive(Debug, Clone, PartialEq)]
pub enum MemoryGatePolicy {
    /// Do not sample process memory or enforce a VRAM cap.
    Skip,
    /// Sample process memory for `pid` under `proc_root` with optional total GiB cap.
    Monitor {
        /// Target server PID.
        pid: u32,
        /// Optional maximum allowed DRM + RSS total in GiB.
        cap_gib: Option<f64>,
        /// Sampling interval while gates execute.
        interval: Duration,
        /// Root procfs directory (defaults to `/proc`).
        proc_root: PathBuf,
    },
}

/// Samples Linux DRM memory residency (deduplicated by `drm-client-id` via
/// [`xedeek_runtime::telemetry::probe_drm_fdinfo`]) plus host `VmRSS` from `<proc_root>/<pid>/status`.
#[must_use]
pub fn sample_proc_memory(pid: u32, proc_root: &Path) -> ProcMemorySample {
    let proc_dir = proc_root.join(pid.to_string());
    let drm = probe_drm_fdinfo(&proc_dir.join("fdinfo"));
    let drm_vram_resident_bytes = drm.vram_resident_bytes.unwrap_or(0);
    let drm_gtt_resident_bytes = drm.gtt_resident_bytes.unwrap_or(0);
    let drm_system_resident_bytes = drm.system_resident_bytes.unwrap_or(0);
    let drm_resident_bytes = drm_vram_resident_bytes
        .saturating_add(drm_gtt_resident_bytes)
        .saturating_add(drm_system_resident_bytes);
    let rss_bytes = fs::read_to_string(proc_dir.join("status"))
        .ok()
        .and_then(|s| {
            s.lines()
                .find_map(|l| l.strip_prefix("VmRSS:").and_then(parse_drm_fdinfo_size))
        })
        .unwrap_or(0);

    ProcMemorySample {
        drm_resident_bytes,
        drm_vram_resident_bytes,
        drm_gtt_resident_bytes,
        drm_system_resident_bytes,
        rss_bytes,
        total_bytes: drm_resident_bytes.saturating_add(rss_bytes),
    }
}

/// Pure, deterministic peak DRM/RSS memory tracker shared by `qualify` and `bench`.
#[derive(Debug, Clone, Default)]
pub struct ProcMemoryTracker {
    cap_bytes: Option<u64>,
    peak_vram_bytes: u64,
    peak_gtt_bytes: u64,
    peak_drm_total_bytes: u64,
    peak_rss_bytes: u64,
    peak_total_bytes: u64,
    samples: usize,
    cap_exceeded: bool,
}

impl ProcMemoryTracker {
    /// Creates a new tracker with an optional total memory cap in GiB.
    #[must_use]
    pub fn new(cap_gib: Option<f64>) -> Self {
        Self {
            cap_bytes: cap_gib.map(|g| (g.max(0.0) * GIB_F64) as u64),
            ..Self::default()
        }
    }

    /// Incorporates a single [`ProcMemorySample`] into the peak watermarks and cap check.
    pub fn record(&mut self, snap: ProcMemorySample) {
        self.samples += 1;
        self.peak_vram_bytes = self.peak_vram_bytes.max(snap.drm_vram_resident_bytes);
        self.peak_gtt_bytes = self.peak_gtt_bytes.max(snap.drm_gtt_resident_bytes);
        self.peak_drm_total_bytes = self.peak_drm_total_bytes.max(snap.drm_resident_bytes);
        self.peak_rss_bytes = self.peak_rss_bytes.max(snap.rss_bytes);
        self.peak_total_bytes = self.peak_total_bytes.max(snap.total_bytes);
        if self.cap_bytes.is_some_and(|cap| snap.total_bytes > cap) {
            self.cap_exceeded = true;
        }
    }

    /// Projects recorded peaks into a [`MemorySummary`] for `xedeek qualify`.
    #[must_use]
    pub fn qualify_summary(&self, pid: u32) -> MemorySummary {
        MemorySummary {
            pid,
            samples: self.samples,
            peak_drm_vram_gib: round_metric(self.peak_drm_total_bytes as f64 / GIB_F64, 4),
            peak_rss_gib: round_metric(self.peak_rss_bytes as f64 / GIB_F64, 4),
            peak_total_gib: round_metric(self.peak_total_bytes as f64 / GIB_F64, 4),
            cap_exceeded: self.cap_exceeded,
        }
    }

    /// Projects recorded peaks into a [`PeakMemoryMetrics`] for `xedeek bench`.
    #[must_use]
    pub fn bench_metrics(&self, source: impl Into<String>) -> PeakMemoryMetrics {
        PeakMemoryMetrics {
            peak_drm_vram_gib: round_metric(self.peak_vram_bytes as f64 / GIB_F64, 4),
            peak_drm_gtt_gib: round_metric(self.peak_gtt_bytes as f64 / GIB_F64, 4),
            peak_drm_total_gib: round_metric(self.peak_drm_total_bytes as f64 / GIB_F64, 4),
            peak_rss_gib: round_metric(self.peak_rss_bytes as f64 / GIB_F64, 4),
            peak_total_gib: round_metric(self.peak_total_bytes as f64 / GIB_F64, 4),
            samples: self.samples,
            source: source.into(),
        }
    }
}

/// Pluggable sampling probe used by [`ProcMemoryMonitor`] for deterministic tests.
pub type MemoryProbeFn = Arc<dyn Fn() -> ProcMemorySample + Send + Sync>;

/// Background Tokio task polling DRM VRAM/GTT + `VmRSS` while `qualify` or `bench` executes.
pub struct ProcMemoryMonitor {
    stop_tx: Option<oneshot::Sender<()>>,
    task: JoinHandle<ProcMemoryTracker>,
}

impl ProcMemoryMonitor {
    /// Starts periodic `/proc/<pid>` sampling using [`sample_proc_memory`].
    #[must_use]
    pub fn spawn_proc(
        pid: u32,
        cap_gib: Option<f64>,
        interval: Duration,
        proc_root: PathBuf,
    ) -> Self {
        let probe: MemoryProbeFn = Arc::new(move || sample_proc_memory(pid, &proc_root));
        Self::spawn_with_probe(cap_gib, interval, probe)
    }

    /// Starts periodic sampling with an injected probe closure (for deterministic tests).
    #[must_use]
    pub fn spawn_with_probe(
        cap_gib: Option<f64>,
        interval: Duration,
        probe: MemoryProbeFn,
    ) -> Self {
        let effective_interval = interval.max(Duration::from_millis(50));
        let (stop_tx, mut stop_rx) = oneshot::channel();
        let mut tracker = ProcMemoryTracker::new(cap_gib);
        // Immediate synchronous sample before work begins so even instant runs record >= 1.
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
            tracker
        });

        Self {
            stop_tx: Some(stop_tx),
            task,
        }
    }

    /// Signals the monitor to stop, takes one final sample, and returns the accumulated tracker.
    pub async fn stop(mut self) -> ProcMemoryTracker {
        if let Some(tx) = self.stop_tx.take() {
            let _ = tx.send(());
        }
        self.task.await.unwrap_or_default()
    }
}

#[cfg(test)]
mod tests {
    use tempfile::tempdir;

    use super::*;

    #[test]
    fn sample_proc_memory_deduplicates_drm_clients_via_telemetry() {
        let tmp = tempdir().expect("create tempdir");
        let pid_dir = tmp.path().join("4242");
        let fdinfo = pid_dir.join("fdinfo");
        fs::create_dir_all(&fdinfo).expect("create fdinfo dir");

        fs::write(
            fdinfo.join("3"),
            "drm-client-id:\t7\ndrm-resident-vram0:\t1048576 KiB\n",
        )
        .expect("write fd 3");
        fs::write(
            fdinfo.join("4"),
            "drm-client-id:\t7\ndrm-resident-vram0:\t1048576 KiB\n",
        )
        .expect("write fd 4");
        fs::write(
            fdinfo.join("5"),
            "drm-client-id:\t9\ndrm-resident-vram0:\t524288 KiB\ndrm-resident-gtt:\t131072 KiB\n",
        )
        .expect("write fd 5");
        fs::write(
            pid_dir.join("status"),
            "Name:\txedeek\nVmRSS:\t2097152 kB\n",
        )
        .expect("write status");

        let snap = sample_proc_memory(4242, tmp.path());
        assert_eq!(snap.drm_vram_resident_bytes, (1_048_576 + 524_288) * 1024);
        assert_eq!(snap.drm_gtt_resident_bytes, 131_072 * 1024);
        assert_eq!(
            snap.drm_resident_bytes,
            (1_048_576 + 524_288 + 131_072) * 1024
        );
        assert_eq!(snap.rss_bytes, 2_097_152 * 1024);
        assert_eq!(snap.total_bytes, snap.drm_resident_bytes + snap.rss_bytes);
    }

    #[test]
    fn proc_memory_tracker_enforces_cap_and_records_vram_gtt_rss() {
        let gib = 1024 * 1024 * 1024u64;
        let mut under = ProcMemoryTracker::new(Some(16.0));
        under.record(ProcMemorySample {
            drm_resident_bytes: 10 * gib,
            drm_vram_resident_bytes: 9 * gib,
            drm_gtt_resident_bytes: gib,
            drm_system_resident_bytes: 0,
            rss_bytes: 2 * gib,
            total_bytes: 12 * gib,
        });
        under.record(ProcMemorySample {
            drm_resident_bytes: 11 * gib,
            drm_vram_resident_bytes: 8 * gib,
            drm_gtt_resident_bytes: 3 * gib,
            drm_system_resident_bytes: 0,
            rss_bytes: 4 * gib,
            total_bytes: 15 * gib,
        });

        let q = under.qualify_summary(100);
        assert_eq!(q.samples, 2);
        assert!(!q.cap_exceeded);
        assert!((q.peak_drm_vram_gib - 11.0).abs() < 1e-6);
        assert!((q.peak_rss_gib - 4.0).abs() < 1e-6);
        assert!((q.peak_total_gib - 15.0).abs() < 1e-6);

        let b = under.bench_metrics("proc_pid");
        assert_eq!(b.samples, 2);
        assert_eq!(b.source, "proc_pid");
        assert!((b.peak_drm_vram_gib - 9.0).abs() < 1e-6);
        assert!((b.peak_drm_gtt_gib - 3.0).abs() < 1e-6);
        assert!((b.peak_drm_total_gib - 11.0).abs() < 1e-6);

        let mut over = ProcMemoryTracker::new(Some(2.5));
        over.record(ProcMemorySample {
            drm_resident_bytes: 2 * gib,
            rss_bytes: gib,
            total_bytes: 3 * gib,
            ..ProcMemorySample::default()
        });
        assert!(over.qualify_summary(100).cap_exceeded);
    }
}
