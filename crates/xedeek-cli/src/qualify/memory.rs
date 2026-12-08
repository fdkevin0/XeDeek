//! Linux DRM VRAM/GTT + `VmRSS` memory sampler for `xedeek qualify`.
//!
//! Reuses [`xedeek_runtime::telemetry::probe_drm_fdinfo`] and [`xedeek_runtime::telemetry::parse_drm_fdinfo_size`]
//! instead of re-implementing `/proc/<pid>/fdinfo` parsing.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::Duration;

use serde::Serialize;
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

    let rss_bytes = read_proc_vm_rss(&proc_dir.join("status")).unwrap_or(0);
    let total_bytes = drm_resident_bytes.saturating_add(rss_bytes);

    ProcMemorySample {
        drm_resident_bytes,
        drm_vram_resident_bytes,
        drm_gtt_resident_bytes,
        drm_system_resident_bytes,
        rss_bytes,
        total_bytes,
    }
}

fn read_proc_vm_rss(status_path: &Path) -> Option<u64> {
    fs::read_to_string(status_path)
        .ok()?
        .lines()
        .find_map(|line| line.strip_prefix("VmRSS:").and_then(parse_drm_fdinfo_size))
}

/// Pure, deterministic peak memory tracker without timers or threads.
#[derive(Debug, Clone)]
pub struct MemoryTracker {
    pid: u32,
    cap_bytes: Option<u64>,
    peak_drm_bytes: u64,
    peak_rss_bytes: u64,
    peak_total_bytes: u64,
    samples_taken: usize,
    cap_exceeded: bool,
}

impl MemoryTracker {
    /// Creates a new tracker for `pid` with an optional total memory cap in GiB.
    #[must_use]
    pub fn new(pid: u32, cap_gib: Option<f64>) -> Self {
        let cap_bytes = cap_gib.map(|g| (g.max(0.0) * GIB_F64) as u64);
        Self {
            pid,
            cap_bytes,
            peak_drm_bytes: 0,
            peak_rss_bytes: 0,
            peak_total_bytes: 0,
            samples_taken: 0,
            cap_exceeded: false,
        }
    }

    /// Records a single memory sample and updates peak & cap-exceeded state.
    pub fn record(&mut self, snap: ProcMemorySample) {
        self.samples_taken += 1;
        self.peak_drm_bytes = self.peak_drm_bytes.max(snap.drm_resident_bytes);
        self.peak_rss_bytes = self.peak_rss_bytes.max(snap.rss_bytes);
        self.peak_total_bytes = self.peak_total_bytes.max(snap.total_bytes);
        if let Some(cap) = self.cap_bytes {
            if snap.total_bytes > cap {
                self.cap_exceeded = true;
            }
        }
    }

    /// Consumes recorded peak counters into a serializable [`MemorySummary`].
    #[must_use]
    pub fn summary(&self) -> MemorySummary {
        MemorySummary {
            pid: self.pid,
            samples: self.samples_taken,
            peak_drm_vram_gib: round_metric(self.peak_drm_bytes as f64 / GIB_F64, 4),
            peak_rss_gib: round_metric(self.peak_rss_bytes as f64 / GIB_F64, 4),
            peak_total_gib: round_metric(self.peak_total_bytes as f64 / GIB_F64, 4),
            cap_exceeded: self.cap_exceeded,
        }
    }
}

/// Pluggable sampling probe used by [`MemoryMonitor`] for deterministic tests.
pub type MemoryProbeFn = Arc<dyn Fn() -> ProcMemorySample + Send + Sync>;

/// Generic background Tokio poller shared by `qualify` and `bench` memory monitors.
pub(crate) struct PeriodicMemoryPoller<T> {
    stop_tx: Option<oneshot::Sender<()>>,
    task: JoinHandle<T>,
}

impl<T: Send + 'static> PeriodicMemoryPoller<T> {
    pub(crate) fn spawn<S>(
        interval: Duration,
        probe: MemoryProbeFn,
        mut state: S,
        record: fn(&mut S, ProcMemorySample),
        finish: fn(&S) -> T,
    ) -> Self
    where
        S: Send + 'static,
    {
        let effective_interval = interval.max(Duration::from_millis(50));
        let (stop_tx, mut stop_rx) = oneshot::channel();
        // Take an immediate synchronous sample before work begins so even instant runs record >= 1.
        record(&mut state, probe());

        let task = tokio::spawn(async move {
            let mut ticker = tokio::time::interval(effective_interval);
            ticker.tick().await;
            loop {
                tokio::select! {
                    biased;
                    _ = &mut stop_rx => {
                        record(&mut state, probe());
                        break;
                    }
                    _ = ticker.tick() => {
                        record(&mut state, probe());
                    }
                }
            }
            finish(&state)
        });

        Self {
            stop_tx: Some(stop_tx),
            task,
        }
    }

    pub(crate) async fn stop_or_else(mut self, fallback: impl FnOnce() -> T) -> T {
        if let Some(tx) = self.stop_tx.take() {
            let _ = tx.send(());
        }
        self.task.await.unwrap_or_else(|_| fallback())
    }
}

/// Background Tokio task that samples process DRM/RSS memory while qualification gates execute.
pub struct MemoryMonitor(PeriodicMemoryPoller<MemorySummary>);

impl MemoryMonitor {
    /// Starts periodic memory sampling for `pid` under `proc_root`.
    #[must_use]
    pub fn spawn_proc(
        pid: u32,
        cap_gib: Option<f64>,
        interval: Duration,
        proc_root: PathBuf,
    ) -> Self {
        let probe: MemoryProbeFn = Arc::new(move || sample_proc_memory(pid, &proc_root));
        Self::spawn_with_probe(pid, cap_gib, interval, probe)
    }

    /// Starts periodic memory sampling using a custom `probe` closure (for deterministic tests).
    #[must_use]
    pub fn spawn_with_probe(
        pid: u32,
        cap_gib: Option<f64>,
        interval: Duration,
        probe: MemoryProbeFn,
    ) -> Self {
        Self(PeriodicMemoryPoller::spawn(
            interval,
            probe,
            MemoryTracker::new(pid, cap_gib),
            MemoryTracker::record,
            MemoryTracker::summary,
        ))
    }

    /// Signals the monitor to stop, takes one final sample, and returns the peak [`MemorySummary`].
    pub async fn stop_and_summary(self) -> MemorySummary {
        self.0
            .stop_or_else(|| MemoryTracker::new(0, None).summary())
            .await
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

        // Client 7 appears on two fds (must be deduplicated, not doubled).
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
        // Client 9 contributes distinct VRAM + GTT residency.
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
    fn memory_tracker_enforces_cap_and_rounds_gib() {
        let gib = 1024 * 1024 * 1024u64;
        let mut under = MemoryTracker::new(100, Some(4.0));
        under.record(ProcMemorySample {
            drm_resident_bytes: 2 * gib,
            rss_bytes: gib,
            total_bytes: 3 * gib,
            ..ProcMemorySample::default()
        });
        let s_under = under.summary();
        assert_eq!(s_under.samples, 1);
        assert!(!s_under.cap_exceeded);
        assert!((s_under.peak_drm_vram_gib - 2.0).abs() < 1e-6);
        assert!((s_under.peak_rss_gib - 1.0).abs() < 1e-6);
        assert!((s_under.peak_total_gib - 3.0).abs() < 1e-6);

        let mut over = MemoryTracker::new(100, Some(2.5));
        over.record(ProcMemorySample {
            drm_resident_bytes: 2 * gib,
            rss_bytes: gib,
            total_bytes: 3 * gib,
            ..ProcMemorySample::default()
        });
        let s_over = over.summary();
        assert!(s_over.cap_exceeded);
    }
}
