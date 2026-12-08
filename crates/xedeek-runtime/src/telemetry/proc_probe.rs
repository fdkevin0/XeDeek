//! Safe, uncached per-request `/proc` and `xe` sysfs resource snapshots.

use std::fs;
use std::path::{Path, PathBuf};

use crate::telemetry::hw_cost::HardwareCostMetrics;
use crate::telemetry::sysfs_probe::{probe_drm_fdinfo, probe_xe_energy_joules};

const MS_PER_USER_HZ_TICK: f64 = 10.0;

/// Filesystem paths probed for host memory, process I/O, DRM fdinfo, and hwmon sensors.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TelemetryProbePaths {
    /// Path to `/proc/meminfo`.
    pub meminfo_path: PathBuf,
    /// Path to `/proc/self/io`.
    pub proc_io_path: PathBuf,
    /// Path to `/proc/self/stat`.
    pub proc_stat_path: PathBuf,
    /// Path to `/proc/self/task`.
    pub proc_task_dir: PathBuf,
    /// Path to `/proc/self/status` (fallback when `proc_task_dir` has no thread status entries).
    pub proc_status_path: PathBuf,
    /// Path to `/proc/self/fdinfo`.
    pub fdinfo_dir: PathBuf,
    /// Path to `/sys/class/drm`.
    pub drm_class_dir: PathBuf,
    /// Path to `/sys/class/hwmon`.
    pub hwmon_class_dir: PathBuf,
}

impl Default for TelemetryProbePaths {
    fn default() -> Self {
        Self::from_proc_dir(Some(Path::new("/proc/self")))
    }
}

impl TelemetryProbePaths {
    fn from_proc_dir(proc_dir: Option<&Path>) -> Self {
        let join = |leaf: &str| proc_dir.map_or_else(PathBuf::new, |p| p.join(leaf));
        Self {
            meminfo_path: PathBuf::from("/proc/meminfo"),
            proc_io_path: join("io"),
            proc_stat_path: join("stat"),
            proc_task_dir: join("task"),
            proc_status_path: join("status"),
            fdinfo_dir: join("fdinfo"),
            drm_class_dir: PathBuf::from("/sys/class/drm"),
            hwmon_class_dir: PathBuf::from("/sys/class/hwmon"),
        }
    }

    /// Returns probe paths targeting a specific Linux process ID (`/proc/<pid>/*`)
    /// while keeping host-wide `/proc/meminfo`, `/sys/class/drm`, and `/sys/class/hwmon`.
    #[must_use]
    pub fn for_pid(pid: u32) -> Self {
        Self::from_proc_dir(Some(&PathBuf::from(format!("/proc/{pid}"))))
    }

    /// Returns probe paths that sample only host-wide RAM and GPU sysfs sensors,
    /// leaving per-process `/proc/<pid>/*` paths empty when no runner is active.
    #[must_use]
    pub fn host_only() -> Self {
        Self::from_proc_dir(None)
    }
}

/// Point-in-time snapshot of process-wide NVMe I/O, CPU ticks/preemptions, and Intel `xe` GPU counters.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct RequestResourceSnapshot {
    /// Cumulative `/proc/self/io` `read_bytes`.
    pub io_read_bytes: u64,
    /// Cumulative `/proc/self/io` `write_bytes`.
    pub io_write_bytes: u64,
    /// Cumulative `/proc/self/stat` major page faults (`majflt`).
    pub majflt: u64,
    /// Cumulative `/proc/self/stat` user CPU time in `USER_HZ` ticks.
    pub utime_ticks: u64,
    /// Cumulative `/proc/self/stat` kernel CPU time in `USER_HZ` ticks.
    pub stime_ticks: u64,
    /// Sum of `nonvoluntary_ctxt_switches` across all threads in `/proc/self/task/*/status`.
    pub nivcsw: u64,
    /// Cumulative `drm-cycles-ccs` across DRM clients.
    pub ccs_cycles: Option<u64>,
    /// Maximum `drm-total-cycles-ccs` across DRM clients.
    pub ccs_total_cycles: Option<u64>,
    /// Cumulative `drm-cycles-bcs` across DRM clients.
    pub bcs_cycles: Option<u64>,
    /// Maximum `drm-total-cycles-bcs` across DRM clients.
    pub bcs_total_cycles: Option<u64>,
    /// Cumulative Intel `xe` package energy in Joules.
    pub gpu_energy_joules: Option<f64>,
}

impl RequestResourceSnapshot {
    /// Computes a [`HardwareCostMetrics`] populated with NVMe, CPU, GPU busy, and energy deltas
    /// from `start` to `self` (leaving engine-specific fields at their defaults).
    #[must_use]
    pub fn delta_since(&self, start: &Self) -> HardwareCostMetrics {
        let mut hw = HardwareCostMetrics::default();
        self.apply_delta(start, &mut hw);
        hw
    }

    /// Populates NVMe, CPU, GPU CCS/BCS busy ratios, and `gpu_joules` into `dst`
    /// using the delta from `start` to `self`.
    pub fn apply_delta(&self, start: &Self, dst: &mut HardwareCostMetrics) {
        dst.nvme_read_bytes = self.io_read_bytes.saturating_sub(start.io_read_bytes);
        dst.nvme_write_bytes = self.io_write_bytes.saturating_sub(start.io_write_bytes);
        dst.majflt = self.majflt.saturating_sub(start.majflt);
        dst.cpu_utime_ms =
            (self.utime_ticks.saturating_sub(start.utime_ticks) as f64) * MS_PER_USER_HZ_TICK;
        dst.cpu_stime_ms =
            (self.stime_ticks.saturating_sub(start.stime_ticks) as f64) * MS_PER_USER_HZ_TICK;
        dst.cpu_nivcsw = self.nivcsw.saturating_sub(start.nivcsw);
        dst.gpu_ccs_busy_ratio = ratio_delta(
            start.ccs_cycles,
            start.ccs_total_cycles,
            self.ccs_cycles,
            self.ccs_total_cycles,
        );
        dst.gpu_bcs_busy_ratio = ratio_delta(
            start.bcs_cycles,
            start.bcs_total_cycles,
            self.bcs_cycles,
            self.bcs_total_cycles,
        );
        dst.gpu_joules = match (start.gpu_energy_joules, self.gpu_energy_joules) {
            (Some(s), Some(e)) if e >= s && (e - s).is_finite() => e - s,
            _ => 0.0,
        };
    }
}

/// Takes an uncached [`RequestResourceSnapshot`] from explicit [`TelemetryProbePaths`].
#[must_use]
pub fn snapshot_request_from_paths(paths: &TelemetryProbePaths) -> RequestResourceSnapshot {
    let mut snap = RequestResourceSnapshot::default();
    if cfg!(not(target_os = "linux")) {
        return snap;
    }

    if let Some(text) = read_nonempty_path(&paths.proc_io_path) {
        (snap.io_read_bytes, snap.io_write_bytes) = parse_proc_io_bytes(&text);
    }
    if let Some((majflt, utime, stime)) =
        read_nonempty_path(&paths.proc_stat_path).and_then(|t| parse_proc_stat(&t))
    {
        (snap.majflt, snap.utime_ticks, snap.stime_ticks) = (majflt, utime, stime);
    }
    snap.nivcsw = read_task_group_nivcsw(&paths.proc_task_dir, &paths.proc_status_path);

    let fdinfo = probe_drm_fdinfo(&paths.fdinfo_dir);
    snap.ccs_cycles = fdinfo.ccs_cycles;
    snap.ccs_total_cycles = fdinfo.ccs_total_cycles;
    snap.bcs_cycles = fdinfo.bcs_cycles;
    snap.bcs_total_cycles = fdinfo.bcs_total_cycles;
    snap.gpu_energy_joules = probe_xe_energy_joules(&paths.hwmon_class_dir);
    snap
}

fn read_nonempty_path(path: &Path) -> Option<String> {
    (!path.as_os_str().is_empty())
        .then(|| fs::read_to_string(path).ok())
        .flatten()
}

pub(crate) fn parse_proc_io_bytes(text: &str) -> (u64, u64) {
    let (mut read_bytes, mut write_bytes, mut found) = (0u64, 0u64, 0u8);
    for line in text.lines() {
        let Some((key, rest)) = line.split_once(':') else {
            continue;
        };
        let Some(v) = rest.split_whitespace().next().and_then(|s| s.parse().ok()) else {
            continue;
        };
        match key {
            "read_bytes" => {
                read_bytes = v;
                found |= 1;
            }
            "write_bytes" => {
                write_bytes = v;
                found |= 2;
            }
            _ => continue,
        }
        if found == 3 {
            break;
        }
    }
    (read_bytes, write_bytes)
}

/// Parses `/proc/self/stat` strictly after `rfind(')') + 2`, returning `(majflt, utime, stime)`.
pub(crate) fn parse_proc_stat(text: &str) -> Option<(u64, u64, u64)> {
    let after = text.get(text.rfind(')')? + 1..)?.trim_start();
    let mut fields = after.split_whitespace();
    let majflt = fields.nth(9)?.parse().ok()?;
    let utime = fields.nth(1)?.parse().ok()?;
    let stime = fields.next()?.parse().ok()?;
    Some((majflt, utime, stime))
}

fn read_task_group_nivcsw(task_dir: &Path, status_fallback: &Path) -> u64 {
    if !task_dir.as_os_str().is_empty() {
        if let Ok(entries) = fs::read_dir(task_dir) {
            let mut sum = 0u64;
            let mut saw_status = false;
            for entry in entries.flatten() {
                if let Some(n) = fs::read_to_string(entry.path().join("status"))
                    .ok()
                    .and_then(|t| parse_status_nivcsw(&t))
                {
                    sum = sum.saturating_add(n);
                    saw_status = true;
                }
            }
            if saw_status {
                return sum;
            }
        }
    }
    read_nonempty_path(status_fallback)
        .and_then(|t| parse_status_nivcsw(&t))
        .unwrap_or(0)
}

fn parse_status_nivcsw(text: &str) -> Option<u64> {
    text.lines().rev().find_map(|line| {
        line.strip_prefix("nonvoluntary_ctxt_switches:")?
            .split_whitespace()
            .next()?
            .parse()
            .ok()
    })
}

fn ratio_delta(
    start_c: Option<u64>,
    start_t: Option<u64>,
    end_c: Option<u64>,
    end_t: Option<u64>,
) -> f64 {
    match (start_c, start_t, end_c, end_t) {
        (Some(sc), Some(st), Some(ec), Some(et)) if ec >= sc && et > st => {
            ((ec - sc) as f64 / (et - st) as f64).clamp(0.0, 1.0)
        }
        _ => -1.0,
    }
}
