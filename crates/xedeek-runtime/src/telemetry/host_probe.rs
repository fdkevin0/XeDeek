//! Zero-root Linux `/proc` and Intel `xe` DRM/hwmon sysfs host telemetry probes
//! with a 1-second TTL cache and rate deltas.

use std::fs;
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::{Mutex, OnceLock};
use std::time::{Duration, Instant};

pub use crate::telemetry::proc_probe::TelemetryProbePaths;
use crate::telemetry::proc_probe::{
    parse_proc_io_bytes, snapshot_request_from_paths, RequestResourceSnapshot,
};
pub use crate::telemetry::sysfs_probe::HostTelemetry;
use crate::telemetry::sysfs_probe::{probe_drm_card_sysfs, probe_drm_fdinfo, probe_hwmon_sysfs};

static GLOBAL_HOST_PROBER: OnceLock<HostProber> = OnceLock::new();

/// Returns a process-wide [`HostProber`] configured with default Linux `/proc` and `/sys` paths.
#[must_use]
pub fn global_host_prober() -> &'static HostProber {
    GLOBAL_HOST_PROBER.get_or_init(|| HostProber::new(TelemetryProbePaths::default()))
}

const PROBE_CACHE_TTL_NS: i64 = 1_000_000_000;

#[derive(Debug, Default)]
struct EngineBusyTracker {
    has_sample: bool,
    last_cycles: u64,
    last_total: u64,
    last_ratio: f64,
}

impl EngineBusyTracker {
    fn reset(&mut self) {
        self.has_sample = false;
        self.last_cycles = 0;
        self.last_total = 0;
        self.last_ratio = 0.0;
    }

    fn update(&mut self, cycles: Option<u64>, total: Option<u64>) -> Option<f64> {
        let (c, t) = (cycles?, total?);
        if self.has_sample && c >= self.last_cycles && t > self.last_total {
            self.last_ratio =
                (((c - self.last_cycles) as f64) / ((t - self.last_total) as f64)).clamp(0.0, 1.0);
            self.last_cycles = c;
            self.last_total = t;
        } else if !self.has_sample || c < self.last_cycles || t < self.last_total {
            self.has_sample = true;
            self.last_cycles = c;
            self.last_total = t;
            self.last_ratio = 0.0;
        }
        Some(self.last_ratio)
    }
}

#[derive(Debug)]
struct ProbeState {
    paths: TelemetryProbePaths,
    cached: HostTelemetry,
    cached_req_snap: RequestResourceSnapshot,
    has_io_sample: bool,
    last_io_bytes: u64,
    last_io_time: Instant,
    last_disk_mb_s: f64,
    ccs: EngineBusyTracker,
    bcs: EngineBusyTracker,
}

/// Thread-safe, 1-second TTL-cached host and GPU sysfs prober.
#[derive(Debug)]
pub struct HostProber {
    epoch: Instant,
    last_probe_ns: AtomicI64,
    last_req_snap_ns: AtomicI64,
    state: Mutex<ProbeState>,
}

impl HostProber {
    /// Creates a new [`HostProber`] targeting `paths`.
    #[must_use]
    pub fn new(paths: TelemetryProbePaths) -> Self {
        let now = Instant::now();
        Self {
            epoch: now,
            last_probe_ns: AtomicI64::new(0),
            last_req_snap_ns: AtomicI64::new(0),
            state: Mutex::new(ProbeState {
                paths,
                cached: HostTelemetry::default(),
                cached_req_snap: RequestResourceSnapshot::default(),
                has_io_sample: false,
                last_io_bytes: 0,
                last_io_time: now,
                last_disk_mb_s: 0.0,
                ccs: EngineBusyTracker::default(),
                bcs: EngineBusyTracker::default(),
            }),
        }
    }

    /// Replaces the probed filesystem paths and resets rate-delta state.
    pub fn set_paths(&self, paths: TelemetryProbePaths) {
        let mut st = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        st.paths = paths;
        st.has_io_sample = false;
        st.last_io_bytes = 0;
        st.last_disk_mb_s = 0.0;
        st.ccs.reset();
        st.bcs.reset();
        self.last_probe_ns.store(0, Ordering::Release);
        self.last_req_snap_ns.store(0, Ordering::Release);
    }

    /// Returns a clone of the currently configured [`TelemetryProbePaths`].
    #[must_use]
    pub fn paths(&self) -> TelemetryProbePaths {
        self.state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .paths
            .clone()
    }

    /// Takes a direct, uncached per-request resource snapshot without advancing TTL-cache deltas.
    #[must_use]
    pub fn snapshot_request(&self) -> RequestResourceSnapshot {
        let paths = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .paths
            .clone();
        snapshot_request_from_paths(&paths)
    }

    /// Takes a TTL-cached per-request resource snapshot, reusing the cached value while younger
    /// than `ttl` so bursts of request admissions/completions avoid redundant `/proc` + `fdinfo` scans.
    #[must_use]
    pub fn snapshot_request_cached(&self, ttl: Duration) -> RequestResourceSnapshot {
        let ttl_ns = ttl.as_nanos().min(i64::MAX as u128) as i64;
        let now_ns = self.epoch.elapsed().as_nanos() as i64;
        let cached_ns = self.last_req_snap_ns.load(Ordering::Acquire);
        if ttl_ns > 0 && cached_ns > 0 && (now_ns - cached_ns) < ttl_ns {
            return self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .cached_req_snap;
        }
        let paths = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .paths
            .clone();
        let snap = snapshot_request_from_paths(&paths);
        let mut st = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        st.cached_req_snap = snap;
        self.last_req_snap_ns
            .store(now_ns.max(1), Ordering::Release);
        snap
    }

    /// Samples host telemetry, reusing the cached snapshot within the 1s TTL unless `force_refresh`.
    #[must_use]
    pub fn sample(&self, force_refresh: bool) -> HostTelemetry {
        let now_ns = self.epoch.elapsed().as_nanos() as i64;
        let cached_ns = self.last_probe_ns.load(Ordering::Acquire);
        if !force_refresh && cached_ns > 0 && (now_ns - cached_ns) < PROBE_CACHE_TTL_NS {
            return self
                .state
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner)
                .cached
                .clone();
        }

        let mut st = self
            .state
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let recheck = self.last_probe_ns.load(Ordering::Relaxed);
        if !force_refresh && recheck > 0 && (now_ns - recheck) < PROBE_CACHE_TTL_NS {
            return st.cached.clone();
        }

        let ht = collect_linux_telemetry(&mut st);
        st.cached = ht.clone();
        self.last_probe_ns.store(now_ns.max(1), Ordering::Release);
        ht
    }
}

fn collect_linux_telemetry(st: &mut ProbeState) -> HostTelemetry {
    let mut ht = HostTelemetry::default();
    if cfg!(not(target_os = "linux")) {
        return ht;
    }

    if !st.paths.meminfo_path.as_os_str().is_empty() {
        if let Ok(text) = fs::read_to_string(&st.paths.meminfo_path) {
            parse_meminfo(&text, &mut ht);
        }
    }

    if !st.paths.proc_io_path.as_os_str().is_empty() {
        if let Ok(text) = fs::read_to_string(&st.paths.proc_io_path) {
            let (read_bytes, write_bytes) = parse_proc_io_bytes(&text);
            ht.disk_read_bytes_total = read_bytes;
            ht.disk_write_bytes_total = write_bytes;
            let now = Instant::now();
            if st.has_io_sample {
                let dt = now.duration_since(st.last_io_time).as_secs_f64();
                if dt > 1e-3 && read_bytes >= st.last_io_bytes {
                    let delta_mb = ((read_bytes - st.last_io_bytes) as f64) / (1024.0 * 1024.0);
                    st.last_disk_mb_s = delta_mb / dt;
                    st.last_io_bytes = read_bytes;
                    st.last_io_time = now;
                }
            } else {
                st.has_io_sample = true;
                st.last_io_bytes = read_bytes;
                st.last_io_time = now;
                st.last_disk_mb_s = 0.0;
            }
            ht.disk_read_mb_s = st.last_disk_mb_s;
        }
    }

    let fdinfo = probe_drm_fdinfo(&st.paths.fdinfo_dir);
    ht.gpu_vram_total_bytes = fdinfo.vram_total_bytes;
    ht.gpu_vram_resident_bytes = fdinfo.vram_resident_bytes;
    ht.gpu_gtt_resident_bytes = fdinfo.gtt_resident_bytes;
    ht.gpu_system_resident_bytes = fdinfo.system_resident_bytes;
    ht.drm_gtt_spill_mb = compute_drm_gtt_spill_mb(
        fdinfo.vram_total_bytes,
        fdinfo.vram_resident_bytes,
        fdinfo.system_resident_bytes,
    );
    ht.gpu_ccs_busy_ratio = st.ccs.update(fdinfo.ccs_cycles, fdinfo.ccs_total_cycles);
    ht.gpu_bcs_busy_ratio = st.bcs.update(fdinfo.bcs_cycles, fdinfo.bcs_total_cycles);

    probe_drm_card_sysfs(&st.paths.drm_class_dir, &mut ht);
    probe_hwmon_sysfs(&st.paths.hwmon_class_dir, &mut ht);
    ht
}

fn compute_drm_gtt_spill_mb(
    vram_total: Option<u64>,
    vram_resident: Option<u64>,
    system_resident: Option<u64>,
) -> Option<f64> {
    if vram_total.is_none() && vram_resident.is_none() && system_resident.is_none() {
        return None;
    }
    let evicted = match (vram_total, vram_resident) {
        (Some(tot), Some(res)) => tot.saturating_sub(res),
        _ => 0,
    };
    let spill_bytes = evicted.saturating_add(system_resident.unwrap_or(0));
    Some((spill_bytes as f64) / 1_048_576.0)
}

fn parse_meminfo(text: &str, ht: &mut HostTelemetry) {
    let mut found = 0u8;
    for line in text.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            if let Some(kb) = parse_first_u64(rest) {
                ht.mem_total_bytes = kb.saturating_mul(1024);
                found += 1;
            }
        } else if let Some(rest) = line.strip_prefix("MemAvailable:") {
            if let Some(kb) = parse_first_u64(rest) {
                ht.mem_available_bytes = kb.saturating_mul(1024);
                found += 1;
            }
        } else if let Some(rest) = line.strip_prefix("Cached:") {
            if let Some(kb) = parse_first_u64(rest) {
                ht.page_cache_bytes = kb.saturating_mul(1024);
                found += 1;
            }
        }
        if found >= 3 {
            break;
        }
    }
}

fn parse_first_u64(s: &str) -> Option<u64> {
    s.split_whitespace().next()?.parse::<u64>().ok()
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;
    use std::path::PathBuf;

    #[test]
    fn snapshot_request_cached_reuses_within_ttl_and_refreshes_on_zero_ttl_or_set_paths() {
        let tmp = tempfile::tempdir().unwrap();
        let io_path = tmp.path().join("io");
        fs::write(&io_path, "read_bytes: 1024\nwrite_bytes: 512\n").unwrap();

        let paths = TelemetryProbePaths {
            meminfo_path: PathBuf::new(),
            proc_io_path: io_path.clone(),
            proc_stat_path: PathBuf::new(),
            proc_task_dir: PathBuf::new(),
            proc_status_path: PathBuf::new(),
            fdinfo_dir: PathBuf::new(),
            drm_class_dir: PathBuf::new(),
            hwmon_class_dir: PathBuf::new(),
        };
        let prober = HostProber::new(paths.clone());

        let s1 = prober.snapshot_request_cached(Duration::from_secs(60));
        assert_eq!(s1.io_read_bytes, 1024);
        assert_eq!(s1.io_write_bytes, 512);

        // Mutate underlying fixture: long-TTL cached call must NOT re-read filesystem.
        fs::write(&io_path, "read_bytes: 4096\nwrite_bytes: 2048\n").unwrap();
        let s2 = prober.snapshot_request_cached(Duration::from_secs(60));
        assert_eq!(s2.io_read_bytes, 1024);

        // Zero TTL forces a direct refresh and updates the cache.
        let s3 = prober.snapshot_request_cached(Duration::ZERO);
        assert_eq!(s3.io_read_bytes, 4096);
        assert_eq!(s3.io_write_bytes, 2048);

        // set_paths invalidates the cached request snapshot.
        fs::write(&io_path, "read_bytes: 8192\nwrite_bytes: 0\n").unwrap();
        prober.set_paths(paths);
        let s4 = prober.snapshot_request_cached(Duration::from_secs(60));
        assert_eq!(s4.io_read_bytes, 8192);
    }
}
