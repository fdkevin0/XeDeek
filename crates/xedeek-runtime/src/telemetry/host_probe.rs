//! Zero-root Linux `/proc` and Intel `xe` DRM/hwmon sysfs host telemetry probes
//! with a 1-second TTL cache, rate deltas, and uncached per-request resource snapshots.

use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicI64, Ordering};
use std::sync::{Mutex, MutexGuard, OnceLock};
use std::time::{Duration, Instant};

use xedeek_core::parse_meminfo_kb_field;

use crate::telemetry::hw_cost::HardwareCostMetrics;

static GLOBAL_HOST_PROBER: OnceLock<HostProber> = OnceLock::new();
const PROBE_CACHE_TTL_NS: i64 = 1_000_000_000;
const MS_PER_USER_HZ_TICK: f64 = 10.0;

/// Returns a process-wide [`HostProber`] configured with default Linux `/proc` and `/sys` paths.
#[must_use]
pub fn global_host_prober() -> &'static HostProber {
    GLOBAL_HOST_PROBER.get_or_init(|| HostProber::new(TelemetryProbePaths::default()))
}

fn lock<T>(m: &Mutex<T>) -> MutexGuard<'_, T> {
    m.lock().unwrap_or_else(std::sync::PoisonError::into_inner)
}

fn read_nonempty_dir(dir: &Path) -> Option<fs::ReadDir> {
    (!dir.as_os_str().is_empty())
        .then(|| fs::read_dir(dir).ok())
        .flatten()
}

fn parse_proc_kv_u64(text: &str, mut on_kv: impl FnMut(&str, u64) -> bool) {
    for (key, rest) in text.lines().filter_map(|l| l.split_once(':')) {
        let Some(v) = rest.split_whitespace().next().and_then(|s| s.parse().ok()) else {
            continue;
        };
        if on_kv(key, v) {
            break;
        }
    }
}

fn read_nonempty(path: &Path) -> Option<String> {
    (!path.as_os_str().is_empty())
        .then(|| fs::read_to_string(path).ok())
        .flatten()
}

fn read_line(path: &Path) -> Option<String> {
    Some(read_nonempty(path)?.lines().next()?.trim().to_owned())
}

fn read_parse<T: std::str::FromStr>(path: &Path) -> Option<T> {
    read_line(path)?.parse().ok()
}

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

/// Snapshot of host memory, disk read/write throughput, and Intel `xe` GPU telemetry.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct HostTelemetry {
    /// Total physical RAM (`MemTotal`) in bytes.
    pub mem_total_bytes: u64,
    /// Available host RAM (`MemAvailable`) in bytes.
    pub mem_available_bytes: u64,
    /// Linux page cache (`Cached`) in bytes.
    pub page_cache_bytes: u64,
    /// Cumulative process storage read bytes (`/proc/self/io`).
    pub disk_read_bytes_total: u64,
    /// Cumulative process storage write bytes (`/proc/self/io`).
    pub disk_write_bytes_total: u64,
    /// Recent process storage read throughput in MB/s.
    pub disk_read_mb_s: f64,
    /// Total GPU VRAM allocated by DRM clients (`drm-total-vram0`).
    pub gpu_vram_total_bytes: Option<u64>,
    /// Resident GPU VRAM bytes reported by Linux DRM `fdinfo` (`drm-resident-vram0`).
    pub gpu_vram_resident_bytes: Option<u64>,
    /// Resident GPU GTT bytes reported by Linux DRM `fdinfo` (`drm-resident-gtt`).
    pub gpu_gtt_resident_bytes: Option<u64>,
    /// Resident system-backed DRM BO bytes (`drm-resident-system`).
    pub gpu_system_resident_bytes: Option<u64>,
    /// GDDR6-to-host BO eviction spill in MiB (`((drm_total_vram0 - drm_resident_vram0) + drm_resident_system) / 1 MiB`).
    pub drm_gtt_spill_mb: Option<f64>,
    /// Intel `xe` CCS compute engine busy ratio (`0.0..=1.0`).
    pub gpu_ccs_busy_ratio: Option<f64>,
    /// Intel `xe` BCS blitter/copy engine busy ratio (`0.0..=1.0`).
    pub gpu_bcs_busy_ratio: Option<f64>,
    /// Actual GPU GT clock frequency in MHz.
    pub gpu_clock_mhz: Option<u64>,
    /// GPU frequency throttle status (`0` normal, `1` throttled).
    pub gpu_throttled: Option<u64>,
    /// GPU package temperature in degrees Celsius.
    pub gpu_temp_pkg_c: Option<f64>,
    /// GPU VRAM temperature in degrees Celsius.
    pub gpu_temp_vram_c: Option<f64>,
    /// Cumulative GPU package energy in Joules.
    pub gpu_energy_joules_total: Option<f64>,
    /// Host CPU temperature in degrees Celsius.
    pub cpu_temp_c: Option<f64>,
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
        let ratio = |sc, st, ec, et| match (sc, st, ec, et) {
            (Some(sc), Some(st), Some(ec), Some(et)) if ec >= sc && et > st => {
                (((ec - sc) as f64) / ((et - st) as f64)).clamp(0.0, 1.0)
            }
            _ => -1.0,
        };
        dst.nvme_read_bytes = self.io_read_bytes.saturating_sub(start.io_read_bytes);
        dst.nvme_write_bytes = self.io_write_bytes.saturating_sub(start.io_write_bytes);
        dst.majflt = self.majflt.saturating_sub(start.majflt);
        dst.cpu_utime_ms =
            (self.utime_ticks.saturating_sub(start.utime_ticks) as f64) * MS_PER_USER_HZ_TICK;
        dst.cpu_stime_ms =
            (self.stime_ticks.saturating_sub(start.stime_ticks) as f64) * MS_PER_USER_HZ_TICK;
        dst.cpu_nivcsw = self.nivcsw.saturating_sub(start.nivcsw);
        dst.gpu_ccs_busy_ratio = ratio(
            start.ccs_cycles,
            start.ccs_total_cycles,
            self.ccs_cycles,
            self.ccs_total_cycles,
        );
        dst.gpu_bcs_busy_ratio = ratio(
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

/// Aggregated Linux DRM `fdinfo` memory and engine-cycle counters for a process.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DrmFdinfoSnapshot {
    /// Total GPU VRAM allocated by DRM clients (`drm-total-vram0`) in bytes.
    pub vram_total_bytes: Option<u64>,
    /// Resident GPU VRAM (`drm-resident-vram0`) in bytes.
    pub vram_resident_bytes: Option<u64>,
    /// Resident GPU GTT (`drm-resident-gtt`) in bytes.
    pub gtt_resident_bytes: Option<u64>,
    /// Resident system-backed DRM BOs (`drm-resident-system`) in bytes.
    pub system_resident_bytes: Option<u64>,
    /// Cumulative CCS compute engine busy cycles (`drm-cycles-ccs`).
    pub ccs_cycles: Option<u64>,
    /// Cumulative CCS compute engine total cycles (`drm-total-cycles-ccs`).
    pub ccs_total_cycles: Option<u64>,
    /// Cumulative BCS blitter/copy engine busy cycles (`drm-cycles-bcs`).
    pub bcs_cycles: Option<u64>,
    /// Cumulative BCS blitter/copy engine total cycles (`drm-total-cycles-bcs`).
    pub bcs_total_cycles: Option<u64>,
}

/// Parses a Linux DRM `fdinfo` memory size string (e.g. `"15074016 KiB"`, `"512 MiB"`) into bytes.
#[must_use]
pub fn parse_drm_fdinfo_size(raw: &str) -> Option<u64> {
    let mut parts = raw.split_whitespace();
    let val: u64 = parts.next()?.parse().ok()?;
    let mult = match parts.next() {
        None | Some("B") => 1,
        Some("KiB" | "kB" | "KB") => 1024,
        Some("MiB" | "MB") => 1024 * 1024,
        Some("GiB" | "GB") => 1024 * 1024 * 1024,
        Some(_) => return None,
    };
    Some(val.saturating_mul(mult))
}

fn merge_fdinfo(dst: &mut DrmFdinfoSnapshot, src: &DrmFdinfoSnapshot, max_sizes: bool) {
    let f: fn(u64, u64) -> u64 = if max_sizes {
        u64::max
    } else {
        u64::saturating_add
    };
    let comb = |d: &mut Option<u64>, s: Option<u64>, op: fn(u64, u64) -> u64| {
        if let Some(v) = s {
            *d = Some(d.map_or(v, |cur| op(cur, v)));
        }
    };
    comb(&mut dst.vram_total_bytes, src.vram_total_bytes, f);
    comb(&mut dst.vram_resident_bytes, src.vram_resident_bytes, f);
    comb(&mut dst.gtt_resident_bytes, src.gtt_resident_bytes, f);
    comb(&mut dst.system_resident_bytes, src.system_resident_bytes, f);
    if let (Some(c), Some(t)) = (src.ccs_cycles, src.ccs_total_cycles) {
        comb(&mut dst.ccs_cycles, Some(c), f);
        comb(&mut dst.ccs_total_cycles, Some(t), u64::max);
    }
    if let (Some(c), Some(t)) = (src.bcs_cycles, src.bcs_total_cycles) {
        comb(&mut dst.bcs_cycles, Some(c), f);
        comb(&mut dst.bcs_total_cycles, Some(t), u64::max);
    }
}

/// Scans a Linux `/proc/<pid>/fdinfo` directory and aggregates DRM memory and engine counters,
/// deduplicating shared `drm-client-id` file descriptors.
#[must_use]
pub fn probe_drm_fdinfo(dir: &Path) -> DrmFdinfoSnapshot {
    let mut out = DrmFdinfoSnapshot::default();
    let Some(entries) = read_nonempty_dir(dir) else {
        return out;
    };
    let (mut clients, mut anon) = (
        HashMap::<String, DrmFdinfoSnapshot>::new(),
        DrmFdinfoSnapshot::default(),
    );
    for entry in entries.flatten() {
        let Ok(text) = fs::read_to_string(entry.path()) else {
            continue;
        };
        let (mut client_id, mut cur) = ("", DrmFdinfoSnapshot::default());
        for (key, rest) in text.lines().filter_map(|l| l.split_once(':')) {
            match key {
                "drm-client-id" => client_id = rest.trim(),
                "drm-total-vram0" => cur.vram_total_bytes = parse_drm_fdinfo_size(rest),
                "drm-resident-vram0" => cur.vram_resident_bytes = parse_drm_fdinfo_size(rest),
                "drm-resident-gtt" => cur.gtt_resident_bytes = parse_drm_fdinfo_size(rest),
                "drm-resident-system" => cur.system_resident_bytes = parse_drm_fdinfo_size(rest),
                "drm-cycles-ccs" => cur.ccs_cycles = rest.trim().parse().ok(),
                "drm-total-cycles-ccs" => cur.ccs_total_cycles = rest.trim().parse().ok(),
                "drm-cycles-bcs" => cur.bcs_cycles = rest.trim().parse().ok(),
                "drm-total-cycles-bcs" => cur.bcs_total_cycles = rest.trim().parse().ok(),
                _ => {}
            }
        }
        if cur != DrmFdinfoSnapshot::default() {
            if client_id.is_empty() {
                merge_fdinfo(&mut anon, &cur, false);
            } else {
                merge_fdinfo(clients.entry(client_id.to_owned()).or_default(), &cur, true);
            }
        }
    }
    for c in clients.into_values().chain(std::iter::once(anon)) {
        merge_fdinfo(&mut out, &c, false);
    }
    out
}

/// Takes an uncached [`RequestResourceSnapshot`] from explicit [`TelemetryProbePaths`].
#[must_use]
pub fn snapshot_request_from_paths(paths: &TelemetryProbePaths) -> RequestResourceSnapshot {
    let mut snap = RequestResourceSnapshot::default();
    if cfg!(not(target_os = "linux")) {
        return snap;
    }
    if let Some(text) = read_nonempty(&paths.proc_io_path) {
        (snap.io_read_bytes, snap.io_write_bytes) = parse_proc_io_bytes(&text);
    }
    if let Some((m, u, s)) = read_nonempty(&paths.proc_stat_path).and_then(|t| parse_proc_stat(&t))
    {
        (snap.majflt, snap.utime_ticks, snap.stime_ticks) = (m, u, s);
    }
    snap.nivcsw = read_task_group_nivcsw(&paths.proc_task_dir, &paths.proc_status_path);
    let fdinfo = probe_drm_fdinfo(&paths.fdinfo_dir);
    (snap.ccs_cycles, snap.ccs_total_cycles) = (fdinfo.ccs_cycles, fdinfo.ccs_total_cycles);
    (snap.bcs_cycles, snap.bcs_total_cycles) = (fdinfo.bcs_cycles, fdinfo.bcs_total_cycles);
    let mut ht = HostTelemetry::default();
    probe_hwmon_sysfs(&paths.hwmon_class_dir, &mut ht, true);
    snap.gpu_energy_joules = ht.gpu_energy_joules_total;
    snap
}

#[derive(Debug, Default)]
struct EngineBusyTracker {
    has_sample: bool,
    last_cycles: u64,
    last_total: u64,
    last_ratio: f64,
}

impl EngineBusyTracker {
    fn update(&mut self, cycles: Option<u64>, total: Option<u64>) -> Option<f64> {
        let (c, t) = (cycles?, total?);
        if self.has_sample && c >= self.last_cycles && t > self.last_total {
            self.last_ratio =
                (((c - self.last_cycles) as f64) / ((t - self.last_total) as f64)).clamp(0.0, 1.0);
            (self.last_cycles, self.last_total) = (c, t);
        } else if !self.has_sample || c < self.last_cycles || t < self.last_total {
            *self = Self {
                has_sample: true,
                last_cycles: c,
                last_total: t,
                last_ratio: 0.0,
            };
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

    fn is_fresh(stamp: &AtomicI64, ttl_ns: i64, now_ns: i64) -> bool {
        let c = stamp.load(Ordering::Acquire);
        ttl_ns > 0 && c > 0 && (now_ns - c) < ttl_ns
    }

    /// Replaces the probed filesystem paths and resets rate-delta state.
    pub fn set_paths(&self, paths: TelemetryProbePaths) {
        let mut st = lock(&self.state);
        st.paths = paths;
        st.has_io_sample = false;
        st.last_io_bytes = 0;
        st.last_disk_mb_s = 0.0;
        st.ccs = EngineBusyTracker::default();
        st.bcs = EngineBusyTracker::default();
        self.last_probe_ns.store(0, Ordering::Release);
        self.last_req_snap_ns.store(0, Ordering::Release);
    }

    /// Returns a clone of the currently configured [`TelemetryProbePaths`].
    #[must_use]
    pub fn paths(&self) -> TelemetryProbePaths {
        lock(&self.state).paths.clone()
    }

    /// Takes a direct, uncached per-request resource snapshot without advancing TTL-cache deltas.
    #[must_use]
    pub fn snapshot_request(&self) -> RequestResourceSnapshot {
        snapshot_request_from_paths(&self.paths())
    }

    /// Takes a TTL-cached per-request resource snapshot, reusing the cached value while younger
    /// than `ttl` so bursts of request admissions/completions avoid redundant `/proc` + `fdinfo` scans.
    #[must_use]
    pub fn snapshot_request_cached(&self, ttl: Duration) -> RequestResourceSnapshot {
        let ttl_ns = ttl.as_nanos().min(i64::MAX as u128) as i64;
        let now_ns = self.epoch.elapsed().as_nanos() as i64;
        if Self::is_fresh(&self.last_req_snap_ns, ttl_ns, now_ns) {
            return lock(&self.state).cached_req_snap;
        }
        let snap = snapshot_request_from_paths(&self.paths());
        lock(&self.state).cached_req_snap = snap;
        self.last_req_snap_ns
            .store(now_ns.max(1), Ordering::Release);
        snap
    }

    /// Samples host telemetry, reusing the cached snapshot within the 1s TTL unless `force_refresh`.
    #[must_use]
    pub fn sample(&self, force_refresh: bool) -> HostTelemetry {
        let now_ns = self.epoch.elapsed().as_nanos() as i64;
        if !force_refresh && Self::is_fresh(&self.last_probe_ns, PROBE_CACHE_TTL_NS, now_ns) {
            return lock(&self.state).cached.clone();
        }
        let mut st = lock(&self.state);
        if !force_refresh && Self::is_fresh(&self.last_probe_ns, PROBE_CACHE_TTL_NS, now_ns) {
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
    if let Some(text) = read_nonempty(&st.paths.meminfo_path) {
        parse_meminfo(&text, &mut ht);
    }
    if let Some(text) = read_nonempty(&st.paths.proc_io_path) {
        let (read_bytes, write_bytes) = parse_proc_io_bytes(&text);
        (ht.disk_read_bytes_total, ht.disk_write_bytes_total) = (read_bytes, write_bytes);
        let now = Instant::now();
        if st.has_io_sample {
            let dt = now.duration_since(st.last_io_time).as_secs_f64();
            if dt > 1e-3 && read_bytes >= st.last_io_bytes {
                st.last_disk_mb_s = ((read_bytes - st.last_io_bytes) as f64) / (1_048_576.0 * dt);
                (st.last_io_bytes, st.last_io_time) = (read_bytes, now);
            }
        } else {
            st.has_io_sample = true;
            (st.last_io_bytes, st.last_io_time, st.last_disk_mb_s) = (read_bytes, now, 0.0);
        }
        ht.disk_read_mb_s = st.last_disk_mb_s;
    }

    let fdinfo = probe_drm_fdinfo(&st.paths.fdinfo_dir);
    ht.gpu_vram_total_bytes = fdinfo.vram_total_bytes;
    ht.gpu_vram_resident_bytes = fdinfo.vram_resident_bytes;
    ht.gpu_gtt_resident_bytes = fdinfo.gtt_resident_bytes;
    ht.gpu_system_resident_bytes = fdinfo.system_resident_bytes;
    if fdinfo.vram_total_bytes.is_some()
        || fdinfo.vram_resident_bytes.is_some()
        || fdinfo.system_resident_bytes.is_some()
    {
        let evicted = fdinfo
            .vram_total_bytes
            .zip(fdinfo.vram_resident_bytes)
            .map_or(0, |(tot, res)| tot.saturating_sub(res));
        ht.drm_gtt_spill_mb = Some(
            (evicted.saturating_add(fdinfo.system_resident_bytes.unwrap_or(0)) as f64)
                / 1_048_576.0,
        );
    }
    ht.gpu_ccs_busy_ratio = st.ccs.update(fdinfo.ccs_cycles, fdinfo.ccs_total_cycles);
    ht.gpu_bcs_busy_ratio = st.bcs.update(fdinfo.bcs_cycles, fdinfo.bcs_total_cycles);

    probe_drm_card_sysfs(&st.paths.drm_class_dir, &mut ht);
    probe_hwmon_sysfs(&st.paths.hwmon_class_dir, &mut ht, false);
    ht
}

fn parse_meminfo(text: &str, ht: &mut HostTelemetry) {
    if let Some(kb) = parse_meminfo_kb_field(text, "MemTotal:") {
        ht.mem_total_bytes = kb.saturating_mul(1024);
    }
    if let Some(kb) = parse_meminfo_kb_field(text, "MemAvailable:") {
        ht.mem_available_bytes = kb.saturating_mul(1024);
    }
    if let Some(kb) = parse_meminfo_kb_field(text, "Cached:") {
        ht.page_cache_bytes = kb.saturating_mul(1024);
    }
}

fn parse_proc_io_bytes(text: &str) -> (u64, u64) {
    let (mut r, mut w, mut found) = (0u64, 0u64, 0u8);
    parse_proc_kv_u64(text, |key, v| {
        match key {
            "read_bytes" => {
                r = v;
                found |= 1;
            }
            "write_bytes" => {
                w = v;
                found |= 2;
            }
            _ => return false,
        }
        found == 3
    });
    (r, w)
}

fn parse_proc_stat(text: &str) -> Option<(u64, u64, u64)> {
    let after = text.get(text.rfind(')')? + 1..)?.trim_start();
    let mut fields = after.split_whitespace();
    Some((
        fields.nth(9)?.parse().ok()?,
        fields.nth(1)?.parse().ok()?,
        fields.next()?.parse().ok()?,
    ))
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

fn read_task_group_nivcsw(task_dir: &Path, status_fallback: &Path) -> u64 {
    if let Some(entries) = read_nonempty_dir(task_dir) {
        let (mut sum, mut saw) = (0u64, false);
        for entry in entries.flatten() {
            if let Some(n) = fs::read_to_string(entry.path().join("status"))
                .ok()
                .and_then(|t| parse_status_nivcsw(&t))
            {
                sum = sum.saturating_add(n);
                saw = true;
            }
        }
        if saw {
            return sum;
        }
    }
    read_nonempty(status_fallback)
        .and_then(|t| parse_status_nivcsw(&t))
        .unwrap_or(0)
}

fn probe_drm_card_sysfs(drm_dir: &Path, ht: &mut HostTelemetry) {
    let Some(entries) = read_nonempty_dir(drm_dir) else {
        return;
    };
    let mut cards: Vec<(u32, PathBuf)> = entries
        .flatten()
        .filter_map(|e| {
            let name = e.file_name().to_string_lossy().into_owned();
            Some((name.strip_prefix("card")?.parse::<u32>().ok()?, e.path()))
        })
        .collect();
    cards.sort_unstable_by_key(|(num, _)| *num);
    for (_, card_path) in cards {
        let freq_dir = card_path.join("device/tile0/gt0/freq0");
        if !freq_dir.exists() {
            continue;
        }
        ht.gpu_clock_mhz = read_parse(&freq_dir.join("act_freq")).or(ht.gpu_clock_mhz);
        ht.gpu_throttled = read_parse::<u64>(&freq_dir.join("throttle/status"))
            .map(|st| u64::from(st != 0))
            .or(ht.gpu_throttled);
        if ht.gpu_clock_mhz.is_some() || ht.gpu_throttled.is_some() {
            return;
        }
    }
}

fn scan_hwmon_inputs(dir: &Path, prefix: &str) -> Vec<(String, Option<String>, String)> {
    let Ok(files) = fs::read_dir(dir) else {
        return Vec::new();
    };
    files
        .flatten()
        .filter_map(|f| {
            let fname = f.file_name().to_string_lossy().into_owned();
            let stem = fname.strip_suffix("_input")?.to_owned();
            if !stem.starts_with(prefix) {
                return None;
            }
            let val = read_line(&f.path())?;
            let label = read_line(&dir.join(format!("{stem}_label")));
            Some((stem, label, val))
        })
        .collect()
}

fn probe_hwmon_sysfs(hwmon_dir: &Path, ht: &mut HostTelemetry, energy_only: bool) {
    let Ok(entries) = fs::read_dir(hwmon_dir) else {
        return;
    };
    let (mut found_k10, mut found_pkg_energy) = (false, false);
    for entry in entries.flatten() {
        let dir = entry.path();
        match read_line(&dir.join("name")).as_deref() {
            Some("xe") => {
                if !energy_only {
                    for (_, label, raw) in scan_hwmon_inputs(&dir, "temp") {
                        let Ok(mc) = raw.parse::<i64>() else { continue };
                        match label.as_deref() {
                            Some("pkg") => ht.gpu_temp_pkg_c = Some((mc as f64) * 1e-3),
                            Some("vram") => ht.gpu_temp_vram_c = Some((mc as f64) * 1e-3),
                            _ => {}
                        }
                    }
                }
                for (_, label, raw) in scan_hwmon_inputs(&dir, "energy") {
                    let Ok(uj) = raw.parse::<u64>() else { continue };
                    let is_pkg = label.as_deref() == Some("pkg");
                    if is_pkg || (!found_pkg_energy && ht.gpu_energy_joules_total.is_none()) {
                        ht.gpu_energy_joules_total = Some((uj as f64) * 1e-6);
                        found_pkg_energy |= is_pkg;
                    }
                }
                if energy_only && found_pkg_energy {
                    return;
                }
            }
            Some("k10temp") if !energy_only => {
                if let Some(c) = probe_cpu_hwmon(&dir, "Tctl") {
                    ht.cpu_temp_c = Some(c);
                    found_k10 = true;
                }
            }
            Some("coretemp") if !energy_only && !found_k10 => {
                if let Some(c) = probe_cpu_hwmon(&dir, "Package id 0") {
                    ht.cpu_temp_c = Some(c);
                }
            }
            _ => {}
        }
    }
}

fn probe_cpu_hwmon(dir: &Path, preferred_label: &str) -> Option<f64> {
    let (mut preferred, mut fallback) = (None, None);
    for (stem, label, raw) in scan_hwmon_inputs(dir, "temp") {
        let Ok(mc) = raw.parse::<i64>() else { continue };
        let deg_c = (mc as f64) * 1e-3;
        if label.as_deref() == Some(preferred_label) {
            preferred = Some(deg_c);
        } else if stem == "temp1" {
            fallback.get_or_insert(deg_c);
        }
    }
    preferred.or(fallback)
}

#[cfg(all(test, target_os = "linux"))]
mod tests {
    use super::*;

    #[test]
    fn snapshot_request_cached_reuses_within_ttl_and_refreshes_on_zero_ttl_or_set_paths() {
        let tmp = tempfile::tempdir().unwrap();
        let io_path = tmp.path().join("io");
        fs::write(&io_path, "read_bytes: 1024\nwrite_bytes: 512\n").unwrap();

        let paths = TelemetryProbePaths {
            proc_io_path: io_path.clone(),
            meminfo_path: PathBuf::new(),
            drm_class_dir: PathBuf::new(),
            hwmon_class_dir: PathBuf::new(),
            ..TelemetryProbePaths::host_only()
        };
        let prober = HostProber::new(paths.clone());

        let s1 = prober.snapshot_request_cached(Duration::from_secs(60));
        assert_eq!((s1.io_read_bytes, s1.io_write_bytes), (1024, 512));

        fs::write(&io_path, "read_bytes: 4096\nwrite_bytes: 2048\n").unwrap();
        assert_eq!(
            prober
                .snapshot_request_cached(Duration::from_secs(60))
                .io_read_bytes,
            1024
        );

        let s3 = prober.snapshot_request_cached(Duration::ZERO);
        assert_eq!((s3.io_read_bytes, s3.io_write_bytes), (4096, 2048));

        fs::write(&io_path, "read_bytes: 8192\nwrite_bytes: 0\n").unwrap();
        prober.set_paths(paths);
        assert_eq!(
            prober
                .snapshot_request_cached(Duration::from_secs(60))
                .io_read_bytes,
            8192
        );
    }
}
