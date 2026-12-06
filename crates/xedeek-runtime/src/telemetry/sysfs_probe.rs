//! Linux DRM `fdinfo`, `/sys/class/drm`, and `/sys/class/hwmon` probes.

use std::collections::HashMap;
use std::fs;
use std::path::Path;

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

fn max_opt(dst: &mut Option<u64>, val: u64) {
    *dst = Some(dst.map_or(val, |cur| cur.max(val)));
}

fn add_opt(dst: &mut Option<u64>, val: u64) {
    *dst = Some(dst.map_or(val, |cur| cur.saturating_add(val)));
}

fn merge_fdinfo(dst: &mut DrmFdinfoSnapshot, src: &DrmFdinfoSnapshot, max_sizes: bool) {
    let combine = if max_sizes { max_opt } else { add_opt };
    if let Some(v) = src.vram_total_bytes {
        combine(&mut dst.vram_total_bytes, v);
    }
    if let Some(v) = src.vram_resident_bytes {
        combine(&mut dst.vram_resident_bytes, v);
    }
    if let Some(v) = src.gtt_resident_bytes {
        combine(&mut dst.gtt_resident_bytes, v);
    }
    if let Some(v) = src.system_resident_bytes {
        combine(&mut dst.system_resident_bytes, v);
    }
    if let (Some(c), Some(t)) = (src.ccs_cycles, src.ccs_total_cycles) {
        combine(&mut dst.ccs_cycles, c);
        max_opt(&mut dst.ccs_total_cycles, t);
    }
    if let (Some(c), Some(t)) = (src.bcs_cycles, src.bcs_total_cycles) {
        combine(&mut dst.bcs_cycles, c);
        max_opt(&mut dst.bcs_total_cycles, t);
    }
}

/// Scans a Linux `/proc/<pid>/fdinfo` directory and aggregates DRM memory and engine counters,
/// deduplicating shared `drm-client-id` file descriptors.
#[must_use]
pub fn probe_drm_fdinfo(dir: &Path) -> DrmFdinfoSnapshot {
    let mut out = DrmFdinfoSnapshot::default();
    if dir.as_os_str().is_empty() {
        return out;
    }
    let Ok(entries) = fs::read_dir(dir) else {
        return out;
    };
    let mut clients: HashMap<String, DrmFdinfoSnapshot> = HashMap::new();
    let mut anon = DrmFdinfoSnapshot::default();

    for entry in entries.flatten() {
        let Ok(text) = fs::read_to_string(entry.path()) else {
            continue;
        };
        let mut client_id = String::new();
        let mut cur = DrmFdinfoSnapshot::default();
        for line in text.lines() {
            if let Some(rest) = line.strip_prefix("drm-client-id:") {
                rest.trim().clone_into(&mut client_id);
            } else if let Some(rest) = line.strip_prefix("drm-total-vram0:") {
                cur.vram_total_bytes = parse_drm_fdinfo_size(rest);
            } else if let Some(rest) = line.strip_prefix("drm-resident-vram0:") {
                cur.vram_resident_bytes = parse_drm_fdinfo_size(rest);
            } else if let Some(rest) = line.strip_prefix("drm-resident-gtt:") {
                cur.gtt_resident_bytes = parse_drm_fdinfo_size(rest);
            } else if let Some(rest) = line.strip_prefix("drm-resident-system:") {
                cur.system_resident_bytes = parse_drm_fdinfo_size(rest);
            } else if let Some(rest) = line.strip_prefix("drm-cycles-ccs:") {
                cur.ccs_cycles = rest.trim().parse().ok();
            } else if let Some(rest) = line.strip_prefix("drm-total-cycles-ccs:") {
                cur.ccs_total_cycles = rest.trim().parse().ok();
            } else if let Some(rest) = line.strip_prefix("drm-cycles-bcs:") {
                cur.bcs_cycles = rest.trim().parse().ok();
            } else if let Some(rest) = line.strip_prefix("drm-total-cycles-bcs:") {
                cur.bcs_total_cycles = rest.trim().parse().ok();
            }
        }
        if cur.vram_total_bytes.is_none()
            && cur.vram_resident_bytes.is_none()
            && cur.gtt_resident_bytes.is_none()
            && cur.system_resident_bytes.is_none()
            && (cur.ccs_cycles.is_none() || cur.ccs_total_cycles.is_none())
            && (cur.bcs_cycles.is_none() || cur.bcs_total_cycles.is_none())
        {
            continue;
        }
        if client_id.is_empty() {
            merge_fdinfo(&mut anon, &cur, false);
        } else {
            merge_fdinfo(clients.entry(client_id).or_default(), &cur, true);
        }
    }

    for c in clients.into_values().chain(std::iter::once(anon)) {
        merge_fdinfo(&mut out, &c, false);
    }
    out
}

fn read_sysfs_line(path: &Path) -> Option<String> {
    let text = fs::read_to_string(path).ok()?;
    Some(text.lines().next()?.trim().to_owned())
}

pub(crate) fn probe_drm_card_sysfs(drm_dir: &Path, ht: &mut HostTelemetry) {
    if drm_dir.as_os_str().is_empty() {
        return;
    }
    let Ok(entries) = fs::read_dir(drm_dir) else {
        return;
    };
    let mut cards: Vec<(u32, std::path::PathBuf)> = entries
        .flatten()
        .filter_map(|e| {
            let name = e.file_name().to_string_lossy().into_owned();
            let card_num = name.strip_prefix("card")?.parse::<u32>().ok()?;
            Some((card_num, e.path()))
        })
        .collect();
    cards.sort_unstable_by_key(|(num, _)| *num);

    for (_, card_path) in cards {
        let freq_dir = card_path.join("device/tile0/gt0/freq0");
        if !freq_dir.exists() {
            continue;
        }
        if let Some(mhz) =
            read_sysfs_line(&freq_dir.join("act_freq")).and_then(|s| s.parse::<u64>().ok())
        {
            ht.gpu_clock_mhz = Some(mhz);
        }
        if let Some(st) =
            read_sysfs_line(&freq_dir.join("throttle/status")).and_then(|s| s.parse::<u64>().ok())
        {
            ht.gpu_throttled = Some(u64::from(st != 0));
        }
        if ht.gpu_clock_mhz.is_some() || ht.gpu_throttled.is_some() {
            return;
        }
    }
}

pub(crate) fn probe_xe_energy_joules(hwmon_dir: &Path) -> Option<f64> {
    let entries = fs::read_dir(hwmon_dir).ok()?;
    let mut fallback = None;
    for entry in entries.flatten() {
        let dir = entry.path();
        if read_sysfs_line(&dir.join("name")).as_deref() != Some("xe") {
            continue;
        }
        let Ok(files) = fs::read_dir(&dir) else {
            continue;
        };
        for f in files.flatten() {
            let fname = f.file_name().to_string_lossy().into_owned();
            let Some(stem) = fname
                .strip_suffix("_input")
                .filter(|s| s.starts_with("energy"))
            else {
                continue;
            };
            let label = read_sysfs_line(&dir.join(format!("{stem}_label")));
            let Some(uj) = read_sysfs_line(&f.path()).and_then(|s| s.parse::<u64>().ok()) else {
                continue;
            };
            let j = (uj as f64) * 1e-6;
            if label.as_deref() == Some("pkg") {
                return Some(j);
            }
            if fallback.is_none() {
                fallback = Some(j);
            }
        }
    }
    fallback
}

pub(crate) fn probe_hwmon_sysfs(hwmon_dir: &Path, ht: &mut HostTelemetry) {
    let Ok(entries) = fs::read_dir(hwmon_dir) else {
        return;
    };
    let mut found_k10 = false;
    let mut found_pkg_energy = false;
    for entry in entries.flatten() {
        let dir = entry.path();
        let Some(name) = read_sysfs_line(&dir.join("name")) else {
            continue;
        };
        if name == "xe" {
            probe_xe_hwmon(&dir, ht, &mut found_pkg_energy);
        } else if name == "k10temp" || (name == "coretemp" && !found_k10) {
            if let Some(c) = probe_cpu_hwmon(&dir, name == "k10temp") {
                ht.cpu_temp_c = Some(c);
                if name == "k10temp" {
                    found_k10 = true;
                }
            }
        }
    }
}

fn probe_xe_hwmon(dir: &Path, ht: &mut HostTelemetry, found_pkg_energy: &mut bool) {
    let Ok(files) = fs::read_dir(dir) else {
        return;
    };
    for f in files.flatten() {
        let fname = f.file_name().to_string_lossy().into_owned();
        if let Some(stem) = fname
            .strip_suffix("_input")
            .filter(|s| s.starts_with("temp"))
        {
            let Some(label) = read_sysfs_line(&dir.join(format!("{stem}_label"))) else {
                continue;
            };
            let Some(mc) = read_sysfs_line(&f.path()).and_then(|s| s.parse::<i64>().ok()) else {
                continue;
            };
            let deg_c = (mc as f64) * 1e-3;
            if label == "pkg" {
                ht.gpu_temp_pkg_c = Some(deg_c);
            } else if label == "vram" {
                ht.gpu_temp_vram_c = Some(deg_c);
            }
        } else if let Some(stem) = fname
            .strip_suffix("_input")
            .filter(|s| s.starts_with("energy"))
        {
            let label = read_sysfs_line(&dir.join(format!("{stem}_label")));
            let Some(uj) = read_sysfs_line(&f.path()).and_then(|s| s.parse::<u64>().ok()) else {
                continue;
            };
            let is_pkg = label.as_deref() == Some("pkg");
            if is_pkg || (!*found_pkg_energy && ht.gpu_energy_joules_total.is_none()) {
                ht.gpu_energy_joules_total = Some((uj as f64) * 1e-6);
                if is_pkg {
                    *found_pkg_energy = true;
                }
            }
        }
    }
}

fn probe_cpu_hwmon(dir: &Path, is_k10: bool) -> Option<f64> {
    let files = fs::read_dir(dir).ok()?;
    let mut preferred = None;
    let mut fallback = None;
    let preferred_label = if is_k10 { "Tctl" } else { "Package id 0" };
    for f in files.flatten() {
        let fname = f.file_name().to_string_lossy().into_owned();
        let Some(stem) = fname
            .strip_suffix("_input")
            .filter(|s| s.starts_with("temp"))
        else {
            continue;
        };
        let label = read_sysfs_line(&dir.join(format!("{stem}_label")));
        let Some(mc) = read_sysfs_line(&f.path()).and_then(|s| s.parse::<i64>().ok()) else {
            continue;
        };
        let deg_c = (mc as f64) * 1e-3;
        if label.as_deref() == Some(preferred_label) {
            preferred = Some(deg_c);
        } else if stem == "temp1" && fallback.is_none() {
            fallback = Some(deg_c);
        }
    }
    preferred.or(fallback)
}
