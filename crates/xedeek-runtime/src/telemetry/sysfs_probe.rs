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

fn combine_opt(dst: &mut Option<u64>, src: Option<u64>, f: fn(u64, u64) -> u64) {
    if let Some(v) = src {
        *dst = Some(dst.map_or(v, |cur| f(cur, v)));
    }
}

fn merge_fdinfo(dst: &mut DrmFdinfoSnapshot, src: &DrmFdinfoSnapshot, max_sizes: bool) {
    let f: fn(u64, u64) -> u64 = if max_sizes {
        u64::max
    } else {
        u64::saturating_add
    };
    combine_opt(&mut dst.vram_total_bytes, src.vram_total_bytes, f);
    combine_opt(&mut dst.vram_resident_bytes, src.vram_resident_bytes, f);
    combine_opt(&mut dst.gtt_resident_bytes, src.gtt_resident_bytes, f);
    combine_opt(&mut dst.system_resident_bytes, src.system_resident_bytes, f);
    if let (Some(c), Some(t)) = (src.ccs_cycles, src.ccs_total_cycles) {
        combine_opt(&mut dst.ccs_cycles, Some(c), f);
        combine_opt(&mut dst.ccs_total_cycles, Some(t), u64::max);
    }
    if let (Some(c), Some(t)) = (src.bcs_cycles, src.bcs_total_cycles) {
        combine_opt(&mut dst.bcs_cycles, Some(c), f);
        combine_opt(&mut dst.bcs_total_cycles, Some(t), u64::max);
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
        let mut client_id = "";
        let mut cur = DrmFdinfoSnapshot::default();
        for line in text.lines() {
            let Some((key, rest)) = line.split_once(':') else {
                continue;
            };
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
        let has_data = cur.vram_total_bytes.is_some()
            || cur.vram_resident_bytes.is_some()
            || cur.gtt_resident_bytes.is_some()
            || cur.system_resident_bytes.is_some()
            || (cur.ccs_cycles.is_some() && cur.ccs_total_cycles.is_some())
            || (cur.bcs_cycles.is_some() && cur.bcs_total_cycles.is_some());
        if !has_data {
            continue;
        }
        if client_id.is_empty() {
            merge_fdinfo(&mut anon, &cur, false);
        } else {
            merge_fdinfo(clients.entry(client_id.to_owned()).or_default(), &cur, true);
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

fn read_sysfs_parse<T: std::str::FromStr>(path: &Path) -> Option<T> {
    read_sysfs_line(path)?.parse().ok()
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
            Some((name.strip_prefix("card")?.parse::<u32>().ok()?, e.path()))
        })
        .collect();
    cards.sort_unstable_by_key(|(num, _)| *num);

    for (_, card_path) in cards {
        let freq_dir = card_path.join("device/tile0/gt0/freq0");
        if !freq_dir.exists() {
            continue;
        }
        ht.gpu_clock_mhz = read_sysfs_parse(&freq_dir.join("act_freq")).or(ht.gpu_clock_mhz);
        ht.gpu_throttled = read_sysfs_parse::<u64>(&freq_dir.join("throttle/status"))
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
            let val = read_sysfs_line(&f.path())?;
            let label = read_sysfs_line(&dir.join(format!("{stem}_label")));
            Some((stem, label, val))
        })
        .collect()
}

pub(crate) fn probe_xe_energy_joules(hwmon_dir: &Path) -> Option<f64> {
    let mut fallback = None;
    for entry in fs::read_dir(hwmon_dir).ok()?.flatten() {
        let dir = entry.path();
        if read_sysfs_line(&dir.join("name")).as_deref() != Some("xe") {
            continue;
        }
        for (_, label, raw) in scan_hwmon_inputs(&dir, "energy") {
            let Ok(uj) = raw.parse::<u64>() else { continue };
            let j = (uj as f64) * 1e-6;
            if label.as_deref() == Some("pkg") {
                return Some(j);
            }
            fallback.get_or_insert(j);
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
        match read_sysfs_line(&dir.join("name")).as_deref() {
            Some("xe") => probe_xe_hwmon(&dir, ht, &mut found_pkg_energy),
            Some("k10temp") => {
                if let Some(c) = probe_cpu_hwmon(&dir, "Tctl") {
                    ht.cpu_temp_c = Some(c);
                    found_k10 = true;
                }
            }
            Some("coretemp") if !found_k10 => {
                if let Some(c) = probe_cpu_hwmon(&dir, "Package id 0") {
                    ht.cpu_temp_c = Some(c);
                }
            }
            _ => {}
        }
    }
}

fn probe_xe_hwmon(dir: &Path, ht: &mut HostTelemetry, found_pkg_energy: &mut bool) {
    for (_, label, raw) in scan_hwmon_inputs(dir, "temp") {
        let Ok(mc) = raw.parse::<i64>() else { continue };
        match label.as_deref() {
            Some("pkg") => ht.gpu_temp_pkg_c = Some((mc as f64) * 1e-3),
            Some("vram") => ht.gpu_temp_vram_c = Some((mc as f64) * 1e-3),
            _ => {}
        }
    }
    for (_, label, raw) in scan_hwmon_inputs(dir, "energy") {
        let Ok(uj) = raw.parse::<u64>() else { continue };
        let is_pkg = label.as_deref() == Some("pkg");
        if is_pkg || (!*found_pkg_energy && ht.gpu_energy_joules_total.is_none()) {
            ht.gpu_energy_joules_total = Some((uj as f64) * 1e-6);
            *found_pkg_energy |= is_pkg;
        }
    }
}

fn probe_cpu_hwmon(dir: &Path, preferred_label: &str) -> Option<f64> {
    let mut preferred = None;
    let mut fallback = None;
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
