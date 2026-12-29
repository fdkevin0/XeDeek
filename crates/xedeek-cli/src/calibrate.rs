//! Hardware VRAM no-eviction probe (invoked via `xedeek doctor --tune`) using pure Safe Rust + `xedeek-gpu`.
//!
//! Steps Level Zero `DeviceBuffer` allocations and measures
//! `ImmediateList::copy_d2d` bandwidth alongside Linux `/proc/self/fdinfo`
//! `drm-resident-gtt` counters to pinpoint the onset of Intel `xe` TTM eviction,
//! persisting the calibrated cap into [`xedeek_sys::CalibrationStore`] at `$XDG_STATE_HOME/xedeek/calibration.json`.

#![forbid(unsafe_code)]

use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use anyhow::{Context, Result};
use xedeek_gpu::{DeviceBuffer, ImmediateList, L0Context, L0Runtime};
use xedeek_runtime::telemetry::probe_drm_fdinfo;

/// 1 MiB in bytes (`1024 * 1024`).
pub const VRAM_MIB: usize = 1024 * 1024;
/// Minimum reserved VRAM below total global VRAM (`384 MiB`).
pub const CALIBRATED_MIN_VRAM_RESERVE_MIB: usize = 384;
/// Runtime command-list / shader safety cushion subtracted from `peak_no_evict_mb` (`256 MiB`).
pub const CALIBRATION_SAFETY_CUSHION_MIB: usize = 256;
/// Coarse allocation step in MiB.
pub const COARSE_STEP_MIB: usize = 256;
/// Fine refinement step in MiB.
pub const FINE_STEP_MIB: usize = 64;
/// Benchmark buffer size in MiB.
pub const BENCH_MIB: usize = 256;
/// GTT resident delta threshold indicating TTM eviction (`128 MiB`).
pub const GTT_EVICT_THRESHOLD_BYTES: u64 = 128 * 1024 * 1024;
/// D2D bandwidth drop ratio threshold relative to empty-GPU baseline (`0.85`).
pub const BW_DROP_THRESHOLD_RATIO: f64 = 0.85;

/// Full telemetry result produced by [`calibrate_vram_limit`].
#[derive(Debug, Clone, Default, PartialEq)]
pub struct VramCalibrationResult {
    /// GPU device name reported by Level Zero.
    pub device: String,
    /// Detected GPU driver fingerprint (e.g. `l0-xe-7.0.0-44-generic`).
    pub driver: String,
    /// Total device VRAM in MiB (`0` if unavailable).
    pub global_mb: usize,
    /// Empty-GPU baseline D2D copy bandwidth in GB/s.
    pub baseline_gbps: f64,
    /// Last D2D copy bandwidth before eviction onset in GB/s.
    pub last_good_gbps: f64,
    /// Peak VRAM allocation without detected host eviction, in MiB.
    pub peak_no_evict_mb: usize,
    /// Recommended safe VRAM cap after applying cushion and driver reserve, in MiB.
    pub safe_cap_mb: usize,
    /// Baseline `drm-resident-gtt` in MiB.
    pub baseline_gtt_mb: usize,
    /// Peak `drm-resident-gtt` observed before eviction, in MiB.
    pub peak_gtt_mb: usize,
    /// Reason the probe ladder stopped.
    pub stop_reason: String,
}

/// Computes `safe_cap_mb` from `peak_no_evict_mb` and `global_mb`.
#[must_use]
pub const fn compute_calibrated_safe_cap_mb(peak_no_evict_mb: usize, global_mb: usize) -> usize {
    let with_cushion = peak_no_evict_mb.saturating_sub(CALIBRATION_SAFETY_CUSHION_MIB);
    if global_mb == 0 {
        return with_cushion;
    }
    let max_safe = global_mb.saturating_sub(CALIBRATED_MIN_VRAM_RESERVE_MIB);
    if with_cushion < max_safe {
        with_cushion
    } else {
        max_safe
    }
}

/// Reads total Linux DRM `drm-resident-gtt` bytes across `fdinfo_dir` (e.g. `/proc/self/fdinfo`),
/// deduplicating by `drm-client-id` so duplicated FDs are never double-counted.
#[must_use]
pub fn read_drm_resident_gtt_bytes_from(fdinfo_dir: &Path) -> u64 {
    probe_drm_fdinfo(fdinfo_dir).gtt_resident_bytes.unwrap_or(0)
}

/// Evaluates whether a ladder probe step crossed the eviction knee.
#[must_use]
pub fn detect_eviction_knee(
    baseline_gbps: f64,
    step_gbps: f64,
    baseline_gtt_bytes: u64,
    current_gtt_bytes: u64,
) -> Option<&'static str> {
    if baseline_gbps > 0.0 && step_gbps < BW_DROP_THRESHOLD_RATIO * baseline_gbps {
        return Some("d2d_bandwidth_drop");
    }
    if current_gtt_bytes.saturating_sub(baseline_gtt_bytes) >= GTT_EVICT_THRESHOLD_BYTES {
        return Some("drm_resident_gtt_jump");
    }
    None
}

fn read_u64_sysfs(path: &Path) -> Option<u64> {
    let text = fs::read_to_string(path).ok()?;
    let tok = text.trim();
    match tok.strip_prefix("0x").or_else(|| tok.strip_prefix("0X")) {
        Some(hex) => u64::from_str_radix(hex, 16).ok(),
        None => tok.parse().ok(),
    }
}

fn find_drm_device_dir(drm_dir: &Path, vendor_id: u32, device_id: u32) -> Option<PathBuf> {
    let mut fallback = None;
    for entry in fs::read_dir(drm_dir).ok()?.flatten() {
        let name = entry.file_name();
        let Some(s) = name
            .to_string_lossy()
            .strip_prefix("card")
            .map(str::to_owned)
        else {
            continue;
        };
        let dev_dir = entry.path().join("device");
        if s.is_empty() || !s.bytes().all(|b| b.is_ascii_digit()) || !dev_dir.is_dir() {
            continue;
        }
        let v_ok = read_u64_sysfs(&dev_dir.join("vendor")) == Some(u64::from(vendor_id));
        let d_ok = read_u64_sysfs(&dev_dir.join("device")) == Some(u64::from(device_id));
        if vendor_id != 0 && v_ok && (device_id == 0 || d_ok) {
            return Some(dev_dir);
        }
        if fallback.is_none() && dev_dir.join("driver").exists() {
            fallback = Some(dev_dir);
        }
    }
    fallback
}

/// Discovers total GPU VRAM (bytes) and driver fingerprint from Linux sysfs + kernel osrelease.
#[must_use]
pub fn probe_sysfs_vram_and_driver(
    drm_dir: &Path,
    osrelease_path: &Path,
    vendor_id: u32,
    device_id: u32,
    max_mem_alloc_size: u64,
) -> (u64, String) {
    let dev_dir = find_drm_device_dir(drm_dir, vendor_id, device_id);
    let global_bytes = dev_dir
        .as_deref()
        .and_then(|d| {
            read_u64_sysfs(&d.join("mem_info_vram_total")).or_else(|| {
                fs::metadata(d.join("resource2"))
                    .ok()
                    .map(|m| m.len())
                    .filter(|&len| len >= max_mem_alloc_size.max((256 * VRAM_MIB) as u64))
            })
        })
        .unwrap_or(max_mem_alloc_size);

    let drv_name = dev_dir
        .as_deref()
        .and_then(|d| fs::read_link(d.join("driver")).ok())
        .and_then(|p| p.file_name().map(|s| s.to_string_lossy().into_owned()))
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "xe".to_owned());

    let driver = match fs::read_to_string(osrelease_path)
        .ok()
        .map(|s| s.trim().to_owned())
    {
        Some(rel) if !rel.is_empty() => format!("l0-{drv_name}-{rel}"),
        _ => format!("l0-{drv_name}"),
    };
    (global_bytes, driver)
}

fn measure_d2d_gbps(
    list: &mut ImmediateList,
    dst: &mut DeviceBuffer,
    src: &DeviceBuffer,
    bytes: usize,
) -> Result<f64> {
    let iters = if bytes < BENCH_MIB * VRAM_MIB { 4 } else { 2 };
    list.copy_d2d(dst, src, bytes, None, &[])?;
    list.synchronize()?;
    let t0 = Instant::now();
    for _ in 0..iters {
        list.copy_d2d(dst, src, bytes, None, &[])?;
    }
    list.synchronize()?;
    let secs = t0.elapsed().as_secs_f64();
    Ok(if secs <= 0.0 {
        0.0
    } else {
        (2.0 * (bytes as f64) * f64::from(iters)) / (secs * 1e9)
    })
}

fn try_alloc_chunk(
    ctx: &L0Context,
    runtime: &mut L0Runtime,
    chunk_mb: usize,
) -> Option<DeviceBuffer> {
    let mut buf = DeviceBuffer::alloc_aligned(ctx, chunk_mb * VRAM_MIB).ok()?;
    let list = runtime.compute().ok()?;
    list.fill_zero(&mut buf, None, &[]).ok()?;
    list.synchronize().ok()?;
    Some(buf)
}

/// Runs the empirical VRAM no-eviction ladder probe on the local Level Zero GPU.
pub fn calibrate_vram_limit() -> Result<VramCalibrationResult> {
    let ctx = L0Context::new().context("failed to initialize Level Zero GPU context")?;
    let mut runtime = L0Runtime::new(ctx.clone());
    let info = ctx.device_info().clone();
    let (global_bytes, driver) = probe_sysfs_vram_and_driver(
        Path::new("/sys/class/drm"),
        Path::new("/proc/sys/kernel/osrelease"),
        info.vendor_id,
        info.device_id,
        info.max_mem_alloc_size,
    );
    let global_mb = (global_bytes / VRAM_MIB as u64) as usize;
    let max_probe_mb = global_mb.saturating_sub(COARSE_STEP_MIB);

    let mut res = VramCalibrationResult {
        device: info.name,
        driver,
        global_mb,
        ..Default::default()
    };

    let Some(mut scratch) = try_alloc_chunk(&ctx, &mut runtime, BENCH_MIB) else {
        res.stop_reason = "baseline_alloc_failed".into();
        return Ok(res);
    };
    let Some(first_chunk) = try_alloc_chunk(&ctx, &mut runtime, BENCH_MIB) else {
        res.stop_reason = "baseline_alloc_failed".into();
        return Ok(res);
    };

    let mut allocs = Vec::new();
    let mut allocated_mb = 2 * BENCH_MIB;
    let fdinfo_dir = Path::new("/proc/self/fdinfo");
    let baseline_gtt_bytes = read_drm_resident_gtt_bytes_from(fdinfo_dir);
    res.baseline_gtt_mb = (baseline_gtt_bytes / VRAM_MIB as u64) as usize;
    res.peak_gtt_mb = res.baseline_gtt_mb;

    // Warm up GPU clocks before measuring empty-GPU baseline D2D bandwidth.
    {
        let list = runtime.compute()?;
        for _ in 0..4 {
            list.copy_d2d(&mut scratch, &first_chunk, BENCH_MIB * VRAM_MIB, None, &[])?;
        }
        list.synchronize()?;
        res.baseline_gbps =
            measure_d2d_gbps(list, &mut scratch, &first_chunk, BENCH_MIB * VRAM_MIB)?;
    }
    res.last_good_gbps = res.baseline_gbps;
    res.peak_no_evict_mb = allocated_mb;

    for step_mb in [COARSE_STEP_MIB, FINE_STEP_MIB] {
        while allocated_mb + step_mb <= max_probe_mb {
            let Some(buf) = try_alloc_chunk(&ctx, &mut runtime, step_mb) else {
                if res.stop_reason.is_empty() {
                    res.stop_reason = "alloc_failed".into();
                }
                break;
            };
            allocated_mb += step_mb;
            let list = runtime.compute()?;
            let bw_first =
                measure_d2d_gbps(list, &mut scratch, &first_chunk, BENCH_MIB * VRAM_MIB)?;
            let bw_latest = measure_d2d_gbps(list, &mut scratch, &buf, step_mb * VRAM_MIB)?;
            let step_gbps = bw_first.min(bw_latest);
            let gtt_bytes = read_drm_resident_gtt_bytes_from(fdinfo_dir);

            if let Some(reason) =
                detect_eviction_knee(res.baseline_gbps, step_gbps, baseline_gtt_bytes, gtt_bytes)
            {
                reason.clone_into(&mut res.stop_reason);
                drop(buf);
                let _ = runtime.compute().and_then(|l| l.synchronize());
                allocated_mb -= step_mb;
                break;
            }
            res.peak_no_evict_mb = allocated_mb;
            res.last_good_gbps = step_gbps;
            res.peak_gtt_mb = res.peak_gtt_mb.max((gtt_bytes / VRAM_MIB as u64) as usize);
            allocs.push(buf);
        }
    }

    drop((allocs, first_chunk, scratch));
    let _ = runtime.enter_idle();
    if res.stop_reason.is_empty() {
        res.stop_reason = "reached_probe_ceiling".into();
    }
    res.safe_cap_mb = compute_calibrated_safe_cap_mb(res.peak_no_evict_mb, res.global_mb);
    Ok(res)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn deduplicates_fdinfo_gtt_by_drm_client_id() {
        let dir = tempfile::tempdir().expect("create tempdir");
        fs::write(
            dir.path().join("3"),
            "pos:\t0\ndrm-client-id:\t42\ndrm-resident-gtt:\t64 MiB\n",
        )
        .unwrap();
        fs::write(
            dir.path().join("4"),
            "pos:\t0\ndrm-client-id:\t42\ndrm-resident-gtt:\t96 MiB\n",
        )
        .unwrap();
        fs::write(
            dir.path().join("5"),
            "pos:\t0\ndrm-client-id:\t77\ndrm-resident-gtt:\t32 MiB\n",
        )
        .unwrap();
        fs::write(dir.path().join("6"), "pos:\t0\ndrm-resident-gtt:\t16 MiB\n").unwrap();
        assert_eq!(
            read_drm_resident_gtt_bytes_from(dir.path()),
            (96 + 32 + 16) * 1024 * 1024
        );
    }

    #[test]
    fn detects_bandwidth_drop_and_gtt_jump_knees() {
        assert_eq!(detect_eviction_knee(450.0, 410.0, 100, 100), None);
        assert_eq!(
            detect_eviction_knee(450.0, 380.0, 100, 100),
            Some("d2d_bandwidth_drop")
        );
        assert_eq!(
            detect_eviction_knee(450.0, 440.0, 64 * 1024 * 1024, 192 * 1024 * 1024),
            Some("drm_resident_gtt_jump")
        );
        assert_eq!(compute_calibrated_safe_cap_mb(16000, 16256), 15744);
        assert_eq!(compute_calibrated_safe_cap_mb(16200, 16256), 15872);
    }
}
