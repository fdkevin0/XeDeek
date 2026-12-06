//! Safe Cold-L2 GPU hardware probe for `xedeek doctor` (`xedeek-l0`).
//!
//! Measures:
//! - 256 MiB device-to-device GDDR6/VRAM copy bandwidth (`d2d_copy_gb_s`)
//! - 64 MiB PCIe host-to-device & device-to-host bandwidth (`pcie_h2d_gb_s`, `pcie_d2h_gb_s`)
//! - Hardware compute-kernel launch floor (`empty_launch_us`)
//! - 10 representative Cold-L2 (`>= 48 MiB`) LLM decode operators using `TimestampEventPool`
//!
//! Enforces `#![forbid(unsafe_code)]`.

#![forbid(unsafe_code)]

use std::time::Instant;

use serde::{Deserialize, Serialize};

use crate::attn_ops::{AttnGateType, AttnKernels};
use crate::catalog::{ComputeSink, KernelCatalog};
use crate::cmdlist::{measure_d2d_copy_bandwidth_gb_s, ImmediateList, L0Runtime};
use crate::context::L0Context;
use crate::error::L0Result;
use crate::event::{ticks_delta, ticks_to_ns, Event, TimestampEventPool};
use crate::gdn_ops::GdnKernels;
use crate::hot_kernels::HotKernel;
use crate::memory::DeviceBuffer;
use crate::misc_ops::MiscKernels;
use crate::module::{GroupCount, GroupSize, LaunchArgs};
use crate::moe_ops::MoeKernels;
use crate::unit::{resolve_kernels_path_for_arch, KernelUnit};
use crate::w4a16_ops::W4a16Kernels;

/// Cold-L2 rotation pool target (`48 MiB`, `>= 3x` Arc A770's 16 MiB L2 cache).
pub const COLD_L2_TARGET_BYTES: usize = 48 * 1024 * 1024;
/// Device-to-device roofline copy size (`256 MiB`).
pub const D2D_PROBE_BYTES: usize = 256 * 1024 * 1024;
/// PCIe H2D/D2H roofline copy size (`64 MiB`).
pub const PCIE_PROBE_BYTES: usize = 64 * 1024 * 1024;

const ALIGN: usize = 4096;
const DEFAULT_WARMUP: usize = 6;
const DEFAULT_ITERS: usize = 24;

/// Physical bottleneck regime of a probed GPU operator (re-exported from [`xedeek_core::OpRegime`]).
pub use xedeek_core::OpRegime as GpuOpRegime;

/// Default maximum absolute difference threshold for GPU FP16 differential correctness checks.
pub const GPU_DIFF_MAX_ABS_TOL: f32 = 2e-3;
/// Default minimum cosine similarity threshold for GPU differential correctness checks.
pub const GPU_DIFF_MIN_COS_SIM: f32 = 0.9999;
/// Quiet IEEE-754 binary16 NaN bit pattern used for Canary output buffer poisoning.
pub const F16_CANARY_NAN: u16 = 0x7E00;

/// Correctness verification outcome for a probed GPU operator (NaN canary + differential oracle).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct OpCorrectnessResult {
    /// Whether all correctness gates (`nan_count == 0`, diff/cosine or exact index) passed.
    pub passed: bool,
    /// Number of `NaN` or non-finite elements remaining in the canary-poisoned output buffer.
    pub nan_count: usize,
    /// Maximum absolute element-wise difference vs. the reference oracle (`0.0` for exact-index ops).
    pub max_abs_diff: f32,
    /// Cosine similarity vs. the reference oracle (`1.0` for exact-index match).
    pub cos_sim: f32,
    /// Optional diagnostic note describing the oracle comparison or failure reason.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

/// Measured Cold-L2 GPU operator probe result.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GpuOpProbeSample {
    /// Operator category (`"residual_sampling"`, `"attention"`, `"ssm_gdn"`, `"moe"`, `"dense_gemv"`).
    pub category: String,
    /// Operator name (e.g. `"dhc_down"`, `"moe_w3_gu"`).
    pub name: String,
    /// Physical bottleneck regime for Speed-of-Light classification.
    pub regime: GpuOpRegime,
    /// Effective VRAM bytes transferred per launch.
    pub bytes_per_launch: u64,
    /// Number of Cold-L2 rotation slots allocated.
    pub num_slots: usize,
    /// Total Cold-L2 rotation buffer pool size in MiB.
    pub pool_mib: f64,
    /// Median hardware GPU kernel duration in microseconds.
    pub median_us: f64,
    /// Minimum hardware GPU kernel duration in microseconds.
    pub min_us: f64,
    /// 90th-percentile hardware GPU kernel duration in microseconds.
    pub p90_us: f64,
    /// Achieved effective VRAM bandwidth in GB/s.
    pub achieved_gb_s: f64,
    /// Achieved bandwidth as a percentage of measured D2D copy bandwidth.
    pub pct_of_d2d_bw: f64,
    /// Optional NaN-canary + differential oracle correctness verification result.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub correctness: Option<OpCorrectnessResult>,
}

/// Complete GPU hardware roofline and Cold-L2 operator diagnostic report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct GpuDoctorReport {
    /// GPU device name reported by Level Zero.
    pub device_name: String,
    /// PCI vendor ID (`0x8086` for Intel).
    pub vendor_id: u32,
    /// PCI device ID (e.g. `0x56a0` for Arc A770).
    pub device_id: u32,
    /// Total execution units reported by Level Zero.
    pub total_eus: u32,
    /// Core clock rate in MHz.
    pub core_clock_mhz: u32,
    /// Device hardware timer resolution.
    pub timer_resolution: u64,
    /// Whether a dedicated Blitter/Copy-Engine (BCS) queue group is available.
    pub has_dedicated_bcs: bool,
    /// Measured 256 MiB D2D copy total R+W bandwidth in GB/s.
    pub d2d_copy_gb_s: f64,
    /// Measured 64 MiB PCIe host-to-device bandwidth in GB/s.
    pub pcie_h2d_gb_s: f64,
    /// Measured 64 MiB PCIe device-to-host bandwidth in GB/s.
    pub pcie_d2h_gb_s: f64,
    /// Measured compute-kernel empty-launch latency floor in microseconds.
    pub empty_launch_us: f64,
    /// Measured Cold-L2 LLM decode operators.
    pub ops: Vec<GpuOpProbeSample>,
}

/// Runs the full GPU doctor probe, loading the kernel catalog matching the detected GPU arch.
pub fn run_gpu_doctor_probe(ctx: &L0Context, rt: &mut L0Runtime) -> L0Result<GpuDoctorReport> {
    let kernels_path = resolve_kernels_path_for_arch(ctx.device_info().expected_device_arch());
    let cat = if kernels_path.is_file() {
        KernelCatalog::load_from_pack(ctx, &kernels_path)?
    } else {
        KernelCatalog::load_from_dir(ctx, &kernels_path)?
    };
    run_gpu_doctor_probe_with_catalog(ctx, rt, &cat)
}

/// Runs the full GPU doctor probe using an already-loaded [`KernelCatalog`].
pub fn run_gpu_doctor_probe_with_catalog(
    ctx: &L0Context,
    rt: &mut L0Runtime,
    cat: &KernelCatalog,
) -> L0Result<GpuDoctorReport> {
    let info = ctx.device_info().clone();
    let ordinals = ctx.queue_ordinals();
    let ts_pool = TimestampEventPool::new(ctx, (DEFAULT_ITERS * 2) as u32)?;

    let d2d = measure_d2d_copy_bandwidth_gb_s(ctx, D2D_PROBE_BYTES, 12)?;
    let d2d_copy_gb_s = d2d.gpu_ts_total_rw_gb_s;
    let (pcie_h2d_gb_s, pcie_d2h_gb_s) = measure_pcie_bw(rt, PCIE_PROBE_BYTES, 8)?;
    let empty_launch_us =
        measure_empty_launch_us(rt, cat, &ts_pool, DEFAULT_WARMUP, DEFAULT_ITERS)?;

    let ops = vec![
        probe_dhc_down(rt, cat, &ts_pool, d2d_copy_gb_s)?,
        probe_dhc_up(rt, cat, &ts_pool, d2d_copy_gb_s)?,
        probe_qsa_gqa_decode_256_pos512(rt, cat, &ts_pool, d2d_copy_gb_s)?,
        probe_gdn_qkv_z(rt, cat, &ts_pool, d2d_copy_gb_s)?,
        probe_gdn_recurrent_m1(rt, cat, &ts_pool, d2d_copy_gb_s)?,
        probe_moe_w3_gu(rt, cat, &ts_pool, d2d_copy_gb_s)?,
        probe_moe_w4_dn(rt, cat, &ts_pool, d2d_copy_gb_s)?,
        probe_moe_router(rt, cat, &ts_pool, d2d_copy_gb_s)?,
        probe_shared_expert(rt, cat, &ts_pool, d2d_copy_gb_s)?,
        probe_lm_head_argmax(rt, cat, &ts_pool, d2d_copy_gb_s)?,
    ];

    rt.enter_idle()?;

    Ok(GpuDoctorReport {
        device_name: info.name,
        vendor_id: info.vendor_id,
        device_id: info.device_id,
        total_eus: info.total_eus,
        core_clock_mhz: info.core_clock_mhz,
        timer_resolution: info.timer_resolution,
        has_dedicated_bcs: ordinals.has_dedicated_bcs,
        d2d_copy_gb_s,
        pcie_h2d_gb_s,
        pcie_d2h_gb_s,
        empty_launch_us,
        ops,
    })
}

#[inline]
const fn align_up(n: usize, align: usize) -> usize {
    (n + align - 1) & !(align - 1)
}

#[inline]
fn cold_slots_for(slot_bytes: usize, max_slots: usize) -> usize {
    COLD_L2_TARGET_BYTES
        .div_ceil(slot_bytes.max(1))
        .clamp(2, max_slots.max(2))
}

fn percentile_stats(samples: &mut [f64]) -> (f64, f64, f64) {
    samples.sort_unstable_by(f64::total_cmp);
    let n = samples.len();
    let median = samples[n / 2];
    let min = samples[0];
    let p90 = samples[(n * 9 / 10).min(n - 1)];
    (median, min, p90)
}

fn alloc_zeroed(rt: &mut L0Runtime, bytes: usize) -> L0Result<DeviceBuffer> {
    let mut buf = rt.alloc_device_aligned(bytes.max(64))?;
    let list = rt.compute()?;
    list.fill_zero(&mut buf, None, &[])?;
    list.synchronize()?;
    Ok(buf)
}

fn upload_i32_slice(rt: &mut L0Runtime, vals: &[i32]) -> L0Result<DeviceBuffer> {
    let byte_len = vals.len() * 4;
    let mut pinned = rt.alloc_pinned_aligned(byte_len.max(64))?;
    let dst = pinned.as_bytes_mut();
    for (i, &v) in vals.iter().enumerate() {
        dst[i * 4..(i + 1) * 4].copy_from_slice(&v.to_le_bytes());
    }
    let mut dev = rt.alloc_device_aligned(byte_len.max(64))?;
    let list = rt.compute()?;
    list.copy_h2d(&mut dev, &pinned, byte_len, None, &[])?;
    list.synchronize()?;
    Ok(dev)
}

fn measure_pcie_bw(rt: &mut L0Runtime, copy_bytes: usize, iters: usize) -> L0Result<(f64, f64)> {
    let iters = iters.max(1);
    let mut host = rt.alloc_pinned_aligned(copy_bytes)?;
    host.as_bytes_mut().fill(0);
    let mut dev = alloc_zeroed(rt, copy_bytes)?;

    let list = rt.copy()?;
    for _ in 0..3 {
        list.copy_h2d(&mut dev, &host, copy_bytes, None, &[])?;
    }
    list.synchronize()?;

    let mut h2d_us = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        list.copy_h2d(&mut dev, &host, copy_bytes, None, &[])?;
        list.synchronize()?;
        h2d_us.push(t0.elapsed().as_secs_f64() * 1_000_000.0);
    }
    let (h2d_med, _, _) = percentile_stats(&mut h2d_us);

    for _ in 0..3 {
        list.copy_d2h(&mut host, &dev, copy_bytes, None, &[])?;
    }
    list.synchronize()?;

    let mut d2h_us = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t0 = Instant::now();
        list.copy_d2h(&mut host, &dev, copy_bytes, None, &[])?;
        list.synchronize()?;
        d2h_us.push(t0.elapsed().as_secs_f64() * 1_000_000.0);
    }
    let (d2h_med, _, _) = percentile_stats(&mut d2h_us);

    let h2d_gb_s = if h2d_med > 0.0 {
        (copy_bytes as f64) / (h2d_med * 1_000.0)
    } else {
        0.0
    };
    let d2h_gb_s = if d2h_med > 0.0 {
        (copy_bytes as f64) / (d2h_med * 1_000.0)
    } else {
        0.0
    };
    Ok((h2d_gb_s, d2h_gb_s))
}

fn time_kernel<F>(
    rt: &mut L0Runtime,
    ts_pool: &TimestampEventPool,
    category: &'static str,
    name: &'static str,
    regime: GpuOpRegime,
    bytes_per_launch: u64,
    num_slots: usize,
    pool_bytes: usize,
    warmup: usize,
    iters: usize,
    ref_bw_gb_s: f64,
    mut launch: F,
) -> L0Result<GpuOpProbeSample>
where
    F: FnMut(&mut ImmediateList, usize, Option<&Event>) -> L0Result<()>,
{
    ts_pool.reset_prefix(iters)?;
    let list = rt.compute()?;

    for i in 0..warmup {
        launch(list, i % num_slots, None)?;
    }
    list.synchronize()?;

    for i in 0..iters {
        let ev = ts_pool.event(i).expect("timestamp pool sized >= iters");
        launch(list, (warmup + i) % num_slots, Some(ev))?;
    }
    list.synchronize()?;

    let timer_res = ts_pool.timer_resolution();
    let valid_bits = ts_pool.valid_bits();
    let mut samples_us = Vec::with_capacity(iters);
    for i in 0..iters {
        let ev = ts_pool.event(i).expect("timestamp pool sized >= iters");
        ev.wait()?;
        let (s_tick, e_tick) = ev.query_kernel_timestamp_ticks()?;
        let ns = ticks_to_ns(ticks_delta(s_tick, e_tick, valid_bits), timer_res);
        samples_us.push(ns / 1_000.0);
    }

    let (median_us, min_us, p90_us) = percentile_stats(&mut samples_us);
    let achieved_gb_s = if median_us > 0.0 {
        (bytes_per_launch as f64) / (median_us * 1_000.0)
    } else {
        0.0
    };
    let pct_of_d2d_bw = if ref_bw_gb_s > 0.0 {
        (achieved_gb_s / ref_bw_gb_s) * 100.0
    } else {
        0.0
    };

    Ok(GpuOpProbeSample {
        category: category.to_owned(),
        name: name.to_owned(),
        regime,
        bytes_per_launch,
        num_slots,
        pool_mib: (pool_bytes as f64) / (1024.0 * 1024.0),
        median_us,
        min_us,
        p90_us,
        achieved_gb_s,
        pct_of_d2d_bw,
        correctness: None,
    })
}

fn time_kernel_2stage<F>(
    rt: &mut L0Runtime,
    ts_pool: &TimestampEventPool,
    category: &'static str,
    name: &'static str,
    regime: GpuOpRegime,
    bytes_per_launch: u64,
    num_slots: usize,
    pool_bytes: usize,
    warmup: usize,
    iters: usize,
    ref_bw_gb_s: f64,
    mut launch: F,
) -> L0Result<GpuOpProbeSample>
where
    F: FnMut(&mut ImmediateList, usize, Option<&Event>, Option<&Event>) -> L0Result<()>,
{
    ts_pool.reset_prefix(iters * 2)?;
    let list = rt.compute()?;

    for i in 0..warmup {
        launch(list, i % num_slots, None, None)?;
    }
    list.synchronize()?;

    for i in 0..iters {
        let ev1 = ts_pool
            .event(i * 2)
            .expect("timestamp pool sized >= 2*iters");
        let ev2 = ts_pool
            .event(i * 2 + 1)
            .expect("timestamp pool sized >= 2*iters");
        launch(list, (warmup + i) % num_slots, Some(ev1), Some(ev2))?;
    }
    list.synchronize()?;

    let timer_res = ts_pool.timer_resolution();
    let valid_bits = ts_pool.valid_bits();
    let mut samples_us = Vec::with_capacity(iters);
    for i in 0..iters {
        let ev1 = ts_pool
            .event(i * 2)
            .expect("timestamp pool sized >= 2*iters");
        let ev2 = ts_pool
            .event(i * 2 + 1)
            .expect("timestamp pool sized >= 2*iters");
        ev2.wait()?;
        let (s1_tick, _) = ev1.query_kernel_timestamp_ticks()?;
        let (_, e2_tick) = ev2.query_kernel_timestamp_ticks()?;
        let ns = ticks_to_ns(ticks_delta(s1_tick, e2_tick, valid_bits), timer_res);
        samples_us.push(ns / 1_000.0);
    }

    let (median_us, min_us, p90_us) = percentile_stats(&mut samples_us);
    let achieved_gb_s = if median_us > 0.0 {
        (bytes_per_launch as f64) / (median_us * 1_000.0)
    } else {
        0.0
    };
    let pct_of_d2d_bw = if ref_bw_gb_s > 0.0 {
        (achieved_gb_s / ref_bw_gb_s) * 100.0
    } else {
        0.0
    };

    Ok(GpuOpProbeSample {
        category: category.to_owned(),
        name: name.to_owned(),
        regime,
        bytes_per_launch,
        num_slots,
        pool_mib: (pool_bytes as f64) / (1024.0 * 1024.0),
        median_us,
        min_us,
        p90_us,
        achieved_gb_s,
        pct_of_d2d_bw,
        correctness: None,
    })
}

/// Measures the GPU compute-kernel launch floor using an L2-hot minimal 1-workgroup dispatch.
fn measure_empty_launch_us(
    rt: &mut L0Runtime,
    cat: &KernelCatalog,
    ts_pool: &TimestampEventPool,
    warmup: usize,
    iters: usize,
) -> L0Result<f64> {
    let slot_table = alloc_zeroed(rt, 64)?;
    let routed_ids = alloc_zeroed(rt, 64)?;
    let routed_wts = alloc_zeroed(rt, 64)?;
    let hot_slots = alloc_zeroed(rt, 64)?;
    let hot_wts = alloc_zeroed(rt, 64)?;
    let hot_cnt = alloc_zeroed(rt, 64)?;

    let moe = MoeKernels::new(cat);
    let st = slot_table.device_addr();
    let rids = routed_ids.device_addr();
    let rwts = routed_wts.device_addr();
    let hslots = hot_slots.device_addr();
    let hwts = hot_wts.device_addr();
    let hcnt = hot_cnt.device_addr();

    let sample = time_kernel(
        rt,
        ts_pool,
        "roofline",
        "empty_launch",
        GpuOpRegime::LatencyBound,
        64,
        1,
        64,
        warmup,
        iters,
        0.0,
        |list, _slot, ev| {
            moe.moe_build_hot_pack_dev(
                list,
                rids,
                rwts,
                None,
                st,
                hslots,
                hwts,
                Some(hcnt),
                1,
                ev,
                &[],
            )
        },
    )?;
    Ok(sample.median_us)
}

fn probe_dhc_down(
    rt: &mut L0Runtime,
    cat: &KernelCatalog,
    ts_pool: &TimestampEventPool,
    ref_bw: f64,
) -> L0Result<GpuOpProbeSample> {
    let hidden = 2048i32;
    let lowrank = 256i32;
    let up_k_pad = 256i32;
    let hc_h = 4 * hidden as usize;

    let norm_bytes = hc_h * 4;
    let inj_bytes = 4 * hc_h * 2;
    let down_w_bytes = (lowrank as usize) * hc_h / 2;
    let down_s_bytes = (lowrank as usize) * (hc_h / 128) * 2;
    let bytes_per_launch = (norm_bytes + inj_bytes + down_w_bytes + down_s_bytes) as u64;

    let off_inj = align_up(norm_bytes, ALIGN);
    let off_w = align_up(off_inj + inj_bytes, ALIGN);
    let off_s = align_up(off_w + down_w_bytes, ALIGN);
    let slot_stride = align_up(off_s + down_s_bytes, ALIGN);
    let num_slots = cold_slots_for(slot_stride, 128);
    let pool_bytes = num_slots * slot_stride;

    let weights = alloc_zeroed(rt, pool_bytes)?;
    let x_hc = alloc_zeroed(rt, hc_h * 2)?;
    let out_normed = alloc_zeroed(rt, hc_h * 2)?;
    let out_mid_pad = alloc_zeroed(rt, (up_k_pad as usize) * 2)?;
    let out_post = alloc_zeroed(rt, 16)?;

    let misc = MiscKernels::new(cat);
    let base = weights.device_addr();
    let x_addr = x_hc.device_addr();
    let out_norm_addr = out_normed.device_addr();
    let out_mid_addr = out_mid_pad.device_addr();
    let out_post_addr = out_post.device_addr();

    time_kernel(
        rt,
        ts_pool,
        "residual_sampling",
        "dhc_down",
        GpuOpRegime::MemoryBandwidth,
        bytes_per_launch,
        num_slots,
        pool_bytes,
        DEFAULT_WARMUP,
        DEFAULT_ITERS,
        ref_bw,
        |list, slot, ev| {
            let sbase = base + (slot * slot_stride) as u64;
            misc.dhc4_fused_norm_down_silu(
                list,
                &crate::DhcNormDownSiluArgs {
                    format: crate::DhcWeightFormat::W4A16,
                    x_hc: x_addr,
                    hc_norm_w: sbase,
                    inject_w_f16: Some(sbase + off_inj as u64),
                    down_w: sbase + off_w as u64,
                    down_s: sbase + off_s as u64,
                    out_normed: out_norm_addr,
                    out_mid_pad: out_mid_addr,
                    out_post: Some(out_post_addr),
                    hidden,
                    lowrank,
                    up_k_pad,
                    eps: 1e-6,
                    m: 1,
                    prev_block_out: None,
                    prev_h_post: None,
                    x_hc_injected_out: None,
                },
                ev,
                &[],
            )
        },
    )
}

fn probe_dhc_up(
    rt: &mut L0Runtime,
    cat: &KernelCatalog,
    ts_pool: &TimestampEventPool,
    ref_bw: f64,
) -> L0Result<GpuOpProbeSample> {
    let hidden = 2048i32;
    let up_k_pad = 256i32;
    let hc_h = 4 * hidden as usize;

    let up_w_bytes = hc_h * (up_k_pad as usize) / 2;
    let up_s_bytes = hc_h * ((up_k_pad as usize) / 128) * 2;
    let bytes_per_launch = (up_w_bytes + up_s_bytes) as u64;

    let off_s = align_up(up_w_bytes, ALIGN);
    let slot_stride = align_up(off_s + up_s_bytes, ALIGN);
    let num_slots = cold_slots_for(slot_stride, 128);
    let pool_bytes = num_slots * slot_stride;

    let weights = alloc_zeroed(rt, pool_bytes)?;
    let mid_pad = alloc_zeroed(rt, (up_k_pad as usize) * 2)?;
    let hc_normed = alloc_zeroed(rt, hc_h * 2)?;
    let out_mixed = alloc_zeroed(rt, (hidden as usize) * 2)?;

    let misc = MiscKernels::new(cat);
    let base = weights.device_addr();
    let mid_addr = mid_pad.device_addr();
    let norm_addr = hc_normed.device_addr();
    let out_addr = out_mixed.device_addr();

    time_kernel(
        rt,
        ts_pool,
        "residual_sampling",
        "dhc_up",
        GpuOpRegime::MemoryBandwidth,
        bytes_per_launch,
        num_slots,
        pool_bytes,
        DEFAULT_WARMUP,
        DEFAULT_ITERS,
        ref_bw,
        |list, slot, ev| {
            let sbase = base + (slot * slot_stride) as u64;
            misc.dhc4_fused_up_gated_mix(
                list,
                &crate::DhcUpGatedMixArgs {
                    format: crate::DhcWeightFormat::W4A16,
                    mid_pad: mid_addr,
                    hc_normed: norm_addr,
                    up_w: sbase,
                    up_s: sbase + off_s as u64,
                    out_mixed: out_addr,
                    hidden,
                    up_k_pad,
                    m: 1,
                },
                ev,
                &[],
            )
        },
    )
}

fn probe_qsa_gqa_decode_256_pos512(
    rt: &mut L0Runtime,
    cat: &KernelCatalog,
    ts_pool: &TimestampEventPool,
    ref_bw: f64,
) -> L0Result<GpuOpProbeSample> {
    let n_heads = 16i32;
    let n_kv = 2i32;
    let head_dim = 256usize;
    let page_tokens = 64usize;
    let pos = 512i32;
    let kv_len = (pos + 1) as usize;
    let pages_per_slot = kv_len.div_ceil(page_tokens);

    let k_pages_bytes = pages_per_slot * (n_kv as usize) * page_tokens * head_dim;
    let k_scales_bytes = pages_per_slot * (n_kv as usize) * page_tokens * 2;
    let bytes_per_launch =
        (kv_len * (n_kv as usize) * (head_dim * 2 + 4) + (n_heads as usize) * head_dim * 6) as u64;

    let off_ks = align_up(k_pages_bytes, ALIGN);
    let off_vp = align_up(off_ks + k_scales_bytes, ALIGN);
    let off_vs = align_up(off_vp + k_pages_bytes, ALIGN);
    let slot_stride = align_up(off_vs + k_scales_bytes, ALIGN);
    let num_slots = cold_slots_for(slot_stride, 128);
    let pool_bytes = num_slots * slot_stride;

    let kv_pool = alloc_zeroed(rt, pool_bytes)?;
    let q_rot = alloc_zeroed(rt, (n_heads as usize) * head_dim * 2)?;
    let attn_gate = alloc_zeroed(rt, (n_heads as usize) * head_dim * 2)?;
    let attn_out = alloc_zeroed(rt, (n_heads as usize) * head_dim * 2)?;
    let split_scratch = alloc_zeroed(
        rt,
        AttnKernels::gqa_decode_256_split_scratch_bytes(1, n_heads as usize),
    )?;
    let pt_vals: Vec<i32> = (0..pages_per_slot as i32).collect();
    let page_table = upload_i32_slice(rt, &pt_vals)?;

    let attn = AttnKernels::new(cat);
    let base = kv_pool.device_addr();
    let qr = q_rot.device_addr();
    let ag = attn_gate.device_addr();
    let ao = attn_out.device_addr();
    let sc = split_scratch.device_addr();
    let pt = page_table.device_addr();

    let mut sample = time_kernel_2stage(
        rt,
        ts_pool,
        "attention",
        "qsa_gqa_decode_256_pos512",
        GpuOpRegime::MemoryBandwidth,
        bytes_per_launch,
        num_slots,
        pool_bytes,
        DEFAULT_WARMUP,
        DEFAULT_ITERS,
        ref_bw,
        |list, slot, ev1, ev2| {
            let sbase = base + (slot * slot_stride) as u64;
            attn.gqa_decode_256_split(
                list,
                qr,
                Some(ag),
                sbase,
                sbase + off_ks as u64,
                sbase + off_vp as u64,
                sbase + off_vs as u64,
                pt,
                sc,
                ao,
                1,
                pos,
                None,
                n_heads,
                n_kv,
                AttnGateType::Sigmoid,
                ev1,
                ev2,
                &[],
            )
        },
    )?;
    sample.correctness = Some(verify_qsa_gqa_decode_256_split(rt, cat, pos)?);
    Ok(sample)
}

fn probe_gdn_qkv_z(
    rt: &mut L0Runtime,
    cat: &KernelCatalog,
    ts_pool: &TimestampEventPool,
    ref_bw: f64,
) -> L0Result<GpuOpProbeSample> {
    let m = 1i32;
    let n0 = 8192i32;
    let n1 = 4096i32;
    let k = 2048i32;
    let n = (n0 + n1) as usize;
    let ku = k as usize;
    let qw_bytes = n * ku / 2;
    let sc_bytes = n * (ku / 128) * 2;
    let bytes_per_launch = (qw_bytes + sc_bytes) as u64;

    let off_s = align_up(qw_bytes, ALIGN);
    let slot_stride = align_up(off_s + sc_bytes, ALIGN);
    let num_slots = cold_slots_for(slot_stride, 128);
    let pool_bytes = num_slots * slot_stride;

    let weights = alloc_zeroed(rt, pool_bytes)?;
    let x = alloc_zeroed(rt, ku * 2)?;
    let y0 = alloc_zeroed(rt, (n0 as usize) * 2)?;
    let y1 = alloc_zeroed(rt, (n1 as usize) * 2)?;

    let w4 = W4a16Kernels::new(cat);
    let base = weights.device_addr();
    let x_addr = x.device_addr();
    let y0_addr = y0.device_addr();
    let y1_addr = y1.device_addr();

    let mut sample = time_kernel(
        rt,
        ts_pool,
        "dense_gemv",
        "gdn_qkv_z",
        GpuOpRegime::MemoryBandwidth,
        bytes_per_launch,
        num_slots,
        pool_bytes,
        DEFAULT_WARMUP,
        DEFAULT_ITERS,
        ref_bw,
        |list, slot, ev| {
            let sbase = base + (slot * slot_stride) as u64;
            w4.w4a16_linear_split(
                list,
                x_addr,
                sbase,
                sbase + off_s as u64,
                y0_addr,
                n0,
                y1_addr,
                n1,
                0,
                0,
                m,
                k,
                ev,
                &[],
            )
        },
    )?;
    sample.correctness = Some(verify_w4a16_linear_m2(rt, cat)?);
    Ok(sample)
}

fn probe_gdn_recurrent_m1(
    rt: &mut L0Runtime,
    cat: &KernelCatalog,
    ts_pool: &TimestampEventPool,
    ref_bw: f64,
) -> L0Result<GpuOpProbeSample> {
    let nk = 16i32;
    let nv = 32i32;
    let state_bytes = (nv as usize) * 128 * 128 * 4;
    let bytes_per_launch = (2 * state_bytes) as u64;

    let slot_stride = align_up(state_bytes, ALIGN);
    let num_slots = cold_slots_for(slot_stride, 32);
    let pool_bytes = num_slots * slot_stride;

    let state_pool = alloc_zeroed(rt, pool_bytes)?;
    let qkv_conv = alloc_zeroed(rt, ((2 * nk + nv) as usize) * 128 * 2)?;
    let z = alloc_zeroed(rt, (nv as usize) * 128 * 2)?;
    let a = alloc_zeroed(rt, (nv as usize) * 2)?;
    let b = alloc_zeroed(rt, (nv as usize) * 2)?;
    let a_log = alloc_zeroed(rt, (nv as usize) * 4)?;
    let dt_bias = alloc_zeroed(rt, (nv as usize) * 4)?;
    let norm_w = alloc_zeroed(rt, 128 * 4)?;
    let out = alloc_zeroed(rt, (nv as usize) * 128 * 2)?;

    let gdn = GdnKernels::new(cat);
    let base = state_pool.device_addr();
    let qc = qkv_conv.device_addr();
    let za = z.device_addr();
    let aa = a.device_addr();
    let ba = b.device_addr();
    let al = a_log.device_addr();
    let db = dt_bias.device_addr();
    let nw = norm_w.device_addr();
    let oa = out.device_addr();

    let mut sample = time_kernel(
        rt,
        ts_pool,
        "ssm_gdn",
        "gdn_recurrent_m1",
        GpuOpRegime::ReadWriteSymmetric,
        bytes_per_launch,
        num_slots,
        pool_bytes,
        DEFAULT_WARMUP,
        DEFAULT_ITERS,
        ref_bw,
        |list, slot, ev| {
            let st_addr = base + (slot * slot_stride) as u64;
            gdn.gdn_recurrent_step(
                list,
                qc,
                Some(za),
                aa,
                ba,
                al,
                db,
                nw,
                st_addr,
                oa,
                1,
                nk,
                nv,
                1e-6,
                0.088_388_35,
                AttnGateType::Swish,
                ev,
                &[],
            )
        },
    )?;
    sample.correctness = Some(verify_gdn_recurrent_m2_pingpong(rt, cat)?);
    Ok(sample)
}

fn probe_moe_w3_gu(
    rt: &mut L0Runtime,
    cat: &KernelCatalog,
    ts_pool: &TimestampEventPool,
    ref_bw: f64,
) -> L0Result<GpuOpProbeSample> {
    let num_active = 8i32;
    let inter = 512i32;
    let hidden = 2048i32;
    let num_kg = hidden / 64;
    let expert_qw_bytes = ((2 * inter as usize) / 16) * (num_kg as usize) * 96 * 4;
    let expert_sc_bytes = (2 * inter as usize) * (num_kg as usize) * 2;
    let bytes_per_launch = (num_active as usize * (expert_qw_bytes + expert_sc_bytes)) as u64;

    let num_slots = cold_slots_for(bytes_per_launch as usize, 32);
    let total_experts = num_slots * (num_active as usize);
    let qw_pool = alloc_zeroed(rt, total_experts * expert_qw_bytes)?;
    let sc_pool = alloc_zeroed(rt, total_experts * expert_sc_bytes)?;
    let pool_bytes = total_experts * (expert_qw_bytes + expert_sc_bytes);

    let x = alloc_zeroed(rt, (hidden as usize) * 2)?;
    let out_mid = alloc_zeroed(rt, (num_active as usize) * (inter as usize) * 2)?;
    let ids_vals: Vec<i32> = (0..total_experts as i32).collect();
    let ids_dev = upload_i32_slice(rt, &ids_vals)?;

    let moe = MoeKernels::new(cat);
    let qw_addr = qw_pool.device_addr();
    let sc_addr = sc_pool.device_addr();
    let x_addr = x.device_addr();
    let out_addr = out_mid.device_addr();
    let ids_base = ids_dev.device_addr();

    time_kernel(
        rt,
        ts_pool,
        "moe",
        "moe_w3_gu",
        GpuOpRegime::MemoryBandwidth,
        bytes_per_launch,
        num_slots,
        pool_bytes,
        DEFAULT_WARMUP,
        DEFAULT_ITERS,
        ref_bw,
        |list, slot, ev| {
            let ids_addr = ids_base + (slot * (num_active as usize) * 4) as u64;
            moe.moe_w3a16_gate_up_swiglu(
                list,
                x_addr,
                qw_addr,
                sc_addr,
                ids_addr,
                out_addr,
                num_active,
                inter,
                hidden,
                0.0,
                0.0,
                0,
                ev,
                &[],
            )
        },
    )
}

fn probe_moe_w4_dn(
    rt: &mut L0Runtime,
    cat: &KernelCatalog,
    ts_pool: &TimestampEventPool,
    ref_bw: f64,
) -> L0Result<GpuOpProbeSample> {
    let num_active = 8i32;
    let hidden = 2048i32;
    let inter = 512i32;
    let num_kg = inter / 128;
    let expert_qw_bytes = (hidden as usize) * (inter as usize) / 2;
    let expert_sc_bytes = (hidden as usize) * (num_kg as usize) * 2;
    let bytes_per_launch = (num_active as usize * (expert_qw_bytes + expert_sc_bytes)) as u64;

    let num_slots = cold_slots_for(bytes_per_launch as usize, 32);
    let total_experts = num_slots * (num_active as usize);
    let qw_pool = alloc_zeroed(rt, total_experts * expert_qw_bytes)?;
    let sc_pool = alloc_zeroed(rt, total_experts * expert_sc_bytes)?;
    let pool_bytes = total_experts * (expert_qw_bytes + expert_sc_bytes);

    let x_mid = alloc_zeroed(rt, (num_active as usize) * (inter as usize) * 2)?;
    let y = alloc_zeroed(rt, (hidden as usize) * 2)?;
    let wts = alloc_zeroed(rt, (num_active as usize) * 4)?;
    let ids_vals: Vec<i32> = (0..total_experts as i32).collect();
    let ids_dev = upload_i32_slice(rt, &ids_vals)?;

    let moe = MoeKernels::new(cat);
    let qw_addr = qw_pool.device_addr();
    let sc_addr = sc_pool.device_addr();
    let xm_addr = x_mid.device_addr();
    let y_addr = y.device_addr();
    let wts_addr = wts.device_addr();
    let ids_base = ids_dev.device_addr();

    time_kernel(
        rt,
        ts_pool,
        "moe",
        "moe_w4_dn",
        GpuOpRegime::MemoryBandwidth,
        bytes_per_launch,
        num_slots,
        pool_bytes,
        DEFAULT_WARMUP,
        DEFAULT_ITERS,
        ref_bw,
        |list, slot, ev| {
            let ids_addr = ids_base + (slot * (num_active as usize) * 4) as u64;
            moe.moe_w4a16_down_accum(
                list,
                xm_addr,
                qw_addr,
                sc_addr,
                ids_addr,
                wts_addr,
                y_addr,
                num_active,
                hidden,
                inter,
                None,
                0,
                ev,
                &[],
            )
        },
    )
}

fn probe_moe_router(
    rt: &mut L0Runtime,
    cat: &KernelCatalog,
    ts_pool: &TimestampEventPool,
    ref_bw: f64,
) -> L0Result<GpuOpProbeSample> {
    let hidden = 2048i32;
    let num_experts = 256i32;
    let stage1 = cat.hot_or_find(
        Some(HotKernel::MoeRouter512TopkStage1 { m_idx: 0 }),
        KernelUnit::HcQsaPle,
        |k| {
            k.execution_env().simd_size == 1
                && k.name().contains("launch_moe_router_512_topk_implILi1EE")
                && k.name().contains("EUlNS3_7nd_item")
        },
    )?;

    let rw_bytes = (num_experts as usize) * (hidden as usize) * 2;
    let rb_bytes = (num_experts as usize) * 4;
    let bytes_per_launch = (rw_bytes + rb_bytes) as u64;

    let off_b = align_up(rw_bytes, ALIGN);
    let slot_stride = align_up(off_b + rb_bytes, ALIGN);
    let num_slots = cold_slots_for(slot_stride, 128);
    let pool_bytes = num_slots * slot_stride;

    let weights = alloc_zeroed(rt, pool_bytes)?;
    let x = alloc_zeroed(rt, (hidden as usize) * 2)?;
    let logits = alloc_zeroed(rt, (num_experts as usize) * 4)?;

    let base = weights.device_addr();
    let x_addr = x.device_addr();
    let logits_addr = logits.device_addr();
    let num_c32 = hidden / 32;
    let n_wgs = ((num_experts + 7) / 8) as u32;

    time_kernel(
        rt,
        ts_pool,
        "moe",
        "moe_router",
        GpuOpRegime::MemoryBandwidth,
        bytes_per_launch,
        num_slots,
        pool_bytes,
        DEFAULT_WARMUP,
        DEFAULT_ITERS,
        ref_bw,
        |list, slot, ev| {
            let sbase = base + (slot * slot_stride) as u64;
            let args = LaunchArgs::new()
                .scalar_i32(num_c32)
                .scalar_i32(num_experts)
                .scalar_i32(hidden)
                .device_addr(sbase)
                .device_addr(x_addr)
                .device_addr(logits_addr)
                .device_addr(sbase + off_b as u64);
            list.launch_kernel(
                stage1,
                GroupSize::d1(32),
                GroupCount::d1(n_wgs),
                &args,
                ev,
                &[],
            )
        },
    )
}

fn probe_shared_expert(
    rt: &mut L0Runtime,
    cat: &KernelCatalog,
    ts_pool: &TimestampEventPool,
    ref_bw: f64,
) -> L0Result<GpuOpProbeSample> {
    let inter = 512i32;
    let hidden = 2048i32;
    let num_kg = hidden / 128;
    let num_tiles = inter / 16;
    let mut sk = if inter <= 512 && num_kg >= 16 { 16 } else { 8 };
    while sk > 1 && num_kg < sk {
        sk /= 2;
    }
    let hot = HotKernel::silu_m1_sk_idx(sk).map(|sk_idx| HotKernel::FusedGateUpSiluM1 { sk_idx });
    let kernel = cat.hot_or_find_esimd(hot, KernelUnit::W4a16Gemv, || {
        format!("launch_fused_gate_up_silu_m1ILi{sk}EE")
    })?;
    let wg_tiles = if sk <= 4 { 32 / sk } else { 16 / sk };
    let local = (wg_tiles * sk) as u32;
    let num_wgs = ((num_tiles + wg_tiles - 1) / wg_tiles) as u32;

    let qw_bytes = 2 * (inter as usize) * (hidden as usize) / 2;
    let sc_bytes = 2 * (inter as usize) * (num_kg as usize) * 2;
    let bytes_per_launch = (qw_bytes + sc_bytes) as u64;

    let off_s = align_up(qw_bytes, ALIGN);
    let slot_stride = align_up(off_s + sc_bytes, ALIGN);
    let num_slots = cold_slots_for(slot_stride, 128);
    let pool_bytes = num_slots * slot_stride;

    let weights = alloc_zeroed(rt, pool_bytes)?;
    let x = alloc_zeroed(rt, (hidden as usize) * 2)?;
    let out_mid = alloc_zeroed(rt, (inter as usize) * 2)?;

    let base = weights.device_addr();
    let x_addr = x.device_addr();
    let out_addr = out_mid.device_addr();

    time_kernel(
        rt,
        ts_pool,
        "dense_gemv",
        "shared_expert",
        GpuOpRegime::MemoryBandwidth,
        bytes_per_launch,
        num_slots,
        pool_bytes,
        DEFAULT_WARMUP,
        DEFAULT_ITERS,
        ref_bw,
        |list, slot, ev| {
            let sbase = base + (slot * slot_stride) as u64;
            let args = LaunchArgs::new()
                .scalar_i32(num_kg)
                .scalar_i32(num_tiles)
                .device_addr(x_addr)
                .device_addr(sbase)
                .device_addr(sbase + off_s as u64)
                .device_addr(out_addr);
            list.launch_kernel(
                kernel,
                GroupSize::d1(local),
                GroupCount::d1(num_wgs),
                &args,
                ev,
                &[],
            )
        },
    )
}

fn probe_lm_head_argmax(
    rt: &mut L0Runtime,
    cat: &KernelCatalog,
    ts_pool: &TimestampEventPool,
    ref_bw: f64,
) -> L0Result<GpuOpProbeSample> {
    let vocab = 248_320i32;
    let logits_bytes = (vocab as usize) * 2;
    let bytes_per_launch = logits_bytes as u64;
    let slot_stride = align_up(logits_bytes, ALIGN);
    let num_slots = cold_slots_for(slot_stride, 128);
    let pool_bytes = num_slots * slot_stride;

    let logits_pool = alloc_zeroed(rt, pool_bytes)?;
    let out_tok = alloc_zeroed(rt, 64)?;
    let scratch_vals = alloc_zeroed(rt, 32 * 4)?;
    let scratch_idxs = alloc_zeroed(rt, 32 * 4)?;

    let misc = MiscKernels::new(cat);
    let base = logits_pool.device_addr();
    let ot = out_tok.device_addr();
    let sv = scratch_vals.device_addr();
    let si = scratch_idxs.device_addr();

    let mut sample = time_kernel(
        rt,
        ts_pool,
        "residual_sampling",
        "lm_head_argmax",
        GpuOpRegime::MemoryBandwidth,
        bytes_per_launch,
        num_slots,
        pool_bytes,
        DEFAULT_WARMUP,
        DEFAULT_ITERS,
        ref_bw,
        |list, slot, ev| {
            let lg = base + (slot * slot_stride) as u64;
            misc.gpu_argmax_f16_2stage(list, lg, ot, None, sv, si, 1, vocab, ev, &[])
        },
    )?;
    sample.correctness = Some(verify_gpu_argmax_f16_2stage(rt, cat)?);
    Ok(sample)
}

// ============================================================================
// Layer 2A: GPU Canary NaN Output Poisoning + Differential Correctness Oracles
// ============================================================================

/// Deterministic SplitMix64 PRNG step for non-uniform operator correctness inputs.
#[inline]
pub fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

#[inline]
fn next_unit_f32(state: &mut u64) -> f32 {
    let bits = (splitmix64(state) >> 40) as u32;
    (bits as f32) / ((1u32 << 24) as f32)
}

#[inline]
fn next_range_f32(state: &mut u64, lo: f32, hi: f32) -> f32 {
    lo + next_unit_f32(state) * (hi - lo)
}

/// IEEE-754 binary16 conversion helpers re-exported from [`xedeek_core::quant`].
pub use xedeek_core::quant::{f16_bits_to_f32, f32_to_f16_bits};

/// Evaluates `actual` vs `reference` FP32 slices against NaN-canary, max-abs-diff, and cosine gates.
#[must_use]
pub fn evaluate_f32_differential(
    actual: &[f32],
    reference: &[f32],
    max_abs_tol: f32,
    min_cos_sim: f32,
    label: &str,
) -> OpCorrectnessResult {
    if actual.len() != reference.len() || actual.is_empty() {
        return OpCorrectnessResult {
            passed: false,
            nan_count: actual.len(),
            max_abs_diff: f32::INFINITY,
            cos_sim: 0.0,
            note: Some(format!(
                "{label}: length mismatch (actual={}, ref={})",
                actual.len(),
                reference.len()
            )),
        };
    }

    let mut nan_count = 0usize;
    let mut max_abs_diff = 0.0_f32;
    let mut dot = 0.0_f64;
    let mut norm_a = 0.0_f64;
    let mut norm_r = 0.0_f64;

    for (&a, &r) in actual.iter().zip(reference.iter()) {
        if !a.is_finite() || !r.is_finite() {
            nan_count += 1;
            continue;
        }
        let diff = (a - r).abs();
        if diff > max_abs_diff {
            max_abs_diff = diff;
        }
        let af = f64::from(a);
        let rf = f64::from(r);
        dot += af * rf;
        norm_a += af * af;
        norm_r += rf * rf;
    }

    let cos_sim = if nan_count > 0 {
        0.0_f32
    } else if norm_a == 0.0 && norm_r == 0.0 {
        1.0_f32
    } else if norm_a == 0.0 || norm_r == 0.0 {
        0.0_f32
    } else {
        (dot / (norm_a.sqrt() * norm_r.sqrt())).clamp(-1.0, 1.0) as f32
    };

    let passed = nan_count == 0 && max_abs_diff <= max_abs_tol && cos_sim >= min_cos_sim;
    let note = if passed {
        Some(format!("{label}: ok"))
    } else {
        Some(format!(
            "{label}: failed (nan={nan_count}, max_diff={max_abs_diff:.3e} > {max_abs_tol:.1e} or cos={cos_sim:.6} < {min_cos_sim:.4})"
        ))
    };

    OpCorrectnessResult {
        passed,
        nan_count,
        max_abs_diff,
        cos_sim,
        note,
    }
}

/// Evaluates `actual` vs `reference` FP16 slices against NaN-canary, max-abs-diff, and cosine gates.
#[must_use]
pub fn evaluate_f16_differential(
    actual_f16: &[u16],
    reference_f16: &[u16],
    max_abs_tol: f32,
    min_cos_sim: f32,
    label: &str,
) -> OpCorrectnessResult {
    let actual: Vec<f32> = actual_f16.iter().copied().map(f16_bits_to_f32).collect();
    let reference: Vec<f32> = reference_f16.iter().copied().map(f16_bits_to_f32).collect();
    evaluate_f32_differential(&actual, &reference, max_abs_tol, min_cos_sim, label)
}

fn upload_bytes(rt: &mut L0Runtime, bytes: &[u8]) -> L0Result<DeviceBuffer> {
    let byte_len = bytes.len();
    let mut pinned = rt.alloc_pinned_aligned(byte_len.max(64))?;
    pinned.as_bytes_mut()[..byte_len].copy_from_slice(bytes);
    let mut dev = rt.alloc_device_aligned(byte_len.max(64))?;
    let list = rt.compute()?;
    list.copy_h2d(&mut dev, &pinned, byte_len, None, &[])?;
    list.synchronize()?;
    Ok(dev)
}

fn upload_u16_slice(rt: &mut L0Runtime, vals: &[u16]) -> L0Result<DeviceBuffer> {
    let mut bytes = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    upload_bytes(rt, &bytes)
}

fn upload_f32_slice(rt: &mut L0Runtime, vals: &[f32]) -> L0Result<DeviceBuffer> {
    let mut bytes = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    upload_bytes(rt, &bytes)
}

fn upload_u32_slice(rt: &mut L0Runtime, vals: &[u32]) -> L0Result<DeviceBuffer> {
    let mut bytes = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    upload_bytes(rt, &bytes)
}

fn alloc_poisoned_f16(rt: &mut L0Runtime, elems: usize) -> L0Result<DeviceBuffer> {
    let poison = vec![F16_CANARY_NAN; elems];
    upload_u16_slice(rt, &poison)
}

fn alloc_poisoned_f32(rt: &mut L0Runtime, elems: usize) -> L0Result<DeviceBuffer> {
    let poison = vec![f32::NAN; elems];
    upload_f32_slice(rt, &poison)
}

fn download_u16_slice(rt: &mut L0Runtime, dev: &DeviceBuffer, elems: usize) -> L0Result<Vec<u16>> {
    let byte_len = elems * 2;
    let mut pinned = rt.alloc_pinned_aligned(byte_len.max(64))?;
    let list = rt.compute()?;
    list.copy_d2h(&mut pinned, dev, byte_len, None, &[])?;
    list.synchronize()?;
    let raw = &pinned.as_bytes()[..byte_len];
    let mut out = Vec::with_capacity(elems);
    for &chunk in raw.as_chunks::<2>().0 {
        out.push(u16::from_le_bytes(chunk));
    }
    Ok(out)
}

fn download_f32_slice(rt: &mut L0Runtime, dev: &DeviceBuffer, elems: usize) -> L0Result<Vec<f32>> {
    let byte_len = elems * 4;
    let mut pinned = rt.alloc_pinned_aligned(byte_len.max(64))?;
    let list = rt.compute()?;
    list.copy_d2h(&mut pinned, dev, byte_len, None, &[])?;
    list.synchronize()?;
    let raw = &pinned.as_bytes()[..byte_len];
    let mut out = Vec::with_capacity(elems);
    for &chunk in raw.as_chunks::<4>().0 {
        out.push(f32::from_le_bytes(chunk));
    }
    Ok(out)
}

fn download_i32_slice(rt: &mut L0Runtime, dev: &DeviceBuffer, elems: usize) -> L0Result<Vec<i32>> {
    let byte_len = elems * 4;
    let mut pinned = rt.alloc_pinned_aligned(byte_len.max(64))?;
    let list = rt.compute()?;
    list.copy_d2h(&mut pinned, dev, byte_len, None, &[])?;
    list.synchronize()?;
    let raw = &pinned.as_bytes()[..byte_len];
    let mut out = Vec::with_capacity(elems);
    for &chunk in raw.as_chunks::<4>().0 {
        out.push(i32::from_le_bytes(chunk));
    }
    Ok(out)
}

/// Verifies `gdn_recurrent_m2_pingpong` against 2x sequential `gdn_recurrent_step(m=1)`
/// using deterministic SplitMix64 inputs and `NaN` canary output/state poisoning.
pub fn verify_gdn_recurrent_m2_pingpong(
    rt: &mut L0Runtime,
    cat: &KernelCatalog,
) -> L0Result<OpCorrectnessResult> {
    let nk = 16i32;
    let nv = 32i32;
    let qkv_stride = ((2 * nk + nv) as usize) * 128;
    let v_dim = (nv as usize) * 128;
    let state_elems = (nv as usize) * 128 * 128;

    let mut rng = 0x6d2b_79f5_1a3c_4e79_u64;
    let qkv_vals: Vec<u16> = (0..2 * qkv_stride)
        .map(|_| f32_to_f16_bits(next_range_f32(&mut rng, -0.5, 0.5)))
        .collect();
    let z_vals: Vec<u16> = (0..2 * v_dim)
        .map(|_| f32_to_f16_bits(next_range_f32(&mut rng, -0.5, 0.5)))
        .collect();
    let a_vals: Vec<u16> = (0..2 * (nv as usize))
        .map(|_| f32_to_f16_bits(next_range_f32(&mut rng, -0.5, 0.5)))
        .collect();
    let b_vals: Vec<u16> = (0..2 * (nv as usize))
        .map(|_| f32_to_f16_bits(next_range_f32(&mut rng, -0.5, 0.5)))
        .collect();
    let a_log_vals: Vec<f32> = (0..nv as usize)
        .map(|_| next_range_f32(&mut rng, -2.0, -0.1))
        .collect();
    let dt_bias_vals: Vec<f32> = (0..nv as usize)
        .map(|_| next_range_f32(&mut rng, -0.5, 0.5))
        .collect();
    let norm_w_vals: Vec<f32> = (0..128)
        .map(|_| next_range_f32(&mut rng, 0.5, 1.5))
        .collect();
    let init_state: Vec<f32> = (0..state_elems)
        .map(|_| next_range_f32(&mut rng, -0.25, 0.25))
        .collect();

    let qkv_dev = upload_u16_slice(rt, &qkv_vals)?;
    let z_dev = upload_u16_slice(rt, &z_vals)?;
    let a_dev = upload_u16_slice(rt, &a_vals)?;
    let b_dev = upload_u16_slice(rt, &b_vals)?;
    let a_log_dev = upload_f32_slice(rt, &a_log_vals)?;
    let dt_bias_dev = upload_f32_slice(rt, &dt_bias_vals)?;
    let norm_w_dev = upload_f32_slice(rt, &norm_w_vals)?;

    let ref_state = upload_f32_slice(rt, &init_state)?;
    let ref_out = alloc_poisoned_f16(rt, 2 * v_dim)?;

    let ping_cur = upload_f32_slice(rt, &init_state)?;
    let ping_spec = alloc_poisoned_f32(rt, state_elems)?;
    let fast_out = alloc_poisoned_f16(rt, 2 * v_dim)?;

    let gdn = GdnKernels::new(cat);
    let qkv_addr = qkv_dev.device_addr();
    let z_addr = z_dev.device_addr();
    let a_addr = a_dev.device_addr();
    let b_addr = b_dev.device_addr();
    let al_addr = a_log_dev.device_addr();
    let db_addr = dt_bias_dev.device_addr();
    let nw_addr = norm_w_dev.device_addr();
    let q_scale = 0.088_388_35_f32;

    {
        let list = rt.compute()?;
        // Reference: 2x sequential M=1 recurrent step.
        gdn.gdn_recurrent_step(
            list,
            qkv_addr,
            Some(z_addr),
            a_addr,
            b_addr,
            al_addr,
            db_addr,
            nw_addr,
            ref_state.device_addr(),
            ref_out.device_addr(),
            1,
            nk,
            nv,
            1e-6,
            q_scale,
            AttnGateType::Swish,
            None,
            &[],
        )?;
        gdn.gdn_recurrent_step(
            list,
            qkv_addr + (qkv_stride * 2) as u64,
            Some(z_addr + (v_dim * 2) as u64),
            a_addr + ((nv as usize) * 2) as u64,
            b_addr + ((nv as usize) * 2) as u64,
            al_addr,
            db_addr,
            nw_addr,
            ref_state.device_addr(),
            ref_out.device_addr() + (v_dim * 2) as u64,
            1,
            nk,
            nv,
            1e-6,
            q_scale,
            AttnGateType::Swish,
            None,
            &[],
        )?;

        // Fast path: fused M=2 zero-copy ping-pong.
        gdn.gdn_recurrent_m2_pingpong(
            list,
            qkv_addr,
            Some(z_addr),
            a_addr,
            b_addr,
            al_addr,
            db_addr,
            nw_addr,
            ping_cur.device_addr(),
            ping_spec.device_addr(),
            fast_out.device_addr(),
            nk,
            nv,
            1e-6,
            q_scale,
            AttnGateType::Swish,
            None,
            &[],
        )?;
        list.synchronize()?;
    }

    let ref_out_h = download_u16_slice(rt, &ref_out, 2 * v_dim)?;
    let fast_out_h = download_u16_slice(rt, &fast_out, 2 * v_dim)?;
    let ref_state_h = download_f32_slice(rt, &ref_state, state_elems)?;
    let ping_spec_h = download_f32_slice(rt, &ping_spec, state_elems)?;

    let out_res = evaluate_f16_differential(
        &fast_out_h,
        &ref_out_h,
        GPU_DIFF_MAX_ABS_TOL,
        GPU_DIFF_MIN_COS_SIM,
        "gdn_m2_pingpong_out vs 2x_m1",
    );
    let st_res = evaluate_f32_differential(
        &ping_spec_h,
        &ref_state_h,
        GPU_DIFF_MAX_ABS_TOL,
        GPU_DIFF_MIN_COS_SIM,
        "gdn_m2_pingpong_state vs 2x_m1",
    );

    let nan_count = out_res.nan_count + st_res.nan_count;
    let max_abs_diff = out_res.max_abs_diff.max(st_res.max_abs_diff);
    let cos_sim = out_res.cos_sim.min(st_res.cos_sim);
    let passed = out_res.passed && st_res.passed;
    let note = if passed {
        Some("m2_pingpong vs 2x_m1 (out+state)".into())
    } else if !out_res.passed {
        out_res.note
    } else {
        st_res.note
    };

    Ok(OpCorrectnessResult {
        passed,
        nan_count,
        max_abs_diff,
        cos_sim,
        note,
    })
}

/// Verifies 2-stage GQA-grouped Split-KV `gqa_decode_256_split` against single-stage
/// `gqa_decode_256` using deterministic SplitMix64 inputs and `NaN` canary output poisoning.
pub fn verify_qsa_gqa_decode_256_split(
    rt: &mut L0Runtime,
    cat: &KernelCatalog,
    pos: i32,
) -> L0Result<OpCorrectnessResult> {
    let n_heads = 16i32;
    let n_kv = 2i32;
    let head_dim = 256usize;
    let page_tokens = 64usize;
    let kv_len = (pos + 1) as usize;
    let pages = kv_len.div_ceil(page_tokens);
    let q_elems = (n_heads as usize) * head_dim;
    let kv_page_elems = pages * (n_kv as usize) * page_tokens * head_dim;
    let kv_scale_elems = pages * (n_kv as usize) * page_tokens;

    let mut rng = 0xa076_1d64_78bd_642f_u64;
    let q_vals: Vec<u16> = (0..q_elems)
        .map(|_| f32_to_f16_bits(next_range_f32(&mut rng, -0.5, 0.5)))
        .collect();
    let gate_vals: Vec<u16> = (0..q_elems)
        .map(|_| f32_to_f16_bits(next_range_f32(&mut rng, -1.0, 1.0)))
        .collect();
    let mut k_pages_bytes = vec![0u8; kv_page_elems];
    let mut v_pages_bytes = vec![0u8; kv_page_elems];
    for chunk in k_pages_bytes.chunks_mut(8) {
        let w = splitmix64(&mut rng).to_le_bytes();
        chunk.copy_from_slice(&w[..chunk.len()]);
    }
    for chunk in v_pages_bytes.chunks_mut(8) {
        let w = splitmix64(&mut rng).to_le_bytes();
        chunk.copy_from_slice(&w[..chunk.len()]);
    }
    let k_scales_vals: Vec<u16> = (0..kv_scale_elems)
        .map(|_| f32_to_f16_bits(next_range_f32(&mut rng, 0.005, 0.02)))
        .collect();
    let v_scales_vals: Vec<u16> = (0..kv_scale_elems)
        .map(|_| f32_to_f16_bits(next_range_f32(&mut rng, 0.005, 0.02)))
        .collect();
    let pt_vals: Vec<i32> = (0..pages as i32).collect();

    let q_dev = upload_u16_slice(rt, &q_vals)?;
    let gate_dev = upload_u16_slice(rt, &gate_vals)?;
    let kp_dev = upload_bytes(rt, &k_pages_bytes)?;
    let ks_dev = upload_u16_slice(rt, &k_scales_vals)?;
    let vp_dev = upload_bytes(rt, &v_pages_bytes)?;
    let vs_dev = upload_u16_slice(rt, &v_scales_vals)?;
    let pt_dev = upload_i32_slice(rt, &pt_vals)?;

    let ref_out = alloc_poisoned_f16(rt, q_elems)?;
    let fast_out = alloc_poisoned_f16(rt, q_elems)?;
    let scratch_elems = AttnKernels::gqa_decode_256_split_scratch_bytes(1, n_heads as usize) / 4;
    let split_scratch = alloc_poisoned_f32(rt, scratch_elems)?;

    let attn = AttnKernels::new(cat);
    {
        let list = rt.compute()?;
        attn.gqa_decode_256(
            list,
            q_dev.device_addr(),
            Some(gate_dev.device_addr()),
            kp_dev.device_addr(),
            ks_dev.device_addr(),
            vp_dev.device_addr(),
            vs_dev.device_addr(),
            pt_dev.device_addr(),
            ref_out.device_addr(),
            1,
            pos,
            None,
            n_heads,
            n_kv,
            AttnGateType::Sigmoid,
            None,
            &[],
        )?;
        attn.gqa_decode_256_split(
            list,
            q_dev.device_addr(),
            Some(gate_dev.device_addr()),
            kp_dev.device_addr(),
            ks_dev.device_addr(),
            vp_dev.device_addr(),
            vs_dev.device_addr(),
            pt_dev.device_addr(),
            split_scratch.device_addr(),
            fast_out.device_addr(),
            1,
            pos,
            None,
            n_heads,
            n_kv,
            AttnGateType::Sigmoid,
            None,
            None,
            &[],
        )?;
        list.synchronize()?;
    }

    let ref_h = download_u16_slice(rt, &ref_out, q_elems)?;
    let fast_h = download_u16_slice(rt, &fast_out, q_elems)?;
    Ok(evaluate_f16_differential(
        &fast_h,
        &ref_h,
        GPU_DIFF_MAX_ABS_TOL,
        GPU_DIFF_MIN_COS_SIM,
        "gqa_decode_256_split vs single_stage",
    ))
}

/// Verifies `w4a16_linear` (`M=2` Dual-Row) against 2x `M=1` `w4a16_linear`
/// using deterministic SplitMix64 inputs and `NaN` canary output poisoning.
pub fn verify_w4a16_linear_m2(
    rt: &mut L0Runtime,
    cat: &KernelCatalog,
) -> L0Result<OpCorrectnessResult> {
    let n = 2048i32;
    let k = 2048i32;
    let nu = n as usize;
    let ku = k as usize;
    let qw_u32s = (nu * ku) / 8;
    let sc_elems = nu * (ku / 128);

    let mut rng = 0xe703_7ed1_a0b4_28db_u64;
    let x_vals: Vec<u16> = (0..2 * ku)
        .map(|_| f32_to_f16_bits(next_range_f32(&mut rng, -0.5, 0.5)))
        .collect();
    let qw_vals: Vec<u32> = (0..qw_u32s).map(|_| splitmix64(&mut rng) as u32).collect();
    let sc_vals: Vec<u16> = (0..sc_elems)
        .map(|_| f32_to_f16_bits(next_range_f32(&mut rng, 0.004, 0.016)))
        .collect();

    let x_dev = upload_u16_slice(rt, &x_vals)?;
    let qw_dev = upload_u32_slice(rt, &qw_vals)?;
    let sc_dev = upload_u16_slice(rt, &sc_vals)?;
    let ref_y = alloc_poisoned_f16(rt, 2 * nu)?;
    let fast_y = alloc_poisoned_f16(rt, 2 * nu)?;

    let w4 = W4a16Kernels::new(cat);
    {
        let list = rt.compute()?;
        w4.w4a16_linear(
            list,
            x_dev.device_addr(),
            qw_dev.device_addr(),
            sc_dev.device_addr(),
            ref_y.device_addr(),
            1,
            n,
            k,
            None,
            None,
            &[],
        )?;
        w4.w4a16_linear(
            list,
            x_dev.device_addr() + (ku * 2) as u64,
            qw_dev.device_addr(),
            sc_dev.device_addr(),
            ref_y.device_addr() + (nu * 2) as u64,
            1,
            n,
            k,
            None,
            None,
            &[],
        )?;
        w4.w4a16_linear(
            list,
            x_dev.device_addr(),
            qw_dev.device_addr(),
            sc_dev.device_addr(),
            fast_y.device_addr(),
            2,
            n,
            k,
            None,
            None,
            &[],
        )?;
        list.synchronize()?;
    }

    let ref_h = download_u16_slice(rt, &ref_y, 2 * nu)?;
    let fast_h = download_u16_slice(rt, &fast_y, 2 * nu)?;
    Ok(evaluate_f16_differential(
        &fast_h,
        &ref_h,
        GPU_DIFF_MAX_ABS_TOL,
        GPU_DIFF_MIN_COS_SIM,
        "w4a16_linear_m2 vs 2x_m1",
    ))
}

/// Verifies `gpu_argmax_f16_2stage` against an exact CPU reference argmax
/// with canary output/scratch poisoning.
pub fn verify_gpu_argmax_f16_2stage(
    rt: &mut L0Runtime,
    cat: &KernelCatalog,
) -> L0Result<OpCorrectnessResult> {
    let vocab = 248_320usize;
    let planted_idx = 173_421usize;
    let mut rng = 0x8ebc_6af0_9c88_c6e3_u64;
    let mut logits_f16: Vec<u16> = (0..vocab)
        .map(|_| f32_to_f16_bits(next_range_f32(&mut rng, -8.0, 8.0)))
        .collect();
    logits_f16[planted_idx] = f32_to_f16_bits(15.5);

    let mut cpu_best_idx = 0usize;
    let mut cpu_best_val = f32::NEG_INFINITY;
    for (idx, &bits) in logits_f16.iter().enumerate() {
        let v = f16_bits_to_f32(bits);
        if v > cpu_best_val {
            cpu_best_val = v;
            cpu_best_idx = idx;
        }
    }

    let logits_dev = upload_u16_slice(rt, &logits_f16)?;
    let out_tok = upload_i32_slice(rt, &[-1i32; 16])?;
    let scratch_vals = alloc_poisoned_f32(rt, 32)?;
    let scratch_idxs = upload_i32_slice(rt, &[-1i32; 32])?;

    let misc = MiscKernels::new(cat);
    {
        let list = rt.compute()?;
        misc.gpu_argmax_f16_2stage(
            list,
            logits_dev.device_addr(),
            out_tok.device_addr(),
            None,
            scratch_vals.device_addr(),
            scratch_idxs.device_addr(),
            1,
            vocab as i32,
            None,
            &[],
        )?;
        list.synchronize()?;
    }

    let gpu_idx = download_i32_slice(rt, &out_tok, 1)?[0];
    let expected = cpu_best_idx as i32;
    let passed = gpu_idx == expected;
    let nan_count = usize::from(gpu_idx < 0);
    let max_abs_diff = if passed {
        0.0
    } else {
        (gpu_idx - expected).abs() as f32
    };
    let cos_sim = if passed { 1.0 } else { 0.0 };
    let note = if passed {
        Some(format!("argmax exact match (idx={gpu_idx})"))
    } else {
        Some(format!("argmax mismatch: gpu={gpu_idx}, cpu={expected}"))
    };

    Ok(OpCorrectnessResult {
        passed,
        nan_count,
        max_abs_diff,
        cos_sim,
        note,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cold_slots_and_align_up_cover_cold_l2_target() {
        assert_eq!(align_up(0, 4096), 0);
        assert_eq!(align_up(1, 4096), 4096);
        assert_eq!(align_up(4096, 4096), 4096);
        assert_eq!(align_up(4097, 4096), 8192);

        let slots = cold_slots_for(1_048_576, 128);
        assert_eq!(slots, 48);
        assert!(slots * 1_048_576 >= COLD_L2_TARGET_BYTES);

        let large_slots = cold_slots_for(64 * 1024 * 1024, 32);
        assert_eq!(large_slots, 2);
    }

    #[test]
    fn percentile_stats_extracts_median_min_and_p90() {
        let mut samples = [15.0, 5.0, 25.0, 10.0, 20.0, 30.0, 35.0, 40.0, 45.0, 50.0];
        let (med, min, p90) = percentile_stats(&mut samples);
        assert!((min - 5.0).abs() < 1e-9);
        assert!((med - 30.0).abs() < 1e-9);
        assert!((p90 - 50.0).abs() < 1e-9);
    }

    #[test]
    fn f16_roundtrip_and_canary_nan_detection() {
        assert!(f16_bits_to_f32(F16_CANARY_NAN).is_nan());
        assert_eq!(f16_bits_to_f32(f32_to_f16_bits(0.0)), 0.0);
        assert!((f16_bits_to_f32(f32_to_f16_bits(1.5)) - 1.5).abs() < 1e-6);
        assert!((f16_bits_to_f32(f32_to_f16_bits(-0.125)) + 0.125).abs() < 1e-6);
        assert!((f16_bits_to_f32(f32_to_f16_bits(15.5)) - 15.5).abs() < 1e-6);
    }

    #[test]
    fn differential_evaluator_catches_nan_canary_and_drift() {
        let reference = vec![0.25_f32, -0.5, 1.0, 0.75];
        let good = vec![0.2505_f32, -0.4995, 1.0005, 0.7495];
        let ok = evaluate_f32_differential(
            &good,
            &reference,
            GPU_DIFF_MAX_ABS_TOL,
            GPU_DIFF_MIN_COS_SIM,
            "good",
        );
        assert!(ok.passed);
        assert_eq!(ok.nan_count, 0);
        assert!(ok.max_abs_diff <= GPU_DIFF_MAX_ABS_TOL);
        assert!(ok.cos_sim >= GPU_DIFF_MIN_COS_SIM);

        let poisoned = vec![0.25_f32, f32::NAN, 1.0, 0.75];
        let bad_nan = evaluate_f32_differential(
            &poisoned,
            &reference,
            GPU_DIFF_MAX_ABS_TOL,
            GPU_DIFF_MIN_COS_SIM,
            "poisoned",
        );
        assert!(!bad_nan.passed);
        assert_eq!(bad_nan.nan_count, 1);

        let drifted = vec![0.25_f32, -0.5, 1.05, 0.75];
        let bad_diff = evaluate_f32_differential(
            &drifted,
            &reference,
            GPU_DIFF_MAX_ABS_TOL,
            GPU_DIFF_MIN_COS_SIM,
            "drifted",
        );
        assert!(!bad_diff.passed);
        assert_eq!(bad_diff.nan_count, 0);
        assert!(bad_diff.max_abs_diff > GPU_DIFF_MAX_ABS_TOL);
    }
}
