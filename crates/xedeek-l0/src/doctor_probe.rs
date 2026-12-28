//! Safe Cold-L2 GPU hardware probe for `xedeek doctor` (`xedeek-l0`).
//!
//! Measures 256 MiB D2D copy bandwidth, 64 MiB PCIe H2D/D2H bandwidth, empty-launch latency floor,
//! and 10 representative Cold-L2 (`>= 48 MiB`) LLM decode operators via `TimestampEventPool`.
//!
//! Enforces `#![forbid(unsafe_code)]`.

#![forbid(unsafe_code)]

use std::time::Instant;

use serde::{Deserialize, Serialize};

use crate::attn_ops::{AttnGateType, AttnKernels, KvQuantMode};
use crate::catalog::{ComputeSink, KernelCatalog};
use crate::cmdlist::{measure_d2d_copy_bandwidth_gb_s, ImmediateList, L0Runtime};
use crate::context::L0Context;
use crate::discovery::resolve_kernel_source_for_arch;
use crate::error::L0Result;
use crate::event::{ticks_delta, ticks_to_ns, Event, TimestampEventPool};
use crate::gdn_ops::GdnKernels;
use crate::hot_kernels::HotKernel;
use crate::launch_args;
use crate::memory::DeviceBuffer;
use crate::misc_ops::MiscKernels;
use crate::moe_ops::MoeKernels;
use crate::pack::pod_abi::{
    Dhc4NormDownSiluParams, GdnRecurrentBatchedParams, Gqa256Params, MoeM1DownAccumParams,
    MoeM1GateUpParams,
};
use crate::unit::KernelUnit;
use crate::w4a16_ops::{TypedResidual, TypedW4a16LinearArgs, W4a16Kernels, W4a16LinearSplitArgs};

/// Cold-L2 rotation pool target (`48 MiB`, `>= 3x` Arc A770's 16 MiB L2 cache).
pub const COLD_L2_TARGET_BYTES: usize = 48 * 1024 * 1024;
/// Device-to-device roofline copy size (`256 MiB`).
pub const D2D_PROBE_BYTES: usize = 256 * 1024 * 1024;
/// PCIe H2D/D2H roofline copy size (`64 MiB`).
pub const PCIE_PROBE_BYTES: usize = 64 * 1024 * 1024;

const ALIGN: usize = 4096;
const DEFAULT_WARMUP: usize = 6;
const DEFAULT_ITERS: usize = 24;

/// IEEE-754 binary16 conversion helpers re-exported from [`xedeek_core::quant`].
pub use xedeek_core::quant::{f16_bits_to_f32, f32_to_f16_bits};
/// Physical bottleneck regime of a probed GPU operator (re-exported from [`xedeek_core::OpRegime`]).
pub use xedeek_core::OpRegime as GpuOpRegime;
/// Shared probe statistics, PRNG, and differential correctness oracle primitives from [`xedeek_core`].
pub use xedeek_core::{
    evaluate_f32_differential, next_range_f32, percentile_stats, splitmix64, OpCorrectnessResult,
};

/// Default maximum absolute difference threshold for GPU FP16 differential correctness checks.
pub const GPU_DIFF_MAX_ABS_TOL: f32 = 2e-3;
/// Default minimum cosine similarity threshold for GPU differential correctness checks.
pub const GPU_DIFF_MIN_COS_SIM: f32 = 0.9999;
/// Quiet IEEE-754 binary16 NaN bit pattern used for Canary output buffer poisoning.
pub const F16_CANARY_NAN: u16 = 0x7E00;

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
    let source = resolve_kernel_source_for_arch(ctx.device_info().expected_device_arch());
    let cat = KernelCatalog::load_from_source(ctx, &source, &KernelUnit::ALL)?;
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
    let d2d_copy_gb_s =
        measure_d2d_copy_bandwidth_gb_s(ctx, D2D_PROBE_BYTES, 12)?.gpu_ts_total_rw_gb_s;
    let (pcie_h2d_gb_s, pcie_d2h_gb_s) = measure_pcie_bw(rt, PCIE_PROBE_BYTES, 8)?;
    let mut r = ProbeRunner {
        rt,
        cat,
        ts_pool: &ts_pool,
        ref_bw: d2d_copy_gb_s,
    };
    let empty_launch_us = r.measure_empty_launch_us()?;
    let ops = [
        r.run_dhc_and_attn_probes()?,
        r.run_gdn_probes()?,
        r.run_moe_and_dense_probes()?,
    ]
    .concat();
    r.rt.enter_idle()?;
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

fn run_sync(
    rt: &mut L0Runtime,
    launch: impl FnOnce(&mut ImmediateList) -> L0Result<()>,
) -> L0Result<()> {
    let list = rt.compute()?;
    launch(list)?;
    list.synchronize()
}

fn alloc_zeroed(rt: &mut L0Runtime, bytes: usize) -> L0Result<DeviceBuffer> {
    let mut buf = rt.alloc_device_aligned(bytes.max(64))?;
    run_sync(rt, |l| l.fill_zero(&mut buf, None, &[]))?;
    Ok(buf)
}

fn alloc_zeros<const N: usize>(
    rt: &mut L0Runtime,
    sizes: [usize; N],
) -> L0Result<[DeviceBuffer; N]> {
    let mut v = Vec::with_capacity(N);
    for s in sizes {
        v.push(alloc_zeroed(rt, s)?);
    }
    Ok(v.try_into()
        .unwrap_or_else(|_| unreachable!("pushed exactly N elements")))
}

fn upload_bytes(rt: &mut L0Runtime, bytes: &[u8]) -> L0Result<DeviceBuffer> {
    let n = bytes.len();
    let mut pinned = rt.alloc_pinned_aligned(n.max(64))?;
    pinned.as_bytes_mut()[..n].copy_from_slice(bytes);
    let mut dev = rt.alloc_device_aligned(n.max(64))?;
    run_sync(rt, |l| l.copy_h2d(&mut dev, &pinned, n, None, &[]))?;
    Ok(dev)
}

trait LePod: Copy {
    const SIZE: usize;
    fn push_le(self, out: &mut Vec<u8>);
    fn read_le(bytes: &[u8]) -> Self;
}

macro_rules! impl_le_pod {
    ($($t:ty),*) => {$(impl LePod for $t {
        const SIZE: usize = core::mem::size_of::<Self>();
        fn push_le(self, out: &mut Vec<u8>) { out.extend_from_slice(&self.to_le_bytes()); }
        fn read_le(b: &[u8]) -> Self { Self::from_le_bytes(b.try_into().expect("chunk size")) }
    })*};
}
impl_le_pod!(u16, u32, i32, f32);

fn upload_slice<T: LePod>(rt: &mut L0Runtime, vals: &[T]) -> L0Result<DeviceBuffer> {
    let mut bytes = Vec::with_capacity(vals.len() * T::SIZE);
    for &v in vals {
        v.push_le(&mut bytes);
    }
    upload_bytes(rt, &bytes)
}

fn upload_fill<T: LePod>(rt: &mut L0Runtime, len: usize, val: T) -> L0Result<DeviceBuffer> {
    upload_slice(rt, &vec![val; len])
}

fn download_slice<T: LePod>(
    rt: &mut L0Runtime,
    dev: &DeviceBuffer,
    elems: usize,
) -> L0Result<Vec<T>> {
    let n = elems * T::SIZE;
    let mut pinned = rt.alloc_pinned_aligned(n.max(64))?;
    run_sync(rt, |l| l.copy_d2h(&mut pinned, dev, n, None, &[]))?;
    Ok(pinned.as_bytes()[..n]
        .chunks_exact(T::SIZE)
        .map(T::read_le)
        .collect())
}

fn measure_pcie_bw(rt: &mut L0Runtime, copy_bytes: usize, iters: usize) -> L0Result<(f64, f64)> {
    let iters = iters.max(1);
    let mut host = rt.alloc_pinned_aligned(copy_bytes)?;
    host.as_bytes_mut().fill(0);
    let mut dev = alloc_zeroed(rt, copy_bytes)?;
    let list = rt.copy()?;
    let mut run_dir = |h2d: bool| -> L0Result<f64> {
        for _ in 0..3 {
            if h2d {
                list.copy_h2d(&mut dev, &host, copy_bytes, None, &[])?;
            } else {
                list.copy_d2h(&mut host, &dev, copy_bytes, None, &[])?;
            }
        }
        list.synchronize()?;
        let mut samples = Vec::with_capacity(iters);
        for _ in 0..iters {
            let t0 = Instant::now();
            if h2d {
                list.copy_h2d(&mut dev, &host, copy_bytes, None, &[])?;
            } else {
                list.copy_d2h(&mut host, &dev, copy_bytes, None, &[])?;
            }
            list.synchronize()?;
            samples.push(t0.elapsed().as_secs_f64() * 1e6);
        }
        let (med, _, _) = percentile_stats(&mut samples);
        Ok(if med > 0.0 {
            (copy_bytes as f64) / (med * 1e3)
        } else {
            0.0
        })
    };
    Ok((run_dir(true)?, run_dir(false)?))
}

struct ColdPool {
    buf: DeviceBuffer,
    slot_stride: usize,
    num_slots: usize,
    pool_bytes: usize,
}

impl ColdPool {
    fn with_offsets<const N: usize>(
        rt: &mut L0Runtime,
        sizes: [usize; N],
        max_slots: usize,
    ) -> L0Result<(Self, [u64; N])> {
        let mut total = 0usize;
        let mut offs = [0u64; N];
        for (i, s) in sizes.into_iter().enumerate() {
            offs[i] = total as u64;
            total = align_up(total + s, ALIGN);
        }
        let slot_stride = align_up(total, ALIGN);
        let num_slots = cold_slots_for(slot_stride, max_slots);
        let pool_bytes = num_slots * slot_stride;
        Ok((
            Self {
                buf: alloc_zeroed(rt, pool_bytes)?,
                slot_stride,
                num_slots,
                pool_bytes,
            },
            offs,
        ))
    }

    fn slot_addr(&self, slot: usize) -> u64 {
        self.buf.device_addr() + (slot * self.slot_stride) as u64
    }
}

#[derive(Clone, Copy)]
struct ProbeMeta(&'static str, &'static str, GpuOpRegime, u64, usize, usize);

#[derive(Clone, Copy)]
struct ColdProbeSpec<const P: usize, const S: usize> {
    category: &'static str,
    name: &'static str,
    regime: GpuOpRegime,
    pool_sizes: [usize; P],
    max_slots: usize,
    scratch_sizes: [usize; S],
    bytes_per_launch: Option<u64>,
    two_stage: bool,
}

const fn cold<const P: usize, const S: usize>(
    category: &'static str,
    name: &'static str,
    pool_sizes: [usize; P],
    scratch_sizes: [usize; S],
) -> ColdProbeSpec<P, S> {
    ColdProbeSpec {
        category,
        name,
        regime: GpuOpRegime::MemoryBandwidth,
        pool_sizes,
        max_slots: 128,
        scratch_sizes,
        bytes_per_launch: None,
        two_stage: false,
    }
}

struct ProbeRunner<'a> {
    rt: &'a mut L0Runtime,
    cat: &'a KernelCatalog,
    ts_pool: &'a TimestampEventPool,
    ref_bw: f64,
}

impl ProbeRunner<'_> {
    fn time_op_core(
        &mut self,
        ProbeMeta(cat, name, regime, bytes_per_launch, num_slots, pool_bytes): ProbeMeta,
        two_stage: bool,
        mut launch: impl FnMut(
            &mut ImmediateList,
            usize,
            Option<&Event>,
            Option<&Event>,
        ) -> L0Result<()>,
    ) -> L0Result<GpuOpProbeSample> {
        let (iters, stride) = (DEFAULT_ITERS, usize::from(two_stage) + 1);
        self.ts_pool.reset_prefix(iters * stride)?;
        let list = self.rt.compute()?;
        for i in 0..DEFAULT_WARMUP {
            launch(list, i % num_slots, None, None)?;
        }
        list.synchronize()?;
        for i in 0..iters {
            let ev1 = self.ts_pool.event(i * stride).expect("ts_pool sized");
            let ev2 = two_stage.then(|| self.ts_pool.event(i * 2 + 1).expect("ts_pool sized"));
            launch(list, (DEFAULT_WARMUP + i) % num_slots, Some(ev1), ev2)?;
        }
        list.synchronize()?;

        let (timer_res, valid_bits) = (self.ts_pool.timer_resolution(), self.ts_pool.valid_bits());
        let mut samples_us = Vec::with_capacity(iters);
        for i in 0..iters {
            let ev1 = self.ts_pool.event(i * stride).expect("ts_pool sized");
            let ev_end = if two_stage {
                self.ts_pool.event(i * 2 + 1).expect("ts_pool sized")
            } else {
                ev1
            };
            ev_end.wait()?;
            let (s_tick, e_tick) = (
                ev1.query_kernel_timestamp_ticks()?.0,
                ev_end.query_kernel_timestamp_ticks()?.1,
            );
            samples_us.push(ticks_to_ns(ticks_delta(s_tick, e_tick, valid_bits), timer_res) / 1e3);
        }

        let (median_us, min_us, p90_us) = percentile_stats(&mut samples_us);
        let achieved_gb_s = if median_us > 0.0 {
            (bytes_per_launch as f64) / (median_us * 1e3)
        } else {
            0.0
        };
        let pct_of_d2d_bw = if self.ref_bw > 0.0 {
            (achieved_gb_s / self.ref_bw) * 100.0
        } else {
            0.0
        };
        Ok(GpuOpProbeSample {
            category: cat.to_owned(),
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

    fn run_cold_probe<const P: usize, const S: usize>(
        &mut self,
        spec: ColdProbeSpec<P, S>,
        mut launch: impl FnMut(
            &mut ImmediateList,
            [u64; P],
            [u64; S],
            Option<&Event>,
            Option<&Event>,
        ) -> L0Result<()>,
    ) -> L0Result<GpuOpProbeSample> {
        let (pool, offs) = ColdPool::with_offsets(self.rt, spec.pool_sizes, spec.max_slots)?;
        let scratch = alloc_zeros(self.rt, spec.scratch_sizes)?;
        let s_addrs = scratch.each_ref().map(DeviceBuffer::device_addr);
        let bytes = spec
            .bytes_per_launch
            .unwrap_or_else(|| spec.pool_sizes.iter().sum::<usize>() as u64);
        let meta = ProbeMeta(
            spec.category,
            spec.name,
            spec.regime,
            bytes,
            pool.num_slots,
            pool.pool_bytes,
        );
        self.time_op_core(meta, spec.two_stage, |l, slot, ev1, ev2| {
            let base = pool.slot_addr(slot);
            launch(l, offs.map(|o| base + o), s_addrs, ev1, ev2)
        })
    }

    fn measure_empty_launch_us(&mut self) -> L0Result<f64> {
        let [st, rids, rwts, hslots, hwts, hcnt] = alloc_zeros(self.rt, [64; 6])?;
        let moe = MoeKernels::new(self.cat);
        let meta = ProbeMeta(
            "roofline",
            "empty_launch",
            GpuOpRegime::LatencyBound,
            64,
            1,
            64,
        );
        let s = self.time_op_core(meta, false, |l, _, ev, _| {
            moe.moe_build_hot_pack_dev(
                l,
                rids.device_addr(),
                rwts.device_addr(),
                None,
                st.device_addr(),
                hslots.device_addr(),
                hwts.device_addr(),
                Some(hcnt.device_addr()),
                1,
                ev,
                &[],
            )
        })?;
        Ok(s.median_us)
    }

    fn run_dhc_and_attn_probes(&mut self) -> L0Result<Vec<GpuOpProbeSample>> {
        let (misc, attn, h) = (MiscKernels::new(self.cat), AttnKernels::new(self.cat), 8192);
        let p_down = [h * 4, 4 * h * 2, 256 * h / 2, 256 * (h / 128) * 2];
        let dhc_down = self.run_cold_probe(
            cold(
                "residual_sampling",
                "dhc_down",
                p_down,
                [h * 2, h * 2, 512, 16],
            ),
            |l,
             [hc_norm_w, inject_w_f16, down_w, down_s],
             [x_hc, out_normed, out_mid_pad, out_post],
             ev,
             _| {
                let p = Dhc4NormDownSiluParams {
                    x_hc,
                    hc_norm_w,
                    inject_w_f16,
                    down_w,
                    down_s,
                    out_normed,
                    out_mid_pad,
                    out_post,
                    hidden: 2048,
                    lowrank: 256,
                    up_k_pad: 256,
                    eps: 1e-6,
                    ..Default::default()
                };
                misc.dhc4_fused_norm_down_silu(l, crate::DhcWeightFormat::W4A16, &p, 1, ev, &[])
            },
        )?;
        let dhc_up = self.run_cold_probe(
            cold(
                "residual_sampling",
                "dhc_up",
                [h * 128, h * 4],
                [512, h * 2, 4096],
            ),
            |l, [up_w, up_s], [mid_pad, hc_normed, out_mixed], ev, _| {
                let args = crate::DhcUpGatedMixArgs {
                    format: crate::DhcWeightFormat::W4A16,
                    mid_pad,
                    hc_normed,
                    up_w,
                    up_s,
                    out_mixed,
                    hidden: 2048,
                    up_k_pad: 256,
                    m: 1,
                };
                misc.dhc4_fused_up_gated_mix(l, &args, ev, &[])
            },
        )?;
        let (pos, kv_len, pages, q_b) = (512i32, 513usize, 513usize.div_ceil(64), 16 * 256 * 2);
        let (kp_b, ks_b) = (pages * 2 * 64 * 256, pages * 2 * 64 * 2);
        let pt = upload_slice(self.rt, &(0..pages as i32).collect::<Vec<_>>())?;
        let s_qsa = [
            q_b,
            q_b,
            q_b,
            AttnKernels::gqa_decode_256_split_scratch_bytes(1, 16),
        ];
        let qsa_b = (kv_len * 2 * (256 * 2 + 4) + 16 * 256 * 6) as u64;
        let mut qsa = self.run_cold_probe(
            ColdProbeSpec {
                regime: GpuOpRegime::LatencyBound,
                bytes_per_launch: Some(qsa_b),
                two_stage: true,
                ..cold(
                    "attention",
                    "qsa_gqa_decode_256_pos512",
                    [kp_b, ks_b, kp_b, ks_b],
                    s_qsa,
                )
            },
            |l, [k_pages, k_scales, v_pages, v_scales], [q_rot, attn_gate, out, sc], ev1, ev2| {
                let p = Gqa256Params {
                    q_rot,
                    attn_gate,
                    k_pages,
                    k_scales,
                    v_pages,
                    v_scales,
                    page_table: pt.device_addr(),
                    out,
                    m: 1,
                    pos_start_imm: pos,
                    n_heads: 16,
                    n_kv_heads: 2,
                    ..Default::default()
                };
                let (g, kv) = (AttnGateType::Sigmoid, KvQuantMode::Q8_0);
                attn.gqa_decode_256_split(l, &p, g, kv, sc, ev1, ev2, &[])
            },
        )?;
        qsa.correctness = Some(verify_qsa_gqa_decode_256_split(self.rt, self.cat, pos)?);
        Ok(vec![dhc_down, dhc_up, qsa])
    }

    fn run_gdn_probes(&mut self) -> L0Result<Vec<GpuOpProbeSample>> {
        let (w4, gdn) = (W4a16Kernels::new(self.cat), GdnKernels::new(self.cat));
        let p_qkv = [12_288 * 2048 / 2, 12_288 * (2048 / 128) * 2];
        let mut gdn_qkv = self.run_cold_probe(
            cold("dense_gemv", "gdn_qkv_z", p_qkv, [4096, 16_384, 8192]),
            |l, [qweight, scales], [x, y0, y1], ev, _| {
                let a = W4a16LinearSplitArgs {
                    x,
                    qweight,
                    scales,
                    y0,
                    n0: 8192,
                    y1,
                    n1: 4096,
                    y2: 0,
                    n2: 0,
                    m: 1,
                    k: 2048,
                };
                w4.w4a16_linear_split(l, &a, ev, &[])
            },
        )?;
        gdn_qkv.correctness = Some(verify_w4a16_linear_m2(self.rt, self.cat)?);

        let state_b = 32 * 128 * 128 * 4;
        let s_rec = [64 * 256, 32 * 256, 64, 64, 128, 128, 512, 32 * 256];
        let mut gdn_rec = self.run_cold_probe(
            ColdProbeSpec {
                regime: GpuOpRegime::ReadWriteSymmetric,
                max_slots: 32,
                bytes_per_launch: Some((2 * state_b) as u64),
                ..cold("ssm_gdn", "gdn_recurrent_m1", [state_b], s_rec)
            },
            |l, [rec_src], [qkv_conv, z, a, b, a_log, dt_bias, norm_w, out], ev, _| {
                let p = GdnRecurrentBatchedParams {
                    qkv_conv,
                    z,
                    a,
                    b,
                    a_log,
                    dt_bias,
                    norm_w,
                    rec_src,
                    out,
                    m: 1,
                    num_v_heads: 32,
                    eps: 1e-6,
                    q_scale: 0.088_388_35,
                    ..Default::default()
                };
                gdn.gdn_recurrent_step(l, &p, 16, AttnGateType::Swish, ev, &[])
            },
        )?;
        gdn_rec.correctness = Some(verify_gdn_recurrent_m2_pingpong(self.rt, self.cat)?);
        Ok(vec![gdn_qkv, gdn_rec])
    }

    fn probe_moe_experts<const S: usize>(
        &mut self,
        name: &'static str,
        qw_b: usize,
        sc_b: usize,
        scratch_sizes: [usize; S],
        mut launch: impl FnMut(
            &mut ImmediateList,
            &MoeKernels<'_>,
            [u64; 3],
            [u64; S],
            Option<&Event>,
        ) -> L0Result<()>,
    ) -> L0Result<GpuOpProbeSample> {
        let num_active = 8usize;
        let bytes_per_launch = (num_active * (qw_b + sc_b)) as u64;
        let num_slots = cold_slots_for(bytes_per_launch as usize, 32);
        let total_e = num_slots * num_active;
        let [qw_pool, sc_pool] = alloc_zeros(self.rt, [total_e * qw_b, total_e * sc_b])?;
        let ids_dev = upload_slice(self.rt, &(0..total_e as i32).collect::<Vec<_>>())?;
        let scratch = alloc_zeros(self.rt, scratch_sizes)?;
        let s_addrs = scratch.each_ref().map(DeviceBuffer::device_addr);
        let moe = MoeKernels::new(self.cat);
        let meta = ProbeMeta(
            "moe",
            name,
            GpuOpRegime::MemoryBandwidth,
            bytes_per_launch,
            num_slots,
            total_e * (qw_b + sc_b),
        );
        self.time_op_core(meta, false, |l, slot, ev, _| {
            let ids = ids_dev.device_addr() + (slot * num_active * 4) as u64;
            launch(
                l,
                &moe,
                [qw_pool.device_addr(), sc_pool.device_addr(), ids],
                s_addrs,
                ev,
            )
        })
    }

    fn run_moe_and_dense_probes(&mut self) -> L0Result<Vec<GpuOpProbeSample>> {
        let (num_active, inter, hidden) = (8i32, 512i32, 2048i32);
        let w3_gu = self.probe_moe_experts(
            "moe_w3_gu",
            ((2 * inter as usize) / 16) * (hidden as usize / 64) * 96 * 4,
            (2 * inter as usize) * (hidden as usize / 64) * 2,
            [hidden as usize * 2, (num_active * inter) as usize * 2],
            |l, moe, [experts_qw, experts_sc, active_expert_ids], [x, out_mid], ev| {
                let p = MoeM1GateUpParams {
                    x,
                    experts_qw,
                    experts_sc,
                    active_expert_ids,
                    out_mid,
                    inter,
                    ..Default::default()
                };
                moe.moe_w3a16_gate_up_swiglu(l, &p, (num_active, hidden), 0, ev, &[])
            },
        )?;
        let w4_dn = self.probe_moe_experts(
            "moe_w4_dn",
            (hidden * inter) as usize / 2,
            (hidden as usize) * (inter as usize / 128) * 2,
            [
                (num_active * inter) as usize * 2,
                hidden as usize * 2,
                num_active as usize * 4,
            ],
            |l,
             moe,
             [experts_qw, experts_sc, active_expert_ids],
             [x_mid, y, active_expert_weights],
             ev| {
                let p = MoeM1DownAccumParams {
                    x_mid,
                    experts_qw,
                    experts_sc,
                    active_expert_ids,
                    active_expert_weights,
                    y,
                    num_active,
                    hidden,
                    inter,
                    ..Default::default()
                };
                moe.moe_w4a16_down_accum(l, &p, 0, ev, &[])
            },
        )?;
        let num_experts = 256i32;
        let router_k = self
            .cat
            .hot_kernel(HotKernel::MoeRouter512TopkStage1 { m_idx: 0 })?;
        let (rw_b, rb_b) = (
            (num_experts * hidden) as usize * 2,
            num_experts as usize * 4,
        );
        let moe_router = self.run_cold_probe(
            cold("moe", "moe_router", [rw_b, rb_b], [hidden as usize * 2, rb_b]),
            |l, [w, bias], [x, logits], ev, _| {
                let a = launch_args![i32: hidden / 32, i32: num_experts, i32: hidden, ptr: w, ptr: x, ptr: logits, ptr: bias];
                l.launch_1d(router_k, 32, ((num_experts + 7) / 8) as u32, &a, ev, &[])
            },
        )?;
        let (num_kg, num_tiles) = (hidden / 128, inter / 16);
        let shared_k = self.cat.hot_kernel(HotKernel::FusedGateUpSiluM1 {
            sk_idx: HotKernel::silu_m1_sk_idx(16).unwrap_or(0),
        })?;
        let p_sh = [(inter * hidden) as usize, 4 * (inter * num_kg) as usize];
        let shared = self.run_cold_probe(
            cold("dense_gemv", "shared_expert", p_sh, [hidden as usize * 2, inter as usize * 2]),
            |l, [qw, sc], [x, out_mid], ev, _| {
                let a = launch_args![i32: num_kg, i32: num_tiles, ptr: x, ptr: qw, ptr: sc, ptr: out_mid];
                l.launch_1d(shared_k, 16, num_tiles as u32, &a, ev, &[])
            },
        )?;
        let (vocab, misc) = (248_320i32, MiscKernels::new(self.cat));
        let mut lm_head = self.run_cold_probe(
            cold(
                "residual_sampling",
                "lm_head_argmax",
                [vocab as usize * 2],
                [64, 128, 128],
            ),
            |l, [logits], [out_tok, sv, si], ev, _| {
                misc.gpu_argmax_f16_2stage(l, logits, out_tok, None, sv, si, 1, vocab, ev, &[])
            },
        )?;
        lm_head.correctness = Some(verify_gpu_argmax_f16_2stage(self.rt, self.cat)?);
        Ok(vec![w3_gu, w4_dn, moe_router, shared, lm_head])
    }
}

// ============================================================================
// Layer 2A: GPU Canary NaN Output Poisoning + Differential Correctness Oracles
// ============================================================================

struct ProbeRng(u64);

impl ProbeRng {
    fn range_vec<T>(&mut self, len: usize, lo: f32, hi: f32, map: fn(f32) -> T) -> Vec<T> {
        (0..len)
            .map(|_| map(next_range_f32(&mut self.0, lo, hi)))
            .collect()
    }

    fn upload_range<T: LePod>(
        &mut self,
        rt: &mut L0Runtime,
        len: usize,
        lo: f32,
        hi: f32,
        map: fn(f32) -> T,
    ) -> L0Result<DeviceBuffer> {
        upload_slice(rt, &self.range_vec(len, lo, hi, map))
    }

    fn upload_bytes(&mut self, rt: &mut L0Runtime, len: usize) -> L0Result<DeviceBuffer> {
        let mut out = vec![0u8; len];
        for c in out.chunks_mut(8) {
            c.copy_from_slice(&splitmix64(&mut self.0).to_le_bytes()[..c.len()]);
        }
        upload_bytes(rt, &out)
    }
}

fn diff_f16(
    rt: &mut L0Runtime,
    fast: &DeviceBuffer,
    ref_buf: &DeviceBuffer,
    elems: usize,
    label: &str,
) -> L0Result<OpCorrectnessResult> {
    Ok(evaluate_f16_differential(
        &download_slice::<u16>(rt, fast, elems)?,
        &download_slice::<u16>(rt, ref_buf, elems)?,
        GPU_DIFF_MAX_ABS_TOL,
        GPU_DIFF_MIN_COS_SIM,
        label,
    ))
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

/// Verifies `gdn_recurrent_m2_pingpong` against 2x sequential `gdn_recurrent_step(m=1)`
/// using deterministic SplitMix64 inputs and `NaN` canary output/state poisoning.
pub fn verify_gdn_recurrent_m2_pingpong(
    rt: &mut L0Runtime,
    cat: &KernelCatalog,
) -> L0Result<OpCorrectnessResult> {
    let (nk, nv) = (16i32, 32i32);
    let (qkv_stride, v_dim, state_elems) = (
        ((2 * nk + nv) as usize) * 128,
        (nv as usize) * 128,
        (nv as usize) * 128 * 128,
    );
    let (mut rng, f16, id) = (
        ProbeRng(0x6d2b_79f5_1a3c_4e79_u64),
        f32_to_f16_bits,
        std::convert::identity,
    );
    let qkv_dev = rng.upload_range(rt, 2 * qkv_stride, -0.5, 0.5, f16)?;
    let z_dev = rng.upload_range(rt, 2 * v_dim, -0.5, 0.5, f16)?;
    let a_dev = rng.upload_range(rt, 2 * nv as usize, -0.5, 0.5, f16)?;
    let b_dev = rng.upload_range(rt, 2 * nv as usize, -0.5, 0.5, f16)?;
    let a_log_dev = rng.upload_range(rt, nv as usize, -2.0, -0.1, id)?;
    let dt_bias_dev = rng.upload_range(rt, nv as usize, -0.5, 0.5, id)?;
    let norm_w_dev = rng.upload_range(rt, 128, 0.5, 1.5, id)?;
    let init_state = rng.range_vec(state_elems, -0.25, 0.25, id);
    let (ref_state, ref_out, ping_cur, ping_spec, fast_out) = (
        upload_slice(rt, &init_state)?,
        upload_fill(rt, 2 * v_dim, F16_CANARY_NAN)?,
        upload_slice(rt, &init_state)?,
        upload_fill(rt, state_elems, f32::NAN)?,
        upload_fill(rt, 2 * v_dim, F16_CANARY_NAN)?,
    );
    let base = GdnRecurrentBatchedParams {
        qkv_conv: qkv_dev.device_addr(),
        z: z_dev.device_addr(),
        a: a_dev.device_addr(),
        b: b_dev.device_addr(),
        a_log: a_log_dev.device_addr(),
        dt_bias: dt_bias_dev.device_addr(),
        norm_w: norm_w_dev.device_addr(),
        rec_src: ping_cur.device_addr(),
        rec_dst: ping_spec.device_addr(),
        out: fast_out.device_addr(),
        m: 2,
        num_v_heads: nv,
        eps: 1e-6,
        q_scale: 0.088_388_35,
        ..Default::default()
    };
    let gdn = GdnKernels::new(cat);
    run_sync(rt, |list| {
        for step in 0..2u64 {
            let p = GdnRecurrentBatchedParams {
                qkv_conv: base.qkv_conv + step * (qkv_stride * 2) as u64,
                z: base.z + step * (v_dim * 2) as u64,
                a: base.a + step * (nv as usize * 2) as u64,
                b: base.b + step * (nv as usize * 2) as u64,
                rec_src: ref_state.device_addr(),
                out: ref_out.device_addr() + step * (v_dim * 2) as u64,
                m: 1,
                ..base
            };
            gdn.gdn_recurrent_step(list, &p, nk, AttnGateType::Swish, None, &[])?;
        }
        gdn.gdn_recurrent_m2_pingpong(list, &base, nk, AttnGateType::Swish, None, &[])
    })?;
    let out_res = diff_f16(
        rt,
        &fast_out,
        &ref_out,
        2 * v_dim,
        "gdn_m2_pingpong_out vs 2x_m1",
    )?;
    let st_res = evaluate_f32_differential(
        &download_slice::<f32>(rt, &ping_spec, state_elems)?,
        &download_slice::<f32>(rt, &ref_state, state_elems)?,
        GPU_DIFF_MAX_ABS_TOL,
        GPU_DIFF_MIN_COS_SIM,
        "gdn_m2_pingpong_state vs 2x_m1",
    );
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
        nan_count: out_res.nan_count + st_res.nan_count,
        max_abs_diff: out_res.max_abs_diff.max(st_res.max_abs_diff),
        cos_sim: out_res.cos_sim.min(st_res.cos_sim),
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
    let (n_heads, n_kv, head_dim, page_tokens) = (16i32, 2i32, 256usize, 64usize);
    let pages = ((pos + 1) as usize).div_ceil(page_tokens);
    let (q_elems, kv_page_elems, kv_scale_elems) = (
        (n_heads as usize) * head_dim,
        pages * 2 * page_tokens * head_dim,
        pages * 2 * page_tokens,
    );
    let mut rng = ProbeRng(0xa076_1d64_78bd_642f_u64);
    let q_dev = rng.upload_range(rt, q_elems, -0.5, 0.5, f32_to_f16_bits)?;
    let gate_dev = rng.upload_range(rt, q_elems, -1.0, 1.0, f32_to_f16_bits)?;
    let kp_dev = rng.upload_bytes(rt, kv_page_elems)?;
    let vp_dev = rng.upload_bytes(rt, kv_page_elems)?;
    let ks_dev = rng.upload_range(rt, kv_scale_elems, 0.005, 0.02, f32_to_f16_bits)?;
    let vs_dev = rng.upload_range(rt, kv_scale_elems, 0.005, 0.02, f32_to_f16_bits)?;
    let pt_dev = upload_slice(rt, &(0..pages as i32).collect::<Vec<_>>())?;
    let (ref_out, fast_out) = (
        upload_fill(rt, q_elems, F16_CANARY_NAN)?,
        upload_fill(rt, q_elems, F16_CANARY_NAN)?,
    );
    let scratch_elems = AttnKernels::gqa_decode_256_split_scratch_bytes(1, n_heads as usize) / 4;
    let split_scratch = upload_fill(rt, scratch_elems, f32::NAN)?;

    let attn = AttnKernels::new(cat);
    let base = Gqa256Params {
        q_rot: q_dev.device_addr(),
        attn_gate: gate_dev.device_addr(),
        k_pages: kp_dev.device_addr(),
        k_scales: ks_dev.device_addr(),
        v_pages: vp_dev.device_addr(),
        v_scales: vs_dev.device_addr(),
        page_table: pt_dev.device_addr(),
        out: ref_out.device_addr(),
        m: 1,
        pos_start_imm: pos,
        n_heads,
        n_kv_heads: n_kv,
        ..Default::default()
    };
    run_sync(rt, |list| {
        attn.gqa_decode_256(
            list,
            &base,
            AttnGateType::Sigmoid,
            KvQuantMode::Q8_0,
            None,
            &[],
        )?;
        let split = Gqa256Params {
            out: fast_out.device_addr(),
            ..base
        };
        attn.gqa_decode_256_split(
            list,
            &split,
            AttnGateType::Sigmoid,
            KvQuantMode::Q8_0,
            split_scratch.device_addr(),
            None,
            None,
            &[],
        )
    })?;
    diff_f16(
        rt,
        &fast_out,
        &ref_out,
        q_elems,
        "gqa_decode_256_split vs single_stage",
    )
}

/// Verifies `w4a16_linear` (`M=2` Dual-Row) against 2x `M=1` `w4a16_linear`
/// using deterministic SplitMix64 inputs and `NaN` canary output poisoning.
pub fn verify_w4a16_linear_m2(
    rt: &mut L0Runtime,
    cat: &KernelCatalog,
) -> L0Result<OpCorrectnessResult> {
    let (n, k, nu, ku) = (2048i32, 2048i32, 2048usize, 2048usize);
    let mut rng = ProbeRng(0xe703_7ed1_a0b4_28db_u64);
    let x_dev = rng.upload_range(rt, 2 * ku, -0.5, 0.5, f32_to_f16_bits)?;
    let qw_dev = upload_slice(
        rt,
        &(0..(nu * ku) / 8)
            .map(|_| splitmix64(&mut rng.0) as u32)
            .collect::<Vec<_>>(),
    )?;
    let sc_dev = rng.upload_range(rt, nu * (ku / 128), 0.004, 0.016, f32_to_f16_bits)?;
    let (mut ref_y, mut fast_y) = (
        upload_fill(rt, 2 * nu, F16_CANARY_NAN)?,
        upload_fill(rt, 2 * nu, F16_CANARY_NAN)?,
    );
    let w4 = W4a16Kernels::new(cat);
    run_sync(rt, |list| {
        let (x_ref, qweight, scales) = (
            x_dev.as_typed_ref::<u16>()?,
            qw_dev.as_typed_ref::<u32>()?,
            sc_dev.as_typed_ref::<u16>()?,
        );
        let run = |l: &mut ImmediateList, x, y, m| {
            let a = TypedW4a16LinearArgs {
                x,
                qweight,
                scales,
                y,
                m,
                n,
                k,
                residual: TypedResidual::None,
            };
            w4.w4a16_linear(l, a, None, &[])
        };
        let (ref_y0, ref_y1) = ref_y.as_typed_mut::<u16>()?.into_split_at_mut(nu)?;
        run(list, x_ref.subslice(0, ku)?, ref_y0, 1)?;
        run(list, x_ref.subslice(ku, ku)?, ref_y1, 1)?;
        run(list, x_ref, fast_y.as_typed_mut::<u16>()?, 2)
    })?;
    diff_f16(rt, &fast_y, &ref_y, 2 * nu, "w4a16_linear_m2 vs 2x_m1")
}

/// Verifies `gpu_argmax_f16_2stage` against an exact CPU reference argmax
/// with canary output/scratch poisoning.
pub fn verify_gpu_argmax_f16_2stage(
    rt: &mut L0Runtime,
    cat: &KernelCatalog,
) -> L0Result<OpCorrectnessResult> {
    let vocab = 248_320usize;
    let mut rng = ProbeRng(0x8ebc_6af0_9c88_c6e3_u64);
    let mut logits_f16 = rng.range_vec(vocab, -8.0, 8.0, f32_to_f16_bits);
    logits_f16[173_421] = f32_to_f16_bits(15.5);
    let expected = logits_f16
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| f16_bits_to_f32(**a).total_cmp(&f16_bits_to_f32(**b)))
        .map_or(0, |(idx, _)| idx as i32);

    let (logits_dev, out_tok, scratch_vals, scratch_idxs) = (
        upload_slice(rt, &logits_f16)?,
        upload_fill(rt, 16, -1i32)?,
        upload_fill(rt, 32, f32::NAN)?,
        upload_fill(rt, 32, -1i32)?,
    );
    let misc = MiscKernels::new(cat);
    run_sync(rt, |l| {
        misc.gpu_argmax_f16_2stage(
            l,
            logits_dev.device_addr(),
            out_tok.device_addr(),
            None,
            scratch_vals.device_addr(),
            scratch_idxs.device_addr(),
            1,
            vocab as i32,
            None,
            &[],
        )
    })?;
    let gpu_idx = download_slice::<i32>(rt, &out_tok, 1)?[0];
    let passed = gpu_idx == expected;
    Ok(OpCorrectnessResult {
        passed,
        nan_count: usize::from(gpu_idx < 0),
        max_abs_diff: if passed {
            0.0
        } else {
            (gpu_idx - expected).abs() as f32
        },
        cos_sim: if passed { 1.0 } else { 0.0 },
        note: Some(if passed {
            format!("argmax exact match (idx={gpu_idx})")
        } else {
            format!("argmax mismatch: gpu={gpu_idx}, cpu={expected}")
        }),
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
        assert_eq!(cold_slots_for(64 * 1024 * 1024, 32), 2);
    }

    #[test]
    fn f16_roundtrip_and_canary_nan_detection() {
        assert!(f16_bits_to_f32(F16_CANARY_NAN).is_nan());
        assert_eq!(f16_bits_to_f32(f32_to_f16_bits(0.0)), 0.0);
        assert!((f16_bits_to_f32(f32_to_f16_bits(1.5)) - 1.5).abs() < 1e-6);
        assert!((f16_bits_to_f32(f32_to_f16_bits(-0.125)) + 0.125).abs() < 1e-6);
        assert!((f16_bits_to_f32(f32_to_f16_bits(15.5)) - 15.5).abs() < 1e-6);
    }
}
