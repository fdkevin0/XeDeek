//! Safe Cold-L2 GPU hardware probe for `xedeek doctor` (`xedeek-l0`).
//!
//! Measures 256 MiB D2D copy bandwidth, 64 MiB PCIe H2D/D2H bandwidth, empty-launch latency floor,
//! and 10 representative Cold-L2 (`>= 48 MiB`) LLM decode operators via `TimestampEventPool`.
//!
//! Enforces `#![forbid(unsafe_code)]`.

#![forbid(unsafe_code)]

use std::time::Instant;

use serde::{Deserialize, Serialize};

use crate::attn_ops::{AttnGateType, AttnKernels, GqaDecode256Args, PagedKvBufs};
use crate::catalog::{ComputeSink, KernelCatalog};
use crate::cmdlist::{measure_d2d_copy_bandwidth_gb_s, ImmediateList, L0Runtime};
use crate::context::L0Context;
use crate::error::L0Result;
use crate::event::{ticks_delta, ticks_to_ns, Event, TimestampEventPool};
use crate::gdn_ops::{GdnKernels, GdnRecurrentArgs};
use crate::hot_kernels::HotKernel;
use crate::launch_args;
use crate::memory::DeviceBuffer;
use crate::misc_ops::MiscKernels;
use crate::moe_ops::{MoeKernels, MoeW3a16GateUpArgs, MoeW4a16DownAccumArgs};
use crate::unit::resolve_kernels_path_for_arch;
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
    let ops = vec![
        r.probe_dhc_down()?,
        r.probe_dhc_up()?,
        r.probe_qsa_gqa_decode_256_pos512()?,
        r.probe_gdn_qkv_z()?,
        r.probe_gdn_recurrent_m1()?,
        r.probe_moe_w3_gu()?,
        r.probe_moe_w4_dn()?,
        r.probe_moe_router()?,
        r.probe_shared_expert()?,
        r.probe_lm_head_argmax()?,
    ];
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

fn alloc_zeroed(rt: &mut L0Runtime, bytes: usize) -> L0Result<DeviceBuffer> {
    let mut buf = rt.alloc_device_aligned(bytes.max(64))?;
    let list = rt.compute()?;
    list.fill_zero(&mut buf, None, &[])?;
    list.synchronize()?;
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
    match v.try_into() {
        Ok(arr) => Ok(arr),
        Err(_) => unreachable!("pushed exactly N elements"),
    }
}

fn upload_bytes(rt: &mut L0Runtime, bytes: &[u8]) -> L0Result<DeviceBuffer> {
    let n = bytes.len();
    let mut pinned = rt.alloc_pinned_aligned(n.max(64))?;
    pinned.as_bytes_mut()[..n].copy_from_slice(bytes);
    let mut dev = rt.alloc_device_aligned(n.max(64))?;
    let list = rt.compute()?;
    list.copy_h2d(&mut dev, &pinned, n, None, &[])?;
    list.synchronize()?;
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

fn download_slice<T: LePod>(
    rt: &mut L0Runtime,
    dev: &DeviceBuffer,
    elems: usize,
) -> L0Result<Vec<T>> {
    let n = elems * T::SIZE;
    let mut pinned = rt.alloc_pinned_aligned(n.max(64))?;
    let list = rt.compute()?;
    list.copy_d2h(&mut pinned, dev, n, None, &[])?;
    list.synchronize()?;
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
        let mut copy_once = |list: &mut ImmediateList| {
            if h2d {
                list.copy_h2d(&mut dev, &host, copy_bytes, None, &[])
            } else {
                list.copy_d2h(&mut host, &dev, copy_bytes, None, &[])
            }
        };
        for _ in 0..3 {
            copy_once(list)?;
        }
        list.synchronize()?;
        let mut samples = Vec::with_capacity(iters);
        for _ in 0..iters {
            let t0 = Instant::now();
            copy_once(list)?;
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
    fn alloc(rt: &mut L0Runtime, slot_bytes: usize, max_slots: usize) -> L0Result<Self> {
        let slot_stride = align_up(slot_bytes, ALIGN);
        let num_slots = cold_slots_for(slot_stride, max_slots);
        let pool_bytes = num_slots * slot_stride;
        Ok(Self {
            buf: alloc_zeroed(rt, pool_bytes)?,
            slot_stride,
            num_slots,
            pool_bytes,
        })
    }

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
        Ok((Self::alloc(rt, total, max_slots)?, offs))
    }

    fn slot_addr(&self, slot: usize) -> u64 {
        self.buf.device_addr() + (slot * self.slot_stride) as u64
    }
}

#[derive(Clone, Copy)]
struct ProbeMeta {
    category: &'static str,
    name: &'static str,
    regime: GpuOpRegime,
    bytes_per_launch: u64,
    num_slots: usize,
    pool_bytes: usize,
}

impl ProbeMeta {
    const fn from_pool(
        category: &'static str,
        name: &'static str,
        regime: GpuOpRegime,
        bytes_per_launch: u64,
        pool: &ColdPool,
    ) -> Self {
        Self {
            category,
            name,
            regime,
            bytes_per_launch,
            num_slots: pool.num_slots,
            pool_bytes: pool.pool_bytes,
        }
    }
}

struct ProbeRunner<'a> {
    rt: &'a mut L0Runtime,
    cat: &'a KernelCatalog,
    ts_pool: &'a TimestampEventPool,
    ref_bw: f64,
}

impl ProbeRunner<'_> {
    fn time_op(
        &mut self,
        meta: ProbeMeta,
        mut launch: impl FnMut(&mut ImmediateList, usize, Option<&Event>) -> L0Result<()>,
    ) -> L0Result<GpuOpProbeSample> {
        self.time_op_core(meta, false, |l, s, ev1, _| launch(l, s, ev1))
    }

    fn time_op_2stage(
        &mut self,
        meta: ProbeMeta,
        launch: impl FnMut(&mut ImmediateList, usize, Option<&Event>, Option<&Event>) -> L0Result<()>,
    ) -> L0Result<GpuOpProbeSample> {
        self.time_op_core(meta, true, launch)
    }

    fn time_op_core(
        &mut self,
        meta: ProbeMeta,
        two_stage: bool,
        mut launch: impl FnMut(
            &mut ImmediateList,
            usize,
            Option<&Event>,
            Option<&Event>,
        ) -> L0Result<()>,
    ) -> L0Result<GpuOpProbeSample> {
        let (iters, stride) = (DEFAULT_ITERS, if two_stage { 2 } else { 1 });
        self.ts_pool.reset_prefix(iters * stride)?;
        let list = self.rt.compute()?;
        for i in 0..DEFAULT_WARMUP {
            launch(list, i % meta.num_slots, None, None)?;
        }
        list.synchronize()?;
        for i in 0..iters {
            let ev1 = self.ts_pool.event(i * stride).expect("ts_pool sized");
            let ev2 = two_stage.then(|| self.ts_pool.event(i * 2 + 1).expect("ts_pool sized"));
            launch(list, (DEFAULT_WARMUP + i) % meta.num_slots, Some(ev1), ev2)?;
        }
        list.synchronize()?;

        let (timer_res, valid_bits) = (self.ts_pool.timer_resolution(), self.ts_pool.valid_bits());
        let mut samples_us = Vec::with_capacity(iters);
        for i in 0..iters {
            let ev1 = self.ts_pool.event(i * stride).expect("ts_pool sized");
            let (s_tick, e_tick) = if two_stage {
                let ev2 = self.ts_pool.event(i * 2 + 1).expect("ts_pool sized");
                ev2.wait()?;
                (
                    ev1.query_kernel_timestamp_ticks()?.0,
                    ev2.query_kernel_timestamp_ticks()?.1,
                )
            } else {
                ev1.wait()?;
                ev1.query_kernel_timestamp_ticks()?
            };
            samples_us.push(ticks_to_ns(ticks_delta(s_tick, e_tick, valid_bits), timer_res) / 1e3);
        }

        let (median_us, min_us, p90_us) = percentile_stats(&mut samples_us);
        let achieved_gb_s = if median_us > 0.0 {
            (meta.bytes_per_launch as f64) / (median_us * 1e3)
        } else {
            0.0
        };
        let pct_of_d2d_bw = if self.ref_bw > 0.0 {
            (achieved_gb_s / self.ref_bw) * 100.0
        } else {
            0.0
        };
        Ok(GpuOpProbeSample {
            category: meta.category.to_owned(),
            name: meta.name.to_owned(),
            regime: meta.regime,
            bytes_per_launch: meta.bytes_per_launch,
            num_slots: meta.num_slots,
            pool_mib: (meta.pool_bytes as f64) / (1024.0 * 1024.0),
            median_us,
            min_us,
            p90_us,
            achieved_gb_s,
            pct_of_d2d_bw,
            correctness: None,
        })
    }

    fn measure_empty_launch_us(&mut self) -> L0Result<f64> {
        let [st, rids, rwts, hslots, hwts, hcnt] = alloc_zeros(self.rt, [64; 6])?;
        let moe = MoeKernels::new(self.cat);
        let meta = ProbeMeta {
            category: "roofline",
            name: "empty_launch",
            regime: GpuOpRegime::LatencyBound,
            bytes_per_launch: 64,
            num_slots: 1,
            pool_bytes: 64,
        };
        Ok(self
            .time_op(meta, |l, _, ev| {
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
            })?
            .median_us)
    }

    fn probe_dhc_down(&mut self) -> L0Result<GpuOpProbeSample> {
        let (hidden, lowrank, up_k_pad, hc_h) = (2048i32, 256i32, 256i32, 8192usize);
        let (norm_b, inj_b, w_b, s_b) = (
            hc_h * 4,
            4 * hc_h * 2,
            256 * hc_h / 2,
            256 * (hc_h / 128) * 2,
        );
        let (pool, [off_norm, off_inj, off_w, off_s]) =
            ColdPool::with_offsets(self.rt, [norm_b, inj_b, w_b, s_b], 128)?;
        let [x_hc, out_normed, out_mid, out_post] =
            alloc_zeros(self.rt, [hc_h * 2, hc_h * 2, 512, 16])?;
        let misc = MiscKernels::new(self.cat);
        let meta = ProbeMeta::from_pool(
            "residual_sampling",
            "dhc_down",
            GpuOpRegime::MemoryBandwidth,
            (norm_b + inj_b + w_b + s_b) as u64,
            &pool,
        );
        self.time_op(meta, |l, slot, ev| {
            let b = pool.slot_addr(slot);
            misc.dhc4_fused_norm_down_silu(
                l,
                &crate::DhcNormDownSiluArgs {
                    format: crate::DhcWeightFormat::W4A16,
                    x_hc: x_hc.device_addr(),
                    hc_norm_w: b + off_norm,
                    inject_w_f16: Some(b + off_inj),
                    down_w: b + off_w,
                    down_s: b + off_s,
                    out_normed: out_normed.device_addr(),
                    out_mid_pad: out_mid.device_addr(),
                    out_post: Some(out_post.device_addr()),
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
        })
    }

    fn probe_dhc_up(&mut self) -> L0Result<GpuOpProbeSample> {
        let (hidden, up_k_pad, hc_h) = (2048i32, 256i32, 8192usize);
        let (w_b, s_b) = (hc_h * 128, hc_h * 4);
        let (pool, [off_w, off_s]) = ColdPool::with_offsets(self.rt, [w_b, s_b], 128)?;
        let [mid, normed, out] = alloc_zeros(self.rt, [512, hc_h * 2, 4096])?;
        let misc = MiscKernels::new(self.cat);
        let meta = ProbeMeta::from_pool(
            "residual_sampling",
            "dhc_up",
            GpuOpRegime::MemoryBandwidth,
            (w_b + s_b) as u64,
            &pool,
        );
        self.time_op(meta, |l, slot, ev| {
            let b = pool.slot_addr(slot);
            misc.dhc4_fused_up_gated_mix(
                l,
                &crate::DhcUpGatedMixArgs {
                    format: crate::DhcWeightFormat::W4A16,
                    mid_pad: mid.device_addr(),
                    hc_normed: normed.device_addr(),
                    up_w: b + off_w,
                    up_s: b + off_s,
                    out_mixed: out.device_addr(),
                    hidden,
                    up_k_pad,
                    m: 1,
                },
                ev,
                &[],
            )
        })
    }

    fn probe_qsa_gqa_decode_256_pos512(&mut self) -> L0Result<GpuOpProbeSample> {
        let (n_heads, n_kv, head_dim, page_tokens, pos) = (16i32, 2i32, 256usize, 64usize, 512i32);
        let kv_len = (pos + 1) as usize;
        let pages = kv_len.div_ceil(page_tokens);
        let (kp_b, ks_b) = (
            pages * 2 * page_tokens * head_dim,
            pages * 2 * page_tokens * 2,
        );
        let (pool, [off_kp, off_ks, off_vp, off_vs]) =
            ColdPool::with_offsets(self.rt, [kp_b, ks_b, kp_b, ks_b], 128)?;
        let q_b = (n_heads as usize) * head_dim * 2;
        let [q_rot, gate, out, scratch] = alloc_zeros(
            self.rt,
            [
                q_b,
                q_b,
                q_b,
                AttnKernels::gqa_decode_256_split_scratch_bytes(1, n_heads as usize),
            ],
        )?;
        let pt = upload_slice(self.rt, &(0..pages as i32).collect::<Vec<_>>())?;
        let attn = AttnKernels::new(self.cat);
        let meta = ProbeMeta::from_pool(
            "attention",
            "qsa_gqa_decode_256_pos512",
            GpuOpRegime::MemoryBandwidth,
            (kv_len * 2 * (head_dim * 2 + 4) + (n_heads as usize) * head_dim * 6) as u64,
            &pool,
        );
        let mut sample = self.time_op_2stage(meta, |l, slot, ev1, ev2| {
            let b = pool.slot_addr(slot);
            attn.gqa_decode_256_split(
                l,
                &GqaDecode256Args {
                    q_rot: q_rot.device_addr(),
                    attn_gate: Some(gate.device_addr()),
                    kv: PagedKvBufs {
                        k_pages: b + off_kp,
                        k_scales: b + off_ks,
                        v_pages: b + off_vp,
                        v_scales: b + off_vs,
                        page_table: pt.device_addr(),
                    },
                    attn_out: out.device_addr(),
                    m: 1,
                    pos_start_imm: pos,
                    pos_start_dev: None,
                    n_heads,
                    n_kv_heads: n_kv,
                    gate_type: AttnGateType::Sigmoid,
                },
                scratch.device_addr(),
                ev1,
                ev2,
                &[],
            )
        })?;
        sample.correctness = Some(verify_qsa_gqa_decode_256_split(self.rt, self.cat, pos)?);
        Ok(sample)
    }

    fn probe_gdn_qkv_z(&mut self) -> L0Result<GpuOpProbeSample> {
        let (n0, n1, k) = (8192i32, 4096i32, 2048i32);
        let (n, ku) = ((n0 + n1) as usize, k as usize);
        let (qw_b, sc_b) = (n * ku / 2, n * (ku / 128) * 2);
        let (pool, [off_qw, off_s]) = ColdPool::with_offsets(self.rt, [qw_b, sc_b], 128)?;
        let [x, y0, y1] = alloc_zeros(self.rt, [ku * 2, (n0 as usize) * 2, (n1 as usize) * 2])?;
        let w4 = W4a16Kernels::new(self.cat);
        let meta = ProbeMeta::from_pool(
            "dense_gemv",
            "gdn_qkv_z",
            GpuOpRegime::MemoryBandwidth,
            (qw_b + sc_b) as u64,
            &pool,
        );
        let mut sample = self.time_op(meta, |l, slot, ev| {
            let b = pool.slot_addr(slot);
            w4.w4a16_linear_split(
                l,
                &W4a16LinearSplitArgs {
                    x: x.device_addr(),
                    qweight: b + off_qw,
                    scales: b + off_s,
                    y0: y0.device_addr(),
                    n0,
                    y1: y1.device_addr(),
                    n1,
                    y2: 0,
                    n2: 0,
                    m: 1,
                    k,
                },
                ev,
                &[],
            )
        })?;
        sample.correctness = Some(verify_w4a16_linear_m2(self.rt, self.cat)?);
        Ok(sample)
    }

    fn probe_gdn_recurrent_m1(&mut self) -> L0Result<GpuOpProbeSample> {
        let (nk, nv) = (16i32, 32i32);
        let state_b = (nv as usize) * 128 * 128 * 4;
        let pool = ColdPool::alloc(self.rt, state_b, 32)?;
        let [qc, z, a, b, al, db, nw, out] = alloc_zeros(
            self.rt,
            [
                ((2 * nk + nv) as usize) * 256,
                (nv as usize) * 256,
                (nv as usize) * 2,
                (nv as usize) * 2,
                (nv as usize) * 4,
                (nv as usize) * 4,
                512,
                (nv as usize) * 256,
            ],
        )?;
        let gdn = GdnKernels::new(self.cat);
        let meta = ProbeMeta::from_pool(
            "ssm_gdn",
            "gdn_recurrent_m1",
            GpuOpRegime::ReadWriteSymmetric,
            (2 * state_b) as u64,
            &pool,
        );
        let mut sample = self.time_op(meta, |l, slot, ev| {
            gdn.gdn_recurrent_step(
                l,
                &GdnRecurrentArgs {
                    qkv_conv: qc.device_addr(),
                    z: Some(z.device_addr()),
                    a: a.device_addr(),
                    b: b.device_addr(),
                    a_log: al.device_addr(),
                    dt_bias: db.device_addr(),
                    norm_w: nw.device_addr(),
                    rec_state: pool.slot_addr(slot),
                    out: out.device_addr(),
                    m: 1,
                    num_k_heads: nk,
                    num_v_heads: nv,
                    eps: 1e-6,
                    q_scale: 0.088_388_35,
                    gate_type: AttnGateType::Swish,
                },
                ev,
                &[],
            )
        })?;
        sample.correctness = Some(verify_gdn_recurrent_m2_pingpong(self.rt, self.cat)?);
        Ok(sample)
    }

    fn probe_moe_experts(
        &mut self,
        name: &'static str,
        qw_b: usize,
        sc_b: usize,
        mut launch: impl FnMut(
            &mut ImmediateList,
            &MoeKernels<'_>,
            u64,
            u64,
            u64,
            Option<&Event>,
        ) -> L0Result<()>,
    ) -> L0Result<GpuOpProbeSample> {
        let num_active = 8usize;
        let bytes_per_launch = (num_active * (qw_b + sc_b)) as u64;
        let num_slots = cold_slots_for(bytes_per_launch as usize, 32);
        let total_e = num_slots * num_active;
        let [qw_pool, sc_pool] = alloc_zeros(self.rt, [total_e * qw_b, total_e * sc_b])?;
        let ids_dev = upload_slice(self.rt, &(0..total_e as i32).collect::<Vec<_>>())?;
        let moe = MoeKernels::new(self.cat);
        let meta = ProbeMeta {
            category: "moe",
            name,
            regime: GpuOpRegime::MemoryBandwidth,
            bytes_per_launch,
            num_slots,
            pool_bytes: total_e * (qw_b + sc_b),
        };
        self.time_op(meta, |l, slot, ev| {
            let ids = ids_dev.device_addr() + (slot * num_active * 4) as u64;
            launch(
                l,
                &moe,
                qw_pool.device_addr(),
                sc_pool.device_addr(),
                ids,
                ev,
            )
        })
    }

    fn probe_moe_w3_gu(&mut self) -> L0Result<GpuOpProbeSample> {
        let (num_active, inter, hidden) = (8i32, 512i32, 2048i32);
        let num_kg = (hidden / 64) as usize;
        let (qw_b, sc_b) = (
            ((2 * inter as usize) / 16) * num_kg * 96 * 4,
            (2 * inter as usize) * num_kg * 2,
        );
        let [x, out_mid] = alloc_zeros(
            self.rt,
            [(hidden as usize) * 2, (num_active * inter) as usize * 2],
        )?;
        self.probe_moe_experts("moe_w3_gu", qw_b, sc_b, |l, moe, qw, sc, ids, ev| {
            moe.moe_w3a16_gate_up_swiglu(
                l,
                &MoeW3a16GateUpArgs {
                    x: x.device_addr(),
                    experts_qw: qw,
                    experts_sc: sc,
                    active_expert_ids: ids,
                    out_mid: out_mid.device_addr(),
                    num_active,
                    inter,
                    hidden,
                    gate_cap: 0.0,
                    up_cap: 0.0,
                    split_k: 0,
                },
                ev,
                &[],
            )
        })
    }

    fn probe_moe_w4_dn(&mut self) -> L0Result<GpuOpProbeSample> {
        let (num_active, hidden, inter) = (8i32, 2048i32, 512i32);
        let (qw_b, sc_b) = (
            (hidden * inter) as usize / 2,
            (hidden as usize) * ((inter / 128) as usize) * 2,
        );
        let [x_mid, y, wts] = alloc_zeros(
            self.rt,
            [
                (num_active * inter) as usize * 2,
                (hidden as usize) * 2,
                (num_active as usize) * 4,
            ],
        )?;
        self.probe_moe_experts("moe_w4_dn", qw_b, sc_b, |l, moe, qw, sc, ids, ev| {
            moe.moe_w4a16_down_accum(
                l,
                &MoeW4a16DownAccumArgs {
                    x_mid: x_mid.device_addr(),
                    experts_qw: qw,
                    experts_sc: sc,
                    active_expert_ids: ids,
                    active_expert_weights: wts.device_addr(),
                    y: y.device_addr(),
                    num_active,
                    hidden,
                    inter,
                    residual_add: None,
                    split_k: 0,
                },
                ev,
                &[],
            )
        })
    }

    fn probe_moe_router(&mut self) -> L0Result<GpuOpProbeSample> {
        let (hidden, num_experts) = (2048i32, 256i32);
        let stage1 = self
            .cat
            .hot_kernel(HotKernel::MoeRouter512TopkStage1 { m_idx: 0 })?;
        let (rw_b, rb_b) = (
            (num_experts * hidden) as usize * 2,
            (num_experts as usize) * 4,
        );
        let (pool, [off_w, off_b]) = ColdPool::with_offsets(self.rt, [rw_b, rb_b], 128)?;
        let [x, logits] = alloc_zeros(self.rt, [(hidden as usize) * 2, rb_b])?;
        let meta = ProbeMeta::from_pool(
            "moe",
            "moe_router",
            GpuOpRegime::MemoryBandwidth,
            (rw_b + rb_b) as u64,
            &pool,
        );
        self.time_op(meta, |l, slot, ev| {
            let b = pool.slot_addr(slot);
            let args = launch_args![
                i32: hidden / 32, i32: num_experts, i32: hidden, ptr: b + off_w,
                ptr: x.device_addr(), ptr: logits.device_addr(), ptr: b + off_b,
            ];
            l.launch_1d(stage1, 32, ((num_experts + 7) / 8) as u32, &args, ev, &[])
        })
    }

    fn probe_shared_expert(&mut self) -> L0Result<GpuOpProbeSample> {
        let (inter, hidden) = (512i32, 2048i32);
        let (num_kg, num_tiles) = (hidden / 128, inter / 16);
        let kernel = self.cat.hot_kernel(HotKernel::FusedGateUpSiluM1 {
            sk_idx: HotKernel::silu_m1_sk_idx(16).unwrap_or(0),
        })?;
        let (qw_b, sc_b) = ((inter * hidden) as usize, 4 * (inter * num_kg) as usize);
        let (pool, [off_qw, off_s]) = ColdPool::with_offsets(self.rt, [qw_b, sc_b], 128)?;
        let [x, out_mid] = alloc_zeros(self.rt, [(hidden as usize) * 2, (inter as usize) * 2])?;
        let meta = ProbeMeta::from_pool(
            "dense_gemv",
            "shared_expert",
            GpuOpRegime::MemoryBandwidth,
            (qw_b + sc_b) as u64,
            &pool,
        );
        self.time_op(meta, |l, slot, ev| {
            let b = pool.slot_addr(slot);
            let args = launch_args![
                i32: num_kg, i32: num_tiles, ptr: x.device_addr(), ptr: b + off_qw,
                ptr: b + off_s, ptr: out_mid.device_addr(),
            ];
            l.launch_1d(kernel, 16, num_tiles as u32, &args, ev, &[])
        })
    }

    fn probe_lm_head_argmax(&mut self) -> L0Result<GpuOpProbeSample> {
        let vocab = 248_320i32;
        let logits_b = (vocab as usize) * 2;
        let pool = ColdPool::alloc(self.rt, logits_b, 128)?;
        let [out_tok, sv, si] = alloc_zeros(self.rt, [64, 128, 128])?;
        let misc = MiscKernels::new(self.cat);
        let meta = ProbeMeta::from_pool(
            "residual_sampling",
            "lm_head_argmax",
            GpuOpRegime::MemoryBandwidth,
            logits_b as u64,
            &pool,
        );
        let mut sample = self.time_op(meta, |l, slot, ev| {
            misc.gpu_argmax_f16_2stage(
                l,
                pool.slot_addr(slot),
                out_tok.device_addr(),
                None,
                sv.device_addr(),
                si.device_addr(),
                1,
                vocab,
                ev,
                &[],
            )
        })?;
        sample.correctness = Some(verify_gpu_argmax_f16_2stage(self.rt, self.cat)?);
        Ok(sample)
    }
}

// ============================================================================
// Layer 2A: GPU Canary NaN Output Poisoning + Differential Correctness Oracles
// ============================================================================

fn rand_f16_vec(rng: &mut u64, len: usize, lo: f32, hi: f32) -> Vec<u16> {
    (0..len)
        .map(|_| f32_to_f16_bits(next_range_f32(rng, lo, hi)))
        .collect()
}

fn rand_f32_vec(rng: &mut u64, len: usize, lo: f32, hi: f32) -> Vec<f32> {
    (0..len).map(|_| next_range_f32(rng, lo, hi)).collect()
}

fn rand_bytes(rng: &mut u64, len: usize) -> Vec<u8> {
    let mut out = vec![0u8; len];
    for c in out.chunks_mut(8) {
        c.copy_from_slice(&splitmix64(rng).to_le_bytes()[..c.len()]);
    }
    out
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
    let mut rng = 0x6d2b_79f5_1a3c_4e79_u64;
    let qkv_dev = upload_slice(rt, &rand_f16_vec(&mut rng, 2 * qkv_stride, -0.5, 0.5))?;
    let z_dev = upload_slice(rt, &rand_f16_vec(&mut rng, 2 * v_dim, -0.5, 0.5))?;
    let a_dev = upload_slice(rt, &rand_f16_vec(&mut rng, 2 * nv as usize, -0.5, 0.5))?;
    let b_dev = upload_slice(rt, &rand_f16_vec(&mut rng, 2 * nv as usize, -0.5, 0.5))?;
    let a_log_dev = upload_slice(rt, &rand_f32_vec(&mut rng, nv as usize, -2.0, -0.1))?;
    let dt_bias_dev = upload_slice(rt, &rand_f32_vec(&mut rng, nv as usize, -0.5, 0.5))?;
    let norm_w_dev = upload_slice(rt, &rand_f32_vec(&mut rng, 128, 0.5, 1.5))?;
    let init_state = rand_f32_vec(&mut rng, state_elems, -0.25, 0.25);

    let (ref_state, ref_out, ping_cur, ping_spec, fast_out) = (
        upload_slice(rt, &init_state)?,
        upload_slice(rt, &vec![F16_CANARY_NAN; 2 * v_dim])?,
        upload_slice(rt, &init_state)?,
        upload_slice(rt, &vec![f32::NAN; state_elems])?,
        upload_slice(rt, &vec![F16_CANARY_NAN; 2 * v_dim])?,
    );
    let base = GdnRecurrentArgs {
        qkv_conv: qkv_dev.device_addr(),
        z: Some(z_dev.device_addr()),
        a: a_dev.device_addr(),
        b: b_dev.device_addr(),
        a_log: a_log_dev.device_addr(),
        dt_bias: dt_bias_dev.device_addr(),
        norm_w: norm_w_dev.device_addr(),
        rec_state: ping_cur.device_addr(),
        out: fast_out.device_addr(),
        m: 2,
        num_k_heads: nk,
        num_v_heads: nv,
        eps: 1e-6,
        q_scale: 0.088_388_35,
        gate_type: AttnGateType::Swish,
    };
    let gdn = GdnKernels::new(cat);
    {
        let list = rt.compute()?;
        for step in 0..2u64 {
            gdn.gdn_recurrent_step(
                list,
                &GdnRecurrentArgs {
                    qkv_conv: base.qkv_conv + step * (qkv_stride * 2) as u64,
                    z: Some(z_dev.device_addr() + step * (v_dim * 2) as u64),
                    a: base.a + step * (nv as usize * 2) as u64,
                    b: base.b + step * (nv as usize * 2) as u64,
                    rec_state: ref_state.device_addr(),
                    out: ref_out.device_addr() + step * (v_dim * 2) as u64,
                    m: 1,
                    ..base
                },
                None,
                &[],
            )?;
        }
        gdn.gdn_recurrent_m2_pingpong(list, &base, ping_spec.device_addr(), None, &[])?;
        list.synchronize()?;
    }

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
    Ok(OpCorrectnessResult {
        passed,
        nan_count: out_res.nan_count + st_res.nan_count,
        max_abs_diff: out_res.max_abs_diff.max(st_res.max_abs_diff),
        cos_sim: out_res.cos_sim.min(st_res.cos_sim),
        note: if passed {
            Some("m2_pingpong vs 2x_m1 (out+state)".into())
        } else if !out_res.passed {
            out_res.note
        } else {
            st_res.note
        },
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
    let mut rng = 0xa076_1d64_78bd_642f_u64;
    let q_dev = upload_slice(rt, &rand_f16_vec(&mut rng, q_elems, -0.5, 0.5))?;
    let gate_dev = upload_slice(rt, &rand_f16_vec(&mut rng, q_elems, -1.0, 1.0))?;
    let kp_dev = upload_bytes(rt, &rand_bytes(&mut rng, kv_page_elems))?;
    let vp_dev = upload_bytes(rt, &rand_bytes(&mut rng, kv_page_elems))?;
    let ks_dev = upload_slice(rt, &rand_f16_vec(&mut rng, kv_scale_elems, 0.005, 0.02))?;
    let vs_dev = upload_slice(rt, &rand_f16_vec(&mut rng, kv_scale_elems, 0.005, 0.02))?;
    let pt_dev = upload_slice(rt, &(0..pages as i32).collect::<Vec<_>>())?;
    let (ref_out, fast_out) = (
        upload_slice(rt, &vec![F16_CANARY_NAN; q_elems])?,
        upload_slice(rt, &vec![F16_CANARY_NAN; q_elems])?,
    );
    let scratch_elems = AttnKernels::gqa_decode_256_split_scratch_bytes(1, n_heads as usize) / 4;
    let split_scratch = upload_slice(rt, &vec![f32::NAN; scratch_elems])?;

    let attn = AttnKernels::new(cat);
    let base = GqaDecode256Args {
        q_rot: q_dev.device_addr(),
        attn_gate: Some(gate_dev.device_addr()),
        kv: PagedKvBufs {
            k_pages: kp_dev.device_addr(),
            k_scales: ks_dev.device_addr(),
            v_pages: vp_dev.device_addr(),
            v_scales: vs_dev.device_addr(),
            page_table: pt_dev.device_addr(),
        },
        attn_out: ref_out.device_addr(),
        m: 1,
        pos_start_imm: pos,
        pos_start_dev: None,
        n_heads,
        n_kv_heads: n_kv,
        gate_type: AttnGateType::Sigmoid,
    };
    {
        let list = rt.compute()?;
        attn.gqa_decode_256(list, &base, None, &[])?;
        attn.gqa_decode_256_split(
            list,
            &GqaDecode256Args {
                attn_out: fast_out.device_addr(),
                ..base
            },
            split_scratch.device_addr(),
            None,
            None,
            &[],
        )?;
        list.synchronize()?;
    }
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
    let mut rng = 0xe703_7ed1_a0b4_28db_u64;
    let x_dev = upload_slice(rt, &rand_f16_vec(&mut rng, 2 * ku, -0.5, 0.5))?;
    let qw_vals: Vec<u32> = (0..(nu * ku) / 8)
        .map(|_| splitmix64(&mut rng) as u32)
        .collect();
    let qw_dev = upload_slice(rt, &qw_vals)?;
    let sc_dev = upload_slice(rt, &rand_f16_vec(&mut rng, nu * (ku / 128), 0.004, 0.016))?;
    let (mut ref_y, mut fast_y) = (
        upload_slice(rt, &vec![F16_CANARY_NAN; 2 * nu])?,
        upload_slice(rt, &vec![F16_CANARY_NAN; 2 * nu])?,
    );
    let w4 = W4a16Kernels::new(cat);
    {
        let list = rt.compute()?;
        let x_ref = x_dev.as_typed_ref::<u16>()?;
        let qw_ref = qw_dev.as_typed_ref::<u32>()?;
        let sc_ref = sc_dev.as_typed_ref::<u16>()?;
        let (ref_y0, ref_y1) = ref_y.as_typed_mut::<u16>()?.into_split_at_mut(nu)?;
        for (row, y_row) in [ref_y0, ref_y1].into_iter().enumerate() {
            w4.w4a16_linear(
                list,
                TypedW4a16LinearArgs {
                    x: x_ref.subslice(row * ku, ku)?,
                    qweight: qw_ref,
                    scales: sc_ref,
                    y: y_row,
                    m: 1,
                    n,
                    k,
                    residual: TypedResidual::None,
                },
                None,
                &[],
            )?;
        }
        w4.w4a16_linear(
            list,
            TypedW4a16LinearArgs {
                x: x_ref,
                qweight: qw_ref,
                scales: sc_ref,
                y: fast_y.as_typed_mut::<u16>()?,
                m: 2,
                n,
                k,
                residual: TypedResidual::None,
            },
            None,
            &[],
        )?;
        list.synchronize()?;
    }
    diff_f16(rt, &fast_y, &ref_y, 2 * nu, "w4a16_linear_m2 vs 2x_m1")
}

/// Verifies `gpu_argmax_f16_2stage` against an exact CPU reference argmax
/// with canary output/scratch poisoning.
pub fn verify_gpu_argmax_f16_2stage(
    rt: &mut L0Runtime,
    cat: &KernelCatalog,
) -> L0Result<OpCorrectnessResult> {
    let vocab = 248_320usize;
    let mut rng = 0x8ebc_6af0_9c88_c6e3_u64;
    let mut logits_f16 = rand_f16_vec(&mut rng, vocab, -8.0, 8.0);
    logits_f16[173_421] = f32_to_f16_bits(15.5);
    let expected = logits_f16
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| f16_bits_to_f32(**a).total_cmp(&f16_bits_to_f32(**b)))
        .map_or(0, |(idx, _)| idx as i32);

    let (logits_dev, out_tok, scratch_vals, scratch_idxs) = (
        upload_slice(rt, &logits_f16)?,
        upload_slice(rt, &[-1i32; 16])?,
        upload_slice(rt, &[f32::NAN; 32])?,
        upload_slice(rt, &[-1i32; 32])?,
    );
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
