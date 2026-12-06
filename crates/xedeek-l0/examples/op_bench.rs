//! Universal Cold-L2 Cross-GPU LLM Operator Benchmark Suite (`xedeek-l0`).
//!
//! Evaluates any Intel GPU SKU (Arc A770, Battlemage, iGPU, etc.) across 7 universal
//! LLM operator categories using Level Zero hardware kernel timestamps
//! (`ZE_EVENT_POOL_FLAG_KERNEL_TIMESTAMP`) with rotating weight/KV buffers totaling
//! `>= 48 MiB` (`>= 3×` Arc A770's 16 MiB shared L2 cache) so every timed launch
//! reflects true GDDR6/VRAM bandwidth rather than L2 cache hits.
//!
//! Usage:
//! ```bash
//! CARGO_TARGET_DIR=/tmp/xedeek-opt-target RUSTFLAGS="-Ctarget-cpu=x86-64-v3" \
//!   cargo run --release -p xedeek-l0 --example op_bench -- [--suite all|qwen4] [--filter <substr>] [--json] [--iters 40]
//! ```

#![forbid(unsafe_code)]
#![allow(
    clippy::print_stdout,
    reason = "Benchmark example reports latency metrics on stdout"
)]

use std::env;
use std::process::ExitCode;
use std::time::Instant;

use xedeek_l0::{
    measure_d2d_copy_bandwidth_gb_s, resolve_kernels_path, ticks_delta, ticks_to_ns,
    verify_gdn_recurrent_m2_pingpong, verify_gpu_argmax_f16_2stage,
    verify_qsa_gqa_decode_256_split, verify_w4a16_linear_m2, AttnGateType, AttnKernels,
    ComputeSink, DeviceBuffer, GdnKernels, GroupCount, GroupSize, HotKernel, KernelCatalog,
    KernelUnit, L0Context, L0Result, L0Runtime, LaunchArgs, MiscKernels, MoeKernels,
    OpCorrectnessResult, TimestampEventPool, W4a16Kernels, ZeArgKind,
};

/// Arc A770 has a 16 MiB shared L2 cache; rotate across `>= 48 MiB` (`>= 3× L2`).
const COLD_L2_TARGET_BYTES: usize = 48 * 1024 * 1024;
const ALIGN: usize = 4096;

#[inline]
const fn align_up(n: usize, align: usize) -> usize {
    (n + align - 1) & !(align - 1)
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Suite {
    All,
    Qwen4,
}

struct CliArgs {
    json: bool,
    filter: Option<String>,
    suite: Suite,
    iters: usize,
    warmup: usize,
    verify: bool,
}

fn parse_args() -> Result<CliArgs, String> {
    let mut json = false;
    let mut filter = None;
    let mut suite = Suite::All;
    let mut iters = 40usize;
    let mut warmup = 8usize;
    let mut verify = true;

    let mut args = env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--json" => json = true,
            "--no-verify" => verify = false,
            "--filter" => {
                let val = args.next().ok_or("--filter requires a value")?;
                filter = Some(val);
            }
            "--suite" => {
                let val = args.next().ok_or("--suite requires a value")?;
                suite = match val.as_str() {
                    "all" => Suite::All,
                    "qwen4" => Suite::Qwen4,
                    other => return Err(format!("invalid --suite '{other}' (expected all|qwen4)")),
                };
            }
            "--iters" => {
                let val = args.next().ok_or("--iters requires a value")?;
                iters = val
                    .parse::<usize>()
                    .map_err(|e| format!("invalid --iters '{val}': {e}"))?;
                if iters == 0 {
                    return Err("--iters must be > 0".into());
                }
            }
            "--warmup" => {
                let val = args.next().ok_or("--warmup requires a value")?;
                warmup = val
                    .parse::<usize>()
                    .map_err(|e| format!("invalid --warmup '{val}': {e}"))?;
            }
            "--help" | "-h" => {
                eprintln!(
                    "Usage: op_bench [--suite all|qwen4] [--json] [--no-verify] [--filter <substr>] [--iters <N>] [--warmup <N>]"
                );
                std::process::exit(0);
            }
            other => return Err(format!("unknown argument: {other}")),
        }
    }

    Ok(CliArgs {
        json,
        filter,
        suite,
        iters,
        warmup,
        verify,
    })
}

struct BenchResult {
    category: &'static str,
    name: &'static str,
    launches_per_tok: u32,
    bytes_per_launch: u64,
    num_slots: usize,
    pool_mib: f64,
    median_us: f64,
    min_us: f64,
    p90_us: f64,
    ms_per_tok: f64,
    achieved_gb_s: f64,
    pct_of_d2d_bw: f64,
    correctness: Option<OpCorrectnessResult>,
}

fn should_run(cli: &CliArgs, category: &str, name: &str, in_qwen4: bool) -> bool {
    if cli.suite == Suite::Qwen4 && !in_qwen4 {
        return false;
    }
    match cli.filter.as_deref() {
        None => true,
        Some(f) => name.contains(f) || category.contains(f),
    }
}

/// Measure a kernel over `warmup` + `iters` launches using hardware GPU timestamps.
fn time_kernel<F>(
    rt: &mut L0Runtime,
    ts_pool: &TimestampEventPool,
    category: &'static str,
    name: &'static str,
    launches_per_tok: u32,
    bytes_per_launch: u64,
    num_slots: usize,
    pool_bytes: usize,
    warmup: usize,
    iters: usize,
    ref_bw_gb_s: f64,
    mut launch: F,
) -> L0Result<BenchResult>
where
    F: FnMut(&mut xedeek_l0::ImmediateList, usize, Option<&xedeek_l0::Event>) -> L0Result<()>,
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
    samples_us.sort_unstable_by(f64::total_cmp);

    let median_us = samples_us[iters / 2];
    let min_us = samples_us[0];
    let p90_us = samples_us[(iters * 9 / 10).min(iters - 1)];
    let ms_per_tok = median_us * f64::from(launches_per_tok) / 1_000.0;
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

    Ok(BenchResult {
        category,
        name,
        launches_per_tok,
        bytes_per_launch,
        num_slots,
        pool_mib: (pool_bytes as f64) / (1024.0 * 1024.0),
        median_us,
        min_us,
        p90_us,
        ms_per_tok,
        achieved_gb_s,
        pct_of_d2d_bw,
        correctness: None,
    })
}

/// Measure a 2-stage kernel end-to-end (Stage 1 start -> Stage 2 end, including barrier gap).
fn time_kernel_2stage<F>(
    rt: &mut L0Runtime,
    ts_pool: &TimestampEventPool,
    category: &'static str,
    name: &'static str,
    launches_per_tok: u32,
    bytes_per_launch: u64,
    num_slots: usize,
    pool_bytes: usize,
    warmup: usize,
    iters: usize,
    ref_bw_gb_s: f64,
    mut launch: F,
) -> L0Result<BenchResult>
where
    F: FnMut(
        &mut xedeek_l0::ImmediateList,
        usize,
        Option<&xedeek_l0::Event>,
        Option<&xedeek_l0::Event>,
    ) -> L0Result<()>,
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
    samples_us.sort_unstable_by(f64::total_cmp);

    let median_us = samples_us[iters / 2];
    let min_us = samples_us[0];
    let p90_us = samples_us[(iters * 9 / 10).min(iters - 1)];
    let ms_per_tok = median_us * f64::from(launches_per_tok) / 1_000.0;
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

    Ok(BenchResult {
        category,
        name,
        launches_per_tok,
        bytes_per_launch,
        num_slots,
        pool_mib: (pool_bytes as f64) / (1024.0 * 1024.0),
        median_us,
        min_us,
        p90_us,
        ms_per_tok,
        achieved_gb_s,
        pct_of_d2d_bw,
        correctness: None,
    })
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

fn cold_slots_for(slot_bytes: usize, max_slots: usize) -> usize {
    COLD_L2_TARGET_BYTES
        .div_ceil(slot_bytes.max(1))
        .clamp(2, max_slots)
}

fn measure_pcie_bw(
    rt: &mut L0Runtime,
    copy_bytes: usize,
    iters: usize,
) -> L0Result<(f64, f64, f64, f64)> {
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
    h2d_us.sort_unstable_by(f64::total_cmp);
    let h2d_med = h2d_us[iters / 2];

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
    d2h_us.sort_unstable_by(f64::total_cmp);
    let d2h_med = d2h_us[iters / 2];

    let h2d_gb_s = (copy_bytes as f64) / (h2d_med * 1_000.0);
    let d2h_gb_s = (copy_bytes as f64) / (d2h_med * 1_000.0);
    Ok((h2d_med, h2d_gb_s, d2h_med, d2h_gb_s))
}

fn bench_w4a16_split3(
    rt: &mut L0Runtime,
    cat: &KernelCatalog,
    ts_pool: &TimestampEventPool,
    cli: &CliArgs,
    ref_bw: f64,
    category: &'static str,
    name: &'static str,
    launches_per_tok: u32,
    m: i32,
    n0: i32,
    n1: i32,
    n2: i32,
    k: i32,
) -> L0Result<BenchResult> {
    let n = (n0 + n1 + n2) as usize;
    let ku = k as usize;
    let qw_bytes = n * ku / 2;
    let sc_bytes = n * (ku / 128) * 2;
    let bytes_per_launch = (qw_bytes + sc_bytes) as u64;

    let off_s = align_up(qw_bytes, ALIGN);
    let slot_stride = align_up(off_s + sc_bytes, ALIGN);
    let max_slots = if slot_stride >= COLD_L2_TARGET_BYTES {
        2
    } else {
        128
    };
    let num_slots = cold_slots_for(slot_stride, max_slots);
    let pool_bytes = num_slots * slot_stride;

    let weights = alloc_zeroed(rt, pool_bytes)?;
    let x = alloc_zeroed(rt, (m as usize) * ku * 2)?;
    let y0 = alloc_zeroed(rt, (m as usize) * (n0 as usize) * 2)?;
    let y1 = alloc_zeroed(rt, (m as usize) * (n1.max(1) as usize) * 2)?;
    let y2 = alloc_zeroed(rt, (m as usize) * (n2.max(1) as usize) * 2)?;

    let w4 = W4a16Kernels::new(cat);
    let base = weights.device_addr();
    let x_addr = x.device_addr();
    let y0_addr = y0.device_addr();
    let y1_addr = if n1 > 0 { y1.device_addr() } else { 0 };
    let y2_addr = if n2 > 0 { y2.device_addr() } else { 0 };

    time_kernel(
        rt,
        ts_pool,
        category,
        name,
        launches_per_tok,
        bytes_per_launch,
        num_slots,
        pool_bytes,
        cli.warmup,
        cli.iters,
        ref_bw,
        |list, slot, ev| {
            let sbase = base + (slot * slot_stride) as u64;
            if n1 == 0 && n2 == 0 {
                w4.w4a16_linear(
                    list,
                    x_addr,
                    sbase,
                    sbase + off_s as u64,
                    y0_addr,
                    m,
                    n0,
                    k,
                    None,
                    ev,
                    &[],
                )
            } else {
                w4.w4a16_linear_split(
                    list,
                    x_addr,
                    sbase,
                    sbase + off_s as u64,
                    y0_addr,
                    n0,
                    y1_addr,
                    n1,
                    y2_addr,
                    n2,
                    m,
                    k,
                    ev,
                    &[],
                )
            }
        },
    )
}

fn bench_fused_gate_up_m1(
    rt: &mut L0Runtime,
    cat: &KernelCatalog,
    ts_pool: &TimestampEventPool,
    cli: &CliArgs,
    ref_bw: f64,
    name: &'static str,
    launches_per_tok: u32,
    inter: i32,
    hidden: i32,
) -> L0Result<BenchResult> {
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
        name,
        launches_per_tok,
        bytes_per_launch,
        num_slots,
        pool_bytes,
        cli.warmup,
        cli.iters,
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

fn bench_moe_w3_gu(
    rt: &mut L0Runtime,
    cat: &KernelCatalog,
    ts_pool: &TimestampEventPool,
    cli: &CliArgs,
    ref_bw: f64,
) -> L0Result<BenchResult> {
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
        40,
        bytes_per_launch,
        num_slots,
        pool_bytes,
        cli.warmup,
        cli.iters,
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

fn bench_moe_w4_gu(
    rt: &mut L0Runtime,
    cat: &KernelCatalog,
    ts_pool: &TimestampEventPool,
    cli: &CliArgs,
    ref_bw: f64,
) -> L0Result<BenchResult> {
    let num_active = 8i32;
    let inter = 512i32;
    let hidden = 2048i32;
    let num_kg = hidden / 128;
    let sk = 8i32;
    let hot = HotKernel::moe_gu_sk_idx(sk).map(|sk_idx| HotKernel::MoeW4a16GateUpSwiglu {
        sk_idx,
        softcap: false,
    });
    let kernel = cat.hot_or_find_esimd(hot, KernelUnit::MoeW4a16, || {
        format!("launch_moe_gate_up_swiglu_implILi{sk}ELb0EE")
    })?;
    let schemas = kernel.arg_schemas();
    let wg_tiles = 16 / sk;
    let local = (wg_tiles * sk) as u32;
    let num_tiles = inter / 16;
    let total_tiles = num_active * num_tiles;
    let num_wgs = ((total_tiles + wg_tiles - 1) / wg_tiles) as u32;
    let expert_qw_stride = ((2 * inter) as u64 / 16) * (num_kg as u64) * 256;
    let expert_sc_stride = ((2 * inter) as u64) * (num_kg as u64);

    let expert_qw_bytes = (expert_qw_stride as usize) * 4;
    let expert_sc_bytes = (expert_sc_stride as usize) * 2;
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

    let qw_addr = qw_pool.device_addr();
    let sc_addr = sc_pool.device_addr();
    let x_addr = x.device_addr();
    let out_addr = out_mid.device_addr();
    let ids_base = ids_dev.device_addr();
    let stride5_ptr = matches!(
        schemas.get(5).map(|s| s.kind),
        Some(ZeArgKind::DevicePtr { .. })
    );
    let stride7_ptr = matches!(
        schemas.get(7).map(|s| s.kind),
        Some(ZeArgKind::DevicePtr { .. })
    );

    time_kernel(
        rt,
        ts_pool,
        "moe",
        "moe_w4_gu",
        40,
        bytes_per_launch,
        num_slots,
        pool_bytes,
        cli.warmup,
        cli.iters,
        ref_bw,
        |list, slot, ev| {
            let ids_addr = ids_base + (slot * (num_active as usize) * 4) as u64;
            let mut args = LaunchArgs::new()
                .scalar_i32(num_tiles)
                .scalar_i32(total_tiles)
                .device_addr(ids_addr)
                .scalar_i32(num_kg)
                .device_addr(qw_addr);
            args = if stride5_ptr {
                args.device_addr(expert_qw_stride)
            } else {
                args.scalar_u64(expert_qw_stride)
            };
            args = args.device_addr(sc_addr);
            args = if stride7_ptr {
                args.device_addr(expert_sc_stride)
            } else {
                args.scalar_u64(expert_sc_stride)
            };
            args = args
                .device_addr(x_addr)
                .device_addr(out_addr)
                .scalar_i32(inter);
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

fn bench_moe_w4_dn(
    rt: &mut L0Runtime,
    cat: &KernelCatalog,
    ts_pool: &TimestampEventPool,
    cli: &CliArgs,
    ref_bw: f64,
) -> L0Result<BenchResult> {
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
        40,
        bytes_per_launch,
        num_slots,
        pool_bytes,
        cli.warmup,
        cli.iters,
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

fn bench_moe_router_stage1(
    rt: &mut L0Runtime,
    cat: &KernelCatalog,
    ts_pool: &TimestampEventPool,
    cli: &CliArgs,
    ref_bw: f64,
    name: &'static str,
    num_experts: i32,
) -> L0Result<BenchResult> {
    let hidden = 2048i32;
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
        name,
        40,
        bytes_per_launch,
        num_slots,
        pool_bytes,
        cli.warmup,
        cli.iters,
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

fn bench_moe_router_stage2(
    rt: &mut L0Runtime,
    cat: &KernelCatalog,
    ts_pool: &TimestampEventPool,
    cli: &CliArgs,
    ref_bw: f64,
) -> L0Result<BenchResult> {
    let num_experts = 256i32;
    let hidden = 2048i32;
    let top_k = 8i32;
    let stage2 = cat.hot_or_find(
        Some(HotKernel::MoeRouter512TopkStage2 { m_idx: 0 }),
        KernelUnit::HcQsaPle,
        |k| {
            k.execution_env().simd_size == 1
                && k.name().contains("launch_moe_router_512_topk_implILi1EE")
                && k.name().contains("clIS5_E")
        },
    )?;

    let sg_bytes = (hidden as usize) * 2;
    let bytes_per_launch = (sg_bytes + (num_experts as usize) * 4 + (hidden as usize) * 2) as u64;
    let num_slots = 64usize;
    let slot_stride = align_up(sg_bytes, ALIGN);
    let pool_bytes = num_slots * slot_stride;

    let sg_pool = alloc_zeroed(rt, pool_bytes)?;
    let x = alloc_zeroed(rt, (hidden as usize) * 2)?;
    let logits = alloc_zeroed(rt, (num_experts as usize) * 4)?;
    let out_ids = alloc_zeroed(rt, (top_k as usize) * 4)?;
    let out_wts = alloc_zeroed(rt, (top_k as usize) * 4)?;
    let mlp_post = alloc_zeroed(rt, 16)?;
    let out_shared_post = alloc_zeroed(rt, 16)?;
    let slot_table = alloc_zeroed(rt, (num_experts as usize) * 2)?;
    let hot_slots = alloc_zeroed(rt, (top_k as usize) * 4)?;
    let hot_wts = alloc_zeroed(rt, (top_k as usize) * 4)?;

    let base = sg_pool.device_addr();
    let x_addr = x.device_addr();
    let logits_addr = logits.device_addr();
    let ids_addr = out_ids.device_addr();
    let wts_addr = out_wts.device_addr();
    let mp_addr = mlp_post.device_addr();
    let osp_addr = out_shared_post.device_addr();
    let st_addr = slot_table.device_addr();
    let hs_addr = hot_slots.device_addr();
    let hw_addr = hot_wts.device_addr();
    let num_c32 = hidden / 32;

    time_kernel(
        rt,
        ts_pool,
        "moe",
        "moe_router_stage2",
        40,
        bytes_per_launch,
        num_slots,
        pool_bytes,
        cli.warmup,
        cli.iters,
        ref_bw,
        |list, slot, ev| {
            let sg_addr = base + (slot * slot_stride) as u64;
            let args = LaunchArgs::new()
                .device_addr(sg_addr)
                .scalar_bool(false)
                .device_addr(mp_addr)
                .device_addr(osp_addr)
                .scalar_i32(num_c32)
                .scalar_i32(hidden)
                .device_addr(x_addr)
                .device_addr(logits_addr)
                .scalar_i32(num_experts)
                .device_addr(ids_addr)
                .scalar_i32(top_k)
                .device_addr(wts_addr)
                .scalar_bool(false)
                .scalar_f32(1.0)
                .scalar_i32(top_k)
                .scalar_bool(true)
                .scalar_f32(1.0)
                .device_addr(0)
                .device_addr(st_addr)
                .device_addr(hs_addr)
                .device_addr(hw_addr);
            list.launch_kernel(stage2, GroupSize::d1(16), GroupCount::d1(2), &args, ev, &[])
        },
    )
}

fn bench_moe_build_hot_pack(
    rt: &mut L0Runtime,
    cat: &KernelCatalog,
    ts_pool: &TimestampEventPool,
    cli: &CliArgs,
    ref_bw: f64,
) -> L0Result<BenchResult> {
    let top_k = 8i32;
    let bytes_per_launch = 256 * 2 + (top_k as u64) * 16;
    let num_slots = 64usize;
    let slot_stride = align_up(256 * 2, ALIGN);
    let pool_bytes = num_slots * slot_stride;

    let slot_table_pool = alloc_zeroed(rt, pool_bytes)?;
    let routed_ids = alloc_zeroed(rt, (top_k as usize) * 4)?;
    let routed_wts = alloc_zeroed(rt, (top_k as usize) * 4)?;
    let hot_slots = alloc_zeroed(rt, (top_k as usize) * 4)?;
    let hot_wts = alloc_zeroed(rt, (top_k as usize) * 4)?;
    let hot_cnt = alloc_zeroed(rt, 64)?;

    let moe = MoeKernels::new(cat);
    let base = slot_table_pool.device_addr();
    let rids = routed_ids.device_addr();
    let rwts = routed_wts.device_addr();
    let hslots = hot_slots.device_addr();
    let hwts = hot_wts.device_addr();
    let hcnt = hot_cnt.device_addr();

    time_kernel(
        rt,
        ts_pool,
        "moe",
        "moe_build_hot_pack",
        40,
        bytes_per_launch,
        num_slots,
        pool_bytes,
        cli.warmup,
        cli.iters,
        ref_bw,
        |list, slot, ev| {
            let st_addr = base + (slot * slot_stride) as u64;
            moe.moe_build_hot_pack_dev(
                list,
                rids,
                rwts,
                None,
                st_addr,
                hslots,
                hwts,
                Some(hcnt),
                top_k,
                ev,
                &[],
            )
        },
    )
}

fn bench_qsa_qknorm_prope_kvwrite(
    rt: &mut L0Runtime,
    cat: &KernelCatalog,
    ts_pool: &TimestampEventPool,
    cli: &CliArgs,
    ref_bw: f64,
) -> L0Result<BenchResult> {
    let n_heads = 16i32;
    let n_kv = 2i32;
    let head_dim = 256usize;
    let qkv_dim = (n_heads + 2 * n_kv) as usize * head_dim;
    let q_dim = (n_heads as usize) * head_dim;
    let kv_dim = (n_kv as usize) * head_dim;

    let bytes_per_launch =
        (qkv_dim * 2 + head_dim * 4 * 2 + 64 * 4 * 2 + q_dim * 2 + kv_dim * 2) as u64;
    let num_slots = 64usize;
    let slot_stride = align_up(qkv_dim * 2, ALIGN);
    let pool_bytes = num_slots * slot_stride;

    let qkv_pool = alloc_zeroed(rt, pool_bytes)?;
    let q_norm = alloc_zeroed(rt, head_dim * 4)?;
    let k_norm = alloc_zeroed(rt, head_dim * 4)?;
    let rope_cos = alloc_zeroed(rt, 4096 * 64 * 4)?;
    let rope_sin = alloc_zeroed(rt, 4096 * 64 * 4)?;
    let q_out = alloc_zeroed(rt, q_dim * 2)?;
    let k_pages = alloc_zeroed(rt, 64 * kv_dim)?;
    let k_scales = alloc_zeroed(rt, 64 * (n_kv as usize) * 2)?;
    let v_pages = alloc_zeroed(rt, 64 * kv_dim)?;
    let v_scales = alloc_zeroed(rt, 64 * (n_kv as usize) * 2)?;
    let page_table = alloc_zeroed(rt, 64 * 4)?;

    let attn = AttnKernels::new(cat);
    let base = qkv_pool.device_addr();
    let qn = q_norm.device_addr();
    let kn = k_norm.device_addr();
    let rc = rope_cos.device_addr();
    let rs = rope_sin.device_addr();
    let qo = q_out.device_addr();
    let kp = k_pages.device_addr();
    let ks = k_scales.device_addr();
    let vp = v_pages.device_addr();
    let vs = v_scales.device_addr();
    let pt = page_table.device_addr();

    time_kernel(
        rt,
        ts_pool,
        "attention",
        "qsa_qknorm_prope_kvwrite",
        10,
        bytes_per_launch,
        num_slots,
        pool_bytes,
        cli.warmup,
        cli.iters,
        ref_bw,
        |list, slot, ev| {
            let qkv_addr = base + (slot * slot_stride) as u64;
            attn.qknorm_prope_kvwrite(
                list,
                qkv_addr,
                Some(qn),
                Some(kn),
                rc,
                rs,
                qo,
                kp,
                ks,
                vp,
                vs,
                pt,
                1,
                slot as i32,
                None,
                n_heads,
                n_kv,
                1e-6,
                ev,
                &[],
            )
        },
    )
}

fn bench_qsa_indexer_prep_qk(
    rt: &mut L0Runtime,
    cat: &KernelCatalog,
    ts_pool: &TimestampEventPool,
    cli: &CliArgs,
    ref_bw: f64,
) -> L0Result<BenchResult> {
    let kernel = cat.hot_or_find_esimd(
        Some(HotKernel::QsaIndexerPrepQk),
        KernelUnit::HcQsaPle,
        || "launch_qsa_indexer_prep_qkERN".to_owned(),
    )?;

    let row_stride = 5 * 128i32;
    let compress = 4i32;
    let bytes_per_launch = (row_stride as u64) * 2 + 128 * 4 * 2 + 128 * 2;
    let num_slots = 64usize;
    let slot_stride = align_up((row_stride as usize) * 2, ALIGN);
    let pool_bytes = num_slots * slot_stride;

    let qk_pool = alloc_zeroed(rt, pool_bytes)?;
    let q_norm = alloc_zeroed(rt, 128 * 4)?;
    let k_norm = alloc_zeroed(rt, 128 * 4)?;
    let k_cache = alloc_zeroed(rt, 1024 * 128 * 2)?;

    let base = qk_pool.device_addr();
    let qn = q_norm.device_addr();
    let kn = k_norm.device_addr();
    let kc = k_cache.device_addr();

    time_kernel(
        rt,
        ts_pool,
        "attention",
        "qsa_indexer_prep_qk",
        10,
        bytes_per_launch,
        num_slots,
        pool_bytes,
        cli.warmup,
        cli.iters,
        ref_bw,
        |list, slot, ev| {
            let qk_addr = base + (slot * slot_stride) as u64;
            let args = LaunchArgs::new()
                .device_addr(0)
                .device_addr(qk_addr)
                .scalar_i32(1)
                .scalar_i32(row_stride)
                .device_addr(qn)
                .scalar_f32(1.0 / 128.0)
                .scalar_f32(1e-6)
                .device_addr(kc)
                .device_addr(0)
                .scalar_i32(slot as i32)
                .scalar_i32(compress)
                .device_addr(kn)
                .scalar_f32(1.0 / (compress as f32));
            list.launch_kernel(kernel, GroupSize::d1(5), GroupCount::d1(1), &args, ev, &[])
        },
    )
}

fn bench_qsa_gqa_decode_256(
    rt: &mut L0Runtime,
    cat: &KernelCatalog,
    ts_pool: &TimestampEventPool,
    cli: &CliArgs,
    ref_bw: f64,
    name: &'static str,
    pos: i32,
) -> L0Result<BenchResult> {
    let n_heads = 16i32;
    let n_kv = 2i32;
    let head_dim = 256usize;
    let page_tokens = 64usize;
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

    let correctness = if cli.verify {
        Some(verify_qsa_gqa_decode_256_split(rt, cat, pos)?)
    } else {
        None
    };

    let mut res = time_kernel_2stage(
        rt,
        ts_pool,
        "attention",
        name,
        10,
        bytes_per_launch,
        num_slots,
        pool_bytes,
        cli.warmup,
        cli.iters,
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
    res.correctness = correctness;
    Ok(res)
}

fn bench_gdn_ab_proj(
    rt: &mut L0Runtime,
    cat: &KernelCatalog,
    ts_pool: &TimestampEventPool,
    cli: &CliArgs,
    ref_bw: f64,
) -> L0Result<BenchResult> {
    let nv = 32i32;
    let hidden = 2048i32;
    let kernel = cat.hot_or_find_esimd(
        Some(HotKernel::GdnAbProjF16 {
            cm_idx: 0,
            k40: false,
        }),
        KernelUnit::HcQsaPle,
        || "launch_gdn_ab_proj_f16_implILi1ELi16EE".to_owned(),
    )?;

    let w_bytes = (nv as usize) * (hidden as usize) * 2;
    let bytes_per_launch = (2 * w_bytes) as u64;
    let off_wb = align_up(w_bytes, ALIGN);
    let slot_stride = align_up(off_wb + w_bytes, ALIGN);
    let num_slots = cold_slots_for(slot_stride, 256);
    let pool_bytes = num_slots * slot_stride;

    let weights = alloc_zeroed(rt, pool_bytes)?;
    let x = alloc_zeroed(rt, (hidden as usize) * 2)?;
    let out_a = alloc_zeroed(rt, (nv as usize) * 2)?;
    let out_b = alloc_zeroed(rt, (nv as usize) * 2)?;

    let base = weights.device_addr();
    let x_addr = x.device_addr();
    let a_addr = out_a.device_addr();
    let b_addr = out_b.device_addr();

    time_kernel(
        rt,
        ts_pool,
        "ssm_gdn",
        "gdn_ab_proj",
        30,
        bytes_per_launch,
        num_slots,
        pool_bytes,
        cli.warmup,
        cli.iters,
        ref_bw,
        |list, slot, ev| {
            let sbase = base + (slot * slot_stride) as u64;
            let args = LaunchArgs::new()
                .scalar_i32(hidden)
                .device_addr(sbase)
                .device_addr(sbase + off_wb as u64)
                .device_addr(x_addr)
                .device_addr(a_addr)
                .device_addr(b_addr);
            list.launch_kernel(
                kernel,
                GroupSize::new(16, 1, 1),
                GroupCount::new(1, nv as u32, 1),
                &args,
                ev,
                &[],
            )
        },
    )
}

fn bench_gdn_conv1d_silu(
    rt: &mut L0Runtime,
    cat: &KernelCatalog,
    ts_pool: &TimestampEventPool,
    cli: &CliArgs,
    ref_bw: f64,
) -> L0Result<BenchResult> {
    let channels = 8192i32;
    let conv_w_bytes = (channels as usize) * 4 * 2;
    let conv_st_bytes = (channels as usize) * 4 * 2;
    let bytes_per_launch = (conv_w_bytes + 2 * conv_st_bytes + (channels as usize) * 4) as u64;

    let off_st = align_up(conv_w_bytes, ALIGN);
    let slot_stride = align_up(off_st + conv_st_bytes, ALIGN);
    let num_slots = cold_slots_for(slot_stride, 256);
    let pool_bytes = num_slots * slot_stride;

    let pool = alloc_zeroed(rt, pool_bytes)?;
    let qkv_in = alloc_zeroed(rt, (channels as usize) * 2)?;
    let qkv_out = alloc_zeroed(rt, (channels as usize) * 2)?;

    let gdn = GdnKernels::new(cat);
    let base = pool.device_addr();
    let qi = qkv_in.device_addr();
    let qo = qkv_out.device_addr();

    time_kernel(
        rt,
        ts_pool,
        "ssm_gdn",
        "gdn_conv1d_silu",
        30,
        bytes_per_launch,
        num_slots,
        pool_bytes,
        cli.warmup,
        cli.iters,
        ref_bw,
        |list, slot, ev| {
            let sbase = base + (slot * slot_stride) as u64;
            gdn.gdn_conv1d_silu(
                list,
                qi,
                sbase,
                None,
                sbase + off_st as u64,
                qo,
                1,
                channels,
                slot as i32,
                None,
                ev,
                &[],
            )
        },
    )
}

fn bench_gdn_recurrent_m1(
    rt: &mut L0Runtime,
    cat: &KernelCatalog,
    ts_pool: &TimestampEventPool,
    cli: &CliArgs,
    ref_bw: f64,
) -> L0Result<BenchResult> {
    let nk = 16i32;
    let nv = 32i32;
    let state_bytes = (nv as usize) * 128 * 128 * 4; // FP32 [nv, 128, 128] = 2 MiB
    let bytes_per_launch = (2 * state_bytes) as u64; // R+W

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

    time_kernel(
        rt,
        ts_pool,
        "ssm_gdn",
        "gdn_recurrent_m1",
        30,
        bytes_per_launch,
        num_slots,
        pool_bytes,
        cli.warmup,
        cli.iters,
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
                0.08838835,
                AttnGateType::Swish,
                ev,
                &[],
            )
        },
    )
}

fn bench_gdn_recurrent_m2_pingpong(
    rt: &mut L0Runtime,
    cat: &KernelCatalog,
    ts_pool: &TimestampEventPool,
    cli: &CliArgs,
    ref_bw: f64,
) -> L0Result<BenchResult> {
    let nk = 16i32;
    let nv = 32i32;
    let state_bytes = (nv as usize) * 128 * 128 * 4;
    let bytes_per_launch = (3 * state_bytes) as u64; // R(S_0) + W(S_1) + W(S_2)

    let off_spec = align_up(state_bytes, ALIGN);
    let slot_stride = align_up(off_spec + state_bytes, ALIGN);
    let num_slots = cold_slots_for(slot_stride, 16);
    let pool_bytes = num_slots * slot_stride;

    let correctness = if cli.verify {
        Some(verify_gdn_recurrent_m2_pingpong(rt, cat)?)
    } else {
        None
    };

    let state_pool = alloc_zeroed(rt, pool_bytes)?;
    let qkv_conv = alloc_zeroed(rt, 2 * ((2 * nk + nv) as usize) * 128 * 2)?;
    let z = alloc_zeroed(rt, 2 * (nv as usize) * 128 * 2)?;
    let a = alloc_zeroed(rt, 2 * (nv as usize) * 2)?;
    let b = alloc_zeroed(rt, 2 * (nv as usize) * 2)?;
    let a_log = alloc_zeroed(rt, (nv as usize) * 4)?;
    let dt_bias = alloc_zeroed(rt, (nv as usize) * 4)?;
    let norm_w = alloc_zeroed(rt, 128 * 4)?;
    let out = alloc_zeroed(rt, 2 * (nv as usize) * 128 * 2)?;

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

    let mut res = time_kernel(
        rt,
        ts_pool,
        "ssm_gdn",
        "gdn_recurrent_m2_pingpong",
        30,
        bytes_per_launch,
        num_slots,
        pool_bytes,
        cli.warmup,
        cli.iters,
        ref_bw,
        |list, slot, ev| {
            let sbase = base + (slot * slot_stride) as u64;
            gdn.gdn_recurrent_m2_pingpong(
                list,
                qc,
                Some(za),
                aa,
                ba,
                al,
                db,
                nw,
                sbase,
                sbase + off_spec as u64,
                oa,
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
    res.correctness = correctness;
    Ok(res)
}

fn bench_dhc_down(
    rt: &mut L0Runtime,
    cat: &KernelCatalog,
    ts_pool: &TimestampEventPool,
    cli: &CliArgs,
    ref_bw: f64,
) -> L0Result<BenchResult> {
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
        81,
        bytes_per_launch,
        num_slots,
        pool_bytes,
        cli.warmup,
        cli.iters,
        ref_bw,
        |list, slot, ev| {
            let sbase = base + (slot * slot_stride) as u64;
            misc.dhc4_fused_norm_down_silu(
                list,
                &xedeek_l0::DhcNormDownSiluArgs {
                    format: xedeek_l0::DhcWeightFormat::W4A16,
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

fn bench_dhc_up(
    rt: &mut L0Runtime,
    cat: &KernelCatalog,
    ts_pool: &TimestampEventPool,
    cli: &CliArgs,
    ref_bw: f64,
) -> L0Result<BenchResult> {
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
        81,
        bytes_per_launch,
        num_slots,
        pool_bytes,
        cli.warmup,
        cli.iters,
        ref_bw,
        |list, slot, ev| {
            let sbase = base + (slot * slot_stride) as u64;
            misc.dhc4_fused_up_gated_mix(
                list,
                &xedeek_l0::DhcUpGatedMixArgs {
                    format: xedeek_l0::DhcWeightFormat::W4A16,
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

fn bench_hc_inject(
    rt: &mut L0Runtime,
    cat: &KernelCatalog,
    ts_pool: &TimestampEventPool,
    cli: &CliArgs,
    ref_bw: f64,
) -> L0Result<BenchResult> {
    let hidden = 2048i32;
    let kernel =
        cat.hot_or_find_esimd(Some(HotKernel::HcBlockInject), KernelUnit::HcQsaPle, || {
            "launch_hc_block_inject_implILi32ELi16EE".to_owned()
        })?;
    let num_chunks = hidden / 32;
    let num_wgs_x = ((num_chunks + 15) / 16) as u32;
    let x_hc_bytes = 4 * (hidden as usize) * 2;
    let bytes_per_launch = (2 * x_hc_bytes + (hidden as usize) * 2) as u64;

    let slot_stride = align_up(x_hc_bytes, ALIGN);
    let num_slots = 64usize;
    let pool_bytes = num_slots * slot_stride;

    let x_pool = alloc_zeroed(rt, pool_bytes)?;
    let block_out = alloc_zeroed(rt, (hidden as usize) * 2)?;
    let h_post = alloc_zeroed(rt, 16)?;

    let base = x_pool.device_addr();
    let bo = block_out.device_addr();
    let hp = h_post.device_addr();

    time_kernel(
        rt,
        ts_pool,
        "residual_sampling",
        "hc_inject",
        80,
        bytes_per_launch,
        num_slots,
        pool_bytes,
        cli.warmup,
        cli.iters,
        ref_bw,
        |list, slot, ev| {
            let x_addr = base + (slot * slot_stride) as u64;
            let args = LaunchArgs::new()
                .scalar_i32(num_chunks)
                .scalar_i32(hidden)
                .device_addr(bo)
                .device_addr(hp)
                .device_addr(x_addr)
                .device_addr(x_addr)
                .scalar_bool(false)
                .device_addr(0);
            list.launch_kernel(
                kernel,
                GroupSize::new(16, 1, 1),
                GroupCount::new(num_wgs_x, 1, 1),
                &args,
                ev,
                &[],
            )
        },
    )
}

fn bench_gpu_argmax_2stage(
    rt: &mut L0Runtime,
    cat: &KernelCatalog,
    ts_pool: &TimestampEventPool,
    cli: &CliArgs,
    ref_bw: f64,
) -> L0Result<BenchResult> {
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

    let correctness = if cli.verify {
        Some(verify_gpu_argmax_f16_2stage(rt, cat)?)
    } else {
        None
    };

    let mut res = time_kernel(
        rt,
        ts_pool,
        "residual_sampling",
        "gpu_argmax_f16_2stage",
        1,
        bytes_per_launch,
        num_slots,
        pool_bytes,
        cli.warmup,
        cli.iters,
        ref_bw,
        |list, slot, ev| {
            let lg = base + (slot * slot_stride) as u64;
            misc.gpu_argmax_f16_2stage(list, lg, ot, None, sv, si, 1, vocab, ev, &[])
        },
    )?;
    res.correctness = correctness;
    Ok(res)
}

fn bench_gpu_topk64_logits(
    rt: &mut L0Runtime,
    cat: &KernelCatalog,
    ts_pool: &TimestampEventPool,
    cli: &CliArgs,
    ref_bw: f64,
) -> L0Result<BenchResult> {
    let vocab = 248_320i32;
    let logits_bytes = (vocab as usize) * 2;
    let bytes_per_launch = logits_bytes as u64;
    let slot_stride = align_up(logits_bytes, ALIGN);
    let num_slots = cold_slots_for(slot_stride, 128);
    let pool_bytes = num_slots * slot_stride;

    let logits_pool = alloc_zeroed(rt, pool_bytes)?;
    let topk_vals = alloc_zeroed(rt, 64 * 4)?;
    let topk_ids = alloc_zeroed(rt, 64 * 4)?;

    let misc = MiscKernels::new(cat);
    let base = logits_pool.device_addr();
    let tv = topk_vals.device_addr();
    let ti = topk_ids.device_addr();

    time_kernel(
        rt,
        ts_pool,
        "residual_sampling",
        "gpu_topk64_logits_f16",
        1,
        bytes_per_launch,
        num_slots,
        pool_bytes,
        cli.warmup,
        cli.iters,
        ref_bw,
        |list, slot, ev| {
            let lg = base + (slot * slot_stride) as u64;
            misc.gpu_topk64_logits_f16(list, lg, tv, ti, 1, vocab, ev, &[])
        },
    )
}

fn format_correctness_cell(c: Option<&OpCorrectnessResult>) -> String {
    match c {
        None => "-".into(),
        Some(r) if r.passed => "PASS".into(),
        Some(r) => format!(
            "FAIL (max_diff={:.2e}, cos={:.5}, nan={})",
            r.max_abs_diff, r.cos_sim, r.nan_count
        ),
    }
}

fn format_correctness_json(c: Option<&OpCorrectnessResult>) -> String {
    match c {
        None => "null".into(),
        Some(r) => {
            let max_diff = if r.max_abs_diff.is_finite() {
                format!("{:.6e}", r.max_abs_diff)
            } else {
                "null".into()
            };
            let cos_sim = if r.cos_sim.is_finite() {
                format!("{:.6}", r.cos_sim)
            } else {
                "null".into()
            };
            let note = match r.note.as_deref() {
                Some(n) => format!("{n:?}"),
                None => "null".into(),
            };
            format!(
                "{{\"passed\": {}, \"nan_count\": {}, \"max_abs_diff\": {max_diff}, \"cos_sim\": {cos_sim}, \"note\": {note}}}",
                r.passed, r.nan_count
            )
        }
    }
}

fn run(cli: &CliArgs) -> L0Result<bool> {
    let ctx = L0Context::new()?;
    let info = ctx.device_info().clone();
    let kernels_path = resolve_kernels_path();
    let cat = if kernels_path.is_file() {
        KernelCatalog::load_from_pack(&ctx, &kernels_path)?
    } else {
        KernelCatalog::load_from_dir(&ctx, &kernels_path)?
    };
    let mut rt = L0Runtime::new(ctx.clone());
    let ts_pool = TimestampEventPool::new(&ctx, (cli.iters * 2) as u32)?;

    let d2d = measure_d2d_copy_bandwidth_gb_s(&ctx, 256 * 1024 * 1024, 16)?;
    let ref_bw = d2d.gpu_ts_total_rw_gb_s;
    let pcie_bytes = 64 * 1024 * 1024;
    let (h2d_us, h2d_gb_s, d2h_us, d2h_gb_s) = measure_pcie_bw(&mut rt, pcie_bytes, 10)?;

    let mut results = Vec::new();

    // 1. roofline
    if should_run(cli, "roofline", "d2d_copy_256m", true) {
        results.push(BenchResult {
            category: "roofline",
            name: "d2d_copy_256m",
            launches_per_tok: 1,
            bytes_per_launch: (d2d.copy_bytes * 2) as u64,
            num_slots: 1,
            pool_mib: ((d2d.copy_bytes * 2) as f64) / (1024.0 * 1024.0),
            median_us: d2d.gpu_ts_median_ms * 1_000.0,
            min_us: d2d.gpu_ts_median_ms * 1_000.0,
            p90_us: d2d.gpu_ts_median_ms * 1_000.0,
            ms_per_tok: d2d.gpu_ts_median_ms,
            achieved_gb_s: ref_bw,
            pct_of_d2d_bw: 100.0,
            correctness: None,
        });
    }
    if should_run(cli, "roofline", "pcie_h2d_64m", false) {
        results.push(BenchResult {
            category: "roofline",
            name: "pcie_h2d_64m",
            launches_per_tok: 1,
            bytes_per_launch: pcie_bytes as u64,
            num_slots: 1,
            pool_mib: 64.0,
            median_us: h2d_us,
            min_us: h2d_us,
            p90_us: h2d_us,
            ms_per_tok: h2d_us / 1_000.0,
            achieved_gb_s: h2d_gb_s,
            pct_of_d2d_bw: (h2d_gb_s / ref_bw) * 100.0,
            correctness: None,
        });
    }
    if should_run(cli, "roofline", "pcie_d2h_64m", false) {
        results.push(BenchResult {
            category: "roofline",
            name: "pcie_d2h_64m",
            launches_per_tok: 1,
            bytes_per_launch: pcie_bytes as u64,
            num_slots: 1,
            pool_mib: 64.0,
            median_us: d2h_us,
            min_us: d2h_us,
            p90_us: d2h_us,
            ms_per_tok: d2h_us / 1_000.0,
            achieved_gb_s: d2h_gb_s,
            pct_of_d2d_bw: (d2h_gb_s / ref_bw) * 100.0,
            correctness: None,
        });
    }

    // 2. dense_gemv
    if should_run(cli, "dense_gemv", "w4a16_gemv_2048x2048", false) {
        results.push(bench_w4a16_split3(
            &mut rt,
            &cat,
            &ts_pool,
            cli,
            ref_bw,
            "dense_gemv",
            "w4a16_gemv_2048x2048",
            1,
            1,
            2048,
            0,
            0,
            2048,
        )?);
    }
    if should_run(cli, "dense_gemv", "w4a16_linear_m2_2048x2048", false) {
        let corr = if cli.verify {
            Some(verify_w4a16_linear_m2(&mut rt, &cat)?)
        } else {
            None
        };
        let mut res = bench_w4a16_split3(
            &mut rt,
            &cat,
            &ts_pool,
            cli,
            ref_bw,
            "dense_gemv",
            "w4a16_linear_m2_2048x2048",
            1,
            2,
            2048,
            0,
            0,
            2048,
        )?;
        res.correctness = corr;
        results.push(res);
    }
    if should_run(cli, "dense_gemv", "gdn_qkv_z", true) {
        let corr = if cli.verify {
            Some(verify_w4a16_linear_m2(&mut rt, &cat)?)
        } else {
            None
        };
        let mut res = bench_w4a16_split3(
            &mut rt,
            &cat,
            &ts_pool,
            cli,
            ref_bw,
            "dense_gemv",
            "gdn_qkv_z",
            30,
            1,
            8192,
            4096,
            0,
            2048,
        )?;
        res.correctness = corr;
        results.push(res);
    }
    if should_run(cli, "dense_gemv", "w4a16_lm_head_248320x2048", false) {
        results.push(bench_w4a16_split3(
            &mut rt,
            &cat,
            &ts_pool,
            cli,
            ref_bw,
            "dense_gemv",
            "w4a16_lm_head_248320x2048",
            1,
            1,
            248_320,
            0,
            0,
            2048,
        )?);
    }
    if should_run(cli, "dense_gemv", "shared_gate_up", true) {
        results.push(bench_fused_gate_up_m1(
            &mut rt,
            &cat,
            &ts_pool,
            cli,
            ref_bw,
            "shared_gate_up",
            40,
            512,
            2048,
        )?);
    }
    if should_run(cli, "dense_gemv", "fused_gate_up_6144x2048", false) {
        results.push(bench_fused_gate_up_m1(
            &mut rt,
            &cat,
            &ts_pool,
            cli,
            ref_bw,
            "fused_gate_up_6144x2048",
            1,
            6144,
            2048,
        )?);
    }
    if should_run(cli, "dense_gemv", "shared_down", true) {
        results.push(bench_w4a16_split3(
            &mut rt,
            &cat,
            &ts_pool,
            cli,
            ref_bw,
            "dense_gemv",
            "shared_down",
            40,
            1,
            2048,
            0,
            0,
            512,
        )?);
    }

    // 3. gemm_prefill_verify
    if should_run(cli, "gemm_prefill_verify", "w4a16_dpas_m4_2048x2048", false) {
        results.push(bench_w4a16_split3(
            &mut rt,
            &cat,
            &ts_pool,
            cli,
            ref_bw,
            "gemm_prefill_verify",
            "w4a16_dpas_m4_2048x2048",
            1,
            4,
            2048,
            0,
            0,
            2048,
        )?);
    }
    if should_run(
        cli,
        "gemm_prefill_verify",
        "w4a16_dpas_m256_2048x2048",
        false,
    ) {
        results.push(bench_w4a16_split3(
            &mut rt,
            &cat,
            &ts_pool,
            cli,
            ref_bw,
            "gemm_prefill_verify",
            "w4a16_dpas_m256_2048x2048",
            1,
            256,
            2048,
            0,
            0,
            2048,
        )?);
    }

    // 4. moe
    if should_run(cli, "moe", "moe_w3_gu", true) {
        results.push(bench_moe_w3_gu(&mut rt, &cat, &ts_pool, cli, ref_bw)?);
    }
    if should_run(cli, "moe", "moe_w4_gu", false) {
        results.push(bench_moe_w4_gu(&mut rt, &cat, &ts_pool, cli, ref_bw)?);
    }
    if should_run(cli, "moe", "moe_w4_dn", true) {
        results.push(bench_moe_w4_dn(&mut rt, &cat, &ts_pool, cli, ref_bw)?);
    }
    if should_run(cli, "moe", "moe_router_e128_stage1", false) {
        results.push(bench_moe_router_stage1(
            &mut rt,
            &cat,
            &ts_pool,
            cli,
            ref_bw,
            "moe_router_e128_stage1",
            128,
        )?);
    }
    if should_run(cli, "moe", "moe_router_stage1", true) {
        results.push(bench_moe_router_stage1(
            &mut rt,
            &cat,
            &ts_pool,
            cli,
            ref_bw,
            "moe_router_stage1",
            256,
        )?);
    }
    if should_run(cli, "moe", "moe_router_e512_stage1", false) {
        results.push(bench_moe_router_stage1(
            &mut rt,
            &cat,
            &ts_pool,
            cli,
            ref_bw,
            "moe_router_e512_stage1",
            512,
        )?);
    }
    if should_run(cli, "moe", "moe_router_stage2", true) {
        results.push(bench_moe_router_stage2(
            &mut rt, &cat, &ts_pool, cli, ref_bw,
        )?);
    }
    if should_run(cli, "moe", "moe_build_hot_pack", true) {
        results.push(bench_moe_build_hot_pack(
            &mut rt, &cat, &ts_pool, cli, ref_bw,
        )?);
    }

    // 5. attention
    if should_run(cli, "attention", "qsa_qkv_gate_proj", true) {
        results.push(bench_w4a16_split3(
            &mut rt,
            &cat,
            &ts_pool,
            cli,
            ref_bw,
            "attention",
            "qsa_qkv_gate_proj",
            10,
            1,
            5120,
            4096,
            640,
            2048,
        )?);
    }
    if should_run(cli, "attention", "qsa_qknorm_prope_kvwrite", true) {
        results.push(bench_qsa_qknorm_prope_kvwrite(
            &mut rt, &cat, &ts_pool, cli, ref_bw,
        )?);
    }
    if should_run(cli, "attention", "qsa_indexer_prep_qk", true) {
        results.push(bench_qsa_indexer_prep_qk(
            &mut rt, &cat, &ts_pool, cli, ref_bw,
        )?);
    }
    if should_run(cli, "attention", "qsa_gqa_decode_256_pos512", true) {
        results.push(bench_qsa_gqa_decode_256(
            &mut rt,
            &cat,
            &ts_pool,
            cli,
            ref_bw,
            "qsa_gqa_decode_256_pos512",
            512,
        )?);
    }
    if should_run(cli, "attention", "qsa_gqa_decode_256_pos2048", true) {
        results.push(bench_qsa_gqa_decode_256(
            &mut rt,
            &cat,
            &ts_pool,
            cli,
            ref_bw,
            "qsa_gqa_decode_256_pos2048",
            2048,
        )?);
    }
    if should_run(cli, "attention", "qsa_o_proj", true) {
        results.push(bench_w4a16_split3(
            &mut rt,
            &cat,
            &ts_pool,
            cli,
            ref_bw,
            "attention",
            "qsa_o_proj",
            10,
            1,
            2048,
            0,
            0,
            4096,
        )?);
    }

    // 6. ssm_gdn
    if should_run(cli, "ssm_gdn", "gdn_ab_proj", false) {
        results.push(bench_gdn_ab_proj(&mut rt, &cat, &ts_pool, cli, ref_bw)?);
    }
    if should_run(cli, "ssm_gdn", "gdn_conv1d_silu", false) {
        results.push(bench_gdn_conv1d_silu(&mut rt, &cat, &ts_pool, cli, ref_bw)?);
    }
    if should_run(cli, "ssm_gdn", "gdn_recurrent_m1", false) {
        results.push(bench_gdn_recurrent_m1(
            &mut rt, &cat, &ts_pool, cli, ref_bw,
        )?);
    }
    if should_run(cli, "ssm_gdn", "gdn_recurrent_m2_pingpong", true) {
        results.push(bench_gdn_recurrent_m2_pingpong(
            &mut rt, &cat, &ts_pool, cli, ref_bw,
        )?);
    }
    if should_run(cli, "ssm_gdn", "gdn_out", false) {
        results.push(bench_w4a16_split3(
            &mut rt, &cat, &ts_pool, cli, ref_bw, "ssm_gdn", "gdn_out", 30, 1, 2048, 0, 0, 4096,
        )?);
    }

    // 7. residual_sampling
    if should_run(cli, "residual_sampling", "dhc_down", true) {
        results.push(bench_dhc_down(&mut rt, &cat, &ts_pool, cli, ref_bw)?);
    }
    if should_run(cli, "residual_sampling", "dhc_up", true) {
        results.push(bench_dhc_up(&mut rt, &cat, &ts_pool, cli, ref_bw)?);
    }
    if should_run(cli, "residual_sampling", "hc_inject", false) {
        results.push(bench_hc_inject(&mut rt, &cat, &ts_pool, cli, ref_bw)?);
    }
    if should_run(cli, "residual_sampling", "gpu_argmax_f16_2stage", false) {
        results.push(bench_gpu_argmax_2stage(
            &mut rt, &cat, &ts_pool, cli, ref_bw,
        )?);
    }
    if should_run(cli, "residual_sampling", "gpu_topk64_logits_f16", false) {
        results.push(bench_gpu_topk64_logits(
            &mut rt, &cat, &ts_pool, cli, ref_bw,
        )?);
    }

    rt.enter_idle()?;

    if cli.json {
        println!("{{");
        println!("  \"hardware\": {{");
        println!("    \"name\": {:?},", info.name);
        println!("    \"vendor_id\": \"0x{:04x}\",", info.vendor_id);
        println!("    \"device_id\": \"0x{:04x}\",", info.device_id);
        println!("    \"total_eus\": {},", info.total_eus);
        println!("    \"core_clock_mhz\": {},", info.core_clock_mhz);
        println!("    \"timer_resolution\": {},", info.timer_resolution);
        println!("    \"d2d_copy_gb_s\": {ref_bw:.2},");
        println!("    \"pcie_h2d_gb_s\": {h2d_gb_s:.2},");
        println!("    \"pcie_d2h_gb_s\": {d2h_gb_s:.2}");
        println!("  }},");
        println!("  \"iters\": {},", cli.iters);
        println!("  \"verify\": {},", cli.verify);
        println!("  \"results\": [");
        for (idx, r) in results.iter().enumerate() {
            let comma = if idx + 1 < results.len() { "," } else { "" };
            let corr_json = format_correctness_json(r.correctness.as_ref());
            println!(
                "    {{\"category\": {:?}, \"name\": {:?}, \"launches_per_tok\": {}, \"bytes_per_launch\": {}, \"num_slots\": {}, \"pool_mib\": {:.1}, \"median_us\": {:.3}, \"min_us\": {:.3}, \"p90_us\": {:.3}, \"ms_per_tok\": {:.4}, \"achieved_gb_s\": {:.2}, \"pct_of_d2d_bw\": {:.1}, \"correctness\": {corr_json}}}{comma}",
                r.category,
                r.name,
                r.launches_per_tok,
                r.bytes_per_launch,
                r.num_slots,
                r.pool_mib,
                r.median_us,
                r.min_us,
                r.p90_us,
                r.ms_per_tok,
                r.achieved_gb_s,
                r.pct_of_d2d_bw,
            );
        }
        println!("  ]");
        println!("}}");
    } else {
        println!(
            "Cross-GPU Cold-L2 LLM Operator Suite — {} (0x{:04x}:0x{:04x}, {} EUs @ {} MHz)",
            info.name, info.vendor_id, info.device_id, info.total_eus, info.core_clock_mhz
        );
        println!(
            "Roofline: D2D={ref_bw:.2} GB/s | PCIe H2D={h2d_gb_s:.2} GB/s | PCIe D2H={d2h_gb_s:.2} GB/s (iters={}, warmup={}, verify={})",
            cli.iters, cli.warmup, cli.verify
        );
        println!(
            "{:<19} {:<26} {:>5} {:>10} {:>5} {:>9} {:>8} {:>8} {:>7}  verify",
            "category", "op", "x/tok", "bytes", "slots", "med_us", "ms/tok", "GB/s", "%D2D"
        );
        println!("{}", "-".repeat(120));
        for r in &results {
            let verify_col = format_correctness_cell(r.correctness.as_ref());
            println!(
                "{:<19} {:<26} {:>5} {:>10} {:>5} {:>9.2} {:>8.4} {:>8.1} {:>6.1}%  {}",
                r.category,
                r.name,
                r.launches_per_tok,
                r.bytes_per_launch,
                r.num_slots,
                r.median_us,
                r.ms_per_tok,
                r.achieved_gb_s,
                r.pct_of_d2d_bw,
                verify_col,
            );
        }
    }

    let all_passed = results
        .iter()
        .all(|r| r.correctness.as_ref().is_none_or(|c| c.passed));
    Ok(all_passed)
}

fn main() -> ExitCode {
    let cli = match parse_args() {
        Ok(c) => c,
        Err(e) => {
            eprintln!("error: {e}");
            return ExitCode::FAILURE;
        }
    };
    match run(&cli) {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => {
            eprintln!("op_bench: one or more operator correctness checks FAILED");
            ExitCode::FAILURE
        }
        Err(e) => {
            eprintln!("op_bench failed: {e}");
            ExitCode::FAILURE
        }
    }
}
