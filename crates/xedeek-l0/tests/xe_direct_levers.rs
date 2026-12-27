//! Live Intel Arc A770 (`xe.ko`) Phase 0.5 Beyond-SOTA Physical Levers Verdict Suite.
//!
//! ALL 4 tests are `#[ignore]` and MUST be executed serially (`--test-threads=1`) via
//! `@xe-gpu-gate` with strict VRAM caps (`<= 96 MiB` total, leaving full headroom alongside
//! live `xedeek.service`). Every lever verifies 100% bit-exact parity and reports median,
//! p95, effective throughput, and speedup.

mod common;

use std::path::{Path, PathBuf};
use std::time::Instant;

use xedeek_core::{build_rope_cos_sin_f16, MemoryClass};
use xedeek_l0::xe_direct::uapi::{DG2_PAT_INDEX_UC, DG2_PAT_INDEX_WB, DG2_PAT_INDEX_WC};
use xedeek_l0::xe_direct::{
    encode_vram_semaphore_wait, encode_vram_signal_bcs, encode_vram_signal_ccs, open_o_direct_read,
    write_o_direct_file, InstructionHeap, IoUringDirectReader, LoadedKernel, PageAlignedBuffer,
    RelativePatchField, SelfDriveStepPlan, XeAsyncBatch, XeBuffer, XeBufferPlacement, XeDevice,
    XeDispatcher, XeKernelArg, XeMemoryPolicy, XePrebakedBuilder, XeSelfDriveBatch,
    XeUserptrBuffer, XeVramTimeline, DEFAULT_VRAM_BUDGET_BYTES, VRAM_ALIGN_2MIB,
};
use xedeek_l0::{
    f32_to_f16_bits, resolve_kernels_path, resolve_pack_path, splitmix64, CommandListGraph,
    CommandQueue, ComputeSink, DeviceBuffer, EventPool, Gqa64SinkKernels, Gqa64SinkParams,
    ImmediateList, KernelCatalog, KernelSource, KernelUnit, L0Context, MiscKernels,
    MutableKernelArgUpdate, PinnedHostBuffer, Q8G128LinearParams, QkvBiasRopeKvwrite64Params,
    QueueKind, TypedQ8LinearArgs, TypedResidual, W4a16Kernels, ZebinPack,
};

const RESIDUAL_ADD_1D: &str =
    "launch_residual_add_f16ERN4sycl3_V15queueEPKNS2_6detail9half_impl4halfES9_PS7_ii";
const W4A16_GEMV_SK4: &str = "launch_w4a16_gemv_slmILi4ELb0E";
const RMSNORM_FAST_256: &str = "launch_rmsnorm_fastILi16ELi1EE";
const Q8_G128_SK2: &str = "launch_q8_g128_linear_f16_slmILi2EE";
const QKV_ROPE_KVWRITE_64: &str = "launch_qkv_bias_rope_kvwrite_64E";
const GQA64_DECODE_SK1: &str = "launch_gqa64_sink_decode_implILi1EE";
const GQA64_DECODE_SK8: &str = "launch_gqa64_sink_decode_implILi8EE";

const LEVER1_MAX_VRAM_BYTES: u64 = 80 * 1024 * 1024;
const LEVER3_MAX_VRAM_BYTES: u64 = 48 * 1024 * 1024;

#[derive(Debug, Clone, Copy)]
struct TimingStats {
    med_us: f64,
    p95_us: f64,
}

fn summarize_us(samples: &mut [f64]) -> TimingStats {
    samples.sort_by(f64::total_cmp);
    let n = samples.len();
    TimingStats {
        med_us: samples[n / 2],
        p95_us: samples[(n * 95) / 100],
    }
}

fn load_pack_and_path() -> (PathBuf, ZebinPack) {
    let dir = resolve_kernels_path();
    let pack_path = resolve_pack_path(&dir).expect("resolve xedeek_acm_g10.zebin_pack");
    (pack_path, common::read_pack(&dir))
}

fn prng_bytes(len: usize, seed: u64) -> Vec<u8> {
    let mut s = seed;
    let mut out = vec![0u8; len];
    for c in out.chunks_mut(8) {
        let b = splitmix64(&mut s).to_le_bytes();
        c.copy_from_slice(&b[..c.len()]);
    }
    out
}

fn prng_f16_bytes(elems: usize, seed: u64, scale: f32) -> Vec<u8> {
    let mut s = seed;
    let mut out = Vec::with_capacity(elems * 2);
    for _ in 0..elems {
        let u = ((splitmix64(&mut s) >> 40) as f32) / ((1u32 << 24) as f32);
        out.extend_from_slice(&f32_to_f16_bits((u * 2.0 - 1.0) * scale).to_le_bytes());
    }
    out
}

fn upload_xe_vram(device: &XeDevice, dispatcher: &mut XeDispatcher, dst: &XeBuffer, data: &[u8]) {
    let mut host = XeBuffer::alloc_host(device, data.len()).expect("stage host");
    host.write_bytes(0, data).expect("write stage");
    dispatcher
        .copy_buffer_bcs(&host, dst, data.len())
        .expect("bcs upload");
}

fn download_xe_vram(
    device: &XeDevice,
    dispatcher: &mut XeDispatcher,
    src: &XeBuffer,
    len: usize,
) -> Vec<u8> {
    let host = XeBuffer::alloc_host(device, len).expect("readback host");
    dispatcher
        .copy_buffer_bcs(src, &host, len)
        .expect("bcs download");
    let mut out = vec![0u8; len];
    host.read_bytes(0, &mut out).expect("read host");
    out
}

fn upload_l0_dev(ctx: &L0Context, list: &mut ImmediateList, data: &[u8]) -> DeviceBuffer {
    let alloc_len = data.len().max(64);
    let mut dev = DeviceBuffer::alloc_aligned(ctx, alloc_len).expect("l0 dev");
    let mut host = PinnedHostBuffer::alloc_aligned(ctx, alloc_len).expect("l0 host");
    host.write_bytes(data).expect("l0 host write");
    list.copy_h2d(&mut dev, &host, data.len(), None, &[])
        .expect("l0 h2d");
    list.synchronize().expect("l0 sync");
    dev
}

// ============================================================================
// Lever 1 — Per-Arena PAT_INDEX / MOCS + 2 MiB Huge Pages under 16 MiB L3 pressure
// ============================================================================

#[derive(Clone, Copy)]
struct Lever1Config {
    label: &'static str,
    weight_pat: u16,
    hot_pat: u16,
    va_align: u64,
    prefer_huge_pages: bool,
}

struct Lever1Inputs {
    qw: Vec<u8>,
    sc: Vec<u8>,
    x: Vec<u8>,
    hot_a: Vec<u8>,
    hot_b: Vec<u8>,
    kv_k: Vec<u8>,
    kv_v: Vec<u8>,
    kv_sc: Vec<u8>,
}

struct Lever1Result {
    stats: TimingStats,
    eff_gb_s: f64,
    vram_mib: f64,
    y_bytes: Vec<u8>,
    attn_bytes: Vec<u8>,
    hot_out_bytes: Vec<u8>,
}

fn run_lever1_config(
    device: &XeDevice,
    dispatcher: &mut XeDispatcher,
    heap: &InstructionHeap,
    cfg: Lever1Config,
    inp: &Lever1Inputs,
) -> Lever1Result {
    const LAYERS: usize = 12;
    const N_OUT: i32 = 4096;
    const K_IN: i32 = 2048;
    const LAYER_QW_BYTES: usize = (N_OUT as usize) * ((K_IN as usize) / 8) * 4;
    const LAYER_SC_BYTES: usize = (N_OUT as usize) * ((K_IN as usize) / 128) * 2;
    const HOT_ELEMS: usize = 1024 * 1024;
    const HOT_BYTES: usize = HOT_ELEMS * 2;
    const N_HEADS: i32 = 8;
    const N_KV: i32 = 8;
    const POS_START: i32 = 511;

    let alloc = |bytes: usize, pat: u16| {
        XeBuffer::alloc_vram_with_options(
            device,
            bytes,
            pat,
            cfg.va_align,
            cfg.prefer_huge_pages,
            false,
        )
        .expect("alloc vram")
    };

    let d_qw = alloc(inp.qw.len(), cfg.weight_pat);
    let d_sc = alloc(inp.sc.len(), cfg.weight_pat);
    let d_x = alloc(inp.x.len(), cfg.hot_pat);
    let d_y = alloc((N_OUT as usize) * 2, cfg.hot_pat);
    let d_hot_a = alloc(HOT_BYTES, cfg.hot_pat);
    let d_hot_b = alloc(HOT_BYTES, cfg.hot_pat);
    let d_hot_out = alloc(HOT_BYTES, cfg.hot_pat);
    let d_q_rot = alloc((N_HEADS as usize) * 64 * 2, cfg.hot_pat);
    let d_attn_out = alloc((N_HEADS as usize) * 64 * 2, cfg.hot_pat);
    let d_k_pages = alloc(inp.kv_k.len(), cfg.hot_pat);
    let d_v_pages = alloc(inp.kv_v.len(), cfg.hot_pat);
    let d_k_scales = alloc(inp.kv_sc.len(), cfg.hot_pat);
    let d_v_scales = alloc(inp.kv_sc.len(), cfg.hot_pat);
    let d_pt = alloc(16 * 4, cfg.hot_pat);
    let d_sinks = alloc((N_HEADS as usize) * 4, cfg.hot_pat);

    assert_eq!(d_qw.pat_index(), cfg.weight_pat);
    assert_eq!(d_hot_a.pat_index(), cfg.hot_pat);
    assert_eq!(d_qw.gpu_va() % cfg.va_align, 0);

    let pt_bytes: Vec<u8> = (0..16i32).flat_map(i32::to_le_bytes).collect();
    let sinks_zero = vec![0u8; (N_HEADS as usize) * 4];
    for (buf, data) in [
        (&d_qw, inp.qw.as_slice()),
        (&d_sc, inp.sc.as_slice()),
        (&d_x, inp.x.as_slice()),
        (&d_hot_a, inp.hot_a.as_slice()),
        (&d_hot_b, inp.hot_b.as_slice()),
        (&d_q_rot, &inp.x[..(N_HEADS as usize) * 64 * 2]),
        (&d_k_pages, inp.kv_k.as_slice()),
        (&d_v_pages, inp.kv_v.as_slice()),
        (&d_k_scales, inp.kv_sc.as_slice()),
        (&d_v_scales, inp.kv_sc.as_slice()),
        (&d_pt, pt_bytes.as_slice()),
        (&d_sinks, sinks_zero.as_slice()),
    ] {
        upload_xe_vram(device, dispatcher, buf, data);
    }

    let k_gemv = heap.find_containing(W4A16_GEMV_SK4).expect("gemv").clone();
    let k_gqa = heap.find_containing(GQA64_DECODE_SK8).expect("gqa").clone();
    let k_res = heap.find_containing(RESIDUAL_ADD_1D).expect("res").clone();

    let (gqa_params, sk) = Gqa64SinkParams {
        q_rot: d_q_rot.gpu_va(),
        k_pages: d_k_pages.gpu_va(),
        k_scales: d_k_scales.gpu_va(),
        v_pages: d_v_pages.gpu_va(),
        v_scales: d_v_scales.gpu_va(),
        page_table: d_pt.gpu_va(),
        sinks: d_sinks.gpu_va(),
        out: d_attn_out.gpu_va(),
        m: 1,
        pos_start: POS_START,
        n_heads: N_HEADS,
        n_kv: N_KV,
        gqa_ratio: 0,
        q_dim: 0,
        q_wg_tiles: 0,
        kv_start: 0,
        kv_len: 0,
        win_len: 0,
        swa_window: 0,
        swa_ring_cap: 0,
    }
    .finalized_decode_at_pos(POS_START);
    assert_eq!(sk, 8);
    let gqa_bytes = gqa_params.to_le_bytes();

    let (num_kg, num_nt) = (K_IN / 128, N_OUT / 16);
    let res_chunks = (HOT_ELEMS / 128) as u64;
    let res_wgs = res_chunks.div_ceil(8) as u32;

    let mut builder = XePrebakedBuilder::new(heap, dispatcher.private_scratch_gpu_va());
    for layer in 0..LAYERS {
        let qw_va = d_qw.gpu_va() + (layer * LAYER_QW_BYTES) as u64;
        let sc_va = d_sc.gpu_va() + (layer * LAYER_SC_BYTES) as u64;
        builder
            .record_kernel(
                &k_gemv,
                [16, 1, 1],
                [(num_nt / 4) as u32, 1, 1],
                &[
                    XeKernelArg::from_pod(&num_kg),
                    XeKernelArg::from_pod(&num_nt),
                    XeKernelArg::DevicePtr(d_x.gpu_va()),
                    XeKernelArg::DevicePtr(qw_va),
                    XeKernelArg::DevicePtr(sc_va),
                    XeKernelArg::DevicePtr(0),
                    XeKernelArg::DevicePtr(d_y.gpu_va()),
                ],
                &[],
            )
            .expect("rec gemv");
        builder
            .record_kernel(
                &k_gqa,
                [8, 1, 1],
                [1, N_HEADS as u32, 1],
                &[XeKernelArg::ByValue(&gqa_bytes)],
                &[],
            )
            .expect("rec gqa");
        builder
            .record_kernel(
                &k_res,
                [8, 1, 1],
                [res_wgs, 1, 1],
                &[
                    XeKernelArg::from_pod(&res_chunks),
                    XeKernelArg::DevicePtr(d_hot_a.gpu_va()),
                    XeKernelArg::DevicePtr(d_hot_b.gpu_va()),
                    XeKernelArg::DevicePtr(d_hot_out.gpu_va()),
                ],
                &[],
            )
            .expect("rec res");
    }

    let (mut batch, _) = builder.finish_standalone(device, &[]).expect("finish l1");
    let vram_used = device.vram_used_bytes();
    assert!(
        vram_used <= LEVER1_MAX_VRAM_BYTES,
        "Lever 1 {} VRAM {vram_used} B exceeds 80 MiB cap",
        cfg.label
    );

    for _ in 0..8 {
        batch.exec_and_wait().expect("warmup l1");
    }
    let mut samples = Vec::with_capacity(32);
    for _ in 0..32 {
        let t0 = Instant::now();
        batch.exec_and_wait().expect("meas l1");
        samples.push(t0.elapsed().as_secs_f64() * 1e6);
    }
    let stats = summarize_us(&mut samples);

    let active_kv_bytes = (POS_START as usize + 1) * (N_KV as usize) * 64 * 2;
    let total_bytes = inp.qw.len() + inp.sc.len() + LAYERS * (active_kv_bytes + 3 * HOT_BYTES);
    Lever1Result {
        stats,
        eff_gb_s: (total_bytes as f64) / (stats.med_us * 1e3),
        vram_mib: (vram_used as f64) / (1024.0 * 1024.0),
        y_bytes: download_xe_vram(device, dispatcher, &d_y, (N_OUT as usize) * 2),
        attn_bytes: download_xe_vram(device, dispatcher, &d_attn_out, (N_HEADS as usize) * 64 * 2),
        hot_out_bytes: download_xe_vram(device, dispatcher, &d_hot_out, HOT_BYTES),
    }
}

fn run_lever1_pat_hugepages() {
    let (_, pack) = load_pack_and_path();
    let device = XeDevice::open_default().expect("open xe device");
    let mut dispatcher = XeDispatcher::new(&device).expect("dispatcher");
    let heap = InstructionHeap::from_zebin_pack(&device, &pack).expect("instruction heap");

    let pat = device.info().pat;
    assert_eq!(
        XeMemoryPolicy::for_dg2(MemoryClass::StreamingWeight, pat).pat_index,
        DG2_PAT_INDEX_WB
    );
    assert_eq!(
        XeMemoryPolicy::for_dg2(MemoryClass::L3ResidentState, pat).pat_index,
        DG2_PAT_INDEX_WB
    );

    let inp = Lever1Inputs {
        qw: prng_bytes(12 * 4096 * (2048 / 8) * 4, 0x1101),
        sc: prng_f16_bytes(12 * 4096 * (2048 / 128), 0x1102, 0.05),
        x: prng_f16_bytes(2048, 0x1103, 0.5),
        hot_a: prng_f16_bytes(1024 * 1024, 0x1104, 1.0),
        hot_b: prng_f16_bytes(1024 * 1024, 0x1105, 1.0),
        kv_k: prng_bytes(1024 * 8 * 64, 0x1106),
        kv_v: prng_bytes(1024 * 8 * 64, 0x1107),
        kv_sc: prng_f16_bytes(1024 * 8, 0x1108, 0.05),
    };

    let configs = [
        Lever1Config {
            label: "WB + 64KiB (baseline)",
            weight_pat: DG2_PAT_INDEX_WB,
            hot_pat: DG2_PAT_INDEX_WB,
            va_align: 64 * 1024,
            prefer_huge_pages: false,
        },
        Lever1Config {
            label: "WB + 2MiB hugepages",
            weight_pat: DG2_PAT_INDEX_WB,
            hot_pat: DG2_PAT_INDEX_WB,
            va_align: VRAM_ALIGN_2MIB,
            prefer_huge_pages: true,
        },
        Lever1Config {
            label: "StreamingWeight(PAT=1 WC) + L3Resident(WB) + 2MiB",
            weight_pat: DG2_PAT_INDEX_WC,
            hot_pat: DG2_PAT_INDEX_WB,
            va_align: VRAM_ALIGN_2MIB,
            prefer_huge_pages: true,
        },
        Lever1Config {
            label: "StreamingWeight(PAT=3 UC) + L3Resident(WB) + 2MiB",
            weight_pat: DG2_PAT_INDEX_UC,
            hot_pat: DG2_PAT_INDEX_WB,
            va_align: VRAM_ALIGN_2MIB,
            prefer_huge_pages: true,
        },
    ];

    let results: Vec<_> = configs
        .into_iter()
        .map(|cfg| {
            let res = run_lever1_config(&device, &mut dispatcher, &heap, cfg, &inp);
            (cfg.label, res)
        })
        .collect();

    let (base_y, base_attn, base_hot) = (
        &results[0].1.y_bytes,
        &results[0].1.attn_bytes,
        &results[0].1.hot_out_bytes,
    );
    let (base_med, wb2m_med) = (results[0].1.stats.med_us, results[1].1.stats.med_us);

    eprintln!("=== [Lever 1] Per-Arena PAT_INDEX + 2MiB Huge Pages (49.5 MiB W4A16 + 7 MiB Hot GQA/Residual, 12L) ===");
    for (label, r) in &results {
        assert_eq!(&r.y_bytes, base_y, "Lever 1 GEMV mismatch for {label}");
        assert_eq!(&r.attn_bytes, base_attn, "Lever 1 GQA mismatch for {label}");
        assert_eq!(
            &r.hot_out_bytes, base_hot,
            "Lever 1 res mismatch for {label}"
        );
        eprintln!(
            "  {label:<52} med={:7.1} us  p95={:7.1} us  eff={:6.1} GB/s  vs_wb64k={:.3}x  vs_wb2m={:.3}x  vram={:.1} MiB  [BIT-EXACT]",
            r.stats.med_us,
            r.stats.p95_us,
            r.eff_gb_s,
            base_med / r.stats.med_us.max(1e-3),
            wb2m_med / r.stats.med_us.max(1e-3),
            r.vram_mib,
        );
    }
}

// ============================================================================
// Lever 2 — Direct-Write WC Pre-Baked Batch + GPU-Side MI_COPY_MEM_MEM Self-Drive
// Exact isomorphic 24L / 217 launches / 48 dynamic POD ops / 16 steps (PR #182)
// ============================================================================

struct Lever2SharedData {
    step_inputs: Vec<Vec<u8>>,
    norm_w: Vec<u8>,
    qkv_qw: Vec<u8>,
    qkv_sc: Vec<u8>,
    o_qw: Vec<u8>,
    o_sc: Vec<u8>,
    sinks: Vec<u8>,
    rope_cos: Vec<u8>,
    rope_sin: Vec<u8>,
    pt: Vec<u8>,
}

fn build_lever2_data() -> Lever2SharedData {
    const H: usize = 256;
    const QKV_DIM: usize = 512;
    let (rope_cos, rope_sin) = build_rope_cos_sin_f16(128, 64, 10_000.0, None);
    Lever2SharedData {
        step_inputs: (0..16)
            .map(|s| prng_f16_bytes(H, 31 + (s as u64) * 17, 0.25))
            .collect(),
        norm_w: vec![1.0f32; H]
            .into_iter()
            .flat_map(f32::to_le_bytes)
            .collect(),
        qkv_qw: prng_bytes(QKV_DIM * (H / 4) * 4, 0x2201),
        qkv_sc: prng_f16_bytes(QKV_DIM * (H / 128), 0x2202, 0.01),
        o_qw: prng_bytes(H * (H / 4) * 4, 0x2203),
        o_sc: prng_f16_bytes(H * (H / 128), 0x2204, 0.01),
        sinks: vec![0u8; 4 * 4],
        rope_cos,
        rope_sin,
        pt: (0..2i32).flat_map(i32::to_le_bytes).collect(),
    }
}

#[derive(Clone, Copy)]
struct Lever2Addrs {
    d_in: u64,
    d_res: u64,
    d_norm: u64,
    d_qkv: u64,
    d_q_rot: u64,
    d_attn_out: u64,
    d_mlp_out: u64,
    d_norm_w: u64,
    d_qkv_qw: u64,
    d_qkv_sc: u64,
    d_o_qw: u64,
    d_o_sc: u64,
    d_sinks: u64,
    d_rope_cos: u64,
    d_rope_sin: u64,
    d_pt: u64,
    d_k_pages: u64,
    d_k_scales: u64,
    d_v_pages: u64,
    d_v_scales: u64,
}

fn lever2_swa(layer: usize) -> (i32, i32) {
    if layer.is_multiple_of(2) {
        (64, 64)
    } else {
        (0, 0)
    }
}

fn make_kvwrite_params(a: &Lever2Addrs, pos: i32, swa_ring_cap: i32) -> QkvBiasRopeKvwrite64Params {
    QkvBiasRopeKvwrite64Params {
        qkv: a.d_qkv,
        qkv_bias: 0,
        rope_cos: a.d_rope_cos,
        rope_sin: a.d_rope_sin,
        q_out: a.d_q_rot,
        k_pages: a.d_k_pages,
        k_scales: a.d_k_scales,
        v_pages: a.d_v_pages,
        v_scales: a.d_v_scales,
        page_table: a.d_pt,
        total_heads: 0,
        pos_start: pos,
        qkv_dim: 0,
        n_heads: 4,
        q_dim: 0,
        n_kv: 2,
        swa_ring_cap,
        pad: 0,
    }
}

fn make_gqa64_params(
    a: &Lever2Addrs,
    pos: i32,
    swa_window: i32,
    swa_ring_cap: i32,
) -> Gqa64SinkParams {
    Gqa64SinkParams {
        q_rot: a.d_q_rot,
        k_pages: a.d_k_pages,
        k_scales: a.d_k_scales,
        v_pages: a.d_v_pages,
        v_scales: a.d_v_scales,
        page_table: a.d_pt,
        sinks: a.d_sinks,
        out: a.d_attn_out,
        m: 1,
        pos_start: pos,
        n_heads: 4,
        n_kv: 2,
        gqa_ratio: 0,
        q_dim: 0,
        q_wg_tiles: 0,
        kv_start: 0,
        kv_len: 0,
        win_len: 0,
        swa_window,
        swa_ring_cap,
    }
}

fn make_q8_params(x: u64, qw: u64, sc: u64, out: u64, out_features: i32) -> [u8; 80] {
    Q8G128LinearParams {
        x,
        qweight: qw,
        scales: sc,
        bias: 0,
        residual_add: 0,
        out,
        m: 1,
        out_features,
        in_features: 256,
        num_n_tiles: out_features / 16,
        num_k_groups: 2,
        kg_per_split: 1,
        num_m_wgs: 0,
        num_n_wgs: 0,
    }
    .to_le_bytes()
}

struct L0Lever2Bufs {
    d_in: DeviceBuffer,
    d_res: DeviceBuffer,
    d_norm: DeviceBuffer,
    d_qkv: DeviceBuffer,
    d_q_rot: DeviceBuffer,
    d_attn_out: DeviceBuffer,
    d_mlp_out: DeviceBuffer,
    d_norm_w: DeviceBuffer,
    d_qkv_qw: DeviceBuffer,
    d_qkv_sc: DeviceBuffer,
    d_o_qw: DeviceBuffer,
    d_o_sc: DeviceBuffer,
    d_sinks: DeviceBuffer,
    d_rope_cos: DeviceBuffer,
    d_rope_sin: DeviceBuffer,
    d_pt: DeviceBuffer,
    d_k_pages: DeviceBuffer,
    d_k_scales: DeviceBuffer,
    d_v_pages: DeviceBuffer,
    d_v_scales: DeviceBuffer,
    h_stage: PinnedHostBuffer,
}

impl L0Lever2Bufs {
    fn addrs(&self) -> Lever2Addrs {
        Lever2Addrs {
            d_in: self.d_in.device_addr(),
            d_res: self.d_res.device_addr(),
            d_norm: self.d_norm.device_addr(),
            d_qkv: self.d_qkv.device_addr(),
            d_q_rot: self.d_q_rot.device_addr(),
            d_attn_out: self.d_attn_out.device_addr(),
            d_mlp_out: self.d_mlp_out.device_addr(),
            d_norm_w: self.d_norm_w.device_addr(),
            d_qkv_qw: self.d_qkv_qw.device_addr(),
            d_qkv_sc: self.d_qkv_sc.device_addr(),
            d_o_qw: self.d_o_qw.device_addr(),
            d_o_sc: self.d_o_sc.device_addr(),
            d_sinks: self.d_sinks.device_addr(),
            d_rope_cos: self.d_rope_cos.device_addr(),
            d_rope_sin: self.d_rope_sin.device_addr(),
            d_pt: self.d_pt.device_addr(),
            d_k_pages: self.d_k_pages.device_addr(),
            d_k_scales: self.d_k_scales.device_addr(),
            d_v_pages: self.d_v_pages.device_addr(),
            d_v_scales: self.d_v_scales.device_addr(),
        }
    }
}

#[derive(Clone, Copy)]
enum L0DynKind {
    KvWrite { swa_ring_cap: i32 },
    GqaDecode { swa_window: i32, swa_ring_cap: i32 },
}

fn l0_q8_lin<S: ComputeSink + ?Sized>(
    w4: W4a16Kernels<'_>,
    sink: &mut S,
    x: &DeviceBuffer,
    qw: &DeviceBuffer,
    sc: &DeviceBuffer,
    out: &mut DeviceBuffer,
    out_features: i32,
) {
    w4.q8_g128_linear_f16(
        sink,
        TypedQ8LinearArgs {
            x: x.as_typed_ref().expect("x"),
            qweight: qw.as_typed_ref().expect("qw"),
            scales: sc.as_typed_ref().expect("sc"),
            out: out.as_typed_mut().expect("out"),
            bias: None,
            residual: TypedResidual::None,
            m: 1,
            out_features,
            in_features: 256,
        },
        None,
        &[],
    )
    .expect("l0 q8");
}

fn emit_l0_24l_step<S: ComputeSink + ?Sized>(
    catalog: &KernelCatalog,
    b: &mut L0Lever2Bufs,
    pos: i32,
    sink: &mut S,
    mut dyn_cmds: Option<&mut Vec<(u64, L0DynKind)>>,
) {
    let (misc, w4, gqa) = (
        MiscKernels::new(catalog),
        W4a16Kernels::new(catalog),
        Gqa64SinkKernels::new(catalog),
    );
    let addrs = b.addrs();
    for layer in 0..24 {
        let (swa_window, swa_ring_cap) = lever2_swa(layer);
        let x_in = if layer == 0 { &b.d_in } else { &b.d_res };
        misc.rmsnorm(
            sink,
            x_in.as_typed_ref().expect("x"),
            b.d_norm_w.as_typed_ref().expect("w"),
            b.d_norm.as_typed_mut().expect("y"),
            1,
            256,
            1e-5,
            None,
            &[],
        )
        .expect("l0 rms1");
        l0_q8_lin(
            w4,
            sink,
            &b.d_norm,
            &b.d_qkv_qw,
            &b.d_qkv_sc,
            &mut b.d_qkv,
            512,
        );
        if let Some(cmds) = dyn_cmds.as_deref_mut() {
            if let Some(cid) = sink.reserve_mutable_arg_cmd_id().expect("cid") {
                cmds.push((cid, L0DynKind::KvWrite { swa_ring_cap }));
            }
        }
        gqa.qkv_bias_rope_kvwrite_64(
            sink,
            &make_kvwrite_params(&addrs, pos, swa_ring_cap),
            1,
            None,
            &[],
        )
        .expect("l0 kvwrite");
        if let Some(cmds) = dyn_cmds.as_deref_mut() {
            if let Some(cid) = sink.reserve_mutable_arg_cmd_id().expect("cid") {
                cmds.push((
                    cid,
                    L0DynKind::GqaDecode {
                        swa_window,
                        swa_ring_cap,
                    },
                ));
            }
        }
        gqa.gqa64_sink_decode(
            sink,
            &make_gqa64_params(&addrs, pos, swa_window, swa_ring_cap),
            None,
            &[],
        )
        .expect("l0 gqa");
        l0_q8_lin(
            w4,
            sink,
            &b.d_attn_out,
            &b.d_o_qw,
            &b.d_o_sc,
            &mut b.d_mlp_out,
            256,
        );
        misc.residual_add_f16_inplace(
            sink,
            b.d_res.as_typed_mut().expect("res"),
            b.d_mlp_out.as_typed_ref().expect("mlp"),
            1,
            256,
            None,
            &[],
        )
        .expect("l0 res1");
        misc.rmsnorm(
            sink,
            b.d_res.as_typed_ref().expect("res"),
            b.d_norm_w.as_typed_ref().expect("w"),
            b.d_norm.as_typed_mut().expect("norm"),
            1,
            256,
            1e-5,
            None,
            &[],
        )
        .expect("l0 rms2");
        l0_q8_lin(
            w4,
            sink,
            &b.d_norm,
            &b.d_o_qw,
            &b.d_o_sc,
            &mut b.d_mlp_out,
            256,
        );
        misc.residual_add_f16_inplace(
            sink,
            b.d_res.as_typed_mut().expect("res"),
            b.d_mlp_out.as_typed_ref().expect("mlp"),
            1,
            256,
            None,
            &[],
        )
        .expect("l0 res2");
    }
    misc.rmsnorm(
        sink,
        b.d_res.as_typed_ref().expect("res"),
        b.d_norm_w.as_typed_ref().expect("w"),
        b.d_norm.as_typed_mut().expect("norm"),
        1,
        256,
        1e-5,
        None,
        &[],
    )
    .expect("l0 final rms");
}

fn l0_reset_kv(list: &mut ImmediateList, b: &mut L0Lever2Bufs) {
    for kv in [
        &mut b.d_k_pages,
        &mut b.d_k_scales,
        &mut b.d_v_pages,
        &mut b.d_v_scales,
    ] {
        list.fill_zero(kv, None, &[]).expect("fill_zero kv");
    }
    list.synchronize().expect("sync kv reset");
}

fn l0_stage_in(list: &mut ImmediateList, b: &mut L0Lever2Bufs, inp: &[u8]) {
    b.h_stage.as_bytes_mut()[..inp.len()].copy_from_slice(inp);
    list.copy_h2d(&mut b.d_in, &b.h_stage, inp.len(), None, &[])
        .expect("stage in");
    list.synchronize().expect("sync stage in");
}

fn l0_read_norm(list: &mut ImmediateList, b: &mut L0Lever2Bufs) -> Vec<u8> {
    list.copy_d2h(&mut b.h_stage, &b.d_norm, 512, None, &[])
        .expect("read norm");
    list.synchronize().expect("sync read norm");
    b.h_stage.as_bytes()[..512].to_vec()
}

fn run_lever2_l0_baselines(
    pack_path: &Path,
    data: &Lever2SharedData,
) -> (
    Vec<Vec<u8>>,
    TimingStats,
    TimingStats,
    TimingStats,
    TimingStats,
) {
    const WARMUP: usize = 2;
    const MEAS: usize = 5;

    let ctx = L0Context::new().expect("L0Context");
    let catalog = KernelCatalog::load_from_source(
        &ctx,
        &KernelSource::EnvOverride(pack_path.to_path_buf()),
        &[
            KernelUnit::NormsRope,
            KernelUnit::EmbedSample,
            KernelUnit::Gqa64Sink,
        ],
    )
    .expect("load 3 units");
    let mut list = ImmediateList::new(&ctx, QueueKind::Compute).expect("l0 compute list");
    let mut queue = CommandQueue::new_compute(&ctx).expect("l0 cmd queue");
    let alloc = |n: usize| DeviceBuffer::alloc_aligned(&ctx, n).expect("l0 alloc");
    let mut b = L0Lever2Bufs {
        d_in: alloc(512),
        d_res: alloc(512),
        d_norm: alloc(512),
        d_qkv: alloc(1024),
        d_q_rot: alloc(512),
        d_attn_out: alloc(512),
        d_mlp_out: alloc(512),
        d_norm_w: upload_l0_dev(&ctx, &mut list, &data.norm_w),
        d_qkv_qw: upload_l0_dev(&ctx, &mut list, &data.qkv_qw),
        d_qkv_sc: upload_l0_dev(&ctx, &mut list, &data.qkv_sc),
        d_o_qw: upload_l0_dev(&ctx, &mut list, &data.o_qw),
        d_o_sc: upload_l0_dev(&ctx, &mut list, &data.o_sc),
        d_sinks: upload_l0_dev(&ctx, &mut list, &data.sinks),
        d_rope_cos: upload_l0_dev(&ctx, &mut list, &data.rope_cos),
        d_rope_sin: upload_l0_dev(&ctx, &mut list, &data.rope_sin),
        d_pt: upload_l0_dev(&ctx, &mut list, &data.pt),
        d_k_pages: alloc(128 * 128),
        d_k_scales: alloc(128 * 4),
        d_v_pages: alloc(128 * 128),
        d_v_scales: alloc(128 * 4),
        h_stage: PinnedHostBuffer::alloc_aligned(&ctx, 512).expect("l0 stage"),
    };

    let mut ref_outputs = Vec::with_capacity(16);
    l0_reset_kv(&mut list, &mut b);
    for (pos, inp) in data.step_inputs.iter().enumerate() {
        l0_stage_in(&mut list, &mut b, inp);
        list.fill_zero(&mut b.d_res, None, &[]).expect("zero res");
        emit_l0_24l_step(&catalog, &mut b, pos as i32, &mut list, None);
        list.synchronize().expect("sync ref");
        ref_outputs.push(l0_read_norm(&mut list, &mut b));
    }
    assert_ne!(ref_outputs[0], ref_outputs[1], "pos 0 vs 1 must diverge");
    assert_ne!(ref_outputs[1], ref_outputs[15], "pos 1 vs 15 must diverge");

    let mut imm_sub = Vec::with_capacity(16 * MEAS);
    let mut imm_e2e = Vec::with_capacity(16 * MEAS);
    for pass in 0..(WARMUP + MEAS) {
        l0_reset_kv(&mut list, &mut b);
        for (pos, inp) in data.step_inputs.iter().enumerate() {
            l0_stage_in(&mut list, &mut b, inp);
            let t0 = Instant::now();
            list.fill_zero(&mut b.d_res, None, &[]).expect("zero res");
            emit_l0_24l_step(&catalog, &mut b, pos as i32, &mut list, None);
            let sub = t0.elapsed().as_secs_f64() * 1e6;
            list.synchronize().expect("sync imm");
            let e2e = t0.elapsed().as_secs_f64() * 1e6;
            if pass >= WARMUP {
                imm_sub.push(sub);
                imm_e2e.push(e2e);
            }
        }
    }

    let mut mgraph = CommandListGraph::new_mutable_in_order(&ctx).expect("mutable graph");
    let mut dyn_cmds = Vec::with_capacity(48);
    mgraph.fill_zero(&mut b.d_res, None, &[]).expect("zero res");
    emit_l0_24l_step(&catalog, &mut b, 0, &mut mgraph, Some(&mut dyn_cmds));
    mgraph.close().expect("close mutable graph");
    assert_eq!(mgraph.launch_count(), 217);
    assert_eq!(dyn_cmds.len(), 48);
    let addrs = b.addrs();

    let patch_mgraph = |mg: &mut CommandListGraph, pos: i32| {
        let blobs: Vec<[u8; 112]> = dyn_cmds
            .iter()
            .map(|&(_, kind)| match kind {
                L0DynKind::KvWrite { swa_ring_cap } => {
                    make_kvwrite_params(&addrs, pos, swa_ring_cap)
                        .finalized_at_pos(pos)
                        .to_le_bytes()
                }
                L0DynKind::GqaDecode {
                    swa_window,
                    swa_ring_cap,
                } => make_gqa64_params(&addrs, pos, swa_window, swa_ring_cap)
                    .finalized_decode_at_pos(pos)
                    .0
                    .to_le_bytes(),
            })
            .collect();
        let upds: Vec<_> = dyn_cmds
            .iter()
            .zip(blobs.iter())
            .map(|(&(command_id, _), bytes)| MutableKernelArgUpdate {
                command_id,
                arg_index: 0,
                value_bytes: bytes.as_slice(),
            })
            .collect();
        mg.update_mutable_kernel_args(&upds).expect("patch mgraph");
    };

    l0_reset_kv(&mut list, &mut b);
    for (pos, inp) in data.step_inputs.iter().enumerate() {
        l0_stage_in(&mut list, &mut b, inp);
        patch_mgraph(&mut mgraph, pos as i32);
        mgraph.replay_on_queue(&mut queue).expect("replay mgraph");
        queue.synchronize().expect("sync mgraph");
        assert_eq!(
            l0_read_norm(&mut list, &mut b),
            ref_outputs[pos],
            "L0 MutableCmdListExp pos={pos} parity mismatch"
        );
    }

    let mut mut_sub = Vec::with_capacity(16 * MEAS);
    let mut mut_e2e = Vec::with_capacity(16 * MEAS);
    for pass in 0..(WARMUP + MEAS) {
        l0_reset_kv(&mut list, &mut b);
        for (pos, inp) in data.step_inputs.iter().enumerate() {
            l0_stage_in(&mut list, &mut b, inp);
            let t0 = Instant::now();
            patch_mgraph(&mut mgraph, pos as i32);
            mgraph.replay_on_queue(&mut queue).expect("replay mgraph");
            let sub = t0.elapsed().as_secs_f64() * 1e6;
            queue.synchronize().expect("sync mgraph");
            let e2e = t0.elapsed().as_secs_f64() * 1e6;
            if pass >= WARMUP {
                mut_sub.push(sub);
                mut_e2e.push(e2e);
            }
        }
    }

    (
        ref_outputs,
        summarize_us(&mut imm_sub),
        summarize_us(&mut imm_e2e),
        summarize_us(&mut mut_sub),
        summarize_us(&mut mut_e2e),
    )
}

#[derive(Clone, Copy)]
enum XePatchRole {
    PosStart,
    KvLen,
}

fn rec_rmsnorm(builder: &mut XePrebakedBuilder, k: &LoadedKernel, x: u64, w: u64, y: u64) {
    let (hidden, chunks, inv_h, eps) = (256i32, 4i32, 1.0f32 / 256.0f32, 1e-5f32);
    builder
        .record_kernel(
            k,
            [16, 1, 1],
            [1, 1, 1],
            &[
                XeKernelArg::DevicePtr(x),
                XeKernelArg::from_pod(&hidden),
                XeKernelArg::DevicePtr(y),
                XeKernelArg::from_pod(&chunks),
                XeKernelArg::DevicePtr(w),
                XeKernelArg::from_pod(&inv_h),
                XeKernelArg::from_pod(&eps),
            ],
            &[],
        )
        .expect("rec rmsnorm");
}

fn rec_res_inplace(builder: &mut XePrebakedBuilder, k: &LoadedKernel, acc: u64, addend: u64) {
    let chunks = 2u64;
    builder
        .record_kernel(
            k,
            [8, 1, 1],
            [1, 1, 1],
            &[
                XeKernelArg::from_pod(&chunks),
                XeKernelArg::DevicePtr(acc),
                XeKernelArg::DevicePtr(addend),
                XeKernelArg::DevicePtr(acc),
            ],
            &[],
        )
        .expect("rec res");
}

fn record_xe_24l_prebaked(
    heap: &InstructionHeap,
    private_va: u64,
    addrs: &Lever2Addrs,
) -> (XePrebakedBuilder, Vec<(RelativePatchField, XePatchRole)>) {
    let k_rms = heap.find_containing(RMSNORM_FAST_256).expect("rms").clone();
    let k_q8 = heap.find_containing(Q8_G128_SK2).expect("q8").clone();
    let k_kvw = heap
        .find_containing(QKV_ROPE_KVWRITE_64)
        .expect("kvw")
        .clone();
    let k_gqa = heap.find_containing(GQA64_DECODE_SK1).expect("gqa").clone();
    let k_res = heap.find_containing(RESIDUAL_ADD_1D).expect("res").clone();

    let qkv_p = make_q8_params(
        addrs.d_norm,
        addrs.d_qkv_qw,
        addrs.d_qkv_sc,
        addrs.d_qkv,
        512,
    );
    let o_p = make_q8_params(
        addrs.d_attn_out,
        addrs.d_o_qw,
        addrs.d_o_sc,
        addrs.d_mlp_out,
        256,
    );
    let mlp_p = make_q8_params(
        addrs.d_norm,
        addrs.d_o_qw,
        addrs.d_o_sc,
        addrs.d_mlp_out,
        256,
    );

    let mut builder = XePrebakedBuilder::new(heap, private_va);
    builder
        .record_zero_fill(addrs.d_res, 512)
        .expect("zero res");
    let mut patch_fields = Vec::with_capacity(96);

    for layer in 0..24 {
        let (swa_window, swa_ring_cap) = lever2_swa(layer);
        let x_va = if layer == 0 { addrs.d_in } else { addrs.d_res };
        rec_rmsnorm(&mut builder, &k_rms, x_va, addrs.d_norm_w, addrs.d_norm);
        builder
            .record_kernel(
                &k_q8,
                [16, 1, 1],
                [4, 1, 1],
                &[XeKernelArg::ByValue(&qkv_p)],
                &[],
            )
            .expect("rec qkv");

        let kv_b = make_kvwrite_params(addrs, 0, swa_ring_cap)
            .finalized_at_pos(0)
            .to_le_bytes();
        let kv_slots = builder
            .record_kernel(
                &k_kvw,
                [16, 1, 1],
                [1, 1, 1],
                &[XeKernelArg::ByValue(&kv_b)],
                &[(0, 84)],
            )
            .expect("rec kvwrite");
        patch_fields.push((kv_slots[0], XePatchRole::PosStart));

        let gqa_b = make_gqa64_params(addrs, 0, swa_window, swa_ring_cap)
            .finalized_decode_at_pos(0)
            .0
            .to_le_bytes();
        let gqa_slots = builder
            .record_kernel(
                &k_gqa,
                [1, 1, 1],
                [1, 4, 1],
                &[XeKernelArg::ByValue(&gqa_b)],
                &[(0, 68), (0, 96), (0, 100)],
            )
            .expect("rec gqa");
        patch_fields.push((gqa_slots[0], XePatchRole::PosStart));
        patch_fields.push((gqa_slots[1], XePatchRole::KvLen));
        patch_fields.push((gqa_slots[2], XePatchRole::KvLen));

        builder
            .record_kernel(
                &k_q8,
                [16, 1, 1],
                [2, 1, 1],
                &[XeKernelArg::ByValue(&o_p)],
                &[],
            )
            .expect("rec o");
        rec_res_inplace(&mut builder, &k_res, addrs.d_res, addrs.d_mlp_out);
        rec_rmsnorm(
            &mut builder,
            &k_rms,
            addrs.d_res,
            addrs.d_norm_w,
            addrs.d_norm,
        );
        builder
            .record_kernel(
                &k_q8,
                [16, 1, 1],
                [2, 1, 1],
                &[XeKernelArg::ByValue(&mlp_p)],
                &[],
            )
            .expect("rec mlp");
        rec_res_inplace(&mut builder, &k_res, addrs.d_res, addrs.d_mlp_out);
    }
    rec_rmsnorm(
        &mut builder,
        &k_rms,
        addrs.d_res,
        addrs.d_norm_w,
        addrs.d_norm,
    );
    assert_eq!(builder.launch_count(), 217);
    (builder, patch_fields)
}

fn run_lever2_prebaked_and_selfdrive() {
    const WARMUP: usize = 2;
    const MEAS: usize = 5;

    let (pack_path, pack) = load_pack_and_path();
    let data = build_lever2_data();
    let (ref_outputs, l0_imm_sub, l0_imm_e2e, l0_mut_sub, l0_mut_e2e) =
        run_lever2_l0_baselines(&pack_path, &data);

    let device = XeDevice::open_default().expect("open xe device");
    let mut dispatcher = XeDispatcher::new(&device).expect("dispatcher");
    let heap = InstructionHeap::from_zebin_pack(&device, &pack).expect("instruction heap");

    let mut d_in = XeBuffer::alloc_vram_mappable(&device, 512).expect("d_in");
    let d_res = XeBuffer::alloc_vram(&device, 512).expect("d_res");
    let d_norm = XeBuffer::alloc_vram(&device, 512).expect("d_norm");
    let d_qkv = XeBuffer::alloc_vram(&device, 1024).expect("d_qkv");
    let d_q_rot = XeBuffer::alloc_vram(&device, 512).expect("d_q_rot");
    let d_attn_out = XeBuffer::alloc_vram(&device, 512).expect("d_attn_out");
    let d_mlp_out = XeBuffer::alloc_vram(&device, 512).expect("d_mlp_out");
    let d_norm_w = XeBuffer::alloc_vram(&device, data.norm_w.len()).expect("d_norm_w");
    let d_qkv_qw = XeBuffer::alloc_vram(&device, data.qkv_qw.len()).expect("d_qkv_qw");
    let d_qkv_sc = XeBuffer::alloc_vram(&device, data.qkv_sc.len()).expect("d_qkv_sc");
    let d_o_qw = XeBuffer::alloc_vram(&device, data.o_qw.len()).expect("d_o_qw");
    let d_o_sc = XeBuffer::alloc_vram(&device, data.o_sc.len()).expect("d_o_sc");
    let d_sinks = XeBuffer::alloc_vram(&device, data.sinks.len()).expect("d_sinks");
    let d_rope_cos = XeBuffer::alloc_vram(&device, data.rope_cos.len()).expect("d_rope_cos");
    let d_rope_sin = XeBuffer::alloc_vram(&device, data.rope_sin.len()).expect("d_rope_sin");
    let d_pt = XeBuffer::alloc_vram(&device, data.pt.len()).expect("d_pt");
    let d_k_pages = XeBuffer::alloc_vram(&device, 128 * 128).expect("d_k_pages");
    let d_k_scales = XeBuffer::alloc_vram(&device, 128 * 4).expect("d_k_scales");
    let d_v_pages = XeBuffer::alloc_vram(&device, 128 * 128).expect("d_v_pages");
    let d_v_scales = XeBuffer::alloc_vram(&device, 128 * 4).expect("d_v_scales");

    for (buf, bytes) in [
        (&d_norm_w, data.norm_w.as_slice()),
        (&d_qkv_qw, data.qkv_qw.as_slice()),
        (&d_qkv_sc, data.qkv_sc.as_slice()),
        (&d_o_qw, data.o_qw.as_slice()),
        (&d_o_sc, data.o_sc.as_slice()),
        (&d_sinks, data.sinks.as_slice()),
        (&d_rope_cos, data.rope_cos.as_slice()),
        (&d_rope_sin, data.rope_sin.as_slice()),
        (&d_pt, data.pt.as_slice()),
    ] {
        upload_xe_vram(&device, &mut dispatcher, buf, bytes);
    }

    let zero_kv_host = XeBuffer::alloc_host(&device, 128 * 128).expect("zero_kv");
    let reset_xe_kv = |disp: &mut XeDispatcher| {
        for (dst, len) in [
            (&d_k_pages, 128 * 128),
            (&d_k_scales, 128 * 4),
            (&d_v_pages, 128 * 128),
            (&d_v_scales, 128 * 4),
        ] {
            disp.copy_buffer_bcs(&zero_kv_host, dst, len)
                .expect("zero kv");
        }
    };

    let addrs = Lever2Addrs {
        d_in: d_in.gpu_va(),
        d_res: d_res.gpu_va(),
        d_norm: d_norm.gpu_va(),
        d_qkv: d_qkv.gpu_va(),
        d_q_rot: d_q_rot.gpu_va(),
        d_attn_out: d_attn_out.gpu_va(),
        d_mlp_out: d_mlp_out.gpu_va(),
        d_norm_w: d_norm_w.gpu_va(),
        d_qkv_qw: d_qkv_qw.gpu_va(),
        d_qkv_sc: d_qkv_sc.gpu_va(),
        d_o_qw: d_o_qw.gpu_va(),
        d_o_sc: d_o_sc.gpu_va(),
        d_sinks: d_sinks.gpu_va(),
        d_rope_cos: d_rope_cos.gpu_va(),
        d_rope_sin: d_rope_sin.gpu_va(),
        d_pt: d_pt.gpu_va(),
        d_k_pages: d_k_pages.gpu_va(),
        d_k_scales: d_k_scales.gpu_va(),
        d_v_pages: d_v_pages.gpu_va(),
        d_v_scales: d_v_scales.gpu_va(),
    };

    // Mode (c): Direct-xe WC Pre-Baked Batch (CPU direct writes + single EXEC).
    let (builder_c, rel_c) =
        record_xe_24l_prebaked(&heap, dispatcher.private_scratch_gpu_va(), &addrs);
    let rel_fields_c: Vec<_> = rel_c.iter().map(|(f, _)| *f).collect();
    let (mut prebaked, slots_c) = builder_c
        .finish_standalone(&device, &rel_fields_c)
        .expect("finish standalone");
    let roles_c: Vec<_> = slots_c
        .into_iter()
        .zip(rel_c.iter().map(|(_, r)| *r))
        .collect();

    reset_xe_kv(&mut dispatcher);
    for (pos, inp) in data.step_inputs.iter().enumerate() {
        d_in.write_bytes(0, inp).expect("write d_in");
        for &(slot, role) in &roles_c {
            let val = match role {
                XePatchRole::PosStart => pos as u32,
                XePatchRole::KvLen => (pos + 1) as u32,
            };
            prebaked.patch_u32(slot, val).expect("patch u32");
        }
        prebaked.exec_and_wait().expect("exec prebaked");
        assert_eq!(
            download_xe_vram(&device, &mut dispatcher, &d_norm, 512),
            ref_outputs[pos],
            "Direct-xe WC Pre-Baked pos={pos} parity mismatch vs L0"
        );
    }

    let mut xe_c_patch = Vec::with_capacity(16 * MEAS);
    let mut xe_c_e2e = Vec::with_capacity(16 * MEAS);
    for pass in 0..(WARMUP + MEAS) {
        reset_xe_kv(&mut dispatcher);
        for (pos, inp) in data.step_inputs.iter().enumerate() {
            d_in.write_bytes(0, inp).expect("write d_in");
            let t0 = Instant::now();
            for &(slot, role) in &roles_c {
                let val = match role {
                    XePatchRole::PosStart => pos as u32,
                    XePatchRole::KvLen => (pos + 1) as u32,
                };
                prebaked.patch_u32(slot, val).expect("patch u32");
            }
            let p_us = t0.elapsed().as_secs_f64() * 1e6;
            prebaked.exec_and_wait().expect("exec prebaked");
            let e_us = t0.elapsed().as_secs_f64() * 1e6;
            if pass >= WARMUP {
                xe_c_patch.push(p_us);
                xe_c_e2e.push(e_us);
            }
        }
    }

    // Mode (d): Direct-xe GPU-Side MI_COPY_MEM_MEM 16-Step Self-Drive (1 single EXEC).
    let (builder_d, rel_d) =
        record_xe_24l_prebaked(&heap, dispatcher.private_scratch_gpu_va(), &addrs);
    let rel_fields_d: Vec<_> = rel_d.iter().map(|(f, _)| *f).collect();
    let (sub_batch, slots_d) = builder_d
        .finish_second_level(&device, &rel_fields_d)
        .expect("finish 2nd level");
    let roles_d: Vec<_> = slots_d
        .into_iter()
        .zip(rel_d.iter().map(|(_, r)| *r))
        .collect();

    let all_inputs_flat: Vec<u8> = data.step_inputs.iter().flatten().copied().collect();
    let d_all_inputs = XeBuffer::alloc_vram(&device, all_inputs_flat.len()).expect("all_in");
    upload_xe_vram(&device, &mut dispatcher, &d_all_inputs, &all_inputs_flat);
    let d_all_outputs = XeBuffer::alloc_vram(&device, 16 * 512).expect("all_out");
    let step_consts: Vec<u8> = (0..17u32).flat_map(u32::to_le_bytes).collect();
    let d_step_consts = XeBuffer::alloc_vram(&device, step_consts.len()).expect("consts");
    upload_xe_vram(&device, &mut dispatcher, &d_step_consts, &step_consts);

    let step_plans: Vec<SelfDriveStepPlan> = (0..16)
        .map(|pos| SelfDriveStepPlan {
            src_input_va: d_all_inputs.gpu_va() + (pos as u64) * 512,
            dst_output_va: d_all_outputs.gpu_va() + (pos as u64) * 512,
            dword_patches: roles_d
                .iter()
                .map(|&(slot, role)| {
                    let idx = match role {
                        XePatchRole::PosStart => pos,
                        XePatchRole::KvLen => pos + 1,
                    };
                    (d_step_consts.gpu_va() + (idx as u64) * 4, slot)
                })
                .collect(),
        })
        .collect();

    let mut self_drive = XeSelfDriveBatch::build(
        &device,
        &sub_batch,
        d_in.gpu_va(),
        512 / 4,
        d_norm.gpu_va(),
        512 / 4,
        &step_plans,
    )
    .expect("build self-drive");
    assert!(device.vram_used_bytes() <= DEFAULT_VRAM_BUDGET_BYTES);

    reset_xe_kv(&mut dispatcher);
    self_drive
        .exec_all_steps_and_wait()
        .expect("exec self-drive verify");
    let all_got = download_xe_vram(&device, &mut dispatcher, &d_all_outputs, 16 * 512);
    for (pos, expected) in ref_outputs.iter().enumerate() {
        assert_eq!(
            &all_got[pos * 512..(pos + 1) * 512],
            expected.as_slice(),
            "Direct-xe GPU MI_COPY_MEM_MEM Self-Drive pos={pos} parity mismatch vs L0"
        );
    }

    let mut sd_total = Vec::with_capacity(10);
    for pass in 0..(WARMUP + 10) {
        reset_xe_kv(&mut dispatcher);
        let t0 = Instant::now();
        self_drive.exec_all_steps_and_wait().expect("exec sd");
        let elapsed = t0.elapsed().as_secs_f64() * 1e6;
        if pass >= WARMUP {
            sd_total.push(elapsed);
        }
    }

    let xe_c_p = summarize_us(&mut xe_c_patch);
    let xe_c_e = summarize_us(&mut xe_c_e2e);
    let sd_t = summarize_us(&mut sd_total);
    let (sd_step_med, sd_step_p95) = (sd_t.med_us / 16.0, sd_t.p95_us / 16.0);

    let (dpas_sw, grf_sw, cfe_sw) = prebaked.mode_switches();
    eprintln!(
        "=== [Lever 2] 24L / 217 Launches / 16 Dynamic Pos Steps (PR #182 Isomorphic, vram={:.1} MiB, mode_sw=dpas:{dpas_sw}/grf:{grf_sw}/cfe:{cfe_sw}) ===",
        (device.vram_used_bytes() as f64) / (1024.0 * 1024.0)
    );
    eprintln!(
        "  (a) L0 ImmediateList:                 submit={:6.1} us  e2e_med={:6.1} us  e2e_p95={:6.1} us  [REF 16/16]",
        l0_imm_sub.med_us, l0_imm_e2e.med_us, l0_imm_e2e.p95_us
    );
    eprintln!(
        "  (b) L0 MutableCmdListExp (48x112B):   submit={:6.1} us  e2e_med={:6.1} us  e2e_p95={:6.1} us  vs_imm={:.2}x  [16/16 BIT-EXACT]",
        l0_mut_sub.med_us,
        l0_mut_e2e.med_us,
        l0_mut_e2e.p95_us,
        l0_imm_e2e.med_us / l0_mut_e2e.med_us.max(1e-3)
    );
    eprintln!(
        "  (c) Direct-xe WC Pre-Baked Batch:     patch ={:6.2} us  e2e_med={:6.1} us  e2e_p95={:6.1} us  vs_imm={:.2}x  vs_mut={:.2}x  [16/16 BIT-EXACT]",
        xe_c_p.med_us,
        xe_c_e.med_us,
        xe_c_e.p95_us,
        l0_imm_e2e.med_us / xe_c_e.med_us.max(1e-3),
        l0_mut_e2e.med_us / xe_c_e.med_us.max(1e-3)
    );
    eprintln!(
        "  (d) Direct-xe GPU MI_COPY_MEM_MEM:    16-step={:6.1} us  per_step_med={:6.1} us  p95={:6.1} us  vs_imm={:.2}x  vs_mut={:.2}x  [16/16 BIT-EXACT]",
        sd_t.med_us,
        sd_step_med,
        sd_step_p95,
        l0_imm_e2e.med_us / sd_step_med.max(1e-3),
        l0_mut_e2e.med_us / sd_step_med.max(1e-3)
    );
}

// ============================================================================
// Lever 3 — VRAM-to-VRAM CCS <-> BCS Hardware Timeline Interlock (0 PCIe polling!)
// ============================================================================

fn run_lever3_l0_modes(
    pack_path: &Path,
    waves_data: &[Vec<u8>],
    bias_data: &[u8],
    compute_reps: usize,
) -> (Vec<u8>, TimingStats, TimingStats) {
    const WARMUP: usize = 3;
    const MEAS: usize = 12;
    let (n_waves, tile_bytes) = (waves_data.len(), waves_data[0].len());
    let elems = (tile_bytes / 2) as i32;

    let ctx = L0Context::new().expect("L0Context");
    let catalog = KernelCatalog::load_from_source(
        &ctx,
        &KernelSource::EnvOverride(pack_path.to_path_buf()),
        &[KernelUnit::NormsRope],
    )
    .expect("load NormsRope");
    let misc = MiscKernels::new(&catalog);
    let mut comp_list = ImmediateList::new(&ctx, QueueKind::Compute).expect("l0 comp");
    let mut copy_list = ImmediateList::new(&ctx, QueueKind::Copy).expect("l0 copy");

    let h_waves: Vec<PinnedHostBuffer> = waves_data
        .iter()
        .map(|w| {
            let mut h = PinnedHostBuffer::alloc_aligned(&ctx, tile_bytes).expect("h_wave");
            h.write_bytes(w).expect("write h_wave");
            h
        })
        .collect();
    let d_bias = upload_l0_dev(&ctx, &mut comp_list, bias_data);
    let mut d_bank0 = DeviceBuffer::alloc_aligned(&ctx, tile_bytes).expect("bank0");
    let mut d_bank1 = DeviceBuffer::alloc_aligned(&ctx, tile_bytes).expect("bank1");
    let mut d_tmp = DeviceBuffer::alloc_aligned(&ctx, tile_bytes).expect("tmp");
    let mut d_accum = DeviceBuffer::alloc_aligned(&ctx, tile_bytes).expect("accum");
    let mut h_out = PinnedHostBuffer::alloc_aligned(&ctx, tile_bytes).expect("h_out");

    let mut seq_us = Vec::with_capacity(MEAS);
    let mut ref_out = Vec::new();
    for iter in 0..(WARMUP + MEAS) {
        comp_list.fill_zero(&mut d_accum, None, &[]).expect("zero");
        comp_list.synchronize().expect("sync zero");
        let t0 = Instant::now();
        for w in &h_waves {
            comp_list
                .copy_h2d(&mut d_bank0, w, tile_bytes, None, &[])
                .expect("seq h2d");
            for _ in 0..compute_reps {
                misc.residual_add_f16(
                    &mut comp_list,
                    d_bank0.as_typed_ref().expect("b0"),
                    d_bias.as_typed_ref().expect("bias"),
                    d_tmp.as_typed_mut().expect("tmp"),
                    1,
                    elems,
                    None,
                    &[],
                )
                .expect("seq res");
            }
            misc.residual_add_f16_inplace(
                &mut comp_list,
                d_accum.as_typed_mut().expect("acc"),
                d_tmp.as_typed_ref().expect("tmp"),
                1,
                elems,
                None,
                &[],
            )
            .expect("seq acc");
        }
        comp_list.synchronize().expect("sync seq");
        let dt = t0.elapsed().as_secs_f64() * 1e6;
        if iter == 0 {
            comp_list
                .copy_d2h(&mut h_out, &d_accum, tile_bytes, None, &[])
                .expect("d2h ref");
            comp_list.synchronize().expect("sync ref");
            ref_out = h_out.as_bytes()[..tile_bytes].to_vec();
        }
        if iter >= WARMUP {
            seq_us.push(dt);
        }
    }

    let pool = EventPool::new(&ctx, (n_waves * 2) as u32).expect("event pool");
    let copy_done: Vec<_> = (0..n_waves)
        .map(|_| pool.create_event().expect("ev"))
        .collect();
    let comp_done: Vec<_> = (0..n_waves)
        .map(|_| pool.create_event().expect("ev"))
        .collect();

    let mut ovl_us = Vec::with_capacity(MEAS);
    for iter in 0..(WARMUP + MEAS) {
        for ev in copy_done.iter().chain(comp_done.iter()) {
            ev.reset().expect("reset ev");
        }
        comp_list.fill_zero(&mut d_accum, None, &[]).expect("zero");
        comp_list.synchronize().expect("sync zero");

        let t0 = Instant::now();
        for w in 0..n_waves {
            let bank = if w.is_multiple_of(2) {
                &mut d_bank0
            } else {
                &mut d_bank1
            };
            let wait_comp: [&xedeek_l0::Event; 1];
            let copy_waits: &[&xedeek_l0::Event] = if w >= 2 {
                wait_comp = [&comp_done[w - 2]];
                &wait_comp
            } else {
                &[]
            };
            copy_list
                .copy_h2d(
                    bank,
                    &h_waves[w],
                    tile_bytes,
                    Some(&copy_done[w]),
                    copy_waits,
                )
                .expect("ovl h2d");

            let wait_copy = [&copy_done[w]];
            for rep in 0..compute_reps {
                let waits: &[&xedeek_l0::Event] = if rep == 0 { &wait_copy } else { &[] };
                misc.residual_add_f16(
                    &mut comp_list,
                    bank.as_typed_ref().expect("bank"),
                    d_bias.as_typed_ref().expect("bias"),
                    d_tmp.as_typed_mut().expect("tmp"),
                    1,
                    elems,
                    None,
                    waits,
                )
                .expect("ovl res");
            }
            misc.residual_add_f16_inplace(
                &mut comp_list,
                d_accum.as_typed_mut().expect("acc"),
                d_tmp.as_typed_ref().expect("tmp"),
                1,
                elems,
                Some(&comp_done[w]),
                &[],
            )
            .expect("ovl acc");
        }
        comp_list.synchronize().expect("sync comp");
        copy_list.synchronize().expect("sync copy");
        let dt = t0.elapsed().as_secs_f64() * 1e6;
        if iter == 0 {
            comp_list
                .copy_d2h(&mut h_out, &d_accum, tile_bytes, None, &[])
                .expect("d2h ovl");
            comp_list.synchronize().expect("sync ovl");
            assert_eq!(
                &h_out.as_bytes()[..tile_bytes],
                ref_out.as_slice(),
                "L0 cross-queue Event overlap output mismatch"
            );
        }
        if iter >= WARMUP {
            ovl_us.push(dt);
        }
    }
    (
        ref_out,
        summarize_us(&mut seq_us),
        summarize_us(&mut ovl_us),
    )
}

fn run_lever3_vram_ccs_bcs_interlock() {
    const N_WAVES: usize = 16;
    const TILE_BYTES: usize = 1024 * 1024;
    const COMPUTE_REPS: usize = 16;
    const WARMUP: usize = 3;
    const MEAS: usize = 12;
    const SLOT_BCS_DONE: usize = 0;
    const SLOT_CCS_DONE: usize = 1;

    let (pack_path, pack) = load_pack_and_path();
    let waves_data: Vec<Vec<u8>> = (0..N_WAVES)
        .map(|w| prng_f16_bytes(TILE_BYTES / 2, 0x3300 + (w as u64), 0.05))
        .collect();
    let bias_data = prng_f16_bytes(TILE_BYTES / 2, 0x33FF, 0.05);

    let (ref_out, l0_seq, l0_ovl) =
        run_lever3_l0_modes(&pack_path, &waves_data, &bias_data, COMPUTE_REPS);

    let device = XeDevice::open_default().expect("open xe device");
    let mut dispatcher = XeDispatcher::new(&device).expect("dispatcher");
    let heap = InstructionHeap::from_zebin_pack(&device, &pack).expect("instruction heap");
    let k_res = heap.find_containing(RESIDUAL_ADD_1D).expect("res").clone();

    let h_waves: Vec<XeBuffer> = waves_data
        .iter()
        .map(|w| {
            let mut h = XeBuffer::alloc_host(&device, TILE_BYTES).expect("h_wave");
            h.write_bytes(0, w).expect("write wave");
            h
        })
        .collect();
    let d_bank = [
        XeBuffer::alloc_vram(&device, TILE_BYTES).expect("bank0"),
        XeBuffer::alloc_vram(&device, TILE_BYTES).expect("bank1"),
    ];
    let d_bias = XeBuffer::alloc_vram(&device, TILE_BYTES).expect("bias");
    let d_tmp = XeBuffer::alloc_vram(&device, TILE_BYTES).expect("tmp");
    let d_accum = XeBuffer::alloc_vram(&device, TILE_BYTES).expect("accum");
    let zero_host = XeBuffer::alloc_host(&device, TILE_BYTES).expect("zero");
    upload_xe_vram(&device, &mut dispatcher, &d_bias, &bias_data);

    let chunks = ((TILE_BYTES / 2) / 128) as u64;
    let num_wgs = chunks.div_ceil(8) as u32;

    let mut xe_seq_us = Vec::with_capacity(MEAS);
    for iter in 0..(WARMUP + MEAS) {
        dispatcher
            .copy_buffer_bcs(&zero_host, &d_accum, TILE_BYTES)
            .expect("zero acc");
        let t0 = Instant::now();
        for h_w in &h_waves {
            dispatcher
                .copy_buffer_bcs(h_w, &d_bank[0], TILE_BYTES)
                .expect("xe seq h2d");
            for _ in 0..COMPUTE_REPS {
                dispatcher
                    .dispatch_kernel(
                        &heap,
                        &k_res,
                        [8, 1, 1],
                        [num_wgs, 1, 1],
                        &[
                            XeKernelArg::from_pod(&chunks),
                            XeKernelArg::DevicePtr(d_bank[0].gpu_va()),
                            XeKernelArg::DevicePtr(d_bias.gpu_va()),
                            XeKernelArg::DevicePtr(d_tmp.gpu_va()),
                        ],
                    )
                    .expect("xe seq res");
            }
            dispatcher
                .dispatch_kernel(
                    &heap,
                    &k_res,
                    [8, 1, 1],
                    [num_wgs, 1, 1],
                    &[
                        XeKernelArg::from_pod(&chunks),
                        XeKernelArg::DevicePtr(d_accum.gpu_va()),
                        XeKernelArg::DevicePtr(d_tmp.gpu_va()),
                        XeKernelArg::DevicePtr(d_accum.gpu_va()),
                    ],
                )
                .expect("xe seq acc");
        }
        let dt = t0.elapsed().as_secs_f64() * 1e6;
        if iter == 0 {
            assert_eq!(
                download_xe_vram(&device, &mut dispatcher, &d_accum, TILE_BYTES),
                ref_out,
                "Direct-xe Sequential output mismatch vs L0"
            );
        }
        if iter >= WARMUP {
            xe_seq_us.push(dt);
        }
    }

    let mut timeline = XeVramTimeline::new(&device).expect("vram timeline");
    let mut bcs_dw = Vec::new();
    for (idx, h_w) in h_waves.iter().enumerate() {
        let wave = (idx + 1) as u32;
        if wave >= 3 {
            encode_vram_semaphore_wait(&timeline, SLOT_CCS_DONE, wave - 2, &mut bcs_dw)
                .expect("bcs wait ccs");
        }
        xedeek_l0::xe_direct::dispatch::encode_bcs_copy_packets(
            h_w.gpu_va(),
            XeBufferPlacement::System,
            d_bank[idx % 2].gpu_va(),
            XeBufferPlacement::Vram,
            TILE_BYTES,
            &mut bcs_dw,
        )
        .expect("bcs copy");
        encode_vram_signal_bcs(&timeline, SLOT_BCS_DONE, wave, &mut bcs_dw).expect("bcs sig");
    }
    let mut bcs_batch =
        XeAsyncBatch::build(&device, device.bcs_queue_id(), &[], bcs_dw).expect("bcs batch");

    let mut ccs_builder = XePrebakedBuilder::new(&heap, dispatcher.private_scratch_gpu_va());
    for idx in 0..N_WAVES {
        let wave = (idx + 1) as u32;
        let mut wait_dw = Vec::with_capacity(12);
        encode_vram_semaphore_wait(&timeline, SLOT_BCS_DONE, wave, &mut wait_dw)
            .expect("ccs wait bcs");
        xedeek_l0::xe_direct::prebaked::encode_post_patch_barrier(&mut wait_dw);
        ccs_builder.record_raw_dwords(wait_dw);

        let bank_va = d_bank[idx % 2].gpu_va();
        for _ in 0..COMPUTE_REPS {
            ccs_builder
                .record_kernel(
                    &k_res,
                    [8, 1, 1],
                    [num_wgs, 1, 1],
                    &[
                        XeKernelArg::from_pod(&chunks),
                        XeKernelArg::DevicePtr(bank_va),
                        XeKernelArg::DevicePtr(d_bias.gpu_va()),
                        XeKernelArg::DevicePtr(d_tmp.gpu_va()),
                    ],
                    &[],
                )
                .expect("ccs res");
        }
        ccs_builder
            .record_kernel(
                &k_res,
                [8, 1, 1],
                [num_wgs, 1, 1],
                &[
                    XeKernelArg::from_pod(&chunks),
                    XeKernelArg::DevicePtr(d_accum.gpu_va()),
                    XeKernelArg::DevicePtr(d_tmp.gpu_va()),
                    XeKernelArg::DevicePtr(d_accum.gpu_va()),
                ],
                &[],
            )
            .expect("ccs acc");

        let mut sig_dw = Vec::with_capacity(12);
        encode_vram_signal_ccs(&timeline, SLOT_CCS_DONE, wave, &mut sig_dw).expect("ccs sig");
        ccs_builder.record_raw_dwords(sig_dw);
    }
    let (mut ccs_batch, _) = ccs_builder
        .finish_standalone(&device, &[])
        .expect("ccs batch");

    let vram_used = device.vram_used_bytes();
    assert!(
        vram_used <= LEVER3_MAX_VRAM_BYTES,
        "Lever 3 VRAM {vram_used} B exceeds 48 MiB cap"
    );

    let mut xe_ovl_us = Vec::with_capacity(MEAS);
    for iter in 0..(WARMUP + MEAS) {
        dispatcher
            .copy_buffer_bcs(&zero_host, &d_accum, TILE_BYTES)
            .expect("zero acc");
        timeline.reset_slots(2).expect("reset timeline");
        let t0 = Instant::now();
        let bcs_seq = bcs_batch.submit_async().expect("submit bcs");
        let ccs_seq = ccs_batch.submit_async().expect("submit ccs");
        bcs_batch.wait(bcs_seq).expect("wait bcs");
        ccs_batch.wait(ccs_seq).expect("wait ccs");
        let dt = t0.elapsed().as_secs_f64() * 1e6;
        if iter == 0 {
            assert_eq!(
                download_xe_vram(&device, &mut dispatcher, &d_accum, TILE_BYTES),
                ref_out,
                "Direct-xe VRAM CCS<->BCS Timeline Interlock output mismatch vs L0"
            );
        }
        if iter >= WARMUP {
            xe_ovl_us.push(dt);
        }
    }

    let xe_seq = summarize_us(&mut xe_seq_us);
    let xe_ovl = summarize_us(&mut xe_ovl_us);
    eprintln!(
        "=== [Lever 3] VRAM-to-VRAM CCS<->BCS Timeline Interlock ({N_WAVES} waves x 1 MiB, vram={:.1} MiB) ===",
        (vram_used as f64) / (1024.0 * 1024.0)
    );
    eprintln!(
        "  (a) L0 Sequential:                    med={:7.1} us  p95={:7.1} us  [REF]",
        l0_seq.med_us, l0_seq.p95_us
    );
    eprintln!(
        "  (b) L0 Cross-Queue Event 2-Bank:      med={:7.1} us  p95={:7.1} us  vs_l0_seq={:.2}x  [BIT-EXACT]",
        l0_ovl.med_us,
        l0_ovl.p95_us,
        l0_seq.med_us / l0_ovl.med_us.max(1e-3)
    );
    eprintln!(
        "  (c) Direct-xe Sequential:             med={:7.1} us  p95={:7.1} us  vs_l0_seq={:.2}x  [BIT-EXACT]",
        xe_seq.med_us,
        xe_seq.p95_us,
        l0_seq.med_us / xe_seq.med_us.max(1e-3)
    );
    eprintln!(
        "  (d) Direct-xe VRAM CCS<->BCS Lock:    med={:7.1} us  p95={:7.1} us  vs_xe_seq={:.2}x  vs_l0_ev={:.2}x  [BIT-EXACT]",
        xe_ovl.med_us,
        xe_ovl.p95_us,
        xe_seq.med_us / xe_ovl.med_us.max(1e-3),
        l0_ovl.med_us / xe_ovl.med_us.max(1e-3)
    );
}

// ============================================================================
// Lever 4 — Zero-Copy io_uring O_DIRECT -> xe USERPTR -> BCS DMA to VRAM
// ============================================================================

struct TempFileGuard(PathBuf);

impl Drop for TempFileGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(&self.0);
    }
}

fn run_lever4_io_uring_userptr_zerocopy() {
    const TRANSFER_BYTES: usize = 16 * 1024 * 1024;
    const CHUNK_BYTES: usize = 1024 * 1024;
    const WARMUP: usize = 3;
    const MEAS: usize = 15;

    let device = XeDevice::open_default().expect("open xe device");
    let mut dispatcher = XeDispatcher::new(&device).expect("dispatcher");
    let d_vram = XeBuffer::alloc_vram(&device, TRANSFER_BYTES).expect("vram dst");
    let mut poison_host = XeBuffer::alloc_host(&device, TRANSFER_BYTES).expect("poison");
    poison_host
        .write_bytes(0, &vec![0xA5u8; TRANSFER_BYTES])
        .expect("fill poison");
    assert!(device.vram_used_bytes() <= DEFAULT_VRAM_BUDGET_BYTES);

    let mut pattern_buf = PageAlignedBuffer::alloc_zeroed(TRANSFER_BYTES).expect("pattern");
    let pattern_data = prng_bytes(TRANSFER_BYTES, 0x4400_CAFE);
    pattern_buf.copy_from_slice(&pattern_data);

    let tmp_path =
        std::env::temp_dir().join(format!("xedeek_lever4_o_direct_{}.bin", std::process::id()));
    let _guard = TempFileGuard(tmp_path.clone());
    write_o_direct_file(&tmp_path, &pattern_buf).expect("write O_DIRECT temp file");
    let file = open_o_direct_read(&tmp_path).expect("open O_DIRECT read");
    let mut reader = IoUringDirectReader::new(16).expect("io_uring reader");

    let mut staging = PageAlignedBuffer::alloc_zeroed(TRANSFER_BYTES).expect("staging");
    let mut host_bo = XeBuffer::alloc_host(&device, TRANSFER_BYTES).expect("host bo");
    let mut base_us = Vec::with_capacity(MEAS);
    for iter in 0..(WARMUP + MEAS) {
        if iter == 0 {
            dispatcher
                .copy_buffer_bcs(&poison_host, &d_vram, TRANSFER_BYTES)
                .expect("poison vram");
        }
        let t0 = Instant::now();
        reader
            .read_exact_into(&file, &mut staging, CHUNK_BYTES)
            .expect("o_direct staging read");
        host_bo.write_bytes(0, &staging).expect("memcpy to host_bo");
        dispatcher
            .copy_buffer_bcs(&host_bo, &d_vram, TRANSFER_BYTES)
            .expect("bcs host_bo -> vram");
        let dt = t0.elapsed().as_secs_f64() * 1e6;
        if iter == 0 {
            assert_eq!(
                download_xe_vram(&device, &mut dispatcher, &d_vram, TRANSFER_BYTES),
                pattern_data,
                "Lever 4 2-copy baseline readback mismatch"
            );
        }
        if iter >= WARMUP {
            base_us.push(dt);
        }
    }

    let mut userptr =
        XeUserptrBuffer::alloc_and_bind(&device, TRANSFER_BYTES, true).expect("bind userptr");
    let mut zc_steady_us = Vec::with_capacity(MEAS);
    for iter in 0..(WARMUP + MEAS) {
        if iter == 0 {
            dispatcher
                .copy_buffer_bcs(&poison_host, &d_vram, TRANSFER_BYTES)
                .expect("poison vram");
        }
        let t0 = Instant::now();
        reader
            .read_exact_into(&file, userptr.as_mut_slice(), CHUNK_BYTES)
            .expect("o_direct userptr read");
        dispatcher
            .copy_va_bcs(
                userptr.gpu_va(),
                XeBufferPlacement::System,
                d_vram.gpu_va(),
                XeBufferPlacement::Vram,
                TRANSFER_BYTES,
            )
            .expect("bcs userptr -> vram");
        let dt = t0.elapsed().as_secs_f64() * 1e6;
        if iter == 0 {
            assert_eq!(
                download_xe_vram(&device, &mut dispatcher, &d_vram, TRANSFER_BYTES),
                pattern_data,
                "Lever 4 zero-copy USERPTR steady-state readback mismatch"
            );
        }
        if iter >= WARMUP {
            zc_steady_us.push(dt);
        }
    }
    drop(userptr);

    let mut zc_oneshot_us = Vec::with_capacity(MEAS);
    for iter in 0..(WARMUP + MEAS) {
        if iter == 0 {
            dispatcher
                .copy_buffer_bcs(&poison_host, &d_vram, TRANSFER_BYTES)
                .expect("poison vram");
        }
        let t0 = Instant::now();
        let mut up =
            XeUserptrBuffer::alloc_and_bind(&device, TRANSFER_BYTES, true).expect("oneshot bind");
        reader
            .read_exact_into(&file, up.as_mut_slice(), CHUNK_BYTES)
            .expect("oneshot read");
        dispatcher
            .copy_va_bcs(
                up.gpu_va(),
                XeBufferPlacement::System,
                d_vram.gpu_va(),
                XeBufferPlacement::Vram,
                TRANSFER_BYTES,
            )
            .expect("oneshot bcs");
        drop(up);
        let dt = t0.elapsed().as_secs_f64() * 1e6;
        if iter == 0 {
            assert_eq!(
                download_xe_vram(&device, &mut dispatcher, &d_vram, TRANSFER_BYTES),
                pattern_data,
                "Lever 4 zero-copy USERPTR one-shot readback mismatch"
            );
        }
        if iter >= WARMUP {
            zc_oneshot_us.push(dt);
        }
    }

    let b_st = summarize_us(&mut base_us);
    let s_st = summarize_us(&mut zc_steady_us);
    let o_st = summarize_us(&mut zc_oneshot_us);
    let gbs = |us: f64| (TRANSFER_BYTES as f64) / (us * 1e3);

    eprintln!(
        "=== [Lever 4] Zero-Copy io_uring O_DIRECT -> xe USERPTR -> BCS DMA (16 MiB, vram={:.1} MiB) ===",
        (device.vram_used_bytes() as f64) / (1024.0 * 1024.0)
    );
    eprintln!(
        "  (a) 2-Copy Baseline (staging+memcpy+HostBO): med={:7.1} us  p95={:7.1} us  {:5.2} GB/s  [BIT-EXACT]",
        b_st.med_us,
        b_st.p95_us,
        gbs(b_st.med_us)
    );
    eprintln!(
        "  (b) Zero-Copy USERPTR (pre-bound steady):    med={:7.1} us  p95={:7.1} us  {:5.2} GB/s  speedup={:.2}x  [BIT-EXACT]",
        s_st.med_us,
        s_st.p95_us,
        gbs(s_st.med_us),
        b_st.med_us / s_st.med_us.max(1e-3)
    );
    eprintln!(
        "  (c) Zero-Copy USERPTR (one-shot bind+drop):  med={:7.1} us  p95={:7.1} us  {:5.2} GB/s  speedup={:.2}x  [BIT-EXACT]",
        o_st.med_us,
        o_st.p95_us,
        gbs(o_st.med_us),
        b_st.med_us / o_st.med_us.max(1e-3)
    );
}

#[test]
#[ignore = "requires live Arc A770 xe.ko GPU (run via xe-gpu-gate --test-threads=1)"]
fn xe_direct_lever1_pat_hugepages() {
    run_lever1_pat_hugepages();
}

#[test]
#[ignore = "requires live Arc A770 xe.ko GPU (run via xe-gpu-gate --test-threads=1)"]
fn xe_direct_lever2_prebaked_and_selfdrive() {
    run_lever2_prebaked_and_selfdrive();
}

#[test]
#[ignore = "requires live Arc A770 xe.ko GPU (run via xe-gpu-gate --test-threads=1)"]
fn xe_direct_lever3_vram_ccs_bcs_interlock() {
    run_lever3_vram_ccs_bcs_interlock();
}

#[test]
#[ignore = "requires live Arc A770 xe.ko GPU (run via xe-gpu-gate --test-threads=1)"]
fn xe_direct_lever4_io_uring_userptr_zerocopy() {
    run_lever4_io_uring_userptr_zerocopy();
}
