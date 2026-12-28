//! Offline packet/contract tests and live Arc A770 (`xe.ko`) verification gates for the
//! Direct Submission Persistent Ring (`XePersistentRing`).
//!
//! Live `#[ignore]` tests stay strictly within `<= 96 MiB` VRAM so they can run safely
//! alongside `xedeek.service` via `m3-gpu-gate` (`--test-threads=1`).

#![forbid(unsafe_code)]

use std::io::{BufRead, BufReader, Read, Write};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use xedeek_l0::xe_direct::dispatch::{encode_compute_walker_with_sync, pack_kernel_payload};
use xedeek_l0::xe_direct::packets_gen::{
    MiBatchBufferEnd, MiBatchBufferStart, MiSemaphoreWait, MiStoreDataImm, PipeControl,
};
use xedeek_l0::xe_direct::uapi::{
    DRM_XE_EXEC_QUEUE_LOW_LATENCY_HINT, DRM_XE_QUERY_CONFIG_FLAG_HAS_LOW_LATENCY,
};
use xedeek_l0::xe_direct::{
    encode_ring_ccs_preamble, encode_ring_park_slot, encode_ring_slot_tail, parse_idle_park_ms,
    parse_ring_enabled, ring_next_slot, ring_slot_cmd_offset, ring_slot_ioh_offset,
    InstructionHeap, LoadedKernel, VramDoorbellAddr, XeBuffer, XeBufferPlacement, XeDevice,
    XeDispatcher, XeGen, XeKernelArg, XePersistentRing, DEFAULT_VRAM_BUDGET_BYTES, RING_BO_BYTES,
    RING_IOH_RESERVED, RING_PARK_DWORDS, RING_PREFETCH_NOOP_DWORDS, RING_SLOTS, RING_SLOT_BYTES,
    RING_SLOT_CMD_BYTES, RING_SLOT_IOH_BYTES, RING_TAIL_DWORDS,
};
use xedeek_l0::{
    f16_bits_to_f32, f32_to_f16_bits, resolve_kernels_path, resolve_pack_path, splitmix64,
    DeviceBuffer, GpuBackendSelection, KernelCatalog, L0Context, L0Runtime, MiscKernels,
    PinnedHostBuffer, ZebinPack,
};

const ADD_F16_SYMBOL: &str =
    "launch_residual_add_f16ERN4sycl3_V15queueEPKNS2_6detail9half_impl4halfES9_PS7_ii";
const D2H_UC_SYMBOL: &str = "launch_xe_copy_d2h_uc";

// ============================================================================
// Offline Unit & Contract Tests (linear, zero control flow)
// ============================================================================

#[test]
fn ring_tail_encodes_vram_semaphore_wait_cc_invalidate_and_first_level_jump_gen125() {
    let host_mailbox_va = 0x0000_0010_0001_0000u64;
    let doorbell = VramDoorbellAddr::from_placement(0x0000_0010_0020_0000, XeBufferPlacement::Vram)
        .expect("vram doorbell");
    let next_cmd_va = 0x0000_0010_0046_0000u64;
    let mut out = Vec::new();
    encode_ring_slot_tail(
        XeGen::Gen125,
        host_mailbox_va,
        42,
        doorbell,
        43,
        next_cmd_va,
        false,
        &mut out,
    );

    // PIPE_CONTROL(6) + MI_SEMAPHORE_WAIT(4) + MI_NOOP(1024) + PIPE_CONTROL(6) + BBS(3).
    let pc_off = 10 + RING_PREFETCH_NOOP_DWORDS;
    let bbs_off = pc_off + 6;
    assert_eq!(out.len(), bbs_off + 3);
    assert!(out.len() <= RING_TAIL_DWORDS);

    // 1. Completion PIPE_CONTROL writing 64-bit seq to Host mailbox (keeps L3 hot: flush_llc=0).
    let expected_comp_pc = PipeControl {
        hdc_pipeline_flush_enable: true,
        untyped_data_port_cache_flush_enable: true,
        dc_flush_enable: true,
        pipe_control_flush_enable: true,
        command_streamer_stall_enable: true,
        post_sync_operation: PipeControl::POST_SYNC_OPERATION_WRITE_IMMEDIATE_DATA,
        destination_address_type: PipeControl::DAT_PPGTT,
        address: host_mailbox_va,
        immediate_data: 42,
        ..Default::default()
    }
    .encode();
    assert_eq!(&out[0..6], &expected_comp_pc);
    assert_eq!(out[1] & (1 << 26), 0);

    // 2. Gen12.5 MI_SEMAPHORE_WAIT polling strictly VRAM Doorbell VA (>= 43, PPGTT).
    assert_eq!(
        out[6],
        (28 << 23)
            | (MiSemaphoreWait::WAIT_MODE_POLLING_MODE << 15)
            | (MiSemaphoreWait::COMPARE_SAD_GREATER_THAN_OR_EQUAL_SDD << 12)
            | 2
    );
    assert_eq!(out[7], 43);
    assert_eq!(
        u64::from(out[8]) | (u64::from(out[9]) << 32),
        doorbell.gpu_va()
    );

    // 3. 4 KiB (1 page) MI_NOOP prefetch fence.
    assert_eq!(&out[10..pc_off], &[0u32; RING_PREFETCH_NOOP_DWORDS]);

    // 4. PIPE_CONTROL: CS stall + CC/State/Const/Tex/VF/L3-RO invalidate + QW post-sync, NO flush_llc.
    let expected_pc = PipeControl {
        command_streamer_stall_enable: true,
        command_cache_invalidate_enable: true,
        state_cache_invalidation_enable: true,
        constant_cache_invalidation_enable: true,
        texture_cache_invalidation_enable: true,
        vf_cache_invalidation_enable: true,
        l3_read_only_cache_invalidation_enable: true,
        pipe_control_flush_enable: true,
        post_sync_operation: PipeControl::POST_SYNC_OPERATION_WRITE_IMMEDIATE_DATA,
        destination_address_type: PipeControl::DAT_PPGTT,
        address: doorbell.scratch_gpu_va(),
        immediate_data: 42,
        ..Default::default()
    }
    .encode();
    assert_eq!(&out[pc_off..bbs_off], &expected_pc);
    assert_eq!(out[pc_off + 1] & (1 << 26), 0);

    // 5. First-level chained MI_BATCH_BUFFER_START (PPGTT bit 8 = 1, second-level bit 22 = 0).
    let expected_bbs = MiBatchBufferStart {
        address_space_indicator: MiBatchBufferStart::ASI_PPGTT,
        second_level_batch_buffer: MiBatchBufferStart::SECOND_LEVEL_BATCH_BUFFER_FIRST_LEVEL_BATCH,
        batch_buffer_start_address: next_cmd_va,
        ..Default::default()
    }
    .encode();
    assert_eq!(&out[bbs_off..bbs_off + 3], &expected_bbs);
    assert_eq!(out[bbs_off] & (1 << 22), 0);
}

#[test]
fn ring_tail_encodes_five_dword_semaphore_wait_on_xe2() {
    let host_mailbox_va = 0x0000_0010_0001_0000u64;
    let doorbell = VramDoorbellAddr::from_placement(0x0000_0010_0020_0000, XeBufferPlacement::Vram)
        .expect("vram doorbell");
    let next_cmd_va = 0x0000_0010_0046_0000u64;
    let mut out = Vec::new();
    encode_ring_slot_tail(
        XeGen::Xe2,
        host_mailbox_va,
        7,
        doorbell,
        8,
        next_cmd_va,
        true,
        &mut out,
    );

    // PIPE_CONTROL(6) + Xe2 MI_SEMAPHORE_WAIT(5) + MI_NOOP(1024) + PIPE_CONTROL(6) + BBS(3).
    let pc_off = 11 + RING_PREFETCH_NOOP_DWORDS;
    let bbs_off = pc_off + 6;
    assert_eq!(out.len(), bbs_off + 3);
    assert!(out.len() <= RING_TAIL_DWORDS);
    assert_eq!(out[6], (28 << 23) | (1 << 15) | (1 << 12) | 3);
    assert_eq!(out[7], 8);
    assert_eq!(
        u64::from(out[8]) | (u64::from(out[9]) << 32),
        doorbell.gpu_va()
    );
    assert_eq!(out[10], 0);
    // Wraparound tail sets DC flush (DW1 bit 5) and flush_llc (DW1 bit 26).
    assert_ne!(out[pc_off + 1] & (1 << 5), 0);
    assert_ne!(out[pc_off + 1] & (1 << 26), 0);
    assert_eq!(
        u64::from(out[bbs_off + 1]) | (u64::from(out[bbs_off + 2]) << 32),
        next_cmd_va
    );
}

#[test]
fn ring_park_slot_encodes_cs_stall_batch_buffer_end_and_cacheline_pad() {
    let mut out = Vec::new();
    encode_ring_park_slot(&mut out);

    assert_eq!(out.len(), RING_PARK_DWORDS);
    assert_eq!(RING_PARK_DWORDS, 16);
    let expected_pc = PipeControl {
        hdc_pipeline_flush_enable: true,
        untyped_data_port_cache_flush_enable: true,
        dc_flush_enable: true,
        pipe_control_flush_enable: true,
        command_streamer_stall_enable: true,
        flush_llc: true,
        ..Default::default()
    }
    .encode();
    assert_eq!(&out[0..6], &expected_pc);
    assert_eq!(out[6], MiBatchBufferEnd::default().encode()[0]);
    assert_eq!(&out[7..16], &[0u32; 9]);
}

#[test]
fn ring_slot_geometry_wraps_cleanly_within_8mib_bo() {
    assert_eq!(RING_SLOTS, 32);
    assert_eq!(RING_SLOT_BYTES, RING_SLOT_IOH_BYTES + RING_SLOT_CMD_BYTES);
    assert_eq!(RING_BO_BYTES, 8 * 1024 * 1024);
    assert_eq!(ring_slot_ioh_offset(0), 0);
    assert_eq!(ring_slot_cmd_offset(0), RING_SLOT_IOH_BYTES);
    assert_eq!(ring_slot_ioh_offset(1), RING_SLOT_BYTES);
    assert_eq!(
        ring_slot_cmd_offset(RING_SLOTS - 1) + RING_SLOT_CMD_BYTES,
        RING_BO_BYTES
    );
    assert_eq!(ring_next_slot(0), 1);
    assert_eq!(ring_next_slot(15), 16);
    assert_eq!(ring_next_slot(RING_SLOTS - 1), 0);
    assert_eq!(RING_IOH_RESERVED, 64);
    assert_eq!(MiStoreDataImm::MAX_LENGTH_DWORDS, 5);
}

#[test]
fn vram_doorbell_rejects_system_memory_and_unaligned_addresses() {
    let sys_err =
        VramDoorbellAddr::from_placement(0x0000_0010_0001_0000, XeBufferPlacement::System)
            .unwrap_err();
    assert!(sys_err.to_string().contains("VRAM"));

    assert!(VramDoorbellAddr::from_placement(0, XeBufferPlacement::Vram).is_err());
    assert!(
        VramDoorbellAddr::from_placement(0x0000_0010_0020_0004, XeBufferPlacement::Vram).is_err()
    );

    let ok = VramDoorbellAddr::from_placement(0x0000_0010_0020_0000, XeBufferPlacement::Vram)
        .expect("aligned vram doorbell");
    assert_eq!(ok.gpu_va(), 0x0000_0010_0020_0000);
}

#[test]
fn ring_env_toggle_and_idle_timeout_parsing() {
    assert!(parse_ring_enabled(None));
    assert!(parse_ring_enabled(Some("")));
    assert!(parse_ring_enabled(Some("1")));
    assert!(parse_ring_enabled(Some("true")));
    assert!(!parse_ring_enabled(Some("0")));
    assert!(!parse_ring_enabled(Some("false")));
    assert!(!parse_ring_enabled(Some("OFF")));
    assert!(!parse_ring_enabled(Some("no")));

    assert_eq!(parse_idle_park_ms(None), Some(Duration::from_millis(100)));
    assert_eq!(
        parse_idle_park_ms(Some("")),
        Some(Duration::from_millis(100))
    );
    assert_eq!(parse_idle_park_ms(Some("0")), None);
    assert_eq!(
        parse_idle_park_ms(Some("250")),
        Some(Duration::from_millis(250))
    );
    assert_eq!(
        parse_idle_park_ms(Some("invalid")),
        Some(Duration::from_millis(100))
    );
}

// ============================================================================
// Live Arc A770 (`xe.ko`) Gates (`<= 96 MiB` VRAM, safe alongside xedeek.service)
// ============================================================================

fn deterministic_f16_payload(count: usize, seed: u64) -> (Vec<u16>, Vec<u8>) {
    let mut state = seed;
    let mut vals = Vec::with_capacity(count);
    let mut raw = Vec::with_capacity(count * 2);
    for _ in 0..count {
        let u = ((splitmix64(&mut state) >> 40) as f32) / ((1u32 << 24) as f32);
        let h = f32_to_f16_bits((u * 2.0 - 1.0) * 1.5);
        vals.push(h);
        raw.extend_from_slice(&h.to_le_bytes());
    }
    (vals, raw)
}

fn expected_f16_add(a: &[u16], b: &[u16]) -> Vec<u16> {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| f32_to_f16_bits(f16_bits_to_f32(x) + f16_bits_to_f32(y)))
        .collect()
}

fn decode_u16_le(bytes: &[u8]) -> Vec<u16> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| u16::from_le_bytes(c))
        .collect()
}

fn hash_bytes_fnv(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

fn create_ccs_queue(device: &XeDevice) -> u32 {
    let info = device.info();
    let ccs = *info.compute_engines().first().expect("device has CCS");
    let flags = if info.config_flags & DRM_XE_QUERY_CONFIG_FLAG_HAS_LOW_LATENCY != 0 {
        DRM_XE_EXEC_QUEUE_LOW_LATENCY_HINT
    } else {
        0
    };
    device
        .create_exec_queue(&[ccs], flags)
        .expect("create CCS exec queue")
}

fn load_pack() -> ZebinPack {
    let dir = resolve_kernels_path();
    let path = resolve_pack_path(&dir).expect("resolve native zebin pack");
    ZebinPack::from_file(&path).expect("load zebin pack")
}

struct RingAddDispatch<'a> {
    gen: XeGen,
    ring: &'a XePersistentRing,
    heap: &'a InstructionHeap,
    private_va: u64,
    add_kernel: &'a LoadedKernel,
    d2h_kernel: Option<&'a LoadedKernel>,
    d_a_va: u64,
    d_b_va: u64,
    d_out_va: u64,
    h_out_va: u64,
    elems: usize,
    emit_preamble: bool,
}

fn submit_add_on_ring(job: &RingAddDispatch<'_>) -> u64 {
    let slot = job.ring.begin_slot().expect("begin ring slot");
    let slot_ioh_off = ring_slot_ioh_offset(slot);
    let mut ioh = vec![0u8; RING_IOH_RESERVED];
    let mut cmd = Vec::with_capacity(128);

    let chunks = (job.elems / 128) as u64;
    let add_args = [
        XeKernelArg::from_pod(&chunks),
        XeKernelArg::DevicePtr(job.d_a_va),
        XeKernelArg::DevicePtr(job.d_b_va),
        XeKernelArg::DevicePtr(job.d_out_va),
    ];
    let add_payload = pack_kernel_payload(
        job.gen,
        job.add_kernel,
        [8, 1, 1],
        [chunks.div_ceil(8) as u32, 1, 1],
        &add_args,
        job.private_va,
    )
    .expect("pack add payload");
    let add_ioh_off = (slot_ioh_off + ioh.len()) as u32;
    ioh.extend_from_slice(&add_payload.ioh_bytes);
    ioh.resize(ioh.len().next_multiple_of(64), 0);

    if job.emit_preamble {
        encode_ring_ccs_preamble(
            job.gen,
            job.heap.gpu_va(),
            job.ring.ring_ioh_base_va(),
            false,
            false,
            false,
            &mut cmd,
        );
    }
    encode_compute_walker_with_sync(
        job.gen,
        job.add_kernel,
        &add_payload,
        add_ioh_off,
        [8, 1, 1],
        [chunks.div_ceil(8) as u32, 1, 1],
        false,
        &mut cmd,
    );

    if let Some(d2h_k) = job.d2h_kernel {
        let n_dwords = ((job.elems * 2) / 4) as i32;
        let n_dw_bytes = n_dwords.to_le_bytes();
        let d2h_args = [
            XeKernelArg::DevicePtr(job.d_out_va),
            XeKernelArg::DevicePtr(job.h_out_va),
            XeKernelArg::ByValue(&n_dw_bytes),
        ];
        let groups = ((n_dwords as usize).div_ceil(64)).div_ceil(8) as u32;
        let d2h_payload = pack_kernel_payload(
            job.gen,
            d2h_k,
            [8, 1, 1],
            [groups, 1, 1],
            &d2h_args,
            job.private_va,
        )
        .expect("pack d2h payload");
        let d2h_ioh_off = (slot_ioh_off + ioh.len()) as u32;
        ioh.extend_from_slice(&d2h_payload.ioh_bytes);
        ioh.resize(ioh.len().next_multiple_of(64), 0);
        encode_compute_walker_with_sync(
            job.gen,
            d2h_k,
            &d2h_payload,
            d2h_ioh_off,
            [8, 1, 1],
            [groups, 1, 1],
            false,
            &mut cmd,
        );
    }

    job.ring
        .submit_slot(slot, &ioh, &mut cmd)
        .expect("submit ring slot")
}

fn run_microbench_subprocess(ring_env: &str) -> (f64, f64, f64, f64, u64, u64) {
    let exe = std::env::current_exe().expect("current_exe");
    let output = Command::new(&exe)
        .args([
            "--exact",
            "xe_direct_ring_microbench_child",
            "--ignored",
            "--nocapture",
        ])
        .env("XEDEEK_RING_BENCH_CHILD", "1")
        .env("XEDEEK_XE_DIRECT_RING", ring_env)
        .env("XEDEEK_GPU_BACKEND", "xe")
        .env("XEDEEK_ZE_LOADER_PATH", "/nonexistent")
        .output()
        .expect("spawn microbench child");
    assert!(
        output.status.success(),
        "microbench child (RING={ring_env}) failed:\nstdout:\n{}\nstderr:\n{}",
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
    let stdout = String::from_utf8_lossy(&output.stdout);
    let line = stdout
        .lines()
        .find(|l| l.starts_with("RING_BENCH_RESULT "))
        .unwrap_or_else(|| panic!("missing RING_BENCH_RESULT in stdout:\n{stdout}"));
    let parts: Vec<&str> = line.split_whitespace().collect();
    assert_eq!(parts.len(), 7, "unexpected result line: {line}");
    (
        parts[1].parse().expect("add_med"),
        parts[2].parse().expect("add_p95"),
        parts[3].parse().expect("full_med"),
        parts[4].parse().expect("full_p95"),
        parts[5].parse().expect("hash_4k"),
        parts[6].parse().expect("hash_40"),
    )
}

#[test]
#[ignore = "requires live Arc A770 xe.ko GPU (run via m3-gpu-gate --test-threads=1)"]
fn xe_direct_ring_microbench_vs_legacy() {
    let (ring_add_med, ring_add_p95, ring_full_med, ring_full_p95, ring_h4k, ring_h40) =
        run_microbench_subprocess("1");
    let (leg_add_med, leg_add_p95, leg_full_med, leg_full_p95, leg_h4k, leg_h40) =
        run_microbench_subprocess("0");

    assert_eq!(
        ring_h4k, leg_h4k,
        "4 KiB output must be bit-exact vs legacy"
    );
    assert_eq!(ring_h40, leg_h40, "40 B output must be bit-exact vs legacy");
    eprintln!(
        "[Stage A Microbench]\n  \
         40x(add+sync):              Ring median={ring_add_med:.1} us p95={ring_add_p95:.1} us | \
         Legacy(RING=0) median={leg_add_med:.1} us p95={leg_add_p95:.1} us ({:.2}x faster)\n  \
         40x(add+d2h40+d2h4k+sync):  Ring median={ring_full_med:.1} us p95={ring_full_p95:.1} us | \
         Legacy(RING=0) median={leg_full_med:.1} us p95={leg_full_p95:.1} us ({:.2}x faster)",
        leg_add_med / ring_add_med,
        leg_full_med / ring_full_med,
    );
    assert!(
        ring_add_med < leg_add_med,
        "persistent ring 40x(add+sync) ({ring_add_med:.1} us) must beat legacy ({leg_add_med:.1} us)"
    );
    assert!(
        ring_full_med < leg_full_med,
        "persistent ring 40x(add+d2h40+d2h4k+sync) ({ring_full_med:.1} us) must beat legacy ({leg_full_med:.1} us)"
    );
}

#[test]
#[ignore = "child entrypoint invoked by xe_direct_ring_microbench_vs_legacy"]
fn xe_direct_ring_microbench_child() {
    if std::env::var_os("XEDEEK_RING_BENCH_CHILD").is_none() {
        return;
    }
    let ctx = L0Context::new_with_backend(GpuBackendSelection::XeDirect).expect("XeDirect ctx");
    let mut rt = L0Runtime::new(ctx.clone());
    let catalog = KernelCatalog::load_from_dir(&ctx, resolve_kernels_path()).expect("catalog");
    let misc = MiscKernels::new(&catalog);

    let (a_vals, a_raw) = deterministic_f16_payload(2048, 0xA110_0001);
    let (b_vals, b_raw) = deterministic_f16_payload(2048, 0xB220_0002);
    let expected = expected_f16_add(&a_vals, &b_vals);

    let mut h_init = PinnedHostBuffer::alloc(&ctx, 4096, 64).expect("h_init");
    let mut h_40 = PinnedHostBuffer::alloc(&ctx, 64, 64).expect("h_40");
    let mut h_4k = PinnedHostBuffer::alloc(&ctx, 4096, 64).expect("h_4k");
    let mut d_a = DeviceBuffer::alloc(&ctx, 4096, 64).expect("d_a");
    let mut d_b = DeviceBuffer::alloc(&ctx, 4096, 64).expect("d_b");
    let mut d_out = DeviceBuffer::alloc(&ctx, 4096, 64).expect("d_out");

    h_init.as_bytes_mut().copy_from_slice(&a_raw);
    rt.compute()
        .unwrap()
        .copy_h2d(&mut d_a, &h_init, 4096, None, &[])
        .unwrap();
    rt.compute().unwrap().synchronize().unwrap();
    h_init.as_bytes_mut().copy_from_slice(&b_raw);
    rt.compute()
        .unwrap()
        .copy_h2d(&mut d_b, &h_init, 4096, None, &[])
        .unwrap();
    rt.compute().unwrap().synchronize().unwrap();

    // Warmup GPU clocks & arm persistent ring.
    for _ in 0..20 {
        for _ in 0..40 {
            let cl = rt.compute().unwrap();
            misc.residual_add_f16(
                cl,
                d_a.as_typed_ref().unwrap(),
                d_b.as_typed_ref().unwrap(),
                d_out.as_typed_mut().unwrap(),
                1,
                2048,
                None,
                &[],
            )
            .unwrap();
            cl.copy_d2h(&mut h_40, &d_out, 40, None, &[]).unwrap();
            cl.copy_d2h(&mut h_4k, &d_out, 4096, None, &[]).unwrap();
            cl.synchronize().unwrap();
        }
    }

    let rounds = 21usize;
    let mut add_samples = Vec::with_capacity(rounds);
    for _ in 0..rounds {
        let t0 = Instant::now();
        for _ in 0..40 {
            let cl = rt.compute().unwrap();
            misc.residual_add_f16(
                cl,
                d_a.as_typed_ref().unwrap(),
                d_b.as_typed_ref().unwrap(),
                d_out.as_typed_mut().unwrap(),
                1,
                2048,
                None,
                &[],
            )
            .unwrap();
            cl.synchronize().unwrap();
        }
        add_samples.push(t0.elapsed().as_secs_f64() * 1e6);
    }

    let mut full_samples = Vec::with_capacity(rounds);
    for _ in 0..rounds {
        let t0 = Instant::now();
        for _ in 0..40 {
            let cl = rt.compute().unwrap();
            misc.residual_add_f16(
                cl,
                d_a.as_typed_ref().unwrap(),
                d_b.as_typed_ref().unwrap(),
                d_out.as_typed_mut().unwrap(),
                1,
                2048,
                None,
                &[],
            )
            .unwrap();
            cl.copy_d2h(&mut h_40, &d_out, 40, None, &[]).unwrap();
            cl.copy_d2h(&mut h_4k, &d_out, 4096, None, &[]).unwrap();
            cl.synchronize().unwrap();
        }
        full_samples.push(t0.elapsed().as_secs_f64() * 1e6);
    }

    let got_4k = decode_u16_le(h_4k.as_bytes());
    let got_40 = decode_u16_le(&h_40.as_bytes()[..40]);
    assert_eq!(got_4k, expected, "residual_add_f16 4K bit-exact check");
    assert_eq!(
        got_40,
        &expected[..20],
        "residual_add_f16 40B bit-exact check"
    );

    add_samples.sort_by(f64::total_cmp);
    full_samples.sort_by(f64::total_cmp);
    let add_med = add_samples[rounds / 2];
    let add_p95 = add_samples[(rounds * 95) / 100];
    let full_med = full_samples[rounds / 2];
    let full_p95 = full_samples[(rounds * 95) / 100];
    let hash_4k = hash_bytes_fnv(h_4k.as_bytes());
    let hash_40 = hash_bytes_fnv(&h_40.as_bytes()[..40]);
    rt.enter_idle().unwrap();
    println!(
        "RING_BENCH_RESULT {add_med:.3} {add_p95:.3} {full_med:.3} {full_p95:.3} {hash_4k} {hash_40}"
    );
}

#[test]
#[ignore = "requires live Arc A770 xe.ko GPU (run via m3-gpu-gate --test-threads=1)"]
fn xe_direct_ring_stability_5000_submits_and_100_park_rearm() {
    let pack = load_pack();
    let device = XeDevice::open_default().expect("open /dev/dri/renderD128");
    let mut dispatcher = XeDispatcher::new(&device).expect("dispatcher");
    let heap = InstructionHeap::from_zebin_pack(&device, &pack).expect("instruction heap");
    let add_kernel = heap
        .find_containing(ADD_F16_SYMBOL)
        .expect("find residual_add_f16")
        .clone();
    let d2h_kernel = heap
        .find_containing(D2H_UC_SYMBOL)
        .expect("find xe_copy_d2h_uc")
        .clone();

    let elems = 2048usize;
    let byte_len = elems * 2;
    let (a_vals, a_raw) = deterministic_f16_payload(elems, 0x5000_0001);
    let (b_vals, b_raw) = deterministic_f16_payload(elems, 0x5000_0002);
    let expected_ab = expected_f16_add(&a_vals, &b_vals);
    let expected_aa = expected_f16_add(&a_vals, &a_vals);

    let mut h_stage = XeBuffer::alloc_host(&device, byte_len).expect("h_stage");
    let mut h_out = XeBuffer::alloc_host(&device, byte_len).expect("h_out");
    let d_a = XeBuffer::alloc_vram(&device, byte_len).expect("d_a");
    let d_b = XeBuffer::alloc_vram(&device, byte_len).expect("d_b");
    let d_out = XeBuffer::alloc_vram(&device, byte_len).expect("d_out");

    h_stage.write_bytes(0, &a_raw).expect("write a");
    dispatcher
        .copy_buffer_bcs(&h_stage, &d_a, byte_len)
        .expect("upload d_a");
    h_stage.write_bytes(0, &b_raw).expect("write b");
    dispatcher
        .copy_buffer_bcs(&h_stage, &d_b, byte_len)
        .expect("upload d_b");

    let ccs_q = create_ccs_queue(&device);
    let ring = XePersistentRing::with_idle_timeout(&device, ccs_q, None).expect("persistent ring");
    assert!(
        device.vram_used_bytes() <= DEFAULT_VRAM_BUDGET_BYTES,
        "VRAM {} B exceeds 96 MiB cap",
        device.vram_used_bytes()
    );

    let gen = device.info().gen;
    let priv_va = dispatcher.private_scratch_gpu_va();

    // 1. 5,000 continuous submits across >156 full 32-slot ring wraps with ZERO hot-path ioctls.
    let t_5k = Instant::now();
    for step in 0..5000usize {
        // Flip parity across wraps so every reused ring slot receives distinct IOH pointers.
        let use_b = ((step ^ (step / RING_SLOTS)) & 1) == 0;
        let second_va = if use_b { d_b.gpu_va() } else { d_a.gpu_va() };
        let check_this = step == 0 || step == 4999 || (step % 500 == 0);
        if check_this {
            h_out.write_bytes(0, &vec![0x5Au8; byte_len]).unwrap();
        }
        let seq = submit_add_on_ring(&RingAddDispatch {
            gen,
            ring: &ring,
            heap: &heap,
            private_va: priv_va,
            add_kernel: &add_kernel,
            d2h_kernel: check_this.then_some(&d2h_kernel),
            d_a_va: d_a.gpu_va(),
            d_b_va: second_va,
            d_out_va: d_out.gpu_va(),
            h_out_va: h_out.gpu_va(),
            elems,
            emit_preamble: step == 0,
        });
        if check_this {
            ring.wait_seq(seq).expect("wait 5k check");
            let mut raw = vec![0u8; byte_len];
            h_out.read_bytes(0, &mut raw).expect("read h_out");
            let expected = if use_b { &expected_ab } else { &expected_aa };
            assert_eq!(
                decode_u16_le(&raw),
                *expected,
                "5000-submit mismatch at step {step}"
            );
        }
    }
    ring.wait_idle().expect("wait_idle after 5k");
    let elapsed_5k_ms = t_5k.elapsed().as_secs_f64() * 1e3;
    assert_eq!(
        ring.arm_count(),
        1,
        "5,000 continuous submits must issue exactly 1 arming DRM_IOCTL_XE_EXEC"
    );
    assert_eq!(ring.park_count(), 0);
    assert!(ring.is_armed());

    // 2. 100 explicit park / re-arm cycles with bit-exact verification on every cycle.
    ring.park().expect("initial park before 100x cycles");
    assert!(!ring.is_armed());
    let t_park = Instant::now();
    for cycle in 0..100usize {
        let use_b = (cycle & 1) == 0;
        let second_va = if use_b { d_b.gpu_va() } else { d_a.gpu_va() };
        h_out.write_bytes(0, &vec![0xA5u8; byte_len]).unwrap();
        let seq = submit_add_on_ring(&RingAddDispatch {
            gen,
            ring: &ring,
            heap: &heap,
            private_va: priv_va,
            add_kernel: &add_kernel,
            d2h_kernel: Some(&d2h_kernel),
            d_a_va: d_a.gpu_va(),
            d_b_va: second_va,
            d_out_va: d_out.gpu_va(),
            h_out_va: h_out.gpu_va(),
            elems,
            emit_preamble: false,
        });
        ring.wait_seq(seq).expect("wait park cycle");
        assert!(ring.is_armed());
        let mut raw = vec![0u8; byte_len];
        h_out.read_bytes(0, &mut raw).expect("read cycle h_out");
        let expected = if use_b { &expected_ab } else { &expected_aa };
        assert_eq!(
            decode_u16_le(&raw),
            *expected,
            "park/re-arm cycle {cycle} mismatch"
        );
        ring.park().expect("park cycle");
        assert!(!ring.is_armed());
    }
    let elapsed_park_ms = t_park.elapsed().as_secs_f64() * 1e3;
    assert_eq!(ring.arm_count(), 101);
    assert_eq!(ring.park_count(), 101);
    assert!(
        !device.is_queue_banned(ccs_q).expect("check ban"),
        "CCS queue must not be banned"
    );
    drop(ring);
    device.destroy_exec_queue(ccs_q).expect("destroy CCS queue");

    eprintln!(
        "[Stage A Stability PASS] 5,000 continuous submits (arm_count=1) in {elapsed_5k_ms:.1} ms | \
         100 park/re-arm cycles in {elapsed_park_ms:.1} ms | 0 hangs | vram={} MiB",
        device.vram_used_bytes() / (1024 * 1024)
    );
}

#[test]
#[ignore = "requires live Arc A770 xe.ko GPU (run via m3-gpu-gate --test-threads=1)"]
fn xe_direct_ring_sigkill_crash_cleanup() {
    let exe = std::env::current_exe().expect("current_exe");
    let mut child = Command::new(&exe)
        .args([
            "--exact",
            "xe_direct_ring_sigkill_child",
            "--ignored",
            "--nocapture",
        ])
        .env("XEDEEK_RING_SIGKILL_CHILD", "1")
        .env("XEDEEK_XE_DIRECT_RING_IDLE_MS", "0")
        .env("XEDEEK_ZE_LOADER_PATH", "/nonexistent")
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn SIGKILL child");

    let stdout = child.stdout.take().expect("child stdout");
    let mut reader = BufReader::new(stdout);
    let mut line = String::new();
    let mut saw_armed = false;
    while reader.read_line(&mut line).expect("read child stdout") > 0 {
        if line.trim() == "ARMED" {
            saw_armed = true;
            break;
        }
        line.clear();
    }
    assert!(saw_armed, "child exited without signaling ARMED");

    // Immediately send SIGKILL while the child's LR persistent ring is actively armed on CCS0!
    child.kill().expect("SIGKILL child");
    let status = child.wait().expect("reap SIGKILL child");
    assert!(
        !status.success(),
        "child must be terminated by SIGKILL (got {status})"
    );

    // Immediately run a fresh normal compute dispatch + readback on A770 to prove zero GPU wedge!
    let pack = load_pack();
    let device = XeDevice::open_default().expect("re-open /dev/dri/renderD128 post-SIGKILL");
    let mut dispatcher = XeDispatcher::new(&device).expect("post-SIGKILL dispatcher");
    let heap = InstructionHeap::from_zebin_pack(&device, &pack).expect("post-SIGKILL heap");
    let add_kernel = heap
        .find_containing(ADD_F16_SYMBOL)
        .expect("find residual_add_f16")
        .clone();

    let elems = 1024usize;
    let byte_len = elems * 2;
    let (a_vals, a_raw) = deterministic_f16_payload(elems, 0xDEAD_0001);
    let (b_vals, b_raw) = deterministic_f16_payload(elems, 0xBEEF_0002);
    let expected = expected_f16_add(&a_vals, &b_vals);

    let mut h_a = XeBuffer::alloc_host(&device, byte_len).expect("h_a");
    let mut h_b = XeBuffer::alloc_host(&device, byte_len).expect("h_b");
    let h_out = XeBuffer::alloc_host(&device, byte_len).expect("h_out");
    let d_a = XeBuffer::alloc_vram(&device, byte_len).expect("d_a");
    let d_b = XeBuffer::alloc_vram(&device, byte_len).expect("d_b");
    let d_out = XeBuffer::alloc_vram(&device, byte_len).expect("d_out");
    assert!(device.vram_used_bytes() <= DEFAULT_VRAM_BUDGET_BYTES);

    h_a.write_bytes(0, &a_raw).expect("write a");
    h_b.write_bytes(0, &b_raw).expect("write b");
    dispatcher
        .copy_buffer_bcs(&h_a, &d_a, byte_len)
        .expect("h2d a");
    dispatcher
        .copy_buffer_bcs(&h_b, &d_b, byte_len)
        .expect("h2d b");

    let chunks = (elems / 128) as u64;
    dispatcher
        .dispatch_kernel(
            &heap,
            &add_kernel,
            [8, 1, 1],
            [chunks.div_ceil(8) as u32, 1, 1],
            &[
                XeKernelArg::from_pod(&chunks),
                XeKernelArg::DevicePtr(d_a.gpu_va()),
                XeKernelArg::DevicePtr(d_b.gpu_va()),
                XeKernelArg::DevicePtr(d_out.gpu_va()),
            ],
        )
        .expect("post-SIGKILL compute dispatch");
    dispatcher
        .copy_buffer_bcs(&d_out, &h_out, byte_len)
        .expect("post-SIGKILL d2h");

    let mut raw = vec![0u8; byte_len];
    h_out
        .read_bytes(0, &mut raw)
        .expect("read post-SIGKILL out");
    assert_eq!(
        decode_u16_le(&raw),
        expected,
        "post-SIGKILL compute output must be 100% bit-exact"
    );
    assert!(
        !device
            .is_queue_banned(device.ccs_queue_id())
            .expect("ccs ban check"),
        "post-SIGKILL CCS queue must not be banned"
    );
    eprintln!(
        "[Stage A SIGKILL PASS] child killed mid-active-ring ({status}); immediate post-SIGKILL \
         compute + readback 100% bit-exact, 0 GPU wedge!"
    );
}

#[test]
#[ignore = "child entrypoint invoked by xe_direct_ring_sigkill_crash_cleanup"]
fn xe_direct_ring_sigkill_child() {
    if std::env::var_os("XEDEEK_RING_SIGKILL_CHILD").is_none() {
        return;
    }
    let pack = load_pack();
    let device = XeDevice::open_default().expect("child open xe device");
    let mut dispatcher = XeDispatcher::new(&device).expect("child dispatcher");
    let heap = InstructionHeap::from_zebin_pack(&device, &pack).expect("child heap");
    let add_kernel = heap
        .find_containing(ADD_F16_SYMBOL)
        .expect("find residual_add_f16")
        .clone();

    let elems = 512usize;
    let byte_len = elems * 2;
    let (_, a_raw) = deterministic_f16_payload(elems, 0xCAFE_0001);
    let (_, b_raw) = deterministic_f16_payload(elems, 0xCAFE_0002);
    let mut h_stage = XeBuffer::alloc_host(&device, byte_len).expect("h_stage");
    let d_a = XeBuffer::alloc_vram(&device, byte_len).expect("d_a");
    let d_b = XeBuffer::alloc_vram(&device, byte_len).expect("d_b");
    let d_out = XeBuffer::alloc_vram(&device, byte_len).expect("d_out");
    h_stage.write_bytes(0, &a_raw).unwrap();
    dispatcher
        .copy_buffer_bcs(&h_stage, &d_a, byte_len)
        .unwrap();
    h_stage.write_bytes(0, &b_raw).unwrap();
    dispatcher
        .copy_buffer_bcs(&h_stage, &d_b, byte_len)
        .unwrap();

    let ccs_q = create_ccs_queue(&device);
    let ring = XePersistentRing::with_idle_timeout(&device, ccs_q, None).expect("child ring");
    let seq = submit_add_on_ring(&RingAddDispatch {
        gen: device.info().gen,
        ring: &ring,
        heap: &heap,
        private_va: dispatcher.private_scratch_gpu_va(),
        add_kernel: &add_kernel,
        d2h_kernel: None,
        d_a_va: d_a.gpu_va(),
        d_b_va: d_b.gpu_va(),
        d_out_va: d_out.gpu_va(),
        h_out_va: 0,
        elems,
        emit_preamble: true,
    });
    ring.wait_seq(seq).expect("child wait_seq");
    assert!(ring.is_armed(), "child ring must be actively armed");

    let mut out = std::io::stdout().lock();
    writeln!(out, "ARMED").expect("write ARMED");
    out.flush().expect("flush ARMED");

    // Block on stdin pipe until parent sends SIGKILL (no busy-wait, no sleep).
    let mut buf = [0u8; 1];
    let _ = std::io::stdin().read(&mut buf);
}
