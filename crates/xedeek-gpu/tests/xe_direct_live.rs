//! Live Intel Arc A770 (`xe.ko`) zero-UMD verification & `XeVramTimeline` interlock suite.
//!
//! ALL tests in this file are `#[ignore]` and MUST be executed serially
//! (`--test-threads=1`) on hardware with a strict `<= 96 MiB` VRAM budget.

use std::process::Command;

use xedeek_gpu::xe_direct_test::{
    encode_bcs_copy_packets, encode_post_patch_barrier, encode_vram_semaphore_wait,
    encode_vram_signal_bcs, encode_vram_signal_ccs, InstructionHeap, LoadedKernel, XeAsyncBatch,
    XeBuffer, XeBufferPlacement, XeDevice, XeDispatcher, XeKernelArg, XePrebakedBatch,
    XePrebakedBuilder, XeVramTimeline, DEFAULT_VRAM_BUDGET_BYTES,
};
use xedeek_gpu::{
    f16_bits_to_f32, f32_to_f16_bits, resolve_kernels_path, resolve_pack_path, splitmix64,
    ZebinPack,
};

const RESIDUAL_ADD_NEEDLE: &str =
    "launch_residual_add_f16ERN4sycl3_V15queueEPKNS2_6detail9half_impl4halfES9_PS7_ii";

fn load_real_pack() -> ZebinPack {
    let dir = resolve_kernels_path();
    let path = resolve_pack_path(&dir).expect("resolve xedeek_acm_g10.zebin_pack");
    ZebinPack::from_file(&path).expect("load ZebinPack")
}

fn fill_pattern(len: usize, seed: u64) -> Vec<u8> {
    let mut state = seed;
    let mut out = vec![0u8; len];
    for chunk in out.chunks_mut(8) {
        let w = splitmix64(&mut state).to_le_bytes();
        let n = chunk.len();
        chunk.copy_from_slice(&w[..n]);
    }
    out
}

fn fill_f16_vec(len: usize, seed: u64, scale: f32) -> Vec<u16> {
    let mut state = seed;
    (0..len)
        .map(|_| {
            let u = ((splitmix64(&mut state) >> 40) as f32) / ((1u32 << 24) as f32);
            f32_to_f16_bits((u * 2.0 - 1.0) * scale)
        })
        .collect()
}

fn u16_slice_as_bytes(s: &[u16]) -> Vec<u8> {
    s.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn bytes_to_u16_vec(b: &[u8]) -> Vec<u16> {
    b.as_chunks::<2>()
        .0
        .iter()
        .map(|&c| u16::from_le_bytes(c))
        .collect()
}

fn run_bcs_roundtrip_check(device: &XeDevice, dispatcher: &mut XeDispatcher, byte_len: usize) {
    let pattern = fill_pattern(byte_len, 0x51A7_BEEF_u64 ^ (byte_len as u64));
    let mut host_src = XeBuffer::alloc_host(device, byte_len).expect("host_src");
    let vram_a = XeBuffer::alloc_vram(device, byte_len).expect("vram_a");
    let vram_b = XeBuffer::alloc_vram(device, byte_len).expect("vram_b");
    let mut host_dst = XeBuffer::alloc_host(device, byte_len).expect("host_dst");
    assert!(device.vram_used_bytes() <= DEFAULT_VRAM_BUDGET_BYTES);

    host_src.write_bytes(0, &pattern).expect("write src");
    host_dst
        .write_bytes(0, &vec![0xCCu8; byte_len])
        .expect("poison dst");
    dispatcher
        .copy_buffer_bcs(&host_src, &vram_a, byte_len)
        .expect("H2D");
    dispatcher
        .copy_buffer_bcs(&vram_a, &vram_b, byte_len)
        .expect("D2D");
    dispatcher
        .copy_buffer_bcs(&vram_b, &host_dst, byte_len)
        .expect("D2H");

    let mut readback = vec![0u8; byte_len];
    host_dst.read_bytes(0, &mut readback).expect("read dst");
    assert_eq!(
        readback, pattern,
        "BCS H2D->D2D->D2H mismatch for {byte_len} B"
    );
}

fn run_residual_add_xe(
    device: &XeDevice,
    dispatcher: &mut XeDispatcher,
    heap: &InstructionHeap,
    a: &[u16],
    b: &[u16],
) -> Vec<u16> {
    let kernel = heap
        .find_containing(RESIDUAL_ADD_NEEDLE)
        .expect("find residual_add_f16")
        .clone();
    let byte_len = a.len() * 2;
    let mut h_a = XeBuffer::alloc_host(device, byte_len).expect("h_a");
    let mut h_b = XeBuffer::alloc_host(device, byte_len).expect("h_b");
    let h_out = XeBuffer::alloc_host(device, byte_len).expect("h_out");
    let d_a = XeBuffer::alloc_vram(device, byte_len).expect("d_a");
    let d_b = XeBuffer::alloc_vram(device, byte_len).expect("d_b");
    let d_out = XeBuffer::alloc_vram(device, byte_len).expect("d_out");
    assert!(device.vram_used_bytes() <= DEFAULT_VRAM_BUDGET_BYTES);

    h_a.write_bytes(0, &u16_slice_as_bytes(a)).expect("write a");
    h_b.write_bytes(0, &u16_slice_as_bytes(b)).expect("write b");
    dispatcher
        .copy_buffer_bcs(&h_a, &d_a, byte_len)
        .expect("h2d a");
    dispatcher
        .copy_buffer_bcs(&h_b, &d_b, byte_len)
        .expect("h2d b");

    let chunks = (a.len() / 128) as u64;
    let num_wgs = chunks.div_ceil(8) as u32;
    dispatcher
        .dispatch_kernel(
            heap,
            &kernel,
            [8, 1, 1],
            [num_wgs, 1, 1],
            &[
                XeKernelArg::from_pod(&chunks),
                XeKernelArg::DevicePtr(d_a.gpu_va()),
                XeKernelArg::DevicePtr(d_b.gpu_va()),
                XeKernelArg::DevicePtr(d_out.gpu_va()),
            ],
        )
        .expect("dispatch residual_add_f16");

    dispatcher
        .copy_buffer_bcs(&d_out, &h_out, byte_len)
        .expect("d2h out");
    let mut raw = vec![0u8; byte_len];
    h_out.read_bytes(0, &mut raw).expect("read out");
    bytes_to_u16_vec(&raw)
}

#[test]
#[ignore = "requires live Arc A770 xe.ko GPU (run via xe-gpu-gate --test-threads=1)"]
fn xe_direct_device_query_and_bcs_roundtrip() {
    let device = XeDevice::open_default().expect("open /dev/dri/renderD128");
    let info = device.info();
    assert!(
        info.device_id != 0
            && info.has_vram()
            && info.va_bits == 48
            && info.vram_region().is_some()
            && info.sysmem_region().is_some()
    );
    assert!(!info.compute_engines().is_empty() && !info.copy_engines().is_empty());
    assert!(device.vm_id() != 0 && device.ccs_queue_id() != 0 && device.bcs_queue_id() != 0);
    let mut dispatcher = XeDispatcher::new(&device).expect("dispatcher");
    run_bcs_roundtrip_check(&device, &mut dispatcher, 256 * 1024);
    run_bcs_roundtrip_check(&device, &mut dispatcher, 8321);
    assert!(!device
        .is_queue_banned(device.ccs_queue_id())
        .expect("ccs ban"));
    assert!(!device
        .is_queue_banned(device.bcs_queue_id())
        .expect("bcs ban"));
}

#[test]
#[ignore = "requires live Arc A770 xe.ko GPU (run via xe-gpu-gate --test-threads=1)"]
fn xe_direct_step5_zero_umd_subprocess_proof() {
    let exe = std::env::current_exe().expect("current_exe");
    let output = Command::new(&exe)
        .args([
            "--exact",
            "xe_direct_step5_zero_umd_child",
            "--ignored",
            "--nocapture",
        ])
        .env("XEDEEK_XE_DIRECT_CHILD", "1")
        .env("XEDEEK_ZE_LOADER_PATH", "/nonexistent")
        .output()
        .expect("spawn zero-UMD child");
    assert!(
        output.status.success(),
        "zero-UMD child failed (status={}):\n{}",
        output.status,
        String::from_utf8_lossy(&output.stderr),
    );
}

#[test]
#[ignore = "child entrypoint invoked by xe_direct_step5_zero_umd_subprocess_proof"]
fn xe_direct_step5_zero_umd_child() {
    if std::env::var_os("XEDEEK_XE_DIRECT_CHILD").is_none() {
        return;
    }
    assert_eq!(
        std::env::var("XEDEEK_ZE_LOADER_PATH").as_deref(),
        Ok("/nonexistent")
    );
    let pack = load_real_pack();
    let device = XeDevice::open_default().expect("open xe device");
    let mut dispatcher = XeDispatcher::new(&device).expect("dispatcher");
    run_bcs_roundtrip_check(&device, &mut dispatcher, 65536);

    let heap = InstructionHeap::from_zebin_pack(&device, &pack).expect("instruction heap");
    assert!(heap.kernel_count() >= 347 && device.vram_used_bytes() <= DEFAULT_VRAM_BUDGET_BYTES);

    let a = fill_f16_vec(1024, 0x1111, 1.0);
    let b = fill_f16_vec(1024, 0x2222, 1.0);
    let res = run_residual_add_xe(&device, &mut dispatcher, &heap, &a, &b);
    let exp: Vec<u16> = a
        .iter()
        .zip(&b)
        .map(|(&x, &y)| f32_to_f16_bits(f16_bits_to_f32(x) + f16_bits_to_f32(y)))
        .collect();
    assert_eq!(res, exp);

    let maps = std::fs::read_to_string("/proc/self/maps").expect("read /proc/self/maps");
    assert!(!maps.contains("libze_loader") && !maps.contains("libze_intel_gpu"));
}

fn build_interlock_batches(
    device: &XeDevice,
    exec: (&InstructionHeap, u64, &LoadedKernel),
    timeline: &XeVramTimeline,
    bufs: (&[XeBuffer], &[XeBuffer; 2], &XeBuffer),
    tile_bytes: usize,
) -> (XeAsyncBatch, XePrebakedBatch) {
    let ((heap, private_va, k_res), (h_waves, d_bank, d_accum)) = (exec, bufs);
    let chunks = ((tile_bytes / 2) / 128) as u64;
    let num_wgs = chunks.div_ceil(8) as u32;
    let mut bcs_dw = Vec::new();
    for (idx, h_w) in h_waves.iter().enumerate() {
        let wave = (idx + 1) as u32;
        if wave >= 3 {
            encode_vram_semaphore_wait(timeline, 1, wave - 2, &mut bcs_dw).expect("bcs wait");
        }
        encode_bcs_copy_packets(
            device.info().gen,
            h_w.gpu_va(),
            XeBufferPlacement::System,
            d_bank[idx % 2].gpu_va(),
            XeBufferPlacement::Vram,
            tile_bytes,
            &mut bcs_dw,
        )
        .expect("bcs copy");
        encode_vram_signal_bcs(timeline, 0, wave, &mut bcs_dw).expect("bcs sig");
    }
    let bcs_batch =
        XeAsyncBatch::build(device, device.bcs_queue_id(), &[], bcs_dw).expect("bcs batch");
    let mut ccs_builder = XePrebakedBuilder::new(heap, private_va);
    for idx in 0..h_waves.len() {
        let wave = (idx + 1) as u32;
        let mut wait_dw = Vec::with_capacity(12);
        encode_vram_semaphore_wait(timeline, 0, wave, &mut wait_dw).expect("ccs wait");
        encode_post_patch_barrier(&mut wait_dw);
        ccs_builder.record_raw_dwords(wait_dw);
        ccs_builder
            .record_kernel(
                k_res,
                [8, 1, 1],
                [num_wgs, 1, 1],
                &[
                    XeKernelArg::from_pod(&chunks),
                    XeKernelArg::DevicePtr(d_accum.gpu_va()),
                    XeKernelArg::DevicePtr(d_bank[idx % 2].gpu_va()),
                    XeKernelArg::DevicePtr(d_accum.gpu_va()),
                ],
                &[],
            )
            .expect("ccs acc");
        let mut sig_dw = Vec::with_capacity(12);
        encode_vram_signal_ccs(timeline, 1, wave, &mut sig_dw).expect("ccs sig");
        ccs_builder.record_raw_dwords(sig_dw);
    }
    let (ccs_batch, _) = ccs_builder
        .finish_standalone(device, &[])
        .expect("ccs batch");
    (bcs_batch, ccs_batch)
}

#[test]
#[ignore = "requires live Intel Arc A770 GPU"]
fn xe_direct_vram_timeline_ccs_bcs_interlock_live() {
    const N_WAVES: usize = 6;
    const TILE_BYTES: usize = 256 * 1024;

    let pack = load_real_pack();
    let device = XeDevice::open_default().expect("open xe device");
    let mut dispatcher = XeDispatcher::new(&device).expect("dispatcher");
    let heap = InstructionHeap::from_zebin_pack(&device, &pack).expect("instruction heap");
    let k_res = heap
        .find_containing(RESIDUAL_ADD_NEEDLE)
        .expect("res")
        .clone();
    let h_waves: Vec<XeBuffer> = (0..N_WAVES)
        .map(|w| {
            let mut h = XeBuffer::alloc_host(&device, TILE_BYTES).expect("h_wave");
            let data = u16_slice_as_bytes(&fill_f16_vec(TILE_BYTES / 2, 0x3300 + w as u64, 0.05));
            h.write_bytes(0, &data).expect("write wave");
            h
        })
        .collect();
    let d_bank = [
        XeBuffer::alloc_vram(&device, TILE_BYTES).expect("bank0"),
        XeBuffer::alloc_vram(&device, TILE_BYTES).expect("bank1"),
    ];
    let d_accum = XeBuffer::alloc_vram(&device, TILE_BYTES).expect("accum");
    let zero_host = XeBuffer::alloc_host(&device, TILE_BYTES).expect("zero");
    let chunks = ((TILE_BYTES / 2) / 128) as u64;
    let num_wgs = chunks.div_ceil(8) as u32;

    dispatcher
        .copy_buffer_bcs(&zero_host, &d_accum, TILE_BYTES)
        .expect("zero");
    for h_w in &h_waves {
        dispatcher
            .copy_buffer_bcs(h_w, &d_bank[0], TILE_BYTES)
            .expect("seq h2d");
        dispatcher
            .dispatch_kernel(
                &heap,
                &k_res,
                [8, 1, 1],
                [num_wgs, 1, 1],
                &[
                    XeKernelArg::from_pod(&chunks),
                    XeKernelArg::DevicePtr(d_accum.gpu_va()),
                    XeKernelArg::DevicePtr(d_bank[0].gpu_va()),
                    XeKernelArg::DevicePtr(d_accum.gpu_va()),
                ],
            )
            .expect("seq acc");
    }
    let h_ref = XeBuffer::alloc_host(&device, TILE_BYTES).expect("ref host");
    dispatcher
        .copy_buffer_bcs(&d_accum, &h_ref, TILE_BYTES)
        .expect("ref d2h");
    let mut ref_out = vec![0u8; TILE_BYTES];
    h_ref.read_bytes(0, &mut ref_out).expect("read ref");

    let mut timeline = XeVramTimeline::new(&device).expect("vram timeline");
    let (mut bcs_batch, mut ccs_batch) = build_interlock_batches(
        &device,
        (&heap, dispatcher.private_scratch_gpu_va(), &k_res),
        &timeline,
        (&h_waves, &d_bank, &d_accum),
        TILE_BYTES,
    );
    dispatcher
        .copy_buffer_bcs(&zero_host, &d_accum, TILE_BYTES)
        .expect("zero");
    timeline.reset_slots(2).expect("reset timeline");
    let bcs_seq = bcs_batch.submit_async().expect("submit bcs");
    let ccs_seq = ccs_batch.submit_async().expect("submit ccs");
    bcs_batch.wait(bcs_seq).expect("wait bcs");
    ccs_batch.wait(ccs_seq).expect("wait ccs");
    dispatcher
        .copy_buffer_bcs(&d_accum, &h_ref, TILE_BYTES)
        .expect("ovl d2h");
    let mut ovl_out = vec![0u8; TILE_BYTES];
    h_ref.read_bytes(0, &mut ovl_out).expect("read ovl");
    assert_eq!(
        ovl_out, ref_out,
        "XeVramTimeline CCS<->BCS interlock must match sequential"
    );
}
