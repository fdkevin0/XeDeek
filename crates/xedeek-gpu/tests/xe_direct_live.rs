//! Live Intel Arc A770 (`xe.ko`) Phase 0 bring-up ladder & zero-UMD verification suite.
//!
//! ALL tests in this file are `#[ignore]` and MUST be executed serially
//! (`--test-threads=1`) on hardware with a strict `<= 96 MiB` VRAM budget.

use std::process::Command;
use std::time::Instant;

use xedeek_gpu::xe_direct_test::{
    InstructionHeap, XeBuffer, XeDevice, XeDispatcher, XeKernelArg, DEFAULT_VRAM_BUDGET_BYTES,
};
use xedeek_gpu::{
    f16_bits_to_f32, f32_to_f16_bits, resolve_kernels_path, resolve_pack_path, splitmix64,
    DeviceBuffer, GpuBackendSelection, GroupCount, GroupSize, KernelCatalog, L0Context, L0Runtime,
    LaunchArgs, Module, MoeRouter512Stage2Params, PinnedHostBuffer, W4a16G32AsymKernels, ZebinPack,
};

const RESIDUAL_ADD_NEEDLE: &str =
    "launch_residual_add_f16ERN4sycl3_V15queueEPKNS2_6detail9half_impl4halfES9_PS7_ii";
const W4A16_DPAS_M2_SK2_NEEDLE: &str = "launch_w4a16_g32_asym_dpas_verify_slmILi2ELi2EE";
const MOE_ROUTER_256_M1_NEEDLE: &str = "launch_moe_router_stage2_fast_256_m1";

fn load_real_pack() -> ZebinPack {
    let dir = resolve_kernels_path();
    let path = resolve_pack_path(&dir).expect("resolve xedeek_acm_g10.zebin_pack");
    ZebinPack::from_file(&path).expect("load ZebinPack")
}

fn find_blob_for_kernel<'a>(pack: &'a ZebinPack, exact_name: &str) -> &'a [u8] {
    for (_, bundle) in pack.iter_bundles() {
        for blob in &bundle.blobs {
            if blob.ze_info.kernels.iter().any(|k| k.name == exact_name) {
                return &blob.bytes;
            }
        }
    }
    panic!("kernel `{exact_name}` not found in ZebinPack");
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
            let bits = splitmix64(&mut state);
            let u = ((bits >> 40) as f32) / ((1u32 << 24) as f32);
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
) -> (String, Vec<u16>) {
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
    (kernel.name, bytes_to_u16_vec(&raw))
}

fn l0_upload(rt: &mut L0Runtime, bytes: &[u8]) -> DeviceBuffer {
    let mut host = rt
        .alloc_pinned_aligned(bytes.len())
        .expect("l0 pinned upload");
    host.as_bytes_mut().copy_from_slice(bytes);
    let mut dev = rt.alloc_device_aligned(bytes.len()).expect("l0 dev upload");
    let list = rt.compute().expect("l0 compute");
    list.copy_h2d(&mut dev, &host, bytes.len(), None, &[])
        .expect("l0 h2d");
    list.synchronize().expect("l0 h2d sync");
    dev
}

fn l0_download(rt: &mut L0Runtime, dev: &DeviceBuffer, len: usize) -> Vec<u8> {
    let mut host = rt.alloc_pinned_aligned(len).expect("l0 pinned download");
    let list = rt.compute().expect("l0 compute");
    list.copy_d2h(&mut host, dev, len, None, &[])
        .expect("l0 d2h");
    list.synchronize().expect("l0 d2h sync");
    host.as_bytes().to_vec()
}

fn run_residual_add_l0(pack: &ZebinPack, kernel_name: &str, a: &[u16], b: &[u16]) -> Vec<u16> {
    let ctx = L0Context::new_with_backend(GpuBackendSelection::LevelZero).expect("L0Context");
    let mut rt = L0Runtime::new(ctx);
    let module = Module::from_native_zebin(rt.context(), find_blob_for_kernel(pack, kernel_name))
        .expect("L0 Module");
    let kernel = module.kernel(kernel_name).expect("L0 Kernel");
    let byte_len = a.len() * 2;
    let d_a = l0_upload(&mut rt, &u16_slice_as_bytes(a));
    let d_b = l0_upload(&mut rt, &u16_slice_as_bytes(b));
    let d_out = rt.alloc_device_aligned(byte_len).expect("l0 d_out");

    let chunks = (a.len() / 128) as u64;
    let num_wgs = chunks.div_ceil(8) as u32;
    let args = LaunchArgs::new()
        .pod_bytes(&chunks.to_le_bytes())
        .device_buffer(&d_a)
        .device_buffer(&d_b)
        .device_buffer(&d_out);
    let list = rt.compute().expect("l0 compute");
    list.launch(
        &kernel,
        GroupSize::d1(8),
        GroupCount::d1(num_wgs),
        &args,
        None,
        &[],
    )
    .expect("l0 launch residual_add_f16");
    list.synchronize().expect("l0 sync residual_add_f16");
    bytes_to_u16_vec(&l0_download(&mut rt, &d_out, byte_len))
}

struct W4a16DpasInputs {
    m: i32,
    n: i32,
    k: i32,
    x_f16: Vec<u16>,
    qweight: Vec<u32>,
    scale_min: Vec<u32>,
}

fn build_w4a16_dpas_inputs() -> W4a16DpasInputs {
    let (m, n, k) = (2i32, 256i32, 64i32);
    let x_f16 = fill_f16_vec((m * k) as usize, 0x1010, 0.5);
    let mut state = 0x2020_u64;
    let qweight: Vec<u32> = (0..((n * k) / 8) as usize)
        .map(|_| splitmix64(&mut state) as u32)
        .collect();
    let padded_kg = ((k + 63) / 64) * 2;
    let scale_min: Vec<u32> = (0..(n * padded_kg) as usize)
        .map(|_| {
            let s = f32_to_f16_bits(0.0625);
            let mn = f32_to_f16_bits(-0.5);
            u32::from(s) | (u32::from(mn) << 16)
        })
        .collect();
    W4a16DpasInputs {
        m,
        n,
        k,
        x_f16,
        qweight,
        scale_min,
    }
}

fn u32_slice_as_bytes(s: &[u32]) -> Vec<u8> {
    s.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn run_w4a16_dpas_xe(
    device: &XeDevice,
    dispatcher: &mut XeDispatcher,
    heap: &InstructionHeap,
    inp: &W4a16DpasInputs,
) -> (String, Vec<u16>) {
    let kernel = heap
        .find_containing(W4A16_DPAS_M2_SK2_NEEDLE)
        .expect("find W4A16 DPAS kernel")
        .clone();
    assert!(kernel.ze_info.execution_env.has_dpas);
    assert!(kernel.ze_info.execution_env.require_disable_eufusion);

    let x_bytes = u16_slice_as_bytes(&inp.x_f16);
    let qw_bytes = u32_slice_as_bytes(&inp.qweight);
    let sm_bytes = u32_slice_as_bytes(&inp.scale_min);
    let y_bytes_len = (inp.m * inp.n * 2) as usize;

    let mut h_x = XeBuffer::alloc_host(device, x_bytes.len()).expect("h_x");
    let mut h_qw = XeBuffer::alloc_host(device, qw_bytes.len()).expect("h_qw");
    let mut h_sm = XeBuffer::alloc_host(device, sm_bytes.len()).expect("h_sm");
    let h_y = XeBuffer::alloc_host(device, y_bytes_len).expect("h_y");
    let d_x = XeBuffer::alloc_vram(device, x_bytes.len()).expect("d_x");
    let d_qw = XeBuffer::alloc_vram(device, qw_bytes.len()).expect("d_qw");
    let d_sm = XeBuffer::alloc_vram(device, sm_bytes.len()).expect("d_sm");
    let d_y = XeBuffer::alloc_vram(device, y_bytes_len).expect("d_y");
    assert!(device.vram_used_bytes() <= DEFAULT_VRAM_BUDGET_BYTES);

    h_x.write_bytes(0, &x_bytes).expect("wx");
    h_qw.write_bytes(0, &qw_bytes).expect("wqw");
    h_sm.write_bytes(0, &sm_bytes).expect("wsm");
    dispatcher
        .copy_buffer_bcs(&h_x, &d_x, x_bytes.len())
        .expect("h2d x");
    dispatcher
        .copy_buffer_bcs(&h_qw, &d_qw, qw_bytes.len())
        .expect("h2d qw");
    dispatcher
        .copy_buffer_bcs(&h_sm, &d_sm, sm_bytes.len())
        .expect("h2d sm");

    let active_kg = inp.k / 32;
    let padded_kg = ((inp.k + 63) / 64) * 2;
    let num_n_tiles = inp.n / 16;
    let (sk, wg_tiles) = (2i32, 8i32);
    let num_wgs = ((num_n_tiles + wg_tiles - 1) / wg_tiles) as u32;
    dispatcher
        .dispatch_kernel(
            heap,
            &kernel,
            [(wg_tiles * sk) as u32, 1, 1],
            [num_wgs, 1, 1],
            &[
                XeKernelArg::from_pod(&active_kg),
                XeKernelArg::from_pod(&padded_kg),
                XeKernelArg::from_pod(&num_n_tiles),
                XeKernelArg::DevicePtr(d_x.gpu_va()),
                XeKernelArg::from_pod(&inp.k),
                XeKernelArg::DevicePtr(d_qw.gpu_va()),
                XeKernelArg::DevicePtr(d_sm.gpu_va()),
                XeKernelArg::DevicePtr(0),
                XeKernelArg::from_pod(&inp.n),
                XeKernelArg::DevicePtr(d_y.gpu_va()),
            ],
        )
        .expect("dispatch W4A16 DPAS");

    dispatcher
        .copy_buffer_bcs(&d_y, &h_y, y_bytes_len)
        .expect("d2h y");
    let mut raw = vec![0u8; y_bytes_len];
    h_y.read_bytes(0, &mut raw).expect("read y");
    (kernel.name, bytes_to_u16_vec(&raw))
}

fn run_w4a16_dpas_l0(pack: &ZebinPack, kernel_name: &str, inp: &W4a16DpasInputs) -> Vec<u16> {
    let ctx = L0Context::new_with_backend(GpuBackendSelection::LevelZero).expect("L0Context");
    let mut rt = L0Runtime::new(ctx);
    let module = Module::from_native_zebin(rt.context(), find_blob_for_kernel(pack, kernel_name))
        .expect("L0 Module");
    let kernel = module.kernel(kernel_name).expect("L0 Kernel");

    let y_bytes_len = (inp.m * inp.n * 2) as usize;
    let d_x = l0_upload(&mut rt, &u16_slice_as_bytes(&inp.x_f16));
    let d_qw = l0_upload(&mut rt, &u32_slice_as_bytes(&inp.qweight));
    let d_sm = l0_upload(&mut rt, &u32_slice_as_bytes(&inp.scale_min));
    let d_y = rt.alloc_device_aligned(y_bytes_len).expect("d_y");

    let active_kg = inp.k / 32;
    let padded_kg = ((inp.k + 63) / 64) * 2;
    let num_n_tiles = inp.n / 16;
    let (sk, wg_tiles) = (2i32, 8i32);
    let num_wgs = ((num_n_tiles + wg_tiles - 1) / wg_tiles) as u32;
    let args = LaunchArgs::new()
        .pod_bytes(&active_kg.to_le_bytes())
        .pod_bytes(&padded_kg.to_le_bytes())
        .pod_bytes(&num_n_tiles.to_le_bytes())
        .device_buffer(&d_x)
        .pod_bytes(&inp.k.to_le_bytes())
        .device_buffer(&d_qw)
        .device_buffer(&d_sm)
        .null_ptr()
        .pod_bytes(&inp.n.to_le_bytes())
        .device_buffer(&d_y);
    let list = rt.compute().expect("l0 compute");
    list.launch(
        &kernel,
        GroupSize::d1((wg_tiles * sk) as u32),
        GroupCount::d1(num_wgs),
        &args,
        None,
        &[],
    )
    .expect("l0 launch W4A16 DPAS");
    list.synchronize().expect("l0 sync W4A16 DPAS");
    bytes_to_u16_vec(&l0_download(&mut rt, &d_y, y_bytes_len))
}

fn build_moe_router_logits(num_experts: usize) -> Vec<f32> {
    let mut state = 0xCAFE_BABE_u64;
    (0..num_experts)
        .map(|i| {
            let bits = splitmix64(&mut state);
            let u = ((bits >> 40) as f32) / ((1u32 << 24) as f32);
            (u * 4.0 - 2.0) + (i as f32) * 1e-4
        })
        .collect()
}

fn f32_slice_as_bytes(s: &[f32]) -> Vec<u8> {
    s.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn bytes_to_u32_vec(b: &[u8]) -> Vec<u32> {
    b.as_chunks::<4>()
        .0
        .iter()
        .map(|&c| u32::from_le_bytes(c))
        .collect()
}

fn make_moe_router_params(
    x: u64,
    logits_scratch: u64,
    out_ids: u64,
    out_wts: u64,
    num_experts: i32,
    top_k: i32,
) -> MoeRouter512Stage2Params {
    MoeRouter512Stage2Params {
        x,
        logits_scratch,
        out_ids,
        out_wts,
        out_k_eff: 0,
        shared_gate_w: 0,
        mlp_hc_post: 0,
        out_shared_hc_post: 0,
        slot_table_layer: 0,
        out_hot_slots: 0,
        out_hot_wts: 0,
        num_experts,
        hidden: 128,
        num_c32: 4,
        top_k,
        moe_min_k: top_k,
        use_sigmoid: 0,
        norm_topk_prob: 1,
        broadcast_mlp_post: 0,
        route_scale: 1.0,
        moe_top_p: 0.0,
    }
}

fn run_moe_router_xe(
    device: &XeDevice,
    dispatcher: &mut XeDispatcher,
    heap: &InstructionHeap,
    logits: &[f32],
    top_k: i32,
) -> (String, Vec<u32>, Vec<u32>) {
    let kernel = heap
        .find_containing(MOE_ROUTER_256_M1_NEEDLE)
        .expect("find moe_router_stage2_fast_256_m1")
        .clone();
    assert!(kernel.ze_info.execution_env.barrier_count > 0);
    assert!(kernel.ze_info.execution_env.slm_size > 0);

    let log_bytes = f32_slice_as_bytes(logits);
    let out_bytes = (top_k as usize) * 4;
    let mut h_log = XeBuffer::alloc_host(device, log_bytes.len()).expect("h_log");
    let h_ids = XeBuffer::alloc_host(device, out_bytes).expect("h_ids");
    let h_wts = XeBuffer::alloc_host(device, out_bytes).expect("h_wts");
    let d_x = XeBuffer::alloc_vram(device, 256).expect("d_x");
    let d_log = XeBuffer::alloc_vram(device, log_bytes.len()).expect("d_log");
    let d_ids = XeBuffer::alloc_vram(device, out_bytes).expect("d_ids");
    let d_wts = XeBuffer::alloc_vram(device, out_bytes).expect("d_wts");
    assert!(device.vram_used_bytes() <= DEFAULT_VRAM_BUDGET_BYTES);

    h_log.write_bytes(0, &log_bytes).expect("write logits");
    dispatcher
        .copy_buffer_bcs(&h_log, &d_log, log_bytes.len())
        .expect("h2d logits");

    let params = make_moe_router_params(
        d_x.gpu_va(),
        d_log.gpu_va(),
        d_ids.gpu_va(),
        d_wts.gpu_va(),
        logits.len() as i32,
        top_k,
    );

    dispatcher
        .dispatch_kernel(
            heap,
            &kernel,
            [16, 1, 1],
            [1, 1, 1],
            &[XeKernelArg::from_pod(&params)],
        )
        .expect("dispatch moe_router_stage2_fast_256_m1");

    dispatcher
        .copy_buffer_bcs(&d_ids, &h_ids, out_bytes)
        .expect("d2h ids");
    dispatcher
        .copy_buffer_bcs(&d_wts, &h_wts, out_bytes)
        .expect("d2h wts");
    let mut raw_ids = vec![0u8; out_bytes];
    let mut raw_wts = vec![0u8; out_bytes];
    h_ids.read_bytes(0, &mut raw_ids).expect("read ids");
    h_wts.read_bytes(0, &mut raw_wts).expect("read wts");
    (
        kernel.name,
        bytes_to_u32_vec(&raw_ids),
        bytes_to_u32_vec(&raw_wts),
    )
}

fn run_moe_router_l0(
    pack: &ZebinPack,
    kernel_name: &str,
    logits: &[f32],
    top_k: i32,
) -> (Vec<u32>, Vec<u32>) {
    let ctx = L0Context::new_with_backend(GpuBackendSelection::LevelZero).expect("L0Context");
    let mut rt = L0Runtime::new(ctx);
    let module = Module::from_native_zebin(rt.context(), find_blob_for_kernel(pack, kernel_name))
        .expect("L0 Module");
    let kernel = module.kernel(kernel_name).expect("L0 Kernel");

    let out_bytes = (top_k as usize) * 4;
    let d_x = rt.alloc_device_aligned(256).expect("d_x");
    let d_log = l0_upload(&mut rt, &f32_slice_as_bytes(logits));
    let d_ids = rt.alloc_device_aligned(out_bytes).expect("d_ids");
    let d_wts = rt.alloc_device_aligned(out_bytes).expect("d_wts");

    let params = make_moe_router_params(
        d_x.device_addr(),
        d_log.device_addr(),
        d_ids.device_addr(),
        d_wts.device_addr(),
        logits.len() as i32,
        top_k,
    );
    let params_bytes = params.to_le_bytes();
    let args = LaunchArgs::new().pod_bytes(&params_bytes);
    let list = rt.compute().expect("l0 compute");
    list.launch(
        &kernel,
        GroupSize::d1(16),
        GroupCount::d1(1),
        &args,
        None,
        &[],
    )
    .expect("l0 launch moe_router");
    list.synchronize().expect("l0 sync moe_router");
    let raw_ids = l0_download(&mut rt, &d_ids, out_bytes);
    let raw_wts = l0_download(&mut rt, &d_wts, out_bytes);
    (bytes_to_u32_vec(&raw_ids), bytes_to_u32_vec(&raw_wts))
}

#[test]
#[ignore = "requires live Arc A770 xe.ko GPU (run via xe-gpu-gate --test-threads=1)"]
fn xe_direct_step1_device_query() {
    let device = XeDevice::open_default().expect("open /dev/dri/renderD128");
    let info = device.info();
    assert_ne!(info.device_id, 0);
    assert!(info.has_vram());
    assert_eq!(info.va_bits, 48);
    assert!(info.vram_region().is_some());
    assert!(info.sysmem_region().is_some());
    assert_ne!(info.compute_engines().len(), 0);
    assert_ne!(info.copy_engines().len(), 0);
    assert_ne!(device.vm_id(), 0);
    assert_ne!(device.ccs_queue_id(), 0);
    assert_ne!(device.bcs_queue_id(), 0);
    assert!(!device
        .is_queue_banned(device.ccs_queue_id())
        .expect("ccs ban"));
    assert!(!device
        .is_queue_banned(device.bcs_queue_id())
        .expect("bcs ban"));
    eprintln!(
        "[Step 1 PASS] device_id=0x{:04x} rev=0x{:02x} va_bits={} vram={} MiB ccs={} bcs={}",
        info.device_id,
        info.revision,
        info.va_bits,
        info.total_vram_bytes() / (1024 * 1024),
        info.compute_engines().len(),
        info.copy_engines().len(),
    );
}

#[test]
#[ignore = "requires live Arc A770 xe.ko GPU (run via xe-gpu-gate --test-threads=1)"]
fn xe_direct_step2_bcs_fast_copy_roundtrip() {
    let device = XeDevice::open_default().expect("open xe device");
    let mut dispatcher = XeDispatcher::new(&device).expect("dispatcher");
    run_bcs_roundtrip_check(&device, &mut dispatcher, 256 * 1024);
    run_bcs_roundtrip_check(&device, &mut dispatcher, 8321);
    assert!(!device
        .is_queue_banned(device.bcs_queue_id())
        .expect("bcs ban"));
    eprintln!(
        "[Step 2 PASS] BCS H2D->D2D->D2H bit-exact (256 KiB + 8321 B tail), vram_used={} B",
        device.vram_used_bytes()
    );
}

#[test]
#[ignore = "requires live Arc A770 xe.ko GPU (run via xe-gpu-gate --test-threads=1)"]
fn xe_direct_step3_esimd_1d_parity() {
    let pack = load_real_pack();
    let device = XeDevice::open_default().expect("open xe device");
    let mut dispatcher = XeDispatcher::new(&device).expect("dispatcher");
    let heap = InstructionHeap::from_zebin_pack(&device, &pack).expect("instruction heap");
    assert!(device.vram_used_bytes() <= DEFAULT_VRAM_BUDGET_BYTES);

    let a = fill_f16_vec(4096, 0xAAAA, 2.0);
    let b = fill_f16_vec(4096, 0xBBBB, 2.0);
    let (kernel_name, xe_out) = run_residual_add_xe(&device, &mut dispatcher, &heap, &a, &b);
    let l0_out = run_residual_add_l0(&pack, &kernel_name, &a, &b);

    assert_eq!(
        xe_out, l0_out,
        "Step 3 residual_add_f16 must be bit-exact vs L0"
    );
    let expected0 = f32_to_f16_bits(f16_bits_to_f32(a[0]) + f16_bits_to_f32(b[0]));
    assert_eq!(xe_out[0], expected0);
    eprintln!(
        "[Step 3 PASS] residual_add_f16 bit-exact vs L0 ({} elements)",
        xe_out.len()
    );
}

#[test]
#[ignore = "requires live Arc A770 xe.ko GPU (run via xe-gpu-gate --test-threads=1)"]
fn xe_direct_step4_w4a16_dpas_and_moe_gqa_parity_1000x() {
    let pack = load_real_pack();
    let device = XeDevice::open_default().expect("open xe device");
    let mut dispatcher = XeDispatcher::new(&device).expect("dispatcher");

    let t0 = Instant::now();
    let heap = InstructionHeap::from_zebin_pack(&device, &pack).expect("instruction heap");
    let cold_ms = t0.elapsed().as_secs_f64() * 1e3;
    assert!(heap.kernel_count() >= 818);
    assert!(device.vram_used_bytes() <= DEFAULT_VRAM_BUDGET_BYTES);

    // 4a: W4A16 XMX DPAS linear (has_dpas=true, require_disable_eufusion=true, SLM=2048, barrier=1).
    let dpas_in = build_w4a16_dpas_inputs();
    let (dpas_name, xe_dpas) = run_w4a16_dpas_xe(&device, &mut dispatcher, &heap, &dpas_in);
    let l0_dpas = run_w4a16_dpas_l0(&pack, &dpas_name, &dpas_in);
    assert_eq!(
        xe_dpas, l0_dpas,
        "Step 4a W4A16 XMX DPAS must be bit-exact vs L0"
    );

    // 4b: ESIMD MoE router Stage-2 (multi-slice 128 B POD struct, SLM=2048, barrier=1).
    let logits = build_moe_router_logits(256);
    let (moe_name, xe_ids, xe_wts) = run_moe_router_xe(&device, &mut dispatcher, &heap, &logits, 8);
    let (l0_ids, l0_wts) = run_moe_router_l0(&pack, &moe_name, &logits, 8);
    assert_eq!(
        xe_ids, l0_ids,
        "Step 4b MoE router expert IDs must be bit-exact vs L0"
    );
    assert_eq!(
        xe_wts, l0_wts,
        "Step 4b MoE router weights must be bit-exact vs L0"
    );

    // 4c: 1,000 consecutive CCS submits with 0 hangs.
    run_1000_consecutive_submits(&device, &mut dispatcher, &heap);

    // 4d: Minimal CCS submit latency microbenchmark.
    let (med_us, p99_us) = measure_noop_submit_latency(&mut dispatcher, 200);
    assert!(!device
        .is_queue_banned(device.ccs_queue_id())
        .expect("ccs ban"));
    eprintln!(
        "[Step 4 PASS] 818-kernel heap cold_load={cold_ms:.2} ms (vram={} MiB), \
         W4A16 DPAS bit-exact ({} elems), MoE router bit-exact (top-8), \
         1000x submits 0 hangs, noop submit median={med_us:.1} us p99={p99_us:.1} us",
        heap.vram_bo_bytes() / (1024 * 1024),
        xe_dpas.len(),
    );
}

fn run_1000_consecutive_submits(
    device: &XeDevice,
    dispatcher: &mut XeDispatcher,
    heap: &InstructionHeap,
) {
    let kernel = heap
        .find_containing(RESIDUAL_ADD_NEEDLE)
        .expect("residual_add_f16")
        .clone();
    let byte_len = 512 * 2;
    let d_a = XeBuffer::alloc_vram(device, byte_len).expect("d_a");
    let d_b = XeBuffer::alloc_vram(device, byte_len).expect("d_b");
    let d_out = XeBuffer::alloc_vram(device, byte_len).expect("d_out");
    let chunks = 4u64;
    let args = [
        XeKernelArg::from_pod(&chunks),
        XeKernelArg::DevicePtr(d_a.gpu_va()),
        XeKernelArg::DevicePtr(d_b.gpu_va()),
        XeKernelArg::DevicePtr(d_out.gpu_va()),
    ];
    for _ in 0..1000 {
        dispatcher
            .dispatch_kernel(heap, &kernel, [8, 1, 1], [1, 1, 1], &args)
            .expect("1000x submit");
    }
}

fn measure_noop_submit_latency(dispatcher: &mut XeDispatcher, iters: usize) -> (f64, f64) {
    for _ in 0..10 {
        dispatcher.submit_noop_ccs().expect("warmup noop");
    }
    let mut samples = Vec::with_capacity(iters);
    for _ in 0..iters {
        let t = Instant::now();
        dispatcher.submit_noop_ccs().expect("noop");
        samples.push(t.elapsed().as_secs_f64() * 1e6);
    }
    samples.sort_by(f64::total_cmp);
    let med = samples[samples.len() / 2];
    let p99 = samples[(samples.len() * 99) / 100];
    (med, p99)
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
        "zero-UMD child failed (status={}):\nstdout:\n{}\nstderr:\n{}",
        output.status,
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr),
    );
    eprintln!(
        "[Step 5 PASS] subprocess verified 0 libze_loader / 0 libze_intel_gpu:\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

#[test]
#[ignore = "child entrypoint invoked by xe_direct_step5_zero_umd_subprocess_proof"]
fn xe_direct_step5_zero_umd_child() {
    run_step5_zero_umd_child_if_requested();
}

fn run_step5_zero_umd_child_if_requested() {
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
    assert!(heap.kernel_count() >= 818);
    assert!(device.vram_used_bytes() <= DEFAULT_VRAM_BUDGET_BYTES);

    let a = fill_f16_vec(1024, 0x1111, 1.0);
    let b = fill_f16_vec(1024, 0x2222, 1.0);
    let (_, res) = run_residual_add_xe(&device, &mut dispatcher, &heap, &a, &b);
    let expected0 = f32_to_f16_bits(f16_bits_to_f32(a[0]) + f16_bits_to_f32(b[0]));
    assert_eq!(res[0], expected0);

    let dpas_in = build_w4a16_dpas_inputs();
    let (_, dpas_out) = run_w4a16_dpas_xe(&device, &mut dispatcher, &heap, &dpas_in);
    assert_eq!(dpas_out.len(), (dpas_in.m * dpas_in.n) as usize);

    let logits = build_moe_router_logits(256);
    let (_, moe_ids, _) = run_moe_router_xe(&device, &mut dispatcher, &heap, &logits, 8);
    assert_eq!(moe_ids.len(), 8);

    let maps = std::fs::read_to_string("/proc/self/maps").expect("read /proc/self/maps");
    assert!(
        !maps.contains("libze_loader"),
        "/proc/self/maps unexpectedly contains libze_loader"
    );
    assert!(
        !maps.contains("libze_intel_gpu"),
        "/proc/self/maps unexpectedly contains libze_intel_gpu"
    );
    eprintln!(
        "[Step 5 child PASS] 0 libze_loader, 0 libze_intel_gpu in /proc/self/maps, \
         vram_used={} MiB",
        device.vram_used_bytes() / (1024 * 1024)
    );
}

fn verify_d2h_sizes(ctx: &L0Context, rt: &mut L0Runtime) -> Vec<Vec<u8>> {
    const POISON: u8 = 0xA5;
    let src_data = fill_pattern(16384 + 16, 0xD240_C0DE);
    let mut h_src = PinnedHostBuffer::alloc(ctx, src_data.len(), 64).expect("h_src");
    h_src.as_bytes_mut().copy_from_slice(&src_data);
    let mut d_src = DeviceBuffer::alloc(ctx, src_data.len(), 64).expect("d_src");
    let mut h_dst = PinnedHostBuffer::alloc(ctx, 16384 + 64, 64).expect("h_dst");
    {
        let cl = rt.compute().unwrap();
        cl.copy_h2d(&mut d_src, &h_src, src_data.len(), None, &[])
            .unwrap();
        cl.synchronize().unwrap();
    }
    // Cover 4 B, 40 B, 132 B (both 16B-aligned and +4 B non-16B-aligned!), 4096 B, and 16384 B.
    let cases: [(usize, usize, usize); 6] = [
        (0, 0, 4),
        (0, 0, 40),
        (0, 0, 132),
        (4, 4, 132),
        (0, 0, 4096),
        (0, 0, 16384),
    ];
    let mut results = Vec::with_capacity(cases.len());
    for (src_off, dst_off, len) in cases {
        h_dst.as_bytes_mut().fill(POISON);
        {
            let cl = rt.compute().unwrap();
            cl.copy_d2h_at(&mut h_dst, dst_off, &d_src, src_off, len, None, &[])
                .unwrap();
            cl.synchronize().unwrap();
        }
        let buf = h_dst.as_bytes();
        assert!(
            buf[..dst_off].iter().all(|&b| b == POISON),
            "OOB write before dst_off={dst_off} for len={len}"
        );
        assert!(
            buf[dst_off + len..].iter().all(|&b| b == POISON),
            "OOB write past dst_off+len={} for len={len}",
            dst_off + len
        );
        assert_eq!(
            &buf[dst_off..dst_off + len],
            &src_data[src_off..src_off + len],
            "D2H mismatch for src_off={src_off} dst_off={dst_off} len={len}"
        );
        results.push(buf[dst_off..dst_off + len].to_vec());
    }
    results
}

#[expect(
    clippy::too_many_lines,
    reason = "existing long integration test function"
)]
fn measure_prefill_gemm_and_d2h(
    selection: GpuBackendSelection,
) -> (f64, f64, Vec<u16>, Vec<Vec<u8>>) {
    let ctx = L0Context::new_with_backend(selection).expect("ctx");
    let mut rt = L0Runtime::new(ctx.clone());
    let catalog = KernelCatalog::load_from_dir(&ctx, resolve_kernels_path()).expect("catalog");
    let d2h_samples = verify_d2h_sizes(&ctx, &mut rt);
    let (m, n, k) = (512usize, 2048usize, 2048usize);
    let mut d_x = DeviceBuffer::alloc(&ctx, m * k * 2, 64).expect("d_x");
    let mut d_qw = DeviceBuffer::alloc(&ctx, n * (k / 2), 64).expect("d_qw");
    let mut d_sm = DeviceBuffer::alloc(&ctx, n * (k / 32) * 4, 64).expect("d_sm");
    let d_y = DeviceBuffer::alloc(&ctx, m * n * 2, 64).expect("d_y");
    let mut d_a = DeviceBuffer::alloc(&ctx, 2048 * 2, 64).expect("d_a");
    let mut d_b = DeviceBuffer::alloc(&ctx, 2048 * 2, 64).expect("d_b");
    let mut d_out = DeviceBuffer::alloc(&ctx, 2048 * 2, 64).expect("d_out");
    let mut h_40 = PinnedHostBuffer::alloc(&ctx, 64, 64).expect("h_40");
    let mut h_4k = PinnedHostBuffer::alloc(&ctx, 4096, 64).expect("h_4k");
    let a_vals = fill_f16_vec(2048, 0xABCD, 1.0);
    let b_vals = fill_f16_vec(2048, 0x1234, 1.0);
    let mut h_init = PinnedHostBuffer::alloc(&ctx, 4096, 64).expect("h_init");
    h_init
        .as_bytes_mut()
        .copy_from_slice(&u16_slice_as_bytes(&a_vals));
    rt.compute()
        .unwrap()
        .copy_h2d(&mut d_a, &h_init, 4096, None, &[])
        .unwrap();
    h_init
        .as_bytes_mut()
        .copy_from_slice(&u16_slice_as_bytes(&b_vals));
    rt.compute()
        .unwrap()
        .copy_h2d(&mut d_b, &h_init, 4096, None, &[])
        .unwrap();
    rt.compute()
        .unwrap()
        .fill_zero(&mut d_x, None, &[])
        .unwrap();
    rt.compute()
        .unwrap()
        .fill_zero(&mut d_qw, None, &[])
        .unwrap();
    rt.compute()
        .unwrap()
        .fill_zero(&mut d_sm, None, &[])
        .unwrap();
    rt.compute().unwrap().synchronize().unwrap();

    let w4 = W4a16G32AsymKernels::new(&catalog);
    let misc = xedeek_gpu::MiscKernels::new(&catalog);
    let (da, dqw, dsm, dy) = (
        d_x.device_addr(),
        d_qw.device_addr(),
        d_sm.device_addr(),
        d_y.device_addr(),
    );
    // Warmup GPU clock to 2400 MHz before timing
    for _ in 0..100 {
        w4.w4a16_g32_asym_linear(
            rt.compute().unwrap(),
            da,
            dqw,
            dsm,
            dy,
            m as i32,
            n as i32,
            k as i32,
            None,
            None,
            &[],
        )
        .unwrap();
    }
    rt.compute().unwrap().synchronize().unwrap();
    let t0 = Instant::now();
    for _ in 0..50 {
        w4.w4a16_g32_asym_linear(
            rt.compute().unwrap(),
            da,
            dqw,
            dsm,
            dy,
            m as i32,
            n as i32,
            k as i32,
            None,
            None,
            &[],
        )
        .unwrap();
    }
    rt.compute().unwrap().synchronize().unwrap();
    let gemm_us = t0.elapsed().as_secs_f64() * 1e6 / 50.0;

    // Measure 800x back-to-back walkers in 1 batch (no syncs) — isolates per-walker PipeControl
    let t_w = Instant::now();
    for _ in 0..800 {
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
    }
    rt.compute().unwrap().synchronize().unwrap();
    let walkers_800_us = t_w.elapsed().as_secs_f64() * 1e6;

    // 4-way breakdown isolating submit+sync floor vs d2h40 vs d2h4k vs pure batched d2h4k kernel.
    let t_add_sync = Instant::now();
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
    let add_sync_40_us = t_add_sync.elapsed().as_secs_f64() * 1e6;

    let t_d2h40_sync = Instant::now();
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
        cl.synchronize().unwrap();
    }
    let d2h40_sync_40_us = t_d2h40_sync.elapsed().as_secs_f64() * 1e6;

    let t_d2h4k_sync = Instant::now();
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
        cl.copy_d2h(&mut h_4k, &d_out, 4096, None, &[]).unwrap();
        cl.synchronize().unwrap();
    }
    let d2h4k_sync_40_us = t_d2h4k_sync.elapsed().as_secs_f64() * 1e6;

    let t_d2h4k_batch = Instant::now();
    for _ in 0..40 {
        rt.compute()
            .unwrap()
            .copy_d2h(&mut h_4k, &d_out, 4096, None, &[])
            .unwrap();
    }
    rt.compute().unwrap().synchronize().unwrap();
    let d2h4k_batch_40_us = t_d2h4k_batch.elapsed().as_secs_f64() * 1e6;

    // Warmup + measure 40x (residual_add + d2h40 + d2h4k + sync + h2d4k + residual_add) — exact tg128 layer
    let t1 = Instant::now();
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
        cl.copy_h2d(&mut d_a, &h_init, 4096, None, &[]).unwrap();
    }
    rt.compute().unwrap().synchronize().unwrap();
    let d2h_40_us = t1.elapsed().as_secs_f64() * 1e6;
    eprintln!(
        "  [{selection:?}] 800x_walkers={walkers_800_us:.1} us ({:.2} us/w) | \
         40x(add+sync)={add_sync_40_us:.1} us | 40x(add+d2h40+sync)={d2h40_sync_40_us:.1} us | \
         40x(add+d2h4k+sync)={d2h4k_sync_40_us:.1} us | 40x_batched(d2h4k)={d2h4k_batch_40_us:.1} us | \
         40x(add+d2h40+d2h4k+sync+h2d4k)={d2h_40_us:.1} us",
        walkers_800_us / 800.0
    );
    let out_u16 = bytes_to_u16_vec(h_4k.as_bytes());
    let out_40 = bytes_to_u16_vec(&h_40.as_bytes()[..40]);
    assert_eq!(&out_u16[..20], &out_40[..20]);
    rt.enter_idle().unwrap();
    (gemm_us, d2h_40_us, out_u16, d2h_samples)
}

#[test]
#[ignore = "requires live Intel Arc A770 GPU"]
fn xe_direct_prefill_gemm_and_inline_d2h_bench() {
    let (l0_gemm, l0_d2h, l0_out, l0_d2h_samples) =
        measure_prefill_gemm_and_d2h(GpuBackendSelection::LevelZero);
    let (xe_gemm, xe_d2h, xe_out, xe_d2h_samples) =
        measure_prefill_gemm_and_d2h(GpuBackendSelection::XeDirect);
    assert_eq!(
        xe_out, l0_out,
        "Direct-xe inline CCS copy must be bit-exact vs L0"
    );
    assert_eq!(
        xe_d2h_samples, l0_d2h_samples,
        "Direct-xe uncached D2H (4 B, 40 B, 132 B aligned/unaligned, 4096 B, 16384 B) must be bit-exact vs L0"
    );
    eprintln!(
        "[DG2 bench] W4A16_G32 M=512 N=2048 K=2048: L0={l0_gemm:.1} us vs Direct-xe={xe_gemm:.1} us ({:.2}x) | 40x(add+d2h+h2d): L0={l0_d2h:.1} us vs Direct-xe={xe_d2h:.1} us ({:.2}x)",
        xe_gemm / l0_gemm,
        xe_d2h / l0_d2h,
    );
}
