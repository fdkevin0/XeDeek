//! Offline packet/contract tests and live Arc A770 (`xe.ko`) verification gates for the
//! Direct Submission Persistent Ring (`XePersistentRing`).
//!
//! Live `#[ignore]` tests stay strictly within `<= 96 MiB` VRAM so they can run safely
//! alongside `xedeek.service` via `m3-gpu-gate` (`--test-threads=1`).

#![forbid(unsafe_code)]

use std::io::{BufRead, BufReader, Read, Write};
use std::process::{Command, Stdio};
use std::time::Instant;

use xedeek_gpu::xe_direct_test::{
    encode_compute_walker_with_sync, encode_ring_ccs_preamble, pack_kernel_payload,
    ring_slot_ioh_offset, InstructionHeap, LoadedKernel, XeBuffer, XeDevice, XeDispatcher, XeGen,
    XeKernelArg, XePersistentRing, DEFAULT_VRAM_BUDGET_BYTES, DRM_XE_EXEC_QUEUE_LOW_LATENCY_HINT,
    DRM_XE_QUERY_CONFIG_FLAG_HAS_LOW_LATENCY, RING_IOH_RESERVED, RING_SLOTS,
};
use xedeek_gpu::{
    f16_bits_to_f32, f32_to_f16_bits, resolve_kernels_path, resolve_pack_path, splitmix64,
    DeviceBuffer, GpuBackendSelection, KernelCatalog, L0Context, L0Runtime, MiscKernels,
    PinnedHostBuffer, ZebinPack,
};

const ADD_F16_SYMBOL: &str =
    "launch_residual_add_f16ERN4sycl3_V15queueEPKNS2_6detail9half_impl4halfES9_PS7_ii";
const D2H_UC_SYMBOL: &str = "launch_xe_copy_d2h_uc";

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

fn run_40x_ring_round(
    rt: &mut L0Runtime,
    misc: MiscKernels<'_>,
    d_a: &DeviceBuffer,
    d_b: &DeviceBuffer,
    d_out: &mut DeviceBuffer,
    d2h: Option<(&mut PinnedHostBuffer, &mut PinnedHostBuffer)>,
) {
    let mut d2h = d2h;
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
        if let Some((h_40, h_4k)) = d2h.as_mut() {
            cl.copy_d2h(h_40, d_out, 40, None, &[]).unwrap();
            cl.copy_d2h(h_4k, d_out, 4096, None, &[]).unwrap();
        }
        cl.synchronize().unwrap();
    }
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

    for (raw, dst) in [(&a_raw, &mut d_a), (&b_raw, &mut d_b)] {
        h_init.as_bytes_mut().copy_from_slice(raw);
        let cl = rt.compute().unwrap();
        cl.copy_h2d(dst, &h_init, 4096, None, &[]).unwrap();
        cl.synchronize().unwrap();
    }

    for _ in 0..20 {
        run_40x_ring_round(
            &mut rt,
            misc,
            &d_a,
            &d_b,
            &mut d_out,
            Some((&mut h_40, &mut h_4k)),
        );
    }

    let rounds = 21usize;
    let mut add_samples = Vec::with_capacity(rounds);
    for _ in 0..rounds {
        let t0 = Instant::now();
        run_40x_ring_round(&mut rt, misc, &d_a, &d_b, &mut d_out, None);
        add_samples.push(t0.elapsed().as_secs_f64() * 1e6);
    }

    let mut full_samples = Vec::with_capacity(rounds);
    for _ in 0..rounds {
        let t0 = Instant::now();
        run_40x_ring_round(
            &mut rt,
            misc,
            &d_a,
            &d_b,
            &mut d_out,
            Some((&mut h_40, &mut h_4k)),
        );
        full_samples.push(t0.elapsed().as_secs_f64() * 1e6);
    }

    assert_eq!(
        decode_u16_le(h_4k.as_bytes()),
        expected,
        "residual_add_f16 4K bit-exact check"
    );
    assert_eq!(
        decode_u16_le(&h_40.as_bytes()[..40]),
        &expected[..20],
        "residual_add_f16 40B bit-exact check"
    );

    add_samples.sort_by(f64::total_cmp);
    full_samples.sort_by(f64::total_cmp);
    let (add_med, add_p95) = (add_samples[rounds / 2], add_samples[(rounds * 95) / 100]);
    let (full_med, full_p95) = (full_samples[rounds / 2], full_samples[(rounds * 95) / 100]);
    let (hash_4k, hash_40) = (
        hash_bytes_fnv(h_4k.as_bytes()),
        hash_bytes_fnv(&h_40.as_bytes()[..40]),
    );
    rt.enter_idle().unwrap();
    println!(
        "RING_BENCH_RESULT {add_med:.3} {add_p95:.3} {full_med:.3} {full_p95:.3} {hash_4k} {hash_40}"
    );
}

struct StabilityRig<'a> {
    gen: XeGen,
    ring: &'a XePersistentRing,
    heap: &'a InstructionHeap,
    private_va: u64,
    add_kernel: &'a LoadedKernel,
    d2h_kernel: &'a LoadedKernel,
    d_a_va: u64,
    d_b_va: u64,
    d_out_va: u64,
    elems: usize,
    expected_ab: &'a [u16],
    expected_aa: &'a [u16],
}

fn verify_stability_step(
    rig: &StabilityRig<'_>,
    h_out: &mut XeBuffer,
    use_b: bool,
    check_this: bool,
    emit_preamble: bool,
    poison: u8,
    label: &str,
) -> u64 {
    let byte_len = rig.elems * 2;
    if check_this {
        h_out.write_bytes(0, &vec![poison; byte_len]).unwrap();
    }
    let seq = submit_add_on_ring(&RingAddDispatch {
        gen: rig.gen,
        ring: rig.ring,
        heap: rig.heap,
        private_va: rig.private_va,
        add_kernel: rig.add_kernel,
        d2h_kernel: check_this.then_some(rig.d2h_kernel),
        d_a_va: rig.d_a_va,
        d_b_va: if use_b { rig.d_b_va } else { rig.d_a_va },
        d_out_va: rig.d_out_va,
        h_out_va: h_out.gpu_va(),
        elems: rig.elems,
        emit_preamble,
    });
    if check_this {
        rig.ring.wait_seq(seq).expect("wait check");
        let mut raw = vec![0u8; byte_len];
        h_out.read_bytes(0, &mut raw).expect("read h_out");
        let expected = if use_b {
            rig.expected_ab
        } else {
            rig.expected_aa
        };
        assert_eq!(decode_u16_le(&raw), *expected, "{label}");
    }
    seq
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

    for (raw, dst) in [(&a_raw, &d_a), (&b_raw, &d_b)] {
        h_stage.write_bytes(0, raw).expect("write stage");
        dispatcher
            .copy_buffer_bcs(&h_stage, dst, byte_len)
            .expect("upload input");
    }

    let ccs_q = create_ccs_queue(&device);
    let ring = XePersistentRing::with_idle_timeout(&device, ccs_q, None).expect("persistent ring");
    assert!(
        device.vram_used_bytes() <= DEFAULT_VRAM_BUDGET_BYTES,
        "VRAM {} B exceeds 96 MiB cap",
        device.vram_used_bytes()
    );

    let rig = StabilityRig {
        gen: device.info().gen,
        ring: &ring,
        heap: &heap,
        private_va: dispatcher.private_scratch_gpu_va(),
        add_kernel: &add_kernel,
        d2h_kernel: &d2h_kernel,
        d_a_va: d_a.gpu_va(),
        d_b_va: d_b.gpu_va(),
        d_out_va: d_out.gpu_va(),
        elems,
        expected_ab: &expected_ab,
        expected_aa: &expected_aa,
    };

    // 1. 5,000 continuous submits across >156 full 32-slot ring wraps with ZERO hot-path ioctls.
    let t_5k = Instant::now();
    for step in 0..5000usize {
        let use_b = ((step ^ (step / RING_SLOTS)) & 1) == 0;
        let check_this = step == 0 || step == 4999 || (step % 500 == 0);
        verify_stability_step(
            &rig,
            &mut h_out,
            use_b,
            check_this,
            step == 0,
            0x5A,
            &format!("5000-submit mismatch at step {step}"),
        );
    }
    ring.wait_idle().expect("wait_idle after 5k");
    let elapsed_5k_ms = t_5k.elapsed().as_secs_f64() * 1e3;
    assert_eq!(ring.arm_count(), 1);
    assert_eq!(ring.park_count(), 0);
    assert!(ring.is_armed());

    // 2. 100 explicit park / re-arm cycles with bit-exact verification on every cycle.
    ring.park().expect("initial park before 100x cycles");
    assert!(!ring.is_armed());
    let t_park = Instant::now();
    for cycle in 0..100usize {
        verify_stability_step(
            &rig,
            &mut h_out,
            (cycle & 1) == 0,
            true,
            false,
            0xA5,
            &format!("park/re-arm cycle {cycle} mismatch"),
        );
        assert!(ring.is_armed());
        ring.park().expect("park cycle");
        assert!(!ring.is_armed());
    }
    let elapsed_park_ms = t_park.elapsed().as_secs_f64() * 1e3;
    assert_eq!((ring.arm_count(), ring.park_count()), (101, 101));
    assert!(!device.is_queue_banned(ccs_q).expect("check ban"));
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
