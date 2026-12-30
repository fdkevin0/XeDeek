//! Live Arc A770 (`xe.ko`) verification gates for the Direct Submission Persistent Ring
//! (`XePersistentRing`). Stay strictly within `<= 96 MiB` VRAM (`--test-threads=1`).

#![forbid(unsafe_code)]

use std::io::{BufRead, BufReader, Read, Write};
use std::process::{Command, Stdio};

use xedeek_gpu::xe_direct_test::{
    encode_compute_walker_with_sync, encode_ring_ccs_preamble, pack_kernel_payload,
    ring_slot_ioh_offset, InstructionHeap, LoadedKernel, XeBuffer, XeDevice, XeDispatcher, XeGen,
    XeKernelArg, XePersistentRing, DEFAULT_VRAM_BUDGET_BYTES, DRM_XE_EXEC_QUEUE_LOW_LATENCY_HINT,
    DRM_XE_QUERY_CONFIG_FLAG_HAS_LOW_LATENCY, RING_IOH_RESERVED, RING_SLOTS,
};
use xedeek_gpu::{
    f16_bits_to_f32, f32_to_f16_bits, resolve_kernels_path, resolve_pack_path, splitmix64,
    ZebinPack,
};

const ADD_F16_SYMBOL: &str =
    "launch_residual_add_f16ERN4sycl3_V15queueEPKNS2_6detail9half_impl4halfES9_PS7_ii";
const D2H_UC_SYMBOL: &str = "launch_xe_copy_d2h_uc";

fn deterministic_f16_payload(count: usize, seed: u64) -> (Vec<u16>, Vec<u8>) {
    let mut state = seed;
    let vals: Vec<u16> = (0..count)
        .map(|_| {
            let u = ((splitmix64(&mut state) >> 40) as f32) / ((1u32 << 24) as f32);
            f32_to_f16_bits((u * 2.0 - 1.0) * 1.5)
        })
        .collect();
    let raw = vals.iter().flat_map(|h| h.to_le_bytes()).collect();
    (vals, raw)
}

fn expected_f16_add(a: &[u16], b: &[u16]) -> Vec<u16> {
    a.iter()
        .zip(b)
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

struct LiveRingEnv {
    device: XeDevice,
    dispatcher: XeDispatcher,
    heap: InstructionHeap,
    add_kernel: LoadedKernel,
    d2h_kernel: LoadedKernel,
}

impl LiveRingEnv {
    fn open() -> Self {
        let path = resolve_pack_path(&resolve_kernels_path()).expect("resolve native zebin pack");
        let pack = ZebinPack::from_file(&path).expect("load zebin pack");
        let device = XeDevice::open_default().expect("open /dev/dri/renderD128");
        let dispatcher = XeDispatcher::new(&device).expect("dispatcher");
        let heap = InstructionHeap::from_zebin_pack(&device, &pack).expect("instruction heap");
        let add_kernel = heap
            .find_containing(ADD_F16_SYMBOL)
            .expect("residual_add_f16")
            .clone();
        let d2h_kernel = heap
            .find_containing(D2H_UC_SYMBOL)
            .expect("xe_copy_d2h_uc")
            .clone();
        Self {
            device,
            dispatcher,
            heap,
            add_kernel,
            d2h_kernel,
        }
    }

    fn upload_ab(
        &mut self,
        elems: usize,
        seed_a: u64,
        seed_b: u64,
    ) -> (Vec<u16>, Vec<u16>, XeBuffer, XeBuffer, XeBuffer) {
        let byte_len = elems * 2;
        let (a_vals, a_raw) = deterministic_f16_payload(elems, seed_a);
        let (b_vals, b_raw) = deterministic_f16_payload(elems, seed_b);
        let mut h_stage = XeBuffer::alloc_host(&self.device, byte_len).expect("h_stage");
        let d_a = XeBuffer::alloc_vram(&self.device, byte_len).expect("d_a");
        let d_b = XeBuffer::alloc_vram(&self.device, byte_len).expect("d_b");
        let d_out = XeBuffer::alloc_vram(&self.device, byte_len).expect("d_out");
        for (raw, dst) in [(&a_raw, &d_a), (&b_raw, &d_b)] {
            h_stage.write_bytes(0, raw).expect("write stage");
            self.dispatcher
                .copy_buffer_bcs(&h_stage, dst, byte_len)
                .expect("upload input");
        }
        assert!(self.device.vram_used_bytes() <= DEFAULT_VRAM_BUDGET_BYTES);
        (a_vals, b_vals, d_a, d_b, d_out)
    }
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

fn push_walker(
    job: &RingAddDispatch<'_>,
    kernel: &LoadedKernel,
    groups: [u32; 3],
    args: &[XeKernelArg<'_>],
    slot_ioh_off: usize,
    bufs: (&mut Vec<u8>, &mut Vec<u32>),
) {
    let (ioh, cmd) = bufs;
    let payload = pack_kernel_payload(job.gen, kernel, [8, 1, 1], groups, args, job.private_va)
        .expect("pack");
    let ioh_off = (slot_ioh_off + ioh.len()) as u32;
    ioh.extend_from_slice(&payload.ioh_bytes);
    ioh.resize(ioh.len().next_multiple_of(64), 0);
    encode_compute_walker_with_sync(
        job.gen,
        kernel,
        &payload,
        ioh_off,
        [8, 1, 1],
        groups,
        false,
        cmd,
    );
}

fn submit_add_on_ring(job: &RingAddDispatch<'_>) -> u64 {
    let slot = job.ring.begin_slot().expect("begin ring slot");
    let slot_ioh_off = ring_slot_ioh_offset(slot);
    let mut ioh = vec![0u8; RING_IOH_RESERVED];
    let mut cmd = Vec::with_capacity(128);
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
    let chunks = (job.elems / 128) as u64;
    push_walker(
        job,
        job.add_kernel,
        [chunks.div_ceil(8) as u32, 1, 1],
        &[
            XeKernelArg::from_pod(&chunks),
            XeKernelArg::DevicePtr(job.d_a_va),
            XeKernelArg::DevicePtr(job.d_b_va),
            XeKernelArg::DevicePtr(job.d_out_va),
        ],
        slot_ioh_off,
        (&mut ioh, &mut cmd),
    );
    if let Some(d2h_k) = job.d2h_kernel {
        let n_dwords = ((job.elems * 2) / 4) as i32;
        let n_dw_bytes = n_dwords.to_le_bytes();
        let groups = ((n_dwords as usize).div_ceil(64)).div_ceil(8) as u32;
        push_walker(
            job,
            d2h_k,
            [groups, 1, 1],
            &[
                XeKernelArg::DevicePtr(job.d_out_va),
                XeKernelArg::DevicePtr(job.h_out_va),
                XeKernelArg::ByValue(&n_dw_bytes),
            ],
            slot_ioh_off,
            (&mut ioh, &mut cmd),
        );
    }
    job.ring
        .submit_slot(slot, &ioh, &mut cmd)
        .expect("submit ring slot")
}

#[test]
#[ignore = "requires live Arc A770 xe.ko GPU (run via m3-gpu-gate --test-threads=1)"]
fn xe_direct_ring_stability_5000_submits_and_100_park_rearm() {
    let mut env = LiveRingEnv::open();
    let elems = 2048usize;
    let byte_len = elems * 2;
    let (a_vals, b_vals, d_a, d_b, d_out) = env.upload_ab(elems, 0x5000_0001, 0x5000_0002);
    let (expected_ab, expected_aa) = (
        expected_f16_add(&a_vals, &b_vals),
        expected_f16_add(&a_vals, &a_vals),
    );
    let mut h_out = XeBuffer::alloc_host(&env.device, byte_len).expect("h_out");
    let ccs_q = create_ccs_queue(&env.device);
    let ring =
        XePersistentRing::with_idle_timeout(&env.device, ccs_q, None).expect("persistent ring");
    assert!(env.device.vram_used_bytes() <= DEFAULT_VRAM_BUDGET_BYTES);

    let mut run_step = |use_b: bool, check: bool, preamble: bool, poison: u8, label: &str| {
        if check {
            h_out.write_bytes(0, &vec![poison; byte_len]).unwrap();
        }
        let seq = submit_add_on_ring(&RingAddDispatch {
            gen: env.device.info().gen,
            ring: &ring,
            heap: &env.heap,
            private_va: env.dispatcher.private_scratch_gpu_va(),
            add_kernel: &env.add_kernel,
            d2h_kernel: check.then_some(&env.d2h_kernel),
            d_a_va: d_a.gpu_va(),
            d_b_va: if use_b { d_b.gpu_va() } else { d_a.gpu_va() },
            d_out_va: d_out.gpu_va(),
            h_out_va: h_out.gpu_va(),
            elems,
            emit_preamble: preamble,
        });
        if check {
            ring.wait_seq(seq).expect("wait check");
            let mut raw = vec![0u8; byte_len];
            h_out.read_bytes(0, &mut raw).expect("read h_out");
            assert_eq!(
                decode_u16_le(&raw),
                if use_b {
                    expected_ab.as_slice()
                } else {
                    expected_aa.as_slice()
                },
                "{label}"
            );
        }
    };

    for step in 0..5000usize {
        let use_b = ((step ^ (step / RING_SLOTS)) & 1) == 0;
        run_step(
            use_b,
            step == 0 || step == 4999 || step % 500 == 0,
            step == 0,
            0x5A,
            &format!("step {step}"),
        );
    }
    ring.wait_idle().expect("wait_idle after 5k");
    assert_eq!(
        (ring.arm_count(), ring.park_count(), ring.is_armed()),
        (1, 0, true)
    );

    ring.park().expect("initial park");
    assert!(!ring.is_armed());
    for cycle in 0..100usize {
        run_step(
            (cycle & 1) == 0,
            true,
            false,
            0xA5,
            &format!("cycle {cycle}"),
        );
        assert!(ring.is_armed());
        ring.park().expect("park cycle");
        assert!(!ring.is_armed());
    }
    assert_eq!((ring.arm_count(), ring.park_count()), (101, 101));
    assert!(!env.device.is_queue_banned(ccs_q).expect("check ban"));
    drop(ring);
    env.device
        .destroy_exec_queue(ccs_q)
        .expect("destroy CCS queue");
}

#[test]
#[ignore = "requires live Arc A770 xe.ko GPU (run via m3-gpu-gate --test-threads=1)"]
fn xe_direct_ring_sigkill_crash_cleanup() {
    let mut child = Command::new(std::env::current_exe().expect("current_exe"))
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

    let mut reader = BufReader::new(child.stdout.take().expect("child stdout"));
    let (mut line, mut saw_armed) = (String::new(), false);
    while reader.read_line(&mut line).expect("read child stdout") > 0 {
        if line.trim() == "ARMED" {
            saw_armed = true;
            break;
        }
        line.clear();
    }
    assert!(saw_armed, "child exited without signaling ARMED");
    child.kill().expect("SIGKILL child");
    assert!(!child.wait().expect("reap SIGKILL child").success());

    let mut env = LiveRingEnv::open();
    let elems = 1024usize;
    let (a_vals, b_vals, d_a, d_b, d_out) = env.upload_ab(elems, 0xDEAD_0001, 0xBEEF_0002);
    let h_out = XeBuffer::alloc_host(&env.device, elems * 2).expect("h_out");
    let chunks = (elems / 128) as u64;
    env.dispatcher
        .dispatch_kernel(
            &env.heap,
            &env.add_kernel,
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
    env.dispatcher
        .copy_buffer_bcs(&d_out, &h_out, elems * 2)
        .expect("post-SIGKILL d2h");
    let mut raw = vec![0u8; elems * 2];
    h_out
        .read_bytes(0, &mut raw)
        .expect("read post-SIGKILL out");
    assert_eq!(decode_u16_le(&raw), expected_f16_add(&a_vals, &b_vals));
    assert!(!env
        .device
        .is_queue_banned(env.device.ccs_queue_id())
        .expect("ccs ban check"));
}

#[test]
#[ignore = "child entrypoint invoked by xe_direct_ring_sigkill_crash_cleanup"]
fn xe_direct_ring_sigkill_child() {
    if std::env::var_os("XEDEEK_RING_SIGKILL_CHILD").is_none() {
        return;
    }
    let mut env = LiveRingEnv::open();
    let elems = 512usize;
    let (_, _, d_a, d_b, d_out) = env.upload_ab(elems, 0xCAFE_0001, 0xCAFE_0002);
    let ccs_q = create_ccs_queue(&env.device);
    let ring = XePersistentRing::with_idle_timeout(&env.device, ccs_q, None).expect("child ring");
    let seq = submit_add_on_ring(&RingAddDispatch {
        gen: env.device.info().gen,
        ring: &ring,
        heap: &env.heap,
        private_va: env.dispatcher.private_scratch_gpu_va(),
        add_kernel: &env.add_kernel,
        d2h_kernel: None,
        d_a_va: d_a.gpu_va(),
        d_b_va: d_b.gpu_va(),
        d_out_va: d_out.gpu_va(),
        h_out_va: 0,
        elems,
        emit_preamble: true,
    });
    ring.wait_seq(seq).expect("child wait_seq");
    assert!(ring.is_armed());
    let mut out = std::io::stdout().lock();
    writeln!(out, "ARMED").expect("write ARMED");
    out.flush().expect("flush ARMED");
    let _ = std::io::stdin().read(&mut [0u8; 1]);
}
