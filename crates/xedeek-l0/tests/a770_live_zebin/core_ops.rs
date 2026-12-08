use half::f16;
use xedeek_l0::{
    DeviceArena, DeviceBuffer, EventPool, GroupCount, GroupSize, KernelCatalog, KernelUnit,
    L0Context, L0Runtime, LaunchArgs, MiscKernels, Module, PinnedHostBuffer, PinnedHostPool,
    W4a16Kernels, ZebinPack, DEFAULT_SPIN_BUDGET,
};

use crate::harness::*;

#[test]
#[ignore = "requires kernels/xedeek_acm_g10.zebin_pack or compiled .o artifacts"]
fn extracts_all_12_kernel_objects_and_ze_info() {
    let pack = ZebinPack::from_file(kernels_dir()).expect("load ZebinPack");
    let (blobs, kernels, units) = (
        pack.total_blob_count(),
        pack.total_kernel_count(),
        pack.unit_count(),
    );
    eprintln!("Loaded {blobs} EM_INTELGT .zebin blobs ({kernels} kernels) across {units} units");
    assert_eq!(units, KernelUnit::ALL.len());
    assert!(kernels >= 500, "expected >=500 kernels, got {kernels}");
}

#[test]
#[ignore = "requires live Intel Arc GPU and compiled esimd_norms_rope.cpp.o"]
fn live_a770_esimd_residual_add_f16_zero_sycl() {
    let ctx = L0Context::new().expect("L0Context::new");
    let info = ctx.device_info();
    assert_eq!(info.vendor_id, 0x8086, "expected Intel GPU");

    let bundle = load_norms_rope_bundle();
    let (blob, kinfo) = bundle
        .blobs
        .iter()
        .find_map(|b| {
            b.ze_info
                .kernels
                .iter()
                .find(|k| {
                    k.name.contains("launch_residual_add_f16") && k.execution_env.simd_size == 1
                })
                .map(|k| (b, k))
        })
        .expect("ESIMD launch_residual_add_f16 kernel in .zebin");

    let explicit = kinfo.explicit_args();
    assert_eq!(explicit.len(), 4);
    assert_eq!(
        (explicit[0].arg_type.as_str(), explicit[0].size),
        ("arg_byvalue", 8)
    );
    assert!(explicit[1..4].iter().all(|a| a.arg_type == "arg_bypointer"));

    let module = Module::from_native_zebin(&ctx, &blob.bytes).expect("zeModuleCreate native");
    let kernel = module.kernel(&kinfo.name).expect("zeKernelCreate");

    const N: usize = 4096;
    const CHUNKS: u64 = (N / 128) as u64;
    const BYTES: usize = N * 2;
    let a_vals: Vec<f16> = (0..N)
        .map(|i| f16::from_f32(((i as f32) * 0.013_7 - 12.5).sin() * 4.0))
        .collect();
    let b_vals: Vec<f16> = (0..N)
        .map(|i| f16::from_f32(((i as f32) * 0.029_1 + 3.25).cos() * 2.5))
        .collect();
    let expected: Vec<f16> = a_vals
        .iter()
        .zip(&b_vals)
        .map(|(a, b)| f16::from_f32(a.to_f32() + b.to_f32()))
        .collect();

    let mut h_a = PinnedHostBuffer::alloc_aligned(&ctx, BYTES).expect("h_a");
    let mut h_b = PinnedHostBuffer::alloc_aligned(&ctx, BYTES).expect("h_b");
    let mut h_out = PinnedHostBuffer::alloc_aligned(&ctx, BYTES).expect("h_out");
    h_a.write_bytes(&slice_to_bytes(&a_vals))
        .expect("write h_a");
    h_b.write_bytes(&slice_to_bytes(&b_vals))
        .expect("write h_b");
    let mut d_a = DeviceBuffer::alloc_aligned(&ctx, BYTES).expect("d_a");
    let mut d_b = DeviceBuffer::alloc_aligned(&ctx, BYTES).expect("d_b");
    let mut d_out = DeviceBuffer::alloc_aligned(&ctx, BYTES).expect("d_out");

    let pool = EventPool::new(&ctx, 8).expect("EventPool");
    let (ev_h2d, ev_kernel, ev_d2h) = (
        pool.create_event().expect("ev_h2d"),
        pool.create_event().expect("ev_kernel"),
        pool.create_event().expect("ev_d2h"),
    );

    let mut runtime = L0Runtime::new(ctx);
    {
        let copy = runtime.copy().expect("copy");
        copy.copy_h2d(&mut d_a, &h_a, BYTES, None, &[])
            .expect("h2d a");
        copy.copy_h2d(&mut d_b, &h_b, BYTES, Some(&ev_h2d), &[])
            .expect("h2d b");
    }
    {
        let compute = runtime.compute().expect("compute");
        compute
            .fill_zero(&mut d_out, None, &[&ev_h2d])
            .expect("fill_zero");
        let args = LaunchArgs::new()
            .scalar_u64(CHUNKS)
            .device_buffer(&d_a)
            .device_buffer(&d_b)
            .device_buffer(&d_out);
        compute
            .launch(
                &kernel,
                GroupSize::d1(8),
                GroupCount::d1((CHUNKS as u32).div_ceil(8)),
                &args,
                Some(&ev_kernel),
                &[],
            )
            .expect("launch residual_add_f16");
    }
    runtime
        .copy()
        .expect("copy")
        .copy_d2h(&mut h_out, &d_out, BYTES, Some(&ev_d2h), &[&ev_kernel])
        .expect("d2h out");
    ev_d2h
        .wait_bounded_spin(DEFAULT_SPIN_BUDGET)
        .expect("spin wait");

    let got: Vec<f16> = bytes_to_vec(h_out.as_bytes());
    let bit_mismatches = got
        .iter()
        .zip(&expected)
        .filter(|(g, e)| g.to_bits() != e.to_bits())
        .count();
    assert_eq!(bit_mismatches, 0, "expected bit-exact FP16 parity");
    runtime.enter_idle().expect("enter_idle");
    assert!(runtime.is_idle());
}

#[test]
#[ignore = "requires live Intel Arc GPU and kernels/xedeek_acm_g10.zebin_pack"]
fn live_a770_esimd_rmsnorm_2d_slm_zero_sycl() {
    let ctx = L0Context::new().expect("L0Context::new");
    let bundle = load_norms_rope_bundle();
    let (blob, kinfo) = bundle
        .find_kernel("launch_rmsnorm_fastILi16ELi1EE")
        .expect("ESIMD launch_rmsnorm_fast<16, 1>");
    assert_eq!(
        (
            kinfo.execution_env.simd_size,
            kinfo.execution_env.slm_size,
            kinfo.explicit_args().len()
        ),
        (1, 1024, 7)
    );

    let module = Module::from_native_zebin(&ctx, &blob.bytes).expect("zeModuleCreate native");
    let kernel = module.kernel(&kinfo.name).expect("zeKernelCreate");

    const M: usize = 4;
    const HIDDEN: usize = 1024;
    const EPS: f32 = 1e-6;
    const X_BYTES: usize = M * HIDDEN * 2;
    const W_BYTES: usize = HIDDEN * 4;
    let x_vals: Vec<f16> = (0..M * HIDDEN)
        .map(|i| f16::from_f32(((i as f32) * 0.0173 - 5.0).sin() * 2.0))
        .collect();
    let w_vals: Vec<f32> = (0..HIDDEN)
        .map(|i| 0.5 + ((i as f32) * 0.031).cos() * 0.5)
        .collect();

    let mut expected = vec![0.0f32; M * HIDDEN];
    for row in 0..M {
        let sl = &x_vals[row * HIDDEN..(row + 1) * HIDDEN];
        let sum_sq: f32 = sl.iter().map(|v| v.to_f32() * v.to_f32()).sum();
        let inv_rms = 1.0f32 / (sum_sq / (HIDDEN as f32) + EPS).sqrt();
        for col in 0..HIDDEN {
            expected[row * HIDDEN + col] =
                f16::from_f32((sl[col].to_f32() * inv_rms) * w_vals[col]).to_f32();
        }
    }

    let mut h_x = PinnedHostBuffer::alloc_aligned(&ctx, X_BYTES).expect("h_x");
    let mut h_w = PinnedHostBuffer::alloc_aligned(&ctx, W_BYTES).expect("h_w");
    let mut h_out = PinnedHostBuffer::alloc_aligned(&ctx, X_BYTES).expect("h_out");
    h_x.write_bytes(&slice_to_bytes(&x_vals))
        .expect("write h_x");
    h_w.write_bytes(&slice_to_bytes(&w_vals))
        .expect("write h_w");
    let mut d_x = DeviceBuffer::alloc_aligned(&ctx, X_BYTES).expect("d_x");
    let mut d_w = DeviceBuffer::alloc_aligned(&ctx, W_BYTES).expect("d_w");
    let d_out = DeviceBuffer::alloc_aligned(&ctx, X_BYTES).expect("d_out");

    let pool = EventPool::new(&ctx, 8).expect("EventPool");
    let (ev_h2d, ev_kernel, ev_d2h) = (
        pool.create_event().expect("ev_h2d"),
        pool.create_event().expect("ev_kernel"),
        pool.create_event().expect("ev_d2h"),
    );
    let mut runtime = L0Runtime::new(ctx);
    {
        let copy = runtime.copy().expect("copy");
        copy.copy_h2d(&mut d_x, &h_x, X_BYTES, None, &[])
            .expect("h2d x");
        copy.copy_h2d(&mut d_w, &h_w, W_BYTES, Some(&ev_h2d), &[])
            .expect("h2d w");
    }
    let args = LaunchArgs::new()
        .device_buffer(&d_x)
        .scalar_i32(HIDDEN as i32)
        .device_buffer(&d_out)
        .scalar_i32((HIDDEN / 64) as i32)
        .device_buffer(&d_w)
        .scalar_f32(1.0f32 / (HIDDEN as f32))
        .scalar_f32(EPS);
    runtime
        .compute()
        .expect("compute")
        .launch(
            &kernel,
            GroupSize::new(16, 1, 1),
            GroupCount::new(1, M as u32, 1),
            &args,
            Some(&ev_kernel),
            &[&ev_h2d],
        )
        .expect("launch rmsnorm_fast<16,1>");
    runtime
        .copy()
        .expect("copy")
        .copy_d2h(&mut h_out, &d_out, X_BYTES, Some(&ev_d2h), &[&ev_kernel])
        .expect("d2h out");
    ev_d2h
        .wait_bounded_spin(DEFAULT_SPIN_BUDGET)
        .expect("spin wait");

    assert_parity(
        "rmsnorm_fast<16,1>",
        &f16_bytes_to_f32_vec(h_out.as_bytes()),
        &expected,
        2e-3,
        0.99999,
    );
    runtime.enter_idle().expect("enter_idle");
    assert!(runtime.is_idle());
}

#[test]
#[ignore = "requires live Intel Arc A770 and compiled kernel objects"]
fn live_a770_catalog_loads_all_9_bundles() {
    let ctx = L0Context::new().expect("L0Context::new");
    let catalog = KernelCatalog::load_from_dir(&ctx, kernels_dir()).expect("KernelCatalog");
    for unit in [
        KernelUnit::HcQsaPle,
        KernelUnit::GatedDeltanet,
        KernelUnit::GqaRope,
        KernelUnit::W4a16Gemv,
        KernelUnit::MoeW3a16,
        KernelUnit::MoeW4a16,
        KernelUnit::NormsRope,
        KernelUnit::EmbedSample,
        KernelUnit::Dflash2,
    ] {
        assert!(catalog.has_unit(unit), "missing unit {unit:?}");
    }
    assert!(catalog.total_kernel_count() >= 400);
}

#[test]
#[ignore = "requires live Intel Arc A770 and compiled kernel objects"]
fn live_a770_device_arena_pinned_pool_recorded_graph_and_schema_guard() {
    let ctx = L0Context::new().expect("L0Context::new");
    let catalog = KernelCatalog::load_from_dir(&ctx, kernels_dir()).expect("KernelCatalog");

    const N: usize = 1024;
    const BYTES: usize = N * 2;
    let mut arena = DeviceArena::for_device(&ctx);
    let (a_alloc, b_alloc, c_alloc) = (
        arena.reserve(BYTES).expect("reserve a"),
        arena.reserve(BYTES).expect("reserve b"),
        arena.reserve(BYTES).expect("reserve c"),
    );
    arena.materialize(&ctx).expect("materialize");
    assert!(arena.slab(0).expect("slab0").is_resident());

    let mut pool = PinnedHostPool::with_default_alignment(&ctx, 2, 4096).expect("PinnedHostPool");
    let a_vals: Vec<f16> = (0..N).map(|i| det_f16(i, 1.5)).collect();
    let b_vals: Vec<f16> = (0..N).map(|i| det_f16(i + 5000, 1.0)).collect();
    pool.slot_mut(0)
        .unwrap()
        .write_bytes(&slice_to_bytes(&a_vals))
        .unwrap();
    pool.slot_mut(1)
        .unwrap()
        .write_bytes(&slice_to_bytes(&b_vals))
        .unwrap();

    let mut rt = L0Runtime::new(ctx);
    {
        let (left, right) = pool.slots_mut().split_at_mut(1);
        let slab = arena.slab_mut(0).unwrap();
        let copy = rt.copy().expect("copy");
        copy.copy_h2d_at(slab, a_alloc.offset, &left[0], 0, BYTES, None, &[])
            .unwrap();
        copy.copy_h2d_at(slab, b_alloc.offset, &right[0], 0, BYTES, None, &[])
            .unwrap();
        copy.fill_zero_at(slab, c_alloc.offset, BYTES, None, &[])
            .unwrap();
        copy.synchronize().unwrap();
    }

    let resid_k = catalog
        .find_kernel(KernelUnit::NormsRope, |k| {
            k.execution_env().simd_size == 1 && k.name().contains("launch_residual_add_f16")
        })
        .expect("residual kernel");
    let bad_args = LaunchArgs::new().scalar_i32(8).null_ptr();
    assert!(rt
        .compute()
        .unwrap()
        .launch(
            resid_k,
            GroupSize::d1(8),
            GroupCount::d1(1),
            &bad_args,
            None,
            &[]
        )
        .is_err());

    for _ in 0..2 {
        MiscKernels::new(&catalog)
            .residual_add_f16(
                rt.compute().unwrap(),
                arena.device_addr(a_alloc).unwrap(),
                arena.device_addr(b_alloc).unwrap(),
                arena.device_addr(c_alloc).unwrap(),
                1,
                N as i32,
                None,
                &[],
            )
            .expect("launch residual_add");
    }
    rt.compute().unwrap().synchronize().expect("sync compute");
    rt.copy()
        .unwrap()
        .copy_d2d_arena(&mut arena, b_alloc, 0, c_alloc, 0, BYTES, None, &[])
        .expect("copy_d2d_arena");
    rt.copy().unwrap().synchronize().unwrap();

    let got = f16_bytes_to_f32_vec(&download_d2h_arena(
        &mut rt,
        &arena,
        b_alloc,
        pool.slot_mut(0).unwrap(),
        BYTES,
    ));
    let expected: Vec<f32> = a_vals
        .iter()
        .zip(&b_vals)
        .map(|(a, b)| f16::from_f32(a.to_f32() + b.to_f32()).to_f32())
        .collect();
    assert_eq!(max_abs_err_f32(&got, &expected), 0.0);
    rt.enter_idle().unwrap();
}

#[test]
#[ignore = "requires live Intel Arc A770 and compiled kernel objects"]
fn live_a770_family1_w4a16_linear_and_split() {
    const K: usize = 512;
    const N0: usize = 64;
    const N1: usize = 128;
    const N2: usize = 32;
    const N: usize = N0 + N1 + N2;
    const M_MAX: usize = 48;

    let mut g = GpuTestCtx::new();
    let w_f32: Vec<f32> = (0..N * K).map(|i| det_f32(i, 0.25)).collect();
    let (qw, sc) = quantize_pack_w4a16_g128(&w_f32, N, K);
    let x_f16: Vec<f16> = (0..M_MAX * K).map(|i| det_f16(i + 77, 0.8)).collect();

    let d_x = g.upload(&x_f16);
    let d_qw = g.upload(&qw);
    let d_sc = g.upload(&sc);
    let d_y = g.alloc(M_MAX * N * 2);
    let (d_y0, d_y1, d_y2) = (
        g.alloc(8 * N0 * 2),
        g.alloc(8 * N1 * 2),
        g.alloc(8 * N2 * 2),
    );

    for m in [1usize, 4usize] {
        W4a16Kernels::new(&g.catalog)
            .w4a16_linear_split(
                g.rt.compute().unwrap(),
                d_x.addr,
                d_qw.addr,
                d_sc.addr,
                d_y0.addr,
                N0 as i32,
                d_y1.addr,
                N1 as i32,
                d_y2.addr,
                N2 as i32,
                m as i32,
                K as i32,
                None,
                &[],
            )
            .unwrap();
        g.sync();
        let (got0, got1, got2) = (
            g.download_f16_as_f32(d_y0, m * N0),
            g.download_f16_as_f32(d_y1, m * N1),
            g.download_f16_as_f32(d_y2, m * N2),
        );
        let mut combined = Vec::with_capacity(m * N);
        for r in 0..m {
            combined.extend_from_slice(&got0[r * N0..(r + 1) * N0]);
            combined.extend_from_slice(&got1[r * N1..(r + 1) * N1]);
            combined.extend_from_slice(&got2[r * N2..(r + 1) * N2]);
        }
        let exp = ref_w4a16_linear(&x_f16[..m * K], &qw, &sc, m, N, K, None);
        assert_parity(
            &format!("w4a16_linear_split M={m}"),
            &combined,
            &exp,
            0.05,
            0.99999,
        );
    }

    W4a16Kernels::new(&g.catalog)
        .w4a16_linear(
            g.rt.compute().unwrap(),
            d_x.addr,
            d_qw.addr,
            d_sc.addr,
            d_y.addr,
            M_MAX as i32,
            N as i32,
            K as i32,
            None,
            None,
            &[],
        )
        .unwrap();
    g.sync();
    let got_pf = g.download_f16_as_f32(d_y, M_MAX * N);
    let exp_pf = ref_w4a16_linear(&x_f16, &qw, &sc, M_MAX, N, K, None);
    assert_parity("w4a16_linear prefill_slm", &got_pf, &exp_pf, 0.05, 0.99999);
    g.finish();
}

#[test]
#[ignore = "requires live Intel Arc A770 and compiled kernel objects"]
fn live_a770_q8_g128_linear_f16() {
    let mut g = GpuTestCtx::new();
    for (n, k, m) in [
        (256usize, 8192usize, 1usize),
        (8192, 256, 2),
        (256, 2048, 2),
        (256, 2048, 4),
    ] {
        let x: Vec<f16> = (0..m * k).map(|i| det_f16(i + 11, 0.8)).collect();
        let w_f32: Vec<f32> = (0..n * k).map(|i| det_f32(i + 23, 0.05)).collect();
        let (qw, sc) = quantize_pack_q8_g128(&w_f32, n, k);
        let (d_x, d_qw, d_sc, d_out) = (
            g.upload(&x),
            g.upload(&qw),
            g.upload(&sc),
            g.alloc(m * n * 2),
        );
        W4a16Kernels::new(&g.catalog)
            .q8_g128_linear_f16(
                g.rt.compute().unwrap(),
                d_x.addr,
                d_qw.addr,
                d_sc.addr,
                d_out.addr,
                m as i32,
                n as i32,
                k as i32,
                None,
                &[],
            )
            .unwrap();
        g.sync();
        let got = g.download_f16_as_f32(d_out, m * n);
        let exp = ref_q8_g128_linear(&x, &qw, &sc, m, n, k, None, None);
        assert_parity(
            &format!("q8_g128_linear M={m} N={n} K={k}"),
            &got,
            &exp,
            0.02,
            0.99999,
        );
    }
    g.finish();
}

fn check_q8_dpas_case(
    g: &mut GpuTestCtx,
    m: usize,
    n: usize,
    k: usize,
    with_bias_res: bool,
    tol: f32,
) {
    let x: Vec<f16> = (0..m * k).map(|i| det_f16(i + 17, 0.7)).collect();
    let w_f32: Vec<f32> = (0..n * k).map(|i| det_f32(i + 31, 0.05)).collect();
    let bias: Vec<f16> = (0..n).map(|i| det_f16(i + 101, 0.5)).collect();
    let res_init: Vec<f16> = (0..m * n).map(|i| det_f16(i + 211, 0.5)).collect();
    let (qw, sc) = quantize_pack_q8_g128(&w_f32, n, k);

    let (d_x, d_qw, d_sc, d_bias, d_out) = (
        g.upload(&x),
        g.upload(&qw),
        g.upload(&sc),
        g.upload(&bias),
        g.upload(&res_init),
    );
    W4a16Kernels::new(&g.catalog)
        .q8_g128_linear_f16_bias_residual(
            g.rt.compute().unwrap(),
            d_x.addr,
            d_qw.addr,
            d_sc.addr,
            d_out.addr,
            m as i32,
            n as i32,
            k as i32,
            with_bias_res.then_some(d_bias.addr),
            with_bias_res.then_some(d_out.addr),
            None,
            &[],
        )
        .unwrap();
    g.sync();
    let got = g.download_f16_as_f32(d_out, m * n);
    let exp = ref_q8_g128_linear(
        &x,
        &qw,
        &sc,
        m,
        n,
        k,
        with_bias_res.then_some(&bias),
        with_bias_res.then_some(&res_init),
    );
    assert_parity(
        &format!("q8_dpas M={m} bias={with_bias_res}"),
        &got,
        &exp,
        tol,
        0.99999,
    );
}

#[test]
#[ignore = "requires live Intel Arc A770 GPU"]
fn live_a770_q8_g128_dpas_prefill_parity() {
    let mut g = GpuTestCtx::new();
    check_q8_dpas_case(&mut g, 16, 272, 256, false, 5e-3);
    check_q8_dpas_case(&mut g, 32, 272, 512, true, 1e-2);
    check_q8_dpas_case(&mut g, 64, 512, 384, false, 1e-2);
    check_q8_dpas_case(&mut g, 133, 272, 256, true, 1e-2);
    check_q8_dpas_case(&mut g, 256, 512, 256, true, 1e-2);
    check_q8_dpas_case(&mut g, 1, 256, 512, true, 5e-3);
    check_q8_dpas_case(&mut g, 4, 256, 512, true, 5e-3);
    g.finish();
}

fn check_q8_gate_up_silu_case(g: &mut GpuTestCtx, m: usize, n: usize, k: usize) {
    let x: Vec<f16> = (0..m * k).map(|i| det_f16(i + 17, 0.7)).collect();
    let gw_f32: Vec<f32> = (0..n * k).map(|i| det_f32(i + 31, 0.04)).collect();
    let uw_f32: Vec<f32> = (0..n * k).map(|i| det_f32(i + 73, 0.04)).collect();
    let (g_qw, g_sc) = quantize_pack_q8_g128(&gw_f32, n, k);
    let (u_qw, u_sc) = quantize_pack_q8_g128(&uw_f32, n, k);
    let (d_x, d_gqw, d_gsc, d_uqw, d_usc, d_out) = (
        g.upload(&x),
        g.upload(&g_qw),
        g.upload(&g_sc),
        g.upload(&u_qw),
        g.upload(&u_sc),
        g.alloc(m * n * 2),
    );
    W4a16Kernels::new(&g.catalog)
        .q8_g128_gate_up_silu_f16(
            g.rt.compute().unwrap(),
            d_x.addr,
            d_gqw.addr,
            d_gsc.addr,
            d_uqw.addr,
            d_usc.addr,
            d_out.addr,
            m as i32,
            n as i32,
            k as i32,
            None,
            &[],
        )
        .unwrap();
    g.sync();
    let got = g.download_f16_as_f32(d_out, m * n);
    let g_ref = ref_q8_g128_linear(&x, &g_qw, &g_sc, m, n, k, None, None);
    let u_ref = ref_q8_g128_linear(&x, &u_qw, &u_sc, m, n, k, None, None);
    let exp: Vec<f32> = g_ref
        .iter()
        .zip(&u_ref)
        .map(|(&gv, &uv)| f16::from_f32((gv / (1.0 + (-gv).exp())) * uv).to_f32())
        .collect();
    assert_parity(&format!("q8_gate_up_silu M={m}"), &got, &exp, 1e-2, 0.9999);
}

#[test]
#[ignore = "requires live Intel Arc A770 GPU"]
fn live_a770_q8_g128_gate_up_silu_parity() {
    let mut g = GpuTestCtx::new();
    check_q8_gate_up_silu_case(&mut g, 1, 1536, 2048);
    check_q8_gate_up_silu_case(&mut g, 4, 256, 2048);
    g.finish();
}
