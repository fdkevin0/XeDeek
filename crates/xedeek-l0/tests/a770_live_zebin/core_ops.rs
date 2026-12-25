use half::f16;
use xedeek_l0::{
    ComputeSink, DeviceArena, GroupCount, GroupSize, HotKernel, KernelCatalog, KernelUnit,
    L0Context, L0Runtime, LaunchArgs, MiscKernels, Module, PinnedHostPool, Q8GateUpSiluParams,
    W4a16Kernels, W4a16LinearSplitArgs,
};

use crate::harness::{
    assert_parity, f16_bytes_to_f32_vec, f16_vec, f32_vec, kernels_dir, largs,
    load_norms_rope_bundle, max_abs_err_f32, quantize_pack_q8_g128, quantize_pack_w4a16_g128,
    ref_q8_g128_linear, ref_w4a16_linear, silu, slice_to_bytes, GpuTestCtx,
};
use crate::refs::rmsnorm_f16_to_f32;

#[test]
#[ignore = "requires kernels/xedeek_acm_g10.zebin_pack or compiled .o artifacts"]
fn extracts_all_kernel_units_and_ze_info() {
    let pack = crate::common::read_pack(&kernels_dir());
    eprintln!(
        "Loaded {} EM_INTELGT .zebin blobs ({} kernels) across {} units",
        pack.total_blob_count(),
        pack.total_kernel_count(),
        pack.unit_count(),
    );
    let nonempty: Vec<_> = pack
        .iter_bundles()
        .filter(|(_, bundle)| bundle.kernel_count() > 0)
        .map(|(unit, _)| unit)
        .collect();
    assert_eq!(nonempty, KernelUnit::ALL);
}

#[test]
#[ignore = "requires live Intel Arc GPU and NormsRope kernels"]
fn live_a770_esimd_residual_add_f16_zero_sycl() {
    let mut g = GpuTestCtx::new();
    assert_eq!(g.ctx.device_info().vendor_id, 0x8086, "expected Intel GPU");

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

    let module = Module::from_native_zebin(&g.ctx, &blob.bytes).expect("zeModuleCreate native");
    let kernel = module.kernel(&kinfo.name).expect("zeKernelCreate");

    const N: usize = 4096;
    const CHUNKS: u64 = (N / 128) as u64;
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

    let (d_a, d_b, d_out) = (g.upload(&a_vals), g.upload(&b_vals), g.alloc_zeroed(N * 2));
    let args = largs![u64: CHUNKS, buf: g.buf(d_a), buf: g.buf(d_b), buf: g.buf(d_out)];
    g.launch(&kernel, (8, 1), ((CHUNKS as u32).div_ceil(8), 1), &args);
    g.sync();

    let got: Vec<f16> = g.download(d_out, N);
    assert_eq!(
        got.iter()
            .zip(&expected)
            .filter(|(a, b)| a.to_bits() != b.to_bits())
            .count(),
        0
    );
    g.finish();
}

#[test]
#[ignore = "requires live Intel Arc GPU and kernels/xedeek_acm_g10.zebin_pack"]
fn live_a770_esimd_rmsnorm_2d_slm_zero_sycl() {
    let mut g = GpuTestCtx::new();
    let bundle = load_norms_rope_bundle();
    let (blob, kinfo) = bundle
        .find_kernel("launch_rmsnorm_fastILi16ELi1EE")
        .expect("rmsnorm_fast<16,1>");
    assert_eq!(
        (
            kinfo.execution_env.simd_size,
            kinfo.execution_env.slm_size,
            kinfo.explicit_args().len()
        ),
        (1, 1024, 7)
    );

    let module = Module::from_native_zebin(&g.ctx, &blob.bytes).expect("zeModuleCreate native");
    let kernel = module.kernel(&kinfo.name).expect("zeKernelCreate");

    const M: usize = 4;
    const HIDDEN: usize = 1024;
    const EPS: f32 = 1e-6;
    let x_vals: Vec<f16> = (0..M * HIDDEN)
        .map(|i| f16::from_f32(((i as f32) * 0.0173 - 5.0).sin() * 2.0))
        .collect();
    let w_vals: Vec<f32> = (0..HIDDEN)
        .map(|i| 0.5 + ((i as f32) * 0.031).cos() * 0.5)
        .collect();
    let expected: Vec<f32> = (0..M)
        .flat_map(|r| rmsnorm_f16_to_f32(&x_vals[r * HIDDEN..(r + 1) * HIDDEN], &w_vals, EPS))
        .map(|v| f16::from_f32(v).to_f32())
        .collect();

    let (d_x, d_w, d_out) = (
        g.upload(&x_vals),
        g.upload(&w_vals),
        g.alloc(M * HIDDEN * 2),
    );
    let args = largs![
        buf: g.buf(d_x), i32: HIDDEN as i32, buf: g.buf(d_out), i32: (HIDDEN / 64) as i32,
        buf: g.buf(d_w), f32: 1.0 / (HIDDEN as f32), f32: EPS,
    ];
    g.launch(&kernel, (16, 1), (1, M as u32), &args);
    g.sync_assert_f16("rmsnorm_fast<16,1>", d_out, &expected, 2e-3, 0.99999);
    g.finish();
}

#[test]
#[ignore = "requires live Intel Arc A770 and a complete pack or compiled object directory"]
fn live_a770_catalog_loads_all_available_units() {
    let ctx = L0Context::new().expect("L0Context::new");
    let catalog = KernelCatalog::load_from_dir(&ctx, kernels_dir()).expect("KernelCatalog");
    let missing: Vec<_> = KernelUnit::ALL
        .into_iter()
        .filter(|&unit| !catalog.has_unit(unit))
        .collect();
    assert!(
        missing.is_empty(),
        "units missing from catalog: {missing:?}"
    );
}

#[test]
#[ignore = "requires live Intel Arc A770 and compiled kernel objects"]
fn live_a770_device_arena_pinned_pool_recorded_graph_and_schema_guard() {
    let ctx = L0Context::new().expect("L0Context::new");
    let catalog = KernelCatalog::load_from_dir(&ctx, kernels_dir()).expect("KernelCatalog");
    const N: usize = 1024;
    const BYTES: usize = N * 2;
    let mut arena = DeviceArena::for_device(&ctx);
    let [a_al, b_al, c_al] = [0; 3].map(|_| arena.reserve(BYTES).expect("reserve"));
    arena.materialize(&ctx).expect("materialize");
    assert!(arena.slab(0).expect("slab0").is_resident());

    let mut pool = PinnedHostPool::with_default_alignment(&ctx, 2, 4096).expect("PinnedHostPool");
    let (a_vals, b_vals) = (f16_vec(N, 0, 1.5), f16_vec(N, 5000, 1.0));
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
        let (slab, copy) = (arena.slab_mut(0).unwrap(), rt.copy().expect("copy"));
        copy.copy_h2d_at(slab, a_al.offset, &left[0], 0, BYTES, None, &[])
            .unwrap();
        copy.copy_h2d_at(slab, b_al.offset, &right[0], 0, BYTES, None, &[])
            .unwrap();
        copy.fill_zero_at(slab, c_al.offset, BYTES, None, &[])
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
        let mut scope = arena.disjoint_scope();
        let a_ref = scope.ref_alloc::<u16>(a_al, 0, N).unwrap();
        let b_ref = scope.ref_alloc::<u16>(b_al, 0, N).unwrap();
        let c_mut = scope.mut_alloc::<u16>(c_al, 0, N).unwrap();
        MiscKernels::new(&catalog)
            .residual_add_f16(
                rt.compute().unwrap(),
                a_ref,
                b_ref,
                c_mut,
                1,
                N as i32,
                None,
                &[],
            )
            .expect("launch residual_add");
    }
    rt.compute().unwrap().synchronize().unwrap();
    rt.copy()
        .unwrap()
        .copy_d2d_arena(&mut arena, b_al, 0, c_al, 0, BYTES, None, &[])
        .unwrap();
    // Same-slab overlapping D2D copy must be rejected before touching Level Zero.
    assert!(rt
        .copy()
        .unwrap()
        .copy_d2d_arena(&mut arena, b_al, 0, b_al, 0, BYTES, None, &[])
        .is_err());
    // Synthetic views must be rejected on a live Level Zero command list.
    let synth = xedeek_l0::SyntheticDeviceRegion::new(0x1000_0000, BYTES).unwrap();
    let synth_ref = synth.as_typed_ref::<u16>().unwrap();
    let mut synth_out = xedeek_l0::SyntheticDeviceRegion::new(0x2000_0000, BYTES).unwrap();
    let synth_mut = synth_out.as_typed_mut::<u16>().unwrap();
    assert!(MiscKernels::new(&catalog)
        .residual_add_f16(
            rt.compute().unwrap(),
            synth_ref,
            synth_ref,
            synth_mut,
            1,
            N as i32,
            None,
            &[],
        )
        .is_err());
    rt.copy().unwrap().synchronize().unwrap();

    let host_slot = pool.slot_mut(0).unwrap();
    rt.copy()
        .unwrap()
        .copy_d2h_at(
            host_slot,
            0,
            arena.slab(b_al.slab_idx).unwrap(),
            b_al.offset,
            BYTES,
            None,
            &[],
        )
        .unwrap();
    rt.copy().unwrap().synchronize().unwrap();

    let got = f16_bytes_to_f32_vec(&host_slot.as_bytes()[..BYTES]);
    let exp: Vec<f32> = a_vals
        .iter()
        .zip(&b_vals)
        .map(|(a, b)| f16::from_f32(a.to_f32() + b.to_f32()).to_f32())
        .collect();
    assert_eq!(max_abs_err_f32(&got, &exp), 0.0);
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
    let (qw, sc) = quantize_pack_w4a16_g128(&f32_vec(N * K, 0, 0.25, 0.0), N, K);
    let x_f16 = f16_vec(M_MAX * K, 77, 0.8);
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
                &W4a16LinearSplitArgs {
                    x: d_x.addr,
                    qweight: d_qw.addr,
                    scales: d_sc.addr,
                    y0: d_y0.addr,
                    n0: N0 as i32,
                    y1: d_y1.addr,
                    n1: N1 as i32,
                    y2: d_y2.addr,
                    n2: N2 as i32,
                    m: m as i32,
                    k: K as i32,
                },
                None,
                &[],
            )
            .unwrap();
        g.sync();
        let (got0, got1, got2) = (
            g.download_f16(d_y0, m * N0),
            g.download_f16(d_y1, m * N1),
            g.download_f16(d_y2, m * N2),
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

    g.launch_w4a16_linear(d_x, d_qw, d_sc, d_y, M_MAX, N, K);
    let exp_pf = ref_w4a16_linear(&x_f16, &qw, &sc, M_MAX, N, K, None);
    g.sync_assert_f16("w4a16_linear prefill_slm", d_y, &exp_pf, 0.05, 0.99999);
    g.finish();
}

fn check_q8_linear(
    g: &mut GpuTestCtx,
    m: usize,
    n: usize,
    k: usize,
    bias_res: Option<bool>,
    tol: f32,
) {
    let x = f16_vec(m * k, 17, 0.7);
    let (qw, sc) = quantize_pack_q8_g128(&f32_vec(n * k, 31, 0.05, 0.0), n, k);
    let d_x = g.upload(&x);
    let d_qw = g.upload(&qw);
    let d_sc = g.upload(&sc);
    let (bias, res_init) = (f16_vec(n, 101, 0.5), f16_vec(m * n, 211, 0.5));
    let (d_out, exp) = match bias_res {
        None => {
            let d_out = g.alloc(m * n * 2);
            g.launch_q8_linear(d_x, d_qw, d_sc, d_out, None, false, m, n, k);
            (d_out, ref_q8_g128_linear(&x, &qw, &sc, m, n, k, None, None))
        }
        Some(with_br) => {
            let d_bias = g.upload(&bias);
            let d_out = g.upload(&res_init);
            g.launch_q8_linear(
                d_x,
                d_qw,
                d_sc,
                d_out,
                with_br.then_some(d_bias),
                with_br,
                m,
                n,
                k,
            );
            (
                d_out,
                ref_q8_g128_linear(
                    &x,
                    &qw,
                    &sc,
                    m,
                    n,
                    k,
                    with_br.then_some(&bias),
                    with_br.then_some(&res_init),
                ),
            )
        }
    };
    g.sync_assert_f16(
        &format!("q8_g128 M={m} N={n} K={k} br={bias_res:?}"),
        d_out,
        &exp,
        tol,
        0.99999,
    );
}

#[test]
#[ignore = "requires live Intel Arc A770 and compiled kernel objects"]
fn live_a770_q8_g128_linear_f16() {
    let mut g = GpuTestCtx::new();
    for (n, k, m) in [
        (256, 8192, 1),
        (8192, 256, 2),
        (256, 2048, 2),
        (256, 2048, 4),
    ] {
        check_q8_linear(&mut g, m, n, k, None, 0.02);
    }
    g.finish();
}

#[test]
#[ignore = "requires live Intel Arc A770 GPU"]
fn live_a770_q8_g128_dpas_prefill_parity() {
    let mut g = GpuTestCtx::new();
    for (m, n, k, br, tol) in [
        (16, 272, 256, false, 5e-3),
        (32, 272, 512, true, 1e-2),
        (64, 512, 384, false, 1e-2),
        (133, 272, 256, true, 1e-2),
        (256, 512, 256, true, 1e-2),
        (1, 256, 512, true, 5e-3),
        (4, 256, 512, true, 5e-3),
    ] {
        check_q8_linear(&mut g, m, n, k, Some(br), tol);
    }
    g.finish();
}

#[test]
#[ignore = "requires live Intel Arc A770 GPU"]
fn live_a770_q8_g128_gate_up_silu_parity() {
    let mut g = GpuTestCtx::new();
    for (m, n, k) in [(1usize, 1536usize, 2048usize), (4, 256, 2048)] {
        let x = f16_vec(m * k, 17, 0.7);
        let (g_qw, g_sc) = quantize_pack_q8_g128(&f32_vec(n * k, 31, 0.04, 0.0), n, k);
        let (u_qw, u_sc) = quantize_pack_q8_g128(&f32_vec(n * k, 73, 0.04, 0.0), n, k);
        let d_x = g.upload(&x);
        let (d_gqw, d_gsc) = (g.upload(&g_qw), g.upload(&g_sc));
        let (d_uqw, d_usc, d_out) = (g.upload(&u_qw), g.upload(&u_sc), g.alloc(m * n * 2));
        W4a16Kernels::new(&g.catalog)
            .q8_g128_gate_up_silu_f16(
                g.rt.compute().unwrap(),
                &Q8GateUpSiluParams {
                    x: d_x.addr,
                    gate_qw: d_gqw.addr,
                    gate_sc: d_gsc.addr,
                    up_qw: d_uqw.addr,
                    up_sc: d_usc.addr,
                    out: d_out.addr,
                    m: m as i32,
                    inter_features: n as i32,
                    in_features: k as i32,
                    ..Default::default()
                },
                None,
                &[],
            )
            .unwrap();
        let g_ref = ref_q8_g128_linear(&x, &g_qw, &g_sc, m, n, k, None, None);
        let u_ref = ref_q8_g128_linear(&x, &u_qw, &u_sc, m, n, k, None, None);
        let exp: Vec<f32> = g_ref
            .iter()
            .zip(&u_ref)
            .map(|(&gv, &uv)| f16::from_f32(silu(gv) * uv).to_f32())
            .collect();
        g.sync_assert_f16(&format!("q8_gate_up_silu M={m}"), d_out, &exp, 1e-2, 0.9999);
    }
    g.finish();
}

#[test]
#[ignore = "requires an A770 and the FP16 dense kernel pack"]
fn dense_f16_epilogues_live() {
    use xedeek_l0::{F16Epilogue, F16LinearArgs};

    let mut g = GpuTestCtx::new();
    let mut x = [f16::ONE; 9 * 128];
    x[8 * 128..].fill(f16::NEG_ONE);
    let mut w = [f16::from_f32(1.0 / 128.0); 32 * 128];
    w[127] = f16::from_f32(1.0 / 128.0 + 1.0 / 4096.0);
    w[16 * 128..].fill(f16::from_f32(2.0 / 128.0));
    let residual = g.upload(&[f16::ONE; 9 * 16]);
    let logits = g.alloc(16 * 4);
    let gate = g.alloc(9 * 16 * 2);
    let args = F16LinearArgs {
        x: g.upload(&x).addr,
        weight: g.upload(&w).addr,
        m: 9,
        n: 16,
        k: 128,
        out: residual.addr,
        epilogue: F16Epilogue::Linear {
            residual: Some(residual.addr),
        },
    };
    let kernel = W4a16Kernels::new(&g.catalog);
    let list = g.rt.compute().unwrap();
    kernel.f16_linear(list, &args, None, &[]).unwrap();
    kernel
        .f16_linear(
            list,
            &F16LinearArgs {
                out: gate.addr,
                epilogue: F16Epilogue::GateUpSilu,
                ..args
            },
            None,
            &[],
        )
        .unwrap();
    kernel
        .f16_linear(
            list,
            &F16LinearArgs {
                m: 1,
                out: logits.addr,
                epilogue: F16Epilogue::Logits,
                ..args
            },
            None,
            &[],
        )
        .unwrap();
    g.sync();
    let sum = g.download_f16(residual, 9 * 16);
    assert_eq!(sum[0], 2.0);
    assert_eq!(sum[143], 0.0);
    let swiglu = g.download_f16(gate, 9 * 16);
    assert!((swiglu[15] - 1.462_117_2).abs() < 0.001);
    assert!((swiglu[143] - 0.537_882_86).abs() < 0.001);
    let head = g.download::<f32>(logits, 16);
    assert_eq!(head[0], 1.0 + 1.0 / 4096.0);
    assert_eq!(head[15], 1.0);
    g.finish();
}

fn ref_neox_rope_head128(
    head_f16: &[f16],
    norm_w: Option<&[f32]>,
    cos_64: &[f32],
    sin_64: &[f32],
    eps: f32,
) -> Vec<f32> {
    let mut v: Vec<f32> = match norm_w {
        Some(w) => rmsnorm_f16_to_f32(head_f16, w, eps),
        None => head_f16.iter().map(|h| h.to_f32()).collect(),
    };
    let (v0, v1) = v.split_at_mut(64);
    for d in 0..64 {
        let (x0, x1, c, s) = (v0[d], v1[d], cos_64[d], sin_64[d]);
        v0[d] = x0 * c - x1 * s;
        v1[d] = x1 * c + x0 * s;
    }
    v
}

fn dequant_kv_q8_slot128(pages_i8: &[i8], scales_f16: &[f16], slot_off: usize) -> Vec<f32> {
    let sc = scales_f16[slot_off].to_f32();
    pages_i8[slot_off * 128..(slot_off + 1) * 128]
        .iter()
        .map(|&q| f32::from(q) * sc)
        .collect()
}

fn dequant_kv_q4_slot128(pages_u8: &[u8], scales_f16: &[f16], slot_off: usize) -> Vec<f32> {
    let sz: Vec<f32> = scales_f16[slot_off * 8..(slot_off + 1) * 8]
        .iter()
        .map(|h| h.to_f32())
        .collect();
    let packed = &pages_u8[slot_off * 64..(slot_off + 1) * 64];
    let mut out = vec![0.0f32; 128];
    for i in 0..32 {
        let b02 = packed[i];
        let b13 = packed[32 + i];
        out[i] = f32::from(b02 & 0x0F) * sz[0] + sz[4];
        out[32 + i] = f32::from(b13 & 0x0F) * sz[1] + sz[5];
        out[64 + i] = f32::from((b02 >> 4) & 0x0F) * sz[2] + sz[6];
        out[96 + i] = f32::from((b13 >> 4) & 0x0F) * sz[3] + sz[7];
    }
    out
}

fn check_fused_qknorm_rope_kvwrite_case(
    g: &mut GpuTestCtx,
    has_qk_norm: bool,
    is_q4: bool,
    use_dev_pos: bool,
) {
    const M: usize = 2;
    const N_HEADS: usize = 4;
    const N_KV_HEADS: usize = 2;
    const HD: usize = 128;
    const Q_DIM: usize = N_HEADS * HD;
    const KV_DIM: usize = N_KV_HEADS * HD;
    const QKV_DIM: usize = Q_DIM + 2 * KV_DIM;
    const NUM_PAGES: usize = 3;
    const POS_START: usize = 66; // logical page 1 (`66 / 64 == 1`), slots 2 and 3
    const EPS: f32 = 1e-6;

    let qkv = f16_vec(M * QKV_DIM, 23 + usize::from(has_qk_norm) * 7, 1.3);
    let q_norm = f32_vec(HD, 101, 0.35, 0.85);
    let k_norm = f32_vec(HD, 211, 0.35, 0.90);
    let max_pos = POS_START + M + 2;
    let rope_cos: Vec<f32> = (0..(max_pos * 64))
        .map(|i| ((i as f32) * 0.017).cos())
        .collect();
    let rope_sin: Vec<f32> = (0..(max_pos * 64))
        .map(|i| ((i as f32) * 0.017).sin())
        .collect();
    let page_table = [2i32, 1i32]; // logical page 1 -> physical page 1

    let total_slots = NUM_PAGES * N_KV_HEADS * 64;
    let page_data_bytes = total_slots * if is_q4 { 64 } else { 128 };
    let page_scale_bytes = total_slots * if is_q4 { 16 } else { 2 };

    let d_qkv = g.upload(&qkv);
    let d_q_norm = g.upload(&q_norm);
    let d_k_norm = g.upload(&k_norm);
    let d_cos = g.upload(&rope_cos);
    let d_sin = g.upload(&rope_sin);
    let d_q_out = g.alloc_zeroed(M * Q_DIM * 2);
    let d_k_pages = g.alloc_zeroed(page_data_bytes);
    let d_k_scales = g.alloc_zeroed(page_scale_bytes);
    let d_v_pages = g.alloc_zeroed(page_data_bytes);
    let d_v_scales = g.alloc_zeroed(page_scale_bytes);
    let d_pt = g.upload(&page_table);
    let d_pos = g.upload(&[POS_START as i32]);

    let total_heads = (N_HEADS + 2 * N_KV_HEADS) as i32;
    let pos_imm = if use_dev_pos { 0 } else { POS_START as i32 };
    let pos_dev = use_dev_pos.then_some(d_pos.addr);
    let params = xedeek_l0::FusedQknormRopeKvwriteParams {
        qkv: d_qkv.addr,
        q_norm: if has_qk_norm { d_q_norm.addr } else { 0 },
        k_norm: if has_qk_norm { d_k_norm.addr } else { 0 },
        rope_cos: d_cos.addr,
        rope_sin: d_sin.addr,
        q_out: d_q_out.addr,
        page_table: d_pt.addr,
        k_pages: d_k_pages.addr,
        k_scales: d_k_scales.addr,
        v_pages: d_v_pages.addr,
        v_scales: d_v_scales.addr,
        pos_start_dev: pos_dev.unwrap_or(0),
        total_heads,
        pos_start_imm: pos_imm,
        qkv_dim: QKV_DIM as i32,
        n_heads: N_HEADS as i32,
        q_dim: Q_DIM as i32,
        n_kv_heads: N_KV_HEADS as i32,
        kv_dim: KV_DIM as i32,
        eps: if has_qk_norm { EPS } else { 0.0 },
    };
    let args = LaunchArgs::new().pod_bytes(&params.to_le_bytes());
    let kernel = g
        .catalog
        .hot_kernel(HotKernel::FusedQknormRopeKvwrite { has_qk_norm, is_q4 })
        .expect("FusedQknormRopeKvwrite");
    g.rt.compute()
        .unwrap()
        .exec_2d(
            kernel,
            (8, 1),
            (((total_heads + 7) / 8) as u32, M as u32),
            &args,
        )
        .unwrap();
    g.sync();

    // Crucial invariant: `page_table` must NEVER be overwritten by `k_scales`.
    assert_eq!(
        g.download::<i32>(d_pt, page_table.len()),
        page_table,
        "page_table corrupted (qknorm={has_qk_norm}, is_q4={is_q4})"
    );

    let mut q_exp = Vec::with_capacity(M * Q_DIM);
    for tok in 0..M {
        let pos = POS_START + tok;
        let row = &qkv[tok * QKV_DIM..(tok + 1) * QKV_DIM];
        let (c, s) = (
            &rope_cos[pos * 64..(pos + 1) * 64],
            &rope_sin[pos * 64..(pos + 1) * 64],
        );
        for h in 0..N_HEADS {
            let q_ref = ref_neox_rope_head128(
                &row[h * HD..(h + 1) * HD],
                has_qk_norm.then_some(q_norm.as_slice()),
                c,
                s,
                EPS,
            );
            q_exp.extend(q_ref.into_iter().map(|v| f16::from_f32(v).to_f32()));
        }
    }
    g.sync_assert_f16(
        &format!("fused_q_out qknorm={has_qk_norm} q4={is_q4}"),
        d_q_out,
        &q_exp,
        3e-3,
        0.99999,
    );

    let k_sc_dl = g.download::<f16>(d_k_scales, page_scale_bytes / 2);
    let v_sc_dl = g.download::<f16>(d_v_scales, page_scale_bytes / 2);
    let k_pg_u8 = g.download_bytes(d_k_pages, page_data_bytes);
    let v_pg_u8 = g.download_bytes(d_v_pages, page_data_bytes);
    let k_pg_i8: Vec<i8> = k_pg_u8.iter().map(|&b| b as i8).collect();
    let v_pg_i8: Vec<i8> = v_pg_u8.iter().map(|&b| b as i8).collect();

    // Physical page 0 must remain completely untouched.
    let page0_bytes = (N_KV_HEADS * 64) * if is_q4 { 64 } else { 128 };
    assert!(k_pg_u8[..page0_bytes].iter().all(|&b| b == 0));
    assert!(v_pg_u8[..page0_bytes].iter().all(|&b| b == 0));

    let (tol, min_cos) = if is_q4 { (0.22, 0.996) } else { (0.03, 0.9999) };
    for tok in 0..M {
        let pos = POS_START + tok;
        let slot = pos % 64;
        let row = &qkv[tok * QKV_DIM..(tok + 1) * QKV_DIM];
        let (c, s) = (
            &rope_cos[pos * 64..(pos + 1) * 64],
            &rope_sin[pos * 64..(pos + 1) * 64],
        );
        for kvh in 0..N_KV_HEADS {
            let slot_off = (N_KV_HEADS + kvh) * 64 + slot; // physical page 1
            let k_ref = ref_neox_rope_head128(
                &row[Q_DIM + kvh * HD..Q_DIM + (kvh + 1) * HD],
                has_qk_norm.then_some(k_norm.as_slice()),
                c,
                s,
                EPS,
            );
            let v_ref: Vec<f32> = row[Q_DIM + KV_DIM + kvh * HD..Q_DIM + KV_DIM + (kvh + 1) * HD]
                .iter()
                .map(|h| h.to_f32())
                .collect();
            let (k_got, v_got) = if is_q4 {
                (
                    dequant_kv_q4_slot128(&k_pg_u8, &k_sc_dl, slot_off),
                    dequant_kv_q4_slot128(&v_pg_u8, &v_sc_dl, slot_off),
                )
            } else {
                (
                    dequant_kv_q8_slot128(&k_pg_i8, &k_sc_dl, slot_off),
                    dequant_kv_q8_slot128(&v_pg_i8, &v_sc_dl, slot_off),
                )
            };
            assert_parity(
                &format!("fused_k_kv qknorm={has_qk_norm} q4={is_q4} tok={tok} kvh={kvh}"),
                &k_got,
                &k_ref,
                tol,
                min_cos,
            );
            assert_parity(
                &format!("fused_v_kv qknorm={has_qk_norm} q4={is_q4} tok={tok} kvh={kvh}"),
                &v_got,
                &v_ref,
                tol,
                min_cos,
            );
        }
    }
}

#[test]
#[ignore = "requires live Intel Arc A770 GPU"]
fn live_a770_fused_qknorm_rope_kvwrite_all_4_variants_preserve_page_table() {
    let mut g = GpuTestCtx::new();
    check_fused_qknorm_rope_kvwrite_case(&mut g, false, false, false);
    check_fused_qknorm_rope_kvwrite_case(&mut g, true, false, true);
    check_fused_qknorm_rope_kvwrite_case(&mut g, false, true, true);
    check_fused_qknorm_rope_kvwrite_case(&mut g, true, true, false);
    g.finish();
}

#[test]
#[ignore = "requires live Intel Arc A770 GPU"]
fn live_a770_async_lifetime_guard_rejects_unsynced_reset_and_free_checked() {
    let ctx = L0Context::new().expect("L0Context::new");
    let mut rt = L0Runtime::new(ctx.clone());

    // 1. DeviceArena::reset rejects unsynced fill_zero_at without rotating arena_id, succeeds after sync.
    let mut arena = DeviceArena::for_device(&ctx);
    let alloc = arena.reserve(4096).unwrap();
    arena.materialize(&ctx).unwrap();
    let orig_id = arena.arena_id();
    rt.compute()
        .unwrap()
        .fill_zero_at(arena.slab_mut(0).unwrap(), alloc.offset, 4096, None, &[])
        .unwrap();
    assert!(arena.has_unsynced_gpu_work());
    assert!(arena.reset().is_err());
    assert_eq!(arena.arena_id(), orig_id);
    assert!(arena.is_materialized());
    rt.compute().unwrap().synchronize().unwrap();
    assert!(!arena.has_unsynced_gpu_work());
    arena.reset().unwrap();
    assert_ne!(arena.arena_id(), orig_id);

    // 2. DeviceBuffer::free_checked + PinnedHostBuffer::free_checked reject while copy_h2d is in flight
    //    and succeed after ev.wait() (without calling list.synchronize()).
    let pool = rt.create_event_pool(2).unwrap();
    let ev = pool.create_event().unwrap();
    let mut dev_buf = rt.alloc_device_aligned(4096).unwrap();
    let mut host_buf = rt.alloc_pinned_aligned(4096).unwrap();
    host_buf.as_bytes_mut().fill(0x5A);
    rt.copy()
        .unwrap()
        .copy_h2d(&mut dev_buf, &host_buf, 4096, Some(&ev), &[])
        .unwrap();
    assert!(dev_buf.has_unsynced_gpu_work());
    assert!(host_buf.has_unsynced_gpu_work());
    let (dev_buf, _) = dev_buf.free_checked().unwrap_err();
    let (host_buf, _) = host_buf.free_checked().unwrap_err();
    ev.wait().unwrap();
    assert!(!dev_buf.has_unsynced_gpu_work());
    assert!(!host_buf.has_unsynced_gpu_work());
    dev_buf.free_checked().unwrap();
    host_buf.free_checked().unwrap();

    // 3. Cross-queue / post-submit epoch isolation: buffer allocated after an unsynced compute submit
    //    can be checked-freed immediately even while compute still has in-flight work.
    let mut work_buf = rt.alloc_device_aligned(4096).unwrap();
    rt.compute()
        .unwrap()
        .fill_zero(&mut work_buf, None, &[])
        .unwrap();
    let fresh_buf = rt.alloc_device_aligned(4096).unwrap();
    assert!(rt.compute().unwrap().has_in_flight_work());
    assert!(!fresh_buf.has_unsynced_gpu_work());
    fresh_buf.free_checked().unwrap();
    rt.compute().unwrap().synchronize().unwrap();
    work_buf.free_checked().unwrap();

    // 4. Intentional unsynced drop increments unsynced_buffer_drops without touching GPU memory in flight.
    let drop_buf = rt.alloc_device_aligned(4096).unwrap();
    let mut other_buf = rt.alloc_device_aligned(4096).unwrap();
    let before = rt.counters().unsynced_buffer_drops;
    rt.compute()
        .unwrap()
        .fill_zero(&mut other_buf, None, &[])
        .unwrap();
    drop(drop_buf);
    assert_eq!(ctx.unsynced_buffer_drops(), before + 1);
    assert_eq!(rt.counters().unsynced_buffer_drops, before + 1);
    rt.compute().unwrap().synchronize().unwrap();
    other_buf.free_checked().unwrap();
    rt.enter_idle().unwrap();
}
