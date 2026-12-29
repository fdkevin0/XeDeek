use half::f16;
use xedeek_gpu::{
    AttnKernels, ComputeSink, DeviceArena, F16Epilogue, F16LinearArgs,
    FusedQknormRopeKvwriteParams, GqaFlashDecodeParams, GqaXmxPrefill128Params, GroupCount,
    GroupSize, HotKernel, KernelCatalog, KernelUnit, KvQuantMode, L0Context, L0Runtime, LaunchArgs,
    MiscKernels, Module, PinnedHostPool, Q8GateUpSiluParams, SyntheticDeviceRegion, W4a16Kernels,
    W4a16LinearSplitArgs, ZebinBundle,
};

use crate::harness::{
    assert_parity, f16_bytes_to_f32_vec, f16_vec, f32_vec, kernels_dir, largs, max_abs_err_f32,
    pod, quantize_pack_q8_g128, quantize_pack_w4a16_g128, ref_q8_g128_linear, ref_w4a16_linear,
    silu, slice_to_bytes, GpuTestCtx,
};
use crate::refs::{rmsnorm_f16_to_f32, softmax_attn_f16};

fn load_norms_rope_bundle() -> ZebinBundle {
    crate::common::read_pack(&kernels_dir())
        .bundle_for(KernelUnit::NormsRope)
        .expect("NormsRope")
        .clone()
}

#[test]
#[ignore = "requires kernels/xedeek_acm_g10.zebin_pack or compiled .o artifacts"]
fn extracts_all_kernel_units_and_ze_info() {
    let pack = crate::common::read_pack(&kernels_dir());
    let nonempty: Vec<_> = pack
        .iter_bundles()
        .filter(|(_, b)| b.kernel_count() > 0)
        .map(|(u, _)| u)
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
        .expect("ESIMD launch_residual_add_f16 kernel");
    let explicit = kinfo.explicit_args();
    assert_eq!(
        (
            explicit.len(),
            explicit[0].arg_type.as_str(),
            explicit[0].size
        ),
        (4, "arg_byvalue", 8)
    );
    assert!(explicit[1..4].iter().all(|a| a.arg_type == "arg_bypointer"));

    let kernel = Module::from_native_zebin(&g.ctx, &blob.bytes)
        .unwrap()
        .kernel(&kinfo.name)
        .unwrap();
    const N: usize = 4096;
    const CHUNKS: u64 = (N / 128) as u64;
    let (a_vals, b_vals) = (f16_vec(N, 0, 4.0), f16_vec(N, 500, 2.5));
    let expected: Vec<u16> = a_vals
        .iter()
        .zip(&b_vals)
        .map(|(a, b)| f16::from_f32(a.to_f32() + b.to_f32()).to_bits())
        .collect();
    let (d_a, d_b, d_out) = (g.upload(&a_vals), g.upload(&b_vals), g.alloc_zeroed(N * 2));
    let args = largs![u64: CHUNKS, buf: g.buf(d_a), buf: g.buf(d_b), buf: g.buf(d_out)];
    g.launch(&kernel, (8, 1), ((CHUNKS as u32).div_ceil(8), 1), &args);
    g.sync();
    assert_eq!(g.download::<u16>(d_out, N), expected);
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
    let kernel = Module::from_native_zebin(&g.ctx, &blob.bytes)
        .unwrap()
        .kernel(&kinfo.name)
        .unwrap();

    const M: usize = 4;
    const HIDDEN: usize = 1024;
    const EPS: f32 = 1e-6;
    let (x_vals, w_vals) = (f16_vec(M * HIDDEN, 7, 2.0), f32_vec(HIDDEN, 19, 0.5, 0.5));
    let expected: Vec<f32> = (0..M)
        .flat_map(|r| rmsnorm_f16_to_f32(&x_vals[r * HIDDEN..(r + 1) * HIDDEN], &w_vals, EPS))
        .map(|v| f16::from_f32(v).to_f32())
        .collect();
    let (d_x, d_w, d_out) = (
        g.upload(&x_vals),
        g.upload(&w_vals),
        g.alloc(M * HIDDEN * 2),
    );
    let args = largs![buf: g.buf(d_x), i32: HIDDEN as i32, buf: g.buf(d_out), i32: (HIDDEN / 64) as i32, buf: g.buf(d_w), f32: 1.0 / (HIDDEN as f32), f32: EPS];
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
        .filter(|&u| !catalog.has_unit(u))
        .collect();
    assert!(
        missing.is_empty(),
        "units missing from catalog: {missing:?}"
    );
}

#[test]
#[ignore = "requires live Intel Arc A770 and compiled kernel objects"]
#[expect(
    clippy::too_many_lines,
    reason = "existing long integration test function"
)]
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
    let bad = LaunchArgs::new().scalar_i32(8).null_ptr();
    assert!(rt
        .compute()
        .unwrap()
        .launch(
            resid_k,
            GroupSize::d1(8),
            GroupCount::d1(1),
            &bad,
            None,
            &[]
        )
        .is_err());

    for _ in 0..2 {
        let mut sc = arena.disjoint_scope();
        let (ar, br, cm) = (
            sc.ref_alloc::<u16>(a_al, 0, N).unwrap(),
            sc.ref_alloc::<u16>(b_al, 0, N).unwrap(),
            sc.mut_alloc::<u16>(c_al, 0, N).unwrap(),
        );
        MiscKernels::new(&catalog)
            .residual_add_f16(rt.compute().unwrap(), ar, br, cm, 1, N as i32, None, &[])
            .unwrap();
    }
    rt.compute().unwrap().synchronize().unwrap();
    rt.copy()
        .unwrap()
        .copy_d2d_arena(&mut arena, b_al, 0, c_al, 0, BYTES, None, &[])
        .unwrap();
    // Same-slab overlapping D2D copy and synthetic views must be rejected before touching L0.
    assert!(rt
        .copy()
        .unwrap()
        .copy_d2d_arena(&mut arena, b_al, 0, b_al, 0, BYTES, None, &[])
        .is_err());
    let (s1, mut s2) = (
        SyntheticDeviceRegion::new(0x1000_0000, BYTES).unwrap(),
        SyntheticDeviceRegion::new(0x2000_0000, BYTES).unwrap(),
    );
    let (sr, sm) = (
        s1.as_typed_ref::<u16>().unwrap(),
        s2.as_typed_mut::<u16>().unwrap(),
    );
    assert!(MiscKernels::new(&catalog)
        .residual_add_f16(rt.compute().unwrap(), sr, sr, sm, 1, N as i32, None, &[])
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
    let (d_x, d_qw, d_sc, d_y) = (
        g.upload(&x_f16),
        g.upload(&qw),
        g.upload(&sc),
        g.alloc(M_MAX * N * 2),
    );
    let (d_y0, d_y1, d_y2) = (
        g.alloc(8 * N0 * 2),
        g.alloc(8 * N1 * 2),
        g.alloc(8 * N2 * 2),
    );
    for m in [1usize, 4] {
        let p = pod!(exact W4a16LinearSplitArgs;
            x = d_x.addr, qweight = d_qw.addr, scales = d_sc.addr, y0 = d_y0.addr, n0 = N0 as i32,
            y1 = d_y1.addr, n1 = N1 as i32, y2 = d_y2.addr, n2 = N2 as i32, m = m as i32, k = K as i32);
        W4a16Kernels::new(&g.catalog)
            .w4a16_linear_split(g.rt.compute().unwrap(), &p, None, &[])
            .unwrap();
        g.sync();
        let (g0, g1, g2) = (
            g.download_f16(d_y0, m * N0),
            g.download_f16(d_y1, m * N1),
            g.download_f16(d_y2, m * N2),
        );
        let combined: Vec<f32> = (0..m)
            .flat_map(|r| {
                g0[r * N0..(r + 1) * N0]
                    .iter()
                    .chain(&g1[r * N1..(r + 1) * N1])
                    .chain(&g2[r * N2..(r + 1) * N2])
                    .copied()
            })
            .collect();
        assert_parity(
            &format!("w4a16_linear_split M={m}"),
            &combined,
            &ref_w4a16_linear(&x_f16[..m * K], &qw, &sc, m, N, K, None),
            0.05,
            0.99999,
        );
    }
    g.launch_w4a16_linear(d_x, d_qw, d_sc, d_y, M_MAX, N, K);
    g.sync_assert_f16(
        "w4a16_linear prefill_slm",
        d_y,
        &ref_w4a16_linear(&x_f16, &qw, &sc, M_MAX, N, K, None),
        0.05,
        0.99999,
    );
    g.finish();
}

fn check_q8_linear(g: &mut GpuTestCtx, m: usize, n: usize, k: usize, with_br: bool, tol: f32) {
    let x = f16_vec(m * k, 17, 0.7);
    let (qw, sc) = quantize_pack_q8_g128(&f32_vec(n * k, 31, 0.05, 0.0), n, k);
    let (d_x, d_qw, d_sc) = (g.upload(&x), g.upload(&qw), g.upload(&sc));
    let (bias, res_init) = (f16_vec(n, 101, 0.5), f16_vec(m * n, 211, 0.5));
    let d_bias = with_br.then(|| g.upload(&bias));
    let d_out = if with_br {
        g.upload(&res_init)
    } else {
        g.alloc(m * n * 2)
    };
    g.launch_q8_linear(d_x, d_qw, d_sc, d_out, d_bias, with_br, m, n, k);
    let exp = ref_q8_g128_linear(
        &x,
        &qw,
        &sc,
        m,
        n,
        k,
        with_br.then_some(&bias),
        with_br.then_some(&res_init),
    );
    g.sync_assert_f16(
        &format!("q8_g128 M={m} N={n} K={k} br={with_br}"),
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
        check_q8_linear(&mut g, m, n, k, false, 0.02);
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
        check_q8_linear(&mut g, m, n, k, br, tol);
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
        let d_out = g.alloc(m * n * 2);
        let p = pod!(Q8GateUpSiluParams;
            x = g.up(&x), gate_qw = g.up(&g_qw), gate_sc = g.up(&g_sc), up_qw = g.up(&u_qw),
            up_sc = g.up(&u_sc), out = d_out.addr, m = m as i32, inter_features = n as i32, in_features = k as i32);
        W4a16Kernels::new(&g.catalog)
            .q8_g128_gate_up_silu_f16(g.rt.compute().unwrap(), &p, None, &[])
            .unwrap();
        let exp: Vec<f32> = ref_q8_g128_linear(&x, &g_qw, &g_sc, m, n, k, None, None)
            .into_iter()
            .zip(ref_q8_g128_linear(&x, &u_qw, &u_sc, m, n, k, None, None))
            .map(|(gv, uv)| f16::from_f32(silu(gv) * uv).to_f32())
            .collect();
        g.sync_assert_f16(&format!("q8_gate_up_silu M={m}"), d_out, &exp, 1e-2, 0.9999);
    }
    g.finish();
}

#[test]
#[ignore = "requires an A770 and the FP16 dense kernel pack"]
fn dense_f16_epilogues_live() {
    let mut g = GpuTestCtx::new();
    let mut x = [f16::ONE; 9 * 128];
    x[8 * 128..].fill(f16::NEG_ONE);
    let mut w = [f16::from_f32(1.0 / 128.0); 32 * 128];
    w[127] = f16::from_f32(1.0 / 128.0 + 1.0 / 4096.0);
    w[16 * 128..].fill(f16::from_f32(2.0 / 128.0));
    let (residual, logits, gate) = (
        g.upload(&[f16::ONE; 9 * 16]),
        g.alloc(16 * 4),
        g.alloc(9 * 16 * 2),
    );
    let args = pod!(exact F16LinearArgs;
        x = g.up(&x), weight = g.up(&w), m = 9, n = 16, k = 128, out = residual.addr,
        epilogue = F16Epilogue::Linear { residual: Some(residual.addr) });
    {
        let (k, list) = (W4a16Kernels::new(&g.catalog), g.rt.compute().unwrap());
        k.f16_linear(list, &args, None, &[]).unwrap();
        k.f16_linear(
            list,
            &pod!(F16LinearArgs; ..args; out = gate.addr, epilogue = F16Epilogue::GateUpSilu),
            None,
            &[],
        )
        .unwrap();
        k.f16_linear(
            list,
            &pod!(F16LinearArgs; ..args; m = 1, out = logits.addr, epilogue = F16Epilogue::Logits),
            None,
            &[],
        )
        .unwrap();
    }
    g.sync();
    let (sum, swiglu, head) = (
        g.download_f16(residual, 9 * 16),
        g.download_f16(gate, 9 * 16),
        g.download::<f32>(logits, 16),
    );
    assert_eq!(
        (sum[0], sum[143], head[0], head[15]),
        (2.0, 0.0, 1.0 + 1.0 / 4096.0, 1.0)
    );
    assert!((swiglu[15] - 1.462_117_2).abs() < 0.001 && (swiglu[143] - 0.537_882_86).abs() < 0.001);
    g.finish();
}

fn ref_neox_rope_head128(
    head_f16: &[f16],
    norm_w: Option<&[f32]>,
    cos: &[f32],
    sin: &[f32],
    eps: f32,
) -> Vec<f32> {
    let mut v: Vec<f32> = match norm_w {
        Some(w) => rmsnorm_f16_to_f32(head_f16, w, eps),
        None => head_f16.iter().map(|h| h.to_f32()).collect(),
    };
    let (v0, v1) = v.split_at_mut(64);
    for d in 0..64 {
        (v0[d], v1[d]) = (
            v0[d] * cos[d] - v1[d] * sin[d],
            v1[d] * cos[d] + v0[d] * sin[d],
        );
    }
    v
}

fn dequant_kv_slot128(
    pages_u8: &[u8],
    scales_f16: &[f16],
    slot_off: usize,
    is_q4: bool,
) -> Vec<f32> {
    if !is_q4 {
        let sc = scales_f16[slot_off].to_f32();
        return pages_u8[slot_off * 128..(slot_off + 1) * 128]
            .iter()
            .map(|&q| f32::from(q as i8) * sc)
            .collect();
    }
    let sz: Vec<f32> = scales_f16[slot_off * 8..(slot_off + 1) * 8]
        .iter()
        .map(|h| h.to_f32())
        .collect();
    let p = &pages_u8[slot_off * 64..(slot_off + 1) * 64];
    let mut out = vec![0.0f32; 128];
    for i in 0..32 {
        (out[i], out[32 + i]) = (
            f32::from(p[i] & 0x0F) * sz[0] + sz[4],
            f32::from(p[32 + i] & 0x0F) * sz[1] + sz[5],
        );
        (out[64 + i], out[96 + i]) = (
            f32::from((p[i] >> 4) & 0x0F) * sz[2] + sz[6],
            f32::from((p[32 + i] >> 4) & 0x0F) * sz[3] + sz[7],
        );
    }
    out
}

#[expect(
    clippy::too_many_lines,
    reason = "existing long integration test function"
)]
fn check_fused_qknorm_rope_kvwrite_case(
    g: &mut GpuTestCtx,
    has_qk_norm: bool,
    kv_quant: KvQuantMode,
    use_dev_pos: bool,
) {
    const M: usize = 2;
    const NH: usize = 4;
    const NKV: usize = 2;
    const HD: usize = 128;
    const Q_DIM: usize = NH * HD;
    const KV_DIM: usize = NKV * HD;
    const QKV_DIM: usize = Q_DIM + 2 * KV_DIM;
    const POS_START: usize = 66; // logical page 1 (`66 / 64 == 1`), slots 2 and 3
    const EPS: f32 = 1e-6;

    let (k_is_q4, v_is_q4) = (kv_quant.k_is_q4(), kv_quant.v_is_q4());
    let qkv = f16_vec(M * QKV_DIM, 23 + usize::from(has_qk_norm) * 7, 1.3);
    let (q_norm, k_norm) = (f32_vec(HD, 101, 0.35, 0.85), f32_vec(HD, 211, 0.35, 0.90));
    let max_pos = POS_START + M + 2;
    let rope_cos: Vec<f32> = (0..max_pos * 64)
        .map(|i| ((i as f32) * 0.017).cos())
        .collect();
    let rope_sin: Vec<f32> = (0..max_pos * 64)
        .map(|i| ((i as f32) * 0.017).sin())
        .collect();
    let page_table = [2i32, 1];
    let (k_pb, k_sb) = (
        3 * NKV * 64 * if k_is_q4 { 64 } else { 128 },
        3 * NKV * 64 * if k_is_q4 { 16 } else { 2 },
    );
    let (v_pb, v_sb) = (
        3 * NKV * 64 * if v_is_q4 { 64 } else { 128 },
        3 * NKV * 64 * if v_is_q4 { 16 } else { 2 },
    );

    let (d_qkv, d_qn, d_kn) = (g.up(&qkv), g.up(&q_norm), g.up(&k_norm));
    let (d_cos, d_sin, d_pos) = (g.up(&rope_cos), g.up(&rope_sin), g.up(&[POS_START as i32]));
    let (d_q_out, d_pt) = (g.alloc_zeroed(M * Q_DIM * 2), g.upload(&page_table));
    let (d_kp, d_vp, d_ks, d_vs) = (
        g.alloc_zeroed(k_pb),
        g.alloc_zeroed(v_pb),
        g.alloc_zeroed(k_sb),
        g.alloc_zeroed(v_sb),
    );
    let total_heads = (NH + 2 * NKV) as i32;
    let params = pod!(exact FusedQknormRopeKvwriteParams;
        qkv = d_qkv, q_norm = if has_qk_norm { d_qn } else { 0 }, k_norm = if has_qk_norm { d_kn } else { 0 },
        rope_cos = d_cos, rope_sin = d_sin, q_out = d_q_out.addr, page_table = d_pt.addr,
        k_pages = d_kp.addr, k_scales = d_ks.addr, v_pages = d_vp.addr, v_scales = d_vs.addr,
        pos_start_dev = if use_dev_pos { d_pos } else { 0 }, total_heads = total_heads,
        pos_start_imm = if use_dev_pos { 0 } else { POS_START as i32 }, qkv_dim = QKV_DIM as i32,
        n_heads = NH as i32, q_dim = Q_DIM as i32, n_kv_heads = NKV as i32, kv_dim = KV_DIM as i32,
        eps = if has_qk_norm { EPS } else { 0.0 });
    let kernel = g
        .catalog
        .hot_kernel(HotKernel::FusedQknormRopeKvwrite {
            has_qk_norm,
            kv_idx: kv_quant.index(),
        })
        .unwrap();
    let args = LaunchArgs::new().pod_bytes(&params.to_le_bytes());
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
        "page_table corrupted"
    );
    let qn = has_qk_norm.then_some(q_norm.as_slice());
    let q_exp: Vec<f32> = (0..M)
        .flat_map(|tok| {
            let (pos, row) = (POS_START + tok, &qkv[tok * QKV_DIM..(tok + 1) * QKV_DIM]);
            let (c, s) = (
                &rope_cos[pos * 64..(pos + 1) * 64],
                &rope_sin[pos * 64..(pos + 1) * 64],
            );
            (0..NH).flat_map(move |h| {
                ref_neox_rope_head128(&row[h * HD..(h + 1) * HD], qn, c, s, EPS)
                    .into_iter()
                    .map(|v| f16::from_f32(v).to_f32())
            })
        })
        .collect();
    g.sync_assert_f16(
        &format!("fused_q_out qn={has_qk_norm} kv={kv_quant}"),
        d_q_out,
        &q_exp,
        3e-3,
        0.99999,
    );

    let (k_sc, v_sc) = (
        g.download::<f16>(d_ks, k_sb / 2),
        g.download::<f16>(d_vs, v_sb / 2),
    );
    let (k_pg, v_pg) = (g.download_bytes(d_kp, k_pb), g.download_bytes(d_vp, v_pb));
    let k_p0 = (NKV * 64) * if k_is_q4 { 64 } else { 128 };
    let v_p0 = (NKV * 64) * if v_is_q4 { 64 } else { 128 };
    assert!(k_pg[..k_p0].iter().all(|&b| b == 0) && v_pg[..v_p0].iter().all(|&b| b == 0));

    let (k_tol, k_cos) = if k_is_q4 {
        (0.22, 0.996)
    } else {
        (0.03, 0.9999)
    };
    let (v_tol, v_cos) = if v_is_q4 {
        (0.22, 0.996)
    } else {
        (0.03, 0.9999)
    };
    for tok in 0..M {
        let (pos, row) = (POS_START + tok, &qkv[tok * QKV_DIM..(tok + 1) * QKV_DIM]);
        let (c, s) = (
            &rope_cos[pos * 64..(pos + 1) * 64],
            &rope_sin[pos * 64..(pos + 1) * 64],
        );
        for kvh in 0..NKV {
            let so = (NKV + kvh) * 64 + (pos % 64);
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
            assert_parity(
                &format!("fused_k qn={has_qk_norm} kv={kv_quant} t={tok} kv={kvh}"),
                &dequant_kv_slot128(&k_pg, &k_sc, so, k_is_q4),
                &k_ref,
                k_tol,
                k_cos,
            );
            assert_parity(
                &format!("fused_v qn={has_qk_norm} kv={kv_quant} t={tok} kv={kvh}"),
                &dequant_kv_slot128(&v_pg, &v_sc, so, v_is_q4),
                &v_ref,
                v_tol,
                v_cos,
            );
        }
    }
}

#[test]
#[ignore = "requires live Intel Arc A770 GPU"]
fn live_a770_fused_qknorm_rope_kvwrite_all_4_variants_preserve_page_table() {
    let mut g = GpuTestCtx::new();
    for (qn, kv_quant, dev_pos) in [
        (false, KvQuantMode::Q8_0, false),
        (true, KvQuantMode::Q8_0, true),
        (false, KvQuantMode::Q4_0, true),
        (true, KvQuantMode::Q4_0, false),
        (false, KvQuantMode::K8V4, true),
        (true, KvQuantMode::K8V4, false),
    ] {
        check_fused_qknorm_rope_kvwrite_case(&mut g, qn, kv_quant, dev_pos);
    }
    g.finish();
}

#[test]
#[ignore = "requires live Intel Arc A770 GPU"]
#[expect(
    clippy::too_many_lines,
    reason = "existing long integration test function"
)]
fn live_a770_gqa128_k8v4_decode_and_prefill_parity() {
    let mut g = GpuTestCtx::new();
    const NH: usize = 8;
    const NKV: usize = 2;
    const HD: usize = 128;
    const Q_DIM: usize = NH * HD;
    const KV_DIM: usize = NKV * HD;
    const QKV_DIM: usize = Q_DIM + 2 * KV_DIM;
    const PREFILL_M: usize = 16;
    const DECODE_M: usize = 2;
    const TOTAL: usize = PREFILL_M + DECODE_M;
    const EPS: f32 = 1e-6;

    let qkv = f16_vec(TOTAL * QKV_DIM, 41, 0.9);
    let (q_norm, k_norm) = (f32_vec(HD, 13, 0.3, 0.9), f32_vec(HD, 71, 0.3, 0.9));
    let cos: Vec<f32> = (0..TOTAL * 64).map(|i| (i as f32 * 0.03).cos()).collect();
    let sin: Vec<f32> = (0..TOTAL * 64).map(|i| (i as f32 * 0.03).sin()).collect();
    let page_table = [1i32, 0];
    let (d_qkv, d_qn, d_kn) = (g.up(&qkv), g.up(&q_norm), g.up(&k_norm));
    let (d_cos, d_sin, d_pt) = (g.up(&cos), g.up(&sin), g.upload(&page_table));
    let (d_q_rot, d_pf_out, d_dec_out) = (
        g.alloc_zeroed(TOTAL * Q_DIM * 2),
        g.alloc_zeroed(PREFILL_M * Q_DIM * 2),
        g.alloc_zeroed(DECODE_M * Q_DIM * 2),
    );
    // K-Q8 (128B data + 2B scale), V-Q4 (64B data + 16B scale) across 2 physical pages.
    let (d_kp, d_ks) = (
        g.alloc_zeroed(2 * NKV * 64 * 128),
        g.alloc_zeroed(2 * NKV * 64 * 2),
    );
    let (d_vp, d_vs) = (
        g.alloc_zeroed(2 * NKV * 64 * 64),
        g.alloc_zeroed(2 * NKV * 64 * 16),
    );
    {
        let (attn, c) = (AttnKernels::new(&g.catalog), g.rt.compute().unwrap());
        let wr_pf = pod!(FusedQknormRopeKvwriteParams;
            qkv = d_qkv, q_norm = d_qn, k_norm = d_kn, rope_cos = d_cos, rope_sin = d_sin,
            q_out = d_q_rot.addr, page_table = d_pt.addr, k_pages = d_kp.addr, k_scales = d_ks.addr,
            v_pages = d_vp.addr, v_scales = d_vs.addr, pos_start_imm = 0,
            n_heads = NH as i32, n_kv_heads = NKV as i32, eps = EPS);
        attn.fused_qknorm_rope_kvwrite(c, &wr_pf, PREFILL_M as i32, KvQuantMode::K8V4)
            .unwrap();
        let pf = pod!(GqaXmxPrefill128Params;
            q_rot = d_q_rot.addr, k_pages = d_kp.addr, k_scales = d_ks.addr,
            v_pages = d_vp.addr, v_scales = d_vs.addr, page_table = d_pt.addr,
            attn_out = d_pf_out.addr, m = PREFILL_M as i32, pos_start = 0,
            n_heads = NH as i32, n_kv_heads = NKV as i32);
        attn.gqa_xmx_prefill_128(c, &pf, KvQuantMode::K8V4, None, &[])
            .unwrap();
        let wr_dec = pod!(FusedQknormRopeKvwriteParams; ..wr_pf;
            qkv = d_qkv + (PREFILL_M * QKV_DIM * 2) as u64,
            q_out = d_q_rot.addr + (PREFILL_M * Q_DIM * 2) as u64,
            pos_start_imm = PREFILL_M as i32);
        attn.fused_qknorm_rope_kvwrite(c, &wr_dec, DECODE_M as i32, KvQuantMode::K8V4)
            .unwrap();
        let dec = pod!(GqaFlashDecodeParams;
            q_rot = d_q_rot.addr + (PREFILL_M * Q_DIM * 2) as u64,
            k_pages = d_kp.addr, k_scales = d_ks.addr, v_pages = d_vp.addr, v_scales = d_vs.addr,
            page_table = d_pt.addr, attn_out = d_dec_out.addr, m = DECODE_M as i32,
            pos_start_imm = PREFILL_M as i32, n_heads = NH as i32, n_kv_heads = NKV as i32);
        attn.gqa_flash_decoding(c, &dec, KvQuantMode::K8V4, None, &[])
            .unwrap();
    }
    g.sync();
    assert_eq!(g.download::<i32>(d_pt, 2), page_table);

    let (mut q_ref, mut k_ref, mut v_ref) = (Vec::new(), Vec::new(), Vec::new());
    for pos in 0..TOTAL {
        let row = &qkv[pos * QKV_DIM..(pos + 1) * QKV_DIM];
        let (c, s) = (
            &cos[pos * 64..(pos + 1) * 64],
            &sin[pos * 64..(pos + 1) * 64],
        );
        for h in 0..NH {
            q_ref.push(ref_neox_rope_head128(
                &row[h * HD..(h + 1) * HD],
                Some(&q_norm),
                c,
                s,
                EPS,
            ));
        }
        for kvh in 0..NKV {
            k_ref.push(ref_neox_rope_head128(
                &row[Q_DIM + kvh * HD..Q_DIM + (kvh + 1) * HD],
                Some(&k_norm),
                c,
                s,
                EPS,
            ));
            v_ref.push(
                row[Q_DIM + KV_DIM + kvh * HD..Q_DIM + KV_DIM + (kvh + 1) * HD]
                    .iter()
                    .map(|x| x.to_f32())
                    .collect::<Vec<_>>(),
            );
        }
    }
    let scale = (HD as f32).sqrt().recip();
    let ratio = NH / NKV;
    let (q_sl, k_sl, v_sl) = (q_ref.as_slice(), k_ref.as_slice(), v_ref.as_slice());
    let ref_range = |rows: std::ops::Range<usize>| -> Vec<f32> {
        rows.flat_map(|t| {
            (0..NH).flat_map(move |h| {
                let kvh = h / ratio;
                let scores: Vec<f32> = (0..=t)
                    .map(|s| {
                        q_sl[t * NH + h]
                            .iter()
                            .zip(&k_sl[s * NKV + kvh])
                            .map(|(a, b)| f64::from(*a) * f64::from(*b))
                            .sum::<f64>() as f32
                            * scale
                    })
                    .collect();
                softmax_attn_f16(&scores, None, HD, |s, p, acc| {
                    for d in 0..HD {
                        acc[d] += p * v_sl[s * NKV + kvh][d];
                    }
                })
            })
        })
        .collect()
    };
    g.sync_assert_f16(
        "gqa128_k8v4_prefill",
        d_pf_out,
        &ref_range(0..PREFILL_M),
        0.08,
        0.996,
    );
    g.sync_assert_f16(
        "gqa128_k8v4_decode",
        d_dec_out,
        &ref_range(PREFILL_M..TOTAL),
        0.08,
        0.996,
    );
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
    assert!(
        arena.has_unsynced_gpu_work()
            && arena.reset().is_err()
            && arena.arena_id() == orig_id
            && arena.is_materialized()
    );
    rt.compute().unwrap().synchronize().unwrap();
    assert!(!arena.has_unsynced_gpu_work());
    arena.reset().unwrap();
    assert_ne!(arena.arena_id(), orig_id);

    // 2. free_checked rejects while copy_h2d is in flight, succeeds after ev.wait().
    let pool = rt.create_event_pool(2).unwrap();
    let ev = pool.create_event().unwrap();
    let (mut dev_buf, mut host_buf) = (
        rt.alloc_device_aligned(4096).unwrap(),
        rt.alloc_pinned_aligned(4096).unwrap(),
    );
    host_buf.as_bytes_mut().fill(0x5A);
    rt.copy()
        .unwrap()
        .copy_h2d(&mut dev_buf, &host_buf, 4096, Some(&ev), &[])
        .unwrap();
    assert!(dev_buf.has_unsynced_gpu_work() && host_buf.has_unsynced_gpu_work());
    let ((dev_buf, _), (host_buf, _)) = (
        dev_buf.free_checked().unwrap_err(),
        host_buf.free_checked().unwrap_err(),
    );
    ev.wait().unwrap();
    assert!(!dev_buf.has_unsynced_gpu_work() && !host_buf.has_unsynced_gpu_work());
    dev_buf.free_checked().unwrap();
    host_buf.free_checked().unwrap();

    // 3. Post-submit epoch isolation: buffer allocated after unsynced submit frees immediately.
    let mut work_buf = rt.alloc_device_aligned(4096).unwrap();
    rt.compute()
        .unwrap()
        .fill_zero(&mut work_buf, None, &[])
        .unwrap();
    let fresh_buf = rt.alloc_device_aligned(4096).unwrap();
    assert!(rt.compute().unwrap().has_in_flight_work() && !fresh_buf.has_unsynced_gpu_work());
    fresh_buf.free_checked().unwrap();
    rt.compute().unwrap().synchronize().unwrap();
    work_buf.free_checked().unwrap();

    // 4. Intentional unsynced drop increments unsynced_buffer_drops without touching in-flight GPU memory.
    let (drop_buf, mut other_buf, before) = (
        rt.alloc_device_aligned(4096).unwrap(),
        rt.alloc_device_aligned(4096).unwrap(),
        rt.counters().unsynced_buffer_drops,
    );
    rt.compute()
        .unwrap()
        .fill_zero(&mut other_buf, None, &[])
        .unwrap();
    drop(drop_buf);
    assert_eq!(
        (
            ctx.unsynced_buffer_drops(),
            rt.counters().unsynced_buffer_drops
        ),
        (before + 1, before + 1)
    );
    rt.compute().unwrap().synchronize().unwrap();
    other_buf.free_checked().unwrap();
    rt.enter_idle().unwrap();
}

fn assert_zero_umd_mappings(backend: xedeek_gpu::ActiveGpuBackend) {
    if backend != xedeek_gpu::ActiveGpuBackend::XeDirect {
        return;
    }
    let maps = std::fs::read_to_string("/proc/self/maps").expect("read /proc/self/maps");
    let umd_hits: Vec<&str> = maps
        .lines()
        .filter(|l| l.contains("libze_loader") || l.contains("libze_intel_gpu"))
        .collect();
    assert!(
        umd_hits.is_empty(),
        "XeDirect context loaded Level Zero UMD libraries: {umd_hits:#?}"
    );
}

fn print_doctor_probe_metrics(
    backend: xedeek_gpu::ActiveGpuBackend,
    cold_catalog_ms: f64,
    report: &xedeek_gpu::GpuDoctorReport,
) {
    eprintln!(
        "[doctor_probe] backend={} device=`{}` eus={} clock={}MHz timer={}Hz bcs={} \
         cold_catalog_ms={cold_catalog_ms:.2} d2d_gb_s={:.1} pcie_h2d_gb_s={:.2} \
         pcie_d2h_gb_s={:.2} empty_launch_us={:.2}",
        backend.as_str(),
        report.device_name,
        report.total_eus,
        report.core_clock_mhz,
        report.timer_resolution,
        report.has_dedicated_bcs,
        report.d2d_copy_gb_s,
        report.pcie_h2d_gb_s,
        report.pcie_d2h_gb_s,
        report.empty_launch_us,
    );
    for op in &report.ops {
        eprintln!(
            "  op={:<34} med={:7.1}us p90={:7.1}us bw={:6.1}GB/s regime={:?}",
            op.name, op.median_us, op.p90_us, op.achieved_gb_s, op.regime
        );
    }
}

#[test]
#[ignore = "requires live Intel Arc A770 GPU and compiled .zebin_pack"]
fn zero_umd_and_doctor_probe_xe_direct() {
    let ctx = L0Context::new().expect("L0Context::new");
    let backend = ctx.active_backend();
    assert_zero_umd_mappings(backend);

    let t0 = std::time::Instant::now();
    let catalog = KernelCatalog::load_from_dir(&ctx, kernels_dir()).expect("KernelCatalog");
    let cold_catalog_ms = t0.elapsed().as_secs_f64() * 1000.0;
    assert_zero_umd_mappings(backend);

    let mut rt = L0Runtime::new(ctx.clone());
    let report =
        xedeek_gpu::run_gpu_doctor_probe_with_catalog(&ctx, &mut rt, &catalog).expect("doctor");
    assert_zero_umd_mappings(backend);
    assert!(report.d2d_copy_gb_s > 0.0, "d2d_copy_gb_s must be positive");
    assert!(report.pcie_h2d_gb_s > 0.0, "pcie_h2d_gb_s must be positive");
    assert!(report.pcie_d2h_gb_s > 0.0, "pcie_d2h_gb_s must be positive");
    assert!(
        report.empty_launch_us > 0.0,
        "empty_launch_us must be positive"
    );
    assert!(!report.ops.is_empty(), "doctor probe ops must be non-empty");
    print_doctor_probe_metrics(backend, cold_catalog_ms, &report);
}
