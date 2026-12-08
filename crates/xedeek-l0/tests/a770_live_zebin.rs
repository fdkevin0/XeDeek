//! Live Intel Arc A770 integration tests proving zero-SYCL `.zebin` ESIMD execution.
//!
//! Run on an A770 host with:
//! `cargo test --manifest-path crates/xedeek-l0/Cargo.toml -- --include-ignored --nocapture`

use std::path::PathBuf;

use half::f16;
use xedeek_l0::{
    resolve_kernels_path, AttnGateType, DeviceArena, DeviceBuffer, EventPool, GroupCount,
    GroupSize, KernelCatalog, KernelUnit, L0Context, L0Runtime, LaunchArgs, Module, Nvfp4Kernels,
    PinnedHostBuffer, PinnedHostPool, ZebinBundle, ZebinPack, DEFAULT_PACK_FILENAME,
    DEFAULT_SPIN_BUDGET,
};

fn workspace_root() -> PathBuf {
    // CARGO_MANIFEST_DIR = `<repo>/crates/xedeek-l0`
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("workspace root")
}

fn load_norms_rope_bundle() -> ZebinBundle {
    let obj_path = workspace_root()
        .join("build/CMakeFiles/xedeek_kernels.dir/src/kernels")
        .join("esimd_norms_rope.cpp.o");
    if obj_path.is_file() {
        return ZebinBundle::from_object_file(&obj_path).expect("extract esimd_norms_rope.cpp.o");
    }
    let pack = ZebinPack::from_file(kernels_dir()).expect("load ZebinPack");
    pack.bundle_for(KernelUnit::NormsRope)
        .expect("NormsRope unit in pack")
        .clone()
}

fn f16_slice_to_bytes(vals: &[f16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn bytes_to_f16_vec(bytes: &[u8]) -> Vec<f16> {
    bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&c| f16::from_le_bytes(c))
        .collect()
}

fn f32_slice_to_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn i32_slice_to_bytes(vals: &[i32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn i16_slice_to_bytes(vals: &[i16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn u32_slice_to_bytes(vals: &[u32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

fn bytes_to_f32_vec(bytes: &[u8]) -> Vec<f32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| f32::from_le_bytes(c))
        .collect()
}

fn bytes_to_i32_vec(bytes: &[u8]) -> Vec<i32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&c| i32::from_le_bytes(c))
        .collect()
}

fn cosine_sim_f32(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let mut dot = 0.0f64;
    let mut na = 0.0f64;
    let mut nb = 0.0f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xd = f64::from(x);
        let yd = f64::from(y);
        dot += xd * yd;
        na += xd * xd;
        nb += yd * yd;
    }
    if na == 0.0 || nb == 0.0 {
        return 0.0;
    }
    dot / (na.sqrt() * nb.sqrt())
}

fn det_f16(seed: usize, scale: f32) -> f16 {
    let v = ((seed as f32) * 0.031_7 + 0.42).sin() * scale;
    f16::from_f32(v)
}

fn det_f32(seed: usize, scale: f32) -> f32 {
    ((seed as f32) * 0.021_3 - 0.19).cos() * scale
}

/// Quantize & pack row-major `w[n, k]` into W4A16_G128 (`qweight[u32]`, `scales[f16]`).
fn quantize_pack_w4a16_g128(w: &[f32], n: usize, k: usize) -> (Vec<u32>, Vec<f16>) {
    assert_eq!(n % 16, 0);
    assert_eq!(k % 128, 0);
    let num_kg = k / 128;
    let mut qw = vec![0u32; n * k / 8];
    let mut sc = vec![f16::ZERO; n * num_kg];
    for row in 0..n {
        let n_tile = row / 16;
        let n_in = row % 16;
        for kg in 0..num_kg {
            let grp = &w[row * k + kg * 128..row * k + (kg + 1) * 128];
            let max_abs = grp.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
            let s_h = f16::from_f32(if max_abs > 0.0 { max_abs / 7.0 } else { 0.0 });
            let s_f = s_h.to_f32();
            let inv_s = if s_f > 0.0 { 1.0 / s_f } else { 0.0 };
            sc[(n_tile * num_kg + kg) * 16 + n_in] = s_h;
            for sub in 0..16 {
                let mut packed = 0u32;
                for j in 0..8 {
                    let q = (grp[sub * 8 + j] * inv_s).round().clamp(-8.0, 7.0) as i32;
                    let u = (q + 8) as u32;
                    packed |= (u & 0xF) << (4 * j);
                }
                qw[((n_tile * num_kg + kg) * 16 + sub) * 16 + n_in] = packed;
            }
        }
    }
    (qw, sc)
}

fn ref_w4a16_linear(
    x_f16: &[f16],
    qw: &[u32],
    sc: &[f16],
    m: usize,
    n: usize,
    k: usize,
    residual: Option<&[f16]>,
) -> Vec<f32> {
    let num_kg = k / 128;
    let mut out = vec![0.0f32; m * n];
    for row_m in 0..m {
        for col_n in 0..n {
            let n_tile = col_n / 16;
            let n_in = col_n % 16;
            let mut total = 0.0f64;
            for kg in 0..num_kg {
                let s = f64::from(sc[(n_tile * num_kg + kg) * 16 + n_in].to_f32());
                let mut gsum = 0.0f64;
                for sub in 0..16 {
                    let packed = qw[((n_tile * num_kg + kg) * 16 + sub) * 16 + n_in];
                    let k_base = kg * 128 + sub * 8;
                    for j in 0..8 {
                        let q = ((packed >> (4 * j)) & 0xF) as i32 - 8;
                        gsum += f64::from(q) * f64::from(x_f16[row_m * k + k_base + j].to_f32());
                    }
                }
                total += gsum * s;
            }
            if let Some(res) = residual {
                total += f64::from(res[row_m * n + col_n].to_f32());
            }
            out[row_m * n + col_n] = f16::from_f32(total as f32).to_f32();
        }
    }
    out
}

/// Quantize & pack row-major `w[n, k]` into W3A16_G64 (2+1 split-plane).
fn quantize_pack_w3a16_g64(w: &[f32], n: usize, k: usize) -> (Vec<u32>, Vec<f16>) {
    assert_eq!(n % 16, 0);
    assert_eq!(k % 64, 0);
    let num_kg = k / 64;
    let mut qw = vec![0u32; (n / 16) * num_kg * 96];
    let mut sc = vec![f16::ZERO; n * num_kg];
    for row in 0..n {
        let n_tile = row / 16;
        let n_in = row % 16;
        for kg in 0..num_kg {
            let grp = &w[row * k + kg * 64..row * k + (kg + 1) * 64];
            let max_pos = grp.iter().fold(0.0f32, |m, &v| m.max(v));
            let max_neg = grp.iter().fold(0.0f32, |m, &v| m.max(-v));
            let s_h = f16::from_f32((max_pos / 3.0).max(max_neg / 4.0));
            let s_f = s_h.to_f32();
            let inv_s = if s_f > 0.0 { 1.0 / s_f } else { 0.0 };
            sc[(n_tile * num_kg + kg) * 16 + n_in] = s_h;
            let mut u_vals = [0u32; 64];
            for i in 0..64 {
                let q = (grp[i] * inv_s).round().clamp(-4.0, 3.0) as i32;
                u_vals[i] = (q + 4) as u32;
            }
            let blk_off = (n_tile * num_kg + kg) * 96;
            for p in 0..4 {
                let mut lo2 = 0u32;
                for j in 0..16 {
                    lo2 |= (u_vals[p * 16 + j] & 3) << (2 * j);
                }
                qw[blk_off + p * 16 + n_in] = lo2;
            }
            for q in 0..2 {
                let mut hi1 = 0u32;
                for j in 0..32 {
                    hi1 |= ((u_vals[q * 32 + j] >> 2) & 1) << j;
                }
                qw[blk_off + 64 + q * 16 + n_in] = hi1;
            }
        }
    }
    (qw, sc)
}

fn ref_w3a16_gemv_f16(x_f16: &[f16], qw: &[u32], sc: &[f16], n: usize, k: usize) -> Vec<f32> {
    let num_kg = k / 64;
    let mut out = vec![0.0f32; n];
    for (row, dst) in out.iter_mut().enumerate().take(n) {
        let n_tile = row / 16;
        let n_in = row % 16;
        let mut total = 0.0f64;
        for kg in 0..num_kg {
            let s = f64::from(sc[(n_tile * num_kg + kg) * 16 + n_in].to_f32());
            let blk_off = (n_tile * num_kg + kg) * 96;
            let mut gsum = 0.0f64;
            for i in 0..64 {
                let lo = (qw[blk_off + (i >> 4) * 16 + n_in] >> (2 * (i & 15))) & 3;
                let hi = (qw[blk_off + 64 + (i >> 5) * 16 + n_in] >> (i & 31)) & 1;
                let q = ((lo | (hi << 2)) as i32) - 4;
                gsum += f64::from(q) * f64::from(x_f16[kg * 64 + i].to_f32());
            }
            total += gsum * s;
        }
        *dst = total as f32;
    }
    out
}

/// Interleave gate[inter, hidden] and up[inter, hidden] by 16-row tiles matching C++ MoE layout.
fn pack_interleaved_gate_up_w3a16(
    gate_w: &[f32],
    up_w: &[f32],
    inter: usize,
    hidden: usize,
) -> (Vec<u32>, Vec<f16>) {
    let (g_qw, g_sc) = quantize_pack_w3a16_g64(gate_w, inter, hidden);
    let (u_qw, u_sc) = quantize_pack_w3a16_g64(up_w, inter, hidden);
    let num_tiles = inter / 16;
    let num_kg = hidden / 64;
    let tile_qw_u32 = num_kg * 96;
    let tile_sc_f16 = num_kg * 16;
    let mut out_qw = Vec::with_capacity(g_qw.len() + u_qw.len());
    let mut out_sc = Vec::with_capacity(g_sc.len() + u_sc.len());
    for t in 0..num_tiles {
        out_qw.extend_from_slice(&g_qw[t * tile_qw_u32..(t + 1) * tile_qw_u32]);
        out_qw.extend_from_slice(&u_qw[t * tile_qw_u32..(t + 1) * tile_qw_u32]);
        out_sc.extend_from_slice(&g_sc[t * tile_sc_f16..(t + 1) * tile_sc_f16]);
        out_sc.extend_from_slice(&u_sc[t * tile_sc_f16..(t + 1) * tile_sc_f16]);
    }
    (out_qw, out_sc)
}

fn upload_h2d_arena(
    rt: &mut L0Runtime,
    arena: &mut DeviceArena,
    alloc: xedeek_l0::ArenaAlloc,
    host_buf: &mut PinnedHostBuffer,
    bytes: &[u8],
) {
    host_buf.write_bytes(bytes).expect("write staging");
    let slab = arena.slab_mut(alloc.slab_idx).expect("slab");
    rt.copy()
        .expect("copy")
        .copy_h2d_at(slab, alloc.offset, host_buf, 0, bytes.len(), None, &[])
        .expect("copy_h2d_at");
    rt.copy().expect("copy").synchronize().expect("sync h2d");
}

fn download_d2h_arena(
    rt: &mut L0Runtime,
    arena: &DeviceArena,
    alloc: xedeek_l0::ArenaAlloc,
    host_buf: &mut PinnedHostBuffer,
    len: usize,
) -> Vec<u8> {
    let slab = arena.slab(alloc.slab_idx).expect("slab");
    rt.copy()
        .expect("copy")
        .copy_d2h_at(host_buf, 0, slab, alloc.offset, len, None, &[])
        .expect("copy_d2h_at");
    rt.copy().expect("copy").synchronize().expect("sync d2h");
    host_buf.as_bytes()[..len].to_vec()
}

fn max_abs_err_f32(got: &[f32], expected: &[f32]) -> f32 {
    got.iter()
        .zip(expected.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max)
}

fn f16_bytes_to_f32_vec(bytes: &[u8]) -> Vec<f32> {
    bytes_to_f16_vec(bytes)
        .into_iter()
        .map(f16::to_f32)
        .collect()
}

#[test]
#[ignore = "requires kernels/xedeek_acm_g10.zebin_pack or compiled .o artifacts"]
fn extracts_all_12_kernel_objects_and_ze_info() {
    let pack = ZebinPack::from_file(kernels_dir()).expect("load ZebinPack");
    let total_zebins = pack.total_blob_count();
    let total_kernels = pack.total_kernel_count();
    let units_checked = pack.unit_count();

    eprintln!(
        "Loaded {total_zebins} EM_INTELGT .zebin blobs ({total_kernels} kernels) across {units_checked} units"
    );
    assert_eq!(units_checked, KernelUnit::ALL.len());
    assert!(
        total_kernels >= 500,
        "expected >=500 kernels, got {total_kernels}"
    );
}

#[test]
#[ignore = "requires live Intel Arc GPU and compiled esimd_norms_rope.cpp.o"]
fn live_a770_esimd_residual_add_f16_zero_sycl() {
    // 1. Initialize Level Zero directly via libze_loader.so.1 (zero libsycl / libur_loader).
    let ctx = L0Context::new().expect("L0Context::new");
    let info = ctx.device_info();
    let ord = ctx.queue_ordinals();
    eprintln!(
        "Device: {} (vendor=0x{:04x}, dev=0x{:04x}, EUs={}, clock={}MHz)",
        info.name, info.vendor_id, info.device_id, info.total_eus, info.core_clock_mhz
    );
    eprintln!(
        "Queue ordinals: compute={} (n={}), copy={} (n={}, dedicated_bcs={})",
        ord.compute, ord.compute_num_queues, ord.copy, ord.copy_num_queues, ord.has_dedicated_bcs
    );
    assert_eq!(info.vendor_id, 0x8086, "expected Intel GPU");

    // 2. Extract the native EM_INTELGT .zebin for ESIMD `launch_residual_add_f16`.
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
    assert_eq!(
        explicit.len(),
        4,
        "expected 4 explicit args: (chunks, a, b, out)"
    );
    assert_eq!(explicit[0].arg_type, "arg_byvalue");
    assert_eq!(explicit[0].size, 8);
    assert_eq!(explicit[1].arg_type, "arg_bypointer");
    assert_eq!(explicit[2].arg_type, "arg_bypointer");
    assert_eq!(explicit[3].arg_type, "arg_bypointer");

    // 3. Load native .zebin via zeModuleCreate(ZE_MODULE_FORMAT_NATIVE) with ZERO SYCL.
    let module = Module::from_native_zebin(&ctx, &blob.bytes).expect("zeModuleCreate native");
    let kernel = module.kernel(&kinfo.name).expect("zeKernelCreate");

    // 4. Prepare deterministic FP16 inputs (4096 elems = 32 ESIMD chunks of 128 FP16).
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

    let mut h_a = PinnedHostBuffer::alloc_aligned(&ctx, BYTES).expect("alloc h_a");
    let mut h_b = PinnedHostBuffer::alloc_aligned(&ctx, BYTES).expect("alloc h_b");
    let mut h_out = PinnedHostBuffer::alloc_aligned(&ctx, BYTES).expect("alloc h_out");
    h_a.write_bytes(&f16_slice_to_bytes(&a_vals))
        .expect("write h_a");
    h_b.write_bytes(&f16_slice_to_bytes(&b_vals))
        .expect("write h_b");

    let mut d_a = DeviceBuffer::alloc_aligned(&ctx, BYTES).expect("alloc d_a");
    let mut d_b = DeviceBuffer::alloc_aligned(&ctx, BYTES).expect("alloc d_b");
    let mut d_out = DeviceBuffer::alloc_aligned(&ctx, BYTES).expect("alloc d_out");

    // 5. Execute H2D (BCS Copy) -> ESIMD kernel (Compute) -> D2H (BCS Copy) with 20 us spin wait.
    let pool = EventPool::new(&ctx, 8).expect("EventPool");
    let ev_h2d = pool.create_event().expect("ev_h2d");
    let ev_kernel = pool.create_event().expect("ev_kernel");
    let ev_d2h = pool.create_event().expect("ev_d2h");

    let mut runtime = L0Runtime::new(ctx.clone());
    {
        let copy = runtime.copy().expect("copy list");
        copy.copy_h2d(&mut d_a, &h_a, BYTES, None, &[])
            .expect("copy_h2d a");
        copy.copy_h2d(&mut d_b, &h_b, BYTES, Some(&ev_h2d), &[])
            .expect("copy_h2d b");
    }
    {
        let compute = runtime.compute().expect("compute list");
        compute
            .fill_zero(&mut d_out, None, &[&ev_h2d])
            .expect("fill_zero d_out");

        // launch_residual_add_f16 uses kLocal=8, global=32 -> 4 workgroups of 8 ESIMD threads.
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
            .expect("launch ESIMD residual_add_f16");
    }
    {
        let copy = runtime.copy().expect("copy list");
        copy.copy_d2h(&mut h_out, &d_out, BYTES, Some(&ev_d2h), &[&ev_kernel])
            .expect("copy_d2h out");
    }

    ev_d2h
        .wait_bounded_spin(DEFAULT_SPIN_BUDGET)
        .expect("bounded spin wait");

    // 6. Assert exact bit-for-bit FP16 parity against CPU reference.
    let got = bytes_to_f16_vec(h_out.as_bytes());
    assert_eq!(got.len(), expected.len());
    let mut max_abs_err = 0.0f32;
    let mut bit_mismatches = 0usize;
    for (i, (g, e)) in got.iter().zip(&expected).enumerate() {
        let diff = (g.to_f32() - e.to_f32()).abs();
        if diff > max_abs_err {
            max_abs_err = diff;
        }
        if g.to_bits() != e.to_bits() {
            bit_mismatches += 1;
            if bit_mismatches <= 5 {
                eprintln!(
                    "mismatch[{i}]: got={} (0x{:04x}) expected={} (0x{:04x})",
                    g.to_f32(),
                    g.to_bits(),
                    e.to_f32(),
                    e.to_bits()
                );
            }
        }
    }
    eprintln!(
        "A770 ESIMD residual_add_f16 ({N} FP16 elems): max_abs_err={max_abs_err:.2e}, bit_mismatches={bit_mismatches}"
    );
    assert_eq!(bit_mismatches, 0, "expected bit-exact FP16 parity");

    // 7. Explicitly drain and release queues for Linux `xe` `gt-c0` idle residency.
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

    assert_eq!(kinfo.execution_env.simd_size, 1);
    assert_eq!(kinfo.execution_env.slm_size, 1024);
    assert_eq!(kinfo.explicit_args().len(), 7);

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

    // CPU FP32 reference matching ESIMD RMSNorm.
    let mut expected = vec![f16::ZERO; M * HIDDEN];
    for row in 0..M {
        let row_slice = &x_vals[row * HIDDEN..(row + 1) * HIDDEN];
        let sum_sq: f32 = row_slice
            .iter()
            .map(|v| {
                let f = v.to_f32();
                f * f
            })
            .sum();
        let inv_rms = 1.0f32 / (sum_sq / (HIDDEN as f32) + EPS).sqrt();
        for col in 0..HIDDEN {
            expected[row * HIDDEN + col] =
                f16::from_f32((row_slice[col].to_f32() * inv_rms) * w_vals[col]);
        }
    }

    let mut h_x = PinnedHostBuffer::alloc_aligned(&ctx, X_BYTES).expect("h_x");
    let mut h_w = PinnedHostBuffer::alloc_aligned(&ctx, W_BYTES).expect("h_w");
    let mut h_out = PinnedHostBuffer::alloc_aligned(&ctx, X_BYTES).expect("h_out");
    h_x.write_bytes(&f16_slice_to_bytes(&x_vals))
        .expect("write h_x");
    h_w.write_bytes(&f32_slice_to_bytes(&w_vals))
        .expect("write h_w");

    let mut d_x = DeviceBuffer::alloc_aligned(&ctx, X_BYTES).expect("d_x");
    let mut d_w = DeviceBuffer::alloc_aligned(&ctx, W_BYTES).expect("d_w");
    let d_out = DeviceBuffer::alloc_aligned(&ctx, X_BYTES).expect("d_out");

    let pool = EventPool::new(&ctx, 8).expect("EventPool");
    let ev_h2d = pool.create_event().expect("ev_h2d");
    let ev_kernel = pool.create_event().expect("ev_kernel");
    let ev_d2h = pool.create_event().expect("ev_d2h");

    let mut runtime = L0Runtime::new(ctx);
    {
        let copy = runtime.copy().expect("copy list");
        copy.copy_h2d(&mut d_x, &h_x, X_BYTES, None, &[])
            .expect("h2d x");
        copy.copy_h2d(&mut d_w, &h_w, W_BYTES, Some(&ev_h2d), &[])
            .expect("h2d w");
    }
    {
        let compute = runtime.compute().expect("compute list");
        // SYCL 2D nd_range<2>(range(M, 16), range(1, 16)) maps dim1->X, dim0->Y in Level Zero.
        let args = LaunchArgs::new()
            .device_buffer(&d_x)
            .scalar_i32(HIDDEN as i32)
            .device_buffer(&d_out)
            .scalar_i32((HIDDEN / 64) as i32)
            .device_buffer(&d_w)
            .scalar_f32(1.0f32 / (HIDDEN as f32))
            .scalar_f32(EPS);
        compute
            .launch(
                &kernel,
                GroupSize::new(16, 1, 1),
                GroupCount::new(1, M as u32, 1),
                &args,
                Some(&ev_kernel),
                &[&ev_h2d],
            )
            .expect("launch ESIMD rmsnorm_fast<16,1>");
    }
    {
        let copy = runtime.copy().expect("copy list");
        copy.copy_d2h(&mut h_out, &d_out, X_BYTES, Some(&ev_d2h), &[&ev_kernel])
            .expect("d2h out");
    }

    ev_d2h
        .wait_bounded_spin(DEFAULT_SPIN_BUDGET)
        .expect("spin wait");

    let got = bytes_to_f16_vec(h_out.as_bytes());
    let max_abs_err = got
        .iter()
        .zip(&expected)
        .map(|(g, e)| (g.to_f32() - e.to_f32()).abs())
        .fold(0.0f32, f32::max);
    eprintln!(
        "A770 ESIMD rmsnorm_fast<16,1> ({M}x{HIDDEN} FP16, SLM=1024B): max_abs_err={max_abs_err:.2e}"
    );
    assert!(
        max_abs_err <= 2e-3,
        "RMSNorm max_abs_err {max_abs_err} exceeded FP16 tolerance"
    );

    runtime.enter_idle().expect("enter_idle");
    assert!(runtime.is_idle());
}

fn kernels_dir() -> PathBuf {
    let resolved = resolve_kernels_path();
    if resolved.exists() {
        resolved
    } else {
        workspace_root().join("kernels").join(DEFAULT_PACK_FILENAME)
    }
}

fn ref_moe_w3gu_w4dn_m1(
    x: &[f16],
    slots: &[i32],
    wts: &[f32],
    gu_qws: &[Vec<u32>],
    gu_scs: &[Vec<f16>],
    dn_qws: &[Vec<u32>],
    dn_scs: &[Vec<f16>],
    residual: &[f16],
    hidden: usize,
    inter: usize,
) -> Vec<f32> {
    let mut acc = vec![0.0f32; hidden];
    for (&slot, &rw) in slots.iter().zip(wts.iter()) {
        if slot < 0 {
            continue;
        }
        let s = slot as usize;
        let gu = ref_w3a16_gemv_f16(x, &gu_qws[s], &gu_scs[s], 2 * inter, hidden);
        let mut mid = vec![f16::ZERO; inter];
        for t in 0..(inter / 16) {
            for i in 0..16 {
                let g = gu[(2 * t) * 16 + i];
                let u = gu[(2 * t + 1) * 16 + i];
                let swi = (g / (1.0 + (-g).exp())) * u;
                mid[t * 16 + i] = f16::from_f32(swi);
            }
        }
        // Raw W4A16 down GEMV in FP32 without pre-rounding before weighting
        let num_kg = inter / 128;
        for (col, acc_col) in acc.iter_mut().enumerate().take(hidden) {
            let n_tile = col / 16;
            let n_in = col % 16;
            let mut total = 0.0f64;
            for kg in 0..num_kg {
                let sc = f64::from(dn_scs[s][(n_tile * num_kg + kg) * 16 + n_in].to_f32());
                let mut gsum = 0.0f64;
                for sub in 0..16 {
                    let packed = dn_qws[s][((n_tile * num_kg + kg) * 16 + sub) * 16 + n_in];
                    let k_base = kg * 128 + sub * 8;
                    for j in 0..8 {
                        let q = ((packed >> (4 * j)) & 0xF) as i32 - 8;
                        gsum += f64::from(q) * f64::from(mid[k_base + j].to_f32());
                    }
                }
                total += gsum * sc;
            }
            *acc_col += (total as f32) * rw;
        }
    }
    for i in 0..hidden {
        acc[i] = f16::from_f32(acc[i] + residual[i].to_f32()).to_f32();
    }
    acc
}

fn ref_dhc4_2k(
    x_hc: &[f16],
    hc_norm_w: &[f32],
    inject_w: &[f16],
    down_qw: &[u32],
    down_sc: &[f16],
    up_qw: &[u32],
    up_sc: &[f16],
    m: usize,
    hidden: usize,
    lowrank: usize,
    up_k_pad: usize,
    eps: f32,
) -> (Vec<f32>, Vec<f32>) {
    let mut out_mixed = vec![0.0f32; m * hidden];
    let mut out_post = vec![0.0f32; m * 4];
    for tok in 0..m {
        let mut normed = vec![f16::ZERO; 4 * hidden];
        for s in 0..4 {
            let row = &x_hc[(tok * 4 + s) * hidden..(tok * 4 + s + 1) * hidden];
            let sum_sq: f32 = row.iter().map(|v| v.to_f32() * v.to_f32()).sum();
            let inv_rms = 1.0 / (sum_sq / (hidden as f32) + eps).sqrt();
            for c in 0..hidden {
                let y = f16::from_f32(row[c].to_f32() * inv_rms * hc_norm_w[s * hidden + c]);
                normed[s * hidden + c] = y;
            }
        }
        for s in 0..4 {
            let iw = &inject_w[s * 4 * hidden..(s + 1) * 4 * hidden];
            let dot: f32 = normed
                .iter()
                .zip(iw.iter())
                .map(|(a, b)| a.to_f32() * b.to_f32())
                .sum();
            let c = (dot * 0.25).clamp(-60.0, 60.0);
            out_post[tok * 4 + s] = 2.0 / (1.0 + (-c).exp());
        }
        let down = ref_w4a16_linear(&normed, down_qw, down_sc, 1, lowrank, 4 * hidden, None);
        let mut mid_pad = vec![f16::ZERO; up_k_pad];
        for i in 0..lowrank {
            let v = down[i] * 0.25;
            mid_pad[i] = f16::from_f32(v / (1.0 + (-v).exp()));
        }
        let up = ref_w4a16_linear(&mid_pad, up_qw, up_sc, 1, 4 * hidden, up_k_pad, None);
        for c in 0..hidden {
            let mut sum = 0.0f32;
            for s in 0..4 {
                let g = up[s * hidden + c];
                let sig = 1.0 / (1.0 + (-g).exp());
                sum += sig * normed[s * hidden + c].to_f32();
            }
            out_mixed[tok * hidden + c] = f16::from_f32(sum * 0.25).to_f32();
        }
    }
    (out_mixed, out_post)
}

fn ref_gdn_conv1d_and_recurrent(
    qkv_in: &[f16],
    conv_w: &[f32],
    conv_bias: &[f32],
    conv_state: &mut [f16],
    z: &[f16],
    a: &[f16],
    b: &[f16],
    a_log: &[f32],
    dt_bias: &[f32],
    norm_w: &[f32],
    rec_state: &mut [f32],
    m: usize,
    nk: usize,
    nv: usize,
    ring_pos0: i32,
    eps: f32,
    q_scale: f32,
) -> (Vec<f32>, Vec<f32>) {
    let head_dim = 128usize;
    let q_dim = nk * head_dim;
    let v_dim = nv * head_dim;
    let channels = 2 * q_dim + v_dim;
    let mut qkv_conv = vec![f16::ZERO; m * channels];

    for c in 0..channels {
        let mut s0 = conv_state[((ring_pos0 - 3).rem_euclid(4)) as usize * channels + c].to_f32();
        let mut s1 = conv_state[((ring_pos0 - 2).rem_euclid(4)) as usize * channels + c].to_f32();
        let mut s2 = conv_state[((ring_pos0 - 1).rem_euclid(4)) as usize * channels + c].to_f32();
        for tok in 0..m {
            let x = qkv_in[tok * channels + c].to_f32();
            let slot_cur = (ring_pos0 + tok as i32).rem_euclid(4) as usize;
            conv_state[slot_cur * channels + c] = qkv_in[tok * channels + c];
            let acc = conv_w[c] * s0
                + conv_w[channels + c] * s1
                + conv_w[2 * channels + c] * s2
                + conv_w[3 * channels + c] * x
                + conv_bias[c];
            let y = acc / (1.0 + (-acc).exp());
            qkv_conv[tok * channels + c] = f16::from_f32(y);
            s0 = s1;
            s1 = s2;
            s2 = x;
        }
    }

    let kv_ratio = nv / nk;
    let mut out = vec![0.0f32; m * v_dim];
    for tok in 0..m {
        for vh in 0..nv {
            let kh = vh / kv_ratio;
            let q_slice =
                &qkv_conv[tok * channels + kh * head_dim..tok * channels + (kh + 1) * head_dim];
            let k_slice = &qkv_conv[tok * channels + q_dim + kh * head_dim
                ..tok * channels + q_dim + (kh + 1) * head_dim];
            let v_slice = &qkv_conv[tok * channels + 2 * q_dim + vh * head_dim
                ..tok * channels + 2 * q_dim + (vh + 1) * head_dim];

            let q_sq: f32 = q_slice.iter().map(|v| v.to_f32() * v.to_f32()).sum::<f32>() + eps;
            let k_sq: f32 = k_slice.iter().map(|v| v.to_f32() * v.to_f32()).sum::<f32>() + eps;
            let q_inv = q_scale / q_sq.sqrt();
            let k_inv = 1.0 / k_sq.sqrt();
            let qv: Vec<f32> = q_slice.iter().map(|v| v.to_f32() * q_inv).collect();
            let kv: Vec<f32> = k_slice.iter().map(|v| v.to_f32() * k_inv).collect();

            let av = a[tok * nv + vh].to_f32() + dt_bias[vh];
            let softplus = if av > 20.0 { av } else { (1.0 + av.exp()).ln() };
            let g = (-a_log[vh].exp() * softplus).exp();
            let bv = b[tok * nv + vh].to_f32();
            let beta = 1.0 / (1.0 + (-bv).exp());

            let s_base = vh * head_dim * head_dim;
            let mut o_vec = vec![0.0f32; head_dim];
            for r in 0..head_dim {
                let s_row = &mut rec_state[s_base + r * head_dim..s_base + (r + 1) * head_dim];
                let mut kv_mem = 0.0f32;
                for c in 0..head_dim {
                    s_row[c] *= g;
                    kv_mem += s_row[c] * kv[c];
                }
                let delta = (v_slice[r].to_f32() - kv_mem) * beta;
                let mut o_r = 0.0f32;
                for c in 0..head_dim {
                    s_row[c] += delta * kv[c];
                    o_r += s_row[c] * qv[c];
                }
                o_vec[r] = o_r;
            }
            let o_sq: f32 = o_vec.iter().map(|v| v * v).sum();
            let inv_rms = 1.0 / (o_sq / (head_dim as f32) + eps).sqrt();
            for r in 0..head_dim {
                let zv = z[tok * v_dim + vh * head_dim + r].to_f32();
                let gate = 1.0 / (1.0 + (-zv).exp());
                out[tok * v_dim + vh * head_dim + r] =
                    f16::from_f32(o_vec[r] * inv_rms * norm_w[r] * gate).to_f32();
            }
        }
    }
    let conv_f32: Vec<f32> = qkv_conv.into_iter().map(f16::to_f32).collect();
    (conv_f32, out)
}

fn ref_qwen38_qknorm_prope_and_gqa_decode(
    qkv_seq: &[f16],
    attn_gate_decode: &[f16],
    q_norm: &[f32],
    k_norm: &[f32],
    rope_cos: &[f32],
    rope_sin: &[f32],
    seq_len: usize,
    n_heads: usize,
    n_kv_heads: usize,
    eps: f32,
) -> Vec<f32> {
    let head_dim = 256usize;
    let q_dim = n_heads * head_dim;
    let kv_dim = n_kv_heads * head_dim;
    let qkv_dim = q_dim + 2 * kv_dim;
    let gqa_ratio = n_heads / n_kv_heads;

    let mut k_i8_cache = vec![vec![0i8; head_dim]; seq_len * n_kv_heads];
    let mut k_sc_cache = vec![0.0f32; seq_len * n_kv_heads];
    let mut v_i8_cache = vec![vec![0i8; head_dim]; seq_len * n_kv_heads];
    let mut v_sc_cache = vec![0.0f32; seq_len * n_kv_heads];
    let mut q_last = vec![f16::ZERO; q_dim];

    for pos in 0..seq_len {
        let row = &qkv_seq[pos * qkv_dim..(pos + 1) * qkv_dim];
        let cos = &rope_cos[pos * 32..(pos + 1) * 32];
        let sin = &rope_sin[pos * 32..(pos + 1) * 32];
        if pos == seq_len - 1 {
            for h in 0..n_heads {
                let mut v: Vec<f32> = row[h * head_dim..(h + 1) * head_dim]
                    .iter()
                    .map(|x| x.to_f32())
                    .collect();
                let inv_rms = 1.0 / (v.iter().map(|x| x * x).sum::<f32>() / 256.0 + eps).sqrt();
                for d in 0..head_dim {
                    v[d] = v[d] * inv_rms * q_norm[d];
                }
                for d in 0..32 {
                    let x0 = v[d];
                    let x1 = v[d + 32];
                    v[d] = x0 * cos[d] - x1 * sin[d];
                    v[d + 32] = x1 * cos[d] + x0 * sin[d];
                }
                for d in 0..head_dim {
                    q_last[h * head_dim + d] = f16::from_f32(v[d]);
                }
            }
        }
        for kvh in 0..n_kv_heads {
            let mut k: Vec<f32> = row[q_dim + kvh * head_dim..q_dim + (kvh + 1) * head_dim]
                .iter()
                .map(|x| x.to_f32())
                .collect();
            let inv_rms = 1.0 / (k.iter().map(|x| x * x).sum::<f32>() / 256.0 + eps).sqrt();
            for d in 0..head_dim {
                k[d] = k[d] * inv_rms * k_norm[d];
            }
            for d in 0..32 {
                let x0 = k[d];
                let x1 = k[d + 32];
                k[d] = x0 * cos[d] - x1 * sin[d];
                k[d + 32] = x1 * cos[d] + x0 * sin[d];
            }
            let k_max = k.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
            let k_sc = f16::from_f32(if k_max > 0.0 { k_max / 127.0 } else { 0.0 }).to_f32();
            let k_inv = if k_sc > 0.0 { 1.0 / k_sc } else { 0.0 };
            k_sc_cache[pos * n_kv_heads + kvh] = k_sc;
            for d in 0..head_dim {
                k_i8_cache[pos * n_kv_heads + kvh][d] =
                    (k[d] * k_inv).round().clamp(-127.0, 127.0) as i8;
            }

            let v: Vec<f32> = row
                [q_dim + kv_dim + kvh * head_dim..q_dim + kv_dim + (kvh + 1) * head_dim]
                .iter()
                .map(|x| x.to_f32())
                .collect();
            let v_max = v.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
            let v_sc = f16::from_f32(if v_max > 0.0 { v_max / 127.0 } else { 0.0 }).to_f32();
            let v_inv = if v_sc > 0.0 { 1.0 / v_sc } else { 0.0 };
            v_sc_cache[pos * n_kv_heads + kvh] = v_sc;
            for d in 0..head_dim {
                v_i8_cache[pos * n_kv_heads + kvh][d] =
                    (v[d] * v_inv).round().clamp(-127.0, 127.0) as i8;
            }
        }
    }

    let mut out = vec![0.0f32; q_dim];
    for h in 0..n_heads {
        let kvh = h / gqa_ratio;
        let qh = &q_last[h * head_dim..(h + 1) * head_dim];
        let mut scores = vec![0.0f32; seq_len];
        let mut max_s = f32::NEG_INFINITY;
        for pos in 0..seq_len {
            let k_sc = k_sc_cache[pos * n_kv_heads + kvh] * 0.0625;
            let dot: f32 = qh
                .iter()
                .zip(&k_i8_cache[pos * n_kv_heads + kvh])
                .map(|(q, &kb)| q.to_f32() * f32::from(kb))
                .sum::<f32>()
                * k_sc;
            scores[pos] = dot;
            max_s = max_s.max(dot);
        }
        let exps: Vec<f32> = scores.iter().map(|s| (s - max_s).exp()).collect();
        let sum_e: f32 = exps.iter().sum();
        for d in 0..head_dim {
            let mut acc = 0.0f32;
            for pos in 0..seq_len {
                let w = (exps[pos] / sum_e) * v_sc_cache[pos * n_kv_heads + kvh];
                acc += w * f32::from(v_i8_cache[pos * n_kv_heads + kvh][d]);
            }
            let gv = attn_gate_decode[h * head_dim + d].to_f32();
            let sig = 1.0 / (1.0 + (-gv).exp());
            out[h * head_dim + d] = f16::from_f32(acc * sig).to_f32();
        }
    }
    out
}

#[test]
#[ignore = "requires live Intel Arc A770 and compiled kernel objects"]
fn live_a770_catalog_loads_all_9_bundles() {
    let ctx = L0Context::new().expect("L0Context::new");
    let catalog = KernelCatalog::load_from_dir(&ctx, kernels_dir()).expect("KernelCatalog");
    assert!(catalog.has_unit(KernelUnit::HcQsaPle));
    assert!(catalog.has_unit(KernelUnit::GatedDeltanet));
    assert!(catalog.has_unit(KernelUnit::GqaRope));
    assert!(catalog.has_unit(KernelUnit::W4a16Gemv));
    assert!(catalog.has_unit(KernelUnit::MoeW3a16));
    assert!(catalog.has_unit(KernelUnit::MoeW4a16));
    assert!(catalog.has_unit(KernelUnit::NormsRope));
    assert!(catalog.has_unit(KernelUnit::EmbedSample));
    assert!(catalog.has_unit(KernelUnit::Dflash2));
    let count = catalog.total_kernel_count();
    eprintln!("KernelCatalog loaded all 9 units ({count} unique kernels)");
    assert!(count >= 400);
}

#[test]
#[ignore = "requires live Intel Arc A770 and compiled kernel objects"]
fn live_a770_device_arena_pinned_pool_recorded_graph_and_schema_guard() {
    let ctx = L0Context::new().expect("L0Context::new");
    let catalog = KernelCatalog::load_from_dir(&ctx, kernels_dir()).expect("KernelCatalog");

    const N: usize = 1024;
    const BYTES: usize = N * 2;
    let mut arena = DeviceArena::for_device(&ctx);
    let a_alloc = arena.reserve(BYTES).expect("reserve a");
    let b_alloc = arena.reserve(BYTES).expect("reserve b");
    let c_alloc = arena.reserve(BYTES).expect("reserve c");
    arena.materialize(&ctx).expect("materialize");
    assert!(arena.slab(0).expect("slab0").is_resident());

    let mut pool = PinnedHostPool::with_default_alignment(&ctx, 2, 4096).expect("PinnedHostPool");
    let a_vals: Vec<f16> = (0..N).map(|i| det_f16(i, 1.5)).collect();
    let b_vals: Vec<f16> = (0..N).map(|i| det_f16(i + 5000, 1.0)).collect();
    pool.slot_mut(0)
        .unwrap()
        .write_bytes(&f16_slice_to_bytes(&a_vals))
        .unwrap();
    pool.slot_mut(1)
        .unwrap()
        .write_bytes(&f16_slice_to_bytes(&b_vals))
        .unwrap();

    let mut rt = L0Runtime::new(ctx.clone());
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

    // Verify .ze_info schema guard blocks mismatched launch before GPU execution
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

    // Execute residual_add on the compute immediate list twice
    for _ in 0..2 {
        xedeek_l0::MiscKernels::new(&catalog)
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

    // Copy c -> b via same-slab arena D2D and read back
    rt.copy()
        .unwrap()
        .copy_d2d_arena(&mut arena, b_alloc, 0, c_alloc, 0, BYTES, None, &[])
        .expect("copy_d2d_arena");
    rt.copy().unwrap().synchronize().unwrap();

    let got_bytes = download_d2h_arena(&mut rt, &arena, b_alloc, pool.slot_mut(0).unwrap(), BYTES);
    let got = f16_bytes_to_f32_vec(&got_bytes);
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
    let ctx = L0Context::new().expect("L0Context::new");
    let catalog = KernelCatalog::load_from_dir(&ctx, kernels_dir()).expect("KernelCatalog");

    const K: usize = 512;
    const N0: usize = 64;
    const N1: usize = 128;
    const N2: usize = 32;
    const N: usize = N0 + N1 + N2;
    const M_MAX: usize = 48;

    let w_f32: Vec<f32> = (0..N * K).map(|i| det_f32(i, 0.25)).collect();
    let (qw, sc) = quantize_pack_w4a16_g128(&w_f32, N, K);
    let x_f16: Vec<f16> = (0..M_MAX * K).map(|i| det_f16(i + 77, 0.8)).collect();

    let mut arena = DeviceArena::for_device(&ctx);
    let d_x = arena.reserve(M_MAX * K * 2).unwrap();
    let d_qw = arena.reserve(qw.len() * 4).unwrap();
    let d_sc = arena.reserve(sc.len() * 2).unwrap();
    let d_y = arena.reserve(M_MAX * N * 2).unwrap();
    let d_y0 = arena.reserve(8 * N0 * 2).unwrap();
    let d_y1 = arena.reserve(8 * N1 * 2).unwrap();
    let d_y2 = arena.reserve(8 * N2 * 2).unwrap();
    arena.materialize(&ctx).unwrap();

    let mut stage =
        PinnedHostBuffer::alloc_aligned(&ctx, (qw.len() * 4).max(M_MAX * N * 2)).unwrap();
    let mut rt = L0Runtime::new(ctx);
    upload_h2d_arena(
        &mut rt,
        &mut arena,
        d_x,
        &mut stage,
        &f16_slice_to_bytes(&x_f16),
    );
    upload_h2d_arena(
        &mut rt,
        &mut arena,
        d_qw,
        &mut stage,
        &u32_slice_to_bytes(&qw),
    );
    upload_h2d_arena(
        &mut rt,
        &mut arena,
        d_sc,
        &mut stage,
        &f16_slice_to_bytes(&sc),
    );

    let x_addr = arena.device_addr(d_x).unwrap();
    let qw_addr = arena.device_addr(d_qw).unwrap();
    let sc_addr = arena.device_addr(d_sc).unwrap();
    let y_addr = arena.device_addr(d_y).unwrap();
    let y0_addr = arena.device_addr(d_y0).unwrap();
    let y1_addr = arena.device_addr(d_y1).unwrap();
    let y2_addr = arena.device_addr(d_y2).unwrap();

    // Test w4a16_linear_split for M=1 and M=4
    for m in [1usize, 4usize] {
        xedeek_l0::W4a16Kernels::new(&catalog)
            .w4a16_linear_split(
                rt.compute().unwrap(),
                x_addr,
                qw_addr,
                sc_addr,
                y0_addr,
                N0 as i32,
                y1_addr,
                N1 as i32,
                y2_addr,
                N2 as i32,
                m as i32,
                K as i32,
                None,
                &[],
            )
            .unwrap();
        rt.compute().unwrap().synchronize().unwrap();

        let got0 = f16_bytes_to_f32_vec(&download_d2h_arena(
            &mut rt,
            &arena,
            d_y0,
            &mut stage,
            m * N0 * 2,
        ));
        let got1 = f16_bytes_to_f32_vec(&download_d2h_arena(
            &mut rt,
            &arena,
            d_y1,
            &mut stage,
            m * N1 * 2,
        ));
        let got2 = f16_bytes_to_f32_vec(&download_d2h_arena(
            &mut rt,
            &arena,
            d_y2,
            &mut stage,
            m * N2 * 2,
        ));
        let exp = ref_w4a16_linear(&x_f16[..m * K], &qw, &sc, m, N, K, None);
        let mut combined = Vec::with_capacity(m * N);
        for r in 0..m {
            combined.extend_from_slice(&got0[r * N0..(r + 1) * N0]);
            combined.extend_from_slice(&got1[r * N1..(r + 1) * N1]);
            combined.extend_from_slice(&got2[r * N2..(r + 1) * N2]);
        }
        let cos = cosine_sim_f32(&combined, &exp);
        let err = max_abs_err_f32(&combined, &exp);
        eprintln!("Family 1 w4a16_linear_split (M={m}, N={N0}+{N1}+{N2}, K={K}): cos={cos:.7}, max_err={err:.4e}");
        assert!(cos >= 0.99999 && err <= 0.05);
    }

    // Also test w4a16_linear prefill SLM (M=48)
    xedeek_l0::W4a16Kernels::new(&catalog)
        .w4a16_linear(
            rt.compute().unwrap(),
            x_addr,
            qw_addr,
            sc_addr,
            y_addr,
            M_MAX as i32,
            N as i32,
            K as i32,
            None,
            None,
            &[],
        )
        .unwrap();
    rt.compute().unwrap().synchronize().unwrap();
    let got_pf = f16_bytes_to_f32_vec(&download_d2h_arena(
        &mut rt,
        &arena,
        d_y,
        &mut stage,
        M_MAX * N * 2,
    ));
    let exp_pf = ref_w4a16_linear(&x_f16, &qw, &sc, M_MAX, N, K, None);
    let cos_pf = cosine_sim_f32(&got_pf, &exp_pf);
    let err_pf = max_abs_err_f32(&got_pf, &exp_pf);
    eprintln!("Family 1 w4a16_linear prefill_slm (M={M_MAX}, N={N}, K={K}): cos={cos_pf:.7}, max_err={err_pf:.4e}");
    assert!(cos_pf >= 0.99999 && err_pf <= 0.05);

    rt.enter_idle().unwrap();
}

#[test]
#[ignore = "requires live Intel Arc A770 and compiled kernel objects"]
fn live_a770_family2_moe_w3a16_gate_up_and_w4a16_down() {
    let ctx = L0Context::new().expect("L0Context::new");
    let catalog = KernelCatalog::load_from_dir(&ctx, kernels_dir()).expect("KernelCatalog");

    const HIDDEN: usize = 256;
    const INTER: usize = 128;
    const NUM_SLOTS: usize = 2;
    const NUM_EXPERTS: usize = 8;
    const TOP_K: usize = 3;

    let x_f16: Vec<f16> = (0..HIDDEN).map(|i| det_f16(i + 11, 0.7)).collect();
    let res_f16: Vec<f16> = (0..HIDDEN).map(|i| det_f16(i + 99, 0.4)).collect();

    let mut gu_qws = Vec::new();
    let mut gu_scs = Vec::new();
    let mut dn_qws = Vec::new();
    let mut dn_scs = Vec::new();
    for s in 0..NUM_SLOTS {
        let g_w: Vec<f32> = (0..INTER * HIDDEN)
            .map(|i| det_f32(s * 100_000 + i, 0.3))
            .collect();
        let u_w: Vec<f32> = (0..INTER * HIDDEN)
            .map(|i| det_f32(s * 100_000 + 50_000 + i, 0.3))
            .collect();
        let (gu_qw, gu_sc) = pack_interleaved_gate_up_w3a16(&g_w, &u_w, INTER, HIDDEN);
        let d_w: Vec<f32> = (0..HIDDEN * INTER)
            .map(|i| det_f32(s * 100_000 + 80_000 + i, 0.25))
            .collect();
        let (dn_qw, dn_sc) = quantize_pack_w4a16_g128(&d_w, HIDDEN, INTER);
        gu_qws.push(gu_qw);
        gu_scs.push(gu_sc);
        dn_qws.push(dn_qw);
        dn_scs.push(dn_sc);
    }

    let flat_gu_qw: Vec<u32> = gu_qws.iter().flatten().copied().collect();
    let flat_gu_sc: Vec<f16> = gu_scs.iter().flatten().copied().collect();
    let flat_dn_qw: Vec<u32> = dn_qws.iter().flatten().copied().collect();
    let flat_dn_sc: Vec<f16> = dn_scs.iter().flatten().copied().collect();

    // Expert 2 -> slot 1, Expert 5 -> -1 (cold), Expert 7 -> slot 0
    let slot_table: Vec<i16> = vec![-1, -1, 1, -1, -1, -1, -1, 0];
    let routed_ids: Vec<i32> = vec![2, 5, 7];
    let routed_wts: Vec<f32> = vec![0.45, 0.20, 0.35];

    let mut arena = DeviceArena::for_device(&ctx);
    let d_x = arena.reserve(HIDDEN * 2).unwrap();
    let d_res = arena.reserve(HIDDEN * 2).unwrap();
    let d_gu_qw = arena.reserve(flat_gu_qw.len() * 4).unwrap();
    let d_gu_sc = arena.reserve(flat_gu_sc.len() * 2).unwrap();
    let d_dn_qw = arena.reserve(flat_dn_qw.len() * 4).unwrap();
    let d_dn_sc = arena.reserve(flat_dn_sc.len() * 2).unwrap();
    let d_slot_tbl = arena.reserve(NUM_EXPERTS * 2).unwrap();
    let d_routed_ids = arena.reserve(TOP_K * 4).unwrap();
    let d_routed_wts = arena.reserve(TOP_K * 4).unwrap();
    let d_hot_slots = arena.reserve(TOP_K * 4).unwrap();
    let d_hot_wts = arena.reserve(TOP_K * 4).unwrap();
    let d_hot_cnt = arena.reserve(4).unwrap();
    let d_out_mid = arena.reserve(TOP_K * INTER * 2).unwrap();
    let d_y = arena.reserve(HIDDEN * 2).unwrap();
    arena.materialize(&ctx).unwrap();

    let mut stage = PinnedHostBuffer::alloc_aligned(&ctx, flat_gu_qw.len() * 4).unwrap();
    let mut rt = L0Runtime::new(ctx);
    upload_h2d_arena(
        &mut rt,
        &mut arena,
        d_x,
        &mut stage,
        &f16_slice_to_bytes(&x_f16),
    );
    upload_h2d_arena(
        &mut rt,
        &mut arena,
        d_res,
        &mut stage,
        &f16_slice_to_bytes(&res_f16),
    );
    upload_h2d_arena(
        &mut rt,
        &mut arena,
        d_gu_qw,
        &mut stage,
        &u32_slice_to_bytes(&flat_gu_qw),
    );
    upload_h2d_arena(
        &mut rt,
        &mut arena,
        d_gu_sc,
        &mut stage,
        &f16_slice_to_bytes(&flat_gu_sc),
    );
    upload_h2d_arena(
        &mut rt,
        &mut arena,
        d_dn_qw,
        &mut stage,
        &u32_slice_to_bytes(&flat_dn_qw),
    );
    upload_h2d_arena(
        &mut rt,
        &mut arena,
        d_dn_sc,
        &mut stage,
        &f16_slice_to_bytes(&flat_dn_sc),
    );
    upload_h2d_arena(
        &mut rt,
        &mut arena,
        d_slot_tbl,
        &mut stage,
        &i16_slice_to_bytes(&slot_table),
    );
    upload_h2d_arena(
        &mut rt,
        &mut arena,
        d_routed_ids,
        &mut stage,
        &i32_slice_to_bytes(&routed_ids),
    );
    upload_h2d_arena(
        &mut rt,
        &mut arena,
        d_routed_wts,
        &mut stage,
        &f32_slice_to_bytes(&routed_wts),
    );

    let compute = rt.compute().unwrap();
    xedeek_l0::MoeKernels::new(&catalog)
        .moe_build_hot_pack_dev(
            compute,
            arena.device_addr(d_routed_ids).unwrap(),
            arena.device_addr(d_routed_wts).unwrap(),
            None,
            arena.device_addr(d_slot_tbl).unwrap(),
            arena.device_addr(d_hot_slots).unwrap(),
            arena.device_addr(d_hot_wts).unwrap(),
            Some(arena.device_addr(d_hot_cnt).unwrap()),
            TOP_K as i32,
            None,
            &[],
        )
        .unwrap();
    xedeek_l0::MoeKernels::new(&catalog)
        .moe_w3a16_gate_up_swiglu(
            compute,
            arena.device_addr(d_x).unwrap(),
            arena.device_addr(d_gu_qw).unwrap(),
            arena.device_addr(d_gu_sc).unwrap(),
            arena.device_addr(d_hot_slots).unwrap(),
            arena.device_addr(d_out_mid).unwrap(),
            TOP_K as i32,
            INTER as i32,
            HIDDEN as i32,
            0.0,
            0.0,
            0,
            None,
            &[],
        )
        .unwrap();
    xedeek_l0::MoeKernels::new(&catalog)
        .moe_w4a16_down_accum(
            compute,
            arena.device_addr(d_out_mid).unwrap(),
            arena.device_addr(d_dn_qw).unwrap(),
            arena.device_addr(d_dn_sc).unwrap(),
            arena.device_addr(d_hot_slots).unwrap(),
            arena.device_addr(d_hot_wts).unwrap(),
            arena.device_addr(d_y).unwrap(),
            TOP_K as i32,
            HIDDEN as i32,
            INTER as i32,
            Some(arena.device_addr(d_res).unwrap()),
            0,
            None,
            &[],
        )
        .unwrap();
    compute.synchronize().unwrap();

    let hot_cnt = bytes_to_i32_vec(&download_d2h_arena(
        &mut rt, &arena, d_hot_cnt, &mut stage, 4,
    ));
    let hot_slots = bytes_to_i32_vec(&download_d2h_arena(
        &mut rt,
        &arena,
        d_hot_slots,
        &mut stage,
        TOP_K * 4,
    ));
    let hot_wts = bytes_to_f32_vec(&download_d2h_arena(
        &mut rt,
        &arena,
        d_hot_wts,
        &mut stage,
        TOP_K * 4,
    ));
    assert_eq!(hot_cnt, vec![2]);
    assert_eq!(hot_slots, vec![1, 0, -1]);
    assert_eq!(hot_wts, vec![0.45, 0.35, 0.0]);

    let got = f16_bytes_to_f32_vec(&download_d2h_arena(
        &mut rt,
        &arena,
        d_y,
        &mut stage,
        HIDDEN * 2,
    ));
    let exp = ref_moe_w3gu_w4dn_m1(
        &x_f16,
        &[1, 0, -1],
        &[0.45, 0.35, 0.0],
        &gu_qws,
        &gu_scs,
        &dn_qws,
        &dn_scs,
        &res_f16,
        HIDDEN,
        INTER,
    );
    let cos = cosine_sim_f32(&got, &exp);
    let err = max_abs_err_f32(&got, &exp);
    eprintln!("Family 2 MoE W3A16_GU + W4A16_DN (H={HIDDEN}, inter={INTER}, hot=2/3): cos={cos:.7}, max_err={err:.4e}");
    assert!(cos >= 0.9999 && err <= 0.05);

    rt.enter_idle().unwrap();
}

#[test]
#[ignore = "requires live Intel Arc A770 and compiled kernel objects"]
fn live_a770_family3_dhc4_fused_2k() {
    let ctx = L0Context::new().expect("L0Context::new");
    let catalog = KernelCatalog::load_from_dir(&ctx, kernels_dir()).expect("KernelCatalog");

    const HIDDEN: usize = 2560;
    const LOWRANK: usize = 320;
    const UP_K_PAD: usize = 384;
    const M: usize = 3;
    const EPS: f32 = 1e-6;

    let x_hc: Vec<f16> = (0..M * 4 * HIDDEN).map(|i| det_f16(i + 5, 1.2)).collect();
    let hc_norm_w: Vec<f32> = (0..4 * HIDDEN)
        .map(|i| 0.8 + det_f32(i + 13, 0.3))
        .collect();
    let inject_w: Vec<f16> = (0..4 * 4 * HIDDEN).map(|i| det_f16(i + 29, 0.05)).collect();
    let down_f32: Vec<f32> = (0..LOWRANK * 4 * HIDDEN)
        .map(|i| det_f32(i + 41, 0.04))
        .collect();
    let up_f32: Vec<f32> = (0..4 * HIDDEN * UP_K_PAD)
        .map(|i| det_f32(i + 71, 0.08))
        .collect();
    let (down_qw, down_sc) = quantize_pack_w4a16_g128(&down_f32, LOWRANK, 4 * HIDDEN);
    let (up_qw, up_sc) = quantize_pack_w4a16_g128(&up_f32, 4 * HIDDEN, UP_K_PAD);

    let mut arena = DeviceArena::for_device(&ctx);
    let d_x_hc = arena.reserve(x_hc.len() * 2).unwrap();
    let d_norm_w = arena.reserve(hc_norm_w.len() * 4).unwrap();
    let d_inj_w = arena.reserve(inject_w.len() * 2).unwrap();
    let d_dn_qw = arena.reserve(down_qw.len() * 4).unwrap();
    let d_dn_sc = arena.reserve(down_sc.len() * 2).unwrap();
    let d_up_qw = arena.reserve(up_qw.len() * 4).unwrap();
    let d_up_sc = arena.reserve(up_sc.len() * 2).unwrap();
    let d_normed = arena.reserve(M * 4 * HIDDEN * 2).unwrap();
    let d_mid_pad = arena.reserve(M * UP_K_PAD * 2).unwrap();
    let d_out_mixed = arena.reserve(M * HIDDEN * 2).unwrap();
    let d_out_post = arena.reserve(M * 4 * 4).unwrap();
    arena.materialize(&ctx).unwrap();

    let max_bytes = (down_qw.len() * 4).max(up_qw.len() * 4);
    let mut stage = PinnedHostBuffer::alloc_aligned(&ctx, max_bytes).unwrap();
    let mut rt = L0Runtime::new(ctx);
    upload_h2d_arena(
        &mut rt,
        &mut arena,
        d_x_hc,
        &mut stage,
        &f16_slice_to_bytes(&x_hc),
    );
    upload_h2d_arena(
        &mut rt,
        &mut arena,
        d_norm_w,
        &mut stage,
        &f32_slice_to_bytes(&hc_norm_w),
    );
    upload_h2d_arena(
        &mut rt,
        &mut arena,
        d_inj_w,
        &mut stage,
        &f16_slice_to_bytes(&inject_w),
    );
    upload_h2d_arena(
        &mut rt,
        &mut arena,
        d_dn_qw,
        &mut stage,
        &u32_slice_to_bytes(&down_qw),
    );
    upload_h2d_arena(
        &mut rt,
        &mut arena,
        d_dn_sc,
        &mut stage,
        &f16_slice_to_bytes(&down_sc),
    );
    upload_h2d_arena(
        &mut rt,
        &mut arena,
        d_up_qw,
        &mut stage,
        &u32_slice_to_bytes(&up_qw),
    );
    upload_h2d_arena(
        &mut rt,
        &mut arena,
        d_up_sc,
        &mut stage,
        &f16_slice_to_bytes(&up_sc),
    );

    for m in [1usize, M] {
        xedeek_l0::MiscKernels::new(&catalog)
            .dhc4_fused_2k(
                rt.compute().unwrap(),
                &xedeek_l0::DhcFused2kArgs {
                    format: xedeek_l0::DhcWeightFormat::W4A16,
                    x_hc: arena.device_addr(d_x_hc).unwrap(),
                    hc_norm_w: arena.device_addr(d_norm_w).unwrap(),
                    inject_w_f16: Some(arena.device_addr(d_inj_w).unwrap()),
                    down_w: arena.device_addr(d_dn_qw).unwrap(),
                    down_s: arena.device_addr(d_dn_sc).unwrap(),
                    up_w: arena.device_addr(d_up_qw).unwrap(),
                    up_s: arena.device_addr(d_up_sc).unwrap(),
                    hc_normed_scratch: arena.device_addr(d_normed).unwrap(),
                    hc_mid_pad_scratch: arena.device_addr(d_mid_pad).unwrap(),
                    out_mixed: arena.device_addr(d_out_mixed).unwrap(),
                    out_post: Some(arena.device_addr(d_out_post).unwrap()),
                    hidden: HIDDEN as i32,
                    lowrank: LOWRANK as i32,
                    up_k_pad: UP_K_PAD as i32,
                    eps: EPS,
                    m: m as i32,
                    prev_block_out: None,
                    prev_h_post: None,
                    x_hc_injected_out: None,
                },
                None,
                &[],
            )
            .unwrap();
        rt.compute().unwrap().synchronize().unwrap();

        let got_mixed = f16_bytes_to_f32_vec(&download_d2h_arena(
            &mut rt,
            &arena,
            d_out_mixed,
            &mut stage,
            m * HIDDEN * 2,
        ));
        let got_post = bytes_to_f32_vec(&download_d2h_arena(
            &mut rt,
            &arena,
            d_out_post,
            &mut stage,
            m * 4 * 4,
        ));
        let (exp_mixed, exp_post) = ref_dhc4_2k(
            &x_hc[..m * 4 * HIDDEN],
            &hc_norm_w,
            &inject_w,
            &down_qw,
            &down_sc,
            &up_qw,
            &up_sc,
            m,
            HIDDEN,
            LOWRANK,
            UP_K_PAD,
            EPS,
        );
        let cos_m = cosine_sim_f32(&got_mixed, &exp_mixed);
        let err_m = max_abs_err_f32(&got_mixed, &exp_mixed);
        let err_p = max_abs_err_f32(&got_post, &exp_post);
        eprintln!("Family 3 dhc4_fused_2k (M={m}, H={HIDDEN}, lr={LOWRANK}): cos_mixed={cos_m:.7}, err_mixed={err_m:.4e}, err_post={err_p:.4e}");
        assert!(cos_m >= 0.9999 && err_m <= 0.02 && err_p <= 0.01);
    }

    rt.enter_idle().unwrap();
}

#[test]
#[ignore = "requires live Intel Arc A770 and compiled kernel objects"]
fn live_a770_family4_gdn_conv1d_and_recurrent() {
    let ctx = L0Context::new().expect("L0Context::new");
    let catalog = KernelCatalog::load_from_dir(&ctx, kernels_dir()).expect("KernelCatalog");

    const NK: usize = 4;
    const NV: usize = 12;
    const HEAD_DIM: usize = 128;
    const Q_DIM: usize = NK * HEAD_DIM;
    const V_DIM: usize = NV * HEAD_DIM;
    const CHANNELS: usize = 2 * Q_DIM + V_DIM; // 2560
    const EPS: f32 = 1e-6;
    const Q_SCALE: f32 = 0.088_388_35;

    let conv_w: Vec<f32> = (0..4 * CHANNELS).map(|i| det_f32(i + 3, 0.4)).collect();
    let conv_bias: Vec<f32> = (0..CHANNELS).map(|i| det_f32(i + 17, 0.2)).collect();
    let mut conv_state_ref: Vec<f16> = (0..4 * CHANNELS).map(|i| det_f16(i + 31, 0.5)).collect();
    let a_log: Vec<f32> = (0..NV).map(|i| -0.5 + det_f32(i, 0.3)).collect();
    let dt_bias: Vec<f32> = (0..NV).map(|i| det_f32(i + 7, 0.5)).collect();
    let norm_w: Vec<f32> = (0..HEAD_DIM).map(|i| 0.9 + det_f32(i + 19, 0.2)).collect();
    let mut rec_state_ref: Vec<f32> = (0..NV * HEAD_DIM * HEAD_DIM)
        .map(|i| det_f32(i + 43, 0.05))
        .collect();

    let mut arena = DeviceArena::for_device(&ctx);
    let d_qkv_in = arena.reserve(4 * CHANNELS * 2).unwrap();
    let d_conv_w = arena.reserve(conv_w.len() * 4).unwrap();
    let d_conv_b = arena.reserve(conv_bias.len() * 4).unwrap();
    let d_conv_st = arena.reserve(conv_state_ref.len() * 2).unwrap();
    let d_qkv_conv = arena.reserve(4 * CHANNELS * 2).unwrap();
    let d_z = arena.reserve(4 * V_DIM * 2).unwrap();
    let d_a = arena.reserve(4 * NV * 2).unwrap();
    let d_b = arena.reserve(4 * NV * 2).unwrap();
    let d_a_log = arena.reserve(NV * 4).unwrap();
    let d_dt_bias = arena.reserve(NV * 4).unwrap();
    let d_norm_w = arena.reserve(HEAD_DIM * 4).unwrap();
    let d_rec_st = arena.reserve(rec_state_ref.len() * 4).unwrap();
    let d_out = arena.reserve(4 * V_DIM * 2).unwrap();
    arena.materialize(&ctx).unwrap();

    let mut stage = PinnedHostBuffer::alloc_aligned(&ctx, rec_state_ref.len() * 4).unwrap();
    let mut rt = L0Runtime::new(ctx);
    upload_h2d_arena(
        &mut rt,
        &mut arena,
        d_conv_w,
        &mut stage,
        &f32_slice_to_bytes(&conv_w),
    );
    upload_h2d_arena(
        &mut rt,
        &mut arena,
        d_conv_b,
        &mut stage,
        &f32_slice_to_bytes(&conv_bias),
    );
    upload_h2d_arena(
        &mut rt,
        &mut arena,
        d_conv_st,
        &mut stage,
        &f16_slice_to_bytes(&conv_state_ref),
    );
    upload_h2d_arena(
        &mut rt,
        &mut arena,
        d_a_log,
        &mut stage,
        &f32_slice_to_bytes(&a_log),
    );
    upload_h2d_arena(
        &mut rt,
        &mut arena,
        d_dt_bias,
        &mut stage,
        &f32_slice_to_bytes(&dt_bias),
    );
    upload_h2d_arena(
        &mut rt,
        &mut arena,
        d_norm_w,
        &mut stage,
        &f32_slice_to_bytes(&norm_w),
    );
    upload_h2d_arena(
        &mut rt,
        &mut arena,
        d_rec_st,
        &mut stage,
        &f32_slice_to_bytes(&rec_state_ref),
    );

    // Step A: M=1 decode at ring_pos=2, then Step B: M=3 verify at ring_pos=3
    let mut ring_pos = 2i32;
    for m in [1usize, 3usize] {
        let qkv_in: Vec<f16> = (0..m * CHANNELS)
            .map(|i| det_f16(i + ring_pos as usize * 1000, 0.8))
            .collect();
        let z: Vec<f16> = (0..m * V_DIM).map(|i| det_f16(i + 200, 1.0)).collect();
        let a: Vec<f16> = (0..m * NV).map(|i| det_f16(i + 300, 0.6)).collect();
        let b: Vec<f16> = (0..m * NV).map(|i| det_f16(i + 400, 0.6)).collect();
        upload_h2d_arena(
            &mut rt,
            &mut arena,
            d_qkv_in,
            &mut stage,
            &f16_slice_to_bytes(&qkv_in),
        );
        upload_h2d_arena(
            &mut rt,
            &mut arena,
            d_z,
            &mut stage,
            &f16_slice_to_bytes(&z),
        );
        upload_h2d_arena(
            &mut rt,
            &mut arena,
            d_a,
            &mut stage,
            &f16_slice_to_bytes(&a),
        );
        upload_h2d_arena(
            &mut rt,
            &mut arena,
            d_b,
            &mut stage,
            &f16_slice_to_bytes(&b),
        );

        let compute = rt.compute().unwrap();
        xedeek_l0::GdnKernels::new(&catalog)
            .gdn_conv1d_silu(
                compute,
                arena.device_addr(d_qkv_in).unwrap(),
                arena.device_addr(d_conv_w).unwrap(),
                Some(arena.device_addr(d_conv_b).unwrap()),
                arena.device_addr(d_conv_st).unwrap(),
                arena.device_addr(d_qkv_conv).unwrap(),
                m as i32,
                CHANNELS as i32,
                ring_pos,
                None,
                None,
                &[],
            )
            .unwrap();
        xedeek_l0::GdnKernels::new(&catalog)
            .gdn_recurrent_step(
                compute,
                arena.device_addr(d_qkv_conv).unwrap(),
                Some(arena.device_addr(d_z).unwrap()),
                arena.device_addr(d_a).unwrap(),
                arena.device_addr(d_b).unwrap(),
                arena.device_addr(d_a_log).unwrap(),
                arena.device_addr(d_dt_bias).unwrap(),
                arena.device_addr(d_norm_w).unwrap(),
                arena.device_addr(d_rec_st).unwrap(),
                arena.device_addr(d_out).unwrap(),
                m as i32,
                NK as i32,
                NV as i32,
                EPS,
                Q_SCALE,
                AttnGateType::Sigmoid,
                None,
                &[],
            )
            .unwrap();
        compute.synchronize().unwrap();

        let got_conv = f16_bytes_to_f32_vec(&download_d2h_arena(
            &mut rt,
            &arena,
            d_qkv_conv,
            &mut stage,
            m * CHANNELS * 2,
        ));
        let got_out = f16_bytes_to_f32_vec(&download_d2h_arena(
            &mut rt,
            &arena,
            d_out,
            &mut stage,
            m * V_DIM * 2,
        ));
        let (exp_conv, exp_out) = ref_gdn_conv1d_and_recurrent(
            &qkv_in,
            &conv_w,
            &conv_bias,
            &mut conv_state_ref,
            &z,
            &a,
            &b,
            &a_log,
            &dt_bias,
            &norm_w,
            &mut rec_state_ref,
            m,
            NK,
            NV,
            ring_pos,
            EPS,
            Q_SCALE,
        );
        let cos_c = cosine_sim_f32(&got_conv, &exp_conv);
        let cos_o = cosine_sim_f32(&got_out, &exp_out);
        let err_o = max_abs_err_f32(&got_out, &exp_out);
        eprintln!("Family 4 GDN conv1d+recurrent (M={m}, nk={NK}, nv={NV}): cos_conv={cos_c:.7}, cos_out={cos_o:.7}, err_out={err_o:.4e}");
        assert!(cos_c >= 0.99999 && cos_o >= 0.9999 && err_o <= 0.01);

        ring_pos = (ring_pos + m as i32) & 3;
    }

    rt.enter_idle().unwrap();
}

#[test]
#[ignore = "requires live Intel Arc A770 and compiled kernel objects"]
fn live_a770_family5_qwen38_qknorm_prope_and_gqa_decode() {
    let ctx = L0Context::new().expect("L0Context::new");
    let catalog = KernelCatalog::load_from_dir(&ctx, kernels_dir()).expect("KernelCatalog");

    const N_HEADS: usize = 24;
    const N_KV_HEADS: usize = 2;
    const HEAD_DIM: usize = 256;
    const PAGE_TOKENS: usize = 64;
    const NUM_PAGES: usize = 2;
    const PREFILL_M: usize = 5;
    const SEQ_LEN: usize = PREFILL_M + 1; // 6 tokens total (5 prefill + 1 decode)
    const Q_DIM: usize = N_HEADS * HEAD_DIM;
    const KV_DIM: usize = N_KV_HEADS * HEAD_DIM;
    const QKV_DIM: usize = Q_DIM + 2 * KV_DIM;
    const EPS: f32 = 1e-6;

    let qkv_seq: Vec<f16> = (0..SEQ_LEN * QKV_DIM)
        .map(|i| det_f16(i + 9, 1.1))
        .collect();
    let attn_gate_decode: Vec<f16> = (0..Q_DIM).map(|i| det_f16(i + 777, 1.5)).collect();
    let q_norm: Vec<f32> = (0..HEAD_DIM).map(|i| 0.8 + det_f32(i, 0.3)).collect();
    let k_norm: Vec<f32> = (0..HEAD_DIM).map(|i| 0.9 + det_f32(i + 50, 0.3)).collect();
    let rope_cos: Vec<f32> = (0..SEQ_LEN * 32).map(|i| (i as f32 * 0.07).cos()).collect();
    let rope_sin: Vec<f32> = (0..SEQ_LEN * 32).map(|i| (i as f32 * 0.07).sin()).collect();
    let page_table: Vec<i32> = vec![1, 0]; // non-identity page order to prove page_table lookup!

    let kv_page_elems = NUM_PAGES * N_KV_HEADS * PAGE_TOKENS * HEAD_DIM;
    let kv_scale_elems = NUM_PAGES * N_KV_HEADS * PAGE_TOKENS;

    let mut arena = DeviceArena::for_device(&ctx);
    let d_qkv = arena.reserve(SEQ_LEN * QKV_DIM * 2).unwrap();
    let d_gate = arena.reserve(Q_DIM * 2).unwrap();
    let d_q_norm = arena.reserve(HEAD_DIM * 4).unwrap();
    let d_k_norm = arena.reserve(HEAD_DIM * 4).unwrap();
    let d_cos = arena.reserve(rope_cos.len() * 4).unwrap();
    let d_sin = arena.reserve(rope_sin.len() * 4).unwrap();
    let d_pt = arena.reserve(page_table.len() * 4).unwrap();
    let d_q_rot = arena.reserve(PREFILL_M * Q_DIM * 2).unwrap();
    let d_k_pages = arena.reserve(kv_page_elems).unwrap();
    let d_k_scales = arena.reserve(kv_scale_elems * 2).unwrap();
    let d_v_pages = arena.reserve(kv_page_elems).unwrap();
    let d_v_scales = arena.reserve(kv_scale_elems * 2).unwrap();
    let d_attn_out = arena.reserve(Q_DIM * 2).unwrap();
    arena.materialize(&ctx).unwrap();

    let mut stage = PinnedHostBuffer::alloc_aligned(&ctx, SEQ_LEN * QKV_DIM * 2).unwrap();
    let mut rt = L0Runtime::new(ctx);
    upload_h2d_arena(
        &mut rt,
        &mut arena,
        d_qkv,
        &mut stage,
        &f16_slice_to_bytes(&qkv_seq),
    );
    upload_h2d_arena(
        &mut rt,
        &mut arena,
        d_gate,
        &mut stage,
        &f16_slice_to_bytes(&attn_gate_decode),
    );
    upload_h2d_arena(
        &mut rt,
        &mut arena,
        d_q_norm,
        &mut stage,
        &f32_slice_to_bytes(&q_norm),
    );
    upload_h2d_arena(
        &mut rt,
        &mut arena,
        d_k_norm,
        &mut stage,
        &f32_slice_to_bytes(&k_norm),
    );
    upload_h2d_arena(
        &mut rt,
        &mut arena,
        d_cos,
        &mut stage,
        &f32_slice_to_bytes(&rope_cos),
    );
    upload_h2d_arena(
        &mut rt,
        &mut arena,
        d_sin,
        &mut stage,
        &f32_slice_to_bytes(&rope_sin),
    );
    upload_h2d_arena(
        &mut rt,
        &mut arena,
        d_pt,
        &mut stage,
        &i32_slice_to_bytes(&page_table),
    );

    let compute = rt.compute().unwrap();
    // 1. Write 5 prefill tokens [0..5) into INT8 paged KV cache
    xedeek_l0::AttnKernels::new(&catalog)
        .qknorm_prope_kvwrite(
            compute,
            arena.device_addr(d_qkv).unwrap(),
            Some(arena.device_addr(d_q_norm).unwrap()),
            Some(arena.device_addr(d_k_norm).unwrap()),
            arena.device_addr(d_cos).unwrap(),
            arena.device_addr(d_sin).unwrap(),
            arena.device_addr(d_q_rot).unwrap(),
            arena.device_addr(d_k_pages).unwrap(),
            arena.device_addr(d_k_scales).unwrap(),
            arena.device_addr(d_v_pages).unwrap(),
            arena.device_addr(d_v_scales).unwrap(),
            arena.device_addr(d_pt).unwrap(),
            PREFILL_M as i32,
            0,
            None,
            N_HEADS as i32,
            N_KV_HEADS as i32,
            EPS,
            None,
            &[],
        )
        .unwrap();
    // 2. Write 6th token (pos=5) and run GQA decode over seq_len=6
    let qkv_tok5_addr = arena.device_addr(d_qkv).unwrap() + (PREFILL_M * QKV_DIM * 2) as u64;
    xedeek_l0::AttnKernels::new(&catalog)
        .qknorm_prope_kvwrite(
            compute,
            qkv_tok5_addr,
            Some(arena.device_addr(d_q_norm).unwrap()),
            Some(arena.device_addr(d_k_norm).unwrap()),
            arena.device_addr(d_cos).unwrap(),
            arena.device_addr(d_sin).unwrap(),
            arena.device_addr(d_q_rot).unwrap(),
            arena.device_addr(d_k_pages).unwrap(),
            arena.device_addr(d_k_scales).unwrap(),
            arena.device_addr(d_v_pages).unwrap(),
            arena.device_addr(d_v_scales).unwrap(),
            arena.device_addr(d_pt).unwrap(),
            1,
            PREFILL_M as i32,
            None,
            N_HEADS as i32,
            N_KV_HEADS as i32,
            EPS,
            None,
            &[],
        )
        .unwrap();
    xedeek_l0::AttnKernels::new(&catalog)
        .gqa_decode_256(
            compute,
            arena.device_addr(d_q_rot).unwrap(),
            Some(arena.device_addr(d_gate).unwrap()),
            arena.device_addr(d_k_pages).unwrap(),
            arena.device_addr(d_k_scales).unwrap(),
            arena.device_addr(d_v_pages).unwrap(),
            arena.device_addr(d_v_scales).unwrap(),
            arena.device_addr(d_pt).unwrap(),
            arena.device_addr(d_attn_out).unwrap(),
            1,
            PREFILL_M as i32,
            None,
            N_HEADS as i32,
            N_KV_HEADS as i32,
            AttnGateType::Sigmoid,
            None,
            &[],
        )
        .unwrap();
    compute.synchronize().unwrap();

    let got = f16_bytes_to_f32_vec(&download_d2h_arena(
        &mut rt,
        &arena,
        d_attn_out,
        &mut stage,
        Q_DIM * 2,
    ));
    let exp = ref_qwen38_qknorm_prope_and_gqa_decode(
        &qkv_seq,
        &attn_gate_decode,
        &q_norm,
        &k_norm,
        &rope_cos,
        &rope_sin,
        SEQ_LEN,
        N_HEADS,
        N_KV_HEADS,
        EPS,
    );
    let cos = cosine_sim_f32(&got, &exp);
    let err = max_abs_err_f32(&got, &exp);
    eprintln!("Family 5 Qwen3.8 QKNorm+pRoPE+KVWrite + GQA_decode_256 (24Q/2KV, seq={SEQ_LEN}): cos={cos:.7}, max_err={err:.4e}");
    assert!(cos >= 0.9999 && err <= 0.02);

    rt.enter_idle().unwrap();
}

#[test]
#[ignore = "requires live Intel Arc A770 and compiled kernel objects"]
fn live_a770_q8_g128_linear_f16() {
    let ctx = L0Context::new().expect("L0Context::new");
    let catalog = KernelCatalog::load_from_dir(&ctx, kernels_dir()).expect("KernelCatalog");

    let mut rt = L0Runtime::new(ctx);
    for (n, k, m, split_k) in [
        (256usize, 8192usize, 1usize, 8i32),
        (8192, 256, 2, 2),
        (256, 2048, 2, 8),
        (256, 2048, 4, 8),
    ] {
        let x: Vec<f16> = (0..m * k).map(|i| det_f16(i + 11, 0.8)).collect();
        let w_f32: Vec<f32> = (0..n * k).map(|i| det_f32(i + 23, 0.05)).collect();
        let num_nt = n / 16;
        let num_kg = k / 128;
        let mut qw = vec![0u32; num_nt * num_kg * 32 * 16];
        let mut sc = vec![f16::ZERO; num_nt * num_kg * 16];
        for row_n in 0..n {
            let nt = row_n / 16;
            let tn = row_n % 16;
            for kg in 0..num_kg {
                let mut max_a = 0.0f32;
                for i in 0..128 {
                    max_a = max_a.max(w_f32[row_n * k + kg * 128 + i].abs());
                }
                let sf16 = f16::from_f32(max_a / 127.0);
                let sf32 = sf16.to_f32();
                let inv = if sf32 > 0.0 { 1.0 / sf32 } else { 0.0 };
                sc[(nt * num_kg + kg) * 16 + tn] = sf16;
                for sub in 0..32 {
                    let mut p = 0u32;
                    for b in 0..4 {
                        let q = (w_f32[row_n * k + kg * 128 + sub * 4 + b] * inv)
                            .round()
                            .clamp(-127.0, 127.0) as i8;
                        p |= u32::from(q as u8) << (b * 8);
                    }
                    qw[((nt * num_kg + kg) * 32 + sub) * 16 + tn] = p;
                }
            }
        }

        let mut arena = DeviceArena::for_device(rt.context());
        let d_x = arena.reserve(x.len() * 2).unwrap();
        let d_qw = arena.reserve(qw.len() * 4).unwrap();
        let d_sc = arena.reserve(sc.len() * 2).unwrap();
        let d_out = arena.reserve(m * n * 2).unwrap();
        arena.materialize(rt.context()).unwrap();

        let max_b = (qw.len() * 4).max(x.len() * 2).max(m * n * 2);
        let mut stage = PinnedHostBuffer::alloc_aligned(rt.context(), max_b).unwrap();
        upload_h2d_arena(
            &mut rt,
            &mut arena,
            d_x,
            &mut stage,
            &f16_slice_to_bytes(&x),
        );
        upload_h2d_arena(
            &mut rt,
            &mut arena,
            d_qw,
            &mut stage,
            &u32_slice_to_bytes(&qw),
        );
        upload_h2d_arena(
            &mut rt,
            &mut arena,
            d_sc,
            &mut stage,
            &f16_slice_to_bytes(&sc),
        );

        xedeek_l0::W4a16Kernels::new(&catalog)
            .q8_g128_linear_f16(
                rt.compute().unwrap(),
                arena.device_addr(d_x).unwrap(),
                arena.device_addr(d_qw).unwrap(),
                arena.device_addr(d_sc).unwrap(),
                arena.device_addr(d_out).unwrap(),
                m as i32,
                n as i32,
                k as i32,
                None,
                &[],
            )
            .unwrap();
        rt.compute().unwrap().synchronize().unwrap();

        let got = f16_bytes_to_f32_vec(&download_d2h_arena(
            &mut rt,
            &arena,
            d_out,
            &mut stage,
            m * n * 2,
        ));
        let mut exp = vec![0.0f32; m * n];
        for row_m in 0..m {
            for row_n in 0..n {
                let nt = row_n / 16;
                let tn = row_n % 16;
                let mut acc = 0.0f32;
                for kg in 0..num_kg {
                    let s = sc[(nt * num_kg + kg) * 16 + tn].to_f32();
                    let mut gacc = 0.0f32;
                    for sub in 0..32 {
                        let p = qw[((nt * num_kg + kg) * 32 + sub) * 16 + tn];
                        for b in 0..4 {
                            let wq = f32::from((p >> (b * 8)) as u8 as i8);
                            gacc += wq * x[row_m * k + kg * 128 + sub * 4 + b].to_f32();
                        }
                    }
                    acc += gacc * s;
                }
                exp[row_m * n + row_n] = acc;
            }
        }
        let cos = cosine_sim_f32(&got, &exp);
        let err = max_abs_err_f32(&got, &exp);
        eprintln!(
            "Q8_0 linear_f16 (M={m}, N={n}, K={k}, SK={split_k}): cos={cos:.7}, max_err={err:.4e}"
        );
        assert!(cos >= 0.99999 && err <= 0.02);
    }
    rt.enter_idle().unwrap();
}

#[test]
#[ignore = "requires live Intel Arc A770 and compiled kernel objects"]
fn live_a770_moe_w4a16_down_m2_hc_inject_parity() {
    let ctx = L0Context::new().expect("L0Context::new");
    let catalog = KernelCatalog::load_from_dir(&ctx, kernels_dir()).expect("KernelCatalog");
    let mut rt = L0Runtime::new(ctx);
    let mut arena = DeviceArena::for_device(rt.context());

    let hidden = 2048usize;
    let inter = 512usize;
    let num_slots = 6usize;
    let num_groups = 6usize;

    let mut all_qw = Vec::new();
    let mut all_sc = Vec::new();
    for s in 0..num_slots {
        let w: Vec<f32> = (0..hidden * inter)
            .map(|i| det_f32(12000 + s * 90000 + i, 0.04))
            .collect();
        let (qw, sc) = quantize_pack_w4a16_g128(&w, hidden, inter);
        all_qw.extend_from_slice(&qw);
        all_sc.extend_from_slice(&sc);
    }
    let sh_w: Vec<f32> = (0..hidden * inter)
        .map(|i| det_f32(990000 + i, 0.04))
        .collect();
    let (sh_qw, sh_sc) = quantize_pack_w4a16_g128(&sh_w, hidden, inter);

    // 2 tokens, 4 pairs each (8 pairs total); groups 0..1 shared across both tokens (cnt=2),
    // groups 2..5 single-token (cnt=1) covering both tok=0 and tok=1.
    let n_pairs = 8usize;
    let h_x_mid: Vec<f16> = (0..n_pairs * inter)
        .map(|i| det_f16(410000 + i, 0.25))
        .collect();
    let h_sh_mid: Vec<f16> = (0..2 * inter).map(|i| det_f16(420000 + i, 0.25)).collect();
    let h_xhc_init: Vec<f16> = (0..2 * 4 * hidden)
        .map(|i| det_f16(510000 + i, 0.3))
        .collect();
    let h_mlp_post: Vec<f32> = (0..2 * 4).map(|i| det_f32(710000 + i, 0.5) + 0.5).collect();
    let h_sh_post: Vec<f32> = (0..2 * 4).map(|i| det_f32(760000 + i, 0.4) + 0.3).collect();

    let h_group_slots: Vec<i32> = vec![0, 2, 1, 3, 4, 5];
    let h_group_cnt: Vec<i32> = vec![2, 2, 1, 1, 1, 1];
    let mut h_group_toks = vec![0i32; num_groups * 8];
    let mut h_group_pairs = vec![0i32; num_groups * 8];
    let mut h_group_wts = vec![0.0f32; num_groups * 8];
    // Group 0 (slot 0): tok0 pair0, tok1 pair4
    h_group_toks[0] = 0;
    h_group_toks[1] = 1;
    h_group_pairs[0] = 0;
    h_group_pairs[1] = 4;
    h_group_wts[0] = 0.30;
    h_group_wts[1] = 0.28;
    // Group 1 (slot 2): tok0 pair1, tok1 pair5
    h_group_toks[8] = 0;
    h_group_toks[9] = 1;
    h_group_pairs[8] = 1;
    h_group_pairs[9] = 5;
    h_group_wts[8] = 0.25;
    h_group_wts[9] = 0.22;
    // Group 2 (slot 1): tok0 pair2
    h_group_toks[16] = 0;
    h_group_pairs[16] = 2;
    h_group_wts[16] = 0.25;
    // Group 3 (slot 3): tok0 pair3
    h_group_toks[24] = 0;
    h_group_pairs[24] = 3;
    h_group_wts[24] = 0.20;
    // Group 4 (slot 4): tok1 pair6
    h_group_toks[32] = 1;
    h_group_pairs[32] = 6;
    h_group_wts[32] = 0.27;
    // Group 5 (slot 5): tok1 pair7
    h_group_toks[40] = 1;
    h_group_pairs[40] = 7;
    h_group_wts[40] = 0.23;

    let d_qw = arena.reserve(all_qw.len() * 4).unwrap();
    let d_sc = arena.reserve(all_sc.len() * 2).unwrap();
    let d_sh_qw = arena.reserve(sh_qw.len() * 4).unwrap();
    let d_sh_sc = arena.reserve(sh_sc.len() * 2).unwrap();
    let d_x_mid = arena.reserve(h_x_mid.len() * 2).unwrap();
    let d_sh_mid = arena.reserve(h_sh_mid.len() * 2).unwrap();
    let d_g_slots = arena.reserve(h_group_slots.len() * 4).unwrap();
    let d_g_cnt = arena.reserve(h_group_cnt.len() * 4).unwrap();
    let d_g_toks = arena.reserve(h_group_toks.len() * 4).unwrap();
    let d_g_pairs = arena.reserve(h_group_pairs.len() * 4).unwrap();
    let d_g_wts = arena.reserve(h_group_wts.len() * 4).unwrap();
    let d_xhc = arena.reserve(h_xhc_init.len() * 2).unwrap();
    let d_mlp_post = arena.reserve(h_mlp_post.len() * 4).unwrap();
    let d_sh_post = arena.reserve(h_sh_post.len() * 4).unwrap();
    arena.materialize(rt.context()).unwrap();
    let mut stage = PinnedHostBuffer::alloc_aligned(rt.context(), 32 * 1024 * 1024).unwrap();

    upload_h2d_arena(
        &mut rt,
        &mut arena,
        d_qw,
        &mut stage,
        &u32_slice_to_bytes(&all_qw),
    );
    upload_h2d_arena(
        &mut rt,
        &mut arena,
        d_sc,
        &mut stage,
        &f16_slice_to_bytes(&all_sc),
    );
    upload_h2d_arena(
        &mut rt,
        &mut arena,
        d_sh_qw,
        &mut stage,
        &u32_slice_to_bytes(&sh_qw),
    );
    upload_h2d_arena(
        &mut rt,
        &mut arena,
        d_sh_sc,
        &mut stage,
        &f16_slice_to_bytes(&sh_sc),
    );
    upload_h2d_arena(
        &mut rt,
        &mut arena,
        d_x_mid,
        &mut stage,
        &f16_slice_to_bytes(&h_x_mid),
    );
    upload_h2d_arena(
        &mut rt,
        &mut arena,
        d_sh_mid,
        &mut stage,
        &f16_slice_to_bytes(&h_sh_mid),
    );
    upload_h2d_arena(
        &mut rt,
        &mut arena,
        d_g_slots,
        &mut stage,
        &i32_slice_to_bytes(&h_group_slots),
    );
    upload_h2d_arena(
        &mut rt,
        &mut arena,
        d_g_cnt,
        &mut stage,
        &i32_slice_to_bytes(&h_group_cnt),
    );
    upload_h2d_arena(
        &mut rt,
        &mut arena,
        d_g_toks,
        &mut stage,
        &i32_slice_to_bytes(&h_group_toks),
    );
    upload_h2d_arena(
        &mut rt,
        &mut arena,
        d_g_pairs,
        &mut stage,
        &i32_slice_to_bytes(&h_group_pairs),
    );
    upload_h2d_arena(
        &mut rt,
        &mut arena,
        d_g_wts,
        &mut stage,
        &f32_slice_to_bytes(&h_group_wts),
    );
    upload_h2d_arena(
        &mut rt,
        &mut arena,
        d_mlp_post,
        &mut stage,
        &f32_slice_to_bytes(&h_mlp_post),
    );
    upload_h2d_arena(
        &mut rt,
        &mut arena,
        d_sh_post,
        &mut stage,
        &f32_slice_to_bytes(&h_sh_post),
    );
    upload_h2d_arena(
        &mut rt,
        &mut arena,
        d_xhc,
        &mut stage,
        &f16_slice_to_bytes(&h_xhc_init),
    );

    xedeek_l0::MoeKernels::new(&catalog)
        .moe_w4a16_down_m2_hc_inject(
            rt.compute().unwrap(),
            arena.device_addr(d_x_mid).unwrap(),
            arena.device_addr(d_qw).unwrap(),
            arena.device_addr(d_sc).unwrap(),
            arena.device_addr(d_g_slots).unwrap(),
            arena.device_addr(d_g_cnt).unwrap(),
            arena.device_addr(d_g_toks).unwrap(),
            arena.device_addr(d_g_pairs).unwrap(),
            arena.device_addr(d_g_wts).unwrap(),
            arena.device_addr(d_xhc).unwrap(),
            arena.device_addr(d_mlp_post).unwrap(),
            4,
            None,
            Some(arena.device_addr(d_sh_post).unwrap()),
            4,
            Some((
                arena.device_addr(d_sh_mid).unwrap(),
                arena.device_addr(d_sh_qw).unwrap(),
                arena.device_addr(d_sh_sc).unwrap(),
            )),
            num_groups as i32,
            hidden as i32,
            inter as i32,
            0,
            None,
            &[],
        )
        .unwrap();
    rt.compute().unwrap().synchronize().unwrap();

    let got = f16_bytes_to_f32_vec(&download_d2h_arena(
        &mut rt,
        &arena,
        d_xhc,
        &mut stage,
        h_xhc_init.len() * 2,
    ));

    // CPU reference using quantized W4A16 weights
    let qw_stride = (hidden * inter) / 8;
    let sc_stride = hidden * (inter / 128);
    let mut moe_ref = vec![0.0f32; 2 * hidden];
    for g in 0..num_groups {
        let slot = h_group_slots[g] as usize;
        let cnt = h_group_cnt[g] as usize;
        let slot_qw = &all_qw[slot * qw_stride..(slot + 1) * qw_stride];
        let slot_sc = &all_sc[slot * sc_stride..(slot + 1) * sc_stride];
        for p in 0..cnt {
            let tok = h_group_toks[g * 8 + p] as usize;
            let pid = h_group_pairs[g * 8 + p] as usize;
            let wt = h_group_wts[g * 8 + p];
            let x_row = &h_x_mid[pid * inter..(pid + 1) * inter];
            let y_e = ref_w4a16_linear(x_row, slot_qw, slot_sc, 1, hidden, inter, None);
            for h in 0..hidden {
                moe_ref[tok * hidden + h] += y_e[h] * wt;
            }
        }
    }
    let mut exp = vec![0.0f32; 2 * 4 * hidden];
    for tok in 0..2 {
        let sh_y = ref_w4a16_linear(
            &h_sh_mid[tok * inter..(tok + 1) * inter],
            &sh_qw,
            &sh_sc,
            1,
            hidden,
            inter,
            None,
        );
        for st in 0..4 {
            let mp = h_mlp_post[tok * 4 + st];
            let sp = h_sh_post[tok * 4 + st];
            for h in 0..hidden {
                let idx = (tok * 4 + st) * hidden + h;
                exp[idx] = h_xhc_init[idx].to_f32() + mp * moe_ref[tok * hidden + h] + sp * sh_y[h];
            }
        }
    }
    let cos = cosine_sim_f32(&got, &exp);
    let err = max_abs_err_f32(&got, &exp);
    eprintln!("MoE W4A16 down_m2_hc_inject+shared_dn parity: cos={cos:.7}, max_err={err:.4e}");
    assert!(cos >= 0.99999 && err <= 0.02);
    rt.enter_idle().unwrap();
}

fn quantize_pack_q8_g128(w_f32: &[f32], n: usize, k: usize) -> (Vec<u32>, Vec<f16>) {
    let num_nt = n / 16;
    let num_kg = k / 128;
    let mut qw = vec![0u32; num_nt * num_kg * 32 * 16];
    let mut sc = vec![f16::ZERO; num_nt * num_kg * 16];
    for row_n in 0..n {
        let nt = row_n / 16;
        let tn = row_n % 16;
        for kg in 0..num_kg {
            let mut max_a = 0.0f32;
            for i in 0..128 {
                max_a = max_a.max(w_f32[row_n * k + kg * 128 + i].abs());
            }
            let sf16 = f16::from_f32(max_a / 127.0);
            let sf32 = sf16.to_f32();
            let inv = if sf32 > 0.0 { 1.0 / sf32 } else { 0.0 };
            sc[(nt * num_kg + kg) * 16 + tn] = sf16;
            for sub in 0..32 {
                let mut p = 0u32;
                for b in 0..4 {
                    let q = (w_f32[row_n * k + kg * 128 + sub * 4 + b] * inv)
                        .round()
                        .clamp(-127.0, 127.0) as i8;
                    p |= u32::from(q as u8) << (b * 8);
                }
                qw[((nt * num_kg + kg) * 32 + sub) * 16 + tn] = p;
            }
        }
    }
    (qw, sc)
}

#[test]
#[ignore = "requires live Intel Arc A770 and compiled kernel objects"]
fn live_a770_family3_dhc4_q8_fused_2k() {
    use xedeek_l0::ComputeSink;
    let ctx = L0Context::new().expect("L0Context::new");
    let catalog = KernelCatalog::load_from_dir(&ctx, kernels_dir()).expect("KernelCatalog");
    let mut rt = L0Runtime::new(ctx);

    let launch_unfused_q8_linear = |catalog: &KernelCatalog,
                                    rt: &mut L0Runtime,
                                    x_addr: u64,
                                    qw_addr: u64,
                                    sc_addr: u64,
                                    out_addr: u64,
                                    m: usize,
                                    n: usize,
                                    k: usize| {
        xedeek_l0::W4a16Kernels::new(catalog)
            .q8_g128_linear_f16(
                rt.compute().unwrap(),
                x_addr,
                qw_addr,
                sc_addr,
                out_addr,
                m as i32,
                n as i32,
                k as i32,
                None,
                &[],
            )
            .unwrap();
    };

    const EPS: f32 = 1e-6;
    for (hidden, lowrank, up_k_pad) in [(2048usize, 256usize, 256usize), (2560, 320, 384)] {
        let max_m = 3usize;
        let x_hc: Vec<f16> = (0..max_m * 4 * hidden)
            .map(|i| det_f16(i + 5, 1.2))
            .collect();
        let hc_norm_w: Vec<f32> = (0..4 * hidden)
            .map(|i| 0.8 + det_f32(i + 13, 0.3))
            .collect();
        let inject_w: Vec<f16> = (0..4 * 4 * hidden).map(|i| det_f16(i + 29, 0.05)).collect();
        let down_f32: Vec<f32> = (0..lowrank * 4 * hidden)
            .map(|i| det_f32(i + 41, 0.04))
            .collect();
        let up_f32: Vec<f32> = (0..4 * hidden * up_k_pad)
            .map(|i| det_f32(i + 71, 0.08))
            .collect();
        let (down_qw, down_sc) = quantize_pack_q8_g128(&down_f32, lowrank, 4 * hidden);
        let (up_qw, up_sc) = quantize_pack_q8_g128(&up_f32, 4 * hidden, up_k_pad);

        let mut arena = DeviceArena::for_device(rt.context());
        let d_x_hc = arena.reserve(x_hc.len() * 2).unwrap();
        let d_norm_w = arena.reserve(hc_norm_w.len() * 4).unwrap();
        let d_inj_w = arena.reserve(inject_w.len() * 2).unwrap();
        let d_dn_qw = arena.reserve(down_qw.len() * 4).unwrap();
        let d_dn_sc = arena.reserve(down_sc.len() * 2).unwrap();
        let d_up_qw = arena.reserve(up_qw.len() * 4).unwrap();
        let d_up_sc = arena.reserve(up_sc.len() * 2).unwrap();

        let d_normed_f = arena.reserve(max_m * 4 * hidden * 2).unwrap();
        let d_mid_pad_f = arena.reserve(max_m * up_k_pad * 2).unwrap();
        let d_out_mixed_f = arena.reserve(max_m * hidden * 2).unwrap();
        let d_out_post_f = arena.reserve(max_m * 4 * 4).unwrap();

        let d_normed_u = arena.reserve(max_m * 4 * hidden * 2).unwrap();
        let d_mid_u = arena.reserve(max_m * lowrank * 2).unwrap();
        let d_mid_pad_u = arena.reserve(max_m * up_k_pad * 2).unwrap();
        let d_gate_u = arena.reserve(max_m * 4 * hidden * 2).unwrap();
        let d_out_mixed_u = arena.reserve(max_m * hidden * 2).unwrap();
        let d_out_post_u = arena.reserve(max_m * 4 * 4).unwrap();
        arena.materialize(rt.context()).unwrap();

        let max_bytes = (down_qw.len() * 4).max(up_qw.len() * 4);
        let mut stage = PinnedHostBuffer::alloc_aligned(rt.context(), max_bytes).unwrap();
        upload_h2d_arena(
            &mut rt,
            &mut arena,
            d_x_hc,
            &mut stage,
            &f16_slice_to_bytes(&x_hc),
        );
        upload_h2d_arena(
            &mut rt,
            &mut arena,
            d_norm_w,
            &mut stage,
            &f32_slice_to_bytes(&hc_norm_w),
        );
        upload_h2d_arena(
            &mut rt,
            &mut arena,
            d_inj_w,
            &mut stage,
            &f16_slice_to_bytes(&inject_w),
        );
        upload_h2d_arena(
            &mut rt,
            &mut arena,
            d_dn_qw,
            &mut stage,
            &u32_slice_to_bytes(&down_qw),
        );
        upload_h2d_arena(
            &mut rt,
            &mut arena,
            d_dn_sc,
            &mut stage,
            &f16_slice_to_bytes(&down_sc),
        );
        upload_h2d_arena(
            &mut rt,
            &mut arena,
            d_up_qw,
            &mut stage,
            &u32_slice_to_bytes(&up_qw),
        );
        upload_h2d_arena(
            &mut rt,
            &mut arena,
            d_up_sc,
            &mut stage,
            &f16_slice_to_bytes(&up_sc),
        );

        let k_rms = catalog
            .hot_or_find_esimd(
                Some(xedeek_l0::HotKernel::Dhc4StreamRmsnormInjectPost),
                KernelUnit::HcQsaPle,
                || "launch_dhc_4stream_rmsnorm_inject_postERN".to_string(),
            )
            .unwrap();
        let k_silu_pad = catalog
            .hot_or_find_esimd(
                Some(xedeek_l0::HotKernel::DhcSiluPad),
                KernelUnit::HcQsaPle,
                || "launch_dhc_silu_padERN".to_string(),
            )
            .unwrap();
        let k_gated_mix = catalog
            .hot_or_find_esimd(
                Some(xedeek_l0::HotKernel::DhcGatedMix),
                KernelUnit::HcQsaPle,
                || "launch_dhc_gated_mixERN".to_string(),
            )
            .unwrap();

        for m in [1usize, 2, max_m] {
            // 1) Fused Q8_0 2-kernel DHC
            xedeek_l0::MiscKernels::new(&catalog)
                .dhc4_fused_2k(
                    rt.compute().unwrap(),
                    &xedeek_l0::DhcFused2kArgs {
                        format: xedeek_l0::DhcWeightFormat::Q8_0,
                        x_hc: arena.device_addr(d_x_hc).unwrap(),
                        hc_norm_w: arena.device_addr(d_norm_w).unwrap(),
                        inject_w_f16: Some(arena.device_addr(d_inj_w).unwrap()),
                        down_w: arena.device_addr(d_dn_qw).unwrap(),
                        down_s: arena.device_addr(d_dn_sc).unwrap(),
                        up_w: arena.device_addr(d_up_qw).unwrap(),
                        up_s: arena.device_addr(d_up_sc).unwrap(),
                        hc_normed_scratch: arena.device_addr(d_normed_f).unwrap(),
                        hc_mid_pad_scratch: arena.device_addr(d_mid_pad_f).unwrap(),
                        out_mixed: arena.device_addr(d_out_mixed_f).unwrap(),
                        out_post: Some(arena.device_addr(d_out_post_f).unwrap()),
                        hidden: hidden as i32,
                        lowrank: lowrank as i32,
                        up_k_pad: up_k_pad as i32,
                        eps: EPS,
                        m: m as i32,
                        prev_block_out: None,
                        prev_h_post: None,
                        x_hc_injected_out: None,
                    },
                    None,
                    &[],
                )
                .unwrap();

            // 2) Unfused 5-kernel Q8_0 baseline
            let rms_args = LaunchArgs::new()
                .scalar_i32(hidden as i32)
                .device_addr(arena.device_addr(d_x_hc).unwrap())
                .device_addr(arena.device_addr(d_norm_w).unwrap())
                .device_addr(arena.device_addr(d_normed_u).unwrap())
                .scalar_f32(1.0f32 / (hidden as f32))
                .scalar_f32(EPS)
                .scalar_i32((4 * hidden) as i32)
                .scalar_bool(true)
                .device_addr(arena.device_addr(d_inj_w).unwrap())
                .device_addr(arena.device_addr(d_out_post_u).unwrap());
            rt.compute()
                .unwrap()
                .launch_kernel(
                    k_rms,
                    GroupSize::new(32, 1, 1),
                    GroupCount::new(1, m as u32, 1),
                    &rms_args,
                    None,
                    &[],
                )
                .unwrap();
            launch_unfused_q8_linear(
                &catalog,
                &mut rt,
                arena.device_addr(d_normed_u).unwrap(),
                arena.device_addr(d_dn_qw).unwrap(),
                arena.device_addr(d_dn_sc).unwrap(),
                arena.device_addr(d_mid_u).unwrap(),
                m,
                lowrank,
                4 * hidden,
            );
            let pad_chunks = (up_k_pad / 16) as i32;
            let pad_local = pad_chunks.min(16);
            let pad_wgs = ((pad_chunks + pad_local - 1) / pad_local) as u32;
            let pad_args = LaunchArgs::new()
                .scalar_i32(pad_chunks)
                .device_addr(arena.device_addr(d_mid_u).unwrap())
                .scalar_i32(lowrank as i32)
                .device_addr(arena.device_addr(d_mid_pad_u).unwrap())
                .scalar_i32(up_k_pad as i32);
            rt.compute()
                .unwrap()
                .launch_kernel(
                    k_silu_pad,
                    GroupSize::new(pad_local as u32, 1, 1),
                    GroupCount::new(pad_wgs, m as u32, 1),
                    &pad_args,
                    None,
                    &[],
                )
                .unwrap();
            launch_unfused_q8_linear(
                &catalog,
                &mut rt,
                arena.device_addr(d_mid_pad_u).unwrap(),
                arena.device_addr(d_up_qw).unwrap(),
                arena.device_addr(d_up_sc).unwrap(),
                arena.device_addr(d_gate_u).unwrap(),
                m,
                4 * hidden,
                up_k_pad,
            );
            let mix_chunks = (hidden / 32) as i32;
            let mix_wgs = ((mix_chunks + 15) / 16) as u32;
            let mix_args = LaunchArgs::new()
                .scalar_i32(mix_chunks)
                .scalar_i32(hidden as i32)
                .device_addr(arena.device_addr(d_gate_u).unwrap())
                .device_addr(arena.device_addr(d_normed_u).unwrap())
                .device_addr(arena.device_addr(d_out_mixed_u).unwrap());
            rt.compute()
                .unwrap()
                .launch_kernel(
                    k_gated_mix,
                    GroupSize::new(16, 1, 1),
                    GroupCount::new(mix_wgs, m as u32, 1),
                    &mix_args,
                    None,
                    &[],
                )
                .unwrap();
            rt.compute().unwrap().synchronize().unwrap();

            let got_mixed = f16_bytes_to_f32_vec(&download_d2h_arena(
                &mut rt,
                &arena,
                d_out_mixed_f,
                &mut stage,
                m * hidden * 2,
            ));
            let ref_mixed = f16_bytes_to_f32_vec(&download_d2h_arena(
                &mut rt,
                &arena,
                d_out_mixed_u,
                &mut stage,
                m * hidden * 2,
            ));
            let got_post = bytes_to_f32_vec(&download_d2h_arena(
                &mut rt,
                &arena,
                d_out_post_f,
                &mut stage,
                m * 4 * 4,
            ));
            let ref_post = bytes_to_f32_vec(&download_d2h_arena(
                &mut rt,
                &arena,
                d_out_post_u,
                &mut stage,
                m * 4 * 4,
            ));
            let cos_m = cosine_sim_f32(&got_mixed, &ref_mixed);
            let err_m = max_abs_err_f32(&got_mixed, &ref_mixed);
            let err_p = max_abs_err_f32(&got_post, &ref_post);
            eprintln!("Family 3 dhc4_q8_fused_2k vs unfused (M={m}, H={hidden}, lr={lowrank}, upk={up_k_pad}): cos_mixed={cos_m:.7}, err_mixed={err_m:.4e}, err_post={err_p:.4e}");
            assert!(
                cos_m >= 0.9999 && err_m <= 1e-2 && err_p <= 1e-2,
                "Q8 fused DHC parity failed: cos_m={cos_m}, err_m={err_m}, err_p={err_p}"
            );
        }
    }

    rt.enter_idle().unwrap();
}

#[test]
#[ignore = "requires live Intel Arc A770 GPU and compiled .zebin_pack"]
fn live_a770_gdn_ab_conv1d_silu_fused_parity() {
    use xedeek_l0::ComputeSink;
    let ctx = L0Context::new().expect("L0Context::new");
    let catalog = KernelCatalog::load_from_dir(&ctx, kernels_dir()).expect("KernelCatalog");
    let mut rt = L0Runtime::new(ctx);
    let mut arena = DeviceArena::for_device(rt.context());

    let num_v_heads = 32usize;
    let hidden = 2048usize;
    let channels = 8192usize;
    let max_m = 2usize;
    let ring_pos = 5i32;

    let h_x: Vec<f16> = (0..max_m * hidden)
        .map(|i| det_f16(100 + i, 0.25))
        .collect();
    let h_wa: Vec<f16> = (0..num_v_heads * hidden)
        .map(|i| det_f16(2000 + i, 0.05))
        .collect();
    let h_wb: Vec<f16> = (0..num_v_heads * hidden)
        .map(|i| det_f16(90000 + i, 0.05))
        .collect();
    let h_qkv_in: Vec<f16> = (0..max_m * channels)
        .map(|i| det_f16(180000 + i, 0.2))
        .collect();
    let h_conv_w: Vec<f32> = (0..4 * channels)
        .map(|i| det_f32(250000 + i, 0.15))
        .collect();
    let h_conv_state_init: Vec<f16> = (0..4 * channels)
        .map(|i| det_f16(310000 + i, 0.2))
        .collect();

    let d_x = arena.reserve(h_x.len() * 2).unwrap();
    let d_wa = arena.reserve(h_wa.len() * 2).unwrap();
    let d_wb = arena.reserve(h_wb.len() * 2).unwrap();
    let d_qkv_in = arena.reserve(h_qkv_in.len() * 2).unwrap();
    let d_conv_w = arena.reserve(h_conv_w.len() * 4).unwrap();

    let d_a_f = arena.reserve(max_m * num_v_heads * 2).unwrap();
    let d_b_f = arena.reserve(max_m * num_v_heads * 2).unwrap();
    let d_st_f = arena.reserve(4 * channels * 2).unwrap();
    let d_qkv_f = arena.reserve(max_m * channels * 2).unwrap();

    let d_a_u = arena.reserve(max_m * num_v_heads * 2).unwrap();
    let d_b_u = arena.reserve(max_m * num_v_heads * 2).unwrap();
    let d_st_u = arena.reserve(4 * channels * 2).unwrap();
    let d_qkv_u = arena.reserve(max_m * channels * 2).unwrap();
    arena.materialize(rt.context()).unwrap();
    let mut stage = PinnedHostBuffer::alloc_aligned(rt.context(), 16 * 1024 * 1024).unwrap();

    upload_h2d_arena(
        &mut rt,
        &mut arena,
        d_x,
        &mut stage,
        &f16_slice_to_bytes(&h_x),
    );
    upload_h2d_arena(
        &mut rt,
        &mut arena,
        d_wa,
        &mut stage,
        &f16_slice_to_bytes(&h_wa),
    );
    upload_h2d_arena(
        &mut rt,
        &mut arena,
        d_wb,
        &mut stage,
        &f16_slice_to_bytes(&h_wb),
    );
    upload_h2d_arena(
        &mut rt,
        &mut arena,
        d_qkv_in,
        &mut stage,
        &f16_slice_to_bytes(&h_qkv_in),
    );
    upload_h2d_arena(
        &mut rt,
        &mut arena,
        d_conv_w,
        &mut stage,
        &f32_slice_to_bytes(&h_conv_w),
    );

    let st_init_bytes = f16_slice_to_bytes(&h_conv_state_init);
    for m in [1usize, 2] {
        upload_h2d_arena(&mut rt, &mut arena, d_st_f, &mut stage, &st_init_bytes);
        upload_h2d_arena(&mut rt, &mut arena, d_st_u, &mut stage, &st_init_bytes);

        xedeek_l0::GdnKernels::new(&catalog)
            .gdn_ab_conv1d_silu_fused(
                rt.compute().unwrap(),
                arena.device_addr(d_x).unwrap(),
                arena.device_addr(d_wa).unwrap(),
                arena.device_addr(d_wb).unwrap(),
                arena.device_addr(d_a_f).unwrap(),
                arena.device_addr(d_b_f).unwrap(),
                num_v_heads as i32,
                hidden as i32,
                arena.device_addr(d_qkv_in).unwrap(),
                arena.device_addr(d_conv_w).unwrap(),
                None,
                arena.device_addr(d_st_f).unwrap(),
                arena.device_addr(d_qkv_f).unwrap(),
                m as i32,
                channels as i32,
                ring_pos,
                None,
                None,
                &[],
            )
            .unwrap();

        let k_ab = catalog
            .hot_or_find_esimd(
                Some(xedeek_l0::HotKernel::GdnAbProjF16 {
                    cm_idx: m - 1,
                    k40: false,
                }),
                KernelUnit::HcQsaPle,
                || format!("launch_gdn_ab_proj_f16_implILi{m}ELi16EE"),
            )
            .unwrap();
        let mut ab_args = LaunchArgs::new()
            .scalar_i32(hidden as i32)
            .device_addr(arena.device_addr(d_wa).unwrap())
            .device_addr(arena.device_addr(d_wb).unwrap())
            .device_addr(arena.device_addr(d_x).unwrap());
        if m > 1 {
            ab_args = ab_args.scalar_i32(num_v_heads as i32);
        }
        ab_args = ab_args
            .device_addr(arena.device_addr(d_a_u).unwrap())
            .device_addr(arena.device_addr(d_b_u).unwrap());
        rt.compute()
            .unwrap()
            .launch_kernel(
                k_ab,
                GroupSize::new(16, 1, 1),
                GroupCount::new(1, num_v_heads as u32, 1),
                &ab_args,
                None,
                &[],
            )
            .unwrap();
        xedeek_l0::GdnKernels::new(&catalog)
            .gdn_conv1d_silu(
                rt.compute().unwrap(),
                arena.device_addr(d_qkv_in).unwrap(),
                arena.device_addr(d_conv_w).unwrap(),
                None,
                arena.device_addr(d_st_u).unwrap(),
                arena.device_addr(d_qkv_u).unwrap(),
                m as i32,
                channels as i32,
                ring_pos,
                None,
                None,
                &[],
            )
            .unwrap();
        rt.compute().unwrap().synchronize().unwrap();

        let got_a = f16_bytes_to_f32_vec(&download_d2h_arena(
            &mut rt,
            &arena,
            d_a_f,
            &mut stage,
            m * num_v_heads * 2,
        ));
        let ref_a = f16_bytes_to_f32_vec(&download_d2h_arena(
            &mut rt,
            &arena,
            d_a_u,
            &mut stage,
            m * num_v_heads * 2,
        ));
        let got_b = f16_bytes_to_f32_vec(&download_d2h_arena(
            &mut rt,
            &arena,
            d_b_f,
            &mut stage,
            m * num_v_heads * 2,
        ));
        let ref_b = f16_bytes_to_f32_vec(&download_d2h_arena(
            &mut rt,
            &arena,
            d_b_u,
            &mut stage,
            m * num_v_heads * 2,
        ));
        let got_qkv = f16_bytes_to_f32_vec(&download_d2h_arena(
            &mut rt,
            &arena,
            d_qkv_f,
            &mut stage,
            m * channels * 2,
        ));
        let ref_qkv = f16_bytes_to_f32_vec(&download_d2h_arena(
            &mut rt,
            &arena,
            d_qkv_u,
            &mut stage,
            m * channels * 2,
        ));
        let got_st = f16_bytes_to_f32_vec(&download_d2h_arena(
            &mut rt,
            &arena,
            d_st_f,
            &mut stage,
            4 * channels * 2,
        ));
        let ref_st = f16_bytes_to_f32_vec(&download_d2h_arena(
            &mut rt,
            &arena,
            d_st_u,
            &mut stage,
            4 * channels * 2,
        ));

        let cos_a = cosine_sim_f32(&got_a, &ref_a);
        let err_a = max_abs_err_f32(&got_a, &ref_a);
        let cos_b = cosine_sim_f32(&got_b, &ref_b);
        let err_b = max_abs_err_f32(&got_b, &ref_b);
        let cos_qkv = cosine_sim_f32(&got_qkv, &ref_qkv);
        let err_qkv = max_abs_err_f32(&got_qkv, &ref_qkv);
        let err_st = max_abs_err_f32(&got_st, &ref_st);
        eprintln!(
            "gdn_ab_conv1d_silu_fused M={m}: cos_a={cos_a:.7} err_a={err_a:.4e} cos_b={cos_b:.7} err_b={err_b:.4e} cos_qkv={cos_qkv:.7} err_qkv={err_qkv:.4e} err_st={err_st:.4e}"
        );
        assert!(
            cos_a >= 0.99999 && err_a <= 1e-3,
            "out_a parity failed: cos={cos_a}, err={err_a}"
        );
        assert!(
            cos_b >= 0.99999 && err_b <= 1e-3,
            "out_b parity failed: cos={cos_b}, err={err_b}"
        );
        assert!(
            cos_qkv >= 0.99999 && err_qkv <= 1e-3,
            "qkv_out parity failed: cos={cos_qkv}, err={err_qkv}"
        );
        assert!(
            err_st == 0.0,
            "conv_state must match bit-identically (err={err_st})"
        );
    }

    rt.enter_idle().unwrap();
}

#[test]
#[ignore = "requires live Intel Arc A770 GPU and compiled .zebin_pack"]
fn live_a770_w4a16_linear_hc_inject_parity() {
    use xedeek_l0::ComputeSink;
    let ctx = L0Context::new().expect("L0Context::new");
    let catalog = KernelCatalog::load_from_dir(&ctx, kernels_dir()).expect("KernelCatalog");
    let mut rt = L0Runtime::new(ctx);
    let mut arena = DeviceArena::for_device(rt.context());

    let n = 2048usize;
    let k = 1024usize;
    let max_m = 2usize;

    let h_x: Vec<f16> = (0..max_m * k).map(|i| det_f16(1000 + i, 0.2)).collect();
    let h_w: Vec<f32> = (0..n * k).map(|i| det_f32(5000 + i, 0.04)).collect();
    let (h_qw, h_sc) = quantize_pack_w4a16_g128(&h_w, n, k);
    let h_x_hc_init: Vec<f16> = (0..max_m * 4 * n)
        .map(|i| det_f16(200000 + i, 0.3))
        .collect();
    let h_hc_post: Vec<f32> = (0..max_m * 4)
        .map(|i| det_f32(300000 + i, 0.6) + 0.5)
        .collect();

    let d_x = arena.reserve(h_x.len() * 2).unwrap();
    let d_qw = arena.reserve(h_qw.len() * 4).unwrap();
    let d_sc = arena.reserve(h_sc.len() * 2).unwrap();
    let d_post = arena.reserve(h_hc_post.len() * 4).unwrap();
    let d_xhc_f = arena.reserve(h_x_hc_init.len() * 2).unwrap();
    let d_xhc_u = arena.reserve(h_x_hc_init.len() * 2).unwrap();
    let d_tmp_y = arena.reserve(max_m * n * 2).unwrap();
    arena.materialize(rt.context()).unwrap();
    let mut stage = PinnedHostBuffer::alloc_aligned(rt.context(), 16 * 1024 * 1024).unwrap();

    upload_h2d_arena(
        &mut rt,
        &mut arena,
        d_x,
        &mut stage,
        &f16_slice_to_bytes(&h_x),
    );
    upload_h2d_arena(
        &mut rt,
        &mut arena,
        d_qw,
        &mut stage,
        &u32_slice_to_bytes(&h_qw),
    );
    upload_h2d_arena(
        &mut rt,
        &mut arena,
        d_sc,
        &mut stage,
        &f16_slice_to_bytes(&h_sc),
    );
    upload_h2d_arena(
        &mut rt,
        &mut arena,
        d_post,
        &mut stage,
        &f32_slice_to_bytes(&h_hc_post),
    );

    let k_hc_inj = catalog
        .hot_or_find_esimd(
            Some(xedeek_l0::HotKernel::HcBlockInject),
            KernelUnit::HcQsaPle,
            || "launch_hc_block_inject_implILi32ELi16EE".to_owned(),
        )
        .unwrap();

    let xhc_bytes = f16_slice_to_bytes(&h_x_hc_init);
    for (m, post_stride) in [(1usize, 0i32), (2usize, 4i32), (2usize, 0i32)] {
        upload_h2d_arena(&mut rt, &mut arena, d_xhc_f, &mut stage, &xhc_bytes);
        upload_h2d_arena(&mut rt, &mut arena, d_xhc_u, &mut stage, &xhc_bytes);

        xedeek_l0::W4a16Kernels::new(&catalog)
            .w4a16_linear_hc_inject(
                rt.compute().unwrap(),
                arena.device_addr(d_x).unwrap(),
                arena.device_addr(d_qw).unwrap(),
                arena.device_addr(d_sc).unwrap(),
                arena.device_addr(d_xhc_f).unwrap(),
                arena.device_addr(d_post).unwrap(),
                post_stride,
                m as i32,
                n as i32,
                k as i32,
                None,
                &[],
            )
            .unwrap();

        xedeek_l0::W4a16Kernels::new(&catalog)
            .w4a16_linear(
                rt.compute().unwrap(),
                arena.device_addr(d_x).unwrap(),
                arena.device_addr(d_qw).unwrap(),
                arena.device_addr(d_sc).unwrap(),
                arena.device_addr(d_tmp_y).unwrap(),
                m as i32,
                n as i32,
                k as i32,
                None,
                None,
                &[],
            )
            .unwrap();
        let num_chunks = (n / 32) as i32;
        let num_wgs_x = ((num_chunks + 15) / 16) as u32;
        if post_stride == 4 || m == 1 {
            let args = LaunchArgs::new()
                .scalar_i32(num_chunks)
                .scalar_i32(n as i32)
                .device_addr(arena.device_addr(d_tmp_y).unwrap())
                .device_addr(arena.device_addr(d_post).unwrap())
                .device_addr(arena.device_addr(d_xhc_u).unwrap())
                .device_addr(arena.device_addr(d_xhc_u).unwrap())
                .scalar_bool(false)
                .device_addr(0);
            rt.compute()
                .unwrap()
                .launch_kernel(
                    k_hc_inj,
                    GroupSize::new(16, 1, 1),
                    GroupCount::new(num_wgs_x, m as u32, 1),
                    &args,
                    None,
                    &[],
                )
                .unwrap();
        } else {
            for ti in 0..m {
                let xhc_t = arena.device_addr(d_xhc_u).unwrap() + (ti * 4 * n * 2) as u64;
                let bo_t = arena.device_addr(d_tmp_y).unwrap() + (ti * n * 2) as u64;
                let args = LaunchArgs::new()
                    .scalar_i32(num_chunks)
                    .scalar_i32(n as i32)
                    .device_addr(bo_t)
                    .device_addr(arena.device_addr(d_post).unwrap())
                    .device_addr(xhc_t)
                    .device_addr(xhc_t)
                    .scalar_bool(false)
                    .device_addr(0);
                rt.compute()
                    .unwrap()
                    .launch_kernel(
                        k_hc_inj,
                        GroupSize::new(16, 1, 1),
                        GroupCount::new(num_wgs_x, 1, 1),
                        &args,
                        None,
                        &[],
                    )
                    .unwrap();
            }
        }
        rt.compute().unwrap().synchronize().unwrap();

        let got = f16_bytes_to_f32_vec(&download_d2h_arena(
            &mut rt,
            &arena,
            d_xhc_f,
            &mut stage,
            m * 4 * n * 2,
        ));
        let expected = f16_bytes_to_f32_vec(&download_d2h_arena(
            &mut rt,
            &arena,
            d_xhc_u,
            &mut stage,
            m * 4 * n * 2,
        ));
        let cos = cosine_sim_f32(&got, &expected);
        let err = max_abs_err_f32(&got, &expected);
        eprintln!(
            "w4a16_linear_hc_inject M={m} stride={post_stride}: cos={cos:.7}, max_abs={err:.4e}"
        );
        assert!(
            cos >= 0.99999 && err <= 1e-3,
            "w4a16_linear_hc_inject parity failed (M={m}, stride={post_stride}): cos={cos}, err={err}"
        );
    }

    rt.enter_idle().unwrap();
}

#[test]
#[ignore = "requires live Intel Arc A770 GPU and compiled .zebin_pack"]
fn live_a770_moe_w4a16_down_accum_hc_inject_parity() {
    use xedeek_l0::ComputeSink;
    let ctx = L0Context::new().expect("L0Context::new");
    let catalog = KernelCatalog::load_from_dir(&ctx, kernels_dir()).expect("KernelCatalog");
    let mut rt = L0Runtime::new(ctx);
    let mut arena = DeviceArena::for_device(rt.context());

    let hidden = 2048usize;
    let inter = 512usize;
    let num_slots = 8usize;
    let top_k = 4usize;
    let m2 = 2usize;

    let mut all_qw = Vec::new();
    let mut all_sc = Vec::new();
    for s in 0..num_slots {
        let w: Vec<f32> = (0..hidden * inter)
            .map(|i| det_f32(10000 + s * 100000 + i, 0.04))
            .collect();
        let (qw, sc) = quantize_pack_w4a16_g128(&w, hidden, inter);
        all_qw.extend_from_slice(&qw);
        all_sc.extend_from_slice(&sc);
    }

    let h_x_mid: Vec<f16> = (0..top_k * inter)
        .map(|i| det_f16(400000 + i, 0.25))
        .collect();
    let h_ids: Vec<i32> = vec![1, 3, 5, 7];
    let h_wts: Vec<f32> = vec![0.35, 0.25, 0.22, 0.18];
    let h_xhc_init: Vec<f16> = (0..2 * 4 * hidden)
        .map(|i| det_f16(500000 + i, 0.3))
        .collect();
    let h_sh_out: Vec<f16> = (0..2 * hidden).map(|i| det_f16(600000 + i, 0.2)).collect();
    let h_mlp_post: Vec<f32> = (0..2 * 4).map(|i| det_f32(700000 + i, 0.5) + 0.5).collect();
    let h_sh_post: Vec<f32> = (0..2 * 4).map(|i| det_f32(750000 + i, 0.4) + 0.3).collect();
    let h_pair_out: Vec<f16> = (0..m2 * top_k * hidden)
        .map(|i| det_f16(800000 + i, 0.15))
        .collect();
    let h_tok_cnt: Vec<i32> = vec![top_k as i32, top_k as i32];
    let h_tok_pairs: Vec<i32> = (0..(m2 * top_k) as i32).collect();

    let d_qw = arena.reserve(all_qw.len() * 4).unwrap();
    let d_sc = arena.reserve(all_sc.len() * 2).unwrap();
    let d_x_mid = arena.reserve(h_x_mid.len() * 2).unwrap();
    let d_ids = arena.reserve(h_ids.len() * 4).unwrap();
    let d_wts = arena.reserve(h_wts.len() * 4).unwrap();
    let d_xhc_f = arena.reserve(h_xhc_init.len() * 2).unwrap();
    let d_xhc_u = arena.reserve(h_xhc_init.len() * 2).unwrap();
    let d_sh_out = arena.reserve(h_sh_out.len() * 2).unwrap();
    let d_mlp_post = arena.reserve(h_mlp_post.len() * 4).unwrap();
    let d_sh_post = arena.reserve(h_sh_post.len() * 4).unwrap();
    let d_moe_out = arena.reserve(2 * hidden * 2).unwrap();
    let d_pair_out = arena.reserve(h_pair_out.len() * 2).unwrap();
    let d_tok_cnt = arena.reserve(h_tok_cnt.len() * 4).unwrap();
    let d_tok_pairs = arena.reserve(h_tok_pairs.len() * 4).unwrap();
    arena.materialize(rt.context()).unwrap();
    let mut stage = PinnedHostBuffer::alloc_aligned(rt.context(), 32 * 1024 * 1024).unwrap();

    upload_h2d_arena(
        &mut rt,
        &mut arena,
        d_qw,
        &mut stage,
        &u32_slice_to_bytes(&all_qw),
    );
    upload_h2d_arena(
        &mut rt,
        &mut arena,
        d_sc,
        &mut stage,
        &f16_slice_to_bytes(&all_sc),
    );
    upload_h2d_arena(
        &mut rt,
        &mut arena,
        d_x_mid,
        &mut stage,
        &f16_slice_to_bytes(&h_x_mid),
    );
    upload_h2d_arena(
        &mut rt,
        &mut arena,
        d_ids,
        &mut stage,
        &i32_slice_to_bytes(&h_ids),
    );
    upload_h2d_arena(
        &mut rt,
        &mut arena,
        d_wts,
        &mut stage,
        &f32_slice_to_bytes(&h_wts),
    );
    upload_h2d_arena(
        &mut rt,
        &mut arena,
        d_sh_out,
        &mut stage,
        &f16_slice_to_bytes(&h_sh_out),
    );
    upload_h2d_arena(
        &mut rt,
        &mut arena,
        d_mlp_post,
        &mut stage,
        &f32_slice_to_bytes(&h_mlp_post),
    );
    upload_h2d_arena(
        &mut rt,
        &mut arena,
        d_sh_post,
        &mut stage,
        &f32_slice_to_bytes(&h_sh_post),
    );

    let k_dual_hc = catalog
        .hot_or_find_esimd(
            Some(xedeek_l0::HotKernel::HcDualBlockInject {
                chunk64: true,
                has_res: false,
                has_b: true,
            }),
            KernelUnit::HcQsaPle,
            || "launch_hc_dual_block_inject_implILi64ELi8ELb0ELb1EE".to_owned(),
        )
        .unwrap();

    let xhc_bytes = f16_slice_to_bytes(&h_xhc_init);

    // Part A: M=1 moe_w4a16_down_accum_hc_inject vs unfused moe_w4a16_down_accum + hc_dual_block_inject
    upload_h2d_arena(&mut rt, &mut arena, d_xhc_f, &mut stage, &xhc_bytes);
    upload_h2d_arena(&mut rt, &mut arena, d_xhc_u, &mut stage, &xhc_bytes);

    xedeek_l0::MoeKernels::new(&catalog)
        .moe_w4a16_down_accum_hc_inject(
            rt.compute().unwrap(),
            arena.device_addr(d_x_mid).unwrap(),
            arena.device_addr(d_qw).unwrap(),
            arena.device_addr(d_sc).unwrap(),
            arena.device_addr(d_ids).unwrap(),
            arena.device_addr(d_wts).unwrap(),
            arena.device_addr(d_xhc_f).unwrap(),
            arena.device_addr(d_mlp_post).unwrap(),
            Some(arena.device_addr(d_sh_out).unwrap()),
            Some(arena.device_addr(d_sh_post).unwrap()),
            None,
            top_k as i32,
            hidden as i32,
            inter as i32,
            0,
            None,
            &[],
        )
        .unwrap();

    xedeek_l0::MoeKernels::new(&catalog)
        .moe_w4a16_down_accum(
            rt.compute().unwrap(),
            arena.device_addr(d_x_mid).unwrap(),
            arena.device_addr(d_qw).unwrap(),
            arena.device_addr(d_sc).unwrap(),
            arena.device_addr(d_ids).unwrap(),
            arena.device_addr(d_wts).unwrap(),
            arena.device_addr(d_moe_out).unwrap(),
            top_k as i32,
            hidden as i32,
            inter as i32,
            None,
            0,
            None,
            &[],
        )
        .unwrap();
    let num_chunks = (hidden / 64) as i32;
    let num_wgs_x = ((num_chunks + 7) / 8) as u32;
    let dual_args = LaunchArgs::new()
        .scalar_i32(num_chunks)
        .scalar_i32(hidden as i32)
        .device_addr(arena.device_addr(d_moe_out).unwrap())
        .device_addr(arena.device_addr(d_mlp_post).unwrap())
        .device_addr(arena.device_addr(d_xhc_u).unwrap())
        .device_addr(arena.device_addr(d_xhc_u).unwrap())
        .device_addr(arena.device_addr(d_sh_out).unwrap())
        .device_addr(arena.device_addr(d_sh_post).unwrap());
    rt.compute()
        .unwrap()
        .launch_kernel(
            k_dual_hc,
            GroupSize::new(8, 1, 1),
            GroupCount::new(num_wgs_x, 1, 1),
            &dual_args,
            None,
            &[],
        )
        .unwrap();
    rt.compute().unwrap().synchronize().unwrap();

    let got_m1 = f16_bytes_to_f32_vec(&download_d2h_arena(
        &mut rt,
        &arena,
        d_xhc_f,
        &mut stage,
        4 * hidden * 2,
    ));
    let ref_m1 = f16_bytes_to_f32_vec(&download_d2h_arena(
        &mut rt,
        &arena,
        d_xhc_u,
        &mut stage,
        4 * hidden * 2,
    ));
    let cos_m1 = cosine_sim_f32(&got_m1, &ref_m1);
    let err_m1 = max_abs_err_f32(&got_m1, &ref_m1);
    eprintln!("moe_w4a16_down_accum_hc_inject M=1: cos={cos_m1:.7}, max_abs={err_m1:.4e}");
    assert!(
        cos_m1 >= 0.99999 && err_m1 <= 1e-3,
        "M=1 MoE HC inject parity failed: cos={cos_m1}, err={err_m1}"
    );

    // Part B: M=2 moe_w4a16_down_reduce_stage2_hc_inject vs unfused Stage 2 + hc_dual_block_inject
    upload_h2d_arena(
        &mut rt,
        &mut arena,
        d_pair_out,
        &mut stage,
        &f16_slice_to_bytes(&h_pair_out),
    );
    upload_h2d_arena(
        &mut rt,
        &mut arena,
        d_tok_cnt,
        &mut stage,
        &i32_slice_to_bytes(&h_tok_cnt),
    );
    upload_h2d_arena(
        &mut rt,
        &mut arena,
        d_tok_pairs,
        &mut stage,
        &i32_slice_to_bytes(&h_tok_pairs),
    );
    upload_h2d_arena(&mut rt, &mut arena, d_xhc_f, &mut stage, &xhc_bytes);
    upload_h2d_arena(&mut rt, &mut arena, d_xhc_u, &mut stage, &xhc_bytes);

    xedeek_l0::MoeKernels::new(&catalog)
        .moe_w4a16_down_reduce_stage2_hc_inject(
            rt.compute().unwrap(),
            arena.device_addr(d_pair_out).unwrap(),
            arena.device_addr(d_tok_cnt).unwrap(),
            arena.device_addr(d_tok_pairs).unwrap(),
            arena.device_addr(d_xhc_f).unwrap(),
            arena.device_addr(d_mlp_post).unwrap(),
            4,
            Some(arena.device_addr(d_sh_out).unwrap()),
            Some(arena.device_addr(d_sh_post).unwrap()),
            4,
            m2 as i32,
            top_k as i32,
            hidden as i32,
            None,
            &[],
        )
        .unwrap();

    let k_red2 = catalog
        .hot_or_find(
            Some(xedeek_l0::HotKernel::MoeW4a16DownReduceStage2 { vec64: true }),
            KernelUnit::MoeW4a16,
            |k| {
                k.execution_env().simd_size == 1
                    && k.name().contains("launch_moe_w4a16_down_reduce_stage2ERN")
                    && !k.name().ends_with("0_")
            },
        )
        .unwrap();
    let red_args = LaunchArgs::new()
        .scalar_i32((hidden / 64) as i32)
        .device_addr(arena.device_addr(d_tok_cnt).unwrap())
        .device_addr(arena.device_addr(d_tok_pairs).unwrap())
        .scalar_i32(top_k as i32)
        .device_addr(arena.device_addr(d_pair_out).unwrap())
        .scalar_i32(hidden as i32)
        .device_addr(0)
        .device_addr(arena.device_addr(d_moe_out).unwrap());
    rt.compute()
        .unwrap()
        .launch_kernel(
            k_red2,
            GroupSize::new(8, 1, 1),
            GroupCount::new(num_wgs_x, m2 as u32, 1),
            &red_args,
            None,
            &[],
        )
        .unwrap();
    let dual_args_m2 = LaunchArgs::new()
        .scalar_i32(num_chunks)
        .scalar_i32(hidden as i32)
        .device_addr(arena.device_addr(d_moe_out).unwrap())
        .device_addr(arena.device_addr(d_mlp_post).unwrap())
        .device_addr(arena.device_addr(d_xhc_u).unwrap())
        .device_addr(arena.device_addr(d_xhc_u).unwrap())
        .device_addr(arena.device_addr(d_sh_out).unwrap())
        .device_addr(arena.device_addr(d_sh_post).unwrap());
    rt.compute()
        .unwrap()
        .launch_kernel(
            k_dual_hc,
            GroupSize::new(8, 1, 1),
            GroupCount::new(num_wgs_x, m2 as u32, 1),
            &dual_args_m2,
            None,
            &[],
        )
        .unwrap();
    rt.compute().unwrap().synchronize().unwrap();

    let got_m2 = f16_bytes_to_f32_vec(&download_d2h_arena(
        &mut rt,
        &arena,
        d_xhc_f,
        &mut stage,
        m2 * 4 * hidden * 2,
    ));
    let ref_m2 = f16_bytes_to_f32_vec(&download_d2h_arena(
        &mut rt,
        &arena,
        d_xhc_u,
        &mut stage,
        m2 * 4 * hidden * 2,
    ));
    let cos_m2 = cosine_sim_f32(&got_m2, &ref_m2);
    let err_m2 = max_abs_err_f32(&got_m2, &ref_m2);
    eprintln!("moe_w4a16_down_reduce_stage2_hc_inject M=2: cos={cos_m2:.7}, max_abs={err_m2:.4e}");
    assert!(
        cos_m2 >= 0.99999 && err_m2 <= 1e-3,
        "M=2 MoE HC inject parity failed: cos={cos_m2}, err={err_m2}"
    );

    // Part C: M=1 moe_w4a16_down_accum_hc_inject with folded shared_dn vs unfused w4a16_linear + moe_w4a16_down_accum + hc_dual_block_inject
    let sh_w: Vec<f32> = (0..hidden * inter)
        .map(|i| det_f32(900000 + i, 0.04))
        .collect();
    let (sh_qw, sh_sc) = quantize_pack_w4a16_g128(&sh_w, hidden, inter);
    let h_sh_mid: Vec<f16> = (0..m2 * inter).map(|i| det_f16(950000 + i, 0.25)).collect();
    let mut arena_sh = DeviceArena::for_device(rt.context());
    let d_sh_qw = arena_sh.reserve(sh_qw.len() * 4).unwrap();
    let d_sh_sc = arena_sh.reserve(sh_sc.len() * 2).unwrap();
    let d_sh_mid = arena_sh.reserve(h_sh_mid.len() * 2).unwrap();
    arena_sh.materialize(rt.context()).unwrap();
    upload_h2d_arena(
        &mut rt,
        &mut arena_sh,
        d_sh_qw,
        &mut stage,
        &u32_slice_to_bytes(&sh_qw),
    );
    upload_h2d_arena(
        &mut rt,
        &mut arena_sh,
        d_sh_sc,
        &mut stage,
        &f16_slice_to_bytes(&sh_sc),
    );
    upload_h2d_arena(
        &mut rt,
        &mut arena_sh,
        d_sh_mid,
        &mut stage,
        &f16_slice_to_bytes(&h_sh_mid),
    );

    upload_h2d_arena(&mut rt, &mut arena, d_xhc_f, &mut stage, &xhc_bytes);
    upload_h2d_arena(&mut rt, &mut arena, d_xhc_u, &mut stage, &xhc_bytes);

    xedeek_l0::MoeKernels::new(&catalog)
        .moe_w4a16_down_accum_hc_inject(
            rt.compute().unwrap(),
            arena.device_addr(d_x_mid).unwrap(),
            arena.device_addr(d_qw).unwrap(),
            arena.device_addr(d_sc).unwrap(),
            arena.device_addr(d_ids).unwrap(),
            arena.device_addr(d_wts).unwrap(),
            arena.device_addr(d_xhc_f).unwrap(),
            arena.device_addr(d_mlp_post).unwrap(),
            None,
            Some(arena.device_addr(d_sh_post).unwrap()),
            Some((
                arena_sh.device_addr(d_sh_mid).unwrap(),
                arena_sh.device_addr(d_sh_qw).unwrap(),
                arena_sh.device_addr(d_sh_sc).unwrap(),
            )),
            top_k as i32,
            hidden as i32,
            inter as i32,
            0,
            None,
            &[],
        )
        .unwrap();

    xedeek_l0::W4a16Kernels::new(&catalog)
        .w4a16_linear(
            rt.compute().unwrap(),
            arena_sh.device_addr(d_sh_mid).unwrap(),
            arena_sh.device_addr(d_sh_qw).unwrap(),
            arena_sh.device_addr(d_sh_sc).unwrap(),
            arena.device_addr(d_sh_out).unwrap(),
            1,
            hidden as i32,
            inter as i32,
            None,
            None,
            &[],
        )
        .unwrap();
    xedeek_l0::MoeKernels::new(&catalog)
        .moe_w4a16_down_accum(
            rt.compute().unwrap(),
            arena.device_addr(d_x_mid).unwrap(),
            arena.device_addr(d_qw).unwrap(),
            arena.device_addr(d_sc).unwrap(),
            arena.device_addr(d_ids).unwrap(),
            arena.device_addr(d_wts).unwrap(),
            arena.device_addr(d_moe_out).unwrap(),
            top_k as i32,
            hidden as i32,
            inter as i32,
            None,
            0,
            None,
            &[],
        )
        .unwrap();
    rt.compute()
        .unwrap()
        .launch_kernel(
            k_dual_hc,
            GroupSize::new(8, 1, 1),
            GroupCount::new(num_wgs_x, 1, 1),
            &dual_args,
            None,
            &[],
        )
        .unwrap();
    rt.compute().unwrap().synchronize().unwrap();

    let got_m1_sh = f16_bytes_to_f32_vec(&download_d2h_arena(
        &mut rt,
        &arena,
        d_xhc_f,
        &mut stage,
        4 * hidden * 2,
    ));
    let ref_m1_sh = f16_bytes_to_f32_vec(&download_d2h_arena(
        &mut rt,
        &arena,
        d_xhc_u,
        &mut stage,
        4 * hidden * 2,
    ));
    let cos_m1_sh = cosine_sim_f32(&got_m1_sh, &ref_m1_sh);
    let err_m1_sh = max_abs_err_f32(&got_m1_sh, &ref_m1_sh);
    eprintln!(
        "moe_w4a16_down_accum_hc_inject_shared_dn M=1: cos={cos_m1_sh:.7}, max_abs={err_m1_sh:.4e}"
    );
    assert!(
        cos_m1_sh >= 0.99999 && err_m1_sh <= 1e-3,
        "M=1 MoE folded shared_dn parity failed: cos={cos_m1_sh}, err={err_m1_sh}"
    );

    // Part D: M=2 moe_w4a16_down_reduce_stage2_hc_inject_shared_dn vs unfused w4a16_linear + Stage 2 + hc_dual_block_inject
    upload_h2d_arena(&mut rt, &mut arena, d_xhc_f, &mut stage, &xhc_bytes);
    upload_h2d_arena(&mut rt, &mut arena, d_xhc_u, &mut stage, &xhc_bytes);

    xedeek_l0::MoeKernels::new(&catalog)
        .moe_w4a16_down_reduce_stage2_hc_inject_shared_dn(
            rt.compute().unwrap(),
            arena.device_addr(d_pair_out).unwrap(),
            arena.device_addr(d_tok_cnt).unwrap(),
            arena.device_addr(d_tok_pairs).unwrap(),
            arena_sh.device_addr(d_sh_mid).unwrap(),
            arena_sh.device_addr(d_sh_qw).unwrap(),
            arena_sh.device_addr(d_sh_sc).unwrap(),
            arena.device_addr(d_xhc_f).unwrap(),
            arena.device_addr(d_mlp_post).unwrap(),
            4,
            arena.device_addr(d_sh_post).unwrap(),
            4,
            m2 as i32,
            top_k as i32,
            hidden as i32,
            inter as i32,
            0,
            None,
            &[],
        )
        .unwrap();

    xedeek_l0::W4a16Kernels::new(&catalog)
        .w4a16_linear(
            rt.compute().unwrap(),
            arena_sh.device_addr(d_sh_mid).unwrap(),
            arena_sh.device_addr(d_sh_qw).unwrap(),
            arena_sh.device_addr(d_sh_sc).unwrap(),
            arena.device_addr(d_sh_out).unwrap(),
            m2 as i32,
            hidden as i32,
            inter as i32,
            None,
            None,
            &[],
        )
        .unwrap();
    rt.compute()
        .unwrap()
        .launch_kernel(
            k_red2,
            GroupSize::new(8, 1, 1),
            GroupCount::new(num_wgs_x, m2 as u32, 1),
            &red_args,
            None,
            &[],
        )
        .unwrap();
    rt.compute()
        .unwrap()
        .launch_kernel(
            k_dual_hc,
            GroupSize::new(8, 1, 1),
            GroupCount::new(num_wgs_x, m2 as u32, 1),
            &dual_args_m2,
            None,
            &[],
        )
        .unwrap();
    rt.compute().unwrap().synchronize().unwrap();

    let got_m2_sh = f16_bytes_to_f32_vec(&download_d2h_arena(
        &mut rt,
        &arena,
        d_xhc_f,
        &mut stage,
        m2 * 4 * hidden * 2,
    ));
    let ref_m2_sh = f16_bytes_to_f32_vec(&download_d2h_arena(
        &mut rt,
        &arena,
        d_xhc_u,
        &mut stage,
        m2 * 4 * hidden * 2,
    ));
    let cos_m2_sh = cosine_sim_f32(&got_m2_sh, &ref_m2_sh);
    let err_m2_sh = max_abs_err_f32(&got_m2_sh, &ref_m2_sh);
    eprintln!("moe_w4a16_down_reduce_stage2_hc_inject_shared_dn M=2: cos={cos_m2_sh:.7}, max_abs={err_m2_sh:.4e}");
    assert!(
        cos_m2_sh >= 0.99999 && err_m2_sh <= 1e-3,
        "M=2 MoE folded shared_dn parity failed: cos={cos_m2_sh}, err={err_m2_sh}"
    );

    rt.enter_idle().unwrap();
}

#[test]
#[ignore = "requires live Intel Arc A770 GPU"]
fn live_qwen38_qknorm_prope_kvwrite_with_idx_parity() {
    let ctx = L0Context::new().expect("L0Context::new");
    let catalog = KernelCatalog::load_from_dir(&ctx, kernels_dir()).expect("KernelCatalog");

    const N_HEADS: usize = 16;
    const N_KV_HEADS: usize = 2;
    const HEAD_DIM: usize = 256;
    const HALF_ROT: usize = 32;
    const PAGE_TOKENS: usize = 64;
    const NUM_PAGES: usize = 2;
    const MAX_POS: usize = 16;
    const Q_DIM: usize = N_HEADS * HEAD_DIM;
    const KV_DIM: usize = N_KV_HEADS * HEAD_DIM;
    const QKV_DIM: usize = Q_DIM + 2 * KV_DIM;
    const IDX_Q_HEADS: usize = 4;
    const IDX_HD: usize = 128;
    const IDX_ROW: usize = (IDX_Q_HEADS + 1) * IDX_HD;
    const COMPRESS: i32 = 4;
    const NUM_BLOCKS: usize = 4;
    const EPS: f32 = 1e-6;

    let mut rng = 0x51a7_9021_u64;
    let mut next_f = |scale: f32| -> f32 {
        rng = rng
            .wrapping_mul(6364136223846793005)
            .wrapping_add(1442695040888963407);
        let u = ((rng >> 33) as u32) as f32 / (u32::MAX as f32);
        (u * 2.0 - 1.0) * scale
    };

    let qkv_f16: Vec<f16> = (0..2 * QKV_DIM)
        .map(|_| f16::from_f32(next_f(1.2)))
        .collect();
    let q_norm: Vec<f32> = (0..HEAD_DIM).map(|_| 0.8 + next_f(0.25)).collect();
    let k_norm: Vec<f32> = (0..HEAD_DIM).map(|_| 0.8 + next_f(0.25)).collect();
    let idx_qk_f16: Vec<f16> = (0..2 * IDX_ROW)
        .map(|_| f16::from_f32(next_f(1.2)))
        .collect();
    let idx_q_norm: Vec<f32> = (0..IDX_HD).map(|_| 0.9 + next_f(0.2)).collect();
    let idx_k_norm: Vec<f32> = (0..IDX_HD).map(|_| 0.9 + next_f(0.2)).collect();
    let k_idx_init: Vec<f32> = (0..NUM_BLOCKS * IDX_HD).map(|_| next_f(0.5)).collect();

    let mut rope_cos = vec![0.0f32; MAX_POS * HALF_ROT];
    let mut rope_sin = vec![0.0f32; MAX_POS * HALF_ROT];
    for pos in 0..MAX_POS {
        for i in 0..HALF_ROT {
            let theta = (pos as f32) / 10000.0f32.powf((2 * i) as f32 / 64.0);
            rope_cos[pos * HALF_ROT + i] = theta.cos();
            rope_sin[pos * HALF_ROT + i] = theta.sin();
        }
    }
    let page_table: Vec<i32> = vec![0, 1];

    let kv_page_bytes = NUM_PAGES * N_KV_HEADS * PAGE_TOKENS * HEAD_DIM;
    let kv_scale_bytes = NUM_PAGES * N_KV_HEADS * PAGE_TOKENS * 2;
    let q_rot_bytes = 2 * Q_DIM * 2;
    let q_idx_bytes = IDX_Q_HEADS * IDX_HD * 4;
    let k_idx_bytes = NUM_BLOCKS * IDX_HD * 4;

    let mut arena = DeviceArena::for_device(&ctx);
    let d_qkv = arena.reserve(qkv_f16.len() * 2).unwrap();
    let d_q_norm = arena.reserve(q_norm.len() * 4).unwrap();
    let d_k_norm = arena.reserve(k_norm.len() * 4).unwrap();
    let d_cos = arena.reserve(rope_cos.len() * 4).unwrap();
    let d_sin = arena.reserve(rope_sin.len() * 4).unwrap();
    let d_pt = arena.reserve(page_table.len() * 4).unwrap();
    let d_idx_qk = arena.reserve(idx_qk_f16.len() * 2).unwrap();
    let d_idx_qn = arena.reserve(idx_q_norm.len() * 4).unwrap();
    let d_idx_kn = arena.reserve(idx_k_norm.len() * 4).unwrap();

    // Fused outputs
    let d_q_rot_f = arena.reserve(q_rot_bytes).unwrap();
    let d_kp_f = arena.reserve(kv_page_bytes).unwrap();
    let d_ks_f = arena.reserve(kv_scale_bytes).unwrap();
    let d_vp_f = arena.reserve(kv_page_bytes).unwrap();
    let d_vs_f = arena.reserve(kv_scale_bytes).unwrap();
    let d_q_idx_f = arena.reserve(q_idx_bytes).unwrap();
    let d_k_idx_f = arena.reserve(k_idx_bytes).unwrap();

    // Unfused reference outputs
    let d_q_rot_u = arena.reserve(q_rot_bytes).unwrap();
    let d_kp_u = arena.reserve(kv_page_bytes).unwrap();
    let d_ks_u = arena.reserve(kv_scale_bytes).unwrap();
    let d_vp_u = arena.reserve(kv_page_bytes).unwrap();
    let d_vs_u = arena.reserve(kv_scale_bytes).unwrap();
    let d_q_idx_u = arena.reserve(q_idx_bytes).unwrap();
    let d_k_idx_u = arena.reserve(k_idx_bytes).unwrap();
    arena.materialize(&ctx).unwrap();

    let stage_bytes = kv_page_bytes.max(qkv_f16.len() * 2).max(k_idx_bytes);
    let mut stage = PinnedHostBuffer::alloc_aligned(&ctx, stage_bytes).unwrap();
    let mut rt = L0Runtime::new(ctx);

    upload_h2d_arena(
        &mut rt,
        &mut arena,
        d_qkv,
        &mut stage,
        &f16_slice_to_bytes(&qkv_f16),
    );
    upload_h2d_arena(
        &mut rt,
        &mut arena,
        d_q_norm,
        &mut stage,
        &f32_slice_to_bytes(&q_norm),
    );
    upload_h2d_arena(
        &mut rt,
        &mut arena,
        d_k_norm,
        &mut stage,
        &f32_slice_to_bytes(&k_norm),
    );
    upload_h2d_arena(
        &mut rt,
        &mut arena,
        d_cos,
        &mut stage,
        &f32_slice_to_bytes(&rope_cos),
    );
    upload_h2d_arena(
        &mut rt,
        &mut arena,
        d_sin,
        &mut stage,
        &f32_slice_to_bytes(&rope_sin),
    );
    upload_h2d_arena(
        &mut rt,
        &mut arena,
        d_pt,
        &mut stage,
        &i32_slice_to_bytes(&page_table),
    );
    upload_h2d_arena(
        &mut rt,
        &mut arena,
        d_idx_qk,
        &mut stage,
        &f16_slice_to_bytes(&idx_qk_f16),
    );
    upload_h2d_arena(
        &mut rt,
        &mut arena,
        d_idx_qn,
        &mut stage,
        &f32_slice_to_bytes(&idx_q_norm),
    );
    upload_h2d_arena(
        &mut rt,
        &mut arena,
        d_idx_kn,
        &mut stage,
        &f32_slice_to_bytes(&idx_k_norm),
    );

    let k_prep = catalog
        .hot_or_find_esimd(
            Some(xedeek_l0::HotKernel::QsaIndexerPrepQk),
            KernelUnit::HcQsaPle,
            || "launch_qsa_indexer_prep_qkERN".to_owned(),
        )
        .unwrap();

    let zeros_kv = vec![0u8; kv_page_bytes];
    let zeros_sc = vec![0u8; kv_scale_bytes];
    let zeros_q_idx = vec![0u8; q_idx_bytes];
    let k_idx_init_bytes = f32_slice_to_bytes(&k_idx_init);

    let cases: [(&str, i32, i32, bool, bool); 3] = [
        (
            "M=1 pos=3 (accum, qknorm=true, q_idx=None)",
            1,
            3,
            true,
            false,
        ),
        (
            "M=2 pos=3 (straddle 3->4, qknorm=true, q_idx=Some)",
            2,
            3,
            true,
            true,
        ),
        (
            "M=2 pos=4 (overwrite+accum, qknorm=false, q_idx=None)",
            2,
            4,
            false,
            false,
        ),
    ];

    for (label, m, pos_start, has_qk_norm, write_q_idx) in cases {
        upload_h2d_arena(&mut rt, &mut arena, d_kp_f, &mut stage, &zeros_kv);
        upload_h2d_arena(&mut rt, &mut arena, d_kp_u, &mut stage, &zeros_kv);
        upload_h2d_arena(&mut rt, &mut arena, d_vp_f, &mut stage, &zeros_kv);
        upload_h2d_arena(&mut rt, &mut arena, d_vp_u, &mut stage, &zeros_kv);
        upload_h2d_arena(&mut rt, &mut arena, d_ks_f, &mut stage, &zeros_sc);
        upload_h2d_arena(&mut rt, &mut arena, d_ks_u, &mut stage, &zeros_sc);
        upload_h2d_arena(&mut rt, &mut arena, d_vs_f, &mut stage, &zeros_sc);
        upload_h2d_arena(&mut rt, &mut arena, d_vs_u, &mut stage, &zeros_sc);
        upload_h2d_arena(&mut rt, &mut arena, d_q_idx_f, &mut stage, &zeros_q_idx);
        upload_h2d_arena(&mut rt, &mut arena, d_q_idx_u, &mut stage, &zeros_q_idx);
        upload_h2d_arena(
            &mut rt,
            &mut arena,
            d_k_idx_f,
            &mut stage,
            &k_idx_init_bytes,
        );
        upload_h2d_arena(
            &mut rt,
            &mut arena,
            d_k_idx_u,
            &mut stage,
            &k_idx_init_bytes,
        );

        let qn_opt = has_qk_norm.then(|| arena.device_addr(d_q_norm).unwrap());
        let kn_opt = has_qk_norm.then(|| arena.device_addr(d_k_norm).unwrap());
        let q_idx_f_opt = write_q_idx.then(|| arena.device_addr(d_q_idx_f).unwrap());
        let q_idx_u_opt = write_q_idx.then(|| arena.device_addr(d_q_idx_u).unwrap());

        let compute = rt.compute().unwrap();
        xedeek_l0::AttnKernels::new(&catalog)
            .qknorm_prope_kvwrite_with_idx(
                compute,
                arena.device_addr(d_qkv).unwrap(),
                qn_opt,
                kn_opt,
                arena.device_addr(d_cos).unwrap(),
                arena.device_addr(d_sin).unwrap(),
                arena.device_addr(d_q_rot_f).unwrap(),
                arena.device_addr(d_kp_f).unwrap(),
                arena.device_addr(d_ks_f).unwrap(),
                arena.device_addr(d_vp_f).unwrap(),
                arena.device_addr(d_vs_f).unwrap(),
                arena.device_addr(d_pt).unwrap(),
                arena.device_addr(d_idx_qk).unwrap(),
                Some(arena.device_addr(d_idx_qn).unwrap()),
                Some(arena.device_addr(d_idx_kn).unwrap()),
                q_idx_f_opt,
                Some(arena.device_addr(d_k_idx_f).unwrap()),
                COMPRESS,
                m,
                pos_start,
                None,
                N_HEADS as i32,
                N_KV_HEADS as i32,
                EPS,
                None,
                &[],
            )
            .unwrap();

        xedeek_l0::AttnKernels::new(&catalog)
            .qknorm_prope_kvwrite(
                compute,
                arena.device_addr(d_qkv).unwrap(),
                qn_opt,
                kn_opt,
                arena.device_addr(d_cos).unwrap(),
                arena.device_addr(d_sin).unwrap(),
                arena.device_addr(d_q_rot_u).unwrap(),
                arena.device_addr(d_kp_u).unwrap(),
                arena.device_addr(d_ks_u).unwrap(),
                arena.device_addr(d_vp_u).unwrap(),
                arena.device_addr(d_vs_u).unwrap(),
                arena.device_addr(d_pt).unwrap(),
                m,
                pos_start,
                None,
                N_HEADS as i32,
                N_KV_HEADS as i32,
                EPS,
                None,
                &[],
            )
            .unwrap();

        let prep_args = LaunchArgs::new()
            .device_addr(q_idx_u_opt.unwrap_or(0))
            .device_addr(arena.device_addr(d_idx_qk).unwrap())
            .scalar_i32(m)
            .scalar_i32(IDX_ROW as i32)
            .device_addr(arena.device_addr(d_idx_qn).unwrap())
            .scalar_f32(1.0 / (IDX_HD as f32))
            .scalar_f32(EPS)
            .device_addr(arena.device_addr(d_k_idx_u).unwrap())
            .device_addr(0)
            .scalar_i32(pos_start)
            .scalar_i32(COMPRESS)
            .device_addr(arena.device_addr(d_idx_kn).unwrap())
            .scalar_f32(1.0 / (COMPRESS as f32));
        xedeek_l0::ComputeSink::launch_kernel(
            compute,
            k_prep,
            GroupSize::d1(5),
            GroupCount::d1(1),
            &prep_args,
            None,
            &[],
        )
        .unwrap();
        compute.synchronize().unwrap();

        let active_q_rot_bytes = (m as usize) * Q_DIM * 2;
        let q_rot_f =
            download_d2h_arena(&mut rt, &arena, d_q_rot_f, &mut stage, active_q_rot_bytes);
        let q_rot_u =
            download_d2h_arena(&mut rt, &arena, d_q_rot_u, &mut stage, active_q_rot_bytes);
        assert_eq!(q_rot_f, q_rot_u, "{label}: q_rot mismatch");

        let kp_f = download_d2h_arena(&mut rt, &arena, d_kp_f, &mut stage, kv_page_bytes);
        let kp_u = download_d2h_arena(&mut rt, &arena, d_kp_u, &mut stage, kv_page_bytes);
        assert_eq!(kp_f, kp_u, "{label}: k_pages mismatch");

        let ks_f = download_d2h_arena(&mut rt, &arena, d_ks_f, &mut stage, kv_scale_bytes);
        let ks_u = download_d2h_arena(&mut rt, &arena, d_ks_u, &mut stage, kv_scale_bytes);
        assert_eq!(ks_f, ks_u, "{label}: k_scales mismatch");

        let vp_f = download_d2h_arena(&mut rt, &arena, d_vp_f, &mut stage, kv_page_bytes);
        let vp_u = download_d2h_arena(&mut rt, &arena, d_vp_u, &mut stage, kv_page_bytes);
        assert_eq!(vp_f, vp_u, "{label}: v_pages mismatch");

        let vs_f = download_d2h_arena(&mut rt, &arena, d_vs_f, &mut stage, kv_scale_bytes);
        let vs_u = download_d2h_arena(&mut rt, &arena, d_vs_u, &mut stage, kv_scale_bytes);
        assert_eq!(vs_f, vs_u, "{label}: v_scales mismatch");

        let k_idx_f = download_d2h_arena(&mut rt, &arena, d_k_idx_f, &mut stage, k_idx_bytes);
        let k_idx_u = download_d2h_arena(&mut rt, &arena, d_k_idx_u, &mut stage, k_idx_bytes);
        assert_eq!(k_idx_f, k_idx_u, "{label}: k_idx_cache mismatch");

        let q_idx_f = download_d2h_arena(&mut rt, &arena, d_q_idx_f, &mut stage, q_idx_bytes);
        let q_idx_u = download_d2h_arena(&mut rt, &arena, d_q_idx_u, &mut stage, q_idx_bytes);
        assert_eq!(q_idx_f, q_idx_u, "{label}: q_idx_out mismatch");

        eprintln!("qwen38_qknorm_prope_kvwrite_with_idx {label}: bit-exact PASS");
    }

    rt.enter_idle().unwrap();
}

#[test]
#[ignore = "requires live Intel Arc A770 and compiled kernel objects"]
fn live_a770_moe_router_stage1_with_shared_gu_parity() {
    use xedeek_l0::{ComputeSink, GroupCount, GroupSize, HotKernel, KernelUnit, LaunchArgs};

    let ctx = L0Context::new().expect("L0Context::new");
    let catalog = KernelCatalog::load_from_dir(&ctx, kernels_dir()).expect("KernelCatalog");

    const NUM_EXPERTS: usize = 256;
    const HIDDEN: usize = 2048;
    const SH_INTER: usize = 512;
    const NUM_KG: usize = HIDDEN / 128;
    const NUM_SH_TILES: usize = SH_INTER / 16;

    let x_vals: Vec<f16> = (0..2 * HIDDEN).map(|i| det_f16(i + 17, 0.7)).collect();
    let router_w: Vec<f16> = (0..NUM_EXPERTS * HIDDEN)
        .map(|i| det_f16(i + 101, 0.4))
        .collect();
    let router_bias: Vec<f32> = (0..NUM_EXPERTS).map(|i| det_f32(i + 303, 0.25)).collect();
    let sh_gu_f32: Vec<f32> = (0..2 * SH_INTER * HIDDEN)
        .map(|i| det_f32(i + 509, 0.35))
        .collect();
    let (sh_qw, sh_sc) = quantize_pack_w4a16_g128(&sh_gu_f32, 2 * SH_INTER, HIDDEN);

    let mut arena = DeviceArena::for_device(&ctx);
    let d_x = arena.reserve(x_vals.len() * 2).unwrap();
    let d_rw = arena.reserve(router_w.len() * 2).unwrap();
    let d_rb = arena.reserve(router_bias.len() * 4).unwrap();
    let d_sh_qw = arena.reserve(sh_qw.len() * 4).unwrap();
    let d_sh_sc = arena.reserve(sh_sc.len() * 2).unwrap();
    let d_logits_f = arena.reserve(2 * NUM_EXPERTS * 4).unwrap();
    let d_logits_u = arena.reserve(2 * NUM_EXPERTS * 4).unwrap();
    let d_mid_f = arena.reserve(2 * SH_INTER * 2).unwrap();
    let d_mid_u = arena.reserve(2 * SH_INTER * 2).unwrap();
    arena.materialize(&ctx).unwrap();

    let stage_bytes = (sh_qw.len() * 4).max(router_w.len() * 2);
    let mut stage = PinnedHostBuffer::alloc_aligned(&ctx, stage_bytes).unwrap();
    let mut rt = L0Runtime::new(ctx);
    upload_h2d_arena(
        &mut rt,
        &mut arena,
        d_x,
        &mut stage,
        &f16_slice_to_bytes(&x_vals),
    );
    upload_h2d_arena(
        &mut rt,
        &mut arena,
        d_rw,
        &mut stage,
        &f16_slice_to_bytes(&router_w),
    );
    upload_h2d_arena(
        &mut rt,
        &mut arena,
        d_rb,
        &mut stage,
        &f32_slice_to_bytes(&router_bias),
    );
    upload_h2d_arena(
        &mut rt,
        &mut arena,
        d_sh_qw,
        &mut stage,
        &u32_slice_to_bytes(&sh_qw),
    );
    upload_h2d_arena(
        &mut rt,
        &mut arena,
        d_sh_sc,
        &mut stage,
        &f16_slice_to_bytes(&sh_sc),
    );

    let a_x = arena.device_addr(d_x).unwrap();
    let a_rw = arena.device_addr(d_rw).unwrap();
    let a_rb = arena.device_addr(d_rb).unwrap();
    let a_sh_qw = arena.device_addr(d_sh_qw).unwrap();
    let a_sh_sc = arena.device_addr(d_sh_sc).unwrap();
    let a_logits_f = arena.device_addr(d_logits_f).unwrap();
    let a_logits_u = arena.device_addr(d_logits_u).unwrap();
    let a_mid_f = arena.device_addr(d_mid_f).unwrap();
    let a_mid_u = arena.device_addr(d_mid_u).unwrap();

    for m in [1usize, 2usize] {
        let m2 = m == 2;
        let m_idx = m - 1;
        let k_fused = catalog
            .hot_or_find_esimd(
                Some(HotKernel::MoeRouterStage1WithSharedGu { m_idx }),
                KernelUnit::HcQsaPle,
                || format!("launch_moe_router_stage1_with_shared_gu_implILi{m}EE"),
            )
            .expect("fused router+shared_gu kernel");
        let k_router_u = catalog
            .hot_or_find(
                Some(HotKernel::MoeRouter512TopkStage1 { m_idx }),
                KernelUnit::HcQsaPle,
                |k| {
                    let pat = format!("launch_moe_router_512_topk_implILi{m}EE");
                    k.execution_env().simd_size == 1
                        && k.name().contains(&pat)
                        && k.name().contains("EUlNS3_7nd_item")
                },
            )
            .expect("unfused router stage1 kernel");

        let router_wgs = NUM_EXPERTS.div_ceil(4) as i32;
        let total_wgs = (router_wgs as usize + NUM_SH_TILES) as u32;
        let mut fused_args = LaunchArgs::new()
            .scalar_i32(router_wgs)
            .scalar_i32((HIDDEN / 32) as i32)
            .scalar_i32(NUM_EXPERTS as i32)
            .scalar_i32(HIDDEN as i32)
            .device_addr(a_rw)
            .device_addr(a_x)
            .device_addr(a_logits_f)
            .device_addr(a_rb)
            .scalar_i32(NUM_KG as i32)
            .scalar_i32(NUM_SH_TILES as i32)
            .device_addr(a_sh_qw)
            .device_addr(a_sh_sc)
            .device_addr(a_mid_f);
        if m2 {
            fused_args = fused_args.scalar_i32(SH_INTER as i32);
        }

        let compute = rt.compute().unwrap();
        compute
            .launch_kernel(
                k_fused,
                GroupSize::d1(16),
                GroupCount::d1(total_wgs),
                &fused_args,
                None,
                &[],
            )
            .unwrap();

        let router_u_args = LaunchArgs::new()
            .scalar_i32((HIDDEN / 32) as i32)
            .scalar_i32(NUM_EXPERTS as i32)
            .scalar_i32(HIDDEN as i32)
            .device_addr(a_rw)
            .device_addr(a_x)
            .device_addr(a_logits_u)
            .device_addr(a_rb);
        compute
            .launch_kernel(
                k_router_u,
                GroupSize::d1(32),
                GroupCount::d1(NUM_EXPERTS.div_ceil(8) as u32),
                &router_u_args,
                None,
                &[],
            )
            .unwrap();

        if m2 {
            let k_sh_u = catalog
                .hot_or_find_esimd(
                    Some(HotKernel::FusedGateUpSiluVerifyM2Sk16),
                    KernelUnit::W4a16Gemv,
                    || "launch_fused_gate_up_silu_verify_slmILi2ELi16EE".to_owned(),
                )
                .expect("unfused shared_gu M2 SK16");
            let sh_args = LaunchArgs::new()
                .scalar_i32(NUM_KG as i32)
                .scalar_i32(NUM_SH_TILES as i32)
                .device_addr(a_sh_qw)
                .device_addr(a_x)
                .scalar_i32(HIDDEN as i32)
                .device_addr(a_sh_sc)
                .device_addr(a_mid_u)
                .scalar_i32(SH_INTER as i32);
            compute
                .launch_kernel(
                    k_sh_u,
                    GroupSize::d1(16),
                    GroupCount::d1(NUM_SH_TILES as u32),
                    &sh_args,
                    None,
                    &[],
                )
                .unwrap();
        } else {
            let k_sh_u = catalog
                .hot_or_find_esimd(
                    Some(HotKernel::FusedGateUpSiluM1 {
                        sk_idx: HotKernel::silu_m1_sk_idx(16).unwrap(),
                    }),
                    KernelUnit::W4a16Gemv,
                    || "launch_fused_gate_up_silu_m1ILi16EE".to_owned(),
                )
                .expect("unfused shared_gu M1 SK16");
            let sh_args = LaunchArgs::new()
                .scalar_i32(NUM_KG as i32)
                .scalar_i32(NUM_SH_TILES as i32)
                .device_addr(a_x)
                .device_addr(a_sh_qw)
                .device_addr(a_sh_sc)
                .device_addr(a_mid_u);
            compute
                .launch_kernel(
                    k_sh_u,
                    GroupSize::d1(16),
                    GroupCount::d1(NUM_SH_TILES as u32),
                    &sh_args,
                    None,
                    &[],
                )
                .unwrap();
        }
        compute.synchronize().unwrap();

        let logits_f = bytes_to_f32_vec(&download_d2h_arena(
            &mut rt,
            &arena,
            d_logits_f,
            &mut stage,
            m * NUM_EXPERTS * 4,
        ));
        let logits_u = bytes_to_f32_vec(&download_d2h_arena(
            &mut rt,
            &arena,
            d_logits_u,
            &mut stage,
            m * NUM_EXPERTS * 4,
        ));
        let mid_f = f16_bytes_to_f32_vec(&download_d2h_arena(
            &mut rt,
            &arena,
            d_mid_f,
            &mut stage,
            m * SH_INTER * 2,
        ));
        let mid_u = f16_bytes_to_f32_vec(&download_d2h_arena(
            &mut rt,
            &arena,
            d_mid_u,
            &mut stage,
            m * SH_INTER * 2,
        ));

        let cos_l = cosine_sim_f32(&logits_f, &logits_u);
        let err_l = max_abs_err_f32(&logits_f, &logits_u);
        let cos_m = cosine_sim_f32(&mid_f, &mid_u);
        let err_m = max_abs_err_f32(&mid_f, &mid_u);
        eprintln!(
            "moe_router_stage1_with_shared_gu M={m}: router_logits cos={cos_l:.7} max_abs={err_l:.3e}, shared_mid cos={cos_m:.7} max_abs={err_m:.3e}"
        );
        assert!(
            cos_l >= 0.9999999 && err_l <= 1e-4,
            "M={m} router_logits mismatch: cos={cos_l}, max_abs={err_l}"
        );
        assert!(
            cos_m >= 0.9999999 && err_m <= 1e-4,
            "M={m} shared_mid mismatch: cos={cos_m}, max_abs={err_m}"
        );
    }

    rt.enter_idle().unwrap();
}

/// Helper building deterministic row-major NVFP4 E2M1 weights (`U8`, covering all 16 positive
/// and negative nibbles) and `FP8_E4M3FN` scales (`U8`, covering subnormals `0x01..0x07` and
/// normals `0x08..0x5F`) repacked losslessly via `xedeek_core::quant::nvfp4`.
fn make_nvfp4_matrix(n: usize, k: usize, seed: usize) -> (Vec<u32>, Vec<u8>) {
    let raw_w: Vec<u8> = (0..(n * k / 2))
        .map(|i| {
            let lo = ((i * 7 + seed * 3 + 1) & 0xF) as u8;
            let hi = ((i * 11 + seed * 5 + 9) & 0xF) as u8;
            lo | (hi << 4)
        })
        .collect();
    // Mix subnormal FP8 scales (0x01..0x07) with normal scales (0x08..0x50).
    let raw_s: Vec<u8> = (0..(n * k / 16))
        .map(|i| match (i + seed) % 10 {
            0 => 0x01,
            1 => 0x04,
            2 => 0x07,
            3 => 0x08,
            _ => (0x18 + ((i * 13 + seed * 7) % 0x38)) as u8,
        })
        .collect();
    xedeek_core::quant::nvfp4::repack_row_major_nvfp4_g16(&raw_w, &raw_s, n, k)
        .expect("repack_row_major_nvfp4_g16")
}

fn cpu_softcap(v: f32, cap: f32) -> f32 {
    if cap > 0.0 {
        cap * (v / cap).tanh()
    } else {
        v
    }
}

#[test]
#[ignore = "requires live Intel Arc A770 GPU"]
fn nvfp4_g16_dense_linear_parity_and_bandwidth_live() {
    let ctx = L0Context::new().expect("L0Context");
    let catalog = KernelCatalog::load_from_dir(&ctx, kernels_dir()).expect("KernelCatalog");
    assert!(
        catalog.has_unit(KernelUnit::Nvfp4),
        "KernelUnit::Nvfp4 must be present in zebin_pack"
    );
    let nv = Nvfp4Kernels::new(&catalog);

    // 1. Differential parity against exact CPU FP32 reference for M = 1, 4, 32
    //    (covers GEMV, XMX DPAS verify, XMX DPAS prefill, subnormal FP8 scales,
    //    negative E2M1 nibbles, ModelOpt scale_2 ~ 1e-4, and optional residual_add).
    const N: usize = 512;
    const K: usize = 512;
    const MAX_M: usize = 32;
    let global_scale = 0.000_104_631_7_f32 * 4.0;
    let (qw, sc) = make_nvfp4_matrix(N, K, 17);

    let x_f16: Vec<f16> = (0..(MAX_M * K)).map(|i| det_f16(i + 13, 0.8)).collect();
    let x_bits: Vec<u16> = x_f16.iter().map(|v| v.to_bits()).collect();
    let res_f16: Vec<f16> = (0..(MAX_M * N)).map(|i| det_f16(i + 777, 0.25)).collect();

    let mut arena = DeviceArena::for_device(&ctx);
    let d_qw = arena.reserve(qw.len() * 4).expect("d_qw");
    let d_sc = arena.reserve(sc.len()).expect("d_sc");
    let d_x = arena.reserve(MAX_M * K * 2).expect("d_x");
    let d_res = arena.reserve(MAX_M * N * 2).expect("d_res");
    let d_y = arena.reserve(MAX_M * N * 2).expect("d_y");
    arena.materialize(&ctx).expect("materialize");

    let mut stage = PinnedHostBuffer::alloc_aligned(&ctx, 16 * 1024 * 1024).expect("staging");
    let mut rt = L0Runtime::new(ctx);
    upload_h2d_arena(
        &mut rt,
        &mut arena,
        d_qw,
        &mut stage,
        &u32_slice_to_bytes(&qw),
    );
    upload_h2d_arena(&mut rt, &mut arena, d_sc, &mut stage, &sc);
    upload_h2d_arena(
        &mut rt,
        &mut arena,
        d_x,
        &mut stage,
        &f16_slice_to_bytes(&x_f16),
    );
    upload_h2d_arena(
        &mut rt,
        &mut arena,
        d_res,
        &mut stage,
        &f16_slice_to_bytes(&res_f16),
    );

    let a_qw = arena.device_addr(d_qw).expect("a_qw");
    let a_sc = arena.device_addr(d_sc).expect("a_sc");
    let a_x = arena.device_addr(d_x).expect("a_x");
    let a_res = arena.device_addr(d_res).expect("a_res");
    let a_y = arena.device_addr(d_y).expect("a_y");

    for &(m, use_res) in &[
        (1usize, false),
        (1, true),
        (4, false),
        (4, true),
        (32, true),
    ] {
        let mut ref_y = xedeek_core::quant::nvfp4::ref_gemm_nvfp4_g16(
            &x_bits[..m * K],
            &qw,
            &sc,
            global_scale,
            m,
            N,
            K,
        )
        .expect("ref_gemm_nvfp4_g16");
        if use_res {
            for (dst, &r) in ref_y.iter_mut().zip(res_f16[..m * N].iter()) {
                *dst += r.to_f32();
            }
        }
        {
            let compute = rt.compute().expect("compute");
            nv.nvfp4_linear(
                compute,
                a_x,
                a_qw,
                a_sc,
                global_scale,
                a_y,
                m as i32,
                N as i32,
                K as i32,
                use_res.then_some(a_res),
                None,
                &[],
            )
            .expect("nvfp4_linear");
            compute.synchronize().expect("sync");
        }
        let got = f16_bytes_to_f32_vec(&download_d2h_arena(
            &mut rt,
            &arena,
            d_y,
            &mut stage,
            m * N * 2,
        ));
        let cos = cosine_sim_f32(&got, &ref_y);
        let max_err = max_abs_err_f32(&got, &ref_y);
        eprintln!("[NVFP4 dense M={m:2} res={use_res:5}] cos={cos:.7} max_abs={max_err:.4e}");
        assert!(
            cos >= 0.99999 && max_err <= 2e-2,
            "NVFP4 dense M={m} res={use_res} mismatch: cos={cos}, max_abs={max_err}"
        );
    }

    // 2. Cold-L2 real A770 memory bandwidth benchmark (M = 1 GEMV, 4 x 9 MiB = 36 MiB > 16 MiB L2)
    const BN: usize = 4096;
    const BK: usize = 4096;
    const SLOTS: usize = 4;
    let qw_bytes = xedeek_core::quant::nvfp4::Nvfp4G16Spec::qweight_u32_count(BN, BK) * 4;
    let sc_bytes = xedeek_core::quant::nvfp4::Nvfp4G16Spec::scale_u8_count(BN, BK);
    let total_w_bytes = qw_bytes + sc_bytes;

    let mut bw_arena = DeviceArena::for_device(rt.context());
    let mut bw_q_handles = Vec::with_capacity(SLOTS);
    let mut bw_s_handles = Vec::with_capacity(SLOTS);
    for _ in 0..SLOTS {
        bw_q_handles.push(bw_arena.reserve(qw_bytes).expect("bw_qw"));
        bw_s_handles.push(bw_arena.reserve(sc_bytes).expect("bw_sc"));
    }
    let bw_x = bw_arena.reserve(BK * 2).expect("bw_x");
    let bw_y = bw_arena.reserve(BN * 2).expect("bw_y");
    bw_arena.materialize(rt.context()).expect("bw materialize");

    let bw_qw_addrs: Vec<u64> = bw_q_handles
        .iter()
        .map(|&h| bw_arena.device_addr(h).expect("bw_qw addr"))
        .collect();
    let bw_sc_addrs: Vec<u64> = bw_s_handles
        .iter()
        .map(|&h| bw_arena.device_addr(h).expect("bw_sc addr"))
        .collect();
    let a_bw_x = bw_arena.device_addr(bw_x).expect("a_bw_x");
    let a_bw_y = bw_arena.device_addr(bw_y).expect("a_bw_y");

    {
        let compute = rt.compute().expect("compute");
        for i in 0..8 {
            nv.nvfp4_linear(
                compute,
                a_bw_x,
                bw_qw_addrs[i % SLOTS],
                bw_sc_addrs[i % SLOTS],
                1.0e-4,
                a_bw_y,
                1,
                BN as i32,
                BK as i32,
                None,
                None,
                &[],
            )
            .expect("warmup");
        }
        compute.synchronize().expect("warmup sync");

        const ITERS: usize = 40;
        let t0 = std::time::Instant::now();
        for i in 0..ITERS {
            nv.nvfp4_linear(
                compute,
                a_bw_x,
                bw_qw_addrs[i % SLOTS],
                bw_sc_addrs[i % SLOTS],
                1.0e-4,
                a_bw_y,
                1,
                BN as i32,
                BK as i32,
                None,
                None,
                &[],
            )
            .expect("bench");
        }
        compute.synchronize().expect("bench sync");
        let elapsed_s = t0.elapsed().as_secs_f64();
        let eff_bytes = (total_w_bytes + BK * 2 + BN * 2) as f64 * (ITERS as f64);
        let gb_s = eff_bytes / elapsed_s / 1e9;
        eprintln!(
            "[NVFP4 M=1 GEMV 4096x4096 cold-L2] {:.2} us/call | effective BW = {:.1} GB/s",
            (elapsed_s * 1e6) / (ITERS as f64),
            gb_s
        );
    }

    // Large FFN shape (12288x4096, 28.3 MiB/slot x 2 = 56.6 MiB > 16 MiB L2) to amortize
    // in-order command-list launch barrier and measure steady-state GDDR6 bandwidth.
    {
        const LN: usize = 12288;
        const LK: usize = 4096;
        const LSLOTS: usize = 2;
        let lqw_bytes = xedeek_core::quant::nvfp4::Nvfp4G16Spec::qweight_u32_count(LN, LK) * 4;
        let lsc_bytes = xedeek_core::quant::nvfp4::Nvfp4G16Spec::scale_u8_count(LN, LK);
        let ltotal_w_bytes = lqw_bytes + lsc_bytes;

        let mut lg_arena = DeviceArena::for_device(rt.context());
        let mut lg_q = Vec::with_capacity(LSLOTS);
        let mut lg_s = Vec::with_capacity(LSLOTS);
        for _ in 0..LSLOTS {
            lg_q.push(lg_arena.reserve(lqw_bytes).expect("lg_qw"));
            lg_s.push(lg_arena.reserve(lsc_bytes).expect("lg_sc"));
        }
        let lg_x = lg_arena.reserve(LK * 2).expect("lg_x");
        let lg_y = lg_arena.reserve(LN * 2).expect("lg_y");
        lg_arena.materialize(rt.context()).expect("lg materialize");

        let lg_qw_addrs: Vec<u64> = lg_q
            .iter()
            .map(|&h| lg_arena.device_addr(h).expect("lg_qw addr"))
            .collect();
        let lg_sc_addrs: Vec<u64> = lg_s
            .iter()
            .map(|&h| lg_arena.device_addr(h).expect("lg_sc addr"))
            .collect();
        let a_lg_x = lg_arena.device_addr(lg_x).expect("a_lg_x");
        let a_lg_y = lg_arena.device_addr(lg_y).expect("a_lg_y");

        let compute = rt.compute().expect("compute");
        for i in 0..4 {
            nv.nvfp4_linear(
                compute,
                a_lg_x,
                lg_qw_addrs[i % LSLOTS],
                lg_sc_addrs[i % LSLOTS],
                1.0e-4,
                a_lg_y,
                1,
                LN as i32,
                LK as i32,
                None,
                None,
                &[],
            )
            .expect("lg warmup");
        }
        compute.synchronize().expect("lg warmup sync");

        const LITERS: usize = 30;
        let t0 = std::time::Instant::now();
        for i in 0..LITERS {
            nv.nvfp4_linear(
                compute,
                a_lg_x,
                lg_qw_addrs[i % LSLOTS],
                lg_sc_addrs[i % LSLOTS],
                1.0e-4,
                a_lg_y,
                1,
                LN as i32,
                LK as i32,
                None,
                None,
                &[],
            )
            .expect("lg bench");
        }
        compute.synchronize().expect("lg bench sync");
        let elapsed_s = t0.elapsed().as_secs_f64();
        let eff_bytes = (ltotal_w_bytes + LK * 2 + LN * 2) as f64 * (LITERS as f64);
        let gb_s = eff_bytes / elapsed_s / 1e9;
        eprintln!(
            "[NVFP4 M=1 GEMV 12288x4096 cold-L2] {:.2} us/call | effective BW = {:.1} GB/s",
            (elapsed_s * 1e6) / (LITERS as f64),
            gb_s
        );
    }

    rt.enter_idle().expect("idle");
}

#[test]
#[ignore = "requires live Intel Arc A770 GPU"]
fn nvfp4_g16_moe_gate_up_and_down_parity_live() {
    let ctx = L0Context::new().expect("L0Context");
    let catalog = KernelCatalog::load_from_dir(&ctx, kernels_dir()).expect("KernelCatalog");
    let nv = Nvfp4Kernels::new(&catalog);

    const NUM_EXPERTS: usize = 6;
    const TOP_K: usize = 2;
    const HIDDEN: usize = 256;
    const INTER: usize = 128;
    const MAX_M: usize = 16;

    // Distinct per-expert gate/up/down scale_2 values to verify lossless per-expert scaling.
    let gu_global_scales: Vec<f32> = (0..NUM_EXPERTS)
        .flat_map(|e| [0.000_25 * (e as f32 + 1.0), 0.000_31 * (e as f32 + 1.5)])
        .collect();
    let dn_global_scales: Vec<f32> = (0..NUM_EXPERTS)
        .map(|e| 0.000_29 * (e as f32 + 1.2))
        .collect();

    let mut all_gu_qw: Vec<u32> = Vec::new();
    let mut all_gu_sc: Vec<u8> = Vec::new();
    let mut all_dn_qw: Vec<u32> = Vec::new();
    let mut all_dn_sc: Vec<u8> = Vec::new();
    let mut cpu_g_f32: Vec<Vec<f32>> = Vec::new();
    let mut cpu_u_f32: Vec<Vec<f32>> = Vec::new();
    let mut cpu_d_f32: Vec<Vec<f32>> = Vec::new();

    for e in 0..NUM_EXPERTS {
        let (g_qw, g_sc) = make_nvfp4_matrix(INTER, HIDDEN, 100 + e * 7);
        let (u_qw, u_sc) = make_nvfp4_matrix(INTER, HIDDEN, 200 + e * 11);
        let (gu_qw, gu_sc) = xedeek_core::quant::nvfp4::interleave_nvfp4_gate_up(
            &g_qw, &g_sc, &u_qw, &u_sc, INTER, HIDDEN,
        )
        .expect("interleave");
        let (d_qw, d_sc) = make_nvfp4_matrix(HIDDEN, INTER, 300 + e * 13);

        cpu_g_f32.push(
            xedeek_core::quant::nvfp4::dequantize_unpack_nvfp4_g16(
                &g_qw,
                &g_sc,
                gu_global_scales[e * 2],
                INTER,
                HIDDEN,
            )
            .expect("deq g"),
        );
        cpu_u_f32.push(
            xedeek_core::quant::nvfp4::dequantize_unpack_nvfp4_g16(
                &u_qw,
                &u_sc,
                gu_global_scales[e * 2 + 1],
                INTER,
                HIDDEN,
            )
            .expect("deq u"),
        );
        cpu_d_f32.push(
            xedeek_core::quant::nvfp4::dequantize_unpack_nvfp4_g16(
                &d_qw,
                &d_sc,
                dn_global_scales[e],
                HIDDEN,
                INTER,
            )
            .expect("deq d"),
        );
        all_gu_qw.extend_from_slice(&gu_qw);
        all_gu_sc.extend_from_slice(&gu_sc);
        all_dn_qw.extend_from_slice(&d_qw);
        all_dn_sc.extend_from_slice(&d_sc);
    }

    let x_f16: Vec<f16> = (0..(MAX_M * HIDDEN))
        .map(|i| det_f16(i + 41, 0.7))
        .collect();
    let res_f16: Vec<f16> = (0..(MAX_M * HIDDEN))
        .map(|i| det_f16(i + 911, 0.2))
        .collect();

    let mut arena = DeviceArena::for_device(&ctx);
    let d_gu_qw = arena.reserve(all_gu_qw.len() * 4).expect("d_gu_qw");
    let d_gu_sc = arena.reserve(all_gu_sc.len()).expect("d_gu_sc");
    let d_gu_gs = arena.reserve(gu_global_scales.len() * 4).expect("d_gu_gs");
    let d_dn_qw = arena.reserve(all_dn_qw.len() * 4).expect("d_dn_qw");
    let d_dn_sc = arena.reserve(all_dn_sc.len()).expect("d_dn_sc");
    let d_dn_gs = arena.reserve(dn_global_scales.len() * 4).expect("d_dn_gs");
    let d_x = arena.reserve(MAX_M * HIDDEN * 2).expect("d_x");
    let d_res = arena.reserve(MAX_M * HIDDEN * 2).expect("d_res");
    let d_mid = arena.reserve(MAX_M * TOP_K * INTER * 2).expect("d_mid");
    let d_pair_out = arena
        .reserve(MAX_M * TOP_K * HIDDEN * 2)
        .expect("d_pair_out");
    let d_y = arena.reserve(MAX_M * HIDDEN * 2).expect("d_y");
    let d_act_ids = arena.reserve(TOP_K * 4).expect("d_act_ids");
    let d_act_wts = arena.reserve(TOP_K * 4).expect("d_act_wts");
    let d_g_slots = arena.reserve(NUM_EXPERTS * 4).expect("d_g_slots");
    let d_g_cnt = arena.reserve(NUM_EXPERTS * 4).expect("d_g_cnt");
    let d_g_tok_ids = arena.reserve(NUM_EXPERTS * MAX_M * 4).expect("d_g_tok_ids");
    let d_g_pair_ids = arena
        .reserve(NUM_EXPERTS * MAX_M * 4)
        .expect("d_g_pair_ids");
    let d_g_tok_wts = arena.reserve(NUM_EXPERTS * MAX_M * 4).expect("d_g_tok_wts");
    let d_tok_cnt = arena.reserve(MAX_M * 4).expect("d_tok_cnt");
    let d_tok_pids = arena.reserve(MAX_M * TOP_K * 4).expect("d_tok_pids");
    arena.materialize(&ctx).expect("materialize");

    let mut stage = PinnedHostBuffer::alloc_aligned(&ctx, 8 * 1024 * 1024).expect("stage");
    let mut rt = L0Runtime::new(ctx);

    upload_h2d_arena(
        &mut rt,
        &mut arena,
        d_gu_qw,
        &mut stage,
        &u32_slice_to_bytes(&all_gu_qw),
    );
    upload_h2d_arena(&mut rt, &mut arena, d_gu_sc, &mut stage, &all_gu_sc);
    upload_h2d_arena(
        &mut rt,
        &mut arena,
        d_gu_gs,
        &mut stage,
        &f32_slice_to_bytes(&gu_global_scales),
    );
    upload_h2d_arena(
        &mut rt,
        &mut arena,
        d_dn_qw,
        &mut stage,
        &u32_slice_to_bytes(&all_dn_qw),
    );
    upload_h2d_arena(&mut rt, &mut arena, d_dn_sc, &mut stage, &all_dn_sc);
    upload_h2d_arena(
        &mut rt,
        &mut arena,
        d_dn_gs,
        &mut stage,
        &f32_slice_to_bytes(&dn_global_scales),
    );
    upload_h2d_arena(
        &mut rt,
        &mut arena,
        d_x,
        &mut stage,
        &f16_slice_to_bytes(&x_f16),
    );
    upload_h2d_arena(
        &mut rt,
        &mut arena,
        d_res,
        &mut stage,
        &f16_slice_to_bytes(&res_f16),
    );

    // 1. M = 1 Active-Expert Decode (standard SwiGLU and softcapped SwiGLU + DownAccum)
    let active_ids = [4i32, 1i32];
    let active_wts = [0.63f32, 0.37f32];
    upload_h2d_arena(
        &mut rt,
        &mut arena,
        d_act_ids,
        &mut stage,
        &i32_slice_to_bytes(&active_ids),
    );
    upload_h2d_arena(
        &mut rt,
        &mut arena,
        d_act_wts,
        &mut stage,
        &f32_slice_to_bytes(&active_wts),
    );

    let a_gu_qw = arena.device_addr(d_gu_qw).unwrap();
    let a_gu_sc = arena.device_addr(d_gu_sc).unwrap();
    let a_gu_gs = arena.device_addr(d_gu_gs).unwrap();
    let a_dn_qw = arena.device_addr(d_dn_qw).unwrap();
    let a_dn_sc = arena.device_addr(d_dn_sc).unwrap();
    let a_dn_gs = arena.device_addr(d_dn_gs).unwrap();
    let a_x = arena.device_addr(d_x).unwrap();
    let a_res = arena.device_addr(d_res).unwrap();
    let a_mid = arena.device_addr(d_mid).unwrap();
    let a_pair_out = arena.device_addr(d_pair_out).unwrap();
    let a_y = arena.device_addr(d_y).unwrap();
    let a_act_ids = arena.device_addr(d_act_ids).unwrap();
    let a_act_wts = arena.device_addr(d_act_wts).unwrap();
    let a_g_slots = arena.device_addr(d_g_slots).unwrap();
    let a_g_cnt = arena.device_addr(d_g_cnt).unwrap();
    let a_g_tok_ids = arena.device_addr(d_g_tok_ids).unwrap();
    let a_g_pair_ids = arena.device_addr(d_g_pair_ids).unwrap();
    let a_g_tok_wts = arena.device_addr(d_g_tok_wts).unwrap();
    let a_tok_cnt = arena.device_addr(d_tok_cnt).unwrap();
    let a_tok_pids = arena.device_addr(d_tok_pids).unwrap();

    for &(gate_cap, up_cap) in &[(0.0f32, 0.0f32), (4.0f32, 25.0f32)] {
        {
            let compute = rt.compute().expect("compute");
            nv.moe_nvfp4_gate_up_swiglu(
                compute,
                a_x,
                a_gu_qw,
                a_gu_sc,
                a_gu_gs,
                a_act_ids,
                a_mid,
                TOP_K as i32,
                INTER as i32,
                HIDDEN as i32,
                gate_cap,
                up_cap,
                0,
                None,
                &[],
            )
            .expect("moe_nvfp4_gate_up_swiglu");
            nv.moe_nvfp4_down_accum(
                compute,
                a_mid,
                a_dn_qw,
                a_dn_sc,
                a_dn_gs,
                a_act_ids,
                a_act_wts,
                a_y,
                TOP_K as i32,
                HIDDEN as i32,
                INTER as i32,
                Some(a_res),
                0,
                None,
                &[],
            )
            .expect("moe_nvfp4_down_accum");
            compute.synchronize().expect("sync m1 moe");
        }

        let got_mid = f16_bytes_to_f32_vec(&download_d2h_arena(
            &mut rt,
            &arena,
            d_mid,
            &mut stage,
            TOP_K * INTER * 2,
        ));
        let got_y = f16_bytes_to_f32_vec(&download_d2h_arena(
            &mut rt,
            &arena,
            d_y,
            &mut stage,
            HIDDEN * 2,
        ));

        let mut ref_mid = vec![0.0f32; TOP_K * INTER];
        let mut ref_y: Vec<f32> = res_f16[..HIDDEN].iter().map(|v| v.to_f32()).collect();
        for (a, &slot_i) in active_ids.iter().enumerate() {
            let e = slot_i as usize;
            let mut mid_f16 = vec![0.0f32; INTER];
            for r in 0..INTER {
                let mut g = 0.0f64;
                let mut u = 0.0f64;
                for c in 0..HIDDEN {
                    let xv = f64::from(x_f16[c].to_f32());
                    g += xv * f64::from(cpu_g_f32[e][r * HIDDEN + c]);
                    u += xv * f64::from(cpu_u_f32[e][r * HIDDEN + c]);
                }
                let g_raw = g as f32;
                let gs = cpu_softcap(g_raw, gate_cap);
                let us = cpu_softcap(u as f32, up_cap);
                let val = (gs / (1.0 + (-g_raw.clamp(-60.0, 60.0)).exp())) * us;
                ref_mid[a * INTER + r] = val;
                mid_f16[r] = f16::from_f32(val).to_f32();
            }
            for r in 0..HIDDEN {
                let mut acc = 0.0f64;
                for c in 0..INTER {
                    acc += f64::from(mid_f16[c]) * f64::from(cpu_d_f32[e][r * INTER + c]);
                }
                ref_y[r] += (acc as f32) * active_wts[a];
            }
        }
        let cos_mid = cosine_sim_f32(&got_mid, &ref_mid);
        let err_mid = max_abs_err_f32(&got_mid, &ref_mid);
        let cos_y = cosine_sim_f32(&got_y, &ref_y);
        let err_y = max_abs_err_f32(&got_y, &ref_y);
        eprintln!(
            "[NVFP4 MoE M=1 softcap=({gate_cap},{up_cap})] mid cos={cos_mid:.7} err={err_mid:.3e} | down cos={cos_y:.7} err={err_y:.3e}"
        );
        assert!(
            cos_mid >= 0.99999 && cos_y >= 0.99999,
            "NVFP4 MoE M=1 mismatch: mid_cos={cos_mid}, y_cos={cos_y}"
        );
    }

    // 1b. Fused MoE NVFP4_G16 down + 4-tap static sconv + residual across pos = 0..5.
    {
        const INV_SQRT_5: f32 = 0.447_213_6_f32;
        let mut sconv_arena = DeviceArena::for_device(rt.context());
        let d_w_static = sconv_arena.reserve(4 * HIDDEN * 4).expect("w_static");
        let d_ring = sconv_arena.reserve(16 * HIDDEN * 2).expect("ring");
        let d_out = sconv_arena.reserve(HIDDEN * 2).expect("out");
        sconv_arena
            .materialize(rt.context())
            .expect("materialize sconv");
        let a_w_static = sconv_arena.device_addr(d_w_static).expect("a_w_static");
        let a_ring = sconv_arena.device_addr(d_ring).expect("a_ring");
        let a_out = sconv_arena.device_addr(d_out).expect("a_out");

        let w_static: Vec<f32> = (0..4 * HIDDEN)
            .map(|i| (((i * 37 + 13) % 101) as f32 - 50.0) * 0.01)
            .collect();
        upload_h2d_arena(
            &mut rt,
            &mut sconv_arena,
            d_w_static,
            &mut stage,
            &f32_slice_to_bytes(&w_static),
        );
        let zero_ring = vec![0u8; 16 * HIDDEN * 2];
        upload_h2d_arena(&mut rt, &mut sconv_arena, d_ring, &mut stage, &zero_ring);

        let mut cpu_ring = vec![0.0f32; 16 * HIDDEN];
        // Compute un-residualed down output once (same `d_mid` from softcap=(4,25) iteration).
        let mut raw_down = vec![0.0f32; HIDDEN];
        let got_mid = f16_bytes_to_f32_vec(&download_d2h_arena(
            &mut rt,
            &arena,
            d_mid,
            &mut stage,
            TOP_K * INTER * 2,
        ));
        for (a, &slot_i) in active_ids.iter().enumerate() {
            let e = slot_i as usize;
            for r in 0..HIDDEN {
                let mut acc = 0.0f64;
                for c in 0..INTER {
                    acc +=
                        f64::from(got_mid[a * INTER + c]) * f64::from(cpu_d_f32[e][r * INTER + c]);
                }
                raw_down[r] += (acc as f32) * active_wts[a];
            }
        }
        let raw_down_f16: Vec<f32> = raw_down
            .iter()
            .map(|&v| f16::from_f32(v).to_f32())
            .collect();

        for pos in 0..5i32 {
            {
                let compute = rt.compute().expect("compute");
                nv.moe_nvfp4_down_sconv_res(
                    compute,
                    a_mid,
                    a_dn_qw,
                    a_dn_sc,
                    a_dn_gs,
                    a_act_ids,
                    a_act_wts,
                    a_w_static,
                    a_ring,
                    Some(a_res),
                    a_out,
                    TOP_K as i32,
                    HIDDEN as i32,
                    INTER as i32,
                    pos,
                    None,
                    0,
                    None,
                    &[],
                )
                .expect("moe_nvfp4_down_sconv_res");
                compute.synchronize().expect("sync sconv");
            }
            let got = f16_bytes_to_f32_vec(&download_d2h_arena(
                &mut rt,
                &sconv_arena,
                d_out,
                &mut stage,
                HIDDEN * 2,
            ));
            let s0 = (pos & 15) as usize;
            let s1 = ((pos - 1) & 15) as usize;
            let s2 = ((pos - 2) & 15) as usize;
            let s3 = ((pos - 3) & 15) as usize;
            let mut ref_out = vec![0.0f32; HIDDEN];
            for c in 0..HIDDEN {
                let cur = raw_down_f16[c];
                let h1 = if pos >= 1 {
                    cpu_ring[s1 * HIDDEN + c]
                } else {
                    0.0
                };
                let h2 = if pos >= 2 {
                    cpu_ring[s2 * HIDDEN + c]
                } else {
                    0.0
                };
                let h3 = if pos >= 3 {
                    cpu_ring[s3 * HIDDEN + c]
                } else {
                    0.0
                };
                cpu_ring[s0 * HIDDEN + c] = cur;
                let y = (w_static[c] * cur
                    + w_static[HIDDEN + c] * h1
                    + w_static[2 * HIDDEN + c] * h2
                    + w_static[3 * HIDDEN + c] * h3
                    + cur)
                    * INV_SQRT_5
                    + res_f16[c].to_f32();
                ref_out[c] = y;
            }
            let cos_s = cosine_sim_f32(&got, &ref_out);
            let err_s = max_abs_err_f32(&got, &ref_out);
            assert!(
                cos_s >= 0.99999,
                "moe_nvfp4_down_sconv_res mismatch at pos={pos}: cos={cos_s} err={err_s}"
            );
        }
        eprintln!("[NVFP4 MoE down_sconv_res pos=0..5] PASS (cos >= 0.99999)");
    }

    // 2. Grouped Multi-Token Verify (M = 4, stride = 8) AND Prefill (M = 16, stride = 16)
    for &(m, stride) in &[(4usize, 8usize), (16usize, 16usize)] {
        let mut group_tok_lists: Vec<Vec<(i32, i32, f32)>> = vec![Vec::new(); NUM_EXPERTS];
        let mut tok_hot_cnt = vec![0i32; m];
        let mut tok_hot_pair_ids = vec![0i32; m * TOP_K];
        let mut pair_id = 0i32;
        for tok in 0..m {
            let e0 = (tok * 2) % NUM_EXPERTS;
            let e1 = (tok * 2 + 3) % NUM_EXPERTS;
            for (k_i, (e, w)) in [(e0, 0.58f32), (e1, 0.42f32)].into_iter().enumerate() {
                group_tok_lists[e].push((tok as i32, pair_id, w));
                tok_hot_pair_ids[tok * TOP_K + k_i] = pair_id;
                tok_hot_cnt[tok] += 1;
                pair_id += 1;
            }
        }

        let mut g_slots = Vec::new();
        let mut g_cnt = Vec::new();
        let mut g_tok_ids = Vec::new();
        let mut g_pair_ids = Vec::new();
        let mut g_tok_wts = Vec::new();
        for (e, list) in group_tok_lists.iter().enumerate() {
            if list.is_empty() {
                continue;
            }
            g_slots.push(e as i32);
            g_cnt.push(list.len() as i32);
            for slot_i in 0..stride {
                if let Some(&(t, p, w)) = list.get(slot_i) {
                    g_tok_ids.push(t);
                    g_pair_ids.push(p);
                    g_tok_wts.push(w);
                } else {
                    g_tok_ids.push(0);
                    g_pair_ids.push(0);
                    g_tok_wts.push(0.0);
                }
            }
        }
        let num_groups = g_slots.len();

        upload_h2d_arena(
            &mut rt,
            &mut arena,
            d_g_slots,
            &mut stage,
            &i32_slice_to_bytes(&g_slots),
        );
        upload_h2d_arena(
            &mut rt,
            &mut arena,
            d_g_cnt,
            &mut stage,
            &i32_slice_to_bytes(&g_cnt),
        );
        upload_h2d_arena(
            &mut rt,
            &mut arena,
            d_g_tok_ids,
            &mut stage,
            &i32_slice_to_bytes(&g_tok_ids),
        );
        upload_h2d_arena(
            &mut rt,
            &mut arena,
            d_g_pair_ids,
            &mut stage,
            &i32_slice_to_bytes(&g_pair_ids),
        );
        upload_h2d_arena(
            &mut rt,
            &mut arena,
            d_g_tok_wts,
            &mut stage,
            &f32_slice_to_bytes(&g_tok_wts),
        );
        upload_h2d_arena(
            &mut rt,
            &mut arena,
            d_tok_cnt,
            &mut stage,
            &i32_slice_to_bytes(&tok_hot_cnt),
        );
        upload_h2d_arena(
            &mut rt,
            &mut arena,
            d_tok_pids,
            &mut stage,
            &i32_slice_to_bytes(&tok_hot_pair_ids),
        );

        let gate_cap = if m == 4 { 4.0f32 } else { 0.0f32 };
        let up_cap = if m == 4 { 25.0f32 } else { 0.0f32 };

        {
            let compute = rt.compute().expect("compute");
            nv.moe_nvfp4_gate_up_swiglu_grouped(
                compute,
                a_x,
                a_gu_qw,
                a_gu_sc,
                a_gu_gs,
                a_g_slots,
                a_g_cnt,
                a_g_tok_ids,
                a_g_pair_ids,
                a_mid,
                num_groups as i32,
                stride as i32,
                INTER as i32,
                HIDDEN as i32,
                gate_cap,
                up_cap,
                None,
                &[],
            )
            .expect("moe_nvfp4_gate_up_swiglu_grouped");
            nv.moe_nvfp4_down_grouped_accum(
                compute,
                a_mid,
                a_dn_qw,
                a_dn_sc,
                a_dn_gs,
                a_g_slots,
                a_g_cnt,
                a_g_pair_ids,
                a_g_tok_wts,
                a_tok_cnt,
                a_tok_pids,
                a_pair_out,
                a_y,
                m as i32,
                TOP_K as i32,
                num_groups as i32,
                stride as i32,
                HIDDEN as i32,
                INTER as i32,
                Some(a_res),
                None,
                &[],
            )
            .expect("moe_nvfp4_down_grouped_accum");
            compute.synchronize().expect("sync grouped moe");
        }

        let got_y = f16_bytes_to_f32_vec(&download_d2h_arena(
            &mut rt,
            &arena,
            d_y,
            &mut stage,
            m * HIDDEN * 2,
        ));

        let mut ref_y: Vec<f32> = res_f16[..m * HIDDEN].iter().map(|v| v.to_f32()).collect();
        for tok in 0..m {
            let e0 = (tok * 2) % NUM_EXPERTS;
            let e1 = (tok * 2 + 3) % NUM_EXPERTS;
            for (e, w) in [(e0, 0.58f32), (e1, 0.42f32)] {
                let mut mid_f16 = vec![0.0f32; INTER];
                for r in 0..INTER {
                    let mut g = 0.0f64;
                    let mut u = 0.0f64;
                    for c in 0..HIDDEN {
                        let xv = f64::from(x_f16[tok * HIDDEN + c].to_f32());
                        g += xv * f64::from(cpu_g_f32[e][r * HIDDEN + c]);
                        u += xv * f64::from(cpu_u_f32[e][r * HIDDEN + c]);
                    }
                    let g_raw = g as f32;
                    let gs = cpu_softcap(g_raw, gate_cap);
                    let us = cpu_softcap(u as f32, up_cap);
                    mid_f16[r] =
                        f16::from_f32((gs / (1.0 + (-g_raw.clamp(-60.0, 60.0)).exp())) * us)
                            .to_f32();
                }
                for r in 0..HIDDEN {
                    let mut acc = 0.0f64;
                    for c in 0..INTER {
                        acc += f64::from(mid_f16[c]) * f64::from(cpu_d_f32[e][r * INTER + c]);
                    }
                    ref_y[tok * HIDDEN + r] += f16::from_f32((acc as f32) * w).to_f32();
                }
            }
        }
        let cos = cosine_sim_f32(&got_y, &ref_y);
        let max_err = max_abs_err_f32(&got_y, &ref_y);
        eprintln!(
            "[NVFP4 MoE grouped M={m:2} stride={stride:2} softcap=({gate_cap},{up_cap})] cos={cos:.7} max_abs={max_err:.3e}"
        );
        assert!(
            cos >= 0.99999 && max_err <= 2e-2,
            "NVFP4 MoE grouped M={m} mismatch: cos={cos}, max_abs={max_err}"
        );
    }

    rt.enter_idle().expect("idle");
}

#[test]
#[ignore = "requires live Intel Arc A770 and compiled kernel objects"]
fn live_a770_inkling_swa_attn_q8_vs_fp16_parity() {
    use xedeek_l0::{LoopKernels, SwaAttnParams};

    let ctx = L0Context::new().expect("L0Context::new");
    let catalog = KernelCatalog::load_from_dir(&ctx, kernels_dir()).expect("KernelCatalog");

    const NUM_HEADS: usize = 32;
    const NUM_KV_HEADS: usize = 4;
    const HEAD_DIM: usize = 128;
    const D_REL: usize = 16;
    const SWA_WIN: usize = 64;
    const KV_LEN: usize = 48;
    const M_VER: usize = 4;

    let q_f16: Vec<f16> = (0..M_VER * NUM_HEADS * HEAD_DIM)
        .map(|i| det_f16(i + 7, 0.8))
        .collect();
    let r_f16: Vec<f16> = (0..M_VER * NUM_HEADS * D_REL)
        .map(|i| det_f16(i + 101, 0.5))
        .collect();
    let gate_f16: Vec<f16> = (0..M_VER * NUM_HEADS * HEAD_DIM)
        .map(|i| det_f16(i + 203, 0.9))
        .collect();
    let rel_proj_f16: Vec<f16> = (0..D_REL * SWA_WIN)
        .map(|i| det_f16(i + 307, 0.25))
        .collect();
    let sinks_f16: Vec<f16> = (0..M_VER * NUM_HEADS)
        .map(|i| det_f16(i + 409, 0.6))
        .collect();

    let kv_elems = SWA_WIN * NUM_KV_HEADS * HEAD_DIM;
    let k_fp16: Vec<f16> = (0..kv_elems).map(|i| det_f16(i + 503, 1.3)).collect();
    let v_fp16: Vec<f16> = (0..kv_elems).map(|i| det_f16(i + 607, 1.1)).collect();

    let quant_per_head = |src: &[f16]| -> (Vec<u8>, Vec<f32>) {
        let n_heads_tot = SWA_WIN * NUM_KV_HEADS;
        let mut q8 = vec![0u8; kv_elems];
        let mut sc = vec![0.0f32; n_heads_tot];
        for (idx, sc_slot) in sc.iter_mut().enumerate() {
            let base = idx * HEAD_DIM;
            let mut max_abs = 0.0f32;
            for d in 0..HEAD_DIM {
                max_abs = max_abs.max(src[base + d].to_f32().abs());
            }
            let sf = if max_abs > 0.0 { max_abs / 127.0 } else { 0.0 };
            let inv = if sf > 0.0 { 1.0 / sf } else { 0.0 };
            *sc_slot = sf;
            for d in 0..HEAD_DIM {
                let q = (src[base + d].to_f32() * inv).round().clamp(-127.0, 127.0) as i8;
                q8[base + d] = q as u8;
            }
        }
        (q8, sc)
    };
    let (k_q8, k_sc) = quant_per_head(&k_fp16);
    let (v_q8, v_sc) = quant_per_head(&v_fp16);

    let mut arena = DeviceArena::for_device(&ctx);
    let d_q = arena.reserve(q_f16.len() * 2).unwrap();
    let d_r = arena.reserve(r_f16.len() * 2).unwrap();
    let d_gate = arena.reserve(gate_f16.len() * 2).unwrap();
    let d_rel_proj = arena.reserve(rel_proj_f16.len() * 2).unwrap();
    let d_sinks = arena.reserve(sinks_f16.len() * 2).unwrap();
    let d_k16 = arena.reserve(k_fp16.len() * 2).unwrap();
    let d_v16 = arena.reserve(v_fp16.len() * 2).unwrap();
    let d_kq8 = arena.reserve(k_q8.len()).unwrap();
    let d_ksc = arena.reserve(k_sc.len() * 4).unwrap();
    let d_vq8 = arena.reserve(v_q8.len()).unwrap();
    let d_vsc = arena.reserve(v_sc.len() * 4).unwrap();
    let d_out16 = arena.reserve(M_VER * NUM_HEADS * HEAD_DIM * 2).unwrap();
    let d_out8 = arena.reserve(M_VER * NUM_HEADS * HEAD_DIM * 2).unwrap();
    arena.materialize(&ctx).unwrap();

    let mut stage = PinnedHostBuffer::alloc_aligned(&ctx, kv_elems * 2).unwrap();
    let mut rt = L0Runtime::new(ctx);
    upload_h2d_arena(
        &mut rt,
        &mut arena,
        d_q,
        &mut stage,
        &f16_slice_to_bytes(&q_f16),
    );
    upload_h2d_arena(
        &mut rt,
        &mut arena,
        d_r,
        &mut stage,
        &f16_slice_to_bytes(&r_f16),
    );
    upload_h2d_arena(
        &mut rt,
        &mut arena,
        d_gate,
        &mut stage,
        &f16_slice_to_bytes(&gate_f16),
    );
    upload_h2d_arena(
        &mut rt,
        &mut arena,
        d_rel_proj,
        &mut stage,
        &f16_slice_to_bytes(&rel_proj_f16),
    );
    upload_h2d_arena(
        &mut rt,
        &mut arena,
        d_sinks,
        &mut stage,
        &f16_slice_to_bytes(&sinks_f16),
    );
    upload_h2d_arena(
        &mut rt,
        &mut arena,
        d_k16,
        &mut stage,
        &f16_slice_to_bytes(&k_fp16),
    );
    upload_h2d_arena(
        &mut rt,
        &mut arena,
        d_v16,
        &mut stage,
        &f16_slice_to_bytes(&v_fp16),
    );
    upload_h2d_arena(&mut rt, &mut arena, d_kq8, &mut stage, &k_q8);
    upload_h2d_arena(
        &mut rt,
        &mut arena,
        d_ksc,
        &mut stage,
        &f32_slice_to_bytes(&k_sc),
    );
    upload_h2d_arena(&mut rt, &mut arena, d_vq8, &mut stage, &v_q8);
    upload_h2d_arena(
        &mut rt,
        &mut arena,
        d_vsc,
        &mut stage,
        &f32_slice_to_bytes(&v_sc),
    );

    let lk = LoopKernels::new(&catalog);
    for is_global in [false, true] {
        let p = SwaAttnParams {
            num_heads: NUM_HEADS as i32,
            num_kv_heads: NUM_KV_HEADS as i32,
            head_dim: HEAD_DIM as i32,
            d_rel: D_REL as i32,
            swa_window: if is_global { 0 } else { SWA_WIN as i32 },
            max_kv_slots: SWA_WIN as i32,
            kv_len: KV_LEN as i32,
            pos: (KV_LEN - 1) as i32,
            qk_clip: 0.0,
            rel_clip: 16.0,
            log_scale_floor: 512.0,
            log_scale_alpha: 1.0,
            is_global,
            rel_extent: SWA_WIN as i32,
        };
        {
            let c = rt.compute().unwrap();
            lk.swa_attn_decode(
                c,
                arena.device_addr(d_q).unwrap(),
                Some(arena.device_addr(d_r).unwrap()),
                Some(arena.device_addr(d_gate).unwrap()),
                arena.device_addr(d_k16).unwrap(),
                arena.device_addr(d_v16).unwrap(),
                None,
                Some(arena.device_addr(d_rel_proj).unwrap()),
                None,
                Some(arena.device_addr(d_sinks).unwrap()),
                arena.device_addr(d_out16).unwrap(),
                &p,
                None,
                0,
                None,
                &[],
            )
            .unwrap();
            lk.swa_attn_decode_q8(
                c,
                arena.device_addr(d_q).unwrap(),
                Some(arena.device_addr(d_r).unwrap()),
                Some(arena.device_addr(d_gate).unwrap()),
                arena.device_addr(d_kq8).unwrap(),
                arena.device_addr(d_ksc).unwrap(),
                arena.device_addr(d_vq8).unwrap(),
                arena.device_addr(d_vsc).unwrap(),
                None,
                Some(arena.device_addr(d_rel_proj).unwrap()),
                None,
                Some(arena.device_addr(d_sinks).unwrap()),
                arena.device_addr(d_out8).unwrap(),
                &p,
                None,
                0,
                None,
                &[],
            )
            .unwrap();
            c.synchronize().unwrap();
        }
        let n_bytes = NUM_HEADS * HEAD_DIM * 2;
        let out16 = f16_bytes_to_f32_vec(&download_d2h_arena(
            &mut rt, &arena, d_out16, &mut stage, n_bytes,
        ));
        let out8 = f16_bytes_to_f32_vec(&download_d2h_arena(
            &mut rt, &arena, d_out8, &mut stage, n_bytes,
        ));
        let cos = cosine_sim_f32(&out8, &out16);
        let err = max_abs_err_f32(&out8, &out16);
        eprintln!("[SWA decode Q8 vs FP16 global={is_global}] cos={cos:.7} max_abs={err:.4e}");
        assert!(cos >= 0.999, "SWA decode Q8 mismatch: cos={cos} err={err}");

        // Verify M=4 parity
        let pv = SwaAttnParams {
            pos: (KV_LEN - M_VER) as i32,
            ..p
        };
        {
            let c = rt.compute().unwrap();
            lk.swa_attn_verify(
                c,
                arena.device_addr(d_q).unwrap(),
                Some(arena.device_addr(d_r).unwrap()),
                Some(arena.device_addr(d_gate).unwrap()),
                arena.device_addr(d_k16).unwrap(),
                arena.device_addr(d_v16).unwrap(),
                None,
                Some(arena.device_addr(d_rel_proj).unwrap()),
                None,
                Some(arena.device_addr(d_sinks).unwrap()),
                arena.device_addr(d_out16).unwrap(),
                &pv,
                M_VER as i32,
                (NUM_HEADS * HEAD_DIM) as i32,
                (NUM_HEADS * D_REL) as i32,
                (NUM_HEADS * HEAD_DIM) as i32,
                NUM_HEADS as i32,
                0,
                None,
                &[],
            )
            .unwrap();
            lk.swa_attn_verify_q8(
                c,
                arena.device_addr(d_q).unwrap(),
                Some(arena.device_addr(d_r).unwrap()),
                Some(arena.device_addr(d_gate).unwrap()),
                arena.device_addr(d_kq8).unwrap(),
                arena.device_addr(d_ksc).unwrap(),
                arena.device_addr(d_vq8).unwrap(),
                arena.device_addr(d_vsc).unwrap(),
                None,
                Some(arena.device_addr(d_rel_proj).unwrap()),
                None,
                Some(arena.device_addr(d_sinks).unwrap()),
                arena.device_addr(d_out8).unwrap(),
                &pv,
                M_VER as i32,
                (NUM_HEADS * HEAD_DIM) as i32,
                (NUM_HEADS * D_REL) as i32,
                (NUM_HEADS * HEAD_DIM) as i32,
                NUM_HEADS as i32,
                0,
                None,
                &[],
            )
            .unwrap();
            c.synchronize().unwrap();
        }
        let v_bytes = M_VER * NUM_HEADS * HEAD_DIM * 2;
        let v16 = f16_bytes_to_f32_vec(&download_d2h_arena(
            &mut rt, &arena, d_out16, &mut stage, v_bytes,
        ));
        let v8 = f16_bytes_to_f32_vec(&download_d2h_arena(
            &mut rt, &arena, d_out8, &mut stage, v_bytes,
        ));
        let vcos = cosine_sim_f32(&v8, &v16);
        let verr = max_abs_err_f32(&v8, &v16);
        eprintln!(
            "[SWA verify M=4 Q8 vs FP16 global={is_global}] cos={vcos:.7} max_abs={verr:.4e}"
        );
        assert!(
            vcos >= 0.999,
            "SWA verify Q8 mismatch: cos={vcos} err={verr}"
        );
    }
    rt.enter_idle().expect("idle");
}

#[test]
#[ignore = "requires live Intel Arc A770 and compiled kernel objects"]
fn live_a770_rank6_dhc_and_moe_router_v2_parity_and_timing() {
    use xedeek_l0::{
        ComputeSink, DhcFused2kArgs, DhcWeightFormat, GroupCount, GroupSize, HotKernel, KernelUnit,
        LaunchArgs, MiscKernels, TimestampEventPool,
    };

    let ctx = L0Context::new().expect("L0Context::new");
    let catalog = KernelCatalog::load_from_dir(&ctx, kernels_dir()).expect("KernelCatalog");
    let mut rt = L0Runtime::new(ctx.clone());
    let ts_pool = TimestampEventPool::new(&ctx, 16).expect("ts pool");

    // 1. DHC4 M=1 fused_2k parity on Qwen4 shape (H=2048, lr=256, up_k_pad=256, M=1 SK=2 kWgHTiles=2)
    const HIDDEN: usize = 2048;
    const LOWRANK: usize = 256;
    const UP_K_PAD: usize = 256;
    const EPS: f32 = 1e-6;

    let x_hc: Vec<f16> = (0..4 * HIDDEN).map(|i| det_f16(i + 5, 1.2)).collect();
    let hc_norm_w: Vec<f32> = (0..4 * HIDDEN)
        .map(|i| 0.8 + det_f32(i + 13, 0.3))
        .collect();
    let inject_w: Vec<f16> = (0..4 * 4 * HIDDEN).map(|i| det_f16(i + 29, 0.05)).collect();
    let down_f32: Vec<f32> = (0..LOWRANK * 4 * HIDDEN)
        .map(|i| det_f32(i + 41, 0.04))
        .collect();
    let up_f32: Vec<f32> = (0..4 * HIDDEN * UP_K_PAD)
        .map(|i| det_f32(i + 71, 0.08))
        .collect();
    let (down_qw, down_sc) = quantize_pack_w4a16_g128(&down_f32, LOWRANK, 4 * HIDDEN);
    let (up_qw, up_sc) = quantize_pack_w4a16_g128(&up_f32, 4 * HIDDEN, UP_K_PAD);

    let mut arena = DeviceArena::for_device(&ctx);
    let d_x_hc = arena.reserve(x_hc.len() * 2).unwrap();
    let d_norm_w = arena.reserve(hc_norm_w.len() * 4).unwrap();
    let d_inj_w = arena.reserve(inject_w.len() * 2).unwrap();
    let d_dn_qw = arena.reserve(down_qw.len() * 4).unwrap();
    let d_dn_sc = arena.reserve(down_sc.len() * 2).unwrap();
    let d_up_qw = arena.reserve(up_qw.len() * 4).unwrap();
    let d_up_sc = arena.reserve(up_sc.len() * 2).unwrap();
    let d_normed = arena.reserve(4 * HIDDEN * 2).unwrap();
    let d_mid_pad = arena.reserve(UP_K_PAD * 2).unwrap();
    let d_out_mixed = arena.reserve(HIDDEN * 2).unwrap();
    let d_out_post = arena.reserve(4 * 4).unwrap();
    arena.materialize(&ctx).unwrap();

    let mut stage = PinnedHostBuffer::alloc_aligned(&ctx, down_qw.len() * 4).unwrap();
    upload_h2d_arena(
        &mut rt,
        &mut arena,
        d_x_hc,
        &mut stage,
        &f16_slice_to_bytes(&x_hc),
    );
    upload_h2d_arena(
        &mut rt,
        &mut arena,
        d_norm_w,
        &mut stage,
        &f32_slice_to_bytes(&hc_norm_w),
    );
    upload_h2d_arena(
        &mut rt,
        &mut arena,
        d_inj_w,
        &mut stage,
        &f16_slice_to_bytes(&inject_w),
    );
    upload_h2d_arena(
        &mut rt,
        &mut arena,
        d_dn_qw,
        &mut stage,
        &u32_slice_to_bytes(&down_qw),
    );
    upload_h2d_arena(
        &mut rt,
        &mut arena,
        d_dn_sc,
        &mut stage,
        &f16_slice_to_bytes(&down_sc),
    );
    upload_h2d_arena(
        &mut rt,
        &mut arena,
        d_up_qw,
        &mut stage,
        &u32_slice_to_bytes(&up_qw),
    );
    upload_h2d_arena(
        &mut rt,
        &mut arena,
        d_up_sc,
        &mut stage,
        &f16_slice_to_bytes(&up_sc),
    );

    let misc = MiscKernels::new(&catalog);
    let args_ref = DhcFused2kArgs {
        format: DhcWeightFormat::W4A16,
        x_hc: arena.device_addr(d_x_hc).unwrap(),
        hc_norm_w: arena.device_addr(d_norm_w).unwrap(),
        inject_w_f16: Some(arena.device_addr(d_inj_w).unwrap()),
        down_w: arena.device_addr(d_dn_qw).unwrap(),
        down_s: arena.device_addr(d_dn_sc).unwrap(),
        up_w: arena.device_addr(d_up_qw).unwrap(),
        up_s: arena.device_addr(d_up_sc).unwrap(),
        hc_normed_scratch: arena.device_addr(d_normed).unwrap(),
        hc_mid_pad_scratch: arena.device_addr(d_mid_pad).unwrap(),
        out_mixed: arena.device_addr(d_out_mixed).unwrap(),
        out_post: Some(arena.device_addr(d_out_post).unwrap()),
        hidden: HIDDEN as i32,
        lowrank: LOWRANK as i32,
        up_k_pad: UP_K_PAD as i32,
        eps: EPS,
        m: 1,
        prev_block_out: None,
        prev_h_post: None,
        x_hc_injected_out: None,
    };
    {
        let c = rt.compute().unwrap();
        misc.dhc4_fused_2k(c, &args_ref, None, &[]).unwrap();
        c.synchronize().unwrap();
    }
    let out_gpu = f16_bytes_to_f32_vec(&download_d2h_arena(
        &mut rt,
        &arena,
        d_out_mixed,
        &mut stage,
        HIDDEN * 2,
    ));
    let post_gpu = bytes_to_f32_vec(&download_d2h_arena(
        &mut rt, &arena, d_out_post, &mut stage, 16,
    ));
    let (ref_mixed, ref_post) = ref_dhc4_2k(
        &x_hc, &hc_norm_w, &inject_w, &down_qw, &down_sc, &up_qw, &up_sc, 1, HIDDEN, LOWRANK,
        UP_K_PAD, EPS,
    );
    let cos_m = cosine_sim_f32(&out_gpu, &ref_mixed);
    let err_m = max_abs_err_f32(&out_gpu, &ref_mixed);
    let err_p = max_abs_err_f32(&post_gpu, &ref_post);
    eprintln!("[DHC4 M=1 Qwen4 H=2048 SK=2] cos_mixed={cos_m:.7} max_err_mixed={err_m:.4e} max_err_post={err_p:.4e}");
    assert!(cos_m >= 0.99999 && err_m <= 1e-2 && err_p <= 1e-4);

    // 2. MoE Router Stage1 + Stage2Fast256M1 parity + GPU timestamp comparison vs baseline
    const E: usize = 256;
    const TOP_K: usize = 8;
    const SH_INTER: usize = 512;
    let x_r: Vec<f16> = (0..HIDDEN).map(|i| det_f16(i + 17, 0.7)).collect();
    let rw: Vec<f16> = (0..E * HIDDEN).map(|i| det_f16(i + 101, 0.4)).collect();
    let rb: Vec<f32> = (0..E).map(|i| det_f32(i + 303, 0.25)).collect();
    let sgw: Vec<f16> = (0..HIDDEN).map(|i| det_f16(i + 77, 0.3)).collect();
    let mlp_post: Vec<f32> = vec![0.4, 0.8, 1.2, 1.6];
    let sh_gu_f32: Vec<f32> = (0..2 * SH_INTER * HIDDEN)
        .map(|i| det_f32(i + 509, 0.35))
        .collect();
    let (sh_qw, sh_sc) = quantize_pack_w4a16_g128(&sh_gu_f32, 2 * SH_INTER, HIDDEN);
    let slot_table: Vec<i16> = (0..E)
        .map(|i| if i % 11 == 0 { -1 } else { i as i16 })
        .collect();

    let mut r_arena = DeviceArena::for_device(&ctx);
    let rx = r_arena.reserve(HIDDEN * 2).unwrap();
    let rrw = r_arena.reserve(E * HIDDEN * 2).unwrap();
    let rrb = r_arena.reserve(E * 4).unwrap();
    let rsgw = r_arena.reserve(HIDDEN * 2).unwrap();
    let rmp = r_arena.reserve(16).unwrap();
    let rsh_qw = r_arena.reserve(sh_qw.len() * 4).unwrap();
    let rsh_sc = r_arena.reserve(sh_sc.len() * 2).unwrap();
    let rsl = r_arena.reserve(E * 2).unwrap();
    let r_logits_b = r_arena.reserve(E * 4).unwrap();
    let r_logits_n = r_arena.reserve(E * 4).unwrap();
    let r_mid_b = r_arena.reserve(SH_INTER * 2).unwrap();
    let r_mid_n = r_arena.reserve(SH_INTER * 2).unwrap();
    let r_ids_b = r_arena.reserve(TOP_K * 4).unwrap();
    let r_ids_n = r_arena.reserve(TOP_K * 4).unwrap();
    let r_wts_b = r_arena.reserve(TOP_K * 4).unwrap();
    let r_wts_n = r_arena.reserve(TOP_K * 4).unwrap();
    let r_sp_b = r_arena.reserve(16).unwrap();
    let r_sp_n = r_arena.reserve(16).unwrap();
    let r_hs_b = r_arena.reserve(TOP_K * 4).unwrap();
    let r_hs_n = r_arena.reserve(TOP_K * 4).unwrap();
    let r_hw_b = r_arena.reserve(TOP_K * 4).unwrap();
    let r_hw_n = r_arena.reserve(TOP_K * 4).unwrap();
    r_arena.materialize(&ctx).unwrap();

    let mut r_stage =
        PinnedHostBuffer::alloc_aligned(&ctx, (sh_qw.len() * 4).max(E * HIDDEN * 2)).unwrap();
    upload_h2d_arena(
        &mut rt,
        &mut r_arena,
        rx,
        &mut r_stage,
        &f16_slice_to_bytes(&x_r),
    );
    upload_h2d_arena(
        &mut rt,
        &mut r_arena,
        rrw,
        &mut r_stage,
        &f16_slice_to_bytes(&rw),
    );
    upload_h2d_arena(
        &mut rt,
        &mut r_arena,
        rrb,
        &mut r_stage,
        &f32_slice_to_bytes(&rb),
    );
    upload_h2d_arena(
        &mut rt,
        &mut r_arena,
        rsgw,
        &mut r_stage,
        &f16_slice_to_bytes(&sgw),
    );
    upload_h2d_arena(
        &mut rt,
        &mut r_arena,
        rmp,
        &mut r_stage,
        &f32_slice_to_bytes(&mlp_post),
    );
    upload_h2d_arena(
        &mut rt,
        &mut r_arena,
        rsh_qw,
        &mut r_stage,
        &u32_slice_to_bytes(&sh_qw),
    );
    upload_h2d_arena(
        &mut rt,
        &mut r_arena,
        rsh_sc,
        &mut r_stage,
        &f16_slice_to_bytes(&sh_sc),
    );
    let slot_bytes: Vec<u8> = slot_table.iter().flat_map(|v| v.to_le_bytes()).collect();
    upload_h2d_arena(&mut rt, &mut r_arena, rsl, &mut r_stage, &slot_bytes);

    let k_s1_base = catalog
        .hot_or_find_esimd(
            Some(HotKernel::MoeRouterStage1WithSharedGu { m_idx: 0 }),
            KernelUnit::HcQsaPle,
            || "launch_moe_router_stage1_with_shared_gu_implILi1EE".to_owned(),
        )
        .unwrap();
    let k_s2_base = catalog
        .hot_or_find(
            Some(HotKernel::MoeRouter512TopkStage2 { m_idx: 0 }),
            KernelUnit::HcQsaPle,
            |k| {
                k.execution_env().simd_size == 1
                    && k.name().contains("launch_moe_router_512_topk_implILi1EE")
                    && k.name().ends_with("nd_itemILi1EEEE0_")
            },
        )
        .unwrap();
    let k_s1_new = catalog
        .hot_or_find_esimd(
            Some(HotKernel::MoeRouterStage1SharedGuGateM1),
            KernelUnit::HcQsaPle,
            || "launch_moe_router_stage1_shared_gu_gate_m1ERN".to_owned(),
        )
        .unwrap();
    let k_s2_new = catalog
        .hot_or_find_esimd(
            Some(HotKernel::MoeRouterStage2Fast256M1),
            KernelUnit::HcQsaPle,
            || "launch_moe_router_stage2_fast_256_m1ERN".to_owned(),
        )
        .unwrap();

    let args_s1_b = LaunchArgs::new()
        .scalar_i32((E / 4) as i32)
        .scalar_i32((HIDDEN / 32) as i32)
        .scalar_i32(E as i32)
        .scalar_i32(HIDDEN as i32)
        .device_addr(r_arena.device_addr(rrw).unwrap())
        .device_addr(r_arena.device_addr(rx).unwrap())
        .device_addr(r_arena.device_addr(r_logits_b).unwrap())
        .device_addr(r_arena.device_addr(rrb).unwrap())
        .scalar_i32((HIDDEN / 128) as i32)
        .scalar_i32((SH_INTER / 16) as i32)
        .device_addr(r_arena.device_addr(rsh_qw).unwrap())
        .device_addr(r_arena.device_addr(rsh_sc).unwrap())
        .device_addr(r_arena.device_addr(r_mid_b).unwrap());
    let args_s2_b = LaunchArgs::new()
        .device_addr(r_arena.device_addr(rsgw).unwrap())
        .scalar_bool(false)
        .device_addr(r_arena.device_addr(rmp).unwrap())
        .device_addr(r_arena.device_addr(r_sp_b).unwrap())
        .scalar_i32((HIDDEN / 32) as i32)
        .scalar_i32(HIDDEN as i32)
        .device_addr(r_arena.device_addr(rx).unwrap())
        .device_addr(r_arena.device_addr(r_logits_b).unwrap())
        .scalar_i32(E as i32)
        .device_addr(r_arena.device_addr(r_ids_b).unwrap())
        .scalar_i32(TOP_K as i32)
        .device_addr(r_arena.device_addr(r_wts_b).unwrap())
        .scalar_bool(false)
        .scalar_f32(1.0)
        .scalar_i32(0)
        .scalar_bool(true)
        .scalar_f32(1.0)
        .device_addr(0)
        .device_addr(r_arena.device_addr(rsl).unwrap())
        .device_addr(r_arena.device_addr(r_hs_b).unwrap())
        .device_addr(r_arena.device_addr(r_hw_b).unwrap());

    let args_s1_n = LaunchArgs::new()
        .scalar_i32((E / 8) as i32)
        .scalar_i32((HIDDEN / 32) as i32)
        .scalar_i32(E as i32)
        .device_addr(r_arena.device_addr(rrw).unwrap())
        .scalar_i32(HIDDEN as i32)
        .device_addr(r_arena.device_addr(rx).unwrap())
        .device_addr(r_arena.device_addr(r_logits_n).unwrap())
        .device_addr(r_arena.device_addr(rrb).unwrap())
        .scalar_i32((HIDDEN / 128) as i32)
        .scalar_i32((SH_INTER / 16) as i32)
        .device_addr(r_arena.device_addr(rsh_qw).unwrap())
        .device_addr(r_arena.device_addr(rsh_sc).unwrap())
        .device_addr(r_arena.device_addr(r_mid_n).unwrap());
    let args_s2_n = LaunchArgs::new()
        .device_addr(r_arena.device_addr(rsgw).unwrap())
        .device_addr(r_arena.device_addr(r_sp_n).unwrap())
        .device_addr(r_arena.device_addr(rmp).unwrap())
        .scalar_i32((HIDDEN / 32) as i32)
        .device_addr(r_arena.device_addr(rx).unwrap())
        .scalar_i32(E as i32)
        .device_addr(r_arena.device_addr(r_logits_n).unwrap())
        .scalar_bool(false)
        .scalar_i32(TOP_K as i32)
        .scalar_f32(1.0)
        .scalar_i32(0)
        .scalar_bool(true)
        .scalar_f32(1.0)
        .device_addr(r_arena.device_addr(r_ids_n).unwrap())
        .device_addr(r_arena.device_addr(r_wts_n).unwrap())
        .device_addr(0)
        .device_addr(r_arena.device_addr(rsl).unwrap())
        .device_addr(r_arena.device_addr(r_hs_n).unwrap())
        .device_addr(r_arena.device_addr(r_hw_n).unwrap());

    let ev_s1b = ts_pool.event(0).unwrap();
    let ev_s2b = ts_pool.event(1).unwrap();
    let ev_s1n = ts_pool.event(2).unwrap();
    let ev_s2n = ts_pool.event(3).unwrap();
    let dev_info = ctx.device_info();
    let mut sum_s1b = 0.0;
    let mut sum_s2b = 0.0;
    let mut sum_s1n = 0.0;
    let mut sum_s2n = 0.0;
    const ITERS: usize = 30;
    for it in 0..(ITERS + 5) {
        ev_s1b.reset().unwrap();
        ev_s2b.reset().unwrap();
        ev_s1n.reset().unwrap();
        ev_s2n.reset().unwrap();
        let c = rt.compute().unwrap();
        c.launch_kernel(
            k_s1_base,
            GroupSize::d1(16),
            GroupCount::d1(96),
            &args_s1_b,
            Some(ev_s1b),
            &[],
        )
        .unwrap();
        c.launch_kernel(
            k_s2_base,
            GroupSize::d1(16),
            GroupCount::d1(2),
            &args_s2_b,
            Some(ev_s2b),
            &[],
        )
        .unwrap();
        c.launch_kernel(
            k_s1_new,
            GroupSize::d1(16),
            GroupCount::d1(64),
            &args_s1_n,
            Some(ev_s1n),
            &[],
        )
        .unwrap();
        c.launch_kernel(
            k_s2_new,
            GroupSize::d1(16),
            GroupCount::d1(2),
            &args_s2_n,
            Some(ev_s2n),
            &[],
        )
        .unwrap();
        c.synchronize().unwrap();
        if it >= 5 {
            let ts_us = |ev: &xedeek_l0::Event| -> f64 {
                let (s, e) = ev.query_kernel_timestamp_ticks().unwrap();
                xedeek_l0::ticks_to_ns(
                    xedeek_l0::ticks_delta(s, e, dev_info.kernel_timestamp_valid_bits),
                    dev_info.timer_resolution,
                ) / 1e3
            };
            sum_s1b += ts_us(ev_s1b);
            sum_s2b += ts_us(ev_s2b);
            sum_s1n += ts_us(ev_s1n);
            sum_s2n += ts_us(ev_s2n);
        }
    }
    eprintln!(
        "[Router warm-L2 timing] base_s1={:.2}us base_s2={:.2}us (tot={:.2}us) | new_s1={:.2}us new_s2={:.2}us (tot={:.2}us)",
        sum_s1b / ITERS as f64,
        sum_s2b / ITERS as f64,
        (sum_s1b + sum_s2b) / ITERS as f64,
        sum_s1n / ITERS as f64,
        sum_s2n / ITERS as f64,
        (sum_s1n + sum_s2n) / ITERS as f64,
    );

    let ids_b = bytes_to_i32_vec(&download_d2h_arena(
        &mut rt,
        &r_arena,
        r_ids_b,
        &mut r_stage,
        TOP_K * 4,
    ));
    let ids_n = bytes_to_i32_vec(&download_d2h_arena(
        &mut rt,
        &r_arena,
        r_ids_n,
        &mut r_stage,
        TOP_K * 4,
    ));
    let wts_b = bytes_to_f32_vec(&download_d2h_arena(
        &mut rt,
        &r_arena,
        r_wts_b,
        &mut r_stage,
        TOP_K * 4,
    ));
    let wts_n = bytes_to_f32_vec(&download_d2h_arena(
        &mut rt,
        &r_arena,
        r_wts_n,
        &mut r_stage,
        TOP_K * 4,
    ));
    let sp_b = bytes_to_f32_vec(&download_d2h_arena(
        &mut rt,
        &r_arena,
        r_sp_b,
        &mut r_stage,
        16,
    ));
    let sp_n = bytes_to_f32_vec(&download_d2h_arena(
        &mut rt,
        &r_arena,
        r_sp_n,
        &mut r_stage,
        16,
    ));
    let hs_b = bytes_to_i32_vec(&download_d2h_arena(
        &mut rt,
        &r_arena,
        r_hs_b,
        &mut r_stage,
        TOP_K * 4,
    ));
    let hs_n = bytes_to_i32_vec(&download_d2h_arena(
        &mut rt,
        &r_arena,
        r_hs_n,
        &mut r_stage,
        TOP_K * 4,
    ));
    assert_eq!(ids_b, ids_n, "router top-k ids mismatch");
    assert_eq!(hs_b, hs_n, "router hot slots mismatch");
    assert!(
        max_abs_err_f32(&wts_b, &wts_n) < 1e-5,
        "router wts mismatch"
    );
    assert!(
        max_abs_err_f32(&sp_b, &sp_n) < 1e-5,
        "router shared_hc_post mismatch"
    );

    rt.enter_idle().expect("idle");
}

fn check_q8_dpas_case(
    rt: &mut L0Runtime,
    catalog: &KernelCatalog,
    m: usize,
    n: usize,
    k: usize,
    with_bias_res: bool,
) -> (f64, f32) {
    let x: Vec<f16> = (0..m * k).map(|i| det_f16(i + 17, 0.7)).collect();
    let w_f32: Vec<f32> = (0..n * k).map(|i| det_f32(i + 31, 0.05)).collect();
    let bias: Vec<f16> = (0..n).map(|i| det_f16(i + 101, 0.5)).collect();
    let res_init: Vec<f16> = (0..m * n).map(|i| det_f16(i + 211, 0.5)).collect();

    let num_nt = n / 16;
    let num_kg = k / 128;
    let mut qw = vec![0u32; num_nt * num_kg * 32 * 16];
    let mut sc = vec![f16::ZERO; num_nt * num_kg * 16];
    let mut w_deq = vec![0.0f32; n * k];
    for row_n in 0..n {
        let nt = row_n / 16;
        let tn = row_n % 16;
        for kg in 0..num_kg {
            let mut max_a = 0.0f32;
            for i in 0..128 {
                max_a = max_a.max(w_f32[row_n * k + kg * 128 + i].abs());
            }
            let sf16 = f16::from_f32(max_a / 127.0);
            let sf32 = sf16.to_f32();
            let inv = if sf32 > 0.0 { 1.0 / sf32 } else { 0.0 };
            sc[(nt * num_kg + kg) * 16 + tn] = sf16;
            for sub in 0..32 {
                let mut p = 0u32;
                for b in 0..4 {
                    let q = (w_f32[row_n * k + kg * 128 + sub * 4 + b] * inv)
                        .round()
                        .clamp(-127.0, 127.0) as i8;
                    p |= u32::from(q as u8) << (b * 8);
                    w_deq[row_n * k + kg * 128 + sub * 4 + b] = f32::from(q) * sf32;
                }
                qw[((nt * num_kg + kg) * 32 + sub) * 16 + tn] = p;
            }
        }
    }

    let mut arena = DeviceArena::for_device(rt.context());
    let d_x = arena.reserve(x.len() * 2).unwrap();
    let d_qw = arena.reserve(qw.len() * 4).unwrap();
    let d_sc = arena.reserve(sc.len() * 2).unwrap();
    let d_bias = arena.reserve(bias.len() * 2).unwrap();
    let d_out = arena.reserve(m * n * 2).unwrap();
    arena.materialize(rt.context()).unwrap();

    let max_b = (qw.len() * 4).max(x.len() * 2).max(m * n * 2);
    let mut stage = PinnedHostBuffer::alloc_aligned(rt.context(), max_b).unwrap();
    upload_h2d_arena(rt, &mut arena, d_x, &mut stage, &f16_slice_to_bytes(&x));
    upload_h2d_arena(rt, &mut arena, d_qw, &mut stage, &u32_slice_to_bytes(&qw));
    upload_h2d_arena(rt, &mut arena, d_sc, &mut stage, &f16_slice_to_bytes(&sc));
    upload_h2d_arena(
        rt,
        &mut arena,
        d_bias,
        &mut stage,
        &f16_slice_to_bytes(&bias),
    );
    upload_h2d_arena(
        rt,
        &mut arena,
        d_out,
        &mut stage,
        &f16_slice_to_bytes(&res_init),
    );

    let out_addr = arena.device_addr(d_out).unwrap();
    xedeek_l0::W4a16Kernels::new(catalog)
        .q8_g128_linear_f16_bias_residual(
            rt.compute().unwrap(),
            arena.device_addr(d_x).unwrap(),
            arena.device_addr(d_qw).unwrap(),
            arena.device_addr(d_sc).unwrap(),
            out_addr,
            m as i32,
            n as i32,
            k as i32,
            with_bias_res.then(|| arena.device_addr(d_bias).unwrap()),
            with_bias_res.then_some(out_addr),
            None,
            &[],
        )
        .unwrap();
    rt.compute().unwrap().synchronize().unwrap();

    let got = f16_bytes_to_f32_vec(&download_d2h_arena(
        rt,
        &arena,
        d_out,
        &mut stage,
        m * n * 2,
    ));
    let mut expected = vec![0.0f32; m * n];
    for r in 0..m {
        for c in 0..n {
            let mut acc = 0.0f32;
            for j in 0..k {
                acc += x[r * k + j].to_f32() * w_deq[c * k + j];
            }
            if with_bias_res {
                acc += bias[c].to_f32() + res_init[r * n + c].to_f32();
            }
            expected[r * n + c] = f16::from_f32(acc).to_f32();
        }
    }
    (
        cosine_sim_f32(&got, &expected),
        max_abs_err_f32(&got, &expected),
    )
}

#[test]
#[ignore = "requires live Intel Arc A770 GPU"]
fn live_a770_q8_g128_dpas_prefill_parity() {
    let ctx = L0Context::new().expect("L0Context::new");
    let catalog = KernelCatalog::load_from_dir(&ctx, kernels_dir()).expect("KernelCatalog");
    let mut rt = L0Runtime::new(ctx);

    let (c16, e16) = check_q8_dpas_case(&mut rt, &catalog, 16, 272, 256, false);
    assert!(
        c16 >= 0.99999 && e16 <= 5e-3,
        "M=16 failed: cos={c16}, err={e16}"
    );

    let (c32, e32) = check_q8_dpas_case(&mut rt, &catalog, 32, 272, 512, true);
    assert!(
        c32 >= 0.99999 && e32 <= 1e-2,
        "M=32 bias+res failed: cos={c32}, err={e32}"
    );

    let (c64, e64) = check_q8_dpas_case(&mut rt, &catalog, 64, 512, 384, false);
    assert!(
        c64 >= 0.99999 && e64 <= 1e-2,
        "M=64 failed: cos={c64}, err={e64}"
    );

    let (c133, e133) = check_q8_dpas_case(&mut rt, &catalog, 133, 272, 256, true);
    assert!(
        c133 >= 0.99999 && e133 <= 1e-2,
        "M=133 tail failed: cos={c133}, err={e133}"
    );

    let (c256, e256) = check_q8_dpas_case(&mut rt, &catalog, 256, 512, 256, true);
    assert!(
        c256 >= 0.99999 && e256 <= 1e-2,
        "M=256 failed: cos={c256}, err={e256}"
    );

    let (c1, e1) = check_q8_dpas_case(&mut rt, &catalog, 1, 256, 512, true);
    assert!(
        c1 >= 0.99999 && e1 <= 5e-3,
        "M=1 bias+res failed: cos={c1}, err={e1}"
    );

    let (c4, e4) = check_q8_dpas_case(&mut rt, &catalog, 4, 256, 512, true);
    assert!(
        c4 >= 0.99999 && e4 <= 5e-3,
        "M=4 bias+res failed: cos={c4}, err={e4}"
    );

    eprintln!(
        "Q8G128 XMX DPAS parity PASS: M=16({c16:.7}) M=32({c32:.7}) M=64({c64:.7}) M=133({c133:.7}) M=256({c256:.7}) M=1({c1:.7}) M=4({c4:.7})"
    );
    rt.enter_idle().expect("idle");
}

fn check_gqa64_prefill_case(
    rt: &mut L0Runtime,
    catalog: &KernelCatalog,
    m: usize,
    pos_start: usize,
    swa_window: usize,
    swa_ring_cap: usize,
) -> (f64, f32) {
    const N_HEADS: usize = 8;
    const N_KV: usize = 2;
    const HD: usize = 64;
    const PAGE_TOK: usize = 64;

    let total_kv = pos_start + m;
    let num_pages = if swa_ring_cap > 0 {
        swa_ring_cap / PAGE_TOK
    } else {
        total_kv.div_ceil(PAGE_TOK)
    };
    let q_rot: Vec<f16> = (0..m * N_HEADS * HD).map(|i| det_f16(i + 5, 0.8)).collect();
    let k_pages: Vec<i8> = (0..num_pages * N_KV * PAGE_TOK * HD)
        .map(|i| (((i.wrapping_mul(37).wrapping_add(11)) % 201) as i32 - 100) as i8)
        .collect();
    let v_pages: Vec<i8> = (0..num_pages * N_KV * PAGE_TOK * HD)
        .map(|i| (((i.wrapping_mul(53).wrapping_add(7)) % 201) as i32 - 100) as i8)
        .collect();
    let k_scales: Vec<f16> = (0..num_pages * N_KV * PAGE_TOK)
        .map(|i| f16::from_f32(0.01 + (i % 13) as f32 * 0.002))
        .collect();
    let v_scales: Vec<f16> = (0..num_pages * N_KV * PAGE_TOK)
        .map(|i| f16::from_f32(0.01 + (i % 11) as f32 * 0.002))
        .collect();
    let page_table: Vec<i32> = (0..num_pages as i32).collect();
    let sinks: Vec<f32> = (0..N_HEADS).map(|h| -0.5 + h as f32 * 0.25).collect();

    let mut arena = DeviceArena::for_device(rt.context());
    let d_q = arena.reserve(q_rot.len() * 2).unwrap();
    let d_kp = arena.reserve(k_pages.len()).unwrap();
    let d_ks = arena.reserve(k_scales.len() * 2).unwrap();
    let d_vp = arena.reserve(v_pages.len()).unwrap();
    let d_vs = arena.reserve(v_scales.len() * 2).unwrap();
    let d_pt = arena.reserve(page_table.len() * 4).unwrap();
    let d_sinks = arena.reserve(sinks.len() * 4).unwrap();
    let d_out = arena.reserve(q_rot.len() * 2).unwrap();
    arena.materialize(rt.context()).unwrap();

    let max_b = k_pages.len().max(q_rot.len() * 2);
    let mut stage = PinnedHostBuffer::alloc_aligned(rt.context(), max_b).unwrap();
    upload_h2d_arena(rt, &mut arena, d_q, &mut stage, &f16_slice_to_bytes(&q_rot));
    let k_bytes: Vec<u8> = k_pages.iter().map(|&v| v as u8).collect();
    let v_bytes: Vec<u8> = v_pages.iter().map(|&v| v as u8).collect();
    let pt_bytes: Vec<u8> = page_table.iter().flat_map(|v| v.to_le_bytes()).collect();
    let sinks_bytes: Vec<u8> = sinks.iter().flat_map(|v| v.to_le_bytes()).collect();
    upload_h2d_arena(rt, &mut arena, d_kp, &mut stage, &k_bytes);
    upload_h2d_arena(
        rt,
        &mut arena,
        d_ks,
        &mut stage,
        &f16_slice_to_bytes(&k_scales),
    );
    upload_h2d_arena(rt, &mut arena, d_vp, &mut stage, &v_bytes);
    upload_h2d_arena(
        rt,
        &mut arena,
        d_vs,
        &mut stage,
        &f16_slice_to_bytes(&v_scales),
    );
    upload_h2d_arena(rt, &mut arena, d_pt, &mut stage, &pt_bytes);
    upload_h2d_arena(rt, &mut arena, d_sinks, &mut stage, &sinks_bytes);

    xedeek_l0::Gqa64SinkKernels::new(catalog)
        .gqa64_sink_prefill(
            rt.compute().unwrap(),
            arena.device_addr(d_q).unwrap(),
            arena.device_addr(d_kp).unwrap(),
            arena.device_addr(d_ks).unwrap(),
            arena.device_addr(d_vp).unwrap(),
            arena.device_addr(d_vs).unwrap(),
            arena.device_addr(d_pt).unwrap(),
            Some(arena.device_addr(d_sinks).unwrap()),
            arena.device_addr(d_out).unwrap(),
            m as i32,
            pos_start as i32,
            N_HEADS as i32,
            N_KV as i32,
            swa_window as i32,
            swa_ring_cap as i32,
            None,
            &[],
        )
        .unwrap();
    rt.compute().unwrap().synchronize().unwrap();

    let got = f16_bytes_to_f32_vec(&download_d2h_arena(
        rt,
        &arena,
        d_out,
        &mut stage,
        q_rot.len() * 2,
    ));
    let mut expected = vec![0.0f32; q_rot.len()];
    let gqa = N_HEADS / N_KV;
    for qi in 0..m {
        let q_pos = pos_start + qi;
        let kv_end = q_pos + 1;
        let kv_begin = if swa_window > 0 && kv_end > swa_window {
            kv_end - swa_window
        } else {
            0
        };
        for (h, &sink_h) in sinks.iter().enumerate().take(N_HEADS) {
            let kvh = h / gqa;
            let q_base = (qi * N_HEADS + h) * HD;
            let mut scores = Vec::with_capacity(kv_end - kv_begin);
            let mut max_s = sink_h;
            for t in kv_begin..kv_end {
                let eff_t = if swa_ring_cap > 0 {
                    t % swa_ring_cap
                } else {
                    t
                };
                let pid = eff_t / PAGE_TOK;
                let slot = eff_t % PAGE_TOK;
                let sc_off = (pid * N_KV + kvh) * PAGE_TOK + slot;
                let d_off = sc_off * HD;
                let mut dot = 0.0f32;
                for d in 0..HD {
                    dot += q_rot[q_base + d].to_f32() * f32::from(k_pages[d_off + d]);
                }
                let s = dot * k_scales[sc_off].to_f32() * 0.125;
                max_s = max_s.max(s);
                scores.push((s, sc_off));
            }
            let mut denom = (sink_h - max_s).exp();
            let mut acc = [0.0f32; HD];
            for &(s, sc_off) in &scores {
                let p = (s - max_s).exp();
                denom += p;
                let vs = v_scales[sc_off].to_f32() * p;
                let d_off = sc_off * HD;
                for d in 0..HD {
                    acc[d] += f32::from(v_pages[d_off + d]) * vs;
                }
            }
            let inv = 1.0 / denom;
            for d in 0..HD {
                expected[q_base + d] = f16::from_f32(acc[d] * inv).to_f32();
            }
        }
    }
    (
        cosine_sim_f32(&got, &expected),
        max_abs_err_f32(&got, &expected),
    )
}

#[test]
#[ignore = "requires live Intel Arc A770 GPU"]
fn live_a770_gqa64_sink_xmx_prefill_parity() {
    let ctx = L0Context::new().expect("L0Context::new");
    let catalog = KernelCatalog::load_from_dir(&ctx, kernels_dir()).expect("KernelCatalog");
    let mut rt = L0Runtime::new(ctx);

    let (cf, ef) = check_gqa64_prefill_case(&mut rt, &catalog, 75, 13, 0, 0);
    assert!(
        cf >= 0.9999 && ef <= 5e-3,
        "full causal GQA64 failed: cos={cf}, err={ef}"
    );

    let (cs, es) = check_gqa64_prefill_case(&mut rt, &catalog, 90, 200, 128, 256);
    assert!(
        cs >= 0.9999 && es <= 5e-3,
        "SWA ring GQA64 failed: cos={cs}, err={es}"
    );

    eprintln!("GQA64 XMX FlashPrefill parity PASS: full=({cf:.7}, {ef:.2e}), swa_ring=({cs:.7}, {es:.2e})");
    rt.enter_idle().expect("idle");
}

fn check_mla_unabsorbed_case(
    rt: &mut L0Runtime,
    catalog: &KernelCatalog,
    n_heads: usize,
    d_nope: usize,
    d_v: usize,
    m: usize,
    pos_start: usize,
    slab_kv: usize,
) -> (f64, f32) {
    const ROPE: usize = 64;
    let d_qk = d_nope + ROPE;
    let d_kvb = d_nope + d_v;
    let kv_total = pos_start + m;
    let scale = (d_qk as f32).powf(-0.5);

    let q_b: Vec<f16> = (0..m * n_heads * d_qk)
        .map(|i| det_f16(i + 13, 0.5))
        .collect();
    let kv_b_all: Vec<f16> = (0..kv_total * n_heads * d_kvb)
        .map(|i| det_f16(i + 29, 0.5))
        .collect();
    let k_pe: Vec<f16> = (0..kv_total * ROPE).map(|i| det_f16(i + 47, 0.5)).collect();

    let mut arena = DeviceArena::for_device(rt.context());
    let d_qb = arena.reserve(q_b.len() * 2).unwrap();
    let a_kvb = arena.reserve(slab_kv * n_heads * d_kvb * 2).unwrap();
    let d_kpe = arena.reserve(k_pe.len() * 2).unwrap();
    let d_so = arena.reserve(m * n_heads * d_v * 4).unwrap();
    let d_sm = arena.reserve(m * n_heads * 4).unwrap();
    let d_sl = arena.reserve(m * n_heads * 4).unwrap();
    let d_oh = arena.reserve(m * n_heads * d_v * 2).unwrap();
    arena.materialize(rt.context()).unwrap();

    let max_b = (slab_kv * n_heads * d_kvb * 2)
        .max(q_b.len() * 2)
        .max(m * n_heads * d_v * 2);
    let mut stage = PinnedHostBuffer::alloc_aligned(rt.context(), max_b).unwrap();
    upload_h2d_arena(rt, &mut arena, d_qb, &mut stage, &f16_slice_to_bytes(&q_b));
    upload_h2d_arena(
        rt,
        &mut arena,
        d_kpe,
        &mut stage,
        &f16_slice_to_bytes(&k_pe),
    );

    let mla = xedeek_l0::MlaKernels::new(catalog);
    let mut kv_start = 0usize;
    while kv_start < kv_total {
        let slab_len = (kv_total - kv_start).min(slab_kv);
        let is_last = kv_start + slab_len >= kv_total;
        let slab_slice =
            &kv_b_all[kv_start * n_heads * d_kvb..(kv_start + slab_len) * n_heads * d_kvb];
        upload_h2d_arena(
            rt,
            &mut arena,
            a_kvb,
            &mut stage,
            &f16_slice_to_bytes(slab_slice),
        );
        mla.unabsorbed_flash_prefill_slab(
            rt.compute().unwrap(),
            &xedeek_l0::MlaUnabsorbedPrefillSlabArgs {
                q_b: arena.device_addr(d_qb).unwrap(),
                kv_b: arena.device_addr(a_kvb).unwrap(),
                k_pe_f16: arena.device_addr(d_kpe).unwrap(),
                state_o: arena.device_addr(d_so).unwrap(),
                state_m: arena.device_addr(d_sm).unwrap(),
                state_l: arena.device_addr(d_sl).unwrap(),
                o_h: arena.device_addr(d_oh).unwrap(),
                m: m as i32,
                pos_start: pos_start as i32,
                kv_slab_start: kv_start as i32,
                slab_len: slab_len as i32,
                n_heads: n_heads as i32,
                d_nope: d_nope as i32,
                d_v: d_v as i32,
                softmax_scale: scale,
                is_last_slab: is_last,
            },
            None,
            &[],
        )
        .unwrap();
        rt.compute().unwrap().synchronize().unwrap();
        kv_start += slab_len;
    }

    let got = f16_bytes_to_f32_vec(&download_d2h_arena(
        rt,
        &arena,
        d_oh,
        &mut stage,
        m * n_heads * d_v * 2,
    ));
    let mut expected = vec![0.0f32; m * n_heads * d_v];
    for qi in 0..m {
        let q_pos = pos_start + qi;
        for h in 0..n_heads {
            let q_off = (qi * n_heads + h) * d_qk;
            let mut scores = Vec::with_capacity(q_pos + 1);
            let mut max_s = -1e30f32;
            for t in 0..=q_pos {
                let kv_off = (t * n_heads + h) * d_kvb;
                let mut dot = 0.0f32;
                for d in 0..d_nope {
                    dot += q_b[q_off + d].to_f32() * kv_b_all[kv_off + d].to_f32();
                }
                for d in 0..ROPE {
                    dot += q_b[q_off + d_nope + d].to_f32() * k_pe[t * ROPE + d].to_f32();
                }
                let s = dot * scale;
                max_s = max_s.max(s);
                scores.push(s);
            }
            let mut sum_p = 0.0f32;
            let mut acc = vec![0.0f32; d_v];
            for (t, &s) in scores.iter().enumerate() {
                let p = (s - max_s).exp();
                sum_p += p;
                let v_off = (t * n_heads + h) * d_kvb + d_nope;
                for d in 0..d_v {
                    acc[d] += p * kv_b_all[v_off + d].to_f32();
                }
            }
            let o_off = (qi * n_heads + h) * d_v;
            for d in 0..d_v {
                expected[o_off + d] = f16::from_f32(acc[d] / sum_p).to_f32();
            }
        }
    }
    (
        cosine_sim_f32(&got, &expected),
        max_abs_err_f32(&got, &expected),
    )
}

#[test]
#[ignore = "requires live Intel Arc A770 GPU"]
fn live_a770_mla_unabsorbed_prefill_slab_parity() {
    let ctx = L0Context::new().expect("L0Context::new");
    let catalog = KernelCatalog::load_from_dir(&ctx, kernels_dir()).expect("KernelCatalog");
    let mut rt = L0Runtime::new(ctx);

    let (cg1, eg1) = check_mla_unabsorbed_case(&mut rt, &catalog, 4, 192, 256, 70, 0, 70);
    assert!(
        cg1 >= 0.9999 && eg1 <= 5e-3,
        "GLM single-slab failed: cos={cg1}, err={eg1}"
    );

    let (cg2, eg2) = check_mla_unabsorbed_case(&mut rt, &catalog, 4, 192, 256, 70, 40, 48);
    assert!(
        cg2 >= 0.9999 && eg2 <= 5e-3,
        "GLM multi-slab failed: cos={cg2}, err={eg2}"
    );

    let (cd2, ed2) = check_mla_unabsorbed_case(&mut rt, &catalog, 4, 128, 128, 70, 40, 48);
    assert!(
        cd2 >= 0.9999 && ed2 <= 5e-3,
        "DS-V3 multi-slab failed: cos={cd2}, err={ed2}"
    );

    eprintln!(
        "MLA unabsorbed XMX FlashPrefill parity PASS: GLM1=({cg1:.7}, {eg1:.2e}), GLM_multi=({cg2:.7}, {eg2:.2e}), DSV3_multi=({cd2:.7}, {ed2:.2e})"
    );
    rt.enter_idle().expect("idle");
}

fn pack_q8_g128_matrix(w_f32: &[f32], n: usize, k: usize) -> (Vec<u32>, Vec<f16>) {
    let num_nt = n / 16;
    let num_kg = k / 128;
    let mut qw = vec![0u32; num_nt * num_kg * 32 * 16];
    let mut sc = vec![f16::ZERO; num_nt * num_kg * 16];
    for row_n in 0..n {
        let nt = row_n / 16;
        let tn = row_n % 16;
        for kg in 0..num_kg {
            let mut max_a = 0.0f32;
            for i in 0..128 {
                max_a = max_a.max(w_f32[row_n * k + kg * 128 + i].abs());
            }
            let sf16 = f16::from_f32(max_a / 127.0);
            let sf32 = sf16.to_f32();
            let inv = if sf32 > 0.0 { 1.0 / sf32 } else { 0.0 };
            sc[(nt * num_kg + kg) * 16 + tn] = sf16;
            for sub in 0..32 {
                let mut p = 0u32;
                for b in 0..4 {
                    let q = (w_f32[row_n * k + kg * 128 + sub * 4 + b] * inv)
                        .round()
                        .clamp(-127.0, 127.0) as i8;
                    p |= u32::from(q as u8) << (b * 8);
                }
                qw[((nt * num_kg + kg) * 32 + sub) * 16 + tn] = p;
            }
        }
    }
    (qw, sc)
}

fn ref_q8_g128_gate_up_silu(
    x: &[f16],
    g_qw: &[u32],
    g_sc: &[f16],
    u_qw: &[u32],
    u_sc: &[f16],
    m: usize,
    n: usize,
    k: usize,
) -> Vec<f32> {
    let num_kg = k / 128;
    let mut exp = vec![0.0f32; m * n];
    for row_m in 0..m {
        for row_n in 0..n {
            let nt = row_n / 16;
            let tn = row_n % 16;
            let mut g_acc = 0.0f32;
            let mut u_acc = 0.0f32;
            for kg in 0..num_kg {
                let sg = g_sc[(nt * num_kg + kg) * 16 + tn].to_f32();
                let su = u_sc[(nt * num_kg + kg) * 16 + tn].to_f32();
                let mut gg = 0.0f32;
                let mut ug = 0.0f32;
                for sub in 0..32 {
                    let gp = g_qw[((nt * num_kg + kg) * 32 + sub) * 16 + tn];
                    let up = u_qw[((nt * num_kg + kg) * 32 + sub) * 16 + tn];
                    for b in 0..4 {
                        let xv = x[row_m * k + kg * 128 + sub * 4 + b].to_f32();
                        gg += f32::from((gp >> (b * 8)) as u8 as i8) * xv;
                        ug += f32::from((up >> (b * 8)) as u8 as i8) * xv;
                    }
                }
                g_acc += gg * sg;
                u_acc += ug * su;
            }
            let silu_g = g_acc / (1.0f32 + (-g_acc).exp());
            exp[row_m * n + row_n] = f16::from_f32(silu_g * u_acc).to_f32();
        }
    }
    exp
}

fn check_q8_gate_up_silu_case(
    rt: &mut L0Runtime,
    catalog: &KernelCatalog,
    m: usize,
    n: usize,
    k: usize,
) -> (f64, f32) {
    let x: Vec<f16> = (0..m * k).map(|i| det_f16(i + 17, 0.7)).collect();
    let gw_f32: Vec<f32> = (0..n * k).map(|i| det_f32(i + 31, 0.04)).collect();
    let uw_f32: Vec<f32> = (0..n * k).map(|i| det_f32(i + 73, 0.04)).collect();
    let (g_qw, g_sc) = pack_q8_g128_matrix(&gw_f32, n, k);
    let (u_qw, u_sc) = pack_q8_g128_matrix(&uw_f32, n, k);

    let mut arena = DeviceArena::for_device(rt.context());
    let d_x = arena.reserve(x.len() * 2).unwrap();
    let d_gqw = arena.reserve(g_qw.len() * 4).unwrap();
    let d_gsc = arena.reserve(g_sc.len() * 2).unwrap();
    let d_uqw = arena.reserve(u_qw.len() * 4).unwrap();
    let d_usc = arena.reserve(u_sc.len() * 2).unwrap();
    let d_out = arena.reserve(m * n * 2).unwrap();
    arena.materialize(rt.context()).unwrap();

    let max_b = (g_qw.len() * 4).max(x.len() * 2).max(m * n * 2);
    let mut stage = PinnedHostBuffer::alloc_aligned(rt.context(), max_b).unwrap();
    upload_h2d_arena(rt, &mut arena, d_x, &mut stage, &f16_slice_to_bytes(&x));
    upload_h2d_arena(
        rt,
        &mut arena,
        d_gqw,
        &mut stage,
        &u32_slice_to_bytes(&g_qw),
    );
    upload_h2d_arena(
        rt,
        &mut arena,
        d_gsc,
        &mut stage,
        &f16_slice_to_bytes(&g_sc),
    );
    upload_h2d_arena(
        rt,
        &mut arena,
        d_uqw,
        &mut stage,
        &u32_slice_to_bytes(&u_qw),
    );
    upload_h2d_arena(
        rt,
        &mut arena,
        d_usc,
        &mut stage,
        &f16_slice_to_bytes(&u_sc),
    );

    xedeek_l0::W4a16Kernels::new(catalog)
        .q8_g128_gate_up_silu_f16(
            rt.compute().unwrap(),
            arena.device_addr(d_x).unwrap(),
            arena.device_addr(d_gqw).unwrap(),
            arena.device_addr(d_gsc).unwrap(),
            arena.device_addr(d_uqw).unwrap(),
            arena.device_addr(d_usc).unwrap(),
            arena.device_addr(d_out).unwrap(),
            m as i32,
            n as i32,
            k as i32,
            None,
            &[],
        )
        .unwrap();
    rt.compute().unwrap().synchronize().unwrap();

    let got = f16_bytes_to_f32_vec(&download_d2h_arena(
        rt,
        &arena,
        d_out,
        &mut stage,
        m * n * 2,
    ));
    let exp = ref_q8_g128_gate_up_silu(&x, &g_qw, &g_sc, &u_qw, &u_sc, m, n, k);
    (cosine_sim_f32(&got, &exp), max_abs_err_f32(&got, &exp))
}

#[test]
#[ignore = "requires live Intel Arc A770 GPU"]
fn live_a770_q8_g128_gate_up_silu_parity() {
    let ctx = L0Context::new().expect("L0Context::new");
    let catalog = KernelCatalog::load_from_dir(&ctx, kernels_dir()).expect("KernelCatalog");
    let mut rt = L0Runtime::new(ctx);

    let (c1, e1) = check_q8_gate_up_silu_case(&mut rt, &catalog, 1, 1536, 2048);
    assert!(c1 >= 0.9999 && e1 <= 1e-2, "M=1 failed: cos={c1}, err={e1}");
    let (c4, e4) = check_q8_gate_up_silu_case(&mut rt, &catalog, 4, 256, 2048);
    assert!(c4 >= 0.9999 && e4 <= 1e-2, "M=4 failed: cos={c4}, err={e4}");

    eprintln!(
        "Q8G128 fused gate+up+SiLU parity PASS: M1=({c1:.7}, {e1:.2e}), M4=({c4:.7}, {e4:.2e})"
    );
    rt.enter_idle().expect("idle");
}

fn check_mla_absorbed_decode_case(
    rt: &mut L0Runtime,
    catalog: &KernelCatalog,
    n_heads: usize,
    d_nope: usize,
    kv_len: usize,
    num_splits: i32,
) -> (f64, f32) {
    const LORA: usize = 512;
    const ROPE: usize = 64;
    const GRPS: usize = 16;
    let d_qk = d_nope + ROPE;
    let scale = 1.0f32 / (d_qk as f32).sqrt();

    let q_abs: Vec<f16> = (0..n_heads * LORA).map(|i| det_f16(i + 5, 0.25)).collect();
    let q_b: Vec<f16> = (0..n_heads * d_qk).map(|i| det_f16(i + 19, 0.25)).collect();
    let c_kv_i8: Vec<u8> = (0..kv_len * LORA)
        .map(|i| (((i * 37 + 13) % 251) as i32 - 125) as i8 as u8)
        .collect();
    let c_kv_sc: Vec<f16> = (0..kv_len * GRPS)
        .map(|i| f16::from_f32(0.002 + ((i * 11 + 3) % 17) as f32 * 0.0005))
        .collect();
    let k_pe: Vec<f16> = (0..kv_len * ROPE).map(|i| det_f16(i + 41, 0.3)).collect();

    let mut arena = DeviceArena::for_device(rt.context());
    let d_qa = arena.reserve(q_abs.len() * 2).unwrap();
    let d_qb = arena.reserve(q_b.len() * 2).unwrap();
    let d_ci = arena.reserve(c_kv_i8.len()).unwrap();
    let d_cs = arena.reserve(c_kv_sc.len() * 2).unwrap();
    let d_kp = arena.reserve(k_pe.len() * 2).unwrap();
    let d_out = arena.reserve(n_heads * LORA * 2).unwrap();
    let d_po = arena
        .reserve(n_heads * (num_splits as usize) * LORA * 4)
        .unwrap();
    let d_pm = arena.reserve(n_heads * (num_splits as usize) * 4).unwrap();
    let d_pl = arena.reserve(n_heads * (num_splits as usize) * 4).unwrap();
    arena.materialize(rt.context()).unwrap();

    let max_b = c_kv_i8
        .len()
        .max(q_abs.len() * 2)
        .max(q_b.len() * 2)
        .max(k_pe.len() * 2)
        .max(n_heads * LORA * 2);
    let mut stage = PinnedHostBuffer::alloc_aligned(rt.context(), max_b).unwrap();
    upload_h2d_arena(
        rt,
        &mut arena,
        d_qa,
        &mut stage,
        &f16_slice_to_bytes(&q_abs),
    );
    upload_h2d_arena(rt, &mut arena, d_qb, &mut stage, &f16_slice_to_bytes(&q_b));
    upload_h2d_arena(rt, &mut arena, d_ci, &mut stage, &c_kv_i8);
    upload_h2d_arena(
        rt,
        &mut arena,
        d_cs,
        &mut stage,
        &f16_slice_to_bytes(&c_kv_sc),
    );
    upload_h2d_arena(rt, &mut arena, d_kp, &mut stage, &f16_slice_to_bytes(&k_pe));

    xedeek_l0::MlaKernels::new(catalog)
        .absorbed_decode(
            rt.compute().unwrap(),
            &xedeek_l0::MlaAbsorbedDecodeArgs {
                q_abs: arena.device_addr(d_qa).unwrap(),
                q_b: arena.device_addr(d_qb).unwrap(),
                c_kv_i8: arena.device_addr(d_ci).unwrap(),
                c_kv_sc: arena.device_addr(d_cs).unwrap(),
                k_pe_f16: arena.device_addr(d_kp).unwrap(),
                o_latent: arena.device_addr(d_out).unwrap(),
                part_o: arena.device_addr(d_po).unwrap(),
                part_m: arena.device_addr(d_pm).unwrap(),
                part_l: arena.device_addr(d_pl).unwrap(),
                m: 1,
                pos_start: (kv_len - 1) as i32,
                n_heads: n_heads as i32,
                d_nope: d_nope as i32,
                softmax_scale: scale,
                num_splits,
            },
            None,
            &[],
        )
        .unwrap();
    rt.compute().unwrap().synchronize().unwrap();

    let got = f16_bytes_to_f32_vec(&download_d2h_arena(
        rt,
        &arena,
        d_out,
        &mut stage,
        n_heads * LORA * 2,
    ));

    let mut exp = vec![0.0f32; n_heads * LORA];
    for h in 0..n_heads {
        let mut scores = Vec::with_capacity(kv_len);
        let mut max_s = -1e30f32;
        for t in 0..kv_len {
            let mut dot = 0.0f32;
            for d in 0..ROPE {
                dot += q_b[h * d_qk + d_nope + d].to_f32() * k_pe[t * ROPE + d].to_f32();
            }
            for g in 0..GRPS {
                let sc = c_kv_sc[t * GRPS + g].to_f32();
                for j in 0..32 {
                    let dim = g * 32 + j;
                    let kv = f32::from(c_kv_i8[t * LORA + dim] as i8) * sc;
                    dot += q_abs[h * LORA + dim].to_f32() * kv;
                }
            }
            let s = dot * scale;
            max_s = max_s.max(s);
            scores.push(s);
        }
        let mut sum_p = 0.0f32;
        let mut acc = vec![0.0f32; LORA];
        for (t, &s) in scores.iter().enumerate() {
            let p = (s - max_s).exp();
            sum_p += p;
            for g in 0..GRPS {
                let sc = c_kv_sc[t * GRPS + g].to_f32();
                for j in 0..32 {
                    let dim = g * 32 + j;
                    acc[dim] += p * f32::from(c_kv_i8[t * LORA + dim] as i8) * sc;
                }
            }
        }
        for d in 0..LORA {
            exp[h * LORA + d] = f16::from_f32(acc[d] / sum_p).to_f32();
        }
    }
    (cosine_sim_f32(&got, &exp), max_abs_err_f32(&got, &exp))
}

#[test]
#[ignore = "requires live Intel Arc A770 GPU"]
fn live_a770_mla_absorbed_decode_split64_parity() {
    let ctx = L0Context::new().expect("L0Context::new");
    let catalog = KernelCatalog::load_from_dir(&ctx, kernels_dir()).expect("KernelCatalog");
    let mut rt = L0Runtime::new(ctx);

    let (c_s1, e_s1) = check_mla_absorbed_decode_case(&mut rt, &catalog, 20, 192, 5, 1);
    assert!(
        c_s1 >= 0.9999 && e_s1 <= 3e-3,
        "SINGLE_SPLIT H=20 failed: cos={c_s1}, err={e_s1}"
    );
    let (c_s16, e_s16) = check_mla_absorbed_decode_case(&mut rt, &catalog, 20, 192, 137, 16);
    assert!(
        c_s16 >= 0.9999 && e_s16 <= 3e-3,
        "S16 H=20 failed: cos={c_s16}, err={e_s16}"
    );
    let (c_s64, e_s64) = check_mla_absorbed_decode_case(&mut rt, &catalog, 20, 192, 1024, 64);
    assert!(
        c_s64 >= 0.9999 && e_s64 <= 3e-3,
        "S64 H=20 failed: cos={c_s64}, err={e_s64}"
    );
    let (c_ds, e_ds) = check_mla_absorbed_decode_case(&mut rt, &catalog, 128, 128, 259, 32);
    assert!(
        c_ds >= 0.9999 && e_ds <= 3e-3,
        "S32 H=128 failed: cos={c_ds}, err={e_ds}"
    );

    eprintln!(
        "MLA absorbed_decode parity PASS: S1=({c_s1:.7},{e_s1:.2e}), S16=({c_s16:.7},{e_s16:.2e}), S64=({c_s64:.7},{e_s64:.2e}), DSV3_H128=({c_ds:.7},{e_ds:.2e})"
    );
    rt.enter_idle().expect("idle");
}

fn check_mla_router_m1_case(
    rt: &mut L0Runtime,
    catalog: &KernelCatalog,
    hidden: usize,
    num_experts: usize,
    top_k: usize,
    n_group: usize,
    topk_group: usize,
) -> (bool, f64) {
    let x: Vec<f16> = (0..hidden).map(|i| det_f16(i + 7, 0.9)).collect();
    let gate_w: Vec<f16> = (0..num_experts * hidden)
        .map(|i| det_f16(i + 29, 0.15))
        .collect();
    let e_bias: Vec<f32> = (0..num_experts).map(|i| det_f32(i + 53, 0.25)).collect();

    let mut arena = DeviceArena::for_device(rt.context());
    let d_x = arena.reserve(x.len() * 2).unwrap();
    let d_w = arena.reserve(gate_w.len() * 2).unwrap();
    let d_b = arena.reserve(e_bias.len() * 4).unwrap();
    let d_logits = arena.reserve(num_experts * 4).unwrap();
    let d_ids_ref = arena.reserve(top_k * 4).unwrap();
    let d_wts_ref = arena.reserve(top_k * 4).unwrap();
    let d_ids_m1 = arena.reserve(top_k * 4).unwrap();
    let d_wts_m1 = arena.reserve(top_k * 4).unwrap();
    arena.materialize(rt.context()).unwrap();

    let max_b = (gate_w.len() * 2).max(x.len() * 2).max(num_experts * 4);
    let mut stage = PinnedHostBuffer::alloc_aligned(rt.context(), max_b).unwrap();
    upload_h2d_arena(rt, &mut arena, d_x, &mut stage, &f16_slice_to_bytes(&x));
    upload_h2d_arena(
        rt,
        &mut arena,
        d_w,
        &mut stage,
        &f16_slice_to_bytes(&gate_w),
    );
    upload_h2d_arena(
        rt,
        &mut arena,
        d_b,
        &mut stage,
        &f32_slice_to_bytes(&e_bias),
    );

    let mla = xedeek_l0::MlaKernels::new(catalog);
    let base_args = xedeek_l0::MlaRouterArgs {
        x: arena.device_addr(d_x).unwrap(),
        gate_w: arena.device_addr(d_w).unwrap(),
        e_bias: Some(arena.device_addr(d_b).unwrap()),
        out_ids: arena.device_addr(d_ids_ref).unwrap(),
        out_wts: arena.device_addr(d_wts_ref).unwrap(),
        out_keff: None,
        m: 1,
        hidden: hidden as i32,
        num_experts: num_experts as i32,
        top_k: top_k as i32,
        n_group: n_group as i32,
        topk_group: topk_group as i32,
        norm_topk_prob: true,
        routed_scaling_factor: 1.8,
    };
    mla.router_noaux_tc(rt.compute().unwrap(), &base_args, None, &[])
        .unwrap();
    let m1_args = xedeek_l0::MlaRouterArgs {
        out_ids: arena.device_addr(d_ids_m1).unwrap(),
        out_wts: arena.device_addr(d_wts_m1).unwrap(),
        ..base_args
    };
    mla.router_noaux_tc_m1(
        rt.compute().unwrap(),
        &m1_args,
        arena.device_addr(d_logits).unwrap(),
        None,
        &[],
    )
    .unwrap();
    rt.compute().unwrap().synchronize().unwrap();

    let ids_ref = bytes_to_i32_vec(&download_d2h_arena(
        rt,
        &arena,
        d_ids_ref,
        &mut stage,
        top_k * 4,
    ));
    let wts_ref = bytes_to_f32_vec(&download_d2h_arena(
        rt,
        &arena,
        d_wts_ref,
        &mut stage,
        top_k * 4,
    ));
    let ids_m1 = bytes_to_i32_vec(&download_d2h_arena(
        rt,
        &arena,
        d_ids_m1,
        &mut stage,
        top_k * 4,
    ));
    let wts_m1 = bytes_to_f32_vec(&download_d2h_arena(
        rt,
        &arena,
        d_wts_m1,
        &mut stage,
        top_k * 4,
    ));
    (ids_ref == ids_m1, cosine_sim_f32(&wts_ref, &wts_m1))
}

#[test]
#[ignore = "requires live Intel Arc A770 GPU"]
fn live_a770_mla_router_m1_parity() {
    let ctx = L0Context::new().expect("L0Context::new");
    let catalog = KernelCatalog::load_from_dir(&ctx, kernels_dir()).expect("KernelCatalog");
    let mut rt = L0Runtime::new(ctx);

    let (id_glm, cos_glm) = check_mla_router_m1_case(&mut rt, &catalog, 2048, 64, 4, 1, 1);
    assert!(
        id_glm && cos_glm >= 0.999999,
        "GLM router M1 mismatch: id={id_glm}, cos={cos_glm}"
    );
    let (id_ds, cos_ds) = check_mla_router_m1_case(&mut rt, &catalog, 2048, 256, 8, 8, 4);
    assert!(
        id_ds && cos_ds >= 0.999999,
        "DS-V3 router M1 mismatch: id={id_ds}, cos={cos_ds}"
    );

    eprintln!(
        "MLA 2-stage M1 router parity PASS: GLM64=(exact_ids, cos={cos_glm:.8}), DSV3_256=(exact_ids, cos={cos_ds:.8})"
    );
    rt.enter_idle().expect("idle");
}

fn check_gqa_sparse_split_case(
    rt: &mut L0Runtime,
    catalog: &KernelCatalog,
    m: usize,
    n_heads: usize,
    n_kv_heads: usize,
    counts: &[i32],
    contig4: bool,
    gate_type: xedeek_l0::AttnGateType,
) -> (f64, f32, f64, f32) {
    let ctx = rt.context().clone();
    let q_dim = n_heads * 256;
    let max_pages = 64usize;
    let row_slot_stride = 2048usize;
    let page_data_b = n_kv_heads * 64 * 256;
    let page_scale_b = n_kv_heads * 64 * 2;
    let vram_cap_tokens = 2048i32;

    let mut arena = DeviceArena::for_device(&ctx);
    let d_k = arena.reserve(max_pages * page_data_b).unwrap();
    let d_v = arena.reserve(max_pages * page_data_b).unwrap();
    let d_ks = arena.reserve(max_pages * page_scale_b).unwrap();
    let d_vs = arena.reserve(max_pages * page_scale_b).unwrap();
    let d_pt = arena.reserve(max_pages * 4).unwrap();
    let d_q = arena.reserve(m * q_dim * 2).unwrap();
    let d_gate = arena.reserve(m * q_dim * 2).unwrap();
    let d_slots = arena.reserve(m * row_slot_stride * 4).unwrap();
    let d_counts = arena.reserve(64).unwrap();
    let scratch_b = xedeek_l0::AttnKernels::gqa_decode_256_split_scratch_bytes(m, n_heads);
    let d_scratch = arena.reserve(scratch_b).unwrap();
    let d_out_ref = arena.reserve(m * q_dim * 2).unwrap();
    let d_out_split = arena.reserve(m * q_dim * 2).unwrap();
    let d_out_usm_ref = arena.reserve(m * q_dim * 2).unwrap();
    let d_out_usm_split = arena.reserve(m * q_dim * 2).unwrap();
    arena.materialize(&ctx).unwrap();

    let mut stage = PinnedHostBuffer::alloc_aligned(&ctx, max_pages * page_data_b + 65536).unwrap();

    let pt: Vec<i32> = (0..max_pages)
        .map(|i| ((i * 17 + 3) % max_pages) as i32)
        .collect();
    let k_bytes: Vec<u8> = (0..max_pages * page_data_b)
        .map(|i| (((i * 37 + 11) % 241) as i32 - 120) as i8 as u8)
        .collect();
    let v_bytes: Vec<u8> = (0..max_pages * page_data_b)
        .map(|i| (((i * 29 + 7) % 241) as i32 - 120) as i8 as u8)
        .collect();
    let ks_f16: Vec<f16> = (0..max_pages * n_kv_heads * 64)
        .map(|i| f16::from_f32(0.02 + ((i % 19) as f32) * 0.005))
        .collect();
    let vs_f16: Vec<f16> = (0..max_pages * n_kv_heads * 64)
        .map(|i| f16::from_f32(0.015 + ((i % 23) as f32) * 0.004))
        .collect();
    let q_f16: Vec<f16> = (0..m * q_dim)
        .map(|i| f16::from_f32((((i * 17) % 41) as f32 - 20.0) * 0.05))
        .collect();
    let g_f16: Vec<f16> = (0..m * q_dim)
        .map(|i| f16::from_f32((((i * 13) % 31) as f32 - 15.0) * 0.1))
        .collect();

    let mut slots = vec![0i32; m * row_slot_stride];
    for (r, &cnt) in counts.iter().enumerate() {
        for j in 0..(cnt as usize) {
            slots[r * row_slot_stride + j] = if contig4 {
                let blk = (j / 4) * 2 + (r & 1);
                ((blk * 4 + (j % 4)) % (max_pages * 64)) as i32
            } else {
                ((100 + r * 73 + j * 7) % (max_pages * 64)) as i32
            };
        }
    }
    let mut cnt_buf = vec![0i32; 16];
    cnt_buf[..m].copy_from_slice(counts);

    upload_h2d_arena(rt, &mut arena, d_k, &mut stage, &k_bytes);
    upload_h2d_arena(rt, &mut arena, d_v, &mut stage, &v_bytes);
    upload_h2d_arena(
        rt,
        &mut arena,
        d_ks,
        &mut stage,
        &f16_slice_to_bytes(&ks_f16),
    );
    upload_h2d_arena(
        rt,
        &mut arena,
        d_vs,
        &mut stage,
        &f16_slice_to_bytes(&vs_f16),
    );
    upload_h2d_arena(rt, &mut arena, d_pt, &mut stage, &i32_slice_to_bytes(&pt));
    upload_h2d_arena(rt, &mut arena, d_q, &mut stage, &f16_slice_to_bytes(&q_f16));
    upload_h2d_arena(
        rt,
        &mut arena,
        d_gate,
        &mut stage,
        &f16_slice_to_bytes(&g_f16),
    );
    upload_h2d_arena(
        rt,
        &mut arena,
        d_slots,
        &mut stage,
        &i32_slice_to_bytes(&slots),
    );
    upload_h2d_arena(
        rt,
        &mut arena,
        d_counts,
        &mut stage,
        &i32_slice_to_bytes(&cnt_buf),
    );

    // Host USM buffers for dual-source sparse decode test
    let mut h_k = PinnedHostBuffer::alloc_aligned(&ctx, max_pages * page_data_b).unwrap();
    let mut h_v = PinnedHostBuffer::alloc_aligned(&ctx, max_pages * page_data_b).unwrap();
    let mut h_ks = PinnedHostBuffer::alloc_aligned(&ctx, max_pages * page_scale_b).unwrap();
    let mut h_vs = PinnedHostBuffer::alloc_aligned(&ctx, max_pages * page_scale_b).unwrap();
    let mut h_pt = PinnedHostBuffer::alloc_aligned(&ctx, max_pages * 4).unwrap();
    h_k.write_bytes(&k_bytes).unwrap();
    h_v.write_bytes(&v_bytes).unwrap();
    h_ks.write_bytes(&f16_slice_to_bytes(&ks_f16)).unwrap();
    h_vs.write_bytes(&f16_slice_to_bytes(&vs_f16)).unwrap();
    h_pt.write_bytes(&i32_slice_to_bytes(&pt)).unwrap();

    let attn = xedeek_l0::AttnKernels::new(catalog);
    let gate_opt =
        (gate_type != xedeek_l0::AttnGateType::None).then_some(arena.device_addr(d_gate).unwrap());
    let sink = rt.compute().unwrap();
    attn.gqa_sparse_decode_256(
        sink,
        arena.device_addr(d_q).unwrap(),
        gate_opt,
        arena.device_addr(d_k).unwrap(),
        arena.device_addr(d_ks).unwrap(),
        arena.device_addr(d_v).unwrap(),
        arena.device_addr(d_vs).unwrap(),
        arena.device_addr(d_pt).unwrap(),
        arena.device_addr(d_slots).unwrap(),
        arena.device_addr(d_counts).unwrap(),
        row_slot_stride as i32,
        arena.device_addr(d_out_ref).unwrap(),
        m as i32,
        n_heads as i32,
        n_kv_heads as i32,
        gate_type,
        None,
        &[],
    )
    .unwrap();
    attn.gqa_sparse_decode_256_split(
        sink,
        arena.device_addr(d_q).unwrap(),
        gate_opt,
        arena.device_addr(d_k).unwrap(),
        arena.device_addr(d_ks).unwrap(),
        arena.device_addr(d_v).unwrap(),
        arena.device_addr(d_vs).unwrap(),
        arena.device_addr(d_pt).unwrap(),
        arena.device_addr(d_slots).unwrap(),
        arena.device_addr(d_counts).unwrap(),
        row_slot_stride as i32,
        arena.device_addr(d_scratch).unwrap(),
        arena.device_addr(d_out_split).unwrap(),
        m as i32,
        n_heads as i32,
        n_kv_heads as i32,
        gate_type,
        None,
        &[],
    )
    .unwrap();
    attn.gqa_usm_sparse_decode_256(
        sink,
        arena.device_addr(d_q).unwrap(),
        gate_opt,
        arena.device_addr(d_k).unwrap(),
        arena.device_addr(d_ks).unwrap(),
        arena.device_addr(d_v).unwrap(),
        arena.device_addr(d_vs).unwrap(),
        arena.device_addr(d_pt).unwrap(),
        vram_cap_tokens,
        h_k.as_bytes().as_ptr() as u64,
        h_ks.as_bytes().as_ptr() as u64,
        h_v.as_bytes().as_ptr() as u64,
        h_vs.as_bytes().as_ptr() as u64,
        h_pt.as_bytes().as_ptr() as u64,
        arena.device_addr(d_slots).unwrap(),
        arena.device_addr(d_counts).unwrap(),
        row_slot_stride as i32,
        arena.device_addr(d_out_usm_ref).unwrap(),
        m as i32,
        n_heads as i32,
        n_kv_heads as i32,
        gate_type,
        None,
        &[],
    )
    .unwrap();
    attn.gqa_usm_sparse_decode_256_split(
        sink,
        arena.device_addr(d_q).unwrap(),
        gate_opt,
        arena.device_addr(d_k).unwrap(),
        arena.device_addr(d_ks).unwrap(),
        arena.device_addr(d_v).unwrap(),
        arena.device_addr(d_vs).unwrap(),
        arena.device_addr(d_pt).unwrap(),
        vram_cap_tokens,
        h_k.as_bytes().as_ptr() as u64,
        h_ks.as_bytes().as_ptr() as u64,
        h_v.as_bytes().as_ptr() as u64,
        h_vs.as_bytes().as_ptr() as u64,
        h_pt.as_bytes().as_ptr() as u64,
        arena.device_addr(d_slots).unwrap(),
        arena.device_addr(d_counts).unwrap(),
        row_slot_stride as i32,
        arena.device_addr(d_scratch).unwrap(),
        arena.device_addr(d_out_usm_split).unwrap(),
        m as i32,
        n_heads as i32,
        n_kv_heads as i32,
        gate_type,
        None,
        &[],
    )
    .unwrap();
    sink.synchronize().unwrap();

    let ref_v = f16_bytes_to_f32_vec(&download_d2h_arena(
        rt,
        &arena,
        d_out_ref,
        &mut stage,
        m * q_dim * 2,
    ));
    let spl_v = f16_bytes_to_f32_vec(&download_d2h_arena(
        rt,
        &arena,
        d_out_split,
        &mut stage,
        m * q_dim * 2,
    ));
    let uref_v = f16_bytes_to_f32_vec(&download_d2h_arena(
        rt,
        &arena,
        d_out_usm_ref,
        &mut stage,
        m * q_dim * 2,
    ));
    let uspl_v = f16_bytes_to_f32_vec(&download_d2h_arena(
        rt,
        &arena,
        d_out_usm_split,
        &mut stage,
        m * q_dim * 2,
    ));
    (
        cosine_sim_f32(&ref_v, &spl_v),
        max_abs_err_f32(&ref_v, &spl_v),
        cosine_sim_f32(&uref_v, &uspl_v),
        max_abs_err_f32(&uref_v, &uspl_v),
    )
}

#[test]
#[ignore = "requires live Intel Arc A770 GPU"]
fn live_a770_gqa_sparse_split_parity() {
    let ctx = L0Context::new().expect("L0Context::new");
    let catalog = KernelCatalog::load_from_dir(&ctx, kernels_dir()).expect("KernelCatalog");
    let mut rt = L0Runtime::new(ctx);

    let (c1, e1, uc1, ue1) = check_gqa_sparse_split_case(
        &mut rt,
        &catalog,
        2,
        16,
        2,
        &[2045, 2048],
        true,
        xedeek_l0::AttnGateType::Sigmoid,
    );
    eprintln!("sparse_split 16Q/2KV M=2 contig4: vram=(cos={c1:.8}, err={e1:.4e}) usm=(cos={uc1:.8}, err={ue1:.4e})");
    assert!(c1 >= 0.999999 && e1 <= 1e-3 && uc1 >= 0.999999 && ue1 <= 1e-3);

    let (c2, e2, uc2, ue2) = check_gqa_sparse_split_case(
        &mut rt,
        &catalog,
        2,
        24,
        2,
        &[2043, 2048],
        true,
        xedeek_l0::AttnGateType::Swish,
    );
    eprintln!("sparse_split 24Q/2KV M=2 contig4: vram=(cos={c2:.8}, err={e2:.4e}) usm=(cos={uc2:.8}, err={ue2:.4e})");
    assert!(c2 >= 0.999999 && e2 <= 1e-3 && uc2 >= 0.999999 && ue2 <= 1e-3);

    let (c3, e3, uc3, ue3) = check_gqa_sparse_split_case(
        &mut rt,
        &catalog,
        2,
        24,
        2,
        &[2041, 2047],
        false,
        xedeek_l0::AttnGateType::None,
    );
    eprintln!("sparse_split 24Q/2KV M=2 scattered: vram=(cos={c3:.8}, err={e3:.4e}) usm=(cos={uc3:.8}, err={ue3:.4e})");
    assert!(c3 >= 0.999999 && e3 <= 1e-3 && uc3 >= 0.999999 && ue3 <= 1e-3);

    rt.enter_idle().expect("idle");
}

#[test]
#[ignore = "requires live Intel Arc A770 GPU"]
fn live_a770_router_m1_512_and_m2_meta_parity() {
    use xedeek_l0::{ComputeSink, GroupCount, GroupSize, HotKernel, KernelUnit, LaunchArgs};

    let ctx = L0Context::new().expect("L0Context::new");
    let catalog = KernelCatalog::load_from_dir(&ctx, kernels_dir()).expect("KernelCatalog");
    let mut rt = L0Runtime::new(ctx.clone());

    let k_s2_base = catalog
        .hot_or_find(
            Some(HotKernel::MoeRouter512TopkStage2 { m_idx: 0 }),
            KernelUnit::HcQsaPle,
            |k| {
                k.execution_env().simd_size == 1
                    && k.name().contains("launch_moe_router_512_topk_implILi1EE")
                    && k.name().ends_with("nd_itemILi1EEEE0_")
            },
        )
        .expect("base s2");
    let k_s2_512 = catalog
        .hot_or_find_esimd(
            Some(HotKernel::MoeRouterStage2Fast512M1),
            KernelUnit::HcQsaPle,
            || "launch_moe_router_stage2_fast_512_m1ERN".to_owned(),
        )
        .expect("fast 512 s2");
    let k_s2_m2 = catalog
        .hot_or_find_esimd(None, KernelUnit::HcQsaPle, || {
            "launch_moe_router_512_topk_m2_stage2_metaERN".to_owned()
        })
        .expect("m2 stage2 meta");

    let num_experts = 512usize;
    let hidden = 2560usize;
    let top_k = 10usize;
    let mut arena = DeviceArena::for_device(&ctx);
    let d_x = arena.reserve(2 * hidden * 2).unwrap();
    let d_logits = arena.reserve(2 * num_experts * 4).unwrap();
    let d_sh_w = arena.reserve(hidden * 2).unwrap();
    let d_mlp_post = arena.reserve(2 * 4 * 4).unwrap();
    let d_slot_tbl = arena.reserve(num_experts * 2).unwrap();
    let d_ids_ref = arena.reserve(2 * top_k * 4).unwrap();
    let d_wts_ref = arena.reserve(2 * top_k * 4).unwrap();
    let d_keff_ref = arena.reserve(8).unwrap();
    let d_sh_ref = arena.reserve(2 * 4 * 4).unwrap();
    let d_hs_ref = arena.reserve(top_k * 4).unwrap();
    let d_hw_ref = arena.reserve(top_k * 4).unwrap();
    let d_ids_new = arena.reserve(2 * top_k * 4).unwrap();
    let d_wts_new = arena.reserve(2 * top_k * 4).unwrap();
    let d_keff_new = arena.reserve(8).unwrap();
    let d_sh_new = arena.reserve(2 * 4 * 4).unwrap();
    let d_hs_new = arena.reserve(top_k * 4).unwrap();
    let d_hw_new = arena.reserve(top_k * 4).unwrap();
    let d_meta = arena.reserve(4096).unwrap();
    arena.materialize(&ctx).unwrap();
    let mut stage = PinnedHostBuffer::alloc_aligned(&ctx, 65536).unwrap();

    let h_x: Vec<f16> = (0..2 * hidden).map(|i| det_f16(100 + i, 0.25)).collect();
    let h_logits: Vec<f32> = (0..2 * num_experts)
        .map(|i| det_f32(500 + i, 2.5))
        .collect();
    let h_sh_w: Vec<f16> = (0..hidden).map(|i| det_f16(900 + i, 0.1)).collect();
    let h_mlp_post: Vec<f32> = vec![0.4, 0.6, 0.8, 1.1, 0.3, 0.7, 0.9, 1.2];
    let h_slot_tbl: Vec<i16> = (0..num_experts)
        .map(|i| if i % 4 == 0 { (i / 4) as i16 } else { -1 })
        .collect();
    let h_slot_bytes: Vec<u8> = h_slot_tbl.iter().flat_map(|v| v.to_le_bytes()).collect();

    upload_h2d_arena(
        &mut rt,
        &mut arena,
        d_x,
        &mut stage,
        &f16_slice_to_bytes(&h_x),
    );
    upload_h2d_arena(
        &mut rt,
        &mut arena,
        d_logits,
        &mut stage,
        &f32_slice_to_bytes(&h_logits),
    );
    upload_h2d_arena(
        &mut rt,
        &mut arena,
        d_sh_w,
        &mut stage,
        &f16_slice_to_bytes(&h_sh_w),
    );
    upload_h2d_arena(
        &mut rt,
        &mut arena,
        d_mlp_post,
        &mut stage,
        &f32_slice_to_bytes(&h_mlp_post),
    );
    upload_h2d_arena(&mut rt, &mut arena, d_slot_tbl, &mut stage, &h_slot_bytes);

    for use_sigmoid in [false, true] {
        let sink = rt.compute().unwrap();
        // 1. M=1 E=512 fast stage2 vs base stage2 (for both row 0 and row 1!)
        for tok in 0..2usize {
            let logits_addr = arena.device_addr(d_logits).unwrap() + (tok * num_experts * 4) as u64;
            let x_addr = arena.device_addr(d_x).unwrap() + (tok * hidden * 2) as u64;
            let mlp_addr = arena.device_addr(d_mlp_post).unwrap() + (tok * 4 * 4) as u64;
            let ids_ref_addr = arena.device_addr(d_ids_ref).unwrap() + (tok * top_k * 4) as u64;
            let wts_ref_addr = arena.device_addr(d_wts_ref).unwrap() + (tok * top_k * 4) as u64;
            let ids_new_addr = arena.device_addr(d_ids_new).unwrap() + (tok * top_k * 4) as u64;
            let wts_new_addr = arena.device_addr(d_wts_new).unwrap() + (tok * top_k * 4) as u64;
            let sh_ref_addr = arena.device_addr(d_sh_ref).unwrap() + (tok * 4 * 4) as u64;
            let sh_new_addr = arena.device_addr(d_sh_new).unwrap() + (tok * 4 * 4) as u64;

            let args_base = LaunchArgs::new()
                .device_addr(arena.device_addr(d_sh_w).unwrap())
                .scalar_bool(false)
                .device_addr(mlp_addr)
                .device_addr(sh_ref_addr)
                .scalar_i32((hidden / 32) as i32)
                .scalar_i32(hidden as i32)
                .device_addr(x_addr)
                .device_addr(logits_addr)
                .scalar_i32(num_experts as i32)
                .device_addr(ids_ref_addr)
                .scalar_i32(top_k as i32)
                .device_addr(wts_ref_addr)
                .scalar_bool(use_sigmoid)
                .scalar_f32(1.0f32)
                .scalar_i32(top_k as i32)
                .scalar_bool(true)
                .scalar_f32(1.0f32)
                .device_addr(arena.device_addr(d_keff_ref).unwrap())
                .device_addr(arena.device_addr(d_slot_tbl).unwrap())
                .device_addr(arena.device_addr(d_hs_ref).unwrap())
                .device_addr(arena.device_addr(d_hw_ref).unwrap());
            sink.launch_kernel(
                k_s2_base,
                GroupSize::d1(16),
                GroupCount::d1(2),
                &args_base,
                None,
                &[],
            )
            .unwrap();

            let args_512 = LaunchArgs::new()
                .device_addr(arena.device_addr(d_sh_w).unwrap())
                .device_addr(sh_new_addr)
                .device_addr(mlp_addr)
                .scalar_i32((hidden / 32) as i32)
                .device_addr(x_addr)
                .scalar_i32(num_experts as i32)
                .device_addr(logits_addr)
                .scalar_bool(use_sigmoid)
                .scalar_i32(top_k as i32)
                .scalar_f32(1.0f32)
                .scalar_i32(top_k as i32)
                .scalar_bool(true)
                .scalar_f32(1.0f32)
                .device_addr(ids_new_addr)
                .device_addr(wts_new_addr)
                .device_addr(arena.device_addr(d_keff_new).unwrap())
                .device_addr(arena.device_addr(d_slot_tbl).unwrap())
                .device_addr(arena.device_addr(d_hs_new).unwrap())
                .device_addr(arena.device_addr(d_hw_new).unwrap());
            sink.launch_kernel(
                k_s2_512,
                GroupSize::d1(16),
                GroupCount::d1(2),
                &args_512,
                None,
                &[],
            )
            .unwrap();
        }
        sink.synchronize().unwrap();

        let ids_ref = bytes_to_i32_vec(&download_d2h_arena(
            &mut rt,
            &arena,
            d_ids_ref,
            &mut stage,
            2 * top_k * 4,
        ));
        let wts_ref = bytes_to_f32_vec(&download_d2h_arena(
            &mut rt,
            &arena,
            d_wts_ref,
            &mut stage,
            2 * top_k * 4,
        ));
        let ids_512 = bytes_to_i32_vec(&download_d2h_arena(
            &mut rt,
            &arena,
            d_ids_new,
            &mut stage,
            2 * top_k * 4,
        ));
        let wts_512 = bytes_to_f32_vec(&download_d2h_arena(
            &mut rt,
            &arena,
            d_wts_new,
            &mut stage,
            2 * top_k * 4,
        ));
        let sh_ref = bytes_to_f32_vec(&download_d2h_arena(
            &mut rt,
            &arena,
            d_sh_ref,
            &mut stage,
            2 * 4 * 4,
        ));
        let sh_512 = bytes_to_f32_vec(&download_d2h_arena(
            &mut rt,
            &arena,
            d_sh_new,
            &mut stage,
            2 * 4 * 4,
        ));

        assert_eq!(
            ids_ref, ids_512,
            "stage2_fast_512_m1 ids mismatch (sigmoid={use_sigmoid})"
        );
        assert!(
            max_abs_err_f32(&wts_ref, &wts_512) <= 1e-6,
            "stage2_fast_512_m1 wts mismatch"
        );
        assert!(
            max_abs_err_f32(&sh_ref, &sh_512) <= 1e-6,
            "stage2_fast_512_m1 sh_post mismatch"
        );

        // 2. M=2 stage2_meta vs the 2 M=1 base results!
        let sink = rt.compute().unwrap();
        let args_m2 = LaunchArgs::new()
            .device_addr(arena.device_addr(d_sh_w).unwrap())
            .scalar_bool(false)
            .device_addr(arena.device_addr(d_mlp_post).unwrap())
            .device_addr(arena.device_addr(d_sh_new).unwrap())
            .scalar_i32(hidden as i32)
            .device_addr(arena.device_addr(d_x).unwrap())
            .device_addr(arena.device_addr(d_logits).unwrap())
            .scalar_i32(num_experts as i32)
            .device_addr(arena.device_addr(d_ids_new).unwrap())
            .scalar_i32(top_k as i32)
            .device_addr(arena.device_addr(d_wts_new).unwrap())
            .scalar_bool(use_sigmoid)
            .scalar_f32(1.0f32)
            .scalar_i32(top_k as i32)
            .scalar_bool(true)
            .scalar_f32(1.0f32)
            .device_addr(arena.device_addr(d_keff_new).unwrap())
            .device_addr(arena.device_addr(d_slot_tbl).unwrap())
            .device_addr(arena.device_addr(d_meta).unwrap());
        sink.launch_kernel(
            k_s2_m2,
            GroupSize::d1(32),
            GroupCount::d1(2),
            &args_m2,
            None,
            &[],
        )
        .unwrap();
        sink.synchronize().unwrap();

        let ids_m2 = bytes_to_i32_vec(&download_d2h_arena(
            &mut rt,
            &arena,
            d_ids_new,
            &mut stage,
            2 * top_k * 4,
        ));
        let wts_m2 = bytes_to_f32_vec(&download_d2h_arena(
            &mut rt,
            &arena,
            d_wts_new,
            &mut stage,
            2 * top_k * 4,
        ));
        let sh_m2 = bytes_to_f32_vec(&download_d2h_arena(
            &mut rt,
            &arena,
            d_sh_new,
            &mut stage,
            2 * 4 * 4,
        ));
        eprintln!(
            "router parity sigmoid={use_sigmoid}: 512_m1_err={:.2e} m2_meta_err={:.2e} sh_err={:.2e}",
            max_abs_err_f32(&wts_ref, &wts_512),
            max_abs_err_f32(&wts_ref, &wts_m2),
            max_abs_err_f32(&sh_ref, &sh_m2),
        );
        assert_eq!(
            ids_ref, ids_m2,
            "m2_stage2_meta ids mismatch (sigmoid={use_sigmoid})"
        );
        assert!(
            max_abs_err_f32(&wts_ref, &wts_m2) <= 1e-6,
            "m2_stage2_meta wts mismatch"
        );
        assert!(
            max_abs_err_f32(&sh_ref, &sh_m2) <= 1e-6,
            "m2_stage2_meta sh_post mismatch"
        );
    }

    rt.enter_idle().expect("idle");
}
