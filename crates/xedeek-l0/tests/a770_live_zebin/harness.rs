//! Shared GPU test harness, generic LE byte helpers, and CPU reference quantizers.

use std::path::PathBuf;
use std::rc::Rc;

use half::f16;
use xedeek_l0::{
    resolve_kernels_path, ArenaAlloc, DeviceArena, KernelCatalog, KernelUnit, L0Context, L0Runtime,
    PinnedHostBuffer, ZebinBundle, ZebinPack, DEFAULT_PACK_FILENAME,
};

pub(crate) trait TestPod: Copy {
    const SIZE: usize;
    fn push_le(self, out: &mut Vec<u8>);
    fn read_le(b: &[u8]) -> Self;
}

impl TestPod for f16 {
    const SIZE: usize = 2;
    fn push_le(self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.to_le_bytes());
    }
    fn read_le(b: &[u8]) -> Self {
        Self::from_le_bytes([b[0], b[1]])
    }
}
impl TestPod for i16 {
    const SIZE: usize = 2;
    fn push_le(self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.to_le_bytes());
    }
    fn read_le(b: &[u8]) -> Self {
        Self::from_le_bytes([b[0], b[1]])
    }
}
impl TestPod for i32 {
    const SIZE: usize = 4;
    fn push_le(self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.to_le_bytes());
    }
    fn read_le(b: &[u8]) -> Self {
        Self::from_le_bytes([b[0], b[1], b[2], b[3]])
    }
}
impl TestPod for u32 {
    const SIZE: usize = 4;
    fn push_le(self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.to_le_bytes());
    }
    fn read_le(b: &[u8]) -> Self {
        Self::from_le_bytes([b[0], b[1], b[2], b[3]])
    }
}
impl TestPod for f32 {
    const SIZE: usize = 4;
    fn push_le(self, out: &mut Vec<u8>) {
        out.extend_from_slice(&self.to_le_bytes());
    }
    fn read_le(b: &[u8]) -> Self {
        Self::from_le_bytes([b[0], b[1], b[2], b[3]])
    }
}
impl TestPod for u8 {
    const SIZE: usize = 1;
    fn push_le(self, out: &mut Vec<u8>) {
        out.push(self);
    }
    fn read_le(b: &[u8]) -> Self {
        b[0]
    }
}
impl TestPod for i8 {
    const SIZE: usize = 1;
    fn push_le(self, out: &mut Vec<u8>) {
        out.push(self as u8);
    }
    fn read_le(b: &[u8]) -> Self {
        b[0] as i8
    }
}

pub(crate) fn slice_to_bytes<T: TestPod>(vals: &[T]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * T::SIZE);
    for &v in vals {
        v.push_le(&mut out);
    }
    out
}

pub(crate) fn bytes_to_vec<T: TestPod>(bytes: &[u8]) -> Vec<T> {
    bytes.chunks_exact(T::SIZE).map(T::read_le).collect()
}

pub(crate) fn f16_bytes_to_f32_vec(b: &[u8]) -> Vec<f32> {
    bytes_to_vec::<f16>(b)
        .into_iter()
        .map(f16::to_f32)
        .collect()
}

pub(crate) fn download_d2h_arena(
    rt: &mut L0Runtime,
    arena: &DeviceArena,
    alloc: ArenaAlloc,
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

#[derive(Clone, Copy)]
pub(crate) struct DevHandle {
    idx: usize,
    pub(crate) addr: u64,
}

pub(crate) struct GpuTestCtx {
    pub(crate) ctx: L0Context,
    pub(crate) catalog: Rc<KernelCatalog>,
    pub(crate) rt: L0Runtime,
    bufs: Vec<xedeek_l0::DeviceBuffer>,
    stage: PinnedHostBuffer,
}

impl GpuTestCtx {
    pub(crate) fn new() -> Self {
        let ctx = L0Context::new().expect("L0Context::new");
        let catalog =
            Rc::new(KernelCatalog::load_from_dir(&ctx, kernels_dir()).expect("KernelCatalog"));
        let rt = L0Runtime::new(ctx.clone());
        let stage = PinnedHostBuffer::alloc(&ctx, 1024 * 1024, 256).expect("PinnedHostBuffer");
        Self {
            ctx,
            catalog,
            rt,
            bufs: Vec::new(),
            stage,
        }
    }

    fn ensure_stage(&mut self, len: usize) {
        if self.stage.len() < len {
            let cap = len.next_power_of_two().max(1024 * 1024);
            self.stage = PinnedHostBuffer::alloc(&self.ctx, cap, 256).expect("grow stage");
        }
    }

    pub(crate) fn alloc(&mut self, bytes: usize) -> DevHandle {
        let buf = self
            .rt
            .alloc_device_aligned(bytes.max(64))
            .expect("alloc_device");
        let addr = buf.device_addr();
        let idx = self.bufs.len();
        self.bufs.push(buf);
        DevHandle { idx, addr }
    }

    pub(crate) fn zero(&mut self, h: DevHandle) {
        let list = self.rt.compute().expect("compute");
        list.fill_zero(&mut self.bufs[h.idx], None, &[])
            .expect("fill_zero");
        list.synchronize().expect("sync zero");
    }

    pub(crate) fn alloc_zeroed(&mut self, bytes: usize) -> DevHandle {
        let h = self.alloc(bytes);
        self.zero(h);
        h
    }

    pub(crate) fn pin<T: TestPod>(&self, vals: &[T]) -> PinnedHostBuffer {
        let bytes = slice_to_bytes(vals);
        let mut buf = PinnedHostBuffer::alloc_aligned(&self.ctx, bytes.len().max(64)).expect("pin");
        buf.write_bytes(&bytes).expect("write pin");
        buf
    }

    pub(crate) fn upload_bytes(&mut self, bytes: &[u8]) -> DevHandle {
        let h = self.alloc(bytes.len());
        self.write_bytes(h, bytes);
        h
    }

    pub(crate) fn write_bytes(&mut self, h: DevHandle, bytes: &[u8]) {
        if bytes.is_empty() {
            return;
        }
        self.ensure_stage(bytes.len());
        self.stage.write_bytes(bytes).expect("write staging");
        let copy = self.rt.copy().expect("copy");
        copy.copy_h2d(&mut self.bufs[h.idx], &self.stage, bytes.len(), None, &[])
            .expect("copy_h2d");
        copy.synchronize().expect("sync h2d");
    }

    pub(crate) fn upload<T: TestPod>(&mut self, vals: &[T]) -> DevHandle {
        self.upload_bytes(&slice_to_bytes(vals))
    }

    pub(crate) fn write<T: TestPod>(&mut self, h: DevHandle, vals: &[T]) {
        self.write_bytes(h, &slice_to_bytes(vals));
    }

    pub(crate) fn download_bytes(&mut self, h: DevHandle, len: usize) -> Vec<u8> {
        self.ensure_stage(len);
        let copy = self.rt.copy().expect("copy");
        copy.copy_d2h(&mut self.stage, &self.bufs[h.idx], len, None, &[])
            .expect("copy_d2h");
        copy.synchronize().expect("sync d2h");
        self.stage.as_bytes()[..len].to_vec()
    }

    pub(crate) fn download<T: TestPod>(&mut self, h: DevHandle, elems: usize) -> Vec<T> {
        bytes_to_vec(&self.download_bytes(h, elems * T::SIZE))
    }

    pub(crate) fn download_f16_as_f32(&mut self, h: DevHandle, elems: usize) -> Vec<f32> {
        f16_bytes_to_f32_vec(&self.download_bytes(h, elems * 2))
    }

    pub(crate) fn sync(&mut self) {
        self.rt
            .compute()
            .expect("compute")
            .synchronize()
            .expect("sync");
    }

    pub(crate) fn finish(mut self) {
        self.rt.enter_idle().expect("idle");
    }
}

pub(crate) fn ref_q8_g128_linear(
    x: &[f16],
    qw: &[u32],
    sc: &[f16],
    m: usize,
    n: usize,
    k: usize,
    bias: Option<&[f16]>,
    residual: Option<&[f16]>,
) -> Vec<f32> {
    let num_kg = k / 128;
    let mut out = vec![0.0f32; m * n];
    for row_m in 0..m {
        for row_n in 0..n {
            let (nt, tn) = (row_n / 16, row_n % 16);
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
            if let Some(b) = bias {
                acc += b[row_n].to_f32();
            }
            if let Some(r) = residual {
                acc += r[row_m * n + row_n].to_f32();
            }
            out[row_m * n + row_n] = f16::from_f32(acc).to_f32();
        }
    }
    out
}

pub(crate) fn assert_parity(label: &str, got: &[f32], want: &[f32], max_tol: f32, min_cos: f64) {
    let err = max_abs_err_f32(got, want);
    let cos = cosine_sim_f32(got, want);
    eprintln!("[{label}] max_err={err:.5} cos={cos:.7}");
    assert!(err <= max_tol, "{label}: max_err={err} > {max_tol}");
    assert!(cos >= min_cos, "{label}: cos={cos} < {min_cos}");
}

pub(crate) fn workspace_root() -> PathBuf {
    // CARGO_MANIFEST_DIR = `<repo>/crates/xedeek-l0`
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .canonicalize()
        .expect("workspace root")
}

pub(crate) fn load_norms_rope_bundle() -> ZebinBundle {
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

pub(crate) fn kernels_dir() -> PathBuf {
    let resolved = resolve_kernels_path();
    if resolved.is_file() {
        resolved
    } else if resolved.is_dir() && resolved.join(DEFAULT_PACK_FILENAME).is_file() {
        resolved.join(DEFAULT_PACK_FILENAME)
    } else if resolved.exists() {
        resolved
    } else {
        workspace_root().join("kernels").join(DEFAULT_PACK_FILENAME)
    }
}

pub(crate) fn det_f16(seed: usize, scale: f32) -> f16 {
    let v = ((seed as f32) * 0.031_7 + 0.42).sin() * scale;
    f16::from_f32(v)
}

pub(crate) fn det_f32(seed: usize, scale: f32) -> f32 {
    ((seed as f32) * 0.021_3 - 0.19).cos() * scale
}

/// Quantize & pack row-major `w[n, k]` into W4A16_G128 (`qweight[u32]`, `scales[f16]`).
pub(crate) fn quantize_pack_w4a16_g128(w: &[f32], n: usize, k: usize) -> (Vec<u32>, Vec<f16>) {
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

pub(crate) fn ref_w4a16_linear(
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
pub(crate) fn quantize_pack_w3a16_g64(w: &[f32], n: usize, k: usize) -> (Vec<u32>, Vec<f16>) {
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

pub(crate) fn ref_w3a16_gemv_f16(
    x_f16: &[f16],
    qw: &[u32],
    sc: &[f16],
    n: usize,
    k: usize,
) -> Vec<f32> {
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
pub(crate) fn pack_interleaved_gate_up_w3a16(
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

pub(crate) fn quantize_pack_q8_g128(w_f32: &[f32], n: usize, k: usize) -> (Vec<u32>, Vec<f16>) {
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

/// Helper building deterministic row-major NVFP4 E2M1 weights (`U8`, covering all 16 positive
/// and negative nibbles) and `FP8_E4M3FN` scales (`U8`, covering subnormals `0x01..0x07` and
/// normals `0x08..0x5F`) repacked losslessly via `xedeek_core::quant::nvfp4`.
pub(crate) fn make_nvfp4_matrix(n: usize, k: usize, seed: usize) -> (Vec<u32>, Vec<u8>) {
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

pub(crate) fn cpu_softcap(v: f32, cap: f32) -> f32 {
    if cap > 0.0 {
        cap * (v / cap).tanh()
    } else {
        v
    }
}

pub(crate) fn cosine_sim_f32(a: &[f32], b: &[f32]) -> f64 {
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

pub(crate) fn max_abs_err_f32(got: &[f32], expected: &[f32]) -> f32 {
    got.iter()
        .zip(expected.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max)
}
