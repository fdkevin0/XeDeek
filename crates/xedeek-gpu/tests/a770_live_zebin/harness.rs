//! Shared GPU test harness, compact LE POD/arg helpers, and `xedeek-core` quantizer delegates.
//!
//! Intentionally free of `crate::` references so integration tests in other crates
//! (such as `xedeek-engine/tests/kernels_ext_smoke.rs`) can include it via `#[path]`.

#![allow(
    dead_code,
    unused_macros,
    unused_imports,
    reason = "shared live GPU test harness included across crates"
)]

use std::rc::Rc;

use half::f16;
use xedeek_core::quant::{nvfp4, q8, w3a16, w4a16};
pub(crate) use xedeek_gpu::resolve_kernels_path as kernels_dir;
use xedeek_gpu::{
    ComputeSink, DeviceBuffer, GqaSparseDecode256Params, GqaUsmSparseDecode256Params, GroupCount,
    GroupSize, HotKernel, Kernel, KernelCatalog, KernelUnit, L0Context, L0Runtime, LaunchArgs,
    MiscKernels, MoeDownReduceArgs, MoeGroupedDownStage1Params, MoeGroupedGateUpParams,
    MoeM1DownAccumParams, MoeM1GateUpParams, MoeRouter512Stage2MetaParams,
    MoeRouter512Stage2Params, MoeRouterStage1SharedGuParams, PagedKvBufs, PinnedHostBuffer,
    TypedQ8LinearArgs, TypedResidual, TypedW4a16LinearArgs, W4a16Kernels,
};

pub(crate) trait TestPod: Copy {
    const SIZE: usize;
    fn push_le(self, out: &mut Vec<u8>);
    fn read_le(b: &[u8]) -> Self;
}

macro_rules! impl_test_pod {
    ($($t:ty),* $(,)?) => {
        $(impl TestPod for $t {
            const SIZE: usize = core::mem::size_of::<Self>();
            fn push_le(self, out: &mut Vec<u8>) { out.extend_from_slice(&self.to_le_bytes()); }
            fn read_le(b: &[u8]) -> Self { Self::from_le_bytes(b.try_into().unwrap()) }
        })*
    };
}
impl_test_pod!(f16, u16, i16, i32, u32, f32, u8, i8);

macro_rules! largs {
    (@p $a:ident $(,)?) => {};
    (@p $a:ident, i32: $v:expr $(, $($r:tt)*)?) => { $a = $a.scalar_i32($v); largs!(@p $a $(, $($r)*)?); };
    (@p $a:ident, u64: $v:expr $(, $($r:tt)*)?) => { $a = $a.scalar_u64($v); largs!(@p $a $(, $($r)*)?); };
    (@p $a:ident, f32: $v:expr $(, $($r:tt)*)?) => { $a = $a.scalar_f32($v); largs!(@p $a $(, $($r)*)?); };
    (@p $a:ident, bool: $v:expr $(, $($r:tt)*)?) => { $a = $a.scalar_bool($v); largs!(@p $a $(, $($r)*)?); };
    (@p $a:ident, buf: $v:expr $(, $($r:tt)*)?) => { $a = $a.device_buffer($v); largs!(@p $a $(, $($r)*)?); };
    (@p $a:ident, null $(, $($r:tt)*)?) => { $a = $a.null_ptr(); largs!(@p $a $(, $($r)*)?); };
    ($($t:tt)*) => {{ let mut _a = LaunchArgs::new(); largs!(@p _a, $($t)*); _a }};
}
pub(crate) use largs;

macro_rules! pod {
    ($t:ident; ..$base:expr; $($f:ident = $v:expr),* $(,)?) => { $t { $($f: $v,)* ..$base } };
    (exact $t:ident; $($f:ident = $v:expr),* $(,)?) => { $t { $($f: $v,)* } };
    ($t:ident; $($f:ident = $v:expr),* $(,)?) => { $t { $($f: $v,)* ..Default::default() } };
}
pub(crate) use pod;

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

pub(crate) fn f16_bits(vals: &[f16]) -> Vec<u16> {
    vals.iter().map(|v| v.to_bits()).collect()
}

#[derive(Clone, Copy)]
pub(crate) struct DevHandle {
    idx: usize,
    pub(crate) addr: u64,
}

struct SplitBufs<'a>(&'a [DeviceBuffer], &'a [DeviceBuffer], usize);
impl<'a> SplitBufs<'a> {
    fn get(&self, h: DevHandle) -> &'a DeviceBuffer {
        assert_ne!(h.idx, self.2);
        if h.idx < self.2 {
            &self.0[h.idx]
        } else {
            &self.1[h.idx - self.2 - 1]
        }
    }
}

pub(crate) struct GpuTestCtx {
    pub(crate) ctx: L0Context,
    pub(crate) catalog: Rc<KernelCatalog>,
    pub(crate) rt: L0Runtime,
    bufs: Vec<DeviceBuffer>,
    stage: PinnedHostBuffer,
}

impl GpuTestCtx {
    pub(crate) fn new() -> Self {
        let ctx = L0Context::new().expect("L0Context::new");
        let catalog = Rc::new(KernelCatalog::load_from_dir(&ctx, kernels_dir()).expect("catalog"));
        let rt = L0Runtime::new(ctx.clone());
        let stage = PinnedHostBuffer::alloc(&ctx, 1 << 20, 256).expect("PinnedHostBuffer");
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
            let cap = len.next_power_of_two().max(1 << 20);
            self.stage = PinnedHostBuffer::alloc(&self.ctx, cap, 256).expect("grow stage");
        }
    }

    fn split_mut(bufs: &mut [DeviceBuffer], out: DevHandle) -> (&mut DeviceBuffer, SplitBufs<'_>) {
        let (left, right) = bufs.split_at_mut(out.idx);
        let (out_buf, tail) = right.split_first_mut().unwrap();
        (out_buf, SplitBufs(left, tail, out.idx))
    }

    pub(crate) fn alloc(&mut self, bytes: usize) -> DevHandle {
        let buf = self
            .rt
            .alloc_device_aligned(bytes.max(64))
            .expect("alloc_device");
        let h = DevHandle {
            idx: self.bufs.len(),
            addr: buf.device_addr(),
        };
        self.bufs.push(buf);
        h
    }

    pub(crate) fn alloc_pair(&mut self, bytes: usize) -> (DevHandle, DevHandle) {
        (self.alloc(bytes), self.alloc(bytes))
    }

    pub(crate) fn buf(&self, h: DevHandle) -> &DeviceBuffer {
        &self.bufs[h.idx]
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "typed w4a16_linear dispatch across DevHandles"
    )]
    pub(crate) fn launch_w4a16_linear(
        &mut self,
        x: DevHandle,
        qw: DevHandle,
        sc: DevHandle,
        y: DevHandle,
        m: usize,
        n: usize,
        k: usize,
    ) {
        let (y_buf, b) = Self::split_mut(&mut self.bufs, y);
        let args = pod!(exact TypedW4a16LinearArgs;
            x = b.get(x).typed_subslice_ref::<u16>(0, m * k).unwrap(),
            qweight = b.get(qw).typed_subslice_ref::<u32>(0, n * (k / 8)).unwrap(),
            scales = b.get(sc).typed_subslice_ref::<u16>(0, n * (k / 128)).unwrap(),
            y = y_buf.typed_subslice_mut::<u16>(0, m * n).unwrap(),
            m = m as i32, n = n as i32, k = k as i32, residual = TypedResidual::None);
        W4a16Kernels::new(&self.catalog)
            .w4a16_linear(self.rt.compute().unwrap(), args, None, &[])
            .unwrap();
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "typed q8_g128_linear_f16 dispatch across DevHandles"
    )]
    pub(crate) fn launch_q8_linear(
        &mut self,
        x: DevHandle,
        qw: DevHandle,
        sc: DevHandle,
        out: DevHandle,
        bias: Option<DevHandle>,
        in_place_res: bool,
        m: usize,
        n: usize,
        k: usize,
    ) {
        let (out_buf, b) = Self::split_mut(&mut self.bufs, out);
        let res = if in_place_res {
            TypedResidual::InPlace
        } else {
            TypedResidual::None
        };
        let args = pod!(exact TypedQ8LinearArgs;
            x = b.get(x).typed_subslice_ref::<u16>(0, m * k).unwrap(),
            qweight = b.get(qw).typed_subslice_ref::<u32>(0, n * (k / 4)).unwrap(),
            scales = b.get(sc).typed_subslice_ref::<u16>(0, n * (k / 128)).unwrap(),
            out = out_buf.typed_subslice_mut::<u16>(0, m * n).unwrap(),
            m = m as i32, out_features = n as i32, in_features = k as i32,
            bias = bias.map(|h| b.get(h).typed_subslice_ref::<u16>(0, n).unwrap()), residual = res);
        W4a16Kernels::new(&self.catalog)
            .q8_g128_linear_f16(self.rt.compute().unwrap(), args, None, &[])
            .unwrap();
    }

    pub(crate) fn launch_argmax_f16_single(
        &mut self,
        logits: DevHandle,
        out_tok: DevHandle,
        vocab: usize,
    ) {
        let (out_buf, b) = Self::split_mut(&mut self.bufs, out_tok);
        let (lref, omut) = (
            b.get(logits).as_typed_ref::<u16>().unwrap(),
            out_buf.as_typed_mut::<i32>().unwrap(),
        );
        MiscKernels::new(&self.catalog)
            .gpu_argmax_f16_single(
                self.rt.compute().unwrap(),
                lref,
                omut,
                None,
                1,
                vocab as i32,
                None,
                &[],
            )
            .unwrap();
    }

    pub(crate) fn copy_h2d_pinned(&mut self, dst: DevHandle, src: &PinnedHostBuffer, len: usize) {
        self.rt
            .compute()
            .unwrap()
            .copy_h2d(&mut self.bufs[dst.idx], src, len, None, &[])
            .unwrap();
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

    pub(crate) fn write<T: TestPod>(&mut self, h: DevHandle, vals: &[T]) {
        let bytes = slice_to_bytes(vals);
        if bytes.is_empty() {
            return;
        }
        self.ensure_stage(bytes.len());
        self.stage.write_bytes(&bytes).expect("write staging");
        let copy = self.rt.copy().expect("copy");
        copy.copy_h2d(&mut self.bufs[h.idx], &self.stage, bytes.len(), None, &[])
            .expect("h2d");
        copy.synchronize().expect("sync h2d");
    }

    pub(crate) fn upload<T: TestPod>(&mut self, vals: &[T]) -> DevHandle {
        let h = self.alloc(vals.len() * T::SIZE);
        self.write(h, vals);
        h
    }

    pub(crate) fn up<T: TestPod>(&mut self, vals: &[T]) -> u64 {
        self.upload(vals).addr
    }

    pub(crate) fn upload_bank(&mut self, experts: &[(Vec<u32>, Vec<u16>)]) -> MoeBank {
        let qw: Vec<u32> = experts.iter().flat_map(|v| &v.0).copied().collect();
        let sc: Vec<u16> = experts.iter().flat_map(|v| &v.1).copied().collect();
        MoeBank(self.up(&qw), self.up(&sc), 0)
    }

    pub(crate) fn upload_indirect_planes<const N: usize>(
        &mut self,
        pairs: [(u64, &PinnedHostBuffer); N],
    ) -> [u64; N] {
        pairs.map(|(d0, h1)| {
            self.up([
                d0.to_le_bytes(),
                (h1.as_bytes().as_ptr() as u64).to_le_bytes(),
            ]
            .as_flattened())
        })
    }

    pub(crate) fn sync_assert_f16(
        &mut self,
        label: &str,
        h: DevHandle,
        exp: &[f32],
        tol: f32,
        cos: f64,
    ) {
        self.sync();
        assert_parity(label, &self.download_f16(h, exp.len()), exp, tol, cos);
    }

    pub(crate) fn assert_f16_pair(
        &mut self,
        label: &str,
        a: DevHandle,
        b: DevHandle,
        n: usize,
        tol: f32,
        cos: f64,
    ) {
        let (got, want) = self.dl_f16_pair(a, b, n);
        assert_parity(label, &got, &want, tol, cos);
    }

    pub(crate) fn assert_bit_exact_bytes(
        &mut self,
        label: &str,
        checks: &[(&str, DevHandle, DevHandle, usize)],
    ) {
        for &(name, a, b, len) in checks {
            assert_eq!(
                self.download_bytes(a, len),
                self.download_bytes(b, len),
                "{label}: {name} mismatch"
            );
        }
    }

    pub(crate) fn download_bytes(&mut self, h: DevHandle, len: usize) -> Vec<u8> {
        self.ensure_stage(len);
        let copy = self.rt.copy().expect("copy");
        copy.copy_d2h(&mut self.stage, &self.bufs[h.idx], len, None, &[])
            .expect("d2h");
        copy.synchronize().expect("sync d2h");
        self.stage.as_bytes()[..len].to_vec()
    }

    pub(crate) fn download<T: TestPod>(&mut self, h: DevHandle, elems: usize) -> Vec<T> {
        bytes_to_vec(&self.download_bytes(h, elems * T::SIZE))
    }

    pub(crate) fn download_f16(&mut self, h: DevHandle, elems: usize) -> Vec<f32> {
        f16_bytes_to_f32_vec(&self.download_bytes(h, elems * 2))
    }

    pub(crate) fn dl_f16_pair(
        &mut self,
        a: DevHandle,
        b: DevHandle,
        n: usize,
    ) -> (Vec<f32>, Vec<f32>) {
        (self.download_f16(a, n), self.download_f16(b, n))
    }

    pub(crate) fn launch(&mut self, k: &Kernel, gs: (u32, u32), gc: (u32, u32), args: &LaunchArgs) {
        let (gsize, gcnt) = (
            GroupSize::new(gs.0, gs.1, 1),
            GroupCount::new(gc.0, gc.1, 1),
        );
        self.rt
            .compute()
            .unwrap()
            .launch_kernel(k, gsize, gcnt, args, None, &[])
            .expect("launch");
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
        assert!(self.rt.is_idle());
    }
}

pub(crate) const fn paged_kv(
    k_pages: u64,
    k_scales: u64,
    v_pages: u64,
    v_scales: u64,
    page_table: u64,
) -> PagedKvBufs {
    PagedKvBufs {
        k_pages,
        k_scales,
        v_pages,
        v_scales,
        page_table,
    }
}

pub(crate) fn find_esimd<'a>(
    cat: &'a KernelCatalog,
    hot: Option<HotKernel>,
    unit: KernelUnit,
    pat: &str,
) -> &'a Kernel {
    cat.hot_or_find_esimd(hot, unit, || pat.to_owned())
        .expect("esimd kernel")
}

pub(crate) fn f16_vec(len: usize, seed: usize, scale: f32) -> Vec<f16> {
    (0..len)
        .map(|i| f16::from_f32((((seed + i) as f32) * 0.031_7 + 0.42).sin() * scale))
        .collect()
}

pub(crate) fn f32_vec(len: usize, seed: usize, scale: f32, bias: f32) -> Vec<f32> {
    (0..len)
        .map(|i| bias + (((seed + i) as f32) * 0.021_3 - 0.19).cos() * scale)
        .collect()
}

#[inline]
pub(crate) fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
pub(crate) fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

pub(crate) fn cpu_softcap(v: f32, cap: f32) -> f32 {
    if cap > 0.0 {
        cap * (v / cap).tanh()
    } else {
        v
    }
}

fn finish_f16_linear(
    mut out: Vec<f32>,
    n: usize,
    bias: Option<&[f16]>,
    res: Option<&[f16]>,
) -> Vec<f32> {
    for (i, d) in out.iter_mut().enumerate() {
        *d += bias.map_or(0.0, |b| b[i % n].to_f32()) + res.map_or(0.0, |r| r[i].to_f32());
        *d = f16::from_f32(*d).to_f32();
    }
    out
}

pub(crate) fn quantize_pack_w4a16_g128(w: &[f32], n: usize, k: usize) -> (Vec<u32>, Vec<u16>) {
    w4a16::quantize_pack_w4a16_g128(w, n, k).expect("quantize_pack_w4a16_g128")
}

pub(crate) fn ref_w4a16_linear(
    x: &[f16],
    qw: &[u32],
    sc: &[u16],
    m: usize,
    n: usize,
    k: usize,
    res: Option<&[f16]>,
) -> Vec<f32> {
    finish_f16_linear(
        w4a16::ref_gemm_w4a16_g128(&f16_bits(x), qw, sc, m, n, k).unwrap(),
        n,
        None,
        res,
    )
}

pub(crate) fn interleave_tile_pairs<T: Copy>(
    a: &[T],
    b: &[T],
    num_tiles: usize,
    tile_len: usize,
) -> Vec<T> {
    let mut out = Vec::with_capacity(a.len() + b.len());
    for t in 0..num_tiles {
        out.extend_from_slice(&a[t * tile_len..(t + 1) * tile_len]);
        out.extend_from_slice(&b[t * tile_len..(t + 1) * tile_len]);
    }
    out
}

pub(crate) fn interleave_w4_gate_up_tiles(
    g_qw: &[u32],
    g_sc: &[u16],
    u_qw: &[u32],
    u_sc: &[u16],
    inter: usize,
    hidden: usize,
) -> (Vec<u32>, Vec<u16>) {
    let (nt, nkg) = (inter / 16, hidden / 128);
    (
        interleave_tile_pairs(g_qw, u_qw, nt, nkg * 256),
        interleave_tile_pairs(g_sc, u_sc, nt, nkg * 16),
    )
}

pub(crate) fn pack_interleaved_gate_up_w3a16(
    gate_w: &[f32],
    up_w: &[f32],
    inter: usize,
    hidden: usize,
) -> (Vec<u32>, Vec<u16>) {
    let pack = |w: &[f32]| {
        let mut qw = vec![0u32; w3a16::W3A16G64Spec::qweights_u32_count(inter, hidden)];
        let mut sc = vec![0u16; w3a16::W3A16G64Spec::scales_f16_count(inter, hidden)];
        w3a16::quantize_pack_w3a16_g64(w, inter, hidden, &mut qw, &mut sc).unwrap();
        (qw, sc)
    };
    let ((g_qw, g_sc), (u_qw, u_sc)) = (pack(gate_w), pack(up_w));
    let (nt, nkg) = (inter / 16, hidden / 64);
    (
        interleave_tile_pairs(&g_qw, &u_qw, nt, nkg * 96),
        interleave_tile_pairs(&g_sc, &u_sc, nt, nkg * 16),
    )
}

pub(crate) fn quantize_pack_q8_g128(w: &[f32], n: usize, k: usize) -> (Vec<u32>, Vec<u16>) {
    q8::quantize_pack_q8_g128(w, n, k).expect("quantize_pack_q8_g128")
}

#[expect(
    clippy::too_many_arguments,
    reason = "CPU Q8_0 g128 reference with optional bias and residual"
)]
pub(crate) fn ref_q8_g128_linear(
    x: &[f16],
    qw: &[u32],
    sc: &[u16],
    m: usize,
    n: usize,
    k: usize,
    bias: Option<&[f16]>,
    res: Option<&[f16]>,
) -> Vec<f32> {
    finish_f16_linear(
        q8::ref_gemm_q8_g128(&f16_bits(x), qw, sc, m, n, k).unwrap(),
        n,
        bias,
        res,
    )
}

pub(crate) fn make_nvfp4_matrix(n: usize, k: usize, seed: usize) -> (Vec<u32>, Vec<u8>) {
    let raw_w: Vec<u8> = (0..n * k / 2)
        .map(|i| {
            (((i * 7 + seed * 3 + 1) & 0xF) as u8) | ((((i * 11 + seed * 5 + 9) & 0xF) as u8) << 4)
        })
        .collect();
    let raw_s: Vec<u8> = (0..n * k / 16)
        .map(|i| match (i + seed) % 10 {
            0 => 0x01,
            1 => 0x04,
            2 => 0x07,
            3 => 0x08,
            _ => (0x18 + ((i * 13 + seed * 7) % 0x38)) as u8,
        })
        .collect();
    nvfp4::repack_row_major_nvfp4_g16(&raw_w, &raw_s, n, k).expect("repack_row_major_nvfp4_g16")
}

pub(crate) fn cosine_sim_f32(a: &[f32], b: &[f32]) -> f64 {
    assert_eq!(a.len(), b.len());
    let (dot, na, nb) = a
        .iter()
        .zip(b)
        .fold((0.0f64, 0.0f64, 0.0f64), |(d, x2, y2), (&x, &y)| {
            let (xf, yf) = (f64::from(x), f64::from(y));
            (d + xf * yf, x2 + xf * xf, y2 + yf * yf)
        });
    if na == 0.0 || nb == 0.0 {
        0.0
    } else {
        dot / (na.sqrt() * nb.sqrt())
    }
}

pub(crate) fn max_abs_err_f32(got: &[f32], expected: &[f32]) -> f32 {
    got.iter()
        .zip(expected)
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max)
}

pub(crate) fn assert_parity(label: &str, got: &[f32], want: &[f32], max_tol: f32, min_cos: f64) {
    let (err, cos) = (max_abs_err_f32(got, want), cosine_sim_f32(got, want));
    eprintln!("[{label}] max_err={err:.5} cos={cos:.7}");
    assert!(err <= max_tol, "{label}: max_err={err} > {max_tol}");
    assert!(cos >= min_cos, "{label}: cos={cos} < {min_cos}");
}

pub(crate) fn assert_rows_match_single<T: PartialEq>(label: &str, single: &[T], got: &[T]) {
    assert_eq!(
        got.iter()
            .zip(single.iter().cycle())
            .position(|(a, b)| a != b),
        None,
        "{label}: first differing lane"
    );
}

pub(crate) struct SparseKvFixture {
    pub(crate) pt: Vec<i32>,
    pub(crate) k: Vec<u8>,
    pub(crate) v: Vec<u8>,
    pub(crate) ks: Vec<u16>,
    pub(crate) vs: Vec<u16>,
    pub(crate) n_kv: usize,
}

impl SparseKvFixture {
    pub(crate) fn build(max_pages: usize, n_kv: usize, pt: Vec<i32>) -> Self {
        let (pb, pe) = (n_kv * 64 * 256, n_kv * 64);
        let mk_kv = |m, a| {
            (0..max_pages * pb)
                .map(|i| (((i * m + a) % 241) as i32 - 120) as i8 as u8)
                .collect()
        };
        let mk_sc = |b: f32, m, s: f32| {
            (0..max_pages * pe)
                .map(|i| f16::from_f32(b + (i % m) as f32 * s).to_bits())
                .collect()
        };
        Self {
            pt,
            k: mk_kv(37, 11),
            v: mk_kv(29, 7),
            ks: mk_sc(0.02, 19, 0.005),
            vs: mk_sc(0.015, 23, 0.004),
            n_kv,
        }
    }

    pub(crate) fn mk_q_gate(m: usize, n_heads: usize) -> (Vec<u16>, Vec<u16>) {
        let mk = |mul, md, off: f32, st: f32| {
            (0..m * n_heads * 256)
                .map(|i| f16::from_f32((((i * mul) % md) as f32 - off) * st).to_bits())
                .collect()
        };
        (mk(17, 41, 20.0, 0.05), mk(13, 31, 15.0, 0.1))
    }

    pub(crate) fn upload_vram(
        &self,
        g: &mut GpuTestCtx,
        pages: Option<usize>,
    ) -> ([DevHandle; 4], DevHandle) {
        let (pb, pe, vp) = (
            self.n_kv * 64 * 256,
            self.n_kv * 64,
            pages.unwrap_or(self.pt.len()),
        );
        let bufs = [
            g.upload(&self.k[..vp * pb]),
            g.upload(&self.v[..vp * pb]),
            g.upload(&self.ks[..vp * pe]),
            g.upload(&self.vs[..vp * pe]),
        ];
        let pt = match pages {
            Some(_) => g.upload(&(0..vp as i32).collect::<Vec<_>>()),
            None => g.upload(&self.pt),
        };
        (bufs, pt)
    }

    pub(crate) fn pin_host(
        &self,
        g: &mut GpuTestCtx,
        poison_pages: usize,
    ) -> ([PinnedHostBuffer; 4], PinnedHostBuffer, PagedKvBufs) {
        let (mut hk, mut hv, hks, hvs, hpt) = (
            g.pin(&self.k),
            g.pin(&self.v),
            g.pin(&self.ks),
            g.pin(&self.vs),
            g.pin(&self.pt),
        );
        let pb = poison_pages * self.n_kv * 64 * 256;
        if pb > 0 {
            hk.as_bytes_mut()[..pb].fill(0x5A);
            hv.as_bytes_mut()[..pb].fill(0x5A);
        }
        let p = |b: &PinnedHostBuffer| b.as_bytes().as_ptr() as u64;
        let kv = paged_kv(p(&hk), p(&hks), p(&hv), p(&hvs), p(&hpt));
        ([hk, hv, hks, hvs], hpt, kv)
    }

    pub(crate) fn pack_dense_row(&self, row_slots: &[i32], dst: &mut [PinnedHostBuffer; 4]) {
        let [dk, dv, dks, dvs] = dst;
        let (dk, dv, dks, dvs) = (
            dk.as_bytes_mut(),
            dv.as_bytes_mut(),
            dks.as_bytes_mut(),
            dvs.as_bytes_mut(),
        );
        for (dst_pos, &src_pos_i32) in row_slots.iter().enumerate() {
            let src_pos = src_pos_i32 as usize;
            let (sp, ss, dp, ds) = (
                self.pt[src_pos / 64] as usize,
                src_pos % 64,
                dst_pos / 64,
                dst_pos % 64,
            );
            for kvh in 0..self.n_kv {
                let (so, doff) = (
                    (sp * self.n_kv + kvh) * 64 + ss,
                    (dp * self.n_kv + kvh) * 64 + ds,
                );
                dk[doff * 256..(doff + 1) * 256].copy_from_slice(&self.k[so * 256..(so + 1) * 256]);
                dv[doff * 256..(doff + 1) * 256].copy_from_slice(&self.v[so * 256..(so + 1) * 256]);
                dks[doff * 2..doff * 2 + 2].copy_from_slice(&self.ks[so].to_le_bytes());
                dvs[doff * 2..doff * 2 + 2].copy_from_slice(&self.vs[so].to_le_bytes());
            }
        }
    }

    pub(crate) fn sparse_params(
        kv: PagedKvBufs,
        qgo: (u64, u64, u64),
        sc: (u64, u64),
        d: (usize, usize, usize, usize),
    ) -> GqaSparseDecode256Params {
        pod!(GqaSparseDecode256Params;
            q_rot = qgo.0, attn_gate = qgo.1, k_pages = kv.k_pages, k_scales = kv.k_scales,
            v_pages = kv.v_pages, v_scales = kv.v_scales, page_table = kv.page_table,
            row_slots = sc.0, row_counts = sc.1, out = qgo.2,
            m = d.0 as i32, n_heads = d.1 as i32, n_kv_heads = d.2 as i32, row_slot_stride = d.3 as i32)
    }

    pub(crate) fn usm_params(
        kv_v: PagedKvBufs,
        kv_h: PagedKvBufs,
        qgo: (u64, u64, u64),
        sc: (u64, u64),
        d: (usize, usize, usize, usize),
        vram_cap: usize,
    ) -> GqaUsmSparseDecode256Params {
        pod!(GqaUsmSparseDecode256Params;
            q_rot = qgo.0, attn_gate = qgo.1, k_pages_v = kv_v.k_pages, k_scales_v = kv_v.k_scales,
            v_pages_v = kv_v.v_pages, v_scales_v = kv_v.v_scales, page_table_v = kv_v.page_table,
            k_pages_h = kv_h.k_pages, k_scales_h = kv_h.k_scales, v_pages_h = kv_h.v_pages,
            v_scales_h = kv_h.v_scales, page_table_h = kv_h.page_table, row_slots = sc.0,
            row_counts = sc.1, out = qgo.2, m = d.0 as i32, n_heads = d.1 as i32,
            n_kv_heads = d.2 as i32, row_slot_stride = d.3 as i32, vram_cap_tokens = vram_cap as i32)
    }
}

#[derive(Clone, Copy)]
pub(crate) struct MoeBank(pub u64, pub u64, pub u64);

#[derive(Clone, Copy)]
pub(crate) struct MoeGrp(pub [u64; 5], pub i32, pub i32);

impl MoeBank {
    pub(crate) fn m1_gu(
        self,
        x: u64,
        ids: u64,
        mid: u64,
        inter: usize,
        caps: (f32, f32),
    ) -> MoeM1GateUpParams {
        pod!(MoeM1GateUpParams;
            x = x, experts_qw = self.0, experts_sc = self.1, experts_global_scales = self.2,
            active_expert_ids = ids, out_mid = mid, inter = inter as i32, act_p0 = caps.0, act_p1 = caps.1)
    }

    pub(crate) fn m1_dn(
        self,
        mid: u64,
        iw: (u64, u64),
        ry: (u64, u64),
        d: (usize, usize, usize),
    ) -> MoeM1DownAccumParams {
        pod!(MoeM1DownAccumParams;
            x_mid = mid, experts_qw = self.0, experts_sc = self.1, experts_global_scales = self.2,
            active_expert_ids = iw.0, active_expert_weights = iw.1, residual_add = ry.0, y = ry.1,
            num_active = d.0 as i32, hidden = d.1 as i32, inter = d.2 as i32)
    }

    pub(crate) fn grp_gu(
        self,
        x: u64,
        g: MoeGrp,
        mid: u64,
        d: (usize, usize),
        caps: (f32, f32),
    ) -> MoeGroupedGateUpParams {
        pod!(MoeGroupedGateUpParams;
            x = x, experts_qw = self.0, experts_sc = self.1, experts_global_scales = self.2,
            group_slots = g.0[0], group_tok_cnt = g.0[1], group_tok_ids = g.0[2], group_pair_ids = g.0[3],
            out_mid = mid, num_groups = g.1, group_stride = g.2,
            inter = d.0 as i32, hidden = d.1 as i32, act_p0 = caps.0, act_p1 = caps.1)
    }

    pub(crate) fn grp_dn(
        self,
        mid: u64,
        g: MoeGrp,
        pair_out: u64,
        d: (usize, usize),
    ) -> MoeGroupedDownStage1Params {
        pod!(MoeGroupedDownStage1Params;
            x_mid = mid, experts_qw = self.0, experts_sc = self.1, experts_global_scales = self.2,
            group_slots = g.0[0], group_tok_cnt = g.0[1], group_pair_ids = g.0[3], group_tok_wts = g.0[4],
            pair_out_half = pair_out, num_groups = g.1, group_stride = g.2, hidden = d.0 as i32, inter = d.1 as i32)
    }
}

pub(crate) fn moe_down_reduce_args(
    pair_out: u64,
    cp: (u64, u64),
    y: u64,
    d: (usize, usize, usize),
    res: Option<u64>,
) -> MoeDownReduceArgs {
    pod!(exact MoeDownReduceArgs;
        pair_out_half = pair_out, tok_hot_cnt = cp.0, tok_hot_pair_ids = cp.1, y = y,
        m = d.0 as i32, top_k = d.1 as i32, hidden = d.2 as i32, residual_add = res)
}

pub(crate) fn router_s1_params(
    a: (u64, u64, u64, u64),
    sh: (u64, u64, u64),
    wgs: usize,
    d: (usize, usize, usize),
) -> MoeRouterStage1SharedGuParams {
    pod!(exact MoeRouterStage1SharedGuParams;
        x = a.0, router_w = a.1, router_bias = a.2, logits_scratch = a.3, shared_gu_qw = sh.0,
        shared_gu_sc = sh.1, shared_mid = sh.2, router_wgs = wgs as i32, num_c32 = (d.1 / 32) as i32,
        num_experts = d.0 as i32, hidden = d.1 as i32, num_k_groups = (d.1 / 128) as i32,
        num_sh_tiles = (d.2 / 16) as i32, sh_inter = d.2 as i32, pad = 0)
}

pub(crate) fn router_s2_params(
    xl: (u64, u64),
    iwk: (u64, u64, u64),
    sh: (u64, u64, u64),
    hot: (u64, u64, u64),
    d: (usize, usize, usize, usize),
    sig: bool,
) -> MoeRouter512Stage2Params {
    pod!(exact MoeRouter512Stage2Params;
        x = xl.0, logits_scratch = xl.1, out_ids = iwk.0, out_wts = iwk.1, out_k_eff = iwk.2,
        shared_gate_w = sh.0, mlp_hc_post = sh.1, out_shared_hc_post = sh.2, slot_table_layer = hot.0,
        out_hot_slots = hot.1, out_hot_wts = hot.2, num_experts = d.0 as i32, hidden = d.1 as i32,
        num_c32 = (d.1 / 32) as i32, top_k = d.2 as i32, moe_min_k = d.3 as i32,
        use_sigmoid = u32::from(sig), norm_topk_prob = 1, broadcast_mlp_post = 0, route_scale = 1.0, moe_top_p = 1.0)
}

pub(crate) fn router_s2_meta_params(
    xl: (u64, u64),
    iwk: (u64, u64, u64),
    sh: (u64, u64, u64),
    sm: (u64, u64),
    d: (usize, usize, usize, usize),
    sig: bool,
) -> MoeRouter512Stage2MetaParams {
    pod!(exact MoeRouter512Stage2MetaParams;
        x = xl.0, logits_scratch = xl.1, out_ids = iwk.0, out_wts = iwk.1, out_k_eff = iwk.2,
        shared_gate_w = sh.0, mlp_hc_post = sh.1, out_shared_hc_post = sh.2, slot_table_layer = sm.0,
        out_batch_meta = sm.1, num_experts = d.0 as i32, hidden = d.1 as i32, top_k = d.2 as i32,
        moe_min_k = d.3 as i32, use_sigmoid = u32::from(sig), norm_topk_prob = 1,
        broadcast_mlp_post = 0, route_scale = 1.0, moe_top_p = 1.0, pad = 0)
}
