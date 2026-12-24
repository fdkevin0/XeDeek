//! Shared GPU test harness, compact LE POD/arg helpers, and `xedeek-core` quantizer delegates.

use std::rc::Rc;

use half::f16;
use xedeek_core::quant::{nvfp4, q8, w3a16, w4a16};
pub(crate) use xedeek_l0::resolve_kernels_path as kernels_dir;
use xedeek_l0::{
    ComputeSink, DeviceBuffer, GroupCount, GroupSize, HotKernel, Kernel, KernelCatalog, KernelUnit,
    L0Context, L0Runtime, LaunchArgs, PagedKvBufs, PinnedHostBuffer, TypedQ8LinearArgs,
    TypedResidual, TypedW4a16LinearArgs, W4a16Kernels, ZebinBundle,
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
        let (idx, addr) = (self.bufs.len(), buf.device_addr());
        self.bufs.push(buf);
        DevHandle { idx, addr }
    }

    pub(crate) fn alloc_pair(&mut self, bytes: usize) -> (DevHandle, DevHandle) {
        (self.alloc(bytes), self.alloc(bytes))
    }

    pub(crate) fn buf(&self, h: DevHandle) -> &DeviceBuffer {
        &self.bufs[h.idx]
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "test harness helper dispatching typed w4a16_linear across DevHandles"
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
        assert!(x.idx != y.idx && qw.idx != y.idx && sc.idx != y.idx);
        let (left, right) = self.bufs.split_at_mut(y.idx);
        let (y_buf, tail) = right.split_first_mut().unwrap();
        let get = |h: DevHandle| {
            if h.idx < y.idx {
                &left[h.idx]
            } else {
                &tail[h.idx - y.idx - 1]
            }
        };
        let list = self.rt.compute().unwrap();
        W4a16Kernels::new(&self.catalog)
            .w4a16_linear(
                list,
                TypedW4a16LinearArgs {
                    x: get(x).typed_subslice_ref::<u16>(0, m * k).unwrap(),
                    qweight: get(qw).typed_subslice_ref::<u32>(0, n * (k / 8)).unwrap(),
                    scales: get(sc).typed_subslice_ref::<u16>(0, n * (k / 128)).unwrap(),
                    y: y_buf.typed_subslice_mut::<u16>(0, m * n).unwrap(),
                    m: m as i32,
                    n: n as i32,
                    k: k as i32,
                    residual: TypedResidual::None,
                },
                None,
                &[],
            )
            .unwrap();
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "test harness helper dispatching typed q8_g128_linear_f16 across DevHandles"
    )]
    pub(crate) fn launch_q8_linear(
        &mut self,
        x: DevHandle,
        qw: DevHandle,
        sc: DevHandle,
        out: DevHandle,
        bias: Option<DevHandle>,
        in_place_residual: bool,
        m: usize,
        n: usize,
        k: usize,
    ) {
        assert!(x.idx != out.idx && qw.idx != out.idx && sc.idx != out.idx);
        if let Some(b) = bias {
            assert_ne!(b.idx, out.idx);
        }
        let (left, right) = self.bufs.split_at_mut(out.idx);
        let (out_buf, tail) = right.split_first_mut().unwrap();
        let get = |h: DevHandle| {
            if h.idx < out.idx {
                &left[h.idx]
            } else {
                &tail[h.idx - out.idx - 1]
            }
        };
        let list = self.rt.compute().unwrap();
        W4a16Kernels::new(&self.catalog)
            .q8_g128_linear_f16(
                list,
                TypedQ8LinearArgs {
                    x: get(x).typed_subslice_ref::<u16>(0, m * k).unwrap(),
                    qweight: get(qw).typed_subslice_ref::<u32>(0, n * (k / 4)).unwrap(),
                    scales: get(sc).typed_subslice_ref::<u16>(0, n * (k / 128)).unwrap(),
                    out: out_buf.typed_subslice_mut::<u16>(0, m * n).unwrap(),
                    m: m as i32,
                    out_features: n as i32,
                    in_features: k as i32,
                    bias: bias.map(|b| get(b).typed_subslice_ref::<u16>(0, n).unwrap()),
                    residual: if in_place_residual {
                        TypedResidual::InPlace
                    } else {
                        TypedResidual::None
                    },
                },
                None,
                &[],
            )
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

    pub(crate) fn sync_assert_f16(
        &mut self,
        label: &str,
        h: DevHandle,
        exp: &[f32],
        tol: f32,
        cos: f64,
    ) {
        self.sync();
        let got = self.download_f16(h, exp.len());
        assert_parity(label, &got, exp, tol, cos);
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
        self.rt
            .compute()
            .expect("compute")
            .launch_kernel(
                k,
                GroupSize::new(gs.0, gs.1, 1),
                GroupCount::new(gc.0, gc.1, 1),
                args,
                None,
                &[],
            )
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

pub(crate) fn load_norms_rope_bundle() -> ZebinBundle {
    crate::common::read_pack(&kernels_dir())
        .bundle_for(KernelUnit::NormsRope)
        .expect("NormsRope unit in pack")
        .clone()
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
        if let Some(b) = bias {
            *d += b[i % n].to_f32();
        }
        if let Some(r) = res {
            *d += r[i].to_f32();
        }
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

pub(crate) fn quantize_pack_w3a16_g64(w: &[f32], n: usize, k: usize) -> (Vec<u32>, Vec<u16>) {
    let mut qw = vec![0u32; w3a16::W3A16G64Spec::qweights_u32_count(n, k)];
    let mut sc = vec![0u16; w3a16::W3A16G64Spec::scales_f16_count(n, k)];
    w3a16::quantize_pack_w3a16_g64(w, n, k, &mut qw, &mut sc).expect("quantize_pack_w3a16_g64");
    (qw, sc)
}

pub(crate) fn ref_w3a16_gemv_f16(
    x: &[f16],
    qw: &[u32],
    sc: &[u16],
    n: usize,
    k: usize,
) -> Vec<f32> {
    let mut out = vec![0.0f32; n];
    w3a16::ref_gemv_w3a16_g64_f16(&f16_bits(x), qw, sc, n, k, &mut out).unwrap();
    out
}

pub(crate) fn pack_interleaved_gate_up_w3a16(
    gate_w: &[f32],
    up_w: &[f32],
    inter: usize,
    hidden: usize,
) -> (Vec<u32>, Vec<u16>) {
    let ((g_qw, g_sc), (u_qw, u_sc)) = (
        quantize_pack_w3a16_g64(gate_w, inter, hidden),
        quantize_pack_w3a16_g64(up_w, inter, hidden),
    );
    let (tile_qw, tile_sc) = ((hidden / 64) * 96, (hidden / 64) * 16);
    let (mut out_qw, mut out_sc) = (
        Vec::with_capacity(g_qw.len() * 2),
        Vec::with_capacity(g_sc.len() * 2),
    );
    for t in 0..(inter / 16) {
        out_qw.extend_from_slice(&g_qw[t * tile_qw..(t + 1) * tile_qw]);
        out_qw.extend_from_slice(&u_qw[t * tile_qw..(t + 1) * tile_qw]);
        out_sc.extend_from_slice(&g_sc[t * tile_sc..(t + 1) * tile_sc]);
        out_sc.extend_from_slice(&u_sc[t * tile_sc..(t + 1) * tile_sc]);
    }
    (out_qw, out_sc)
}

pub(crate) fn quantize_pack_q8_g128(w: &[f32], n: usize, k: usize) -> (Vec<u32>, Vec<u16>) {
    q8::quantize_pack_q8_g128(w, n, k).expect("quantize_pack_q8_g128")
}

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
    let raw_w: Vec<u8> = (0..(n * k / 2))
        .map(|i| {
            (((i * 7 + seed * 3 + 1) & 0xF) as u8) | ((((i * 11 + seed * 5 + 9) & 0xF) as u8) << 4)
        })
        .collect();
    let raw_s: Vec<u8> = (0..(n * k / 16))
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
