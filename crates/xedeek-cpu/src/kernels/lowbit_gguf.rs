//! CPU cold-offload `TileDotKernel` & mixed-format SwiGLU MoE evaluator for native low-bit GGUF
//! formats (`IQ4_XS`, `Q3_K`, `IQ3_XXS`, `IQ3_S`, `Q2_K`, `Q2_0`, `IQ2_XXS`, `IQ2_XS`, `IQ2_S`)
//! plus mixed-layer pairings with `W4A16_G32_ASYM` / `W3A16_G64` / `W4A16_G128`.

use xedeek_core::quant::f16_bits_to_f32;
use xedeek_core::quant::lowbit::{
    decode_iq2_s_tile_blk, decode_iq2_xs_tile_blk, decode_iq2_xxs_tile_blk, decode_iq3_s_tile_blk,
    decode_iq3_xxs_tile_blk, decode_iq4_xs_tile_blk, decode_q2_0_tile_blk, decode_q2_k_tile_blk,
    decode_q3_k_tile_blk,
};
use xedeek_core::quant::mxfp4::ue8m0_lut;
use xedeek_core::quant::mxfp8::Mxfp8G32Spec;
use xedeek_core::quant::nvfp4::fp8_e4m3fn_lut;
use xedeek_core::quant::w4a16_g32_asym::W4A16G32AsymSpec;
use xedeek_sys::{InferenceActiveGuard, SpinPool, SyncMutPtr};

use crate::error::CpuMoeError;
use crate::kernel_skeleton::{eval_tiled_moe, Fp4Activation, Fp4ExpertSlice, TileDotKernel};
use crate::mxfp4_relu2::Mxfp4TileKernel;
use crate::nvfp4_avx512::Nvfp4TileKernel;
use crate::scratch::{
    check_fp4_io_f16, check_route_weights_len, collect_fp4_active_groups, ensure_zeroed,
    run_and_reduce_fp4_tls, ScratchBuffers,
};
use crate::simd_util::{clamped_relu2_scalar, convert_f32_to_f16, swiglu_softcap_f16_scalar};
use crate::types::{
    CpuIsa, LowBitExpertGroup, LowBitExpertView, MoeWeightFormat, Relu2ExpertGroup, Relu2ExpertView,
};

#[inline]
fn dot_kblk256_via_decoder(
    x: &[f32],
    qw: &[u32],
    sc: &[u8],
    out: &mut [f32; 16],
    decode_blk: fn(&[u32], &[u8], usize, &mut [f32; 256]),
) {
    let mut w = [0.0f32; 256];
    for (lane, acc) in out.iter_mut().enumerate() {
        decode_blk(qw, sc, lane, &mut w);
        let mut s = 0.0f32;
        for (xv, wv) in x[..256].iter().zip(&w) {
            s += xv * wv;
        }
        *acc += s;
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
#[inline]
unsafe fn dot_iq4_xs_kblk_avx512<const CNT: usize>(
    xp: &[*const f32; CNT],
    k_off: usize,
    qw_blk: *const u32,
    sc_blk: *const u8,
    totals: &mut [core::arch::x86_64::__m512; CNT],
) {
    use core::arch::x86_64::{
        __m512i, _mm512_and_si512, _mm512_cvtepi32_ps, _mm512_fmadd_ps, _mm512_loadu_ps,
        _mm512_loadu_si512, _mm512_permutexvar_ps, _mm512_set1_epi32, _mm512_set1_ps,
        _mm512_setzero_ps, _mm512_srli_epi32, _mm512_sub_epi32,
    };
    use xedeek_core::quant::lowbit_luts::KVALUES_IQ4NL_F32;

    let lut = _mm512_loadu_ps(KVALUES_IQ4NL_F32.as_ptr());
    let m0f = _mm512_set1_epi32(0x0F);
    let c32 = _mm512_set1_epi32(32);
    let mut d_arr = [0.0f32; 16];
    let mut sch = [0i32; 16];
    let mut scl = [0i32; 16];
    for lane in 0..16 {
        let d_b = [*sc_blk.add(2 * lane), *sc_blk.add(2 * lane + 1)];
        d_arr[lane] = f16_bits_to_f32(u16::from_le_bytes(d_b));
        let h_b = [*sc_blk.add(32 + 2 * lane), *sc_blk.add(32 + 2 * lane + 1)];
        sch[lane] = i32::from(u16::from_le_bytes(h_b));
        let l_b = [
            *sc_blk.add(64 + 4 * lane),
            *sc_blk.add(64 + 4 * lane + 1),
            *sc_blk.add(64 + 4 * lane + 2),
            *sc_blk.add(64 + 4 * lane + 3),
        ];
        scl[lane] = i32::from_le_bytes(l_b);
    }
    let d_v = _mm512_loadu_ps(d_arr.as_ptr());
    let mut blk_acc = [_mm512_setzero_ps(); CNT];
    for ib in 0..8 {
        let mut sc6 = [0i32; 16];
        for lane in 0..16 {
            let lo = (scl[lane] >> (4 * ib)) & 0x0F;
            let hi = ((sch[lane] >> (2 * ib)) & 3) << 4;
            sc6[lane] = lo | hi;
        }
        let sc_v = _mm512_cvtepi32_ps(_mm512_sub_epi32(
            _mm512_loadu_si512(sc6.as_ptr().cast::<__m512i>()),
            c32,
        ));
        let mut ib_acc = [_mm512_setzero_ps(); CNT];
        for p in 0..4 {
            let mut w_i = _mm512_loadu_si512(qw_blk.add(ib * 64 + p * 16).cast::<__m512i>());
            for j in 0..8 {
                let nib = _mm512_and_si512(w_i, m0f);
                let wv = _mm512_permutexvar_ps(nib, lut);
                let x_idx = k_off + ib * 32 + p * 8 + j;
                for c in 0..CNT {
                    let xv = _mm512_set1_ps(*xp[c].add(x_idx));
                    ib_acc[c] = _mm512_fmadd_ps(wv, xv, ib_acc[c]);
                }
                w_i = _mm512_srli_epi32::<4>(w_i);
            }
        }
        for c in 0..CNT {
            blk_acc[c] = _mm512_fmadd_ps(ib_acc[c], sc_v, blk_acc[c]);
        }
    }
    for c in 0..CNT {
        totals[c] = _mm512_fmadd_ps(blk_acc[c], d_v, totals[c]);
    }
}

macro_rules! define_lowbit_tile_kernel {
    ($name:ident, $u32g:expr, $scb:expr, $decode:ident) => {
        pub(crate) struct $name;
        impl TileDotKernel for $name {
            const K_BLK: usize = 256;
            const U32_PER_KBLK: usize = $u32g;
            const GROUPS_PER_KBLK: usize = 1;
            const SUBS_PER_GRP: usize = 1;
            const SC_BYTES_PER_KBLK: usize = $scb;
            const HAS_GLOBAL_SCALE: bool = false;

            #[inline]
            fn decode_scale_scalar(_: u8) -> f32 {
                1.0
            }

            #[inline]
            fn dot_kblk_scalar(x: &[f32], qw: &[u32], sc: &[u8], out: &mut [f32; 16]) {
                dot_kblk256_via_decoder(x, qw, sc, out, $decode);
            }

            #[cfg(target_arch = "x86_64")]
            type Avx512ScaleState = ();
            #[cfg(target_arch = "x86_64")]
            unsafe fn init_avx512_scale_state() {}
            #[cfg(target_arch = "x86_64")]
            unsafe fn decode_scale_16_avx512(_: *const u8, (): &()) -> core::arch::x86_64::__m512 {
                unreachable!()
            }
            #[cfg(target_arch = "x86_64")]
            type VbmiScaleState = ();
            #[cfg(target_arch = "x86_64")]
            unsafe fn init_vbmi_scale_state() {}
            #[cfg(target_arch = "x86_64")]
            unsafe fn dot_kblk_avx512bf16_vbmi<const CNT: usize>(
                (): &(),
                _: core::arch::x86_64::__m512i,
                _: &[*const u32; CNT],
                _: usize,
                _: *const u32,
                _: *const u8,
                _: &mut [core::arch::x86_64::__m512; CNT],
            ) {
                unreachable!()
            }
            #[cfg(target_arch = "x86_64")]
            type Avx2ScaleState = ();
            #[cfg(target_arch = "x86_64")]
            unsafe fn init_avx2_scale_state() {}
            #[cfg(target_arch = "x86_64")]
            unsafe fn decode_scale_8_avx2(_: *const u8, (): &()) -> core::arch::x86_64::__m256 {
                unreachable!()
            }
        }
    };
}

define_lowbit_tile_kernel!(Iq4XsTileKernel, 512, 128, decode_iq4_xs_tile_blk);
define_lowbit_tile_kernel!(Q3KTileKernel, 384, 224, decode_q3_k_tile_blk);
define_lowbit_tile_kernel!(Iq3XxsTileKernel, 384, 32, decode_iq3_xxs_tile_blk);
define_lowbit_tile_kernel!(Iq3STileKernel, 416, 96, decode_iq3_s_tile_blk);
define_lowbit_tile_kernel!(Q2KTileKernel, 256, 320, decode_q2_k_tile_blk);
define_lowbit_tile_kernel!(Q2_0TileKernel, 256, 128, decode_q2_0_tile_blk);
define_lowbit_tile_kernel!(Iq2XxsTileKernel, 256, 32, decode_iq2_xxs_tile_blk);
define_lowbit_tile_kernel!(Iq2XsTileKernel, 256, 160, decode_iq2_xs_tile_blk);
define_lowbit_tile_kernel!(Iq2STileKernel, 288, 160, decode_iq2_s_tile_blk);

#[inline]
fn eval_kblk256_tile<K: TileDotKernel + 'static>(
    isa: CpuIsa,
    x_f32: &[f32],
    offs: &[usize],
    qw_tile: &[u32],
    sc_tile: &[u8],
    nk: usize,
    out: &mut [[f32; 16]],
) {
    #[cfg(target_arch = "x86_64")]
    if std::any::TypeId::of::<K>() == std::any::TypeId::of::<Iq4XsTileKernel>()
        && matches!(isa, CpuIsa::Avx512 | CpuIsa::Avx512Bf16)
    {
        let cnt = offs.len();
        macro_rules! run_iq4 {
            ($c:literal) => {{
                use core::arch::x86_64::{_mm512_setzero_ps, _mm512_storeu_ps};
                // SAFETY: Caller validated `offs[j] + nk * 256 <= x_f32.len()` and `avx512f,fma`.
                unsafe {
                    let xp: [*const f32; $c] = std::array::from_fn(|j| x_f32.as_ptr().add(offs[j]));
                    let mut totals = [_mm512_setzero_ps(); $c];
                    for kb in 0..nk {
                        dot_iq4_xs_kblk_avx512::<$c>(
                            &xp,
                            kb * 256,
                            qw_tile.as_ptr().add(kb * 512),
                            sc_tile.as_ptr().add(kb * 128),
                            &mut totals,
                        );
                    }
                    for j in 0..$c {
                        _mm512_storeu_ps(out[j].as_mut_ptr(), totals[j]);
                    }
                }
                return;
            }};
        }
        match cnt {
            1 => run_iq4!(1),
            2 => run_iq4!(2),
            3 => run_iq4!(3),
            4 => run_iq4!(4),
            _ => return,
        }
    }
    let _ = isa;
    for (j, &off) in offs.iter().enumerate() {
        let mut acc = [0.0f32; 16];
        for kb in 0..nk {
            K::dot_kblk_scalar(
                &x_f32[off + kb * 256..],
                &qw_tile[kb * K::U32_PER_KBLK..],
                &sc_tile[kb * K::SC_BYTES_PER_KBLK..],
                &mut acc,
            );
        }
        out[j] = acc;
    }
}

#[inline]
fn read_sc_f16(sc_bytes: &[u8], idx: usize) -> f32 {
    f16_bits_to_f32(u16::from_le_bytes([
        sc_bytes[2 * idx],
        sc_bytes[2 * idx + 1],
    ]))
}

#[inline]
fn eval_w4g32_or_w3_tile_scalar(
    fmt: MoeWeightFormat,
    x_f32: &[f32],
    offs: &[usize],
    qw_tile: &[u32],
    sc_bytes: &[u8],
    k: usize,
    out: &mut [[f32; 16]],
) {
    match fmt {
        MoeWeightFormat::W4A16G32Asym => {
            let nkg = W4A16G32AsymSpec::active_k_groups(k);
            for (j, &off) in offs.iter().enumerate() {
                let mut acc = [0.0f32; 16];
                for kg in 0..nkg {
                    let xr = &x_f32[off + kg * 32..off + (kg + 1) * 32];
                    let xsum: f32 = xr.iter().sum();
                    let qb = &qw_tile[kg * 64..(kg + 1) * 64];
                    let mut g_acc = [0.0f32; 16];
                    for p in 0..4 {
                        for lane in 0..16 {
                            let w = qb[p * 16 + lane];
                            for sub in 0..8 {
                                g_acc[lane] += ((w >> (4 * sub)) & 0x0F) as f32 * xr[p * 8 + sub];
                            }
                        }
                    }
                    for lane in 0..16 {
                        let d = read_sc_f16(sc_bytes, kg * 32 + lane);
                        let m = read_sc_f16(sc_bytes, kg * 32 + 16 + lane);
                        acc[lane] += g_acc[lane] * d + m * xsum;
                    }
                }
                out[j] = acc;
            }
        }
        MoeWeightFormat::W3A16G64 => {
            let nkg = k / 64;
            for (j, &off) in offs.iter().enumerate() {
                let mut acc = [0.0f32; 16];
                for kg in 0..nkg {
                    let xr = &x_f32[off + kg * 64..off + (kg + 1) * 64];
                    let qb = &qw_tile[kg * 96..(kg + 1) * 96];
                    for lane in 0..16 {
                        let d = read_sc_f16(sc_bytes, kg * 16 + lane);
                        let hi0 = qb[64 + lane];
                        let hi1 = qb[80 + lane];
                        let mut g_acc = 0.0f32;
                        for p in 0..4 {
                            let lo = qb[p * 16 + lane];
                            let hi = if p < 2 {
                                hi0 >> (16 * p)
                            } else {
                                hi1 >> (16 * (p - 2))
                            };
                            for l in 0..16 {
                                let q3 = (((lo >> (2 * l)) & 3) | (((hi >> l) & 1) << 2)) as i32;
                                g_acc += (q3 - 4) as f32 * xr[p * 16 + l];
                            }
                        }
                        acc[lane] += g_acc * d;
                    }
                }
                out[j] = acc;
            }
        }
        _ => unreachable!("unsupported fallback format in eval_lowbit_tile: {fmt:?}"),
    }
}

#[inline]
fn eval_lowbit_tile(
    fmt: MoeWeightFormat,
    isa: CpuIsa,
    x_f32: &[f32],
    offs: &[usize],
    (qw, sc): (&[u32], &[u8]),
    (tile, k): (usize, usize),
    out: &mut [[f32; 16]],
) {
    let qs = fmt.qweight_tile_u32_stride(k);
    let ss = fmt.scale_byte_count(16, k);
    let (qw_t, sc_t) = (
        &qw[tile * qs..(tile + 1) * qs],
        &sc[tile * ss..(tile + 1) * ss],
    );
    let nk = k / 256;
    match fmt {
        MoeWeightFormat::Iq4Xs => {
            eval_kblk256_tile::<Iq4XsTileKernel>(isa, x_f32, offs, qw_t, sc_t, nk, out);
        }
        MoeWeightFormat::Q3K => {
            eval_kblk256_tile::<Q3KTileKernel>(isa, x_f32, offs, qw_t, sc_t, nk, out);
        }
        MoeWeightFormat::Iq3Xxs => {
            eval_kblk256_tile::<Iq3XxsTileKernel>(isa, x_f32, offs, qw_t, sc_t, nk, out);
        }
        MoeWeightFormat::Iq3S => {
            eval_kblk256_tile::<Iq3STileKernel>(isa, x_f32, offs, qw_t, sc_t, nk, out);
        }
        MoeWeightFormat::Q2K => {
            eval_kblk256_tile::<Q2KTileKernel>(isa, x_f32, offs, qw_t, sc_t, nk, out);
        }
        MoeWeightFormat::Q2_0 => {
            eval_kblk256_tile::<Q2_0TileKernel>(isa, x_f32, offs, qw_t, sc_t, nk, out);
        }
        MoeWeightFormat::Iq2Xxs => {
            eval_kblk256_tile::<Iq2XxsTileKernel>(isa, x_f32, offs, qw_t, sc_t, nk, out);
        }
        MoeWeightFormat::Iq2Xs => {
            eval_kblk256_tile::<Iq2XsTileKernel>(isa, x_f32, offs, qw_t, sc_t, nk, out);
        }
        MoeWeightFormat::Iq2S => {
            eval_kblk256_tile::<Iq2STileKernel>(isa, x_f32, offs, qw_t, sc_t, nk, out);
        }
        MoeWeightFormat::W4A16G32Asym | MoeWeightFormat::W3A16G64 => {
            if let Some(sc_u16) = crate::simd_util::as_u16_slice_if_aligned(sc_t) {
                super::kernel_skeleton::eval_quant_tile_rows(
                    fmt,
                    isa,
                    x_f32,
                    offs,
                    super::kernel_skeleton::TileWeights {
                        qw: qw_t,
                        sc: sc_u16,
                    },
                    k,
                    out,
                );
            } else {
                eval_w4g32_or_w3_tile_scalar(fmt, x_f32, offs, qw_t, sc_t, k, out);
            }
        }
        MoeWeightFormat::Mxfp4G32 => {
            eval_fp4_tile_scalar::<Mxfp4TileKernel>(x_f32, offs, qw_t, sc_t, k, out);
        }
        MoeWeightFormat::Nvfp4G16 => {
            eval_fp4_tile_scalar::<Nvfp4TileKernel>(x_f32, offs, qw_t, sc_t, k, out);
        }
        MoeWeightFormat::Mxfp8G32 => {
            eval_mxfp8_tile(isa, x_f32, offs, qw_t, sc_t, k, out);
        }
        other => unreachable!("unsupported low-bit CPU cold format {other:?}"),
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f,fma")]
#[inline]
unsafe fn dot_mxfp8_tile_avx512<const CNT: usize>(
    xp: &[*const f32; CNT],
    qw_tile: *const u32,
    sc_tile: *const u8,
    num_kg: usize,
    out: &mut [[f32; 16]],
) {
    use core::arch::x86_64::{
        __m512i, _mm512_and_si512, _mm512_cvtepu8_epi32, _mm512_fmadd_ps, _mm512_i32gather_ps,
        _mm512_loadu_si512, _mm512_set1_epi32, _mm512_set1_ps, _mm512_setzero_ps,
        _mm512_srli_epi32, _mm512_storeu_ps, _mm_loadu_si128,
    };
    let w_lut = fp8_e4m3fn_lut().as_ptr();
    let s_lut = ue8m0_lut().as_ptr();
    let mask_ff = _mm512_set1_epi32(0xFF);
    let mut totals = [_mm512_setzero_ps(); CNT];
    for kg in 0..num_kg {
        let sc_idx = _mm512_cvtepu8_epi32(_mm_loadu_si128(sc_tile.add(kg * 16).cast()));
        let sf = _mm512_i32gather_ps::<4>(sc_idx, s_lut);
        let kg_qw = qw_tile.add(kg * Mxfp8G32Spec::U32_PER_TILE_GROUP);
        let k_base = kg * Mxfp8G32Spec::GROUP_SIZE;
        let mut grp = [_mm512_setzero_ps(); CNT];
        for sub in 0..Mxfp8G32Spec::SUBS_PER_GROUP {
            let mut w = _mm512_loadu_si512(kg_qw.add(sub * 16).cast::<__m512i>());
            for b in 0..4 {
                let wf = _mm512_i32gather_ps::<4>(_mm512_and_si512(w, mask_ff), w_lut);
                let x_idx = k_base + sub * 4 + b;
                for c in 0..CNT {
                    let xv = _mm512_set1_ps(*xp[c].add(x_idx));
                    grp[c] = _mm512_fmadd_ps(wf, xv, grp[c]);
                }
                w = _mm512_srli_epi32::<8>(w);
            }
        }
        for c in 0..CNT {
            totals[c] = _mm512_fmadd_ps(grp[c], sf, totals[c]);
        }
    }
    for c in 0..CNT {
        _mm512_storeu_ps(out[c].as_mut_ptr(), totals[c]);
    }
}

#[inline]
fn eval_mxfp8_tile(
    isa: CpuIsa,
    x_f32: &[f32],
    offs: &[usize],
    qw_tile: &[u32],
    sc_tile: &[u8],
    k: usize,
    out: &mut [[f32; 16]],
) {
    let num_kg = k / Mxfp8G32Spec::GROUP_SIZE;
    #[cfg(target_arch = "x86_64")]
    if matches!(isa, CpuIsa::Avx512 | CpuIsa::Avx512Bf16) {
        macro_rules! run_mxfp8 {
            ($c:literal) => {{
                // SAFETY: Caller validated `offs[j] + k <= x_f32.len()`, `qw_tile`/`sc_tile` lengths, and AVX-512F+FMA support.
                unsafe {
                    let xp: [*const f32; $c] = std::array::from_fn(|j| x_f32.as_ptr().add(offs[j]));
                    dot_mxfp8_tile_avx512::<$c>(&xp, qw_tile.as_ptr(), sc_tile.as_ptr(), num_kg, out);
                }
                return;
            }};
        }
        match offs.len() {
            1 => run_mxfp8!(1),
            2 => run_mxfp8!(2),
            3 => run_mxfp8!(3),
            4 => run_mxfp8!(4),
            _ => return,
        }
    }
    let _ = isa;
    let (w_lut, s_lut) = (fp8_e4m3fn_lut(), ue8m0_lut());
    for (j, &off) in offs.iter().enumerate() {
        let mut acc = [0.0f32; 16];
        for kg in 0..num_kg {
            let kg_qw = &qw_tile[kg * Mxfp8G32Spec::U32_PER_TILE_GROUP..];
            let kg_sc = &sc_tile[kg * 16..(kg + 1) * 16];
            let kg_x = &x_f32[off + kg * Mxfp8G32Spec::GROUP_SIZE..];
            let mut grp = [0.0f32; 16];
            for sub in 0..Mxfp8G32Spec::SUBS_PER_GROUP {
                let sw = &kg_qw[sub * 16..(sub + 1) * 16];
                let (x0, x1, x2, x3) = (
                    kg_x[sub * 4],
                    kg_x[sub * 4 + 1],
                    kg_x[sub * 4 + 2],
                    kg_x[sub * 4 + 3],
                );
                for lane in 0..16 {
                    let b = sw[lane].to_le_bytes();
                    grp[lane] += w_lut[usize::from(b[0])] * x0
                        + w_lut[usize::from(b[1])] * x1
                        + w_lut[usize::from(b[2])] * x2
                        + w_lut[usize::from(b[3])] * x3;
                }
            }
            for lane in 0..16 {
                acc[lane] += grp[lane] * s_lut[usize::from(kg_sc[lane])];
            }
        }
        out[j] = acc;
    }
}

#[inline]
fn eval_fp4_tile_scalar<K: TileDotKernel>(
    x_f32: &[f32],
    offs: &[usize],
    qw_tile: &[u32],
    sc_tile: &[u8],
    k: usize,
    out: &mut [[f32; 16]],
) {
    let nkb = k / K::K_BLK;
    for (j, &off) in offs.iter().enumerate() {
        let mut acc = [0.0f32; 16];
        for kb in 0..nkb {
            K::dot_kblk_scalar(
                &x_f32[off + kb * K::K_BLK..off + (kb + 1) * K::K_BLK],
                &qw_tile[kb * K::U32_PER_KBLK..(kb + 1) * K::U32_PER_KBLK],
                &sc_tile[kb * K::SC_BYTES_PER_KBLK..(kb + 1) * K::SC_BYTES_PER_KBLK],
                &mut acc,
            );
        }
        out[j] = acc;
    }
}

/// Evaluates grouped multi-token low-bit (or mixed-layer RCO) SwiGLU MoE experts on CPU.
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "internal zero-allocation mixed low-bit CPU cold-MoE orchestrator"
)]
pub(crate) fn eval_lowbit_moe_core(
    pool: &mut SpinPool,
    sc: &mut ScratchBuffers,
    isa: CpuIsa,
    (gu_fmt, dn_fmt): (MoeWeightFormat, MoeWeightFormat),
    x_f16: &[u16],
    (num_tokens, hidden, inter): (usize, usize, usize),
    (gate_cap, up_cap): (f32, f32),
    groups: &[LowBitExpertGroup<'_>],
    y_out_f16: &mut [u16],
) -> Result<(), CpuMoeError> {
    gu_fmt.validate_shape(2 * inter, hidden)?;
    dn_fmt.validate_shape(hidden, inter)?;
    check_fp4_io_f16(x_f16, y_out_f16, num_tokens, hidden)?;
    let total_slots = collect_fp4_active_groups(sc, groups, num_tokens, |g| {
        (
            g.token_indices,
            g.route_weights,
            g.expert.validate(gu_fmt, dn_fmt, hidden, inter),
        )
    })?;
    let tot = num_tokens * hidden;
    if total_slots == 0 {
        y_out_f16[..tot].fill(0);
        return Ok(());
    }
    let (_guard, isa, nt) = (
        InferenceActiveGuard::acquire(),
        isa.clamp_to_supported(),
        pool.num_threads(),
    );
    let (p1_tiles, p2_tiles) = (inter / 16, hidden / 16);
    run_and_reduce_fp4_tls(
        sc,
        nt,
        total_slots,
        inter,
        tot,
        |sc, mid_elems| {
            ensure_zeroed(&mut sc.x_f32, tot);
            for (dst, &bits) in sc.x_f32[..tot].iter_mut().zip(&x_f16[..tot]) {
                *dst = f16_bits_to_f32(bits);
            }
            ensure_zeroed(&mut sc.mid_f32, mid_elems);
            let x_f32: &[f32] = &sc.x_f32[..tot];
            let mid_p = SyncMutPtr::new(sc.mid_f32.as_mut_ptr());
            let tls_y = SyncMutPtr::new(sc.tls_y_tile.as_mut_ptr());
            let (active, slots) = (&sc.active_groups, &sc.group_slot_off);

            let p1_tasks = active.len() * p1_tiles;
            pool.run(|tid, n_t| {
                for task in (p1_tasks * tid) / n_t..(p1_tasks * (tid + 1)) / n_t {
                    let (ag, tile) = (task / p1_tiles, task % p1_tiles);
                    let (g, sb, mut i) = (groups[active[ag]], slots[ag], 0usize);
                    while i < g.token_indices.len() {
                        let cnt = (g.token_indices.len() - i).min(4);
                        let offs: [usize; 4] = std::array::from_fn(|j| {
                            if j < cnt {
                                g.token_indices[i + j] * hidden
                            } else {
                                0
                            }
                        });
                        let (mut r0, mut r1) = ([[0.0f32; 16]; 4], [[0.0f32; 16]; 4]);
                        eval_lowbit_tile(
                            gu_fmt,
                            isa,
                            x_f32,
                            &offs[..cnt],
                            (g.expert.gate_up_qw, g.expert.gate_up_sc),
                            (2 * tile, hidden),
                            &mut r0[..cnt],
                        );
                        eval_lowbit_tile(
                            gu_fmt,
                            isa,
                            x_f32,
                            &offs[..cnt],
                            (g.expert.gate_up_qw, g.expert.gate_up_sc),
                            (2 * tile + 1, hidden),
                            &mut r1[..cnt],
                        );
                        for j in 0..cnt {
                            let v: [f32; 16] = std::array::from_fn(|l| {
                                swiglu_softcap_f16_scalar(r0[j][l], r1[j][l], gate_cap, up_cap)
                            });
                            // SAFETY: `(sb + i + j, tile)` owns a disjoint 16-float slice.
                            unsafe {
                                std::ptr::copy_nonoverlapping(
                                    v.as_ptr(),
                                    mid_p.ptr().add((sb + i + j) * inter + tile * 16),
                                    16,
                                );
                            }
                        }
                        i += cnt;
                    }
                }
            });

            let mid_f32: &[f32] = &sc.mid_f32[..mid_elems];
            let p2_tasks = active.len() * p2_tiles;
            pool.run(|tid, n_t| {
                for task in (p2_tasks * tid) / n_t..(p2_tasks * (tid + 1)) / n_t {
                    let (ag, tile) = (task / p2_tiles, task % p2_tiles);
                    let (g, sb, mut i) = (groups[active[ag]], slots[ag], 0usize);
                    while i < g.token_indices.len() {
                        let cnt = (g.token_indices.len() - i).min(4);
                        let offs: [usize; 4] = std::array::from_fn(|j| (sb + i + j) * inter);
                        let mut rows = [[0.0f32; 16]; 4];
                        eval_lowbit_tile(
                            dn_fmt,
                            isa,
                            mid_f32,
                            &offs[..cnt],
                            (g.expert.down_qw, g.expert.down_sc),
                            (tile, inter),
                            &mut rows[..cnt],
                        );
                        // SAFETY: `tid` exclusively owns `tls_y[tid * tot..+tot]`.
                        unsafe {
                            super::kernel_skeleton::accum_tls_tile_rows(
                                tls_y,
                                (tid, tot, hidden, tile),
                                &g.token_indices[i..i + cnt],
                                &g.route_weights[i..i + cnt],
                                &rows[..cnt],
                            );
                        }
                        i += cnt;
                    }
                }
            });
        },
        |acc| convert_f32_to_f16(acc, &mut y_out_f16[..tot]),
    )
}

/// Evaluates `M=1` low-bit cold experts on CPU.
#[expect(
    clippy::too_many_arguments,
    reason = "internal M=1 low-bit CPU cold-MoE helper"
)]
pub(crate) fn eval_lowbit_moe_single(
    pool: &mut SpinPool,
    sc: &mut ScratchBuffers,
    isa: CpuIsa,
    fmts: (MoeWeightFormat, MoeWeightFormat),
    x_f16: &[u16],
    (experts, route_weights): (&[LowBitExpertView<'_>], &[f32]),
    (hidden, inter, gate_cap, up_cap): (usize, usize, f32, f32),
    y_out_f16: &mut [u16],
) -> Result<(), CpuMoeError> {
    check_route_weights_len(experts.len(), route_weights.len())?;
    let tok0 = [0usize];
    let groups: Vec<LowBitExpertGroup<'_>> = experts
        .iter()
        .enumerate()
        .map(|(i, &expert)| LowBitExpertGroup {
            expert,
            token_indices: &tok0,
            route_weights: &route_weights[i..=i],
        })
        .collect();
    eval_lowbit_moe_core(
        pool,
        sc,
        isa,
        fmts,
        x_f16,
        (1, hidden, inter),
        (gate_cap, up_cap),
        &groups,
        y_out_f16,
    )
}

/// Evaluates grouped multi-token non-gated squared-ReLU (`nemotron_h` / `NemoChonk`) experts on CPU
/// across uniform (`W4A16G32Asym`, `Mxfp4G32`, `Nvfp4G16`) and mixed `(Mxfp4G32, W4A16G32Asym)` pairs.
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "zero-allocation uniform/mixed squared-ReLU CPU cold-MoE orchestrator"
)]
pub(crate) fn eval_relu2_moe_core(
    pool: &mut SpinPool,
    sc: &mut ScratchBuffers,
    isa: CpuIsa,
    (up_fmt, dn_fmt): (MoeWeightFormat, MoeWeightFormat),
    x_f16: &[u16],
    (num_tokens, hidden, inter): (usize, usize, usize),
    clamp_scale: f32,
    groups: &[Relu2ExpertGroup<'_>],
    y_out_f16: &mut [u16],
) -> Result<(), CpuMoeError> {
    if !clamp_scale.is_finite() || clamp_scale < 0.0 {
        return Err(CpuMoeError::InvalidArgument(
            "clamp_scale must be finite and >= 0",
        ));
    }
    up_fmt.validate_shape(inter, hidden)?;
    dn_fmt.validate_shape(hidden, inter)?;
    let tot = check_fp4_io_f16(x_f16, y_out_f16, num_tokens, hidden)?;
    let total_slots = collect_fp4_active_groups(sc, groups, num_tokens, |g| {
        (
            g.token_indices,
            g.route_weights,
            g.expert.validate(up_fmt, dn_fmt, hidden, inter),
        )
    })?;
    if total_slots == 0 {
        y_out_f16[..tot].fill(0);
        return Ok(());
    }
    if up_fmt == MoeWeightFormat::Nvfp4G16 && dn_fmt == MoeWeightFormat::Nvfp4G16 {
        return eval_tiled_moe::<Nvfp4TileKernel>(
            pool,
            sc,
            isa,
            x_f16,
            (num_tokens, hidden, inter),
            Fp4Activation::ClampedRelu2 { clamp_scale },
            total_slots,
            |idx| {
                let g = &groups[idx];
                Fp4ExpertSlice {
                    p1_qw: g.expert.up_qw,
                    p1_sc: g.expert.up_sc,
                    p1_s2: g.expert.up_s2,
                    p1_up_s2: g.expert.up_s2,
                    p2_qw: g.expert.down_qw,
                    p2_sc: g.expert.down_sc,
                    p2_s2: g.expert.down_s2,
                    token_indices: g.token_indices,
                    route_weights: g.route_weights,
                }
            },
            y_out_f16,
        );
    }
    if up_fmt == MoeWeightFormat::Mxfp4G32 && dn_fmt == MoeWeightFormat::Mxfp4G32 {
        return eval_tiled_moe::<Mxfp4TileKernel>(
            pool,
            sc,
            isa,
            x_f16,
            (num_tokens, hidden, inter),
            Fp4Activation::ClampedRelu2 { clamp_scale },
            total_slots,
            |idx| {
                let g = &groups[idx];
                Fp4ExpertSlice {
                    p1_qw: g.expert.up_qw,
                    p1_sc: g.expert.up_sc,
                    p1_s2: 1.0,
                    p1_up_s2: 1.0,
                    p2_qw: g.expert.down_qw,
                    p2_sc: g.expert.down_sc,
                    p2_s2: 1.0,
                    token_indices: g.token_indices,
                    route_weights: g.route_weights,
                }
            },
            y_out_f16,
        );
    }
    let (_guard, isa, nt) = (
        InferenceActiveGuard::acquire(),
        isa.clamp_to_supported(),
        pool.num_threads(),
    );
    let (p1_tiles, p2_tiles) = (inter / 16, hidden / 16);
    run_and_reduce_fp4_tls(
        sc,
        nt,
        total_slots,
        inter,
        tot,
        |sc, mid_elems| {
            ensure_zeroed(&mut sc.x_f32, tot);
            for (dst, &bits) in sc.x_f32[..tot].iter_mut().zip(&x_f16[..tot]) {
                *dst = f16_bits_to_f32(bits);
            }
            ensure_zeroed(&mut sc.mid_f32, mid_elems);
            let x_f32: &[f32] = &sc.x_f32[..tot];
            let mid_p = SyncMutPtr::new(sc.mid_f32.as_mut_ptr());
            let tls_y = SyncMutPtr::new(sc.tls_y_tile.as_mut_ptr());
            let (active, slots) = (&sc.active_groups, &sc.group_slot_off);

            let p1_tasks = active.len() * p1_tiles;
            pool.run(|tid, n_t| {
                for task in (p1_tasks * tid) / n_t..(p1_tasks * (tid + 1)) / n_t {
                    let (ag, tile) = (task / p1_tiles, task % p1_tiles);
                    let (g, sb, mut i) = (groups[active[ag]], slots[ag], 0usize);
                    while i < g.token_indices.len() {
                        let cnt = (g.token_indices.len() - i).min(4);
                        let offs: [usize; 4] = std::array::from_fn(|j| {
                            if j < cnt {
                                g.token_indices[i + j] * hidden
                            } else {
                                0
                            }
                        });
                        let mut r0 = [[0.0f32; 16]; 4];
                        eval_lowbit_tile(
                            up_fmt,
                            isa,
                            x_f32,
                            &offs[..cnt],
                            (g.expert.up_qw, g.expert.up_sc),
                            (tile, hidden),
                            &mut r0[..cnt],
                        );
                        for (j, row) in r0.iter().enumerate().take(cnt) {
                            let v: [f32; 16] = std::array::from_fn(|l| {
                                clamped_relu2_scalar(row[l] * g.expert.up_s2, clamp_scale)
                            });
                            // SAFETY: `(sb + i + j, tile)` owns a disjoint 16-float slice.
                            unsafe {
                                std::ptr::copy_nonoverlapping(
                                    v.as_ptr(),
                                    mid_p.ptr().add((sb + i + j) * inter + tile * 16),
                                    16,
                                );
                            }
                        }
                        i += cnt;
                    }
                }
            });

            let mid_f32: &[f32] = &sc.mid_f32[..mid_elems];
            let p2_tasks = active.len() * p2_tiles;
            pool.run(|tid, n_t| {
                for task in (p2_tasks * tid) / n_t..(p2_tasks * (tid + 1)) / n_t {
                    let (ag, tile) = (task / p2_tiles, task % p2_tiles);
                    let (g, sb, mut i) = (groups[active[ag]], slots[ag], 0usize);
                    while i < g.token_indices.len() {
                        let cnt = (g.token_indices.len() - i).min(4);
                        let offs: [usize; 4] = std::array::from_fn(|j| (sb + i + j) * inter);
                        let mut rows = [[0.0f32; 16]; 4];
                        eval_lowbit_tile(
                            dn_fmt,
                            isa,
                            mid_f32,
                            &offs[..cnt],
                            (g.expert.down_qw, g.expert.down_sc),
                            (tile, inter),
                            &mut rows[..cnt],
                        );
                        let wts: [f32; 4] = std::array::from_fn(|j| {
                            if j < cnt {
                                g.route_weights[i + j] * g.expert.down_s2
                            } else {
                                0.0
                            }
                        });
                        // SAFETY: `tid` exclusively owns `tls_y[tid * tot..+tot]`.
                        unsafe {
                            super::kernel_skeleton::accum_tls_tile_rows(
                                tls_y,
                                (tid, tot, hidden, tile),
                                &g.token_indices[i..i + cnt],
                                &wts[..cnt],
                                &rows[..cnt],
                            );
                        }
                        i += cnt;
                    }
                }
            });
        },
        |acc| convert_f32_to_f16(acc, &mut y_out_f16[..tot]),
    )
}

/// Evaluates `M=1` non-gated squared-ReLU cold experts on CPU.
#[expect(
    clippy::too_many_arguments,
    reason = "internal M=1 squared-ReLU CPU cold-MoE helper"
)]
pub(crate) fn eval_relu2_moe_single(
    pool: &mut SpinPool,
    sc: &mut ScratchBuffers,
    isa: CpuIsa,
    fmts: (MoeWeightFormat, MoeWeightFormat),
    x_f16: &[u16],
    (experts, route_weights): (&[Relu2ExpertView<'_>], &[f32]),
    (hidden, inter, clamp_scale): (usize, usize, f32),
    y_out_f16: &mut [u16],
) -> Result<(), CpuMoeError> {
    check_route_weights_len(route_weights.len(), experts.len())?;
    let tok0 = [0usize];
    let groups: Vec<Relu2ExpertGroup<'_>> = experts
        .iter()
        .enumerate()
        .map(|(i, &expert)| Relu2ExpertGroup {
            expert,
            token_indices: &tok0,
            route_weights: &route_weights[i..=i],
        })
        .collect();
    eval_relu2_moe_core(
        pool,
        sc,
        isa,
        fmts,
        x_f16,
        (1, hidden, inter),
        clamp_scale,
        &groups,
        y_out_f16,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::CpuMoeEngine;
    use xedeek_core::quant::f32_to_f16_bits;
    use xedeek_core::quant::lowbit::{
        dequantize_unpack_lowbit, interleave_tiled_gate_up_u8, pack_iq2_s_block_into_tile,
        pack_iq2_xs_block_into_tile, pack_iq2_xxs_block_into_tile, pack_iq3_s_block_into_tile,
        pack_iq3_xxs_block_into_tile, pack_iq4_xs_block_into_tile, pack_lowbit_from_gguf_rows,
        pack_q2_0_block_into_tile, pack_q2_k_block_into_tile, pack_q3_k_block_into_tile,
    };

    fn make_raw(n: usize, k: usize, blk_b: usize, f16_offs: &[usize], seed: usize) -> Vec<u8> {
        let nb = n * (k / 256);
        let mut raw = vec![0u8; nb * blk_b];
        for b in 0..nb {
            let blk = &mut raw[b * blk_b..(b + 1) * blk_b];
            for (i, s) in blk.iter_mut().enumerate() {
                *s = ((b * 29 + i * 13 + seed) & 0xFF) as u8;
            }
            for &off in f16_offs {
                let d = f32_to_f16_bits(0.00025 * (1.0 + ((b + seed) % 3) as f32));
                blk[off..off + 2].copy_from_slice(&d.to_le_bytes());
            }
        }
        raw
    }

    fn assert_lowbit_cpu_parity(
        eng: &CpuMoeEngine,
        fmt: MoeWeightFormat,
        blk_b: usize,
        f16_offs: &[usize],
        pack: fn(&[u8], &mut [u32], &mut [u8], usize, usize),
        dec: fn(&[u32], &[u8], usize, &mut [f32; 256]),
    ) {
        let (h, inter) = (256usize, 256usize);
        let x_f16: Vec<u16> = (0..h)
            .map(|i| f32_to_f16_bits(((i % 15) as f32 - 7.0) * 0.0625))
            .collect();
        let x_f32: Vec<f32> = x_f16.iter().map(|&b| f16_bits_to_f32(b)).collect();
        let spec = fmt.spec();
        let strides = (spec.u32_per_tile_group, spec.scale_elems_per_tile_group);
        let args = (blk_b, strides.0, strides.1);
        let (g_qw, g_sc) = pack_lowbit_from_gguf_rows(
            &make_raw(inter, h, blk_b, f16_offs, 1),
            (inter, h),
            args,
            pack,
        )
        .unwrap();
        let (u_qw, u_sc) = pack_lowbit_from_gguf_rows(
            &make_raw(inter, h, blk_b, f16_offs, 3),
            (inter, h),
            args,
            pack,
        )
        .unwrap();
        let (d_qw, d_sc) = pack_lowbit_from_gguf_rows(
            &make_raw(h, inter, blk_b, f16_offs, 5),
            (h, inter),
            args,
            pack,
        )
        .unwrap();
        let (gu_qw, gu_sc) =
            interleave_tiled_gate_up_u8((&g_qw, &g_sc), (&u_qw, &u_sc), inter, h, strides).unwrap();
        let wg = dequantize_unpack_lowbit(&g_qw, &g_sc, (inter, h), strides, dec).unwrap();
        let wu = dequantize_unpack_lowbit(&u_qw, &u_sc, (inter, h), strides, dec).unwrap();
        let wd = dequantize_unpack_lowbit(&d_qw, &d_sc, (h, inter), strides, dec).unwrap();
        let mid: Vec<f32> = (0..inter)
            .map(|r| {
                let gv: f32 = wg[r * h..(r + 1) * h]
                    .iter()
                    .zip(&x_f32)
                    .map(|(a, b)| a * b)
                    .sum();
                let uv: f32 = wu[r * h..(r + 1) * h]
                    .iter()
                    .zip(&x_f32)
                    .map(|(a, b)| a * b)
                    .sum();
                swiglu_softcap_f16_scalar(gv, uv, 0.0, 0.0)
            })
            .collect();
        let exp: Vec<f32> = (0..h)
            .map(|r| {
                wd[r * inter..(r + 1) * inter]
                    .iter()
                    .zip(&mid)
                    .map(|(a, b)| a * b)
                    .sum::<f32>()
                    * 0.75
            })
            .collect();
        let view = LowBitExpertView {
            gate_up_qw: &gu_qw,
            gate_up_sc: &gu_sc,
            down_qw: &d_qw,
            down_sc: &d_sc,
        };
        let mut out_f16 = vec![0u16; h];
        eng.eval_lowbit_experts_f16(
            fmt,
            fmt,
            &x_f16,
            &[view],
            &[0.75],
            (h, inter, 0.0, 0.0),
            &mut out_f16,
        )
        .unwrap();
        let mut max_rel = 0.0f32;
        for (&o, &e) in out_f16.iter().zip(&exp) {
            let ov = f16_bits_to_f32(o);
            assert!(
                ov.is_finite() && e.is_finite(),
                "{fmt:?} non-finite ov={ov} exp={e}"
            );
            let rel = (ov - e).abs() / e.abs().max(1.0);
            max_rel = max_rel.max(rel);
        }
        assert!(max_rel < 2e-3, "{fmt:?} CPU cold max_rel={max_rel}");
    }

    #[test]
    fn cpu_cold_offload_lowbit_matches_exact_reference_across_all_nine_formats() {
        let eng = CpuMoeEngine::new(2);
        assert_lowbit_cpu_parity(
            &eng,
            MoeWeightFormat::Iq4Xs,
            136,
            &[0],
            pack_iq4_xs_block_into_tile,
            decode_iq4_xs_tile_blk,
        );
        assert_lowbit_cpu_parity(
            &eng,
            MoeWeightFormat::Q3K,
            110,
            &[108],
            pack_q3_k_block_into_tile,
            decode_q3_k_tile_blk,
        );
        assert_lowbit_cpu_parity(
            &eng,
            MoeWeightFormat::Iq3Xxs,
            98,
            &[0],
            pack_iq3_xxs_block_into_tile,
            decode_iq3_xxs_tile_blk,
        );
        assert_lowbit_cpu_parity(
            &eng,
            MoeWeightFormat::Iq3S,
            110,
            &[0],
            pack_iq3_s_block_into_tile,
            decode_iq3_s_tile_blk,
        );
        assert_lowbit_cpu_parity(
            &eng,
            MoeWeightFormat::Q2K,
            84,
            &[80, 82],
            pack_q2_k_block_into_tile,
            decode_q2_k_tile_blk,
        );
        assert_lowbit_cpu_parity(
            &eng,
            MoeWeightFormat::Q2_0,
            72,
            &[0, 18, 36, 54],
            pack_q2_0_block_into_tile,
            decode_q2_0_tile_blk,
        );
        assert_lowbit_cpu_parity(
            &eng,
            MoeWeightFormat::Iq2Xxs,
            66,
            &[0],
            pack_iq2_xxs_block_into_tile,
            decode_iq2_xxs_tile_blk,
        );
        assert_lowbit_cpu_parity(
            &eng,
            MoeWeightFormat::Iq2Xs,
            74,
            &[0],
            pack_iq2_xs_block_into_tile,
            decode_iq2_xs_tile_blk,
        );
        assert_lowbit_cpu_parity(
            &eng,
            MoeWeightFormat::Iq2S,
            82,
            &[0],
            pack_iq2_s_block_into_tile,
            decode_iq2_s_tile_blk,
        );
    }

    #[test]
    fn cpu_cold_offload_mxfp8_g32_matches_exact_reference_scalar_and_native() {
        use crate::types::{LowBitExpertGroup, LowBitExpertView};
        use xedeek_core::quant::mxfp8::{
            pack_mxfp8_g32_from_raw, pack_mxfp8_g32_interleaved_w13_from_raw, ref_gemm_mxfp8_g32,
        };

        let (h, inter, m) = (64usize, 32usize, 3usize);
        let mk_raw = |rows: usize, cols: usize, seed: usize| -> (Vec<u8>, Vec<u8>) {
            let w: Vec<u8> = (0..(rows * cols))
                .map(|i| {
                    let mag = (((i.wrapping_mul(37) + seed * 13 + 5) % 104) as u8) & 0x7F;
                    let sign = (((i.wrapping_mul(7) + seed) & 1) as u8) << 7;
                    sign | mag
                })
                .collect();
            let s: Vec<u8> = (0..(rows * (cols / 32)))
                .map(|i| 121u8 + ((i.wrapping_mul(11) + seed) % 6) as u8)
                .collect();
            (w, s)
        };
        let (gu_raw_w, gu_raw_s) = mk_raw(2 * inter, h, 3);
        let (dn_raw_w, dn_raw_s) = mk_raw(h, inter, 9);
        let (gu_qw, gu_sc) =
            pack_mxfp8_g32_interleaved_w13_from_raw(&gu_raw_w, &gu_raw_s, inter, h).unwrap();
        let (dn_qw, dn_sc) = pack_mxfp8_g32_from_raw(&dn_raw_w, &dn_raw_s, h, inter).unwrap();
        let x_f16: Vec<u16> = (0..(m * h))
            .map(|i| f32_to_f16_bits((((i * 19 + 5) % 23) as f32 - 11.0) * 0.04))
            .collect();
        let (gate_cap, up_cap, rw) = (4.0f32, 25.0f32, 0.75f32);

        // Exact FP64-accumulated reference via xedeek-core `ref_gemm_mxfp8_g32`.
        let gu_out = ref_gemm_mxfp8_g32(&x_f16, &gu_qw, &gu_sc, m, 2 * inter, h).unwrap();
        let mid_f16: Vec<u16> = (0..m)
            .flat_map(|t| {
                let row = &gu_out[t * 2 * inter..(t + 1) * 2 * inter];
                (0..(inter / 16)).flat_map(move |tile| {
                    (0..16).map(move |r| {
                        let g = (row[tile * 32 + r] / gate_cap).tanh() * gate_cap;
                        let u = (row[tile * 32 + 16 + r] / up_cap).tanh() * up_cap;
                        f32_to_f16_bits((g / (1.0 + (-g).exp())) * u)
                    })
                })
            })
            .collect();
        let ref_dn: Vec<f32> = ref_gemm_mxfp8_g32(&mid_f16, &dn_qw, &dn_sc, m, h, inter)
            .unwrap()
            .into_iter()
            .map(|v| v * rw)
            .collect();

        let view = LowBitExpertView {
            gate_up_qw: &gu_qw,
            gate_up_sc: &gu_sc,
            down_qw: &dn_qw,
            down_sc: &dn_sc,
        };
        let tids = [0usize, 1, 2];
        let wts = [rw, rw, rw];
        let grp = LowBitExpertGroup {
            expert: view,
            token_indices: &tids,
            route_weights: &wts,
        };

        let check_engine = |eng: &CpuMoeEngine, tag: &str| {
            let mut y_m1 = vec![0u16; h];
            eng.eval_lowbit_experts_f16(
                MoeWeightFormat::Mxfp8G32,
                MoeWeightFormat::Mxfp8G32,
                &x_f16[..h],
                &[view],
                &[rw],
                (h, inter, gate_cap, up_cap),
                &mut y_m1,
            )
            .unwrap();
            let err_m1 = y_m1
                .iter()
                .zip(&ref_dn[..h])
                .map(|(&g, &r)| (f16_bits_to_f32(g) - r).abs())
                .fold(0.0f32, f32::max);
            assert!(err_m1 < 2e-2, "{tag} M=1 max_err={err_m1}");

            let mut y_grp = vec![0u16; m * h];
            eng.eval_lowbit_experts_grouped_f16(
                MoeWeightFormat::Mxfp8G32,
                MoeWeightFormat::Mxfp8G32,
                &x_f16,
                m,
                &[grp],
                (h, inter),
                (gate_cap, up_cap),
                &mut y_grp,
            )
            .unwrap();
            let err_grp = y_grp
                .iter()
                .zip(&ref_dn)
                .map(|(&g, &r)| (f16_bits_to_f32(g) - r).abs())
                .fold(0.0f32, f32::max);
            assert!(err_grp < 2e-2, "{tag} grouped max_err={err_grp}");
            assert_eq!(&y_grp[..h], &y_m1[..]);
        };

        check_engine(&CpuMoeEngine::with_isa(1, CpuIsa::Scalar), "scalar");
        check_engine(&CpuMoeEngine::new(2), "native");
    }
}
