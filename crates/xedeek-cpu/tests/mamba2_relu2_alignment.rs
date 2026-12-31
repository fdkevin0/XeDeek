//! Tier-1 alignment & numerical parity tests for `nemotron_h` single-projection `ReLU^2` MoE
//! experts at `hidden = 2688` (`% 64 == 0, % 128 == 0`) and `inter = 1856` (`29 * 64`, `% 64 == 0`,
//! NOT `% 128 == 0`!) across `W4A16G32Asym`, `Mxfp4G32`, `Nvfp4G16`, and mixed `(Mxfp4G32, W4A16G32Asym)`.

use xedeek_core::quant::mxfp4::{dequantize_unpack_mxfp4_g32, Mxfp4G32Spec};
use xedeek_core::quant::nvfp4::{dequantize_unpack_nvfp4_g16, quantize_pack_nvfp4_g16};
use xedeek_core::quant::w4a16_g32_asym::{
    dequantize_unpack_w4a16_g32_asym, quantize_pack_w4a16_g32_asym,
};
use xedeek_core::quant::{f16_bits_to_f32, f32_to_f16_bits};
use xedeek_cpu::{CpuMoeEngine, MoeWeightFormat, Relu2ExpertGroup, Relu2ExpertView};

const HIDDEN: usize = 2688;
const INTER: usize = 1856;

fn synth_weights(rows: usize, cols: usize, seed: usize) -> Vec<f32> {
    (0..rows * cols)
        .map(|i| {
            let v = ((i.wrapping_mul(37).wrapping_add(seed * 131)) % 29) as f32 - 14.0;
            v * 0.004
        })
        .collect()
}

fn pack_mxfp4_matrix(rows: usize, cols: usize, seed: usize) -> (Vec<u32>, Vec<u8>) {
    let kb = cols / Mxfp4G32Spec::K_BLOCK;
    let mut qw = vec![0u32; Mxfp4G32Spec::qweight_u32_count(rows, cols)];
    let mut sc = vec![0u8; Mxfp4G32Spec::scale_u8_count(rows, cols)];
    for (i, w) in qw.iter_mut().enumerate() {
        let nib = ((i.wrapping_mul(13).wrapping_add(seed)) % 15) as u32;
        *w = nib
            | (((nib + 1) & 0xF) << 4)
            | (((nib + 2) & 0xF) << 8)
            | (((nib + 3) & 0xF) << 12)
            | (((nib + 4) & 0xF) << 16)
            | (((nib + 5) & 0xF) << 20)
            | (((nib + 6) & 0xF) << 24)
            | (((nib + 7) & 0xF) << 28);
    }
    for r in 0..rows {
        for b in 0..kb {
            for g in 0..Mxfp4G32Spec::GROUPS_PER_KBLOCK {
                let e = (119 + ((r + b + g + seed) % 3)) as u8;
                sc[Mxfp4G32Spec::scale_index(r, b, g, kb)] = e;
            }
        }
    }
    (qw, sc)
}

fn eval_ref_relu2(
    x_f16: &[u16],
    up_w: &[f32],
    dn_w: &[f32],
    route_wt: f32,
    hidden: usize,
    inter: usize,
) -> Vec<f32> {
    let x: Vec<f32> = x_f16.iter().map(|&b| f16_bits_to_f32(b)).collect();
    let mut mid = vec![0.0f32; inter];
    for r in 0..inter {
        let row = &up_w[r * hidden..(r + 1) * hidden];
        let mut acc = 0.0f32;
        for c in 0..hidden {
            acc += row[c] * x[c];
        }
        let v = acc.max(0.0);
        mid[r] = v * v;
    }
    let mut out = vec![0.0f32; hidden];
    for r in 0..hidden {
        let row = &dn_w[r * inter..(r + 1) * inter];
        let mut acc = 0.0f32;
        for c in 0..inter {
            acc += row[c] * mid[c];
        }
        out[r] = acc * route_wt;
    }
    out
}

fn assert_close_f16(got_u16: &[u16], want: &[f32], tol: f32, label: &str) {
    assert_eq!(got_u16.len(), want.len(), "{label}: len mismatch");
    let mut max_err = 0.0f32;
    for (i, (&g_bits, &w)) in got_u16.iter().zip(want.iter()).enumerate() {
        let g = f16_bits_to_f32(g_bits);
        assert!(g.is_finite(), "{label}[{i}] non-finite: {g}");
        let err = (g - w).abs();
        if err > max_err {
            max_err = err;
        }
    }
    assert!(max_err <= tol, "{label}: max_abs_err={max_err} > tol={tol}");
}

struct PackedMatrix {
    qw: Vec<u32>,
    sc: Vec<u8>,
    s2: f32,
    deq: Vec<f32>,
}

fn build_packed(fmt: MoeWeightFormat, rows: usize, cols: usize, seed: usize) -> PackedMatrix {
    match fmt {
        MoeWeightFormat::W4A16G32Asym => {
            let src = synth_weights(rows, cols, seed);
            let (qw, sc_u16) = quantize_pack_w4a16_g32_asym(&src, rows, cols).unwrap();
            let deq = dequantize_unpack_w4a16_g32_asym(&qw, &sc_u16, rows, cols).unwrap();
            let sc: Vec<u8> = sc_u16.iter().flat_map(|v| v.to_le_bytes()).collect();
            PackedMatrix {
                qw,
                sc,
                s2: 1.0,
                deq,
            }
        }
        MoeWeightFormat::Mxfp4G32 => {
            let (qw, sc) = pack_mxfp4_matrix(rows, cols, seed);
            let deq = dequantize_unpack_mxfp4_g32(&qw, &sc, rows, cols).unwrap();
            PackedMatrix {
                qw,
                sc,
                s2: 1.0,
                deq,
            }
        }
        MoeWeightFormat::Nvfp4G16 => {
            let src = synth_weights(rows, cols, seed);
            let (qw, sc, s2) = quantize_pack_nvfp4_g16(&src, rows, cols).unwrap();
            let deq = dequantize_unpack_nvfp4_g16(&qw, &sc, s2, rows, cols).unwrap();
            PackedMatrix { qw, sc, s2, deq }
        }
        other => panic!("unexpected format {other:?}"),
    }
}

fn verify_format_pair(up_fmt: MoeWeightFormat, dn_fmt: MoeWeightFormat, label: &str) {
    let cpu = CpuMoeEngine::new(2);
    let up = build_packed(up_fmt, INTER, HIDDEN, 1);
    let dn = build_packed(dn_fmt, HIDDEN, INTER, 2);
    let view = Relu2ExpertView {
        up_qw: &up.qw,
        up_sc: &up.sc,
        up_s2: up.s2,
        down_qw: &dn.qw,
        down_sc: &dn.sc,
        down_s2: dn.s2,
    };

    // M = 1 decode parity at hidden=2688, inter=1856 (29 * 64, NOT % 128 == 0!)
    let x1: Vec<u16> = (0..HIDDEN)
        .map(|i| f32_to_f16_bits(((i % 19) as f32 - 9.0) * 0.03))
        .collect();
    let wt = 0.75f32;
    let mut y1 = vec![0u16; HIDDEN];
    cpu.eval_relu2_experts_f16(
        up_fmt,
        dn_fmt,
        &x1,
        &[view],
        &[wt],
        (HIDDEN, INTER, 0.0),
        &mut y1,
    )
    .unwrap();
    let want1 = eval_ref_relu2(&x1, &up.deq, &dn.deq, wt, HIDDEN, INTER);
    assert_close_f16(&y1, &want1, 2e-2, &format!("{label}_m1"));

    // M = 10 (> 8) grouped prefill parity exercising Projection::Prefill + multi-chunk SIMD
    let m = 10usize;
    let x10: Vec<u16> = (0..m * HIDDEN)
        .map(|i| f32_to_f16_bits((((i * 7) % 23) as f32 - 11.0) * 0.025))
        .collect();
    let toks: Vec<usize> = (0..m).collect();
    let wts: Vec<f32> = (0..m).map(|t| 0.35 + 0.07 * (t as f32)).collect();
    let mut y10 = vec![0u16; m * HIDDEN];
    let group = Relu2ExpertGroup {
        expert: view,
        token_indices: &toks,
        route_weights: &wts,
    };
    cpu.eval_relu2_experts_grouped_f16(
        up_fmt,
        dn_fmt,
        &x10,
        m,
        &[group],
        (HIDDEN, INTER, 0.0),
        &mut y10,
    )
    .unwrap();
    let mut want10 = Vec::with_capacity(m * HIDDEN);
    for t in 0..m {
        want10.extend(eval_ref_relu2(
            &x10[t * HIDDEN..(t + 1) * HIDDEN],
            &up.deq,
            &dn.deq,
            wts[t],
            HIDDEN,
            INTER,
        ));
    }
    assert_close_f16(&y10, &want10, 2e-2, &format!("{label}_m10"));
}

#[test]
fn nemotron_h_k1856_relu2_moe_parity_across_w4g32_mxfp4_nvfp4_and_mixed() {
    verify_format_pair(
        MoeWeightFormat::W4A16G32Asym,
        MoeWeightFormat::W4A16G32Asym,
        "w4g32_k1856",
    );
    verify_format_pair(
        MoeWeightFormat::Mxfp4G32,
        MoeWeightFormat::Mxfp4G32,
        "mxfp4_k1856",
    );
    verify_format_pair(
        MoeWeightFormat::Nvfp4G16,
        MoeWeightFormat::Nvfp4G16,
        "nvfp4_k1856",
    );
    verify_format_pair(
        MoeWeightFormat::Mxfp4G32,
        MoeWeightFormat::W4A16G32Asym,
        "mixed_mxfp4_w4g32_k1856",
    );
}
