//! Weight-format dispatchers for gate/up and down CPU MoE kernels.
//!
//! ISA selection (`Avx512` / `Avx2` / `Scalar`) lives once inside the format
//! modules (`w3a16_avx512` and `w4a16_avx512`) so both `dispatch` and
//! `doctor_probe` share a single authoritative dispatch path.

use crate::types::{CpuMoeIsa, MoeWeightFormat};

pub(crate) fn run_gu(
    isa: CpuMoeIsa,
    fmt: MoeWeightFormat,
    x: &[f32],
    xb: &[f32],
    qw: &[u32],
    sc: &[u16],
    mid: &mut [f32],
    tb: usize,
    te: usize,
    hidden: usize,
) {
    match fmt {
        MoeWeightFormat::W3A16G64 => {
            crate::w3a16_avx512::moe_gate_up_swiglu_w3a16(isa, x, xb, qw, sc, mid, tb, te, hidden);
        }
        MoeWeightFormat::W4A16G128 => {
            crate::w4a16_avx512::moe_gate_up_swiglu_w4a16(isa, x, xb, qw, sc, mid, tb, te, hidden);
        }
    }
}

pub(crate) fn run_gu_batch_slices(
    isa: CpuMoeIsa,
    fmt: MoeWeightFormat,
    x: &[&[f32]],
    xb: &[&[f32]],
    qw: &[u32],
    sc: &[u16],
    mid_slices: &mut [&mut [f32]],
    tb: usize,
    te: usize,
    hidden: usize,
) {
    match fmt {
        MoeWeightFormat::W3A16G64 => {
            crate::w3a16_avx512::moe_gate_up_swiglu_batch_w3a16_slices(
                isa, x, xb, qw, sc, mid_slices, tb, te, hidden,
            );
        }
        MoeWeightFormat::W4A16G128 => {
            crate::w4a16_avx512::moe_gate_up_swiglu_batch_w4a16_slices(
                isa, x, xb, qw, sc, mid_slices, tb, te, hidden,
            );
        }
    }
}

pub(crate) fn run_dn(
    isa: CpuMoeIsa,
    fmt: MoeWeightFormat,
    m: &[f32],
    mb: &[f32],
    qw: &[u32],
    sc: &[u16],
    y: &mut [f32],
    rw: f32,
    acc: bool,
    tb: usize,
    te: usize,
    inter: usize,
) {
    match fmt {
        MoeWeightFormat::W3A16G64 => {
            crate::w3a16_avx512::moe_down_w3a16(isa, m, mb, qw, sc, y, rw, acc, tb, te, inter);
        }
        MoeWeightFormat::W4A16G128 => {
            crate::w4a16_avx512::moe_down_w4a16(isa, m, mb, qw, sc, y, rw, acc, tb, te, inter);
        }
    }
}

pub(crate) fn run_dn_batch(
    isa: CpuMoeIsa,
    fmt: MoeWeightFormat,
    m: &[&[f32]],
    mb: &[&[f32]],
    toks: &[usize],
    rws: &[f32],
    qw: &[u32],
    sc: &[u16],
    y: &mut [f32],
    h: usize,
    tb: usize,
    te: usize,
    inter: usize,
) {
    match fmt {
        MoeWeightFormat::W3A16G64 => {
            crate::w3a16_avx512::moe_down_batch_w3a16(
                isa, m, mb, toks, rws, qw, sc, y, h, tb, te, inter,
            );
        }
        MoeWeightFormat::W4A16G128 => {
            crate::w4a16_avx512::moe_down_batch_w4a16(
                isa, m, mb, toks, rws, qw, sc, y, h, tb, te, inter,
            );
        }
    }
}
