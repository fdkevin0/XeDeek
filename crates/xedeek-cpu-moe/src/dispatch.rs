//! Weight-format dispatchers for gate/up and down CPU MoE kernels.

use crate::kernel_skeleton::{
    eval_dn_batch, eval_dn_m1, eval_gu_batch_slices, eval_gu_m1, TileRange, TileWeights,
};
use crate::types::{CpuMoeIsa, MoeWeightFormat};
use crate::w3a16_avx512::W3A16Kernel;
use crate::w4a16_avx512::W4A16Kernel;

macro_rules! by_fmt {
    ($fmt:expr, $f:ident, $($arg:expr),+) => {
        match $fmt {
            MoeWeightFormat::W3A16G64 => $f::<W3A16Kernel>($($arg),+),
            MoeWeightFormat::W4A16G128 => $f::<W4A16Kernel>($($arg),+),
        }
    };
}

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
    let (w, r) = (
        TileWeights { qw, sc },
        TileRange {
            begin: tb,
            end: te,
            k: hidden,
        },
    );
    by_fmt!(fmt, eval_gu_m1, isa, x, xb, w, mid, r);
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
    let (w, r) = (
        TileWeights { qw, sc },
        TileRange {
            begin: tb,
            end: te,
            k: hidden,
        },
    );
    by_fmt!(fmt, eval_gu_batch_slices, isa, x, xb, w, mid_slices, r);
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
    let (w, r) = (
        TileWeights { qw, sc },
        TileRange {
            begin: tb,
            end: te,
            k: inter,
        },
    );
    by_fmt!(fmt, eval_dn_m1, isa, m, mb, w, y, rw, acc, r);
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
    let (w, r) = (
        TileWeights { qw, sc },
        TileRange {
            begin: tb,
            end: te,
            k: inter,
        },
    );
    by_fmt!(fmt, eval_dn_batch, isa, m, mb, toks, rws, w, y, h, r);
}
