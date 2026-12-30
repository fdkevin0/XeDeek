//! Shared scratch buffers, synchronization primitives, and argument validation for `xedeek-cpu`.

use std::sync::atomic::AtomicUsize;

use crate::error::CpuMoeError;
use crate::types::MoeWeightFormat;

/// Cache-line-padded atomic counter used to pipeline Pass 1 -> Pass 2 readiness per expert
/// inside a single `SpinPool::run` without false sharing.
#[repr(align(64))]
pub(crate) struct PaddedAtomicUsize(pub(crate) AtomicUsize);

#[derive(Clone, Copy, Default)]
pub(crate) struct GuTask {
    pub(crate) ag: usize,
    pub(crate) base: usize,
    pub(crate) bn: usize,
    pub(crate) tile_b: usize,
    pub(crate) tile_n: usize,
    pub(crate) mg: usize,
}

#[derive(Default)]
pub(crate) struct ScratchBuffers {
    pub(crate) x_f32: Vec<f32>,
    /// Packed BF16 activation pairs (`u32` = `[lo_bf16, hi_bf16]`) for `AVX512-BF16` kernels.
    pub(crate) x_bf16_pairs: Vec<u32>,
    /// Per-group precomputed activation sum (`-8 * sum(x_g128)` for `W4A16G128`,
    /// `-4 * sum(x_g64)` for `W3A16G64`, `+1.0 * sum(x_g32)` `x_sum` for `W4A16G32Asym`).
    pub(crate) x_bias: Vec<f32>,
    pub(crate) mid_f32: Vec<f32>,
    /// Packed BF16 intermediate pairs for `AVX512-BF16` Phase 2 (`w2` / `down_proj`).
    pub(crate) mid_bf16_pairs: Vec<u32>,
    /// Per-group precomputed intermediate activation sum (`+1.0 * sum(mid_g32)` for `W4A16G32Asym`).
    pub(crate) mid_bias: Vec<f32>,
    pub(crate) tls_y_tile: Vec<f32>,
    pub(crate) active_groups: Vec<usize>,
    pub(crate) group_slot_off: Vec<usize>,
    pub(crate) gu_tasks: Vec<GuTask>,
    pub(crate) gu_lpt_tasks: Vec<GuTask>,
    pub(crate) gu_lpt_offsets: Vec<usize>,
    pub(crate) gu_lpt_loads: Vec<usize>,
    pub(crate) gu_lpt_owners: Vec<usize>,
    pub(crate) expert_rem: Vec<PaddedAtomicUsize>,
}

pub(crate) fn check_y_out_f16(y_out_f16: &[u16], expected: usize) -> Result<(), CpuMoeError> {
    if y_out_f16.len() < expected {
        return Err(CpuMoeError::BufferLengthMismatch {
            what: "y_out_f16",
            expected,
            actual: y_out_f16.len(),
        });
    }
    Ok(())
}

pub(crate) fn check_route_weights_len(actual: usize, expected: usize) -> Result<(), CpuMoeError> {
    if actual < expected {
        return Err(CpuMoeError::BufferLengthMismatch {
            what: "route_weights",
            expected,
            actual,
        });
    }
    Ok(())
}

/// Validates FP16 input/output slice lengths for `num_tokens * hidden` and returns `total_elems`.
pub(crate) fn check_fp4_io_f16(
    x_f16: &[u16],
    y_out_f16: &[u16],
    num_tokens: usize,
    hidden: usize,
) -> Result<usize, CpuMoeError> {
    let total = num_tokens
        .checked_mul(hidden)
        .ok_or(CpuMoeError::InvalidArgument("num_tokens * hidden overflow"))?;
    check_y_out_f16(y_out_f16, total)?;
    if x_f16.len() < total {
        return Err(CpuMoeError::BufferLengthMismatch {
            what: "x_f16",
            expected: total,
            actual: x_f16.len(),
        });
    }
    Ok(total)
}

/// Collects non-empty FP4 expert groups into `sc.active_groups` / `sc.group_slot_off`,
/// validating token indices, route weights, and per-expert backing slices.
pub(crate) fn collect_fp4_active_groups<G>(
    sc: &mut ScratchBuffers,
    groups: &[G],
    num_tokens: usize,
    mut inspect: impl FnMut(&G) -> (&[usize], &[f32], Result<(), CpuMoeError>),
) -> Result<usize, CpuMoeError> {
    sc.active_groups.clear();
    sc.group_slot_off.clear();
    let mut total_slots = 0usize;
    for (idx, g) in groups.iter().enumerate() {
        let (toks, wts, valid) = inspect(g);
        if toks.is_empty() {
            continue;
        }
        check_route_weights_len(wts.len(), toks.len())?;
        if toks.iter().any(|&tok| tok >= num_tokens) {
            return Err(CpuMoeError::InvalidArgument("token index out of bounds"));
        }
        valid?;
        sc.active_groups.push(idx);
        sc.group_slot_off.push(total_slots);
        total_slots = total_slots
            .checked_add(toks.len())
            .ok_or(CpuMoeError::InvalidArgument("total_slots overflow"))?;
    }
    Ok(total_slots)
}

/// Prepares `tls_y_tile` for `nt` worker threads, runs `exec`, and deterministically reduces
/// across threads into slot 0, invoking `finish(acc)` with the reduced `f32` slice.
pub(crate) fn run_and_reduce_fp4_tls(
    sc: &mut ScratchBuffers,
    nt: usize,
    total_slots: usize,
    inter: usize,
    total_elems: usize,
    exec: impl FnOnce(&mut ScratchBuffers, usize),
    finish: impl FnOnce(&[f32]),
) -> Result<(), CpuMoeError> {
    let mid_elems = total_slots
        .checked_mul(inter)
        .ok_or(CpuMoeError::InvalidArgument("mid_f32 size overflow"))?;
    let tls_elems = nt
        .checked_mul(total_elems)
        .ok_or(CpuMoeError::InvalidArgument("tls_y_tile size overflow"))?;
    ensure_zeroed(&mut sc.tls_y_tile, tls_elems);
    sc.tls_y_tile[..tls_elems].fill(0.0);
    exec(sc, mid_elems);

    let tls = &mut sc.tls_y_tile[..tls_elems];
    let (acc, rest) = tls.split_at_mut(total_elems);
    for t in 1..nt {
        let src = &rest[(t - 1) * total_elems..t * total_elems];
        for (dst, &v) in acc.iter_mut().zip(src.iter()) {
            *dst += v;
        }
    }
    finish(acc);
    Ok(())
}

pub(crate) fn ensure_zeroed<T: Copy + Default>(buf: &mut Vec<T>, len: usize) {
    if buf.len() < len {
        buf.resize(len, T::default());
    }
}

pub(crate) fn ensure_expert_rem(buf: &mut Vec<PaddedAtomicUsize>, len: usize) {
    if buf.len() < len {
        buf.resize_with(len, || PaddedAtomicUsize(AtomicUsize::new(0)));
    }
}

pub(crate) fn validate_common(
    gu_fmt: MoeWeightFormat,
    dn_fmt: MoeWeightFormat,
    x_f16: &[u16],
    num_tokens: usize,
    hidden: usize,
    inter: usize,
) -> Result<(), CpuMoeError> {
    if matches!(
        gu_fmt,
        MoeWeightFormat::Mxfp4G32 | MoeWeightFormat::Nvfp4G16
    ) || matches!(
        dn_fmt,
        MoeWeightFormat::Mxfp4G32 | MoeWeightFormat::Nvfp4G16
    ) {
        return Err(CpuMoeError::InvalidArgument(
            "use eval_mxfp4_relu2_* / eval_nvfp4_* entrypoints for FP4 experts",
        ));
    }
    let two_inter = inter
        .checked_mul(2)
        .ok_or(CpuMoeError::InvalidArgument("2 * inter overflow"))?;
    let expected_x = num_tokens
        .checked_mul(hidden)
        .ok_or(CpuMoeError::InvalidArgument("num_tokens * hidden overflow"))?;
    gu_fmt.validate_shape(two_inter, hidden)?;
    dn_fmt.validate_shape(hidden, inter)?;
    if x_f16.len() < expected_x {
        return Err(CpuMoeError::BufferLengthMismatch {
            what: "x_f16",
            expected: expected_x,
            actual: x_f16.len(),
        });
    }
    Ok(())
}
