//! Shared scratch buffers, synchronization primitives, and argument validation for `xedeek-cpu-moe`.

use std::sync::atomic::AtomicUsize;

use crate::error::CpuMoeError;
use crate::types::MoeWeightFormat;

/// Cache-line-padded atomic counter used to pipeline Pass 1 -> Pass 2 readiness per expert
/// inside a single `SpinPool::run` without false sharing.
#[repr(align(64))]
pub(crate) struct PaddedAtomicUsize(pub(crate) AtomicUsize);

#[derive(Clone, Copy)]
pub(crate) struct SyncMutPtr<T>(*mut T);

impl<T> SyncMutPtr<T> {
    #[inline]
    pub(crate) fn new(ptr: *mut T) -> Self {
        Self(ptr)
    }

    #[inline]
    pub(crate) fn ptr(self) -> *mut T {
        self.0
    }
}

// SAFETY: Callers uphold strictly disjoint per-task / per-thread index ranges.
unsafe impl<T> Send for SyncMutPtr<T> {}
// SAFETY: Callers uphold strictly disjoint per-task / per-thread index ranges.
unsafe impl<T> Sync for SyncMutPtr<T> {}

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
    pub(crate) x_bias: Vec<f32>,
    pub(crate) mid_f32: Vec<f32>,
    pub(crate) mid_bias: Vec<f32>,
    pub(crate) y_f32: Vec<f32>,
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

/// Typed output buffer for CPU MoE evaluation (`FP32` or `FP16`).
pub(crate) enum OutBuf<'a> {
    F32(&'a mut [f32]),
    F16(&'a mut [u16]),
}

impl OutBuf<'_> {
    pub(crate) fn check_len(&self, expected: usize) -> Result<(), CpuMoeError> {
        let (what, actual) = match self {
            Self::F32(s) => ("y_out_f32", s.len()),
            Self::F16(s) => ("y_out_f16", s.len()),
        };
        if actual < expected {
            return Err(CpuMoeError::BufferLengthMismatch {
                what,
                expected,
                actual,
            });
        }
        Ok(())
    }

    pub(crate) fn fill_zero(&mut self, len: usize) {
        match self {
            Self::F32(s) => s[..len].fill(0.0),
            Self::F16(s) => s[..len].fill(0),
        }
    }
}

pub(crate) fn ensure_zeroed(buf: &mut Vec<f32>, len: usize) {
    if buf.len() < len {
        buf.resize(len, 0.0);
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
