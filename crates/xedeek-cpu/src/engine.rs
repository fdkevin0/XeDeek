//! Persistent Zen 4 AVX-512 cold-expert execution engine (`M=1`, `M=1..8`, prefill).

use std::sync::{Mutex, PoisonError};

use crate::dense::{
    eval_dense_gate_up_swiglu_f16_core, eval_dense_gate_up_swiglu_f32_core,
    eval_dense_linear_f16_core, eval_dense_linear_f32_core, Borrowed, QuantGateUp, QuantMatrix,
};
use crate::error::CpuMoeError;
use crate::grouped::{eval_grouped_core, GroupList, GroupedEvalReq};
use crate::kv_flash::{
    eval_cold_kv_flash_decode_core, ColdKvFlashResult, KvPageSelection, PagedKvPagesView,
};
use crate::lowbit_gguf::{
    eval_lowbit_moe_core, eval_lowbit_moe_single, eval_relu2_moe_core, eval_relu2_moe_single,
};
use crate::mxfp4_relu2::{eval_mxfp4_relu2_core, eval_mxfp4_relu2_single, Mxfp4EvalReq};
use crate::nvfp4_avx512::{eval_nvfp4_core, eval_nvfp4_single, Nvfp4EvalReq};
use crate::scratch::{check_y_out_f16, ScratchBuffers};
use crate::sgemm_avx512::{sgemm_nt_packed_isa, PackedSgemmWeights, SgemmAccum, SgemmEpilogue};
use crate::types::{
    resolve_cpu_moe_isa_for, CpuExpertBatchGroup, CpuExpertPrefillGroup, CpuExpertView, CpuIsa,
    LowBitExpertGroup, LowBitExpertView, MoeWeightFormat, Mxfp4Relu2ExpertView, Mxfp4Relu2Group,
    Nvfp4ExpertGroup, Nvfp4ExpertView, Relu2ExpertGroup, Relu2ExpertView,
};
use xedeek_sys::{pin_current_thread, InferenceActiveGuard, SpinPool, SyncMutPtr};

struct EngineState {
    pool: SpinPool,
    scratch: ScratchBuffers,
}

/// Persistent low-latency CPU cold-expert execution engine backed by a physical-first `SpinPool`.
pub struct CpuMoeEngine {
    state: Mutex<EngineState>,
    num_threads: usize,
    cpu0: Option<usize>,
    isa_override: Option<CpuIsa>,
}

impl std::fmt::Debug for CpuMoeEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CpuMoeEngine")
            .field("num_threads", &self.num_threads)
            .field("cpu0", &self.cpu0)
            .field("active_isa", &self.active_isa())
            .finish_non_exhaustive()
    }
}

impl CpuMoeEngine {
    /// Creates an engine with `num_threads` threads (`0` = detected physical cores).
    ///
    /// # Panics
    ///
    /// Panics if the OS refuses to spawn a worker thread. Prefer [`Self::try_new`]
    /// when thread creation errors should be handled fallibly.
    #[must_use]
    pub fn new(num_threads: usize) -> Self {
        Self::try_new(num_threads).expect("failed to initialize CpuMoeEngine")
    }

    /// Fallible constructor creating an engine with `num_threads` threads (`0` = detected physical cores).
    pub fn try_new(num_threads: usize) -> Result<Self, CpuMoeError> {
        Self::try_new_inner(num_threads, None)
    }

    /// Creates an engine pinned to an explicit SIMD ISA backend (useful for deterministic parity tests).
    ///
    /// Unsupported ISAs are safely clamped to the highest ISA supported by the host CPU.
    ///
    /// # Panics
    ///
    /// Panics if the OS refuses to spawn a worker thread. Prefer [`Self::try_with_isa`].
    #[must_use]
    pub fn with_isa(num_threads: usize, isa: CpuIsa) -> Self {
        Self::try_with_isa(num_threads, isa).expect("failed to initialize CpuMoeEngine")
    }

    /// Fallible constructor creating an engine pinned to an explicit SIMD ISA backend.
    ///
    /// Unsupported ISAs are safely clamped to the highest ISA supported by the host CPU.
    pub fn try_with_isa(num_threads: usize, isa: CpuIsa) -> Result<Self, CpuMoeError> {
        Self::try_new_inner(num_threads, Some(isa.clamp_to_supported()))
    }

    fn try_new_inner(
        num_threads: usize,
        isa_override: Option<CpuIsa>,
    ) -> Result<Self, CpuMoeError> {
        let pool = SpinPool::try_new(num_threads)?;
        let actual_threads = pool.num_threads();
        let cpu0 = pool.primary_cpu();
        Ok(Self {
            state: Mutex::new(EngineState {
                pool,
                scratch: ScratchBuffers::default(),
            }),
            num_threads: actual_threads,
            cpu0,
            isa_override,
        })
    }

    /// Number of worker threads (including coordinator thread `0`).
    #[must_use]
    pub fn num_threads(&self) -> usize {
        self.num_threads
    }

    /// Pins the calling coordinator thread (`tid = 0`) to `SpinPool`'s designated primary core.
    pub fn pin_caller_thread(&self) {
        if let Some(cpu0) = self.cpu0 {
            pin_current_thread(cpu0);
        }
    }

    /// Currently resolved SIMD ISA backend.
    #[must_use]
    pub fn active_isa(&self) -> CpuIsa {
        self.isa_override.unwrap_or_else(CpuIsa::resolve_from_env)
    }

    /// Resolved SIMD ISA backend for a specific weight format (`W4A16_G128` vs `W3A16_G64`).
    #[must_use]
    pub fn active_isa_for(&self, fmt: MoeWeightFormat) -> CpuIsa {
        self.isa_override
            .unwrap_or_else(|| resolve_cpu_moe_isa_for(fmt))
    }

    /// Evaluates `M=1` cold experts and converts output to IEEE-754 FP16 bits.
    #[expect(
        clippy::too_many_arguments,
        reason = "public zero-allocation slice ABI for M=1 cold experts"
    )]
    pub fn eval_cold_experts_f16(
        &self,
        gu_fmt: MoeWeightFormat,
        dn_fmt: MoeWeightFormat,
        x_f16: &[u16],
        experts: &[CpuExpertView<'_>],
        route_weights: &[f32],
        hidden: usize,
        inter: usize,
        y_out_f16: &mut [u16],
    ) -> Result<(), CpuMoeError> {
        self.eval_grouped_checked(
            GroupedEvalReq {
                gu_fmt,
                dn_fmt,
                x_f16,
                num_tokens: 1,
                groups: GroupList::Single(experts, route_weights),
                hidden,
                inter,
                relu2_clamp: None,
            },
            y_out_f16,
        )
    }

    /// Grouped multi-token (`1 <= num_tokens <= 8`) cold-expert evaluation into FP16 `y_out_f16`.
    #[expect(
        clippy::too_many_arguments,
        reason = "public zero-allocation slice ABI for batched cold experts"
    )]
    pub fn eval_cold_experts_batch_f16(
        &self,
        gu_fmt: MoeWeightFormat,
        dn_fmt: MoeWeightFormat,
        x_f16: &[u16],
        num_tokens: usize,
        groups: &[CpuExpertBatchGroup<'_>],
        hidden: usize,
        inter: usize,
        y_out_f16: &mut [u16],
    ) -> Result<(), CpuMoeError> {
        self.eval_grouped_checked(
            GroupedEvalReq {
                gu_fmt,
                dn_fmt,
                x_f16,
                num_tokens,
                groups: GroupList::Batch(groups),
                hidden,
                inter,
                relu2_clamp: None,
            },
            y_out_f16,
        )
    }

    /// Grouped arbitrary-`M` prefill cold-expert evaluation into FP16 `y_out_f16`.
    #[expect(
        clippy::too_many_arguments,
        reason = "public zero-allocation slice ABI for prefill cold experts"
    )]
    pub fn eval_cold_experts_prefill_f16(
        &self,
        gu_fmt: MoeWeightFormat,
        dn_fmt: MoeWeightFormat,
        x_f16: &[u16],
        num_tokens: usize,
        groups: &[CpuExpertPrefillGroup<'_>],
        hidden: usize,
        inter: usize,
        y_out_f16: &mut [u16],
    ) -> Result<(), CpuMoeError> {
        self.eval_grouped_checked(
            GroupedEvalReq {
                gu_fmt,
                dn_fmt,
                x_f16,
                num_tokens,
                groups: GroupList::Prefill(groups),
                hidden,
                inter,
                relu2_clamp: None,
            },
            y_out_f16,
        )
    }

    /// Evaluates `M=1` cold low-bit (or mixed-layer RCO) SwiGLU experts into FP16 `y_out_f16`.
    #[expect(
        clippy::too_many_arguments,
        reason = "public zero-allocation slice ABI for M=1 low-bit cold experts"
    )]
    pub fn eval_lowbit_experts_f16(
        &self,
        gu_fmt: MoeWeightFormat,
        dn_fmt: MoeWeightFormat,
        x_f16: &[u16],
        experts: &[LowBitExpertView<'_>],
        route_weights: &[f32],
        dims_and_caps: (usize, usize, f32, f32),
        y_out_f16: &mut [u16],
    ) -> Result<(), CpuMoeError> {
        let mut st = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let EngineState { pool, scratch } = &mut *st;
        eval_lowbit_moe_single(
            pool,
            scratch,
            self.active_isa(),
            (gu_fmt, dn_fmt),
            x_f16,
            (experts, route_weights),
            dims_and_caps,
            y_out_f16,
        )
    }

    /// Evaluates grouped arbitrary-`M` cold low-bit SwiGLU experts into FP16 `y_out_f16`.
    #[expect(
        clippy::too_many_arguments,
        reason = "public zero-allocation slice ABI for grouped low-bit cold experts"
    )]
    pub fn eval_lowbit_experts_grouped_f16(
        &self,
        gu_fmt: MoeWeightFormat,
        dn_fmt: MoeWeightFormat,
        x_f16: &[u16],
        num_tokens: usize,
        groups: &[LowBitExpertGroup<'_>],
        dims: (usize, usize),
        caps: (f32, f32),
        y_out_f16: &mut [u16],
    ) -> Result<(), CpuMoeError> {
        let mut st = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let EngineState { pool, scratch } = &mut *st;
        eval_lowbit_moe_core(
            pool,
            scratch,
            self.active_isa(),
            (gu_fmt, dn_fmt),
            x_f16,
            (num_tokens, dims.0, dims.1),
            caps,
            groups,
            y_out_f16,
        )
    }

    /// Evaluates `M=1` cold non-gated squared-ReLU (`nemotron_h` / `NemoChonk`) experts into FP16 `y_out_f16`.
    #[expect(
        clippy::too_many_arguments,
        reason = "public zero-allocation slice ABI for M=1 squared-ReLU cold experts"
    )]
    pub fn eval_relu2_experts_f16(
        &self,
        up_fmt: MoeWeightFormat,
        dn_fmt: MoeWeightFormat,
        x_f16: &[u16],
        experts: &[Relu2ExpertView<'_>],
        route_weights: &[f32],
        dims_and_clamp: (usize, usize, f32),
        y_out_f16: &mut [u16],
    ) -> Result<(), CpuMoeError> {
        let (hidden, inter, clamp_scale) = dims_and_clamp;
        if is_grouped_quant_kernel_pair(up_fmt, dn_fmt)
            && clamp_scale.is_finite()
            && clamp_scale >= 0.0
            && experts.iter().all(relu2_view_fits_grouped_simd)
        {
            return self.eval_grouped_checked(
                GroupedEvalReq {
                    gu_fmt: up_fmt,
                    dn_fmt,
                    x_f16,
                    num_tokens: 1,
                    groups: GroupList::Relu2Single(experts, route_weights),
                    hidden,
                    inter,
                    relu2_clamp: Some(clamp_scale),
                },
                y_out_f16,
            );
        }
        let mut st = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let EngineState { pool, scratch } = &mut *st;
        eval_relu2_moe_single(
            pool,
            scratch,
            self.active_isa_for(up_fmt),
            (up_fmt, dn_fmt),
            x_f16,
            (experts, route_weights),
            dims_and_clamp,
            y_out_f16,
        )
    }

    /// Evaluates grouped arbitrary-`M` cold non-gated squared-ReLU experts into FP16 `y_out_f16`.
    #[expect(
        clippy::too_many_arguments,
        reason = "public zero-allocation slice ABI for grouped squared-ReLU cold experts"
    )]
    pub fn eval_relu2_experts_grouped_f16(
        &self,
        up_fmt: MoeWeightFormat,
        dn_fmt: MoeWeightFormat,
        x_f16: &[u16],
        num_tokens: usize,
        groups: &[Relu2ExpertGroup<'_>],
        dims_and_clamp: (usize, usize, f32),
        y_out_f16: &mut [u16],
    ) -> Result<(), CpuMoeError> {
        let (hidden, inter, clamp_scale) = dims_and_clamp;
        if is_grouped_quant_kernel_pair(up_fmt, dn_fmt)
            && clamp_scale.is_finite()
            && clamp_scale >= 0.0
            && groups
                .iter()
                .all(|g| relu2_view_fits_grouped_simd(&g.expert))
        {
            return self.eval_grouped_checked(
                GroupedEvalReq {
                    gu_fmt: up_fmt,
                    dn_fmt,
                    x_f16,
                    num_tokens,
                    groups: GroupList::Relu2(groups),
                    hidden,
                    inter,
                    relu2_clamp: Some(clamp_scale),
                },
                y_out_f16,
            );
        }
        let mut st = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let EngineState { pool, scratch } = &mut *st;
        eval_relu2_moe_core(
            pool,
            scratch,
            self.active_isa_for(up_fmt),
            (up_fmt, dn_fmt),
            x_f16,
            (num_tokens, hidden, inter),
            clamp_scale,
            groups,
            y_out_f16,
        )
    }

    /// Evaluates `M=1` cold `MXFP4_G32` non-gated clamped squared-ReLU experts into FP16 `y_out_f16`.
    #[expect(
        clippy::too_many_arguments,
        reason = "public zero-allocation slice ABI for M=1 MXFP4 cold experts"
    )]
    pub fn eval_mxfp4_relu2_experts_f16(
        &self,
        x_f16: &[u16],
        experts: &[Mxfp4Relu2ExpertView<'_>],
        route_weights: &[f32],
        latent: usize,
        inter: usize,
        clamp_scale: f32,
        y_out_f16: &mut [u16],
    ) -> Result<(), CpuMoeError> {
        let mut st = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let EngineState { pool, scratch } = &mut *st;
        eval_mxfp4_relu2_single(
            pool,
            scratch,
            self.active_isa(),
            x_f16,
            (experts, route_weights),
            (latent, inter, clamp_scale),
            y_out_f16,
        )
    }

    /// Evaluates grouped arbitrary-`M` cold `MXFP4_G32` non-gated clamped squared-ReLU experts into FP16 `y_out_f16`.
    #[expect(
        clippy::too_many_arguments,
        reason = "public zero-allocation slice ABI for grouped MXFP4 cold experts"
    )]
    pub fn eval_mxfp4_relu2_grouped_f16(
        &self,
        x_f16: &[u16],
        num_tokens: usize,
        groups: &[Mxfp4Relu2Group<'_>],
        latent: usize,
        inter: usize,
        clamp_scale: f32,
        y_out_f16: &mut [u16],
    ) -> Result<(), CpuMoeError> {
        let mut st = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let EngineState { pool, scratch } = &mut *st;
        eval_mxfp4_relu2_core(
            pool,
            scratch,
            self.active_isa(),
            Mxfp4EvalReq {
                x_f16,
                num_tokens,
                groups,
                latent,
                inter,
                clamp_scale,
            },
            y_out_f16,
        )
    }

    /// Evaluates `M=1` cold `NVFP4_G16` SwiGLU experts (with optional softcaps) into FP16 `y_out_f16`.
    #[expect(
        clippy::too_many_arguments,
        reason = "public zero-allocation slice ABI for M=1 NVFP4 cold experts"
    )]
    pub fn eval_nvfp4_experts_f16(
        &self,
        x_f16: &[u16],
        experts: &[Nvfp4ExpertView<'_>],
        route_weights: &[f32],
        hidden: usize,
        inter: usize,
        gate_cap: f32,
        up_cap: f32,
        y_out_f16: &mut [u16],
    ) -> Result<(), CpuMoeError> {
        let mut st = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let EngineState { pool, scratch } = &mut *st;
        eval_nvfp4_single(
            pool,
            scratch,
            self.active_isa_for(MoeWeightFormat::Nvfp4G16),
            x_f16,
            (experts, route_weights),
            (hidden, inter, gate_cap, up_cap),
            y_out_f16,
        )
    }

    /// Evaluates grouped arbitrary-`M` cold `NVFP4_G16` SwiGLU experts into FP16 `y_out_f16`.
    #[expect(
        clippy::too_many_arguments,
        reason = "public zero-allocation slice ABI for grouped NVFP4 cold experts"
    )]
    pub fn eval_nvfp4_grouped_f16(
        &self,
        x_f16: &[u16],
        num_tokens: usize,
        groups: &[Nvfp4ExpertGroup<'_>],
        hidden: usize,
        inter: usize,
        gate_cap: f32,
        up_cap: f32,
        y_out_f16: &mut [u16],
    ) -> Result<(), CpuMoeError> {
        let mut st = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let EngineState { pool, scratch } = &mut *st;
        eval_nvfp4_core(
            pool,
            scratch,
            self.active_isa_for(MoeWeightFormat::Nvfp4G16),
            Nvfp4EvalReq {
                x_f16,
                num_tokens,
                groups,
                hidden,
                inter,
                gate_cap,
                up_cap,
            },
            y_out_f16,
        )
    }

    /// Evaluates a single-matrix quantized Dense linear projection `Y_f32[m, n] = X_f16[m, k] * W^T`.
    pub fn dense_linear_f32(
        &self,
        w: QuantMatrix<Borrowed<'_>>,
        x_f16: &[u16],
        m: usize,
        n: usize,
        k: usize,
        y_out_f32: &mut [f32],
    ) -> Result<(), CpuMoeError> {
        let mut st = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let EngineState { pool, scratch } = &mut *st;
        eval_dense_linear_f32_core(
            pool,
            scratch,
            self.active_isa(),
            w,
            x_f16,
            (m, n, k),
            y_out_f32,
        )
    }

    /// Evaluates a single-matrix quantized Dense linear projection into IEEE-754 FP16 bits.
    pub fn dense_linear_f16(
        &self,
        w: QuantMatrix<Borrowed<'_>>,
        x_f16: &[u16],
        m: usize,
        n: usize,
        k: usize,
        y_out_f16: &mut [u16],
    ) -> Result<(), CpuMoeError> {
        let mut st = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let EngineState { pool, scratch } = &mut *st;
        eval_dense_linear_f16_core(
            pool,
            scratch,
            self.active_isa(),
            w,
            x_f16,
            (m, n, k),
            y_out_f16,
        )
    }

    /// Evaluates a fused single-matrix Dense tile-interleaved `gate_up` + SwiGLU into FP32.
    #[expect(
        clippy::too_many_arguments,
        reason = "public zero-allocation dense gate_up_swiglu ABI"
    )]
    pub fn dense_gate_up_swiglu_f32(
        &self,
        w: QuantGateUp<Borrowed<'_>>,
        x_f16: &[u16],
        m: usize,
        inter: usize,
        hidden: usize,
        gate_cap: f32,
        up_cap: f32,
        y_out_f32: &mut [f32],
    ) -> Result<(), CpuMoeError> {
        let mut st = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let EngineState { pool, scratch } = &mut *st;
        eval_dense_gate_up_swiglu_f32_core(
            pool,
            scratch,
            self.active_isa(),
            w,
            x_f16,
            (m, inter, hidden, gate_cap, up_cap),
            y_out_f32,
        )
    }

    /// Evaluates a fused single-matrix Dense tile-interleaved `gate_up` + SwiGLU into FP16 bits.
    #[expect(
        clippy::too_many_arguments,
        reason = "public zero-allocation dense gate_up_swiglu FP16 ABI"
    )]
    pub fn dense_gate_up_swiglu_f16(
        &self,
        w: QuantGateUp<Borrowed<'_>>,
        x_f16: &[u16],
        m: usize,
        inter: usize,
        hidden: usize,
        gate_cap: f32,
        up_cap: f32,
        y_out_f16: &mut [u16],
    ) -> Result<(), CpuMoeError> {
        let mut st = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let EngineState { pool, scratch } = &mut *st;
        eval_dense_gate_up_swiglu_f16_core(
            pool,
            scratch,
            self.active_isa(),
            w,
            x_f16,
            (m, inter, hidden, gate_cap, up_cap),
            y_out_f16,
        )
    }

    /// Evaluates a packed FP32 SGEMM `Y[m, n] = A[m, k] * B_packed^T + bias` using the engine's
    /// persistent [`SpinPool`] (sharding rows across threads when `m > 1`).
    pub fn sgemm_nt_packed_f32(
        &self,
        b_packed: &PackedSgemmWeights,
        a: &[f32],
        m: usize,
        bias: Option<&[f32]>,
        out: &mut [f32],
    ) -> Result<(), CpuMoeError> {
        let (n, k) = (b_packed.n(), b_packed.k());
        let a_req = m
            .checked_mul(k)
            .ok_or(CpuMoeError::InvalidArgument("m * k overflow"))?;
        let y_req = m
            .checked_mul(n)
            .ok_or(CpuMoeError::InvalidArgument("m * n overflow"))?;
        for (what, expected, actual) in [("a_f32", a_req, a.len()), ("out_f32", y_req, out.len())] {
            if actual < expected {
                return Err(CpuMoeError::BufferLengthMismatch {
                    what,
                    expected,
                    actual,
                });
            }
        }
        if let Some(b) = bias {
            if b.len() < n {
                return Err(CpuMoeError::BufferLengthMismatch {
                    what: "bias_f32",
                    expected: n,
                    actual: b.len(),
                });
            }
        }
        if m == 0 || n == 0 {
            return Ok(());
        }
        let isa = self.active_isa();
        let bias_slice = bias.map(|b| &b[..n]);
        if m == 1 || self.num_threads <= 1 {
            sgemm_nt_packed_isa(
                isa,
                &a[..a_req],
                b_packed,
                m,
                bias_slice,
                SgemmAccum::Replace,
                SgemmEpilogue::None,
                &mut out[..y_req],
            );
            return Ok(());
        }
        let mut st = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let _guard = InferenceActiveGuard::acquire();
        let out_ptr = SyncMutPtr::new(out.as_mut_ptr());
        st.pool.run(|tid, nt| {
            let (r0, r1) = ((m * tid) / nt, (m * (tid + 1)) / nt);
            if r0 >= r1 {
                return;
            }
            let rows = r1 - r0;
            // SAFETY: `[r0 * n .. r1 * n]` is strictly disjoint across worker `tid`s and bounded by `y_req <= out.len()`.
            let dst =
                unsafe { std::slice::from_raw_parts_mut(out_ptr.ptr().add(r0 * n), rows * n) };
            sgemm_nt_packed_isa(
                isa,
                &a[r0 * k..r1 * k],
                b_packed,
                rows,
                bias_slice,
                SgemmAccum::Replace,
                SgemmEpilogue::None,
                dst,
            );
        });
        Ok(())
    }

    /// Evaluates CPU-side paged cold-KV FlashDecoding into caller-provided `(o_out, lse_out)` buffers.
    #[expect(
        clippy::too_many_arguments,
        reason = "public zero-allocation split-KV FlashDecoding ABI"
    )]
    pub fn eval_cold_kv_flash_decode_into(
        &self,
        q_f32: &[f32],
        num_q_heads: usize,
        scale: f32,
        kv: &PagedKvPagesView<'_>,
        selected_pages: &[KvPageSelection],
        o_out: &mut [f32],
        lse_out: &mut [f32],
    ) -> Result<(), CpuMoeError> {
        let mut st = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        eval_cold_kv_flash_decode_core(
            &mut st.pool,
            self.active_isa(),
            q_f32,
            num_q_heads,
            scale,
            kv,
            selected_pages,
            o_out,
            lse_out,
        )
    }

    /// Convenience wrapper allocating and returning [`ColdKvFlashResult`] for `selected_pages`.
    pub fn eval_cold_kv_flash_decode(
        &self,
        q_f32: &[f32],
        num_q_heads: usize,
        scale: f32,
        kv: &PagedKvPagesView<'_>,
        selected_pages: &[KvPageSelection],
    ) -> Result<ColdKvFlashResult, CpuMoeError> {
        let mut o_partial = vec![0.0f32; num_q_heads.saturating_mul(kv.head_dim)];
        let mut lse = vec![f32::NEG_INFINITY; num_q_heads];
        self.eval_cold_kv_flash_decode_into(
            q_f32,
            num_q_heads,
            scale,
            kv,
            selected_pages,
            &mut o_partial,
            &mut lse,
        )?;
        Ok(ColdKvFlashResult { o_partial, lse })
    }

    fn eval_grouped_checked(
        &self,
        req: GroupedEvalReq<'_>,
        y_out_f16: &mut [u16],
    ) -> Result<(), CpuMoeError> {
        if req.num_tokens == 0 {
            return Ok(());
        }
        if matches!(req.groups, GroupList::Batch(_)) && req.num_tokens > 8 {
            return Err(CpuMoeError::InvalidArgument(
                "eval_cold_experts_batch supports num_tokens <= 8",
            ));
        }
        let total = req
            .num_tokens
            .checked_mul(req.hidden)
            .ok_or(CpuMoeError::InvalidArgument("num_tokens * hidden overflow"))?;
        check_y_out_f16(y_out_f16, total)?;
        let mut st = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let EngineState { pool, scratch } = &mut *st;
        eval_grouped_core(
            pool,
            scratch,
            (
                self.active_isa_for(req.gu_fmt),
                self.active_isa_for(req.dn_fmt),
            ),
            req,
            y_out_f16,
        )
    }
}

#[inline]
const fn is_grouped_quant_kernel_pair(up_fmt: MoeWeightFormat, dn_fmt: MoeWeightFormat) -> bool {
    matches!(
        up_fmt,
        MoeWeightFormat::W4A16G32Asym
            | MoeWeightFormat::W4A16G128
            | MoeWeightFormat::W3A16G64
            | MoeWeightFormat::Q8G128
    ) && matches!(
        dn_fmt,
        MoeWeightFormat::W4A16G32Asym
            | MoeWeightFormat::W4A16G128
            | MoeWeightFormat::W3A16G64
            | MoeWeightFormat::Q8G128
    )
}

#[inline]
fn relu2_view_fits_grouped_simd(e: &Relu2ExpertView<'_>) -> bool {
    e.up_s2.to_bits() == 1.0f32.to_bits()
        && e.down_s2.to_bits() == 1.0f32.to_bits()
        && crate::simd_util::as_u16_slice_if_aligned(e.up_sc).is_some()
        && crate::simd_util::as_u16_slice_if_aligned(e.down_sc).is_some()
}
