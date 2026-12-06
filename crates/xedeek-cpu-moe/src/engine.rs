//! Persistent Zen 4 AVX-512 cold-expert execution engine (`M=1`, `M=1..8`, prefill, L3 prefetch).

use std::hint::spin_loop;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Mutex, PoisonError};

use crate::dispatch::{run_dn, run_gu};
use crate::error::CpuMoeError;
use crate::grouped::{
    eval_grouped_core, prefetch_experts_l3 as grouped_prefetch, tile_range_for_tid, GroupList,
};
use crate::mmap::InferenceActiveGuard;
use crate::scratch::{
    ensure_expert_rem, ensure_zeroed, validate_common, ScratchBuffers, SyncMutPtr,
};
use crate::simd_util::{convert_f32_to_f16, prepare_x_bias_from_f32, prepare_x_f32};
use crate::spin_pool::SpinPool;
use crate::types::{
    resolve_cpu_moe_isa, resolve_cpu_moe_isa_for, CpuExpertBatchGroup, CpuExpertPrefillGroup,
    CpuExpertView, CpuMoeIsa, MoeWeightFormat,
};

struct EngineState {
    pool: SpinPool,
    scratch: ScratchBuffers,
}

/// Persistent low-latency CPU cold-expert execution engine backed by a physical-first `SpinPool`.
pub struct CpuMoeEngine {
    state: Mutex<EngineState>,
    num_threads: usize,
    cpu0: Option<usize>,
    isa_override: Option<CpuMoeIsa>,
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
            isa_override: None,
        })
    }

    /// Creates an engine pinned to an explicit SIMD ISA backend (useful for deterministic parity tests).
    ///
    /// Unsupported ISAs are safely clamped to the highest ISA supported by the host CPU.
    ///
    /// # Panics
    ///
    /// Panics if the OS refuses to spawn a worker thread. Prefer [`Self::try_with_isa`].
    #[must_use]
    pub fn with_isa(num_threads: usize, isa: CpuMoeIsa) -> Self {
        Self::try_with_isa(num_threads, isa).expect("failed to initialize CpuMoeEngine")
    }

    /// Fallible constructor creating an engine pinned to an explicit SIMD ISA backend.
    ///
    /// Unsupported ISAs are safely clamped to the highest ISA supported by the host CPU.
    pub fn try_with_isa(num_threads: usize, isa: CpuMoeIsa) -> Result<Self, CpuMoeError> {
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
            isa_override: Some(isa.clamp_to_supported()),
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
            crate::spin_pool::pin_current_thread(cpu0);
        }
    }

    /// Currently resolved SIMD ISA backend.
    #[must_use]
    pub fn active_isa(&self) -> CpuMoeIsa {
        self.isa_override.unwrap_or_else(resolve_cpu_moe_isa)
    }

    /// Resolved SIMD ISA backend for a specific weight format (`W4A16_G128` vs `W3A16_G64`).
    #[must_use]
    pub fn active_isa_for(&self, fmt: MoeWeightFormat) -> CpuMoeIsa {
        self.isa_override
            .unwrap_or_else(|| resolve_cpu_moe_isa_for(fmt))
    }

    /// Evaluates `M=1` cold experts and writes weighted sum into `y_out_f32[hidden]`.
    pub fn eval_cold_experts_f32(
        &self,
        gu_fmt: MoeWeightFormat,
        dn_fmt: MoeWeightFormat,
        x_f16: &[u16],
        experts: &[CpuExpertView<'_>],
        route_weights: &[f32],
        hidden: usize,
        inter: usize,
        y_out_f32: &mut [f32],
    ) -> Result<(), CpuMoeError> {
        if y_out_f32.len() < hidden {
            return Err(CpuMoeError::BufferLengthMismatch {
                what: "y_out_f32",
                expected: hidden,
                actual: y_out_f32.len(),
            });
        }
        if experts.is_empty() {
            y_out_f32[..hidden].fill(0.0);
            return Ok(());
        }
        validate_m1(gu_fmt, dn_fmt, x_f16, experts, route_weights, hidden, inter)?;
        let mut st = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let EngineState { pool, scratch } = &mut *st;
        let gu_isa = self.active_isa_for(gu_fmt);
        let dn_isa = self.active_isa_for(dn_fmt);
        Self::eval_m1_inner(
            pool,
            scratch,
            gu_isa,
            dn_isa,
            gu_fmt,
            dn_fmt,
            x_f16,
            experts,
            route_weights,
            hidden,
            inter,
            y_out_f32,
        );
        Ok(())
    }

    /// Evaluates `M=1` cold experts and converts output to IEEE-754 FP16 bits.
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
        if y_out_f16.len() < hidden {
            return Err(CpuMoeError::BufferLengthMismatch {
                what: "y_out_f16",
                expected: hidden,
                actual: y_out_f16.len(),
            });
        }
        if experts.is_empty() {
            y_out_f16[..hidden].fill(0);
            return Ok(());
        }
        validate_m1(gu_fmt, dn_fmt, x_f16, experts, route_weights, hidden, inter)?;
        let mut st = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let EngineState { pool, scratch: sc } = &mut *st;
        ensure_zeroed(&mut sc.y_f32, hidden);
        let mut y_tmp = std::mem::take(&mut sc.y_f32);
        let gu_isa = self.active_isa_for(gu_fmt);
        let dn_isa = self.active_isa_for(dn_fmt);
        Self::eval_m1_inner(
            pool,
            sc,
            gu_isa,
            dn_isa,
            gu_fmt,
            dn_fmt,
            x_f16,
            experts,
            route_weights,
            hidden,
            inter,
            &mut y_tmp[..hidden],
        );
        convert_f32_to_f16(&y_tmp[..hidden], &mut y_out_f16[..hidden]);
        sc.y_f32 = y_tmp;
        Ok(())
    }

    fn eval_m1_inner(
        pool: &mut SpinPool,
        sc: &mut ScratchBuffers,
        gu_isa: CpuMoeIsa,
        dn_isa: CpuMoeIsa,
        gu_fmt: MoeWeightFormat,
        dn_fmt: MoeWeightFormat,
        x_f16: &[u16],
        experts: &[CpuExpertView<'_>],
        route_weights: &[f32],
        hidden: usize,
        inter: usize,
        y_out_f32: &mut [f32],
    ) {
        let _inference_guard = InferenceActiveGuard::acquire();
        let (x_grps, dn_grp) = (hidden / gu_fmt.group_size(), dn_fmt.group_size());
        let (mid_grps, tiles_per_mid_grp) = (inter / dn_grp, dn_grp / 16);
        let (gu_qw_s, gu_sc_s) = (x_grps * gu_fmt.u32_per_tile_group(), x_grps * 16);
        let (dn_qw_s, dn_sc_s) = (mid_grps * dn_fmt.u32_per_tile_group(), mid_grps * 16);
        let (num_cold, dn_tiles) = (experts.len(), hidden / 16);
        let total_gu_groups = num_cold * mid_grps;

        ensure_zeroed(&mut sc.x_f32, hidden);
        ensure_zeroed(&mut sc.x_bias, x_grps);
        ensure_zeroed(&mut sc.mid_f32, num_cold * inter);
        ensure_zeroed(&mut sc.mid_bias, total_gu_groups);
        ensure_expert_rem(&mut sc.expert_rem, num_cold);
        for slot in &sc.expert_rem[..num_cold] {
            slot.0.store(mid_grps, Ordering::Relaxed);
        }
        let ScratchBuffers {
            x_f32,
            x_bias,
            mid_f32,
            mid_bias,
            expert_rem,
            ..
        } = sc;
        let expert_rem = &expert_rem[..num_cold];

        prepare_x_f32(
            gu_isa,
            gu_fmt,
            &x_f16[..hidden],
            &mut x_f32[..hidden],
            &mut x_bias[..x_grps],
            hidden,
        );
        let nt = pool.num_threads();
        let (mid_p, midb_p) = (
            SyncMutPtr::new(mid_f32.as_mut_ptr()),
            SyncMutPtr::new(mid_bias.as_mut_ptr()),
        );
        let y_p = SyncMutPtr::new(y_out_f32.as_mut_ptr());

        // Single SpinPool barrier: each thread completes its Pass 1 `gate_up + silu` groups,
        // releasing per-expert counters, then immediately pipelines into Pass 2 `down_proj`
        // as each expert becomes ready. Deadlock-free because Pass 1 finishes unconditionally
        // before any thread polls `expert_rem`.
        pool.run(|tid, _| {
            let (b, end) = (
                (total_gu_groups * tid) / nt,
                (total_gu_groups * (tid + 1)) / nt,
            );
            let mut cur = b;
            while cur < end {
                let (e, kg_b) = (cur / mid_grps, cur % mid_grps);
                let kg_e = mid_grps.min(kg_b + (end - cur));
                let n_grp = kg_e - kg_b;
                let (tb, te) = (kg_b * tiles_per_mid_grp, kg_e * tiles_per_mid_grp);
                let ex = &experts[e];
                // SAFETY: `(e, kg_b..kg_e)` maps to strictly disjoint slices across `tid`s.
                let m_dst = unsafe {
                    std::slice::from_raw_parts_mut(
                        mid_p.ptr().add(e * inter + kg_b * dn_grp),
                        n_grp * dn_grp,
                    )
                };
                // SAFETY: `(e, kg_b..kg_e)` maps to strictly disjoint bias elements across `tid`s.
                let mb_dst = unsafe {
                    std::slice::from_raw_parts_mut(midb_p.ptr().add(e * mid_grps + kg_b), n_grp)
                };
                run_gu(
                    gu_isa,
                    gu_fmt,
                    x_f32,
                    x_bias,
                    &ex.gate_up_qw[2 * tb * gu_qw_s..],
                    &ex.gate_up_sc[2 * tb * gu_sc_s..],
                    m_dst,
                    0,
                    te - tb,
                    hidden,
                );
                prepare_x_bias_from_f32(dn_isa, dn_fmt, m_dst, mb_dst, n_grp * dn_grp);
                expert_rem[e].0.fetch_sub(n_grp, Ordering::Release);
                cur += n_grp;
            }

            let (tb, te, chunk_cols) = tile_range_for_tid(dn_tiles, nt, tid);
            if tb >= te {
                return;
            }
            // SAFETY: `[tb * 16 .. tb * 16 + chunk_cols]` is strictly disjoint across `tid`s.
            let y_slice =
                unsafe { std::slice::from_raw_parts_mut(y_p.ptr().add(tb * 16), chunk_cols) };
            for (e, ex) in experts.iter().enumerate() {
                while expert_rem[e].0.load(Ordering::Acquire) != 0 {
                    spin_loop();
                }
                // SAFETY: `expert_rem[e] == 0` with Acquire guarantees all Pass 1 writes to
                // `mid_f32[e * inter..(e + 1) * inter]` and `mid_bias[e * mid_grps..(e + 1) * mid_grps]`
                // happened-before this read.
                let m_slice =
                    unsafe { std::slice::from_raw_parts(mid_p.ptr().add(e * inter), inter) };
                // SAFETY: Same Acquire synchronization guarantees `mid_bias[e * mid_grps..]` is fully initialized and read-only here.
                let mb_slice =
                    unsafe { std::slice::from_raw_parts(midb_p.ptr().add(e * mid_grps), mid_grps) };
                run_dn(
                    dn_isa,
                    dn_fmt,
                    m_slice,
                    mb_slice,
                    &ex.down_qw[tb * dn_qw_s..],
                    &ex.down_sc[tb * dn_sc_s..],
                    y_slice,
                    route_weights[e],
                    e > 0,
                    0,
                    te - tb,
                    inter,
                );
            }
        });
    }

    /// Grouped multi-token (`1 <= num_tokens <= 8`) cold-expert evaluation into FP32 `y_out_f32`.
    pub fn eval_cold_experts_batch_f32(
        &self,
        gu_fmt: MoeWeightFormat,
        dn_fmt: MoeWeightFormat,
        x_f16: &[u16],
        num_tokens: usize,
        groups: &[CpuExpertBatchGroup<'_>],
        hidden: usize,
        inter: usize,
        y_out_f32: &mut [f32],
    ) -> Result<(), CpuMoeError> {
        if num_tokens == 0 {
            return Ok(());
        }
        if num_tokens > 8 {
            return Err(CpuMoeError::InvalidArgument(
                "eval_cold_experts_batch supports num_tokens <= 8",
            ));
        }
        let total = num_tokens
            .checked_mul(hidden)
            .ok_or(CpuMoeError::InvalidArgument("num_tokens * hidden overflow"))?;
        if y_out_f32.len() < total {
            return Err(CpuMoeError::BufferLengthMismatch {
                what: "y_out_f32",
                expected: total,
                actual: y_out_f32.len(),
            });
        }
        let mut st = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let EngineState { pool, scratch } = &mut *st;
        let gu_isa = self.active_isa_for(gu_fmt);
        let dn_isa = self.active_isa_for(dn_fmt);
        eval_grouped_core(
            pool,
            scratch,
            gu_isa,
            dn_isa,
            gu_fmt,
            dn_fmt,
            x_f16,
            num_tokens,
            GroupList::Batch(groups),
            hidden,
            inter,
            Some(y_out_f32),
            None,
        )
    }

    /// Grouped multi-token (`1 <= num_tokens <= 8`) cold-expert evaluation into FP16 `y_out_f16`.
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
        if num_tokens == 0 {
            return Ok(());
        }
        if num_tokens > 8 {
            return Err(CpuMoeError::InvalidArgument(
                "eval_cold_experts_batch supports num_tokens <= 8",
            ));
        }
        let total = num_tokens
            .checked_mul(hidden)
            .ok_or(CpuMoeError::InvalidArgument("num_tokens * hidden overflow"))?;
        if y_out_f16.len() < total {
            return Err(CpuMoeError::BufferLengthMismatch {
                what: "y_out_f16",
                expected: total,
                actual: y_out_f16.len(),
            });
        }
        let mut st = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let EngineState { pool, scratch } = &mut *st;
        let gu_isa = self.active_isa_for(gu_fmt);
        let dn_isa = self.active_isa_for(dn_fmt);
        eval_grouped_core(
            pool,
            scratch,
            gu_isa,
            dn_isa,
            gu_fmt,
            dn_fmt,
            x_f16,
            num_tokens,
            GroupList::Batch(groups),
            hidden,
            inter,
            None,
            Some(y_out_f16),
        )
    }

    /// Grouped arbitrary-`M` prefill cold-expert evaluation into FP32 `y_out_f32`.
    pub fn eval_cold_experts_prefill_f32(
        &self,
        gu_fmt: MoeWeightFormat,
        dn_fmt: MoeWeightFormat,
        x_f16: &[u16],
        num_tokens: usize,
        groups: &[CpuExpertPrefillGroup<'_>],
        hidden: usize,
        inter: usize,
        y_out_f32: &mut [f32],
    ) -> Result<(), CpuMoeError> {
        if num_tokens == 0 {
            return Ok(());
        }
        let total = num_tokens
            .checked_mul(hidden)
            .ok_or(CpuMoeError::InvalidArgument("num_tokens * hidden overflow"))?;
        if y_out_f32.len() < total {
            return Err(CpuMoeError::BufferLengthMismatch {
                what: "y_out_f32",
                expected: total,
                actual: y_out_f32.len(),
            });
        }
        let mut st = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let EngineState { pool, scratch } = &mut *st;
        let gu_isa = self.active_isa_for(gu_fmt);
        let dn_isa = self.active_isa_for(dn_fmt);
        eval_grouped_core(
            pool,
            scratch,
            gu_isa,
            dn_isa,
            gu_fmt,
            dn_fmt,
            x_f16,
            num_tokens,
            GroupList::Prefill(groups),
            hidden,
            inter,
            Some(y_out_f32),
            None,
        )
    }

    /// Grouped arbitrary-`M` prefill cold-expert evaluation into FP16 `y_out_f16`.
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
        if num_tokens == 0 {
            return Ok(());
        }
        let total = num_tokens
            .checked_mul(hidden)
            .ok_or(CpuMoeError::InvalidArgument("num_tokens * hidden overflow"))?;
        if y_out_f16.len() < total {
            return Err(CpuMoeError::BufferLengthMismatch {
                what: "y_out_f16",
                expected: total,
                actual: y_out_f16.len(),
            });
        }
        let mut st = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        let EngineState { pool, scratch } = &mut *st;
        let gu_isa = self.active_isa_for(gu_fmt);
        let dn_isa = self.active_isa_for(dn_fmt);
        eval_grouped_core(
            pool,
            scratch,
            gu_isa,
            dn_isa,
            gu_fmt,
            dn_fmt,
            x_f16,
            num_tokens,
            GroupList::Prefill(groups),
            hidden,
            inter,
            None,
            Some(y_out_f16),
        )
    }

    /// Prefetches cold expert weights into L3 cache (`_MM_HINT_T2`) in parallel, aborting on `stop_flag`.
    pub fn prefetch_experts_l3(&self, views: &[CpuExpertView<'_>], stop_flag: Option<&AtomicBool>) {
        let _inference_guard = InferenceActiveGuard::acquire();
        let mut st = self.state.lock().unwrap_or_else(PoisonError::into_inner);
        grouped_prefetch(&mut st.pool, views, stop_flag);
    }
}

fn validate_m1(
    gu_fmt: MoeWeightFormat,
    dn_fmt: MoeWeightFormat,
    x_f16: &[u16],
    experts: &[CpuExpertView<'_>],
    route_weights: &[f32],
    hidden: usize,
    inter: usize,
) -> Result<(), CpuMoeError> {
    validate_common(gu_fmt, dn_fmt, x_f16, 1, hidden, inter)?;
    if route_weights.len() < experts.len() {
        return Err(CpuMoeError::BufferLengthMismatch {
            what: "route_weights",
            expected: experts.len(),
            actual: route_weights.len(),
        });
    }
    for ex in experts {
        ex.validate(gu_fmt, dn_fmt, hidden, inter)?;
    }
    Ok(())
}
