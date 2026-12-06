//! Grouped (`M=1..8` batch and arbitrary-`M` prefill) execution and L3 prefetch helpers.

use std::hint::spin_loop;
use std::sync::atomic::{AtomicBool, Ordering};

use crate::dispatch::{run_dn, run_dn_batch, run_gu, run_gu_batch_slices};
use crate::error::CpuMoeError;
use crate::mmap::InferenceActiveGuard;
use crate::scratch::{
    ensure_expert_rem, ensure_zeroed, validate_common, GuTask, ScratchBuffers, SyncMutPtr,
};
use crate::simd_util::{convert_f32_to_f16, prepare_x_bias_from_f32, prepare_x_f32};
use crate::spin_pool::SpinPool;
use crate::types::{
    CpuExpertBatchGroup, CpuExpertPrefillGroup, CpuExpertView, CpuMoeIsa, MoeWeightFormat,
};

#[derive(Clone, Copy)]
pub(crate) enum GroupList<'a> {
    Batch(&'a [CpuExpertBatchGroup<'a>]),
    Prefill(&'a [CpuExpertPrefillGroup<'a>]),
}

impl<'a> GroupList<'a> {
    #[inline]
    fn len(&self) -> usize {
        match self {
            Self::Batch(gs) => gs.len(),
            Self::Prefill(gs) => gs.len(),
        }
    }

    #[inline]
    fn try_get(
        &self,
        idx: usize,
    ) -> Result<(CpuExpertView<'a>, &'a [usize], &'a [f32]), CpuMoeError> {
        match self {
            Self::Batch(gs) => {
                let g = &gs[idx];
                if g.num_tokens > 8 {
                    return Err(CpuMoeError::InvalidArgument(
                        "CpuExpertBatchGroup::num_tokens exceeds 8",
                    ));
                }
                Ok((
                    g.expert,
                    &g.token_indices[..g.num_tokens],
                    &g.route_weights[..g.num_tokens],
                ))
            }
            Self::Prefill(gs) => {
                let g = &gs[idx];
                Ok((g.expert, g.token_indices, g.route_weights))
            }
        }
    }

    #[inline]
    fn get(&self, idx: usize) -> (CpuExpertView<'a>, &'a [usize], &'a [f32]) {
        match self {
            Self::Batch(gs) => {
                let g = &gs[idx];
                (
                    g.expert,
                    &g.token_indices[..g.num_tokens],
                    &g.route_weights[..g.num_tokens],
                )
            }
            Self::Prefill(gs) => {
                let g = &gs[idx];
                (g.expert, g.token_indices, g.route_weights)
            }
        }
    }
}

pub(crate) fn eval_grouped_core(
    pool: &mut SpinPool,
    sc: &mut ScratchBuffers,
    gu_isa: CpuMoeIsa,
    dn_isa: CpuMoeIsa,
    gu_fmt: MoeWeightFormat,
    dn_fmt: MoeWeightFormat,
    x_f16: &[u16],
    num_tokens: usize,
    groups: GroupList<'_>,
    hidden: usize,
    inter: usize,
    mut y_out_f32: Option<&mut [f32]>,
    mut y_out_f16: Option<&mut [u16]>,
) -> Result<(), CpuMoeError> {
    let total_elems = num_tokens
        .checked_mul(hidden)
        .ok_or(CpuMoeError::InvalidArgument("num_tokens * hidden overflow"))?;
    if groups.len() == 0 {
        if let Some(out) = y_out_f32.as_deref_mut() {
            out[..total_elems].fill(0.0);
        }
        if let Some(out) = y_out_f16.as_deref_mut() {
            out[..total_elems].fill(0);
        }
        return Ok(());
    }
    validate_common(gu_fmt, dn_fmt, x_f16, num_tokens, hidden, inter)?;

    sc.active_groups.clear();
    let mut total_slots = 0usize;
    for i in 0..groups.len() {
        let (expert, tok_ids, route_wts) = groups.try_get(i)?;
        if tok_ids.is_empty() {
            continue;
        }
        if route_wts.len() < tok_ids.len() {
            return Err(CpuMoeError::BufferLengthMismatch {
                what: "route_weights",
                expected: tok_ids.len(),
                actual: route_wts.len(),
            });
        }
        if tok_ids.iter().any(|&tok| tok >= num_tokens) {
            return Err(CpuMoeError::InvalidArgument("token index out of bounds"));
        }
        expert.validate(gu_fmt, dn_fmt, hidden, inter)?;
        sc.active_groups.push(i);
        total_slots += tok_ids.len();
    }
    if sc.active_groups.is_empty() {
        if let Some(out) = y_out_f32.as_deref_mut() {
            out[..total_elems].fill(0.0);
        }
        if let Some(out) = y_out_f16.as_deref_mut() {
            out[..total_elems].fill(0);
        }
        return Ok(());
    }
    sc.active_groups.sort_unstable_by(|&a, &b| {
        groups
            .get(b)
            .1
            .len()
            .cmp(&groups.get(a).1.len())
            .then_with(|| a.cmp(&b))
    });

    let _inference_guard = InferenceActiveGuard::acquire();
    let (x_grps, dn_grp) = (hidden / gu_fmt.group_size(), dn_fmt.group_size());
    let (mid_grps, tiles_per_mid_grp) = (inter / dn_grp, dn_grp / 16);
    let (gu_tiles, dn_tiles) = (inter / 16, hidden / 16);
    let (gu_qw_s, gu_sc_s) = (x_grps * gu_fmt.u32_per_tile_group(), x_grps * 16);
    let (dn_qw_s, dn_sc_s) = (mid_grps * dn_fmt.u32_per_tile_group(), mid_grps * 16);
    let _ = gu_tiles;

    let nt = pool.num_threads();
    let num_active = sc.active_groups.len();
    let tid_y_floats = num_tokens * hidden;
    ensure_zeroed(&mut sc.x_f32, num_tokens * hidden);
    ensure_zeroed(&mut sc.x_bias, num_tokens * x_grps);
    ensure_zeroed(&mut sc.mid_f32, total_slots * inter);
    ensure_zeroed(&mut sc.mid_bias, total_slots * mid_grps);
    ensure_zeroed(&mut sc.tls_y_tile, nt * tid_y_floats);
    ensure_expert_rem(&mut sc.expert_rem, num_active);

    sc.group_slot_off.clear();
    sc.gu_tasks.clear();
    let mut slot_acc = 0usize;
    for ag in 0..num_active {
        let g_idx = sc.active_groups[ag];
        let cnt = groups.get(g_idx).1.len();
        sc.group_slot_off.push(slot_acc);
        slot_acc += cnt;
        let mut base = 0usize;
        let mut task_cnt = 0usize;
        while base < cnt {
            let bn = 8.min(cnt - base);
            for mg in 0..mid_grps {
                sc.gu_tasks.push(GuTask { ag, base, bn, mg });
            }
            task_cnt += mid_grps;
            base += bn;
        }
        sc.expert_rem[ag].0.store(task_cnt, Ordering::Relaxed);
    }
    sc.gu_tasks.sort_unstable_by(|a, b| {
        b.bn.cmp(&a.bn)
            .then_with(|| a.ag.cmp(&b.ag))
            .then_with(|| a.base.cmp(&b.base))
            .then_with(|| a.mg.cmp(&b.mg))
    });

    let ScratchBuffers {
        x_f32,
        x_bias,
        mid_f32,
        mid_bias,
        tls_y_tile,
        active_groups,
        group_slot_off,
        gu_tasks,
        gu_lpt_tasks,
        gu_lpt_offsets,
        gu_lpt_loads,
        gu_lpt_owners,
        expert_rem,
        ..
    } = &mut *sc;
    let expert_rem = &expert_rem[..num_active];

    // Weighted Greedy LPT static partitioning across `nt` threads (zero cross-CCD atomics in Pass 1).
    gu_lpt_loads.clear();
    gu_lpt_loads.resize(nt, 0);
    gu_lpt_offsets.clear();
    gu_lpt_offsets.resize(nt + 1, 0);
    gu_lpt_owners.clear();
    gu_lpt_owners.reserve(gu_tasks.len());
    for task in gu_tasks.iter() {
        let mut best_tid = 0usize;
        let mut best_load = gu_lpt_loads[0];
        for (t, &ld) in gu_lpt_loads.iter().enumerate().skip(1) {
            if ld < best_load {
                best_load = ld;
                best_tid = t;
            }
        }
        // Weight reflects fixed weight-read cost (~3) + per-token compute (`bn`).
        gu_lpt_loads[best_tid] += 3 + task.bn;
        gu_lpt_owners.push(best_tid);
        gu_lpt_offsets[best_tid + 1] += 1;
    }
    for t in 0..nt {
        gu_lpt_offsets[t + 1] += gu_lpt_offsets[t];
    }
    gu_lpt_tasks.clear();
    gu_lpt_tasks.resize(
        gu_tasks.len(),
        GuTask {
            ag: 0,
            base: 0,
            bn: 0,
            mg: 0,
        },
    );
    gu_lpt_loads.copy_from_slice(&gu_lpt_offsets[..nt]);
    for (&task, &owner) in gu_tasks.iter().zip(gu_lpt_owners.iter()) {
        let dst = gu_lpt_loads[owner];
        gu_lpt_tasks[dst] = task;
        gu_lpt_loads[owner] = dst + 1;
    }

    for t in 0..num_tokens {
        prepare_x_f32(
            gu_isa,
            gu_fmt,
            &x_f16[t * hidden..(t + 1) * hidden],
            &mut x_f32[t * hidden..(t + 1) * hidden],
            &mut x_bias[t * x_grps..(t + 1) * x_grps],
            hidden,
        );
    }

    // Fused single-barrier Pass 1 + Pass 2:
    // - Pass 1 executes weighted LPT `(active_group, chunk, mid_grp)` tasks into disjoint slices
    //   of `mid_f32`/`mid_bias`, decrementing `expert_rem[ag]` with `Release` on each task.
    // - Pass 2 immediately begins column-tile-disjoint `down_proj` + FP32/FP16 store as each
    //   expert's `expert_rem[ag]` reaches 0, overlapping Pass 1 tail with Pass 2 head without a
    //   second `SpinPool::run` barrier. Deadlock-free because every thread completes all its
    //   Pass 1 tasks unconditionally before polling `expert_rem`.
    let mid_p = SyncMutPtr::new(mid_f32.as_mut_ptr());
    let midb_p = SyncMutPtr::new(mid_bias.as_mut_ptr());
    let tls_p = SyncMutPtr::new(tls_y_tile.as_mut_ptr());
    let y32_p = y_out_f32.map(|s| SyncMutPtr::new(s.as_mut_ptr()));
    let y16_p = y_out_f16.map(|s| SyncMutPtr::new(s.as_mut_ptr()));
    pool.run(|tid, _| {
        let (mut x_ptrs, mut xb_ptrs) = ([&[][..]; 8], [&[][..]; 8]);
        let (start, end) = (gu_lpt_offsets[tid], gu_lpt_offsets[tid + 1]);
        for &task in &gu_lpt_tasks[start..end] {
            let (expert, tok_ids, _) = groups.get(active_groups[task.ag]);
            let (tb, te) = (
                task.mg * tiles_per_mid_grp,
                (task.mg + 1) * tiles_per_mid_grp,
            );
            let slot_off = group_slot_off[task.ag] + task.base;
            if task.bn == 1 {
                let tok = tok_ids[task.base];
                // SAFETY: `(slot_off, task.mg)` owns a disjoint `dn_grp`-float slice in `mid_f32`.
                let m_dst = unsafe {
                    std::slice::from_raw_parts_mut(
                        mid_p.ptr().add(slot_off * inter + task.mg * dn_grp),
                        dn_grp,
                    )
                };
                run_gu(
                    gu_isa,
                    gu_fmt,
                    &x_f32[tok * hidden..(tok + 1) * hidden],
                    &x_bias[tok * x_grps..(tok + 1) * x_grps],
                    &expert.gate_up_qw[2 * tb * gu_qw_s..],
                    &expert.gate_up_sc[2 * tb * gu_sc_s..],
                    m_dst,
                    0,
                    te - tb,
                    hidden,
                );
                let mut mb_val = [0.0f32; 1];
                prepare_x_bias_from_f32(dn_isa, dn_fmt, m_dst, &mut mb_val, dn_grp);
                // SAFETY: `(slot_off, task.mg)` owns a unique element in `mid_bias`.
                unsafe {
                    midb_p
                        .ptr()
                        .add(slot_off * mid_grps + task.mg)
                        .write(mb_val[0]);
                };
            } else {
                let mut mid_ptrs: [&mut [f32]; 8] = Default::default();
                for j in 0..task.bn {
                    let tok = tok_ids[task.base + j];
                    x_ptrs[j] = &x_f32[tok * hidden..(tok + 1) * hidden];
                    xb_ptrs[j] = &x_bias[tok * x_grps..(tok + 1) * x_grps];
                    // SAFETY: `(slot_off + j, task.mg)` owns a strictly disjoint `dn_grp`-float slice in `mid_f32`.
                    mid_ptrs[j] = unsafe {
                        std::slice::from_raw_parts_mut(
                            mid_p.ptr().add((slot_off + j) * inter + task.mg * dn_grp),
                            dn_grp,
                        )
                    };
                }
                run_gu_batch_slices(
                    gu_isa,
                    gu_fmt,
                    &x_ptrs[..task.bn],
                    &xb_ptrs[..task.bn],
                    &expert.gate_up_qw[2 * tb * gu_qw_s..],
                    &expert.gate_up_sc[2 * tb * gu_sc_s..],
                    &mut mid_ptrs[..task.bn],
                    0,
                    te - tb,
                    hidden,
                );
                for (j, m_dst) in mid_ptrs[..task.bn].iter().enumerate() {
                    let mut mb_val = [0.0f32; 1];
                    prepare_x_bias_from_f32(dn_isa, dn_fmt, m_dst, &mut mb_val, dn_grp);
                    // SAFETY: `(slot_off + j, task.mg)` owns a unique element in `mid_bias`.
                    unsafe {
                        midb_p
                            .ptr()
                            .add((slot_off + j) * mid_grps + task.mg)
                            .write(mb_val[0]);
                    };
                }
            }
            expert_rem[task.ag].0.fetch_sub(1, Ordering::Release);
        }

        let (tb, te, chunk_cols) = tile_range_for_tid(dn_tiles, nt, tid);
        if tb >= te {
            return;
        }
        // SAFETY: `[tid * tid_y_floats .. tid * tid_y_floats + num_tokens * chunk_cols]` is unique to `tid`.
        let y_tile = unsafe {
            std::slice::from_raw_parts_mut(
                tls_p.ptr().add(tid * tid_y_floats),
                num_tokens * chunk_cols,
            )
        };
        y_tile.fill(0.0);
        let (mut m_ptrs, mut mb_ptrs) = ([&[][..]; 8], [&[][..]; 8]);
        let chunk_tiles = te - tb;
        for (ag, &g_idx) in active_groups.iter().enumerate() {
            while expert_rem[ag].0.load(Ordering::Acquire) != 0 {
                spin_loop();
            }
            let (expert, tok_ids, route_wts) = groups.get(g_idx);
            let slot_off = group_slot_off[ag];
            let cnt = tok_ids.len();
            // SAFETY: `expert_rem[ag] == 0` with Acquire guarantees all Pass 1 writes to this
            // expert's `[slot_off .. slot_off + cnt]` slices in `mid_f32` and `mid_bias` happened-before.
            let m_base = unsafe {
                std::slice::from_raw_parts(mid_p.ptr().add(slot_off * inter), cnt * inter)
            };
            // SAFETY: Same Acquire synchronization guarantees `mid_bias[slot_off * mid_grps..]` is fully initialized and read-only here.
            let mb_base = unsafe {
                std::slice::from_raw_parts(midb_p.ptr().add(slot_off * mid_grps), cnt * mid_grps)
            };
            let qw_s = &expert.down_qw[tb * dn_qw_s..];
            let sc_s = &expert.down_sc[tb * dn_sc_s..];
            let mut base = 0usize;
            while base < cnt {
                let bn = 8.min(cnt - base);
                if bn == 1 {
                    let tok = tok_ids[base];
                    run_dn(
                        dn_isa,
                        dn_fmt,
                        &m_base[base * inter..(base + 1) * inter],
                        &mb_base[base * mid_grps..(base + 1) * mid_grps],
                        qw_s,
                        sc_s,
                        &mut y_tile[tok * chunk_cols..(tok + 1) * chunk_cols],
                        route_wts[base],
                        true,
                        0,
                        chunk_tiles,
                        inter,
                    );
                } else {
                    for j in 0..bn {
                        let s = base + j;
                        m_ptrs[j] = &m_base[s * inter..(s + 1) * inter];
                        mb_ptrs[j] = &mb_base[s * mid_grps..(s + 1) * mid_grps];
                    }
                    run_dn_batch(
                        dn_isa,
                        dn_fmt,
                        &m_ptrs[..bn],
                        &mb_ptrs[..bn],
                        &tok_ids[base..base + bn],
                        &route_wts[base..base + bn],
                        qw_s,
                        sc_s,
                        y_tile,
                        chunk_cols,
                        0,
                        chunk_tiles,
                        inter,
                    );
                }
                base += bn;
            }
        }
        let col_off = tb * 16;
        for t in 0..num_tokens {
            let src = &y_tile[t * chunk_cols..(t + 1) * chunk_cols];
            if let Some(p) = y32_p {
                // SAFETY: `[t * hidden + col_off .. t * hidden + col_off + chunk_cols]` is strictly disjoint across `tid`s.
                let dst = unsafe {
                    std::slice::from_raw_parts_mut(p.ptr().add(t * hidden + col_off), chunk_cols)
                };
                dst.copy_from_slice(src);
            }
            if let Some(p) = y16_p {
                // SAFETY: `[t * hidden + col_off .. t * hidden + col_off + chunk_cols]` is strictly disjoint across `tid`s.
                let dst = unsafe {
                    std::slice::from_raw_parts_mut(p.ptr().add(t * hidden + col_off), chunk_cols)
                };
                convert_f32_to_f16(src, dst);
            }
        }
    });
    Ok(())
}

#[inline]
pub(crate) fn tile_range_for_tid(dn_tiles: usize, nt: usize, tid: usize) -> (usize, usize, usize) {
    let pairs = dn_tiles / 2;
    let tb = 2 * ((pairs * tid) / nt);
    let te = if tid + 1 == nt {
        dn_tiles
    } else {
        2 * ((pairs * (tid + 1)) / nt)
    };
    (tb, te, te.saturating_sub(tb) * 16)
}

pub(crate) fn prefetch_experts_l3(
    pool: &mut SpinPool,
    views: &[CpuExpertView<'_>],
    stop_flag: Option<&AtomicBool>,
) {
    if views.is_empty() || stop_flag.is_some_and(|f| f.load(Ordering::Relaxed)) {
        return;
    }
    let local_stop = AtomicBool::new(false);
    pool.run(|tid, nt| {
        for view in views {
            if !prefetch_slice_l3(view.gate_up_qw, tid, nt, stop_flag, &local_stop)
                || !prefetch_slice_l3(view.gate_up_sc, tid, nt, stop_flag, &local_stop)
                || !prefetch_slice_l3(view.down_qw, tid, nt, stop_flag, &local_stop)
                || !prefetch_slice_l3(view.down_sc, tid, nt, stop_flag, &local_stop)
            {
                return;
            }
        }
    });
}

fn prefetch_slice_l3<T>(
    slice: &[T],
    tid: usize,
    nt: usize,
    stop_flag: Option<&AtomicBool>,
    local_stop: &AtomicBool,
) -> bool {
    const CHECK_STRIDE: usize = 256 * 1024;
    const BLOCK_BYTES: usize = 1024;
    let byte_len = std::mem::size_of_val(slice);
    if byte_len == 0 {
        return true;
    }
    let elem_sz = std::mem::size_of::<T>().max(1);
    let base_ptr = slice.as_ptr().cast::<u8>();
    let stride = nt * CHECK_STRIDE;
    let mut chunk = tid * CHECK_STRIDE;
    while chunk < byte_len {
        if local_stop.load(Ordering::Relaxed)
            || stop_flag.is_some_and(|f| f.load(Ordering::Relaxed))
        {
            local_stop.store(true, Ordering::Relaxed);
            return false;
        }
        let end = byte_len.min(chunk + CHECK_STRIDE);
        let mut off = chunk;
        while off < end {
            let _ = std::hint::black_box(&slice[off / elem_sz]);
            let blk_end = end.min(off + BLOCK_BYTES);
            #[cfg(target_arch = "x86_64")]
            {
                let mut cl = off + 64;
                while cl < blk_end {
                    // SAFETY: `cl < blk_end <= byte_len` is within `slice`.
                    unsafe {
                        core::arch::x86_64::_mm_prefetch::<{ core::arch::x86_64::_MM_HINT_T2 }>(
                            base_ptr.add(cl).cast::<i8>(),
                        );
                    };
                    cl += 64;
                }
            }
            off += BLOCK_BYTES;
        }
        chunk += stride;
    }
    true
}
