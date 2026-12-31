//! Grouped (`M=1..8` batch and arbitrary-`M` prefill) execution helpers.

use std::hint::spin_loop;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use xedeek_sys::{InferenceActiveGuard, SpinPool, SyncMutPtr};

use crate::error::CpuMoeError;
use crate::kernel_skeleton::{
    run_dn_batch, run_gu_batch_slices, run_up_relu2_batch_slices, BatchX, DownAccum, Projection,
    TileRange, TileWeights,
};
use crate::scratch::{ensure_expert_rem, ensure_zeroed, validate_common, GuTask, ScratchBuffers};
use crate::simd_util::{
    as_u16_slice_if_aligned, convert_f32_to_f16, prepare_x_bias_from_f32, prepare_x_f32,
};
use crate::types::{
    CpuExpertBatchGroup, CpuExpertPrefillGroup, CpuExpertView, CpuIsa, MoeWeightFormat,
    Relu2ExpertGroup, Relu2ExpertView,
};

/// A failed producer must release the other workers without publishing unfinished tiles.
struct ExpertBarrier<'a> {
    aborted: &'a AtomicBool,
}

impl ExpertBarrier<'_> {
    fn run(pool: &mut SpinPool, worker: impl Fn(usize, &ExpertBarrier<'_>) + Sync) {
        let aborted = AtomicBool::new(false);
        pool.run(|tid, _| worker(tid, &ExpertBarrier { aborted: &aborted }));
    }

    fn wait(&self, remaining: &AtomicUsize) -> bool {
        while remaining.load(Ordering::Acquire) != 0 {
            if self.aborted.load(Ordering::Relaxed) {
                return false;
            }
            spin_loop();
        }
        true
    }
}

impl Drop for ExpertBarrier<'_> {
    fn drop(&mut self) {
        // SpinPool only rethrows the panic once all workers have returned.
        if std::thread::panicking() {
            self.aborted.store(true, Ordering::Relaxed);
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) enum GroupList<'a> {
    Single(&'a [CpuExpertView<'a>], &'a [f32]),
    Batch(&'a [CpuExpertBatchGroup<'a>]),
    Prefill(&'a [CpuExpertPrefillGroup<'a>]),
    Relu2Single(&'a [Relu2ExpertView<'a>], &'a [f32]),
    Relu2(&'a [Relu2ExpertGroup<'a>]),
}

#[inline]
fn relu2_as_cpu_view(e: Relu2ExpertView<'_>) -> CpuExpertView<'_> {
    CpuExpertView {
        gate_up_qw: e.up_qw,
        gate_up_sc: as_u16_slice_if_aligned(e.up_sc).expect("pre-checked u16 alignment"),
        down_qw: e.down_qw,
        down_sc: as_u16_slice_if_aligned(e.down_sc).expect("pre-checked u16 alignment"),
    }
}

impl<'a> GroupList<'a> {
    #[inline]
    fn len(&self) -> usize {
        match self {
            Self::Single(ex, _) => ex.len(),
            Self::Batch(gs) => gs.len(),
            Self::Prefill(gs) => gs.len(),
            Self::Relu2Single(ex, _) => ex.len(),
            Self::Relu2(gs) => gs.len(),
        }
    }

    #[inline]
    fn try_get(
        &self,
        idx: usize,
    ) -> Result<(CpuExpertView<'a>, &'a [usize], &'a [f32]), CpuMoeError> {
        if matches!(self, Self::Batch(gs) if gs[idx].num_tokens > 8) {
            return Err(CpuMoeError::InvalidArgument(
                "CpuExpertBatchGroup::num_tokens exceeds 8",
            ));
        }
        Ok(self.get(idx))
    }

    #[inline]
    fn get(&self, idx: usize) -> (CpuExpertView<'a>, &'a [usize], &'a [f32]) {
        match self {
            Self::Single(ex, wts) => (ex[idx], &[0], &wts[idx..=idx]),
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
            Self::Relu2Single(ex, wts) => (relu2_as_cpu_view(ex[idx]), &[0], &wts[idx..=idx]),
            Self::Relu2(gs) => {
                let g = &gs[idx];
                (
                    relu2_as_cpu_view(g.expert),
                    g.token_indices,
                    g.route_weights,
                )
            }
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct GroupedEvalReq<'a> {
    pub(crate) gu_fmt: MoeWeightFormat,
    pub(crate) dn_fmt: MoeWeightFormat,
    pub(crate) x_f16: &'a [u16],
    pub(crate) num_tokens: usize,
    pub(crate) groups: GroupList<'a>,
    pub(crate) hidden: usize,
    pub(crate) inter: usize,
    /// `None` for gated SwiGLU; `Some(clamp_scale)` for non-gated squared-ReLU (`<= 0.0` = unclamped).
    pub(crate) relu2_clamp: Option<f32>,
}

struct GroupedWorkerCtx<'a> {
    req: GroupedEvalReq<'a>,
    gu_isa: CpuIsa,
    dn_isa: CpuIsa,
    gu: Projection,
    dn: Projection,
    nt: usize,
    x_grps: usize,
    dn_grp: usize,
    mid_grps: usize,
    dn_tiles: usize,
    gu_qw_s: usize,
    gu_sc_s: usize,
    dn_qw_s: usize,
    dn_sc_s: usize,
    tid_y_floats: usize,
    deferred_mid_bias: bool,
    single_tok_per_group: bool,
    x_f32: &'a [f32],
    x_bias: &'a [f32],
    active_groups: &'a [usize],
    group_slot_off: &'a [usize],
    gu_lpt_tasks: &'a [GuTask],
    gu_lpt_offsets: &'a [usize],
    expert_rem: &'a [crate::scratch::PaddedAtomicUsize],
    mid_p: SyncMutPtr<f32>,
    midb_p: SyncMutPtr<f32>,
    tls_p: SyncMutPtr<f32>,
    y16_p: SyncMutPtr<u16>,
}

fn collect_active_groups(
    sc: &mut ScratchBuffers,
    req: &GroupedEvalReq<'_>,
) -> Result<usize, CpuMoeError> {
    if req.relu2_clamp.is_some() {
        req.gu_fmt.validate_shape(req.inter, req.hidden)?;
        req.dn_fmt.validate_shape(req.hidden, req.inter)?;
        let expected_x = req
            .num_tokens
            .checked_mul(req.hidden)
            .ok_or(CpuMoeError::InvalidArgument("num_tokens * hidden overflow"))?;
        if req.x_f16.len() < expected_x {
            return Err(CpuMoeError::BufferLengthMismatch {
                what: "x_f16",
                expected: expected_x,
                actual: req.x_f16.len(),
            });
        }
    } else {
        validate_common(
            req.gu_fmt,
            req.dn_fmt,
            req.x_f16,
            req.num_tokens,
            req.hidden,
            req.inter,
        )?;
    }
    match req.groups {
        GroupList::Single(experts, route_weights) if route_weights.len() < experts.len() => {
            return Err(CpuMoeError::BufferLengthMismatch {
                what: "route_weights",
                expected: experts.len(),
                actual: route_weights.len(),
            });
        }
        GroupList::Relu2Single(experts, route_weights) if route_weights.len() < experts.len() => {
            return Err(CpuMoeError::BufferLengthMismatch {
                what: "route_weights",
                expected: experts.len(),
                actual: route_weights.len(),
            });
        }
        _ => {}
    }

    sc.active_groups.clear();
    let mut total_slots = 0usize;
    for i in 0..req.groups.len() {
        let (expert, tok_ids, route_wts) = req.groups.try_get(i)?;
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
        if tok_ids.iter().any(|&tok| tok >= req.num_tokens) {
            return Err(CpuMoeError::InvalidArgument("token index out of bounds"));
        }
        if req.relu2_clamp.is_some() {
            expert.validate_non_gated(req.gu_fmt, req.dn_fmt, req.hidden, req.inter)?;
        } else {
            expert.validate(req.gu_fmt, req.dn_fmt, req.hidden, req.inter)?;
        }
        sc.active_groups.push(i);
        total_slots += tok_ids.len();
    }
    Ok(total_slots)
}

fn build_gu_lpt_schedule(
    sc: &mut ScratchBuffers,
    groups: GroupList<'_>,
    nt: usize,
    mid_grps: usize,
    tiles_per_mid_grp: usize,
    shares_expert: bool,
) -> bool {
    let num_active = sc.active_groups.len();
    let raw_mid_tasks: usize = sc
        .active_groups
        .iter()
        .map(|&g_idx| groups.get(g_idx).1.len().div_ceil(8) * mid_grps)
        .sum();
    // Sub-split each `mid_grp` when coarse `mid_grps` tasks would starve threads on high-core CPUs
    // (e.g. 4 cold experts x 5 `mid_grps` = 20 tasks on 16T-26T EPYC) or when an expert
    // serving multiple rows has fewer `mid_grps` than half the pool.
    let sub_splits = if nt > 1 && tiles_per_mid_grp >= 4 {
        if tiles_per_mid_grp >= 8 && raw_mid_tasks < nt {
            4
        } else if raw_mid_tasks < 2 * nt || (shares_expert && nt >= 2 * mid_grps) {
            2
        } else {
            1
        }
    } else {
        1
    };
    let sub_tiles = tiles_per_mid_grp / sub_splits;
    let deferred_mid_bias = sub_splits > 1;

    sc.group_slot_off.clear();
    sc.gu_tasks.clear();
    let mut slot_acc = 0usize;
    for ag in 0..num_active {
        let cnt = groups.get(sc.active_groups[ag]).1.len();
        sc.group_slot_off.push(slot_acc);
        slot_acc += cnt;
        let mut base = 0usize;
        let mut task_cnt = 0usize;
        while base < cnt {
            let bn = 8.min(cnt - base);
            for mg in 0..mid_grps {
                for sub in 0..sub_splits {
                    sc.gu_tasks.push(GuTask {
                        ag,
                        base,
                        bn,
                        tile_b: mg * tiles_per_mid_grp + sub * sub_tiles,
                        tile_n: sub_tiles,
                        mg,
                    });
                }
            }
            task_cnt += mid_grps * sub_splits;
            base += bn;
        }
        // When `deferred_mid_bias` is active, reserve `+1` so the final completing Pass-1 worker
        // computes `mid_bias` for `ag` once before storing `0` (`Release`) for Pass-2 consumers.
        sc.expert_rem[ag]
            .0
            .store(task_cnt + usize::from(deferred_mid_bias), Ordering::Relaxed);
    }
    sc.gu_tasks.sort_unstable_by(|a, b| {
        b.bn.cmp(&a.bn)
            .then_with(|| a.ag.cmp(&b.ag))
            .then_with(|| a.base.cmp(&b.base))
            .then_with(|| a.tile_b.cmp(&b.tile_b))
    });

    // Weighted Greedy LPT static partitioning across `nt` threads (zero cross-CCD atomics in Pass 1).
    sc.gu_lpt_loads.clear();
    sc.gu_lpt_loads.resize(nt, 0);
    sc.gu_lpt_offsets.clear();
    sc.gu_lpt_offsets.resize(nt + 1, 0);
    sc.gu_lpt_owners.clear();
    sc.gu_lpt_owners.reserve(sc.gu_tasks.len());
    for task in &sc.gu_tasks {
        let (mut best_tid, mut best_load) = (0usize, sc.gu_lpt_loads[0]);
        for (t, &ld) in sc.gu_lpt_loads.iter().enumerate().skip(1) {
            if ld < best_load {
                best_load = ld;
                best_tid = t;
            }
        }
        // Weight reflects fixed weight-read cost (~3) + per-token compute (`bn`).
        sc.gu_lpt_loads[best_tid] += 3 + task.bn;
        sc.gu_lpt_owners.push(best_tid);
        sc.gu_lpt_offsets[best_tid + 1] += 1;
    }
    for t in 0..nt {
        sc.gu_lpt_offsets[t + 1] += sc.gu_lpt_offsets[t];
    }
    sc.gu_lpt_tasks.clear();
    sc.gu_lpt_tasks.resize(sc.gu_tasks.len(), GuTask::default());
    sc.gu_lpt_loads.copy_from_slice(&sc.gu_lpt_offsets[..nt]);
    for (&task, &owner) in sc.gu_tasks.iter().zip(sc.gu_lpt_owners.iter()) {
        let dst = sc.gu_lpt_loads[owner];
        sc.gu_lpt_tasks[dst] = task;
        sc.gu_lpt_loads[owner] = dst + 1;
    }
    deferred_mid_bias
}

fn run_pass1_gu(ctx: &GroupedWorkerCtx<'_>, tid: usize) {
    let (mut x_ptrs, mut xb_ptrs) = ([&[][..]; 8], [&[][..]; 8]);
    let (start, end) = (ctx.gu_lpt_offsets[tid], ctx.gu_lpt_offsets[tid + 1]);
    let (hidden, inter) = (ctx.req.hidden, ctx.req.inter);
    for &task in &ctx.gu_lpt_tasks[start..end] {
        let (expert, tok_ids, _) = ctx.req.groups.get(ctx.active_groups[task.ag]);
        let (tb, tn) = (task.tile_b, task.tile_n);
        let (elem_off, elem_len) = (tb * 16, tn * 16);
        let slot_off = ctx.group_slot_off[task.ag] + task.base;
        let mut mid_ptrs: [&mut [f32]; 8] = Default::default();
        for j in 0..task.bn {
            let tok = tok_ids[task.base + j];
            x_ptrs[j] = &ctx.x_f32[tok * hidden..(tok + 1) * hidden];
            xb_ptrs[j] = &ctx.x_bias[tok * ctx.x_grps..(tok + 1) * ctx.x_grps];
            // SAFETY: `(slot_off + j, tb..tb+tn)` owns a strictly disjoint `elem_len`-float slice in `mid_f32`.
            mid_ptrs[j] = unsafe {
                std::slice::from_raw_parts_mut(
                    ctx.mid_p.ptr().add((slot_off + j) * inter + elem_off),
                    elem_len,
                )
            };
        }
        if let Some(clamp_scale) = ctx.req.relu2_clamp {
            run_up_relu2_batch_slices(
                ctx.gu_isa,
                ctx.gu,
                BatchX {
                    rows: &x_ptrs[..task.bn],
                    bias: &xb_ptrs[..task.bn],
                },
                TileWeights {
                    qw: &expert.gate_up_qw[tb * ctx.gu_qw_s..],
                    sc: &expert.gate_up_sc[tb * ctx.gu_sc_s..],
                },
                &mut mid_ptrs[..task.bn],
                clamp_scale,
                TileRange {
                    begin: 0,
                    end: tn,
                    k: hidden,
                },
            );
        } else {
            run_gu_batch_slices(
                ctx.gu_isa,
                ctx.gu,
                BatchX {
                    rows: &x_ptrs[..task.bn],
                    bias: &xb_ptrs[..task.bn],
                },
                TileWeights {
                    qw: &expert.gate_up_qw[2 * tb * ctx.gu_qw_s..],
                    sc: &expert.gate_up_sc[2 * tb * ctx.gu_sc_s..],
                },
                &mut mid_ptrs[..task.bn],
                TileRange {
                    begin: 0,
                    end: tn,
                    k: hidden,
                },
            );
        }
        if ctx.deferred_mid_bias {
            if ctx.expert_rem[task.ag].0.fetch_sub(1, Ordering::AcqRel) == 2 {
                let ag_slot_off = ctx.group_slot_off[task.ag];
                for s in 0..tok_ids.len() {
                    // SAFETY: `fetch_sub(AcqRel) == 2` guarantees all Pass-1 writes to `ag`'s
                    // `mid_f32` rows happened-before.
                    let m_row = unsafe {
                        std::slice::from_raw_parts(
                            ctx.mid_p.ptr().add((ag_slot_off + s) * inter),
                            inter,
                        )
                    };
                    // SAFETY: This single completing worker exclusively owns `ag`'s `mid_bias`
                    // slice until storing `0` (`Release`) below.
                    let mb_row = unsafe {
                        std::slice::from_raw_parts_mut(
                            ctx.midb_p.ptr().add((ag_slot_off + s) * ctx.mid_grps),
                            ctx.mid_grps,
                        )
                    };
                    prepare_x_bias_from_f32(ctx.dn_isa, ctx.req.dn_fmt, m_row, mb_row, inter);
                }
                ctx.expert_rem[task.ag].0.store(0, Ordering::Release);
            }
        } else {
            for (j, m_dst) in mid_ptrs[..task.bn].iter().enumerate() {
                let mut mb_val = [0.0f32; 1];
                prepare_x_bias_from_f32(ctx.dn_isa, ctx.req.dn_fmt, m_dst, &mut mb_val, ctx.dn_grp);
                // SAFETY: `(slot_off + j, task.mg)` owns a unique element in `mid_bias`.
                unsafe {
                    ctx.midb_p
                        .ptr()
                        .add((slot_off + j) * ctx.mid_grps + task.mg)
                        .write(mb_val[0]);
                }
            }
            ctx.expert_rem[task.ag].0.fetch_sub(1, Ordering::Release);
        }
    }
}

fn run_pass2_dn(ctx: &GroupedWorkerCtx<'_>, tid: usize, barrier: &ExpertBarrier<'_>) {
    let (tb, te, chunk_cols) = tile_range_for_tid(ctx.dn_tiles, ctx.nt, tid);
    if tb >= te {
        return;
    }
    let (num_tokens, hidden, inter) = (ctx.req.num_tokens, ctx.req.hidden, ctx.req.inter);
    // SAFETY: `[tid * tid_y_floats .. tid * tid_y_floats + num_tokens * chunk_cols]` is unique to `tid`.
    let y_tile = unsafe {
        std::slice::from_raw_parts_mut(
            ctx.tls_p.ptr().add(tid * ctx.tid_y_floats),
            num_tokens * chunk_cols,
        )
    };
    if !ctx.single_tok_per_group {
        y_tile.fill(0.0);
    }
    let (mut m_ptrs, mut mb_ptrs) = ([&[][..]; 8], [&[][..]; 8]);
    let chunk_tiles = te - tb;

    // Deterministic Pass 2 in `active_groups` order (bit-identical between `1T` and `NT`).
    for (ag, rem) in ctx.expert_rem.iter().enumerate() {
        if !barrier.wait(&rem.0) {
            return;
        }
        let (expert, tok_ids, route_wts) = ctx.req.groups.get(ctx.active_groups[ag]);
        let slot_off = ctx.group_slot_off[ag];
        let cnt = tok_ids.len();
        // SAFETY: `expert_rem[ag] == 0` with Acquire guarantees all Pass 1 writes to this
        // expert's `[slot_off .. slot_off + cnt]` slices in `mid_f32` and `mid_bias` happened-before.
        let m_base = unsafe {
            std::slice::from_raw_parts(ctx.mid_p.ptr().add(slot_off * inter), cnt * inter)
        };
        // SAFETY: Same Acquire synchronization guarantees `mid_bias[slot_off * mid_grps..]` is fully initialized and read-only here.
        let mb_base = unsafe {
            std::slice::from_raw_parts(
                ctx.midb_p.ptr().add(slot_off * ctx.mid_grps),
                cnt * ctx.mid_grps,
            )
        };
        let w = TileWeights {
            qw: &expert.down_qw[tb * ctx.dn_qw_s..],
            sc: &expert.down_sc[tb * ctx.dn_sc_s..],
        };
        let acc = !ctx.single_tok_per_group || ag > 0;
        let mut base = 0usize;
        while base < cnt {
            let bn = 8.min(cnt - base);
            for j in 0..bn {
                let s = base + j;
                m_ptrs[j] = &m_base[s * inter..(s + 1) * inter];
                mb_ptrs[j] = &mb_base[s * ctx.mid_grps..(s + 1) * ctx.mid_grps];
            }
            run_dn_batch(
                ctx.dn_isa,
                ctx.dn,
                BatchX {
                    rows: &m_ptrs[..bn],
                    bias: &mb_ptrs[..bn],
                },
                w,
                DownAccum {
                    token_indices: &tok_ids[base..base + bn],
                    route_weights: &route_wts[base..base + bn],
                    y: y_tile,
                    hidden: chunk_cols,
                    acc,
                },
                TileRange {
                    begin: 0,
                    end: chunk_tiles,
                    k: inter,
                },
            );
            base += bn;
        }
    }
    let col_off = tb * 16;
    for t in 0..num_tokens {
        let src = &y_tile[t * chunk_cols..(t + 1) * chunk_cols];
        // SAFETY: `[t * hidden + col_off .. t * hidden + col_off + chunk_cols]` is strictly disjoint across `tid`s.
        let dst = unsafe {
            std::slice::from_raw_parts_mut(ctx.y16_p.ptr().add(t * hidden + col_off), chunk_cols)
        };
        convert_f32_to_f16(src, dst);
    }
}

fn select_projections(
    active_groups: &mut [usize],
    req: GroupedEvalReq<'_>,
) -> (Projection, Projection) {
    // Verification must sum in caller order. A rejected row can change
    // group sizes, so only reorder the independent gate/up tasks below.
    if matches!(req.groups, GroupList::Prefill(_))
        || (matches!(req.groups, GroupList::Relu2(_)) && req.num_tokens > 8)
    {
        active_groups.sort_unstable_by(|&a, &b| {
            req.groups
                .get(b)
                .1
                .len()
                .cmp(&req.groups.get(a).1.len())
                .then_with(|| a.cmp(&b))
        });
        (
            Projection::Prefill(req.gu_fmt),
            Projection::Prefill(req.dn_fmt),
        )
    } else {
        (
            Projection::Decode(req.gu_fmt),
            Projection::Decode(req.dn_fmt),
        )
    }
}

pub(crate) fn eval_grouped_core(
    pool: &mut SpinPool,
    sc: &mut ScratchBuffers,
    (gu_isa, dn_isa): (CpuIsa, CpuIsa),
    req: GroupedEvalReq<'_>,
    y_out_f16: &mut [u16],
) -> Result<(), CpuMoeError> {
    let total_elems = req
        .num_tokens
        .checked_mul(req.hidden)
        .ok_or(CpuMoeError::InvalidArgument("num_tokens * hidden overflow"))?;
    if req.groups.len() == 0 {
        y_out_f16[..total_elems].fill(0);
        return Ok(());
    }
    let total_slots = collect_active_groups(sc, &req)?;
    if sc.active_groups.is_empty() {
        y_out_f16[..total_elems].fill(0);
        return Ok(());
    }
    let shares_expert = total_slots > sc.active_groups.len();
    let single_tok_per_group = req.num_tokens == 1 && !shares_expert;
    let (gu, dn) = select_projections(&mut sc.active_groups, req);

    let _inference_guard = InferenceActiveGuard::acquire();
    let (x_grps, dn_grp) = (
        req.hidden / req.gu_fmt.group_size(),
        req.dn_fmt.group_size(),
    );
    let (mid_grps, tiles_per_mid_grp, dn_tiles) =
        (req.inter / dn_grp, dn_grp / 16, req.hidden / 16);
    let nt = pool.num_threads();
    let num_active = sc.active_groups.len();
    let tid_y_floats = req.num_tokens * req.hidden;
    ensure_zeroed(&mut sc.x_f32, req.num_tokens * req.hidden);
    ensure_zeroed(&mut sc.x_bias, req.num_tokens * x_grps);
    ensure_zeroed(&mut sc.mid_f32, total_slots * req.inter);
    ensure_zeroed(&mut sc.mid_bias, total_slots * mid_grps);
    ensure_zeroed(&mut sc.tls_y_tile, nt * tid_y_floats);
    ensure_expert_rem(&mut sc.expert_rem, num_active);

    let deferred_mid_bias = build_gu_lpt_schedule(
        sc,
        req.groups,
        nt,
        mid_grps,
        tiles_per_mid_grp,
        shares_expert,
    );

    for t in 0..req.num_tokens {
        prepare_x_f32(
            gu_isa,
            req.gu_fmt,
            &req.x_f16[t * req.hidden..(t + 1) * req.hidden],
            &mut sc.x_f32[t * req.hidden..(t + 1) * req.hidden],
            &mut sc.x_bias[t * x_grps..(t + 1) * x_grps],
            req.hidden,
        );
    }

    // Fused single-barrier Pass 1 + Pass 2:
    // - Pass 1 executes weighted LPT `(active_group, chunk, mid_grp)` tasks into disjoint slices
    //   of `mid_f32`/`mid_bias`, decrementing `expert_rem[ag]` with `Release` on each task.
    // - Pass 2 immediately begins column-tile-disjoint `down_proj` + FP32/FP16 store as each
    //   expert's `expert_rem[ag]` reaches 0, overlapping Pass 1 tail with Pass 2 head without a
    //   second `SpinPool::run` barrier.
    let ctx = GroupedWorkerCtx {
        req,
        gu_isa,
        dn_isa,
        gu,
        dn,
        nt,
        x_grps,
        dn_grp,
        mid_grps,
        dn_tiles,
        gu_qw_s: req.gu_fmt.qweight_tile_u32_stride(req.hidden),
        gu_sc_s: req.gu_fmt.scale_tile_f16_stride(req.hidden),
        dn_qw_s: req.dn_fmt.qweight_tile_u32_stride(req.inter),
        dn_sc_s: req.dn_fmt.scale_tile_f16_stride(req.inter),
        tid_y_floats,
        deferred_mid_bias,
        single_tok_per_group,
        x_f32: &sc.x_f32,
        x_bias: &sc.x_bias,
        active_groups: &sc.active_groups,
        group_slot_off: &sc.group_slot_off,
        gu_lpt_tasks: &sc.gu_lpt_tasks,
        gu_lpt_offsets: &sc.gu_lpt_offsets,
        expert_rem: &sc.expert_rem[..num_active],
        mid_p: SyncMutPtr::new(sc.mid_f32.as_mut_ptr()),
        midb_p: SyncMutPtr::new(sc.mid_bias.as_mut_ptr()),
        tls_p: SyncMutPtr::new(sc.tls_y_tile.as_mut_ptr()),
        y16_p: SyncMutPtr::new(y_out_f16.as_mut_ptr()),
    };
    ExpertBarrier::run(pool, |tid, barrier| {
        run_pass1_gu(&ctx, tid);
        run_pass2_dn(&ctx, tid, barrier);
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

#[cfg(test)]
mod tests {
    use super::{AtomicUsize, ExpertBarrier, Ordering, SpinPool};
    use crate::engine::CpuMoeEngine;
    use crate::types::{CpuExpertBatchGroup, CpuExpertView, CpuIsa, MoeWeightFormat};
    use std::panic::{catch_unwind, AssertUnwindSafe};
    use xedeek_core::quant::f32_to_f16_bits;

    #[test]
    fn producer_panic_aborts_waiter_without_publishing_partial_tiles() {
        let topology = xedeek_sys::CpuTopology {
            physical_cores: 2,
            l3_domain_sizes: vec![2],
            cpu_order: Vec::new(),
        };
        let mut pool = SpinPool::with_topology(2, &topology);
        let remaining = AtomicUsize::new(1);
        let (tx, rx) = std::sync::mpsc::channel();
        let failure = catch_unwind(AssertUnwindSafe(|| {
            ExpertBarrier::run(&mut pool, |tid, barrier| {
                assert_eq!(tid, 0, "worker failed during gate/up");
                tx.send(barrier.wait(&remaining)).unwrap();
            });
        }));
        assert!(failure.is_err());
        assert!(!rx.try_recv().unwrap());
        assert_eq!(remaining.load(Ordering::Relaxed), 1);
    }

    #[test]
    fn grouped_sub_split_deferred_mid_bias_is_bit_identical_between_1t_and_6t_avx2() {
        const H: usize = 256;
        const I: usize = 256;
        let fmt = MoeWeightFormat::W4A16G128;
        let gu_qw = vec![0x3579_2468u32; fmt.qweight_u32_count(2 * I, H)];
        let gu_sc = vec![f32_to_f16_bits(0.03); fmt.scale_f16_count(2 * I, H)];
        let dn_qw = vec![0x8642_9753u32; fmt.qweight_u32_count(H, I)];
        let dn_sc = vec![f32_to_f16_bits(0.025); fmt.scale_f16_count(H, I)];
        let view = CpuExpertView {
            gate_up_qw: &gu_qw,
            gate_up_sc: &gu_sc,
            down_qw: &dn_qw,
            down_sc: &dn_sc,
        };
        let x_f16 = vec![f32_to_f16_bits(0.125); 3 * H];
        let groups = [
            CpuExpertBatchGroup {
                expert: view,
                num_tokens: 2,
                token_indices: [0, 2, 0, 0, 0, 0, 0, 0],
                route_weights: [0.6, 0.4, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            },
            CpuExpertBatchGroup {
                expert: view,
                num_tokens: 1,
                token_indices: [1, 0, 0, 0, 0, 0, 0, 0],
                route_weights: [0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            },
        ];
        // 2 cold experts x 2 mid_grps = 4 raw tasks < 6T -> triggers `sub_splits = 4` + deferred `mid_bias`.
        let eng_1t = CpuMoeEngine::with_isa(1, CpuIsa::Avx2);
        let eng_6t = CpuMoeEngine::with_isa(6, CpuIsa::Avx2);
        let mut y_1t = vec![0u16; 3 * H];
        let mut y_6t = vec![0u16; 3 * H];
        eng_1t
            .eval_cold_experts_batch_f16(fmt, fmt, &x_f16, 3, &groups, H, I, &mut y_1t)
            .unwrap();
        eng_6t
            .eval_cold_experts_batch_f16(fmt, fmt, &x_f16, 3, &groups, H, I, &mut y_6t)
            .unwrap();
        assert_eq!(y_6t, y_1t);
    }
}
