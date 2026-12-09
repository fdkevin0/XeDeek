//! Heterogeneous 2-bank ping-pong PCIe cold-expert streaming (`HeterogeneousMakespanPlanner`)
//! overlapped concurrently with Zen 4 AVX-512 sparse tail execution for both `M <= 512` and `LBL`.

use xedeek_core::ModelConfig;
use xedeek_cpu_moe::{CpuExpertPrefillGroup, CpuMoeEngine, MoeWeightFormat};
use xedeek_l0::{DeviceBuffer, Event, ImmediateList, KernelCatalog};

use super::{d2h_slice, h2d_slice, record_meta_pair, NO_WAIT};
use crate::causal_target::{
    eval_cold_nvfp4_experts_f16, expert_quant_cpu_moe_fmt, ExpertQuant, Nvfp4ColdExpertGroup,
};
use crate::flash_next::model_types::{DevSlice, HostLayerColdExperts, LoadedModel};
use crate::flash_next::moe_packs::{
    moe_meta_addrs, GpuColdEntry, LblHostWorkspace, MoeMetaMut, PrefillMoeScratch,
    LBL_META_MAX_GROUPS, LBL_WINDOW_TOKENS, MAX_ROUTED_EXPERTS_CAP, PREFILL_META_GROUP_STRIDE,
    PREFILL_META_MAX_GROUPS, SIZEOF_LBL_MOE_WAVE_META, SIZEOF_PREFILL_MOE_META,
};
use crate::flash_next::prep::budget::{PREFILL_CHUNK_M, VRAM_ARENA_ALIGN};
use crate::lm_head::{dispatch_moe_dn_grouped, dispatch_moe_gu_grouped};
use crate::policy::{
    BranchReadyUs, CostCurve, DeviceTopologyProfile, ExpertStorage, ExpertWork,
    HeterogeneousMakespanPlanner, Placement,
};
use crate::EngineError;

#[inline]
pub(super) const fn align256(n: usize) -> usize {
    (n + VRAM_ARENA_ALIGN - 1) & !(VRAM_ARENA_ALIGN - 1)
}

pub(super) struct MoeLaunchCtx<'a> {
    cat: &'a KernelCatalog,
    gu_q: ExpertQuant,
    dn_q: ExpertQuant,
    h: i32,
    inter: i32,
    caps: (f32, f32),
    d_mid: u64,
}

impl<'a> MoeLaunchCtx<'a> {
    pub(super) fn new(
        cat: &'a KernelCatalog,
        cfg: &ModelConfig,
        q: (ExpertQuant, ExpertQuant),
        d_mid: u64,
    ) -> Self {
        Self {
            cat,
            gu_q: q.0,
            dn_q: q.1,
            h: cfg.hidden_size as i32,
            inter: cfg.moe_intermediate_size as i32,
            caps: (cfg.swiglu_gate_cap, cfg.swiglu_up_cap),
            d_mid,
        }
    }
}

/// Dispatches grouped Gate+Up SwiGLU and Down GEMM + scatter-reduce for hot or PCIe cold experts.
pub(super) fn dispatch_grouped_moe(
    c: &MoeLaunchCtx<'_>,
    l: &mut ImmediateList,
    w: [u64; 6],
    io: [u64; 3],
    meta: (u64, usize, usize),
    counts: (i32, i32, bool),
) -> Result<(), EngineError> {
    let a = moe_meta_addrs(meta.0, meta.1, meta.2);
    let (m, ng, accum) = counts;
    let ([w0, w1, w2, w3, w4, w5], [x, po, y]) = (w, io);
    let (cat, gq, dq, h, inter, (gc, uc), mid) =
        (c.cat, c.gu_q, c.dn_q, c.h, c.inter, c.caps, c.d_mid);
    let (sl, cn, ti, pi, wt, hc, hp) = (a.slots, a.cnt, a.tids, a.pids, a.wts, a.hcnt, a.hpids);
    let (mk, acc) = (MAX_ROUTED_EXPERTS_CAP as i32, accum.then_some(y));
    dispatch_moe_gu_grouped(
        cat, l, gq, x, w0, w1, w2, sl, cn, ti, pi, mid, ng, inter, h, gc, uc,
    )?;
    Ok(dispatch_moe_dn_grouped(
        cat, l, dq, mid, w3, w4, w5, sl, cn, pi, wt, hc, hp, po, y, m, mk, ng, h, inter, acc,
    )?)
}

pub(super) enum ColdWaveMode<'a> {
    Chunk(usize, bool, f64),
    Lbl(&'a mut LblHostWorkspace, usize, usize, usize, bool),
}

enum MetaDst<'a> {
    Buf(&'a mut DeviceBuffer),
    Slice(DevSlice),
}

enum ColdCpuGroups<'a> {
    None,
    Nvfp4(Vec<Nvfp4ColdExpertGroup<'a>>),
    Cpu(
        MoeWeightFormat,
        MoeWeightFormat,
        Vec<CpuExpertPrefillGroup<'a>>,
    ),
}

impl<'a> ColdCpuGroups<'a> {
    fn build(
        sc: &'a PrefillMoeScratch,
        host: &'a HostLayerColdExperts,
        num_e: usize,
        q: (ExpertQuant, ExpertQuant),
        pb: [usize; 4],
        gs: (&[f32], &[f32]),
    ) -> Result<Self, EngineError> {
        let active: Vec<usize> = (0..num_e)
            .filter(|&e| sc.cold_cnt[e] > 0 && sc.gpu_cold_mask[e] == 0)
            .collect();
        if active.is_empty() {
            return Ok(Self::None);
        }
        let (q0, s0, q1, s1) = (pb[0] / 4, pb[1], pb[2] / 4, pb[3]);
        let tw = |e: usize| {
            let (o, c) = (sc.cold_off[e] as usize, sc.cold_cnt[e] as usize);
            (&sc.cold_tok_ids[o..o + c], &sc.cold_wts[o..o + c])
        };
        if q == (ExpertQuant::Nvfp4G16, ExpertQuant::Nvfp4G16) {
            let g = active
                .into_iter()
                .map(|e| {
                    let (token_indices, route_weights) = tw(e);
                    let (g0, g1, g2) = (gs.0[2 * e], gs.0[2 * e + 1], gs.1[e]);
                    let expert = host.view_nvfp4(e, q0, s0, q1, s1, g0, g1, g2)?;
                    Ok(Nvfp4ColdExpertGroup {
                        expert,
                        token_indices,
                        route_weights,
                    })
                })
                .collect::<Result<Vec<_>, EngineError>>()?;
            return Ok(Self::Nvfp4(g));
        }
        let (Some(gf), Some(df)) = (expert_quant_cpu_moe_fmt(q.0), expert_quant_cpu_moe_fmt(q.1))
        else {
            return Err(EngineError::Runtime(format!(
                "unsupported mixed NVFP4/non-NVFP4 CPU cold expert formats ({:?}, {:?})",
                q.0, q.1
            )));
        };
        let g = active
            .into_iter()
            .map(|e| {
                let (token_indices, route_weights) = tw(e);
                let expert = host.view(e, q0, s0 / 2, q1, s1 / 2)?;
                Ok(CpuExpertPrefillGroup {
                    expert,
                    token_indices,
                    route_weights,
                })
            })
            .collect::<Result<Vec<_>, EngineError>>()?;
        Ok(Self::Cpu(gf, df, g))
    }

    fn eval(
        &self,
        cpu: &CpuMoeEngine,
        x: &[u16],
        y: &mut [u16],
        d: (usize, usize, usize),
        caps: (f32, f32),
    ) -> Result<(), EngineError> {
        let ((m, h, i), (gc, uc)) = (d, caps);
        match self {
            Self::None => Ok(()),
            Self::Nvfp4(g) => eval_cold_nvfp4_experts_f16(x, m, g, h, i, gc, uc, y),
            Self::Cpu(gf, df, g) => {
                Ok(cpu.eval_cold_experts_prefill_f16(*gf, *df, x, m, g, h, i, y)?)
            }
        }
    }
}

fn partition_and_list_cold(
    model: &mut LoadedModel,
    ready_gpu_us: f64,
    min_gpu: usize,
) -> Result<(), EngineError> {
    let num_e = model.config.num_experts as usize;
    let exp_b = model.gu_qw_u32 * 4 + model.gu_sc_bytes + model.dn_qw_u32 * 4 + model.dn_sc_bytes;
    let stride = exp_b
        + usize::from(model.ws.pcie_gu_gs.addr != 0) * 8
        + usize::from(model.ws.pcie_dn_gs.addr != 0) * 4;
    let sc = &mut model.moe_scratch;
    sc.gpu_cold_mask[..num_e].fill(0);
    sc.gpu_cold_list.clear();

    let can_stream = model.ws.pcie_gu_qw.addr != 0
        && model.pcie_miss_cap >= 2
        && exp_b > 0
        && model.h_pcie_stage.len() >= model.pcie_miss_cap * stride;
    let ov = std::env::var("XEDEEK_PREFILL_GPU_MIN_TOKS")
        .ok()
        .and_then(|s| s.trim().parse::<i32>().ok())
        .unwrap_or(-1);
    if can_stream && ov != 0 && num_e > 0 {
        if ov > 0 {
            for e in 0..num_e {
                sc.gpu_cold_mask[e] = u8::from(sc.cold_cnt[e] >= ov);
            }
        } else {
            sc.works.clear();
            sc.works.extend(
                (0..num_e)
                    .filter(|&e| sc.cold_cnt[e] > 0)
                    .map(|e| ExpertWork {
                        expert_id: e as u32,
                        routed_tokens: sc.cold_cnt[e],
                        packed_bytes: exp_b,
                        storage: ExpertStorage::PinnedHost,
                    }),
            );
            if !sc.works.is_empty() {
                sc.placements.resize(sc.works.len(), Placement::Cpu);
                let mut prof = DeviceTopologyProfile::a770_7500f_prefill(
                    exp_b,
                    (model.pcie_miss_cap / 2).max(1),
                );
                prof.costs.cpu_kernel = CostCurve {
                    intercept: 35.0,
                    slope: 9.0,
                    knee: 16.0,
                    tail_slope: 11.0,
                };
                prof.costs.mmap_stage = CostCurve::linear(110.0);
                prof.costs.h2d = CostCurve::linear(125.0);
                prof.costs.cpu_dma_overlap = CostCurve::linear(0.15);
                let ready = BranchReadyUs {
                    cpu: 0.0,
                    gpu: ready_gpu_us.max(0.0),
                    copy: 0.0,
                };
                HeterogeneousMakespanPlanner::plan(&prof, &sc.works, ready, &mut sc.placements)?;
                let n_gpu = sc
                    .placements
                    .iter()
                    .filter(|&&p| p == Placement::Gpu)
                    .count();
                if n_gpu >= min_gpu.max(1) {
                    for (w, &p) in sc.works.iter().zip(&sc.placements) {
                        sc.gpu_cold_mask[w.expert_id as usize] = u8::from(p == Placement::Gpu);
                    }
                }
            }
        }
    }
    sc.gpu_cold_list.extend(
        (0..num_e)
            .filter(|&e| sc.cold_cnt[e] > 0 && sc.gpu_cold_mask[e] != 0)
            .map(|e| GpuColdEntry {
                eid: e,
                off: sc.cold_off[e] as usize,
                cnt: sc.cold_cnt[e] as usize,
            }),
    );
    Ok(())
}

/// Partitions cold experts and executes concurrent CPU sparse-tail + 2-bank PCIe wave streaming.
pub(super) fn run_cold_waves(
    model: &mut LoadedModel,
    layer: usize,
    mode: ColdWaveMode<'_>,
) -> Result<(bool, bool), EngineError> {
    let (h, inter, top_k, num_e) = (
        model.config.hidden_size as usize,
        model.config.moe_intermediate_size as usize,
        model.config.num_experts_per_tok as usize,
        model.config.num_experts as usize,
    );
    let bank_exp = (model.pcie_miss_cap / 2).max(1);
    let pb = [
        model.gu_qw_u32 * 4,
        model.gu_sc_bytes,
        model.dn_qw_u32 * 4,
        model.dn_sc_bytes,
    ];

    let (
        (total_m, tok_step, prior_init, max_pairs, mcfg),
        (io, mut d_meta),
        (x_buf, y_buf, mut hot_buf, h_meta),
    ) = match mode {
        ColdWaveMode::Chunk(m, prior, ready_us) => {
            partition_and_list_cold(model, ready_us, 1)?;
            let mc = (
                PREFILL_META_MAX_GROUPS,
                PREFILL_CHUNK_M,
                SIZEOF_PREFILL_MOE_META,
            );
            let io = [model.ws.norm, model.ws.moe_pair_out, model.ws.moe_out];
            (
                (m, PREFILL_CHUNK_M, prior, usize::MAX, mc),
                (io, MetaDst::Buf(&mut model.d_prefill_moe_meta)),
                (
                    &model.h_x_norm,
                    &mut model.h_y_cpu,
                    None,
                    &mut model.h_wave_meta,
                ),
            )
        }
        ColdWaveMode::Lbl(lbl_ws, win_m, cap, chunks, any_hot) => {
            let io_us = (2.0 + f64::from(u8::from(any_hot))) * ((win_m * h * 2) as f64) / 22950.0;
            partition_and_list_cold(model, io_us, bank_exp)?;
            if any_hot && !model.moe_scratch.gpu_cold_list.is_empty() {
                let hb = lbl_ws.hot_out.as_bytes_mut();
                for (c, &has) in lbl_ws.chunk_has_hot[..chunks].iter().enumerate() {
                    if !has {
                        let (co, cm) = (c * cap, (win_m - c * cap).min(cap));
                        hb[co * 2 * h..(co + cm) * 2 * h].fill(0);
                    }
                }
            }
            let (io_b, base) = (align256(win_m * h * 2), model.ws.moe_pair_out);
            let in_xhc = model.ws.x_hc.alloc.size >= SIZEOF_LBL_MOE_WAVE_META;
            let meta_pad = usize::from(!in_xhc) * align256(SIZEOF_LBL_MOE_WAVE_META);
            let off_p = 2 * io_b + meta_pad;
            let mut mwp = (cap * top_k)
                .min((base.alloc.size - off_p) / (h * 2))
                .min(LBL_META_MAX_GROUPS * PREFILL_META_GROUP_STRIDE);
            if mwp >= 16 {
                mwp &= !7;
            }
            let dm = if in_xhc {
                model.ws.x_hc
            } else {
                base.offset_bytes(2 * io_b)
            };
            let io = [base, base.offset_bytes(off_p), base.offset_bytes(io_b)];
            let mc = (
                LBL_META_MAX_GROUPS,
                LBL_WINDOW_TOKENS,
                SIZEOF_LBL_MOE_WAVE_META,
            );
            let bufs = (
                &lbl_ws.x_norm,
                &mut lbl_ws.y_cpu,
                Some(&mut lbl_ws.hot_out),
                &mut lbl_ws.h_wave_meta,
            );
            (
                (win_m, (mwp / top_k.max(1)).clamp(1, cap), any_hot, mwp, mc),
                (io, MetaDst::Slice(dm)),
                bufs,
            )
        }
    };

    let (cpu, rt, arena, ws) = (
        &model.cpu_engine,
        &mut model.runtime,
        &mut model.workspace_arena,
        model.ws,
    );
    let (host, sc, stg) = (
        &model.host_layers[layer],
        &model.moe_scratch,
        &mut model.h_pcie_stage,
    );
    let (ev_dma, ev_wc, ev_wm) = (&model.ev_dma, &model.ev_wave_compute, &model.ev_wave_meta);
    let lgs = (
        &model.layer_experts_gu_gs[layer][..],
        &model.layer_experts_dn_gs[layer][..],
    );
    let (q, caps) = (
        (model.gu_quant, model.dn_quant),
        (model.config.swiglu_gate_cap, model.config.swiglu_up_cap),
    );
    let mctx = MoeLaunchCtx::new(&model.catalog, &model.config, q, ws.moe_mid.addr);

    let cpu_g = ColdCpuGroups::build(sc, host, num_e, q, pb, lgs)?;
    let (has_cpu, row_b) = (!matches!(cpu_g, ColdCpuGroups::None), total_m * h * 2);
    let x_u16: &[u16] = bytemuck::cast_slice(&x_buf.as_bytes()[..row_b]);
    let y_u16: &mut [u16] = bytemuck::cast_slice_mut(&mut y_buf.as_bytes_mut()[..row_b]);
    if sc.gpu_cold_list.is_empty() {
        cpu_g.eval(cpu, x_u16, y_u16, (total_m, h, inter), caps)?;
        return Ok((false, has_cpu));
    }

    let (gu_gs_b, dn_gs_b) = (
        usize::from(ws.pcie_gu_gs.addr != 0) * 8,
        usize::from(ws.pcie_dn_gs.addr != 0) * 4,
    );
    let eb = [pb[0], pb[1], gu_gs_b, pb[2], dn_gs_b, pb[3]];
    let dsts = [
        ws.pcie_gu_qw,
        ws.pcie_gu_sc,
        ws.pcie_gu_gs,
        ws.pcie_dn_qw,
        ws.pcie_dn_gs,
        ws.pcie_dn_sc,
    ];
    let (stage_stride, pw) = (
        eb.iter().sum::<usize>(),
        [
            dsts[0].addr,
            dsts[1].addr,
            dsts[2].addr,
            dsts[3].addr,
            dsts[5].addr,
            dsts[4].addr,
        ],
    );
    let (mut cpu_res, mut gpu_res) = (Ok(()), Ok(()));

    std::thread::scope(|s| {
        let cpu_h =
            has_cpu.then(|| s.spawn(|| cpu_g.eval(cpu, x_u16, y_u16, (total_m, h, inter), caps)));
        gpu_res = (|| -> Result<(), EngineError> {
            if let Some(ref hb) = hot_buf {
                let cl = rt.compute()?;
                h2d_slice(arena, cl, io[0], x_buf, 0, row_b)?;
                if prior_init {
                    h2d_slice(arena, cl, io[2], hb, 0, row_b)?;
                }
            }
            let (mut pcie_used, mut meta_used, mut meta_cur) =
                ([false, false], [false, false], 0usize);

            for (wi, wave) in sc.gpu_cold_list.chunks(bank_exp).enumerate() {
                let pbk = wi & 1;
                if pcie_used[pbk] {
                    ev_wc[pbk].wait()?;
                }
                let (sbase, mut offs) = (pbk * bank_exp, [0usize; 6]);
                offs[0] = sbase * stage_stride;
                for i in 1..6 {
                    offs[i] = offs[i - 1] + bank_exp * eb[i - 1];
                }
                let st = stg.as_bytes_mut();
                for (i, ge) in wave.iter().enumerate() {
                    let raws = host.view_raw_bytes(ge.eid, pb[0], pb[1], pb[2], pb[3])?;
                    let gg: &[u8] = if gu_gs_b > 0 {
                        bytemuck::cast_slice(&lgs.0[2 * ge.eid..2 * ge.eid + 2])
                    } else {
                        &[]
                    };
                    let dg_b = lgs.1.get(ge.eid).copied().unwrap_or(0.0).to_le_bytes();
                    let dg = if dn_gs_b > 0 { &dg_b[..] } else { &[] };
                    for (p, src) in [raws[0], raws[1], gg, raws[2], dg, raws[3]]
                        .into_iter()
                        .enumerate()
                    {
                        if !src.is_empty() {
                            let b = offs[p] + i * eb[p];
                            st[b..b + eb[p]].copy_from_slice(src);
                        }
                    }
                }
                ev_dma[pbk].reset()?;
                let (copy_l, wn) = (rt.copy()?, wave.len());
                for p in 0..6 {
                    if eb[p] > 0 {
                        let (d, sig) = (
                            dsts[p].offset_bytes(sbase * eb[p]),
                            (p == 5).then_some(&ev_dma[pbk]),
                        );
                        d.copy_h2d(arena, copy_l, stg, offs[p], wn * eb[p], sig, NO_WAIT)?;
                    }
                }

                let (mut cur, mut next_cur, mut cand) =
                    (vec![0usize; wn], vec![0usize; wn], vec![0usize; wn]);
                let (prior_w, mut need_dep, mut tok_lo) = (wi > 0 || prior_init, true, 0usize);
                while tok_lo < total_m {
                    let measure = |hi: usize, ends: &mut [usize]| {
                        let (mut p, mut g) = (0, 0);
                        for (i, ge) in wave.iter().enumerate() {
                            let tk = sc.cold_tok_ids[ge.off + cur[i]..ge.off + ge.cnt]
                                .partition_point(|&t| t < hi);
                            (ends[i], p, g) = (
                                cur[i] + tk,
                                p + tk,
                                g + tk.div_ceil(PREFILL_META_GROUP_STRIDE),
                            );
                        }
                        p <= max_pairs && g <= mcfg.0
                    };
                    let mut tok_hi = total_m;
                    if !measure(total_m, &mut next_cur) {
                        tok_hi = (tok_lo + tok_step).min(total_m);
                        if !measure(tok_hi, &mut cand) {
                            tok_hi = tok_lo + 1;
                            let _ = measure(tok_hi, &mut cand);
                        }
                        loop {
                            next_cur.copy_from_slice(&cand);
                            let try_hi = (tok_hi + tok_step).min(total_m);
                            if tok_hi >= total_m || !measure(try_hi, &mut cand) {
                                break;
                            }
                            tok_hi = try_hi;
                        }
                    }

                    let (sub_m, mbk) = (tok_hi - tok_lo, meta_cur & 1);
                    meta_cur += 1;
                    if meta_used[mbk] {
                        ev_wm[mbk].wait()?;
                    }
                    let (mut wg, mut wp) = (0usize, 0i32);
                    {
                        let mb = &mut h_meta[mbk].as_bytes_mut()[..mcfg.2];
                        let mut meta = MoeMetaMut::from_bytes_mut(mb, mcfg.0, mcfg.1, sub_m);
                        for (i, ge) in wave.iter().enumerate() {
                            let (slot, pbeg, pend) = ((sbase + i) as i32, cur[i], next_cur[i]);
                            for p in (pbeg..pend).step_by(PREFILL_META_GROUP_STRIDE) {
                                let gc = (pend - p).min(PREFILL_META_GROUP_STRIDE);
                                (meta.group_slots[wg], meta.group_tok_cnt[wg]) = (slot, gc as i32);
                                let gb = wg * PREFILL_META_GROUP_STRIDE;
                                for r in 0..gc {
                                    let idx = ge.off + p + r;
                                    let (tok, wt) =
                                        (sc.cold_tok_ids[idx] - tok_lo, sc.cold_wts[idx]);
                                    record_meta_pair(&mut meta, gb + r, tok, wp, wt);
                                    wp += 1;
                                }
                                wg += 1;
                            }
                            cur[i] = pend;
                        }
                    }

                    let cl = rt.compute()?;
                    let (x_src, y_dst) = (
                        io[0].offset_bytes(tok_lo * h * 2),
                        io[2].offset_bytes(tok_lo * h * 2),
                    );
                    let dep: &[&Event] = if need_dep { &[&ev_dma[pbk]] } else { NO_WAIT };
                    need_dep = false;
                    if wg == 0 {
                        if !prior_w {
                            let (sl, off, nb) = (
                                arena.slab_mut(y_dst.alloc.slab_idx)?,
                                y_dst.alloc.offset + y_dst.inner_off,
                                sub_m * h * 2,
                            );
                            cl.fill_zero_at(sl, off, nb, None, dep)?;
                        } else if !dep.is_empty() {
                            cl.barrier(None, dep)?;
                        }
                    } else {
                        ev_wm[mbk].reset()?;
                        let (hm, len, sig) = (&h_meta[mbk], mcfg.2, Some(&ev_wm[mbk]));
                        let m_addr = match &mut d_meta {
                            MetaDst::Buf(b) => {
                                cl.copy_h2d(b, hm, len, sig, dep)?;
                                b.device_addr()
                            }
                            MetaDst::Slice(s) => {
                                s.copy_h2d(arena, cl, hm, 0, len, sig, dep)?;
                                s.addr
                            }
                        };
                        meta_used[mbk] = true;
                        let (mio, meta, cnt) = (
                            [x_src.addr, io[1].addr, y_dst.addr],
                            (m_addr, mcfg.0, mcfg.1),
                            (sub_m as i32, wg as i32, prior_w),
                        );
                        dispatch_grouped_moe(&mctx, cl, pw, mio, meta, cnt)?;
                    }
                    tok_lo = tok_hi;
                }
                ev_wc[pbk].reset()?;
                rt.compute()?.barrier(Some(&ev_wc[pbk]), NO_WAIT)?;
                pcie_used[pbk] = true;
            }
            if let Some(hb) = hot_buf.as_deref_mut() {
                let cl = rt.compute()?;
                d2h_slice(arena, cl, io[2], hb, 0, row_b)?;
                cl.synchronize()?;
            }
            for (u, ev) in meta_used.into_iter().zip(ev_wm) {
                if u {
                    ev.wait()?;
                }
            }
            Ok(())
        })();
        if let Some(ch) = cpu_h {
            cpu_res = ch
                .join()
                .unwrap_or_else(|_| Err(EngineError::Runtime("cpu cold worker panicked".into())));
        }
    });
    gpu_res?;
    cpu_res?;
    Ok((true, has_cpu))
}
