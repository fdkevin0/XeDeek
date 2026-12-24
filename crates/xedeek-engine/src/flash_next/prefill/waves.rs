//! Heterogeneous 2-bank ping-pong PCIe cold-expert streaming (`HeterogeneousMakespanPlanner`)
//! overlapped concurrently with Zen 4 AVX-512 sparse tail execution for both `M <= 512` and `LBL`.

use xedeek_core::ModelConfig;
use xedeek_l0::{
    DeviceArena, DeviceBuffer, Event, ImmediateList, KernelCatalog, L0Runtime, PinnedHostBuffer,
};

use super::{d2h_slice, h2d_slice, record_meta_pair, NO_WAIT};
use crate::causal_target::{ExpertByteLens, ExpertQuant};
use crate::flash_next::model_types::{
    DevSlice, HostColdLayerSource, HostLayerColdExperts, LoadedModel,
};
use crate::flash_next::moe_exec::PreparedColdPrefill;
use crate::flash_next::moe_packs::{
    moe_meta_addrs, GpuColdEntry, LblHostWorkspace, MoeMetaMut, PrefillMoeScratch,
    LBL_META_MAX_GROUPS, LBL_WINDOW_TOKENS, MAX_ROUTED_EXPERTS_CAP, PREFILL_META_GROUP_STRIDE,
    PREFILL_META_MAX_GROUPS, SIZEOF_LBL_MOE_WAVE_META, SIZEOF_PREFILL_MOE_META,
};
use crate::flash_next::prep::budget::{PREFILL_CHUNK_M, VRAM_ARENA_ALIGN};
use crate::linear_dispatch::{dispatch_moe_dn_grouped, dispatch_moe_gu_grouped};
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

fn partition_and_list_cold(
    model: &mut LoadedModel,
    ready_gpu_us: f64,
    min_gpu: usize,
) -> Result<(), EngineError> {
    let num_e = model.config.num_experts as usize;
    let exp_b = model.expert_lens.total_bytes();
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

struct ColdWaveGeom {
    total_m: usize,
    tok_step: usize,
    prior_init: bool,
    max_pairs: usize,
    mcfg: (usize, usize, usize),
    io: [DevSlice; 3],
}

struct WaveDmaSpec {
    bank_exp: usize,
    eb: [usize; 6],
    dsts: [DevSlice; 6],
    stage_stride: usize,
    pw: [u64; 6],
}

impl WaveDmaSpec {
    fn new(
        bank_exp: usize,
        lens: ExpertByteLens,
        ws: &crate::flash_next::model_types::WorkspaceSlices,
    ) -> Self {
        let pb = lens.as_bytes_array();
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
        Self {
            bank_exp,
            eb,
            dsts,
            stage_stride: eb.iter().sum(),
            pw: [
                dsts[0].addr,
                dsts[1].addr,
                dsts[2].addr,
                dsts[3].addr,
                dsts[5].addr,
                dsts[4].addr,
            ],
        }
    }
}

fn prepare_lbl_wave_geom(
    model: &mut LoadedModel,
    lbl_ws: &mut LblHostWorkspace,
    (win_m, cap, chunks, any_hot): (usize, usize, usize, bool),
    bank_exp: usize,
) -> Result<(ColdWaveGeom, DevSlice), EngineError> {
    let (h, top_k) = (
        model.config.hidden_size as usize,
        model.config.num_experts_per_tok as usize,
    );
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
    let geom = ColdWaveGeom {
        total_m: win_m,
        tok_step: (mwp / top_k.max(1)).clamp(1, cap),
        prior_init: any_hot,
        max_pairs: mwp,
        mcfg: (
            LBL_META_MAX_GROUPS,
            LBL_WINDOW_TOKENS,
            SIZEOF_LBL_MOE_WAVE_META,
        ),
        io: [base, base.offset_bytes(off_p), base.offset_bytes(io_b)],
    };
    Ok((geom, dm))
}

fn stage_and_dma_wave(
    host: &HostLayerColdExperts,
    lens: ExpertByteLens,
    lgs: (&[f32], &[f32]),
    wave: &[GpuColdEntry],
    (dma, sbase): (&WaveDmaSpec, usize),
    (stg, arena, copy_l, ev_dma): (
        &mut PinnedHostBuffer,
        &mut DeviceArena,
        &mut ImmediateList,
        &Event,
    ),
) -> Result<(), EngineError> {
    let mut offs = [0usize; 6];
    offs[0] = sbase * dma.stage_stride;
    for i in 1..6 {
        offs[i] = offs[i - 1] + dma.bank_exp * dma.eb[i - 1];
    }
    let st = stg.as_bytes_mut();
    for (i, ge) in wave.iter().enumerate() {
        let raws = host.view_raw_bytes(ge.eid, lens)?;
        let gg: &[u8] = if dma.eb[2] > 0 {
            bytemuck::cast_slice(&lgs.0[2 * ge.eid..2 * ge.eid + 2])
        } else {
            &[]
        };
        let dg_b = lgs.1.get(ge.eid).copied().unwrap_or(0.0).to_le_bytes();
        let dg = if dma.eb[4] > 0 { &dg_b[..] } else { &[] };
        for (p, src) in [raws[0], raws[1], gg, raws[2], dg, raws[3]]
            .into_iter()
            .enumerate()
        {
            if !src.is_empty() {
                let b = offs[p] + i * dma.eb[p];
                st[b..b + dma.eb[p]].copy_from_slice(src);
            }
        }
    }
    ev_dma.reset()?;
    let wn = wave.len();
    for p in 0..6 {
        if dma.eb[p] > 0 {
            let (d, sig) = (
                dma.dsts[p].offset_bytes(sbase * dma.eb[p]),
                (p == 5).then_some(ev_dma),
            );
            d.copy_h2d(arena, copy_l, stg, offs[p], wn * dma.eb[p], sig, NO_WAIT)?;
        }
    }
    Ok(())
}

fn find_wave_tok_hi(
    sc: &PrefillMoeScratch,
    wave: &[GpuColdEntry],
    cur: &[usize],
    (tok_lo, geom): (usize, &ColdWaveGeom),
    next_cur: &mut [usize],
    cand: &mut [usize],
) -> usize {
    let measure = |hi: usize, ends: &mut [usize]| {
        let (mut p, mut g) = (0, 0);
        for (i, ge) in wave.iter().enumerate() {
            let tk = sc.cold_tok_ids[ge.off + cur[i]..ge.off + ge.cnt].partition_point(|&t| t < hi);
            (ends[i], p, g) = (
                cur[i] + tk,
                p + tk,
                g + tk.div_ceil(PREFILL_META_GROUP_STRIDE),
            );
        }
        p <= geom.max_pairs && g <= geom.mcfg.0
    };
    if measure(geom.total_m, next_cur) {
        return geom.total_m;
    }
    let mut tok_hi = (tok_lo + geom.tok_step).min(geom.total_m);
    if !measure(tok_hi, cand) {
        tok_hi = tok_lo + 1;
        let _ = measure(tok_hi, cand);
    }
    loop {
        next_cur.copy_from_slice(cand);
        let try_hi = (tok_hi + geom.tok_step).min(geom.total_m);
        if tok_hi >= geom.total_m || !measure(try_hi, cand) {
            break;
        }
        tok_hi = try_hi;
    }
    tok_hi
}

fn pack_wave_sub_meta(
    sc: &PrefillMoeScratch,
    wave: &[GpuColdEntry],
    cur: &mut [usize],
    next_cur: &[usize],
    (sbase, tok_lo, sub_m, mcfg): (usize, usize, usize, (usize, usize, usize)),
    mb: &mut [u8],
) -> usize {
    let mut meta = MoeMetaMut::from_bytes_mut(mb, mcfg.0, mcfg.1, sub_m);
    let (mut wg, mut wp) = (0usize, 0i32);
    for (i, ge) in wave.iter().enumerate() {
        let (slot, pbeg, pend) = ((sbase + i) as i32, cur[i], next_cur[i]);
        for p in (pbeg..pend).step_by(PREFILL_META_GROUP_STRIDE) {
            let gc = (pend - p).min(PREFILL_META_GROUP_STRIDE);
            (meta.group_slots[wg], meta.group_tok_cnt[wg]) = (slot, gc as i32);
            let gb = wg * PREFILL_META_GROUP_STRIDE;
            for r in 0..gc {
                let idx = ge.off + p + r;
                let (tok, wt) = (sc.cold_tok_ids[idx] - tok_lo, sc.cold_wts[idx]);
                record_meta_pair(&mut meta, gb + r, tok, wp, wt);
                wp += 1;
            }
            wg += 1;
        }
        cur[i] = pend;
    }
    wg
}

struct GpuWaveLoopCtx<'a> {
    rt: &'a mut L0Runtime,
    arena: &'a mut DeviceArena,
    host: &'a HostLayerColdExperts,
    lens: ExpertByteLens,
    lgs: (&'a [f32], &'a [f32]),
    sc: &'a PrefillMoeScratch,
    stg: &'a mut PinnedHostBuffer,
    ev_dma: &'a [Event; 2],
    ev_wc: &'a [Event; 2],
    ev_wm: &'a [Event; 2],
    mctx: &'a MoeLaunchCtx<'a>,
    dma: &'a WaveDmaSpec,
    geom: &'a ColdWaveGeom,
    d_meta: &'a mut MetaDst<'a>,
    h_meta: &'a mut [PinnedHostBuffer; 2],
    h: usize,
}

fn dispatch_wave_sub_chunk(
    g: &mut GpuWaveLoopCtx<'_>,
    (tok_lo, sub_m, wg): (usize, usize, usize),
    (pbk, mbk): (usize, usize),
    (prior_w, need_dep): (bool, bool),
    meta_used: &mut [bool; 2],
) -> Result<(), EngineError> {
    let cl = g.rt.compute()?;
    let (x_src, y_dst) = (
        g.geom.io[0].offset_bytes(tok_lo * g.h * 2),
        g.geom.io[2].offset_bytes(tok_lo * g.h * 2),
    );
    let dep: &[&Event] = if need_dep { &[&g.ev_dma[pbk]] } else { NO_WAIT };
    if wg == 0 {
        if !prior_w {
            let (sl, off, nb) = (
                g.arena.slab_mut(y_dst.alloc.slab_idx)?,
                y_dst.alloc.offset + y_dst.inner_off,
                sub_m * g.h * 2,
            );
            cl.fill_zero_at(sl, off, nb, None, dep)?;
        } else if !dep.is_empty() {
            cl.barrier(None, dep)?;
        }
        return Ok(());
    }
    g.ev_wm[mbk].reset()?;
    let (hm, len, sig) = (&g.h_meta[mbk], g.geom.mcfg.2, Some(&g.ev_wm[mbk]));
    let m_addr = match g.d_meta {
        MetaDst::Buf(b) => {
            cl.copy_h2d(b, hm, len, sig, dep)?;
            b.device_addr()
        }
        MetaDst::Slice(s) => {
            s.copy_h2d(g.arena, cl, hm, 0, len, sig, dep)?;
            s.addr
        }
    };
    meta_used[mbk] = true;
    let (mio, meta, cnt) = (
        [x_src.addr, g.geom.io[1].addr, y_dst.addr],
        (m_addr, g.geom.mcfg.0, g.geom.mcfg.1),
        (sub_m as i32, wg as i32, prior_w),
    );
    dispatch_grouped_moe(g.mctx, cl, g.dma.pw, mio, meta, cnt)
}

fn run_gpu_cold_waves(
    g: &mut GpuWaveLoopCtx<'_>,
    x_buf: &PinnedHostBuffer,
    hot_buf: Option<&mut PinnedHostBuffer>,
    row_b: usize,
) -> Result<(), EngineError> {
    if let Some(ref hb) = hot_buf {
        let cl = g.rt.compute()?;
        h2d_slice(g.arena, cl, g.geom.io[0], x_buf, 0, row_b)?;
        if g.geom.prior_init {
            h2d_slice(g.arena, cl, g.geom.io[2], hb, 0, row_b)?;
        }
    }
    let (mut pcie_used, mut meta_used, mut meta_cur) = ([false, false], [false, false], 0usize);

    for (wi, wave) in g.sc.gpu_cold_list.chunks(g.dma.bank_exp).enumerate() {
        let pbk = wi & 1;
        if pcie_used[pbk] {
            g.ev_wc[pbk].wait()?;
        }
        let sbase = pbk * g.dma.bank_exp;
        let copy_l = g.rt.copy()?;
        stage_and_dma_wave(
            g.host,
            g.lens,
            g.lgs,
            wave,
            (g.dma, sbase),
            (g.stg, g.arena, copy_l, &g.ev_dma[pbk]),
        )?;
        let (mut cur, mut next_cur, mut cand) = (
            vec![0usize; wave.len()],
            vec![0usize; wave.len()],
            vec![0usize; wave.len()],
        );
        let (prior_w, mut need_dep, mut tok_lo) = (wi > 0 || g.geom.prior_init, true, 0usize);
        while tok_lo < g.geom.total_m {
            let tok_hi =
                find_wave_tok_hi(g.sc, wave, &cur, (tok_lo, g.geom), &mut next_cur, &mut cand);
            let (sub_m, mbk) = (tok_hi - tok_lo, meta_cur & 1);
            meta_cur += 1;
            if meta_used[mbk] {
                g.ev_wm[mbk].wait()?;
            }
            let mb = &mut g.h_meta[mbk].as_bytes_mut()[..g.geom.mcfg.2];
            let wg = pack_wave_sub_meta(
                g.sc,
                wave,
                &mut cur,
                &next_cur,
                (sbase, tok_lo, sub_m, g.geom.mcfg),
                mb,
            );
            dispatch_wave_sub_chunk(
                g,
                (tok_lo, sub_m, wg),
                (pbk, mbk),
                (prior_w, need_dep),
                &mut meta_used,
            )?;
            need_dep = false;
            tok_lo = tok_hi;
        }
        g.ev_wc[pbk].reset()?;
        g.rt.compute()?.barrier(Some(&g.ev_wc[pbk]), NO_WAIT)?;
        pcie_used[pbk] = true;
    }
    if let Some(hb) = hot_buf {
        let cl = g.rt.compute()?;
        d2h_slice(g.arena, cl, g.geom.io[2], hb, 0, row_b)?;
        cl.synchronize()?;
    }
    for (u, ev) in meta_used.into_iter().zip(g.ev_wm) {
        if u {
            ev.wait()?;
        }
    }
    Ok(())
}

fn prepare_chunk_wave_geom(
    model: &mut LoadedModel,
    m: usize,
    prior: bool,
    ready_us: f64,
) -> Result<ColdWaveGeom, EngineError> {
    partition_and_list_cold(model, ready_us, 1)?;
    Ok(ColdWaveGeom {
        total_m: m,
        tok_step: PREFILL_CHUNK_M,
        prior_init: prior,
        max_pairs: usize::MAX,
        mcfg: (
            PREFILL_META_MAX_GROUPS,
            PREFILL_CHUNK_M,
            SIZEOF_PREFILL_MOE_META,
        ),
        io: [model.ws.norm, model.ws.moe_pair_out, model.ws.moe_out],
    })
}

fn build_cpu_cold_prefill<'a>(
    source: &'a HostColdLayerSource<'a>,
    spec: crate::flash_next::moe_exec::ColdMoeSpec,
    sc: &'a PrefillMoeScratch,
    num_e: usize,
) -> Result<PreparedColdPrefill<'a>, EngineError> {
    PreparedColdPrefill::build(
        source,
        spec,
        (0..num_e)
            .filter(|&e| sc.cold_cnt[e] > 0 && sc.gpu_cold_mask[e] == 0)
            .map(|e| {
                let (o, c) = (sc.cold_off[e] as usize, sc.cold_cnt[e] as usize);
                (e, &sc.cold_tok_ids[o..o + c], &sc.cold_wts[o..o + c])
            }),
    )
}

/// Partitions cold experts and executes concurrent CPU sparse-tail + 2-bank PCIe wave streaming.
pub(super) fn run_cold_waves(
    model: &mut LoadedModel,
    layer: usize,
    mode: ColdWaveMode<'_>,
) -> Result<(bool, bool), EngineError> {
    let (h, num_e) = (
        model.config.hidden_size as usize,
        model.config.num_experts as usize,
    );
    let bank_exp = (model.pcie_miss_cap / 2).max(1);
    let (lens, spec) = (model.expert_lens, model.cold_moe_spec());

    let (geom, mut d_meta, x_buf, y_buf, hot_buf, h_meta) = match mode {
        ColdWaveMode::Chunk(m, prior, ready_us) => {
            let geom = prepare_chunk_wave_geom(model, m, prior, ready_us)?;
            (
                geom,
                MetaDst::Buf(&mut model.d_prefill_moe_meta),
                &model.h_x_norm,
                &mut model.h_y_cpu,
                None,
                &mut model.h_wave_meta,
            )
        }
        ColdWaveMode::Lbl(lbl_ws, win_m, cap, chunks, any_hot) => {
            let (geom, dm) =
                prepare_lbl_wave_geom(model, lbl_ws, (win_m, cap, chunks, any_hot), bank_exp)?;
            (
                geom,
                MetaDst::Slice(dm),
                &lbl_ws.x_norm,
                &mut lbl_ws.y_cpu,
                Some(&mut lbl_ws.hot_out),
                &mut lbl_ws.h_wave_meta,
            )
        }
    };

    let Some(host) = model.expert_banks[layer].host() else {
        return Ok((false, false));
    };
    let (cpu, rt, arena, ws) = (
        &model.cpu_engine,
        &mut model.runtime,
        &mut model.workspace_arena,
        &model.ws,
    );
    let sc = &model.moe_scratch;
    let lgs = (
        &model.layer_experts_gu_gs[layer][..],
        &model.layer_experts_dn_gs[layer][..],
    );
    let mctx = MoeLaunchCtx::new(
        &model.catalog,
        &model.config,
        (model.gu_quant, model.dn_quant),
        ws.moe_mid.addr,
    );
    let source = HostColdLayerSource::new(host, lens, lgs.0, lgs.1);
    let cpu_g = build_cpu_cold_prefill(&source, spec, sc, num_e)?;
    let (has_cpu, row_b) = (!cpu_g.is_empty(), geom.total_m * h * 2);
    let x_u16: &[u16] = bytemuck::cast_slice(&x_buf.as_bytes()[..row_b]);
    let y_u16: &mut [u16] = bytemuck::cast_slice_mut(&mut y_buf.as_bytes_mut()[..row_b]);
    if sc.gpu_cold_list.is_empty() {
        cpu_g.eval(cpu, spec, geom.total_m, x_u16, y_u16)?;
        return Ok((false, has_cpu));
    }

    let dma = WaveDmaSpec::new(bank_exp, lens, ws);
    let (mut cpu_res, mut gpu_res) = (Ok(()), Ok(()));
    let mut gctx = GpuWaveLoopCtx {
        rt,
        arena,
        host,
        lens,
        lgs,
        sc,
        stg: &mut model.h_pcie_stage,
        ev_dma: &model.ev_dma,
        ev_wc: &model.ev_wave_compute,
        ev_wm: &model.ev_wave_meta,
        mctx: &mctx,
        dma: &dma,
        geom: &geom,
        d_meta: &mut d_meta,
        h_meta,
        h,
    };
    std::thread::scope(|s| {
        let cpu_h = has_cpu.then(|| s.spawn(|| cpu_g.eval(cpu, spec, geom.total_m, x_u16, y_u16)));
        gpu_res = run_gpu_cold_waves(&mut gctx, x_buf, hot_buf, row_b);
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
