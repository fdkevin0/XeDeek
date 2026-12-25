//! Heterogeneous 2-bank ping-pong PCIe cold-expert streaming (`HeterogeneousMakespanPlanner`)
//! overlapped concurrently with Zen 4 AVX-512 sparse tail execution for both `M <= 512` and `LBL`.

use xedeek_core::ModelConfig;
use xedeek_l0::{
    DeviceArena, DeviceBuffer, Event, ImmediateList, KernelCatalog, L0Runtime, PinnedHostBuffer,
};

use super::{d2h_slice, h2d_slice, NO_WAIT};
use crate::causal_target::{ExpertByteLens, ExpertQuant};
use crate::flash_next::decode::moe::make_grouped_moe_dispatch;
use crate::flash_next::model_types::{
    DevSlice, HostColdLayerSource, HostLayerColdExperts, LblHostWorkspace, LoadedModel,
    WorkspaceSlices,
};
use crate::flash_next::prep::budget::VRAM_ARENA_ALIGN;
use crate::moe::{
    dispatch_grouped_moe_pair, GpuColdEntry, GroupedHotMeta, GroupedMoeIo, HotExpertAddrs,
    MoeMetaMut, PrefillMoeScratch, PreparedColdPrefill, LBL_META_MAX_GROUPS, LBL_WINDOW_TOKENS,
    PREFILL_CHUNK_M, PREFILL_META_GROUP_STRIDE, PREFILL_META_MAX_GROUPS, SIZEOF_LBL_MOE_WAVE_META,
    SIZEOF_PREFILL_MOE_META,
};
use crate::policy::{
    BranchReadyUs, CostCurve, DeviceTopologyProfile, ExpertStorage, ExpertWork,
    HeterogeneousMakespanPlanner, Placement,
};
use crate::EngineError;

#[inline]
pub(super) const fn align256(n: usize) -> usize {
    (n + VRAM_ARENA_ALIGN - 1) & !(VRAM_ARENA_ALIGN - 1)
}

pub(super) enum ColdWaveMode<'a> {
    Chunk(usize, bool, f64),
    Lbl(&'a mut LblHostWorkspace, usize, usize, usize, bool),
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
        && model.staging.h_pcie_stage.len() >= model.pcie_miss_cap * stride;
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
                if sc
                    .placements
                    .iter()
                    .filter(|&&p| p == Placement::Gpu)
                    .count()
                    >= min_gpu.max(1)
                {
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

fn stage_and_dma_wave(
    host: &HostLayerColdExperts,
    lens: ExpertByteLens,
    lgs: (&[f32], &[f32]),
    wave: &[GpuColdEntry],
    (bank_exp, eb, dsts, sbase): (usize, [usize; 6], [DevSlice; 6], usize),
    (stg, arena, copy_l, ev_dma): (
        &mut PinnedHostBuffer,
        &mut DeviceArena,
        &mut ImmediateList,
        &Event,
    ),
) -> Result<(), EngineError> {
    let mut offs = [sbase * eb.iter().sum::<usize>(); 6];
    for i in 1..6 {
        offs[i] = offs[i - 1] + bank_exp * eb[i - 1];
    }
    let st = stg.as_bytes_mut();
    for (i, ge) in wave.iter().enumerate() {
        let raws = host.view_raw_bytes(ge.eid, lens)?;
        let gg: &[u8] = if eb[2] > 0 {
            bytemuck::cast_slice(&lgs.0[2 * ge.eid..2 * ge.eid + 2])
        } else {
            &[]
        };
        let dg_b = lgs.1.get(ge.eid).copied().unwrap_or(0.0).to_le_bytes();
        let dg = if eb[4] > 0 { &dg_b[..] } else { &[] };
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
    ev_dma.reset()?;
    for p in 0..6 {
        if eb[p] > 0 {
            dsts[p].offset_bytes(sbase * eb[p]).copy_h2d(
                arena,
                copy_l,
                stg,
                offs[p],
                wave.len() * eb[p],
                (p == 5).then_some(ev_dma),
                NO_WAIT,
            )?;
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

#[expect(
    clippy::too_many_lines,
    reason = "2-bank ping-pong PCIe wave loop on disjoint LoadedModel fields"
)]
fn run_gpu_cold_waves(
    (rt, arena, stg, mut d_meta, h_meta): (
        &mut L0Runtime,
        &mut DeviceArena,
        &mut PinnedHostBuffer,
        Result<&mut DeviceBuffer, DevSlice>,
        &mut [PinnedHostBuffer; 2],
    ),
    (cat, cfg, quants, ws): (
        &KernelCatalog,
        &ModelConfig,
        (ExpertQuant, ExpertQuant),
        &WorkspaceSlices,
    ),
    (host, lens, lgs, sc): (
        &HostLayerColdExperts,
        ExpertByteLens,
        (&[f32], &[f32]),
        &PrefillMoeScratch,
    ),
    (ev_dma, ev_wc, ev_wm): (&[Event; 2], &[Event; 2], &[Event; 2]),
    (bank_exp, geom, x_buf, hot_buf): (
        usize,
        &ColdWaveGeom,
        &PinnedHostBuffer,
        Option<&mut PinnedHostBuffer>,
    ),
) -> Result<(), EngineError> {
    let (h, row_b, pb) = (
        cfg.hidden_size as usize,
        geom.total_m * cfg.hidden_size as usize * 2,
        lens.as_bytes_array(),
    );
    let eb = [
        pb[0],
        pb[1],
        usize::from(ws.pcie_gu_gs.addr != 0) * 8,
        pb[2],
        usize::from(ws.pcie_dn_gs.addr != 0) * 4,
        pb[3],
    ];
    let dsts = [
        ws.pcie_gu_qw,
        ws.pcie_gu_sc,
        ws.pcie_gu_gs,
        ws.pcie_dn_qw,
        ws.pcie_dn_gs,
        ws.pcie_dn_sc,
    ];
    let weights = HotExpertAddrs {
        gu_qw: dsts[0].addr,
        gu_sc: dsts[1].addr,
        gu_gs: dsts[2].addr,
        dn_qw: dsts[3].addr,
        dn_sc: dsts[5].addr,
        dn_gs: dsts[4].addr,
    };
    if let Some(ref hb) = hot_buf {
        let cl = rt.compute()?;
        h2d_slice(arena, cl, geom.io[0], x_buf, 0, row_b)?;
        if geom.prior_init {
            h2d_slice(arena, cl, geom.io[2], hb, 0, row_b)?;
        }
    }
    let (mut pcie_used, mut meta_used, mut meta_cur) = ([false, false], [false, false], 0usize);
    for (wi, wave) in sc.gpu_cold_list.chunks(bank_exp).enumerate() {
        let (pbk, sbase) = (wi & 1, (wi & 1) * bank_exp);
        if pcie_used[pbk] {
            ev_wc[pbk].wait()?;
        }
        stage_and_dma_wave(
            host,
            lens,
            lgs,
            wave,
            (bank_exp, eb, dsts, sbase),
            (stg, arena, rt.copy()?, &ev_dma[pbk]),
        )?;
        let (mut cur, mut next_cur, mut cand) = (
            vec![0; wave.len()],
            vec![0; wave.len()],
            vec![0; wave.len()],
        );
        let (prior_w, mut need_dep, mut tok_lo) = (wi > 0 || geom.prior_init, true, 0usize);
        while tok_lo < geom.total_m {
            let tok_hi = find_wave_tok_hi(sc, wave, &cur, (tok_lo, geom), &mut next_cur, &mut cand);
            let (sub_m, mbk) = (tok_hi - tok_lo, meta_cur & 1);
            meta_cur += 1;
            if meta_used[mbk] {
                ev_wm[mbk].wait()?;
            }
            let mut meta = MoeMetaMut::from_bytes_mut(
                &mut h_meta[mbk].as_bytes_mut()[..geom.mcfg.2],
                geom.mcfg.0,
                geom.mcfg.1,
                sub_m,
            );
            let (mut wg, mut wp) = (0usize, 0i32);
            for (i, ge) in wave.iter().enumerate() {
                for p in (cur[i]..next_cur[i]).step_by(PREFILL_META_GROUP_STRIDE) {
                    let gc = (next_cur[i] - p).min(PREFILL_META_GROUP_STRIDE);
                    meta.init_group(wg, (sbase + i) as i32, gc as i32);
                    for r in 0..gc {
                        let idx = ge.off + p + r;
                        meta.record_pair(
                            wg * PREFILL_META_GROUP_STRIDE + r,
                            sc.cold_tok_ids[idx] - tok_lo,
                            wp,
                            sc.cold_wts[idx],
                        );
                        wp += 1;
                    }
                    wg += 1;
                }
                cur[i] = next_cur[i];
            }
            let cl = rt.compute()?;
            let (x_src, y_dst) = (
                geom.io[0].offset_bytes(tok_lo * h * 2),
                geom.io[2].offset_bytes(tok_lo * h * 2),
            );
            let dep: &[&Event] = if need_dep { &[&ev_dma[pbk]] } else { NO_WAIT };
            if wg == 0 {
                if !prior_w {
                    let sl = arena.slab_mut(y_dst.alloc.slab_idx)?;
                    cl.fill_zero_at(
                        sl,
                        y_dst.alloc.offset + y_dst.inner_off,
                        sub_m * h * 2,
                        None,
                        dep,
                    )?;
                } else if !dep.is_empty() {
                    cl.barrier(None, dep)?;
                }
            } else {
                ev_wm[mbk].reset()?;
                let (hm, len, sig) = (&h_meta[mbk], geom.mcfg.2, Some(&ev_wm[mbk]));
                let m_addr = match &mut d_meta {
                    Ok(b) => {
                        cl.copy_h2d(b, hm, len, sig, dep)?;
                        b.device_addr()
                    }
                    Err(s) => {
                        s.copy_h2d(arena, cl, hm, 0, len, sig, dep)?;
                        s.addr
                    }
                };
                meta_used[mbk] = true;
                let io = GroupedMoeIo {
                    x: x_src.addr,
                    mid: ws.moe_mid.addr,
                    pair_out: geom.io[1].addr,
                    y: y_dst.addr,
                    residual_add: prior_w.then_some(y_dst.addr),
                };
                let dispatch = make_grouped_moe_dispatch(
                    cfg,
                    quants,
                    weights,
                    GroupedHotMeta::from_prefill_base(m_addr, geom.mcfg.0, geom.mcfg.1, wg),
                    io,
                    sub_m,
                );
                dispatch_grouped_moe_pair(cat, cl, &dispatch, None)?;
            }
            (need_dep, tok_lo) = (false, tok_hi);
        }
        ev_wc[pbk].reset()?;
        rt.compute()?.barrier(Some(&ev_wc[pbk]), NO_WAIT)?;
        pcie_used[pbk] = true;
    }
    if let Some(hb) = hot_buf {
        let cl = rt.compute()?;
        d2h_slice(arena, cl, geom.io[2], hb, 0, row_b)?;
        cl.synchronize()?;
    }
    for (u, ev) in meta_used.into_iter().zip(ev_wm) {
        if u {
            ev.wait()?;
        }
    }
    Ok(())
}

fn build_lbl_wave_geom(
    model: &mut LoadedModel,
    lbl_ws: &mut LblHostWorkspace,
    (win_m, cap, chunks, any_hot): (usize, usize, usize, bool),
    bank_exp: usize,
) -> Result<(ColdWaveGeom, DevSlice), EngineError> {
    let (h, tk) = (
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
    let off_p = 2 * io_b + usize::from(!in_xhc) * align256(SIZEOF_LBL_MOE_WAVE_META);
    let mut mwp = (cap * tk)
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
        tok_step: (mwp / tk.max(1)).clamp(1, cap),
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

/// Partitions cold experts and executes concurrent CPU sparse-tail + 2-bank PCIe wave streaming.
pub(super) fn run_cold_waves(
    model: &mut LoadedModel,
    layer: usize,
    mode: ColdWaveMode<'_>,
) -> Result<(bool, bool), EngineError> {
    let (h, num_e, bank_exp) = (
        model.config.hidden_size as usize,
        model.config.num_experts as usize,
        (model.pcie_miss_cap / 2).max(1),
    );
    let (lens, spec) = (model.expert_lens, model.cold_moe_spec());
    let (geom, d_meta, x_buf, y_buf, hot_buf, h_meta) = match mode {
        ColdWaveMode::Chunk(m, prior, ready_us) => {
            partition_and_list_cold(model, ready_us, 1)?;
            let geom = ColdWaveGeom {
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
            };
            (
                geom,
                Ok(&mut model.staging.d_prefill_moe_meta),
                &model.staging.h_x_norm,
                &mut model.staging.h_y_cpu,
                None,
                &mut model.staging.h_wave_meta,
            )
        }
        ColdWaveMode::Lbl(lbl_ws, win_m, cap, chunks, any_hot) => {
            let (geom, dm) =
                build_lbl_wave_geom(model, lbl_ws, (win_m, cap, chunks, any_hot), bank_exp)?;
            (
                geom,
                Err(dm),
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
    let sc = &model.moe_scratch;
    let lgs = (
        &model.layer_experts_gu_gs[layer][..],
        &model.layer_experts_dn_gs[layer][..],
    );
    let source = HostColdLayerSource::new(host, lens, lgs.0, lgs.1);
    let cpu_g = PreparedColdPrefill::build(&source, spec, sc.cold_csr_groups(num_e, true))?;
    let (has_cpu, row_b) = (cpu_g.is_some(), geom.total_m * h * 2);
    let x_u16: &[u16] = bytemuck::cast_slice(&x_buf.as_bytes()[..row_b]);
    let y_u16: &mut [u16] = bytemuck::cast_slice_mut(&mut y_buf.as_bytes_mut()[..row_b]);
    if sc.gpu_cold_list.is_empty() {
        if let Some(ref g) = cpu_g {
            g.eval(&model.cpu_engine, spec, geom.total_m, x_u16, y_u16)?;
        }
        return Ok((false, has_cpu));
    }

    let (mut cpu_res, mut gpu_res) = (Ok(()), Ok(()));
    std::thread::scope(|s| {
        let cpu_h = cpu_g
            .as_ref()
            .map(|g| s.spawn(|| g.eval(&model.cpu_engine, spec, geom.total_m, x_u16, y_u16)));
        gpu_res = run_gpu_cold_waves(
            (
                &mut model.runtime,
                &mut model.workspace_arena,
                &mut model.staging.h_pcie_stage,
                d_meta,
                h_meta,
            ),
            (
                &model.catalog,
                &model.config,
                (model.gu_quant, model.dn_quant),
                &model.ws,
            ),
            (host, lens, lgs, sc),
            (
                &model.staging.ev_dma,
                &model.staging.ev_wave_compute,
                &model.staging.ev_wave_meta,
            ),
            (bank_exp, &geom, x_buf, hot_buf),
        );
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
