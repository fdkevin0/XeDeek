//! Heterogeneous 2-bank ping-pong PCIe cold-expert streaming (`HeterogeneousMakespanPlanner`)
//! overlapped concurrently with Zen 4 AVX-512 sparse tail execution for both `M <= 512` and `LBL`.

use bytemuck::{cast_slice, cast_slice_mut};
use xedeek_core::ModelConfig;
use xedeek_cpu_moe::CpuMoeEngine;
use xedeek_l0::{DeviceBuffer, Event, L0Runtime, PinnedHostBuffer, DEFAULT_ARENA_ALIGNMENT};

use crate::causal_target::{DevSlice, ExpertByteLens};
use crate::policy::{
    BranchReadyUs, CostCurve, DeviceTopologyProfile, ExpertResidencyTracker, ExpertStorage,
    ExpertWork, HeterogeneousMakespanPlanner, Placement,
};
use crate::EngineError;

use super::cold::{
    ColdMoeSpec, HostColdLayerSource, HostLayerColdExperts, HotExpertSlices, PreparedColdPrefill,
};
use super::kernels::{
    dispatch_grouped_moe_pair, make_grouped_moe_dispatch, GroupedMoeIo, HotExpertAddrs, PackedMoeIo,
};
use super::loader::{MoeGpuCtx, OwnedLayerExperts, PackedWaveStaging};
use super::meta::{pack_prefill_chunk_hot_and_cold, GroupedHotMeta};
use super::packs::{
    GpuColdEntry, MoeMetaMut, PrefillMoeScratch, LBL_META_MAX_GROUPS, LBL_WINDOW_TOKENS,
    PREFILL_CHUNK_M, PREFILL_META_GROUP_STRIDE, PREFILL_META_MAX_GROUPS, SIZEOF_LBL_MOE_WAVE_META,
    SIZEOF_PREFILL_MOE_META,
};

const NO_WAIT: &[&Event] = &[];

#[inline]
pub(crate) const fn align256(n: usize) -> usize {
    (n + DEFAULT_ARENA_ALIGNMENT - 1) & !(DEFAULT_ARENA_ALIGNMENT - 1)
}

/// Lazily allocated pinned host buffers for `win_m <= 4096` Layer-by-Layer prefill.
pub(crate) struct LblHostWorkspace {
    pub(crate) cap_w: usize,
    pub(crate) x_hc: PinnedHostBuffer,
    pub(crate) x_norm: PinnedHostBuffer,
    pub(crate) shared_out: PinnedHostBuffer,
    pub(crate) hot_out: PinnedHostBuffer,
    pub(crate) y_cpu: PinnedHostBuffer,
    pub(crate) mlp_post: PinnedHostBuffer,
    pub(crate) shared_hc_post: PinnedHostBuffer,
    pub(crate) routed_ids: PinnedHostBuffer,
    pub(crate) routed_wts: PinnedHostBuffer,
    pub(crate) routed_keff: PinnedHostBuffer,
    pub(crate) h_hot_meta: [PinnedHostBuffer; 2],
    pub(crate) h_wave_meta: [PinnedHostBuffer; 2],
    pub(crate) hot_meta_ev: [Event; 2],
    pub(crate) clamped_toks: Vec<i32>,
    pub(crate) chunk_has_hot: Vec<bool>,
}

impl LblHostWorkspace {
    pub(crate) fn alloc(
        rt: &L0Runtime,
        want_w: usize,
        chunk_cap: usize,
        hidden: usize,
        top_k: usize,
    ) -> Result<Self, EngineError> {
        let ev = rt.create_event_pool(2)?;
        let (hb, a) = (want_w * hidden * 2, |n| rt.alloc_pinned_aligned(n));
        Ok(Self {
            cap_w: want_w,
            x_hc: a(hb * 4)?,
            x_norm: a(hb)?,
            shared_out: a(hb)?,
            hot_out: a(hb)?,
            y_cpu: a(hb)?,
            mlp_post: a(want_w * 16)?,
            shared_hc_post: a(want_w * 16)?,
            routed_ids: a(want_w * top_k * 4)?,
            routed_wts: a(want_w * top_k * 4)?,
            routed_keff: a(want_w * 4)?,
            h_hot_meta: [a(SIZEOF_PREFILL_MOE_META)?, a(SIZEOF_PREFILL_MOE_META)?],
            h_wave_meta: [a(SIZEOF_LBL_MOE_WAVE_META)?, a(SIZEOF_LBL_MOE_WAVE_META)?],
            hot_meta_ev: [ev.create_event()?, ev.create_event()?],
            clamped_toks: vec![0; want_w],
            chunk_has_hot: vec![false; want_w.div_ceil(chunk_cap)],
        })
    }
}

/// Returns the maximum LBL window token count supported by scratch memory sizes.
#[must_use]
pub(crate) fn max_lbl_window_tokens(
    hidden: usize,
    top_k: usize,
    x_hc_alloc_bytes: usize,
    moe_pair_out_bytes: usize,
) -> usize {
    if hidden == 0 || top_k == 0 {
        return PREFILL_CHUNK_M;
    }
    let meta_b = usize::from(x_hc_alloc_bytes < SIZEOF_LBL_MOE_WAVE_META)
        * align256(SIZEOF_LBL_MOE_WAVE_META);
    let min_pair = align256(128 * hidden * 2);
    (1..=LBL_WINDOW_TOKENS / PREFILL_CHUNK_M)
        .rev()
        .map(|k| k * PREFILL_CHUNK_M)
        .find(|&w| 2 * align256(w * hidden * 2) + meta_b + min_pair <= moe_pair_out_bytes)
        .unwrap_or(PREFILL_CHUNK_M)
}

/// Concrete borrowed GPU/DMA environment for [`run_cold_waves`] (0 `dyn`, 0 extra allocs).
pub(crate) struct ColdWaveEnv<'a, 'b> {
    pub(crate) gpu: &'a mut MoeGpuCtx<'b>,
    pub(crate) pk: &'a mut PackedWaveStaging,
    pub(crate) cfg: &'a ModelConfig,
    pub(crate) lens: ExpertByteLens,
    pub(crate) spec: ColdMoeSpec,
    pub(crate) io: PackedMoeIo,
}

pub(crate) enum ColdWaveMode<'a> {
    Chunk {
        m: usize,
        prior_init: bool,
        ready_gpu_us: f64,
        d_meta: &'a mut DeviceBuffer,
        h_x_norm: &'a PinnedHostBuffer,
        h_y_cpu: &'a mut PinnedHostBuffer,
    },
    Lbl {
        lbl_ws: &'a mut LblHostWorkspace,
        win_m: usize,
        cap: usize,
        chunks: usize,
        any_hot: bool,
    },
}

fn partition_and_list_cold(
    env: &ColdWaveEnv<'_, '_>,
    sc: &mut PrefillMoeScratch,
    ready_gpu_us: f64,
    min_gpu: usize,
) -> Result<(), EngineError> {
    let (num_e, exp_b, cap) = (
        env.cfg.moe.num_experts as usize,
        env.lens.total_bytes(),
        env.pk.pcie_miss_cap,
    );
    let stride = exp_b
        + usize::from(env.io.pcie_dsts[2].addr() != 0) * 8
        + usize::from(env.io.pcie_dsts[4].addr() != 0) * 4;
    sc.gpu_cold_mask[..num_e].fill(0);
    sc.gpu_cold_list.clear();
    let can = env.io.pcie_dsts[0].addr() != 0
        && cap >= 2
        && exp_b > 0
        && env.pk.h_pcie_stage.len() >= cap * stride;
    let ov = std::env::var("XEDEEK_PREFILL_GPU_MIN_TOKS")
        .ok()
        .and_then(|s| s.trim().parse::<i32>().ok())
        .unwrap_or(-1);
    if can && ov != 0 && num_e > 0 {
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
                let mut prof = DeviceTopologyProfile::a770_7500f_prefill(exp_b, (cap / 2).max(1));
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
    env: &mut ColdWaveEnv<'_, '_>,
    host: &HostLayerColdExperts,
    lgs: (&[f32], &[f32]),
    wave: &[GpuColdEntry],
    (bank_exp, eb, pbk): (usize, [usize; 6], usize),
) -> Result<(), EngineError> {
    let sbase = pbk * bank_exp;
    let mut offs = [sbase * eb.iter().sum::<usize>(); 6];
    for i in 1..6 {
        offs[i] = offs[i - 1] + bank_exp * eb[i - 1];
    }
    let st = env.pk.h_pcie_stage.as_bytes_mut();
    for (i, ge) in wave.iter().enumerate() {
        let raws = host.view_raw_bytes(ge.eid, env.lens)?;
        let gg: &[u8] = if eb[2] > 0 {
            cast_slice(&lgs.0[2 * ge.eid..2 * ge.eid + 2])
        } else {
            &[]
        };
        let dg_b = lgs.1.get(ge.eid).copied().unwrap_or(0.0).to_le_bytes();
        let dg = if eb[4] > 0 { &dg_b[..] } else { &[] };
        for (p, src) in [raws[0], raws[1], gg, raws[2], dg, raws[3]]
            .into_iter()
            .enumerate()
            .filter(|(_, s)| !s.is_empty())
        {
            st[offs[p] + i * eb[p]..offs[p] + (i + 1) * eb[p]].copy_from_slice(src);
        }
    }
    let (ev, copy_l) = (&env.pk.ev_dma[pbk], env.gpu.runtime.copy()?);
    ev.reset()?;
    for p in (0..6).filter(|&p| eb[p] > 0) {
        env.io.pcie_dsts[p].offset_bytes(sbase * eb[p]).copy_h2d(
            env.gpu.ws_arena,
            copy_l,
            &env.pk.h_pcie_stage,
            offs[p],
            wave.len() * eb[p],
            (p == 5).then_some(ev),
            NO_WAIT,
        )?;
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
    reason = "2-bank ping-pong PCIe wave loop executing concurrently with scoped CPU cold thread"
)]
fn run_gpu_cold_waves(
    env: &mut ColdWaveEnv<'_, '_>,
    mut d_meta: Result<&mut DeviceBuffer, DevSlice>,
    mut lbl_meta: Option<&mut [PinnedHostBuffer; 2]>,
    (host, lgs, sc): (&HostLayerColdExperts, (&[f32], &[f32]), &PrefillMoeScratch),
    (bank_exp, geom, x_buf, hot_buf): (
        usize,
        &ColdWaveGeom,
        &PinnedHostBuffer,
        Option<&mut PinnedHostBuffer>,
    ),
) -> Result<(), EngineError> {
    let (h, row_b, pb, dsts) = (
        env.cfg.hidden_size as usize,
        geom.total_m * env.cfg.hidden_size as usize * 2,
        env.lens.as_bytes_array(),
        env.io.pcie_dsts,
    );
    let eb = [
        pb[0],
        pb[1],
        usize::from(dsts[2].addr() != 0) * 8,
        pb[2],
        usize::from(dsts[4].addr() != 0) * 4,
        pb[3],
    ];
    let weights = HotExpertAddrs {
        gu_qw: dsts[0].addr(),
        gu_sc: dsts[1].addr(),
        gu_gs: dsts[2].addr(),
        dn_qw: dsts[3].addr(),
        dn_sc: dsts[5].addr(),
        dn_gs: dsts[4].addr(),
    };
    if let Some(ref hb) = hot_buf {
        let cl = env.gpu.runtime.compute()?;
        geom.io[0].copy_h2d(env.gpu.ws_arena, cl, x_buf, 0, row_b, None, NO_WAIT)?;
        if geom.prior_init {
            geom.io[2].copy_h2d(env.gpu.ws_arena, cl, hb, 0, row_b, None, NO_WAIT)?;
        }
    }
    let (mut pcie_used, mut meta_used, mut meta_cur) = ([false, false], [false, false], 0usize);
    for (wi, wave) in sc.gpu_cold_list.chunks(bank_exp).enumerate() {
        let (pbk, sbase) = (wi & 1, (wi & 1) * bank_exp);
        if pcie_used[pbk] {
            env.pk.ev_wc[pbk].wait()?;
        }
        stage_and_dma_wave(env, host, lgs, wave, (bank_exp, eb, pbk))?;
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
                env.pk.ev_wm[mbk].wait()?;
            }
            let h_meta = lbl_meta.as_deref_mut().unwrap_or(&mut env.pk.h_wave_meta);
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
            let cl = env.gpu.runtime.compute()?;
            let (x_src, y_dst) = (
                geom.io[0].offset_bytes(tok_lo * h * 2),
                geom.io[2].offset_bytes(tok_lo * h * 2),
            );
            let dep: &[&Event] = if need_dep {
                &[&env.pk.ev_dma[pbk]]
            } else {
                NO_WAIT
            };
            if wg == 0 {
                if !dep.is_empty() {
                    cl.barrier(None, dep)?;
                }
                if !prior_w {
                    y_dst.fill_zero(env.gpu.ws_arena, cl, sub_m * h * 2)?;
                }
            } else {
                env.pk.ev_wm[mbk].reset()?;
                let hm = &lbl_meta.as_deref().unwrap_or(&env.pk.h_wave_meta)[mbk];
                let (len, sig) = (geom.mcfg.2, Some(&env.pk.ev_wm[mbk]));
                let m_addr = match &mut d_meta {
                    Ok(b) => {
                        cl.copy_h2d(b, hm, len, sig, dep)?;
                        b.device_addr()
                    }
                    Err(s) => {
                        s.copy_h2d(env.gpu.ws_arena, cl, hm, 0, len, sig, dep)?;
                        s.addr()
                    }
                };
                meta_used[mbk] = true;
                let io = GroupedMoeIo {
                    x: x_src.addr(),
                    mid: env.io.moe_mid.addr(),
                    pair_out: geom.io[1].addr(),
                    y: y_dst.addr(),
                    residual_add: prior_w.then_some(y_dst.addr()),
                };
                let d = make_grouped_moe_dispatch(
                    env.cfg,
                    (env.spec.gu_quant, env.spec.dn_quant),
                    weights,
                    GroupedHotMeta::from_prefill_base(m_addr, geom.mcfg.0, geom.mcfg.1, wg),
                    io,
                    sub_m,
                );
                dispatch_grouped_moe_pair(env.gpu.catalog, cl, &d, None)?;
            }
            (need_dep, tok_lo) = (false, tok_hi);
        }
        env.pk.ev_wc[pbk].reset()?;
        env.gpu
            .runtime
            .compute()?
            .barrier(Some(&env.pk.ev_wc[pbk]), NO_WAIT)?;
        pcie_used[pbk] = true;
    }
    if let Some(hb) = hot_buf {
        env.gpu.d2h(geom.io[2], hb, 0, row_b, None)?;
        env.gpu.runtime.compute()?.synchronize()?;
    }
    for (u, ev) in meta_used.into_iter().zip(&env.pk.ev_wm) {
        if u {
            ev.wait()?;
        }
    }
    Ok(())
}

/// Partitions cold experts and executes concurrent CPU sparse-tail + 2-bank PCIe wave streaming.
#[expect(
    clippy::too_many_lines,
    reason = "partitions chunk vs LBL cold waves and spawns overlapped CPU tail + PCIe wave execution"
)]
pub(crate) fn run_cold_waves(
    env: &mut ColdWaveEnv<'_, '_>,
    cpu_engine: &CpuMoeEngine,
    sc: &mut PrefillMoeScratch,
    owned: Option<&OwnedLayerExperts>,
    mode: ColdWaveMode<'_>,
) -> Result<(bool, bool), EngineError> {
    let (h, num_e, tk, bank_exp) = (
        env.cfg.hidden_size as usize,
        env.cfg.moe.num_experts as usize,
        env.cfg.moe.num_experts_per_tok as usize,
        (env.pk.pcie_miss_cap / 2).max(1),
    );
    let (geom, d_meta, x_buf, y_buf, hot_buf, lbl_meta) = match mode {
        ColdWaveMode::Chunk {
            m,
            prior_init,
            ready_gpu_us,
            d_meta,
            h_x_norm,
            h_y_cpu,
        } => {
            partition_and_list_cold(env, sc, ready_gpu_us, 1)?;
            let geom = ColdWaveGeom {
                total_m: m,
                tok_step: PREFILL_CHUNK_M,
                prior_init,
                max_pairs: usize::MAX,
                mcfg: (
                    PREFILL_META_MAX_GROUPS,
                    PREFILL_CHUNK_M,
                    SIZEOF_PREFILL_MOE_META,
                ),
                io: [env.io.norm, env.io.moe_pair_out, env.io.moe_out],
            };
            (geom, Ok(d_meta), h_x_norm, h_y_cpu, None, None)
        }
        ColdWaveMode::Lbl {
            lbl_ws,
            win_m,
            cap,
            chunks,
            any_hot,
        } => {
            let io_us = (2.0 + f64::from(u8::from(any_hot))) * ((win_m * h * 2) as f64) / 22950.0;
            partition_and_list_cold(env, sc, io_us, bank_exp)?;
            if any_hot && !sc.gpu_cold_list.is_empty() {
                let hb = lbl_ws.hot_out.as_bytes_mut();
                for (c, &has) in lbl_ws.chunk_has_hot[..chunks].iter().enumerate() {
                    if !has {
                        let (co, cm) = (c * cap, (win_m - c * cap).min(cap));
                        hb[co * 2 * h..(co + cm) * 2 * h].fill(0);
                    }
                }
            }
            let (io_b, base) = (align256(win_m * h * 2), env.io.moe_pair_out);
            let in_xhc = env.io.x_hc.alloc_bytes() >= SIZEOF_LBL_MOE_WAVE_META;
            let off_p = 2 * io_b + usize::from(!in_xhc) * align256(SIZEOF_LBL_MOE_WAVE_META);
            let mut mwp = (cap * tk)
                .min((base.alloc_bytes() - off_p) / (h * 2))
                .min(LBL_META_MAX_GROUPS * PREFILL_META_GROUP_STRIDE);
            if mwp >= 16 {
                mwp &= !7;
            }
            let dm = if in_xhc {
                env.io.x_hc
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
            (
                geom,
                Err(dm),
                &lbl_ws.x_norm,
                &mut lbl_ws.y_cpu,
                Some(&mut lbl_ws.hot_out),
                Some(&mut lbl_ws.h_wave_meta),
            )
        }
    };
    let Some(owned) = owned else {
        return Ok((false, false));
    };
    let (host, lgs, spec) = (owned.host(), owned.nvfp4_scales(), env.spec);
    let source = HostColdLayerSource::new(host, env.lens, lgs.0, lgs.1);
    let cpu_g = PreparedColdPrefill::build(&source, spec, sc.cold_csr_groups(num_e, true))?;
    let (has_cpu, row_b) = (cpu_g.is_some(), geom.total_m * h * 2);
    let (x_u16, y_u16): (&[u16], &mut [u16]) = (
        cast_slice(&x_buf.as_bytes()[..row_b]),
        cast_slice_mut(&mut y_buf.as_bytes_mut()[..row_b]),
    );
    if sc.gpu_cold_list.is_empty() {
        if let Some(ref g) = cpu_g {
            g.eval(cpu_engine, spec, geom.total_m, x_u16, y_u16)?;
        }
        return Ok((false, has_cpu));
    }
    let (mut cpu_res, mut gpu_res) = (Ok(()), Ok(()));
    std::thread::scope(|s| {
        let cpu_h = cpu_g
            .as_ref()
            .map(|g| s.spawn(|| g.eval(cpu_engine, spec, geom.total_m, x_u16, y_u16)));
        gpu_res = run_gpu_cold_waves(
            env,
            d_meta,
            lbl_meta,
            (host, lgs, sc),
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

/// Phase B of Layer-by-Layer prefill: executes hot GPU experts chunk-by-chunk across the window
/// and overlaps 2-bank PCIe cold waves with Zen 4 CPU sparse tail execution.
#[expect(
    clippy::too_many_arguments,
    reason = "runs hot GPU grouped MoE per LBL chunk followed by concurrent PCIe/CPU cold waves"
)]
pub(crate) fn lbl_phase_b(
    env: &mut ColdWaveEnv<'_, '_>,
    cpu_engine: &CpuMoeEngine,
    sc: &mut PrefillMoeScratch,
    residency: &mut ExpertResidencyTracker,
    slot_row: &[i16],
    d_pref_meta: &mut DeviceBuffer,
    (hot, owned): (HotExpertSlices, Option<&OwnedLayerExperts>),
    lbl_ws: &mut LblHostWorkspace,
    (layer, lcap, win_m, cap, chunks): (usize, usize, usize, usize, usize),
) -> Result<(bool, bool), EngineError> {
    let (h, tk, num_e) = (
        env.cfg.hidden_size as usize,
        env.cfg.moe.num_experts_per_tok as usize,
        env.cfg.moe.num_experts as usize,
    );
    let can_hot = lcap > 0 && hot.gu_qw.addr() != 0;
    let (mut any_hot, mut hm_used, mut hm_cur) = (false, [false, false], 0usize);
    sc.cold_cnt[..num_e].fill(0);
    sc.cold_pairs.clear();
    let io = env.io.grouped_io();
    for c in 0..chunks {
        lbl_ws.chunk_has_hot[c] = false;
        let (co, cm, hbank) = (c * cap, (win_m - c * cap).min(cap), hm_cur & 1);
        if can_hot && hm_used[hbank] {
            lbl_ws.hot_meta_ev[hbank].wait()?;
            hm_used[hbank] = false;
        }
        let ids: &[i32] = cast_slice(&lbl_ws.routed_ids.as_bytes()[..win_m * tk * 4]);
        let wts: &[f32] = cast_slice(&lbl_ws.routed_wts.as_bytes()[..win_m * tk * 4]);
        let keff: &[i32] = cast_slice(&lbl_ws.routed_keff.as_bytes()[..win_m * 4]);
        let ng = pack_prefill_chunk_hot_and_cold(
            residency,
            sc,
            can_hot.then(|| lbl_ws.h_hot_meta[hbank].as_bytes_mut()),
            slot_row,
            (layer, co, cm, num_e, tk),
            (can_hot, true),
            (ids, wts, Some(keff)),
        )?;
        if ng == 0 {
            continue;
        }
        hm_cur += 1;
        let (xoff, xlen) = (co * 2 * h, cm * 2 * h);
        lbl_ws.hot_meta_ev[hbank].reset()?;
        env.gpu.h2d(env.io.norm, &lbl_ws.x_norm, xoff, xlen)?;
        let cl = env.gpu.runtime.compute()?;
        let sig = Some(&lbl_ws.hot_meta_ev[hbank]);
        cl.copy_h2d(
            d_pref_meta,
            &lbl_ws.h_hot_meta[hbank],
            SIZEOF_PREFILL_MOE_META,
            sig,
            NO_WAIT,
        )?;
        hm_used[hbank] = true;
        let meta = GroupedHotMeta::from_prefill_base(
            d_pref_meta.device_addr(),
            PREFILL_META_MAX_GROUPS,
            PREFILL_CHUNK_M,
            ng,
        );
        let d = make_grouped_moe_dispatch(
            env.cfg,
            (env.spec.gu_quant, env.spec.dn_quant),
            hot.addrs(),
            meta,
            io,
            cm,
        );
        dispatch_grouped_moe_pair(env.gpu.catalog, cl, &d, None)?;
        env.gpu
            .d2h(env.io.moe_out, &mut lbl_ws.hot_out, xoff, xlen, None)?;
        lbl_ws.chunk_has_hot[c] = true;
        any_hot = true;
    }
    sc.build_csr_cold(num_e);
    let mode = ColdWaveMode::Lbl {
        lbl_ws,
        win_m,
        cap,
        chunks,
        any_hot,
    };
    let res = run_cold_waves(env, cpu_engine, sc, owned, mode)?;
    for (u, ev) in hm_used.into_iter().zip(&lbl_ws.hot_meta_ev) {
        if u {
            ev.wait()?;
        }
    }
    Ok(res)
}
