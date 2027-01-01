//! Core 2-bank PCIe cold-expert wave execution loop overlapped with CPU sparse-tail compute.

use bytemuck::{cast_slice, cast_slice_mut};
use xedeek_cpu::CpuMoeEngine;
use xedeek_gpu::{DeviceBuffer, Event, MiscKernels, PinnedHostBuffer};

use crate::causal_target::{DevSlice, ExpertByteLens};
use crate::moe::cold::{ColdMoeSpec, HostLayerColdExperts, MoneLayerCold, PreparedColdPrefill};
use crate::moe::kernels::{
    dispatch_grouped_moe_pair, GroupedMoeDispatch, GroupedMoeIo, HotExpertAddrs, PackedMoeIo,
};
use crate::moe::loader::{MoeGpuCtx, OwnedLayerExperts, SplitMoeScratch};
use crate::moe::meta::GroupedHotMeta;
use crate::moe::packs::{
    MoeMetaMut, LBL_META_MAX_GROUPS, LBL_WINDOW_TOKENS, PREFILL_META_GROUP_STRIDE,
    SIZEOF_LBL_MOE_WAVE_META,
};
use crate::moe::plan::{ColdCpuWorkItem, PcieWaveSchedule};
use crate::EngineError;

use super::staging::{
    align256, stage_wave_bytes, ColdWaveEnv, ColdWaveGeom, ColdWaveMode, LblHostWorkspace,
    SplitWaveStaging, NO_WAIT,
};

/// Monomorphized backend decoupling the 2-bank PCIe wave loop from live Level Zero queues.
pub(super) trait ColdWaveOps {
    fn weights(&self) -> HotExpertAddrs;
    fn plane_bytes(&self) -> [usize; 6];
    fn bank_exp(&self) -> usize;
    fn meta_base_addr(&self) -> u64;
    fn initial_bank_busy(&self) -> [bool; 2];
    fn stage_buf_mut(&mut self) -> &mut [u8];
    fn meta_buf_mut(&mut self, mbk: usize) -> &mut [u8];
    fn wait_bank_compute(&mut self, pbk: usize) -> Result<(), EngineError>;
    fn wait_meta_copy(&mut self, mbk: usize) -> Result<(), EngineError>;
    fn dma_wave_planes(
        &mut self,
        pbk: usize,
        sbase: usize,
        wave_len: usize,
        eb: [usize; 6],
        offs: [usize; 6],
    ) -> Result<(), EngineError>;
    fn empty_subchunk_sync(
        &mut self,
        wait_dma_bank: Option<usize>,
        zero_y_range: Option<(usize, usize)>,
    ) -> Result<(), EngineError>;
    fn upload_meta_and_dispatch(
        &mut self,
        mbk: usize,
        meta_len: usize,
        wait_dma_bank: Option<usize>,
        dispatch: &GroupedMoeDispatch,
    ) -> Result<(), EngineError>;
    fn signal_bank_compute(&mut self, pbk: usize) -> Result<(), EngineError>;
    fn finish_waves(
        &mut self,
        pcie_used: [bool; 2],
        meta_used: [bool; 2],
    ) -> Result<(), EngineError>;
}

struct LiveWaveOps<'a, 'b, 'c> {
    env: &'a mut ColdWaveEnv<'b, 'c>,
    d_meta: Result<&'a mut DeviceBuffer, DevSlice>,
    lbl_meta: Option<&'a mut [PinnedHostBuffer; 2]>,
    geom: &'a ColdWaveGeom,
    bank_exp: usize,
    hot_buf: Option<&'a mut PinnedHostBuffer>,
}

impl ColdWaveOps for LiveWaveOps<'_, '_, '_> {
    fn weights(&self) -> HotExpertAddrs {
        let a = self.env.dsts.addrs();
        HotExpertAddrs {
            gu_qw: a[0],
            gu_sc: a[1],
            gu_gs: a[2],
            dn_qw: a[3],
            dn_sc: a[5],
            dn_gs: a[4],
        }
    }

    fn plane_bytes(&self) -> [usize; 6] {
        self.env
            .dsts
            .plane_bytes(self.env.lens, self.env.spec.activation.nvfp4_gu_gs_bytes())
    }

    fn bank_exp(&self) -> usize {
        self.bank_exp
    }

    fn meta_base_addr(&self) -> u64 {
        match &self.d_meta {
            Ok(b) => b.device_addr(),
            Err(s) => s.addr(),
        }
    }

    fn initial_bank_busy(&self) -> [bool; 2] {
        self.env
            .pk
            .bank_busy
            .as_deref()
            .copied()
            .unwrap_or([false, false])
    }

    fn stage_buf_mut(&mut self) -> &mut [u8] {
        self.env.pk.h_pcie_stage.as_bytes_mut()
    }

    fn meta_buf_mut(&mut self, mbk: usize) -> &mut [u8] {
        let h_meta = self
            .lbl_meta
            .as_deref_mut()
            .unwrap_or(&mut *self.env.pk.h_wave_meta);
        h_meta[mbk].as_bytes_mut()
    }

    fn wait_bank_compute(&mut self, pbk: usize) -> Result<(), EngineError> {
        Ok(self.env.pk.ev_wc[pbk].wait()?)
    }

    fn wait_meta_copy(&mut self, mbk: usize) -> Result<(), EngineError> {
        Ok(self.env.pk.ev_wm[mbk].wait()?)
    }

    fn dma_wave_planes(
        &mut self,
        pbk: usize,
        sbase: usize,
        wave_len: usize,
        eb: [usize; 6],
        offs: [usize; 6],
    ) -> Result<(), EngineError> {
        let last_p = (0..6).rfind(|&p| eb[p] > 0);
        self.env.pk.ev_dma[pbk].reset()?;
        for p in (0..6).filter(|&p| eb[p] > 0) {
            let sig = (last_p == Some(p)).then_some(&self.env.pk.ev_dma[pbk]);
            self.env.dsts.copy_h2d(
                self.env.gpu,
                p,
                sbase * eb[p],
                self.env.pk.h_pcie_stage,
                offs[p],
                wave_len * eb[p],
                sig,
            )?;
        }
        Ok(())
    }

    fn empty_subchunk_sync(
        &mut self,
        wait_dma_bank: Option<usize>,
        zero_y_range: Option<(usize, usize)>,
    ) -> Result<(), EngineError> {
        let cl = self.env.gpu.runtime.compute()?;
        if let Some(pbk) = wait_dma_bank {
            cl.barrier(None, &[&self.env.pk.ev_dma[pbk]])?;
        }
        if let Some((off, len)) = zero_y_range {
            self.geom.io[2]
                .offset_bytes(off)
                .fill_zero(self.env.gpu.ws_arena, cl, len)?;
        }
        Ok(())
    }

    fn upload_meta_and_dispatch(
        &mut self,
        mbk: usize,
        meta_len: usize,
        wait_dma_bank: Option<usize>,
        dispatch: &GroupedMoeDispatch,
    ) -> Result<(), EngineError> {
        let cl = self.env.gpu.runtime.compute()?;
        self.env.pk.ev_wm[mbk].reset()?;
        let hm = &self
            .lbl_meta
            .as_deref()
            .unwrap_or(&*self.env.pk.h_wave_meta)[mbk];
        let sig = Some(&self.env.pk.ev_wm[mbk]);
        let dep_arr;
        let dep: &[&Event] = match wait_dma_bank {
            Some(pbk) => {
                dep_arr = [&self.env.pk.ev_dma[pbk]];
                &dep_arr
            }
            None => NO_WAIT,
        };
        match &mut self.d_meta {
            Ok(b) => cl.copy_h2d(b, hm, meta_len, sig, dep)?,
            Err(s) => s.copy_h2d(self.env.gpu.ws_arena, cl, hm, 0, meta_len, sig, dep)?,
        }
        dispatch_grouped_moe_pair(self.env.gpu.catalog, cl, dispatch, None)?;
        Ok(())
    }

    fn signal_bank_compute(&mut self, pbk: usize) -> Result<(), EngineError> {
        self.env.pk.ev_wc[pbk].reset()?;
        self.env
            .gpu
            .runtime
            .compute()?
            .barrier(Some(&self.env.pk.ev_wc[pbk]), NO_WAIT)?;
        Ok(())
    }

    fn finish_waves(
        &mut self,
        pcie_used: [bool; 2],
        meta_used: [bool; 2],
    ) -> Result<(), EngineError> {
        if let Some(busy) = self.env.pk.bank_busy.as_deref_mut() {
            *busy = pcie_used;
        }
        if let Some(hb) = self.hot_buf.as_deref_mut() {
            let row_b = self.geom.total_m * self.env.spec.hidden * 2;
            self.env.gpu.d2h(self.geom.io[2], hb, 0, row_b, None)?;
            self.env.gpu.runtime.compute()?.synchronize()?;
            if let Some(busy) = self.env.pk.bank_busy.as_deref_mut() {
                *busy = [false, false];
            }
        }
        for (u, ev) in meta_used.into_iter().zip(self.env.pk.ev_wm) {
            if u {
                ev.wait()?;
            }
        }
        Ok(())
    }
}

pub(super) fn execute_gpu_cold_waves<O: ColdWaveOps>(
    ops: &mut O,
    (host, mone, lgs): (
        &HostLayerColdExperts,
        Option<&MoneLayerCold>,
        (&[f32], &[f32]),
    ),
    schedule: &PcieWaveSchedule,
    (lens, spec, geom): (ExpertByteLens, ColdMoeSpec, &ColdWaveGeom),
) -> Result<(), EngineError> {
    let (h, bank_exp, eb, weights, m_addr) = (
        spec.hidden,
        schedule.bank_capacity.max(ops.bank_exp()),
        ops.plane_bytes(),
        ops.weights(),
        ops.meta_base_addr(),
    );
    let (mut pcie_used, mut meta_used) = (ops.initial_bank_busy(), [false, false]);
    for wave in &schedule.waves {
        let (pbk, sbase) = (wave.bank, wave.slot_base);
        if pcie_used[pbk] {
            ops.wait_bank_compute(pbk)?;
        }
        let offs = stage_wave_bytes(
            ops.stage_buf_mut(),
            host,
            mone,
            lens,
            lgs,
            &wave.experts,
            (bank_exp, eb, pbk),
        )?;
        ops.dma_wave_planes(pbk, sbase, wave.experts.len(), eb, offs)?;
        for sub in &wave.subchunks {
            let (sub_m, mbk) = (sub.tok_hi - sub.tok_lo, sub.meta_bank);
            if meta_used[mbk] {
                ops.wait_meta_copy(mbk)?;
            }
            let mut meta = MoeMetaMut::from_bytes_mut(
                &mut ops.meta_buf_mut(mbk)[..geom.mcfg.2],
                geom.mcfg.0,
                geom.mcfg.1,
                sub_m,
            );
            let (mut wg, mut wp) = (0usize, 0i32);
            for (ge, &(lo, hi)) in wave.experts.iter().zip(&sub.expert_ranges) {
                for p in (lo..hi).step_by(PREFILL_META_GROUP_STRIDE) {
                    let gc = (hi - p).min(PREFILL_META_GROUP_STRIDE);
                    meta.init_group(wg, ge.wave_slot as i32, gc as i32);
                    for r in 0..gc {
                        meta.record_pair(
                            wg * PREFILL_META_GROUP_STRIDE + r,
                            ge.token_indices[p + r] - sub.tok_lo,
                            wp,
                            ge.route_weights[p + r],
                        );
                        wp += 1;
                    }
                    wg += 1;
                }
            }
            let byte_off = sub.tok_lo * h * 2;
            let wait_dma = sub.wait_dma.then_some(pbk);
            if wg == 0 {
                let zero = (!sub.accumulate_residual).then_some((byte_off, sub_m * h * 2));
                ops.empty_subchunk_sync(wait_dma, zero)?;
            } else {
                meta_used[mbk] = true;
                let y_addr = geom.io_addrs[2] + byte_off as u64;
                let io = GroupedMoeIo {
                    x: geom.io_addrs[0] + byte_off as u64,
                    mid: geom.moe_mid_addr,
                    pair_out: geom.io_addrs[1],
                    y: y_addr,
                    residual_add: sub.accumulate_residual.then_some(y_addr),
                };
                let gmeta = GroupedHotMeta::from_prefill_base(m_addr, geom.mcfg.0, geom.mcfg.1, wg);
                let d = spec.grouped_dispatch(weights, gmeta, io, sub_m);
                ops.upload_meta_and_dispatch(mbk, geom.mcfg.2, wait_dma, &d)?;
            }
        }
        ops.signal_bank_compute(pbk)?;
        pcie_used[pbk] = true;
    }
    ops.finish_waves(pcie_used, meta_used)
}

fn run_gpu_cold_waves(
    env: &mut ColdWaveEnv<'_, '_>,
    d_meta: Result<&mut DeviceBuffer, DevSlice>,
    lbl_meta: Option<&mut [PinnedHostBuffer; 2]>,
    (host, mone, lgs): (
        &HostLayerColdExperts,
        Option<&MoneLayerCold>,
        (&[f32], &[f32]),
    ),
    schedule: &PcieWaveSchedule,
    (bank_exp, geom, x_buf, hot_buf): (
        usize,
        &ColdWaveGeom,
        &PinnedHostBuffer,
        Option<&mut PinnedHostBuffer>,
    ),
) -> Result<(), EngineError> {
    let (lens, spec) = (env.lens, env.spec);
    if let Some(ref hb) = hot_buf {
        let row_b = geom.total_m * spec.hidden * 2;
        let cl = env.gpu.runtime.compute()?;
        geom.io[0].copy_h2d(env.gpu.ws_arena, cl, x_buf, 0, row_b, None, NO_WAIT)?;
        if geom.prior_init {
            geom.io[2].copy_h2d(env.gpu.ws_arena, cl, hb, 0, row_b, None, NO_WAIT)?;
        }
    }
    let mut ops = LiveWaveOps {
        env,
        d_meta,
        lbl_meta,
        geom,
        bank_exp,
        hot_buf,
    };
    execute_gpu_cold_waves(&mut ops, (host, mone, lgs), schedule, (lens, spec, geom))
}

fn build_lbl_wave_geom(
    env: &ColdWaveEnv<'_, '_>,
    lbl_ws: &mut LblHostWorkspace,
    (win_m, cap, chunks, any_hot, has_waves): (usize, usize, usize, bool, bool),
) -> (ColdWaveGeom, DevSlice) {
    let h = env.spec.hidden;
    if any_hot && has_waves {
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
    let dm = if in_xhc {
        env.io.x_hc
    } else {
        base.offset_bytes(2 * io_b)
    };
    let io = [base, base.offset_bytes(off_p), base.offset_bytes(io_b)];
    let geom = ColdWaveGeom {
        total_m: win_m,
        prior_init: any_hot,
        mcfg: (
            LBL_META_MAX_GROUPS,
            LBL_WINDOW_TOKENS,
            SIZEOF_LBL_MOE_WAVE_META,
        ),
        io_addrs: io.map(DevSlice::addr),
        moe_mid_addr: env.io.moe_mid.addr(),
        io,
    };
    (geom, dm)
}

/// Executes a pre-planned [`PcieWaveSchedule`] concurrently with CPU sparse-tail work items.
pub(crate) fn run_cold_waves(
    env: &mut ColdWaveEnv<'_, '_>,
    cpu_engine: &CpuMoeEngine,
    owned: Option<&OwnedLayerExperts>,
    schedule: &PcieWaveSchedule,
    cpu_tail: &[ColdCpuWorkItem],
    mode: ColdWaveMode<'_>,
) -> Result<(bool, bool), EngineError> {
    let (h, bank_exp) = (env.spec.hidden, (env.pk.pcie_miss_cap / 2).max(1));
    let (geom, d_meta, x_buf, y_buf, hot_buf, lbl_meta) = match mode {
        ColdWaveMode::Chunk {
            m,
            prior_init,
            mcfg,
            d_meta,
            h_x_norm,
            h_y_cpu,
        } => {
            let io = [env.io.norm, env.io.moe_pair_out, env.io.moe_out];
            let geom = ColdWaveGeom {
                total_m: m,
                prior_init,
                mcfg,
                io_addrs: io.map(DevSlice::addr),
                moe_mid_addr: env.io.moe_mid.addr(),
                io,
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
            let (geom, dm) = build_lbl_wave_geom(
                env,
                lbl_ws,
                (win_m, cap, chunks, any_hot, !schedule.is_empty()),
            );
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
    let (host, mone, lgs, spec) = (owned.host(), owned.mone(), owned.nvfp4_scales(), env.spec);
    let source = owned.source(env.lens);
    let cpu_g = PreparedColdPrefill::build(
        &source,
        spec,
        cpu_tail.iter().map(|it| {
            (
                it.expert_id,
                it.token_indices.as_slice(),
                it.route_weights.as_slice(),
            )
        }),
    )?;
    let (has_cpu, row_b) = (cpu_g.is_some(), geom.total_m * h * 2);
    let (x_u16, y_u16): (&[u16], &mut [u16]) = (
        cast_slice(&x_buf.as_bytes()[..row_b]),
        cast_slice_mut(&mut y_buf.as_bytes_mut()[..row_b]),
    );
    if schedule.is_empty() {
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
            (host, mone, lgs),
            schedule,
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

type SplitWaveBufs<'a> = (
    &'a SplitMoeScratch,
    &'a mut DeviceBuffer,
    &'a PinnedHostBuffer,
    &'a mut PinnedHostBuffer,
);

/// Executes pre-planned SplitPhase (`NemoChonk`) cold waves + CPU sparse tail.
#[expect(
    clippy::too_many_arguments,
    reason = "dispatches pre-planned SplitPhase cold waves over disjoint MoeExecutor fields"
)]
pub(in crate::moe) fn run_split_cold_waves(
    gpu: &mut MoeGpuCtx<'_>,
    sw: &mut SplitWaveStaging,
    cpu_engine: &CpuMoeEngine,
    owned: Option<&OwnedLayerExperts>,
    schedule: &PcieWaveSchedule,
    cpu_tail: &[ColdCpuWorkItem],
    (scratch, d_meta, h_x_norm, h_y_cpu): SplitWaveBufs<'_>,
    (num_experts, top_k, m, lens, spec): (usize, usize, usize, ExpertByteLens, ColdMoeSpec),
    has_hot: bool,
) -> Result<DevSlice, EngineError> {
    let mcfg = sw.wave_meta_cfg();
    let (pk, dsts) = sw.staging_and_dsts();
    let io = PackedMoeIo {
        norm: scratch.d_x,
        moe_mid: scratch.d_moe_mid,
        moe_pair_out: scratch.d_moe_pair_out,
        moe_out: scratch.d_out,
        y_cpu: scratch.d_y_cpu,
        ..PackedMoeIo::default()
    };
    let mut env = ColdWaveEnv {
        gpu,
        pk,
        dsts,
        num_experts,
        top_k,
        lens,
        spec,
        io,
    };
    let mode = ColdWaveMode::Chunk {
        m,
        prior_init: has_hot,
        mcfg,
        d_meta,
        h_x_norm,
        h_y_cpu,
    };
    let (gpu_cold, has_cpu) =
        run_cold_waves(&mut env, cpu_engine, owned, schedule, cpu_tail, mode)?;
    let gpu_wrote = has_hot || gpu_cold;
    if has_cpu {
        gpu.h2d(scratch.d_y_cpu, h_y_cpu, 0, m * spec.hidden * 2)?;
        if gpu_wrote {
            let (list, n) = (gpu.runtime.compute()?, m * spec.hidden);
            let mut scope = gpu.ws_arena.disjoint_scope();
            MiscKernels::new(gpu.catalog).residual_add_f16_inplace(
                list,
                scratch.d_out.borrow_mut::<u16>(&mut scope, n)?,
                scratch.d_y_cpu.borrow_ref::<u16>(&mut scope, n)?,
                m as i32,
                spec.hidden as i32,
                None,
                &[],
            )?;
            return Ok(scratch.d_out);
        }
        return Ok(scratch.d_y_cpu);
    }
    if !gpu_wrote {
        gpu.zero(scratch.d_out, m * spec.hidden * 2)?;
    }
    Ok(scratch.d_out)
}
