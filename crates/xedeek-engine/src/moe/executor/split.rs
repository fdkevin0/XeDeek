//! Split-phase MoE execution (`MoeExecMode::SplitPhase`): asynchronous route D2H followed
//! by single-token, grouped hot + CPU cold, or 2-bank PCIe wave dispatch on [`MoeExecutor`].

use bytemuck::cast_slice;
use xedeek_gpu::{DeviceArena, ImmediateList, ROUTE_SPIN_BUDGET_US};

use crate::causal_target::DevSlice;
use crate::moe::cold::ColdEvalWork;
use crate::moe::kernels::{dispatch_m1_moe_pair, GroupedMoeIo, HotExpertBiases, PackedMoeIo};
use crate::moe::loader::{
    route_slices, LayerColdBank, MoeExecMode, MoeGpuCtx, SplitMoeScratch, SplitRoutedStep,
    SwapExecMode,
};
use crate::moe::meta::GroupedHotMeta;
use crate::moe::packs::MAX_ROUTED_EXPERTS_CAP;
use crate::moe::plan::{
    ColdCpuWorkItem, ColdPlanMode, GroupedHotCsr, HotGpuPlan, HotPlanMode, MoeRoutes,
    MoeStepConfig, MoeStepPlan, WavePlanConfig,
};
use crate::moe::waves::{
    read_prefill_gpu_min_toks_env, run_chunk_cold_waves, split_prefill_uses_waves,
};
use crate::EngineError;

use super::{MoeExecutor, RouteProbe};

impl MoeExecutor {
    pub(crate) fn begin_split_route_d2h(
        &mut self,
        ws_arena: &DeviceArena,
        list: &mut ImmediateList,
        sc: &SplitMoeScratch,
        m: usize,
    ) -> Result<(), EngineError> {
        self.enqueue_route_d2h(
            ws_arena,
            list,
            (sc.d_x, sc.d_router_ids, sc.d_router_wts, None),
            m,
            true,
        )
    }

    pub(crate) fn finish_split_routed(
        &mut self,
        s: &SplitRoutedStep<'_>,
        gpu: &mut MoeGpuCtx<'_>,
    ) -> Result<(DevSlice, Option<RouteProbe>), EngineError> {
        self.ev_route.wait_bounded_spin_us(ROUTE_SPIN_BUDGET_US)?;
        let (m, tk) = (s.m, self.cfg.top_k);
        let eplb_max_m = match self.cfg.mode {
            MoeExecMode::SplitPhase { eplb_max_m, .. } => eplb_max_m,
            MoeExecMode::Standard { .. } => 0,
        };
        let ml = s.moe_layer_idx.unwrap_or(0);
        let lcap = self.layer_hot_cap(ml);
        let has_hot_pool = s.cold_override.is_none() && s.moe_layer_idx.is_some() && lcap > 0;
        if has_hot_pool {
            self.finish_pending_promotion(s.moe_layer_idx)?;
        }
        let (ids, wts) = route_slices(&self.h_ids, &self.h_wts, m * tk);
        let probe = s.want_probe.then(|| {
            (
                ids[(m - 1) * tk..m * tk].to_vec(),
                wts[(m - 1) * tk..m * tk].to_vec(),
            )
        });
        if has_hot_pool && m <= eplb_max_m {
            if let Some(moe_idx) = s.moe_layer_idx {
                let _ = self
                    .residency
                    .record_decode_round(moe_idx as u32, ids, m, tk);
                self.eplb_pacing.record_decode_step(moe_idx);
            }
        }
        let want_eplb =
            has_hot_pool && m <= eplb_max_m && self.cfg.enable_eplb && self.pending_promo.is_none();
        let has_owned = s.cold_override.is_some()
            || s.moe_layer_idx
                .and_then(|i| self.cold_layers.get(i).and_then(LayerColdBank::owned))
                .is_some();
        let can_wave = self.split_wave.is_some() && self.d_prefill_moe_meta.is_some() && has_owned;
        let wave_cfg = split_prefill_uses_waves(m, true, can_wave).then(|| {
            let sw = self.split_wave.as_ref().expect("split_wave checked");
            WavePlanConfig::chunk(
                self.expert_lens.total_bytes(),
                sw.pcie_miss_cap(),
                sw.can_stream(self.expert_lens),
                read_prefill_gpu_min_toks_env(),
                (m * tk, sw.wave_meta_cfg().0, m),
            )
        });
        let step_cfg = MoeStepConfig {
            hot_mode: if m == 1 {
                HotPlanMode::SingleToken
            } else {
                HotPlanMode::DenseStrideM
            },
            cold_mode: if m == 1 {
                ColdPlanMode::CpuOrderPreserving
            } else {
                ColdPlanMode::MultiTokenCsr(wave_cfg)
            },
            strict_bounds: false,
        };
        let plan = self.eplb_pacing.plan_step(
            &self.residency,
            self.pending_promo,
            MoeRoutes::new(m, tk, ids, wts, None),
            ml,
            (lcap, has_hot_pool),
            (want_eplb, 1),
            step_cfg,
        )?;
        let sig_eplb = !plan.bcs_swaps.is_empty();
        let (src, has_hot) = if m == 1 {
            self.submit_split_m1(s, gpu, &plan.hot_gpu, &plan.cold_cpu, sig_eplb)?
        } else {
            self.submit_split_grouped(s, gpu, &plan, sig_eplb)?
        };
        if sig_eplb {
            self.submit_swaps(
                &plan.bcs_swaps,
                gpu.weight_arena,
                gpu.runtime,
                |i| SwapExecMode::DeferredCopy {
                    wait_hot_moe: i == 0 && has_hot,
                    emit_barrier: false,
                },
                |_| *s.hot,
            )?;
        }
        Ok((src, probe))
    }

    fn upload_staged_h2d(
        &mut self,
        ws_arena: &mut DeviceArena,
        list: &mut ImmediateList,
        pairs: &[(DevSlice, usize, &[u8])],
    ) -> Result<(), EngineError> {
        for &(dst, off, src) in pairs {
            self.h_meta_stage.as_bytes_mut()[off..off + src.len()].copy_from_slice(src);
            dst.copy_h2d(
                ws_arena,
                list,
                &self.h_meta_stage,
                off,
                src.len(),
                None,
                &[],
            )?;
        }
        Ok(())
    }

    fn submit_split_m1(
        &mut self,
        s: &SplitRoutedStep<'_>,
        gpu: &mut MoeGpuCtx<'_>,
        hot_gpu: &HotGpuPlan,
        cold_cpu: &[ColdCpuWorkItem],
        sig_eplb: bool,
    ) -> Result<(DevSlice, bool), EngineError> {
        let has_cold = !cold_cpu.is_empty();
        if has_cold {
            self.eval_cold(
                s.moe_layer_idx,
                s.cold_override,
                ColdEvalWork::M1(cold_cpu),
                s.sc.d_y_cpu,
                None,
                gpu,
            )?;
        }
        let HotGpuPlan::SingleToken {
            slots: hot_s,
            weights: hot_w,
        } = hot_gpu
        else {
            return Ok((s.sc.d_y_cpu, false));
        };
        if sig_eplb {
            self.ev_hot_moe.reset()?;
        }
        let (list, sc) = (gpu.runtime.compute()?, s.sc);
        let pairs = [
            (sc.d_hot_ids, 0, cast_slice(hot_s)),
            (sc.d_hot_wts, MAX_ROUTED_EXPERTS_CAP * 4, cast_slice(hot_w)),
        ];
        self.upload_staged_h2d(gpu.ws_arena, list, &pairs)?;
        let io = (
            sc.d_x.addr(),
            sc.d_moe_mid.addr(),
            sc.d_out.addr(),
            has_cold.then_some(sc.d_y_cpu.addr()),
        );
        let act = (sc.d_hot_ids.addr(), sc.d_hot_wts.addr(), hot_s.len() as i32);
        let d = self
            .cfg
            .m1_dispatch(s.hot, HotExpertBiases::default(), io, act);
        dispatch_m1_moe_pair(gpu.catalog, list, &d, sig_eplb.then_some(&self.ev_hot_moe))?;
        Ok((sc.d_out, true))
    }

    fn upload_and_launch_split_hot(
        &mut self,
        s: &SplitRoutedStep<'_>,
        gpu: &mut MoeGpuCtx<'_>,
        csr: &GroupedHotCsr,
        residual_add: Option<u64>,
        sig_eplb: bool,
    ) -> Result<(), EngineError> {
        if sig_eplb {
            self.ev_hot_moe.reset()?;
        }
        let (m, tk, sc) = (s.m, self.cfg.top_k, s.sc);
        let list = gpu.runtime.compute()?;
        let srcs: [&[u8]; 7] = [
            cast_slice(&csr.slots),
            cast_slice(&csr.cnts),
            cast_slice(&csr.tids),
            cast_slice(&csr.pids),
            cast_slice(&csr.wts),
            cast_slice(&csr.tok_cnt),
            cast_slice(&csr.tok_pair_ids),
        ];
        let mut off = 0;
        let pairs: [(DevSlice, usize, &[u8]); 7] = std::array::from_fn(|i| {
            let p = (sc.d_grp[i], off, srcs[i]);
            off += srcs[i].len();
            p
        });
        self.upload_staged_h2d(gpu.ws_arena, list, &pairs)?;
        let d = &sc.d_grp;
        let meta = GroupedHotMeta {
            slots: d[0].addr(),
            cnt: d[1].addr(),
            tids: d[2].addr(),
            pids: d[3].addr(),
            wts: d[4].addr(),
            hcnt: d[5].addr(),
            hpids: d[6].addr(),
            num_groups: csr.slots.len() as i32,
            group_stride: m as i32,
            tok_pair_stride: tk as i32,
        };
        let io = GroupedMoeIo {
            x: sc.d_x.addr(),
            mid: sc.d_moe_mid.addr(),
            pair_out: sc.d_moe_pair_out.addr(),
            y: sc.d_out.addr(),
            residual_add,
        };
        self.launch_grouped_hot(
            s.moe_layer_idx.unwrap_or(0),
            gpu.catalog,
            list,
            s.hot,
            (meta, io, m),
            sig_eplb.then_some(&self.ev_hot_moe),
        )
    }

    fn submit_split_grouped(
        &mut self,
        s: &SplitRoutedStep<'_>,
        gpu: &mut MoeGpuCtx<'_>,
        plan: &MoeStepPlan,
        sig_eplb: bool,
    ) -> Result<(DevSlice, bool), EngineError> {
        let (m, tk, sc) = (s.m, self.cfg.top_k, s.sc);
        if !plan.pcie_waves.is_empty() {
            let has_hot = if let HotGpuPlan::DenseCsr(ref csr) = plan.hot_gpu {
                self.upload_and_launch_split_hot(s, gpu, csr, None, sig_eplb)?;
                true
            } else {
                false
            };
            let owned = s.cold_override.or_else(|| {
                s.moe_layer_idx
                    .and_then(|i| self.cold_layers.get(i).and_then(LayerColdBank::owned))
            });
            let sw = self
                .split_wave
                .as_mut()
                .ok_or_else(|| EngineError::Runtime("missing split_wave".into()))?;
            let d_meta = self
                .d_prefill_moe_meta
                .as_mut()
                .ok_or_else(|| EngineError::Runtime("missing prefill_meta".into()))?;
            let io = PackedMoeIo {
                norm: sc.d_x,
                moe_mid: sc.d_moe_mid,
                moe_pair_out: sc.d_moe_pair_out,
                moe_out: sc.d_out,
                y_cpu: sc.d_y_cpu,
                ..PackedMoeIo::default()
            };
            let out = run_chunk_cold_waves(
                gpu,
                sw,
                &self.cpu_engine,
                owned,
                &plan.pcie_waves,
                &plan.cold_cpu,
                (io, d_meta, &self.h_x_norm, &mut self.h_y_cpu),
                (
                    self.cfg.num_experts,
                    tk,
                    m,
                    self.expert_lens,
                    self.cfg.cold_moe_spec(),
                ),
                has_hot,
            )?;
            return Ok((out, has_hot));
        }
        let has_cold = !plan.cold_cpu.is_empty();
        if has_cold {
            self.eval_cold(
                s.moe_layer_idx,
                s.cold_override,
                ColdEvalWork::Prefill {
                    m,
                    items: &plan.cold_cpu,
                },
                sc.d_y_cpu,
                None,
                gpu,
            )?;
        }
        let HotGpuPlan::DenseCsr(ref csr) = plan.hot_gpu else {
            return Ok((sc.d_y_cpu, false));
        };
        self.upload_and_launch_split_hot(
            s,
            gpu,
            csr,
            has_cold.then_some(sc.d_y_cpu.addr()),
            sig_eplb,
        )?;
        Ok((sc.d_out, true))
    }
}
