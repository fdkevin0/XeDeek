//! Standard routed MoE execution (`MoeExecMode::Standard`): `M=1` decode, `M=2..=8`
//! verify/batch, and `M > 8` prefill chunk paths on [`MoeExecutor`].

use bytemuck::cast_slice;
use xedeek_gpu::{DeviceBuffer, MoeKernels, ROUTE_SPIN_BUDGET_US};

use crate::causal_target::MAX_VERIFY_M;
use crate::moe::cold::ColdEvalWork;
use crate::moe::kernels::{dispatch_m1_moe_pair, HotExpertBiases, PackedMoeIo};
use crate::moe::loader::{
    dev_addr, dispatch_resident_moe_step, route_slices, try_build_prefill_hot_on_dev,
    LayerColdBank, MoeExecConfig, MoeExecMode, MoeGpuCtx, ResidentMoeBufs, RoutedStep,
    SwapExecMode,
};
use crate::moe::meta::{build_batch_hot_meta_dev, record_prefill_rows, MoeMetaTarget, MoePass};
use crate::moe::packs::MAX_ROUTED_EXPERTS_CAP;
use crate::moe::plan::{
    plan_moe_step, MoeRoutes, MoeStepConfig, ResidencySnapshot, WavePlanConfig,
    EPLB_DEFAULT_MAX_SWAPS,
};
use crate::moe::waves::{
    read_prefill_gpu_min_toks_env, run_chunk_cold_waves, split_prefill_uses_waves,
};
use crate::EngineError;

use super::MoeExecutor;

impl MoeExecutor {
    /// Dispatches standard routed MoE for `m == 1`, `2..=8` verify/batch, or `m > 8` prefill chunks.
    pub(crate) fn exec_routed(
        &mut self,
        s: &RoutedStep<'_>,
        gpu: &mut MoeGpuCtx<'_>,
    ) -> Result<(), EngineError> {
        self.finish_pending_promotion(Some(s.moe_idx))?;
        let vb = matches!(
            self.cfg.mode,
            MoeExecMode::Standard {
                enable_verify_batch: true,
                ..
            }
        );
        let lcap = self.layer_hot_cap(s.moe_idx);
        if lcap == self.cfg.num_experts {
            let bufs = ResidentMoeBufs {
                d_slot_row: self.slot_row_addr(s.moe_idx)?,
                d_batch_meta: vb
                    .then(|| dev_addr(self.d_dev_hot_batch_meta.as_ref(), "batch_meta"))
                    .transpose()?,
                prefill_target: MoeMetaTarget::flat_prefill(dev_addr(
                    self.d_prefill_moe_meta.as_ref(),
                    "prefill_meta",
                )?),
                biases: HotExpertBiases::default(),
            };
            let (gu_quant, dn_quant) = self.layer_quants(s.moe_idx);
            let lcfg = MoeExecConfig {
                gu_quant,
                dn_quant,
                ..self.cfg
            };
            if dispatch_resident_moe_step(gpu.catalog, gpu.runtime.compute()?, &lcfg, s, bufs)? {
                return Ok(());
            }
        }
        if s.pass == MoePass::Verify && lcap < self.cfg.num_experts {
            self.verify_routes.mark_pending();
        }
        if s.m == 1 {
            self.exec_routed_m1(s, gpu)
        } else if s.m <= MAX_VERIFY_M && vb {
            self.exec_routed_verify_batch(s, gpu)
        } else {
            self.exec_routed_prefill_chunk(s, gpu)
        }
    }

    fn enqueue_std_d2h(
        &mut self,
        gpu: &mut MoeGpuCtx<'_>,
        s: &RoutedStep<'_>,
        copy_x: bool,
    ) -> Result<(), EngineError> {
        let srcs = (
            s.d_norm,
            s.sc.d_router_ids,
            s.sc.d_router_wts,
            Some(s.sc.d_router_keff),
        );
        self.enqueue_route_d2h(gpu.ws_arena, gpu.runtime.compute()?, srcs, s.m, copy_x)
    }

    fn exec_routed_m1(
        &mut self,
        s: &RoutedStep<'_>,
        gpu: &mut MoeGpuCtx<'_>,
    ) -> Result<(), EngineError> {
        let (tk, sc, lcap) = (self.cfg.top_k, s.sc, self.layer_hot_cap(s.moe_idx));
        self.enqueue_std_d2h(gpu, s, true)?;
        if lcap > 0 {
            let (sr, list) = (self.slot_row_addr(s.moe_idx)?, gpu.runtime.compute()?);
            list.set_profile_tag(crate::telemetry::op_profiler::OP_TAG_MOE_ROUTER_PACK);
            MoeKernels::new(gpu.catalog).moe_build_hot_pack_dev(
                list,
                sc.d_router_ids.addr(),
                sc.d_router_wts.addr(),
                self.h_keff
                    .is_some()
                    .then(|| sc.d_router_keff.opt_addr())
                    .flatten(),
                sr,
                sc.d_hot_slots.addr(),
                sc.d_hot_wts.addr(),
                Some(sc.d_hot_cnt.addr()),
                tk as i32,
                None,
                &[],
            )?;
            let io = (
                s.d_norm.addr(),
                sc.d_moe_mid.addr(),
                s.d_res.addr(),
                s.accumulate_out.then_some(s.d_res.addr()),
            );
            let act = (sc.d_hot_slots.addr(), sc.d_hot_wts.addr(), tk as i32);
            let mut d = self
                .cfg
                .m1_dispatch(s.hot, HotExpertBiases::default(), io, act);
            d.quants = self.layer_quants(s.moe_idx);
            dispatch_m1_moe_pair(gpu.catalog, list, &d, None)?;
            list.flush()?;
        }
        self.ev_route.wait_bounded_spin_us(ROUTE_SPIN_BUDGET_US)?;
        let (ke, (ids, wts)) = (
            self.read_keff(0),
            route_slices(&self.h_ids, &self.h_wts, tk),
        );
        self.verify_routes.record_pass(
            s.pass,
            &mut self.residency,
            s.moe_idx,
            tk,
            std::iter::once(&ids[..ke]),
        )?;
        if s.pass.is_decode() {
            self.eplb_pacing.record_decode_step(s.moe_idx);
        }
        let want_eplb = s.pass == MoePass::Decode && self.cfg.enable_eplb && lcap > 0;
        let plan = self.eplb_pacing.plan_step(
            &self.residency,
            self.pending_promo,
            MoeRoutes::new(1, ke, &ids[..ke], &wts[..ke], None),
            s.moe_idx,
            (lcap, lcap > 0),
            (want_eplb, EPLB_DEFAULT_MAX_SWAPS),
            MoeStepConfig::device_cpu_only(false),
        )?;
        if !plan.cold_cpu.is_empty() {
            let (dst, acc) = if lcap > 0 || s.accumulate_out {
                (sc.d_y_cpu, Some(s.d_res))
            } else {
                (s.d_res, None)
            };
            self.eval_cold(
                Some(s.moe_idx),
                None,
                ColdEvalWork::M1(&plan.cold_cpu),
                dst,
                acc,
                gpu,
            )?;
        } else if lcap == 0 && !s.accumulate_out {
            gpu.zero(s.d_res, self.cfg.hidden * 2)?;
        }
        if !plan.bcs_swaps.is_empty() {
            self.submit_swaps(
                &plan.bcs_swaps,
                gpu.weight_arena,
                gpu.runtime,
                |i| SwapExecMode::DeferredCopy {
                    wait_hot_moe: i == 0,
                    emit_barrier: i == 0,
                },
                |_| *s.hot,
            )?;
        }
        Ok(())
    }

    fn exec_routed_verify_batch(
        &mut self,
        s: &RoutedStep<'_>,
        gpu: &mut MoeGpuCtx<'_>,
    ) -> Result<(), EngineError> {
        let (tk, lcap) = (self.cfg.top_k, self.layer_hot_cap(s.moe_idx));
        self.enqueue_std_d2h(gpu, s, true)?;
        if lcap > 0 {
            let dm = dev_addr(self.d_dev_hot_batch_meta.as_ref(), "batch_meta")?;
            let (sr, list) = (self.slot_row_addr(s.moe_idx)?, gpu.runtime.compute()?);
            list.set_profile_tag(crate::telemetry::op_profiler::OP_TAG_MOE_ROUTER_PACK);
            let r = (
                s.sc.d_router_ids.addr(),
                s.sc.d_router_wts.addr(),
                self.h_keff
                    .is_some()
                    .then(|| s.sc.d_router_keff.opt_addr())
                    .flatten(),
            );
            let meta = build_batch_hot_meta_dev(gpu.catalog, list, r, sr, dm, (s.m, tk))?;
            self.launch_grouped_hot(
                s.moe_idx,
                gpu.catalog,
                list,
                s.hot,
                (meta, s.grouped_io(), s.m),
                None,
            )?;
            list.flush()?;
        }
        self.ev_route.wait_bounded_spin_us(ROUTE_SPIN_BUDGET_US)?;
        let (ids_all, wts_all) = route_slices(&self.h_ids, &self.h_wts, s.m * tk);
        let mut rows = [&[][..]; MAX_VERIFY_M];
        for (t, ids) in rows[..s.m].iter_mut().enumerate() {
            *ids = &ids_all[t * tk..t * tk + self.read_keff(t)];
        }
        self.verify_routes.record_pass(
            s.pass,
            &mut self.residency,
            s.moe_idx,
            tk,
            rows[..s.m].iter().copied(),
        )?;
        if s.pass.is_decode() {
            self.eplb_pacing.record_decode_step(s.moe_idx);
        }
        let keff = self
            .h_keff
            .as_ref()
            .map(|h| cast_slice(&h.as_bytes()[..s.m * 4]));
        let plan = self.eplb_pacing.plan_step(
            &self.residency,
            self.pending_promo,
            MoeRoutes::new(s.m, tk, ids_all, wts_all, keff),
            s.moe_idx,
            (lcap, lcap > 0),
            (false, 0),
            MoeStepConfig::device_cpu_only(false),
        )?;
        if !plan.cold_cpu.is_empty() {
            let (dst, acc) = if lcap > 0 || s.accumulate_out {
                (s.sc.d_y_cpu, Some(s.d_res))
            } else {
                (s.d_res, None)
            };
            self.eval_cold(
                Some(s.moe_idx),
                None,
                ColdEvalWork::Batch {
                    m: s.m,
                    items: &plan.cold_cpu,
                },
                dst,
                acc,
                gpu,
            )?;
        } else if lcap == 0 && !s.accumulate_out {
            gpu.zero(s.d_res, s.m * self.cfg.hidden * 2)?;
        }
        Ok(())
    }

    fn exec_routed_prefill_chunk(
        &mut self,
        s: &RoutedStep<'_>,
        gpu: &mut MoeGpuCtx<'_>,
    ) -> Result<(), EngineError> {
        let lcap = self.layer_hot_cap(s.moe_idx);
        let (num_e, tk, hybrid) = (
            self.cfg.num_experts,
            self.cfg.top_k,
            lcap < self.cfg.num_experts,
        );
        let pref_base = (lcap > 0 && self.d_slot_table.is_some())
            .then(|| {
                self.d_prefill_moe_meta
                    .as_ref()
                    .map(DeviceBuffer::device_addr)
            })
            .flatten();
        if hybrid || pref_base.is_none() {
            self.enqueue_std_d2h(gpu, s, hybrid)?;
        }
        let mut gpu_hot = false;
        if let Some(base) = pref_base {
            let sr = self.slot_row_addr(s.moe_idx)?;
            if let Some(meta) = try_build_prefill_hot_on_dev(gpu, s, sr, base, (num_e, tk))? {
                let list = gpu.runtime.compute()?;
                self.launch_grouped_hot(
                    s.moe_idx,
                    gpu.catalog,
                    list,
                    s.hot,
                    (meta, s.grouped_io(), s.m),
                    None,
                )?;
                if hybrid {
                    list.flush()?;
                }
                gpu_hot = true;
            }
        }
        if !hybrid && gpu_hot {
            return Ok(());
        }
        self.ev_route.wait()?;
        let (ids, wts) = route_slices(&self.h_ids, &self.h_wts, s.m * tk);
        let keff = self
            .h_keff
            .as_ref()
            .map(|h| cast_slice(&h.as_bytes()[..s.m * 4]));
        if hybrid {
            record_prefill_rows(&mut self.residency, s.moe_idx, s.m, tk, ids, keff)?;
        }
        let wave_cfg = self.prefill_wave_cfg(s.moe_idx, s.m, hybrid);
        let sr = &self.h_slot_table[s.moe_idx * num_e..(s.moe_idx + 1) * num_e];
        let step_cfg = if gpu_hot {
            MoeStepConfig::prefill_device_hot(wave_cfg)
        } else {
            MoeStepConfig::prefill(wave_cfg)
        };
        let plan = plan_moe_step(
            MoeRoutes::new(s.m, tk, ids, wts, keff),
            ResidencySnapshot::new(s.moe_idx, num_e, lcap, sr)
                .with_non_streamable(self.residency.non_promotable_slice(s.moe_idx as u32)),
            0,
            step_cfg,
        )?;
        let mut has_hot = gpu_hot;
        if !gpu_hot {
            let ng = plan
                .hot_gpu
                .encode_prefill_meta(self.h_meta_stage.as_bytes_mut(), s.m);
            if ng > 0 {
                self.upload_prefill_meta_and_launch(
                    s.moe_idx,
                    gpu,
                    s.hot,
                    s.grouped_io(),
                    (ng, s.m),
                )?;
                has_hot = true;
            }
        }
        self.finish_prefill_cold(s, gpu, &plan, has_hot || s.accumulate_out)
    }

    fn finish_prefill_cold(
        &mut self,
        s: &RoutedStep<'_>,
        gpu: &mut MoeGpuCtx<'_>,
        plan: &crate::moe::plan::MoeStepPlan,
        prior_init: bool,
    ) -> Result<(), EngineError> {
        if !plan.pcie_waves.is_empty() {
            return self.exec_prefill_cold_waves(
                s,
                gpu,
                &plan.pcie_waves,
                &plan.cold_cpu,
                prior_init,
            );
        }
        if !plan.cold_cpu.is_empty() {
            let (dst, acc) = if prior_init {
                (s.sc.d_y_cpu, Some(s.d_res))
            } else {
                (s.d_res, None)
            };
            let work = ColdEvalWork::Prefill {
                m: s.m,
                items: &plan.cold_cpu,
            };
            self.eval_cold(Some(s.moe_idx), None, work, dst, acc, gpu)?;
        } else if !prior_init {
            gpu.zero(s.d_res, s.m * self.cfg.hidden * 2)?;
        }
        Ok(())
    }

    fn prefill_wave_cfg(&self, moe_idx: usize, m: usize, hybrid: bool) -> Option<WavePlanConfig> {
        let sw = self.split_wave.as_ref()?;
        let has_owned = self
            .cold_layers
            .get(moe_idx)
            .and_then(LayerColdBank::owned)
            .is_some();
        let can_wave = self.d_prefill_moe_meta.is_some() && has_owned;
        split_prefill_uses_waves(m, hybrid, can_wave).then(|| {
            let layer_lens = self.layer_lens(moe_idx);
            WavePlanConfig::chunk(
                layer_lens.total_bytes(),
                sw.pcie_miss_cap(),
                sw.can_stream(layer_lens),
                read_prefill_gpu_min_toks_env(),
                (m * self.cfg.top_k, sw.wave_meta_cfg().0, m),
            )
        })
    }

    fn exec_prefill_cold_waves(
        &mut self,
        s: &RoutedStep<'_>,
        gpu: &mut MoeGpuCtx<'_>,
        waves: &crate::moe::plan::PcieWaveSchedule,
        cold_cpu: &[crate::moe::plan::ColdCpuWorkItem],
        prior_init: bool,
    ) -> Result<(), EngineError> {
        let (layer_lens, layer_spec) =
            (self.layer_lens(s.moe_idx), self.layer_cold_spec(s.moe_idx));
        let owned = self
            .cold_layers
            .get(s.moe_idx)
            .and_then(LayerColdBank::owned);
        let sw = self
            .split_wave
            .as_mut()
            .ok_or_else(|| EngineError::Runtime("missing split_wave".into()))?;
        let d_meta = self
            .d_prefill_moe_meta
            .as_mut()
            .ok_or_else(|| EngineError::Runtime("missing prefill_meta".into()))?;
        let io = PackedMoeIo {
            norm: s.d_norm,
            moe_mid: s.sc.d_moe_mid,
            moe_pair_out: s.sc.d_moe_pair_out,
            moe_out: s.d_res,
            y_cpu: s.sc.d_y_cpu,
            ..PackedMoeIo::default()
        };
        let _ = run_chunk_cold_waves(
            gpu,
            sw,
            &self.cpu_engine,
            owned,
            waves,
            cold_cpu,
            (io, d_meta, &self.h_x_norm, &mut self.h_y_cpu),
            (
                self.cfg.num_experts,
                self.cfg.top_k,
                s.m,
                layer_lens,
                layer_spec,
            ),
            prior_init,
        )?;
        Ok(())
    }

    fn read_keff(&self, token_idx: usize) -> usize {
        self.h_keff
            .as_ref()
            .map_or(self.cfg.top_k, |h| {
                cast_slice::<u8, i32>(h.as_bytes())[token_idx].max(0) as usize
            })
            .min(self.cfg.top_k)
            .min(MAX_ROUTED_EXPERTS_CAP)
    }
}
