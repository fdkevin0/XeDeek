//! Packed-route MoE execution paths on [`MoeExecutor`]: single-D2H decode/verify steps,
//! external 100%-CPU cold layers, chunked prefill with 2-bank PCIe cold waves, and LBL Phase A/B.

use std::time::Instant;

use xedeek_core::ModelConfig;
use xedeek_gpu::{DeviceArena, PinnedHostBuffer, ROUTE_SPIN_BUDGET_US};

use crate::causal_target::{DevSlice, MAX_VERIFY_M};
use crate::moe::cold::{ColdEvalWork, ColdMoeSpec, HotExpertSlices};
use crate::moe::kernels::{
    dispatch_resident_packed_moe, dispatch_shared_and_hot_packed, PackedLayerStep, PackedMoeIo,
    Router512Dispatch, RouterTarget,
};
use crate::moe::loader::{
    copy_prefill_pack_d2h, dev_addr, dispatch_prefill_route_and_shared, run_cold_work, MoeGpuCtx,
    OwnedLayerExperts, PackedWaveStaging, SwapExecMode,
};
use crate::moe::meta::{record_prefill_rows, MoePass};
use crate::moe::packs::{
    batch_routed_slices, prefill_routed_slices, RoutedPack, MAX_ROUTED_EXPERTS_CAP,
    PREFILL_CHUNK_M, PREFILL_META_MAX_GROUPS, SIZEOF_BATCH_ROUTED_PACK, SIZEOF_PREFILL_MOE_META,
    SIZEOF_PREFILL_ROUTED_PACK, SIZEOF_ROUTED_PACK,
};
use crate::moe::plan::{
    plan_moe_step, ColdCpuWorkItem, MoeRoutes, MoeStepConfig, MoeStepPlan, ResidencySnapshot,
    WavePlanConfig, EPLB_DEFAULT_MAX_SWAPS,
};
use crate::moe::waves::{
    lbl_phase_b, packed_can_stream, read_prefill_gpu_min_toks_env, run_cold_waves, ColdWaveEnv,
    ColdWaveMode, LblHostWorkspace, PcieDsts, WaveStagingRef,
};
use crate::telemetry::step_metrics::{EngineStepTracker, StepEvent};
use crate::EngineError;

use super::MoeExecutor;

impl MoeExecutor {
    fn packed(&self) -> Result<&PackedWaveStaging, EngineError> {
        self.packed
            .as_ref()
            .ok_or_else(|| EngineError::Runtime("expected Packed staging".into()))
    }

    /// Runs a 100%-CPU cold-offloaded packed MoE layer (`d_slot_row`, external host bank, optional
    /// shared expert) using this executor's pinned staging buffers and `CpuMoeEngine`.
    pub(crate) fn exec_external_cold_packed(
        &mut self,
        s: &PackedLayerStep<'_>,
        gpu: &mut MoeGpuCtx<'_>,
        d_slot_row: u64,
        (pack_arena, d_pack, d_meta, h_pack): (
            &DeviceArena,
            DevSlice,
            DevSlice,
            &mut PinnedHostBuffer,
        ),
        host: &OwnedLayerExperts,
    ) -> Result<(), EngineError> {
        let (h, inter, tk, num_e) = (
            s.cfg.hidden_size as usize,
            s.cfg.moe.moe_intermediate_size as usize,
            s.cfg.moe.num_experts_per_tok as usize,
            s.cfg.moe.num_experts as usize,
        );
        let l = gpu.runtime.compute()?;
        let t = RouterTarget::Batch(d_pack.addr(), d_meta.addr(), false, false);
        Router512Dispatch::dispatch_routed(gpu.catalog, l, s, d_slot_row, t)?;
        self.ev_route.reset()?;
        s.io.norm.copy_d2h(
            gpu.ws_arena,
            l,
            &mut self.h_x_norm,
            0,
            s.m * h * 2,
            None,
            &[],
        )?;
        d_pack.copy_d2h(
            pack_arena,
            l,
            h_pack,
            0,
            SIZEOF_BATCH_ROUTED_PACK,
            Some(&self.ev_route),
            &[],
        )?;
        if let Some(sh) = s.shared {
            sh.dispatch(
                (gpu.catalog, gpu.weight_arena, gpu.ws_arena),
                l,
                s,
                (false, false),
            )?;
        }
        self.ev_route.wait_bounded_spin_us(ROUTE_SPIN_BUDGET_US)?;
        let (ids, wts, keff) = batch_routed_slices(h_pack.as_bytes());
        let plan = plan_moe_step(
            MoeRoutes::new(s.m, tk, ids, wts, Some(keff)),
            ResidencySnapshot::new(0, num_e, 0, &[]),
            0,
            MoeStepConfig::device_cpu_only(false),
        )?;
        if plan.cold_cpu.is_empty() {
            gpu.zero(s.io.moe_out, s.m * h * 2)?;
        } else {
            let (gq, dq) = s.quants;
            let lens = self.cfg.lens_for(gq, dq);
            let spec = ColdMoeSpec {
                gu_quant: gq,
                dn_quant: dq,
                hidden: h,
                inter,
                activation: self.cfg.activation,
            };
            run_cold_work(
                (&self.cpu_engine, &self.h_x_norm, &mut self.h_y_cpu),
                host,
                (lens, spec),
                ColdEvalWork::Batch {
                    m: s.m,
                    items: &plan.cold_cpu,
                },
                s.io.moe_out,
                (None, None),
                gpu,
            )?;
        }
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "dispatches resident fast path for packed-route MoE step with telemetry"
    )]
    fn dispatch_packed_resident_step(
        &self,
        s: &PackedLayerStep<'_>,
        gpu: &mut MoeGpuCtx<'_>,
        d_slot_row: u64,
        batch_addrs: Option<(u64, u64)>,
        (use_batch, allow_fused, record_metrics): (bool, bool, bool),
        telemetry: Option<(&mut EngineStepTracker, u64)>,
        on_inject: impl FnOnce(&mut MoeGpuCtx<'_>, bool, bool) -> Result<(), EngineError>,
    ) -> Result<(), EngineError> {
        let (num_e, top_k) = (self.cfg.num_experts, self.cfg.top_k);
        let g = (gpu.catalog, &*gpu.weight_arena, &mut *gpu.ws_arena);
        let l = gpu.runtime.compute()?;
        dispatch_resident_packed_moe(g, l, s, d_slot_row, batch_addrs, (0, 0), allow_fused)?;
        if s.hc_plan.is_none() {
            on_inject(gpu, true, false)?;
        }
        if let Some((tr, exp_b)) = telemetry {
            let hu = if use_batch {
                (s.m * top_k).min(num_e)
            } else {
                top_k
            } as u64;
            let ev = StepEvent::Moe(
                record_metrics,
                use_batch && record_metrics,
                [hu, 0, 0],
                exp_b,
            );
            tr.record(ev);
        }
        Ok(())
    }

    fn enqueue_packed_route_d2h(
        &mut self,
        s: &PackedLayerStep<'_>,
        gpu: &mut MoeGpuCtx<'_>,
        use_batch: bool,
        has_hot: bool,
    ) -> Result<(), EngineError> {
        self.ev_route.reset()?;
        if has_hot {
            self.ev_hot_moe.reset()?;
        }
        if self.cold_layers[s.layer].owned().is_some() {
            gpu.d2h(
                s.io.norm,
                &mut self.h_x_norm,
                0,
                s.m * self.cfg.hidden * 2,
                None,
            )?;
        }
        if use_batch {
            let pk = self
                .packed
                .as_mut()
                .ok_or_else(|| EngineError::Runtime("expected Packed staging".into()))?;
            let (d_b, h_b) = pk
                .d_batch_pack
                .as_ref()
                .zip(pk.h_batch_pack.as_mut())
                .ok_or_else(|| EngineError::Runtime("missing batch routed pack".into()))?;
            gpu.runtime.compute()?.copy_d2h(
                h_b,
                d_b,
                SIZEOF_BATCH_ROUTED_PACK,
                Some(&self.ev_route),
                &[],
            )?;
        } else {
            gpu.d2h(
                s.io.routed_pack,
                &mut self.h_ids,
                0,
                SIZEOF_ROUTED_PACK,
                Some(&self.ev_route),
            )?;
        }
        Ok(())
    }

    fn plan_packed_step(
        &mut self,
        s: &PackedLayerStep<'_>,
        (lcap, has_hot, use_batch, record_metrics): (usize, bool, bool, bool),
        pass: MoePass,
    ) -> Result<(MoeStepPlan, bool), EngineError> {
        let (num_e, top_k) = (self.cfg.num_experts, self.cfg.top_k);
        let want_eplb = pass == MoePass::Decode && self.cfg.enable_eplb && lcap > 0 && lcap < num_e;
        if use_batch {
            let hb = self
                .packed
                .as_ref()
                .and_then(|pk| pk.h_batch_pack.as_ref())
                .ok_or_else(|| EngineError::Runtime("missing h_batch_pack".into()))?;
            let (ids, wts, keff) = batch_routed_slices(hb.as_bytes());
            let mut rows = [&[][..]; MAX_VERIFY_M];
            for (t, &kr) in keff.iter().enumerate().take(s.m) {
                let r = t * top_k
                    ..t * top_k + (kr.max(0) as usize).min(top_k).min(MAX_ROUTED_EXPERTS_CAP);
                rows[t] = &ids[r];
            }
            self.verify_routes.record_pass(
                pass,
                &mut self.residency,
                s.layer,
                top_k,
                rows[..s.m].iter().copied(),
            )?;
            if pass.is_decode() {
                self.eplb_pacing.record_decode_step(s.layer);
            }
            let plan = self.eplb_pacing.plan_step(
                &self.residency,
                self.pending_promo,
                MoeRoutes::new(s.m, top_k, ids, wts, Some(keff)),
                s.layer,
                (lcap, has_hot),
                (want_eplb, EPLB_DEFAULT_MAX_SWAPS),
                MoeStepConfig::device_cpu_only(false),
            )?;
            return Ok((plan, record_metrics));
        }
        let rp: RoutedPack = *bytemuck::from_bytes(&self.h_ids.as_bytes()[..SIZEOF_ROUTED_PACK]);
        let k = (rp.k_eff.max(0) as usize)
            .min(top_k)
            .min(MAX_ROUTED_EXPERTS_CAP);
        self.verify_routes.record_pass(
            pass,
            &mut self.residency,
            s.layer,
            top_k,
            std::iter::once(&rp.ids[..k]),
        )?;
        if pass.is_decode() {
            self.eplb_pacing.record_decode_step(s.layer);
        }
        let plan = self.eplb_pacing.plan_step(
            &self.residency,
            self.pending_promo,
            MoeRoutes::new(1, k, &rp.ids[..k], &rp.wts[..k], None),
            s.layer,
            (lcap, has_hot),
            (want_eplb, EPLB_DEFAULT_MAX_SWAPS),
            MoeStepConfig::device_cpu_only(true),
        )?;
        Ok((plan, pass.is_verify()))
    }

    fn eval_packed_cold_tail(
        &mut self,
        s: &PackedLayerStep<'_>,
        gpu: &mut MoeGpuCtx<'_>,
        cold_cpu: &[ColdCpuWorkItem],
        (use_batch, has_hot, record_metrics): (bool, bool, bool),
        telemetry: Option<(&mut EngineStepTracker, u64)>,
    ) -> Result<bool, EngineError> {
        let Some(owned) = self.cold_layers[s.layer]
            .owned()
            .filter(|_| !cold_cpu.is_empty())
        else {
            if !has_hot && s.shared.is_none() {
                gpu.zero(s.io.moe_out, s.m * self.cfg.hidden * 2)?;
            }
            return Ok(false);
        };
        let d_dst = if has_hot { s.io.y_cpu } else { s.io.moe_out };
        let chk = (record_metrics && has_hot).then_some(&self.ev_hot_moe);
        let work = if use_batch {
            ColdEvalWork::Batch {
                m: s.m,
                items: cold_cpu,
            }
        } else {
            ColdEvalWork::M1(cold_cpu)
        };
        let (layer_lens, layer_spec) = (self.layer_lens(s.layer), self.layer_cold_spec(s.layer));
        let (elapsed, cpu_dom) = run_cold_work(
            (&self.cpu_engine, &self.h_x_norm, &mut self.h_y_cpu),
            owned,
            (layer_lens, layer_spec),
            work,
            d_dst,
            (chk, None),
            gpu,
        )?;
        if let Some((tr, _)) = telemetry.filter(|_| record_metrics) {
            tr.record(StepEvent::CpuCold(elapsed));
            if has_hot {
                tr.record(StepEvent::CpuDominance(cpu_dom));
            }
        }
        Ok(true)
    }

    /// Runs a packed-route `M=1` or `M=2..=8` MoE step with single-D2H routing, optional
    /// fused HC-4 down epilogue, concurrent CPU cold overlap, telemetry, and EPLB.
    #[expect(
        clippy::too_many_arguments,
        reason = "executes packed-route MoE step with telemetry and inject callback"
    )]
    pub(crate) fn exec_packed_step(
        &mut self,
        s: &PackedLayerStep<'_>,
        hot: &HotExpertSlices,
        gpu: &mut MoeGpuCtx<'_>,
        use_batch: bool,
        pass: MoePass,
        mut telemetry: Option<(&mut EngineStepTracker, u64)>,
        on_inject: impl FnOnce(&mut MoeGpuCtx<'_>, bool, bool) -> Result<(), EngineError>,
    ) -> Result<(), EngineError> {
        let (lcap, num_e) = (self.layer_hot_cap(s.layer), self.cfg.num_experts);
        let record_metrics = pass != MoePass::Prefill;
        let allow_fused = !use_batch || !pass.is_decode();
        let d_slot_row = self.slot_row_addr(s.layer)?;
        let batch_addrs = use_batch
            .then(|| {
                Ok::<_, EngineError>((
                    dev_addr(self.packed()?.d_batch_pack.as_ref(), "d_batch_pack")?,
                    dev_addr(self.d_dev_hot_batch_meta.as_ref(), "d_dev_hot_batch_meta")?,
                ))
            })
            .transpose()?;
        if num_e > 0 && lcap >= num_e {
            return self.dispatch_packed_resident_step(
                s,
                gpu,
                d_slot_row,
                batch_addrs,
                (use_batch, allow_fused, record_metrics),
                telemetry,
                on_inject,
            );
        }
        let has_hot = lcap > 0;
        if (use_batch && has_hot) || (!use_batch && pass.is_verify()) {
            self.sync_promo_barrier(gpu.runtime)?;
        }
        let target = batch_addrs.map_or(
            RouterTarget::M1(s.io.routed_pack, s.io.hot_pack, has_hot, allow_fused),
            |(pa, dm)| RouterTarget::Batch(pa, dm, has_hot, allow_fused),
        );
        let (fused_gu, fm) = Router512Dispatch::dispatch_routed(
            gpu.catalog,
            gpu.runtime.compute()?,
            s,
            d_slot_row,
            target,
        )?;
        self.enqueue_packed_route_d2h(s, gpu, use_batch, has_hot)?;
        let g = (gpu.catalog, &*gpu.weight_arena, &mut *gpu.ws_arena);
        let bm = batch_addrs.map(|(p, d)| (p, d, fm));
        dispatch_shared_and_hot_packed(
            g,
            gpu.runtime.compute()?,
            s,
            d_slot_row,
            (has_hot, fused_gu),
            bm,
        )?;
        if has_hot {
            gpu.runtime
                .compute()?
                .barrier(Some(&self.ev_hot_moe), &[])?;
        }
        let t0 = Instant::now();
        self.ev_route.wait_bounded_spin_us(ROUTE_SPIN_BUDGET_US)?;
        if let Some((ref mut tr, _)) = telemetry.as_mut().filter(|_| record_metrics) {
            tr.record(StepEvent::RouteWait(t0.elapsed()));
        }
        let (plan, is_verify) =
            self.plan_packed_step(s, (lcap, has_hot, use_batch, record_metrics), pass)?;
        if let Some((ref mut tr, exp_b)) = telemetry {
            tr.record(StepEvent::Moe(
                record_metrics,
                is_verify,
                [
                    plan.stats.hot_unique,
                    plan.stats.cold_unique,
                    plan.stats.cold_visits,
                ],
                exp_b,
            ));
        }
        let has_cold = self.eval_packed_cold_tail(
            s,
            gpu,
            &plan.cold_cpu,
            (use_batch, has_hot, record_metrics),
            telemetry,
        )?;
        on_inject(gpu, has_hot, has_cold)?;
        if !plan.bcs_swaps.is_empty() {
            self.submit_swaps(
                &plan.bcs_swaps,
                gpu.weight_arena,
                gpu.runtime,
                |_| SwapExecMode::DecodeCompute,
                |_| *hot,
            )?;
        }
        Ok(())
    }

    fn route_packed_prefill(
        &mut self,
        s: &PackedLayerStep<'_>,
        gpu: &mut MoeGpuCtx<'_>,
        (d_slot_row, resident): (u64, bool),
    ) -> Result<bool, EngineError> {
        let d_pref_meta_addr = dev_addr(self.d_prefill_moe_meta.as_ref(), "d_prefill_moe_meta")?;
        let d_pref_pack_addr = self.packed()?.d_pref_pack.device_addr();
        if resident && !self.has_indirect_experts() {
            let g = (gpu.catalog, &*gpu.weight_arena, &mut *gpu.ws_arena);
            let l = gpu.runtime.compute()?;
            if dispatch_resident_packed_moe(
                g,
                l,
                s,
                d_slot_row,
                None,
                (d_pref_pack_addr, d_pref_meta_addr),
                false,
            )? {
                return Ok(true);
            }
        } else {
            dispatch_prefill_route_and_shared(s, gpu, d_slot_row, d_pref_pack_addr)?;
        }
        self.ev_route.reset()?;
        if !resident && self.cold_layers[s.layer].owned().is_some() {
            gpu.d2h(
                s.io.norm,
                &mut self.h_x_norm,
                0,
                s.m * self.cfg.hidden * 2,
                None,
            )?;
        }
        let Some(pk) = &self.packed else {
            return Err(EngineError::Runtime("expected Packed staging".into()));
        };
        gpu.runtime.compute()?.copy_d2h(
            &mut self.h_wts,
            &pk.d_pref_pack,
            SIZEOF_PREFILL_ROUTED_PACK,
            Some(&self.ev_route),
            &[],
        )?;
        self.ev_route.wait()?;
        Ok(false)
    }

    fn plan_packed_prefill(
        &mut self,
        s: &PackedLayerStep<'_>,
        lcap: usize,
    ) -> Result<MoeStepPlan, EngineError> {
        let (tk, num_e) = (self.cfg.top_k, self.cfg.num_experts);
        let (ids, wts, keff) = prefill_routed_slices(self.h_wts.as_bytes());
        record_prefill_rows(&mut self.residency, s.layer, s.m, tk, ids, Some(keff))?;
        let layer_lens = self.layer_lens(s.layer);
        let layer_spec = self.layer_cold_spec(s.layer);
        let pk_ref = self.packed()?;
        let gu_gs_b = layer_spec.activation.nvfp4_gu_gs_bytes();
        let wave_cfg = WavePlanConfig::chunk(
            layer_lens.total_bytes(),
            pk_ref.pcie_miss_cap,
            packed_can_stream(pk_ref, &s.io.pcie_dsts, layer_lens, gu_gs_b),
            read_prefill_gpu_min_toks_env(),
            (usize::MAX, PREFILL_META_MAX_GROUPS, PREFILL_CHUNK_M),
        );
        let sr = &self.h_slot_table[s.layer * num_e..(s.layer + 1) * num_e];
        plan_moe_step(
            MoeRoutes::new(s.m, tk, ids, wts, Some(keff)),
            ResidencySnapshot::new(s.layer, num_e, lcap, sr)
                .with_non_streamable(self.residency.non_promotable_slice(s.layer as u32)),
            0,
            MoeStepConfig::prefill(Some(wave_cfg)),
        )
    }

    /// Executes chunked prefill MoE (`m <= 512`) with resident GPU fast path or concurrent
    /// 2-bank PCIe cold waves + CPU sparse tail, returning `(gpu_wrote_or_zeroed, has_y_cpu)`.
    pub(crate) fn exec_packed_prefill_with_waves(
        &mut self,
        s: &PackedLayerStep<'_>,
        hot: &HotExpertSlices,
        gpu: &mut MoeGpuCtx<'_>,
    ) -> Result<(bool, bool), EngineError> {
        let (h, tk, num_e, lcap) = (
            self.cfg.hidden,
            self.cfg.top_k,
            self.cfg.num_experts,
            self.layer_hot_cap(s.layer),
        );
        let d_slot_row = self.slot_row_addr(s.layer)?;
        if self.route_packed_prefill(s, gpu, (d_slot_row, lcap >= num_e))? {
            return Ok((true, false));
        }
        let plan = self.plan_packed_prefill(s, lcap)?;
        let ng = plan
            .hot_gpu
            .encode_prefill_meta(self.h_meta_stage.as_bytes_mut(), s.m);
        if ng > 0 {
            self.upload_prefill_meta_and_launch(s.layer, gpu, hot, s.io.grouped_io(), (ng, s.m))?;
        }
        let (layer_lens, layer_spec) = (self.layer_lens(s.layer), self.layer_cold_spec(s.layer));
        let d_meta = self
            .d_prefill_moe_meta
            .as_mut()
            .ok_or_else(|| EngineError::Runtime("missing prefill_meta".into()))?;
        let pk = self
            .packed
            .as_mut()
            .ok_or_else(|| EngineError::Runtime("missing packed".into()))?;
        let mut env = ColdWaveEnv {
            gpu,
            pk: WaveStagingRef::from_packed(pk),
            dsts: PcieDsts::Arena(&s.io.pcie_dsts),
            num_experts: num_e,
            top_k: tk,
            lens: layer_lens,
            spec: layer_spec,
            io: s.io,
        };
        let mode = ColdWaveMode::Chunk {
            m: s.m,
            prior_init: ng > 0,
            mcfg: (
                PREFILL_META_MAX_GROUPS,
                PREFILL_CHUNK_M,
                SIZEOF_PREFILL_MOE_META,
            ),
            d_meta,
            h_x_norm: &self.h_x_norm,
            h_y_cpu: &mut self.h_y_cpu,
        };
        let (gpu_cold, has_cpu) = run_cold_waves(
            &mut env,
            &self.cpu_engine,
            self.cold_layers[s.layer].owned(),
            &plan.pcie_waves,
            &plan.cold_cpu,
            mode,
        )?;
        let gpu_wrote = ng > 0 || gpu_cold;
        if has_cpu {
            let dst = if gpu_wrote { s.io.y_cpu } else { s.io.moe_out };
            gpu.h2d(dst, &self.h_y_cpu, 0, s.m * h * 2)?;
            return Ok((true, gpu_wrote));
        }
        if !gpu_wrote {
            gpu.zero(s.io.moe_out, s.m * h * 2)?;
        }
        Ok((true, false))
    }

    pub(crate) fn lbl_phase_a_route_and_d2h(
        &self,
        s: &PackedLayerStep<'_>,
        gpu: &mut MoeGpuCtx<'_>,
        lbl_ws: &mut LblHostWorkspace,
        (co, is_last_chunk): (usize, bool),
    ) -> Result<(), EngineError> {
        if co == 0 {
            self.ev_route.reset()?;
        }
        let (h, tk, d_slot_row, pk) = (
            self.cfg.hidden,
            self.cfg.top_k,
            self.slot_row_addr(s.layer)?,
            self.packed()?,
        );
        dispatch_prefill_route_and_shared(s, gpu, d_slot_row, pk.d_pref_pack.device_addr())?;
        gpu.d2h(s.io.norm, &mut lbl_ws.x_norm, co * 2 * h, s.m * 2 * h, None)?;
        copy_prefill_pack_d2h(
            gpu.runtime.compute()?,
            &pk.d_pref_pack,
            (
                &mut lbl_ws.routed_ids,
                &mut lbl_ws.routed_wts,
                &mut lbl_ws.routed_keff,
            ),
            (co, s.m, tk),
            is_last_chunk.then_some(&self.ev_route),
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "dispatches LBL Phase B over disjoint MoeExecutor fields"
    )]
    pub(crate) fn run_lbl_phase_b(
        &mut self,
        cfg: &ModelConfig,
        layer: usize,
        hot: &HotExpertSlices,
        io: &PackedMoeIo,
        gpu: &mut MoeGpuCtx<'_>,
        lbl_ws: &mut LblHostWorkspace,
        (win_m, cap, chunks): (usize, usize, usize),
    ) -> Result<(bool, bool), EngineError> {
        self.ev_route.wait()?;
        let (lcap, num_e) = (self.layer_hot_cap(layer), self.cfg.num_experts);
        let (layer_lens, layer_spec) = (self.layer_lens(layer), self.layer_cold_spec(layer));
        let d_pref_meta = self
            .d_prefill_moe_meta
            .as_mut()
            .ok_or_else(|| EngineError::Runtime("missing d_prefill_moe_meta".into()))?;
        let pk = self
            .packed
            .as_mut()
            .ok_or_else(|| EngineError::Runtime("missing packed".into()))?;
        let mut env = ColdWaveEnv {
            gpu,
            pk: WaveStagingRef::from_packed(pk),
            dsts: PcieDsts::Arena(&io.pcie_dsts),
            num_experts: cfg.moe.num_experts as usize,
            top_k: cfg.moe.num_experts_per_tok as usize,
            lens: layer_lens,
            spec: layer_spec,
            io: *io,
        };
        lbl_phase_b(
            &mut env,
            &self.cpu_engine,
            &mut self.residency,
            &self.h_slot_table[layer * num_e..(layer + 1) * num_e],
            d_pref_meta,
            (*hot, self.cold_layers[layer].owned()),
            lbl_ws,
            (layer, lcap, win_m, cap, chunks),
        )
    }
}
