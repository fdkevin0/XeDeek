//! Unified hybrid GPU-hot + CPU-cold Sparse MoE execution engine across all 5
//! [`ExpertQuant`] formats: thin submitter over [`super::plan::plan_moe_step`] plus
//! shared verify-route tracking, async BCS EPLB swap execution, and cold-expert CPU upload.

use std::path::{Path, PathBuf};
use std::time::Instant;

use bytemuck::cast_slice;
use xedeek_core::ModelConfig;
use xedeek_cpu::CpuMoeEngine;
use xedeek_gpu::ROUTE_SPIN_BUDGET_US;
use xedeek_gpu::{
    DeviceArena, DeviceBuffer, Event, EventPool, ImmediateList, KernelCatalog, L0Context,
    L0Runtime, MoeKernels, PinnedHostBuffer,
};

use crate::causal_target::{upload_buf, DevSlice, ExpertByteLens, ExpertQuant, MAX_VERIFY_M};
use crate::policy::hot_order::save_persisted_hot_order;
use crate::policy::residency::prompt_fill_swap_budget;
use crate::policy::{ExpertResidencyTracker, SwapDecision};
use crate::telemetry::step_metrics::{capture_residency, EngineStepTracker, StepEvent};
use crate::EngineError;

use super::cold::{
    stage_and_copy_expert_swap, ColdEvalWork, ColdMoeSpec, ExpertSwapBuffers, HotExpertSlices,
};
use super::kernels::{
    dispatch_grouped_moe_pair, dispatch_m1_moe_pair, dispatch_resident_packed_moe,
    dispatch_shared_and_hot_packed, GroupedMoeIo, HotExpertBiases, PackedLayerStep, PackedMoeIo,
    Router512Dispatch, RouterTarget,
};
use super::loader::{
    copy_prefill_pack_d2h, dev_addr, dispatch_prefill_route_and_shared, dispatch_resident_moe_step,
    route_slices, run_cold_work, try_build_prefill_hot_on_dev, LayerColdBank, MoeExecConfig,
    MoeExecMode, MoeGpuCtx, OwnedLayerExperts, PackedWaveStaging, ResidentMoeBufs, RoutedStep,
    SplitMoeScratch, SplitRoutedStep, SwapExecMode,
};
use super::meta::{
    build_batch_hot_meta_dev, record_prefill_rows, GroupedHotMeta, MoeMetaTarget, MoePass,
    VerifyRouteBuffer,
};
use super::packs::{
    batch_routed_slices, prefill_routed_slices, RoutedPack, DEV_HOT_META_SIZE_BYTES,
    MAX_PCIE_MISSES, MAX_ROUTED_EXPERTS_CAP, PREFILL_CHUNK_M, PREFILL_META_MAX_GROUPS,
    SIZEOF_BATCH_ROUTED_PACK, SIZEOF_PREFILL_MOE_META, SIZEOF_PREFILL_ROUTED_PACK,
    SIZEOF_ROUTED_PACK,
};
use super::plan::{
    plan_moe_step, ColdCpuWorkItem, ColdPlanMode, EplbPacing, GroupedHotCsr, HotGpuPlan,
    HotPlanMode, MoeRoutes, MoeStepConfig, MoeStepPlan, ResidencySnapshot, WavePlanConfig,
    EPLB_DEFAULT_MAX_SWAPS,
};
use super::waves::{
    lbl_phase_b, packed_can_stream, read_prefill_gpu_min_toks_env, run_cold_waves,
    run_split_cold_waves, split_prefill_uses_waves, ColdWaveEnv, ColdWaveMode, LblHostWorkspace,
    PcieDsts, SplitWaveStaging, WaveStagingRef, SPLIT_WAVE_MIN_M,
};

const HOT_ORDER_CHECKPOINT_ROUTES: u64 = 4096;

/// Last-token routed `(expert_ids, expert_weights)` diagnostic probe.
pub(crate) type RouteProbe = (Vec<i32>, Vec<f32>);

/// Unified hybrid GPU-hot + CPU-cold Sparse MoE residency & execution engine.
pub(crate) struct MoeExecutor {
    cfg: MoeExecConfig,
    expert_lens: ExpertByteLens,
    layer_quants: Vec<(ExpertQuant, ExpertQuant)>,
    layer_lens: Vec<ExpertByteLens>,
    layer_hot_caps: Vec<u32>,
    residency: ExpertResidencyTracker,
    cold_layers: Vec<LayerColdBank>,
    cpu_engine: CpuMoeEngine,
    eplb_pacing: EplbPacing,
    pending_promo: Option<SwapDecision>,
    promo_ev_pending: bool,
    d_slot_table: Option<DeviceBuffer>,
    d_dev_hot_batch_meta: Option<DeviceBuffer>,
    d_prefill_moe_meta: Option<DeviceBuffer>,
    vram_bytes: u64,
    h_x_norm: PinnedHostBuffer,
    h_y_cpu: PinnedHostBuffer,
    h_ids: PinnedHostBuffer,
    h_wts: PinnedHostBuffer,
    h_keff: Option<PinnedHostBuffer>,
    packed: Option<PackedWaveStaging>,
    split_wave: Option<SplitWaveStaging>,
    h_meta_stage: PinnedHostBuffer,
    h_promo_stage: PinnedHostBuffer,
    h_slot_table: Vec<i16>,
    _ev_pool: EventPool,
    ev_route: Event,
    ev_hot_moe: Event,
    ev_promo: Event,
    verify_routes: VerifyRouteBuffer,
    hot_order_path: Option<PathBuf>,
    last_hot_order_save_routed: u64,
}

impl Drop for MoeExecutor {
    fn drop(&mut self) {
        if self.hot_order_path.is_some()
            && self.residency.lifetime_total_routed() > self.last_hot_order_save_routed
        {
            self.save_hot_order();
        }
    }
}

impl MoeExecutor {
    #[expect(
        clippy::too_many_lines,
        reason = "shared MoeExecutor initializer for Separate and Packed modes"
    )]
    fn init(
        (ctx, list): (&L0Context, &mut ImmediateList),
        (cfg, layer_hot_caps, residency): (MoeExecConfig, Vec<u32>, ExpertResidencyTracker),
        (cold_layers, h_slot_table, cpu_threads): (Vec<LayerColdBank>, Vec<i16>, usize),
        packed: Option<(usize, bool, Option<PathBuf>)>,
    ) -> Result<Self, EngineError> {
        let pin = |b: usize| PinnedHostBuffer::alloc_aligned(ctx, b.max(64));
        let dev = |b: usize| DeviceBuffer::alloc_aligned(ctx, b);
        let exp_b = cfg.expert_lens().total_bytes();
        let need_st = packed.is_some() || matches!(cfg.mode, MoeExecMode::Standard { .. });
        let d_slot_table = need_st
            .then(|| {
                if h_slot_table.is_empty() {
                    Ok(dev(
                        (cfg.num_moe_layers.max(1) * cfg.num_experts * 2).max(64)
                    )?)
                } else {
                    upload_buf(ctx, list, cast_slice(&h_slot_table))
                }
            })
            .transpose()?;
        let cpu_engine = if packed.is_some() {
            std::thread::spawn(move || CpuMoeEngine::new(cpu_threads))
                .join()
                .map_err(|_| EngineError::Runtime("cpu moe engine init panicked".into()))?
        } else {
            CpuMoeEngine::new(cpu_threads)
        };
        let need_split_waves = packed.is_none()
            && matches!(cfg.mode, MoeExecMode::SplitPhase { .. })
            && cfg.max_chunk_m >= SPLIT_WAVE_MIN_M
            && cfg.hot_cap < cfg.num_experts
            && cfg.top_k <= MAX_ROUTED_EXPERTS_CAP
            && exp_b > 0;
        let ev_pool = EventPool::new(
            ctx,
            if packed.is_some() || need_split_waves {
                10
            } else {
                4
            },
        )?;
        let (msz, rb) = (SIZEOF_PREFILL_MOE_META, cfg.max_chunk_m * cfg.top_k * 4);
        let (mut d_batch_meta, mut d_pref_meta, mut extra_vram) = (None, None, 0u64);
        let (mut h_keff, mut pk, mut split_wave, mut hot_order_path) = (None, None, None, None);
        let (mut ids_b, mut wts_b, mut meta_b, mut promo_b, mut vl) =
            (rb, rb, msz, (exp_b + 12 + cfg.num_experts * 2).max(256), 0);
        if let Some((pcie_miss_cap, alloc_batch, path)) = packed {
            let (stg, d_bm, extra) =
                PackedWaveStaging::alloc(ctx, &ev_pool, exp_b, pcie_miss_cap, alloc_batch)?;
            (d_batch_meta, d_pref_meta, extra_vram, pk, hot_order_path) =
                (d_bm, Some(dev(msz)?), extra, Some(stg), path);
            (ids_b, wts_b, promo_b) = (
                SIZEOF_ROUTED_PACK,
                SIZEOF_PREFILL_ROUTED_PACK,
                (2 * (exp_b + 12)).max(msz),
            );
        } else if let MoeExecMode::Standard {
            use_dynamic_keff,
            enable_verify_batch,
        } = cfg.mode
        {
            d_batch_meta = enable_verify_batch
                .then(|| dev(DEV_HOT_META_SIZE_BYTES))
                .transpose()?;
            d_pref_meta = Some(dev(msz)?);
            vl = usize::from(enable_verify_batch) * cfg.num_moe_layers;
            h_keff = use_dynamic_keff
                .then(|| pin(cfg.max_chunk_m * 4))
                .transpose()?;
        } else if let MoeExecMode::SplitPhase { max_groups, .. } = cfg.mode {
            meta_b = ((max_groups * (2 + cfg.max_chunk_m * 3) + cfg.max_chunk_m * (1 + cfg.top_k))
                * 4)
            .max(256);
            if need_split_waves {
                let cold_e = cfg.num_experts.saturating_sub(cfg.hot_cap);
                let cap = MAX_PCIE_MISSES.min(cold_e.next_multiple_of(2)).max(2);
                let gu_gs_b = cfg.nvfp4_gu_gs_bytes();
                let sw = SplitWaveStaging::alloc(
                    ctx,
                    &ev_pool,
                    cfg.expert_lens(),
                    (cfg.gu_quant, cfg.dn_quant, gu_gs_b),
                    cap,
                    cfg.max_chunk_m,
                )?;
                extra_vram = sw.vram_bytes();
                d_pref_meta = Some(dev(sw.wave_meta_cfg().2)?);
                split_wave = Some(sw);
            }
        }
        let vram_bytes = extra_vram
            + [
                d_slot_table.as_ref(),
                d_batch_meta.as_ref(),
                d_pref_meta.as_ref(),
            ]
            .into_iter()
            .flatten()
            .map(|b| b.len() as u64)
            .sum::<u64>();
        let act_b = cfg.max_chunk_m * cfg.hidden * 2;
        let mut verify_routes = VerifyRouteBuffer::empty();
        verify_routes.ensure_layers(vl);
        let last_hot_order_save_routed = residency.lifetime_total_routed();
        Ok(Self {
            expert_lens: cfg.expert_lens(),
            layer_quants: Vec::new(),
            layer_lens: Vec::new(),
            eplb_pacing: EplbPacing::new(cfg.num_moe_layers, cfg.num_experts),
            cfg,
            layer_hot_caps,
            residency,
            cold_layers,
            cpu_engine,
            pending_promo: None,
            promo_ev_pending: false,
            d_slot_table,
            d_dev_hot_batch_meta: d_batch_meta,
            d_prefill_moe_meta: d_pref_meta,
            vram_bytes,
            h_x_norm: pin(act_b)?,
            h_y_cpu: pin(act_b)?,
            h_ids: pin(ids_b)?,
            h_wts: pin(wts_b)?,
            h_keff,
            packed: pk,
            split_wave,
            h_meta_stage: pin(meta_b)?,
            h_promo_stage: pin(promo_b)?,
            h_slot_table,
            ev_route: ev_pool.create_event()?,
            ev_hot_moe: ev_pool.create_event()?,
            ev_promo: ev_pool.create_event()?,
            _ev_pool: ev_pool,
            verify_routes,
            hot_order_path,
            last_hot_order_save_routed,
        })
    }

    pub(crate) fn new<I: IntoIterator>(
        ctx: &L0Context,
        list: &mut ImmediateList,
        cfg: MoeExecConfig,
        residency: ExpertResidencyTracker,
        cold_layers: I,
        cpu_threads: usize,
        h_slot_table: Vec<i16>,
    ) -> Result<Self, EngineError>
    where
        I::Item: Into<LayerColdBank>,
    {
        let cl = cold_layers.into_iter().map(Into::into).collect();
        Self::init(
            (ctx, list),
            (cfg, Vec::new(), residency),
            (cl, h_slot_table, cpu_threads),
            None,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "initializes packed-route MoeExecutor with wave events and cold banks"
    )]
    pub(crate) fn new_packed(
        ctx: &L0Context,
        list: &mut ImmediateList,
        cfg: MoeExecConfig,
        layer_hot_caps: Vec<u32>,
        residency: ExpertResidencyTracker,
        cold_layers: Vec<LayerColdBank>,
        h_slot_table: Vec<i16>,
        (cap, alloc_batch, cpu_threads): (usize, bool, usize),
        path: Option<PathBuf>,
    ) -> Result<Self, EngineError> {
        let pk = Some((cap, alloc_batch, path));
        Self::init(
            (ctx, list),
            (cfg, layer_hot_caps, residency),
            (cold_layers, h_slot_table, cpu_threads),
            pk,
        )
    }

    /// Lazily allocates packed-route batch buffers (`0 B` VRAM until called).
    pub(crate) fn ensure_batch_scratch(&mut self, ctx: &L0Context) -> Result<(), EngineError> {
        let mut alloc_dev = |slot: &mut Option<DeviceBuffer>, sz| -> Result<(), EngineError> {
            if slot.is_none() {
                let db = DeviceBuffer::alloc_aligned(ctx, sz)?;
                self.vram_bytes += db.len() as u64;
                *slot = Some(db);
            }
            Ok(())
        };
        alloc_dev(&mut self.d_dev_hot_batch_meta, DEV_HOT_META_SIZE_BYTES)?;
        self.verify_routes.ensure_layers(self.cfg.num_moe_layers);
        if let Some(pk) = &mut self.packed {
            alloc_dev(&mut pk.d_batch_pack, SIZEOF_BATCH_ROUTED_PACK)?;
            if pk.h_batch_pack.is_none() {
                pk.h_batch_pack = Some(PinnedHostBuffer::alloc_aligned(
                    ctx,
                    SIZEOF_BATCH_ROUTED_PACK,
                )?);
            }
        }
        Ok(())
    }

    /// Attaches per-layer mixed-format expert `(gate_up, down)` quants (e.g. GGUF RCO models),
    /// updating `expert_lens` to the per-plane maximum across layers for safe staging bounds.
    pub(crate) fn with_layer_quants(mut self, quants: Vec<(ExpertQuant, ExpertQuant)>) -> Self {
        let mut m = self.expert_lens;
        let lens: Vec<_> = quants
            .iter()
            .map(|&(gq, dq)| {
                let l = self.cfg.lens_for(gq, dq);
                (m.gu_qw, m.gu_sc, m.dn_qw, m.dn_sc) = (
                    m.gu_qw.max(l.gu_qw),
                    m.gu_sc.max(l.gu_sc),
                    m.dn_qw.max(l.dn_qw),
                    m.dn_sc.max(l.dn_sc),
                );
                l
            })
            .collect();
        (self.expert_lens, self.layer_quants, self.layer_lens) = (m, quants, lens);
        self
    }

    /// Attaches per-layer hot VRAM slot capacities (e.g. non-uniform MoNE retained counts).
    pub(crate) fn with_layer_hot_caps(mut self, caps: Vec<u32>) -> Self {
        self.layer_hot_caps = caps;
        self
    }

    #[inline]
    pub(crate) const fn quants(&self) -> (ExpertQuant, ExpertQuant) {
        (self.cfg.gu_quant, self.cfg.dn_quant)
    }
    #[inline]
    pub(crate) fn layer_quants(&self, layer: usize) -> (ExpertQuant, ExpertQuant) {
        self.layer_quants
            .get(layer)
            .copied()
            .unwrap_or((self.cfg.gu_quant, self.cfg.dn_quant))
    }
    #[inline]
    pub(crate) const fn expert_lens(&self) -> ExpertByteLens {
        self.expert_lens
    }
    #[inline]
    pub(crate) fn layer_lens(&self, layer: usize) -> ExpertByteLens {
        self.layer_lens
            .get(layer)
            .copied()
            .unwrap_or(self.expert_lens)
    }
    #[inline]
    fn layer_cold_spec(&self, layer: usize) -> ColdMoeSpec {
        let (gu_quant, dn_quant) = self.layer_quants(layer);
        ColdMoeSpec {
            gu_quant,
            dn_quant,
            ..self.cfg.cold_moe_spec()
        }
    }
    #[inline]
    pub(crate) const fn enable_eplb(&self) -> bool {
        self.cfg.enable_eplb
    }
    #[inline]
    pub(crate) fn layer_hot_cap(&self, layer: usize) -> usize {
        self.layer_hot_caps
            .get(layer)
            .map_or(self.cfg.hot_cap, |&c| c as usize)
    }
    #[inline]
    pub(crate) fn all_layers_resident(&self) -> bool {
        self.cfg.num_experts > 0
            && (0..self.cfg.num_moe_layers).all(|l| self.layer_hot_cap(l) >= self.cfg.num_experts)
    }
    #[inline]
    pub(crate) fn has_indirect_experts(&self) -> bool {
        self.cold_layers.iter().any(LayerColdBank::is_direct)
    }
    #[inline]
    pub(crate) fn d_slot_table_addr(&self) -> u64 {
        self.d_slot_table
            .as_ref()
            .map_or(0, DeviceBuffer::device_addr)
    }
    #[inline]
    pub(crate) fn pin_caller_thread(&self) {
        self.cpu_engine.pin_caller_thread();
    }
    pub(crate) fn reset_prefill_window(&mut self, cached_tokens: u32) {
        self.residency.reset_prefill_window(cached_tokens);
    }
    pub(crate) fn extract_hot_sketch(&self, top_k: usize) -> Vec<u16> {
        let mut s = Vec::new();
        self.residency.extract_hot_sketch(&mut s, top_k);
        s
    }
    pub(crate) fn seed_hot_sketch(&mut self, sketch: &[u16], top_k: usize) -> u32 {
        self.residency.seed_hot_sketch(sketch, top_k)
    }
    pub(crate) fn residency_counters(&self) -> [u64; 10] {
        capture_residency(&self.residency, self.cfg.num_moe_layers)
    }

    fn submit_swaps(
        &mut self,
        swaps: &[SwapDecision],
        weight_arena: &mut DeviceArena,
        runtime: &mut L0Runtime,
        mut mode_for: impl FnMut(usize) -> SwapExecMode,
        hot_for_layer: impl Fn(usize) -> HotExpertSlices,
    ) -> Result<(), EngineError> {
        for (i, &dec) in swaps.iter().enumerate() {
            let hot = hot_for_layer(dec.layer_idx as usize);
            self.submit_swap(dec, &hot, weight_arena, runtime, mode_for(i))?;
        }
        Ok(())
    }

    pub(crate) fn mark_verify_pending(&mut self) {
        self.verify_routes.mark_pending();
    }

    pub(crate) fn commit_verify_routes(
        &mut self,
        n_valid: usize,
        weight_arena: &mut DeviceArena,
        runtime: &mut L0Runtime,
        hot_for_layer: impl Fn(usize) -> HotExpertSlices,
    ) -> Result<(), EngineError> {
        let is_packed = self.packed.is_some();
        if !is_packed && self.all_layers_resident() {
            self.verify_routes.clear_pending();
            return Ok(());
        }
        let any_hot = (0..self.cfg.num_moe_layers).any(|l| self.layer_hot_cap(l) > 0);
        let enable_eplb = self.cfg.enable_eplb && (is_packed || any_hot);
        let swaps = self
            .verify_routes
            .commit_and_plan(
                &mut self.residency,
                self.cfg.num_moe_layers,
                self.cfg.top_k,
                n_valid,
                enable_eplb,
            )?
            .to_vec();
        if n_valid > 0 {
            for l in 0..self.cfg.num_moe_layers {
                self.eplb_pacing.record_decode_step(l);
            }
        }
        let mode = if is_packed {
            SwapExecMode::VerifyCopy
        } else {
            SwapExecMode::DeferredCopy {
                wait_hot_moe: false,
                emit_barrier: false,
            }
        };
        self.submit_swaps(&swaps, weight_arena, runtime, |_| mode, hot_for_layer)
    }

    /// Runs a 100%-CPU cold-offloaded packed MoE layer (`d_slot_row`, external host bank, optional
    /// shared expert) using this executor's pinned staging buffers and [`CpuMoeEngine`].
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

    pub(crate) fn save_hot_order(&mut self) {
        if let Some(path) = self
            .hot_order_path
            .as_ref()
            .filter(|_| self.cfg.enable_eplb)
        {
            if save_persisted_hot_order(path, &self.residency).is_ok() {
                self.last_hot_order_save_routed = self.residency.lifetime_total_routed();
            }
        }
    }

    pub(crate) fn maybe_checkpoint_hot_order(&mut self) {
        if self.hot_order_path.is_some()
            && self
                .residency
                .lifetime_total_routed()
                .saturating_sub(self.last_hot_order_save_routed)
                >= HOT_ORDER_CHECKPOINT_ROUTES
        {
            self.save_hot_order();
        }
    }

    pub(crate) fn sync_promo_barrier(
        &mut self,
        runtime: &mut L0Runtime,
    ) -> Result<(), EngineError> {
        if std::mem::take(&mut self.promo_ev_pending) {
            runtime.compute()?.barrier(None, &[&self.ev_promo])?;
        }
        Ok(())
    }

    pub(crate) fn wait_pending_promo(&mut self) -> Result<(), EngineError> {
        self.finish_pending_promotion(None)?;
        if std::mem::take(&mut self.promo_ev_pending) {
            self.ev_promo.wait()?;
        }
        if let Some(sw) = self.split_wave.as_mut() {
            sw.wait_banks_idle()?;
        }
        Ok(())
    }

    pub(crate) fn runtime_meta(&self) -> (usize, u64, String) {
        let (g, d) = (self.cfg.gu_quant, self.cfg.dn_quant);
        let label = if g == d {
            g.label().to_owned()
        } else {
            format!("{}+{}", g.label(), d.label())
        };
        (self.cfg.hot_cap, self.vram_bytes, label)
    }

    pub(crate) fn aggregate_stats(&self) -> (u64, u64, u64, u64) {
        (0..self.cfg.num_moe_layers as u32).fold((0, 0, 0, 0), |a, l| {
            self.residency.stats(l).map_or(a, |s| {
                (
                    a.0 + s.total_routed,
                    a.1 + s.vram_hits,
                    a.2 + s.cpu_misses,
                    a.3 + s.decode_promotions + s.prefill_promotions,
                )
            })
        })
    }

    pub(crate) fn flush_and_save(&mut self, path: Option<&Path>) -> Result<(), EngineError> {
        self.finish_pending_promotion(None)?;
        if let Some(p) = path {
            let _ = save_persisted_hot_order(p, &self.residency);
        }
        Ok(())
    }

    pub(crate) fn reset(&mut self, clear_prefill_window: bool) -> Result<(), EngineError> {
        self.finish_pending_promotion(None)?;
        if clear_prefill_window {
            self.residency.reset_prefill_window(0);
        }
        self.verify_routes.clear_pending();
        Ok(())
    }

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
            if dispatch_resident_moe_step(gpu.catalog, gpu.runtime.compute()?, &self.cfg, s, bufs)?
            {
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

    pub(crate) fn apply_prompt_hot_fill(
        &mut self,
        from_sketch: bool,
        prompt_tokens: usize,
        weight_arena: &mut DeviceArena,
        runtime: &mut L0Runtime,
        hot_for_layer: impl Fn(usize) -> HotExpertSlices,
    ) -> Result<(), EngineError> {
        if !self.cfg.enable_eplb || !self.residency.has_prompt_hot_fill_candidates(from_sketch) {
            return Ok(());
        }
        let is_cold = !from_sketch && self.residency.is_cold_warmup();
        let mut swaps = Vec::new();
        for l in 0..self.cfg.num_moe_layers {
            let lcap = self.layer_hot_cap(l);
            let max_sw = if lcap == 0 || lcap >= self.cfg.num_experts {
                0
            } else {
                prompt_fill_swap_budget(lcap, prompt_tokens, is_cold)
            };
            if max_sw > 0 {
                self.residency
                    .plan_prompt_hot_fill(l as u32, max_sw, &mut swaps, from_sketch)?;
                if !swaps.is_empty() {
                    self.eplb_pacing.mark_rebalanced(l);
                    self.submit_swaps(
                        &swaps,
                        weight_arena,
                        runtime,
                        |_| SwapExecMode::PromptFill,
                        &hot_for_layer,
                    )?;
                }
            }
        }
        self.wait_pending_promo()
    }

    fn finish_pending_promotion(&mut self, next_layer: Option<usize>) -> Result<(), EngineError> {
        let Some(sw) = self.pending_promo else {
            return Ok(());
        };
        if next_layer.is_none_or(|l| l == sw.layer_idx as usize) {
            self.ev_promo.wait()?;
        } else if !self.ev_promo.is_complete()? {
            return Ok(());
        }
        self.residency.finish_swap(&sw)?;
        self.pending_promo = None;
        Ok(())
    }

    fn slot_row_addr(&self, moe_idx: usize) -> Result<u64, EngineError> {
        Ok(dev_addr(self.d_slot_table.as_ref(), "slot_table")?
            + ((moe_idx * self.cfg.num_experts * 2) as u64))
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

    fn upload_prefill_meta_and_launch(
        &mut self,
        layer: usize,
        gpu: &mut MoeGpuCtx<'_>,
        hot: &HotExpertSlices,
        io: GroupedMoeIo,
        (ng, m): (usize, usize),
    ) -> Result<(), EngineError> {
        let d_pref = self
            .d_prefill_moe_meta
            .as_mut()
            .ok_or_else(|| EngineError::Runtime("missing prefill_meta".into()))?;
        let meta = GroupedHotMeta::from_prefill_base(
            d_pref.device_addr(),
            PREFILL_META_MAX_GROUPS,
            PREFILL_CHUNK_M,
            ng,
        );
        let list = gpu.runtime.compute()?;
        list.copy_h2d(
            d_pref,
            &self.h_meta_stage,
            SIZEOF_PREFILL_MOE_META,
            None,
            &[],
        )?;
        self.launch_grouped_hot(layer, gpu.catalog, list, hot, (meta, io, m), None)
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
            MoeKernels::new(gpu.catalog).moe_build_hot_pack_dev(
                list,
                sc.d_router_ids.addr(),
                sc.d_router_wts.addr(),
                Some(sc.d_router_keff.addr()),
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
                Some(s.d_res.addr()),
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
            self.eval_cold(
                Some(s.moe_idx),
                None,
                ColdEvalWork::M1(&plan.cold_cpu),
                sc.d_y_cpu,
                Some(s.d_res),
                gpu,
            )?;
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
            let r = (
                s.sc.d_router_ids.addr(),
                s.sc.d_router_wts.addr(),
                Some(s.sc.d_router_keff.addr()),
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
            self.eval_cold(
                Some(s.moe_idx),
                None,
                ColdEvalWork::Batch {
                    m: s.m,
                    items: &plan.cold_cpu,
                },
                s.sc.d_y_cpu,
                Some(s.d_res),
                gpu,
            )?;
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
        let sr = &self.h_slot_table[s.moe_idx * num_e..(s.moe_idx + 1) * num_e];
        let step_cfg = if gpu_hot {
            MoeStepConfig::prefill_device_hot()
        } else {
            MoeStepConfig::prefill(None)
        };
        let plan = plan_moe_step(
            MoeRoutes::new(s.m, tk, ids, wts, keff),
            ResidencySnapshot::new(s.moe_idx, num_e, lcap, sr)
                .with_non_streamable(self.residency.non_promotable_slice(s.moe_idx as u32)),
            0,
            step_cfg,
        )?;
        if !gpu_hot {
            let ng = plan
                .hot_gpu
                .encode_prefill_meta(self.h_meta_stage.as_bytes_mut(), s.m);
            if ng > 0 {
                let io = s.grouped_io();
                self.upload_prefill_meta_and_launch(s.moe_idx, gpu, s.hot, io, (ng, s.m))?;
            }
        }
        if !plan.cold_cpu.is_empty() {
            let work = ColdEvalWork::Prefill {
                m: s.m,
                items: &plan.cold_cpu,
            };
            self.eval_cold(
                Some(s.moe_idx),
                None,
                work,
                s.sc.d_y_cpu,
                Some(s.d_res),
                gpu,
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
            let out = run_split_cold_waves(
                gpu,
                sw,
                &self.cpu_engine,
                owned,
                &plan.pcie_waves,
                &plan.cold_cpu,
                (sc, d_meta, &self.h_x_norm, &mut self.h_y_cpu),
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

    fn eval_cold<'a>(
        &mut self,
        layer: Option<usize>,
        override_layer: Option<&'a OwnedLayerExperts>,
        work: ColdEvalWork<'a>,
        d_y_cpu: DevSlice,
        accum_res: Option<DevSlice>,
        gpu: &mut MoeGpuCtx<'_>,
    ) -> Result<(), EngineError> {
        let owned = override_layer
            .or_else(|| layer.and_then(|i| self.cold_layers.get(i).and_then(LayerColdBank::owned)))
            .ok_or_else(|| EngineError::Runtime("cold layer missing or direct".into()))?;
        let (lens, spec) = match layer {
            Some(l) => (self.layer_lens(l), self.layer_cold_spec(l)),
            None => (self.expert_lens, self.cfg.cold_moe_spec()),
        };
        let _ = run_cold_work(
            (&self.cpu_engine, &self.h_x_norm, &mut self.h_y_cpu),
            owned,
            (lens, spec),
            work,
            d_y_cpu,
            (None, accum_res),
            gpu,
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

    fn enqueue_route_d2h(
        &mut self,
        ws_arena: &DeviceArena,
        list: &mut ImmediateList,
        (d_x, d_ids, d_wts, d_keff): (DevSlice, DevSlice, DevSlice, Option<DevSlice>),
        m: usize,
        copy_x: bool,
    ) -> Result<(), EngineError> {
        let route_b = m * self.cfg.top_k * 4;
        self.ev_route.reset()?;
        d_ids.copy_d2h(ws_arena, list, &mut self.h_ids, 0, route_b, None, &[])?;
        let kp = d_keff.zip(self.h_keff.as_mut());
        let ws = (!copy_x && kp.is_none()).then_some(&self.ev_route);
        d_wts.copy_d2h(ws_arena, list, &mut self.h_wts, 0, route_b, ws, &[])?;
        if copy_x {
            let xs = kp.is_none().then_some(&self.ev_route);
            d_x.copy_d2h(
                ws_arena,
                list,
                &mut self.h_x_norm,
                0,
                m * self.cfg.hidden * 2,
                xs,
                &[],
            )?;
        }
        if let Some((dk, hk)) = kp {
            dk.copy_d2h(ws_arena, list, hk, 0, m * 4, Some(&self.ev_route), &[])?;
        }
        Ok(())
    }

    /// Executes one EPLB expert swap across `Hybrid` or `Direct` cold banks on compute or copy queue.
    pub(crate) fn submit_swap(
        &mut self,
        dec: SwapDecision,
        hot: &HotExpertSlices,
        weight_arena: &mut DeviceArena,
        runtime: &mut L0Runtime,
        mode: SwapExecMode,
    ) -> Result<(), EngineError> {
        self.wait_pending_promo()?;
        let (moe_idx, eid) = (dec.layer_idx as usize, dec.promote_expert as usize);
        let hot_slots = self.layer_hot_cap(moe_idx);
        let (gq, dq) = self.layer_quants(moe_idx);
        let nvfp4 = self.cfg.swap_nvfp4_flags(gq, dq);
        let layer_lens = self.layer_lens(moe_idx);
        let bank = self
            .cold_layers
            .get_mut(moe_idx)
            .ok_or_else(|| EngineError::Runtime(format!("cold layer {moe_idx} OOB")))?;
        let (phys_hot, payload) = bank.swap_target(hot, eid, hot_slots, layer_lens, nvfp4)?;
        let (use_copy, wait_hot_moe, emit_barrier) = match mode {
            SwapExecMode::PromptFill | SwapExecMode::DecodeCompute => (false, false, false),
            SwapExecMode::VerifyCopy => (true, false, false),
            SwapExecMode::DeferredCopy {
                wait_hot_moe,
                emit_barrier,
            } => (true, wait_hot_moe, emit_barrier),
        };
        if emit_barrier {
            self.ev_hot_moe.reset()?;
            runtime.compute()?.barrier(Some(&self.ev_hot_moe), &[])?;
        }
        let wait_ev = [&self.ev_hot_moe];
        let mut bufs = ExpertSwapBuffers {
            weight_arena,
            list: if use_copy {
                runtime.copy()?
            } else {
                runtime.compute()?
            },
            h_promo_stage: &mut self.h_promo_stage,
            slot_table: self
                .d_slot_table
                .as_mut()
                .map(|d| (self.h_slot_table.as_mut_slice(), d)),
            ev_promo: &self.ev_promo,
        };
        let swap = self.residency.prepare_swap(&dec)?;
        stage_and_copy_expert_swap(
            &swap,
            &phys_hot,
            payload,
            &mut bufs,
            if wait_hot_moe { &wait_ev } else { &[] },
        )?;
        match mode {
            SwapExecMode::PromptFill => {
                swap.commit(true);
                self.promo_ev_pending = true;
            }
            SwapExecMode::DecodeCompute | SwapExecMode::VerifyCopy => {
                swap.begin();
                self.residency.finish_swap(&dec)?;
                self.promo_ev_pending = true;
            }
            SwapExecMode::DeferredCopy { .. } => {
                swap.begin();
                self.pending_promo = Some(dec);
            }
        }
        self.eplb_pacing.record_swap(dec);
        Ok(())
    }

    fn launch_grouped_hot(
        &self,
        layer: usize,
        cat: &KernelCatalog,
        list: &mut ImmediateList,
        hot: &HotExpertSlices,
        args: (GroupedHotMeta, GroupedMoeIo, usize),
        signal: Option<&Event>,
    ) -> Result<(), EngineError> {
        let mut d = self
            .cfg
            .grouped_dispatch(hot, HotExpertBiases::default(), args);
        d.quants = self.layer_quants(layer);
        Ok(dispatch_grouped_moe_pair(cat, list, &d, signal)?)
    }

    fn packed(&self) -> Result<&PackedWaveStaging, EngineError> {
        self.packed
            .as_ref()
            .ok_or_else(|| EngineError::Runtime("expected Packed staging".into()))
    }

    /// Runs a packed-route `M=1` or `M=2..=8` MoE step with single-D2H routing, optional
    /// fused HC-4 down epilogue, concurrent CPU cold overlap, telemetry, and EPLB.
    #[expect(
        clippy::too_many_lines,
        reason = "linear packed-route MoE hot/cold execution with zero dynamic dispatch"
    )]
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
        let (lcap, num_e, top_k) = (
            self.layer_hot_cap(s.layer),
            self.cfg.num_experts,
            self.cfg.top_k,
        );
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
            return Ok(());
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
        let want_eplb = pass == MoePass::Decode && self.cfg.enable_eplb && lcap > 0 && lcap < num_e;
        let (plan, is_verify) = if use_batch {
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
            (plan, record_metrics)
        } else {
            let rp: RoutedPack =
                *bytemuck::from_bytes(&self.h_ids.as_bytes()[..SIZEOF_ROUTED_PACK]);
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
            (plan, pass.is_verify())
        };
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
        let has_cold = if let Some(owned) = self.cold_layers[s.layer]
            .owned()
            .filter(|_| !plan.cold_cpu.is_empty())
        {
            let d_dst = if has_hot { s.io.y_cpu } else { s.io.moe_out };
            let chk = (record_metrics && has_hot).then_some(&self.ev_hot_moe);
            let work = if use_batch {
                ColdEvalWork::Batch {
                    m: s.m,
                    items: &plan.cold_cpu,
                }
            } else {
                ColdEvalWork::M1(&plan.cold_cpu)
            };
            let (layer_lens, layer_spec) =
                (self.layer_lens(s.layer), self.layer_cold_spec(s.layer));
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
            true
        } else {
            if !has_hot && s.shared.is_none() {
                gpu.zero(s.io.moe_out, s.m * self.cfg.hidden * 2)?;
            }
            false
        };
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

    /// Executes chunked prefill MoE (`m <= 512`) with resident GPU fast path or concurrent
    /// 2-bank PCIe cold waves + CPU sparse tail, returning `(gpu_wrote_or_zeroed, has_y_cpu)`.
    #[expect(
        clippy::too_many_lines,
        reason = "linear chunked prefill MoE path with resident fast path and overlapped cold waves"
    )]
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
        let (d_slot_row, resident) = (self.slot_row_addr(s.layer)?, lcap >= num_e);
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
                return Ok((true, false));
            }
        } else {
            dispatch_prefill_route_and_shared(s, gpu, d_slot_row, d_pref_pack_addr)?;
        }
        self.ev_route.reset()?;
        if !resident && self.cold_layers[s.layer].owned().is_some() {
            gpu.d2h(s.io.norm, &mut self.h_x_norm, 0, s.m * h * 2, None)?;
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
        let plan = plan_moe_step(
            MoeRoutes::new(s.m, tk, ids, wts, Some(keff)),
            ResidencySnapshot::new(s.layer, num_e, lcap, sr)
                .with_non_streamable(self.residency.non_promotable_slice(s.layer as u32)),
            0,
            MoeStepConfig::prefill(Some(wave_cfg)),
        )?;
        let ng = plan
            .hot_gpu
            .encode_prefill_meta(self.h_meta_stage.as_bytes_mut(), s.m);
        if ng > 0 {
            self.upload_prefill_meta_and_launch(s.layer, gpu, hot, s.io.grouped_io(), (ng, s.m))?;
        }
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
