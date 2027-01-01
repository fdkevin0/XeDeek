//! Unified hybrid GPU-hot + CPU-cold Sparse MoE execution engine across all 5
//! [`ExpertQuant`] formats: thin submitter over [`super::plan::plan_moe_step`] plus
//! shared verify-route tracking, async BCS EPLB swap execution, and cold-expert CPU upload.

mod packed;
mod split;
mod standard;
mod swap;

use std::path::PathBuf;

use bytemuck::cast_slice;
use xedeek_cpu::CpuMoeEngine;
use xedeek_gpu::{
    DeviceArena, DeviceBuffer, Event, EventPool, ImmediateList, KernelCatalog, L0Context,
    PinnedHostBuffer,
};

use crate::causal_target::{upload_buf, DevSlice, ExpertByteLens, ExpertQuant};
use crate::policy::hot_order::save_persisted_hot_order;
use crate::policy::{ExpertResidencyTracker, SwapDecision};
use crate::telemetry::step_metrics::capture_residency;
use crate::EngineError;

use super::cold::{ColdEvalWork, ColdMoeSpec, HotExpertSlices};
use super::kernels::{dispatch_grouped_moe_pair, GroupedMoeIo, HotExpertBiases};
use super::loader::{
    dev_addr, run_cold_work, LayerColdBank, MoeExecConfig, MoeExecMode, MoeGpuCtx,
    OwnedLayerExperts, PackedWaveStaging,
};
use super::meta::{GroupedHotMeta, VerifyRouteBuffer};
use super::packs::{
    DEV_HOT_META_SIZE_BYTES, MAX_PCIE_MISSES, MAX_ROUTED_EXPERTS_CAP, PREFILL_CHUNK_M,
    PREFILL_META_MAX_GROUPS, SIZEOF_BATCH_ROUTED_PACK, SIZEOF_PREFILL_MOE_META,
    SIZEOF_PREFILL_ROUTED_PACK, SIZEOF_ROUTED_PACK,
};
use super::plan::EplbPacing;
use super::waves::{SplitWaveStaging, SPLIT_WAVE_MIN_M};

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
    ev_pool: EventPool,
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
    fn alloc_slot_table(
        ctx: &L0Context,
        list: &mut ImmediateList,
        cfg: &MoeExecConfig,
        need_st: bool,
        h_slot_table: &[i16],
    ) -> Result<Option<DeviceBuffer>, EngineError> {
        need_st
            .then(|| {
                if h_slot_table.is_empty() {
                    Ok(DeviceBuffer::alloc_aligned(
                        ctx,
                        (cfg.num_moe_layers.max(1) * cfg.num_experts * 2).max(64),
                    )?)
                } else {
                    upload_buf(ctx, list, cast_slice(h_slot_table))
                }
            })
            .transpose()
    }

    fn alloc_cpu_engine(cpu_threads: usize, spawn: bool) -> Result<CpuMoeEngine, EngineError> {
        if spawn {
            std::thread::spawn(move || CpuMoeEngine::new(cpu_threads))
                .join()
                .map_err(|_| EngineError::Runtime("cpu moe engine init panicked".into()))
        } else {
            Ok(CpuMoeEngine::new(cpu_threads))
        }
    }

    fn alloc_split_wave(
        ctx: &L0Context,
        ev_pool: &EventPool,
        cfg: &MoeExecConfig,
    ) -> Result<(SplitWaveStaging, DeviceBuffer), EngineError> {
        let cold_e = cfg.num_experts.saturating_sub(cfg.hot_cap);
        let cap = MAX_PCIE_MISSES.min(cold_e.next_multiple_of(2)).max(2);
        let sw = SplitWaveStaging::alloc(
            ctx,
            ev_pool,
            cfg.expert_lens(),
            (cfg.gu_quant, cfg.dn_quant, cfg.nvfp4_gu_gs_bytes()),
            cap,
            cfg.max_chunk_m,
        )?;
        let d_pref = DeviceBuffer::alloc_aligned(ctx, sw.wave_meta_cfg().2)?;
        Ok((sw, d_pref))
    }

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
        let d_slot_table = Self::alloc_slot_table(ctx, list, &cfg, need_st, &h_slot_table)?;
        let cpu_engine = Self::alloc_cpu_engine(cpu_threads, packed.is_some())?;
        let need_split_waves = packed.is_none()
            && matches!(cfg.mode, MoeExecMode::SplitPhase { .. })
            && cfg.max_chunk_m >= SPLIT_WAVE_MIN_M
            && cfg.hot_cap < cfg.num_experts
            && cfg.top_k <= MAX_ROUTED_EXPERTS_CAP
            && exp_b > 0;
        let ev_pool = EventPool::new(ctx, 10)?;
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
                let (sw, d_pref) = Self::alloc_split_wave(ctx, &ev_pool, &cfg)?;
                extra_vram = sw.vram_bytes();
                d_pref_meta = Some(d_pref);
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
            ev_pool,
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

    /// Attaches per-layer hot VRAM slot capacities (e.g. non-uniform MoNE retained counts or
    /// mixed-precision `AttnRes` layers).
    pub(crate) fn with_layer_hot_caps(mut self, caps: Vec<u32>) -> Self {
        self.layer_hot_caps = caps;
        self
    }

    /// Ensures `h_promo_stage` covers the per-plane max `expert_lens` across mixed-precision
    /// layers and optionally attaches 2-bank PCIe cold-wave staging for `Standard` prefill chunks.
    pub(crate) fn enable_standard_pcie_waves(
        &mut self,
        ctx: &L0Context,
        wave_cap: usize,
    ) -> Result<(), EngineError> {
        let need_promo = (self.expert_lens.total_bytes() + 12 + self.cfg.num_experts * 2).max(256);
        if self.h_promo_stage.len() < need_promo {
            self.h_promo_stage = PinnedHostBuffer::alloc_aligned(ctx, need_promo)?;
        }
        if self.split_wave.is_some()
            || self.cfg.max_chunk_m < SPLIT_WAVE_MIN_M
            || self.all_layers_resident()
            || wave_cap < 2
        {
            return Ok(());
        }
        let hybrid_nvfp4 = (0..self.cfg.num_moe_layers)
            .filter(|&l| self.layer_hot_cap(l) < self.cfg.num_experts)
            .fold((false, false), |(g, d), l| {
                let (gq, dq) = self.layer_quants(l);
                (
                    g || gq == ExpertQuant::Nvfp4G16,
                    d || dq == ExpertQuant::Nvfp4G16,
                )
            });
        let q_pair = (
            if hybrid_nvfp4.0 {
                ExpertQuant::Nvfp4G16
            } else {
                ExpertQuant::Mxfp8G32
            },
            if hybrid_nvfp4.1 {
                ExpertQuant::Nvfp4G16
            } else {
                ExpertQuant::Mxfp8G32
            },
        );
        let sw = SplitWaveStaging::alloc(
            ctx,
            &self.ev_pool,
            self.expert_lens,
            (q_pair.0, q_pair.1, self.cfg.nvfp4_gu_gs_bytes()),
            wave_cap,
            self.cfg.max_chunk_m,
        )?;
        self.vram_bytes += sw.vram_bytes();
        self.split_wave = Some(sw);
        Ok(())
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
    pub(super) fn layer_cold_spec(&self, layer: usize) -> ColdMoeSpec {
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

    pub(crate) fn mark_verify_pending(&mut self) {
        self.verify_routes.mark_pending();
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

    fn slot_row_addr(&self, moe_idx: usize) -> Result<u64, EngineError> {
        Ok(dev_addr(self.d_slot_table.as_ref(), "slot_table")?
            + ((moe_idx * self.cfg.num_experts * 2) as u64))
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
}
