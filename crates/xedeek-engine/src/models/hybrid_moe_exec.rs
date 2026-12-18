//! Shared hybrid GPU-hot + CPU-cold Sparse MoE execution engine (`W3A16G64`, `W4A16G128`,
//! `NVFP4_G16`) with zero-sync 100%-resident fast paths, overlapped GPU || Zen 4 `SpinPool`
//! evaluation, and async BCS TinyLFU hot/cold expert promotion.

use std::path::Path;

use bytemuck::{cast_slice, cast_slice_mut};
use xedeek_cpu_moe::CpuMoeEngine;
use xedeek_hf::PackedExpertBank;
use xedeek_l0::event::ROUTE_SPIN_BUDGET_US;
use xedeek_l0::{
    DeviceArena, DeviceBuffer, Event, EventPool, ImmediateList, KernelCatalog, L0Context,
    L0Runtime, MiscKernels, MoeKernels, PinnedHostBuffer,
};

use crate::causal_target::{
    split_expert_bank, upload_bytes_arena, upload_f32_arena, DevSlice, ExpertByteLens, ExpertQuant,
    UploadStagingRing,
};
use crate::flash_next::model_types::{HostColdLayerSource, HostLayerColdExperts};
pub(crate) use crate::flash_next::moe_exec::HotExpertSlices;
use crate::flash_next::moe_exec::{
    eval_cold_experts_batch, eval_cold_experts_m1, eval_cold_experts_prefill,
    stage_and_copy_expert_swap, ColdMoeSpec, ExpertSwapBuffers, ExpertSwapPayload, MAX_COLD_GROUPS,
};
use crate::flash_next::moe_packs::{
    moe_meta_addrs, PrefillMoeScratch, MAX_ROUTED_EXPERTS_CAP, PREFILL_META_MAX_GROUPS,
    SIZEOF_PREFILL_MOE_META,
};
use crate::flash_next::prefill::moe::{
    launch_build_prefill_hot_meta_dev, pack_prefill_hot_and_cold_groups,
    resident_prefill_max_groups,
};
use crate::flash_next::prep::budget::{MAX_VERIFY_M, PREFILL_CHUNK_M};
use crate::flash_next::verify::verify_ws::{
    VerifyRouteEntry, DEV_HOT_META_GROUP_CNT_OFF, DEV_HOT_META_GROUP_PAIRS_OFF,
    DEV_HOT_META_GROUP_SLOTS_OFF, DEV_HOT_META_GROUP_TOKS_OFF, DEV_HOT_META_GROUP_WTS_OFF,
    DEV_HOT_META_SIZE_BYTES, DEV_HOT_META_TOK_CNT_OFF, DEV_HOT_META_TOK_PAIRS_OFF,
};
use crate::linear_dispatch::{
    dispatch_moe_dn_grouped, dispatch_moe_dn_m1, dispatch_moe_gu_grouped, dispatch_moe_gu_m1,
};
use crate::policy::eplb::EplbRounds;
use crate::policy::hot_order::save_persisted_hot_order;
use crate::policy::{ExpertResidencyTracker, PolicyError, SwapDecision};
use crate::EngineError;

/// Owned per-layer host cold-expert buffers populated directly from HuggingFace Safetensors.
#[derive(Default)]
pub(crate) struct OwnedLayerExperts {
    cold: HostLayerColdExperts,
    gu_nv_gs: Vec<f32>,
    dn_nv_gs: Vec<f32>,
}

impl OwnedLayerExperts {
    pub(crate) fn from_banks(gu: PackedExpertBank, dn: PackedExpertBank) -> Self {
        let (gu_qw, gu_sc, gu_nv_sc, gu_nv_gs) = split_expert_bank(gu);
        let (dn_qw, dn_sc, dn_nv_sc, dn_nv_gs) = split_expert_bank(dn);
        Self {
            cold: HostLayerColdExperts::from_heap(gu_qw, gu_sc, gu_nv_sc, dn_qw, dn_sc, dn_nv_sc),
            gu_nv_gs,
            dn_nv_gs,
        }
    }
}

/// Owned host-memory store for cold routed MoE experts (`W3A16`, `W4A16`, and `NVFP4`).
pub(crate) struct OwnedExpertStore {
    layers: Vec<OwnedLayerExperts>,
    lens: ExpertByteLens,
}

impl OwnedExpertStore {
    pub(crate) fn new(layers: Vec<OwnedLayerExperts>, lens: ExpertByteLens) -> Self {
        Self { layers, lens }
    }

    fn layer(&self, layer: usize) -> Result<&OwnedLayerExperts, EngineError> {
        self.layers.get(layer).ok_or_else(|| {
            EngineError::Runtime(format!("OwnedExpertStore layer {layer} out of bounds"))
        })
    }

    fn layer_source(&self, layer: usize) -> Result<HostColdLayerSource<'_>, EngineError> {
        let l = self.layer(layer)?;
        Ok(HostColdLayerSource::new(
            &l.cold,
            self.lens,
            &l.gu_nv_gs,
            &l.dn_nv_gs,
        ))
    }

    fn view_raw_bytes(&self, layer: usize, eid: usize) -> Result<[&[u8]; 4], EngineError> {
        self.layer(layer)?.cold.view_raw_bytes(eid, self.lens)
    }

    fn gu_global_scale_pair(&self, layer: usize, eid: usize) -> [f32; 2] {
        self.layers
            .get(layer)
            .and_then(|h| h.gu_nv_gs.get(eid * 2..eid * 2 + 2))
            .map_or([1.0, 1.0], |s| [s[0], s[1]])
    }

    fn dn_global_scale(&self, layer: usize, eid: usize) -> f32 {
        self.layers
            .get(layer)
            .and_then(|h| h.dn_nv_gs.get(eid))
            .copied()
            .unwrap_or(1.0)
    }
}

/// Device scratch slices owned by the caller's workspace arena and passed into [`HybridMoeExec`].
#[derive(Debug, Clone, Copy)]
pub(crate) struct MoeDeviceScratch {
    pub(crate) d_moe_mid: DevSlice,
    pub(crate) d_moe_pair_out: DevSlice,
    pub(crate) d_y_cpu: DevSlice,
    pub(crate) d_router_ids: DevSlice,
    pub(crate) d_router_wts: DevSlice,
    pub(crate) d_router_keff: DevSlice,
    pub(crate) d_hot_slots: DevSlice,
    pub(crate) d_hot_wts: DevSlice,
    pub(crate) d_hot_cnt: DevSlice,
}

/// Static configuration for [`HybridMoeExec`].
#[derive(Debug, Clone, Copy)]
pub(crate) struct HybridMoeExecConfig {
    pub(crate) num_moe_layers: usize,
    pub(crate) num_experts: usize,
    pub(crate) hot_cap: usize,
    pub(crate) top_k: usize,
    pub(crate) hidden: usize,
    pub(crate) inter: usize,
    pub(crate) max_chunk_m: usize,
    pub(crate) gu_quant: ExpertQuant,
    pub(crate) dn_quant: ExpertQuant,
    pub(crate) swiglu_gate_cap: f32,
    pub(crate) swiglu_up_cap: f32,
    pub(crate) enable_eplb: bool,
    pub(crate) use_dynamic_keff: bool,
    pub(crate) dn_split_k: i32,
    pub(crate) enable_verify_batch: bool,
}

impl HybridMoeExecConfig {
    #[inline]
    #[must_use]
    const fn cold_moe_spec(&self) -> ColdMoeSpec {
        ColdMoeSpec {
            gu_quant: self.gu_quant,
            dn_quant: self.dn_quant,
            hidden: self.hidden,
            inter: self.inter,
            swiglu_gate_cap: self.swiglu_gate_cap,
            swiglu_up_cap: self.swiglu_up_cap,
        }
    }
}

/// Uploads the initial `hot_eids` subset of a layer's [`PackedExpertBank`] pair into `hot` via
/// `ring` (zero-copy single pass for both 100%-resident and hybrid loaders).
#[expect(
    clippy::too_many_arguments,
    reason = "streams initial hot expert weights and optional NVFP4 global scales into weight arena"
)]
pub(crate) fn upload_initial_hot_experts(
    weight_arena: &mut DeviceArena,
    list: &mut ImmediateList,
    ring: &mut UploadStagingRing,
    hot: HotExpertSlices,
    hot_eids: &[u32],
    gu_bank: &PackedExpertBank,
    dn_bank: &PackedExpertBank,
    lens: ExpertByteLens,
) -> Result<(), EngineError> {
    if hot_eids.is_empty() {
        return Ok(());
    }
    let bank_experts = match gu_bank {
        PackedExpertBank::W4a16 { num_experts, .. }
        | PackedExpertBank::W3a16 { num_experts, .. }
        | PackedExpertBank::Nvfp4 { num_experts, .. } => *num_experts,
    };
    let is_full_identity = hot_eids.len() == bank_experts
        && hot_eids.iter().enumerate().all(|(s, &e)| e as usize == s);
    let streams = [
        (hot.gu_qw, gu_bank.qweight_bytes(), lens.gu_qw),
        (hot.gu_sc, gu_bank.scale_bytes(), lens.gu_sc),
        (hot.dn_qw, dn_bank.qweight_bytes(), lens.dn_qw),
        (hot.dn_sc, dn_bank.scale_bytes(), lens.dn_sc),
    ];
    if is_full_identity {
        for (dst, bytes, _) in streams {
            upload_bytes_arena(weight_arena, list, ring, dst, bytes)?;
        }
        if let PackedExpertBank::Nvfp4 { global_scales, .. } = gu_bank {
            upload_f32_arena(weight_arena, list, ring, hot.gu_gs, global_scales)?;
        }
        if let PackedExpertBank::Nvfp4 { global_scales, .. } = dn_bank {
            upload_f32_arena(weight_arena, list, ring, hot.dn_gs, global_scales)?;
        }
        return Ok(());
    }
    let (mut gu_gs_buf, mut dn_gs_buf) = (Vec::new(), Vec::new());
    for (slot, &eid_u32) in hot_eids.iter().enumerate() {
        let eid = eid_u32 as usize;
        for (dst, all, stride) in streams {
            upload_bytes_arena(
                weight_arena,
                list,
                ring,
                dst.offset_bytes(slot * stride),
                &all[eid * stride..(eid + 1) * stride],
            )?;
        }
        if let PackedExpertBank::Nvfp4 { global_scales, .. } = gu_bank {
            gu_gs_buf.extend_from_slice(&global_scales[eid * 2..eid * 2 + 2]);
        }
        if let PackedExpertBank::Nvfp4 { global_scales, .. } = dn_bank {
            dn_gs_buf.push(global_scales[eid]);
        }
    }
    if !gu_gs_buf.is_empty() {
        upload_f32_arena(weight_arena, list, ring, hot.gu_gs, &gu_gs_buf)?;
    }
    if !dn_gs_buf.is_empty() {
        upload_f32_arena(weight_arena, list, ring, hot.dn_gs, &dn_gs_buf)?;
    }
    Ok(())
}

/// Grouped MoE hot-expert dispatch table addresses (shared by verify and prefill paths).
#[derive(Clone, Copy)]
struct GroupedHotMeta {
    slots: u64,
    cnt: u64,
    tids: u64,
    pids: u64,
    wts: u64,
    hcnt: u64,
    hpids: u64,
    num_groups: i32,
    tok_pair_stride: i32,
}

/// A one-row prompt and a multi-slot decode share kernels with other passes.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum MoePass {
    Prefill,
    Decode,
    Verify,
}

impl MoePass {
    fn record_rows<'a>(
        self,
        residency: &mut ExpertResidencyTracker,
        deferred: &mut [VerifyRouteEntry],
        layer: usize,
        top_k: usize,
        rows: impl ExactSizeIterator<Item = &'a [i32]>,
    ) -> Result<(), PolicyError> {
        match self {
            Self::Prefill => {
                for ids in rows {
                    residency.record_prefill_token(layer as u32, ids, top_k as u32)?;
                }
            }
            Self::Decode => record_decode_rows(residency, layer, top_k, rows)?,
            Self::Verify => {
                for (t, ids) in rows.enumerate() {
                    deferred[layer * MAX_VERIFY_M + t].capture(ids);
                }
            }
        }
        Ok(())
    }
}

/// TinyLFU counts each distinct expert once per round, including across independent slots.
fn record_decode_rows<'a>(
    residency: &mut ExpertResidencyTracker,
    layer: usize,
    top_k: usize,
    rows: impl ExactSizeIterator<Item = &'a [i32]>,
) -> Result<(), PolicyError> {
    let m = rows.len();
    let mut ids = [0; MAX_VERIFY_M * MAX_ROUTED_EXPERTS_CAP];
    let mut n = 0;
    for row in rows {
        ids[n..n + row.len()].copy_from_slice(row);
        n += row.len();
    }
    residency.record_decode_round(layer as u32, &ids[..n], m, top_k)
}

/// Unified hybrid GPU-hot + CPU-cold Sparse MoE residency & execution engine.
pub(crate) struct HybridMoeExec {
    cfg: HybridMoeExecConfig,
    residency: ExpertResidencyTracker,
    expert_store: OwnedExpertStore,
    cpu_engine: CpuMoeEngine,
    eplb_rounds: EplbRounds,
    planned_swaps: Vec<SwapDecision>,
    pending_promo: Option<SwapDecision>,
    d_slot_table: DeviceBuffer,
    d_dev_hot_batch_meta: Option<DeviceBuffer>,
    d_prefill_moe_meta: DeviceBuffer,
    vram_bytes: u64,
    h_x_norm: PinnedHostBuffer,
    h_y_cpu: PinnedHostBuffer,
    h_router_ids: PinnedHostBuffer,
    h_router_wts: PinnedHostBuffer,
    h_router_keff: Option<PinnedHostBuffer>,
    h_prefill_moe_meta: PinnedHostBuffer,
    h_promo_stage: PinnedHostBuffer,
    h_slot_table: Vec<i16>,
    _ev_pool: EventPool,
    ev_route: Event,
    ev_hot_moe: Event,
    ev_promo: Event,
    moe_scratch: PrefillMoeScratch,
    last_verify_routes: Vec<VerifyRouteEntry>,
    last_verify_routes_pending: bool,
}

impl HybridMoeExec {
    pub(crate) fn new(
        ctx: &L0Context,
        list: &mut ImmediateList,
        cfg: HybridMoeExecConfig,
        residency: ExpertResidencyTracker,
        expert_store: OwnedExpertStore,
        cpu_threads: usize,
        h_slot_table: Vec<i16>,
    ) -> Result<Self, EngineError> {
        let lens = ExpertByteLens::compute(cfg.gu_quant, cfg.dn_quant, cfg.hidden, cfg.inter);
        let expert_bytes = lens.total_bytes();
        let slot_bytes = (cfg.num_moe_layers.max(1) * cfg.num_experts * 2).max(64);
        let mut d_slot_table = DeviceBuffer::alloc_aligned(ctx, slot_bytes)?;
        if !h_slot_table.is_empty() {
            let st_bytes: &[u8] = cast_slice(&h_slot_table);
            let mut st_stage = PinnedHostBuffer::alloc_aligned(ctx, st_bytes.len())?;
            st_stage.write_bytes(st_bytes)?;
            list.copy_h2d(&mut d_slot_table, &st_stage, st_bytes.len(), None, &[])?;
        }
        let d_dev_hot_batch_meta = cfg
            .enable_verify_batch
            .then(|| DeviceBuffer::alloc_aligned(ctx, DEV_HOT_META_SIZE_BYTES))
            .transpose()?;
        let d_prefill_moe_meta = DeviceBuffer::alloc_aligned(ctx, SIZEOF_PREFILL_MOE_META)?;
        list.synchronize()?;

        let vram_bytes = (d_slot_table.len()
            + d_dev_hot_batch_meta.as_ref().map_or(0, DeviceBuffer::len)
            + d_prefill_moe_meta.len()) as u64;
        let ev_pool = EventPool::new(ctx, 4)?;
        let promo_stage_bytes = (expert_bytes + 12 + cfg.num_experts * 2).max(64);
        let h_router_keff = cfg
            .use_dynamic_keff
            .then(|| PinnedHostBuffer::alloc_aligned(ctx, (cfg.max_chunk_m * 4).max(64)))
            .transpose()?;
        let last_verify_routes = if cfg.enable_verify_batch {
            vec![VerifyRouteEntry::default(); cfg.num_moe_layers * MAX_VERIFY_M]
        } else {
            Vec::new()
        };

        Ok(Self {
            cfg,
            residency,
            expert_store,
            cpu_engine: CpuMoeEngine::new(cpu_threads),
            eplb_rounds: EplbRounds::new(),
            planned_swaps: Vec::new(),
            pending_promo: None,
            d_slot_table,
            d_dev_hot_batch_meta,
            d_prefill_moe_meta,
            vram_bytes,
            h_x_norm: PinnedHostBuffer::alloc_aligned(
                ctx,
                (cfg.max_chunk_m * cfg.hidden * 2).max(64),
            )?,
            h_y_cpu: PinnedHostBuffer::alloc_aligned(
                ctx,
                (cfg.max_chunk_m * cfg.hidden * 2).max(64),
            )?,
            h_router_ids: PinnedHostBuffer::alloc_aligned(
                ctx,
                (cfg.max_chunk_m * cfg.top_k * 4).max(64),
            )?,
            h_router_wts: PinnedHostBuffer::alloc_aligned(
                ctx,
                (cfg.max_chunk_m * cfg.top_k * 4).max(64),
            )?,
            h_router_keff,
            h_prefill_moe_meta: PinnedHostBuffer::alloc_aligned(ctx, SIZEOF_PREFILL_MOE_META)?,
            h_promo_stage: PinnedHostBuffer::alloc_aligned(ctx, promo_stage_bytes)?,
            h_slot_table,
            ev_route: ev_pool.create_event()?,
            ev_hot_moe: ev_pool.create_event()?,
            ev_promo: ev_pool.create_event()?,
            _ev_pool: ev_pool,
            moe_scratch: PrefillMoeScratch::new(cfg.num_experts),
            last_verify_routes,
            last_verify_routes_pending: false,
        })
    }

    /// Returns `(hot_cap, vram_bytes, moe_quant_label)` without exposing internal config.
    pub(crate) fn runtime_meta(&self) -> (usize, u64, String) {
        let label = if self.cfg.gu_quant == self.cfg.dn_quant {
            self.cfg.gu_quant.label().to_owned()
        } else {
            format!(
                "{}+{}",
                self.cfg.gu_quant.label(),
                self.cfg.dn_quant.label()
            )
        };
        (self.cfg.hot_cap, self.vram_bytes, label)
    }

    /// Aggregates `(total_routed, vram_hits, cpu_misses, eplb_promotions)` across all MoE layers.
    pub(crate) fn aggregate_stats(&self) -> (u64, u64, u64, u64) {
        let (mut routed, mut hits, mut misses, mut promos) = (0u64, 0u64, 0u64, 0u64);
        for l in 0..self.cfg.num_moe_layers as u32 {
            if let Ok(st) = self.residency.stats(l) {
                routed += st.total_routed;
                hits += st.vram_hits;
                misses += st.cpu_misses;
                promos += st.decode_promotions + st.prefill_promotions;
            }
        }
        (routed, hits, misses, promos)
    }

    /// Flushes any in-flight async BCS EPLB swap and optionally persists the hot expert order.
    pub(crate) fn flush_and_save(
        &mut self,
        hot_order_path: Option<&Path>,
    ) -> Result<(), EngineError> {
        self.finish_pending_promotion(None)?;
        if let Some(path) = hot_order_path {
            let _ = save_persisted_hot_order(path, &self.residency);
        }
        Ok(())
    }

    /// Flushes pending promotions, clears deferred verify routes, and optionally resets the prefill window.
    pub(crate) fn reset(&mut self, clear_prefill_window: bool) -> Result<(), EngineError> {
        self.finish_pending_promotion(None)?;
        if clear_prefill_window {
            self.residency.reset_prefill_window(0);
        }
        self.last_verify_routes_pending = false;
        Ok(())
    }

    /// Dispatches routed MoE for `m == 1`, `2..=8` verify/batch, or `m > 8` prefill chunks.
    #[expect(
        clippy::too_many_arguments,
        reason = "unified M=1 / verify-batch / prefill routed MoE entry point"
    )]
    pub(crate) fn exec_routed(
        &mut self,
        moe_idx: usize,
        m: usize,
        hot: HotExpertSlices,
        sc: &MoeDeviceScratch,
        weight_arena: &mut DeviceArena,
        ws_arena: &mut DeviceArena,
        runtime: &mut L0Runtime,
        catalog: &KernelCatalog,
        d_norm: DevSlice,
        d_res: u64,
        pass: MoePass,
    ) -> Result<(), EngineError> {
        self.finish_pending_promotion(Some(moe_idx))?;
        if pass == MoePass::Verify && self.cfg.hot_cap < self.cfg.num_experts {
            self.last_verify_routes_pending = true;
        }
        if m == 1 {
            self.exec_routed_m1(
                moe_idx,
                hot,
                sc,
                weight_arena,
                ws_arena,
                runtime,
                catalog,
                d_norm,
                d_res,
                pass,
            )
        } else if m <= MAX_VERIFY_M && self.cfg.enable_verify_batch {
            self.exec_routed_verify_batch(
                moe_idx, m, hot, sc, ws_arena, runtime, catalog, d_norm, d_res, pass,
            )
        } else {
            self.exec_routed_prefill_chunk(
                moe_idx, m, hot, sc, ws_arena, runtime, catalog, d_norm, d_res,
            )
        }
    }

    /// Only the destination layer reads the replaced weights and slot row. A staging
    /// buffer reuse or lifecycle drain passes no layer and always requires completion.
    fn finish_pending_promotion(&mut self, next_layer: Option<usize>) -> Result<(), EngineError> {
        let Some(sw) = self.pending_promo else {
            return Ok(());
        };
        if next_layer.is_none_or(|layer| layer == sw.layer_idx as usize) {
            self.ev_promo.wait()?;
        } else if !self.ev_promo.is_complete()? {
            return Ok(());
        }
        self.residency.finish_swap(&sw)?;
        self.pending_promo = None;
        Ok(())
    }

    /// Runs `M=1` routed MoE after the model-specific router kernel has populated `d_router_*`.
    #[expect(
        clippy::too_many_arguments,
        reason = "dispatches M=1 hot-GPU and overlapped cold-CPU MoE with optional async EPLB"
    )]
    fn exec_routed_m1(
        &mut self,
        moe_idx: usize,
        hot: HotExpertSlices,
        sc: &MoeDeviceScratch,
        weight_arena: &mut DeviceArena,
        ws_arena: &mut DeviceArena,
        runtime: &mut L0Runtime,
        catalog: &KernelCatalog,
        d_norm: DevSlice,
        d_res: u64,
        pass: MoePass,
    ) -> Result<(), EngineError> {
        let (num_e, top_k) = (self.cfg.num_experts, self.cfg.top_k);
        if self.cfg.hot_cap == num_e {
            let list = runtime.compute()?;
            return self.launch_m1_hot_experts(
                catalog,
                list,
                hot,
                d_norm.addr,
                d_res,
                sc.d_moe_mid.addr,
                sc.d_router_ids.addr,
                sc.d_router_wts.addr,
                top_k as i32,
            );
        }

        {
            let list = runtime.compute()?;
            self.enqueue_route_d2h(ws_arena, list, d_norm, sc, 1, true)?;
            if self.cfg.hot_cap > 0 {
                let d_slot_row = self.d_slot_table.device_addr() + ((moe_idx * num_e * 2) as u64);
                MoeKernels::new(catalog).moe_build_hot_pack_dev(
                    list,
                    sc.d_router_ids.addr,
                    sc.d_router_wts.addr,
                    Some(sc.d_router_keff.addr),
                    d_slot_row,
                    sc.d_hot_slots.addr,
                    sc.d_hot_wts.addr,
                    Some(sc.d_hot_cnt.addr),
                    top_k as i32,
                    None,
                    &[],
                )?;
                self.launch_m1_hot_experts(
                    catalog,
                    list,
                    hot,
                    d_norm.addr,
                    d_res,
                    sc.d_moe_mid.addr,
                    sc.d_hot_slots.addr,
                    sc.d_hot_wts.addr,
                    top_k as i32,
                )?;
            }
        }

        self.ev_route.wait_bounded_spin_us(ROUTE_SPIN_BUDGET_US)?;
        let ids: &[i32] = cast_slice(&self.h_router_ids.as_bytes()[..top_k * 4]);
        let wts: &[f32] = cast_slice(&self.h_router_wts.as_bytes()[..top_k * 4]);
        let k_eff = self.read_keff(0);

        pass.record_rows(
            &mut self.residency,
            &mut self.last_verify_routes,
            moe_idx,
            top_k,
            std::iter::once(&ids[..k_eff]),
        )?;

        let mut cold_eids = [0usize; MAX_ROUTED_EXPERTS_CAP];
        let mut cold_wts = [0.0f32; MAX_ROUTED_EXPERTS_CAP];
        let mut n_cold = 0usize;
        for (&eid, &wt) in ids[..k_eff].iter().zip(&wts[..k_eff]) {
            if eid >= 0
                && (eid as usize) < num_e
                && self.residency.slot_of(moe_idx as u32, eid as u32)? < 0
            {
                cold_eids[n_cold] = eid as usize;
                cold_wts[n_cold] = wt;
                n_cold += 1;
            }
        }
        if n_cold > 0 {
            let act_b = self.cfg.hidden * 2;
            let source = self.expert_store.layer_source(moe_idx)?;
            let x_u16: &[u16] = cast_slice(&self.h_x_norm.as_bytes()[..act_b]);
            let y_u16: &mut [u16] = cast_slice_mut(&mut self.h_y_cpu.as_bytes_mut()[..act_b]);
            eval_cold_experts_m1(
                &self.cpu_engine,
                &source,
                self.cfg.cold_moe_spec(),
                &cold_eids[..n_cold],
                &cold_wts[..n_cold],
                x_u16,
                y_u16,
            )?;
            self.upload_and_accum_cpu_out(ws_arena, runtime, catalog, sc.d_y_cpu, d_res, 1)?;
        }

        if pass == MoePass::Decode && self.cfg.enable_eplb && self.cfg.hot_cap > 0 {
            self.residency
                .plan_rebalance(moe_idx as u32, &mut self.planned_swaps)?;
            // The first completion also proves the compute dependency for every
            // subsequent slot of this layer because they share one BCS stage.
            for i in 0..self.planned_swaps.len() {
                self.submit_promotion(self.planned_swaps[i], hot, weight_arena, runtime, i == 0)?;
            }
        }
        Ok(())
    }

    /// Runs `M=2..=8` grouped MoE verify/batch after the router kernel has populated `d_router_*`.
    #[expect(
        clippy::too_many_arguments,
        reason = "dispatches batched M=2..=8 grouped GPU-hot and CPU-cold MoE verification"
    )]
    fn exec_routed_verify_batch(
        &mut self,
        moe_idx: usize,
        m: usize,
        hot: HotExpertSlices,
        sc: &MoeDeviceScratch,
        ws_arena: &mut DeviceArena,
        runtime: &mut L0Runtime,
        catalog: &KernelCatalog,
        d_norm: DevSlice,
        d_res: u64,
        pass: MoePass,
    ) -> Result<(), EngineError> {
        let (num_e, top_k) = (self.cfg.num_experts, self.cfg.top_k);
        if self.cfg.hot_cap == num_e {
            return self.launch_batch_hot_experts(
                runtime,
                catalog,
                hot,
                sc,
                moe_idx,
                m,
                d_norm.addr,
                d_res,
            );
        }
        {
            let list = runtime.compute()?;
            self.enqueue_route_d2h(ws_arena, list, d_norm, sc, m, true)?;
        }
        if self.cfg.hot_cap > 0 {
            self.launch_batch_hot_experts(
                runtime,
                catalog,
                hot,
                sc,
                moe_idx,
                m,
                d_norm.addr,
                d_res,
            )?;
        }

        self.ev_route.wait_bounded_spin_us(ROUTE_SPIN_BUDGET_US)?;
        let ids_all: &[i32] = cast_slice(&self.h_router_ids.as_bytes()[..m * top_k * 4]);
        let wts_all: &[f32] = cast_slice(&self.h_router_wts.as_bytes()[..m * top_k * 4]);

        let (mut cold_eids, mut cold_toks, mut cold_wts, mut cold_cnt, mut n_cold) = (
            [0usize; MAX_COLD_GROUPS],
            [[0usize; 8]; MAX_COLD_GROUPS],
            [[0.0f32; 8]; MAX_COLD_GROUPS],
            [0usize; MAX_COLD_GROUPS],
            0usize,
        );
        let mut rows = [&[][..]; MAX_VERIFY_M];
        for (t, ids) in rows[..m].iter_mut().enumerate() {
            let k_eff = self.read_keff(t);
            let row = t * top_k;
            *ids = &ids_all[row..row + k_eff];
            for (j, &eid) in ids.iter().enumerate() {
                if eid < 0 || (eid as usize) >= num_e {
                    continue;
                }
                let eu = eid as usize;
                if self.residency.slot_of(moe_idx as u32, eid as u32)? < 0 {
                    let pos = cold_eids[..n_cold]
                        .iter()
                        .position(|&e| e == eu)
                        .unwrap_or_else(|| {
                            let idx = n_cold;
                            cold_eids[idx] = eu;
                            cold_cnt[idx] = 0;
                            n_cold += 1;
                            idx
                        });
                    let c = cold_cnt[pos];
                    if c < 8 {
                        cold_toks[pos][c] = t;
                        cold_wts[pos][c] = wts_all[row + j];
                        cold_cnt[pos] = c + 1;
                    }
                }
            }
        }
        pass.record_rows(
            &mut self.residency,
            &mut self.last_verify_routes,
            moe_idx,
            top_k,
            rows[..m].iter().copied(),
        )?;
        if n_cold > 0 {
            let act_b = m * self.cfg.hidden * 2;
            let source = self.expert_store.layer_source(moe_idx)?;
            let x_u16: &[u16] = cast_slice(&self.h_x_norm.as_bytes()[..act_b]);
            let y_u16: &mut [u16] = cast_slice_mut(&mut self.h_y_cpu.as_bytes_mut()[..act_b]);
            eval_cold_experts_batch(
                &self.cpu_engine,
                &source,
                self.cfg.cold_moe_spec(),
                m,
                n_cold,
                |i| {
                    let c = cold_cnt[i];
                    (cold_eids[i], &cold_toks[i][..c], &cold_wts[i][..c])
                },
                x_u16,
                y_u16,
            )?;
            self.upload_and_accum_cpu_out(ws_arena, runtime, catalog, sc.d_y_cpu, d_res, m)?;
        }
        Ok(())
    }

    /// Runs `M > 1` chunked prefill MoE after the model-specific router kernel has populated
    /// `d_router_*`.
    #[expect(
        clippy::too_many_arguments,
        reason = "dispatches 100%-resident zero-sync GPU or hybrid GPU+CPU prefill MoE"
    )]
    fn exec_routed_prefill_chunk(
        &mut self,
        moe_idx: usize,
        m: usize,
        hot: HotExpertSlices,
        sc: &MoeDeviceScratch,
        ws_arena: &mut DeviceArena,
        runtime: &mut L0Runtime,
        catalog: &KernelCatalog,
        d_norm: DevSlice,
        d_res: u64,
    ) -> Result<(), EngineError> {
        let (num_e, top_k) = (self.cfg.num_experts, self.cfg.top_k);
        let is_hybrid = self.cfg.hot_cap < num_e;

        // 100%-resident zero-sync GPU fast path.
        if !is_hybrid && m <= PREFILL_CHUNK_M && num_e <= 512 && top_k <= MAX_ROUTED_EXPERTS_CAP {
            let max_groups = resident_prefill_max_groups(m, top_k, num_e);
            if max_groups == 0 {
                return Ok(());
            }
            let meta = self.prefill_grouped_meta(max_groups);
            let d_slot_row = self.d_slot_table.device_addr() + ((moe_idx * num_e * 2) as u64);
            let list = runtime.compute()?;
            launch_build_prefill_hot_meta_dev(
                catalog,
                list,
                sc.d_router_ids.addr,
                sc.d_router_wts.addr,
                Some(sc.d_router_keff.addr),
                d_slot_row,
                self.d_prefill_moe_meta.device_addr(),
                m,
                num_e,
                top_k,
                max_groups,
            )?;
            return self.launch_grouped_hot(catalog, list, hot, sc, meta, d_norm.addr, d_res, m);
        }

        {
            let list = runtime.compute()?;
            self.enqueue_route_d2h(ws_arena, list, d_norm, sc, m, is_hybrid)?;
        }
        self.ev_route.wait()?;

        let num_groups = self.pack_host_prefill_groups(moe_idx, m, is_hybrid)?;
        if num_groups > 0 {
            let meta = self.prefill_grouped_meta(num_groups);
            let list = runtime.compute()?;
            list.copy_h2d(
                &mut self.d_prefill_moe_meta,
                &self.h_prefill_moe_meta,
                SIZEOF_PREFILL_MOE_META,
                None,
                &[],
            )?;
            self.launch_grouped_hot(catalog, list, hot, sc, meta, d_norm.addr, d_res, m)?;
        }

        if !self.moe_scratch.cold_pairs.is_empty() {
            let act_b = m * self.cfg.hidden * 2;
            let source = self.expert_store.layer_source(moe_idx)?;
            let x_u16: &[u16] = cast_slice(&self.h_x_norm.as_bytes()[..act_b]);
            let y_u16: &mut [u16] = cast_slice_mut(&mut self.h_y_cpu.as_bytes_mut()[..act_b]);
            let sc_ref = &self.moe_scratch;
            eval_cold_experts_prefill(
                &self.cpu_engine,
                &source,
                self.cfg.cold_moe_spec(),
                m,
                (0..num_e).filter_map(|e| {
                    let c = sc_ref.cold_cnt[e] as usize;
                    (c > 0).then(|| {
                        let off = sc_ref.cold_off[e] as usize;
                        (
                            e,
                            &sc_ref.cold_tok_ids[off..off + c],
                            &sc_ref.cold_wts[off..off + c],
                        )
                    })
                }),
                x_u16,
                y_u16,
            )?;
            self.upload_and_accum_cpu_out(ws_arena, runtime, catalog, sc.d_y_cpu, d_res, m)?;
        }
        Ok(())
    }

    /// Commits `n_valid` verified tokens to TinyLFU residency and schedules async BCS EPLB swaps.
    pub(crate) fn commit_verify_routes(
        &mut self,
        n_valid: usize,
        weight_arena: &mut DeviceArena,
        runtime: &mut L0Runtime,
        hot_for_layer: impl Fn(usize) -> HotExpertSlices,
    ) -> Result<(), EngineError> {
        if !self.last_verify_routes_pending {
            return Ok(());
        }
        self.last_verify_routes_pending = false;
        let (num_e, top_k) = (self.cfg.num_experts, self.cfg.top_k);
        if n_valid == 0 || self.cfg.hot_cap >= num_e {
            return Ok(());
        }
        let (layers, _) = self.last_verify_routes.as_chunks::<MAX_VERIFY_M>();
        for (layer, routes) in layers.iter().enumerate() {
            record_decode_rows(
                &mut self.residency,
                layer,
                top_k,
                routes[..n_valid].iter().map(|e| &e.ids[..e.k_eff as usize]),
            )?;
        }
        if self.cfg.enable_eplb && self.cfg.hot_cap > 0 {
            self.eplb_rounds
                .plan(&mut self.residency, &mut self.planned_swaps)?;
            for i in 0..self.planned_swaps.len() {
                let dec = self.planned_swaps[i];
                let hot = hot_for_layer(dec.layer_idx as usize);
                self.submit_promotion(dec, hot, weight_arena, runtime, false)?;
            }
        }
        Ok(())
    }

    fn read_keff(&self, token_idx: usize) -> usize {
        self.h_router_keff
            .as_ref()
            .map_or(self.cfg.top_k, |h| {
                let ks: &[i32] = cast_slice(h.as_bytes());
                ks[token_idx].max(0) as usize
            })
            .min(self.cfg.top_k)
            .min(MAX_ROUTED_EXPERTS_CAP)
    }

    fn enqueue_route_d2h(
        &mut self,
        ws_arena: &DeviceArena,
        list: &mut ImmediateList,
        d_norm: DevSlice,
        sc: &MoeDeviceScratch,
        m: usize,
        copy_norm: bool,
    ) -> Result<(), EngineError> {
        self.ev_route.reset()?;
        if copy_norm {
            d_norm.copy_d2h(
                ws_arena,
                list,
                &mut self.h_x_norm,
                0,
                m * self.cfg.hidden * 2,
                None,
                &[],
            )?;
        }
        let route_bytes = m * self.cfg.top_k * 4;
        sc.d_router_ids.copy_d2h(
            ws_arena,
            list,
            &mut self.h_router_ids,
            0,
            route_bytes,
            None,
            &[],
        )?;
        let wts_sig = self.h_router_keff.is_none().then_some(&self.ev_route);
        sc.d_router_wts.copy_d2h(
            ws_arena,
            list,
            &mut self.h_router_wts,
            0,
            route_bytes,
            wts_sig,
            &[],
        )?;
        if let Some(ref mut h_keff) = self.h_router_keff {
            sc.d_router_keff.copy_d2h(
                ws_arena,
                list,
                h_keff,
                0,
                m * 4,
                Some(&self.ev_route),
                &[],
            )?;
        }
        Ok(())
    }

    fn pack_host_prefill_groups(
        &mut self,
        moe_idx: usize,
        m: usize,
        is_hybrid: bool,
    ) -> Result<usize, EngineError> {
        let (num_e, top_k) = (self.cfg.num_experts, self.cfg.top_k);
        let ids: &[i32] = cast_slice(&self.h_router_ids.as_bytes()[..m * top_k * 4]);
        let wts: &[f32] = cast_slice(&self.h_router_wts.as_bytes()[..m * top_k * 4]);
        let keff: Option<&[i32]> = self
            .h_router_keff
            .as_ref()
            .map(|h| cast_slice(&h.as_bytes()[..m * 4]));
        pack_prefill_hot_and_cold_groups(
            &mut self.residency,
            &mut self.moe_scratch,
            self.h_prefill_moe_meta.as_bytes_mut(),
            &self.h_slot_table[moe_idx * num_e..(moe_idx + 1) * num_e],
            moe_idx,
            m,
            num_e,
            top_k,
            self.cfg.hot_cap > 0,
            is_hybrid,
            ids,
            wts,
            keff,
        )
    }

    fn submit_promotion(
        &mut self,
        dec: SwapDecision,
        hot: HotExpertSlices,
        weight_arena: &mut DeviceArena,
        runtime: &mut L0Runtime,
        wait_hot_moe: bool,
    ) -> Result<(), EngineError> {
        let moe_idx = dec.layer_idx as usize;
        self.finish_pending_promotion(None)?;

        let swap = self.residency.prepare_swap(&dec)?;
        let eid = dec.promote_expert as usize;
        let raws = self.expert_store.view_raw_bytes(moe_idx, eid)?;
        let gu_gs = (self.cfg.gu_quant == ExpertQuant::Nvfp4G16)
            .then(|| self.expert_store.gu_global_scale_pair(moe_idx, eid));
        let dn_gs = (self.cfg.dn_quant == ExpertQuant::Nvfp4G16)
            .then(|| self.expert_store.dn_global_scale(moe_idx, eid));

        // BCS may still be waiting on the previous compute event while unrelated
        // layers run. Re-arm it only after the previous promotion has completed.
        if wait_hot_moe {
            self.ev_hot_moe.reset()?;
            runtime.compute()?.barrier(Some(&self.ev_hot_moe), &[])?;
        }
        let copy = runtime.copy()?;
        let wait_ev = [&self.ev_hot_moe];
        let first_copy_wait = if wait_hot_moe { &wait_ev[..] } else { &[] };
        stage_and_copy_expert_swap(
            &swap,
            hot,
            ExpertSwapPayload { raws, gu_gs, dn_gs },
            &mut ExpertSwapBuffers {
                weight_arena,
                list: copy,
                h_promo_stage: &mut self.h_promo_stage,
                h_slot_table: &mut self.h_slot_table,
                d_slot_table: &mut self.d_slot_table,
                ev_promo: &self.ev_promo,
            },
            first_copy_wait,
        )?;
        swap.begin();
        self.pending_promo = Some(dec);
        Ok(())
    }

    fn upload_and_accum_cpu_out(
        &self,
        ws_arena: &mut DeviceArena,
        runtime: &mut L0Runtime,
        catalog: &KernelCatalog,
        d_y_cpu: DevSlice,
        d_res: u64,
        m: usize,
    ) -> Result<(), EngineError> {
        let list = runtime.compute()?;
        d_y_cpu.copy_h2d(
            ws_arena,
            list,
            &self.h_y_cpu,
            0,
            m * self.cfg.hidden * 2,
            None,
            &[],
        )?;
        MiscKernels::new(catalog).residual_add_f16(
            list,
            d_res,
            d_y_cpu.addr,
            d_res,
            m as i32,
            self.cfg.hidden as i32,
            None,
            &[],
        )?;
        Ok(())
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "dispatches M=1 hot expert Gate+Up SwiGLU and Down accumulation kernels"
    )]
    fn launch_m1_hot_experts(
        &self,
        catalog: &KernelCatalog,
        list: &mut ImmediateList,
        hot: HotExpertSlices,
        d_x: u64,
        d_res: u64,
        d_moe_mid: u64,
        d_ids: u64,
        d_wts: u64,
        num_active: i32,
    ) -> Result<(), EngineError> {
        let (hidden, inter) = (self.cfg.hidden as i32, self.cfg.inter as i32);
        dispatch_moe_gu_m1(
            catalog,
            list,
            self.cfg.gu_quant,
            d_x,
            hot.gu_qw.addr,
            hot.gu_sc.addr,
            hot.gu_gs.addr,
            d_ids,
            d_moe_mid,
            num_active,
            inter,
            hidden,
            self.cfg.swiglu_gate_cap,
            self.cfg.swiglu_up_cap,
        )?;
        dispatch_moe_dn_m1(
            catalog,
            list,
            self.cfg.dn_quant,
            d_moe_mid,
            hot.dn_qw.addr,
            hot.dn_sc.addr,
            hot.dn_gs.addr,
            d_ids,
            d_wts,
            d_res,
            num_active,
            hidden,
            inter,
            Some(d_res),
            self.cfg.dn_split_k,
        )?;
        Ok(())
    }

    fn prefill_grouped_meta(&self, num_groups: usize) -> GroupedHotMeta {
        let a = moe_meta_addrs(
            self.d_prefill_moe_meta.device_addr(),
            PREFILL_META_MAX_GROUPS,
            PREFILL_CHUNK_M,
        );
        GroupedHotMeta {
            slots: a.slots,
            cnt: a.cnt,
            tids: a.tids,
            pids: a.pids,
            wts: a.wts,
            hcnt: a.hcnt,
            hpids: a.hpids,
            num_groups: num_groups as i32,
            tok_pair_stride: MAX_ROUTED_EXPERTS_CAP as i32,
        }
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "dispatches M=2..=8 grouped GPU-hot MoE verify kernels"
    )]
    fn launch_batch_hot_experts(
        &self,
        runtime: &mut L0Runtime,
        catalog: &KernelCatalog,
        hot: HotExpertSlices,
        sc: &MoeDeviceScratch,
        moe_idx: usize,
        m: usize,
        d_x: u64,
        d_res: u64,
    ) -> Result<(), EngineError> {
        let (num_e, top_k) = (self.cfg.num_experts, self.cfg.top_k);
        let dm = self
            .d_dev_hot_batch_meta
            .as_ref()
            .ok_or_else(|| {
                EngineError::Runtime("verify batch metadata buffer not allocated".into())
            })?
            .device_addr();
        let d_slot_row = self.d_slot_table.device_addr() + ((moe_idx * num_e * 2) as u64);
        let list = runtime.compute()?;
        MoeKernels::new(catalog).moe_build_batch_hot_meta_dev(
            list,
            sc.d_router_ids.addr,
            sc.d_router_wts.addr,
            Some(sc.d_router_keff.addr),
            d_slot_row,
            dm,
            m as i32,
            top_k as i32,
            None,
            &[],
        )?;
        let meta = GroupedHotMeta {
            slots: dm + (DEV_HOT_META_GROUP_SLOTS_OFF as u64),
            cnt: dm + (DEV_HOT_META_GROUP_CNT_OFF as u64),
            tids: dm + (DEV_HOT_META_GROUP_TOKS_OFF as u64),
            pids: dm + (DEV_HOT_META_GROUP_PAIRS_OFF as u64),
            wts: dm + (DEV_HOT_META_GROUP_WTS_OFF as u64),
            hcnt: dm + (DEV_HOT_META_TOK_CNT_OFF as u64),
            hpids: dm + (DEV_HOT_META_TOK_PAIRS_OFF as u64),
            num_groups: (m * top_k) as i32,
            tok_pair_stride: top_k as i32,
        };
        self.launch_grouped_hot(catalog, list, hot, sc, meta, d_x, d_res, m)
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "dispatches grouped GPU-hot Gate+Up SwiGLU and Down kernels for verify and prefill"
    )]
    fn launch_grouped_hot(
        &self,
        catalog: &KernelCatalog,
        list: &mut ImmediateList,
        hot: HotExpertSlices,
        sc: &MoeDeviceScratch,
        meta: GroupedHotMeta,
        d_x: u64,
        d_res: u64,
        m: usize,
    ) -> Result<(), EngineError> {
        dispatch_moe_gu_grouped(
            catalog,
            list,
            self.cfg.gu_quant,
            d_x,
            hot.gu_qw.addr,
            hot.gu_sc.addr,
            hot.gu_gs.addr,
            meta.slots,
            meta.cnt,
            meta.tids,
            meta.pids,
            sc.d_moe_mid.addr,
            meta.num_groups,
            self.cfg.inter as i32,
            self.cfg.hidden as i32,
            self.cfg.swiglu_gate_cap,
            self.cfg.swiglu_up_cap,
        )?;
        dispatch_moe_dn_grouped(
            catalog,
            list,
            self.cfg.dn_quant,
            sc.d_moe_mid.addr,
            hot.dn_qw.addr,
            hot.dn_sc.addr,
            hot.dn_gs.addr,
            meta.slots,
            meta.cnt,
            meta.pids,
            meta.wts,
            meta.hcnt,
            meta.hpids,
            sc.d_moe_pair_out.addr,
            d_res,
            m as i32,
            meta.tok_pair_stride,
            meta.num_groups,
            self.cfg.hidden as i32,
            self.cfg.inter as i32,
            Some(d_res),
        )?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::policy::ExpertResidencyConfig;

    fn tracker() -> Result<ExpertResidencyTracker, PolicyError> {
        ExpertResidencyTracker::new(ExpertResidencyConfig {
            num_layers: 1,
            num_experts: 4,
            hot_capacity: 2,
            ..Default::default()
        })
    }

    #[test]
    fn one_token_prefill_leaves_decode_frequency_unchanged() -> Result<(), PolicyError> {
        let mut tracker = tracker()?;
        MoePass::Prefill.record_rows(&mut tracker, &mut [], 0, 2, std::iter::once(&[2][..]))?;
        let stats = tracker.stats(0)?;
        assert_eq!((stats.prefill_routed, stats.decode_routed), (1, 0));
        assert_eq!(tracker.freq(0, 2)?, 0);
        Ok(())
    }

    #[test]
    fn batch_decode_deduplicates_frequency_across_slots() -> Result<(), PolicyError> {
        let mut tracker = tracker()?;
        let rows = [&[2, 3][..], &[2][..]];
        MoePass::Decode.record_rows(&mut tracker, &mut [], 0, 2, rows.into_iter())?;
        let stats = tracker.stats(0)?;
        assert_eq!((stats.prefill_routed, stats.decode_routed), (0, 3));
        assert_eq!((tracker.freq(0, 2)?, tracker.freq(0, 3)?), (1, 1));
        Ok(())
    }

    #[test]
    fn verification_defers_all_rows_until_commit() -> Result<(), PolicyError> {
        let mut tracker = tracker()?;
        let mut pending = [VerifyRouteEntry::default(); MAX_VERIFY_M];
        let rows = [&[2, 3][..], &[1][..]];
        MoePass::Verify.record_rows(&mut tracker, &mut pending, 0, 2, rows.into_iter())?;
        assert_eq!(tracker.stats(0)?.total_routed, 0);
        assert_eq!(&pending[0].ids[..pending[0].k_eff as usize], &[2, 3]);
        assert_eq!(&pending[1].ids[..pending[1].k_eff as usize], &[1]);
        Ok(())
    }
}
