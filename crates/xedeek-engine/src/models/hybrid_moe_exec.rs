//! Shared hybrid GPU-hot + CPU-cold Sparse MoE execution engine (`W3A16G64`, `W4A16G128`,
//! `NVFP4_G16`) with zero-sync 100%-resident fast paths, overlapped GPU || Zen 4 `SpinPool`
//! evaluation, and async BCS TinyLFU hot/cold expert promotion.

use std::path::Path;

use bytemuck::{cast_slice, cast_slice_mut};
use xedeek_cpu_moe::{CpuExpertBatchGroup, CpuExpertPrefillGroup, CpuExpertView, CpuMoeEngine};
use xedeek_hf::PackedExpertBank;
use xedeek_l0::event::ROUTE_SPIN_BUDGET_US;
use xedeek_l0::{
    DeviceArena, DeviceBuffer, Event, EventPool, ImmediateList, KernelCatalog, L0Context,
    L0Runtime, MiscKernels, MoeKernels, Nvfp4Kernels, PinnedHostBuffer,
};

use crate::causal_target::{
    eval_cold_nvfp4_experts_f16, expert_quant_cpu_moe_fmt, upload_bytes_arena, upload_f32_arena,
    DevSlice, ExpertByteLens, ExpertQuant, Nvfp4ColdExpertGroup, Nvfp4ColdExpertView,
    UploadStagingRing,
};
use crate::dflash2::kernels::moe_build_batch_hot_meta_dev;
use crate::flash_next::moe_packs::{
    moe_meta_addrs, MoeMetaMut, PrefillMoeScratch, MAX_ROUTED_EXPERTS_CAP,
    PREFILL_META_GROUP_STRIDE, PREFILL_META_MAX_GROUPS, SIZEOF_PREFILL_MOE_META,
};
use crate::flash_next::prefill::moe::resident_prefill_max_groups;
use crate::flash_next::prep::budget::{MAX_VERIFY_M, PREFILL_CHUNK_M};
use crate::flash_next::prep::hot_order::save_persisted_hot_order;
use crate::flash_next::verify::verify_ws::{
    VerifyRouteEntry, DEV_HOT_META_GROUP_CNT_OFF, DEV_HOT_META_GROUP_PAIRS_OFF,
    DEV_HOT_META_GROUP_SLOTS_OFF, DEV_HOT_META_GROUP_TOKS_OFF, DEV_HOT_META_GROUP_WTS_OFF,
    DEV_HOT_META_SIZE_BYTES, DEV_HOT_META_TOK_CNT_OFF, DEV_HOT_META_TOK_PAIRS_OFF,
};
use crate::kernels::{moe_w3a16_down_accum, moe_w4a16_gate_up_swiglu};
use crate::lm_head::{dispatch_moe_dn_grouped, dispatch_moe_gu_grouped};
use crate::policy::{ExpertResidencyTracker, SwapDecision};
use crate::EngineError;

const EMPTY_BATCH_GROUP: CpuExpertBatchGroup<'static> = CpuExpertBatchGroup {
    expert: CpuExpertView {
        gate_up_qw: &[],
        gate_up_sc: &[],
        down_qw: &[],
        down_sc: &[],
    },
    num_tokens: 0,
    token_indices: [0; 8],
    route_weights: [0.0; 8],
};

/// Computes per-expert packed byte lengths `(gu_qw, gu_sc, dn_qw, dn_sc)`.
#[must_use]
pub(crate) fn compute_expert_byte_lens(
    gu_quant: ExpertQuant,
    dn_quant: ExpertQuant,
    hidden: usize,
    inter: usize,
) -> ExpertByteLens {
    ExpertByteLens {
        gu_qw: gu_quant.qweight_u32_count(2 * inter, hidden) * 4,
        gu_sc: gu_quant.scale_bytes(2 * inter, hidden),
        dn_qw: dn_quant.qweight_u32_count(hidden, inter) * 4,
        dn_sc: dn_quant.scale_bytes(hidden, inter),
    }
}

/// Owned per-layer host cold-expert buffers populated directly from HuggingFace Safetensors.
#[derive(Default)]
pub(crate) struct OwnedLayerExperts {
    gu_qw: Vec<u32>,
    gu_sc: Vec<u16>,
    gu_nv_sc: Vec<u8>,
    gu_nv_gs: Vec<f32>,
    dn_qw: Vec<u32>,
    dn_sc: Vec<u16>,
    dn_nv_sc: Vec<u8>,
    dn_nv_gs: Vec<f32>,
}

fn split_bank(bank: PackedExpertBank) -> (Vec<u32>, Vec<u16>, Vec<u8>, Vec<f32>) {
    match bank {
        PackedExpertBank::W4a16 { qw, sc, .. } | PackedExpertBank::W3a16 { qw, sc, .. } => {
            (qw, sc, Vec::new(), Vec::new())
        }
        PackedExpertBank::Nvfp4 {
            qw,
            sc,
            global_scales,
            ..
        } => (qw, Vec::new(), sc, global_scales),
    }
}

impl OwnedLayerExperts {
    pub(crate) fn from_banks(gu: PackedExpertBank, dn: PackedExpertBank) -> Self {
        let (gu_qw, gu_sc, gu_nv_sc, gu_nv_gs) = split_bank(gu);
        let (dn_qw, dn_sc, dn_nv_sc, dn_nv_gs) = split_bank(dn);
        Self {
            gu_qw,
            gu_sc,
            gu_nv_sc,
            gu_nv_gs,
            dn_qw,
            dn_sc,
            dn_nv_sc,
            dn_nv_gs,
        }
    }
}

fn slice_chunk<'a, T>(
    buf: &'a [T],
    idx: usize,
    len: usize,
    label: &str,
) -> Result<&'a [T], EngineError> {
    let off = idx * len;
    buf.get(off..off + len)
        .ok_or_else(|| EngineError::Runtime(format!("cold {label} slice out of bounds")))
}

/// Owned host-memory store for cold routed MoE experts (`W3A16`, `W4A16`, and `NVFP4`).
pub(crate) struct OwnedExpertStore {
    layers: Vec<OwnedLayerExperts>,
    gu_qw_u32: usize,
    gu_sc_bytes: usize,
    dn_qw_u32: usize,
    dn_sc_bytes: usize,
}

impl OwnedExpertStore {
    pub(crate) fn new(layers: Vec<OwnedLayerExperts>, lens: ExpertByteLens) -> Self {
        Self {
            layers,
            gu_qw_u32: lens.gu_qw / 4,
            gu_sc_bytes: lens.gu_sc,
            dn_qw_u32: lens.dn_qw / 4,
            dn_sc_bytes: lens.dn_sc,
        }
    }

    fn layer(&self, layer: usize) -> Result<&OwnedLayerExperts, EngineError> {
        self.layers.get(layer).ok_or_else(|| {
            EngineError::Runtime(format!("OwnedExpertStore layer {layer} out of bounds"))
        })
    }

    fn view(&self, layer: usize, eid: usize) -> Result<CpuExpertView<'_>, EngineError> {
        let h = self.layer(layer)?;
        Ok(CpuExpertView {
            gate_up_qw: slice_chunk(&h.gu_qw, eid, self.gu_qw_u32, "gu_qw")?,
            gate_up_sc: slice_chunk(&h.gu_sc, eid, self.gu_sc_bytes / 2, "gu_sc")?,
            down_qw: slice_chunk(&h.dn_qw, eid, self.dn_qw_u32, "dn_qw")?,
            down_sc: slice_chunk(&h.dn_sc, eid, self.dn_sc_bytes / 2, "dn_sc")?,
        })
    }

    fn view_raw_bytes(&self, layer: usize, eid: usize) -> Result<[&[u8]; 4], EngineError> {
        let h = self.layer(layer)?;
        let gu_qw = cast_slice(slice_chunk(&h.gu_qw, eid, self.gu_qw_u32, "gu_qw")?);
        let gu_sc = if h.gu_nv_sc.is_empty() {
            cast_slice(slice_chunk(&h.gu_sc, eid, self.gu_sc_bytes / 2, "gu_sc")?)
        } else {
            slice_chunk(&h.gu_nv_sc, eid, self.gu_sc_bytes, "gu_nv_sc")?
        };
        let dn_qw = cast_slice(slice_chunk(&h.dn_qw, eid, self.dn_qw_u32, "dn_qw")?);
        let dn_sc = if h.dn_nv_sc.is_empty() {
            cast_slice(slice_chunk(&h.dn_sc, eid, self.dn_sc_bytes / 2, "dn_sc")?)
        } else {
            slice_chunk(&h.dn_nv_sc, eid, self.dn_sc_bytes, "dn_nv_sc")?
        };
        Ok([gu_qw, gu_sc, dn_qw, dn_sc])
    }

    fn view_nvfp4(&self, layer: usize, eid: usize) -> Result<Nvfp4ColdExpertView<'_>, EngineError> {
        let h = self.layer(layer)?;
        let [gate_s2, up_s2] = self.gu_global_scale_pair(layer, eid);
        Ok(Nvfp4ColdExpertView {
            gate_up_qw: slice_chunk(&h.gu_qw, eid, self.gu_qw_u32, "nvfp4 gu_qw")?,
            gate_up_sc: slice_chunk(&h.gu_nv_sc, eid, self.gu_sc_bytes, "nvfp4 gu_sc")?,
            gate_s2,
            up_s2,
            down_qw: slice_chunk(&h.dn_qw, eid, self.dn_qw_u32, "nvfp4 dn_qw")?,
            down_sc: slice_chunk(&h.dn_nv_sc, eid, self.dn_sc_bytes, "nvfp4 dn_sc")?,
            down_s2: self.dn_global_scale(layer, eid),
        })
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

/// Device-resident hot-expert weight slices for one MoE layer.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct HotExpertSlices {
    pub(crate) gu_qw: DevSlice,
    pub(crate) gu_sc: DevSlice,
    pub(crate) gu_gs: DevSlice,
    pub(crate) dn_qw: DevSlice,
    pub(crate) dn_sc: DevSlice,
    pub(crate) dn_gs: DevSlice,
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

/// Unified hybrid GPU-hot + CPU-cold Sparse MoE residency & execution engine.
pub(crate) struct HybridMoeExec {
    cfg: HybridMoeExecConfig,
    lens: ExpertByteLens,
    residency: ExpertResidencyTracker,
    expert_store: OwnedExpertStore,
    cpu_engine: CpuMoeEngine,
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
        let lens = compute_expert_byte_lens(cfg.gu_quant, cfg.dn_quant, cfg.hidden, cfg.inter);
        let expert_bytes = lens.gu_qw + lens.gu_sc + lens.dn_qw + lens.dn_sc;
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
            lens,
            residency,
            expert_store,
            cpu_engine: CpuMoeEngine::new(cpu_threads),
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
        self.flush_pending_promotions()?;
        if let Some(path) = hot_order_path {
            let _ = save_persisted_hot_order(path, &self.residency);
        }
        Ok(())
    }

    /// Flushes pending promotions, clears deferred verify routes, and optionally resets the prefill window.
    pub(crate) fn reset(&mut self, clear_prefill_window: bool) -> Result<(), EngineError> {
        self.flush_pending_promotions()?;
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
        allow_eplb: bool,
        defer_residency: bool,
    ) -> Result<(), EngineError> {
        if m == 1 {
            if defer_residency && self.cfg.hot_cap < self.cfg.num_experts {
                self.last_verify_routes_pending = true;
            }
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
                allow_eplb,
                defer_residency,
            )
        } else if m <= MAX_VERIFY_M && self.cfg.enable_verify_batch {
            if defer_residency && self.cfg.hot_cap < self.cfg.num_experts {
                self.last_verify_routes_pending = true;
            }
            self.exec_routed_verify_batch(
                moe_idx,
                m,
                hot,
                sc,
                ws_arena,
                runtime,
                catalog,
                d_norm,
                d_res,
                defer_residency,
            )
        } else {
            self.exec_routed_prefill_chunk(
                moe_idx, m, hot, sc, ws_arena, runtime, catalog, d_norm, d_res,
            )
        }
    }

    fn flush_pending_promotions(&mut self) -> Result<(), EngineError> {
        if let Some(sw) = self.pending_promo.take() {
            self.ev_promo.wait()?;
            self.ev_promo.reset()?;
            self.residency.finish_swap(&sw)?;
        }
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
        allow_eplb: bool,
        defer_residency: bool,
    ) -> Result<(), EngineError> {
        let (hidden, inter, num_e, top_k) = (
            self.cfg.hidden,
            self.cfg.inter,
            self.cfg.num_experts,
            self.cfg.top_k,
        );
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

        self.flush_pending_promotions()?;
        {
            let list = runtime.compute()?;
            self.enqueue_route_d2h(ws_arena, list, d_norm, sc, 1, true)?;
            if self.cfg.hot_cap > 0 {
                self.ev_hot_moe.reset()?;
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
                list.barrier(Some(&self.ev_hot_moe), &[])?;
            }
        }

        self.ev_route.wait_bounded_spin_us(ROUTE_SPIN_BUDGET_US)?;
        let ids: &[i32] = cast_slice(&self.h_router_ids.as_bytes()[..top_k * 4]);
        let wts: &[f32] = cast_slice(&self.h_router_wts.as_bytes()[..top_k * 4]);
        let k_eff = self.read_keff(0);

        if defer_residency && !self.last_verify_routes.is_empty() {
            let entry = &mut self.last_verify_routes[moe_idx * MAX_VERIFY_M];
            entry.k_eff = k_eff as u8;
            entry.ids[..k_eff].copy_from_slice(&ids[..k_eff]);
        } else {
            self.residency
                .record_decode_round(moe_idx as u32, &ids[..k_eff], 1, top_k)?;
        }

        let (mut cold_eids, mut cold_wts) = (Vec::with_capacity(k_eff), Vec::with_capacity(k_eff));
        for (&eid, &wt) in ids[..k_eff].iter().zip(&wts[..k_eff]) {
            if eid >= 0
                && (eid as usize) < num_e
                && self.residency.slot_of(moe_idx as u32, eid as u32)? < 0
            {
                cold_eids.push(eid as usize);
                cold_wts.push(wt);
            }
        }
        if !cold_eids.is_empty() {
            let x_u16: &[u16] = cast_slice(&self.h_x_norm.as_bytes()[..hidden * 2]);
            let y_u16: &mut [u16] = cast_slice_mut(&mut self.h_y_cpu.as_bytes_mut()[..hidden * 2]);
            if let (Some(gu_fmt), Some(dn_fmt)) = (
                expert_quant_cpu_moe_fmt(self.cfg.gu_quant),
                expert_quant_cpu_moe_fmt(self.cfg.dn_quant),
            ) {
                let mut views = Vec::with_capacity(cold_eids.len());
                for &eid in &cold_eids {
                    views.push(self.expert_store.view(moe_idx, eid)?);
                }
                self.cpu_engine.eval_cold_experts_f16(
                    gu_fmt, dn_fmt, x_u16, &views, &cold_wts, hidden, inter, y_u16,
                )?;
            } else if self.cfg.gu_quant == ExpertQuant::Nvfp4G16
                && self.cfg.dn_quant == ExpertQuant::Nvfp4G16
            {
                let tok0 = [0usize];
                let mut nv_groups = Vec::with_capacity(cold_eids.len());
                for (i, &eid) in cold_eids.iter().enumerate() {
                    nv_groups.push(Nvfp4ColdExpertGroup {
                        expert: self.expert_store.view_nvfp4(moe_idx, eid)?,
                        token_indices: &tok0,
                        route_weights: &cold_wts[i..=i],
                    });
                }
                eval_cold_nvfp4_experts_f16(
                    x_u16,
                    1,
                    &nv_groups,
                    hidden,
                    inter,
                    self.cfg.swiglu_gate_cap,
                    self.cfg.swiglu_up_cap,
                    y_u16,
                )?;
            } else {
                return Err(self.mixed_cold_err());
            }
            self.upload_and_accum_cpu_out(ws_arena, runtime, catalog, sc.d_y_cpu, d_res, 1)?;
        }

        if allow_eplb && !defer_residency && self.cfg.enable_eplb && self.cfg.hot_cap > 0 {
            self.schedule_async_promotion(moe_idx, hot, weight_arena, runtime, true)?;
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
        defer_residency: bool,
    ) -> Result<(), EngineError> {
        let (hidden, inter, num_e, top_k) = (
            self.cfg.hidden,
            self.cfg.inter,
            self.cfg.num_experts,
            self.cfg.top_k,
        );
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
            [0usize; 64],
            [[0usize; 8]; 64],
            [[0.0f32; 8]; 64],
            [0usize; 64],
            0usize,
        );
        for t in 0..m {
            let k_eff = self.read_keff(t);
            let row = t * top_k;
            if defer_residency && !self.last_verify_routes.is_empty() {
                let entry = &mut self.last_verify_routes[moe_idx * MAX_VERIFY_M + t];
                entry.k_eff = k_eff as u8;
                entry.ids[..k_eff].copy_from_slice(&ids_all[row..row + k_eff]);
            } else {
                self.residency.record_prefill_token(
                    moe_idx as u32,
                    &ids_all[row..row + k_eff],
                    top_k as u32,
                )?;
            }
            for j in 0..k_eff {
                let eid = ids_all[row + j];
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
                    cold_toks[pos][c] = t;
                    cold_wts[pos][c] = wts_all[row + j];
                    cold_cnt[pos] = c + 1;
                }
            }
        }
        if n_cold > 0 {
            let x_u16: &[u16] = cast_slice(&self.h_x_norm.as_bytes()[..m * hidden * 2]);
            let y_u16: &mut [u16] =
                cast_slice_mut(&mut self.h_y_cpu.as_bytes_mut()[..m * hidden * 2]);
            if let (Some(gu_fmt), Some(dn_fmt)) = (
                expert_quant_cpu_moe_fmt(self.cfg.gu_quant),
                expert_quant_cpu_moe_fmt(self.cfg.dn_quant),
            ) {
                let mut groups = [EMPTY_BATCH_GROUP; 64];
                for i in 0..n_cold {
                    groups[i] = CpuExpertBatchGroup {
                        expert: self.expert_store.view(moe_idx, cold_eids[i])?,
                        num_tokens: cold_cnt[i],
                        token_indices: cold_toks[i],
                        route_weights: cold_wts[i],
                    };
                }
                self.cpu_engine.eval_cold_experts_batch_f16(
                    gu_fmt,
                    dn_fmt,
                    x_u16,
                    m,
                    &groups[..n_cold],
                    hidden,
                    inter,
                    y_u16,
                )?;
            } else if self.cfg.gu_quant == ExpertQuant::Nvfp4G16
                && self.cfg.dn_quant == ExpertQuant::Nvfp4G16
            {
                let mut nv_groups = Vec::with_capacity(n_cold);
                for i in 0..n_cold {
                    let c = cold_cnt[i];
                    nv_groups.push(Nvfp4ColdExpertGroup {
                        expert: self.expert_store.view_nvfp4(moe_idx, cold_eids[i])?,
                        token_indices: &cold_toks[i][..c],
                        route_weights: &cold_wts[i][..c],
                    });
                }
                eval_cold_nvfp4_experts_f16(
                    x_u16,
                    m,
                    &nv_groups,
                    hidden,
                    inter,
                    self.cfg.swiglu_gate_cap,
                    self.cfg.swiglu_up_cap,
                    y_u16,
                )?;
            } else {
                return Err(self.mixed_cold_err());
            }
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
        let (hidden, inter, num_e, top_k) = (
            self.cfg.hidden,
            self.cfg.inter,
            self.cfg.num_experts,
            self.cfg.top_k,
        );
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
            MoeKernels::new(catalog).moe_build_prefill_hot_meta_dev(
                list,
                sc.d_router_ids.addr,
                sc.d_router_wts.addr,
                Some(sc.d_router_keff.addr),
                d_slot_row,
                meta.slots,
                meta.cnt,
                meta.tids,
                meta.pids,
                meta.wts,
                meta.hcnt,
                meta.hpids,
                m as i32,
                num_e as i32,
                top_k as i32,
                max_groups as i32,
                None,
                &[],
            )?;
            return self.launch_grouped_hot(catalog, list, hot, sc, meta, d_norm.addr, d_res, m);
        }

        self.flush_pending_promotions()?;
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
            let x_u16: &[u16] = cast_slice(&self.h_x_norm.as_bytes()[..m * hidden * 2]);
            let y_u16: &mut [u16] =
                cast_slice_mut(&mut self.h_y_cpu.as_bytes_mut()[..m * hidden * 2]);
            if let (Some(gu_fmt), Some(dn_fmt)) = (
                expert_quant_cpu_moe_fmt(self.cfg.gu_quant),
                expert_quant_cpu_moe_fmt(self.cfg.dn_quant),
            ) {
                let mut cold_groups = Vec::with_capacity(num_e);
                for e in 0..num_e {
                    let c = self.moe_scratch.cold_cnt[e];
                    if c > 0 {
                        let off = self.moe_scratch.cold_off[e] as usize;
                        cold_groups.push(CpuExpertPrefillGroup {
                            expert: self.expert_store.view(moe_idx, e)?,
                            token_indices: &self.moe_scratch.cold_tok_ids[off..off + (c as usize)],
                            route_weights: &self.moe_scratch.cold_wts[off..off + (c as usize)],
                        });
                    }
                }
                self.cpu_engine.eval_cold_experts_prefill_f16(
                    gu_fmt,
                    dn_fmt,
                    x_u16,
                    m,
                    &cold_groups,
                    hidden,
                    inter,
                    y_u16,
                )?;
            } else if self.cfg.gu_quant == ExpertQuant::Nvfp4G16
                && self.cfg.dn_quant == ExpertQuant::Nvfp4G16
            {
                let mut nv_groups = Vec::with_capacity(num_e);
                for e in 0..num_e {
                    let c = self.moe_scratch.cold_cnt[e];
                    if c > 0 {
                        let off = self.moe_scratch.cold_off[e] as usize;
                        nv_groups.push(Nvfp4ColdExpertGroup {
                            expert: self.expert_store.view_nvfp4(moe_idx, e)?,
                            token_indices: &self.moe_scratch.cold_tok_ids[off..off + (c as usize)],
                            route_weights: &self.moe_scratch.cold_wts[off..off + (c as usize)],
                        });
                    }
                }
                eval_cold_nvfp4_experts_f16(
                    x_u16,
                    m,
                    &nv_groups,
                    hidden,
                    inter,
                    self.cfg.swiglu_gate_cap,
                    self.cfg.swiglu_up_cap,
                    y_u16,
                )?;
            } else {
                return Err(self.mixed_cold_err());
            }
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
        let mut rr = Vec::with_capacity(n_valid * top_k);
        for l in 0..self.cfg.num_moe_layers {
            rr.clear();
            for t in 0..n_valid {
                let e = &self.last_verify_routes[l * MAX_VERIFY_M + t];
                rr.extend(
                    e.ids[..e.k_eff as usize]
                        .iter()
                        .copied()
                        .filter(|&id| id >= 0 && (id as usize) < num_e),
                );
            }
            if !rr.is_empty() {
                self.residency
                    .record_decode_round(l as u32, &rr, n_valid, top_k)?;
            }
            if self.cfg.enable_eplb && self.cfg.hot_cap > 0 {
                self.schedule_async_promotion(l, hot_for_layer(l), weight_arena, runtime, false)?;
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

    fn mixed_cold_err(&self) -> EngineError {
        EngineError::Runtime(format!(
            "unsupported mixed cold-expert CPU fallback gu={:?} dn={:?}",
            self.cfg.gu_quant, self.cfg.dn_quant
        ))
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
        let slot_row = &self.h_slot_table[moe_idx * num_e..(moe_idx + 1) * num_e];
        let meta = MoeMetaMut::from_bytes_mut(
            &mut self.h_prefill_moe_meta.as_bytes_mut()[..SIZEOF_PREFILL_MOE_META],
            PREFILL_META_MAX_GROUPS,
            PREFILL_CHUNK_M,
            m,
        );
        let scratch = &mut self.moe_scratch;
        scratch.hot_eid_to_grp[..num_e].fill(-1);
        scratch.cold_cnt[..num_e].fill(0);
        scratch.cold_pairs.clear();
        let (mut num_groups, mut pair_cursor) = (0usize, 0usize);
        for ti in 0..m {
            let k_eff = keff
                .map_or(top_k, |ks| ks[ti].max(0) as usize)
                .min(top_k)
                .min(MAX_ROUTED_EXPERTS_CAP);
            let row = ti * top_k;
            if is_hybrid {
                self.residency.record_prefill_token(
                    moe_idx as u32,
                    &ids[row..row + k_eff],
                    top_k as u32,
                )?;
            }
            for j in 0..k_eff {
                let eid = ids[row + j];
                if eid < 0 || (eid as usize) >= num_e {
                    continue;
                }
                let (eu, wt) = (eid as usize, wts[row + j]);
                let slot = if self.cfg.hot_cap > 0 {
                    slot_row[eu]
                } else {
                    -1
                };
                if slot >= 0 {
                    let mut g = scratch.hot_eid_to_grp[eu];
                    if g < 0 || meta.group_tok_cnt[g as usize] >= PREFILL_META_GROUP_STRIDE as i32 {
                        if num_groups >= PREFILL_META_MAX_GROUPS {
                            continue;
                        }
                        g = num_groups as i16;
                        num_groups += 1;
                        scratch.hot_eid_to_grp[eu] = g;
                        meta.group_slots[g as usize] = i32::from(slot);
                        meta.group_tok_cnt[g as usize] = 0;
                    }
                    let gu = g as usize;
                    let pos = meta.group_tok_cnt[gu] as usize;
                    meta.group_tok_cnt[gu] = (pos + 1) as i32;
                    let pid = pair_cursor as i32;
                    pair_cursor += 1;
                    let goff = gu * PREFILL_META_GROUP_STRIDE + pos;
                    meta.group_tok_ids[goff] = ti as i32;
                    meta.group_pair_ids[goff] = pid;
                    meta.group_tok_wts[goff] = wt;
                    let hc = meta.tok_hot_cnt[ti] as usize;
                    meta.tok_hot_pair_ids[ti * MAX_ROUTED_EXPERTS_CAP + hc] = pid;
                    meta.tok_hot_cnt[ti] = (hc + 1) as i32;
                } else {
                    scratch.cold_cnt[eu] += 1;
                    scratch.cold_pairs.push((ti, eid, wt));
                }
            }
        }
        scratch.build_csr_cold(num_e);
        Ok(num_groups)
    }

    fn schedule_async_promotion(
        &mut self,
        moe_idx: usize,
        hot: HotExpertSlices,
        weight_arena: &mut DeviceArena,
        runtime: &mut L0Runtime,
        wait_hot_moe: bool,
    ) -> Result<(), EngineError> {
        if !self.cfg.enable_eplb
            || self.cfg.hot_cap == 0
            || self.cfg.hot_cap >= self.cfg.num_experts
        {
            return Ok(());
        }
        let mut decisions = Vec::new();
        self.residency
            .plan_rebalance(moe_idx as u32, &mut decisions)?;
        let Some(dec) = decisions.into_iter().next() else {
            return Ok(());
        };
        self.flush_pending_promotions()?;

        let (gu_qw_b, gu_sc_b, dn_qw_b, dn_sc_b) = (
            self.lens.gu_qw,
            self.lens.gu_sc,
            self.lens.dn_qw,
            self.lens.dn_sc,
        );
        let expert_bytes = gu_qw_b + gu_sc_b + dn_qw_b + dn_sc_b;
        let gu_is_nvfp4 = self.cfg.gu_quant == ExpertQuant::Nvfp4G16;
        let dn_is_nvfp4 = self.cfg.dn_quant == ExpertQuant::Nvfp4G16;
        let gs_off_gu = expert_bytes;
        let gs_off_dn = gs_off_gu + usize::from(gu_is_nvfp4) * 8;
        let slot_row_off = gs_off_dn + usize::from(dn_is_nvfp4) * 4;
        let num_e = self.cfg.num_experts;
        {
            let [gu_qw_src, gu_sc_src, dn_qw_src, dn_sc_src] = self
                .expert_store
                .view_raw_bytes(moe_idx, dec.promote_expert as usize)?;
            let st = self.h_promo_stage.as_bytes_mut();
            st[..gu_qw_b].copy_from_slice(gu_qw_src);
            st[gu_qw_b..gu_qw_b + gu_sc_b].copy_from_slice(gu_sc_src);
            st[gu_qw_b + gu_sc_b..gu_qw_b + gu_sc_b + dn_qw_b].copy_from_slice(dn_qw_src);
            st[gu_qw_b + gu_sc_b + dn_qw_b..expert_bytes].copy_from_slice(dn_sc_src);
            if gu_is_nvfp4 {
                let pair = self
                    .expert_store
                    .gu_global_scale_pair(moe_idx, dec.promote_expert as usize);
                st[gs_off_gu..gs_off_gu + 8].copy_from_slice(cast_slice(&pair));
            }
            if dn_is_nvfp4 {
                let s2 = self
                    .expert_store
                    .dn_global_scale(moe_idx, dec.promote_expert as usize);
                st[gs_off_dn..gs_off_dn + 4].copy_from_slice(&s2.to_le_bytes());
            }
            let row_base = moe_idx * num_e;
            self.h_slot_table[row_base + (dec.evict_expert as usize)] = -1;
            self.h_slot_table[row_base + (dec.promote_expert as usize)] = dec.vram_slot;
            let row_bytes: &[u8] = cast_slice(&self.h_slot_table[row_base..row_base + num_e]);
            st[slot_row_off..slot_row_off + num_e * 2].copy_from_slice(row_bytes);
        }

        self.residency.begin_swap(&dec)?;
        self.ev_promo.reset()?;
        let slot = dec.vram_slot as usize;
        let copy = runtime.copy()?;
        let wait_ev = [&self.ev_hot_moe];
        let wait = if wait_hot_moe { &wait_ev[..] } else { &[] };
        for (dst, src_off, stride, is_first) in [
            (hot.gu_qw, 0, gu_qw_b, true),
            (hot.gu_sc, gu_qw_b, gu_sc_b, false),
            (hot.dn_qw, gu_qw_b + gu_sc_b, dn_qw_b, false),
            (hot.dn_sc, gu_qw_b + gu_sc_b + dn_qw_b, dn_sc_b, false),
        ] {
            dst.offset_bytes(slot * stride).copy_h2d(
                weight_arena,
                copy,
                &self.h_promo_stage,
                src_off,
                stride,
                None,
                if is_first { wait } else { &[] },
            )?;
        }
        if gu_is_nvfp4 {
            hot.gu_gs.offset_bytes(slot * 8).copy_h2d(
                weight_arena,
                copy,
                &self.h_promo_stage,
                gs_off_gu,
                8,
                None,
                &[],
            )?;
        }
        if dn_is_nvfp4 {
            hot.dn_gs.offset_bytes(slot * 4).copy_h2d(
                weight_arena,
                copy,
                &self.h_promo_stage,
                gs_off_dn,
                4,
                None,
                &[],
            )?;
        }
        copy.copy_h2d_at(
            &mut self.d_slot_table,
            moe_idx * num_e * 2,
            &self.h_promo_stage,
            slot_row_off,
            num_e * 2,
            Some(&self.ev_promo),
            &[],
        )?;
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
        match self.cfg.gu_quant {
            ExpertQuant::W3A16G64 => MoeKernels::new(catalog).moe_w3a16_gate_up_swiglu(
                list,
                d_x,
                hot.gu_qw.addr,
                hot.gu_sc.addr,
                d_ids,
                d_moe_mid,
                num_active,
                inter,
                hidden,
                self.cfg.swiglu_gate_cap,
                self.cfg.swiglu_up_cap,
                0,
                None,
                &[],
            )?,
            ExpertQuant::W4A16G128 => moe_w4a16_gate_up_swiglu(
                catalog,
                list,
                d_x,
                hot.gu_qw.addr,
                hot.gu_sc.addr,
                d_ids,
                d_moe_mid,
                num_active,
                inter,
                hidden,
                self.cfg.swiglu_gate_cap,
                self.cfg.swiglu_up_cap,
                0,
            )?,
            ExpertQuant::Nvfp4G16 => Nvfp4Kernels::new(catalog).moe_nvfp4_gate_up_swiglu(
                list,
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
                0,
                None,
                &[],
            )?,
        }
        match self.cfg.dn_quant {
            ExpertQuant::W3A16G64 => moe_w3a16_down_accum(
                catalog,
                list,
                d_moe_mid,
                hot.dn_qw.addr,
                hot.dn_sc.addr,
                d_ids,
                d_wts,
                d_res,
                num_active,
                hidden,
                inter,
                Some(d_res),
                0,
            )?,
            ExpertQuant::W4A16G128 => MoeKernels::new(catalog).moe_w4a16_down_accum(
                list,
                d_moe_mid,
                hot.dn_qw.addr,
                hot.dn_sc.addr,
                d_ids,
                d_wts,
                d_res,
                num_active,
                hidden,
                inter,
                Some(d_res),
                self.cfg.dn_split_k,
                None,
                &[],
            )?,
            ExpertQuant::Nvfp4G16 => Nvfp4Kernels::new(catalog).moe_nvfp4_down_accum(
                list,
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
                0,
                None,
                &[],
            )?,
        }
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
        moe_build_batch_hot_meta_dev(
            catalog,
            list,
            sc.d_router_ids.addr,
            sc.d_router_wts.addr,
            Some(sc.d_router_keff.addr),
            d_slot_row,
            dm,
            m as i32,
            top_k as i32,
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
