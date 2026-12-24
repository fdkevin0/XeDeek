//! Unified hybrid GPU-hot + CPU-cold Sparse MoE execution engine across all 5
//! [`ExpertQuant`] formats, plus shared verify-route tracking, async BCS EPLB swap
//! execution, and cold-expert CPU evaluation/H2D upload primitives.

use std::collections::BTreeMap;
use std::path::Path;
use std::time::{Duration, Instant};

use bytemuck::{cast_slice, cast_slice_mut};
use xedeek_core::ModelConfig;
use xedeek_cpu_moe::CpuMoeEngine;
use xedeek_hf::PackedExpertBank;
use xedeek_l0::event::ROUTE_SPIN_BUDGET_US;
use xedeek_l0::{
    ComputeSink, DeviceArena, DeviceBuffer, Event, EventPool, ImmediateList, KernelCatalog,
    L0Context, L0Runtime, MiscKernels, MoeKernels, PinnedHostBuffer,
};

use crate::arena_upload::WeightPass;
use crate::causal_target::{
    split_expert_bank, upload_bytes_arena, upload_f32_arena, DevSlice, ExpertByteLens, ExpertQuant,
    UploadStagingRing, MAX_VERIFY_M,
};
use crate::policy::eplb::EplbRounds;
use crate::policy::hot_order::save_persisted_hot_order;
use crate::policy::{ExpertResidencyConfig, ExpertResidencyTracker, PolicyError, SwapDecision};
use crate::EngineError;

use super::cold::{
    eval_cold_experts_batch, eval_cold_experts_m1, partition_m1_routes, populate_slot_table,
    stage_and_copy_expert_swap, ColdBatchRoutes, ColdExpertSource, ColdMoeSpec, ExpertSwapBuffers,
    ExpertSwapPayload, GroupedHotCsr, GroupedMoeRoutes, HostColdLayerSource, HostLayerColdExperts,
    HotExpertSlices, PreparedColdPrefill,
};
use super::kernels::{
    dispatch_grouped_moe_pair, dispatch_m1_moe_pair, GroupedMoeDispatch, GroupedMoeIo,
    HotExpertBiases, M1MoeDispatch, MoeActivation,
};
use super::meta::{
    build_batch_hot_meta_dev, pack_prefill_hot_and_cold_groups,
    try_build_resident_prefill_meta_dev, GroupedHotMeta, MoeMetaTarget,
};
use super::packs::{
    PrefillMoeScratch, VerifyRouteEntry, BATCH_ROUTED_KEFF_OFF, BATCH_ROUTED_WTS_OFF,
    DEV_HOT_META_SIZE_BYTES, MAX_ROUTED_EXPERTS_CAP, PREFILL_CHUNK_M, PREFILL_META_MAX_GROUPS,
    SIZEOF_BATCH_ROUTED_PACK, SIZEOF_PREFILL_MOE_META,
};

/// Last-token routed `(expert_ids, expert_weights)` diagnostic probe.
pub(crate) type RouteProbe = (Vec<i32>, Vec<f32>);

/// Owned per-layer host cold-expert buffers (`W3A16`, `W4A16`, `NVFP4`, `MXFP4`).
#[derive(Default)]
pub(crate) struct OwnedLayerExperts {
    cold: HostLayerColdExperts,
    gu_nv_gs: Vec<f32>,
    dn_nv_gs: Vec<f32>,
}

impl OwnedLayerExperts {
    pub(crate) fn from_banks(gu: PackedExpertBank, dn: PackedExpertBank) -> Self {
        let ((gq, gs, gn, gu_nv_gs), (dq, ds, dn, dn_nv_gs)) =
            (split_expert_bank(gu), split_expert_bank(dn));
        Self {
            cold: HostLayerColdExperts::from_heap(gq, gs, gn, dq, ds, dn),
            gu_nv_gs,
            dn_nv_gs,
        }
    }

    pub(crate) fn from_mxfp4(
        w1_qw: Vec<u32>,
        w1_sc: Vec<u8>,
        w2_qw: Vec<u32>,
        w2_sc: Vec<u8>,
    ) -> Self {
        Self {
            cold: HostLayerColdExperts::from_mxfp4(w1_qw, w1_sc, w2_qw, w2_sc),
            ..Self::default()
        }
    }

    pub(crate) fn source(&self, lens: ExpertByteLens) -> HostColdLayerSource<'_> {
        HostColdLayerSource::new(&self.cold, lens, &self.gu_nv_gs, &self.dn_nv_gs)
    }
}

/// Allocates [`HotExpertSlices`] in `p` for `hot_cap` hot experts (0-byte null slices when `hot_cap == 0`).
pub(crate) fn alloc_hot_experts(
    p: &mut WeightPass<'_>,
    hot_cap: usize,
    lens: ExpertByteLens,
    (gu_q, dn_q): (ExpertQuant, ExpertQuant),
) -> Result<HotExpertSlices, EngineError> {
    let b = |cond, per| if cond { hot_cap * per } else { 0 };
    let h = hot_cap > 0;
    Ok(HotExpertSlices {
        gu_qw: p.alloc_slice(b(h, lens.gu_qw))?,
        gu_sc: p.alloc_slice(b(h, lens.gu_sc))?,
        dn_qw: p.alloc_slice(b(h, lens.dn_qw))?,
        dn_sc: p.alloc_slice(b(h, lens.dn_sc))?,
        gu_gs: p.alloc_slice(b(h && gu_q == ExpertQuant::Nvfp4G16, 8))?,
        dn_gs: p.alloc_slice(b(h && dn_q == ExpertQuant::Nvfp4G16, 4))?,
    })
}

fn bank_nvfp4_gs(bank: &PackedExpertBank) -> Option<&[f32]> {
    match bank {
        PackedExpertBank::Nvfp4 { global_scales, .. } => Some(global_scales),
        _ => None,
    }
}

/// Uploads the initial `hot_eids` subset of a layer's [`PackedExpertBank`] pair into `hot`.
#[expect(
    clippy::too_many_arguments,
    reason = "streams initial hot expert weights and optional NVFP4 scales"
)]
pub(crate) fn upload_initial_hot_experts(
    arena: &mut DeviceArena,
    list: &mut ImmediateList,
    ring: &mut UploadStagingRing,
    hot: &HotExpertSlices,
    hot_eids: &[u32],
    gu_bank: &PackedExpertBank,
    dn_bank: &PackedExpertBank,
    lens: ExpertByteLens,
) -> Result<(), EngineError> {
    if hot_eids.is_empty() {
        return Ok(());
    }
    let bank_e = match gu_bank {
        PackedExpertBank::W4a16 { num_experts, .. }
        | PackedExpertBank::W4a16G32Asym { num_experts, .. }
        | PackedExpertBank::W3a16 { num_experts, .. }
        | PackedExpertBank::Nvfp4 { num_experts, .. } => *num_experts,
    };
    let streams = [
        (hot.gu_qw, gu_bank.qweight_bytes(), lens.gu_qw),
        (hot.gu_sc, gu_bank.scale_bytes(), lens.gu_sc),
        (hot.dn_qw, dn_bank.qweight_bytes(), lens.dn_qw),
        (hot.dn_sc, dn_bank.scale_bytes(), lens.dn_sc),
    ];
    let (gu_s, dn_s) = (bank_nvfp4_gs(gu_bank), bank_nvfp4_gs(dn_bank));
    if hot_eids.len() == bank_e && hot_eids.iter().enumerate().all(|(s, &e)| e as usize == s) {
        for (dst, bytes, _) in streams {
            upload_bytes_arena(arena, list, ring, dst, bytes)?;
        }
        for (dst, gs) in [(hot.gu_gs, gu_s), (hot.dn_gs, dn_s)] {
            if let Some(s) = gs {
                upload_f32_arena(arena, list, ring, dst, s)?;
            }
        }
        return Ok(());
    }
    let (mut gu_gs, mut dn_gs) = (Vec::new(), Vec::new());
    for (slot, &eid_u32) in hot_eids.iter().enumerate() {
        let eid = eid_u32 as usize;
        for (dst, all, st) in streams {
            upload_bytes_arena(
                arena,
                list,
                ring,
                dst.offset_bytes(slot * st),
                &all[eid * st..(eid + 1) * st],
            )?;
        }
        if let Some(gs) = gu_s {
            gu_gs.extend_from_slice(&gs[eid * 2..eid * 2 + 2]);
        }
        if let Some(gs) = dn_s {
            dn_gs.push(gs[eid]);
        }
    }
    for (dst, v) in [(hot.gu_gs, &gu_gs), (hot.dn_gs, &dn_gs)] {
        if !v.is_empty() {
            upload_f32_arena(arena, list, ring, dst, v)?;
        }
    }
    Ok(())
}

/// Distinguishes prefill, online decode, and speculative verify passes sharing MoE kernels.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum MoePass {
    Prefill,
    Decode,
    Verify,
}

/// Records one decode round across `rows`, counting each distinct expert once per round.
pub(crate) fn record_decode_rows<'a>(
    residency: &mut ExpertResidencyTracker,
    layer: usize,
    top_k: usize,
    rows: impl ExactSizeIterator<Item = &'a [i32]>,
) -> Result<(), PolicyError> {
    let (m, mut ids, mut n) = (rows.len(), [0; MAX_VERIFY_M * MAX_ROUTED_EXPERTS_CAP], 0);
    for row in rows {
        ids[n..n + row.len()].copy_from_slice(row);
        n += row.len();
    }
    residency.record_decode_round(layer as u32, &ids[..n], m, top_k)
}

/// Shared deferred speculative-verify route buffer and multi-round EPLB swap planner.
pub(crate) struct VerifyRouteBuffer {
    routes: Vec<VerifyRouteEntry>,
    pending: bool,
    eplb_rounds: EplbRounds,
    planned_swaps: Vec<SwapDecision>,
}

impl VerifyRouteBuffer {
    #[must_use]
    pub(crate) const fn empty() -> Self {
        Self {
            routes: Vec::new(),
            pending: false,
            eplb_rounds: EplbRounds::new(),
            planned_swaps: Vec::new(),
        }
    }

    pub(crate) fn ensure_layers(&mut self, n: usize) {
        self.routes
            .resize(n * MAX_VERIFY_M, VerifyRouteEntry::default());
    }
    pub(crate) const fn mark_pending(&mut self) {
        self.pending = true;
    }
    pub(crate) const fn clear_pending(&mut self) {
        self.pending = false;
    }

    pub(crate) fn entry_mut(&mut self, layer: usize, row: usize) -> &mut VerifyRouteEntry {
        &mut self.routes[layer * MAX_VERIFY_M + row]
    }

    pub(crate) fn slice_mut(&mut self, l: usize, row: usize, m: usize) -> &mut [VerifyRouteEntry] {
        let start = l * MAX_VERIFY_M + row;
        &mut self.routes[start..start + m]
    }

    pub(crate) fn record_pass<'a>(
        &mut self,
        pass: MoePass,
        residency: &mut ExpertResidencyTracker,
        layer: usize,
        top_k: usize,
        rows: impl ExactSizeIterator<Item = &'a [i32]>,
    ) -> Result<(), PolicyError> {
        match pass {
            MoePass::Prefill => {
                for ids in rows {
                    residency.record_prefill_token(layer as u32, ids, top_k as u32)?;
                }
            }
            MoePass::Decode => record_decode_rows(residency, layer, top_k, rows)?,
            MoePass::Verify => {
                for (t, ids) in rows.enumerate() {
                    self.routes[layer * MAX_VERIFY_M + t].capture(ids);
                }
            }
        }
        Ok(())
    }

    /// Commits `n_valid` verified rows across `num_layers` to TinyLFU residency and plans EPLB swaps.
    pub(crate) fn commit_and_plan(
        &mut self,
        residency: &mut ExpertResidencyTracker,
        num_layers: usize,
        top_k: usize,
        n_valid: usize,
        enable_eplb: bool,
    ) -> Result<&[SwapDecision], EngineError> {
        self.planned_swaps.clear();
        if !std::mem::take(&mut self.pending) || n_valid == 0 {
            return Ok(&[]);
        }
        let (layers, _) = self.routes.as_chunks::<MAX_VERIFY_M>();
        for (layer, routes) in layers.iter().take(num_layers).enumerate() {
            let it = routes[..n_valid].iter().map(|e| &e.ids[..e.k_eff as usize]);
            record_decode_rows(residency, layer, top_k, it)?;
        }
        if enable_eplb {
            self.eplb_rounds.plan(residency, &mut self.planned_swaps)?;
        }
        Ok(&self.planned_swaps)
    }
}

/// Residency state transition policy for [`submit_expert_swap`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ExpertSwapCommit {
    PromptFill,
    Immediate,
    Deferred,
}

/// Prepares, stages, copies, and transitions residency for one expert promotion swap.
pub(crate) fn submit_expert_swap(
    residency: &mut ExpertResidencyTracker,
    dec: &SwapDecision,
    hot: &HotExpertSlices,
    payload: ExpertSwapPayload<'_>,
    bufs: &mut ExpertSwapBuffers<'_>,
    first_copy_wait: &[&Event],
    commit: ExpertSwapCommit,
) -> Result<(), EngineError> {
    let swap = residency.prepare_swap(dec)?;
    stage_and_copy_expert_swap(&swap, hot, payload, bufs, first_copy_wait)?;
    match commit {
        ExpertSwapCommit::PromptFill => swap.commit(true),
        ExpertSwapCommit::Immediate => {
            swap.begin();
            residency.finish_swap(dec)?;
        }
        ExpertSwapCommit::Deferred => swap.begin(),
    }
    Ok(())
}

/// Timing and GPU overlap telemetry from a cold CPU MoE evaluation.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct ColdEvalStats {
    pub(crate) elapsed: Duration,
    pub(crate) cpu_dominated: bool,
}

/// Work descriptor for unified cold-expert CPU evaluation and H2D upload.
pub(crate) enum ColdEvalWork<'a> {
    M1 {
        eids: &'a [usize],
        wts: &'a [f32],
    },
    Batch {
        m: usize,
        cold: &'a ColdBatchRoutes,
    },
    Prefill {
        m: usize,
        prepared: PreparedColdPrefill<'a>,
    },
}

/// Pinned host + device destination buffers for [`eval_and_upload_cold_dev`].
pub(crate) struct ColdUploadBufs<'a> {
    pub(crate) h_x_norm: &'a PinnedHostBuffer,
    pub(crate) h_y_cpu: &'a mut PinnedHostBuffer,
    pub(crate) ws_arena: &'a mut DeviceArena,
    pub(crate) list: &'a mut ImmediateList,
    pub(crate) d_dst: DevSlice,
}

/// Evaluates `M=1`, `M=2..=8`, or prefill cold experts on CPU and uploads FP16 output to `bufs.d_dst`.
pub(crate) fn eval_and_upload_cold_dev<'a, S: ColdExpertSource<'a>>(
    cpu: &CpuMoeEngine,
    source: &S,
    spec: ColdMoeSpec,
    work: ColdEvalWork<'a>,
    check_hot_done: Option<&Event>,
    bufs: &mut ColdUploadBufs<'_>,
) -> Result<ColdEvalStats, EngineError> {
    let m = match &work {
        ColdEvalWork::M1 { .. } => 1,
        ColdEvalWork::Batch { m, .. } | ColdEvalWork::Prefill { m, .. } => *m,
    };
    let bytes = m * spec.hidden * 2;
    let x: &[u16] = cast_slice(&bufs.h_x_norm.as_bytes()[..bytes]);
    let y: &mut [u16] = cast_slice_mut(&mut bufs.h_y_cpu.as_bytes_mut()[..bytes]);
    let t0 = Instant::now();
    match work {
        ColdEvalWork::M1 { eids, wts } => eval_cold_experts_m1(cpu, source, spec, eids, wts, x, y)?,
        ColdEvalWork::Batch { m, cold } => {
            eval_cold_experts_batch(cpu, source, spec, m, cold.groups(), x, y)?;
        }
        ColdEvalWork::Prefill { m, prepared } => prepared.eval(cpu, spec, m, x, y)?,
    }
    let elapsed = t0.elapsed();
    let cpu_dominated = check_hot_done
        .map(Event::is_complete)
        .transpose()?
        .unwrap_or(false);
    bufs.d_dst
        .copy_h2d(bufs.ws_arena, bufs.list, bufs.h_y_cpu, 0, bytes, None, &[])?;
    Ok(ColdEvalStats {
        elapsed,
        cpu_dominated,
    })
}

/// Unpacks a `BatchRoutedPack` buffer into `ColdBatchRoutes`, invoking `on_row` per token.
pub(crate) fn collect_batch_routed_pack<F>(
    residency: &mut ExpertResidencyTracker,
    layer: usize,
    (m, num_e, top_k): (usize, usize, usize),
    pack_bytes: &[u8],
    cold: &mut ColdBatchRoutes,
    mut on_row: F,
) -> Result<u64, EngineError>
where
    F: FnMut(usize, &[i32], &mut ExpertResidencyTracker) -> Result<(), EngineError>,
{
    let ids: &[i32] = cast_slice(&pack_bytes[..BATCH_ROUTED_WTS_OFF]);
    let wts: &[f32] = cast_slice(&pack_bytes[BATCH_ROUTED_WTS_OFF..BATCH_ROUTED_KEFF_OFF]);
    let keff: &[i32] = cast_slice(&pack_bytes[BATCH_ROUTED_KEFF_OFF..SIZEOF_BATCH_ROUTED_PACK]);
    for (t, &k_raw) in keff.iter().enumerate().take(m) {
        let k = (k_raw.max(0) as usize)
            .min(top_k)
            .min(MAX_ROUTED_EXPERTS_CAP);
        let r = t * top_k..t * top_k + k;
        on_row(t, &ids[r.clone()], residency)?;
        cold.push_row(residency, layer, num_e, t, &ids[r.clone()], &wts[r])?;
    }
    Ok(cold.stats().0)
}

/// Device scratch slices owned by standard callers (`paged_causal`, `mla_moe`, `gpt_oss`).
#[derive(Debug, Clone, Copy, Default)]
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

/// Device scratch slices for split-phase host-CSR MoE (`nemochonk`).
#[derive(Debug, Clone, Copy)]
pub(crate) struct SplitMoeScratch {
    pub(crate) d_x: DevSlice,
    pub(crate) d_out: DevSlice,
    pub(crate) d_y_cpu: DevSlice,
    pub(crate) d_router_ids: DevSlice,
    pub(crate) d_router_wts: DevSlice,
    pub(crate) d_hot_ids: DevSlice,
    pub(crate) d_hot_wts: DevSlice,
    pub(crate) d_moe_mid: DevSlice,
    pub(crate) d_moe_pair_out: DevSlice,
    /// `[slots, cnt, tok_ids, pair_ids, wts, tok_cnt, tok_pair_ids]`.
    pub(crate) d_grp: [DevSlice; 7],
}

/// Borrowed GPU arenas, runtime queues, and kernel catalog for [`MoeExecutor`] dispatch calls.
pub(crate) struct MoeGpuCtx<'a> {
    pub(crate) weight_arena: &'a mut DeviceArena,
    pub(crate) ws_arena: &'a mut DeviceArena,
    pub(crate) runtime: &'a mut L0Runtime,
    pub(crate) catalog: &'a KernelCatalog,
}

/// Per-layer operands for [`MoeExecutor::exec_routed`].
#[derive(Clone, Copy)]
pub(crate) struct RoutedStep<'a> {
    pub(crate) moe_idx: usize,
    pub(crate) m: usize,
    pub(crate) hot: &'a HotExpertSlices,
    pub(crate) sc: &'a MoeDeviceScratch,
    pub(crate) d_norm: DevSlice,
    pub(crate) d_res: DevSlice,
    pub(crate) pass: MoePass,
}

impl RoutedStep<'_> {
    const fn grouped_io(&self) -> GroupedMoeIo {
        GroupedMoeIo {
            x: self.d_norm.addr,
            mid: self.sc.d_moe_mid.addr,
            pair_out: self.sc.d_moe_pair_out.addr,
            y: self.d_res.addr,
            residual_add: Some(self.d_res.addr),
        }
    }
}

/// Per-layer operands for [`MoeExecutor::finish_split_routed`].
#[derive(Clone, Copy)]
pub(crate) struct SplitRoutedStep<'a> {
    pub(crate) moe_layer_idx: Option<usize>,
    pub(crate) hot: &'a HotExpertSlices,
    pub(crate) cold_override: Option<&'a OwnedLayerExperts>,
    pub(crate) sc: &'a SplitMoeScratch,
    pub(crate) m: usize,
    pub(crate) want_probe: bool,
}

/// Execution and metadata layout mode for [`MoeExecutor`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MoeExecMode {
    Standard {
        use_dynamic_keff: bool,
        enable_verify_batch: bool,
    },
    SplitPhase {
        max_groups: usize,
        eplb_max_m: usize,
    },
}

/// Static configuration for [`MoeExecutor`].
#[derive(Debug, Clone, Copy)]
pub(crate) struct MoeExecConfig {
    pub(crate) num_moe_layers: usize,
    pub(crate) num_experts: usize,
    pub(crate) hot_cap: usize,
    pub(crate) top_k: usize,
    pub(crate) hidden: usize,
    pub(crate) inter: usize,
    pub(crate) max_chunk_m: usize,
    pub(crate) gu_quant: ExpertQuant,
    pub(crate) dn_quant: ExpertQuant,
    pub(crate) activation: MoeActivation,
    pub(crate) enable_eplb: bool,
    pub(crate) dn_split_k: i32,
    pub(crate) mode: MoeExecMode,
}

impl MoeExecConfig {
    /// Builds a default standard-mode [`MoeExecConfig`] from `cfg` (`SwiGlu`, `dn_split_k = 0`).
    #[must_use]
    pub(crate) fn from_model_cfg(
        cfg: &ModelConfig,
        hot_cap: usize,
        (gu_quant, dn_quant): (ExpertQuant, ExpertQuant),
        max_chunk_m: usize,
        enable_eplb: bool,
    ) -> Self {
        Self {
            num_moe_layers: cfg.num_hidden_layers as usize,
            num_experts: cfg.num_experts as usize,
            hot_cap,
            top_k: cfg.num_experts_per_tok as usize,
            hidden: cfg.hidden_size as usize,
            inter: cfg.moe_intermediate_size as usize,
            max_chunk_m,
            gu_quant,
            dn_quant,
            activation: MoeActivation::SwiGlu {
                gate_cap: cfg.swiglu_gate_cap,
                up_cap: cfg.swiglu_up_cap,
            },
            enable_eplb,
            dn_split_k: 0,
            mode: MoeExecMode::Standard {
                use_dynamic_keff: false,
                enable_verify_batch: false,
            },
        }
    }

    const fn cold_moe_spec(&self) -> ColdMoeSpec {
        ColdMoeSpec {
            gu_quant: self.gu_quant,
            dn_quant: self.dn_quant,
            hidden: self.hidden,
            inter: self.inter,
            activation: self.activation,
        }
    }

    fn expert_lens(&self) -> ExpertByteLens {
        match self.activation {
            MoeActivation::ClampedRelu2 { .. } => ExpertByteLens::compute_non_gated(
                self.gu_quant,
                self.dn_quant,
                self.hidden,
                self.inter,
            ),
            MoeActivation::SwiGlu { .. } | MoeActivation::GptOssSwiGlu { .. } => {
                ExpertByteLens::compute(self.gu_quant, self.dn_quant, self.hidden, self.inter)
            }
        }
    }
}

#[derive(Clone, Copy)]
enum ColdJob<'a> {
    M1(&'a [usize], &'a [f32]),
    Batch(usize, &'a ColdBatchRoutes),
    PrefillCsr(usize),
    PrefillMap(usize, &'a BTreeMap<usize, (Vec<usize>, Vec<f32>)>),
}

fn route_slices<'a>(
    ids: &'a PinnedHostBuffer,
    wts: &'a PinnedHostBuffer,
    n: usize,
) -> (&'a [i32], &'a [f32]) {
    (
        cast_slice(&ids.as_bytes()[..n * 4]),
        cast_slice(&wts.as_bytes()[..n * 4]),
    )
}

fn resolve_cold_source<'a>(
    layers: &'a [OwnedLayerExperts],
    lens: ExpertByteLens,
    layer: Option<usize>,
    override_layer: Option<&'a OwnedLayerExperts>,
) -> Result<HostColdLayerSource<'a>, EngineError> {
    match (override_layer, layer) {
        (Some(c), _) => Ok(c.source(lens)),
        (None, Some(idx)) => layers
            .get(idx)
            .map(|l| l.source(lens))
            .ok_or_else(|| EngineError::Runtime(format!("cold layer {idx} OOB"))),
        (None, None) => Err(EngineError::Runtime(
            "cold eval needs layer or override".into(),
        )),
    }
}

fn dev_addr(opt: Option<&DeviceBuffer>, name: &str) -> Result<u64, EngineError> {
    opt.map(DeviceBuffer::device_addr)
        .ok_or_else(|| EngineError::Runtime(format!("missing {name}")))
}

/// Initializes a default [`ExpertResidencyTracker`] with identity hot-order and host slot table.
pub(crate) fn init_default_residency(
    num_moe_layers: usize,
    num_experts: usize,
    hot_cap: usize,
) -> Result<(ExpertResidencyTracker, Vec<u32>, Vec<i16>), EngineError> {
    let mut residency = ExpertResidencyTracker::new(ExpertResidencyConfig {
        num_layers: num_moe_layers.max(1) as u32,
        num_experts: num_experts as u32,
        hot_capacity: hot_cap as u32,
        ..ExpertResidencyConfig::default()
    })?;
    let init_order: Vec<u32> = (0..num_experts as u32).collect();
    for ml in 0..num_moe_layers {
        residency.init_hot_order(ml as u32, &init_order)?;
    }
    let h_slot_table = populate_slot_table(&residency, num_moe_layers, num_experts)?;
    Ok((residency, init_order, h_slot_table))
}

/// Device metadata addresses for fully GPU-resident MoE dispatch (`hot_cap == num_experts`).
#[derive(Debug, Clone, Copy)]
pub(crate) struct ResidentMoeBufs {
    pub(crate) d_slot_row: u64,
    pub(crate) d_batch_meta: Option<u64>,
    pub(crate) prefill_target: MoeMetaTarget,
    pub(crate) biases: HotExpertBiases,
}

/// Dispatches a GPU-resident routed MoE step (`m == 1`, `2..=8` batch meta, or `m > 8` device
/// prefill meta) on any [`ComputeSink`]. Shared by live [`MoeExecutor::exec_routed`] (when
/// `hot_cap == num_experts`), `GptOssTarget`, and offline [`xedeek_l0::RecordingComputeSink`] tests.
///
/// Returns `Ok(false)` only when `m > 1` exceeds device prefill metadata bounds and requires
/// host CSR fallback.
pub(crate) fn dispatch_resident_moe_step<S: ComputeSink + ?Sized>(
    catalog: &KernelCatalog,
    sink: &mut S,
    cfg: &MoeExecConfig,
    step: &RoutedStep<'_>,
    bufs: ResidentMoeBufs,
) -> Result<bool, EngineError> {
    if step.m == 1 {
        let d = M1MoeDispatch {
            quants: (cfg.gu_quant, cfg.dn_quant),
            activation: cfg.activation,
            weights: step.hot.addrs(),
            biases: bufs.biases,
            x: step.d_norm.addr,
            mid: step.sc.d_moe_mid.addr,
            y: step.d_res.addr,
            active_ids: step.sc.d_router_ids.addr,
            active_wts: step.sc.d_router_wts.addr,
            num_active: cfg.top_k as i32,
            hidden: cfg.hidden as i32,
            inter: cfg.inter as i32,
            residual_add: Some(step.d_res.addr),
            w4_split_k: cfg.dn_split_k,
        };
        dispatch_m1_moe_pair(catalog, sink, &d, None)?;
        return Ok(true);
    }
    let routed = (
        step.sc.d_router_ids.addr,
        step.sc.d_router_wts.addr,
        step.sc.d_router_keff.opt_addr(),
    );
    let meta = if let (true, Some(dm)) = (step.m <= MAX_VERIFY_M, bufs.d_batch_meta) {
        build_batch_hot_meta_dev(
            catalog,
            sink,
            routed,
            bufs.d_slot_row,
            dm,
            (step.m, cfg.top_k),
        )?
    } else if let Some(meta) = try_build_resident_prefill_meta_dev(
        catalog,
        sink,
        routed,
        bufs.d_slot_row,
        bufs.prefill_target,
        (step.m, cfg.num_experts, cfg.top_k),
    )? {
        meta
    } else {
        return Ok(false);
    };
    let d = GroupedMoeDispatch {
        quants: (cfg.gu_quant, cfg.dn_quant),
        activation: cfg.activation,
        weights: step.hot.addrs(),
        biases: bufs.biases,
        meta,
        io: step.grouped_io(),
        m: step.m as i32,
        hidden: cfg.hidden as i32,
        inter: cfg.inter as i32,
    };
    dispatch_grouped_moe_pair(catalog, sink, &d, None)?;
    Ok(true)
}

/// Unified hybrid GPU-hot + CPU-cold Sparse MoE residency & execution engine.
pub(crate) struct MoeExecutor {
    cfg: MoeExecConfig,
    expert_lens: ExpertByteLens,
    residency: ExpertResidencyTracker,
    cold_layers: Vec<OwnedLayerExperts>,
    cpu_engine: CpuMoeEngine,
    planned_swaps: Vec<SwapDecision>,
    pending_promo: Option<SwapDecision>,
    d_slot_table: Option<DeviceBuffer>,
    d_dev_hot_batch_meta: Option<DeviceBuffer>,
    d_prefill_moe_meta: Option<DeviceBuffer>,
    vram_bytes: u64,
    h_x_norm: PinnedHostBuffer,
    h_y_cpu: PinnedHostBuffer,
    h_router_ids: PinnedHostBuffer,
    h_router_wts: PinnedHostBuffer,
    h_router_keff: Option<PinnedHostBuffer>,
    h_meta_stage: PinnedHostBuffer,
    h_promo_stage: PinnedHostBuffer,
    h_slot_table: Vec<i16>,
    _ev_pool: EventPool,
    ev_route: Event,
    ev_hot_moe: Event,
    ev_promo: Event,
    moe_scratch: PrefillMoeScratch,
    verify_routes: VerifyRouteBuffer,
}

impl MoeExecutor {
    pub(crate) fn new(
        ctx: &L0Context,
        list: &mut ImmediateList,
        cfg: MoeExecConfig,
        residency: ExpertResidencyTracker,
        cold_layers: Vec<OwnedLayerExperts>,
        cpu_threads: usize,
        h_slot_table: Vec<i16>,
    ) -> Result<Self, EngineError> {
        let pin = |b: usize| PinnedHostBuffer::alloc_aligned(ctx, b.max(64));
        let (d_st, d_batch, d_pref, meta_b, vl, dyn_keff) = match cfg.mode {
            MoeExecMode::Standard {
                use_dynamic_keff,
                enable_verify_batch,
            } => {
                let st_len = (cfg.num_moe_layers.max(1) * cfg.num_experts * 2).max(64);
                let mut d_st = DeviceBuffer::alloc_aligned(ctx, st_len)?;
                if !h_slot_table.is_empty() {
                    let b: &[u8] = cast_slice(&h_slot_table);
                    let mut stg = pin(b.len())?;
                    stg.write_bytes(b)?;
                    list.copy_h2d(&mut d_st, &stg, b.len(), None, &[])?;
                }
                let db = enable_verify_batch
                    .then(|| DeviceBuffer::alloc_aligned(ctx, DEV_HOT_META_SIZE_BYTES))
                    .transpose()?;
                let dp = DeviceBuffer::alloc_aligned(ctx, SIZEOF_PREFILL_MOE_META)?;
                list.synchronize()?;
                let vl = usize::from(enable_verify_batch) * cfg.num_moe_layers;
                (
                    Some(d_st),
                    db,
                    Some(dp),
                    SIZEOF_PREFILL_MOE_META,
                    vl,
                    use_dynamic_keff,
                )
            }
            MoeExecMode::SplitPhase { max_groups, .. } => {
                let m = cfg.max_chunk_m;
                let mb = ((max_groups * (2 + m * 3) + m * (1 + cfg.top_k)) * 4).max(256);
                (None, None, None, mb, 0, false)
            }
        };
        let vram_bytes = [d_st.as_ref(), d_batch.as_ref(), d_pref.as_ref()]
            .into_iter()
            .flatten()
            .map(|b| b.len() as u64)
            .sum();
        let (ev_pool, expert_lens) = (EventPool::new(ctx, 4)?, cfg.expert_lens());
        let promo_b = (expert_lens.total_bytes() + 12 + cfg.num_experts * 2).max(256);
        let (act_b, route_b) = (
            cfg.max_chunk_m * cfg.hidden * 2,
            cfg.max_chunk_m * cfg.top_k * 4,
        );
        let mut verify_routes = VerifyRouteBuffer::empty();
        verify_routes.ensure_layers(vl);
        Ok(Self {
            cfg,
            expert_lens,
            residency,
            cold_layers,
            cpu_engine: CpuMoeEngine::new(cpu_threads),
            planned_swaps: Vec::new(),
            pending_promo: None,
            d_slot_table: d_st,
            d_dev_hot_batch_meta: d_batch,
            d_prefill_moe_meta: d_pref,
            vram_bytes,
            h_x_norm: pin(act_b)?,
            h_y_cpu: pin(act_b)?,
            h_router_ids: pin(route_b)?,
            h_router_wts: pin(route_b)?,
            h_router_keff: dyn_keff.then(|| pin(cfg.max_chunk_m * 4)).transpose()?,
            h_meta_stage: pin(meta_b)?,
            h_promo_stage: pin(promo_b)?,
            h_slot_table,
            ev_route: ev_pool.create_event()?,
            ev_hot_moe: ev_pool.create_event()?,
            ev_promo: ev_pool.create_event()?,
            _ev_pool: ev_pool,
            moe_scratch: PrefillMoeScratch::new(cfg.num_experts),
            verify_routes,
        })
    }

    /// Returns `(hot_cap, vram_bytes, moe_quant_label)`.
    pub(crate) fn runtime_meta(&self) -> (usize, u64, String) {
        let (g, d) = (self.cfg.gu_quant, self.cfg.dn_quant);
        let label = if g == d {
            g.label().to_owned()
        } else {
            format!("{}+{}", g.label(), d.label())
        };
        (self.cfg.hot_cap, self.vram_bytes, label)
    }

    /// Aggregates `(total_routed, vram_hits, cpu_misses, eplb_promotions)` across all MoE layers.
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

    pub(crate) fn drain_pending_promo(&mut self) -> Result<(), EngineError> {
        self.finish_pending_promotion(None)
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
        if self.cfg.hot_cap == self.cfg.num_experts {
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
            let list = gpu.runtime.compute()?;
            if dispatch_resident_moe_step(gpu.catalog, list, &self.cfg, s, bufs)? {
                return Ok(());
            }
        }
        if s.pass == MoePass::Verify && self.cfg.hot_cap < self.cfg.num_experts {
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

    /// Phase 1 of split-phase MoE (`nemochonk`): enqueues async D2H of router + latent input.
    pub(crate) fn begin_split_route_d2h(
        &mut self,
        ws_arena: &DeviceArena,
        list: &mut ImmediateList,
        sc: &SplitMoeScratch,
        m: usize,
    ) -> Result<(), EngineError> {
        let srcs = (sc.d_x, sc.d_router_ids, sc.d_router_wts, None);
        self.enqueue_route_d2h(ws_arena, list, srcs, m, true)
    }

    /// Phase 2 of split-phase MoE (`nemochonk`): runs cold CPU + hot GPU experts and optional EPLB.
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
        let has_hot_pool =
            s.cold_override.is_none() && s.moe_layer_idx.is_some() && self.cfg.hot_cap > 0;
        if has_hot_pool {
            self.finish_pending_promotion(s.moe_layer_idx)?;
        }
        let (ids, wts) = route_slices(&self.h_router_ids, &self.h_router_wts, m * tk);
        let probe = s.want_probe.then(|| {
            let o = (m - 1) * tk;
            (ids[o..o + tk].to_vec(), wts[o..o + tk].to_vec())
        });
        if has_hot_pool && m <= eplb_max_m {
            if let Some(moe_idx) = s.moe_layer_idx {
                let _ = self
                    .residency
                    .record_decode_round(moe_idx as u32, ids, m, tk);
            }
        }
        let sig_eplb =
            has_hot_pool && m <= eplb_max_m && self.cfg.enable_eplb && self.pending_promo.is_none();
        let (src, has_hot) = if m == 1 {
            self.finish_split_m1(s, gpu, has_hot_pool, sig_eplb)?
        } else {
            self.finish_split_grouped(s, gpu, has_hot_pool, sig_eplb)?
        };
        if sig_eplb {
            if let Some(moe_idx) = s.moe_layer_idx {
                self.plan_and_submit_eplb(moe_idx, s.hot, gpu, 1, has_hot, false)?;
            }
        }
        Ok((src, probe))
    }

    /// Commits `n_valid` verified tokens to TinyLFU residency and schedules async BCS EPLB swaps.
    pub(crate) fn commit_verify_routes(
        &mut self,
        n_valid: usize,
        weight_arena: &mut DeviceArena,
        runtime: &mut L0Runtime,
        hot_for_layer: impl Fn(usize) -> HotExpertSlices,
    ) -> Result<(), EngineError> {
        if self.cfg.hot_cap >= self.cfg.num_experts {
            self.verify_routes.clear_pending();
            return Ok(());
        }
        let swaps = self.verify_routes.commit_and_plan(
            &mut self.residency,
            self.cfg.num_moe_layers,
            self.cfg.top_k,
            n_valid,
            self.cfg.enable_eplb && self.cfg.hot_cap > 0,
        )?;
        self.planned_swaps.clear();
        self.planned_swaps.extend_from_slice(swaps);
        for i in 0..self.planned_swaps.len() {
            let dec = self.planned_swaps[i];
            let hot = hot_for_layer(dec.layer_idx as usize);
            self.submit_promotion(dec, &hot, weight_arena, runtime, false, false)?;
        }
        Ok(())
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

    fn plan_and_submit_eplb(
        &mut self,
        moe_idx: usize,
        hot: &HotExpertSlices,
        gpu: &mut MoeGpuCtx<'_>,
        max_swaps: usize,
        wait_hot: bool,
        emit_barrier: bool,
    ) -> Result<(), EngineError> {
        self.residency
            .plan_rebalance(moe_idx as u32, &mut self.planned_swaps)?;
        for i in 0..self.planned_swaps.len().min(max_swaps) {
            let dec = self.planned_swaps[i];
            let (wh, eb) = (wait_hot && i == 0, emit_barrier && i == 0);
            self.submit_promotion(dec, hot, gpu.weight_arena, gpu.runtime, wh, eb)?;
        }
        Ok(())
    }

    fn enqueue_std_d2h(
        &mut self,
        gpu: &mut MoeGpuCtx<'_>,
        s: &RoutedStep<'_>,
        copy_x: bool,
    ) -> Result<(), EngineError> {
        let sc = s.sc;
        let srcs = (
            s.d_norm,
            sc.d_router_ids,
            sc.d_router_wts,
            Some(sc.d_router_keff),
        );
        let list = gpu.runtime.compute()?;
        self.enqueue_route_d2h(gpu.ws_arena, list, srcs, s.m, copy_x)
    }

    fn exec_routed_m1(
        &mut self,
        s: &RoutedStep<'_>,
        gpu: &mut MoeGpuCtx<'_>,
    ) -> Result<(), EngineError> {
        let (num_e, tk, sc) = (self.cfg.num_experts, self.cfg.top_k, s.sc);
        let io = (
            s.d_norm.addr,
            sc.d_moe_mid.addr,
            s.d_res.addr,
            Some(s.d_res.addr),
        );
        self.enqueue_std_d2h(gpu, s, true)?;
        if self.cfg.hot_cap > 0 {
            let (sr, list) = (self.slot_row_addr(s.moe_idx)?, gpu.runtime.compute()?);
            MoeKernels::new(gpu.catalog).moe_build_hot_pack_dev(
                list,
                sc.d_router_ids.addr,
                sc.d_router_wts.addr,
                Some(sc.d_router_keff.addr),
                sr,
                sc.d_hot_slots.addr,
                sc.d_hot_wts.addr,
                Some(sc.d_hot_cnt.addr),
                tk as i32,
                None,
                &[],
            )?;
            let act = (sc.d_hot_slots.addr, sc.d_hot_wts.addr, tk as i32);
            self.launch_m1_hot(gpu.catalog, list, s.hot, io, act, None)?;
        }
        self.ev_route.wait_bounded_spin_us(ROUTE_SPIN_BUDGET_US)?;
        let ((ids, wts), ke) = (
            route_slices(&self.h_router_ids, &self.h_router_wts, tk),
            self.read_keff(0),
        );
        self.verify_routes.record_pass(
            s.pass,
            &mut self.residency,
            s.moe_idx,
            tk,
            std::iter::once(&ids[..ke]),
        )?;
        let split = partition_m1_routes(
            &self.residency,
            s.moe_idx,
            num_e,
            true,
            &ids[..ke],
            &wts[..ke],
            false,
        )?;
        let (eids, cwts) = split.cold();
        if !eids.is_empty() {
            let job = ColdJob::M1(eids, cwts);
            self.eval_cold(Some(s.moe_idx), None, job, sc.d_y_cpu, Some(s.d_res), gpu)?;
        }
        if s.pass == MoePass::Decode && self.cfg.enable_eplb && self.cfg.hot_cap > 0 {
            self.plan_and_submit_eplb(s.moe_idx, s.hot, gpu, usize::MAX, true, true)?;
        }
        Ok(())
    }

    fn exec_routed_verify_batch(
        &mut self,
        s: &RoutedStep<'_>,
        gpu: &mut MoeGpuCtx<'_>,
    ) -> Result<(), EngineError> {
        let (num_e, tk) = (self.cfg.num_experts, self.cfg.top_k);
        self.enqueue_std_d2h(gpu, s, true)?;
        if self.cfg.hot_cap > 0 {
            self.launch_batch_hot_experts(s, gpu)?;
        }
        self.ev_route.wait_bounded_spin_us(ROUTE_SPIN_BUDGET_US)?;
        let (ids_all, wts_all) = route_slices(&self.h_router_ids, &self.h_router_wts, s.m * tk);
        let (mut cold, mut rows) = (ColdBatchRoutes::new(), [&[][..]; MAX_VERIFY_M]);
        for (t, ids) in rows[..s.m].iter_mut().enumerate() {
            let (ke, row) = (self.read_keff(t), t * tk);
            *ids = &ids_all[row..row + ke];
            cold.push_row(
                &self.residency,
                s.moe_idx,
                num_e,
                t,
                ids,
                &wts_all[row..row + ke],
            )?;
        }
        let it = rows[..s.m].iter().copied();
        self.verify_routes
            .record_pass(s.pass, &mut self.residency, s.moe_idx, tk, it)?;
        if cold.stats().2 > 0 {
            let job = ColdJob::Batch(s.m, &cold);
            self.eval_cold(Some(s.moe_idx), None, job, s.sc.d_y_cpu, Some(s.d_res), gpu)?;
        }
        Ok(())
    }

    fn exec_routed_prefill_chunk(
        &mut self,
        s: &RoutedStep<'_>,
        gpu: &mut MoeGpuCtx<'_>,
    ) -> Result<(), EngineError> {
        let (num_e, tk, is_hybrid) = (
            self.cfg.num_experts,
            self.cfg.top_k,
            self.cfg.hot_cap < self.cfg.num_experts,
        );
        let d_pref_addr = dev_addr(self.d_prefill_moe_meta.as_ref(), "prefill_meta")?;
        let io = s.grouped_io();
        self.enqueue_std_d2h(gpu, s, is_hybrid)?;
        self.ev_route.wait()?;
        let (ids, wts) = route_slices(&self.h_router_ids, &self.h_router_wts, s.m * tk);
        let keff = self
            .h_router_keff
            .as_ref()
            .map(|h| cast_slice(&h.as_bytes()[..s.m * 4]));
        let sr = &self.h_slot_table[s.moe_idx * num_e..(s.moe_idx + 1) * num_e];
        let ng = pack_prefill_hot_and_cold_groups(
            &mut self.residency,
            &mut self.moe_scratch,
            self.h_meta_stage.as_bytes_mut(),
            sr,
            (s.moe_idx, s.m, num_e, tk),
            (self.cfg.hot_cap > 0, is_hybrid),
            (ids, wts, keff),
        )?;
        if ng > 0 {
            let meta = GroupedHotMeta::from_prefill_base(
                d_pref_addr,
                PREFILL_META_MAX_GROUPS,
                PREFILL_CHUNK_M,
                ng,
            );
            let list = gpu.runtime.compute()?;
            let d_pref = self
                .d_prefill_moe_meta
                .as_mut()
                .ok_or_else(|| EngineError::Runtime("missing prefill_meta".into()))?;
            list.copy_h2d(
                d_pref,
                &self.h_meta_stage,
                SIZEOF_PREFILL_MOE_META,
                None,
                &[],
            )?;
            self.launch_grouped_hot(gpu.catalog, list, s.hot, (meta, io, s.m), None)?;
        }
        if !self.moe_scratch.cold_pairs.is_empty() {
            let job = ColdJob::PrefillCsr(s.m);
            self.eval_cold(Some(s.moe_idx), None, job, s.sc.d_y_cpu, Some(s.d_res), gpu)?;
        }
        Ok(())
    }

    fn finish_split_m1(
        &mut self,
        s: &SplitRoutedStep<'_>,
        gpu: &mut MoeGpuCtx<'_>,
        has_hot_pool: bool,
        sig_eplb: bool,
    ) -> Result<(DevSlice, bool), EngineError> {
        let (ids, wts) = route_slices(&self.h_router_ids, &self.h_router_wts, self.cfg.top_k);
        let split = partition_m1_routes(
            &self.residency,
            s.moe_layer_idx.unwrap_or(0),
            self.cfg.num_experts,
            has_hot_pool,
            ids,
            wts,
            false,
        )?;
        let ((hot_slots, hot_wts), (eids, cwts)) = (split.hot(), split.cold());
        let has_cold = !eids.is_empty();
        if has_cold {
            let job = ColdJob::M1(eids, cwts);
            self.eval_cold(
                s.moe_layer_idx,
                s.cold_override,
                job,
                s.sc.d_y_cpu,
                None,
                gpu,
            )?;
        }
        if hot_slots.is_empty() {
            return Ok((s.sc.d_y_cpu, false));
        }
        if sig_eplb {
            self.ev_hot_moe.reset()?;
        }
        let (list, sc) = (gpu.runtime.compute()?, s.sc);
        let (cnt_b, wts_off) = (hot_slots.len() * 4, MAX_ROUTED_EXPERTS_CAP * 4);
        for (dst, off, src) in [
            (sc.d_hot_ids, 0, cast_slice(hot_slots)),
            (sc.d_hot_wts, wts_off, cast_slice(hot_wts)),
        ] {
            self.h_meta_stage.as_bytes_mut()[off..off + cnt_b].copy_from_slice(src);
            dst.copy_h2d(
                gpu.ws_arena,
                list,
                &self.h_meta_stage,
                off,
                cnt_b,
                None,
                &[],
            )?;
        }
        let io = (
            sc.d_x.addr,
            sc.d_moe_mid.addr,
            sc.d_out.addr,
            has_cold.then_some(sc.d_y_cpu.addr),
        );
        let act = (sc.d_hot_ids.addr, sc.d_hot_wts.addr, hot_slots.len() as i32);
        self.launch_m1_hot(
            gpu.catalog,
            list,
            s.hot,
            io,
            act,
            sig_eplb.then_some(&self.ev_hot_moe),
        )?;
        Ok((sc.d_out, true))
    }

    fn finish_split_grouped(
        &mut self,
        s: &SplitRoutedStep<'_>,
        gpu: &mut MoeGpuCtx<'_>,
        has_hot_pool: bool,
        sig_eplb: bool,
    ) -> Result<(DevSlice, bool), EngineError> {
        let (m, tk, sc) = (s.m, self.cfg.top_k, s.sc);
        let (ids, wts) = route_slices(&self.h_router_ids, &self.h_router_wts, m * tk);
        let grouped = GroupedMoeRoutes::partition(
            &self.residency,
            s.moe_layer_idx.unwrap_or(0),
            has_hot_pool,
            m,
            tk,
            ids,
            wts,
        );
        let has_cold = !grouped.cold_by_eid.is_empty();
        if has_cold {
            let job = ColdJob::PrefillMap(m, &grouped.cold_by_eid);
            self.eval_cold(s.moe_layer_idx, s.cold_override, job, sc.d_y_cpu, None, gpu)?;
        }
        let Some(ref csr) = grouped.hot_csr else {
            return Ok((sc.d_y_cpu, false));
        };
        if sig_eplb {
            self.ev_hot_moe.reset()?;
        }
        let list = gpu.runtime.compute()?;
        self.upload_split_csr_meta(csr, &sc.d_grp, gpu.ws_arena, list)?;
        let g = &sc.d_grp;
        let meta = GroupedHotMeta {
            slots: g[0].addr,
            cnt: g[1].addr,
            tids: g[2].addr,
            pids: g[3].addr,
            wts: g[4].addr,
            hcnt: g[5].addr,
            hpids: g[6].addr,
            num_groups: csr.slots.len() as i32,
            group_stride: m as i32,
            tok_pair_stride: tk as i32,
        };
        let io = GroupedMoeIo {
            x: sc.d_x.addr,
            mid: sc.d_moe_mid.addr,
            pair_out: sc.d_moe_pair_out.addr,
            y: sc.d_out.addr,
            residual_add: has_cold.then_some(sc.d_y_cpu.addr),
        };
        let sig = sig_eplb.then_some(&self.ev_hot_moe);
        self.launch_grouped_hot(gpu.catalog, list, s.hot, (meta, io, m), sig)?;
        Ok((sc.d_out, true))
    }

    fn eval_cold<'a>(
        &mut self,
        layer: Option<usize>,
        override_layer: Option<&'a OwnedLayerExperts>,
        job: ColdJob<'a>,
        d_y_cpu: DevSlice,
        accum_res: Option<DevSlice>,
        gpu: &mut MoeGpuCtx<'_>,
    ) -> Result<(), EngineError> {
        let source =
            resolve_cold_source(&self.cold_layers, self.expert_lens, layer, override_layer)?;
        let (spec, sc, num_e) = (
            self.cfg.cold_moe_spec(),
            &self.moe_scratch,
            self.cfg.num_experts,
        );
        let (m, work) = match job {
            ColdJob::M1(eids, wts) => (1, ColdEvalWork::M1 { eids, wts }),
            ColdJob::Batch(m, cold) => (m, ColdEvalWork::Batch { m, cold }),
            ColdJob::PrefillCsr(m) | ColdJob::PrefillMap(m, _) => {
                let prepared = match job {
                    ColdJob::PrefillCsr(_) => {
                        PreparedColdPrefill::build(&source, spec, sc.cold_csr_groups(num_e, false))?
                    }
                    ColdJob::PrefillMap(_, map) => PreparedColdPrefill::build(
                        &source,
                        spec,
                        map.iter()
                            .map(|(&e, (t, w))| (e, t.as_slice(), w.as_slice())),
                    )?,
                    _ => unreachable!(),
                };
                let Some(prepared) = prepared else {
                    return Ok(());
                };
                (m, ColdEvalWork::Prefill { m, prepared })
            }
        };
        let list = gpu.runtime.compute()?;
        let mut bufs = ColdUploadBufs {
            h_x_norm: &self.h_x_norm,
            h_y_cpu: &mut self.h_y_cpu,
            ws_arena: gpu.ws_arena,
            list,
            d_dst: d_y_cpu,
        };
        eval_and_upload_cold_dev(&self.cpu_engine, &source, spec, work, None, &mut bufs)?;
        if let Some(d_res) = accum_res {
            let h = self.cfg.hidden as i32;
            let elems = m * self.cfg.hidden;
            let mut scope = gpu.ws_arena.disjoint_scope();
            let acc = d_res.borrow_mut::<u16>(&mut scope, elems)?;
            let addend = d_y_cpu.borrow_ref::<u16>(&mut scope, elems)?;
            MiscKernels::new(gpu.catalog).residual_add_f16_inplace(
                list,
                acc,
                addend,
                m as i32,
                h,
                None,
                &[],
            )?;
        }
        Ok(())
    }

    fn upload_split_csr_meta(
        &mut self,
        csr: &GroupedHotCsr,
        d_grp: &[DevSlice; 7],
        ws_arena: &mut DeviceArena,
        list: &mut ImmediateList,
    ) -> Result<(), EngineError> {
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
        for (dst, src) in d_grp.iter().zip(srcs) {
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
            off += src.len();
        }
        Ok(())
    }

    fn read_keff(&self, token_idx: usize) -> usize {
        self.h_router_keff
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
        d_ids.copy_d2h(
            ws_arena,
            list,
            &mut self.h_router_ids,
            0,
            route_b,
            None,
            &[],
        )?;
        let kp = d_keff.zip(self.h_router_keff.as_mut());
        let ws = (!copy_x && kp.is_none()).then_some(&self.ev_route);
        d_wts.copy_d2h(ws_arena, list, &mut self.h_router_wts, 0, route_b, ws, &[])?;
        if copy_x {
            let xs = kp.is_none().then_some(&self.ev_route);
            let nb = m * self.cfg.hidden * 2;
            d_x.copy_d2h(ws_arena, list, &mut self.h_x_norm, 0, nb, xs, &[])?;
        }
        if let Some((dk, hk)) = kp {
            dk.copy_d2h(ws_arena, list, hk, 0, m * 4, Some(&self.ev_route), &[])?;
        }
        Ok(())
    }

    fn submit_promotion(
        &mut self,
        dec: SwapDecision,
        hot: &HotExpertSlices,
        weight_arena: &mut DeviceArena,
        runtime: &mut L0Runtime,
        wait_hot_moe: bool,
        emit_barrier: bool,
    ) -> Result<(), EngineError> {
        self.finish_pending_promotion(None)?;
        let (moe_idx, eid) = (dec.layer_idx as usize, dec.promote_expert as usize);
        let payload =
            resolve_cold_source(&self.cold_layers, self.expert_lens, Some(moe_idx), None)?
                .swap_payload(
                    eid,
                    self.cfg.gu_quant == ExpertQuant::Nvfp4G16,
                    self.cfg.dn_quant == ExpertQuant::Nvfp4G16,
                )?;
        if emit_barrier {
            self.ev_hot_moe.reset()?;
            runtime.compute()?.barrier(Some(&self.ev_hot_moe), &[])?;
        }
        let wait_ev = [&self.ev_hot_moe];
        let st = self
            .d_slot_table
            .as_mut()
            .map(|d| (self.h_slot_table.as_mut_slice(), d));
        let mut bufs = ExpertSwapBuffers {
            weight_arena,
            list: runtime.copy()?,
            h_promo_stage: &mut self.h_promo_stage,
            slot_table: st,
            ev_promo: &self.ev_promo,
        };
        let wait = if wait_hot_moe { &wait_ev[..] } else { &[] };
        submit_expert_swap(
            &mut self.residency,
            &dec,
            hot,
            payload,
            &mut bufs,
            wait,
            ExpertSwapCommit::Deferred,
        )?;
        self.pending_promo = Some(dec);
        Ok(())
    }

    fn launch_m1_hot(
        &self,
        cat: &KernelCatalog,
        list: &mut ImmediateList,
        hot: &HotExpertSlices,
        (x, mid, y, residual_add): (u64, u64, u64, Option<u64>),
        (active_ids, active_wts, num_active): (u64, u64, i32),
        signal: Option<&Event>,
    ) -> Result<(), EngineError> {
        let d = M1MoeDispatch {
            quants: (self.cfg.gu_quant, self.cfg.dn_quant),
            activation: self.cfg.activation,
            weights: hot.addrs(),
            x,
            mid,
            y,
            active_ids,
            active_wts,
            num_active,
            hidden: self.cfg.hidden as i32,
            inter: self.cfg.inter as i32,
            residual_add,
            w4_split_k: self.cfg.dn_split_k,
            ..Default::default()
        };
        Ok(dispatch_m1_moe_pair(cat, list, &d, signal)?)
    }

    fn launch_batch_hot_experts(
        &self,
        s: &RoutedStep<'_>,
        gpu: &mut MoeGpuCtx<'_>,
    ) -> Result<(), EngineError> {
        let dm = dev_addr(self.d_dev_hot_batch_meta.as_ref(), "batch_meta")?;
        let (sr, list) = (self.slot_row_addr(s.moe_idx)?, gpu.runtime.compute()?);
        let routed = (
            s.sc.d_router_ids.addr,
            s.sc.d_router_wts.addr,
            Some(s.sc.d_router_keff.addr),
        );
        let meta =
            build_batch_hot_meta_dev(gpu.catalog, list, routed, sr, dm, (s.m, self.cfg.top_k))?;
        self.launch_grouped_hot(gpu.catalog, list, s.hot, (meta, s.grouped_io(), s.m), None)
    }

    fn launch_grouped_hot(
        &self,
        cat: &KernelCatalog,
        list: &mut ImmediateList,
        hot: &HotExpertSlices,
        (meta, io, m): (GroupedHotMeta, GroupedMoeIo, usize),
        signal: Option<&Event>,
    ) -> Result<(), EngineError> {
        let d = GroupedMoeDispatch {
            quants: (self.cfg.gu_quant, self.cfg.dn_quant),
            activation: self.cfg.activation,
            weights: hot.addrs(),
            meta,
            io,
            m: m as i32,
            hidden: self.cfg.hidden as i32,
            inter: self.cfg.inter as i32,
            ..Default::default()
        };
        Ok(dispatch_grouped_moe_pair(cat, list, &d, signal)?)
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
        let (mut tr, mut buf) = (tracker()?, VerifyRouteBuffer::empty());
        buf.record_pass(MoePass::Prefill, &mut tr, 0, 2, std::iter::once(&[2][..]))?;
        let st = tr.stats(0)?;
        assert_eq!(
            (st.prefill_routed, st.decode_routed, tr.freq(0, 2)?),
            (1, 0, 0)
        );
        Ok(())
    }

    #[test]
    fn batch_decode_deduplicates_frequency_across_slots() -> Result<(), PolicyError> {
        let (mut tr, mut buf) = (tracker()?, VerifyRouteBuffer::empty());
        let rows = [&[2, 3][..], &[2][..]].into_iter();
        buf.record_pass(MoePass::Decode, &mut tr, 0, 2, rows)?;
        let st = tr.stats(0)?;
        assert_eq!(
            (
                st.prefill_routed,
                st.decode_routed,
                tr.freq(0, 2)?,
                tr.freq(0, 3)?
            ),
            (0, 3, 1, 1)
        );
        Ok(())
    }

    #[test]
    fn verify_route_buffer_defers_and_commits_n_valid_rows() -> Result<(), EngineError> {
        let (mut tr, mut buf) = (tracker()?, VerifyRouteBuffer::empty());
        buf.ensure_layers(1);
        buf.mark_pending();
        let rows = [&[2, 3][..], &[1][..]].into_iter();
        buf.record_pass(MoePass::Verify, &mut tr, 0, 2, rows)?;
        assert_eq!(tr.stats(0)?.total_routed, 0);
        assert_eq!(&buf.routes[0].ids[..buf.routes[0].k_eff as usize], &[2, 3]);
        assert_eq!(&buf.routes[1].ids[..buf.routes[1].k_eff as usize], &[1]);
        assert_eq!(buf.commit_and_plan(&mut tr, 1, 2, 1, false)?.len(), 0);
        assert_eq!(
            (tr.stats(0)?.decode_routed, tr.freq(0, 2)?, tr.freq(0, 1)?),
            (2, 1, 0)
        );
        assert_eq!(buf.commit_and_plan(&mut tr, 1, 2, 2, false)?.len(), 0);
        assert_eq!(tr.stats(0)?.decode_routed, 2);
        Ok(())
    }
}
