//! Unified compiled static fused-opcode engine (`ModelPlan -> CompiledProgram -> CompiledEngine`).

pub(crate) mod attnres;
pub(crate) mod exec;
mod loader;
pub mod program;

use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

use xedeek_core::arch::{AttnWindow, LayerPlan, ResidualSpec, ScheduleSpec, TokenMixerSpec};
use xedeek_core::quant::kv_q4::KvQuantMode;
use xedeek_core::ModelConfig;
use xedeek_l0::{
    CommandListGraph, CommandQueue, ComputeSink, DeviceArena, DeviceBuffer, ImmediateList,
    KernelCatalog, L0Context, L0Runtime, PinnedHostBuffer, INKLING_ATTNRES_MAX_BLOCKS,
    INKLING_CROSS_PASS_RANK, INKLING_SCONV_RING_SLOTS,
};
use xedeek_runtime::telemetry::ModelRuntimeInfo;

use crate::arena_upload::define_arena_workspace;
use crate::causal_target::{CausalTarget, DevSlice, ExpertQuant, PrefixRestore};
use crate::kv::dc_box::working_set::step_freeze_depth;
use crate::kv::dc_box::{
    compact_sparse_page_table, select_pages_dual_channel, ColdBlockKey, ColdBlockRequest,
    DcBoxColdArchive, DcBoxConfig, DcBoxIndex, DcBoxPageGeometry, PreIoReadPlan,
};
use crate::kv::nvme_cache::{
    l1_lcp_prefix_len, NvmeStateCache, DEFAULT_NVME_CACHE_DISK_GB, DEFAULT_NVME_CACHE_TTL_HOURS,
};
use crate::kv::KV_PAGE_TOKENS;
use crate::linear_dispatch::LinearWeight;
use crate::lm_head::LmHeadDevice;
use crate::models::causal::{rmsnorm_f16_typed, run_prefill_chunks};
use crate::moe::{
    moe_meta_bytes, resident_prefill_max_groups, HotExpertSlices, MoeDeviceScratch, MoeExecutor,
    DEV_HOT_META_SIZE_BYTES,
};
use crate::prefix_cache::inkling_l1::{
    LoopedAttnResFingerprint, LoopedL1PrefixIndex, LoopedL1RestorePlan,
};
use crate::prefix_cache::RewindKeepConfig;
use crate::state::{SnapshotMask, StateArena};
use crate::telemetry::op_profiler::{OpClass, NUM_OP_CLASSES};
use crate::EngineError;

pub use exec::ReplayPath;
pub use program::{
    expand_plan_visits, expand_plan_visits_with_pass, lower_model_plan, peephole_fuse,
    AttnResNormKind, CompiledMoeAct, CompiledProgram, FusedOp, FusionStats, LowerConfig, WsSlot,
};

pub(crate) const COMPILED_PREFILL_CHUNK_M: usize = 256;
pub(crate) const COMPILED_HEAD_DIM_GQA64: usize = 64;
pub(crate) const GPT_OSS_SWIGLU_ALPHA: f32 = 1.702;
pub(crate) const INKLING_UNPADDED_VOCAB: usize = 200_058;
pub(crate) const INKLING_MAX_MOE_GROUPS: usize = 384;
pub(crate) const ATTNRES_IO_OUT_OFF: usize = COMPILED_PREFILL_CHUNK_M * 4;
pub(crate) const ATTNRES_IO_KEFF_OFF: usize = (COMPILED_PREFILL_CHUNK_M + 1) * 4;
const L1_STAGE_BYTES: usize = 4 * 1024 * 1024;

/// Loader and runtime options for [`CompiledEngine`] / [`crate::CompiledRunner`].
#[derive(Debug, Clone)]
pub struct CompiledLoadOptions {
    /// Directory containing `xedeek_acm_g10.zebin_pack` (or `.cpp.o` kernel bundles).
    pub kernels_dir: PathBuf,
    /// Maximum sequence length in tokens (clamped to `config.max_position_embeddings`).
    pub max_ctx: usize,
    /// Maximum prompt tokens processed per prefill chunk (`1..=256`).
    pub prefill_chunk_m: usize,
    /// Maximum concurrent continuous-batching slots (`1..=8`).
    pub max_batch_size: usize,
    /// KV cache quantization format (`Q8_0`, `Q4_0`, or `K8V4`).
    pub kv_quant: KvQuantMode,
    /// Optional L2 NVMe `DirectBlockIo` prefix cache directory.
    pub kv_cache_dir: Option<PathBuf>,
    /// L2 NVMe prefix cache disk quota in GiB.
    pub kv_cache_disk_gb: f64,
    /// L2 NVMe prefix cache TTL in hours.
    pub kv_cache_ttl_hours: f64,
    /// Optional directory for `XDHOT02` persistent expert hotness rankings.
    pub hot_order_cache_dir: Option<PathBuf>,
    /// CPU MoE thread count (`0` = auto).
    pub cpu_threads: usize,
    /// Optional `rewind_keep` in-place L1 prefix rewind thresholds.
    pub rewind_keep: RewindKeepConfig,
    /// Optional opt-in `DC-Box` sparse decoding configuration (`None` = exact).
    pub dc_box: Option<DcBoxConfig>,
    /// Zero-Host-USM direct-to-NVMe cold KV spilling mode (`requires kv_cache_dir`).
    pub zero_host_kv: bool,
    /// Dynamic MoE top-p threshold (`1.0` = fixed top-k, `< 1.0` = dynamic pruning).
    pub moe_top_p: f32,
    /// Minimum experts retained when `moe_top_p < 1.0`.
    pub moe_min_k: usize,
}

impl Default for CompiledLoadOptions {
    fn default() -> Self {
        args!(Self; kernels_dir: xedeek_l0::resolve_kernels_path(), max_ctx: 16_384, prefill_chunk_m: COMPILED_PREFILL_CHUNK_M,
            max_batch_size: 1, kv_quant: KvQuantMode::Q8_0, kv_cache_dir: None, kv_cache_disk_gb: DEFAULT_NVME_CACHE_DISK_GB,
            kv_cache_ttl_hours: DEFAULT_NVME_CACHE_TTL_HOURS, hot_order_cache_dir: None, cpu_threads: 0,
            rewind_keep: RewindKeepConfig::default(), dc_box: None, zero_host_kv: false, moe_top_p: 1.0, moe_min_k: 8)
    }
}

/// Orthogonal attention span for a compiled GQA layer (`Full` causal vs `Sliding` ring window).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CompiledAttnWindow {
    Full,
    Sliding { window: i32, ring_cap: i32 },
}

pub(crate) fn compiled_layer_window(
    layer: &LayerPlan,
    swa_ring_cap: i32,
) -> Result<CompiledAttnWindow, EngineError> {
    match layer.token_mixer {
        TokenMixerSpec::Gqa {
            window: AttnWindow::Sliding(w),
            ..
        } => Ok(CompiledAttnWindow::Sliding {
            window: w as i32,
            ring_cap: swa_ring_cap,
        }),
        TokenMixerSpec::Gqa {
            window: AttnWindow::Full,
            ..
        } => Ok(CompiledAttnWindow::Full),
        ref o => Err(EngineError::Runtime(format!(
            "layer {} requires GQA ({o:?})",
            layer.layer_idx
        ))),
    }
}

/// Concise POD struct builder (`Default` + field overrides; zero runtime overhead).
macro_rules! pod {
    ($ty:ty; $($f:ident = $v:expr),* $(,)?) => {{
        let mut s = <$ty>::default();
        $(s.$f = $v;)*
        s
    }};
}
/// Concise exhaustive struct literal builder (zero runtime overhead).
macro_rules! args {
    ($($ty:ident)::+; $($f:ident : $v:expr),* $(,)?) => { $($ty)::+ { $($f: $v),* } };
}
pub(crate) use {args, pod};

/// Four [`StateArena`] descriptor indices (KV `[k_p, k_s, v_p, v_s]` or `SConv4` rings `[attn, mlp, k, v]`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct CompiledQuadIds(pub(crate) [usize; 4]);

impl CompiledQuadIds {
    pub(crate) fn resolve(
        self,
        arena: &StateArena,
        slot: usize,
    ) -> Result<[DevSlice; 4], EngineError> {
        let mut out = [DevSlice::null(); 4];
        for (dst, idx) in out.iter_mut().zip(self.0) {
            *dst = arena.slice(idx, slot).ok_or_else(|| {
                EngineError::Runtime(format!("missing StateArena idx={idx} slot={slot}"))
            })?;
        }
        Ok(out)
    }
}

define_arena_workspace! {
    /// Named GPU scratch slices for [`CompiledEngine`] (`AttnRes` tail fields are `0 B` for standard plans).
    pub(crate) struct CompiledWsSlices {
        spec: CompiledWsSpec,
        plan: CompiledWsPlan,
        fields: {
            d_residual, d_norm, d_norm_pad, d_norm_pad_m1,
            d_qkv, d_q_rot, d_attn_out, d_mlp_out,
            d_router_ids, d_router_wts, d_moe_mid, d_pair_out, d_moe_meta,
            d_tokens, d_h_pool, d_kv_proj, d_ctrl, d_router_logits, d_logits, d_logits_f16, d_misc
        }
    }
}

pub(crate) const MISC_KEFF: usize = 4;
pub(crate) const MISC_ARGMAX_V: usize = 64;
pub(crate) const MISC_ARGMAX_I: usize = 320;
pub(crate) const MISC_BATCH_META: usize = 576;

#[inline]
pub(crate) const fn ws_slot(ws: &CompiledWsSlices, s: WsSlot) -> DevSlice {
    match s {
        WsSlot::Residual => ws.d_residual,
        WsSlot::Norm => ws.d_norm,
        WsSlot::NormPad => ws.d_norm_pad,
        WsSlot::NormPadM1 => ws.d_norm_pad_m1,
        WsSlot::Qkv => ws.d_qkv,
        WsSlot::QRot => ws.d_q_rot,
        WsSlot::AttnOut => ws.d_attn_out,
        WsSlot::MlpOut => ws.d_mlp_out,
    }
}

pub(crate) fn compiled_moe_scratch(ws: &CompiledWsSlices) -> MoeDeviceScratch {
    pod!(MoeDeviceScratch; d_moe_mid = ws.d_moe_mid, d_moe_pair_out = ws.d_pair_out, d_router_ids = ws.d_router_ids, d_router_wts = ws.d_router_wts)
}

pub(crate) fn compiled_max_groups(cfg: &ModelConfig, prefill_chunk_m: usize) -> usize {
    resident_prefill_max_groups(
        prefill_chunk_m,
        cfg.moe.num_experts_per_tok as usize,
        cfg.moe.num_experts as usize,
    )
    .max(1)
}

pub(crate) fn compiled_ws_spec_full(
    cfg: &ModelConfig,
    pad_k: usize,
    max_m: usize,
    qkv_rows: usize,
    is_ar: bool,
) -> CompiledWsSpec {
    let h = cfg.hidden_size as usize;
    let inter = cfg.moe.moe_intermediate_size.max(cfg.intermediate_size) as usize;
    let (q_dim, kv) = (cfg.q_dim() as usize, cfg.kv_dim() as usize);
    let (pairs, pad_b, mh2, ar) = (
        max_m * cfg.moe.num_experts_per_tok.max(1) as usize,
        pad_k * 2,
        max_m * h * 2,
        usize::from(is_ar),
    );
    args!(CompiledWsSpec;
        d_residual: mh2, d_norm: mh2, d_norm_pad: max_m * pad_b, d_norm_pad_m1: pad_b,
        d_qkv: max_m * qkv_rows * 2, d_q_rot: usize::from(pad_k > 0) * max_m * q_dim * 2,
        d_attn_out: max_m * q_dim * 2, d_mlp_out: mh2, d_router_ids: pairs * 4, d_router_wts: pairs * 4,
        d_moe_mid: pairs * inter * 2, d_pair_out: pairs * h * 2, d_moe_meta: moe_meta_bytes(compiled_max_groups(cfg, max_m), max_m),
        d_tokens: ar * max_m * 4, d_h_pool: ar * (7 + INKLING_ATTNRES_MAX_BLOCKS) * mh2,
        d_kv_proj: ar * 2 * max_m * kv * 2, d_ctrl: ar * (9 * mh2 + max_m * 3 * (INKLING_CROSS_PASS_RANK as usize) * 4),
        d_router_logits: ar * max_m * (cfg.moe.num_experts as usize) * 4,
        d_logits: ar * (cfg.active_lm_head_vocab as usize) * 4, d_logits_f16: ar * (cfg.active_lm_head_vocab as usize) * 2,
        d_misc: ar * (MISC_BATCH_META + DEV_HOT_META_SIZE_BYTES))
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct CompiledStaticAddrs {
    pub(crate) rope_cos: u64,
    pub(crate) rope_sin: u64,
    pub(crate) page_table: u64,
    pub(crate) slot_table: u64,
}

#[derive(Debug, Clone, Copy)]
pub(crate) enum ExecBatch<'a> {
    Single {
        slot: usize,
        m: usize,
        pos_start: usize,
    },
    Multi {
        slots: &'a [usize],
        positions: &'a [usize],
    },
}

impl ExecBatch<'_> {
    #[inline]
    pub(crate) const fn m(self) -> usize {
        match self {
            Self::Single { m, .. } => m,
            Self::Multi { slots, .. } => slots.len(),
        }
    }
    #[inline]
    pub(crate) const fn iters_per_m(self) -> (usize, i32) {
        match self {
            Self::Single { m, .. } => (1, m as i32),
            Self::Multi { slots, .. } => (slots.len(), 1),
        }
    }
    #[inline]
    pub(crate) const fn slot_pos_at(self, i: usize) -> (usize, usize) {
        match self {
            Self::Single {
                slot, pos_start, ..
            } => (slot, pos_start + i),
            Self::Multi { slots, positions } => (slots[i], positions[i]),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CompiledLmMode {
    Skip,
    LastOnly { write_logits_f32: bool },
    AllRows,
}

#[derive(Clone, Copy)]
pub(crate) struct AttnResExecCtx<'a> {
    pub(crate) globals: AttnResGlobals,
    pub(crate) layers: &'a [AttnResLayerWeights],
    pub(crate) ring_planes: &'a [CompiledQuadIds],
    pub(crate) visit_kv_slots: &'a [usize],
    pub(crate) moe_top_p: f32,
    pub(crate) moe_min_k: usize,
}

#[derive(Clone, Copy)]
pub(crate) enum SparseOverrideSource<'a> {
    None,
    DcBox(&'a CompiledDcBoxState),
    #[cfg(test)]
    Slice(&'a [Option<CompiledSparseOverride>], usize),
}

impl SparseOverrideSource<'_> {
    pub(crate) fn get(self, visit: usize, slot: usize) -> Option<CompiledSparseOverride> {
        match self {
            Self::None => None,
            Self::DcBox(dc) => dc.sparse_override(visit, slot),
            #[cfg(test)]
            Self::Slice(s, max_slots) => s.get(visit * max_slots + slot).copied().flatten(),
        }
    }
}

/// Plain data context passed to static `FusedOp` dispatchers (zero `impl` methods, zero cycle).
pub(crate) struct CompiledDispatchCtx<'a> {
    pub(crate) catalog: &'a KernelCatalog,
    pub(crate) cfg: &'a ModelConfig,
    pub(crate) weight_arena: &'a DeviceArena,
    pub(crate) state_arena: &'a StateArena,
    pub(crate) ws_arena: &'a mut DeviceArena,
    pub(crate) norm_weights: &'a [DevSlice],
    pub(crate) layers: &'a [CompiledLayerWeights],
    pub(crate) kv_planes: &'a [CompiledQuadIds],
    pub(crate) ws: &'a CompiledWsSlices,
    pub(crate) addrs: CompiledStaticAddrs,
    pub(crate) sparse_overrides: SparseOverrideSource<'a>,
    pub(crate) pad_k: usize,
    pub(crate) prefill_chunk_m: usize,
    pub(crate) batch: ExecBatch<'a>,
    pub(crate) lm_mode: CompiledLmMode,
    pub(crate) attn_res: Option<AttnResExecCtx<'a>>,
}

pub(crate) fn ctx_rmsnorm<S: ComputeSink + ?Sized>(
    ctx: &mut CompiledDispatchCtx<'_>,
    sink: &mut S,
    src: DevSlice,
    w: DevSlice,
    dst: DevSlice,
    m: i32,
) -> Result<(), EngineError> {
    rmsnorm_f16_typed(
        ctx.catalog,
        sink,
        ctx.ws_arena,
        ctx.weight_arena,
        src,
        w,
        dst,
        m,
        ctx.cfg.hidden_size as i32,
        ctx.cfg.rms_norm_eps,
    )
}

pub(crate) fn ctx_linear<S: ComputeSink + ?Sized>(
    ctx: &mut CompiledDispatchCtx<'_>,
    sink: &mut S,
    w: &LinearWeight,
    io: (DevSlice, DevSlice),
) -> Result<(), EngineError> {
    Ok(w.linear_f16(
        ctx.catalog,
        sink,
        ctx.weight_arena,
        ctx.ws_arena,
        io,
        ctx.batch.m() as i32,
    )?)
}

/// `[embed_norm, output_query, cross_pass_q, cross_pass_kv_q, final_norm]` + LM head.
#[derive(Debug, Clone, Copy)]
pub(crate) struct AttnResGlobals {
    pub(crate) w: [DevSlice; 5],
    pub(crate) lm_head: LinearWeight,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct AttnResLayerWeights {
    pub(crate) in_norms: [DevSlice; 3],
    pub(crate) sconv: [DevSlice; 6],
    pub(crate) wk: LinearWeight,
    pub(crate) wv: LinearWeight,
    pub(crate) rel: [DevSlice; 3],
    pub(crate) rel_dims: [i32; 2],
    pub(crate) norms_q: [DevSlice; 3],
    pub(crate) ctrl: [DevSlice; 3],
}

pub(crate) type LoopedL1Slot = (LoopedL1PrefixIndex, HashMap<u64, Vec<u8>>);

pub(crate) struct AttnResRuntime {
    pub(crate) schedule: ScheduleSpec,
    pub(crate) block_size: usize,
    pub(crate) globals: AttnResGlobals,
    pub(crate) layers: Vec<AttnResLayerWeights>,
    pub(crate) ring_planes: Vec<CompiledQuadIds>,
    pub(crate) visit_kv_slots: Vec<usize>,
    pub(crate) h_embed_tokens: PinnedHostBuffer,
    pub(crate) h_logits_f32: PinnedHostBuffer,
    pub(crate) h_l1_stage: Option<PinnedHostBuffer>,
    pub(crate) moe_top_p: f32,
    pub(crate) moe_min_k: usize,
    pub(crate) moe_k_eff_calls: u64,
    pub(crate) l1_slots: Vec<LoopedL1Slot>,
}

impl AttnResRuntime {
    pub(crate) fn exec_ctx(&self) -> AttnResExecCtx<'_> {
        args!(AttnResExecCtx; globals: self.globals, layers: &self.layers, ring_planes: &self.ring_planes,
            visit_kv_slots: &self.visit_kv_slots, moe_top_p: self.moe_top_p, moe_min_k: self.moe_min_k)
    }

    pub(crate) fn fingerprint(
        &self,
        name: &str,
        cfg: &ModelConfig,
        max_ctx: usize,
    ) -> LoopedAttnResFingerprint {
        let res = ResidualSpec::AttnRes {
            block_size: self.block_size as u32,
        };
        let dims = (max_ctx, self.ring_planes.len(), INKLING_SCONV_RING_SLOTS);
        LoopedAttnResFingerprint::new(
            name,
            self.schedule,
            res,
            cfg,
            dims,
            (self.moe_top_p, self.moe_min_k),
        )
    }
}

fn evict_snaps(snaps: &mut HashMap<u64, Vec<u8>>, ids: Vec<u64>) {
    for id in ids {
        snaps.remove(&id);
    }
}

/// Per-physical-layer weights indexed by static [`FusedOp`] handles.
#[derive(Debug, Clone, Copy)]
pub(crate) struct CompiledLayerWeights {
    pub(crate) qkv: LinearWeight,
    pub(crate) qkv_bias: DevSlice,
    pub(crate) o_proj: LinearWeight,
    pub(crate) o_bias: DevSlice,
    pub(crate) sinks: DevSlice,
    pub(crate) router_w: DevSlice,
    pub(crate) router_bias: DevSlice,
    pub(crate) experts_quant: ExpertQuant,
    pub(crate) experts: HotExpertSlices,
    pub(crate) experts_gu_bias: DevSlice,
    pub(crate) experts_dn_bias: DevSlice,
    pub(crate) dense_mlp: Option<(LinearWeight, LinearWeight)>,
    pub(crate) window: CompiledAttnWindow,
}

impl CompiledLayerWeights {
    pub(crate) fn base(
        qkv: LinearWeight,
        o_proj: LinearWeight,
        router: (DevSlice, DevSlice),
        experts: &(ExpertQuant, HotExpertSlices),
        window: CompiledAttnWindow,
    ) -> Self {
        let z = DevSlice::null();
        args!(Self; qkv: qkv, qkv_bias: z, o_proj: o_proj, o_bias: z, sinks: z, router_w: router.0, router_bias: router.1,
            experts_quant: experts.0, experts: experts.1, experts_gu_bias: z, experts_dn_bias: z, dense_mlp: None, window: window)
    }
}

/// Active per-`(visit, slot)` compacted sparse page-table override prepared by `DC-Box`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct CompiledSparseOverride {
    pub(crate) page_table_addr: u64,
    pub(crate) sparse_pos: i32,
}

/// Opt-in `DC-Box` sparse decode state for [`CompiledEngine`].
pub struct CompiledDcBoxState {
    cfg: DcBoxConfig,
    index: DcBoxIndex,
    cold_archive: Option<DcBoxColdArchive>,
    num_visits: usize,
    max_slots: usize,
    sparse_pts: Vec<(DeviceBuffer, PinnedHostBuffer)>,
    active: Vec<Option<CompiledSparseOverride>>,
    frozen_selected: Vec<Vec<usize>>,
    vram_resident: Vec<Vec<bool>>,
    freeze_depth: u32,
}

impl CompiledDcBoxState {
    pub(crate) fn allocate(
        ctx: &L0Context,
        cfg: DcBoxConfig,
        kv_quant: KvQuantMode,
        (nv, n_kv, hd, max_pages, max_slots): (usize, usize, usize, usize, usize),
        spill_root: Option<&Path>,
    ) -> Result<Self, EngineError> {
        cfg.validate()?;
        let index = DcBoxIndex::new_gqa(nv, n_kv, hd, max_pages)?;
        let geom = DcBoxPageGeometry::Gqa {
            kv_quant,
            num_kv_heads: n_kv,
            head_dim: hd,
        };
        let cold_archive = spill_root
            .map(|r| DcBoxColdArchive::new_temp(r, geom, max_pages))
            .transpose()?;
        let (pt_b, tot) = (max_pages.max(1) * 4, nv * max_slots);
        let sparse_pts = (0..tot)
            .map(|_| {
                Ok::<_, EngineError>((
                    DeviceBuffer::alloc_aligned(ctx, pt_b)?,
                    PinnedHostBuffer::alloc_aligned(ctx, pt_b)?,
                ))
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok(
            args!(Self; cfg: cfg, index: index, cold_archive: cold_archive, num_visits: nv, max_slots: max_slots,
            sparse_pts: sparse_pts, active: vec![None; tot], frozen_selected: vec![Vec::new(); tot],
            vram_resident: vec![vec![true; max_pages]; nv], freeze_depth: 0),
        )
    }

    /// Returns the configured [`DcBoxConfig`].
    #[must_use]
    pub const fn config(&self) -> DcBoxConfig {
        self.cfg
    }
    /// Re-entrantly freezes (`true`) or unfreezes (`false`) `DC-Box` cold-page selection refreshes.
    pub fn set_working_set_frozen(&mut self, frozen: bool) {
        if step_freeze_depth(&mut self.freeze_depth, frozen) == 0 {
            self.frozen_selected.iter_mut().for_each(Vec::clear);
        }
    }
    /// Returns the current re-entrant freeze depth (`0` = unfrozen).
    #[must_use]
    pub const fn freeze_depth(&self) -> u32 {
        self.freeze_depth
    }
    /// Total VRAM consumed by per-`(visit, slot)` compacted sparse page tables.
    #[must_use]
    pub fn vram_bytes(&self) -> u64 {
        self.sparse_pts.iter().map(|(d, _)| d.len() as u64).sum()
    }

    pub(crate) fn clear_slot(&mut self, slot: usize) {
        if slot < self.max_slots {
            for v in 0..self.num_visits {
                let i = v * self.max_slots + slot;
                self.active[i] = None;
                self.frozen_selected[i].clear();
            }
        }
    }

    pub(crate) fn reset(&mut self) {
        self.index.reset();
        self.active.fill(None);
        self.frozen_selected.iter_mut().for_each(Vec::clear);
        self.freeze_depth = 0;
        self.vram_resident.iter_mut().for_each(|r| r.fill(true));
    }

    pub(crate) fn sparse_override(
        &self,
        visit: usize,
        slot: usize,
    ) -> Option<CompiledSparseOverride> {
        (visit < self.num_visits && slot < self.max_slots)
            .then(|| self.active[visit * self.max_slots + slot])
            .flatten()
    }

    pub(crate) fn prepare_visit_slot(
        &mut self,
        list: &mut ImmediateList,
        (visit, slot, pos_start, m): (usize, usize, usize, usize),
        q_heads: &[f32],
        full_pt: &[i32],
    ) -> Result<Option<Vec<Vec<u8>>>, EngineError> {
        let (entry, tot) = (visit * self.max_slots + slot, pos_start + m);
        if !self.cfg.is_active(tot) {
            self.active[entry] = None;
            return Ok(None);
        }
        let frozen = self.freeze_depth > 0;
        let (sel, fetched) = if frozen && !self.frozen_selected[entry].is_empty() {
            (self.frozen_selected[entry].clone(), Vec::new())
        } else {
            let tp = tot.div_ceil(KV_PAGE_TOKENS);
            let sel = select_pages_dual_channel(
                &self.index.score_gqa_pages(visit, q_heads, tp)?,
                tp,
                &self.cfg,
            );
            let fetched = match self.cold_archive.as_mut() {
                Some(ar) if !frozen => {
                    let reqs: Vec<ColdBlockRequest> = sel
                        .iter()
                        .map(|&p| {
                            ar.make_request(
                                slot,
                                ColdBlockKey::new(visit as u16, slot as u16, p as u32),
                            )
                        })
                        .collect();
                    let res = &self.vram_resident[visit];
                    ar.fetch_plan(&PreIoReadPlan::build(&reqs, |k| {
                        res.get(k.page_id as usize).copied().unwrap_or(true)
                    }))?
                }
                _ => Vec::new(),
            };
            if frozen {
                self.frozen_selected[entry].clone_from(&sel);
            }
            (sel, fetched)
        };
        let comp = compact_sparse_page_table(full_pt, &sel, pos_start, m)?;
        let (d_pt, h_pt) = &mut self.sparse_pts[entry];
        let b = bytemuck::cast_slice(&comp.physical_page_table);
        h_pt.as_bytes_mut()[..b.len()].copy_from_slice(b);
        list.copy_h2d(d_pt, h_pt, b.len(), None, &[])?;
        self.active[entry] = Some(
            args!(CompiledSparseOverride; page_table_addr: d_pt.device_addr(), sparse_pos: comp.sparse_pos_start as i32),
        );
        Ok(Some(fetched))
    }
}

/// Level Zero [`CommandListGraph`] decode-step recording and replay manager for [`CompiledEngine`].
#[derive(Default)]
pub struct CompiledGraphReplay {
    graph: Option<CommandListGraph>,
    fallback_queue: Option<CommandQueue>,
    recorded_key: Option<(usize, usize)>,
}

impl CompiledGraphReplay {
    /// Creates an empty, unrecorded [`CompiledGraphReplay`] state (`0 B` overhead until used).
    #[must_use]
    pub const fn new() -> Self {
        args!(Self; graph: None, fallback_queue: None, recorded_key: None)
    }
    /// Returns the currently recorded `(slot, pos)` key if a closed graph is cached.
    #[must_use]
    pub const fn recorded_key(&self) -> Option<(usize, usize)> {
        self.recorded_key
    }
    /// Number of kernel launches recorded inside the cached graph (`0` if unrecorded).
    #[must_use]
    pub fn launch_count(&self) -> usize {
        self.graph
            .as_ref()
            .map_or(0, CommandListGraph::launch_count)
    }
    /// Invalidates any cached recorded graph key.
    pub fn invalidate(&mut self) {
        self.recorded_key = None;
    }
}

#[derive(Debug, Default, Clone)]
pub(crate) struct CompiledSlotState {
    pub(crate) cached_tokens: Vec<i32>,
    pub(crate) kv_high_water: usize,
}

/// Unified static-program compiled engine implementing [`CausalTarget`].
pub struct CompiledEngine {
    pub(crate) model_name: String,
    pub(crate) cfg: ModelConfig,
    pub(crate) runtime: L0Runtime,
    pub(crate) catalog: KernelCatalog,
    pub(crate) program: CompiledProgram,
    pub(crate) embed_tokens_f16: Vec<u8>,
    pub(crate) max_ctx: usize,
    pub(crate) prefill_chunk_m: usize,
    pub(crate) max_slots: usize,
    pub(crate) pad_k: usize,
    pub(crate) weight_arena: DeviceArena,
    pub(crate) state_arena: StateArena,
    pub(crate) ws_arena: DeviceArena,
    pub(crate) norm_weights: Vec<DevSlice>,
    pub(crate) lm_head: Option<LmHeadDevice>,
    pub(crate) layers: Vec<CompiledLayerWeights>,
    pub(crate) kv_planes: Vec<CompiledQuadIds>,
    pub(crate) ws: CompiledWsSlices,
    pub(crate) static_bufs: Vec<DeviceBuffer>,
    pub(crate) full_page_table_host: Vec<i32>,
    pub(crate) h_embed_stage: PinnedHostBuffer,
    pub(crate) moe_exec: MoeExecutor,
    pub(crate) hot_order_path: Option<PathBuf>,
    pub(crate) nvme_cache: NvmeStateCache,
    pub(crate) h_nvme_stage: Option<PinnedHostBuffer>,
    pub(crate) dc_box: Option<CompiledDcBoxState>,
    pub(crate) graph_replay: CompiledGraphReplay,
    pub(crate) rewind_keep: RewindKeepConfig,
    pub(crate) slots: Vec<CompiledSlotState>,
    pub(crate) attn_res: Option<AttnResRuntime>,
    pub(crate) vram_used_bytes: u64,
    pub(crate) load_ms: f64,
}

impl CompiledEngine {
    /// Model configuration parsed from HuggingFace `config.json` or GGUF metadata.
    #[must_use]
    pub const fn config(&self) -> &ModelConfig {
        &self.cfg
    }
    /// Compiled and peephole-fused static [`CompiledProgram`].
    #[must_use]
    pub const fn program(&self) -> &CompiledProgram {
        &self.program
    }
    /// Algebraic [`StateArena`] owning all per-slot paged KV and SWA ring buffers.
    #[must_use]
    pub const fn state_arena(&self) -> &StateArena {
        &self.state_arena
    }
    /// Maximum supported context length in tokens.
    #[must_use]
    pub const fn max_ctx(&self) -> usize {
        self.max_ctx
    }
    /// Active opt-in `DC-Box` sparse decoding configuration (`None` = exact).
    #[must_use]
    pub fn dc_box_config(&self) -> Option<DcBoxConfig> {
        self.dc_box.as_ref().map(CompiledDcBoxState::config)
    }
    /// Cumulative L2 NVMe `DirectBlockIo` prefix cache hits.
    #[must_use]
    pub fn nvme_prefix_hits(&self) -> u64 {
        self.nvme_cache.hits()
    }
    /// Borrows the Level Zero [`CompiledGraphReplay`] state.
    #[must_use]
    pub const fn graph_replay(&self) -> &CompiledGraphReplay {
        &self.graph_replay
    }

    /// Prepares the compacted `DC-Box` sparse page table for `(visit, slot)` decode.
    pub fn prepare_dc_box_decode_visit(
        &mut self,
        visit: usize,
        slot: usize,
        pos_start: usize,
        m: usize,
        q_heads: &[f32],
    ) -> Result<Option<Vec<Vec<u8>>>, EngineError> {
        let Some(dc) = self.dc_box.as_mut() else {
            return Ok(None);
        };
        let list = self.runtime.compute()?;
        dc.prepare_visit_slot(
            list,
            (visit, slot, pos_start, m),
            q_heads,
            &self.full_page_table_host,
        )
    }

    /// Configures dynamic top-p MoE truncation (`top_p = 1.0` = fixed top-k) and syncs L1 prefix state.
    pub fn set_moe_top_p(&mut self, top_p: f32, min_k: usize) {
        let Some(ar) = self.attn_res.as_mut() else {
            return;
        };
        ar.moe_top_p = top_p.clamp(0.01, 1.0);
        ar.moe_min_k = min_k.clamp(1, self.cfg.moe.num_experts_per_tok.max(1) as usize);
        let fp = ar.fingerprint(&self.model_name, &self.cfg, self.max_ctx);
        for (idx, snaps) in &mut ar.l1_slots {
            evict_snaps(snaps, idx.sync_fingerprint(fp));
        }
    }

    /// Resets the device dynamic-k accumulator and call counter.
    pub fn reset_moe_k_eff_stats(&mut self) -> Result<(), EngineError> {
        let Some(ar) = self.attn_res.as_mut() else {
            return Ok(());
        };
        let list = self.runtime.compute()?;
        self.ws
            .d_misc
            .offset_bytes(MISC_KEFF)
            .fill_zero(&mut self.ws_arena, list, 4)?;
        list.synchronize()?;
        ar.moe_k_eff_calls = 0;
        Ok(())
    }

    /// Returns the mean effective active experts per MoE call since last reset.
    pub fn read_mean_moe_k_eff(&mut self) -> Result<f64, EngineError> {
        let tk = self.cfg.moe.num_experts_per_tok as usize;
        let Some(ar) = self.attn_res.as_ref() else {
            return Ok(tk as f64);
        };
        if ar.moe_top_p >= 1.0 || ar.moe_min_k >= tk || ar.moe_k_eff_calls == 0 {
            return Ok(tk as f64);
        }
        let list = self.runtime.compute()?;
        self.ws.d_misc.offset_bytes(MISC_KEFF).copy_d2h(
            &self.ws_arena,
            list,
            &mut self.h_embed_stage,
            ATTNRES_IO_KEFF_OFF,
            4,
            None,
            &[],
        )?;
        list.synchronize()?;
        let b: [u8; 4] = self.h_embed_stage.as_bytes()
            [ATTNRES_IO_KEFF_OFF..ATTNRES_IO_KEFF_OFF + 4]
            .try_into()
            .map_err(|_| EngineError::Runtime("bad k_eff".into()))?;
        Ok(f64::from(i32::from_le_bytes(b)) / (ar.moe_k_eff_calls as f64))
    }

    pub(crate) fn reset_slot_sconv_rings(&mut self, slot: usize) -> Result<(), EngineError> {
        let Some(ar) = self.attn_res.as_mut() else {
            return Ok(());
        };
        self.state_arena
            .zero_slot_recurrent(self.runtime.compute()?, slot)?;
        let _ = ar.l1_slots[slot].0.clear_all();
        ar.l1_slots[slot].1.clear();
        Ok(())
    }

    pub(crate) fn compute_op_bytes_per_tok(&self, pos: usize) -> [u64; NUM_OP_CLASSES] {
        let lm_b = self.lm_head.as_ref().map_or_else(
            || {
                self.attn_res
                    .as_ref()
                    .map_or(0, |a| a.globals.lm_head.vram_bytes())
            },
            LmHeadDevice::vram_bytes,
        );
        let ar = self.attn_res.as_ref().map(|a| {
            (
                &a.globals,
                a.layers.as_slice(),
                a.visit_kv_slots.as_slice(),
                &self.program,
            )
        });
        compute_compiled_op_bytes(&self.cfg, &self.norm_weights, &self.layers, lm_b, pos, ar)
    }

    fn l1_transfer_wrapping(
        &mut self,
        slot: usize,
        n_toks: usize,
        src: Option<&[u8]>,
    ) -> Result<Vec<u8>, EngineError> {
        let ar = self
            .attn_res
            .as_mut()
            .ok_or_else(|| EngineError::Runtime("missing AttnRes".into()))?;
        let stage = if let Some(s) = self.h_nvme_stage.as_mut() {
            s
        } else {
            if ar.h_l1_stage.is_none() {
                ar.h_l1_stage = Some(self.runtime.alloc_pinned_aligned(L1_STAGE_BYTES)?);
            }
            ar.h_l1_stage
                .as_mut()
                .ok_or_else(|| EngineError::Runtime("L1 stage missing".into()))?
        };
        self.state_arena.transfer_snapshot_segments(
            self.runtime.compute()?,
            stage,
            (slot, n_toks, SnapshotMask::WrappingOnly),
            src,
        )
    }

    pub(crate) fn try_restore_prefix_for_slot(
        &mut self,
        slot: usize,
        prompt_ids: &[i32],
        max_t: usize,
        need_logits: bool,
    ) -> Result<PrefixRestore, EngineError> {
        if slot >= self.max_slots {
            return Err(EngineError::Runtime(format!("slot {slot} out of bounds")));
        }
        let hit = |n, tok, ms| args!(PrefixRestore; cache_tier: 1, cached_tokens: n, restore_ms: ms, exact_next_token: tok);
        if let Some(ar) = self.attn_res.as_mut() {
            let fp = ar.fingerprint(&self.model_name, &self.cfg, self.max_ctx);
            let plan = ar.l1_slots[slot]
                .0
                .plan_restore(prompt_ids, max_t, need_logits, fp);
            match plan {
                LoopedL1RestorePlan::ExactGreedy {
                    cached_tokens,
                    next_token,
                } => {
                    let _ = ar.l1_slots[slot].0.commit_restore(plan);
                    return Ok(hit(cached_tokens, Some(next_token), 0.0));
                }
                LoopedL1RestorePlan::LiveAppend { cached_tokens }
                | LoopedL1RestorePlan::LiveRewind {
                    keep_tokens: cached_tokens,
                    ..
                } => {
                    let ev = ar.l1_slots[slot].0.commit_restore(plan);
                    evict_snaps(&mut ar.l1_slots[slot].1, ev);
                    self.slots[slot].cached_tokens.truncate(cached_tokens);
                    return Ok(hit(cached_tokens, None, 0.0));
                }
                LoopedL1RestorePlan::SnapshotRestore { id, cached_tokens } => {
                    if let Some(bytes) = ar.l1_slots[slot].1.get(&id).cloned() {
                        let t0 = Instant::now();
                        let _ = self.l1_transfer_wrapping(slot, cached_tokens, Some(&bytes))?;
                        let ar = self
                            .attn_res
                            .as_mut()
                            .ok_or_else(|| EngineError::Runtime("missing AttnRes".into()))?;
                        let ev = ar.l1_slots[slot].0.commit_restore(plan);
                        evict_snaps(&mut ar.l1_slots[slot].1, ev);
                        self.slots[slot].cached_tokens = prompt_ids[..cached_tokens].to_vec();
                        return Ok(hit(
                            cached_tokens,
                            None,
                            t0.elapsed().as_secs_f64() * 1000.0,
                        ));
                    }
                }
                LoopedL1RestorePlan::Miss => {}
            }
        } else {
            let st = &self.slots[slot];
            let lcp = l1_lcp_prefix_len(&st.cached_tokens, prompt_ids, max_t);
            let rw = self.rewind_keep.allows_rewind(st.kv_high_water, lcp)
                && self.state_arena.can_rewind_in_place(lcp, st.kv_high_water);
            if lcp > 0 && (lcp == st.kv_high_water || rw) {
                self.slots[slot].cached_tokens.truncate(lcp);
                return Ok(hit(lcp, None, 0.0));
            }
        }
        let Some(stage) = self.h_nvme_stage.as_mut() else {
            return Ok(PrefixRestore::default());
        };
        let res = self.state_arena.restore_nvme_prefix_slot(
            &self.nvme_cache,
            &mut self.runtime,
            stage,
            slot,
            prompt_ids,
            max_t,
            need_logits,
            SnapshotMask::Full,
        )?;
        let Some((restore, restored)) = res else {
            return Ok(PrefixRestore::default());
        };
        if let Some(ar) = self.attn_res.as_mut() {
            ar.l1_slots[slot]
                .0
                .record_prefill(0, &restored, restore.exact_next_token);
        }
        (
            self.slots[slot].cached_tokens,
            self.slots[slot].kv_high_water,
        ) = (restored, restore.cached_tokens);
        Ok(restore)
    }

    pub(crate) fn save_prefix_checkpoint_for_slot(
        &mut self,
        slot: usize,
        tokens: &[i32],
    ) -> Result<(), EngineError> {
        if slot >= self.max_slots || tokens.is_empty() {
            return Ok(());
        }
        if let Some(ar) = self.attn_res.as_mut() {
            let fp = ar.fingerprint(&self.model_name, &self.cfg, self.max_ctx);
            let ev = ar.l1_slots[slot].0.sync_fingerprint(fp);
            evict_snaps(&mut ar.l1_slots[slot].1, ev);
            if let Some((new_id, ev)) = ar.l1_slots[slot].0.reserve_snapshot(tokens, false) {
                evict_snaps(&mut ar.l1_slots[slot].1, ev);
                let payload = self.l1_transfer_wrapping(slot, tokens.len(), None)?;
                if let Some(ar) = self.attn_res.as_mut() {
                    ar.l1_slots[slot].1.insert(new_id, payload);
                }
            }
        }
        let Some(stage) = self.h_nvme_stage.as_mut() else {
            return Ok(());
        };
        self.state_arena.save_nvme_prefix_slot(
            &self.nvme_cache,
            &mut self.runtime,
            stage,
            slot,
            tokens,
            SnapshotMask::Full,
        )
    }
}

fn add_moe_op_bytes(
    b: &mut [u64; NUM_OP_CLASSES],
    lw: &CompiledLayerWeights,
    (ne, tk): (u64, u64),
) {
    b[OpClass::MoeRouterPack as usize] += DevSlice::total_bytes(&[lw.router_w, lw.router_bias]);
    b[OpClass::MoeW3Gu as usize] += (DevSlice::total_bytes(&[
        lw.experts.gu_qw,
        lw.experts.gu_sc,
        lw.experts.gu_gs,
        lw.experts_gu_bias,
    ]) / ne)
        * tk;
    b[OpClass::MoeW4Dn as usize] += (DevSlice::total_bytes(&[
        lw.experts.dn_qw,
        lw.experts.dn_sc,
        lw.experts.dn_gs,
        lw.experts_dn_bias,
    ]) / ne)
        * tk;
}

/// Computes per-token memory bandwidth bytes across [`OpClass`] buckets for `OpProfiler`.
pub(crate) fn compute_compiled_op_bytes(
    cfg: &ModelConfig,
    norm_weights: &[DevSlice],
    layers: &[CompiledLayerWeights],
    lm_head_vram_bytes: u64,
    pos: usize,
    attn_res: Option<(
        &AttnResGlobals,
        &[AttnResLayerWeights],
        &[usize],
        &CompiledProgram,
    )>,
) -> [u64; NUM_OP_CLASSES] {
    let mut b = [0u64; NUM_OP_CLASSES];
    let (h, ne, tk, nkv) = (
        u64::from(cfg.hidden_size),
        u64::from(cfg.moe.num_experts).max(1),
        u64::from(cfg.moe.num_experts_per_tok).max(1),
        u64::from(cfg.num_key_value_heads),
    );
    if let Some((globals, ar_ls, kv_slots, prog)) = attn_res {
        let kv_pt = 2 * nkv * (u64::from(cfg.head_dim) + 4);
        prog.for_each_swa_rel_visit(|l, v| {
            let (lw, alw) = (&layers[l], &ar_ls[l]);
            b[OpClass::LoopAttnRes as usize] += DevSlice::total_bytes(&alw.in_norms)
                + DevSlice::total_bytes(&alw.norms_q)
                + DevSlice::total_bytes(&alw.ctrl)
                + 8 * h;
            b[OpClass::AttnGqa as usize] += lw.qkv.vram_bytes()
                + alw.wk.vram_bytes()
                + alw.wv.vram_bytes()
                + lw.o_proj.vram_bytes()
                + DevSlice::total_bytes(&alw.rel)
                + ((pos + 1).min(kv_slots[v]) as u64) * kv_pt;
            b[OpClass::Sconv as usize] += DevSlice::total_bytes(&alw.sconv);
            add_moe_op_bytes(&mut b, lw, (ne, tk));
        });
        b[OpClass::LoopAttnRes as usize] +=
            DevSlice::total_bytes(&[globals.w[1], globals.w[4]]) + 4 * h;
        b[OpClass::LmHeadArgmax as usize] +=
            lm_head_vram_bytes + 2 * u64::from(cfg.active_lm_head_vocab);
        return b;
    }
    let kv_pt = 2 * nkv * (u64::from(cfg.head_dim) + 2);
    for (l, lw) in layers.iter().enumerate() {
        let span = match lw.window {
            CompiledAttnWindow::Full => (pos + 1) as u64,
            CompiledAttnWindow::Sliding { window, .. } => ((pos + 1).min(window as usize)) as u64,
        };
        let lns = [
            norm_weights.get(l * 2).copied().unwrap_or_default(),
            norm_weights.get(l * 2 + 1).copied().unwrap_or_default(),
        ];
        b[OpClass::NormResidual as usize] += DevSlice::total_bytes(&lns) + 8 * h;
        b[OpClass::AttnGqa as usize] += lw.qkv.vram_bytes()
            + lw.o_proj.vram_bytes()
            + DevSlice::total_bytes(&[lw.qkv_bias, lw.o_bias, lw.sinks])
            + span * kv_pt;
        if let Some((gu, dn)) = lw.dense_mlp {
            b[OpClass::DenseMlp as usize] += gu.vram_bytes() + dn.vram_bytes();
        } else {
            add_moe_op_bytes(&mut b, lw, (ne, tk));
        }
    }
    b[OpClass::NormResidual as usize] +=
        DevSlice::total_bytes(&[norm_weights.last().copied().unwrap_or_default()]) + 4 * h;
    b[OpClass::LmHeadArgmax as usize] +=
        lm_head_vram_bytes + 4 * u64::from(cfg.active_lm_head_vocab);
    b
}

impl CausalTarget for CompiledEngine {
    fn runtime_info(&self) -> ModelRuntimeInfo {
        let (hot_cap, moe_vram, mut moe_quant) = self.moe_exec.runtime_meta();
        if self.attn_res.is_some() {
            let nv = self
                .layers
                .iter()
                .any(|l| l.experts_quant == ExpertQuant::Nvfp4G16);
            let w4 = self
                .layers
                .iter()
                .any(|l| l.experts_quant == ExpertQuant::W4A16G128);
            moe_quant = match (nv, w4) {
                (true, true) => "mixed_nvfp4_w4a16",
                (true, false) => "nvfp4_g16",
                _ => "w4a16_g128",
            }
            .into();
        }
        let tot = self.vram_used_bytes
            + moe_vram
            + self
                .dc_box
                .as_ref()
                .map_or(0, CompiledDcBoxState::vram_bytes);
        args!(ModelRuntimeInfo; model_name: self.model_name.clone(), max_ctx: self.max_ctx as i32, hot_cap: hot_cap as i32,
            num_experts: self.cfg.moe.num_experts as i32, moe_quant: moe_quant, vram_used_bytes: tot, vram_cap_bytes: tot, dflash2_enabled: false)
    }

    crate::models::causal_target_methods! {
        load_ms(self => self.load_ms);
        max_batch_size(self => self.max_slots);
        can_fit_slot(self, slot, n => slot < self.max_slots && n <= self.max_ctx);
        prefill(self, ids, pos, cl, wl => run_prefill_chunks("CompiledEngine", ids, pos, (self.max_ctx, self.prefill_chunk_m), cl, wl, |c, p, cl, wl| self.forward_chunk_slot(0, c, p, cl, wl)));
        prefill_chunk_slot(self, slot, ids, pos, cl, wl => self.forward_chunk_slot(slot, ids, pos, cl, wl));
        decode_one(self, tok, pos, wl => self.forward_chunk_slot(0, &[tok], pos, true, wl));
        decode_batch_topk64(self, sl, t, p, v, i => self.forward_batch_decode(sl, t, p, v, i));
        slot0_prefix_forward;
        try_restore_prefix_slot(self, slot, ids, max_t, nl => self.try_restore_prefix_for_slot(slot, ids, max_t, nl));
        save_prefix_checkpoint_slot(self, slot, ids => self.save_prefix_checkpoint_for_slot(slot, ids));
        profile_decode_ops(self => runtime, Self::compute_op_bytes_per_tok);
    }

    fn enter_idle(&mut self) -> Result<(), EngineError> {
        self.moe_exec
            .flush_and_save(self.hot_order_path.as_deref())?;
        self.nvme_cache.flush();
        Ok(self.runtime.enter_idle()?)
    }

    fn reset_state(&mut self) -> Result<(), EngineError> {
        self.moe_exec.reset(true)?;
        if let Some(dc) = self.dc_box.as_mut() {
            dc.reset();
        }
        for slot in 0..self.max_slots {
            self.reset_slot_sconv_rings(slot)?;
        }
        self.reset_moe_k_eff_stats()?;
        self.graph_replay.invalidate();
        self.clear_prefix_cache();
        Ok(())
    }

    fn reset_slot(&mut self, slot: usize) -> Result<(), EngineError> {
        if slot >= self.max_slots {
            return Err(EngineError::Runtime(format!(
                "reset_slot {slot} out of bounds"
            )));
        }
        self.slots[slot] = CompiledSlotState::default();
        self.reset_slot_sconv_rings(slot)?;
        if let Some(dc) = self.dc_box.as_mut() {
            dc.clear_slot(slot);
        }
        if self
            .graph_replay
            .recorded_key()
            .is_some_and(|(s, _)| s == slot)
        {
            self.graph_replay.invalidate();
        }
        Ok(())
    }

    fn clear_prefix_cache(&mut self) {
        self.slots.iter_mut().for_each(|s| {
            s.cached_tokens.clear();
            s.kv_high_water = 0;
        });
        if let Some(ar) = self.attn_res.as_mut() {
            ar.l1_slots.iter_mut().for_each(|(i, s)| {
                let _ = i.clear_all();
                s.clear();
            });
        }
        self.nvme_cache.flush();
    }

    fn set_working_set_frozen(&mut self, frozen: bool) {
        if let Some(dc) = self.dc_box.as_mut() {
            dc.set_working_set_frozen(frozen);
        }
    }
}

impl Drop for CompiledEngine {
    fn drop(&mut self) {
        let _ = self.moe_exec.flush_and_save(self.hot_order_path.as_deref());
        self.nvme_cache.flush();
        let _ = self.runtime.enter_idle();
    }
}

#[cfg(test)]
mod offline_tests;
