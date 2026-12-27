//! Unified compiled static fused-opcode engine (`ModelPlan -> CompiledProgram -> CompiledEngine`).
//!
//! Executes any [`xedeek_core::arch::EngineRoute::Compiled`] model (starting with `gpt-oss`
//! `MXFP4_G32` + `attn.sinks` + SWA/Full GQA-64) through a load-time peephole-fused
//! `Vec<FusedOp>` tape with zero `Box<dyn>` on the hot path, algebraic [`crate::state::StateArena`]
//! multi-slot KV + L2 NVMe prefix caching + `rewind_keep`, unified `MoeExecutor` +
//! `XDHOT02`, opt-in `DC-Box` sparse decode, universal `OpProfiler`, and Level Zero
//! [`xedeek_l0::CommandListGraph`] replay.

pub(crate) mod exec;
mod loader;
pub mod program;

use std::path::{Path, PathBuf};

use xedeek_core::arch::{AttnWindow, LayerPlan, TokenMixerSpec};
use xedeek_core::quant::kv_q4::KvQuantMode;
use xedeek_core::ModelConfig;
use xedeek_l0::{
    CommandListGraph, CommandQueue, DeviceArena, DeviceBuffer, ImmediateList, KernelCatalog,
    L0Context, L0Runtime, PinnedHostBuffer,
};
use xedeek_runtime::telemetry::ModelRuntimeInfo;

use crate::arena_upload::define_arena_workspace;
use crate::causal_target::{CausalTarget, DevSlice, PrefixRestore};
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
use crate::models::causal::run_prefill_chunks;
use crate::moe::MoeExecutor;
use crate::moe::{moe_meta_bytes, resident_prefill_max_groups, HotExpertSlices, MoeDeviceScratch};
use crate::prefix_cache::RewindKeepConfig;
use crate::state::{SnapshotMask, StateArena};
use crate::telemetry::op_profiler::{OpClass, NUM_OP_CLASSES};
use crate::EngineError;

pub use exec::ReplayPath;
pub use program::{
    expand_plan_visits, lower_model_plan, peephole_fuse, CompiledMoeAct, CompiledProgram, FusedOp,
    FusionStats, LowerConfig, WsSlot,
};

pub(crate) const COMPILED_PREFILL_CHUNK_M: usize = 256;
pub(crate) const COMPILED_HEAD_DIM_GQA64: usize = 64;
pub(crate) const GPT_OSS_SWIGLU_ALPHA: f32 = 1.702;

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
}

impl Default for CompiledLoadOptions {
    fn default() -> Self {
        Self {
            kernels_dir: xedeek_l0::resolve_kernels_path(),
            max_ctx: 16_384,
            prefill_chunk_m: COMPILED_PREFILL_CHUNK_M,
            max_batch_size: 1,
            kv_quant: KvQuantMode::Q8_0,
            kv_cache_dir: None,
            kv_cache_disk_gb: DEFAULT_NVME_CACHE_DISK_GB,
            kv_cache_ttl_hours: DEFAULT_NVME_CACHE_TTL_HOURS,
            hot_order_cache_dir: None,
            cpu_threads: 0,
            rewind_keep: RewindKeepConfig::default(),
            dc_box: None,
            zero_host_kv: false,
        }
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
        TokenMixerSpec::Gqa { window, .. } => Ok(match window {
            AttnWindow::Sliding(w) => CompiledAttnWindow::Sliding {
                window: w as i32,
                ring_cap: swa_ring_cap,
            },
            AttnWindow::Full => CompiledAttnWindow::Full,
        }),
        ref other => Err(EngineError::Runtime(format!(
            "CompiledEngine layer {} requires GQA mixer (got {other:?})",
            layer.layer_idx
        ))),
    }
}

/// Indices of a visit's 4 paged KV planes inside [`StateArena`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct CompiledKvPlaneIds {
    pub(crate) k_pages: usize,
    pub(crate) k_scales: usize,
    pub(crate) v_pages: usize,
    pub(crate) v_scales: usize,
}

/// Materialized per-visit, per-slot paged KV device slices resolved from [`StateArena`].
#[derive(Debug, Clone, Copy)]
pub(crate) struct CompiledKvSlices {
    pub(crate) k_pages: DevSlice,
    pub(crate) k_scales: DevSlice,
    pub(crate) v_pages: DevSlice,
    pub(crate) v_scales: DevSlice,
}

impl CompiledKvPlaneIds {
    pub(crate) fn resolve(
        self,
        arena: &StateArena,
        slot: usize,
    ) -> Result<CompiledKvSlices, EngineError> {
        let get = |idx: usize, name: &str| {
            arena.slice(idx, slot).ok_or_else(|| {
                EngineError::Runtime(format!(
                    "missing StateArena slice {name} idx={idx} slot={slot}"
                ))
            })
        };
        Ok(CompiledKvSlices {
            k_pages: get(self.k_pages, "k_pages")?,
            k_scales: get(self.k_scales, "k_scales")?,
            v_pages: get(self.v_pages, "v_pages")?,
            v_scales: get(self.v_scales, "v_scales")?,
        })
    }
}

define_arena_workspace! {
    /// Named GPU scratch slices for [`CompiledEngine`] (zero positional slice arrays).
    pub(crate) struct CompiledWsSlices {
        spec: CompiledWsSpec,
        plan: CompiledWsPlan,
        fields: {
            d_residual, d_norm, d_norm_pad, d_norm_pad_m1,
            d_qkv, d_q_rot, d_attn_out, d_mlp_out,
            d_router_ids, d_router_wts, d_moe_mid, d_pair_out, d_moe_meta
        }
    }
}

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
    MoeDeviceScratch {
        d_moe_mid: ws.d_moe_mid,
        d_moe_pair_out: ws.d_pair_out,
        d_router_ids: ws.d_router_ids,
        d_router_wts: ws.d_router_wts,
        ..Default::default()
    }
}

pub(crate) fn compiled_max_groups(cfg: &ModelConfig, prefill_chunk_m: usize) -> usize {
    resident_prefill_max_groups(
        prefill_chunk_m,
        cfg.moe.num_experts_per_tok as usize,
        cfg.moe.num_experts as usize,
    )
    .max(1)
}

pub(crate) fn compiled_ws_spec(
    cfg: &ModelConfig,
    pad_k: usize,
    prefill_chunk_m: usize,
) -> CompiledWsSpec {
    let (h, inter, q_dim, qkv_dim) = (
        cfg.hidden_size as usize,
        cfg.moe.moe_intermediate_size.max(cfg.intermediate_size) as usize,
        cfg.q_dim() as usize,
        cfg.qkv_dim() as usize,
    );
    let top_k = cfg.moe.num_experts_per_tok.max(1) as usize;
    let max_pairs = prefill_chunk_m * top_k;
    CompiledWsSpec {
        d_residual: prefill_chunk_m * h * 2,
        d_norm: prefill_chunk_m * h * 2,
        d_norm_pad: prefill_chunk_m * pad_k * 2,
        d_norm_pad_m1: pad_k * 2,
        d_qkv: prefill_chunk_m * qkv_dim * 2,
        d_q_rot: prefill_chunk_m * q_dim * 2,
        d_attn_out: prefill_chunk_m * q_dim * 2,
        d_mlp_out: prefill_chunk_m * h * 2,
        d_router_ids: max_pairs * 4,
        d_router_wts: max_pairs * 4,
        d_moe_mid: max_pairs * inter * 2,
        d_pair_out: max_pairs * h * 2,
        d_moe_meta: moe_meta_bytes(compiled_max_groups(cfg, prefill_chunk_m), prefill_chunk_m),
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
    pub(crate) experts: HotExpertSlices,
    pub(crate) experts_gu_bias: DevSlice,
    pub(crate) experts_dn_bias: DevSlice,
    pub(crate) dense_mlp: Option<(LinearWeight, LinearWeight)>,
    pub(crate) window: CompiledAttnWindow,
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
        dims: (usize, usize, usize, usize, usize),
        spill_root: Option<&Path>,
    ) -> Result<Self, EngineError> {
        cfg.validate()?;
        let (num_visits, num_kv_heads, head_dim, max_pages, max_slots) = dims;
        let index = DcBoxIndex::new_gqa(num_visits, num_kv_heads, head_dim, max_pages)?;
        let geom = DcBoxPageGeometry::Gqa {
            kv_quant,
            num_kv_heads,
            head_dim,
        };
        let cold_archive = spill_root
            .map(|r| DcBoxColdArchive::new_temp(r, geom, max_pages))
            .transpose()?;
        let pt_bytes = max_pages.max(1) * 4;
        let total = num_visits * max_slots;
        let mut sparse_pts = Vec::with_capacity(total);
        for _ in 0..total {
            sparse_pts.push((
                DeviceBuffer::alloc_aligned(ctx, pt_bytes)?,
                PinnedHostBuffer::alloc_aligned(ctx, pt_bytes)?,
            ));
        }
        Ok(Self {
            cfg,
            index,
            cold_archive,
            num_visits,
            max_slots,
            sparse_pts,
            active: vec![None; total],
            frozen_selected: vec![Vec::new(); total],
            vram_resident: vec![vec![true; max_pages]; num_visits],
            freeze_depth: 0,
        })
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
        if slot >= self.max_slots {
            return;
        }
        for v in 0..self.num_visits {
            let idx = v * self.max_slots + slot;
            self.active[idx] = None;
            self.frozen_selected[idx].clear();
        }
    }

    pub(crate) fn reset(&mut self) {
        self.index.reset();
        self.active.fill(None);
        self.frozen_selected.iter_mut().for_each(Vec::clear);
        self.freeze_depth = 0;
        for row in &mut self.vram_resident {
            row.fill(true);
        }
    }

    pub(crate) fn sparse_override(
        &self,
        visit: usize,
        slot: usize,
    ) -> Option<CompiledSparseOverride> {
        if visit >= self.num_visits || slot >= self.max_slots {
            return None;
        }
        self.active[visit * self.max_slots + slot]
    }

    /// Selects pages via `DC-Box` (`UB ∪ Midpoint`), fetches any cold pages via
    /// `PreIoReadPlan` + `DirectBlockIo`, compacts the page table, and uploads it.
    pub(crate) fn prepare_visit_slot(
        &mut self,
        list: &mut ImmediateList,
        (visit, slot, pos_start, m): (usize, usize, usize, usize),
        q_heads: &[f32],
        full_page_table: &[i32],
    ) -> Result<Option<Vec<Vec<u8>>>, EngineError> {
        let entry = visit * self.max_slots + slot;
        let total_tokens = pos_start + m;
        if !self.cfg.is_active(total_tokens) {
            self.active[entry] = None;
            return Ok(None);
        }
        let frozen = self.freeze_depth > 0;
        let (selected, fetched) = if frozen && !self.frozen_selected[entry].is_empty() {
            (self.frozen_selected[entry].clone(), Vec::new())
        } else {
            let total_pages = total_tokens.div_ceil(KV_PAGE_TOKENS);
            let scores = self.index.score_gqa_pages(visit, q_heads, total_pages)?;
            let selected = select_pages_dual_channel(&scores, total_pages, &self.cfg);
            let fetched = if let Some(archive) = self.cold_archive.as_mut() {
                if frozen {
                    Vec::new()
                } else {
                    let reqs: Vec<ColdBlockRequest> = selected
                        .iter()
                        .map(|&p| {
                            archive.make_request(
                                slot,
                                ColdBlockKey::new(visit as u16, slot as u16, p as u32),
                            )
                        })
                        .collect();
                    let resident = &self.vram_resident[visit];
                    let plan = PreIoReadPlan::build(&reqs, |k| {
                        resident.get(k.page_id as usize).copied().unwrap_or(true)
                    });
                    archive.fetch_plan(&plan)?
                }
            } else {
                Vec::new()
            };
            if frozen {
                self.frozen_selected[entry].clone_from(&selected);
            }
            (selected, fetched)
        };
        let compacted = compact_sparse_page_table(full_page_table, &selected, pos_start, m)?;
        let (d_pt, h_pt) = &mut self.sparse_pts[entry];
        let bytes = bytemuck::cast_slice(&compacted.physical_page_table);
        h_pt.as_bytes_mut()[..bytes.len()].copy_from_slice(bytes);
        list.copy_h2d(d_pt, h_pt, bytes.len(), None, &[])?;
        self.active[entry] = Some(CompiledSparseOverride {
            page_table_addr: d_pt.device_addr(),
            sparse_pos: compacted.sparse_pos_start as i32,
        });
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
        Self {
            graph: None,
            fallback_queue: None,
            recorded_key: None,
        }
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
    /// Flat RMSNorm table: `[l0_in, l0_post, l1_in, l1_post, ..., final_norm]`.
    pub(crate) norm_weights: Vec<DevSlice>,
    pub(crate) lm_head: LmHeadDevice,
    pub(crate) layers: Vec<CompiledLayerWeights>,
    pub(crate) kv_planes: Vec<CompiledKvPlaneIds>,
    pub(crate) ws: CompiledWsSlices,
    /// `[rope_cos_f16, rope_sin_f16, identity_page_table]`.
    pub(crate) static_bufs: [DeviceBuffer; 3],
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

    pub(crate) fn compute_op_bytes_per_tok(&self, pos: usize) -> [u64; NUM_OP_CLASSES] {
        compute_compiled_op_bytes(
            &self.cfg,
            &self.norm_weights,
            &self.layers,
            self.lm_head.vram_bytes(),
            pos,
        )
    }

    pub(crate) fn try_restore_prefix_for_slot(
        &mut self,
        slot: usize,
        prompt_ids: &[i32],
        max_restore_tokens: usize,
        need_logits: bool,
    ) -> Result<PrefixRestore, EngineError> {
        if slot >= self.max_slots {
            return Err(EngineError::Runtime(format!(
                "CompiledEngine slot {slot} out of bounds (max_slots={})",
                self.max_slots
            )));
        }
        // Tier 1: L1 VRAM exact / in-place `rewind_keep` powered algebraically by `StateArena`.
        let st = &self.slots[slot];
        let lcp = l1_lcp_prefix_len(&st.cached_tokens, prompt_ids, max_restore_tokens);
        if lcp > 0
            && (lcp == st.kv_high_water
                || (self.rewind_keep.allows_rewind(st.kv_high_water, lcp)
                    && self.state_arena.can_rewind_in_place(lcp, st.kv_high_water)))
        {
            self.slots[slot].cached_tokens.truncate(lcp);
            return Ok(PrefixRestore {
                cache_tier: 1,
                cached_tokens: lcp,
                restore_ms: 0.0,
                exact_next_token: None,
            });
        }
        // Tier 2: L2 NVMe `DirectBlockIo` restore using `StateArena::restore_nvme_prefix_slot`.
        let Some(stage) = self.h_nvme_stage.as_mut() else {
            return Ok(PrefixRestore::default());
        };
        let hit = self.state_arena.restore_nvme_prefix_slot(
            &self.nvme_cache,
            &mut self.runtime,
            stage,
            slot,
            prompt_ids,
            max_restore_tokens,
            need_logits,
            SnapshotMask::Full,
        )?;
        let Some((restore, restored_tokens)) = hit else {
            return Ok(PrefixRestore::default());
        };
        self.slots[slot].cached_tokens = restored_tokens;
        self.slots[slot].kv_high_water = restore.cached_tokens;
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

/// Computes per-token memory bandwidth bytes across [`OpClass`] buckets for `OpProfiler`.
pub(crate) fn compute_compiled_op_bytes(
    cfg: &ModelConfig,
    norm_weights: &[DevSlice],
    layers: &[CompiledLayerWeights],
    lm_head_vram_bytes: u64,
    pos: usize,
) -> [u64; NUM_OP_CLASSES] {
    let mut b = [0u64; NUM_OP_CLASSES];
    let (h, ne, tk) = (
        u64::from(cfg.hidden_size),
        u64::from(cfg.moe.num_experts).max(1),
        u64::from(cfg.moe.num_experts_per_tok).max(1),
    );
    let kv_per_tok = 2 * u64::from(cfg.num_key_value_heads) * (u64::from(cfg.head_dim) + 2);
    for (l, lw) in layers.iter().enumerate() {
        let span = match lw.window {
            CompiledAttnWindow::Full => (pos + 1) as u64,
            CompiledAttnWindow::Sliding { window, .. } => ((pos + 1).min(window as usize)) as u64,
        };
        let in_ln = norm_weights.get(l * 2).copied().unwrap_or_default();
        let post_ln = norm_weights.get(l * 2 + 1).copied().unwrap_or_default();
        b[OpClass::NormResidual as usize] += DevSlice::total_bytes(&[in_ln, post_ln]) + 8 * h;
        b[OpClass::AttnGqa as usize] += lw.qkv.vram_bytes()
            + lw.o_proj.vram_bytes()
            + DevSlice::total_bytes(&[lw.qkv_bias, lw.o_bias, lw.sinks])
            + span * kv_per_tok;
        if let Some((gu, dn)) = lw.dense_mlp {
            b[OpClass::DenseMlp as usize] += gu.vram_bytes() + dn.vram_bytes();
        } else {
            b[OpClass::MoeRouterPack as usize] +=
                DevSlice::total_bytes(&[lw.router_w, lw.router_bias]);
            let gu_all =
                DevSlice::total_bytes(&[lw.experts.gu_qw, lw.experts.gu_sc, lw.experts_gu_bias]);
            let dn_all =
                DevSlice::total_bytes(&[lw.experts.dn_qw, lw.experts.dn_sc, lw.experts_dn_bias]);
            b[OpClass::MoeW3Gu as usize] += (gu_all / ne) * tk;
            b[OpClass::MoeW4Dn as usize] += (dn_all / ne) * tk;
        }
    }
    let final_ln = norm_weights.last().copied().unwrap_or_default();
    b[OpClass::NormResidual as usize] += DevSlice::total_bytes(&[final_ln]) + 4 * h;
    b[OpClass::LmHeadArgmax as usize] +=
        lm_head_vram_bytes + 4 * u64::from(cfg.active_lm_head_vocab);
    b
}

impl CausalTarget for CompiledEngine {
    fn runtime_info(&self) -> ModelRuntimeInfo {
        let (hot_cap, moe_vram, moe_quant) = self.moe_exec.runtime_meta();
        let dc_vram = self
            .dc_box
            .as_ref()
            .map_or(0, CompiledDcBoxState::vram_bytes);
        let total = self.vram_used_bytes + moe_vram + dc_vram;
        ModelRuntimeInfo {
            model_name: self.model_name.clone(),
            max_ctx: self.max_ctx as i32,
            hot_cap: hot_cap as i32,
            num_experts: self.cfg.moe.num_experts as i32,
            moe_quant,
            vram_used_bytes: total,
            vram_cap_bytes: total,
            dflash2_enabled: false,
        }
    }

    crate::models::causal_target_methods! {
        load_ms(self => self.load_ms);
        max_batch_size(self => self.max_slots);
        can_fit_slot(self, slot, n => slot < self.max_slots && n <= self.max_ctx);
        prefill(self, ids, pos, cl, wl => {
            let bounds = (self.max_ctx, self.prefill_chunk_m);
            run_prefill_chunks("CompiledEngine", ids, pos, bounds, cl, wl, |c, p, cl, wl| {
                self.forward_chunk_slot(0, c, p, cl, wl)
            })
        });
        prefill_chunk_slot(self, slot, ids, pos, cl, wl => {
            self.forward_chunk_slot(slot, ids, pos, cl, wl)
        });
        decode_one(self, tok, pos, wl => self.forward_chunk_slot(0, &[tok], pos, true, wl));
        decode_batch_topk64(self, sl, t, p, v, i => self.forward_batch_decode(sl, t, p, v, i));
        slot0_prefix_forward;
        try_restore_prefix_slot(self, slot, ids, max_t, nl => {
            self.try_restore_prefix_for_slot(slot, ids, max_t, nl)
        });
        save_prefix_checkpoint_slot(self, slot, ids => {
            self.save_prefix_checkpoint_for_slot(slot, ids)
        });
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
        self.graph_replay.invalidate();
        self.clear_prefix_cache();
        Ok(())
    }

    fn reset_slot(&mut self, slot: usize) -> Result<(), EngineError> {
        if slot >= self.max_slots {
            return Err(EngineError::Runtime(format!(
                "CompiledEngine reset_slot {slot} out of bounds (max_slots={})",
                self.max_slots
            )));
        }
        self.slots[slot] = CompiledSlotState::default();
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
        for st in &mut self.slots {
            st.cached_tokens.clear();
            st.kv_high_water = 0;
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
