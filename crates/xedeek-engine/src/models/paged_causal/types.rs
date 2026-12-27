//! Unified types, options, static per-layer mixer enums, [`ModelPlan`] lowering,
//! workspace allocation, and [`PagedCausalTarget`].

use std::path::PathBuf;

use xedeek_core::arch::{
    AttnWindow, ChannelMixerSpec, ModelPlan, ResidualSpec, ScheduleSpec, TokenMixerSpec,
};
use xedeek_core::quant::kv_q4::KvQuantMode;
use xedeek_core::{
    model_registry::WeightPrecision, AttnBias, AttnGateType, ModelConfig, ModelFamily,
    TokenMixerConfig,
};
use xedeek_l0::{
    ComputeSink, DeviceArena, DeviceBuffer, GdnReplayLayerPtrs, ImmediateList, KernelCatalog,
    L0Context, L0Runtime, PinnedHostBuffer,
};

use crate::arena_upload::{define_arena_workspace, ArenaLayout};
use crate::causal_target::{
    upload_buf, AuxCaptureBuf, DenseNvfp4SeqBuf, DevSlice, SpecDecodeConfig, MAX_VERIFY_M,
};
use crate::drafters::eagle3::Eagle3Drafter;
use crate::gdn::{gdn_layer_state_bytes, GdnLayerWeights};
use crate::kv::dc_box::{
    compact_sparse_page_table, select_pages_dual_channel, ColdBlockKey, ColdBlockRequest,
    DcBoxColdArchive, DcBoxConfig, DcBoxIndex, DcBoxPageGeometry, PreIoReadPlan,
};
use crate::kv::nvme_cache::{
    NvmeStateCache, DEFAULT_NVME_CACHE_DISK_GB, DEFAULT_NVME_CACHE_TTL_HOURS,
};
use crate::kv::paged::{PagedKvDevice, PagedKvView, SparsePageDispatch};
use crate::kv::KV_PAGE_TOKENS;
use crate::linear_dispatch::{LinearWeight, WeightQuant};
use crate::lm_head::LmHeadDevice;
use crate::model_loader::{upload_rope_tables_buf, DenseMlpWeights, QkvWeight};
use crate::moe::{HotExpertSlices, MoeDeviceScratch, MoeExecutor, RoutedStep};
use crate::multimodal::ActiveMultimodalState;
use crate::policy::DEFAULT_VRAM_HEADROOM_BYTES;
use crate::EngineError;

/// Maximum concurrent continuous-batching slots for GQA-128 dense and HybridMoE targets (`8`).
pub const MAX_PAGED_CAUSAL_BATCH_SIZE: usize = MAX_VERIFY_M;

/// Maximum concurrent continuous-batching slots when GDN recurrent layers are present (`4`).
pub const MAX_GDN_BATCH_SIZE: usize = 4;

/// Unified loader and runtime configuration for [`crate::PagedCausalRunner`].
#[derive(Debug, Clone)]
pub struct PagedCausalOptions {
    /// Directory containing `xedeek_acm_g10.zebin_pack` or `.cpp.o` kernel bundles.
    pub kernels_dir: PathBuf,
    /// Maximum sequence length in tokens (clamped to `config.max_position_embeddings`).
    pub max_ctx: usize,
    /// Maximum prompt tokens processed per prefill chunk (`1..=512`).
    pub prefill_chunk_m: usize,
    /// Weight precision policy (`native`, `w4`, or `q8`).
    pub weight_precision: WeightPrecision,
    /// KV cache quantization format (`Q8_0` or `Q4_0`; GDN models force `Q8_0`).
    pub kv_quant: KvQuantMode,
    /// Optional cache directory for L2 NVMe prefix cache and learned `hot_order_*.bin` rankings.
    pub kv_cache_dir: Option<PathBuf>,
    /// Maximum L2 NVMe SSD prefix cache disk usage in GiB.
    pub kv_cache_disk_gb: f64,
    /// Sliding TTL in hours for L2 NVMe prefix cache entries (`<= 0.0` disables expiry).
    pub kv_cache_ttl_hours: f64,
    /// Maximum concurrent active sequence slots (`1` = single-stream; up to `4` GDN / `8` GQA-128).
    pub max_batch_size: usize,
    /// Hot experts pinned in VRAM per MoE layer (`None` = auto-fit within VRAM budget).
    pub hot_experts_per_layer: Option<usize>,
    /// CPU worker threads for cold MoE evaluation (`0` = auto-detect physical cores).
    pub cpu_threads: usize,
    /// Explicit VRAM budget cap in bytes for MoE hot-capacity sizing (`None` = auto-probe).
    pub vram_cap_bytes: Option<u64>,
    /// Safety headroom subtracted from probed VRAM when `vram_cap_bytes` is `None`.
    pub vram_headroom_bytes: usize,
    /// Extra VRAM reserve subtracted from MoE budget (e.g. `350 MiB` for DFlash2 drafter).
    pub vram_extra_reserve_bytes: u64,
    /// Enable async BCS TinyLFU hot/cold expert swaps during MoE decode.
    pub enable_eplb: bool,
    /// Dynamic router probability truncation threshold (`1.0` = disabled, fixed `top_k`).
    pub moe_top_p: f32,
    /// Minimum active experts retained when dynamic `moe_top_p < 1.0`.
    pub moe_min_k: usize,
    /// Optional opt-in `DC-Box` sparse decoding & cold-page pruning configuration (`None` = exact).
    pub dc_box: Option<DcBoxConfig>,
    /// Zero-Host-USM direct-to-NVMe cold KV spilling mode (`0 B` Host-USM KV; requires `kv_cache_dir`).
    pub zero_host_kv: bool,
}

impl Default for PagedCausalOptions {
    fn default() -> Self {
        Self {
            kernels_dir: xedeek_l0::resolve_kernels_path(),
            max_ctx: 4096,
            prefill_chunk_m: 256,
            weight_precision: WeightPrecision::Native,
            kv_quant: KvQuantMode::Q8_0,
            kv_cache_dir: None,
            kv_cache_disk_gb: DEFAULT_NVME_CACHE_DISK_GB,
            kv_cache_ttl_hours: DEFAULT_NVME_CACHE_TTL_HOURS,
            max_batch_size: 1,
            hot_experts_per_layer: None,
            cpu_threads: 0,
            vram_cap_bytes: None,
            vram_headroom_bytes: DEFAULT_VRAM_HEADROOM_BYTES,
            vram_extra_reserve_bytes: 0,
            enable_eplb: true,
            moe_top_p: 1.0,
            moe_min_k: 0,
            dc_box: None,
            zero_host_kv: false,
        }
    }
}

/// Runtime state for opt-in `DC-Box` sparse GQA decoding and NVMe cold-page pruning.
pub(crate) struct DcBoxPagedState {
    cfg: DcBoxConfig,
    index: DcBoxIndex,
    cold_archive: Option<DcBoxColdArchive>,
    num_kv_layers: usize,
    max_slots: usize,
    sparse_pts: Vec<(DeviceBuffer, PinnedHostBuffer)>,
    active_dispatch: Vec<Option<SparsePageDispatch>>,
    frozen_selected: Vec<Vec<usize>>,
    vram_resident: Vec<Vec<bool>>,
    working_set_freeze_depth: u32,
}

impl DcBoxPagedState {
    pub(crate) fn allocate(
        ctx: &L0Context,
        cfg: DcBoxConfig,
        kv_quant: KvQuantMode,
        dims: (usize, usize, usize, usize, usize),
        spill_root: Option<&std::path::Path>,
    ) -> Result<Self, EngineError> {
        cfg.validate()?;
        let (num_kv_layers, num_kv_heads, head_dim, max_pages, max_slots) = dims;
        let index = DcBoxIndex::new_gqa(num_kv_layers, num_kv_heads, head_dim, max_pages)?;
        let geom = DcBoxPageGeometry::Gqa {
            kv_quant,
            num_kv_heads,
            head_dim,
        };
        let cold_archive = spill_root
            .map(|root| DcBoxColdArchive::new_temp(root, geom, max_pages))
            .transpose()?;
        let pt_bytes = max_pages.max(1) * 4;
        let total_entries = num_kv_layers * max_slots;
        let mut sparse_pts = Vec::with_capacity(total_entries);
        for _ in 0..total_entries {
            sparse_pts.push((
                DeviceBuffer::alloc_aligned(ctx, pt_bytes)?,
                PinnedHostBuffer::alloc_aligned(ctx, pt_bytes)?,
            ));
        }
        Ok(Self {
            cfg,
            index,
            cold_archive,
            num_kv_layers,
            max_slots,
            sparse_pts,
            active_dispatch: vec![None; total_entries],
            frozen_selected: vec![Vec::new(); total_entries],
            vram_resident: vec![vec![true; max_pages]; num_kv_layers],
            working_set_freeze_depth: 0,
        })
    }

    pub(crate) const fn config(&self) -> DcBoxConfig {
        self.cfg
    }

    /// Re-entrantly freezes (`true`) or unfreezes (`false`) `DC-Box` cold-page refresh/fetching.
    pub(crate) fn set_working_set_frozen(&mut self, frozen: bool) {
        if crate::kv::dc_box::working_set::step_freeze_depth(
            &mut self.working_set_freeze_depth,
            frozen,
        ) == 0
        {
            self.frozen_selected.iter_mut().for_each(Vec::clear);
        }
    }

    #[must_use]
    pub(crate) const fn is_working_set_frozen(&self) -> bool {
        self.working_set_freeze_depth > 0
    }

    pub(crate) fn apply_view<'a>(&'a self, view: PagedKvView<'a>, m: usize) -> PagedKvView<'a> {
        if m <= 8 {
            view.with_sparse_decode(Some(&self.active_dispatch))
        } else {
            view
        }
    }

    pub(crate) fn vram_bytes(&self) -> u64 {
        self.sparse_pts.iter().map(|(d, _)| d.len() as u64).sum()
    }

    pub(crate) fn truncate_and_clear(&mut self, valid_tokens: usize) {
        let keep_pages = valid_tokens.div_ceil(KV_PAGE_TOKENS);
        self.index.truncate_to_tokens(valid_tokens);
        self.active_dispatch.fill(None);
        for sel in &mut self.frozen_selected {
            sel.retain(|&p| p < keep_pages);
        }
    }

    pub(crate) fn clear_slot(&mut self, slot: usize) {
        if slot >= self.max_slots {
            return;
        }
        for l in 0..self.num_kv_layers {
            self.active_dispatch[l * self.max_slots + slot] = None;
            self.frozen_selected[l * self.max_slots + slot].clear();
        }
    }

    pub(crate) fn reset(&mut self) {
        self.index.reset();
        self.active_dispatch.fill(None);
        for sel in &mut self.frozen_selected {
            sel.clear();
        }
        self.working_set_freeze_depth = 0;
        for row in &mut self.vram_resident {
            row.fill(true);
        }
    }

    /// Selects active pages via `DC-Box` (`UB ∪ Midpoint`), fetches any non-VRAM cold pages via
    /// [`PreIoReadPlan`] + [`DcBoxColdArchive`], compacts the physical page table, and uploads it.
    ///
    /// While frozen (`is_working_set_frozen()`), suppresses cold-page refresh/fetches and reuses
    /// the previously selected cold working set while still permitting `<= MAX_VERIFY_M` tail pages.
    pub(crate) fn prepare_layer_slot(
        &mut self,
        list: &mut ImmediateList,
        (layer, slot, pos_start, m): (usize, usize, usize, usize),
        q_heads: &[f32],
        full_page_table: &[i32],
    ) -> Result<Option<Vec<Vec<u8>>>, EngineError> {
        let entry = layer * self.max_slots + slot;
        let total_tokens = pos_start + m;
        if !self.cfg.is_active(total_tokens) {
            self.active_dispatch[entry] = None;
            return Ok(None);
        }
        let frozen = self.is_working_set_frozen();
        let (selected, fetched) = if frozen && !self.frozen_selected[entry].is_empty() {
            (self.frozen_selected[entry].clone(), Vec::new())
        } else {
            let total_pages = total_tokens.div_ceil(KV_PAGE_TOKENS);
            let scores = self.index.score_gqa_pages(layer, q_heads, total_pages)?;
            let selected = select_pages_dual_channel(&scores, total_pages, &self.cfg);
            let fetched = if let Some(archive) = self.cold_archive.as_mut() {
                if frozen {
                    Vec::new()
                } else {
                    let reqs: Vec<ColdBlockRequest> = selected
                        .iter()
                        .map(|&p| {
                            archive.make_request(slot, ColdBlockKey::new(layer as u16, 0, p as u32))
                        })
                        .collect();
                    let vram = &self.vram_resident[layer];
                    let plan = PreIoReadPlan::build(&reqs, |k| {
                        vram.get(k.page_id as usize).copied().unwrap_or(true)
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
        let bytes = compacted.physical_page_table.len() * 4;
        h_pt.as_bytes_mut()[..bytes]
            .copy_from_slice(bytemuck::cast_slice(&compacted.physical_page_table));
        list.copy_h2d_at(d_pt, 0, h_pt, 0, bytes, None, &[])?;
        self.active_dispatch[entry] = Some(SparsePageDispatch {
            page_table_addr: d_pt.device_addr(),
            sparse_pos_start: compacted.sparse_pos_start as i32,
        });
        Ok(Some(fetched))
    }
}

/// Cumulative MoE routing and EPLB residency statistics.
#[derive(Debug, Clone, Copy, Default)]
pub struct PagedCausalMoeStats {
    /// Total routed expert evaluations across all MoE layers and tokens.
    pub total_routed: u64,
    /// Routed expert evaluations served from VRAM hot slots.
    pub vram_hits: u64,
    /// Routed expert evaluations served by the CPU cold-expert path.
    pub cpu_misses: u64,
    /// Total async/sync EPLB expert promotions performed.
    pub eplb_promotions: u64,
    /// Total `(layer, token)` MoE steps executed.
    pub total_layer_tokens: u64,
}

impl PagedCausalMoeStats {
    /// Fraction of routed expert evaluations served from VRAM.
    #[must_use]
    pub fn hit_rate(&self) -> f64 {
        if self.total_routed > 0 {
            (self.vram_hits as f64) / (self.total_routed as f64)
        } else {
            1.0
        }
    }

    /// Mean active experts per token per layer.
    #[must_use]
    pub fn mean_active_experts(&self) -> f64 {
        if self.total_layer_tokens > 0 {
            (self.total_routed as f64) / (self.total_layer_tokens as f64)
        } else {
            0.0
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) enum PagedTokenMixer {
    Gqa128 {
        kv_layer_idx: usize,
        qkv: QkvWeight,
        q_norm: DevSlice,
        k_norm: DevSlice,
        o_proj: LinearWeight,
    },
    Gqa256Gated {
        kv_layer_idx: usize,
        qkv: QkvWeight,
        gate: Option<LinearWeight>,
        q_norm: DevSlice,
        k_norm: DevSlice,
        o_proj: LinearWeight,
        gate_type: AttnGateType,
    },
    Gdn(GdnLayerWeights),
}

impl PagedTokenMixer {
    pub(crate) fn push_projection_quants(&self, out: &mut Vec<WeightQuant>) {
        match self {
            Self::Gqa128 { qkv, o_proj, .. } => out.extend([qkv.quant, o_proj.quant]),
            Self::Gqa256Gated {
                qkv, gate, o_proj, ..
            } => {
                out.push(qkv.quant);
                if let Some(g) = gate {
                    out.push(g.quant);
                }
                out.push(o_proj.quant);
            }
            Self::Gdn(g) => {
                out.push(g.qkv.quant);
                if let Some(z) = g.z {
                    out.push(z.quant);
                }
                out.push(g.out.quant);
            }
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) enum PagedChannelMixer {
    Dense {
        mlp: DenseMlpWeights,
        inter: i32,
    },
    HybridMoe {
        moe_layer_idx: usize,
        router_w: DevSlice,
        router_bias: DevSlice,
        hot_experts: HotExpertSlices,
    },
}

#[derive(Clone, Copy)]
pub(crate) struct PagedLayerWeights {
    pub(crate) attn_norm: DevSlice,
    pub(crate) token: PagedTokenMixer,
    pub(crate) mlp_norm: DevSlice,
    pub(crate) channel: PagedChannelMixer,
}

#[derive(Clone, Copy)]
pub(crate) enum PagedExecMode<'a> {
    Single {
        slot: usize,
        pos_start: usize,
        capture_aux: bool,
        record_replay: bool,
    },
    Multi {
        slots: &'a [usize],
        positions: &'a [usize],
    },
}

pub(crate) fn encode_gdn_replay_layer_ptrs(
    layers: &[PagedLayerWeights],
    num_gdn: usize,
) -> Vec<u8> {
    let mut out = Vec::with_capacity(num_gdn * GdnReplayLayerPtrs::BYTE_SIZE);
    for lw in layers {
        if let PagedTokenMixer::Gdn(g) = &lw.token {
            out.extend_from_slice(
                &GdnReplayLayerPtrs {
                    conv_w: g.conv_w.addr(),
                    a_log: g.a_log.addr(),
                    dt_bias: g.dt_bias.addr(),
                }
                .to_le_bytes(),
            );
        }
    }
    out
}

pub(crate) struct GdnSpecRollback {
    pub(crate) d_conv_snap: DeviceBuffer,
    pub(crate) d_rec_snap: DeviceBuffer,
    pub(crate) d_replay_qkv: DeviceBuffer,
    pub(crate) d_replay_a: DeviceBuffer,
    pub(crate) d_replay_b: DeviceBuffer,
    pub(crate) d_layer_ptrs: DeviceBuffer,
}

impl GdnSpecRollback {
    pub(crate) fn allocate(
        ctx: &L0Context,
        list: &mut ImmediateList,
        cfg: &ModelConfig,
        layers: &[PagedLayerWeights],
        num_gdn: usize,
    ) -> Result<Self, EngineError> {
        let (qkv, vh) = (
            cfg.gdn_qkv_dim() as usize,
            cfg.mixer.gdn_num_v_heads as usize,
        );
        let (c1, r1) = gdn_layer_state_bytes(cfg);
        Ok(Self {
            d_conv_snap: DeviceBuffer::alloc_aligned(ctx, num_gdn * c1)?,
            d_rec_snap: DeviceBuffer::alloc_aligned(ctx, num_gdn * r1)?,
            d_replay_qkv: DeviceBuffer::alloc_aligned(ctx, num_gdn * MAX_VERIFY_M * qkv * 2)?,
            d_replay_a: DeviceBuffer::alloc_aligned(ctx, num_gdn * MAX_VERIFY_M * vh * 2)?,
            d_replay_b: DeviceBuffer::alloc_aligned(ctx, num_gdn * MAX_VERIFY_M * vh * 2)?,
            d_layer_ptrs: upload_buf(ctx, list, &encode_gdn_replay_layer_ptrs(layers, num_gdn))?,
        })
    }

    pub(crate) fn vram_bytes(&self) -> u64 {
        (self.d_conv_snap.len()
            + self.d_rec_snap.len()
            + self.d_replay_qkv.len()
            + self.d_replay_a.len()
            + self.d_replay_b.len()
            + self.d_layer_ptrs.len()) as u64
    }
}

define_arena_workspace! {
    /// Named GPU scratch slices for [`PagedCausalWorkspace`] (unused features reserve 0 B).
    pub(crate) struct PagedCausalWsSlices {
        spec: PagedCausalWsSpec,
        plan: PagedCausalWsPlan,
        fields: {
            d_residual, d_norm, d_qkv, d_qkv_planar, d_attn_gate, d_q_rot, d_attn_out,
            d_gdn_qkv, d_gdn_qkv_conv, d_gdn_z, d_gdn_a, d_gdn_b, d_gdn_out,
            d_mlp_mid, d_mlp_up, d_moe_mid, d_moe_pair_out, d_y_cpu, d_router_logits,
            d_router_ids, d_router_wts, d_router_keff, d_hot_slots, d_hot_wts, d_hot_cnt,
        }
    }
}

/// Projects MoE device scratch slices out of [`PagedCausalWsSlices`].
#[must_use]
pub(crate) const fn paged_moe_scratch(s: &PagedCausalWsSlices) -> MoeDeviceScratch {
    MoeDeviceScratch {
        d_moe_mid: s.d_moe_mid,
        d_moe_pair_out: s.d_moe_pair_out,
        d_y_cpu: s.d_y_cpu,
        d_router_ids: s.d_router_ids,
        d_router_wts: s.d_router_wts,
        d_router_keff: s.d_router_keff,
        d_hot_slots: s.d_hot_slots,
        d_hot_wts: s.d_hot_wts,
        d_hot_cnt: s.d_hot_cnt,
    }
}

/// Computes exact [`PagedCausalWsSpec`] byte sizes from `(cfg, meta, max_m, flags)`.
#[must_use]
pub(crate) fn paged_causal_ws_spec(
    cfg: &ModelConfig,
    meta: &PagedPlanMeta,
    m: usize,
    flags: PagedWsFlags,
) -> PagedCausalWsSpec {
    let (h, q, qkv) = (
        cfg.hidden_size as usize,
        cfg.q_dim() as usize,
        cfg.qkv_dim() as usize,
    );
    let (gdn, moe) = (meta.num_gdn_layers > 0, meta.num_moe_layers > 0);
    let (gq, gv, gvh) = if gdn {
        (
            cfg.gdn_qkv_dim() as usize,
            cfg.gdn_v_dim() as usize,
            cfg.mixer.gdn_num_v_heads as usize,
        )
    } else {
        (0, 0, 0)
    };
    let di = usize::from(meta.has_dense_mlp) * cfg.intermediate_size as usize;
    let (mi, tk, ne) = if moe {
        (
            cfg.moe.moe_intermediate_size as usize,
            cfg.moe.num_experts_per_tok as usize,
            cfg.moe.num_experts as usize,
        )
    } else {
        (0, 0, 0)
    };
    PagedCausalWsSpec {
        d_residual: m * h * 2,
        d_norm: m * h * 2,
        d_qkv: m * qkv * 2,
        d_qkv_planar: usize::from(flags.need_qkv_planar) * m * qkv * 2,
        d_attn_gate: usize::from(meta.has_gqa256_gate) * m * q * 2,
        d_q_rot: m * q * 2,
        d_attn_out: m * q * 2,
        d_gdn_qkv: m * gq * 2,
        d_gdn_qkv_conv: m * gq * 2,
        d_gdn_z: m * gv * 2,
        d_gdn_a: m * gvh * 2,
        d_gdn_b: m * gvh * 2,
        d_gdn_out: m * gv * 2,
        d_mlp_mid: m * di * 2,
        d_mlp_up: usize::from(flags.need_mlp_up) * m * di * 2,
        d_moe_mid: m * tk * mi * 2,
        d_moe_pair_out: m * tk * h * 2,
        d_y_cpu: usize::from(moe) * m * h * 2,
        d_router_logits: m * ne * 4,
        d_router_ids: m * tk * 4,
        d_router_wts: m * tk * 4,
        d_router_keff: usize::from(moe) * m * 4,
        d_hot_slots: tk * 4,
        d_hot_wts: tk * 4,
        d_hot_cnt: usize::from(moe) * 4,
    }
}

/// Borrowed execution context shared by production [`PagedCausalTarget::run_layers`] and offline
/// [`xedeek_l0::RecordingComputeSink`] layer dispatch tests.
pub(crate) struct PagedDispatchCtx<'a> {
    pub(crate) catalog: &'a KernelCatalog,
    pub(crate) cfg: &'a ModelConfig,
    pub(crate) weight_arena: &'a mut DeviceArena,
    pub(crate) ws_arena: &'a mut DeviceArena,
    pub(crate) ws: &'a PagedCausalWsSlices,
    pub(crate) nvfp4_seq: Option<&'a DenseNvfp4SeqBuf>,
    pub(crate) rope_addrs_per_slot: [(u64, u64); MAX_VERIFY_M],
    pub(crate) kv: PagedKvView<'a>,
    pub(crate) gdn_conv_addrs: &'a [u64],
    pub(crate) gdn_rec_addrs: &'a [u64],
    pub(crate) spec_rollback: Option<&'a mut GdnSpecRollback>,
    pub(crate) moe_sc: MoeDeviceScratch,
    pub(crate) moe_top_p: f32,
    pub(crate) moe_min_k: i32,
}

impl PagedDispatchCtx<'_> {
    #[inline]
    pub(crate) fn rope_addrs_for_slot(&self, slot: usize) -> (u64, u64) {
        self.rope_addrs_per_slot
            .get(slot)
            .copied()
            .unwrap_or(self.rope_addrs_per_slot[0])
    }
}

/// Static monomorphized backend for [`super::forward::dispatch_paged_layers`].
pub(crate) trait PagedLayerBackend {
    type Sink: ComputeSink + ?Sized;

    fn compute_sink(&mut self) -> Result<&mut Self::Sink, EngineError>;

    fn capture_aux(
        &mut self,
        _catalog: &KernelCatalog,
        _layer: usize,
        _residual_addr: u64,
        _m: i32,
    ) -> Result<(), EngineError> {
        Ok(())
    }

    fn exec_moe_layer(
        &mut self,
        ctx: &mut PagedDispatchCtx<'_>,
        step: &RoutedStep<'_>,
    ) -> Result<(), EngineError>;
}

#[derive(Clone, Copy, Default)]
pub(crate) struct PagedWsFlags {
    pub(crate) need_mlp_up: bool,
    pub(crate) need_qkv_planar: bool,
    pub(crate) need_nvfp4_seq: bool,
}

pub(crate) struct PagedCausalWorkspace {
    pub(crate) d_rope_cos: DeviceBuffer,
    pub(crate) d_rope_sin: DeviceBuffer,
    pub(crate) s: PagedCausalWsSlices,
    pub(crate) moe: MoeDeviceScratch,
    pub(crate) nvfp4_seq: Option<DenseNvfp4SeqBuf>,
    pub(crate) h_embed_stage: PinnedHostBuffer,
}

impl PagedCausalWorkspace {
    pub(crate) fn allocate(
        ctx: &L0Context,
        list: &mut ImmediateList,
        cfg: &ModelConfig,
        meta: &PagedPlanMeta,
        (max_ctx, m): (usize, usize),
        flags: PagedWsFlags,
    ) -> Result<(DeviceArena, Self), EngineError> {
        let h = cfg.hidden_size as usize;
        let gdn = meta.num_gdn_layers > 0;
        let (ws_arena, s) = PagedCausalWsSlices::allocate(
            ctx,
            DeviceArena::for_device(ctx),
            paged_causal_ws_spec(cfg, meta, m, flags),
        )?;
        let rot_dim = if cfg.mixer.partial_rotary_dim > 0 {
            cfg.mixer.partial_rotary_dim as usize
        } else if cfg.head_dim == 256 && gdn {
            64
        } else {
            cfg.head_dim as usize
        };
        let (d_rope_cos, d_rope_sin) = upload_rope_tables_buf(
            ctx,
            list,
            max_ctx,
            rot_dim,
            cfg.rope_theta,
            cfg.mixer.rope_yarn,
            cfg.mixer.rope_llama3,
            cfg.mixer.rope_freqs.as_deref(),
        )?;
        let nvfp4_seq = flags
            .need_nvfp4_seq
            .then(|| DenseNvfp4SeqBuf::allocate(ctx, list, m.max(MAX_VERIFY_M)))
            .transpose()?;
        let moe_sc = paged_moe_scratch(&s);
        Ok((
            ws_arena,
            Self {
                d_rope_cos,
                d_rope_sin,
                s,
                moe: moe_sc,
                nvfp4_seq,
                h_embed_stage: PinnedHostBuffer::alloc_aligned(ctx, m * h * 2)?,
            },
        ))
    }

    pub(crate) fn extra_vram_bytes(&self) -> u64 {
        (self.d_rope_cos.len() + self.d_rope_sin.len()) as u64
            + self
                .nvfp4_seq
                .as_ref()
                .map_or(0, DenseNvfp4SeqBuf::vram_bytes)
    }
}

/// Unified [`crate::CausalTarget`] implementation driven by zero-overhead per-layer static enums
/// (`Gqa128` / `Gqa256Gated` / `Gdn` × `Dense` / `HybridMoe`) with optional `EAGLE-3` drafter.
pub struct PagedCausalTarget {
    pub(crate) model_name: String,
    pub(crate) weight_label: &'static str,
    pub(crate) hf_fingerprint: String,
    pub(crate) cfg: ModelConfig,
    pub(crate) runtime: L0Runtime,
    pub(crate) catalog: KernelCatalog,
    pub(crate) embed_tokens_f16: Vec<u8>,
    pub(crate) max_ctx: usize,
    pub(crate) prefill_chunk_m: usize,
    pub(crate) num_gdn_layers: usize,
    pub(crate) vram_cap_bytes: u64,
    pub(crate) weight_arena: DeviceArena,
    pub(crate) ws_arena: DeviceArena,
    pub(crate) final_norm: DevSlice,
    pub(crate) lm_head: LmHeadDevice,
    pub(crate) kv: PagedKvDevice,
    pub(crate) dc_box: Option<DcBoxPagedState>,
    pub(crate) nvme_cache: NvmeStateCache,
    pub(crate) eagle3: Option<Box<(Eagle3Drafter, SpecDecodeConfig)>>,
    pub(crate) eagle3_nvme: Option<NvmeStateCache>,
    pub(crate) nvme_stage: Option<PinnedHostBuffer>,
    pub(crate) last_slot_argmax: Vec<Option<(usize, i32)>>,
    pub(crate) slot_multimodal: Vec<Option<ActiveMultimodalState>>,
    pub(crate) d_gdn_conv_states: Vec<DeviceBuffer>,
    pub(crate) d_gdn_rec_states: Vec<DeviceBuffer>,
    pub(crate) spec_rollback: Option<GdnSpecRollback>,
    pub(crate) aux: AuxCaptureBuf,
    pub(crate) layers: Vec<PagedLayerWeights>,
    pub(crate) ws: PagedCausalWorkspace,
    pub(crate) moe_exec: Option<MoeExecutor>,
    pub(crate) moe_layer_indices: Vec<usize>,
    pub(crate) moe_top_p: f32,
    pub(crate) moe_min_k: i32,
    pub(crate) total_layer_tokens: u64,
    pub(crate) hot_order_path: Option<PathBuf>,
    pub(crate) vram_used_bytes: u64,
    pub(crate) load_ms: f64,
    pub(crate) last_verify_pos_start: usize,
    pub(crate) last_verify_m: usize,
    pub(crate) working_set_freeze_depth: u32,
}

#[derive(Debug, Clone, Default)]
pub(crate) struct PagedPlanMeta {
    pub(crate) num_kv_layers: usize,
    pub(crate) num_gdn_layers: usize,
    pub(crate) num_moe_layers: usize,
    pub(crate) has_dense_mlp: bool,
    pub(crate) has_gqa256_gate: bool,
    pub(crate) norm_add_one: bool,
}

fn lower_token_mixer(
    idx: usize,
    partial_rot: u32,
    tm: &TokenMixerSpec,
    cfg: &mut ModelConfig,
    meta: &mut PagedPlanMeta,
) -> Result<(), EngineError> {
    match *tm {
        TokenMixerSpec::Gqa {
            n_heads,
            n_kv_heads,
            head_dim: hd @ (128 | 256),
            qk_norm,
            attn_bias,
            has_o_bias,
            output_gate,
            interleaved_q_gate,
            window: AttnWindow::Full | AttnWindow::Sliding(_),
            sinks: false,
            qsa_indexer: false,
            kv_source_layer: None,
        } => {
            if hd == 128 && partial_rot != 0 && partial_rot != 128 {
                return Err(EngineError::InvalidInput(format!(
                    "GQA-128 requires full rotary (got {partial_rot})"
                )));
            }
            meta.has_gqa256_gate |= hd == 256 && interleaved_q_gate;
            if meta.num_kv_layers == 0 {
                (
                    cfg.num_attention_heads,
                    cfg.num_key_value_heads,
                    cfg.head_dim,
                ) = (n_heads, n_kv_heads, hd);
                (cfg.mixer.has_qk_norm, cfg.mixer.attn_gate_type) = (qk_norm, output_gate);
                cfg.mixer.attn_bias = AttnBias::from_flags(attn_bias, has_o_bias);
            } else if (n_heads, n_kv_heads, hd)
                != (
                    cfg.num_attention_heads,
                    cfg.num_key_value_heads,
                    cfg.head_dim,
                )
            {
                return Err(EngineError::InvalidInput(format!(
                    "layer {idx} GQA shape mismatch"
                )));
            }
            meta.num_kv_layers += 1;
        }
        TokenMixerSpec::Gdn {
            n_k_heads,
            n_v_heads,
            head_dim: 128,
            conv_k: 4,
            gate_type,
        } => {
            if meta.num_gdn_layers == 0 {
                (
                    cfg.mixer.gdn_num_k_heads,
                    cfg.mixer.gdn_num_v_heads,
                    cfg.mixer.gdn_head_dim,
                    cfg.mixer.gdn_conv_k,
                    cfg.mixer.gdn_gate_type,
                ) = (n_k_heads, n_v_heads, 128, 4, gate_type);
            } else if (n_k_heads, n_v_heads)
                != (cfg.mixer.gdn_num_k_heads, cfg.mixer.gdn_num_v_heads)
            {
                return Err(EngineError::InvalidInput(format!(
                    "layer {idx} GDN heads mismatch"
                )));
            }
            meta.num_gdn_layers += 1;
        }
        ref other => {
            return Err(EngineError::InvalidInput(format!(
                "unsupported layer {idx} token mixer {other:?}"
            )))
        }
    }
    Ok(())
}

fn lower_channel_mixer(
    idx: usize,
    cm: &ChannelMixerSpec,
    cfg: &mut ModelConfig,
    meta: &mut PagedPlanMeta,
) -> Result<(), EngineError> {
    match *cm {
        ChannelMixerSpec::DenseMlp {
            intermediate_size,
            bias: false,
        } => {
            meta.has_dense_mlp = true;
            cfg.intermediate_size = cfg.intermediate_size.max(intermediate_size);
        }
        ChannelMixerSpec::SparseMoe {
            num_experts,
            top_k,
            moe_intermediate_size,
            norm_topk_prob,
            route_scale,
            swiglu_gate_cap,
            swiglu_up_cap,
            tied_expert_layer: None,
            ..
        } => {
            if meta.num_moe_layers == 0 {
                (
                    cfg.moe.num_experts,
                    cfg.moe.num_experts_per_tok,
                    cfg.moe.moe_intermediate_size,
                ) = (num_experts, top_k, moe_intermediate_size);
                (
                    cfg.moe.norm_topk_prob,
                    cfg.moe.route_scale,
                    cfg.moe.swiglu_gate_cap,
                    cfg.moe.swiglu_up_cap,
                ) = (norm_topk_prob, route_scale, swiglu_gate_cap, swiglu_up_cap);
            } else if (num_experts, top_k, moe_intermediate_size)
                != (
                    cfg.moe.num_experts,
                    cfg.moe.num_experts_per_tok,
                    cfg.moe.moe_intermediate_size,
                )
            {
                return Err(EngineError::InvalidInput(format!(
                    "layer {idx} SparseMoe shape mismatch"
                )));
            }
            meta.num_moe_layers += 1;
        }
        ref other => {
            return Err(EngineError::InvalidInput(format!(
                "unsupported layer {idx} channel mixer {other:?}"
            )));
        }
    }
    Ok(())
}

/// Validates and lowers a Tier-1 [`ModelPlan`] into [`ModelConfig`] + [`PagedPlanMeta`].
pub(crate) fn plan_to_paged_config(
    plan: &ModelPlan,
) -> Result<(ModelConfig, PagedPlanMeta), EngineError> {
    plan.validate()?;
    if !matches!(plan.schedule, ScheduleSpec::Linear)
        || !matches!(plan.residual, ResidualSpec::Standard)
    {
        return Err(EngineError::InvalidInput(
            "PagedCausalTarget requires Linear + Standard residual".into(),
        ));
    }
    let mut cfg = ModelConfig {
        num_hidden_layers: plan.layers.len() as u32,
        hidden_size: plan.dims.hidden_size,
        vocab_size: plan.dims.vocab_size,
        active_lm_head_vocab: plan.dims.active_vocab_size,
        max_position_embeddings: plan.dims.max_position_embeddings,
        rms_norm_eps: plan.dims.rms_norm_eps,
        tie_word_embeddings: plan.dims.tie_word_embeddings,
        rope_theta: plan.rope.theta,
        mixer: TokenMixerConfig {
            rope_yarn: plan.rope.yarn,
            rope_llama3: plan.rope.llama3,
            rope_freqs: plan.rope.freqs,
            rope_interleave: plan.rope.interleave,
            partial_rotary_dim: plan.rope.partial_rotary_dim,
            mrope_section: plan.rope.mrope_section,
            mrope_interleaved: plan.rope.mrope_interleaved,
            ..TokenMixerConfig::default()
        },
        ..ModelConfig::default()
    };
    let mut meta = PagedPlanMeta {
        norm_add_one: plan.dims.norm_add_one,
        ..Default::default()
    };
    for (idx, layer) in plan.layers.iter().enumerate() {
        lower_token_mixer(
            idx,
            plan.rope.partial_rotary_dim,
            &layer.token_mixer,
            &mut cfg,
            &mut meta,
        )?;
        lower_channel_mixer(idx, &layer.channel_mixer, &mut cfg, &mut meta)?;
    }
    if meta.num_kv_layers == 0 {
        return Err(EngineError::InvalidInput(
            "PagedCausalTarget requires at least one GQA layer".into(),
        ));
    }
    if !meta.has_dense_mlp {
        cfg.intermediate_size = cfg.moe.moe_intermediate_size;
    }
    cfg.family = if meta.num_gdn_layers > 0 {
        cfg.mixer.full_attn_stride = (plan.layers.len() / meta.num_kv_layers).max(1) as u32;
        ModelFamily::Qwen38Dense
    } else if meta.num_moe_layers > 0 {
        ModelFamily::HybridMoe
    } else {
        ModelFamily::Qwen3Dense
    };
    cfg.normalize_active_vocab();
    Ok((cfg, meta))
}

#[cfg(test)]
mod tests {
    use xedeek_core::arch::{
        AttnWindow, ChannelMixerSpec, CoreDims, LayerPlan, ModelPlan, ModelQuantSpec, ResidualSpec,
        RopeSpec, ScheduleSpec, TensorNamingSpec, TokenMixerSpec,
    };
    use xedeek_core::{AttnGateType, ModelFamily, TensorDType};
    use xedeek_l0::GdnReplayLayerPtrs;

    use super::*;

    fn gqa_tm(hd: u32, qk_norm: bool) -> TokenMixerSpec {
        let gate = if hd == 256 {
            AttnGateType::Swish
        } else {
            AttnGateType::None
        };
        TokenMixerSpec::Gqa {
            n_heads: 16,
            n_kv_heads: 4,
            head_dim: hd,
            qk_norm,
            attn_bias: false,
            has_o_bias: false,
            output_gate: gate,
            interleaved_q_gate: hd == 256,
            window: AttnWindow::Full,
            sinks: false,
            qsa_indexer: false,
            kv_source_layer: None,
        }
    }

    fn mk_plan(
        layers: Vec<(TokenMixerSpec, ChannelMixerSpec)>,
        residual: ResidualSpec,
        norm_add_one: bool,
    ) -> ModelPlan {
        ModelPlan {
            dims: CoreDims {
                hidden_size: 2048,
                norm_add_one,
                ..Default::default()
            },
            rope: RopeSpec::default(),
            residual,
            schedule: ScheduleSpec::Linear,
            layers: layers
                .into_iter()
                .enumerate()
                .map(|(i, (token_mixer, channel_mixer))| LayerPlan {
                    layer_idx: i as u32,
                    token_mixer,
                    channel_mixer,
                })
                .collect(),
            ple_layers: vec![],
            sconv_taps: 0,
            mtp: xedeek_core::MtpConfig::default(),
            logit_softcap: None,
            quant: ModelQuantSpec::default(),
            tensor_map: TensorNamingSpec::default(),
        }
    }

    #[test]
    fn lowers_dense_gdn_and_moe_plans_and_rejects_unsupported_ops() {
        let dense_cm = |inter| ChannelMixerSpec::DenseMlp {
            intermediate_size: inter,
            bias: false,
        };
        let (cfg, meta) = plan_to_paged_config(&mk_plan(
            vec![
                (gqa_tm(128, true), dense_cm(4096)),
                (gqa_tm(128, false), dense_cm(6144)),
            ],
            ResidualSpec::Standard,
            false,
        ))
        .unwrap();
        assert_eq!(
            (cfg.family, cfg.intermediate_size, meta.num_kv_layers),
            (ModelFamily::Qwen3Dense, 6144, 2)
        );

        let gdn_tm = TokenMixerSpec::Gdn {
            n_k_heads: 16,
            n_v_heads: 32,
            head_dim: 128,
            conv_k: 4,
            gate_type: AttnGateType::Swish,
        };
        let (q38, q38m) = plan_to_paged_config(&mk_plan(
            vec![
                (gdn_tm, dense_cm(4096)),
                (gqa_tm(256, true), dense_cm(4096)),
            ],
            ResidualSpec::Standard,
            true,
        ))
        .unwrap();
        assert_eq!(
            (
                q38.family,
                q38m.num_kv_layers,
                q38m.num_gdn_layers,
                q38m.norm_add_one,
                q38m.has_gqa256_gate
            ),
            (ModelFamily::Qwen38Dense, 1, 1, true, true)
        );

        let moe_cm = ChannelMixerSpec::SparseMoe {
            num_experts: 128,
            top_k: 8,
            moe_intermediate_size: 768,
            gu_dtype: TensorDType::W4A16G128,
            dn_dtype: TensorDType::W4A16G128,
            norm_topk_prob: true,
            route_scale: 1.0,
            swiglu_gate_cap: 0.0,
            swiglu_up_cap: 0.0,
            tied_expert_layer: None,
        };
        let (mc, mm) = plan_to_paged_config(&mk_plan(
            vec![(gqa_tm(128, true), moe_cm)],
            ResidualSpec::Standard,
            false,
        ))
        .unwrap();
        assert_eq!((mc.family, mm.num_moe_layers), (ModelFamily::HybridMoe, 1));

        assert!(plan_to_paged_config(&mk_plan(
            vec![(gqa_tm(64, false), dense_cm(4096))],
            ResidualSpec::Standard,
            false
        ))
        .is_err());
        assert!(plan_to_paged_config(&mk_plan(
            vec![(gqa_tm(128, false), dense_cm(4096))],
            ResidualSpec::AttnRes { block_size: 2 },
            false
        ))
        .is_err());
    }

    #[test]
    fn gdn_slot_state_sizing_and_replay_table_encode() {
        assert_eq!(
            (
                PagedCausalOptions::default().max_batch_size,
                MAX_GDN_BATCH_SIZE
            ),
            (1, 4)
        );
        let (conv_b, rec_b) = crate::gdn::gdn_slot_state_bytes(48, 10_240, 48, 128);
        assert_eq!(
            (conv_b * MAX_GDN_BATCH_SIZE, rec_b * MAX_GDN_BATCH_SIZE),
            (15_728_640, 603_979_776)
        );

        let lin = |quant| LinearWeight {
            quant,
            ..Default::default()
        };
        let addr = DevSlice::from_raw_test_addr;
        let wrap = |token| PagedLayerWeights {
            attn_norm: DevSlice::null(),
            mlp_norm: DevSlice::null(),
            token,
            channel: PagedChannelMixer::Dense {
                mlp: DenseMlpWeights::default(),
                inter: 0,
            },
        };
        let gdn_l = wrap(PagedTokenMixer::Gdn(GdnLayerWeights {
            qkv: lin(WeightQuant::W4A16G128),
            z: Some(lin(WeightQuant::W4A16G128)),
            out: lin(WeightQuant::Nvfp4G16),
            conv_w: addr(0x1111_0000),
            a_log: addr(0x2222_0000),
            dt_bias: addr(0x3333_0000),
            ..Default::default()
        }));
        let full_l = wrap(PagedTokenMixer::Gqa256Gated {
            kv_layer_idx: 0,
            qkv: QkvWeight {
                quant: WeightQuant::F16,
                ..Default::default()
            },
            gate: Some(lin(WeightQuant::W4A16G128)),
            q_norm: DevSlice::null(),
            k_norm: DevSlice::null(),
            o_proj: lin(WeightQuant::W4A16G128),
            gate_type: AttnGateType::Swish,
        });
        let (mut q0, mut q1) = (Vec::new(), Vec::new());
        gdn_l.token.push_projection_quants(&mut q0);
        full_l.token.push_projection_quants(&mut q1);
        assert_eq!(
            q0,
            [
                WeightQuant::W4A16G128,
                WeightQuant::W4A16G128,
                WeightQuant::Nvfp4G16
            ]
        );
        assert_eq!(
            q1,
            [
                WeightQuant::F16,
                WeightQuant::W4A16G128,
                WeightQuant::W4A16G128
            ]
        );
        assert_eq!(
            encode_gdn_replay_layer_ptrs(&[gdn_l, full_l], 1),
            GdnReplayLayerPtrs {
                conv_w: 0x1111_0000,
                a_log: 0x2222_0000,
                dt_bias: 0x3333_0000
            }
            .to_le_bytes()
        );
    }
}
