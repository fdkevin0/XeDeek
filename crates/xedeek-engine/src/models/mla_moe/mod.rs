//! Unified Multi-Head Latent Attention (MLA) Sparse MoE runner (`GLM-4.7-Flash`, `DeepSeek-V3 / R1`).

mod forward;
mod loader;

use std::path::PathBuf;

use xedeek_core::ModelConfig;
use xedeek_l0::{DeviceArena, DeviceBuffer, KernelCatalog, L0Runtime, PinnedHostBuffer};
use xedeek_runtime::telemetry::ModelRuntimeInfo;

use crate::arena_upload::define_arena_workspace;
use crate::causal_target::{CausalTarget, DevSlice, PrefixRestore};
use crate::kv::dc_box::working_set::step_freeze_depth;
use crate::kv::dc_box::{
    select_pages_dual_channel, ColdBlockKey, ColdBlockRequest, DcBoxColdArchive, DcBoxConfig,
    DcBoxIndex, DcBoxPageGeometry, PreIoReadPlan,
};
use crate::kv::nvme_cache::{
    l1_lcp_prefix_len, restore_arena_segments, save_device_segments, NvmeStateCache, SegmentSrc,
    DEFAULT_NVME_CACHE_DISK_GB, DEFAULT_NVME_CACHE_TTL_HOURS,
};
use crate::kv::tiered::qsa_cold_pool::validate_zero_host_spill_dir;
use crate::kv::KV_PAGE_TOKENS;
use crate::linear_dispatch::LinearWeight;
use crate::lm_head::LmHeadDevice;
use crate::models::causal::run_prefill_chunks;
use crate::moe::{HotExpertSlices, MoeDeviceScratch, MoeExecutor, MoePass};
use crate::policy::DEFAULT_VRAM_HEADROOM_BYTES;
use crate::telemetry::op_profiler::{OpClass, NUM_OP_CLASSES};
use crate::EngineError;

/// Compressed MLA KV latent rank (`512`).
pub const MLA_KV_LORA_RANK: usize = 512;
/// Compressed MLA RoPE head dimension (`64`).
pub const MLA_ROPE_DIM: usize = 64;
/// Compressed MLA `Q8_0_G32` groups per token (`512 / 32 = 16`).
pub const MLA_KV_GROUPS: usize = MLA_KV_LORA_RANK / 32;
/// Total compressed KV bytes per token per layer (`512 + 32 + 128 = 672 B`).
pub const MLA_KV_BYTES_PER_TOK_LAYER: usize = 672;
pub(crate) const MLA_MAX_SPLITS: usize = 64;

/// Configuration options for loading a Unified MLA (`GLM-4.7-Flash`, `DeepSeek-V3`) runner.
#[derive(Debug, Clone)]
pub struct MlaLoadOptions {
    /// Directory or `.zebin_pack` file containing compiled ESIMD kernels.
    pub kernels_dir: PathBuf,
    /// Maximum sequence length in tokens (clamped to `config.max_position_embeddings`).
    pub max_ctx: usize,
    /// Maximum prompt tokens processed per prefill chunk (`1..=256`).
    pub prefill_chunk_m: usize,
    /// Hot experts pinned in VRAM per MoE layer (`None` = auto-fit within VRAM budget).
    pub hot_experts_per_layer: Option<usize>,
    /// CPU worker threads for cold MoE evaluation (`0` = auto-detect physical cores).
    pub cpu_threads: usize,
    /// Explicit VRAM budget cap in bytes (`None` = auto-probe / default A770 cap).
    pub vram_cap_bytes: Option<u64>,
    /// Safety headroom subtracted from probed VRAM when `vram_cap_bytes` is `None`.
    pub vram_headroom_bytes: usize,
    /// Enable async BCS TinyLFU hot/cold expert promotion during decode.
    pub enable_eplb: bool,
    /// Optional L2 NVMe SSD persistent prefix cache directory (`None` disables L2 NVMe).
    pub kv_cache_dir: Option<PathBuf>,
    /// Maximum L2 NVMe SSD prefix cache disk usage in GiB.
    pub kv_cache_disk_gb: f64,
    /// Sliding TTL in hours for L2 NVMe prefix cache entries (`<= 0.0` disables expiry).
    pub kv_cache_ttl_hours: f64,
    /// Optional opt-in `DC-Box` absorbed MLA cold-page pruning configuration (`None` = exact).
    pub dc_box: Option<DcBoxConfig>,
    /// Zero-Host-USM direct-to-NVMe cold KV spilling mode (`0 B` Host-USM KV; requires `kv_cache_dir`).
    pub zero_host_kv: bool,
}

impl Default for MlaLoadOptions {
    fn default() -> Self {
        Self {
            kernels_dir: xedeek_l0::resolve_kernels_path(),
            max_ctx: 16_384,
            prefill_chunk_m: 256,
            hot_experts_per_layer: None,
            cpu_threads: 0,
            vram_cap_bytes: None,
            vram_headroom_bytes: DEFAULT_VRAM_HEADROOM_BYTES,
            enable_eplb: true,
            kv_cache_dir: None,
            kv_cache_disk_gb: DEFAULT_NVME_CACHE_DISK_GB,
            kv_cache_ttl_hours: DEFAULT_NVME_CACHE_TTL_HOURS,
            dc_box: None,
            zero_host_kv: false,
        }
    }
}

/// Validated VRAM hot window and direct NVMe cold-archive plan for [`MlaMoeTarget`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct MlaKvPlan {
    pub(crate) zero_host_kv: bool,
    pub(crate) vram_kv_tokens: usize,
    pub(crate) host_usm_kv_bytes: usize,
    pub(crate) dc_box: Option<DcBoxConfig>,
}

/// Validates `opts.zero_host_kv` and derives the bounded VRAM KV window for [`MlaMoeTarget`].
pub(crate) fn plan_mla_kv(opts: &MlaLoadOptions, max_ctx: usize) -> Result<MlaKvPlan, EngineError> {
    if !opts.zero_host_kv {
        if let Some(dc_cfg) = opts.dc_box {
            dc_cfg.validate()?;
        }
        return Ok(MlaKvPlan {
            zero_host_kv: false,
            vram_kv_tokens: max_ctx,
            host_usm_kv_bytes: 0,
            dc_box: opts.dc_box,
        });
    }
    let _ = validate_zero_host_spill_dir(opts.kv_cache_dir.as_deref())?;
    let dc_cfg = opts.dc_box.unwrap_or_default();
    dc_cfg.validate()?;
    let min_hot_pages = dc_cfg.sink_pages.saturating_add(dc_cfg.local_window_pages);
    let target_hot_pages = dc_cfg.max_selected_pages().max(min_hot_pages).max(1);
    let vram_kv_tokens = (target_hot_pages * KV_PAGE_TOKENS)
        .min(max_ctx)
        .max(KV_PAGE_TOKENS.min(max_ctx));
    Ok(MlaKvPlan {
        zero_host_kv: true,
        vram_kv_tokens,
        host_usm_kv_bytes: 0,
        dc_box: Some(dc_cfg),
    })
}

/// Result of one absorbed MLA `DC-Box` cold-page selection and `DirectBlockIo` fetch step.
#[derive(Debug, Clone)]
pub struct MlaDcBoxSelection {
    /// Selected logical page indices (`L0 ∪ top_k_ub ∪ top_k_mid ∪ L1_hot`).
    pub selected_pages: Vec<usize>,
    /// Verified cold page payloads fetched via `PreIoReadPlan` + `DirectBlockIo`.
    pub fetched_cold_pages: Vec<Vec<u8>>,
}

/// Opt-in absorbed MLA `DC-Box` cold-page selector and `DirectBlockIo` archive controller.
pub(crate) struct MlaDcBoxState {
    cfg: DcBoxConfig,
    zero_host_kv: bool,
    vram_hot_pages: usize,
    host_usm_kv_bytes: usize,
    pub(crate) index: DcBoxIndex,
    pub(crate) cold_archive: Option<DcBoxColdArchive>,
    active_sparse_pos: Vec<Option<usize>>,
    frozen_selected: Vec<Vec<usize>>,
    pub(crate) vram_resident: Vec<Vec<bool>>,
    working_set_freeze_depth: u32,
}

impl MlaDcBoxState {
    pub(crate) const fn config(&self) -> DcBoxConfig {
        self.cfg
    }

    pub(crate) fn set_working_set_frozen(&mut self, frozen: bool) {
        if step_freeze_depth(&mut self.working_set_freeze_depth, frozen) == 0 {
            for sel in &mut self.frozen_selected {
                sel.clear();
            }
        }
    }

    pub(crate) const fn is_working_set_frozen(&self) -> bool {
        self.working_set_freeze_depth > 0
    }

    pub(crate) const fn is_zero_host_kv(&self) -> bool {
        self.zero_host_kv
    }

    pub(crate) const fn vram_hot_pages(&self) -> usize {
        self.vram_hot_pages
    }

    pub(crate) const fn host_usm_kv_bytes(&self) -> usize {
        self.host_usm_kv_bytes
    }

    pub(crate) fn active_sparse_pos(&self) -> &[Option<usize>] {
        &self.active_sparse_pos
    }

    pub(crate) fn new_with_mode(
        cfg: DcBoxConfig,
        num_layers: usize,
        max_ctx: usize,
        spill_root: Option<&std::path::Path>,
        zero_host_kv: bool,
    ) -> Result<Self, EngineError> {
        cfg.validate()?;
        if zero_host_kv {
            let _ = validate_zero_host_spill_dir(spill_root)?;
        }
        let max_pages = max_ctx.div_ceil(KV_PAGE_TOKENS);
        let index = DcBoxIndex::new_mla(num_layers, max_pages)?;
        let cold_archive = spill_root
            .map(|r| DcBoxColdArchive::new_temp(r, DcBoxPageGeometry::MlaAbsorbed, max_pages))
            .transpose()?;
        let vram_hot_pages = if zero_host_kv {
            cfg.max_selected_pages().min(max_pages).max(1)
        } else {
            max_pages
        };
        Ok(Self {
            cfg,
            zero_host_kv,
            vram_hot_pages,
            host_usm_kv_bytes: 0,
            index,
            cold_archive,
            active_sparse_pos: vec![None; num_layers],
            frozen_selected: vec![Vec::new(); num_layers],
            vram_resident: vec![vec![true; max_pages]; num_layers],
            working_set_freeze_depth: 0,
        })
    }

    /// Spills one absorbed MLA page `[c_kv_i8, c_kv_sc, k_pe_f16]` directly to `DirectBlockIo`
    /// NVMe storage via [`DcBoxColdArchive`] and marks the page non-VRAM-resident (`0 B` Host-USM).
    pub(crate) fn spill_cold_page_direct(
        &mut self,
        layer: usize,
        page: usize,
        planes: [&[u8]; 3],
    ) -> Result<(), EngineError> {
        let Some(resident_row) = self.vram_resident.get_mut(layer) else {
            return Err(EngineError::InvalidKvPlan(
                "MLA cold spill layer index out of bounds",
            ));
        };
        if page >= resident_row.len() {
            return Err(EngineError::InvalidKvPlan(
                "MLA cold spill page index out of bounds",
            ));
        }
        let archive = self
            .cold_archive
            .as_mut()
            .ok_or(EngineError::InvalidKvPlan(
                "MLA direct cold spill requires an active DcBoxColdArchive spill directory",
            ))?;
        archive.write_mla_page(ColdBlockKey::new(layer as u16, 0, page as u32), planes)?;
        resident_row[page] = false;
        Ok(())
    }

    pub(crate) fn reset(&mut self) {
        self.index.reset();
        self.active_sparse_pos.fill(None);
        for sel in &mut self.frozen_selected {
            sel.clear();
        }
        self.working_set_freeze_depth = 0;
        for row in &mut self.vram_resident {
            row.fill(true);
        }
    }

    /// Selects absorbed MLA pages via `DC-Box`, fetches any cold pages via `PreIoReadPlan` +
    /// `DirectBlockIo`, and updates `active_sparse_pos[layer]`.
    ///
    /// While frozen (`is_working_set_frozen()`), suppresses cold-page refresh/NVMe fetches and
    /// preserves the active `L4` selection across speculative draft/verify rounds.
    pub(crate) fn plan_layer_decode(
        &mut self,
        layer: usize,
        pos_start: usize,
        m: usize,
        q_nope_abs: &[f32],
        q_pe: &[f32],
    ) -> Result<Option<MlaDcBoxSelection>, EngineError> {
        let total_tokens = pos_start + m;
        if !self.cfg.is_active(total_tokens) {
            self.active_sparse_pos[layer] = None;
            return Ok(None);
        }
        let frozen = self.is_working_set_frozen();
        let (selected_pages, fetched_cold_pages) = if frozen
            && !self.frozen_selected[layer].is_empty()
        {
            (self.frozen_selected[layer].clone(), Vec::new())
        } else {
            let total_pages = total_tokens.div_ceil(KV_PAGE_TOKENS);
            let scores = self
                .index
                .score_mla_pages(layer, q_nope_abs, q_pe, total_pages)?;
            let selected_pages = select_pages_dual_channel(&scores, total_pages, &self.cfg);
            let fetched_cold_pages = if let Some(archive) = self.cold_archive.as_mut() {
                if frozen {
                    Vec::new()
                } else {
                    let reqs: Vec<ColdBlockRequest> = selected_pages
                        .iter()
                        .map(|&p| {
                            archive.make_request(0, ColdBlockKey::new(layer as u16, 0, p as u32))
                        })
                        .collect();
                    let resident = &self.vram_resident[layer];
                    let plan = PreIoReadPlan::build(&reqs, |k| {
                        resident.get(k.page_id as usize).copied().unwrap_or(true)
                    });
                    archive.fetch_plan(&plan)?
                }
            } else {
                Vec::new()
            };
            if frozen {
                self.frozen_selected[layer].clone_from(&selected_pages);
            }
            (selected_pages, fetched_cold_pages)
        };
        let first_active = pos_start / KV_PAGE_TOKENS;
        let prefix_count = selected_pages.iter().filter(|&&p| p < first_active).count();
        self.active_sparse_pos[layer] =
            Some(prefix_count * KV_PAGE_TOKENS + (pos_start % KV_PAGE_TOKENS));
        Ok(Some(MlaDcBoxSelection {
            selected_pages,
            fetched_cold_pages,
        }))
    }
}

define_arena_workspace! {
    /// Per-layer latent KV cache slices inside `kv_arena`.
    pub(crate) struct MlaKvLayerSlices {
        spec: MlaKvLayerSpec,
        plan: MlaKvLayerPlan,
        fields: { kv_c_i8, kv_c_sc, kv_k_pe }
    }
}

define_arena_workspace! {
    /// Named GPU scratch slices for [`MlaWorkspace`].
    pub(crate) struct MlaWsSlices {
        spec: MlaWsSpec,
        plan: MlaWsPlan,
        fields: {
            d_residual, d_norm, d_q_a, d_q_a_norm, d_q_b, d_kv_a, d_q_abs, d_o_latent,
            d_o_h, d_proj_tmp, d_mlp_gate, d_mlp_up, d_part_o, d_part_m, d_part_l,
            d_router_ids, d_router_wts, d_router_keff, d_hot_slots, d_hot_wts, d_hot_cnt,
            d_moe_mid, d_moe_pair_out, d_y_cpu
        }
    }
}

pub(crate) const fn mla_moe_scratch(ws: &MlaWsSlices) -> MoeDeviceScratch {
    MoeDeviceScratch {
        d_moe_mid: ws.d_moe_mid,
        d_moe_pair_out: ws.d_moe_pair_out,
        d_y_cpu: ws.d_y_cpu,
        d_router_ids: ws.d_router_ids,
        d_router_wts: ws.d_router_wts,
        d_router_keff: ws.d_router_keff,
        d_hot_slots: ws.d_hot_slots,
        d_hot_wts: ws.d_hot_wts,
        d_hot_cnt: ws.d_hot_cnt,
    }
}

pub(crate) fn mla_ws_spec(cfg: &ModelConfig, m: usize) -> MlaWsSpec {
    let (h, q_l, kv_l, nh) = (
        cfg.hidden_size as usize,
        cfg.mixer.q_lora_rank as usize,
        cfg.mixer.kv_lora_rank as usize,
        cfg.num_attention_heads as usize,
    );
    let (d_qk, d_v, moe_i, tk) = (
        cfg.mixer.qk_nope_head_dim as usize + MLA_ROPE_DIM,
        cfg.mixer.v_head_dim as usize,
        cfg.moe.moe_intermediate_size as usize,
        cfg.moe.num_experts_per_tok as usize,
    );
    let max_mlp = (cfg.intermediate_size as usize)
        .max(cfg.moe.shared_inter as usize)
        .max(moe_i);
    MlaWsSpec {
        d_residual: m * h * 2,
        d_norm: m * h * 2,
        d_q_a: m * q_l * 2,
        d_q_a_norm: m * q_l * 2,
        d_q_b: m * nh * d_qk * 2,
        d_kv_a: m * (kv_l + MLA_ROPE_DIM) * 2,
        d_q_abs: m * nh * kv_l * 2,
        d_o_latent: m * nh * kv_l * 2,
        d_o_h: m * nh * d_v * 2,
        d_proj_tmp: m * h * 2,
        d_mlp_gate: m * max_mlp * 2,
        d_mlp_up: m * max_mlp * 2,
        d_part_o: nh * MLA_MAX_SPLITS * kv_l * 4,
        d_part_m: nh * MLA_MAX_SPLITS * 4,
        d_part_l: nh * MLA_MAX_SPLITS * 4,
        d_router_ids: m * tk * 4,
        d_router_wts: m * tk * 4,
        d_router_keff: m * 4,
        d_hot_slots: tk.max(16) * 4,
        d_hot_wts: tk.max(16) * 4,
        d_hot_cnt: 16,
        d_moe_mid: m * tk * moe_i * 2,
        d_moe_pair_out: m * tk * h * 2,
        d_y_cpu: m * h * 2,
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct MlaMlpWeights {
    pub(crate) gate: LinearWeight,
    pub(crate) up: LinearWeight,
    pub(crate) down: LinearWeight,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct MlaMoeFfnWeights {
    pub(crate) moe_layer_idx: usize,
    pub(crate) router_w: DevSlice,
    pub(crate) router_e_bias: DevSlice,
    pub(crate) hot: HotExpertSlices,
    pub(crate) shared_mlp: Option<MlaMlpWeights>,
}

#[derive(Debug, Clone, Copy)]
#[expect(
    clippy::large_enum_variant,
    reason = "Copy layer descriptor stored once per layer; nearly all layers are Moe"
)]
pub(crate) enum MlaChannelMixer {
    Dense(MlaMlpWeights),
    Moe(MlaMoeFfnWeights),
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct MlaLayerWeights {
    pub(crate) in_norm: DevSlice,
    pub(crate) q_a_proj: LinearWeight,
    pub(crate) q_a_norm: DevSlice,
    pub(crate) q_b_proj: LinearWeight,
    pub(crate) kv_a_proj: LinearWeight,
    pub(crate) qkv_a_fused: bool,
    pub(crate) kv_a_norm: DevSlice,
    pub(crate) kv_b_proj: LinearWeight,
    pub(crate) w_uk_t_q8: DevSlice,
    pub(crate) w_uk_t_sc: DevSlice,
    pub(crate) o_proj: LinearWeight,
    pub(crate) post_norm: DevSlice,
    pub(crate) kv: MlaKvLayerSlices,
    pub(crate) ffn: MlaChannelMixer,
}

fn mla_kv_segments(layers: &[MlaLayerWeights], n_tok: usize) -> Vec<(DevSlice, usize)> {
    let (c_i8_l, c_sc_l, k_pe_l) = (
        n_tok * MLA_KV_LORA_RANK,
        n_tok * MLA_KV_GROUPS * 2,
        n_tok * MLA_ROPE_DIM * 2,
    );
    layers
        .iter()
        .flat_map(|lw| {
            [
                (lw.kv.kv_c_i8, c_i8_l),
                (lw.kv.kv_c_sc, c_sc_l),
                (lw.kv.kv_k_pe, k_pe_l),
            ]
        })
        .collect()
}

/// Unified Multi-Head Latent Attention (MLA) Sparse MoE target (`GLM-4.7-Flash`, `DeepSeek-V3`).
pub struct MlaMoeTarget {
    pub(crate) cfg: ModelConfig,
    pub(crate) model_name: String,
    pub(crate) max_ctx: usize,
    pub(crate) vram_kv_tokens: usize,
    pub(crate) zero_host_kv: bool,
    pub(crate) prefill_chunk_m: usize,
    pub(crate) load_ms: f64,
    pub(crate) vram_used_bytes: u64,
    pub(crate) vram_cap_bytes: u64,
    pub(crate) runtime: L0Runtime,
    pub(crate) catalog: KernelCatalog,
    pub(crate) weight_arena: DeviceArena,
    pub(crate) kv_arena: DeviceArena,
    pub(crate) ws_arena: DeviceArena,
    pub(crate) embed_tokens_f16: Vec<u8>,
    pub(crate) layers: Vec<MlaLayerWeights>,
    pub(crate) final_norm: DevSlice,
    pub(crate) lm_head: LmHeadDevice,
    pub(crate) moe_exec: MoeExecutor,
    pub(crate) ws: MlaWsSlices,
    pub(crate) rope_bufs: [DeviceBuffer; 2],
    pub(crate) h_embed_stage: PinnedHostBuffer,
    pub(crate) h_nvme_stage: PinnedHostBuffer,
    pub(crate) cached_tokens: Vec<i32>,
    pub(crate) nvme_cache: NvmeStateCache,
    pub(crate) dc_box: Option<MlaDcBoxState>,
    pub(crate) working_set_freeze_depth: u32,
}

impl MlaMoeTarget {
    /// Re-entrantly freezes (`true`) or unfreezes (`false`) MLA `DC-Box` `L4` working-set refreshes.
    pub fn set_working_set_frozen(&mut self, frozen: bool) {
        step_freeze_depth(&mut self.working_set_freeze_depth, frozen);
        if let Some(dc) = self.dc_box.as_mut() {
            dc.set_working_set_frozen(frozen);
        }
    }

    /// Returns the current re-entrant `L4` working-set freeze depth (`0` = unfrozen).
    #[must_use]
    pub const fn working_set_freeze_depth(&self) -> u32 {
        self.working_set_freeze_depth
    }

    /// Returns the active opt-in `DC-Box` configuration (`None` = exact full attention).
    #[must_use]
    pub fn dc_box_config(&self) -> Option<DcBoxConfig> {
        self.dc_box.as_ref().map(MlaDcBoxState::config)
    }

    /// Returns `true` when zero-Host-USM direct-to-NVMe cold KV spilling is active.
    #[must_use]
    pub fn is_zero_host_kv(&self) -> bool {
        self.zero_host_kv
            || self
                .dc_box
                .as_ref()
                .is_some_and(MlaDcBoxState::is_zero_host_kv)
    }

    /// Number of compressed KV token slots reserved in VRAM (`< max_ctx` in `zero_host_kv` mode).
    #[must_use]
    pub fn vram_kv_tokens(&self) -> usize {
        self.dc_box.as_ref().map_or(self.vram_kv_tokens, |s| {
            self.vram_kv_tokens.min(s.vram_hot_pages() * KV_PAGE_TOKENS)
        })
    }

    /// Persistent Host-USM KV cache bytes allocated by this target (`0 B` in `zero_host_kv` mode).
    #[must_use]
    pub fn host_usm_kv_bytes(&self) -> usize {
        self.dc_box
            .as_ref()
            .map_or(0, MlaDcBoxState::host_usm_kv_bytes)
    }

    /// Spills one compressed absorbed MLA page `[c_kv_i8, c_kv_sc, k_pe_f16]` directly to
    /// `DirectBlockIo` NVMe storage via [`DcBoxColdArchive`] (`0 B` Host-USM allocation).
    pub fn spill_dc_box_cold_page(
        &mut self,
        layer: usize,
        page: usize,
        planes: [&[u8]; 3],
    ) -> Result<(), EngineError> {
        let state = self.dc_box.as_mut().ok_or(EngineError::InvalidKvPlan(
            "MLA direct cold spill requires DC-Box or zero_host_kv mode",
        ))?;
        state.spill_cold_page_direct(layer, page, planes)
    }

    /// Selects absorbed MLA cold pages via `DC-Box` and fetches non-VRAM pages via `DirectBlockIo`.
    pub fn prepare_dc_box_decode_layer(
        &mut self,
        layer: usize,
        pos_start: usize,
        m: usize,
        q_nope_abs: &[f32],
        q_pe: &[f32],
    ) -> Result<Option<MlaDcBoxSelection>, EngineError> {
        let Some(state) = self.dc_box.as_mut() else {
            return Ok(None);
        };
        state.plan_layer_decode(layer, pos_start, m, q_nope_abs, q_pe)
    }

    /// Model configuration parsed from HuggingFace `config.json`.
    #[must_use]
    pub const fn config(&self) -> &ModelConfig {
        &self.cfg
    }

    /// Maximum supported context length in tokens.
    #[must_use]
    pub const fn max_ctx(&self) -> usize {
        self.max_ctx
    }

    /// Number of VRAM-pinned hot experts per MoE layer.
    #[must_use]
    pub fn hot_cap(&self) -> usize {
        self.moe_exec.runtime_meta().0
    }
}

impl CausalTarget for MlaMoeTarget {
    fn runtime_info(&self) -> ModelRuntimeInfo {
        let (hot_cap, _, moe_quant) = self.moe_exec.runtime_meta();
        ModelRuntimeInfo {
            model_name: self.model_name.clone(),
            max_ctx: self.max_ctx as i32,
            hot_cap: hot_cap as i32,
            num_experts: self.cfg.moe.num_experts as i32,
            moe_quant,
            vram_used_bytes: self.vram_used_bytes,
            vram_cap_bytes: self.vram_cap_bytes,
            dflash2_enabled: false,
        }
    }

    crate::models::causal_target_methods! {
        load_ms(self => self.load_ms);
        prefill(self, ids, pos, cl, wl => {
            let bounds = (self.max_ctx, self.prefill_chunk_m);
            run_prefill_chunks("MlaMoeTarget", ids, pos, bounds, cl, wl, |c, p, cl, wl| {
                self.forward_chunk(c, p, cl, wl, MoePass::Prefill)
            })
        });
        decode_one(self, tok, pos, wl => self.forward_chunk(&[tok], pos, true, wl, MoePass::Decode));
        profile_decode_ops(self => runtime, Self::compute_op_bytes_per_tok);
    }

    fn enter_idle(&mut self) -> Result<(), EngineError> {
        self.moe_exec.flush_and_save(None)?;
        Ok(self.runtime.enter_idle()?)
    }

    fn reset_state(&mut self) -> Result<(), EngineError> {
        self.moe_exec.flush_and_save(None)?;
        self.cached_tokens.clear();
        self.working_set_freeze_depth = 0;
        if let Some(dc) = self.dc_box.as_mut() {
            dc.reset();
        }
        Ok(())
    }

    fn set_working_set_frozen(&mut self, frozen: bool) {
        MlaMoeTarget::set_working_set_frozen(self, frozen);
    }

    fn try_restore_prefix(
        &mut self,
        prompt_ids: &[i32],
        max_restore_tokens: usize,
        need_logits: bool,
    ) -> Result<PrefixRestore, EngineError> {
        let lcp = l1_lcp_prefix_len(&self.cached_tokens, prompt_ids, max_restore_tokens);
        if lcp > 0 {
            self.cached_tokens.truncate(lcp);
            return Ok(PrefixRestore {
                cache_tier: 1,
                cached_tokens: lcp,
                restore_ms: 0.0,
                exact_next_token: None,
            });
        }
        if self.zero_host_kv {
            return Ok(PrefixRestore::default());
        }
        if let Some((restore, tokens)) = restore_arena_segments(
            &self.nvme_cache,
            &mut self.kv_arena,
            &mut self.h_nvme_stage,
            &mut self.runtime,
            prompt_ids,
            max_restore_tokens,
            need_logits,
            |n_tok| Some(mla_kv_segments(&self.layers, n_tok)),
        )? {
            self.cached_tokens.clear();
            self.cached_tokens.extend_from_slice(&tokens);
            return Ok(restore);
        }
        Ok(PrefixRestore::default())
    }

    fn save_prefix_checkpoint(&mut self, prefix_tokens: &[i32]) -> Result<(), EngineError> {
        if self.zero_host_kv
            || prefix_tokens.is_empty()
            || self.cached_tokens.len() < prefix_tokens.len()
            || &self.cached_tokens[..prefix_tokens.len()] != prefix_tokens
            || !self.nvme_cache.can_store_exact(prefix_tokens, false)
        {
            return Ok(());
        }
        let srcs: Vec<_> = mla_kv_segments(&self.layers, prefix_tokens.len())
            .into_iter()
            .map(|(slice, len)| SegmentSrc::ArenaSlice {
                arena: &self.kv_arena,
                slice,
                len,
            })
            .collect();
        save_device_segments(
            &self.nvme_cache,
            &mut self.runtime,
            &mut self.h_nvme_stage,
            prefix_tokens,
            None,
            &srcs,
        )
    }

    fn clear_prefix_cache(&mut self) {
        self.cached_tokens.clear();
        self.nvme_cache.flush();
    }
}

impl MlaMoeTarget {
    fn compute_op_bytes_per_tok(&self, pos: usize) -> [u64; NUM_OP_CLASSES] {
        let mut b = [0u64; NUM_OP_CLASSES];
        let (h, tk) = (
            u64::from(self.cfg.hidden_size),
            u64::from(self.cfg.moe.num_experts_per_tok),
        );
        let lens = self.moe_exec.expert_lens();
        let (gu_b, dn_b) = (lens.gu_bytes() as u64, lens.dn_bytes() as u64);
        let kv_tokens = (pos + 1).min(self.vram_kv_tokens) as u64;
        for lw in &self.layers {
            b[OpClass::NormResidual as usize] +=
                DevSlice::total_bytes(&[lw.in_norm, lw.q_a_norm, lw.kv_a_norm, lw.post_norm])
                    + 8 * h;
            b[OpClass::MlaAttn as usize] += lw.q_a_proj.vram_bytes()
                + u64::from(!lw.qkv_a_fused) * lw.kv_a_proj.vram_bytes()
                + lw.q_b_proj.vram_bytes()
                + lw.kv_b_proj.vram_bytes()
                + lw.o_proj.vram_bytes()
                + DevSlice::total_bytes(&[lw.w_uk_t_q8, lw.w_uk_t_sc])
                + kv_tokens * (MLA_KV_BYTES_PER_TOK_LAYER as u64);
            match &lw.ffn {
                MlaChannelMixer::Dense(d) => {
                    b[OpClass::DenseMlp as usize] +=
                        d.gate.vram_bytes() + d.up.vram_bytes() + d.down.vram_bytes();
                }
                MlaChannelMixer::Moe(m) => {
                    b[OpClass::MoeRouterPack as usize] +=
                        DevSlice::total_bytes(&[m.router_w, m.router_e_bias]);
                    b[OpClass::MoeW3Gu as usize] += tk * gu_b;
                    b[OpClass::MoeW4Dn as usize] += tk * dn_b;
                    if let Some(ref sh) = m.shared_mlp {
                        b[OpClass::SharedExpert as usize] +=
                            sh.gate.vram_bytes() + sh.up.vram_bytes() + sh.down.vram_bytes();
                    }
                }
            }
        }
        b[OpClass::NormResidual as usize] += DevSlice::total_bytes(&[self.final_norm]) + 4 * h;
        b[OpClass::LmHeadArgmax as usize] +=
            self.lm_head.vram_bytes() + 4 * u64::from(self.cfg.active_lm_head_vocab);
        b
    }
}

#[cfg(test)]
mod offline_tests;
