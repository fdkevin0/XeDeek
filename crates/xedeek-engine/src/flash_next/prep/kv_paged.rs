//! Safe paged KV cache, GDN recurrent state offset planner, and slot allocator metadata.

use crate::flash_next::prep::budget::{host_sparse_kv_vram_cap_for_layers, VRAM_ARENA_ALIGN};
use crate::EngineError;
use xedeek_core::quant::kv_q4::{KvQ4G32Spec, KvQuantMode};
use xedeek_core::ModelConfig;

/// Number of tokens stored per KV cache page (`64`, matching `crate::kv::KV_PAGE_TOKENS`).
pub const KV_PAGE_TOKENS: usize = crate::kv::KV_PAGE_TOKENS;
/// Causal conv1d state tap depth per GDN layer (`4`).
pub const GDN_CONV_HISTORY_TAPS: usize = 4;

#[inline]
const fn align_arena(n: usize) -> usize {
    n.div_ceil(VRAM_ARENA_ALIGN) * VRAM_ARENA_ALIGN
}

/// Paged L1/host KV cache geometry and exact byte/element offset helpers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct KvPageLayout {
    /// KV quantization mode (`Q8_0` or `Q4_0`).
    pub kv_quant: KvQuantMode,
    /// Number of full/QSA attention layers carrying KV state.
    pub num_kv_layers: usize,
    /// Number of KV heads per layer.
    pub num_kv_heads: usize,
    /// Dimension per head.
    pub head_dim: usize,
    /// Maximum logical token slots covered (`max_pages * 64`).
    pub max_tokens: usize,
    /// Total allocated 64-token pages.
    pub max_pages: usize,
    /// Quantized data bytes per `(head, token)`.
    pub data_bytes_per_ht: usize,
    /// FP16 scale/zero half-words per `(head, token)`.
    pub scale_halves_per_ht: usize,
    /// `k_pages` (or `v_pages`) byte count per layer.
    pub data_bytes_per_layer: usize,
    /// `k_scales` (or `v_scales`) `u16` element count per layer.
    pub scale_elems_per_layer: usize,
    /// Device page-table byte count (`max_pages * 4`).
    pub page_table_bytes: usize,
    /// Total VRAM bytes across all layers (`K+V` data, scales, and page table).
    pub total_vram_bytes: usize,
}

impl KvPageLayout {
    /// Computes exact [`KvPageLayout`] for `num_kv_layers` full-attention layers and `max_tokens`.
    pub fn plan(
        cfg: &ModelConfig,
        max_tokens: usize,
        kv_quant: KvQuantMode,
    ) -> Result<Self, EngineError> {
        cfg.validate()?;
        let num_kv_layers = (cfg.num_full_attn_layers() as usize).max(1);
        Self::plan_with_layers(cfg, num_kv_layers, max_tokens, kv_quant)
    }

    /// Computes exact [`KvPageLayout`] for an explicit `num_kv_layers` slice (may be `0`).
    pub fn plan_with_layers(
        cfg: &ModelConfig,
        num_kv_layers: usize,
        max_tokens: usize,
        kv_quant: KvQuantMode,
    ) -> Result<Self, EngineError> {
        cfg.validate()?;
        if max_tokens == 0 {
            return Err(EngineError::InvalidKvPlan("max_tokens must be > 0"));
        }
        let head_dim = cfg.head_dim as usize;
        if kv_quant == KvQuantMode::Q4_0 && head_dim != KvQ4G32Spec::HEAD_DIM {
            return Err(EngineError::InvalidKvPlan(
                "KV Q4_0 requires head_dim == 128",
            ));
        }
        let num_kv_heads = cfg.num_key_value_heads as usize;
        let max_pages = max_tokens.div_ceil(KV_PAGE_TOKENS);
        let data_bytes_per_ht = KvQ4G32Spec::data_bytes_per_head_token(kv_quant, head_dim);
        let scale_halves_per_ht = KvQ4G32Spec::scale_halves_per_head_token(kv_quant, head_dim);
        let data_bytes_per_layer = max_pages * num_kv_heads * KV_PAGE_TOKENS * data_bytes_per_ht;
        let scale_elems_per_layer = max_pages * num_kv_heads * KV_PAGE_TOKENS * scale_halves_per_ht;
        let page_table_bytes = max_pages * 4;
        let total_vram_bytes =
            num_kv_layers * 2 * (data_bytes_per_layer + scale_elems_per_layer * 2)
                + page_table_bytes;

        Ok(Self {
            kv_quant,
            num_kv_layers,
            num_kv_heads,
            head_dim,
            max_tokens: max_pages * KV_PAGE_TOKENS,
            max_pages,
            data_bytes_per_ht,
            scale_halves_per_ht,
            data_bytes_per_layer,
            scale_elems_per_layer,
            page_table_bytes,
            total_vram_bytes,
        })
    }

    /// Maps a token position to `(page_idx, slot_in_page)`.
    #[must_use]
    pub const fn token_page_slot(pos: usize) -> (usize, usize) {
        (pos / KV_PAGE_TOKENS, pos % KV_PAGE_TOKENS)
    }

    /// Linear head-token index inside a layer's `k_pages` / `k_scales` layout.
    #[must_use]
    pub const fn head_token_index(&self, page: usize, kv_head: usize, slot: usize) -> usize {
        (page * self.num_kv_heads + kv_head) * KV_PAGE_TOKENS + slot
    }

    /// Byte offset inside a layer's `k_pages` / `v_pages` buffer.
    #[must_use]
    pub const fn data_byte_offset(&self, page: usize, kv_head: usize, slot: usize) -> usize {
        self.head_token_index(page, kv_head, slot) * self.data_bytes_per_ht
    }
}

/// Combined VRAM + pinned-host sparse KV plan for long-context QSA layers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HostSparseKvPlan {
    /// True when KV spills to host DDR5 beyond the VRAM residency window.
    pub host_sparse_kv: bool,
    /// VRAM KV token capacity (`min(max_ctx, max(qsa_budget, 16384))` when sparse).
    pub vram_cap_tokens: usize,
    /// VRAM L1 KV page layout.
    pub vram_layout: KvPageLayout,
    /// Optional host DDR5 full-context KV page layout.
    pub host_layout: Option<KvPageLayout>,
    /// Optional host->VRAM staging buffer page layout (`qsa_budget` tokens).
    pub stage_layout: Option<KvPageLayout>,
    /// Start slot of the upper sparse KV cache region (typically `qsa_budget = 2048`).
    pub slot_cache_begin: usize,
    /// Number of slots in the upper sparse KV cache region (typically `14,336`).
    pub slot_cache_cap: usize,
}

impl HostSparseKvPlan {
    /// Computes the VRAM, host, staging, and sparse-slot window plan for `max_ctx`.
    pub fn plan(
        cfg: &ModelConfig,
        max_ctx: usize,
        host_sparse_kv: bool,
    ) -> Result<Self, EngineError> {
        cfg.validate()?;
        let num_kv_layers = (cfg.num_full_attn_layers() as usize).max(1);
        Self::plan_with_layers(cfg, num_kv_layers, max_ctx, host_sparse_kv)
    }

    /// Computes the VRAM, host, staging, and sparse-slot window plan for an explicit `num_kv_layers` slice.
    pub fn plan_with_layers(
        cfg: &ModelConfig,
        num_kv_layers: usize,
        max_ctx: usize,
        host_sparse_kv: bool,
    ) -> Result<Self, EngineError> {
        cfg.validate()?;
        let max_ctx = max_ctx.max(1);
        let qsa_budget = if cfg.qsa_budget > 0 {
            cfg.qsa_budget as usize
        } else {
            2048
        };
        if !host_sparse_kv {
            let vram_layout =
                KvPageLayout::plan_with_layers(cfg, num_kv_layers, max_ctx, KvQuantMode::Q8_0)?;
            return Ok(Self {
                host_sparse_kv: false,
                vram_cap_tokens: max_ctx,
                vram_layout,
                host_layout: None,
                stage_layout: None,
                slot_cache_begin: 0,
                slot_cache_cap: 0,
            });
        }

        let vram_cap_target = qsa_budget.max(host_sparse_kv_vram_cap_for_layers(num_kv_layers));
        let vram_cap_tokens = max_ctx.min(vram_cap_target);
        let vram_layout =
            KvPageLayout::plan_with_layers(cfg, num_kv_layers, vram_cap_tokens, KvQuantMode::Q8_0)?;
        let host_layout =
            KvPageLayout::plan_with_layers(cfg, num_kv_layers, max_ctx, KvQuantMode::Q8_0)?;
        let stage_tokens = vram_cap_tokens.min(qsa_budget);
        let stage_layout =
            KvPageLayout::plan_with_layers(cfg, num_kv_layers, stage_tokens, KvQuantMode::Q8_0)?;
        let slot_cache_begin = qsa_budget.min(vram_cap_tokens);
        let slot_cache_cap = vram_cap_tokens.saturating_sub(slot_cache_begin);

        Ok(Self {
            host_sparse_kv: true,
            vram_cap_tokens,
            vram_layout,
            host_layout: Some(host_layout),
            stage_layout: Some(stage_layout),
            slot_cache_begin,
            slot_cache_cap,
        })
    }
}

/// Contiguous GDN conv1d + FP32 recurrent state layout across all GDN layers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GdnStateLayout {
    /// Number of GDN layers (`36` on Qwen3.8-Flash-Next).
    pub num_gdn_layers: usize,
    /// `f16` elements in one layer's `[4, gdn_qkv_dim]` conv state.
    pub conv_layer_elems: usize,
    /// `f32` elements in one layer's `[gdn_num_v_heads, gdn_head_dim, gdn_head_dim]` recurrent state.
    pub rec_layer_elems: usize,
    /// Aligned byte size reserved for all GDN conv states.
    pub conv_total_bytes: usize,
    /// Aligned byte size reserved for all GDN recurrent states.
    pub rec_total_bytes: usize,
}

impl GdnStateLayout {
    /// Computes GDN state dimensions and byte offsets from `cfg`.
    pub fn from_config(cfg: &ModelConfig) -> Result<Self, EngineError> {
        cfg.validate()?;
        let n_layers = cfg.num_hidden_layers as usize;
        let n_qsa = cfg.num_full_attn_layers() as usize;
        let num_gdn_layers = n_layers.saturating_sub(n_qsa);
        let conv_layer_elems = GDN_CONV_HISTORY_TAPS * (cfg.gdn_qkv_dim() as usize);
        let gdn_hd = cfg.gdn_head_dim as usize;
        let rec_layer_elems = (cfg.gdn_num_v_heads as usize) * gdn_hd * gdn_hd;
        let conv_total_bytes = num_gdn_layers * conv_layer_elems * 2;
        let rec_total_bytes = num_gdn_layers * rec_layer_elems * 4;
        Ok(Self {
            num_gdn_layers,
            conv_layer_elems,
            rec_layer_elems,
            conv_total_bytes,
            rec_total_bytes,
        })
    }

    /// Byte offset of GDN layer `gdn_idx` inside the contiguous `conv_state` buffer.
    pub fn conv_layer_byte_offset(&self, gdn_idx: usize) -> Result<usize, EngineError> {
        if gdn_idx >= self.num_gdn_layers {
            return Err(EngineError::InvalidKvPlan("gdn_idx out of bounds"));
        }
        Ok(gdn_idx * self.conv_layer_elems * 2)
    }

    /// Byte offset of GDN layer `gdn_idx` inside the contiguous `rec_state` buffer.
    pub fn rec_layer_byte_offset(&self, gdn_idx: usize) -> Result<usize, EngineError> {
        if gdn_idx >= self.num_gdn_layers {
            return Err(EngineError::InvalidKvPlan("gdn_idx out of bounds"));
        }
        Ok(gdn_idx * self.rec_layer_elems * 4)
    }
}

/// Complete `state_arena_` offset plan matching `alloc_states_and_workspace()`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StateArenaPlan {
    /// GDN conv + recurrent state layout.
    pub gdn: GdnStateLayout,
    /// Arena byte offset of contiguous GDN conv1d states (`None` if 0 GDN layers).
    pub gdn_conv_offset: Option<usize>,
    /// Arena byte offset of contiguous GDN recurrent states (`None` if 0 GDN layers).
    pub gdn_rec_offset: Option<usize>,
    /// Per-layer QSA compressed indexer key cache offsets (`None` for GDN or disabled indexer).
    pub qsa_k_idx_offsets: Vec<Option<usize>>,
    /// Number of compressed indexer blocks allocated per QSA layer.
    pub qsa_max_blocks: usize,
    /// Arena byte offset of the Layer-1 real-PLE conv1d history buffer (`None` if disabled).
    pub ple_conv_hist_offset: Option<usize>,
    /// Total 256B-aligned bytes materialized by `state_arena_`.
    pub total_bytes: usize,
}

impl StateArenaPlan {
    /// Plans exact 256B-aligned offsets inside `state_arena_` for `cfg`, `max_ctx`, and `real_ple_mode`.
    pub fn plan(
        cfg: &ModelConfig,
        max_ctx: usize,
        real_ple_mode: bool,
    ) -> Result<Self, EngineError> {
        let gdn = GdnStateLayout::from_config(cfg)?;
        let max_ctx = max_ctx.max(1);
        let qsa_max_blocks = if cfg.qsa_compress > 0 {
            max_ctx.div_ceil(cfg.qsa_compress as usize)
        } else {
            1
        };

        let mut cursor = 0usize;
        let mut alloc = |bytes: usize| -> usize {
            let off = cursor;
            cursor += align_arena(bytes);
            off
        };

        let (gdn_conv_offset, gdn_rec_offset) = if gdn.num_gdn_layers > 0 {
            (
                Some(alloc(gdn.conv_total_bytes)),
                Some(alloc(gdn.rec_total_bytes)),
            )
        } else {
            (None, None)
        };

        let n_layers = cfg.num_hidden_layers as usize;
        let mut qsa_k_idx_offsets = Vec::with_capacity(n_layers);
        let kidx_bytes = qsa_max_blocks * (cfg.qsa_indexer_head_dim as usize) * 4;
        for l in 0..cfg.num_hidden_layers {
            if !cfg.is_gdn_layer(l) && cfg.qsa_indexer_heads > 0 {
                qsa_k_idx_offsets.push(Some(alloc(kidx_bytes)));
            } else {
                qsa_k_idx_offsets.push(None);
            }
        }

        let ple_conv_hist_offset = if real_ple_mode {
            Some(alloc(10 * 4 * (cfg.hidden_size as usize) * 4))
        } else {
            None
        };

        Ok(Self {
            gdn,
            gdn_conv_offset,
            gdn_rec_offset,
            qsa_k_idx_offsets,
            qsa_max_blocks,
            ple_conv_hist_offset,
            total_bytes: cursor,
        })
    }
}

/// Logical-to-physical KV page table and free-page metadata allocator.
#[derive(Debug, Clone)]
pub struct KvSlotAllocator {
    max_pages: usize,
    free_pages: Vec<i32>,
    logical_pages: Vec<i32>,
    allocated_tokens: usize,
}

impl KvSlotAllocator {
    /// Creates an allocator managing `max_pages` 64-token physical pages.
    pub fn new(max_pages: usize) -> Result<Self, EngineError> {
        if max_pages == 0 || max_pages > i32::MAX as usize {
            return Err(EngineError::InvalidKvPlan("max_pages out of valid range"));
        }
        let free_pages: Vec<i32> = (0..max_pages as i32).rev().collect();
        Ok(Self {
            max_pages,
            free_pages,
            logical_pages: Vec::with_capacity(max_pages),
            allocated_tokens: 0,
        })
    }

    /// Total physical page capacity.
    #[must_use]
    pub const fn max_pages(&self) -> usize {
        self.max_pages
    }

    /// Number of currently free physical pages.
    #[must_use]
    pub fn free_page_count(&self) -> usize {
        self.free_pages.len()
    }

    /// Current logical sequence length in tokens.
    #[must_use]
    pub const fn allocated_tokens(&self) -> usize {
        self.allocated_tokens
    }

    /// Active logical-to-physical page mapping slice.
    #[must_use]
    pub fn page_table(&self) -> &[i32] {
        &self.logical_pages
    }

    /// Ensures physical pages exist for `[0 .. new_total_tokens)` and returns the physical slot for `new_total_tokens - 1`.
    pub fn ensure_tokens(&mut self, new_total_tokens: usize) -> Result<usize, EngineError> {
        let needed_pages = new_total_tokens.div_ceil(KV_PAGE_TOKENS);
        if needed_pages > self.max_pages {
            return Err(EngineError::InvalidKvPlan("KV page capacity exhausted"));
        }
        while self.logical_pages.len() < needed_pages {
            let pid = self
                .free_pages
                .pop()
                .ok_or(EngineError::InvalidKvPlan("free page stack exhausted"))?;
            self.logical_pages.push(pid);
        }
        self.allocated_tokens = self.allocated_tokens.max(new_total_tokens);
        if new_total_tokens == 0 {
            return Ok(0);
        }
        let pos = new_total_tokens - 1;
        let (lpage, slot) = KvPageLayout::token_page_slot(pos);
        let phys_page = self.logical_pages[lpage] as usize;
        Ok(phys_page * KV_PAGE_TOKENS + slot)
    }

    /// Rolls back logical sequence length to `valid_tokens`, returning newly freed pages to the pool.
    pub fn truncate_to_tokens(&mut self, valid_tokens: usize) {
        let keep_pages = valid_tokens.div_ceil(KV_PAGE_TOKENS);
        while self.logical_pages.len() > keep_pages {
            if let Some(pid) = self.logical_pages.pop() {
                self.free_pages.push(pid);
            }
        }
        self.allocated_tokens = self.allocated_tokens.min(valid_tokens);
    }

    /// Resets all logical mappings and restores the canonical identity free-page stack.
    pub fn reset(&mut self) {
        self.logical_pages.clear();
        self.free_pages.clear();
        self.free_pages.extend((0..self.max_pages as i32).rev());
        self.allocated_tokens = 0;
    }
}
