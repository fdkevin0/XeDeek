//! Safe paged KV cache, GDN recurrent state offset planner, and slot allocator metadata.

use crate::flash_next::prep::budget::{align_arena, host_sparse_kv_vram_cap_for_layers};
pub use crate::kv::paged::{KvPageLayout, KvSlotAllocator};
use crate::EngineError;
use xedeek_core::quant::kv_q4::KvQuantMode;
use xedeek_core::ModelConfig;
use EngineError::InvalidKvPlan as KvErr;

/// Number of tokens stored per KV cache page (`64`, matching `crate::kv::KV_PAGE_TOKENS`).
pub const KV_PAGE_TOKENS: usize = crate::kv::KV_PAGE_TOKENS;
/// Causal conv1d state tap depth per GDN layer (`4`).
pub const GDN_CONV_HISTORY_TAPS: usize = 4;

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
        Self::plan_with_layers(
            cfg,
            (cfg.num_full_attn_layers() as usize).max(1),
            max_ctx,
            host_sparse_kv,
        )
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
        let plan_q8 =
            |tokens| KvPageLayout::plan_with_layers(cfg, num_kv_layers, tokens, KvQuantMode::Q8_0);
        if !host_sparse_kv {
            return Ok(Self {
                host_sparse_kv: false,
                vram_cap_tokens: max_ctx,
                vram_layout: plan_q8(max_ctx)?,
                host_layout: None,
                stage_layout: None,
                slot_cache_begin: 0,
                slot_cache_cap: 0,
            });
        }
        let vram_cap_tokens =
            max_ctx.min(qsa_budget.max(host_sparse_kv_vram_cap_for_layers(num_kv_layers)));
        let slot_cache_begin = qsa_budget.min(vram_cap_tokens);
        Ok(Self {
            host_sparse_kv: true,
            vram_cap_tokens,
            vram_layout: plan_q8(vram_cap_tokens)?,
            host_layout: Some(plan_q8(max_ctx)?),
            stage_layout: Some(plan_q8(vram_cap_tokens.min(qsa_budget))?),
            slot_cache_begin,
            slot_cache_cap: vram_cap_tokens.saturating_sub(slot_cache_begin),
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
        let num_gdn_layers =
            (cfg.num_hidden_layers as usize).saturating_sub(cfg.num_full_attn_layers() as usize);
        let conv_layer_elems = GDN_CONV_HISTORY_TAPS * (cfg.gdn_qkv_dim() as usize);
        let gdn_hd = cfg.gdn_head_dim as usize;
        let rec_layer_elems = (cfg.gdn_num_v_heads as usize) * gdn_hd * gdn_hd;
        Ok(Self {
            num_gdn_layers,
            conv_layer_elems,
            rec_layer_elems,
            conv_total_bytes: num_gdn_layers * conv_layer_elems * 2,
            rec_total_bytes: num_gdn_layers * rec_layer_elems * 4,
        })
    }

    fn checked_layer_off(&self, gdn_idx: usize, stride_bytes: usize) -> Result<usize, EngineError> {
        (gdn_idx < self.num_gdn_layers)
            .then_some(gdn_idx * stride_bytes)
            .ok_or(KvErr("gdn_idx out of bounds"))
    }

    /// Byte offset of GDN layer `gdn_idx` inside the contiguous `conv_state` buffer.
    pub fn conv_layer_byte_offset(&self, gdn_idx: usize) -> Result<usize, EngineError> {
        self.checked_layer_off(gdn_idx, self.conv_layer_elems * 2)
    }

    /// Byte offset of GDN layer `gdn_idx` inside the contiguous `rec_state` buffer.
    pub fn rec_layer_byte_offset(&self, gdn_idx: usize) -> Result<usize, EngineError> {
        self.checked_layer_off(gdn_idx, self.rec_layer_elems * 4)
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
    /// Plans exact 256B-aligned offsets inside `state_arena_` for `cfg`, `max_ctx`, and `ple_mode`.
    pub fn plan(cfg: &ModelConfig, max_ctx: usize, ple_mode: bool) -> Result<Self, EngineError> {
        let gdn = GdnStateLayout::from_config(cfg)?;
        let qsa_max_blocks = if cfg.qsa_compress > 0 {
            max_ctx.max(1).div_ceil(cfg.qsa_compress as usize)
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
        let kidx_bytes = qsa_max_blocks * (cfg.qsa_indexer_head_dim as usize) * 4;
        let qsa_k_idx_offsets = (0..cfg.num_hidden_layers)
            .map(|l| (!cfg.is_gdn_layer(l) && cfg.qsa_indexer_heads > 0).then(|| alloc(kidx_bytes)))
            .collect();
        let ple_conv_hist_offset = ple_mode.then(|| alloc(10 * 4 * (cfg.hidden_size as usize) * 4));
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
