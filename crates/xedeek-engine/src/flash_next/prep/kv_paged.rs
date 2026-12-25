//! Safe paged KV cache and sparse-window layout metadata.

use crate::flash_next::prep::budget::host_sparse_kv_vram_cap_for_layers;
pub use crate::kv::paged::{KvPageLayout, KvSlotAllocator};
use crate::EngineError;
use xedeek_core::quant::kv_q4::KvQuantMode;
use xedeek_core::ModelConfig;

/// Number of tokens stored per KV cache page (`64`, matching `crate::kv::KV_PAGE_TOKENS`).
pub const KV_PAGE_TOKENS: usize = crate::kv::KV_PAGE_TOKENS;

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
