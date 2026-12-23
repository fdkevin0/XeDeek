//! Configuration options, runtime statistics, layer weights, and VRAM hot-capacity sizing
//! for [`super::HybridMoeTarget`].

use std::path::PathBuf;

use xedeek_core::quant::kv_q4::KvQuantMode;
use xedeek_core::{model_registry::WeightPrecision, ModelConfig, TensorDType, WeightQuant};

use crate::causal_target::{DevSlice, MAX_VERIFY_M};
use crate::flash_next::prep::budget::{compute_auto_vram_cap_bytes, DEFAULT_VRAM_HEADROOM_BYTES};
use crate::kv::paged::PagedKvConfig;
use crate::linear_dispatch::LinearWeight;
use crate::models::hybrid_moe_exec::HotExpertSlices;
use crate::models::loader::QkvWeight;
use crate::models::nvme_cache::{DEFAULT_NVME_CACHE_DISK_GB, DEFAULT_NVME_CACHE_TTL_HOURS};
use crate::EngineError;

const WORKSPACE_BUDGET_MARGIN_BYTES: usize = 64 * 1024 * 1024;
/// Maximum concurrent continuous-batching slots supported by [`super::HybridMoeTarget`] (`8`).
pub const MAX_HYBRID_MOE_BATCH_SIZE: usize = MAX_VERIFY_M;

/// Configuration options for loading and executing a Sparse MoE [`super::HybridMoeRunner`].
#[derive(Debug, Clone)]
pub struct HybridMoeOptions {
    /// Directory containing `xedeek_acm_g10.zebin_pack` or `.cpp.o` kernel bundles.
    pub kernels_dir: PathBuf,
    /// Maximum context length in tokens (clamped to `config.max_position_embeddings`).
    pub max_ctx: usize,
    /// Maximum prompt chunk length per prefill step (`1..=512`).
    pub max_chunk_m: usize,
    /// Hot experts pinned in VRAM per layer (`None` = auto-fit within VRAM budget).
    pub hot_experts_per_layer: Option<usize>,
    /// CPU worker threads for cold MoE evaluation (`0` = auto-detect physical cores).
    pub cpu_threads: usize,
    /// Explicit VRAM budget cap in bytes (`None` = auto-probe / default A770 cap).
    pub vram_cap_bytes: Option<u64>,
    /// Safety headroom subtracted from probed VRAM when `vram_cap_bytes` is `None`.
    pub vram_headroom_bytes: usize,
    /// Extra VRAM reserve subtracted from the budget (e.g. `350 MiB` for DFlash2 drafter).
    pub vram_extra_reserve_bytes: u64,
    /// Native packed experts with floating-point fallback for non-expert projections, or explicit W4.
    pub weight_precision: WeightPrecision,
    /// KV cache quantization (`Q8_0` or `Q4_0`).
    pub kv_quant: KvQuantMode,
    /// Enable async BCS TinyLFU hot/cold expert swaps during decode.
    pub enable_eplb: bool,
    /// Dynamic router probability truncation threshold (`1.0` = disabled, fixed `top_k`).
    pub moe_top_p: f32,
    /// Minimum active experts retained when dynamic `moe_top_p < 1.0`.
    pub moe_min_k: usize,
    /// Optional cache directory for L2 NVMe prefix cache & learned `hot_order_*.bin` rankings.
    pub kv_cache_dir: Option<PathBuf>,
    /// Maximum L2 NVMe SSD prefix cache disk usage in GiB.
    pub kv_cache_disk_gb: f64,
    /// Sliding TTL in hours for L2 NVMe prefix cache entries (`<= 0.0` disables expiry).
    pub kv_cache_ttl_hours: f64,
    /// Maximum concurrent active sequence slots (`1` = single-stream; `2..=8` = continuous batching).
    pub max_batch_size: usize,
}

impl Default for HybridMoeOptions {
    fn default() -> Self {
        Self {
            kernels_dir: xedeek_l0::resolve_kernels_path(),
            max_ctx: 4096,
            max_chunk_m: 256,
            hot_experts_per_layer: None,
            cpu_threads: 0,
            vram_cap_bytes: None,
            vram_headroom_bytes: DEFAULT_VRAM_HEADROOM_BYTES,
            vram_extra_reserve_bytes: 0,
            weight_precision: WeightPrecision::Native,
            kv_quant: KvQuantMode::Q8_0,
            enable_eplb: true,
            moe_top_p: 1.0,
            moe_min_k: 0,
            kv_cache_dir: None,
            kv_cache_disk_gb: DEFAULT_NVME_CACHE_DISK_GB,
            kv_cache_ttl_hours: DEFAULT_NVME_CACHE_TTL_HOURS,
            max_batch_size: 1,
        }
    }
}

/// Cumulative MoE routing and EPLB residency statistics.
#[derive(Debug, Clone, Copy, Default)]
pub struct HybridMoeRuntimeStats {
    /// Total routed expert evaluations across all layers and tokens.
    pub total_routed: u64,
    /// Routed expert evaluations served from VRAM hot slots.
    pub vram_hits: u64,
    /// Routed expert evaluations served by the CPU cold-expert path.
    pub cpu_misses: u64,
    /// Total async/sync EPLB expert promotions performed.
    pub eplb_promotions: u64,
    /// Total `(layer, token)` steps executed.
    pub total_layer_tokens: u64,
}

impl HybridMoeRuntimeStats {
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

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct HybridMoeLayerWeights {
    pub(crate) attn_norm: DevSlice,
    pub(crate) qkv: QkvWeight,
    pub(crate) q_norm: DevSlice,
    pub(crate) k_norm: DevSlice,
    pub(crate) o_proj: LinearWeight,
    pub(crate) mlp_norm: DevSlice,
    pub(crate) router_w: DevSlice,
    pub(crate) router_bias: DevSlice,
    pub(crate) hot: HotExpertSlices,
}

/// Resolved VRAM budget plan for [`super::HybridMoeTarget`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct HybridMoeBudgetPlan {
    pub(crate) vram_cap_bytes: u64,
    pub(crate) hot_cap: usize,
    pub(crate) shared_kv_pages: usize,
}

/// Sum actual per-layer formats before allocating hot expert slots. Native and GGUF checkpoints
/// can mix packed projections, `Q8_0`, and FP16 matrices even within one attention block.
pub(crate) fn projection_bytes(
    cfg: &ModelConfig,
    lm_rows: usize,
    lm_dtype: TensorDType,
    layers: impl IntoIterator<Item = (TensorDType, TensorDType)>,
) -> Result<usize, EngineError> {
    let hidden = cfg.hidden_size as usize;
    let mut bytes = WeightQuant::from_tensor_dtype(lm_dtype)?.total_weight_bytes(lm_rows, hidden);
    for (qkv, out) in layers {
        bytes += WeightQuant::from_tensor_dtype(qkv)?
            .total_weight_bytes(cfg.qkv_dim() as usize, hidden)
            + WeightQuant::from_tensor_dtype(out)?.total_weight_bytes(hidden, cfg.q_dim() as usize);
    }
    Ok(bytes)
}

/// Computes `(vram_cap_bytes, hot_cap, shared_kv_pages)` using a shared physical paged KV pool
/// across `max_batch_size` slots so multi-slot serving preserves full `hot_cap == num_experts`
/// residency whenever `>= 1 × max_ctx` shared KV tokens fit alongside the experts.
pub(crate) fn resolve_vram_budget(
    cfg: &ModelConfig,
    opts: &HybridMoeOptions,
    projection_bytes: usize,
    expert_bytes: usize,
    max_ctx: usize,
    device_total_vram_bytes: u64,
) -> Result<HybridMoeBudgetPlan, EngineError> {
    let total_vram = usize::try_from(device_total_vram_bytes).unwrap_or(usize::MAX);
    let explicit_cap = opts
        .vram_cap_bytes
        .map_or(0, |b| usize::try_from(b).unwrap_or(usize::MAX));
    let eff_cap = compute_auto_vram_cap_bytes(
        total_vram,
        total_vram,
        opts.vram_headroom_bytes,
        explicit_cap,
        usize::try_from(opts.vram_extra_reserve_bytes).unwrap_or(usize::MAX),
    ) as u64;
    let eff_cap_usize = eff_cap as usize;
    let total_e = cfg.num_experts as usize;
    let (n_layers, hidden) = (cfg.num_hidden_layers as usize, cfg.hidden_size as usize);
    let per_layer_non_exp = total_e * hidden * 2 + (2 * hidden + 2 * (cfg.head_dim as usize)) * 4;
    let max_slots = opts.max_batch_size.clamp(1, MAX_HYBRID_MOE_BATCH_SIZE);
    let (per_slot_pages, pd, ps) =
        PagedKvConfig::from_qwen3_config(cfg, max_ctx, opts.kv_quant)?.validate()?;
    let min_shared_pages = per_slot_pages;
    let max_shared_pages = per_slot_pages.saturating_mul(max_slots);
    let page_bytes = n_layers * 2 * (pd + ps);
    let pt_bytes = max_slots * per_slot_pages * 4;
    let non_kv_fixed = projection_bytes
        .saturating_add(n_layers * per_layer_non_exp)
        .saturating_add(pt_bytes)
        .saturating_add(WORKSPACE_BUDGET_MARGIN_BYTES);
    let slot_all = n_layers * expert_bytes;

    let hot_cap = if let Some(explicit) = opts.hot_experts_per_layer {
        explicit.min(total_e)
    } else {
        let min_kv_bytes = min_shared_pages.saturating_mul(page_bytes);
        let base_fixed = non_kv_fixed.saturating_add(min_kv_bytes);
        if eff_cap_usize > base_fixed && slot_all > 0 {
            ((eff_cap_usize - base_fixed) / slot_all).min(total_e)
        } else {
            0
        }
    };

    let used_without_kv = non_kv_fixed.saturating_add(hot_cap.saturating_mul(slot_all));
    let avail_for_kv = eff_cap_usize.saturating_sub(used_without_kv);
    let shared_kv_pages = avail_for_kv
        .checked_div(page_bytes)
        .map_or(min_shared_pages, |pages| {
            pages.clamp(min_shared_pages, max_shared_pages)
        });

    Ok(HybridMoeBudgetPlan {
        vram_cap_bytes: eff_cap,
        hot_cap,
        shared_kv_pages,
    })
}
