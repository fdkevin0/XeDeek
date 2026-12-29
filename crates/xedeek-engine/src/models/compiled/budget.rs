//! VRAM hot-expert capacity planner and shared paged-KV pool sizing for HybridMoE models.

use xedeek_core::{ModelConfig, TensorDType, WeightQuant};

use crate::kv::paged::PagedKvConfig;
use crate::policy::device_vram_cap;
use crate::EngineError;

use super::{CompiledLoadOptions, MAX_COMPILED_BATCH_SIZE};

const WORKSPACE_BUDGET_MARGIN_BYTES: usize = 64 * 1024 * 1024;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct MoeBudgetPlan {
    pub(crate) vram_cap_bytes: u64,
    pub(crate) hot_cap: usize,
    pub(crate) shared_kv_pages: usize,
}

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

pub(crate) fn resolve_vram_budget(
    cfg: &ModelConfig,
    opts: &CompiledLoadOptions,
    projection_bytes: usize,
    expert_bytes: usize,
    max_ctx: usize,
    device_total_vram_bytes: u64,
) -> Result<MoeBudgetPlan, EngineError> {
    let eff_cap = device_vram_cap(
        device_total_vram_bytes,
        opts.vram_headroom_bytes,
        opts.vram_cap_bytes,
        opts.vram_extra_reserve_bytes,
    );
    let eff_cap_usize = eff_cap as usize;
    let (total_e, n_layers, hidden) = (
        cfg.moe.num_experts as usize,
        cfg.num_hidden_layers as usize,
        cfg.hidden_size as usize,
    );
    let per_layer_non_exp = total_e * hidden * 2 + (2 * hidden + 2 * (cfg.head_dim as usize)) * 4;
    let max_slots = opts.max_batch_size.clamp(1, MAX_COMPILED_BATCH_SIZE);
    let (per_slot_pages, [k_pd, k_ps, v_pd, v_ps]) =
        PagedKvConfig::from_qwen3_config(cfg, max_ctx, opts.kv_quant)?.validate()?;
    let (min_shared_pages, max_shared_pages) =
        (per_slot_pages, per_slot_pages.saturating_mul(max_slots));
    let page_bytes = n_layers * (k_pd + k_ps + v_pd + v_ps);
    let non_kv_fixed = projection_bytes
        .saturating_add(n_layers * per_layer_non_exp)
        .saturating_add(max_slots * per_slot_pages * 4)
        .saturating_add(WORKSPACE_BUDGET_MARGIN_BYTES);
    let slot_all = n_layers * expert_bytes;
    let base_fixed = non_kv_fixed.saturating_add(min_shared_pages.saturating_mul(page_bytes));
    let hot_cap = opts.hot_experts_per_layer.map_or_else(
        || {
            eff_cap_usize
                .saturating_sub(base_fixed)
                .checked_div(slot_all)
                .unwrap_or(0)
                .min(total_e)
        },
        |explicit| explicit.min(total_e),
    );
    let avail_for_kv =
        eff_cap_usize.saturating_sub(non_kv_fixed.saturating_add(hot_cap.saturating_mul(slot_all)));
    let shared_kv_pages = avail_for_kv
        .checked_div(page_bytes)
        .map_or(min_shared_pages, |pages| {
            pages.clamp(min_shared_pages, max_shared_pages)
        });
    Ok(MoeBudgetPlan {
        vram_cap_bytes: eff_cap,
        hot_cap,
        shared_kv_pages,
    })
}

/// Computes `(vram_cap_bytes, hot_cap)` for WideResidual (`NemoChonk`) hybrid hot/cold MoE.
#[must_use]
pub(crate) fn plan_wide_res_vram_budget(
    device_total_vram_bytes: u64,
    fixed_vram_bytes: u64,
    per_slot_vram_bytes: u64,
    num_experts: usize,
    opts: &CompiledLoadOptions,
) -> (u64, usize) {
    let vram_cap = device_vram_cap(
        device_total_vram_bytes,
        opts.vram_headroom_bytes,
        opts.vram_cap_bytes,
        opts.vram_extra_reserve_bytes,
    );
    let auto_hot = vram_cap
        .saturating_sub(fixed_vram_bytes)
        .checked_div(per_slot_vram_bytes)
        .map_or(num_experts, |n| (n as usize).min(num_experts));
    (
        vram_cap,
        opts.hot_experts_per_layer
            .map_or(auto_hot, |r| r.min(num_experts)),
    )
}
