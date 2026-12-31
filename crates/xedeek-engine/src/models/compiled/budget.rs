//! VRAM hot-expert capacity planner, shared paged-KV pool sizing for HybridMoE models,
//! and exact tiered VRAM / Host-USM / NVMe memory budgeting for WideResidual (`NemoChonk`) DSA.

use xedeek_core::quant::kv_q4::{KvQ4G32Spec, KvQuantMode};
use xedeek_core::{ModelConfig, TensorDType, WeightQuant};

use crate::kv::cold_pool::{DEFAULT_COLD_NVME_THRESHOLD_TOKENS, DEFAULT_COLD_WINDOW_PAGES};
use crate::kv::paged::PagedKvConfig;
use crate::kv::tiered::host_sparse::HostSparseKvPlan;
use crate::kv::KV_PAGE_TOKENS;
use crate::policy::device_vram_cap;
use crate::EngineError;

use super::{compiled_ws_spec_wide_res, NemoChonkDims, MAX_COMPILED_BATCH_SIZE};

const WORKSPACE_BUDGET_MARGIN_BYTES: usize = 64 * 1024 * 1024;

/// Exact tiered memory budget for WideResidual (`NemoChonk`) long-context DSA + GDP execution.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct NemoChonkMemoryBudget {
    pub(crate) max_ctx: usize,
    pub(crate) total_dsa_layers: usize,
    pub(crate) vram_kv_cap_tokens: usize,
    pub(crate) dsa_kv_bytes_per_tok_all_layers: usize,
    pub(crate) dsa_total_bytes_per_tok_all_layers: usize,
    pub(crate) vram_d_idx_scores_bytes: usize,
    pub(crate) vram_dsa_kv_bytes: usize,
    pub(crate) vram_dsa_ik_bytes: usize,
    pub(crate) vram_gdp_state_bytes: usize,
    pub(crate) vram_workspace_bytes: usize,
    pub(crate) host_usm_kv_bytes: usize,
    pub(crate) nvme_cold_kv_bytes: usize,
    pub(crate) uses_host_tier: bool,
    pub(crate) uses_nvme_tier: bool,
}

impl NemoChonkMemoryBudget {
    /// Total VRAM bytes consumed by all DSA state (`Q8_0` KV + FP16 IK) + `d_idx_scores` scratch.
    #[must_use]
    pub(crate) const fn vram_dsa_total_bytes(&self) -> usize {
        self.vram_dsa_kv_bytes + self.vram_dsa_ik_bytes + self.vram_d_idx_scores_bytes
    }

    /// Total non-weight dynamic state + workspace VRAM (`GDP` + `DSA KV` + `DSA IK` + workspace).
    #[must_use]
    pub(crate) const fn vram_state_and_ws_bytes(&self) -> usize {
        self.vram_gdp_state_bytes
            + self.vram_dsa_kv_bytes
            + self.vram_dsa_ik_bytes
            + self.vram_workspace_bytes
    }
}

/// Computes exact VRAM / Host-USM / NVMe memory footprint for WideResidual (`NemoChonk`) DSA.
pub(crate) fn plan_nemochonk_memory_budget(
    cfg: &ModelConfig,
    max_ctx: usize,
    chunk_m: usize,
    has_mtp: bool,
    kv_quant: KvQuantMode,
    nvme_threshold_tokens: Option<usize>,
    cold_window_pages: Option<usize>,
) -> Result<NemoChonkMemoryBudget, EngineError> {
    let dims = NemoChonkDims::from_config_with_kv(cfg, max_ctx, chunk_m, has_mtp, kv_quant);
    let total_dsa = dims.total_dsa_layers();
    let vram_cap = dims.dsa_vram_cap_tokens();
    let uses_host_tier = dims.max_ctx > vram_cap;
    let plan = HostSparseKvPlan::plan_with_layers_quant(
        cfg,
        total_dsa,
        dims.max_ctx,
        uses_host_tier,
        kv_quant,
    )?;
    let nvme_th = nvme_threshold_tokens.unwrap_or(DEFAULT_COLD_NVME_THRESHOLD_TOKENS);
    let uses_nvme_tier = uses_host_tier && dims.max_ctx > nvme_th && total_dsa > 0;
    let [kd, ks, vd, vs] = dims.dsa_page_plane_strides();
    let page_bytes_per_layer = kd + ks + vd + vs;
    let max_pages = dims.max_ctx.div_ceil(KV_PAGE_TOKENS);
    let stage_pages = plan.stage_layout.map_or(0, |s| s.max_pages);
    let host_usm_kv_bytes = if !uses_host_tier {
        0
    } else if uses_nvme_tier {
        let win = cold_window_pages
            .unwrap_or(DEFAULT_COLD_WINDOW_PAGES)
            .max(stage_pages)
            .min(max_pages.max(stage_pages));
        total_dsa * win * page_bytes_per_layer + stage_pages * page_bytes_per_layer
    } else {
        total_dsa * max_pages * page_bytes_per_layer + stage_pages * page_bytes_per_layer
    };
    let nvme_cold_kv_bytes = if uses_nvme_tier {
        total_dsa * max_pages * page_bytes_per_layer
    } else {
        0
    };
    let ws_spec = compiled_ws_spec_wide_res(cfg, dims.max_ctx, dims.prefill_chunk_m, has_mtp);
    let mut ws_planner = crate::arena_upload::ArenaPlanner::default_arena();
    let _ = ws_planner.reserve_layout::<super::CompiledWsSlices>(ws_spec)?;
    let kv_bpt_1l = KvQ4G32Spec::k_data_bytes_per_head_token(kv_quant, dims.head_dim)
        + KvQ4G32Spec::k_scale_halves_per_head_token(kv_quant, dims.head_dim) * 2
        + KvQ4G32Spec::v_data_bytes_per_head_token(kv_quant, dims.head_dim)
        + KvQ4G32Spec::v_scale_halves_per_head_token(kv_quant, dims.head_dim) * 2;
    let ik_bpt_1l = dims.idx_dim * 2;
    Ok(NemoChonkMemoryBudget {
        max_ctx: dims.max_ctx,
        total_dsa_layers: total_dsa,
        vram_kv_cap_tokens: plan.vram_cap_tokens,
        dsa_kv_bytes_per_tok_all_layers: total_dsa * kv_bpt_1l,
        dsa_total_bytes_per_tok_all_layers: total_dsa * (kv_bpt_1l + ik_bpt_1l),
        vram_d_idx_scores_bytes: ws_spec.d_idx_scores,
        vram_dsa_kv_bytes: plan.vram_layout.total_vram_bytes,
        vram_dsa_ik_bytes: total_dsa * dims.dsa_ik_bytes(),
        vram_gdp_state_bytes: dims.gdp_total_bytes(),
        vram_workspace_bytes: ws_planner.total_reserved_bytes(),
        host_usm_kv_bytes,
        nvme_cold_kv_bytes,
        uses_host_tier,
        uses_nvme_tier,
    })
}

use super::CompiledLoadOptions;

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
    let num_kv_layers = cfg.num_full_attn_layers().max(1) as usize;
    let (num_moe_layers, mamba_state_bytes) = if cfg.has_mamba2() {
        let pat = &cfg.mixer.mamba2.pattern[..cfg.mixer.mamba2.num_pattern_layers as usize];
        let nm = pat
            .iter()
            .filter(|&&k| k == xedeek_core::NemotronHLayerKind::Moe)
            .count()
            .max(1);
        let n_mamba = pat
            .iter()
            .filter(|&&k| k == xedeek_core::NemotronHLayerKind::Mamba)
            .count();
        let (cb, sb) = super::mamba2_layer_state_bytes(cfg);
        (nm, n_mamba * (cb + sb) * max_slots)
    } else {
        (
            n_layers
                .saturating_sub(cfg.moe.first_k_dense_replace as usize)
                .max(1),
            0,
        )
    };
    let page_bytes = num_kv_layers * (k_pd + k_ps + v_pd + v_ps);
    let non_kv_fixed = projection_bytes
        .saturating_add(num_moe_layers * per_layer_non_exp)
        .saturating_add(mamba_state_bytes)
        .saturating_add(max_slots * per_slot_pages * 4)
        .saturating_add(WORKSPACE_BUDGET_MARGIN_BYTES);
    let slot_all = num_moe_layers * expert_bytes;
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
