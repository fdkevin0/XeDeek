//! VRAM budget estimation and 48-layer non-uniform hot-slot water-fill planner.

use crate::flash_next::model_config_types::MAX_FLASH_NEXT_BATCH_SIZE;
pub use crate::flash_next::model_config_types::{MAX_PCIE_MISSES, PREFILL_CHUNK_M};
use crate::kv::KV_PAGE_TOKENS;
use crate::lm_head::WeightQuant;
use crate::policy::{compute_greedy_waterfill_caps, compute_nonuniform_layer_caps};
use crate::EngineError;
use xedeek_core::quant::kv_q4::{KvQ4G32Spec, KvQuantMode};
use xedeek_core::quant::nvfp4::Nvfp4G16Spec;
use xedeek_core::quant::w3a16::W3A16G64Spec;
use xedeek_core::quant::w4a16::W4A16G128Spec;
use xedeek_core::{ModelConfig, TensorDType, EAGLE3_MAX_AUX_LAYERS};

/// 1 MiB in bytes (`1024 * 1024`).
pub const VRAM_MIB: usize = 1024 * 1024;
/// Default headroom subtracted from probed free VRAM (`900 MiB`).
pub const DEFAULT_VRAM_HEADROOM_BYTES: usize = 900 * VRAM_MIB;
/// Hard safety reserve below total VRAM for uncalibrated auto-probing (`768 MiB`).
pub const MIN_VRAM_DRIVER_RESERVE_BYTES: usize = 768 * VRAM_MIB;
/// Relaxed hard safety reserve when using a calibrated/explicit cap (`384 MiB`).
pub const CALIBRATED_MIN_VRAM_RESERVE_BYTES: usize = 384 * VRAM_MIB;
/// Device VRAM arena sub-allocation alignment (`256 B`).
pub const VRAM_ARENA_ALIGN: usize = 256;
/// Maximum KV tokens retained in VRAM when `host_sparse_kv` is enabled (`16,384`).
pub const HOST_SPARSE_KV_VRAM_CAP_TOKENS: usize = 16_384;

/// Returns the VRAM KV token cap for `num_kv_layers` QSA layers (`32,768` when `<= 7`, `16,384` otherwise).
#[must_use]
pub const fn host_sparse_kv_vram_cap_for_layers(num_kv_layers: usize) -> usize {
    if num_kv_layers <= 7 {
        HOST_SPARSE_KV_VRAM_CAP_TOKENS * 2
    } else {
        HOST_SPARSE_KV_VRAM_CAP_TOKENS
    }
}
pub use crate::causal_target::MAX_VERIFY_M;

/// Cold-start calibrated 48-layer marginal-gain slot weights for Qwen3.8-Flash-Next 180B.
pub const QWEN38_FLASH_NEXT_48_LAYER_WEIGHTS: [f32; 48] = [
    1.4513, 1.2655, 1.2212, 0.7611, 0.7699, 1.0088, 1.2301, 1.1593, 0.9735, 0.7965, 1.1681, 0.9558,
    1.0708, 1.1681, 1.0177, 0.6460, 0.8230, 1.0000, 1.2301, 0.9912, 0.9292, 1.0973, 1.2389, 0.7788,
    1.0177, 0.9027, 1.2124, 1.0354, 1.1504, 1.0088, 1.1150, 0.6903, 0.7876, 1.0265, 1.2566, 0.9204,
    0.9735, 1.0354, 1.1150, 0.7522, 0.8230, 0.9027, 0.9646, 0.8142, 0.8938, 0.9204, 0.9823, 0.9469,
];

// Canonical host-device ABI buffer sizes imported from `moe_packs` (single source of truth).
use crate::flash_next::moe_packs::{
    DEV_HOT_META_SIZE_BYTES as SIZEOF_DEVICE_HOT_BATCH_META, SIZEOF_BATCH_ROUTED_PACK,
    SIZEOF_DISPATCH_PACK, SIZEOF_MOE_BATCH_META, SIZEOF_PREFILL_MOE_META,
    SIZEOF_PREFILL_ROUTED_PACK, SIZEOF_QSA_STEP_BUFFER, SIZEOF_ROUTED_PACK,
};

#[inline]
const fn align_arena(n: usize) -> usize {
    n.div_ceil(VRAM_ARENA_ALIGN) * VRAM_ARENA_ALIGN
}

/// Computes the effective VRAM cap for hot-expert auto-sizing from probed free/total VRAM.
#[must_use]
pub fn compute_auto_vram_cap_bytes(
    free_vram_bytes: usize,
    global_mem_bytes: usize,
    headroom_bytes: usize,
    explicit_vram_cap_bytes: usize,
    extra_reserve_bytes: usize,
) -> usize {
    let mut cap = explicit_vram_cap_bytes;
    if cap == 0 {
        cap = free_vram_bytes.saturating_sub(headroom_bytes);
        if global_mem_bytes > 0 {
            let max_safe = global_mem_bytes.saturating_sub(MIN_VRAM_DRIVER_RESERVE_BYTES);
            cap = cap.min(max_safe);
        }
    } else if global_mem_bytes > 0 {
        // Explicit/calibrated caps (`calibration.json` `safe_cap_mb` or `--vram-cap-gb`) already
        // include their measured safety margin (`peak_no_evict - 256 MiB`), and Linux DRM `xe`
        // `zeDeviceGetMemoryProperties` already excludes ~520 MiB of driver-reserved VRAM from
        // `global_mem_bytes`. Clamp only at `global_mem_bytes` so calibrated caps are not
        // double-penalized below their validated safe ceiling.
        cap = cap.min(global_mem_bytes);
    }
    cap.saturating_sub(extra_reserve_bytes)
}

/// Input parameters for [`estimate_vram_budget`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VramBudgetParams {
    /// Maximum context length in tokens.
    pub max_ctx: usize,
    /// LM head quantization format (`W4A16G128` or `Q8G128`).
    pub lm_head_quant: WeightQuant,
    /// True when `DHC1`/`DHC2` dynamic Hyper-Connections weights are active.
    pub has_dynamic_hc: bool,
    /// Dynamic Hyper-Connections weight quantization format (`W4A16G128` for `DHC1`, `Q8G128` for `DHC2`).
    pub dhc_quant: WeightQuant,
    /// DHC low-rank projection dimension (typically `320`).
    pub dhc_lowrank: usize,
    /// Padded DHC up-projection K dimension (`>= dhc_lowrank`, multiple of `128`).
    pub dhc_up_k_pad: usize,
    /// True when real Layer-1 PLE N-gram lookup is active.
    pub real_ple_mode: bool,
    /// Real Layer-1 PLE projection quantization format (`W4A16G128` for `PLE1`, `Q8G128` for `PLE2`).
    pub ple_proj_quant: WeightQuant,
    /// True when 12-layer QSA KV cache spills to pinned host DDR5 beyond 16K VRAM slots.
    pub host_sparse_kv: bool,
    /// Target effective VRAM cap in bytes.
    pub effective_vram_cap_bytes: usize,
    /// Routed MoE Gate+Up quantization (`W4A16G128` or `W3A16G64`).
    pub gu_dtype: TensorDType,
    /// Routed MoE Down quantization (`F16` inherits `gu_dtype`).
    pub dn_dtype: TensorDType,
}

impl VramBudgetParams {
    /// Preset parameters for the R60 `W3_GU + W4_DN` 180B AutoRound layout.
    #[must_use]
    pub const fn mixed_w3_gu_w4_dn(effective_vram_cap_bytes: usize) -> Self {
        Self {
            max_ctx: 4096,
            lm_head_quant: WeightQuant::W4A16G128,
            has_dynamic_hc: true,
            dhc_quant: WeightQuant::W4A16G128,
            dhc_lowrank: 320,
            dhc_up_k_pad: 384,
            real_ple_mode: true,
            ple_proj_quant: WeightQuant::W4A16G128,
            host_sparse_kv: false,
            effective_vram_cap_bytes,
            gu_dtype: TensorDType::W3A16G64,
            dn_dtype: TensorDType::W4A16G128,
        }
    }
}

/// Breakdown of estimated VRAM and host KV memory footprints for Qwen3.8-Flash-Next.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct VramBudgetEstimate {
    /// Fixed backbone, shared expert, router, LM head, DHC, and PLE GPU projection weights.
    pub backbone_weights_bytes: usize,
    /// Contiguous GDN FP32 recurrent + FP16 conv1d state bytes.
    pub gdn_state_bytes: usize,
    /// QSA L1 VRAM paged KV cache + page table bytes.
    pub kv_vram_bytes: usize,
    /// Host DDR5 sparse KV backing store bytes (`0` when `host_sparse_kv == false`).
    pub kv_host_bytes: usize,
    /// QSA FP32 compressed indexer key cache bytes.
    pub idx_cache_bytes: usize,
    /// Activation, RoPE, PCIe miss staging, and lazy speculative verify workspace bytes.
    pub workspace_bytes: usize,
    /// Total fixed VRAM bytes (`backbone + gdn_state + kv_vram + idx_cache + workspace`).
    pub fixed_vram_bytes: usize,
    /// VRAM cost of adding 1 hot routed expert slot across all layers.
    pub expert_slot_bytes_all_layers: usize,
    /// Recommended average hot expert capacity per layer clamped to `[0, num_experts]`.
    pub recommended_hot_cap: usize,
}

fn expert_proj_parts_bytes(
    dtype: TensorDType,
    n: usize,
    k: usize,
) -> Result<(usize, usize), EngineError> {
    match dtype {
        TensorDType::W3A16G64 => Ok((
            W3A16G64Spec::qweights_bytes(n, k),
            W3A16G64Spec::scales_bytes(n, k),
        )),
        TensorDType::W4A16G128 => Ok((
            W4A16G128Spec::qweight_u32_count(n, k) * 4,
            W4A16G128Spec::scale_f16_count(n, k) * 2,
        )),
        TensorDType::Nvfp4G16 => Ok((
            Nvfp4G16Spec::qweight_u32_count(n, k) * 4,
            Nvfp4G16Spec::scale_u8_count(n, k),
        )),
        _ => Err(EngineError::InvalidBudget(
            "routed expert dtype must be W4A16G128, W3A16G64, or Nvfp4G16",
        )),
    }
}

/// Estimates fixed VRAM footprint and recommended per-layer hot expert capacity.
pub fn estimate_vram_budget(
    cfg: &ModelConfig,
    params: &VramBudgetParams,
) -> Result<VramBudgetEstimate, EngineError> {
    estimate_vram_budget_slots(cfg, params, 1)
}

/// Estimates fixed VRAM footprint and recommended per-layer hot expert capacity for
/// `max_batch_size` (`1..=8`) concurrent continuous-batching slots.
pub fn estimate_vram_budget_slots(
    cfg: &ModelConfig,
    params: &VramBudgetParams,
    max_batch_size: usize,
) -> Result<VramBudgetEstimate, EngineError> {
    cfg.validate()?;
    let slots = max_batch_size.clamp(1, MAX_FLASH_NEXT_BATCH_SIZE);
    let dn_dtype = if params.dn_dtype == TensorDType::F16 {
        params.gu_dtype
    } else {
        params.dn_dtype
    };

    let n_layers = cfg.num_hidden_layers as usize;
    let n_qsa = (0..n_layers)
        .filter(|&l| !cfg.is_gdn_layer(l as u32))
        .count();
    let n_gdn = n_layers.saturating_sub(n_qsa);
    let has_ple = params.real_ple_mode;

    let hidden = cfg.hidden_size as usize;
    let inter = cfg.moe_intermediate_size as usize;
    let (gu_qw_b, gu_sc_b) = expert_proj_parts_bytes(params.gu_dtype, 2 * inter, hidden)?;
    let (dn_qw_b, dn_sc_b) = expert_proj_parts_bytes(dn_dtype, hidden, inter)?;
    let expert_bytes = gu_qw_b + gu_sc_b + dn_qw_b + dn_sc_b;

    let (gdn_qkv, gdn_v) = (cfg.gdn_qkv_dim() as usize, cfg.gdn_v_dim() as usize);
    let (gdn_vh, gdn_hd) = (cfg.gdn_num_v_heads as usize, cfg.gdn_head_dim as usize);
    let gdn_w_per_layer = W4A16G128Spec::total_weight_bytes(gdn_qkv, hidden)
        + W4A16G128Spec::total_weight_bytes(gdn_v, hidden)
        + W4A16G128Spec::total_weight_bytes(hidden, gdn_v)
        + 2 * gdn_vh * hidden * 2
        + (4 * gdn_qkv + 2 * gdn_vh + gdn_hd + 2 * hidden + 48) * 4;

    let (idx_heads, idx_hd) = (
        cfg.qsa_indexer_heads as usize,
        cfg.qsa_indexer_head_dim as usize,
    );
    let idx_qk_dim = if idx_heads > 0 {
        (idx_heads + 1) * idx_hd
    } else {
        0
    };
    let (q_dim, qkv_dim, hd) = (
        cfg.q_dim() as usize,
        cfg.qkv_dim() as usize,
        cfg.head_dim as usize,
    );
    let qsa_w_per_layer = W4A16G128Spec::total_weight_bytes(qkv_dim, hidden)
        + W4A16G128Spec::total_weight_bytes(q_dim, hidden)
        + W4A16G128Spec::total_weight_bytes(hidden, q_dim)
        + if idx_qk_dim > 0 {
            W4A16G128Spec::total_weight_bytes(idx_qk_dim, hidden)
        } else {
            0
        }
        + (2 * hd + 2 * hidden + 300) * 4;

    let shared_inter = cfg.shared_inter as usize;
    let shared_w_per_layer = if shared_inter > 0 {
        W4A16G128Spec::total_weight_bytes(2 * shared_inter, hidden)
            + W4A16G128Spec::total_weight_bytes(hidden, shared_inter)
    } else {
        0
    };
    let active_vocab = cfg.active_lm_head_vocab as usize;
    let lm_bytes = params
        .lm_head_quant
        .total_weight_bytes(active_vocab, hidden);
    let hc_h = 4 * hidden;
    let dhc_bytes = if params.has_dynamic_hc {
        (2 * n_layers + 1)
            * (params
                .dhc_quant
                .total_weight_bytes(params.dhc_lowrank, hc_h)
                + params
                    .dhc_quant
                    .total_weight_bytes(hc_h, params.dhc_up_k_pad)
                + 4 * hc_h * 2
                + hc_h * 4)
    } else {
        0
    };
    let num_experts = cfg.num_experts as usize;
    let router_w_per_layer = num_experts * hidden * 2 + num_experts * 4 + hidden * 2;
    let ple_gpu_bytes = if has_ple {
        params.ple_proj_quant.total_weight_bytes(hc_h, hidden)
            + params.ple_proj_quant.total_weight_bytes(hidden, hidden)
            + 17 * 4 * hidden * 4
    } else {
        0
    };
    let gdn_state_bytes = slots * n_gdn * (gdn_vh * gdn_hd * gdn_hd * 4 + 4 * gdn_qkv * 2);

    let max_ctx = params.max_ctx.max(1);
    let qsa_budget = if cfg.qsa_budget > 0 {
        cfg.qsa_budget as usize
    } else {
        2048
    };
    let data_ht = KvQ4G32Spec::data_bytes_per_head_token(KvQuantMode::Q8_0, hd);
    let scale_ht = KvQ4G32Spec::scale_halves_per_head_token(KvQuantMode::Q8_0, hd);
    let full_pages = max_ctx.div_ceil(KV_PAGE_TOKENS);
    let bytes_per_page =
        n_qsa * 2 * (cfg.num_key_value_heads as usize) * KV_PAGE_TOKENS * (data_ht + scale_ht * 2);
    let (single_kv_vram_bytes, single_kv_host_bytes) = if params.host_sparse_kv {
        let vram_pages = max_ctx
            .min(qsa_budget.max(host_sparse_kv_vram_cap_for_layers(n_qsa)))
            .div_ceil(KV_PAGE_TOKENS);
        (
            vram_pages * bytes_per_page + (vram_pages + full_pages) * 4,
            full_pages * bytes_per_page,
        )
    } else {
        (full_pages * bytes_per_page + full_pages * 4, 0)
    };
    let kv_vram_bytes = slots * single_kv_vram_bytes;
    let kv_host_bytes = slots * single_kv_host_bytes;
    let max_blocks = if cfg.qsa_compress > 0 {
        max_ctx.div_ceil(cfg.qsa_compress as usize)
    } else {
        1
    };
    let idx_cache_bytes = if idx_heads > 0 {
        slots * n_qsa * max_blocks * idx_hd * 4
    } else {
        0
    };
    let extra_ple_hist_bytes = if has_ple && slots > 1 {
        (slots - 1) * align_arena(10 * 4 * hidden * 4)
    } else {
        0
    };
    let (workspace_base, pcie_staging_bytes) = estimate_workspace_bytes(
        cfg,
        params,
        [gu_qw_b, gu_sc_b, dn_qw_b, dn_sc_b],
        max_ctx,
        max_blocks,
        n_layers,
        n_qsa,
        n_gdn,
        has_ple,
    );
    let workspace_without_pcie = workspace_base + extra_ple_hist_bytes;

    let backbone_weights_bytes = n_gdn * gdn_w_per_layer
        + n_qsa * qsa_w_per_layer
        + n_layers * (shared_w_per_layer + router_w_per_layer)
        + lm_bytes
        + dhc_bytes
        + ple_gpu_bytes;
    let fixed_without_pcie = backbone_weights_bytes
        + gdn_state_bytes
        + kv_vram_bytes
        + idx_cache_bytes
        + workspace_without_pcie;
    let expert_slot_bytes_all_layers = n_layers * expert_bytes;
    let all_experts_bytes = num_experts.saturating_mul(expert_slot_bytes_all_layers);

    // When all experts fit in VRAM, `loader/mod.rs` skips PCIe cold-expert staging buffers.
    let (workspace_bytes, fixed_vram_bytes, recommended_hot_cap) = if params
        .effective_vram_cap_bytes
        >= fixed_without_pcie.saturating_add(all_experts_bytes)
    {
        (workspace_without_pcie, fixed_without_pcie, num_experts)
    } else {
        let ws_total = workspace_without_pcie + pcie_staging_bytes;
        let fixed_total = fixed_without_pcie + pcie_staging_bytes;
        let hot_cap = if params.effective_vram_cap_bytes > fixed_total {
            let avail = params.effective_vram_cap_bytes - fixed_total;
            (avail / expert_slot_bytes_all_layers.max(1)).min(num_experts)
        } else {
            0
        };
        (ws_total, fixed_total, hot_cap)
    };

    Ok(VramBudgetEstimate {
        backbone_weights_bytes,
        gdn_state_bytes,
        kv_vram_bytes,
        kv_host_bytes,
        idx_cache_bytes,
        workspace_bytes,
        fixed_vram_bytes,
        expert_slot_bytes_all_layers,
        recommended_hot_cap,
    })
}

fn estimate_workspace_bytes(
    cfg: &ModelConfig,
    params: &VramBudgetParams,
    expert_parts: [usize; 4],
    max_ctx: usize,
    max_blocks: usize,
    n_layers: usize,
    n_qsa: usize,
    n_gdn: usize,
    has_ple: bool,
) -> (usize, usize) {
    let (h, inter) = (cfg.hidden_size as usize, cfg.moe_intermediate_size as usize);
    let (hd, q_dim, qkv_dim) = (
        cfg.head_dim as usize,
        cfg.q_dim() as usize,
        cfg.qkv_dim() as usize,
    );
    let (gdn_qkv, gdn_v) = (cfg.gdn_qkv_dim() as usize, cfg.gdn_v_dim() as usize);
    let (gdn_vh, gdn_hd) = (cfg.gdn_num_v_heads as usize, cfg.gdn_head_dim as usize);
    let (idx_h, idx_hd) = (
        cfg.qsa_indexer_heads as usize,
        cfg.qsa_indexer_head_dim as usize,
    );
    let (top_k, active_vocab) = (
        cfg.num_experts_per_tok as usize,
        cfg.active_lm_head_vocab as usize,
    );
    let qsa_budget = if cfg.qsa_budget > 0 {
        cfg.qsa_budget as usize
    } else {
        2048
    };
    let half_rot = if cfg.partial_rotary_dim > 0 {
        cfg.partial_rotary_dim as usize
    } else {
        hd
    } / 2;
    let idx_qk_ws = if idx_h > 0 { (idx_h + 1) * idx_hd } else { 128 };
    let shared_ws = if cfg.shared_inter > 0 {
        cfg.shared_inter as usize
    } else {
        128
    };
    let (lr_ws, upk_ws) = (params.dhc_lowrank.max(1), params.dhc_up_k_pad.max(128));
    let m = PREFILL_CHUNK_M;

    let phase_ple = 3 * align_arena(m * h * 2) + 2 * align_arena(m * 4 * h * 2);
    let phase_dhc =
        2 * align_arena(m * 4 * h * 2) + align_arena(m * lr_ws * 2) + align_arena(m * upk_ws * 2);
    let phase_gdn = align_arena(m * h * 2)
        + 2 * align_arena(m * gdn_qkv * 2)
        + 2 * align_arena(m * gdn_v * 2)
        + 2 * align_arena(m * gdn_vh * 2);
    let phase_qsa = align_arena(m * h * 2)
        + align_arena(m * qkv_dim * 2)
        + 3 * align_arena(m * q_dim * 2)
        + align_arena(m * idx_qk_ws * 2);
    let phase_scratch = phase_ple
        .max(phase_dhc)
        .max(phase_gdn)
        .max(phase_qsa)
        .max(align_arena(m * top_k * h * 4));

    let mut ws = 2 * align_arena(max_ctx * half_rot * 4)
        + align_arena(m * 4 * h * 2)
        + 5 * align_arena(m * h * 2)
        + 2 * align_arena(m * 16)
        + align_arena(phase_scratch)
        + align_arena(MAX_VERIFY_M * 4 * 128 * 4)
        + align_arena(MAX_VERIFY_M * 128 * 4)
        + align_arena(MAX_VERIFY_M * max_blocks * 4)
        + align_arena(MAX_VERIFY_M * qsa_budget * 4)
        + align_arena(MAX_VERIFY_M * 4)
        + align_arena(SIZEOF_QSA_STEP_BUFFER)
        + align_arena(m * shared_ws * 2)
        + align_arena(m * top_k * inter * 2)
        + align_arena(m * (cfg.num_experts as usize) * 4)
        + align_arena(SIZEOF_ROUTED_PACK)
        + align_arena(SIZEOF_DISPATCH_PACK)
        + 2 * align_arena(MAX_VERIFY_M * 64 * 4);
    let pcie_staging_bytes = align_arena(MAX_PCIE_MISSES * expert_parts[0])
        + align_arena(MAX_PCIE_MISSES * expert_parts[1])
        + align_arena(MAX_PCIE_MISSES * expert_parts[2])
        + align_arena(MAX_PCIE_MISSES * expert_parts[3]);

    ws += align_arena(active_vocab * 4) + align_arena(active_vocab * 2) + 2 * align_arena(4);

    if n_gdn > 0 {
        ws += align_arena(n_gdn * 4 * gdn_qkv * 2)
            + align_arena(n_gdn * gdn_vh * gdn_hd * gdn_hd * 4)
            + align_arena(n_gdn * MAX_VERIFY_M * gdn_qkv * 2)
            + 2 * align_arena(n_gdn * MAX_VERIFY_M * gdn_vh * 2);
    }
    if has_ple {
        ws += align_arena(10 * 4 * h * 4);
    }
    if n_qsa > 0 && idx_h > 0 && idx_hd > 0 {
        ws += align_arena(n_qsa * MAX_VERIFY_M * idx_hd * 4)
            + align_arena(n_qsa * MAX_VERIFY_M * (idx_h + 1) * idx_hd * 2);
    }
    // Actual lazy `VerifyWorkspace` logits + top-k + aux hidden buffers (`verify_ws.rs`).
    ws += align_arena(MAX_VERIFY_M * active_vocab * 2)
        + align_arena(MAX_VERIFY_M * EAGLE3_MAX_AUX_LAYERS * h * 2);
    ws += align_arena(SIZEOF_PREFILL_MOE_META)
        + align_arena(SIZEOF_MOE_BATCH_META)
        + align_arena(SIZEOF_PREFILL_ROUTED_PACK)
        + align_arena(SIZEOF_BATCH_ROUTED_PACK)
        + align_arena(SIZEOF_DEVICE_HOT_BATCH_META);
    if n_layers >= 16 {
        ws += 8 * VRAM_MIB;
    }
    (ws, pcie_staging_bytes)
}

/// Plans per-layer hot expert capacities using empirical counts or the 48-layer R60 prior.
pub fn plan_nonuniform_hot_caps(
    cfg: &ModelConfig,
    hot_cap: usize,
    nonuniform_slots: bool,
    persisted_hot_counts: Option<&[u64]>,
) -> Result<Vec<u32>, EngineError> {
    let n_layers = cfg.num_hidden_layers as usize;
    let total_e = cfg.num_experts as usize;
    let clamped_cap = hot_cap.min(total_e);
    let uniform = vec![clamped_cap as u32; n_layers];

    if !nonuniform_slots || clamped_cap == 0 || clamped_cap >= total_e || n_layers == 0 {
        return Ok(uniform);
    }

    let min_cap = if clamped_cap >= 64 {
        64
    } else {
        (clamped_cap / 2).max(1) as u32
    };
    let max_cap = if clamped_cap >= 64 {
        ((clamped_cap * 3 / 2) as u32).max(192)
    } else {
        (clamped_cap * 2) as u32
    }
    .min(cfg.num_experts);
    let total_slots = (n_layers as u64) * (clamped_cap as u64);

    if let Some(counts) = persisted_hot_counts {
        if counts.len() == n_layers * total_e && min_cap <= max_cap {
            let empirical = compute_greedy_waterfill_caps(
                counts,
                n_layers,
                total_e,
                total_slots,
                min_cap,
                max_cap,
                64,
            );
            if !empirical.is_empty() {
                return Ok(empirical);
            }
        }
    }

    if n_layers == 48 && total_e >= 192 && (64..=total_e).contains(&clamped_cap) {
        return Ok(compute_nonuniform_layer_caps(
            &QWEN38_FLASH_NEXT_48_LAYER_WEIGHTS,
            total_slots,
            min_cap,
            max_cap,
        )?);
    }

    Ok(uniform)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn multi_slot_180b_budget_scales_state_and_trims_hot_cap_cleanly() {
        let cfg = ModelConfig::qwen38_flash_next();
        let cap_1538 = 15_744 * VRAM_MIB;
        let params = VramBudgetParams {
            max_ctx: 16_384,
            host_sparse_kv: true,
            ..VramBudgetParams::mixed_w3_gu_w4_dn(cap_1538)
        };

        let est_b1_default = estimate_vram_budget(&cfg, &params).unwrap();
        let est_b1 = estimate_vram_budget_slots(&cfg, &params, 1).unwrap();
        assert_eq!(est_b1, est_b1_default);

        let est_b2 = estimate_vram_budget_slots(&cfg, &params, 2).unwrap();
        let est_b4 = estimate_vram_budget_slots(&cfg, &params, 4).unwrap();

        assert_eq!(est_b2.gdn_state_bytes, est_b1.gdn_state_bytes * 2);
        assert_eq!(est_b4.gdn_state_bytes, est_b1.gdn_state_bytes * 4);
        assert_eq!(est_b2.kv_vram_bytes, est_b1.kv_vram_bytes * 2);
        assert_eq!(est_b4.kv_vram_bytes, est_b1.kv_vram_bytes * 4);
        assert_eq!(est_b2.idx_cache_bytes, est_b1.idx_cache_bytes * 2);
        assert_eq!(est_b4.idx_cache_bytes, est_b1.idx_cache_bytes * 4);

        let trim_b2 = est_b1.recommended_hot_cap - est_b2.recommended_hot_cap;
        let trim_b4 = est_b1.recommended_hot_cap - est_b4.recommended_hot_cap;
        assert!(
            (2..=5).contains(&trim_b2),
            "unexpected B=2 hot_cap trim: {trim_b2}"
        );
        assert!(
            (8..=12).contains(&trim_b4),
            "unexpected B=4 hot_cap trim: {trim_b4}"
        );

        let total_b4 = est_b4.fixed_vram_bytes
            + est_b4.recommended_hot_cap * est_b4.expert_slot_bytes_all_layers;
        assert!(
            total_b4 <= cap_1538,
            "B=4 VRAM {total_b4} exceeds cap {cap_1538}"
        );
    }

    #[test]
    fn multi_slot_180b_budget_scales_cleanly_for_b6_and_b8_at_32k_ctx() {
        let cfg = ModelConfig::qwen38_flash_next();
        let cap_1538 = 15_744 * VRAM_MIB;
        let params = VramBudgetParams {
            max_ctx: 32_768,
            host_sparse_kv: true,
            ..VramBudgetParams::mixed_w3_gu_w4_dn(cap_1538)
        };

        let est_b1 = estimate_vram_budget_slots(&cfg, &params, 1).unwrap();
        let est_b4 = estimate_vram_budget_slots(&cfg, &params, 4).unwrap();
        let est_b6 = estimate_vram_budget_slots(&cfg, &params, 6).unwrap();
        let est_b8 = estimate_vram_budget_slots(&cfg, &params, 8).unwrap();
        let est_b12 = estimate_vram_budget_slots(&cfg, &params, 12).unwrap();

        assert_eq!(est_b6.gdn_state_bytes, est_b1.gdn_state_bytes * 6);
        assert_eq!(est_b8.gdn_state_bytes, est_b1.gdn_state_bytes * 8);
        assert_eq!(est_b6.kv_vram_bytes, est_b1.kv_vram_bytes * 6);
        assert_eq!(est_b8.kv_vram_bytes, est_b1.kv_vram_bytes * 8);
        assert_eq!(est_b6.idx_cache_bytes, est_b1.idx_cache_bytes * 6);
        assert_eq!(est_b8.idx_cache_bytes, est_b1.idx_cache_bytes * 8);
        assert_eq!(
            est_b12, est_b8,
            "batch sizes above MAX_FLASH_NEXT_BATCH_SIZE must clamp to 8"
        );

        assert!(est_b4.recommended_hot_cap > est_b6.recommended_hot_cap);
        assert!(est_b6.recommended_hot_cap > est_b8.recommended_hot_cap);
        assert!(
            est_b8.recommended_hot_cap >= 80,
            "expected >= 80 hot experts/L at B=8, got {}",
            est_b8.recommended_hot_cap
        );

        let total_b6 = est_b6.fixed_vram_bytes
            + est_b6.recommended_hot_cap * est_b6.expert_slot_bytes_all_layers;
        let total_b8 = est_b8.fixed_vram_bytes
            + est_b8.recommended_hot_cap * est_b8.expert_slot_bytes_all_layers;
        assert!(
            total_b6 <= cap_1538,
            "B=6 VRAM {total_b6} exceeds cap {cap_1538}"
        );
        assert!(
            total_b8 <= cap_1538,
            "B=8 VRAM {total_b8} exceeds cap {cap_1538}"
        );
    }

    #[test]
    fn q8_vs_w4_budget_deltas_match_quant_specs_for_dhc_and_lm_head() {
        use xedeek_core::quant::q8::Q8G128Spec;

        let cfg = ModelConfig::qwen38_flash_next();
        let cap = 15_744 * VRAM_MIB;
        let base = VramBudgetParams::mixed_w3_gu_w4_dn(cap);

        let est_w4 = estimate_vram_budget(&cfg, &base).unwrap();
        let est_q8_dhc = estimate_vram_budget(
            &cfg,
            &VramBudgetParams {
                dhc_quant: WeightQuant::Q8G128,
                ..base
            },
        )
        .unwrap();
        let est_q8_lm = estimate_vram_budget(
            &cfg,
            &VramBudgetParams {
                lm_head_quant: WeightQuant::Q8G128,
                ..base
            },
        )
        .unwrap();
        let est_q8_both = estimate_vram_budget(
            &cfg,
            &VramBudgetParams {
                dhc_quant: WeightQuant::Q8G128,
                lm_head_quant: WeightQuant::Q8G128,
                ..base
            },
        )
        .unwrap();

        let n_layers = cfg.num_hidden_layers as usize;
        let hidden = cfg.hidden_size as usize;
        let hc_h = 4 * hidden;
        let vocab = cfg.active_lm_head_vocab as usize;

        let expected_dhc_delta = (2 * n_layers + 1)
            * ((Q8G128Spec::total_weight_bytes(base.dhc_lowrank, hc_h)
                - W4A16G128Spec::total_weight_bytes(base.dhc_lowrank, hc_h))
                + (Q8G128Spec::total_weight_bytes(hc_h, base.dhc_up_k_pad)
                    - W4A16G128Spec::total_weight_bytes(hc_h, base.dhc_up_k_pad)));
        let expected_lm_delta = Q8G128Spec::total_weight_bytes(vocab, hidden)
            - W4A16G128Spec::total_weight_bytes(vocab, hidden);

        assert_eq!(
            est_q8_dhc.backbone_weights_bytes - est_w4.backbone_weights_bytes,
            expected_dhc_delta,
        );
        assert_eq!(
            est_q8_dhc.fixed_vram_bytes - est_w4.fixed_vram_bytes,
            expected_dhc_delta,
        );
        assert_eq!(
            est_q8_lm.backbone_weights_bytes - est_w4.backbone_weights_bytes,
            expected_lm_delta,
        );
        assert_eq!(
            est_q8_lm.fixed_vram_bytes - est_w4.fixed_vram_bytes,
            expected_lm_delta,
        );
        assert_eq!(
            est_q8_both.fixed_vram_bytes - est_w4.fixed_vram_bytes,
            expected_dhc_delta + expected_lm_delta,
        );
    }

    #[test]
    fn nvfp4_budget_uses_nvfp4_spec_for_routed_experts_and_lm_head() {
        let cfg = ModelConfig::qwen38_flash_next();
        let cap = 15_744 * VRAM_MIB;
        let base = VramBudgetParams::mixed_w3_gu_w4_dn(cap);

        let est_w4 = estimate_vram_budget(&cfg, &base).unwrap();
        let est_nv = estimate_vram_budget(
            &cfg,
            &VramBudgetParams {
                lm_head_quant: WeightQuant::Nvfp4G16,
                gu_dtype: TensorDType::Nvfp4G16,
                dn_dtype: TensorDType::Nvfp4G16,
                ..base
            },
        )
        .unwrap();

        let n_layers = cfg.num_hidden_layers as usize;
        let hidden = cfg.hidden_size as usize;
        let inter = cfg.moe_intermediate_size as usize;
        let vocab = cfg.active_lm_head_vocab as usize;
        let expected_slot = n_layers
            * (Nvfp4G16Spec::total_weight_bytes(2 * inter, hidden)
                + Nvfp4G16Spec::total_weight_bytes(hidden, inter));
        assert_eq!(est_nv.expert_slot_bytes_all_layers, expected_slot);

        let expected_lm_delta = Nvfp4G16Spec::total_weight_bytes(vocab, hidden)
            - W4A16G128Spec::total_weight_bytes(vocab, hidden);
        assert_eq!(
            est_nv.backbone_weights_bytes - est_w4.backbone_weights_bytes,
            expected_lm_delta,
        );
    }

    #[test]
    fn qwen4_35b_a3b_w3gu_w4dn_fits_full_resident_with_embedded_mtp_on_calibrated_a770() {
        let mut cfg = ModelConfig::qwen4_35b_a3b();
        cfg.normalize_active_vocab();
        // Calibrated A770 safe cap (15,744 MiB) minus tight Qwen4 MTP reserve (~426 MiB).
        let mtp_reserve = 426 * VRAM_MIB;
        let effective_cap = 15_744 * VRAM_MIB - mtp_reserve;
        let params = VramBudgetParams {
            max_ctx: 8_192,
            lm_head_quant: WeightQuant::Q8G128,
            has_dynamic_hc: true,
            dhc_quant: WeightQuant::W4A16G128,
            dhc_lowrank: 256,
            dhc_up_k_pad: 256,
            real_ple_mode: true,
            ple_proj_quant: WeightQuant::W4A16G128,
            host_sparse_kv: false,
            effective_vram_cap_bytes: effective_cap,
            gu_dtype: TensorDType::W3A16G64,
            dn_dtype: TensorDType::W4A16G128,
        };
        let est = estimate_vram_budget(&cfg, &params).unwrap();
        assert_eq!(
            est.recommended_hot_cap, 256,
            "Qwen4-35B-A3B W3_GU_W4_DN + Q8 lm_head + embedded MTP must fit 256/256 full-resident under 15.375 GiB"
        );
        assert!(
            est.fixed_vram_bytes + 256 * est.expert_slot_bytes_all_layers <= effective_cap,
            "budget total exceeded effective cap"
        );

        // Linux `xe` reports ~15,864 MiB `global_mem_bytes` on 16 GiB Arc A770 after driver reserve;
        // calibrated `15,744 MiB` (`15.375 GiB`) must not be double-clamped below `safe_cap_mb`.
        let xe_reported_vram = 15_864 * VRAM_MIB;
        let resolved = compute_auto_vram_cap_bytes(
            xe_reported_vram,
            xe_reported_vram,
            DEFAULT_VRAM_HEADROOM_BYTES,
            15_744 * VRAM_MIB,
            mtp_reserve,
        );
        assert_eq!(resolved, effective_cap);
    }
}
