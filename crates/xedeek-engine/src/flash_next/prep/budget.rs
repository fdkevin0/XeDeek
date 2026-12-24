//! VRAM budget estimation and 48-layer non-uniform hot-slot water-fill planner.

use crate::flash_next::model_config_types::{ColdExpertBackingOverride, MAX_FLASH_NEXT_BATCH_SIZE};
pub use crate::flash_next::model_config_types::{MAX_PCIE_MISSES, PREFILL_CHUNK_M};
use crate::flash_next::moe_packs::{
    DEV_HOT_META_SIZE_BYTES as SIZEOF_DEVICE_HOT_BATCH_META, SIZEOF_BATCH_ROUTED_PACK,
    SIZEOF_DISPATCH_PACK, SIZEOF_MOE_BATCH_META, SIZEOF_PREFILL_MOE_META,
    SIZEOF_PREFILL_ROUTED_PACK, SIZEOF_QSA_STEP_BUFFER, SIZEOF_ROUTED_PACK,
};
use crate::flash_next::prep::ple_table::{PLE_CACHE_SETS, PLE_CACHE_WAYS};
use crate::flash_next::prep::qsa_cold_pool::{
    DEFAULT_QSA_COLD_WINDOW_PAGES, DEFAULT_QSA_NVME_THRESHOLD_TOKENS,
};
use crate::kv::KV_PAGE_TOKENS;
use crate::linear_dispatch::WeightQuant;
use crate::policy::{compute_greedy_waterfill_caps, compute_nonuniform_layer_caps};
use crate::EngineError;
use xedeek_core::quant::kv_q4::{KvQ4G32Spec, KvQuantMode};
use xedeek_core::quant::nvfp4::Nvfp4G16Spec;
use xedeek_core::quant::w3a16::W3A16G64Spec;
use xedeek_core::quant::w4a16::W4A16G128Spec;
use xedeek_core::{ModelConfig, TensorDType, EAGLE3_MAX_AUX_LAYERS};
use xedeek_hf::{HfDirManifest, HfDynamicHcMeta, PleRamQuant};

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
pub use crate::causal_target::MAX_VERIFY_M;

pub(crate) const MAX_FUSED_VERIFY_M: usize = 4;

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum PrefillPlan {
    Chunked(usize),
    /// Use decode reductions in the unfinished KV page, including after a cache hit.
    PageTail,
}

impl PrefillPlan {
    pub(crate) const fn chunk_size(self) -> usize {
        match self {
            Self::Chunked(n) => n,
            Self::PageTail => PREFILL_CHUNK_M,
        }
    }

    pub(crate) fn is_target_tile(self, m: usize) -> bool {
        self == Self::PageTail && m <= MAX_FUSED_VERIFY_M
    }

    pub(crate) const fn wide_end(self, len: usize) -> Option<usize> {
        match self {
            Self::PageTail => Some(len / KV_PAGE_TOKENS * KV_PAGE_TOKENS),
            Self::Chunked(_) => None,
        }
    }
}

/// Returns the VRAM KV token cap for `num_kv_layers` QSA layers (`32,768` when `<= 7`, `16,384` otherwise).
#[must_use]
pub const fn host_sparse_kv_vram_cap_for_layers(num_kv_layers: usize) -> usize {
    if num_kv_layers <= 7 {
        HOST_SPARSE_KV_VRAM_CAP_TOKENS * 2
    } else {
        HOST_SPARSE_KV_VRAM_CAP_TOKENS
    }
}

/// Cold-start calibrated 48-layer marginal-gain slot weights for Qwen3.8-Flash-Next 180B.
pub const QWEN38_FLASH_NEXT_48_LAYER_WEIGHTS: [f32; 48] = [
    1.4513, 1.2655, 1.2212, 0.7611, 0.7699, 1.0088, 1.2301, 1.1593, 0.9735, 0.7965, 1.1681, 0.9558,
    1.0708, 1.1681, 1.0177, 0.6460, 0.8230, 1.0000, 1.2301, 0.9912, 0.9292, 1.0973, 1.2389, 0.7788,
    1.0177, 0.9027, 1.2124, 1.0354, 1.1504, 1.0088, 1.1150, 0.6903, 0.7876, 1.0265, 1.2566, 0.9204,
    0.9735, 1.0354, 1.1150, 0.7522, 0.8230, 0.9027, 0.9646, 0.8142, 0.8938, 0.9204, 0.9823, 0.9469,
];

#[inline]
pub(crate) const fn align_arena(n: usize) -> usize {
    n.div_ceil(VRAM_ARENA_ALIGN) * VRAM_ARENA_ALIGN
}

#[inline]
const fn align_arena_sum(sizes: &[usize]) -> usize {
    let (mut i, mut acc) = (0, 0);
    while i < sizes.len() {
        acc += align_arena(sizes[i]);
        i += 1;
    }
    acc
}

const FIXED_WS_ARENA_BYTES: usize = align_arena_sum(&[
    MAX_VERIFY_M * 2048,
    MAX_VERIFY_M * 512,
    MAX_VERIFY_M * 4,
    SIZEOF_QSA_STEP_BUFFER,
    SIZEOF_ROUTED_PACK,
    SIZEOF_DISPATCH_PACK,
    SIZEOF_PREFILL_MOE_META,
    SIZEOF_MOE_BATCH_META,
    SIZEOF_PREFILL_ROUTED_PACK,
    SIZEOF_BATCH_ROUTED_PACK,
    SIZEOF_DEVICE_HOT_BATCH_META,
]) + 2
    * (align_arena(PREFILL_CHUNK_M * 16) + align_arena(MAX_VERIFY_M * 256) + align_arena(4));

#[inline]
const fn nz_or(v: u32, default: usize) -> usize {
    if v > 0 {
        v as usize
    } else {
        default
    }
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
            cap = cap.min(global_mem_bytes.saturating_sub(MIN_VRAM_DRIVER_RESERVE_BYTES));
        }
    } else if global_mem_bytes > 0 {
        // Explicit/calibrated caps already include their safety margin; clamp only at `global_mem_bytes`.
        cap = cap.min(global_mem_bytes);
    }
    cap.saturating_sub(extra_reserve_bytes)
}

/// Input parameters for [`estimate_vram_budget`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VramBudgetParams {
    /// Maximum context length in tokens.
    pub max_ctx: usize,
    /// LM head weight format.
    pub lm_head_quant: WeightQuant,
    /// True when `DHC1`/`DHC2` dynamic Hyper-Connections weights are active.
    pub has_dynamic_hc: bool,
    /// Dynamic Hyper-Connections projection format.
    pub dhc_quant: WeightQuant,
    /// DHC low-rank projection dimension (typically `320`).
    pub dhc_lowrank: usize,
    /// Padded DHC up-projection K dimension (`dhc_lowrank` for FP16, aligned to 128 for W4/Q8).
    pub dhc_up_k_pad: usize,
    /// True when real Layer-1 PLE N-gram lookup is active.
    pub ple_mode: bool,
    /// Real Layer-1 PLE projection format.
    pub ple_proj_quant: WeightQuant,
    /// True when 12-layer QSA KV cache spills to pinned host DDR5 beyond 16K VRAM slots.
    pub host_sparse_kv: bool,
    /// Target effective VRAM cap in bytes.
    pub effective_vram_cap_bytes: usize,
    /// Optional exact summed DHC weight bytes across all layers and `final_dhc`
    /// (overrides uniform `(2*L + 1) * dhc_quant` extrapolation when set).
    pub dhc_weights_bytes_override: Option<usize>,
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
            ple_mode: true,
            ple_proj_quant: WeightQuant::W4A16G128,
            host_sparse_kv: false,
            effective_vram_cap_bytes,
            dhc_weights_bytes_override: None,
            gu_dtype: TensorDType::W3A16G64,
            dn_dtype: TensorDType::W4A16G128,
        }
    }
}

/// Exact byte cost of one Dynamic HC-4 block (down + up + norm + optional inject weights).
#[must_use]
pub fn dhc_block_weight_bytes(
    quant: WeightQuant,
    lowrank: usize,
    up_k_pad: usize,
    hc_hidden: usize,
    has_inject: bool,
) -> usize {
    quant.total_weight_bytes(lowrank, hc_hidden)
        + quant.total_weight_bytes(hc_hidden, up_k_pad)
        + 4 * hc_hidden
        + usize::from(has_inject) * 8 * hc_hidden
}

/// Aggregated per-block Dynamic HC-4 precision, workspace bounds, and exact total weight bytes.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct ManifestDhcSummary {
    /// `true` when at least one per-layer or final DHC block is present.
    pub has_dynamic_hc: bool,
    /// DHC fallback format, or W4 when all blocks are packed.
    pub representative_quant: WeightQuant,
    /// Maximum `lowrank` across all discovered DHC blocks.
    pub max_lowrank: usize,
    /// Maximum `up_k_pad` across all discovered DHC blocks.
    pub max_up_k_pad: usize,
    /// Exact summed weight bytes across all per-layer (`attn` + `mlp`) and `final` DHC blocks.
    pub total_weight_bytes: usize,
}

/// Computes exact DHC weight bytes and max workspace dimensions across all layers and `final_dhc`.
pub fn summarize_manifest_dhc(manifest: &HfDirManifest) -> Result<ManifestDhcSummary, EngineError> {
    let hc_h = 4 * (manifest.config.hidden_size as usize);
    let nl = manifest.config.num_hidden_layers as usize;
    let mut out = ManifestDhcSummary::default();
    let mut add_block = |dm: HfDynamicHcMeta| -> Result<(), EngineError> {
        let q = WeightQuant::from_tensor_dtype(dm.dtype)?;
        out.has_dynamic_hc = true;
        if q != WeightQuant::W4A16G128 {
            out.representative_quant = q;
        }
        out.max_lowrank = out.max_lowrank.max(dm.lowrank);
        out.max_up_k_pad = out.max_up_k_pad.max(dm.up_k_pad);
        out.total_weight_bytes +=
            dhc_block_weight_bytes(q, dm.lowrank, dm.up_k_pad, hc_h, dm.has_inject);
        Ok(())
    };
    for l in 0..nl {
        let attn = manifest.layer_dhc.get(l).copied().flatten();
        let mlp = manifest.layer_mlp_dhc.get(l).copied().flatten().or(attn);
        if let Some(am) = attn {
            add_block(am)?;
        }
        if let Some(mm) = mlp {
            add_block(mm)?;
        }
    }
    if let Some(fm) = manifest.final_dhc {
        add_block(fm)?;
    }
    Ok(out)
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

/// Estimates fixed VRAM and per-layer hot expert capacity with W4 attention and shared experts.
pub fn estimate_vram_budget(
    cfg: &ModelConfig,
    params: &VramBudgetParams,
) -> Result<VramBudgetEstimate, EngineError> {
    estimate_vram_budget_slots(cfg, params, 1, WeightQuant::W4A16G128)
}

struct BudgetDims {
    slots: usize,
    nl: usize,
    n_qsa: usize,
    n_gdn: usize,
    h: usize,
    hc_h: usize,
    inter: usize,
    num_e: usize,
    gdn_qkv: usize,
    gdn_v: usize,
    gdn_vh: usize,
    gdn_hd: usize,
    idx_h: usize,
    idx_hd: usize,
    idx_qk: usize,
    q_dim: usize,
    qkv_dim: usize,
    hd: usize,
    top_k: usize,
    vocab: usize,
    si: usize,
    max_ctx: usize,
    qsa_budget: usize,
    max_blk: usize,
}

impl BudgetDims {
    fn new(cfg: &ModelConfig, params: &VramBudgetParams, max_batch_size: usize) -> Self {
        let nl = cfg.num_hidden_layers as usize;
        let n_qsa = (0..nl).filter(|&l| !cfg.is_gdn_layer(l as u32)).count();
        let h = cfg.hidden_size as usize;
        let idx_h = cfg.qsa_indexer_heads as usize;
        let idx_hd = cfg.qsa_indexer_head_dim as usize;
        let max_ctx = params.max_ctx.max(1);
        let max_blk = if cfg.qsa_compress > 0 {
            max_ctx.div_ceil(cfg.qsa_compress as usize)
        } else {
            1
        };
        Self {
            slots: max_batch_size.clamp(1, MAX_FLASH_NEXT_BATCH_SIZE),
            nl,
            n_qsa,
            n_gdn: nl - n_qsa,
            h,
            hc_h: 4 * h,
            inter: cfg.moe_intermediate_size as usize,
            num_e: cfg.num_experts as usize,
            gdn_qkv: cfg.gdn_qkv_dim() as usize,
            gdn_v: cfg.gdn_v_dim() as usize,
            gdn_vh: cfg.gdn_num_v_heads as usize,
            gdn_hd: cfg.gdn_head_dim as usize,
            idx_h,
            idx_hd,
            idx_qk: usize::from(idx_h > 0) * (idx_h + 1) * idx_hd,
            q_dim: cfg.q_dim() as usize,
            qkv_dim: cfg.qkv_dim() as usize,
            hd: cfg.head_dim as usize,
            top_k: cfg.num_experts_per_tok as usize,
            vocab: cfg.active_lm_head_vocab as usize,
            si: cfg.shared_inter as usize,
            max_ctx,
            qsa_budget: nz_or(cfg.qsa_budget, 2048),
            max_blk,
        }
    }
}

fn estimate_backbone_weights_bytes(
    d: &BudgetDims,
    params: &VramBudgetParams,
    projection: WeightQuant,
) -> usize {
    // Conservatively budget native projections at FP16 even when some are packed.
    let linear = |n, k| projection.total_weight_bytes(n, k);
    let gdn_w = linear(d.gdn_qkv, d.h)
        + linear(d.gdn_v, d.h)
        + linear(d.h, d.gdn_v)
        + 4 * d.gdn_vh * d.h
        + (4 * d.gdn_qkv + 2 * d.gdn_vh + d.gdn_hd + 2 * d.h + 48) * 4;
    let qsa_w = linear(d.qkv_dim, d.h)
        + linear(d.q_dim, d.h)
        + linear(d.h, d.q_dim)
        + usize::from(d.idx_qk > 0) * linear(d.idx_qk, d.h)
        + (2 * d.hd + 2 * d.h + 300) * 4;
    let shared_w = if d.si > 0 {
        linear(2 * d.si, d.h) + linear(d.h, d.si)
    } else {
        0
    };
    let router_w = d.num_e * (2 * d.h + 4) + 2 * d.h;
    let dhc_w = if let Some(exact) = params.dhc_weights_bytes_override {
        exact
    } else {
        let dhc_q = params.dhc_quant;
        usize::from(params.has_dynamic_hc)
            * (2 * d.nl + 1)
            * (dhc_q.total_weight_bytes(params.dhc_lowrank, d.hc_h)
                + dhc_q.total_weight_bytes(d.hc_h, params.dhc_up_k_pad)
                + 12 * d.hc_h)
    };
    let ple_q = params.ple_proj_quant;
    let ple_w = usize::from(params.ple_mode)
        * (ple_q.total_weight_bytes(d.hc_h, d.h) + ple_q.total_weight_bytes(d.h, d.h) + 272 * d.h);
    d.n_gdn * gdn_w
        + d.n_qsa * qsa_w
        + d.nl * (shared_w + router_w)
        + params.lm_head_quant.total_weight_bytes(d.vocab, d.h)
        + dhc_w
        + ple_w
}

fn estimate_kv_bytes(
    cfg: &ModelConfig,
    d: &BudgetDims,
    params: &VramBudgetParams,
) -> (usize, usize) {
    let full_p = d.max_ctx.div_ceil(KV_PAGE_TOKENS);
    let q8_ht = KvQ4G32Spec::data_bytes_per_head_token(KvQuantMode::Q8_0, d.hd)
        + KvQ4G32Spec::scale_halves_per_head_token(KvQuantMode::Q8_0, d.hd) * 2;
    let bpp = d.n_qsa * 2 * (cfg.num_key_value_heads as usize) * KV_PAGE_TOKENS * q8_ht;
    let (kv_v1, kv_h1) = if params.host_sparse_kv {
        let vcap = d
            .qsa_budget
            .max(host_sparse_kv_vram_cap_for_layers(d.n_qsa));
        let vp = d.max_ctx.min(vcap).div_ceil(KV_PAGE_TOKENS);
        if d.max_ctx > DEFAULT_QSA_NVME_THRESHOLD_TOKENS {
            let win = DEFAULT_QSA_COLD_WINDOW_PAGES.min(full_p);
            (vp * bpp + (vp * 2 + full_p + win) * 4, win * bpp)
        } else {
            (vp * bpp + (vp + full_p) * 4, full_p * bpp)
        }
    } else {
        (full_p * bpp + full_p * 4, 0)
    };
    (d.slots * kv_v1, d.slots * kv_h1)
}

fn estimate_workspace_arena_bytes(
    cfg: &ModelConfig,
    d: &BudgetDims,
    params: &VramBudgetParams,
) -> usize {
    let (m, vm, half_rot) = (
        PREFILL_CHUNK_M,
        MAX_VERIFY_M,
        nz_or(cfg.partial_rotary_dim, d.hd) / 2,
    );
    let (iqk_ws, sh_ws) = (
        if d.idx_qk > 0 { d.idx_qk } else { 128 },
        nz_or(cfg.shared_inter, 128),
    );
    let (lr_ws, upk_ws) = (params.dhc_lowrank.max(1), params.dhc_up_k_pad.max(128));
    let (a, a_mh, a_mhc) = (
        align_arena,
        align_arena(m * d.h * 2),
        align_arena(m * d.hc_h * 2),
    );
    let phase = [
        3 * a_mh + 2 * a_mhc,
        2 * a_mhc + a(m * lr_ws * 2) + a(m * upk_ws * 2),
        a_mh + 2 * (a(m * d.gdn_qkv * 2) + a(m * d.gdn_v * 2) + a(m * d.gdn_vh * 2)),
        a_mh + a(m * d.qkv_dim * 2) + 3 * a(m * d.q_dim * 2) + a(m * iqk_ws * 2),
        a(m * d.top_k * d.h * 4),
        a(vm * d.vocab * 4) + a(vm * d.vocab * 2),
    ]
    .into_iter()
    .max()
    .unwrap_or(0);
    let mut ws = FIXED_WS_ARENA_BYTES
        + a_mhc
        + a(phase)
        + 5 * a_mh
        + 2 * a(d.max_ctx * half_rot * 4)
        + align_arena_sum(&[
            vm * d.max_blk * 4,
            vm * d.qsa_budget * 4,
            m * sh_ws * 2,
            m * d.top_k * d.inter * 2,
            m * d.num_e * 4,
            vm * EAGLE3_MAX_AUX_LAYERS * d.h * 2,
        ]);
    if d.n_gdn > 0 {
        ws += align_arena_sum(&[
            d.n_gdn * 8 * d.gdn_qkv,
            d.n_gdn * d.gdn_vh * d.gdn_hd * d.gdn_hd * 4,
            d.n_gdn * vm * d.gdn_qkv * 2,
        ]) + 2 * a(d.n_gdn * vm * d.gdn_vh * 2);
    }
    if params.ple_mode {
        ws += d.slots * a(40 * d.hc_h);
    }
    if d.n_qsa > 0 && d.idx_h > 0 && d.idx_hd > 0 {
        ws += a(d.n_qsa * vm * d.idx_hd * 4) + a(d.n_qsa * vm * (d.idx_h + 1) * d.idx_hd * 2);
    }
    if d.nl >= 16 {
        ws += 8 * VRAM_MIB;
    }
    ws
}

/// Estimates fixed VRAM and per-layer hot expert capacity for `max_batch_size` (`1..=8`)
/// continuous-batching slots with `projection` format for attention and shared experts.
pub(crate) fn estimate_vram_budget_slots(
    cfg: &ModelConfig,
    params: &VramBudgetParams,
    max_batch_size: usize,
    projection: WeightQuant,
) -> Result<VramBudgetEstimate, EngineError> {
    cfg.validate()?;
    let d = BudgetDims::new(cfg, params, max_batch_size);
    let dn_dt = if params.dn_dtype == TensorDType::F16 {
        params.gu_dtype
    } else {
        params.dn_dtype
    };
    let (gu_qw, gu_sc) = expert_proj_parts_bytes(params.gu_dtype, 2 * d.inter, d.h)?;
    let (dn_qw, dn_sc) = expert_proj_parts_bytes(dn_dt, d.h, d.inter)?;

    let backbone_weights_bytes = estimate_backbone_weights_bytes(&d, params, projection);
    let gdn_state_bytes = d.slots * d.n_gdn * (d.gdn_vh * d.gdn_hd * d.gdn_hd * 4 + 8 * d.gdn_qkv);
    let (kv_vram_bytes, kv_host_bytes) = estimate_kv_bytes(cfg, &d, params);
    let idx_cache_bytes = usize::from(d.idx_h > 0) * d.slots * d.n_qsa * d.max_blk * d.idx_hd * 4;
    let ws = estimate_workspace_arena_bytes(cfg, &d, params);

    let pcie = align_arena_sum(&[gu_qw, gu_sc, dn_qw, dn_sc].map(|p| MAX_PCIE_MISSES * p));
    let fixed_no_pcie =
        backbone_weights_bytes + gdn_state_bytes + kv_vram_bytes + idx_cache_bytes + ws;
    let expert_slot_bytes_all_layers = d.nl * (gu_qw + gu_sc + dn_qw + dn_sc);
    let all_experts = d.num_e.saturating_mul(expert_slot_bytes_all_layers);

    // When all experts fit in VRAM, `loader/mod.rs` skips PCIe cold-expert staging buffers.
    let (workspace_bytes, fixed_vram_bytes, recommended_hot_cap) =
        if params.effective_vram_cap_bytes >= fixed_no_pcie.saturating_add(all_experts) {
            (ws, fixed_no_pcie, d.num_e)
        } else {
            let fixed = fixed_no_pcie + pcie;
            let avail = params.effective_vram_cap_bytes.saturating_sub(fixed);
            (
                ws + pcie,
                fixed,
                (avail / expert_slot_bytes_all_layers.max(1)).min(d.num_e),
            )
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

/// Plans per-layer hot expert capacities using empirical counts or the 48-layer R60 prior.
pub fn plan_nonuniform_hot_caps(
    cfg: &ModelConfig,
    hot_cap: usize,
    nonuniform_slots: bool,
    persisted_hot_counts: Option<&[u64]>,
) -> Result<Vec<u32>, EngineError> {
    let (nl, total_e) = (cfg.num_hidden_layers as usize, cfg.num_experts as usize);
    let clamped = hot_cap.min(total_e);
    let uniform = vec![clamped as u32; nl];
    if !nonuniform_slots || clamped == 0 || clamped >= total_e || nl == 0 {
        return Ok(uniform);
    }
    let min_cap = if clamped >= 64 {
        64
    } else {
        (clamped / 2).max(1) as u32
    };
    let raw_max = if clamped >= 64 {
        ((clamped * 3 / 2) as u32).max(192)
    } else {
        (clamped * 2) as u32
    };
    let max_cap = raw_max.min(cfg.num_experts);
    let total_slots = (nl as u64) * (clamped as u64);

    if let Some(c) = persisted_hot_counts.filter(|c| c.len() == nl * total_e && min_cap <= max_cap)
    {
        let emp = compute_greedy_waterfill_caps(c, nl, total_e, total_slots, min_cap, max_cap, 64);
        if !emp.is_empty() {
            return Ok(emp);
        }
    }
    if nl == 48 && total_e >= 192 && (64..=total_e).contains(&clamped) {
        let w = &QWEN38_FLASH_NEXT_48_LAYER_WEIGHTS;
        return Ok(compute_nonuniform_layer_caps(
            w,
            total_slots,
            min_cap,
            max_cap,
        )?);
    }
    Ok(uniform)
}

/// Minimum free disk headroom retained beyond the unlinked cold-expert spill size (`4 GiB`).
pub const COLD_EXPERT_SPILL_DISK_HEADROOM_BYTES: u64 = 4 * 1024 * 1024 * 1024;
/// Auto-mode host RAM threshold (`45%`) when PLE resides in Linux Page Cache (`RamPrewarmMmap`).
pub const COLD_EXPERT_RAM_PCT_WITH_PLE_PAGE_CACHE: u64 = 45;
/// Auto-mode host RAM threshold (`75%`) when PLE bypasses Linux Page Cache (`DirectIoUring` or disabled).
pub const COLD_EXPERT_RAM_PCT_WITHOUT_PLE_PAGE_CACHE: u64 = 75;
/// Minimum host RAM headroom kept free when prewarming PLE shard mmaps (`8 GiB`).
pub const PLE_PREWARM_MIN_HEADROOM_BYTES: u64 = 8 * 1024 * 1024 * 1024;
/// Minimum host RAM headroom kept free when auto-sizing bounded `DirectIoUring` PLE cache (`12 GiB`).
pub const DIRECT_PLE_CACHE_RAM_FLOOR_BYTES: u64 = 12 * 1024 * 1024 * 1024;
/// Minimum target size for the bounded user-space PLE cache under `DirectIoUring` (`256 MiB`).
pub const DIRECT_PLE_CACHE_MIN_BYTES: u64 = 256 * 1024 * 1024;
/// Maximum target size for the bounded user-space PLE cache under `DirectIoUring` (`6 GiB`).
pub const DIRECT_PLE_CACHE_MAX_BYTES: u64 = 6 * 1024 * 1024 * 1024;

/// Backing mode selected for `FlashNextMoe` host cold expert weights.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColdExpertBacking {
    /// Resident heap `Vec` storage.
    Heap,
    /// Unlinked `O_TMPFILE` read-only file-backed mmap (`MADV_RANDOM`, 0 B persistent residue).
    TmpFileMmap,
}

impl ColdExpertBacking {
    /// Short telemetry identifier (`"heap"` or `"tmpfile_mmap"`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Heap => "heap",
            Self::TmpFileMmap => "tmpfile_mmap",
        }
    }
}

/// Host backing strategy selected for the Layer-1 PLE N-gram table.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PleHostStrategy {
    /// Model has no PLE table.
    Disabled,
    /// Quantized in-RAM compressed PLE table (`Q8_0` or `W4a16`).
    InRamQuantized,
    /// Read-only direct HF shard mmap prewarmed into Linux Page Cache (`MADV_POPULATE_READ`).
    RamPrewarmMmap,
    /// `O_DIRECT` + `io_uring` shard reads backed by a bounded user-space FP16 LRU cache.
    DirectIoUring,
}

/// Pure deterministic input snapshot for [`HostMemoryPlan::plan`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HostMemoryInput {
    /// Total byte size of all host cold expert banks across all layers.
    pub total_cold_bytes: u64,
    /// Requested PLE quantization / direct-mmap mode.
    pub ple_quant: PleRamQuant,
    /// Total byte size of HF PLE shards (`0` if the model has no PLE table).
    pub ple_bytes: u64,
    /// PLE embedding dimension (`0` if the model has no PLE table).
    pub ple_dim: usize,
    /// Total PLE N-gram table row count (`0` if the model has no PLE table).
    pub ple_total_rows: u64,
    /// Host `MemAvailable` probed once before loading begins.
    pub avail_ram_bytes: Option<u64>,
    /// Free disk bytes on the cold-expert spill filesystem probed once before loading begins.
    pub avail_disk_bytes: Option<u64>,
    /// Optional explicit cold-expert backing override.
    pub cold_backing_override: ColdExpertBackingOverride,
}

/// Unified, deterministic host memory placement plan for cold MoE experts and Layer-1 PLE.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HostMemoryPlan {
    /// Cold-expert backing (`Heap` vs `TmpFileMmap`).
    pub cold_backing: ColdExpertBacking,
    /// Machine-readable reason code for `cold_backing`.
    pub cold_backing_reason: &'static str,
    /// Selected Layer-1 PLE host strategy.
    pub ple_strategy: PleHostStrategy,
    /// Power-of-two set count for the user-space FP16 PLE cache.
    pub ple_cache_sets: usize,
}

impl HostMemoryPlan {
    /// Computes the complete cold-expert and PLE host memory plan from a single upfront probe.
    #[must_use]
    pub fn plan(input: &HostMemoryInput) -> Self {
        let ram_after_cold = input
            .avail_ram_bytes
            .map(|r| r.saturating_sub(input.total_cold_bytes));
        let ple_strategy = if input.ple_bytes == 0 {
            PleHostStrategy::Disabled
        } else if input.ple_quant != PleRamQuant::Bf16Direct {
            PleHostStrategy::InRamQuantized
        } else if should_prewarm_ple_in_ram(input.ple_bytes, ram_after_cold) {
            PleHostStrategy::RamPrewarmMmap
        } else {
            PleHostStrategy::DirectIoUring
        };
        let (cold_backing, cold_backing_reason) = select_cold_expert_backing(
            input.total_cold_bytes,
            input.avail_ram_bytes,
            input.avail_disk_bytes,
            matches!(ple_strategy, PleHostStrategy::RamPrewarmMmap),
            input.cold_backing_override,
        );
        let ple_cache_sets = if matches!(ple_strategy, PleHostStrategy::DirectIoUring) {
            let rem = match cold_backing {
                ColdExpertBacking::Heap => ram_after_cold,
                ColdExpertBacking::TmpFileMmap => input.avail_ram_bytes,
            };
            compute_direct_ple_cache_sets(input.ple_dim, input.ple_total_rows, rem)
        } else {
            PLE_CACHE_SETS
        };
        Self {
            cold_backing,
            cold_backing_reason,
            ple_strategy,
            ple_cache_sets,
        }
    }
}

/// Returns `true` when host `MemAvailable` can hold PLE shards in Linux page cache with headroom.
#[must_use]
pub(crate) fn should_prewarm_ple_in_ram(ple_bytes: u64, mem_available_bytes: Option<u64>) -> bool {
    let need = ple_bytes.saturating_add((ple_bytes / 8).max(PLE_PREWARM_MIN_HEADROOM_BYTES));
    ple_bytes > 0 && mem_available_bytes.is_some_and(|a| a >= need)
}

/// Selects cold-expert host backing (`Heap` vs `TmpFileMmap`) from cold footprint, host RAM,
/// spill disk headroom, whether PLE uses Linux Page Cache, and optional override.
#[must_use]
pub(crate) fn select_cold_expert_backing(
    total_cold_bytes: u64,
    avail_ram_bytes: Option<u64>,
    avail_disk_bytes: Option<u64>,
    ple_uses_page_cache: bool,
    override_mode: ColdExpertBackingOverride,
) -> (ColdExpertBacking, &'static str) {
    if total_cold_bytes == 0 {
        return (ColdExpertBacking::Heap, "empty");
    }
    let need_disk = total_cold_bytes.saturating_add(COLD_EXPERT_SPILL_DISK_HEADROOM_BYTES);
    let enough_disk = avail_disk_bytes.is_none_or(|free| free >= need_disk);
    match override_mode {
        ColdExpertBackingOverride::ForceHeap => (ColdExpertBacking::Heap, "env_override_heap"),
        ColdExpertBackingOverride::ForceTmpFileMmap if enough_disk => {
            (ColdExpertBacking::TmpFileMmap, "env_override_tmpfile_mmap")
        }
        ColdExpertBackingOverride::ForceTmpFileMmap => {
            (ColdExpertBacking::Heap, "env_override_insufficient_disk")
        }
        ColdExpertBackingOverride::Auto => {
            let pct = if ple_uses_page_cache {
                COLD_EXPERT_RAM_PCT_WITH_PLE_PAGE_CACHE
            } else {
                COLD_EXPERT_RAM_PCT_WITHOUT_PLE_PAGE_CACHE
            };
            let exceeds = avail_ram_bytes
                .is_some_and(|r| total_cold_bytes > (r / 100) * pct + ((r % 100) * pct) / 100);
            match (exceeds, enough_disk) {
                (true, true) => (ColdExpertBacking::TmpFileMmap, "ram_threshold_exceeded"),
                (true, false) => (ColdExpertBacking::Heap, "insufficient_disk_fallback"),
                (false, _) => (ColdExpertBacking::Heap, "fits_in_ram"),
            }
        }
    }
}

/// Computes a power-of-two set count for the bounded user-space FP16 PLE cache under `DirectIoUring`.
#[must_use]
pub(crate) fn compute_direct_ple_cache_sets(
    ple_dim: usize,
    total_rows: u64,
    avail_ram_bytes: Option<u64>,
) -> usize {
    if ple_dim == 0 || total_rows == 0 {
        return 1;
    }
    let bps = PLE_CACHE_WAYS.saturating_mul(16 + ple_dim * 2).max(1) as u64;
    let target = avail_ram_bytes.map_or(DIRECT_PLE_CACHE_MIN_BYTES, |a| {
        (a.saturating_sub(DIRECT_PLE_CACHE_RAM_FLOOR_BYTES) / 2)
            .clamp(DIRECT_PLE_CACHE_MIN_BYTES, DIRECT_PLE_CACHE_MAX_BYTES)
    });
    let raw = usize::try_from(target / bps).unwrap_or(usize::MAX);
    let pow2 = if raw == 0 {
        1
    } else {
        1usize << (usize::BITS - 1 - raw.leading_zeros())
    };
    let cap = usize::try_from(total_rows.div_ceil(PLE_CACHE_WAYS as u64))
        .ok()
        .and_then(usize::checked_next_power_of_two)
        .unwrap_or(usize::MAX)
        .max(1);
    pow2.min(cap).max(1)
}

#[cfg(test)]
mod tests {
    use super::*;

    const GIB: u64 = 1024 * 1024 * 1024;

    fn est(cfg: &ModelConfig, p: &VramBudgetParams, n: usize) -> VramBudgetEstimate {
        estimate_vram_budget_slots(cfg, p, n, WeightQuant::W4A16G128).unwrap()
    }

    fn assert_scales(b1: &VramBudgetEstimate, bn: &VramBudgetEstimate, n: usize, cap: usize) {
        assert_eq!(bn.gdn_state_bytes, b1.gdn_state_bytes * n);
        assert_eq!(bn.kv_vram_bytes, b1.kv_vram_bytes * n);
        assert_eq!(bn.idx_cache_bytes, b1.idx_cache_bytes * n);
        assert!(
            bn.fixed_vram_bytes + bn.recommended_hot_cap * bn.expert_slot_bytes_all_layers <= cap
        );
    }

    fn assert_1m_bounded(
        cfg: &ModelConfig,
        base: &VramBudgetParams,
        cap: usize,
        max_mib: usize,
        min_hot: usize,
    ) {
        let mut p = VramBudgetParams {
            max_ctx: 1_048_576,
            host_sparse_kv: true,
            ..*base
        };
        let e1m = est(cfg, &p, 1);
        p.max_ctx = DEFAULT_QSA_NVME_THRESHOLD_TOKENS;
        let e128k = est(cfg, &p, 1);
        assert!(e1m.kv_host_bytes < max_mib * VRAM_MIB && e1m.kv_host_bytes < e128k.kv_host_bytes);
        assert!(e1m.fixed_vram_bytes < cap && e1m.recommended_hot_cap >= min_hot);
    }

    #[test]
    fn multi_slot_180b_budget_scales_state_and_trims_hot_cap_cleanly() {
        let (cfg, cap) = (ModelConfig::qwen38_flash_next(), 15_744 * VRAM_MIB);
        let mut p = VramBudgetParams::mixed_w3_gu_w4_dn(cap);
        (p.max_ctx, p.host_sparse_kv) = (16_384, true);
        let (b1, b2, b4) = (est(&cfg, &p, 1), est(&cfg, &p, 2), est(&cfg, &p, 4));
        assert_eq!(b1, estimate_vram_budget(&cfg, &p).unwrap());
        assert_scales(&b1, &b2, 2, cap);
        assert_scales(&b1, &b4, 4, cap);
        assert!((2..=5).contains(&(b1.recommended_hot_cap - b2.recommended_hot_cap)));
        assert!((8..=12).contains(&(b1.recommended_hot_cap - b4.recommended_hot_cap)));

        p.max_ctx = 32_768;
        let (c1, c4, c6, c8) = (
            est(&cfg, &p, 1),
            est(&cfg, &p, 4),
            est(&cfg, &p, 6),
            est(&cfg, &p, 8),
        );
        assert_scales(&c1, &c6, 6, cap);
        assert_scales(&c1, &c8, 8, cap);
        assert_eq!(est(&cfg, &p, 12), c8);
        assert!(c4.recommended_hot_cap > c6.recommended_hot_cap);
        assert!(c6.recommended_hot_cap > c8.recommended_hot_cap && c8.recommended_hot_cap >= 80);
    }

    #[test]
    fn quant_budget_deltas_match_q8_and_nvfp4_specs() {
        use xedeek_core::quant::q8::Q8G128Spec;

        let cfg = ModelConfig::qwen38_flash_next();
        let base = VramBudgetParams::mixed_w3_gu_w4_dn(15_744 * VRAM_MIB);
        let with_q = |dhc_quant, lm_head_quant| {
            est(
                &cfg,
                &VramBudgetParams {
                    lm_head_quant,
                    dhc_quant,
                    ..base
                },
                1,
            )
        };
        let (q8w, w4w) = (WeightQuant::Q8G128, WeightQuant::W4A16G128);
        let (w4, dhc, lm, both) = (
            est(&cfg, &base, 1),
            with_q(q8w, w4w),
            with_q(w4w, q8w),
            with_q(q8w, q8w),
        );
        let mut nvp = base;
        nvp.lm_head_quant = WeightQuant::Nvfp4G16;
        (nvp.gu_dtype, nvp.dn_dtype) = (TensorDType::Nvfp4G16, TensorDType::Nvfp4G16);
        let nv = est(&cfg, &nvp, 1);

        let (nl, h) = (cfg.num_hidden_layers as usize, cfg.hidden_size as usize);
        let (inter, v) = (
            cfg.moe_intermediate_size as usize,
            cfg.active_lm_head_vocab as usize,
        );
        let (q8, f4) = (
            Q8G128Spec::total_weight_bytes,
            W4A16G128Spec::total_weight_bytes,
        );
        let nvf = Nvfp4G16Spec::total_weight_bytes;
        let d_dhc = (2 * nl + 1)
            * ((q8(base.dhc_lowrank, 4 * h) - f4(base.dhc_lowrank, 4 * h))
                + (q8(4 * h, base.dhc_up_k_pad) - f4(4 * h, base.dhc_up_k_pad)));
        let d_lm = q8(v, h) - f4(v, h);
        assert_eq!(
            dhc.backbone_weights_bytes - w4.backbone_weights_bytes,
            d_dhc
        );
        assert_eq!(dhc.fixed_vram_bytes - w4.fixed_vram_bytes, d_dhc);
        assert_eq!(lm.backbone_weights_bytes - w4.backbone_weights_bytes, d_lm);
        assert_eq!(lm.fixed_vram_bytes - w4.fixed_vram_bytes, d_lm);
        assert_eq!(both.fixed_vram_bytes - w4.fixed_vram_bytes, d_dhc + d_lm);
        assert_eq!(
            nv.expert_slot_bytes_all_layers,
            nl * (nvf(2 * inter, h) + nvf(h, inter))
        );
        assert_eq!(
            nv.backbone_weights_bytes - w4.backbone_weights_bytes,
            nvf(v, h) - f4(v, h)
        );
    }

    #[test]
    fn qwen4_35b_a3b_w3gu_w4dn_fits_full_resident_with_embedded_mtp_on_calibrated_a770() {
        let mut cfg = ModelConfig::qwen4_35b_a3b();
        cfg.normalize_active_vocab();
        let (mtp, cap, xe) = (426 * VRAM_MIB, (15_744 - 426) * VRAM_MIB, 15_864 * VRAM_MIB);
        let mut p = VramBudgetParams::mixed_w3_gu_w4_dn(cap);
        (p.max_ctx, p.lm_head_quant, p.dhc_lowrank, p.dhc_up_k_pad) =
            (8_192, WeightQuant::Q8G128, 256, 256);
        let e = est(&cfg, &p, 1);
        assert_eq!(e.recommended_hot_cap, 256);
        assert!(e.fixed_vram_bytes + 256 * e.expert_slot_bytes_all_layers <= cap);
        let got = compute_auto_vram_cap_bytes(
            xe,
            xe,
            DEFAULT_VRAM_HEADROOM_BYTES,
            15_744 * VRAM_MIB,
            mtp,
        );
        assert_eq!(got, cap);
    }

    #[test]
    fn native_qwen4_reserves_space_for_fp16_projections_before_hot_experts() {
        let mut cfg = ModelConfig::qwen4_35b_a3b();
        cfg.normalize_active_vocab();
        let cap = 15_744 * VRAM_MIB;
        let p = VramBudgetParams {
            max_ctx: 8192,
            lm_head_quant: WeightQuant::F16,
            dhc_quant: WeightQuant::F16,
            dhc_lowrank: 256,
            dhc_up_k_pad: 256,
            ple_proj_quant: WeightQuant::F16,
            ..VramBudgetParams::mixed_w3_gu_w4_dn(cap)
        };
        let native = estimate_vram_budget_slots(&cfg, &p, 1, WeightQuant::F16).unwrap();
        let packed = est(&cfg, &p, 1);
        let slot = native.expert_slot_bytes_all_layers;
        assert!(native.recommended_hot_cap < packed.recommended_hot_cap);
        assert!(native.fixed_vram_bytes + native.recommended_hot_cap * slot <= cap);
        assert!(native.fixed_vram_bytes + packed.recommended_hot_cap * slot > cap);
    }

    #[test]
    fn host_memory_plan_selects_optimal_backing_across_64g_92g_and_192g_hosts() {
        use ColdExpertBacking::{Heap, TmpFileMmap as Tmp};
        use ColdExpertBackingOverride::{Auto, ForceHeap, ForceTmpFileMmap};
        use PleHostStrategy::{DirectIoUring as Dio, RamPrewarmMmap as Pre};

        let base = HostMemoryInput {
            total_cold_bytes: 58 * GIB,
            ple_quant: PleRamQuant::Bf16Direct,
            ple_bytes: (38.15 * GIB as f64) as u64,
            ple_dim: 160,
            ple_total_rows: 320_000_000,
            avail_ram_bytes: None,
            avail_disk_bytes: Some(200 * GIB),
            cold_backing_override: Auto,
        };
        let chk = |ram: u64, disk: u64, ovr, want| {
            let mut inp = base;
            (
                inp.avail_ram_bytes,
                inp.avail_disk_bytes,
                inp.cold_backing_override,
            ) = (Some(ram * GIB), Some(disk * GIB), ovr);
            let p = HostMemoryPlan::plan(&inp);
            assert_eq!(
                (
                    p.cold_backing,
                    p.cold_backing_reason,
                    p.ple_strategy,
                    p.ple_cache_sets
                ),
                want
            );
        };
        chk(
            58,
            200,
            Auto,
            (Tmp, "ram_threshold_exceeded", Dio, 2_097_152),
        );
        chk(85, 200, Auto, (Heap, "fits_in_ram", Dio, 2_097_152));
        chk(184, 200, Auto, (Heap, "fits_in_ram", Pre, PLE_CACHE_SETS));
        chk(
            58,
            50,
            Auto,
            (Heap, "insufficient_disk_fallback", Dio, 65_536),
        );
        chk(58, 200, ForceHeap, (Heap, "env_override_heap", Dio, 65_536));

        assert_eq!(
            ColdExpertBackingOverride::parse_env(Some("heap")),
            ForceHeap
        );
        assert_eq!(
            ColdExpertBackingOverride::parse_env(Some("tmpfile")),
            ForceTmpFileMmap
        );
        assert_eq!(ColdExpertBackingOverride::parse_env(None), Auto);
        assert_eq!(
            compute_direct_ple_cache_sets(160, 320_000_000, None),
            65_536
        );
        assert_eq!(
            compute_direct_ple_cache_sets(160, 320_000_000, Some(10 * GIB)),
            65_536
        );
        assert_eq!(
            compute_direct_ple_cache_sets(160, 320_000_000, Some(20 * GIB)),
            1_048_576
        );
        assert_eq!(compute_direct_ple_cache_sets(160, 16, Some(27 * GIB)), 2);
    }

    #[test]
    fn vram_budget_1m_context_uses_bounded_host_kv_and_fits_16g_a770() {
        let cap = 15_360 * VRAM_MIB;
        let b180 = VramBudgetParams::mixed_w3_gu_w4_dn(cap);
        assert_1m_bounded(&ModelConfig::qwen38_flash_next(), &b180, cap, 420, 64);
        let mut b35 = b180;
        (b35.has_dynamic_hc, b35.ple_mode) = (false, false);
        (b35.gu_dtype, b35.dn_dtype) = (TensorDType::W4A16G128, TensorDType::W4A16G128);
        assert_1m_bounded(&ModelConfig::qwen4_35b_a3b(), &b35, cap, 700, 128);
    }

    #[test]
    fn summarize_manifest_dhc_accounts_heterogeneous_layers_and_q8_dhc_budget() {
        let mut cfg = ModelConfig::qwen4_35b_a3b();
        cfg.normalize_active_vocab();
        let w4_meta = HfDynamicHcMeta {
            dtype: TensorDType::W4A16G128,
            lowrank: 256,
            up_k_pad: 256,
            has_inject: true,
        };
        let q8_meta = HfDynamicHcMeta {
            dtype: TensorDType::Q8_0,
            lowrank: 256,
            up_k_pad: 256,
            has_inject: true,
        };
        let final_q8 = HfDynamicHcMeta {
            dtype: TensorDType::Q8_0,
            lowrank: 320,
            up_k_pad: 384,
            has_inject: false,
        };
        let mut layer_dhc = vec![Some(q8_meta); cfg.num_hidden_layers as usize];
        let mut layer_mlp_dhc = vec![Some(q8_meta); cfg.num_hidden_layers as usize];
        layer_dhc[0] = Some(w4_meta);
        layer_mlp_dhc[0] = Some(w4_meta);

        let manifest = HfDirManifest {
            model_dir: std::path::PathBuf::new(),
            config: cfg,
            family: xedeek_core::ModelFamily::FlashNextMoe,
            draft_family: None,
            dflash2: None,
            prequant: xedeek_hf::prequant::PreQuantFormat::AutoRound,
            moe_quant: xedeek_hf::MoeQuantMode::W3GuW4Dn,
            lm_head_dtype: TensorDType::Q8_0,
            gu_dtype: TensorDType::W3A16G64,
            dn_dtype: TensorDType::W4A16G128,
            fp8_block_size: (128, 128),
            layer_prefix: "model.language_model.layers.".to_owned(),
            has_vision: false,
            has_embedded_mtp: false,
            has_dspark_mtp: false,
            has_real_ple: true,
            ple_meta: None,
            layer_dhc,
            layer_mlp_dhc,
            final_dhc: Some(final_q8),
            total_safetensors_bytes: 0,
            draft_reserve_bytes: 0,
            fingerprint: String::new(),
        };

        let s = summarize_manifest_dhc(&manifest).unwrap();
        let hc_h = 4 * (cfg.hidden_size as usize);
        let expected_bytes =
            2 * dhc_block_weight_bytes(WeightQuant::W4A16G128, 256, 256, hc_h, true)
                + 78 * dhc_block_weight_bytes(WeightQuant::Q8G128, 256, 256, hc_h, true)
                + dhc_block_weight_bytes(WeightQuant::Q8G128, 320, 384, hc_h, false);
        assert!(s.has_dynamic_hc);
        assert_eq!(s.representative_quant, WeightQuant::Q8G128);
        assert_eq!((s.max_lowrank, s.max_up_k_pad), (320, 384));
        assert_eq!(s.total_weight_bytes, expected_bytes);

        // Compare against uniform all-W4 DHC: 78 layer Q8 blocks (+156 MiB) + Q8 final block.
        let cap = (15_744 - 426) * VRAM_MIB;
        let mut p_w4 = VramBudgetParams::mixed_w3_gu_w4_dn(cap);
        (
            p_w4.max_ctx,
            p_w4.lm_head_quant,
            p_w4.dhc_lowrank,
            p_w4.dhc_up_k_pad,
        ) = (8_192, WeightQuant::Q8G128, 256, 256);
        let e_w4 = est(&cfg, &p_w4, 1);

        let p_q8_uniform = VramBudgetParams {
            dhc_quant: WeightQuant::Q8G128,
            ..p_w4
        };
        let e_q8_uniform = est(&cfg, &p_q8_uniform, 1);
        assert_eq!(
            e_q8_uniform.backbone_weights_bytes - e_w4.backbone_weights_bytes,
            162 * VRAM_MIB
        );
        assert!(e_q8_uniform.recommended_hot_cap < 256);
        assert!(
            e_q8_uniform.fixed_vram_bytes
                + e_q8_uniform.recommended_hot_cap * e_q8_uniform.expert_slot_bytes_all_layers
                <= cap
        );

        let p_hetero = VramBudgetParams {
            dhc_quant: s.representative_quant,
            dhc_lowrank: s.max_lowrank,
            dhc_up_k_pad: s.max_up_k_pad,
            dhc_weights_bytes_override: Some(s.total_weight_bytes),
            ..p_w4
        };
        let e_hetero = est(&cfg, &p_hetero, 1);
        assert!(e_hetero.backbone_weights_bytes > e_w4.backbone_weights_bytes + 150 * VRAM_MIB);
        assert!(e_hetero.recommended_hot_cap < 256);
    }
}
