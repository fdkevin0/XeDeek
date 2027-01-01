//! Single-source-of-truth workspace sizing (`BaseWsSlices` + `flash_next_ws_spec` via
//! [`ArenaPlanner`]) and VRAM budget estimation for `Qwen3.8-Flash-Next` / `Qwen4-35B-A3B`.

use xedeek_core::quant::kv_q4::{KvQ4G32Spec, KvQuantMode};
use xedeek_core::{ModelConfig, TensorDType};
use xedeek_gpu::DEFAULT_ARENA_ALIGNMENT;
use xedeek_model_io::{HfDirManifest, HfDynamicHcMeta};

use crate::arena_upload::{define_arena_workspace, ArenaPlanner};
use crate::causal_target::{align64, ExpertByteLens, ExpertQuant, MAX_VERIFY_M};
use crate::gdn::gdn_layer_state_bytes;
use crate::kv::cold_pool::{DEFAULT_COLD_NVME_THRESHOLD_TOKENS, DEFAULT_COLD_WINDOW_PAGES};
use crate::kv::tiered::host_sparse::host_sparse_kv_vram_cap_for_layers;
use crate::kv::KV_PAGE_TOKENS;
use crate::linear_dispatch::WeightQuant;
use crate::moe::{
    DispatchPack, RoutedPack, DEV_HOT_META_SIZE_BYTES as SIZEOF_DEVICE_HOT_BATCH_META,
    MAX_PCIE_MISSES, PREFILL_CHUNK_M, SIZEOF_BATCH_ROUTED_PACK, SIZEOF_MOE_BATCH_META,
    SIZEOF_PREFILL_MOE_META, SIZEOF_PREFILL_ROUTED_PACK,
};
use crate::policy::VRAM_MIB;
use crate::EngineError;

/// Device VRAM arena sub-allocation alignment (`256 B`).
pub const VRAM_ARENA_ALIGN: usize = DEFAULT_ARENA_ALIGNMENT;

/// Maximum concurrent continuous-batching slots supported by `FlashNextRunner` (`1..=8`).
pub const MAX_FLASH_NEXT_BATCH_SIZE: usize = 8;

#[inline]
const fn align_arena(n: usize) -> usize {
    n.div_ceil(VRAM_ARENA_ALIGN) * VRAM_ARENA_ALIGN
}

const STANDALONE_WS_BYTES: usize = align_arena(xedeek_gpu::QsaStepBuffer::BYTE_SIZE)
    + align_arena(SIZEOF_PREFILL_MOE_META)
    + align_arena(SIZEOF_MOE_BATCH_META)
    + align_arena(SIZEOF_PREFILL_ROUTED_PACK)
    + align_arena(SIZEOF_BATCH_ROUTED_PACK)
    + align_arena(SIZEOF_DEVICE_HOT_BATCH_META);

define_arena_workspace! {
    /// Named GPU workspace slices for `flash_next` (exact Pass-1 reservation order).
    pub(crate) struct BaseWsSlices {
        spec: FlashNextWsSpec,
        plan: FlashNextWsPlan,
        fields: {
            rope_cos,
            rope_sin,
            x_hc,
            x_in,
            norm,
            hc_post,
            moe_pair_out,
            gqa_split_scratch,
            qsa_q_idx,
            qsa_k_idx_causal,
            qsa_scores,
            qsa_indices,
            qsa_count,
            shared_mid,
            shared_out,
            shared_hc_post,
            moe_mid,
            moe_out,
            y_cpu,
            router_logits,
            routed_pack,
            hot_pack,
            out_token,
            argmax_vals,
            argmax_idxs,
            pcie_gu_qw,
            pcie_gu_sc,
            pcie_gu_gs,
            pcie_dn_qw,
            pcie_dn_sc,
            pcie_dn_gs,
            qkv_planar,
        }
    }
}

/// Named dimensions and feature flags for [`WorkspaceAllocConfig::ws_spec`].
#[derive(Clone, Copy)]
pub(crate) struct WorkspaceAllocConfig {
    pub(crate) max_ctx: usize,
    pub(crate) dhc_lowrank: usize,
    pub(crate) dhc_up_k: usize,
    pub(crate) pcie_miss_cap: usize,
    pub(crate) expert_bytes: [usize; 4],
    pub(crate) need_qkv_planar: bool,
    pub(crate) nvfp4_gu: bool,
    pub(crate) nvfp4_dn: bool,
}

impl WorkspaceAllocConfig {
    /// Computes the exact [`FlashNextWsSpec`] and aliased phase dimensions for `max_m`.
    pub(crate) fn ws_spec(self, cfg: &ModelConfig, m: usize) -> (FlashNextWsSpec, [usize; 10]) {
        let nz = |v: u32, d: usize| if v > 0 { v as usize } else { d };
        let (mx, moe) = (&cfg.mixer, &cfg.moe);
        let (h, tk, vocab) = (
            cfg.hidden_size as usize,
            moe.num_experts_per_tok as usize,
            cfg.active_lm_head_vocab as usize,
        );
        let half_rot = nz(mx.partial_rotary_dim, cfg.head_dim as usize) / 2;
        let qsa_b = nz(mx.qsa_budget, 2048);
        let max_blk = if mx.qsa_compress > 0 {
            self.max_ctx.div_ceil(mx.qsa_compress as usize).max(1)
        } else {
            1
        };
        let idx_d = if mx.qsa_indexer_heads > 0 {
            ((mx.qsa_indexer_heads + 1) * mx.qsa_indexer_head_dim) as usize
        } else {
            128
        };
        let (sh_i, m_lr, m_upk) = (
            nz(moe.shared_inter, 128),
            m * self.dhc_lowrank.max(1) * 2,
            m * self.dhc_up_k.max(128) * 2,
        );
        let dims = [
            m * h * 2,
            m * 8 * h,
            m_lr,
            m_upk,
            m * (cfg.gdn_qkv_dim() as usize) * 2,
            m * (cfg.gdn_v_dim() as usize) * 2,
            m * (cfg.mixer.gdn_num_v_heads as usize) * 2,
            m * (cfg.qkv_dim() as usize) * 2,
            m * (cfg.q_dim() as usize) * 2,
            MAX_VERIFY_M * vocab * 4,
        ];
        let [h_b, hc_b, _, _, gqkv_b, gv_b, gvh_b, qkv_b, q_b, lf32] = dims;
        let phase_b = [
            3 * align64(h_b) + 2 * align64(hc_b),
            2 * align64(hc_b) + align64(m_lr) + align64(m_upk),
            align64(h_b) + 2 * align64(gqkv_b) + 2 * align64(gv_b) + 2 * align64(gvh_b),
            align64(h_b) + align64(qkv_b) + 3 * align64(q_b) + align64(m * idx_d * 2),
            align64(m * tk * h * 4),
            align64(lf32) + align64(MAX_VERIFY_M * vocab * 2),
        ]
        .into_iter()
        .max()
        .unwrap_or(0);
        let (rp, cap, ep, hp) = (
            self.max_ctx * half_rot * 4,
            self.pcie_miss_cap,
            self.expert_bytes,
            self.pcie_miss_cap >= 2,
        );
        let opt = |c: bool, n: usize| if c { n } else { 0 };
        let spec = FlashNextWsSpec {
            rope_cos: rp,
            rope_sin: rp,
            x_hc: hc_b,
            x_in: h_b,
            norm: h_b,
            hc_post: m * 16,
            moe_pair_out: phase_b,
            gqa_split_scratch: xedeek_gpu::AttnKernels::gqa_decode_256_split_scratch_bytes(
                MAX_VERIFY_M,
                cfg.num_attention_heads as usize,
            ),
            qsa_q_idx: MAX_VERIFY_M * 2048,
            qsa_k_idx_causal: MAX_VERIFY_M * 512,
            qsa_scores: MAX_VERIFY_M * max_blk * 4,
            qsa_indices: MAX_VERIFY_M * qsa_b * 4,
            qsa_count: MAX_VERIFY_M * 4,
            shared_mid: m * sh_i * 2,
            shared_out: h_b,
            shared_hc_post: m * 16,
            moe_mid: m * tk * (cfg.moe.moe_intermediate_size as usize) * 2,
            moe_out: h_b,
            y_cpu: h_b,
            router_logits: m * (cfg.moe.num_experts as usize) * 4,
            routed_pack: std::mem::size_of::<RoutedPack>(),
            hot_pack: std::mem::size_of::<DispatchPack>(),
            out_token: MAX_VERIFY_M * 4,
            argmax_vals: 2048,
            argmax_idxs: 2048,
            pcie_gu_qw: opt(hp, cap * ep[0]),
            pcie_gu_sc: opt(hp, cap * ep[1]),
            pcie_gu_gs: opt(hp && self.nvfp4_gu, cap * 8),
            pcie_dn_qw: opt(hp, cap * ep[2]),
            pcie_dn_sc: opt(hp, cap * ep[3]),
            pcie_dn_gs: opt(hp && self.nvfp4_dn, cap * 4),
            qkv_planar: opt(self.need_qkv_planar, qkv_b),
        };
        (spec, dims)
    }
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

/// Estimates fixed VRAM and per-layer hot expert capacity with W4 attention and shared experts.
pub fn estimate_vram_budget(
    cfg: &ModelConfig,
    params: &VramBudgetParams,
) -> Result<VramBudgetEstimate, EngineError> {
    estimate_vram_budget_slots(cfg, params, 1, WeightQuant::W4A16G128)
}

fn estimate_backbone_weights_bytes(
    cfg: &ModelConfig,
    p: &VramBudgetParams,
    (n_gdn, n_qsa): (usize, usize),
    proj: WeightQuant,
) -> usize {
    let (nl, h, si, ne, hd) = (
        cfg.num_hidden_layers as usize,
        cfg.hidden_size as usize,
        cfg.moe.shared_inter as usize,
        cfg.moe.num_experts as usize,
        cfg.head_dim as usize,
    );
    let (gqkv, gv, gvh, ghd) = (
        cfg.gdn_qkv_dim() as usize,
        cfg.gdn_v_dim() as usize,
        cfg.mixer.gdn_num_v_heads as usize,
        cfg.mixer.gdn_head_dim as usize,
    );
    let lin = |n, k| proj.total_weight_bytes(n, k);
    let idx_qk = usize::from(cfg.mixer.qsa_indexer_heads > 0)
        * ((cfg.mixer.qsa_indexer_heads + 1) * cfg.mixer.qsa_indexer_head_dim) as usize;
    let gdn_w = lin(gqkv, h)
        + lin(gv, h)
        + lin(h, gv)
        + 4 * gvh * h
        + (4 * gqkv + 2 * gvh + ghd + 2 * h + 48) * 4;
    let qsa_w = lin(cfg.qkv_dim() as usize, h)
        + lin(cfg.q_dim() as usize, h)
        + lin(h, cfg.q_dim() as usize)
        + usize::from(idx_qk > 0) * lin(idx_qk, h)
        + (2 * hd + 2 * h + 300) * 4;
    let sh_w = usize::from(si > 0) * (lin(2 * si, h) + lin(h, si));
    let dhc_w = p.dhc_weights_bytes_override.unwrap_or_else(|| {
        usize::from(p.has_dynamic_hc)
            * (2 * nl + 1)
            * dhc_block_weight_bytes(p.dhc_quant, p.dhc_lowrank, p.dhc_up_k_pad, 4 * h, true)
    });
    let ple_w = usize::from(p.ple_mode)
        * (p.ple_proj_quant.total_weight_bytes(4 * h, h)
            + p.ple_proj_quant.total_weight_bytes(h, h)
            + 272 * h);
    n_gdn * gdn_w
        + n_qsa * qsa_w
        + nl * (sh_w + ne * (2 * h + 4) + 2 * h)
        + p.lm_head_quant
            .total_weight_bytes(cfg.active_lm_head_vocab as usize, h)
        + dhc_w
        + ple_w
}

fn estimate_kv_bytes(
    cfg: &ModelConfig,
    params: &VramBudgetParams,
    (slots, n_qsa, max_ctx): (usize, usize, usize),
) -> (usize, usize) {
    let full_p = max_ctx.div_ceil(KV_PAGE_TOKENS);
    let hd = cfg.head_dim as usize;
    let q8_ht = KvQ4G32Spec::data_bytes_per_head_token(KvQuantMode::Q8_0, hd)
        + KvQ4G32Spec::scale_halves_per_head_token(KvQuantMode::Q8_0, hd) * 2;
    let bpp = n_qsa * 2 * (cfg.num_key_value_heads as usize) * KV_PAGE_TOKENS * q8_ht;
    let (kv_v1, kv_h1) = if params.host_sparse_kv {
        let qsa_b = if cfg.mixer.qsa_budget > 0 {
            cfg.mixer.qsa_budget as usize
        } else {
            2048
        };
        let vcap = qsa_b.max(host_sparse_kv_vram_cap_for_layers(n_qsa));
        let vp = max_ctx.min(vcap).div_ceil(KV_PAGE_TOKENS);
        if max_ctx > DEFAULT_COLD_NVME_THRESHOLD_TOKENS {
            let win = DEFAULT_COLD_WINDOW_PAGES.min(full_p);
            (vp * bpp + (vp * 2 + full_p + win) * 4, win * bpp)
        } else {
            (vp * bpp + (vp + full_p) * 4, full_p * bpp)
        }
    } else {
        (full_p * bpp + full_p * 4, 0)
    };
    (slots * kv_v1, slots * kv_h1)
}

fn estimate_workspace_arena_bytes(
    cfg: &ModelConfig,
    params: &VramBudgetParams,
    (slots, n_gdn, n_qsa, max_ctx): (usize, usize, usize, usize),
) -> Result<usize, EngineError> {
    let ws_cfg = WorkspaceAllocConfig {
        max_ctx,
        dhc_lowrank: params.dhc_lowrank,
        dhc_up_k: params.dhc_up_k_pad,
        pcie_miss_cap: 0,
        expert_bytes: [0; 4],
        need_qkv_planar: false,
        nvfp4_gu: false,
        nvfp4_dn: false,
    };
    let mut planner = ArenaPlanner::default_arena();
    let (spec, _) = ws_cfg.ws_spec(cfg, PREFILL_CHUNK_M);
    let _ = planner.reserve_layout::<BaseWsSlices>(spec)?;
    let mut ws = planner.total_reserved_bytes() + STANDALONE_WS_BYTES;
    let vm = MAX_VERIFY_M;
    if n_gdn > 0 {
        let (qkv, vh, hd) = (
            cfg.gdn_qkv_dim() as usize,
            cfg.mixer.gdn_num_v_heads as usize,
            cfg.mixer.gdn_head_dim as usize,
        );
        ws += align_arena(n_gdn * 8 * qkv)
            + align_arena(n_gdn * vh * hd * hd * 4)
            + align_arena(n_gdn * vm * qkv * 2)
            + 2 * align_arena(n_gdn * vm * vh * 2);
    }
    if params.ple_mode {
        ws += slots * align_arena(160 * (cfg.hidden_size as usize));
    }
    let (ih, ihd) = (
        cfg.mixer.qsa_indexer_heads as usize,
        cfg.mixer.qsa_indexer_head_dim as usize,
    );
    if n_qsa > 0 && ih > 0 && ihd > 0 {
        ws += align_arena(n_qsa * vm * ihd * 4) + align_arena(n_qsa * vm * (ih + 1) * ihd * 2);
    }
    if cfg.num_hidden_layers >= 16 {
        ws += 8 * VRAM_MIB;
    }
    Ok(ws)
}

fn budget_expert_quant(dt: TensorDType) -> Result<ExpertQuant, EngineError> {
    match ExpertQuant::from_tensor_dtype(dt) {
        Ok(q) if q != ExpertQuant::Mxfp4G32 => Ok(q),
        _ => Err(EngineError::InvalidBudget(
            "routed expert dtype must be a supported non-MXFP4 ExpertQuant",
        )),
    }
}

fn resolve_budget_expert_lens(
    cfg: &ModelConfig,
    params: &VramBudgetParams,
) -> Result<ExpertByteLens, EngineError> {
    let dn_dt = if params.dn_dtype == TensorDType::F16 {
        params.gu_dtype
    } else {
        params.dn_dtype
    };
    Ok(ExpertByteLens::compute(
        budget_expert_quant(params.gu_dtype)?,
        budget_expert_quant(dn_dt)?,
        cfg.hidden_size as usize,
        cfg.moe.moe_intermediate_size as usize,
    ))
}

fn resolve_hot_cap_and_ws(
    effective_vram_cap_bytes: usize,
    fixed_no_pcie: usize,
    ws: usize,
    lens: ExpertByteLens,
    (nl, num_e): (usize, usize),
    per_slot_override: Option<usize>,
) -> (usize, usize, usize, usize) {
    let pcie: usize = lens
        .as_bytes_array()
        .into_iter()
        .map(|p| align_arena(MAX_PCIE_MISSES * p))
        .sum();
    let per_slot = per_slot_override.unwrap_or_else(|| nl * lens.total_bytes());
    let all_experts = num_e.saturating_mul(per_slot);
    if effective_vram_cap_bytes >= fixed_no_pcie.saturating_add(all_experts) {
        (ws, fixed_no_pcie, per_slot, num_e)
    } else {
        let fixed = fixed_no_pcie + pcie;
        let cap = (effective_vram_cap_bytes.saturating_sub(fixed) / per_slot.max(1)).min(num_e);
        (ws + pcie, fixed, per_slot, cap)
    }
}

/// Estimates fixed VRAM and per-layer hot expert capacity for `max_batch_size` (`1..=8`)
/// continuous-batching slots with `projection` format for attention and shared experts.
pub(crate) fn estimate_vram_budget_slots(
    cfg: &ModelConfig,
    params: &VramBudgetParams,
    max_batch_size: usize,
    projection: WeightQuant,
) -> Result<VramBudgetEstimate, EngineError> {
    estimate_vram_budget_slots_with_expert_sum(cfg, params, max_batch_size, projection, None)
}

/// Like [`estimate_vram_budget_slots`], accepting an exact summed `(max_lens, per_slot_bytes)`
/// across heterogeneous mixed-format RCO MoE layers.
pub(crate) fn estimate_vram_budget_slots_with_expert_sum(
    cfg: &ModelConfig,
    params: &VramBudgetParams,
    max_batch_size: usize,
    projection: WeightQuant,
    mixed_override: Option<(ExpertByteLens, usize)>,
) -> Result<VramBudgetEstimate, EngineError> {
    cfg.validate()?;
    let (nl, num_e) = (cfg.num_hidden_layers as usize, cfg.moe.num_experts as usize);
    let slots = max_batch_size.clamp(1, MAX_FLASH_NEXT_BATCH_SIZE);
    let n_qsa = (0..nl).filter(|&l| !cfg.is_gdn_layer(l as u32)).count();
    let n_gdn = nl - n_qsa;
    let max_ctx = params.max_ctx.max(1);
    let max_blk = if cfg.mixer.qsa_compress > 0 {
        max_ctx.div_ceil(cfg.mixer.qsa_compress as usize)
    } else {
        1
    };
    let (lens, per_slot_override) = match mixed_override {
        Some((max_l, sum_b)) => (max_l, Some(sum_b)),
        None => (resolve_budget_expert_lens(cfg, params)?, None),
    };

    let backbone_weights_bytes =
        estimate_backbone_weights_bytes(cfg, params, (n_gdn, n_qsa), projection);
    let (gdn_conv_b, gdn_rec_b) = gdn_layer_state_bytes(cfg);
    let gdn_state_bytes = slots * n_gdn * (gdn_conv_b + gdn_rec_b);
    let (kv_vram_bytes, kv_host_bytes) = estimate_kv_bytes(cfg, params, (slots, n_qsa, max_ctx));
    let idx_cache_bytes = usize::from(cfg.mixer.qsa_indexer_heads > 0)
        * slots
        * n_qsa
        * max_blk
        * (cfg.mixer.qsa_indexer_head_dim as usize)
        * 4;
    let ws = estimate_workspace_arena_bytes(cfg, params, (slots, n_gdn, n_qsa, max_ctx))?;
    let fixed_no_pcie =
        backbone_weights_bytes + gdn_state_bytes + kv_vram_bytes + idx_cache_bytes + ws;
    // When all experts fit in VRAM, `loader/mod.rs` skips PCIe cold-expert staging buffers.
    let (workspace_bytes, fixed_vram_bytes, expert_slot_bytes_all_layers, recommended_hot_cap) =
        resolve_hot_cap_and_ws(
            params.effective_vram_cap_bytes,
            fixed_no_pcie,
            ws,
            lens,
            (nl, num_e),
            per_slot_override,
        );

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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::policy::{compute_auto_vram_cap_bytes, DEFAULT_VRAM_HEADROOM_BYTES};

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
        p.max_ctx = DEFAULT_COLD_NVME_THRESHOLD_TOKENS;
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
            cfg.moe.moe_intermediate_size as usize,
            cfg.active_lm_head_vocab as usize,
        );
        let q8_spec = TensorDType::Q8_0.quant_spec().unwrap();
        let w4_spec = TensorDType::W4A16G128.quant_spec().unwrap();
        let nv_spec = TensorDType::Nvfp4G16.quant_spec().unwrap();
        let d_dhc = (2 * nl + 1)
            * ((q8_spec.total_weight_bytes(base.dhc_lowrank, 4 * h)
                - w4_spec.total_weight_bytes(base.dhc_lowrank, 4 * h))
                + (q8_spec.total_weight_bytes(4 * h, base.dhc_up_k_pad)
                    - w4_spec.total_weight_bytes(4 * h, base.dhc_up_k_pad)));
        let d_lm = q8_spec.total_weight_bytes(v, h) - w4_spec.total_weight_bytes(v, h);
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
            nl * (nv_spec.total_weight_bytes(2 * inter, h) + nv_spec.total_weight_bytes(h, inter))
        );
        assert_eq!(
            nv.backbone_weights_bytes - w4.backbone_weights_bytes,
            nv_spec.total_weight_bytes(v, h) - w4_spec.total_weight_bytes(v, h)
        );
    }

    #[test]
    fn qwen4_35b_a3b_w3gu_w4dn_fits_full_resident_with_embedded_mtp_on_calibrated_16g_dgpu() {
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
    fn vram_budget_1m_context_uses_bounded_host_kv_and_fits_16g_dgpu() {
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
            prequant: xedeek_model_io::prequant::PreQuantFormat::AutoRound,
            moe_quant: xedeek_model_io::MoeQuantMode::W3GuW4Dn,
            lm_head_dtype: TensorDType::Q8_0,
            gu_dtype: TensorDType::W3A16G64,
            dn_dtype: TensorDType::W4A16G128,
            layer_moe_quants: Vec::new(),
            fp8_block_size: (128, 128),
            layer_prefix: "model.language_model.layers.".to_owned(),
            has_vision: false,
            has_embedded_mtp: false,
            has_real_ple: true,
            ple_meta: None,
            layer_dhc,
            layer_mlp_dhc,
            final_dhc: Some(final_q8),
            mone_retained: None,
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
