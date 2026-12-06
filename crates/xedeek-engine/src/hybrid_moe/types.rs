//! Configuration options, runtime statistics, owned host cold-expert storage (`OwnedExpertStore`),
//! and VRAM hot-capacity sizing for [`super::HybridMoeTarget`].

use std::path::PathBuf;

use bytemuck::cast_slice;
use xedeek_core::quant::kv_q4::KvQuantMode;
use xedeek_core::quant::nvfp4::Nvfp4G16Spec;
use xedeek_core::quant::q8::Q8G128Spec;
use xedeek_core::quant::w4a16::W4A16G128Spec;
use xedeek_core::{ModelConfig, TensorDType};
use xedeek_cpu_moe::CpuExpertView;
use xedeek_hf::PackedExpertBank;

use crate::causal_target::{DevSlice, Nvfp4ColdExpertView, MAX_VERIFY_M};
use crate::flash_next::prep::budget::{compute_auto_vram_cap_bytes, DEFAULT_VRAM_HEADROOM_BYTES};
use crate::kv::paged::PagedKvConfig;
use crate::lm_head::WeightQuant;
use crate::EngineError;

const WORKSPACE_BUDGET_MARGIN_BYTES: usize = 64 * 1024 * 1024;
/// Maximum concurrent continuous-batching slots supported by [`super::HybridMoeTarget`] (`8`).
pub const MAX_HYBRID_MOE_BATCH_SIZE: usize = MAX_VERIFY_M;

/// Per-expert byte lengths for packed gate+up and down projections.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct ExpertByteLens {
    pub(crate) gu_qw: usize,
    pub(crate) gu_sc: usize,
    pub(crate) dn_qw: usize,
    pub(crate) dn_sc: usize,
}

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
    /// KV cache quantization (`Q8_0` or `Q4_0`).
    pub kv_quant: KvQuantMode,
    /// Enable async BCS TinyLFU hot/cold expert swaps during decode.
    pub enable_eplb: bool,
    /// Dynamic router probability truncation threshold (`1.0` = disabled, fixed `top_k`).
    pub moe_top_p: f32,
    /// Minimum active experts retained when dynamic `moe_top_p < 1.0`.
    pub moe_min_k: usize,
    /// Host RAM L2 radix prefix cache budget in MiB (`0` disables L2).
    pub l2_cache_mb: usize,
    /// Optional cache directory for persisting learned `hot_order_*.bin` rankings.
    pub kv_cache_dir: Option<PathBuf>,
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
            kv_quant: KvQuantMode::Q8_0,
            enable_eplb: true,
            moe_top_p: 1.0,
            moe_min_k: 0,
            l2_cache_mb: 512,
            kv_cache_dir: None,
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

/// Owned per-layer cold expert buffers populated directly from HuggingFace Safetensors.
#[derive(Default)]
pub(crate) struct OwnedLayerExperts {
    pub(crate) gu_qw: Vec<u32>,
    pub(crate) gu_sc: Vec<u16>,
    pub(crate) gu_nv_sc: Vec<u8>,
    pub(crate) gu_nv_gs: Vec<f32>,
    pub(crate) dn_qw: Vec<u32>,
    pub(crate) dn_sc: Vec<u16>,
    pub(crate) dn_nv_sc: Vec<u8>,
    pub(crate) dn_nv_gs: Vec<f32>,
}

impl OwnedLayerExperts {
    pub(crate) fn from_banks(gu: PackedExpertBank, dn: PackedExpertBank) -> Self {
        let (gu_qw, gu_sc, gu_nv_sc, gu_nv_gs) = match gu {
            PackedExpertBank::W4a16 { qw, sc, .. } | PackedExpertBank::W3a16 { qw, sc, .. } => {
                (qw, sc, Vec::new(), Vec::new())
            }
            PackedExpertBank::Nvfp4 {
                qw,
                sc,
                global_scales,
                ..
            } => (qw, Vec::new(), sc, global_scales),
        };
        let (dn_qw, dn_sc, dn_nv_sc, dn_nv_gs) = match dn {
            PackedExpertBank::W4a16 { qw, sc, .. } | PackedExpertBank::W3a16 { qw, sc, .. } => {
                (qw, sc, Vec::new(), Vec::new())
            }
            PackedExpertBank::Nvfp4 {
                qw,
                sc,
                global_scales,
                ..
            } => (qw, Vec::new(), sc, global_scales),
        };
        Self {
            gu_qw,
            gu_sc,
            gu_nv_sc,
            gu_nv_gs,
            dn_qw,
            dn_sc,
            dn_nv_sc,
            dn_nv_gs,
        }
    }
}

/// Owned host-memory store for cold routed MoE experts (zero `ReadOnlyMmap`, zero `.q3a`).
pub(crate) struct OwnedExpertStore {
    pub(crate) layers: Vec<OwnedLayerExperts>,
    pub(crate) gu_qw_u32: usize,
    pub(crate) gu_sc_bytes: usize,
    pub(crate) dn_qw_u32: usize,
    pub(crate) dn_sc_bytes: usize,
}

impl OwnedExpertStore {
    pub(crate) fn view(
        &self,
        layer: usize,
        expert_id: usize,
    ) -> Result<CpuExpertView<'_>, EngineError> {
        let host = self.layers.get(layer).ok_or_else(|| {
            EngineError::Runtime(format!("OwnedExpertStore layer {layer} out of bounds"))
        })?;
        let gu_sc_u16 = self.gu_sc_bytes / 2;
        let dn_sc_u16 = self.dn_sc_bytes / 2;
        let gq_off = expert_id * self.gu_qw_u32;
        let gs_off = expert_id * gu_sc_u16;
        let dq_off = expert_id * self.dn_qw_u32;
        let ds_off = expert_id * dn_sc_u16;
        Ok(CpuExpertView {
            gate_up_qw: host
                .gu_qw
                .get(gq_off..gq_off + self.gu_qw_u32)
                .ok_or_else(|| EngineError::Runtime("cold gu_qw slice out of bounds".into()))?,
            gate_up_sc: host
                .gu_sc
                .get(gs_off..gs_off + gu_sc_u16)
                .ok_or_else(|| EngineError::Runtime("cold gu_sc slice out of bounds".into()))?,
            down_qw: host
                .dn_qw
                .get(dq_off..dq_off + self.dn_qw_u32)
                .ok_or_else(|| EngineError::Runtime("cold dn_qw slice out of bounds".into()))?,
            down_sc: host
                .dn_sc
                .get(ds_off..ds_off + dn_sc_u16)
                .ok_or_else(|| EngineError::Runtime("cold dn_sc slice out of bounds".into()))?,
        })
    }

    pub(crate) fn view_raw_bytes(
        &self,
        layer: usize,
        expert_id: usize,
    ) -> Result<[&[u8]; 4], EngineError> {
        let host = self.layers.get(layer).ok_or_else(|| {
            EngineError::Runtime(format!("OwnedExpertStore layer {layer} out of bounds"))
        })?;
        let gq_off = expert_id * self.gu_qw_u32;
        let dq_off = expert_id * self.dn_qw_u32;
        let gu_qw = cast_slice(
            host.gu_qw
                .get(gq_off..gq_off + self.gu_qw_u32)
                .ok_or_else(|| EngineError::Runtime("cold gu_qw slice out of bounds".into()))?,
        );
        let gu_sc: &[u8] = if host.gu_nv_sc.is_empty() {
            let n = self.gu_sc_bytes / 2;
            let off = expert_id * n;
            cast_slice(
                host.gu_sc
                    .get(off..off + n)
                    .ok_or_else(|| EngineError::Runtime("cold gu_sc slice out of bounds".into()))?,
            )
        } else {
            let off = expert_id * self.gu_sc_bytes;
            host.gu_nv_sc
                .get(off..off + self.gu_sc_bytes)
                .ok_or_else(|| EngineError::Runtime("cold gu_nv_sc slice out of bounds".into()))?
        };
        let dn_qw = cast_slice(
            host.dn_qw
                .get(dq_off..dq_off + self.dn_qw_u32)
                .ok_or_else(|| EngineError::Runtime("cold dn_qw slice out of bounds".into()))?,
        );
        let dn_sc: &[u8] = if host.dn_nv_sc.is_empty() {
            let n = self.dn_sc_bytes / 2;
            let off = expert_id * n;
            cast_slice(
                host.dn_sc
                    .get(off..off + n)
                    .ok_or_else(|| EngineError::Runtime("cold dn_sc slice out of bounds".into()))?,
            )
        } else {
            let off = expert_id * self.dn_sc_bytes;
            host.dn_nv_sc
                .get(off..off + self.dn_sc_bytes)
                .ok_or_else(|| EngineError::Runtime("cold dn_nv_sc slice out of bounds".into()))?
        };
        Ok([gu_qw, gu_sc, dn_qw, dn_sc])
    }

    pub(crate) fn view_nvfp4(
        &self,
        layer: usize,
        expert_id: usize,
    ) -> Result<Nvfp4ColdExpertView<'_>, EngineError> {
        let host = self.layers.get(layer).ok_or_else(|| {
            EngineError::Runtime(format!("OwnedExpertStore layer {layer} out of bounds"))
        })?;
        let gq_off = expert_id * self.gu_qw_u32;
        let gs_off = expert_id * self.gu_sc_bytes;
        let dq_off = expert_id * self.dn_qw_u32;
        let ds_off = expert_id * self.dn_sc_bytes;
        let [gate_s2, up_s2] = self.gu_global_scale_pair(layer, expert_id);
        let down_s2 = self.dn_global_scale(layer, expert_id);
        Ok(Nvfp4ColdExpertView {
            gate_up_qw: host
                .gu_qw
                .get(gq_off..gq_off + self.gu_qw_u32)
                .ok_or_else(|| EngineError::Runtime("cold nvfp4 gu_qw out of bounds".into()))?,
            gate_up_sc: host
                .gu_nv_sc
                .get(gs_off..gs_off + self.gu_sc_bytes)
                .ok_or_else(|| EngineError::Runtime("cold nvfp4 gu_sc out of bounds".into()))?,
            gate_s2,
            up_s2,
            down_qw: host
                .dn_qw
                .get(dq_off..dq_off + self.dn_qw_u32)
                .ok_or_else(|| EngineError::Runtime("cold nvfp4 dn_qw out of bounds".into()))?,
            down_sc: host
                .dn_nv_sc
                .get(ds_off..ds_off + self.dn_sc_bytes)
                .ok_or_else(|| EngineError::Runtime("cold nvfp4 dn_sc out of bounds".into()))?,
            down_s2,
        })
    }

    pub(crate) fn gu_global_scale_pair(&self, layer: usize, expert_id: usize) -> [f32; 2] {
        self.layers
            .get(layer)
            .and_then(|h| {
                let g = *h.gu_nv_gs.get(expert_id * 2)?;
                let u = *h.gu_nv_gs.get(expert_id * 2 + 1)?;
                Some([g, u])
            })
            .unwrap_or([1.0, 1.0])
    }

    pub(crate) fn dn_global_scale(&self, layer: usize, expert_id: usize) -> f32 {
        self.layers
            .get(layer)
            .and_then(|h| h.dn_nv_gs.get(expert_id).copied())
            .unwrap_or(1.0)
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct HybridMoeLayerWeights {
    pub(crate) attn_norm: DevSlice,
    pub(crate) qkv_quant: WeightQuant,
    pub(crate) qkv_w: DevSlice,
    pub(crate) qkv_s: DevSlice,
    pub(crate) qkv_gs: [f32; 3],
    pub(crate) q_norm: DevSlice,
    pub(crate) k_norm: DevSlice,
    pub(crate) o_quant: WeightQuant,
    pub(crate) o_w: DevSlice,
    pub(crate) o_s: DevSlice,
    pub(crate) o_gs: f32,
    pub(crate) mlp_norm: DevSlice,
    pub(crate) router_w: DevSlice,
    pub(crate) router_bias: DevSlice,
    pub(crate) hot_gu_qw: DevSlice,
    pub(crate) hot_gu_sc: DevSlice,
    pub(crate) hot_gu_gs: DevSlice,
    pub(crate) hot_dn_qw: DevSlice,
    pub(crate) hot_dn_sc: DevSlice,
    pub(crate) hot_dn_gs: DevSlice,
}

impl Default for HybridMoeLayerWeights {
    fn default() -> Self {
        let null = DevSlice::null();
        Self {
            attn_norm: null,
            qkv_quant: WeightQuant::W4A16G128,
            qkv_w: null,
            qkv_s: null,
            qkv_gs: [1.0; 3],
            q_norm: null,
            k_norm: null,
            o_quant: WeightQuant::W4A16G128,
            o_w: null,
            o_s: null,
            o_gs: 1.0,
            mlp_norm: null,
            router_w: null,
            router_bias: null,
            hot_gu_qw: null,
            hot_gu_sc: null,
            hot_gu_gs: null,
            hot_dn_qw: null,
            hot_dn_sc: null,
            hot_dn_gs: null,
        }
    }
}

/// Resolved VRAM budget plan for [`super::HybridMoeTarget`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct HybridMoeBudgetPlan {
    pub(crate) vram_cap_bytes: u64,
    pub(crate) hot_cap: usize,
    pub(crate) shared_kv_pages: usize,
}

/// Computes `(vram_cap_bytes, hot_cap, shared_kv_pages)` using a shared physical paged KV pool
/// across `max_batch_size` slots so multi-slot serving preserves full `hot_cap == num_experts`
/// residency whenever `>= 1 × max_ctx` shared KV tokens fit alongside the experts.
pub(crate) fn resolve_vram_budget(
    cfg: &ModelConfig,
    opts: &HybridMoeOptions,
    lm_dtype: TensorDType,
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
    let (q_dim, qkv_dim) = (cfg.q_dim() as usize, cfg.qkv_dim() as usize);
    let vocab = cfg.active_lm_head_vocab as usize;
    let lm_bytes = match lm_dtype {
        TensorDType::Q8_0 => Q8G128Spec::total_weight_bytes(vocab, hidden),
        TensorDType::Nvfp4G16 => Nvfp4G16Spec::total_weight_bytes(vocab, hidden),
        _ => W4A16G128Spec::total_weight_bytes(vocab, hidden),
    };
    let per_layer_non_exp = W4A16G128Spec::total_weight_bytes(qkv_dim, hidden)
        + W4A16G128Spec::total_weight_bytes(hidden, q_dim)
        + total_e * hidden * 2
        + (2 * hidden + 2 * (cfg.head_dim as usize)) * 4;
    let max_slots = opts.max_batch_size.clamp(1, MAX_HYBRID_MOE_BATCH_SIZE);
    let (per_slot_pages, pd, ps) =
        PagedKvConfig::from_qwen3_config(cfg, max_ctx, opts.kv_quant, 0)?.validate()?;
    let min_shared_pages = per_slot_pages;
    let max_shared_pages = per_slot_pages.saturating_mul(max_slots);
    let page_bytes = n_layers * 2 * (pd + ps);
    let pt_bytes = max_slots * per_slot_pages * 4;
    let non_kv_fixed =
        lm_bytes + n_layers * per_layer_non_exp + pt_bytes + WORKSPACE_BUDGET_MARGIN_BYTES;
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
