//! Unified Multi-Head Latent Attention (MLA) Sparse MoE runner (`GLM-4.7-Flash`, `DeepSeek-V3 / R1`).

mod forward;
mod loader;

use std::path::{Path, PathBuf};

use xedeek_core::ModelConfig;
use xedeek_l0::{DeviceArena, DeviceBuffer, KernelCatalog, L0Runtime, PinnedHostBuffer};
use xedeek_runtime::telemetry::ModelRuntimeInfo;

use crate::arena_upload::define_arena_workspace;
use crate::causal_actor::ManagedCausalEngine;
use crate::causal_target::{CausalTarget, DevSlice, PrefixRestore};
use crate::flash_next::prep::budget::DEFAULT_VRAM_HEADROOM_BYTES;
use crate::linear_dispatch::LinearWeight;
use crate::lm_head::LmHeadDevice;
use crate::models::causal::run_prefill_chunks;
use crate::models::nvme_cache::{
    l1_lcp_prefix_len, restore_arena_segments, save_device_segments, NvmeStateCache, SegmentSrc,
    DEFAULT_NVME_CACHE_DISK_GB, DEFAULT_NVME_CACHE_TTL_HOURS,
};
use crate::moe::{HotExpertSlices, MoeDeviceScratch, MoeExecutor, MoePass};
use crate::EngineError;

/// Compressed MLA KV latent rank (`512`).
pub const MLA_KV_LORA_RANK: usize = 512;
/// Compressed MLA RoPE head dimension (`64`).
pub const MLA_ROPE_DIM: usize = 64;
/// Compressed MLA `Q8_0_G32` groups per token (`512 / 32 = 16`).
pub const MLA_KV_GROUPS: usize = MLA_KV_LORA_RANK / 32;
/// Total compressed KV bytes per token per layer (`512 + 32 + 128 = 672 B`).
pub const MLA_KV_BYTES_PER_TOK_LAYER: usize = 672;
pub(crate) const MLA_MAX_SPLITS: usize = 64;

/// Configuration options for loading a Unified MLA (`GLM-4.7-Flash`, `DeepSeek-V3`) runner.
#[derive(Debug, Clone)]
pub struct MlaLoadOptions {
    /// Directory or `.zebin_pack` file containing compiled ESIMD kernels.
    pub kernels_dir: PathBuf,
    /// Maximum sequence length in tokens (clamped to `config.max_position_embeddings`).
    pub max_ctx: usize,
    /// Maximum prompt tokens processed per prefill chunk (`1..=256`).
    pub prefill_chunk_m: usize,
    /// Hot experts pinned in VRAM per MoE layer (`None` = auto-fit within VRAM budget).
    pub hot_experts_per_layer: Option<usize>,
    /// CPU worker threads for cold MoE evaluation (`0` = auto-detect physical cores).
    pub cpu_threads: usize,
    /// Explicit VRAM budget cap in bytes (`None` = auto-probe / default A770 cap).
    pub vram_cap_bytes: Option<u64>,
    /// Safety headroom subtracted from probed VRAM when `vram_cap_bytes` is `None`.
    pub vram_headroom_bytes: usize,
    /// Enable async BCS TinyLFU hot/cold expert promotion during decode.
    pub enable_eplb: bool,
    /// Optional L2 NVMe SSD persistent prefix cache directory (`None` disables L2 NVMe).
    pub kv_cache_dir: Option<PathBuf>,
    /// Maximum L2 NVMe SSD prefix cache disk usage in GiB.
    pub kv_cache_disk_gb: f64,
    /// Sliding TTL in hours for L2 NVMe prefix cache entries (`<= 0.0` disables expiry).
    pub kv_cache_ttl_hours: f64,
}

impl Default for MlaLoadOptions {
    fn default() -> Self {
        Self {
            kernels_dir: xedeek_l0::resolve_kernels_path(),
            max_ctx: 16_384,
            prefill_chunk_m: 256,
            hot_experts_per_layer: None,
            cpu_threads: 0,
            vram_cap_bytes: None,
            vram_headroom_bytes: DEFAULT_VRAM_HEADROOM_BYTES,
            enable_eplb: true,
            kv_cache_dir: None,
            kv_cache_disk_gb: DEFAULT_NVME_CACHE_DISK_GB,
            kv_cache_ttl_hours: DEFAULT_NVME_CACHE_TTL_HOURS,
        }
    }
}

define_arena_workspace! {
    /// Per-layer latent KV cache slices inside `kv_arena`.
    pub(crate) struct MlaKvLayerSlices {
        spec: MlaKvLayerSpec,
        plan: MlaKvLayerPlan,
        fields: { kv_c_i8, kv_c_sc, kv_k_pe }
    }
}

define_arena_workspace! {
    /// Named GPU scratch slices for [`MlaWorkspace`].
    pub(crate) struct MlaWsSlices {
        spec: MlaWsSpec,
        plan: MlaWsPlan,
        fields: {
            d_residual, d_norm, d_q_a, d_q_a_norm, d_q_b, d_kv_a, d_q_abs, d_o_latent,
            d_o_h, d_proj_tmp, d_mlp_gate, d_mlp_up, d_part_o, d_part_m, d_part_l,
            d_router_ids, d_router_wts, d_router_keff, d_hot_slots, d_hot_wts, d_hot_cnt,
            d_moe_mid, d_moe_pair_out, d_y_cpu
        }
    }
}

pub(crate) const fn mla_moe_scratch(ws: &MlaWsSlices) -> MoeDeviceScratch {
    MoeDeviceScratch {
        d_moe_mid: ws.d_moe_mid,
        d_moe_pair_out: ws.d_moe_pair_out,
        d_y_cpu: ws.d_y_cpu,
        d_router_ids: ws.d_router_ids,
        d_router_wts: ws.d_router_wts,
        d_router_keff: ws.d_router_keff,
        d_hot_slots: ws.d_hot_slots,
        d_hot_wts: ws.d_hot_wts,
        d_hot_cnt: ws.d_hot_cnt,
    }
}

pub(crate) fn mla_ws_spec(cfg: &ModelConfig, m: usize) -> MlaWsSpec {
    let (h, q_l, kv_l, nh) = (
        cfg.hidden_size as usize,
        cfg.q_lora_rank as usize,
        cfg.kv_lora_rank as usize,
        cfg.num_attention_heads as usize,
    );
    let (d_qk, d_v, moe_i, tk) = (
        cfg.qk_nope_head_dim as usize + MLA_ROPE_DIM,
        cfg.v_head_dim as usize,
        cfg.moe_intermediate_size as usize,
        cfg.num_experts_per_tok as usize,
    );
    let max_mlp = (cfg.intermediate_size as usize)
        .max(cfg.shared_inter as usize)
        .max(moe_i);
    MlaWsSpec {
        d_residual: m * h * 2,
        d_norm: m * h * 2,
        d_q_a: m * q_l * 2,
        d_q_a_norm: m * q_l * 2,
        d_q_b: m * nh * d_qk * 2,
        d_kv_a: m * (kv_l + MLA_ROPE_DIM) * 2,
        d_q_abs: m * nh * kv_l * 2,
        d_o_latent: m * nh * kv_l * 2,
        d_o_h: m * nh * d_v * 2,
        d_proj_tmp: m * h * 2,
        d_mlp_gate: m * max_mlp * 2,
        d_mlp_up: m * max_mlp * 2,
        d_part_o: nh * MLA_MAX_SPLITS * kv_l * 4,
        d_part_m: nh * MLA_MAX_SPLITS * 4,
        d_part_l: nh * MLA_MAX_SPLITS * 4,
        d_router_ids: m * tk * 4,
        d_router_wts: m * tk * 4,
        d_router_keff: m * 4,
        d_hot_slots: tk.max(16) * 4,
        d_hot_wts: tk.max(16) * 4,
        d_hot_cnt: 16,
        d_moe_mid: m * tk * moe_i * 2,
        d_moe_pair_out: m * tk * h * 2,
        d_y_cpu: m * h * 2,
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct MlaMlpWeights {
    pub(crate) gate: LinearWeight,
    pub(crate) up: LinearWeight,
    pub(crate) down: LinearWeight,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct MlaMoeFfnWeights {
    pub(crate) moe_layer_idx: usize,
    pub(crate) router_w: DevSlice,
    pub(crate) router_e_bias: DevSlice,
    pub(crate) hot: HotExpertSlices,
    pub(crate) shared_mlp: Option<MlaMlpWeights>,
}

#[derive(Debug, Clone, Copy)]
#[expect(
    clippy::large_enum_variant,
    reason = "Copy layer descriptor stored once per layer; nearly all layers are Moe"
)]
pub(crate) enum MlaChannelMixer {
    Dense(MlaMlpWeights),
    Moe(MlaMoeFfnWeights),
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct MlaLayerWeights {
    pub(crate) in_norm: DevSlice,
    pub(crate) q_a_proj: LinearWeight,
    pub(crate) q_a_norm: DevSlice,
    pub(crate) q_b_proj: LinearWeight,
    pub(crate) kv_a_proj: LinearWeight,
    pub(crate) qkv_a_fused: bool,
    pub(crate) kv_a_norm: DevSlice,
    pub(crate) kv_b_proj: LinearWeight,
    pub(crate) w_uk_t_q8: DevSlice,
    pub(crate) w_uk_t_sc: DevSlice,
    pub(crate) o_proj: LinearWeight,
    pub(crate) post_norm: DevSlice,
    pub(crate) kv: MlaKvLayerSlices,
    pub(crate) ffn: MlaChannelMixer,
}

fn mla_kv_segments(layers: &[MlaLayerWeights], n_tok: usize) -> Vec<(DevSlice, usize)> {
    let (c_i8_l, c_sc_l, k_pe_l) = (
        n_tok * MLA_KV_LORA_RANK,
        n_tok * MLA_KV_GROUPS * 2,
        n_tok * MLA_ROPE_DIM * 2,
    );
    layers
        .iter()
        .flat_map(|lw| {
            [
                (lw.kv.kv_c_i8, c_i8_l),
                (lw.kv.kv_c_sc, c_sc_l),
                (lw.kv.kv_k_pe, k_pe_l),
            ]
        })
        .collect()
}

/// Unified Multi-Head Latent Attention (MLA) Sparse MoE target (`GLM-4.7-Flash`, `DeepSeek-V3`).
pub struct MlaMoeTarget {
    pub(crate) cfg: ModelConfig,
    pub(crate) model_name: String,
    pub(crate) max_ctx: usize,
    pub(crate) prefill_chunk_m: usize,
    pub(crate) load_ms: f64,
    pub(crate) vram_used_bytes: u64,
    pub(crate) vram_cap_bytes: u64,
    pub(crate) runtime: L0Runtime,
    pub(crate) catalog: KernelCatalog,
    pub(crate) weight_arena: DeviceArena,
    pub(crate) kv_arena: DeviceArena,
    pub(crate) ws_arena: DeviceArena,
    pub(crate) embed_tokens_f16: Vec<u8>,
    pub(crate) layers: Vec<MlaLayerWeights>,
    pub(crate) final_norm: DevSlice,
    pub(crate) lm_head: LmHeadDevice,
    pub(crate) moe_exec: MoeExecutor,
    pub(crate) ws: MlaWsSlices,
    pub(crate) rope_bufs: [DeviceBuffer; 2],
    pub(crate) h_embed_stage: PinnedHostBuffer,
    pub(crate) h_nvme_stage: PinnedHostBuffer,
    pub(crate) cached_tokens: Vec<i32>,
    pub(crate) nvme_cache: NvmeStateCache,
}

impl MlaMoeTarget {
    /// Model configuration parsed from HuggingFace `config.json`.
    #[must_use]
    pub const fn config(&self) -> &ModelConfig {
        &self.cfg
    }

    /// Maximum supported context length in tokens.
    #[must_use]
    pub const fn max_ctx(&self) -> usize {
        self.max_ctx
    }

    /// Number of VRAM-pinned hot experts per MoE layer.
    #[must_use]
    pub fn hot_cap(&self) -> usize {
        self.moe_exec.runtime_meta().0
    }
}

impl CausalTarget for MlaMoeTarget {
    fn runtime_info(&self) -> ModelRuntimeInfo {
        let (hot_cap, _, moe_quant) = self.moe_exec.runtime_meta();
        ModelRuntimeInfo {
            model_name: self.model_name.clone(),
            max_ctx: self.max_ctx as i32,
            hot_cap: hot_cap as i32,
            num_experts: self.cfg.num_experts as i32,
            moe_quant,
            vram_used_bytes: self.vram_used_bytes,
            vram_cap_bytes: self.vram_cap_bytes,
            dflash2_enabled: false,
        }
    }

    crate::models::causal_target_methods! {
        load_ms(self => self.load_ms);
        prefill(self, ids, pos, cl, wl => {
            let bounds = (self.max_ctx, self.prefill_chunk_m);
            run_prefill_chunks("MlaMoeTarget", ids, pos, bounds, cl, wl, |c, p, cl, wl| {
                self.forward_chunk(c, p, cl, wl, MoePass::Prefill)
            })
        });
        decode_one(self, tok, pos, wl => self.forward_chunk(&[tok], pos, true, wl, MoePass::Decode));
    }

    fn enter_idle(&mut self) -> Result<(), EngineError> {
        self.moe_exec.flush_and_save(None)?;
        Ok(self.runtime.enter_idle()?)
    }

    fn reset_state(&mut self) -> Result<(), EngineError> {
        self.moe_exec.flush_and_save(None)?;
        self.cached_tokens.clear();
        Ok(())
    }

    fn try_restore_prefix(
        &mut self,
        prompt_ids: &[i32],
        max_restore_tokens: usize,
        need_logits: bool,
    ) -> Result<PrefixRestore, EngineError> {
        let lcp = l1_lcp_prefix_len(&self.cached_tokens, prompt_ids, max_restore_tokens);
        if lcp > 0 {
            self.cached_tokens.truncate(lcp);
            return Ok(PrefixRestore {
                cache_tier: 1,
                cached_tokens: lcp,
                restore_ms: 0.0,
                exact_next_token: None,
            });
        }
        if let Some((restore, tokens)) = restore_arena_segments(
            &self.nvme_cache,
            &mut self.kv_arena,
            &mut self.h_nvme_stage,
            &mut self.runtime,
            prompt_ids,
            max_restore_tokens,
            need_logits,
            |n_tok| Some(mla_kv_segments(&self.layers, n_tok)),
        )? {
            self.cached_tokens.clear();
            self.cached_tokens.extend_from_slice(&tokens);
            return Ok(restore);
        }
        Ok(PrefixRestore::default())
    }

    fn save_prefix_checkpoint(&mut self, prefix_tokens: &[i32]) -> Result<(), EngineError> {
        if prefix_tokens.is_empty()
            || self.cached_tokens.len() < prefix_tokens.len()
            || &self.cached_tokens[..prefix_tokens.len()] != prefix_tokens
            || !self.nvme_cache.can_store_exact(prefix_tokens, false)
        {
            return Ok(());
        }
        let srcs: Vec<_> = mla_kv_segments(&self.layers, prefix_tokens.len())
            .into_iter()
            .map(|(slice, len)| SegmentSrc::ArenaSlice {
                arena: &self.kv_arena,
                slice,
                len,
            })
            .collect();
        save_device_segments(
            &self.nvme_cache,
            &mut self.runtime,
            &mut self.h_nvme_stage,
            prefix_tokens,
            None,
            &srcs,
        )
    }

    fn clear_prefix_cache(&mut self) {
        self.cached_tokens.clear();
        self.nvme_cache.flush();
    }
}

/// High-level Safe Rust runner for Unified MLA Sparse MoE models (`GLM-4.7-Flash`, `DeepSeek-V3`).
pub type MlaMoeRunner = ManagedCausalEngine<MlaMoeTarget>;

impl MlaMoeRunner {
    /// Loads a `ModelFamily::MlaMoe` HuggingFace Safetensors directory.
    pub fn load(hf_dir: impl AsRef<Path>, opts: &MlaLoadOptions) -> Result<Self, EngineError> {
        Ok(Self::new(MlaMoeTarget::load(hf_dir.as_ref(), opts)?))
    }
}

#[cfg(test)]
mod offline_tests;
