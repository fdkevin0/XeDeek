//! `openai/gpt-oss-20b` (`MXFP4_G32` + `head_dim=64` SWA/Sink + YaRN RoPE) runner.

mod forward;
mod loader;

use std::path::PathBuf;

use xedeek_core::arch::{AttnWindow, LayerPlan, TokenMixerSpec};
use xedeek_core::ModelConfig;
use xedeek_l0::{DeviceArena, DeviceBuffer, KernelCatalog, L0Runtime, PinnedHostBuffer};
use xedeek_runtime::telemetry::ModelRuntimeInfo;

use crate::arena_upload::define_arena_workspace;
use crate::causal_target::{CausalTarget, DevSlice, PrefixRestore};
use crate::kv::nvme_cache::l1_lcp_prefix_len;
use crate::linear_dispatch::LinearWeight;
use crate::lm_head::LmHeadDevice;
use crate::models::causal::run_prefill_chunks;
use crate::moe::{moe_meta_bytes, resident_prefill_max_groups, HotExpertSlices, MoeDeviceScratch};
use crate::telemetry::op_profiler::{OpClass, NUM_OP_CLASSES};
use crate::EngineError;

pub(crate) const GPT_OSS_PREFILL_CHUNK_M: usize = 256;
pub(crate) const GPT_OSS_KV_PAGE_TOKENS: usize = 64;
pub(crate) const GPT_OSS_HEAD_DIM: usize = 64;
pub(crate) const GPT_OSS_SWIGLU_ALPHA: f32 = 1.702;

/// Loader and runtime options for [`crate::GptOssRunner`].
#[derive(Debug, Clone)]
pub struct GptOssLoadOptions {
    /// Directory containing `xedeek_acm_g10.zebin_pack` (or `.cpp.o` kernel bundles).
    pub kernels_dir: PathBuf,
    /// Maximum sequence length in tokens (clamped to `config.max_position_embeddings`).
    pub max_ctx: usize,
    /// Maximum prompt tokens processed per prefill chunk (`1..=256`).
    pub prefill_chunk_m: usize,
}

impl Default for GptOssLoadOptions {
    fn default() -> Self {
        Self {
            kernels_dir: xedeek_l0::resolve_kernels_path(),
            max_ctx: 16_384,
            prefill_chunk_m: GPT_OSS_PREFILL_CHUNK_M,
        }
    }
}

/// Orthogonal attention span for a `GptOssMoe` layer (`Full` causal vs `Sliding` ring window).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum GptOssAttnWindow {
    Full,
    Sliding { window: i32, ring_cap: i32 },
}

impl GptOssAttnWindow {
    #[inline]
    pub(crate) const fn kernel_args(self) -> (i32, i32) {
        match self {
            Self::Full => (0, 0),
            Self::Sliding { window, ring_cap } => (window, ring_cap),
        }
    }
}

pub(crate) fn gpt_oss_layer_window(
    layer: &LayerPlan,
    swa_ring_cap: i32,
) -> Result<GptOssAttnWindow, EngineError> {
    match layer.token_mixer {
        TokenMixerSpec::Gqa {
            head_dim, window, ..
        } if head_dim as usize == GPT_OSS_HEAD_DIM => Ok(match window {
            AttnWindow::Sliding(w) => GptOssAttnWindow::Sliding {
                window: w as i32,
                ring_cap: swa_ring_cap,
            },
            AttnWindow::Full => GptOssAttnWindow::Full,
        }),
        ref other => Err(EngineError::Runtime(format!(
            "GptOss layer {} requires GQA-{GPT_OSS_HEAD_DIM} (got {other:?})",
            layer.layer_idx
        ))),
    }
}

define_arena_workspace! {
    /// Per-layer paged Q8_0 KV cache slices inside `kv_arena`.
    pub(crate) struct GptOssKvLayerSlices {
        spec: GptOssKvLayerSpec,
        plan: GptOssKvLayerPlan,
        fields: { k_pages, k_scales, v_pages, v_scales }
    }
}

define_arena_workspace! {
    /// Named GPU scratch slices for [`GptOssWorkspace`].
    pub(crate) struct GptOssWsSlices {
        spec: GptOssWsSpec,
        plan: GptOssWsPlan,
        fields: {
            d_residual, d_norm, d_norm_pad, d_norm_pad_m1,
            d_qkv, d_q_rot, d_attn_out,
            d_router_ids, d_router_wts, d_moe_mid, d_pair_out, d_moe_meta
        }
    }
}

pub(crate) fn gpt_oss_moe_scratch(ws: &GptOssWsSlices) -> MoeDeviceScratch {
    MoeDeviceScratch {
        d_moe_mid: ws.d_moe_mid,
        d_moe_pair_out: ws.d_pair_out,
        d_router_ids: ws.d_router_ids,
        d_router_wts: ws.d_router_wts,
        ..Default::default()
    }
}

pub(crate) fn gpt_oss_max_groups(cfg: &ModelConfig, prefill_chunk_m: usize) -> usize {
    resident_prefill_max_groups(
        prefill_chunk_m,
        cfg.moe.num_experts_per_tok as usize,
        cfg.moe.num_experts as usize,
    )
    .max(1)
}

pub(crate) fn gpt_oss_ws_spec(
    cfg: &ModelConfig,
    pad_k: usize,
    prefill_chunk_m: usize,
) -> GptOssWsSpec {
    let (h, inter, q_dim, qkv_dim) = (
        cfg.hidden_size as usize,
        cfg.moe.moe_intermediate_size as usize,
        cfg.q_dim() as usize,
        cfg.qkv_dim() as usize,
    );
    let max_pairs = prefill_chunk_m * cfg.moe.num_experts_per_tok as usize;
    GptOssWsSpec {
        d_residual: prefill_chunk_m * h * 2,
        d_norm: prefill_chunk_m * h * 2,
        d_norm_pad: prefill_chunk_m * pad_k * 2,
        d_norm_pad_m1: pad_k * 2,
        d_qkv: prefill_chunk_m * qkv_dim * 2,
        d_q_rot: prefill_chunk_m * q_dim * 2,
        d_attn_out: prefill_chunk_m * q_dim * 2,
        d_router_ids: max_pairs * 4,
        d_router_wts: max_pairs * 4,
        d_moe_mid: max_pairs * inter * 2,
        d_pair_out: max_pairs * h * 2,
        d_moe_meta: moe_meta_bytes(gpt_oss_max_groups(cfg, prefill_chunk_m), prefill_chunk_m),
    }
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct GptOssLayer {
    pub(crate) input_ln: DevSlice,
    pub(crate) post_ln: DevSlice,
    pub(crate) qkv: LinearWeight,
    pub(crate) qkv_bias: DevSlice,
    pub(crate) o_proj: LinearWeight,
    pub(crate) o_bias: DevSlice,
    pub(crate) sinks: DevSlice,
    pub(crate) router_w: DevSlice,
    pub(crate) router_bias: DevSlice,
    pub(crate) experts: HotExpertSlices,
    pub(crate) experts_gu_bias: DevSlice,
    pub(crate) experts_dn_bias: DevSlice,
    pub(crate) window: GptOssAttnWindow,
    pub(crate) kv: GptOssKvLayerSlices,
}

/// 100%-VRAM-resident `openai/gpt-oss-20b` (`MXFP4_G32`) target implementing [`CausalTarget`].
pub struct GptOssTarget {
    pub(crate) model_name: String,
    pub(crate) cfg: ModelConfig,
    pub(crate) runtime: L0Runtime,
    pub(crate) catalog: KernelCatalog,
    pub(crate) embed_tokens_f16: Vec<u8>,
    pub(crate) max_ctx: usize,
    pub(crate) prefill_chunk_m: usize,
    pub(crate) pad_k: usize,
    pub(crate) weight_arena: DeviceArena,
    #[expect(dead_code, reason = "owns device KV arena referenced via DevSlice")]
    pub(crate) kv_arena: DeviceArena,
    pub(crate) ws_arena: DeviceArena,
    pub(crate) final_norm: DevSlice,
    pub(crate) lm_head: LmHeadDevice,
    pub(crate) layers: Vec<GptOssLayer>,
    pub(crate) ws: GptOssWsSlices,
    /// `[rope_cos, rope_sin, page_table, slot_table_identity]`.
    pub(crate) static_bufs: [DeviceBuffer; 4],
    pub(crate) h_embed_stage: PinnedHostBuffer,
    pub(crate) vram_used_bytes: u64,
    pub(crate) load_ms: f64,
    pub(crate) swa_ring_cap: usize,
    pub(crate) cached_tokens: Vec<i32>,
    pub(crate) kv_high_water: usize,
}

impl GptOssTarget {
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

    fn compute_op_bytes_per_tok(&self, pos: usize) -> [u64; NUM_OP_CLASSES] {
        let mut b = [0u64; NUM_OP_CLASSES];
        let (h, ne, tk) = (
            u64::from(self.cfg.hidden_size),
            u64::from(self.cfg.moe.num_experts).max(1),
            u64::from(self.cfg.moe.num_experts_per_tok),
        );
        let kv_per_tok =
            2 * u64::from(self.cfg.num_key_value_heads) * (GPT_OSS_HEAD_DIM as u64 + 4);
        for lw in &self.layers {
            let span = match lw.window {
                GptOssAttnWindow::Full => (pos + 1) as u64,
                GptOssAttnWindow::Sliding { window, .. } => ((pos + 1).min(window as usize)) as u64,
            };
            b[OpClass::NormResidual as usize] +=
                DevSlice::total_bytes(&[lw.input_ln, lw.post_ln]) + 8 * h;
            b[OpClass::AttnGqa as usize] += lw.qkv.vram_bytes()
                + lw.o_proj.vram_bytes()
                + DevSlice::total_bytes(&[lw.qkv_bias, lw.o_bias, lw.sinks])
                + span * kv_per_tok;
            b[OpClass::MoeRouterPack as usize] +=
                DevSlice::total_bytes(&[lw.router_w, lw.router_bias]);
            let gu_all =
                DevSlice::total_bytes(&[lw.experts.gu_qw, lw.experts.gu_sc, lw.experts_gu_bias]);
            let dn_all =
                DevSlice::total_bytes(&[lw.experts.dn_qw, lw.experts.dn_sc, lw.experts_dn_bias]);
            b[OpClass::MoeW3Gu as usize] += (gu_all / ne) * tk;
            b[OpClass::MoeW4Dn as usize] += (dn_all / ne) * tk;
        }
        b[OpClass::NormResidual as usize] += DevSlice::total_bytes(&[self.final_norm]) + 4 * h;
        b[OpClass::LmHeadArgmax as usize] +=
            self.lm_head.vram_bytes() + 4 * u64::from(self.cfg.active_lm_head_vocab);
        b
    }
}

impl CausalTarget for GptOssTarget {
    fn runtime_info(&self) -> ModelRuntimeInfo {
        ModelRuntimeInfo {
            model_name: self.model_name.clone(),
            max_ctx: self.max_ctx as i32,
            hot_cap: self.cfg.moe.num_experts as i32,
            num_experts: self.cfg.moe.num_experts as i32,
            moe_quant: "mxfp4_g32".into(),
            vram_used_bytes: self.vram_used_bytes,
            vram_cap_bytes: self.vram_used_bytes,
            dflash2_enabled: false,
        }
    }

    crate::models::causal_target_methods! {
        load_ms(self => self.load_ms);
        prefill(self, ids, pos, cl, wl => {
            let bounds = (self.max_ctx, self.prefill_chunk_m);
            run_prefill_chunks("GptOssTarget", ids, pos, bounds, cl, wl, |c, p, cl, wl| {
                self.forward_chunk(c, p, cl, wl)
            })
        });
        decode_one(self, tok, pos, wl => self.forward_chunk(&[tok], pos, true, wl));
        profile_decode_ops(self => runtime, Self::compute_op_bytes_per_tok);
    }

    fn enter_idle(&mut self) -> Result<(), EngineError> {
        Ok(self.runtime.enter_idle()?)
    }

    fn reset_state(&mut self) -> Result<(), EngineError> {
        self.clear_prefix_cache();
        Ok(())
    }

    fn try_restore_prefix(
        &mut self,
        prompt_ids: &[i32],
        max_restore_tokens: usize,
        _need_logits: bool,
    ) -> Result<PrefixRestore, EngineError> {
        let lcp = l1_lcp_prefix_len(&self.cached_tokens, prompt_ids, max_restore_tokens);
        let swa = self.cfg.mixer.swa_window_size as usize;
        if lcp == 0
            || (self.swa_ring_cap > 0
                && self.kv_high_water > self.swa_ring_cap
                && lcp.saturating_sub(swa) < self.kv_high_water - self.swa_ring_cap)
        {
            return Ok(PrefixRestore::default());
        }
        self.cached_tokens.truncate(lcp);
        Ok(PrefixRestore {
            cache_tier: 1,
            cached_tokens: lcp,
            restore_ms: 0.0,
            exact_next_token: None,
        })
    }

    fn clear_prefix_cache(&mut self) {
        self.cached_tokens.clear();
        self.kv_high_water = 0;
    }
}

#[cfg(test)]
mod offline_tests;
