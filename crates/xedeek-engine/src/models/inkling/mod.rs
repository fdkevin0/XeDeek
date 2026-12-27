//! Looped `Inkling-2-Mini` runner, device state, and unified workspace planners.

pub(crate) mod forward;
pub(crate) mod loader;
#[cfg(test)]
mod offline_tests;

use std::collections::HashMap;
use std::path::PathBuf;

use xedeek_core::arch::{AttnWindow, ModelPlan, ResidualSpec, ScheduleSpec, TokenMixerSpec};
use xedeek_core::ModelConfig;
use xedeek_l0::{
    DeviceArena, KernelCatalog, L0Context, L0Runtime, PinnedHostBuffer, INKLING_ATTNRES_MAX_BLOCKS,
    INKLING_CROSS_PASS_RANK, INKLING_SCONV_RING_SLOTS,
};
use xedeek_runtime::telemetry::ModelRuntimeInfo;

use crate::arena_upload::{define_arena_workspace, ArenaPlanner};
use crate::causal_target::{CausalTarget, DevSlice, ExpertQuant, PrefixRestore};
use crate::linear_dispatch::LinearWeight;
use crate::moe::{moe_meta_bytes, HotExpertSlices, DEV_HOT_META_SIZE_BYTES};
use crate::prefix_cache::inkling_l1::{LoopedAttnResFingerprint, LoopedL1PrefixIndex};
use crate::telemetry::op_profiler::{OpClass, NUM_OP_CLASSES};
use crate::EngineError;

pub(crate) const INKLING_UNPADDED_VOCAB: usize = 200_058;
/// Maximum batch size for chunked batched prefill (`M <= 256`, `~49 MiB` workspace, `0 MB` GTT spill).
pub(crate) const INKLING_BATCH_M: usize = 256;
/// Worst-case grouped MoE bucket bound for `M <= 256, E = 128, top_k = 8` (`128 + 256 = 384`).
pub(crate) const INKLING_MAX_MOE_GROUPS: usize = 384;

/// Options for loading [`InklingRunner`].
#[derive(Debug, Clone)]
pub struct InklingLoadOptions {
    /// Path to `kernels/` directory or `.zebin_pack` archive.
    pub kernels_dir: PathBuf,
    /// Maximum context length in tokens (clamped to `config.max_position_embeddings`).
    pub max_ctx: usize,
    /// Dynamic MoE top-p threshold (`1.0` = fixed top-k, `0.85` = dynamic).
    pub moe_top_p: f32,
    /// Minimum experts retained when `moe_top_p < 1.0`.
    pub moe_min_k: usize,
}

impl Default for InklingLoadOptions {
    fn default() -> Self {
        Self {
            kernels_dir: xedeek_l0::resolve_kernels_path(),
            max_ctx: 4096,
            moe_top_p: 1.0,
            moe_min_k: 8,
        }
    }
}

/// Top-level device weight slices shared across visits in `Inkling-2-Mini`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct InklingGlobals {
    pub(crate) d_embed_norm: DevSlice,
    pub(crate) d_output_query: DevSlice,
    pub(crate) d_cross_pass_q: DevSlice,
    pub(crate) d_cross_pass_kv_q: DevSlice,
    pub(crate) d_final_norm: DevSlice,
    pub(crate) lm_head: LinearWeight,
}

/// Device weight slices for one physical `Inkling-2-Mini` transformer layer.
#[derive(Debug, Clone, Copy)]
pub(crate) struct InklingLayerWeights {
    /// `[q/attn_norm, k_in_norm, v_in_norm]` (last two null on local layers).
    pub(crate) in_norms: [DevSlice; 3],
    /// `[attn_sconv, k_sconv_w, v_sconv_w, k_sconv_proj, v_sconv_proj, mlp_sconv]`.
    pub(crate) sconv: [DevSlice; 6],
    pub(crate) qkv: LinearWeight,
    pub(crate) wk: LinearWeight,
    pub(crate) wv: LinearWeight,
    pub(crate) q_clip_scale: DevSlice,
    pub(crate) rel_clip_scale: DevSlice,
    pub(crate) rel_bias: DevSlice,
    pub(crate) rel_buckets: i32,
    pub(crate) d_rel_proj: i32,
    pub(crate) o_proj: LinearWeight,
    pub(crate) mlp_norm: DevSlice,
    pub(crate) router_w: DevSlice,
    pub(crate) router_bias: DevSlice,
    pub(crate) experts_quant: ExpertQuant,
    pub(crate) experts: HotExpertSlices,
    pub(crate) attnres_q: DevSlice,
    pub(crate) mlp_query: DevSlice,
    /// `[w_down, w_up_forget, w_up_gain]` (all null outside the looped core).
    pub(crate) ctrl: [DevSlice; 3],
}

define_arena_workspace! {
    /// Per-visit `Q8_0` KV cache slices inside `kv_arena`.
    pub(crate) struct InklingKvLayerSlices {
        spec: InklingKvLayerSpec,
        plan: InklingKvLayerPlan,
        fields: { k_cache, k_scales, v_cache, v_scales }
    }
}

define_arena_workspace! {
    /// Per-visit short-convolution ring slices inside `workspace_arena`.
    pub(crate) struct InklingVisitRingSlices {
        spec: InklingVisitRingSpec,
        plan: InklingVisitRingPlan,
        fields: { sconv_ring, mlp_sconv_ring, k_sconv_ring, v_sconv_ring }
    }
}

define_arena_workspace! {
    /// Unified scratch workspace for `M=1` decode and `M<=256` chunked prefill.
    pub(crate) struct InklingWorkspace {
        spec: InklingWorkspaceSpec,
        plan: InklingWorkspacePlan,
        fields: {
            d_tokens, d_out_tokens, d_residual, d_res_post_attn, d_prelude, d_saved,
            d_prior_last, d_attn_in_0, d_attn_in_1, d_attn_in_2, d_norm, d_conv_out,
            d_qrgs, d_k_proj, d_v_proj, d_attn_out, d_block_states, d_expert_ids,
            d_expert_weights, d_moe_mid, d_moe_pair_out, d_ctrl_msg, d_ctrl_cat, d_ctrl_d,
            d_router_logits, d_logits, d_logits_f16, d_argmax_vals, d_argmax_idxs,
            d_moe_k_eff_accum, d_slot_table_id, d_dev_hot_batch_meta, d_prefill_moe_meta,
        }
    }
}

/// One logical visit in the looped `Inkling-2-Mini` schedule (`L0..5, 3x L6..17, L18..23`).
#[derive(Debug, Clone, Copy)]
pub(crate) struct InklingVisit {
    pub(crate) phys_layer: usize,
    pub(crate) pass_idx: usize,
    pub(crate) is_global: bool,
    pub(crate) max_kv_slots: usize,
    pub(crate) kv: InklingKvLayerSlices,
    pub(crate) rings: InklingVisitRingSlices,
}

/// Lightweight host snapshot of Inkling's wrapping state (48-visit SConv rings + local SWA KV)
/// enabling fast L1 prefix restoration on branched turns while keeping Global KV intact in VRAM.
#[derive(Debug, Clone)]
pub(crate) struct InklingL1Snapshot {
    pub(crate) rings_bytes: Vec<u8>,
    pub(crate) local_kv_bytes: Vec<u8>,
}

/// Pure Safe Rust `Inkling-2-Mini` Looped MoE runner.
pub struct InklingRunner {
    pub(crate) model_name: String,
    pub(crate) runtime: L0Runtime,
    pub(crate) catalog: KernelCatalog,
    pub(crate) cfg: ModelConfig,
    pub(crate) schedule: ScheduleSpec,
    pub(crate) max_ctx: usize,
    pub(crate) attnres_block_size: usize,
    pub(crate) load_ms: f64,
    pub(crate) vram_bytes: u64,
    pub(crate) weight_arena: DeviceArena,
    pub(crate) kv_arena: DeviceArena,
    pub(crate) workspace_arena: DeviceArena,
    pub(crate) h_embed_tokens: PinnedHostBuffer,
    pub(crate) h_io_buf: PinnedHostBuffer,
    pub(crate) h_logits_f32: PinnedHostBuffer,
    pub(crate) h_l1_stage: Option<PinnedHostBuffer>,
    pub(crate) globals: InklingGlobals,
    pub(crate) layers: Vec<InklingLayerWeights>,
    pub(crate) visits: Vec<InklingVisit>,
    pub(crate) ws: InklingWorkspace,
    pub(crate) moe_top_p: f32,
    pub(crate) moe_min_k: usize,
    pub(crate) moe_k_eff_calls: u64,
    pub(crate) l1_index: LoopedL1PrefixIndex,
    pub(crate) l1_snapshots: HashMap<u64, InklingL1Snapshot>,
}

impl InklingRunner {
    /// Model configuration parsed from HuggingFace `config.json`.
    #[must_use]
    pub const fn config(&self) -> &ModelConfig {
        &self.cfg
    }

    /// Maximum supported sequence length.
    #[must_use]
    pub const fn max_ctx(&self) -> usize {
        self.max_ctx
    }

    /// Target weight + KV + workspace VRAM in bytes.
    #[must_use]
    pub const fn target_vram_bytes(&self) -> u64 {
        self.vram_bytes
    }

    /// Current architecture, loop-schedule, `AttnRes`, SWA/SConv, and MoE-routing L1 fingerprint.
    #[must_use]
    pub(crate) fn current_l1_fingerprint(&self) -> LoopedAttnResFingerprint {
        LoopedAttnResFingerprint::new(
            &self.model_name,
            self.schedule,
            ResidualSpec::AttnRes {
                block_size: self.attnres_block_size as u32,
            },
            &self.cfg,
            (self.max_ctx, self.visits.len(), INKLING_SCONV_RING_SLOTS),
            (self.moe_top_p, self.moe_min_k),
        )
    }

    fn compute_op_bytes_per_tok(&self, pos: usize) -> [u64; NUM_OP_CLASSES] {
        let mut b = [0u64; NUM_OP_CLASSES];
        let (h, ne, tk) = (
            u64::from(self.cfg.hidden_size),
            u64::from(self.cfg.moe.num_experts).max(1),
            u64::from(self.cfg.moe.num_experts_per_tok),
        );
        let kv_per_tok =
            2 * u64::from(self.cfg.num_key_value_heads) * (u64::from(self.cfg.head_dim) + 4);
        for v in &self.visits {
            let lw = &self.layers[v.phys_layer];
            let span = ((pos + 1).min(v.max_kv_slots)) as u64;
            b[OpClass::LoopAttnRes as usize] += DevSlice::total_bytes(&[
                lw.in_norms[0],
                lw.in_norms[1],
                lw.in_norms[2],
                lw.attnres_q,
                lw.mlp_norm,
                lw.mlp_query,
                lw.ctrl[0],
                lw.ctrl[1],
                lw.ctrl[2],
            ]) + 8 * h;
            b[OpClass::AttnGqa as usize] += lw.qkv.vram_bytes()
                + lw.wk.vram_bytes()
                + lw.wv.vram_bytes()
                + lw.o_proj.vram_bytes()
                + DevSlice::total_bytes(&[lw.q_clip_scale, lw.rel_clip_scale, lw.rel_bias])
                + span * kv_per_tok;
            b[OpClass::Sconv as usize] += DevSlice::total_bytes(&lw.sconv);
            b[OpClass::MoeRouterPack as usize] +=
                DevSlice::total_bytes(&[lw.router_w, lw.router_bias]);
            let gu_all =
                DevSlice::total_bytes(&[lw.experts.gu_qw, lw.experts.gu_sc, lw.experts.gu_gs]);
            let dn_all =
                DevSlice::total_bytes(&[lw.experts.dn_qw, lw.experts.dn_sc, lw.experts.dn_gs]);
            b[OpClass::MoeW3Gu as usize] += (gu_all / ne) * tk;
            b[OpClass::MoeW4Dn as usize] += (dn_all / ne) * tk;
        }
        b[OpClass::LoopAttnRes as usize] +=
            DevSlice::total_bytes(&[self.globals.d_output_query, self.globals.d_final_norm])
                + 4 * h;
        b[OpClass::LmHeadArgmax as usize] +=
            self.globals.lm_head.vram_bytes() + 2 * u64::from(self.cfg.active_lm_head_vocab);
        b
    }
}

impl CausalTarget for InklingRunner {
    fn runtime_info(&self) -> ModelRuntimeInfo {
        let has_nvfp4 = self
            .layers
            .iter()
            .any(|lw| lw.experts_quant == ExpertQuant::Nvfp4G16);
        let has_w4a16 = self
            .layers
            .iter()
            .any(|lw| lw.experts_quant == ExpertQuant::W4A16G128);
        let moe_quant = match (has_nvfp4, has_w4a16) {
            (true, true) => "mixed_nvfp4_w4a16",
            (true, false) => "nvfp4_g16",
            _ => "w4a16_g128",
        };
        ModelRuntimeInfo {
            model_name: self.model_name.clone(),
            max_ctx: self.max_ctx as i32,
            hot_cap: self.cfg.moe.num_experts as i32,
            num_experts: self.cfg.moe.num_experts as i32,
            moe_quant: moe_quant.into(),
            vram_used_bytes: self.vram_bytes,
            vram_cap_bytes: self.vram_bytes,
            dflash2_enabled: false,
        }
    }

    crate::models::causal_target_methods! {
        load_ms(self => self.load_ms);
        reset_state(self => InklingRunner::reset_state(self));
        prefill(self, ids, pos, cl, wl => self.prefill_tokens(ids, pos, cl, wl));
        decode_one(self, tok, pos, wl => self.decode_one_token(tok, pos, wl));
        profile_decode_ops(self => runtime, Self::compute_op_bytes_per_tok);
    }

    fn enter_idle(&mut self) -> Result<(), EngineError> {
        self.runtime.enter_idle().map_err(EngineError::from)
    }

    fn try_restore_prefix(
        &mut self,
        prompt_ids: &[i32],
        max_restore_tokens: usize,
        need_logits: bool,
    ) -> Result<PrefixRestore, EngineError> {
        self.try_restore_l1_prefix(prompt_ids, max_restore_tokens, need_logits)
    }

    fn save_prefix_checkpoint(&mut self, tokens: &[i32]) -> Result<(), EngineError> {
        self.save_l1_checkpoint(tokens, false)
    }

    fn clear_prefix_cache(&mut self) {
        self.clear_l1_prefix_cache();
    }
}

/// Expands [`ModelPlan::schedule`] and per-layer [`AttnWindow`] into `(phys_layer, pass_idx, is_global, max_kv_slots)`.
pub(crate) fn inkling_visit_schedule(
    plan: &ModelPlan,
    max_ctx: usize,
) -> Vec<(usize, usize, bool, usize)> {
    let n_layers = plan.layers.len();
    let mut raw = Vec::new();
    match plan.schedule {
        ScheduleSpec::Looped {
            start,
            end,
            repeats,
        } => {
            let (s, e) = (start as usize, end as usize);
            raw.extend((0..s).map(|l| (l, 0)));
            for p in 0..repeats as usize {
                raw.extend((s..e).map(|l| (l, p)));
            }
            raw.extend((e..n_layers).map(|l| (l, 0)));
        }
        ScheduleSpec::Linear => raw.extend((0..n_layers).map(|l| (l, 0))),
    }
    raw.into_iter()
        .map(|(l, p)| match plan.layers[l].token_mixer {
            TokenMixerSpec::Gqa {
                window: AttnWindow::Sliding(w),
                ..
            } => (l, p, false, w as usize),
            _ => (l, p, true, max_ctx),
        })
        .collect()
}

pub(crate) const fn inkling_kv_spec(cfg: &ModelConfig, slots: usize) -> InklingKvLayerSpec {
    let (data_b, scale_b) = (
        slots * cfg.kv_dim() as usize,
        slots * cfg.num_key_value_heads as usize * 4,
    );
    InklingKvLayerSpec {
        k_cache: data_b,
        k_scales: scale_b,
        v_cache: data_b,
        v_scales: scale_b,
    }
}

pub(crate) const fn inkling_ring_spec(cfg: &ModelConfig) -> InklingVisitRingSpec {
    let (rb, kv_rb) = (
        INKLING_SCONV_RING_SLOTS * cfg.hidden_size as usize * 2,
        INKLING_SCONV_RING_SLOTS * cfg.kv_dim() as usize * 2,
    );
    InklingVisitRingSpec {
        sconv_ring: rb,
        mlp_sconv_ring: rb,
        k_sconv_ring: kv_rb,
        v_sconv_ring: kv_rb,
    }
}

pub(crate) fn inkling_ws_spec(
    cfg: &ModelConfig,
    max_m: usize,
    max_qrgs: usize,
) -> InklingWorkspaceSpec {
    let (h, q, kv, tk, inter, vocab, ne) = (
        cfg.hidden_size as usize,
        cfg.q_dim() as usize,
        cfg.kv_dim() as usize,
        cfg.moe.num_experts_per_tok as usize,
        cfg.moe.moe_intermediate_size as usize,
        cfg.active_lm_head_vocab as usize,
        cfg.moe.num_experts as usize,
    );
    let (qrgs, rank, pairs) = (
        max_qrgs.max(6560),
        INKLING_CROSS_PASS_RANK as usize,
        max_m * tk,
    );
    InklingWorkspaceSpec {
        d_tokens: max_m * 4,
        d_out_tokens: 4,
        d_residual: max_m * h * 2,
        d_res_post_attn: max_m * h * 2,
        d_prelude: max_m * h * 2,
        d_saved: max_m * h * 2,
        d_prior_last: max_m * h * 2,
        d_attn_in_0: max_m * h * 2,
        d_attn_in_1: max_m * h * 2,
        d_attn_in_2: max_m * h * 2,
        d_norm: max_m * h * 2,
        d_conv_out: max_m * h * 2,
        d_qrgs: max_m * qrgs * 2,
        d_k_proj: max_m * kv * 2,
        d_v_proj: max_m * kv * 2,
        d_attn_out: max_m * q * 2,
        d_block_states: INKLING_ATTNRES_MAX_BLOCKS * max_m * h * 2,
        d_expert_ids: pairs * 4,
        d_expert_weights: pairs * 4,
        d_moe_mid: pairs * inter * 2,
        d_moe_pair_out: pairs * h * 2,
        d_ctrl_msg: max_m * 3 * h * 2,
        d_ctrl_cat: max_m * 3 * 2 * h * 2,
        d_ctrl_d: max_m * 3 * rank * 4,
        d_router_logits: max_m * ne * 4,
        d_logits: vocab * 4,
        d_logits_f16: vocab * 2,
        d_argmax_vals: 64 * 4,
        d_argmax_idxs: 64 * 4,
        d_moe_k_eff_accum: 4,
        d_slot_table_id: ne * 2,
        d_dev_hot_batch_meta: DEV_HOT_META_SIZE_BYTES,
        d_prefill_moe_meta: moe_meta_bytes(INKLING_MAX_MOE_GROUPS, INKLING_BATCH_M),
    }
}

pub(crate) fn alloc_runtime_arenas(
    ctx: &L0Context,
    plan: &ModelPlan,
    cfg: &ModelConfig,
    max_ctx: usize,
    max_qrgs: usize,
) -> Result<
    (
        DeviceArena,
        DeviceArena,
        InklingWorkspace,
        Vec<InklingVisit>,
    ),
    EngineError,
> {
    let schedule = inkling_visit_schedule(plan, max_ctx);
    let mut kv_p = ArenaPlanner::for_device(ctx);
    let kv_plans: Vec<_> = schedule
        .iter()
        .map(|&(_, _, _, s)| kv_p.reserve_layout::<InklingKvLayerSlices>(inkling_kv_spec(cfg, s)))
        .collect::<Result<_, _>>()?;
    let kv_mat = kv_p.materialize(ctx)?;
    let kv_slices = kv_mat.resolve_vec::<InklingKvLayerSlices>(kv_plans)?;

    let mut ws_p = ArenaPlanner::for_device(ctx);
    let ws_plan =
        ws_p.reserve_layout::<InklingWorkspace>(inkling_ws_spec(cfg, INKLING_BATCH_M, max_qrgs))?;
    let ring_spec = inkling_ring_spec(cfg);
    let ring_plans: Vec<_> = (0..schedule.len())
        .map(|_| ws_p.reserve_layout::<InklingVisitRingSlices>(ring_spec))
        .collect::<Result<_, _>>()?;
    let ws_mat = ws_p.materialize(ctx)?;
    let ws = ws_mat.resolve_layout::<InklingWorkspace>(ws_plan)?;
    let ring_slices = ws_mat.resolve_vec::<InklingVisitRingSlices>(ring_plans)?;

    let visits = schedule
        .into_iter()
        .zip(kv_slices)
        .zip(ring_slices)
        .map(
            |(((phys_layer, pass_idx, is_global, max_kv_slots), kv), rings)| InklingVisit {
                phys_layer,
                pass_idx,
                is_global,
                max_kv_slots,
                kv,
                rings,
            },
        )
        .collect();
    Ok((kv_mat.into_arena(), ws_mat.into_arena(), ws, visits))
}
