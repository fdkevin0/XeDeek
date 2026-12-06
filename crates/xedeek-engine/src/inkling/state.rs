//! Device state, 48-visit schedule, and workspace allocation for `Inkling-2-Mini`.

use std::path::PathBuf;

use xedeek_core::{ModelConfig, TensorDType};
use xedeek_l0::{ArenaAlloc, DeviceArena, KernelCatalog, L0Context, L0Runtime, PinnedHostBuffer};

use crate::causal_target::{DevSlice, MAX_VERIFY_M, ZERO_ALLOC};
use crate::flash_next::moe_packs::{
    DEV_HOT_META_SIZE_BYTES, MAX_ROUTED_EXPERTS_CAP, PREFILL_META_GROUP_STRIDE,
};
use crate::lm_head::WeightQuant;
use crate::EngineError;

use super::kernels::{
    INKLING_ATTNRES_MAX_BLOCKS, INKLING_CROSS_PASS_RANK, INKLING_SCONV_RING_SLOTS,
};

pub(crate) const INKLING_UNPADDED_VOCAB: usize = 200_058;
/// Maximum batch size for chunked batched prefill (`M <= 256`, `~49 MiB` workspace, `0 MB` GTT spill).
pub(crate) const INKLING_BATCH_M: usize = 256;
/// Worst-case grouped MoE bucket bound for `M <= 256, E = 128, top_k = 8` (`128 + 256 = 384`).
pub(crate) const INKLING_MAX_MOE_GROUPS: usize = 384;
/// Byte size of the flat device `PrefillMoeMeta` buffer for Inkling chunked prefill.
pub(crate) const INKLING_PREFILL_MOE_META_BYTES: usize = INKLING_MAX_MOE_GROUPS
    * (4 + 4 + PREFILL_META_GROUP_STRIDE * 12)
    + INKLING_BATCH_M * (4 + MAX_ROUTED_EXPERTS_CAP * 4);
/// Pruned W4A16 draft LM head vocabulary size for DSpark (`6.1×` smaller than full 200K vocab).
pub(crate) const INKLING_DSPARK_DRAFT_VOCAB: usize = 32_768;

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
    /// Optional built-in 3L DSpark MTP drafter path (HF directory with `mtp.safetensors` or direct `.safetensors` file).
    pub dspark_mtp_path: Option<PathBuf>,
}

impl Default for InklingLoadOptions {
    fn default() -> Self {
        Self {
            kernels_dir: xedeek_l0::resolve_kernels_path(),
            max_ctx: 4096,
            moe_top_p: 1.0,
            moe_min_k: 8,
            dspark_mtp_path: None,
        }
    }
}

/// Device weight slices for one physical Inkling-2-Mini transformer layer.
#[derive(Debug, Clone)]
pub struct InklingLayerWeights {
    pub(crate) attn_norm: DevSlice,
    pub(crate) k_in_norm: DevSlice,
    pub(crate) v_in_norm: DevSlice,
    pub(crate) sconv_w_static: DevSlice,
    pub(crate) k_sconv_w: DevSlice,
    pub(crate) v_sconv_w: DevSlice,
    pub(crate) k_sconv_proj: DevSlice,
    pub(crate) v_sconv_proj: DevSlice,
    pub(crate) mlp_sconv_w: DevSlice,
    pub(crate) qkv_quant: WeightQuant,
    pub(crate) qkv_w: DevSlice,
    pub(crate) qkv_s: DevSlice,
    pub(crate) qkv_gs: f32,
    pub(crate) qrgs_rows: i32,
    pub(crate) wk_quant: WeightQuant,
    pub(crate) wk_w: DevSlice,
    pub(crate) wk_s: DevSlice,
    pub(crate) wk_gs: f32,
    pub(crate) wv_quant: WeightQuant,
    pub(crate) wv_w: DevSlice,
    pub(crate) wv_s: DevSlice,
    pub(crate) wv_gs: f32,
    pub(crate) q_clip_scale: DevSlice,
    pub(crate) rel_clip_scale: DevSlice,
    pub(crate) rel_bias: DevSlice,
    pub(crate) rel_buckets: i32,
    pub(crate) d_rel_proj: i32,
    pub(crate) o_quant: WeightQuant,
    pub(crate) o_w: DevSlice,
    pub(crate) o_s: DevSlice,
    pub(crate) o_gs: f32,
    pub(crate) mlp_norm: DevSlice,
    pub(crate) router_w: DevSlice,
    pub(crate) router_bias: DevSlice,
    pub(crate) experts_gu_quant: TensorDType,
    pub(crate) experts_dn_quant: TensorDType,
    pub(crate) experts_gate_up_w: DevSlice,
    pub(crate) experts_gate_up_s: DevSlice,
    pub(crate) experts_gu_gs: DevSlice,
    pub(crate) experts_down_w: DevSlice,
    pub(crate) experts_down_s: DevSlice,
    pub(crate) experts_dn_gs: DevSlice,
    pub(crate) attnres_q: DevSlice,
    pub(crate) mlp_query: DevSlice,
    pub(crate) ctrl_w_down: DevSlice,
    pub(crate) ctrl_w_up_forget: DevSlice,
    pub(crate) ctrl_w_up_gain: DevSlice,
}

impl Default for InklingLayerWeights {
    fn default() -> Self {
        let null = DevSlice::null();
        Self {
            attn_norm: null,
            k_in_norm: null,
            v_in_norm: null,
            sconv_w_static: null,
            k_sconv_w: null,
            v_sconv_w: null,
            k_sconv_proj: null,
            v_sconv_proj: null,
            mlp_sconv_w: null,
            qkv_quant: WeightQuant::W4A16G128,
            qkv_w: null,
            qkv_s: null,
            qkv_gs: 1.0,
            qrgs_rows: 0,
            wk_quant: WeightQuant::W4A16G128,
            wk_w: null,
            wk_s: null,
            wk_gs: 1.0,
            wv_quant: WeightQuant::W4A16G128,
            wv_w: null,
            wv_s: null,
            wv_gs: 1.0,
            q_clip_scale: null,
            rel_clip_scale: null,
            rel_bias: null,
            rel_buckets: 0,
            d_rel_proj: 0,
            o_quant: WeightQuant::W4A16G128,
            o_w: null,
            o_s: null,
            o_gs: 1.0,
            mlp_norm: null,
            router_w: null,
            router_bias: null,
            experts_gu_quant: TensorDType::W4A16G128,
            experts_dn_quant: TensorDType::W4A16G128,
            experts_gate_up_w: null,
            experts_gate_up_s: null,
            experts_gu_gs: null,
            experts_down_w: null,
            experts_down_s: null,
            experts_dn_gs: null,
            attnres_q: null,
            mlp_query: null,
            ctrl_w_down: null,
            ctrl_w_up_forget: null,
            ctrl_w_up_gain: null,
        }
    }
}

/// One logical visit in the 48-visit looped Inkling-2-Mini schedule (`L0..5, 3x L6..17, L18..23`).
#[derive(Debug, Clone)]
pub struct InklingVisit {
    pub(crate) phys_layer: usize,
    pub(crate) pass_idx: usize,
    pub(crate) is_global: bool,
    pub(crate) max_kv_slots: usize,
    pub(crate) k_cache: DevSlice,
    pub(crate) k_scales: DevSlice,
    pub(crate) v_cache: DevSlice,
    pub(crate) v_scales: DevSlice,
    pub(crate) sconv_ring: DevSlice,
    pub(crate) mlp_sconv_ring: DevSlice,
    pub(crate) k_sconv_ring: DevSlice,
    pub(crate) v_sconv_ring: DevSlice,
}

/// Scratch workspace for `M=1` forward and `M=2..8` 0-ULP speculative verify.
#[derive(Debug, Clone, Default)]
pub(crate) struct InklingWorkspace {
    pub(crate) d_token_id: DevSlice,
    pub(crate) d_residual: DevSlice,
    pub(crate) d_res_post_attn: DevSlice,
    pub(crate) d_prelude: DevSlice,
    pub(crate) d_saved: DevSlice,
    pub(crate) d_prior_last: DevSlice,
    pub(crate) d_attn_in_0: DevSlice,
    pub(crate) d_attn_in_1: DevSlice,
    pub(crate) d_attn_in_2: DevSlice,
    pub(crate) d_qrgs: DevSlice,
    pub(crate) d_k_proj: DevSlice,
    pub(crate) d_v_proj: DevSlice,
    pub(crate) d_attn_out: DevSlice,
    pub(crate) d_ctrl_msg: DevSlice,
    pub(crate) d_ctrl_cat: DevSlice,
    pub(crate) d_ctrl_d: DevSlice,
    pub(crate) d_norm: DevSlice,
    pub(crate) d_conv_out: DevSlice,
    pub(crate) d_expert_ids: DevSlice,
    pub(crate) d_expert_weights: DevSlice,
    pub(crate) d_moe_mid: DevSlice,
    pub(crate) d_block_states: DevSlice,
    pub(crate) d_router_logits: DevSlice,
    pub(crate) d_logits: DevSlice,
    pub(crate) d_logits_f16: DevSlice,
    pub(crate) d_out_token: DevSlice,
    pub(crate) d_argmax_vals: DevSlice,
    pub(crate) d_argmax_idxs: DevSlice,
    pub(crate) d_moe_k_eff_accum: DevSlice,
    pub(crate) d_v_tokens: DevSlice,
    pub(crate) d_v_out_tokens: DevSlice,
    pub(crate) d_v_residual: DevSlice,
    pub(crate) d_v_res_post_attn: DevSlice,
    pub(crate) d_v_prelude: DevSlice,
    pub(crate) d_v_saved: DevSlice,
    pub(crate) d_v_prior_last: DevSlice,
    pub(crate) d_v_attn_in_0: DevSlice,
    pub(crate) d_v_attn_in_1: DevSlice,
    pub(crate) d_v_attn_in_2: DevSlice,
    pub(crate) d_v_norm: DevSlice,
    pub(crate) d_v_conv_out: DevSlice,
    pub(crate) d_v_qrgs: DevSlice,
    pub(crate) d_v_k_proj: DevSlice,
    pub(crate) d_v_v_proj: DevSlice,
    pub(crate) d_v_attn_out: DevSlice,
    pub(crate) d_v_block_states: DevSlice,
    pub(crate) d_v_expert_ids: DevSlice,
    pub(crate) d_v_expert_weights: DevSlice,
    pub(crate) d_slot_table_id: DevSlice,
    pub(crate) d_dev_hot_batch_meta: DevSlice,
    pub(crate) d_prefill_moe_meta: DevSlice,
    pub(crate) d_v_moe_mid: DevSlice,
    pub(crate) d_v_moe_pair_out: DevSlice,
    pub(crate) d_v_ctrl_msg: DevSlice,
    pub(crate) d_v_ctrl_cat: DevSlice,
    pub(crate) d_v_ctrl_d: DevSlice,
    pub(crate) d_v_router_logits: DevSlice,
    pub(crate) d_v_logits_f16: DevSlice,
    pub(crate) d_swa_kv_backup: DevSlice,
}

#[derive(Debug, Clone, Default)]
pub(crate) struct DsparkLayerWeights {
    pub(crate) attn_norm: DevSlice,
    pub(crate) dflare_norm: DevSlice,
    pub(crate) q_norm: DevSlice,
    pub(crate) k_norm: DevSlice,
    pub(crate) k_norm_ctx: DevSlice,
    pub(crate) mlp_norm: DevSlice,
    pub(crate) qkv_w: DevSlice,
    pub(crate) qkv_s: DevSlice,
    pub(crate) kv_ctx_w: DevSlice,
    pub(crate) kv_ctx_s: DevSlice,
    pub(crate) o_w: DevSlice,
    pub(crate) o_s: DevSlice,
    pub(crate) gate_up_w: DevSlice,
    pub(crate) gate_up_s: DevSlice,
    pub(crate) down_w: DevSlice,
    pub(crate) down_s: DevSlice,
    pub(crate) is_local: bool,
    pub(crate) kv_cap: usize,
    pub(crate) k_cache: DevSlice,
    pub(crate) v_cache: DevSlice,
}

pub(crate) struct DsparkState {
    pub(crate) capture_taps: bool,
    pub(crate) inter: usize,
    pub(crate) rank: usize,
    pub(crate) weight_vram_bytes: u64,
    pub(crate) kv_vram_bytes: u64,
    pub(crate) ws_vram_bytes: u64,
    #[expect(dead_code, reason = "owns resident DSpark weight slabs")]
    pub(crate) weight_arena: DeviceArena,
    #[expect(dead_code, reason = "owns resident DSpark KV slabs")]
    pub(crate) kv_arena: DeviceArena,
    pub(crate) ws_arena: DeviceArena,
    pub(crate) h_markov_w1: PinnedHostBuffer,
    pub(crate) h_draft_toks: PinnedHostBuffer,
    pub(crate) layers: [DsparkLayerWeights; 3],
    pub(crate) d_fuse_alpha: DevSlice,
    pub(crate) d_mask_embed: DevSlice,
    pub(crate) d_final_norm: DevSlice,
    pub(crate) d_markov_dflare_norm: DevSlice,
    pub(crate) d_rnn_w_sp: DevSlice,
    pub(crate) d_rnn_w_h: DevSlice,
    pub(crate) d_rnn_w_f: DevSlice,
    pub(crate) d_rnn_bias: DevSlice,
    pub(crate) d_hidden_out_w: DevSlice,
    pub(crate) d_hidden_out_b: DevSlice,
    pub(crate) d_rope_cos: DevSlice,
    pub(crate) d_rope_sin: DevSlice,
    pub(crate) d_taps: DevSlice,
    pub(crate) d_mix: DevSlice,
    pub(crate) d_kv_tmp: DevSlice,
    pub(crate) d_f_ring: DevSlice,
    pub(crate) d_block_x: DevSlice,
    pub(crate) d_normed: DevSlice,
    pub(crate) d_qkv: DevSlice,
    pub(crate) d_attn_out: DevSlice,
    pub(crate) d_gu: DevSlice,
    pub(crate) d_swiglu: DevSlice,
    pub(crate) d_c_f: DevSlice,
    pub(crate) d_c_h: DevSlice,
    pub(crate) d_state: DevSlice,
    pub(crate) d_raw_rnn: DevSlice,
    pub(crate) d_delta_h: DevSlice,
    pub(crate) d_cand_val: DevSlice,
    pub(crate) d_cand_tok_raw: DevSlice,
    pub(crate) d_cand_tok: DevSlice,
    pub(crate) d_cand_scores: DevSlice,
    pub(crate) d_draft_toks: DevSlice,
    pub(crate) draft_vocab: usize,
    pub(crate) d_draft_lm_w: DevSlice,
    pub(crate) d_draft_lm_s: DevSlice,
    pub(crate) d_draft_vocab_map: DevSlice,
}

/// Pure Safe Rust `Inkling-2-Mini` Looped MoE runner with optional built-in 3L `DSparkMtpDrafter`.
pub struct InklingRunner {
    pub(crate) model_name: String,
    pub(crate) hf_dir: PathBuf,
    pub(crate) ctx: L0Context,
    pub(crate) runtime: L0Runtime,
    pub(crate) catalog: KernelCatalog,
    pub(crate) cfg: ModelConfig,
    pub(crate) max_ctx: usize,
    pub(crate) attnres_block_size: usize,
    pub(crate) load_ms: f64,
    pub(crate) weight_vram_bytes: u64,
    pub(crate) kv_vram_bytes: u64,
    pub(crate) workspace_vram_bytes: u64,
    #[expect(
        dead_code,
        reason = "owns resident VRAM weight slabs referenced via DevSlice"
    )]
    pub(crate) weight_arena: DeviceArena,
    pub(crate) kv_arena: DeviceArena,
    pub(crate) workspace_arena: DeviceArena,
    pub(crate) h_embed_tokens: PinnedHostBuffer,
    pub(crate) h_io_buf: PinnedHostBuffer,
    pub(crate) h_verify_io: PinnedHostBuffer,
    pub(crate) h_logits_f32: PinnedHostBuffer,
    pub(crate) d_embed_norm: DevSlice,
    pub(crate) d_output_query: DevSlice,
    pub(crate) d_cross_pass_q: DevSlice,
    pub(crate) d_cross_pass_kv_q: DevSlice,
    pub(crate) d_final_norm: DevSlice,
    pub(crate) lm_head_quant: WeightQuant,
    pub(crate) lm_head_gs: f32,
    pub(crate) d_lm_head_w: DevSlice,
    pub(crate) d_lm_head_s: DevSlice,
    pub(crate) d_draft_vocab_map: DevSlice,
    pub(crate) layers: Vec<InklingLayerWeights>,
    pub(crate) visits: Vec<InklingVisit>,
    pub(crate) ws: InklingWorkspace,
    pub(crate) num_local_visits: usize,
    pub(crate) swa_snapshot_pos_start: i32,
    pub(crate) swa_snapshot_m: usize,
    pub(crate) moe_top_p: f32,
    pub(crate) moe_min_k: usize,
    pub(crate) moe_k_eff_calls: u64,
    pub(crate) dspark: Option<DsparkState>,
}

pub(crate) fn alloc_visits(
    ctx: &L0Context,
    cfg: &ModelConfig,
    max_ctx: usize,
) -> Result<(DeviceArena, Vec<InklingVisit>, u64, usize), EngineError> {
    let (n_layers, loop_s, loop_e, loop_c) = (
        cfg.num_hidden_layers as usize,
        cfg.loop_start_layer as usize,
        cfg.loop_end_layer as usize,
        cfg.loop_count as usize,
    );
    let (swa_win, glob_stride) = (
        cfg.swa_window_size as usize,
        cfg.global_attn_stride as usize,
    );
    let is_glob =
        |l: usize| swa_win == 0 || (glob_stride > 0 && (l + 1).is_multiple_of(glob_stride));
    let mut schedule = Vec::with_capacity(cfg.logical_num_layers() as usize);
    for l in 0..loop_s {
        schedule.push((l, 0));
    }
    for p in 0..loop_c {
        for l in loop_s..loop_e {
            schedule.push((l, p));
        }
    }
    for l in loop_e..n_layers {
        schedule.push((l, 0));
    }

    let mut kv_arena = DeviceArena::for_device(ctx);
    let kv_dim = cfg.kv_dim() as usize;
    let n_kv_heads = cfg.num_key_value_heads as usize;
    let mut kv_allocs = Vec::with_capacity(schedule.len());
    let (mut kv_bytes, mut num_local) = (0u64, 0usize);
    for &(l, _p) in &schedule {
        let g = is_glob(l);
        if !g {
            num_local += 1;
        }
        let slots = if g { max_ctx } else { swa_win };
        // Per-head Q8_0: int8[slots, num_kv_heads, 128] + f32[slots, num_kv_heads] (1.94x vs FP16).
        let data_b = slots * kv_dim;
        let scale_b = slots * n_kv_heads * 4;
        kv_allocs.push((
            g,
            slots,
            kv_arena.reserve(data_b)?,
            kv_arena.reserve(scale_b)?,
            kv_arena.reserve(data_b)?,
            kv_arena.reserve(scale_b)?,
        ));
        kv_bytes += (2 * (data_b + scale_b)) as u64;
    }
    kv_arena.materialize(ctx)?;
    let mut visits = Vec::with_capacity(schedule.len());
    for ((l, p), (g, slots, ka, ksa, va, vsa)) in schedule.into_iter().zip(kv_allocs) {
        visits.push(InklingVisit {
            phys_layer: l,
            pass_idx: p,
            is_global: g,
            max_kv_slots: slots,
            k_cache: DevSlice::from_alloc(&kv_arena, ka)?,
            k_scales: DevSlice::from_alloc(&kv_arena, ksa)?,
            v_cache: DevSlice::from_alloc(&kv_arena, va)?,
            v_scales: DevSlice::from_alloc(&kv_arena, vsa)?,
            sconv_ring: DevSlice::null(),
            mlp_sconv_ring: DevSlice::null(),
            k_sconv_ring: DevSlice::null(),
            v_sconv_ring: DevSlice::null(),
        });
    }
    Ok((kv_arena, visits, kv_bytes, num_local))
}

pub(crate) fn alloc_workspace(
    ctx: &L0Context,
    cfg: &ModelConfig,
    mut visits: Vec<InklingVisit>,
    num_local: usize,
    max_qrgs: usize,
) -> Result<(DeviceArena, InklingWorkspace, Vec<InklingVisit>, u64), EngineError> {
    let mut arena = DeviceArena::for_device(ctx);
    let mut ws_bytes = 0u64;
    let mut res = |bytes: usize| -> Result<ArenaAlloc, EngineError> {
        ws_bytes += bytes as u64;
        Ok(arena.reserve(bytes)?)
    };
    let (h, q, kv, tk, inter, vocab, ne) = (
        cfg.hidden_size as usize,
        cfg.q_dim() as usize,
        cfg.kv_dim() as usize,
        cfg.num_experts_per_tok as usize,
        cfg.moe_intermediate_size as usize,
        cfg.active_lm_head_vocab as usize,
        cfg.num_experts as usize,
    );
    let (qrgs, rank, swa) = (
        max_qrgs.max(6560),
        INKLING_CROSS_PASS_RANK as usize,
        cfg.swa_window_size as usize,
    );
    let (m, pairs) = (INKLING_BATCH_M, INKLING_BATCH_M * tk);

    let a_tok = res(4)?;
    let a_res = res(h * 2)?;
    let a_rpa = res(h * 2)?;
    let a_pre = res(h * 2)?;
    let a_sav = res(h * 2)?;
    let a_pri = res(h * 2)?;
    let (a_in0, a_in1, a_in2) = (res(h * 2)?, res(h * 2)?, res(h * 2)?);
    let (a_qrgs, a_kp, a_vp, a_ao) = (res(qrgs * 2)?, res(kv * 2)?, res(kv * 2)?, res(q * 2)?);
    let (a_cm, a_cc, a_cd) = (res(3 * h * 2)?, res(3 * 2 * h * 2)?, res(3 * rank * 4)?);
    let (a_nrm, a_co, a_eid, a_ewt, a_mm) = (
        res(h * 2)?,
        res(h * 2)?,
        res(tk * 4)?,
        res(tk * 4)?,
        res(tk * inter * 2)?,
    );
    let (a_bs, a_rl, a_lg, a_lg16) = (
        res(INKLING_ATTNRES_MAX_BLOCKS * h * 2)?,
        res(ne * 4)?,
        res(vocab * 4)?,
        res(vocab * 2)?,
    );
    let (a_ot, a_av, a_ai, a_ke) = (res(4)?, res(64 * 4)?, res(64 * 4)?, res(4)?);

    let (av_tok, av_ot, av_res, av_rpa) = (
        res(m * 4)?,
        res(MAX_VERIFY_M * 4)?,
        res(m * h * 2)?,
        res(m * h * 2)?,
    );
    let (av_pre, av_sav, av_pri) = (res(m * h * 2)?, res(m * h * 2)?, res(m * h * 2)?);
    let (av_in0, av_in1, av_in2) = (res(m * h * 2)?, res(m * h * 2)?, res(m * h * 2)?);
    let (av_nrm, av_co, av_qrgs) = (res(m * h * 2)?, res(m * h * 2)?, res(m * qrgs * 2)?);
    let (av_kp, av_vp, av_ao) = (res(m * kv * 2)?, res(m * kv * 2)?, res(m * q * 2)?);
    let (av_bs, av_eid, av_ewt) = (
        res(INKLING_ATTNRES_MAX_BLOCKS * m * h * 2)?,
        res(pairs * 4)?,
        res(pairs * 4)?,
    );
    let (a_slot_id, a_hot_meta, a_pre_meta) = (
        res(ne * 2)?,
        res(DEV_HOT_META_SIZE_BYTES)?,
        res(INKLING_PREFILL_MOE_META_BYTES)?,
    );
    let (av_mm, av_pair_out, av_cm, av_cc, av_cd) = (
        res(pairs * inter * 2)?,
        res(pairs * h * 2)?,
        res(m * 3 * h * 2)?,
        res(m * 3 * 2 * h * 2)?,
        res(m * 3 * rank * 4)?,
    );
    let (av_rl, av_lg16) = (res(m * ne * 4)?, res(MAX_VERIFY_M * vocab * 2)?);
    let n_kv_heads = cfg.num_key_value_heads as usize;
    let swa_slot_bytes = kv + n_kv_heads * 4;
    let a_swa_bk = if num_local > 0 && swa > 0 {
        res(num_local * (MAX_VERIFY_M - 1) * 2 * swa_slot_bytes)?
    } else {
        ZERO_ALLOC
    };

    let (rb, kv_rb) = (
        INKLING_SCONV_RING_SLOTS * h * 2,
        INKLING_SCONV_RING_SLOTS * kv * 2,
    );
    let mut ring_allocs = Vec::with_capacity(visits.len());
    for _ in 0..visits.len() {
        ring_allocs.push((res(rb)?, res(rb)?, res(kv_rb)?, res(kv_rb)?));
    }

    arena.materialize(ctx)?;
    let s = |a: ArenaAlloc| DevSlice::from_alloc(&arena, a);
    for (v, (r0, r1, r2, r3)) in visits.iter_mut().zip(ring_allocs) {
        v.sconv_ring = s(r0)?;
        v.mlp_sconv_ring = s(r1)?;
        v.k_sconv_ring = s(r2)?;
        v.v_sconv_ring = s(r3)?;
    }
    let ws = InklingWorkspace {
        d_token_id: s(a_tok)?,
        d_residual: s(a_res)?,
        d_res_post_attn: s(a_rpa)?,
        d_prelude: s(a_pre)?,
        d_saved: s(a_sav)?,
        d_prior_last: s(a_pri)?,
        d_attn_in_0: s(a_in0)?,
        d_attn_in_1: s(a_in1)?,
        d_attn_in_2: s(a_in2)?,
        d_qrgs: s(a_qrgs)?,
        d_k_proj: s(a_kp)?,
        d_v_proj: s(a_vp)?,
        d_attn_out: s(a_ao)?,
        d_ctrl_msg: s(a_cm)?,
        d_ctrl_cat: s(a_cc)?,
        d_ctrl_d: s(a_cd)?,
        d_norm: s(a_nrm)?,
        d_conv_out: s(a_co)?,
        d_expert_ids: s(a_eid)?,
        d_expert_weights: s(a_ewt)?,
        d_moe_mid: s(a_mm)?,
        d_block_states: s(a_bs)?,
        d_router_logits: s(a_rl)?,
        d_logits: s(a_lg)?,
        d_logits_f16: s(a_lg16)?,
        d_out_token: s(a_ot)?,
        d_argmax_vals: s(a_av)?,
        d_argmax_idxs: s(a_ai)?,
        d_moe_k_eff_accum: s(a_ke)?,
        d_v_tokens: s(av_tok)?,
        d_v_out_tokens: s(av_ot)?,
        d_v_residual: s(av_res)?,
        d_v_res_post_attn: s(av_rpa)?,
        d_v_prelude: s(av_pre)?,
        d_v_saved: s(av_sav)?,
        d_v_prior_last: s(av_pri)?,
        d_v_attn_in_0: s(av_in0)?,
        d_v_attn_in_1: s(av_in1)?,
        d_v_attn_in_2: s(av_in2)?,
        d_v_norm: s(av_nrm)?,
        d_v_conv_out: s(av_co)?,
        d_v_qrgs: s(av_qrgs)?,
        d_v_k_proj: s(av_kp)?,
        d_v_v_proj: s(av_vp)?,
        d_v_attn_out: s(av_ao)?,
        d_v_block_states: s(av_bs)?,
        d_v_expert_ids: s(av_eid)?,
        d_v_expert_weights: s(av_ewt)?,
        d_slot_table_id: s(a_slot_id)?,
        d_dev_hot_batch_meta: s(a_hot_meta)?,
        d_prefill_moe_meta: s(a_pre_meta)?,
        d_v_moe_mid: s(av_mm)?,
        d_v_moe_pair_out: s(av_pair_out)?,
        d_v_ctrl_msg: s(av_cm)?,
        d_v_ctrl_cat: s(av_cc)?,
        d_v_ctrl_d: s(av_cd)?,
        d_v_router_logits: s(av_rl)?,
        d_v_logits_f16: s(av_lg16)?,
        d_swa_kv_backup: if a_swa_bk == ZERO_ALLOC {
            DevSlice::null()
        } else {
            s(a_swa_bk)?
        },
    };
    Ok((arena, ws, visits, ws_bytes))
}
