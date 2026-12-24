//! Single-token (`M=1`) and batched (`M=B`) heterogeneous decode pipelines for `FlashNextRunner`.

mod batch;
pub(crate) mod moe;
pub(crate) mod sparse_qsa;
mod sparse_qsa_nvme;

pub use batch::forward_batch_decode_slots;
pub(crate) use batch::run_target_moe;
#[cfg(test)]
pub(crate) use moe::supports_fused_verify_mb;

use xedeek_core::AttnGateType;

use crate::flash_next::kernels::{dispatch_qsa_qkv_gate_idx, dispatch_qsa_qkv_gate_idx_arena};
use crate::flash_next::model_config_types::{
    DevSlice, DynamicHcDeviceWeights, LinearWeight, OP_TAG_GDN_AB_CONV, OP_TAG_GDN_OUT,
    OP_TAG_GDN_QKV_Z, OP_TAG_GDN_RECURRENT, OP_TAG_HC_INJECT, OP_TAG_QSA_ALL,
};
use crate::flash_next::model_types::{
    GdnLayerDeviceWeights, LayerDeviceWeights, LoadedModel, QsaLayerDeviceWeights,
    TokenMixerDeviceWeights,
};
use crate::flash_next::runtime_ops::{
    ensure_kv_backing_for_range_slot, run_dynamic_hc_input, stage_token_embeddings,
};
use crate::flash_next::runtime_ple_lm::{
    begin_ple_prefetch_slot, launch_ple_gpu_slot, run_last_token_lm_head, run_ple_step_slot,
    stage_ple_host_slot,
};
use crate::flash_next::sparse_qsa::{
    mirror_vram_kv_pages_to_host, run_host_sparse_qsa_rows, run_in_vram_sparse_qsa,
    run_sparse_qsa_row_slot, sparse_budget_for,
};
use crate::linear_dispatch::WeightQuant;
use crate::EngineError;

use self::moe::{run_single_moe_step, SingleMoeRoutes};

/// Per-slot input descriptor for one batched `M = B` (`k = 0`) decode step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecodeSlotInput {
    /// Physical state slot index (`0..model.max_batch_size`).
    pub slot_id: usize,
    /// Input token ID for this decode step.
    pub tok_id: i32,
    /// Logical sequence position of `tok_id` in this slot.
    pub pos: usize,
}

/// Output readout mode for [`forward_single_token`] (`M=1` decode).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LogitReadout {
    /// Skip LM head and synchronize state updates only.
    Skip,
    /// Compute LM head and return argmax token ID only.
    ArgmaxOnly,
    /// Compute LM head and return both argmax token ID and full FP32 logits.
    FullLogits,
}

impl LogitReadout {
    /// Builds a [`LogitReadout`] from `(compute_logits, want_logits)`.
    #[must_use]
    pub const fn from_flags(compute_logits: bool, want_logits: bool) -> Self {
        if !compute_logits {
            Self::Skip
        } else if want_logits {
            Self::FullLogits
        } else {
            Self::ArgmaxOnly
        }
    }
}

/// Execution phase for [`forward_single_token`] (`M=1` forward).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SingleTokenPhase {
    /// Autoregressive decode step (records LM-head timing in step tracker).
    Decode,
    /// Single-token prompt prefill step.
    Prefill,
}

/// Typed options for [`forward_single_token`] (`M=1` forward).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SingleTokenDecodeOpts {
    /// Whether to skip the LM head, return argmax only, or copy full FP32 logits.
    pub readout: LogitReadout,
    /// Whether this step belongs to prompt prefill or decode.
    pub phase: SingleTokenPhase,
    /// Whether asynchronous TinyLFU EPLB expert swaps are permitted during this step.
    pub allow_eplb: bool,
}

impl SingleTokenDecodeOpts {
    /// Standard decode step with EPLB enabled (`ArgmaxOnly` or `FullLogits`).
    #[must_use]
    pub const fn decode(want_logits: bool) -> Self {
        Self {
            readout: if want_logits {
                LogitReadout::FullLogits
            } else {
                LogitReadout::ArgmaxOnly
            },
            phase: SingleTokenPhase::Decode,
            allow_eplb: true,
        }
    }

    /// Standard greedy decode step (`ArgmaxOnly`, EPLB enabled).
    #[must_use]
    pub const fn decode_greedy() -> Self {
        Self::decode(false)
    }

    /// Decode step with EPLB disabled (used by profiling and parity tests).
    #[must_use]
    pub const fn decode_no_eplb(want_logits: bool) -> Self {
        Self {
            allow_eplb: false,
            ..Self::decode(want_logits)
        }
    }

    /// Single-token prefill step (EPLB disabled).
    #[must_use]
    pub const fn prefill(compute_logits: bool, want_logits: bool) -> Self {
        Self {
            readout: LogitReadout::from_flags(compute_logits, want_logits),
            phase: SingleTokenPhase::Prefill,
            allow_eplb: false,
        }
    }
}

/// Executes a single-token (`M=1`) forward pass on slot `0` at logical sequence position `pos`.
pub fn forward_single_token(
    model: &mut LoadedModel,
    tok_id: i32,
    pos: usize,
    opts: SingleTokenDecodeOpts,
) -> Result<(i32, Option<Vec<f32>>), EngineError> {
    forward_single_token_slot(model, 0, tok_id, pos, opts)
}

/// Executes a single-token (`M=1`) forward pass on `slot` at logical sequence position `pos`.
pub fn forward_single_token_slot(
    model: &mut LoadedModel,
    slot: usize,
    tok_id: i32,
    pos: usize,
    opts: SingleTokenDecodeOpts,
) -> Result<(i32, Option<Vec<f32>>), EngineError> {
    if slot >= model.max_batch_size.max(1) {
        return Err(EngineError::Runtime(format!(
            "forward_single_token_slot slot={slot} >= max_batch_size={}",
            model.max_batch_size
        )));
    }
    let vocab_max = model.config.vocab_size.saturating_sub(1) as i32;
    let clamped_tok = tok_id.clamp(0, vocab_max);
    let is_prefill = opts.phase == SingleTokenPhase::Prefill;
    ensure_kv_backing_for_range_slot(model, slot, pos, 1)?;
    model.ensure_mrope_pos(pos + 1)?;
    model.step_tracker.record_gpu_pass(&model.step_bytes, pos);
    stage_token_embeddings(model, &[clamped_tok], pos)?;
    run_layers_m1_slot(model, slot, clamped_tok, pos, opts.allow_eplb, is_prefill)?;

    let prev1 = if pos >= 1 {
        model.tok_hist_slot(slot)[1]
    } else {
        0
    };
    model.set_tok_hist_slot(slot, [prev1, clamped_tok]);
    let want_logits = match opts.readout {
        LogitReadout::Skip => {
            model.runtime.compute()?.synchronize()?;
            return Ok((0, None));
        }
        LogitReadout::ArgmaxOnly => false,
        LogitReadout::FullLogits => true,
    };
    let last_hc = model.ws.x_hc;
    let t_lm = std::time::Instant::now();
    let out = run_last_token_lm_head(model, last_hc, want_logits);
    if !is_prefill {
        model.step_tracker.record_lm_head(t_lm.elapsed());
    }
    out
}

/// Dispatch mode for GDN recurrent state update across decode, prefill, and speculative verify.
#[derive(Debug, Clone, Copy)]
pub(crate) enum GdnRecurrentMode {
    /// Standard sequential recurrent step (`m == 1` decode or fallback).
    Standard,
    /// Chunked WY-form prefill (`m > 1`).
    Chunked,
    /// Zero-copy `M=2` ping-pong verify (`(s_cur, s_spec)`).
    PingPongM2(u64, u64),
    /// Batched ping-pong verify (`(s_cur, s_spec)`).
    PingPongBatched(u64, u64),
}

/// Runs Layer-`ple_layer` PLE GPU launch (if pre-staged) or full host+GPU PLE step.
pub(crate) fn run_ple_at_layer_slot(
    model: &mut LoadedModel,
    slot: usize,
    dl: &LayerDeviceWeights,
    layer: usize,
    toks: &[i32],
    pos: usize,
    pre_staged: bool,
) -> Result<(), EngineError> {
    if model.ple.is_real() && dl.attn_hc.is_dhc_active() && layer == model.config.ple_layer as usize
    {
        if pre_staged {
            launch_ple_gpu_slot(model, slot, toks.len(), pos)?;
        } else {
            run_ple_step_slot(model, slot, toks, pos)?;
        }
    }
    Ok(())
}

/// Computes `(fuse_attn_hc, a_post, a_post_stride)` for attention/GDN output projection fusion.
#[inline]
pub(crate) fn attn_hc_fuse_params(
    model: &LoadedModel,
    dl: &LayerDeviceWeights,
    allow_fuse: bool,
) -> (bool, u64, i32) {
    let a_post = dl.attn_hc.post_addr(model.ws.hc_post);
    let a_post_stride = dl.attn_hc.post_stride();
    let out_is_w4 = dl.mixer.out_proj().quant == WeightQuant::W4A16G128;
    (
        allow_fuse && model.config.hc_count == 4 && out_is_w4,
        a_post,
        a_post_stride,
    )
}

/// Dispatches GDN QKV + optional Z projection into `replay_qkv` (or `ws.gdn_qkv`) and `ws.gdn_z`,
/// returning `has_z`.
pub(crate) fn run_gdn_qkv_z_proj(
    model: &mut LoadedModel,
    gdn: &GdnLayerDeviceWeights,
    replay_qkv: Option<xedeek_l0::DevBufMut<'_, u16>>,
    m: i32,
) -> Result<bool, EngineError> {
    let cfg = &model.config;
    let has_z = gdn.has_z_proj() && cfg.effective_gdn_gate_type() != AttnGateType::None;
    let (m_u, h_u) = (m as usize, cfg.hidden_size as usize);
    let qkv_u = gdn.qkv.out_features as usize;
    let ws = model.ws;
    let list = model.runtime.compute()?;
    list.set_profile_tag(OP_TAG_GDN_QKV_Z);
    let mut scope = model.workspace_arena.disjoint_scope();
    let x = ws.norm.borrow_ref::<u16>(&mut scope, m_u * h_u)?;
    let y_qkv = match replay_qkv {
        Some(buf) => buf,
        None => ws.gdn_qkv.borrow_mut::<u16>(&mut scope, m_u * qkv_u)?,
    };
    let z_w = has_z.then_some(gdn.z.as_ref()).flatten();
    let y_z = z_w
        .map(|zw| {
            ws.gdn_z
                .borrow_mut::<u16>(&mut scope, m_u * (zw.out_features as usize))
        })
        .transpose()?;
    crate::linear_dispatch::dispatch_gdn_qkv_z(
        &model.catalog,
        list,
        &model.weight_arena,
        &gdn.qkv,
        z_w,
        x,
        y_qkv,
        y_z,
        m,
    )?;
    Ok(has_z)
}

/// Runs a complete contiguous-sequence GDN layer (`qkv_z -> ab_conv -> recurrent -> out_proj`).
#[expect(
    clippy::too_many_arguments,
    reason = "unified GDN layer dispatch across M=1 decode, prefill, and speculative verify"
)]
pub(crate) fn run_gdn_layer_contiguous(
    model: &mut LoadedModel,
    gdn: &GdnLayerDeviceWeights,
    replay_qkv: Option<xedeek_l0::DevBufMut<'_, u16>>,
    a_dst: u64,
    b_dst: u64,
    conv_state: u64,
    rec_state: u64,
    m: i32,
    pos_start: i32,
    use_fused_ab_conv: bool,
    rec_mode: GdnRecurrentMode,
    fuse_hc: (bool, u64, i32),
) -> Result<(), EngineError> {
    let qkv_dst = replay_qkv
        .as_ref()
        .map_or(model.ws.gdn_qkv.addr, xedeek_l0::DevBufMut::device_addr);
    let has_z = run_gdn_qkv_z_proj(model, gdn, replay_qkv, m)?;
    run_gdn_ab_conv(
        model,
        gdn,
        qkv_dst,
        a_dst,
        b_dst,
        conv_state,
        m,
        pos_start,
        use_fused_ab_conv,
    )?;
    let rec_args = make_gdn_recurrent_args(model, gdn, a_dst, b_dst, rec_state, m, has_z);
    let (gdn_kh, gate_type) = (
        model.config.gdn_num_k_heads as i32,
        model.config.effective_gdn_gate_type(),
    );
    match rec_mode {
        GdnRecurrentMode::Standard => run_gdn_recurrent(model, &rec_args, false)?,
        GdnRecurrentMode::Chunked => run_gdn_recurrent(model, &rec_args, true)?,
        GdnRecurrentMode::PingPongM2(s_cur, s_spec) => {
            let list = model.runtime.compute()?;
            list.set_profile_tag(OP_TAG_GDN_RECURRENT);
            xedeek_l0::GdnKernels::new(&model.catalog).gdn_recurrent_m2_pingpong(
                list,
                &xedeek_l0::GdnRecurrentBatchedParams {
                    rec_src: s_cur,
                    rec_dst: s_spec,
                    ..rec_args
                },
                gdn_kh,
                gate_type,
                None,
                &[],
            )?;
        }
        GdnRecurrentMode::PingPongBatched(s_cur, s_spec) => {
            let list = model.runtime.compute()?;
            list.set_profile_tag(OP_TAG_GDN_RECURRENT);
            xedeek_l0::GdnKernels::new(&model.catalog).gdn_recurrent_batched_pingpong(
                list,
                &xedeek_l0::GdnRecurrentBatchedParams {
                    rec_src: s_cur,
                    rec_dst: s_spec,
                    ..rec_args
                },
                gdn_kh,
                gate_type,
                None,
                &[],
            )?;
        }
    }
    model.runtime.compute()?.set_profile_tag(OP_TAG_GDN_OUT);
    let gdn_out = model.ws.gdn_out;
    launch_linear_or_hc_inject(model, gdn_out, &gdn.out, m, fuse_hc.0, fuse_hc.1, fuse_hc.2)
}

/// Dispatches QSA QKV + optional gate + optional indexer projection, returning `(has_gate, has_idx)`.
pub(crate) fn run_qsa_qkv_proj(
    model: &mut LoadedModel,
    qsa: &QsaLayerDeviceWeights,
    replay_idx_qk: Option<xedeek_l0::DevBufMut<'_, u16>>,
    m: i32,
    use_arena_planar: bool,
) -> Result<(bool, bool), EngineError> {
    let cfg = &model.config;
    let has_gate = qsa.has_gate_proj() && cfg.attn_gate_type != AttnGateType::None;
    let has_idx = qsa.has_indexer();
    let q_dim = cfg.q_dim() as i32;
    let kv_dim = (cfg.qkv_dim() as i32 - q_dim) / 2;
    let idx_qk_dim = ((cfg.qsa_indexer_heads + 1) * cfg.qsa_indexer_head_dim) as i32;
    let hidden = cfg.hidden_size as i32;
    let ws = model.ws;
    let list = model.runtime.compute()?;
    list.set_profile_tag(OP_TAG_QSA_ALL);
    if use_arena_planar {
        let planar = (ws.qkv_planar.addr != 0).then_some(ws.qkv_planar);
        dispatch_qsa_qkv_gate_idx_arena(
            &model.catalog,
            &model.weight_arena,
            &mut model.workspace_arena,
            list,
            qsa,
            ws.norm,
            ws.qkv,
            planar,
            has_gate.then_some(ws.attn_gate),
            has_idx.then_some(ws.qsa_idx_qk_f16),
            m,
            q_dim,
            kv_dim,
            idx_qk_dim,
            hidden,
        )?;
    } else {
        let (m_u, qkv_u, q_u, id_u, h_u) = (
            m as usize,
            (q_dim + 2 * kv_dim) as usize,
            q_dim as usize,
            idx_qk_dim as usize,
            hidden as usize,
        );
        let mut scope = model.workspace_arena.disjoint_scope();
        let x = ws.norm.borrow_ref::<u16>(&mut scope, m_u * h_u)?;
        let y_qkv = ws.qkv.borrow_mut::<u16>(&mut scope, m_u * qkv_u)?;
        let y_gate = has_gate
            .then(|| ws.attn_gate.borrow_mut::<u16>(&mut scope, m_u * q_u))
            .transpose()?;
        let y_idx = if has_idx {
            Some(match replay_idx_qk {
                Some(buf) => buf,
                None => ws
                    .qsa_idx_qk_f16
                    .borrow_mut::<u16>(&mut scope, m_u * id_u)?,
            })
        } else {
            None
        };
        dispatch_qsa_qkv_gate_idx(
            &model.catalog,
            list,
            &model.weight_arena,
            qsa,
            x,
            y_qkv,
            y_gate,
            y_idx,
            m,
            q_dim,
            kv_dim,
            idx_qk_dim,
            hidden,
        )?;
    }
    Ok((has_gate, has_idx))
}

/// Launches GDN `a/b` projection + causal `conv1d_silu` (fused kernel for `use_fused`, else 2-kernel).
#[expect(
    clippy::too_many_arguments,
    reason = "shared GDN a/b + conv1d dispatch across decode, prefill, and verify"
)]
pub(crate) fn run_gdn_ab_conv(
    model: &mut LoadedModel,
    gdn: &GdnLayerDeviceWeights,
    qkv_in: u64,
    a_out: u64,
    b_out: u64,
    conv_state: u64,
    m: i32,
    pos_start: i32,
    use_fused: bool,
) -> Result<(), EngineError> {
    let (hidden, gdn_qkv, gdn_vh) = (
        model.config.hidden_size as i32,
        model.config.gdn_qkv_dim() as i32,
        model.config.gdn_num_v_heads as i32,
    );
    let list = model.runtime.compute()?;
    list.set_profile_tag(OP_TAG_GDN_AB_CONV);
    let conv_args = xedeek_l0::GdnConv1dArgs {
        qkv_in,
        conv_w: gdn.conv_w.addr,
        conv_bias: None,
        conv_state,
        qkv_out: model.ws.gdn_qkv_conv.addr,
        m,
        channels: gdn_qkv,
        ring_pos_imm: pos_start,
        ring_pos_dev: None,
    };
    if use_fused {
        xedeek_l0::GdnKernels::new(&model.catalog).gdn_ab_conv1d_silu_fused(
            list,
            &xedeek_l0::GdnAbConv1dSiluParams {
                x: model.ws.norm.addr,
                wa: gdn.a_w.addr,
                wb: gdn.b_w.addr,
                out_a: a_out,
                out_b: b_out,
                qkv_in,
                conv_w: gdn.conv_w.addr,
                conv_state,
                qkv_out: model.ws.gdn_qkv_conv.addr,
                num_v_heads: gdn_vh,
                hidden,
                channels: gdn_qkv,
                ring_pos_imm: pos_start,
                ..Default::default()
            },
            m,
            None,
            &[],
        )?;
    } else {
        let gdn_k = xedeek_l0::GdnKernels::new(&model.catalog);
        gdn_k.gdn_ab_proj_f16(
            list,
            model.ws.norm.addr,
            gdn.a_w.addr,
            gdn.b_w.addr,
            a_out,
            b_out,
            gdn_vh,
            hidden,
            m,
        )?;
        gdn_k.gdn_conv1d_silu(list, &conv_args, None, &[])?;
    }
    Ok(())
}

/// Builds standard [`xedeek_l0::GdnRecurrentBatchedParams`] for `gdn` with caller-chosen `a`, `b`, `rec_state`, and `m`.
pub(crate) fn make_gdn_recurrent_args(
    model: &LoadedModel,
    gdn: &GdnLayerDeviceWeights,
    a: u64,
    b: u64,
    rec_state: u64,
    m: i32,
    has_z: bool,
) -> xedeek_l0::GdnRecurrentBatchedParams {
    let cfg = &model.config;
    xedeek_l0::GdnRecurrentBatchedParams {
        qkv_conv: model.ws.gdn_qkv_conv.addr,
        z: if has_z { model.ws.gdn_z.addr } else { 0 },
        a,
        b,
        a_log: gdn.a_log.addr,
        dt_bias: gdn.dt_bias.addr,
        norm_w: gdn.norm_w.addr,
        rec_src: rec_state,
        rec_dst: rec_state,
        out: model.ws.gdn_out.addr,
        m,
        num_v_heads: cfg.gdn_num_v_heads as i32,
        eps: cfg.rms_norm_eps,
        q_scale: 1.0f32 / (cfg.gdn_head_dim as f32).sqrt(),
        ..Default::default()
    }
}

/// Runs `gdn_chunked_prefill` (`use_chunked`) or `gdn_recurrent_step` from a [`xedeek_l0::GdnRecurrentBatchedParams`].
pub(crate) fn run_gdn_recurrent(
    model: &mut LoadedModel,
    args: &xedeek_l0::GdnRecurrentBatchedParams,
    use_chunked: bool,
) -> Result<(), EngineError> {
    let (num_k_heads, gate_type) = (
        model.config.gdn_num_k_heads as i32,
        model.config.effective_gdn_gate_type(),
    );
    let (cat, list) = (&model.catalog, model.runtime.compute()?);
    list.set_profile_tag(OP_TAG_GDN_RECURRENT);
    let gdn_k = xedeek_l0::GdnKernels::new(cat);
    if use_chunked {
        gdn_k.gdn_chunked_prefill(
            list,
            &xedeek_l0::GdnChunkedPrefillParams {
                qkv_conv: args.qkv_conv,
                z: args.z,
                a: args.a,
                b: args.b,
                a_log: args.a_log,
                dt_bias: args.dt_bias,
                norm_w: args.norm_w,
                rec_state: args.rec_src,
                out: args.out,
                m: args.m,
                num_v_heads: args.num_v_heads,
                eps: args.eps,
                q_scale: args.q_scale,
                ..Default::default()
            },
            num_k_heads,
            gate_type,
        )?;
    } else {
        gdn_k.gdn_recurrent_step(list, args, num_k_heads, gate_type, None, &[])?;
    }
    Ok(())
}

/// Dispatches `gqa_decode_256` (standard or split-KV) against `kv` for `m` rows.
#[expect(
    clippy::too_many_arguments,
    reason = "shared GQA-256 decode dispatch across decode, prefill, sparse_qsa, and verify"
)]
pub(crate) fn dispatch_gqa_decode_256(
    model: &mut LoadedModel,
    kv: xedeek_l0::PagedKvBufs,
    q_rot: u64,
    attn_gate: Option<u64>,
    attn_out: u64,
    m: i32,
    pos_start: i32,
    gate_type: AttnGateType,
    use_split: bool,
) -> Result<(), EngineError> {
    let args = xedeek_l0::GqaDecode256Args {
        q_rot,
        attn_gate,
        kv,
        attn_out,
        m,
        pos_start_imm: pos_start,
        pos_start_dev: None,
        n_heads: model.config.num_attention_heads as i32,
        n_kv_heads: model.config.num_key_value_heads as i32,
        gate_type,
    };
    let list = model.runtime.compute()?;
    let attn = xedeek_l0::AttnKernels::new(&model.catalog);
    if use_split {
        attn.gqa_decode_256_split(
            list,
            &args,
            model.ws.gqa_split_scratch.addr,
            None,
            None,
            &[],
        )?;
    } else {
        attn.gqa_decode_256(list, &args, None, &[])?;
    }
    Ok(())
}

/// Runs layer attention pre-norm (`attn_hc`) for `m` tokens.
pub(crate) fn run_layer_attn_norm(
    model: &mut LoadedModel,
    dl: &LayerDeviceWeights,
    m: usize,
) -> Result<(), EngineError> {
    run_hc_input_norm(
        model,
        &dl.attn_hc.dhc,
        dl.attn_hc.hc_pre,
        Some(dl.attn_hc.hc_res),
        dl.attn_hc.norm,
        m,
        true,
        true,
    )
}

/// Runs post-attention HC inject (unless already fused) + MLP pre-norm for `m` tokens.
pub(crate) fn run_layer_post_attn(
    model: &mut LoadedModel,
    dl: &LayerDeviceWeights,
    m: usize,
    fused_attn_hc: bool,
) -> Result<(), EngineError> {
    if !fused_attn_hc {
        inject_hc_block(
            model,
            dl.attn_hc.is_dhc_active(),
            model.ws.attn_proj,
            dl.attn_hc.hc_post,
            m,
        )?;
    }
    run_hc_input_norm(
        model,
        &dl.mlp_hc.dhc,
        dl.mlp_hc.hc_pre,
        Some(dl.mlp_hc.hc_res),
        dl.mlp_hc.norm,
        m,
        true,
        true,
    )
}
#[expect(
    clippy::too_many_arguments,
    reason = "shared HC/DHC input mix + RMSNorm dispatch across M=1, M=B, and verify"
)]
pub(crate) fn run_hc_input_norm(
    model: &mut LoadedModel,
    dhc: &DynamicHcDeviceWeights,
    hc_pre: DevSlice,
    hc_res: Option<DevSlice>,
    norm_w: DevSlice,
    m: usize,
    write_post: bool,
    run_rmsnorm: bool,
) -> Result<(), EngineError> {
    let (hidden, eps) = (model.config.hidden_size as i32, model.config.rms_norm_eps);
    if dhc.active {
        return run_dynamic_hc_input(
            model,
            dhc,
            None,
            model.ws.x_hc,
            model.ws.norm,
            write_post.then_some(model.ws.hc_post.addr),
            m as i32,
        );
    }
    let list = model.runtime.compute()?;
    for ti in 0..m {
        let xhc_t = model
            .ws
            .x_hc
            .offset_bytes(ti * 4 * (hidden as usize) * 2)
            .addr;
        let xin_t = model.ws.x_in.offset_bytes(ti * (hidden as usize) * 2).addr;
        xedeek_l0::MiscKernels::new(&model.catalog).hc_input_mix(
            list,
            xhc_t,
            hc_pre.addr,
            xin_t,
            hidden,
            1,
            hc_res.map(|r| r.addr),
            hc_res.map(|_| xhc_t),
        )?;
    }
    if run_rmsnorm {
        crate::causal_target::rmsnorm_f16_typed(
            &model.catalog,
            list,
            &mut model.workspace_arena,
            &model.weight_arena,
            model.ws.x_in,
            norm_w,
            model.ws.norm,
            m as i32,
            hidden,
            eps,
        )?;
    }
    Ok(())
}

/// Injects one `[m, hidden]` block output back into `ws.x_hc` using DHC or static `h_post`.
pub(crate) fn inject_hc_block(
    model: &mut LoadedModel,
    dhc_active: bool,
    block_out: DevSlice,
    hc_post_static: DevSlice,
    m: usize,
) -> Result<(), EngineError> {
    let hidden = model.config.hidden_size as i32;
    let list = model.runtime.compute()?;
    list.set_profile_tag(OP_TAG_HC_INJECT);
    let misc = xedeek_l0::MiscKernels::new(&model.catalog);
    if dhc_active {
        misc.hc_block_inject(
            list,
            model.ws.x_hc.addr,
            block_out.addr,
            model.ws.hc_post.addr,
            model.ws.x_hc.addr,
            hidden,
            m as i32,
            None,
        )?;
        return Ok(());
    }
    for ti in 0..m {
        let xhc_t = model
            .ws
            .x_hc
            .offset_bytes(ti * 4 * (hidden as usize) * 2)
            .addr;
        let bo_t = block_out.offset_bytes(ti * (hidden as usize) * 2).addr;
        misc.hc_block_inject(
            list,
            xhc_t,
            bo_t,
            hc_post_static.addr,
            xhc_t,
            hidden,
            1,
            None,
        )?;
    }
    Ok(())
}

/// Launches either fused `w4a16_linear_hc_inject` directly into `ws.x_hc` or standard `linear_f16` into `ws.attn_proj`.
pub(crate) fn launch_linear_or_hc_inject(
    model: &mut LoadedModel,
    x: DevSlice,
    weight: &LinearWeight,
    m: i32,
    fuse_hc_inject: bool,
    post_addr: u64,
    post_stride: i32,
) -> Result<(), EngineError> {
    let list = model.runtime.compute()?;
    if fuse_hc_inject {
        xedeek_l0::W4a16Kernels::new(&model.catalog).w4a16_linear_hc_inject(
            list,
            &xedeek_l0::W4a16HcInjectArgs {
                x: x.addr,
                qweight: weight.w.addr,
                scales: weight.s.addr,
                x_hc: model.ws.x_hc.addr,
                hc_post: post_addr,
                hc_post_stride: post_stride,
                m,
                n: weight.out_features,
                k: weight.in_features,
            },
            None,
            &[],
        )?;
    } else {
        weight.linear_f16(
            &model.catalog,
            list,
            &model.weight_arena,
            &mut model.workspace_arena,
            (x, model.ws.attn_proj),
            m,
        )?;
    }
    Ok(())
}

/// Dispatches dense QSA `qknorm_prope_kvwrite[_with_idx]` into `kv_layers[qsa.qsa_idx]`.
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors dense QSA QKNorm + RoPE + paged KV write kernel operands"
)]
pub(crate) fn run_dense_qsa_kvwrite(
    model: &mut LoadedModel,
    qsa: &QsaLayerDeviceWeights,
    qkv_addr: u64,
    q_rot_addr: u64,
    idx_qk_addr: u64,
    k_idx_cache: DevSlice,
    page_tbl: u64,
    m: i32,
    pos_start: i32,
    has_idx: bool,
    sparse_budget: usize,
) -> Result<(), EngineError> {
    let (n_heads, n_kv, eps) = (
        model.config.num_attention_heads as i32,
        model.config.num_key_value_heads as i32,
        model.config.rms_norm_eps,
    );
    let kv = model.kv_layers[qsa.qsa_idx].paged_bufs(page_tbl);
    let (rope_cos, rope_sin) = model.rope_addrs();
    let need_idx_cache = has_idx
        && k_idx_cache.addr != 0
        && model.max_ctx > sparse_budget
        && model.config.qsa_compress > 0;
    let list = model.runtime.compute()?;
    if need_idx_cache {
        xedeek_l0::AttnKernels::new(&model.catalog).qknorm_prope_kvwrite_with_idx(
            list,
            &xedeek_l0::QknormPropeKvwriteWithIdxParams {
                qkv: qkv_addr,
                q_norm: qsa.q_norm.opt_addr().unwrap_or(0),
                k_norm: qsa.k_norm.opt_addr().unwrap_or(0),
                rope_cos,
                rope_sin,
                q_out: q_rot_addr,
                k_pages: kv.k_pages,
                k_scales: kv.k_scales,
                v_pages: kv.v_pages,
                v_scales: kv.v_scales,
                page_table: kv.page_table,
                idx_qk_f16: idx_qk_addr,
                idx_q_norm: qsa.idx_q_norm.opt_addr().unwrap_or(0),
                idx_k_norm: qsa.idx_k_norm.opt_addr().unwrap_or(0),
                k_idx_cache: k_idx_cache.opt_addr().unwrap_or(0),
                pos_start_imm: pos_start,
                n_heads,
                n_kv_heads: n_kv,
                m,
                idx_compress: model.config.qsa_compress as i32,
                eps,
                ..Default::default()
            },
            None,
            &[],
        )?;
    } else {
        xedeek_l0::AttnKernels::new(&model.catalog).qknorm_prope_kvwrite(
            list,
            &xedeek_l0::QknormPropeKvwriteParams {
                qkv: qkv_addr,
                q_norm: qsa.q_norm.opt_addr().unwrap_or(0),
                k_norm: qsa.k_norm.opt_addr().unwrap_or(0),
                rope_cos,
                rope_sin,
                q_out: q_rot_addr,
                k_pages: kv.k_pages,
                k_scales: kv.k_scales,
                v_pages: kv.v_pages,
                v_scales: kv.v_scales,
                page_table: kv.page_table,
                pos_start_imm: pos_start,
                n_heads,
                n_kv_heads: n_kv,
                eps,
                ..Default::default()
            },
            m,
            None,
            &[],
        )?;
    }
    Ok(())
}

pub(crate) fn run_target_qsa(
    model: &mut LoadedModel,
    qsa: &QsaLayerDeviceWeights,
    replay_idx_qk: Option<xedeek_l0::DevBufMut<'_, u16>>,
    m: usize,
    pos_start: usize,
    vram_prefix_m: usize,
    fuse_hc: (bool, u64, i32),
) -> Result<(), EngineError> {
    let m_i32 = m as i32;
    let gate_type = model.config.attn_gate_type;
    let sparse_budget = sparse_budget_for(model);
    let qi = qsa.qsa_idx;
    let idx_qk_dst = replay_idx_qk.as_ref().map_or(
        model.ws.qsa_idx_qk_f16.addr,
        xedeek_l0::DevBufMut::device_addr,
    );
    let (has_gate, has_idx) = run_qsa_qkv_proj(model, qsa, replay_idx_qk, m_i32, false)?;
    let host_migrated = model.host_sparse_kv.as_ref().is_some_and(|h| h.migrated);
    let vram_m = if host_migrated {
        vram_prefix_m.min(m)
    } else {
        m
    };
    if host_migrated && vram_m > 0 {
        model.kv_alloc.ensure_tokens(pos_start + vram_m)?;
    }
    // KV location and the attention budget are independent row boundaries.
    let dense_m = if has_idx && qsa.has_k_idx_cache() {
        sparse_budget.saturating_sub(pos_start).min(vram_m)
    } else {
        vram_m
    };
    if dense_m > 0 {
        let pt = model.d_kv_page_table.device_addr();
        run_dense_qsa_kvwrite(
            model,
            qsa,
            model.ws.qkv.addr,
            model.ws.q_rot.addr,
            idx_qk_dst,
            qsa.k_idx_cache,
            pt,
            dense_m as i32,
            pos_start as i32,
            has_idx,
            sparse_budget,
        )?;
        let kv = model.kv_layers[qi].paged_bufs(pt);
        dispatch_gqa_decode_256(
            model,
            kv,
            model.ws.q_rot.addr,
            has_gate.then_some(model.ws.attn_gate.addr),
            model.ws.attn_out.addr,
            dense_m as i32,
            pos_start as i32,
            gate_type,
            true,
        )?;
    }
    if dense_m < vram_m {
        run_in_vram_sparse_qsa(model, qsa, idx_qk_dst, pos_start, dense_m..vram_m)?;
    }
    if host_migrated {
        mirror_vram_kv_pages_to_host(model, qi, pos_start, vram_m)?;
        run_host_sparse_qsa_rows(model, qsa, idx_qk_dst, pos_start, m, vram_m)?;
    }
    let attn_out = model.ws.attn_out;
    launch_linear_or_hc_inject(
        model,
        attn_out,
        &qsa.o_proj,
        m_i32,
        fuse_hc.0,
        fuse_hc.1,
        fuse_hc.2,
    )
}

/// Runs single-row (`m = 1`) QSA attention for `slot` (host-sparse, in-VRAM sparse, or dense split-GQA).
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors per-slot single-row QSA decode addresses across M=1 and M=B"
)]
pub(super) fn run_qsa_row_slot(
    model: &mut LoadedModel,
    layer: usize,
    slot: usize,
    qsa: &QsaLayerDeviceWeights,
    qkv_addr: u64,
    q_rot_addr: u64,
    gate_addr: Option<u64>,
    attn_out_addr: u64,
    idx_qk_addr: u64,
    pos: usize,
    has_idx: bool,
    sparse_budget: usize,
    gate_type: AttnGateType,
) -> Result<(), EngineError> {
    let k_idx_cache = model.qsa_k_idx_slot(layer, qsa, slot);
    let host_migrated = model.host_sparse_kv_slot(slot).is_some_and(|h| h.migrated);
    if host_migrated || (has_idx && k_idx_cache.addr != 0 && pos >= sparse_budget) {
        run_sparse_qsa_row_slot(
            model,
            slot,
            qsa,
            qkv_addr,
            q_rot_addr,
            gate_addr,
            attn_out_addr,
            idx_qk_addr,
            k_idx_cache,
            pos,
            gate_type,
            host_migrated,
        )
    } else {
        let page_tbl = model.kv_page_table_addr(slot);
        run_dense_qsa_kvwrite(
            model,
            qsa,
            qkv_addr,
            q_rot_addr,
            idx_qk_addr,
            k_idx_cache,
            page_tbl,
            1,
            pos as i32,
            has_idx,
            sparse_budget,
        )?;
        let kv = model.kv_layers[qsa.qsa_idx].paged_bufs(page_tbl);
        dispatch_gqa_decode_256(
            model,
            kv,
            q_rot_addr,
            gate_addr,
            attn_out_addr,
            1,
            pos as i32,
            gate_type,
            true,
        )
    }
}

pub(super) fn run_layers_m1_slot(
    model: &mut LoadedModel,
    slot: usize,
    clamped_tok: i32,
    pos: usize,
    allow_eplb: bool,
    is_prefill: bool,
) -> Result<(), EngineError> {
    let layers = std::sync::Arc::clone(&model.layers);
    let gate_type = model.config.attn_gate_type;
    let ple_overlap = model.ple_overlap_active();
    let sparse_budget = sparse_budget_for(model);
    let mut promo_ev_pending = false;
    if ple_overlap {
        begin_ple_prefetch_slot(model, slot, &[clamped_tok], pos)?;
    }

    for (l, dl) in layers.iter().enumerate() {
        run_ple_at_layer_slot(model, slot, dl, l, &[clamped_tok], pos, ple_overlap)?;
        run_layer_attn_norm(model, dl, 1)?;

        let (fuse_attn_hc, a_post, _) = attn_hc_fuse_params(model, dl, true);
        match &dl.mixer {
            TokenMixerDeviceWeights::Gdn(gdn) => {
                let conv_state = model.gdn_conv_slot(gdn, slot).addr;
                let rec_state = model.gdn_rec_addr(gdn, slot);
                run_gdn_layer_contiguous(
                    model,
                    gdn,
                    None,
                    model.ws.gdn_a.addr,
                    model.ws.gdn_b.addr,
                    conv_state,
                    rec_state,
                    1,
                    pos as i32,
                    true,
                    GdnRecurrentMode::Standard,
                    (fuse_attn_hc, a_post, 0),
                )?;
            }
            TokenMixerDeviceWeights::Qsa(qsa) => {
                let (has_gate, has_idx) = run_qsa_qkv_proj(model, qsa, None, 1, false)?;
                run_qsa_row_slot(
                    model,
                    l,
                    slot,
                    qsa,
                    model.ws.qkv.addr,
                    model.ws.q_rot.addr,
                    has_gate.then_some(model.ws.attn_gate.addr),
                    model.ws.attn_out.addr,
                    model.ws.qsa_idx_qk_f16.addr,
                    pos,
                    has_idx,
                    sparse_budget,
                    gate_type,
                )?;
                let attn_out = model.ws.attn_out;
                launch_linear_or_hc_inject(
                    model,
                    attn_out,
                    &qsa.o_proj,
                    1,
                    fuse_attn_hc,
                    a_post,
                    0,
                )?;
            }
        }

        run_layer_post_attn(model, dl, 1, fuse_attn_hc)?;
        let routes = if is_prefill {
            SingleMoeRoutes::Prefill
        } else {
            SingleMoeRoutes::Decode {
                promo_pending: (allow_eplb && model.enable_eplb).then_some(&mut promo_ev_pending),
            }
        };
        run_single_moe_step(model, l, routes)?;
        if l == 0 && ple_overlap {
            stage_ple_host_slot(model, slot, &[clamped_tok], pos)?;
        }
    }
    Ok(())
}
