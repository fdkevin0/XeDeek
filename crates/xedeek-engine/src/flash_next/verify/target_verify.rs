//! `M=2..8` speculative target verification (`verify_batch_topk64`),
//! 1-launch GDN + QSA/PLE/KV rollback (`commit_verify`), and chunked prompt aux capture.

use xedeek_l0::AttnGateType;

use super::mtp_runner::Qwen4MtpRunner;
use super::verify_ws::{
    supports_fused_verify_m1_4, GdnVerifyMode, VerifyWorkspace, GPU_VERIFY_TOPK,
};
use crate::causal_target::ExpertQuant;
use crate::dflash2::runner::DFlash2Runner;
use crate::flash_next::decode::moe::{
    eval_and_upload_cold_moe_batch, inject_moe_residual, MAX_COLD_GROUPS,
};
use crate::flash_next::decode::{
    inject_hc_block, launch_linear_or_hc_inject, run_dense_qsa_kvwrite, run_hc_input_norm,
};
use crate::flash_next::kernels::{
    dispatch_gdn_qkv_z, dispatch_qsa_qkv_gate_idx, gdn_ab_proj_f16, gdn_chunked_prefill,
    qsa_indexer_prep_qk,
};
use crate::flash_next::loader::experts::apply_prompt_hot_fill;
use crate::flash_next::model_config_types::{
    OP_TAG_GDN_AB_CONV, OP_TAG_GDN_OUT, OP_TAG_GDN_QKV_Z, OP_TAG_GDN_RECURRENT, OP_TAG_QSA_ALL,
};
use crate::flash_next::model_types::{LayerDeviceWeights, LoadedModel, MoeLayerMode};
use crate::flash_next::prep::budget::MAX_VERIFY_M;
use crate::flash_next::runtime_ops::stage_token_embeddings;
use crate::flash_next::runtime_ple_lm::{
    begin_ple_prefetch_slot, launch_ple_gpu_slot, run_ple_step, stage_ple_host_slot,
};
use crate::flash_next::sparse_qsa::{
    mirror_vram_kv_pages_to_host, run_host_sparse_qsa_rows, run_in_vram_sparse_qsa,
    sparse_budget_for,
};
use crate::lm_head::WeightQuant;
use crate::EngineError;

fn prefill_prompt_chunked<F>(
    model: &mut LoadedModel,
    vws: &mut VerifyWorkspace,
    prompt_ids: &[i32],
    pos_start: usize,
    capture_aux: bool,
    mut on_chunk: F,
) -> Result<i32, EngineError>
where
    F: FnMut(&mut LoadedModel, &VerifyWorkspace, usize, usize) -> Result<(), EngineError>,
{
    let (mut off, mut first_tok) = (0usize, 0i32);
    if prompt_ids.len() > 128 {
        let prefix_len = prompt_ids.len() - 64;
        crate::flash_next::prefill::prefill_tokens(
            model,
            &prompt_ids[..prefix_len],
            pos_start,
            false,
            false,
        )?;
        off = prefix_len;
    }
    let (mut topk_vals, mut topk_ids) = (
        vec![0.0f32; MAX_VERIFY_M * GPU_VERIFY_TOPK],
        vec![0i32; MAX_VERIFY_M * GPU_VERIFY_TOPK],
    );
    while off < prompt_ids.len() {
        let take = (prompt_ids.len() - off).min(MAX_VERIFY_M);
        let is_last = off + take == prompt_ids.len();
        run_batch_verify_core(
            model,
            vws,
            &prompt_ids[off..off + take],
            pos_start + off,
            is_last,
            capture_aux,
            false,
            is_last.then_some(&mut topk_vals[..take * GPU_VERIFY_TOPK]),
            is_last.then_some(&mut topk_ids[..take * GPU_VERIFY_TOPK]),
            None,
        )?;
        on_chunk(model, vws, off, take)?;
        if is_last {
            first_tok = topk_ids[(take - 1) * GPU_VERIFY_TOPK];
        }
        off += take;
    }
    apply_prompt_hot_fill(model, false, pos_start + prompt_ids.len())?;
    Ok(first_tok)
}

/// Prefills `prompt_ids` in `M <= 8` chunks while capturing 5-layer aux hidden states into `dflash2`.
/// For prompts `> 128` tokens, fast-prefills the prefix via `prefill_tokens` and captures aux over the final 64 tokens.
pub fn prefill_prompt_with_aux(
    model: &mut LoadedModel,
    vws: &mut VerifyWorkspace,
    dflash2: &mut DFlash2Runner,
    prompt_ids: &[i32],
    pos_start: usize,
) -> Result<i32, EngineError> {
    if prompt_ids.is_empty() {
        return Err(EngineError::Runtime(
            "prefill_prompt_with_aux requires non-empty prompt".into(),
        ));
    }
    let aux_ids = dflash2.aux_layer_ids();
    vws.ensure_allocated(model, &aux_ids)?;
    prefill_prompt_chunked(
        model,
        vws,
        prompt_ids,
        pos_start,
        true,
        |model, vws, off, take| {
            let aux_addr = vws.d_aux_hidden_addr();
            let list = model.runtime.compute()?;
            dflash2.append_context_aux(&model.catalog, list, aux_addr, take, pos_start + off)?;
            list.synchronize()?;
            Ok(())
        },
    )
}

/// Prefills `prompt_ids` while feeding shifted `(tok[i+1], target_hc_hidden[i])` pairs into
/// [`Qwen4MtpRunner`]'s 1-layer QSA KV cache and saving `target_hc_hidden[last]` for the first draft.
pub fn prefill_prompt_with_mtp(
    model: &mut LoadedModel,
    vws: &mut VerifyWorkspace,
    mtp: &mut Qwen4MtpRunner,
    prompt_ids: &[i32],
    pos_start: usize,
) -> Result<i32, EngineError> {
    if prompt_ids.is_empty() {
        return Err(EngineError::Runtime(
            "prefill_prompt_with_mtp requires non-empty prompt".into(),
        ));
    }
    vws.ensure_allocated(model, &[])?;
    if prompt_ids.len() > 128 {
        mtp.reset_context(pos_start + prompt_ids.len() - 64);
    } else if pos_start == 0 || mtp.remaining_ctx() < prompt_ids.len() {
        mtp.reset_context(pos_start);
    }
    prefill_prompt_chunked(
        model,
        vws,
        prompt_ids,
        pos_start,
        false,
        |model, _, off, take| {
            if mtp.has_pending_hc() {
                mtp.feed_pending_hc(model, prompt_ids[off])?;
            }
            if take > 1 {
                let hc_addr = model.ws.x_hc.addr;
                mtp.prefill_context(model, &prompt_ids[off + 1..off + take], hc_addr)?;
            }
            mtp.save_last_target_hc(model, take - 1)?;
            model.runtime.compute()?.synchronize()?;
            Ok(())
        },
    )
}

/// Runs batched `M=1..8` Target verification with state snapshot, aux capture, and GPU Top-64 logits.
pub fn verify_batch_topk64(
    model: &mut LoadedModel,
    vws: &mut VerifyWorkspace,
    toks: &[i32],
    pos_start: usize,
    out_topk_vals: &mut [f32],
    out_topk_ids: &mut [i32],
) -> Result<(), EngineError> {
    let m = toks.len();
    if !(1..=MAX_VERIFY_M).contains(&m) {
        return Err(EngineError::Runtime(format!(
            "verify_batch_topk64 requires 1<=m<=8 (got {m})"
        )));
    }
    if out_topk_vals.len() < m * GPU_VERIFY_TOPK || out_topk_ids.len() < m * GPU_VERIFY_TOPK {
        return Err(EngineError::Runtime(
            "verify_batch_topk64 output slice too small".into(),
        ));
    }
    vws.snapshot(model, toks, pos_start)?;
    run_batch_verify_core(
        model,
        vws,
        toks,
        pos_start,
        true,
        true,
        true,
        Some(&mut out_topk_vals[..m * GPU_VERIFY_TOPK]),
        Some(&mut out_topk_ids[..m * GPU_VERIFY_TOPK]),
        None,
    )
}

/// Runs batched `M=1..8` greedy Target verification using 32-WG 2-stage GPU argmax.
pub fn verify_batch_argmax(
    model: &mut LoadedModel,
    vws: &mut VerifyWorkspace,
    toks: &[i32],
    pos_start: usize,
    out_argmax_ids: &mut [i32],
) -> Result<(), EngineError> {
    let m = toks.len();
    if !(1..=MAX_VERIFY_M).contains(&m) {
        return Err(EngineError::Runtime(format!(
            "verify_batch_argmax requires 1<=m<=8 (got {m})"
        )));
    }
    if out_argmax_ids.len() < m {
        return Err(EngineError::Runtime(
            "verify_batch_argmax output slice too small".into(),
        ));
    }
    vws.snapshot(model, toks, pos_start)?;
    run_batch_verify_core(
        model,
        vws,
        toks,
        pos_start,
        true,
        false,
        true,
        None,
        None,
        Some(&mut out_argmax_ids[..m]),
    )
}

/// Commits the first `n_valid` (`0 <= n_valid <= last_verify_m`) tokens, rolling back rejected state.
pub fn commit_verify(
    model: &mut LoadedModel,
    vws: &mut VerifyWorkspace,
    n_valid: usize,
) -> Result<(), EngineError> {
    vws.commit_verify(model, n_valid)
}

#[expect(
    clippy::too_many_arguments,
    reason = "internal verify core coordinates optional aux capture, replay, and topk/argmax outputs"
)]
fn run_batch_verify_core(
    model: &mut LoadedModel,
    vws: &mut VerifyWorkspace,
    toks: &[i32],
    pos_start: usize,
    compute_logits: bool,
    capture_aux: bool,
    record_replay: bool,
    out_topk_vals: Option<&mut [f32]>,
    out_topk_ids: Option<&mut [i32]>,
    out_argmax_ids: Option<&mut [i32]>,
) -> Result<(), EngineError> {
    let (m, m_i32) = (toks.len(), toks.len() as i32);
    let vmax = model.config.vocab_size.saturating_sub(1) as i32;
    let mut clamped_buf = [0i32; MAX_VERIFY_M];
    let clamped = &mut clamped_buf[..m];
    for (dst, &tok) in clamped.iter_mut().zip(toks.iter()) {
        *dst = tok.clamp(0, vmax);
    }
    let dense_prefix_m = vws.prepare_kv_backing(model, pos_start, m, record_replay)?;
    model.ensure_mrope_pos(pos_start + m)?;
    model
        .step_tracker
        .record_gpu_pass(&model.step_bytes, pos_start + m - 1);
    stage_token_embeddings(model, clamped, pos_start)?;
    run_verify_layers(
        model,
        vws,
        clamped,
        pos_start,
        capture_aux,
        record_replay,
        dense_prefix_m,
    )?;

    for &tok in clamped.iter() {
        model.tok_hist = [model.tok_hist[1], tok];
    }
    let final_aux_slot = if capture_aux {
        vws.aux_slot_for_final_mixer()
    } else {
        None
    };
    if !compute_logits && final_aux_slot.is_none() {
        model.runtime.compute()?.synchronize()?;
        return Ok(());
    }

    let t_lm = std::time::Instant::now();
    let final_dhc = model.final_dhc;
    run_hc_input_norm(
        model,
        &final_dhc,
        model.mean_hc_weights,
        None,
        model.final_norm,
        m,
        false,
        compute_logits,
    )?;
    if let Some(slot) = final_aux_slot {
        let mixed_addr = if final_dhc.active {
            model.ws.norm.addr
        } else {
            model.ws.x_in.addr
        };
        vws.capture_aux_from_mixed_input(model, slot, mixed_addr, m_i32)?;
    }
    if !compute_logits {
        model.runtime.compute()?.synchronize()?;
        return Ok(());
    }

    if let Some(argmax_dst) = out_argmax_ids {
        return vws.compute_lm_head_argmax(model, m, record_replay, t_lm, argmax_dst);
    }
    vws.compute_lm_head_topk64(model, m, record_replay, t_lm, out_topk_vals, out_topk_ids)
}

/// Executes local `0..model.layers.len()` layers for a verification batch (`m <= 8`) staged in `ws.x_hc`.
pub(crate) fn run_verify_layers(
    model: &mut LoadedModel,
    vws: &mut VerifyWorkspace,
    clamped: &[i32],
    pos_start: usize,
    capture_aux: bool,
    record_replay: bool,
    dense_prefix_m: usize,
) -> Result<(), EngineError> {
    let (m, m_i32) = (clamped.len(), clamped.len() as i32);
    if model.ple.is_real() {
        begin_ple_prefetch_slot(model, 0, clamped, pos_start)?;
    }

    let layers = std::sync::Arc::clone(&model.layers);
    let (ple_layer, n_layers) = (model.config.ple_layer as usize, layers.len());
    let ple_overlap = ple_layer >= 1
        && ple_layer < n_layers
        && model.ple.is_real()
        && layers[ple_layer].attn_dhc.active;
    for (l, dl) in layers.iter().enumerate() {
        if model.ple.is_real() && dl.attn_dhc.active && l == ple_layer {
            if ple_overlap {
                launch_ple_gpu_slot(model, 0, m, pos_start)?;
            } else {
                run_ple_step(model, clamped, pos_start)?;
            }
        }
        run_hc_input_norm(
            model,
            &dl.attn_dhc,
            dl.attn_hc_pre,
            Some(dl.attn_hc_res),
            dl.attn_norm,
            m,
            true,
            true,
        )?;
        // Capture previous layer's HC-4 logical output right after this layer's `hc_input_mix`.
        if capture_aux {
            if let Some(slot) = vws.aux_slot_for_layer_input(l) {
                let mixed_addr = if dl.attn_dhc.active {
                    model.ws.norm.addr
                } else {
                    model.ws.x_in.addr
                };
                vws.capture_aux_from_mixed_input(model, slot, mixed_addr, m_i32)?;
            }
        }
        let out_is_w4 = if dl.is_gdn {
            dl.gdn_out.quant == WeightQuant::W4A16G128
        } else {
            dl.o_proj.quant == WeightQuant::W4A16G128
        };
        let fused_attn_hc =
            model.config.hc_count == 4 && supports_fused_verify_m1_4(m) && out_is_w4;
        run_pre_moe_attn_or_gdn(
            model,
            vws,
            l,
            dl,
            m,
            pos_start,
            record_replay,
            dense_prefix_m,
            fused_attn_hc,
        )?;
        if !fused_attn_hc {
            inject_hc_block(
                model,
                dl.attn_dhc.active,
                model.ws.attn_proj,
                dl.attn_hc_post,
                m,
            )?;
        }
        run_hc_input_norm(
            model,
            &dl.mlp_dhc,
            dl.mlp_hc_pre,
            Some(dl.mlp_hc_res),
            dl.mlp_norm,
            m,
            true,
            true,
        )?;
        run_moe_verify_batch(model, vws, l, m, record_replay)?;
        if l == 0 && ple_overlap {
            stage_ple_host_slot(model, 0, clamped, pos_start)?;
        }
    }
    Ok(())
}

#[expect(
    clippy::too_many_arguments,
    reason = "dispatches GDN or QSA verify layer with replay and optional fused HC inject"
)]
fn run_pre_moe_attn_or_gdn(
    model: &mut LoadedModel,
    vws: &mut VerifyWorkspace,
    layer: usize,
    dl: &LayerDeviceWeights,
    m: usize,
    pos_start: usize,
    record_replay: bool,
    dense_prefix_m: usize,
    fuse_hc_inject: bool,
) -> Result<(), EngineError> {
    let (m_i32, hidden, eps) = (
        m as i32,
        model.config.hidden_size as i32,
        model.config.rms_norm_eps,
    );
    let gate_type = model.config.attn_gate_type;
    let gdn_gate_type = model.config.effective_gdn_gate_type();
    let a_post = if dl.attn_dhc.active {
        model.ws.hc_post.addr
    } else {
        dl.attn_hc_post.addr
    };
    let a_post_stride = if dl.attn_dhc.active { 4 } else { 0 };
    if dl.is_gdn {
        let gdn_mode = if record_replay {
            vws.gdn_verify_mode()
        } else {
            GdnVerifyMode::Standard
        };
        if gdn_mode != GdnVerifyMode::PingPongM2 {
            vws.wait_gdn_snapshot_for_layer(model, dl.gdn_idx)?;
        }
        let (gdn_qkv, gdn_v) = (
            model.config.gdn_qkv_dim() as i32,
            model.config.gdn_v_dim() as i32,
        );
        let (gdn_kh, gdn_vh, gl) = (
            model.config.gdn_num_k_heads as i32,
            model.config.gdn_num_v_heads as i32,
            dl.gdn_idx as usize,
        );
        let need_replay_bufs = record_replay && gdn_mode != GdnVerifyMode::PingPongM2;
        let (qkv_dst, a_dst, b_dst) = vws.gdn_replay_addrs(model, gl, need_replay_bufs)?;
        let pp_addrs = match gdn_mode {
            GdnVerifyMode::PingPongM2 | GdnVerifyMode::PingPongBatched => {
                Some(model.gdn_rec_pingpong_addrs(gl)?)
            }
            GdnVerifyMode::Standard => None,
        };
        let rec_state_addr = model.layer_gdn_rec_addr(layer, 0);
        let list = model.runtime.compute()?;
        let has_z = dl.gdn_z_w.addr != 0 && gdn_gate_type != AttnGateType::None;
        list.set_profile_tag(OP_TAG_GDN_QKV_Z);
        dispatch_gdn_qkv_z(
            &model.catalog,
            list,
            dl,
            model.ws.norm.addr,
            qkv_dst,
            gdn_qkv,
            model.ws.gdn_z.addr,
            gdn_v,
            has_z,
            m_i32,
            hidden,
        )?;
        list.set_profile_tag(OP_TAG_GDN_AB_CONV);
        if supports_fused_verify_m1_4(m) {
            xedeek_l0::GdnKernels::new(&model.catalog).gdn_ab_conv1d_silu_fused(
                list,
                model.ws.norm.addr,
                dl.gdn_a_w.addr,
                dl.gdn_b_w.addr,
                a_dst,
                b_dst,
                gdn_vh,
                hidden,
                qkv_dst,
                dl.gdn_conv_w.addr,
                None,
                dl.gdn_conv_state.addr,
                model.ws.gdn_qkv_conv.addr,
                m_i32,
                gdn_qkv,
                pos_start as i32,
                None,
                None,
                &[],
            )?;
        } else {
            gdn_ab_proj_f16(
                &model.catalog,
                list,
                model.ws.norm.addr,
                dl.gdn_a_w.addr,
                dl.gdn_b_w.addr,
                a_dst,
                b_dst,
                gdn_vh,
                hidden,
                m_i32,
            )?;
            xedeek_l0::GdnKernels::new(&model.catalog).gdn_conv1d_silu(
                list,
                qkv_dst,
                dl.gdn_conv_w.addr,
                None,
                dl.gdn_conv_state.addr,
                model.ws.gdn_qkv_conv.addr,
                m_i32,
                gdn_qkv,
                pos_start as i32,
                None,
                None,
                &[],
            )?;
        }
        let q_scale = 1.0f32 / (model.config.gdn_head_dim as f32).sqrt();
        list.set_profile_tag(OP_TAG_GDN_RECURRENT);
        match (gdn_mode, pp_addrs) {
            (GdnVerifyMode::PingPongM2, Some((s_cur, s_spec))) => {
                xedeek_l0::GdnKernels::new(&model.catalog).gdn_recurrent_m2_pingpong(
                    list,
                    model.ws.gdn_qkv_conv.addr,
                    has_z.then_some(model.ws.gdn_z.addr),
                    a_dst,
                    b_dst,
                    dl.gdn_a_log.addr,
                    dl.gdn_dt_bias.addr,
                    dl.gdn_norm_w.addr,
                    s_cur,
                    s_spec,
                    model.ws.gdn_out.addr,
                    gdn_kh,
                    gdn_vh,
                    eps,
                    q_scale,
                    gdn_gate_type,
                    None,
                    &[],
                )?;
            }
            (GdnVerifyMode::PingPongBatched, Some((s_cur, s_spec))) => {
                xedeek_l0::GdnKernels::new(&model.catalog).gdn_recurrent_batched_pingpong(
                    list,
                    model.ws.gdn_qkv_conv.addr,
                    has_z.then_some(model.ws.gdn_z.addr),
                    a_dst,
                    b_dst,
                    dl.gdn_a_log.addr,
                    dl.gdn_dt_bias.addr,
                    dl.gdn_norm_w.addr,
                    s_cur,
                    s_spec,
                    model.ws.gdn_out.addr,
                    m_i32,
                    gdn_kh,
                    gdn_vh,
                    eps,
                    q_scale,
                    gdn_gate_type,
                    None,
                    &[],
                )?;
            }
            _ if m > 1 => {
                gdn_chunked_prefill(
                    &model.catalog,
                    list,
                    model.ws.gdn_qkv_conv.addr,
                    has_z.then_some(model.ws.gdn_z.addr),
                    a_dst,
                    b_dst,
                    dl.gdn_a_log.addr,
                    dl.gdn_dt_bias.addr,
                    dl.gdn_norm_w.addr,
                    rec_state_addr,
                    model.ws.gdn_out.addr,
                    m_i32,
                    gdn_kh,
                    gdn_vh,
                    eps,
                    q_scale,
                    gdn_gate_type,
                )?;
            }
            _ => {
                xedeek_l0::GdnKernels::new(&model.catalog).gdn_recurrent_step(
                    list,
                    model.ws.gdn_qkv_conv.addr,
                    has_z.then_some(model.ws.gdn_z.addr),
                    a_dst,
                    b_dst,
                    dl.gdn_a_log.addr,
                    dl.gdn_dt_bias.addr,
                    dl.gdn_norm_w.addr,
                    rec_state_addr,
                    model.ws.gdn_out.addr,
                    m_i32,
                    gdn_kh,
                    gdn_vh,
                    eps,
                    q_scale,
                    gdn_gate_type,
                    None,
                    &[],
                )?;
            }
        }
        list.set_profile_tag(OP_TAG_GDN_OUT);
        return launch_linear_or_hc_inject(
            model,
            model.ws.gdn_out.addr,
            &dl.gdn_out,
            m_i32,
            fuse_hc_inject,
            a_post,
            a_post_stride,
        );
    }

    let sparse_budget = sparse_budget_for(model);
    let (has_gate, has_idx) = (
        dl.gate_w.addr != 0 && gate_type != AttnGateType::None,
        dl.idx_qk_w.addr != 0,
    );
    let (q_dim, qkv_dim) = (model.config.q_dim() as i32, model.config.qkv_dim() as i32);
    let idx_qk_dim =
        ((model.config.qsa_indexer_heads + 1) * model.config.qsa_indexer_head_dim) as i32;
    let qi = dl.qsa_idx as usize;
    let idx_qk_dst = vws.qsa_idx_qk_dst(model, qi, has_idx, record_replay)?;
    {
        let list = model.runtime.compute()?;
        list.set_profile_tag(OP_TAG_QSA_ALL);
        dispatch_qsa_qkv_gate_idx(
            &model.catalog,
            list,
            dl,
            model.ws.norm.addr,
            model.ws.qkv.addr,
            model.ws.attn_gate.addr,
            idx_qk_dst,
            has_gate,
            has_idx,
            m_i32,
            q_dim,
            (qkv_dim - q_dim) / 2,
            idx_qk_dim,
            hidden,
        )?;
    }
    let host_migrated = model.host_sparse_kv.as_ref().is_some_and(|h| h.migrated);
    if host_migrated {
        let m_dense = dense_prefix_m.min(m);
        if m_dense > 0 {
            model.kv_alloc.ensure_tokens(pos_start + m_dense)?;
            let pt = model.d_kv_page_table.device_addr();
            run_dense_qsa_kvwrite(
                model,
                dl,
                model.ws.qkv.addr,
                model.ws.q_rot.addr,
                idx_qk_dst,
                dl.qsa_k_idx_cache,
                pt,
                m_dense as i32,
                pos_start as i32,
                false,
                sparse_budget,
            )?;
            mirror_vram_kv_pages_to_host(model, qi, pos_start, m_dense)?;
            if has_idx
                && dl.qsa_k_idx_cache.addr != 0
                && model.max_ctx > sparse_budget
                && model.config.qsa_compress > 0
            {
                let list = model.runtime.compute()?;
                qsa_indexer_prep_qk(
                    &model.catalog,
                    list,
                    idx_qk_dst,
                    dl.idx_q_norm.opt_addr(),
                    dl.idx_k_norm.opt_addr(),
                    None,
                    dl.qsa_k_idx_cache.opt_addr(),
                    m_dense as i32,
                    pos_start as i32,
                    None,
                    model.config.qsa_compress as i32,
                    eps,
                )?;
            }
            dispatch_gqa_decode_256(
                model,
                qi,
                pt,
                m_dense as i32,
                pos_start as i32,
                has_gate,
                gate_type,
            )?;
        }
        if m_dense < m {
            run_host_sparse_qsa_rows(model, dl, idx_qk_dst, pos_start, m, m_dense)?;
        }
    } else if has_idx && dl.qsa_k_idx_cache.addr != 0 && pos_start >= sparse_budget {
        run_in_vram_sparse_qsa(model, dl, idx_qk_dst, pos_start, m, has_gate, gate_type)?;
    } else {
        let pt = model.d_kv_page_table.device_addr();
        run_dense_qsa_kvwrite(
            model,
            dl,
            model.ws.qkv.addr,
            model.ws.q_rot.addr,
            idx_qk_dst,
            dl.qsa_k_idx_cache,
            pt,
            m_i32,
            pos_start as i32,
            has_idx,
            sparse_budget,
        )?;
        dispatch_gqa_decode_256(model, qi, pt, m_i32, pos_start as i32, has_gate, gate_type)?;
    }
    launch_linear_or_hc_inject(
        model,
        model.ws.attn_out.addr,
        &dl.o_proj,
        m_i32,
        fuse_hc_inject,
        a_post,
        a_post_stride,
    )
}

fn dispatch_gqa_decode_256(
    model: &mut LoadedModel,
    qi: usize,
    page_tbl: u64,
    m: i32,
    pos_start: i32,
    has_gate: bool,
    gate_type: AttnGateType,
) -> Result<(), EngineError> {
    let kv = &model.kv_layers[qi];
    let (kp, ks, vp, vs) = (
        kv.k_pages.device_addr(),
        kv.k_scales.device_addr(),
        kv.v_pages.device_addr(),
        kv.v_scales.device_addr(),
    );
    let (n_heads, n_kv) = (
        model.config.num_attention_heads as i32,
        model.config.num_key_value_heads as i32,
    );
    let list = model.runtime.compute()?;
    xedeek_l0::AttnKernels::new(&model.catalog).gqa_decode_256(
        list,
        model.ws.q_rot.addr,
        has_gate.then_some(model.ws.attn_gate.addr),
        kp,
        ks,
        vp,
        vs,
        page_tbl,
        model.ws.attn_out.addr,
        m,
        pos_start,
        None,
        n_heads,
        n_kv,
        gate_type,
        None,
        &[],
    )?;
    Ok(())
}

fn run_moe_verify_batch(
    model: &mut LoadedModel,
    vws: &mut VerifyWorkspace,
    layer: usize,
    m: usize,
    record_replay: bool,
) -> Result<(), EngineError> {
    let lcap = model.layer_hot_caps[layer] as usize;
    match MoeLayerMode::for_layer(lcap, model.config.num_experts as usize) {
        MoeLayerMode::ResidentGpu => run_moe_verify_resident(model, vws, layer, m, record_replay),
        MoeLayerMode::HybridOffload => run_moe_verify_hybrid(model, vws, layer, m, record_replay),
    }
}

fn run_moe_verify_resident(
    model: &mut LoadedModel,
    vws: &mut VerifyWorkspace,
    layer: usize,
    m: usize,
    record_replay: bool,
) -> Result<(), EngineError> {
    let num_e = model.config.num_experts as usize;
    let top_k = model.config.num_experts_per_tok as usize;
    let fuse_hc_inject = model.dn_quant == ExpertQuant::W4A16G128 && model.config.hc_count == 4;
    vws.launch_moe_resident(model, layer, m, fuse_hc_inject)?;
    model.step_tracker.record_moe_step(
        record_replay,
        record_replay,
        (m * top_k).min(num_e) as u64,
        0,
        0,
        model.step_bytes.expert_bytes,
    );
    if fuse_hc_inject {
        return Ok(());
    }
    inject_moe_residual(model, layer, m, true, false)
}

fn run_moe_verify_hybrid(
    model: &mut LoadedModel,
    vws: &mut VerifyWorkspace,
    layer: usize,
    m: usize,
    record_replay: bool,
) -> Result<(), EngineError> {
    let lcap = model.layer_hot_caps[layer];
    let has_shared = model.layers[layer].shared_gu_w.addr != 0;
    let fuse_hc_inject =
        lcap > 0 && model.dn_quant == ExpertQuant::W4A16G128 && model.config.hc_count == 4;

    vws.launch_moe_hybrid(model, layer, m, fuse_hc_inject)?;
    let (mut cold_eids, mut cold_cnts) = ([0usize; MAX_COLD_GROUPS], [0usize; MAX_COLD_GROUPS]);
    let (n_cold, hot_unique, cold_visits) = vws.wait_and_collect_moe_routes(
        model,
        layer,
        m,
        record_replay,
        &mut cold_eids,
        &mut cold_cnts,
    )?;

    let has_cold = n_cold > 0;
    model.step_tracker.record_moe_step(
        record_replay,
        record_replay,
        hot_unique,
        n_cold as u64,
        cold_visits,
        model.step_bytes.expert_bytes,
    );
    let gpu_wrote_moe_out = lcap > 0;
    eval_and_upload_cold_moe_batch(
        model,
        layer,
        m,
        &cold_eids[..n_cold],
        &cold_cnts[..n_cold],
        record_replay,
        gpu_wrote_moe_out,
        has_shared,
    )?;

    if fuse_hc_inject {
        if has_cold {
            let (mlp_dhc_active, mlp_hc_post) = (
                model.layers[layer].mlp_dhc.active,
                model.layers[layer].mlp_hc_post,
            );
            inject_hc_block(model, mlp_dhc_active, model.ws.y_cpu, mlp_hc_post, m)?;
        }
        return Ok(());
    }
    inject_moe_residual(model, layer, m, gpu_wrote_moe_out, has_cold)
}
