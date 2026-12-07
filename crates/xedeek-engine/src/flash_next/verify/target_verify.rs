//! `M=2..8` speculative target verification (`verify_batch_topk64`),
//! 1-launch GDN + QSA/PLE/KV rollback (`commit_verify`), and chunked prompt aux capture.

use xedeek_l0::AttnGateType;

#[path = "verify_bcs_assist.rs"]
mod verify_bcs_assist;

use super::mtp_runner::Qwen4MtpRunner;
use super::verify_ws::{VerifyWorkspace, GPU_VERIFY_TOPK};
use crate::causal_target::ExpertQuant;
use crate::dflash2::runner::DFlash2Runner;
use crate::flash_next::kernels::{
    dispatch_gdn_qkv_z, dispatch_qsa_qkv_gate_idx, gdn_ab_proj_f16, gdn_chunked_prefill,
    hc_block_inject, hc_dual_block_inject_with_residual, hc_input_mix, qsa_indexer_prep_qk,
};
use crate::flash_next::loader::experts::apply_prompt_hot_fill;
use crate::flash_next::model_config_types::{
    OP_TAG_GDN_AB_CONV, OP_TAG_GDN_OUT, OP_TAG_GDN_QKV_Z, OP_TAG_GDN_RECURRENT, OP_TAG_HC_INJECT,
    OP_TAG_QSA_ALL,
};
use crate::flash_next::model_types::{DevSlice, DynamicHcDeviceWeights, LoadedModel, MoeLayerMode};
use crate::flash_next::prep::budget::MAX_VERIFY_M;
use crate::flash_next::runtime_ops::{run_dynamic_hc_input, stage_token_embeddings};
use crate::flash_next::runtime_ple_lm::{
    begin_ple_prefetch_slot, launch_ple_gpu_slot, run_ple_step, stage_ple_host_slot,
};
use crate::flash_next::sparse_qsa::{
    mirror_vram_kv_pages_to_host, run_host_sparse_qsa_rows, run_in_vram_sparse_qsa,
    sparse_budget_for,
};
use crate::lm_head::WeightQuant;
use crate::EngineError;

/// Prefills `prompt_ids` in `M <= 8` chunks while capturing 5-layer aux hidden states into `dflash2`.
/// For prompts `> 128` tokens, fast-prefills the prefix via Wave 3C-1 `prefill_tokens` and captures aux over the final 64 tokens.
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
            true,
            false,
            is_last.then_some(&mut topk_vals[..take * GPU_VERIFY_TOPK]),
            is_last.then_some(&mut topk_ids[..take * GPU_VERIFY_TOPK]),
            None,
        )?;
        let aux_addr = vws.d_aux_hidden_addr();
        let list = model.runtime.compute()?;
        dflash2.append_context_aux(&model.catalog, list, aux_addr, take, pos_start + off)?;
        list.synchronize()?;
        if is_last {
            first_tok = topk_ids[(take - 1) * GPU_VERIFY_TOPK];
        }
        off += take;
    }
    apply_prompt_hot_fill(model, false, pos_start + prompt_ids.len())?;
    Ok(first_tok)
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
        mtp.reset_context(pos_start + prefix_len);
        off = prefix_len;
    } else if pos_start == 0 || mtp.remaining_ctx() < prompt_ids.len() {
        mtp.reset_context(pos_start);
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
            false,
            false,
            is_last.then_some(&mut topk_vals[..take * GPU_VERIFY_TOPK]),
            is_last.then_some(&mut topk_ids[..take * GPU_VERIFY_TOPK]),
            None,
        )?;
        if mtp.has_pending_hc() {
            mtp.feed_pending_hc(model, prompt_ids[off])?;
        }
        if take > 1 {
            let hc_addr = model.ws.x_hc.addr;
            mtp.prefill_context(model, &prompt_ids[off + 1..off + take], hc_addr)?;
        }
        mtp.save_last_target_hc(model, take - 1)?;
        model.runtime.compute()?.synchronize()?;
        if is_last {
            first_tok = topk_ids[(take - 1) * GPU_VERIFY_TOPK];
        }
        off += take;
    }
    apply_prompt_hot_fill(model, false, pos_start + prompt_ids.len())?;
    Ok(first_tok)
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

fn hc_input_and_norm(
    model: &mut LoadedModel,
    dhc: &DynamicHcDeviceWeights,
    hc_pre: DevSlice,
    hc_res: DevSlice,
    norm_w: DevSlice,
    clamped: &[i32],
    pos_start: usize,
    run_synth_ple: bool,
) -> Result<(), EngineError> {
    let (m, hidden, eps) = (
        clamped.len(),
        model.config.hidden_size as i32,
        model.config.rms_norm_eps,
    );
    if dhc.active {
        return run_dynamic_hc_input(
            model,
            dhc,
            model.ws.x_hc,
            model.ws.norm,
            Some(model.ws.hc_post.addr),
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
        hc_input_mix(
            &model.catalog,
            list,
            xhc_t,
            hc_pre.addr,
            xin_t,
            hidden,
            1,
            Some(hc_res.addr),
            Some(xhc_t),
        )?;
    }
    let _ = (pos_start, run_synth_ple);
    let list = model.runtime.compute()?;
    xedeek_l0::MiscKernels::new(&model.catalog).rmsnorm(
        list,
        model.ws.x_in.addr,
        norm_w.addr,
        model.ws.norm.addr,
        m as i32,
        hidden,
        eps,
        None,
        &[],
    )?;
    Ok(())
}

fn hc_inject_simple(
    model: &mut LoadedModel,
    dhc_active: bool,
    block_out: DevSlice,
    hc_post_static: DevSlice,
    m: usize,
) -> Result<(), EngineError> {
    let hidden = model.config.hidden_size as i32;
    let list = model.runtime.compute()?;
    list.set_profile_tag(OP_TAG_HC_INJECT);
    if dhc_active {
        hc_block_inject(
            &model.catalog,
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
        hc_block_inject(
            &model.catalog,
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
    let (hidden, eps) = (model.config.hidden_size as i32, model.config.rms_norm_eps);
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
    if model.final_dhc.active {
        let dhc = model.final_dhc;
        run_dynamic_hc_input(model, &dhc, model.ws.x_hc, model.ws.norm, None, m_i32)?;
        if let Some(slot) = final_aux_slot {
            vws.capture_aux_from_mixed_input(model, slot, model.ws.norm.addr, m_i32)?;
        }
    } else {
        let list = model.runtime.compute()?;
        for ti in 0..m {
            let xhc_t = model
                .ws
                .x_hc
                .offset_bytes(ti * 4 * (hidden as usize) * 2)
                .addr;
            let xin_t = model.ws.x_in.offset_bytes(ti * (hidden as usize) * 2).addr;
            hc_input_mix(
                &model.catalog,
                list,
                xhc_t,
                model.mean_hc_weights.addr,
                xin_t,
                hidden,
                1,
                None,
                None,
            )?;
        }
        if let Some(slot) = final_aux_slot {
            vws.capture_aux_from_mixed_input(model, slot, model.ws.x_in.addr, m_i32)?;
        }
        if compute_logits {
            let list = model.runtime.compute()?;
            xedeek_l0::MiscKernels::new(&model.catalog).rmsnorm(
                list,
                model.ws.x_in.addr,
                model.final_norm.addr,
                model.ws.norm.addr,
                m_i32,
                hidden,
                eps,
                None,
                &[],
            )?;
        }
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
    for l in 0..n_layers {
        let dl = &layers[l];
        let is_ple = l == ple_layer;
        if model.ple.is_real() && dl.attn_dhc.active && is_ple {
            if ple_overlap {
                launch_ple_gpu_slot(model, 0, m, pos_start)?;
            } else {
                run_ple_step(model, clamped, pos_start)?;
            }
        }
        hc_input_and_norm(
            model,
            &dl.attn_dhc,
            dl.attn_hc_pre,
            dl.attn_hc_res,
            dl.attn_norm,
            clamped,
            pos_start,
            is_ple,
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
        let fused_attn_hc = model.config.hc_count == 4
            && super::verify_ws::supports_fused_verify_m1_4(m)
            && out_is_w4;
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
            hc_inject_simple(
                model,
                dl.attn_dhc.active,
                model.ws.attn_proj,
                dl.attn_hc_post,
                m,
            )?;
        }
        hc_input_and_norm(
            model,
            &dl.mlp_dhc,
            dl.mlp_hc_pre,
            dl.mlp_hc_res,
            dl.mlp_norm,
            clamped,
            pos_start,
            false,
        )?;
        run_moe_verify_batch(model, vws, l, m, record_replay)?;
        if l == 0 && ple_overlap {
            stage_ple_host_slot(model, 0, clamped, pos_start)?;
        }
    }
    Ok(())
}

fn run_pre_moe_attn_or_gdn(
    model: &mut LoadedModel,
    vws: &mut VerifyWorkspace,
    layer: usize,
    dl: &crate::flash_next::model_types::LayerDeviceWeights,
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
            super::verify_ws::GdnVerifyMode::Standard
        };
        if gdn_mode != super::verify_ws::GdnVerifyMode::PingPongM2 {
            vws.wait_gdn_snapshot_for_layer(model, dl.gdn_idx)?;
        }
        let (gdn_qkv, gdn_v) = (
            model.config.gdn_qkv_dim() as usize,
            model.config.gdn_v_dim() as i32,
        );
        let (gdn_kh, gdn_vh, gl) = (
            model.config.gdn_num_k_heads as i32,
            model.config.gdn_num_v_heads as usize,
            dl.gdn_idx as usize,
        );
        let need_replay_bufs =
            record_replay && gdn_mode != super::verify_ws::GdnVerifyMode::PingPongM2;
        let (qkv_dst, a_dst, b_dst) = vws.gdn_replay_addrs(model, gl, need_replay_bufs)?;
        let pp_addrs = match gdn_mode {
            super::verify_ws::GdnVerifyMode::PingPongM2
            | super::verify_ws::GdnVerifyMode::PingPongBatched => {
                Some(model.gdn_rec_pingpong_addrs(gl)?)
            }
            super::verify_ws::GdnVerifyMode::Standard => None,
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
            gdn_qkv as i32,
            model.ws.gdn_z.addr,
            gdn_v,
            has_z,
            m_i32,
            hidden,
        )?;
        list.set_profile_tag(OP_TAG_GDN_AB_CONV);
        if super::verify_ws::supports_fused_verify_m1_4(m) {
            xedeek_l0::GdnKernels::new(&model.catalog).gdn_ab_conv1d_silu_fused(
                list,
                model.ws.norm.addr,
                dl.gdn_a_w.addr,
                dl.gdn_b_w.addr,
                a_dst,
                b_dst,
                gdn_vh as i32,
                hidden,
                qkv_dst,
                dl.gdn_conv_w.addr,
                None,
                dl.gdn_conv_state.addr,
                model.ws.gdn_qkv_conv.addr,
                m_i32,
                gdn_qkv as i32,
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
                gdn_vh as i32,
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
                gdn_qkv as i32,
                pos_start as i32,
                None,
                None,
                &[],
            )?;
        }
        let q_scale = 1.0f32 / (model.config.gdn_head_dim as f32).sqrt();
        list.set_profile_tag(OP_TAG_GDN_RECURRENT);
        match (gdn_mode, pp_addrs) {
            (super::verify_ws::GdnVerifyMode::PingPongM2, Some((s_cur, s_spec))) => {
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
                    gdn_vh as i32,
                    eps,
                    q_scale,
                    gdn_gate_type,
                    None,
                    &[],
                )?;
            }
            (super::verify_ws::GdnVerifyMode::PingPongBatched, Some((s_cur, s_spec))) => {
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
                    gdn_vh as i32,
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
                    gdn_vh as i32,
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
                    gdn_vh as i32,
                    eps,
                    q_scale,
                    gdn_gate_type,
                    None,
                    &[],
                )?;
            }
        }
        list.set_profile_tag(OP_TAG_GDN_OUT);
        if fuse_hc_inject {
            xedeek_l0::W4a16Kernels::new(&model.catalog).w4a16_linear_hc_inject(
                list,
                model.ws.gdn_out.addr,
                dl.gdn_out.w.addr,
                dl.gdn_out.s.addr,
                model.ws.x_hc.addr,
                a_post,
                a_post_stride,
                m_i32,
                hidden,
                gdn_v,
                None,
                &[],
            )?;
        } else {
            dl.gdn_out.linear_f16(
                &model.catalog,
                list,
                model.ws.gdn_out.addr,
                model.ws.attn_proj.addr,
                m_i32,
            )?;
        }
        return Ok(());
    }

    let sparse_budget = sparse_budget_for(model);
    let (has_gate, has_idx) = (
        dl.gate_w.addr != 0 && gate_type != AttnGateType::None,
        dl.idx_qk_w.addr != 0,
    );
    let (q_dim, qkv_dim) = (model.config.q_dim() as i32, model.config.qkv_dim() as i32);
    let idx_qk_dim =
        ((model.config.qsa_indexer_heads + 1) * model.config.qsa_indexer_head_dim) as usize;
    let qi = dl.qsa_idx as usize;
    let idx_qk_dst = vws.qsa_idx_qk_dst(model, qi, has_idx, record_replay)?;
    let (rope_cos, rope_sin) = model.rope_addrs();
    let list = model.runtime.compute()?;
    list.set_profile_tag(OP_TAG_QSA_ALL);
    let kv_dim = (qkv_dim - q_dim) / 2;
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
        kv_dim,
        idx_qk_dim as i32,
        hidden,
    )?;
    let (n_heads, n_kv) = (
        model.config.num_attention_heads as i32,
        model.config.num_key_value_heads as i32,
    );
    let host_migrated = model.host_sparse_kv.as_ref().is_some_and(|h| h.migrated);
    if host_migrated {
        let m_dense = dense_prefix_m.min(m);
        if m_dense > 0 {
            model.kv_alloc.ensure_tokens(pos_start + m_dense)?;
            let kv = &model.kv_layers[qi];
            let (kp, ks, vp, vs, pt) = (
                kv.k_pages.device_addr(),
                kv.k_scales.device_addr(),
                kv.v_pages.device_addr(),
                kv.v_scales.device_addr(),
                model.d_kv_page_table.device_addr(),
            );
            xedeek_l0::AttnKernels::new(&model.catalog).qknorm_prope_kvwrite(
                list,
                model.ws.qkv.addr,
                dl.q_norm.opt_addr(),
                dl.k_norm.opt_addr(),
                rope_cos,
                rope_sin,
                model.ws.q_rot.addr,
                kp,
                ks,
                vp,
                vs,
                pt,
                m_dense as i32,
                pos_start as i32,
                None,
                n_heads,
                n_kv,
                eps,
                None,
                &[],
            )?;
            mirror_vram_kv_pages_to_host(model, qi, pos_start, m_dense)?;
            let list = model.runtime.compute()?;
            if has_idx
                && dl.qsa_k_idx_cache.addr != 0
                && model.max_ctx > sparse_budget
                && model.config.qsa_compress > 0
            {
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
            xedeek_l0::AttnKernels::new(&model.catalog).gqa_decode_256(
                list,
                model.ws.q_rot.addr,
                has_gate.then_some(model.ws.attn_gate.addr),
                kp,
                ks,
                vp,
                vs,
                pt,
                model.ws.attn_out.addr,
                m_dense as i32,
                pos_start as i32,
                None,
                n_heads,
                n_kv,
                gate_type,
                None,
                &[],
            )?;
        }
        if m_dense < m {
            run_host_sparse_qsa_rows(model, dl, idx_qk_dst, pos_start, m, m_dense)?;
        }
    } else if has_idx && dl.qsa_k_idx_cache.addr != 0 && pos_start >= sparse_budget {
        run_in_vram_sparse_qsa(model, dl, idx_qk_dst, pos_start, m, has_gate, gate_type)?;
    } else {
        let kv = &model.kv_layers[qi];
        let (kp, ks, vp, vs, pt) = (
            kv.k_pages.device_addr(),
            kv.k_scales.device_addr(),
            kv.v_pages.device_addr(),
            kv.v_scales.device_addr(),
            model.d_kv_page_table.device_addr(),
        );
        let need_idx_cache = has_idx
            && dl.qsa_k_idx_cache.addr != 0
            && model.max_ctx > sparse_budget
            && model.config.qsa_compress > 0;
        if need_idx_cache {
            xedeek_l0::AttnKernels::new(&model.catalog).qknorm_prope_kvwrite_with_idx(
                list,
                model.ws.qkv.addr,
                dl.q_norm.opt_addr(),
                dl.k_norm.opt_addr(),
                rope_cos,
                rope_sin,
                model.ws.q_rot.addr,
                kp,
                ks,
                vp,
                vs,
                pt,
                idx_qk_dst,
                dl.idx_q_norm.opt_addr(),
                dl.idx_k_norm.opt_addr(),
                None,
                dl.qsa_k_idx_cache.opt_addr(),
                model.config.qsa_compress as i32,
                m_i32,
                pos_start as i32,
                None,
                n_heads,
                n_kv,
                eps,
                None,
                &[],
            )?;
        } else {
            xedeek_l0::AttnKernels::new(&model.catalog).qknorm_prope_kvwrite(
                list,
                model.ws.qkv.addr,
                dl.q_norm.opt_addr(),
                dl.k_norm.opt_addr(),
                rope_cos,
                rope_sin,
                model.ws.q_rot.addr,
                kp,
                ks,
                vp,
                vs,
                pt,
                m_i32,
                pos_start as i32,
                None,
                n_heads,
                n_kv,
                eps,
                None,
                &[],
            )?;
        }
        xedeek_l0::AttnKernels::new(&model.catalog).gqa_decode_256(
            list,
            model.ws.q_rot.addr,
            has_gate.then_some(model.ws.attn_gate.addr),
            kp,
            ks,
            vp,
            vs,
            pt,
            model.ws.attn_out.addr,
            m_i32,
            pos_start as i32,
            None,
            n_heads,
            n_kv,
            gate_type,
            None,
            &[],
        )?;
    }
    let list = model.runtime.compute()?;
    if fuse_hc_inject {
        xedeek_l0::W4a16Kernels::new(&model.catalog).w4a16_linear_hc_inject(
            list,
            model.ws.attn_out.addr,
            dl.o_proj.w.addr,
            dl.o_proj.s.addr,
            model.ws.x_hc.addr,
            a_post,
            a_post_stride,
            m_i32,
            hidden,
            q_dim,
            None,
            &[],
        )?;
    } else {
        dl.o_proj.linear_f16(
            &model.catalog,
            list,
            model.ws.attn_out.addr,
            model.ws.attn_proj.addr,
            m_i32,
        )?;
    }
    Ok(())
}

fn inject_moe_verify_residual(
    model: &mut LoadedModel,
    layer: usize,
    m: usize,
    gpu_wrote_moe_out: bool,
    has_cold: bool,
) -> Result<(), EngineError> {
    let dl = &model.layers[layer];
    let hidden = model.config.hidden_size as usize;
    let (has_shared, has_sh_gate, mlp_dhc_active) = (
        dl.shared_gu_w.addr != 0,
        dl.shared_gate_w.addr != 0,
        dl.mlp_dhc.active,
    );
    let mlp_post = if mlp_dhc_active {
        model.ws.hc_post.addr
    } else {
        dl.mlp_hc_post.addr
    };

    let list = model.runtime.compute()?;
    list.set_profile_tag(OP_TAG_HC_INJECT);
    let y_add = (gpu_wrote_moe_out && has_cold).then_some(model.ws.y_cpu.addr);
    let moe_active = gpu_wrote_moe_out || has_cold;
    let sh_post = has_shared.then_some(if has_sh_gate {
        model.ws.shared_hc_post.addr
    } else {
        mlp_post
    });
    let count = if mlp_dhc_active { 1 } else { m };
    for ti in 0..count {
        let batch_n = if mlp_dhc_active { m as i32 } else { 1 };
        let xhc_t = model.ws.x_hc.offset_bytes(ti * 4 * hidden * 2).addr;
        let moe_t = model.ws.moe_out.offset_bytes(ti * hidden * 2).addr;
        let sh_t = has_shared.then_some(model.ws.shared_out.offset_bytes(ti * hidden * 2).addr);
        let sh_p = if mlp_dhc_active {
            sh_post
        } else {
            has_shared.then_some(if has_sh_gate {
                model.ws.shared_hc_post.offset_bytes(ti * 16).addr
            } else {
                mlp_post
            })
        };
        let y_t = y_add.map(|base| base + (ti * hidden * 2) as u64);
        if moe_active && (has_shared || y_t.is_some()) {
            hc_dual_block_inject_with_residual(
                &model.catalog,
                list,
                xhc_t,
                moe_t,
                mlp_post,
                sh_t,
                sh_p,
                xhc_t,
                hidden as i32,
                batch_n,
                y_t,
            )?;
        } else if moe_active {
            hc_block_inject(
                &model.catalog,
                list,
                xhc_t,
                moe_t,
                mlp_post,
                xhc_t,
                hidden as i32,
                batch_n,
                None,
            )?;
        } else if let (Some(so), Some(sp)) = (sh_t, sh_p) {
            hc_block_inject(
                &model.catalog,
                list,
                xhc_t,
                so,
                sp,
                xhc_t,
                hidden as i32,
                batch_n,
                None,
            )?;
        }
    }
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
    if model.dn_quant == ExpertQuant::W4A16G128 && model.config.hc_count == 4 {
        vws.launch_moe_resident_hc_inject(model, layer, m)?;
        model.step_tracker.record_moe_step(
            record_replay,
            record_replay,
            (m * top_k).min(num_e) as u64,
            0,
            0,
            model.step_bytes.expert_bytes,
        );
        return Ok(());
    }
    vws.launch_moe_resident(model, layer, m)?;
    model.step_tracker.record_moe_step(
        record_replay,
        record_replay,
        (m * top_k).min(num_e) as u64,
        0,
        0,
        model.step_bytes.expert_bytes,
    );
    inject_moe_verify_residual(model, layer, m, true, false)
}

fn run_moe_verify_hybrid(
    model: &mut LoadedModel,
    vws: &mut VerifyWorkspace,
    layer: usize,
    m: usize,
    record_replay: bool,
) -> Result<(), EngineError> {
    let hidden = model.config.hidden_size as usize;
    let lcap = model.layer_hot_caps[layer];
    let has_shared = model.layers[layer].shared_gu_w.addr != 0;
    let fuse_hc_inject =
        lcap > 0 && model.dn_quant == ExpertQuant::W4A16G128 && model.config.hc_count == 4;

    vws.launch_moe_hybrid(model, layer, m, fuse_hc_inject)?;
    const MAX_COLD_GROUPS: usize = verify_bcs_assist::MAX_COLD_GROUPS;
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
    if has_cold {
        let t_cold = std::time::Instant::now();
        verify_bcs_assist::run_cold_verify_assisted(
            model,
            layer,
            m,
            &cold_eids[..n_cold],
            &cold_cnts[..n_cold],
        )?;
        if record_replay {
            model.step_tracker.record_cpu_cold(t_cold.elapsed());
            if lcap > 0 {
                model
                    .step_tracker
                    .record_cpu_dominance(model.ev_hot_moe.is_complete()?);
            }
        }
        let list = model.runtime.compute()?;
        let dst = if gpu_wrote_moe_out {
            model.ws.y_cpu
        } else {
            model.ws.moe_out
        };
        dst.copy_h2d(
            &mut model.workspace_arena,
            list,
            &model.h_y_cpu,
            0,
            m * hidden * 2,
            None,
            &[],
        )?;
    } else if lcap == 0 && !has_shared {
        let slab = model
            .workspace_arena
            .slab_mut(model.ws.moe_out.alloc.slab_idx)?;
        model.runtime.compute()?.fill_zero_at(
            slab,
            model.ws.moe_out.alloc.offset + model.ws.moe_out.inner_off,
            m * hidden * 2,
            None,
            &[],
        )?;
    }

    if fuse_hc_inject {
        if has_cold {
            let (mlp_dhc_active, mlp_hc_post) = (
                model.layers[layer].mlp_dhc.active,
                model.layers[layer].mlp_hc_post,
            );
            hc_inject_simple(model, mlp_dhc_active, model.ws.y_cpu, mlp_hc_post, m)?;
        }
        return Ok(());
    }

    inject_moe_verify_residual(model, layer, m, gpu_wrote_moe_out, has_cold)
}

#[cfg(test)]
mod waterfall_tests {
    use super::*;
    use crate::flash_next::loader::load_flash_next_model;
    use crate::flash_next::model_types::FlashNextLoadOptions;
    use crate::flash_next::prefill::prefill_tokens;
    use crate::flash_next::runtime_ops::reset_states;
    use std::collections::BTreeMap;
    use std::path::PathBuf;
    use std::time::Instant;

    const REASONING_MATH_PROMPT: [i32; 73] = [
        248045, 8678, 198, 2523, 513, 264, 22825, 34780, 2781, 261, 13, 6712, 678, 2923, 13909,
        28253, 31626, 4613, 220, 248068, 1076, 248069, 9212, 11, 1179, 2873, 25835, 279, 1534,
        7308, 1238, 220, 248069, 13, 248046, 198, 248045, 846, 198, 44712, 318, 18, 22, 348, 220,
        17, 24, 8, 471, 220, 16, 16, 23, 13, 6712, 678, 944, 303, 220, 248068, 1076, 248069, 321,
        2468, 279, 1534, 7308, 13, 248046, 198, 248045, 74455, 198,
    ];

    #[test]
    #[ignore = "requires live Arc A770 GPU and Qwen4-35B-A3B model"]
    fn profile_verify_m2_waterfall() {
        let model_dir = std::env::var_os("XEDEEK_TEST_MODEL_DIR")
            .map_or_else(|| PathBuf::from("models"), PathBuf::from);
        let model_path = model_dir.join("qwen4-35b-a3b");
        let opts = FlashNextLoadOptions {
            kernels_dir: xedeek_l0::resolve_kernels_path(),
            max_ctx: 16384,
            vram_extra_reserve_bytes: 460 * 1024 * 1024,
            max_batch_size: 1,
            ..FlashNextLoadOptions::default()
        };
        let mut model = load_flash_next_model(&model_path, &opts).expect("load target");
        let mut vws = VerifyWorkspace::new();
        vws.ensure_allocated(&mut model, &[]).expect("alloc vws");

        reset_states(&mut model).expect("reset");
        let (tok0, _) =
            prefill_tokens(&mut model, &REASONING_MATH_PROMPT, 0, true, false).expect("prefill");
        let mut pos = REASONING_MATH_PROMPT.len();
        let mut topk_vals = [0.0f32; 2 * GPU_VERIFY_TOPK];
        let mut topk_ids = [0i32; 2 * GPU_VERIFY_TOPK];
        let mut cur = tok0;

        for _ in 0..4 {
            let batch = [cur, cur];
            verify_batch_topk64(
                &mut model,
                &mut vws,
                &batch,
                pos,
                &mut topk_vals,
                &mut topk_ids,
            )
            .expect("warmup verify");
            commit_verify(&mut model, &mut vws, 2).expect("warmup commit");
            cur = topk_ids[GPU_VERIFY_TOPK];
            pos += 2;
        }

        model
            .runtime
            .compute()
            .expect("compute")
            .enable_kernel_profiling(2048)
            .expect("enable prof");

        let mut run_profile = |label: &str, n_valid: usize| {
            let steps = 8usize;
            let mut by_kernel: BTreeMap<String, (usize, f64)> = BTreeMap::new();
            let mut total_verify_wall_ms = 0.0f64;
            let mut total_commit_wall_ms = 0.0f64;
            let mut total_gpu_span_ms = 0.0f64;
            let mut total_kernel_sum_ms = 0.0f64;
            let mut total_bubbles_ms = 0.0f64;
            let mut total_commit_gpu_ms = 0.0f64;
            let mut total_launches = 0usize;

            for _ in 0..steps {
                let batch = [cur, topk_ids[0]];
                let mut argmax_ids = [0i32; 2];
                model
                    .runtime
                    .compute()
                    .unwrap()
                    .clear_kernel_timestamps()
                    .unwrap();
                let t0 = Instant::now();
                verify_batch_argmax(&mut model, &mut vws, &batch, pos, &mut argmax_ids).unwrap();
                topk_ids[0] = argmax_ids[0];
                topk_ids[GPU_VERIFY_TOPK] = argmax_ids[1];
                total_verify_wall_ms += t0.elapsed().as_secs_f64() * 1000.0;
                if let Some(ts) = model
                    .runtime
                    .compute()
                    .unwrap()
                    .drain_kernel_timestamps()
                    .unwrap()
                {
                    total_gpu_span_ms += ts.gpu_span_ns * 1e-6;
                    total_kernel_sum_ms += ts.kernel_sum_ns * 1e-6;
                    total_bubbles_ms += ts.gpu_bubbles_ns * 1e-6;
                    total_launches += ts.records.len();
                    for rec in ts.records {
                        let e = by_kernel.entry(rec.kernel_name).or_insert((0, 0.0));
                        e.0 += 1;
                        e.1 += rec.duration_ns * 1e-6;
                    }
                }

                model
                    .runtime
                    .compute()
                    .unwrap()
                    .clear_kernel_timestamps()
                    .unwrap();
                let tc0 = Instant::now();
                commit_verify(&mut model, &mut vws, n_valid).unwrap();
                model.runtime.compute().unwrap().synchronize().unwrap();
                total_commit_wall_ms += tc0.elapsed().as_secs_f64() * 1000.0;
                if let Some(ts) = model
                    .runtime
                    .compute()
                    .unwrap()
                    .drain_kernel_timestamps()
                    .unwrap()
                {
                    total_commit_gpu_ms += ts.kernel_sum_ns * 1e-6;
                    for rec in ts.records {
                        let e = by_kernel
                            .entry(format!("[commit] {}", rec.kernel_name))
                            .or_insert((0, 0.0));
                        e.0 += 1;
                        e.1 += rec.duration_ns * 1e-6;
                    }
                }

                cur = topk_ids[(n_valid - 1) * GPU_VERIFY_TOPK];
                pos += n_valid;
            }

            let s = steps as f64;
            eprintln!(
                "\n=== M=2 Verify Waterfall ({label}, n_valid={n_valid}, avg of {steps} steps) ==="
            );
            eprintln!(
                "verify_wall={:.3}ms | commit_wall={:.3}ms (commit_gpu={:.3}ms) | total_wall={:.3}ms",
                total_verify_wall_ms / s,
                total_commit_wall_ms / s,
                total_commit_gpu_ms / s,
                (total_verify_wall_ms + total_commit_wall_ms) / s,
            );
            eprintln!(
                "verify_gpu_span={:.3}ms | verify_kernel_sum={:.3}ms | verify_bubbles={:.3}ms | host_sync={:.3}ms | launches={:.0}",
                total_gpu_span_ms / s,
                total_kernel_sum_ms / s,
                total_bubbles_ms / s,
                (total_verify_wall_ms - total_gpu_span_ms) / s,
                total_launches as f64 / s,
            );

            let mut rows: Vec<(String, usize, f64)> = by_kernel
                .into_iter()
                .map(|(k, (cnt, ms))| (k, cnt, ms))
                .collect();
            rows.sort_by(|a, b| b.2.partial_cmp(&a.2).unwrap());
            let denom = (total_verify_wall_ms + total_commit_wall_ms) / s;
            for (name, cnt, ms) in rows {
                let avg_ms = ms / s;
                let avg_cnt = cnt as f64 / s;
                if avg_ms >= 0.02 {
                    eprintln!(
                        "  {:6.3}ms ({:5.1}%) | {:5.1}x | {}",
                        avg_ms,
                        (avg_ms / denom) * 100.0,
                        avg_cnt,
                        name
                    );
                }
            }
        };

        run_profile("ACCEPT", 2);
        run_profile("REJECT", 1);
        model.runtime.compute().unwrap().disable_kernel_profiling();
    }
}
