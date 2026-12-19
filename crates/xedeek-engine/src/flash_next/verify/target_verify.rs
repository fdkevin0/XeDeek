//! `M=1..8` speculative target verification (`verify_batch_topk64`),
//! 1-launch GDN + QSA/PLE/KV rollback (`commit_verify`), and chunked prompt aux capture.

use super::mtp_runner::Qwen4MtpRunner;
use super::verify_ws::{
    supports_fused_verify_m1_4, GdnVerifyMode, VerifyWorkspace, GPU_VERIFY_TOPK, MAX_FUSED_VERIFY_M,
};
use crate::dflash2::runner::DFlash2Runner;
use crate::flash_next::decode::{
    attn_hc_fuse_params, dispatch_gqa_decode_256, launch_linear_or_hc_inject,
    run_dense_qsa_kvwrite, run_gdn_layer_contiguous, run_hc_input_norm, run_layer_attn_norm,
    run_layer_post_attn, run_ple_at_layer_slot, run_qsa_qkv_proj, GdnRecurrentMode,
};
use crate::flash_next::loader::experts::apply_prompt_hot_fill;
use crate::flash_next::model_types::{LayerDeviceWeights, LoadedModel};
use crate::flash_next::prep::budget::MAX_VERIFY_M;
use crate::flash_next::runtime_ops::stage_token_embeddings;
use crate::flash_next::runtime_ple_lm::{begin_ple_prefetch_slot, stage_ple_host_slot};
use crate::flash_next::sparse_qsa::{
    mirror_vram_kv_pages_to_host, run_host_sparse_qsa_rows, run_in_vram_sparse_qsa,
    sparse_budget_for,
};
use crate::EngineError;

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
    let (mut off, mut first_tok) = (0usize, 0i32);
    let prefix_len = prompt_ids.len() - crate::spec_driver::prefill_tail_len(prompt_ids.len());
    if prefix_len > 0 {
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
            false,
            if is_last {
                VerifyOutput::TopK(&mut topk_vals, &mut topk_ids)
            } else {
                VerifyOutput::AuxOnly
            },
        )?;
        let list = model.runtime.compute()?;
        dflash2.append_context_aux(
            &model.catalog,
            list,
            vws.d_aux_hidden_addr(),
            take,
            pos_start + off,
        )?;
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
pub(crate) fn prefill_prompt_with_mtp(
    model: &mut LoadedModel,
    mtp: &mut Qwen4MtpRunner,
    prompt_ids: &[i32],
    pos_start: usize,
    want_logits: bool,
) -> Result<(i32, Option<Vec<f32>>), EngineError> {
    let end = pos_start + prompt_ids.len();
    let start = end - crate::spec_driver::prefill_tail_len(prompt_ids.len());
    mtp.reset_context(start);
    // The draft context is bounded, but the target must keep its ordinary chunking and arithmetic.
    crate::flash_next::prefill::prefill_with_hc(
        model,
        prompt_ids,
        pos_start,
        true,
        want_logits,
        |model, pos, tokens| {
            let skip = start.saturating_sub(pos);
            if skip >= tokens.len() {
                return Ok(());
            }
            mtp.feed_pending_hc(model, tokens[skip])?;
            let row_bytes = 8 * model.config.hidden_size as usize;
            let hc = model.ws.x_hc.offset_bytes(skip * row_bytes);
            mtp.prefill_context(model, &tokens[skip + 1..], hc.addr)?;
            mtp.save_last_target_hc(model, tokens.len() - 1)?;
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
    run_batch_verify_core(
        model,
        vws,
        toks,
        pos_start,
        true,
        VerifyOutput::TopK(out_topk_vals, out_topk_ids),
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
    run_batch_verify_core(
        model,
        vws,
        toks,
        pos_start,
        true,
        VerifyOutput::Argmax(out_argmax_ids),
    )
}

/// Commits a verified prefix and rolls back the rejected suffix. M=2 GDN ping-pong
/// overwrites the initial state with the mandatory seed and requires at least one row.
pub fn commit_verify(
    model: &mut LoadedModel,
    vws: &mut VerifyWorkspace,
    n_valid: usize,
) -> Result<(), EngineError> {
    vws.commit_verify(model, n_valid)
}

enum VerifyOutput<'a> {
    AuxOnly,
    TopK(&'a mut [f32], &'a mut [i32]),
    Argmax(&'a mut [i32]),
}

fn run_batch_verify_core(
    model: &mut LoadedModel,
    vws: &mut VerifyWorkspace,
    toks: &[i32],
    pos_start: usize,
    record_replay: bool,
    mut output: VerifyOutput<'_>,
) -> Result<(), EngineError> {
    // Keep a single rollback boundary. Wider GEMMs round differently from decode.
    let width = if record_replay {
        vws.snapshot(model, toks, pos_start)?;
        MAX_FUSED_VERIFY_M
    } else {
        MAX_VERIFY_M
    };
    let vram_prefix = vws.prepare_kv_backing(model, pos_start, toks.len(), record_replay)?;
    model.ensure_mrope_pos(pos_start + toks.len())?;
    let mut clamped = [0; MAX_VERIFY_M];
    let vmax = model.config.vocab_size.saturating_sub(1) as i32;
    for (dst, &tok) in clamped.iter_mut().zip(toks) {
        *dst = tok.clamp(0, vmax);
    }
    let capture_aux = !matches!(output, VerifyOutput::Argmax(_));
    for (i, rows) in clamped[..toks.len()].chunks(width).enumerate() {
        let row = i * width;
        let pos = pos_start + row;
        let replay_row = record_replay.then_some(row);
        model
            .step_tracker
            .record_gpu_pass(&model.step_bytes, pos + rows.len() - 1);
        stage_token_embeddings(model, rows, pos)?;
        run_verify_layers(
            model,
            vws,
            rows,
            pos,
            capture_aux,
            replay_row,
            vram_prefix.saturating_sub(row),
        )?;
        model.advance_tok_hist_slot(0, rows);
        finish_verify_rows(model, vws, rows.len(), replay_row, &mut output)?;
    }
    Ok(())
}

fn finish_verify_rows(
    model: &mut LoadedModel,
    vws: &mut VerifyWorkspace,
    m: usize,
    replay_row: Option<usize>,
    output: &mut VerifyOutput<'_>,
) -> Result<(), EngineError> {
    let row = replay_row.unwrap_or(0);
    let compute_logits = !matches!(output, VerifyOutput::AuxOnly);
    let capture_aux = !matches!(output, VerifyOutput::Argmax(_));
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
        vws.capture_aux_from_mixed_input(model, slot, mixed_addr, m as i32, row)?;
    }
    match output {
        VerifyOutput::AuxOnly => {
            model.runtime.compute()?.synchronize()?;
            Ok(())
        }
        VerifyOutput::Argmax(ids) => {
            vws.compute_lm_head_argmax(model, m, replay_row.is_some(), t_lm, &mut ids[row..])
        }
        VerifyOutput::TopK(vals, ids) => {
            let start = row * GPU_VERIFY_TOPK;
            vws.compute_lm_head_topk64(
                model,
                m,
                replay_row.is_some(),
                t_lm,
                Some(&mut vals[start..]),
                Some(&mut ids[start..]),
            )
        }
    }
}

/// Executes local `0..model.layers.len()` layers for a verification batch (`m <= 8`) staged in `ws.x_hc`.
fn run_verify_layers(
    model: &mut LoadedModel,
    vws: &mut VerifyWorkspace,
    clamped: &[i32],
    pos_start: usize,
    capture_aux: bool,
    replay_row: Option<usize>,
    vram_prefix_m: usize,
) -> Result<(), EngineError> {
    let (m, m_i32) = (clamped.len(), clamped.len() as i32);
    if model.ple.is_real() {
        begin_ple_prefetch_slot(model, 0, clamped, pos_start)?;
    }

    let layers = std::sync::Arc::clone(&model.layers);
    let ple_overlap = model.ple_overlap_active();
    for (l, dl) in layers.iter().enumerate() {
        run_ple_at_layer_slot(model, 0, dl, l, clamped, pos_start, ple_overlap)?;
        run_layer_attn_norm(model, dl, m)?;
        // Capture previous layer's HC-4 logical output right after this layer's `hc_input_mix`.
        if capture_aux {
            if let Some(slot) = vws.aux_slot_for_layer_input(l) {
                let mixed_addr = if dl.attn_dhc.active {
                    model.ws.norm.addr
                } else {
                    model.ws.x_in.addr
                };
                vws.capture_aux_from_mixed_input(
                    model,
                    slot,
                    mixed_addr,
                    m_i32,
                    replay_row.unwrap_or(0),
                )?;
            }
        }
        let fuse_hc = attn_hc_fuse_params(model, dl, supports_fused_verify_m1_4(m));
        run_pre_moe_attn_or_gdn(
            model,
            vws,
            l,
            dl,
            m,
            pos_start,
            replay_row,
            vram_prefix_m,
            fuse_hc,
        )?;
        run_layer_post_attn(model, dl, m, fuse_hc.0)?;
        vws.run_moe_verify_batch(model, l, m, replay_row)?;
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
    replay_row: Option<usize>,
    vram_prefix_m: usize,
    fuse_hc: (bool, u64, i32),
) -> Result<(), EngineError> {
    let m_i32 = m as i32;
    if dl.is_gdn {
        let gdn_mode = if replay_row.is_some() {
            vws.gdn_verify_mode()
        } else {
            GdnVerifyMode::Standard
        };
        if gdn_mode != GdnVerifyMode::PingPongM2 {
            vws.wait_gdn_snapshot_for_layer(model, dl.gdn_idx)?;
        }
        let gl = dl.gdn_idx as usize;
        let replay = replay_row.filter(|_| gdn_mode != GdnVerifyMode::PingPongM2);
        let (qkv_dst, a_dst, b_dst) = vws.gdn_replay_addrs(model, gl, replay)?;
        let rec_mode = match gdn_mode {
            GdnVerifyMode::PingPongM2 => {
                let (s_cur, s_spec) = model.gdn_rec_pingpong_addrs(gl)?;
                GdnRecurrentMode::PingPongM2(s_cur, s_spec)
            }
            GdnVerifyMode::PingPongBatched => {
                let (s_cur, s_spec) = model.gdn_rec_pingpong_addrs(gl)?;
                GdnRecurrentMode::PingPongBatched(s_cur, s_spec)
            }
            GdnVerifyMode::Standard if m > 1 && replay_row.is_none() => GdnRecurrentMode::Chunked,
            GdnVerifyMode::Standard => GdnRecurrentMode::Standard,
        };
        let rec_state_addr = model.layer_gdn_rec_addr(layer, 0);
        return run_gdn_layer_contiguous(
            model,
            dl,
            qkv_dst,
            a_dst,
            b_dst,
            dl.gdn_conv_state.addr,
            rec_state_addr,
            m_i32,
            pos_start as i32,
            supports_fused_verify_m1_4(m),
            rec_mode,
            fuse_hc,
        );
    }

    let qi = dl.qsa_idx as usize;
    let idx_qk_dst = vws.qsa_idx_qk_dst(model, qi, dl.idx_qk_w.addr != 0, replay_row)?;
    run_target_qsa(model, dl, idx_qk_dst, m, pos_start, vram_prefix_m, fuse_hc)
}

pub(crate) fn run_target_qsa(
    model: &mut LoadedModel,
    dl: &LayerDeviceWeights,
    idx_qk_dst: u64,
    m: usize,
    pos_start: usize,
    vram_prefix_m: usize,
    fuse_hc: (bool, u64, i32),
) -> Result<(), EngineError> {
    let m_i32 = m as i32;
    let gate_type = model.config.attn_gate_type;
    let sparse_budget = sparse_budget_for(model);
    let qi = dl.qsa_idx as usize;
    let (has_gate, has_idx) = run_qsa_qkv_proj(model, dl, idx_qk_dst, m_i32, false)?;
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
    let dense_m = if has_idx && dl.qsa_k_idx_cache.addr != 0 {
        sparse_budget.saturating_sub(pos_start).min(vram_m)
    } else {
        vram_m
    };
    if dense_m > 0 {
        let pt = model.d_kv_page_table.device_addr();
        run_dense_qsa_kvwrite(
            model,
            dl,
            model.ws.qkv.addr,
            model.ws.q_rot.addr,
            idx_qk_dst,
            dl.qsa_k_idx_cache,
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
        run_in_vram_sparse_qsa(model, dl, idx_qk_dst, pos_start, dense_m..vram_m)?;
    }
    if host_migrated {
        mirror_vram_kv_pages_to_host(model, qi, pos_start, vram_m)?;
        run_host_sparse_qsa_rows(model, dl, idx_qk_dst, pos_start, m, vram_m)?;
    }
    launch_linear_or_hc_inject(
        model,
        model.ws.attn_out.addr,
        &dl.o_proj,
        m_i32,
        fuse_hc.0,
        fuse_hc.1,
        fuse_hc.2,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        forward_single_token, load_flash_next_model, prefill_tokens, FlashNextLoadOptions,
    };
    use std::path::PathBuf;

    fn load_verify_model(max_ctx: usize) -> Result<LoadedModel, EngineError> {
        let dir = PathBuf::from(std::env::var_os("XEDEEK_TEST_MODEL_DIR").expect("model root"));
        let opts = FlashNextLoadOptions {
            max_ctx,
            hot_experts_per_layer: Some(128),
            enable_eplb: false,
            ..FlashNextLoadOptions::default()
        };
        load_flash_next_model(dir.join("qwen4-35b-a3b"), &opts)
    }

    #[test]
    #[ignore = "requires live Arc A770 GPU and Qwen4-35B-A3B model"]
    fn verify_across_sparse_budget_matches_decode() -> Result<(), EngineError> {
        let mut model = load_verify_model(16_384)?;
        let pos = sparse_budget_for(&model) - 1;
        let mut ws = VerifyWorkspace::new();
        ws.ensure_allocated(&mut model, &[])?;
        let prompt = [100, 101, 102, 103, 104, 105, 106, 107].repeat(pos.div_ceil(8));
        let (tok, _) = prefill_tokens(&mut model, &prompt[..pos], 0, true, false)?;
        let (next, first) = forward_single_token(&mut model, tok, pos, true, true, false, false)?;
        let (last, second) =
            forward_single_token(&mut model, next, pos + 1, true, true, false, false)?;
        let (_, third) = forward_single_token(&mut model, last, pos + 2, true, true, false, false)?;

        crate::reset_states(&mut model)?;
        prefill_tokens(&mut model, &prompt[..pos], 0, false, false)?;
        let mut vals = [0.0; 3 * GPU_VERIFY_TOPK];
        let mut ids = [0; 3 * GPU_VERIFY_TOPK];
        // Reject the second sparse row and resume inside the same compressed block.
        verify_batch_topk64(
            &mut model,
            &mut ws,
            &[tok, next, last ^ 1],
            pos,
            &mut vals,
            &mut ids,
        )?;
        assert_eq!([ids[0], ids[GPU_VERIFY_TOPK]], [next, last]);
        assert_eq!(vals[0].to_bits(), first.unwrap()[next as usize].to_bits());
        assert_eq!(
            vals[GPU_VERIFY_TOPK].to_bits(),
            second.unwrap()[last as usize].to_bits()
        );
        commit_verify(&mut model, &mut ws, 2)?;
        assert_eq!(model.kv_alloc.allocated_tokens(), pos + 2);
        assert_eq!(model.tok_hist, [tok, next]);
        let (_, replay) =
            forward_single_token(&mut model, last, pos + 2, true, true, false, false)?;
        let (third, replay) = (third.unwrap(), replay.unwrap());
        assert_eq!(third.len(), replay.len());
        assert_eq!(
            third
                .iter()
                .zip(replay)
                .position(|(x, y)| x.to_bits() != y.to_bits()),
            None
        );
        Ok(())
    }

    #[test]
    #[ignore = "requires live Arc A770 GPU and Qwen4-35B-A3B model"]
    fn verify_across_kv_migration_matches_decode() -> Result<(), EngineError> {
        let mut model = load_verify_model(32768)?;
        let mut ws = VerifyWorkspace::new();
        ws.ensure_allocated(&mut model, &[])?;
        let pos = model.qsa_vram_cap_tokens - 1;
        assert!(pos > sparse_budget_for(&model));
        let prompt = [100, 101, 102, 103, 104, 105, 106, 107].repeat(pos.div_ceil(8));
        let (tok, _) = prefill_tokens(&mut model, &prompt[..pos], 0, true, false)?;
        let mut vals = [0.0; 3 * GPU_VERIFY_TOPK];
        let mut ids = [0; 3 * GPU_VERIFY_TOPK];

        verify_batch_topk64(
            &mut model,
            &mut ws,
            &[tok, 42, 123],
            pos,
            &mut vals,
            &mut ids,
        )?;
        assert!(model.host_sparse_kv.as_ref().unwrap().migrated);
        commit_verify(&mut model, &mut ws, 0)?;
        assert!(!model.host_sparse_kv.as_ref().unwrap().migrated);
        assert_eq!(model.kv_alloc.allocated_tokens(), pos);
        let (next, first) = forward_single_token(&mut model, tok, pos, true, true, false, false)?;
        let (last, second) =
            forward_single_token(&mut model, 42, pos + 1, true, true, false, false)?;
        assert_eq!(ids[0], next);
        assert_eq!(vals[0].to_bits(), first.unwrap()[next as usize].to_bits());
        assert_eq!(ids[GPU_VERIFY_TOPK], last);
        assert_eq!(
            vals[GPU_VERIFY_TOPK].to_bits(),
            second.unwrap()[last as usize].to_bits()
        );
        Ok(())
    }

    #[test]
    #[ignore = "requires live Arc A770 GPU and Qwen4-35B-A3B model"]
    fn verify_matches_decode_and_only_counts_accepted_routes() -> Result<(), EngineError> {
        let mut model = load_verify_model(4096)?;
        let mut ws = VerifyWorkspace::new();
        ws.ensure_allocated(&mut model, &[])?;
        let prompt = [100, 101, 102, 103, 104, 105, 106, 107];
        let (tok, _) = prefill_tokens(&mut model, &prompt, 0, true, false)?;
        let pos = prompt.len();
        let history = model.tok_hist;
        let routed = model.residency.stats(0)?.total_routed;
        let top_k = u64::from(model.config.num_experts_per_tok);
        let mut vals = [0.0; GPU_VERIFY_TOPK];
        let mut ids = [0; GPU_VERIFY_TOPK];

        verify_batch_topk64(&mut model, &mut ws, &[tok], pos, &mut vals, &mut ids)?;
        assert_eq!(model.residency.stats(0)?.total_routed, routed);
        commit_verify(&mut model, &mut ws, 0)?;
        assert_eq!(model.residency.stats(0)?.total_routed, routed);
        assert_eq!(model.tok_hist, history);
        assert_eq!(model.kv_alloc.allocated_tokens(), pos);

        let (next, logits) = forward_single_token(&mut model, tok, pos, true, true, false, false)?;
        assert_eq!(ids[0], next);
        assert_eq!(vals[0].to_bits(), logits.unwrap()[next as usize].to_bits());

        verify_batch_argmax(&mut model, &mut ws, &[next], pos + 1, &mut ids)?;
        assert_eq!(model.residency.stats(0)?.decode_routed, top_k);
        commit_verify(&mut model, &mut ws, 1)?;
        assert_eq!(model.residency.stats(0)?.decode_routed, 2 * top_k);

        verify_batch_argmax(&mut model, &mut ws, &[ids[0], 42], pos + 2, &mut [0; 2])?;
        let swapped = model.gdn_rec_swapped;
        assert!(commit_verify(&mut model, &mut ws, 0).is_err());
        assert_eq!(model.gdn_rec_swapped, swapped);
        commit_verify(&mut model, &mut ws, 2)?;
        assert_ne!(model.gdn_rec_swapped, swapped);
        assert_eq!(model.residency.stats(0)?.decode_routed, 4 * top_k);
        Ok(())
    }

    #[test]
    #[ignore = "requires live Arc A770 GPU and Qwen4-35B-A3B model"]
    fn wide_verify_gdn_state_matches_replay() -> Result<(), EngineError> {
        let mut model = load_verify_model(4096)?;
        let mut ws = VerifyWorkspace::new();
        ws.ensure_allocated(&mut model, &[])?;
        let prompt = [100, 101, 102, 103, 104, 105, 106, 107];
        prefill_tokens(&mut model, &prompt, 0, false, false)?;
        let tokens = [119, 120, 98, 102, 511, 72, 88, 109];
        verify_batch_argmax(&mut model, &mut ws, &tokens, prompt.len(), &mut [0; 8])?;
        let n = model.num_gdn_layers * model.gdn_rec_layer_bytes;
        let mut states =
            xedeek_l0::PinnedHostBuffer::alloc_aligned(model.runtime.context(), 2 * n)?;
        let mut read = |model: &mut LoadedModel, offset| -> Result<(), EngineError> {
            let list = model.runtime.compute()?;
            model.gdn_rec_all.copy_d2h(
                &model.state_arena,
                list,
                &mut states,
                offset,
                n,
                None,
                &[],
            )?;
            list.synchronize()?;
            Ok(())
        };
        read(&mut model, 0)?;
        // Replay exactly the projections that the forward pass consumed.
        ws.restore_states(&mut model, tokens.len(), false)?;
        read(&mut model, n)?;
        let (forward, replay) = states.as_bytes()[..2 * n].split_at(n);
        assert_eq!(forward.iter().zip(replay).position(|(x, y)| x != y), None);
        Ok(())
    }

    #[test]
    #[ignore = "requires live Arc A770 GPU and Qwen4-35B-A3B model"]
    fn wide_verify_preserves_aux_logits_and_partial_commit() -> Result<(), EngineError> {
        let mut model = load_verify_model(4096)?;
        let mut ws = VerifyWorkspace::new();
        let layers = [1, 9, 17, 25, 39];
        ws.ensure_allocated(&mut model, &layers)?;
        let prompt = [100, 101, 102, 103, 104, 105, 106, 107];
        let pos = prompt.len();
        let toks = [119, 120, 98, 102, 511, 72, 88, 109];
        let n = toks.len() * layers.len() * model.config.hidden_size as usize * 2;
        let mut stage = xedeek_l0::PinnedHostBuffer::alloc_aligned(model.runtime.context(), n)?;
        let (mut vals, mut ids) = ([0.0; 8 * GPU_VERIFY_TOPK], [0; 8 * GPU_VERIFY_TOPK]);

        prefill_tokens(&mut model, &prompt, 0, false, false)?;
        let routed = model.residency.stats(0)?.total_routed;
        verify_batch_topk64(&mut model, &mut ws, &toks, pos, &mut vals, &mut ids)?;
        assert!(ws.copy_aux_hidden_d2h(&mut model, &mut stage, n)?);
        let aux = stage.as_bytes()[..n].to_vec();
        commit_verify(&mut model, &mut ws, 5)?;
        assert_eq!(model.kv_alloc.allocated_tokens(), pos + 5);
        assert_eq!(model.tok_hist, [102, 511]);
        assert_eq!(
            model.residency.stats(0)?.total_routed - routed,
            5 * u64::from(model.config.num_experts_per_tok)
        );
        let (_, wide) = forward_single_token(&mut model, 42, pos + 5, true, true, false, false)?;

        crate::reset_states(&mut model)?;
        prefill_tokens(&mut model, &prompt, 0, false, false)?;
        let (mut expected, mut expected_ids) =
            ([0.0; 8 * GPU_VERIFY_TOPK], [0; 8 * GPU_VERIFY_TOPK]);
        verify_batch_topk64(
            &mut model,
            &mut ws,
            &toks[..4],
            pos,
            &mut expected,
            &mut expected_ids,
        )?;
        assert!(ws.copy_aux_hidden_d2h(&mut model, &mut stage, n / 2)?);
        assert_eq!(
            aux[..n / 2]
                .iter()
                .zip(stage.as_bytes())
                .position(|(x, y)| x != y),
            None
        );
        commit_verify(&mut model, &mut ws, 4)?;
        verify_batch_topk64(
            &mut model,
            &mut ws,
            &toks[4..],
            pos + 4,
            &mut expected[4 * GPU_VERIFY_TOPK..],
            &mut expected_ids[4 * GPU_VERIFY_TOPK..],
        )?;
        assert!(ws.copy_aux_hidden_d2h(&mut model, &mut stage, n / 2)?);
        assert_eq!(
            aux[n / 2..]
                .iter()
                .zip(stage.as_bytes())
                .position(|(x, y)| x != y),
            None
        );
        assert_eq!(ids, expected_ids);
        assert_eq!(vals.map(f32::to_bits), expected.map(f32::to_bits));
        commit_verify(&mut model, &mut ws, 1)?;
        let (_, split) = forward_single_token(&mut model, 42, pos + 5, true, true, false, false)?;
        let (wide, split) = (wide.unwrap(), split.unwrap());
        assert_eq!(wide.len(), split.len());
        assert_eq!(
            wide.iter()
                .zip(split)
                .position(|(x, y)| x.to_bits() != y.to_bits()),
            None
        );
        Ok(())
    }
}
