//! `M=1..8` speculative target verification (`verify_batch_topk64`, `verify_batch_argmax`),
//! 1-launch GDN + QSA/PLE/KV rollback (`commit_verify`), and shifted MTP prompt prefill.

use super::mtp_runner::Qwen4MtpRunner;
use super::verify_ws::{
    supports_fused_verify_m1_4, GdnVerifyMode, VerifyWorkspace, GPU_VERIFY_TOPK,
};
use crate::flash_next::decode::{
    attn_hc_fuse_params, run_gdn_layer_contiguous, run_layer_attn_norm, run_layer_post_attn,
    run_ple_at_layer_slot, run_target_qsa, GdnRecurrentMode,
};
use crate::flash_next::model_types::{LayerDeviceWeights, LoadedModel, TokenMixerDeviceWeights};
use crate::flash_next::prep::budget::{MAX_FUSED_VERIFY_M, MAX_VERIFY_M};
use crate::flash_next::runtime_ops::{run_hc_input_norm, stage_token_embeddings};
use crate::flash_next::runtime_ple_lm::{run_ple, PleStage, PleTarget};
use crate::EngineError;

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
            mtp.prefill_context(model, &tokens[skip + 1..], hc)?;
            mtp.save_last_target_hc(model, tokens.len() - 1)?;
            Ok(())
        },
    )
}

/// Runs batched `M=1..8` Target verification with state snapshot and GPU Top-64 logits.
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
    TopK(&'a mut [f32], &'a mut [i32]),
    Argmax(&'a mut [i32]),
}

fn run_batch_verify_core(
    model: &mut LoadedModel,
    vws: &mut VerifyWorkspace,
    toks: &[i32],
    pos_start: usize,
    mut output: VerifyOutput<'_>,
) -> Result<(), EngineError> {
    // Keep a single rollback boundary. Wider GEMMs round differently from decode.
    vws.snapshot(model, toks, pos_start)?;
    let width = MAX_FUSED_VERIFY_M;
    let vram_prefix = vws.prepare_kv_backing(model, pos_start, toks.len(), true)?;
    model.ensure_mrope_pos(pos_start + toks.len())?;
    let mut clamped = [0; MAX_VERIFY_M];
    let vmax = model.config.vocab_size.saturating_sub(1) as i32;
    for (dst, &tok) in clamped.iter_mut().zip(toks) {
        *dst = tok.clamp(0, vmax);
    }
    for (i, rows) in clamped[..toks.len()].chunks(width).enumerate() {
        let row = i * width;
        let pos = pos_start + row;
        model
            .step_tracker
            .record_gpu_pass(&model.step_bytes, pos + rows.len() - 1);
        stage_token_embeddings(model, rows, pos)?;
        run_verify_layers(model, vws, rows, pos, row, vram_prefix.saturating_sub(row))?;
        model.slots[0].advance_tok_hist(rows);
        finish_verify_rows(model, vws, rows.len(), row, &mut output)?;
    }
    Ok(())
}

fn finish_verify_rows(
    model: &mut LoadedModel,
    vws: &mut VerifyWorkspace,
    m: usize,
    row: usize,
    output: &mut VerifyOutput<'_>,
) -> Result<(), EngineError> {
    let t_lm = std::time::Instant::now();
    let final_dhc = model.final_dhc;
    let x_hc = model.ws.x_hc;
    run_hc_input_norm(
        model,
        &final_dhc,
        model.mean_hc_weights,
        None,
        model.final_norm,
        x_hc,
        m,
        false,
        true,
    )?;
    match output {
        VerifyOutput::Argmax(ids) => {
            vws.compute_lm_head_argmax(model, m, true, t_lm, &mut ids[row..])
        }
        VerifyOutput::TopK(vals, ids) => {
            let start = row * GPU_VERIFY_TOPK;
            vws.compute_lm_head_topk64(
                model,
                m,
                true,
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
    replay_row: usize,
    vram_prefix_m: usize,
) -> Result<(), EngineError> {
    let m = clamped.len();
    if model.ple.is_some() {
        run_ple(
            model,
            PleTarget::Slot(0, clamped, pos_start),
            PleStage::Prefetch,
        )?;
    }

    let layers = std::sync::Arc::clone(&model.layers);
    let ple_overlap = model.ple_overlap_active();
    for (l, dl) in layers.iter().enumerate() {
        run_ple_at_layer_slot(model, 0, dl, l, clamped, pos_start, ple_overlap)?;
        run_layer_attn_norm(model, dl, m)?;
        let fuse_hc = attn_hc_fuse_params(model, dl, supports_fused_verify_m1_4(m));
        run_pre_moe_attn_or_gdn(
            model,
            vws,
            dl,
            m,
            pos_start,
            replay_row,
            vram_prefix_m,
            fuse_hc,
        )?;
        run_layer_post_attn(model, dl, m, fuse_hc.0)?;
        vws.run_moe_verify_batch(model, l, m, Some(replay_row))?;
        if l == 0 && ple_overlap {
            run_ple(
                model,
                PleTarget::Slot(0, clamped, pos_start),
                PleStage::Host,
            )?;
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
    dl: &LayerDeviceWeights,
    m: usize,
    pos_start: usize,
    replay_row: usize,
    vram_prefix_m: usize,
    fuse_hc: (bool, u64, i32),
) -> Result<(), EngineError> {
    let m_i32 = m as i32;
    match &dl.mixer {
        TokenMixerDeviceWeights::Gdn(gdn) => {
            let gdn_mode = vws.gdn_verify_mode();
            let gl = gdn.gdn_idx;
            if gdn_mode != GdnVerifyMode::PingPongM2 {
                vws.wait_gdn_snapshot_for_layer(model, gl)?;
            }
            let replay = (gdn_mode != GdnVerifyMode::PingPongM2).then_some(replay_row);
            let rec_mode = match gdn_mode {
                GdnVerifyMode::PingPongM2 => {
                    let (s_cur, s_spec) = model.gdn_rec_pingpong_addrs(gl)?;
                    GdnRecurrentMode::PingPongM2(s_cur, s_spec)
                }
                GdnVerifyMode::PingPongBatched => {
                    let (s_cur, s_spec) = model.gdn_rec_pingpong_addrs(gl)?;
                    GdnRecurrentMode::PingPongBatched(s_cur, s_spec)
                }
                GdnVerifyMode::Standard => GdnRecurrentMode::Standard,
            };
            let conv_state_addr = model.gdn_conv_slot(gdn, 0).addr;
            let rec_state_addr = model.gdn_rec_addr(gdn, 0);
            let (replay_qkv, a_dst, b_dst) = vws.gdn_replay_targets(model, gl, replay, m)?;
            run_gdn_layer_contiguous(
                model,
                gdn,
                replay_qkv,
                a_dst,
                b_dst,
                conv_state_addr,
                rec_state_addr,
                m_i32,
                pos_start as i32,
                supports_fused_verify_m1_4(m),
                rec_mode,
                fuse_hc,
            )
        }
        TokenMixerDeviceWeights::Qsa(qsa) => {
            let replay_idx_qk = vws.qsa_idx_qk_replay_dst(
                model,
                qsa.qsa_idx,
                qsa.idx_qk_w.addr != 0,
                Some(replay_row),
                m,
            )?;
            run_target_qsa(
                model,
                qsa,
                replay_idx_qk,
                m,
                pos_start,
                vram_prefix_m,
                fuse_hc,
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::flash_next::sparse_qsa::sparse_budget_for;
    use crate::{
        forward_single_token, load_flash_next_model, prefill_tokens, FlashNextLoadOptions,
        SingleTokenDecodeOpts,
    };
    use std::path::PathBuf;

    fn load_verify_model(max_ctx: usize) -> Result<LoadedModel, EngineError> {
        let dir = PathBuf::from(std::env::var_os("XEDEEK_TEST_MODEL_DIR").expect("model root"));
        let opts = FlashNextLoadOptions {
            weight_precision: xedeek_core::model_registry::WeightPrecision::W4,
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
        ws.ensure_allocated(&mut model)?;
        let prompt = [100, 101, 102, 103, 104, 105, 106, 107].repeat(pos.div_ceil(8));
        let (tok, _) = prefill_tokens(&mut model, &prompt[..pos], 0, true, false)?;
        let (next, first) = forward_single_token(
            &mut model,
            tok,
            pos,
            SingleTokenDecodeOpts::decode_no_eplb(true),
        )?;
        let (last, second) = forward_single_token(
            &mut model,
            next,
            pos + 1,
            SingleTokenDecodeOpts::decode_no_eplb(true),
        )?;
        let (_, third) = forward_single_token(
            &mut model,
            last,
            pos + 2,
            SingleTokenDecodeOpts::decode_no_eplb(true),
        )?;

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
        assert_eq!(model.slots[0].tok_hist, [tok, next]);
        let (_, replay) = forward_single_token(
            &mut model,
            last,
            pos + 2,
            SingleTokenDecodeOpts::decode_no_eplb(true),
        )?;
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
        ws.ensure_allocated(&mut model)?;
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
        assert!(model.slots[0].host_sparse_kv.as_ref().unwrap().migrated);
        commit_verify(&mut model, &mut ws, 0)?;
        assert!(!model.slots[0].host_sparse_kv.as_ref().unwrap().migrated);
        assert_eq!(model.kv_alloc.allocated_tokens(), pos);
        let (next, first) = forward_single_token(
            &mut model,
            tok,
            pos,
            SingleTokenDecodeOpts::decode_no_eplb(true),
        )?;
        let (last, second) = forward_single_token(
            &mut model,
            42,
            pos + 1,
            SingleTokenDecodeOpts::decode_no_eplb(true),
        )?;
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
        ws.ensure_allocated(&mut model)?;
        let prompt = [100, 101, 102, 103, 104, 105, 106, 107];
        let (tok, _) = prefill_tokens(&mut model, &prompt, 0, true, false)?;
        let pos = prompt.len();
        let history = model.slots[0].tok_hist;
        let routed = model.residency.stats(0)?.total_routed;
        let top_k = u64::from(model.config.num_experts_per_tok);
        let mut vals = [0.0; GPU_VERIFY_TOPK];
        let mut ids = [0; GPU_VERIFY_TOPK];

        verify_batch_topk64(&mut model, &mut ws, &[tok], pos, &mut vals, &mut ids)?;
        assert_eq!(model.residency.stats(0)?.total_routed, routed);
        commit_verify(&mut model, &mut ws, 0)?;
        assert_eq!(model.residency.stats(0)?.total_routed, routed);
        assert_eq!(model.slots[0].tok_hist, history);
        assert_eq!(model.kv_alloc.allocated_tokens(), pos);

        let (next, logits) = forward_single_token(
            &mut model,
            tok,
            pos,
            SingleTokenDecodeOpts::decode_no_eplb(true),
        )?;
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
        ws.ensure_allocated(&mut model)?;
        let prompt = [100, 101, 102, 103, 104, 105, 106, 107];
        prefill_tokens(&mut model, &prompt, 0, false, false)?;
        let tokens = [119, 120, 98, 102, 511, 72, 88, 109];
        verify_batch_argmax(&mut model, &mut ws, &tokens, prompt.len(), &mut [0; 8])?;
        let n = model.num_gdn_layers * model.gdn_rec_layer_bytes;
        let mut states =
            xedeek_l0::PinnedHostBuffer::alloc_aligned(model.runtime.context(), 2 * n)?;
        let mut read = |model: &mut LoadedModel, offset| -> Result<(), EngineError> {
            let list = model.runtime.compute()?;
            model.slots[0].gdn_rec_all.copy_d2h(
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
    fn wide_verify_preserves_logits_and_partial_commit() -> Result<(), EngineError> {
        let mut model = load_verify_model(4096)?;
        let mut ws = VerifyWorkspace::new();
        ws.ensure_allocated(&mut model)?;
        let prompt = [100, 101, 102, 103, 104, 105, 106, 107];
        let pos = prompt.len();
        let toks = [119, 120, 98, 102, 511, 72, 88, 109];
        let (mut vals, mut ids) = ([0.0; 8 * GPU_VERIFY_TOPK], [0; 8 * GPU_VERIFY_TOPK]);

        prefill_tokens(&mut model, &prompt, 0, false, false)?;
        let routed = model.residency.stats(0)?.total_routed;
        verify_batch_topk64(&mut model, &mut ws, &toks, pos, &mut vals, &mut ids)?;
        commit_verify(&mut model, &mut ws, 5)?;
        assert_eq!(model.kv_alloc.allocated_tokens(), pos + 5);
        assert_eq!(model.slots[0].tok_hist, [102, 511]);
        assert_eq!(
            model.residency.stats(0)?.total_routed - routed,
            5 * u64::from(model.config.num_experts_per_tok)
        );
        let (_, wide) = forward_single_token(
            &mut model,
            42,
            pos + 5,
            SingleTokenDecodeOpts::decode_no_eplb(true),
        )?;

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
        commit_verify(&mut model, &mut ws, 4)?;
        verify_batch_topk64(
            &mut model,
            &mut ws,
            &toks[4..],
            pos + 4,
            &mut expected[4 * GPU_VERIFY_TOPK..],
            &mut expected_ids[4 * GPU_VERIFY_TOPK..],
        )?;
        assert_eq!(ids, expected_ids);
        assert_eq!(vals.map(f32::to_bits), expected.map(f32::to_bits));
        commit_verify(&mut model, &mut ws, 1)?;
        let (_, split) = forward_single_token(
            &mut model,
            42,
            pos + 5,
            SingleTokenDecodeOpts::decode_no_eplb(true),
        )?;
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
