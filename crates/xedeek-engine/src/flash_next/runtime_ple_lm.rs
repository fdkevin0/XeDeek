//! Layer-1 PLE N-gram execution and Final LM Head / argmax helpers split from `runtime_ops.rs`.

use crate::flash_next::kernels::{f16_to_f32, hc_input_mix, real_ple_gate_conv_add};
use crate::flash_next::model_config_types::{OP_TAG_LM_HEAD_ARGMAX, OP_TAG_PLE_EMBED};
use crate::flash_next::model_types::{DevSlice, LoadedModel, MAX_FLASH_NEXT_BATCH_SIZE};
use crate::flash_next::prep::ple_real::PleNgramWindow;
use crate::flash_next::runtime_ops::run_dynamic_hc_input;
use crate::EngineError;

/// Per-slot token descriptor for batched Layer-1 PLE staging (`M = B` decode).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PleSlotInput {
    /// Physical state slot index (`0..model.max_batch_size`).
    pub slot_id: usize,
    /// Clamped current token ID for this slot.
    pub tok_id: i32,
    /// Logical sequence position of `tok_id` in this slot.
    pub pos: usize,
}

/// Builds a single slot's [`PleNgramWindow`] from `(tok_cur, tok_hist, pos)` without cross-slot bleed.
#[inline]
#[must_use]
fn ple_ngram_window_for_slot(tok_cur: i32, hist: [i32; 2], pos: usize) -> PleNgramWindow {
    PleNgramWindow {
        tok_prev2: if pos >= 2 { hist[0] } else { 0 },
        tok_prev1: if pos >= 1 { hist[1] } else { 0 },
        tok_cur,
        pos: pos as i32,
    }
}

/// Non-blocking Layer-0 async prefetch for Real Layer-1 PLE (`io_uring` `O_DIRECT` submit or
/// `MADV_WILLNEED` hint) for `slot`.
pub fn begin_real_ple_prefetch_slot(
    model: &mut LoadedModel,
    slot: usize,
    toks: &[i32],
    pos_start: usize,
) -> Result<(), EngineError> {
    if toks.is_empty() {
        return Ok(());
    }
    let slot_hist = model.tok_hist_slot(slot);
    let Some(rp) = model.ple.real_state_mut() else {
        return Ok(());
    };
    rp.cache
        .begin_direct_prefetch_tokens(&rp.backing, &rp.meta, slot_hist, toks, pos_start)
}

/// Non-blocking Layer-0 async prefetch for batched (`M = B`) Real Layer-1 PLE across active slots.
pub fn begin_real_ple_prefetch_batch(
    model: &mut LoadedModel,
    slots: &[PleSlotInput],
) -> Result<(), EngineError> {
    let b = slots.len();
    if b == 0 {
        return Ok(());
    }
    let mut stack_wins = [PleNgramWindow {
        tok_prev2: 0,
        tok_prev1: 0,
        tok_cur: 0,
        pos: 0,
    }; MAX_FLASH_NEXT_BATCH_SIZE];
    let mut heap_wins = Vec::new();
    let windows: &mut [PleNgramWindow] = if b <= stack_wins.len() {
        &mut stack_wins[..b]
    } else {
        heap_wins.resize(
            b,
            PleNgramWindow {
                tok_prev2: 0,
                tok_prev1: 0,
                tok_cur: 0,
                pos: 0,
            },
        );
        &mut heap_wins
    };
    for (dst, s) in windows.iter_mut().zip(slots.iter()) {
        *dst = ple_ngram_window_for_slot(s.tok_id, model.tok_hist_slot(s.slot_id), s.pos);
    }
    let Some(rp) = model.ple.real_state_mut() else {
        return Ok(());
    };
    rp.cache
        .begin_direct_prefetch_windows(&rp.backing, &rp.meta, windows)
}

/// Pure-CPU Phase 1 of Real Layer-1 PLE: stages `toks` N-gram FP16 embeddings into `model.h_ple_emb`
/// for `slot` with zero per-step heap allocation on the hot path (reaping any in-flight `io_uring`
/// Layer-0 prefetch or using `MADV_WILLNEED` lookahead for `m > 1`).
pub fn stage_real_ple_host_slot(
    model: &mut LoadedModel,
    slot: usize,
    toks: &[i32],
    pos_start: usize,
) -> Result<(), EngineError> {
    let m = toks.len();
    if m == 0 {
        return Ok(());
    }
    let hidden = model.config.hidden_size as usize;
    let slot_hist = model.tok_hist_slot(slot);
    let rp = model
        .ple
        .real_state_mut()
        .ok_or(EngineError::InvalidPle("missing real_ple state"))?;
    let h_u16: &mut [u16] = bytemuck::cast_slice_mut(model.h_ple_emb.as_bytes_mut());

    if m > 1 {
        return rp.cache.stage_batch_f16(
            &rp.backing,
            &rp.meta,
            slot_hist,
            toks,
            pos_start,
            hidden,
            &mut h_u16[..m * hidden],
        );
    }

    let win = PleNgramWindow {
        tok_prev2: slot_hist[0],
        tok_prev1: slot_hist[1],
        tok_cur: toks[0],
        pos: pos_start as i32,
    };
    rp.cache
        .stage_windows_f16(&rp.backing, &rp.meta, &[win], hidden, &mut h_u16[..hidden])
}

/// Pure-GPU Phase 2 of Real Layer-1 PLE: uploads `model.h_ple_emb` and runs `key_proj`, `val_proj`,
/// and `real_ple_gate_conv_add` into `ws.x_hc` for `slot`.
pub fn launch_real_ple_gpu_slot(
    model: &mut LoadedModel,
    slot: usize,
    m: usize,
    pos_start: usize,
) -> Result<(), EngineError> {
    if m == 0 {
        return Ok(());
    }
    let hidden = model.config.hidden_size as usize;
    let conv_hist_addr = model.ple.real_conv_hist_slot(slot).addr;
    let rp = model
        .ple
        .real_state()
        .ok_or(EngineError::InvalidPle("missing real_ple state"))?;
    let key_proj = rp.key_proj;
    let val_proj = rp.val_proj;
    let norm_key_w = rp.norm_key_w.addr;
    let norm_query_w = rp.norm_query_w.addr;
    let norm_conv_w = rp.norm_conv_w.addr;
    let conv_w = rp.conv_w.addr;

    let list = model.runtime.compute()?;
    list.set_profile_tag(OP_TAG_PLE_EMBED);
    model.ws.ple_emb.copy_h2d(
        &mut model.workspace_arena,
        list,
        &model.h_ple_emb,
        0,
        m * hidden * 2,
        None,
        &[],
    )?;
    key_proj.linear_f16(
        &model.catalog,
        list,
        model.ws.ple_emb.addr,
        model.ws.ple_key.addr,
        m as i32,
    )?;
    val_proj.linear_f16(
        &model.catalog,
        list,
        model.ws.ple_emb.addr,
        model.ws.ple_val.addr,
        m as i32,
    )?;
    for ti in 0..m {
        let key_ti = model.ws.ple_key.offset_bytes(ti * 4 * hidden * 2).addr;
        let val_ti = model.ws.ple_val.offset_bytes(ti * hidden * 2).addr;
        let xhc_ti = model.ws.x_hc.offset_bytes(ti * 4 * hidden * 2).addr;
        real_ple_gate_conv_add(
            &model.catalog,
            list,
            key_ti,
            val_ti,
            xhc_ti,
            norm_key_w,
            norm_query_w,
            norm_conv_w,
            conv_w,
            conv_hist_addr,
            hidden as i32,
            (pos_start + ti) as i32,
            model.config.rms_norm_eps,
        )?;
    }
    Ok(())
}

/// Runs Real Layer-1 PLE N-gram fetch + projection + conv1d + residual add into `ws.x_hc` for slot `0`.
pub fn run_real_ple_step(
    model: &mut LoadedModel,
    toks: &[i32],
    pos_start: usize,
) -> Result<(), EngineError> {
    run_real_ple_step_slot(model, 0, toks, pos_start)
}

/// Runs Real Layer-1 PLE N-gram fetch + projection + conv1d + residual add into `ws.x_hc` for `slot`.
pub fn run_real_ple_step_slot(
    model: &mut LoadedModel,
    slot: usize,
    toks: &[i32],
    pos_start: usize,
) -> Result<(), EngineError> {
    stage_real_ple_host_slot(model, slot, toks, pos_start)?;
    launch_real_ple_gpu_slot(model, slot, toks.len(), pos_start)
}

/// Pure-CPU Phase 1 of batched (`M = B`) Real Layer-1 PLE across heterogeneous active slots.
pub fn stage_real_ple_host_batch(
    model: &mut LoadedModel,
    slots: &[PleSlotInput],
) -> Result<(), EngineError> {
    let b = slots.len();
    if b == 0 {
        return Ok(());
    }
    let hidden = model.config.hidden_size as usize;
    let mut stack_wins = [PleNgramWindow {
        tok_prev2: 0,
        tok_prev1: 0,
        tok_cur: 0,
        pos: 0,
    }; MAX_FLASH_NEXT_BATCH_SIZE];
    let mut heap_wins = Vec::new();
    let windows: &mut [PleNgramWindow] = if b <= stack_wins.len() {
        &mut stack_wins[..b]
    } else {
        heap_wins.resize(
            b,
            PleNgramWindow {
                tok_prev2: 0,
                tok_prev1: 0,
                tok_cur: 0,
                pos: 0,
            },
        );
        &mut heap_wins
    };
    for (dst, s) in windows.iter_mut().zip(slots.iter()) {
        *dst = ple_ngram_window_for_slot(s.tok_id, model.tok_hist_slot(s.slot_id), s.pos);
    }

    let rp = model
        .ple
        .real_state_mut()
        .ok_or(EngineError::InvalidPle("missing real_ple state"))?;
    let h_u16: &mut [u16] = bytemuck::cast_slice_mut(model.h_ple_emb.as_bytes_mut());
    rp.cache.stage_windows_f16(
        &rp.backing,
        &rp.meta,
        windows,
        hidden,
        &mut h_u16[..b * hidden],
    )
}

/// Pure-GPU Phase 2 of batched (`M = B`) Real Layer-1 PLE across heterogeneous active slots.
pub fn launch_real_ple_gpu_batch(
    model: &mut LoadedModel,
    slots: &[PleSlotInput],
) -> Result<(), EngineError> {
    let b = slots.len();
    if b == 0 {
        return Ok(());
    }
    let hidden = model.config.hidden_size as usize;
    let mut stack_addrs = [0u64; MAX_FLASH_NEXT_BATCH_SIZE];
    let mut heap_addrs = Vec::new();
    let conv_hist_addrs: &mut [u64] = if b <= stack_addrs.len() {
        &mut stack_addrs[..b]
    } else {
        heap_addrs.resize(b, 0);
        &mut heap_addrs
    };
    for (dst, s) in conv_hist_addrs.iter_mut().zip(slots.iter()) {
        *dst = model.ple.real_conv_hist_slot(s.slot_id).addr;
    }

    let rp = model
        .ple
        .real_state()
        .ok_or(EngineError::InvalidPle("missing real_ple state"))?;
    let key_proj = rp.key_proj;
    let val_proj = rp.val_proj;
    let norm_key_w = rp.norm_key_w.addr;
    let norm_query_w = rp.norm_query_w.addr;
    let norm_conv_w = rp.norm_conv_w.addr;
    let conv_w = rp.conv_w.addr;

    let list = model.runtime.compute()?;
    list.set_profile_tag(OP_TAG_PLE_EMBED);
    model.ws.ple_emb.copy_h2d(
        &mut model.workspace_arena,
        list,
        &model.h_ple_emb,
        0,
        b * hidden * 2,
        None,
        &[],
    )?;
    key_proj.linear_f16(
        &model.catalog,
        list,
        model.ws.ple_emb.addr,
        model.ws.ple_key.addr,
        b as i32,
    )?;
    val_proj.linear_f16(
        &model.catalog,
        list,
        model.ws.ple_emb.addr,
        model.ws.ple_val.addr,
        b as i32,
    )?;
    for (bi, s) in slots.iter().enumerate() {
        let key_bi = model.ws.ple_key.offset_bytes(bi * 4 * hidden * 2).addr;
        let val_bi = model.ws.ple_val.offset_bytes(bi * hidden * 2).addr;
        let xhc_bi = model.ws.x_hc.offset_bytes(bi * 4 * hidden * 2).addr;
        real_ple_gate_conv_add(
            &model.catalog,
            list,
            key_bi,
            val_bi,
            xhc_bi,
            norm_key_w,
            norm_query_w,
            norm_conv_w,
            conv_w,
            conv_hist_addrs[bi],
            hidden as i32,
            s.pos as i32,
            model.config.rms_norm_eps,
        )?;
    }
    Ok(())
}

/// Runs batched (`M = B`) Real Layer-1 PLE N-gram staging across heterogeneous active slots.
///
/// Stages each slot's [`PleNgramWindow`] from its own `(slot_tok, slot_tok_hist, slot_pos)` into
/// `h_ple_emb[s * hidden..]`, runs a single batched H2D copy + `LinearWeight::linear_f16(m = B)`,
/// and dispatches per-slot `real_ple_gate_conv_add` against each slot's own `conv_hist`.
pub fn run_real_ple_batch_slots(
    model: &mut LoadedModel,
    slots: &[PleSlotInput],
) -> Result<(), EngineError> {
    stage_real_ple_host_batch(model, slots)?;
    launch_real_ple_gpu_batch(model, slots)
}

/// Runs Final 4-stream collapse (`final_dhc` or mean `[0.25; 4]`) -> FinalNorm -> LM Head -> Argmax/Logits.
pub fn run_last_token_lm_head(
    model: &mut LoadedModel,
    last_x_hc: DevSlice,
    want_logits: bool,
) -> Result<(i32, Option<Vec<f32>>), EngineError> {
    let hidden = model.config.hidden_size as i32;
    let vocab = model.config.active_lm_head_vocab as i32;
    let eps = model.config.rms_norm_eps;

    if model.final_dhc.active {
        let dhc = model.final_dhc;
        run_dynamic_hc_input(model, &dhc, last_x_hc, model.ws.norm, None, 1)?;
    } else {
        let list = model.runtime.compute()?;
        hc_input_mix(
            &model.catalog,
            list,
            last_x_hc.addr,
            model.mean_hc_weights.addr,
            model.ws.x_in.addr,
            hidden,
            1,
            None,
            None,
        )?;
        xedeek_l0::MiscKernels::new(&model.catalog).rmsnorm(
            list,
            model.ws.x_in.addr,
            model.final_norm.addr,
            model.ws.norm.addr,
            1,
            hidden,
            eps,
            None,
            &[],
        )?;
    }

    let list = model.runtime.compute()?;
    list.set_profile_tag(OP_TAG_LM_HEAD_ARGMAX);
    model.lm_head.linear_f16(
        &model.catalog,
        list,
        model.ws.norm.addr,
        model.ws.logits_f16.addr,
        1,
    )?;

    if !want_logits {
        if vocab >= 32_768 && (vocab % 64) == 0 && model.ws.logits_f16.addr.is_multiple_of(64) {
            xedeek_l0::MiscKernels::new(&model.catalog).gpu_argmax_f16_2stage(
                list,
                model.ws.logits_f16.addr,
                model.ws.out_token.addr,
                None,
                model.ws.argmax_vals.addr,
                model.ws.argmax_idxs.addr,
                1,
                vocab,
                None,
                &[],
            )?;
        } else {
            xedeek_l0::MiscKernels::new(&model.catalog).gpu_argmax_f16_single(
                list,
                model.ws.logits_f16.addr,
                model.ws.out_token.addr,
                None,
                1,
                vocab,
                None,
                &[],
            )?;
        }
        model.ws.out_token.copy_d2h(
            &model.workspace_arena,
            list,
            &mut model.h_out_tok,
            0,
            4,
            None,
            &[],
        )?;
        list.synchronize()?;
        let tok = i32::from_le_bytes(
            model.h_out_tok.as_bytes()[..4]
                .try_into()
                .map_err(|_| EngineError::Runtime("invalid out_token bytes".into()))?,
        );
        return Ok((tok, None));
    }

    f16_to_f32(
        &model.catalog,
        list,
        model.ws.logits_f16.addr,
        model.ws.logits_f32.addr,
        vocab as u64,
    )?;
    let n_bytes = (vocab as usize) * 4;
    model.ws.logits_f32.copy_d2h(
        &model.workspace_arena,
        list,
        &mut model.h_logits,
        0,
        n_bytes,
        None,
        &[],
    )?;
    list.synchronize()?;
    let logits: Vec<f32> = model.h_logits.as_bytes()[..n_bytes]
        .as_chunks::<4>()
        .0
        .iter()
        .map(|c| f32::from_le_bytes(*c))
        .collect();
    let best_id = argmax_tie_smallest(&logits);
    Ok((best_id, Some(logits)))
}

pub(crate) use crate::causal_target::argmax_tie_smallest;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn build_ple_ngram_windows_isolates_per_slot_histories_and_positions() {
        let windows: Vec<PleNgramWindow> = [
            (101, [999, 888], 0),
            (202, [777, 150], 1),
            (303, [11, 22], 5),
            (404, [33, 44], 128),
        ]
        .into_iter()
        .map(|(tok, hist, pos)| ple_ngram_window_for_slot(tok, hist, pos))
        .collect();

        assert_eq!(windows.len(), 4);
        assert_eq!(
            windows[0],
            PleNgramWindow {
                tok_prev2: 0,
                tok_prev1: 0,
                tok_cur: 101,
                pos: 0
            }
        );
        assert_eq!(
            windows[1],
            PleNgramWindow {
                tok_prev2: 0,
                tok_prev1: 150,
                tok_cur: 202,
                pos: 1
            }
        );
        assert_eq!(
            windows[2],
            PleNgramWindow {
                tok_prev2: 11,
                tok_prev1: 22,
                tok_cur: 303,
                pos: 5
            }
        );
        assert_eq!(
            windows[3],
            PleNgramWindow {
                tok_prev2: 33,
                tok_prev1: 44,
                tok_cur: 404,
                pos: 128
            }
        );
    }
}
