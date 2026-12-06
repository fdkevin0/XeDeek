//! Forward pass execution (`prefill`, `decode_one`, `verify_batch_topk64`, `commit_verify`)
//! for [`HybridMoeState`].

use crate::causal_target::MAX_VERIFY_M;
use crate::hybrid_moe::loader::HybridMoeState;
use crate::hybrid_moe::moe_exec::{run_moe_m1, run_moe_verify_batch};
use crate::hybrid_moe::moe_prefill_eplb::{
    commit_eplb_routes, flush_pending_promotions, run_moe_prefill_chunk,
};
use crate::kv::paged::fused_qknorm_rope_kvwrite;
use crate::lm_head::WeightQuant;
use crate::lm_head::{
    dispatch_linear_f16, dispatch_linear_residual, dispatch_qkv_nvfp4, dispatch_qkv_nvfp4_arena,
};
use crate::EngineError;

enum ChunkOut<'a> {
    None,
    LastToken {
        want_logits: bool,
        allow_eplb: bool,
        result: &'a mut (i32, Option<Vec<f32>>),
    },
    VerifyTopk64 {
        aux_layer_ids: &'a [u32],
        capture_aux: bool,
        out_vals: &'a mut [f32],
        out_ids: &'a mut [i32],
    },
}

pub(crate) fn prefill_impl(
    target: &mut HybridMoeState,
    prompt_ids: &[i32],
    pos_start: usize,
    compute_last: bool,
    want_logits: bool,
) -> Result<(i32, Option<Vec<f32>>), EngineError> {
    if prompt_ids.is_empty() {
        return Err(EngineError::Runtime(
            "HybridMoeTarget::prefill empty prompt".into(),
        ));
    }
    let total = prompt_ids.len();
    let mut off = 0usize;
    let mut out = (0i32, None);
    while off < total {
        let chunk = (total - off).min(target.max_chunk_m);
        let is_last = off + chunk == total;
        let mode = if is_last && compute_last {
            ChunkOut::LastToken {
                want_logits,
                allow_eplb: false,
                result: &mut out,
            }
        } else {
            ChunkOut::None
        };
        run_chunk_slot(
            target,
            0,
            &prompt_ids[off..off + chunk],
            pos_start + off,
            mode,
        )?;
        off += chunk;
    }
    Ok(out)
}

pub(crate) fn prefill_chunk_slot_impl(
    target: &mut HybridMoeState,
    slot: usize,
    chunk_ids: &[i32],
    pos_start: usize,
    compute_last: bool,
    want_logits: bool,
) -> Result<(i32, Option<Vec<f32>>), EngineError> {
    let mut out = (0i32, None);
    let mode = if compute_last {
        ChunkOut::LastToken {
            want_logits,
            allow_eplb: false,
            result: &mut out,
        }
    } else {
        ChunkOut::None
    };
    run_chunk_slot(target, slot, chunk_ids, pos_start, mode)?;
    Ok(out)
}

pub(crate) fn decode_one_impl(
    target: &mut HybridMoeState,
    token_id: i32,
    pos: usize,
    want_logits: bool,
) -> Result<(i32, Option<Vec<f32>>), EngineError> {
    let mut out = (0i32, None);
    run_chunk_slot(
        target,
        0,
        &[token_id],
        pos,
        ChunkOut::LastToken {
            want_logits,
            allow_eplb: true,
            result: &mut out,
        },
    )?;
    Ok(out)
}

/// Executes one batched `M = B` decode step across `B` independent active sequence slots,
/// amortizing QKV, O-proj, and MoE weights across all `B` tokens while running per-slot
/// RoPE+KVWrite and GQA FlashDecoding on each slot's page table.
pub(crate) fn forward_batch_decode_impl(
    target: &mut HybridMoeState,
    slots: &[usize],
    tokens: &[i32],
    positions: &[usize],
    out_vals: &mut [f32],
    out_ids: &mut [i32],
) -> Result<(), EngineError> {
    let b = slots.len();
    if b == 0 || b > MAX_VERIFY_M || tokens.len() != b || positions.len() != b {
        return Err(EngineError::Runtime(format!(
            "HybridMoeTarget forward_batch_decode invalid batch b={b} (tokens={}, positions={})",
            tokens.len(),
            positions.len(),
        )));
    }
    let max_slots = target.kv.max_slots();
    for i in 0..b {
        if slots[i] >= max_slots || positions[i] >= target.max_ctx {
            return Err(EngineError::Runtime(format!(
                "HybridMoeTarget forward_batch_decode out of bounds slot={} (max={max_slots}) pos={} (max_ctx={})",
                slots[i], positions[i], target.max_ctx
            )));
        }
    }

    flush_pending_promotions(target)?;
    {
        let list = target.runtime.compute()?;
        for i in 0..b {
            target
                .kv
                .ensure_tokens_slot(slots[i], list, positions[i] + 1)?;
        }
    }
    stage_embed_rows(target, tokens)?;

    let (b_i32, hidden, q_dim_usize, kv_dim_usize, qkv_dim_usize) = (
        b as i32,
        target.cfg.hidden_size as i32,
        target.cfg.q_dim() as usize,
        target.cfg.kv_dim() as usize,
        target.cfg.qkv_dim() as usize,
    );
    let (q_dim, kv_dim, qkv_dim) = (
        q_dim_usize as i32,
        kv_dim_usize as i32,
        qkv_dim_usize as i32,
    );
    let (n_heads, n_kv, eps) = (
        target.cfg.num_attention_heads as i32,
        target.cfg.num_key_value_heads as i32,
        target.cfg.rms_norm_eps,
    );
    let is_q4 = target.kv.is_q4();

    for l in 0..(target.cfg.num_hidden_layers as usize) {
        let lw = target.layers[l];
        let kv_l = target.kv.layer(l)?;
        let (kp, ks, vp, vs) = (
            kv_l.k_pages_addr(),
            kv_l.k_scales_addr(),
            kv_l.v_pages_addr(),
            kv_l.v_scales_addr(),
        );
        let list = target.runtime.compute()?;
        xedeek_l0::MiscKernels::new(&target.catalog).rmsnorm(
            list,
            target.ws.d_residual.addr,
            lw.attn_norm.addr,
            target.ws.d_norm.addr,
            b_i32,
            hidden,
            eps,
            None,
            &[],
        )?;
        if lw.qkv_quant == WeightQuant::Nvfp4G16 {
            dispatch_qkv_nvfp4(
                &target.catalog,
                list,
                target.ws.d_norm.addr,
                lw.qkv_w.addr,
                lw.qkv_s.addr,
                lw.qkv_gs,
                target.ws.d_qkv.addr,
                b_i32,
                q_dim,
                kv_dim,
                hidden,
            )?;
        } else {
            dispatch_linear_f16(
                &target.catalog,
                list,
                lw.qkv_quant,
                target.ws.d_norm.addr,
                lw.qkv_w.addr,
                lw.qkv_s.addr,
                lw.qkv_gs[0],
                target.ws.d_qkv.addr,
                b_i32,
                qkv_dim,
                hidden,
            )?;
        }
        for i in 0..b {
            let pt_addr = target.kv.page_table_addr_slot(slots[i]);
            let qkv_row = target.ws.d_qkv.offset_bytes(i * qkv_dim_usize * 2).addr;
            let q_rot_row = target.ws.d_q_rot.offset_bytes(i * q_dim_usize * 2).addr;
            let attn_out_row = target.ws.d_attn_out.offset_bytes(i * q_dim_usize * 2).addr;
            let pos_i32 = positions[i] as i32;
            fused_qknorm_rope_kvwrite(
                &target.catalog,
                list,
                qkv_row,
                lw.q_norm.opt_addr(),
                lw.k_norm.opt_addr(),
                target.ws.d_rope_cos.addr,
                target.ws.d_rope_sin.addr,
                q_rot_row,
                kp,
                ks,
                vp,
                vs,
                pt_addr,
                1,
                pos_i32,
                None,
                n_heads,
                n_kv,
                eps,
                is_q4,
            )?;
            xedeek_l0::AttnKernels::new(&target.catalog).gqa_flash_decoding(
                list,
                q_rot_row,
                kp,
                ks,
                vp,
                vs,
                pt_addr,
                attn_out_row,
                1,
                pos_i32,
                None,
                n_heads,
                n_kv,
                0,
                is_q4,
                None,
                &[],
            )?;
        }
        dispatch_linear_residual(
            &target.catalog,
            list,
            lw.o_quant,
            target.ws.d_attn_out.addr,
            lw.o_w.addr,
            lw.o_s.addr,
            lw.o_gs,
            target.ws.d_residual.addr,
            b_i32,
            hidden,
            q_dim,
            Some(target.ws.d_residual.addr),
        )?;
        xedeek_l0::MiscKernels::new(&target.catalog).rmsnorm(
            list,
            target.ws.d_residual.addr,
            lw.mlp_norm.addr,
            target.ws.d_norm.addr,
            b_i32,
            hidden,
            eps,
            None,
            &[],
        )?;
        if b == 1 {
            run_moe_m1(target, l, true, false)?;
        } else {
            run_moe_verify_batch(target, l, b, false)?;
        }
    }

    let list = target.runtime.compute()?;
    xedeek_l0::MiscKernels::new(&target.catalog).rmsnorm(
        list,
        target.ws.d_residual.addr,
        target.d_final_norm.addr,
        target.ws.d_norm.addr,
        b_i32,
        hidden,
        eps,
        None,
        &[],
    )?;
    target.lm_head.forward_verify_topk64(
        &target.catalog,
        list,
        target.ws.d_norm.addr,
        b,
        out_vals,
        out_ids,
    )
}

pub(crate) fn verify_batch_impl(
    target: &mut HybridMoeState,
    tokens: &[i32],
    pos_start: usize,
    aux_layer_ids: &[u32],
    capture_aux: bool,
    out_topk_vals: &mut [f32],
    out_topk_ids: &mut [i32],
) -> Result<u64, EngineError> {
    let m = tokens.len();
    if !(1..=MAX_VERIFY_M).contains(&m) {
        return Err(EngineError::Runtime(format!(
            "HybridMoeTarget verify_batch_topk64 requires 1<=m<={MAX_VERIFY_M} (got {m})"
        )));
    }
    if capture_aux {
        let ctx = target.runtime.context().clone();
        target.aux.ensure_allocated(
            &ctx,
            MAX_VERIFY_M,
            aux_layer_ids,
            target.cfg.hidden_size as usize,
            target.cfg.num_hidden_layers as usize,
        )?;
    }
    target.last_verify_pos_start = pos_start;
    target.last_verify_m = m;
    target.last_verify_routes_pending = target.hot_cap < (target.cfg.num_experts as usize);

    run_chunk_slot(
        target,
        0,
        tokens,
        pos_start,
        ChunkOut::VerifyTopk64 {
            aux_layer_ids,
            capture_aux,
            out_vals: out_topk_vals,
            out_ids: out_topk_ids,
        },
    )?;
    Ok(target.aux.addr())
}

pub(crate) fn commit_verify_impl(
    target: &mut HybridMoeState,
    n_valid: usize,
) -> Result<(), EngineError> {
    if n_valid > target.last_verify_m {
        return Err(EngineError::Runtime(format!(
            "HybridMoeTarget commit_verify n_valid={n_valid} > last_verify_m={}",
            target.last_verify_m
        )));
    }
    target
        .kv
        .truncate_to_tokens(target.last_verify_pos_start + n_valid);
    commit_eplb_routes(target, n_valid)?;
    target.last_verify_m = n_valid;
    Ok(())
}

fn run_chunk_slot(
    target: &mut HybridMoeState,
    slot: usize,
    tokens: &[i32],
    pos_start: usize,
    mut out: ChunkOut<'_>,
) -> Result<(), EngineError> {
    let m = tokens.len();
    if m == 0 || m > target.max_chunk_m {
        return Err(EngineError::Runtime(format!(
            "HybridMoeTarget invalid chunk m={m}"
        )));
    }
    if slot >= target.kv.max_slots() || pos_start + m > target.max_ctx {
        return Err(EngineError::Runtime(format!(
            "HybridMoeTarget exceeded bounds: slot={slot} (max={}), {} + {m} > {}",
            target.kv.max_slots(),
            pos_start,
            target.max_ctx
        )));
    }

    flush_pending_promotions(target)?;
    {
        let list = target.runtime.compute()?;
        target.kv.ensure_tokens_slot(slot, list, pos_start + m)?;
    }
    stage_embed_rows(target, tokens)?;

    let (hidden, q_dim, kv_dim, qkv_dim) = (
        target.cfg.hidden_size as i32,
        target.cfg.q_dim() as i32,
        target.cfg.kv_dim() as i32,
        target.cfg.qkv_dim() as i32,
    );
    let (n_heads, n_kv, eps) = (
        target.cfg.num_attention_heads as i32,
        target.cfg.num_key_value_heads as i32,
        target.cfg.rms_norm_eps,
    );
    let is_q4 = target.kv.is_q4();
    let page_table = target.kv.page_table_addr_slot(slot);
    let (capture_aux, defer_residency, allow_eplb) = match &out {
        ChunkOut::VerifyTopk64 { capture_aux, .. } => (*capture_aux, true, false),
        ChunkOut::LastToken { allow_eplb, .. } => (false, false, *allow_eplb),
        ChunkOut::None => (false, false, false),
    };
    let m_i32 = m as i32;

    for l in 0..(target.cfg.num_hidden_layers as usize) {
        let lw = target.layers[l];
        let kv_l = target.kv.layer(l)?;
        let (kp, ks, vp, vs) = (
            kv_l.k_pages_addr(),
            kv_l.k_scales_addr(),
            kv_l.v_pages_addr(),
            kv_l.v_scales_addr(),
        );
        let list = target.runtime.compute()?;
        if capture_aux {
            target
                .aux
                .capture_layer(&target.catalog, list, l, target.ws.d_residual.addr, m_i32)?;
        }
        xedeek_l0::MiscKernels::new(&target.catalog).rmsnorm(
            list,
            target.ws.d_residual.addr,
            lw.attn_norm.addr,
            target.ws.d_norm.addr,
            m_i32,
            hidden,
            eps,
            None,
            &[],
        )?;
        if lw.qkv_quant == WeightQuant::Nvfp4G16 {
            dispatch_qkv_nvfp4_arena(
                &target.catalog,
                &mut target.ws.arena,
                list,
                target.ws.d_norm.addr,
                lw.qkv_w.addr,
                lw.qkv_s.addr,
                lw.qkv_gs,
                target.ws.d_qkv,
                (target.ws.d_qkv_planar.addr != 0).then_some(target.ws.d_qkv_planar),
                m_i32,
                q_dim,
                kv_dim,
                hidden,
            )?;
        } else {
            dispatch_linear_f16(
                &target.catalog,
                list,
                lw.qkv_quant,
                target.ws.d_norm.addr,
                lw.qkv_w.addr,
                lw.qkv_s.addr,
                lw.qkv_gs[0],
                target.ws.d_qkv.addr,
                m_i32,
                qkv_dim,
                hidden,
            )?;
        }
        fused_qknorm_rope_kvwrite(
            &target.catalog,
            list,
            target.ws.d_qkv.addr,
            lw.q_norm.opt_addr(),
            lw.k_norm.opt_addr(),
            target.ws.d_rope_cos.addr,
            target.ws.d_rope_sin.addr,
            target.ws.d_q_rot.addr,
            kp,
            ks,
            vp,
            vs,
            page_table,
            m_i32,
            pos_start as i32,
            None,
            n_heads,
            n_kv,
            eps,
            is_q4,
        )?;
        if m <= 8 {
            xedeek_l0::AttnKernels::new(&target.catalog).gqa_flash_decoding(
                list,
                target.ws.d_q_rot.addr,
                kp,
                ks,
                vp,
                vs,
                page_table,
                target.ws.d_attn_out.addr,
                m_i32,
                pos_start as i32,
                None,
                n_heads,
                n_kv,
                0,
                is_q4,
                None,
                &[],
            )?;
        } else {
            xedeek_l0::AttnKernels::new(&target.catalog).gqa_xmx_prefill_128(
                list,
                target.ws.d_q_rot.addr,
                kp,
                ks,
                vp,
                vs,
                page_table,
                target.ws.d_attn_out.addr,
                m_i32,
                pos_start as i32,
                n_heads,
                n_kv,
                is_q4,
                None,
                &[],
            )?;
        }
        dispatch_linear_residual(
            &target.catalog,
            list,
            lw.o_quant,
            target.ws.d_attn_out.addr,
            lw.o_w.addr,
            lw.o_s.addr,
            lw.o_gs,
            target.ws.d_residual.addr,
            m_i32,
            hidden,
            q_dim,
            Some(target.ws.d_residual.addr),
        )?;
        xedeek_l0::MiscKernels::new(&target.catalog).rmsnorm(
            list,
            target.ws.d_residual.addr,
            lw.mlp_norm.addr,
            target.ws.d_norm.addr,
            m_i32,
            hidden,
            eps,
            None,
            &[],
        )?;

        if m == 1 {
            run_moe_m1(target, l, allow_eplb, defer_residency)?;
        } else if m <= 8 {
            run_moe_verify_batch(target, l, m, defer_residency)?;
        } else {
            run_moe_prefill_chunk(target, l, m)?;
        }
    }

    match &mut out {
        ChunkOut::None => {
            target.runtime.compute()?.synchronize()?;
        }
        ChunkOut::LastToken {
            want_logits,
            result,
            ..
        } => {
            let last_off = (m - 1) * (hidden as usize) * 2;
            let list = target.runtime.compute()?;
            xedeek_l0::MiscKernels::new(&target.catalog).rmsnorm(
                list,
                target.ws.d_residual.offset_bytes(last_off).addr,
                target.d_final_norm.addr,
                target.ws.d_norm.addr,
                1,
                hidden,
                eps,
                None,
                &[],
            )?;
            **result = target.lm_head.forward_last_token(
                &target.catalog,
                list,
                target.ws.d_norm.addr,
                *want_logits,
            )?;
        }
        ChunkOut::VerifyTopk64 {
            aux_layer_ids,
            out_vals,
            out_ids,
            ..
        } => {
            let _ = aux_layer_ids;
            let list = target.runtime.compute()?;
            xedeek_l0::MiscKernels::new(&target.catalog).rmsnorm(
                list,
                target.ws.d_residual.addr,
                target.d_final_norm.addr,
                target.ws.d_norm.addr,
                m_i32,
                hidden,
                eps,
                None,
                &[],
            )?;
            target.lm_head.forward_verify_topk64(
                &target.catalog,
                list,
                target.ws.d_norm.addr,
                m,
                out_vals,
                out_ids,
            )?;
        }
    }
    Ok(())
}

fn stage_embed_rows(target: &mut HybridMoeState, tokens: &[i32]) -> Result<(), EngineError> {
    let hidden = target.cfg.hidden_size as usize;
    let row_b = hidden * 2;
    let vmax = target.cfg.vocab_size.saturating_sub(1) as i32;
    let raw = target.embed_tokens_f16.as_slice();
    let dst = target.ws.h_embed_stage.as_bytes_mut();
    for (ti, &tok) in tokens.iter().enumerate() {
        let off = (tok.clamp(0, vmax) as usize) * row_b;
        let end = off
            .checked_add(row_b)
            .filter(|&e| e <= raw.len())
            .ok_or_else(|| EngineError::Runtime("embed row slice out of bounds".into()))?;
        dst[ti * row_b..(ti + 1) * row_b].copy_from_slice(&raw[off..end]);
    }
    let list = target.runtime.compute()?;
    target.ws.d_residual.copy_h2d(
        &mut target.ws.arena,
        list,
        &target.ws.h_embed_stage,
        0,
        tokens.len() * row_b,
        None,
        &[],
    )?;
    Ok(())
}
