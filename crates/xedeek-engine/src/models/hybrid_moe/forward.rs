//! Unified forward execution (`prefill`, `decode_one`, `verify_batch_topk64`,
//! `forward_batch_decode`, `commit_verify`) for [`HybridMoeState`].

use xedeek_l0::MiscKernels;

use crate::causal_target::MAX_VERIFY_M;
use crate::flash_next::prep::budget::PREFILL_CHUNK_M;
use crate::hybrid_moe::loader::HybridMoeState;
use crate::kernels::{moe_router_512_topk, moe_router_512_topk_prefill};
use crate::models::causal::{
    commit_paged_verify, dispatch_paged_gqa_128, finalize_last_token_lm_head,
    finalize_verify_topk64, run_prefill_chunks, validate_batch_decode, PagedAttnSlots,
};
use crate::models::loader::stage_embed_to_dev;
use crate::EngineError;

#[derive(Clone, Copy)]
enum AttnMode<'a> {
    Single {
        slot: usize,
        pos_start: usize,
        capture_aux: bool,
        allow_eplb: bool,
        defer_residency: bool,
    },
    Multi {
        slots: &'a [usize],
        positions: &'a [usize],
    },
}

pub(crate) fn prefill_impl(
    target: &mut HybridMoeState,
    prompt_ids: &[i32],
    pos_start: usize,
    compute_last: bool,
    want_logits: bool,
) -> Result<(i32, Option<Vec<f32>>), EngineError> {
    let (max_ctx, chunk_m) = (target.max_ctx, target.max_chunk_m);
    run_prefill_chunks(
        "HybridMoeTarget",
        prompt_ids,
        pos_start,
        max_ctx,
        chunk_m,
        compute_last,
        want_logits,
        |chunk, pos, comp_last, logits| {
            prefill_chunk_slot_impl(target, 0, chunk, pos, comp_last, logits)
        },
    )
}

pub(crate) fn prefill_chunk_slot_impl(
    target: &mut HybridMoeState,
    slot: usize,
    chunk_ids: &[i32],
    pos_start: usize,
    compute_last: bool,
    want_logits: bool,
) -> Result<(i32, Option<Vec<f32>>), EngineError> {
    run_chunk_for_last(
        target,
        slot,
        chunk_ids,
        pos_start,
        compute_last,
        want_logits,
        false,
    )
}

pub(crate) fn decode_one_impl(
    target: &mut HybridMoeState,
    token_id: i32,
    pos: usize,
    want_logits: bool,
) -> Result<(i32, Option<Vec<f32>>), EngineError> {
    run_chunk_for_last(target, 0, &[token_id], pos, true, want_logits, true)
}

fn run_chunk_for_last(
    target: &mut HybridMoeState,
    slot: usize,
    tokens: &[i32],
    pos_start: usize,
    compute_last: bool,
    want_logits: bool,
    allow_eplb: bool,
) -> Result<(i32, Option<Vec<f32>>), EngineError> {
    let m = tokens.len();
    if m == 0
        || m > target.max_chunk_m
        || slot >= target.kv.max_slots()
        || pos_start + m > target.max_ctx
    {
        return Err(EngineError::Runtime(format!(
            "HybridMoeTarget invalid chunk slot={slot} m={m} pos={pos_start}"
        )));
    }
    target.moe_exec.flush_and_save(None)?;
    {
        let list = target.runtime.compute()?;
        target.kv.ensure_tokens_slot(slot, list, pos_start + m)?;
        stage_embed_to_dev(
            &target.embed_tokens_f16,
            target.cfg.vocab_size,
            target.cfg.hidden_size as usize,
            tokens,
            &mut target.ws.h_embed_stage,
            &mut target.ws.arena,
            list,
            target.ws.d_residual,
        )?;
    }
    run_layers(
        target,
        m,
        AttnMode::Single {
            slot,
            pos_start,
            capture_aux: false,
            allow_eplb,
            defer_residency: false,
        },
    )?;
    if !compute_last {
        target.runtime.compute()?.synchronize()?;
        return Ok((0, None));
    }
    let list = target.runtime.compute()?;
    finalize_last_token_lm_head(
        &target.catalog,
        list,
        target.ws.d_residual,
        target.d_final_norm,
        target.ws.d_norm,
        &mut target.lm_head,
        m,
        target.cfg.hidden_size as usize,
        target.cfg.rms_norm_eps,
        want_logits,
    )
}

/// Executes one batched `M = B` decode step across `B` independent active sequence slots.
pub(crate) fn forward_batch_decode_impl(
    target: &mut HybridMoeState,
    slots: &[usize],
    tokens: &[i32],
    positions: &[usize],
    out_vals: &mut [f32],
    out_ids: &mut [i32],
) -> Result<(), EngineError> {
    let b = validate_batch_decode(
        "HybridMoeTarget",
        slots,
        tokens,
        positions,
        target.kv.max_slots().min(MAX_VERIFY_M),
        target.max_ctx,
    )?;
    target.moe_exec.flush_and_save(None)?;
    {
        let list = target.runtime.compute()?;
        for i in 0..b {
            target
                .kv
                .ensure_tokens_slot(slots[i], list, positions[i] + 1)?;
        }
        stage_embed_to_dev(
            &target.embed_tokens_f16,
            target.cfg.vocab_size,
            target.cfg.hidden_size as usize,
            tokens,
            &mut target.ws.h_embed_stage,
            &mut target.ws.arena,
            list,
            target.ws.d_residual,
        )?;
    }
    run_layers(target, b, AttnMode::Multi { slots, positions })?;
    let list = target.runtime.compute()?;
    finalize_verify_topk64(
        &target.catalog,
        list,
        target.ws.d_residual,
        target.d_final_norm,
        target.ws.d_norm,
        &mut target.lm_head,
        b,
        target.cfg.hidden_size as usize,
        target.cfg.rms_norm_eps,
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
    if !(1..=MAX_VERIFY_M).contains(&m) || pos_start + m > target.max_ctx {
        return Err(EngineError::Runtime(format!(
            "HybridMoeTarget verify_batch_topk64 invalid m={m} pos={pos_start}"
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
    target.moe_exec.flush_and_save(None)?;
    {
        let list = target.runtime.compute()?;
        target.kv.ensure_tokens_slot(0, list, pos_start + m)?;
        stage_embed_to_dev(
            &target.embed_tokens_f16,
            target.cfg.vocab_size,
            target.cfg.hidden_size as usize,
            tokens,
            &mut target.ws.h_embed_stage,
            &mut target.ws.arena,
            list,
            target.ws.d_residual,
        )?;
    }
    target.last_verify_pos_start = pos_start;
    target.last_verify_m = m;

    run_layers(
        target,
        m,
        AttnMode::Single {
            slot: 0,
            pos_start,
            capture_aux,
            allow_eplb: false,
            defer_residency: true,
        },
    )?;
    let list = target.runtime.compute()?;
    finalize_verify_topk64(
        &target.catalog,
        list,
        target.ws.d_residual,
        target.d_final_norm,
        target.ws.d_norm,
        &mut target.lm_head,
        m,
        target.cfg.hidden_size as usize,
        target.cfg.rms_norm_eps,
        out_topk_vals,
        out_topk_ids,
    )?;
    Ok(target.aux.addr())
}

pub(crate) fn commit_verify_impl(
    target: &mut HybridMoeState,
    n_valid: usize,
) -> Result<(), EngineError> {
    commit_paged_verify(
        &mut target.kv,
        target.last_verify_pos_start,
        &mut target.last_verify_m,
        n_valid,
    )?;
    let layers = &target.layers;
    target.moe_exec.commit_verify_routes(
        n_valid,
        &mut target.weight_arena,
        &mut target.runtime,
        |l| layers[l].hot,
    )
}

fn run_layers(
    target: &mut HybridMoeState,
    m: usize,
    mode: AttnMode<'_>,
) -> Result<(), EngineError> {
    let (hidden, q_dim, kv_dim, eps) = (
        target.cfg.hidden_size as i32,
        target.cfg.q_dim() as i32,
        target.cfg.kv_dim() as i32,
        target.cfg.rms_norm_eps,
    );
    let (num_e, top_k) = (
        target.cfg.num_experts as i32,
        target.cfg.num_experts_per_tok as usize,
    );
    let m_i32 = m as i32;
    let (capture_aux, allow_eplb, defer_residency, attn_slots) = match mode {
        AttnMode::Single {
            slot,
            pos_start,
            capture_aux,
            allow_eplb,
            defer_residency,
        } => (
            capture_aux,
            allow_eplb,
            defer_residency,
            PagedAttnSlots::Single { slot, pos_start },
        ),
        AttnMode::Multi { slots, positions } => (
            false,
            m == 1,
            false,
            PagedAttnSlots::Multi { slots, positions },
        ),
    };

    for l in 0..target.layers.len() {
        let lw = target.layers[l];
        {
            let list = target.runtime.compute()?;
            if capture_aux {
                target.aux.capture_layer(
                    &target.catalog,
                    list,
                    l,
                    target.ws.d_residual.addr,
                    m_i32,
                )?;
            }
            MiscKernels::new(&target.catalog).rmsnorm(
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
            lw.qkv.dispatch_arena(
                &target.catalog,
                &mut target.ws.arena,
                list,
                target.ws.d_norm.addr,
                target.ws.d_qkv,
                target.ws.d_qkv_planar,
                m_i32,
                q_dim,
                kv_dim,
                hidden,
            )?;
            dispatch_paged_gqa_128(
                &target.catalog,
                list,
                &target.kv,
                l,
                &target.cfg,
                lw.q_norm.opt_addr(),
                lw.k_norm.opt_addr(),
                target.ws.d_rope_cos.addr,
                target.ws.d_rope_sin.addr,
                target.ws.d_qkv,
                target.ws.d_q_rot,
                target.ws.d_attn_out,
                m,
                attn_slots,
            )?;

            lw.o_proj.linear_f16_residual(
                &target.catalog,
                list,
                target.ws.d_attn_out.addr,
                target.ws.d_residual.addr,
                m_i32,
                Some(target.ws.d_residual.addr),
            )?;
            MiscKernels::new(&target.catalog).rmsnorm(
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
            dispatch_router(
                target,
                lw.router_w.addr,
                lw.router_bias.opt_addr(),
                m,
                num_e,
                hidden,
                top_k,
            )?;
        }

        target.total_layer_tokens += m as u64;
        target.moe_exec.exec_routed(
            l,
            m,
            lw.hot,
            &target.ws.moe,
            &mut target.weight_arena,
            &mut target.ws.arena,
            &mut target.runtime,
            &target.catalog,
            target.ws.d_norm,
            target.ws.d_residual.addr,
            allow_eplb,
            defer_residency,
        )?;
    }
    Ok(())
}

fn dispatch_router(
    target: &mut HybridMoeState,
    router_w: u64,
    router_bias: Option<u64>,
    m: usize,
    num_e: i32,
    hidden: i32,
    top_k: usize,
) -> Result<(), EngineError> {
    let list = target.runtime.compute()?;
    let sc = target.ws.moe;
    if m > 8 && m <= PREFILL_CHUNK_M {
        moe_router_512_topk_prefill(
            &target.catalog,
            list,
            target.ws.d_norm.addr,
            router_w,
            router_bias,
            target.ws.d_router_logits.addr,
            sc.d_router_ids.addr,
            sc.d_router_wts.addr,
            Some(sc.d_router_keff.addr),
            num_e,
            hidden,
            top_k as i32,
            target.cfg.router_use_sigmoid,
            target.cfg.norm_topk_prob,
            target.cfg.route_scale,
            target.moe_top_p,
            target.moe_min_k,
            None,
            None,
            None,
            m as i32,
            false,
        )?;
        return Ok(());
    }
    let mut off = 0usize;
    while off < m {
        let sub_m = (m - off).min(8);
        moe_router_512_topk(
            &target.catalog,
            list,
            target
                .ws
                .d_norm
                .offset_bytes(off * (hidden as usize) * 2)
                .addr,
            router_w,
            router_bias,
            target.ws.d_router_logits.addr,
            sc.d_router_ids.offset_bytes(off * top_k * 4).addr,
            sc.d_router_wts.offset_bytes(off * top_k * 4).addr,
            Some(sc.d_router_keff.offset_bytes(off * 4).addr),
            num_e,
            hidden,
            top_k as i32,
            target.cfg.router_use_sigmoid,
            target.cfg.norm_topk_prob,
            target.cfg.route_scale,
            target.moe_top_p,
            target.moe_min_k,
            None,
            None,
            None,
            sub_m as i32,
            false,
        )?;
        off += sub_m;
    }
    Ok(())
}
