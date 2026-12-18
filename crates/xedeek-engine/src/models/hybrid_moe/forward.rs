//! Unified forward execution (`prefill`, `decode_one`, `verify_batch_topk64`,
//! `forward_batch_decode`, `commit_verify`) for [`HybridMoeState`].

use crate::causal_target::MAX_VERIFY_M;
use crate::flash_next::prep::budget::PREFILL_CHUNK_M;
use crate::hybrid_moe::loader::HybridMoeState;
use crate::kernels::{moe_router_512_topk_prefill, moe_router_512_topk_with_hot_pack};
use crate::models::causal::{
    commit_paged_verify, dispatch_paged_gqa_128_block, rmsnorm_f16, run_paged_batch_decode,
    run_paged_chunk_slot, run_paged_verify_batch, run_prefill_chunks, Gqa128Layer, Gqa128Scratch,
    PagedAttnSlots, PagedForwardTarget, PagedIo,
};
use crate::EngineError;

impl PagedForwardTarget for HybridMoeState {
    fn paged_io(&mut self) -> PagedIo<'_> {
        PagedIo {
            runtime: &mut self.runtime,
            catalog: &self.catalog,
            cfg: &self.cfg,
            kv: &mut self.kv,
            embed_tokens_f16: &self.embed_tokens_f16,
            h_embed_stage: &mut self.ws.h_embed_stage,
            ws_arena: &mut self.ws.arena,
            d_residual: self.ws.d_residual,
            final_norm: self.d_final_norm,
            d_norm: self.ws.d_norm,
            lm_head: &mut self.lm_head,
            aux: &mut self.aux,
        }
    }
}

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
    target.moe_exec.flush_and_save(None)?;
    let (max_ctx, max_chunk_m) = (target.max_ctx, target.max_chunk_m);
    run_paged_chunk_slot(
        target,
        "HybridMoeTarget",
        slot,
        tokens,
        pos_start,
        max_ctx,
        max_chunk_m,
        compute_last,
        want_logits,
        |st, m| {
            run_layers(
                st,
                m,
                AttnMode::Single {
                    slot,
                    pos_start,
                    capture_aux: false,
                    allow_eplb,
                    defer_residency: false,
                },
            )
        },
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
    target.moe_exec.flush_and_save(None)?;
    let (max_slots, max_ctx) = (target.kv.max_slots().min(MAX_VERIFY_M), target.max_ctx);
    run_paged_batch_decode(
        target,
        "HybridMoeTarget",
        slots,
        tokens,
        positions,
        max_slots,
        max_ctx,
        out_vals,
        out_ids,
        |st, b| run_layers(st, b, AttnMode::Multi { slots, positions }),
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
    let (max_ctx, aux_cap) = (target.max_ctx, target.cfg.num_hidden_layers as usize);
    run_paged_verify_batch(
        target,
        "HybridMoeTarget",
        tokens,
        pos_start,
        max_ctx,
        aux_cap,
        aux_layer_ids,
        capture_aux,
        out_topk_vals,
        out_topk_ids,
        |st| {
            st.moe_exec.flush_and_save(None)?;
            st.last_verify_pos_start = pos_start;
            st.last_verify_m = tokens.len();
            Ok(())
        },
        |st, m| {
            run_layers(
                st,
                m,
                AttnMode::Single {
                    slot: 0,
                    pos_start,
                    capture_aux,
                    allow_eplb: false,
                    defer_residency: true,
                },
            )
        },
    )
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
    let (hidden, eps) = (target.cfg.hidden_size as i32, target.cfg.rms_norm_eps);
    let (num_e, top_k) = (
        target.cfg.num_experts as i32,
        target.cfg.num_experts_per_tok as usize,
    );
    let m_i32 = m as i32;
    let gqa_ws = Gqa128Scratch {
        d_residual: target.ws.d_residual,
        d_norm: target.ws.d_norm,
        d_qkv: target.ws.d_qkv,
        d_qkv_planar: target.ws.d_qkv_planar,
        d_q_rot: target.ws.d_q_rot,
        d_attn_out: target.ws.d_attn_out,
        cos_addr: target.ws.d_rope_cos.addr,
        sin_addr: target.ws.d_rope_sin.addr,
    };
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
            dispatch_paged_gqa_128_block(
                &target.catalog,
                &mut target.ws.arena,
                list,
                &target.kv,
                l,
                &target.cfg,
                Gqa128Layer {
                    attn_norm: lw.attn_norm,
                    qkv: &lw.qkv,
                    q_norm: lw.q_norm.opt_addr(),
                    k_norm: lw.k_norm.opt_addr(),
                    o_proj: &lw.o_proj,
                },
                gqa_ws,
                m,
                attn_slots,
            )?;
            rmsnorm_f16(
                &target.catalog,
                list,
                target.ws.d_residual.addr,
                lw.mlp_norm.addr,
                target.ws.d_norm.addr,
                m_i32,
                hidden,
                eps,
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
        moe_router_512_topk_with_hot_pack(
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
            None,
            None,
            None,
            None,
        )?;
        off += sub_m;
    }
    Ok(())
}
