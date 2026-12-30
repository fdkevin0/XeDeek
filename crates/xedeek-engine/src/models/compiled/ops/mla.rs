//! Stateless Multi-Head Latent Attention (`MLA`), `noaux_tc` router, and separate-`gate`/`up`
//! SwiGLU MLP dispatchers for [`super::super::CompiledEngine`].

use xedeek_gpu::{
    ComputeSink, DenseQuantGateUpArgs, DenseQuantKernels, MlaAbsorbedDecodeParams,
    MlaFlashPrefillParams, MlaKernels, MlaRopeKvWriteParams, MlaRouterNoAuxTcParams,
    Q8GateUpSiluParams, W4a16Kernels, W4a16LinearSplitArgs,
};

use crate::causal_target::DevSlice;
use crate::linear_dispatch::{dense_quant_format, LinearWeight, WeightQuant};
use crate::models::causal::rmsnorm_f16_typed;
use crate::telemetry::op_profiler::{OP_TAG_MLA_ATTN, OP_TAG_NORM_RESIDUAL};
use crate::EngineError;

use super::super::{
    args, pod, ws_slot, CompiledDispatchCtx, MlaAttnWeights, MoeLayerWeights, SeparateMlpWeights,
    TokenMixerWeights, WsSlot, MLA_KV_LORA_RANK, MLA_MAX_SPLITS, MLA_ROPE_DIM,
};

fn lin<S: ComputeSink + ?Sized>(
    ctx: &mut CompiledDispatchCtx<'_>,
    sink: &mut S,
    w: &LinearWeight,
    (x, y, res): (DevSlice, DevSlice, bool),
    m: i32,
) -> Result<(), EngineError> {
    let io = (x, y, res.then_some(y));
    Ok(w.linear_f16_residual(ctx.catalog, sink, ctx.weight_arena, ctx.ws_arena, io, m)?)
}

fn dispatch_unabsorbed_prefill<S: ComputeSink + ?Sized>(
    ctx: &mut CompiledDispatchCtx<'_>,
    sink: &mut S,
    mw: &MlaAttnWeights,
    (visit, slot, pos, m): (u16, usize, usize, usize),
) -> Result<(), EngineError> {
    let (ws, mx) = (*ctx.ws, &ctx.cfg.mixer);
    let kv = ctx.kv.resolve_mla3(ctx.state_arena, visit as usize, slot)?;
    let (nh, dn, dv) = (
        ctx.cfg.num_attention_heads as i32,
        mx.qk_nope_head_dim as i32,
        mx.v_head_dim as i32,
    );
    let (kv_tot, hu, kvl) = (pos + m, nh as usize, MLA_KV_LORA_RANK);
    let ml_b = (m * hu * 4).next_multiple_of(256);
    let slab_kv = ((ctx.prefill_chunk_m * hu * kvl) / (hu * (dn + dv) as usize))
        .min((hu * MLA_MAX_SPLITS * kvl * 4).saturating_sub(2 * ml_b) / (kvl * 2))
        .min(ctx.prefill_chunk_m)
        .max(1);
    let state_m = ws.d_mla_part_o.addr() + (slab_kv * kvl * 2).next_multiple_of(256) as u64;
    let (state_l, scale) = (state_m + ml_b as u64, ctx.cfg.mla_softmax_scale());
    let (mla, mut ks) = (MlaKernels::new(ctx.catalog), 0usize);
    while ks < kv_tot {
        if ks > 0 {
            sink.append_barrier()?;
        }
        let sl = (kv_tot - ks).min(slab_kv);
        let (c0, c1, po) = (kv[0].addr(), kv[1].addr(), ws.d_mla_part_o.addr());
        mla.dequant_c_kv(sink, c0, c1, po, ks as i32, sl as i32, None, &[])?;
        sink.append_barrier()?;
        let io = (ws.d_mla_part_o, ws.d_mla_q_abs, false);
        lin(ctx, sink, &mw.kv_b_proj, io, sl as i32)?;
        sink.append_barrier()?;
        let p = pod!(MlaFlashPrefillParams; q_b = ws.d_mla_q_b.addr(), kv_b = ws.d_mla_q_abs.addr(), k_pe_f16 = kv[2].addr(),
            state_o = ws.d_mla_o_latent.addr(), state_m = state_m, state_l = state_l, out = ws.d_attn_out.addr(),
            m = m as i32, pos_start = pos as i32, n_heads = nh, d_nope = dn, kv_slab_start = ks as i32,
            slab_len = sl as i32, is_last_slab = i32::from(ks + sl >= kv_tot), softmax_scale = scale);
        mla.unabsorbed_flash_prefill_slab(sink, &p, dv, None, &[])?;
        ks += sl;
    }
    Ok(())
}

fn dispatch_absorbed_attn<S: ComputeSink + ?Sized>(
    ctx: &CompiledDispatchCtx<'_>,
    sink: &mut S,
    mw: &MlaAttnWeights,
    visit: u16,
) -> Result<(), EngineError> {
    let (m, ws, mx, mla) = (
        ctx.batch.m(),
        *ctx.ws,
        &ctx.cfg.mixer,
        MlaKernels::new(ctx.catalog),
    );
    let (nh, dn, dv) = (
        ctx.cfg.num_attention_heads as i32,
        mx.qk_nope_head_dim as i32,
        mx.v_head_dim as i32,
    );
    let scale = ctx.cfg.mla_softmax_scale();
    let (qb, uq, us, qa) = (
        ws.d_mla_q_b.addr(),
        mw.w_uk_t_q8.addr(),
        mw.w_uk_t_sc.addr(),
        ws.d_mla_q_abs.addr(),
    );
    mla.absorb_q(sink, qb, uq, us, qa, m as i32, nh, dn, None, &[])?;
    sink.append_barrier()?;
    if m <= 8 {
        let (iters, per_m) = ctx.batch.iters_per_m();
        let qb_r = (nh as usize) * (dn as usize + MLA_ROPE_DIM) * 2;
        let qa_r = (nh as usize) * MLA_KV_LORA_RANK * 2;
        for i in 0..iters {
            if i > 0 {
                sink.append_barrier()?;
            }
            let (slot, pos) = ctx.batch.slot_pos_at(i);
            let kv = ctx.kv.resolve_mla3(ctx.state_arena, visit as usize, slot)?;
            let eff = ctx
                .sparse_overrides
                .get(visit as usize, slot)
                .map_or(pos, |o| o.sparse_pos as usize);
            let p = pod!(MlaAbsorbedDecodeParams;
                q_abs = ws.d_mla_q_abs.offset_bytes(i * qa_r).addr(), q_b = ws.d_mla_q_b.offset_bytes(i * qb_r).addr(),
                c_kv_i8 = kv[0].addr(), c_kv_sc = kv[1].addr(), k_pe_f16 = kv[2].addr(),
                o_latent = ws.d_mla_o_latent.offset_bytes(i * qa_r).addr(), part_o = ws.d_mla_part_o.addr(),
                part_m = ws.d_mla_part_m.addr(), part_l = ws.d_mla_part_l.addr(), n_heads = nh, pos_start = eff as i32,
                num_splits = MlaKernels::choose_num_splits(eff + per_m as usize, per_m as usize), d_nope = dn, softmax_scale = scale);
            mla.absorbed_decode(sink, &p, per_m, None, &[])?;
        }
    } else {
        let (slot, pos) = ctx.batch.slot_pos_at(0);
        let kv = ctx.kv.resolve_mla3(ctx.state_arena, visit as usize, slot)?;
        let p = pod!(MlaFlashPrefillParams; q_abs = qa, q_b = qb, c_kv_i8 = kv[0].addr(), c_kv_sc = kv[1].addr(),
            k_pe_f16 = kv[2].addr(), out = ws.d_mla_o_latent.addr(), m = m as i32, pos_start = pos as i32,
            n_heads = nh, d_nope = dn, softmax_scale = scale);
        mla.flash_prefill(sink, &p, None, &[])?;
    }
    sink.append_barrier()?;
    let (ol, kw, ks, oh) = (
        ws.d_mla_o_latent.addr(),
        mw.kv_b_proj.w.addr(),
        mw.kv_b_proj.s.addr(),
        ws.d_attn_out.addr(),
    );
    let q8 = mw.kv_b_proj.quant == WeightQuant::Q8G128;
    Ok(mla.expand_v(sink, ol, kw, ks, oh, m as i32, nh, dn, dv, q8, None, &[])?)
}

pub(crate) fn dispatch_mla_attention<S: ComputeSink + ?Sized>(
    ctx: &mut CompiledDispatchCtx<'_>,
    sink: &mut S,
    (layer, visit, src, acc): (u16, u16, WsSlot, WsSlot),
) -> Result<(), EngineError> {
    let TokenMixerWeights::Mla(mw) = ctx.layers[layer as usize].token_mixer else {
        return Err(EngineError::Runtime(format!("layer {layer} missing MLA")));
    };
    let (ws, m) = (*ctx.ws, ctx.batch.m());
    let (mi, d_src, d_acc) = (m as i32, ws_slot(&ws, src), ws_slot(&ws, acc));
    let (h, q_l, nh) = (
        ctx.cfg.hidden_size as i32,
        ctx.cfg.mixer.q_lora_rank as i32,
        ctx.cfg.num_attention_heads as i32,
    );
    let (dn, dv) = (
        ctx.cfg.mixer.qk_nope_head_dim as i32,
        ctx.cfg.mixer.v_head_dim as i32,
    );
    sink.set_profile_tag(OP_TAG_MLA_ATTN);
    if m <= 8 && mw.qkv_a_fused {
        let a = args!(W4a16LinearSplitArgs; x: d_src.addr(), qweight: mw.q_a_proj.w.addr(), scales: mw.q_a_proj.s.addr(),
            y0: ws.d_mla_q_a.addr(), n0: q_l, y1: ws.d_mla_kv_a.addr(), n1: (MLA_KV_LORA_RANK + MLA_ROPE_DIM) as i32, y2: 0, n2: 0, m: mi, k: h);
        W4a16Kernels::new(ctx.catalog).w4a16_linear_split(sink, &a, None, &[])?;
    } else {
        lin(ctx, sink, &mw.q_a_proj, (d_src, ws.d_mla_q_a, false), mi)?;
        lin(ctx, sink, &mw.kv_a_proj, (d_src, ws.d_mla_kv_a, false), mi)?;
    }
    sink.append_barrier()?;
    sink.set_profile_tag(OP_TAG_NORM_RESIDUAL);
    let (cat, wsa, wa, eps) = (
        ctx.catalog,
        &mut *ctx.ws_arena,
        &*ctx.weight_arena,
        ctx.cfg.rms_norm_eps,
    );
    rmsnorm_f16_typed(
        cat,
        sink,
        wsa,
        wa,
        ws.d_mla_q_a,
        mw.q_a_norm,
        ws.d_mla_q_a_norm,
        mi,
        q_l,
        eps,
    )?;
    sink.append_barrier()?;
    sink.set_profile_tag(OP_TAG_MLA_ATTN);
    lin(
        ctx,
        sink,
        &mw.q_b_proj,
        (ws.d_mla_q_a_norm, ws.d_mla_q_b, false),
        mi,
    )?;
    sink.append_barrier()?;
    let (iters, per_m) = ctx.batch.iters_per_m();
    let kva_r = (MLA_KV_LORA_RANK + MLA_ROPE_DIM) * 2;
    let qb_r = (nh as usize) * (dn as usize + MLA_ROPE_DIM) * 2;
    for i in 0..iters {
        let (slot, pos) = ctx.batch.slot_pos_at(i);
        let kv = ctx.kv.resolve_mla3(ctx.state_arena, visit as usize, slot)?;
        let (cos_a, sin_a) = ctx.addrs.rope_addrs_for_slot(slot);
        let p = pod!(MlaRopeKvWriteParams; kv_a = ws.d_mla_kv_a.offset_bytes(i * kva_r).addr(), kv_a_norm_w = mw.kv_a_norm.addr(),
            q_b = ws.d_mla_q_b.offset_bytes(i * qb_r).addr(), rope_cos = cos_a, rope_sin = sin_a,
            c_kv_i8 = kv[0].addr(), c_kv_sc = kv[1].addr(), k_pe_f16 = kv[2].addr(), pos_start = pos as i32,
            n_heads = nh, d_nope = dn, rope_interleave = i32::from(ctx.cfg.mixer.rope_interleave), eps = ctx.cfg.rms_norm_eps);
        MlaKernels::new(ctx.catalog).rope_kv_write(sink, &p, per_m, None, &[])?;
    }
    sink.append_barrier()?;
    if m > 8 && ((dn == 192 && dv == 256) || (dn == 128 && dv == 128)) {
        let (slot, pos) = ctx.batch.slot_pos_at(0);
        dispatch_unabsorbed_prefill(ctx, sink, &mw, (visit, slot, pos, m))?;
    } else {
        dispatch_absorbed_attn(ctx, sink, &mw, visit)?;
    }
    sink.append_barrier()?;
    lin(ctx, sink, &mw.o_proj, (ws.d_attn_out, d_acc, true), mi)
}

pub(crate) fn dispatch_separate_mlp_accum<S: ComputeSink + ?Sized>(
    ctx: &mut CompiledDispatchCtx<'_>,
    sink: &mut S,
    mlp: &SeparateMlpWeights,
    (src, acc): (WsSlot, WsSlot),
) -> Result<(), EngineError> {
    let (ws, m) = (*ctx.ws, ctx.batch.m() as i32);
    let (d_src, d_acc, inter) = (ws_slot(&ws, src), ws_slot(&ws, acc), mlp.gate.out_features);
    if m <= 8 && mlp.gate.quant == WeightQuant::Q8G128 && mlp.up.quant == WeightQuant::Q8G128 {
        let a = pod!(Q8GateUpSiluParams; x = d_src.addr(), gate_qw = mlp.gate.w.addr(), gate_sc = mlp.gate.s.addr(),
            up_qw = mlp.up.w.addr(), up_sc = mlp.up.s.addr(), out = ws.d_moe_mid.addr(), m = m, inter_features = inter, in_features = mlp.gate.in_features);
        W4a16Kernels::new(ctx.catalog).q8_g128_gate_up_silu_f16(sink, &a, None, &[])?;
    } else if let Some(format) = (m <= 8 && mlp.gate.quant == mlp.up.quant)
        .then(|| dense_quant_format(mlp.gate.quant))
        .flatten()
    {
        let a = args!(DenseQuantGateUpArgs; x: d_src.addr(),
            gate_qw: mlp.gate.w.addr(), gate_sc: mlp.gate.s.addr(),
            up_qw: mlp.up.w.addr(), up_sc: mlp.up.s.addr(),
            y: ws.d_moe_mid.addr(), m: m, inter: inter, hidden: mlp.gate.in_features);
        DenseQuantKernels::new(ctx.catalog).gate_up_silu(sink, format, &a, None, &[])?;
    } else {
        lin(ctx, sink, &mlp.gate, (d_src, ws.d_moe_mid, false), m)?;
        lin(ctx, sink, &mlp.up, (d_src, ws.d_mla_mlp_up, false), m)?;
        sink.append_barrier()?;
        let (g, u) = (ws.d_moe_mid.addr(), ws.d_mla_mlp_up.addr());
        MlaKernels::new(ctx.catalog).silu_mul_f16(sink, g, u, g, m, inter, None, &[])?;
    }
    sink.append_barrier()?;
    lin(ctx, sink, &mlp.down, (ws.d_moe_mid, d_acc, true), m)
}

pub(crate) fn dispatch_router_noaux_tc<S: ComputeSink + ?Sized>(
    ctx: &CompiledDispatchCtx<'_>,
    sink: &mut S,
    mw: &MoeLayerWeights,
    d_norm: DevSlice,
) -> Result<(), EngineError> {
    let (m, moe) = (ctx.batch.m(), &ctx.cfg.moe);
    let a = pod!(MlaRouterNoAuxTcParams; x = d_norm.addr(), gate_w = mw.router_w.addr(), e_bias = mw.router_bias.opt_addr().unwrap_or(0),
        out_ids = ctx.ws.d_router_ids.addr(), out_wts = ctx.ws.d_router_wts.addr(), out_keff = ctx.ws.d_router_keff.addr(),
        m = m as i32, hidden = ctx.cfg.hidden_size as i32, num_experts = moe.num_experts as i32, top_k = moe.num_experts_per_tok as i32,
        n_group = moe.n_group as i32, topk_group = moe.topk_group as i32, norm_topk_prob = u32::from(moe.norm_topk_prob),
        routed_scaling_factor = moe.routed_scaling_factor);
    let mla = MlaKernels::new(ctx.catalog);
    if m == 1 {
        Ok(mla.router_noaux_tc_m1(sink, &a, ctx.ws.d_mlp_out.addr(), None, &[])?)
    } else {
        Ok(mla.router_noaux_tc(sink, &a, None, &[])?)
    }
}
