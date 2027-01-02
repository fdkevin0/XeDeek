//! Stateless GQA attention primitive dispatchers covering `head_dim ∈ {64, 128, 256}`,
//! `KvQuantMode::{Q8_0, Q4_0, K8V4}`, optional `attn_gate`, per-slot M-RoPE, `DC-Box` sparse
//! page tables, and mutable `M == 1` decode patch descriptors.

use xedeek_core::AttnGateType;
use xedeek_gpu::{
    AttnKernels, ComputeSink, FusedQknormRopeKvwriteParams, GqaFlashDecodeParams,
    GqaXmxPrefill128Params, KvQuantMode, MiscKernels, PagedKvBufs, QkvBiasRopeKvwrite64Params,
};

use crate::causal_target::DevSlice;
use crate::kv::paged::{dispatch_gqa_256, dispatch_qknorm_prope_kvwrite};
use crate::telemetry::op_profiler::OP_TAG_ATTN_GQA;
use crate::EngineError;

use super::super::{pod, ws_slot, CompiledDispatchCtx, WsSlot};

/// Recorded mutable-argument kernel patch descriptor captured during `M == 1` graph recording.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum MutableDecodePatch {
    KvWrite64 {
        cmd_id: u64,
        base: QkvBiasRopeKvwrite64Params,
    },
    Gqa64Decode {
        cmd_id: u64,
        base: GqaFlashDecodeParams,
        recorded_sk: i32,
    },
}

impl MutableDecodePatch {
    #[inline]
    pub(crate) const fn cmd_id(self) -> u64 {
        match self {
            Self::KvWrite64 { cmd_id, .. } | Self::Gqa64Decode { cmd_id, .. } => cmd_id,
        }
    }

    #[inline]
    pub(crate) fn pod_bytes_if_compatible(self, pos: i32) -> Option<[u8; 112]> {
        match self {
            Self::KvWrite64 { base, .. } => Some(base.finalized_at_pos(pos).to_le_bytes()),
            Self::Gqa64Decode {
                base, recorded_sk, ..
            } => {
                let (fin, sk) = base.finalized_hd64_decode_at_pos(pos);
                (sk == recorded_sk).then(|| fin.to_le_bytes())
            }
        }
    }
}

fn capture_patch<S: ComputeSink + ?Sized>(
    patches: &mut Option<&mut Vec<MutableDecodePatch>>,
    sink: &mut S,
    build: impl FnOnce(u64) -> MutableDecodePatch,
) -> Result<(), EngineError> {
    if let Some(ps) = patches.as_deref_mut() {
        if let Some(cid) = sink.reserve_mutable_arg_cmd_id()? {
            ps.push(build(cid));
        }
    }
    Ok(())
}

pub(crate) fn dispatch_qkv_proj<S: ComputeSink + ?Sized>(
    ctx: &mut CompiledDispatchCtx<'_>,
    sink: &mut S,
    (l, src, dst): (u16, DevSlice, DevSlice),
) -> Result<(), EngineError> {
    let (gw, m) = (*ctx.layers[l as usize].gqa(l)?, ctx.batch.m() as i32);
    if ctx.cfg.head_dim == 64 {
        return Ok(gw.qkv_as_linear().linear_f16(
            ctx.catalog,
            sink,
            ctx.weight_arena,
            ctx.ws_arena,
            (src, dst),
            m,
        )?);
    }
    gw.qkv.dispatch_arena(
        ctx.catalog,
        ctx.weight_arena,
        ctx.ws_arena,
        sink,
        src,
        dst,
        ctx.ws.d_qkv_planar,
        m,
        ctx.cfg.q_dim() as i32,
        ctx.cfg.kv_dim() as i32,
        ctx.cfg.hidden_size as i32,
    )?;
    if let Some(g) = gw.gate {
        g.linear_f16(
            ctx.catalog,
            sink,
            ctx.weight_arena,
            ctx.ws_arena,
            (src, ctx.ws.d_attn_gate),
            m,
        )?;
    }
    Ok(())
}

pub(crate) fn dispatch_kv_write<S: ComputeSink + ?Sized>(
    ctx: &mut CompiledDispatchCtx<'_>,
    sink: &mut S,
    (l, kv_idx, qkv, q_rot, cap): (u16, u16, DevSlice, DevSlice, i32),
) -> Result<(), EngineError> {
    let (gw, c, m) = (*ctx.layers[l as usize].gqa(l)?, ctx.cfg, ctx.batch.m());
    let (qd, qkvd, (iters, per_m), kv_q) = (
        c.q_dim() as usize,
        c.qkv_dim() as usize,
        ctx.batch.iters_per_m(),
        ctx.kv.kv_quant(),
    );
    let (nh, nkv) = (c.num_attention_heads as i32, c.num_key_value_heads as i32);
    let (qkv_b, qrot_b) = (
        qkv.checked_addr(ctx.ws_arena, m * qkvd * 2)?,
        q_rot.checked_addr(ctx.ws_arena, m * qd * 2)?,
    );
    for i in 0..iters {
        if i > 0 {
            sink.append_barrier()?;
        }
        let (slot, pos) = ctx.batch.slot_pos_at(i);
        let kv = ctx.kv.resolve(ctx.state_arena, kv_idx as usize, slot)?;
        let (cos_a, sin_a) = ctx.addrs.rope_addrs_for_slot(slot);
        let (qkv_a, qrot_a) = (qkv_b + (i * qkvd * 2) as u64, qrot_b + (i * qd * 2) as u64);
        match c.head_dim {
            64 => {
                let p = pod!(QkvBiasRopeKvwrite64Params; qkv = qkv_a, qkv_bias = gw.qkv_bias.opt_addr().unwrap_or(0),
                    rope_cos = cos_a, rope_sin = sin_a, q_out = qrot_a, k_pages = kv.k_pages, k_scales = kv.k_scales,
                    v_pages = kv.v_pages, v_scales = kv.v_scales, page_table = kv.page_table, pos_start = pos as i32,
                    n_heads = nh, n_kv = nkv, swa_ring_cap = cap);
                if per_m == 1 {
                    capture_patch(&mut ctx.mutable_patches, sink, |cmd_id| {
                        MutableDecodePatch::KvWrite64 { cmd_id, base: p }
                    })?;
                }
                AttnKernels::new(ctx.catalog).qkv_bias_rope_kvwrite_64(
                    sink,
                    &p,
                    per_m,
                    None,
                    &[],
                )?;
            }
            128 => {
                let p = pod!(FusedQknormRopeKvwriteParams; qkv = qkv_a, q_norm = gw.q_norm.opt_addr().unwrap_or(0),
                    k_norm = gw.k_norm.opt_addr().unwrap_or(0), rope_cos = cos_a, rope_sin = sin_a, q_out = qrot_a,
                    page_table = kv.page_table, k_pages = kv.k_pages, k_scales = kv.k_scales, v_pages = kv.v_pages,
                    v_scales = kv.v_scales, pos_start_imm = pos as i32, n_heads = nh, n_kv_heads = nkv, eps = c.rms_norm_eps);
                AttnKernels::new(ctx.catalog).fused_qknorm_rope_kvwrite(sink, &p, per_m, kv_q)?;
            }
            256 => dispatch_qknorm_prope_kvwrite(
                ctx.catalog,
                sink,
                ctx.weight_arena,
                c,
                (gw.q_norm, gw.k_norm),
                (cos_a, sin_a),
                (qkv_a, qrot_a),
                (kv, kv_q),
                None,
                (per_m, pos as i32),
            )?,
            o => {
                return Err(EngineError::Runtime(format!(
                    "unsupported GQA head_dim={o}"
                )))
            }
        }
    }
    Ok(())
}

fn dispatch_gqa_128<S: ComputeSink + ?Sized>(
    ctx: &CompiledDispatchCtx<'_>,
    sink: &mut S,
    kv: PagedKvBufs,
    (pt, qrot_a, out_a, sinks): (u64, u64, u64, u64),
    (per_m, pos, eff, nh, nkv, w, cap): (i32, i32, i32, i32, i32, i32, i32),
) -> Result<(), EngineError> {
    let (attn, kv_q) = (AttnKernels::new(ctx.catalog), ctx.kv.kv_quant());
    if per_m > 8 {
        let p = pod!(GqaXmxPrefill128Params; q_rot = qrot_a, k_pages = kv.k_pages, k_scales = kv.k_scales,
            v_pages = kv.v_pages, v_scales = kv.v_scales, page_table = kv.page_table, sinks = sinks,
            attn_out = out_a, m = per_m, pos_start = pos, n_heads = nh, n_kv_heads = nkv,
            swa_window = w, swa_ring_cap = cap);
        return Ok(attn.gqa_xmx_prefill_128(sink, &p, kv_q, None, &[])?);
    }
    let p = pod!(GqaFlashDecodeParams; q_rot = qrot_a, k_pages = kv.k_pages, k_scales = kv.k_scales,
        v_pages = kv.v_pages, v_scales = kv.v_scales, page_table = pt, sinks = sinks, attn_out = out_a,
        m = per_m, pos_start_imm = eff, n_heads = nh, n_kv_heads = nkv, swa_window = w, swa_ring_cap = cap);
    let split_scratch = (per_m == 1 && eff >= 256 && (4..=16).contains(&(nh / nkv)))
        .then(|| {
            let need = AttnKernels::gqa_decode_128_split_scratch_bytes(1, nh as usize);
            ctx.ws.d_moe_mid.checked_addr(ctx.ws_arena, need).ok()
        })
        .flatten();
    if let Some(scratch_a) = split_scratch {
        Ok(attn.gqa_decode_128_split(sink, &p, scratch_a, kv_q, None, &[])?)
    } else {
        Ok(attn.gqa_flash_decoding(sink, &p, kv_q, None, &[])?)
    }
}

pub(crate) fn dispatch_gqa<S: ComputeSink + ?Sized>(
    ctx: &mut CompiledDispatchCtx<'_>,
    sink: &mut S,
    (l, kv_idx, q_rot, out, head_dim, w, cap): (u16, u16, DevSlice, DevSlice, u16, i32, i32),
) -> Result<(), EngineError> {
    let (gw, c, m) = (*ctx.layers[l as usize].gqa(l)?, ctx.cfg, ctx.batch.m());
    let (qd, (iters, per_m), kv_q) = (
        c.q_dim() as usize,
        ctx.batch.iters_per_m(),
        ctx.kv.kv_quant(),
    );
    let (nh, nkv) = (c.num_attention_heads as i32, c.num_key_value_heads as i32);
    let (qrot_b, out_b) = (
        q_rot.checked_addr(ctx.ws_arena, m * qd * 2)?,
        out.checked_addr(ctx.ws_arena, m * qd * 2)?,
    );
    let eff_gate = gw.gate.map_or(AttnGateType::None, |_| gw.gate_type);
    for i in 0..iters {
        if i > 0 {
            sink.append_barrier()?;
        }
        let (slot, pos) = ctx.batch.slot_pos_at(i);
        let kv = ctx.kv.resolve(ctx.state_arena, kv_idx as usize, slot)?;
        let sp = w == 0 && per_m <= if head_dim == 64 { 1 } else { 8 };
        let (pt, eff) = sp
            .then(|| ctx.sparse_overrides.get(kv_idx as usize, slot))
            .flatten()
            .map_or((kv.page_table, pos as i32), |o| {
                (o.page_table_addr, o.sparse_pos)
            });
        let (qrot_a, out_a) = (qrot_b + (i * qd * 2) as u64, out_b + (i * qd * 2) as u64);
        let sinks = gw.sinks.opt_addr().unwrap_or(0);
        match head_dim {
            64 => {
                let attn = AttnKernels::new(ctx.catalog);
                if per_m == 1 {
                    let p = pod!(GqaFlashDecodeParams; q_rot = qrot_a, k_pages = kv.k_pages, k_scales = kv.k_scales,
                        v_pages = kv.v_pages, v_scales = kv.v_scales, page_table = pt, sinks = sinks,
                        attn_out = out_a, m = per_m, pos_start_imm = eff, n_heads = nh, n_kv_heads = nkv,
                        q_dim = nh * 64, swa_window = w, swa_ring_cap = cap);
                    capture_patch(&mut ctx.mutable_patches, sink, |cmd_id| {
                        MutableDecodePatch::Gqa64Decode {
                            cmd_id,
                            base: p,
                            recorded_sk: p.finalized_hd64_decode_at_pos(eff).1,
                        }
                    })?;
                    attn.gqa_flash_decoding(sink, &p, KvQuantMode::Q8_0, None, &[])?;
                } else {
                    let p = pod!(GqaXmxPrefill128Params; q_rot = qrot_a, k_pages = kv.k_pages, k_scales = kv.k_scales,
                        v_pages = kv.v_pages, v_scales = kv.v_scales, page_table = pt, sinks = sinks,
                        attn_out = out_a, m = per_m, pos_start = eff, n_heads = nh, n_kv_heads = nkv,
                        q_dim = nh * 64, swa_window = w, swa_ring_cap = cap);
                    attn.gqa_xmx_prefill_128(sink, &p, KvQuantMode::Q8_0, None, &[])?;
                }
            }
            128 => dispatch_gqa_128(
                ctx,
                sink,
                kv,
                (pt, qrot_a, out_a, sinks),
                (per_m, pos as i32, eff, nh, nkv, w, cap),
            )?,
            256 => dispatch_gqa_256(
                ctx.catalog,
                sink,
                c,
                (
                    PagedKvBufs {
                        page_table: pt,
                        ..kv
                    },
                    kv_q,
                ),
                (
                    qrot_a,
                    gw.gate
                        .map(|_| ctx.ws.d_attn_gate.offset_bytes(i * qd * 2).addr()),
                    out_a,
                    0,
                ),
                (per_m, eff),
                eff_gate,
                false,
            )?,
            o => {
                return Err(EngineError::Runtime(format!(
                    "unsupported GQA head_dim={o}"
                )))
            }
        }
    }
    if head_dim == 128 && eff_gate != AttnGateType::None {
        apply_gqa128_sigmoid_gate(ctx, sink, eff_gate, out, m, qd)?;
    }
    Ok(())
}

/// Applies elementwise `out = out * sigmoid(d_attn_gate)` for `head_dim == 128` gated attention
/// (`minicpm5_moe`) using existing ESIMD primitives (`zero_pad_rows_f16` -> `dhc_gated_mix` ->
/// two exact FP16 power-of-2 doublings via `residual_add_f16`), requiring zero new GPU kernels.
fn apply_gqa128_sigmoid_gate<S: ComputeSink + ?Sized>(
    ctx: &mut CompiledDispatchCtx<'_>,
    sink: &mut S,
    eff_gate: AttnGateType,
    out: DevSlice,
    m: usize,
    qd: usize,
) -> Result<(), EngineError> {
    if eff_gate != AttnGateType::Sigmoid {
        return Err(EngineError::Runtime(format!(
            "unsupported GQA-128 attention output gate: {eff_gate:?}"
        )));
    }
    let (m_i32, qd_i32, elems) = (m as i32, qd as i32, m * qd);
    let pad_cols = qd_i32 * 4;
    let (gate, out_pad, gate_pad) = (
        ctx.ws.d_attn_gate,
        ctx.ws.d_attn_out_pad,
        ctx.ws.d_attn_gate_pad,
    );
    let out_a = out.checked_addr(ctx.ws_arena, elems * 2)?;
    let gate_a = gate.checked_addr(ctx.ws_arena, elems * 2)?;
    let out_pad_a = out_pad.checked_addr(ctx.ws_arena, elems * 8)?;
    let gate_pad_a = gate_pad.checked_addr(ctx.ws_arena, elems * 8)?;
    let misc = MiscKernels::new(ctx.catalog);
    sink.append_barrier()?;
    misc.zero_pad_rows_f16(sink, out_a, out_pad_a, m_i32, qd_i32, pad_cols, None, &[])?;
    misc.zero_pad_rows_f16(sink, gate_a, gate_pad_a, m_i32, qd_i32, pad_cols, None, &[])?;
    sink.append_barrier()?;
    misc.dhc_gated_mix(sink, gate_pad_a, out_pad_a, out_a, qd_i32, m_i32)?;
    sink.append_barrier()?;
    {
        let mut sc = ctx.ws_arena.disjoint_scope();
        let r = out.borrow_ref::<u16>(&mut sc, elems)?;
        let dst = gate.borrow_mut::<u16>(&mut sc, elems)?;
        misc.residual_add_f16(sink, r, r, dst, m_i32, qd_i32, None, &[])?;
    }
    sink.append_barrier()?;
    {
        let mut sc = ctx.ws_arena.disjoint_scope();
        let r = gate.borrow_ref::<u16>(&mut sc, elems)?;
        let dst = out.borrow_mut::<u16>(&mut sc, elems)?;
        misc.residual_add_f16(sink, r, r, dst, m_i32, qd_i32, None, &[])?;
    }
    Ok(())
}

pub(crate) fn dispatch_oproj<S: ComputeSink + ?Sized>(
    ctx: &mut CompiledDispatchCtx<'_>,
    sink: &mut S,
    (layer, src, dst, add_residual): (u16, WsSlot, WsSlot, bool),
) -> Result<(), EngineError> {
    sink.set_profile_tag(OP_TAG_ATTN_GQA);
    let (gw, s, d, m) = (
        *ctx.layers[layer as usize].gqa(layer)?,
        ws_slot(ctx.ws, src),
        ws_slot(ctx.ws, dst),
        ctx.batch.m() as i32,
    );
    if gw.o_bias.addr() != 0 || matches!(ctx.cfg.mixer.attn_bias, xedeek_core::AttnBias::All) {
        Ok(gw.o_proj.linear_bias_residual(
            ctx.catalog,
            sink,
            ctx.weight_arena,
            ctx.ws_arena,
            (s, d, gw.o_bias, add_residual),
            m,
        )?)
    } else {
        Ok(gw.o_proj.linear_f16_residual(
            ctx.catalog,
            sink,
            ctx.weight_arena,
            ctx.ws_arena,
            (s, d, add_residual.then_some(d)),
            m,
        )?)
    }
}
