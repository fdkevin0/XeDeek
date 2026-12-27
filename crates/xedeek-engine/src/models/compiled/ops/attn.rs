//! Stateless attention primitive dispatchers (GQA-64 + mutable decode arg patch descriptors).

use xedeek_l0::{ComputeSink, Gqa64SinkKernels, Gqa64SinkParams, QkvBiasRopeKvwrite64Params};

use crate::causal_target::DevSlice;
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
        base: Gqa64SinkParams,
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
                let (fin, sk) = base.finalized_decode_at_pos(pos);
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

pub(crate) fn dispatch_kv_write<S: ComputeSink + ?Sized>(
    ctx: &mut CompiledDispatchCtx<'_>,
    sink: &mut S,
    (l, v, qkv, q_rot, cap): (u16, u16, DevSlice, DevSlice, i32),
) -> Result<(), EngineError> {
    let (gw, qd, qkvd) = (
        ctx.layers[l as usize].gqa(l)?,
        ctx.cfg.q_dim() as usize,
        ctx.cfg.qkv_dim() as usize,
    );
    let (gqa, (iters, per_m)) = (Gqa64SinkKernels::new(ctx.catalog), ctx.batch.iters_per_m());
    for i in 0..iters {
        let (slot, pos) = ctx.batch.slot_pos_at(i);
        let kv = ctx.kv_planes[v as usize].resolve(ctx.state_arena, slot)?;
        let p = pod!(QkvBiasRopeKvwrite64Params;
            qkv = qkv.offset_bytes(i * qkvd * 2).addr(), qkv_bias = gw.qkv_bias.opt_addr().unwrap_or(0),
            rope_cos = ctx.addrs.rope_cos, rope_sin = ctx.addrs.rope_sin, q_out = q_rot.offset_bytes(i * qd * 2).addr(),
            k_pages = kv[0].addr(), k_scales = kv[1].addr(), v_pages = kv[2].addr(), v_scales = kv[3].addr(),
            page_table = ctx.addrs.page_table, pos_start = pos as i32, n_heads = ctx.cfg.num_attention_heads as i32,
            n_kv = ctx.cfg.num_key_value_heads as i32, swa_ring_cap = cap);
        if per_m == 1 {
            capture_patch(&mut ctx.mutable_patches, sink, |cmd_id| {
                MutableDecodePatch::KvWrite64 { cmd_id, base: p }
            })?;
        }
        gqa.qkv_bias_rope_kvwrite_64(sink, &p, per_m, None, &[])?;
    }
    Ok(())
}

pub(crate) fn dispatch_gqa<S: ComputeSink + ?Sized>(
    ctx: &mut CompiledDispatchCtx<'_>,
    sink: &mut S,
    (l, v, q_rot, out, w, cap): (u16, u16, DevSlice, DevSlice, i32, i32),
) -> Result<(), EngineError> {
    let (gw, qd) = (ctx.layers[l as usize].gqa(l)?, ctx.cfg.q_dim() as usize);
    let (gqa, (iters, per_m)) = (Gqa64SinkKernels::new(ctx.catalog), ctx.batch.iters_per_m());
    for i in 0..iters {
        let (slot, pos) = ctx.batch.slot_pos_at(i);
        let kv = ctx.kv_planes[v as usize].resolve(ctx.state_arena, slot)?;
        let ov = (per_m == 1 && w == 0)
            .then(|| ctx.sparse_overrides.get(v as usize, slot))
            .flatten();
        let (pt, eff) = ov.map_or((ctx.addrs.page_table, pos as i32), |o| {
            (o.page_table_addr, o.sparse_pos)
        });
        let p = pod!(Gqa64SinkParams;
            q_rot = q_rot.offset_bytes(i * qd * 2).addr(), k_pages = kv[0].addr(), k_scales = kv[1].addr(),
            v_pages = kv[2].addr(), v_scales = kv[3].addr(), page_table = pt, sinks = gw.sinks.opt_addr().unwrap_or(0),
            out = out.offset_bytes(i * qd * 2).addr(), m = per_m, pos_start = eff,
            n_heads = ctx.cfg.num_attention_heads as i32, n_kv = ctx.cfg.num_key_value_heads as i32, swa_window = w, swa_ring_cap = cap);
        if per_m == 1 {
            capture_patch(&mut ctx.mutable_patches, sink, |cmd_id| {
                MutableDecodePatch::Gqa64Decode {
                    cmd_id,
                    base: p,
                    recorded_sk: p.finalized_decode_at_pos(eff).1,
                }
            })?;
            gqa.gqa64_sink_decode(sink, &p, None, &[])?;
        } else {
            gqa.gqa64_sink_prefill(sink, &p, None, &[])?;
        }
    }
    Ok(())
}

pub(crate) fn dispatch_oproj<S: ComputeSink + ?Sized>(
    ctx: &mut CompiledDispatchCtx<'_>,
    sink: &mut S,
    (layer, src, dst, add_residual): (u16, WsSlot, WsSlot, bool),
) -> Result<(), EngineError> {
    sink.set_profile_tag(OP_TAG_ATTN_GQA);
    let gw = ctx.layers[layer as usize].gqa(layer)?;
    let io = (
        ws_slot(ctx.ws, src),
        ws_slot(ctx.ws, dst),
        gw.o_bias,
        add_residual,
    );
    Ok(gw.o_proj.linear_q8_bias_residual(
        ctx.catalog,
        sink,
        ctx.weight_arena,
        ctx.ws_arena,
        io,
        ctx.batch.m() as i32,
    )?)
}
