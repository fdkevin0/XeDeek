//! Stateless Wide Residual (3-stream FP32) primitive dispatchers for [`super::super::CompiledEngine`].

use xedeek_gpu::{ComputeSink, NemoChonkKernels, WideResReadRmsNormArgs, WideResWriteArgs};

use crate::causal_target::DevSlice;
use crate::telemetry::op_profiler::OP_TAG_NORM_RESIDUAL;
use crate::EngineError;

use super::super::{args, ws_slot, CompiledDispatchCtx, CompiledLmMode, WideResRole, WsSlot};

#[inline]
fn wide_read_norm<S: ComputeSink + ?Sized>(
    ctx: &CompiledDispatchCtx<'_>,
    sink: &mut S,
    streams: u64,
    (rw, nw, out): (DevSlice, DevSlice, DevSlice),
    m: i32,
) -> Result<(), EngineError> {
    let a = args!(WideResReadRmsNormArgs; streams: streams, read_w: rw.addr(), norm_w: nw.addr(),
        out: out.addr(), m: m, dim: ctx.cfg.hidden_size as i32, eps: ctx.cfg.rms_norm_eps);
    Ok(NemoChonkKernels::new(ctx.catalog).wide_res_read_rmsnorm(sink, &a, None, &[])?)
}

pub(crate) fn dispatch_wide_res_init<S: ComputeSink + ?Sized>(
    ctx: &CompiledDispatchCtx<'_>,
    sink: &mut S,
    streams: u8,
) -> Result<(), EngineError> {
    let (m, dim) = (ctx.batch.m(), ctx.cfg.hidden_size as usize);
    let _ = ctx
        .ws
        .d_residual
        .as_typed_ref::<u16>(ctx.ws_arena, m * dim)?;
    sink.set_profile_tag(OP_TAG_NORM_RESIDUAL);
    Ok(NemoChonkKernels::new(ctx.catalog).wide_res_init(
        sink,
        ctx.ws.d_residual.addr(),
        ctx.ws.d_streams.addr(),
        m as i32,
        dim as i32,
        i32::from(streams),
        None,
        &[],
    )?)
}

pub(crate) fn dispatch_wide_res_read_norm<S: ComputeSink + ?Sized>(
    ctx: &CompiledDispatchCtx<'_>,
    sink: &mut S,
    (layer, role, dst): (u16, WideResRole, WsSlot),
) -> Result<(), EngineError> {
    let l = layer as usize;
    let (rw, nw) = match role {
        WideResRole::Attn => (ctx.wide_conns[l][0].read_w, ctx.norm_weights[l * 2]),
        WideResRole::Ffn => (ctx.wide_conns[l][1].read_w, ctx.norm_weights[l * 2 + 1]),
        WideResRole::Shortcut => {
            let m = ctx.layers[l].latent_moe(layer)?;
            (m.shortcut_read_w, m.shortcut_norm)
        }
    };
    sink.set_profile_tag(OP_TAG_NORM_RESIDUAL);
    wide_read_norm(
        ctx,
        sink,
        ctx.ws.d_streams.addr(),
        (rw, nw, ws_slot(ctx.ws, dst)),
        ctx.batch.m() as i32,
    )
}

pub(crate) fn dispatch_wide_res_write<S: ComputeSink + ?Sized>(
    ctx: &CompiledDispatchCtx<'_>,
    sink: &mut S,
    (layer, role, src, extra): (u16, WideResRole, WsSlot, Option<WsSlot>),
) -> Result<(), EngineError> {
    let c = ctx.wide_conns[layer as usize][usize::from(!matches!(role, WideResRole::Attn))];
    sink.set_profile_tag(OP_TAG_NORM_RESIDUAL);
    let a = args!(WideResWriteArgs; streams: ctx.ws.d_streams.addr(), u: ws_slot(ctx.ws, src).addr(),
        extra: extra.map(|s| ws_slot(ctx.ws, s).addr()), ret_w: c.ret_w.addr(), write_w: c.write_w.addr(),
        m: ctx.batch.m() as i32, dim: ctx.cfg.hidden_size as i32);
    Ok(NemoChonkKernels::new(ctx.catalog).wide_res_write(sink, &a, None, &[])?)
}

pub(crate) fn dispatch_wide_res_readout<S: ComputeSink + ?Sized>(
    ctx: &CompiledDispatchCtx<'_>,
    sink: &mut S,
) -> Result<(), EngineError> {
    if matches!(ctx.lm_mode, CompiledLmMode::Skip) {
        return Ok(());
    }
    let (m, dim) = (ctx.batch.m(), ctx.cfg.hidden_size as usize);
    let (streams, rows) = if matches!(ctx.lm_mode, CompiledLmMode::AllRows) || m == 1 {
        (ctx.ws.d_streams.addr(), m as i32)
    } else {
        (
            ctx.ws.d_streams.offset_bytes((m - 1) * 3 * dim * 4).addr(),
            1,
        )
    };
    let final_norm = *ctx
        .norm_weights
        .last()
        .ok_or_else(|| EngineError::Runtime("missing final_norm".into()))?;
    sink.set_profile_tag(OP_TAG_NORM_RESIDUAL);
    wide_read_norm(
        ctx,
        sink,
        streams,
        (ctx.wide_readout_w, final_norm, ctx.ws.d_norm),
        rows,
    )
}
