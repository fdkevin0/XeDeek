//! Stateless Gated DeltaProduct (`GDP`) Householder linear attention dispatcher for
//! [`super::super::CompiledEngine`].

use xedeek_gpu::{
    ComputeSink, GdnConv1dArgs, GdnKernels, NemoChonkGdpStepParams, NemoChonkKernels,
};

use crate::telemetry::op_profiler::OP_TAG_GDP_RECURRENT;
use crate::EngineError;

use super::super::{
    args, pod, ws_slot, CompiledDispatchCtx, TokenMixerWeights, WsSlot, NEMOCHONK_MTP_MAX_K,
};
use super::ctx_linear;

pub(crate) fn dispatch_gdp_recurrent<S: ComputeSink + ?Sized>(
    ctx: &mut CompiledDispatchCtx<'_>,
    sink: &mut S,
    (layer, gdp_idx, src, dst): (u16, u16, WsSlot, WsSlot),
) -> Result<(), EngineError> {
    let TokenMixerWeights::Gdp(gdp) = ctx.layers[layer as usize].token_mixer else {
        return Err(EngineError::Runtime(format!("layer {layer} missing GDP")));
    };
    let (slot, pos_start) = ctx.batch.slot_pos_at(0);
    let [conv_id, rec_id] = *ctx
        .gdp_planes
        .get(gdp_idx as usize)
        .ok_or_else(|| EngineError::Runtime(format!("GDP plane {gdp_idx} OOB")))?;
    let oob = || EngineError::Runtime(format!("missing GDP StateArena slice idx={gdp_idx}"));
    let (conv_s, rec_s) = (
        ctx.state_arena.slice(conv_id, slot).ok_or_else(oob)?,
        ctx.state_arena.slice(rec_id, slot).ok_or_else(oob)?,
    );
    let gh = ctx.cfg.nemochonk.gdp_num_heads as usize;
    let state_snaps = if ctx.record_gdp_snaps && ctx.ws.d_gdp_snap_rec.addr() != 0 {
        ctx.ws
            .d_gdp_snap_rec
            .offset_bytes((gdp_idx as usize) * NEMOCHONK_MTP_MAX_K * gh * 64 * 128 * 4)
            .addr()
    } else {
        0
    };
    let (m, ws) = (ctx.batch.m() as i32, *ctx.ws);
    let (x_in, y_out) = (ws_slot(&ws, src), ws_slot(&ws, dst));
    sink.set_profile_tag(OP_TAG_GDP_RECURRENT);
    ctx_linear(ctx, sink, &gdp.wqkv, (x_in, ws.d_qkv))?;
    ctx_linear(ctx, sink, &gdp.w_dbg, (x_in, ws.d_gdn_z))?;
    sink.append_barrier()?;
    let ca = args!(GdnConv1dArgs; qkv_in: ws.d_qkv.addr(), conv_w: gdp.qkv_conv_w.addr(), conv_bias: None,
        conv_state: conv_s.addr(), qkv_out: ws.d_gdn_qkv_conv.addr(), m: m, channels: (gh * 704) as i32,
        ring_pos_imm: pos_start as i32, ring_pos_dev: None);
    GdnKernels::new(ctx.catalog).gdn_conv1d_silu(sink, &ca, None, &[])?;
    sink.append_barrier()?;
    let gp = pod!(NemoChonkGdpStepParams; qkv_in = ws.d_gdn_qkv_conv.addr(), dbg_in = ws.d_gdn_z.addr(),
        a_log = gdp.a_log.addr(), dt_bias = gdp.dt_bias.addr(), o_norm_w = gdp.o_norm.addr(),
        state = rec_s.addr(), out = ws.d_attn_out.addr(), state_snaps = state_snaps, m = m,
        n_heads = gh as i32, norm_eps = ctx.cfg.rms_norm_eps, decay_lb = -1e30);
    NemoChonkKernels::new(ctx.catalog).gdp_step(sink, &gp, None, &[])?;
    sink.append_barrier()?;
    ctx_linear(ctx, sink, &gdp.wo, (ws.d_attn_out, y_out))
}
