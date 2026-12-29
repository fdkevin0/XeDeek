//! Stateless Gated DeltaNet (`linear_attn`) recurrent/chunked dispatcher and speculative
//! snapshot/replay + ping-pong rollback buffers backed by [`crate::state::StateArena`].

use xedeek_core::{AttnGateType, ModelConfig};
use xedeek_gpu::{
    ComputeSink, DeviceBuffer, GdnKernels, GdnReplayLayerPtrs, ImmediateList, KernelCatalog,
    L0Context,
};

use crate::causal_target::{upload_buf, MAX_VERIFY_M};
use crate::gdn::{
    dispatch_gdn_core, gdn_layer_state_bytes, GdnDispatchEnv, GdnRecurrentMode, GdnStepArgs,
};
use crate::telemetry::op_profiler::{
    OP_TAG_GDN_AB_CONV, OP_TAG_GDN_OUT, OP_TAG_GDN_QKV_Z, OP_TAG_GDN_RECURRENT,
};
use crate::EngineError;

use super::super::{
    args, ws_slot, CompiledDispatchCtx, CompiledLayerWeights, ExecBatch, TokenMixerWeights, WsSlot,
    MAX_COMPILED_BATCH_SIZE,
};
use super::dhc::{dhc_mixer_fuses_hc, dispatch_linear_or_hc_inject};
/// Active GDN state rollback strategy for speculative verification.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum GdnVerifyMode {
    /// Standard full snapshot (`conv_all` + `rec_all`) and in-place forward + replay.
    Standard,
    /// Zero-copy `M=2` ping-pong (`S_cur -> S_1`, `S_spec -> S_2`).
    PingPongM2,
    /// Out-of-place `M=3..4` ping-pong (`S_cur` untouched, `S_spec -> S_m`).
    PingPongBatched,
}

impl GdnVerifyMode {
    #[must_use]
    pub(crate) const fn select(num_gdn: usize, m: usize) -> Self {
        match (num_gdn > 0, m) {
            (true, 2) => Self::PingPongM2,
            (true, 3 | 4) => Self::PingPongBatched,
            _ => Self::Standard,
        }
    }
}

pub(crate) fn encode_gdn_replay_layer_ptrs(
    layers: &[CompiledLayerWeights],
    num_gdn: usize,
) -> Vec<u8> {
    let mut out = Vec::with_capacity(num_gdn * GdnReplayLayerPtrs::BYTE_SIZE);
    for lw in layers {
        if let TokenMixerWeights::Gdn(g) = &lw.token_mixer {
            let p = args!(GdnReplayLayerPtrs; conv_w: g.conv_w.addr(), a_log: g.a_log.addr(), dt_bias: g.dt_bias.addr());
            out.extend_from_slice(&p.to_le_bytes());
        }
    }
    out
}

pub(crate) struct GdnSpecRollback {
    pub(crate) d_conv_snap: DeviceBuffer,
    pub(crate) d_rec_snap: DeviceBuffer,
    pub(crate) d_replay_qkv: DeviceBuffer,
    pub(crate) d_replay_a: DeviceBuffer,
    pub(crate) d_replay_b: DeviceBuffer,
    pub(crate) d_layer_ptrs: DeviceBuffer,
}

impl GdnSpecRollback {
    pub(crate) fn allocate(
        ctx: &L0Context,
        list: &mut ImmediateList,
        cfg: &ModelConfig,
        layers: &[CompiledLayerWeights],
        num_gdn: usize,
    ) -> Result<Self, EngineError> {
        let (qkv, vh, (c1, r1)) = (
            cfg.gdn_qkv_dim() as usize,
            cfg.mixer.gdn_num_v_heads as usize,
            gdn_layer_state_bytes(cfg),
        );
        Ok(args!(Self;
            d_conv_snap: DeviceBuffer::alloc_aligned(ctx, num_gdn * c1)?,
            d_rec_snap: DeviceBuffer::alloc_aligned(ctx, num_gdn * r1)?,
            d_replay_qkv: DeviceBuffer::alloc_aligned(ctx, num_gdn * MAX_VERIFY_M * qkv * 2)?,
            d_replay_a: DeviceBuffer::alloc_aligned(ctx, num_gdn * MAX_VERIFY_M * vh * 2)?,
            d_replay_b: DeviceBuffer::alloc_aligned(ctx, num_gdn * MAX_VERIFY_M * vh * 2)?,
            d_layer_ptrs: upload_buf(ctx, list, &encode_gdn_replay_layer_ptrs(layers, num_gdn))?))
    }

    pub(crate) fn vram_bytes(&self) -> u64 {
        [
            &self.d_conv_snap,
            &self.d_rec_snap,
            &self.d_replay_qkv,
            &self.d_replay_a,
            &self.d_replay_b,
            &self.d_layer_ptrs,
        ]
        .iter()
        .map(|b| b.len() as u64)
        .sum()
    }
}

#[expect(
    clippy::too_many_lines,
    reason = "unified GDN recurrent/chunked/ping-pong dispatcher for Standard and DHC-4 models"
)]
pub(crate) fn dispatch_gdn_recurrent<S: ComputeSink + ?Sized>(
    ctx: &mut CompiledDispatchCtx<'_>,
    sink: &mut S,
    (layer, gdn_idx, src, acc): (u16, u16, WsSlot, WsSlot),
) -> Result<(), EngineError> {
    let TokenMixerWeights::Gdn(gdn_w) = ctx.layers[layer as usize].token_mixer else {
        return Err(EngineError::Runtime(format!("layer {layer} missing GDN")));
    };
    let [conv_id, rec_id] = ctx
        .gdn_planes
        .ok_or_else(|| EngineError::Runtime("missing GDN StateArena planes".into()))?;
    let (conv_b, rec_b) = gdn_layer_state_bytes(ctx.cfg);
    let (s_slot, s_pos);
    let (slots, ps, step_m) = match ctx.batch {
        ExecBatch::Single {
            slot, m, pos_start, ..
        } => {
            (s_slot, s_pos) = ([slot], [pos_start]);
            (&s_slot[..], &s_pos[..], m as i32)
        }
        ExecBatch::Multi { slots, positions } => (slots, positions, 1),
    };
    if slots.len() > MAX_COMPILED_BATCH_SIZE {
        return Err(EngineError::Runtime(format!(
            "GDN batch {} > {MAX_COMPILED_BATCH_SIZE}",
            slots.len()
        )));
    }
    let (mut cs, mut rs, mut pos) = (
        [0u64; MAX_COMPILED_BATCH_SIZE],
        [0u64; MAX_COMPILED_BATCH_SIZE],
        [0i32; MAX_COMPILED_BATCH_SIZE],
    );
    let g_idx = gdn_idx as usize;
    let rec_off = (g_idx * rec_b) as u64;
    for (bi, (&slot, &p)) in slots.iter().zip(ps).enumerate() {
        let oob = || EngineError::Runtime(format!("GDN slot {slot} OOB"));
        cs[bi] =
            ctx.state_arena.slice(conv_id, slot).ok_or_else(oob)?.addr() + (g_idx * conv_b) as u64;
        let primary = ctx.state_arena.slice(rec_id, slot).ok_or_else(oob)?.addr() + rec_off;
        rs[bi] = if slot == 0 && ctx.gdn_rec_swapped && ctx.gdn_rec_alt_addr != 0 {
            ctx.gdn_rec_alt_addr + rec_off
        } else {
            primary
        };
        pos[bi] = p as i32;
    }
    let is_dhc = acc == WsSlot::Xhc;
    let (m, gqkv, gvh) = (
        ctx.batch.m(),
        ctx.cfg.gdn_qkv_dim() as usize,
        ctx.cfg.mixer.gdn_num_v_heads as usize,
    );
    let (replay_qkv, a_dst, b_dst) =
        if let (true, Some(rb)) = (ctx.record_gdn_replay, ctx.spec_rollback.as_deref_mut()) {
            let (qo, ao) = (
                g_idx * MAX_VERIFY_M * gqkv * 2,
                (g_idx * MAX_VERIFY_M * gvh * 2) as u64,
            );
            (
                Some(rb.d_replay_qkv.typed_subslice_mut::<u16>(qo, m * gqkv)?),
                rb.d_replay_a.device_addr() + ao,
                rb.d_replay_b.device_addr() + ao,
            )
        } else {
            (None, ctx.ws.d_gdn_a.addr(), ctx.ws.d_gdn_b.addr())
        };
    let rec_mode = if is_dhc {
        match ctx.dhc_exec.gdn_verify_mode {
            Some(GdnVerifyMode::PingPongM2) => {
                let primary = ctx
                    .state_arena
                    .slice(rec_id, 0)
                    .ok_or_else(|| EngineError::Runtime("GDN slot 0 OOB".into()))?
                    .addr()
                    + rec_off;
                let alt = ctx.gdn_rec_alt_addr + rec_off;
                let (s, d) = if ctx.gdn_rec_swapped {
                    (alt, primary)
                } else {
                    (primary, alt)
                };
                GdnRecurrentMode::PingPongM2(s, d)
            }
            Some(GdnVerifyMode::PingPongBatched) => {
                let primary = ctx
                    .state_arena
                    .slice(rec_id, 0)
                    .ok_or_else(|| EngineError::Runtime("GDN slot 0 OOB".into()))?
                    .addr()
                    + rec_off;
                let alt = ctx.gdn_rec_alt_addr + rec_off;
                let (s, d) = if ctx.gdn_rec_swapped {
                    (alt, primary)
                } else {
                    (primary, alt)
                };
                GdnRecurrentMode::PingPongBatched(s, d)
            }
            _ if ctx.dhc_exec.use_chunked_gdn => GdnRecurrentMode::Chunked,
            _ => GdnRecurrentMode::Standard,
        }
    } else if step_m > 1 {
        GdnRecurrentMode::Chunked
    } else {
        GdnRecurrentMode::Standard
    };
    let (ws, n) = (*ctx.ws, slots.len());
    let (d_src, d_acc) = (ws_slot(&ws, src), ws_slot(&ws, acc));
    let gate_type = match ctx.cfg.mixer.gdn_gate_type {
        AttnGateType::None => AttnGateType::Swish,
        o => o,
    };
    let mut env = args!(GdnDispatchEnv; catalog: ctx.catalog, cfg: ctx.cfg, weight_arena: ctx.weight_arena, ws_arena: ctx.ws_arena,
        ws: [d_src, ws.d_gdn_qkv, ws.d_gdn_qkv_conv, ws.d_gdn_z, ws.d_gdn_out], gate_type: gate_type,
        profile_tags: Some([OP_TAG_GDN_QKV_Z, OP_TAG_GDN_AB_CONV, OP_TAG_GDN_RECURRENT]));
    let sa = args!(GdnStepArgs; replay_qkv: replay_qkv, a_dst: a_dst, b_dst: b_dst, conv_states: &cs[..n], rec_states: &rs[..n],
        positions: &pos[..n], step_m: step_m, use_fused_ab_conv: is_dhc && ctx.dhc_exec.use_fused_ab_conv, rec_mode: rec_mode);
    let m_i32 = dispatch_gdn_core(&mut env, sink, &gdn_w, sa)?;
    sink.append_barrier()?;
    sink.set_profile_tag(OP_TAG_GDN_OUT);
    if is_dhc {
        let l = layer as usize;
        let attn_hc = ctx.dhc_hc[l][0];
        let fuse = dhc_mixer_fuses_hc(ctx.cfg, &ctx.layers[l], ctx.dhc_exec.allow_fuse_hc);
        let fuse_hc = (fuse, attn_hc.post_addr(ws.d_hc_post), attn_hc.post_stride());
        dispatch_linear_or_hc_inject(
            (ctx.catalog, ctx.weight_arena, ctx.ws_arena, &ws),
            sink,
            ws.d_gdn_out,
            &gdn_w.out,
            m_i32,
            fuse_hc,
        )
    } else {
        Ok(gdn_w.out.linear_f16_residual(
            ctx.catalog,
            sink,
            ctx.weight_arena,
            ctx.ws_arena,
            (ws.d_gdn_out, d_acc, Some(d_acc)),
            m_i32,
        )?)
    }
}

pub(crate) fn dispatch_snapshot_gdn_slot0<S: ComputeSink + ?Sized>(
    catalog: &KernelCatalog,
    sink: &mut S,
    cfg: &ModelConfig,
    num_gdn_layers: usize,
    (conv_src, rec_src): (u64, u64),
    (conv_snap, rec_snap): (u64, u64),
) -> Result<(), EngineError> {
    let nl = num_gdn_layers as i32;
    Ok(GdnKernels::new(catalog).gdn_state_copy(
        sink,
        Some(conv_src),
        Some(rec_src),
        Some(conv_snap),
        Some(rec_snap),
        nl * (cfg.gdn_qkv_dim() as i32),
        nl * (cfg.mixer.gdn_num_v_heads as i32),
        cfg.mixer.gdn_head_dim as i32,
        None,
        &[],
    )?)
}
