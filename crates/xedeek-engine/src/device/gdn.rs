//! Shared Gated DeltaNet (`GDN`) weight layout, state sizing, two-pass [`CheckpointSource`]
//! loading, and pre-`out_proj` [`ComputeSink`]-generic kernel dispatch across `flash_next` and
//! `compiled`.

use xedeek_core::{AttnGateType, ModelConfig, TensorDType};
use xedeek_gpu::{
    ComputeSink, DevBufMut, DeviceArena, GdnAbConv1dSiluParams, GdnChunkedPrefillParams,
    GdnConv1dArgs, GdnKernels, GdnRecurrentBatchedParams, GdnRestoreReplay36lParams, KernelCatalog,
};

use crate::arena_upload::{check_packed_shape, WeightPass};
use crate::causal_target::DevSlice;
use crate::linear_dispatch::{dispatch_gdn_qkv_z, LinearWeight, WeightQuant};
use crate::EngineError;

/// Device weight slices for a Gated DeltaNet (`GDN`) token-mixer layer.
#[derive(Debug, Clone, Copy, Default)]
pub struct GdnLayerWeights {
    pub(crate) gdn_idx: usize,
    pub(crate) qkv: LinearWeight,
    pub(crate) z: Option<LinearWeight>,
    pub(crate) a_w: DevSlice,
    pub(crate) b_w: DevSlice,
    pub(crate) conv_w: DevSlice,
    pub(crate) a_log: DevSlice,
    pub(crate) dt_bias: DevSlice,
    pub(crate) norm_w: DevSlice,
    pub(crate) out: LinearWeight,
}

/// Computes per-slot `(conv_state_bytes, rec_state_bytes)` for `num_gdn_layers` GDN layers.
#[must_use]
pub const fn gdn_slot_state_bytes(
    num_gdn_layers: usize,
    gdn_qkv_dim: usize,
    gdn_num_v_heads: usize,
    gdn_head_dim: usize,
) -> (usize, usize) {
    let n = if num_gdn_layers > 0 {
        num_gdn_layers
    } else {
        1
    };
    (
        n * 4 * gdn_qkv_dim * 2,
        n * gdn_num_v_heads * gdn_head_dim * gdn_head_dim * 4,
    )
}

/// Computes single-layer `(conv_state_bytes, rec_state_bytes)` from [`ModelConfig`].
#[inline]
#[must_use]
pub const fn gdn_layer_state_bytes(cfg: &ModelConfig) -> (usize, usize) {
    gdn_slot_state_bytes(
        1,
        cfg.gdn_qkv_dim() as usize,
        cfg.mixer.gdn_num_v_heads as usize,
        cfg.mixer.gdn_head_dim as usize,
    )
}

/// Two-pass weight reserve/upload for a GDN (`linear_attn`) layer under the active `WeightPass` prefix.
pub(crate) fn load_gdn_layer_pass(
    p: &mut WeightPass<'_>,
    cfg: &ModelConfig,
    fallback: TensorDType,
    gdn_idx: usize,
) -> Result<GdnLayerWeights, EngineError> {
    let source = p.source()?;
    let (h, qd, vd, vh, hd, ck) = (
        cfg.hidden_size as usize,
        cfg.gdn_qkv_dim() as usize,
        cfg.gdn_v_dim() as usize,
        cfg.mixer.gdn_num_v_heads as usize,
        cfg.mixer.gdn_head_dim as usize,
        cfg.mixer.gdn_conv_k as usize,
    );
    let (qkv_k, z_k) = (
        p.key("linear_attn.in_proj_qkv").into_owned(),
        p.key("linear_attn.in_proj_z").into_owned(),
    );
    let qq = WeightQuant::from_tensor_dtype(source.probe_linear_dtype(&qkv_k, fallback)?)?;
    let (qw, qs) = (qq.qweight_bytes(qd, h), qq.scale_bytes(qd, h));
    let has_z = source.has(&format!("{z_k}.weight"))
        || source.has(&format!("{z_k}.qweight"))
        || source.has(&format!("{z_k}.weight_packed"));
    let (zw, zs) = if has_z {
        let zq = WeightQuant::from_tensor_dtype(source.probe_linear_dtype(&z_k, fallback)?)?;
        (zq.qweight_bytes(vd, h), zq.scale_bytes(vd, h))
    } else {
        (0, 0)
    };
    let (qkv_w, qkv_s) = (p.alloc_slice(qw + zw)?, p.alloc_slice(qs + zs)?);
    let (mut qkv, mut z) = (LinearWeight::default(), None);
    if p.is_upload() {
        let mut pack = |k: &str, w, s, n| -> Result<_, EngineError> {
            let lp = source.load_linear(k, fallback, p.fp8_block())?;
            check_packed_shape(k, &lp, n, h)?;
            let (quant, global_scale) = p.packed_at(w, s, &lp)?;
            Ok(LinearWeight {
                quant,
                w,
                s,
                global_scale,
                out_features: n as i32,
                in_features: h as i32,
            })
        };
        qkv = pack(&qkv_k, qkv_w, qkv_s, qd)?;
        if has_z {
            z = Some(pack(
                &z_k,
                qkv_w.offset_bytes(qw),
                qkv_s.offset_bytes(qs),
                vd,
            )?);
        }
    }
    let conv_k = p.key("linear_attn.conv1d.weight").into_owned();
    let a_log_k = p.key("linear_attn.A_log").into_owned();
    Ok(GdnLayerWeights {
        gdn_idx,
        qkv,
        z,
        a_w: p.f16("linear_attn.in_proj_a.weight", vh * h)?,
        b_w: p.f16("linear_attn.in_proj_b.weight", vh * h)?,
        conv_w: p.custom_f32s(ck * qd, || {
            Ok(source.load_conv1d_tap_major_f32(&conv_k, qd, ck)?)
        })?,
        a_log: p.custom_f32s(vh, || Ok(source.load_gdn_a_log_f32(&a_log_k, vh)?))?,
        dt_bias: p.f32("linear_attn.dt_bias", vh)?,
        // `linear_attn.norm.weight` is unshifted in Qwen3.8/Qwen4 (no +1.0 offset).
        norm_w: p.norm("linear_attn.norm.weight", false, hd)?,
        out: p.linear_probed("linear_attn.out_proj", fallback, h, vd)?,
    })
}

/// Recurrent-step kernel mode for [`dispatch_gdn_core`].
#[derive(Clone, Copy)]
pub(crate) enum GdnRecurrentMode {
    Standard,
    Chunked,
    PingPongM2(u64, u64),
    PingPongBatched(u64, u64),
}

/// Borrowed execution environment for [`dispatch_gdn_core`].
pub(crate) struct GdnDispatchEnv<'a> {
    pub(crate) catalog: &'a KernelCatalog,
    pub(crate) cfg: &'a ModelConfig,
    pub(crate) weight_arena: &'a DeviceArena,
    pub(crate) ws_arena: &'a mut DeviceArena,
    /// Scratch slices `[norm, qkv, qkv_conv, z, out]`.
    pub(crate) ws: [DevSlice; 5],
    pub(crate) gate_type: AttnGateType,
    pub(crate) profile_tags: Option<[u8; 3]>,
}

/// Per-step GDN input layout shared across `flash_next` and `compiled`.
pub(crate) struct GdnStepArgs<'a> {
    pub(crate) replay_qkv: Option<DevBufMut<'a, u16>>,
    pub(crate) a_dst: u64,
    pub(crate) b_dst: u64,
    pub(crate) conv_states: &'a [u64],
    pub(crate) rec_states: &'a [u64],
    pub(crate) positions: &'a [i32],
    pub(crate) step_m: i32,
    pub(crate) use_fused_ab_conv: bool,
    pub(crate) rec_mode: GdnRecurrentMode,
}

/// Shared pre-`out_proj` GDN pipeline (`qkv_z -> ab/fused_ab_conv -> conv1d -> recurrent`).
pub(crate) fn dispatch_gdn_core<S: ComputeSink + ?Sized>(
    env: &mut GdnDispatchEnv<'_>,
    sink: &mut S,
    gdn: &GdnLayerWeights,
    mut args: GdnStepArgs<'_>,
) -> Result<i32, EngineError> {
    let [norm, qkv, qkv_conv, z_ws, _] = env.ws;
    let has_z = gdn.z.is_some() && env.gate_type != AttnGateType::None;
    let m = (args.positions.len() as i32) * args.step_m;
    let (m_u, h_u, qkv_u) = (
        m as usize,
        env.cfg.hidden_size as usize,
        gdn.qkv.out_features as usize,
    );
    let qkv_dst = args
        .replay_qkv
        .as_ref()
        .map_or(qkv.addr(), DevBufMut::device_addr);
    if let Some(tags) = env.profile_tags {
        sink.set_profile_tag(tags[0]);
    }
    {
        let mut scope = env.ws_arena.disjoint_scope();
        let x = norm.borrow_ref::<u16>(&mut scope, m_u * h_u)?;
        let y_qkv = match args.replay_qkv.take() {
            Some(buf) => buf,
            None => qkv.borrow_mut::<u16>(&mut scope, m_u * qkv_u)?,
        };
        let z_w = has_z.then_some(gdn.z.as_ref()).flatten();
        let y_z = z_w
            .map(|zw| z_ws.borrow_mut::<u16>(&mut scope, m_u * zw.out_features as usize))
            .transpose()?;
        dispatch_gdn_qkv_z(
            env.catalog,
            sink,
            env.weight_arena,
            &gdn.qkv,
            z_w,
            x,
            y_qkv,
            y_z,
            m,
        )?;
    }

    let (hidden, gdn_qkv, gdn_vh) = (
        env.cfg.hidden_size as i32,
        env.cfg.gdn_qkv_dim() as i32,
        env.cfg.mixer.gdn_num_v_heads as i32,
    );
    let gdn_k = GdnKernels::new(env.catalog);
    if let Some(tags) = env.profile_tags {
        sink.set_profile_tag(tags[1]);
    }
    if args.use_fused_ab_conv {
        sink.append_barrier()?;
        let p = GdnAbConv1dSiluParams {
            x: norm.addr(),
            wa: gdn.a_w.addr(),
            wb: gdn.b_w.addr(),
            out_a: args.a_dst,
            out_b: args.b_dst,
            qkv_in: qkv_dst,
            conv_w: gdn.conv_w.addr(),
            conv_state: args.conv_states[0],
            qkv_out: qkv_conv.addr(),
            num_v_heads: gdn_vh,
            hidden,
            channels: gdn_qkv,
            ring_pos_imm: args.positions[0],
            ..Default::default()
        };
        gdn_k.gdn_ab_conv1d_silu_fused(sink, &p, args.step_m, None, &[])?;
    } else {
        gdn_k.gdn_ab_proj_f16(
            sink,
            norm.addr(),
            gdn.a_w.addr(),
            gdn.b_w.addr(),
            args.a_dst,
            args.b_dst,
            gdn_vh,
            hidden,
            m,
        )?;
    }
    sink.append_barrier()?;
    dispatch_gdn_steps(
        gdn_k,
        sink,
        env,
        gdn,
        &args,
        (qkv_dst, has_z, gdn_qkv, gdn_vh),
    )?;
    Ok(m)
}

/// Restores snapped GDN states and replays `n_valid` speculative rows across all GDN layers.
pub(crate) fn dispatch_gdn_restore_and_replay<S: ComputeSink + ?Sized>(
    catalog: &KernelCatalog,
    sink: &mut S,
    cfg: &ModelConfig,
    num_gdn_layers: usize,
    (conv_snap, rec_snap, conv_base, rec_base): (u64, u64, u64, u64),
    (replay_qkv, replay_a, replay_b, d_layer_weights): (u64, u64, u64, u64),
    (n_valid, pos_start): (usize, usize),
) -> Result<(), EngineError> {
    let p = GdnRestoreReplay36lParams {
        conv_snap,
        rec_snap,
        conv_base,
        rec_base,
        replay_qkv,
        replay_a,
        replay_b,
        d_layer_weights,
        n_valid: n_valid as i32,
        replay_max_m: crate::causal_target::MAX_VERIFY_M as i32,
        pos_start: pos_start as i32,
        num_v_heads: cfg.mixer.gdn_num_v_heads as i32,
        eps: cfg.rms_norm_eps,
        ..Default::default()
    };
    Ok(GdnKernels::new(catalog).gdn_restore_and_replay_36l(
        sink,
        &p,
        num_gdn_layers as i32,
        cfg.mixer.gdn_num_k_heads as i32,
        None,
        &[],
    )?)
}

fn dispatch_gdn_steps<S: ComputeSink + ?Sized>(
    gdn_k: GdnKernels<'_>,
    sink: &mut S,
    env: &GdnDispatchEnv<'_>,
    gdn: &GdnLayerWeights,
    args: &GdnStepArgs<'_>,
    (qkv_dst, has_z, gdn_qkv, gdn_vh): (u64, bool, i32, i32),
) -> Result<(), EngineError> {
    let [_, _, qkv_conv_ws, z_ws, out_ws] = env.ws;
    let (gdn_kh, q_scale) = (
        env.cfg.mixer.gdn_num_k_heads as i32,
        1.0f32 / (env.cfg.mixer.gdn_head_dim as f32).sqrt(),
    );
    let (gqkv_b, gvh_b, gv_b) = (
        gdn_qkv as usize * 2,
        gdn_vh as usize * 2,
        env.cfg.gdn_v_dim() as usize * 2,
    );
    for (bi, &pos) in args.positions.iter().enumerate() {
        let qkv_conv = qkv_conv_ws.offset_bytes(bi * gqkv_b).addr();
        if !args.use_fused_ab_conv {
            let c = GdnConv1dArgs {
                qkv_in: qkv_dst + (bi * gqkv_b) as u64,
                conv_w: gdn.conv_w.addr(),
                conv_bias: None,
                conv_state: args.conv_states[bi],
                qkv_out: qkv_conv,
                m: args.step_m,
                channels: gdn_qkv,
                ring_pos_imm: pos,
                ring_pos_dev: None,
            };
            gdn_k.gdn_conv1d_silu(sink, &c, None, &[])?;
            sink.append_barrier()?;
        }
        let (rec_src, rec_dst) = match args.rec_mode {
            GdnRecurrentMode::PingPongM2(s, d) | GdnRecurrentMode::PingPongBatched(s, d) => (s, d),
            _ => (args.rec_states[bi], args.rec_states[bi]),
        };
        let rec = GdnRecurrentBatchedParams {
            qkv_conv,
            z: if has_z {
                z_ws.offset_bytes(bi * gv_b).addr()
            } else {
                0
            },
            a: args.a_dst + (bi * gvh_b) as u64,
            b: args.b_dst + (bi * gvh_b) as u64,
            a_log: gdn.a_log.addr(),
            dt_bias: gdn.dt_bias.addr(),
            norm_w: gdn.norm_w.addr(),
            rec_src,
            rec_dst,
            out: out_ws.offset_bytes(bi * gv_b).addr(),
            m: args.step_m,
            num_v_heads: gdn_vh,
            eps: env.cfg.rms_norm_eps,
            q_scale,
            ..Default::default()
        };
        if let Some(tags) = env.profile_tags {
            sink.set_profile_tag(tags[2]);
        }
        match args.rec_mode {
            GdnRecurrentMode::Standard => {
                gdn_k.gdn_recurrent_step(sink, &rec, gdn_kh, env.gate_type, None, &[])?;
            }
            GdnRecurrentMode::PingPongM2(..) => {
                gdn_k.gdn_recurrent_m2_pingpong(sink, &rec, gdn_kh, env.gate_type, None, &[])?;
            }
            GdnRecurrentMode::PingPongBatched(..) => {
                gdn_k.gdn_recurrent_batched_pingpong(
                    sink,
                    &rec,
                    gdn_kh,
                    env.gate_type,
                    None,
                    &[],
                )?;
            }
            GdnRecurrentMode::Chunked => {
                let p = GdnChunkedPrefillParams {
                    qkv_conv: rec.qkv_conv,
                    z: rec.z,
                    a: rec.a,
                    b: rec.b,
                    a_log: rec.a_log,
                    dt_bias: rec.dt_bias,
                    norm_w: rec.norm_w,
                    rec_state: rec.rec_src,
                    out: rec.out,
                    m: rec.m,
                    num_v_heads: rec.num_v_heads,
                    eps: rec.eps,
                    q_scale: rec.q_scale,
                    ..Default::default()
                };
                gdn_k.gdn_chunked_prefill(sink, &p, gdn_kh, env.gate_type)?;
            }
        }
    }
    Ok(())
}
