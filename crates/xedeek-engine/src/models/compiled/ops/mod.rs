//! Deep stateless primitive dispatcher module for [`super::CompiledEngine`].

mod attn;
mod attnres;
pub(crate) mod dhc;
pub(crate) mod dsa;
pub(crate) mod ffn;
pub(crate) mod gdn;
mod gdp;
pub(crate) mod mamba2;
mod mla;
pub(crate) mod ple;
pub(crate) mod qsa;
mod wide_res;

use bytemuck::cast_slice;
use xedeek_gpu::{
    ComputeSink, DeviceArena, Gqa64SinkKernels, ImmediateList, L0Runtime, MiscKernels,
    PinnedHostBuffer,
};

use crate::causal_target::{AuxCaptureBuf, DevSlice};
use crate::linear_dispatch::LinearWeight;
use crate::models::causal::rmsnorm_f16_typed;
use crate::moe::{
    MoeExecutor, MoeGpuCtx, RouteProbe, RoutedStep, SplitMoeScratch, SplitRoutedStep,
};
use crate::telemetry::op_profiler::{OP_TAG_ATTN_GQA, OP_TAG_NORM_RESIDUAL};
use crate::EngineError;

use super::{
    args, ws_slot, CompiledDispatchCtx, CompiledLmMode, CompiledMoeAct, FusedOp, MoeLayerWeights,
    NemoChonkBlockProbe, TieredKvDevice, WsSlot,
};

pub(crate) use attn::MutableDecodePatch;
pub(crate) use attnres::dispatch_attnres_lm_row;
use ffn::dispatch_resident_compiled_moe;
#[cfg(test)]
use ffn::dispatch_resident_split_mxfp4;
#[cfg(test)]
pub(crate) use gdn::encode_gdn_replay_layer_ptrs;
pub(crate) use gdn::{dispatch_snapshot_gdn_slot0, GdnSpecRollback};

/// Normalizes an [`super::ExecBatch`] into `(slots, positions, per_slot_m)` for recurrent mixers
/// (GDN and Mamba-2) and rejects batches exceeding `MAX_COMPILED_BATCH_SIZE`.
pub(crate) fn resolve_recurrent_batch<'a>(
    batch: super::ExecBatch<'a>,
    single_slot: &'a mut [usize; 1],
    single_pos: &'a mut [usize; 1],
    label: &str,
) -> Result<(&'a [usize], &'a [usize], i32), EngineError> {
    let (slots, ps, step_m) = match batch {
        super::ExecBatch::Single {
            slot, m, pos_start, ..
        } => {
            single_slot[0] = slot;
            single_pos[0] = pos_start;
            (&single_slot[..], &single_pos[..], m as i32)
        }
        super::ExecBatch::Multi { slots, positions } => (slots, positions, 1),
    };
    if slots.len() > super::MAX_COMPILED_BATCH_SIZE {
        return Err(EngineError::Runtime(format!(
            "{label} batch {} > {}",
            slots.len(),
            super::MAX_COMPILED_BATCH_SIZE
        )));
    }
    Ok((slots, ps, step_m))
}

pub(crate) type MockMoeHook<'a, S> =
    &'a dyn Fn(&CompiledDispatchCtx<'_>, &mut S, &RoutedStep<'_>) -> Result<(), EngineError>;

/// Optional block-probe capture state attached only during `CompiledEngine::forward_with_probes`.
pub(crate) struct WideProbeCapture<'a> {
    pub(crate) stage: &'a mut PinnedHostBuffer,
    pub(crate) probes: &'a mut Vec<NemoChonkBlockProbe>,
    pub(crate) last_moe_probe: Option<RouteProbe>,
}

/// Zero-cost backend separating GPU compute submission from hybrid CPU/GPU `MoeExecutor`,
/// optional speculative `AuxCaptureBuf`, and optional WideResidual block probes.
pub(crate) enum CompiledBackend<'a, S: ComputeSink + ?Sized = ImmediateList> {
    Live(
        &'a mut L0Runtime,
        Option<&'a mut MoeExecutor>,
        &'a mut AuxCaptureBuf,
        &'a mut u64,
        Option<WideProbeCapture<'a>>,
        Option<&'a mut TieredKvDevice>,
        Option<(
            &'a mut crate::telemetry::step_metrics::EngineStepTracker,
            u64,
        )>,
    ),
    Sink(&'a mut S, Option<MockMoeHook<'a, S>>),
}

impl<S: ComputeSink + ?Sized> CompiledBackend<'_, S> {
    pub(crate) fn capture_aux(
        &mut self,
        ctx: &CompiledDispatchCtx<'_>,
        layer: usize,
    ) -> Result<(), EngineError> {
        if let Self::Live(rt, _, aux, ..) = self {
            aux.capture_layer(
                ctx.catalog,
                rt.compute()?,
                layer,
                ctx.ws.d_residual.addr(),
                ctx.batch.m() as i32,
            )?;
        }
        Ok(())
    }

    pub(crate) fn exec_routed_moe(
        &mut self,
        ctx: &mut CompiledDispatchCtx<'_>,
        step: &RoutedStep<'_>,
        mw: &MoeLayerWeights,
        act: CompiledMoeAct,
    ) -> Result<(), EngineError> {
        match self {
            Self::Live(rt, mx_opt, _, total_lt, ..) => {
                **total_lt += step.m as u64;
                let mx = mx_opt
                    .as_deref_mut()
                    .ok_or_else(|| EngineError::Runtime("missing MoeExecutor".into()))?;
                if mx.runtime_meta().0 == ctx.cfg.moe.num_experts as usize
                    && !matches!(ctx.kv, super::CompiledKvView::Paged(_))
                    && dispatch_resident_compiled_moe(ctx, rt.compute()?, step, mw, act)?
                {
                    return Ok(());
                }
                let mut gpu = args!(MoeGpuCtx; weight_arena: ctx.weight_arena, ws_arena: ctx.ws_arena, runtime: rt, catalog: ctx.catalog);
                mx.exec_routed(step, &mut gpu)
            }
            Self::Sink(s, custom_moe) => {
                if let Some(f) = custom_moe {
                    return f(ctx, *s, step);
                }
                dispatch_resident_compiled_moe(ctx, *s, step, mw, act)?
                    .then_some(())
                    .ok_or_else(|| EngineError::Runtime("resident MoE sink fallback".into()))
            }
        }
    }

    pub(crate) fn begin_split_route(
        &mut self,
        ws_arena: &DeviceArena,
        sc: &SplitMoeScratch,
        m: usize,
    ) -> Result<(), EngineError> {
        if let Self::Live(rt, mx_opt, ..) = self {
            let mx = mx_opt
                .as_deref_mut()
                .ok_or_else(|| EngineError::Runtime("missing MoeExecutor".into()))?;
            mx.begin_split_route_d2h(ws_arena, rt.compute()?, sc, m)?;
        }
        Ok(())
    }

    pub(crate) fn finish_split_routed(
        &mut self,
        ctx: &mut CompiledDispatchCtx<'_>,
        step: &SplitRoutedStep<'_>,
    ) -> Result<(DevSlice, Option<RouteProbe>), EngineError> {
        match self {
            Self::Live(rt, mx_opt, _, total_lt, ..) => {
                **total_lt += step.m as u64;
                let mx = mx_opt
                    .as_deref_mut()
                    .ok_or_else(|| EngineError::Runtime("missing MoeExecutor".into()))?;
                let mut gpu = args!(MoeGpuCtx; weight_arena: ctx.weight_arena, ws_arena: ctx.ws_arena, runtime: rt, catalog: ctx.catalog);
                mx.finish_split_routed(step, &mut gpu)
            }
            #[cfg(test)]
            Self::Sink(s, _) => Ok((dispatch_resident_split_mxfp4(ctx, *s, step)?, None)),
            #[cfg(not(test))]
            Self::Sink(_, _) => Err(EngineError::Runtime(
                "SplitPhase Latent MoE sink unsupported".into(),
            )),
        }
    }

    pub(crate) fn set_last_moe_probe(&mut self, probe: Option<RouteProbe>) {
        if let Self::Live(_, _, _, _, Some(cap), ..) = self {
            cap.last_moe_probe = probe;
        }
    }

    pub(crate) fn capture_wide_probe(
        &mut self,
        ctx: &CompiledDispatchCtx<'_>,
        bid: usize,
    ) -> Result<(), EngineError> {
        let Self::Live(rt, _, _, _, Some(cap), ..) = self else {
            return Ok(());
        };
        let (m, dim) = (ctx.batch.m(), ctx.cfg.hidden_size as usize);
        let (bytes, list) = (3 * dim * 4, rt.compute()?);
        ctx.ws.d_streams.offset_bytes((m - 1) * bytes).copy_d2h(
            ctx.ws_arena,
            list,
            cap.stage,
            0,
            bytes,
            None,
            &[],
        )?;
        list.synchronize()?;
        let s_f32: &[f32] = cast_slice(&cap.stage.as_bytes()[..bytes]);
        let mut streams_l2 = [0.0f32; 3];
        for (s, dst) in streams_l2.iter_mut().enumerate() {
            *dst = s_f32[s * dim..(s + 1) * dim]
                .iter()
                .map(|&v| f64::from(v) * f64::from(v))
                .sum::<f64>()
                .sqrt() as f32;
        }
        let (moe_top_ids, moe_top_wts) = cap.last_moe_probe.take().unwrap_or_default();
        cap.probes.push(args!(NemoChonkBlockProbe; block_idx: bid, moe_top_ids: moe_top_ids, moe_top_wts: moe_top_wts, streams_l2: streams_l2));
        Ok(())
    }
}

fn ctx_rmsnorm<S: ComputeSink + ?Sized>(
    ctx: &mut CompiledDispatchCtx<'_>,
    sink: &mut S,
    (src, w, dst, m): (DevSlice, DevSlice, DevSlice, i32),
) -> Result<(), EngineError> {
    rmsnorm_f16_typed(
        ctx.catalog,
        sink,
        ctx.ws_arena,
        ctx.weight_arena,
        src,
        w,
        dst,
        m,
        ctx.cfg.hidden_size as i32,
        ctx.cfg.rms_norm_eps,
    )
}

fn ctx_linear<S: ComputeSink + ?Sized>(
    ctx: &mut CompiledDispatchCtx<'_>,
    sink: &mut S,
    w: &LinearWeight,
    io: (DevSlice, DevSlice),
) -> Result<(), EngineError> {
    Ok(w.linear_f16(
        ctx.catalog,
        sink,
        ctx.weight_arena,
        ctx.ws_arena,
        io,
        ctx.batch.m() as i32,
    )?)
}

fn pad_rows<S: ComputeSink + ?Sized>(
    ctx: &CompiledDispatchCtx<'_>,
    sink: &mut S,
    (src, dst, sc, dc): (DevSlice, DevSlice, i32, i32),
) -> Result<(), EngineError> {
    Ok(Gqa64SinkKernels::new(ctx.catalog).zero_pad_rows_f16(
        sink,
        src.addr(),
        dst.addr(),
        ctx.batch.m() as i32,
        sc,
        dc,
        None,
        &[],
    )?)
}

fn res_add<S: ComputeSink + ?Sized>(
    ctx: &mut CompiledDispatchCtx<'_>,
    sink: &mut S,
    acc: WsSlot,
    addend: WsSlot,
) -> Result<(), EngineError> {
    let (m, h) = (ctx.batch.m(), ctx.cfg.hidden_size as usize);
    let mut sc = ctx.ws_arena.disjoint_scope();
    let (a, b) = (
        ws_slot(ctx.ws, acc).borrow_mut::<u16>(&mut sc, m * h)?,
        ws_slot(ctx.ws, addend).borrow_ref::<u16>(&mut sc, m * h)?,
    );
    Ok(MiscKernels::new(ctx.catalog).residual_add_f16_inplace(
        sink,
        a,
        b,
        m as i32,
        h as i32,
        None,
        &[],
    )?)
}

fn dispatch_final_norm<S: ComputeSink + ?Sized>(
    ctx: &mut CompiledDispatchCtx<'_>,
    sink: &mut S,
    (src, norm, nd): (WsSlot, u16, WsSlot),
) -> Result<(), EngineError> {
    if matches!(ctx.lm_mode, CompiledLmMode::Skip) {
        return Ok(());
    }
    let (m, h, all) = (
        ctx.batch.m(),
        ctx.cfg.hidden_size as usize,
        matches!(ctx.lm_mode, CompiledLmMode::AllRows),
    );
    let (r_src, r_dst, r_m) = if all {
        (
            ws_slot(ctx.ws, src),
            if ctx.pad_k > h && m == 1 {
                ctx.ws.d_norm_pad_m1
            } else {
                ctx.ws.d_norm
            },
            m as i32,
        )
    } else {
        (
            ws_slot(ctx.ws, src).offset_bytes((m - 1) * h * 2),
            if ctx.pad_k > h {
                ctx.ws.d_norm_pad_m1
            } else {
                ws_slot(ctx.ws, nd)
            },
            1,
        )
    };
    sink.set_profile_tag(OP_TAG_NORM_RESIDUAL);
    ctx_rmsnorm(
        ctx,
        sink,
        (r_src, ctx.norm_weights[norm as usize], r_dst, r_m),
    )?;
    if all && ctx.pad_k > h && m > 1 {
        sink.append_barrier()?;
        pad_rows(
            ctx,
            sink,
            (ctx.ws.d_norm, ctx.ws.d_norm_pad, h as i32, ctx.pad_k as i32),
        )?;
    }
    Ok(())
}

fn dispatch_moe_sconv_backend<S: ComputeSink + ?Sized>(
    ctx: &mut CompiledDispatchCtx<'_>,
    backend: &mut CompiledBackend<'_, S>,
    l: u16,
    v: u16,
) -> Result<(), EngineError> {
    match backend {
        CompiledBackend::Live(rt, Some(mx), _, total_lt, ..) => {
            **total_lt += ctx.batch.m() as u64;
            attnres::dispatch_moe_sconv_block_live(ctx, rt, mx, l, v)
        }
        CompiledBackend::Live(rt, ..) => {
            attnres::dispatch_moe_sconv_block(ctx, rt.compute()?, l, v)
        }
        CompiledBackend::Sink(sink, _) => attnres::dispatch_moe_sconv_block(ctx, *sink, l, v),
    }
}

/// Dispatches a single static [`FusedOp`] instruction onto `backend`.
pub(crate) fn dispatch_fused_op<S: ComputeSink + ?Sized>(
    op: FusedOp,
    ctx: &mut CompiledDispatchCtx<'_>,
    backend: &mut CompiledBackend<'_, S>,
) -> Result<(), EngineError> {
    if ctx.capture_aux {
        if let FusedOp::RmsNorm { norm, .. } | FusedOp::FusedFinalNormLmHead { norm, .. } = op {
            if norm % 2 == 0 {
                backend.capture_aux(ctx, (norm / 2) as usize)?;
            }
        }
    }
    match op {
        FusedOp::MoeBlock {
            layer,
            moe_idx,
            src,
            acc,
            router,
            act,
        } => {
            return ffn::dispatch_moe(ctx, backend, (layer, moe_idx, src, acc, router, act));
        }
        FusedOp::LatentMoeRoute(l, _, s) => {
            return ffn::dispatch_latent_moe_route(ctx, backend, l, s)
        }
        FusedOp::LatentMoeFinish(l, _, d) => {
            let probe = ffn::dispatch_latent_moe_finish(
                ctx,
                backend,
                l,
                d,
                ctx.probe_blocks.contains(&(l as usize)),
            )?;
            backend.set_last_moe_probe(probe);
            return Ok(());
        }
        FusedOp::DhcMoeBlock { layer, .. } => {
            return match backend {
                CompiledBackend::Live(rt, mx_opt, _, total_lt, _, _, tracker) => {
                    **total_lt += ctx.batch.m() as u64;
                    let mx = mx_opt
                        .as_deref_mut()
                        .ok_or_else(|| EngineError::Runtime("missing MoeExecutor".into()))?;
                    let tr = tracker.as_mut().map(|(t, b)| (&mut **t, *b));
                    dhc::run_live_dhc_moe(ctx, rt, mx, tr, layer as usize)
                }
                CompiledBackend::Sink(s, _) => {
                    let l = layer as usize;
                    let pm = *ctx.layers[l].packed_moe(layer)?;
                    let mlp_hc = ctx.dhc_hc[l][1];
                    let ne = ctx.cfg.moe.num_experts as usize;
                    let d_slot_row = ctx.addrs.slot_table + (l * ne * 2) as u64;
                    dhc::dispatch_resident_dhc_moe(
                        (ctx.catalog, ctx.cfg, ctx.weight_arena, ctx.ws_arena, ctx.ws),
                        *s,
                        &mlp_hc,
                        &pm,
                        (
                            ctx.dhc_exec.moe_quants,
                            ctx.nvfp4_seq,
                            ctx.moe_top_p,
                            ctx.moe_min_k,
                        ),
                        (l, ctx.batch.m(), d_slot_row),
                        None,
                        (0, 0),
                        (true, ctx.dhc_exec.allow_fuse_hc),
                    )
                    .map(|_| ())
                }
            };
        }
        FusedOp::DsaAttention(l, di, s, d) => {
            return match backend {
                CompiledBackend::Live(rt, _, _, _, _, Some(tkv), _) => {
                    dsa::dispatch_dsa_attention_live(ctx, rt, tkv, (l, di, s, d))
                }
                CompiledBackend::Live(rt, ..) => {
                    dsa::dispatch_dsa_attention_sink(ctx, rt.compute()?, (l, di, s, d))
                }
                CompiledBackend::Sink(sink, _) => {
                    dsa::dispatch_dsa_attention_sink(ctx, *sink, (l, di, s, d))
                }
            };
        }
        FusedOp::MoeSconvBlock(l, v) => {
            return dispatch_moe_sconv_backend(ctx, backend, l, v);
        }
        _ => {}
    }
    match backend {
        CompiledBackend::Live(rt, ..) => dispatch_non_moe(op, ctx, rt.compute()?)?,
        CompiledBackend::Sink(s, _) => dispatch_non_moe(op, ctx, *s)?,
    }
    if let FusedOp::WideResWrite(l, _, _, _, true) = op {
        if ctx.probe_blocks.contains(&(l as usize)) {
            backend.capture_wide_probe(ctx, l as usize)?;
        }
    }
    Ok(())
}

#[expect(clippy::too_many_lines, reason = "central FusedOp dispatch table")]
fn dispatch_non_moe<S: ComputeSink + ?Sized>(
    op: FusedOp,
    ctx: &mut CompiledDispatchCtx<'_>,
    sink: &mut S,
) -> Result<(), EngineError> {
    let (ws, m) = (ctx.ws, ctx.batch.m() as i32);
    match op {
        FusedOp::EmbedLookup { .. }
        | FusedOp::LmHeadArgmax { .. }
        | FusedOp::Rope { .. }
        | FusedOp::MoeBlock { .. }
        | FusedOp::LatentMoeRoute(..)
        | FusedOp::LatentMoeFinish(..)
        | FusedOp::PleInject { .. }
        | FusedOp::DhcMoeBlock { .. }
        | FusedOp::DsaAttention(..)
        | FusedOp::MoeSconvBlock(..) => Ok(()),
        FusedOp::DhcInputMix {
            layer,
            is_mlp,
            src,
            dst,
            ..
        } => dhc::dispatch_dhc_input_mix(ctx, sink, (layer, is_mlp, src, dst)),
        FusedOp::DhcBlockInject { layer, block_out } => {
            dhc::dispatch_dhc_block_inject(ctx, sink, (layer, block_out))
        }
        FusedOp::DhcFinalCollapse { src, dst } => {
            dhc::dispatch_dhc_final_collapse(ctx, sink, (src, dst))
        }
        FusedOp::QsaAttention { layer, qsa_idx, .. } => {
            let l = layer as usize;
            let super::TokenMixerWeights::Qsa(qsa) = ctx.layers[l].token_mixer else {
                return Err(EngineError::Runtime(format!("layer {layer} missing QSA")));
            };
            let (has_gate, has_idx) = qsa::dispatch_qsa_qkv_gate_idx(
                ctx.catalog,
                sink,
                ctx.cfg,
                ctx.weight_arena,
                ctx.ws_arena,
                ctx.ws,
                &qsa,
                None,
                m,
                ctx.dhc_exec.use_planar_qkv,
            )?;
            sink.append_barrier()?;
            let st = qsa::qsa_row_strides(ctx.cfg);
            let (iters, rows) = ctx.batch.iters_per_m();
            let kv_q = ctx.kv.kv_quant();
            for bi in 0..iters {
                if bi > 0 {
                    sink.append_barrier()?;
                }
                let (slot, pos) = ctx.batch.slot_pos_at(bi);
                let addrs = qsa::qsa_row_addrs(st, ctx.ws, has_gate, None, bi);
                let kv = ctx.kv.resolve(ctx.state_arena, qsa_idx as usize, slot)?;
                let k_idx = ctx
                    .qsa_k_idx_planes
                    .get(qsa_idx as usize)
                    .and_then(|&id| ctx.state_arena.slice(id, slot))
                    .unwrap_or_default();
                let rope = ctx.addrs.rope_addrs_for_slot(slot);
                qsa::dispatch_dense_qsa_attn(
                    (ctx.catalog, ctx.cfg, ctx.weight_arena, ctx.ws, kv_q),
                    sink,
                    &qsa,
                    addrs,
                    (k_idx, kv, rope),
                    (
                        ctx.state_arena.max_ctx(),
                        ctx.state_arena.max_ctx(),
                        rows,
                        pos as i32,
                    ),
                    (has_idx, ctx.dhc_exec.use_split_gqa || iters > 1),
                )?;
            }
            sink.append_barrier()?;
            let attn_hc = ctx.dhc_hc[l][0];
            let fuse = dhc::dhc_mixer_fuses_hc(ctx.cfg, &ctx.layers[l], ctx.dhc_exec.allow_fuse_hc);
            dhc::dispatch_linear_or_hc_inject(
                (ctx.catalog, ctx.weight_arena, ctx.ws_arena, ctx.ws),
                sink,
                ctx.ws.d_attn_out,
                &qsa.o_proj,
                m,
                (
                    fuse,
                    attn_hc.post_addr(ctx.ws.d_hc_post),
                    attn_hc.post_stride(),
                ),
            )
        }
        FusedOp::RmsNorm { src, norm, dst } => {
            sink.set_profile_tag(OP_TAG_NORM_RESIDUAL);
            ctx_rmsnorm(
                ctx,
                sink,
                (
                    ws_slot(ws, src),
                    ctx.norm_weights[norm as usize],
                    ws_slot(ws, dst),
                    m,
                ),
            )
        }
        FusedOp::AddResidual { acc, addend } => {
            sink.set_profile_tag(OP_TAG_NORM_RESIDUAL);
            res_add(ctx, sink, acc, addend)
        }
        FusedOp::FusedResidualRmsNorm {
            acc,
            addend,
            norm,
            norm_dst,
        } => {
            sink.set_profile_tag(OP_TAG_NORM_RESIDUAL);
            res_add(ctx, sink, acc, addend)?;
            sink.append_barrier()?;
            ctx_rmsnorm(
                ctx,
                sink,
                (
                    ws_slot(ws, acc),
                    ctx.norm_weights[norm as usize],
                    ws_slot(ws, norm_dst),
                    m,
                ),
            )
        }
        FusedOp::ZeroPadRows {
            src,
            dst,
            src_cols,
            dst_cols,
        } => {
            sink.set_profile_tag(OP_TAG_NORM_RESIDUAL);
            pad_rows(
                ctx,
                sink,
                (
                    ws_slot(ws, src),
                    ws_slot(ws, dst),
                    i32::from(src_cols),
                    i32::from(dst_cols),
                ),
            )
        }
        FusedOp::QkvProj { layer, src, dst } => {
            sink.set_profile_tag(OP_TAG_ATTN_GQA);
            attn::dispatch_qkv_proj(ctx, sink, (layer, ws_slot(ws, src), ws_slot(ws, dst)))
        }
        FusedOp::KvWrite {
            layer,
            kv_idx,
            qkv,
            swa_ring_cap,
            ..
        } => {
            sink.set_profile_tag(OP_TAG_ATTN_GQA);
            attn::dispatch_kv_write(
                ctx,
                sink,
                (layer, kv_idx, ws_slot(ws, qkv), ws.d_q_rot, swa_ring_cap),
            )
        }
        FusedOp::FusedQkvRopeKvWrite {
            layer,
            kv_idx,
            src,
            qkv,
            q_rot,
            swa_ring_cap,
            ..
        } => {
            sink.set_profile_tag(OP_TAG_ATTN_GQA);
            let (dq, dr) = (ws_slot(ws, qkv), ws_slot(ws, q_rot));
            attn::dispatch_qkv_proj(ctx, sink, (layer, ws_slot(ws, src), dq))?;
            sink.append_barrier()?;
            attn::dispatch_kv_write(ctx, sink, (layer, kv_idx, dq, dr, swa_ring_cap))
        }
        FusedOp::GqaAttention {
            layer,
            kv_idx,
            q_rot,
            out,
            head_dim,
            swa_window,
            swa_ring_cap,
            ..
        } => {
            sink.set_profile_tag(OP_TAG_ATTN_GQA);
            attn::dispatch_gqa(
                ctx,
                sink,
                (
                    layer,
                    kv_idx,
                    ws_slot(ws, q_rot),
                    ws_slot(ws, out),
                    head_dim,
                    swa_window,
                    swa_ring_cap,
                ),
            )
        }
        FusedOp::GdnRecurrent {
            layer,
            gdn_idx,
            src,
            acc,
        } => gdn::dispatch_gdn_recurrent(ctx, sink, (layer, gdn_idx, src, acc)),
        FusedOp::Mamba2Recurrent {
            layer,
            mamba_idx,
            src,
            acc,
        } => mamba2::dispatch_mamba2_recurrent(ctx, sink, (layer, mamba_idx, src, acc)),
        FusedOp::MlaAttention {
            layer,
            visit,
            src,
            acc,
        } => mla::dispatch_mla_attention(ctx, sink, (layer, visit, src, acc)),
        FusedOp::LinearProj { layer, src, dst } => {
            attn::dispatch_oproj(ctx, sink, (layer, src, dst, false))
        }
        FusedOp::OProjAddResidual { layer, src, acc } => {
            attn::dispatch_oproj(ctx, sink, (layer, src, acc, true))
        }
        FusedOp::SharedExpert { layer, src, acc } => {
            ffn::dispatch_shared_expert(ctx, sink, (layer, src, acc))
        }
        FusedOp::DenseMlp { layer, src, acc } => {
            ffn::dispatch_dense_mlp(ctx, sink, (layer, src, acc))
        }
        FusedOp::FusedFinalNormLmHead {
            src,
            norm,
            norm_dst,
        } => dispatch_final_norm(ctx, sink, (src, norm, norm_dst)),
        FusedOp::LoopPassPrep(pi) => attnres::dispatch_loop_pass_prep(ctx, sink, pi),
        FusedOp::AttnResDepthNorm(l, bc, k, up) => {
            attnres::dispatch_attnres_depth_norm(ctx, sink, (l, bc, k, up))
        }
        FusedOp::SwaRelAttn {
            layer,
            visit,
            flags,
            swa_window,
            ..
        } => {
            attnres::dispatch_swa_rel_attn(ctx, sink, (layer, visit, flags.0, flags.1, swa_window))
        }
        FusedOp::OProjSconvRes(l, v, ar) => {
            attnres::dispatch_oproj_sconv_res(ctx, sink, (l, v, ar))
        }
        FusedOp::FusedAttnResFinalLmHead(bc) => attnres::dispatch_attnres_final_lm(ctx, sink, bc),
        FusedOp::WideResInit(s) => wide_res::dispatch_wide_res_init(ctx, sink, s),
        FusedOp::WideResReadNorm(l, r, d) => {
            wide_res::dispatch_wide_res_read_norm(ctx, sink, (l, r, d))
        }
        FusedOp::WideResWrite(l, r, s, e, _) => {
            wide_res::dispatch_wide_res_write(ctx, sink, (l, r, s, e))
        }
        FusedOp::WideResReadout => wide_res::dispatch_wide_res_readout(ctx, sink),
        FusedOp::GdpRecurrent(l, gi, s, d) => gdp::dispatch_gdp_recurrent(ctx, sink, (l, gi, s, d)),
        FusedOp::DenseRelu2Mlp(l, s, d) => ffn::dispatch_dense_relu2(ctx, sink, (l, s, d)),
        FusedOp::LatentSharedExpert(l, s, d) => {
            ffn::dispatch_latent_shared_expert(ctx, sink, (l, s, d))
        }
    }
}
