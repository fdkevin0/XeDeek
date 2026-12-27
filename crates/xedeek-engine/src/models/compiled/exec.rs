//! Zero-`Box<dyn>` static [`FusedOp`] interpreter, continuous-batching `B > 1` decode, and
//! Level Zero [`CommandListGraph`] recording/replay for [`CompiledEngine`].

use xedeek_core::ModelConfig;
use xedeek_l0::{
    CommandListGraph, CommandQueue, ComputeSink, DeviceArena, Gqa64SinkKernels, GraphArenaBindings,
    KernelCatalog, MiscKernels, Mxfp4Kernels,
};

use crate::causal_target::{DevSlice, ExpertQuant};
use crate::model_loader::stage_embed_to_dev;
use crate::models::causal::{rmsnorm_f16_typed, update_l1_cached_tokens, validate_batch_decode};
use crate::moe::{
    dispatch_resident_moe_step, HotExpertBiases, MoeActivation, MoeExecConfig, MoeMetaTarget,
    MoePass, ResidentMoeBufs, RoutedStep,
};
use crate::state::StateArena;
use crate::telemetry::op_profiler::{
    OP_TAG_ATTN_GQA, OP_TAG_DENSE_MLP, OP_TAG_MOE_ROUTER_PACK, OP_TAG_NORM_RESIDUAL,
};
use crate::EngineError;

use super::{
    compiled_max_groups, compiled_moe_scratch, ws_slot, CompiledDcBoxState, CompiledEngine,
    CompiledKvPlaneIds, CompiledLayerWeights, CompiledMoeAct, CompiledSparseOverride,
    CompiledWsSlices, FusedOp, WsSlot, GPT_OSS_SWIGLU_ALPHA,
};

/// Level Zero graph replay transport actually executed by [`CompiledEngine::replay_decode_step_graph`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ReplayPath {
    /// Replayed via `zeCommandListImmediateAppendCommandListsExp` on the immediate list.
    ImmediateExp,
    /// Replayed via `zeCommandQueueExecuteCommandLists` fallback queue.
    CommandQueue,
}

/// Static device addresses shared across all layers during [`execute_program`].
#[derive(Debug, Clone, Copy)]
pub(crate) struct CompiledStaticAddrs {
    pub(crate) rope_cos: u64,
    pub(crate) rope_sin: u64,
    pub(crate) page_table: u64,
    pub(crate) slot_table: u64,
}

/// Batch / sequence addressing passed into [`execute_program`].
#[derive(Debug, Clone, Copy)]
pub(crate) enum ExecBatch<'a> {
    /// Single sequence slot (`M = 1` decode or `M > 1` prefill chunk).
    Single {
        slot: usize,
        m: usize,
        pos_start: usize,
    },
    /// Continuous-batching `B >= 1` decode step across distinct active slots.
    Multi {
        slots: &'a [usize],
        positions: &'a [usize],
    },
}

impl ExecBatch<'_> {
    #[inline]
    pub(crate) const fn m(self) -> usize {
        match self {
            Self::Single { m, .. } => m,
            Self::Multi { slots, .. } => slots.len(),
        }
    }
}

/// Source of optional per-`(visit, slot)` `DC-Box` sparse page-table overrides.
#[derive(Clone, Copy)]
pub(crate) enum SparseOverrideSource<'a> {
    None,
    DcBox(&'a CompiledDcBoxState),
    #[cfg(test)]
    Slice(&'a [Option<CompiledSparseOverride>], usize),
}

impl SparseOverrideSource<'_> {
    fn get(self, visit: usize, slot: usize) -> Option<CompiledSparseOverride> {
        match self {
            Self::None => None,
            Self::DcBox(dc) => dc.sparse_override(visit, slot),
            #[cfg(test)]
            Self::Slice(s, max_slots) => s.get(visit * max_slots + slot).copied().flatten(),
        }
    }
}

/// Borrowed execution context for [`execute_program`] (zero heap allocations, zero `Box<dyn>`).
pub(crate) struct CompiledDispatchCtx<'a> {
    pub(crate) catalog: &'a KernelCatalog,
    pub(crate) cfg: &'a ModelConfig,
    pub(crate) weight_arena: &'a DeviceArena,
    pub(crate) state_arena: &'a StateArena,
    pub(crate) ws_arena: &'a mut DeviceArena,
    pub(crate) norm_weights: &'a [DevSlice],
    pub(crate) layers: &'a [CompiledLayerWeights],
    pub(crate) kv_planes: &'a [CompiledKvPlaneIds],
    pub(crate) ws: &'a CompiledWsSlices,
    pub(crate) addrs: CompiledStaticAddrs,
    pub(crate) sparse_overrides: SparseOverrideSource<'a>,
    pub(crate) pad_k: usize,
    pub(crate) prefill_chunk_m: usize,
    pub(crate) batch: ExecBatch<'a>,
    pub(crate) compute_final_norm: bool,
    pub(crate) final_norm_all_rows: bool,
}

fn dispatch_kv_write_single<S: ComputeSink + ?Sized>(
    ctx: &CompiledDispatchCtx<'_>,
    sink: &mut S,
    (layer, visit, qkv, q_rot, swa_ring_cap): (u16, u16, DevSlice, DevSlice, i32),
    (slot, pos, m): (usize, usize, i32),
) -> Result<(), EngineError> {
    let lw = &ctx.layers[layer as usize];
    let kv = ctx.kv_planes[visit as usize].resolve(ctx.state_arena, slot)?;
    let p = xedeek_l0::QkvBiasRopeKvwrite64Params {
        qkv: qkv.addr(),
        qkv_bias: lw.qkv_bias.opt_addr().unwrap_or(0),
        rope_cos: ctx.addrs.rope_cos,
        rope_sin: ctx.addrs.rope_sin,
        q_out: q_rot.addr(),
        k_pages: kv.k_pages.addr(),
        k_scales: kv.k_scales.addr(),
        v_pages: kv.v_pages.addr(),
        v_scales: kv.v_scales.addr(),
        page_table: ctx.addrs.page_table,
        pos_start: pos as i32,
        n_heads: ctx.cfg.num_attention_heads as i32,
        n_kv: ctx.cfg.num_key_value_heads as i32,
        swa_ring_cap,
        ..Default::default()
    };
    Ok(Gqa64SinkKernels::new(ctx.catalog).qkv_bias_rope_kvwrite_64(sink, &p, m, None, &[])?)
}

fn dispatch_gqa_single<S: ComputeSink + ?Sized>(
    ctx: &CompiledDispatchCtx<'_>,
    sink: &mut S,
    (layer, visit, q_rot, out, swa_window, swa_ring_cap): (u16, u16, DevSlice, DevSlice, i32, i32),
    (slot, pos, m): (usize, usize, i32),
) -> Result<(), EngineError> {
    let lw = &ctx.layers[layer as usize];
    let kv = ctx.kv_planes[visit as usize].resolve(ctx.state_arena, slot)?;
    let sparse = (m == 1 && swa_window == 0)
        .then(|| ctx.sparse_overrides.get(visit as usize, slot))
        .flatten();
    let (page_table, eff_pos) = match sparse {
        Some(ov) => (ov.page_table_addr, ov.sparse_pos),
        None => (ctx.addrs.page_table, pos as i32),
    };
    let gqa_p = xedeek_l0::Gqa64SinkParams {
        q_rot: q_rot.addr(),
        k_pages: kv.k_pages.addr(),
        k_scales: kv.k_scales.addr(),
        v_pages: kv.v_pages.addr(),
        v_scales: kv.v_scales.addr(),
        page_table,
        sinks: lw.sinks.opt_addr().unwrap_or(0),
        out: out.addr(),
        m,
        pos_start: eff_pos,
        n_heads: ctx.cfg.num_attention_heads as i32,
        n_kv: ctx.cfg.num_key_value_heads as i32,
        swa_window,
        swa_ring_cap,
        ..Default::default()
    };
    let gqa = Gqa64SinkKernels::new(ctx.catalog);
    if m == 1 {
        gqa.gqa64_sink_decode(sink, &gqa_p, None, &[])?;
    } else {
        gqa.gqa64_sink_prefill(sink, &gqa_p, None, &[])?;
    }
    Ok(())
}

fn dispatch_moe_op<S: ComputeSink + ?Sized>(
    ctx: &CompiledDispatchCtx<'_>,
    sink: &mut S,
    layer: u16,
    src: WsSlot,
    acc: WsSlot,
    act: CompiledMoeAct,
) -> Result<(), EngineError> {
    let m = ctx.batch.m();
    let (m_i32, hidden) = (m as i32, ctx.cfg.hidden_size as i32);
    let lw = &ctx.layers[layer as usize];
    let d_norm = ws_slot(ctx.ws, src);
    let d_res = ws_slot(ctx.ws, acc);

    sink.set_profile_tag(OP_TAG_MOE_ROUTER_PACK);
    Mxfp4Kernels::new(ctx.catalog).gpt_oss_router_topk(
        sink,
        &xedeek_l0::GptOssRouterArgs {
            x: d_norm.addr(),
            router_w: lw.router_w.addr(),
            router_bias: lw.router_bias.opt_addr(),
            out_ids: ctx.ws.d_router_ids.addr(),
            out_wts: ctx.ws.d_router_wts.addr(),
            num_experts: ctx.cfg.moe.num_experts as i32,
            hidden,
            top_k: ctx.cfg.moe.num_experts_per_tok as i32,
            m: m_i32,
        },
        None,
        &[],
    )?;

    let moe_sc = compiled_moe_scratch(ctx.ws);
    let prefill_target = MoeMetaTarget::Flat {
        base: ctx.ws.d_moe_meta.addr(),
        max_groups: compiled_max_groups(ctx.cfg, ctx.prefill_chunk_m),
        max_m: ctx.prefill_chunk_m,
    };
    let activation = match act {
        CompiledMoeAct::SwiGlu => MoeActivation::SwiGlu {
            gate_cap: ctx.cfg.moe.swiglu_gate_cap,
            up_cap: ctx.cfg.moe.swiglu_up_cap,
        },
        CompiledMoeAct::GptOssSwiGlu => MoeActivation::GptOssSwiGlu {
            alpha: GPT_OSS_SWIGLU_ALPHA,
            limit: ctx.cfg.moe.swiglu_limit,
        },
    };
    let moe_cfg = MoeExecConfig {
        activation,
        ..MoeExecConfig::from_model_cfg(
            ctx.cfg,
            ctx.cfg.moe.num_experts as usize,
            (ExpertQuant::Mxfp4G32, ExpertQuant::Mxfp4G32),
            m,
            false,
        )
    };
    let pass = if m == 1 {
        MoePass::Decode
    } else {
        MoePass::Prefill
    };
    let ne = ctx.cfg.moe.num_experts as usize;
    let d_slot_row = ctx.addrs.slot_table + ((layer as usize) * ne * 2) as u64;
    let step = RoutedStep {
        moe_idx: layer as usize,
        m,
        hot: &lw.experts,
        sc: &moe_sc,
        d_norm,
        d_res,
        pass,
    };
    let bufs = ResidentMoeBufs {
        d_slot_row,
        d_batch_meta: None,
        prefill_target,
        biases: HotExpertBiases {
            gu: lw.experts_gu_bias.opt_addr(),
            dn: lw.experts_dn_bias.opt_addr(),
        },
    };
    let _ = dispatch_resident_moe_step(ctx.catalog, sink, &moe_cfg, &step, bufs)?;
    Ok(())
}

fn dispatch_final_norm_op<S: ComputeSink + ?Sized>(
    ctx: &mut CompiledDispatchCtx<'_>,
    sink: &mut S,
    src: WsSlot,
    norm: u16,
    norm_dst: WsSlot,
) -> Result<(), EngineError> {
    if !ctx.compute_final_norm {
        return Ok(());
    }
    let m = ctx.batch.m();
    let h = ctx.cfg.hidden_size as usize;
    let norm_w = ctx.norm_weights[norm as usize];
    let src_base = ws_slot(ctx.ws, src);
    sink.set_profile_tag(OP_TAG_NORM_RESIDUAL);
    if ctx.final_norm_all_rows {
        let rms_dst = if ctx.pad_k > h && m == 1 {
            ctx.ws.d_norm_pad_m1
        } else {
            ctx.ws.d_norm
        };
        rmsnorm_f16_typed(
            ctx.catalog,
            sink,
            ctx.ws_arena,
            ctx.weight_arena,
            src_base,
            norm_w,
            rms_dst,
            m as i32,
            h as i32,
            ctx.cfg.rms_norm_eps,
        )?;
        if ctx.pad_k > h && m > 1 {
            Gqa64SinkKernels::new(ctx.catalog).zero_pad_rows_f16(
                sink,
                ctx.ws.d_norm.addr(),
                ctx.ws.d_norm_pad.addr(),
                m as i32,
                h as i32,
                ctx.pad_k as i32,
                None,
                &[],
            )?;
        }
    } else {
        let last_src = src_base.offset_bytes((m - 1) * h * 2);
        let dst = if ctx.pad_k > h {
            ctx.ws.d_norm_pad_m1
        } else {
            ws_slot(ctx.ws, norm_dst)
        };
        rmsnorm_f16_typed(
            ctx.catalog,
            sink,
            ctx.ws_arena,
            ctx.weight_arena,
            last_src,
            norm_w,
            dst,
            1,
            h as i32,
            ctx.cfg.rms_norm_eps,
        )?;
    }
    Ok(())
}

/// Executes a pre-compiled static `&[FusedOp]` tape directly onto any [`ComputeSink`]
/// (`ImmediateList`, [`CommandListGraph`], or [`xedeek_l0::RecordingComputeSink`]).
#[expect(
    clippy::too_many_lines,
    reason = "single flat static FusedOp dispatch match with zero dynamic indirection"
)]
pub(crate) fn execute_program<S: ComputeSink + ?Sized>(
    ops: &[FusedOp],
    ctx: &mut CompiledDispatchCtx<'_>,
    sink: &mut S,
) -> Result<(), EngineError> {
    let m = ctx.batch.m();
    let (m_i32, h, q_dim, qkv_dim) = (
        m as i32,
        ctx.cfg.hidden_size as usize,
        ctx.cfg.q_dim() as usize,
        ctx.cfg.qkv_dim() as usize,
    );
    for &op in ops {
        match op {
            FusedOp::EmbedLookup { .. } | FusedOp::LmHeadArgmax { .. } | FusedOp::Rope { .. } => {}
            FusedOp::RmsNorm { src, norm, dst } => {
                sink.set_profile_tag(OP_TAG_NORM_RESIDUAL);
                rmsnorm_f16_typed(
                    ctx.catalog,
                    sink,
                    ctx.ws_arena,
                    ctx.weight_arena,
                    ws_slot(ctx.ws, src),
                    ctx.norm_weights[norm as usize],
                    ws_slot(ctx.ws, dst),
                    m_i32,
                    h as i32,
                    ctx.cfg.rms_norm_eps,
                )?;
            }
            FusedOp::AddResidual { acc, addend } => {
                sink.set_profile_tag(OP_TAG_NORM_RESIDUAL);
                let mut scope = ctx.ws_arena.disjoint_scope();
                let n = m * h;
                MiscKernels::new(ctx.catalog).residual_add_f16_inplace(
                    sink,
                    ws_slot(ctx.ws, acc).borrow_mut::<u16>(&mut scope, n)?,
                    ws_slot(ctx.ws, addend).borrow_ref::<u16>(&mut scope, n)?,
                    m_i32,
                    h as i32,
                    None,
                    &[],
                )?;
            }
            FusedOp::FusedResidualRmsNorm {
                acc,
                addend,
                norm,
                norm_dst,
            } => {
                sink.set_profile_tag(OP_TAG_NORM_RESIDUAL);
                {
                    let mut scope = ctx.ws_arena.disjoint_scope();
                    let n = m * h;
                    MiscKernels::new(ctx.catalog).residual_add_f16_inplace(
                        sink,
                        ws_slot(ctx.ws, acc).borrow_mut::<u16>(&mut scope, n)?,
                        ws_slot(ctx.ws, addend).borrow_ref::<u16>(&mut scope, n)?,
                        m_i32,
                        h as i32,
                        None,
                        &[],
                    )?;
                }
                rmsnorm_f16_typed(
                    ctx.catalog,
                    sink,
                    ctx.ws_arena,
                    ctx.weight_arena,
                    ws_slot(ctx.ws, acc),
                    ctx.norm_weights[norm as usize],
                    ws_slot(ctx.ws, norm_dst),
                    m_i32,
                    h as i32,
                    ctx.cfg.rms_norm_eps,
                )?;
            }
            FusedOp::ZeroPadRows {
                src,
                dst,
                src_cols,
                dst_cols,
            } => {
                sink.set_profile_tag(OP_TAG_NORM_RESIDUAL);
                Gqa64SinkKernels::new(ctx.catalog).zero_pad_rows_f16(
                    sink,
                    ws_slot(ctx.ws, src).addr(),
                    ws_slot(ctx.ws, dst).addr(),
                    m_i32,
                    i32::from(src_cols),
                    i32::from(dst_cols),
                    None,
                    &[],
                )?;
            }
            FusedOp::QkvProj { layer, src, dst } => {
                sink.set_profile_tag(OP_TAG_ATTN_GQA);
                ctx.layers[layer as usize].qkv.linear_f16(
                    ctx.catalog,
                    sink,
                    ctx.weight_arena,
                    ctx.ws_arena,
                    (ws_slot(ctx.ws, src), ws_slot(ctx.ws, dst)),
                    m_i32,
                )?;
            }
            FusedOp::KvWrite {
                layer,
                visit,
                qkv,
                swa_ring_cap,
            } => {
                sink.set_profile_tag(OP_TAG_ATTN_GQA);
                let (d_qkv, d_q_rot) = (ws_slot(ctx.ws, qkv), ctx.ws.d_q_rot);
                match ctx.batch {
                    ExecBatch::Single {
                        slot,
                        m: sm,
                        pos_start,
                    } => {
                        dispatch_kv_write_single(
                            ctx,
                            sink,
                            (layer, visit, d_qkv, d_q_rot, swa_ring_cap),
                            (slot, pos_start, sm as i32),
                        )?;
                    }
                    ExecBatch::Multi { slots, positions } => {
                        for i in 0..slots.len() {
                            dispatch_kv_write_single(
                                ctx,
                                sink,
                                (
                                    layer,
                                    visit,
                                    d_qkv.offset_bytes(i * qkv_dim * 2),
                                    d_q_rot.offset_bytes(i * q_dim * 2),
                                    swa_ring_cap,
                                ),
                                (slots[i], positions[i], 1),
                            )?;
                        }
                    }
                }
            }
            FusedOp::FusedQkvRopeKvWrite {
                layer,
                visit,
                src,
                qkv,
                q_rot,
                swa_ring_cap,
            } => {
                sink.set_profile_tag(OP_TAG_ATTN_GQA);
                let (d_qkv, d_q_rot) = (ws_slot(ctx.ws, qkv), ws_slot(ctx.ws, q_rot));
                ctx.layers[layer as usize].qkv.linear_f16(
                    ctx.catalog,
                    sink,
                    ctx.weight_arena,
                    ctx.ws_arena,
                    (ws_slot(ctx.ws, src), d_qkv),
                    m_i32,
                )?;
                match ctx.batch {
                    ExecBatch::Single {
                        slot,
                        m: sm,
                        pos_start,
                    } => {
                        dispatch_kv_write_single(
                            ctx,
                            sink,
                            (layer, visit, d_qkv, d_q_rot, swa_ring_cap),
                            (slot, pos_start, sm as i32),
                        )?;
                    }
                    ExecBatch::Multi { slots, positions } => {
                        for i in 0..slots.len() {
                            dispatch_kv_write_single(
                                ctx,
                                sink,
                                (
                                    layer,
                                    visit,
                                    d_qkv.offset_bytes(i * qkv_dim * 2),
                                    d_q_rot.offset_bytes(i * q_dim * 2),
                                    swa_ring_cap,
                                ),
                                (slots[i], positions[i], 1),
                            )?;
                        }
                    }
                }
            }
            FusedOp::GqaAttention {
                layer,
                visit,
                q_rot,
                out,
                swa_window,
                swa_ring_cap,
                ..
            } => {
                sink.set_profile_tag(OP_TAG_ATTN_GQA);
                let (d_q_rot, d_out) = (ws_slot(ctx.ws, q_rot), ws_slot(ctx.ws, out));
                match ctx.batch {
                    ExecBatch::Single {
                        slot,
                        m: sm,
                        pos_start,
                    } => {
                        dispatch_gqa_single(
                            ctx,
                            sink,
                            (layer, visit, d_q_rot, d_out, swa_window, swa_ring_cap),
                            (slot, pos_start, sm as i32),
                        )?;
                    }
                    ExecBatch::Multi { slots, positions } => {
                        for i in 0..slots.len() {
                            dispatch_gqa_single(
                                ctx,
                                sink,
                                (
                                    layer,
                                    visit,
                                    d_q_rot.offset_bytes(i * q_dim * 2),
                                    d_out.offset_bytes(i * q_dim * 2),
                                    swa_window,
                                    swa_ring_cap,
                                ),
                                (slots[i], positions[i], 1),
                            )?;
                        }
                    }
                }
            }
            FusedOp::LinearProj { layer, src, dst } => {
                sink.set_profile_tag(OP_TAG_ATTN_GQA);
                let lw = &ctx.layers[layer as usize];
                let o_io = (ws_slot(ctx.ws, src), ws_slot(ctx.ws, dst), lw.o_bias, false);
                lw.o_proj.linear_q8_bias_residual(
                    ctx.catalog,
                    sink,
                    ctx.weight_arena,
                    ctx.ws_arena,
                    o_io,
                    m_i32,
                )?;
            }
            FusedOp::OProjAddResidual { layer, src, acc } => {
                sink.set_profile_tag(OP_TAG_ATTN_GQA);
                let lw = &ctx.layers[layer as usize];
                let o_io = (ws_slot(ctx.ws, src), ws_slot(ctx.ws, acc), lw.o_bias, true);
                lw.o_proj.linear_q8_bias_residual(
                    ctx.catalog,
                    sink,
                    ctx.weight_arena,
                    ctx.ws_arena,
                    o_io,
                    m_i32,
                )?;
            }
            FusedOp::MoeBlock {
                layer,
                src,
                acc,
                act,
            } => {
                dispatch_moe_op(ctx, sink, layer, src, acc, act)?;
            }
            FusedOp::DenseMlp { layer, src, acc } => {
                sink.set_profile_tag(OP_TAG_DENSE_MLP);
                let Some((gate_up, down)) = ctx.layers[layer as usize].dense_mlp else {
                    return Err(EngineError::Runtime(format!(
                        "CompiledEngine layer {layer} missing DenseMlp weights"
                    )));
                };
                crate::linear_dispatch::dispatch_shared_gu_silu(
                    ctx.catalog,
                    sink,
                    gate_up.quant,
                    ws_slot(ctx.ws, src).addr(),
                    gate_up.w.addr(),
                    gate_up.s.addr(),
                    0,
                    None,
                    ctx.ws.d_moe_mid.addr(),
                    m_i32,
                    gate_up.out_features / 2,
                    gate_up.in_features,
                )?;
                let d_acc = ws_slot(ctx.ws, acc);
                down.linear_f16_residual(
                    ctx.catalog,
                    sink,
                    ctx.weight_arena,
                    ctx.ws_arena,
                    (ctx.ws.d_moe_mid, d_acc, Some(d_acc)),
                    m_i32,
                )?;
            }
            FusedOp::FusedFinalNormLmHead {
                src,
                norm,
                norm_dst,
            } => {
                dispatch_final_norm_op(ctx, sink, src, norm, norm_dst)?;
            }
        }
    }
    Ok(())
}

/// Records one [`CompiledProgram`] decode step into any [`ComputeSink`] and captures the
/// [`GraphArenaBindings`] of all referenced arenas for replay-time staleness checks.
pub(crate) fn record_decode_step_into_sink<S: ComputeSink + ?Sized>(
    ops: &[FusedOp],
    ctx: &mut CompiledDispatchCtx<'_>,
    sink: &mut S,
) -> Result<GraphArenaBindings, EngineError> {
    let mut bindings = GraphArenaBindings::new();
    bindings.bind(ctx.weight_arena.arena_id());
    bindings.bind(ctx.state_arena.arena_id());
    bindings.bind(ctx.ws_arena.arena_id());
    execute_program(ops, ctx, sink)?;
    Ok(bindings)
}

impl CompiledEngine {
    fn static_addrs(&self) -> CompiledStaticAddrs {
        CompiledStaticAddrs {
            rope_cos: self.static_bufs[0].device_addr(),
            rope_sin: self.static_bufs[1].device_addr(),
            page_table: self.static_bufs[2].device_addr(),
            slot_table: self.moe_exec.d_slot_table_addr(),
        }
    }

    /// Records a single-slot `M == 1` [`super::CompiledProgram`] decode step directly into a Level Zero
    /// [`CommandListGraph`] (`ComputeSink`), binding all live arena IDs and closing the graph.
    pub fn record_decode_step_graph(
        &mut self,
        slot: usize,
        pos: usize,
    ) -> Result<usize, EngineError> {
        if slot >= self.max_slots || pos >= self.max_ctx {
            return Err(EngineError::Runtime(format!(
                "CompiledEngine::record_decode_step_graph invalid slot={slot} pos={pos}"
            )));
        }
        let addrs = self.static_addrs();
        let ctx = self.runtime.context().clone();
        let graph = match self.graph_replay.graph.as_mut() {
            Some(g) => {
                g.reset()?;
                g
            }
            None => self
                .graph_replay
                .graph
                .insert(CommandListGraph::new_in_order(&ctx)?),
        };
        graph.bind_arena_id(self.weight_arena.arena_id());
        graph.bind_arena_id(self.state_arena.arena_id());
        graph.bind_arena_id(self.ws_arena.arena_id());
        let ops = self.program.ops_for_m(1);
        let mut dctx = CompiledDispatchCtx {
            catalog: &self.catalog,
            cfg: &self.cfg,
            weight_arena: &self.weight_arena,
            state_arena: &self.state_arena,
            ws_arena: &mut self.ws_arena,
            norm_weights: &self.norm_weights,
            layers: &self.layers,
            kv_planes: &self.kv_planes,
            ws: &self.ws,
            addrs,
            sparse_overrides: self
                .dc_box
                .as_ref()
                .map_or(SparseOverrideSource::None, SparseOverrideSource::DcBox),
            pad_k: self.pad_k,
            prefill_chunk_m: self.prefill_chunk_m,
            batch: ExecBatch::Single {
                slot,
                m: 1,
                pos_start: pos,
            },
            compute_final_norm: true,
            final_norm_all_rows: false,
        };
        let bindings = record_decode_step_into_sink(ops, &mut dctx, graph)?;
        for &id in bindings.bound_ids() {
            graph.bind_arena_id(id);
        }
        graph.close()?;
        let launches = graph.launch_count();
        self.graph_replay.recorded_key = Some((slot, pos));
        Ok(launches)
    }

    /// Replays the recorded [`CommandListGraph`] via `replay_on_immediate` when
    /// `immediate_append_exp` is supported, falling back cleanly to `replay_on_queue`.
    pub fn replay_decode_step_graph(&mut self) -> Result<ReplayPath, EngineError> {
        let live_ids = [
            self.weight_arena.arena_id(),
            self.state_arena.arena_id(),
            self.ws_arena.arena_id(),
        ];
        let graph = self.graph_replay.graph.as_ref().ok_or_else(|| {
            EngineError::Runtime(
                "no CommandListGraph recorded; call record_decode_step_graph first".into(),
            )
        })?;
        graph.verify_arena_ids(&live_ids)?;
        if graph.supports_immediate_replay() {
            let list = self.runtime.compute()?;
            graph.replay_on_immediate(list, None, &[])?;
            Ok(ReplayPath::ImmediateExp)
        } else {
            let l0_ctx = self.runtime.context().clone();
            let queue = match self.graph_replay.fallback_queue.as_mut() {
                Some(q) => q,
                None => self
                    .graph_replay
                    .fallback_queue
                    .insert(CommandQueue::new_compute(&l0_ctx)?),
            };
            graph.replay_on_queue(queue)?;
            queue.synchronize()?;
            Ok(ReplayPath::CommandQueue)
        }
    }

    pub(crate) fn forward_chunk_slot(
        &mut self,
        slot: usize,
        tokens: &[i32],
        pos_start: usize,
        compute_last: bool,
        want_logits: bool,
    ) -> Result<(i32, Option<Vec<f32>>), EngineError> {
        let m = tokens.len();
        if m == 0
            || m > self.prefill_chunk_m
            || slot >= self.max_slots
            || pos_start + m > self.max_ctx
        {
            return Err(EngineError::Runtime(format!(
                "CompiledEngine::forward_chunk_slot invalid slot={slot} m={m} pos={pos_start}"
            )));
        }
        let h = self.cfg.hidden_size as usize;
        let addrs = self.static_addrs();
        let list = self.runtime.compute()?;
        stage_embed_to_dev(
            &self.embed_tokens_f16,
            self.cfg.vocab_size,
            h,
            tokens,
            &mut self.h_embed_stage,
            &mut self.ws_arena,
            list,
            self.ws.d_residual,
        )?;
        let ops = self.program.ops_for_m(m);
        let mut dctx = CompiledDispatchCtx {
            catalog: &self.catalog,
            cfg: &self.cfg,
            weight_arena: &self.weight_arena,
            state_arena: &self.state_arena,
            ws_arena: &mut self.ws_arena,
            norm_weights: &self.norm_weights,
            layers: &self.layers,
            kv_planes: &self.kv_planes,
            ws: &self.ws,
            addrs,
            sparse_overrides: self
                .dc_box
                .as_ref()
                .map_or(SparseOverrideSource::None, SparseOverrideSource::DcBox),
            pad_k: self.pad_k,
            prefill_chunk_m: self.prefill_chunk_m,
            batch: ExecBatch::Single { slot, m, pos_start },
            compute_final_norm: compute_last,
            final_norm_all_rows: false,
        };
        execute_program(ops, &mut dctx, list)?;

        let st = &mut self.slots[slot];
        if pos_start == 0 {
            st.kv_high_water = 0;
        }
        update_l1_cached_tokens(&mut st.cached_tokens, pos_start, tokens);
        st.kv_high_water = st.kv_high_water.max(pos_start + m);
        if !compute_last {
            list.synchronize()?;
            return Ok((0, None));
        }
        let lm_dst = if self.pad_k > h {
            self.ws.d_norm_pad_m1
        } else {
            self.ws.d_norm
        };
        let lm_in = lm_dst.as_typed_ref::<u16>(&self.ws_arena, self.pad_k)?;
        self.lm_head
            .forward_last_token(&self.catalog, list, lm_in, want_logits)
    }

    pub(crate) fn forward_batch_decode(
        &mut self,
        slots: &[usize],
        tokens: &[i32],
        positions: &[usize],
        out_vals: &mut [f32],
        out_ids: &mut [i32],
    ) -> Result<(), EngineError> {
        let b = validate_batch_decode(
            "CompiledEngine",
            slots,
            tokens,
            positions,
            self.max_slots,
            self.max_ctx,
        )?;
        let h = self.cfg.hidden_size as usize;
        let addrs = self.static_addrs();
        let list = self.runtime.compute()?;
        stage_embed_to_dev(
            &self.embed_tokens_f16,
            self.cfg.vocab_size,
            h,
            tokens,
            &mut self.h_embed_stage,
            &mut self.ws_arena,
            list,
            self.ws.d_residual,
        )?;
        let ops = self.program.ops_for_m(b);
        let mut dctx = CompiledDispatchCtx {
            catalog: &self.catalog,
            cfg: &self.cfg,
            weight_arena: &self.weight_arena,
            state_arena: &self.state_arena,
            ws_arena: &mut self.ws_arena,
            norm_weights: &self.norm_weights,
            layers: &self.layers,
            kv_planes: &self.kv_planes,
            ws: &self.ws,
            addrs,
            sparse_overrides: self
                .dc_box
                .as_ref()
                .map_or(SparseOverrideSource::None, SparseOverrideSource::DcBox),
            pad_k: self.pad_k,
            prefill_chunk_m: self.prefill_chunk_m,
            batch: ExecBatch::Multi { slots, positions },
            compute_final_norm: true,
            final_norm_all_rows: true,
        };
        execute_program(ops, &mut dctx, list)?;
        for i in 0..b {
            let st = &mut self.slots[slots[i]];
            update_l1_cached_tokens(&mut st.cached_tokens, positions[i], &tokens[i..=i]);
            st.kv_high_water = st.kv_high_water.max(positions[i] + 1);
        }
        let lm_dst = if self.pad_k > h {
            if b == 1 {
                self.ws.d_norm_pad_m1
            } else {
                self.ws.d_norm_pad
            }
        } else {
            self.ws.d_norm
        };
        let lm_in = lm_dst.as_typed_ref::<u16>(&self.ws_arena, b * self.pad_k)?;
        self.lm_head
            .forward_verify_topk64(&self.catalog, list, lm_in, b, out_vals, out_ids)
    }
}
