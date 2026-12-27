//! Hybrid GPU-hot + CPU-cold forward pass (decode `M=1`, chunked prefill `M<=128`,
//! Shortcut MoE overlap with GPU mixer, and embedded Depth-3 MoE MTP) for [`NemoChonkTarget`].

use std::time::Instant;

use bytemuck::cast_slice;
use xedeek_core::ModelConfig;
use xedeek_l0::{
    ComputeSink, DeviceArena, DsaIndexerScoresArgs, DsaKvScatterArgs, DsaMqa256FwdParams,
    GdnConv1dArgs, GdnKernels, ImmediateList, KernelCatalog, L0Runtime, LayerNormF16Args,
    NemoChonkGdpStepParams, NemoChonkKernels, NemoChonkRouterParams, PinnedHostBuffer,
    WideResReadRmsNormArgs, WideResWriteArgs,
};

use crate::causal_target::{DevSlice, PrefixRestore};
use crate::kv::nvme_cache::l1_lcp_prefix_len;
use crate::linear_dispatch::LinearWeight;
use crate::model_loader::stage_embed_to_dev;
use crate::models::causal::{rmsnorm_f16_typed, run_prefill_chunks, update_l1_cached_tokens};
use crate::moe::{
    MoeExecutor, MoeGpuCtx, OwnedLayerExperts, RouteProbe, SplitMoeScratch, SplitRoutedStep,
};
use crate::telemetry::op_profiler::{
    OP_TAG_DENSE_MLP, OP_TAG_DSA_ATTN, OP_TAG_GDP_RECURRENT, OP_TAG_MOE_ROUTER_PACK,
    OP_TAG_MOE_W4_DN, OP_TAG_NORM_RESIDUAL, OP_TAG_SHARED_EXPERT,
};
use crate::EngineError;

use super::{
    nemochonk_moe_scratch, DsaWeights, GdpSnapSlices, GdpWeights, MoeWeights, NemoChonkBlockProbe,
    NemoChonkBlockWeights, NemoChonkFfnWeights, NemoChonkMixerWeights, NemoChonkProbeOutput,
    NemoChonkTarget, NemoChonkWsSlices, WideResConn, NEMOCHONK_DSA_MAX_SPLITS,
};

/// Monomorphized backend decoupling [`dispatch_nemochonk_trunk`] from live [`L0Runtime`] / [`MoeExecutor`].
pub(crate) trait NemoChonkLayerBackend {
    type Sink: ComputeSink + ?Sized;

    fn compute_sink(&mut self) -> Result<&mut Self::Sink, EngineError>;

    fn begin_split_route(
        &mut self,
        ws_arena: &DeviceArena,
        sc: &SplitMoeScratch,
        m: usize,
    ) -> Result<(), EngineError>;

    fn finish_split_routed(
        &mut self,
        catalog: &KernelCatalog,
        weight_arena: &mut DeviceArena,
        ws_arena: &mut DeviceArena,
        step: &SplitRoutedStep<'_>,
    ) -> Result<(DevSlice, Option<RouteProbe>), EngineError>;

    fn capture_block_probe(
        &mut self,
        _ws_arena: &DeviceArena,
        _d_streams: DevSlice,
        _bid: usize,
        _m: usize,
        _dim: usize,
        _moe_probe: Option<RouteProbe>,
    ) -> Result<(), EngineError> {
        Ok(())
    }
}

pub(super) struct LiveNemoChonkBackend<'a> {
    pub(super) runtime: &'a mut L0Runtime,
    pub(super) moe_exec: &'a mut MoeExecutor,
    pub(super) h_embed_stage: &'a mut PinnedHostBuffer,
    pub(super) probes: &'a mut Vec<NemoChonkBlockProbe>,
}

impl NemoChonkLayerBackend for LiveNemoChonkBackend<'_> {
    type Sink = ImmediateList;

    fn compute_sink(&mut self) -> Result<&mut ImmediateList, EngineError> {
        Ok(self.runtime.compute()?)
    }

    fn begin_split_route(
        &mut self,
        ws_arena: &DeviceArena,
        sc: &SplitMoeScratch,
        m: usize,
    ) -> Result<(), EngineError> {
        let list = self.runtime.compute()?;
        self.moe_exec.begin_split_route_d2h(ws_arena, list, sc, m)
    }

    fn finish_split_routed(
        &mut self,
        catalog: &KernelCatalog,
        weight_arena: &mut DeviceArena,
        ws_arena: &mut DeviceArena,
        step: &SplitRoutedStep<'_>,
    ) -> Result<(DevSlice, Option<RouteProbe>), EngineError> {
        let mut gpu = MoeGpuCtx {
            weight_arena,
            ws_arena,
            runtime: self.runtime,
            catalog,
        };
        self.moe_exec.finish_split_routed(step, &mut gpu)
    }

    fn capture_block_probe(
        &mut self,
        ws_arena: &DeviceArena,
        d_streams: DevSlice,
        bid: usize,
        m: usize,
        dim: usize,
        moe_probe: Option<RouteProbe>,
    ) -> Result<(), EngineError> {
        let bytes = 3 * dim * 4;
        let list = self.runtime.compute()?;
        d_streams.offset_bytes((m - 1) * bytes).copy_d2h(
            ws_arena,
            list,
            self.h_embed_stage,
            0,
            bytes,
            None,
            &[],
        )?;
        list.synchronize()?;
        let s_f32: &[f32] = cast_slice(&self.h_embed_stage.as_bytes()[..bytes]);
        let mut streams_l2 = [0.0f32; 3];
        for (s, dst) in streams_l2.iter_mut().enumerate() {
            let sq: f64 = s_f32[s * dim..(s + 1) * dim]
                .iter()
                .map(|&v| f64::from(v) * f64::from(v))
                .sum();
            *dst = sq.sqrt() as f32;
        }
        let (moe_top_ids, moe_top_wts) = moe_probe.unwrap_or_default();
        self.probes.push(NemoChonkBlockProbe {
            block_idx: bid,
            moe_top_ids,
            moe_top_wts,
            streams_l2,
        });
        Ok(())
    }
}

/// Borrowed execution context shared by live trunk, embedded MTP, and offline tests.
pub(crate) struct NemoChonkDispatchCtx<'a> {
    pub(crate) catalog: &'a KernelCatalog,
    pub(crate) cfg: &'a ModelConfig,
    pub(crate) weight_arena: &'a mut DeviceArena,
    pub(crate) ws_arena: &'a mut DeviceArena,
    pub(crate) ws: &'a NemoChonkWsSlices,
}

impl NemoChonkDispatchCtx<'_> {
    #[inline]
    pub(super) fn lin<S: ComputeSink + ?Sized>(
        &mut self,
        sink: &mut S,
        w: &LinearWeight,
        (x, y): (DevSlice, DevSlice),
        res: bool,
        m: i32,
    ) -> Result<(), EngineError> {
        Ok(w.linear_f16_residual(
            self.catalog,
            sink,
            self.weight_arena,
            self.ws_arena,
            (x, y, res.then_some(y)),
            m,
        )?)
    }

    #[inline]
    pub(super) fn norm<S: ComputeSink + ?Sized>(
        &mut self,
        sink: &mut S,
        (x, w, dst): (DevSlice, DevSlice, DevSlice),
        (m, cols): (i32, i32),
    ) -> Result<(), EngineError> {
        rmsnorm_f16_typed(
            self.catalog,
            sink,
            self.ws_arena,
            self.weight_arena,
            x,
            w,
            dst,
            m,
            cols,
            self.cfg.rms_norm_eps,
        )
    }

    #[inline]
    fn wide_read_norm<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        read_w: DevSlice,
        norm_w: DevSlice,
        out: DevSlice,
        m: i32,
    ) -> Result<(), EngineError> {
        Ok(NemoChonkKernels::new(self.catalog).wide_res_read_rmsnorm(
            sink,
            &WideResReadRmsNormArgs {
                streams: self.ws.d_streams.addr(),
                read_w: read_w.addr(),
                norm_w: norm_w.addr(),
                out: out.addr(),
                m,
                dim: self.cfg.hidden_size as i32,
                eps: self.cfg.rms_norm_eps,
            },
            None,
            &[],
        )?)
    }

    #[inline]
    fn wide_write<S: ComputeSink + ?Sized>(
        &self,
        sink: &mut S,
        conn: WideResConn,
        u: DevSlice,
        extra: Option<DevSlice>,
        m: i32,
    ) -> Result<(), EngineError> {
        Ok(NemoChonkKernels::new(self.catalog).wide_res_write(
            sink,
            &WideResWriteArgs {
                streams: self.ws.d_streams.addr(),
                u: u.addr(),
                extra: extra.map(DevSlice::addr),
                ret_w: conn.ret_w.addr(),
                write_w: conn.write_w.addr(),
                m,
                dim: self.cfg.hidden_size as i32,
            },
            None,
            &[],
        )?)
    }
}

fn run_gdp_mixer<S: ComputeSink + ?Sized>(
    ctx: &mut NemoChonkDispatchCtx<'_>,
    sink: &mut S,
    gdp: &GdpWeights,
    (m, pos_start): (i32, i32),
    state_snaps: Option<u64>,
) -> Result<(), EngineError> {
    let gdp_heads = ctx.cfg.nemochonk.gdp_num_heads as i32;
    let ws = *ctx.ws;
    ctx.lin(sink, &gdp.wqkv, (ws.d_attn_in, ws.d_qkv), false, m)?;
    ctx.lin(sink, &gdp.w_dbg, (ws.d_attn_in, ws.d_dbg), false, m)?;
    GdnKernels::new(ctx.catalog).gdn_conv1d_silu(
        sink,
        &GdnConv1dArgs {
            qkv_in: ws.d_qkv.addr(),
            conv_w: gdp.qkv_conv_w.addr(),
            conv_bias: None,
            conv_state: gdp.state.conv_state.addr(),
            qkv_out: ws.d_qkv_conv.addr(),
            m,
            channels: gdp_heads * 704,
            ring_pos_imm: pos_start,
            ring_pos_dev: None,
        },
        None,
        &[],
    )?;
    NemoChonkKernels::new(ctx.catalog).gdp_step(
        sink,
        &NemoChonkGdpStepParams {
            qkv_in: ws.d_qkv_conv.addr(),
            dbg_in: ws.d_dbg.addr(),
            a_log: gdp.a_log.addr(),
            dt_bias: gdp.dt_bias.addr(),
            o_norm_w: gdp.o_norm.addr(),
            state: gdp.state.rec_state.addr(),
            out: ws.d_mixer_mid.addr(),
            state_snaps: state_snaps.unwrap_or(0),
            m,
            n_heads: gdp_heads,
            norm_eps: ctx.cfg.rms_norm_eps,
            decay_lb: -1e30,
            ..Default::default()
        },
        None,
        &[],
    )?;
    ctx.lin(sink, &gdp.wo, (ws.d_mixer_mid, ws.d_mixer_out), false, m)
}

pub(super) fn run_dsa_kv_and_indexer_k<S: ComputeSink + ?Sized>(
    ctx: &mut NemoChonkDispatchCtx<'_>,
    sink: &mut S,
    dsa: &DsaWeights,
    (m, pos_start): (i32, i32),
) -> Result<(), EngineError> {
    let (n_heads, head_dim) = (ctx.cfg.num_attention_heads as i32, ctx.cfg.head_dim as i32);
    let idx_dim = ctx.cfg.nemochonk.dsa_idx_head_dim as i32;
    let q_dim = n_heads * head_dim;
    let ws = *ctx.ws;
    ctx.lin(sink, &dsa.wqkv, (ws.d_attn_in, ws.d_qkv), false, m)?;
    let nc = NemoChonkKernels::new(ctx.catalog);
    nc.dsa_kv_scatter(
        sink,
        &DsaKvScatterArgs {
            qkv_in: ws.d_qkv.addr(),
            k_cache: dsa.state.k_cache.addr(),
            v_cache: dsa.state.v_cache.addr(),
            m,
            q_dim,
            head_dim,
            qkv_stride: q_dim + 2 * head_dim,
            start_pos: pos_start,
        },
        None,
        &[],
    )?;
    ctx.lin(sink, &dsa.idx_wk, (ws.d_attn_in, ws.d_idx_k_raw), false, m)?;
    let ik_dst = dsa
        .state
        .ik_cache
        .offset_bytes((pos_start as usize) * (idx_dim as usize) * 2)
        .addr();
    nc.layernorm_f16(
        sink,
        &LayerNormF16Args {
            x: ws.d_idx_k_raw.addr(),
            w: dsa.idx_k_norm_w.addr(),
            b: dsa.idx_k_norm_b.addr(),
            out: ik_dst,
            m,
            dim: idx_dim,
            eps: ctx.cfg.nemochonk.dsa_idx_norm_eps,
        },
        None,
        &[],
    )?;
    Ok(())
}

fn run_dsa_indexer_topk<S: ComputeSink + ?Sized>(
    ctx: &mut NemoChonkDispatchCtx<'_>,
    sink: &mut S,
    dsa: &DsaWeights,
    (m, pos_start): (i32, i32),
) -> Result<u64, EngineError> {
    let nc_cfg = ctx.cfg.nemochonk;
    let total_len = pos_start + m;
    let dsa_topk = nc_cfg.dsa_topk as i32;
    if total_len <= dsa_topk {
        return Ok(0);
    }
    let (dim, idx_heads, idx_dim) = (
        ctx.cfg.hidden_size as i32,
        nc_cfg.dsa_idx_heads as i32,
        nc_cfg.dsa_idx_head_dim as i32,
    );
    let ws = *ctx.ws;
    let nc = NemoChonkKernels::new(ctx.catalog);
    nc.layernorm_f16(
        sink,
        &LayerNormF16Args {
            x: ws.d_attn_in.addr(),
            w: dsa.idx_q_norm_w.addr(),
            b: dsa.idx_q_norm_b.addr(),
            out: ws.d_idx_q_norm.addr(),
            m,
            dim,
            eps: nc_cfg.dsa_idx_norm_eps,
        },
        None,
        &[],
    )?;
    ctx.lin(sink, &dsa.idx_wq_b, (ws.d_idx_q_norm, ws.d_idx_q), false, m)?;
    ctx.lin(
        sink,
        &dsa.idx_weights_proj,
        (ws.d_attn_in, ws.d_idx_w),
        false,
        m,
    )?;
    nc.dsa_indexer_scores(
        sink,
        &DsaIndexerScoresArgs {
            iq: ws.d_idx_q.addr(),
            ik_cache: dsa.state.ik_cache.addr(),
            iw: ws.d_idx_w.addr(),
            scores_out: ws.d_idx_scores.addr(),
            q_len: m,
            kv_len: total_len,
            start_pos: pos_start,
            score_stride: total_len,
            iw_stride: (idx_heads as usize).next_multiple_of(16) as i32,
            inv_sqrt_hd: ((idx_heads * idx_dim) as f32).sqrt().recip(),
        },
        None,
        &[],
    )?;
    nc.dsa_radix_topk(
        sink,
        ws.d_idx_scores.addr(),
        ws.d_idx_topk.addr(),
        m,
        pos_start,
        total_len,
        dsa_topk,
        None,
        &[],
    )?;
    Ok(ws.d_idx_topk.addr())
}

pub(super) fn run_dsa_mixer<S: ComputeSink + ?Sized>(
    ctx: &mut NemoChonkDispatchCtx<'_>,
    sink: &mut S,
    dsa: &DsaWeights,
    (m, pos_start): (i32, i32),
) -> Result<(), EngineError> {
    run_dsa_kv_and_indexer_k(ctx, sink, dsa, (m, pos_start))?;
    let topk_ptr = run_dsa_indexer_topk(ctx, sink, dsa, (m, pos_start))?;
    let (n_heads, head_dim) = (ctx.cfg.num_attention_heads as i32, ctx.cfg.head_dim as i32);
    let dsa_topk = ctx.cfg.nemochonk.dsa_topk as i32;
    let ws = *ctx.ws;
    let nc = NemoChonkKernels::new(ctx.catalog);
    let eff_len = (pos_start + m).min(dsa_topk);
    let num_splits = if m == 1 && eff_len >= 128 {
        ((eff_len + 63) / 64).clamp(2, NEMOCHONK_DSA_MAX_SPLITS as i32)
    } else {
        1
    };
    nc.dsa_mqa256_fwd(
        sink,
        &DsaMqa256FwdParams {
            q_in: ws.d_qkv.addr(),
            k_cache: dsa.state.k_cache.addr(),
            v_cache: dsa.state.v_cache.addr(),
            topk_ids: topk_ptr,
            out: if num_splits == 1 {
                ws.d_mixer_mid.addr()
            } else {
                0
            },
            partial_o: if num_splits > 1 {
                ws.d_dsa_part_o.addr()
            } else {
                0
            },
            partial_ml: if num_splits > 1 {
                ws.d_dsa_part_ml.addr()
            } else {
                0
            },
            q_len: m,
            start_pos: pos_start,
            topk: dsa_topk,
            q_stride: n_heads * head_dim + 2 * head_dim,
            n_heads,
            num_splits,
            scale: (head_dim as f32).sqrt().recip(),
            ..Default::default()
        },
        None,
        &[],
    )?;
    if num_splits > 1 {
        nc.dsa_mqa256_split_reduce(
            sink,
            ws.d_dsa_part_o.addr(),
            ws.d_dsa_part_ml.addr(),
            ws.d_mixer_mid.addr(),
            m,
            n_heads,
            num_splits,
            None,
            &[],
        )?;
    }
    ctx.lin(sink, &dsa.wo, (ws.d_mixer_mid, ws.d_mixer_out), false, m)
}

pub(super) fn dispatch_shortcut_moe_route<B: NemoChonkLayerBackend>(
    ctx: &mut NemoChonkDispatchCtx<'_>,
    backend: &mut B,
    moe: &MoeWeights,
    m: usize,
) -> Result<(), EngineError> {
    let sc = nemochonk_moe_scratch(ctx.ws);
    {
        let sink = backend.compute_sink()?;
        sink.set_profile_tag(OP_TAG_MOE_ROUTER_PACK);
        NemoChonkKernels::new(ctx.catalog).router_topk(
            sink,
            &NemoChonkRouterParams {
                x: ctx.ws.d_shortcut_in.addr(),
                router_w: moe.router_w.addr(),
                router_bias: moe.router_bias.opt_addr().unwrap_or(0),
                out_ids: sc.d_router_ids.addr(),
                out_wts: sc.d_router_wts.addr(),
                num_experts: ctx.cfg.moe.num_experts as i32,
                hidden: ctx.cfg.hidden_size as i32,
                top_k: ctx.cfg.moe.num_experts_per_tok as i32,
                routed_scale: ctx.cfg.moe.route_scale,
                bias_in_score_space: u32::from(!ctx.cfg.nemochonk.router_bias_on_logits),
                m: m as i32,
                ..Default::default()
            },
            None,
            &[],
        )?;
        ctx.lin(
            sink,
            &moe.down_proj,
            (ctx.ws.d_shortcut_in, sc.d_x),
            false,
            m as i32,
        )?;
    }
    backend.begin_split_route(ctx.ws_arena, &sc, m)
}

pub(super) fn dispatch_shared_expert_ffn<S: ComputeSink + ?Sized>(
    ctx: &mut NemoChonkDispatchCtx<'_>,
    sink: &mut S,
    moe: &MoeWeights,
    m: usize,
) -> Result<(), EngineError> {
    let ws = *ctx.ws;
    let m_i32 = m as i32;
    sink.set_profile_tag(OP_TAG_SHARED_EXPERT);
    ctx.lin(
        sink,
        &moe.shared_w1,
        (ws.d_ffn_in, ws.d_shared_mid),
        false,
        m_i32,
    )?;
    NemoChonkKernels::new(ctx.catalog).clamped_relu2_inplace(
        sink,
        ws.d_shared_mid.addr(),
        (m * ctx.cfg.moe.moe_intermediate_size as usize) as i32,
        ctx.cfg.nemochonk.relu2_clamp_scale,
        None,
        &[],
    )?;
    ctx.lin(
        sink,
        &moe.shared_w2,
        (ws.d_shared_mid, ws.d_shared_out),
        false,
        m_i32,
    )
}

pub(super) fn finish_routed_moe<B: NemoChonkLayerBackend>(
    ctx: &mut NemoChonkDispatchCtx<'_>,
    backend: &mut B,
    moe: &MoeWeights,
    cold_override: Option<&OwnedLayerExperts>,
    m: usize,
    want_probe: bool,
) -> Result<Option<RouteProbe>, EngineError> {
    let sc = nemochonk_moe_scratch(ctx.ws);
    let (latent_src, probe_out) = backend.finish_split_routed(
        ctx.catalog,
        ctx.weight_arena,
        ctx.ws_arena,
        &SplitRoutedStep {
            moe_layer_idx: moe.moe_layer_idx,
            hot: &moe.hot,
            cold_override,
            sc: &sc,
            m,
            want_probe,
        },
    )?;
    let sink = backend.compute_sink()?;
    let (ws, m_i32, latent) = (*ctx.ws, m as i32, ctx.cfg.nemochonk.moe_latent_dim as i32);
    sink.set_profile_tag(OP_TAG_NORM_RESIDUAL);
    ctx.norm(
        sink,
        (latent_src, moe.expert_norm, ws.d_latent_norm),
        (m_i32, latent),
    )?;
    sink.set_profile_tag(OP_TAG_MOE_W4_DN);
    ctx.lin(
        sink,
        &moe.up_proj,
        (ws.d_latent_norm, ws.d_routed_out),
        false,
        m_i32,
    )?;
    Ok(probe_out)
}

fn dispatch_nemochonk_block<B: NemoChonkLayerBackend>(
    ctx: &mut NemoChonkDispatchCtx<'_>,
    backend: &mut B,
    blk: &NemoChonkBlockWeights,
    (bid, m, pos_start): (usize, usize, usize),
    gdp_snap: Option<u64>,
    want_probe: bool,
) -> Result<(), EngineError> {
    let (m_i32, dim, ws) = (m as i32, ctx.cfg.hidden_size as usize, *ctx.ws);
    {
        let sink = backend.compute_sink()?;
        sink.set_profile_tag(OP_TAG_NORM_RESIDUAL);
        ctx.wide_read_norm(
            sink,
            blk.attn_conn.read_w,
            blk.attn_norm,
            ws.d_attn_in,
            m_i32,
        )?;
        if let Some(moe) = blk.moe() {
            // Launch Shortcut MoE router + latent down_proj BEFORE mixer so cold CPU
            // MXFP4_G32 evaluation overlaps 100% with the GPU GDP/DSA mixer + shared expert.
            ctx.wide_read_norm(
                sink,
                moe.shortcut_read_w,
                moe.shortcut_norm,
                ws.d_shortcut_in,
                m_i32,
            )?;
        }
    }
    if let Some(moe) = blk.moe() {
        dispatch_shortcut_moe_route(ctx, backend, moe, m)?;
    }
    {
        let sink = backend.compute_sink()?;
        match &blk.mixer {
            NemoChonkMixerWeights::Gdp(gdp) => {
                sink.set_profile_tag(OP_TAG_GDP_RECURRENT);
                run_gdp_mixer(ctx, sink, gdp, (m_i32, pos_start as i32), gdp_snap)?;
            }
            NemoChonkMixerWeights::Dsa(dsa) => {
                sink.set_profile_tag(OP_TAG_DSA_ATTN);
                run_dsa_mixer(ctx, sink, dsa, (m_i32, pos_start as i32))?;
            }
        }
        sink.set_profile_tag(OP_TAG_NORM_RESIDUAL);
        ctx.wide_write(sink, blk.attn_conn, ws.d_mixer_out, None, m_i32)?;
        match &blk.ffn {
            NemoChonkFfnWeights::None => {}
            NemoChonkFfnWeights::Dense {
                conn,
                norm,
                weights,
            } => {
                ctx.wide_read_norm(sink, conn.read_w, *norm, ws.d_ffn_in, m_i32)?;
                sink.set_profile_tag(OP_TAG_DENSE_MLP);
                ctx.lin(
                    sink,
                    &weights.w1,
                    (ws.d_ffn_in, ws.d_dense_mid),
                    false,
                    m_i32,
                )?;
                NemoChonkKernels::new(ctx.catalog).clamped_relu2_inplace(
                    sink,
                    ws.d_dense_mid.addr(),
                    (m * ctx.cfg.intermediate_size as usize) as i32,
                    ctx.cfg.nemochonk.relu2_clamp_scale,
                    None,
                    &[],
                )?;
                ctx.lin(
                    sink,
                    &weights.w2,
                    (ws.d_dense_mid, ws.d_routed_out),
                    false,
                    m_i32,
                )?;
                sink.set_profile_tag(OP_TAG_NORM_RESIDUAL);
                ctx.wide_write(sink, *conn, ws.d_routed_out, None, m_i32)?;
            }
            NemoChonkFfnWeights::Moe {
                conn,
                norm,
                weights,
            } => {
                ctx.wide_read_norm(sink, conn.read_w, *norm, ws.d_ffn_in, m_i32)?;
                dispatch_shared_expert_ffn(ctx, sink, weights, m)?;
            }
        }
    }
    let moe_probe = if let Some((fc, moe)) = blk.moe_with_conn() {
        let p = finish_routed_moe(ctx, backend, moe, None, m, want_probe)?;
        let sink = backend.compute_sink()?;
        sink.set_profile_tag(OP_TAG_NORM_RESIDUAL);
        ctx.wide_write(sink, fc, ws.d_routed_out, Some(ws.d_shared_out), m_i32)?;
        p
    } else {
        None
    };
    if want_probe {
        backend.capture_block_probe(ctx.ws_arena, ws.d_streams, bid, m, dim, moe_probe)?;
    }
    Ok(())
}

/// Dispatches `wide_res_init`, all trunk blocks, and optional final Wide Residual readout
/// (`ws.d_last_h`) on any [`NemoChonkLayerBackend`].
pub(crate) fn dispatch_nemochonk_trunk<B: NemoChonkLayerBackend>(
    ctx: &mut NemoChonkDispatchCtx<'_>,
    backend: &mut B,
    blocks: &[NemoChonkBlockWeights],
    readout: Option<(DevSlice, DevSlice)>,
    (m, pos_start): (usize, usize),
    gdp_snaps: Option<&[GdpSnapSlices]>,
    probe_blocks: &[usize],
) -> Result<(), EngineError> {
    let (m_i32, dim, ws) = (m as i32, ctx.cfg.hidden_size as i32, *ctx.ws);
    let _ = ws
        .d_embed
        .as_typed_ref::<u16>(ctx.ws_arena, m * dim as usize)?;
    {
        let sink = backend.compute_sink()?;
        NemoChonkKernels::new(ctx.catalog).wide_res_init(
            sink,
            ws.d_embed.addr(),
            ws.d_streams.addr(),
            m_i32,
            dim,
            3,
            None,
            &[],
        )?;
    }
    let mut gdp_idx = 0usize;
    for (bid, blk) in blocks.iter().enumerate() {
        let gdp_snap = if blk.is_gdp() {
            let s = gdp_snaps.map(|sn| sn[gdp_idx].rec.addr());
            gdp_idx += 1;
            s
        } else {
            None
        };
        dispatch_nemochonk_block(
            ctx,
            backend,
            blk,
            (bid, m, pos_start),
            gdp_snap,
            probe_blocks.contains(&bid),
        )?;
    }
    if let Some((readout_w, final_norm)) = readout {
        let sink = backend.compute_sink()?;
        sink.set_profile_tag(OP_TAG_NORM_RESIDUAL);
        ctx.wide_read_norm(sink, readout_w, final_norm, ws.d_last_h, m_i32)?;
    }
    Ok(())
}

impl NemoChonkTarget {
    /// Resets all GDP conv/recurrent states and DSA/MTP KV caches to zero.
    pub(crate) fn reset_recurrent_and_kv_state(&mut self) -> Result<(), EngineError> {
        self.moe_exec.wait_pending_promo()?;
        {
            let list = self.runtime.compute()?;
            self.state_arena
                .for_each_slab_mut(|slab| list.fill_zero(slab, None, &[]))?;
            list.synchronize()?;
        }
        self.seq_pos = 0;
        self.mtp_seq_pos = 0;
        self.cached_tokens.clear();
        self.gdp_checkpoint_len = 0;
        self.mtp_checkpoint_len = 0;
        Ok(())
    }

    /// Snapshots all 32 GDP `conv_state` ring buffers (`~4.1 MiB` total) via async D2D before a
    /// speculative verify chunk so rejected ring slots can be restored in `~0.01 ms`.
    pub(crate) fn snapshot_gdp_conv_pre(&mut self) -> Result<(), EngineError> {
        let conv_b = 4 * (self.cfg.nemochonk.gdp_num_heads as usize) * 704 * 2;
        let list = self.runtime.compute()?;
        for (gdp, snap) in self
            .blocks
            .iter()
            .filter_map(NemoChonkBlockWeights::gdp)
            .zip(&self.ws.d_gdp_snaps)
        {
            gdp.state.conv_state.copy_d2d_to_slice(
                &self.state_arena,
                &mut self.ws_arena,
                snap.conv,
                list,
                conv_b,
                None,
                &[],
            )?;
        }
        Ok(())
    }

    /// Rolls back all 32 GDP `rec_state` and `conv_state` ring buffers after a speculative verify
    /// chunk `[pos_start .. pos_start + k + 1]` that accepted `accepted < k` draft tokens (`~0.06 ms` D2D).
    pub(crate) fn rollback_gdp_after_verify(
        &mut self,
        pos_start: usize,
        accepted: usize,
        k: usize,
    ) -> Result<(), EngineError> {
        if accepted >= k {
            return Ok(());
        }
        let gdp_heads = self.cfg.nemochonk.gdp_num_heads as usize;
        let (rec_b, tap_b) = (gdp_heads * 64 * 128 * 4, gdp_heads * 704 * 2);
        let list = self.runtime.compute()?;
        for (gdp, snap) in self
            .blocks
            .iter()
            .filter_map(NemoChonkBlockWeights::gdp)
            .zip(&self.ws.d_gdp_snaps)
        {
            snap.rec.offset_bytes(accepted * rec_b).copy_d2d_to_slice(
                &self.ws_arena,
                &mut self.state_arena,
                gdp.state.rec_state,
                list,
                rec_b,
                None,
                &[],
            )?;
            for j in (accepted + 1)..=k {
                let slot = (pos_start + j) % 4;
                snap.conv.offset_bytes(slot * tap_b).copy_d2d_to_slice(
                    &self.ws_arena,
                    &mut self.state_arena,
                    gdp.state.conv_state.offset_bytes(slot * tap_b),
                    list,
                    tap_b,
                    None,
                    &[],
                )?;
            }
        }
        Ok(())
    }

    fn transfer_gdp_checkpoint(&mut self, save: bool) -> Result<(), EngineError> {
        let gdp_heads = self.cfg.nemochonk.gdp_num_heads as usize;
        let (conv_b, rec_b) = (4 * gdp_heads * 704 * 2, gdp_heads * 64 * 128 * 4);
        if save {
            let num_gdp = self.blocks.iter().filter(|b| b.is_gdp()).count();
            self.gdp_checkpoint_bytes
                .resize(num_gdp * (conv_b + rec_b), 0);
        }
        let list = self.runtime.compute()?;
        let mut off = 0usize;
        for blk in &self.blocks {
            let Some(gdp) = blk.gdp() else { continue };
            for (slice, len) in [(gdp.state.conv_state, conv_b), (gdp.state.rec_state, rec_b)] {
                if save {
                    slice.copy_d2h(
                        &self.state_arena,
                        list,
                        &mut self.ws.h_gdp_ckpt_stage,
                        0,
                        len,
                        None,
                        &[],
                    )?;
                    list.synchronize()?;
                    self.gdp_checkpoint_bytes[off..off + len]
                        .copy_from_slice(&self.ws.h_gdp_ckpt_stage.as_bytes()[..len]);
                } else {
                    self.ws.h_gdp_ckpt_stage.as_bytes_mut()[..len]
                        .copy_from_slice(&self.gdp_checkpoint_bytes[off..off + len]);
                    slice.copy_h2d(
                        &mut self.state_arena,
                        list,
                        &self.ws.h_gdp_ckpt_stage,
                        0,
                        len,
                        None,
                        &[],
                    )?;
                    list.synchronize()?;
                }
                off += len;
            }
        }
        Ok(())
    }

    /// Saves the 32 GDP conv+recurrent states (`~28.8 MiB`) to host RAM at the current prefix length
    /// so multi-turn requests can restore the shared prefix in ~2 ms (DSA KV caches are append-only).
    pub(crate) fn save_prefix_checkpoint_impl(
        &mut self,
        tokens: &[i32],
    ) -> Result<(), EngineError> {
        if tokens.is_empty()
            || tokens.len() != self.seq_pos
            || self.cached_tokens.len() < tokens.len()
            || self.cached_tokens[..tokens.len()] != *tokens
        {
            return Ok(());
        }
        self.transfer_gdp_checkpoint(true)?;
        self.gdp_checkpoint_len = tokens.len();
        Ok(())
    }

    /// Restores a matching L1 prefix from live state (`0 ms`) or the saved GDP recurrent checkpoint
    /// (`~2 ms` H2D for 28.8 MiB; DSA KV caches remain intact in VRAM).
    pub(crate) fn try_restore_prefix_impl(
        &mut self,
        prompt_ids: &[i32],
        max_restore_tokens: usize,
    ) -> Result<PrefixRestore, EngineError> {
        let lcp = l1_lcp_prefix_len(&self.cached_tokens, prompt_ids, max_restore_tokens);
        if lcp == 0 {
            return Ok(PrefixRestore::default());
        }
        if lcp == self.seq_pos {
            return Ok(PrefixRestore {
                cache_tier: 1,
                cached_tokens: lcp,
                restore_ms: 0.0,
                exact_next_token: None,
            });
        }
        if self.gdp_checkpoint_len == 0 || lcp < self.gdp_checkpoint_len {
            return Ok(PrefixRestore::default());
        }
        let t0 = Instant::now();
        self.transfer_gdp_checkpoint(false)?;
        let restore_len = self.gdp_checkpoint_len;
        self.cached_tokens.truncate(restore_len);
        self.seq_pos = restore_len;
        Ok(PrefixRestore {
            cache_tier: 1,
            cached_tokens: restore_len,
            restore_ms: t0.elapsed().as_secs_f64() * 1000.0,
            exact_next_token: None,
        })
    }

    /// Runs chunked prefill across `tokens` starting at `pos_start`.
    pub(crate) fn prefill_tokens(
        &mut self,
        tokens: &[i32],
        pos_start: usize,
        compute_last: bool,
        want_logits: bool,
    ) -> Result<(i32, Option<Vec<f32>>), EngineError> {
        let (max_ctx, chunk_m) = (self.max_ctx, self.prefill_chunk_m);
        run_prefill_chunks(
            "NemoChonkTarget",
            tokens,
            pos_start,
            (max_ctx, chunk_m),
            compute_last,
            want_logits,
            |chunk, pos, comp_last, logits| self.forward_chunk(chunk, pos, comp_last, logits),
        )
    }

    /// Runs one contiguous token chunk (`1 <= tokens.len() <= prefill_chunk_m`).
    pub(crate) fn forward_chunk(
        &mut self,
        tokens: &[i32],
        pos_start: usize,
        compute_last: bool,
        want_logits: bool,
    ) -> Result<(i32, Option<Vec<f32>>), EngineError> {
        let out =
            self.forward_chunk_with_probes(tokens, pos_start, compute_last, want_logits, &[])?;
        Ok((out.next_token, out.logits))
    }

    /// Runs trunk prefill/decode and returns logits, hidden states, and optional block probes.
    pub fn forward_with_probes(
        &mut self,
        tokens: &[i32],
        pos_start: usize,
        want_logits: bool,
        probe_blocks: &[usize],
    ) -> Result<NemoChonkProbeOutput, EngineError> {
        self.forward_chunk_with_probes(tokens, pos_start, true, want_logits, probe_blocks)
    }

    /// Executes all 40 trunk blocks and optional final Wide Residual readout -> `ws.s.d_last_h`.
    pub(crate) fn run_trunk_and_readout(
        &mut self,
        tokens: &[i32],
        pos_start: usize,
        compute_readout: bool,
        record_gdp_snaps: bool,
        probe_blocks: &[usize],
    ) -> Result<Vec<NemoChonkBlockProbe>, EngineError> {
        let m = tokens.len();
        if m == 0 || m > self.prefill_chunk_m {
            return Err(EngineError::Runtime(format!(
                "NemoChonkTarget::forward_chunk invalid m={m} (max={})",
                self.prefill_chunk_m
            )));
        }
        if pos_start + m > self.max_ctx {
            return Err(EngineError::Runtime(format!(
                "position {} exceeds max_ctx={}",
                pos_start + m,
                self.max_ctx
            )));
        }
        stage_embed_to_dev(
            &self.embed_tokens_f16,
            self.cfg.vocab_size,
            self.cfg.hidden_size as usize,
            tokens,
            &mut self.ws.h_embed_stage,
            &mut self.ws_arena,
            self.runtime.compute()?,
            self.ws.s.d_embed,
        )?;
        let mut probes = Vec::new();
        {
            let mut ctx = NemoChonkDispatchCtx {
                catalog: &self.catalog,
                cfg: &self.cfg,
                weight_arena: &mut self.weight_arena,
                ws_arena: &mut self.ws_arena,
                ws: &self.ws.s,
            };
            let mut backend = LiveNemoChonkBackend {
                runtime: &mut self.runtime,
                moe_exec: &mut self.moe_exec,
                h_embed_stage: &mut self.ws.h_embed_stage,
                probes: &mut probes,
            };
            dispatch_nemochonk_trunk(
                &mut ctx,
                &mut backend,
                &self.blocks,
                compute_readout.then_some((self.readout_w, self.final_norm)),
                (m, pos_start),
                record_gdp_snaps.then_some(self.ws.d_gdp_snaps.as_slice()),
                probe_blocks,
            )?;
        }
        self.seq_pos = pos_start + m;
        update_l1_cached_tokens(&mut self.cached_tokens, pos_start, tokens);
        Ok(probes)
    }

    /// Runs trunk prefill/decode chunk with optional per-block diagnostic probes.
    pub(crate) fn forward_chunk_with_probes(
        &mut self,
        tokens: &[i32],
        pos_start: usize,
        compute_last: bool,
        want_logits: bool,
        probe_blocks: &[usize],
    ) -> Result<NemoChonkProbeOutput, EngineError> {
        let (m, dim) = (tokens.len(), self.cfg.hidden_size as usize);
        let need_readout = compute_last || !probe_blocks.is_empty();
        let probes =
            self.run_trunk_and_readout(tokens, pos_start, need_readout, false, probe_blocks)?;
        let (next_token, logits, hidden_f16) = if need_readout {
            let list = self.runtime.compute()?;
            let h_bytes = if probe_blocks.is_empty() {
                Vec::new()
            } else {
                let n_b = m * dim * 2;
                self.ws.s.d_last_h.copy_d2h(
                    &self.ws_arena,
                    list,
                    &mut self.ws.h_embed_stage,
                    0,
                    n_b,
                    None,
                    &[],
                )?;
                list.synchronize()?;
                self.ws.h_embed_stage.as_bytes()[..n_b].to_vec()
            };
            let (tok, logits) = if compute_last {
                let last_h = self
                    .ws
                    .s
                    .d_last_h
                    .offset_bytes((m - 1) * dim * 2)
                    .as_typed_ref::<u16>(&self.ws_arena, dim)?;
                self.lm_head
                    .forward_last_token(&self.catalog, list, last_h, want_logits)?
            } else {
                list.synchronize()?;
                (-1, None)
            };
            (tok, logits, h_bytes)
        } else {
            self.runtime.compute()?.synchronize()?;
            (-1, None, Vec::new())
        };
        Ok(NemoChonkProbeOutput {
            next_token,
            logits,
            hidden_f16,
            probes,
        })
    }

    /// Runs a speculative verification batch (`1 <= tokens.len() <= 4`) with per-step GDP snapshots,
    /// returning Top-64 logits/IDs for all `m` tokens while leaving trunk hidden states in `ws.s.d_last_h`.
    pub(crate) fn forward_verify_topk64(
        &mut self,
        tokens: &[i32],
        pos_start: usize,
        out_vals: &mut [f32],
        out_ids: &mut [i32],
    ) -> Result<(), EngineError> {
        self.moe_exec.wait_pending_promo()?;
        let m = tokens.len();
        if m > 1 {
            self.snapshot_gdp_conv_pre()?;
        }
        let _ = self.run_trunk_and_readout(tokens, pos_start, true, m > 1, &[])?;
        let list = self.runtime.compute()?;
        let last_h = self
            .ws
            .s
            .d_last_h
            .as_typed_ref::<u16>(&self.ws_arena, m * self.cfg.hidden_size as usize)?;
        self.lm_head
            .forward_verify_topk64(&self.catalog, list, last_h, m, out_vals, out_ids)
    }
}
