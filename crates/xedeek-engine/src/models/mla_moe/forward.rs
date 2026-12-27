//! GPU forward pass (decode `M=1` and chunked prefill `M<=256`) for [`MlaMoeTarget`].

use xedeek_core::ModelConfig;
use xedeek_l0::{
    ComputeSink, DeviceArena, ImmediateList, KernelCatalog, L0Runtime, MlaAbsorbedDecodeParams,
    MlaFlashPrefillParams, MlaKernels, MlaRopeKvWriteParams, MlaRouterNoAuxTcParams, W4a16Kernels,
};

use crate::causal_target::DevSlice;
use crate::linear_dispatch::{LinearWeight, WeightQuant};
use crate::model_loader::stage_embed_to_dev;
use crate::models::causal::{
    finalize_last_token_lm_head, rmsnorm_f16_typed, update_l1_cached_tokens,
};
use crate::moe::{MoeExecutor, MoeGpuCtx, MoePass, RoutedStep};
use crate::telemetry::op_profiler::{
    OP_TAG_DENSE_MLP, OP_TAG_MLA_ATTN, OP_TAG_MOE_ROUTER_PACK, OP_TAG_NORM_RESIDUAL,
    OP_TAG_SHARED_EXPERT,
};
use crate::EngineError;

use super::{
    mla_moe_scratch, MlaChannelMixer, MlaLayerWeights, MlaMlpWeights, MlaMoeTarget, MlaWsSlices,
    MLA_KV_LORA_RANK, MLA_MAX_SPLITS, MLA_ROPE_DIM,
};

/// Monomorphized backend decoupling [`dispatch_mla_layers`] from live [`L0Runtime`] / [`MoeExecutor`].
pub(crate) trait MlaLayerBackend {
    type Sink: ComputeSink + ?Sized;
    fn compute_sink(&mut self) -> Result<&mut Self::Sink, EngineError>;
    fn exec_moe_layer(
        &mut self,
        catalog: &KernelCatalog,
        weight_arena: &mut DeviceArena,
        ws_arena: &mut DeviceArena,
        step: &RoutedStep<'_>,
    ) -> Result<(), EngineError>;
}

struct LiveMlaBackend<'a> {
    runtime: &'a mut L0Runtime,
    moe_exec: &'a mut MoeExecutor,
}

impl MlaLayerBackend for LiveMlaBackend<'_> {
    type Sink = ImmediateList;
    fn compute_sink(&mut self) -> Result<&mut ImmediateList, EngineError> {
        Ok(self.runtime.compute()?)
    }
    fn exec_moe_layer(
        &mut self,
        catalog: &KernelCatalog,
        weight_arena: &mut DeviceArena,
        ws_arena: &mut DeviceArena,
        step: &RoutedStep<'_>,
    ) -> Result<(), EngineError> {
        let mut gpu = MoeGpuCtx {
            weight_arena,
            ws_arena,
            runtime: self.runtime,
            catalog,
        };
        self.moe_exec.exec_routed(step, &mut gpu)
    }
}

/// Borrowed execution context shared by live [`MlaMoeTarget`] and offline tests.
pub(crate) struct MlaDispatchCtx<'a> {
    pub(crate) catalog: &'a KernelCatalog,
    pub(crate) cfg: &'a ModelConfig,
    pub(crate) weight_arena: &'a mut DeviceArena,
    pub(crate) ws_arena: &'a mut DeviceArena,
    pub(crate) ws: &'a MlaWsSlices,
    pub(crate) rope_addrs: (u64, u64),
    pub(crate) prefill_chunk_m: usize,
    pub(crate) sparse_kv_pos: Option<&'a [Option<usize>]>,
}

impl MlaDispatchCtx<'_> {
    fn lin<S: ComputeSink + ?Sized>(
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

    fn norm<S: ComputeSink + ?Sized>(
        &mut self,
        sink: &mut S,
        (x, w, dst): (DevSlice, DevSlice, DevSlice),
        (m, cols): (i32, i32),
    ) -> Result<(), EngineError> {
        sink.set_profile_tag(OP_TAG_NORM_RESIDUAL);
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
}

/// Dispatches all MLA transformer layers on any [`MlaLayerBackend`].
pub(crate) fn dispatch_mla_layers<B: MlaLayerBackend>(
    layers: &[MlaLayerWeights],
    ctx: &mut MlaDispatchCtx<'_>,
    backend: &mut B,
    (m, pos_start): (usize, usize),
    pass: MoePass,
) -> Result<(), EngineError> {
    let (h, dn, dv) = (
        ctx.cfg.hidden_size as i32,
        ctx.cfg.mixer.qk_nope_head_dim as i32,
        ctx.cfg.mixer.v_head_dim as i32,
    );
    let supports_unabsorbed = (dn == 192 && dv == 256) || (dn == 128 && dv == 128);
    let (m_i32, ws) = (m as i32, *ctx.ws);
    for (layer_idx, lw) in layers.iter().enumerate() {
        {
            let sink = backend.compute_sink()?;
            run_mla_qkv_rope(ctx, sink, lw, pos_start, m)?;
            if m > 8 && supports_unabsorbed {
                run_mla_unabsorbed_prefill(ctx, sink, lw, pos_start, m)?;
            } else {
                run_mla_absorbed_attn(ctx, sink, lw, layer_idx, pos_start, m)?;
            }
            ctx.lin(sink, &lw.o_proj, (ws.d_o_h, ws.d_residual), true, m_i32)?;
            ctx.norm(sink, (ws.d_residual, lw.post_norm, ws.d_norm), (m_i32, h))?;
        }
        run_mla_ffn(ctx, backend, &lw.ffn, m, pass)?;
    }
    Ok(())
}

fn run_mla_mlp_accum<S: ComputeSink + ?Sized>(
    ctx: &mut MlaDispatchCtx<'_>,
    sink: &mut S,
    mlp: &MlaMlpWeights,
    m: i32,
) -> Result<(), EngineError> {
    let ws = *ctx.ws;
    let inter = mlp.gate.out_features;
    if m <= 8 && mlp.gate.quant == WeightQuant::Q8G128 && mlp.up.quant == WeightQuant::Q8G128 {
        let args = xedeek_l0::Q8GateUpSiluParams {
            x: ws.d_norm.addr(),
            gate_qw: mlp.gate.w.addr(),
            gate_sc: mlp.gate.s.addr(),
            up_qw: mlp.up.w.addr(),
            up_sc: mlp.up.s.addr(),
            out: ws.d_mlp_gate.addr(),
            m,
            inter_features: inter,
            in_features: mlp.gate.in_features,
            ..Default::default()
        };
        W4a16Kernels::new(ctx.catalog).q8_g128_gate_up_silu_f16(sink, &args, None, &[])?;
    } else {
        ctx.lin(sink, &mlp.gate, (ws.d_norm, ws.d_mlp_gate), false, m)?;
        ctx.lin(sink, &mlp.up, (ws.d_norm, ws.d_mlp_up), false, m)?;
        MlaKernels::new(ctx.catalog).silu_mul_f16(
            sink,
            ws.d_mlp_gate.addr(),
            ws.d_mlp_up.addr(),
            ws.d_mlp_gate.addr(),
            m,
            inter,
            None,
            &[],
        )?;
    }
    ctx.lin(sink, &mlp.down, (ws.d_mlp_gate, ws.d_residual), true, m)
}

fn run_mla_qkv_rope<S: ComputeSink + ?Sized>(
    ctx: &mut MlaDispatchCtx<'_>,
    sink: &mut S,
    lw: &MlaLayerWeights,
    pos_start: usize,
    m: usize,
) -> Result<(), EngineError> {
    let (m_i32, ws) = (m as i32, *ctx.ws);
    let (h, q_l, nh, dn) = (
        ctx.cfg.hidden_size as i32,
        ctx.cfg.mixer.q_lora_rank as i32,
        ctx.cfg.num_attention_heads as i32,
        ctx.cfg.mixer.qk_nope_head_dim as i32,
    );
    ctx.norm(sink, (ws.d_residual, lw.in_norm, ws.d_norm), (m_i32, h))?;
    sink.set_profile_tag(OP_TAG_MLA_ATTN);
    if m <= 8 && lw.qkv_a_fused {
        let args = xedeek_l0::W4a16LinearSplitArgs {
            x: ws.d_norm.addr(),
            qweight: lw.q_a_proj.w.addr(),
            scales: lw.q_a_proj.s.addr(),
            y0: ws.d_q_a.addr(),
            n0: q_l,
            y1: ws.d_kv_a.addr(),
            n1: (MLA_KV_LORA_RANK + MLA_ROPE_DIM) as i32,
            y2: 0,
            n2: 0,
            m: m_i32,
            k: h,
        };
        W4a16Kernels::new(ctx.catalog).w4a16_linear_split(sink, &args, None, &[])?;
    } else {
        ctx.lin(sink, &lw.q_a_proj, (ws.d_norm, ws.d_q_a), false, m_i32)?;
        ctx.lin(sink, &lw.kv_a_proj, (ws.d_norm, ws.d_kv_a), false, m_i32)?;
    }
    ctx.norm(sink, (ws.d_q_a, lw.q_a_norm, ws.d_q_a_norm), (m_i32, q_l))?;
    sink.set_profile_tag(OP_TAG_MLA_ATTN);
    ctx.lin(sink, &lw.q_b_proj, (ws.d_q_a_norm, ws.d_q_b), false, m_i32)?;
    let params = MlaRopeKvWriteParams {
        kv_a: ws.d_kv_a.addr(),
        kv_a_norm_w: lw.kv_a_norm.addr(),
        q_b: ws.d_q_b.addr(),
        rope_cos: ctx.rope_addrs.0,
        rope_sin: ctx.rope_addrs.1,
        c_kv_i8: lw.kv.kv_c_i8.addr(),
        c_kv_sc: lw.kv.kv_c_sc.addr(),
        k_pe_f16: lw.kv.kv_k_pe.addr(),
        pos_start: pos_start as i32,
        n_heads: nh,
        d_nope: dn,
        rope_interleave: i32::from(ctx.cfg.mixer.rope_interleave),
        eps: ctx.cfg.rms_norm_eps,
        ..Default::default()
    };
    Ok(MlaKernels::new(ctx.catalog).rope_kv_write(sink, &params, m_i32, None, &[])?)
}

fn run_mla_unabsorbed_prefill<S: ComputeSink + ?Sized>(
    ctx: &mut MlaDispatchCtx<'_>,
    sink: &mut S,
    lw: &MlaLayerWeights,
    pos_start: usize,
    m: usize,
) -> Result<(), EngineError> {
    let ws = *ctx.ws;
    let (nh, dn, dv) = (
        ctx.cfg.num_attention_heads as i32,
        ctx.cfg.mixer.qk_nope_head_dim as i32,
        ctx.cfg.mixer.v_head_dim as i32,
    );
    let (kv_total, h_u) = (pos_start + m, nh as usize);
    let max_by_qabs = (ctx.prefill_chunk_m * h_u * MLA_KV_LORA_RANK) / (h_u * (dn + dv) as usize);
    let ml_b = (m * h_u * 4).next_multiple_of(256);
    let part_o_b = h_u * MLA_MAX_SPLITS * MLA_KV_LORA_RANK * 4;
    let slab_kv = max_by_qabs
        .min(part_o_b.saturating_sub(2 * ml_b) / (MLA_KV_LORA_RANK * 2))
        .min(ctx.prefill_chunk_m)
        .max(1);
    let state_m =
        ws.d_part_o.addr() + (slab_kv * MLA_KV_LORA_RANK * 2).next_multiple_of(256) as u64;
    let state_l = state_m + ml_b as u64;
    let softmax_scale = ctx.cfg.mla_softmax_scale();

    let mut kv_start = 0usize;
    while kv_start < kv_total {
        let slab_len = (kv_total - kv_start).min(slab_kv);
        MlaKernels::new(ctx.catalog).dequant_c_kv(
            sink,
            lw.kv.kv_c_i8.addr(),
            lw.kv.kv_c_sc.addr(),
            ws.d_part_o.addr(),
            kv_start as i32,
            slab_len as i32,
            None,
            &[],
        )?;
        ctx.lin(
            sink,
            &lw.kv_b_proj,
            (ws.d_part_o, ws.d_q_abs),
            false,
            slab_len as i32,
        )?;
        let params = MlaFlashPrefillParams {
            q_b: ws.d_q_b.addr(),
            kv_b: ws.d_q_abs.addr(),
            k_pe_f16: lw.kv.kv_k_pe.addr(),
            state_o: ws.d_o_latent.addr(),
            state_m,
            state_l,
            out: ws.d_o_h.addr(),
            m: m as i32,
            pos_start: pos_start as i32,
            n_heads: nh,
            d_nope: dn,
            kv_slab_start: kv_start as i32,
            slab_len: slab_len as i32,
            is_last_slab: i32::from(kv_start + slab_len >= kv_total),
            softmax_scale,
            ..Default::default()
        };
        MlaKernels::new(ctx.catalog).unabsorbed_flash_prefill_slab(sink, &params, dv, None, &[])?;
        kv_start += slab_len;
    }
    Ok(())
}

fn run_mla_absorbed_attn<S: ComputeSink + ?Sized>(
    ctx: &MlaDispatchCtx<'_>,
    sink: &mut S,
    lw: &MlaLayerWeights,
    layer_idx: usize,
    pos_start: usize,
    m: usize,
) -> Result<(), EngineError> {
    let (m_i32, ws, kv) = (m as i32, *ctx.ws, lw.kv);
    let (nh, dn, dv, scale) = (
        ctx.cfg.num_attention_heads as i32,
        ctx.cfg.mixer.qk_nope_head_dim as i32,
        ctx.cfg.mixer.v_head_dim as i32,
        ctx.cfg.mla_softmax_scale(),
    );
    let mla = MlaKernels::new(ctx.catalog);
    mla.absorb_q(
        sink,
        ws.d_q_b.addr(),
        lw.w_uk_t_q8.addr(),
        lw.w_uk_t_sc.addr(),
        ws.d_q_abs.addr(),
        m_i32,
        nh,
        dn,
        None,
        &[],
    )?;
    if m <= 8 {
        let eff_pos = ctx
            .sparse_kv_pos
            .and_then(|v| v.get(layer_idx).copied().flatten())
            .unwrap_or(pos_start);
        let p = MlaAbsorbedDecodeParams {
            q_abs: ws.d_q_abs.addr(),
            q_b: ws.d_q_b.addr(),
            c_kv_i8: kv.kv_c_i8.addr(),
            c_kv_sc: kv.kv_c_sc.addr(),
            k_pe_f16: kv.kv_k_pe.addr(),
            o_latent: ws.d_o_latent.addr(),
            part_o: ws.d_part_o.addr(),
            part_m: ws.d_part_m.addr(),
            part_l: ws.d_part_l.addr(),
            n_heads: nh,
            pos_start: eff_pos as i32,
            num_splits: MlaKernels::choose_num_splits(eff_pos + m, m),
            d_nope: dn,
            softmax_scale: scale,
            ..Default::default()
        };
        mla.absorbed_decode(sink, &p, m_i32, None, &[])?;
    } else {
        let p = MlaFlashPrefillParams {
            q_abs: ws.d_q_abs.addr(),
            q_b: ws.d_q_b.addr(),
            c_kv_i8: kv.kv_c_i8.addr(),
            c_kv_sc: kv.kv_c_sc.addr(),
            k_pe_f16: kv.kv_k_pe.addr(),
            out: ws.d_o_latent.addr(),
            m: m_i32,
            pos_start: pos_start as i32,
            n_heads: nh,
            d_nope: dn,
            softmax_scale: scale,
            ..Default::default()
        };
        mla.flash_prefill(sink, &p, None, &[])?;
    }
    Ok(mla.expand_v(
        sink,
        ws.d_o_latent.addr(),
        lw.kv_b_proj.w.addr(),
        lw.kv_b_proj.s.addr(),
        ws.d_o_h.addr(),
        m_i32,
        nh,
        dn,
        dv,
        lw.kv_b_proj.quant == WeightQuant::Q8G128,
        None,
        &[],
    )?)
}

fn run_mla_ffn<B: MlaLayerBackend>(
    ctx: &mut MlaDispatchCtx<'_>,
    backend: &mut B,
    ffn: &MlaChannelMixer,
    m: usize,
    pass: MoePass,
) -> Result<(), EngineError> {
    let m_i32 = m as i32;
    let MlaChannelMixer::Moe(moe) = ffn else {
        let MlaChannelMixer::Dense(dense) = ffn else {
            unreachable!()
        };
        let sink = backend.compute_sink()?;
        sink.set_profile_tag(OP_TAG_DENSE_MLP);
        return run_mla_mlp_accum(ctx, sink, dense, m_i32);
    };
    let sc = mla_moe_scratch(ctx.ws);
    let router_args = MlaRouterNoAuxTcParams {
        x: ctx.ws.d_norm.addr(),
        gate_w: moe.router_w.addr(),
        e_bias: moe.router_e_bias.opt_addr().unwrap_or(0),
        out_ids: sc.d_router_ids.addr(),
        out_wts: sc.d_router_wts.addr(),
        out_keff: sc.d_router_keff.addr(),
        m: m_i32,
        hidden: ctx.cfg.hidden_size as i32,
        num_experts: ctx.cfg.moe.num_experts as i32,
        top_k: ctx.cfg.moe.num_experts_per_tok as i32,
        n_group: ctx.cfg.moe.n_group as i32,
        topk_group: ctx.cfg.moe.topk_group as i32,
        norm_topk_prob: u32::from(ctx.cfg.moe.norm_topk_prob),
        routed_scaling_factor: ctx.cfg.moe.routed_scaling_factor,
        ..Default::default()
    };
    {
        let sink = backend.compute_sink()?;
        sink.set_profile_tag(OP_TAG_MOE_ROUTER_PACK);
        let mla = MlaKernels::new(ctx.catalog);
        if m == 1 {
            mla.router_noaux_tc_m1(sink, &router_args, ctx.ws.d_proj_tmp.addr(), None, &[])?;
        } else {
            mla.router_noaux_tc(sink, &router_args, None, &[])?;
        }
    }
    let step = RoutedStep {
        moe_idx: moe.moe_layer_idx,
        m,
        hot: &moe.hot,
        sc: &sc,
        d_norm: ctx.ws.d_norm,
        d_res: ctx.ws.d_residual,
        pass,
    };
    backend.exec_moe_layer(ctx.catalog, ctx.weight_arena, ctx.ws_arena, &step)?;
    if let Some(ref sh) = moe.shared_mlp {
        let sink = backend.compute_sink()?;
        sink.set_profile_tag(OP_TAG_SHARED_EXPERT);
        run_mla_mlp_accum(ctx, sink, sh, m_i32)?;
    }
    Ok(())
}

impl MlaMoeTarget {
    pub(crate) fn forward_chunk(
        &mut self,
        tokens: &[i32],
        pos_start: usize,
        compute_last: bool,
        want_logits: bool,
        pass: MoePass,
    ) -> Result<(i32, Option<Vec<f32>>), EngineError> {
        let m = tokens.len();
        if m == 0 || m > self.prefill_chunk_m || pos_start + m > self.max_ctx {
            return Err(EngineError::Runtime(format!(
                "MlaMoeTarget::forward_chunk invalid m={m} pos={pos_start}"
            )));
        }
        let h = self.cfg.hidden_size as usize;
        stage_embed_to_dev(
            &self.embed_tokens_f16,
            self.cfg.vocab_size,
            h,
            tokens,
            &mut self.h_embed_stage,
            &mut self.ws_arena,
            self.runtime.compute()?,
            self.ws.d_residual,
        )?;
        let rope_addrs = (
            self.rope_bufs[0].device_addr(),
            self.rope_bufs[1].device_addr(),
        );
        let mut ctx = MlaDispatchCtx {
            catalog: &self.catalog,
            cfg: &self.cfg,
            weight_arena: &mut self.weight_arena,
            ws_arena: &mut self.ws_arena,
            ws: &self.ws,
            rope_addrs,
            prefill_chunk_m: self.prefill_chunk_m,
            sparse_kv_pos: self
                .dc_box
                .as_ref()
                .filter(|_| m <= 8)
                .map(super::MlaDcBoxState::active_sparse_pos),
        };
        let mut backend = LiveMlaBackend {
            runtime: &mut self.runtime,
            moe_exec: &mut self.moe_exec,
        };
        dispatch_mla_layers(&self.layers, &mut ctx, &mut backend, (m, pos_start), pass)?;
        self.moe_exec.flush_and_save(None)?;
        update_l1_cached_tokens(&mut self.cached_tokens, pos_start, tokens);

        let list = self.runtime.compute()?;
        if !compute_last && !want_logits {
            list.synchronize()?;
            return Ok((0, None));
        }
        finalize_last_token_lm_head(
            &self.catalog,
            list,
            &mut self.ws_arena,
            &self.weight_arena,
            self.ws.d_residual,
            self.final_norm,
            self.ws.d_norm,
            &mut self.lm_head,
            m,
            h,
            self.cfg.rms_norm_eps,
            want_logits,
        )
    }
}
