//! GPU forward pass (decode `M=1` and chunked prefill `M<=256`) for [`GptOssTarget`] (`MXFP4_G32`).

use xedeek_core::ModelConfig;
use xedeek_l0::{ComputeSink, DeviceArena, Gqa64SinkKernels, KernelCatalog, Mxfp4Kernels};

use crate::causal_target::ExpertQuant;
use crate::model_loader::stage_embed_to_dev;
use crate::models::causal::{rmsnorm_f16_typed, update_l1_cached_tokens};
use crate::moe::{
    dispatch_resident_moe_step, HotExpertBiases, MoeActivation, MoeExecConfig, MoeMetaTarget,
    MoePass, ResidentMoeBufs, RoutedStep,
};
use crate::telemetry::op_profiler::{
    OP_TAG_ATTN_GQA, OP_TAG_MOE_ROUTER_PACK, OP_TAG_NORM_RESIDUAL,
};
use crate::EngineError;

use super::{
    gpt_oss_max_groups, gpt_oss_moe_scratch, GptOssLayer, GptOssTarget, GptOssWsSlices,
    GPT_OSS_SWIGLU_ALPHA,
};

/// Static device addresses shared across all layers during [`dispatch_gpt_oss_layers`].
#[derive(Debug, Clone, Copy)]
pub(crate) struct GptOssStaticAddrs {
    pub(crate) rope_cos: u64,
    pub(crate) rope_sin: u64,
    pub(crate) page_table: u64,
    pub(crate) slot_table: u64,
}

fn dispatch_gpt_oss_attention<S: ComputeSink + ?Sized>(
    catalog: &KernelCatalog,
    sink: &mut S,
    cfg: &ModelConfig,
    (weight_arena, ws_arena): (&DeviceArena, &mut DeviceArena),
    (lw, ws, addrs): (&GptOssLayer, &GptOssWsSlices, GptOssStaticAddrs),
    (pad_k, m, pos_start): (usize, usize, usize),
) -> Result<(), EngineError> {
    let (h, m_i32, pos) = (cfg.hidden_size as usize, m as i32, pos_start as i32);
    let (n_heads, n_kv) = (
        cfg.num_attention_heads as i32,
        cfg.num_key_value_heads as i32,
    );
    let needs_pad = pad_k > h;
    let gqa = Gqa64SinkKernels::new(catalog);
    let norm_dst = if needs_pad && m == 1 {
        ws.d_norm_pad_m1
    } else {
        ws.d_norm
    };
    sink.set_profile_tag(OP_TAG_NORM_RESIDUAL);
    rmsnorm_f16_typed(
        catalog,
        sink,
        ws_arena,
        weight_arena,
        ws.d_residual,
        lw.input_ln,
        norm_dst,
        m_i32,
        h as i32,
        cfg.rms_norm_eps,
    )?;
    let qkv_in = if needs_pad && m > 1 {
        gqa.zero_pad_rows_f16(
            sink,
            ws.d_norm.addr(),
            ws.d_norm_pad.addr(),
            m_i32,
            h as i32,
            pad_k as i32,
            None,
            &[],
        )?;
        ws.d_norm_pad
    } else {
        norm_dst
    };
    sink.set_profile_tag(OP_TAG_ATTN_GQA);
    lw.qkv.linear_f16(
        catalog,
        sink,
        weight_arena,
        ws_arena,
        (qkv_in, ws.d_qkv),
        m_i32,
    )?;

    let (swa_window, swa_ring_cap) = lw.window.kernel_args();
    let (kp, ks, vp, vs) = (
        lw.kv.k_pages.addr(),
        lw.kv.k_scales.addr(),
        lw.kv.v_pages.addr(),
        lw.kv.v_scales.addr(),
    );
    let kv_p = xedeek_l0::QkvBiasRopeKvwrite64Params {
        qkv: ws.d_qkv.addr(),
        qkv_bias: lw.qkv_bias.opt_addr().unwrap_or(0),
        rope_cos: addrs.rope_cos,
        rope_sin: addrs.rope_sin,
        q_out: ws.d_q_rot.addr(),
        k_pages: kp,
        k_scales: ks,
        v_pages: vp,
        v_scales: vs,
        page_table: addrs.page_table,
        pos_start: pos,
        n_heads,
        n_kv,
        swa_ring_cap,
        ..Default::default()
    };
    gqa.qkv_bias_rope_kvwrite_64(sink, &kv_p, m_i32, None, &[])?;
    let gqa_p = xedeek_l0::Gqa64SinkParams {
        q_rot: ws.d_q_rot.addr(),
        k_pages: kp,
        k_scales: ks,
        v_pages: vp,
        v_scales: vs,
        page_table: addrs.page_table,
        sinks: lw.sinks.opt_addr().unwrap_or(0),
        out: ws.d_attn_out.addr(),
        m: m_i32,
        pos_start: pos,
        n_heads,
        n_kv,
        swa_window,
        swa_ring_cap,
        ..Default::default()
    };
    if m == 1 {
        gqa.gqa64_sink_decode(sink, &gqa_p, None, &[])?;
    } else {
        gqa.gqa64_sink_prefill(sink, &gqa_p, None, &[])?;
    }
    let o_io = (ws.d_attn_out, ws.d_residual, lw.o_bias, true);
    Ok(lw
        .o_proj
        .linear_q8_bias_residual(catalog, sink, weight_arena, ws_arena, o_io, m_i32)?)
}

/// Dispatches all `GptOssMoe` transformer layers on any [`ComputeSink`].
pub(crate) fn dispatch_gpt_oss_layers<S: ComputeSink + ?Sized>(
    catalog: &KernelCatalog,
    sink: &mut S,
    cfg: &ModelConfig,
    (weight_arena, ws_arena): (&DeviceArena, &mut DeviceArena),
    (layers, ws, addrs): (&[GptOssLayer], &GptOssWsSlices, GptOssStaticAddrs),
    (pad_k, prefill_chunk_m, m, pos_start): (usize, usize, usize, usize),
) -> Result<(), EngineError> {
    let (m_i32, hidden) = (m as i32, cfg.hidden_size as i32);
    let moe_sc = gpt_oss_moe_scratch(ws);
    let prefill_target = MoeMetaTarget::Flat {
        base: ws.d_moe_meta.addr(),
        max_groups: gpt_oss_max_groups(cfg, prefill_chunk_m),
        max_m: prefill_chunk_m,
    };
    let moe_cfg = MoeExecConfig {
        activation: MoeActivation::GptOssSwiGlu {
            alpha: GPT_OSS_SWIGLU_ALPHA,
            limit: cfg.moe.swiglu_limit,
        },
        ..MoeExecConfig::from_model_cfg(
            cfg,
            cfg.moe.num_experts as usize,
            (ExpertQuant::Mxfp4G32, ExpertQuant::Mxfp4G32),
            m,
            false,
        )
    };
    let mxfp4 = Mxfp4Kernels::new(catalog);
    let pass = if m == 1 {
        MoePass::Decode
    } else {
        MoePass::Prefill
    };
    for (l, lw) in layers.iter().enumerate() {
        dispatch_gpt_oss_attention(
            catalog,
            sink,
            cfg,
            (weight_arena, ws_arena),
            (lw, ws, addrs),
            (pad_k, m, pos_start),
        )?;
        sink.set_profile_tag(OP_TAG_NORM_RESIDUAL);
        rmsnorm_f16_typed(
            catalog,
            sink,
            ws_arena,
            weight_arena,
            ws.d_residual,
            lw.post_ln,
            ws.d_norm,
            m_i32,
            hidden,
            cfg.rms_norm_eps,
        )?;
        sink.set_profile_tag(OP_TAG_MOE_ROUTER_PACK);
        mxfp4.gpt_oss_router_topk(
            sink,
            &xedeek_l0::GptOssRouterArgs {
                x: ws.d_norm.addr(),
                router_w: lw.router_w.addr(),
                router_bias: lw.router_bias.opt_addr(),
                out_ids: ws.d_router_ids.addr(),
                out_wts: ws.d_router_wts.addr(),
                num_experts: cfg.moe.num_experts as i32,
                hidden,
                top_k: cfg.moe.num_experts_per_tok as i32,
                m: m_i32,
            },
            None,
            &[],
        )?;
        let step = RoutedStep {
            moe_idx: l,
            m,
            hot: &lw.experts,
            sc: &moe_sc,
            d_norm: ws.d_norm,
            d_res: ws.d_residual,
            pass,
        };
        let bufs = ResidentMoeBufs {
            d_slot_row: addrs.slot_table,
            d_batch_meta: None,
            prefill_target,
            biases: HotExpertBiases {
                gu: lw.experts_gu_bias.opt_addr(),
                dn: lw.experts_dn_bias.opt_addr(),
            },
        };
        let _ = dispatch_resident_moe_step(catalog, sink, &moe_cfg, &step, bufs)?;
    }
    Ok(())
}

impl GptOssTarget {
    pub(crate) fn forward_chunk(
        &mut self,
        tokens: &[i32],
        pos_start: usize,
        compute_last: bool,
        want_logits: bool,
    ) -> Result<(i32, Option<Vec<f32>>), EngineError> {
        let m = tokens.len();
        if m == 0 || m > self.prefill_chunk_m || pos_start + m > self.max_ctx {
            return Err(EngineError::Runtime(format!(
                "GptOssTarget::forward_chunk invalid m={m} pos={pos_start}"
            )));
        }
        let h = self.cfg.hidden_size as usize;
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
        let addrs = GptOssStaticAddrs {
            rope_cos: self.static_bufs[0].device_addr(),
            rope_sin: self.static_bufs[1].device_addr(),
            page_table: self.static_bufs[2].device_addr(),
            slot_table: self.static_bufs[3].device_addr(),
        };
        dispatch_gpt_oss_layers(
            &self.catalog,
            list,
            &self.cfg,
            (&self.weight_arena, &mut self.ws_arena),
            (&self.layers, &self.ws, addrs),
            (self.pad_k, self.prefill_chunk_m, m, pos_start),
        )?;
        if pos_start == 0 {
            self.kv_high_water = 0;
        }
        update_l1_cached_tokens(&mut self.cached_tokens, pos_start, tokens);
        self.kv_high_water = self.kv_high_water.max(pos_start + m);
        if !compute_last {
            list.synchronize()?;
            return Ok((0, None));
        }
        let lm_dst = if self.pad_k > h {
            self.ws.d_norm_pad_m1
        } else {
            self.ws.d_norm
        };
        list.set_profile_tag(OP_TAG_NORM_RESIDUAL);
        rmsnorm_f16_typed(
            &self.catalog,
            list,
            &mut self.ws_arena,
            &self.weight_arena,
            self.ws.d_residual.offset_bytes((m - 1) * h * 2),
            self.final_norm,
            lm_dst,
            1,
            h as i32,
            self.cfg.rms_norm_eps,
        )?;
        let lm_in = lm_dst.as_typed_ref::<u16>(&self.ws_arena, self.pad_k)?;
        self.lm_head
            .forward_last_token(&self.catalog, list, lm_in, want_logits)
    }
}
