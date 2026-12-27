//! Looped `AttnRes` + `SConv4` + SWA/Global GQA + SparseMoE weight loading and `FusedOp` dispatch.

use bytemuck::cast_slice;
use half::f16;
use xedeek_core::quant::w4a16::W4A16G128Spec;
use xedeek_core::{ModelConfig, TensorDType};
use xedeek_hf::quant_ext::quantize_pack_w4a16_g128_bf16;
use xedeek_hf::{
    f32_slice_to_f16_bits, load_fused_w13_experts_layer, load_quantized_f32, load_quantized_linear,
    loader_has_nvfp4, pack_f32_linear, CheckpointSource, PackedLinear, SafetensorsLoader,
};
use xedeek_l0::{
    ComputeSink, DeviceArena, ImmediateList, InklingAttnPrepStoreQ8Params,
    InklingControllerV2Params, InklingDepthNormParams, InklingF16SoftcapArgmaxArgs,
    InklingMoeRouterTopkParams, InklingOProjSconvResParams, InklingQrgsKvW4a16Params,
    InklingSconvResBatchedArgs, KernelCatalog, KernelUnit, L0Context, LoopKernels,
    MoeDownSconvResParams, MoeM1GateUpParams, Nvfp4Kernels, PinnedHostBuffer, SwaAttnDecodeParams,
    SwaAttnVerifyParams, INKLING_CROSS_PASS_RANK,
};

use crate::arena_upload::{run_two_pass, WeightPass};
use crate::causal_target::{DevSlice, ExpertByteLens, ExpertQuant, MAX_VERIFY_M};
use crate::linear_dispatch::{LinearWeight, WeightQuant};
use crate::moe::{
    build_batch_hot_meta_dev, build_prefill_hot_meta_dev, dispatch_grouped_moe_pair,
    load_routed_experts_pass, resident_prefill_max_groups, ExpertSeedPolicy, GroupedMoeDispatch,
    GroupedMoeIo, MoeActivation, MoeMetaTarget, RoutedExpertPassSpec,
};
use crate::telemetry::op_profiler::{
    OP_TAG_ATTN_GQA, OP_TAG_LM_HEAD_ARGMAX, OP_TAG_LOOP_ATTN_RES, OP_TAG_MOE_ROUTER_PACK,
    OP_TAG_MOE_W3_GU, OP_TAG_MOE_W4_DN, OP_TAG_NORM_RESIDUAL, OP_TAG_SCONV,
};
use crate::EngineError;

use super::{
    args, ctx_linear, ctx_rmsnorm, pod, AttnResExecCtx, AttnResGlobals, AttnResLayerWeights,
    AttnResNormKind, CompiledAttnWindow, CompiledDispatchCtx, CompiledLayerWeights, CompiledLmMode,
    CompiledWsSlices, ExecBatch, INKLING_MAX_MOE_GROUPS, INKLING_UNPADDED_VOCAB, MISC_ARGMAX_I,
    MISC_ARGMAX_V, MISC_BATCH_META, MISC_KEFF,
};

pub(crate) const ATTNRES_KERNEL_UNITS: &[KernelUnit] = &[
    KernelUnit::W4a16Gemv,
    KernelUnit::MoeW4a16,
    KernelUnit::NormsRope,
    KernelUnit::EmbedSample,
    KernelUnit::FlashAttn,
    KernelUnit::SwaAttn,
    KernelUnit::LoopOps,
    KernelUnit::Nvfp4,
];

const H_POST_ATTN: usize = 0;
const H_PRELUDE: usize = 1;
const H_SAVED: usize = 2;
const H_PRIOR_LAST: usize = 3;
const H_IN0: usize = 4;
const H_IN1: usize = 5;
const H_IN2: usize = 6;
const H_BLOCKS: usize = 7;

const fn opt(c: bool, a: u64) -> u64 {
    if c {
        a
    } else {
        0
    }
}

fn ar_ctx<'a>(ctx: &CompiledDispatchCtx<'a>) -> Result<AttnResExecCtx<'a>, EngineError> {
    ctx.attn_res
        .ok_or_else(|| EngineError::Runtime("missing AttnResExecCtx".into()))
}

fn h_slot(ctx: &CompiledDispatchCtx<'_>, i: usize) -> DevSlice {
    ctx.ws
        .d_h_pool
        .offset_bytes(i * ctx.batch.m() * ctx.cfg.hidden_size as usize * 2)
}

pub(crate) fn load_attnres_embed_host(
    ctx: &L0Context,
    ld: &SafetensorsLoader,
    pfx: &str,
) -> Result<(String, PinnedHostBuffer), EngineError> {
    let ks = [
        format!("{pfx}.embed.weight"),
        format!("{pfx}.embed_tokens.weight"),
    ];
    let key = ld
        .find_first(&[&ks[0], &ks[1]])
        .ok_or_else(|| EngineError::Runtime("AttnRes missing embed.weight".into()))?
        .to_owned();
    let f16s = f32_slice_to_f16_bits(&load_quantized_f32(ld, &key)?.1);
    let mut buf = PinnedHostBuffer::alloc_aligned(ctx, f16s.len() * 2)?;
    buf.write_bytes(cast_slice(&f16s))?;
    Ok((key, buf))
}

pub(crate) struct LoadedAttnRes {
    pub(crate) arena: DeviceArena,
    pub(crate) globals: AttnResGlobals,
    pub(crate) layers: Vec<CompiledLayerWeights>,
    pub(crate) ar_layers: Vec<AttnResLayerWeights>,
    pub(crate) max_qrgs: usize,
}

struct ArLoad<'a> {
    ld: &'a SafetensorsLoader,
    cfg: &'a ModelConfig,
    llm: &'a str,
    lpfx: &'a str,
}

impl ArLoad<'_> {
    fn w4(
        &self,
        p: &mut WeightPass<'_>,
        lp: &str,
        sub: &str,
        r: usize,
        c: usize,
    ) -> Result<LinearWeight, EngineError> {
        let k = format!("{lp}.{sub}");
        p.custom_packed_probed(sub, TensorDType::W4A16G128, r, c, || {
            Ok(load_quantized_linear(self.ld, &k, TensorDType::W4A16G128)?)
        })
    }

    fn sc4(
        &self,
        p: &mut WeightPass<'_>,
        lp: &str,
        sub: &str,
        ch: usize,
    ) -> Result<DevSlice, EngineError> {
        let k = format!("{lp}.{sub}");
        p.custom_f32s(4 * ch, || {
            let v = self.ld.load_f32(&k)?.1;
            Ok((0..4 * ch)
                .map(|i| v[(i % ch) * 4 + (3 - i / ch)])
                .collect())
        })
    }

    fn f32a(&self, p: &mut WeightPass<'_>, rel: &str) -> Result<DevSlice, EngineError> {
        let k = p.key(rel);
        p.f32(rel, self.ld.tensor_info(&k)?.2.numel())
    }

    fn controllers(&self, p: &mut WeightPass<'_>, lp: &str) -> Result<[DevSlice; 3], EngineError> {
        let mut out = [DevSlice::null(); 3];
        for (dst, (suf, tr)) in out.iter_mut().zip([
            ("down_weight", false),
            ("forget_weight", true),
            ("gain_weight", true),
        ]) {
            let ks = ["attn", "k", "v", "mlp"].map(|s| format!("{lp}.controllers.{s}.{suf}"));
            let n = ks.iter().try_fold(0usize, |a, k| {
                Ok::<_, EngineError>(a + self.ld.tensor_info(k)?.2.numel())
            })?;
            let al = p.step_alloc(n * 2)?;
            if !p.is_upload() {
                continue;
            }
            let mut b = Vec::with_capacity(n);
            for k in &ks {
                let (sh, v) = self.ld.load_f32(k)?;
                let (rows, cols) = (sh[0], sh[1]);
                for idx in 0..v.len() {
                    let src = if tr {
                        (idx % rows) * cols + idx / rows
                    } else {
                        idx
                    };
                    b.push(f16::from_f32(v[src]).to_bits());
                }
            }
            *dst = p.upload_alloc(al, cast_slice(&b))?;
        }
        Ok(out)
    }

    fn layer(
        &self,
        p: &mut WeightPass<'_>,
        l: usize,
        win: CompiledAttnWindow,
        max_qrgs: &mut usize,
    ) -> Result<(CompiledLayerWeights, AttnResLayerWeights), EngineError> {
        let (lp, is_g, z) = (
            format!("{}.layers.{l}", self.llm),
            matches!(win, CompiledAttnWindow::Full),
            DevSlice::null(),
        );
        let (h, kvd, ne, inter) = (
            self.cfg.hidden_size as usize,
            self.cfg.kv_dim() as usize,
            self.cfg.moe.num_experts as usize,
            self.cfg.moe.moe_intermediate_size as usize,
        );
        let mut qrgs = 0usize;
        for (i, s) in ["wq_du", "wr_du", "gate_attn", "attn_sink_proj"]
            .into_iter()
            .enumerate()
        {
            let r = self
                .ld
                .tensor_info(&format!("{lp}.attn.{s}.weight"))?
                .2
                .shape[0];
            qrgs += if i == 3 {
                r.next_multiple_of(W4A16G128Spec::TILE_N)
            } else {
                r
            };
        }
        *max_qrgs = (*max_qrgs).max(qrgs);
        let rsh = &self
            .ld
            .tensor_info(&format!("{lp}.attn.rel_logits_proj.proj"))?
            .2
            .shape;
        let (rr, rc) = (rsh[0], rsh[1]);
        let d_rel = if rr == self.cfg.num_attention_heads as usize {
            0
        } else {
            rr as i32
        };
        let arq = if l > 0 {
            self.f32a(p, &format!("{}.attn_res.attn_queries.{}", self.llm, l - 1))?
        } else {
            z
        };
        let mq = self.f32a(p, &format!("{}.attn_res.mlp_queries.{l}", self.llm))?;
        let in_loop = (self.cfg.residual.loop_start_layer as usize
            ..self.cfg.residual.loop_end_layer as usize)
            .contains(&l);
        let ctrl = if in_loop {
            self.controllers(p, &lp)?
        } else {
            [z; 3]
        };
        p.with_prefix(&lp, |p| {
            let in_norms = if is_g { [p.f32("q_input_norm.weight", h)?, p.f32("k_input_norm.weight", h)?, p.f32("v_input_norm.weight", h)?] } else { [p.f32("attn_norm.weight", h)?, z, z] };
            let qkv = p.custom_packed(WeightQuant::W4A16G128, qrgs, h, || load_fused_qrgs(self.ld, &lp, qrgs))?;
            let (wk, wv) = (self.w4(p, &lp, "attn.wk_dv", kvd, h)?, self.w4(p, &lp, "attn.wv_dv", kvd, h)?);
            let rel = [self.f32a(p, "attn.q_l2_clip.scale")?, self.f32a(p, "attn.rel_l2_clip.scale")?, p.f16("attn.rel_logits_proj.proj", rr * rc)?];
            let (kw, vw, kp, vp) = if is_g {
                (p.f32("attn.k_sconv.static_w", 4 * kvd)?, p.f32("attn.v_sconv.static_w", 4 * kvd)?, p.f16("attn.k_sconv.weight_proj", 32 * h)?, p.f16("attn.v_sconv.weight_proj", 32 * h)?)
            } else {
                (self.sc4(p, &lp, "attn.k_sconv.weight", kvd)?, self.sc4(p, &lp, "attn.v_sconv.weight", kvd)?, z, z)
            };
            let sconv = [self.sc4(p, &lp, "attn_sconv.weight", h)?, kw, vw, kp, vp, self.sc4(p, &lp, "mlp_sconv.weight", h)?];
            let o_proj = self.w4(p, &lp, "attn.wo_ud", h, self.cfg.q_dim() as usize)?;
            let (mlp_n, rw, rb) = (p.f32("mlp_norm.weight", h)?, p.f16("mlp.gate.weight", ne * h)?, p.f32("mlp.gate.bias", ne)?);
            let eb = format!("{lp}.mlp.experts");
            let nv = self.ld.has(&format!("{eb}.w13_weight_scale_2"))
                || (self.ld.has(&format!("{eb}.w13_weight_amax")) && self.ld.has(&format!("{eb}.w13_weight_outer_scale_denominator")))
                || loader_has_nvfp4(self.ld, &format!("{eb}.0.gate_proj"));
            let eq = if nv { ExpertQuant::Nvfp4G16 } else { ExpertQuant::W4A16G128 };
            let spec = RoutedExpertPassSpec::new(ne, h, ne, (eq, eq), ExpertByteLens::compute(eq, eq, h, inter));
            let ex = load_routed_experts_pass(p, &spec, ExpertSeedPolicy::Identity, None, || Ok(load_fused_w13_experts_layer(self.ld, self.lpfx, l, ne, inter, h)?))?.0;
            Ok((
                CompiledLayerWeights::base(qkv, o_proj, (rw, rb), &(eq, ex), win),
                args!(AttnResLayerWeights; in_norms: in_norms, sconv: sconv, wk: wk, wv: wv, rel: rel, rel_dims: [rc as i32, d_rel], norms_q: [mlp_n, arq, mq], ctrl: ctrl),
            ))
        })
    }
}

pub(crate) fn load_attnres_weights(
    ctx: &L0Context,
    list: &mut ImmediateList,
    source: &CheckpointSource,
    ld: &SafetensorsLoader,
    cfg: &ModelConfig,
    (llm, lpfx, embed_key): (&str, &str, String),
    windows: &[CompiledAttnWindow],
) -> Result<LoadedAttnRes, EngineError> {
    let lm_k = [
        format!("{llm}.unembed.weight"),
        "lm_head.weight".into(),
        embed_key,
    ]
    .into_iter()
    .find(|k| ld.has(k))
    .ok_or_else(|| EngineError::Runtime("AttnRes missing unembed/lm_head".into()))?;
    let lm_pfx = lm_k.strip_suffix(".weight").unwrap_or(&lm_k).to_owned();
    let lm_nv = loader_has_nvfp4(ld, &lm_pfx) && cfg.active_lm_head_vocab == cfg.vocab_size;
    let (h, av) = (cfg.hidden_size as usize, cfg.active_lm_head_vocab as usize);
    let lm_q = if lm_nv {
        WeightQuant::Nvfp4G16
    } else {
        WeightQuant::W4A16G128
    };
    let loader = args!(ArLoad; ld: ld, cfg: cfg, llm: llm, lpfx: lpfx);
    let mut max_qrgs = 0usize;
    let tp = run_two_pass(
        ctx,
        list,
        DeviceArena::for_device(ctx),
        Some(source),
        (0, 0),
        |p| {
            let globals = p.with_prefix(llm, |p| {
                let w = [
                    p.f32("embed_norm.weight", h)?,
                    p.f32("attn_res.output_query", h)?,
                    loader.f32a(p, "middle_cycle_cross_pass_queries")?,
                    loader.f32a(p, "middle_cycle_cross_pass_kv_queries")?,
                    p.f32("norm.weight", h)?,
                ];
                let lm_head =
                    p.custom_packed(lm_q, av, h, || load_lm_head(ld, &lm_k, &lm_pfx, lm_nv, av))?;
                Ok(args!(AttnResGlobals; w: w, lm_head: lm_head))
            })?;
            let (mut ls, mut ex) = (
                Vec::with_capacity(windows.len()),
                Vec::with_capacity(windows.len()),
            );
            for (l, &win) in windows.iter().enumerate() {
                let (lw, ar) = loader.layer(p, l, win, &mut max_qrgs)?;
                ls.push(lw);
                ex.push(ar);
            }
            Ok((globals, ls, ex))
        },
    )?;
    Ok(
        args!(LoadedAttnRes; arena: tp.arena, globals: tp.value.0, layers: tp.value.1, ar_layers: tp.value.2, max_qrgs: max_qrgs),
    )
}

fn pack_bf16_w4(raw: &[u8], rows: usize, cols: usize) -> Result<PackedLinear, EngineError> {
    let (qw, sc) = quantize_pack_w4a16_g128_bf16(raw, rows, cols)?;
    Ok(PackedLinear::W4a16 { rows, cols, qw, sc })
}

fn load_lm_head(
    ld: &SafetensorsLoader,
    key: &str,
    pfx: &str,
    nv: bool,
    av: usize,
) -> Result<PackedLinear, EngineError> {
    if nv {
        return Ok(load_quantized_linear(ld, pfx, TensorDType::W4A16G128)?);
    }
    let info = &ld.tensor_info(key)?.2;
    if info.dtype == "BF16" && info.shape.len() == 2 {
        let (rd, cols) = (info.shape[0], info.shape[1]);
        let (rows, raw) = if av < rd {
            let mut b = vec![0u8; av * cols * 2];
            ld.read_tensor_range(key, 0, &mut b[..INKLING_UNPADDED_VOCAB.min(rd) * cols * 2])?;
            (av, b)
        } else {
            (rd, ld.load_raw_bytes(key)?.1)
        };
        return pack_bf16_w4(&raw, rows, cols);
    }
    let (sh, mut v) = load_quantized_f32(ld, key)?;
    let (mut rows, cols) = (sh[0], sh[1]);
    if av < rows {
        v.truncate(INKLING_UNPADDED_VOCAB.min(rows) * cols);
        v.resize(av * cols, 0.0);
        rows = av;
    }
    Ok(pack_f32_linear(&v, rows, cols, TensorDType::W4A16G128)?)
}

fn load_fused_qrgs(
    ld: &SafetensorsLoader,
    lp: &str,
    rows: usize,
) -> Result<PackedLinear, EngineError> {
    let ks =
        ["wq_du", "wr_du", "gate_attn", "attn_sink_proj"].map(|s| format!("{lp}.attn.{s}.weight"));
    if ks
        .iter()
        .all(|k| ld.tensor_info(k).is_ok_and(|(_, _, i)| i.dtype == "BF16"))
    {
        let (mut raw, mut cols) = (Vec::new(), 0usize);
        for k in &ks {
            let (i, b) = ld.load_raw_bytes(k)?;
            cols = i.shape[1];
            raw.extend_from_slice(&b);
        }
        raw.resize(rows * cols * 2, 0);
        return pack_bf16_w4(&raw, rows, cols);
    }
    let (mut all, mut cols) = (Vec::new(), 0usize);
    for k in &ks {
        let (sh, v) = load_quantized_f32(ld, k)?;
        cols = sh[1];
        all.extend_from_slice(&v);
    }
    all.resize(rows * cols, 0.0);
    Ok(pack_f32_linear(&all, rows, cols, TensorDType::W4A16G128)?)
}

fn depth_norm<S: ComputeSink + ?Sized>(
    ctx: &CompiledDispatchCtx<'_>,
    sink: &mut S,
    mut p: InklingDepthNormParams,
) -> Result<(), EngineError> {
    (p.hidden, p.eps) = (ctx.cfg.hidden_size as i32, ctx.cfg.rms_norm_eps);
    Ok(LoopKernels::new(ctx.catalog).inkling_depth_norm(sink, &p, ctx.batch.m() as i32)?)
}

fn ctrl_v2<S: ComputeSink + ?Sized>(
    ctx: &CompiledDispatchCtx<'_>,
    sink: &mut S,
    [x, cp, c, n, o]: [[u64; 3]; 5],
    ns: i32,
) -> Result<(), EngineError> {
    let (m, h) = (ctx.batch.m(), ctx.cfg.hidden_size as usize);
    let mh2 = m * h * 2;
    let p = pod!(InklingControllerV2Params;
        x0 = x[0], x1 = x[1], x2 = x[2], saved = h_slot(ctx, H_SAVED).addr(),
        prior_last = h_slot(ctx, H_PRIOR_LAST).addr(), cp_q0 = cp[0], cp_q1 = cp[1], cp_q2 = cp[2],
        w_down = c[0], w_up_forget = c[1], w_up_gain = c[2], norm0 = n[0], norm1 = n[1], norm2 = n[2],
        out0 = o[0], out1 = o[1], out2 = o[2], msg_scratch = ctx.ws.d_ctrl.addr(),
        cat_scratch = ctx.ws.d_ctrl.offset_bytes(3 * mh2).addr(), d_scratch = ctx.ws.d_ctrl.offset_bytes(9 * mh2).addr(),
        n_streams = ns, hidden = h as i32, eps = ctx.cfg.rms_norm_eps);
    Ok(LoopKernels::new(ctx.catalog).inkling_controller_v2(sink, &p, m as i32)?)
}

fn sconv_batch<S: ComputeSink + ?Sized>(
    ctx: &CompiledDispatchCtx<'_>,
    sink: &mut S,
    (v, ridx, w_static): (u16, usize, u64),
    (cur, res, out): (DevSlice, Option<DevSlice>, DevSlice),
) -> Result<(), EngineError> {
    let (ar, h, lk) = (
        ar_ctx(ctx)?,
        ctx.cfg.hidden_size as usize,
        LoopKernels::new(ctx.catalog),
    );
    let (iters, per_m) = ctx.batch.iters_per_m();
    sink.set_profile_tag(OP_TAG_SCONV);
    for i in 0..iters {
        let ((slot, pos), off) = (ctx.batch.slot_pos_at(i), i * h * 2);
        let ring = ar.ring_planes[v as usize].resolve(ctx.state_arena, slot)?[ridx].addr();
        let a = args!(InklingSconvResBatchedArgs; cur_in: cur.offset_bytes(off).addr(), w_static: w_static, ring: ring,
            res_in: res.map(|r| r.offset_bytes(off).addr()), out: out.offset_bytes(off).addr(), hidden: h as i32, batch_m: per_m, pos_imm: pos as i32, pos_dev: None);
        lk.inkling_sconv_res_batched(sink, &a)?;
    }
    Ok(())
}

fn d2d_ws<S: ComputeSink + ?Sized>(
    ctx: &mut CompiledDispatchCtx<'_>,
    sink: &mut S,
    src: DevSlice,
    dst: DevSlice,
) -> Result<(), EngineError> {
    let bytes = ctx.batch.m() * ctx.cfg.hidden_size as usize * 2;
    Ok(src.copy_d2d_same_arena(ctx.ws_arena, dst, sink, bytes, None, &[])?)
}

pub(crate) fn dispatch_loop_pass_prep<S: ComputeSink + ?Sized>(
    ctx: &mut CompiledDispatchCtx<'_>,
    sink: &mut S,
    pass: u8,
) -> Result<(), EngineError> {
    let prelude = h_slot(ctx, H_PRELUDE);
    if pass == 0 {
        return d2d_ws(ctx, sink, ctx.ws.d_residual, prelude);
    }
    d2d_ws(ctx, sink, h_slot(ctx, H_BLOCKS + 2), h_slot(ctx, H_SAVED))?;
    let p = pod!(InklingDepthNormParams; x = ctx.ws.d_residual.addr(), out0 = h_slot(ctx, H_PRIOR_LAST).addr(), n_out = 1);
    depth_norm(ctx, sink, p)?;
    d2d_ws(ctx, sink, prelude, ctx.ws.d_residual)
}

pub(crate) fn dispatch_attnres_depth_norm<S: ComputeSink + ?Sized>(
    ctx: &mut CompiledDispatchCtx<'_>,
    sink: &mut S,
    (l, bc, kind, up): (u16, u8, AttnResNormKind, bool),
) -> Result<(), EngineError> {
    let (ar, h, blocks, ws) = (
        ar_ctx(ctx)?,
        ctx.cfg.hidden_size as usize,
        h_slot(ctx, H_BLOCKS).addr(),
        ctx.ws,
    );
    let m = ctx.batch.m() as i32;
    match kind {
        AttnResNormKind::Embed => {
            sink.set_profile_tag(OP_TAG_NORM_RESIDUAL);
            ctx_rmsnorm(ctx, sink, ws.d_norm, ar.globals.w[0], ws.d_residual, m)
        }
        AttnResNormKind::PreAttn(is_g, is_bnd) => {
            let (pl, alw) = (l as usize, &ar.layers[l as usize]);
            let ins = [H_IN0, H_IN1, H_IN2].map(|i| h_slot(ctx, i).addr());
            sink.set_profile_tag(OP_TAG_LOOP_ATTN_RES);
            let p = pod!(InklingDepthNormParams;
                x = ws.d_residual.addr(), blocks = blocks, n_blocks = i32::from(bc),
                queries = opt(pl > 0, alw.norms_q[1].addr()), norm0 = opt(!up, alw.in_norms[0].addr()),
                norm1 = opt(!up && is_g, alw.in_norms[1].addr()), norm2 = opt(!up && is_g, alw.in_norms[2].addr()),
                out0 = if !is_g && up { ws.d_mlp_out.addr() } else { ins[0] }, out1 = opt(is_g, ins[1]), out2 = opt(is_g, ins[2]),
                partial_out = opt(is_bnd, h_slot(ctx, H_BLOCKS + usize::from(bc)).addr()), n_out = if is_g { 3 } else { 1 });
            depth_norm(ctx, sink, p)?;
            if up {
                let loc = pl - (ctx.cfg.residual.loop_start_layer as usize);
                let x = if is_g { ins } else { [ws.d_mlp_out.addr(); 3] };
                let (q2, q3) = (ar.globals.w[2], ar.globals.w[3]);
                let cp = [
                    q2.offset_bytes(2 * loc * h * 4).addr(),
                    q3.offset_bytes(2 * loc * h * 4).addr(),
                    q3.offset_bytes((2 * loc + 1) * h * 4).addr(),
                ];
                let n = if is_g {
                    alw.in_norms.map(DevSlice::addr)
                } else {
                    [alw.in_norms[0].addr(); 3]
                };
                ctrl_v2(ctx, sink, [x, cp, alw.ctrl.map(DevSlice::addr), n, ins], 3)?;
            }
            Ok(())
        }
        AttnResNormKind::PreMlp => {
            let alw = &ar.layers[l as usize];
            sink.set_profile_tag(OP_TAG_LOOP_ATTN_RES);
            let p = pod!(InklingDepthNormParams;
                x = h_slot(ctx, H_POST_ATTN).addr(), blocks = blocks, n_blocks = i32::from(bc),
                queries = alw.norms_q[2].addr(), norm0 = opt(!up, alw.norms_q[0].addr()),
                out0 = if up { ws.d_mlp_out.addr() } else { ws.d_norm.addr() }, n_out = 1);
            depth_norm(ctx, sink, p)?;
            if up {
                let (loc, rk) = (
                    l as usize - ctx.cfg.residual.loop_start_layer as usize,
                    INKLING_CROSS_PASS_RANK as usize,
                );
                let cp = [
                    ar.globals.w[2].offset_bytes((2 * loc + 1) * h * 4).addr(),
                    0,
                    0,
                ];
                let c = [
                    alw.ctrl[0].offset_bytes(6 * rk * h * 2).addr(),
                    alw.ctrl[1].offset_bytes(3 * rk * h * 2).addr(),
                    alw.ctrl[2].offset_bytes(3 * rk * h * 2).addr(),
                ];
                let x = [ws.d_mlp_out.addr(), 0, 0];
                ctrl_v2(
                    ctx,
                    sink,
                    [
                        x,
                        cp,
                        c,
                        [alw.norms_q[0].addr(), 0, 0],
                        [ws.d_norm.addr(), 0, 0],
                    ],
                    1,
                )?;
            }
            Ok(())
        }
        AttnResNormKind::Final => dispatch_attnres_final_lm(ctx, sink, bc),
    }
}

pub(crate) fn dispatch_swa_rel_attn<S: ComputeSink + ?Sized>(
    ctx: &mut CompiledDispatchCtx<'_>,
    sink: &mut S,
    (l, v, is_g, dist, swa_w): (u16, u16, bool, bool, i32),
) -> Result<(), EngineError> {
    let (ar, cfg, m) = (ar_ctx(ctx)?, ctx.cfg, ctx.batch.m());
    let (h, kvd, qd) = (
        cfg.hidden_size as usize,
        cfg.kv_dim() as usize,
        cfg.q_dim() as i32,
    );
    let (nh, nkv) = (
        cfg.num_attention_heads as i32,
        cfg.num_key_value_heads as i32,
    );
    let (lw, alw, in_q) = (
        ctx.layers[l as usize],
        &ar.layers[l as usize],
        h_slot(ctx, H_IN0),
    );
    let (in_k, in_v) = if dist {
        (h_slot(ctx, H_IN1), h_slot(ctx, H_IN2))
    } else {
        (in_q, in_q)
    };
    let (d_k, d_v) = (ctx.ws.d_kv_proj, ctx.ws.d_kv_proj.offset_bytes(m * kvd * 2));
    let (qrgs, lk) = (lw.qkv.out_features, LoopKernels::new(ctx.catalog));
    sink.set_profile_tag(OP_TAG_ATTN_GQA);
    let all_w4 = [lw.qkv.quant, alw.wk.quant, alw.wv.quant]
        .into_iter()
        .all(|q| q == WeightQuant::W4A16G128);
    if m == 1 && all_w4 {
        let p = pod!(InklingQrgsKvW4a16Params;
            in_q = in_q.addr(), in_k = in_k.addr(), in_v = in_v.addr(), qrgs_w = lw.qkv.w.addr(), qrgs_s = lw.qkv.s.addr(),
            wk_w = alw.wk.w.addr(), wk_s = alw.wk.s.addr(), wv_w = alw.wv.w.addr(), wv_s = alw.wv.s.addr(),
            qrgs_out = ctx.ws.d_qkv.addr(), k_out = d_k.addr(), v_out = d_v.addr());
        lk.inkling_qrgs_kv_w4a16(sink, &p, qrgs, kvd as i32, h as i32)?;
    } else {
        for (w, io) in [
            (lw.qkv, (in_q, ctx.ws.d_qkv)),
            (alw.wk, (in_k, d_k)),
            (alw.wv, (in_v, d_v)),
        ] {
            ctx_linear(ctx, sink, &w, io)?;
        }
    }
    let d_rel = if alw.rel_dims[1] > 0 {
        alw.rel_dims[1]
    } else {
        16
    };
    let max_kv = ar.visit_kv_slots[v as usize] as i32;
    for i in 0..m {
        let (slot, pos) = ctx.batch.slot_pos_at(i);
        let kv = ctx.kv_planes[v as usize].resolve(ctx.state_arena, slot)?;
        let rings = ar.ring_planes[v as usize].resolve(ctx.state_arena, slot)?;
        let p = pod!(InklingAttnPrepStoreQ8Params;
            qrgs = ctx.ws.d_qkv.offset_bytes(i * qrgs as usize * 2).addr(), k_proj = d_k.offset_bytes(i * kvd * 2).addr(),
            v_proj = d_v.offset_bytes(i * kvd * 2).addr(), in_k = opt(is_g, in_k.addr() + (i * h * 2) as u64),
            in_v = opt(is_g, in_v.addr() + (i * h * 2) as u64), k_sconv_w = alw.sconv[1].addr(), v_sconv_w = alw.sconv[2].addr(),
            k_sconv_proj = opt(is_g, alw.sconv[3].addr()), v_sconv_proj = opt(is_g, alw.sconv[4].addr()),
            k_ring = rings[2].addr(), v_ring = rings[3].addr(), q_clip_scale = alw.rel[0].addr(), rel_clip_scale = alw.rel[1].addr(),
            k_cache = kv[0].addr(), k_scales = kv[1].addr(), v_cache = kv[2].addr(), v_scales = kv[3].addr(),
            num_heads = nh, num_kv_heads = nkv, head_dim = cfg.head_dim as i32, d_rel = d_rel, hidden = h as i32,
            max_kv_slots = max_kv, pos_imm = pos as i32, qk_clip = cfg.mixer.qk_clip, rel_clip = cfg.mixer.rel_pos_clip, eps = cfg.rms_norm_eps);
        lk.inkling_attn_prep_store_q8(sink, &p, is_g)?;
    }
    let (r_dim, eff_swa) = (nh * d_rel, if is_g { 0 } else { swa_w });
    if let ExecBatch::Single {
        slot,
        m: sm,
        pos_start,
    } = ctx.batch
    {
        if sm > 1 {
            let kv = ctx.kv_planes[v as usize].resolve(ctx.state_arena, slot)?;
            let qa = ctx.ws.d_qkv.addr();
            let p = pod!(SwaAttnVerifyParams;
                q_in = qa, r_in = qa + (qd * 2) as u64, gate_in = qa + ((qd + r_dim) * 2) as u64,
                k_cache = kv[0].addr(), v_cache = kv[2].addr(), k_scales = kv[1].addr(), v_scales = kv[3].addr(),
                rel_logits_proj = alw.rel[2].addr(), sinks = qa + ((2 * qd + r_dim) * 2) as u64, out = ctx.ws.d_attn_out.addr(),
                num_heads = nh, pos_start = pos_start as i32, swa_window = eff_swa,
                q_stride = qrgs, r_stride = qrgs, gate_stride = qrgs, sinks_stride = qrgs,
                d_rel = d_rel, max_kv_slots = max_kv, rel_ext = alw.rel_dims[0], is_global = u32::from(is_g));
            return Ok(lk.swa_attn_verify(sink, &p, (sm as i32, nkv), 0, None, &[])?);
        }
    }
    for i in 0..m {
        let (slot, pos) = ctx.batch.slot_pos_at(i);
        let kv = ctx.kv_planes[v as usize].resolve(ctx.state_arena, slot)?;
        let qa = ctx.ws.d_qkv.offset_bytes(i * qrgs as usize * 2).addr();
        let p = pod!(SwaAttnDecodeParams;
            q_in = qa, r_in = qa + (qd * 2) as u64, gate_in = qa + ((qd + r_dim) * 2) as u64,
            k_cache = kv[0].addr(), v_cache = kv[2].addr(), k_scales = kv[1].addr(), v_scales = kv[3].addr(),
            rel_logits_proj = alw.rel[2].addr(), sinks = qa + ((2 * qd + r_dim) * 2) as u64,
            out = ctx.ws.d_attn_out.offset_bytes(i * qd as usize * 2).addr(), pos_imm = pos as i32, swa_window = eff_swa,
            d_rel = d_rel, max_kv_slots = max_kv, rel_ext = alw.rel_dims[0], is_global = u32::from(is_g));
        lk.swa_attn_decode(sink, &p, (nh, nkv), 0, None, &[])?;
    }
    Ok(())
}

pub(crate) fn dispatch_oproj_sconv_res<S: ComputeSink + ?Sized>(
    ctx: &mut CompiledDispatchCtx<'_>,
    sink: &mut S,
    (l, v, add_res): (u16, u16, bool),
) -> Result<(), EngineError> {
    let (ar, post, lw) = (
        ar_ctx(ctx)?,
        h_slot(ctx, H_POST_ATTN),
        ctx.layers[l as usize],
    );
    let alw = &ar.layers[l as usize];
    sink.set_profile_tag(OP_TAG_ATTN_GQA);
    if let ExecBatch::Single {
        slot,
        m: 1,
        pos_start,
    } = ctx.batch
    {
        if lw.o_proj.quant == WeightQuant::W4A16G128 {
            let ring = ar.ring_planes[v as usize].resolve(ctx.state_arena, slot)?[0].addr();
            let p = pod!(InklingOProjSconvResParams;
                x = ctx.ws.d_attn_out.addr(), o_w = lw.o_proj.w.addr(), o_s = lw.o_proj.s.addr(),
                w_static = alw.sconv[0].addr(), ring = ring, res_in = opt(add_res, ctx.ws.d_residual.addr()),
                out = post.addr(), hidden = ctx.cfg.hidden_size as i32, q_dim = ctx.cfg.q_dim() as i32, pos_imm = pos_start as i32);
            return Ok(LoopKernels::new(ctx.catalog).inkling_o_proj_sconv_res(sink, &p)?);
        }
    }
    ctx_linear(ctx, sink, &lw.o_proj, (ctx.ws.d_attn_out, ctx.ws.d_mlp_out))?;
    sconv_batch(
        ctx,
        sink,
        (v, 0, alw.sconv[0].addr()),
        (ctx.ws.d_mlp_out, add_res.then_some(ctx.ws.d_residual), post),
    )
}

pub(crate) fn dispatch_moe_sconv_block<S: ComputeSink + ?Sized>(
    ctx: &CompiledDispatchCtx<'_>,
    sink: &mut S,
    l: u16,
    v: u16,
) -> Result<(), EngineError> {
    let (ar, cfg, m, post) = (
        ar_ctx(ctx)?,
        ctx.cfg,
        ctx.batch.m(),
        h_slot(ctx, H_POST_ATTN),
    );
    let (h, ne, tk, inter) = (
        cfg.hidden_size as usize,
        cfg.moe.num_experts as usize,
        cfg.moe.num_experts_per_tok as usize,
        cfg.moe.moe_intermediate_size as usize,
    );
    let (lw, alw) = (&ctx.layers[l as usize], &ar.layers[l as usize]);
    sink.set_profile_tag(OP_TAG_MOE_ROUTER_PACK);
    let rp = pod!(InklingMoeRouterTopkParams;
        x = ctx.ws.d_norm.addr(), router_weight = lw.router_w.addr(), router_bias = lw.router_bias.addr(),
        logits_scratch = ctx.ws.d_router_logits.addr(), out_expert_ids = ctx.ws.d_router_ids.addr(),
        out_expert_weights = ctx.ws.d_router_wts.addr(),
        k_eff_accum = opt(ar.moe_top_p < 1.0 && ar.moe_min_k < tk, ctx.ws.d_misc.offset_bytes(MISC_KEFF).addr()),
        num_experts = ne as i32, hidden = h as i32, top_k = tk as i32, min_k = ar.moe_min_k as i32,
        top_p = ar.moe_top_p, route_scale = cfg.moe.route_scale);
    LoopKernels::new(ctx.catalog).inkling_moe_router_topk(sink, &rp, m as i32)?;
    if let ExecBatch::Single {
        slot,
        m: 1,
        pos_start,
    } = ctx.batch
    {
        let ring = ar.ring_planes[v as usize].resolve(ctx.state_arena, slot)?[1].addr();
        let gu = pod!(MoeM1GateUpParams;
            x = ctx.ws.d_norm.addr(), experts_qw = lw.experts.gu_qw.addr(), experts_sc = lw.experts.gu_sc.addr(),
            experts_global_scales = lw.experts.gu_gs.addr(), active_expert_ids = ctx.ws.d_router_ids.addr(),
            out_mid = ctx.ws.d_moe_mid.addr(), inter = inter as i32, act_p0 = cfg.moe.swiglu_gate_cap, act_p1 = cfg.moe.swiglu_up_cap);
        let dn = pod!(MoeDownSconvResParams;
            x_mid = ctx.ws.d_moe_mid.addr(), experts_qw = lw.experts.dn_qw.addr(), experts_sc = lw.experts.dn_sc.addr(),
            experts_global_scales = lw.experts.dn_gs.addr(), active_expert_ids = ctx.ws.d_router_ids.addr(),
            active_expert_weights = ctx.ws.d_router_wts.addr(), w_static = alw.sconv[5].addr(), ring = ring,
            res_in = post.addr(), out = ctx.ws.d_residual.addr(), num_active = tk as i32, hidden = h as i32, inter = inter as i32, pos_imm = pos_start as i32);
        sink.set_profile_tag(OP_TAG_MOE_W3_GU);
        if lw.experts_quant == ExpertQuant::Nvfp4G16 {
            let nv = Nvfp4Kernels::new(ctx.catalog);
            nv.moe_nvfp4_gate_up_swiglu(sink, &gu, (tk as i32, h as i32), 0, None, &[])?;
            sink.set_profile_tag(OP_TAG_MOE_W4_DN);
            return Ok(nv.moe_nvfp4_down_sconv_res(sink, &dn, 0, None, &[])?);
        }
        let lk = LoopKernels::new(ctx.catalog);
        lk.inkling_moe_gate_up_swiglu(sink, &gu, tk as i32, h as i32)?;
        sink.set_profile_tag(OP_TAG_MOE_W4_DN);
        return Ok(lk.inkling_moe_down_sconv_res(sink, &dn)?);
    }
    let (cat, ids, st) = (
        ctx.catalog,
        (ctx.ws.d_router_ids.addr(), ctx.ws.d_router_wts.addr(), None),
        ctx.addrs.slot_table,
    );
    let meta = if m <= MAX_VERIFY_M {
        let bm = ctx.ws.d_misc.offset_bytes(MISC_BATCH_META).addr();
        build_batch_hot_meta_dev(cat, sink, ids, st, bm, (m, tk))?
    } else {
        let mg = resident_prefill_max_groups(m, tk, ne).min(INKLING_MAX_MOE_GROUPS);
        let tgt = args!(MoeMetaTarget::Flat; base: ctx.ws.d_moe_meta.addr(), max_groups: INKLING_MAX_MOE_GROUPS, max_m: ctx.prefill_chunk_m);
        build_prefill_hot_meta_dev(cat, sink, ids, st, tgt, (m, ne, tk, mg))?
    };
    let disp = pod!(GroupedMoeDispatch;
        quants = (lw.experts_quant, lw.experts_quant),
        activation = MoeActivation::SwiGlu { gate_cap: cfg.moe.swiglu_gate_cap, up_cap: cfg.moe.swiglu_up_cap },
        weights = lw.experts.addrs(), meta = meta,
        io = pod!(GroupedMoeIo; x = ctx.ws.d_norm.addr(), mid = ctx.ws.d_moe_mid.addr(), pair_out = ctx.ws.d_pair_out.addr(), y = ctx.ws.d_mlp_out.addr()),
        m = m as i32, hidden = h as i32, inter = inter as i32);
    dispatch_grouped_moe_pair(cat, sink, &disp, None)?;
    let io = (ctx.ws.d_mlp_out, Some(post), ctx.ws.d_residual);
    sconv_batch(ctx, sink, (v, 1, alw.sconv[5].addr()), io)
}

pub(crate) fn dispatch_attnres_lm_row<S: ComputeSink + ?Sized>(
    catalog: &KernelCatalog,
    sink: &mut S,
    w_arena: &DeviceArena,
    ws_arena: &mut DeviceArena,
    ws: &CompiledWsSlices,
    lm_head: &LinearWeight,
    (row_in, cfg, write_f32): (DevSlice, &ModelConfig, bool),
) -> Result<(), EngineError> {
    let av = cfg.active_lm_head_vocab as i32;
    sink.set_profile_tag(OP_TAG_LM_HEAD_ARGMAX);
    lm_head.linear_f16(
        catalog,
        sink,
        w_arena,
        ws_arena,
        (row_in, ws.d_logits_f16),
        1,
    )?;
    let a = args!(InklingF16SoftcapArgmaxArgs; logits_f16: ws.d_logits_f16.addr(), logits_f32_out: write_f32.then_some(ws.d_logits.addr()),
        out_token: ws.d_misc.addr(), draft_vocab_map: None, argmax_vals: ws.d_misc.offset_bytes(MISC_ARGMAX_V).addr(),
        argmax_idxs: ws.d_misc.offset_bytes(MISC_ARGMAX_I).addr(), active_vocab: av, argmax_vocab: av.min(INKLING_UNPADDED_VOCAB as i32),
        softcap: cfg.residual.final_logit_softcap);
    Ok(LoopKernels::new(catalog).inkling_f16_softcap_argmax(sink, &a)?)
}

pub(crate) fn dispatch_attnres_final_lm<S: ComputeSink + ?Sized>(
    ctx: &mut CompiledDispatchCtx<'_>,
    sink: &mut S,
    bc: u8,
) -> Result<(), EngineError> {
    if matches!(ctx.lm_mode, CompiledLmMode::Skip) {
        return Ok(());
    }
    let (ar, h, m) = (ar_ctx(ctx)?, ctx.cfg.hidden_size as usize, ctx.batch.m());
    sink.set_profile_tag(OP_TAG_LOOP_ATTN_RES);
    depth_norm(
        ctx,
        sink,
        pod!(InklingDepthNormParams;
        x = ctx.ws.d_residual.addr(), blocks = h_slot(ctx, H_BLOCKS).addr(), n_blocks = i32::from(bc),
        queries = ar.globals.w[1].addr(), norm0 = ar.globals.w[4].addr(), out0 = ctx.ws.d_norm.addr(), n_out = 1),
    )?;
    if let CompiledLmMode::LastOnly { write_logits_f32 } = ctx.lm_mode {
        let row = ctx.ws.d_norm.offset_bytes((m - 1) * h * 2);
        dispatch_attnres_lm_row(
            ctx.catalog,
            sink,
            ctx.weight_arena,
            ctx.ws_arena,
            ctx.ws,
            &ar.globals.lm_head,
            (row, ctx.cfg, write_logits_f32),
        )?;
    }
    Ok(())
}
