//! Stateless Dynamic Hyper-Connections (`DHC-4`), 4-stream multimodal embedding replication,
//! fused HC residual injection, packed mixed W3/W4 MoE dispatch, and LBL prefill windowing.

use serde::{Deserialize, Serialize};
use xedeek_core::ModelConfig;
use xedeek_l0::{ComputeSink, DeviceArena, KernelCatalog, L0Result, MiscKernels, PinnedHostBuffer};

use crate::causal_target::{DenseNvfp4SeqBuf, DevSlice, ExpertQuant, MAX_VERIFY_M};
use crate::linear_dispatch::{LinearWeight, WeightQuant};
use crate::moe::{
    dispatch_resident_packed_moe, HcDownInjectPlan, LblHostWorkspace, MoeExecutor, MoeGpuCtx,
    MoePass, PackedLayerStep, SharedExpertWeights, LBL_WINDOW_TOKENS, PREFILL_CHUNK_M,
};
use crate::multimodal::ActiveMultimodalState;
use crate::telemetry::op_profiler::{OP_TAG_DHC, OP_TAG_HC_INJECT};
use crate::telemetry::step_metrics::EngineStepTracker;
use crate::EngineError;

use super::super::{
    compiled_packed_moe_io, ws_slot, CompiledDispatchCtx, CompiledEngine, CompiledLayerWeights,
    CompiledWsSlices, WsSlot,
};

/// Prefill execution parity mode for `DynamicHc` prompts and prefix checkpoints.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "kebab-case")]
pub enum PrefillParityMode {
    /// Wide chunked prefill (`PrefillPlan::Chunked`).
    #[default]
    Fast,
    /// Bitwise prefill-vs-decode parity (`PrefillPlan::PageTail`) on Qwen4 indirect-expert
    /// `B == 1`, `prefill_chunk_m == 512` loads.
    StrictBitwise,
}

/// Device slices for one dynamic hyper-connection block.
#[derive(Debug, Clone, Copy, Default)]
pub struct DynamicHcDeviceWeights {
    pub(crate) active: bool,
    pub(crate) quant: WeightQuant,
    pub(crate) lowrank: i32,
    pub(crate) up_k_pad: i32,
    pub(crate) hc_norm: DevSlice,
    pub(crate) down: LinearWeight,
    pub(crate) up: LinearWeight,
    pub(crate) inject_w: DevSlice,
}

/// Dynamic operands for [`DynamicHcDeviceWeights::fused_2k`].
#[derive(Debug, Clone, Copy)]
pub(crate) struct DhcFusedLaunchArgs {
    pub(crate) x_hc: u64,
    pub(crate) hc_normed_scratch: u64,
    pub(crate) hc_mid_pad_scratch: u64,
    pub(crate) out_mixed: u64,
    pub(crate) out_post: Option<u64>,
    pub(crate) hidden: i32,
    pub(crate) eps: f32,
    pub(crate) m: i32,
}

impl DynamicHcDeviceWeights {
    /// Returns whether these DHC weights and `(hidden, m)` satisfy the fused 2-kernel pipeline.
    #[inline]
    pub(crate) const fn supports_fused_2k(&self, hidden: i32, m: i32) -> bool {
        matches!(self.quant, WeightQuant::W4A16G128 | WeightQuant::Q8G128)
            && m > 0
            && m <= 8
            && hidden > 0
            && hidden % 32 == 0
            && self.lowrank > 0
            && self.lowrank % 16 == 0
            && self.up_k_pad >= self.lowrank
            && self.up_k_pad % 128 == 0
    }

    /// Launches the fused 2-kernel Dynamic HC-4 pipeline for the weight quantization format.
    #[inline]
    pub(crate) fn fused_2k<S: ComputeSink + ?Sized>(
        &self,
        catalog: &KernelCatalog,
        sink: &mut S,
        args: DhcFusedLaunchArgs,
    ) -> L0Result<()> {
        let format = match self.quant {
            WeightQuant::W4A16G128 => xedeek_l0::DhcWeightFormat::W4A16,
            WeightQuant::Q8G128 => xedeek_l0::DhcWeightFormat::Q8_0,
            other @ (WeightQuant::F16 | WeightQuant::Nvfp4G16 | WeightQuant::W4A16G32Asym) => {
                return Err(xedeek_l0::L0Error::InvalidArgument(format!(
                    "DHC fused_2k supports only W4A16G128 or Q8G128 (got {other:?})"
                )));
            }
        };
        xedeek_l0::MiscKernels::new(catalog).dhc4_fused_2k(
            sink,
            &xedeek_l0::DhcFused2kArgs {
                format,
                x_hc: args.x_hc,
                hc_norm_w: self.hc_norm.addr(),
                inject_w_f16: self.inject_w.opt_addr(),
                down_w: self.down.w.addr(),
                down_s: self.down.s.addr(),
                up_w: self.up.w.addr(),
                up_s: self.up.s.addr(),
                hc_normed_scratch: args.hc_normed_scratch,
                hc_mid_pad_scratch: args.hc_mid_pad_scratch,
                out_mixed: args.out_mixed,
                out_post: args.out_post,
                hidden: args.hidden,
                lowrank: self.lowrank,
                up_k_pad: self.up_k_pad,
                eps: args.eps,
                m: args.m,
                prev_block_out: None,
                prev_h_post: None,
                x_hc_injected_out: None,
            },
            None,
            &[],
        )
    }
}

/// Pre-sublayer norm, static Hyper-Connections vectors, and optional Dynamic HC-4 weights.
#[derive(Debug, Clone, Copy, Default)]
pub struct HcLayerWeights {
    pub(crate) norm: DevSlice,
    pub(crate) hc_pre: DevSlice,
    pub(crate) hc_post: DevSlice,
    pub(crate) hc_res: DevSlice,
    pub(crate) dhc: DynamicHcDeviceWeights,
}

impl HcLayerWeights {
    #[inline]
    #[must_use]
    pub(crate) const fn post_addr(&self, ws_hc_post: DevSlice) -> u64 {
        if self.dhc.active {
            ws_hc_post.addr()
        } else {
            self.hc_post.addr()
        }
    }

    #[inline]
    #[must_use]
    pub(crate) const fn post_stride(&self) -> i32 {
        if self.dhc.active {
            4
        } else {
            0
        }
    }
}

/// Packed DHC-4 Sparse MoE + optional shared expert weights for one layer.
#[derive(Debug, Clone, Copy)]
pub(crate) struct PackedMoeLayerWeights {
    pub(crate) router_w: DevSlice,
    pub(crate) router_bias: DevSlice,
    pub(crate) shared_expert: Option<SharedExpertWeights>,
    pub(crate) hot_experts: crate::moe::HotExpertSlices,
}

impl PackedMoeLayerWeights {
    #[inline]
    #[must_use]
    pub(crate) fn shared_expert(&self) -> Option<&SharedExpertWeights> {
        self.shared_expert.as_ref().filter(|sh| sh.gu_w.addr() != 0)
    }
}

/// Replicates FP16 token embeddings across 4 HC streams into `dst` and overlays multimodal tokens.
pub(crate) fn fill_replicated_embeddings(
    raw: &[u8],
    cfg: &ModelConfig,
    mm: Option<&ActiveMultimodalState>,
    toks: &[i32],
    pos_start: usize,
    dst: &mut [u8],
    mut clamped_out: Option<&mut [i32]>,
) -> Result<(), EngineError> {
    let (h, vmax) = (
        cfg.hidden_size as usize,
        cfg.vocab_size.saturating_sub(1) as i32,
    );
    let emb_b = h * 2;
    for (ti, &tok) in toks.iter().enumerate() {
        let c = tok.clamp(0, vmax);
        if let Some(out) = clamped_out.as_deref_mut() {
            out[ti] = c;
        }
        let src = &raw[(c as usize) * emb_b..(c as usize + 1) * emb_b];
        for s in 0..4 {
            let b = (ti * 4 + s) * emb_b;
            dst[b..b + emb_b].copy_from_slice(src);
        }
    }
    if let Some(mm) = mm {
        mm.overlay_embeddings(pos_start, toks.len(), h, dst)?;
    }
    Ok(())
}

/// Dispatches Dynamic HC-4 input mix (`dhc4_fused_2k` for `m <= 8`, generic 5-step for `m > 8`).
pub(crate) fn dispatch_dynamic_hc_input<S: ComputeSink + ?Sized>(
    (cat, cfg, w_arena, ws): (&KernelCatalog, &ModelConfig, &DeviceArena, &CompiledWsSlices),
    sink: &mut S,
    ws_arena: &mut DeviceArena,
    dhc: &DynamicHcDeviceWeights,
    (x_hc, out_mixed, out_post): (DevSlice, DevSlice, Option<u64>),
    m: i32,
) -> Result<(), EngineError> {
    let (h, eps) = (cfg.hidden_size as i32, cfg.rms_norm_eps);
    sink.set_profile_tag(OP_TAG_DHC);
    if dhc.supports_fused_2k(h, m) {
        let a = DhcFusedLaunchArgs {
            x_hc: x_hc.addr(),
            hc_normed_scratch: ws.d_hc_normed.addr(),
            hc_mid_pad_scratch: ws.d_hc_mid_pad.addr(),
            out_mixed: out_mixed.addr(),
            out_post,
            hidden: h,
            eps,
            m,
        };
        return Ok(dhc.fused_2k(cat, sink, a)?);
    }
    let misc = MiscKernels::new(cat);
    let (normed, mid, mid_pad, gate) = (ws.d_hc_normed, ws.d_hc_mid, ws.d_hc_mid_pad, ws.d_hc_gate);
    misc.dhc_4stream_rmsnorm_inject_post(
        sink,
        x_hc.addr(),
        dhc.hc_norm.addr(),
        dhc.inject_w.opt_addr(),
        normed.addr(),
        out_post,
        h,
        eps,
        m,
    )?;
    dhc.down
        .linear_f16(cat, sink, w_arena, ws_arena, (normed, mid), m)?;
    misc.dhc_silu_pad(
        sink,
        mid.addr(),
        mid_pad.addr(),
        dhc.lowrank,
        dhc.up_k_pad,
        m,
    )?;
    dhc.up
        .linear_f16(cat, sink, w_arena, ws_arena, (mid_pad, gate), m)?;
    Ok(misc.dhc_gated_mix(sink, gate.addr(), normed.addr(), out_mixed.addr(), h, m)?)
}

/// Dispatches HC/DHC 4-stream collapse (`x_hc -> dst`) with optional static RMSNorm on `sink`.
pub(crate) fn dispatch_hc_input_norm<S: ComputeSink + ?Sized>(
    ctx: (&KernelCatalog, &ModelConfig, &DeviceArena, &CompiledWsSlices),
    sink: &mut S,
    ws_arena: &mut DeviceArena,
    dhc: &DynamicHcDeviceWeights,
    (hc_pre, hc_res, norm_w, x_hc, dst): (DevSlice, Option<DevSlice>, DevSlice, DevSlice, DevSlice),
    m: usize,
    write_post: bool,
) -> Result<(), EngineError> {
    let (cat, cfg, w_arena, ws) = ctx;
    if dhc.active {
        let post = write_post.then_some(ws.d_hc_post.addr());
        return dispatch_dynamic_hc_input(ctx, sink, ws_arena, dhc, (x_hc, dst, post), m as i32);
    }
    let (h, eps) = (cfg.hidden_size as i32, cfg.rms_norm_eps);
    for ti in 0..m {
        let xhc_t = x_hc.offset_bytes(ti * 8 * h as usize).addr();
        let xin_t = ws.d_x_in.offset_bytes(ti * 2 * h as usize).addr();
        let res = hc_res.map(DevSlice::addr);
        MiscKernels::new(cat).hc_input_mix(
            sink,
            xhc_t,
            hc_pre.addr(),
            xin_t,
            h,
            1,
            res,
            res.map(|_| xhc_t),
        )?;
    }
    crate::causal_target::rmsnorm_f16_typed(
        cat, sink, ws_arena, w_arena, ws.d_x_in, norm_w, dst, m as i32, h, eps,
    )
}

/// Injects one `[m, hidden]` block output back into `ws.d_xhc` using DHC or static `h_post`.
pub(crate) fn dispatch_inject_hc_block<S: ComputeSink + ?Sized>(
    (cat, hidden, ws): (&KernelCatalog, usize, &CompiledWsSlices),
    sink: &mut S,
    dhc_active: bool,
    block_out: DevSlice,
    hc_post_static: DevSlice,
    m: usize,
) -> Result<(), EngineError> {
    let misc = MiscKernels::new(cat);
    sink.set_profile_tag(OP_TAG_HC_INJECT);
    for ti in 0..if dhc_active { 1 } else { m } {
        let (xhc, bo) = (
            ws.d_xhc.offset_bytes(ti * 8 * hidden).addr(),
            block_out.offset_bytes(ti * 2 * hidden).addr(),
        );
        let (post, bn) = if dhc_active {
            (ws.d_hc_post.addr(), m as i32)
        } else {
            (hc_post_static.addr(), 1)
        };
        misc.hc_block_inject(sink, xhc, bo, post, xhc, hidden as i32, bn, None)?;
    }
    Ok(())
}

/// Launches fused `w4a16_linear_hc_inject` directly into `ws.d_xhc` or standard `linear_f16` into `ws.d_mlp_out`.
pub(crate) fn dispatch_linear_or_hc_inject<S: ComputeSink + ?Sized>(
    (cat, w_arena, ws_arena, ws): (
        &KernelCatalog,
        &DeviceArena,
        &mut DeviceArena,
        &CompiledWsSlices,
    ),
    sink: &mut S,
    x: DevSlice,
    weight: &LinearWeight,
    m: i32,
    (fuse_hc, hc_post, hc_post_stride): (bool, u64, i32),
) -> Result<(), EngineError> {
    if fuse_hc {
        let args = xedeek_l0::W4a16HcInjectArgs {
            x: x.addr(),
            qweight: weight.w.addr(),
            scales: weight.s.addr(),
            x_hc: ws.d_xhc.addr(),
            hc_post,
            hc_post_stride,
            m,
            n: weight.out_features,
            k: weight.in_features,
        };
        Ok(
            xedeek_l0::W4a16Kernels::new(cat).w4a16_linear_hc_inject(sink, &args, None, &[])?,
        )
    } else {
        Ok(weight.linear_f16(cat, sink, w_arena, ws_arena, (x, ws.d_mlp_out), m)?)
    }
}

/// Returns whether a DHC-4 layer's token mixer output projection fuses directly into `ws.d_xhc`.
#[inline]
pub(crate) fn dhc_mixer_fuses_hc(
    cfg: &ModelConfig,
    lw: &CompiledLayerWeights,
    allow_fuse_hc: bool,
) -> bool {
    let out_q = match &lw.token_mixer {
        super::super::TokenMixerWeights::Gdn(g) => g.out.quant,
        super::super::TokenMixerWeights::Qsa(q) => q.o_proj.quant,
        _ => return false,
    };
    allow_fuse_hc && cfg.residual.hc_count == 4 && out_q == WeightQuant::W4A16G128
}

#[inline]
fn mlp_post_addrs(
    mlp_hc: &HcLayerWeights,
    pm: &PackedMoeLayerWeights,
    ws: &CompiledWsSlices,
) -> (u64, Option<u64>, bool) {
    let sh = pm.shared_expert();
    let has_gate = sh.is_some_and(|s| s.gate_w.addr() != 0);
    let mp = mlp_hc.post_addr(ws.d_hc_post);
    let sp = sh.map(|_| {
        if has_gate {
            ws.d_shared_hc_post.addr()
        } else {
            mp
        }
    });
    (mp, sp, has_gate)
}

/// Builds a [`PackedLayerStep`] for a DHC-4 packed MoE layer (also shared by Qwen4 MTP).
#[inline]
pub(crate) fn make_packed_step<'a>(
    cfg: &'a ModelConfig,
    ws: &CompiledWsSlices,
    quants: (ExpertQuant, ExpertQuant),
    nvfp4_seq: Option<&'a DenseNvfp4SeqBuf>,
    (moe_top_p, moe_min_k): (f32, i32),
    mlp_hc: &HcLayerWeights,
    pm: &'a PackedMoeLayerWeights,
    (layer, m, fuse_hc): (usize, usize, bool),
) -> PackedLayerStep<'a> {
    let (mp, sp, has_gate) = mlp_post_addrs(mlp_hc, pm, ws);
    PackedLayerStep {
        cfg,
        layer,
        m,
        quants,
        hot_addrs: pm.hot_experts.addrs(),
        shared: pm.shared_expert(),
        router_w: pm.router_w.addr(),
        router_bias: pm.router_bias.opt_addr(),
        router_logits: ws.d_router_logits.addr(),
        nvfp4_seq,
        io: compiled_packed_moe_io(ws),
        hc_post: Some((mp, mlp_hc.dhc.active)),
        hc_plan: fuse_hc.then_some(HcDownInjectPlan {
            x_hc: ws.d_xhc.addr(),
            mlp_post: mp,
            sh_post: sp.unwrap_or(0),
            mlp_post_stride: mlp_hc.post_stride(),
            sh_post_stride: if mlp_hc.dhc.active || has_gate { 4 } else { 0 },
        }),
        moe_top_p,
        moe_min_k,
    }
}

/// Injects MoE + optional shared-expert + optional CPU cold residual into `ws.d_xhc` on `sink`.
pub(crate) fn dispatch_inject_moe_residual<S: ComputeSink + ?Sized>(
    (cat, h, ws): (&KernelCatalog, usize, &CompiledWsSlices),
    sink: &mut S,
    mlp_hc: &HcLayerWeights,
    pm: &PackedMoeLayerWeights,
    (m, gpu_wrote, has_cold, cold_only): (usize, bool, bool, bool),
) -> Result<(), EngineError> {
    if cold_only && !has_cold {
        return Ok(());
    }
    let (dhc, misc) = (mlp_hc.dhc.active, MiscKernels::new(cat));
    let (mp, sp, has_gate) = mlp_post_addrs(mlp_hc, pm, ws);
    sink.set_profile_tag(OP_TAG_HC_INJECT);
    let (y_add, moe_on, bn) = (
        (gpu_wrote && has_cold).then_some(ws.d_y_cpu.addr()),
        gpu_wrote || has_cold,
        if dhc { m as i32 } else { 1 },
    );
    for ti in 0..if dhc { 1 } else { m } {
        let (xhc, off) = (ws.d_xhc.offset_bytes(ti * 8 * h).addr(), ti * 2 * h);
        if cold_only {
            let out = ws.d_y_cpu.offset_bytes(off).addr();
            misc.hc_block_inject(sink, xhc, out, mp, xhc, h as i32, bn, None)?;
            continue;
        }
        let moe = ws.d_moe_out.offset_bytes(off).addr();
        let sh = sp.map(|_| ws.d_shared_out.offset_bytes(off).addr());
        let shp = sp.map(|p| {
            if !dhc && has_gate {
                ws.d_shared_hc_post.offset_bytes(ti * 16).addr()
            } else {
                p
            }
        });
        let yt = y_add.map(|b| b + off as u64);
        if moe_on && (sp.is_some() || yt.is_some()) {
            misc.hc_dual_block_inject_with_residual(
                sink, xhc, moe, mp, sh, shp, xhc, h as i32, bn, yt,
            )?;
        } else if let Some((out, post)) = if moe_on { Some((moe, mp)) } else { sh.zip(shp) } {
            misc.hc_block_inject(sink, xhc, out, post, xhc, h as i32, bn, None)?;
        }
    }
    Ok(())
}

/// Dispatches a full-resident DHC-4 packed MoE layer on `sink` (used by MTP & offline tests).
#[expect(clippy::too_many_arguments, reason = "flat resident DHC MoE operands")]
pub(crate) fn dispatch_resident_dhc_moe<S: ComputeSink + ?Sized>(
    (cat, cfg, w_arena, ws_arena, ws): (
        &KernelCatalog,
        &ModelConfig,
        &DeviceArena,
        &mut DeviceArena,
        &CompiledWsSlices,
    ),
    sink: &mut S,
    mlp_hc: &HcLayerWeights,
    pm: &PackedMoeLayerWeights,
    (quants, nvfp4_seq, moe_top_p, moe_min_k): (
        (ExpertQuant, ExpertQuant),
        Option<&DenseNvfp4SeqBuf>,
        f32,
        i32,
    ),
    (layer, m, d_slot_row): (usize, usize, u64),
    batch_addrs: Option<(u64, u64)>,
    prefill_addrs: (u64, u64),
    (allow_fused, fuse_hc): (bool, bool),
) -> Result<bool, EngineError> {
    let step = make_packed_step(
        cfg,
        ws,
        quants,
        nvfp4_seq,
        (moe_top_p, moe_min_k),
        mlp_hc,
        pm,
        (layer, m, fuse_hc && m <= MAX_VERIFY_M),
    );
    let ok = dispatch_resident_packed_moe(
        (cat, w_arena, ws_arena),
        sink,
        &step,
        d_slot_row,
        batch_addrs,
        prefill_addrs,
        allow_fused,
    )?;
    if ok && step.hc_plan.is_none() {
        dispatch_inject_moe_residual(
            (cat, cfg.hidden_size as usize, ws),
            sink,
            mlp_hc,
            pm,
            (m, true, false, false),
        )?;
    }
    Ok(ok)
}

/// Dispatches `FusedOp::DhcInputMix` on `sink`.
pub(crate) fn dispatch_dhc_input_mix<S: ComputeSink + ?Sized>(
    ctx: &mut CompiledDispatchCtx<'_>,
    sink: &mut S,
    (layer, is_mlp, src, dst): (u16, bool, WsSlot, WsSlot),
) -> Result<(), EngineError> {
    let hc = ctx.dhc_hc[layer as usize][usize::from(is_mlp)];
    let (x_hc, out_dst, m) = (ws_slot(ctx.ws, src), ws_slot(ctx.ws, dst), ctx.batch.m());
    dispatch_hc_input_norm(
        (ctx.catalog, ctx.cfg, ctx.weight_arena, ctx.ws),
        sink,
        ctx.ws_arena,
        &hc.dhc,
        (hc.hc_pre, Some(hc.hc_res), hc.norm, x_hc, out_dst),
        m,
        true,
    )
}

/// Dispatches `FusedOp::DhcBlockInject` on `sink` (no-op if mixer fused into `d_xhc`).
pub(crate) fn dispatch_dhc_block_inject<S: ComputeSink + ?Sized>(
    ctx: &mut CompiledDispatchCtx<'_>,
    sink: &mut S,
    (layer, block_out): (u16, WsSlot),
) -> Result<(), EngineError> {
    let l = layer as usize;
    if dhc_mixer_fuses_hc(ctx.cfg, &ctx.layers[l], ctx.dhc_exec.allow_fuse_hc) {
        return Ok(());
    }
    let attn_hc = ctx.dhc_hc[l][0];
    dispatch_inject_hc_block(
        (ctx.catalog, ctx.cfg.hidden_size as usize, ctx.ws),
        sink,
        attn_hc.dhc.active,
        ws_slot(ctx.ws, block_out),
        attn_hc.hc_post,
        ctx.batch.m(),
    )
}

/// Dispatches `FusedOp::DhcFinalCollapse` (`final_dhc` or mean `[0.25; 4]` -> `final_norm` -> `dst`).
pub(crate) fn dispatch_dhc_final_collapse<S: ComputeSink + ?Sized>(
    ctx: &mut CompiledDispatchCtx<'_>,
    sink: &mut S,
    (src, dst): (WsSlot, WsSlot),
) -> Result<(), EngineError> {
    if matches!(ctx.lm_mode, super::super::CompiledLmMode::Skip) {
        return Ok(());
    }
    let (m, h) = (ctx.batch.m(), ctx.cfg.hidden_size as usize);
    let (x_hc, eff_m) = match ctx.lm_mode {
        super::super::CompiledLmMode::AllRows => (ws_slot(ctx.ws, src), m),
        super::super::CompiledLmMode::LastOnly { .. } => {
            (ws_slot(ctx.ws, src).offset_bytes((m - 1) * 8 * h), 1)
        }
        super::super::CompiledLmMode::Skip => return Ok(()),
    };
    let (final_norm, mean_hc, final_dhc) = (
        ctx.dhc_final.final_norm,
        ctx.dhc_final.mean_hc_weights,
        ctx.dhc_final.final_dhc,
    );
    dispatch_hc_input_norm(
        (ctx.catalog, ctx.cfg, ctx.weight_arena, ctx.ws),
        sink,
        ctx.ws_arena,
        &final_dhc,
        (mean_hc, None, final_norm, x_hc, ws_slot(ctx.ws, dst)),
        eff_m,
        false,
    )
}

/// Runs a live DHC-4 packed MoE step (`M=1`, `M=2..=8` batch/verify, or `M>1` prefill waves).
#[expect(clippy::too_many_arguments, reason = "flat live DHC MoE step operands")]
pub(crate) fn run_live_dhc_moe(
    ctx: &mut CompiledDispatchCtx<'_>,
    rt: &mut xedeek_l0::L0Runtime,
    moe: &mut MoeExecutor,
    tracker: Option<(&mut EngineStepTracker, u64)>,
    layer: usize,
) -> Result<(), EngineError> {
    let m = ctx.batch.m();
    let h = ctx.cfg.hidden_size as usize;
    let ws = *ctx.ws;
    let mlp_hc = ctx.dhc_hc[layer][1];
    let pm = *ctx.layers[layer].packed_moe(layer as u16)?;
    let quants = moe.quants();
    if matches!(ctx.moe_pass, MoePass::Prefill) && m > 1 && !ctx.dhc_exec.target_tile {
        let step = make_packed_step(
            ctx.cfg,
            &ws,
            quants,
            ctx.nvfp4_seq,
            (ctx.moe_top_p, ctx.moe_min_k),
            &mlp_hc,
            &pm,
            (layer, m, false),
        );
        let mut gpu = MoeGpuCtx {
            weight_arena: ctx.weight_arena,
            ws_arena: ctx.ws_arena,
            runtime: rt,
            catalog: ctx.catalog,
        };
        let (gw, yc) = moe.exec_packed_prefill_with_waves(&step, &pm.hot_experts, &mut gpu)?;
        return dispatch_inject_moe_residual(
            (gpu.catalog, h, &ws),
            gpu.runtime.compute()?,
            &mlp_hc,
            &pm,
            (m, gw, yc, false),
        );
    }
    let use_batch = ctx.dhc_exec.use_batch_moe;
    let allow_fused = !use_batch || !ctx.moe_pass.is_decode();
    let fuse_hc = moe.layer_hot_cap(layer) > 0
        && allow_fused
        && quants.1 == ExpertQuant::W4A16G128
        && ctx.cfg.residual.hc_count == 4;
    let step = make_packed_step(
        ctx.cfg,
        &ws,
        quants,
        ctx.nvfp4_seq,
        (ctx.moe_top_p, ctx.moe_min_k),
        &mlp_hc,
        &pm,
        (layer, m, fuse_hc),
    );
    let mut gpu = MoeGpuCtx {
        weight_arena: ctx.weight_arena,
        ws_arena: ctx.ws_arena,
        runtime: rt,
        catalog: ctx.catalog,
    };
    moe.exec_packed_step(
        &step,
        &pm.hot_experts,
        &mut gpu,
        use_batch,
        ctx.moe_pass,
        tracker,
        |g, hh, hc| {
            dispatch_inject_moe_residual(
                (g.catalog, h, &ws),
                g.runtime.compute()?,
                &mlp_hc,
                &pm,
                (m, hh, hc, fuse_hc),
            )
        },
    )
}

/// Returns whether prefill should use Layer-by-Layer (`LBL`) MoE coalescing for the remaining segment.
#[must_use]
pub(crate) const fn should_use_lbl_window(
    seg_rem: usize,
    chunk_cap: usize,
    max_lbl_w: usize,
    all_layers_resident: bool,
) -> bool {
    !all_layers_resident && seg_rem > PREFILL_CHUNK_M && max_lbl_w > chunk_cap
}

fn transfer_lbl_chunk(
    engine: &mut CompiledEngine,
    lbl_ws: &mut LblHostWorkspace,
    (co, cm, has_sh, mlp_dhc): (usize, usize, bool, bool),
    to_dev: bool,
) -> Result<(), EngineError> {
    let (h, ws, a, l) = (
        engine.cfg.hidden_size as usize,
        engine.ws,
        &mut engine.ws_arena,
        engine.runtime.compute()?,
    );
    let mut xfer = |dev: DevSlice, host: &mut PinnedHostBuffer, st| -> Result<(), EngineError> {
        if to_dev {
            dev.copy_h2d(a, l, host, co * st, cm * st, None, &[])?;
        } else {
            dev.copy_d2h(a, l, host, co * st, cm * st, None, &[])?;
        }
        Ok(())
    };
    xfer(ws.d_xhc, &mut lbl_ws.x_hc, 8 * h)?;
    if mlp_dhc {
        xfer(ws.d_hc_post, &mut lbl_ws.mlp_post, 16)?;
    }
    if has_sh {
        xfer(ws.d_shared_out, &mut lbl_ws.shared_out, 2 * h)?;
        xfer(ws.d_shared_hc_post, &mut lbl_ws.shared_hc_post, 16)?;
    }
    Ok(())
}

/// Runs a DHC-4 macro-window (`win_m <= 4096`) in Layer-by-Layer (`for l in 0..n_layers`) order.
pub(crate) fn run_lbl_window(
    engine: &mut CompiledEngine,
    toks: &[i32],
    pos_start: usize,
    compute_logits: bool,
    want_logits: bool,
    on_hc: &mut impl FnMut(&mut CompiledEngine, usize, &[i32]) -> Result<(), EngineError>,
) -> Result<(i32, Option<Vec<f32>>), EngineError> {
    super::qsa::ensure_tiered_kv_backing_slot(engine, 0, pos_start, toks.len())?;
    let cap = engine.prefill_plan.chunk_size();
    let want = toks
        .len()
        .div_ceil(cap)
        .saturating_mul(cap)
        .clamp(cap, LBL_WINDOW_TOKENS);
    let mut lbl_ws = if let Some(mut ws) = engine.lbl_ws.take().filter(|w| w.cap_w >= want) {
        ws.chunk_has_hot.resize(want.div_ceil(cap), false);
        ws
    } else {
        engine.runtime.compute()?.synchronize()?;
        LblHostWorkspace::alloc(
            &engine.runtime,
            want,
            cap,
            engine.cfg.hidden_size as usize,
            (engine.cfg.moe.num_experts_per_tok as usize).max(1),
        )?
    };
    let win = (toks.len(), cap, pos_start, toks.len().div_ceil(cap));
    let res = (|| -> Result<(i32, Option<Vec<f32>>), EngineError> {
        let (h, nl, ple_l) = (
            engine.cfg.hidden_size as usize,
            engine.layers.len(),
            engine.cfg.residual.ple_layer as usize,
        );
        let win_hist = engine.slot_tok_hist[0];
        fill_replicated_embeddings(
            &engine.embed_tokens_f16,
            &engine.cfg,
            engine.slot_multimodal[0].as_ref(),
            toks,
            pos_start,
            lbl_ws.x_hc.as_bytes_mut(),
            Some(&mut lbl_ws.clamped_toks),
        )?;
        if let Some(rp) = engine.ple.as_deref_mut() {
            rp.cache.begin_direct_prefetch_tokens(
                &rp.backing,
                &rp.meta,
                win_hist,
                &lbl_ws.clamped_toks[..toks.len().min(64)],
                pos_start,
            )?;
        }
        if nl > 0 {
            if ple_l == 0 {
                engine.slot_tok_hist[0] = win_hist;
            }
            for c in 0..win.3 {
                lbl_phase_a(engine, &mut lbl_ws, win, 0, c, true)?;
            }
        }
        for l in 0..nl {
            lbl_commit_layer(engine, &mut lbl_ws, win, (l, nl, ple_l, win_hist), toks, on_hc)?;
        }
        engine.slot_tok_hist[0] = win_hist;
        engine.advance_slot_tok_hist(0, &lbl_ws.clamped_toks[..win.0]);
        if !compute_logits {
            engine.runtime.compute()?.synchronize()?;
            return Ok((0, None));
        }
        let last_cm = (win.0 - (win.3 - 1) * cap).min(cap);
        engine.dhc_last_token_lm_head(
            engine.ws.d_xhc.offset_bytes((last_cm - 1) * 8 * h),
            want_logits,
        )
    })();
    engine.lbl_ws = Some(lbl_ws);
    res
}

fn lbl_commit_layer(
    engine: &mut CompiledEngine,
    lbl_ws: &mut LblHostWorkspace,
    win @ (win_m, cap, pos_start, chunks): (usize, usize, usize, usize),
    (l, nl, ple_l, win_hist): (usize, usize, usize, [i32; 2]),
    toks: &[i32],
    on_hc: &mut impl FnMut(&mut CompiledEngine, usize, &[i32]) -> Result<(), EngineError>,
) -> Result<(), EngineError> {
    let (h, is_last, ws) = (engine.cfg.hidden_size as usize, l + 1 == nl, engine.ws);
    let mlp_hc = engine.dhc_hc[l][1];
    let pm = *engine.layers[l].packed_moe(l as u16)?;
    let (gpu_wrote, has_cpu) = {
        let moe = engine
            .moe
            .exec
            .as_mut()
            .ok_or_else(|| EngineError::Runtime("missing MoeExecutor for LBL".into()))?;
        let step = make_packed_step(
            &engine.cfg,
            &ws,
            moe.quants(),
            engine.nvfp4_seq.as_ref(),
            (engine.moe.top_p, engine.moe.min_k),
            &mlp_hc,
            &pm,
            (l, cap, false),
        );
        let mut gpu = MoeGpuCtx {
            weight_arena: &mut engine.weight_arena,
            ws_arena: &mut engine.ws_arena,
            runtime: &mut engine.runtime,
            catalog: &engine.catalog,
        };
        moe.run_lbl_phase_b(
            step.cfg,
            l,
            &pm.hot_experts,
            &step.io,
            &mut gpu,
            lbl_ws,
            (win_m, cap, chunks),
        )?
    };
    let (has_sh, mlp_dhc) = (pm.shared_expert().is_some(), mlp_hc.dhc.active);
    for c in 0..chunks {
        let (co, cm) = (c * cap, (win_m - c * cap).min(cap));
        let gw = gpu_wrote || lbl_ws.chunk_has_hot[c];
        transfer_lbl_chunk(engine, lbl_ws, (co, cm, has_sh, mlp_dhc), true)?;
        let (a, cl) = (&mut engine.ws_arena, engine.runtime.compute()?);
        if gw {
            ws.d_moe_out
                .copy_h2d(a, cl, &lbl_ws.hot_out, co * 2 * h, cm * 2 * h, None, &[])?;
        }
        if has_cpu {
            let dst = if gw { ws.d_y_cpu } else { ws.d_moe_out };
            dst.copy_h2d(a, cl, &lbl_ws.y_cpu, co * 2 * h, cm * 2 * h, None, &[])?;
        }
        dispatch_inject_moe_residual(
            (&engine.catalog, h, &ws),
            cl,
            &mlp_hc,
            &pm,
            (cm, gw || has_cpu, has_cpu && gw, false),
        )?;
        if is_last {
            on_hc(engine, pos_start + co, &toks[co..co + cm])?;
        } else {
            if c == 0 && l + 1 == ple_l {
                engine.slot_tok_hist[0] = win_hist;
            }
            lbl_phase_a(engine, lbl_ws, win, l + 1, c, false)?;
        }
    }
    Ok(())
}

fn lbl_phase_a(
    engine: &mut CompiledEngine,
    lbl_ws: &mut LblHostWorkspace,
    (win_m, cap, pos_start, chunks): (usize, usize, usize, usize),
    layer: usize,
    c: usize,
    upload_xhc: bool,
) -> Result<(), EngineError> {
    let (h, co, ws) = (engine.cfg.hidden_size as usize, c * cap, engine.ws);
    let cm = (win_m - co).min(cap);
    if upload_xhc {
        let (a, cl) = (&mut engine.ws_arena, engine.runtime.compute()?);
        ws.d_xhc
            .copy_h2d(a, cl, &lbl_ws.x_hc, co * 8 * h, cm * 8 * h, None, &[])?;
    }
    engine.run_dhc_layer_pre_moe(layer, &lbl_ws.clamped_toks[co..co + cm], pos_start + co)?;
    if layer == engine.cfg.residual.ple_layer as usize {
        engine.advance_slot_tok_hist(0, &lbl_ws.clamped_toks[co..co + cm]);
    }
    let mlp_hc = engine.dhc_hc[layer][1];
    let pm = *engine.layers[layer].packed_moe(layer as u16)?;
    let (has_sh, dhc) = (pm.shared_expert().is_some(), mlp_hc.dhc.active);
    {
        let moe = engine
            .moe
            .exec
            .as_mut()
            .ok_or_else(|| EngineError::Runtime("missing MoeExecutor for LBL".into()))?;
        let step = make_packed_step(
            &engine.cfg,
            &ws,
            moe.quants(),
            engine.nvfp4_seq.as_ref(),
            (engine.moe.top_p, engine.moe.min_k),
            &mlp_hc,
            &pm,
            (layer, cm, false),
        );
        let mut gpu = MoeGpuCtx {
            weight_arena: &mut engine.weight_arena,
            ws_arena: &mut engine.ws_arena,
            runtime: &mut engine.runtime,
            catalog: &engine.catalog,
        };
        moe.lbl_phase_a_route_and_d2h(&step, &mut gpu, lbl_ws, (co, c + 1 == chunks))?;
    }
    transfer_lbl_chunk(engine, lbl_ws, (co, cm, has_sh, dhc), false)
}
