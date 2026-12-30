//! Stateless Dynamic Hyper-Connections (`DHC-4`), 4-stream multimodal embedding replication,
//! fused HC residual injection, packed mixed W3/W4 MoE dispatch, and LBL prefill windowing.

use serde::{Deserialize, Serialize};
use xedeek_core::ModelConfig;
use xedeek_gpu::{ComputeSink, DeviceArena, KernelCatalog, MiscKernels};

use crate::causal_target::{DenseNvfp4SeqBuf, DevSlice, ExpertQuant, MAX_VERIFY_M};
use crate::linear_dispatch::{LinearWeight, WeightQuant};
use crate::moe::{
    dispatch_resident_packed_moe, HcDownInjectPlan, MoeExecutor, MoeGpuCtx, MoePass,
    PackedLayerStep, SharedExpertWeights,
};
use crate::multimodal::ActiveMultimodalState;
use crate::telemetry::op_profiler::{OP_TAG_DHC, OP_TAG_HC_INJECT};
use crate::telemetry::step_metrics::EngineStepTracker;
use crate::EngineError;

use super::super::{
    compiled_packed_moe_io, ws_slot, CompiledDispatchCtx, CompiledLayerWeights, CompiledWsSlices,
    WsSlot,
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

impl DynamicHcDeviceWeights {
    #[inline]
    pub(crate) const fn supports_fused_2k(&self, h: i32, m: i32) -> bool {
        matches!(self.quant, WeightQuant::W4A16G128 | WeightQuant::Q8G128)
            && m > 0
            && m <= 8
            && h > 0
            && h % 32 == 0
            && self.lowrank > 0
            && self.lowrank % 16 == 0
            && self.up_k_pad >= self.lowrank
            && self.up_k_pad % 128 == 0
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
    (cat, cfg, w_arena, ws): (
        &KernelCatalog,
        &ModelConfig,
        &DeviceArena,
        &CompiledWsSlices,
    ),
    sink: &mut S,
    ws_arena: &mut DeviceArena,
    dhc: &DynamicHcDeviceWeights,
    (x_hc, out_mixed, out_post): (DevSlice, DevSlice, Option<u64>),
    m: i32,
) -> Result<(), EngineError> {
    let (h, eps, misc) = (
        cfg.hidden_size as i32,
        cfg.rms_norm_eps,
        MiscKernels::new(cat),
    );
    let (normed, mid, mid_pad, gate) = (ws.d_hc_normed, ws.d_hc_mid, ws.d_hc_mid_pad, ws.d_hc_gate);
    sink.set_profile_tag(OP_TAG_DHC);
    if dhc.supports_fused_2k(h, m) {
        let format = if dhc.quant == WeightQuant::Q8G128 {
            xedeek_gpu::DhcWeightFormat::Q8_0
        } else {
            xedeek_gpu::DhcWeightFormat::W4A16
        };
        let a = super::super::args!(xedeek_gpu::DhcFused2kArgs; format: format, x_hc: x_hc.addr(),
            hc_norm_w: dhc.hc_norm.addr(), inject_w_f16: dhc.inject_w.opt_addr(),
            down_w: dhc.down.w.addr(), down_s: dhc.down.s.addr(), up_w: dhc.up.w.addr(), up_s: dhc.up.s.addr(),
            hc_normed_scratch: normed.addr(), hc_mid_pad_scratch: mid_pad.addr(), out_mixed: out_mixed.addr(),
            out_post: out_post, hidden: h, lowrank: dhc.lowrank, up_k_pad: dhc.up_k_pad, eps: eps, m: m,
            prev_block_out: None, prev_h_post: None, x_hc_injected_out: None);
        return Ok(misc.dhc4_fused_2k(sink, &a, None, &[])?);
    }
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
    sink.append_barrier()?;
    dhc.down
        .linear_f16(cat, sink, w_arena, ws_arena, (normed, mid), m)?;
    sink.append_barrier()?;
    misc.dhc_silu_pad(
        sink,
        mid.addr(),
        mid_pad.addr(),
        dhc.lowrank,
        dhc.up_k_pad,
        m,
    )?;
    sink.append_barrier()?;
    dhc.up
        .linear_f16(cat, sink, w_arena, ws_arena, (mid_pad, gate), m)?;
    sink.append_barrier()?;
    Ok(misc.dhc_gated_mix(sink, gate.addr(), normed.addr(), out_mixed.addr(), h, m)?)
}

/// Dispatches HC/DHC 4-stream collapse (`x_hc -> dst`) with optional static RMSNorm on `sink`.
pub(crate) fn dispatch_hc_input_norm<S: ComputeSink + ?Sized>(
    ctx: (
        &KernelCatalog,
        &ModelConfig,
        &DeviceArena,
        &CompiledWsSlices,
    ),
    sink: &mut S,
    ws_arena: &mut DeviceArena,
    dhc: &DynamicHcDeviceWeights,
    (hc_pre, hc_res, norm_w, x_hc, dst): (DevSlice, Option<DevSlice>, DevSlice, DevSlice, DevSlice),
    m: usize,
    write_post: bool,
) -> Result<(), EngineError> {
    let (cat, cfg, w_arena, ws) = ctx;
    if dhc.active {
        return dispatch_dynamic_hc_input(
            ctx,
            sink,
            ws_arena,
            dhc,
            (x_hc, dst, write_post.then_some(ws.d_hc_post.addr())),
            m as i32,
        );
    }
    let (h, res) = (cfg.hidden_size as i32, hc_res.map(DevSlice::addr));
    for ti in 0..m {
        let (xhc_t, xin_t) = (
            x_hc.offset_bytes(ti * 8 * h as usize).addr(),
            ws.d_x_in.offset_bytes(ti * 2 * h as usize).addr(),
        );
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
    sink.append_barrier()?;
    crate::causal_target::rmsnorm_f16_typed(
        cat,
        sink,
        ws_arena,
        w_arena,
        ws.d_x_in,
        norm_w,
        dst,
        m as i32,
        h,
        cfg.rms_norm_eps,
    )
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
    w: &LinearWeight,
    m: i32,
    (fuse_hc, hc_post, hc_post_stride): (bool, u64, i32),
) -> Result<(), EngineError> {
    if fuse_hc {
        let a = super::super::args!(xedeek_gpu::W4a16HcInjectArgs; x: x.addr(), qweight: w.w.addr(),
            scales: w.s.addr(), x_hc: ws.d_xhc.addr(), hc_post: hc_post, hc_post_stride: hc_post_stride,
            m: m, n: w.out_features, k: w.in_features);
        Ok(xedeek_gpu::W4a16Kernels::new(cat).w4a16_linear_hc_inject(sink, &a, None, &[])?)
    } else {
        Ok(w.linear_f16(cat, sink, w_arena, ws_arena, (x, ws.d_mlp_out), m)?)
    }
}

/// Returns whether a DHC-4 layer's token mixer output projection fuses directly into `ws.d_xhc`.
#[inline]
pub(crate) fn dhc_mixer_fuses_hc(
    cfg: &ModelConfig,
    lw: &CompiledLayerWeights,
    allow: bool,
) -> bool {
    allow && cfg.residual.hc_count == 4 && lw.dhc_out_quant() == Some(WeightQuant::W4A16G128)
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
    (
        mp,
        sh.map(|_| {
            if has_gate {
                ws.d_shared_hc_post.addr()
            } else {
                mp
            }
        }),
        has_gate,
    )
}

/// Builds a [`PackedLayerStep`] for a DHC-4 packed MoE layer (also shared by Qwen4 MTP).
#[inline]
pub(crate) fn make_packed_step<'a>(
    cfg: &'a ModelConfig,
    ws: &CompiledWsSlices,
    (quants, nvfp4_seq): ((ExpertQuant, ExpertQuant), Option<&'a DenseNvfp4SeqBuf>),
    (moe_top_p, moe_min_k): (f32, i32),
    (mlp_hc, pm): (&HcLayerWeights, &'a PackedMoeLayerWeights),
    (layer, m, fuse_hc): (usize, usize, bool),
) -> PackedLayerStep<'a> {
    let (mp, sp, has_gate) = mlp_post_addrs(mlp_hc, pm, ws);
    super::super::args!(PackedLayerStep; cfg: cfg, layer: layer, m: m, quants: quants,
        hot_addrs: pm.hot_experts.addrs(), shared: pm.shared_expert(), router_w: pm.router_w.addr(),
        router_bias: pm.router_bias.opt_addr(), router_logits: ws.d_router_logits.addr(),
        nvfp4_seq: nvfp4_seq, io: compiled_packed_moe_io(ws), hc_post: Some((mp, mlp_hc.dhc.active)),
        hc_plan: fuse_hc.then_some(super::super::args!(HcDownInjectPlan; x_hc: ws.d_xhc.addr(),
            mlp_post: mp, sh_post: sp.unwrap_or(0), mlp_post_stride: mlp_hc.post_stride(),
            sh_post_stride: if mlp_hc.dhc.active || has_gate { 4 } else { 0 })),
        moe_top_p: moe_top_p, moe_min_k: moe_min_k)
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
        (quants, nvfp4_seq),
        (moe_top_p, moe_min_k),
        (mlp_hc, pm),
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
        sink.append_barrier()?;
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
        let xhc = ws.d_xhc.offset_bytes(ti * 8 * hidden).addr();
        let (post, bn) = if dhc_active {
            (ws.d_hc_post.addr(), m as i32)
        } else {
            (hc_post_static.addr(), 1)
        };
        misc.hc_block_inject(
            sink,
            xhc,
            block_out.offset_bytes(ti * 2 * hidden).addr(),
            post,
            xhc,
            hidden as i32,
            bn,
            None,
        )?;
    }
    Ok(())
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
    let hc = ctx.dhc_hc[l][0];
    dispatch_inject_hc_block(
        (ctx.catalog, ctx.cfg.hidden_size as usize, ctx.ws),
        sink,
        hc.dhc.active,
        ws_slot(ctx.ws, block_out),
        hc.hc_post,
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
pub(crate) fn run_live_dhc_moe(
    ctx: &mut CompiledDispatchCtx<'_>,
    rt: &mut xedeek_gpu::L0Runtime,
    moe: &mut MoeExecutor,
    tracker: Option<(&mut EngineStepTracker, u64)>,
    layer: usize,
) -> Result<(), EngineError> {
    let (m, h, ws, mlp_hc, quants) = (
        ctx.batch.m(),
        ctx.cfg.hidden_size as usize,
        *ctx.ws,
        ctx.dhc_hc[layer][1],
        moe.layer_quants(layer),
    );
    let pm = *ctx.layers[layer].packed_moe(layer as u16)?;
    let is_wide_prefill =
        matches!(ctx.moe_pass, MoePass::Prefill) && m > 1 && !ctx.dhc_exec.target_tile;
    let use_batch = ctx.dhc_exec.use_batch_moe;
    let fuse_hc = !is_wide_prefill
        && moe.layer_hot_cap(layer) > 0
        && (!use_batch || !ctx.moe_pass.is_decode())
        && quants.1 == ExpertQuant::W4A16G128
        && ctx.cfg.residual.hc_count == 4;
    let step = make_packed_step(
        ctx.cfg,
        &ws,
        (quants, ctx.nvfp4_seq),
        (ctx.moe_top_p, ctx.moe_min_k),
        (&mlp_hc, &pm),
        (layer, m, fuse_hc),
    );
    let mut gpu = super::super::args!(MoeGpuCtx; weight_arena: ctx.weight_arena, ws_arena: ctx.ws_arena, runtime: rt, catalog: ctx.catalog);
    if is_wide_prefill {
        let (gw, yc) = moe.exec_packed_prefill_with_waves(&step, &pm.hot_experts, &mut gpu)?;
        return dispatch_inject_moe_residual(
            (gpu.catalog, h, &ws),
            gpu.runtime.compute()?,
            &mlp_hc,
            &pm,
            (m, gw, yc, false),
        );
    }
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
