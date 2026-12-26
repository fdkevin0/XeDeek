//! Thin `FlashNext` HC-4 residual injection and [`LoadedModel`] adapter over unified [`crate::moe`].

use xedeek_l0::{ComputeSink, KernelCatalog, MiscKernels};

use crate::causal_target::{DenseNvfp4SeqBuf, ExpertQuant, MAX_VERIFY_M};
use crate::flash_next::decode::FlashDispatchCtx;
use crate::flash_next::model_types::{LayerDeviceWeights, LoadedModel, WorkspaceSlices};
use crate::moe::{
    dispatch_resident_packed_moe, HcDownInjectPlan, MoeGpuCtx, MoePass, PackedLayerStep,
    PackedMoeIo,
};
use crate::telemetry::op_profiler::OP_TAG_HC_INJECT;
use crate::EngineError;

#[inline]
pub(crate) const fn packed_moe_io(ws: &WorkspaceSlices) -> PackedMoeIo {
    let b = ws.base;
    PackedMoeIo {
        norm: b.norm,
        moe_mid: b.moe_mid,
        moe_pair_out: b.moe_pair_out,
        moe_out: b.moe_out,
        y_cpu: b.y_cpu,
        routed_pack: b.routed_pack,
        hot_pack: b.hot_pack,
        shared_mid: b.shared_mid,
        shared_out: b.shared_out,
        shared_hc_post: b.shared_hc_post,
        pcie_dsts: [
            b.pcie_gu_qw,
            b.pcie_gu_sc,
            b.pcie_gu_gs,
            b.pcie_dn_qw,
            b.pcie_dn_gs,
            b.pcie_dn_sc,
        ],
        x_hc: b.x_hc,
    }
}

#[inline]
fn mlp_post_addrs(dl: &LayerDeviceWeights, ws: &WorkspaceSlices) -> (u64, Option<u64>, bool) {
    let sh = dl.shared_expert();
    let has_gate = sh.is_some_and(|s| s.gate_w.addr() != 0);
    let mp = dl.mlp_hc.post_addr(ws.hc_post);
    let sp = sh.map(|_| {
        if has_gate {
            ws.shared_hc_post.addr()
        } else {
            mp
        }
    });
    (mp, sp, has_gate)
}

/// Builds a [`PackedLayerStep`] for `dl`.
#[inline]
pub(crate) fn make_packed_step<'a>(
    cfg: &'a xedeek_core::ModelConfig,
    ws: &WorkspaceSlices,
    quants: (ExpertQuant, ExpertQuant),
    nvfp4_seq: Option<&'a DenseNvfp4SeqBuf>,
    (moe_top_p, moe_min_k): (f32, i32),
    dl: &'a LayerDeviceWeights,
    (layer, m, fuse_hc): (usize, usize, bool),
) -> PackedLayerStep<'a> {
    let (mp, sp, has_gate) = mlp_post_addrs(dl, ws);
    PackedLayerStep {
        cfg,
        layer,
        m,
        quants,
        hot_addrs: dl.hot_experts.addrs(),
        shared: dl.shared_expert(),
        router_w: dl.router_w.addr(),
        router_bias: dl.router_bias.opt_addr(),
        router_logits: ws.router_logits.addr(),
        nvfp4_seq,
        io: packed_moe_io(ws),
        hc_post: Some((mp, dl.mlp_hc.dhc.active)),
        hc_plan: fuse_hc.then_some(HcDownInjectPlan {
            x_hc: ws.x_hc.addr(),
            mlp_post: mp,
            sh_post: sp.unwrap_or(0),
            mlp_post_stride: dl.mlp_hc.post_stride(),
            sh_post_stride: if dl.mlp_hc.dhc.active || has_gate {
                4
            } else {
                0
            },
        }),
        moe_top_p,
        moe_min_k,
    }
}

/// Injects MoE + optional shared-expert + optional CPU cold residual into `ws.x_hc` on `sink`.
/// When `cold_only` is true, only `ws.y_cpu` is injected (hot + shared already fused).
pub(crate) fn dispatch_inject_moe_residual<S: ComputeSink + ?Sized>(
    (cat, h, ws): (&KernelCatalog, usize, &WorkspaceSlices),
    sink: &mut S,
    dl: &LayerDeviceWeights,
    (m, gpu_wrote, has_cold, cold_only): (usize, bool, bool, bool),
) -> Result<(), EngineError> {
    if cold_only && !has_cold {
        return Ok(());
    }
    let (dhc, misc) = (dl.mlp_hc.dhc.active, MiscKernels::new(cat));
    let (mp, sp, has_gate) = mlp_post_addrs(dl, ws);
    sink.set_profile_tag(OP_TAG_HC_INJECT);
    let (y_add, moe_on, bn) = (
        (gpu_wrote && has_cold).then_some(ws.y_cpu.addr()),
        gpu_wrote || has_cold,
        if dhc { m as i32 } else { 1 },
    );
    for ti in 0..if dhc { 1 } else { m } {
        let (xhc, off) = (ws.x_hc.offset_bytes(ti * 8 * h).addr(), ti * 2 * h);
        if cold_only {
            let out = ws.y_cpu.offset_bytes(off).addr();
            misc.hc_block_inject(sink, xhc, out, mp, xhc, h as i32, bn, None)?;
            continue;
        }
        let moe = ws.moe_out.offset_bytes(off).addr();
        let sh = sp.map(|_| ws.shared_out.offset_bytes(off).addr());
        let shp = sp.map(|p| {
            if !dhc && has_gate {
                ws.shared_hc_post.offset_bytes(ti * 16).addr()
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

/// Runs `f` with a [`PackedLayerStep`], layer weights, [`MoeGpuCtx`], and step tracker from `model`.
#[inline]
pub(crate) fn with_model_moe<R>(
    model: &mut LoadedModel,
    step: (usize, usize, bool),
    f: impl FnOnce(
        &mut crate::moe::MoeExecutor,
        &PackedLayerStep<'_>,
        &LayerDeviceWeights,
        &mut MoeGpuCtx<'_>,
        &mut crate::telemetry::step_metrics::EngineStepTracker,
    ) -> Result<R, EngineError>,
) -> Result<R, EngineError> {
    let layers = std::sync::Arc::clone(&model.layers);
    let dl = &layers[step.0];
    let ps = make_packed_step(
        &model.config,
        &model.ws,
        model.moe.quants(),
        model.nvfp4_seq.as_ref(),
        (model.moe_top_p, model.moe_min_k),
        dl,
        step,
    );
    let mut gpu = MoeGpuCtx {
        weight_arena: &mut model.weight_arena,
        ws_arena: &mut model.workspace_arena,
        runtime: &mut model.runtime,
        catalog: &model.catalog,
    };
    f(&mut model.moe, &ps, dl, &mut gpu, &mut model.step_tracker)
}

/// Dispatches a complete full-resident MoE layer (`M=1`, `M=2..=8`, or `M>8` prefill) on `sink`.
pub(crate) fn dispatch_resident_flash_moe<S: ComputeSink + ?Sized>(
    ctx: &mut FlashDispatchCtx<'_>,
    sink: &mut S,
    dl: &LayerDeviceWeights,
    (layer, m): (usize, usize),
    batch_addrs: Option<(u64, u64)>,
    prefill_addrs: (u64, u64),
    (allow_fused, fuse_hc): (bool, bool),
) -> Result<bool, EngineError> {
    let d_slot_row = ctx.d_slot_table + ((layer * (ctx.cfg.moe.num_experts as usize) * 2) as u64);
    let step = make_packed_step(
        ctx.cfg,
        &ctx.ws,
        (ctx.gu_quant, ctx.dn_quant),
        ctx.nvfp4_seq,
        (ctx.moe_top_p, ctx.moe_min_k),
        dl,
        (layer, m, fuse_hc && m <= MAX_VERIFY_M),
    );
    let g = (ctx.catalog, ctx.weight_arena, &mut *ctx.ws_arena);
    let ok = dispatch_resident_packed_moe(
        g,
        sink,
        &step,
        d_slot_row,
        batch_addrs,
        prefill_addrs,
        allow_fused,
    )?;
    if ok && step.hc_plan.is_none() {
        let env = (ctx.catalog, ctx.cfg.hidden_size as usize, &ctx.ws);
        dispatch_inject_moe_residual(env, sink, dl, (m, true, false, false))?;
    }
    Ok(ok)
}

/// Runs a complete live `M=1` (`use_batch = false`) or `M=2..=8` (`use_batch = true`) Flash-Next MoE step.
pub(crate) fn run_flash_moe_step(
    model: &mut LoadedModel,
    layer: usize,
    m: usize,
    use_batch: bool,
    pass: MoePass,
) -> Result<(), EngineError> {
    let allow_fused = !use_batch || !pass.is_decode();
    let fuse_hc = model.moe.layer_hot_cap(layer) > 0
        && allow_fused
        && model.moe.quants().1 == ExpertQuant::W4A16G128
        && model.config.residual.hc_count == 4;
    let (h, ws, exp_b) = (
        model.config.hidden_size as usize,
        model.ws,
        model.step_bytes.expert_bytes,
    );
    with_model_moe(model, (layer, m, fuse_hc), |moe, step, dl, gpu, tr| {
        moe.exec_packed_step(
            step,
            &dl.hot_experts,
            gpu,
            use_batch,
            pass,
            Some((tr, exp_b)),
            |g, hh, hc| {
                let env = (g.catalog, h, &ws);
                dispatch_inject_moe_residual(env, g.runtime.compute()?, dl, (m, hh, hc, fuse_hc))
            },
        )
    })
}
