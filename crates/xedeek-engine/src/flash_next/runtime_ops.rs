//! Shared device execution primitives used by `M=1` decode, batched decode, and chunked prefill.

use xedeek_core::ModelConfig;
use xedeek_l0::{ComputeSink, DeviceArena, KernelCatalog, MiscKernels};

use crate::flash_next::model_config_types::DhcFusedLaunchArgs;
use crate::flash_next::model_types::{
    BatchDecodeScratch, DevSlice, DynamicHcDeviceWeights, LoadedModel, RuntimeStaging,
    WorkspaceSlices,
};
use crate::kv::tiered::host_sparse::{
    migrate_vram_kv_to_host, plan_kv_backing_action, sync_pool_page_table, KvBackingAction,
};
use crate::lm_head::{BatchLmOut, LmHeadWsSlices, TargetLmCtx};
use crate::multimodal::ActiveMultimodalState;
use crate::ple::runtime::{PleExecEnv, PleStage, PleTarget, PleWsSlices, MAX_PLE_BATCH_SLOTS};
use crate::telemetry::op_profiler::OP_TAG_DHC;
use crate::telemetry::step_metrics::StepEvent;
use crate::EngineError;

/// Uploads any newly allocated physical page IDs for `slot` into its device page table.
pub(crate) fn sync_kv_page_table_slot(
    model: &mut LoadedModel,
    slot: usize,
) -> Result<(), EngineError> {
    let Some(pool) = model.kv_pool.as_mut() else {
        return Ok(());
    };
    let stage = pool
        .h_pt_stage
        .get_mut(slot)
        .ok_or(EngineError::InvalidKvPlan(
            "KV page table slot out of range",
        ))?;
    let list = model.runtime.compute()?;
    let dst = &mut model.slots[slot].d_kv_page_table;
    sync_pool_page_table(&mut pool.pool, slot, stage, dst, list)
}

fn ensure_vram_kv_tokens(
    model: &mut LoadedModel,
    slot: usize,
    end_pos: usize,
) -> Result<(), EngineError> {
    if let Some(pool) = model.kv_pool.as_mut() {
        pool.pool.ensure_tokens(slot, end_pos)?;
        if slot == 0 {
            let _ = model.kv_alloc.ensure_tokens(end_pos);
        }
        sync_kv_page_table_slot(model, slot)?;
    } else {
        model.kv_alloc.ensure_tokens(end_pos)?;
    }
    Ok(())
}

/// Ensures KV backing storage covers `[pos_start..pos_start + m)` for `slot`.
pub(crate) fn ensure_kv_backing_for_range_slot(
    model: &mut LoadedModel,
    slot: usize,
    pos_start: usize,
    m: usize,
) -> Result<(), EngineError> {
    let hsk = model.slots[slot].host_sparse_kv.as_ref();
    let act = plan_kv_backing_action(
        model.max_ctx,
        model.qsa_vram_cap_tokens,
        hsk.is_some(),
        hsk.is_some_and(|h| h.migrated),
        model.kv_allocated_tokens_slot(slot),
        pos_start,
        m,
    )?;
    match act {
        KvBackingAction::EnsureVram { end_pos } => ensure_vram_kv_tokens(model, slot, end_pos),
        KvBackingAction::MigrateVramToHost { copy_tokens } => {
            let (n_tok, needed) = (copy_tokens.min(model.qsa_vram_cap_tokens), pos_start + m);
            model.runtime.synchronize_active()?;
            model.ensure_slot_host_kv_capacity(slot, needed.max(n_tok))?;
            if n_tok > 0 {
                ensure_vram_kv_tokens(model, slot, n_tok)?;
            }
            let strides = crate::kv::paged::kv_page_byte_strides(
                model.kv_quant,
                model.config.num_key_value_heads as usize,
                model.config.head_dim as usize,
            );
            let pt = model
                .kv_pool
                .as_ref()
                .map_or_else(|| model.kv_alloc.page_table(), |p| p.pool.page_table(slot));
            let hsk = model.slots[slot]
                .host_sparse_kv
                .as_mut()
                .ok_or_else(|| EngineError::Runtime("missing host_sparse_kv".into()))?;
            migrate_vram_kv_to_host(
                hsk,
                &model.kv_layers,
                (pt, model.kv_pool.is_none()),
                strides,
                &mut model.runtime,
                (n_tok, needed),
            )
        }
        KvBackingAction::UseHost => {
            let needed = pos_start + m;
            let h = model.slots[slot].host_sparse_kv.as_ref();
            let need_alloc = h.is_some_and(|h| {
                h.host_k_pages.is_empty() || (!h.is_nvme_streaming() && needed > h.host_cap_tokens)
            });
            let need_sync = h
                .and_then(|h| h.cold_pool.as_ref())
                .is_some_and(|p| p.needs_sync_before_write(pos_start, m));
            if need_alloc || need_sync {
                model.runtime.synchronize_active()?;
                if need_alloc {
                    model.ensure_slot_host_kv_capacity(slot, needed)?;
                }
            }
            if let Some(hsk) = model.slots[slot]
                .host_sparse_kv
                .as_mut()
                .filter(|h| h.is_nvme_streaming())
            {
                hsk.prepare_cold_write_range(pos_start, m)?;
            }
            Ok(())
        }
    }
}

fn reset_slot_host_state(slot: &mut crate::flash_next::model_types::SlotState, max_ctx: usize) {
    slot.tok_hist = [0, 0];
    if let Some(hsk) = slot.host_sparse_kv.as_mut() {
        hsk.reset(max_ctx, false);
    }
}

/// Clears persistent sequence state ONLY for `slot`, returning its KV pages to the shared pool.
pub fn reset_slot_state(model: &mut LoadedModel, slot: usize) -> Result<(), EngineError> {
    if model.max_batch_size <= 1 && slot == 0 {
        return reset_states(model);
    }
    if slot == 0 {
        model.gdn_rec_swapped = false;
    }
    let s = &model.slots[slot];
    let list = model.runtime.compute()?;
    for &sl in [s.gdn_conv_all, s.gdn_rec_all, s.ple_conv_hist]
        .iter()
        .chain(&s.qsa_k_idx)
    {
        if !sl.is_null() && sl.alloc_bytes() > 0 {
            sl.fill_zero(&mut model.state_arena, list, sl.alloc_bytes())?;
        }
    }
    model.runtime.synchronize_active()?;
    if let Some(pool) = model.kv_pool.as_mut() {
        pool.pool.reset_slot(slot);
    }
    if slot == 0 {
        model.kv_alloc.reset();
    }
    reset_slot_host_state(&mut model.slots[slot], model.max_ctx);
    Ok(())
}

/// Clears all persistent sequence state across all slots.
pub fn reset_states(model: &mut LoadedModel) -> Result<(), EngineError> {
    model.active_multimodal = None;
    model.gdn_rec_swapped = false;
    let list = model.runtime.compute()?;
    model
        .state_arena
        .for_each_slab_mut(|s| list.fill_zero_at(s, 0, s.len(), None, &[]))?;
    model.runtime.synchronize_active()?;
    model.kv_alloc.reset();
    if let Some(pool) = model.kv_pool.as_mut() {
        for s in 0..model.max_batch_size {
            pool.pool.reset_slot(s);
        }
    }
    model.residency.reset_prefill_window(0);
    let max_ctx = model.max_ctx;
    for slot in &mut model.slots {
        reset_slot_host_state(slot, max_ctx);
    }
    Ok(())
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
) {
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
        mm.overlay_embeddings(pos_start, toks.len(), h, dst);
    }
}

/// Stages `[m, 4, hidden]` FP16 replicated embeddings into `ws.x_hc`,
/// overlaying active multimodal visual embeddings for any overlapping positions.
pub fn stage_token_embeddings(
    model: &mut LoadedModel,
    toks: &[i32],
    pos_start: usize,
) -> Result<(), EngineError> {
    let m = toks.len();
    if m == 0 || m > model.prefill_plan.chunk_size() {
        return Err(EngineError::Runtime(format!(
            "stage_token_embeddings invalid batch size {m}"
        )));
    }
    let emb_b = (model.config.hidden_size as usize) * 2;
    model
        .step_tracker
        .record(StepEvent::EmbedRead((m * emb_b) as u64));
    fill_replicated_embeddings(
        &model.embed_tokens_f16,
        &model.config,
        model.active_multimodal.as_ref(),
        toks,
        pos_start,
        model.staging.h_embed_stage.as_bytes_mut(),
        None,
    );
    let list = model.runtime.compute()?;
    model.ws.x_hc.copy_h2d(
        &mut model.workspace_arena,
        list,
        &model.staging.h_embed_stage,
        0,
        m * 4 * emb_b,
        None,
        &[],
    )?;
    Ok(())
}

/// Dispatches Dynamic Hyper-Connections input mix (`dhc4_fused_2k` for `m <= 8`, generic 5-step for `m > 8`).
pub(crate) fn dispatch_dynamic_hc_input<S: ComputeSink + ?Sized>(
    (cat, cfg, w_arena, ws): (&KernelCatalog, &ModelConfig, &DeviceArena, &WorkspaceSlices),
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
            hc_normed_scratch: ws.hc_normed.addr(),
            hc_mid_pad_scratch: ws.hc_mid_pad.addr(),
            out_mixed: out_mixed.addr(),
            out_post,
            hidden: h,
            eps,
            m,
        };
        return Ok(dhc.fused_2k(cat, sink, a)?);
    }
    let misc = MiscKernels::new(cat);
    let (normed, mid, mid_pad, gate) = (ws.hc_normed, ws.hc_mid, ws.hc_mid_pad, ws.hc_gate);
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

/// Dispatches HC/DHC 4-stream collapse (`x_hc -> ws.norm`) with optional static RMSNorm on `sink`.
pub(crate) fn dispatch_hc_input_norm<S: ComputeSink + ?Sized>(
    ctx: (&KernelCatalog, &ModelConfig, &DeviceArena, &WorkspaceSlices),
    sink: &mut S,
    ws_arena: &mut DeviceArena,
    dhc: &DynamicHcDeviceWeights,
    (hc_pre, hc_res, norm_w, x_hc): (DevSlice, Option<DevSlice>, DevSlice, DevSlice),
    m: usize,
    write_post: bool,
) -> Result<(), EngineError> {
    let (cat, cfg, w_arena, ws) = ctx;
    if dhc.active {
        let post = write_post.then_some(ws.hc_post.addr());
        return dispatch_dynamic_hc_input(
            ctx,
            sink,
            ws_arena,
            dhc,
            (x_hc, ws.norm, post),
            m as i32,
        );
    }
    let (h, eps) = (cfg.hidden_size as i32, cfg.rms_norm_eps);
    for ti in 0..m {
        let xhc_t = x_hc.offset_bytes(ti * 8 * h as usize).addr();
        let xin_t = ws.x_in.offset_bytes(ti * 2 * h as usize).addr();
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
        cat, sink, ws_arena, w_arena, ws.x_in, norm_w, ws.norm, m as i32, h, eps,
    )
}

/// Runs final 4-stream collapse (`final_dhc` or mean `[0.25; 4]`) -> `final_norm` into `ws.norm`.
pub(crate) fn run_final_hc_norm(
    model: &mut LoadedModel,
    x_hc: DevSlice,
    m: usize,
) -> Result<(), EngineError> {
    let (dhc, hc, ws) = (
        model.final_dhc,
        (model.mean_hc_weights, None, model.final_norm, x_hc),
        model.ws,
    );
    let ctx = (&model.catalog, &model.config, &model.weight_arena, &ws);
    dispatch_hc_input_norm(
        ctx,
        model.runtime.compute()?,
        &mut model.workspace_arena,
        &dhc,
        hc,
        m,
        false,
    )
}

fn split_target_lm(
    model: &mut LoadedModel,
) -> Result<(TargetLmCtx<'_>, &mut RuntimeStaging), EngineError> {
    let ws = model.ws;
    Ok((
        TargetLmCtx {
            cat: &model.catalog,
            list: model.runtime.compute()?,
            weight_arena: &model.weight_arena,
            ws_arena: &mut model.workspace_arena,
            lm: model.lm_head,
            ws: LmHeadWsSlices {
                norm: ws.base.norm,
                logits_f16: ws.logits_f16,
                logits_f32: ws.logits_f32,
                out_token: ws.base.out_token,
                argmax_vals: ws.base.argmax_vals,
                argmax_idxs: ws.base.argmax_idxs,
            },
        },
        &mut model.staging,
    ))
}

/// Runs Layer-1 Real PLE prefetch, host staging, GPU projection+conv+add, or full step on `model`.
pub(crate) fn run_ple(
    model: &mut LoadedModel,
    target: PleTarget<'_>,
    stage: PleStage,
) -> Result<(), EngineError> {
    let (mut hists, mut addrs) = (
        [[0i32; 2]; MAX_PLE_BATCH_SLOTS],
        [0u64; MAX_PLE_BATCH_SLOTS],
    );
    for (i, s) in model.slots.iter().enumerate() {
        (hists[i], addrs[i]) = (s.tok_hist, s.ple_conv_hist.addr());
    }
    PleExecEnv {
        cfg: &model.config,
        catalog: &model.catalog,
        weight_arena: &model.weight_arena,
        workspace_arena: &mut model.workspace_arena,
        ws: PleWsSlices {
            ple_emb: model.ws.ple_emb,
            ple_key: model.ws.ple_key,
            ple_val: model.ws.ple_val,
            x_hc: model.ws.base.x_hc,
        },
        runtime: &mut model.runtime,
        h_ple_emb: &mut model.staging.h_ple_emb,
        ple: model.ple.as_deref_mut(),
        slot_tok_hists: hists,
        slot_conv_addrs: addrs,
    }
    .run(target, stage)
}

/// Runs target LM head + D2H copy + sync into `out` using `scratch` (shared by batch decode & verify).
pub(crate) fn readout_batch_lm(
    model: &mut LoadedModel,
    scratch: &mut BatchDecodeScratch,
    m: usize,
    record_metrics: bool,
    t_lm: std::time::Instant,
    out: BatchLmOut<'_>,
) -> Result<(), EngineError> {
    split_target_lm(model)?.0.readout_batch(
        (&mut scratch.h_topk_vals, &mut scratch.h_topk_ids),
        m,
        out,
    )?;
    if record_metrics {
        model.step_tracker.record(StepEvent::LmHead(t_lm.elapsed()));
    }
    Ok(())
}

/// Runs Final 4-stream collapse (`final_dhc` or mean `[0.25; 4]`) -> FinalNorm -> LM Head -> Argmax/Logits.
pub fn run_last_token_lm_head(
    model: &mut LoadedModel,
    last_x_hc: DevSlice,
    want_logits: bool,
) -> Result<(i32, Option<Vec<f32>>), EngineError> {
    run_final_hc_norm(model, last_x_hc, 1)?;
    let vocab = model.config.active_lm_head_vocab as usize;
    let (mut ctx, st) = split_target_lm(model)?;
    ctx.readout_last_token((&mut st.h_out_tok, &mut st.h_logits), vocab, want_logits)
}
