//! Shared device execution primitives used by `M=1` decode, batched decode, and chunked prefill.

use xedeek_core::ModelConfig;
use xedeek_l0::{
    ComputeSink, DeviceArena, ImmediateList, KernelCatalog, MiscKernels, PinnedHostBuffer,
};

use crate::flash_next::model_config_types::{DhcFusedLaunchArgs, OP_TAG_DHC};
use crate::flash_next::model_types::{
    DevSlice, DynamicHcDeviceWeights, LoadedModel, QsaHostSparseKv, WorkspaceSlices,
};
use crate::flash_next::prep::kv_paged::KV_PAGE_TOKENS;
use crate::flash_next::prep::qsa_cold_pool::QsaColdBlockPool;
use crate::flash_next::prep::sparse_slot_cache::HostSparseKvSlotCache;
use crate::kv::paged::QsaLayerKvBuffers;
use crate::EngineError;

/// Decision produced by [`plan_kv_backing_action`] for a target token range `[pos_start..pos_start + m)`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KvBackingAction {
    /// Ensure VRAM KV pages exist through `end_pos`.
    EnsureVram {
        /// End logical token position (`pos_start + m`).
        end_pos: usize,
    },
    /// Migrate `[0..copy_tokens)` from VRAM KV to pinned host KV, then serve from host.
    MigrateVramToHost {
        /// Number of existing tokens to copy from VRAM to pinned host KV.
        copy_tokens: usize,
    },
    /// Host pinned KV is already active (`migrated == true`).
    UseHost,
}

/// Computes whether `[pos_start..pos_start + m)` fits in VRAM, requires VRAM->Host migration, or uses Host KV.
pub fn plan_kv_backing_action(
    max_ctx: usize,
    vram_cap_tokens: usize,
    has_host_sparse: bool,
    migrated: bool,
    allocated_vram_tokens: usize,
    pos_start: usize,
    m: usize,
) -> Result<KvBackingAction, EngineError> {
    let end_pos = pos_start
        .checked_add(m)
        .filter(|&e| e <= max_ctx)
        .ok_or(EngineError::InvalidKvPlan("KV page capacity exhausted"))?;
    if !has_host_sparse || (!migrated && end_pos <= vram_cap_tokens) {
        Ok(KvBackingAction::EnsureVram { end_pos })
    } else if migrated {
        Ok(KvBackingAction::UseHost)
    } else {
        let copy_tokens = pos_start.max(allocated_vram_tokens).min(vram_cap_tokens);
        Ok(KvBackingAction::MigrateVramToHost { copy_tokens })
    }
}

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
    pool.pool.sync_unsynced(slot, |synced, entries| {
        let (off, bytes): (usize, &[u8]) = (synced * 4, bytemuck::cast_slice(entries));
        let end = off
            .checked_add(bytes.len())
            .filter(|&e| e <= stage.len())
            .ok_or(EngineError::InvalidKvPlan("KV page table staging overflow"))?;
        stage.as_bytes_mut()[off..end].copy_from_slice(bytes);
        list.copy_h2d_at(dst, off, stage, off, bytes.len(), None, &[])?;
        Ok(())
    })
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
            migrate_vram_kv_to_host_slot(model, slot, copy_tokens, pos_start + m)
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

/// Copies 4 KV planes (`k_pages`, `v_pages`, `k_scales`, `v_scales`) D2H into `hsk` for QSA layer `qi`.
pub(crate) fn copy_kv_quad_d2h(
    list: &mut ImmediateList,
    hsk: &mut QsaHostSparseKv,
    kv: &QsaLayerKvBuffers,
    qi: usize,
    [dk, sk, kb]: [usize; 3],
    [ds, ss, sb]: [usize; 3],
) -> Result<(), EngineError> {
    let pairs = [
        (&mut hsk.host_k_pages[qi], &kv.k_pages, dk, sk, kb),
        (&mut hsk.host_v_pages[qi], &kv.v_pages, dk, sk, kb),
        (&mut hsk.host_k_scales[qi], &kv.k_scales, ds, ss, sb),
        (&mut hsk.host_v_scales[qi], &kv.v_scales, ds, ss, sb),
    ];
    for (dst, src, doff, soff, n) in pairs {
        list.copy_d2h_at(dst, doff, src, soff, n, None, &[])?;
    }
    Ok(())
}

fn copy_vram_kv_layers_to_host(
    model: &mut LoadedModel,
    slot: usize,
    n_tok: usize,
) -> Result<bool, EngineError> {
    ensure_vram_kv_tokens(model, slot, n_tok)?;
    let n_pages = n_tok.div_ceil(KV_PAGE_TOKENS);
    let (pk_b, ps_b) = crate::kv::paged::kv_page_byte_strides(
        model.kv_quant,
        model.config.num_key_value_heads as usize,
        model.config.head_dim as usize,
    );
    let pt = model.kv_page_table_host_slot(slot).to_vec();
    let is_id = model.kv_pool.is_none()
        && pt.len() >= n_pages
        && pt[..n_pages]
            .iter()
            .enumerate()
            .all(|(l, &p)| p == l as i32);

    let kv_layers = &model.kv_layers;
    let hsk = model.slots[slot]
        .host_sparse_kv
        .as_mut()
        .ok_or_else(|| EngineError::Runtime("missing host_sparse_kv".into()))?;
    let is_nvme = hsk.is_nvme_streaming();
    let win = if is_nvme {
        hsk.cold_pool
            .as_ref()
            .map_or(n_pages, QsaColdBlockPool::window_pages)
    } else {
        n_pages
    };
    let list = model.runtime.compute()?;

    for (qi, kv) in kv_layers.iter().enumerate() {
        for p_off in (0..n_pages).step_by(win) {
            let chunk = (n_pages - p_off).min(win);
            if is_id {
                copy_kv_quad_d2h(
                    list,
                    hsk,
                    kv,
                    qi,
                    [0, p_off * pk_b, chunk * pk_b],
                    [0, p_off * ps_b, chunk * ps_b],
                )?;
            } else {
                for (c, &phys) in pt[p_off..p_off + chunk].iter().enumerate() {
                    let p = usize::try_from(phys)
                        .map_err(|_| EngineError::InvalidKvPlan("negative physical KV page id"))?;
                    copy_kv_quad_d2h(
                        list,
                        hsk,
                        kv,
                        qi,
                        [c * pk_b, p * pk_b, pk_b],
                        [c * ps_b, p * ps_b, ps_b],
                    )?;
                }
            }
            if is_nvme {
                list.synchronize()?;
                if let Some(ref mut pool) = hsk.cold_pool {
                    let (kb, sb) = (chunk * pk_b, chunk * ps_b);
                    pool.spill_layer_contiguous_pages(
                        qi,
                        p_off,
                        chunk,
                        &hsk.host_k_pages[qi].as_bytes()[..kb],
                        &hsk.host_v_pages[qi].as_bytes()[..kb],
                        &hsk.host_k_scales[qi].as_bytes()[..sb],
                        &hsk.host_v_scales[qi].as_bytes()[..sb],
                    )?;
                }
            }
        }
    }
    if !is_nvme {
        list.synchronize()?;
    }
    Ok(is_id)
}

/// Copies populated VRAM KV pages `[0..existing_tokens)` of `slot` to pinned host KV and marks migrated.
pub(crate) fn migrate_vram_kv_to_host_slot(
    model: &mut LoadedModel,
    slot: usize,
    existing_tokens: usize,
    needed_tokens: usize,
) -> Result<(), EngineError> {
    if model.slots[slot]
        .host_sparse_kv
        .as_ref()
        .is_none_or(|h| h.migrated)
    {
        return Ok(());
    }
    let n_tok = existing_tokens.min(model.qsa_vram_cap_tokens);
    model.runtime.synchronize_active()?;
    model.ensure_slot_host_kv_capacity(slot, needed_tokens.max(n_tok))?;

    let is_id = n_tok > 0 && copy_vram_kv_layers_to_host(model, slot, n_tok)?;

    if let Some(hsk) = model.slots[slot].host_sparse_kv.as_mut() {
        if hsk.is_nvme_streaming() && needed_tokens > n_tok {
            hsk.prepare_cold_write_range(n_tok, needed_tokens - n_tok)?;
        }
        for sc in &mut hsk.slot_caches {
            if is_id {
                sc.seed_identity_prefix(n_tok);
            } else {
                sc.reset();
            }
        }
        hsk.migrated = true;
    }
    Ok(())
}

/// Returns the GPU-visible virtual address of a USM pinned host buffer.
#[inline]
pub(crate) fn pinned_addr(buf: &PinnedHostBuffer) -> u64 {
    (buf.as_bytes().as_ptr() as usize) as u64
}

pub(crate) fn reset_host_sparse_kv(hsk: &mut QsaHostSparseKv, max_ctx: usize, migrated: bool) {
    hsk.migrated = migrated;
    if let Some(ref mut pool) = hsk.cold_pool {
        pool.reset();
    }
    let cap = hsk
        .slot_caches
        .first()
        .map_or(0, HostSparseKvSlotCache::slot_cap);
    for sc in &mut hsk.slot_caches {
        sc.ensure_initialized(max_ctx, hsk.slot_cache_begin, cap);
        sc.reset();
    }
}

fn reset_slot_host_state(slot: &mut crate::flash_next::model_types::SlotState, max_ctx: usize) {
    slot.tok_hist = [0, 0];
    if let Some(hsk) = slot.host_sparse_kv.as_mut() {
        reset_host_sparse_kv(hsk, max_ctx, false);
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
    mm: Option<&crate::flash_next::multimodal::ActiveMultimodalState>,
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
    model.step_tracker.record_embed_read((m * emb_b) as u64);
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

#[cfg(test)]
mod tests {
    use super::KvBackingAction::{EnsureVram, MigrateVramToHost, UseHost};
    use super::*;

    #[test]
    fn kv_backing_action_covers_vram_straddle_migration_and_max_ctx_bounds() {
        let (vc, mc) = (16_384, 262_144);
        let p = plan_kv_backing_action;
        let tgt = QsaHostSparseKv::target_host_backing_tokens;
        let ev = |end_pos| EnsureVram { end_pos };
        let mv = |copy_tokens| MigrateVramToHost { copy_tokens };
        let oom = "KV page capacity exhausted";
        assert_eq!(p(4096, 4096, false, false, 0, 4090, 6).unwrap(), ev(4096));
        assert!(p(4096, 4096, false, false, 4090, 4090, 7)
            .unwrap_err()
            .to_string()
            .contains(oom));
        assert_eq!(
            p(mc, vc, true, false, 16_380, 16_380, 4).unwrap(),
            ev(16_384)
        );
        assert_eq!(
            p(mc, vc, true, false, 16_380, 16_380, 8).unwrap(),
            mv(16_380)
        );
        assert_eq!(
            p(mc, vc, true, false, 16_384, 16_384, 1).unwrap(),
            mv(16_384)
        );
        assert_eq!(p(mc, vc, true, false, 0, 16_384, 512).unwrap(), mv(16_384));
        assert_eq!(p(mc, vc, true, true, 16_384, 16_382, 6).unwrap(), UseHost);
        assert_eq!(p(mc, vc, true, true, 16_384, 20_000, 1).unwrap(), UseHost);
        assert!(p(mc, vc, true, true, 16_384, 262_140, 5)
            .unwrap_err()
            .to_string()
            .contains(oom));
        assert!(p(mc, vc, true, false, 16_384, usize::MAX, 1).is_err());
        assert_eq!(tgt(20_480, mc), 65_536);
        assert_eq!(tgt(65_536, mc), 65_536);
        assert_eq!(tgt(65_537, mc), 131_072);
        assert_eq!(tgt(200_000, mc), mc);
        assert_eq!(tgt(20_000, 32_768), 32_768);
    }
}
