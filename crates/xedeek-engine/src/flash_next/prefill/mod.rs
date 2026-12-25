//! Chunked (`m <= 512`) and Layer-by-Layer (`win_m <= 4096`) prefill pipeline with
//! XMX/DPAS attention, GDN chunked WY-form, and heterogeneous PCIe + CPU cold MoE overlap.

pub(crate) mod moe;
mod waves;

use xedeek_l0::{DeviceArena, Event, ImmediateList, PinnedHostBuffer};

use crate::flash_next::decode::moe::{run_flash_moe_step, FlashMoeRoutes};
use crate::flash_next::decode::sparse_qsa_nvme::{host_kv_bufs, hsk_ref};
use crate::flash_next::decode::{
    dispatch_flash_layer_pre_moe, forward_single_token_slot, run_live_flash_layers, run_target_qsa,
    FlashExecMode, LiveFlashBackend, LiveModeHook, SingleTokenDecodeOpts,
};
use crate::flash_next::kernels::{
    dispatch_gqa_256, dispatch_qknorm_prope_kvwrite, dispatch_qsa_indexer,
    dispatch_qsa_qkv_gate_idx,
};
use crate::flash_next::loader::experts::apply_prompt_hot_fill;
use crate::flash_next::model_types::{DevSlice, LoadedModel, QsaLayerDeviceWeights};
use crate::flash_next::prefill::moe::run_moe_prefill;
use crate::flash_next::prep::budget::{MAX_FUSED_VERIFY_M, MAX_VERIFY_M, PREFILL_CHUNK_M};
use crate::flash_next::runtime_ops::{ensure_kv_backing_for_range_slot, stage_token_embeddings};
use crate::flash_next::runtime_ple_lm::{run_last_token_lm_head, PleTarget};
use crate::flash_next::sparse_qsa::{
    run_host_sparse_qsa_rows, run_sparse_qsa_row_slot, sparse_budget_for,
    stage_host_sparse_kv_layer_slot,
};
use crate::EngineError;

const NO_WAIT: &[&Event] = &[];

/// Returns whether prefill should use Layer-by-Layer (`LBL`) MoE coalescing for the
/// remaining segment. Full-resident models skip LBL because chunked prefill already runs 100% on GPU.
#[must_use]
pub(crate) const fn should_use_lbl_window(
    seg_rem: usize,
    chunk_cap: usize,
    max_lbl_w: usize,
    all_layers_resident: bool,
) -> bool {
    !all_layers_resident && seg_rem > PREFILL_CHUNK_M && max_lbl_w > chunk_cap
}

pub(super) fn h2d_slice(
    a: &mut DeviceArena,
    l: &mut ImmediateList,
    d: DevSlice,
    s: &PinnedHostBuffer,
    o: usize,
    n: usize,
) -> Result<(), EngineError> {
    Ok(d.copy_h2d(a, l, s, o, n, None, NO_WAIT)?)
}

pub(super) fn d2h_slice(
    a: &DeviceArena,
    l: &mut ImmediateList,
    s: DevSlice,
    d: &mut PinnedHostBuffer,
    o: usize,
    n: usize,
) -> Result<(), EngineError> {
    Ok(s.copy_d2h(a, l, d, o, n, None, NO_WAIT)?)
}

/// Stages CPU cold-expert output into `ws.y_cpu` or `ws.moe_out`, optionally zeroing `ws.moe_out`.
pub(super) fn stage_cpu_moe_residual(
    model: &mut LoadedModel,
    ext_ycpu: Option<&PinnedHostBuffer>,
    off: usize,
    len: usize,
    has_cpu: bool,
    gpu_wrote: bool,
    zero_if_empty: bool,
) -> Result<(bool, bool), EngineError> {
    let (a, l, ws) = (
        &mut model.workspace_arena,
        model.runtime.compute()?,
        model.ws,
    );
    if has_cpu {
        let dst = if gpu_wrote { ws.y_cpu } else { ws.moe_out };
        let src = ext_ycpu.unwrap_or(&model.staging.h_y_cpu);
        h2d_slice(a, l, dst, src, off, len)?;
        return Ok((true, gpu_wrote));
    }
    if !gpu_wrote && zero_if_empty {
        let d = ws.moe_out;
        let sl = a.slab_mut(d.alloc.slab_idx)?;
        l.fill_zero_at(sl, d.alloc.offset + d.inner_off, len, None, NO_WAIT)?;
        return Ok((true, false));
    }
    Ok((gpu_wrote, false))
}

fn vram_cap_split(model: &LoadedModel, slot: usize, pos: usize, len: usize) -> Option<usize> {
    let cap = model.qsa_vram_cap_tokens;
    (model.slots[slot]
        .host_sparse_kv
        .as_ref()
        .is_some_and(|h| !h.migrated)
        && pos < cap
        && pos + len > cap)
        .then(|| cap - pos)
}

/// Prefills `token_ids` starting at logical position `pos_start`.
/// Only models that dispatch cold experts on the CPU use layer-by-layer coalescing.
pub fn prefill_tokens(
    model: &mut LoadedModel,
    token_ids: &[i32],
    pos_start: usize,
    compute_logits: bool,
    want_logits: bool,
) -> Result<(i32, Option<Vec<f32>>), EngineError> {
    prefill_with_hc(
        model,
        token_ids,
        pos_start,
        compute_logits,
        want_logits,
        |_, _, _| Ok(()),
    )
}

/// Expose each chunk's final HC rows before the next chunk reuses them.
pub(crate) fn prefill_with_hc(
    model: &mut LoadedModel,
    token_ids: &[i32],
    pos_start: usize,
    compute_logits: bool,
    want_logits: bool,
    mut on_hc: impl FnMut(&mut LoadedModel, usize, &[i32]) -> Result<(), EngineError>,
) -> Result<(i32, Option<Vec<f32>>), EngineError> {
    if token_ids.is_empty() {
        return Err(EngineError::Runtime(
            "prefill_tokens requires non-empty prompt".into(),
        ));
    }
    let (chunk_cap, num_e) = (
        model.prefill_plan.chunk_size(),
        model.config.num_experts as usize,
    );
    // The GPU can read indirect slots directly. LBL only amortizes CPU cold dispatches.
    let gpu_only =
        model.has_indirect_experts() || model.layer_hot_caps.iter().all(|&c| (c as usize) >= num_e);
    let max_lbl = if gpu_only {
        0
    } else {
        moe::max_lbl_window_tokens(model)
    };
    // The open page can include tokens generated by an earlier request.
    let wide_end = model.prefill_plan.wide_end(pos_start + token_ids.len());
    let (mut off, mut last_out) = (0usize, (0i32, None));

    while off < token_ids.len() {
        let (cur_pos, rem) = (pos_start + off, token_ids.len() - off);
        let seg_rem = vram_cap_split(model, 0, cur_pos, rem).unwrap_or(rem);
        let use_lbl = should_use_lbl_window(seg_rem, chunk_cap, max_lbl, gpu_only);
        let take = seg_rem.min(match wide_end {
            Some(end) if cur_pos >= end => MAX_FUSED_VERIFY_M,
            Some(end) => chunk_cap.min(end - cur_pos),
            None if use_lbl => max_lbl,
            None => chunk_cap,
        });
        let is_last = off + take == token_ids.len();
        let (comp, want, chunk) = (
            is_last && compute_logits,
            is_last && want_logits,
            &token_ids[off..off + take],
        );
        last_out = if use_lbl {
            moe::run_lbl_window(model, chunk, cur_pos, comp, want, &mut on_hc)?
        } else {
            let output = prefill_chunk_slot(model, 0, chunk, cur_pos, comp, want)?;
            on_hc(model, cur_pos, chunk)?;
            output
        };
        off += take;
    }
    if compute_logits {
        apply_prompt_hot_fill(model, false, pos_start + token_ids.len())?;
    }
    Ok(last_out)
}

struct PrefillHook<'a> {
    slot: usize,
    clamped: &'a [i32],
    pos_start: usize,
    target_tile: bool,
}

impl LiveModeHook for PrefillHook<'_> {
    fn run_qsa(
        &mut self,
        model: &mut LoadedModel,
        qsa: &QsaLayerDeviceWeights,
        _mode: FlashExecMode<'_>,
        fuse_hc: (bool, u64, i32),
    ) -> Result<bool, EngineError> {
        if self.target_tile {
            run_target_qsa(
                model,
                qsa,
                None,
                (self.clamped.len(), self.pos_start, 0),
                fuse_hc,
            )?;
            return Ok(true);
        }
        if !model.slots[self.slot]
            .host_sparse_kv
            .as_ref()
            .is_some_and(|hs| hs.migrated)
        {
            return Ok(false);
        }
        run_prefill_qsa_host_sparse(model, self.slot, qsa, (self.pos_start, self.clamped.len()))?;
        Ok(true)
    }

    fn run_moe(
        &mut self,
        model: &mut LoadedModel,
        layer: usize,
        m: usize,
    ) -> Result<(), EngineError> {
        if self.target_tile {
            return model.with_batch_scratch(|model, scratch| {
                run_flash_moe_step(
                    model,
                    layer,
                    m,
                    Some(scratch),
                    None,
                    FlashMoeRoutes::Prefill,
                )
            });
        }
        run_moe_prefill(model, layer, m)
    }
}

#[inline]
fn prefill_exec_mode(
    slot: usize,
    m: usize,
    pos_start: usize,
    target_tile: bool,
) -> FlashExecMode<'static> {
    FlashExecMode::Contiguous {
        slot,
        m,
        pos_start,
        allow_fuse_hc: target_tile,
        use_fused_ab_conv: target_tile,
        use_chunked_gdn: m > 1 && !target_tile,
        use_planar_qkv: !target_tile,
        use_split_gqa: target_tile,
    }
}

fn run_prefill_chunk_slot(
    model: &mut LoadedModel,
    slot: usize,
    toks: &[i32],
    pos_start: usize,
    compute_logits: bool,
    want_logits: bool,
) -> Result<(i32, Option<Vec<f32>>), EngineError> {
    let m = toks.len();
    ensure_kv_backing_for_range_slot(model, slot, pos_start, m)?;
    let (hidden, vmax) = (
        model.config.hidden_size as usize,
        model.config.vocab_size.saturating_sub(1) as i32,
    );
    let clamped: Vec<i32> = toks.iter().map(|&t| t.clamp(0, vmax)).collect();
    stage_token_embeddings(model, &clamped, pos_start)?;

    let target_tile = model.prefill_plan.is_target_tile(m);
    run_live_flash_layers(
        model,
        PleTarget::Slot(slot, &clamped, pos_start),
        true,
        prefill_exec_mode(slot, m, pos_start, target_tile),
        PrefillHook {
            slot,
            clamped: &clamped,
            pos_start,
            target_tile,
        },
    )?;
    model.slots[slot].advance_tok_hist(&clamped);
    if !compute_logits {
        model.runtime.compute()?.synchronize()?;
        return Ok((0, None));
    }
    let last_hc = model.ws.x_hc.offset_bytes((m - 1) * 8 * hidden);
    run_last_token_lm_head(model, last_hc, want_logits)
}

/// Prefills a single chunk (`1 <= toks.len() <= model.prefill_plan.chunk_size()`)
/// into `slot` starting at `pos_start`.
pub fn prefill_chunk_slot(
    model: &mut LoadedModel,
    slot: usize,
    toks: &[i32],
    pos_start: usize,
    compute_logits: bool,
    want_logits: bool,
) -> Result<(i32, Option<Vec<f32>>), EngineError> {
    let max_c = model.prefill_plan.chunk_size();
    if toks.is_empty() || toks.len() > max_c || slot >= model.max_batch_size {
        return Err(EngineError::Runtime(format!(
            "prefill_chunk_slot invalid args: len={} (1..={max_c}), slot={slot} (<{})",
            toks.len(),
            model.max_batch_size
        )));
    }
    if toks.len() == 1 {
        return forward_single_token_slot(
            model,
            slot,
            toks[0],
            pos_start,
            SingleTokenDecodeOpts::prefill(compute_logits, want_logits),
        );
    }
    if let Some(first) = vram_cap_split(model, slot, pos_start, toks.len()) {
        prefill_chunk_slot(model, slot, &toks[..first], pos_start, false, false)?;
        return prefill_chunk_slot(
            model,
            slot,
            &toks[first..],
            pos_start + first,
            compute_logits,
            want_logits,
        );
    }
    run_prefill_chunk_slot(model, slot, toks, pos_start, compute_logits, want_logits)
}

/// Runs pre-MoE layer compute (`PLE -> DHC/HC -> GDN/QSA -> attn inject -> MLP norm`) into `ws.norm`.
pub(super) fn run_layer_pre_moe(
    model: &mut LoadedModel,
    l: usize,
    clamped: &[i32],
    pos_start: usize,
) -> Result<(), EngineError> {
    let (layers, m) = (std::sync::Arc::clone(&model.layers), clamped.len());
    let target_tile = model.prefill_plan.is_target_tile(m);
    let mut backend = LiveFlashBackend {
        model,
        ple_target: PleTarget::Slot(0, clamped, pos_start),
        ple_overlap: false,
        hook: PrefillHook {
            slot: 0,
            clamped,
            pos_start,
            target_tile,
        },
    };
    dispatch_flash_layer_pre_moe(
        &mut backend,
        &layers[l],
        l,
        prefill_exec_mode(0, m, pos_start, target_tile),
    )
}

fn run_prefill_qsa_host_sparse(
    model: &mut LoadedModel,
    slot: usize,
    qsa: &QsaLayerDeviceWeights,
    (pos_start, m): (usize, usize),
) -> Result<(), EngineError> {
    let (ws, m_i, pos_i, k_idx) = (
        model.ws,
        m as i32,
        pos_start as i32,
        model.slots[slot].qsa_k_idx[qsa.qsa_idx],
    );
    let (has_g, has_ix) = dispatch_qsa_qkv_gate_idx(
        &model.catalog,
        model.runtime.compute()?,
        &model.config,
        &model.weight_arena,
        &mut model.workspace_arena,
        &ws,
        qsa,
        None,
        m_i,
        true,
    )?;
    if m > MAX_VERIFY_M {
        let (rope, budget) = (model.rope_addrs(), sparse_budget_for(model) as i32);
        let host_kv = host_kv_bufs(hsk_ref(&model.slots[slot])?, Some(qsa.qsa_idx), false)?;
        let list = model.runtime.compute()?;
        dispatch_qknorm_prope_kvwrite(
            &model.catalog,
            list,
            &model.config,
            (qsa.q_norm, qsa.k_norm),
            rope,
            (ws.qkv.addr, ws.q_rot.addr),
            host_kv,
            None,
            (m_i, pos_i),
        )?;
        if has_ix {
            dispatch_qsa_indexer(
                &model.catalog,
                list,
                &model.config,
                &ws,
                qsa,
                (ws.qsa_idx_qk_f16.addr, k_idx),
                (m_i, pos_i, budget, 0),
                false,
            )?;
        }
        let n_base =
            stage_host_sparse_kv_layer_slot(model, slot, qsa.qsa_idx, pos_start, m, has_ix)? as i32;
        let vram_kv = model.kv_layers[qsa.qsa_idx]
            .paged_bufs(model.slots[slot].d_kv_page_table.device_addr());
        dispatch_gqa_256(
            &model.catalog,
            model.runtime.compute()?,
            &model.config,
            vram_kv,
            (
                ws.q_rot.addr,
                has_g.then_some(ws.attn_gate.addr),
                ws.attn_out.addr,
                ws.gqa_split_scratch.addr,
            ),
            (m_i, n_base),
            false,
        )?;
    } else if slot == 0 && model.kv_pool.is_none() {
        run_host_sparse_qsa_rows(model, qsa, ws.qsa_idx_qk_f16.addr, pos_start, m, 0)?;
    } else {
        let cfg = &model.config;
        let (qkv_u, q_u, ix_u) = (
            cfg.qkv_dim() as usize * 2,
            cfg.q_dim() as usize * 2,
            ((cfg.qsa_indexer_heads + 1) * cfg.qsa_indexer_head_dim) as usize * 2,
        );
        for ti in 0..m {
            let addrs = (
                ws.qkv.offset_bytes(ti * qkv_u).addr,
                ws.q_rot.offset_bytes(ti * q_u).addr,
                has_g.then_some(ws.attn_gate.offset_bytes(ti * q_u).addr),
                ws.attn_out.offset_bytes(ti * q_u).addr,
                ws.qsa_idx_qk_f16.offset_bytes(ti * ix_u).addr,
            );
            run_sparse_qsa_row_slot(model, slot, qsa, addrs, k_idx, pos_start + ti, true)?;
        }
    }
    Ok(qsa.o_proj.linear_f16(
        &model.catalog,
        model.runtime.compute()?,
        &model.weight_arena,
        &mut model.workspace_arena,
        (ws.attn_out, ws.attn_proj),
        m_i,
    )?)
}
