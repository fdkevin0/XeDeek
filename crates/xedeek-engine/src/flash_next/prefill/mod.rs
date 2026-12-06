//! Chunked (`m <= 512`) and Layer-by-Layer (`win_m <= 4096`) prefill pipeline with
//! XMX/DPAS attention, GDN chunked WY-form, and heterogeneous PCIe + CPU cold MoE overlap.

mod lbl;
pub(crate) mod moe;
pub(crate) mod waves;

use xedeek_l0::AttnGateType;

use crate::flash_next::decode::{forward_single_token, forward_single_token_slot};
use crate::flash_next::kernels::{
    dispatch_gdn_qkv_z, dispatch_qsa_qkv_gate_idx_arena, gdn_ab_proj_f16, gdn_chunked_prefill,
    gqa_prefill_256, hc_block_inject, hc_dual_block_inject_with_residual, hc_input_mix,
    qsa_indexer_prep_qk, qsa_indexer_score_topk, QsaIndexerLaunchParams,
};
use crate::flash_next::loader::experts::apply_prompt_hot_fill;
use crate::flash_next::model_types::LoadedModel;
use crate::flash_next::prefill::moe::run_moe_prefill;
use crate::flash_next::prep::budget::{MAX_VERIFY_M, PREFILL_CHUNK_M};
use crate::flash_next::runtime_ops::{
    ensure_kv_backing_for_range, ensure_kv_backing_for_range_slot, kv_backing_addrs,
    run_dynamic_hc_input, stage_token_embeddings,
};
use crate::flash_next::runtime_ple_lm::{
    launch_real_ple_gpu_slot, run_last_token_lm_head, run_real_ple_step_slot,
    stage_real_ple_host_slot,
};
use crate::flash_next::sparse_qsa::{
    run_host_sparse_qsa_row_slot, run_host_sparse_qsa_rows, sparse_budget_for,
    stage_host_sparse_kv_layer_slot,
};
use crate::EngineError;

/// Returns whether prefill should use Layer-by-Layer (`LBL`) MoE coalescing for the
/// remaining segment. Full-resident models (`all_layers_resident == true`, zero cold
/// experts) skip LBL because chunked prefill already runs 100% on GPU without cold-expert
/// PCIe/CPU staging or host-device synchronization.
#[must_use]
pub(crate) const fn should_use_lbl_window(
    seg_rem: usize,
    chunk_cap: usize,
    max_lbl_w: usize,
    all_layers_resident: bool,
) -> bool {
    !all_layers_resident && seg_rem > PREFILL_CHUNK_M && max_lbl_w > chunk_cap
}

/// Prefills `token_ids` starting at logical position `pos_start`, using 4096-token
/// Layer-by-Layer (`LBL`) MoE coalescing when cold experts exist and `seg_rem > 512`,
/// or chunked prefill otherwise.
pub fn prefill_tokens(
    model: &mut LoadedModel,
    token_ids: &[i32],
    pos_start: usize,
    compute_logits: bool,
    want_logits: bool,
) -> Result<(i32, Option<Vec<f32>>), EngineError> {
    if token_ids.is_empty() {
        return Err(EngineError::Runtime(
            "prefill_tokens requires non-empty prompt".into(),
        ));
    }
    let chunk_cap = model.prefill_chunk_m.clamp(1, PREFILL_CHUNK_M);
    let num_e = model.config.num_experts as usize;
    let all_layers_resident = !model.layer_hot_caps.is_empty()
        && model
            .layer_hot_caps
            .iter()
            .all(|&lcap| (lcap as usize) >= num_e);
    let max_lbl_w = if all_layers_resident {
        0
    } else {
        lbl::max_lbl_window_tokens(model)
    };
    let mut off = 0usize;
    let mut last_out = (0i32, None);

    while off < token_ids.len() {
        let cur_pos = pos_start + off;
        let mut seg_end = token_ids.len();
        if model.host_sparse_kv.as_ref().is_some_and(|h| !h.migrated)
            && cur_pos < model.qsa_vram_cap_tokens
            && pos_start + seg_end > model.qsa_vram_cap_tokens
        {
            seg_end = model.qsa_vram_cap_tokens - pos_start;
        }
        let seg_rem = seg_end - off;
        if should_use_lbl_window(seg_rem, chunk_cap, max_lbl_w, all_layers_resident) {
            let take = seg_rem.min(max_lbl_w);
            let is_last = off + take == token_ids.len();
            last_out = lbl::run_lbl_window(
                model,
                &token_ids[off..off + take],
                cur_pos,
                is_last && compute_logits,
                is_last && want_logits,
            )?;
            off += take;
        } else {
            let take = seg_rem.min(chunk_cap);
            let is_last = off + take == token_ids.len();
            let chunk = &token_ids[off..off + take];
            if take == 1 {
                last_out = forward_single_token(
                    model,
                    chunk[0],
                    cur_pos,
                    is_last && compute_logits,
                    is_last && want_logits,
                    false,
                    true,
                )?;
            } else {
                last_out = run_prefill_chunk(
                    model,
                    chunk,
                    cur_pos,
                    is_last && compute_logits,
                    is_last && want_logits,
                )?;
            }
            off += take;
        }
    }
    if compute_logits {
        apply_prompt_hot_fill(model, false, pos_start + token_ids.len())?;
    }
    Ok(last_out)
}

fn run_prefill_chunk(
    model: &mut LoadedModel,
    toks: &[i32],
    pos_start: usize,
    compute_logits: bool,
    want_logits: bool,
) -> Result<(i32, Option<Vec<f32>>), EngineError> {
    let m = toks.len();
    ensure_kv_backing_for_range(model, pos_start, m)?;
    let hidden = model.config.hidden_size as usize;
    let vocab_max = model.config.vocab_size.saturating_sub(1) as i32;
    let clamped: Vec<i32> = toks.iter().map(|&t| t.clamp(0, vocab_max)).collect();
    stage_token_embeddings(model, &clamped, pos_start)?;
    run_prefill_chunk_layers(model, &clamped, pos_start)?;

    if m >= 2 {
        model.tok_hist = [clamped[m - 2], clamped[m - 1]];
    } else if m == 1 {
        model.tok_hist = [model.tok_hist[1], clamped[0]];
    }
    if !compute_logits {
        model.runtime.compute()?.synchronize()?;
        return Ok((0, None));
    }
    let last_hc = model.ws.x_hc.offset_bytes((m - 1) * 4 * hidden * 2);
    run_last_token_lm_head(model, last_hc, want_logits)
}

/// Runs all local layers (`0..model.layers.len()`) for a prefill chunk (`m <= 512`) staged in `ws.x_hc`.
pub(crate) fn run_prefill_chunk_layers(
    model: &mut LoadedModel,
    clamped: &[i32],
    pos_start: usize,
) -> Result<(), EngineError> {
    let m = clamped.len();
    let n_layers = model.layers.len();
    let ple_layer = model.config.ple_layer as usize;
    let ple_overlap = ple_layer >= 1
        && ple_layer < n_layers
        && model.ple.is_real()
        && model.layers[ple_layer].attn_dhc.active;
    if let Some(rp) = model.ple.real_state() {
        rp.cache.prefetch_tokens_willneed(
            &rp.backing,
            &rp.meta,
            model.tok_hist,
            clamped,
            pos_start,
        );
    }
    for l in 0..n_layers {
        let pre_staged = ple_overlap && l == ple_layer;
        run_layer_pre_moe_slot(model, 0, l, clamped, pos_start, false, pre_staged)?;
        run_moe_prefill(model, l, m)?;
        if l == 0 && ple_overlap {
            stage_real_ple_host_slot(model, 0, clamped, pos_start)?;
        }
    }
    Ok(())
}

/// Prefills a single chunk (`1 <= toks.len() <= model.prefill_chunk_m.clamp(1, PREFILL_CHUNK_M)`)
/// into `slot` starting at `pos_start`. Used by the continuous-batching scheduler (`256` tokens when
/// interleaving with active decode slots, up to `PREFILL_CHUNK_M = 512` when no slots are decoding).
pub fn prefill_chunk_slot(
    model: &mut LoadedModel,
    slot: usize,
    toks: &[i32],
    pos_start: usize,
    compute_logits: bool,
    want_logits: bool,
) -> Result<(i32, Option<Vec<f32>>), EngineError> {
    if toks.is_empty() {
        return Err(EngineError::Runtime(
            "prefill_chunk_slot requires non-empty chunk".into(),
        ));
    }
    let max_chunk = model.prefill_chunk_m.clamp(1, PREFILL_CHUNK_M);
    if toks.len() > max_chunk {
        return Err(EngineError::Runtime(format!(
            "prefill_chunk_slot len={} exceeds max_chunk={max_chunk}",
            toks.len()
        )));
    }
    if slot >= model.max_batch_size {
        return Err(EngineError::Runtime(format!(
            "prefill_chunk_slot slot={slot} >= max_batch_size={}",
            model.max_batch_size
        )));
    }
    if toks.len() == 1 {
        return forward_single_token_slot(
            model,
            slot,
            toks[0],
            pos_start,
            compute_logits,
            want_logits,
            false,
            true,
        );
    }
    // Split if this chunk straddles the VRAM->Host sparse KV boundary.
    if model.host_sparse_kv_slot(slot).is_some_and(|h| !h.migrated)
        && pos_start < model.qsa_vram_cap_tokens
        && pos_start + toks.len() > model.qsa_vram_cap_tokens
    {
        let first_len = model.qsa_vram_cap_tokens - pos_start;
        prefill_chunk_slot(model, slot, &toks[..first_len], pos_start, false, false)?;
        return prefill_chunk_slot(
            model,
            slot,
            &toks[first_len..],
            pos_start + first_len,
            compute_logits,
            want_logits,
        );
    }
    let m = toks.len();
    ensure_kv_backing_for_range_slot(model, slot, pos_start, m)?;
    let hidden = model.config.hidden_size as usize;
    let vocab_max = model.config.vocab_size.saturating_sub(1) as i32;
    let clamped: Vec<i32> = toks.iter().map(|&t| t.clamp(0, vocab_max)).collect();
    stage_token_embeddings(model, &clamped, pos_start)?;
    let slot_hist = model.tok_hist_slot(slot);
    if let Some(rp) = model.ple.real_state() {
        rp.cache
            .prefetch_tokens_willneed(&rp.backing, &rp.meta, slot_hist, &clamped, pos_start);
    }
    let n_layers = model.layers.len();
    let ple_layer = model.config.ple_layer as usize;
    let ple_overlap = ple_layer >= 1
        && ple_layer < n_layers
        && model.ple.is_real()
        && model.layers[ple_layer].attn_dhc.active;
    for l in 0..n_layers {
        let pre_staged = ple_overlap && l == ple_layer;
        run_layer_pre_moe_slot(model, slot, l, &clamped, pos_start, false, pre_staged)?;
        run_moe_prefill(model, l, m)?;
        if l == 0 && ple_overlap {
            stage_real_ple_host_slot(model, slot, &clamped, pos_start)?;
        }
    }
    if m >= 2 {
        model.set_tok_hist_slot(slot, [clamped[m - 2], clamped[m - 1]]);
    } else if m == 1 {
        let prev1 = model.tok_hist_slot(slot)[1];
        model.set_tok_hist_slot(slot, [prev1, clamped[0]]);
    }
    if !compute_logits {
        model.runtime.compute()?.synchronize()?;
        return Ok((0, None));
    }
    let last_hc = model.ws.x_hc.offset_bytes((m - 1) * 4 * hidden * 2);
    run_last_token_lm_head(model, last_hc, want_logits)
}

/// Runs pre-MoE layer compute (`PLE -> DHC/HC -> GDN/QSA -> attn inject -> MLP norm`) into `ws.norm`.
pub(crate) fn run_layer_pre_moe(
    model: &mut LoadedModel,
    l: usize,
    clamped: &[i32],
    pos_start: usize,
    advance_ple_hist: bool,
) -> Result<(), EngineError> {
    run_layer_pre_moe_slot(model, 0, l, clamped, pos_start, advance_ple_hist, false)
}

pub(crate) fn run_layer_pre_moe_slot(
    model: &mut LoadedModel,
    slot: usize,
    l: usize,
    clamped: &[i32],
    pos_start: usize,
    advance_ple_hist: bool,
    ple_pre_staged: bool,
) -> Result<(), EngineError> {
    let m = clamped.len();
    let m_i32 = m as i32;
    let layers = std::sync::Arc::clone(&model.layers);
    let dl = &layers[l];
    let hidden = model.config.hidden_size as i32;
    let eps = model.config.rms_norm_eps;
    let q_dim = model.config.q_dim() as i32;
    let qkv_dim = model.config.qkv_dim() as i32;
    let n_heads = model.config.num_attention_heads as i32;
    let n_kv = model.config.num_key_value_heads as i32;
    let gdn_qkv_dim = model.config.gdn_qkv_dim() as i32;
    let gdn_v_dim = model.config.gdn_v_dim() as i32;
    let gdn_kh = model.config.gdn_num_k_heads as i32;
    let gdn_vh = model.config.gdn_num_v_heads as i32;
    let gdn_q_scale = 1.0f32 / (model.config.gdn_head_dim as f32).sqrt();
    let gate_type = model.config.attn_gate_type;
    let idx_qk_dim =
        ((model.config.qsa_indexer_heads + 1) * model.config.qsa_indexer_head_dim) as i32;
    let ple_layer = model.config.ple_layer as usize;
    let is_ple = l == ple_layer;

    if model.ple.is_real() && dl.attn_dhc.active && is_ple {
        if ple_pre_staged {
            launch_real_ple_gpu_slot(model, slot, m, pos_start)?;
        } else {
            run_real_ple_step_slot(model, slot, clamped, pos_start)?;
        }
    }

    if dl.attn_dhc.active {
        run_dynamic_hc_input(
            model,
            &dl.attn_dhc,
            model.ws.x_hc,
            model.ws.norm,
            Some(model.ws.hc_post.addr),
            m_i32,
        )?;
    } else {
        let list = model.runtime.compute()?;
        let h_usize = hidden as usize;
        for ti in 0..m {
            let xhc_t = model.ws.x_hc.offset_bytes(ti * 4 * h_usize * 2).addr;
            let xin_t = model.ws.x_in.offset_bytes(ti * h_usize * 2).addr;
            hc_input_mix(
                &model.catalog,
                list,
                xhc_t,
                dl.attn_hc_pre.addr,
                xin_t,
                hidden,
                1,
                Some(dl.attn_hc_res.addr),
                Some(xhc_t),
            )?;
        }
        let list = model.runtime.compute()?;
        xedeek_l0::MiscKernels::new(&model.catalog).rmsnorm(
            list,
            model.ws.x_in.addr,
            dl.attn_norm.addr,
            model.ws.norm.addr,
            m_i32,
            hidden,
            eps,
            None,
            &[],
        )?;
    }
    if advance_ple_hist && is_ple {
        let mut hist = model.tok_hist_slot(slot);
        for &tok in clamped {
            hist = [hist[1], tok];
        }
        model.set_tok_hist_slot(slot, hist);
    }

    if dl.is_gdn {
        let conv_state = model.layer_gdn_conv_slot(l, slot).addr;
        let rec_state = model.layer_gdn_rec_addr(l, slot);
        let list = model.runtime.compute()?;
        let has_z = dl.gdn_z_w.addr != 0 && gate_type != AttnGateType::None;
        dispatch_gdn_qkv_z(
            &model.catalog,
            list,
            dl,
            model.ws.norm.addr,
            model.ws.gdn_qkv.addr,
            gdn_qkv_dim,
            model.ws.gdn_z.addr,
            gdn_v_dim,
            has_z,
            m_i32,
            hidden,
        )?;
        gdn_ab_proj_f16(
            &model.catalog,
            list,
            model.ws.norm.addr,
            dl.gdn_a_w.addr,
            dl.gdn_b_w.addr,
            model.ws.gdn_a.addr,
            model.ws.gdn_b.addr,
            gdn_vh,
            hidden,
            m_i32,
        )?;
        xedeek_l0::GdnKernels::new(&model.catalog).gdn_conv1d_silu(
            list,
            model.ws.gdn_qkv.addr,
            dl.gdn_conv_w.addr,
            None,
            conv_state,
            model.ws.gdn_qkv_conv.addr,
            m_i32,
            gdn_qkv_dim,
            pos_start as i32,
            None,
            None,
            &[],
        )?;
        if m > 1 {
            gdn_chunked_prefill(
                &model.catalog,
                list,
                model.ws.gdn_qkv_conv.addr,
                has_z.then_some(model.ws.gdn_z.addr),
                model.ws.gdn_a.addr,
                model.ws.gdn_b.addr,
                dl.gdn_a_log.addr,
                dl.gdn_dt_bias.addr,
                dl.gdn_norm_w.addr,
                rec_state,
                model.ws.gdn_out.addr,
                m_i32,
                gdn_kh,
                gdn_vh,
                eps,
                gdn_q_scale,
                gate_type,
            )?;
        } else {
            xedeek_l0::GdnKernels::new(&model.catalog).gdn_recurrent_step(
                list,
                model.ws.gdn_qkv_conv.addr,
                has_z.then_some(model.ws.gdn_z.addr),
                model.ws.gdn_a.addr,
                model.ws.gdn_b.addr,
                dl.gdn_a_log.addr,
                dl.gdn_dt_bias.addr,
                dl.gdn_norm_w.addr,
                rec_state,
                model.ws.gdn_out.addr,
                m_i32,
                gdn_kh,
                gdn_vh,
                eps,
                gdn_q_scale,
                gate_type,
                None,
                &[],
            )?;
        }
        dl.gdn_out.linear_f16(
            &model.catalog,
            list,
            model.ws.gdn_out.addr,
            model.ws.attn_proj.addr,
            m_i32,
        )?;
    } else {
        let has_gate = dl.gate_w.addr != 0 && gate_type != AttnGateType::None;
        let has_idx = dl.idx_qk_w.addr != 0;
        let k_idx_cache = model.layer_qsa_k_idx_slot(l, slot);
        let page_tbl_vram = model.kv_page_table_addr(slot);
        {
            let kv_dim = (qkv_dim - q_dim) / 2;
            let list = model.runtime.compute()?;
            dispatch_qsa_qkv_gate_idx_arena(
                &model.catalog,
                &mut model.workspace_arena,
                list,
                dl,
                model.ws.norm.addr,
                model.ws.qkv,
                (model.ws.qkv_planar.addr != 0).then_some(model.ws.qkv_planar),
                model.ws.attn_gate.addr,
                model.ws.qsa_idx_qk_f16.addr,
                has_gate,
                has_idx,
                m_i32,
                q_dim,
                kv_dim,
                idx_qk_dim,
                hidden,
            )?;
        }
        let q_idx = dl.qsa_idx as usize;
        let host_migrated = model.host_sparse_kv_slot(slot).is_some_and(|h| h.migrated);
        if host_migrated {
            if m > MAX_VERIFY_M {
                let (kp, ks, vp, vs, pt) = kv_backing_addrs(
                    model.host_sparse_kv_slot(slot),
                    &model.kv_layers,
                    if slot == 0 {
                        &model.d_kv_page_table
                    } else {
                        &model.extra_kv_page_tables[slot - 1]
                    },
                    q_idx,
                );
                let (rope_cos, rope_sin) = model.rope_addrs();
                let list = model.runtime.compute()?;
                xedeek_l0::AttnKernels::new(&model.catalog).qknorm_prope_kvwrite(
                    list,
                    model.ws.qkv.addr,
                    dl.q_norm.opt_addr(),
                    dl.k_norm.opt_addr(),
                    rope_cos,
                    rope_sin,
                    model.ws.q_rot.addr,
                    kp,
                    ks,
                    vp,
                    vs,
                    pt,
                    m_i32,
                    pos_start as i32,
                    None,
                    n_heads,
                    n_kv,
                    eps,
                    None,
                    &[],
                )?;
                if has_idx {
                    let qsa_budget = if model.config.qsa_budget > 0 {
                        model.config.qsa_budget as usize
                    } else {
                        2048
                    };
                    let sparse_budget = qsa_budget.min(model.qsa_vram_cap_tokens).max(1) as i32;
                    qsa_indexer_prep_qk(
                        &model.catalog,
                        list,
                        model.ws.qsa_idx_qk_f16.addr,
                        dl.idx_q_norm.opt_addr(),
                        dl.idx_k_norm.opt_addr(),
                        Some(model.ws.qsa_q_idx.addr),
                        k_idx_cache.opt_addr(),
                        m_i32,
                        pos_start as i32,
                        None,
                        model.config.qsa_compress as i32,
                        eps,
                    )?;
                    qsa_indexer_score_topk(
                        &model.catalog,
                        list,
                        model.ws.qsa_q_idx.addr,
                        k_idx_cache.addr,
                        dl.idx_wt.opt_addr(),
                        model.ws.qsa_scores.addr,
                        model.ws.qsa_indices.addr,
                        Some(model.ws.qsa_count.addr),
                        QsaIndexerLaunchParams {
                            compress: model.config.qsa_compress as i32,
                            budget: sparse_budget,
                            kv_len: (pos_start + m) as i32,
                            ..Default::default()
                        },
                        None,
                    )?;
                }
                let n_base =
                    stage_host_sparse_kv_layer_slot(model, slot, q_idx, pos_start, m, has_idx)?;
                let kv = &model.kv_layers[q_idx];
                let list = model.runtime.compute()?;
                gqa_prefill_256(
                    &model.catalog,
                    list,
                    model.ws.q_rot.addr,
                    has_gate.then_some(model.ws.attn_gate.addr),
                    kv.k_pages.device_addr(),
                    kv.k_scales.device_addr(),
                    kv.v_pages.device_addr(),
                    kv.v_scales.device_addr(),
                    page_tbl_vram,
                    model.ws.attn_out.addr,
                    m_i32,
                    n_base as i32,
                    n_heads,
                    n_kv,
                    gate_type,
                )?;
            } else if slot == 0 && model.kv_pool.is_none() {
                run_host_sparse_qsa_rows(model, dl, model.ws.qsa_idx_qk_f16.addr, pos_start, m, 0)?;
            } else {
                let qkv_u = qkv_dim as usize;
                let q_u = q_dim as usize;
                let idx_u = idx_qk_dim as usize;
                for ti in 0..m {
                    run_host_sparse_qsa_row_slot(
                        model,
                        slot,
                        dl,
                        model.ws.qkv.offset_bytes(ti * qkv_u * 2).addr,
                        model.ws.q_rot.offset_bytes(ti * q_u * 2).addr,
                        has_gate.then_some(model.ws.attn_gate.offset_bytes(ti * q_u * 2).addr),
                        model.ws.attn_out.offset_bytes(ti * q_u * 2).addr,
                        model.ws.qsa_idx_qk_f16.offset_bytes(ti * idx_u * 2).addr,
                        k_idx_cache,
                        pos_start + ti,
                        gate_type,
                    )?;
                }
            }
        } else {
            let kv = &model.kv_layers[q_idx];
            let (kp, ks, vp, vs, pt) = (
                kv.k_pages.device_addr(),
                kv.k_scales.device_addr(),
                kv.v_pages.device_addr(),
                kv.v_scales.device_addr(),
                page_tbl_vram,
            );
            let sparse_budget = sparse_budget_for(model);
            let need_idx_cache = has_idx
                && k_idx_cache.addr != 0
                && model.max_ctx > sparse_budget
                && model.config.qsa_compress > 0;
            let (rope_cos, rope_sin) = model.rope_addrs();
            let list = model.runtime.compute()?;
            if need_idx_cache {
                xedeek_l0::AttnKernels::new(&model.catalog).qknorm_prope_kvwrite_with_idx(
                    list,
                    model.ws.qkv.addr,
                    dl.q_norm.opt_addr(),
                    dl.k_norm.opt_addr(),
                    rope_cos,
                    rope_sin,
                    model.ws.q_rot.addr,
                    kp,
                    ks,
                    vp,
                    vs,
                    pt,
                    model.ws.qsa_idx_qk_f16.addr,
                    dl.idx_q_norm.opt_addr(),
                    dl.idx_k_norm.opt_addr(),
                    None,
                    k_idx_cache.opt_addr(),
                    model.config.qsa_compress as i32,
                    m_i32,
                    pos_start as i32,
                    None,
                    n_heads,
                    n_kv,
                    eps,
                    None,
                    &[],
                )?;
            } else {
                xedeek_l0::AttnKernels::new(&model.catalog).qknorm_prope_kvwrite(
                    list,
                    model.ws.qkv.addr,
                    dl.q_norm.opt_addr(),
                    dl.k_norm.opt_addr(),
                    rope_cos,
                    rope_sin,
                    model.ws.q_rot.addr,
                    kp,
                    ks,
                    vp,
                    vs,
                    pt,
                    m_i32,
                    pos_start as i32,
                    None,
                    n_heads,
                    n_kv,
                    eps,
                    None,
                    &[],
                )?;
            }
            if m > 8 {
                gqa_prefill_256(
                    &model.catalog,
                    list,
                    model.ws.q_rot.addr,
                    has_gate.then_some(model.ws.attn_gate.addr),
                    kp,
                    ks,
                    vp,
                    vs,
                    pt,
                    model.ws.attn_out.addr,
                    m_i32,
                    pos_start as i32,
                    n_heads,
                    n_kv,
                    gate_type,
                )?;
            } else {
                xedeek_l0::AttnKernels::new(&model.catalog).gqa_decode_256(
                    list,
                    model.ws.q_rot.addr,
                    has_gate.then_some(model.ws.attn_gate.addr),
                    kp,
                    ks,
                    vp,
                    vs,
                    pt,
                    model.ws.attn_out.addr,
                    m_i32,
                    pos_start as i32,
                    None,
                    n_heads,
                    n_kv,
                    gate_type,
                    None,
                    &[],
                )?;
            }
        }
        let list = model.runtime.compute()?;
        dl.o_proj.linear_f16(
            &model.catalog,
            list,
            model.ws.attn_out.addr,
            model.ws.attn_proj.addr,
            m_i32,
        )?;
    }

    let list = model.runtime.compute()?;
    let h_usize = hidden as usize;
    if dl.attn_dhc.active {
        hc_block_inject(
            &model.catalog,
            list,
            model.ws.x_hc.addr,
            model.ws.attn_proj.addr,
            model.ws.hc_post.addr,
            model.ws.x_hc.addr,
            hidden,
            m_i32,
            None,
        )?;
    } else {
        for ti in 0..m {
            let xhc_t = model.ws.x_hc.offset_bytes(ti * 4 * h_usize * 2).addr;
            let proj_t = model.ws.attn_proj.offset_bytes(ti * h_usize * 2).addr;
            hc_block_inject(
                &model.catalog,
                list,
                xhc_t,
                proj_t,
                dl.attn_hc_post.addr,
                xhc_t,
                hidden,
                1,
                None,
            )?;
        }
    }

    if dl.mlp_dhc.active {
        run_dynamic_hc_input(
            model,
            &dl.mlp_dhc,
            model.ws.x_hc,
            model.ws.norm,
            Some(model.ws.hc_post.addr),
            m_i32,
        )?;
    } else {
        let list = model.runtime.compute()?;
        for ti in 0..m {
            let xhc_t = model.ws.x_hc.offset_bytes(ti * 4 * h_usize * 2).addr;
            let xin_t = model.ws.x_in.offset_bytes(ti * h_usize * 2).addr;
            hc_input_mix(
                &model.catalog,
                list,
                xhc_t,
                dl.mlp_hc_pre.addr,
                xin_t,
                hidden,
                1,
                Some(dl.mlp_hc_res.addr),
                Some(xhc_t),
            )?;
        }
        xedeek_l0::MiscKernels::new(&model.catalog).rmsnorm(
            list,
            model.ws.x_in.addr,
            dl.mlp_norm.addr,
            model.ws.norm.addr,
            m_i32,
            hidden,
            eps,
            None,
            &[],
        )?;
    }
    Ok(())
}

/// Injects routed MoE + optional shared expert + optional CPU cold residual back into `ws.x_hc`.
pub(crate) fn inject_mlp_hc(
    model: &mut LoadedModel,
    layer: usize,
    m: usize,
    chunk_has_moe: bool,
    y_cpu_add: bool,
    mlp_post: u64,
) -> Result<(), EngineError> {
    let dl = &model.layers[layer];
    let hidden = model.config.hidden_size as usize;
    let has_shared = dl.shared_gu_w.addr != 0;
    let has_sh_gate = dl.shared_gate_w.addr != 0;
    let list = model.runtime.compute()?;
    if dl.mlp_dhc.active {
        let sh_post = has_shared.then_some(if has_sh_gate {
            model.ws.shared_hc_post.addr
        } else {
            mlp_post
        });
        if chunk_has_moe && (has_shared || y_cpu_add) {
            hc_dual_block_inject_with_residual(
                &model.catalog,
                list,
                model.ws.x_hc.addr,
                model.ws.moe_out.addr,
                mlp_post,
                has_shared.then_some(model.ws.shared_out.addr),
                sh_post,
                model.ws.x_hc.addr,
                hidden as i32,
                m as i32,
                y_cpu_add.then_some(model.ws.y_cpu.addr),
            )?;
        } else if chunk_has_moe {
            hc_block_inject(
                &model.catalog,
                list,
                model.ws.x_hc.addr,
                model.ws.moe_out.addr,
                mlp_post,
                model.ws.x_hc.addr,
                hidden as i32,
                m as i32,
                None,
            )?;
        } else if has_shared {
            hc_block_inject(
                &model.catalog,
                list,
                model.ws.x_hc.addr,
                model.ws.shared_out.addr,
                sh_post.unwrap_or(mlp_post),
                model.ws.x_hc.addr,
                hidden as i32,
                m as i32,
                None,
            )?;
        }
    } else {
        for ti in 0..m {
            let xhc_t = model.ws.x_hc.offset_bytes(ti * 4 * hidden * 2).addr;
            let moe_t = model.ws.moe_out.offset_bytes(ti * hidden * 2).addr;
            let sh_t = model.ws.shared_out.offset_bytes(ti * hidden * 2).addr;
            let sh_post_t = if has_sh_gate {
                model.ws.shared_hc_post.offset_bytes(ti * 4 * 4).addr
            } else {
                mlp_post
            };
            let ycpu_t = y_cpu_add.then_some(model.ws.y_cpu.offset_bytes(ti * hidden * 2).addr);
            if chunk_has_moe && (has_shared || y_cpu_add) {
                hc_dual_block_inject_with_residual(
                    &model.catalog,
                    list,
                    xhc_t,
                    moe_t,
                    mlp_post,
                    has_shared.then_some(sh_t),
                    has_shared.then_some(sh_post_t),
                    xhc_t,
                    hidden as i32,
                    1,
                    ycpu_t,
                )?;
            } else if chunk_has_moe {
                hc_block_inject(
                    &model.catalog,
                    list,
                    xhc_t,
                    moe_t,
                    mlp_post,
                    xhc_t,
                    hidden as i32,
                    1,
                    None,
                )?;
            } else if has_shared {
                hc_block_inject(
                    &model.catalog,
                    list,
                    xhc_t,
                    sh_t,
                    sh_post_t,
                    xhc_t,
                    hidden as i32,
                    1,
                    None,
                )?;
            }
        }
    }
    Ok(())
}
