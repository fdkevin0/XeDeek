//! Batched (`M=B`) continuous-batching decode pipeline and batched MoE execution.

use xedeek_core::AttnGateType;
use xedeek_cpu_moe::CpuExpertBatchGroup;

use crate::causal_target::{
    eval_cold_nvfp4_experts_f16, expert_quant_cpu_moe_fmt, ExpertQuant, Nvfp4ColdExpertGroup,
};
use crate::dflash2::kernels::moe_build_batch_hot_meta_dev;
use crate::flash_next::kernels::{
    dispatch_gdn_qkv_z, dispatch_qsa_qkv_gate_idx, gdn_ab_proj_f16, hc_block_inject,
    hc_dual_block_inject_with_residual, hc_input_mix, moe_router_512_topk,
};
use crate::flash_next::model_config_types::MAX_FLASH_NEXT_BATCH_SIZE;
use crate::flash_next::model_types::{LoadedModel, MoeLayerMode};
use crate::flash_next::moe_packs::{
    BATCH_ROUTED_KEFF_OFF, BATCH_ROUTED_WTS_OFF, DEV_HOT_META_GROUP_CNT_OFF,
    DEV_HOT_META_GROUP_PAIRS_OFF, DEV_HOT_META_GROUP_SLOTS_OFF, DEV_HOT_META_GROUP_TOKS_OFF,
    DEV_HOT_META_GROUP_WTS_OFF, DEV_HOT_META_TOK_CNT_OFF, DEV_HOT_META_TOK_PAIRS_OFF,
    GPU_VERIFY_TOPK, MAX_ROUTED_EXPERTS_CAP, SIZEOF_BATCH_ROUTED_PACK,
};
use crate::flash_next::runtime_ops::{
    ensure_kv_backing_for_range_slot, run_dynamic_hc_input, stage_token_embeddings,
};
use crate::flash_next::runtime_ple_lm::{
    begin_ple_prefetch_batch, launch_ple_gpu_batch, run_ple_batch_slots, stage_ple_host_batch,
    PleSlotInput,
};
use crate::flash_next::sparse_qsa::{
    run_host_sparse_qsa_row_slot, run_in_vram_sparse_qsa_row_slot, sparse_budget_for,
};
use crate::lm_head::{dispatch_moe_dn_grouped, dispatch_moe_gu_grouped};
use crate::EngineError;

use super::moe::{launch_shared_expert, maybe_apply_eplb_swap};
use super::{run_layers_m1_slot, DecodeSlotInput};

/// Executes a batched (`M = B, k = 0`) decode step across `1..=max_batch_size` heterogeneous slots,
/// writing Top-64 logits (`[B, 64]`) into `out_topk_vals` and `out_topk_ids`.
///
/// Reuses existing `M = B` batched kernels (`stage_token_embeddings`, `run_ple_batch_slots`,
/// `run_dynamic_hc_input`, `rmsnorm`, `w4a16_linear*`, `gdn_ab_proj_f16`, `hc_block_inject`,
/// GPU Hot-MoE `moe_router_512_topk` / `moe_gate_up_swiglu_grouped` / `moe_down_grouped_accum`,
/// `CpuMoeEngine::eval_cold_experts_batch_f16`, and LM Head `gpu_topk64_logits_f16`) while
/// dispatching single-sequence GDN and QSA state kernels via an async `for bi in 0..B` loop
/// (`m = 1`, USM byte offsets) — zero `.zebin_pack` shader changes.
pub fn forward_batch_decode_slots(
    model: &mut LoadedModel,
    slots: &[DecodeSlotInput],
    out_topk_vals: &mut [f32],
    out_topk_ids: &mut [i32],
) -> Result<(), EngineError> {
    let b = slots.len();
    if b == 0 || b > model.max_batch_size {
        return Err(EngineError::Runtime(format!(
            "forward_batch_decode_slots invalid batch size {b} (max_batch_size={})",
            model.max_batch_size
        )));
    }
    if out_topk_vals.len() < b * GPU_VERIFY_TOPK || out_topk_ids.len() < b * GPU_VERIFY_TOPK {
        return Err(EngineError::Runtime(
            "forward_batch_decode_slots output TopK64 slice too small".into(),
        ));
    }
    if model.batch_scratch.is_none() {
        return Err(EngineError::Runtime(
            "forward_batch_decode_slots requires model loaded with max_batch_size > 1".into(),
        ));
    }

    let vocab_max = model.config.vocab_size.saturating_sub(1) as i32;
    let mut clamped_toks = Vec::with_capacity(b);
    let mut ple_inputs = Vec::with_capacity(b);
    let mut max_pos = 0usize;
    for inp in slots {
        if inp.slot_id >= model.max_batch_size {
            return Err(EngineError::Runtime(format!(
                "forward_batch_decode_slots slot_id={} >= max_batch_size={}",
                inp.slot_id, model.max_batch_size
            )));
        }
        ensure_kv_backing_for_range_slot(model, inp.slot_id, inp.pos, 1)?;
        let tok = inp.tok_id.clamp(0, vocab_max);
        clamped_toks.push(tok);
        ple_inputs.push(PleSlotInput {
            slot_id: inp.slot_id,
            tok_id: tok,
            pos: inp.pos,
        });
        max_pos = max_pos.max(inp.pos);
    }

    model.ensure_mrope_pos(max_pos + 1)?;
    model
        .step_tracker
        .record_gpu_pass(&model.step_bytes, max_pos);
    stage_token_embeddings(model, &clamped_toks, usize::MAX)?;

    let b_i32 = b as i32;
    let hidden = model.config.hidden_size as usize;
    let hidden_i32 = hidden as i32;
    let eps = model.config.rms_norm_eps;

    if b == 1 {
        // Single active slot in continuous-batching mode: reuse the specialized M=1 layer path
        // (hot single-token MoE kernels instead of grouped multi-batch MoE).
        run_layers_m1_slot(
            model,
            slots[0].slot_id,
            clamped_toks[0],
            slots[0].pos,
            true,
            false,
        )?;
    } else {
        let layers = std::sync::Arc::clone(&model.layers);
        let n_layers = layers.len();
        let q_dim = model.config.q_dim() as usize;
        let qkv_dim = model.config.qkv_dim() as usize;
        let n_heads = model.config.num_attention_heads as i32;
        let n_kv = model.config.num_key_value_heads as i32;
        let gdn_qkv_dim = model.config.gdn_qkv_dim() as usize;
        let gdn_v_dim = model.config.gdn_v_dim() as usize;
        let gdn_kh = model.config.gdn_num_k_heads as i32;
        let gdn_vh = model.config.gdn_num_v_heads as usize;
        let gdn_q_scale = 1.0f32 / (model.config.gdn_head_dim as f32).sqrt();
        let gate_type = model.config.attn_gate_type;
        let gdn_gate_type = model.config.effective_gdn_gate_type();
        let idx_qk_dim =
            ((model.config.qsa_indexer_heads + 1) * model.config.qsa_indexer_head_dim) as usize;
        let ple_layer = model.config.ple_layer as usize;
        let ple_overlap = ple_layer >= 1
            && ple_layer < n_layers
            && model.ple.is_real()
            && layers[ple_layer].attn_dhc.active;
        let sparse_budget = sparse_budget_for(model);
        let mut promo_ev_pending = false;
        if ple_overlap {
            begin_ple_prefetch_batch(model, &ple_inputs)?;
        }

        for l in 0..n_layers {
            let dl = &layers[l];
            let is_ple = l == ple_layer;
            if model.ple.is_real() && dl.attn_dhc.active && is_ple {
                if ple_overlap {
                    launch_ple_gpu_batch(model, &ple_inputs)?;
                } else {
                    run_ple_batch_slots(model, &ple_inputs)?;
                }
            }

            // Attention HC / DHC + RMSNorm (batched M = B)
            if dl.attn_dhc.active {
                run_dynamic_hc_input(
                    model,
                    &dl.attn_dhc,
                    model.ws.x_hc,
                    model.ws.norm,
                    Some(model.ws.hc_post.addr),
                    b_i32,
                )?;
            } else {
                let list = model.runtime.compute()?;
                for bi in 0..b {
                    let xhc_b = model.ws.x_hc.offset_bytes(bi * 4 * hidden * 2).addr;
                    let xin_b = model.ws.x_in.offset_bytes(bi * hidden * 2).addr;
                    hc_input_mix(
                        &model.catalog,
                        list,
                        xhc_b,
                        dl.attn_hc_pre.addr,
                        xin_b,
                        hidden_i32,
                        1,
                        Some(dl.attn_hc_res.addr),
                        Some(xhc_b),
                    )?;
                }
                let list = model.runtime.compute()?;
                xedeek_l0::MiscKernels::new(&model.catalog).rmsnorm(
                    list,
                    model.ws.x_in.addr,
                    dl.attn_norm.addr,
                    model.ws.norm.addr,
                    b_i32,
                    hidden_i32,
                    eps,
                    None,
                    &[],
                )?;
            }

            if dl.is_gdn {
                let has_z = dl.gdn_z_w.addr != 0 && gdn_gate_type != AttnGateType::None;
                let mut conv_states = [0u64; MAX_FLASH_NEXT_BATCH_SIZE];
                let mut rec_states = [0u64; MAX_FLASH_NEXT_BATCH_SIZE];
                for (bi, inp) in slots.iter().enumerate() {
                    conv_states[bi] = model.layer_gdn_conv_slot(l, inp.slot_id).addr;
                    rec_states[bi] = model.layer_gdn_rec_addr(l, inp.slot_id);
                }
                let list = model.runtime.compute()?;
                // Batched M = B input projections
                dispatch_gdn_qkv_z(
                    &model.catalog,
                    list,
                    dl,
                    model.ws.norm.addr,
                    model.ws.gdn_qkv.addr,
                    gdn_qkv_dim as i32,
                    model.ws.gdn_z.addr,
                    gdn_v_dim as i32,
                    has_z,
                    b_i32,
                    hidden_i32,
                )?;
                gdn_ab_proj_f16(
                    &model.catalog,
                    list,
                    model.ws.norm.addr,
                    dl.gdn_a_w.addr,
                    dl.gdn_b_w.addr,
                    model.ws.gdn_a.addr,
                    model.ws.gdn_b.addr,
                    gdn_vh as i32,
                    hidden_i32,
                    b_i32,
                )?;
                // Per-slot async ImmediateList loop (m = 1, USM byte offsets)
                for (bi, inp) in slots.iter().enumerate() {
                    let qkv_bi = model.ws.gdn_qkv.offset_bytes(bi * gdn_qkv_dim * 2).addr;
                    let qkv_conv_bi = model
                        .ws
                        .gdn_qkv_conv
                        .offset_bytes(bi * gdn_qkv_dim * 2)
                        .addr;
                    let z_bi =
                        has_z.then_some(model.ws.gdn_z.offset_bytes(bi * gdn_v_dim * 2).addr);
                    let a_bi = model.ws.gdn_a.offset_bytes(bi * gdn_vh * 2).addr;
                    let b_bi = model.ws.gdn_b.offset_bytes(bi * gdn_vh * 2).addr;
                    let out_bi = model.ws.gdn_out.offset_bytes(bi * gdn_v_dim * 2).addr;
                    xedeek_l0::GdnKernels::new(&model.catalog).gdn_conv1d_silu(
                        list,
                        qkv_bi,
                        dl.gdn_conv_w.addr,
                        None,
                        conv_states[bi],
                        qkv_conv_bi,
                        1,
                        gdn_qkv_dim as i32,
                        inp.pos as i32,
                        None,
                        None,
                        &[],
                    )?;
                    xedeek_l0::GdnKernels::new(&model.catalog).gdn_recurrent_step(
                        list,
                        qkv_conv_bi,
                        z_bi,
                        a_bi,
                        b_bi,
                        dl.gdn_a_log.addr,
                        dl.gdn_dt_bias.addr,
                        dl.gdn_norm_w.addr,
                        rec_states[bi],
                        out_bi,
                        1,
                        gdn_kh,
                        gdn_vh as i32,
                        eps,
                        gdn_q_scale,
                        gdn_gate_type,
                        None,
                        &[],
                    )?;
                }
                // Batched M = B output projection
                dl.gdn_out.linear_f16(
                    &model.catalog,
                    list,
                    model.ws.gdn_out.addr,
                    model.ws.attn_proj.addr,
                    b_i32,
                )?;
            } else {
                let has_gate = dl.gate_w.addr != 0 && gate_type != AttnGateType::None;
                let has_idx = dl.idx_qk_w.addr != 0;
                // Batched M = B QKV (+ gate + indexer QK) projection
                {
                    let kv_dim = ((qkv_dim - q_dim) / 2) as i32;
                    let list = model.runtime.compute()?;
                    dispatch_qsa_qkv_gate_idx(
                        &model.catalog,
                        list,
                        dl,
                        model.ws.norm.addr,
                        model.ws.qkv.addr,
                        model.ws.attn_gate.addr,
                        model.ws.qsa_idx_qk_f16.addr,
                        has_gate,
                        has_idx,
                        b_i32,
                        q_dim as i32,
                        kv_dim,
                        idx_qk_dim as i32,
                        hidden_i32,
                    )?;
                }
                // Per-slot async ImmediateList loop (m = 1, USM byte offsets)
                let q_idx = dl.qsa_idx as usize;
                for (bi, inp) in slots.iter().enumerate() {
                    let qkv_bi = model.ws.qkv.offset_bytes(bi * qkv_dim * 2).addr;
                    let q_rot_bi = model.ws.q_rot.offset_bytes(bi * q_dim * 2).addr;
                    let gate_bi =
                        has_gate.then_some(model.ws.attn_gate.offset_bytes(bi * q_dim * 2).addr);
                    let attn_out_bi = model.ws.attn_out.offset_bytes(bi * q_dim * 2).addr;
                    let idx_qk_bi = model
                        .ws
                        .qsa_idx_qk_f16
                        .offset_bytes(bi * idx_qk_dim * 2)
                        .addr;
                    let k_idx_cache = model.layer_qsa_k_idx_slot(l, inp.slot_id);
                    let host_migrated = model
                        .host_sparse_kv_slot(inp.slot_id)
                        .is_some_and(|h| h.migrated);
                    if host_migrated {
                        run_host_sparse_qsa_row_slot(
                            model,
                            inp.slot_id,
                            dl,
                            qkv_bi,
                            q_rot_bi,
                            gate_bi,
                            attn_out_bi,
                            idx_qk_bi,
                            k_idx_cache,
                            inp.pos,
                            gate_type,
                        )?;
                    } else if has_idx && k_idx_cache.addr != 0 && inp.pos >= sparse_budget {
                        run_in_vram_sparse_qsa_row_slot(
                            model,
                            inp.slot_id,
                            dl,
                            qkv_bi,
                            q_rot_bi,
                            gate_bi,
                            attn_out_bi,
                            idx_qk_bi,
                            k_idx_cache,
                            inp.pos,
                            gate_type,
                        )?;
                    } else {
                        let page_tbl = model.kv_page_table_addr(inp.slot_id);
                        let kv_buf = &model.kv_layers[q_idx];
                        let (kp, ks, vp, vs) = (
                            kv_buf.k_pages.device_addr(),
                            kv_buf.k_scales.device_addr(),
                            kv_buf.v_pages.device_addr(),
                            kv_buf.v_scales.device_addr(),
                        );
                        let (rope_cos, rope_sin) = model.rope_addrs();
                        let list = model.runtime.compute()?;
                        let need_idx_cache = has_idx
                            && k_idx_cache.addr != 0
                            && model.max_ctx > sparse_budget
                            && model.config.qsa_compress > 0;
                        if need_idx_cache {
                            xedeek_l0::AttnKernels::new(&model.catalog)
                                .qknorm_prope_kvwrite_with_idx(
                                    list,
                                    qkv_bi,
                                    dl.q_norm.opt_addr(),
                                    dl.k_norm.opt_addr(),
                                    rope_cos,
                                    rope_sin,
                                    q_rot_bi,
                                    kp,
                                    ks,
                                    vp,
                                    vs,
                                    page_tbl,
                                    idx_qk_bi,
                                    dl.idx_q_norm.opt_addr(),
                                    dl.idx_k_norm.opt_addr(),
                                    None,
                                    k_idx_cache.opt_addr(),
                                    model.config.qsa_compress as i32,
                                    1,
                                    inp.pos as i32,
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
                                qkv_bi,
                                dl.q_norm.opt_addr(),
                                dl.k_norm.opt_addr(),
                                rope_cos,
                                rope_sin,
                                q_rot_bi,
                                kp,
                                ks,
                                vp,
                                vs,
                                page_tbl,
                                1,
                                inp.pos as i32,
                                None,
                                n_heads,
                                n_kv,
                                eps,
                                None,
                                &[],
                            )?;
                        }
                        xedeek_l0::AttnKernels::new(&model.catalog).gqa_decode_256_split(
                            list,
                            q_rot_bi,
                            gate_bi,
                            kp,
                            ks,
                            vp,
                            vs,
                            page_tbl,
                            model.ws.gqa_split_scratch.addr,
                            attn_out_bi,
                            1,
                            inp.pos as i32,
                            None,
                            n_heads,
                            n_kv,
                            gate_type,
                            None,
                            None,
                            &[],
                        )?;
                    }
                }
                // Batched M = B O-projection
                let list = model.runtime.compute()?;
                dl.o_proj.linear_f16(
                    &model.catalog,
                    list,
                    model.ws.attn_out.addr,
                    model.ws.attn_proj.addr,
                    b_i32,
                )?;
            }

            // Attention block inject (batched M = B)
            {
                let list = model.runtime.compute()?;
                if dl.attn_dhc.active {
                    hc_block_inject(
                        &model.catalog,
                        list,
                        model.ws.x_hc.addr,
                        model.ws.attn_proj.addr,
                        model.ws.hc_post.addr,
                        model.ws.x_hc.addr,
                        hidden_i32,
                        b_i32,
                        None,
                    )?;
                } else {
                    for bi in 0..b {
                        let xhc_b = model.ws.x_hc.offset_bytes(bi * 4 * hidden * 2).addr;
                        let ap_b = model.ws.attn_proj.offset_bytes(bi * hidden * 2).addr;
                        hc_block_inject(
                            &model.catalog,
                            list,
                            xhc_b,
                            ap_b,
                            dl.attn_hc_post.addr,
                            xhc_b,
                            hidden_i32,
                            1,
                            None,
                        )?;
                    }
                }
            }

            // MLP HC / DHC + RMSNorm (batched M = B)
            if dl.mlp_dhc.active {
                run_dynamic_hc_input(
                    model,
                    &dl.mlp_dhc,
                    model.ws.x_hc,
                    model.ws.norm,
                    Some(model.ws.hc_post.addr),
                    b_i32,
                )?;
            } else {
                let list = model.runtime.compute()?;
                for bi in 0..b {
                    let xhc_b = model.ws.x_hc.offset_bytes(bi * 4 * hidden * 2).addr;
                    let xin_b = model.ws.x_in.offset_bytes(bi * hidden * 2).addr;
                    hc_input_mix(
                        &model.catalog,
                        list,
                        xhc_b,
                        dl.mlp_hc_pre.addr,
                        xin_b,
                        hidden_i32,
                        1,
                        Some(dl.mlp_hc_res.addr),
                        Some(xhc_b),
                    )?;
                }
                xedeek_l0::MiscKernels::new(&model.catalog).rmsnorm(
                    list,
                    model.ws.x_in.addr,
                    dl.mlp_norm.addr,
                    model.ws.norm.addr,
                    b_i32,
                    hidden_i32,
                    eps,
                    None,
                    &[],
                )?;
            }

            // Batched M = B MoE (GPU Hot-MoE + CPU Cold-MoE)
            run_moe_batch_slots(model, l, b, &mut promo_ev_pending)?;
            if l == 0 && ple_overlap {
                stage_ple_host_batch(model, &ple_inputs)?;
            }
        }
    }

    // Update per-slot 2-token PLE history
    for (bi, inp) in slots.iter().enumerate() {
        let prev1 = if inp.pos >= 1 {
            model.tok_hist_slot(inp.slot_id)[1]
        } else {
            0
        };
        model.set_tok_hist_slot(inp.slot_id, [prev1, clamped_toks[bi]]);
    }

    // Final 4-stream collapse -> FinalNorm -> Batched M = B LM Head -> GPU TopK64
    let t_lm = std::time::Instant::now();
    if model.final_dhc.active {
        let dhc = model.final_dhc;
        run_dynamic_hc_input(model, &dhc, model.ws.x_hc, model.ws.norm, None, b_i32)?;
    } else {
        let list = model.runtime.compute()?;
        for bi in 0..b {
            let xhc_b = model.ws.x_hc.offset_bytes(bi * 4 * hidden * 2).addr;
            let xin_b = model.ws.x_in.offset_bytes(bi * hidden * 2).addr;
            hc_input_mix(
                &model.catalog,
                list,
                xhc_b,
                model.mean_hc_weights.addr,
                xin_b,
                hidden_i32,
                1,
                None,
                None,
            )?;
        }
        xedeek_l0::MiscKernels::new(&model.catalog).rmsnorm(
            list,
            model.ws.x_in.addr,
            model.final_norm.addr,
            model.ws.norm.addr,
            b_i32,
            hidden_i32,
            eps,
            None,
            &[],
        )?;
    }

    let vocab = model.config.active_lm_head_vocab as i32;
    let n_bytes = b * GPU_VERIFY_TOPK * 4;
    {
        let bs = model
            .batch_scratch
            .as_mut()
            .ok_or_else(|| EngineError::Runtime("batch_scratch not initialized".into()))?;
        let list = model.runtime.compute()?;
        model.lm_head.linear_f16(
            &model.catalog,
            list,
            model.ws.norm.addr,
            model.ws.logits_f16.addr,
            b_i32,
        )?;
        xedeek_l0::MiscKernels::new(&model.catalog).gpu_topk64_logits_f16(
            list,
            model.ws.logits_f16.addr,
            model.ws.argmax_vals.addr,
            model.ws.argmax_idxs.addr,
            b_i32,
            vocab,
            None,
            &[],
        )?;
        model.ws.argmax_vals.copy_d2h(
            &model.workspace_arena,
            list,
            &mut bs.h_topk_vals,
            0,
            n_bytes,
            None,
            &[],
        )?;
        model.ws.argmax_idxs.copy_d2h(
            &model.workspace_arena,
            list,
            &mut bs.h_topk_ids,
            0,
            n_bytes,
            None,
            &[],
        )?;
        list.synchronize()?;
        for (i, c) in bs.h_topk_vals.as_bytes()[..n_bytes]
            .as_chunks::<4>()
            .0
            .iter()
            .enumerate()
        {
            out_topk_vals[i] = f32::from_le_bytes(*c);
        }
        for (i, c) in bs.h_topk_ids.as_bytes()[..n_bytes]
            .as_chunks::<4>()
            .0
            .iter()
            .enumerate()
        {
            out_topk_ids[i] = i32::from_le_bytes(*c);
        }
    }
    model.step_tracker.record_lm_head(t_lm.elapsed());
    Ok(())
}

fn launch_moe_batch_router(
    model: &mut LoadedModel,
    layer: usize,
    b: usize,
    pack_addr: u64,
) -> Result<(), EngineError> {
    let dl = &model.layers[layer];
    let hidden = model.config.hidden_size as i32;
    let top_k = model.config.num_experts_per_tok as i32;
    let num_e = model.config.num_experts as i32;
    let has_shared = dl.shared_gu_w.addr != 0;
    let mlp_dhc_active = dl.mlp_dhc.active;
    let mlp_post = if mlp_dhc_active {
        model.ws.hc_post.addr
    } else {
        dl.mlp_hc_post.addr
    };
    let (wts_addr, keff_addr) = (
        pack_addr + BATCH_ROUTED_WTS_OFF as u64,
        pack_addr + BATCH_ROUTED_KEFF_OFF as u64,
    );

    let list = model.runtime.compute()?;
    moe_router_512_topk(
        &model.catalog,
        list,
        model.ws.norm.addr,
        dl.router_w.addr,
        dl.router_bias.opt_addr(),
        model.ws.router_logits.addr,
        pack_addr,
        wts_addr,
        Some(keff_addr),
        num_e,
        hidden,
        top_k,
        model.config.router_use_sigmoid,
        model.config.norm_topk_prob,
        model.config.route_scale,
        1.0,
        top_k,
        dl.shared_gate_w.opt_addr(),
        Some(mlp_post),
        has_shared.then_some(model.ws.shared_hc_post.addr),
        b as i32,
        !mlp_dhc_active,
    )?;
    Ok(())
}

fn launch_moe_batch_hot_experts(
    model: &mut LoadedModel,
    layer: usize,
    b: usize,
    pack_addr: u64,
    dm_addr: u64,
) -> Result<(), EngineError> {
    let dl = &model.layers[layer];
    let hidden = model.config.hidden_size as i32;
    let inter = model.config.moe_intermediate_size as i32;
    let top_k = model.config.num_experts_per_tok as usize;
    let num_e = model.config.num_experts as usize;
    let (wts_addr, keff_addr) = (
        pack_addr + BATCH_ROUTED_WTS_OFF as u64,
        pack_addr + BATCH_ROUTED_KEFF_OFF as u64,
    );
    let d_slot_row = model.d_slot_table.device_addr() + ((layer * num_e * 2) as u64);
    let n_grp = (b * top_k) as i32;

    let list = model.runtime.compute()?;
    moe_build_batch_hot_meta_dev(
        &model.catalog,
        list,
        pack_addr,
        wts_addr,
        Some(keff_addr),
        d_slot_row,
        dm_addr,
        b as i32,
        top_k as i32,
    )?;
    dispatch_moe_gu_grouped(
        &model.catalog,
        list,
        model.gu_quant,
        model.ws.norm.addr,
        dl.hot_gu_qw.addr,
        dl.hot_gu_sc.addr,
        dl.hot_gu_gs.addr,
        dm_addr + DEV_HOT_META_GROUP_SLOTS_OFF as u64,
        dm_addr + DEV_HOT_META_GROUP_CNT_OFF as u64,
        dm_addr + DEV_HOT_META_GROUP_TOKS_OFF as u64,
        dm_addr + DEV_HOT_META_GROUP_PAIRS_OFF as u64,
        model.ws.moe_mid.addr,
        n_grp,
        inter,
        hidden,
        model.config.swiglu_gate_cap,
        model.config.swiglu_up_cap,
    )?;
    dispatch_moe_dn_grouped(
        &model.catalog,
        list,
        model.dn_quant,
        model.ws.moe_mid.addr,
        dl.hot_dn_qw.addr,
        dl.hot_dn_sc.addr,
        dl.hot_dn_gs.addr,
        dm_addr + DEV_HOT_META_GROUP_SLOTS_OFF as u64,
        dm_addr + DEV_HOT_META_GROUP_CNT_OFF as u64,
        dm_addr + DEV_HOT_META_GROUP_PAIRS_OFF as u64,
        dm_addr + DEV_HOT_META_GROUP_WTS_OFF as u64,
        dm_addr + DEV_HOT_META_TOK_CNT_OFF as u64,
        dm_addr + DEV_HOT_META_TOK_PAIRS_OFF as u64,
        model.ws.moe_pair_out.addr,
        model.ws.moe_out.addr,
        b as i32,
        top_k as i32,
        n_grp,
        hidden,
        inter,
        None,
    )?;
    Ok(())
}

fn inject_moe_batch_residual(
    model: &mut LoadedModel,
    layer: usize,
    b: usize,
    gpu_wrote_moe_out: bool,
    has_cold: bool,
) -> Result<(), EngineError> {
    let dl = &model.layers[layer];
    let hidden = model.config.hidden_size as usize;
    let has_shared = dl.shared_gu_w.addr != 0;
    let has_sh_gate = dl.shared_gate_w.addr != 0;
    let mlp_dhc_active = dl.mlp_dhc.active;
    let mlp_post = if mlp_dhc_active {
        model.ws.hc_post.addr
    } else {
        dl.mlp_hc_post.addr
    };

    let list = model.runtime.compute()?;
    let y_add = (gpu_wrote_moe_out && has_cold).then_some(model.ws.y_cpu.addr);
    let moe_active = gpu_wrote_moe_out || has_cold;
    let sh_post = has_shared.then_some(if has_sh_gate {
        model.ws.shared_hc_post.addr
    } else {
        mlp_post
    });
    let count = if mlp_dhc_active { 1 } else { b };
    for bi in 0..count {
        let batch_n = if mlp_dhc_active { b as i32 } else { 1 };
        let xhc_b = model.ws.x_hc.offset_bytes(bi * 4 * hidden * 2).addr;
        let moe_b = model.ws.moe_out.offset_bytes(bi * hidden * 2).addr;
        let sh_b = has_shared.then_some(model.ws.shared_out.offset_bytes(bi * hidden * 2).addr);
        let sh_p = if mlp_dhc_active {
            sh_post
        } else {
            has_shared.then_some(if has_sh_gate {
                model.ws.shared_hc_post.offset_bytes(bi * 16).addr
            } else {
                mlp_post
            })
        };
        let y_b = y_add.map(|base| base + (bi * hidden * 2) as u64);
        if moe_active && (has_shared || y_b.is_some()) {
            hc_dual_block_inject_with_residual(
                &model.catalog,
                list,
                xhc_b,
                moe_b,
                mlp_post,
                sh_b,
                sh_p,
                xhc_b,
                hidden as i32,
                batch_n,
                y_b,
            )?;
        } else if moe_active {
            hc_block_inject(
                &model.catalog,
                list,
                xhc_b,
                moe_b,
                mlp_post,
                xhc_b,
                hidden as i32,
                batch_n,
                None,
            )?;
        } else if let (Some(so), Some(sp)) = (sh_b, sh_p) {
            hc_block_inject(
                &model.catalog,
                list,
                xhc_b,
                so,
                sp,
                xhc_b,
                hidden as i32,
                batch_n,
                None,
            )?;
        }
    }
    Ok(())
}

fn run_moe_batch_slots(
    model: &mut LoadedModel,
    layer: usize,
    b: usize,
    promo_ev_pending: &mut bool,
) -> Result<(), EngineError> {
    let lcap = model.layer_hot_caps[layer] as usize;
    match MoeLayerMode::for_layer(lcap, model.config.num_experts as usize) {
        MoeLayerMode::ResidentGpu => run_moe_batch_resident(model, layer, b),
        MoeLayerMode::HybridOffload => run_moe_batch_hybrid(model, layer, b, promo_ev_pending),
    }
}

fn run_moe_batch_resident(
    model: &mut LoadedModel,
    layer: usize,
    b: usize,
) -> Result<(), EngineError> {
    let top_k = model.config.num_experts_per_tok as usize;
    let num_e = model.config.num_experts as usize;
    let (pack_addr, dm_addr) = {
        let bs = model
            .batch_scratch
            .as_ref()
            .ok_or_else(|| EngineError::Runtime("batch_scratch not initialized".into()))?;
        (
            bs.d_batch_routed_pack.device_addr(),
            bs.d_dev_hot_batch_meta.device_addr(),
        )
    };

    launch_moe_batch_router(model, layer, b, pack_addr)?;
    launch_shared_expert(model, layer, b as i32, false, false)?;
    launch_moe_batch_hot_experts(model, layer, b, pack_addr, dm_addr)?;

    model.step_tracker.record_moe_step(
        true,
        true,
        (b * top_k).min(num_e) as u64,
        0,
        0,
        model.step_bytes.expert_bytes,
    );
    inject_moe_batch_residual(model, layer, b, true, false)
}

fn run_moe_batch_hybrid(
    model: &mut LoadedModel,
    layer: usize,
    b: usize,
    promo_ev_pending: &mut bool,
) -> Result<(), EngineError> {
    let hidden = model.config.hidden_size as usize;
    let inter = model.config.moe_intermediate_size as usize;
    let top_k = model.config.num_experts_per_tok as usize;
    let num_e = model.config.num_experts as usize;
    let lcap = model.layer_hot_caps[layer];
    let has_shared = model.layers[layer].shared_gu_w.addr != 0;

    let (pack_addr, dm_addr) = {
        let bs = model
            .batch_scratch
            .as_ref()
            .ok_or_else(|| EngineError::Runtime("batch_scratch not initialized".into()))?;
        (
            bs.d_batch_routed_pack.device_addr(),
            bs.d_dev_hot_batch_meta.device_addr(),
        )
    };

    launch_moe_batch_router(model, layer, b, pack_addr)?;
    {
        let bs = model
            .batch_scratch
            .as_mut()
            .ok_or_else(|| EngineError::Runtime("batch_scratch not initialized".into()))?;
        let list = model.runtime.compute()?;
        model.ev_route.reset()?;
        model.ws.norm.copy_d2h(
            &model.workspace_arena,
            list,
            &mut model.h_x_norm,
            0,
            b * hidden * 2,
            None,
            &[],
        )?;
        list.copy_d2h(
            &mut bs.h_batch_routed_pack,
            &bs.d_batch_routed_pack,
            SIZEOF_BATCH_ROUTED_PACK,
            Some(&model.ev_route),
            &[],
        )?;
    }
    launch_shared_expert(model, layer, b as i32, false, false)?;
    if lcap > 0 {
        model.ev_hot_moe.reset()?;
        launch_moe_batch_hot_experts(model, layer, b, pack_addr, dm_addr)?;
        model
            .runtime
            .compute()?
            .barrier(Some(&model.ev_hot_moe), &[])?;
    }

    let t_rw = std::time::Instant::now();
    model
        .ev_route
        .wait_bounded_spin_us(xedeek_l0::event::ROUTE_SPIN_BUDGET_US)?;
    model.step_tracker.record_route_wait(t_rw.elapsed());

    const MAX_COLD_GROUPS: usize = MAX_FLASH_NEXT_BATCH_SIZE * MAX_ROUTED_EXPERTS_CAP;
    if model.moe_scratch.cold_tok_ids.len() < MAX_COLD_GROUPS * 8 {
        model
            .moe_scratch
            .cold_tok_ids
            .resize(MAX_COLD_GROUPS * 8, 0);
        model.moe_scratch.cold_wts.resize(MAX_COLD_GROUPS * 8, 0.0);
    }
    let (mut cold_eids, mut cold_cnts, mut n_cold) =
        ([0usize; MAX_COLD_GROUPS], [0usize; MAX_COLD_GROUPS], 0usize);
    let mut hot_seen_stack = [0u64; 8];
    let mut hot_seen_heap = if num_e > 512 {
        vec![0u64; num_e.div_ceil(64)]
    } else {
        Vec::new()
    };
    let hot_seen: &mut [u64] = if num_e > 512 {
        &mut hot_seen_heap
    } else {
        &mut hot_seen_stack
    };
    let (mut hot_unique, mut cold_visits) = (0u64, 0u64);
    let mut flat_ids = Vec::with_capacity(b * top_k);

    {
        let bs = model
            .batch_scratch
            .as_ref()
            .ok_or_else(|| EngineError::Runtime("batch_scratch not initialized".into()))?;
        let rp = bs.h_batch_routed_pack.as_bytes();
        let ids_all: &[i32] = bytemuck::cast_slice(&rp[..BATCH_ROUTED_WTS_OFF]);
        let wts_all: &[f32] =
            bytemuck::cast_slice(&rp[BATCH_ROUTED_WTS_OFF..BATCH_ROUTED_KEFF_OFF]);
        let keff_all: &[i32] =
            bytemuck::cast_slice(&rp[BATCH_ROUTED_KEFF_OFF..SIZEOF_BATCH_ROUTED_PACK]);
        for (t, &keff_raw) in keff_all.iter().enumerate().take(b) {
            let k_eff = (keff_raw.max(0) as usize)
                .min(top_k)
                .min(MAX_ROUTED_EXPERTS_CAP);
            let row = t * top_k;
            for j in 0..top_k {
                let eid = if j < k_eff { ids_all[row + j] } else { -1 };
                flat_ids.push(eid);
                if eid >= 0 && (eid as usize) < num_e {
                    let eu = eid as usize;
                    if model.residency.slot_of(layer as u32, eid as u32)? < 0 {
                        cold_visits += 1;
                        let pos = cold_eids[..n_cold]
                            .iter()
                            .position(|&e| e == eu)
                            .unwrap_or_else(|| {
                                let idx = n_cold;
                                cold_eids[idx] = eu;
                                cold_cnts[idx] = 0;
                                n_cold += 1;
                                idx
                            });
                        let c = cold_cnts[pos];
                        if c < 8 {
                            model.moe_scratch.cold_tok_ids[pos * 8 + c] = t;
                            model.moe_scratch.cold_wts[pos * 8 + c] = wts_all[row + j];
                            cold_cnts[pos] = c + 1;
                        }
                    } else {
                        let mask = 1u64 << (eu & 63);
                        if let Some(slot) = hot_seen.get_mut(eu >> 6) {
                            if (*slot & mask) == 0 {
                                *slot |= mask;
                                hot_unique += 1;
                            }
                        }
                    }
                }
            }
        }
    }
    model
        .residency
        .record_decode_round(layer as u32, &flat_ids, b, top_k)?;

    let has_cold = n_cold > 0;
    model.step_tracker.record_moe_step(
        true,
        true,
        hot_unique,
        n_cold as u64,
        cold_visits,
        model.step_bytes.expert_bytes,
    );
    if has_cold {
        let x_u16: &[u16] = bytemuck::cast_slice(&model.h_x_norm.as_bytes()[..b * hidden * 2]);
        let y_u16: &mut [u16] =
            bytemuck::cast_slice_mut(&mut model.h_y_cpu.as_bytes_mut()[..b * hidden * 2]);
        let t_cold = std::time::Instant::now();
        if model.gu_quant == ExpertQuant::Nvfp4G16 && model.dn_quant == ExpertQuant::Nvfp4G16 {
            let gu_gs = &model.layer_experts_gu_gs[layer];
            let dn_gs = &model.layer_experts_dn_gs[layer];
            let mut groups = Vec::with_capacity(n_cold);
            for g in 0..n_cold {
                let eu = cold_eids[g];
                let cnt = cold_cnts[g].min(8);
                let expert = model.host_layers[layer].view_nvfp4(
                    eu,
                    model.gu_qw_u32,
                    model.gu_sc_bytes,
                    model.dn_qw_u32,
                    model.dn_sc_bytes,
                    gu_gs[2 * eu],
                    gu_gs[2 * eu + 1],
                    dn_gs[eu],
                )?;
                groups.push(Nvfp4ColdExpertGroup {
                    expert,
                    token_indices: &model.moe_scratch.cold_tok_ids[g * 8..g * 8 + cnt],
                    route_weights: &model.moe_scratch.cold_wts[g * 8..g * 8 + cnt],
                });
            }
            eval_cold_nvfp4_experts_f16(
                x_u16,
                b,
                &groups,
                hidden,
                inter,
                model.config.swiglu_gate_cap,
                model.config.swiglu_up_cap,
                y_u16,
            )?;
        } else if let (Some(gf), Some(df)) = (
            expert_quant_cpu_moe_fmt(model.gu_quant),
            expert_quant_cpu_moe_fmt(model.dn_quant),
        ) {
            let mut groups = Vec::with_capacity(n_cold);
            for g in 0..n_cold {
                let view = model.host_layers[layer].view(
                    cold_eids[g],
                    model.gu_qw_u32,
                    model.gu_sc_bytes / 2,
                    model.dn_qw_u32,
                    model.dn_sc_bytes / 2,
                )?;
                let mut token_indices = [0usize; 8];
                let mut route_weights = [0.0f32; 8];
                let cnt = cold_cnts[g].min(8);
                token_indices[..cnt]
                    .copy_from_slice(&model.moe_scratch.cold_tok_ids[g * 8..g * 8 + cnt]);
                route_weights[..cnt]
                    .copy_from_slice(&model.moe_scratch.cold_wts[g * 8..g * 8 + cnt]);
                groups.push(CpuExpertBatchGroup {
                    expert: view,
                    num_tokens: cnt,
                    token_indices,
                    route_weights,
                });
            }
            model
                .cpu_engine
                .eval_cold_experts_batch_f16(gf, df, x_u16, b, &groups, hidden, inter, y_u16)?;
        } else {
            return Err(EngineError::Runtime(format!(
                "unsupported mixed NVFP4/non-NVFP4 CPU cold expert formats ({:?}, {:?})",
                model.gu_quant, model.dn_quant
            )));
        }
        model.step_tracker.record_cpu_cold(t_cold.elapsed());
        if lcap > 0 {
            model
                .step_tracker
                .record_cpu_dominance(model.ev_hot_moe.is_complete()?);
        }
        let list = model.runtime.compute()?;
        let dst = if lcap > 0 {
            model.ws.y_cpu
        } else {
            model.ws.moe_out
        };
        dst.copy_h2d(
            &mut model.workspace_arena,
            list,
            &model.h_y_cpu,
            0,
            b * hidden * 2,
            None,
            &[],
        )?;
    } else if lcap == 0 && !has_shared {
        let slab = model
            .workspace_arena
            .slab_mut(model.ws.moe_out.alloc.slab_idx)?;
        model.runtime.compute()?.fill_zero_at(
            slab,
            model.ws.moe_out.alloc.offset + model.ws.moe_out.inner_off,
            b * hidden * 2,
            None,
            &[],
        )?;
    }

    inject_moe_batch_residual(model, layer, b, lcap > 0, has_cold)?;
    if model.enable_eplb {
        maybe_apply_eplb_swap(model, layer, promo_ev_pending)?;
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use crate::flash_next::model_types::MoeLayerMode;

    #[test]
    fn moe_layer_mode_requires_positive_experts_and_full_capacity() {
        assert_eq!(MoeLayerMode::for_layer(0, 0), MoeLayerMode::HybridOffload);
        assert_eq!(MoeLayerMode::for_layer(0, 256), MoeLayerMode::HybridOffload);
        assert_eq!(
            MoeLayerMode::for_layer(255, 256),
            MoeLayerMode::HybridOffload
        );
        assert_eq!(MoeLayerMode::for_layer(256, 256), MoeLayerMode::ResidentGpu);
        assert_eq!(MoeLayerMode::for_layer(300, 256), MoeLayerMode::ResidentGpu);
    }
}
