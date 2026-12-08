//! Batched (`M=B`) continuous-batching decode pipeline and batched MoE execution.

use xedeek_core::AttnGateType;

use crate::flash_next::kernels::{dispatch_gdn_qkv_z, dispatch_qsa_qkv_gate_idx, gdn_ab_proj_f16};
use crate::flash_next::model_config_types::MAX_FLASH_NEXT_BATCH_SIZE;
use crate::flash_next::model_types::{LoadedModel, MoeLayerMode};
use crate::flash_next::moe_packs::{GPU_VERIFY_TOPK, SIZEOF_BATCH_ROUTED_PACK};
use crate::flash_next::runtime_ops::{ensure_kv_backing_for_range_slot, stage_token_embeddings};
use crate::flash_next::runtime_ple_lm::{
    begin_ple_prefetch_batch, launch_ple_gpu_batch, run_ple_batch_slots, stage_ple_host_batch,
    PleSlotInput,
};
use crate::flash_next::sparse_qsa::sparse_budget_for;
use crate::EngineError;

use super::moe::{
    collect_batch_cold_routes, eval_and_upload_cold_moe_batch, inject_moe_residual,
    launch_moe_batch_router, launch_moe_grouped_hot, launch_shared_expert, maybe_apply_eplb_swap,
    MAX_COLD_GROUPS,
};
use super::{
    inject_hc_block, run_hc_input_norm, run_layers_m1_slot, run_qsa_row_slot, DecodeSlotInput,
};

/// Executes a batched (`M = B, k = 0`) decode step across `1..=max_batch_size` heterogeneous slots,
/// writing Top-64 logits (`[B, 64]`) into `out_topk_vals` and `out_topk_ids`.
///
/// Reuses `M = B` batched projections, HC/DHC, GPU Hot-MoE grouped kernels, CPU Cold-MoE, and LM
/// Head `gpu_topk64_logits_f16` while dispatching single-sequence GDN and QSA state kernels via an
/// async `for bi in 0..B` loop (`m = 1`, USM byte offsets).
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
        // Single active slot in continuous-batching mode: reuse specialized M=1 layer path.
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

        for (l, dl) in layers.iter().enumerate() {
            if model.ple.is_real() && dl.attn_dhc.active && l == ple_layer {
                if ple_overlap {
                    launch_ple_gpu_batch(model, &ple_inputs)?;
                } else {
                    run_ple_batch_slots(model, &ple_inputs)?;
                }
            }

            run_hc_input_norm(
                model,
                &dl.attn_dhc,
                dl.attn_hc_pre,
                Some(dl.attn_hc_res),
                dl.attn_norm,
                b,
                true,
                true,
            )?;

            if dl.is_gdn {
                let has_z = dl.gdn_z_w.addr != 0 && gdn_gate_type != AttnGateType::None;
                let mut conv_states = [0u64; MAX_FLASH_NEXT_BATCH_SIZE];
                let mut rec_states = [0u64; MAX_FLASH_NEXT_BATCH_SIZE];
                for (bi, inp) in slots.iter().enumerate() {
                    conv_states[bi] = model.layer_gdn_conv_slot(l, inp.slot_id).addr;
                    rec_states[bi] = model.layer_gdn_rec_addr(l, inp.slot_id);
                }
                let list = model.runtime.compute()?;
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
                for (bi, inp) in slots.iter().enumerate() {
                    run_qsa_row_slot(
                        model,
                        l,
                        inp.slot_id,
                        dl,
                        model.ws.qkv.offset_bytes(bi * qkv_dim * 2).addr,
                        model.ws.q_rot.offset_bytes(bi * q_dim * 2).addr,
                        has_gate.then_some(model.ws.attn_gate.offset_bytes(bi * q_dim * 2).addr),
                        model.ws.attn_out.offset_bytes(bi * q_dim * 2).addr,
                        model
                            .ws
                            .qsa_idx_qk_f16
                            .offset_bytes(bi * idx_qk_dim * 2)
                            .addr,
                        inp.pos,
                        has_idx,
                        sparse_budget,
                        gate_type,
                    )?;
                }
                let list = model.runtime.compute()?;
                dl.o_proj.linear_f16(
                    &model.catalog,
                    list,
                    model.ws.attn_out.addr,
                    model.ws.attn_proj.addr,
                    b_i32,
                )?;
            }

            inject_hc_block(
                model,
                dl.attn_dhc.active,
                model.ws.attn_proj,
                dl.attn_hc_post,
                b,
            )?;
            run_hc_input_norm(
                model,
                &dl.mlp_dhc,
                dl.mlp_hc_pre,
                Some(dl.mlp_hc_res),
                dl.mlp_norm,
                b,
                true,
                true,
            )?;

            run_moe_batch_slots(model, l, b, &mut promo_ev_pending)?;
            if l == 0 && ple_overlap {
                stage_ple_host_batch(model, &ple_inputs)?;
            }
        }
    }

    for (bi, inp) in slots.iter().enumerate() {
        let prev1 = if inp.pos >= 1 {
            model.tok_hist_slot(inp.slot_id)[1]
        } else {
            0
        };
        model.set_tok_hist_slot(inp.slot_id, [prev1, clamped_toks[bi]]);
    }

    let t_lm = std::time::Instant::now();
    let final_dhc = model.final_dhc;
    run_hc_input_norm(
        model,
        &final_dhc,
        model.mean_hc_weights,
        None,
        model.final_norm,
        b,
        false,
        true,
    )?;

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
        out_topk_vals[..b * GPU_VERIFY_TOPK]
            .copy_from_slice(bytemuck::cast_slice(&bs.h_topk_vals.as_bytes()[..n_bytes]));
        out_topk_ids[..b * GPU_VERIFY_TOPK]
            .copy_from_slice(bytemuck::cast_slice(&bs.h_topk_ids.as_bytes()[..n_bytes]));
    }
    model.step_tracker.record_lm_head(t_lm.elapsed());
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

fn batch_moe_addrs(model: &LoadedModel) -> Result<(u64, u64), EngineError> {
    let bs = model
        .batch_scratch
        .as_ref()
        .ok_or_else(|| EngineError::Runtime("batch_scratch not initialized".into()))?;
    Ok((
        bs.d_batch_routed_pack.device_addr(),
        bs.d_dev_hot_batch_meta.device_addr(),
    ))
}

fn run_moe_batch_resident(
    model: &mut LoadedModel,
    layer: usize,
    b: usize,
) -> Result<(), EngineError> {
    let top_k = model.config.num_experts_per_tok as usize;
    let num_e = model.config.num_experts as usize;
    let (pack_addr, dm_addr) = batch_moe_addrs(model)?;

    launch_moe_batch_router(model, layer, b, pack_addr, None, false)?;
    launch_shared_expert(model, layer, b as i32, false, false)?;
    launch_moe_grouped_hot(model, layer, b, pack_addr, dm_addr, false, false, false)?;

    model.step_tracker.record_moe_step(
        true,
        true,
        (b * top_k).min(num_e) as u64,
        0,
        0,
        model.step_bytes.expert_bytes,
    );
    inject_moe_residual(model, layer, b, true, false)
}

fn run_moe_batch_hybrid(
    model: &mut LoadedModel,
    layer: usize,
    b: usize,
    promo_ev_pending: &mut bool,
) -> Result<(), EngineError> {
    let hidden = model.config.hidden_size as usize;
    let top_k = model.config.num_experts_per_tok as usize;
    let lcap = model.layer_hot_caps[layer];
    let has_shared = model.layers[layer].shared_gu_w.addr != 0;
    let (pack_addr, dm_addr) = batch_moe_addrs(model)?;

    launch_moe_batch_router(model, layer, b, pack_addr, None, false)?;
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
        launch_moe_grouped_hot(model, layer, b, pack_addr, dm_addr, false, false, false)?;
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

    let (mut cold_eids, mut cold_cnts) = ([0usize; MAX_COLD_GROUPS], [0usize; MAX_COLD_GROUPS]);
    let mut flat_ids = Vec::with_capacity(b * top_k);
    let pack_copy = {
        let bs = model
            .batch_scratch
            .as_ref()
            .ok_or_else(|| EngineError::Runtime("batch_scratch not initialized".into()))?;
        let mut buf = [0u8; SIZEOF_BATCH_ROUTED_PACK];
        buf.copy_from_slice(&bs.h_batch_routed_pack.as_bytes()[..SIZEOF_BATCH_ROUTED_PACK]);
        buf
    };
    let (n_cold, hot_unique, cold_visits) = collect_batch_cold_routes(
        model,
        layer,
        b,
        &pack_copy,
        &mut cold_eids,
        &mut cold_cnts,
        |_, row_ids, _| {
            flat_ids.extend_from_slice(row_ids);
            flat_ids.resize(flat_ids.len() + top_k - row_ids.len(), -1);
            Ok(())
        },
    )?;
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
    eval_and_upload_cold_moe_batch(
        model,
        layer,
        b,
        &cold_eids[..n_cold],
        &cold_cnts[..n_cold],
        true,
        lcap > 0,
        has_shared,
    )?;

    inject_moe_residual(model, layer, b, lcap > 0, has_cold)?;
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
