//! Batched (`M=B`) continuous-batching decode pipeline and batched MoE execution.

use crate::causal_target::ExpertQuant;
use crate::flash_next::model_config_types::MAX_FLASH_NEXT_BATCH_SIZE;
use crate::flash_next::model_types::{
    BatchDecodeScratch, GdnLayerDeviceWeights, LoadedModel, QsaLayerDeviceWeights,
    TokenMixerDeviceWeights,
};
use crate::flash_next::runtime_ops::{
    ensure_kv_backing_for_range_slot, run_hc_input_norm, stage_token_embeddings,
};
use crate::flash_next::runtime_ple_lm::{
    run_ple, run_target_lm_head, PleSlotInput, PleStage, PleTarget, TargetReadout,
};
use crate::flash_next::sparse_qsa::sparse_budget_for;
use crate::moe::{VerifyRouteEntry, GPU_VERIFY_TOPK};
use crate::EngineError;

use super::moe::{run_batched_moe_step, BatchMoeRoutes, BatchMoeStep};
use super::{
    run_gdn_qkv_z_proj, run_layer_attn_norm, run_layer_post_attn, run_layers_m1_slot,
    run_qsa_qkv_proj, run_qsa_row_slot, DecodeSlotInput,
};

fn run_batch_gdn_mixer(
    model: &mut LoadedModel,
    gdn: &GdnLayerDeviceWeights,
    slots: &[DecodeSlotInput],
) -> Result<(), EngineError> {
    let b_i32 = slots.len() as i32;
    let hidden_i32 = model.config.hidden_size as i32;
    let eps = model.config.rms_norm_eps;
    let gdn_qkv_dim = model.config.gdn_qkv_dim() as usize;
    let gdn_v_dim = model.config.gdn_v_dim() as usize;
    let gdn_kh = model.config.gdn_num_k_heads as i32;
    let gdn_vh = model.config.gdn_num_v_heads as usize;
    let gdn_q_scale = 1.0f32 / (model.config.gdn_head_dim as f32).sqrt();
    let gdn_gate_type = model.config.effective_gdn_gate_type();

    let mut conv_states = [0u64; MAX_FLASH_NEXT_BATCH_SIZE];
    let mut rec_states = [0u64; MAX_FLASH_NEXT_BATCH_SIZE];
    for (bi, inp) in slots.iter().enumerate() {
        conv_states[bi] = model.gdn_conv_slot(gdn, inp.slot_id).addr;
        rec_states[bi] = model.gdn_rec_addr(gdn, inp.slot_id);
    }
    let has_z = run_gdn_qkv_z_proj(model, gdn, None, b_i32)?;
    let list = model.runtime.compute()?;
    xedeek_l0::GdnKernels::new(&model.catalog).gdn_ab_proj_f16(
        list,
        model.ws.norm.addr,
        gdn.a_w.addr,
        gdn.b_w.addr,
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
        let z_bi = has_z.then_some(model.ws.gdn_z.offset_bytes(bi * gdn_v_dim * 2).addr);
        let a_bi = model.ws.gdn_a.offset_bytes(bi * gdn_vh * 2).addr;
        let b_bi = model.ws.gdn_b.offset_bytes(bi * gdn_vh * 2).addr;
        let out_bi = model.ws.gdn_out.offset_bytes(bi * gdn_v_dim * 2).addr;
        xedeek_l0::GdnKernels::new(&model.catalog).gdn_conv1d_silu(
            list,
            &xedeek_l0::GdnConv1dArgs {
                qkv_in: qkv_bi,
                conv_w: gdn.conv_w.addr,
                conv_bias: None,
                conv_state: conv_states[bi],
                qkv_out: qkv_conv_bi,
                m: 1,
                channels: gdn_qkv_dim as i32,
                ring_pos_imm: inp.pos as i32,
                ring_pos_dev: None,
            },
            None,
            &[],
        )?;
        xedeek_l0::GdnKernels::new(&model.catalog).gdn_recurrent_step(
            list,
            &xedeek_l0::GdnRecurrentBatchedParams {
                qkv_conv: qkv_conv_bi,
                z: z_bi.unwrap_or(0),
                a: a_bi,
                b: b_bi,
                a_log: gdn.a_log.addr,
                dt_bias: gdn.dt_bias.addr,
                norm_w: gdn.norm_w.addr,
                rec_src: rec_states[bi],
                out: out_bi,
                m: 1,
                num_v_heads: gdn_vh as i32,
                eps,
                q_scale: gdn_q_scale,
                ..Default::default()
            },
            gdn_kh,
            gdn_gate_type,
            None,
            &[],
        )?;
    }
    gdn.out.linear_f16(
        &model.catalog,
        list,
        &model.weight_arena,
        &mut model.workspace_arena,
        (model.ws.gdn_out, model.ws.attn_proj),
        b_i32,
    )?;
    Ok(())
}

fn run_batch_qsa_mixer(
    model: &mut LoadedModel,
    qsa: &QsaLayerDeviceWeights,
    slots: &[DecodeSlotInput],
    sparse_budget: usize,
) -> Result<(), EngineError> {
    let b_i32 = slots.len() as i32;
    let q_dim = model.config.q_dim() as usize;
    let qkv_dim = model.config.qkv_dim() as usize;
    let gate_type = model.config.attn_gate_type;
    let idx_qk_dim =
        ((model.config.qsa_indexer_heads + 1) * model.config.qsa_indexer_head_dim) as usize;
    let (has_gate, has_idx) = run_qsa_qkv_proj(model, qsa, None, b_i32, false)?;
    for (bi, inp) in slots.iter().enumerate() {
        run_qsa_row_slot(
            model,
            inp.slot_id,
            qsa,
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
    qsa.o_proj.linear_f16(
        &model.catalog,
        list,
        &model.weight_arena,
        &mut model.workspace_arena,
        (model.ws.attn_out, model.ws.attn_proj),
        b_i32,
    )?;
    Ok(())
}

fn run_batch_layers(
    model: &mut LoadedModel,
    slots: &[DecodeSlotInput],
    ple_inputs: &[PleSlotInput],
) -> Result<(), EngineError> {
    let b = slots.len();
    let layers = std::sync::Arc::clone(&model.layers);
    let ple_layer = model.config.ple_layer as usize;
    let ple_overlap = model.ple_overlap_active();
    let sparse_budget = sparse_budget_for(model);
    let mut promo_ev_pending = false;
    if ple_overlap {
        run_ple(model, PleTarget::Batch(ple_inputs), PleStage::Prefetch)?;
    }
    for (l, dl) in layers.iter().enumerate() {
        if model.ple.is_some() && dl.attn_hc.dhc.active && l == ple_layer {
            run_ple(
                model,
                PleTarget::Batch(ple_inputs),
                if ple_overlap {
                    PleStage::Gpu
                } else {
                    PleStage::Full
                },
            )?;
        }
        run_layer_attn_norm(model, dl, b)?;
        match &dl.mixer {
            TokenMixerDeviceWeights::Gdn(gdn) => run_batch_gdn_mixer(model, gdn, slots)?,
            TokenMixerDeviceWeights::Qsa(qsa) => {
                run_batch_qsa_mixer(model, qsa, slots, sparse_budget)?;
            }
        }
        run_layer_post_attn(model, dl, b, false)?;
        run_moe_batch_slots(model, l, b, &mut promo_ev_pending)?;
        if l == 0 && ple_overlap {
            run_ple(model, PleTarget::Batch(ple_inputs), PleStage::Host)?;
        }
    }
    Ok(())
}

fn readout_batch_topk64(
    model: &mut LoadedModel,
    b: usize,
    out_topk_vals: &mut [f32],
    out_topk_ids: &mut [i32],
) -> Result<(), EngineError> {
    let t_lm = std::time::Instant::now();
    let final_dhc = model.final_dhc;
    let x_hc = model.ws.x_hc;
    run_hc_input_norm(
        model,
        &final_dhc,
        model.mean_hc_weights,
        None,
        model.final_norm,
        x_hc,
        b,
        false,
        true,
    )?;
    run_target_lm_head(model, b as i32, TargetReadout::TopK64)?;
    let n_bytes = b * GPU_VERIFY_TOPK * 4;
    {
        let bs = model
            .batch_scratch
            .as_mut()
            .ok_or_else(|| EngineError::Runtime("batch_scratch not initialized".into()))?;
        let list = model.runtime.compute()?;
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
        bs.copy_topk64_slices(b, Some(out_topk_vals), Some(out_topk_ids));
    }
    model.step_tracker.record_lm_head(t_lm.elapsed());
    Ok(())
}

/// Executes a batched (`M = B, k = 0`) decode step across `1..=max_batch_size` heterogeneous slots,
/// writing Top-64 logits (`[B, 64]`) into `out_topk_vals` and `out_topk_ids`.
///
/// Reuses `M = B` batched projections, HC/DHC, GPU Hot-MoE grouped kernels, CPU Cold-MoE, and LM
/// Head Top-64 while dispatching single-sequence GDN and QSA state kernels via an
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
    if model.max_batch_size <= 1 {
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
        run_batch_layers(model, slots, &ple_inputs)?;
    }

    for (bi, inp) in slots.iter().enumerate() {
        let prev1 = if inp.pos >= 1 {
            model.slots[inp.slot_id].tok_hist[1]
        } else {
            0
        };
        model.slots[inp.slot_id].tok_hist = [prev1, clamped_toks[bi]];
    }
    readout_batch_topk64(model, b, out_topk_vals, out_topk_ids)
}

pub(crate) fn run_target_moe(
    model: &mut LoadedModel,
    scratch: &mut BatchDecodeScratch,
    layer: usize,
    m: usize,
    promo_ev_pending: &mut bool,
    routes: Option<&mut [VerifyRouteEntry]>,
) -> Result<(), EngineError> {
    let record_metrics = routes.is_some();
    let fuse_hc_inject = model.dn_quant == ExpertQuant::W4A16G128 && model.config.hc_count == 4;
    let routes = match routes {
        Some(rows) => BatchMoeRoutes::Verify(rows),
        None => BatchMoeRoutes::Prefill,
    };
    run_batched_moe_step(
        model,
        BatchMoeStep {
            scratch,
            layer,
            m,
            allow_fused_verify: true,
            fuse_hc_inject,
            record_metrics,
            promo_ev_pending,
            routes,
        },
    )
}

fn run_moe_batch_slots(
    model: &mut LoadedModel,
    layer: usize,
    b: usize,
    promo_ev_pending: &mut bool,
) -> Result<(), EngineError> {
    model.with_batch_scratch(|model, scratch| {
        run_batched_moe_step(
            model,
            BatchMoeStep {
                scratch,
                layer,
                m: b,
                allow_fused_verify: false,
                fuse_hc_inject: false,
                record_metrics: true,
                promo_ev_pending,
                routes: BatchMoeRoutes::Decode,
            },
        )
    })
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
