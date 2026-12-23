//! Batched (`M=B`) continuous-batching decode pipeline and batched MoE execution.

use crate::causal_target::ExpertQuant;
use crate::flash_next::kernels::gdn_ab_proj_f16;
use crate::flash_next::model_config_types::MAX_FLASH_NEXT_BATCH_SIZE;
use crate::flash_next::model_types::{
    BatchDecodeScratch, LoadedModel, MoeLayerMode, TokenMixerDeviceWeights,
};
use crate::flash_next::moe_exec::ColdBatchRoutes;
use crate::flash_next::moe_packs::{VerifyRouteEntry, GPU_VERIFY_TOPK, SIZEOF_BATCH_ROUTED_PACK};
use crate::flash_next::runtime_ops::{ensure_kv_backing_for_range_slot, stage_token_embeddings};
use crate::flash_next::runtime_ple_lm::{
    begin_ple_prefetch_batch, launch_ple_gpu_batch, run_ple_batch_slots, run_target_lm_head,
    stage_ple_host_batch, PleSlotInput, TargetReadout,
};
use crate::flash_next::sparse_qsa::sparse_budget_for;
use crate::policy::ExpertResidencyTracker;
use crate::EngineError;

use super::moe::{
    can_fuse_shared_dn, collect_batch_cold_routes, eval_and_upload_cold_moe_batch,
    inject_moe_residual, launch_moe_batch_router, launch_moe_grouped_hot, launch_shared_expert,
    maybe_apply_eplb_swap,
};
use super::{
    inject_hc_block, run_gdn_qkv_z_proj, run_hc_input_norm, run_layer_attn_norm,
    run_layer_post_attn, run_layers_m1_slot, run_qsa_qkv_proj, run_qsa_row_slot, DecodeSlotInput,
};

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
        let ple_overlap = model.ple_overlap_active();
        let sparse_budget = sparse_budget_for(model);
        let mut promo_ev_pending = false;
        if ple_overlap {
            begin_ple_prefetch_batch(model, &ple_inputs)?;
        }

        for (l, dl) in layers.iter().enumerate() {
            if model.ple.is_real() && dl.attn_hc.is_dhc_active() && l == ple_layer {
                if ple_overlap {
                    launch_ple_gpu_batch(model, &ple_inputs)?;
                } else {
                    run_ple_batch_slots(model, &ple_inputs)?;
                }
            }

            run_layer_attn_norm(model, dl, b)?;

            match &dl.mixer {
                TokenMixerDeviceWeights::Gdn(gdn) => {
                    let mut conv_states = [0u64; MAX_FLASH_NEXT_BATCH_SIZE];
                    let mut rec_states = [0u64; MAX_FLASH_NEXT_BATCH_SIZE];
                    for (bi, inp) in slots.iter().enumerate() {
                        conv_states[bi] = model.gdn_conv_slot(gdn, inp.slot_id).addr;
                        rec_states[bi] = model.gdn_rec_addr(gdn, inp.slot_id);
                    }
                    let has_z = run_gdn_qkv_z_proj(model, gdn, model.ws.gdn_qkv.addr, b_i32)?;
                    let list = model.runtime.compute()?;
                    gdn_ab_proj_f16(
                        &model.catalog,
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
                        let z_bi =
                            has_z.then_some(model.ws.gdn_z.offset_bytes(bi * gdn_v_dim * 2).addr);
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
                            &xedeek_l0::GdnRecurrentArgs {
                                qkv_conv: qkv_conv_bi,
                                z: z_bi,
                                a: a_bi,
                                b: b_bi,
                                a_log: gdn.a_log.addr,
                                dt_bias: gdn.dt_bias.addr,
                                norm_w: gdn.norm_w.addr,
                                rec_state: rec_states[bi],
                                out: out_bi,
                                m: 1,
                                num_k_heads: gdn_kh,
                                num_v_heads: gdn_vh as i32,
                                eps,
                                q_scale: gdn_q_scale,
                                gate_type: gdn_gate_type,
                            },
                            None,
                            &[],
                        )?;
                    }
                    gdn.out.linear_f16(
                        &model.catalog,
                        list,
                        model.ws.gdn_out.addr,
                        model.ws.attn_proj.addr,
                        b_i32,
                    )?;
                }
                TokenMixerDeviceWeights::Qsa(qsa) => {
                    let (has_gate, has_idx) =
                        run_qsa_qkv_proj(model, qsa, model.ws.qsa_idx_qk_f16.addr, b_i32, false)?;
                    for (bi, inp) in slots.iter().enumerate() {
                        run_qsa_row_slot(
                            model,
                            l,
                            inp.slot_id,
                            qsa,
                            model.ws.qkv.offset_bytes(bi * qkv_dim * 2).addr,
                            model.ws.q_rot.offset_bytes(bi * q_dim * 2).addr,
                            has_gate
                                .then_some(model.ws.attn_gate.offset_bytes(bi * q_dim * 2).addr),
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
                        model.ws.attn_out.addr,
                        model.ws.attn_proj.addr,
                        b_i32,
                    )?;
                }
            }

            run_layer_post_attn(model, dl, b, false)?;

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

    run_target_lm_head(model, b_i32, TargetReadout::TopK64)?;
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

/// Returns whether `m` is eligible for `M=2..4` fused verify router-to-meta and 1-stage MoE down paths.
#[must_use]
pub(crate) const fn supports_fused_verify_mb(m: usize) -> bool {
    m >= 2 && m <= 4
}

pub(crate) fn run_target_moe(
    model: &mut LoadedModel,
    scratch: &mut BatchDecodeScratch,
    layer: usize,
    m: usize,
    promo_pending: &mut bool,
    mut routes: Option<&mut [VerifyRouteEntry]>,
) -> Result<(), EngineError> {
    let top_k = model.config.num_experts_per_tok;
    let opts = BatchMoeStepOpts {
        layer,
        m,
        allow_fused_verify: true,
        fuse_hc_inject: model.dn_quant == ExpertQuant::W4A16G128 && model.config.hc_count == 4,
        record_metrics: routes.is_some(),
    };
    run_batched_moe_step(
        model,
        scratch,
        opts,
        promo_pending,
        |t, row_ids, residency| {
            if let Some(rows) = routes.as_mut() {
                rows[t].capture(row_ids);
            } else {
                residency.record_prefill_token(layer as u32, row_ids, top_k)?;
            }
            Ok(())
        },
    )
}

/// Configuration for a shared batched (`M=1..8`) MoE layer step across decode, prefill and verify.
#[derive(Clone, Copy)]
struct BatchMoeStepOpts {
    layer: usize,
    m: usize,
    allow_fused_verify: bool,
    fuse_hc_inject: bool,
    record_metrics: bool,
}

/// Executes one batched (`M=1..8`) MoE layer (resident GPU or hybrid GPU-hot + CPU-cold)
/// using a caller-owned [`BatchDecodeScratch`].
fn run_batched_moe_step<F>(
    model: &mut LoadedModel,
    scratch: &mut BatchDecodeScratch,
    opts: BatchMoeStepOpts,
    promo_ev_pending: &mut bool,
    on_row: F,
) -> Result<(), EngineError>
where
    F: FnMut(usize, &[i32], &mut ExpertResidencyTracker) -> Result<(), EngineError>,
{
    let (layer, m) = (opts.layer, opts.m);
    let lcap = model.layer_hot_caps[layer] as usize;
    let num_e = model.config.num_experts as usize;
    let top_k = model.config.num_experts_per_tok as usize;
    let (pack_addr, dm) = scratch.moe_addrs();

    if MoeLayerMode::for_layer(lcap, num_e) == MoeLayerMode::ResidentGpu {
        let fuse_meta = opts.allow_fused_verify && supports_fused_verify_mb(m);
        let fuse_shared_dn = opts.fuse_hc_inject && can_fuse_shared_dn(model, layer, m);
        let fused_sh_gu = launch_moe_batch_router(
            model,
            layer,
            m,
            pack_addr,
            fuse_meta.then_some(dm),
            opts.allow_fused_verify,
        )?;
        launch_shared_expert(model, layer, m as i32, fused_sh_gu, fuse_shared_dn)?;
        launch_moe_grouped_hot(
            model,
            layer,
            m,
            pack_addr,
            dm,
            fuse_meta,
            opts.fuse_hc_inject,
            fuse_shared_dn,
        )?;
        model.step_tracker.record_moe_step(
            opts.record_metrics,
            opts.record_metrics,
            (m * top_k).min(num_e) as u64,
            0,
            0,
            model.step_bytes.expert_bytes,
        );
        if !opts.fuse_hc_inject {
            inject_moe_residual(model, layer, m, true, false)?;
        }
        return Ok(());
    }

    let hidden = model.config.hidden_size as usize;
    let has_shared = model.layers[layer].shared_expert().is_some();
    let fuse_hc_inject = lcap > 0 && opts.fuse_hc_inject;
    let fuse_meta = opts.allow_fused_verify && supports_fused_verify_mb(m) && lcap > 0;
    // Consume the previous promotion before ev_route lets the host reuse ev_promo.
    if lcap > 0 && *promo_ev_pending {
        model.runtime.compute()?.barrier(None, &[&model.ev_promo])?;
        *promo_ev_pending = false;
    }
    let fused_sh_gu = launch_moe_batch_router(
        model,
        layer,
        m,
        pack_addr,
        fuse_meta.then_some(dm),
        opts.allow_fused_verify,
    )?;
    {
        let list = model.runtime.compute()?;
        model.ev_route.reset()?;
        if model.expert_banks[layer].host().is_some() {
            model.ws.norm.copy_d2h(
                &model.workspace_arena,
                list,
                &mut model.h_x_norm,
                0,
                m * hidden * 2,
                None,
                &[],
            )?;
        }
        list.copy_d2h(
            &mut scratch.h_batch_routed_pack,
            &scratch.d_batch_routed_pack,
            SIZEOF_BATCH_ROUTED_PACK,
            Some(&model.ev_route),
            &[],
        )?;
    }
    let fuse_shared_dn = fuse_hc_inject && can_fuse_shared_dn(model, layer, m);
    launch_shared_expert(model, layer, m as i32, fused_sh_gu, fuse_shared_dn)?;
    if lcap > 0 {
        model.ev_hot_moe.reset()?;
        launch_moe_grouped_hot(
            model,
            layer,
            m,
            pack_addr,
            dm,
            fuse_meta,
            fuse_hc_inject,
            fuse_shared_dn,
        )?;
        model
            .runtime
            .compute()?
            .barrier(Some(&model.ev_hot_moe), &[])?;
    }

    let t_rw = std::time::Instant::now();
    model
        .ev_route
        .wait_bounded_spin_us(xedeek_l0::event::ROUTE_SPIN_BUDGET_US)?;
    if opts.record_metrics {
        model.step_tracker.record_route_wait(t_rw.elapsed());
    }
    let mut pack_copy = [0u8; SIZEOF_BATCH_ROUTED_PACK];
    pack_copy.copy_from_slice(&scratch.h_batch_routed_pack.as_bytes()[..SIZEOF_BATCH_ROUTED_PACK]);
    let mut cold = ColdBatchRoutes::new();
    let hot_unique = collect_batch_cold_routes(model, layer, m, &pack_copy, &mut cold, on_row)?;
    model.step_tracker.record_moe_step(
        opts.record_metrics,
        opts.record_metrics,
        hot_unique,
        cold.unique(),
        cold.visits(),
        model.step_bytes.expert_bytes,
    );
    let has_cpu = eval_and_upload_cold_moe_batch(
        model,
        layer,
        m,
        &cold,
        opts.record_metrics,
        lcap > 0,
        has_shared,
    )?;

    if fuse_hc_inject {
        if has_cpu {
            let mlp_hc = model.layers[layer].mlp_hc;
            inject_hc_block(
                model,
                mlp_hc.is_dhc_active(),
                model.ws.y_cpu,
                mlp_hc.hc_post,
                m,
            )?;
        }
        return Ok(());
    }
    inject_moe_residual(model, layer, m, lcap > 0, has_cpu)
}

fn run_moe_batch_slots(
    model: &mut LoadedModel,
    layer: usize,
    b: usize,
    promo_ev_pending: &mut bool,
) -> Result<(), EngineError> {
    let top_k = model.config.num_experts_per_tok as usize;
    let mut flat_ids = Vec::with_capacity(b * top_k);
    let opts = BatchMoeStepOpts {
        layer,
        m: b,
        allow_fused_verify: false,
        fuse_hc_inject: false,
        record_metrics: true,
    };
    model.with_batch_scratch(|model, scratch| {
        run_batched_moe_step(model, scratch, opts, promo_ev_pending, |_, row_ids, _| {
            flat_ids.extend_from_slice(row_ids);
            flat_ids.resize(flat_ids.len() + top_k - row_ids.len(), -1);
            Ok(())
        })
    })?;
    if !flat_ids.is_empty() {
        model
            .residency
            .record_decode_round(layer as u32, &flat_ids, b, top_k)?;
        if model.enable_eplb {
            maybe_apply_eplb_swap(model, layer, promo_ev_pending)?;
        }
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
