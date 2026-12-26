//! Batched (`M=B`) continuous-batching decode pipeline using [`super::dispatch_flash_layers`].

use crate::flash_next::model_types::LoadedModel;
use crate::flash_next::runtime_ops::{
    ensure_kv_backing_for_range_slot, readout_batch_lm, run_final_hc_norm, stage_token_embeddings,
};
use crate::lm_head::BatchLmOut;
use crate::moe::GPU_VERIFY_TOPK;
use crate::ple::runtime::PleTarget;
use crate::telemetry::step_metrics::StepEvent;
use crate::EngineError;

use super::moe::{run_flash_moe_step, FlashMoeRoutes};
use super::{run_layers_m1_slot, run_live_flash_layers, DecodeSlotInput, FlashExecMode};

/// Executes a batched (`M = B, k = 0`) decode step across `1..=max_batch_size` heterogeneous slots,
/// writing Top-64 logits (`[B, 64]`) into `out_topk_vals` and `out_topk_ids`.
pub fn forward_batch_decode_slots(
    model: &mut LoadedModel,
    slots: &[DecodeSlotInput],
    out_topk_vals: &mut [f32],
    out_topk_ids: &mut [i32],
) -> Result<(), EngineError> {
    let b = slots.len();
    if b == 0 || b > model.max_batch_size || model.max_batch_size <= 1 {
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

    let (vocab_max, mut clamped_toks, mut max_pos) = (
        model.config.vocab_size.saturating_sub(1) as i32,
        Vec::with_capacity(b),
        0usize,
    );
    for inp in slots {
        if inp.slot_id >= model.max_batch_size {
            return Err(EngineError::Runtime(format!(
                "forward_batch_decode_slots slot_id={} >= max_batch_size={}",
                inp.slot_id, model.max_batch_size
            )));
        }
        ensure_kv_backing_for_range_slot(model, inp.slot_id, inp.pos, 1)?;
        clamped_toks.push(inp.tok_id.clamp(0, vocab_max));
        max_pos = max_pos.max(inp.pos);
    }

    model.ensure_mrope_pos(max_pos + 1)?;
    model
        .step_tracker
        .record(StepEvent::GpuPass(&model.step_bytes, max_pos));
    stage_token_embeddings(model, &clamped_toks, usize::MAX)?;

    if b == 1 {
        run_layers_m1_slot(
            model,
            slots[0].slot_id,
            clamped_toks[0],
            slots[0].pos,
            true,
            false,
        )?;
    } else {
        let mut promo = false;
        run_live_flash_layers(
            model,
            PleTarget::Batch(slots),
            false,
            FlashExecMode::BatchSlots { slots },
            move |model: &mut LoadedModel, layer, n| {
                let eplb = model.enable_eplb;
                model.with_batch_scratch(|model, scratch| {
                    let mut eplb_flag = false;
                    let routes = FlashMoeRoutes::Decode {
                        promo_pending: eplb.then_some(&mut eplb_flag),
                    };
                    let out = run_flash_moe_step(
                        model,
                        layer,
                        n,
                        Some(scratch),
                        Some(&mut promo),
                        routes,
                    );
                    promo |= eplb_flag;
                    out
                })
            },
        )?;
    }

    for (bi, inp) in slots.iter().enumerate() {
        let s = &mut model.slots[inp.slot_id];
        s.tok_hist = [
            if inp.pos >= 1 { s.tok_hist[1] } else { 0 },
            clamped_toks[bi],
        ];
    }
    let (t_lm, x_hc) = (std::time::Instant::now(), model.ws.x_hc);
    run_final_hc_norm(model, x_hc, b)?;
    model.with_batch_scratch(|model, scratch| {
        readout_batch_lm(
            model,
            scratch,
            b,
            true,
            t_lm,
            BatchLmOut::TopK64(out_topk_vals, out_topk_ids),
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
