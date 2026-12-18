//! Flash-Next target speculative verify/rollback runtime and DFlash2 bridge helpers.

pub(crate) mod mtp_k;
pub(crate) mod mtp_loader;
pub(crate) mod mtp_runner;
pub mod spec_decode;
pub mod target_verify;
pub mod verify_ws;

use std::path::Path;

use crate::causal_target::DFlashTargetRef;
use crate::dflash2::DFlash2Runner;
use crate::flash_next::model_types::LoadedModel;
use crate::EngineError;

pub use target_verify::{prefill_prompt_with_aux, prefill_prompt_with_mtp};
pub use verify_ws::VerifyWorkspace;

/// Loads a [`DFlash2Runner`] HuggingFace directory into `model`'s `L0Context` (zero extra context).
pub(crate) fn load_dflash2_for_model(
    model: &mut LoadedModel,
    hf_dir: impl AsRef<Path>,
    max_ctx: usize,
) -> Result<DFlash2Runner, EngineError> {
    let ctx = model.runtime.context().clone();
    let target_dir = model.model_dir.clone();
    let lm_dtype = model.lm_head.quant.to_tensor_dtype();
    let list = model.runtime.compute()?;
    DFlash2Runner::load_with_ctx_and_target(
        &ctx,
        list,
        hf_dir,
        Some((target_dir.as_path(), lm_dtype)),
        max_ctx,
    )
}

/// Runs 1-pass `M=B` parallel block diffusion against `LoadedModel`'s shared embed & LM head.
pub(crate) fn draft_step_for_model(
    dflash2: &mut DFlash2Runner,
    model: &mut LoadedModel,
    anchor_token: i32,
    pos_start: usize,
    num_draft_tokens: usize,
    out_draft_tokens: &mut [i32],
    out_step_probs: Option<&mut [f32]>,
    run_selector: bool,
) -> Result<(), EngineError> {
    let embed_mmap = model.embed_tokens_f16.as_slice();
    let needed_f32_bytes = num_draft_tokens
        .saturating_mul(model.config.active_lm_head_vocab as usize)
        .saturating_mul(4);
    let logits_f32_scratch = (model.ws.moe_pair_out.inner_off == 0
        && model.ws.moe_pair_out.alloc.size >= needed_f32_bytes)
        .then_some(model.ws.moe_pair_out.addr);
    let mut target = DFlashTargetRef {
        runtime: &mut model.runtime,
        catalog: &model.catalog,
        embed_mmap,
        lm_head_w: model.lm_head.w.addr,
        lm_head_s: model.lm_head.s.addr,
        lm_head_dtype: model.lm_head.quant.to_tensor_dtype(),
        lm_head_global_scale: model.lm_head.global_scale,
        vocab_size: model.config.vocab_size,
        active_vocab: model.config.active_lm_head_vocab,
        logits_f32_scratch,
    };
    dflash2.draft_step_ref(
        &mut target,
        anchor_token,
        pos_start,
        num_draft_tokens,
        out_draft_tokens,
        out_step_probs,
        run_selector,
    )
}
