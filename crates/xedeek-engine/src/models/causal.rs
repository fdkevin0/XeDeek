//! Shared causal execution boilerplate: chunked prefill loop, final RMSNorm + LM head
//! evaluation, batched decode validation, paged KV verify commit, and `DFlash2` target wiring.

use std::path::Path;

use xedeek_core::ModelConfig;
use xedeek_l0::{AttnKernels, ImmediateList, KernelCatalog, L0Runtime, MiscKernels};

use crate::causal_target::{DFlashTargetRef, DevSlice};
use crate::dflash2::DFlash2Runner;
use crate::kv::paged::{fused_qknorm_rope_kvwrite, PagedKvDevice};
use crate::lm_head::LmHeadDevice;
use crate::EngineError;

/// Slot addressing mode for shared paged-KV GQA-128 attention dispatch.
#[derive(Clone, Copy)]
pub(crate) enum PagedAttnSlots<'a> {
    Single {
        slot: usize,
        pos_start: usize,
    },
    Multi {
        slots: &'a [usize],
        positions: &'a [usize],
    },
}

/// Runs fused QK-norm + RoPE + paged KV write followed by `gqa_flash_decoding` (`m <= 8`) or
/// `gqa_xmx_prefill_128` (`m > 8`) for both single-slot and multi-slot decode.
#[expect(
    clippy::too_many_arguments,
    reason = "shared paged-KV head_dim=128 attention dispatch across Qwen3 dense and hybrid MoE"
)]
pub(crate) fn dispatch_paged_gqa_128(
    catalog: &KernelCatalog,
    list: &mut ImmediateList,
    kv: &PagedKvDevice,
    layer: usize,
    cfg: &ModelConfig,
    q_norm: Option<u64>,
    k_norm: Option<u64>,
    cos_addr: u64,
    sin_addr: u64,
    d_qkv: DevSlice,
    d_q_rot: DevSlice,
    d_attn_out: DevSlice,
    m: usize,
    slots: PagedAttnSlots<'_>,
) -> Result<(), EngineError> {
    let kv_l = kv.layer(layer)?;
    let (kp, ks, vp, vs) = (
        kv_l.k_pages_addr(),
        kv_l.k_scales_addr(),
        kv_l.v_pages_addr(),
        kv_l.v_scales_addr(),
    );
    let (n_heads, n_kv, eps, is_q4) = (
        cfg.num_attention_heads as i32,
        cfg.num_key_value_heads as i32,
        cfg.rms_norm_eps,
        kv.is_q4(),
    );
    let attn = AttnKernels::new(catalog);
    let mut run_one = |slot: usize,
                       pos: i32,
                       count: i32,
                       qkv_a: u64,
                       qrot_a: u64,
                       out_a: u64|
     -> Result<(), EngineError> {
        let pt = kv.page_table_addr_slot(slot);
        fused_qknorm_rope_kvwrite(
            catalog, list, qkv_a, q_norm, k_norm, cos_addr, sin_addr, qrot_a, kp, ks, vp, vs, pt,
            count, pos, None, n_heads, n_kv, eps, is_q4,
        )?;
        if count <= 8 {
            attn.gqa_flash_decoding(
                list,
                qrot_a,
                kp,
                ks,
                vp,
                vs,
                pt,
                out_a,
                count,
                pos,
                None,
                n_heads,
                n_kv,
                0,
                is_q4,
                None,
                &[],
            )?;
        } else {
            attn.gqa_xmx_prefill_128(
                list,
                qrot_a,
                kp,
                ks,
                vp,
                vs,
                pt,
                out_a,
                count,
                pos,
                n_heads,
                n_kv,
                is_q4,
                None,
                &[],
            )?;
        }
        Ok(())
    };
    match slots {
        PagedAttnSlots::Single { slot, pos_start } => run_one(
            slot,
            pos_start as i32,
            m as i32,
            d_qkv.addr,
            d_q_rot.addr,
            d_attn_out.addr,
        ),
        PagedAttnSlots::Multi { slots, positions } => {
            let (qkv_dim, q_dim) = (cfg.qkv_dim() as usize, cfg.q_dim() as usize);
            for i in 0..m {
                run_one(
                    slots[i],
                    positions[i] as i32,
                    1,
                    d_qkv.offset_bytes(i * qkv_dim * 2).addr,
                    d_q_rot.offset_bytes(i * q_dim * 2).addr,
                    d_attn_out.offset_bytes(i * q_dim * 2).addr,
                )?;
            }
            Ok(())
        }
    }
}

/// Runs a chunked prefill loop across `tokens` in `chunk_m`-bounded chunks, forwarding
/// `compute_last` and `want_logits` only on the final chunk.
pub(crate) fn run_prefill_chunks(
    label: &str,
    tokens: &[i32],
    pos_start: usize,
    max_ctx: usize,
    chunk_m: usize,
    compute_last: bool,
    want_logits: bool,
    mut run_chunk: impl FnMut(&[i32], usize, bool, bool) -> Result<(i32, Option<Vec<f32>>), EngineError>,
) -> Result<(i32, Option<Vec<f32>>), EngineError> {
    if tokens.is_empty() {
        return Err(EngineError::Runtime(format!(
            "{label}::prefill requires non-empty tokens"
        )));
    }
    if pos_start + tokens.len() > max_ctx {
        return Err(EngineError::Runtime(format!(
            "{label}::prefill sequence length {} exceeds max_ctx={max_ctx}",
            pos_start + tokens.len(),
        )));
    }
    let mut out = (0i32, None);
    let mut off = 0usize;
    while off < tokens.len() {
        let take = (tokens.len() - off).min(chunk_m);
        let is_last = off + take == tokens.len();
        out = run_chunk(
            &tokens[off..off + take],
            pos_start + off,
            compute_last && is_last,
            want_logits && is_last,
        )?;
        off += take;
    }
    Ok(out)
}

/// Validates batch decode `(slots, tokens, positions)` slice lengths and bounds.
pub(crate) fn validate_batch_decode(
    label: &str,
    slots: &[usize],
    tokens: &[i32],
    positions: &[usize],
    max_slots: usize,
    max_ctx: usize,
) -> Result<usize, EngineError> {
    let b = slots.len();
    if b == 0 || b > max_slots || tokens.len() != b || positions.len() != b {
        return Err(EngineError::Runtime(format!(
            "{label} forward_batch_decode invalid batch b={b} (max_slots={max_slots}, tokens={}, positions={})",
            tokens.len(),
            positions.len(),
        )));
    }
    for i in 0..b {
        if slots[i] >= max_slots || positions[i] >= max_ctx {
            return Err(EngineError::Runtime(format!(
                "{label} forward_batch_decode out of bounds slot={} (max={max_slots}) pos={} (max_ctx={max_ctx})",
                slots[i], positions[i],
            )));
        }
    }
    Ok(b)
}

/// Applies final RMSNorm to the last token of `d_residual[m, hidden]` and evaluates `lm_head`.
#[expect(
    clippy::too_many_arguments,
    reason = "shared final RMSNorm + LM head decode tail across causal runners"
)]
pub(crate) fn finalize_last_token_lm_head(
    catalog: &KernelCatalog,
    list: &mut ImmediateList,
    d_residual: DevSlice,
    final_norm: DevSlice,
    d_norm: DevSlice,
    lm_head: &mut LmHeadDevice,
    m: usize,
    hidden: usize,
    eps: f32,
    want_logits: bool,
) -> Result<(i32, Option<Vec<f32>>), EngineError> {
    let last_off = (m - 1) * hidden * 2;
    MiscKernels::new(catalog).rmsnorm(
        list,
        d_residual.offset_bytes(last_off).addr,
        final_norm.addr,
        d_norm.addr,
        1,
        hidden as i32,
        eps,
        None,
        &[],
    )?;
    lm_head.forward_last_token(catalog, list, d_norm.addr, want_logits)
}

/// Applies final RMSNorm to all `m` tokens in `d_residual[m, hidden]` and evaluates batched Top-64
/// logits via `lm_head`.
#[expect(
    clippy::too_many_arguments,
    reason = "shared final RMSNorm + batched Top-64 LM head tail across causal runners"
)]
pub(crate) fn finalize_verify_topk64(
    catalog: &KernelCatalog,
    list: &mut ImmediateList,
    d_residual: DevSlice,
    final_norm: DevSlice,
    d_norm: DevSlice,
    lm_head: &mut LmHeadDevice,
    m: usize,
    hidden: usize,
    eps: f32,
    out_vals: &mut [f32],
    out_ids: &mut [i32],
) -> Result<(), EngineError> {
    MiscKernels::new(catalog).rmsnorm(
        list,
        d_residual.addr,
        final_norm.addr,
        d_norm.addr,
        m as i32,
        hidden as i32,
        eps,
        None,
        &[],
    )?;
    lm_head.forward_verify_topk64(catalog, list, d_norm.addr, m, out_vals, out_ids)
}

/// Truncates `kv` to `last_verify_pos_start + n_valid` and updates `last_verify_m`.
pub(crate) fn commit_paged_verify(
    kv: &mut PagedKvDevice,
    last_verify_pos_start: usize,
    last_verify_m: &mut usize,
    n_valid: usize,
) -> Result<(), EngineError> {
    if n_valid > *last_verify_m {
        return Err(EngineError::Runtime(format!(
            "commit_verify n_valid={n_valid} > last_verify_m={}",
            *last_verify_m
        )));
    }
    kv.truncate_to_tokens(last_verify_pos_start + n_valid);
    *last_verify_m = n_valid;
    Ok(())
}

/// Builds a borrowed [`DFlashTargetRef`] from standard runner fields.
pub(crate) fn make_dflash_target_ref<'a>(
    runtime: &'a mut L0Runtime,
    catalog: &'a KernelCatalog,
    embed_tokens_f16: &'a [u8],
    lm_head: &LmHeadDevice,
    cfg: &ModelConfig,
) -> DFlashTargetRef<'a> {
    DFlashTargetRef {
        runtime,
        catalog,
        embed_mmap: embed_tokens_f16,
        lm_head_w: lm_head.weight_addr(),
        lm_head_s: lm_head.scale_addr(),
        lm_head_dtype: lm_head.dtype(),
        lm_head_global_scale: lm_head.global_scale(),
        vocab_size: cfg.vocab_size,
        active_vocab: cfg.active_lm_head_vocab,
        logits_f32_scratch: Some(lm_head.logits_f32_addr()),
    }
}

/// Loads a `DFlash2Runner` sharing `runtime`'s L0 context and Target LM head dtype, validating
/// `hidden_size` compatibility.
pub(crate) fn load_dflash2_for_target(
    runtime: &mut L0Runtime,
    lm_head: &LmHeadDevice,
    cfg: &ModelConfig,
    draft_path: &Path,
    target_hf_dir: &Path,
    max_ctx: usize,
) -> Result<DFlash2Runner, EngineError> {
    let ctx = runtime.context().clone();
    let lm_dtype = lm_head.dtype();
    let list = runtime.compute()?;
    let dflash2 = DFlash2Runner::load_with_ctx_and_target(
        &ctx,
        list,
        draft_path,
        Some((target_hf_dir, lm_dtype)),
        max_ctx,
    )?;
    if dflash2.config().hidden_size != cfg.hidden_size {
        return Err(EngineError::Runtime(
            "DFlash2 hidden_size mismatch with Target".into(),
        ));
    }
    Ok(dflash2)
}
