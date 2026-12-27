//! Shared causal execution boilerplate: chunked prefill loop, final RMSNorm + LM head
//! evaluation, batched decode validation, paged KV verify commit, and `DFlash2` target wiring.

use std::path::Path;

use xedeek_core::quant::kv_q4::KvQuantMode;
use xedeek_core::ModelConfig;
use xedeek_l0::{
    AttnKernels, ComputeSink, DeviceArena, ImmediateList, KernelCatalog, L0Runtime,
    PinnedHostBuffer,
};

pub(crate) use crate::causal_target::rmsnorm_f16_typed;
use crate::causal_target::{AuxCaptureBuf, DFlashTargetRef, DevSlice, MAX_VERIFY_M};
use crate::drafters::dflash2::DFlash2Runner;
use crate::kv::paged::{PagedKvDevice, PagedKvView};
use crate::linear_dispatch::LinearWeight;
use crate::lm_head::LmHeadDevice;
use crate::model_loader::{stage_embed_to_dev, QkvWeight};
use crate::multimodal::ActiveMultimodalState;
use crate::telemetry::op_profiler::{OP_TAG_ATTN_GQA, OP_TAG_NORM_RESIDUAL};
use crate::EngineError;

/// Updates contiguous L1 resident token prefix history after executing `[pos_start..pos_start+m)`.
pub(crate) fn update_l1_cached_tokens(cached: &mut Vec<i32>, pos_start: usize, tokens: &[i32]) {
    if pos_start <= cached.len() {
        cached.truncate(pos_start);
        cached.extend_from_slice(tokens);
    } else {
        cached.clear();
    }
}

/// Borrowed per-target I/O handles shared by paged-KV causal runners (`Qwen3Dense`,
/// `Qwen38Dense`, `HybridMoe`) for unified embed staging, KV reservation, and LM-head tail.
pub(crate) struct PagedIo<'a> {
    pub(crate) runtime: &'a mut L0Runtime,
    pub(crate) catalog: &'a KernelCatalog,
    pub(crate) cfg: &'a ModelConfig,
    pub(crate) kv: &'a mut PagedKvDevice,
    pub(crate) embed_tokens_f16: &'a [u8],
    pub(crate) h_embed_stage: &'a mut PinnedHostBuffer,
    pub(crate) weight_arena: &'a DeviceArena,
    pub(crate) ws_arena: &'a mut DeviceArena,
    pub(crate) d_residual: DevSlice,
    pub(crate) final_norm: DevSlice,
    pub(crate) d_norm: DevSlice,
    pub(crate) lm_head: &'a mut LmHeadDevice,
    pub(crate) aux: &'a mut AuxCaptureBuf,
    pub(crate) slot_multimodal: &'a [Option<ActiveMultimodalState>],
}

/// Borrowed handle provider for shared paged-KV forward / verify / batch-decode scaffolding.
pub(crate) trait PagedForwardTarget {
    fn paged_io(&mut self) -> PagedIo<'_>;
}

impl PagedIo<'_> {
    fn stage_embed(
        &mut self,
        slot: usize,
        pos_start: usize,
        toks: &[i32],
    ) -> Result<(), EngineError> {
        let hidden = self.cfg.hidden_size as usize;
        let list = self.runtime.compute()?;
        if pos_start != usize::MAX {
            if let Some(mm) = self.slot_multimodal.get(slot).and_then(Option::as_ref) {
                return mm.stage_1stream_to_dev(
                    self.embed_tokens_f16,
                    self.cfg.vocab_size,
                    hidden,
                    toks,
                    pos_start,
                    self.h_embed_stage,
                    self.ws_arena,
                    list,
                    self.d_residual,
                );
            }
        }
        stage_embed_to_dev(
            self.embed_tokens_f16,
            self.cfg.vocab_size,
            hidden,
            toks,
            self.h_embed_stage,
            self.ws_arena,
            list,
            self.d_residual,
        )
    }

    fn finalize_topk64(
        &mut self,
        m: usize,
        out_vals: &mut [f32],
        out_ids: &mut [i32],
    ) -> Result<(), EngineError> {
        let list = self.runtime.compute()?;
        finalize_verify_topk64(
            self.catalog,
            list,
            self.ws_arena,
            self.weight_arena,
            self.d_residual,
            self.final_norm,
            self.d_norm,
            self.lm_head,
            m,
            self.cfg.hidden_size as usize,
            self.cfg.rms_norm_eps,
            out_vals,
            out_ids,
        )
    }
}

/// Shared single-slot chunk forward pass: validate -> reserve KV -> stage embeddings ->
/// `run_layers` -> synchronize or finalize last-token RMSNorm + LM head.
#[expect(
    clippy::too_many_arguments,
    reason = "shared single-slot forward driver across paged-KV causal targets"
)]
pub(crate) fn run_paged_chunk_slot<M: PagedForwardTarget>(
    target: &mut M,
    label: &str,
    slot: usize,
    toks: &[i32],
    pos_start: usize,
    max_ctx: usize,
    max_chunk_m: usize,
    compute_last: bool,
    want_logits: bool,
    run_layers: impl FnOnce(&mut M, usize) -> Result<(), EngineError>,
) -> Result<(i32, Option<Vec<f32>>), EngineError> {
    let m = toks.len();
    {
        let mut io = target.paged_io();
        if m == 0 || m > max_chunk_m || slot >= io.kv.max_slots() || pos_start + m > max_ctx {
            return Err(EngineError::Runtime(format!(
                "{label} invalid chunk slot={slot}, m={m}, pos={pos_start}"
            )));
        }
        let list = io.runtime.compute()?;
        io.kv.ensure_tokens_slot(slot, list, pos_start + m)?;
        io.stage_embed(slot, pos_start, toks)?;
    }
    run_layers(target, m)?;
    let io = target.paged_io();
    if !compute_last {
        io.runtime.compute()?.synchronize()?;
        return Ok((0, None));
    }
    let list = io.runtime.compute()?;
    finalize_last_token_lm_head(
        io.catalog,
        list,
        io.ws_arena,
        io.weight_arena,
        io.d_residual,
        io.final_norm,
        io.d_norm,
        io.lm_head,
        m,
        io.cfg.hidden_size as usize,
        io.cfg.rms_norm_eps,
        want_logits,
    )
}

/// Shared multi-slot batched decode driver: validate -> reserve KV per slot -> stage embeddings ->
/// `run_layers` -> finalize batched Top-64 logits.
#[expect(
    clippy::too_many_arguments,
    reason = "shared multi-slot batch decode driver across paged-KV causal targets"
)]
pub(crate) fn run_paged_batch_decode<M: PagedForwardTarget>(
    target: &mut M,
    label: &str,
    slots: &[usize],
    tokens: &[i32],
    positions: &[usize],
    max_slots: usize,
    max_ctx: usize,
    out_vals: &mut [f32],
    out_ids: &mut [i32],
    run_layers: impl FnOnce(&mut M, usize) -> Result<(), EngineError>,
) -> Result<(), EngineError> {
    let b = validate_batch_decode(label, slots, tokens, positions, max_slots, max_ctx)?;
    {
        let mut io = target.paged_io();
        let list = io.runtime.compute()?;
        for i in 0..b {
            io.kv.ensure_tokens_slot(slots[i], list, positions[i] + 1)?;
        }
        io.stage_embed(0, usize::MAX, tokens)?;
    }
    run_layers(target, b)?;
    target.paged_io().finalize_topk64(b, out_vals, out_ids)
}

/// Shared speculative verification driver (`M <= MAX_VERIFY_M`): validate -> lazy aux alloc ->
/// optional `pre_stage` hook (e.g. GDN state snapshot) -> reserve Slot-0 KV -> stage embeddings ->
/// `run_layers` -> finalize Top-64 logits -> return aux device address.
#[expect(
    clippy::too_many_arguments,
    reason = "shared speculative verify driver across paged-KV causal targets"
)]
pub(crate) fn run_paged_verify_batch<M: PagedForwardTarget>(
    target: &mut M,
    label: &str,
    tokens: &[i32],
    pos_start: usize,
    max_ctx: usize,
    aux_layers_cap: usize,
    aux_layer_ids: &[u32],
    capture_aux: bool,
    out_vals: &mut [f32],
    out_ids: &mut [i32],
    pre_stage: impl FnOnce(&mut M) -> Result<(), EngineError>,
    run_layers: impl FnOnce(&mut M, usize) -> Result<(), EngineError>,
) -> Result<u64, EngineError> {
    let m = tokens.len();
    if !(1..=MAX_VERIFY_M).contains(&m) || pos_start + m > max_ctx {
        return Err(EngineError::Runtime(format!(
            "{label} verify_batch invalid m={m}, pos={pos_start}"
        )));
    }
    if capture_aux && !aux_layer_ids.is_empty() {
        let io = target.paged_io();
        let ctx = io.runtime.context().clone();
        io.aux.ensure_allocated(
            &ctx,
            MAX_VERIFY_M,
            aux_layer_ids,
            io.cfg.hidden_size as usize,
            aux_layers_cap,
        )?;
    }
    pre_stage(target)?;
    {
        let mut io = target.paged_io();
        let list = io.runtime.compute()?;
        io.kv.ensure_tokens_slot(0, list, pos_start + m)?;
        io.stage_embed(0, pos_start, tokens)?;
    }
    run_layers(target, m)?;
    let mut io = target.paged_io();
    io.finalize_topk64(m, out_vals, out_ids)?;
    Ok(io.aux.addr())
}

/// Scratch slices for [`dispatch_paged_gqa_128_block`].
#[derive(Clone, Copy)]
pub(crate) struct Gqa128Scratch {
    pub(crate) d_residual: DevSlice,
    pub(crate) d_norm: DevSlice,
    pub(crate) d_qkv: DevSlice,
    pub(crate) d_qkv_planar: DevSlice,
    pub(crate) d_q_rot: DevSlice,
    pub(crate) d_attn_out: DevSlice,
    pub(crate) rope_addrs_per_slot: [(u64, u64); MAX_VERIFY_M],
}

/// Layer weights for [`dispatch_paged_gqa_128_block`].
#[derive(Clone, Copy)]
pub(crate) struct Gqa128Layer<'a> {
    pub(crate) attn_norm: DevSlice,
    pub(crate) qkv: &'a QkvWeight,
    pub(crate) q_norm: Option<u64>,
    pub(crate) k_norm: Option<u64>,
    pub(crate) o_proj: &'a LinearWeight,
}

struct Gqa128KvCtx {
    q_norm: Option<u64>,
    k_norm: Option<u64>,
    rope_addrs_per_slot: [(u64, u64); MAX_VERIFY_M],
    kp: u64,
    ks: u64,
    vp: u64,
    vs: u64,
    n_heads: i32,
    n_kv: i32,
    eps: f32,
    kv_quant: KvQuantMode,
}

fn dispatch_paged_gqa_128_slot<S: ComputeSink + ?Sized>(
    catalog: &KernelCatalog,
    sink: &mut S,
    kv: PagedKvView<'_>,
    layer: usize,
    ctx: &Gqa128KvCtx,
    slot_pos_count: (usize, i32, i32),
    addrs: (u64, u64, u64),
) -> Result<(), EngineError> {
    let (slot, pos, count) = slot_pos_count;
    let (qkv_a, qrot_a, out_a) = addrs;
    let (cos_addr, sin_addr) = ctx
        .rope_addrs_per_slot
        .get(slot)
        .copied()
        .unwrap_or(ctx.rope_addrs_per_slot[0]);
    let pt = kv.page_table_addr_slot(slot)?;
    let attn = AttnKernels::new(catalog);
    attn.fused_qknorm_rope_kvwrite(
        sink,
        &xedeek_l0::FusedQknormRopeKvwriteParams {
            qkv: qkv_a,
            q_norm: ctx.q_norm.unwrap_or(0),
            k_norm: ctx.k_norm.unwrap_or(0),
            rope_cos: cos_addr,
            rope_sin: sin_addr,
            q_out: qrot_a,
            page_table: pt,
            k_pages: ctx.kp,
            k_scales: ctx.ks,
            v_pages: ctx.vp,
            v_scales: ctx.vs,
            pos_start_imm: pos,
            n_heads: ctx.n_heads,
            n_kv_heads: ctx.n_kv,
            eps: ctx.eps,
            ..Default::default()
        },
        count,
        ctx.kv_quant,
    )?;
    if count <= 8 {
        let (attn_pt, attn_pos) = kv
            .sparse_decode_for(layer, slot)
            .map_or((pt, pos), |s| (s.page_table_addr, s.sparse_pos_start));
        attn.gqa_flash_decoding(
            sink,
            &xedeek_l0::GqaFlashDecodeParams {
                q_rot: qrot_a,
                k_pages: ctx.kp,
                k_scales: ctx.ks,
                v_pages: ctx.vp,
                v_scales: ctx.vs,
                page_table: attn_pt,
                attn_out: out_a,
                m: count,
                pos_start_imm: attn_pos,
                n_heads: ctx.n_heads,
                n_kv_heads: ctx.n_kv,
                ..Default::default()
            },
            ctx.kv_quant,
            None,
            &[],
        )?;
    } else {
        attn.gqa_xmx_prefill_128(
            sink,
            &xedeek_l0::GqaXmxPrefill128Params {
                q_rot: qrot_a,
                k_pages: ctx.kp,
                k_scales: ctx.ks,
                v_pages: ctx.vp,
                v_scales: ctx.vs,
                page_table: pt,
                attn_out: out_a,
                m: count,
                pos_start: pos,
                n_heads: ctx.n_heads,
                n_kv_heads: ctx.n_kv,
                ..Default::default()
            },
            ctx.kv_quant,
            None,
            &[],
        )?;
    }
    Ok(())
}

/// Executes a full pre-norm paged-KV GQA-128 attention block with residual accumulation:
/// `RMSNorm -> QKV -> QK-norm + RoPE + KV-write + GQA-128 -> O-proj + residual`.
#[expect(
    clippy::too_many_arguments,
    reason = "shared GQA-128 attention block across Qwen3 dense and hybrid MoE"
)]
pub(crate) fn dispatch_paged_gqa_128_block<S: ComputeSink + ?Sized>(
    catalog: &KernelCatalog,
    weight_arena: &DeviceArena,
    ws_arena: &mut DeviceArena,
    sink: &mut S,
    kv: PagedKvView<'_>,
    layer: usize,
    cfg: &ModelConfig,
    lw: Gqa128Layer<'_>,
    ws: &Gqa128Scratch,
    m: usize,
    slots: PagedAttnSlots<'_>,
) -> Result<(), EngineError> {
    let m_i32 = m as i32;
    let hidden = cfg.hidden_size as i32;
    sink.set_profile_tag(OP_TAG_NORM_RESIDUAL);
    rmsnorm_f16_typed(
        catalog,
        sink,
        ws_arena,
        weight_arena,
        ws.d_residual,
        lw.attn_norm,
        ws.d_norm,
        m_i32,
        hidden,
        cfg.rms_norm_eps,
    )?;
    sink.set_profile_tag(OP_TAG_ATTN_GQA);
    lw.qkv.dispatch_arena(
        catalog,
        weight_arena,
        ws_arena,
        sink,
        ws.d_norm,
        ws.d_qkv,
        ws.d_qkv_planar,
        m_i32,
        cfg.q_dim() as i32,
        cfg.kv_dim() as i32,
        hidden,
    )?;
    let kv_l = kv.layer(layer)?;
    let ctx = Gqa128KvCtx {
        q_norm: lw.q_norm,
        k_norm: lw.k_norm,
        rope_addrs_per_slot: ws.rope_addrs_per_slot,
        kp: kv_l.k_pages_addr(),
        ks: kv_l.k_scales_addr(),
        vp: kv_l.v_pages_addr(),
        vs: kv_l.v_scales_addr(),
        n_heads: cfg.num_attention_heads as i32,
        n_kv: cfg.num_key_value_heads as i32,
        eps: cfg.rms_norm_eps,
        kv_quant: kv.kv_quant(),
    };
    let (qkv_b, q_b) = ((cfg.qkv_dim() as usize) * 2, (cfg.q_dim() as usize) * 2);
    let qkv_base = ws.d_qkv.checked_addr(ws_arena, m * qkv_b)?;
    let qrot_base = ws.d_q_rot.checked_addr(ws_arena, m * q_b)?;
    let out_base = ws.d_attn_out.checked_addr(ws_arena, m * q_b)?;
    match slots {
        PagedAttnSlots::Single { slot, pos_start } => dispatch_paged_gqa_128_slot(
            catalog,
            sink,
            kv,
            layer,
            &ctx,
            (slot, pos_start as i32, m_i32),
            (qkv_base, qrot_base, out_base),
        )?,
        PagedAttnSlots::Multi { slots, positions } => {
            for i in 0..m {
                let (dqkv, dq) = ((i * qkv_b) as u64, (i * q_b) as u64);
                dispatch_paged_gqa_128_slot(
                    catalog,
                    sink,
                    kv,
                    layer,
                    &ctx,
                    (slots[i], positions[i] as i32, 1),
                    (qkv_base + dqkv, qrot_base + dq, out_base + dq),
                )?;
            }
        }
    }
    lw.o_proj
        .linear_f16_residual(
            catalog,
            sink,
            weight_arena,
            ws_arena,
            (ws.d_attn_out, ws.d_residual, Some(ws.d_residual)),
            m_i32,
        )
        .map_err(EngineError::from)
}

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

/// Runs a chunked prefill loop across `tokens` in `chunk_m`-bounded chunks, forwarding
/// `compute_last` and `want_logits` only on the final chunk.
pub(crate) fn run_prefill_chunks(
    label: &str,
    tokens: &[i32],
    pos_start: usize,
    bounds: (usize, usize),
    compute_last: bool,
    want_logits: bool,
    mut run_chunk: impl FnMut(&[i32], usize, bool, bool) -> Result<(i32, Option<Vec<f32>>), EngineError>,
) -> Result<(i32, Option<Vec<f32>>), EngineError> {
    let (max_ctx, chunk_m) = bounds;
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
    ws_arena: &mut DeviceArena,
    weight_arena: &DeviceArena,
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
    list.set_profile_tag(OP_TAG_NORM_RESIDUAL);
    rmsnorm_f16_typed(
        catalog,
        list,
        ws_arena,
        weight_arena,
        d_residual.offset_bytes(last_off),
        final_norm,
        d_norm,
        1,
        hidden as i32,
        eps,
    )?;
    let norm_buf = d_norm.as_typed_ref::<u16>(ws_arena, hidden)?;
    lm_head.forward_last_token(catalog, list, norm_buf, want_logits)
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
    ws_arena: &mut DeviceArena,
    weight_arena: &DeviceArena,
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
    rmsnorm_f16_typed(
        catalog,
        list,
        ws_arena,
        weight_arena,
        d_residual,
        final_norm,
        d_norm,
        m as i32,
        hidden as i32,
        eps,
    )?;
    let norm_buf = d_norm.as_typed_ref::<u16>(ws_arena, m * hidden)?;
    lm_head.forward_verify_topk64(catalog, list, norm_buf, m, out_vals, out_ids)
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
    lm_head: &'a LmHeadDevice,
    aux: &'a AuxCaptureBuf,
    cfg: &ModelConfig,
) -> Option<DFlashTargetRef<'a>> {
    Some(DFlashTargetRef {
        runtime,
        catalog,
        embed_mmap: embed_tokens_f16,
        lm_head: lm_head.weight_ref().ok()?,
        vocab_size: cfg.vocab_size,
        active_vocab: cfg.active_lm_head_vocab,
        logits_f32_scratch: Some(lm_head.logits_f32_addr()),
        aux_hidden: aux.as_f16_ref().ok(),
    })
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

#[cfg(test)]
mod tests {
    use super::*;
    use xedeek_l0::RecordingComputeSink;

    #[test]
    fn rmsnorm_f16_typed_enforces_arena_id_and_disjoint_workspace_borrows() {
        let cat = KernelCatalog::mock_all();
        let mut sink = RecordingComputeSink::strict();

        let mut ws = DeviceArena::new();
        let x_alloc = ws.reserve(2 * 256 * 2).unwrap();
        let out_alloc = ws.reserve(2 * 256 * 2).unwrap();
        ws.materialize_synthetic(0x1000_0000).unwrap();
        sink.register_range("ws", 0x1000_0000, ws.total_reserved_bytes() as u64)
            .unwrap();

        let mut weights = DeviceArena::new();
        let w_alloc = weights.reserve(256 * 4).unwrap();
        weights.materialize_synthetic(0x2000_0000).unwrap();
        sink.register_range("w", 0x2000_0000, weights.total_reserved_bytes() as u64)
            .unwrap();

        let x = DevSlice::from_alloc(&ws, x_alloc).unwrap();
        let out = DevSlice::from_alloc(&ws, out_alloc).unwrap();
        let w = DevSlice::from_alloc(&weights, w_alloc).unwrap();
        assert_eq!(x.arena_id(), Some(ws.arena_id()));
        assert_eq!(w.arena_id(), Some(weights.arena_id()));

        // Valid disjoint workspace + weight arena launch succeeds.
        rmsnorm_f16_typed(&cat, &mut sink, &mut ws, &weights, x, w, out, 2, 256, 1e-6).unwrap();
        assert_eq!(sink.launch_count(), 1);

        // Aliased x == out inside ws_arena is rejected by ArenaAccess.
        assert!(
            rmsnorm_f16_typed(&cat, &mut sink, &mut ws, &weights, x, w, x, 2, 256, 1e-6).is_err()
        );

        // Cross-arena handle (weight slice passed as workspace x) is rejected via ArenaId.
        assert!(
            rmsnorm_f16_typed(&cat, &mut sink, &mut ws, &weights, w, w, out, 2, 256, 1e-6).is_err()
        );

        // Null DevSlice (no ArenaId) is rejected.
        assert!(rmsnorm_f16_typed(
            &cat,
            &mut sink,
            &mut ws,
            &weights,
            DevSlice::null(),
            w,
            out,
            2,
            256,
            1e-6
        )
        .is_err());

        // Stale DevSlice after ws.reset() is rejected via rotated ArenaId.
        ws.reset().unwrap();
        let _ = ws.reserve(2 * 256 * 2).unwrap();
        ws.materialize_synthetic(0x3000_0000).unwrap();
        assert!(
            rmsnorm_f16_typed(&cat, &mut sink, &mut ws, &weights, x, w, out, 2, 256, 1e-6).is_err()
        );
        assert_eq!(sink.launch_count(), 1);
    }

    #[test]
    fn dev_slice_checked_offset_and_addr_enforce_bounds_and_arena_id() {
        let mut arena_a = DeviceArena::new();
        let alloc_a = arena_a.reserve(512).unwrap();
        arena_a.materialize_synthetic(0x1000_0000).unwrap();

        let mut arena_b = DeviceArena::new();
        let _ = arena_b.reserve(512).unwrap();
        arena_b.materialize_synthetic(0x2000_0000).unwrap();

        let sl = DevSlice::from_alloc(&arena_a, alloc_a).unwrap();
        assert_eq!(sl.checked_addr(&arena_a, 512).unwrap(), sl.addr());
        let sub = sl.checked_offset_bytes(256).unwrap();
        assert_eq!(sub.inner_off(), 256);
        assert_eq!(sub.checked_addr(&arena_a, 256).unwrap(), sl.addr() + 256);

        // Null slice rejected by both checked_offset_bytes and checked_addr.
        assert!(DevSlice::null().checked_offset_bytes(0).is_err());
        assert!(DevSlice::null().checked_addr(&arena_a, 1).is_err());

        // Out-of-bounds offset and length rejected.
        assert!(sl.checked_offset_bytes(513).is_err());
        assert!(sub.checked_addr(&arena_a, 257).is_err());

        // Wrong ArenaId rejected.
        assert!(sl.checked_addr(&arena_b, 64).is_err());

        // Stale slice after reset() rejected via rotated ArenaId.
        arena_a.reset().unwrap();
        let _ = arena_a.reserve(512).unwrap();
        arena_a.materialize_synthetic(0x3000_0000).unwrap();
        assert!(sl.checked_addr(&arena_a, 64).is_err());
    }
}
