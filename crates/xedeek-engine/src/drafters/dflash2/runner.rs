//! `DFlash2Runner`: 1-pass `M=B` block-diffusion drafter with circular KV cache,
//! `40 KB` pinned embed trick, and host-pinned `DFlash2PathSelector`.

use std::path::Path;

use xedeek_core::{DFlash2Config, ModelConfig, TensorDType};
use xedeek_gpu::{
    DevBufRef, Dflash2FusedConvFinishRmsnormParams, Dflash2FusedConvProjPrepArgs,
    Dflash2FusedQkvBidirAttnParams, Dflash2FusedRmsnormConvPrepParams, Dflash2Kernels,
    Dflash2KvAppendParams, Dflash2RmsnormF32ToF16Params, Dflash2SelectorGatesArgs,
    Dflash2TopkCandidatesArgs, ImmediateList, KernelCatalog, L0Context, MiscKernels,
    PinnedHostBuffer, TypedResidual,
};

use super::loader::{
    load_dflash2_state, ConvSlices, DFlash2LoadedState, DFLASH2_MAX_CTX_CHUNK, DFLASH2_TOPK,
};
pub use crate::causal_target::DFlashTargetRef;
use crate::causal_target::DevSlice;
use crate::linear_dispatch::{dispatch_shared_gu_silu, LinearWeightRef, WeightQuant};
use crate::policy::{topk_softmax_prob, DFlash2PathSelector};
use crate::EngineError;

#[inline]
fn decode_words<T>(src: &PinnedHostBuffer, dst: &mut [T], n: usize, f: fn([u8; 4]) -> T) {
    for (d, c) in dst[..n]
        .iter_mut()
        .zip(src.as_bytes()[..n * 4].as_chunks::<4>().0)
    {
        *d = f(*c);
    }
}

#[inline]
fn embed_row<'a>(
    raw: &'a [u8],
    tok: usize,
    bytes: usize,
    err: &'static str,
) -> Result<&'a [u8], EngineError> {
    let off = tok * bytes;
    off.checked_add(bytes)
        .filter(|&e| e <= raw.len())
        .map(|e| &raw[off..e])
        .ok_or_else(|| EngineError::Runtime(err.into()))
}

#[derive(Clone, Copy)]
struct DraftLmHead<'a> {
    weights: LinearWeightRef<'a>,
    vocab_map: Option<u64>,
    vocab: i32,
    f32_scratch: Option<u64>,
}

#[derive(Clone, Copy)]
struct DraftLogitsOut {
    is_f16: bool,
    addr: u64,
    vocab_map: Option<u64>,
    vocab: i32,
}

/// 1-pass `M=B` parallel block-diffusion drafter sharing Target's `L0Context`,
/// `embed_tokens` mmap, and `lm_head` weights.
pub struct DFlash2Runner {
    st: DFlash2LoadedState,
    ctx_valid_start: usize,
    ctx_len: usize,
    mask_prefilled: bool,
    last_topk_vals: Vec<f32>,
    last_topk_ids: Vec<i32>,
    last_selector_gates: Vec<f32>,
}

impl DFlash2Runner {
    /// Loads a DFlash2 HuggingFace Safetensors directory using an explicit `L0Context` and
    /// `ImmediateList`, optionally synthesizing a pruned `32K` draft LM head from
    /// `target_lm_source` when the drafter omits its own `lm_head.weight` and Target uses `Q8_0`.
    pub(crate) fn load_with_ctx_and_target(
        ctx: &L0Context,
        list: &mut ImmediateList,
        hf_dir: impl AsRef<Path>,
        target_lm_source: Option<(&Path, TensorDType)>,
        max_ctx: usize,
    ) -> Result<Self, EngineError> {
        let st = load_dflash2_state(ctx, list, hf_dir.as_ref(), target_lm_source, max_ctx)?;
        let b = st.ext.block_size as usize;
        let sel_rank = st.selector.as_ref().map_or(1, DFlash2PathSelector::rank);
        Ok(Self {
            st,
            ctx_valid_start: 0,
            ctx_len: 0,
            mask_prefilled: false,
            last_topk_vals: vec![0.0; b * DFLASH2_TOPK],
            last_topk_ids: vec![0; b * DFLASH2_TOPK],
            last_selector_gates: vec![0.0; b * sel_rank],
        })
    }

    /// Returns the draft model configuration.
    #[must_use]
    pub const fn config(&self) -> &ModelConfig {
        &self.st.cfg
    }
    /// Returns the DFlash2 drafter configuration metadata.
    #[must_use]
    pub const fn dflash2_config(&self) -> &DFlash2Config {
        &self.st.ext
    }
    /// Returns maximum context length configured for this draft runner.
    #[must_use]
    pub const fn max_ctx(&self) -> usize {
        self.st.max_ctx
    }
    /// Returns capacity of the circular context KV cache.
    #[must_use]
    pub const fn kv_ring_cap(&self) -> usize {
        self.st.kv_ring_cap
    }
    /// Returns current populated context length.
    #[must_use]
    pub const fn ctx_len(&self) -> usize {
        self.ctx_len
    }
    /// Returns speculative draft block size `B`.
    #[must_use]
    pub const fn block_size(&self) -> usize {
        self.st.ext.block_size as usize
    }
    /// Returns whether the host speculative path selector is active.
    #[must_use]
    pub const fn has_selector(&self) -> bool {
        self.st.selector.is_some()
    }
    /// Returns whether this drafter uses its own (embedded or pruned) LM head weights.
    #[must_use]
    pub const fn has_own_lm_head(&self) -> bool {
        self.st.has_own_lm_head
    }
    /// Returns the `draft_id -> target_id` mapping table when using a pruned draft LM head.
    #[must_use]
    pub fn draft_vocab_map(&self) -> &[u32] {
        &self.st.draft_to_target
    }
    /// Returns host memory footprint of selector tables in bytes.
    #[must_use]
    pub const fn host_selector_bytes(&self) -> u64 {
        self.st.host_selector_bytes
    }
    /// Returns flattened `[B, selector_rank]` gate activations from the last draft step.
    #[must_use]
    pub fn last_selector_gates(&self) -> &[f32] {
        &self.last_selector_gates
    }
    /// Splits immutable draft output slices from mutable selector access to avoid per-step clones.
    #[must_use]
    pub fn draft_outputs_and_selector_mut(
        &mut self,
    ) -> (
        &[f32],
        &[i32],
        &[f32],
        Option<&mut DFlash2PathSelector<'static>>,
    ) {
        (
            &self.last_topk_vals,
            &self.last_topk_ids,
            &self.last_selector_gates,
            self.st.selector.as_mut(),
        )
    }
    /// Returns Target layer indices whose hidden states are captured into aux features.
    #[must_use]
    pub fn aux_layer_ids(&self) -> Vec<u32> {
        self.st.cfg.aux_layers().to_vec()
    }
    /// Returns total device VRAM footprint of weights, ring KV, and workspaces in bytes.
    #[must_use]
    pub const fn vram_bytes(&self) -> u64 {
        self.st.vram_bytes
    }
    /// Resets DFlash2 circular context KV length to `0`.
    pub fn reset_context(&mut self) {
        self.ctx_valid_start = 0;
        self.ctx_len = 0;
    }

    /// Projects `[m, num_aux * hidden]` Target aux states -> `[m, hidden]` FP16 into `d_ctx_fc_out`.
    pub fn project_aux_chunk(
        &mut self,
        catalog: &KernelCatalog,
        list: &mut ImmediateList,
        aux_hidden: DevBufRef<'_, u16>,
        m: usize,
    ) -> Result<DevSlice, EngineError> {
        if m == 0 || m > DFLASH2_MAX_CTX_CHUNK {
            return Err(EngineError::Runtime(format!(
                "DFlash2 project_aux_chunk invalid m={m}"
            )));
        }
        let h = self.st.cfg.hidden_size as usize;
        let has_hn = self.st.d_hidden_norm.addr() != 0;
        let lin_out_slice = if has_hn {
            self.st.ws.ctx_fc_tmp
        } else {
            self.st.ws.ctx_fc_out
        };
        let out_buf = lin_out_slice.as_typed_mut::<u16>(&mut self.st.workspace_arena, m * h)?;
        self.st.d_fc.borrow(&self.st.weight_arena)?.dispatch(
            catalog,
            list,
            aux_hidden,
            out_buf,
            TypedResidual::None,
            m as i32,
        )?;
        if has_hn {
            crate::causal_target::rmsnorm_f16_typed(
                catalog,
                list,
                &mut self.st.workspace_arena,
                &self.st.weight_arena,
                self.st.ws.ctx_fc_tmp,
                self.st.d_hidden_norm,
                self.st.ws.ctx_fc_out,
                m as i32,
                self.st.cfg.hidden_size as i32,
                self.st.cfg.rms_norm_eps,
            )?;
        }
        Ok(self.st.ws.ctx_fc_out)
    }

    /// Projects `m` Target aux hidden states and appends K/V into DFlash2 circular context KV.
    pub fn append_context_aux(
        &mut self,
        catalog: &KernelCatalog,
        list: &mut ImmediateList,
        aux_hidden: DevBufRef<'_, u16>,
        m: usize,
        pos_start: usize,
    ) -> Result<(), EngineError> {
        if m == 0 {
            return Ok(());
        }
        if pos_start + m > self.st.max_ctx {
            return Err(EngineError::Runtime(
                "DFlash2 append_context_aux exceeded max_ctx".into(),
            ));
        }
        let fc_in = (self.st.cfg.mtp.num_aux_layers * self.st.cfg.hidden_size) as usize;
        let start_off = m.saturating_sub(self.st.kv_ring_cap);
        let chunk_cap = DFLASH2_MAX_CTX_CHUNK.min(self.st.kv_ring_cap);
        let mut off = start_off;
        while off < m {
            let cm = (m - off).min(chunk_cap);
            let aux_chunk = aux_hidden.subslice(off * fc_in, cm * fc_in)?;
            let fc_out = self.project_aux_chunk(catalog, list, aux_chunk, cm)?;
            self.append_projected_chunk_layers(catalog, list, fc_out, cm, pos_start + off)?;
            off += cm;
        }
        if pos_start != self.ctx_len {
            self.ctx_valid_start = pos_start + start_off;
        }
        self.ctx_len = pos_start + m;
        self.ctx_valid_start = self
            .ctx_valid_start
            .max(self.ctx_len.saturating_sub(self.st.kv_ring_cap));
        Ok(())
    }

    fn append_projected_chunk_layers(
        &mut self,
        cat: &KernelCatalog,
        list: &mut ImmediateList,
        fc_out: DevSlice,
        cm: usize,
        pos_start: usize,
    ) -> Result<(), EngineError> {
        let st = &mut self.st;
        let (h, q_dim, kv_dim) = (
            st.cfg.hidden_size as usize,
            st.cfg.q_dim() as usize,
            st.cfg.kv_dim() as usize,
        );
        for (l, &lw) in st.layers.iter().enumerate() {
            let kv_w_off = lw.qkv.quant.qweight_bytes(q_dim, h);
            let kv_s_off = lw.qkv.quant.scale_bytes(q_dim, h);
            {
                let mut scope = st.workspace_arena.disjoint_scope();
                let x = fc_out.borrow_ref::<u16>(&mut scope, cm * h)?;
                let out = st
                    .ws
                    .ctx_kv_tmp
                    .borrow_mut::<u16>(&mut scope, cm * 2 * kv_dim)?;
                LinearWeightRef::from_slices(
                    lw.qkv.quant,
                    &st.weight_arena,
                    lw.qkv.w.offset_bytes(kv_w_off),
                    lw.qkv.s.offset_bytes(kv_s_off),
                    1.0,
                    (2 * kv_dim) as i32,
                    h as i32,
                )?
                .dispatch(cat, list, x, out, TypedResidual::None, cm as i32)?;
            }
            Dflash2Kernels::new(cat).dflash2_kv_append(
                list,
                &Dflash2KvAppendParams {
                    kv_in: st.ws.ctx_kv_tmp.addr(),
                    k_norm: lw.k_norm.opt_addr().unwrap_or(0),
                    rope_lo: st.ws.rope_lo.addr(),
                    rope_hi: st.ws.rope_hi.addr(),
                    k_ctx: st.d_k_ctx[l].addr(),
                    v_ctx: st.d_v_ctx[l].addr(),
                    m: cm as i32,
                    pos_start: pos_start as i32,
                    n_kv_heads: st.cfg.num_key_value_heads as i32,
                    kv_ring_cap: st.kv_ring_cap as i32,
                    rms_eps: st.cfg.rms_norm_eps,
                    ..Default::default()
                },
            )?;
        }
        Ok(())
    }

    /// Runner-agnostic `draft_step` accepting [`DFlashTargetRef`] so all target families share [`DFlash2Runner`].
    #[expect(
        clippy::too_many_arguments,
        reason = "public draft-step API shared across target runners"
    )]
    pub fn draft_step_ref(
        &mut self,
        target: &mut DFlashTargetRef<'_>,
        anchor_token: i32,
        pos_start: usize,
        num_draft_tokens: usize,
        out_draft_tokens: &mut [i32],
        out_step_probs: Option<&mut [f32]>,
        run_selector: bool,
    ) -> Result<(), EngineError> {
        let b = self.st.ext.block_size as usize;
        let steps = num_draft_tokens.min(b - 1);
        if steps == 0 {
            return Ok(());
        }
        if pos_start + b > self.st.max_ctx {
            return Err(EngineError::Runtime(
                "DFlash2 draft_step exceeded max_ctx".into(),
            ));
        }

        let eff_swa = self.prepare_draft_embed_and_ctrl(target, anchor_token, pos_start, b)?;
        let (topk_n, rank) = self.run_draft_gpu_pass(target, b, steps, eff_swa)?;
        self.decode_and_select_draft(
            anchor_token,
            (steps, topk_n, rank),
            out_draft_tokens,
            out_step_probs,
            run_selector,
        )
    }

    fn prepare_draft_embed_and_ctrl(
        &mut self,
        target: &DFlashTargetRef<'_>,
        anchor_token: i32,
        pos_start: usize,
        b: usize,
    ) -> Result<usize, EngineError> {
        let emb_bytes = (self.st.cfg.hidden_size as usize) * 2;
        let dst = self.st.h_embed_block.as_bytes_mut();
        if !self.mask_prefilled {
            let mid = self.st.ext.mask_token_id;
            let mask_tok = if mid > 0 && mid < target.vocab_size {
                mid as usize
            } else {
                0
            };
            let row = embed_row(
                target.embed_mmap,
                mask_tok,
                emb_bytes,
                "DFlash2 mask embed slice out of bounds",
            )?;
            for slot in 1..b {
                dst[slot * emb_bytes..(slot + 1) * emb_bytes].copy_from_slice(row);
            }
            self.mask_prefilled = true;
        }
        let anchor_tok = anchor_token.clamp(0, target.vocab_size.saturating_sub(1) as i32) as usize;
        let arow = embed_row(
            target.embed_mmap,
            anchor_tok,
            emb_bytes,
            "DFlash2 anchor embed slice out of bounds",
        )?;
        dst[..emb_bytes].copy_from_slice(arow);

        let valid_span = self.ctx_len.saturating_sub(self.ctx_valid_start);
        let eff_ctx_len = if valid_span > 0 { self.ctx_len } else { 0 };
        let swa = self.st.ext.sliding_window as usize;
        let eff_swa = if swa > 0 {
            swa.min(valid_span)
        } else {
            valid_span
        };
        let mut ctrl = [0u8; 8];
        ctrl[0..4].copy_from_slice(&(pos_start as i32).to_le_bytes());
        ctrl[4..8].copy_from_slice(&(eff_ctx_len as i32).to_le_bytes());
        self.st.h_draft_ctrl.write_bytes(&ctrl)?;
        Ok(eff_swa)
    }

    fn dispatch_draft_lm_head(
        &mut self,
        cat: &KernelCatalog,
        list: &mut ImmediateList,
        target_lm: (LinearWeightRef<'_>, u32, Option<u64>),
        b: usize,
        steps: usize,
    ) -> Result<DraftLogitsOut, EngineError> {
        let (target_lm_head, target_active_vocab, target_f32_scratch) = target_lm;
        let st = &mut self.st;
        let h = st.cfg.hidden_size as usize;
        let ws = st.ws;
        let lm = if st.has_own_lm_head {
            DraftLmHead {
                weights: st.d_lm_head.borrow(&st.weight_arena)?,
                vocab_map: st.d_draft_vocab_map.opt_addr(),
                vocab: st.cfg.active_lm_head_vocab as i32,
                f32_scratch: target_f32_scratch,
            }
        } else {
            DraftLmHead {
                weights: target_lm_head,
                vocab_map: None,
                vocab: target_active_vocab as i32,
                f32_scratch: target_f32_scratch,
            }
        };
        match lm.weights.quant() {
            WeightQuant::F16 | WeightQuant::W4A16G128 | WeightQuant::Nvfp4G16 => {
                let mut scope = st.workspace_arena.disjoint_scope();
                let x = ws.norm.borrow_ref::<u16>(&mut scope, steps * h)?;
                let out = ws
                    .logits_f16
                    .borrow_mut::<u16>(&mut scope, steps * (lm.vocab as usize))?;
                lm.weights
                    .dispatch(cat, list, x, out, TypedResidual::None, steps as i32)?;
                Ok(DraftLogitsOut {
                    is_f16: true,
                    addr: ws.logits_f16.addr(),
                    vocab_map: lm.vocab_map,
                    vocab: lm.vocab,
                })
            }
            WeightQuant::Q8G128
            | WeightQuant::Mxfp8G32
            | WeightQuant::Fp8E4M3
            | WeightQuant::Q6K
            | WeightQuant::Q5K
            | WeightQuant::Iq4Xs
            | WeightQuant::Q3K
            | WeightQuant::Iq3Xxs
            | WeightQuant::Iq3S
                if st.has_own_lm_head =>
            {
                let mut scope = st.workspace_arena.disjoint_scope();
                let x = ws.norm.borrow_ref::<u16>(&mut scope, steps * h)?;
                let out = ws
                    .logits_f16
                    .borrow_mut::<u16>(&mut scope, steps * (lm.vocab as usize))?;
                lm.weights
                    .dispatch(cat, list, x, out, TypedResidual::None, steps as i32)?;
                Ok(DraftLogitsOut {
                    is_f16: true,
                    addr: ws.logits_f16.addr(),
                    vocab_map: lm.vocab_map,
                    vocab: lm.vocab,
                })
            }
            q @ (WeightQuant::Q8G128
            | WeightQuant::Mxfp8G32
            | WeightQuant::Fp8E4M3
            | WeightQuant::Q6K
            | WeightQuant::Q5K
            | WeightQuant::Iq4Xs
            | WeightQuant::Q3K
            | WeightQuant::Iq3Xxs
            | WeightQuant::Iq3S) => {
                let out = lm
                    .f32_scratch
                    .or_else(|| (steps * 2 <= b).then_some(ws.logits_f16.addr()))
                    .ok_or_else(|| {
                        EngineError::Runtime(format!(
                            "DFlash2 shared {q:?} LM head requires logits_f32_scratch"
                        ))
                    })?;
                crate::lm_head::dispatch_lm_head_f32(
                    cat,
                    list,
                    q,
                    ws.norm.addr(),
                    lm.weights.weight_addr(),
                    lm.weights.scale_addr(),
                    out,
                    (steps as i32, lm.vocab, h as i32),
                )?;
                Ok(DraftLogitsOut {
                    is_f16: false,
                    addr: out,
                    vocab_map: None,
                    vocab: lm.vocab,
                })
            }
            other @ WeightQuant::W4A16G32Asym => Err(EngineError::Runtime(format!(
                "DFlash2 unsupported LM head quant {other:?}"
            ))),
        }
    }

    fn copy_draft_outputs_d2h(
        &mut self,
        cat: &KernelCatalog,
        list: &mut ImmediateList,
        steps: usize,
    ) -> Result<(usize, usize), EngineError> {
        let h = self.st.cfg.hidden_size as usize;
        let ws = self.st.ws;
        let topk_n = steps * DFLASH2_TOPK;
        let st = &mut self.st;
        ws.topk_vals.copy_d2h(
            &st.workspace_arena,
            list,
            &mut st.h_topk_vals,
            0,
            topk_n * 4,
            None,
            &[],
        )?;
        ws.topk_ids.copy_d2h(
            &st.workspace_arena,
            list,
            &mut st.h_topk_ids,
            0,
            topk_n * 4,
            None,
            &[],
        )?;
        let rank = st.selector.as_ref().map_or(0, DFlash2PathSelector::rank);
        if rank > 0 {
            Dflash2Kernels::new(cat).dflash2_selector_gates(
                list,
                &Dflash2SelectorGatesArgs {
                    final_hidden: ws.norm.addr(),
                    h_proj: st.d_selector_h_proj.addr(),
                    out_gates: ws.sel_gates.addr(),
                    steps: steps as i32,
                    rank: rank as i32,
                    hidden: h as i32,
                },
            )?;
            ws.sel_gates.copy_d2h(
                &st.workspace_arena,
                list,
                &mut st.h_selector_gates,
                0,
                steps * rank * 4,
                None,
                &[],
            )?;
        }
        list.synchronize()?;
        Ok((topk_n, rank))
    }

    fn run_draft_gpu_pass(
        &mut self,
        target: &mut DFlashTargetRef<'_>,
        b: usize,
        steps: usize,
        eff_swa: usize,
    ) -> Result<(usize, usize), EngineError> {
        let h = self.st.cfg.hidden_size as usize;
        let emb_bytes = h * 2;
        let target_lm = (
            target.lm_head,
            target.active_vocab,
            target.logits_f32_scratch,
        );
        let cat = target.catalog;
        let list = target.runtime.compute()?;
        let ws = self.st.ws;
        let arena = &mut self.st.workspace_arena;
        ws.ctrl
            .copy_h2d(arena, list, &self.st.h_draft_ctrl, 0, 8, None, &[])?;
        ws.norm.copy_h2d(
            arena,
            list,
            &self.st.h_embed_block,
            0,
            b * emb_bytes,
            None,
            &[],
        )?;
        MiscKernels::new(cat).f16_to_f32(
            list,
            ws.norm.addr(),
            ws.residual.addr(),
            (b * h) as u64,
            None,
            &[],
        )?;
        self.run_drafter_layers(cat, list, b, steps, eff_swa)?;

        let logits = self.dispatch_draft_lm_head(cat, list, target_lm, b, steps)?;
        Dflash2Kernels::new(cat).dflash2_topk_candidates(
            list,
            &Dflash2TopkCandidatesArgs {
                is_f16: logits.is_f16,
                logits: logits.addr,
                out_vals: ws.topk_vals.addr(),
                out_ids: ws.topk_ids.addr(),
                draft_vocab_map: logits.vocab_map,
                scratch_vals: ws.topk_svals.addr(),
                scratch_ids: ws.topk_sids.addr(),
                block_size: steps as i32,
                vocab: logits.vocab,
            },
        )?;
        self.copy_draft_outputs_d2h(cat, list, steps)
    }

    fn decode_and_select_draft(
        &mut self,
        anchor_token: i32,
        (steps, topk_n, rank): (usize, usize, usize),
        out_draft_tokens: &mut [i32],
        mut out_step_probs: Option<&mut [f32]>,
        run_selector: bool,
    ) -> Result<(), EngineError> {
        let st = &mut self.st;
        decode_words(
            &st.h_topk_vals,
            &mut self.last_topk_vals,
            topk_n,
            f32::from_le_bytes,
        );
        decode_words(
            &st.h_topk_ids,
            &mut self.last_topk_ids,
            topk_n,
            i32::from_le_bytes,
        );
        if rank > 0 {
            decode_words(
                &st.h_selector_gates,
                &mut self.last_selector_gates,
                steps * rank,
                f32::from_le_bytes,
            );
        }

        if run_selector {
            if let Some(sel) = st.selector.as_mut() {
                let lim = (st.ext.selector_top_k as usize).max(1);
                let res = sel.select_greedy(
                    anchor_token,
                    &self.last_topk_ids[..topk_n],
                    &self.last_topk_vals[..topk_n],
                    &self.last_selector_gates[..steps * rank],
                    steps,
                    DFLASH2_TOPK,
                    lim,
                    out_step_probs.as_deref_mut(),
                )?;
                out_draft_tokens[..steps].copy_from_slice(&res.token_ids[..steps]);
                return Ok(());
            }
        }
        for t in 0..steps {
            let row = t * DFLASH2_TOPK;
            out_draft_tokens[t] = self.last_topk_ids[row];
            if let Some(probs) = out_step_probs.as_deref_mut().filter(|p| t < p.len()) {
                probs[t] = topk_softmax_prob(&self.last_topk_vals[row..row + DFLASH2_TOPK], 0);
            }
        }
        Ok(())
    }

    fn conv_prep(
        &self,
        cat: &KernelCatalog,
        list: &mut ImmediateList,
        conv: Option<ConvSlices>,
        run: bool,
    ) -> Result<DevSlice, EngineError> {
        let ws = self.st.ws;
        let Some(c) = conv else {
            return Ok(ws.norm);
        };
        if run {
            Dflash2Kernels::new(cat).dflash2_fused_conv_proj_prep(
                list,
                &Dflash2FusedConvProjPrepArgs {
                    norm_x: ws.norm.addr(),
                    conv_base: c.base.addr(),
                    conv_proj_w: c.proj.w.addr(),
                    conv_proj_s: c.proj.s.addr(),
                    out_delta_kernels: ws.conv_delta.addr(),
                    out_conv_f16: ws.conv_tmp.addr(),
                    block_size: self.st.ext.block_size as i32,
                    hidden: self.st.cfg.hidden_size as i32,
                },
            )?;
        }
        Ok(ws.conv_tmp)
    }

    fn finish_conv(
        &self,
        cat: &KernelCatalog,
        list: &mut ImmediateList,
        conv: Option<ConvSlices>,
        next_norm: u64,
        rows: (i32, i32),
    ) -> Result<(), EngineError> {
        let (st, ws) = (&self.st, self.st.ws);
        let h = st.cfg.hidden_size as i32;
        Dflash2Kernels::new(cat).dflash2_fused_conv_finish_rmsnorm(
            list,
            &Dflash2FusedConvFinishRmsnormParams {
                x_in: ws.conv_tmp.addr(),
                base_kernel_finish: conv
                    .map_or(0, |c| c.base.offset_bytes((h as usize) * 4).addr()),
                delta_kernels: conv.map_or(0, |_| ws.conv_delta.addr()),
                residual_f32: ws.residual.addr(),
                norm_w: next_norm,
                out_norm_f16: ws.norm.addr(),
                block_size: st.ext.block_size as i32,
                hidden: h,
                norm_row_offset: rows.0,
                norm_rows: rows.1,
                eps: st.cfg.rms_norm_eps,
                ..Default::default()
            },
        )?;
        Ok(())
    }

    fn run_drafter_layers(
        &mut self,
        cat: &KernelCatalog,
        list: &mut ImmediateList,
        b: usize,
        steps: usize,
        eff_swa: usize,
    ) -> Result<(), EngineError> {
        let ws = self.st.ws;
        let (n_layers, h, eps, b_i32) = (
            self.st.layers.len(),
            self.st.cfg.hidden_size as i32,
            self.st.cfg.rms_norm_eps,
            b as i32,
        );
        if n_layers == 0 {
            let res_off = ws.residual.offset_bytes((h as usize) * 4).addr();
            return Dflash2Kernels::new(cat)
                .dflash2_rmsnorm_f32_to_f16(
                    list,
                    &Dflash2RmsnormF32ToF16Params {
                        x_f32: res_off,
                        weight: self.st.d_final_norm.addr(),
                        out_f16: ws.norm.addr(),
                        hidden: h,
                        eps,
                        ..Default::default()
                    },
                    steps as i32,
                )
                .map_err(EngineError::from);
        }

        let gated_conv = self.st.ext.gated_conv_enabled();
        let lw0 = self.st.layers[0];
        let ac0 = (gated_conv && lw0.attn_conv.is_active()).then_some(lw0.attn_conv);
        self.prepare_drafter_layer0(cat, list, lw0.attn_norm.addr(), ac0, b_i32)?;

        for l in 0..n_layers {
            self.run_drafter_layer(cat, list, l, b_i32, steps as i32, eff_swa as i32)?;
        }
        Ok(())
    }

    fn run_drafter_layer(
        &mut self,
        cat: &KernelCatalog,
        list: &mut ImmediateList,
        l: usize,
        b_i32: i32,
        steps_i32: i32,
        eff_swa_i32: i32,
    ) -> Result<(), EngineError> {
        let ws = self.st.ws;
        let (n_layers, h, inter) = (
            self.st.layers.len(),
            self.st.cfg.hidden_size as i32,
            self.st.cfg.intermediate_size as i32,
        );
        let (n_heads, n_kv) = (
            self.st.cfg.num_attention_heads as i32,
            self.st.cfg.num_key_value_heads as i32,
        );
        let (eps, causal_blk, gated_conv) = (
            self.st.cfg.rms_norm_eps,
            self.st.ext.causal_block_enabled(),
            self.st.ext.gated_conv_enabled(),
        );
        let lw = self.st.layers[l];
        let ac = (gated_conv && lw.attn_conv.is_active()).then_some(lw.attn_conv);
        let attn_in = self.conv_prep(cat, list, ac, l > 0)?;
        lw.qkv.linear_f16(
            cat,
            list,
            &self.st.weight_arena,
            &mut self.st.workspace_arena,
            (attn_in, ws.qkv),
            b_i32,
        )?;
        Dflash2Kernels::new(cat).dflash2_fused_qkv_bidir_attn_dev(
            list,
            &Dflash2FusedQkvBidirAttnParams {
                qkv: ws.qkv.addr(),
                q_norm: lw.q_norm.opt_addr().unwrap_or(0),
                k_norm: lw.k_norm.opt_addr().unwrap_or(0),
                rope_lo: ws.rope_lo.addr(),
                rope_hi: ws.rope_hi.addr(),
                k_ctx: self.st.d_k_ctx[l].addr(),
                v_ctx: self.st.d_v_ctx[l].addr(),
                attn_out: ws.attn_out.addr(),
                pos_ctx_dev: ws.ctrl.addr(),
                block_size: b_i32,
                n_heads,
                n_kv_heads: n_kv,
                eff_window: eff_swa_i32,
                kv_ring_cap: self.st.kv_ring_cap as i32,
                causal_block: u32::from(causal_blk),
                rms_eps: eps,
                ..Default::default()
            },
        )?;
        lw.o.linear_f16(
            cat,
            list,
            &self.st.weight_arena,
            &mut self.st.workspace_arena,
            (ws.attn_out, ws.conv_tmp),
            b_i32,
        )?;
        self.finish_conv(cat, list, ac, lw.mlp_norm.addr(), (0, b_i32))?;

        let mc = (gated_conv && lw.mlp_conv.is_active()).then_some(lw.mlp_conv);
        let mlp_in = self.conv_prep(cat, list, mc, true)?;
        dispatch_shared_gu_silu(
            cat,
            list,
            lw.gate_up.quant,
            mlp_in.addr(),
            lw.gate_up.w.addr(),
            lw.gate_up.s.addr(),
            0,
            None,
            ws.mlp_mid.addr(),
            b_i32,
            inter,
            h,
        )?;
        lw.down.linear_f16(
            cat,
            list,
            &self.st.weight_arena,
            &mut self.st.workspace_arena,
            (ws.mlp_mid, ws.conv_tmp),
            b_i32,
        )?;
        let (next_norm, rows) = if l + 1 < n_layers {
            (self.st.layers[l + 1].attn_norm.addr(), (0, b_i32))
        } else {
            (self.st.d_final_norm.addr(), (1, steps_i32))
        };
        self.finish_conv(cat, list, mc, next_norm, rows)
    }

    fn prepare_drafter_layer0(
        &self,
        cat: &KernelCatalog,
        list: &mut ImmediateList,
        attn_norm: u64,
        ac0: Option<ConvSlices>,
        b_i32: i32,
    ) -> Result<(), EngineError> {
        let ws = self.st.ws;
        Dflash2Kernels::new(cat).dflash2_fused_rmsnorm_conv_prep(
            list,
            &Dflash2FusedRmsnormConvPrepParams {
                residual_f32: ws.residual.addr(),
                norm_w: attn_norm,
                conv_base: ac0.map_or(0, |c| c.base.addr()),
                conv_proj_w: ac0.map_or(0, |c| c.proj.w.addr()),
                conv_proj_s: ac0.map_or(0, |c| c.proj.s.addr()),
                out_delta_kernels: ws.conv_delta.addr(),
                out_conv_f16: if ac0.is_some() {
                    ws.conv_tmp.addr()
                } else {
                    ws.norm.addr()
                },
                out_norm_f16: if ac0.is_some() { ws.norm.addr() } else { 0 },
                hidden: self.st.cfg.hidden_size as i32,
                eps: self.st.cfg.rms_norm_eps,
                ..Default::default()
            },
            b_i32,
        )?;
        Ok(())
    }
}
