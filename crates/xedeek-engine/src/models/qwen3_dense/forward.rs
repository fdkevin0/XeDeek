//! Unified batched forward pass (`M=1` decode, `M>8` XMX-128 prefill, `M<=8` Top-64 verify,
//! and `B`-slot continuous batching) for dense Qwen3 (`0.6B` / `8B` / `14B`).

use xedeek_runtime::telemetry::ModelRuntimeInfo;

use crate::causal_target::{PrefixRestore, MAX_VERIFY_M};
use crate::lm_head::WeightQuant;
use crate::models::causal::{
    commit_paged_verify, dispatch_paged_gqa_128_block, run_paged_batch_decode,
    run_paged_chunk_slot, run_paged_verify_batch, run_prefill_chunks, Gqa128Layer, Gqa128Scratch,
    PagedAttnSlots, PagedForwardTarget, PagedIo,
};
use crate::models::nvme_cache::{restore_paged_kv_nvme_slot, save_paged_kv_nvme_slot};
use crate::qwen3_dense::loader::DenseLoaded;
use crate::EngineError;

#[derive(Clone, Copy)]
enum DenseExecMode<'a> {
    Single {
        slot: usize,
        pos_start: usize,
        capture_aux: bool,
    },
    Multi {
        slots: &'a [usize],
        positions: &'a [usize],
    },
}

impl PagedForwardTarget for DenseLoaded {
    fn paged_io(&mut self) -> PagedIo<'_> {
        PagedIo {
            runtime: &mut self.runtime,
            catalog: &self.catalog,
            cfg: &self.cfg,
            kv: &mut self.kv,
            embed_tokens_f16: &self.embed_tokens_f16,
            h_embed_stage: &mut self.ws.h_embed_stage,
            ws_arena: &mut self.ws_arena,
            d_residual: self.ws.d_residual,
            final_norm: self.final_norm,
            d_norm: self.ws.d_norm,
            lm_head: &mut self.lm_head,
            aux: &mut self.aux,
        }
    }
}

impl DenseLoaded {
    pub(crate) fn runtime_info(&self) -> ModelRuntimeInfo {
        let has_nvfp4 = self.layers.iter().any(|lw| {
            lw.qkv.quant == WeightQuant::Nvfp4G16
                || lw.o_proj.quant == WeightQuant::Nvfp4G16
                || lw.mlp.is_nvfp4()
        });
        ModelRuntimeInfo {
            model_name: self.model_name.clone(),
            max_ctx: self.max_ctx as i32,
            hot_cap: 0,
            num_experts: 0,
            moe_quant: if has_nvfp4 {
                "dense_nvfp4".into()
            } else {
                "dense_w4a16".into()
            },
            vram_used_bytes: self.vram_used_bytes + self.aux.vram_bytes(),
            vram_cap_bytes: 0,
            dflash2_enabled: false,
        }
    }

    pub(crate) fn forward_chunk(
        &mut self,
        toks: &[i32],
        pos_start: usize,
        compute_last: bool,
        want_logits: bool,
        capture_aux: bool,
    ) -> Result<(i32, Option<Vec<f32>>), EngineError> {
        self.forward_chunk_slot(0, toks, pos_start, compute_last, want_logits, capture_aux)
    }

    pub(crate) fn forward_chunk_slot(
        &mut self,
        slot: usize,
        toks: &[i32],
        pos_start: usize,
        compute_last: bool,
        want_logits: bool,
        capture_aux: bool,
    ) -> Result<(i32, Option<Vec<f32>>), EngineError> {
        let (max_ctx, chunk_m) = (self.max_ctx, self.prefill_chunk_m);
        run_paged_chunk_slot(
            self,
            "qwen3_dense",
            slot,
            toks,
            pos_start,
            max_ctx,
            chunk_m,
            compute_last,
            want_logits,
            |this, m| {
                this.run_layers_mode(
                    m,
                    DenseExecMode::Single {
                        slot,
                        pos_start,
                        capture_aux,
                    },
                )
            },
        )
    }

    pub(crate) fn prefill(
        &mut self,
        prompt_ids: &[i32],
        pos_start: usize,
        compute_last: bool,
        want_logits: bool,
    ) -> Result<(i32, Option<Vec<f32>>), EngineError> {
        let (max_ctx, chunk_m) = (self.max_ctx, self.prefill_chunk_m);
        run_prefill_chunks(
            "Qwen3DenseTarget",
            prompt_ids,
            pos_start,
            max_ctx,
            chunk_m,
            compute_last,
            want_logits,
            |chunk, pos, comp_last, logits| {
                self.forward_chunk(chunk, pos, comp_last, logits, false)
            },
        )
    }

    pub(crate) fn verify_batch_topk64(
        &mut self,
        tokens: &[i32],
        pos_start: usize,
        aux_layer_ids: &[u32],
        capture_aux: bool,
        out_vals: &mut [f32],
        out_ids: &mut [i32],
    ) -> Result<u64, EngineError> {
        let (max_ctx, aux_cap) = (self.max_ctx, self.layers.len() + 1);
        let do_aux = capture_aux && !aux_layer_ids.is_empty();
        let aux_addr = run_paged_verify_batch(
            self,
            "qwen3_dense",
            tokens,
            pos_start,
            max_ctx,
            aux_cap,
            aux_layer_ids,
            do_aux,
            out_vals,
            out_ids,
            |_| Ok(()),
            |this, m| {
                this.run_layers_mode(
                    m,
                    DenseExecMode::Single {
                        slot: 0,
                        pos_start,
                        capture_aux: do_aux,
                    },
                )
            },
        )?;
        self.last_verify_pos_start = pos_start;
        self.last_verify_m = tokens.len();
        Ok(aux_addr)
    }

    pub(crate) fn forward_batch_decode(
        &mut self,
        slots: &[usize],
        tokens: &[i32],
        positions: &[usize],
        out_vals: &mut [f32],
        out_ids: &mut [i32],
    ) -> Result<(), EngineError> {
        let (max_slots, max_ctx) = (self.kv.max_slots().min(MAX_VERIFY_M), self.max_ctx);
        run_paged_batch_decode(
            self,
            "qwen3_dense",
            slots,
            tokens,
            positions,
            max_slots,
            max_ctx,
            out_vals,
            out_ids,
            |this, b| this.run_layers_mode(b, DenseExecMode::Multi { slots, positions }),
        )
    }

    fn run_layers_mode(&mut self, m: usize, mode: DenseExecMode<'_>) -> Result<(), EngineError> {
        let (m_i32, hidden, inter, eps) = (
            m as i32,
            self.cfg.hidden_size as i32,
            self.cfg.intermediate_size as i32,
            self.cfg.rms_norm_eps,
        );
        let gqa_ws = Gqa128Scratch {
            d_residual: self.ws.d_residual,
            d_norm: self.ws.d_norm,
            d_qkv: self.ws.d_qkv,
            d_qkv_planar: self.ws.d_qkv_planar,
            d_q_rot: self.ws.d_q_rot,
            d_attn_out: self.ws.d_attn_out,
            cos_addr: self.ws.d_rope_cos.device_addr(),
            sin_addr: self.ws.d_rope_sin.device_addr(),
        };
        let (capture_aux, attn_slots) = match mode {
            DenseExecMode::Single {
                slot,
                pos_start,
                capture_aux,
            } => (capture_aux, PagedAttnSlots::Single { slot, pos_start }),
            DenseExecMode::Multi { slots, positions } => {
                (false, PagedAttnSlots::Multi { slots, positions })
            }
        };
        let list = self.runtime.compute()?;

        for (l, lw) in self.layers.iter().enumerate() {
            if capture_aux {
                self.aux
                    .capture_layer(&self.catalog, list, l, self.ws.d_residual.addr, m_i32)?;
            }
            dispatch_paged_gqa_128_block(
                &self.catalog,
                &mut self.ws_arena,
                list,
                &self.kv,
                l,
                &self.cfg,
                Gqa128Layer {
                    attn_norm: lw.attn_norm,
                    qkv: &lw.qkv,
                    q_norm: lw.q_norm.opt_addr(),
                    k_norm: lw.k_norm.opt_addr(),
                    o_proj: &lw.o_proj,
                },
                gqa_ws,
                m,
                attn_slots,
            )?;
            lw.mlp.dispatch(
                &self.catalog,
                list,
                self.ws.d_residual.addr,
                lw.mlp_norm.addr,
                self.ws.d_norm.addr,
                self.ws.d_mlp_mid.addr,
                self.ws.nvfp4_seq.as_ref(),
                m_i32,
                hidden,
                inter,
                eps,
            )?;
        }
        if capture_aux {
            self.aux.capture_layer(
                &self.catalog,
                list,
                self.layers.len(),
                self.ws.d_residual.addr,
                m_i32,
            )?;
        }
        Ok(())
    }

    pub(crate) fn try_restore_prefix_slot(
        &mut self,
        slot: usize,
        prompt_ids: &[i32],
        max_restore_tokens: usize,
    ) -> Result<PrefixRestore, EngineError> {
        let list = self.runtime.compute()?;
        restore_paged_kv_nvme_slot(
            &self.nvme_cache,
            &mut self.kv,
            &mut self.nvme_stage,
            list,
            slot,
            prompt_ids,
            max_restore_tokens,
        )
    }

    pub(crate) fn save_prefix_checkpoint_slot(
        &mut self,
        slot: usize,
        tokens: &[i32],
    ) -> Result<(), EngineError> {
        let list = self.runtime.compute()?;
        save_paged_kv_nvme_slot(
            &self.nvme_cache,
            &self.kv,
            &mut self.nvme_stage,
            list,
            slot,
            tokens,
        )
    }

    pub(crate) fn commit_verify(&mut self, n_valid: usize) -> Result<(), EngineError> {
        commit_paged_verify(
            &mut self.kv,
            self.last_verify_pos_start,
            &mut self.last_verify_m,
            n_valid,
        )
    }
}
