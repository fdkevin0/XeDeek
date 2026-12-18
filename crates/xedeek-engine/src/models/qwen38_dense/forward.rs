//! Unified forward execution (`M=1` decode, `M>8` WY-GDN + XMX-256 prefill, `M<=8` verify,
//! `B`-slot continuous batching) and single-launch GDN snapshot/replay rollback for `Qwen3.8-27B`.

use std::time::Instant;

use xedeek_l0::{AttnGateType, AttnKernels, GdnKernels};

use crate::causal_target::{PrefixRestore, MAX_VERIFY_M};
use crate::dflash2::kernels::gdn_restore_and_replay_36l;
use crate::kernels::{gdn_ab_proj_f16, gdn_chunked_prefill, gqa_prefill_256};
use crate::kv::{KV_PAGE_TOKENS, MIN_EXACT_PREFIX_LEN};
use crate::lm_head::dispatch_gdn_qkv_z;
use crate::models::causal::{
    commit_paged_verify, rmsnorm_f16, run_paged_batch_decode, run_paged_chunk_slot,
    run_paged_verify_batch, run_prefill_chunks, PagedForwardTarget, PagedIo,
};
use crate::models::nvme_cache::{copy_dev_to_host_chunked, copy_host_to_dev_chunked};
use crate::EngineError;

use super::loader::{GdnSpecRollback, Qwen38DenseTarget};

impl PagedForwardTarget for Qwen38DenseTarget {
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

#[derive(Clone, Copy)]
enum Q38ExecMode<'a> {
    Single {
        slot: usize,
        pos_start: usize,
        capture_aux: bool,
        record_replay: bool,
    },
    Multi {
        slots: &'a [usize],
        positions: &'a [usize],
    },
}

impl Qwen38DenseTarget {
    pub(crate) fn reset_all_state(&mut self) -> Result<(), EngineError> {
        self.kv.reset();
        self.last_slot_argmax.fill(None);
        let list = self.runtime.compute()?;
        for conv in &mut self.d_gdn_conv_states {
            let len = conv.len();
            list.fill_zero_at(conv, 0, len, None, &[])?;
        }
        for rec in &mut self.d_gdn_rec_states {
            let len = rec.len();
            list.fill_zero_at(rec, 0, len, None, &[])?;
        }
        list.synchronize().map_err(EngineError::from)
    }

    pub(crate) fn reset_single_slot(&mut self, slot: usize) -> Result<(), EngineError> {
        if slot >= self.d_gdn_conv_states.len() {
            return Err(EngineError::Runtime(format!(
                "qwen38_dense reset_slot {slot} out of bounds (max={})",
                self.d_gdn_conv_states.len()
            )));
        }
        self.kv.reset_slot(slot);
        self.last_slot_argmax[slot] = None;
        let list = self.runtime.compute()?;
        let (conv_len, rec_len) = (
            self.d_gdn_conv_states[slot].len(),
            self.d_gdn_rec_states[slot].len(),
        );
        list.fill_zero_at(&mut self.d_gdn_conv_states[slot], 0, conv_len, None, &[])?;
        list.fill_zero_at(&mut self.d_gdn_rec_states[slot], 0, rec_len, None, &[])?;
        list.synchronize().map_err(EngineError::from)
    }

    pub(crate) fn try_restore_nvme_slot(
        &mut self,
        slot: usize,
        prompt_ids: &[i32],
        max_restore_tokens: usize,
        need_logits: bool,
    ) -> Result<PrefixRestore, EngineError> {
        if !self.nvme_cache.enabled() || slot >= self.d_gdn_conv_states.len() {
            return Ok(PrefixRestore::default());
        }
        let Some(meta) = self
            .nvme_cache
            .find_longest(prompt_ids, max_restore_tokens, need_logits)
        else {
            return Ok(PrefixRestore::default());
        };
        let n_tok = meta.token_count as usize;
        if !self.kv.can_fit_tokens_slot(slot, n_tok) {
            return Ok(PrefixRestore::default());
        }
        let kv_len = n_tok.div_ceil(KV_PAGE_TOKENS) * self.kv.bytes_per_page();
        let conv_len = self.d_gdn_conv_states[slot].len();
        let rec_len = self.d_gdn_rec_states[slot].len();
        let t0 = Instant::now();
        let Some(blob) = self
            .nvme_cache
            .load_bytes(&meta, kv_len + conv_len + rec_len)
        else {
            return Ok(PrefixRestore::default());
        };
        let Some(stage) = self.nvme_stage.as_mut() else {
            return Ok(PrefixRestore::default());
        };
        let list = self.runtime.compute()?;
        self.kv
            .restore_slot_pages_h2d(slot, list, stage, n_tok, &blob[..kv_len])?;
        copy_host_to_dev_chunked(
            list,
            &mut self.d_gdn_conv_states[slot],
            stage,
            &blob[kv_len..kv_len + conv_len],
        )?;
        copy_host_to_dev_chunked(
            list,
            &mut self.d_gdn_rec_states[slot],
            stage,
            &blob[kv_len + conv_len..],
        )?;
        let exact_tok = meta.has_next_token.then_some(meta.next_token);
        self.last_slot_argmax[slot] = exact_tok.map(|tok| (n_tok, tok));
        let exact_next_token = (n_tok == prompt_ids.len()).then_some(exact_tok).flatten();
        Ok(PrefixRestore {
            cache_tier: 2,
            cached_tokens: n_tok,
            restore_ms: t0.elapsed().as_secs_f64() * 1000.0,
            exact_next_token,
        })
    }

    pub(crate) fn save_nvme_slot(
        &mut self,
        slot: usize,
        tokens: &[i32],
    ) -> Result<(), EngineError> {
        if !self.nvme_cache.enabled()
            || slot >= self.d_gdn_conv_states.len()
            || tokens.len() < MIN_EXACT_PREFIX_LEN
            || tokens.len() > self.max_ctx
        {
            return Ok(());
        }
        let exact_next_token = self.last_slot_argmax[slot]
            .filter(|&(len, _)| len == tokens.len())
            .map(|(_, tok)| tok);
        if self
            .nvme_cache
            .has_exact(tokens, exact_next_token.is_some())
        {
            return Ok(());
        }
        let Some(stage) = self.nvme_stage.as_mut() else {
            return Ok(());
        };
        let list = self.runtime.compute()?;
        let mut blob = self
            .kv
            .capture_slot_pages_d2h(slot, list, stage, tokens.len())?;
        let gdn_conv = copy_dev_to_host_chunked(list, &self.d_gdn_conv_states[slot], stage)?;
        let gdn_rec = copy_dev_to_host_chunked(list, &self.d_gdn_rec_states[slot], stage)?;
        blob.reserve(gdn_conv.len() + gdn_rec.len());
        blob.extend_from_slice(&gdn_conv);
        blob.extend_from_slice(&gdn_rec);
        self.nvme_cache.store_bytes(tokens, blob, exact_next_token);
        Ok(())
    }

    pub(crate) fn prefill_tokens(
        &mut self,
        prompt_ids: &[i32],
        pos_start: usize,
        compute_last: bool,
        want_logits: bool,
    ) -> Result<(i32, Option<Vec<f32>>), EngineError> {
        let (max_ctx, chunk_m) = (self.max_ctx, self.prefill_chunk_m);
        run_prefill_chunks(
            "Qwen38DenseTarget",
            prompt_ids,
            pos_start,
            max_ctx,
            chunk_m,
            compute_last,
            want_logits,
            |chunk, pos, comp_last, logits| {
                self.forward_chunk_slot(0, chunk, pos, comp_last, logits)
            },
        )
    }

    pub(crate) fn forward_chunk_slot(
        &mut self,
        slot: usize,
        toks: &[i32],
        pos_start: usize,
        compute_last: bool,
        want_logits: bool,
    ) -> Result<(i32, Option<Vec<f32>>), EngineError> {
        let (max_ctx, chunk_m) = (self.max_ctx, self.prefill_chunk_m);
        let (tok, logits) = run_paged_chunk_slot(
            self,
            "qwen38_dense",
            slot,
            toks,
            pos_start,
            max_ctx,
            chunk_m,
            compute_last,
            want_logits,
            |this, m| {
                this.run_layers(
                    m,
                    Q38ExecMode::Single {
                        slot,
                        pos_start,
                        capture_aux: false,
                        record_replay: false,
                    },
                )
            },
        )?;
        self.last_slot_argmax[slot] = compute_last.then_some((pos_start + toks.len(), tok));
        Ok((tok, logits))
    }

    pub(crate) fn verify_batch_impl(
        &mut self,
        tokens: &[i32],
        pos_start: usize,
        aux_layer_ids: &[u32],
        capture_aux: bool,
        out_vals: &mut [f32],
        out_ids: &mut [i32],
    ) -> Result<u64, EngineError> {
        let m = tokens.len();
        let (max_ctx, aux_cap, has_gdn) =
            (self.max_ctx, self.layers.len() + 1, self.num_gdn_layers > 0);
        let do_aux = capture_aux && !aux_layer_ids.is_empty();
        let aux_addr = run_paged_verify_batch(
            self,
            "qwen38_dense",
            tokens,
            pos_start,
            max_ctx,
            aux_cap,
            aux_layer_ids,
            do_aux,
            out_vals,
            out_ids,
            |this| {
                if !has_gdn {
                    return Ok(());
                }
                if this.spec_rollback.is_none() {
                    let ctx = this.runtime.context().clone();
                    let list = this.runtime.compute()?;
                    this.spec_rollback = Some(GdnSpecRollback::allocate(
                        &ctx,
                        list,
                        &this.cfg,
                        &this.layers,
                        this.num_gdn_layers,
                    )?);
                }
                if let Some(rb) = this.spec_rollback.as_ref() {
                    let list = this.runtime.compute()?;
                    let nl = this.num_gdn_layers as i32;
                    GdnKernels::new(&this.catalog).gdn_state_copy(
                        list,
                        Some(this.d_gdn_conv_states[0].device_addr()),
                        Some(this.d_gdn_rec_states[0].device_addr()),
                        Some(rb.d_conv_snap.device_addr()),
                        Some(rb.d_rec_snap.device_addr()),
                        nl * (this.cfg.gdn_qkv_dim() as i32),
                        nl * (this.cfg.gdn_num_v_heads as i32),
                        this.cfg.gdn_head_dim as i32,
                        None,
                        &[],
                    )?;
                }
                Ok(())
            },
            |this, m| {
                this.run_layers(
                    m,
                    Q38ExecMode::Single {
                        slot: 0,
                        pos_start,
                        capture_aux: do_aux,
                        record_replay: has_gdn,
                    },
                )
            },
        )?;
        self.last_verify_pos_start = pos_start;
        self.last_verify_m = m;
        self.last_slot_argmax[0] = out_ids
            .get((m - 1) * crate::lm_head::LM_VERIFY_TOPK)
            .copied()
            .map(|tok| (pos_start + m, tok));
        Ok(aux_addr)
    }

    pub(crate) fn commit_verify_impl(&mut self, n_valid: usize) -> Result<(), EngineError> {
        let prev_m = self.last_verify_m;
        commit_paged_verify(
            &mut self.kv,
            self.last_verify_pos_start,
            &mut self.last_verify_m,
            n_valid,
        )?;
        if n_valid < prev_m && self.num_gdn_layers > 0 {
            let rb = self
                .spec_rollback
                .as_ref()
                .ok_or_else(|| EngineError::Runtime("missing GdnSpecRollback".into()))?;
            let list = self.runtime.compute()?;
            gdn_restore_and_replay_36l(
                &self.catalog,
                list,
                rb.d_conv_snap.device_addr(),
                rb.d_rec_snap.device_addr(),
                self.d_gdn_conv_states[0].device_addr(),
                self.d_gdn_rec_states[0].device_addr(),
                rb.d_replay_qkv.device_addr(),
                rb.d_replay_a.device_addr(),
                rb.d_replay_b.device_addr(),
                rb.d_layer_ptrs.device_addr(),
                self.num_gdn_layers as i32,
                n_valid as i32,
                MAX_VERIFY_M as i32,
                self.last_verify_pos_start as i32,
                self.cfg.gdn_num_k_heads as i32,
                self.cfg.gdn_num_v_heads as i32,
                self.cfg.rms_norm_eps,
            )?;
        }
        Ok(())
    }

    pub(crate) fn forward_batch_decode(
        &mut self,
        slots: &[usize],
        tokens: &[i32],
        positions: &[usize],
        out_vals: &mut [f32],
        out_ids: &mut [i32],
    ) -> Result<(), EngineError> {
        let (max_slots, max_ctx) = (self.kv.max_slots(), self.max_ctx);
        run_paged_batch_decode(
            self,
            "qwen38_dense",
            slots,
            tokens,
            positions,
            max_slots,
            max_ctx,
            out_vals,
            out_ids,
            |this, b| this.run_layers(b, Q38ExecMode::Multi { slots, positions }),
        )
    }

    fn run_layers(&mut self, m: usize, mode: Q38ExecMode<'_>) -> Result<(), EngineError> {
        let (m_i32, hidden, inter) = (
            m as i32,
            self.cfg.hidden_size as i32,
            self.cfg.intermediate_size as i32,
        );
        let (n_heads, n_kv, eps) = (
            self.cfg.num_attention_heads as i32,
            self.cfg.num_key_value_heads as i32,
            self.cfg.rms_norm_eps,
        );
        let (q_dim_u, kv_dim_u, qkv_dim_u) = (
            self.cfg.q_dim() as usize,
            self.cfg.kv_dim() as usize,
            self.cfg.qkv_dim() as usize,
        );
        let (q_dim, kv_dim) = (q_dim_u as i32, kv_dim_u as i32);
        let (gdn_kh, gdn_vh_u, gdn_qkv_u, gdn_v_u, gdn_hd) = (
            self.cfg.gdn_num_k_heads as i32,
            self.cfg.gdn_num_v_heads as usize,
            self.cfg.gdn_qkv_dim() as usize,
            self.cfg.gdn_v_dim() as usize,
            self.cfg.gdn_head_dim as i32,
        );
        let (gdn_vh, gdn_qkv) = (gdn_vh_u as i32, gdn_qkv_u as i32);
        let q_scale = 1.0f32 / (gdn_hd as f32).sqrt();
        let conv_stride = 4u64 * (gdn_qkv_u as u64) * 2;
        let rec_stride = (gdn_vh_u as u64) * (gdn_hd as u64) * (gdn_hd as u64) * 4;
        let (cos_addr, sin_addr) = (
            self.ws.d_rope_cos.device_addr(),
            self.ws.d_rope_sin.device_addr(),
        );
        let capture_aux = matches!(
            mode,
            Q38ExecMode::Single {
                capture_aux: true,
                ..
            }
        );
        let list = self.runtime.compute()?;

        for (l, lw) in self.layers.iter().enumerate() {
            if capture_aux {
                self.aux
                    .capture_layer(&self.catalog, list, l, self.ws.d_residual.addr, m_i32)?;
            }
            rmsnorm_f16(
                &self.catalog,
                list,
                self.ws.d_residual.addr,
                lw.attn_norm.addr,
                self.ws.d_norm.addr,
                m_i32,
                hidden,
                eps,
            )?;

            if lw.is_gdn {
                let gl = lw.gdn_layer_idx;
                let record_replay = matches!(
                    mode,
                    Q38ExecMode::Single {
                        record_replay: true,
                        ..
                    }
                );
                let (qkv_dst, a_dst, b_dst) = match (record_replay, self.spec_rollback.as_ref()) {
                    (true, Some(rb)) => (
                        rb.d_replay_qkv.device_addr() + (gl * MAX_VERIFY_M * gdn_qkv_u * 2) as u64,
                        rb.d_replay_a.device_addr() + (gl * MAX_VERIFY_M * gdn_vh_u * 2) as u64,
                        rb.d_replay_b.device_addr() + (gl * MAX_VERIFY_M * gdn_vh_u * 2) as u64,
                    ),
                    _ => (
                        self.ws.d_gdn_qkv.addr,
                        self.ws.d_gdn_a.addr,
                        self.ws.d_gdn_b.addr,
                    ),
                };
                dispatch_gdn_qkv_z(
                    &self.catalog,
                    list,
                    &lw.gdn_qkv,
                    Some(&lw.gdn_z),
                    self.ws.d_norm.addr,
                    qkv_dst,
                    self.ws.d_gdn_z.addr,
                    m_i32,
                )?;
                gdn_ab_proj_f16(
                    &self.catalog,
                    list,
                    self.ws.d_norm.addr,
                    lw.gdn_a_w.addr,
                    lw.gdn_b_w.addr,
                    a_dst,
                    b_dst,
                    gdn_vh,
                    hidden,
                    m_i32,
                )?;

                let gdn = GdnKernels::new(&self.catalog);
                let mut run_gdn = |slot: usize,
                                   pos: i32,
                                   cnt: i32,
                                   qkv_a: u64,
                                   conv_a: u64,
                                   z_a: u64,
                                   a_a: u64,
                                   b_a: u64,
                                   out_a: u64|
                 -> Result<(), EngineError> {
                    let conv_st =
                        self.d_gdn_conv_states[slot].device_addr() + (gl as u64) * conv_stride;
                    let rec_st =
                        self.d_gdn_rec_states[slot].device_addr() + (gl as u64) * rec_stride;
                    gdn.gdn_conv1d_silu(
                        list,
                        &xedeek_l0::GdnConv1dArgs {
                            qkv_in: qkv_a,
                            conv_w: lw.gdn_conv_w.addr,
                            conv_bias: None,
                            conv_state: conv_st,
                            qkv_out: conv_a,
                            m: cnt,
                            channels: gdn_qkv,
                            ring_pos_imm: pos,
                            ring_pos_dev: None,
                        },
                        None,
                        &[],
                    )?;
                    if cnt > 1 {
                        gdn_chunked_prefill(
                            &self.catalog,
                            list,
                            conv_a,
                            Some(z_a),
                            a_a,
                            b_a,
                            lw.gdn_a_log.addr,
                            lw.gdn_dt_bias.addr,
                            lw.gdn_norm_w.addr,
                            rec_st,
                            out_a,
                            cnt,
                            gdn_kh,
                            gdn_vh,
                            eps,
                            q_scale,
                            AttnGateType::Swish,
                        )?;
                    } else {
                        gdn.gdn_recurrent_step(
                            list,
                            &xedeek_l0::GdnRecurrentArgs {
                                qkv_conv: conv_a,
                                z: Some(z_a),
                                a: a_a,
                                b: b_a,
                                a_log: lw.gdn_a_log.addr,
                                dt_bias: lw.gdn_dt_bias.addr,
                                norm_w: lw.gdn_norm_w.addr,
                                rec_state: rec_st,
                                out: out_a,
                                m: cnt,
                                num_k_heads: gdn_kh,
                                num_v_heads: gdn_vh,
                                eps,
                                q_scale,
                                gate_type: AttnGateType::Swish,
                            },
                            None,
                            &[],
                        )?;
                    }
                    Ok(())
                };
                match mode {
                    Q38ExecMode::Single {
                        slot, pos_start, ..
                    } => run_gdn(
                        slot,
                        pos_start as i32,
                        m_i32,
                        qkv_dst,
                        self.ws.d_gdn_qkv_conv.addr,
                        self.ws.d_gdn_z.addr,
                        a_dst,
                        b_dst,
                        self.ws.d_gdn_out.addr,
                    )?,
                    Q38ExecMode::Multi { slots, positions } => {
                        for i in 0..m {
                            run_gdn(
                                slots[i],
                                positions[i] as i32,
                                1,
                                self.ws.d_gdn_qkv.offset_bytes(i * gdn_qkv_u * 2).addr,
                                self.ws.d_gdn_qkv_conv.offset_bytes(i * gdn_qkv_u * 2).addr,
                                self.ws.d_gdn_z.offset_bytes(i * gdn_v_u * 2).addr,
                                self.ws.d_gdn_a.offset_bytes(i * gdn_vh_u * 2).addr,
                                self.ws.d_gdn_b.offset_bytes(i * gdn_vh_u * 2).addr,
                                self.ws.d_gdn_out.offset_bytes(i * gdn_v_u * 2).addr,
                            )?;
                        }
                    }
                }
                lw.gdn_out.linear_f16_residual(
                    &self.catalog,
                    list,
                    self.ws.d_gdn_out.addr,
                    self.ws.d_residual.addr,
                    m_i32,
                    Some(self.ws.d_residual.addr),
                )?;
            } else {
                let kv_l = self.kv.layer(lw.kv_layer_idx)?;
                let (kp, ks, vp, vs) = (
                    kv_l.k_pages_addr(),
                    kv_l.k_scales_addr(),
                    kv_l.v_pages_addr(),
                    kv_l.v_scales_addr(),
                );
                lw.qkv.dispatch_arena(
                    &self.catalog,
                    &mut self.ws_arena,
                    list,
                    self.ws.d_norm.addr,
                    self.ws.d_qkv,
                    self.ws.d_qkv_planar,
                    m_i32,
                    q_dim,
                    kv_dim,
                    hidden,
                )?;
                lw.attn_gate.linear_f16(
                    &self.catalog,
                    list,
                    self.ws.d_norm.addr,
                    self.ws.d_attn_gate.addr,
                    m_i32,
                )?;
                let attn = AttnKernels::new(&self.catalog);
                let mut run_full = |slot: usize,
                                    pos: i32,
                                    cnt: i32,
                                    qkv_a: u64,
                                    qrot_a: u64,
                                    gate_a: u64,
                                    out_a: u64|
                 -> Result<(), EngineError> {
                    let pt = self.kv.page_table_addr_slot(slot);
                    let kv = xedeek_l0::PagedKvBufs {
                        k_pages: kp,
                        k_scales: ks,
                        v_pages: vp,
                        v_scales: vs,
                        page_table: pt,
                    };
                    attn.qknorm_prope_kvwrite(
                        list,
                        &xedeek_l0::QknormPropeKvwriteArgs {
                            qkv: qkv_a,
                            q_norm: Some(lw.q_norm.addr),
                            k_norm: Some(lw.k_norm.addr),
                            rope_cos: cos_addr,
                            rope_sin: sin_addr,
                            q_out: qrot_a,
                            kv,
                            m: cnt,
                            pos_start_imm: pos,
                            pos_start_dev: None,
                            n_heads,
                            n_kv_heads: n_kv,
                            eps,
                        },
                        None,
                        &[],
                    )?;
                    if cnt > 8 {
                        gqa_prefill_256(
                            &self.catalog,
                            list,
                            qrot_a,
                            Some(gate_a),
                            kp,
                            ks,
                            vp,
                            vs,
                            pt,
                            out_a,
                            cnt,
                            pos,
                            n_heads,
                            n_kv,
                            self.full_gate_type,
                        )?;
                    } else {
                        attn.gqa_decode_256(
                            list,
                            &xedeek_l0::GqaDecode256Args {
                                q_rot: qrot_a,
                                attn_gate: Some(gate_a),
                                kv,
                                attn_out: out_a,
                                m: cnt,
                                pos_start_imm: pos,
                                pos_start_dev: None,
                                n_heads,
                                n_kv_heads: n_kv,
                                gate_type: self.full_gate_type,
                            },
                            None,
                            &[],
                        )?;
                    }
                    Ok(())
                };
                match mode {
                    Q38ExecMode::Single {
                        slot, pos_start, ..
                    } => run_full(
                        slot,
                        pos_start as i32,
                        m_i32,
                        self.ws.d_qkv.addr,
                        self.ws.d_q_rot.addr,
                        self.ws.d_attn_gate.addr,
                        self.ws.d_attn_out.addr,
                    )?,
                    Q38ExecMode::Multi { slots, positions } => {
                        for i in 0..m {
                            run_full(
                                slots[i],
                                positions[i] as i32,
                                1,
                                self.ws.d_qkv.offset_bytes(i * qkv_dim_u * 2).addr,
                                self.ws.d_q_rot.offset_bytes(i * q_dim_u * 2).addr,
                                self.ws.d_attn_gate.offset_bytes(i * q_dim_u * 2).addr,
                                self.ws.d_attn_out.offset_bytes(i * q_dim_u * 2).addr,
                            )?;
                        }
                    }
                }
                lw.o_proj.linear_f16_residual(
                    &self.catalog,
                    list,
                    self.ws.d_attn_out.addr,
                    self.ws.d_residual.addr,
                    m_i32,
                    Some(self.ws.d_residual.addr),
                )?;
            }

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
}
