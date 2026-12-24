//! Unified forward execution (`M=1` decode, `M>8` WY-GDN + XMX-256 prefill, `M<=8` verify,
//! `B`-slot continuous batching) and single-launch GDN snapshot/replay rollback for `Qwen3.8-27B`.

use xedeek_l0::{AttnGateType, AttnKernels, GdnKernels, GdnRestoreReplay36lArgs};

use crate::causal_target::{PrefixRestore, MAX_VERIFY_M};
use crate::kernels::{gdn_ab_proj_f16, gdn_chunked_prefill, gqa_prefill_256};
use crate::linear_dispatch::dispatch_gdn_qkv_z;
use crate::models::causal::{
    commit_paged_verify, rmsnorm_f16, run_paged_batch_decode, run_paged_chunk_slot,
    run_paged_verify_batch, run_prefill_chunks, PagedForwardTarget, PagedIo,
};
use crate::models::nvme_cache::{restore_paged_kv_with_buffers, save_device_segments, SegmentSrc};
use crate::EngineError;

use super::loader::{
    GdnSpecRollback, Q38FullAttnLayerWeights, Q38GdnLayerWeights, Q38TokenMixer, Q38Workspace,
    Qwen38DenseTarget,
};

impl PagedForwardTarget for Qwen38DenseTarget {
    fn paged_io(&mut self) -> PagedIo<'_> {
        PagedIo {
            runtime: &mut self.runtime,
            catalog: &self.catalog,
            cfg: &self.cfg,
            kv: &mut self.kv,
            embed_tokens_f16: &self.embed_tokens_f16,
            h_embed_stage: &mut self.ws.h_embed_stage,
            weight_arena: &self.weight_arena,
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
        if slot >= self.d_gdn_conv_states.len() {
            return Ok(PrefixRestore::default());
        }
        let mut extra = [
            &mut self.d_gdn_conv_states[slot],
            &mut self.d_gdn_rec_states[slot],
        ];
        let (restore, meta_next_tok) = restore_paged_kv_with_buffers(
            &self.nvme_cache,
            &mut self.kv,
            &mut extra,
            &mut self.nvme_stage,
            &mut self.runtime,
            slot,
            prompt_ids,
            max_restore_tokens,
            need_logits,
        )?;
        if restore.cached_tokens > 0 {
            self.last_slot_argmax[slot] = meta_next_tok.map(|tok| (restore.cached_tokens, tok));
        }
        Ok(restore)
    }

    pub(crate) fn save_nvme_slot(
        &mut self,
        slot: usize,
        tokens: &[i32],
    ) -> Result<(), EngineError> {
        if slot >= self.d_gdn_conv_states.len() || tokens.len() > self.max_ctx {
            return Ok(());
        }
        let exact_next_token = self.last_slot_argmax[slot]
            .filter(|&(len, _)| len == tokens.len())
            .map(|(_, tok)| tok);
        let Some(stage) = self.nvme_stage.as_mut() else {
            return Ok(());
        };
        save_device_segments(
            &self.nvme_cache,
            &mut self.runtime,
            stage,
            tokens,
            exact_next_token,
            &[
                SegmentSrc::PagedKv {
                    kv: &self.kv,
                    slot,
                    n_tokens: tokens.len(),
                },
                SegmentSrc::DeviceBuf(&self.d_gdn_conv_states[slot]),
                SegmentSrc::DeviceBuf(&self.d_gdn_rec_states[slot]),
            ],
        )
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
            (max_ctx, chunk_m),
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
            GdnKernels::new(&self.catalog).gdn_restore_and_replay_36l(
                list,
                &GdnRestoreReplay36lArgs {
                    conv_snap: rb.d_conv_snap.device_addr(),
                    rec_snap: rb.d_rec_snap.device_addr(),
                    conv_base: self.d_gdn_conv_states[0].device_addr(),
                    rec_base: self.d_gdn_rec_states[0].device_addr(),
                    replay_qkv: rb.d_replay_qkv.device_addr(),
                    replay_a: rb.d_replay_a.device_addr(),
                    replay_b: rb.d_replay_b.device_addr(),
                    d_layer_weights: rb.d_layer_ptrs.device_addr(),
                    num_layers: self.num_gdn_layers as i32,
                    n_valid: n_valid as i32,
                    replay_max_m: MAX_VERIFY_M as i32,
                    pos_start: self.last_verify_pos_start as i32,
                    num_k_heads: self.cfg.gdn_num_k_heads as i32,
                    num_v_heads: self.cfg.gdn_num_v_heads as i32,
                    eps: self.cfg.rms_norm_eps,
                },
                None,
                &[],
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
        let (m_i32, hidden, inter, eps) = (
            m as i32,
            self.cfg.hidden_size as i32,
            self.cfg.intermediate_size as i32,
            self.cfg.rms_norm_eps,
        );
        let capture_aux = matches!(
            mode,
            Q38ExecMode::Single {
                capture_aux: true,
                ..
            }
        );
        let list = self.runtime.compute()?;
        let gdn_ctx = GdnDispatchCtx {
            catalog: &self.catalog,
            cfg: &self.cfg,
            ws: &self.ws,
            d_gdn_conv_states: &self.d_gdn_conv_states,
            d_gdn_rec_states: &self.d_gdn_rec_states,
            spec_rollback: self.spec_rollback.as_ref(),
        };
        let attn_ctx = FullAttnDispatchCtx {
            catalog: &self.catalog,
            cfg: &self.cfg,
            kv_cache: &self.kv,
            ws: &self.ws,
            full_gate_type: self.full_gate_type,
        };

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

            match &lw.mixer {
                Q38TokenMixer::Gdn(gdn) => dispatch_gdn_mixer(&gdn_ctx, list, gdn, m, mode)?,
                Q38TokenMixer::FullAttn(attn) => {
                    dispatch_full_attn_mixer(&attn_ctx, &mut self.ws_arena, list, attn, m, mode)?;
                }
            }

            lw.mlp.dispatch(
                &self.catalog,
                list,
                self.ws.d_residual.addr,
                lw.mlp_norm.addr,
                self.ws.d_norm.addr,
                self.ws.d_mlp_mid.addr,
                None,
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

struct GdnDispatchCtx<'a> {
    catalog: &'a xedeek_l0::KernelCatalog,
    cfg: &'a xedeek_core::ModelConfig,
    ws: &'a Q38Workspace,
    d_gdn_conv_states: &'a [xedeek_l0::DeviceBuffer],
    d_gdn_rec_states: &'a [xedeek_l0::DeviceBuffer],
    spec_rollback: Option<&'a GdnSpecRollback>,
}

#[derive(Clone, Copy)]
struct GdnStepBufs {
    qkv: u64,
    conv: u64,
    z: u64,
    a: u64,
    b: u64,
    out: u64,
}

fn gdn_proj_dsts(
    ctx: &GdnDispatchCtx<'_>,
    gdn_layer_idx: usize,
    mode: Q38ExecMode<'_>,
) -> (u64, u64, u64) {
    let record_replay = matches!(
        mode,
        Q38ExecMode::Single {
            record_replay: true,
            ..
        }
    );
    match (record_replay, ctx.spec_rollback) {
        (true, Some(rb)) => {
            let gdn_qkv_u = ctx.cfg.gdn_qkv_dim() as usize;
            let gdn_vh_u = ctx.cfg.gdn_num_v_heads as usize;
            (
                rb.d_replay_qkv.device_addr()
                    + (gdn_layer_idx * MAX_VERIFY_M * gdn_qkv_u * 2) as u64,
                rb.d_replay_a.device_addr() + (gdn_layer_idx * MAX_VERIFY_M * gdn_vh_u * 2) as u64,
                rb.d_replay_b.device_addr() + (gdn_layer_idx * MAX_VERIFY_M * gdn_vh_u * 2) as u64,
            )
        }
        _ => (
            ctx.ws.d_gdn_qkv.addr,
            ctx.ws.d_gdn_a.addr,
            ctx.ws.d_gdn_b.addr,
        ),
    }
}

fn dispatch_gdn_mixer(
    ctx: &GdnDispatchCtx<'_>,
    list: &mut xedeek_l0::ImmediateList,
    gdn_w: &Q38GdnLayerWeights,
    m: usize,
    mode: Q38ExecMode<'_>,
) -> Result<(), EngineError> {
    let (m_i32, hidden) = (m as i32, ctx.cfg.hidden_size as i32);
    let (gdn_vh_u, gdn_qkv_u, gdn_v_u) = (
        ctx.cfg.gdn_num_v_heads as usize,
        ctx.cfg.gdn_qkv_dim() as usize,
        ctx.cfg.gdn_v_dim() as usize,
    );
    let (qkv_dst, a_dst, b_dst) = gdn_proj_dsts(ctx, gdn_w.gdn_layer_idx, mode);
    dispatch_gdn_qkv_z(
        ctx.catalog,
        list,
        &gdn_w.qkv,
        Some(&gdn_w.z),
        ctx.ws.d_norm.addr,
        qkv_dst,
        ctx.ws.d_gdn_z.addr,
        m_i32,
    )?;
    gdn_ab_proj_f16(
        ctx.catalog,
        list,
        ctx.ws.d_norm.addr,
        gdn_w.a_w.addr,
        gdn_w.b_w.addr,
        a_dst,
        b_dst,
        gdn_vh_u as i32,
        hidden,
        m_i32,
    )?;

    match mode {
        Q38ExecMode::Single {
            slot, pos_start, ..
        } => run_gdn_step(
            ctx,
            list,
            gdn_w,
            (slot, pos_start as i32, m_i32),
            GdnStepBufs {
                qkv: qkv_dst,
                conv: ctx.ws.d_gdn_qkv_conv.addr,
                z: ctx.ws.d_gdn_z.addr,
                a: a_dst,
                b: b_dst,
                out: ctx.ws.d_gdn_out.addr,
            },
        )?,
        Q38ExecMode::Multi { slots, positions } => {
            for i in 0..m {
                run_gdn_step(
                    ctx,
                    list,
                    gdn_w,
                    (slots[i], positions[i] as i32, 1),
                    GdnStepBufs {
                        qkv: ctx.ws.d_gdn_qkv.offset_bytes(i * gdn_qkv_u * 2).addr,
                        conv: ctx.ws.d_gdn_qkv_conv.offset_bytes(i * gdn_qkv_u * 2).addr,
                        z: ctx.ws.d_gdn_z.offset_bytes(i * gdn_v_u * 2).addr,
                        a: ctx.ws.d_gdn_a.offset_bytes(i * gdn_vh_u * 2).addr,
                        b: ctx.ws.d_gdn_b.offset_bytes(i * gdn_vh_u * 2).addr,
                        out: ctx.ws.d_gdn_out.offset_bytes(i * gdn_v_u * 2).addr,
                    },
                )?;
            }
        }
    }
    gdn_w
        .out
        .linear_f16_residual(
            ctx.catalog,
            list,
            ctx.ws.d_gdn_out.addr,
            ctx.ws.d_residual.addr,
            m_i32,
            Some(ctx.ws.d_residual.addr),
        )
        .map_err(EngineError::from)
}

fn run_gdn_step(
    ctx: &GdnDispatchCtx<'_>,
    list: &mut xedeek_l0::ImmediateList,
    gdn_w: &Q38GdnLayerWeights,
    (slot, pos, cnt): (usize, i32, i32),
    bufs: GdnStepBufs,
) -> Result<(), EngineError> {
    let (gdn_kh, gdn_vh_u, gdn_qkv_u, gdn_hd) = (
        ctx.cfg.gdn_num_k_heads as i32,
        ctx.cfg.gdn_num_v_heads as usize,
        ctx.cfg.gdn_qkv_dim() as usize,
        ctx.cfg.gdn_head_dim as i32,
    );
    let gdn_vh = gdn_vh_u as i32;
    let q_scale = 1.0f32 / (gdn_hd as f32).sqrt();
    let gl = gdn_w.gdn_layer_idx as u64;
    let conv_st = ctx.d_gdn_conv_states[slot].device_addr() + gl * (4u64 * (gdn_qkv_u as u64) * 2);
    let rec_st = ctx.d_gdn_rec_states[slot].device_addr()
        + gl * ((gdn_vh_u as u64) * (gdn_hd as u64) * (gdn_hd as u64) * 4);
    let gdn = GdnKernels::new(ctx.catalog);
    gdn.gdn_conv1d_silu(
        list,
        &xedeek_l0::GdnConv1dArgs {
            qkv_in: bufs.qkv,
            conv_w: gdn_w.conv_w.addr,
            conv_bias: None,
            conv_state: conv_st,
            qkv_out: bufs.conv,
            m: cnt,
            channels: gdn_qkv_u as i32,
            ring_pos_imm: pos,
            ring_pos_dev: None,
        },
        None,
        &[],
    )?;
    if cnt > 1 {
        gdn_chunked_prefill(
            ctx.catalog,
            list,
            bufs.conv,
            Some(bufs.z),
            bufs.a,
            bufs.b,
            gdn_w.a_log.addr,
            gdn_w.dt_bias.addr,
            gdn_w.norm_w.addr,
            rec_st,
            bufs.out,
            cnt,
            gdn_kh,
            gdn_vh,
            ctx.cfg.rms_norm_eps,
            q_scale,
            AttnGateType::Swish,
        )?;
    } else {
        gdn.gdn_recurrent_step(
            list,
            &xedeek_l0::GdnRecurrentArgs {
                qkv_conv: bufs.conv,
                z: Some(bufs.z),
                a: bufs.a,
                b: bufs.b,
                a_log: gdn_w.a_log.addr,
                dt_bias: gdn_w.dt_bias.addr,
                norm_w: gdn_w.norm_w.addr,
                rec_state: rec_st,
                out: bufs.out,
                m: cnt,
                num_k_heads: gdn_kh,
                num_v_heads: gdn_vh,
                eps: ctx.cfg.rms_norm_eps,
                q_scale,
                gate_type: AttnGateType::Swish,
            },
            None,
            &[],
        )?;
    }
    Ok(())
}

struct FullAttnDispatchCtx<'a> {
    catalog: &'a xedeek_l0::KernelCatalog,
    cfg: &'a xedeek_core::ModelConfig,
    kv_cache: &'a crate::kv::paged::PagedKvDevice,
    ws: &'a Q38Workspace,
    full_gate_type: AttnGateType,
}

#[derive(Clone, Copy)]
struct FullAttnStepBufs {
    qkv: u64,
    q_rot: u64,
    gate: u64,
    out: u64,
}

fn dispatch_full_attn_mixer(
    ctx: &FullAttnDispatchCtx<'_>,
    ws_arena: &mut xedeek_l0::DeviceArena,
    list: &mut xedeek_l0::ImmediateList,
    attn_w: &Q38FullAttnLayerWeights,
    m: usize,
    mode: Q38ExecMode<'_>,
) -> Result<(), EngineError> {
    let (m_i32, hidden) = (m as i32, ctx.cfg.hidden_size as i32);
    let (q_dim_u, kv_dim_u, qkv_dim_u) = (
        ctx.cfg.q_dim() as usize,
        ctx.cfg.kv_dim() as usize,
        ctx.cfg.qkv_dim() as usize,
    );
    attn_w.qkv.dispatch_arena(
        ctx.catalog,
        ws_arena,
        list,
        ctx.ws.d_norm.addr,
        ctx.ws.d_qkv,
        ctx.ws.d_qkv_planar,
        m_i32,
        q_dim_u as i32,
        kv_dim_u as i32,
        hidden,
    )?;
    attn_w.attn_gate.linear_f16(
        ctx.catalog,
        list,
        ctx.ws.d_norm.addr,
        ctx.ws.d_attn_gate.addr,
        m_i32,
    )?;
    match mode {
        Q38ExecMode::Single {
            slot, pos_start, ..
        } => run_full_attn_step(
            ctx,
            list,
            attn_w,
            (slot, pos_start as i32, m_i32),
            FullAttnStepBufs {
                qkv: ctx.ws.d_qkv.addr,
                q_rot: ctx.ws.d_q_rot.addr,
                gate: ctx.ws.d_attn_gate.addr,
                out: ctx.ws.d_attn_out.addr,
            },
        )?,
        Q38ExecMode::Multi { slots, positions } => {
            for i in 0..m {
                run_full_attn_step(
                    ctx,
                    list,
                    attn_w,
                    (slots[i], positions[i] as i32, 1),
                    FullAttnStepBufs {
                        qkv: ctx.ws.d_qkv.offset_bytes(i * qkv_dim_u * 2).addr,
                        q_rot: ctx.ws.d_q_rot.offset_bytes(i * q_dim_u * 2).addr,
                        gate: ctx.ws.d_attn_gate.offset_bytes(i * q_dim_u * 2).addr,
                        out: ctx.ws.d_attn_out.offset_bytes(i * q_dim_u * 2).addr,
                    },
                )?;
            }
        }
    }
    attn_w
        .o_proj
        .linear_f16_residual(
            ctx.catalog,
            list,
            ctx.ws.d_attn_out.addr,
            ctx.ws.d_residual.addr,
            m_i32,
            Some(ctx.ws.d_residual.addr),
        )
        .map_err(EngineError::from)
}

fn run_full_attn_step(
    ctx: &FullAttnDispatchCtx<'_>,
    list: &mut xedeek_l0::ImmediateList,
    attn_w: &Q38FullAttnLayerWeights,
    (slot, pos, cnt): (usize, i32, i32),
    bufs: FullAttnStepBufs,
) -> Result<(), EngineError> {
    let (n_heads, n_kv, eps) = (
        ctx.cfg.num_attention_heads as i32,
        ctx.cfg.num_key_value_heads as i32,
        ctx.cfg.rms_norm_eps,
    );
    let kv_l = ctx.kv_cache.layer(attn_w.kv_layer_idx)?;
    let kv = xedeek_l0::PagedKvBufs {
        k_pages: kv_l.k_pages_addr(),
        k_scales: kv_l.k_scales_addr(),
        v_pages: kv_l.v_pages_addr(),
        v_scales: kv_l.v_scales_addr(),
        page_table: ctx.kv_cache.page_table_addr_slot(slot),
    };
    let attn = AttnKernels::new(ctx.catalog);
    attn.qknorm_prope_kvwrite(
        list,
        &xedeek_l0::QknormPropeKvwriteArgs {
            qkv: bufs.qkv,
            q_norm: Some(attn_w.q_norm.addr),
            k_norm: Some(attn_w.k_norm.addr),
            rope_cos: ctx.ws.d_rope_cos.device_addr(),
            rope_sin: ctx.ws.d_rope_sin.device_addr(),
            q_out: bufs.q_rot,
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
            ctx.catalog,
            list,
            bufs.q_rot,
            Some(bufs.gate),
            kv.k_pages,
            kv.k_scales,
            kv.v_pages,
            kv.v_scales,
            kv.page_table,
            bufs.out,
            cnt,
            pos,
            n_heads,
            n_kv,
            ctx.full_gate_type,
        )?;
    } else {
        attn.gqa_decode_256(
            list,
            &xedeek_l0::GqaDecode256Args {
                q_rot: bufs.q_rot,
                attn_gate: Some(bufs.gate),
                kv,
                attn_out: bufs.out,
                m: cnt,
                pos_start_imm: pos,
                pos_start_dev: None,
                n_heads,
                n_kv_heads: n_kv,
                gate_type: ctx.full_gate_type,
            },
            None,
            &[],
        )?;
    }
    Ok(())
}
