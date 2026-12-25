//! Gated DeltaNet (`linear_attn`) and gated PRoPE GQA-256 weight loading, forward dispatch,
//! and single-launch speculative snapshot/replay rollback for [`PagedCausalTarget`].

use xedeek_core::{AttnGateType, ModelConfig, TensorDType};
use xedeek_hf::{
    concat_packed_linears, load_deinterleaved_q_gate, load_linear, probe_linear_dtype,
    probe_qkv_dtype, SafetensorsLoader,
};
use xedeek_l0::{
    AttnKernels, ComputeSink, GdnKernels, GdnRestoreReplay36lParams, KernelCatalog,
    QknormPropeKvwriteParams,
};

use crate::arena_upload::{opt_slice, WeightPass};
use crate::causal_target::{qkv_scales_equal, DevSlice, MAX_VERIFY_M};
use crate::gdn::{
    dispatch_gdn_core, gdn_layer_state_bytes, GdnDispatchEnv, GdnLayerWeights, GdnRecurrentMode,
    GdnStepArgs,
};
use crate::linear_dispatch::{upload_packed_linear_arena, LinearWeight, WeightQuant};
use crate::model_loader::QkvWeight;
use crate::EngineError;

use super::types::{
    PagedCausalTarget, PagedDispatchCtx, PagedExecMode, PagedTokenMixer, MAX_GDN_BATCH_SIZE,
};

/// Two-pass weight reserve/upload for a `head_dim=256` PRoPE full-attention layer.
pub(crate) fn load_gqa256_mixer_pass(
    p: &mut WeightPass<'_>,
    loader: Option<&SafetensorsLoader>,
    cfg: &ModelConfig,
    fallback: TensorDType,
    lp: &str,
    kv_layer_idx: usize,
    (qk_norm, norm_add_one, interleaved_q_gate, gate_type): (bool, bool, bool, AttnGateType),
) -> Result<PagedTokenMixer, EngineError> {
    let (fp8_block, hidden, n_heads, head_dim, q_dim, qkv_dim) = (
        p.fp8_block(),
        cfg.hidden_size as usize,
        cfg.num_attention_heads as usize,
        cfg.head_dim as usize,
        cfg.q_dim() as usize,
        cfg.qkv_dim() as usize,
    );
    let (qkv, gate) = if interleaved_q_gate {
        let loader = loader.ok_or_else(|| {
            EngineError::Runtime(
                "GDN and interleaved gated GQA-256 checkpoints currently require a Safetensors directory".into(),
            )
        })?;
        let (qp, kp, vp) = (
            format!("{lp}.self_attn.q_proj"),
            format!("{lp}.self_attn.k_proj"),
            format!("{lp}.self_attn.v_proj"),
        );
        let (aw, as_, agw, a_gs) = if p.is_upload() {
            (
                p.step_alloc(0)?,
                p.step_alloc(0)?,
                p.step_alloc(0)?,
                p.step_alloc(0)?,
            )
        } else {
            let qkv_q =
                WeightQuant::from_tensor_dtype(probe_qkv_dtype(loader, &qp, &kp, &vp, fallback))?;
            let gate_q = WeightQuant::from_tensor_dtype(probe_linear_dtype(loader, &qp, fallback))?;
            (
                p.step_alloc(qkv_q.qweight_bytes(qkv_dim, hidden))?,
                p.step_alloc(qkv_q.scale_bytes(qkv_dim, hidden))?,
                p.step_alloc(gate_q.qweight_bytes(q_dim, hidden))?,
                p.step_alloc(gate_q.scale_bytes(q_dim, hidden))?,
            )
        };
        let (mut qkv, mut attn_gate) = (QkvWeight::default(), LinearWeight::default());
        if p.is_upload() {
            let (q_p, gate_p) =
                load_deinterleaved_q_gate(loader, &qp, n_heads, head_dim, fallback, fp8_block)?;
            let qkv_p = concat_packed_linears(&[
                q_p,
                load_linear(loader, &kp, fallback, fp8_block)?,
                load_linear(loader, &vp, fallback, fp8_block)?,
            ])?;
            let qkv_gs = qkv_p.qkv_global_scales();
            let qkv_quant = WeightQuant::from_tensor_dtype(qkv_p.dtype())?;
            p.need_qkv_planar |= qkv_quant == WeightQuant::Nvfp4G16 && !qkv_scales_equal(qkv_gs);
            p.need_f16_dense |= qkv_quant == WeightQuant::F16 || gate_p.dtype() == TensorDType::F16;
            qkv = QkvWeight {
                quant: qkv_quant,
                w: p.upload_alloc(aw, qkv_p.qweight_bytes())?,
                s: p.upload_alloc(as_, qkv_p.scale_bytes())?,
                bias: DevSlice::null(),
                gs: qkv_gs,
            };
            p.upload_with(|arena, list, ring| {
                attn_gate = upload_packed_linear_arena(
                    arena,
                    list,
                    ring,
                    &gate_p,
                    DevSlice::from_alloc(arena, agw)?,
                    opt_slice(arena, a_gs)?,
                )?;
                Ok(())
            })?;
        }
        (qkv, Some(attn_gate))
    } else {
        (
            QkvWeight::load_pass(p, lp, qkv_dim, hidden, fallback)?,
            None,
        )
    };
    Ok(PagedTokenMixer::Gqa256Gated {
        kv_layer_idx,
        qkv,
        gate,
        q_norm: p.norm_if(
            qk_norm,
            &format!("{lp}.self_attn.q_norm.weight"),
            norm_add_one,
            head_dim,
        )?,
        k_norm: p.norm_if(
            qk_norm,
            &format!("{lp}.self_attn.k_norm.weight"),
            norm_add_one,
            head_dim,
        )?,
        o_proj: p.linear_probed(&format!("{lp}.self_attn.o_proj"), fallback, hidden, q_dim)?,
        gate_type,
    })
}

pub(crate) fn dispatch_gdn_mixer<S: ComputeSink + ?Sized>(
    ctx: &mut PagedDispatchCtx<'_>,
    sink: &mut S,
    gdn_w: &GdnLayerWeights,
    m: usize,
    mode: PagedExecMode<'_>,
) -> Result<(), EngineError> {
    let (conv_b, rec_b) = gdn_layer_state_bytes(ctx.cfg);
    let (single_slot, single_pos);
    let (slots, ps, step_m, record) = match mode {
        PagedExecMode::Single {
            slot,
            pos_start,
            record_replay,
            ..
        } => {
            (single_slot, single_pos) = ([slot], [pos_start]);
            (&single_slot[..], &single_pos[..], m as i32, record_replay)
        }
        PagedExecMode::Multi { slots, positions } => (&slots[..m], &positions[..m], 1, false),
    };
    if slots.len() > MAX_GDN_BATCH_SIZE {
        return Err(EngineError::Runtime(format!(
            "GDN batch size {} exceeds max {MAX_GDN_BATCH_SIZE}",
            slots.len()
        )));
    }
    let (mut cs, mut rs, mut pos) = (
        [0u64; MAX_GDN_BATCH_SIZE],
        [0u64; MAX_GDN_BATCH_SIZE],
        [0i32; MAX_GDN_BATCH_SIZE],
    );
    for (bi, (&slot, &p)) in slots.iter().zip(ps).enumerate() {
        let oob = || EngineError::Runtime(format!("GDN state slot {slot} out of bounds"));
        cs[bi] = *ctx.gdn_conv_addrs.get(slot).ok_or_else(oob)? + (gdn_w.gdn_idx * conv_b) as u64;
        rs[bi] = *ctx.gdn_rec_addrs.get(slot).ok_or_else(oob)? + (gdn_w.gdn_idx * rec_b) as u64;
        pos[bi] = p as i32;
    }
    let (gqkv, gvh) = (
        ctx.cfg.gdn_qkv_dim() as usize,
        ctx.cfg.gdn_num_v_heads as usize,
    );
    let (replay_qkv, a_dst, b_dst) =
        if let (true, Some(rb)) = (record, ctx.spec_rollback.as_deref_mut()) {
            let (qo, ao) = (
                gdn_w.gdn_idx * MAX_VERIFY_M * gqkv * 2,
                (gdn_w.gdn_idx * MAX_VERIFY_M * gvh * 2) as u64,
            );
            (
                Some(rb.d_replay_qkv.typed_subslice_mut::<u16>(qo, m * gqkv)?),
                rb.d_replay_a.device_addr() + ao,
                rb.d_replay_b.device_addr() + ao,
            )
        } else {
            (None, ctx.ws.d_gdn_a.addr(), ctx.ws.d_gdn_b.addr())
        };
    let (ws, n) = (ctx.ws, slots.len());
    let mut env = GdnDispatchEnv {
        catalog: ctx.catalog,
        cfg: ctx.cfg,
        weight_arena: ctx.weight_arena,
        ws_arena: ctx.ws_arena,
        ws: [
            ws.d_norm,
            ws.d_gdn_qkv,
            ws.d_gdn_qkv_conv,
            ws.d_gdn_z,
            ws.d_gdn_out,
        ],
        gate_type: match ctx.cfg.gdn_gate_type {
            AttnGateType::None => AttnGateType::Swish,
            other => other,
        },
        profile_tags: None,
    };
    let args = GdnStepArgs {
        replay_qkv,
        a_dst,
        b_dst,
        conv_states: &cs[..n],
        rec_states: &rs[..n],
        positions: &pos[..n],
        step_m,
        use_fused_ab_conv: false,
        rec_mode: if step_m > 1 {
            GdnRecurrentMode::Chunked
        } else {
            GdnRecurrentMode::Standard
        },
    };
    let m_i32 = dispatch_gdn_core(&mut env, sink, gdn_w, args)?;
    gdn_w
        .out
        .linear_f16_residual(
            ctx.catalog,
            sink,
            ctx.weight_arena,
            ctx.ws_arena,
            (ws.d_gdn_out, ws.d_residual, Some(ws.d_residual)),
            m_i32,
        )
        .map_err(EngineError::from)
}

pub(crate) fn dispatch_snapshot_gdn_slot0<S: ComputeSink + ?Sized>(
    catalog: &KernelCatalog,
    sink: &mut S,
    cfg: &ModelConfig,
    num_gdn_layers: usize,
    (conv_src, rec_src): (u64, u64),
    (conv_snap, rec_snap): (u64, u64),
) -> Result<(), EngineError> {
    let nl = num_gdn_layers as i32;
    GdnKernels::new(catalog)
        .gdn_state_copy(
            sink,
            Some(conv_src),
            Some(rec_src),
            Some(conv_snap),
            Some(rec_snap),
            nl * (cfg.gdn_qkv_dim() as i32),
            nl * (cfg.gdn_num_v_heads as i32),
            cfg.gdn_head_dim as i32,
            None,
            &[],
        )
        .map_err(EngineError::from)
}

pub(crate) fn dispatch_replay_gdn_slot0<S: ComputeSink + ?Sized>(
    catalog: &KernelCatalog,
    sink: &mut S,
    args: &GdnRestoreReplay36lParams,
    num_layers: i32,
    num_k_heads: i32,
) -> Result<(), EngineError> {
    GdnKernels::new(catalog)
        .gdn_restore_and_replay_36l(sink, args, num_layers, num_k_heads, None, &[])
        .map_err(EngineError::from)
}

pub(crate) fn dispatch_gqa256_mixer<S: ComputeSink + ?Sized>(
    ctx: &mut PagedDispatchCtx<'_>,
    sink: &mut S,
    mixer: &PagedTokenMixer,
    m: usize,
    mode: PagedExecMode<'_>,
) -> Result<(), EngineError> {
    let PagedTokenMixer::Gqa256Gated {
        kv_layer_idx,
        qkv,
        gate,
        q_norm,
        k_norm,
        o_proj,
        gate_type,
    } = *mixer
    else {
        return Ok(());
    };
    let (m_i32, hidden) = (m as i32, ctx.cfg.hidden_size as i32);
    let (q_dim, kv_dim, qkv_dim) = (
        ctx.cfg.q_dim() as usize,
        ctx.cfg.kv_dim() as usize,
        ctx.cfg.qkv_dim() as usize,
    );
    qkv.dispatch_arena(
        ctx.catalog,
        ctx.weight_arena,
        ctx.ws_arena,
        sink,
        ctx.ws.d_norm,
        ctx.ws.d_qkv,
        ctx.ws.d_qkv_planar,
        m_i32,
        q_dim as i32,
        kv_dim as i32,
        hidden,
    )?;
    let has_gate = if let Some(g) = gate {
        g.linear_f16(
            ctx.catalog,
            sink,
            ctx.weight_arena,
            ctx.ws_arena,
            (ctx.ws.d_norm, ctx.ws.d_attn_gate),
            m_i32,
        )?;
        true
    } else {
        false
    };
    let eff_gate = if has_gate {
        gate_type
    } else {
        AttnGateType::None
    };
    match mode {
        PagedExecMode::Single {
            slot, pos_start, ..
        } => run_gqa256_step(
            ctx,
            sink,
            kv_layer_idx,
            (q_norm.opt_addr(), k_norm.opt_addr()),
            eff_gate,
            (slot, pos_start as i32, m_i32),
            (
                ctx.ws.d_qkv.addr(),
                ctx.ws.d_q_rot.addr(),
                has_gate.then_some(ctx.ws.d_attn_gate.addr()),
                ctx.ws.d_attn_out.addr(),
            ),
        )?,
        PagedExecMode::Multi { slots, positions } => {
            for i in 0..m {
                run_gqa256_step(
                    ctx,
                    sink,
                    kv_layer_idx,
                    (q_norm.opt_addr(), k_norm.opt_addr()),
                    eff_gate,
                    (slots[i], positions[i] as i32, 1),
                    (
                        ctx.ws.d_qkv.offset_bytes(i * qkv_dim * 2).addr(),
                        ctx.ws.d_q_rot.offset_bytes(i * q_dim * 2).addr(),
                        has_gate.then(|| ctx.ws.d_attn_gate.offset_bytes(i * q_dim * 2).addr()),
                        ctx.ws.d_attn_out.offset_bytes(i * q_dim * 2).addr(),
                    ),
                )?;
            }
        }
    }
    o_proj
        .linear_f16_residual(
            ctx.catalog,
            sink,
            ctx.weight_arena,
            ctx.ws_arena,
            (
                ctx.ws.d_attn_out,
                ctx.ws.d_residual,
                Some(ctx.ws.d_residual),
            ),
            m_i32,
        )
        .map_err(EngineError::from)
}

fn run_gqa256_step<S: ComputeSink + ?Sized>(
    ctx: &PagedDispatchCtx<'_>,
    sink: &mut S,
    kv_layer_idx: usize,
    (q_norm, k_norm): (Option<u64>, Option<u64>),
    gate_type: AttnGateType,
    (slot, pos, cnt): (usize, i32, i32),
    (qkv_addr, q_rot, gate, out): (u64, u64, Option<u64>, u64),
) -> Result<(), EngineError> {
    let (n_heads, n_kv, eps) = (
        ctx.cfg.num_attention_heads as i32,
        ctx.cfg.num_key_value_heads as i32,
        ctx.cfg.rms_norm_eps,
    );
    let kv_l = ctx.kv.layer(kv_layer_idx)?;
    let kv = xedeek_l0::PagedKvBufs {
        k_pages: kv_l.k_pages_addr(),
        k_scales: kv_l.k_scales_addr(),
        v_pages: kv_l.v_pages_addr(),
        v_scales: kv_l.v_scales_addr(),
        page_table: ctx.kv.page_table_addr_slot(slot)?,
    };
    let attn = AttnKernels::new(ctx.catalog);
    attn.qknorm_prope_kvwrite(
        sink,
        &QknormPropeKvwriteParams {
            qkv: qkv_addr,
            q_norm: q_norm.unwrap_or(0),
            k_norm: k_norm.unwrap_or(0),
            rope_cos: ctx.rope_addrs.0,
            rope_sin: ctx.rope_addrs.1,
            q_out: q_rot,
            k_pages: kv.k_pages,
            k_scales: kv.k_scales,
            v_pages: kv.v_pages,
            v_scales: kv.v_scales,
            page_table: kv.page_table,
            pos_start_imm: pos,
            n_heads,
            n_kv_heads: n_kv,
            eps,
            ..Default::default()
        },
        cnt,
        None,
        &[],
    )?;
    let params = xedeek_l0::Gqa256Params {
        q_rot,
        attn_gate: gate.unwrap_or(0),
        k_pages: kv.k_pages,
        k_scales: kv.k_scales,
        v_pages: kv.v_pages,
        v_scales: kv.v_scales,
        page_table: kv.page_table,
        out,
        m: cnt,
        pos_start_imm: pos,
        n_heads,
        n_kv_heads: n_kv,
        ..Default::default()
    };
    if cnt > 8 {
        attn.gqa_prefill_256(sink, &params, gate_type)?;
    } else {
        attn.gqa_decode_256(sink, &params, gate_type, None, &[])?;
    }
    Ok(())
}

impl PagedCausalTarget {
    pub(crate) fn snapshot_gdn_slot0(&mut self) -> Result<(), EngineError> {
        let Some(rb) = self.spec_rollback.as_ref() else {
            return Ok(());
        };
        let list = self.runtime.compute()?;
        dispatch_snapshot_gdn_slot0(
            &self.catalog,
            list,
            &self.cfg,
            self.num_gdn_layers,
            (
                self.d_gdn_conv_states[0].device_addr(),
                self.d_gdn_rec_states[0].device_addr(),
            ),
            (rb.d_conv_snap.device_addr(), rb.d_rec_snap.device_addr()),
        )
    }

    pub(crate) fn replay_gdn_slot0(&mut self, n_valid: usize) -> Result<(), EngineError> {
        let rb = self
            .spec_rollback
            .as_ref()
            .ok_or_else(|| EngineError::Runtime("missing GdnSpecRollback".into()))?;
        let list = self.runtime.compute()?;
        dispatch_replay_gdn_slot0(
            &self.catalog,
            list,
            &GdnRestoreReplay36lParams {
                conv_snap: rb.d_conv_snap.device_addr(),
                rec_snap: rb.d_rec_snap.device_addr(),
                conv_base: self.d_gdn_conv_states[0].device_addr(),
                rec_base: self.d_gdn_rec_states[0].device_addr(),
                replay_qkv: rb.d_replay_qkv.device_addr(),
                replay_a: rb.d_replay_a.device_addr(),
                replay_b: rb.d_replay_b.device_addr(),
                d_layer_weights: rb.d_layer_ptrs.device_addr(),
                n_valid: n_valid as i32,
                replay_max_m: MAX_VERIFY_M as i32,
                pos_start: self.last_verify_pos_start as i32,
                num_v_heads: self.cfg.gdn_num_v_heads as i32,
                eps: self.cfg.rms_norm_eps,
                ..Default::default()
            },
            self.num_gdn_layers as i32,
            self.cfg.gdn_num_k_heads as i32,
        )
    }
}
