//! Gated DeltaNet (`linear_attn`) and gated PRoPE GQA-256 weight loading, forward dispatch,
//! and single-launch speculative snapshot/replay rollback for [`PagedCausalState`].

use xedeek_core::{AttnGateType, ModelConfig, TensorDType};
use xedeek_hf::{
    concat_packed_linears, load_conv1d_tap_major_f32, load_deinterleaved_q_gate, load_linear,
    probe_linear_dtype, probe_qkv_dtype, SafetensorsLoader,
};
use xedeek_l0::{AttnKernels, GdnKernels, GdnRestoreReplay36lArgs};

use crate::arena_upload::{opt_slice, WeightPass};
use crate::causal_target::{qkv_scales_equal, DevSlice, MAX_VERIFY_M};
use crate::linear_dispatch::{
    dispatch_gdn_qkv_z, upload_packed_linear_arena, LinearWeight, WeightQuant,
};
use crate::models::loader::QkvWeight;
use crate::EngineError;

use super::types::{GdnLayerWeights, PagedCausalState, PagedExecMode, PagedTokenMixer};

/// Two-pass weight reserve/upload for a Gated DeltaNet (`linear_attn`) layer.
pub(crate) fn load_gdn_mixer_pass(
    p: &mut WeightPass<'_>,
    loader: &SafetensorsLoader,
    cfg: &ModelConfig,
    fallback: TensorDType,
    lp: &str,
    gdn_layer_idx: usize,
    gate_type: AttnGateType,
) -> Result<GdnLayerWeights, EngineError> {
    let (fp8_block, hidden) = (p.fp8_block(), cfg.hidden_size as usize);
    let (gdn_qkv, gdn_v, gdn_vh, gdn_hd, gdn_conv_k) = (
        cfg.gdn_qkv_dim() as usize,
        cfg.gdn_v_dim() as usize,
        cfg.gdn_num_v_heads as usize,
        cfg.gdn_head_dim as usize,
        cfg.gdn_conv_k as usize,
    );
    let (qkv_k, z_k) = (
        format!("{lp}.linear_attn.in_proj_qkv"),
        format!("{lp}.linear_attn.in_proj_z"),
    );
    let qkv_q = WeightQuant::from_tensor_dtype(probe_linear_dtype(loader, &qkv_k, fallback))?;
    let z_q = WeightQuant::from_tensor_dtype(probe_linear_dtype(loader, &z_k, fallback))?;
    let (mut qkv, mut z) = (LinearWeight::default(), LinearWeight::default());
    if qkv_q == WeightQuant::W4A16G128 && z_q == WeightQuant::W4A16G128 {
        let (qkv_wb, qkv_sb) = (
            qkv_q.qweight_bytes(gdn_qkv, hidden),
            qkv_q.scale_bytes(gdn_qkv, hidden),
        );
        let (aw, as_) = (
            p.step_alloc(qkv_wb + z_q.qweight_bytes(gdn_v, hidden))?,
            p.step_alloc(qkv_sb + z_q.scale_bytes(gdn_v, hidden))?,
        );
        if p.is_upload() {
            let (gq, gz) = (
                load_linear(loader, &qkv_k, fallback, fp8_block)?,
                load_linear(loader, &z_k, fallback, fp8_block)?,
            );
            p.upload_with(|arena, list, ring| {
                let (w, s) = (
                    DevSlice::from_alloc(arena, aw)?,
                    DevSlice::from_alloc(arena, as_)?,
                );
                qkv = upload_packed_linear_arena(arena, list, ring, &gq, w, s)?;
                z = upload_packed_linear_arena(
                    arena,
                    list,
                    ring,
                    &gz,
                    w.offset_bytes(qkv_wb),
                    s.offset_bytes(qkv_sb),
                )?;
                Ok(())
            })?;
        }
    } else {
        qkv = p.linear_fixed(&qkv_k, qkv_q, fallback, gdn_qkv, hidden)?;
        z = p.linear_fixed(&z_k, z_q, fallback, gdn_v, hidden)?;
    }
    Ok(GdnLayerWeights {
        gdn_layer_idx,
        qkv,
        z,
        a_w: p.f16(
            &format!("{lp}.linear_attn.in_proj_a.weight"),
            gdn_vh * hidden,
        )?,
        b_w: p.f16(
            &format!("{lp}.linear_attn.in_proj_b.weight"),
            gdn_vh * hidden,
        )?,
        conv_w: p.custom_f32s(gdn_conv_k * gdn_qkv, || {
            Ok(load_conv1d_tap_major_f32(loader, &format!("{lp}.linear_attn.conv1d.weight"))?.2)
        })?,
        a_log: p.f32(&format!("{lp}.linear_attn.A_log"), gdn_vh)?,
        dt_bias: p.f32(&format!("{lp}.linear_attn.dt_bias"), gdn_vh)?,
        // Standard ones-initialized RMSNormGated: must remain unshifted (false).
        norm_w: p.norm(&format!("{lp}.linear_attn.norm.weight"), false, gdn_hd)?,
        out: p.linear_probed(
            &format!("{lp}.linear_attn.out_proj"),
            fallback,
            hidden,
            gdn_v,
        )?,
        gate_type,
    })
}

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

impl PagedCausalState {
    fn dispatch_gdn_qkv_z_proj(
        &mut self,
        gdn_w: &GdnLayerWeights,
        m: usize,
        record: bool,
    ) -> Result<(u64, u64, u64), EngineError> {
        let (hidden_u, gdn_vh_u, gdn_qkv_u, gdn_v_u) = (
            self.cfg.hidden_size as usize,
            self.cfg.gdn_num_v_heads as usize,
            self.cfg.gdn_qkv_dim() as usize,
            self.cfg.gdn_v_dim() as usize,
        );
        let list = self.runtime.compute()?;
        let mut scope = self.ws_arena.disjoint_scope();
        let x_buf = self
            .ws
            .s
            .d_norm
            .borrow_ref::<u16>(&mut scope, m * hidden_u)?;
        let y_z = self
            .ws
            .s
            .d_gdn_z
            .borrow_mut::<u16>(&mut scope, m * gdn_v_u)?;
        let (y_qkv, a_dst, b_dst) = if let (true, Some(rb)) = (record, self.spec_rollback.as_mut())
        {
            let qkv_off = gdn_w.gdn_layer_idx * MAX_VERIFY_M * gdn_qkv_u * 2;
            let ab_off = (gdn_w.gdn_layer_idx * MAX_VERIFY_M * gdn_vh_u * 2) as u64;
            (
                rb.d_replay_qkv
                    .typed_subslice_mut::<u16>(qkv_off, m * gdn_qkv_u)?,
                rb.d_replay_a.device_addr() + ab_off,
                rb.d_replay_b.device_addr() + ab_off,
            )
        } else {
            (
                self.ws
                    .s
                    .d_gdn_qkv
                    .borrow_mut::<u16>(&mut scope, m * gdn_qkv_u)?,
                self.ws.s.d_gdn_a.addr,
                self.ws.s.d_gdn_b.addr,
            )
        };
        let qkv_dst = y_qkv.device_addr();
        dispatch_gdn_qkv_z(
            &self.catalog,
            list,
            &self.weight_arena,
            &gdn_w.qkv,
            Some(&gdn_w.z),
            x_buf,
            y_qkv,
            Some(y_z),
            m as i32,
        )?;
        Ok((qkv_dst, a_dst, b_dst))
    }

    pub(crate) fn dispatch_gdn_mixer(
        &mut self,
        gdn_w: &GdnLayerWeights,
        m: usize,
        mode: PagedExecMode<'_>,
    ) -> Result<(), EngineError> {
        let (m_i32, hidden) = (m as i32, self.cfg.hidden_size as i32);
        let (gdn_vh_u, gdn_qkv_u, gdn_v_u) = (
            self.cfg.gdn_num_v_heads as usize,
            self.cfg.gdn_qkv_dim() as usize,
            self.cfg.gdn_v_dim() as usize,
        );
        let record = matches!(
            mode,
            PagedExecMode::Single {
                record_replay: true,
                ..
            }
        );
        let (qkv_dst, a_dst, b_dst) = self.dispatch_gdn_qkv_z_proj(gdn_w, m, record)?;
        let list = self.runtime.compute()?;
        GdnKernels::new(&self.catalog).gdn_ab_proj_f16(
            list,
            self.ws.s.d_norm.addr,
            gdn_w.a_w.addr,
            gdn_w.b_w.addr,
            a_dst,
            b_dst,
            gdn_vh_u as i32,
            hidden,
            m_i32,
        )?;
        match mode {
            PagedExecMode::Single {
                slot, pos_start, ..
            } => self.run_gdn_step(
                gdn_w,
                (slot, pos_start as i32, m_i32),
                [
                    qkv_dst,
                    self.ws.s.d_gdn_qkv_conv.addr,
                    self.ws.s.d_gdn_z.addr,
                    a_dst,
                    b_dst,
                    self.ws.s.d_gdn_out.addr,
                ],
            )?,
            PagedExecMode::Multi { slots, positions } => {
                for i in 0..m {
                    self.run_gdn_step(
                        gdn_w,
                        (slots[i], positions[i] as i32, 1),
                        [
                            self.ws.s.d_gdn_qkv.offset_bytes(i * gdn_qkv_u * 2).addr,
                            self.ws
                                .s
                                .d_gdn_qkv_conv
                                .offset_bytes(i * gdn_qkv_u * 2)
                                .addr,
                            self.ws.s.d_gdn_z.offset_bytes(i * gdn_v_u * 2).addr,
                            self.ws.s.d_gdn_a.offset_bytes(i * gdn_vh_u * 2).addr,
                            self.ws.s.d_gdn_b.offset_bytes(i * gdn_vh_u * 2).addr,
                            self.ws.s.d_gdn_out.offset_bytes(i * gdn_v_u * 2).addr,
                        ],
                    )?;
                }
            }
        }
        let list = self.runtime.compute()?;
        gdn_w
            .out
            .linear_f16_residual(
                &self.catalog,
                list,
                &self.weight_arena,
                &mut self.ws_arena,
                (
                    self.ws.s.d_gdn_out,
                    self.ws.s.d_residual,
                    Some(self.ws.s.d_residual),
                ),
                m_i32,
            )
            .map_err(EngineError::from)
    }

    fn run_gdn_step(
        &mut self,
        gdn_w: &GdnLayerWeights,
        (slot, pos, cnt): (usize, i32, i32),
        [qkv, conv, z, a, b, out]: [u64; 6],
    ) -> Result<(), EngineError> {
        let (gdn_kh, gdn_vh_u, gdn_qkv_u, gdn_hd) = (
            self.cfg.gdn_num_k_heads as i32,
            self.cfg.gdn_num_v_heads as usize,
            self.cfg.gdn_qkv_dim() as usize,
            self.cfg.gdn_head_dim as i32,
        );
        let q_scale = 1.0f32 / (gdn_hd as f32).sqrt();
        let gl = gdn_w.gdn_layer_idx as u64;
        let conv_st =
            self.d_gdn_conv_states[slot].device_addr() + gl * (4u64 * (gdn_qkv_u as u64) * 2);
        let rec_st = self.d_gdn_rec_states[slot].device_addr()
            + gl * ((gdn_vh_u as u64) * (gdn_hd as u64) * (gdn_hd as u64) * 4);
        let gate_type = if gdn_w.gate_type == AttnGateType::None {
            AttnGateType::Swish
        } else {
            gdn_w.gate_type
        };
        let list = self.runtime.compute()?;
        let gdn = GdnKernels::new(&self.catalog);
        gdn.gdn_conv1d_silu(
            list,
            &xedeek_l0::GdnConv1dArgs {
                qkv_in: qkv,
                conv_w: gdn_w.conv_w.addr,
                conv_bias: None,
                conv_state: conv_st,
                qkv_out: conv,
                m: cnt,
                channels: gdn_qkv_u as i32,
                ring_pos_imm: pos,
                ring_pos_dev: None,
            },
            None,
            &[],
        )?;
        if cnt > 1 {
            gdn.gdn_chunked_prefill(
                list,
                conv,
                Some(z),
                a,
                b,
                gdn_w.a_log.addr,
                gdn_w.dt_bias.addr,
                gdn_w.norm_w.addr,
                rec_st,
                out,
                cnt,
                gdn_kh,
                gdn_vh_u as i32,
                self.cfg.rms_norm_eps,
                q_scale,
                gate_type,
            )?;
        } else {
            gdn.gdn_recurrent_step(
                list,
                &xedeek_l0::GdnRecurrentArgs {
                    qkv_conv: conv,
                    z: Some(z),
                    a,
                    b,
                    a_log: gdn_w.a_log.addr,
                    dt_bias: gdn_w.dt_bias.addr,
                    norm_w: gdn_w.norm_w.addr,
                    rec_state: rec_st,
                    out,
                    m: cnt,
                    num_k_heads: gdn_kh,
                    num_v_heads: gdn_vh_u as i32,
                    eps: self.cfg.rms_norm_eps,
                    q_scale,
                    gate_type,
                },
                None,
                &[],
            )?;
        }
        Ok(())
    }

    pub(crate) fn snapshot_gdn_slot0(&mut self) -> Result<(), EngineError> {
        let Some(rb) = self.spec_rollback.as_ref() else {
            return Ok(());
        };
        let list = self.runtime.compute()?;
        let nl = self.num_gdn_layers as i32;
        GdnKernels::new(&self.catalog)
            .gdn_state_copy(
                list,
                Some(self.d_gdn_conv_states[0].device_addr()),
                Some(self.d_gdn_rec_states[0].device_addr()),
                Some(rb.d_conv_snap.device_addr()),
                Some(rb.d_rec_snap.device_addr()),
                nl * (self.cfg.gdn_qkv_dim() as i32),
                nl * (self.cfg.gdn_num_v_heads as i32),
                self.cfg.gdn_head_dim as i32,
                None,
                &[],
            )
            .map_err(EngineError::from)
    }

    pub(crate) fn replay_gdn_slot0(&mut self, n_valid: usize) -> Result<(), EngineError> {
        let rb = self
            .spec_rollback
            .as_ref()
            .ok_or_else(|| EngineError::Runtime("missing GdnSpecRollback".into()))?;
        let list = self.runtime.compute()?;
        GdnKernels::new(&self.catalog)
            .gdn_restore_and_replay_36l(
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
            )
            .map_err(EngineError::from)
    }

    pub(crate) fn dispatch_gqa256_mixer(
        &mut self,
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
        let (m_i32, hidden) = (m as i32, self.cfg.hidden_size as i32);
        let (q_dim, kv_dim, qkv_dim) = (
            self.cfg.q_dim() as usize,
            self.cfg.kv_dim() as usize,
            self.cfg.qkv_dim() as usize,
        );
        let list = self.runtime.compute()?;
        qkv.dispatch_arena(
            &self.catalog,
            &self.weight_arena,
            &mut self.ws_arena,
            list,
            self.ws.s.d_norm,
            self.ws.s.d_qkv,
            self.ws.s.d_qkv_planar,
            m_i32,
            q_dim as i32,
            kv_dim as i32,
            hidden,
        )?;
        let has_gate = if let Some(g) = gate {
            g.linear_f16(
                &self.catalog,
                list,
                &self.weight_arena,
                &mut self.ws_arena,
                (self.ws.s.d_norm, self.ws.s.d_attn_gate),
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
            } => self.run_gqa256_step(
                kv_layer_idx,
                (q_norm.opt_addr(), k_norm.opt_addr()),
                eff_gate,
                (slot, pos_start as i32, m_i32),
                (
                    self.ws.s.d_qkv.addr,
                    self.ws.s.d_q_rot.addr,
                    has_gate.then_some(self.ws.s.d_attn_gate.addr),
                    self.ws.s.d_attn_out.addr,
                ),
            )?,
            PagedExecMode::Multi { slots, positions } => {
                for i in 0..m {
                    self.run_gqa256_step(
                        kv_layer_idx,
                        (q_norm.opt_addr(), k_norm.opt_addr()),
                        eff_gate,
                        (slots[i], positions[i] as i32, 1),
                        (
                            self.ws.s.d_qkv.offset_bytes(i * qkv_dim * 2).addr,
                            self.ws.s.d_q_rot.offset_bytes(i * q_dim * 2).addr,
                            has_gate
                                .then(|| self.ws.s.d_attn_gate.offset_bytes(i * q_dim * 2).addr),
                            self.ws.s.d_attn_out.offset_bytes(i * q_dim * 2).addr,
                        ),
                    )?;
                }
            }
        }
        let list = self.runtime.compute()?;
        o_proj
            .linear_f16_residual(
                &self.catalog,
                list,
                &self.weight_arena,
                &mut self.ws_arena,
                (
                    self.ws.s.d_attn_out,
                    self.ws.s.d_residual,
                    Some(self.ws.s.d_residual),
                ),
                m_i32,
            )
            .map_err(EngineError::from)
    }

    fn run_gqa256_step(
        &mut self,
        kv_layer_idx: usize,
        (q_norm, k_norm): (Option<u64>, Option<u64>),
        gate_type: AttnGateType,
        (slot, pos, cnt): (usize, i32, i32),
        (qkv_addr, q_rot, gate, out): (u64, u64, Option<u64>, u64),
    ) -> Result<(), EngineError> {
        let (n_heads, n_kv, eps) = (
            self.cfg.num_attention_heads as i32,
            self.cfg.num_key_value_heads as i32,
            self.cfg.rms_norm_eps,
        );
        let kv_l = self.kv.layer(kv_layer_idx)?;
        let kv = xedeek_l0::PagedKvBufs {
            k_pages: kv_l.k_pages_addr(),
            k_scales: kv_l.k_scales_addr(),
            v_pages: kv_l.v_pages_addr(),
            v_scales: kv_l.v_scales_addr(),
            page_table: self.kv.page_table_addr_slot(slot),
        };
        let list = self.runtime.compute()?;
        let attn = AttnKernels::new(&self.catalog);
        attn.qknorm_prope_kvwrite(
            list,
            &xedeek_l0::QknormPropeKvwriteArgs {
                qkv: qkv_addr,
                q_norm,
                k_norm,
                rope_cos: self.ws.d_rope_cos.device_addr(),
                rope_sin: self.ws.d_rope_sin.device_addr(),
                q_out: q_rot,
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
            attn.gqa_prefill_256(
                list,
                q_rot,
                gate,
                kv.k_pages,
                kv.k_scales,
                kv.v_pages,
                kv.v_scales,
                kv.page_table,
                out,
                cnt,
                pos,
                n_heads,
                n_kv,
                gate_type,
            )?;
        } else {
            attn.gqa_decode_256(
                list,
                &xedeek_l0::GqaDecode256Args {
                    q_rot,
                    attn_gate: gate,
                    kv,
                    attn_out: out,
                    m: cnt,
                    pos_start_imm: pos,
                    pos_start_dev: None,
                    n_heads,
                    n_kv_heads: n_kv,
                    gate_type,
                },
                None,
                &[],
            )?;
        }
        Ok(())
    }
}
