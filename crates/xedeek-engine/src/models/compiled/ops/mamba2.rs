//! Stateless Mamba-2 selective state-space (SSD) loader and GPU dispatcher backed by
//! [`crate::state::StateArena`] (`mamba2.conv` + `mamba2.ssm`).

use xedeek_core::{ModelConfig, TensorDType};
use xedeek_gpu::{
    ComputeSink, DeviceBuffer, ImmediateList, L0Context, Mamba2Conv1dParams,
    Mamba2GatedGroupRmsNormParams, Mamba2Kernels, Mamba2SsdScanParams,
};

use crate::arena_upload::WeightPass;
use crate::causal_target::{DevSlice, MAX_VERIFY_M};
use crate::linear_dispatch::LinearWeight;
use crate::state::StateArena;
use crate::telemetry::op_profiler::{
    OP_TAG_GDN_AB_CONV, OP_TAG_GDN_OUT, OP_TAG_GDN_QKV_Z, OP_TAG_GDN_RECURRENT,
};
use crate::EngineError;

use super::super::{args, ws_slot, CompiledDispatchCtx, TokenMixerWeights, WsSlot};

/// Returns per-layer `(conv_state_bytes, ssm_state_bytes)` for a Mamba-2 layer.
#[must_use]
pub(crate) const fn mamba2_layer_state_bytes(cfg: &ModelConfig) -> (usize, usize) {
    let m2 = &cfg.mixer.mamba2;
    let conv_bytes = (m2.conv_k as usize) * (m2.conv_dim() as usize) * 2;
    let ssm_bytes = (m2.d_inner() as usize) * (m2.ssm_state_size as usize) * 4;
    (conv_bytes, ssm_bytes)
}

/// Action decided by [`plan_mamba2_commit`] on speculative `Verify` completion.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Mamba2CommitAction {
    /// All draft tokens were accepted (`n_valid == prev_m`); live Mamba-2 state is already exact.
    NoOp,
    /// Zero tokens accepted (`n_valid == 0 < prev_m`); restore pre-verify snapshot only.
    RestoreOnly,
    /// Partial accept (`0 < n_valid < prev_m`); restore snapshot and replay `n_valid` accepted tokens.
    RestoreAndReplay { pos_start: usize, n_valid: usize },
}

/// Pure decision function for Mamba-2 speculative verify rollback.
#[must_use]
pub(crate) const fn plan_mamba2_commit(
    prev_m: usize,
    n_valid: usize,
    pos_start: usize,
) -> Mamba2CommitAction {
    if n_valid >= prev_m {
        Mamba2CommitAction::NoOp
    } else if n_valid == 0 {
        Mamba2CommitAction::RestoreOnly
    } else {
        Mamba2CommitAction::RestoreAndReplay { pos_start, n_valid }
    }
}

/// Lazily allocated slot-0 D2D snapshot buffers for lossless Mamba-2 speculative `Verify` rollback.
pub(crate) struct Mamba2SpecRollback {
    d_conv_snap: DeviceBuffer,
    d_ssm_snap: DeviceBuffer,
    conv_bytes: usize,
    ssm_bytes: usize,
    last_verify_tokens: [i32; MAX_VERIFY_M],
}

impl Mamba2SpecRollback {
    pub(crate) fn allocate(
        ctx: &L0Context,
        state_arena: &StateArena,
        planes: [usize; 2],
    ) -> Result<Self, EngineError> {
        let conv_bytes = state_arena
            .slot_reserved_bytes(planes[0])
            .ok_or_else(|| EngineError::Runtime("missing mamba2.conv plane".into()))?;
        let ssm_bytes = state_arena
            .slot_reserved_bytes(planes[1])
            .ok_or_else(|| EngineError::Runtime("missing mamba2.ssm plane".into()))?;
        Ok(Self {
            d_conv_snap: DeviceBuffer::alloc_aligned(ctx, conv_bytes.max(64))?,
            d_ssm_snap: DeviceBuffer::alloc_aligned(ctx, ssm_bytes.max(64))?,
            conv_bytes,
            ssm_bytes,
            last_verify_tokens: [0; MAX_VERIFY_M],
        })
    }

    pub(crate) fn snapshot_slot0(
        &mut self,
        state_arena: &StateArena,
        planes: [usize; 2],
        list: &mut ImmediateList,
        tokens: &[i32],
    ) -> Result<(), EngineError> {
        if tokens.len() > MAX_VERIFY_M {
            return Err(EngineError::Runtime(format!(
                "Mamba2SpecRollback verify tokens {} > {MAX_VERIFY_M}",
                tokens.len()
            )));
        }
        self.last_verify_tokens[..tokens.len()].copy_from_slice(tokens);
        state_arena.copy_slot_to_buf(planes[0], 0, &mut self.d_conv_snap, list, self.conv_bytes)?;
        state_arena.copy_slot_to_buf(planes[1], 0, &mut self.d_ssm_snap, list, self.ssm_bytes)?;
        list.append_barrier()?;
        Ok(())
    }

    pub(crate) fn restore_slot0(
        &self,
        state_arena: &mut StateArena,
        planes: [usize; 2],
        list: &mut ImmediateList,
    ) -> Result<(), EngineError> {
        state_arena.copy_buf_to_slot(planes[0], 0, &self.d_conv_snap, list, self.conv_bytes)?;
        state_arena.copy_buf_to_slot(planes[1], 0, &self.d_ssm_snap, list, self.ssm_bytes)?;
        list.append_barrier()?;
        Ok(())
    }

    #[must_use]
    pub(crate) const fn verify_tokens(&self) -> &[i32; MAX_VERIFY_M] {
        &self.last_verify_tokens
    }
}

/// Device weight slices for one Mamba-2 SSD layer.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Mamba2LayerWeights {
    pub(crate) in_proj: LinearWeight,
    pub(crate) conv_w: DevSlice,
    pub(crate) conv_bias: DevSlice,
    pub(crate) dt_bias: DevSlice,
    pub(crate) a_neg: DevSlice,
    pub(crate) d_skip: DevSlice,
    pub(crate) norm_w: DevSlice,
    pub(crate) out_proj: LinearWeight,
}

/// Two-pass weight sizing and upload for one Mamba-2 SSD layer (`mixer.*` / `ssm_*`).
pub(crate) fn load_mamba2_layer_pass(
    p: &mut WeightPass<'_>,
    cfg: &ModelConfig,
    fb: TensorDType,
    lp: &str,
) -> Result<Mamba2LayerWeights, EngineError> {
    let m2 = &cfg.mixer.mamba2;
    let (h, nh, d_inner, conv_dim, in_dim, conv_k) = (
        cfg.hidden_size as usize,
        m2.num_heads as usize,
        m2.d_inner() as usize,
        m2.conv_dim() as usize,
        m2.in_proj_dim() as usize,
        m2.conv_k as usize,
    );
    let source = p.source()?;
    let in_proj = p.linear_probed(&format!("{lp}.mixer.in_proj"), fb, in_dim, h)?;
    let out_proj = p.linear_probed(&format!("{lp}.mixer.out_proj"), fb, h, d_inner)?;
    let conv_key = format!("{lp}.mixer.conv1d.weight");
    let a_log_key = format!("{lp}.mixer.A_log");
    let conv_w = p.custom_f32s(conv_k * conv_dim, || {
        Ok(source.load_conv1d_tap_major_f32(&conv_key, conv_dim, conv_k)?)
    })?;
    let conv_bias = if m2.use_conv_bias {
        p.f32(&format!("{lp}.mixer.conv1d.bias"), conv_dim)?
    } else {
        DevSlice::null()
    };
    let dt_bias = p.f32(&format!("{lp}.mixer.dt_bias"), nh)?;
    let a_neg = p.custom_f32s(nh, || Ok(source.load_mamba2_a_neg_f32(&a_log_key, nh)?))?;
    let d_skip = p.f32(&format!("{lp}.mixer.D"), nh)?;
    let norm_w = p.norm(&format!("{lp}.mixer.norm.weight"), false, d_inner)?;
    Ok(args!(Mamba2LayerWeights;
        in_proj: in_proj, conv_w: conv_w, conv_bias: conv_bias, dt_bias: dt_bias,
        a_neg: a_neg, d_skip: d_skip, norm_w: norm_w, out_proj: out_proj))
}

/// Dispatches one Mamba-2 SSD layer (`in_proj -> conv1d+SiLU -> SSD scan -> gated group RMSNorm -> out_proj+residual`).
pub(crate) fn dispatch_mamba2_recurrent<S: ComputeSink + ?Sized>(
    ctx: &mut CompiledDispatchCtx<'_>,
    sink: &mut S,
    (layer, mamba_idx, src, acc): (u16, u16, WsSlot, WsSlot),
) -> Result<(), EngineError> {
    let TokenMixerWeights::Mamba2(mw) = ctx.layers[layer as usize].token_mixer else {
        return Err(EngineError::Runtime(format!(
            "layer {layer} missing Mamba2"
        )));
    };
    let [conv_id, ssm_id] = ctx
        .mamba2_planes
        .ok_or_else(|| EngineError::Runtime("missing Mamba2 StateArena planes".into()))?;
    let m2 = &ctx.cfg.mixer.mamba2;
    let (d_inner, in_dim) = (m2.d_inner() as usize, m2.in_proj_dim() as usize);
    let (mut s_slot, mut s_pos) = ([0usize], [0usize]);
    let (slots, ps, step_m) =
        super::resolve_recurrent_batch(ctx.batch, &mut s_slot, &mut s_pos, "Mamba2")?;
    let (ws, m_total) = (*ctx.ws, ctx.batch.m() as i32);
    let (d_src, d_acc) = (ws_slot(&ws, src), ws_slot(&ws, acc));

    // 1. in_proj: [m, hidden] -> [m, in_proj_dim] = [z, x, B, C, dt]
    sink.set_profile_tag(OP_TAG_GDN_QKV_Z);
    mw.in_proj.linear_f16(
        ctx.catalog,
        sink,
        ctx.weight_arena,
        ctx.ws_arena,
        (d_src, ws.d_mamba_zxbc),
        m_total,
    )?;
    sink.append_barrier()?;

    // 2-3. Causal conv1d+SiLU + register-resident SSD scan per batch slot.
    dispatch_mamba2_conv_and_scan(
        ctx,
        sink,
        &mw,
        ([conv_id, ssm_id], mamba_idx as usize),
        (slots, ps, step_m),
    )?;

    // 4. Gated group-wise RMSNorm (`norm_before_gate = false`): rmsnorm_group(y * silu(z)) * w.
    let gp = Mamba2GatedGroupRmsNormParams {
        y_in: ws.d_mamba_y_f32.addr(),
        z_in: ws.d_mamba_zxbc.addr(),
        norm_w: mw.norm_w.addr(),
        out: ws.d_mamba_out.addr(),
        m: m_total,
        d_inner: d_inner as i32,
        n_groups: m2.n_groups as i32,
        z_stride: in_dim as i32,
        eps: ctx.cfg.rms_norm_eps,
        pad: 0,
    };
    Mamba2Kernels::new(ctx.catalog).mamba2_gated_group_rmsnorm(sink, &gp, None, &[])?;
    sink.append_barrier()?;

    // 5. out_proj + residual accumulate into acc.
    sink.set_profile_tag(OP_TAG_GDN_OUT);
    Ok(mw.out_proj.linear_f16_residual(
        ctx.catalog,
        sink,
        ctx.weight_arena,
        ctx.ws_arena,
        (ws.d_mamba_out, d_acc, Some(d_acc)),
        m_total,
    )?)
}

fn dispatch_mamba2_conv_and_scan<S: ComputeSink + ?Sized>(
    ctx: &CompiledDispatchCtx<'_>,
    sink: &mut S,
    mw: &super::super::Mamba2LayerWeights,
    ([conv_id, ssm_id], m_idx): ([usize; 2], usize),
    (slots, ps, step_m): (&[usize], &[usize], i32),
) -> Result<(), EngineError> {
    let m2 = &ctx.cfg.mixer.mamba2;
    let (conv_b, ssm_b) = mamba2_layer_state_bytes(ctx.cfg);
    let (d_inner, conv_dim, in_dim) = (
        m2.d_inner() as usize,
        m2.conv_dim() as usize,
        m2.in_proj_dim() as usize,
    );
    let ws = *ctx.ws;
    let mk = Mamba2Kernels::new(ctx.catalog);
    sink.set_profile_tag(OP_TAG_GDN_AB_CONV);
    for (bi, (&slot, &p)) in slots.iter().zip(ps).enumerate() {
        let oob = || EngineError::Runtime(format!("Mamba2 conv slot {slot} OOB"));
        let conv_state =
            ctx.state_arena.slice(conv_id, slot).ok_or_else(oob)?.addr() + (m_idx * conv_b) as u64;
        let cp = Mamba2Conv1dParams {
            zxbc_in: ws.d_mamba_zxbc.addr() + (bi * in_dim * 2) as u64,
            conv_w: mw.conv_w.addr(),
            conv_bias: mw.conv_bias.addr(),
            conv_state,
            xbc_out: ws.d_mamba_xbc_conv.addr() + (bi * conv_dim * 2) as u64,
            ring_pos_dev: 0,
            m: step_m,
            conv_dim: conv_dim as i32,
            in_stride: in_dim as i32,
            in_offset: d_inner as i32,
            num_chunks: (conv_dim / 64) as i32,
            ring_pos_imm: p as i32,
        };
        mk.mamba2_conv1d_silu(sink, &cp, None, &[])?;
    }
    sink.append_barrier()?;

    sink.set_profile_tag(OP_TAG_GDN_RECURRENT);
    for (bi, &slot) in slots.iter().enumerate() {
        let oob = || EngineError::Runtime(format!("Mamba2 ssm slot {slot} OOB"));
        let ssm_state =
            ctx.state_arena.slice(ssm_id, slot).ok_or_else(oob)?.addr() + (m_idx * ssm_b) as u64;
        let sp = Mamba2SsdScanParams {
            zxbc_in: ws.d_mamba_zxbc.addr() + (bi * in_dim * 2) as u64,
            xbc_conv: ws.d_mamba_xbc_conv.addr() + (bi * conv_dim * 2) as u64,
            a_neg: mw.a_neg.addr(),
            d_skip: mw.d_skip.addr(),
            dt_bias: mw.dt_bias.addr(),
            ssm_state,
            y_out: ws.d_mamba_y_f32.addr() + (bi * d_inner * 4) as u64,
            m: step_m,
            n_heads: m2.num_heads as i32,
            head_dim: m2.head_dim as i32,
            ssm_state_size: m2.ssm_state_size as i32,
            n_groups: m2.n_groups as i32,
            in_stride: in_dim as i32,
            dt_offset: (d_inner + conv_dim) as i32,
            dt_min: m2.dt_min,
            dt_max: m2.dt_max,
            pad: 0,
        };
        mk.mamba2_ssd_scan(sink, &sp, None, &[])?;
    }
    Ok(sink.append_barrier()?)
}
