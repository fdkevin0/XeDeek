//! Stateless Dynamic Sparse Attention (`DSA` NoPE MQA-1 with Lightning Indexer + radix top-K)
//! dispatchers shared by trunk `FusedOp::DsaAttention` and embedded Depth-3 MTP.

use xedeek_core::ModelConfig;
use xedeek_gpu::{
    ComputeSink, DeviceArena, DsaIndexerScoresArgs, DsaKvScatterArgs, DsaMqa256FwdParams,
    KernelCatalog, LayerNormF16Args, NemoChonkKernels,
};

use crate::causal_target::DevSlice;
use crate::linear_dispatch::LinearWeight;
use crate::state::StateArena;
use crate::telemetry::op_profiler::OP_TAG_DSA_ATTN;
use crate::EngineError;

use super::super::{
    args, pod, ws_slot, CompiledDispatchCtx, CompiledWsSlices, DsaLayerWeights, TokenMixerWeights,
    WsSlot, NEMOCHONK_DSA_MAX_SPLITS,
};

/// Borrowed GPU arena bundle for stateless DSA and Latent MoE kernel dispatch.
pub(crate) struct DsaExecEnv<'a> {
    pub(crate) catalog: &'a KernelCatalog,
    pub(crate) cfg: &'a ModelConfig,
    pub(crate) weight_arena: &'a DeviceArena,
    pub(crate) ws_arena: &'a mut DeviceArena,
    pub(crate) ws: &'a CompiledWsSlices,
}

impl<'a> DsaExecEnv<'a> {
    pub(crate) fn from_ctx(ctx: &'a mut CompiledDispatchCtx<'_>) -> Self {
        args!(Self; catalog: ctx.catalog, cfg: ctx.cfg, weight_arena: ctx.weight_arena, ws_arena: ctx.ws_arena, ws: ctx.ws)
    }

    pub(crate) fn lin<S: ComputeSink + ?Sized>(
        &mut self,
        sink: &mut S,
        w: &LinearWeight,
        io: (DevSlice, DevSlice),
        m: i32,
    ) -> Result<(), EngineError> {
        Ok(w.linear_f16(self.catalog, sink, self.weight_arena, self.ws_arena, io, m)?)
    }
}

/// Resolves `[k_cache, v_cache, ik_cache]` slices from `StateArena` for a DSA plane triple.
pub(crate) fn resolve_dsa_state(
    state_arena: &StateArena,
    plane: [usize; 3],
    slot: usize,
) -> Result<[DevSlice; 3], EngineError> {
    let mut out = [DevSlice::null(); 3];
    for (dst, id) in out.iter_mut().zip(plane) {
        *dst = state_arena
            .slice(id, slot)
            .ok_or_else(|| EngineError::Runtime(format!("missing DSA StateArena id={id}")))?;
    }
    Ok(out)
}

/// Writes DSA K/V and Lightning Indexer K cache for `[pos_start..pos_start+m]` (used by both
/// full DSA mixer and MTP KV-only prefill).
pub(crate) fn run_dsa_kv_and_indexer_k<S: ComputeSink + ?Sized>(
    env: &mut DsaExecEnv<'_>,
    sink: &mut S,
    dsa: &DsaLayerWeights,
    [k_cache, v_cache, ik_cache]: [DevSlice; 3],
    (x_in, m, pos_start): (DevSlice, i32, i32),
) -> Result<(), EngineError> {
    let (nh, hd, id) = (
        env.cfg.num_attention_heads as i32,
        env.cfg.head_dim as i32,
        env.cfg.nemochonk.dsa_idx_head_dim as i32,
    );
    let (qd, ws) = (nh * hd, *env.ws);
    env.lin(sink, &dsa.wqkv, (x_in, ws.d_qkv), m)?;
    sink.append_barrier()?;
    let nc = NemoChonkKernels::new(env.catalog);
    let scatter = args!(DsaKvScatterArgs; qkv_in: ws.d_qkv.addr(), k_cache: k_cache.addr(),
        v_cache: v_cache.addr(), m: m, q_dim: qd, head_dim: hd, qkv_stride: qd + 2 * hd, start_pos: pos_start);
    nc.dsa_kv_scatter(sink, &scatter, None, &[])?;
    env.lin(sink, &dsa.idx_wk, (x_in, ws.d_idx_k_raw), m)?;
    sink.append_barrier()?;
    let ik_dst = ik_cache
        .offset_bytes((pos_start as usize) * (id as usize) * 2)
        .addr();
    let ln = args!(LayerNormF16Args; x: ws.d_idx_k_raw.addr(), w: dsa.idx_k_norm_w.addr(),
        b: dsa.idx_k_norm_b.addr(), out: ik_dst, m: m, dim: id, eps: env.cfg.nemochonk.dsa_idx_norm_eps);
    Ok(nc.layernorm_f16(sink, &ln, None, &[])?)
}

fn run_dsa_indexer_topk<S: ComputeSink + ?Sized>(
    env: &mut DsaExecEnv<'_>,
    sink: &mut S,
    dsa: &DsaLayerWeights,
    ik_cache: DevSlice,
    (x_in, m, pos_start): (DevSlice, i32, i32),
) -> Result<u64, EngineError> {
    let nc_cfg = env.cfg.nemochonk;
    let (total_len, dsa_topk) = (pos_start + m, nc_cfg.dsa_topk as i32);
    if total_len <= dsa_topk {
        return Ok(0);
    }
    let (dim, ih, id, ws) = (
        env.cfg.hidden_size as i32,
        nc_cfg.dsa_idx_heads as i32,
        nc_cfg.dsa_idx_head_dim as i32,
        *env.ws,
    );
    let nc = NemoChonkKernels::new(env.catalog);
    let ln = args!(LayerNormF16Args; x: x_in.addr(), w: dsa.idx_q_norm_w.addr(),
        b: dsa.idx_q_norm_b.addr(), out: ws.d_idx_q_norm.addr(), m: m, dim: dim, eps: nc_cfg.dsa_idx_norm_eps);
    nc.layernorm_f16(sink, &ln, None, &[])?;
    sink.append_barrier()?;
    env.lin(sink, &dsa.idx_wq_b, (ws.d_idx_q_norm, ws.d_idx_q), m)?;
    env.lin(sink, &dsa.idx_weights_proj, (x_in, ws.d_idx_w), m)?;
    sink.append_barrier()?;
    let sc = args!(DsaIndexerScoresArgs; iq: ws.d_idx_q.addr(), ik_cache: ik_cache.addr(),
        iw: ws.d_idx_w.addr(), scores_out: ws.d_idx_scores.addr(), q_len: m, kv_len: total_len,
        start_pos: pos_start, score_stride: total_len, iw_stride: (ih as usize).next_multiple_of(16) as i32,
        inv_sqrt_hd: ((ih * id) as f32).sqrt().recip());
    nc.dsa_indexer_scores(sink, &sc, None, &[])?;
    sink.append_barrier()?;
    nc.dsa_radix_topk(
        sink,
        ws.d_idx_scores.addr(),
        ws.d_idx_topk.addr(),
        m,
        pos_start,
        total_len,
        dsa_topk,
        None,
        &[],
    )?;
    Ok(ws.d_idx_topk.addr())
}

/// Executes full DSA NoPE MQA-1 mixer (`wqkv` + KV/IK write + optional indexer top-K + MQA-256 + `wo`).
pub(crate) fn run_dsa_mixer<S: ComputeSink + ?Sized>(
    env: &mut DsaExecEnv<'_>,
    sink: &mut S,
    dsa: &DsaLayerWeights,
    caches: [DevSlice; 3],
    (x_in, y_out, m, pos_start): (DevSlice, DevSlice, i32, i32),
) -> Result<(), EngineError> {
    run_dsa_kv_and_indexer_k(env, sink, dsa, caches, (x_in, m, pos_start))?;
    sink.append_barrier()?;
    let topk_ptr = run_dsa_indexer_topk(env, sink, dsa, caches[2], (x_in, m, pos_start))?;
    if topk_ptr != 0 {
        sink.append_barrier()?;
    }
    let (nh, hd, dsa_topk, ws) = (
        env.cfg.num_attention_heads as i32,
        env.cfg.head_dim as i32,
        env.cfg.nemochonk.dsa_topk as i32,
        *env.ws,
    );
    let nc = NemoChonkKernels::new(env.catalog);
    let eff = (pos_start + m).min(dsa_topk);
    let splits = if m == 1 && eff >= 128 {
        ((eff + 63) / 64).clamp(2, NEMOCHONK_DSA_MAX_SPLITS as i32)
    } else {
        1
    };
    let p = pod!(DsaMqa256FwdParams; q_in = ws.d_qkv.addr(), k_cache = caches[0].addr(), v_cache = caches[1].addr(),
        topk_ids = topk_ptr, out = if splits == 1 { ws.d_attn_out.addr() } else { 0 },
        partial_o = if splits > 1 { ws.d_mla_part_o.addr() } else { 0 },
        partial_ml = if splits > 1 { ws.d_mla_part_m.addr() } else { 0 },
        q_len = m, start_pos = pos_start, topk = dsa_topk, q_stride = nh * hd + 2 * hd,
        n_heads = nh, num_splits = splits, scale = (hd as f32).sqrt().recip());
    nc.dsa_mqa256_fwd(sink, &p, None, &[])?;
    if splits > 1 {
        sink.append_barrier()?;
        nc.dsa_mqa256_split_reduce(
            sink,
            ws.d_mla_part_o.addr(),
            ws.d_mla_part_m.addr(),
            ws.d_attn_out.addr(),
            m,
            nh,
            splits,
            None,
            &[],
        )?;
    }
    sink.append_barrier()?;
    env.lin(sink, &dsa.wo, (ws.d_attn_out, y_out), m)
}

pub(crate) fn dispatch_dsa_attention<S: ComputeSink + ?Sized>(
    ctx: &mut CompiledDispatchCtx<'_>,
    sink: &mut S,
    (layer, dsa_idx, src, dst): (u16, u16, WsSlot, WsSlot),
) -> Result<(), EngineError> {
    let TokenMixerWeights::Dsa(dsa) = ctx.layers[layer as usize].token_mixer else {
        return Err(EngineError::Runtime(format!("layer {layer} missing DSA")));
    };
    let (slot, pos_start) = ctx.batch.slot_pos_at(0);
    let plane = *ctx
        .dsa_planes
        .get(dsa_idx as usize)
        .ok_or_else(|| EngineError::Runtime(format!("DSA plane {dsa_idx} OOB")))?;
    let caches = resolve_dsa_state(ctx.state_arena, plane, slot)?;
    let (x_in, y_out, m) = (
        ws_slot(ctx.ws, src),
        ws_slot(ctx.ws, dst),
        ctx.batch.m() as i32,
    );
    sink.set_profile_tag(OP_TAG_DSA_ATTN);
    let mut env = DsaExecEnv::from_ctx(ctx);
    run_dsa_mixer(
        &mut env,
        sink,
        &dsa,
        caches,
        (x_in, y_out, m, pos_start as i32),
    )
}
