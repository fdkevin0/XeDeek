//! Flash-Next QSA input-projection, QKNorm/RoPE/KV-write, and GQA-256 dispatch helpers.

use xedeek_core::{AttnGateType, ModelConfig};
use xedeek_l0::{
    AttnKernels, ComputeSink, DevBufMut, DeviceArena, Gqa256Params, KernelCatalog, L0Result,
    PagedKvBufs, QknormPropeKvwriteParams, QknormPropeKvwriteWithIdxParams, QsaIndexerPrepQkParams,
    QsaIndexerScoreTopkParams, TypedResidual, W4a16Kernels,
};

use crate::causal_target::DevSlice;
use crate::flash_next::model_config_types::OP_TAG_QSA_ALL;
use crate::flash_next::model_types::{QsaLayerDeviceWeights, WorkspaceSlices};
use crate::linear_dispatch::{dispatch_qkv_nvfp4_arena, LinearWeightRef, WeightQuant};

/// Dispatches Flash-Next QSA input projections (`qkv`, optional `attn_gate`, optional `idx_qk`),
/// returning `(has_gate, has_idx)`.
#[expect(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    reason = "flat Flash-Next QSA input projection operands across NVFP4, fused W4A16 split, and dense paths"
)]
pub(crate) fn dispatch_qsa_qkv_gate_idx<S: ComputeSink + ?Sized>(
    cat: &KernelCatalog,
    sink: &mut S,
    cfg: &ModelConfig,
    w_arena: &DeviceArena,
    ws_arena: &mut DeviceArena,
    ws: &WorkspaceSlices,
    qsa: &QsaLayerDeviceWeights,
    replay_idx: Option<DevBufMut<'_, u16>>,
    m: i32,
    use_planar_qkv: bool,
) -> L0Result<(bool, bool)> {
    let (has_gate, has_idx) = (
        qsa.gate_w.addr() != 0 && cfg.attn_gate_type != AttnGateType::None,
        qsa.idx_qk_w.addr() != 0,
    );
    let (q_dim, qkv_dim, idx_dim, h) = (
        cfg.q_dim() as i32,
        cfg.qkv_dim() as i32,
        ((cfg.qsa_indexer_heads + 1) * cfg.qsa_indexer_head_dim) as i32,
        cfg.hidden_size as i32,
    );
    let (planar, nvfp4, m_u) = (
        (use_planar_qkv && ws.qkv_planar.addr() != 0).then_some(ws.qkv_planar),
        qsa.qkv_quant == WeightQuant::Nvfp4G16,
        m as usize,
    );
    sink.set_profile_tag(OP_TAG_QSA_ALL);
    if nvfp4 {
        dispatch_qkv_nvfp4_arena(
            cat,
            ws_arena,
            sink,
            ws.norm.addr(),
            qsa.qkv_w.addr(),
            qsa.qkv_s.addr(),
            qsa.qkv_gs,
            ws.qkv,
            planar,
            m,
            q_dim,
            (qkv_dim - q_dim) / 2,
            h,
        )?;
    }
    let mut scope = ws_arena.disjoint_scope();
    let x = ws.norm.borrow_ref::<u16>(&mut scope, m_u * h as usize)?;
    let y_gate = has_gate
        .then(|| {
            ws.attn_gate
                .borrow_mut::<u16>(&mut scope, m_u * q_dim as usize)
        })
        .transpose()?;
    let y_idx = match replay_idx {
        Some(buf) => Some(buf),
        None => has_idx
            .then(|| {
                ws.qsa_idx_qk_f16
                    .borrow_mut::<u16>(&mut scope, m_u * idx_dim as usize)
            })
            .transpose()?,
    };
    if !nvfp4 {
        let y_qkv = ws
            .qkv
            .borrow_mut::<u16>(&mut scope, m_u * qkv_dim as usize)?;
        if qsa.qkv_quant == WeightQuant::W4A16G128 {
            let (y1, n1) = y_gate
                .as_ref()
                .filter(|_| qsa.gate_concat)
                .map_or((0, 0), |g| (g.device_addr(), q_dim));
            let (y2, n2) = y_idx
                .as_ref()
                .filter(|_| qsa.idx_concat)
                .map_or((0, 0), |i| (i.device_addr(), idx_dim));
            let args = xedeek_l0::W4a16LinearSplitArgs {
                x: x.device_addr(),
                qweight: qsa.qkv_w.addr(),
                scales: qsa.qkv_s.addr(),
                y0: y_qkv.device_addr(),
                n0: qkv_dim,
                y1,
                n1,
                y2,
                n2,
                m,
                k: h,
            };
            W4a16Kernels::new(cat).w4a16_linear_split(sink, &args, None, &[])?;
        } else {
            LinearWeightRef::from_slices(
                qsa.qkv_quant,
                w_arena,
                qsa.qkv_w,
                qsa.qkv_s,
                qsa.qkv_gs[0],
                qkv_dim,
                h,
            )?
            .dispatch(cat, sink, x, y_qkv, TypedResidual::None, m)?;
        }
    }
    let mut run_aux = |concat: bool, y: Option<DevBufMut<'_, u16>>, (q, w, s, gs, n)| {
        if let (false, Some(out)) = (concat, y) {
            LinearWeightRef::from_slices(q, w_arena, w, s, gs, n, h)?.dispatch(
                cat,
                sink,
                x,
                out,
                TypedResidual::None,
                m,
            )?;
        }
        L0Result::Ok(())
    };
    run_aux(
        qsa.gate_concat,
        y_gate,
        (qsa.gate_quant, qsa.gate_w, qsa.gate_s, qsa.gate_gs, q_dim),
    )?;
    run_aux(
        qsa.idx_concat,
        y_idx,
        (
            qsa.idx_qk_quant,
            qsa.idx_qk_w,
            qsa.idx_qk_s,
            qsa.idx_qk_gs,
            idx_dim,
        ),
    )?;
    Ok((has_gate, has_idx))
}

/// Dispatches `qknorm_prope_kvwrite` (or fused `qknorm_prope_kvwrite_with_idx` when `idx` is `Some`).
#[expect(
    clippy::too_many_arguments,
    reason = "shared QKNorm + RoPE + paged KV-write helper"
)]
pub(crate) fn dispatch_qknorm_prope_kvwrite<S: ComputeSink + ?Sized>(
    cat: &KernelCatalog,
    sink: &mut S,
    w: &DeviceArena,
    cfg: &ModelConfig,
    (q_norm, k_norm): (DevSlice, DevSlice),
    (rope_cos, rope_sin): (u64, u64),
    (qkv, q_out): (u64, u64),
    kv: PagedKvBufs,
    idx: Option<(u64, DevSlice, DevSlice, DevSlice)>,
    (m, pos_start): (i32, i32),
) -> L0Result<()> {
    let (n_heads, n_kv_heads, eps) = (
        cfg.num_attention_heads as i32,
        cfg.num_key_value_heads as i32,
        cfg.rms_norm_eps,
    );
    let chk = |s: DevSlice, n| {
        s.is_null()
            .then_some(0)
            .map_or_else(|| s.checked_addr(w, n), Ok)
    };
    let (qn, kn, attn) = (
        chk(q_norm, 1024)?,
        chk(k_norm, 1024)?,
        AttnKernels::new(cat),
    );
    if let Some((idx_qk_f16, iqn, ikn, k_idx)) = idx {
        let p = QknormPropeKvwriteWithIdxParams {
            qkv,
            q_norm: qn,
            k_norm: kn,
            rope_cos,
            rope_sin,
            q_out,
            k_pages: kv.k_pages,
            k_scales: kv.k_scales,
            v_pages: kv.v_pages,
            v_scales: kv.v_scales,
            page_table: kv.page_table,
            idx_qk_f16,
            idx_q_norm: chk(iqn, 128 * 4)?,
            idx_k_norm: chk(ikn, 128 * 4)?,
            k_idx_cache: k_idx.addr(),
            pos_start_imm: pos_start,
            n_heads,
            n_kv_heads,
            m,
            idx_compress: cfg.qsa_compress as i32,
            eps,
            ..Default::default()
        };
        attn.qknorm_prope_kvwrite_with_idx(sink, &p, None, &[])
    } else {
        let p = QknormPropeKvwriteParams {
            qkv,
            q_norm: qn,
            k_norm: kn,
            rope_cos,
            rope_sin,
            q_out,
            k_pages: kv.k_pages,
            k_scales: kv.k_scales,
            v_pages: kv.v_pages,
            v_scales: kv.v_scales,
            page_table: kv.page_table,
            pos_start_imm: pos_start,
            n_heads,
            n_kv_heads,
            eps,
            ..Default::default()
        };
        attn.qknorm_prope_kvwrite(sink, &p, m, None, &[])
    }
}

/// Dispatches QSA indexer `prep_qk` + `score_topk` (single-row prefill or batched decode/verify).
#[expect(
    clippy::too_many_arguments,
    reason = "shared QSA indexer prep+score helper"
)]
pub(crate) fn dispatch_qsa_indexer<S: ComputeSink + ?Sized>(
    cat: &KernelCatalog,
    sink: &mut S,
    cfg: &ModelConfig,
    ws: &WorkspaceSlices,
    qsa: &QsaLayerDeviceWeights,
    (idx_qk, k_idx_cache): (u64, DevSlice),
    (m, pos, budget, max_blocks): (i32, i32, i32, i32),
    batched: bool,
) -> L0Result<()> {
    let (comp, eps, attn) = (
        cfg.qsa_compress.max(1) as i32,
        cfg.rms_norm_eps,
        AttnKernels::new(cat),
    );
    let (iqn, ikn, q_idx) = (
        qsa.idx_q_norm.opt_addr(),
        qsa.idx_k_norm.opt_addr(),
        Some(ws.qsa_q_idx.addr()),
    );
    let mut sp = QsaIndexerScoreTopkParams {
        q_idx: ws.qsa_q_idx.addr(),
        k_idx: k_idx_cache.addr(),
        head_weights: qsa.idx_wt.addr(),
        scores_scratch: ws.qsa_scores.addr(),
        out_indices: ws.qsa_indices.addr(),
        out_count: ws.qsa_count.addr(),
        compress: comp,
        budget,
        use_relu: 1,
        scale: 1.0 / (128.0_f32).sqrt(),
        ..Default::default()
    };
    let mut prep = QsaIndexerPrepQkParams {
        qk_f16: idx_qk,
        q_norm: iqn.unwrap_or(0),
        k_norm: ikn.unwrap_or(0),
        q_idx_out: q_idx.unwrap_or(0),
        k_idx_cache: k_idx_cache.opt_addr().unwrap_or(0),
        m,
        pos_start_imm: pos,
        compress: comp,
        eps,
        ..Default::default()
    };
    if batched {
        prep.k_idx_causal_out = ws.qsa_k_idx_causal.addr();
        attn.qsa_indexer_prep_qk_batched(sink, &prep)?;
        (
            sp.k_idx_causal,
            sp.m,
            sp.pos_start_imm,
            sp.score_stride,
            sp.out_stride,
        ) = (ws.qsa_k_idx_causal.addr(), m, pos, max_blocks, budget);
        attn.qsa_indexer_score_topk_batched(sink, &sp, 0)
    } else {
        attn.qsa_indexer_prep_qk(sink, &prep)?;
        sp.kv_len_imm = pos + m;
        attn.qsa_indexer_score_topk(sink, &sp, 0)
    }
}

/// Dispatches `gqa_prefill_256` (`m > 8`) or `gqa_decode_256[_split]` (`m <= 8`) against `kv`.
pub(crate) fn dispatch_gqa_256<S: ComputeSink + ?Sized>(
    cat: &KernelCatalog,
    sink: &mut S,
    cfg: &ModelConfig,
    kv: PagedKvBufs,
    (q_rot, attn_gate, attn_out, split_scratch): (u64, Option<u64>, u64, u64),
    (m, pos_start): (i32, i32),
    use_split: bool,
) -> L0Result<()> {
    let (gt, attn) = (cfg.attn_gate_type, AttnKernels::new(cat));
    let params = Gqa256Params {
        q_rot,
        attn_gate: attn_gate.unwrap_or(0),
        k_pages: kv.k_pages,
        k_scales: kv.k_scales,
        v_pages: kv.v_pages,
        v_scales: kv.v_scales,
        page_table: kv.page_table,
        out: attn_out,
        m,
        pos_start_imm: pos_start,
        n_heads: cfg.num_attention_heads as i32,
        n_kv_heads: cfg.num_key_value_heads as i32,
        ..Default::default()
    };
    if m > 8 {
        attn.gqa_prefill_256(sink, &params, gt)
    } else if use_split {
        attn.gqa_decode_256_split(sink, &params, gt, split_scratch, None, None, &[])
    } else {
        attn.gqa_decode_256(sink, &params, gt, None, &[])
    }
}

#[cfg(test)]
mod tests {
    use crate::causal_target::qkv_scales_equal;
    use crate::flash_next::model_types::{
        LayerDeviceWeights, QsaLayerDeviceWeights, SharedExpertWeights,
    };
    use crate::gdn::GdnLayerWeights;
    use crate::linear_dispatch::WeightQuant;

    #[test]
    fn mixed_layer_quant_defaults_and_selection() {
        let gdn = GdnLayerWeights::default();
        let qsa = QsaLayerDeviceWeights::default();
        let shared = SharedExpertWeights::default();
        let one = 1.0f32.to_bits();
        assert_eq!(gdn.qkv.quant, WeightQuant::W4A16G128);
        assert_eq!(gdn.qkv.global_scale.to_bits(), one);
        assert!(gdn.z.is_none());
        assert_eq!(gdn.out.global_scale.to_bits(), one);
        assert_eq!(qsa.qkv_quant, WeightQuant::W4A16G128);
        assert_eq!(qsa.qkv_gs, [1.0, 1.0, 1.0]);
        assert_eq!(qsa.gate_quant, WeightQuant::W4A16G128);
        assert_eq!(qsa.gate_gs.to_bits(), one);
        assert_eq!(qsa.o_proj.global_scale.to_bits(), one);
        assert_eq!(shared.gu_quant, WeightQuant::W4A16G128);
        assert_eq!(shared.dn.global_scale.to_bits(), one);

        let nv_qsa = QsaLayerDeviceWeights {
            qkv_quant: WeightQuant::Nvfp4G16,
            qkv_gs: [0.25, 0.5, 0.75],
            ..QsaLayerDeviceWeights::default()
        };
        let nv_shared = SharedExpertWeights {
            gu_quant: WeightQuant::Nvfp4G16,
            ..SharedExpertWeights::default()
        };
        let mut nv = LayerDeviceWeights::new_qsa(nv_qsa);
        nv.shared_expert = Some(nv_shared);
        assert!(nv.gdn().is_none());
        let nv_q = nv.qsa().expect("QSA variant");
        assert_ne!(nv_q.qkv_quant, qsa.qkv_quant);
        assert!(!qkv_scales_equal(nv_q.qkv_gs));
        assert_eq!(
            nv.shared_expert.as_ref().map(|s| s.gu_quant),
            Some(WeightQuant::Nvfp4G16)
        );
    }
}
