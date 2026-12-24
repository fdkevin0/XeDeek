//! GPU forward pass (decode `M=1` and chunked prefill `M<=256`) for [`MlaMoeState`].

use xedeek_l0::{
    DeviceArena, ImmediateList, KernelCatalog, MlaAbsorbedDecodeParams, MlaFlashPrefillParams,
    MlaKernels, MlaRopeKvWriteParams, MlaRouterArgs, W4a16Kernels,
};

use crate::linear_dispatch::WeightQuant;
use crate::models::causal::{
    finalize_last_token_lm_head, rmsnorm_f16_typed, run_prefill_chunks, update_l1_cached_tokens,
};
use crate::models::loader::stage_embed_to_dev;
use crate::moe::{MoeGpuCtx, MoePass, RoutedStep};
use crate::EngineError;

use super::state::{
    MlaChannelMixer, MlaLayerWeights, MlaMlpWeights, MlaMoeState, MlaWorkspace, MLA_KV_LORA_RANK,
    MLA_MAX_SPLITS, MLA_ROPE_DIM,
};

/// Runs chunked prefill across `tokens` starting at `pos_start`.
pub(crate) fn prefill_tokens(
    st: &mut MlaMoeState,
    tokens: &[i32],
    pos_start: usize,
    compute_last: bool,
    want_logits: bool,
) -> Result<(i32, Option<Vec<f32>>), EngineError> {
    let (max_ctx, chunk_m) = (st.max_ctx, st.prefill_chunk_m);
    run_prefill_chunks(
        "MlaMoeTarget",
        tokens,
        pos_start,
        (max_ctx, chunk_m),
        compute_last,
        want_logits,
        |chunk, pos, comp_last, logits| {
            forward_chunk(st, chunk, pos, comp_last, logits, MoePass::Prefill)
        },
    )
}

/// Executes a dense prefix MLP or MoE shared expert (`gate`, `up`, `silu_mul`, `down + residual`).
fn run_mla_mlp_accum(
    catalog: &KernelCatalog,
    list: &mut ImmediateList,
    weight_arena: &DeviceArena,
    ws_arena: &mut DeviceArena,
    mlp: &MlaMlpWeights,
    ws: &MlaWorkspace,
    m: i32,
) -> Result<(), EngineError> {
    let (d_x, d_gate, d_up, d_res) = (ws.d_norm, ws.d_mlp_gate, ws.d_mlp_up, ws.d_residual);
    let inter = mlp.gate.out_features;
    if m <= 8 && mlp.gate.quant == WeightQuant::Q8G128 && mlp.up.quant == WeightQuant::Q8G128 {
        W4a16Kernels::new(catalog).q8_g128_gate_up_silu_f16(
            list,
            &xedeek_l0::Q8GateUpSiluArgs {
                x: d_x.addr,
                gate_qw: mlp.gate.w.addr,
                gate_sc: mlp.gate.s.addr,
                up_qw: mlp.up.w.addr,
                up_sc: mlp.up.s.addr,
                out: d_gate.addr,
                m,
                inter_features: inter,
                in_features: mlp.gate.in_features,
            },
            None,
            &[],
        )?;
    } else {
        mlp.gate
            .linear_f16(catalog, list, weight_arena, ws_arena, (d_x, d_gate), m)?;
        mlp.up
            .linear_f16(catalog, list, weight_arena, ws_arena, (d_x, d_up), m)?;
        MlaKernels::new(catalog).silu_mul_f16(
            list,
            d_gate.addr,
            d_up.addr,
            d_gate.addr,
            m,
            inter,
            None,
            &[],
        )?;
    }
    mlp.down.linear_f16_residual(
        catalog,
        list,
        weight_arena,
        ws_arena,
        (d_gate, d_res, Some(d_res)),
        m,
    )?;
    Ok(())
}

/// Executes one contiguous token chunk (`1 <= tokens.len() <= prefill_chunk_m`).
pub(crate) fn forward_chunk(
    st: &mut MlaMoeState,
    tokens: &[i32],
    pos_start: usize,
    compute_last: bool,
    want_logits: bool,
    pass: MoePass,
) -> Result<(i32, Option<Vec<f32>>), EngineError> {
    let m = tokens.len();
    if m == 0 || m > st.prefill_chunk_m || pos_start + m > st.max_ctx {
        return Err(EngineError::Runtime(format!(
            "MlaMoeTarget::forward_chunk invalid m={m} pos={pos_start}"
        )));
    }
    let hidden = st.cfg.hidden_size as usize;
    let d_nope = st.cfg.qk_nope_head_dim as i32;
    let d_v = st.cfg.v_head_dim as i32;
    let eps = st.cfg.rms_norm_eps;
    let supports_unabsorbed = (d_nope == 192 && d_v == 256) || (d_nope == 128 && d_v == 128);

    {
        let list = st.runtime.compute()?;
        stage_embed_to_dev(
            &st.embed_tokens_f16,
            st.cfg.vocab_size,
            hidden,
            tokens,
            &mut st.ws.h_embed_stage,
            &mut st.ws_arena,
            list,
            st.ws.d_residual,
        )?;
    }

    for l in 0..st.layers.len() {
        let lw = st.layers[l];
        run_mla_qkv_rope(st, &lw, pos_start, m)?;
        if m > 8 && supports_unabsorbed {
            run_mla_unabsorbed_prefill(st, &lw, pos_start, m)?;
        } else {
            run_mla_absorbed_attn(st, &lw, pos_start, m)?;
        }
        {
            let list = st.runtime.compute()?;
            lw.o_proj.linear_f16_residual(
                &st.catalog,
                list,
                &st.weight_arena,
                &mut st.ws_arena,
                (st.ws.d_o_h, st.ws.d_residual, Some(st.ws.d_residual)),
                m as i32,
            )?;
            rmsnorm_f16_typed(
                &st.catalog,
                list,
                &mut st.ws_arena,
                &st.weight_arena,
                st.ws.d_residual,
                lw.post_norm,
                st.ws.d_norm,
                m as i32,
                hidden as i32,
                eps,
            )?;
        }
        run_mla_ffn(st, &lw.ffn, m, pass)?;
    }

    st.moe_exec.flush_and_save(None)?;
    update_l1_cached_tokens(&mut st.cached_tokens, pos_start, tokens);

    if !compute_last && !want_logits {
        st.runtime.compute()?.synchronize()?;
        return Ok((0, None));
    }

    let list = st.runtime.compute()?;
    finalize_last_token_lm_head(
        &st.catalog,
        list,
        &mut st.ws_arena,
        &st.weight_arena,
        st.ws.d_residual,
        st.final_norm,
        st.ws.d_norm,
        &mut st.lm_head,
        m,
        hidden,
        eps,
        want_logits,
    )
}

#[expect(
    clippy::too_many_arguments,
    reason = "MLA Q/KV LoRA projection helper taking weight/workspace arenas"
)]
fn run_mla_qa_kva_proj(
    catalog: &KernelCatalog,
    list: &mut ImmediateList,
    weight_arena: &DeviceArena,
    ws_arena: &mut DeviceArena,
    lw: &MlaLayerWeights,
    ws: &MlaWorkspace,
    q_lora: i32,
    hidden: i32,
    m: usize,
) -> Result<(), EngineError> {
    let m_i32 = m as i32;
    // Q & KV LoRA compression: fuse q_a + kv_a via planar split on M <= 8.
    if m <= 8 && lw.qkv_a_fused {
        W4a16Kernels::new(catalog).w4a16_linear_split(
            list,
            &xedeek_l0::W4a16LinearSplitArgs {
                x: ws.d_norm.addr,
                qweight: lw.q_a_proj.w.addr,
                scales: lw.q_a_proj.s.addr,
                y0: ws.d_q_a.addr,
                n0: q_lora,
                y1: ws.d_kv_a.addr,
                n1: (MLA_KV_LORA_RANK + MLA_ROPE_DIM) as i32,
                y2: 0,
                n2: 0,
                m: m_i32,
                k: hidden,
            },
            None,
            &[],
        )?;
    } else {
        lw.q_a_proj.linear_f16(
            catalog,
            list,
            weight_arena,
            ws_arena,
            (ws.d_norm, ws.d_q_a),
            m_i32,
        )?;
        lw.kv_a_proj.linear_f16(
            catalog,
            list,
            weight_arena,
            ws_arena,
            (ws.d_norm, ws.d_kv_a),
            m_i32,
        )?;
    }
    Ok(())
}

fn run_mla_qkv_rope(
    st: &mut MlaMoeState,
    lw: &MlaLayerWeights,
    pos_start: usize,
    m: usize,
) -> Result<(), EngineError> {
    let m_i32 = m as i32;
    let hidden = st.cfg.hidden_size as i32;
    let q_lora = st.cfg.q_lora_rank as i32;
    let n_heads = st.cfg.num_attention_heads as i32;
    let d_nope = st.cfg.qk_nope_head_dim as i32;
    let eps = st.cfg.rms_norm_eps;
    let rope_cos = st.ws.d_rope_cos.device_addr();
    let rope_sin = st.ws.d_rope_sin.device_addr();
    let list = st.runtime.compute()?;

    rmsnorm_f16_typed(
        &st.catalog,
        list,
        &mut st.ws_arena,
        &st.weight_arena,
        st.ws.d_residual,
        lw.in_norm,
        st.ws.d_norm,
        m_i32,
        hidden,
        eps,
    )?;
    run_mla_qa_kva_proj(
        &st.catalog,
        list,
        &st.weight_arena,
        &mut st.ws_arena,
        lw,
        &st.ws,
        q_lora,
        hidden,
        m,
    )?;
    rmsnorm_f16_typed(
        &st.catalog,
        list,
        &mut st.ws_arena,
        &st.weight_arena,
        st.ws.d_q_a,
        lw.q_a_norm,
        st.ws.d_q_a_norm,
        m_i32,
        q_lora,
        eps,
    )?;
    lw.q_b_proj.linear_f16(
        &st.catalog,
        list,
        &st.weight_arena,
        &mut st.ws_arena,
        (st.ws.d_q_a_norm, st.ws.d_q_b),
        m_i32,
    )?;
    MlaKernels::new(&st.catalog).rope_kv_write(
        list,
        &MlaRopeKvWriteParams {
            kv_a: st.ws.d_kv_a.addr,
            kv_a_norm_w: lw.kv_a_norm.addr,
            q_b: st.ws.d_q_b.addr,
            rope_cos,
            rope_sin,
            c_kv_i8: lw.kv_c_i8.addr,
            c_kv_sc: lw.kv_c_sc.addr,
            k_pe_f16: lw.kv_k_pe.addr,
            pos_start: pos_start as i32,
            n_heads,
            d_nope,
            rope_interleave: i32::from(st.cfg.rope_interleave),
            eps,
            ..Default::default()
        },
        m_i32,
        None,
        &[],
    )?;
    Ok(())
}

fn run_mla_unabsorbed_prefill(
    st: &mut MlaMoeState,
    lw: &MlaLayerWeights,
    pos_start: usize,
    m: usize,
) -> Result<(), EngineError> {
    let n_heads = st.cfg.num_attention_heads as i32;
    let d_nope = st.cfg.qk_nope_head_dim as i32;
    let d_v = st.cfg.v_head_dim as i32;
    let softmax_scale = st.cfg.mla_softmax_scale();
    let kv_total = pos_start + m;
    let h_usize = n_heads as usize;
    let kv_b_row_elems = h_usize * ((d_nope + d_v) as usize);
    let max_slab_by_qabs = (st.prefill_chunk_m * h_usize * MLA_KV_LORA_RANK) / kv_b_row_elems;
    let ml_bytes = (m * h_usize * 4).next_multiple_of(256);
    let part_o_bytes = h_usize * MLA_MAX_SPLITS * MLA_KV_LORA_RANK * 4;
    let max_slab_by_parto = part_o_bytes.saturating_sub(2 * ml_bytes) / (MLA_KV_LORA_RANK * 2);
    let slab_kv = max_slab_by_qabs
        .min(max_slab_by_parto)
        .min(st.prefill_chunk_m)
        .max(1);

    let d_kv_b_addr = st.ws.d_q_abs.addr;
    let d_state_o_addr = st.ws.d_o_latent.addr;
    let d_c_kv_f16_addr = st.ws.d_part_o.addr;
    let c_kv_bytes = (slab_kv * MLA_KV_LORA_RANK * 2).next_multiple_of(256) as u64;
    let d_state_m_addr = d_c_kv_f16_addr + c_kv_bytes;
    let d_state_l_addr = d_state_m_addr + (ml_bytes as u64);

    let list = st.runtime.compute()?;
    let mla = MlaKernels::new(&st.catalog);
    let mut kv_slab_start = 0usize;
    while kv_slab_start < kv_total {
        let slab_len = (kv_total - kv_slab_start).min(slab_kv);
        let is_last_slab = kv_slab_start + slab_len >= kv_total;
        mla.dequant_c_kv(
            list,
            lw.kv_c_i8.addr,
            lw.kv_c_sc.addr,
            d_c_kv_f16_addr,
            kv_slab_start as i32,
            slab_len as i32,
            None,
            &[],
        )?;
        lw.kv_b_proj.linear_f16(
            &st.catalog,
            list,
            &st.weight_arena,
            &mut st.ws_arena,
            (st.ws.d_part_o, st.ws.d_q_abs),
            slab_len as i32,
        )?;
        mla.unabsorbed_flash_prefill_slab(
            list,
            &MlaFlashPrefillParams {
                q_b: st.ws.d_q_b.addr,
                kv_b: d_kv_b_addr,
                k_pe_f16: lw.kv_k_pe.addr,
                state_o: d_state_o_addr,
                state_m: d_state_m_addr,
                state_l: d_state_l_addr,
                out: st.ws.d_o_h.addr,
                m: m as i32,
                pos_start: pos_start as i32,
                n_heads,
                d_nope,
                kv_slab_start: kv_slab_start as i32,
                slab_len: slab_len as i32,
                is_last_slab: i32::from(is_last_slab),
                softmax_scale,
                ..Default::default()
            },
            d_v,
            None,
            &[],
        )?;
        kv_slab_start += slab_len;
    }
    Ok(())
}

fn run_mla_absorbed_attn(
    st: &mut MlaMoeState,
    lw: &MlaLayerWeights,
    pos_start: usize,
    m: usize,
) -> Result<(), EngineError> {
    let m_i32 = m as i32;
    let n_heads = st.cfg.num_attention_heads as i32;
    let d_nope = st.cfg.qk_nope_head_dim as i32;
    let d_v = st.cfg.v_head_dim as i32;
    let softmax_scale = st.cfg.mla_softmax_scale();
    let list = st.runtime.compute()?;
    let mla = MlaKernels::new(&st.catalog);

    mla.absorb_q(
        list,
        st.ws.d_q_b.addr,
        lw.w_uk_t_q8.addr,
        lw.w_uk_t_sc.addr,
        st.ws.d_q_abs.addr,
        m_i32,
        n_heads,
        d_nope,
        None,
        &[],
    )?;
    if m <= 8 {
        let num_splits = MlaKernels::choose_num_splits(pos_start + m, m);
        mla.absorbed_decode(
            list,
            &MlaAbsorbedDecodeParams {
                q_abs: st.ws.d_q_abs.addr,
                q_b: st.ws.d_q_b.addr,
                c_kv_i8: lw.kv_c_i8.addr,
                c_kv_sc: lw.kv_c_sc.addr,
                k_pe_f16: lw.kv_k_pe.addr,
                o_latent: st.ws.d_o_latent.addr,
                part_o: st.ws.d_part_o.addr,
                part_m: st.ws.d_part_m.addr,
                part_l: st.ws.d_part_l.addr,
                n_heads,
                pos_start: pos_start as i32,
                num_splits,
                d_nope,
                softmax_scale,
                ..Default::default()
            },
            m_i32,
            None,
            &[],
        )?;
    } else {
        mla.flash_prefill(
            list,
            &MlaFlashPrefillParams {
                q_abs: st.ws.d_q_abs.addr,
                q_b: st.ws.d_q_b.addr,
                c_kv_i8: lw.kv_c_i8.addr,
                c_kv_sc: lw.kv_c_sc.addr,
                k_pe_f16: lw.kv_k_pe.addr,
                out: st.ws.d_o_latent.addr,
                m: m_i32,
                pos_start: pos_start as i32,
                n_heads,
                d_nope,
                softmax_scale,
                ..Default::default()
            },
            None,
            &[],
        )?;
    }
    mla.expand_v(
        list,
        st.ws.d_o_latent.addr,
        lw.kv_b_proj.w.addr,
        lw.kv_b_proj.s.addr,
        st.ws.d_o_h.addr,
        m_i32,
        n_heads,
        d_nope,
        d_v,
        lw.kv_b_proj.quant == WeightQuant::Q8G128,
        None,
        &[],
    )?;
    Ok(())
}

fn run_mla_ffn(
    st: &mut MlaMoeState,
    ffn: &MlaChannelMixer,
    m: usize,
    pass: MoePass,
) -> Result<(), EngineError> {
    let m_i32 = m as i32;
    match ffn {
        MlaChannelMixer::Dense(dense) => {
            let list = st.runtime.compute()?;
            run_mla_mlp_accum(
                &st.catalog,
                list,
                &st.weight_arena,
                &mut st.ws_arena,
                dense,
                &st.ws,
                m_i32,
            )?;
        }
        MlaChannelMixer::Moe(moe) => {
            let sc = st.ws.moe;
            let router_args = MlaRouterArgs {
                x: st.ws.d_norm.addr,
                gate_w: moe.router_w.addr,
                e_bias: moe.router_e_bias.opt_addr(),
                out_ids: sc.d_router_ids.addr,
                out_wts: sc.d_router_wts.addr,
                out_keff: Some(sc.d_router_keff.addr),
                m: m_i32,
                hidden: st.cfg.hidden_size as i32,
                num_experts: st.cfg.num_experts as i32,
                top_k: st.cfg.num_experts_per_tok as i32,
                n_group: st.cfg.n_group as i32,
                topk_group: st.cfg.topk_group as i32,
                norm_topk_prob: st.cfg.norm_topk_prob,
                routed_scaling_factor: st.cfg.routed_scaling_factor,
            };
            {
                let list = st.runtime.compute()?;
                let mla = MlaKernels::new(&st.catalog);
                if m == 1 {
                    mla.router_noaux_tc_m1(list, &router_args, st.ws.d_proj_tmp.addr, None, &[])?;
                } else {
                    mla.router_noaux_tc(list, &router_args, None, &[])?;
                }
            }
            let mut gpu = MoeGpuCtx {
                weight_arena: &mut st.weight_arena,
                ws_arena: &mut st.ws_arena,
                runtime: &mut st.runtime,
                catalog: &st.catalog,
            };
            st.moe_exec.exec_routed(
                &RoutedStep {
                    moe_idx: moe.moe_layer_idx,
                    m,
                    hot: &moe.hot,
                    sc: &sc,
                    d_norm: st.ws.d_norm,
                    d_res: st.ws.d_residual,
                    pass,
                },
                &mut gpu,
            )?;
            if let Some(ref sh) = moe.shared_mlp {
                let list = st.runtime.compute()?;
                run_mla_mlp_accum(
                    &st.catalog,
                    list,
                    &st.weight_arena,
                    &mut st.ws_arena,
                    sh,
                    &st.ws,
                    m_i32,
                )?;
            }
        }
    }
    Ok(())
}
