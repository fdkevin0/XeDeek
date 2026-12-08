//! GPU forward pass (decode `M=1` and chunked prefill `M<=256`) for [`MlaMoeState`].

use xedeek_l0::{
    MiscKernels, MlaAbsorbedDecodeArgs, MlaFlashPrefillArgs, MlaKernels, MlaRopeKvWriteArgs,
    MlaUnabsorbedPrefillSlabArgs, W4a16Kernels,
};

use crate::lm_head::WeightQuant;
use crate::qwen3_dense::stage_embed_rows;
use crate::EngineError;

use super::moe_exec::{
    flush_pending_mla_promotions, mla_linear, run_mla_mlp_accum, run_mla_moe_m1,
    run_mla_moe_prefill_chunk,
};
use super::state::{MlaMoeState, MLA_KV_LORA_RANK, MLA_MAX_SPLITS, MLA_ROPE_DIM};

/// Runs chunked prefill across `tokens` starting at `pos_start`.
pub(crate) fn prefill_tokens(
    st: &mut MlaMoeState,
    tokens: &[i32],
    pos_start: usize,
    compute_last: bool,
    want_logits: bool,
) -> Result<(i32, Option<Vec<f32>>), EngineError> {
    if tokens.is_empty() {
        return Err(EngineError::Runtime(
            "MlaMoeTarget::prefill_tokens requires non-empty tokens".into(),
        ));
    }
    if pos_start + tokens.len() > st.max_ctx {
        return Err(EngineError::Runtime(format!(
            "sequence length {} exceeds max_ctx={}",
            pos_start + tokens.len(),
            st.max_ctx
        )));
    }
    let mut out = (0i32, None);
    let mut offset = 0usize;
    while offset < tokens.len() {
        let chunk_len = (tokens.len() - offset).min(st.prefill_chunk_m);
        let is_last = offset + chunk_len == tokens.len();
        out = forward_chunk(
            st,
            &tokens[offset..offset + chunk_len],
            pos_start + offset,
            compute_last && is_last,
            want_logits && is_last,
        )?;
        offset += chunk_len;
    }
    Ok(out)
}

/// Executes one contiguous token chunk (`1 <= tokens.len() <= prefill_chunk_m`).
pub(crate) fn forward_chunk(
    st: &mut MlaMoeState,
    tokens: &[i32],
    pos_start: usize,
    compute_last: bool,
    want_logits: bool,
) -> Result<(i32, Option<Vec<f32>>), EngineError> {
    let m = tokens.len();
    if m == 0 || m > st.prefill_chunk_m {
        return Err(EngineError::Runtime(format!(
            "MlaMoeTarget::forward_chunk invalid m={m} (max={})",
            st.prefill_chunk_m
        )));
    }
    if pos_start + m > st.max_ctx {
        return Err(EngineError::Runtime(format!(
            "position {} exceeds max_ctx={}",
            pos_start + m,
            st.max_ctx
        )));
    }

    let hidden = st.cfg.hidden_size as usize;
    let q_lora = st.cfg.q_lora_rank as i32;
    let n_heads = st.cfg.num_attention_heads as i32;
    let d_nope = st.cfg.qk_nope_head_dim as i32;
    let d_v = st.cfg.v_head_dim as i32;
    let eps = st.cfg.rms_norm_eps;
    let rope_interleave = st.cfg.rope_interleave;
    let softmax_scale = st.cfg.mla_softmax_scale();
    let first_dense = st.cfg.first_k_dense_replace as usize;
    let m_i32 = m as i32;

    // 1. Stage embedding rows on host -> H2D into `d_residual`.
    let emb_bytes = stage_embed_rows(
        &st.embed_tokens_f16,
        st.cfg.vocab_size,
        hidden,
        tokens,
        &mut st.ws.h_embed_stage,
    )?;
    {
        let list = st.runtime.compute()?;
        st.ws.d_residual.copy_h2d(
            &mut st.ws_arena,
            list,
            &st.ws.h_embed_stage,
            0,
            emb_bytes,
            None,
            &[],
        )?;
    }

    let rope_cos_addr = st.ws.d_rope_cos.device_addr();
    let rope_sin_addr = st.ws.d_rope_sin.device_addr();

    // 2. Transformer layers.
    for l in 0..st.layers.len() {
        let lw = st.layers[l];
        {
            let misc = MiscKernels::new(&st.catalog);
            let mla = MlaKernels::new(&st.catalog);
            let list = st.runtime.compute()?;

            // 2a. Pre-attention RMSNorm
            misc.rmsnorm(
                list,
                st.ws.d_residual.addr,
                lw.in_norm.addr,
                st.ws.d_norm.addr,
                m_i32,
                hidden as i32,
                eps,
                None,
                &[],
            )?;

            // 2b..2c. Q & KV LoRA compression: fuse q_a + kv_a via planar split on M <= 8
            if m <= 8 && lw.qkv_a_fused {
                W4a16Kernels::new(&st.catalog).w4a16_linear_split(
                    list,
                    st.ws.d_norm.addr,
                    lw.q_a_proj.w.addr,
                    lw.q_a_proj.s.addr,
                    st.ws.d_q_a.addr,
                    q_lora,
                    st.ws.d_kv_a.addr,
                    (MLA_KV_LORA_RANK + MLA_ROPE_DIM) as i32,
                    0,
                    0,
                    m_i32,
                    hidden as i32,
                    None,
                    &[],
                )?;
                misc.rmsnorm(
                    list,
                    st.ws.d_q_a.addr,
                    lw.q_a_norm.addr,
                    st.ws.d_q_a_norm.addr,
                    m_i32,
                    q_lora,
                    eps,
                    None,
                    &[],
                )?;
                mla_linear(
                    &st.catalog,
                    list,
                    &lw.q_b_proj,
                    st.ws.d_q_a_norm.addr,
                    st.ws.d_q_b.addr,
                    m,
                    None,
                    st.ws.d_proj_tmp.addr,
                )?;
            } else {
                mla_linear(
                    &st.catalog,
                    list,
                    &lw.q_a_proj,
                    st.ws.d_norm.addr,
                    st.ws.d_q_a.addr,
                    m,
                    None,
                    st.ws.d_proj_tmp.addr,
                )?;
                misc.rmsnorm(
                    list,
                    st.ws.d_q_a.addr,
                    lw.q_a_norm.addr,
                    st.ws.d_q_a_norm.addr,
                    m_i32,
                    q_lora,
                    eps,
                    None,
                    &[],
                )?;
                mla_linear(
                    &st.catalog,
                    list,
                    &lw.q_b_proj,
                    st.ws.d_q_a_norm.addr,
                    st.ws.d_q_b.addr,
                    m,
                    None,
                    st.ws.d_proj_tmp.addr,
                )?;
                mla_linear(
                    &st.catalog,
                    list,
                    &lw.kv_a_proj,
                    st.ws.d_norm.addr,
                    st.ws.d_kv_a.addr,
                    m,
                    None,
                    st.ws.d_proj_tmp.addr,
                )?;
            }
            mla.rope_kv_write(
                list,
                &MlaRopeKvWriteArgs {
                    kv_a: st.ws.d_kv_a.addr,
                    kv_a_norm_w: lw.kv_a_norm.addr,
                    q_b: st.ws.d_q_b.addr,
                    rope_cos: rope_cos_addr,
                    rope_sin: rope_sin_addr,
                    c_kv_i8: lw.kv_c_i8.addr,
                    c_kv_sc: lw.kv_c_sc.addr,
                    k_pe_f16: lw.kv_k_pe.addr,
                    m: m_i32,
                    pos_start: pos_start as i32,
                    n_heads,
                    d_nope,
                    eps,
                    rope_interleave,
                },
                None,
                &[],
            )?;

            // 2d..2f. Attention: un-absorbed XMX DPAS `kv_b_proj` + causal FlashPrefill slabs for
            //         M > 8 (zero extra VRAM via idle `d_q_abs`/`d_o_latent`/`d_part_o` overlay),
            //         or absorbed latent attention (`absorb_q` -> `absorbed_decode` -> `expand_v`)
            //         for M <= 8 decode/verify.
            let supports_unabsorbed =
                (d_nope == 192 && d_v == 256) || (d_nope == 128 && d_v == 128);
            if m > 8 && supports_unabsorbed {
                let kv_total = pos_start + m;
                let h_usize = n_heads as usize;
                let kv_b_row_elems = h_usize * ((d_nope + d_v) as usize);
                let max_slab_by_qabs =
                    (st.prefill_chunk_m * h_usize * MLA_KV_LORA_RANK) / kv_b_row_elems;
                let ml_bytes = (m * h_usize * 4).next_multiple_of(256);
                let part_o_bytes = h_usize * MLA_MAX_SPLITS * MLA_KV_LORA_RANK * 4;
                let avail_c_kv_bytes = part_o_bytes.saturating_sub(2 * ml_bytes);
                let max_slab_by_parto = avail_c_kv_bytes / (MLA_KV_LORA_RANK * 2);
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
                    mla_linear(
                        &st.catalog,
                        list,
                        &lw.kv_b_proj,
                        d_c_kv_f16_addr,
                        d_kv_b_addr,
                        slab_len,
                        None,
                        st.ws.d_proj_tmp.addr,
                    )?;
                    mla.unabsorbed_flash_prefill_slab(
                        list,
                        &MlaUnabsorbedPrefillSlabArgs {
                            q_b: st.ws.d_q_b.addr,
                            kv_b: d_kv_b_addr,
                            k_pe_f16: lw.kv_k_pe.addr,
                            state_o: d_state_o_addr,
                            state_m: d_state_m_addr,
                            state_l: d_state_l_addr,
                            o_h: st.ws.d_o_h.addr,
                            m: m_i32,
                            pos_start: pos_start as i32,
                            kv_slab_start: kv_slab_start as i32,
                            slab_len: slab_len as i32,
                            n_heads,
                            d_nope,
                            d_v,
                            softmax_scale,
                            is_last_slab,
                        },
                        None,
                        &[],
                    )?;
                    kv_slab_start += slab_len;
                }
            } else {
                // 2d. Q absorption: q_abs[M, H, 512] = W_uk_T @ q_nope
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

                // 2e. Latent attention over compressed 672 B/tok KV cache
                if m <= 8 {
                    let num_splits = MlaKernels::choose_num_splits(pos_start + m, m);
                    mla.absorbed_decode(
                        list,
                        &MlaAbsorbedDecodeArgs {
                            q_abs: st.ws.d_q_abs.addr,
                            q_b: st.ws.d_q_b.addr,
                            c_kv_i8: lw.kv_c_i8.addr,
                            c_kv_sc: lw.kv_c_sc.addr,
                            k_pe_f16: lw.kv_k_pe.addr,
                            o_latent: st.ws.d_o_latent.addr,
                            part_o: st.ws.d_part_o.addr,
                            part_m: st.ws.d_part_m.addr,
                            part_l: st.ws.d_part_l.addr,
                            m: m_i32,
                            pos_start: pos_start as i32,
                            n_heads,
                            d_nope,
                            softmax_scale,
                            num_splits,
                        },
                        None,
                        &[],
                    )?;
                } else {
                    mla.flash_prefill(
                        list,
                        &MlaFlashPrefillArgs {
                            q_abs: st.ws.d_q_abs.addr,
                            q_b: st.ws.d_q_b.addr,
                            c_kv_i8: lw.kv_c_i8.addr,
                            c_kv_sc: lw.kv_c_sc.addr,
                            k_pe_f16: lw.kv_k_pe.addr,
                            o_latent: st.ws.d_o_latent.addr,
                            m: m_i32,
                            pos_start: pos_start as i32,
                            n_heads,
                            d_nope,
                            softmax_scale,
                        },
                        None,
                        &[],
                    )?;
                }

                // 2f. V expansion reading W_uv directly from tiled kv_b_proj -> o_h[M, H, d_v]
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
            }

            // 2g. Output projection + residual add -> d_residual
            mla_linear(
                &st.catalog,
                list,
                &lw.o_proj,
                st.ws.d_o_h.addr,
                st.ws.d_residual.addr,
                m,
                Some(st.ws.d_residual.addr),
                st.ws.d_proj_tmp.addr,
            )?;

            // 2h. Post-attention RMSNorm
            misc.rmsnorm(
                list,
                st.ws.d_residual.addr,
                lw.post_norm.addr,
                st.ws.d_norm.addr,
                m_i32,
                hidden as i32,
                eps,
                None,
                &[],
            )?;
        }

        // 2i. Dense prefix MLP or Sparse MoE + shared expert
        if let Some(ref dense) = lw.dense_mlp {
            let list = st.runtime.compute()?;
            run_mla_mlp_accum(
                &st.catalog,
                list,
                dense,
                st.ws.d_norm.addr,
                st.ws.d_mlp_gate.addr,
                st.ws.d_mlp_up.addr,
                st.ws.d_proj_tmp.addr,
                st.ws.d_residual.addr,
                m,
            )?;
        } else {
            let moe_idx = l - first_dense;
            if m == 1 {
                run_mla_moe_m1(st, l, moe_idx)?;
            } else {
                run_mla_moe_prefill_chunk(st, l, moe_idx, m)?;
            }
            if let Some(ref sh) = lw.shared_mlp {
                let list = st.runtime.compute()?;
                run_mla_mlp_accum(
                    &st.catalog,
                    list,
                    sh,
                    st.ws.d_norm.addr,
                    st.ws.d_mlp_gate.addr,
                    st.ws.d_mlp_up.addr,
                    st.ws.d_proj_tmp.addr,
                    st.ws.d_residual.addr,
                    m,
                )?;
            }
        }
    }

    flush_pending_mla_promotions(st)?;

    // Update L1 prefix tracking for contiguous appends.
    if pos_start <= st.cached_tokens.len() {
        st.cached_tokens.truncate(pos_start);
        st.cached_tokens.extend_from_slice(tokens);
    } else {
        st.cached_tokens.clear();
    }

    if !compute_last && !want_logits {
        st.runtime.compute()?.synchronize()?;
        return Ok((0, None));
    }

    // 3. Final RMSNorm on the last token + LM head + argmax/logits.
    let last_row_off = (m - 1) * hidden * 2;
    let last_hidden_addr = st.ws.d_residual.addr + (last_row_off as u64);
    let list = st.runtime.compute()?;
    MiscKernels::new(&st.catalog).rmsnorm(
        list,
        last_hidden_addr,
        st.final_norm.addr,
        st.ws.d_norm.addr,
        1,
        hidden as i32,
        eps,
        None,
        &[],
    )?;
    st.lm_head
        .forward_last_token(&st.catalog, list, st.ws.d_norm.addr, want_logits)
}
