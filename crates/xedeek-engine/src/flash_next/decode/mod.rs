//! Single-token (`M=1`) and batched (`M=B`) heterogeneous decode pipelines for `FlashNextRunner`.

mod batch;
pub(crate) mod moe;
pub(crate) mod sparse_qsa;
mod sparse_qsa_nvme;

pub use batch::forward_batch_decode_slots;

use xedeek_core::AttnGateType;

use crate::flash_next::kernels::{
    dispatch_gdn_qkv_z, dispatch_qsa_qkv_gate_idx, hc_block_inject, hc_input_mix,
};
use crate::flash_next::model_config_types::{
    DevSlice, DynamicHcDeviceWeights, LinearWeight, OP_TAG_GDN_AB_CONV, OP_TAG_GDN_OUT,
    OP_TAG_GDN_QKV_Z, OP_TAG_GDN_RECURRENT, OP_TAG_HC_INJECT, OP_TAG_QSA_ALL,
};
use crate::flash_next::model_types::{LayerDeviceWeights, LoadedModel};
use crate::flash_next::runtime_ops::{
    ensure_kv_backing_for_range_slot, run_dynamic_hc_input, stage_token_embeddings,
};
use crate::flash_next::runtime_ple_lm::{
    begin_ple_prefetch_slot, launch_ple_gpu_slot, run_last_token_lm_head, run_ple_step_slot,
    stage_ple_host_slot,
};
use crate::flash_next::sparse_qsa::{
    run_host_sparse_qsa_row_slot, run_in_vram_sparse_qsa_row_slot, sparse_budget_for,
};
use crate::lm_head::WeightQuant;
use crate::EngineError;

use self::moe::run_moe_m1;

/// Per-slot input descriptor for one batched `M = B` (`k = 0`) decode step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct DecodeSlotInput {
    /// Physical state slot index (`0..model.max_batch_size`).
    pub slot_id: usize,
    /// Input token ID for this decode step.
    pub tok_id: i32,
    /// Logical sequence position of `tok_id` in this slot.
    pub pos: usize,
}

/// Executes a single-token (`M=1`) forward pass on slot `0` at logical sequence position `pos`.
pub fn forward_single_token(
    model: &mut LoadedModel,
    tok_id: i32,
    pos: usize,
    compute_logits: bool,
    want_logits: bool,
    allow_eplb: bool,
    is_prefill: bool,
) -> Result<(i32, Option<Vec<f32>>), EngineError> {
    forward_single_token_slot(
        model,
        0,
        tok_id,
        pos,
        compute_logits,
        want_logits,
        allow_eplb,
        is_prefill,
    )
}

/// Executes a single-token (`M=1`) forward pass on `slot` at logical sequence position `pos`.
pub fn forward_single_token_slot(
    model: &mut LoadedModel,
    slot: usize,
    tok_id: i32,
    pos: usize,
    compute_logits: bool,
    want_logits: bool,
    allow_eplb: bool,
    is_prefill: bool,
) -> Result<(i32, Option<Vec<f32>>), EngineError> {
    if slot >= model.max_batch_size.max(1) {
        return Err(EngineError::Runtime(format!(
            "forward_single_token_slot slot={slot} >= max_batch_size={}",
            model.max_batch_size
        )));
    }
    let vocab_max = model.config.vocab_size.saturating_sub(1) as i32;
    let clamped_tok = tok_id.clamp(0, vocab_max);
    ensure_kv_backing_for_range_slot(model, slot, pos, 1)?;
    model.ensure_mrope_pos(pos + 1)?;
    model.step_tracker.record_gpu_pass(&model.step_bytes, pos);
    stage_token_embeddings(model, &[clamped_tok], pos)?;
    run_layers_m1_slot(model, slot, clamped_tok, pos, allow_eplb, is_prefill)?;

    let prev1 = if pos >= 1 {
        model.tok_hist_slot(slot)[1]
    } else {
        0
    };
    model.set_tok_hist_slot(slot, [prev1, clamped_tok]);
    if !compute_logits {
        model.runtime.compute()?.synchronize()?;
        return Ok((0, None));
    }
    let last_hc = model.ws.x_hc;
    let t_lm = std::time::Instant::now();
    let out = run_last_token_lm_head(model, last_hc, want_logits);
    if !is_prefill {
        model.step_tracker.record_lm_head(t_lm.elapsed());
    }
    out
}

/// Runs 4-stream Dynamic-HC or static `hc_input_mix` (+ optional `rmsnorm`) for `m` tokens.
#[expect(
    clippy::too_many_arguments,
    reason = "shared HC/DHC input mix + RMSNorm dispatch across M=1, M=B, and verify"
)]
pub(crate) fn run_hc_input_norm(
    model: &mut LoadedModel,
    dhc: &DynamicHcDeviceWeights,
    hc_pre: DevSlice,
    hc_res: Option<DevSlice>,
    norm_w: DevSlice,
    m: usize,
    write_post: bool,
    run_rmsnorm: bool,
) -> Result<(), EngineError> {
    let (hidden, eps) = (model.config.hidden_size as i32, model.config.rms_norm_eps);
    if dhc.active {
        return run_dynamic_hc_input(
            model,
            dhc,
            model.ws.x_hc,
            model.ws.norm,
            write_post.then_some(model.ws.hc_post.addr),
            m as i32,
        );
    }
    let list = model.runtime.compute()?;
    for ti in 0..m {
        let xhc_t = model
            .ws
            .x_hc
            .offset_bytes(ti * 4 * (hidden as usize) * 2)
            .addr;
        let xin_t = model.ws.x_in.offset_bytes(ti * (hidden as usize) * 2).addr;
        hc_input_mix(
            &model.catalog,
            list,
            xhc_t,
            hc_pre.addr,
            xin_t,
            hidden,
            1,
            hc_res.map(|r| r.addr),
            hc_res.map(|_| xhc_t),
        )?;
    }
    if run_rmsnorm {
        xedeek_l0::MiscKernels::new(&model.catalog).rmsnorm(
            list,
            model.ws.x_in.addr,
            norm_w.addr,
            model.ws.norm.addr,
            m as i32,
            hidden,
            eps,
            None,
            &[],
        )?;
    }
    Ok(())
}

/// Injects one `[m, hidden]` block output back into `ws.x_hc` using DHC or static `h_post`.
pub(crate) fn inject_hc_block(
    model: &mut LoadedModel,
    dhc_active: bool,
    block_out: DevSlice,
    hc_post_static: DevSlice,
    m: usize,
) -> Result<(), EngineError> {
    let hidden = model.config.hidden_size as i32;
    let list = model.runtime.compute()?;
    list.set_profile_tag(OP_TAG_HC_INJECT);
    if dhc_active {
        hc_block_inject(
            &model.catalog,
            list,
            model.ws.x_hc.addr,
            block_out.addr,
            model.ws.hc_post.addr,
            model.ws.x_hc.addr,
            hidden,
            m as i32,
            None,
        )?;
        return Ok(());
    }
    for ti in 0..m {
        let xhc_t = model
            .ws
            .x_hc
            .offset_bytes(ti * 4 * (hidden as usize) * 2)
            .addr;
        let bo_t = block_out.offset_bytes(ti * (hidden as usize) * 2).addr;
        hc_block_inject(
            &model.catalog,
            list,
            xhc_t,
            bo_t,
            hc_post_static.addr,
            xhc_t,
            hidden,
            1,
            None,
        )?;
    }
    Ok(())
}

/// Launches either fused `w4a16_linear_hc_inject` directly into `ws.x_hc` or standard `linear_f16` into `ws.attn_proj`.
pub(crate) fn launch_linear_or_hc_inject(
    model: &mut LoadedModel,
    x_addr: u64,
    weight: &LinearWeight,
    m: i32,
    fuse_hc_inject: bool,
    post_addr: u64,
    post_stride: i32,
) -> Result<(), EngineError> {
    let list = model.runtime.compute()?;
    if fuse_hc_inject {
        xedeek_l0::W4a16Kernels::new(&model.catalog).w4a16_linear_hc_inject(
            list,
            x_addr,
            weight.w.addr,
            weight.s.addr,
            model.ws.x_hc.addr,
            post_addr,
            post_stride,
            m,
            weight.out_features,
            weight.in_features,
            None,
            &[],
        )?;
    } else {
        weight.linear_f16(&model.catalog, list, x_addr, model.ws.attn_proj.addr, m)?;
    }
    Ok(())
}

/// Dispatches dense QSA `qknorm_prope_kvwrite[_with_idx]` into `kv_layers[dl.qsa_idx]`.
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors dense QSA QKNorm + RoPE + paged KV write kernel operands"
)]
pub(crate) fn run_dense_qsa_kvwrite(
    model: &mut LoadedModel,
    dl: &LayerDeviceWeights,
    qkv_addr: u64,
    q_rot_addr: u64,
    idx_qk_addr: u64,
    k_idx_cache: DevSlice,
    page_tbl: u64,
    m: i32,
    pos_start: i32,
    has_idx: bool,
    sparse_budget: usize,
) -> Result<(), EngineError> {
    let (n_heads, n_kv, eps) = (
        model.config.num_attention_heads as i32,
        model.config.num_key_value_heads as i32,
        model.config.rms_norm_eps,
    );
    let kv = &model.kv_layers[dl.qsa_idx as usize];
    let (kp, ks, vp, vs) = (
        kv.k_pages.device_addr(),
        kv.k_scales.device_addr(),
        kv.v_pages.device_addr(),
        kv.v_scales.device_addr(),
    );
    let (rope_cos, rope_sin) = model.rope_addrs();
    let need_idx_cache = has_idx
        && k_idx_cache.addr != 0
        && model.max_ctx > sparse_budget
        && model.config.qsa_compress > 0;
    let list = model.runtime.compute()?;
    if need_idx_cache {
        xedeek_l0::AttnKernels::new(&model.catalog).qknorm_prope_kvwrite_with_idx(
            list,
            qkv_addr,
            dl.q_norm.opt_addr(),
            dl.k_norm.opt_addr(),
            rope_cos,
            rope_sin,
            q_rot_addr,
            kp,
            ks,
            vp,
            vs,
            page_tbl,
            idx_qk_addr,
            dl.idx_q_norm.opt_addr(),
            dl.idx_k_norm.opt_addr(),
            None,
            k_idx_cache.opt_addr(),
            model.config.qsa_compress as i32,
            m,
            pos_start,
            None,
            n_heads,
            n_kv,
            eps,
            None,
            &[],
        )?;
    } else {
        xedeek_l0::AttnKernels::new(&model.catalog).qknorm_prope_kvwrite(
            list,
            qkv_addr,
            dl.q_norm.opt_addr(),
            dl.k_norm.opt_addr(),
            rope_cos,
            rope_sin,
            q_rot_addr,
            kp,
            ks,
            vp,
            vs,
            page_tbl,
            m,
            pos_start,
            None,
            n_heads,
            n_kv,
            eps,
            None,
            &[],
        )?;
    }
    Ok(())
}

/// Runs single-row (`m = 1`) QSA attention for `slot` (host-sparse, in-VRAM sparse, or dense split-GQA).
#[expect(
    clippy::too_many_arguments,
    reason = "mirrors per-slot single-row QSA decode addresses across M=1 and M=B"
)]
pub(super) fn run_qsa_row_slot(
    model: &mut LoadedModel,
    layer: usize,
    slot: usize,
    dl: &LayerDeviceWeights,
    qkv_addr: u64,
    q_rot_addr: u64,
    gate_addr: Option<u64>,
    attn_out_addr: u64,
    idx_qk_addr: u64,
    pos: usize,
    has_idx: bool,
    sparse_budget: usize,
    gate_type: AttnGateType,
) -> Result<(), EngineError> {
    let k_idx_cache = model.layer_qsa_k_idx_slot(layer, slot);
    let host_migrated = model.host_sparse_kv_slot(slot).is_some_and(|h| h.migrated);
    if host_migrated {
        run_host_sparse_qsa_row_slot(
            model,
            slot,
            dl,
            qkv_addr,
            q_rot_addr,
            gate_addr,
            attn_out_addr,
            idx_qk_addr,
            k_idx_cache,
            pos,
            gate_type,
        )
    } else if has_idx && k_idx_cache.addr != 0 && pos >= sparse_budget {
        run_in_vram_sparse_qsa_row_slot(
            model,
            slot,
            dl,
            qkv_addr,
            q_rot_addr,
            gate_addr,
            attn_out_addr,
            idx_qk_addr,
            k_idx_cache,
            pos,
            gate_type,
        )
    } else {
        let page_tbl = model.kv_page_table_addr(slot);
        run_dense_qsa_kvwrite(
            model,
            dl,
            qkv_addr,
            q_rot_addr,
            idx_qk_addr,
            k_idx_cache,
            page_tbl,
            1,
            pos as i32,
            has_idx,
            sparse_budget,
        )?;
        let kv = &model.kv_layers[dl.qsa_idx as usize];
        let (kp, ks, vp, vs) = (
            kv.k_pages.device_addr(),
            kv.k_scales.device_addr(),
            kv.v_pages.device_addr(),
            kv.v_scales.device_addr(),
        );
        let (n_heads, n_kv) = (
            model.config.num_attention_heads as i32,
            model.config.num_key_value_heads as i32,
        );
        let list = model.runtime.compute()?;
        xedeek_l0::AttnKernels::new(&model.catalog).gqa_decode_256_split(
            list,
            q_rot_addr,
            gate_addr,
            kp,
            ks,
            vp,
            vs,
            page_tbl,
            model.ws.gqa_split_scratch.addr,
            attn_out_addr,
            1,
            pos as i32,
            None,
            n_heads,
            n_kv,
            gate_type,
            None,
            None,
            &[],
        )?;
        Ok(())
    }
}

pub(super) fn run_layers_m1_slot(
    model: &mut LoadedModel,
    slot: usize,
    clamped_tok: i32,
    pos: usize,
    allow_eplb: bool,
    is_prefill: bool,
) -> Result<(), EngineError> {
    let layers = std::sync::Arc::clone(&model.layers);
    let n_layers = layers.len();
    let hidden = model.config.hidden_size as i32;
    let eps = model.config.rms_norm_eps;
    let q_dim = model.config.q_dim() as i32;
    let qkv_dim = model.config.qkv_dim() as i32;
    let gdn_qkv_dim = model.config.gdn_qkv_dim() as i32;
    let gdn_v_dim = model.config.gdn_v_dim() as i32;
    let gdn_kh = model.config.gdn_num_k_heads as i32;
    let gdn_vh = model.config.gdn_num_v_heads as i32;
    let gdn_q_scale = 1.0f32 / (model.config.gdn_head_dim as f32).sqrt();
    let gate_type = model.config.attn_gate_type;
    let gdn_gate_type = model.config.effective_gdn_gate_type();
    let idx_qk_dim =
        ((model.config.qsa_indexer_heads + 1) * model.config.qsa_indexer_head_dim) as i32;
    let ple_layer = model.config.ple_layer as usize;
    let ple_overlap = ple_layer >= 1
        && ple_layer < n_layers
        && model.ple.is_real()
        && layers[ple_layer].attn_dhc.active;
    let mut promo_ev_pending = false;
    if ple_overlap {
        begin_ple_prefetch_slot(model, slot, &[clamped_tok], pos)?;
    }

    for l in 0..n_layers {
        let dl = &layers[l];
        let is_ple = l == ple_layer;
        if model.ple.is_real() && dl.attn_dhc.active && is_ple {
            if ple_overlap {
                launch_ple_gpu_slot(model, slot, 1, pos)?;
            } else {
                run_ple_step_slot(model, slot, &[clamped_tok], pos)?;
            }
        }

        run_hc_input_norm(
            model,
            &dl.attn_dhc,
            dl.attn_hc_pre,
            Some(dl.attn_hc_res),
            dl.attn_norm,
            1,
            true,
            true,
        )?;

        let sparse_budget = sparse_budget_for(model);
        let a_post = if dl.attn_dhc.active {
            model.ws.hc_post.addr
        } else {
            dl.attn_hc_post.addr
        };
        let out_is_w4 = if dl.is_gdn {
            dl.gdn_out.quant == WeightQuant::W4A16G128
        } else {
            dl.o_proj.quant == WeightQuant::W4A16G128
        };
        let fuse_attn_hc = model.config.hc_count == 4 && out_is_w4;
        if dl.is_gdn {
            let conv_state = model.layer_gdn_conv_slot(l, slot).addr;
            let rec_state = model.layer_gdn_rec_addr(l, slot);
            let list = model.runtime.compute()?;
            let has_z = dl.gdn_z_w.addr != 0 && gdn_gate_type != AttnGateType::None;
            list.set_profile_tag(OP_TAG_GDN_QKV_Z);
            dispatch_gdn_qkv_z(
                &model.catalog,
                list,
                dl,
                model.ws.norm.addr,
                model.ws.gdn_qkv.addr,
                gdn_qkv_dim,
                model.ws.gdn_z.addr,
                gdn_v_dim,
                has_z,
                1,
                hidden,
            )?;
            list.set_profile_tag(OP_TAG_GDN_AB_CONV);
            xedeek_l0::GdnKernels::new(&model.catalog).gdn_ab_conv1d_silu_fused(
                list,
                model.ws.norm.addr,
                dl.gdn_a_w.addr,
                dl.gdn_b_w.addr,
                model.ws.gdn_a.addr,
                model.ws.gdn_b.addr,
                gdn_vh,
                hidden,
                model.ws.gdn_qkv.addr,
                dl.gdn_conv_w.addr,
                None,
                conv_state,
                model.ws.gdn_qkv_conv.addr,
                1,
                gdn_qkv_dim,
                pos as i32,
                None,
                None,
                &[],
            )?;
            list.set_profile_tag(OP_TAG_GDN_RECURRENT);
            xedeek_l0::GdnKernels::new(&model.catalog).gdn_recurrent_step(
                list,
                model.ws.gdn_qkv_conv.addr,
                has_z.then_some(model.ws.gdn_z.addr),
                model.ws.gdn_a.addr,
                model.ws.gdn_b.addr,
                dl.gdn_a_log.addr,
                dl.gdn_dt_bias.addr,
                dl.gdn_norm_w.addr,
                rec_state,
                model.ws.gdn_out.addr,
                1,
                gdn_kh,
                gdn_vh,
                eps,
                gdn_q_scale,
                gdn_gate_type,
                None,
                &[],
            )?;
            list.set_profile_tag(OP_TAG_GDN_OUT);
            launch_linear_or_hc_inject(
                model,
                model.ws.gdn_out.addr,
                &dl.gdn_out,
                1,
                fuse_attn_hc,
                a_post,
                0,
            )?;
        } else {
            let has_gate = dl.gate_w.addr != 0 && gate_type != AttnGateType::None;
            let has_idx = dl.idx_qk_w.addr != 0;
            let list = model.runtime.compute()?;
            list.set_profile_tag(OP_TAG_QSA_ALL);
            dispatch_qsa_qkv_gate_idx(
                &model.catalog,
                list,
                dl,
                model.ws.norm.addr,
                model.ws.qkv.addr,
                model.ws.attn_gate.addr,
                model.ws.qsa_idx_qk_f16.addr,
                has_gate,
                has_idx,
                1,
                q_dim,
                (qkv_dim - q_dim) / 2,
                idx_qk_dim,
                hidden,
            )?;
            run_qsa_row_slot(
                model,
                l,
                slot,
                dl,
                model.ws.qkv.addr,
                model.ws.q_rot.addr,
                has_gate.then_some(model.ws.attn_gate.addr),
                model.ws.attn_out.addr,
                model.ws.qsa_idx_qk_f16.addr,
                pos,
                has_idx,
                sparse_budget,
                gate_type,
            )?;
            launch_linear_or_hc_inject(
                model,
                model.ws.attn_out.addr,
                &dl.o_proj,
                1,
                fuse_attn_hc,
                a_post,
                0,
            )?;
        }

        if !fuse_attn_hc {
            inject_hc_block(
                model,
                dl.attn_dhc.active,
                model.ws.attn_proj,
                dl.attn_hc_post,
                1,
            )?;
        }

        run_hc_input_norm(
            model,
            &dl.mlp_dhc,
            dl.mlp_hc_pre,
            Some(dl.mlp_hc_res),
            dl.mlp_norm,
            1,
            true,
            true,
        )?;
        run_moe_m1(model, l, allow_eplb, is_prefill, &mut promo_ev_pending)?;
        if l == 0 && ple_overlap {
            stage_ple_host_slot(model, slot, &[clamped_tok], pos)?;
        }
    }
    Ok(())
}
