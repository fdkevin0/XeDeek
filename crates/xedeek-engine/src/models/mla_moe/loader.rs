//! 2-pass direct HuggingFace Safetensors loader for [`MlaMoeTarget`] (`GLM-4.7-Flash`, `DeepSeek-V3`).

use std::path::Path;
use std::time::Instant;

use bytemuck::cast_slice;
use xedeek_core::quant::q8::Q8G128Spec;
use xedeek_core::quant::w3a16::W3A16G64Spec;
use xedeek_core::quant::w4a16::W4A16G128Spec;
use xedeek_core::{build_rope_cos_sin_f16, ModelFamily, TensorDType};
use xedeek_cpu_moe::CpuMoeEngine;
use xedeek_hf::{
    f32_slice_to_f16_bits, inspect_hf_dir, load_linear, load_mla_kv_b_proj, load_moe_experts_layer,
    load_norm_f32, load_tensor_f16_bytes, probe_linear_dtype, SafetensorsLoader,
};
use xedeek_l0::{
    DeviceArena, DeviceBuffer, EventPool, KernelCatalog, KernelUnit, L0Context, L0Runtime,
    PinnedHostBuffer,
};

use crate::causal_target::{upload_bytes_arena, with_upload_ring, DevSlice, ExpertQuant};
use crate::flash_next::moe_packs::SIZEOF_PREFILL_MOE_META;
use crate::flash_next::prep::budget::{
    compute_auto_vram_cap_bytes, PREFILL_CHUNK_M, VRAM_ARENA_ALIGN,
};
use crate::lm_head::{upload_packed_linear_arena, LinearWeight, LmHeadDevice};
use crate::policy::{ExpertResidencyConfig, ExpertResidencyTracker};
use crate::EngineError;

use super::state::{
    MlaHostExpertStore, MlaHostLayerExperts, MlaL2Cache, MlaLayerWeights, MlaLoadOptions,
    MlaMlpWeights, MlaMoeState, MlaWorkspace, MLA_KV_BYTES_PER_TOK_LAYER, MLA_KV_GROUPS,
    MLA_KV_LORA_RANK, MLA_L2_STAGE_CAP_BYTES, MLA_MAX_SPLITS, MLA_ROPE_DIM,
};

fn linear_sizes(dtype: TensorDType, rows: usize, cols: usize) -> (usize, usize) {
    match dtype {
        TensorDType::Q8_0 => (
            Q8G128Spec::qweight_u32_count(rows, cols) * 4,
            Q8G128Spec::scale_f16_count(rows, cols) * 2,
        ),
        _ => (
            W4A16G128Spec::qweight_u32_count(rows, cols) * 4,
            W4A16G128Spec::scale_f16_count(rows, cols) * 2,
        ),
    }
}

fn expert_sizes(quant: ExpertQuant, rows: usize, cols: usize) -> (usize, usize) {
    match quant {
        ExpertQuant::W3A16G64 => (
            W3A16G64Spec::qweights_u32_count(rows, cols) * 4,
            W3A16G64Spec::scales_f16_count(rows, cols) * 2,
        ),
        _ => (
            W4A16G128Spec::qweight_u32_count(rows, cols) * 4,
            W4A16G128Spec::scale_f16_count(rows, cols) * 2,
        ),
    }
}

fn align_up(v: usize) -> usize {
    (v + VRAM_ARENA_ALIGN - 1) & !(VRAM_ARENA_ALIGN - 1)
}

struct ReservedLinear {
    w: xedeek_l0::ArenaAlloc,
    s: xedeek_l0::ArenaAlloc,
}

fn reserve_linear(
    arena: &mut DeviceArena,
    dtype: TensorDType,
    rows: usize,
    cols: usize,
) -> Result<ReservedLinear, EngineError> {
    let (wb, sb) = linear_sizes(dtype, rows, cols);
    Ok(ReservedLinear {
        w: arena.reserve(wb)?,
        s: arena.reserve(sb)?,
    })
}

#[allow(
    clippy::too_many_arguments,
    reason = "internal 2-pass loader helper forwarding arena, list, ring, and reservation"
)]
fn upload_linear_from_hf(
    loader: &SafetensorsLoader,
    prefix: &str,
    fallback_dtype: TensorDType,
    fp8_block: (usize, usize),
    arena: &mut DeviceArena,
    list: &mut xedeek_l0::ImmediateList,
    ring: &mut crate::causal_target::UploadStagingRing,
    res: &ReservedLinear,
) -> Result<LinearWeight, EngineError> {
    let packed = load_linear(loader, prefix, fallback_dtype, fp8_block)?;
    let w_dst = DevSlice::from_alloc(arena, res.w)?;
    let s_dst = DevSlice::from_alloc(arena, res.s)?;
    upload_packed_linear_arena(arena, list, ring, &packed, w_dst, s_dst)
}

/// Loads a Unified MLA (`glm4_moe_lite` or `deepseek_v3`) HuggingFace Safetensors directory.
///
/// Fits `100%` of experts in VRAM when budget allows, and seamlessly transitions to hybrid
/// GPU-hot + Zen 4 CPU cold MoE (`xedeek-cpu-moe`) with BCS TinyLFU promotion at long context.
pub(crate) fn load_state(hf_dir: &Path, opts: &MlaLoadOptions) -> Result<MlaMoeState, EngineError> {
    let t_start = Instant::now();
    let manifest = inspect_hf_dir(hf_dir)?;
    let mut cfg = manifest.config;
    cfg.validate()?;
    if cfg.family != ModelFamily::MlaMoe {
        return Err(EngineError::Runtime(format!(
            "MlaMoeTarget requires ModelFamily::MlaMoe (got {:?})",
            cfg.family
        )));
    }
    cfg.normalize_active_vocab();

    let max_ctx = opts.max_ctx.clamp(16, cfg.max_position_embeddings as usize);
    let prefill_chunk_m = opts.prefill_chunk_m.clamp(1, PREFILL_CHUNK_M);
    let num_layers = cfg.num_hidden_layers as usize;
    let first_dense = cfg.first_k_dense_replace as usize;
    let moe_layers = num_layers.saturating_sub(first_dense);
    let hidden = cfg.hidden_size as usize;
    let dense_inter = cfg.intermediate_size as usize;
    let moe_inter = cfg.moe_intermediate_size as usize;
    let shared_inter = cfg.shared_inter as usize;
    let n_heads = cfg.num_attention_heads as usize;
    let q_lora = cfg.q_lora_rank as usize;
    let kv_lora = cfg.kv_lora_rank as usize;
    let d_nope = cfg.qk_nope_head_dim as usize;
    let d_qk = d_nope + MLA_ROPE_DIM;
    let d_v = cfg.v_head_dim as usize;
    let vocab = cfg.vocab_size as usize;
    let num_experts = cfg.num_experts as usize;
    let top_k = cfg.num_experts_per_tok as usize;
    let fp8_block = manifest.fp8_block_size;
    let layer_prefix = manifest.layer_prefix.as_str();
    let model_prefix = layer_prefix.strip_suffix("layers.").unwrap_or("model.");

    let gu_quant = ExpertQuant::from_tensor_dtype(manifest.gu_dtype)?;
    let dn_quant = ExpertQuant::from_tensor_dtype(manifest.dn_dtype)?;
    let (gu_qw_bytes, gu_sc_bytes) = expert_sizes(gu_quant, 2 * moe_inter, hidden);
    let (dn_qw_bytes, dn_sc_bytes) = expert_sizes(dn_quant, hidden, moe_inter);

    let ctx = L0Context::new()?;
    let mut runtime = L0Runtime::new(ctx.clone());
    let catalog = KernelCatalog::load_units_from_dir(
        &ctx,
        &opts.kernels_dir,
        &[
            KernelUnit::W4a16Gemv,
            KernelUnit::MoeW4a16,
            KernelUnit::MoeW3a16,
            KernelUnit::NormsRope,
            KernelUnit::EmbedSample,
            KernelUnit::Mla,
        ],
    )?;
    let loader = SafetensorsLoader::open(hf_dir)?;

    // Pass 1: Probe exact per-layer projection dtypes (0 weight bytes read) & size VRAM budget.
    let mut layer_dtypes = Vec::with_capacity(num_layers);
    let mut backbone_bytes: usize = 0;
    for l in 0..num_layers {
        let qa_dt = probe_linear_dtype(
            &loader,
            &format!("{layer_prefix}{l}.self_attn.q_a_proj"),
            TensorDType::Q8_0,
        );
        let qb_dt = probe_linear_dtype(
            &loader,
            &format!("{layer_prefix}{l}.self_attn.q_b_proj"),
            TensorDType::Q8_0,
        );
        let kva_dt = probe_linear_dtype(
            &loader,
            &format!("{layer_prefix}{l}.self_attn.kv_a_proj_with_mqa"),
            TensorDType::Q8_0,
        );
        let kvb_dt = probe_linear_dtype(
            &loader,
            &format!("{layer_prefix}{l}.self_attn.kv_b_proj"),
            TensorDType::Q8_0,
        );
        let o_dt = probe_linear_dtype(
            &loader,
            &format!("{layer_prefix}{l}.self_attn.o_proj"),
            TensorDType::Q8_0,
        );

        let add_lin = |acc: &mut usize, dt: TensorDType, r: usize, c: usize| {
            let (w, s) = linear_sizes(dt, r, c);
            *acc += align_up(w) + align_up(s);
        };
        add_lin(&mut backbone_bytes, qa_dt, q_lora, hidden);
        add_lin(&mut backbone_bytes, qb_dt, n_heads * d_qk, q_lora);
        add_lin(&mut backbone_bytes, kva_dt, kv_lora + MLA_ROPE_DIM, hidden);
        add_lin(
            &mut backbone_bytes,
            kvb_dt,
            n_heads * (d_nope + d_v),
            kv_lora,
        );
        add_lin(&mut backbone_bytes, o_dt, hidden, n_heads * d_v);
        // W_uk_T (Q8_0_G64) + 3 FP32 norms (in, q_a, post) + 1 FP16 norm (kv_a)
        backbone_bytes += align_up(n_heads * kv_lora * d_nope)
            + align_up(n_heads * kv_lora * (d_nope / 64) * 2)
            + align_up(hidden * 4) * 2
            + align_up(q_lora * 4)
            + align_up(kv_lora * 2);

        let (d_g_dt, d_u_dt, d_d_dt, has_shared, sh_g_dt, sh_u_dt, sh_d_dt, has_ebias) =
            if l < first_dense {
                let g = probe_linear_dtype(
                    &loader,
                    &format!("{layer_prefix}{l}.mlp.gate_proj"),
                    TensorDType::Q8_0,
                );
                let u = probe_linear_dtype(
                    &loader,
                    &format!("{layer_prefix}{l}.mlp.up_proj"),
                    TensorDType::Q8_0,
                );
                let d = probe_linear_dtype(
                    &loader,
                    &format!("{layer_prefix}{l}.mlp.down_proj"),
                    TensorDType::Q8_0,
                );
                add_lin(&mut backbone_bytes, g, dense_inter, hidden);
                add_lin(&mut backbone_bytes, u, dense_inter, hidden);
                add_lin(&mut backbone_bytes, d, hidden, dense_inter);
                (
                    g,
                    u,
                    d,
                    false,
                    TensorDType::Q8_0,
                    TensorDType::Q8_0,
                    TensorDType::Q8_0,
                    false,
                )
            } else {
                let sh_pfx = format!("{layer_prefix}{l}.mlp.shared_experts");
                let has_sh = cfg.num_shared_experts > 0
                    && shared_inter > 0
                    && (loader.has(&format!("{sh_pfx}.gate_proj.weight"))
                        || loader.has(&format!("{sh_pfx}.gate_proj.qweight"))
                        || loader.has(&format!("{sh_pfx}.gate_proj.weight_packed")));
                let sg = if has_sh {
                    probe_linear_dtype(&loader, &format!("{sh_pfx}.gate_proj"), TensorDType::Q8_0)
                } else {
                    TensorDType::Q8_0
                };
                let su = if has_sh {
                    probe_linear_dtype(&loader, &format!("{sh_pfx}.up_proj"), TensorDType::Q8_0)
                } else {
                    TensorDType::Q8_0
                };
                let sd = if has_sh {
                    probe_linear_dtype(&loader, &format!("{sh_pfx}.down_proj"), TensorDType::Q8_0)
                } else {
                    TensorDType::Q8_0
                };
                if has_sh {
                    add_lin(&mut backbone_bytes, sg, shared_inter, hidden);
                    add_lin(&mut backbone_bytes, su, shared_inter, hidden);
                    add_lin(&mut backbone_bytes, sd, hidden, shared_inter);
                }
                let has_eb = loader.has(&format!(
                    "{layer_prefix}{l}.mlp.gate.e_score_correction_bias"
                ));
                backbone_bytes += align_up(num_experts * hidden * 2);
                if has_eb {
                    backbone_bytes += align_up(num_experts * 4);
                }
                (
                    TensorDType::Q8_0,
                    TensorDType::Q8_0,
                    TensorDType::Q8_0,
                    has_sh,
                    sg,
                    su,
                    sd,
                    has_eb,
                )
            };

        layer_dtypes.push((
            qa_dt, qb_dt, kva_dt, kvb_dt, o_dt, d_g_dt, d_u_dt, d_d_dt, has_shared, sh_g_dt,
            sh_u_dt, sh_d_dt, has_ebias,
        ));
    }

    let lm_head_dtype = manifest.lm_head_dtype;
    let (lm_w_b, lm_s_b) = linear_sizes(lm_head_dtype, vocab, hidden);
    backbone_bytes += align_up(hidden * 4) + align_up(lm_w_b) + align_up(lm_s_b);

    let kv_total_bytes = num_layers * max_ctx * MLA_KV_BYTES_PER_TOK_LAYER;
    let max_mlp_inter = dense_inter.max(shared_inter).max(moe_inter);
    let ws_est_bytes = prefill_chunk_m
        * (hidden * 8
            + q_lora * 4
            + n_heads * d_qk * 2
            + (kv_lora + MLA_ROPE_DIM) * 2
            + n_heads * kv_lora * 4
            + n_heads * d_v * 2
            + max_mlp_inter * 4
            + top_k * moe_inter * 2
            + top_k * hidden * 2)
        + n_heads * MLA_MAX_SPLITS * kv_lora * 4
        + SIZEOF_PREFILL_MOE_META
        + 64 * 1024 * 1024;

    let global_mem = usize::try_from(ctx.device_info().total_vram_bytes).unwrap_or(usize::MAX);
    let vram_cap_bytes = compute_auto_vram_cap_bytes(
        global_mem,
        global_mem,
        opts.vram_headroom_bytes,
        opts.vram_cap_bytes
            .map_or(0, |b| usize::try_from(b).unwrap_or(usize::MAX)),
        0,
    ) as u64;
    let fixed_bytes = (backbone_bytes + kv_total_bytes + ws_est_bytes) as u64;
    let per_slot_bytes = (moe_layers
        * (align_up(gu_qw_bytes)
            + align_up(gu_sc_bytes)
            + align_up(dn_qw_bytes)
            + align_up(dn_sc_bytes))) as u64;
    let auto_hot_cap = if moe_layers == 0 || per_slot_bytes == 0 {
        num_experts
    } else {
        ((vram_cap_bytes.saturating_sub(fixed_bytes)) / per_slot_bytes) as usize
    }
    .min(num_experts);
    let hot_cap = opts
        .hot_experts_per_layer
        .map_or(auto_hot_cap, |req| req.min(num_experts));

    // 1. Embeddings remain in Host RAM (0 B VRAM), and LM head uploads via `LmHeadDevice`.
    let embed_key = format!("{model_prefix}embed_tokens.weight");
    let (_, embed_tokens_f16) = load_tensor_f16_bytes(&loader, &embed_key)?;

    let lm_prefix = if loader.has("lm_head.weight")
        || loader.has("lm_head.qweight")
        || loader.has("lm_head.weight_packed")
    {
        "lm_head"
    } else {
        embed_key
            .strip_suffix(".weight")
            .unwrap_or("model.embed_tokens")
    };
    let lm_packed = load_linear(&loader, lm_prefix, lm_head_dtype, fp8_block)?;
    let lm_head = {
        let list = runtime.compute()?;
        LmHeadDevice::load_from_packed(&ctx, list, &lm_packed, 1)?
    };
    drop(lm_packed);

    // 2. Reserve weight arena + KV arena.
    let mut weight_arena = DeviceArena::new();
    let mut kv_arena = DeviceArena::new();

    struct LayerAllocs {
        in_norm: xedeek_l0::ArenaAlloc,
        q_a: ReservedLinear,
        q_a_norm: xedeek_l0::ArenaAlloc,
        q_b: ReservedLinear,
        kv_a: ReservedLinear,
        kv_a_norm: xedeek_l0::ArenaAlloc,
        kv_b: ReservedLinear,
        w_uk_t_q8: xedeek_l0::ArenaAlloc,
        w_uk_t_sc: xedeek_l0::ArenaAlloc,
        o_proj: ReservedLinear,
        post_norm: xedeek_l0::ArenaAlloc,
        kv_c_i8: xedeek_l0::ArenaAlloc,
        kv_c_sc: xedeek_l0::ArenaAlloc,
        kv_k_pe: xedeek_l0::ArenaAlloc,
        dense: Option<(ReservedLinear, ReservedLinear, ReservedLinear)>,
        shared: Option<(ReservedLinear, ReservedLinear, ReservedLinear)>,
        router_w: Option<xedeek_l0::ArenaAlloc>,
        router_e_bias: Option<xedeek_l0::ArenaAlloc>,
        hot_gu_qw: Option<xedeek_l0::ArenaAlloc>,
        hot_gu_sc: Option<xedeek_l0::ArenaAlloc>,
        hot_dn_qw: Option<xedeek_l0::ArenaAlloc>,
        hot_dn_sc: Option<xedeek_l0::ArenaAlloc>,
    }

    let mut layer_allocs = Vec::with_capacity(num_layers);
    for (l, dt) in layer_dtypes.iter().enumerate() {
        let in_norm = weight_arena.reserve(hidden * 4)?;
        let (qa_wb, qa_sb) = linear_sizes(dt.0, q_lora, hidden);
        let (kva_wb, kva_sb) = linear_sizes(dt.2, kv_lora + MLA_ROPE_DIM, hidden);
        let can_fuse_qkv_a = dt.0 != TensorDType::Q8_0
            && dt.2 != TensorDType::Q8_0
            && (qa_wb % VRAM_ARENA_ALIGN) == 0
            && (qa_sb % VRAM_ARENA_ALIGN) == 0;
        let (q_a, kv_a) = if can_fuse_qkv_a {
            let qa_w = weight_arena.reserve(qa_wb)?;
            let kva_w = weight_arena.reserve(kva_wb)?;
            let qa_s = weight_arena.reserve(qa_sb)?;
            let kva_s = weight_arena.reserve(kva_sb)?;
            (
                ReservedLinear { w: qa_w, s: qa_s },
                ReservedLinear { w: kva_w, s: kva_s },
            )
        } else {
            (
                reserve_linear(&mut weight_arena, dt.0, q_lora, hidden)?,
                reserve_linear(&mut weight_arena, dt.2, kv_lora + MLA_ROPE_DIM, hidden)?,
            )
        };
        let q_a_norm = weight_arena.reserve(q_lora * 4)?;
        let q_b = reserve_linear(&mut weight_arena, dt.1, n_heads * d_qk, q_lora)?;
        let kv_a_norm = weight_arena.reserve(kv_lora * 2)?;
        let kv_b = reserve_linear(&mut weight_arena, dt.3, n_heads * (d_nope + d_v), kv_lora)?;
        let w_uk_t_q8 = weight_arena.reserve(n_heads * kv_lora * d_nope)?;
        let w_uk_t_sc = weight_arena.reserve(n_heads * kv_lora * (d_nope / 64) * 2)?;
        let o_proj = reserve_linear(&mut weight_arena, dt.4, hidden, n_heads * d_v)?;
        let post_norm = weight_arena.reserve(hidden * 4)?;

        let kv_c_i8 = kv_arena.reserve(max_ctx * MLA_KV_LORA_RANK)?;
        let kv_c_sc = kv_arena.reserve(max_ctx * MLA_KV_GROUPS * 2)?;
        let kv_k_pe = kv_arena.reserve(max_ctx * MLA_ROPE_DIM * 2)?;

        let (dense, shared, router_w, router_e_bias, hot_gu_qw, hot_gu_sc, hot_dn_qw, hot_dn_sc) =
            if l < first_dense {
                let g = reserve_linear(&mut weight_arena, dt.5, dense_inter, hidden)?;
                let u = reserve_linear(&mut weight_arena, dt.6, dense_inter, hidden)?;
                let d = reserve_linear(&mut weight_arena, dt.7, hidden, dense_inter)?;
                (Some((g, u, d)), None, None, None, None, None, None, None)
            } else {
                let sh = if dt.8 {
                    let g = reserve_linear(&mut weight_arena, dt.9, shared_inter, hidden)?;
                    let u = reserve_linear(&mut weight_arena, dt.10, shared_inter, hidden)?;
                    let d = reserve_linear(&mut weight_arena, dt.11, hidden, shared_inter)?;
                    Some((g, u, d))
                } else {
                    None
                };
                let rw = Some(weight_arena.reserve(num_experts * hidden * 2)?);
                let reb = if dt.12 {
                    Some(weight_arena.reserve(num_experts * 4)?)
                } else {
                    None
                };
                let (hgq, hgs, hdq, hds) = if hot_cap > 0 {
                    (
                        Some(weight_arena.reserve(hot_cap * gu_qw_bytes)?),
                        Some(weight_arena.reserve(hot_cap * gu_sc_bytes)?),
                        Some(weight_arena.reserve(hot_cap * dn_qw_bytes)?),
                        Some(weight_arena.reserve(hot_cap * dn_sc_bytes)?),
                    )
                } else {
                    (None, None, None, None)
                };
                (None, sh, rw, reb, hgq, hgs, hdq, hds)
            };

        layer_allocs.push(LayerAllocs {
            in_norm,
            q_a,
            q_a_norm,
            q_b,
            kv_a,
            kv_a_norm,
            kv_b,
            w_uk_t_q8,
            w_uk_t_sc,
            o_proj,
            post_norm,
            kv_c_i8,
            kv_c_sc,
            kv_k_pe,
            dense,
            shared,
            router_w,
            router_e_bias,
            hot_gu_qw,
            hot_gu_sc,
            hot_dn_qw,
            hot_dn_sc,
        });
    }
    let final_norm_alloc = weight_arena.reserve(hidden * 4)?;
    weight_arena.materialize(&ctx)?;
    kv_arena.materialize(&ctx)?;

    // 3. Allocate workspace arena & auxiliary buffers.
    let mut ws_arena = DeviceArena::new();
    let a_residual = ws_arena.reserve(prefill_chunk_m * hidden * 2)?;
    let a_norm = ws_arena.reserve(prefill_chunk_m * hidden * 2)?;
    let a_q_a = ws_arena.reserve(prefill_chunk_m * q_lora * 2)?;
    let a_q_a_norm = ws_arena.reserve(prefill_chunk_m * q_lora * 2)?;
    let a_q_b = ws_arena.reserve(prefill_chunk_m * n_heads * d_qk * 2)?;
    let a_kv_a = ws_arena.reserve(prefill_chunk_m * (kv_lora + MLA_ROPE_DIM) * 2)?;
    let a_q_abs = ws_arena.reserve(prefill_chunk_m * n_heads * kv_lora * 2)?;
    let a_o_latent = ws_arena.reserve(prefill_chunk_m * n_heads * kv_lora * 2)?;
    let a_o_h = ws_arena.reserve(prefill_chunk_m * n_heads * d_v * 2)?;
    let a_proj_tmp = ws_arena.reserve(prefill_chunk_m * hidden * 2)?;
    let a_mlp_gate = ws_arena.reserve(prefill_chunk_m * max_mlp_inter * 2)?;
    let a_mlp_up = ws_arena.reserve(prefill_chunk_m * max_mlp_inter * 2)?;
    let a_part_o = ws_arena.reserve(n_heads * MLA_MAX_SPLITS * kv_lora * 4)?;
    let a_part_m = ws_arena.reserve(n_heads * MLA_MAX_SPLITS * 4)?;
    let a_part_l = ws_arena.reserve(n_heads * MLA_MAX_SPLITS * 4)?;
    let a_router_ids = ws_arena.reserve(prefill_chunk_m * top_k * 4)?;
    let a_router_wts = ws_arena.reserve(prefill_chunk_m * top_k * 4)?;
    let a_router_keff = ws_arena.reserve(prefill_chunk_m * 4)?;
    let a_hot_slots = ws_arena.reserve(top_k.max(16) * 4)?;
    let a_hot_wts = ws_arena.reserve(top_k.max(16) * 4)?;
    let a_hot_cnt = ws_arena.reserve(16)?;
    let a_moe_mid = ws_arena.reserve(prefill_chunk_m * top_k * moe_inter * 2)?;
    let a_moe_part = ws_arena.reserve(prefill_chunk_m * top_k * hidden * 2)?;
    let a_y_cpu = ws_arena.reserve(prefill_chunk_m * hidden * 2)?;
    ws_arena.materialize(&ctx)?;

    let (rope_cos_b, rope_sin_b) =
        build_rope_cos_sin_f16(max_ctx, MLA_ROPE_DIM, cfg.rope_theta, cfg.rope_yarn);
    let mut d_rope_cos = DeviceBuffer::alloc_aligned(&ctx, rope_cos_b.len())?;
    let mut d_rope_sin = DeviceBuffer::alloc_aligned(&ctx, rope_sin_b.len())?;
    let d_prefill_moe_meta = DeviceBuffer::alloc_aligned(&ctx, SIZEOF_PREFILL_MOE_META)?;
    let slot_table_bytes = (moe_layers.max(1) * num_experts * 2).max(64);
    let mut d_slot_table = DeviceBuffer::alloc_aligned(&ctx, slot_table_bytes)?;

    // 4. Residency tracker + initial hot slot table (`0..hot_cap` pinned per MoE layer).
    let mut residency = ExpertResidencyTracker::new(ExpertResidencyConfig {
        num_layers: moe_layers.max(1) as u32,
        num_experts: num_experts as u32,
        hot_capacity: hot_cap as u32,
        ..ExpertResidencyConfig::default()
    })?;
    let init_order: Vec<u32> = (0..num_experts as u32).collect();
    for ml in 0..moe_layers {
        residency.init_hot_order(ml as u32, &init_order)?;
    }
    let mut h_slot_table = vec![-1i16; moe_layers.max(1) * num_experts];
    for ml in 0..moe_layers {
        for e in 0..num_experts {
            h_slot_table[ml * num_experts + e] = residency.slot_of(ml as u32, e as u32)?;
        }
    }

    // 5. Pass 2: Stream weights layer-by-layer from HuggingFace Safetensors -> VRAM.
    let keep_cold_on_host = hot_cap < num_experts;
    let mut host_layers = Vec::with_capacity(if keep_cold_on_host { moe_layers } else { 0 });
    let mut layers = Vec::with_capacity(num_layers);

    let final_norm = {
        let list = runtime.compute()?;
        with_upload_ring(&ctx, list, |ring, list| {
            ring.enqueue_device_buffer(list, &mut d_rope_cos, &rope_cos_b)?;
            ring.enqueue_device_buffer(list, &mut d_rope_sin, &rope_sin_b)?;
            ring.enqueue_device_buffer(list, &mut d_slot_table, cast_slice(&h_slot_table))?;

            for l in 0..num_layers {
                let a = &layer_allocs[l];
                let dt = &layer_dtypes[l];
                let in_norm_f32 = load_norm_f32(
                    &loader,
                    &format!("{layer_prefix}{l}.input_layernorm.weight"),
                    false,
                )?;
                let in_norm = DevSlice::from_alloc(&weight_arena, a.in_norm)?;
                upload_bytes_arena(
                    &mut weight_arena,
                    list,
                    ring,
                    in_norm,
                    cast_slice(&in_norm_f32),
                )?;

                let q_a_proj = upload_linear_from_hf(
                    &loader,
                    &format!("{layer_prefix}{l}.self_attn.q_a_proj"),
                    dt.0,
                    fp8_block,
                    &mut weight_arena,
                    list,
                    ring,
                    &a.q_a,
                )?;
                let q_a_norm_f32 = load_norm_f32(
                    &loader,
                    &format!("{layer_prefix}{l}.self_attn.q_a_layernorm.weight"),
                    false,
                )?;
                let q_a_norm = DevSlice::from_alloc(&weight_arena, a.q_a_norm)?;
                upload_bytes_arena(
                    &mut weight_arena,
                    list,
                    ring,
                    q_a_norm,
                    cast_slice(&q_a_norm_f32),
                )?;

                let q_b_proj = upload_linear_from_hf(
                    &loader,
                    &format!("{layer_prefix}{l}.self_attn.q_b_proj"),
                    dt.1,
                    fp8_block,
                    &mut weight_arena,
                    list,
                    ring,
                    &a.q_b,
                )?;
                let kv_a_proj = upload_linear_from_hf(
                    &loader,
                    &format!("{layer_prefix}{l}.self_attn.kv_a_proj_with_mqa"),
                    dt.2,
                    fp8_block,
                    &mut weight_arena,
                    list,
                    ring,
                    &a.kv_a,
                )?;
                let kv_a_norm_f16 = f32_slice_to_f16_bits(&load_norm_f32(
                    &loader,
                    &format!("{layer_prefix}{l}.self_attn.kv_a_layernorm.weight"),
                    false,
                )?);
                let kv_a_norm = DevSlice::from_alloc(&weight_arena, a.kv_a_norm)?;
                upload_bytes_arena(
                    &mut weight_arena,
                    list,
                    ring,
                    kv_a_norm,
                    cast_slice(&kv_a_norm_f16),
                )?;

                let kv_b_packed = load_mla_kv_b_proj(
                    &loader,
                    &format!("{layer_prefix}{l}.self_attn.kv_b_proj"),
                    dt.3,
                    fp8_block,
                    n_heads,
                    d_nope,
                    d_v,
                    kv_lora,
                )?;
                let kv_b_w = DevSlice::from_alloc(&weight_arena, a.kv_b.w)?;
                let kv_b_s = DevSlice::from_alloc(&weight_arena, a.kv_b.s)?;
                let kv_b_proj = upload_packed_linear_arena(
                    &mut weight_arena,
                    list,
                    ring,
                    &kv_b_packed.kv_b,
                    kv_b_w,
                    kv_b_s,
                )?;
                let w_uk_t_q8 = DevSlice::from_alloc(&weight_arena, a.w_uk_t_q8)?;
                let w_uk_t_sc = DevSlice::from_alloc(&weight_arena, a.w_uk_t_sc)?;
                upload_bytes_arena(
                    &mut weight_arena,
                    list,
                    ring,
                    w_uk_t_q8,
                    cast_slice(&kv_b_packed.w_uk_t_q8),
                )?;
                upload_bytes_arena(
                    &mut weight_arena,
                    list,
                    ring,
                    w_uk_t_sc,
                    cast_slice(&kv_b_packed.w_uk_t_sc),
                )?;

                let o_proj = upload_linear_from_hf(
                    &loader,
                    &format!("{layer_prefix}{l}.self_attn.o_proj"),
                    dt.4,
                    fp8_block,
                    &mut weight_arena,
                    list,
                    ring,
                    &a.o_proj,
                )?;
                let post_norm_f32 = load_norm_f32(
                    &loader,
                    &format!("{layer_prefix}{l}.post_attention_layernorm.weight"),
                    false,
                )?;
                let post_norm = DevSlice::from_alloc(&weight_arena, a.post_norm)?;
                upload_bytes_arena(
                    &mut weight_arena,
                    list,
                    ring,
                    post_norm,
                    cast_slice(&post_norm_f32),
                )?;

                let kv_c_i8 = DevSlice::from_alloc(&kv_arena, a.kv_c_i8)?;
                let kv_c_sc = DevSlice::from_alloc(&kv_arena, a.kv_c_sc)?;
                let kv_k_pe = DevSlice::from_alloc(&kv_arena, a.kv_k_pe)?;

                let mut dense_mlp = None;
                let mut shared_mlp = None;
                let mut router_w = DevSlice::null();
                let mut router_e_bias = DevSlice::null();
                let mut hot_gu_qw = DevSlice::null();
                let mut hot_gu_sc = DevSlice::null();
                let mut hot_dn_qw = DevSlice::null();
                let mut hot_dn_sc = DevSlice::null();

                if let Some((rg, ru, rd)) = a.dense.as_ref() {
                    let gate = upload_linear_from_hf(
                        &loader,
                        &format!("{layer_prefix}{l}.mlp.gate_proj"),
                        dt.5,
                        fp8_block,
                        &mut weight_arena,
                        list,
                        ring,
                        rg,
                    )?;
                    let up = upload_linear_from_hf(
                        &loader,
                        &format!("{layer_prefix}{l}.mlp.up_proj"),
                        dt.6,
                        fp8_block,
                        &mut weight_arena,
                        list,
                        ring,
                        ru,
                    )?;
                    let down = upload_linear_from_hf(
                        &loader,
                        &format!("{layer_prefix}{l}.mlp.down_proj"),
                        dt.7,
                        fp8_block,
                        &mut weight_arena,
                        list,
                        ring,
                        rd,
                    )?;
                    dense_mlp = Some(MlaMlpWeights { gate, up, down });
                } else {
                    if let Some((sg, su, sd)) = a.shared.as_ref() {
                        let sh_pfx = format!("{layer_prefix}{l}.mlp.shared_experts");
                        let gate = upload_linear_from_hf(
                            &loader,
                            &format!("{sh_pfx}.gate_proj"),
                            dt.9,
                            fp8_block,
                            &mut weight_arena,
                            list,
                            ring,
                            sg,
                        )?;
                        let up = upload_linear_from_hf(
                            &loader,
                            &format!("{sh_pfx}.up_proj"),
                            dt.10,
                            fp8_block,
                            &mut weight_arena,
                            list,
                            ring,
                            su,
                        )?;
                        let down = upload_linear_from_hf(
                            &loader,
                            &format!("{sh_pfx}.down_proj"),
                            dt.11,
                            fp8_block,
                            &mut weight_arena,
                            list,
                            ring,
                            sd,
                        )?;
                        shared_mlp = Some(MlaMlpWeights { gate, up, down });
                    }

                    if let Some(rw_alloc) = a.router_w {
                        let (_, rw_bytes) = load_tensor_f16_bytes(
                            &loader,
                            &format!("{layer_prefix}{l}.mlp.gate.weight"),
                        )?;
                        router_w = DevSlice::from_alloc(&weight_arena, rw_alloc)?;
                        upload_bytes_arena(&mut weight_arena, list, ring, router_w, &rw_bytes)?;
                    }
                    if let Some(eb_alloc) = a.router_e_bias {
                        let eb_f32 = load_norm_f32(
                            &loader,
                            &format!("{layer_prefix}{l}.mlp.gate.e_score_correction_bias"),
                            false,
                        )?;
                        router_e_bias = DevSlice::from_alloc(&weight_arena, eb_alloc)?;
                        upload_bytes_arena(
                            &mut weight_arena,
                            list,
                            ring,
                            router_e_bias,
                            cast_slice(&eb_f32),
                        )?;
                    }

                    let (gu_bank, dn_bank) = load_moe_experts_layer(
                        &loader,
                        layer_prefix,
                        l,
                        num_experts,
                        moe_inter,
                        hidden,
                        manifest.moe_quant,
                        fp8_block,
                    )?;
                    if hot_cap > 0 {
                        hot_gu_qw = DevSlice::from_alloc(
                            &weight_arena,
                            a.hot_gu_qw.ok_or_else(|| {
                                EngineError::Runtime("missing hot_gu_qw alloc".into())
                            })?,
                        )?;
                        hot_gu_sc = DevSlice::from_alloc(
                            &weight_arena,
                            a.hot_gu_sc.ok_or_else(|| {
                                EngineError::Runtime("missing hot_gu_sc alloc".into())
                            })?,
                        )?;
                        hot_dn_qw = DevSlice::from_alloc(
                            &weight_arena,
                            a.hot_dn_qw.ok_or_else(|| {
                                EngineError::Runtime("missing hot_dn_qw alloc".into())
                            })?,
                        )?;
                        hot_dn_sc = DevSlice::from_alloc(
                            &weight_arena,
                            a.hot_dn_sc.ok_or_else(|| {
                                EngineError::Runtime("missing hot_dn_sc alloc".into())
                            })?,
                        )?;
                        upload_bytes_arena(
                            &mut weight_arena,
                            list,
                            ring,
                            hot_gu_qw,
                            &gu_bank.qweight_bytes()[..hot_cap * gu_qw_bytes],
                        )?;
                        upload_bytes_arena(
                            &mut weight_arena,
                            list,
                            ring,
                            hot_gu_sc,
                            &gu_bank.scale_bytes()[..hot_cap * gu_sc_bytes],
                        )?;
                        upload_bytes_arena(
                            &mut weight_arena,
                            list,
                            ring,
                            hot_dn_qw,
                            &dn_bank.qweight_bytes()[..hot_cap * dn_qw_bytes],
                        )?;
                        upload_bytes_arena(
                            &mut weight_arena,
                            list,
                            ring,
                            hot_dn_sc,
                            &dn_bank.scale_bytes()[..hot_cap * dn_sc_bytes],
                        )?;
                    }
                    if keep_cold_on_host {
                        host_layers.push(MlaHostLayerExperts::from_banks(gu_bank, dn_bank)?);
                    }
                }

                let (qa_wb, qa_sb) = linear_sizes(dt.0, q_lora, hidden);
                let qkv_a_fused = q_a_proj.quant == crate::lm_head::WeightQuant::W4A16G128
                    && kv_a_proj.quant == crate::lm_head::WeightQuant::W4A16G128
                    && q_a_proj.w.addr + (qa_wb as u64) == kv_a_proj.w.addr
                    && q_a_proj.s.addr + (qa_sb as u64) == kv_a_proj.s.addr;

                layers.push(MlaLayerWeights {
                    in_norm,
                    q_a_proj,
                    q_a_norm,
                    q_b_proj,
                    kv_a_proj,
                    qkv_a_fused,
                    kv_a_norm,
                    kv_b_proj,
                    w_uk_t_q8,
                    w_uk_t_sc,
                    o_proj,
                    post_norm,
                    kv_c_i8,
                    kv_c_sc,
                    kv_k_pe,
                    dense_mlp,
                    shared_mlp,
                    router_w,
                    router_e_bias,
                    hot_gu_qw,
                    hot_gu_sc,
                    hot_dn_qw,
                    hot_dn_sc,
                });
            }

            let final_norm_key = format!("{model_prefix}norm.weight");
            let fn_f32 = load_norm_f32(&loader, &final_norm_key, false)?;
            let final_norm = DevSlice::from_alloc(&weight_arena, final_norm_alloc)?;
            upload_bytes_arena(
                &mut weight_arena,
                list,
                ring,
                final_norm,
                cast_slice(&fn_f32),
            )?;
            Ok(final_norm)
        })?
    };

    let ev_pool = EventPool::new(&ctx, 4)?;
    let ev_route = ev_pool.create_event()?;
    let ev_hot_moe = ev_pool.create_event()?;
    let ev_promo = ev_pool.create_event()?;
    let promo_bytes =
        (gu_qw_bytes + gu_sc_bytes + dn_qw_bytes + dn_sc_bytes + num_experts * 2).max(4096);

    let ws = MlaWorkspace {
        d_residual: DevSlice::from_alloc(&ws_arena, a_residual)?,
        d_norm: DevSlice::from_alloc(&ws_arena, a_norm)?,
        d_q_a: DevSlice::from_alloc(&ws_arena, a_q_a)?,
        d_q_a_norm: DevSlice::from_alloc(&ws_arena, a_q_a_norm)?,
        d_q_b: DevSlice::from_alloc(&ws_arena, a_q_b)?,
        d_kv_a: DevSlice::from_alloc(&ws_arena, a_kv_a)?,
        d_q_abs: DevSlice::from_alloc(&ws_arena, a_q_abs)?,
        d_o_latent: DevSlice::from_alloc(&ws_arena, a_o_latent)?,
        d_o_h: DevSlice::from_alloc(&ws_arena, a_o_h)?,
        d_proj_tmp: DevSlice::from_alloc(&ws_arena, a_proj_tmp)?,
        d_mlp_gate: DevSlice::from_alloc(&ws_arena, a_mlp_gate)?,
        d_mlp_up: DevSlice::from_alloc(&ws_arena, a_mlp_up)?,
        d_part_o: DevSlice::from_alloc(&ws_arena, a_part_o)?,
        d_part_m: DevSlice::from_alloc(&ws_arena, a_part_m)?,
        d_part_l: DevSlice::from_alloc(&ws_arena, a_part_l)?,
        d_router_ids: DevSlice::from_alloc(&ws_arena, a_router_ids)?,
        d_router_wts: DevSlice::from_alloc(&ws_arena, a_router_wts)?,
        d_router_keff: DevSlice::from_alloc(&ws_arena, a_router_keff)?,
        d_hot_slots: DevSlice::from_alloc(&ws_arena, a_hot_slots)?,
        d_hot_wts: DevSlice::from_alloc(&ws_arena, a_hot_wts)?,
        d_hot_cnt: DevSlice::from_alloc(&ws_arena, a_hot_cnt)?,
        d_moe_mid: DevSlice::from_alloc(&ws_arena, a_moe_mid)?,
        d_moe_part: DevSlice::from_alloc(&ws_arena, a_moe_part)?,
        d_y_cpu: DevSlice::from_alloc(&ws_arena, a_y_cpu)?,
        d_prefill_moe_meta,
        d_slot_table,
        d_rope_cos,
        d_rope_sin,
        h_embed_stage: PinnedHostBuffer::alloc_aligned(&ctx, prefill_chunk_m * hidden * 2)?,
        h_x_norm: PinnedHostBuffer::alloc_aligned(&ctx, prefill_chunk_m * hidden * 2)?,
        h_router_ids: PinnedHostBuffer::alloc_aligned(&ctx, prefill_chunk_m * top_k * 4)?,
        h_router_wts: PinnedHostBuffer::alloc_aligned(&ctx, prefill_chunk_m * top_k * 4)?,
        h_y_cpu: PinnedHostBuffer::alloc_aligned(&ctx, prefill_chunk_m * hidden * 2)?,
        h_prefill_meta: PinnedHostBuffer::alloc_aligned(&ctx, SIZEOF_PREFILL_MOE_META)?,
        h_promo_stage: PinnedHostBuffer::alloc_aligned(&ctx, promo_bytes)?,
        h_slot_table,
        h_l2_stage: PinnedHostBuffer::alloc_aligned(&ctx, MLA_L2_STAGE_CAP_BYTES)?,
        _ev_pool: ev_pool,
        ev_route,
        ev_hot_moe,
        ev_promo,
    };

    let vram_used_bytes = (weight_arena.total_allocated_bytes()
        + kv_arena.total_allocated_bytes()
        + ws_arena.total_allocated_bytes()
        + ws.d_rope_cos.len()
        + ws.d_rope_sin.len()
        + ws.d_prefill_moe_meta.len()
        + ws.d_slot_table.len()) as u64
        + lm_head.vram_bytes();

    let model_name = hf_dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("mla-moe")
        .to_owned();

    let cpu_engine = CpuMoeEngine::new(opts.cpu_threads);
    let expert_store = MlaHostExpertStore {
        layers: host_layers,
        gu_qw_u32: gu_qw_bytes / 4,
        gu_sc_u16: gu_sc_bytes / 2,
        dn_qw_u32: dn_qw_bytes / 4,
        dn_sc_u16: dn_sc_bytes / 2,
    };
    let l2_cache = MlaL2Cache::new(opts.l2_cache_mb)?;

    Ok(MlaMoeState {
        cfg,
        model_name,
        max_ctx,
        prefill_chunk_m,
        hot_cap,
        gu_quant,
        dn_quant,
        enable_eplb: opts.enable_eplb,
        load_ms: t_start.elapsed().as_secs_f64() * 1000.0,
        vram_used_bytes,
        vram_cap_bytes,
        runtime,
        catalog,
        weight_arena,
        kv_arena,
        ws_arena,
        embed_tokens_f16,
        layers,
        final_norm,
        lm_head,
        residency,
        expert_store,
        cpu_engine,
        pending_promo: None,
        gu_qw_bytes,
        gu_sc_bytes,
        dn_qw_bytes,
        dn_sc_bytes,
        ws,
        cached_tokens: Vec::new(),
        l2_cache,
    })
}
