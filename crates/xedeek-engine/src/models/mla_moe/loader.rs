//! 2-pass direct HuggingFace Safetensors loader for [`super::MlaMoeTarget`]
//! (`GLM-4.7-Flash`, `DeepSeek-V3`).

use std::path::Path;
use std::time::Instant;

use bytemuck::cast_slice;
use xedeek_core::{build_rope_cos_sin_f16, ModelFamily, TensorDType};
use xedeek_hf::{
    f32_slice_to_f16_bits, inspect_hf_dir, load_mla_kv_b_proj, load_moe_experts_layer,
    load_norm_f32, probe_linear_dtype, SafetensorsLoader,
};
use xedeek_l0::{
    ArenaAlloc, DeviceArena, DeviceBuffer, KernelCatalog, KernelUnit, L0Context, L0Runtime,
    PinnedHostBuffer,
};

use crate::causal_target::{with_upload_ring, DevSlice, ExpertQuant};
use crate::flash_next::moe_packs::SIZEOF_PREFILL_MOE_META;
use crate::flash_next::prep::budget::{
    compute_auto_vram_cap_bytes, PREFILL_CHUNK_M, VRAM_ARENA_ALIGN,
};
use crate::lm_head::WeightQuant;
use crate::models::hybrid_moe_exec::{
    compute_expert_byte_lens, upload_initial_hot_experts, HotExpertSlices, HybridMoeExec,
    HybridMoeExecConfig, MoeDeviceScratch, OwnedExpertStore, OwnedLayerExperts,
};
use crate::models::loader::{
    load_embed_and_lm_head, opt_slice, reserve_if, ArenaUploader, LinearAlloc,
};
use crate::models::nvme_cache::{NvmeStateCache, NVME_STAGE_CAP_BYTES};
use crate::policy::{ExpertResidencyConfig, ExpertResidencyTracker};
use crate::EngineError;

use super::state::{
    MlaLayerWeights, MlaLoadOptions, MlaMlpWeights, MlaMoeState, MlaWorkspace,
    MLA_KV_BYTES_PER_TOK_LAYER, MLA_KV_GROUPS, MLA_KV_LORA_RANK, MLA_MAX_SPLITS, MLA_ROPE_DIM,
};

fn align_up(v: usize) -> usize {
    (v + VRAM_ARENA_ALIGN - 1) & !(VRAM_ARENA_ALIGN - 1)
}

fn linear_sizes(dt: TensorDType, rows: usize, cols: usize) -> (usize, usize) {
    let q = WeightQuant::from_tensor_dtype(dt).unwrap_or(WeightQuant::W4A16G128);
    (q.qweight_bytes(rows, cols), q.scale_bytes(rows, cols))
}

#[derive(Clone, Copy)]
struct MlpDtypes {
    gate: TensorDType,
    up: TensorDType,
    down: TensorDType,
}

struct LayerDtypes {
    qa: TensorDType,
    qb: TensorDType,
    kva: TensorDType,
    kvb: TensorDType,
    o: TensorDType,
    dense: Option<MlpDtypes>,
    shared: Option<MlpDtypes>,
    has_ebias: bool,
}

#[derive(Clone, Copy)]
struct MlpAllocs {
    gate: LinearAlloc,
    up: LinearAlloc,
    down: LinearAlloc,
}

struct LayerAllocs {
    in_norm: ArenaAlloc,
    q_a: LinearAlloc,
    q_a_norm: ArenaAlloc,
    q_b: LinearAlloc,
    kv_a: LinearAlloc,
    kv_a_norm: ArenaAlloc,
    kv_b: LinearAlloc,
    w_uk_t_q8: ArenaAlloc,
    w_uk_t_sc: ArenaAlloc,
    o_proj: LinearAlloc,
    post_norm: ArenaAlloc,
    kv_c_i8: ArenaAlloc,
    kv_c_sc: ArenaAlloc,
    kv_k_pe: ArenaAlloc,
    dense: Option<MlpAllocs>,
    shared: Option<MlpAllocs>,
    router_w: ArenaAlloc,
    router_e_bias: ArenaAlloc,
    hot_gu_qw: ArenaAlloc,
    hot_gu_sc: ArenaAlloc,
    hot_dn_qw: ArenaAlloc,
    hot_dn_sc: ArenaAlloc,
}

fn probe_mlp_dtypes(loader: &SafetensorsLoader, pfx: &str) -> MlpDtypes {
    MlpDtypes {
        gate: probe_linear_dtype(loader, &format!("{pfx}.gate_proj"), TensorDType::Q8_0),
        up: probe_linear_dtype(loader, &format!("{pfx}.up_proj"), TensorDType::Q8_0),
        down: probe_linear_dtype(loader, &format!("{pfx}.down_proj"), TensorDType::Q8_0),
    }
}

fn reserve_mlp(
    arena: &mut DeviceArena,
    dt: MlpDtypes,
    inter: usize,
    hidden: usize,
) -> Result<MlpAllocs, EngineError> {
    let q = |d| WeightQuant::from_tensor_dtype(d).unwrap_or(WeightQuant::W4A16G128);
    Ok(MlpAllocs {
        gate: LinearAlloc::reserve(arena, q(dt.gate), inter, hidden)?,
        up: LinearAlloc::reserve(arena, q(dt.up), inter, hidden)?,
        down: LinearAlloc::reserve(arena, q(dt.down), hidden, inter)?,
    })
}

fn upload_mlp(
    up: &mut ArenaUploader<'_>,
    pfx: &str,
    dt: MlpDtypes,
    alloc: MlpAllocs,
) -> Result<MlaMlpWeights, EngineError> {
    Ok(MlaMlpWeights {
        gate: up.linear(alloc.gate, &format!("{pfx}.gate_proj"), dt.gate)?,
        up: up.linear(alloc.up, &format!("{pfx}.up_proj"), dt.up)?,
        down: up.linear(alloc.down, &format!("{pfx}.down_proj"), dt.down)?,
    })
}

/// Loads a Unified MLA (`glm4_moe_lite` or `deepseek_v3`) HuggingFace Safetensors directory.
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
    let (num_layers, first_dense) = (
        cfg.num_hidden_layers as usize,
        cfg.first_k_dense_replace as usize,
    );
    let moe_layers = num_layers.saturating_sub(first_dense);
    let (hidden, dense_inter, moe_inter, shared_inter) = (
        cfg.hidden_size as usize,
        cfg.intermediate_size as usize,
        cfg.moe_intermediate_size as usize,
        cfg.shared_inter as usize,
    );
    let (n_heads, q_lora, kv_lora, d_nope, d_v) = (
        cfg.num_attention_heads as usize,
        cfg.q_lora_rank as usize,
        cfg.kv_lora_rank as usize,
        cfg.qk_nope_head_dim as usize,
        cfg.v_head_dim as usize,
    );
    let d_qk = d_nope + MLA_ROPE_DIM;
    let (vocab, num_experts, top_k) = (
        cfg.vocab_size as usize,
        cfg.num_experts as usize,
        cfg.num_experts_per_tok as usize,
    );
    let fp8_block = manifest.fp8_block_size;
    let layer_prefix = manifest.layer_prefix.as_str();
    let model_prefix = layer_prefix.strip_suffix("layers.").unwrap_or("model.");

    let gu_quant = ExpertQuant::from_tensor_dtype(manifest.gu_dtype)?;
    let dn_quant = ExpertQuant::from_tensor_dtype(manifest.dn_dtype)?;
    let lens = compute_expert_byte_lens(gu_quant, dn_quant, hidden, moe_inter);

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
    let add_lin = |acc: &mut usize, dt: TensorDType, r: usize, c: usize| {
        let (w, s) = linear_sizes(dt, r, c);
        *acc += align_up(w) + align_up(s);
    };
    for l in 0..num_layers {
        let lp = format!("{layer_prefix}{l}");
        let qa = probe_linear_dtype(
            &loader,
            &format!("{lp}.self_attn.q_a_proj"),
            TensorDType::Q8_0,
        );
        let qb = probe_linear_dtype(
            &loader,
            &format!("{lp}.self_attn.q_b_proj"),
            TensorDType::Q8_0,
        );
        let kva = probe_linear_dtype(
            &loader,
            &format!("{lp}.self_attn.kv_a_proj_with_mqa"),
            TensorDType::Q8_0,
        );
        let kvb = probe_linear_dtype(
            &loader,
            &format!("{lp}.self_attn.kv_b_proj"),
            TensorDType::Q8_0,
        );
        let o = probe_linear_dtype(
            &loader,
            &format!("{lp}.self_attn.o_proj"),
            TensorDType::Q8_0,
        );

        add_lin(&mut backbone_bytes, qa, q_lora, hidden);
        add_lin(&mut backbone_bytes, qb, n_heads * d_qk, q_lora);
        add_lin(&mut backbone_bytes, kva, kv_lora + MLA_ROPE_DIM, hidden);
        add_lin(&mut backbone_bytes, kvb, n_heads * (d_nope + d_v), kv_lora);
        add_lin(&mut backbone_bytes, o, hidden, n_heads * d_v);
        backbone_bytes += align_up(n_heads * kv_lora * d_nope)
            + align_up(n_heads * kv_lora * (d_nope / 64) * 2)
            + align_up(hidden * 4) * 2
            + align_up(q_lora * 4)
            + align_up(kv_lora * 2);

        let (dense, shared, has_ebias) = if l < first_dense {
            let md = probe_mlp_dtypes(&loader, &format!("{lp}.mlp"));
            add_lin(&mut backbone_bytes, md.gate, dense_inter, hidden);
            add_lin(&mut backbone_bytes, md.up, dense_inter, hidden);
            add_lin(&mut backbone_bytes, md.down, hidden, dense_inter);
            (Some(md), None, false)
        } else {
            let sh_pfx = format!("{lp}.mlp.shared_experts");
            let has_sh = cfg.num_shared_experts > 0
                && shared_inter > 0
                && (loader.has(&format!("{sh_pfx}.gate_proj.weight"))
                    || loader.has(&format!("{sh_pfx}.gate_proj.qweight"))
                    || loader.has(&format!("{sh_pfx}.gate_proj.weight_packed")));
            let sh = has_sh.then(|| {
                let md = probe_mlp_dtypes(&loader, &sh_pfx);
                add_lin(&mut backbone_bytes, md.gate, shared_inter, hidden);
                add_lin(&mut backbone_bytes, md.up, shared_inter, hidden);
                add_lin(&mut backbone_bytes, md.down, hidden, shared_inter);
                md
            });
            let has_eb = loader.has(&format!("{lp}.mlp.gate.e_score_correction_bias"));
            backbone_bytes += align_up(num_experts * hidden * 2);
            if has_eb {
                backbone_bytes += align_up(num_experts * 4);
            }
            (None, sh, has_eb)
        };
        layer_dtypes.push(LayerDtypes {
            qa,
            qb,
            kva,
            kvb,
            o,
            dense,
            shared,
            has_ebias,
        });
    }

    add_lin(&mut backbone_bytes, manifest.lm_head_dtype, vocab, hidden);
    backbone_bytes += align_up(hidden * 4);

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
        * (align_up(lens.gu_qw)
            + align_up(lens.gu_sc)
            + align_up(lens.dn_qw)
            + align_up(lens.dn_sc))) as u64;
    let auto_hot_cap = if moe_layers == 0 || per_slot_bytes == 0 {
        num_experts
    } else {
        ((vram_cap_bytes.saturating_sub(fixed_bytes)) / per_slot_bytes) as usize
    }
    .min(num_experts);
    let hot_cap = opts
        .hot_experts_per_layer
        .map_or(auto_hot_cap, |req| req.min(num_experts));

    // 1. Embeddings (Host RAM) + LM head (GPU).
    let (embed_tokens_f16, lm_head) = {
        let list = runtime.compute()?;
        load_embed_and_lm_head(&loader, &ctx, list, &manifest, &cfg, 1)?
    };

    // 2. Reserve weight & KV arenas.
    let mut weight_arena = DeviceArena::new();
    let mut kv_arena = DeviceArena::new();
    let wq = |d| WeightQuant::from_tensor_dtype(d).unwrap_or(WeightQuant::W4A16G128);
    let mut layer_allocs = Vec::with_capacity(num_layers);
    for (l, dt) in layer_dtypes.iter().enumerate() {
        let in_norm = weight_arena.reserve(hidden * 4)?;
        let (qa_wb, qa_sb) = linear_sizes(dt.qa, q_lora, hidden);
        let (kva_wb, kva_sb) = linear_sizes(dt.kva, kv_lora + MLA_ROPE_DIM, hidden);
        let can_fuse = dt.qa != TensorDType::Q8_0
            && dt.kva != TensorDType::Q8_0
            && (qa_wb % VRAM_ARENA_ALIGN) == 0
            && (qa_sb % VRAM_ARENA_ALIGN) == 0;
        let (q_a, kv_a) = if can_fuse {
            let (qa_w, kva_w) = (weight_arena.reserve(qa_wb)?, weight_arena.reserve(kva_wb)?);
            let (qa_s, kva_s) = (weight_arena.reserve(qa_sb)?, weight_arena.reserve(kva_sb)?);
            (
                LinearAlloc { w: qa_w, s: qa_s },
                LinearAlloc { w: kva_w, s: kva_s },
            )
        } else {
            (
                LinearAlloc::reserve(&mut weight_arena, wq(dt.qa), q_lora, hidden)?,
                LinearAlloc::reserve(
                    &mut weight_arena,
                    wq(dt.kva),
                    kv_lora + MLA_ROPE_DIM,
                    hidden,
                )?,
            )
        };
        let is_moe = l >= first_dense;
        let has_hot = is_moe && hot_cap > 0;
        layer_allocs.push(LayerAllocs {
            in_norm,
            q_a,
            q_a_norm: weight_arena.reserve(q_lora * 4)?,
            q_b: LinearAlloc::reserve(&mut weight_arena, wq(dt.qb), n_heads * d_qk, q_lora)?,
            kv_a,
            kv_a_norm: weight_arena.reserve(kv_lora * 2)?,
            kv_b: LinearAlloc::reserve(
                &mut weight_arena,
                wq(dt.kvb),
                n_heads * (d_nope + d_v),
                kv_lora,
            )?,
            w_uk_t_q8: weight_arena.reserve(n_heads * kv_lora * d_nope)?,
            w_uk_t_sc: weight_arena.reserve(n_heads * kv_lora * (d_nope / 64) * 2)?,
            o_proj: LinearAlloc::reserve(&mut weight_arena, wq(dt.o), hidden, n_heads * d_v)?,
            post_norm: weight_arena.reserve(hidden * 4)?,
            kv_c_i8: kv_arena.reserve(max_ctx * MLA_KV_LORA_RANK)?,
            kv_c_sc: kv_arena.reserve(max_ctx * MLA_KV_GROUPS * 2)?,
            kv_k_pe: kv_arena.reserve(max_ctx * MLA_ROPE_DIM * 2)?,
            dense: dt
                .dense
                .map(|m| reserve_mlp(&mut weight_arena, m, dense_inter, hidden))
                .transpose()?,
            shared: dt
                .shared
                .map(|m| reserve_mlp(&mut weight_arena, m, shared_inter, hidden))
                .transpose()?,
            router_w: reserve_if(&mut weight_arena, is_moe, num_experts * hidden * 2)?,
            router_e_bias: reserve_if(&mut weight_arena, is_moe && dt.has_ebias, num_experts * 4)?,
            hot_gu_qw: reserve_if(&mut weight_arena, has_hot, hot_cap * lens.gu_qw)?,
            hot_gu_sc: reserve_if(&mut weight_arena, has_hot, hot_cap * lens.gu_sc)?,
            hot_dn_qw: reserve_if(&mut weight_arena, has_hot, hot_cap * lens.dn_qw)?,
            hot_dn_sc: reserve_if(&mut weight_arena, has_hot, hot_cap * lens.dn_sc)?,
        });
    }
    let final_norm_alloc = weight_arena.reserve(hidden * 4)?;
    weight_arena.materialize(&ctx)?;
    kv_arena.materialize(&ctx)?;

    // 3. Allocate workspace arena & RoPE buffers.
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

    // 5. Pass 2: Stream weights layer-by-layer from HF -> VRAM.
    let keep_cold_on_host = hot_cap < num_experts;
    let mut host_layers = Vec::with_capacity(if keep_cold_on_host { moe_layers } else { 0 });
    let mut layers = Vec::with_capacity(num_layers);

    let final_norm = {
        let list = runtime.compute()?;
        with_upload_ring(&ctx, list, |ring, list| {
            ring.enqueue_device_buffer(list, &mut d_rope_cos, &rope_cos_b)?;
            ring.enqueue_device_buffer(list, &mut d_rope_sin, &rope_sin_b)?;

            for l in 0..num_layers {
                let (a, dt) = (&layer_allocs[l], &layer_dtypes[l]);
                let lp = format!("{layer_prefix}{l}");
                let (
                    in_norm,
                    q_a_proj,
                    q_a_norm,
                    q_b_proj,
                    kv_a_proj,
                    kv_a_norm,
                    kv_b_proj,
                    w_uk_t_q8,
                    w_uk_t_sc,
                    o_proj,
                    post_norm,
                    dense_mlp,
                    shared_mlp,
                    router_w,
                    router_e_bias,
                ) = {
                    let mut up =
                        ArenaUploader::new(&mut weight_arena, list, ring, &loader, fp8_block);
                    let in_norm =
                        up.norm(&format!("{lp}.input_layernorm.weight"), false, a.in_norm)?;
                    let q_a_proj = up.linear(a.q_a, &format!("{lp}.self_attn.q_a_proj"), dt.qa)?;
                    let q_a_norm = up.norm(
                        &format!("{lp}.self_attn.q_a_layernorm.weight"),
                        false,
                        a.q_a_norm,
                    )?;
                    let q_b_proj = up.linear(a.q_b, &format!("{lp}.self_attn.q_b_proj"), dt.qb)?;
                    let kv_a_proj = up.linear(
                        a.kv_a,
                        &format!("{lp}.self_attn.kv_a_proj_with_mqa"),
                        dt.kva,
                    )?;
                    let kv_a_norm_f16 = f32_slice_to_f16_bits(&load_norm_f32(
                        &loader,
                        &format!("{lp}.self_attn.kv_a_layernorm.weight"),
                        false,
                    )?);
                    let kv_a_norm = up.bytes(a.kv_a_norm, cast_slice(&kv_a_norm_f16))?;
                    let kv_b_packed = load_mla_kv_b_proj(
                        &loader,
                        &format!("{lp}.self_attn.kv_b_proj"),
                        dt.kvb,
                        fp8_block,
                        n_heads,
                        d_nope,
                        d_v,
                        kv_lora,
                    )?;
                    let kv_b_proj = up.packed(a.kv_b, &kv_b_packed.kv_b)?;
                    let w_uk_t_q8 = up.bytes(a.w_uk_t_q8, cast_slice(&kv_b_packed.w_uk_t_q8))?;
                    let w_uk_t_sc = up.bytes(a.w_uk_t_sc, cast_slice(&kv_b_packed.w_uk_t_sc))?;
                    let o_proj = up.linear(a.o_proj, &format!("{lp}.self_attn.o_proj"), dt.o)?;
                    let post_norm = up.norm(
                        &format!("{lp}.post_attention_layernorm.weight"),
                        false,
                        a.post_norm,
                    )?;
                    let dense_mlp = match (a.dense, dt.dense) {
                        (Some(alloc), Some(mdt)) => {
                            Some(upload_mlp(&mut up, &format!("{lp}.mlp"), mdt, alloc)?)
                        }
                        _ => None,
                    };
                    let shared_mlp = match (a.shared, dt.shared) {
                        (Some(alloc), Some(mdt)) => Some(upload_mlp(
                            &mut up,
                            &format!("{lp}.mlp.shared_experts"),
                            mdt,
                            alloc,
                        )?),
                        _ => None,
                    };
                    let router_w = up.f16(&format!("{lp}.mlp.gate.weight"), a.router_w)?;
                    let router_e_bias = up.norm(
                        &format!("{lp}.mlp.gate.e_score_correction_bias"),
                        false,
                        a.router_e_bias,
                    )?;
                    (
                        in_norm,
                        q_a_proj,
                        q_a_norm,
                        q_b_proj,
                        kv_a_proj,
                        kv_a_norm,
                        kv_b_proj,
                        w_uk_t_q8,
                        w_uk_t_sc,
                        o_proj,
                        post_norm,
                        dense_mlp,
                        shared_mlp,
                        router_w,
                        router_e_bias,
                    )
                };

                let mut hot = HotExpertSlices::default();
                if dense_mlp.is_none() {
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
                        hot = HotExpertSlices {
                            gu_qw: opt_slice(&weight_arena, a.hot_gu_qw)?,
                            gu_sc: opt_slice(&weight_arena, a.hot_gu_sc)?,
                            dn_qw: opt_slice(&weight_arena, a.hot_dn_qw)?,
                            dn_sc: opt_slice(&weight_arena, a.hot_dn_sc)?,
                            ..Default::default()
                        };
                        upload_initial_hot_experts(
                            &mut weight_arena,
                            list,
                            ring,
                            hot,
                            &init_order[..hot_cap],
                            &gu_bank,
                            &dn_bank,
                            lens,
                        )?;
                    }
                    if keep_cold_on_host {
                        host_layers.push(OwnedLayerExperts::from_banks(gu_bank, dn_bank));
                    }
                }

                let (qa_wb, qa_sb) = linear_sizes(dt.qa, q_lora, hidden);
                let qkv_a_fused = q_a_proj.quant == WeightQuant::W4A16G128
                    && kv_a_proj.quant == WeightQuant::W4A16G128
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
                    kv_c_i8: DevSlice::from_alloc(&kv_arena, a.kv_c_i8)?,
                    kv_c_sc: DevSlice::from_alloc(&kv_arena, a.kv_c_sc)?,
                    kv_k_pe: DevSlice::from_alloc(&kv_arena, a.kv_k_pe)?,
                    dense_mlp,
                    shared_mlp,
                    router_w,
                    router_e_bias,
                    hot,
                });
            }
            ArenaUploader::new(&mut weight_arena, list, ring, &loader, fp8_block).norm(
                &format!("{model_prefix}norm.weight"),
                false,
                final_norm_alloc,
            )
        })?
    };

    let moe_exec = {
        let list = runtime.compute()?;
        let dn_split_k = if ((moe_inter / 128) % 4) == 0 { 4 } else { 0 };
        HybridMoeExec::new(
            &ctx,
            list,
            HybridMoeExecConfig {
                num_moe_layers: moe_layers.max(1),
                num_experts,
                hot_cap,
                top_k,
                hidden,
                inter: moe_inter,
                max_chunk_m: prefill_chunk_m,
                gu_quant,
                dn_quant,
                swiglu_gate_cap: 0.0,
                swiglu_up_cap: 0.0,
                enable_eplb: opts.enable_eplb,
                use_dynamic_keff: false,
                dn_split_k,
                enable_verify_batch: false,
            },
            residency,
            OwnedExpertStore::new(host_layers, lens),
            opts.cpu_threads,
            h_slot_table,
        )?
    };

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
        moe: MoeDeviceScratch {
            d_moe_mid: DevSlice::from_alloc(&ws_arena, a_moe_mid)?,
            d_moe_pair_out: DevSlice::from_alloc(&ws_arena, a_moe_part)?,
            d_y_cpu: DevSlice::from_alloc(&ws_arena, a_y_cpu)?,
            d_router_ids: DevSlice::from_alloc(&ws_arena, a_router_ids)?,
            d_router_wts: DevSlice::from_alloc(&ws_arena, a_router_wts)?,
            d_router_keff: DevSlice::from_alloc(&ws_arena, a_router_keff)?,
            d_hot_slots: DevSlice::from_alloc(&ws_arena, a_hot_slots)?,
            d_hot_wts: DevSlice::from_alloc(&ws_arena, a_hot_wts)?,
            d_hot_cnt: DevSlice::from_alloc(&ws_arena, a_hot_cnt)?,
        },
        d_rope_cos,
        d_rope_sin,
        h_embed_stage: PinnedHostBuffer::alloc_aligned(&ctx, prefill_chunk_m * hidden * 2)?,
        h_nvme_stage: PinnedHostBuffer::alloc_aligned(&ctx, NVME_STAGE_CAP_BYTES)?,
    };

    let vram_used_bytes = (weight_arena.total_allocated_bytes()
        + kv_arena.total_allocated_bytes()
        + ws_arena.total_allocated_bytes()
        + ws.d_rope_cos.len()
        + ws.d_rope_sin.len()) as u64
        + moe_exec.runtime_meta().1
        + lm_head.vram_bytes();
    let model_name = hf_dir
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("mla-moe")
        .to_owned();

    let fp = format!(
        "mla-moe|fp={}|ctx={max_ctx}|l={}|h={}",
        manifest.fingerprint, cfg.num_hidden_layers, cfg.hidden_size
    );
    let nvme_cache = NvmeStateCache::open(
        opts.kv_cache_dir.as_deref(),
        opts.kv_cache_disk_gb,
        opts.kv_cache_ttl_hours,
        fp,
    )?;

    Ok(MlaMoeState {
        cfg,
        model_name,
        max_ctx,
        prefill_chunk_m,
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
        moe_exec,
        ws,
        cached_tokens: Vec::new(),
        nvme_cache,
    })
}
