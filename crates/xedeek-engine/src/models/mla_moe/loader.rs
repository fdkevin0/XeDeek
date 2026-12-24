//! 2-pass direct HuggingFace Safetensors loader for [`super::MlaMoeTarget`]
//! (`GLM-4.7-Flash`, `DeepSeek-V3`).

use std::path::Path;
use std::time::Instant;

use bytemuck::cast_slice;
use xedeek_core::{build_rope_cos_sin_f16, ModelFamily, TensorDType};
use xedeek_hf::{
    f32_slice_to_f16_bits, inspect_model_path, load_mla_kv_b_proj, load_moe_experts_layer,
    load_norm_f32, probe_linear_dtype, CheckpointSource, SafetensorsLoader,
};
use xedeek_l0::{DeviceArena, KernelCatalog, KernelUnit, L0Context, L0Runtime, PinnedHostBuffer};

use crate::arena_upload::{run_two_pass, WeightPass};
use crate::causal_target::{upload_buf, DevSlice, ExpertByteLens, ExpertQuant};
use crate::flash_next::moe_packs::SIZEOF_PREFILL_MOE_META;
use crate::flash_next::prep::budget::{
    compute_auto_vram_cap_bytes, PREFILL_CHUNK_M, VRAM_ARENA_ALIGN,
};
use crate::linear_dispatch::{upload_packed_linear_arena, LinearWeight, WeightQuant};
use crate::models::hybrid_moe_exec::{
    upload_initial_hot_experts, HotExpertSlices, HybridMoeExec, HybridMoeExecConfig,
    MoeDeviceScratch, OwnedExpertStore, OwnedLayerExperts,
};
use crate::models::loader::load_embed_and_lm_head;
use crate::models::nvme_cache::{NvmeStateCache, NVME_STAGE_CAP_BYTES};
use crate::policy::{ExpertResidencyConfig, ExpertResidencyTracker};
use crate::workspace_layout::{define_arena_workspace, ArenaLayout, ArenaPlanner};
use crate::EngineError;

use super::state::{
    MlaChannelMixer, MlaLayerWeights, MlaLoadOptions, MlaMlpWeights, MlaMoeFfnWeights, MlaMoeState,
    MlaWorkspace, MLA_KV_BYTES_PER_TOK_LAYER, MLA_KV_GROUPS, MLA_KV_LORA_RANK, MLA_MAX_SPLITS,
    MLA_ROPE_DIM,
};

define_arena_workspace! {
    /// Per-layer latent KV cache slices inside `kv_arena`.
    struct MlaKvLayerSlices {
        spec: MlaKvLayerSpec,
        plan: MlaKvLayerPlan,
        fields: {
            kv_c_i8,
            kv_c_sc,
            kv_k_pe,
        }
    }
}

define_arena_workspace! {
    /// Named GPU scratch slices for [`MlaWorkspace`] (exact reservation order).
    struct MlaWsSlices {
        spec: MlaWsSpec,
        plan: MlaWsPlan,
        fields: {
            d_residual,
            d_norm,
            d_q_a,
            d_q_a_norm,
            d_q_b,
            d_kv_a,
            d_q_abs,
            d_o_latent,
            d_o_h,
            d_proj_tmp,
            d_mlp_gate,
            d_mlp_up,
            d_part_o,
            d_part_m,
            d_part_l,
            d_router_ids,
            d_router_wts,
            d_router_keff,
            d_hot_slots,
            d_hot_wts,
            d_hot_cnt,
            d_moe_mid,
            d_moe_pair_out,
            d_y_cpu,
        }
    }
}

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

fn probe_mlp_dtypes(loader: &SafetensorsLoader, pfx: &str) -> MlpDtypes {
    MlpDtypes {
        gate: probe_linear_dtype(loader, &format!("{pfx}.gate_proj"), TensorDType::Q8_0),
        up: probe_linear_dtype(loader, &format!("{pfx}.up_proj"), TensorDType::Q8_0),
        down: probe_linear_dtype(loader, &format!("{pfx}.down_proj"), TensorDType::Q8_0),
    }
}

fn load_mlp_pass(
    p: &mut WeightPass<'_>,
    pfx: &str,
    dt: MlpDtypes,
    inter: usize,
    hidden: usize,
) -> Result<MlaMlpWeights, EngineError> {
    let q = |d| WeightQuant::from_tensor_dtype(d).unwrap_or(WeightQuant::W4A16G128);
    Ok(MlaMlpWeights {
        gate: p.linear_fixed(
            &format!("{pfx}.gate_proj"),
            q(dt.gate),
            dt.gate,
            inter,
            hidden,
        )?,
        up: p.linear_fixed(&format!("{pfx}.up_proj"), q(dt.up), dt.up, inter, hidden)?,
        down: p.linear_fixed(
            &format!("{pfx}.down_proj"),
            q(dt.down),
            dt.down,
            hidden,
            inter,
        )?,
    })
}

/// Loads a Unified MLA (`glm4_moe_lite` or `deepseek_v3`) HuggingFace Safetensors directory.
pub(crate) fn load_state(hf_dir: &Path, opts: &MlaLoadOptions) -> Result<MlaMoeState, EngineError> {
    let t_start = Instant::now();
    let manifest = inspect_model_path(hf_dir)?;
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
    let lens = ExpertByteLens::compute(gu_quant, dn_quant, hidden, moe_inter);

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
    let source = CheckpointSource::open(hf_dir)?;
    let loader = source.as_safetensors().ok_or_else(|| {
        EngineError::Runtime(
            "MlaMoeTarget GGUF loading is deferred to Milestone 2 (Safetensors directory required)"
                .into(),
        )
    })?;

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
            loader,
            &format!("{lp}.self_attn.q_a_proj"),
            TensorDType::Q8_0,
        );
        let qb = probe_linear_dtype(
            loader,
            &format!("{lp}.self_attn.q_b_proj"),
            TensorDType::Q8_0,
        );
        let kva = probe_linear_dtype(
            loader,
            &format!("{lp}.self_attn.kv_a_proj_with_mqa"),
            TensorDType::Q8_0,
        );
        let kvb = probe_linear_dtype(
            loader,
            &format!("{lp}.self_attn.kv_b_proj"),
            TensorDType::Q8_0,
        );
        let o = probe_linear_dtype(loader, &format!("{lp}.self_attn.o_proj"), TensorDType::Q8_0);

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
            let md = probe_mlp_dtypes(loader, &format!("{lp}.mlp"));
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
                let md = probe_mlp_dtypes(loader, &sh_pfx);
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
        load_embed_and_lm_head(&source, &ctx, list, &manifest, &cfg, 1)?
    };

    // 2. Allocate KV arena & workspace arena & RoPE buffers.
    let (kv_arena, kv_layers) = {
        let mut planner = ArenaPlanner::default_arena();
        let kv_spec = MlaKvLayerSpec {
            kv_c_i8: max_ctx * MLA_KV_LORA_RANK,
            kv_c_sc: max_ctx * MLA_KV_GROUPS * 2,
            kv_k_pe: max_ctx * MLA_ROPE_DIM * 2,
        };
        let mut plans = Vec::with_capacity(num_layers);
        for _ in 0..num_layers {
            plans.push(planner.reserve_layout::<MlaKvLayerSlices>(kv_spec)?);
        }
        let materialized = planner.materialize(&ctx)?;
        let layers = materialized.resolve_vec::<MlaKvLayerSlices>(plans)?;
        (materialized.into_arena(), layers)
    };

    let (
        ws_arena,
        MlaWsSlices {
            d_residual,
            d_norm,
            d_q_a,
            d_q_a_norm,
            d_q_b,
            d_kv_a,
            d_q_abs,
            d_o_latent,
            d_o_h,
            d_proj_tmp,
            d_mlp_gate,
            d_mlp_up,
            d_part_o,
            d_part_m,
            d_part_l,
            d_router_ids,
            d_router_wts,
            d_router_keff,
            d_hot_slots,
            d_hot_wts,
            d_hot_cnt,
            d_moe_mid,
            d_moe_pair_out,
            d_y_cpu,
        },
    ) = MlaWsSlices::allocate(
        &ctx,
        DeviceArena::new(),
        MlaWsSpec {
            d_residual: prefill_chunk_m * hidden * 2,
            d_norm: prefill_chunk_m * hidden * 2,
            d_q_a: prefill_chunk_m * q_lora * 2,
            d_q_a_norm: prefill_chunk_m * q_lora * 2,
            d_q_b: prefill_chunk_m * n_heads * d_qk * 2,
            d_kv_a: prefill_chunk_m * (kv_lora + MLA_ROPE_DIM) * 2,
            d_q_abs: prefill_chunk_m * n_heads * kv_lora * 2,
            d_o_latent: prefill_chunk_m * n_heads * kv_lora * 2,
            d_o_h: prefill_chunk_m * n_heads * d_v * 2,
            d_proj_tmp: prefill_chunk_m * hidden * 2,
            d_mlp_gate: prefill_chunk_m * max_mlp_inter * 2,
            d_mlp_up: prefill_chunk_m * max_mlp_inter * 2,
            d_part_o: n_heads * MLA_MAX_SPLITS * kv_lora * 4,
            d_part_m: n_heads * MLA_MAX_SPLITS * 4,
            d_part_l: n_heads * MLA_MAX_SPLITS * 4,
            d_router_ids: prefill_chunk_m * top_k * 4,
            d_router_wts: prefill_chunk_m * top_k * 4,
            d_router_keff: prefill_chunk_m * 4,
            d_hot_slots: top_k.max(16) * 4,
            d_hot_wts: top_k.max(16) * 4,
            d_hot_cnt: 16,
            d_moe_mid: prefill_chunk_m * top_k * moe_inter * 2,
            d_moe_pair_out: prefill_chunk_m * top_k * hidden * 2,
            d_y_cpu: prefill_chunk_m * hidden * 2,
        },
    )?;

    let (rope_cos_b, rope_sin_b) =
        build_rope_cos_sin_f16(max_ctx, MLA_ROPE_DIM, cfg.rope_theta, cfg.rope_yarn);
    let (d_rope_cos, d_rope_sin) = {
        let list = runtime.compute()?;
        (
            upload_buf(&ctx, list, &rope_cos_b)?,
            upload_buf(&ctx, list, &rope_sin_b)?,
        )
    };

    // 3. Residency tracker + initial hot slot table (`0..hot_cap` pinned per MoE layer).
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
    let h_slot_table =
        crate::flash_next::moe_exec::populate_slot_table(&residency, moe_layers, num_experts)?;

    // 4. Two-pass declarative weight reserve + stream upload from HF -> VRAM.
    let keep_cold_on_host = hot_cap < num_experts;
    let mut host_layers = Vec::with_capacity(if keep_cold_on_host { moe_layers } else { 0 });
    let wq = |d| WeightQuant::from_tensor_dtype(d).unwrap_or(WeightQuant::W4A16G128);

    let tp = {
        let list = runtime.compute()?;
        run_two_pass(
            &ctx,
            list,
            DeviceArena::new(),
            Some(&source),
            fp8_block,
            |p| {
                let mut layers = Vec::with_capacity(num_layers);
                for (l, dt) in layer_dtypes.iter().enumerate() {
                    let lp = format!("{layer_prefix}{l}");
                    let in_norm = p.norm(&format!("{lp}.input_layernorm.weight"), false, hidden)?;

                    // Preserve contiguous q_a + kv_a layout for fused W4A16 GEMV when aligned.
                    let (qa_wb, qa_sb) = linear_sizes(dt.qa, q_lora, hidden);
                    let (kva_wb, kva_sb) = linear_sizes(dt.kva, kv_lora + MLA_ROPE_DIM, hidden);
                    let can_fuse = dt.qa != TensorDType::Q8_0
                        && dt.kva != TensorDType::Q8_0
                        && (qa_wb % VRAM_ARENA_ALIGN) == 0
                        && (qa_sb % VRAM_ARENA_ALIGN) == 0;
                    let (q_a_proj, kv_a_proj) = if can_fuse {
                        let (a_qaw, a_kvaw, a_qas, a_kvas) = (
                            p.step_alloc(qa_wb)?,
                            p.step_alloc(kva_wb)?,
                            p.step_alloc(qa_sb)?,
                            p.step_alloc(kva_sb)?,
                        );
                        if p.is_upload() {
                            let qp = xedeek_hf::load_linear(
                                loader,
                                &format!("{lp}.self_attn.q_a_proj"),
                                dt.qa,
                                fp8_block,
                            )?;
                            let kp = xedeek_hf::load_linear(
                                loader,
                                &format!("{lp}.self_attn.kv_a_proj_with_mqa"),
                                dt.kva,
                                fp8_block,
                            )?;
                            let (mut qa_w, mut kva_w) = Default::default();
                            p.upload_with(|arena, list, ring| {
                                let (qw, qs) = (
                                    DevSlice::from_alloc(arena, a_qaw)?,
                                    DevSlice::from_alloc(arena, a_qas)?,
                                );
                                let (kw, ks) = (
                                    DevSlice::from_alloc(arena, a_kvaw)?,
                                    DevSlice::from_alloc(arena, a_kvas)?,
                                );
                                qa_w = upload_packed_linear_arena(arena, list, ring, &qp, qw, qs)?;
                                kva_w = upload_packed_linear_arena(arena, list, ring, &kp, kw, ks)?;
                                Ok(())
                            })?;
                            (qa_w, kva_w)
                        } else {
                            Default::default()
                        }
                    } else {
                        (
                            p.linear_fixed(
                                &format!("{lp}.self_attn.q_a_proj"),
                                wq(dt.qa),
                                dt.qa,
                                q_lora,
                                hidden,
                            )?,
                            p.linear_fixed(
                                &format!("{lp}.self_attn.kv_a_proj_with_mqa"),
                                wq(dt.kva),
                                dt.kva,
                                kv_lora + MLA_ROPE_DIM,
                                hidden,
                            )?,
                        )
                    };

                    let q_a_norm = p.norm(
                        &format!("{lp}.self_attn.q_a_layernorm.weight"),
                        false,
                        q_lora,
                    )?;
                    let q_b_proj = p.linear_fixed(
                        &format!("{lp}.self_attn.q_b_proj"),
                        wq(dt.qb),
                        dt.qb,
                        n_heads * d_qk,
                        q_lora,
                    )?;
                    let kv_a_norm = p.custom_bytes(kv_lora * 2, || {
                        let f16 = f32_slice_to_f16_bits(&load_norm_f32(
                            loader,
                            &format!("{lp}.self_attn.kv_a_layernorm.weight"),
                            false,
                        )?);
                        Ok(cast_slice::<u16, u8>(&f16).to_vec())
                    })?;
                    let a_kvb_w =
                        p.step_alloc(wq(dt.kvb).qweight_bytes(n_heads * (d_nope + d_v), kv_lora))?;
                    let a_kvb_s =
                        p.step_alloc(wq(dt.kvb).scale_bytes(n_heads * (d_nope + d_v), kv_lora))?;
                    let a_wuk_q8 = p.step_alloc(n_heads * kv_lora * d_nope)?;
                    let a_wuk_sc = p.step_alloc(n_heads * kv_lora * (d_nope / 64) * 2)?;
                    let (kv_b_proj, w_uk_t_q8, w_uk_t_sc) = if p.is_upload() {
                        let packed = load_mla_kv_b_proj(
                            loader,
                            &format!("{lp}.self_attn.kv_b_proj"),
                            dt.kvb,
                            fp8_block,
                            n_heads,
                            d_nope,
                            d_v,
                            kv_lora,
                        )?;
                        let mut kvb = LinearWeight::default();
                        p.upload_with(|arena, list, ring| {
                            let (w, s) = (
                                DevSlice::from_alloc(arena, a_kvb_w)?,
                                DevSlice::from_alloc(arena, a_kvb_s)?,
                            );
                            kvb =
                                upload_packed_linear_arena(arena, list, ring, &packed.kv_b, w, s)?;
                            Ok(())
                        })?;
                        (
                            kvb,
                            p.upload_alloc(a_wuk_q8, cast_slice(&packed.w_uk_t_q8))?,
                            p.upload_alloc(a_wuk_sc, cast_slice(&packed.w_uk_t_sc))?,
                        )
                    } else {
                        Default::default()
                    };
                    let o_proj = p.linear_fixed(
                        &format!("{lp}.self_attn.o_proj"),
                        wq(dt.o),
                        dt.o,
                        hidden,
                        n_heads * d_v,
                    )?;
                    let post_norm = p.norm(
                        &format!("{lp}.post_attention_layernorm.weight"),
                        false,
                        hidden,
                    )?;
                    let ffn = if let Some(mdt) = dt.dense {
                        MlaChannelMixer::Dense(load_mlp_pass(
                            p,
                            &format!("{lp}.mlp"),
                            mdt,
                            dense_inter,
                            hidden,
                        )?)
                    } else {
                        let shared_mlp = dt
                            .shared
                            .map(|mdt| {
                                load_mlp_pass(
                                    p,
                                    &format!("{lp}.mlp.shared_experts"),
                                    mdt,
                                    shared_inter,
                                    hidden,
                                )
                            })
                            .transpose()?;
                        let has_hot = hot_cap > 0;
                        let router_w =
                            p.f16(&format!("{lp}.mlp.gate.weight"), num_experts * hidden)?;
                        let router_e_bias = p.norm_if(
                            dt.has_ebias,
                            &format!("{lp}.mlp.gate.e_score_correction_bias"),
                            false,
                            num_experts,
                        )?;
                        let hot = HotExpertSlices {
                            gu_qw: p.alloc_slice(if has_hot { hot_cap * lens.gu_qw } else { 0 })?,
                            gu_sc: p.alloc_slice(if has_hot { hot_cap * lens.gu_sc } else { 0 })?,
                            dn_qw: p.alloc_slice(if has_hot { hot_cap * lens.dn_qw } else { 0 })?,
                            dn_sc: p.alloc_slice(if has_hot { hot_cap * lens.dn_sc } else { 0 })?,
                            ..Default::default()
                        };
                        if p.is_upload() {
                            let (gu_bank, dn_bank) = load_moe_experts_layer(
                                loader,
                                layer_prefix,
                                l,
                                num_experts,
                                moe_inter,
                                hidden,
                                manifest.moe_quant,
                                fp8_block,
                            )?;
                            if hot_cap > 0 {
                                p.upload_with(|arena, list, ring| {
                                    upload_initial_hot_experts(
                                        arena,
                                        list,
                                        ring,
                                        hot,
                                        &init_order[..hot_cap],
                                        &gu_bank,
                                        &dn_bank,
                                        lens,
                                    )
                                })?;
                            }
                            if keep_cold_on_host {
                                host_layers.push(OwnedLayerExperts::from_banks(gu_bank, dn_bank));
                            }
                        }
                        MlaChannelMixer::Moe(MlaMoeFfnWeights {
                            moe_layer_idx: l - first_dense,
                            router_w,
                            router_e_bias,
                            hot,
                            shared_mlp,
                        })
                    };
                    let qkv_a_fused = q_a_proj.quant == WeightQuant::W4A16G128
                        && kv_a_proj.quant == WeightQuant::W4A16G128
                        && q_a_proj.w.addr + (qa_wb as u64) == kv_a_proj.w.addr
                        && q_a_proj.s.addr + (qa_sb as u64) == kv_a_proj.s.addr;
                    let kv = kv_layers[l];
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
                        kv_c_i8: kv.kv_c_i8,
                        kv_c_sc: kv.kv_c_sc,
                        kv_k_pe: kv.kv_k_pe,
                        ffn,
                    });
                }
                let final_norm = p.norm(&format!("{model_prefix}norm.weight"), false, hidden)?;
                Ok((final_norm, layers))
            },
        )?
    };
    let (weight_arena, (final_norm, layers)) = (tp.arena, tp.value);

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
        d_residual,
        d_norm,
        d_q_a,
        d_q_a_norm,
        d_q_b,
        d_kv_a,
        d_q_abs,
        d_o_latent,
        d_o_h,
        d_proj_tmp,
        d_mlp_gate,
        d_mlp_up,
        d_part_o,
        d_part_m,
        d_part_l,
        moe: MoeDeviceScratch {
            d_moe_mid,
            d_moe_pair_out,
            d_y_cpu,
            d_router_ids,
            d_router_wts,
            d_router_keff,
            d_hot_slots,
            d_hot_wts,
            d_hot_cnt,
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
