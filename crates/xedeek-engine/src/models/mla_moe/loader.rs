//! 2-pass [`ModelPlan`]-driven HuggingFace Safetensors loader for [`MlaMoeTarget`]
//! (`GLM-4.7-Flash`, `DeepSeek-V3`).

use std::path::Path;
use std::time::Instant;

use bytemuck::cast_slice;
use xedeek_core::arch::{ChannelMixerSpec, EngineRoute, LayerPlan, ModelPlan};
use xedeek_core::{build_rope_cos_sin_f16, ModelConfig, TensorDType};
use xedeek_hf::{
    f32_slice_to_f16_bits, load_mla_kv_b_proj, load_moe_experts_layer, load_norm_f32,
    probe_linear_dtype, CheckpointSource, HfDirManifest, SafetensorsLoader,
};
use xedeek_l0::{
    DeviceArena, DeviceBuffer, ImmediateList, KernelCatalog, KernelUnit, L0Context, L0Runtime,
    PinnedHostBuffer, DEFAULT_ARENA_ALIGNMENT,
};

use crate::arena_upload::{run_two_pass, ArenaLayout, ArenaPlanner, WeightPass};
use crate::causal_target::{upload_buf, DevSlice, ExpertByteLens, ExpertQuant};
use crate::kv::nvme_cache::{NvmeStateCache, NVME_STAGE_CAP_BYTES};
use crate::linear_dispatch::{upload_packed_linear_arena, LinearWeight, WeightQuant};
use crate::model_loader::{load_embed_and_lm_head, open_routed_safetensors, plan_moe_vram_budget};
use crate::moe::{
    alloc_hot_experts, init_default_residency, upload_initial_hot_experts, MoeExecConfig,
    MoeExecutor, OwnedLayerExperts, PREFILL_CHUNK_M, SIZEOF_PREFILL_MOE_META,
};
use crate::EngineError;

use super::{
    mla_ws_spec, MlaChannelMixer, MlaKvLayerSlices, MlaKvLayerSpec, MlaLayerWeights,
    MlaLoadOptions, MlaMlpWeights, MlaMoeFfnWeights, MlaMoeTarget, MlaWsSlices,
    MLA_KV_BYTES_PER_TOK_LAYER, MLA_KV_GROUPS, MLA_KV_LORA_RANK, MLA_ROPE_DIM,
};

const fn align_up(v: usize) -> usize {
    v.next_multiple_of(DEFAULT_ARENA_ALIGNMENT)
}

fn linear_sizes(dt: TensorDType, rows: usize, cols: usize) -> (usize, usize) {
    let q = WeightQuant::from_tensor_dtype(dt).unwrap_or(WeightQuant::W4A16G128);
    (q.qweight_bytes(rows, cols), q.scale_bytes(rows, cols))
}

fn has_shared_experts(loader: &SafetensorsLoader, lp: &str, cfg: &ModelConfig) -> bool {
    let pfx = format!("{lp}.mlp.shared_experts.gate_proj");
    cfg.num_shared_experts > 0
        && cfg.shared_inter > 0
        && ["weight", "qweight", "weight_packed"]
            .iter()
            .any(|s| loader.has(&format!("{pfx}.{s}")))
}

fn load_mlp(
    p: &mut WeightPass<'_>,
    pfx: &str,
    inter: usize,
    h: usize,
) -> Result<MlaMlpWeights, EngineError> {
    p.with_prefix(pfx, |p| {
        Ok(MlaMlpWeights {
            gate: p.linear_probed("gate_proj", TensorDType::Q8_0, inter, h)?,
            up: p.linear_probed("up_proj", TensorDType::Q8_0, inter, h)?,
            down: p.linear_probed("down_proj", TensorDType::Q8_0, h, inter)?,
        })
    })
}

fn probe_mla_backbone_bytes(
    loader: &SafetensorsLoader,
    plan: &ModelPlan,
    cfg: &ModelConfig,
    lp_base: &str,
    lm_head_dtype: TensorDType,
) -> usize {
    let (h, q_l, kv_l, nh, dn, dv) = (
        cfg.hidden_size as usize,
        cfg.q_lora_rank as usize,
        cfg.kv_lora_rank as usize,
        cfg.num_attention_heads as usize,
        cfg.qk_nope_head_dim as usize,
        cfg.v_head_dim as usize,
    );
    let (sh_i, ne) = (cfg.shared_inter as usize, cfg.num_experts as usize);
    let (lm_w, lm_s) = linear_sizes(lm_head_dtype, cfg.vocab_size as usize, h);
    let mut b = align_up(h * 4) + align_up(lm_w) + align_up(lm_s);
    let add_lin = |key: &str, r: usize, c: usize, acc: &mut usize| {
        let (w, s) = linear_sizes(probe_linear_dtype(loader, key, TensorDType::Q8_0), r, c);
        *acc += align_up(w) + align_up(s);
    };
    let add_mlp = |pfx: &str, inter: usize, acc: &mut usize| {
        for (rel, r, c) in [
            ("gate_proj", inter, h),
            ("up_proj", inter, h),
            ("down_proj", h, inter),
        ] {
            add_lin(&format!("{pfx}.{rel}"), r, c, acc);
        }
    };
    for layer in &plan.layers {
        let lp = format!("{lp_base}{}", layer.layer_idx);
        for (rel, r, c) in [
            ("self_attn.q_a_proj", q_l, h),
            ("self_attn.q_b_proj", nh * (dn + MLA_ROPE_DIM), q_l),
            ("self_attn.kv_a_proj_with_mqa", kv_l + MLA_ROPE_DIM, h),
            ("self_attn.kv_b_proj", nh * (dn + dv), kv_l),
            ("self_attn.o_proj", h, nh * dv),
        ] {
            add_lin(&format!("{lp}.{rel}"), r, c, &mut b);
        }
        b += align_up(nh * kv_l * dn)
            + align_up(nh * kv_l * (dn / 64) * 2)
            + align_up(h * 4) * 2
            + align_up(q_l * 4)
            + align_up(kv_l * 2);
        match layer.channel_mixer {
            ChannelMixerSpec::None => {}
            ChannelMixerSpec::DenseMlp {
                intermediate_size, ..
            } => {
                add_mlp(&format!("{lp}.mlp"), intermediate_size as usize, &mut b);
            }
            ChannelMixerSpec::SparseMoe { .. } => {
                if has_shared_experts(loader, &lp, cfg) {
                    add_mlp(&format!("{lp}.mlp.shared_experts"), sh_i, &mut b);
                }
                let has_eb = loader.has(&format!("{lp}.mlp.gate.e_score_correction_bias"));
                b += align_up(ne * h * 2) + usize::from(has_eb) * align_up(ne * 4);
            }
        }
    }
    b
}

type MlaBudgetPlan = (
    (u64, usize),
    (usize, (ExpertQuant, ExpertQuant), ExpertByteLens),
);

fn plan_mla_vram_budget(
    ctx: &L0Context,
    loader: &SafetensorsLoader,
    manifest: &HfDirManifest,
    plan: &ModelPlan,
    (max_ctx, prefill_chunk_m): (usize, usize),
    opts: &MlaLoadOptions,
) -> Result<MlaBudgetPlan, EngineError> {
    let cfg = &manifest.config;
    let moe_layers = plan
        .layers
        .iter()
        .filter(|l| matches!(l.channel_mixer, ChannelMixerSpec::SparseMoe { .. }))
        .count();
    let quants = (
        ExpertQuant::from_tensor_dtype(manifest.gu_dtype)?,
        ExpertQuant::from_tensor_dtype(manifest.dn_dtype)?,
    );
    let lens = ExpertByteLens::compute(
        quants.0,
        quants.1,
        cfg.hidden_size as usize,
        cfg.moe_intermediate_size as usize,
    );
    let backbone_bytes = probe_mla_backbone_bytes(
        loader,
        plan,
        cfg,
        &manifest.layer_prefix,
        manifest.lm_head_dtype,
    );
    let mut ws_planner = ArenaPlanner::default_arena();
    let _ = ws_planner.reserve_layout::<MlaWsSlices>(mla_ws_spec(cfg, prefill_chunk_m))?;
    let ws_est = ws_planner.total_reserved_bytes() + SIZEOF_PREFILL_MOE_META + 64 * 1024 * 1024;
    let kv_total = cfg.num_hidden_layers as usize * max_ctx * MLA_KV_BYTES_PER_TOK_LAYER;
    let fixed = (backbone_bytes + kv_total + ws_est) as u64;
    let per_slot = (moe_layers
        * (align_up(lens.gu_qw)
            + align_up(lens.gu_sc)
            + align_up(lens.dn_qw)
            + align_up(lens.dn_sc))) as u64;
    let budget = plan_moe_vram_budget(
        ctx,
        fixed,
        per_slot,
        cfg.num_experts as usize,
        opts.hot_experts_per_layer,
        opts.vram_cap_bytes,
        opts.vram_headroom_bytes,
    );
    Ok((budget, (moe_layers, quants, lens)))
}

fn alloc_mla_workspace(
    ctx: &L0Context,
    list: &mut ImmediateList,
    cfg: &ModelConfig,
    max_ctx: usize,
    prefill_chunk_m: usize,
) -> Result<
    (
        DeviceArena,
        MlaWsSlices,
        [DeviceBuffer; 2],
        PinnedHostBuffer,
        PinnedHostBuffer,
    ),
    EngineError,
> {
    let (ws_arena, ws) =
        MlaWsSlices::allocate(ctx, DeviceArena::new(), mla_ws_spec(cfg, prefill_chunk_m))?;
    let (cos_b, sin_b) =
        build_rope_cos_sin_f16(max_ctx, MLA_ROPE_DIM, cfg.rope_theta, cfg.rope_yarn);
    Ok((
        ws_arena,
        ws,
        [
            upload_buf(ctx, list, &cos_b)?,
            upload_buf(ctx, list, &sin_b)?,
        ],
        PinnedHostBuffer::alloc_aligned(ctx, prefill_chunk_m * cfg.hidden_size as usize * 2)?,
        PinnedHostBuffer::alloc_aligned(ctx, NVME_STAGE_CAP_BYTES)?,
    ))
}

fn load_mla_qa_kva_pass(
    p: &mut WeightPass<'_>,
    loader: &SafetensorsLoader,
    lp: &str,
    cfg: &ModelConfig,
    fp8_block: (usize, usize),
) -> Result<(LinearWeight, LinearWeight, bool), EngineError> {
    let (h, q_l, kva_rows) = (
        cfg.hidden_size as usize,
        cfg.q_lora_rank as usize,
        cfg.kv_lora_rank as usize + MLA_ROPE_DIM,
    );
    let qa_k = format!("{lp}.self_attn.q_a_proj");
    let kva_k = format!("{lp}.self_attn.kv_a_proj_with_mqa");
    let qa_dt = probe_linear_dtype(loader, &qa_k, TensorDType::Q8_0);
    let kva_dt = probe_linear_dtype(loader, &kva_k, TensorDType::Q8_0);
    let (qa_wb, qa_sb) = linear_sizes(qa_dt, q_l, h);
    let (kva_wb, kva_sb) = linear_sizes(kva_dt, kva_rows, h);
    let can_fuse = qa_dt != TensorDType::Q8_0
        && kva_dt != TensorDType::Q8_0
        && (qa_wb % DEFAULT_ARENA_ALIGNMENT) == 0
        && (qa_sb % DEFAULT_ARENA_ALIGNMENT) == 0;
    let (qa, kva) = if can_fuse {
        let a = [
            p.step_alloc(qa_wb)?,
            p.step_alloc(kva_wb)?,
            p.step_alloc(qa_sb)?,
            p.step_alloc(kva_sb)?,
        ];
        p.upload_with(|arena, list, ring| {
            let mut up = |key, dt, aw, as_| -> Result<LinearWeight, EngineError> {
                let pk = xedeek_hf::load_linear(loader, key, dt, fp8_block)?;
                let (w, s) = (
                    DevSlice::from_alloc(arena, aw)?,
                    DevSlice::from_alloc(arena, as_)?,
                );
                upload_packed_linear_arena(arena, list, ring, &pk, w, s)
            };
            Ok((
                up(&qa_k, qa_dt, a[0], a[2])?,
                up(&kva_k, kva_dt, a[1], a[3])?,
            ))
        })?
        .unwrap_or_default()
    } else {
        (
            p.linear_probed("self_attn.q_a_proj", TensorDType::Q8_0, q_l, h)?,
            p.linear_probed(
                "self_attn.kv_a_proj_with_mqa",
                TensorDType::Q8_0,
                kva_rows,
                h,
            )?,
        )
    };
    let fused = qa.quant == WeightQuant::W4A16G128
        && kva.quant == WeightQuant::W4A16G128
        && qa.w.addr() + qa_wb as u64 == kva.w.addr()
        && qa.s.addr() + qa_sb as u64 == kva.s.addr();
    Ok((qa, kva, fused))
}

fn load_mla_kvb_pass(
    p: &mut WeightPass<'_>,
    loader: &SafetensorsLoader,
    lp: &str,
    cfg: &ModelConfig,
    fp8_block: (usize, usize),
) -> Result<(LinearWeight, DevSlice, DevSlice), EngineError> {
    let (nh, dn, dv, kv_l) = (
        cfg.num_attention_heads as usize,
        cfg.qk_nope_head_dim as usize,
        cfg.v_head_dim as usize,
        cfg.kv_lora_rank as usize,
    );
    let key = format!("{lp}.self_attn.kv_b_proj");
    let kvb_dt = probe_linear_dtype(loader, &key, TensorDType::Q8_0);
    let (kvb_w, kvb_s) = linear_sizes(kvb_dt, nh * (dn + dv), kv_l);
    let (a_w, a_s, a_q8, a_sc) = (
        p.step_alloc(kvb_w)?,
        p.step_alloc(kvb_s)?,
        p.step_alloc(nh * kv_l * dn)?,
        p.step_alloc(nh * kv_l * (dn / 64) * 2)?,
    );
    if !p.is_upload() {
        return Ok(Default::default());
    }
    let pk = load_mla_kv_b_proj(loader, &key, kvb_dt, fp8_block, nh, dn, dv, kv_l)?;
    let kvb = p
        .upload_with(|a, l, r| {
            let (w, s) = (DevSlice::from_alloc(a, a_w)?, DevSlice::from_alloc(a, a_s)?);
            upload_packed_linear_arena(a, l, r, &pk.kv_b, w, s)
        })?
        .unwrap_or_default();
    Ok((
        kvb,
        p.upload_alloc(a_q8, cast_slice(&pk.w_uk_t_q8))?,
        p.upload_alloc(a_sc, cast_slice(&pk.w_uk_t_sc))?,
    ))
}

fn load_mla_ffn_pass(
    p: &mut WeightPass<'_>,
    loader: &SafetensorsLoader,
    manifest: &HfDirManifest,
    cfg: &ModelConfig,
    (layer, moe_idx): (&LayerPlan, usize),
    (quants, lens, hot_cap, init_order): (
        (ExpertQuant, ExpertQuant),
        ExpertByteLens,
        usize,
        &[u32],
    ),
    host_layers: &mut Vec<OwnedLayerExperts>,
) -> Result<MlaChannelMixer, EngineError> {
    let (h, l) = (cfg.hidden_size as usize, layer.layer_idx as usize);
    let lp = format!("{}{l}", manifest.layer_prefix);
    if let ChannelMixerSpec::DenseMlp {
        intermediate_size, ..
    } = layer.channel_mixer
    {
        return Ok(MlaChannelMixer::Dense(load_mlp(
            p,
            &format!("{lp}.mlp"),
            intermediate_size as usize,
            h,
        )?));
    }
    let shared_mlp = has_shared_experts(loader, &lp, cfg)
        .then(|| {
            load_mlp(
                p,
                &format!("{lp}.mlp.shared_experts"),
                cfg.shared_inter as usize,
                h,
            )
        })
        .transpose()?;
    let (ne, moe_i) = (cfg.num_experts as usize, cfg.moe_intermediate_size as usize);
    let eb_key = format!("{lp}.mlp.gate.e_score_correction_bias");
    let router_w = p.f16(&format!("{lp}.mlp.gate.weight"), ne * h)?;
    let router_e_bias = p.norm_if(loader.has(&eb_key), &eb_key, false, ne)?;
    let hot = alloc_hot_experts(p, hot_cap, lens, quants)?;
    if p.is_upload() {
        let (gu, dn) = load_moe_experts_layer(
            loader,
            &manifest.layer_prefix,
            l,
            ne,
            moe_i,
            h,
            manifest.moe_quant,
            manifest.fp8_block_size,
        )?;
        if hot_cap > 0 {
            p.upload_with(|a, list, ring| {
                upload_initial_hot_experts(
                    a,
                    list,
                    ring,
                    &hot,
                    &init_order[..hot_cap],
                    &gu,
                    &dn,
                    lens,
                )
            })?;
        }
        if hot_cap < ne {
            host_layers.push(OwnedLayerExperts::from_banks(gu, dn));
        }
    }
    Ok(MlaChannelMixer::Moe(MlaMoeFfnWeights {
        moe_layer_idx: moe_idx,
        router_w,
        router_e_bias,
        hot,
        shared_mlp,
    }))
}

fn load_mla_layer_pass(
    p: &mut WeightPass<'_>,
    loader: &SafetensorsLoader,
    manifest: &HfDirManifest,
    cfg: &ModelConfig,
    (layer, moe_idx, kv): (&LayerPlan, usize, MlaKvLayerSlices),
    moe_params: ((ExpertQuant, ExpertQuant), ExpertByteLens, usize, &[u32]),
    host_layers: &mut Vec<OwnedLayerExperts>,
) -> Result<MlaLayerWeights, EngineError> {
    let (h, q_l, kv_l, nh, dv) = (
        cfg.hidden_size as usize,
        cfg.q_lora_rank as usize,
        cfg.kv_lora_rank as usize,
        cfg.num_attention_heads as usize,
        cfg.v_head_dim as usize,
    );
    let lp = format!("{}{}", manifest.layer_prefix, layer.layer_idx);
    let mut lw = p.with_prefix(&lp, |p| {
        let in_norm = p.norm("input_layernorm.weight", false, h)?;
        let (q_a_proj, kv_a_proj, qkv_a_fused) =
            load_mla_qa_kva_pass(p, loader, &lp, cfg, manifest.fp8_block_size)?;
        let q_a_norm = p.norm("self_attn.q_a_layernorm.weight", false, q_l)?;
        let q_b_proj = p.linear_probed(
            "self_attn.q_b_proj",
            TensorDType::Q8_0,
            nh * (cfg.qk_nope_head_dim as usize + MLA_ROPE_DIM),
            q_l,
        )?;
        let kv_a_norm = p.custom_bytes(kv_l * 2, || {
            let f16 = f32_slice_to_f16_bits(&load_norm_f32(
                loader,
                &format!("{lp}.self_attn.kv_a_layernorm.weight"),
                false,
            )?);
            Ok(cast_slice::<u16, u8>(&f16).to_vec())
        })?;
        let (kv_b_proj, w_uk_t_q8, w_uk_t_sc) =
            load_mla_kvb_pass(p, loader, &lp, cfg, manifest.fp8_block_size)?;
        let o_proj = p.linear_probed("self_attn.o_proj", TensorDType::Q8_0, h, nh * dv)?;
        let post_norm = p.norm("post_attention_layernorm.weight", false, h)?;
        Ok(MlaLayerWeights {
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
            kv,
            ffn: MlaChannelMixer::Dense(MlaMlpWeights::default()),
        })
    })?;
    lw.ffn = load_mla_ffn_pass(
        p,
        loader,
        manifest,
        cfg,
        (layer, moe_idx),
        moe_params,
        host_layers,
    )?;
    Ok(lw)
}

fn load_mla_kv_weights_and_exec(
    ctx: &L0Context,
    list: &mut ImmediateList,
    (source, loader): (&CheckpointSource, &SafetensorsLoader),
    (manifest, plan): (&HfDirManifest, &ModelPlan),
    (max_ctx, prefill_chunk_m, quants, lens, hot_cap, moe_layers): (
        usize,
        usize,
        (ExpertQuant, ExpertQuant),
        ExpertByteLens,
        usize,
        usize,
    ),
    opts: &MlaLoadOptions,
) -> Result<
    (
        DeviceArena,
        DeviceArena,
        DevSlice,
        Vec<MlaLayerWeights>,
        MoeExecutor,
    ),
    EngineError,
> {
    let cfg = &manifest.config;
    let mut planner = ArenaPlanner::default_arena();
    let kv_spec = MlaKvLayerSpec {
        kv_c_i8: max_ctx * MLA_KV_LORA_RANK,
        kv_c_sc: max_ctx * MLA_KV_GROUPS * 2,
        kv_k_pe: max_ctx * MLA_ROPE_DIM * 2,
    };
    let kv_plans = (0..cfg.num_hidden_layers)
        .map(|_| planner.reserve_layout::<MlaKvLayerSlices>(kv_spec))
        .collect::<Result<Vec<_>, _>>()?;
    let kv_mat = planner.materialize(ctx)?;
    let kv_layers = kv_mat.resolve_vec::<MlaKvLayerSlices>(kv_plans)?;
    let (residency, init_order, h_slot_table) =
        init_default_residency(moe_layers, cfg.num_experts as usize, hot_cap)?;
    let model_pfx = manifest
        .layer_prefix
        .strip_suffix("layers.")
        .unwrap_or("model.");
    let mut host_layers =
        Vec::with_capacity(usize::from(hot_cap < cfg.num_experts as usize) * moe_layers);
    let tp = run_two_pass(
        ctx,
        list,
        DeviceArena::new(),
        Some(source),
        manifest.fp8_block_size,
        |p| {
            let mut layers = Vec::with_capacity(plan.layers.len());
            let mut moe_idx = 0usize;
            for (layer, &kv) in plan.layers.iter().zip(&kv_layers) {
                layers.push(load_mla_layer_pass(
                    p,
                    loader,
                    manifest,
                    cfg,
                    (layer, moe_idx, kv),
                    (quants, lens, hot_cap, &init_order),
                    &mut host_layers,
                )?);
                if matches!(layer.channel_mixer, ChannelMixerSpec::SparseMoe { .. }) {
                    moe_idx += 1;
                }
            }
            let final_norm = p.norm(
                &format!("{model_pfx}norm.weight"),
                false,
                cfg.hidden_size as usize,
            )?;
            Ok((final_norm, layers))
        },
    )?;
    let moe_cfg = MoeExecConfig {
        num_moe_layers: moe_layers.max(1),
        dn_split_k: if ((cfg.moe_intermediate_size as usize) / 128).is_multiple_of(4) {
            4
        } else {
            0
        },
        ..MoeExecConfig::from_model_cfg(cfg, hot_cap, quants, prefill_chunk_m, opts.enable_eplb)
    };
    let moe_exec = MoeExecutor::new(
        ctx,
        list,
        moe_cfg,
        residency,
        host_layers,
        opts.cpu_threads,
        h_slot_table,
    )?;
    Ok((
        tp.arena,
        kv_mat.into_arena(),
        tp.value.0,
        tp.value.1,
        moe_exec,
    ))
}

impl MlaMoeTarget {
    /// Loads a Unified MLA (`glm4_moe_lite` or `deepseek_v3`) HuggingFace Safetensors directory.
    pub fn load(hf_dir: &Path, opts: &MlaLoadOptions) -> Result<Self, EngineError> {
        let t0 = Instant::now();
        open_routed_safetensors(
            hf_dir,
            EngineRoute::MlaSpecialized,
            "mla-moe",
            |manifest, source, loader, plan, model_name| {
                let cfg = manifest.config;
                let max_ctx = opts.max_ctx.clamp(16, cfg.max_position_embeddings as usize);
                let prefill_chunk_m = opts.prefill_chunk_m.clamp(1, PREFILL_CHUNK_M);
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
                let ((vram_cap_bytes, hot_cap), (moe_layers, quants, lens)) = plan_mla_vram_budget(
                    &ctx,
                    loader,
                    &manifest,
                    &plan,
                    (max_ctx, prefill_chunk_m),
                    opts,
                )?;
                let (embed_tokens_f16, lm_head) = load_embed_and_lm_head(
                    source,
                    &ctx,
                    runtime.compute()?,
                    None,
                    manifest.lm_head_dtype,
                    manifest.fp8_block_size,
                    &cfg,
                    1,
                )?;
                let (ws_arena, ws, rope_bufs, h_embed_stage, h_nvme_stage) =
                    alloc_mla_workspace(&ctx, runtime.compute()?, &cfg, max_ctx, prefill_chunk_m)?;
                let (weight_arena, kv_arena, final_norm, layers, moe_exec) =
                    load_mla_kv_weights_and_exec(
                        &ctx,
                        runtime.compute()?,
                        (source, loader),
                        (&manifest, &plan),
                        (max_ctx, prefill_chunk_m, quants, lens, hot_cap, moe_layers),
                        opts,
                    )?;
                let vram_used_bytes = (weight_arena.total_allocated_bytes()
                    + kv_arena.total_allocated_bytes()
                    + ws_arena.total_allocated_bytes()
                    + rope_bufs[0].len()
                    + rope_bufs[1].len()) as u64
                    + moe_exec.runtime_meta().1
                    + lm_head.vram_bytes();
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
                Ok(Self {
                    cfg,
                    model_name,
                    max_ctx,
                    prefill_chunk_m,
                    load_ms: t0.elapsed().as_secs_f64() * 1000.0,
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
                    rope_bufs,
                    h_embed_stage,
                    h_nvme_stage,
                    cached_tokens: Vec::new(),
                    nvme_cache,
                })
            },
        )
    }
}
