//! Direct HuggingFace Safetensors 2-pass loader for real `Inkling-2-Mini`.

use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;

use bytemuck::cast_slice;
use half::f16;
use xedeek_core::arch::{EngineRoute, ResidualSpec};
use xedeek_core::quant::w4a16::W4A16G128Spec;
use xedeek_core::{ModelConfig, TensorDType};
use xedeek_hf::quant_ext::quantize_pack_w4a16_g128_bf16;
use xedeek_hf::{
    f32_slice_to_f16_bits, load_fused_w13_experts_layer, load_quantized_f32, load_quantized_linear,
    loader_has_nvfp4, pack_f32_linear, CheckpointSource, PackedLinear, SafetensorsLoader,
};
use xedeek_l0::{
    DeviceArena, ImmediateList, KernelCatalog, KernelUnit, L0Context, L0Runtime, PinnedHostBuffer,
};

use crate::arena_upload::{run_two_pass, WeightPass};
use crate::causal_target::{DevSlice, ExpertByteLens, ExpertQuant};
use crate::linear_dispatch::{LinearWeight, WeightQuant};
use crate::model_loader::open_routed_checkpoint;
use crate::moe::{
    load_routed_experts_pass, ExpertSeedPolicy, HotExpertSlices, RoutedExpertPassSpec,
};
use crate::prefix_cache::inkling_l1::{LoopedAttnResFingerprint, LoopedL1PrefixIndex};
use crate::EngineError;

use super::{
    alloc_runtime_arenas, InklingGlobals, InklingLayerWeights, InklingLoadOptions, InklingRunner,
    INKLING_BATCH_M, INKLING_UNPADDED_VOCAB,
};

const INKLING_KERNEL_UNITS: &[KernelUnit] = &[
    KernelUnit::W4a16Gemv,
    KernelUnit::MoeW4a16,
    KernelUnit::NormsRope,
    KernelUnit::EmbedSample,
    KernelUnit::FlashAttn,
    KernelUnit::SwaAttn,
    KernelUnit::LoopOps,
    KernelUnit::Nvfp4,
];

impl InklingRunner {
    /// Loads a real `Inkling-2-Mini` HuggingFace Safetensors directory 100% into VRAM.
    pub fn load(hf_dir: impl AsRef<Path>, opts: &InklingLoadOptions) -> Result<Self, EngineError> {
        let t0 = Instant::now();
        let (manifest, source, plan, model_name) =
            open_routed_checkpoint(hf_dir.as_ref(), EngineRoute::InklingSoL, "inkling-2-mini")?;
        let loader = source
            .as_safetensors()
            .ok_or_else(|| EngineError::Runtime("inkling-2-mini requires Safetensors".into()))?;
        let llm_prefix = manifest
            .layer_prefix
            .strip_suffix(".layers.")
            .unwrap_or("model")
            .to_owned();
        if !loader.has(&format!("{llm_prefix}.embed_norm.weight")) {
            return Err(EngineError::Runtime(
                "InklingRunner requires a real Inkling-2-Mini looped MoE HF directory".into(),
            ));
        }

        let cfg = manifest.config;
        let ctx = L0Context::new()?;
        let mut runtime = L0Runtime::new(ctx.clone());
        let catalog =
            KernelCatalog::load_units_from_dir(&ctx, &opts.kernels_dir, INKLING_KERNEL_UNITS)?;
        let max_ctx = opts.max_ctx.clamp(1, cfg.max_position_embeddings as usize);
        let attnres_block_size = match plan.residual {
            ResidualSpec::AttnRes { block_size } => block_size as usize,
            _ => 6,
        };

        let (embed_key, h_embed_tokens) = load_inkling_embed_host(&ctx, loader, &llm_prefix)?;
        let (weight_arena, globals, layers, max_qrgs_rows) = load_weights_arena(
            &ctx,
            runtime.compute()?,
            &source,
            loader,
            &cfg,
            (&llm_prefix, &manifest.layer_prefix, embed_key),
            attnres_block_size,
        )?;
        let (kv_arena, mut workspace_arena, ws, visits) =
            alloc_runtime_arenas(&ctx, &plan, &cfg, max_ctx, max_qrgs_rows)?;
        init_identity_slot_table(
            &ctx,
            runtime.compute()?,
            &mut workspace_arena,
            ws.d_slot_table_id,
            cfg.moe.num_experts as usize,
        )?;
        let vram_bytes = (weight_arena.total_allocated_bytes()
            + kv_arena.total_allocated_bytes()
            + workspace_arena.total_allocated_bytes()) as u64;

        let active_vocab = cfg.active_lm_head_vocab as usize;
        let moe_top_p = opts.moe_top_p.clamp(0.01, 1.0);
        let moe_min_k = opts
            .moe_min_k
            .clamp(1, cfg.moe.num_experts_per_tok as usize);
        let l1_fp = LoopedAttnResFingerprint::from_plan(
            &model_name,
            &plan,
            &cfg,
            (max_ctx, visits.len(), xedeek_l0::INKLING_SCONV_RING_SLOTS),
            (moe_top_p, moe_min_k),
        );
        let mut runner = Self {
            model_name,
            h_io_buf: PinnedHostBuffer::alloc_aligned(&ctx, (INKLING_BATCH_M + 2) * 4)?,
            h_logits_f32: PinnedHostBuffer::alloc_aligned(&ctx, active_vocab * 4)?,
            h_l1_stage: None,
            runtime,
            catalog,
            cfg,
            schedule: plan.schedule,
            max_ctx,
            attnres_block_size,
            load_ms: 0.0,
            vram_bytes,
            weight_arena,
            kv_arena,
            workspace_arena,
            h_embed_tokens,
            globals,
            layers,
            visits,
            ws,
            moe_top_p,
            moe_min_k,
            moe_k_eff_calls: 0,
            l1_index: LoopedL1PrefixIndex::new(l1_fp),
            l1_snapshots: HashMap::new(),
        };
        runner.reset_state()?;
        runner.load_ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok(runner)
    }
}

fn load_weights_arena(
    ctx: &L0Context,
    list: &mut ImmediateList,
    source: &CheckpointSource,
    loader: &SafetensorsLoader,
    cfg: &ModelConfig,
    (llm_prefix, layer_prefix, embed_key): (&str, &str, String),
    attnres_block_size: usize,
) -> Result<(DeviceArena, InklingGlobals, Vec<InklingLayerWeights>, usize), EngineError> {
    let (lm_key, lm_prefix, lm_is_nvfp4) =
        resolve_inkling_lm_head(loader, cfg, llm_prefix, embed_key)?;
    let (hidden, active_vocab) = (cfg.hidden_size as usize, cfg.active_lm_head_vocab as usize);
    let lm_quant = if lm_is_nvfp4 {
        WeightQuant::Nvfp4G16
    } else {
        WeightQuant::W4A16G128
    };
    let mut max_qrgs_rows = 0usize;
    let tp = run_two_pass(
        ctx,
        list,
        DeviceArena::for_device(ctx),
        Some(source),
        (0, 0),
        |p| {
            let globals = p.with_prefix(llm_prefix, |p| {
                Ok(InklingGlobals {
                    d_embed_norm: p.f32("embed_norm.weight", hidden)?,
                    d_output_query: p.f32("attn_res.output_query", hidden)?,
                    d_cross_pass_q: load_f32_auto(p, loader, "middle_cycle_cross_pass_queries")?,
                    d_cross_pass_kv_q: load_f32_auto(
                        p,
                        loader,
                        "middle_cycle_cross_pass_kv_queries",
                    )?,
                    d_final_norm: p.f32("norm.weight", hidden)?,
                    lm_head: p.custom_packed(lm_quant, active_vocab, hidden, || {
                        load_inkling_lm_head(loader, &lm_key, &lm_prefix, lm_is_nvfp4, active_vocab)
                    })?,
                })
            })?;
            let layers = (0..cfg.num_hidden_layers as usize)
                .map(|l| {
                    load_inkling_layer_pass(
                        p,
                        loader,
                        cfg,
                        (llm_prefix, layer_prefix),
                        (l, attnres_block_size),
                        &mut max_qrgs_rows,
                    )
                })
                .collect::<Result<Vec<_>, _>>()?;
            Ok((globals, layers))
        },
    )?;
    Ok((tp.arena, tp.value.0, tp.value.1, max_qrgs_rows))
}

fn load_inkling_embed_host(
    ctx: &L0Context,
    loader: &SafetensorsLoader,
    llm_prefix: &str,
) -> Result<(String, PinnedHostBuffer), EngineError> {
    let embed_key = loader
        .find_first(&[
            &format!("{llm_prefix}.embed.weight"),
            &format!("{llm_prefix}.embed_tokens.weight"),
        ])
        .ok_or_else(|| {
            EngineError::Runtime("InklingRunner missing embed.weight in HF directory".into())
        })?
        .to_owned();
    let (_, emb_f32) = load_quantized_f32(loader, &embed_key)?;
    let emb_f16 = f32_slice_to_f16_bits(&emb_f32);
    drop(emb_f32);
    let emb_bytes: &[u8] = cast_slice(&emb_f16);
    let mut h_embed_tokens = PinnedHostBuffer::alloc_aligned(ctx, emb_bytes.len())?;
    h_embed_tokens.write_bytes(emb_bytes)?;
    Ok((embed_key, h_embed_tokens))
}

fn resolve_inkling_lm_head(
    loader: &SafetensorsLoader,
    cfg: &ModelConfig,
    llm_prefix: &str,
    embed_key: String,
) -> Result<(String, String, bool), EngineError> {
    let lm_candidates = [
        format!("{llm_prefix}.unembed.weight"),
        "lm_head.weight".to_owned(),
        embed_key,
    ];
    let key = lm_candidates
        .iter()
        .find(|k| loader.has(k))
        .ok_or_else(|| EngineError::Runtime("InklingRunner missing unembed/lm_head weight".into()))?
        .clone();
    let prefix = key.strip_suffix(".weight").unwrap_or(&key).to_owned();
    let is_nvfp4 = loader_has_nvfp4(loader, &prefix) && cfg.active_lm_head_vocab == cfg.vocab_size;
    Ok((key, prefix, is_nvfp4))
}

fn load_w4_linear(
    p: &mut WeightPass<'_>,
    loader: &SafetensorsLoader,
    lp: &str,
    sub: &str,
    rows: usize,
    cols: usize,
) -> Result<LinearWeight, EngineError> {
    p.custom_packed_probed(sub, TensorDType::W4A16G128, rows, cols, || {
        Ok(load_quantized_linear(
            loader,
            &format!("{lp}.{sub}"),
            TensorDType::W4A16G128,
        )?)
    })
}

fn load_sconv4(
    p: &mut WeightPass<'_>,
    loader: &SafetensorsLoader,
    lp: &str,
    sub: &str,
    channels: usize,
) -> Result<DevSlice, EngineError> {
    p.custom_f32s(4 * channels, || {
        Ok(flip_transpose_sconv4(
            &loader.load_f32(&format!("{lp}.{sub}"))?.1,
            channels,
        ))
    })
}

fn load_layer_sconv(
    p: &mut WeightPass<'_>,
    loader: &SafetensorsLoader,
    lp: &str,
    is_global: bool,
    (hidden, kv_dim): (usize, usize),
) -> Result<[DevSlice; 6], EngineError> {
    let (k_w, v_w, k_p, v_p) = if is_global {
        (
            p.f32("attn.k_sconv.static_w", 4 * kv_dim)?,
            p.f32("attn.v_sconv.static_w", 4 * kv_dim)?,
            p.f16("attn.k_sconv.weight_proj", 32 * hidden)?,
            p.f16("attn.v_sconv.weight_proj", 32 * hidden)?,
        )
    } else {
        (
            load_sconv4(p, loader, lp, "attn.k_sconv.weight", kv_dim)?,
            load_sconv4(p, loader, lp, "attn.v_sconv.weight", kv_dim)?,
            DevSlice::null(),
            DevSlice::null(),
        )
    };
    Ok([
        load_sconv4(p, loader, lp, "attn_sconv.weight", hidden)?,
        k_w,
        v_w,
        k_p,
        v_p,
        load_sconv4(p, loader, lp, "mlp_sconv.weight", hidden)?,
    ])
}

fn load_layer_experts(
    p: &mut WeightPass<'_>,
    loader: &SafetensorsLoader,
    cfg: &ModelConfig,
    (layer_prefix, lp, l): (&str, &str, usize),
) -> Result<(ExpertQuant, HotExpertSlices), EngineError> {
    let (hidden, num_experts, moe_inter) = (
        cfg.hidden_size as usize,
        cfg.moe.num_experts as usize,
        cfg.moe.moe_intermediate_size as usize,
    );
    let exp_base = format!("{lp}.mlp.experts");
    let exp_is_nvfp4 = loader.has(&format!("{exp_base}.w13_weight_scale_2"))
        || (loader.has(&format!("{exp_base}.w13_weight_amax"))
            && loader.has(&format!("{exp_base}.w13_weight_outer_scale_denominator")))
        || loader_has_nvfp4(loader, &format!("{exp_base}.0.gate_proj"));
    let quant = if exp_is_nvfp4 {
        ExpertQuant::Nvfp4G16
    } else {
        ExpertQuant::W4A16G128
    };
    let spec = RoutedExpertPassSpec::new(
        num_experts,
        hidden,
        num_experts,
        (quant, quant),
        ExpertByteLens::compute(quant, quant, hidden, moe_inter),
    );
    let (experts, _) =
        load_routed_experts_pass(p, &spec, ExpertSeedPolicy::Identity, None, || {
            Ok(load_fused_w13_experts_layer(
                loader,
                layer_prefix,
                l,
                num_experts,
                moe_inter,
                hidden,
            )?)
        })?;
    Ok((quant, experts))
}

fn probe_layer_qrgs_and_rel(
    loader: &SafetensorsLoader,
    cfg: &ModelConfig,
    lp: &str,
) -> Result<(usize, usize, i32, i32), EngineError> {
    let qrgs_rows = tensor_rows(loader, &format!("{lp}.attn.wq_du.weight"))?
        + tensor_rows(loader, &format!("{lp}.attn.wr_du.weight"))?
        + tensor_rows(loader, &format!("{lp}.attn.gate_attn.weight"))?
        + align_up(
            tensor_rows(loader, &format!("{lp}.attn.attn_sink_proj.weight"))?,
            W4A16G128Spec::TILE_N,
        );
    let (_, _, rel_info) = loader.tensor_info(&format!("{lp}.attn.rel_logits_proj.proj"))?;
    let (rel_r, rel_c) = (
        rel_info.shape.first().copied().unwrap_or(0),
        rel_info.shape.get(1).copied().unwrap_or(0),
    );
    let d_rel_proj = if rel_r == cfg.num_attention_heads as usize {
        0
    } else {
        rel_r as i32
    };
    Ok((qrgs_rows, rel_r * rel_c, rel_c as i32, d_rel_proj))
}

fn load_inkling_layer_pass(
    p: &mut WeightPass<'_>,
    loader: &SafetensorsLoader,
    cfg: &ModelConfig,
    (llm_prefix, layer_prefix): (&str, &str),
    (l, attnres_block_size): (usize, usize),
    max_qrgs_rows: &mut usize,
) -> Result<InklingLayerWeights, EngineError> {
    let lp = format!("{llm_prefix}.layers.{l}");
    let is_global = attnres_block_size > 0 && (l + 1).is_multiple_of(attnres_block_size);
    let (hidden, kv_dim, q_dim) = (
        cfg.hidden_size as usize,
        cfg.kv_dim() as usize,
        cfg.q_dim() as usize,
    );
    let num_experts = cfg.moe.num_experts as usize;
    let (qrgs_rows, rel_numel, rel_buckets, d_rel_proj) =
        probe_layer_qrgs_and_rel(loader, cfg, &lp)?;
    *max_qrgs_rows = (*max_qrgs_rows).max(qrgs_rows);
    let attnres_q = if l > 0 {
        load_f32_auto(
            p,
            loader,
            &format!("{llm_prefix}.attn_res.attn_queries.{}", l - 1),
        )?
    } else {
        DevSlice::null()
    };
    let mlp_query = load_f32_auto(p, loader, &format!("{llm_prefix}.attn_res.mlp_queries.{l}"))?;
    let r = &cfg.residual;
    let ctrl = if l >= r.loop_start_layer as usize && l < r.loop_end_layer as usize {
        load_controllers_pass(p, loader, &lp)?
    } else {
        [DevSlice::null(); 3]
    };

    p.with_prefix(&lp, |p| {
        let in_norms = if is_global {
            [
                p.f32("q_input_norm.weight", hidden)?,
                p.f32("k_input_norm.weight", hidden)?,
                p.f32("v_input_norm.weight", hidden)?,
            ]
        } else {
            [
                p.f32("attn_norm.weight", hidden)?,
                DevSlice::null(),
                DevSlice::null(),
            ]
        };
        let qkv = p.custom_packed(WeightQuant::W4A16G128, qrgs_rows, hidden, || {
            load_fused_qrgs(loader, &lp, qrgs_rows)
        })?;
        let wk = load_w4_linear(p, loader, &lp, "attn.wk_dv", kv_dim, hidden)?;
        let wv = load_w4_linear(p, loader, &lp, "attn.wv_dv", kv_dim, hidden)?;
        let q_clip_scale = load_f32_auto(p, loader, "attn.q_l2_clip.scale")?;
        let rel_clip_scale = load_f32_auto(p, loader, "attn.rel_l2_clip.scale")?;
        let rel_bias = p.f16("attn.rel_logits_proj.proj", rel_numel)?;
        let sconv = load_layer_sconv(p, loader, &lp, is_global, (hidden, kv_dim))?;
        let o_proj = load_w4_linear(p, loader, &lp, "attn.wo_ud", hidden, q_dim)?;
        let mlp_norm = p.f32("mlp_norm.weight", hidden)?;
        let router_w = p.f16("mlp.gate.weight", num_experts * hidden)?;
        let router_bias = p.f32("mlp.gate.bias", num_experts)?;
        let (experts_quant, experts) = load_layer_experts(p, loader, cfg, (layer_prefix, &lp, l))?;
        Ok(InklingLayerWeights {
            in_norms,
            sconv,
            qkv,
            wk,
            wv,
            q_clip_scale,
            rel_clip_scale,
            rel_bias,
            rel_buckets,
            d_rel_proj,
            o_proj,
            mlp_norm,
            router_w,
            router_bias,
            experts_quant,
            experts,
            attnres_q,
            mlp_query,
            ctrl,
        })
    })
}

fn init_identity_slot_table(
    ctx: &L0Context,
    list: &mut ImmediateList,
    workspace_arena: &mut DeviceArena,
    dst: DevSlice,
    num_experts: usize,
) -> Result<(), EngineError> {
    let id_slots: Vec<i16> = (0..num_experts as i16).collect();
    let id_bytes: &[u8] = cast_slice(&id_slots);
    let mut stg = PinnedHostBuffer::alloc_aligned(ctx, id_bytes.len())?;
    stg.write_bytes(id_bytes)?;
    dst.copy_h2d(workspace_arena, list, &stg, 0, id_bytes.len(), None, &[])?;
    list.synchronize()?;
    Ok(())
}

fn load_controllers_pass(
    p: &mut WeightPass<'_>,
    loader: &SafetensorsLoader,
    lp: &str,
) -> Result<[DevSlice; 3], EngineError> {
    let specs = [
        ("down_weight", false),
        ("forget_weight", true),
        ("gain_weight", true),
    ];
    let mut out = [DevSlice::null(); 3];
    for (slot, (suffix, transpose)) in out.iter_mut().zip(specs) {
        let mut elems = 0usize;
        for s in ["attn", "k", "v", "mlp"] {
            elems += tensor_numel(loader, &format!("{lp}.controllers.{s}.{suffix}"))?;
        }
        let alloc = p.step_alloc(elems * 2)?;
        if p.is_upload() {
            let mut buf = Vec::with_capacity(elems);
            for s in ["attn", "k", "v", "mlp"] {
                let (sh, v) = loader.load_f32(&format!("{lp}.controllers.{s}.{suffix}"))?;
                let src = if transpose {
                    transpose_2d(&v, sh[0], sh[1])
                } else {
                    v
                };
                buf.extend(src.into_iter().map(|x| f16::from_f32(x).to_bits()));
            }
            *slot = p.upload_alloc(alloc, cast_slice(&buf))?;
        }
    }
    Ok(out)
}

fn load_inkling_lm_head(
    loader: &SafetensorsLoader,
    lm_key: &str,
    lm_prefix: &str,
    lm_is_nvfp4: bool,
    active_vocab: usize,
) -> Result<PackedLinear, EngineError> {
    if lm_is_nvfp4 {
        return Ok(load_quantized_linear(
            loader,
            lm_prefix,
            TensorDType::W4A16G128,
        )?);
    }
    let (_, _, lm_info) = loader.tensor_info(lm_key)?;
    if lm_info.dtype == "BF16" && lm_info.shape.len() == 2 {
        let (lm_rows_disk, lm_cols) = (lm_info.shape[0], lm_info.shape[1]);
        let (lm_rows, raw_bf16) = if active_vocab < lm_rows_disk {
            let keep = INKLING_UNPADDED_VOCAB.min(lm_rows_disk);
            let mut buf = vec![0u8; active_vocab * lm_cols * 2];
            loader.read_tensor_range(lm_key, 0, &mut buf[..keep * lm_cols * 2])?;
            (active_vocab, buf)
        } else {
            (lm_rows_disk, loader.load_raw_bytes(lm_key)?.1)
        };
        let (qw, sc) = quantize_pack_w4a16_g128_bf16(&raw_bf16, lm_rows, lm_cols)?;
        Ok(PackedLinear::W4a16 {
            rows: lm_rows,
            cols: lm_cols,
            qw,
            sc,
        })
    } else {
        let (lm_sh, mut lm_f32) = load_quantized_f32(loader, lm_key)?;
        let (mut lm_rows, lm_cols) = (lm_sh[0], lm_sh[1]);
        if active_vocab < lm_rows {
            let keep = INKLING_UNPADDED_VOCAB.min(lm_rows);
            lm_f32.truncate(keep * lm_cols);
            lm_f32.resize(active_vocab * lm_cols, 0.0);
            lm_rows = active_vocab;
        }
        Ok(pack_f32_linear(
            &lm_f32,
            lm_rows,
            lm_cols,
            TensorDType::W4A16G128,
        )?)
    }
}

fn load_fused_qrgs(
    loader: &SafetensorsLoader,
    p: &str,
    qrgs_rows: usize,
) -> Result<PackedLinear, EngineError> {
    let keys = [
        format!("{p}.attn.wq_du.weight"),
        format!("{p}.attn.wr_du.weight"),
        format!("{p}.attn.gate_attn.weight"),
        format!("{p}.attn.attn_sink_proj.weight"),
    ];
    let all_bf16 = keys.iter().all(|k| {
        loader
            .tensor_info(k)
            .is_ok_and(|(_, _, info)| info.dtype == "BF16")
    });
    if all_bf16 {
        let (wq_info, wq_b) = loader.load_raw_bytes(&keys[0])?;
        let (_, wr_b) = loader.load_raw_bytes(&keys[1])?;
        let (_, wg_b) = loader.load_raw_bytes(&keys[2])?;
        let (ws_info, ws_b) = loader.load_raw_bytes(&keys[3])?;
        let cols = wq_info.shape[1];
        let sink_padded = align_up(ws_info.shape[0], W4A16G128Spec::TILE_N);
        let mut raw = Vec::with_capacity(qrgs_rows * cols * 2);
        for slice in [&wq_b, &wr_b, &wg_b, &ws_b] {
            raw.extend_from_slice(slice);
        }
        raw.resize(raw.len() + (sink_padded - ws_info.shape[0]) * cols * 2, 0);
        let (qw, sc) = quantize_pack_w4a16_g128_bf16(&raw, qrgs_rows, cols)?;
        Ok(PackedLinear::W4a16 {
            rows: qrgs_rows,
            cols,
            qw,
            sc,
        })
    } else {
        let (wq_sh, wq) = load_quantized_f32(loader, &keys[0])?;
        let (_, wr) = load_quantized_f32(loader, &keys[1])?;
        let (_, wg) = load_quantized_f32(loader, &keys[2])?;
        let (ws_sh, mut wsink) = load_quantized_f32(loader, &keys[3])?;
        wsink.resize(align_up(ws_sh[0], W4A16G128Spec::TILE_N) * ws_sh[1], 0.0);
        let mut wqrgs = Vec::with_capacity(qrgs_rows * wq_sh[1]);
        for slice in [&wq, &wr, &wg, &wsink] {
            wqrgs.extend_from_slice(slice);
        }
        Ok(pack_f32_linear(
            &wqrgs,
            qrgs_rows,
            wq_sh[1],
            TensorDType::W4A16G128,
        )?)
    }
}

const fn align_up(n: usize, align: usize) -> usize {
    n.div_ceil(align) * align
}

fn load_f32_auto(
    p: &mut WeightPass<'_>,
    loader: &SafetensorsLoader,
    rel: &str,
) -> Result<DevSlice, EngineError> {
    let key = p.key(rel);
    p.f32(rel, tensor_numel(loader, &key)?)
}

fn tensor_numel(loader: &SafetensorsLoader, key: &str) -> Result<usize, EngineError> {
    Ok(loader.tensor_info(key)?.2.numel())
}

fn tensor_rows(loader: &SafetensorsLoader, key: &str) -> Result<usize, EngineError> {
    loader
        .tensor_info(key)?
        .2
        .shape
        .first()
        .copied()
        .ok_or_else(|| EngineError::Runtime(format!("tensor {key} has empty shape")))
}

fn flip_transpose_sconv4(raw: &[f32], channels: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; 4 * channels];
    for c in 0..channels {
        for t in 0..4 {
            out[t * channels + c] = raw[c * 4 + (3 - t)];
        }
    }
    out
}

fn transpose_2d(src: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            out[c * rows + r] = src[r * cols + c];
        }
    }
    out
}
