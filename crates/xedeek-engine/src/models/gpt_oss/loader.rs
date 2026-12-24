//! Direct [`CheckpointSource`] 2-pass [`ModelPlan`]-driven loader for `GptOssMoe` (`MXFP4_G32`).

use std::path::Path;
use std::time::Instant;

use bytemuck::cast_slice;
use xedeek_core::arch::EngineRoute;
use xedeek_core::rope::build_rope_cos_sin_f16_with_freqs;
use xedeek_core::{ModelConfig, TensorDType};
use xedeek_hf::CheckpointSource;
use xedeek_l0::{
    DeviceArena, DeviceBuffer, ImmediateList, KernelCatalog, KernelUnit, L0Context, L0Runtime,
    PinnedHostBuffer,
};

use crate::arena_upload::{run_two_pass, ArenaLayout, ArenaPlanner, WeightPass};
use crate::causal_target::{upload_buf, upload_bytes_arena, DevSlice, ExpertByteLens, ExpertQuant};
use crate::linear_dispatch::WeightQuant;
use crate::lm_head::LmHeadDevice;
use crate::models::loader::open_routed_checkpoint;
use crate::moe::{alloc_hot_experts, HotExpertSlices};
use crate::EngineError;

use super::{
    gpt_oss_layer_window, gpt_oss_ws_spec, GptOssAttnWindow, GptOssKvLayerSlices,
    GptOssKvLayerSpec, GptOssLayer, GptOssLoadOptions, GptOssTarget, GptOssWsSlices,
    GPT_OSS_HEAD_DIM, GPT_OSS_KV_PAGE_TOKENS, GPT_OSS_PREFILL_CHUNK_M,
};

fn load_layer_mxfp4_experts(
    p: &mut WeightPass<'_>,
    source: &CheckpointSource,
    layer_prefix: &str,
    l: usize,
    cfg: &ModelConfig,
    lens: ExpertByteLens,
) -> Result<(HotExpertSlices, DevSlice, DevSlice), EngineError> {
    let (ne, inter, h) = (
        cfg.num_experts as usize,
        cfg.moe_intermediate_size as usize,
        cfg.hidden_size as usize,
    );
    let lp = format!("{layer_prefix}{l}.mlp.experts");
    let hot = alloc_hot_experts(p, ne, lens, (ExpertQuant::Mxfp4G32, ExpertQuant::Mxfp4G32))?;
    let a_gu_b =
        p.step_alloc(usize::from(source.has(&format!("{lp}.gate_up_proj_bias"))) * ne * inter * 4)?;
    let a_dn_b =
        p.step_alloc(usize::from(source.has(&format!("{lp}.down_proj_bias"))) * ne * h * 2)?;
    if !p.is_upload() {
        return Ok((hot, DevSlice::null(), DevSlice::null()));
    }
    let ex = source.load_mxfp4_experts_layer(layer_prefix, l, ne, inter, h)?;
    p.upload_with(|arena, list, ring| {
        for (dst, data) in [
            (hot.gu_qw, cast_slice(&ex.gu_qw)),
            (hot.gu_sc, ex.gu_sc.as_slice()),
            (hot.dn_qw, cast_slice(&ex.dn_qw)),
            (hot.dn_sc, ex.dn_sc.as_slice()),
        ] {
            upload_bytes_arena(arena, list, ring, dst, data)?;
        }
        Ok(())
    })?;
    let gu_bias = ex
        .gu_bias_f16
        .as_deref()
        .map(|b| p.upload_alloc(a_gu_b, b))
        .transpose()?
        .unwrap_or_default();
    let dn_bias = ex
        .dn_bias_f16
        .as_deref()
        .map(|b| p.upload_alloc(a_dn_b, b))
        .transpose()?
        .unwrap_or_default();
    Ok((hot, gu_bias, dn_bias))
}

fn load_gpt_oss_layer_pass(
    p: &mut WeightPass<'_>,
    source: &CheckpointSource,
    cfg: &ModelConfig,
    layer_prefix: &str,
    (l, window, kv): (usize, GptOssAttnWindow, GptOssKvLayerSlices),
    (pad_k, lens): (usize, ExpertByteLens),
) -> Result<GptOssLayer, EngineError> {
    let (h, q_dim, qkv_dim, n_heads, ne) = (
        cfg.hidden_size as usize,
        cfg.q_dim() as usize,
        cfg.qkv_dim() as usize,
        cfg.num_attention_heads as usize,
        cfg.num_experts as usize,
    );
    let lp = format!("{layer_prefix}{l}");
    let (qp, kp, vp) = (
        format!("{lp}.self_attn.q_proj"),
        format!("{lp}.self_attn.k_proj"),
        format!("{lp}.self_attn.v_proj"),
    );
    let has_qkv_b = [&qp, &kp, &vp]
        .iter()
        .any(|k| source.has(&format!("{k}.bias")));
    let has = |rel: &str| source.has(&format!("{lp}.{rel}"));
    p.with_prefix(&lp, |p| {
        let mut layer = GptOssLayer {
            input_ln: p.norm("input_layernorm.weight", false, h)?,
            post_ln: p.norm("post_attention_layernorm.weight", false, h)?,
            qkv: p.custom_packed(WeightQuant::Q8G128, qkv_dim, pad_k, || {
                Ok(source.load_fused_qkv_q8_padded_k(&qp, &kp, &vp, pad_k)?)
            })?,
            qkv_bias: p.custom_bytes(usize::from(has_qkv_b) * qkv_dim * 2, || {
                Ok(source
                    .load_fused_qkv_bias_f16(&qp, &kp, &vp)?
                    .unwrap_or_default())
            })?,
            o_proj: p.custom_packed(WeightQuant::Q8G128, h, q_dim, || {
                Ok(source.load_linear_q8_padded_k(&format!("{lp}.self_attn.o_proj"), q_dim)?)
            })?,
            o_bias: p.f16_if(has("self_attn.o_proj.bias"), "self_attn.o_proj.bias", h)?,
            sinks: p.f32_if(has("self_attn.sinks"), "self_attn.sinks", n_heads)?,
            router_w: p.f16("mlp.router.weight", ne * h)?,
            router_bias: p.f16_if(has("mlp.router.bias"), "mlp.router.bias", ne)?,
            experts: HotExpertSlices::default(),
            experts_gu_bias: DevSlice::null(),
            experts_dn_bias: DevSlice::null(),
            window,
            kv,
        };
        (layer.experts, layer.experts_gu_bias, layer.experts_dn_bias) =
            load_layer_mxfp4_experts(p, source, layer_prefix, l, cfg, lens)?;
        Ok(layer)
    })
}

fn alloc_gpt_oss_workspace(
    ctx: &L0Context,
    list: &mut ImmediateList,
    cfg: &ModelConfig,
    (max_ctx, prefill_chunk_m, pad_k, full_pages): (usize, usize, usize, usize),
) -> Result<
    (
        DeviceArena,
        GptOssWsSlices,
        [DeviceBuffer; 4],
        PinnedHostBuffer,
    ),
    EngineError,
> {
    let (rope_cos, rope_sin) = build_rope_cos_sin_f16_with_freqs(
        max_ctx,
        GPT_OSS_HEAD_DIM,
        cfg.rope_theta,
        cfg.rope_yarn,
        cfg.rope_llama3,
        cfg.rope_freqs.as_deref(),
    )?;
    let page_table: Vec<i32> = (0..full_pages as i32).collect();
    let slot_table: Vec<i16> = (0..cfg.num_experts as i16).collect();
    let (mut ws_arena, ws) = GptOssWsSlices::allocate(
        ctx,
        DeviceArena::new(),
        gpt_oss_ws_spec(cfg, pad_k, prefill_chunk_m),
    )?;
    let pad_bytes = pad_k * 2;
    let mut h_embed_stage = PinnedHostBuffer::alloc_aligned(
        ctx,
        (prefill_chunk_m * cfg.hidden_size as usize * 2).max(pad_bytes),
    )?;
    // Zero-initialize `d_norm_pad_m1` once so its `[hidden..pad_k]` tail stays permanently zero.
    h_embed_stage.as_bytes_mut()[..pad_bytes].fill(0);
    ws.d_norm_pad_m1
        .copy_h2d(&mut ws_arena, list, &h_embed_stage, 0, pad_bytes, None, &[])?;
    list.synchronize()?;
    let static_bufs = [
        upload_buf(ctx, list, cast_slice(&rope_cos))?,
        upload_buf(ctx, list, cast_slice(&rope_sin))?,
        upload_buf(ctx, list, cast_slice(&page_table))?,
        upload_buf(ctx, list, cast_slice(&slot_table))?,
    ];
    Ok((ws_arena, ws, static_bufs, h_embed_stage))
}

fn alloc_and_upload_gpt_oss(
    ctx: &L0Context,
    list: &mut ImmediateList,
    source: &CheckpointSource,
    cfg: &ModelConfig,
    lp: &str,
    (windows, pad_k, full_pages, swa_pages): (&[GptOssAttnWindow], usize, usize, usize),
) -> Result<(DeviceArena, DeviceArena, DevSlice, Vec<GptOssLayer>), EngineError> {
    let (h, inter, n_kv) = (
        cfg.hidden_size as usize,
        cfg.moe_intermediate_size as usize,
        cfg.num_key_value_heads as usize,
    );
    let mut kv_p = ArenaPlanner::default_arena();
    let kv_plans = windows
        .iter()
        .map(|&w| {
            let pages = if matches!(w, GptOssAttnWindow::Sliding { .. }) {
                swa_pages
            } else {
                full_pages
            };
            let sc = pages * n_kv * GPT_OSS_KV_PAGE_TOKENS;
            let (d, s) = (sc * GPT_OSS_HEAD_DIM, sc * 2);
            kv_p.reserve_layout::<GptOssKvLayerSlices>(GptOssKvLayerSpec {
                k_pages: d,
                k_scales: s,
                v_pages: d,
                v_scales: s,
            })
        })
        .collect::<Result<Vec<_>, _>>()?;
    let kv_mat = kv_p.materialize(ctx)?;
    let kv_layers = kv_mat.resolve_vec::<GptOssKvLayerSlices>(kv_plans)?;
    let lens = ExpertByteLens::compute(ExpertQuant::Mxfp4G32, ExpertQuant::Mxfp4G32, h, inter);
    let model_pfx = lp.strip_suffix("layers.").unwrap_or("model.");
    let tp = run_two_pass(ctx, list, DeviceArena::new(), Some(source), (1, 1), |p| {
        let final_norm = p.norm(&format!("{model_pfx}norm.weight"), false, h)?;
        let layers = windows
            .iter()
            .zip(&kv_layers)
            .enumerate()
            .map(|(l, (&w, &kv))| {
                load_gpt_oss_layer_pass(p, source, cfg, lp, (l, w, kv), (pad_k, lens))
            })
            .collect::<Result<Vec<_>, _>>()?;
        Ok((final_norm, layers))
    })?;
    Ok((tp.arena, kv_mat.into_arena(), tp.value.0, tp.value.1))
}

impl GptOssTarget {
    /// Loads a `GptOssMoe` (`MXFP4_G32`) HuggingFace Safetensors directory 100% into VRAM.
    pub fn load(hf_dir: &Path, opts: &GptOssLoadOptions) -> Result<Self, EngineError> {
        let t0 = Instant::now();
        let (manifest, source, plan, model_name) =
            open_routed_checkpoint(hf_dir, EngineRoute::GptOssSpecialized, "gpt-oss-20b")?;
        let cfg = manifest.config;
        if cfg.head_dim as usize != GPT_OSS_HEAD_DIM {
            return Err(EngineError::Runtime(format!(
                "GptOssRunner requires head_dim={GPT_OSS_HEAD_DIM} (got {})",
                cfg.head_dim
            )));
        }
        let pad_k = (cfg.hidden_size as usize).next_multiple_of(128);
        let max_ctx = opts.max_ctx.clamp(1, cfg.max_position_embeddings as usize);
        let prefill_chunk_m = opts.prefill_chunk_m.clamp(1, GPT_OSS_PREFILL_CHUNK_M);
        let full_pages = max_ctx.div_ceil(GPT_OSS_KV_PAGE_TOKENS).max(1);
        let swa_pages = (cfg.swa_window_size as usize + prefill_chunk_m.max(512))
            .div_ceil(GPT_OSS_KV_PAGE_TOKENS)
            .max(1);
        let swa_ring_cap = (swa_pages * GPT_OSS_KV_PAGE_TOKENS) as i32;
        let windows: Vec<_> = plan
            .layers
            .iter()
            .map(|lp| gpt_oss_layer_window(lp, swa_ring_cap))
            .collect::<Result<_, _>>()?;

        let ctx = L0Context::new()?;
        let mut runtime = L0Runtime::new(ctx.clone());
        let catalog = KernelCatalog::load_units_from_dir(
            &ctx,
            &opts.kernels_dir,
            &[
                KernelUnit::NormsRope,
                KernelUnit::EmbedSample,
                KernelUnit::MoeW4a16,
                KernelUnit::Dflash2,
                KernelUnit::Mxfp4,
                KernelUnit::Gqa64Sink,
            ],
        )?;
        let (_, embed_tokens_f16) = source.load_embed_tokens_f16()?;
        let lm_packed = source.load_lm_head(
            cfg.tie_word_embeddings,
            TensorDType::Q8_0,
            (1, 1),
            Some(pad_k),
        )?;
        let lm_head = LmHeadDevice::load_from_packed_with_active_vocab(
            &ctx,
            runtime.compute()?,
            &lm_packed,
            (cfg.active_lm_head_vocab as usize).min(lm_packed.rows()),
            1,
        )?;
        let (weight_arena, kv_arena, final_norm, layers) = alloc_and_upload_gpt_oss(
            &ctx,
            runtime.compute()?,
            &source,
            &cfg,
            &manifest.layer_prefix,
            (&windows, pad_k, full_pages, swa_pages),
        )?;
        let (ws_arena, ws, static_bufs, h_embed_stage) = alloc_gpt_oss_workspace(
            &ctx,
            runtime.compute()?,
            &cfg,
            (max_ctx, prefill_chunk_m, pad_k, full_pages),
        )?;
        let static_bytes: usize = static_bufs.iter().map(DeviceBuffer::len).sum();
        let vram_used_bytes = (weight_arena.total_allocated_bytes()
            + kv_arena.total_allocated_bytes()
            + ws_arena.total_allocated_bytes()
            + static_bytes) as u64
            + lm_head.vram_bytes();

        Ok(Self {
            model_name,
            cfg,
            runtime,
            catalog,
            embed_tokens_f16,
            max_ctx,
            prefill_chunk_m,
            pad_k,
            weight_arena,
            kv_arena,
            ws_arena,
            final_norm,
            lm_head,
            layers,
            ws,
            static_bufs,
            h_embed_stage,
            vram_used_bytes,
            load_ms: t0.elapsed().as_secs_f64() * 1000.0,
            swa_ring_cap: swa_ring_cap as usize,
            cached_tokens: Vec::new(),
            kv_high_water: 0,
        })
    }
}
