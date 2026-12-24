//! Direct [`CheckpointSource`] (HuggingFace Safetensors & GGUF) 2-pass loader for
//! 100%-VRAM-resident `GptOssMoe` (`MXFP4_G32`).

use std::path::Path;
use std::time::Instant;

use bytemuck::cast_slice;
use xedeek_core::quant::mxfp4::Mxfp4G32Spec;
use xedeek_core::rope::build_rope_cos_sin_f16_with_freqs;
use xedeek_core::{ModelConfig, ModelFamily, TensorDType};
use xedeek_hf::{inspect_model_path, CheckpointSource};
use xedeek_l0::{
    DeviceArena, ImmediateList, KernelCatalog, KernelUnit, L0Context, L0Runtime, PinnedHostBuffer,
};

use crate::arena_upload::{run_two_pass, WeightPass};
use crate::causal_target::{upload_buf, DevSlice};
use crate::flash_next::moe_packs::{MAX_ROUTED_EXPERTS_CAP, PREFILL_META_GROUP_STRIDE};
use crate::flash_next::prefill::moe::resident_prefill_max_groups;
use crate::linear_dispatch::WeightQuant;
use crate::lm_head::LmHeadDevice;
use crate::workspace_layout::{define_arena_workspace, ArenaLayout, ArenaPlanner};
use crate::EngineError;

use super::state::{
    GptOssAttnWindow, GptOssLayer, GptOssLoadOptions, GptOssTarget, GptOssWorkspace,
    GPT_OSS_HEAD_DIM, GPT_OSS_KV_PAGE_TOKENS, GPT_OSS_PREFILL_CHUNK_M,
};

define_arena_workspace! {
    /// Per-layer paged Q8_0 KV cache slices inside `kv_arena`.
    struct GptOssKvLayerSlices {
        spec: GptOssKvLayerSpec,
        plan: GptOssKvLayerPlan,
        fields: {
            k_pages,
            k_scales,
            v_pages,
            v_scales,
        }
    }
}

define_arena_workspace! {
    /// Named GPU scratch slices for [`GptOssWorkspace`] (exact reservation order).
    struct GptOssWsSlices {
        spec: GptOssWsSpec,
        plan: GptOssWsPlan,
        fields: {
            d_residual,
            d_norm,
            d_norm_pad,
            d_qkv,
            d_q_rot,
            d_attn_out,
            d_router_ids,
            d_router_wts,
            d_moe_mid,
            d_pair_out,
            d_grp_slots,
            d_grp_cnt,
            d_grp_tok_ids,
            d_grp_pair_ids,
            d_grp_wts,
            d_tok_cnt,
            d_tok_pair_ids,
        }
    }
}

struct GptOssLoadDims {
    n_layers: usize,
    hidden: usize,
    inter: usize,
    n_heads: usize,
    n_kv: usize,
    q_dim: usize,
    qkv_dim: usize,
    num_experts: usize,
    top_k: usize,
    pad_k: usize,
    max_ctx: usize,
    prefill_chunk_m: usize,
    full_pages: usize,
    swa_window: usize,
    swa_pages: usize,
    swa_ring_cap: i32,
    gu_qw_bytes: usize,
    gu_sc_bytes: usize,
    gu_bias_bytes: usize,
    dn_qw_bytes: usize,
    dn_sc_bytes: usize,
    dn_bias_bytes: usize,
}

impl GptOssLoadDims {
    fn from_config(cfg: &ModelConfig, opts: &GptOssLoadOptions) -> Self {
        let hidden = cfg.hidden_size as usize;
        let inter = cfg.moe_intermediate_size as usize;
        let n_heads = cfg.num_attention_heads as usize;
        let n_kv = cfg.num_key_value_heads as usize;
        let q_dim = n_heads * GPT_OSS_HEAD_DIM;
        let kv_dim = n_kv * GPT_OSS_HEAD_DIM;
        let num_experts = cfg.num_experts as usize;
        let max_ctx = opts.max_ctx.clamp(1, cfg.max_position_embeddings as usize);
        let prefill_chunk_m = opts.prefill_chunk_m.clamp(1, GPT_OSS_PREFILL_CHUNK_M);
        let full_pages = max_ctx.div_ceil(GPT_OSS_KV_PAGE_TOKENS).max(1);
        let swa_window = cfg.swa_window_size as usize;
        let swa_pages = (swa_window + prefill_chunk_m.max(512))
            .div_ceil(GPT_OSS_KV_PAGE_TOKENS)
            .max(1);
        Self {
            n_layers: cfg.num_hidden_layers as usize,
            hidden,
            inter,
            n_heads,
            n_kv,
            q_dim,
            qkv_dim: q_dim + 2 * kv_dim,
            num_experts,
            top_k: cfg.num_experts_per_tok as usize,
            pad_k: hidden.next_multiple_of(128),
            max_ctx,
            prefill_chunk_m,
            full_pages,
            swa_window,
            swa_pages,
            swa_ring_cap: (swa_pages * GPT_OSS_KV_PAGE_TOKENS) as i32,
            gu_qw_bytes: num_experts * Mxfp4G32Spec::qweight_u32_count(2 * inter, hidden) * 4,
            gu_sc_bytes: num_experts * Mxfp4G32Spec::scale_u8_count(2 * inter, hidden),
            gu_bias_bytes: num_experts * (2 * inter) * 2,
            dn_qw_bytes: num_experts * Mxfp4G32Spec::qweight_u32_count(hidden, inter) * 4,
            dn_sc_bytes: num_experts * Mxfp4G32Spec::scale_u8_count(hidden, inter),
            dn_bias_bytes: num_experts * hidden * 2,
        }
    }
}

fn alloc_gpt_oss_kv_arena(
    ctx: &L0Context,
    cfg: &ModelConfig,
    dims: &GptOssLoadDims,
) -> Result<(DeviceArena, Vec<GptOssKvLayerSlices>), EngineError> {
    let mut planner = ArenaPlanner::default_arena();
    let mut plans = Vec::with_capacity(dims.n_layers);
    for l in 0..dims.n_layers {
        let pages = if cfg.is_swa_layer(l as u32) {
            dims.swa_pages
        } else {
            dims.full_pages
        };
        let scale_elems = pages * dims.n_kv * GPT_OSS_KV_PAGE_TOKENS;
        let (data_b, scale_b) = (scale_elems * GPT_OSS_HEAD_DIM, scale_elems * 2);
        plans.push(
            planner.reserve_layout::<GptOssKvLayerSlices>(GptOssKvLayerSpec {
                k_pages: data_b,
                k_scales: scale_b,
                v_pages: data_b,
                v_scales: scale_b,
            })?,
        );
    }
    let materialized = planner.materialize(ctx)?;
    let layers = materialized.resolve_vec::<GptOssKvLayerSlices>(plans)?;
    Ok((materialized.into_arena(), layers))
}

struct Mxfp4ExpertSlices {
    gu_qw: DevSlice,
    gu_sc: DevSlice,
    gu_bias: DevSlice,
    dn_qw: DevSlice,
    dn_sc: DevSlice,
    dn_bias: DevSlice,
}

fn load_layer_mxfp4_experts(
    p: &mut WeightPass<'_>,
    source: &CheckpointSource,
    layer_prefix: &str,
    l: usize,
    dims: &GptOssLoadDims,
) -> Result<Mxfp4ExpertSlices, EngineError> {
    let lp = format!("{layer_prefix}{l}");
    let a_gu_qw = p.step_alloc(dims.gu_qw_bytes)?;
    let a_gu_sc = p.step_alloc(dims.gu_sc_bytes)?;
    let a_gu_b = p.step_alloc(
        if source.has(&format!("{lp}.mlp.experts.gate_up_proj_bias")) {
            dims.gu_bias_bytes
        } else {
            0
        },
    )?;
    let a_dn_qw = p.step_alloc(dims.dn_qw_bytes)?;
    let a_dn_sc = p.step_alloc(dims.dn_sc_bytes)?;
    let a_dn_b = p.step_alloc(if source.has(&format!("{lp}.mlp.experts.down_proj_bias")) {
        dims.dn_bias_bytes
    } else {
        0
    })?;
    if !p.is_upload() {
        return Ok(Mxfp4ExpertSlices {
            gu_qw: DevSlice::null(),
            gu_sc: DevSlice::null(),
            gu_bias: DevSlice::null(),
            dn_qw: DevSlice::null(),
            dn_sc: DevSlice::null(),
            dn_bias: DevSlice::null(),
        });
    }
    let ex = source.load_mxfp4_experts_layer(
        layer_prefix,
        l,
        dims.num_experts,
        dims.inter,
        dims.hidden,
    )?;
    Ok(Mxfp4ExpertSlices {
        gu_qw: p.upload_alloc(a_gu_qw, cast_slice(&ex.gu_qw))?,
        gu_sc: p.upload_alloc(a_gu_sc, &ex.gu_sc)?,
        gu_bias: ex
            .gu_bias_f16
            .as_deref()
            .map(|b| p.upload_alloc(a_gu_b, b))
            .transpose()?
            .unwrap_or_else(DevSlice::null),
        dn_qw: p.upload_alloc(a_dn_qw, cast_slice(&ex.dn_qw))?,
        dn_sc: p.upload_alloc(a_dn_sc, &ex.dn_sc)?,
        dn_bias: ex
            .dn_bias_f16
            .as_deref()
            .map(|b| p.upload_alloc(a_dn_b, b))
            .transpose()?
            .unwrap_or_else(DevSlice::null),
    })
}

fn load_gpt_oss_layer_pass(
    p: &mut WeightPass<'_>,
    source: &CheckpointSource,
    cfg: &ModelConfig,
    layer_prefix: &str,
    l: usize,
    kv: GptOssKvLayerSlices,
    dims: &GptOssLoadDims,
) -> Result<GptOssLayer, EngineError> {
    let lp = format!("{layer_prefix}{l}");
    let input_ln = p.norm(&format!("{lp}.input_layernorm.weight"), false, dims.hidden)?;
    let post_ln = p.norm(
        &format!("{lp}.post_attention_layernorm.weight"),
        false,
        dims.hidden,
    )?;
    let (qp, kp, vp) = (
        format!("{lp}.self_attn.q_proj"),
        format!("{lp}.self_attn.k_proj"),
        format!("{lp}.self_attn.v_proj"),
    );
    let qkv = p.custom_packed(WeightQuant::Q8G128, dims.qkv_dim, dims.pad_k, || {
        Ok(source.load_fused_qkv_q8_padded_k(&qp, &kp, &vp, dims.pad_k)?)
    })?;
    let has_qkv_b = source.has(&format!("{qp}.bias"))
        || source.has(&format!("{kp}.bias"))
        || source.has(&format!("{vp}.bias"));
    let qkv_bias = p.custom_bytes(if has_qkv_b { dims.qkv_dim * 2 } else { 0 }, || {
        Ok(source
            .load_fused_qkv_bias_f16(&qp, &kp, &vp)?
            .unwrap_or_default())
    })?;
    let o_key = format!("{lp}.self_attn.o_proj");
    let o_proj = p.custom_packed(WeightQuant::Q8G128, dims.hidden, dims.q_dim, || {
        Ok(source.load_linear_q8_padded_k(&o_key, dims.q_dim)?)
    })?;
    let o_bias = p.f16_if(
        source.has(&format!("{lp}.self_attn.o_proj.bias")),
        &format!("{lp}.self_attn.o_proj.bias"),
        dims.hidden,
    )?;
    let sinks = p.f32_if(
        source.has(&format!("{lp}.self_attn.sinks")),
        &format!("{lp}.self_attn.sinks"),
        dims.n_heads,
    )?;
    let router_w = p.f16(
        &format!("{lp}.mlp.router.weight"),
        dims.num_experts * dims.hidden,
    )?;
    let router_bias = p.f16_if(
        source.has(&format!("{lp}.mlp.router.bias")),
        &format!("{lp}.mlp.router.bias"),
        dims.num_experts,
    )?;
    let ex = load_layer_mxfp4_experts(p, source, layer_prefix, l, dims)?;
    let window = if cfg.is_swa_layer(l as u32) {
        GptOssAttnWindow::Sliding {
            window: dims.swa_window as i32,
            ring_cap: dims.swa_ring_cap,
        }
    } else {
        GptOssAttnWindow::Full
    };
    Ok(GptOssLayer {
        input_ln,
        post_ln,
        qkv,
        qkv_bias,
        o_proj,
        o_bias,
        sinks,
        router_w,
        router_bias,
        experts_gu_qw: ex.gu_qw,
        experts_gu_sc: ex.gu_sc,
        experts_gu_bias: ex.gu_bias,
        experts_dn_qw: ex.dn_qw,
        experts_dn_sc: ex.dn_sc,
        experts_dn_bias: ex.dn_bias,
        window,
        k_pages: kv.k_pages,
        k_scales: kv.k_scales,
        v_pages: kv.v_pages,
        v_scales: kv.v_scales,
    })
}

fn alloc_gpt_oss_workspace(
    ctx: &L0Context,
    list: &mut ImmediateList,
    cfg: &ModelConfig,
    dims: &GptOssLoadDims,
) -> Result<(DeviceArena, GptOssWorkspace), EngineError> {
    let (rope_cos, rope_sin) = build_rope_cos_sin_f16_with_freqs(
        dims.max_ctx,
        GPT_OSS_HEAD_DIM,
        cfg.rope_theta,
        cfg.rope_yarn,
        cfg.rope_llama3,
        cfg.rope_freqs.as_deref(),
    )?;
    let page_table: Vec<i32> = (0..dims.full_pages as i32).collect();
    let slot_table_identity: Vec<i16> = (0..dims.num_experts as i16).collect();
    let zero_pad_m1 = vec![0u8; dims.pad_k * 2];
    let d_rope_cos = upload_buf(ctx, list, cast_slice(&rope_cos))?;
    let d_rope_sin = upload_buf(ctx, list, cast_slice(&rope_sin))?;
    let d_page_table = upload_buf(ctx, list, cast_slice(&page_table))?;
    let d_slot_table_identity = upload_buf(ctx, list, cast_slice(&slot_table_identity))?;
    let d_norm_pad_m1 = upload_buf(ctx, list, &zero_pad_m1)?;

    let max_pairs = dims.prefill_chunk_m * dims.top_k;
    let max_groups =
        resident_prefill_max_groups(dims.prefill_chunk_m, dims.top_k, dims.num_experts).max(1);
    let max_grp_entries = max_groups * PREFILL_META_GROUP_STRIDE;
    let (ws_arena, s) = GptOssWsSlices::allocate(
        ctx,
        DeviceArena::new(),
        GptOssWsSpec {
            d_residual: dims.prefill_chunk_m * dims.hidden * 2,
            d_norm: dims.prefill_chunk_m * dims.hidden * 2,
            d_norm_pad: dims.prefill_chunk_m * dims.pad_k * 2,
            d_qkv: dims.prefill_chunk_m * dims.qkv_dim * 2,
            d_q_rot: dims.prefill_chunk_m * dims.q_dim * 2,
            d_attn_out: dims.prefill_chunk_m * dims.q_dim * 2,
            d_router_ids: max_pairs * 4,
            d_router_wts: max_pairs * 4,
            d_moe_mid: max_pairs * dims.inter * 2,
            d_pair_out: max_pairs * dims.hidden * 2,
            d_grp_slots: max_groups * 4,
            d_grp_cnt: max_groups * 4,
            d_grp_tok_ids: max_grp_entries * 4,
            d_grp_pair_ids: max_grp_entries * 4,
            d_grp_wts: max_grp_entries * 4,
            d_tok_cnt: dims.prefill_chunk_m * 4,
            d_tok_pair_ids: dims.prefill_chunk_m * MAX_ROUTED_EXPERTS_CAP * 4,
        },
    )?;

    let ws = GptOssWorkspace {
        d_rope_cos,
        d_rope_sin,
        d_page_table,
        d_slot_table_identity,
        d_norm_pad_m1,
        d_residual: s.d_residual,
        d_norm: s.d_norm,
        d_norm_pad: s.d_norm_pad,
        d_qkv: s.d_qkv,
        d_q_rot: s.d_q_rot,
        d_attn_out: s.d_attn_out,
        d_router_ids: s.d_router_ids,
        d_router_wts: s.d_router_wts,
        d_moe_mid: s.d_moe_mid,
        d_pair_out: s.d_pair_out,
        d_grp_slots: s.d_grp_slots,
        d_grp_cnt: s.d_grp_cnt,
        d_grp_tok_ids: s.d_grp_tok_ids,
        d_grp_pair_ids: s.d_grp_pair_ids,
        d_grp_wts: s.d_grp_wts,
        d_tok_cnt: s.d_tok_cnt,
        d_tok_pair_ids: s.d_tok_pair_ids,
        h_embed_stage: PinnedHostBuffer::alloc_aligned(
            ctx,
            dims.prefill_chunk_m * dims.hidden * 2,
        )?,
    };
    Ok((ws_arena, ws))
}

fn load_gpt_oss_lm_head(
    ctx: &L0Context,
    list: &mut ImmediateList,
    source: &CheckpointSource,
    cfg: &ModelConfig,
    pad_k: usize,
) -> Result<LmHeadDevice, EngineError> {
    let lm_packed = source.load_lm_head(
        cfg.tie_word_embeddings,
        TensorDType::Q8_0,
        (1, 1),
        Some(pad_k),
    )?;
    let active_vocab = (cfg.active_lm_head_vocab as usize).min(lm_packed.rows());
    LmHeadDevice::load_from_packed_with_active_vocab(ctx, list, &lm_packed, active_vocab, 1)
}

fn compute_gpt_oss_vram_bytes(
    weight_arena: &DeviceArena,
    kv_arena: &DeviceArena,
    ws_arena: &DeviceArena,
    ws: &GptOssWorkspace,
    lm_head: &LmHeadDevice,
) -> u64 {
    (weight_arena.total_allocated_bytes()
        + kv_arena.total_allocated_bytes()
        + ws_arena.total_allocated_bytes()
        + ws.d_rope_cos.len()
        + ws.d_rope_sin.len()
        + ws.d_page_table.len()
        + ws.d_slot_table_identity.len()
        + ws.d_norm_pad_m1.len()) as u64
        + lm_head.vram_bytes()
}

impl GptOssTarget {
    /// Loads a `GptOssMoe` (`MXFP4_G32`) HuggingFace Safetensors directory 100% into VRAM.
    pub fn load(hf_dir: &Path, opts: &GptOssLoadOptions) -> Result<Self, EngineError> {
        let t0 = Instant::now();
        let model_name = hf_dir
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("gpt-oss-20b")
            .to_string();

        let manifest = inspect_model_path(hf_dir)?;
        let source = CheckpointSource::open(hf_dir)?;
        let mut cfg = manifest.config;
        cfg.validate()?;
        if cfg.family != ModelFamily::GptOssMoe || cfg.head_dim as usize != GPT_OSS_HEAD_DIM {
            return Err(EngineError::Runtime(format!(
                "GptOssRunner requires ModelFamily::GptOssMoe with head_dim={GPT_OSS_HEAD_DIM} (got {:?}, hd={})",
                cfg.family, cfg.head_dim
            )));
        }
        cfg.normalize_active_vocab();

        let dims = GptOssLoadDims::from_config(&cfg, opts);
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

        let layer_prefix = &manifest.layer_prefix;
        let model_prefix = layer_prefix.strip_suffix("layers.").unwrap_or("model.");

        let (_, embed_tokens_f16) = source.load_embed_tokens_f16()?;
        let lm_head = load_gpt_oss_lm_head(&ctx, runtime.compute()?, &source, &cfg, dims.pad_k)?;
        let (kv_arena, kv_layers) = alloc_gpt_oss_kv_arena(&ctx, &cfg, &dims)?;

        let tp = {
            let list = runtime.compute()?;
            run_two_pass(&ctx, list, DeviceArena::new(), Some(&source), (1, 1), |p| {
                let final_norm =
                    p.norm(&format!("{model_prefix}norm.weight"), false, dims.hidden)?;
                let mut layers = Vec::with_capacity(dims.n_layers);
                for (l, &kv) in kv_layers.iter().enumerate() {
                    layers.push(load_gpt_oss_layer_pass(
                        p,
                        &source,
                        &cfg,
                        layer_prefix,
                        l,
                        kv,
                        &dims,
                    )?);
                }
                Ok((final_norm, layers))
            })?
        };
        let (weight_arena, (final_norm, layers)) = (tp.arena, tp.value);

        let (ws_arena, ws) = alloc_gpt_oss_workspace(&ctx, runtime.compute()?, &cfg, &dims)?;
        let vram_used_bytes =
            compute_gpt_oss_vram_bytes(&weight_arena, &kv_arena, &ws_arena, &ws, &lm_head);

        Ok(Self {
            model_name,
            cfg,
            runtime,
            catalog,
            embed_tokens_f16,
            max_ctx: dims.max_ctx,
            prefill_chunk_m: dims.prefill_chunk_m,
            pad_k: dims.pad_k,
            weight_arena,
            kv_arena,
            ws_arena,
            final_norm,
            lm_head,
            layers,
            ws,
            vram_used_bytes,
            load_ms: t0.elapsed().as_secs_f64() * 1000.0,
            swa_ring_cap: dims.swa_ring_cap as usize,
            cached_tokens: Vec::new(),
            kv_high_water: 0,
        })
    }
}
