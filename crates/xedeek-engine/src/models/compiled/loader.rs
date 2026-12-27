//! 2-pass [`ModelPlan`]-driven loader for [`CompiledEngine`] (Safetensors + GGUF via
//! [`CheckpointSource`]), algebraic [`StateArena`] per-slot KV allocation, unified
//! [`MoeExecutor`] + `XDHOT02` hot-expert tracking, and load-time [`CompiledProgram`] compilation.

use std::path::Path;
use std::time::Instant;

use bytemuck::cast_slice;
use xedeek_core::arch::{EngineRoute, ModelPlan};
use xedeek_core::rope::build_rope_cos_sin_f16_with_freqs;
use xedeek_core::{ModelConfig, TensorDType};
use xedeek_hf::CheckpointSource;
use xedeek_l0::{
    DeviceArena, DeviceBuffer, ImmediateList, KernelCatalog, KernelUnit, L0Context, L0Runtime,
    PinnedHostBuffer,
};

use crate::arena_upload::{run_two_pass, ArenaLayout, WeightPass};
use crate::causal_target::{upload_buf, DevSlice, ExpertByteLens, ExpertQuant, MAX_VERIFY_M};
use crate::kv::nvme_cache::{NvmeStateCache, NVME_STAGE_CAP_BYTES};
use crate::kv::KV_PAGE_TOKENS;
use crate::linear_dispatch::WeightQuant;
use crate::lm_head::LmHeadDevice;
use crate::model_loader::open_routed_checkpoint;
use crate::moe::{
    alloc_hot_experts, upload_expert_planes, HotExpertSlices, LayerColdBank, MoeActivation,
    MoeExecConfig, MoeExecutor,
};
use crate::policy::hot_order::{hot_order_cache_path, try_load_persisted_hot_order};
use crate::policy::{ExpertResidencyConfig, ExpertResidencyTracker};
use crate::state::{StateKind, StateLayout};
use crate::EngineError;

use super::{
    compiled_layer_window, compiled_ws_spec, expand_plan_visits, CompiledAttnWindow,
    CompiledDcBoxState, CompiledEngine, CompiledGraphReplay, CompiledKvPlaneIds,
    CompiledLayerWeights, CompiledLoadOptions, CompiledProgram, CompiledSlotState,
    CompiledWsSlices, LowerConfig, COMPILED_HEAD_DIM_GQA64, COMPILED_PREFILL_CHUNK_M,
    GPT_OSS_SWIGLU_ALPHA,
};

/// Builds the algebraic [`StateLayout`] and per-visit KV plane descriptor indices for a
/// [`CompiledEngine`] plan across `max_slots` concurrent batch slots.
pub(crate) fn build_compiled_state_layout(
    plan: &ModelPlan,
    cfg: &ModelConfig,
    max_ctx: usize,
    prefill_chunk_m: usize,
    max_slots: usize,
) -> Result<
    (
        StateLayout,
        Vec<CompiledKvPlaneIds>,
        Vec<CompiledAttnWindow>,
        i32,
    ),
    EngineError,
> {
    let n_kv = cfg.num_key_value_heads as usize;
    let hd = cfg.head_dim as usize;
    let swa_pages = (cfg.mixer.swa_window_size as usize + prefill_chunk_m.max(512))
        .div_ceil(KV_PAGE_TOKENS)
        .max(1);
    let swa_ring_cap = (swa_pages * KV_PAGE_TOKENS) as i32;
    let windows: Vec<_> = plan
        .layers
        .iter()
        .map(|lp| compiled_layer_window(lp, swa_ring_cap))
        .collect::<Result<_, _>>()?;

    let mut layout = StateLayout::new(max_ctx, max_slots)?;
    let visits = expand_plan_visits(plan);
    let mut kv_planes = Vec::with_capacity(visits.len());

    for (visit_idx, phys_l) in visits.into_iter().enumerate() {
        let (ring_cap, win_opt) = match windows[phys_l] {
            CompiledAttnWindow::Full => (None, None),
            CompiledAttnWindow::Sliding { window, ring_cap } => {
                (Some(ring_cap as usize), Some(window as usize))
            }
        };
        let mk_kind = |bytes_per_tok: usize| StateKind::AppendOnlyPaged {
            page_tokens: KV_PAGE_TOKENS,
            bytes_per_tok,
            ring_cap,
            window: win_opt,
            token_bias: 0,
        };
        let k_pages = layout.push(
            format!("kv.v{visit_idx}.k_pages"),
            mk_kind(n_kv * hd),
            true,
            Some(visit_idx),
        );
        let k_scales = layout.push(
            format!("kv.v{visit_idx}.k_scales"),
            mk_kind(n_kv * 2),
            true,
            Some(visit_idx),
        );
        let v_pages = layout.push(
            format!("kv.v{visit_idx}.v_pages"),
            mk_kind(n_kv * hd),
            true,
            Some(visit_idx),
        );
        let v_scales = layout.push(
            format!("kv.v{visit_idx}.v_scales"),
            mk_kind(n_kv * 2),
            true,
            Some(visit_idx),
        );
        kv_planes.push(CompiledKvPlaneIds {
            k_pages,
            k_scales,
            v_pages,
            v_scales,
        });
    }
    Ok((layout, kv_planes, windows, swa_ring_cap))
}

fn load_layer_mxfp4_experts(
    p: &mut WeightPass<'_>,
    source: &CheckpointSource,
    layer_prefix: &str,
    l: usize,
    cfg: &ModelConfig,
    lens: ExpertByteLens,
) -> Result<(HotExpertSlices, DevSlice, DevSlice), EngineError> {
    let (ne, inter, h) = (
        cfg.moe.num_experts as usize,
        cfg.moe.moe_intermediate_size as usize,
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
    let planes = [
        cast_slice(&ex.gu_qw),
        ex.gu_sc.as_slice(),
        cast_slice(&ex.dn_qw),
        ex.dn_sc.as_slice(),
    ];
    p.upload_with(|a, l, r| {
        upload_expert_planes(a, l, r, &hot, planes, lens, None, ne)?;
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

fn load_compiled_layer_pass(
    p: &mut WeightPass<'_>,
    source: &CheckpointSource,
    cfg: &ModelConfig,
    layer_prefix: &str,
    (l, window): (usize, CompiledAttnWindow),
    (pad_k, lens): (usize, ExpertByteLens),
) -> Result<(DevSlice, DevSlice, CompiledLayerWeights), EngineError> {
    let (h, q_dim, qkv_dim, n_heads, ne) = (
        cfg.hidden_size as usize,
        cfg.q_dim() as usize,
        cfg.qkv_dim() as usize,
        cfg.num_attention_heads as usize,
        cfg.moe.num_experts as usize,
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
        let input_ln = p.norm("input_layernorm.weight", false, h)?;
        let post_ln = p.norm("post_attention_layernorm.weight", false, h)?;
        let mut layer = CompiledLayerWeights {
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
            dense_mlp: None,
            window,
        };
        (layer.experts, layer.experts_gu_bias, layer.experts_dn_bias) =
            load_layer_mxfp4_experts(p, source, layer_prefix, l, cfg, lens)?;
        Ok((input_ln, post_ln, layer))
    })
}

fn init_compiled_moe_executor(
    ctx: &L0Context,
    list: &mut ImmediateList,
    cfg: &ModelConfig,
    prefill_chunk_m: usize,
    cpu_threads: usize,
    hot_order_path: Option<&Path>,
) -> Result<MoeExecutor, EngineError> {
    let nl = cfg.num_hidden_layers as usize;
    let ne = cfg.moe.num_experts as usize;
    let mut residency = ExpertResidencyTracker::new(ExpertResidencyConfig {
        num_layers: nl as u32,
        num_experts: ne as u32,
        hot_capacity: ne as u32,
        ..ExpertResidencyConfig::default()
    })?;
    if let Some(counts) = hot_order_path
        .and_then(|p| try_load_persisted_hot_order(p, nl, ne))
        .and_then(|p| p.counts_by_eid)
    {
        residency.seed_lifetime_counts(&counts, u64::MAX);
    }
    let mut h_slot_table = Vec::with_capacity(nl * ne);
    for _ in 0..nl {
        h_slot_table.extend(0..ne as i16);
    }
    let moe_cfg = MoeExecConfig {
        activation: MoeActivation::GptOssSwiGlu {
            alpha: GPT_OSS_SWIGLU_ALPHA,
            limit: cfg.moe.swiglu_limit,
        },
        num_moe_layers: nl,
        ..MoeExecConfig::from_model_cfg(
            cfg,
            ne,
            (ExpertQuant::Mxfp4G32, ExpertQuant::Mxfp4G32),
            prefill_chunk_m,
            false,
        )
    };
    let empty_banks: Vec<LayerColdBank> = (0..nl).map(|_| LayerColdBank::default()).collect();
    MoeExecutor::new(
        ctx,
        list,
        moe_cfg,
        residency,
        empty_banks,
        cpu_threads,
        h_slot_table,
    )
}

impl CompiledEngine {
    /// Loads a [`EngineRoute::Compiled`] checkpoint (Safetensors or GGUF) via
    /// [`CheckpointSource`], compiles its static [`CompiledProgram`], materializes its
    /// [`crate::state::StateArena`], and wires `MoeExecutor`, `NvmeStateCache`, and `DC-Box`.
    #[expect(
        clippy::too_many_lines,
        reason = "single linear CompiledEngine load pipeline without tuple-shuttle helpers"
    )]
    pub fn load(model_path: &Path, opts: &CompiledLoadOptions) -> Result<Self, EngineError> {
        let t0 = Instant::now();
        let (manifest, source, plan, model_name) =
            open_routed_checkpoint(model_path, EngineRoute::Compiled, "compiled-model")?;
        let cfg = manifest.config;
        if cfg.head_dim as usize != COMPILED_HEAD_DIM_GQA64 {
            return Err(EngineError::Runtime(format!(
                "CompiledEngine currently requires head_dim={COMPILED_HEAD_DIM_GQA64} (got {})",
                cfg.head_dim
            )));
        }
        let (h, inter, n_kv) = (
            cfg.hidden_size as usize,
            cfg.moe.moe_intermediate_size as usize,
            cfg.num_key_value_heads as usize,
        );
        let pad_k = h.next_multiple_of(128);
        let max_ctx = opts.max_ctx.clamp(1, cfg.max_position_embeddings as usize);
        let prefill_chunk_m = opts.prefill_chunk_m.clamp(1, COMPILED_PREFILL_CHUNK_M);
        let max_slots = opts.max_batch_size.clamp(1, MAX_VERIFY_M);
        let full_pages = max_ctx.div_ceil(KV_PAGE_TOKENS).max(1);

        let (state_layout, kv_planes, windows, swa_ring_cap) =
            build_compiled_state_layout(&plan, &cfg, max_ctx, prefill_chunk_m, max_slots)?;
        let program = CompiledProgram::compile(
            &plan,
            &LowerConfig {
                pad_k,
                swa_ring_cap,
                kv_quant: opts.kv_quant,
                use_gpt_oss_swiglu: cfg.moe.swiglu_limit > 0.0,
            },
        )?;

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
        let list = runtime.compute()?;
        let (_, embed_tokens_f16) = source.load_embed_tokens_f16()?;
        let lm_packed = source.load_lm_head(
            cfg.tie_word_embeddings,
            TensorDType::Q8_0,
            (1, 1),
            Some(pad_k),
        )?;
        let lm_head = LmHeadDevice::load_from_packed_with_active_vocab(
            &ctx,
            list,
            &lm_packed,
            (cfg.active_lm_head_vocab as usize).min(lm_packed.rows()),
            max_slots,
        )?;
        let state_arena = state_layout.materialize(&ctx)?;
        let lens = ExpertByteLens::compute(ExpertQuant::Mxfp4G32, ExpertQuant::Mxfp4G32, h, inter);
        let lp = &manifest.layer_prefix;
        let model_pfx = lp.strip_suffix("layers.").unwrap_or("model.");
        let tp = run_two_pass(&ctx, list, DeviceArena::new(), Some(&source), (1, 1), |p| {
            let final_norm = p.norm(&format!("{model_pfx}norm.weight"), false, h)?;
            let mut norm_weights = Vec::with_capacity(windows.len() * 2 + 1);
            let mut layers = Vec::with_capacity(windows.len());
            for (l, &w) in windows.iter().enumerate() {
                let (in_ln, post_ln, layer) =
                    load_compiled_layer_pass(p, &source, &cfg, lp, (l, w), (pad_k, lens))?;
                norm_weights.push(in_ln);
                norm_weights.push(post_ln);
                layers.push(layer);
            }
            norm_weights.push(final_norm);
            Ok((norm_weights, layers))
        })?;
        let (weight_arena, (norm_weights, layers)) = (tp.arena, tp.value);

        let (rope_cos, rope_sin) = build_rope_cos_sin_f16_with_freqs(
            max_ctx,
            COMPILED_HEAD_DIM_GQA64,
            cfg.rope_theta,
            cfg.mixer.rope_yarn,
            cfg.mixer.rope_llama3,
            cfg.mixer.rope_freqs.as_deref(),
        )?;
        let (mut ws_arena, ws) = CompiledWsSlices::allocate(
            &ctx,
            DeviceArena::new(),
            compiled_ws_spec(&cfg, pad_k, prefill_chunk_m),
        )?;
        let pad_bytes = pad_k * 2;
        let mut h_embed_stage =
            PinnedHostBuffer::alloc_aligned(&ctx, (prefill_chunk_m * h * 2).max(pad_bytes))?;
        // Zero-initialize `d_norm_pad_m1` once so its `[hidden..pad_k]` tail stays permanently zero.
        h_embed_stage.as_bytes_mut()[..pad_bytes].fill(0);
        ws.d_norm_pad_m1
            .copy_h2d(&mut ws_arena, list, &h_embed_stage, 0, pad_bytes, None, &[])?;
        list.synchronize()?;

        let full_page_table_host: Vec<i32> = (0..full_pages as i32).collect();
        let static_bufs = [
            upload_buf(&ctx, list, cast_slice(&rope_cos))?,
            upload_buf(&ctx, list, cast_slice(&rope_sin))?,
            upload_buf(&ctx, list, cast_slice(&full_page_table_host))?,
        ];

        let hot_order_path = opts
            .hot_order_cache_dir
            .as_deref()
            .map(|dir| hot_order_cache_path(dir, &manifest.fingerprint));
        let moe_exec = init_compiled_moe_executor(
            &ctx,
            list,
            &cfg,
            prefill_chunk_m,
            opts.cpu_threads,
            hot_order_path.as_deref(),
        )?;
        let fp = format!(
            "compiled:{}:ctx={max_ctx}:swa={swa_ring_cap}:q={:?}",
            manifest.fingerprint, opts.kv_quant
        );
        let (nvme_cache, h_nvme_stage) = NvmeStateCache::open_staged(
            (
                opts.kv_cache_dir.as_deref(),
                opts.kv_cache_disk_gb,
                opts.kv_cache_ttl_hours,
            ),
            fp,
            &ctx,
            NVME_STAGE_CAP_BYTES,
        )?;
        let dc_box = opts
            .dc_box
            .map(|dc_cfg| {
                CompiledDcBoxState::allocate(
                    &ctx,
                    dc_cfg,
                    opts.kv_quant,
                    (
                        program.num_visits(),
                        n_kv,
                        COMPILED_HEAD_DIM_GQA64,
                        full_pages,
                        max_slots,
                    ),
                    opts.kv_cache_dir.as_deref(),
                )
            })
            .transpose()?;

        let static_bytes: usize = static_bufs.iter().map(DeviceBuffer::len).sum();
        let vram_used_bytes = (weight_arena.total_allocated_bytes()
            + state_arena.total_allocated_bytes()
            + ws_arena.total_allocated_bytes()
            + static_bytes) as u64
            + lm_head.vram_bytes();

        Ok(Self {
            model_name,
            cfg,
            runtime,
            catalog,
            program,
            embed_tokens_f16,
            max_ctx,
            prefill_chunk_m,
            max_slots,
            pad_k,
            weight_arena,
            state_arena,
            ws_arena,
            norm_weights,
            lm_head,
            layers,
            kv_planes,
            ws,
            static_bufs,
            full_page_table_host,
            h_embed_stage,
            moe_exec,
            hot_order_path,
            nvme_cache,
            h_nvme_stage,
            dc_box,
            graph_replay: CompiledGraphReplay::new(),
            rewind_keep: opts.rewind_keep,
            slots: vec![CompiledSlotState::default(); max_slots],
            vram_used_bytes,
            load_ms: t0.elapsed().as_secs_f64() * 1000.0,
        })
    }
}
