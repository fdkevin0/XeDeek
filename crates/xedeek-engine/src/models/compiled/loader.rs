//! 2-pass [`ModelPlan`]-driven loader for [`CompiledEngine`] (`CheckpointSource`, `StateArena`, `MoeExecutor`, `CompiledProgram`).

use std::collections::HashMap;
use std::path::Path;
use std::time::Instant;

use bytemuck::cast_slice;
use xedeek_core::arch::{EngineRoute, ModelPlan, ResidualSpec};
use xedeek_core::rope::build_rope_cos_sin_f16_with_freqs;
use xedeek_core::{ModelConfig, TensorDType};
use xedeek_hf::CheckpointSource;
use xedeek_l0::{
    DeviceArena, DeviceBuffer, ImmediateList, KernelCatalog, KernelUnit, L0Context, L0Runtime,
    PinnedHostBuffer, INKLING_SCONV_RING_SLOTS,
};

use crate::arena_upload::{run_two_pass, ArenaLayout, WeightPass};
use crate::causal_target::{
    upload_buf, CausalTarget, DevSlice, ExpertByteLens, ExpertQuant, MAX_VERIFY_M,
};
use crate::kv::nvme_cache::{NvmeStateCache, NVME_STAGE_CAP_BYTES};
use crate::kv::KV_PAGE_TOKENS;
use crate::linear_dispatch::WeightQuant;
use crate::lm_head::LmHeadDevice;
use crate::model_loader::open_routed_checkpoint;
use crate::moe::{
    alloc_hot_experts, upload_expert_planes, LayerColdBank, MoeActivation, MoeExecConfig,
    MoeExecutor,
};
use crate::policy::hot_order::{hot_order_cache_path, try_load_persisted_hot_order};
use crate::policy::{ExpertResidencyConfig, ExpertResidencyTracker};
use crate::prefix_cache::inkling_l1::{LoopedAttnResFingerprint, LoopedL1PrefixIndex};
use crate::state::{RingGeom, RollbackKind, StateKind, StateLayout};
use crate::EngineError;

use super::attnres::{load_attnres_embed_host, load_attnres_weights, ATTNRES_KERNEL_UNITS};
use super::{
    args, compiled_layer_window, compiled_ws_spec_full, expand_plan_visits, AttnResRuntime,
    ChannelMixerWeights, CompiledAttnWindow, CompiledDcBoxState, CompiledEngine,
    CompiledGraphReplay, CompiledLayerWeights, CompiledLoadOptions, CompiledProgram,
    CompiledQuadIds, CompiledSlotState, CompiledWsSlices, GqaLayerWeights, LowerConfig,
    MoeLayerWeights, TokenMixerWeights, COMPILED_HEAD_DIM_GQA64, COMPILED_PREFILL_CHUNK_M,
    GPT_OSS_SWIGLU_ALPHA,
};

const STD_KERNEL_UNITS: &[KernelUnit] = &[
    KernelUnit::NormsRope,
    KernelUnit::EmbedSample,
    KernelUnit::MoeW4a16,
    KernelUnit::Dflash2,
    KernelUnit::Mxfp4,
    KernelUnit::Gqa64Sink,
];

pub(crate) struct CompiledStateBuild {
    pub(crate) layout: StateLayout,
    pub(crate) kv_planes: Vec<CompiledQuadIds>,
    pub(crate) ring_planes: Vec<CompiledQuadIds>,
    pub(crate) visit_kv_slots: Vec<usize>,
    pub(crate) windows: Vec<CompiledAttnWindow>,
    pub(crate) swa_ring_cap: i32,
}

pub(crate) fn build_compiled_state_layout(
    plan: &ModelPlan,
    cfg: &ModelConfig,
    max_ctx: usize,
    prefill_chunk_m: usize,
    max_slots: usize,
) -> Result<CompiledStateBuild, EngineError> {
    let is_ar = matches!(plan.residual, ResidualSpec::AttnRes { .. });
    let (h, n_kv, hd) = (
        cfg.hidden_size as usize,
        cfg.num_key_value_heads as usize,
        cfg.head_dim as usize,
    );
    let swa_ring_cap = if is_ar {
        cfg.mixer.swa_window_size as i32
    } else {
        let cap = (cfg.mixer.swa_window_size as usize + prefill_chunk_m.max(512))
            .div_ceil(KV_PAGE_TOKENS)
            .max(1);
        (cap * KV_PAGE_TOKENS) as i32
    };
    let windows: Vec<_> = plan
        .layers
        .iter()
        .map(|lp| compiled_layer_window(lp, swa_ring_cap))
        .collect::<Result<_, _>>()?;
    let (mut layout, visits) = (
        StateLayout::new(max_ctx, max_slots)?,
        expand_plan_visits(plan),
    );
    let mut kv_planes = Vec::with_capacity(visits.len());
    let mut ring_planes = Vec::new();
    let mut visit_kv_slots = Vec::with_capacity(visits.len());
    let (pt, sc_bpt) = if is_ar {
        (1, n_kv * 4)
    } else {
        (KV_PAGE_TOKENS, n_kv * 2)
    };
    let rg = RingGeom {
        slots: INKLING_SCONV_RING_SLOTS,
        taps: plan.sconv_taps.max(4) as usize,
    };
    for (vi, pl) in visits.into_iter().enumerate() {
        let (rc, win) = match windows[pl] {
            CompiledAttnWindow::Full => (None, None),
            CompiledAttnWindow::Sliding { window, ring_cap } => {
                (Some(ring_cap as usize), Some(window as usize))
            }
        };
        visit_kv_slots.push(rc.unwrap_or(max_ctx));
        let mk = |bpt| args!(StateKind::AppendOnlyPaged; page_tokens: pt, bytes_per_tok: bpt, ring_cap: rc, window: win, token_bias: 0);
        let qk = [
            layout.push(format!("kv.v{vi}.kp"), mk(n_kv * hd), true, Some(vi)),
            layout.push(format!("kv.v{vi}.ks"), mk(sc_bpt), true, Some(vi)),
            layout.push(format!("kv.v{vi}.vp"), mk(n_kv * hd), true, Some(vi)),
            layout.push(format!("kv.v{vi}.vs"), mk(sc_bpt), true, Some(vi)),
        ];
        kv_planes.push(CompiledQuadIds(qk));
        if is_ar {
            let (rb, kb) = (
                INKLING_SCONV_RING_SLOTS * h * 2,
                INKLING_SCONV_RING_SLOTS * n_kv * hd * 2,
            );
            let mr = |b| args!(StateKind::RecurrentFixed; byte_len: b, ring: Some(rg), rollback: RollbackKind::RingCursor);
            let qr = [
                layout.push(format!("ring.v{vi}.a"), mr(rb), true, Some(vi)),
                layout.push(format!("ring.v{vi}.m"), mr(rb), true, Some(vi)),
                layout.push(format!("ring.v{vi}.k"), mr(kb), true, Some(vi)),
                layout.push(format!("ring.v{vi}.v"), mr(kb), true, Some(vi)),
            ];
            ring_planes.push(CompiledQuadIds(qr));
        }
    }
    Ok(
        args!(CompiledStateBuild; layout: layout, kv_planes: kv_planes, ring_planes: ring_planes, visit_kv_slots: visit_kv_slots, windows: windows, swa_ring_cap: swa_ring_cap),
    )
}

fn load_std_layer(
    p: &mut WeightPass<'_>,
    src: &CheckpointSource,
    cfg: &ModelConfig,
    lpfx: &str,
    (l, win): (usize, CompiledAttnWindow),
    (pad_k, lens): (usize, ExpertByteLens),
) -> Result<(DevSlice, DevSlice, CompiledLayerWeights), EngineError> {
    let (h, qd, qkvd, nh, ne, inter) = (
        cfg.hidden_size as usize,
        cfg.q_dim() as usize,
        cfg.qkv_dim() as usize,
        cfg.num_attention_heads as usize,
        cfg.moe.num_experts as usize,
        cfg.moe.moe_intermediate_size as usize,
    );
    let lp = format!("{lpfx}{l}");
    let (qp, kp, vp) = (
        format!("{lp}.self_attn.q_proj"),
        format!("{lp}.self_attn.k_proj"),
        format!("{lp}.self_attn.v_proj"),
    );
    let has_qkv_b = [&qp, &kp, &vp]
        .iter()
        .any(|k| src.has(&format!("{k}.bias")));
    let has = |r: &str| src.has(&format!("{lp}.{r}"));
    p.with_prefix(&lp, |p| {
        let (in_ln, post_ln) = (
            p.norm("input_layernorm.weight", false, h)?,
            p.norm("post_attention_layernorm.weight", false, h)?,
        );
        let qkv = p.custom_packed(WeightQuant::Q8G128, qkvd, pad_k, || {
            Ok(src.load_fused_qkv_q8_padded_k(&qp, &kp, &vp, pad_k)?)
        })?;
        let qkv_bias = p.custom_bytes(usize::from(has_qkv_b) * qkvd * 2, || {
            Ok(src
                .load_fused_qkv_bias_f16(&qp, &kp, &vp)?
                .unwrap_or_default())
        })?;
        let o_proj = p.custom_packed(WeightQuant::Q8G128, h, qd, || {
            Ok(src.load_linear_q8_padded_k(&format!("{lp}.self_attn.o_proj"), qd)?)
        })?;
        let o_bias = p.f16_if(has("self_attn.o_proj.bias"), "self_attn.o_proj.bias", h)?;
        let sinks = p.f32_if(has("self_attn.sinks"), "self_attn.sinks", nh)?;
        let (rw, rb) = (
            p.f16("mlp.router.weight", ne * h)?,
            p.f16_if(has("mlp.router.bias"), "mlp.router.bias", ne)?,
        );
        let ep = format!("{lp}.mlp.experts");
        let hot = alloc_hot_experts(p, ne, lens, (ExpertQuant::Mxfp4G32, ExpertQuant::Mxfp4G32))?;
        let a_gu = p.step_alloc(
            usize::from(src.has(&format!("{ep}.gate_up_proj_bias"))) * ne * inter * 4,
        )?;
        let a_dn =
            p.step_alloc(usize::from(src.has(&format!("{ep}.down_proj_bias"))) * ne * h * 2)?;
        let (mut gu_b, mut dn_b) = (DevSlice::null(), DevSlice::null());
        if p.is_upload() {
            let ex = src.load_mxfp4_experts_layer(lpfx, l, ne, inter, h)?;
            let planes = [
                cast_slice(&ex.gu_qw),
                ex.gu_sc.as_slice(),
                cast_slice(&ex.dn_qw),
                ex.dn_sc.as_slice(),
            ];
            p.upload_with(|a, l, r| upload_expert_planes(a, l, r, &hot, planes, lens, None, ne))?;
            gu_b = ex
                .gu_bias_f16
                .as_deref()
                .map(|b| p.upload_alloc(a_gu, b))
                .transpose()?
                .unwrap_or_default();
            dn_b = ex
                .dn_bias_f16
                .as_deref()
                .map(|b| p.upload_alloc(a_dn, b))
                .transpose()?
                .unwrap_or_default();
        }
        let lw = CompiledLayerWeights {
            token_mixer: TokenMixerWeights::Gqa(args!(GqaLayerWeights;
                qkv: qkv, qkv_bias: qkv_bias, o_proj: o_proj, o_bias: o_bias, sinks: sinks, window: win
            )),
            channel_mixer: ChannelMixerWeights::Moe(args!(MoeLayerWeights;
                router_w: rw, router_bias: rb, experts_quant: ExpertQuant::Mxfp4G32,
                experts: hot, experts_gu_bias: gu_b, experts_dn_bias: dn_b
            )),
        };
        Ok((in_ln, post_ln, lw))
    })
}

fn init_compiled_moe_executor(
    ctx: &L0Context,
    list: &mut ImmediateList,
    cfg: &ModelConfig,
    (q, activation): (ExpertQuant, MoeActivation),
    (prefill_chunk_m, cpu_threads): (usize, usize),
    hot_order_path: Option<&Path>,
) -> Result<MoeExecutor, EngineError> {
    let (nl, ne) = (cfg.num_hidden_layers as usize, cfg.moe.num_experts as usize);
    let mut res = ExpertResidencyTracker::new(ExpertResidencyConfig {
        num_layers: nl as u32,
        num_experts: ne as u32,
        hot_capacity: ne as u32,
        ..Default::default()
    })?;
    if let Some(c) = hot_order_path
        .and_then(|p| try_load_persisted_hot_order(p, nl, ne))
        .and_then(|p| p.counts_by_eid)
    {
        res.seed_lifetime_counts(&c, u64::MAX);
    }
    let slots: Vec<i16> = (0..nl).flat_map(|_| 0..ne as i16).collect();
    let mcfg = MoeExecConfig {
        activation,
        num_moe_layers: nl,
        ..MoeExecConfig::from_model_cfg(cfg, ne, (q, q), prefill_chunk_m, false)
    };
    let empty: Vec<LayerColdBank> = (0..nl).map(|_| LayerColdBank::default()).collect();
    MoeExecutor::new(ctx, list, mcfg, res, empty, cpu_threads, slots)
}

struct BackendParts {
    weight_arena: DeviceArena,
    norm_weights: Vec<DevSlice>,
    layers: Vec<CompiledLayerWeights>,
    lm_head: Option<LmHeadDevice>,
    embed_tokens_f16: Vec<u8>,
    static_bufs: Vec<DeviceBuffer>,
    full_page_table_host: Vec<i32>,
    qkv_rows: usize,
    attn_res: Option<AttnResRuntime>,
}

fn load_std_parts(
    ctx: &L0Context,
    list: &mut ImmediateList,
    src: &CheckpointSource,
    cfg: &ModelConfig,
    lpfx: &str,
    windows: &[CompiledAttnWindow],
    (pad_k, max_ctx, full_pages, max_slots): (usize, usize, usize, usize),
) -> Result<BackendParts, EngineError> {
    let (h, inter) = (
        cfg.hidden_size as usize,
        cfg.moe.moe_intermediate_size as usize,
    );
    let (_, embed_tokens_f16) = src.load_embed_tokens_f16()?;
    let lm_p = src.load_lm_head(
        cfg.tie_word_embeddings,
        TensorDType::Q8_0,
        (1, 1),
        Some(pad_k),
    )?;
    let lm_head = LmHeadDevice::load_from_packed_with_active_vocab(
        ctx,
        list,
        &lm_p,
        (cfg.active_lm_head_vocab as usize).min(lm_p.rows()),
        max_slots,
    )?;
    let lens = ExpertByteLens::compute(ExpertQuant::Mxfp4G32, ExpertQuant::Mxfp4G32, h, inter);
    let mpfx = lpfx.strip_suffix("layers.").unwrap_or("model.");
    let tp = run_two_pass(ctx, list, DeviceArena::new(), Some(src), (1, 1), |p| {
        let final_norm = p.norm(&format!("{mpfx}norm.weight"), false, h)?;
        let (mut nw, mut ls) = (
            Vec::with_capacity(windows.len() * 2 + 1),
            Vec::with_capacity(windows.len()),
        );
        for (l, &w) in windows.iter().enumerate() {
            let (in_ln, post_ln, layer) = load_std_layer(p, src, cfg, lpfx, (l, w), (pad_k, lens))?;
            nw.extend_from_slice(&[in_ln, post_ln]);
            ls.push(layer);
        }
        nw.push(final_norm);
        Ok((nw, ls))
    })?;
    let (rc, rs) = build_rope_cos_sin_f16_with_freqs(
        max_ctx,
        COMPILED_HEAD_DIM_GQA64,
        cfg.rope_theta,
        cfg.mixer.rope_yarn,
        cfg.mixer.rope_llama3,
        cfg.mixer.rope_freqs.as_deref(),
    )?;
    let full_pt: Vec<i32> = (0..full_pages as i32).collect();
    let sbufs = vec![
        upload_buf(ctx, list, cast_slice(&rc))?,
        upload_buf(ctx, list, cast_slice(&rs))?,
        upload_buf(ctx, list, cast_slice(&full_pt))?,
    ];
    Ok(
        args!(BackendParts; weight_arena: tp.arena, norm_weights: tp.value.0, layers: tp.value.1, lm_head: Some(lm_head),
        embed_tokens_f16: embed_tokens_f16, static_bufs: sbufs, full_page_table_host: full_pt, qkv_rows: cfg.qkv_dim() as usize, attn_res: None),
    )
}

impl CompiledEngine {
    /// Loads a [`EngineRoute::Compiled`] checkpoint (Safetensors or GGUF) via
    /// [`CheckpointSource`], compiles its static [`CompiledProgram`], materializes its
    /// [`crate::state::StateArena`], and wires `MoeExecutor`, `NvmeStateCache`, and `DC-Box`.
    #[expect(clippy::too_many_lines, reason = "unified Standard + AttnRes loader")]
    pub fn load(model_path: &Path, opts: &CompiledLoadOptions) -> Result<Self, EngineError> {
        let t0 = Instant::now();
        let (manifest, source, plan, model_name) =
            open_routed_checkpoint(model_path, EngineRoute::Compiled, "compiled-model")?;
        let cfg = manifest.config;
        let ar_block = match plan.residual {
            ResidualSpec::AttnRes { block_size } => Some((block_size as usize).max(1)),
            _ => None,
        };
        let is_ar = ar_block.is_some();
        if !is_ar && cfg.head_dim as usize != COMPILED_HEAD_DIM_GQA64 {
            return Err(EngineError::Runtime(
                "CompiledEngine requires head_dim=64".into(),
            ));
        }
        let (h, n_kv) = (cfg.hidden_size as usize, cfg.num_key_value_heads as usize);
        let pad_k = if is_ar { 0 } else { h.next_multiple_of(128) };
        let max_ctx = opts.max_ctx.clamp(1, cfg.max_position_embeddings as usize);
        let chunk_m = opts.prefill_chunk_m.clamp(1, COMPILED_PREFILL_CHUNK_M);
        let max_slots = opts.max_batch_size.clamp(1, MAX_VERIFY_M);
        let full_pages = max_ctx.div_ceil(KV_PAGE_TOKENS).max(1);
        let sb = build_compiled_state_layout(&plan, &cfg, max_ctx, chunk_m, max_slots)?;
        let lcfg = args!(LowerConfig; pad_k: pad_k.max(h), swa_ring_cap: sb.swa_ring_cap, kv_quant: opts.kv_quant, use_gpt_oss_swiglu: !is_ar && cfg.moe.swiglu_limit > 0.0);
        let program = CompiledProgram::compile(&plan, &lcfg)?;
        let ctx = L0Context::new()?;
        let mut runtime = L0Runtime::new(ctx.clone());
        let units = if is_ar {
            ATTNRES_KERNEL_UNITS
        } else {
            STD_KERNEL_UNITS
        };
        let catalog = KernelCatalog::load_units_from_dir(&ctx, &opts.kernels_dir, units)?;
        let state_arena = sb.layout.materialize(&ctx)?;
        let moe_top_p = opts.moe_top_p.clamp(0.01, 1.0);
        let moe_min_k = opts
            .moe_min_k
            .clamp(1, cfg.moe.num_experts_per_tok.max(1) as usize);

        let parts = if let Some(block_size) = ar_block {
            let ld = source
                .as_safetensors()
                .ok_or_else(|| EngineError::Runtime("AttnRes requires Safetensors".into()))?;
            let llm = manifest
                .layer_prefix
                .strip_suffix(".layers.")
                .unwrap_or("model")
                .to_owned();
            if !ld.has(&format!("{llm}.embed_norm.weight")) {
                return Err(EngineError::Runtime(
                    "AttnRes requires embed_norm.weight".into(),
                ));
            }
            let (ek, h_embed_tokens) = load_attnres_embed_host(&ctx, ld, &llm)?;
            let pfx = (&llm as &str, &manifest.layer_prefix as &str, ek);
            let loaded = load_attnres_weights(
                &ctx,
                runtime.compute()?,
                &source,
                ld,
                &cfg,
                pfx,
                &sb.windows,
            )?;
            let dims = (max_ctx, sb.ring_planes.len(), INKLING_SCONV_RING_SLOTS);
            let l1_fp = LoopedAttnResFingerprint::from_plan(
                &model_name,
                &plan,
                &cfg,
                dims,
                (moe_top_p, moe_min_k),
            );
            let l1_slots = (0..max_slots)
                .map(|_| (LoopedL1PrefixIndex::new(l1_fp), HashMap::new()))
                .collect();
            let h_logits_f32 =
                PinnedHostBuffer::alloc_aligned(&ctx, (cfg.active_lm_head_vocab as usize) * 4)?;
            let ar = args!(AttnResRuntime; schedule: plan.schedule, block_size: block_size, globals: loaded.globals, layers: loaded.ar_layers,
                ring_planes: sb.ring_planes, visit_kv_slots: sb.visit_kv_slots, h_embed_tokens: h_embed_tokens, h_logits_f32: h_logits_f32,
                h_l1_stage: None, moe_top_p: moe_top_p, moe_min_k: moe_min_k, moe_k_eff_calls: 0, l1_slots: l1_slots);
            args!(BackendParts; weight_arena: loaded.arena, norm_weights: Vec::new(), layers: loaded.layers, lm_head: None,
                embed_tokens_f16: Vec::new(), static_bufs: Vec::new(), full_page_table_host: Vec::new(), qkv_rows: loaded.max_qrgs.max(6560), attn_res: Some(ar))
        } else {
            let std_dims = (pad_k, max_ctx, full_pages, max_slots);
            load_std_parts(
                &ctx,
                runtime.compute()?,
                &source,
                &cfg,
                &manifest.layer_prefix,
                &sb.windows,
                std_dims,
            )?
        };

        let ws_init = if is_ar {
            DeviceArena::for_device(&ctx)
        } else {
            DeviceArena::new()
        };
        let spec = compiled_ws_spec_full(&cfg, pad_k, chunk_m, parts.qkv_rows, is_ar);
        let (mut ws_arena, ws) = CompiledWsSlices::allocate(&ctx, ws_init, spec)?;
        let sb_len = if is_ar {
            (COMPILED_PREFILL_CHUNK_M + 2) * 4
        } else {
            (chunk_m * h * 2).max(pad_k * 2)
        };
        let mut h_embed_stage = PinnedHostBuffer::alloc_aligned(&ctx, sb_len)?;
        if pad_k > 0 {
            h_embed_stage.as_bytes_mut()[..pad_k * 2].fill(0);
            let list = runtime.compute()?;
            ws.d_norm_pad_m1.copy_h2d(
                &mut ws_arena,
                list,
                &h_embed_stage,
                0,
                pad_k * 2,
                None,
                &[],
            )?;
            list.synchronize()?;
        }
        let (moe_q, moe_act) = if is_ar {
            let has_nv = parts.layers.iter().any(|l| {
                matches!(
                    l.channel_mixer,
                    ChannelMixerWeights::Moe(ref m) if m.experts_quant == ExpertQuant::Nvfp4G16
                )
            });
            let q = if has_nv {
                ExpertQuant::Nvfp4G16
            } else {
                ExpertQuant::W4A16G128
            };
            (
                q,
                MoeActivation::SwiGlu {
                    gate_cap: cfg.moe.swiglu_gate_cap,
                    up_cap: cfg.moe.swiglu_up_cap,
                },
            )
        } else {
            (
                ExpertQuant::Mxfp4G32,
                MoeActivation::GptOssSwiGlu {
                    alpha: GPT_OSS_SWIGLU_ALPHA,
                    limit: cfg.moe.swiglu_limit,
                },
            )
        };
        let hot_order_path = opts
            .hot_order_cache_dir
            .as_deref()
            .map(|d| hot_order_cache_path(d, &manifest.fingerprint));
        let moe_exec = init_compiled_moe_executor(
            &ctx,
            runtime.compute()?,
            &cfg,
            (moe_q, moe_act),
            (chunk_m, opts.cpu_threads),
            hot_order_path.as_deref(),
        )?;
        let fp = format!(
            "compiled:{}:ctx={max_ctx}:swa={}:q={:?}:tp={}:mk={moe_min_k}",
            manifest.fingerprint,
            sb.swa_ring_cap,
            opts.kv_quant,
            moe_top_p.to_bits()
        );
        let nv_cfg = (
            opts.kv_cache_dir.as_deref(),
            opts.kv_cache_disk_gb,
            opts.kv_cache_ttl_hours,
        );
        let (nvme_cache, h_nvme_stage) =
            NvmeStateCache::open_staged(nv_cfg, fp, &ctx, NVME_STAGE_CAP_BYTES)?;
        let dc_dims = (
            program.num_visits(),
            n_kv,
            COMPILED_HEAD_DIM_GQA64,
            full_pages,
            max_slots,
        );
        let dc_box = opts
            .dc_box
            .filter(|_| !is_ar)
            .map(|c| {
                CompiledDcBoxState::allocate(
                    &ctx,
                    c,
                    opts.kv_quant,
                    dc_dims,
                    opts.kv_cache_dir.as_deref(),
                )
            })
            .transpose()?;
        let static_b: usize = parts.static_bufs.iter().map(DeviceBuffer::len).sum();
        let arena_b = parts.weight_arena.total_allocated_bytes()
            + state_arena.total_allocated_bytes()
            + ws_arena.total_allocated_bytes()
            + static_b;
        let vram_used_bytes =
            arena_b as u64 + parts.lm_head.as_ref().map_or(0, LmHeadDevice::vram_bytes);
        let prefill_chunk_m = chunk_m;
        let mut engine = args!(Self; model_name: model_name, cfg: cfg, runtime: runtime, catalog: catalog, program: program,
            embed_tokens_f16: parts.embed_tokens_f16, max_ctx: max_ctx, prefill_chunk_m: prefill_chunk_m, max_slots: max_slots, pad_k: pad_k,
            weight_arena: parts.weight_arena, state_arena: state_arena, ws_arena: ws_arena, norm_weights: parts.norm_weights,
            lm_head: parts.lm_head, layers: parts.layers, kv_planes: sb.kv_planes, ws: ws, static_bufs: parts.static_bufs,
            full_page_table_host: parts.full_page_table_host, h_embed_stage: h_embed_stage, moe_exec: moe_exec, hot_order_path: hot_order_path,
            nvme_cache: nvme_cache, h_nvme_stage: h_nvme_stage, dc_box: dc_box,
            graph_replay: CompiledGraphReplay::with_policy(opts.graph_replay_policy),
            rewind_keep: opts.rewind_keep, slots: vec![CompiledSlotState::default(); max_slots], attn_res: parts.attn_res,
            vram_used_bytes: vram_used_bytes, load_ms: 0.0);
        if engine.attn_res.is_some() {
            engine.reset_state()?;
        }
        engine.load_ms = t0.elapsed().as_secs_f64() * 1000.0;
        Ok(engine)
    }
}
