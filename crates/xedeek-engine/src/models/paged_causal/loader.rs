//! Unified 2-pass [`ModelPlan`]-driven loader for [`PagedCausalTarget`] covering dense GQA-128
//! (`Qwen3`/`Llama`/`Mistral`), hybrid GDN + GQA-256 (`Qwen3.8`), and HybridMoE.

use std::path::{Path, PathBuf};
use std::time::Instant;

use xedeek_core::arch::{ChannelMixerSpec, ModelPlan, TokenMixerSpec};
use xedeek_core::quant::kv_q4::KvQuantMode;
use xedeek_core::{model_registry::WeightPrecision, ModelConfig, ModelFamily, TensorDType};
use xedeek_hf::{inspect_model_path, CheckpointSource, MoeQuantMode};
use xedeek_l0::{
    DeviceArena, DeviceBuffer, HotKernel, ImmediateList, KernelCatalog, KernelUnit, L0Context,
    L0Runtime, PinnedHostBuffer,
};

use crate::arena_upload::{run_two_pass, WeightPass};
use crate::causal_target::{
    AuxCaptureBuf, DevSlice, ExpertByteLens, ExpertQuant, SpecDecodeConfig, MAX_VERIFY_M,
};
use crate::drafters::dflash2::DFlash2Runner;
use crate::drafters::eagle3::Eagle3Drafter;
use crate::kv::nvme_cache::{NvmeStateCache, NVME_STAGE_CAP_BYTES};
use crate::kv::paged::{PagedKvConfig, PagedKvDevice};
use crate::kv::KV_PAGE_TOKENS;
use crate::linear_dispatch::WeightQuant;
use crate::model_loader::{
    dense_weight_label, embed_and_lm_keys, load_embed_and_lm_head, DenseMlpWeights, QkvWeight,
};
use crate::moe::{
    alloc_hot_experts, populate_slot_table, upload_initial_hot_experts, MoeExecConfig, MoeExecMode,
    MoeExecutor, OwnedLayerExperts, PREFILL_CHUNK_M,
};
use crate::policy::hot_order::{
    hot_order_cache_path, seed_layer_hot_order, try_load_persisted_hot_order, PersistedHotOrder,
};
use crate::policy::{ExpertResidencyConfig, ExpertResidencyTracker};
use crate::EngineError;

use super::gdn::{load_gdn_mixer_pass, load_gqa256_mixer_pass};
use super::moe_budget::{projection_bytes, resolve_vram_budget};
use super::types::{
    gdn_slot_state_bytes, plan_to_paged_config, PagedCausalOptions, PagedCausalTarget,
    PagedCausalWorkspace, PagedChannelMixer, PagedLayerWeights, PagedPlanMeta, PagedTokenMixer,
    PagedWsFlags, MAX_GDN_BATCH_SIZE, MAX_PAGED_CAUSAL_BATCH_SIZE,
};

struct ProbedMoeLayout {
    gu_quant: ExpertQuant,
    dn_quant: ExpertQuant,
    lens: ExpertByteLens,
    projections: usize,
    expert_total_bytes: usize,
}

struct MoeResidencyInit {
    vram_cap_bytes: u64,
    hot_cap: usize,
    shared_kv_pages: usize,
    hot_order_path: Option<PathBuf>,
    persisted: Option<PersistedHotOrder>,
    residency: ExpertResidencyTracker,
}

struct UploadPlanCtx<'a> {
    source: &'a CheckpointSource,
    plan: &'a ModelPlan,
    cfg: &'a ModelConfig,
    meta: &'a PagedPlanMeta,
    proj_fb: TensorDType,
    fp8_block: (usize, usize),
    moe_quant: MoeQuantMode,
    moe_layout: Option<&'a ProbedMoeLayout>,
    hot_cap: usize,
    identity_order: &'a [u32],
    persisted: Option<&'a PersistedHotOrder>,
}

struct UploadedWeights {
    arena: DeviceArena,
    final_norm: DevSlice,
    layers: Vec<PagedLayerWeights>,
    host_layers: Vec<OwnedLayerExperts>,
    ws_flags: PagedWsFlags,
    need_f16_dense: bool,
}

impl PagedCausalTarget {
    /// Inspects a Safetensors or GGUF checkpoint, lowers it to a [`ModelPlan`], and loads it.
    pub(crate) fn load(model_path: &Path, opts: &PagedCausalOptions) -> Result<Self, EngineError> {
        validate_options(opts)?;
        let manifest = inspect_model_path(model_path)?;
        let source = CheckpointSource::open(model_path)?;
        let mut cfg = manifest.config;
        cfg.validate()?;
        if !matches!(
            cfg.family,
            ModelFamily::Qwen3Dense | ModelFamily::Qwen38Dense | ModelFamily::HybridMoe
        ) {
            return Err(EngineError::Runtime(format!(
                "PagedCausalRunner does not support model family `{}`",
                cfg.family.as_str()
            )));
        }
        cfg.normalize_active_vocab();

        let mut plan = ModelPlan::from_config(&cfg)?;
        plan.tensor_map
            .layer_prefix
            .clone_from(&manifest.layer_prefix);
        plan.tensor_map.final_norm_key = resolve_final_norm_key(&source, &manifest.layer_prefix)?;
        let (embed_key, lm_head_key) = if let Some(loader) = source.as_safetensors() {
            let (e, l) = embed_and_lm_keys(loader, &cfg)?;
            (e.to_owned(), l.map(str::to_owned))
        } else {
            (
                "token_embd.weight".to_owned(),
                (!cfg.tie_word_embeddings).then(|| "output.weight".to_owned()),
            )
        };
        plan.tensor_map.embed_key = embed_key;
        plan.tensor_map.lm_head_key = lm_head_key;
        plan.quant.lm_head = manifest.lm_head_dtype;
        plan.quant.fp8_block_size = Some(manifest.fp8_block_size.0 as u32);
        for layer in &mut plan.layers {
            if let TokenMixerSpec::Gqa {
                ref mut qk_norm, ..
            } = layer.token_mixer
            {
                let lp = format!("{}{}", plan.tensor_map.layer_prefix, layer.layer_idx);
                *qk_norm = source.has(&format!("{lp}.self_attn.q_norm.weight"))
                    && source.has(&format!("{lp}.self_attn.k_norm.weight"));
            }
        }
        Self::load_internal(
            model_path,
            &source,
            &plan,
            Some(&manifest.fingerprint),
            manifest.fp8_block_size,
            manifest.moe_quant,
            opts,
        )
    }

    /// Loads any Tier-1 [`ModelPlan`] (GQA-128, GQA-256 + GDN, DenseMlp, or SparseMoE).
    pub(crate) fn load_from_plan(
        model_path: &Path,
        plan: &ModelPlan,
        fingerprint: Option<&str>,
        opts: &PagedCausalOptions,
    ) -> Result<Self, EngineError> {
        validate_options(opts)?;
        let source = CheckpointSource::open(model_path)?;
        let fp8_block = plan
            .quant
            .fp8_block_size
            .map_or((128, 128), |b| (b as usize, b as usize));
        Self::load_internal(
            model_path,
            &source,
            plan,
            fingerprint,
            fp8_block,
            moe_quant_from_plan(plan),
            opts,
        )
    }

    fn load_internal(
        model_path: &Path,
        source: &CheckpointSource,
        plan: &ModelPlan,
        fingerprint: Option<&str>,
        fp8_block: (usize, usize),
        moe_quant: MoeQuantMode,
        opts: &PagedCausalOptions,
    ) -> Result<Self, EngineError> {
        let t0 = Instant::now();
        let (cfg, meta) = plan_to_paged_config(plan)?;
        xedeek_hf::precision::validate_precision(cfg.family, opts.weight_precision)?;
        if meta.num_moe_layers > 0 && opts.weight_precision == WeightPrecision::Native {
            if let Some(loader) = source.as_safetensors() {
                xedeek_hf::require_packed_experts(
                    loader,
                    &plan.tensor_map.layer_prefix,
                    cfg.num_hidden_layers as usize,
                    cfg.num_experts as usize,
                )?;
            }
        }
        let max_ctx = opts.max_ctx.clamp(1, cfg.max_position_embeddings as usize);
        let prefill_chunk_m = opts.prefill_chunk_m.clamp(1, PREFILL_CHUNK_M);
        let (proj_fb, head_fb, units, moe_layout) =
            probe_layout(source, plan, &cfg, &meta, moe_quant, opts)?;

        let ctx = L0Context::new()?;
        let base_fp = format!(
            "{}|weights={}",
            fingerprint.unwrap_or_default(),
            opts.weight_precision
        );
        let mut moe_init = moe_layout
            .as_ref()
            .map(|ml| {
                init_moe_residency(
                    &cfg,
                    opts,
                    &base_fp,
                    ml,
                    max_ctx,
                    ctx.device_info().total_vram_bytes,
                )
            })
            .transpose()?;
        let mut runtime = L0Runtime::new(ctx.clone());
        let catalog = KernelCatalog::load_units_from_dir(&ctx, &opts.kernels_dir, &units)?;
        let list = runtime.compute()?;

        let identity_order: Vec<u32> = (0..cfg.num_experts).collect();
        let (hot_cap, persisted, residency) = match moe_init.as_mut() {
            Some(mi) => (mi.hot_cap, mi.persisted.take(), Some(&mut mi.residency)),
            None => (0, None, None),
        };
        let up = upload_paged_weights(
            &ctx,
            list,
            &UploadPlanCtx {
                source,
                plan,
                cfg: &cfg,
                meta: &meta,
                proj_fb,
                fp8_block,
                moe_quant,
                moe_layout: moe_layout.as_ref(),
                hot_cap,
                identity_order: &identity_order,
                persisted: persisted.as_ref(),
            },
            residency,
        )?;
        let (embed_tokens_f16, lm_head) = load_embed_and_lm_head(
            source,
            &ctx,
            list,
            Some(&plan.tensor_map),
            head_fb,
            fp8_block,
            &cfg,
            MAX_VERIFY_M,
        )?;
        let head_quant = WeightQuant::from_tensor_dtype(lm_head.dtype())?;
        if up.need_f16_dense || head_quant == WeightQuant::F16 {
            catalog.hot_kernel(HotKernel::DenseF16)?;
        }
        Self::finish_load(
            model_path,
            &cfg,
            &meta,
            runtime,
            catalog,
            embed_tokens_f16,
            lm_head,
            head_quant,
            up,
            moe_init,
            moe_layout.as_ref(),
            (max_ctx, prefill_chunk_m),
            &base_fp,
            opts,
            t0,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "allocates KV pool, GDN states, workspace, MoeExecutor, and NVMe cache for loaded weights"
    )]
    fn finish_load(
        model_path: &Path,
        cfg: &ModelConfig,
        meta: &PagedPlanMeta,
        mut runtime: L0Runtime,
        catalog: KernelCatalog,
        embed_tokens_f16: Vec<u8>,
        lm_head: crate::lm_head::LmHeadDevice,
        head_quant: WeightQuant,
        mut up: UploadedWeights,
        mut moe_init: Option<MoeResidencyInit>,
        moe_layout: Option<&ProbedMoeLayout>,
        (max_ctx, prefill_chunk_m): (usize, usize),
        base_fp: &str,
        opts: &PagedCausalOptions,
        t0: Instant,
    ) -> Result<Self, EngineError> {
        let ctx = runtime.context().clone();
        let list = runtime.compute()?;
        let (eff_kv_quant, max_slots, kv) =
            alloc_kv_pool(&ctx, cfg, meta, moe_init.as_ref(), max_ctx, opts)?;
        let (d_gdn_conv_states, d_gdn_rec_states, gdn_stage_b) =
            alloc_gdn_slot_states(&ctx, list, cfg, meta.num_gdn_layers, max_slots)?;
        let (ws_arena, ws) = PagedCausalWorkspace::allocate(
            &ctx,
            list,
            cfg,
            meta,
            (max_ctx, prefill_chunk_m),
            up.ws_flags,
        )?;
        let moe_exec = build_moe_executor(
            &ctx,
            list,
            cfg,
            meta.num_moe_layers,
            moe_init.as_mut(),
            moe_layout,
            std::mem::take(&mut up.host_layers),
            prefill_chunk_m,
            opts,
        )?;
        let weight_label = compute_weight_label(head_quant, &up.layers);
        let hf_fingerprint = format!(
            "{base_fp}|actual={weight_label}|head={}",
            head_quant.label()
        );
        let (nvme_cache, nvme_stage) = open_paged_nvme(
            &ctx,
            cfg,
            opts,
            &hf_fingerprint,
            eff_kv_quant,
            max_ctx,
            kv.bytes_per_page().max(gdn_stage_b),
        )?;
        let gdn_vram: usize = d_gdn_conv_states
            .iter()
            .chain(&d_gdn_rec_states)
            .map(DeviceBuffer::len)
            .sum();
        let vram_used_bytes =
            (up.arena.total_allocated_bytes() + ws_arena.total_allocated_bytes() + gdn_vram) as u64
                + ws.extra_vram_bytes()
                + kv.vram_bytes()
                + lm_head.vram_bytes();
        let moe_layer_indices = up
            .layers
            .iter()
            .enumerate()
            .filter_map(|(i, lw)| {
                matches!(lw.channel, PagedChannelMixer::HybridMoe { .. }).then_some(i)
            })
            .collect();
        let model_name = model_path.file_name().map_or_else(
            || cfg.family.as_str().into(),
            |s| s.to_string_lossy().into_owned(),
        );
        Ok(Self {
            model_name,
            weight_label,
            hf_fingerprint,
            cfg: *cfg,
            runtime,
            catalog,
            embed_tokens_f16,
            max_ctx,
            prefill_chunk_m,
            num_gdn_layers: meta.num_gdn_layers,
            vram_cap_bytes: moe_init.as_ref().map_or(0, |m| m.vram_cap_bytes),
            weight_arena: up.arena,
            ws_arena,
            final_norm: up.final_norm,
            lm_head,
            kv,
            nvme_cache,
            eagle3: None,
            eagle3_nvme: None,
            nvme_stage,
            last_slot_argmax: vec![None; max_slots],
            d_gdn_conv_states,
            d_gdn_rec_states,
            spec_rollback: None,
            aux: AuxCaptureBuf::new(),
            layers: up.layers,
            ws,
            moe_exec,
            moe_layer_indices,
            moe_top_p: opts.moe_top_p,
            moe_min_k: opts.moe_min_k as i32,
            total_layer_tokens: 0,
            hot_order_path: moe_init.and_then(|m| m.hot_order_path),
            vram_used_bytes,
            load_ms: t0.elapsed().as_secs_f64() * 1000.0,
            last_verify_pos_start: 0,
            last_verify_m: 0,
        })
    }

    pub(crate) fn load_with_dflash2(
        model_path: &Path,
        draft_path: &Path,
        opts: &PagedCausalOptions,
    ) -> Result<(Self, DFlash2Runner), EngineError> {
        xedeek_hf::precision::require_w4_draft(opts.weight_precision)?;
        let mut target = Self::load(model_path, opts)?;
        let dflash2 = crate::models::causal::load_dflash2_for_target(
            &mut target.runtime,
            &target.lm_head,
            &target.cfg,
            draft_path,
            model_path,
            target.max_ctx,
        )?;
        Ok((target, dflash2))
    }

    pub(crate) fn load_with_eagle3(
        model_path: &Path,
        draft_path: &Path,
        opts: &PagedCausalOptions,
        spec_cfg: SpecDecodeConfig,
    ) -> Result<Self, EngineError> {
        if !(1..=7).contains(&spec_cfg.draft_k) {
            return Err(EngineError::InvalidInput(format!(
                "EAGLE-3 draft_k must be in 1..=7 (got {})",
                spec_cfg.draft_k
            )));
        }
        xedeek_hf::precision::require_w4_draft(opts.weight_precision)?;
        let mut target = Self::load(model_path, opts)?;
        let ctx = target.runtime.context().clone();
        let list = target.runtime.compute()?;
        let eagle = Eagle3Drafter::load(
            &ctx,
            list,
            draft_path,
            &target.cfg,
            target.max_ctx,
            opts.kv_quant,
        )?;
        let fp = format!(
            "qwen3-eagle3|target={}|draft={}|kv={:?}|ctx={}",
            target.hf_fingerprint,
            eagle.fingerprint(),
            opts.kv_quant,
            eagle.max_ctx
        );
        target.eagle3_nvme = Some(target.nvme_cache.with_fingerprint(fp));
        target.eagle3 = Some(Box::new((eagle, spec_cfg)));
        Ok(target)
    }
}

fn validate_options(opts: &PagedCausalOptions) -> Result<(), EngineError> {
    if opts.max_ctx == 0 || opts.prefill_chunk_m == 0 || !(0.0..=1.0).contains(&opts.moe_top_p) {
        return Err(EngineError::InvalidInput(
            "invalid PagedCausalOptions bounds (max_ctx/prefill_chunk_m must be > 0, moe_top_p in 0..=1)".into(),
        ));
    }
    Ok(())
}

fn resolve_final_norm_key(
    source: &CheckpointSource,
    layer_prefix: &str,
) -> Result<String, EngineError> {
    let candidates = if layer_prefix.starts_with("model.language_model.") {
        ["model.language_model.norm.weight", "model.norm.weight"]
    } else {
        ["model.norm.weight", "model.language_model.norm.weight"]
    };
    source
        .find_first(&candidates)
        .map(str::to_owned)
        .ok_or_else(|| EngineError::Runtime("missing final norm.weight in checkpoint".into()))
}

fn moe_quant_from_plan(plan: &ModelPlan) -> MoeQuantMode {
    for l in &plan.layers {
        if let ChannelMixerSpec::SparseMoe {
            gu_dtype, dn_dtype, ..
        } = l.channel_mixer
        {
            return match (gu_dtype, dn_dtype) {
                (TensorDType::W3A16G64, TensorDType::W3A16G64) => MoeQuantMode::W3a16G64,
                (TensorDType::W3A16G64, _) => MoeQuantMode::W3GuW4Dn,
                (TensorDType::W4A16G32Asym, _) | (_, TensorDType::W4A16G32Asym) => {
                    MoeQuantMode::W4a16G32Asym
                }
                _ => MoeQuantMode::W4a16G128,
            };
        }
    }
    MoeQuantMode::W4a16G128
}

fn alloc_kv_pool(
    ctx: &L0Context,
    cfg: &ModelConfig,
    meta: &PagedPlanMeta,
    moe_init: Option<&MoeResidencyInit>,
    max_ctx: usize,
    opts: &PagedCausalOptions,
) -> Result<(KvQuantMode, usize, PagedKvDevice), EngineError> {
    let eff_kv_quant = if meta.num_gdn_layers > 0 {
        KvQuantMode::Q8_0
    } else {
        opts.kv_quant
    };
    let max_slots = opts.max_batch_size.clamp(
        1,
        if meta.num_gdn_layers > 0 {
            MAX_GDN_BATCH_SIZE
        } else {
            MAX_PAGED_CAUSAL_BATCH_SIZE
        },
    );
    let total_kv_pages = moe_init.map_or_else(
        || max_ctx.div_ceil(KV_PAGE_TOKENS) * max_slots,
        |m| m.shared_kv_pages,
    );
    let kv = PagedKvDevice::new_with_shared_pool(
        ctx,
        PagedKvConfig {
            num_kv_layers: meta.num_kv_layers.max(1),
            num_kv_heads: cfg.num_key_value_heads as usize,
            head_dim: cfg.head_dim as usize,
            max_ctx,
            kv_quant: eff_kv_quant,
        },
        max_slots,
        total_kv_pages,
    )?;
    Ok((eff_kv_quant, max_slots, kv))
}

#[expect(
    clippy::too_many_arguments,
    reason = "constructs optional MoeExecutor from probed layout, residency tracker, and host banks"
)]
fn build_moe_executor(
    ctx: &L0Context,
    list: &mut ImmediateList,
    cfg: &ModelConfig,
    num_moe_layers: usize,
    moe_init: Option<&mut MoeResidencyInit>,
    moe_layout: Option<&ProbedMoeLayout>,
    host_layers: Vec<OwnedLayerExperts>,
    prefill_chunk_m: usize,
    opts: &PagedCausalOptions,
) -> Result<Option<MoeExecutor>, EngineError> {
    let (Some(mi), Some(ml)) = (moe_init, moe_layout) else {
        return Ok(None);
    };
    let h_slot_table =
        populate_slot_table(&mi.residency, num_moe_layers, cfg.num_experts as usize)?;
    let residency = std::mem::replace(
        &mut mi.residency,
        ExpertResidencyTracker::new(ExpertResidencyConfig::default())?,
    );
    Ok(Some(MoeExecutor::new(
        ctx,
        list,
        MoeExecConfig {
            dn_split_k: 1,
            mode: MoeExecMode::Standard {
                use_dynamic_keff: true,
                enable_verify_batch: true,
            },
            ..MoeExecConfig::from_model_cfg(
                cfg,
                mi.hot_cap,
                (ml.gu_quant, ml.dn_quant),
                prefill_chunk_m,
                opts.enable_eplb,
            )
        },
        residency,
        host_layers,
        opts.cpu_threads,
        h_slot_table,
    )?))
}

type ProbedTuple = (
    TensorDType,
    TensorDType,
    Vec<KernelUnit>,
    Option<ProbedMoeLayout>,
);

fn probe_layout(
    source: &CheckpointSource,
    plan: &ModelPlan,
    cfg: &ModelConfig,
    meta: &PagedPlanMeta,
    moe_quant: MoeQuantMode,
    opts: &PagedCausalOptions,
) -> Result<ProbedTuple, EngineError> {
    let (proj_fb, head_fb) = if meta.num_gdn_layers > 0 {
        let fb = if opts.weight_precision == WeightPrecision::W4 {
            TensorDType::W4A16G128
        } else {
            TensorDType::F16
        };
        (fb, fb)
    } else {
        xedeek_hf::precision::dense_targets(opts.weight_precision)
    };
    let lm_prefix = plan
        .tensor_map
        .lm_head_key
        .as_deref()
        .unwrap_or(&plan.tensor_map.embed_key)
        .trim_end_matches(".weight");
    let eff_lm_dt = if source.is_gguf() {
        plan.quant.lm_head
    } else {
        source.probe_linear_dtype(lm_prefix, head_fb)?
    };
    let (mut need_w4_g32, mut need_q8_mlp) = (eff_lm_dt == TensorDType::W4A16G32Asym, false);
    let (mut layer_attn_dtypes, mut extra_bias_bytes) = (Vec::new(), 0usize);
    let (qkv_dim, num_experts) = (cfg.qkv_dim() as usize, cfg.num_experts as usize);

    for layer in &plan.layers {
        let lp = format!("{}{}", plan.tensor_map.layer_prefix, layer.layer_idx);
        if matches!(layer.token_mixer, TokenMixerSpec::Gqa { .. }) {
            let (qp, kp, vp) = (
                format!("{lp}.self_attn.q_proj"),
                format!("{lp}.self_attn.k_proj"),
                format!("{lp}.self_attn.v_proj"),
            );
            let qkv_dt = source.probe_qkv_dtype(&qp, &kp, &vp, proj_fb)?;
            let o_dt = source.probe_linear_dtype(&format!("{lp}.self_attn.o_proj"), proj_fb)?;
            need_w4_g32 |= qkv_dt == TensorDType::W4A16G32Asym || o_dt == TensorDType::W4A16G32Asym;
            if meta.num_moe_layers > 0 {
                let has_qkv_b = source.has(&format!("{qp}.bias"))
                    || source.has(&format!("{kp}.bias"))
                    || source.has(&format!("{vp}.bias"));
                extra_bias_bytes += usize::from(has_qkv_b) * qkv_dim * 2
                    + usize::from(source.has(&format!("{lp}.mlp.gate.bias"))) * num_experts * 4;
                layer_attn_dtypes.push((qkv_dt, o_dt));
            }
        }
        if matches!(layer.channel_mixer, ChannelMixerSpec::DenseMlp { .. }) {
            let gu_dt = source.probe_gate_up_dtype(
                &format!("{lp}.mlp.gate_proj"),
                &format!("{lp}.mlp.up_proj"),
                proj_fb,
            )?;
            let dn_dt = source.probe_linear_dtype(&format!("{lp}.mlp.down_proj"), proj_fb)?;
            need_w4_g32 |= gu_dt == TensorDType::W4A16G32Asym || dn_dt == TensorDType::W4A16G32Asym;
            need_q8_mlp |= gu_dt == TensorDType::Q8_0;
        }
    }
    let moe = (meta.num_moe_layers > 0)
        .then(|| {
            probe_moe_layout(
                source,
                plan,
                cfg,
                moe_quant,
                eff_lm_dt,
                layer_attn_dtypes,
                extra_bias_bytes,
            )
        })
        .transpose()?;
    let units = select_kernel_units(
        meta,
        moe.as_ref(),
        eff_lm_dt,
        need_w4_g32,
        need_q8_mlp,
        opts.max_batch_size,
    );
    Ok((proj_fb, head_fb, units, moe))
}

fn probe_moe_layout(
    source: &CheckpointSource,
    plan: &ModelPlan,
    cfg: &ModelConfig,
    moe_quant: MoeQuantMode,
    eff_lm_dt: TensorDType,
    layer_attn_dtypes: Vec<(TensorDType, TensorDType)>,
    extra_bias_bytes: usize,
) -> Result<ProbedMoeLayout, EngineError> {
    let first_moe = plan
        .layers
        .iter()
        .position(|l| matches!(l.channel_mixer, ChannelMixerSpec::SparseMoe { .. }))
        .unwrap_or(0);
    let (gu_dt, dn_dt) =
        source.probe_expert_dtypes(&plan.tensor_map.layer_prefix, first_moe, moe_quant)?;
    let (gu_quant, dn_quant) = (
        ExpertQuant::from_tensor_dtype(gu_dt)?,
        ExpertQuant::from_tensor_dtype(dn_dt)?,
    );
    let lens = ExpertByteLens::compute(
        gu_quant,
        dn_quant,
        cfg.hidden_size as usize,
        cfg.moe_intermediate_size as usize,
    );
    let expert_gs_bytes = usize::from(gu_quant == ExpertQuant::Nvfp4G16) * 8
        + usize::from(dn_quant == ExpertQuant::Nvfp4G16) * 4;
    let lm_rows = if source.is_gguf() {
        (cfg.vocab_size as usize).next_multiple_of(64)
    } else {
        cfg.vocab_size as usize
    };
    let projections =
        projection_bytes(cfg, lm_rows, eff_lm_dt, layer_attn_dtypes)? + extra_bias_bytes;
    Ok(ProbedMoeLayout {
        gu_quant,
        dn_quant,
        lens,
        projections,
        expert_total_bytes: lens.total_bytes() + expert_gs_bytes,
    })
}

fn select_kernel_units(
    meta: &PagedPlanMeta,
    moe: Option<&ProbedMoeLayout>,
    eff_lm_dt: TensorDType,
    need_w4_g32: bool,
    need_q8_mlp: bool,
    max_batch_size: usize,
) -> Vec<KernelUnit> {
    let mut units = vec![
        KernelUnit::W4a16Gemv,
        KernelUnit::NormsRope,
        KernelUnit::EmbedSample,
        KernelUnit::FlashAttn,
        KernelUnit::Nvfp4,
    ];
    if meta.num_gdn_layers > 0 {
        units.extend_from_slice(&[
            KernelUnit::HcQsaPle,
            KernelUnit::GatedDeltanet,
            KernelUnit::GqaRope,
        ]);
    }
    if let Some(m) = moe {
        if !units.contains(&KernelUnit::HcQsaPle) {
            units.push(KernelUnit::HcQsaPle);
        }
        units.push(KernelUnit::MoeW4a16);
        if m.gu_quant == ExpertQuant::W4A16G32Asym || m.dn_quant == ExpertQuant::W4A16G32Asym {
            units.push(KernelUnit::MoeW4a16G32Asym);
        }
        if m.gu_quant == ExpertQuant::W3A16G64 || m.dn_quant == ExpertQuant::W3A16G64 {
            units.push(KernelUnit::MoeW3a16);
        }
    }
    if need_w4_g32 {
        units.push(KernelUnit::W4a16G32Asym);
    }
    if need_q8_mlp {
        units.push(KernelUnit::Mla);
    }
    if matches!(eff_lm_dt, TensorDType::F16 | TensorDType::Q8_0) || max_batch_size > 1 {
        units.push(KernelUnit::Dflash2);
    }
    units
}

fn init_moe_residency(
    cfg: &ModelConfig,
    opts: &PagedCausalOptions,
    fingerprint: &str,
    ml: &ProbedMoeLayout,
    max_ctx: usize,
    device_vram_bytes: u64,
) -> Result<MoeResidencyInit, EngineError> {
    let budget = resolve_vram_budget(
        cfg,
        opts,
        ml.projections,
        ml.expert_total_bytes,
        max_ctx,
        device_vram_bytes,
    )?;
    let (n_layers, num_experts) = (cfg.num_hidden_layers as usize, cfg.num_experts as usize);
    let hot_order_path = opts
        .kv_cache_dir
        .as_deref()
        .filter(|_| budget.hot_cap < num_experts)
        .map(|d| hot_order_cache_path(d, fingerprint));
    let persisted = hot_order_path
        .as_deref()
        .and_then(|p| try_load_persisted_hot_order(p, n_layers, num_experts));
    let mut residency = ExpertResidencyTracker::new(ExpertResidencyConfig {
        num_layers: cfg.num_hidden_layers,
        num_experts: cfg.num_experts,
        hot_capacity: budget.hot_cap as u32,
        halve_interval: 384,
        rebalance_interval: 6,
        cooldown_steps: 16,
        max_swaps_per_rebalance: 1,
        hysteresis_ratio: 1.5,
        min_freq_margin: 5,
        ..Default::default()
    })?;
    if let Some(counts) = persisted.as_ref().and_then(|p| p.counts_by_eid.as_deref()) {
        residency.seed_lifetime_counts(counts, 10_000_000);
    }
    Ok(MoeResidencyInit {
        vram_cap_bytes: budget.vram_cap_bytes,
        hot_cap: budget.hot_cap,
        shared_kv_pages: budget.shared_kv_pages,
        hot_order_path,
        persisted,
        residency,
    })
}

fn upload_paged_weights(
    ctx: &L0Context,
    list: &mut ImmediateList,
    uc: &UploadPlanCtx<'_>,
    mut residency: Option<&mut ExpertResidencyTracker>,
) -> Result<UploadedWeights, EngineError> {
    let hidden = uc.cfg.hidden_size as usize;
    let mut host_layers = Vec::with_capacity(uc.meta.num_moe_layers);
    let tp = run_two_pass(
        ctx,
        list,
        DeviceArena::for_device(ctx),
        Some(uc.source),
        uc.fp8_block,
        |p| {
            let final_norm = p.norm(
                &uc.plan.tensor_map.final_norm_key,
                uc.meta.norm_add_one,
                hidden,
            )?;
            let mut layers = Vec::with_capacity(uc.plan.layers.len());
            let (mut kv_seq, mut gdn_seq, mut moe_seq) = (0usize, 0usize, 0usize);
            for layer in &uc.plan.layers {
                let lp = format!("{}{}", uc.plan.tensor_map.layer_prefix, layer.layer_idx);
                let attn_norm = p.norm(
                    &format!("{lp}.input_layernorm.weight"),
                    uc.meta.norm_add_one,
                    hidden,
                )?;
                let token = load_token_mixer_pass(
                    p,
                    uc,
                    &lp,
                    &layer.token_mixer,
                    &mut kv_seq,
                    &mut gdn_seq,
                )?;
                let mlp_norm = p.norm(
                    &format!("{lp}.post_attention_layernorm.weight"),
                    uc.meta.norm_add_one,
                    hidden,
                )?;
                let channel = load_channel_mixer_pass(
                    p,
                    uc,
                    &lp,
                    layer.layer_idx as usize,
                    &layer.channel_mixer,
                    &mut moe_seq,
                    residency.as_deref_mut(),
                    &mut host_layers,
                )?;
                layers.push(PagedLayerWeights {
                    attn_norm,
                    token,
                    mlp_norm,
                    channel,
                });
            }
            Ok((final_norm, layers))
        },
    )?;
    let (final_norm, layers) = tp.value;
    Ok(UploadedWeights {
        arena: tp.arena,
        final_norm,
        layers,
        host_layers,
        need_f16_dense: tp.need_f16_dense,
        ws_flags: PagedWsFlags {
            need_mlp_up: tp.need_mlp_up,
            need_qkv_planar: tp.need_qkv_planar,
            need_nvfp4_seq: tp.need_nvfp4_seq,
        },
    })
}

fn load_token_mixer_pass(
    p: &mut WeightPass<'_>,
    uc: &UploadPlanCtx<'_>,
    lp: &str,
    spec: &TokenMixerSpec,
    kv_seq: &mut usize,
    gdn_seq: &mut usize,
) -> Result<PagedTokenMixer, EngineError> {
    let (hidden, q_dim, qkv_dim) = (
        uc.cfg.hidden_size as usize,
        uc.cfg.q_dim() as usize,
        uc.cfg.qkv_dim() as usize,
    );
    match *spec {
        TokenMixerSpec::Gqa {
            head_dim: 128,
            qk_norm,
            ..
        } => {
            let kv_layer_idx = *kv_seq;
            *kv_seq += 1;
            Ok(PagedTokenMixer::Gqa128 {
                kv_layer_idx,
                qkv: QkvWeight::load_pass(p, lp, qkv_dim, hidden, uc.proj_fb)?,
                q_norm: p.norm_if(
                    qk_norm,
                    &format!("{lp}.self_attn.q_norm.weight"),
                    uc.meta.norm_add_one,
                    128,
                )?,
                k_norm: p.norm_if(
                    qk_norm,
                    &format!("{lp}.self_attn.k_norm.weight"),
                    uc.meta.norm_add_one,
                    128,
                )?,
                o_proj: p.linear_probed(
                    &format!("{lp}.self_attn.o_proj"),
                    uc.proj_fb,
                    hidden,
                    q_dim,
                )?,
            })
        }
        TokenMixerSpec::Gqa {
            head_dim: 256,
            qk_norm,
            interleaved_q_gate,
            output_gate,
            ..
        } => {
            let kv_layer_idx = *kv_seq;
            *kv_seq += 1;
            load_gqa256_mixer_pass(
                p,
                uc.source.as_safetensors(),
                uc.cfg,
                uc.proj_fb,
                lp,
                kv_layer_idx,
                (
                    qk_norm,
                    uc.meta.norm_add_one,
                    interleaved_q_gate,
                    output_gate,
                ),
            )
        }
        TokenMixerSpec::Gdn { gate_type, .. } => {
            let loader = uc.source.as_safetensors().ok_or_else(|| {
                EngineError::Runtime(
                    "GDN checkpoints currently require a Safetensors directory".into(),
                )
            })?;
            let gdn_layer_idx = *gdn_seq;
            *gdn_seq += 1;
            Ok(PagedTokenMixer::Gdn(load_gdn_mixer_pass(
                p,
                loader,
                uc.cfg,
                uc.proj_fb,
                lp,
                gdn_layer_idx,
                gate_type,
            )?))
        }
        ref other => Err(EngineError::InvalidInput(format!(
            "unsupported token mixer: {other:?}"
        ))),
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "two-pass channel mixer loader dispatching DenseMlp vs SparseMoe with residency tracker"
)]
fn load_channel_mixer_pass(
    p: &mut WeightPass<'_>,
    uc: &UploadPlanCtx<'_>,
    lp: &str,
    layer_idx: usize,
    spec: &ChannelMixerSpec,
    moe_seq: &mut usize,
    residency: Option<&mut ExpertResidencyTracker>,
    host_layers: &mut Vec<OwnedLayerExperts>,
) -> Result<PagedChannelMixer, EngineError> {
    let hidden = uc.cfg.hidden_size as usize;
    match *spec {
        ChannelMixerSpec::DenseMlp {
            intermediate_size, ..
        } => Ok(PagedChannelMixer::Dense {
            mlp: DenseMlpWeights::load_pass(p, lp, intermediate_size as usize, hidden, uc.proj_fb)?,
            inter: intermediate_size as i32,
        }),
        ChannelMixerSpec::SparseMoe { .. } => {
            let ml = uc
                .moe_layout
                .ok_or_else(|| EngineError::Runtime("missing probed MoE layout".into()))?;
            let moe_layer_idx = *moe_seq;
            *moe_seq += 1;
            let num_experts = uc.cfg.num_experts as usize;
            let (router_w, rw_f16) =
                p.f16_and_keep(&format!("{lp}.mlp.gate.weight"), num_experts * hidden)?;
            let (router_bias, rb_vals) = p.f32_and_keep_if(
                uc.source.has(&format!("{lp}.mlp.gate.bias")),
                &format!("{lp}.mlp.gate.bias"),
                num_experts,
            )?;
            let hot_experts =
                alloc_hot_experts(p, uc.hot_cap, ml.lens, (ml.gu_quant, ml.dn_quant))?;
            if p.is_upload() {
                let residency = residency
                    .ok_or_else(|| EngineError::Runtime("missing MoE residency tracker".into()))?;
                if uc.hot_cap == num_experts {
                    residency.init_hot_order(moe_layer_idx as u32, uc.identity_order)?;
                } else {
                    seed_layer_hot_order(
                        residency,
                        moe_layer_idx,
                        num_experts,
                        hidden,
                        &rw_f16,
                        rb_vals.as_deref(),
                        uc.persisted,
                    )?;
                }
                let (gu_bank, dn_bank) = uc.source.load_moe_experts_layer(
                    &uc.plan.tensor_map.layer_prefix,
                    layer_idx,
                    num_experts,
                    uc.cfg.moe_intermediate_size as usize,
                    hidden,
                    uc.moe_quant,
                    uc.fp8_block,
                )?;
                if uc.hot_cap > 0 {
                    let owners = residency.slot_owner(moe_layer_idx as u32)?;
                    p.upload_with(|arena, list, ring| {
                        upload_initial_hot_experts(
                            arena,
                            list,
                            ring,
                            &hot_experts,
                            &owners[..uc.hot_cap],
                            &gu_bank,
                            &dn_bank,
                            ml.lens,
                        )
                    })?;
                }
                host_layers.push(if uc.hot_cap < num_experts {
                    OwnedLayerExperts::from_banks(gu_bank, dn_bank)
                } else {
                    OwnedLayerExperts::default()
                });
            }
            Ok(PagedChannelMixer::HybridMoe {
                moe_layer_idx,
                router_w,
                router_bias,
                hot_experts,
            })
        }
    }
}

fn alloc_gdn_slot_states(
    ctx: &L0Context,
    list: &mut ImmediateList,
    cfg: &ModelConfig,
    num_gdn_layers: usize,
    max_slots: usize,
) -> Result<(Vec<DeviceBuffer>, Vec<DeviceBuffer>, usize), EngineError> {
    if num_gdn_layers == 0 {
        return Ok((Vec::new(), Vec::new(), NVME_STAGE_CAP_BYTES));
    }
    let (conv_b, rec_b) = gdn_slot_state_bytes(
        num_gdn_layers,
        cfg.gdn_qkv_dim() as usize,
        cfg.gdn_num_v_heads as usize,
        cfg.gdn_head_dim as usize,
    );
    let (mut conv, mut rec) = (Vec::with_capacity(max_slots), Vec::with_capacity(max_slots));
    for _ in 0..max_slots {
        let (mut c, mut r) = (
            DeviceBuffer::alloc_aligned(ctx, conv_b)?,
            DeviceBuffer::alloc_aligned(ctx, rec_b)?,
        );
        list.fill_zero_at(&mut c, 0, conv_b, None, &[])?;
        list.fill_zero_at(&mut r, 0, rec_b, None, &[])?;
        conv.push(c);
        rec.push(r);
    }
    list.synchronize()?;
    let stage = conv_b
        .min(NVME_STAGE_CAP_BYTES)
        .max(rec_b.min(NVME_STAGE_CAP_BYTES))
        .max(64 * 1024);
    Ok((conv, rec, stage))
}

fn compute_weight_label(head: WeightQuant, layers: &[PagedLayerWeights]) -> &'static str {
    let mut projs = Vec::with_capacity(layers.len() * 5);
    for lw in layers {
        lw.token.push_projection_quants(&mut projs);
        if let PagedChannelMixer::Dense { mlp, .. } = &lw.channel {
            projs.extend_from_slice(&mlp.formats());
        }
    }
    dense_weight_label(head, projs.into_iter())
}

fn open_paged_nvme(
    ctx: &L0Context,
    cfg: &ModelConfig,
    opts: &PagedCausalOptions,
    hf_fingerprint: &str,
    eff_kv_quant: KvQuantMode,
    max_ctx: usize,
    stage_bytes: usize,
) -> Result<(NvmeStateCache, Option<PinnedHostBuffer>), EngineError> {
    let fp = format!(
        "{}|fp={hf_fingerprint}|paged-kv-v2={eff_kv_quant:?}|ctx={max_ctx}|l={}|h={}",
        cfg.family.as_str(),
        cfg.num_hidden_layers,
        cfg.hidden_size
    );
    NvmeStateCache::open_staged(
        (
            opts.kv_cache_dir.as_deref(),
            opts.kv_cache_disk_gb,
            opts.kv_cache_ttl_hours,
        ),
        fp,
        ctx,
        stage_bytes,
    )
}
