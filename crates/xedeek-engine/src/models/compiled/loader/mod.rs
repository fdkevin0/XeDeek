//! Unified 2-pass [`ModelPlan`]-driven loader coordinator for [`CompiledEngine`] delegating to
//! `state`, `weights`, `kv`, and `wide_res` submodules.

pub(crate) mod dhc;
mod kv;
pub(crate) mod state;
mod weights;
pub(crate) mod wide_res;

use std::path::{Path, PathBuf};
use std::time::Instant;

use xedeek_core::arch::{ChannelMixerSpec, EngineRoute, ModelPlan, ResidualSpec};
use xedeek_core::rope::{build_rope_cos_sin_f16_with_freqs, build_rope_cos_sin_f32_with_freqs};
use xedeek_core::{MemoryClass, ModelConfig, TensorDType};
use xedeek_gpu::{
    DeviceArena, DeviceBuffer, ImmediateList, KernelCatalog, KernelUnit, L0Context, L0Runtime,
    PinnedHostBuffer,
};
use xedeek_model_io::mone::MoneRetainedMap;
use xedeek_model_io::{inspect_model_path, CheckpointSource, HfDirManifest, MoeQuantMode};

use crate::arena_upload::ArenaLayout;
use crate::causal_target::{upload_buf, AuxCaptureBuf, DenseNvfp4SeqBuf, DevSlice, ExpertQuant};
use crate::kv::nvme_cache::{NvmeStateCache, NVME_STAGE_CAP_BYTES};
use crate::kv::{validate_zero_host_spill_dir, PrefillPlan, KV_PAGE_TOKENS};
use crate::linear_dispatch::WeightQuant;
use crate::lm_head::LmHeadDevice;
use crate::moe::{
    init_default_residency, populate_slot_table, LayerColdBank, MoeActivation, MoeExecConfig,
    MoeExecutor, PREFILL_CHUNK_M,
};
use crate::ple::table::PleTableState;
use crate::policy::hot_order::{hot_order_cache_path, try_load_persisted_hot_order};
use crate::policy::{ExpertResidencyConfig, ExpertResidencyTracker};
use crate::prefix_cache::PrefixCacheManager;
use crate::state::SnapshotMask;
use crate::telemetry::step_metrics::{EngineStepTracker, PrecomputedStepBytes};
use crate::EngineError;

use super::attnres::ATTNRES_KERNEL_UNITS;
use super::ops::dhc::HcLayerWeights;
use super::ops::dhc_exec::BatchDecodeScratch;
use super::program::{plan_to_compiled_config, CompiledPlanMeta};
use super::{
    args, compiled_ws_spec_full, compiled_ws_spec_wide_res, compiled_ws_spec_with_flags,
    plan_zero_host_kv_window, AttnResRuntime, ChannelMixerWeights, CompiledCacheState,
    CompiledDcBoxState, CompiledEngine, CompiledGraphReplay, CompiledKvStore, CompiledLayerWeights,
    CompiledLoadOptions, CompiledMoeState, CompiledProgram, CompiledSlotState, CompiledSpecState,
    CompiledStatePlanes, CompiledWsSlices, DhcFinalWeights, EmbeddedMtpState, LowerConfig,
    WideResConn, COMPILED_HEAD_DIM_GQA64, COMPILED_PREFILL_CHUNK_M, MAX_COMPILED_BATCH_SIZE,
    MAX_GDN_BATCH_SIZE, NEMOCHONK_PREFILL_CHUNK_M,
};
#[cfg(test)]
pub(crate) use state::build_compiled_state_layout;
use state::{build_compiled_state_layout_with_mtp, CompiledStateBuild};

const STD_KERNEL_UNITS: &[KernelUnit] = &[
    KernelUnit::NormsRope,
    KernelUnit::EmbedSample,
    KernelUnit::MoeW4a16,
    KernelUnit::Dflash2,
    KernelUnit::Mxfp4,
    KernelUnit::Gqa64Sink,
];

pub(super) fn lin_bytes(dt: TensorDType, rows: usize, cols: usize) -> (usize, usize) {
    let q = WeightQuant::from_tensor_dtype(dt).unwrap_or(WeightQuant::W4A16G128);
    (q.qweight_bytes(rows, cols), q.scale_bytes(rows, cols))
}

fn validate_options(opts: &CompiledLoadOptions) -> Result<(), EngineError> {
    if opts.max_ctx == 0 || opts.prefill_chunk_m == 0 || !(0.0..=1.0).contains(&opts.moe_top_p) {
        return Err(EngineError::InvalidInput(
            "invalid CompiledLoadOptions bounds".into(),
        ));
    }
    if let Some(dc) = opts.dc_box {
        dc.validate()?;
    }
    if opts.zero_host_kv {
        let _ = validate_zero_host_spill_dir(opts.kv_cache_dir.as_deref())?;
    }
    Ok(())
}

/// RoPE cos/sin table element precision expected by the target attention kernel ABI.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum RopeTablePrecision {
    /// FP16 tables (`const sycl::half*`) consumed by `GQA-64` and `MLA` kernels.
    F16,
    /// FP32 tables (`const float*`) consumed by paged `GQA-128` and `GQA-256` kernels.
    F32,
}

pub(super) fn build_rope_table_bytes(
    cfg: &ModelConfig,
    max_ctx: usize,
    rot_dim: usize,
    precision: RopeTablePrecision,
) -> Result<(Vec<u8>, Vec<u8>), EngineError> {
    let m = &cfg.mixer;
    let out = match precision {
        RopeTablePrecision::F16 => build_rope_cos_sin_f16_with_freqs(
            max_ctx,
            rot_dim,
            cfg.rope_theta,
            m.rope_yarn,
            m.rope_llama3,
            m.rope_freqs.as_deref(),
        )?,
        RopeTablePrecision::F32 => build_rope_cos_sin_f32_with_freqs(
            max_ctx,
            rot_dim,
            cfg.rope_theta,
            m.rope_yarn,
            m.rope_llama3,
            m.rope_freqs.as_deref(),
        )?,
    };
    Ok(out)
}

pub(super) fn upload_rope_bufs(
    ctx: &L0Context,
    list: &mut ImmediateList,
    cfg: &ModelConfig,
    max_ctx: usize,
    rot_dim: usize,
    precision: RopeTablePrecision,
) -> Result<Vec<DeviceBuffer>, EngineError> {
    let (rc, rs) = build_rope_table_bytes(cfg, max_ctx, rot_dim, precision)?;
    Ok(vec![
        upload_buf(ctx, list, &rc)?,
        upload_buf(ctx, list, &rs)?,
    ])
}

pub(super) struct LoadCtx<'a> {
    pub(super) ctx: &'a L0Context,
    pub(super) src: &'a CheckpointSource,
    pub(super) layer_prefix: &'a str,
    pub(super) fp8_block: (usize, usize),
    pub(super) moe_quant: MoeQuantMode,
    pub(super) lm_head_dtype: TensorDType,
    pub(super) mone_retained: Option<&'a MoneRetainedMap>,
    pub(super) plan: &'a ModelPlan,
    pub(super) cfg: &'a ModelConfig,
    pub(super) opts: &'a CompiledLoadOptions,
    pub(super) sb: &'a CompiledStateBuild,
    pub(super) model_name: &'a str,
    pub(super) hot_path: Option<&'a Path>,
    pub(super) max_ctx: usize,
    pub(super) chunk_m: usize,
    pub(super) max_slots: usize,
}

pub(super) struct BackendParts {
    pub(super) weight_arena: DeviceArena,
    pub(super) norm_weights: Vec<DevSlice>,
    pub(super) layers: Vec<CompiledLayerWeights>,
    pub(super) lm_head: Option<LmHeadDevice>,
    pub(super) embed_tokens_f16: Vec<u8>,
    pub(super) kv_store: CompiledKvStore,
    pub(super) static_bufs: Vec<DeviceBuffer>,
    pub(super) nvfp4_seq: Option<DenseNvfp4SeqBuf>,
    pub(super) qkv_rows: usize,
    pub(super) ws_flags: Option<u8>,
    pub(super) attn_res: Option<AttnResRuntime>,
    pub(super) wide_conns: Vec<[WideResConn; 2]>,
    pub(super) wide_readout_w: DevSlice,
    pub(super) dhc_hc: Vec<[HcLayerWeights; 2]>,
    pub(super) dhc_final: DhcFinalWeights,
    pub(super) dhc_ws: Option<(DeviceArena, CompiledWsSlices)>,
    pub(super) ple: Option<Box<PleTableState>>,
    pub(super) prefill_plan: PrefillPlan,
    pub(super) step_bytes: Option<PrecomputedStepBytes>,
    pub(super) batch_scratch: Option<BatchDecodeScratch>,
    pub(super) mtp: Option<Box<EmbeddedMtpState>>,
    pub(super) moe_exec: Option<MoeExecutor>,
    pub(super) hot_order_path: Option<PathBuf>,
    pub(super) weight_label: &'static str,
    pub(super) effective_weight_precision: String,
    pub(super) hf_fingerprint: String,
    pub(super) nvme_fp: String,
    pub(super) nvme_stage_bytes: usize,
    pub(super) vram_cap_bytes: u64,
}

pub(super) const fn is_lowbit_expert_quant(q: ExpertQuant) -> bool {
    matches!(
        q,
        ExpertQuant::Iq4Xs
            | ExpertQuant::Q3K
            | ExpertQuant::Iq3Xxs
            | ExpertQuant::Iq3S
            | ExpertQuant::Q2K
            | ExpertQuant::Q2_0
            | ExpertQuant::Iq2Xxs
            | ExpertQuant::Iq2Xs
            | ExpertQuant::Iq2S
    )
}

pub(super) fn init_moe_exec(
    lc: &LoadCtx<'_>,
    list: &mut ImmediateList,
    (num_moe, hot_cap, quants, act, dn_sk, eplb): (
        usize,
        usize,
        (ExpertQuant, ExpertQuant),
        MoeActivation,
        i32,
        bool,
    ),
    host_layers: Vec<LayerColdBank>,
) -> Result<MoeExecutor, EngineError> {
    let ne = lc.cfg.moe.num_experts as usize;
    let (mut res, h_slot_table, layer_hot_caps) = if let Some(mone) = lc.mone_retained {
        let moe_layers: Vec<usize> = lc
            .plan
            .layers
            .iter()
            .filter(|l| matches!(l.channel_mixer, ChannelMixerSpec::SparseMoe { .. }))
            .map(|l| l.layer_idx as usize)
            .collect();
        let caps: Vec<u32> = (0..num_moe)
            .map(|mi| {
                let gl = moe_layers.get(mi).copied().unwrap_or(mi);
                mone.layer(gl)
                    .map_or(hot_cap, |ml| hot_cap.min(ml.retained_count())) as u32
            })
            .collect();
        let rcfg = ExpertResidencyConfig {
            num_layers: num_moe.max(1) as u32,
            num_experts: ne as u32,
            hot_capacity: hot_cap as u32,
            per_layer_hot_capacity: if caps.iter().any(|&c| c as usize != hot_cap) {
                caps.clone()
            } else {
                Vec::new()
            },
            ..ExpertResidencyConfig::default()
        };
        let mut res = ExpertResidencyTracker::new(rcfg)?;
        let identity: Vec<u32> = (0..ne as u32).collect();
        for mi in 0..num_moe {
            let gl = moe_layers.get(mi).copied().unwrap_or(mi);
            if let Some(ml) = mone.layer(gl) {
                res.set_non_promotable(mi as u32, ml.pruned_ids())?;
                res.init_hot_order(mi as u32, ml.retained_ids())?;
            } else {
                res.init_hot_order(mi as u32, &identity)?;
            }
        }
        let h_st = populate_slot_table(&res, num_moe, ne)?;
        (res, h_st, caps)
    } else {
        let (res, _, h_st) = init_default_residency(num_moe, ne, hot_cap)?;
        (res, h_st, Vec::new())
    };
    if let Some(c) = lc
        .hot_path
        .and_then(|p| try_load_persisted_hot_order(p, num_moe, ne))
        .and_then(|p| p.counts_by_eid)
    {
        res.seed_lifetime_counts(&c, u64::MAX);
    }
    let mcfg = MoeExecConfig {
        activation: act,
        num_moe_layers: num_moe.max(1),
        dn_split_k: dn_sk,
        ..MoeExecConfig::from_model_cfg(lc.cfg, hot_cap, quants, lc.chunk_m, eplb)
    };
    let hl = if host_layers.is_empty() && hot_cap == ne {
        (0..num_moe).map(|_| LayerColdBank::default()).collect()
    } else {
        host_layers
    };
    let exec = MoeExecutor::new(
        lc.ctx,
        list,
        mcfg,
        res,
        hl,
        lc.opts.cpu_threads,
        h_slot_table,
    )?;
    Ok(if layer_hot_caps.is_empty() {
        exec
    } else {
        exec.with_layer_hot_caps(layer_hot_caps)
    })
}

pub(super) fn arena_parts(
    lc: &LoadCtx<'_>,
    (weight_arena, norm_weights, layers, lm_head, embed_tokens_f16): (
        DeviceArena,
        Vec<DevSlice>,
        Vec<CompiledLayerWeights>,
        Option<LmHeadDevice>,
        Vec<u8>,
    ),
    (static_bufs, full_pt, qkv_rows, attn_res, moe_exec, vram_cap_bytes): (
        Vec<DeviceBuffer>,
        Vec<i32>,
        usize,
        Option<AttnResRuntime>,
        Option<MoeExecutor>,
        u64,
    ),
    (fp, nvme_fp, effective_weight_precision): (String, String, String),
) -> BackendParts {
    let kv_store = CompiledKvStore::Arena {
        kv_planes: lc.sb.kv_planes.clone(),
        full_page_table_host: full_pt,
        kv_quant: lc.opts.kv_quant,
    };
    args!(BackendParts;
        weight_arena: weight_arena, norm_weights: norm_weights, layers: layers, lm_head: lm_head,
        embed_tokens_f16: embed_tokens_f16, kv_store: kv_store, static_bufs: static_bufs, nvfp4_seq: None,
        qkv_rows: qkv_rows, ws_flags: None, attn_res: attn_res, wide_conns: Vec::new(),
        wide_readout_w: DevSlice::null(), dhc_hc: Vec::new(), dhc_final: DhcFinalWeights::default(),
        dhc_ws: None, ple: None, prefill_plan: PrefillPlan::Chunked(lc.chunk_m), step_bytes: None,
        batch_scratch: None, mtp: None, moe_exec: moe_exec,
        hot_order_path: lc.hot_path.map(Path::to_path_buf), weight_label: "compiled",
        effective_weight_precision: effective_weight_precision, hf_fingerprint: fp,
        nvme_fp: nvme_fp, nvme_stage_bytes: NVME_STAGE_CAP_BYTES, vram_cap_bytes: vram_cap_bytes)
}

impl CompiledEngine {
    /// Loads any linear standard-residual [`ModelPlan`] (GQA-128, GDN + GQA-256, DenseMlp, or SparseMoE).
    pub fn load_from_plan(
        model_path: &Path,
        plan: &ModelPlan,
        fingerprint: Option<&str>,
        opts: &CompiledLoadOptions,
    ) -> Result<Self, EngineError> {
        validate_options(opts)?;
        let src = CheckpointSource::open(model_path)?;
        let (cfg, meta) = plan_to_compiled_config(plan)?;
        let fp8 = plan
            .quant
            .fp8_block_size
            .map_or((128, 128), |b| (b as usize, b as usize));
        let mone_retained = if cfg.moe.num_experts > 0 && model_path.is_dir() {
            xedeek_model_io::load_mone_retained_map(
                model_path,
                &plan.tensor_map.layer_prefix,
                cfg.num_hidden_layers as usize,
                cfg.moe.num_experts as usize,
            )?
        } else {
            None
        };
        Self::load_inner(
            model_path,
            &src,
            plan,
            &cfg,
            (
                fingerprint,
                fp8,
                kv::moe_quant_from_plan(plan),
                plan.quant.lm_head,
            ),
            None,
            mone_retained.as_ref(),
            Some(&meta),
            opts,
        )
    }

    /// Loads any [`EngineRoute::Compiled`] checkpoint (Safetensors or GGUF) via [`CheckpointSource`].
    pub fn load(model_path: &Path, opts: &CompiledLoadOptions) -> Result<Self, EngineError> {
        validate_options(opts)?;
        let mut man = inspect_model_path(model_path)?;
        man.config.normalize_active_vocab();
        let mut plan = ModelPlan::from_config(&man.config)?;
        if plan.route() != EngineRoute::Compiled {
            return Err(EngineError::Runtime(format!(
                "expected EngineRoute::Compiled (got {:?})",
                plan.route()
            )));
        }
        let src = CheckpointSource::open(model_path)?;
        let is_paged = !matches!(
            plan.residual,
            ResidualSpec::AttnRes { .. }
                | ResidualSpec::WideResidual { .. }
                | ResidualSpec::DynamicHc { .. }
        ) && !plan.has_mla()
            && man.config.head_dim as usize != COMPILED_HEAD_DIM_GQA64;
        let meta = if is_paged {
            kv::enrich_plan_tensor_map(&mut plan, &src, &man)?;
            Some(plan_to_compiled_config(&plan)?)
        } else {
            None
        };
        let (cfg, pm, man_opt) = match meta.as_ref() {
            Some((c, m)) => (*c, Some(m), None),
            None => (man.config, None, Some(&man)),
        };
        Self::load_inner(
            model_path,
            &src,
            &plan,
            &cfg,
            (
                Some(&man.fingerprint),
                man.fp8_block_size,
                man.moe_quant,
                man.lm_head_dtype,
            ),
            man_opt,
            man.mone_retained.as_ref(),
            pm,
            opts,
        )
    }

    #[expect(
        clippy::too_many_lines,
        clippy::too_many_arguments,
        reason = "single unified CompiledEngine assembly pipeline"
    )]
    fn load_inner(
        model_path: &Path,
        src: &CheckpointSource,
        plan: &ModelPlan,
        cfg: &ModelConfig,
        (fp_in, fp8_block, moe_quant, lm_head_dtype): (
            Option<&str>,
            (usize, usize),
            MoeQuantMode,
            TensorDType,
        ),
        man: Option<&HfDirManifest>,
        mone_retained: Option<&MoneRetainedMap>,
        paged_meta: Option<&CompiledPlanMeta>,
        opts: &CompiledLoadOptions,
    ) -> Result<Self, EngineError> {
        let t0 = Instant::now();
        let ar_block = match plan.residual {
            ResidualSpec::AttnRes { block_size } => Some((block_size as usize).max(1)),
            _ => None,
        };
        let (is_ar, is_wide, is_dhc, is_mla, is_paged) = (
            ar_block.is_some(),
            matches!(plan.residual, ResidualSpec::WideResidual { .. }),
            matches!(plan.residual, ResidualSpec::DynamicHc { .. }),
            plan.has_mla(),
            paged_meta.is_some(),
        );
        if let Some(m) = paged_meta {
            if m.num_moe_layers > 0 && !cfg.has_mamba2() {
                if let Some(ld) = src.as_safetensors() {
                    xedeek_model_io::require_packed_experts_with_mone(
                        ld,
                        &plan.tensor_map.layer_prefix,
                        cfg.moe.first_k_dense_replace as usize,
                        cfg.num_hidden_layers as usize,
                        cfg.moe.num_experts as usize,
                        mone_retained,
                    )?;
                }
            }
        }
        let has_mtp = is_wide
            && opts.load_mtp
            && man.is_some_and(|m| m.has_embedded_mtp)
            && src
                .as_safetensors()
                .is_some_and(|ld| ld.has("mtp_layers.0.gate.weight"));
        let (h, n_kv, hd) = (
            cfg.hidden_size as usize,
            cfg.num_key_value_heads as usize,
            cfg.head_dim as usize,
        );
        let is_std = !(is_ar || is_mla || is_paged || is_wide || is_dhc);
        let use_std_f16 = is_std
            && !src.is_gguf()
            && h.is_multiple_of(64)
            && (cfg.q_dim() as usize).is_multiple_of(64)
            && (cfg.qkv_dim() as usize).is_multiple_of(16)
            && (cfg.vocab_size as usize).is_multiple_of(16);
        let pad_k = usize::from(is_std && !use_std_f16) * h.next_multiple_of(128);
        let max_ctx = opts.max_ctx.clamp(
            if is_wide { 16 } else { 1 },
            cfg.max_position_embeddings as usize,
        );
        let (dc_cfg, z_toks) = if is_dhc {
            (None, max_ctx)
        } else {
            plan_zero_host_kv_window(opts, max_ctx)?
        };
        let vram_kv_tokens = if is_mla { z_toks } else { max_ctx };
        let chunk_cap = if is_wide {
            NEMOCHONK_PREFILL_CHUNK_M
        } else if is_paged || is_dhc {
            PREFILL_CHUNK_M
        } else {
            COMPILED_PREFILL_CHUNK_M
        };
        let chunk_m = opts.prefill_chunk_m.clamp(1, chunk_cap);
        let num_gdn = if is_dhc {
            (0..cfg.num_hidden_layers)
                .filter(|&l| cfg.is_gdn_layer(l))
                .count()
        } else {
            paged_meta.as_ref().map_or(0, |m| m.num_gdn_layers)
        };
        let num_mamba2 = paged_meta.as_ref().map_or(0, |m| m.num_mamba2_layers);
        let slot_cap = if is_wide {
            1
        } else if (num_gdn > 0 || num_mamba2 > 0) && !is_dhc {
            MAX_GDN_BATCH_SIZE
        } else {
            MAX_COMPILED_BATCH_SIZE
        };
        let max_slots = opts.max_batch_size.clamp(1, slot_cap);
        let sb = build_compiled_state_layout_with_mtp(
            plan,
            cfg,
            vram_kv_tokens,
            chunk_m,
            max_slots,
            has_mtp,
        )?;
        let lcfg = args!(LowerConfig; pad_k: pad_k.max(h), swa_ring_cap: sb.swa_ring_cap, kv_quant: opts.kv_quant,
            use_gpt_oss_swiglu: !is_ar && !is_mla && !is_paged && !is_wide && !is_dhc && cfg.moe.swiglu_limit > 0.0);
        let program = CompiledProgram::compile(plan, &lcfg)?;
        let paged_probe = paged_meta
            .map(|m| kv::probe_paged_layout(src, plan, cfg, m, moe_quant, opts))
            .transpose()?;
        let mla_probe = man
            .filter(|_| is_mla)
            .map(|m| weights::probe_mla_units(src, plan, m))
            .transpose()?;
        let def_units = if is_wide {
            wide_res::WIDE_RES_KERNEL_UNITS
        } else if is_dhc {
            if src.is_gguf() {
                dhc::DHC_GGUF_KERNEL_UNITS
            } else {
                dhc::DHC_KERNEL_UNITS
            }
        } else if is_ar {
            ATTNRES_KERNEL_UNITS
        } else {
            STD_KERNEL_UNITS
        };
        let units: &[KernelUnit] = paged_probe
            .as_ref()
            .map(|x| x.units.as_slice())
            .or_else(|| mla_probe.as_ref().map(|x| x.units.as_slice()))
            .unwrap_or(def_units);
        let ctx = L0Context::new()?;
        let mut runtime = L0Runtime::new(ctx.clone());
        let catalog = KernelCatalog::load_units_from_dir(&ctx, &opts.kernels_dir, units)?;
        let mut state_arena = sb.layout.materialize(&ctx)?;
        if is_wide || is_dhc {
            state_arena.zero_all_slabs(runtime.compute()?)?;
        } else if sb.gdn_planes.is_some() || sb.mamba2_planes.is_some() || is_ar {
            let list = runtime.compute()?;
            for s in 0..max_slots {
                state_arena.zero_slot_recurrent(list, s)?;
            }
            list.synchronize()?;
        }
        let moe_top_p = if is_paged || is_dhc {
            if !opts.moe_top_p.is_finite() || opts.moe_top_p >= 1.0 {
                1.0
            } else {
                opts.moe_top_p.clamp(0.01, 1.0)
            }
        } else {
            opts.moe_top_p.clamp(0.01, 1.0)
        };
        let moe_min_k = if is_dhc {
            let tk = cfg.moe.num_experts_per_tok.max(1) as usize;
            if moe_top_p >= 1.0 {
                tk
            } else {
                let floor = if opts.moe_min_k == 0 {
                    2
                } else {
                    opts.moe_min_k
                };
                floor.clamp(1, tk)
            }
        } else if is_paged {
            opts.moe_min_k
        } else {
            opts.moe_min_k
                .clamp(1, cfg.moe.num_experts_per_tok.max(1) as usize)
        };
        let model_name = model_path.file_name().map_or_else(
            || cfg.family.as_str().into(),
            |s| s.to_string_lossy().into_owned(),
        );
        let fp_str = fp_in.unwrap_or_default().to_owned();
        let hot_path = opts
            .hot_order_cache_dir
            .as_deref()
            .map(|d| hot_order_cache_path(d, &fp_str));
        let lpfx = man.map_or(plan.tensor_map.layer_prefix.as_str(), |m| {
            m.layer_prefix.as_str()
        });
        let lc = args!(LoadCtx; ctx: &ctx, src: src, layer_prefix: lpfx, fp8_block: fp8_block, moe_quant: moe_quant,
            lm_head_dtype: lm_head_dtype, mone_retained: mone_retained, plan: plan, cfg: cfg, opts: opts, sb: &sb,
            model_name: &model_name, hot_path: hot_path.as_deref(), max_ctx: max_ctx, chunk_m: chunk_m, max_slots: max_slots);
        let arena_nvme_fp = format!(
            "compiled:{fp_str}:ctx={max_ctx}:swa={}:q={:?}:tp={}:mk={moe_min_k}",
            sb.swa_ring_cap,
            opts.kv_quant,
            moe_top_p.to_bits()
        );
        let (list, sb_bytes) = (runtime.compute()?, state_arena.total_allocated_bytes());
        let gdn_b_slot0 = sb.gdn_planes.map_or(0u64, |[c, r]| {
            (state_arena.slot_reserved_bytes(c).unwrap_or(0)
                + state_arena.slot_reserved_bytes(r).unwrap_or(0)) as u64
        });
        let parts = if is_wide {
            wide_res::load_wide_res_parts(&lc, list, sb_bytes, has_mtp, &fp_str)?
        } else if let (true, Some(m)) = (is_dhc, man) {
            dhc::load_dhc_parts(&lc, list, &catalog, m, gdn_b_slot0)?
        } else if let (Some(m), Some(probe)) = (paged_meta, paged_probe.as_ref()) {
            kv::load_paged_parts(&lc, list, &catalog, (m, probe, fp_in))?
        } else if let Some(mp) = mla_probe {
            weights::load_mla_parts(&lc, list, &catalog, (mp, sb_bytes), (fp_str, arena_nvme_fp))?
        } else if let Some(bs) = ar_block {
            weights::load_attnres_parts(
                &lc,
                list,
                sb_bytes,
                (bs, moe_top_p, moe_min_k),
                (fp_str, arena_nvme_fp),
            )?
        } else {
            weights::load_std_parts(
                &lc,
                list,
                pad_k,
                max_ctx.div_ceil(KV_PAGE_TOKENS).max(1),
                (fp_str, arena_nvme_fp),
            )?
        };
        let (mut ws_arena, ws) = if let Some(pair) = parts.dhc_ws {
            pair
        } else {
            let ws_init = if is_ar || is_paged {
                DeviceArena::for_device_with_class(&ctx, MemoryClass::L3ResidentScratch)
            } else {
                DeviceArena::new_with_class(MemoryClass::L3ResidentScratch)
            };
            let spec = if is_wide {
                compiled_ws_spec_wide_res(cfg, max_ctx, chunk_m, has_mtp)
            } else {
                parts.ws_flags.map_or_else(
                    || compiled_ws_spec_full(cfg, pad_k, chunk_m, parts.qkv_rows, is_ar),
                    |fl| compiled_ws_spec_with_flags(cfg, pad_k, chunk_m, parts.qkv_rows, fl),
                )
            };
            CompiledWsSlices::allocate(&ctx, ws_init, spec)?
        };
        let stage_b = if is_ar {
            (COMPILED_PREFILL_CHUNK_M + 2) * 4
        } else if is_dhc {
            chunk_m * 4 * h * 2
        } else if is_wide {
            chunk_m.max(6) * h * 2
        } else {
            (chunk_m * h * 2).max(pad_k * 2)
        };
        let mut h_embed_stage = PinnedHostBuffer::alloc_aligned(&ctx, stage_b)?;
        let (h_ple_emb, h_out_tok, h_logits) = if is_dhc {
            (
                Some(PinnedHostBuffer::alloc_aligned(&ctx, chunk_m * h * 2)?),
                Some(PinnedHostBuffer::alloc_aligned(&ctx, 4)?),
                Some(PinnedHostBuffer::alloc_aligned(
                    &ctx,
                    (cfg.active_lm_head_vocab as usize) * 4,
                )?),
            )
        } else {
            (None, None, None)
        };
        if is_wide {
            super::ops::dsa::init_dsa_ws_constants(
                &ctx,
                runtime.compute()?,
                &mut ws_arena,
                &ws,
                cfg.nemochonk.dsa_topk as usize,
                chunk_m,
            )?;
        }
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
        let (nvme_cache, h_nvme_stage) = if is_wide {
            NvmeStateCache::open_staged(
                (
                    opts.kv_cache_dir.as_deref(),
                    opts.kv_cache_disk_gb,
                    opts.kv_cache_ttl_hours,
                ),
                parts.nvme_fp,
                &ctx,
                parts.nvme_stage_bytes,
            )?
        } else {
            (NvmeStateCache::open(None, 0.0, 0.0, parts.nvme_fp)?, None)
        };
        let dc_box = dc_cfg
            .filter(|_| !is_ar && !is_wide && !is_dhc)
            .map(|c| -> Result<CompiledDcBoxState, EngineError> {
                let target = if is_mla {
                    super::dc_box::CompiledDcBoxTarget::Mla(
                        crate::kv::DcBoxLayout::from_model_config(cfg)?,
                    )
                } else {
                    super::dc_box::CompiledDcBoxTarget::Gqa {
                        ctx: &ctx,
                        kv_quant: opts.kv_quant,
                        num_kv_heads: n_kv,
                        head_dim: if is_paged {
                            hd
                        } else {
                            COMPILED_HEAD_DIM_GQA64
                        },
                    }
                };
                let nv = paged_meta.map_or(program.num_visits(), |m| m.num_kv_layers.max(1));
                CompiledDcBoxState::new(
                    target,
                    c,
                    (nv, max_ctx.div_ceil(KV_PAGE_TOKENS).max(1), max_slots),
                    opts.kv_cache_dir.as_deref(),
                    opts.zero_host_kv,
                )
            })
            .transpose()?;
        let static_b: usize = parts.static_bufs.iter().map(DeviceBuffer::len).sum();
        let kv_b = match &parts.kv_store {
            CompiledKvStore::Paged(kv) => kv.vram_bytes(),
            CompiledKvStore::Tiered(tkv) => tkv.vram_bytes(),
            CompiledKvStore::Arena { .. } => 0,
        };
        let vram_used_bytes = (parts.weight_arena.total_allocated_bytes()
            + state_arena.total_allocated_bytes()
            + ws_arena.total_allocated_bytes()
            + static_b) as u64
            + parts
                .nvfp4_seq
                .as_ref()
                .map_or(0, DenseNvfp4SeqBuf::vram_bytes)
            + kv_b
            + parts.lm_head.as_ref().map_or(0, LmHeadDevice::vram_bytes);
        let moe_layer_indices = parts
            .layers
            .iter()
            .enumerate()
            .filter_map(|(i, l)| {
                matches!(
                    l.channel_mixer,
                    ChannelMixerWeights::Moe(_)
                        | ChannelMixerWeights::LatentMoe(_)
                        | ChannelMixerWeights::PackedMoe(_)
                )
                .then_some(i)
            })
            .collect();
        let bitmask_staging = crate::lm_head::GpuBitmaskStaging::new(&ctx);
        let mut engine = args!(Self;
            model_name: model_name, model_dir: model_path.to_path_buf(),
            effective_weight_precision: parts.effective_weight_precision,
            weight_label: parts.weight_label, hf_fingerprint: parts.hf_fingerprint,
            cfg: *cfg, runtime: runtime, catalog: catalog, program: program, embed_tokens_f16: parts.embed_tokens_f16,
            max_ctx: max_ctx, vram_kv_tokens: vram_kv_tokens,
            prefill_chunk_m: chunk_m, prefill_plan: parts.prefill_plan, max_slots: max_slots, pad_k: pad_k, num_gdn_layers: num_gdn,
            weight_arena: parts.weight_arena, state_arena: state_arena, ws_arena: ws_arena,
            norm_weights: parts.norm_weights, wide_conns: parts.wide_conns, wide_readout_w: parts.wide_readout_w,
            dhc_hc: parts.dhc_hc, dhc_final: parts.dhc_final, ple: parts.ple,
            lm_head: parts.lm_head, layers: parts.layers, kv_store: parts.kv_store,
            planes: args!(CompiledStatePlanes; gdn: sb.gdn_planes, mamba2: sb.mamba2_planes, ple: sb.ple_plane, qsa_k_idx: sb.qsa_k_idx_planes, gdp: sb.gdp_planes, dsa: sb.dsa_planes, mtp_dsa: sb.mtp_dsa_plane),
            ws: ws, nvfp4_seq: parts.nvfp4_seq, static_bufs: parts.static_bufs, h_embed_stage: h_embed_stage,
            h_ple_emb: h_ple_emb, h_out_tok: h_out_tok, h_logits: h_logits, lbl_ws: None,
            batch_scratch: parts.batch_scratch, bitmask_staging: bitmask_staging, gdn_rec_alt: None, gdn_rec_swapped: false,
            slot_tok_hist: vec![[0, 0]; max_slots],
            moe: args!(CompiledMoeState; exec: parts.moe_exec, layer_indices: moe_layer_indices, top_p: moe_top_p,
                min_k: moe_min_k as i32, total_layer_tokens: 0, hot_order_path: parts.hot_order_path),
            cache: args!(CompiledCacheState; nvme_cache: nvme_cache, eagle3_nvme: None, h_nvme_stage: h_nvme_stage,
                h_gdp_ckpt_stage: None, dc_box: dc_box, radix_prefix: crate::prefix_cache::radix::RadixPrefixTree::default(),
                slots: vec![CompiledSlotState::default(); max_slots], last_slot_argmax: vec![None; max_slots],
                gdp_ckpt_len: 0, gdp_ckpt_bytes: Vec::new(), mtp_ckpt_len: 0, mtp_ckpt_h_last: Vec::new()),
            prefix_cache: None,
            spec: args!(CompiledSpecState; mtp: parts.mtp, aux: AuxCaptureBuf::new(),
                gdn_rollback: None, mamba2_rollback: None, last_verify_pos_start: 0, last_verify_m: 0),
            slot_multimodal: (0..max_slots).map(|_| None).collect(),
            step_bytes: parts.step_bytes, step_tracker: EngineStepTracker::default(),
            slot_trackers: (0..max_slots).map(|_| None).collect(), batch_proc_cursor: None,
            graph_replay: CompiledGraphReplay::with_policy(opts.graph_replay_policy),
            attn_res: parts.attn_res, vram_used_bytes: vram_used_bytes, vram_cap_bytes: parts.vram_cap_bytes, load_ms: 0.0);
        if !is_wide {
            let nvme_dir = (!opts.zero_host_kv || is_dhc)
                .then_some(opts.kv_cache_dir.as_deref())
                .flatten();
            let meta = engine.prefix_cache_meta();
            let fp = engine.prefix_model_fingerprint(model_path);
            engine.cache.radix_prefix = crate::prefix_cache::radix::RadixPrefixTree::new(
                xedeek_core::fnv1a_64(fp.as_bytes()),
            );
            let segs = engine
                .state_arena
                .snapshot_segments(0, meta.max_ctx, SnapshotMask::Full);
            let pc = PrefixCacheManager::new_with_meta(
                meta,
                fp,
                &segs,
                &mut engine.runtime,
                nvme_dir,
                (opts.kv_cache_disk_gb, opts.kv_cache_ttl_hours),
                opts.rewind_keep,
            )?;
            engine.prefix_cache = Some(pc);
        }
        if engine.attn_res.is_some() {
            engine.reset_moe_k_eff_stats()?;
        }
        engine.load_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let kv_precision = engine.effective_kv_precision();
        tracing::info!(
            model = %engine.model_name,
            family = %engine.cfg.family.as_str(),
            weight_precision = %engine.effective_weight_precision,
            kv_precision = %kv_precision,
            max_ctx = engine.max_ctx,
            load_ms = format_args!("{:.1}", engine.load_ms),
            "CompiledEngine loaded"
        );
        Ok(engine)
    }
}
