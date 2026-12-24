//! Direct [`CheckpointSource`] (HuggingFace Safetensors & GGUF) 2-pass weight loading and
//! workspace allocation for dense GQA-128 models (`Qwen3`, `Qwen2/2.5`, `Llama-3/Mistral`).

use std::path::{Path, PathBuf};
use std::time::Instant;

use xedeek_core::arch::{ModelPlan, TensorNamingSpec};
use xedeek_core::quant::kv_q4::KvQuantMode;
use xedeek_core::{model_registry::WeightPrecision, ModelConfig, TensorDType};
use xedeek_hf::{inspect_model_path, CheckpointSource};
use xedeek_l0::{
    DeviceArena, DeviceBuffer, HotKernel, KernelCatalog, KernelUnit, L0Context, L0Runtime,
    PinnedHostBuffer,
};

use crate::arena_upload::{check_packed_shape, run_two_pass};
use crate::causal_target::{AuxCaptureBuf, DenseNvfp4SeqBuf, DevSlice, MAX_VERIFY_M};
use crate::composable::plan_to_dense_config;
use crate::kv::paged::PagedKvDevice;
use crate::linear_dispatch::{LinearWeight, WeightQuant};
use crate::lm_head::LmHeadDevice;
use crate::models::loader::{
    dense_weight_label, embed_and_lm_keys, upload_rope_tables_buf, DenseMlpWeights, QkvWeight,
};
use crate::models::nvme_cache::{
    NvmeStateCache, DEFAULT_NVME_CACHE_DISK_GB, DEFAULT_NVME_CACHE_TTL_HOURS, NVME_STAGE_CAP_BYTES,
};
use crate::workspace_layout::{define_arena_workspace, ArenaLayout};
use crate::EngineError;

const DENSE_HD: usize = 128;

define_arena_workspace! {
    /// Named GPU scratch slices for [`DenseWorkspace`] (exact reservation order).
    struct Qwen3DenseWsSlices {
        spec: Qwen3DenseWsSpec,
        plan: Qwen3DenseWsPlan,
        fields: {
            d_residual,
            d_norm,
            d_qkv,
            d_q_rot,
            d_attn_out,
            d_mlp_mid,
            d_mlp_up,
            d_qkv_planar,
        }
    }
}

/// Loader and runtime configuration for [`super::Qwen3DenseRunner`].
#[derive(Debug, Clone)]
pub struct Qwen3DenseOptions {
    /// Directory containing `xedeek_acm_g10.zebin_pack` or `.cpp.o` bundles.
    pub kernels_dir: PathBuf,
    /// Maximum sequence length in tokens (clamped to `config.max_position_embeddings`).
    pub max_ctx: usize,
    /// Maximum prompt tokens processed per prefill chunk (`1..=512`).
    pub prefill_chunk_m: usize,
    /// Dense projection and language head weight precision.
    pub weight_precision: WeightPrecision,
    /// KV cache quantization format (`Q8_0` or `Q4_0`).
    pub kv_quant: KvQuantMode,
    /// Optional L2 NVMe SSD persistent prefix cache directory (`None` disables L2 NVMe).
    pub kv_cache_dir: Option<PathBuf>,
    /// Maximum L2 NVMe SSD prefix cache disk usage in GiB.
    pub kv_cache_disk_gb: f64,
    /// Sliding TTL in hours for L2 NVMe prefix cache entries (`<= 0.0` disables expiry).
    pub kv_cache_ttl_hours: f64,
    /// Maximum concurrent active sequence slots (`1` = single-stream; `2..=8` = continuous batching).
    pub max_batch_size: usize,
}

impl Default for Qwen3DenseOptions {
    fn default() -> Self {
        Self {
            kernels_dir: xedeek_l0::resolve_kernels_path(),
            max_ctx: 4096,
            prefill_chunk_m: 512,
            weight_precision: WeightPrecision::Native,
            kv_quant: KvQuantMode::Q8_0,
            kv_cache_dir: None,
            kv_cache_disk_gb: DEFAULT_NVME_CACHE_DISK_GB,
            kv_cache_ttl_hours: DEFAULT_NVME_CACHE_TTL_HOURS,
            max_batch_size: 1,
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct DenseLayerWeights {
    pub(crate) attn_norm: DevSlice,
    pub(crate) qkv: QkvWeight,
    pub(crate) q_norm: DevSlice,
    pub(crate) k_norm: DevSlice,
    pub(crate) o_proj: LinearWeight,
    pub(crate) mlp_norm: DevSlice,
    pub(crate) mlp: DenseMlpWeights,
    pub(crate) inter: i32,
}

pub(crate) struct DenseWorkspace {
    pub(crate) d_rope_cos: DeviceBuffer,
    pub(crate) d_rope_sin: DeviceBuffer,
    pub(crate) d_residual: DevSlice,
    pub(crate) d_norm: DevSlice,
    pub(crate) d_qkv: DevSlice,
    pub(crate) d_qkv_planar: DevSlice,
    pub(crate) d_q_rot: DevSlice,
    pub(crate) d_attn_out: DevSlice,
    pub(crate) d_mlp_mid: DevSlice,
    pub(crate) d_mlp_up: DevSlice,
    pub(crate) nvfp4_seq: Option<DenseNvfp4SeqBuf>,
    pub(crate) h_embed_stage: PinnedHostBuffer,
}

pub(crate) struct DenseLoaded {
    pub(crate) model_name: String,
    pub(crate) weight_label: &'static str,
    pub(crate) hf_fingerprint: String,
    pub(crate) cfg: ModelConfig,
    pub(crate) runtime: L0Runtime,
    pub(crate) catalog: KernelCatalog,
    pub(crate) embed_tokens_f16: Vec<u8>,
    pub(crate) max_ctx: usize,
    pub(crate) prefill_chunk_m: usize,
    #[expect(
        dead_code,
        reason = "owns device weight arena slabs referenced via DevSlice"
    )]
    weight_arena: DeviceArena,
    pub(crate) ws_arena: DeviceArena,
    pub(crate) final_norm: DevSlice,
    pub(crate) lm_head: LmHeadDevice,
    pub(crate) kv: PagedKvDevice,
    pub(crate) nvme_cache: NvmeStateCache,
    pub(crate) nvme_stage: Option<PinnedHostBuffer>,
    pub(crate) aux: AuxCaptureBuf,
    pub(crate) layers: Vec<DenseLayerWeights>,
    pub(crate) ws: DenseWorkspace,
    pub(crate) vram_used_bytes: u64,
    pub(crate) load_ms: f64,
    pub(crate) last_verify_pos_start: usize,
    pub(crate) last_verify_m: usize,
}

impl DenseLoaded {
    pub(crate) fn load(hf_dir: &Path, opts: &Qwen3DenseOptions) -> Result<Self, EngineError> {
        let manifest = inspect_model_path(hf_dir)?;
        let source = CheckpointSource::open(hf_dir)?;
        let mut cfg = manifest.config;
        cfg.validate()?;
        if cfg.family != xedeek_core::ModelFamily::Qwen3Dense || cfg.head_dim as usize != DENSE_HD {
            return Err(EngineError::Runtime(
                "Qwen3DenseRunner requires a dense GQA model with head_dim=128".into(),
            ));
        }
        if cfg.partial_rotary_dim != 0 && cfg.partial_rotary_dim as usize != DENSE_HD {
            return Err(EngineError::Runtime(format!(
                "Qwen3DenseRunner requires full rotary head_dim={DENSE_HD}, got partial_rotary_dim={}",
                cfg.partial_rotary_dim
            )));
        }
        cfg.normalize_active_vocab();

        let has_qk_norm = source.has(&format!(
            "{}0.self_attn.q_norm.weight",
            manifest.layer_prefix
        )) && source.has(&format!(
            "{}0.self_attn.k_norm.weight",
            manifest.layer_prefix
        ));
        cfg.has_qk_norm = has_qk_norm;
        let final_norm_key = source
            .find_first(&["model.norm.weight", "model.language_model.norm.weight"])
            .ok_or_else(|| EngineError::Runtime("missing model.norm.weight in checkpoint".into()))?
            .to_owned();
        let (embed_key, lm_head_key) = if let Some(loader) = source.as_safetensors() {
            let (e, l) = embed_and_lm_keys(loader, &cfg)?;
            (e.to_owned(), l.map(str::to_owned))
        } else {
            (
                "token_embd.weight".to_owned(),
                (!cfg.tie_word_embeddings).then(|| "output.weight".to_owned()),
            )
        };
        let naming = TensorNamingSpec {
            embed_key,
            lm_head_key,
            layer_prefix: manifest.layer_prefix.clone(),
            final_norm_key,
        };
        let layer_specs =
            vec![(has_qk_norm, cfg.intermediate_size as usize); cfg.num_hidden_layers as usize];
        let fp8_block = manifest.fp8_block_size;

        Self::load_with_parts(
            hf_dir,
            &source,
            &cfg,
            &naming,
            &layer_specs,
            manifest.lm_head_dtype,
            fp8_block,
            &manifest.fingerprint,
            opts,
        )
    }

    pub(crate) fn load_from_plan(
        hf_dir: &Path,
        plan: &ModelPlan,
        fingerprint: Option<&str>,
        opts: &Qwen3DenseOptions,
    ) -> Result<Self, EngineError> {
        let (cfg, layer_specs) = plan_to_dense_config(plan)?;
        let source = CheckpointSource::open(hf_dir)?;
        let fp8_block = plan
            .quant
            .fp8_block_size
            .map_or((128, 128), |b| (b as usize, b as usize));
        Self::load_with_parts(
            hf_dir,
            &source,
            &cfg,
            &plan.tensor_map,
            &layer_specs,
            plan.quant.lm_head,
            fp8_block,
            fingerprint.unwrap_or_default(),
            opts,
        )
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "internal unified loader shared by legacy manifest and ModelPlan"
    )]
    fn load_with_parts(
        hf_dir: &Path,
        source: &CheckpointSource,
        cfg: &ModelConfig,
        naming: &TensorNamingSpec,
        layer_specs: &[(bool, usize)],
        lm_head_dtype: TensorDType,
        fp8_block: (usize, usize),
        hf_fingerprint: &str,
        opts: &Qwen3DenseOptions,
    ) -> Result<Self, EngineError> {
        let weight_precision = opts.weight_precision;
        let lm_prefix = naming
            .lm_head_key
            .as_deref()
            .unwrap_or(&naming.embed_key)
            .trim_end_matches(".weight");
        let (hidden, max_inter, q_dim, qkv_dim) = (
            cfg.hidden_size as usize,
            cfg.intermediate_size as usize,
            cfg.q_dim() as usize,
            cfg.qkv_dim() as usize,
        );
        let (proj, head) = xedeek_hf::precision::dense_targets(weight_precision);
        let t0 = Instant::now();
        let max_ctx = opts.max_ctx.clamp(1, cfg.max_position_embeddings as usize);
        let prefill_chunk_m = opts.prefill_chunk_m.clamp(1, 512);

        let eff_lm_dt = if source.is_gguf() {
            lm_head_dtype
        } else {
            source.probe_linear_dtype(lm_prefix, head)?
        };
        let mut need_w4_g32 = eff_lm_dt == TensorDType::W4A16G32Asym;
        let mut need_q8_mlp = false;
        for l in 0..layer_specs.len() {
            let lp = format!("{}{l}", naming.layer_prefix);
            let qkv_dt = source.probe_qkv_dtype(
                &format!("{lp}.self_attn.q_proj"),
                &format!("{lp}.self_attn.k_proj"),
                &format!("{lp}.self_attn.v_proj"),
                proj,
            )?;
            let o_dt = source.probe_linear_dtype(&format!("{lp}.self_attn.o_proj"), proj)?;
            let gu_dt = source.probe_gate_up_dtype(
                &format!("{lp}.mlp.gate_proj"),
                &format!("{lp}.mlp.up_proj"),
                proj,
            )?;
            let dn_dt = source.probe_linear_dtype(&format!("{lp}.mlp.down_proj"), proj)?;
            need_w4_g32 |= [qkv_dt, o_dt, gu_dt, dn_dt].contains(&TensorDType::W4A16G32Asym);
            need_q8_mlp |= gu_dt == TensorDType::Q8_0;
        }

        let mut units = vec![
            KernelUnit::W4a16Gemv,
            KernelUnit::NormsRope,
            KernelUnit::EmbedSample,
            KernelUnit::FlashAttn,
            KernelUnit::Nvfp4,
        ];
        if need_w4_g32 {
            units.push(KernelUnit::W4a16G32Asym);
        }
        if need_q8_mlp {
            units.push(KernelUnit::Mla);
        }
        if matches!(eff_lm_dt, TensorDType::F16 | TensorDType::Q8_0) || opts.max_batch_size > 1 {
            units.push(KernelUnit::Dflash2);
        }

        let ctx = L0Context::new()?;
        let mut runtime = L0Runtime::new(ctx.clone());
        let catalog = KernelCatalog::load_units_from_dir(&ctx, &opts.kernels_dir, &units)?;
        let list = runtime.compute()?;

        let (_, embed_tokens_f16) = if source.is_gguf() {
            source.load_embed_tokens_f16()?
        } else {
            source.load_tensor_f16_bytes(&naming.embed_key)?
        };
        if embed_tokens_f16.len() != cfg.vocab_size as usize * hidden * 2 {
            return Err(EngineError::InvalidInput(format!(
                "{} byte len {} does not match [{}, {hidden}] FP16",
                naming.embed_key,
                embed_tokens_f16.len(),
                cfg.vocab_size
            )));
        }
        let (lm_packed, expected_lm_rows) = if source.is_gguf() {
            (
                source.load_lm_head(cfg.tie_word_embeddings, head, fp8_block, None)?,
                (cfg.vocab_size as usize).next_multiple_of(64),
            )
        } else {
            (
                source.load_linear(lm_prefix, head, fp8_block)?,
                cfg.vocab_size as usize,
            )
        };
        check_packed_shape(lm_prefix, &lm_packed, expected_lm_rows, hidden)?;
        let active_vocab = (cfg.active_lm_head_vocab as usize).min(lm_packed.rows());
        let lm_head = LmHeadDevice::load_from_packed_with_active_vocab(
            &ctx,
            list,
            &lm_packed,
            active_vocab,
            MAX_VERIFY_M,
        )?;
        let max_slots = opts.max_batch_size.clamp(1, MAX_VERIFY_M);
        let kv = PagedKvDevice::from_qwen3_config_with_slots(
            cfg,
            &ctx,
            max_ctx,
            opts.kv_quant,
            max_slots,
        )?;

        let tp = run_two_pass(
            &ctx,
            list,
            DeviceArena::new(),
            Some(source),
            fp8_block,
            |p| {
                let final_norm = p.norm(&naming.final_norm_key, false, hidden)?;
                let mut layers = Vec::with_capacity(layer_specs.len());
                for (l, &(has_qk_norm, l_inter)) in layer_specs.iter().enumerate() {
                    let lp = format!("{}{l}", naming.layer_prefix);
                    layers.push(DenseLayerWeights {
                        attn_norm: p.norm(
                            &format!("{lp}.input_layernorm.weight"),
                            false,
                            hidden,
                        )?,
                        qkv: QkvWeight::load_pass(p, &lp, qkv_dim, hidden, proj)?,
                        q_norm: p.norm_if(
                            has_qk_norm,
                            &format!("{lp}.self_attn.q_norm.weight"),
                            false,
                            DENSE_HD,
                        )?,
                        k_norm: p.norm_if(
                            has_qk_norm,
                            &format!("{lp}.self_attn.k_norm.weight"),
                            false,
                            DENSE_HD,
                        )?,
                        o_proj: p.linear_probed(
                            &format!("{lp}.self_attn.o_proj"),
                            proj,
                            hidden,
                            q_dim,
                        )?,
                        mlp_norm: p.norm(
                            &format!("{lp}.post_attention_layernorm.weight"),
                            false,
                            hidden,
                        )?,
                        mlp: DenseMlpWeights::load_pass(p, &lp, l_inter, hidden, proj)?,
                        inter: l_inter as i32,
                    });
                }
                Ok((final_norm, layers))
            },
        )?;
        let (weight_arena, (final_norm, layers)) = (tp.arena, tp.value);
        let head_format = WeightQuant::from_tensor_dtype(lm_head.dtype())?;
        if tp.need_f16_dense || head_format == WeightQuant::F16 {
            catalog.hot_kernel(HotKernel::DenseF16)?;
        }
        let weight_label = dense_weight_label(
            head_format,
            layers.iter().flat_map(|l| {
                let [gate_up, down] = l.mlp.formats();
                [l.qkv.quant, l.o_proj.quant, gate_up, down]
            }),
        );

        let (
            ws_arena,
            Qwen3DenseWsSlices {
                d_residual,
                d_norm,
                d_qkv,
                d_q_rot,
                d_attn_out,
                d_mlp_mid,
                d_mlp_up,
                d_qkv_planar,
            },
        ) = Qwen3DenseWsSlices::allocate(
            &ctx,
            DeviceArena::new(),
            Qwen3DenseWsSpec {
                d_residual: prefill_chunk_m * hidden * 2,
                d_norm: prefill_chunk_m * hidden * 2,
                d_qkv: prefill_chunk_m * qkv_dim * 2,
                d_q_rot: prefill_chunk_m * q_dim * 2,
                d_attn_out: prefill_chunk_m * q_dim * 2,
                d_mlp_mid: prefill_chunk_m * max_inter * 2,
                d_mlp_up: if tp.need_mlp_up {
                    prefill_chunk_m * max_inter * 2
                } else {
                    0
                },
                d_qkv_planar: if tp.need_qkv_planar {
                    prefill_chunk_m * qkv_dim * 2
                } else {
                    0
                },
            },
        )?;
        let (d_rope_cos, d_rope_sin) = upload_rope_tables_buf(
            &ctx,
            list,
            max_ctx,
            DENSE_HD,
            cfg.rope_theta,
            cfg.rope_yarn,
            cfg.rope_llama3,
            cfg.rope_freqs.as_deref(),
        )?;
        let nvfp4_seq = tp
            .need_nvfp4_seq
            .then(|| DenseNvfp4SeqBuf::allocate(&ctx, list, prefill_chunk_m.max(MAX_VERIFY_M)))
            .transpose()?;

        let ws = DenseWorkspace {
            d_rope_cos,
            d_rope_sin,
            d_residual,
            d_norm,
            d_qkv,
            d_qkv_planar,
            d_q_rot,
            d_attn_out,
            d_mlp_mid,
            d_mlp_up,
            nvfp4_seq,
            h_embed_stage: PinnedHostBuffer::alloc_aligned(&ctx, prefill_chunk_m * hidden * 2)?,
        };
        let vram_used_bytes = weight_arena.total_allocated_bytes() as u64
            + ws_arena.total_allocated_bytes() as u64
            + (ws.d_rope_cos.len() + ws.d_rope_sin.len()) as u64
            + ws.nvfp4_seq
                .as_ref()
                .map_or(0, DenseNvfp4SeqBuf::vram_bytes)
            + kv.vram_bytes()
            + lm_head.vram_bytes();
        let model_name = hf_dir.file_name().map_or_else(
            || "qwen3-dense".into(),
            |s| s.to_string_lossy().into_owned(),
        );

        let hf_fingerprint = format!(
            "{hf_fingerprint}|weights={weight_precision}|actual={weight_label}|head={}",
            head_format.label()
        );
        let fp = format!(
            "qwen3-dense|fp={hf_fingerprint}|paged-kv-v2={:?}|ctx={max_ctx}|l={}|h={}",
            opts.kv_quant, cfg.num_hidden_layers, cfg.hidden_size
        );
        let (nvme_cache, nvme_stage) = NvmeStateCache::open_staged(
            (
                opts.kv_cache_dir.as_deref(),
                opts.kv_cache_disk_gb,
                opts.kv_cache_ttl_hours,
            ),
            fp,
            &ctx,
            kv.bytes_per_page().max(NVME_STAGE_CAP_BYTES),
        )?;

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
            weight_arena,
            ws_arena,
            final_norm,
            lm_head,
            kv,
            nvme_cache,
            nvme_stage,
            aux: AuxCaptureBuf::new(),
            layers,
            ws,
            vram_used_bytes,
            load_ms: t0.elapsed().as_secs_f64() * 1000.0,
            last_verify_pos_start: 0,
            last_verify_m: 0,
        })
    }

    pub(crate) fn kv_nvme_hits(&self) -> u64 {
        self.nvme_cache.hits()
    }

    pub(crate) fn enter_idle(&mut self) -> Result<(), EngineError> {
        self.runtime.enter_idle().map_err(EngineError::from)
    }

    pub(crate) fn reset_kv(&mut self) {
        self.kv.reset();
    }

    pub(crate) fn flush_nvme(&mut self) {
        self.nvme_cache.flush();
    }

    pub(crate) fn max_batch_size(&self) -> usize {
        self.kv.max_slots()
    }

    pub(crate) fn can_fit_slot(&self, slot: usize, total_tokens: usize) -> bool {
        self.kv.can_fit_tokens_slot(slot, total_tokens)
    }

    pub(crate) fn reset_slot(&mut self, slot: usize) {
        self.kv.reset_slot(slot);
    }

    pub(crate) fn dflash_target_ref(&mut self) -> crate::causal_target::DFlashTargetRef<'_> {
        crate::models::causal::make_dflash_target_ref(
            &mut self.runtime,
            &self.catalog,
            &self.embed_tokens_f16,
            &self.lm_head,
            &self.cfg,
        )
    }

    pub(crate) fn load_dflash2(
        &mut self,
        draft_dir: &Path,
        hf_dir: &Path,
    ) -> Result<crate::dflash2::DFlash2Runner, EngineError> {
        crate::models::causal::load_dflash2_for_target(
            &mut self.runtime,
            &self.lm_head,
            &self.cfg,
            draft_dir,
            hf_dir,
            self.max_ctx,
        )
    }
}
