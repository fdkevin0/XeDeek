//! Direct HuggingFace Safetensors 2-pass weight loading, GDN state allocation, Partial-RoPE table
//! generation, L2 NVMe prefix cache setup, and lazy speculative rollback buffers for `Qwen3.8-27B`.

use std::path::{Path, PathBuf};
use std::time::Instant;

use xedeek_core::quant::kv_q4::KvQuantMode;
use xedeek_core::{ModelConfig, TensorDType};
use xedeek_hf::{
    concat_packed_linears, inspect_model_path, load_conv1d_tap_major_f32,
    load_deinterleaved_q_gate, load_linear, probe_linear_dtype, probe_qkv_dtype, CheckpointSource,
};
use xedeek_l0::{
    AttnGateType, DeviceArena, DeviceBuffer, GdnReplayLayerPtrs, ImmediateList, KernelCatalog,
    KernelUnit, L0Context, L0Runtime, PinnedHostBuffer,
};

use crate::arena_upload::{run_two_pass, WeightPass};
use crate::causal_target::{
    qkv_scales_equal, upload_buf, AuxCaptureBuf, DenseNvfp4SeqBuf, DevSlice, MAX_VERIFY_M,
};
use crate::kv::paged::PagedKvDevice;
use crate::linear_dispatch::{upload_packed_linear_arena, LinearWeight, WeightQuant};
use crate::lm_head::LmHeadDevice;
use crate::models::loader::{
    load_embed_and_lm_head, upload_rope_tables_buf, DenseMlpWeights, QkvWeight,
};
use crate::models::nvme_cache::{
    NvmeStateCache, DEFAULT_NVME_CACHE_DISK_GB, DEFAULT_NVME_CACHE_TTL_HOURS, NVME_STAGE_CAP_BYTES,
};
use crate::workspace_layout::{define_arena_workspace, ArenaLayout};
use crate::EngineError;

define_arena_workspace! {
    /// Named GPU scratch slices for [`Q38Workspace`] (exact reservation order).
    struct Q38WsSlices {
        spec: Q38WsSpec,
        plan: Q38WsPlan,
        fields: {
            d_residual,
            d_norm,
            d_gdn_qkv,
            d_gdn_qkv_conv,
            d_gdn_z,
            d_gdn_a,
            d_gdn_b,
            d_gdn_out,
            d_qkv,
            d_attn_gate,
            d_q_rot,
            d_attn_out,
            d_mlp_mid,
            d_qkv_planar,
        }
    }
}

/// Maximum concurrent continuous-batching slots supported by [`Qwen38DenseTarget`] (`4`).
pub const MAX_QWEN38_DENSE_BATCH_SIZE: usize = 4;

/// Loader and runtime configuration for [`super::Qwen38DenseRunner`].
#[derive(Debug, Clone)]
pub struct Qwen38DenseOptions {
    /// Weight conversion requested for this load.
    pub weight_precision: xedeek_core::model_registry::WeightPrecision,
    /// Directory containing `xedeek_acm_g10.zebin_pack` or `.cpp.o` bundles.
    pub kernels_dir: PathBuf,
    /// Maximum sequence length in tokens (clamped to `config.max_position_embeddings`).
    pub max_ctx: usize,
    /// Maximum prompt tokens processed per prefill chunk (`1..=512`).
    pub prefill_chunk_m: usize,
    /// Optional L2 NVMe SSD persistent prefix cache directory (`None` disables L2 NVMe).
    pub kv_cache_dir: Option<PathBuf>,
    /// Maximum L2 NVMe SSD prefix cache disk usage in GiB.
    pub kv_cache_disk_gb: f64,
    /// Sliding TTL in hours for L2 NVMe prefix cache entries (`<= 0.0` disables expiry).
    pub kv_cache_ttl_hours: f64,
    /// Maximum concurrent active sequence slots (`1` = single-stream; `2..=4` = continuous batching).
    pub max_batch_size: usize,
}

impl Default for Qwen38DenseOptions {
    fn default() -> Self {
        Self {
            weight_precision: xedeek_core::model_registry::WeightPrecision::Native,
            kernels_dir: xedeek_l0::resolve_kernels_path(),
            max_ctx: 4096,
            prefill_chunk_m: 256,
            kv_cache_dir: None,
            kv_cache_disk_gb: DEFAULT_NVME_CACHE_DISK_GB,
            kv_cache_ttl_hours: DEFAULT_NVME_CACHE_TTL_HOURS,
            max_batch_size: 1,
        }
    }
}

/// Computes per-slot `(conv_state_bytes, rec_state_bytes)` for `num_gdn_layers` GDN layers.
#[must_use]
pub const fn gdn_slot_state_bytes(
    num_gdn_layers: usize,
    gdn_qkv_dim: usize,
    gdn_num_v_heads: usize,
    gdn_head_dim: usize,
) -> (usize, usize) {
    let layers = if num_gdn_layers == 0 {
        1
    } else {
        num_gdn_layers
    };
    (
        layers * 4 * gdn_qkv_dim * 2,
        layers * gdn_num_v_heads * gdn_head_dim * gdn_head_dim * 4,
    )
}

#[derive(Clone, Copy)]
pub(crate) struct Q38GdnLayerWeights {
    pub(crate) gdn_layer_idx: usize,
    pub(crate) qkv: LinearWeight,
    pub(crate) z: LinearWeight,
    pub(crate) a_w: DevSlice,
    pub(crate) b_w: DevSlice,
    pub(crate) conv_w: DevSlice,
    pub(crate) a_log: DevSlice,
    pub(crate) dt_bias: DevSlice,
    pub(crate) norm_w: DevSlice,
    pub(crate) out: LinearWeight,
}

#[derive(Clone, Copy)]
pub(crate) struct Q38FullAttnLayerWeights {
    pub(crate) kv_layer_idx: usize,
    pub(crate) qkv: QkvWeight,
    pub(crate) attn_gate: LinearWeight,
    pub(crate) q_norm: DevSlice,
    pub(crate) k_norm: DevSlice,
    pub(crate) o_proj: LinearWeight,
}

#[derive(Clone, Copy)]
pub(crate) enum Q38TokenMixer {
    Gdn(Q38GdnLayerWeights),
    FullAttn(Q38FullAttnLayerWeights),
}

impl Q38TokenMixer {
    pub(crate) fn projection_quants(&self) -> [WeightQuant; 3] {
        match self {
            Self::Gdn(gdn) => [gdn.qkv.quant, gdn.z.quant, gdn.out.quant],
            Self::FullAttn(attn) => [attn.qkv.quant, attn.attn_gate.quant, attn.o_proj.quant],
        }
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Q38LayerWeights {
    pub(crate) attn_norm: DevSlice,
    pub(crate) mlp_norm: DevSlice,
    pub(crate) mlp: DenseMlpWeights,
    pub(crate) mixer: Q38TokenMixer,
}

/// Encodes the device-side `GdnReplayLayerPtrs` table for all GDN layers in layer order.
pub(crate) fn encode_gdn_replay_layer_ptrs(layers: &[Q38LayerWeights], num_gdn: usize) -> Vec<u8> {
    let mut ptr_bytes = Vec::with_capacity(num_gdn * GdnReplayLayerPtrs::BYTE_SIZE);
    for lw in layers {
        if let Q38TokenMixer::Gdn(gdn) = &lw.mixer {
            let entry = GdnReplayLayerPtrs {
                conv_w: gdn.conv_w.addr,
                a_log: gdn.a_log.addr,
                dt_bias: gdn.dt_bias.addr,
            };
            ptr_bytes.extend_from_slice(&entry.to_le_bytes());
        }
    }
    ptr_bytes
}

pub(crate) struct Q38Workspace {
    pub(crate) d_rope_cos: DeviceBuffer,
    pub(crate) d_rope_sin: DeviceBuffer,
    pub(crate) d_residual: DevSlice,
    pub(crate) d_norm: DevSlice,
    pub(crate) d_gdn_qkv: DevSlice,
    pub(crate) d_gdn_qkv_conv: DevSlice,
    pub(crate) d_gdn_z: DevSlice,
    pub(crate) d_gdn_a: DevSlice,
    pub(crate) d_gdn_b: DevSlice,
    pub(crate) d_gdn_out: DevSlice,
    pub(crate) d_qkv: DevSlice,
    pub(crate) d_qkv_planar: DevSlice,
    pub(crate) d_attn_gate: DevSlice,
    pub(crate) d_q_rot: DevSlice,
    pub(crate) d_attn_out: DevSlice,
    pub(crate) d_mlp_mid: DevSlice,
    pub(crate) nvfp4_seq: Option<DenseNvfp4SeqBuf>,
    pub(crate) h_embed_stage: PinnedHostBuffer,
}

pub(crate) struct GdnSpecRollback {
    pub(crate) d_conv_snap: DeviceBuffer,
    pub(crate) d_rec_snap: DeviceBuffer,
    pub(crate) d_replay_qkv: DeviceBuffer,
    pub(crate) d_replay_a: DeviceBuffer,
    pub(crate) d_replay_b: DeviceBuffer,
    pub(crate) d_layer_ptrs: DeviceBuffer,
}

impl GdnSpecRollback {
    pub(crate) fn allocate(
        ctx: &L0Context,
        list: &mut ImmediateList,
        cfg: &ModelConfig,
        layers: &[Q38LayerWeights],
        num_gdn: usize,
    ) -> Result<Self, EngineError> {
        let (gdn_qkv, gdn_vh, gdn_hd) = (
            cfg.gdn_qkv_dim() as usize,
            cfg.gdn_num_v_heads as usize,
            cfg.gdn_head_dim as usize,
        );
        let ptr_bytes = encode_gdn_replay_layer_ptrs(layers, num_gdn);
        Ok(Self {
            d_conv_snap: DeviceBuffer::alloc_aligned(ctx, num_gdn * 4 * gdn_qkv * 2)?,
            d_rec_snap: DeviceBuffer::alloc_aligned(ctx, num_gdn * gdn_vh * gdn_hd * gdn_hd * 4)?,
            d_replay_qkv: DeviceBuffer::alloc_aligned(ctx, num_gdn * MAX_VERIFY_M * gdn_qkv * 2)?,
            d_replay_a: DeviceBuffer::alloc_aligned(ctx, num_gdn * MAX_VERIFY_M * gdn_vh * 2)?,
            d_replay_b: DeviceBuffer::alloc_aligned(ctx, num_gdn * MAX_VERIFY_M * gdn_vh * 2)?,
            d_layer_ptrs: upload_buf(ctx, list, &ptr_bytes)?,
        })
    }

    pub(crate) fn vram_bytes(&self) -> u64 {
        (self.d_conv_snap.len()
            + self.d_rec_snap.len()
            + self.d_replay_qkv.len()
            + self.d_replay_a.len()
            + self.d_replay_b.len()
            + self.d_layer_ptrs.len()) as u64
    }
}

/// [`crate::CausalTarget`] implementation for `Qwen3.8-27B` hybrid GDN + Full-Attn.
pub struct Qwen38DenseTarget {
    pub(crate) model_name: String,
    pub(crate) cfg: ModelConfig,
    pub(crate) full_gate_type: AttnGateType,
    pub(crate) runtime: L0Runtime,
    pub(crate) catalog: KernelCatalog,
    pub(crate) embed_tokens_f16: Vec<u8>,
    pub(crate) max_ctx: usize,
    pub(crate) prefill_chunk_m: usize,
    pub(crate) num_gdn_layers: usize,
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
    pub(crate) last_slot_argmax: Vec<Option<(usize, i32)>>,
    pub(crate) d_gdn_conv_states: Vec<DeviceBuffer>,
    pub(crate) d_gdn_rec_states: Vec<DeviceBuffer>,
    pub(crate) aux: AuxCaptureBuf,
    pub(crate) spec_rollback: Option<GdnSpecRollback>,
    pub(crate) layers: Vec<Q38LayerWeights>,
    pub(crate) ws: Q38Workspace,
    pub(crate) vram_used_bytes: u64,
    pub(crate) load_ms: f64,
    pub(crate) last_verify_pos_start: usize,
    pub(crate) last_verify_m: usize,
}

impl Qwen38DenseTarget {
    pub(crate) fn load(hf_dir: &Path, opts: &Qwen38DenseOptions) -> Result<Self, EngineError> {
        xedeek_hf::precision::validate_precision(
            xedeek_core::ModelFamily::Qwen38Dense,
            opts.weight_precision,
        )?;
        let t0 = Instant::now();
        let mut manifest = inspect_model_path(hf_dir)?;
        let source = CheckpointSource::open(hf_dir)?;
        let loader = source.as_safetensors().ok_or_else(|| {
            EngineError::Runtime(
                "Qwen38DenseRunner GGUF loading is deferred to Milestone 2 (Safetensors directory required)"
                    .into(),
            )
        })?;
        let fallback = if opts.weight_precision == xedeek_core::model_registry::WeightPrecision::W4
        {
            TensorDType::W4A16G128
        } else {
            TensorDType::F16
        };
        manifest.lm_head_dtype = fallback;
        let mut cfg = manifest.config;
        cfg.validate()?;
        if cfg.family != xedeek_core::ModelFamily::Qwen38Dense
            || cfg.head_dim != 256
            || cfg.gdn_head_dim != 128
            || cfg.gdn_conv_k != 4
        {
            return Err(EngineError::Runtime(
                "Qwen38DenseRunner requires dense Qwen3.8 HF directory (head_dim=256, gdn_head_dim=128, gdn_conv_k=4)".into(),
            ));
        }
        cfg.normalize_active_vocab();
        let full_gate_type = cfg.attn_gate_type;
        let max_ctx = opts.max_ctx.clamp(1, cfg.max_position_embeddings as usize);
        let prefill_chunk_m = opts.prefill_chunk_m.clamp(1, 512);
        let layer_prefix = &manifest.layer_prefix;
        let fp8_block = manifest.fp8_block_size;

        let ctx = L0Context::new()?;
        let mut runtime = L0Runtime::new(ctx.clone());
        let catalog = KernelCatalog::load_units_from_dir(
            &ctx,
            &opts.kernels_dir,
            &[
                KernelUnit::HcQsaPle,
                KernelUnit::GatedDeltanet,
                KernelUnit::GqaRope,
                KernelUnit::W4a16Gemv,
                KernelUnit::NormsRope,
                KernelUnit::EmbedSample,
                KernelUnit::FlashAttn,
                KernelUnit::Nvfp4,
            ],
        )?;
        let list = runtime.compute()?;

        let (embed_tokens_f16, lm_head) =
            load_embed_and_lm_head(&source, &ctx, list, &manifest, &cfg, MAX_VERIFY_M)?;
        let max_slots = opts.max_batch_size.clamp(1, MAX_QWEN38_DENSE_BATCH_SIZE);
        let kv = PagedKvDevice::from_qwen3_config_with_slots(
            &cfg,
            &ctx,
            max_ctx,
            KvQuantMode::Q8_0,
            max_slots,
        )?;

        let (n_layers, hidden, inter) = (
            cfg.num_hidden_layers as usize,
            cfg.hidden_size as usize,
            cfg.intermediate_size as usize,
        );
        let (n_heads, head_dim, q_dim, qkv_dim) = (
            cfg.num_attention_heads as usize,
            cfg.head_dim as usize,
            cfg.q_dim() as usize,
            cfg.qkv_dim() as usize,
        );
        let (gdn_qkv, gdn_v, gdn_vh, gdn_hd, gdn_conv_k) = (
            cfg.gdn_qkv_dim() as usize,
            cfg.gdn_v_dim() as usize,
            cfg.gdn_num_v_heads as usize,
            cfg.gdn_head_dim as usize,
            cfg.gdn_conv_k as usize,
        );

        let final_norm_key = loader
            .find_first(&["model.language_model.norm.weight", "model.norm.weight"])
            .ok_or_else(|| {
                EngineError::Runtime("missing norm.weight in Qwen3.8 HF directory".into())
            })?;
        let num_gdn_layers = (0..n_layers)
            .filter(|&l| cfg.is_gdn_layer(l as u32))
            .count();

        // Two-pass declarative reserve + stream (`+1.0` RMSNorm shift on all norms EXCEPT `linear_attn.norm.weight`).
        let tp = run_two_pass(
            &ctx,
            list,
            DeviceArena::new(),
            Some(&source),
            fp8_block,
            |p| {
                let final_norm = p.norm(final_norm_key, true, hidden)?;
                let mut layers = Vec::with_capacity(n_layers);
                let (mut gdn_seq, mut kv_seq) = (0usize, 0usize);
                for l in 0..n_layers {
                    let lp = format!("{layer_prefix}{l}");
                    let attn_norm =
                        p.norm(&format!("{lp}.input_layernorm.weight"), true, hidden)?;
                    let mlp_norm = p.norm(
                        &format!("{lp}.post_attention_layernorm.weight"),
                        true,
                        hidden,
                    )?;
                    let mlp = DenseMlpWeights::load_pass(p, &lp, inter, hidden, fallback)?;
                    let mixer = if cfg.is_gdn_layer(l as u32) {
                        let gdn_layer_idx = gdn_seq;
                        gdn_seq += 1;
                        Q38TokenMixer::Gdn(load_gdn_mixer_pass(
                            p,
                            loader,
                            &lp,
                            gdn_layer_idx,
                            hidden,
                            (gdn_qkv, gdn_v, gdn_vh, gdn_hd, gdn_conv_k),
                            fallback,
                            fp8_block,
                        )?)
                    } else {
                        let kv_layer_idx = kv_seq;
                        kv_seq += 1;
                        Q38TokenMixer::FullAttn(load_full_attn_mixer_pass(
                            p,
                            loader,
                            &lp,
                            kv_layer_idx,
                            hidden,
                            (n_heads, head_dim, q_dim, qkv_dim),
                            fallback,
                            fp8_block,
                        )?)
                    };
                    layers.push(Q38LayerWeights {
                        attn_norm,
                        mlp_norm,
                        mlp,
                        mixer,
                    });
                }
                Ok((final_norm, layers))
            },
        )?;
        let (weight_arena, (final_norm, layers)) = (tp.arena, tp.value);
        if tp.need_f16_dense || lm_head.dtype() == TensorDType::F16 {
            catalog.hot_kernel(xedeek_l0::HotKernel::DenseF16)?;
        }

        let (conv_slot_bytes, rec_slot_bytes) =
            gdn_slot_state_bytes(num_gdn_layers, gdn_qkv, gdn_vh, gdn_hd);
        let mut d_gdn_conv_states = Vec::with_capacity(max_slots);
        let mut d_gdn_rec_states = Vec::with_capacity(max_slots);
        for _ in 0..max_slots {
            let mut conv = DeviceBuffer::alloc_aligned(&ctx, conv_slot_bytes)?;
            let mut rec = DeviceBuffer::alloc_aligned(&ctx, rec_slot_bytes)?;
            list.fill_zero_at(&mut conv, 0, conv_slot_bytes, None, &[])?;
            list.fill_zero_at(&mut rec, 0, rec_slot_bytes, None, &[])?;
            d_gdn_conv_states.push(conv);
            d_gdn_rec_states.push(rec);
        }
        list.synchronize()?;

        let (
            ws_arena,
            Q38WsSlices {
                d_residual,
                d_norm,
                d_gdn_qkv,
                d_gdn_qkv_conv,
                d_gdn_z,
                d_gdn_a,
                d_gdn_b,
                d_gdn_out,
                d_qkv,
                d_attn_gate,
                d_q_rot,
                d_attn_out,
                d_mlp_mid,
                d_qkv_planar,
            },
        ) = Q38WsSlices::allocate(
            &ctx,
            DeviceArena::new(),
            Q38WsSpec {
                d_residual: prefill_chunk_m * hidden * 2,
                d_norm: prefill_chunk_m * hidden * 2,
                d_gdn_qkv: prefill_chunk_m * gdn_qkv * 2,
                d_gdn_qkv_conv: prefill_chunk_m * gdn_qkv * 2,
                d_gdn_z: prefill_chunk_m * gdn_v * 2,
                d_gdn_a: prefill_chunk_m * gdn_vh * 2,
                d_gdn_b: prefill_chunk_m * gdn_vh * 2,
                d_gdn_out: prefill_chunk_m * gdn_v * 2,
                d_qkv: prefill_chunk_m * qkv_dim * 2,
                d_attn_gate: prefill_chunk_m * q_dim * 2,
                d_q_rot: prefill_chunk_m * q_dim * 2,
                d_attn_out: prefill_chunk_m * q_dim * 2,
                d_mlp_mid: prefill_chunk_m * inter * 2,
                d_qkv_planar: if tp.need_qkv_planar {
                    prefill_chunk_m * qkv_dim * 2
                } else {
                    0
                },
            },
        )?;

        let rot_dim = if cfg.partial_rotary_dim > 0 {
            cfg.partial_rotary_dim as usize
        } else {
            64
        };
        let (d_rope_cos, d_rope_sin) = upload_rope_tables_buf(
            &ctx,
            list,
            max_ctx,
            rot_dim,
            cfg.rope_theta,
            cfg.rope_yarn,
            cfg.rope_llama3,
            cfg.rope_freqs.as_deref(),
        )?;
        let nvfp4_seq = tp
            .need_nvfp4_seq
            .then(|| DenseNvfp4SeqBuf::allocate(&ctx, list, prefill_chunk_m.max(MAX_VERIFY_M)))
            .transpose()?;
        let ws = Q38Workspace {
            d_rope_cos,
            d_rope_sin,
            d_residual,
            d_norm,
            d_gdn_qkv,
            d_gdn_qkv_conv,
            d_gdn_z,
            d_gdn_a,
            d_gdn_b,
            d_gdn_out,
            d_qkv,
            d_qkv_planar,
            d_attn_gate,
            d_q_rot,
            d_attn_out,
            d_mlp_mid,
            nvfp4_seq,
            h_embed_stage: PinnedHostBuffer::alloc_aligned(&ctx, prefill_chunk_m * hidden * 2)?,
        };

        let gdn_vram_bytes: usize = d_gdn_conv_states
            .iter()
            .map(DeviceBuffer::len)
            .sum::<usize>()
            + d_gdn_rec_states
                .iter()
                .map(DeviceBuffer::len)
                .sum::<usize>();
        let vram_used_bytes = weight_arena.total_allocated_bytes() as u64
            + ws_arena.total_allocated_bytes() as u64
            + (gdn_vram_bytes + ws.d_rope_cos.len() + ws.d_rope_sin.len()) as u64
            + ws.nvfp4_seq
                .as_ref()
                .map_or(0, DenseNvfp4SeqBuf::vram_bytes)
            + kv.vram_bytes()
            + lm_head.vram_bytes();
        let model_name = hf_dir.file_name().map_or_else(
            || "qwen3.8-dense".into(),
            |s| s.to_string_lossy().into_owned(),
        );

        let fp = format!(
            "qwen38-dense|weights={}|fp={}|paged-kv-v2={:?}|ctx={max_ctx}|l={}|h={}",
            opts.weight_precision,
            manifest.fingerprint,
            KvQuantMode::Q8_0,
            cfg.num_hidden_layers,
            cfg.hidden_size
        );
        let (nvme_cache, nvme_stage) = NvmeStateCache::open_staged(
            (
                opts.kv_cache_dir.as_deref(),
                opts.kv_cache_disk_gb,
                opts.kv_cache_ttl_hours,
            ),
            fp,
            &ctx,
            kv.bytes_per_page()
                .max(conv_slot_bytes.min(NVME_STAGE_CAP_BYTES))
                .max(rec_slot_bytes.min(NVME_STAGE_CAP_BYTES))
                .max(64 * 1024),
        )?;

        Ok(Self {
            model_name,
            cfg,
            full_gate_type,
            runtime,
            catalog,
            embed_tokens_f16,
            max_ctx,
            prefill_chunk_m,
            num_gdn_layers,
            weight_arena,
            ws_arena,
            final_norm,
            lm_head,
            kv,
            nvme_cache,
            nvme_stage,
            last_slot_argmax: vec![None; max_slots],
            d_gdn_conv_states,
            d_gdn_rec_states,
            aux: AuxCaptureBuf::new(),
            spec_rollback: None,
            layers,
            ws,
            vram_used_bytes,
            load_ms: t0.elapsed().as_secs_f64() * 1000.0,
            last_verify_pos_start: 0,
            last_verify_m: 0,
        })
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

fn load_gdn_mixer_pass(
    p: &mut WeightPass<'_>,
    loader: &xedeek_hf::SafetensorsLoader,
    lp: &str,
    gdn_layer_idx: usize,
    hidden: usize,
    (gdn_qkv, gdn_v, gdn_vh, gdn_hd, gdn_conv_k): (usize, usize, usize, usize, usize),
    fallback: TensorDType,
    fp8_block: (usize, usize),
) -> Result<Q38GdnLayerWeights, EngineError> {
    let qkv_k = format!("{lp}.linear_attn.in_proj_qkv");
    let z_k = format!("{lp}.linear_attn.in_proj_z");
    let qkv_q = WeightQuant::from_tensor_dtype(probe_linear_dtype(loader, &qkv_k, fallback))?;
    let z_q = WeightQuant::from_tensor_dtype(probe_linear_dtype(loader, &z_k, fallback))?;
    let (qkv_wb, qkv_sb) = (
        qkv_q.qweight_bytes(gdn_qkv, hidden),
        qkv_q.scale_bytes(gdn_qkv, hidden),
    );
    let (z_wb, z_sb) = (
        z_q.qweight_bytes(gdn_v, hidden),
        z_q.scale_bytes(gdn_v, hidden),
    );
    let (mut qkv, mut z) = (LinearWeight::default(), LinearWeight::default());
    if qkv_q == WeightQuant::W4A16G128 && z_q == WeightQuant::W4A16G128 {
        let (aw, as_) = (p.step_alloc(qkv_wb + z_wb)?, p.step_alloc(qkv_sb + z_sb)?);
        if p.is_upload() {
            let gq = load_linear(loader, &qkv_k, fallback, fp8_block)?;
            let gz = load_linear(loader, &z_k, fallback, fp8_block)?;
            p.upload_with(|arena, list, ring| {
                let w = DevSlice::from_alloc(arena, aw)?;
                let s = DevSlice::from_alloc(arena, as_)?;
                qkv = upload_packed_linear_arena(arena, list, ring, &gq, w, s)?;
                z = upload_packed_linear_arena(
                    arena,
                    list,
                    ring,
                    &gz,
                    w.offset_bytes(qkv_wb),
                    s.offset_bytes(qkv_sb),
                )?;
                Ok(())
            })?;
        }
    } else {
        qkv = p.linear_fixed(&qkv_k, qkv_q, fallback, gdn_qkv, hidden)?;
        z = p.linear_fixed(&z_k, z_q, fallback, gdn_v, hidden)?;
    }
    let a_w = p.f16(
        &format!("{lp}.linear_attn.in_proj_a.weight"),
        gdn_vh * hidden,
    )?;
    let b_w = p.f16(
        &format!("{lp}.linear_attn.in_proj_b.weight"),
        gdn_vh * hidden,
    )?;
    let conv_w = p.custom_f32s(gdn_conv_k * gdn_qkv, || {
        Ok(load_conv1d_tap_major_f32(loader, &format!("{lp}.linear_attn.conv1d.weight"))?.2)
    })?;
    let a_log = p.f32(&format!("{lp}.linear_attn.A_log"), gdn_vh)?;
    let dt_bias = p.f32(&format!("{lp}.linear_attn.dt_bias"), gdn_vh)?;
    // Standard ones-initialized RMSNormGated: NO +1.0 shift.
    let norm_w = p.norm(&format!("{lp}.linear_attn.norm.weight"), false, gdn_hd)?;
    let out = p.linear_probed(
        &format!("{lp}.linear_attn.out_proj"),
        fallback,
        hidden,
        gdn_v,
    )?;
    Ok(Q38GdnLayerWeights {
        gdn_layer_idx,
        qkv,
        z,
        a_w,
        b_w,
        conv_w,
        a_log,
        dt_bias,
        norm_w,
        out,
    })
}

fn load_full_attn_mixer_pass(
    p: &mut WeightPass<'_>,
    loader: &xedeek_hf::SafetensorsLoader,
    lp: &str,
    kv_layer_idx: usize,
    hidden: usize,
    (n_heads, head_dim, q_dim, qkv_dim): (usize, usize, usize, usize),
    fallback: TensorDType,
    fp8_block: (usize, usize),
) -> Result<Q38FullAttnLayerWeights, EngineError> {
    let (qp, kp, vp) = (
        format!("{lp}.self_attn.q_proj"),
        format!("{lp}.self_attn.k_proj"),
        format!("{lp}.self_attn.v_proj"),
    );
    let (aw, as_, agw, alloc_gs) = if p.is_upload() {
        (
            p.step_alloc(0)?,
            p.step_alloc(0)?,
            p.step_alloc(0)?,
            p.step_alloc(0)?,
        )
    } else {
        let qkv_q =
            WeightQuant::from_tensor_dtype(probe_qkv_dtype(loader, &qp, &kp, &vp, fallback))?;
        let gate_q = WeightQuant::from_tensor_dtype(probe_linear_dtype(loader, &qp, fallback))?;
        (
            p.step_alloc(qkv_q.qweight_bytes(qkv_dim, hidden))?,
            p.step_alloc(qkv_q.scale_bytes(qkv_dim, hidden))?,
            p.step_alloc(gate_q.qweight_bytes(q_dim, hidden))?,
            p.step_alloc(gate_q.scale_bytes(q_dim, hidden))?,
        )
    };
    let (mut qkv, mut attn_gate) = (QkvWeight::default(), LinearWeight::default());
    if p.is_upload() {
        let (q_p, gate_p) =
            load_deinterleaved_q_gate(loader, &qp, n_heads, head_dim, fallback, fp8_block)?;
        let k_p = load_linear(loader, &kp, fallback, fp8_block)?;
        let v_p = load_linear(loader, &vp, fallback, fp8_block)?;
        let qkv_p = concat_packed_linears(&[q_p, k_p, v_p])?;
        let qkv_w = p.upload_alloc(aw, qkv_p.qweight_bytes())?;
        let qkv_s = p.upload_alloc(as_, qkv_p.scale_bytes())?;
        let qkv_gs = qkv_p.qkv_global_scales();
        let qkv_quant = WeightQuant::from_tensor_dtype(qkv_p.dtype())?;
        p.need_qkv_planar |= qkv_quant == WeightQuant::Nvfp4G16 && !qkv_scales_equal(qkv_gs);
        p.need_f16_dense |= qkv_quant == WeightQuant::F16 || gate_p.dtype() == TensorDType::F16;
        qkv = QkvWeight {
            quant: qkv_quant,
            w: qkv_w,
            s: qkv_s,
            bias: DevSlice::null(),
            gs: qkv_gs,
        };
        p.upload_with(|arena, list, ring| {
            let w = DevSlice::from_alloc(arena, agw)?;
            let s = crate::arena_upload::opt_slice(arena, alloc_gs)?;
            attn_gate = upload_packed_linear_arena(arena, list, ring, &gate_p, w, s)?;
            Ok(())
        })?;
    }
    let q_norm = p.norm(&format!("{lp}.self_attn.q_norm.weight"), true, head_dim)?;
    let k_norm = p.norm(&format!("{lp}.self_attn.k_norm.weight"), true, head_dim)?;
    let o_proj = p.linear_probed(&format!("{lp}.self_attn.o_proj"), fallback, hidden, q_dim)?;
    Ok(Q38FullAttnLayerWeights {
        kv_layer_idx,
        qkv,
        attn_gate,
        q_norm,
        k_norm,
        o_proj,
    })
}
