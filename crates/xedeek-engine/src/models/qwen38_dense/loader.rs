//! Direct HuggingFace Safetensors 2-pass weight loading, GDN state allocation, Partial-RoPE table
//! generation, and lazy speculative rollback buffers for `Qwen3.8-27B` dense hybrid GDN + Full-Attn.

use std::path::{Path, PathBuf};
use std::time::Instant;

use xedeek_core::quant::kv_q4::KvQuantMode;
use xedeek_core::{ModelConfig, TensorDType};
use xedeek_hf::{
    concat_packed_linears, inspect_hf_dir, load_conv1d_tap_major_f32, load_deinterleaved_q_gate,
    load_fused_gate_up, load_linear, load_norm_f32, load_tensor_f16_bytes, loader_has_nvfp4,
    loader_has_prequant, probe_gate_up_dtype, probe_linear_dtype, probe_qkv_dtype,
    SafetensorsLoader,
};
use xedeek_l0::{
    ArenaAlloc, AttnGateType, DeviceArena, DeviceBuffer, ImmediateList, KernelCatalog, KernelUnit,
    L0Context, L0Runtime, PinnedHostBuffer,
};

use crate::causal_target::{
    qkv_scales_equal, upload_bytes_arena, upload_f32_arena, with_upload_ring, AuxCaptureBuf,
    DenseNvfp4SeqBuf, DevSlice, MAX_VERIFY_M, ZERO_ALLOC,
};
use crate::dflash2::DFlash2Runner;
use crate::kv::paged::PagedKvDevice;
use crate::lm_head::{LmHeadDevice, WeightQuant};
use crate::qwen38_dense::l2_cache::{Qwen38L2Cache, QWEN38_L2_STAGE_CAP_BYTES};
use crate::qwen3_dense::build_rope_tables;
use crate::EngineError;

/// Maximum concurrent continuous-batching slots supported by [`super::Qwen38DenseTarget`] (`4`).
pub const MAX_QWEN38_DENSE_BATCH_SIZE: usize = 4;

/// Loader and runtime configuration for [`super::Qwen38DenseRunner`].
#[derive(Debug, Clone)]
pub struct Qwen38DenseOptions {
    /// Directory containing `xedeek_acm_g10.zebin_pack` or `.cpp.o` bundles.
    pub kernels_dir: PathBuf,
    /// Maximum sequence length in tokens (clamped to `config.max_position_embeddings`).
    pub max_ctx: usize,
    /// Maximum prompt tokens processed per prefill chunk (`1..=512`).
    pub prefill_chunk_m: usize,
    /// Host RAM L2 radix prefix cache budget in MiB (`0` disables L2 caching).
    pub l2_cache_mb: usize,
    /// Maximum concurrent active sequence slots (`1` = single-stream; `2..=4` = continuous batching).
    pub max_batch_size: usize,
}

impl Default for Qwen38DenseOptions {
    fn default() -> Self {
        Self {
            kernels_dir: xedeek_l0::resolve_kernels_path(),
            max_ctx: 4096,
            prefill_chunk_m: 256,
            l2_cache_mb: 512,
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
    let conv = layers * 4 * gdn_qkv_dim * 2;
    let rec = layers * gdn_num_v_heads * gdn_head_dim * gdn_head_dim * 4;
    (conv, rec)
}

#[derive(Clone, Copy)]
pub(crate) struct Q38LayerWeights {
    pub(crate) is_gdn: bool,
    pub(crate) kv_layer_idx: usize,
    pub(crate) gdn_layer_idx: usize,
    pub(crate) attn_norm: DevSlice,
    pub(crate) mlp_norm: DevSlice,
    pub(crate) gate_up_quant: WeightQuant,
    pub(crate) gate_up_w: DevSlice,
    pub(crate) gate_up_s: DevSlice,
    pub(crate) gate_up_gs: DevSlice,
    pub(crate) down_quant: WeightQuant,
    pub(crate) down_w: DevSlice,
    pub(crate) down_s: DevSlice,
    pub(crate) down_gs: f32,
    // GDN weights
    pub(crate) gdn_qkv_quant: WeightQuant,
    pub(crate) gdn_qkv_w: DevSlice,
    pub(crate) gdn_qkv_s: DevSlice,
    pub(crate) gdn_qkv_gs: f32,
    pub(crate) gdn_z_quant: WeightQuant,
    pub(crate) gdn_z_w: DevSlice,
    pub(crate) gdn_z_s: DevSlice,
    pub(crate) gdn_z_gs: f32,
    pub(crate) gdn_a_w: DevSlice,
    pub(crate) gdn_b_w: DevSlice,
    pub(crate) gdn_conv_w: DevSlice,
    pub(crate) gdn_a_log: DevSlice,
    pub(crate) gdn_dt_bias: DevSlice,
    pub(crate) gdn_norm_w: DevSlice,
    pub(crate) gdn_out_quant: WeightQuant,
    pub(crate) gdn_out_w: DevSlice,
    pub(crate) gdn_out_s: DevSlice,
    pub(crate) gdn_out_gs: f32,
    // Full-Attention weights (head_dim=256, 25% Partial-RoPE, output gate)
    pub(crate) qkv_quant: WeightQuant,
    pub(crate) qkv_w: DevSlice,
    pub(crate) qkv_s: DevSlice,
    pub(crate) qkv_gs: [f32; 3],
    pub(crate) attn_gate_quant: WeightQuant,
    pub(crate) attn_gate_w: DevSlice,
    pub(crate) attn_gate_s: DevSlice,
    pub(crate) attn_gate_gs: f32,
    pub(crate) q_norm: DevSlice,
    pub(crate) k_norm: DevSlice,
    pub(crate) o_quant: WeightQuant,
    pub(crate) o_w: DevSlice,
    pub(crate) o_s: DevSlice,
    pub(crate) o_gs: f32,
}

impl Default for Q38LayerWeights {
    fn default() -> Self {
        let null = DevSlice::null();
        Self {
            is_gdn: false,
            kv_layer_idx: 0,
            gdn_layer_idx: 0,
            attn_norm: null,
            mlp_norm: null,
            gate_up_quant: WeightQuant::W4A16G128,
            gate_up_w: null,
            gate_up_s: null,
            gate_up_gs: null,
            down_quant: WeightQuant::W4A16G128,
            down_w: null,
            down_s: null,
            down_gs: 1.0,
            gdn_qkv_quant: WeightQuant::W4A16G128,
            gdn_qkv_w: null,
            gdn_qkv_s: null,
            gdn_qkv_gs: 1.0,
            gdn_z_quant: WeightQuant::W4A16G128,
            gdn_z_w: null,
            gdn_z_s: null,
            gdn_z_gs: 1.0,
            gdn_a_w: null,
            gdn_b_w: null,
            gdn_conv_w: null,
            gdn_a_log: null,
            gdn_dt_bias: null,
            gdn_norm_w: null,
            gdn_out_quant: WeightQuant::W4A16G128,
            gdn_out_w: null,
            gdn_out_s: null,
            gdn_out_gs: 1.0,
            qkv_quant: WeightQuant::W4A16G128,
            qkv_w: null,
            qkv_s: null,
            qkv_gs: [1.0; 3],
            attn_gate_quant: WeightQuant::W4A16G128,
            attn_gate_w: null,
            attn_gate_s: null,
            attn_gate_gs: 1.0,
            q_norm: null,
            k_norm: null,
            o_quant: WeightQuant::W4A16G128,
            o_w: null,
            o_s: null,
            o_gs: 1.0,
        }
    }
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
        let d_conv_snap = DeviceBuffer::alloc_aligned(ctx, num_gdn * 4 * gdn_qkv * 2)?;
        let d_rec_snap = DeviceBuffer::alloc_aligned(ctx, num_gdn * gdn_vh * gdn_hd * gdn_hd * 4)?;
        let d_replay_qkv = DeviceBuffer::alloc_aligned(ctx, num_gdn * MAX_VERIFY_M * gdn_qkv * 2)?;
        let d_replay_a = DeviceBuffer::alloc_aligned(ctx, num_gdn * MAX_VERIFY_M * gdn_vh * 2)?;
        let d_replay_b = DeviceBuffer::alloc_aligned(ctx, num_gdn * MAX_VERIFY_M * gdn_vh * 2)?;

        let mut ptr_bytes = Vec::with_capacity(num_gdn * 24);
        for lw in layers.iter().filter(|l| l.is_gdn) {
            ptr_bytes.extend_from_slice(&lw.gdn_conv_w.addr.to_le_bytes());
            ptr_bytes.extend_from_slice(&lw.gdn_a_log.addr.to_le_bytes());
            ptr_bytes.extend_from_slice(&lw.gdn_dt_bias.addr.to_le_bytes());
        }
        let mut d_layer_ptrs = DeviceBuffer::alloc_aligned(ctx, ptr_bytes.len())?;
        let mut h_stage = PinnedHostBuffer::alloc_aligned(ctx, ptr_bytes.len())?;
        h_stage.write_bytes(&ptr_bytes)?;
        list.copy_h2d(&mut d_layer_ptrs, &h_stage, ptr_bytes.len(), None, &[])?;
        list.synchronize()?;
        Ok(Self {
            d_conv_snap,
            d_rec_snap,
            d_replay_qkv,
            d_replay_a,
            d_replay_b,
            d_layer_ptrs,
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

pub(crate) struct Qwen38DenseLoaded {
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
    pub(crate) l2_cache: Qwen38L2Cache,
    pub(crate) l2_stage: Option<PinnedHostBuffer>,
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

enum LayerBranchAllocs {
    Gdn {
        qkv_quant: WeightQuant,
        qkv_w: ArenaAlloc,
        qkv_s: ArenaAlloc,
        qkv_w_bytes: usize,
        qkv_s_bytes: usize,
        z_quant: WeightQuant,
        z_fused: bool,
        z_w: ArenaAlloc,
        z_s: ArenaAlloc,
        a_w: ArenaAlloc,
        b_w: ArenaAlloc,
        conv_w: ArenaAlloc,
        a_log: ArenaAlloc,
        dt_bias: ArenaAlloc,
        norm_w: ArenaAlloc,
        out_quant: WeightQuant,
        out_w: ArenaAlloc,
        out_s: ArenaAlloc,
    },
    FullAttn {
        qkv_quant: WeightQuant,
        qkv_w: ArenaAlloc,
        qkv_s: ArenaAlloc,
        gate_quant: WeightQuant,
        gate_w: ArenaAlloc,
        gate_s: ArenaAlloc,
        q_norm: ArenaAlloc,
        k_norm: ArenaAlloc,
        o_quant: WeightQuant,
        o_w: ArenaAlloc,
        o_s: ArenaAlloc,
    },
}

struct Q38LayerAllocs {
    attn_norm: ArenaAlloc,
    mlp_norm: ArenaAlloc,
    gu_quant: WeightQuant,
    gu_w: ArenaAlloc,
    gu_s: ArenaAlloc,
    gu_gs: ArenaAlloc,
    dn_quant: WeightQuant,
    dn_w: ArenaAlloc,
    dn_s: ArenaAlloc,
    branch: LayerBranchAllocs,
}

impl Qwen38DenseLoaded {
    pub(crate) fn load(hf_dir: &Path, opts: &Qwen38DenseOptions) -> Result<Self, EngineError> {
        let t0 = Instant::now();
        let manifest = inspect_hf_dir(hf_dir)?;
        let loader = SafetensorsLoader::open(hf_dir)?;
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
        let max_ctx = opts
            .max_ctx
            .min(cfg.max_position_embeddings as usize)
            .max(1);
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

        let embed_key = loader
            .find_first(&[
                "model.language_model.embed_tokens.weight",
                "model.embed_tokens.weight",
            ])
            .ok_or_else(|| {
                EngineError::Runtime("missing embed_tokens.weight in Qwen3.8 HF directory".into())
            })?;
        let (_, embed_tokens_f16) = load_tensor_f16_bytes(&loader, embed_key)?;

        let has_lm_head = loader.has("lm_head.weight")
            || loader_has_nvfp4(&loader, "lm_head")
            || loader_has_prequant(&loader, "lm_head");
        let lm_prefix = if cfg.tie_word_embeddings || !has_lm_head {
            embed_key
                .strip_suffix(".weight")
                .unwrap_or("model.embed_tokens")
        } else {
            "lm_head"
        };
        let lm_packed = load_linear(&loader, lm_prefix, manifest.lm_head_dtype, fp8_block)?;
        let lm_head = LmHeadDevice::load_from_packed(&ctx, list, &lm_packed, MAX_VERIFY_M)?;
        drop(lm_packed);

        let max_slots = opts.max_batch_size.clamp(1, MAX_QWEN38_DENSE_BATCH_SIZE);
        let kv = PagedKvDevice::from_qwen3_config_with_slots(
            &cfg,
            &ctx,
            max_ctx,
            KvQuantMode::Q8_0,
            0,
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

        // Pass 1: metadata-only dtype probing to reserve exact DeviceArena sizes upfront.
        let mut weight_arena = DeviceArena::new();
        let final_norm_a = weight_arena.reserve(hidden * 4)?;
        let mut layer_allocs = Vec::with_capacity(n_layers);
        let mut num_gdn_layers = 0usize;
        for l in 0..n_layers {
            let lp = format!("{layer_prefix}{l}");
            let is_gdn = cfg.is_gdn_layer(l as u32);
            let gu_quant = WeightQuant::from_tensor_dtype(probe_gate_up_dtype(
                &loader,
                &format!("{lp}.mlp.gate_proj"),
                &format!("{lp}.mlp.up_proj"),
                TensorDType::W4A16G128,
            ))?;
            let dn_quant = WeightQuant::from_tensor_dtype(probe_linear_dtype(
                &loader,
                &format!("{lp}.mlp.down_proj"),
                TensorDType::W4A16G128,
            ))?;
            let attn_norm = weight_arena.reserve(hidden * 4)?;
            let mlp_norm = weight_arena.reserve(hidden * 4)?;
            let gu_w = weight_arena.reserve(gu_quant.qweight_bytes(2 * inter, hidden))?;
            let gu_s = weight_arena.reserve(gu_quant.scale_bytes(2 * inter, hidden))?;
            let gu_gs = if gu_quant == WeightQuant::Nvfp4G16 {
                weight_arena.reserve(8)?
            } else {
                ZERO_ALLOC
            };
            let dn_w = weight_arena.reserve(dn_quant.qweight_bytes(hidden, inter))?;
            let dn_s = weight_arena.reserve(dn_quant.scale_bytes(hidden, inter))?;

            let branch = if is_gdn {
                num_gdn_layers += 1;
                let qkv_quant = WeightQuant::from_tensor_dtype(probe_linear_dtype(
                    &loader,
                    &format!("{lp}.linear_attn.in_proj_qkv"),
                    TensorDType::W4A16G128,
                ))?;
                let z_quant = WeightQuant::from_tensor_dtype(probe_linear_dtype(
                    &loader,
                    &format!("{lp}.linear_attn.in_proj_z"),
                    TensorDType::W4A16G128,
                ))?;
                let out_quant = WeightQuant::from_tensor_dtype(probe_linear_dtype(
                    &loader,
                    &format!("{lp}.linear_attn.out_proj"),
                    TensorDType::W4A16G128,
                ))?;
                let qkv_w_bytes = qkv_quant.qweight_bytes(gdn_qkv, hidden);
                let qkv_s_bytes = qkv_quant.scale_bytes(gdn_qkv, hidden);
                let z_w_bytes = z_quant.qweight_bytes(gdn_v, hidden);
                let z_s_bytes = z_quant.scale_bytes(gdn_v, hidden);
                let z_fused =
                    qkv_quant == WeightQuant::W4A16G128 && z_quant == WeightQuant::W4A16G128;
                let (qkv_w, qkv_s, z_w, z_s) = if z_fused {
                    (
                        weight_arena.reserve(qkv_w_bytes + z_w_bytes)?,
                        weight_arena.reserve(qkv_s_bytes + z_s_bytes)?,
                        ZERO_ALLOC,
                        ZERO_ALLOC,
                    )
                } else {
                    (
                        weight_arena.reserve(qkv_w_bytes)?,
                        weight_arena.reserve(qkv_s_bytes)?,
                        weight_arena.reserve(z_w_bytes)?,
                        weight_arena.reserve(z_s_bytes)?,
                    )
                };
                LayerBranchAllocs::Gdn {
                    qkv_quant,
                    qkv_w,
                    qkv_s,
                    qkv_w_bytes,
                    qkv_s_bytes,
                    z_quant,
                    z_fused,
                    z_w,
                    z_s,
                    a_w: weight_arena.reserve(gdn_vh * hidden * 2)?,
                    b_w: weight_arena.reserve(gdn_vh * hidden * 2)?,
                    conv_w: weight_arena.reserve(gdn_conv_k * gdn_qkv * 4)?,
                    a_log: weight_arena.reserve(gdn_vh * 4)?,
                    dt_bias: weight_arena.reserve(gdn_vh * 4)?,
                    norm_w: weight_arena.reserve(gdn_hd * 4)?,
                    out_quant,
                    out_w: weight_arena.reserve(out_quant.qweight_bytes(hidden, gdn_v))?,
                    out_s: weight_arena.reserve(out_quant.scale_bytes(hidden, gdn_v))?,
                }
            } else {
                let qkv_quant = WeightQuant::from_tensor_dtype(probe_qkv_dtype(
                    &loader,
                    &format!("{lp}.self_attn.q_proj"),
                    &format!("{lp}.self_attn.k_proj"),
                    &format!("{lp}.self_attn.v_proj"),
                    TensorDType::W4A16G128,
                ))?;
                let gate_quant = WeightQuant::from_tensor_dtype(probe_linear_dtype(
                    &loader,
                    &format!("{lp}.self_attn.q_proj"),
                    TensorDType::W4A16G128,
                ))?;
                let o_quant = WeightQuant::from_tensor_dtype(probe_linear_dtype(
                    &loader,
                    &format!("{lp}.self_attn.o_proj"),
                    TensorDType::W4A16G128,
                ))?;
                LayerBranchAllocs::FullAttn {
                    qkv_quant,
                    qkv_w: weight_arena.reserve(qkv_quant.qweight_bytes(qkv_dim, hidden))?,
                    qkv_s: weight_arena.reserve(qkv_quant.scale_bytes(qkv_dim, hidden))?,
                    gate_quant,
                    gate_w: weight_arena.reserve(gate_quant.qweight_bytes(q_dim, hidden))?,
                    gate_s: weight_arena.reserve(gate_quant.scale_bytes(q_dim, hidden))?,
                    q_norm: weight_arena.reserve(head_dim * 4)?,
                    k_norm: weight_arena.reserve(head_dim * 4)?,
                    o_quant,
                    o_w: weight_arena.reserve(o_quant.qweight_bytes(hidden, q_dim))?,
                    o_s: weight_arena.reserve(o_quant.scale_bytes(hidden, q_dim))?,
                }
            };
            layer_allocs.push(Q38LayerAllocs {
                attn_norm,
                mlp_norm,
                gu_quant,
                gu_w,
                gu_s,
                gu_gs,
                dn_quant,
                dn_w,
                dn_s,
                branch,
            });
        }
        weight_arena.materialize(&ctx)?;

        // Pass 2: stream layer-by-layer (`+1.0` RMSNorm shift on all norms EXCEPT `linear_attn.norm.weight`).
        let final_norm_key = loader
            .find_first(&["model.language_model.norm.weight", "model.norm.weight"])
            .ok_or_else(|| {
                EngineError::Runtime("missing norm.weight in Qwen3.8 HF directory".into())
            })?;
        let final_norm = DevSlice::from_alloc(&weight_arena, final_norm_a)?;
        let mut layers = Vec::with_capacity(n_layers);
        let (mut gdn_seq, mut kv_seq) = (0usize, 0usize);
        let (mut need_qkv_planar, mut need_nvfp4_seq) = (false, false);

        with_upload_ring(&ctx, list, |ring, list| {
            upload_f32_arena(
                &mut weight_arena,
                list,
                ring,
                final_norm,
                &load_norm_f32(&loader, final_norm_key, true)?,
            )?;

            for (l, a) in layer_allocs.iter().enumerate() {
                let lp = format!("{layer_prefix}{l}");
                let is_gdn = matches!(a.branch, LayerBranchAllocs::Gdn { .. });
                let mut lw = Q38LayerWeights {
                    is_gdn,
                    gate_up_quant: a.gu_quant,
                    down_quant: a.dn_quant,
                    ..Default::default()
                };
                if is_gdn {
                    lw.gdn_layer_idx = gdn_seq;
                    gdn_seq += 1;
                } else {
                    lw.kv_layer_idx = kv_seq;
                    kv_seq += 1;
                }

                lw.attn_norm = DevSlice::from_alloc(&weight_arena, a.attn_norm)?;
                upload_f32_arena(
                    &mut weight_arena,
                    list,
                    ring,
                    lw.attn_norm,
                    &load_norm_f32(&loader, &format!("{lp}.input_layernorm.weight"), true)?,
                )?;

                lw.mlp_norm = DevSlice::from_alloc(&weight_arena, a.mlp_norm)?;
                upload_f32_arena(
                    &mut weight_arena,
                    list,
                    ring,
                    lw.mlp_norm,
                    &load_norm_f32(
                        &loader,
                        &format!("{lp}.post_attention_layernorm.weight"),
                        true,
                    )?,
                )?;

                let gu = load_fused_gate_up(
                    &loader,
                    &format!("{lp}.mlp.gate_proj"),
                    &format!("{lp}.mlp.up_proj"),
                    TensorDType::W4A16G128,
                    fp8_block,
                )?;
                lw.gate_up_w = DevSlice::from_alloc(&weight_arena, a.gu_w)?;
                lw.gate_up_s = DevSlice::from_alloc(&weight_arena, a.gu_s)?;
                upload_bytes_arena(
                    &mut weight_arena,
                    list,
                    ring,
                    lw.gate_up_w,
                    gu.qweight_bytes(),
                )?;
                upload_bytes_arena(
                    &mut weight_arena,
                    list,
                    ring,
                    lw.gate_up_s,
                    gu.scale_bytes(),
                )?;
                if a.gu_quant == WeightQuant::Nvfp4G16 {
                    need_nvfp4_seq = true;
                    let ds = DevSlice::from_alloc(&weight_arena, a.gu_gs)?;
                    upload_f32_arena(
                        &mut weight_arena,
                        list,
                        ring,
                        ds,
                        &gu.gate_up_global_scales(),
                    )?;
                    lw.gate_up_gs = ds;
                }
                drop(gu);

                let dn = load_linear(
                    &loader,
                    &format!("{lp}.mlp.down_proj"),
                    TensorDType::W4A16G128,
                    fp8_block,
                )?;
                lw.down_w = DevSlice::from_alloc(&weight_arena, a.dn_w)?;
                lw.down_s = DevSlice::from_alloc(&weight_arena, a.dn_s)?;
                upload_bytes_arena(&mut weight_arena, list, ring, lw.down_w, dn.qweight_bytes())?;
                upload_bytes_arena(&mut weight_arena, list, ring, lw.down_s, dn.scale_bytes())?;
                lw.down_gs = dn.global_scale();
                drop(dn);

                match &a.branch {
                    LayerBranchAllocs::Gdn {
                        qkv_quant,
                        qkv_w,
                        qkv_s,
                        qkv_w_bytes,
                        qkv_s_bytes,
                        z_quant,
                        z_fused,
                        z_w,
                        z_s,
                        a_w,
                        b_w,
                        conv_w,
                        a_log,
                        dt_bias,
                        norm_w,
                        out_quant,
                        out_w,
                        out_s,
                    } => {
                        lw.gdn_qkv_quant = *qkv_quant;
                        let gqkv = load_linear(
                            &loader,
                            &format!("{lp}.linear_attn.in_proj_qkv"),
                            TensorDType::W4A16G128,
                            fp8_block,
                        )?;
                        lw.gdn_qkv_w = DevSlice::from_alloc(&weight_arena, *qkv_w)?;
                        lw.gdn_qkv_s = DevSlice::from_alloc(&weight_arena, *qkv_s)?;
                        upload_bytes_arena(
                            &mut weight_arena,
                            list,
                            ring,
                            lw.gdn_qkv_w,
                            gqkv.qweight_bytes(),
                        )?;
                        upload_bytes_arena(
                            &mut weight_arena,
                            list,
                            ring,
                            lw.gdn_qkv_s,
                            gqkv.scale_bytes(),
                        )?;
                        lw.gdn_qkv_gs = gqkv.global_scale();
                        drop(gqkv);

                        lw.gdn_z_quant = *z_quant;
                        let gz = load_linear(
                            &loader,
                            &format!("{lp}.linear_attn.in_proj_z"),
                            TensorDType::W4A16G128,
                            fp8_block,
                        )?;
                        if *z_fused {
                            lw.gdn_z_w = lw.gdn_qkv_w.offset_bytes(*qkv_w_bytes);
                            lw.gdn_z_s = lw.gdn_qkv_s.offset_bytes(*qkv_s_bytes);
                        } else {
                            lw.gdn_z_w = DevSlice::from_alloc(&weight_arena, *z_w)?;
                            lw.gdn_z_s = DevSlice::from_alloc(&weight_arena, *z_s)?;
                        }
                        upload_bytes_arena(
                            &mut weight_arena,
                            list,
                            ring,
                            lw.gdn_z_w,
                            gz.qweight_bytes(),
                        )?;
                        upload_bytes_arena(
                            &mut weight_arena,
                            list,
                            ring,
                            lw.gdn_z_s,
                            gz.scale_bytes(),
                        )?;
                        lw.gdn_z_gs = gz.global_scale();
                        drop(gz);

                        let (_, a_f16) = load_tensor_f16_bytes(
                            &loader,
                            &format!("{lp}.linear_attn.in_proj_a.weight"),
                        )?;
                        lw.gdn_a_w = DevSlice::from_alloc(&weight_arena, *a_w)?;
                        upload_bytes_arena(&mut weight_arena, list, ring, lw.gdn_a_w, &a_f16)?;

                        let (_, b_f16) = load_tensor_f16_bytes(
                            &loader,
                            &format!("{lp}.linear_attn.in_proj_b.weight"),
                        )?;
                        lw.gdn_b_w = DevSlice::from_alloc(&weight_arena, *b_w)?;
                        upload_bytes_arena(&mut weight_arena, list, ring, lw.gdn_b_w, &b_f16)?;

                        let (_, _, conv_tm) = load_conv1d_tap_major_f32(
                            &loader,
                            &format!("{lp}.linear_attn.conv1d.weight"),
                        )?;
                        lw.gdn_conv_w = DevSlice::from_alloc(&weight_arena, *conv_w)?;
                        upload_f32_arena(&mut weight_arena, list, ring, lw.gdn_conv_w, &conv_tm)?;

                        let (_, a_log_v) = loader.load_f32(&format!("{lp}.linear_attn.A_log"))?;
                        lw.gdn_a_log = DevSlice::from_alloc(&weight_arena, *a_log)?;
                        upload_f32_arena(&mut weight_arena, list, ring, lw.gdn_a_log, &a_log_v)?;

                        let (_, dtb_v) = loader.load_f32(&format!("{lp}.linear_attn.dt_bias"))?;
                        lw.gdn_dt_bias = DevSlice::from_alloc(&weight_arena, *dt_bias)?;
                        upload_f32_arena(&mut weight_arena, list, ring, lw.gdn_dt_bias, &dtb_v)?;

                        // Standard ones-initialized RMSNormGated: NO +1.0 shift.
                        let gnorm_v = load_norm_f32(
                            &loader,
                            &format!("{lp}.linear_attn.norm.weight"),
                            false,
                        )?;
                        lw.gdn_norm_w = DevSlice::from_alloc(&weight_arena, *norm_w)?;
                        upload_f32_arena(&mut weight_arena, list, ring, lw.gdn_norm_w, &gnorm_v)?;

                        lw.gdn_out_quant = *out_quant;
                        let gout = load_linear(
                            &loader,
                            &format!("{lp}.linear_attn.out_proj"),
                            TensorDType::W4A16G128,
                            fp8_block,
                        )?;
                        lw.gdn_out_w = DevSlice::from_alloc(&weight_arena, *out_w)?;
                        lw.gdn_out_s = DevSlice::from_alloc(&weight_arena, *out_s)?;
                        upload_bytes_arena(
                            &mut weight_arena,
                            list,
                            ring,
                            lw.gdn_out_w,
                            gout.qweight_bytes(),
                        )?;
                        upload_bytes_arena(
                            &mut weight_arena,
                            list,
                            ring,
                            lw.gdn_out_s,
                            gout.scale_bytes(),
                        )?;
                        lw.gdn_out_gs = gout.global_scale();
                        drop(gout);
                    }
                    LayerBranchAllocs::FullAttn {
                        qkv_quant,
                        qkv_w,
                        qkv_s,
                        gate_quant,
                        gate_w,
                        gate_s,
                        q_norm,
                        k_norm,
                        o_quant,
                        o_w,
                        o_s,
                    } => {
                        let (q_p, gate_p) = load_deinterleaved_q_gate(
                            &loader,
                            &format!("{lp}.self_attn.q_proj"),
                            n_heads,
                            head_dim,
                            TensorDType::W4A16G128,
                            fp8_block,
                        )?;
                        let k_p = load_linear(
                            &loader,
                            &format!("{lp}.self_attn.k_proj"),
                            TensorDType::W4A16G128,
                            fp8_block,
                        )?;
                        let v_p = load_linear(
                            &loader,
                            &format!("{lp}.self_attn.v_proj"),
                            TensorDType::W4A16G128,
                            fp8_block,
                        )?;
                        let qkv_p = concat_packed_linears(&[q_p, k_p, v_p])?;
                        lw.qkv_quant = *qkv_quant;
                        lw.qkv_w = DevSlice::from_alloc(&weight_arena, *qkv_w)?;
                        lw.qkv_s = DevSlice::from_alloc(&weight_arena, *qkv_s)?;
                        upload_bytes_arena(
                            &mut weight_arena,
                            list,
                            ring,
                            lw.qkv_w,
                            qkv_p.qweight_bytes(),
                        )?;
                        upload_bytes_arena(
                            &mut weight_arena,
                            list,
                            ring,
                            lw.qkv_s,
                            qkv_p.scale_bytes(),
                        )?;
                        lw.qkv_gs = qkv_p.qkv_global_scales();
                        if lw.qkv_quant == WeightQuant::Nvfp4G16 && !qkv_scales_equal(lw.qkv_gs) {
                            need_qkv_planar = true;
                        }
                        drop(qkv_p);

                        lw.attn_gate_quant = *gate_quant;
                        lw.attn_gate_w = DevSlice::from_alloc(&weight_arena, *gate_w)?;
                        lw.attn_gate_s = DevSlice::from_alloc(&weight_arena, *gate_s)?;
                        upload_bytes_arena(
                            &mut weight_arena,
                            list,
                            ring,
                            lw.attn_gate_w,
                            gate_p.qweight_bytes(),
                        )?;
                        upload_bytes_arena(
                            &mut weight_arena,
                            list,
                            ring,
                            lw.attn_gate_s,
                            gate_p.scale_bytes(),
                        )?;
                        lw.attn_gate_gs = gate_p.global_scale();
                        drop(gate_p);

                        lw.q_norm = DevSlice::from_alloc(&weight_arena, *q_norm)?;
                        upload_f32_arena(
                            &mut weight_arena,
                            list,
                            ring,
                            lw.q_norm,
                            &load_norm_f32(
                                &loader,
                                &format!("{lp}.self_attn.q_norm.weight"),
                                true,
                            )?,
                        )?;
                        lw.k_norm = DevSlice::from_alloc(&weight_arena, *k_norm)?;
                        upload_f32_arena(
                            &mut weight_arena,
                            list,
                            ring,
                            lw.k_norm,
                            &load_norm_f32(
                                &loader,
                                &format!("{lp}.self_attn.k_norm.weight"),
                                true,
                            )?,
                        )?;

                        lw.o_quant = *o_quant;
                        let o_p = load_linear(
                            &loader,
                            &format!("{lp}.self_attn.o_proj"),
                            TensorDType::W4A16G128,
                            fp8_block,
                        )?;
                        lw.o_w = DevSlice::from_alloc(&weight_arena, *o_w)?;
                        lw.o_s = DevSlice::from_alloc(&weight_arena, *o_s)?;
                        upload_bytes_arena(
                            &mut weight_arena,
                            list,
                            ring,
                            lw.o_w,
                            o_p.qweight_bytes(),
                        )?;
                        upload_bytes_arena(
                            &mut weight_arena,
                            list,
                            ring,
                            lw.o_s,
                            o_p.scale_bytes(),
                        )?;
                        lw.o_gs = o_p.global_scale();
                        drop(o_p);
                    }
                }
                layers.push(lw);
            }
            Ok(())
        })?;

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

        let mut ws_arena = DeviceArena::new();
        let mut r =
            |bytes: usize| -> Result<ArenaAlloc, EngineError> { Ok(ws_arena.reserve(bytes)?) };
        let (a_res, a_nrm, a_gqkv, a_gqkvc, a_gz, a_ga, a_gb, a_gout) = (
            r(prefill_chunk_m * hidden * 2)?,
            r(prefill_chunk_m * hidden * 2)?,
            r(prefill_chunk_m * gdn_qkv * 2)?,
            r(prefill_chunk_m * gdn_qkv * 2)?,
            r(prefill_chunk_m * gdn_v * 2)?,
            r(prefill_chunk_m * gdn_vh * 2)?,
            r(prefill_chunk_m * gdn_vh * 2)?,
            r(prefill_chunk_m * gdn_v * 2)?,
        );
        let (a_qkv, a_agate, a_qrot, a_aout, a_mlp) = (
            r(prefill_chunk_m * qkv_dim * 2)?,
            r(prefill_chunk_m * q_dim * 2)?,
            r(prefill_chunk_m * q_dim * 2)?,
            r(prefill_chunk_m * q_dim * 2)?,
            r(prefill_chunk_m * inter * 2)?,
        );
        let a_qkv_planar = if need_qkv_planar {
            r(prefill_chunk_m * qkv_dim * 2)?
        } else {
            ZERO_ALLOC
        };
        ws_arena.materialize(&ctx)?;

        let rot_dim = if cfg.partial_rotary_dim > 0 {
            cfg.partial_rotary_dim as usize
        } else {
            64
        };
        let (cos_b, sin_b) = build_rope_tables(max_ctx, rot_dim, cfg.rope_theta);
        let d_rope_cos = crate::qwen3_dense::upload_buf(&ctx, list, &cos_b)?;
        let d_rope_sin = crate::qwen3_dense::upload_buf(&ctx, list, &sin_b)?;
        let nvfp4_seq = need_nvfp4_seq
            .then(|| DenseNvfp4SeqBuf::allocate(&ctx, list, prefill_chunk_m.max(MAX_VERIFY_M)))
            .transpose()?;
        let ws = Q38Workspace {
            d_rope_cos,
            d_rope_sin,
            d_residual: DevSlice::from_alloc(&ws_arena, a_res)?,
            d_norm: DevSlice::from_alloc(&ws_arena, a_nrm)?,
            d_gdn_qkv: DevSlice::from_alloc(&ws_arena, a_gqkv)?,
            d_gdn_qkv_conv: DevSlice::from_alloc(&ws_arena, a_gqkvc)?,
            d_gdn_z: DevSlice::from_alloc(&ws_arena, a_gz)?,
            d_gdn_a: DevSlice::from_alloc(&ws_arena, a_ga)?,
            d_gdn_b: DevSlice::from_alloc(&ws_arena, a_gb)?,
            d_gdn_out: DevSlice::from_alloc(&ws_arena, a_gout)?,
            d_qkv: DevSlice::from_alloc(&ws_arena, a_qkv)?,
            d_qkv_planar: if a_qkv_planar == ZERO_ALLOC {
                DevSlice::null()
            } else {
                DevSlice::from_alloc(&ws_arena, a_qkv_planar)?
            },
            d_attn_gate: DevSlice::from_alloc(&ws_arena, a_agate)?,
            d_q_rot: DevSlice::from_alloc(&ws_arena, a_qrot)?,
            d_attn_out: DevSlice::from_alloc(&ws_arena, a_aout)?,
            d_mlp_mid: DevSlice::from_alloc(&ws_arena, a_mlp)?,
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

        let l2_cache = Qwen38L2Cache::new(opts.l2_cache_mb)?;
        let l2_stage = if l2_cache.enabled() {
            let stage_bytes = kv
                .bytes_per_page()
                .max(conv_slot_bytes.min(QWEN38_L2_STAGE_CAP_BYTES))
                .max(rec_slot_bytes.min(QWEN38_L2_STAGE_CAP_BYTES))
                .max(64 * 1024);
            Some(PinnedHostBuffer::alloc_aligned(&ctx, stage_bytes)?)
        } else {
            None
        };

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
            l2_cache,
            l2_stage,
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

    pub(crate) fn enter_idle(&mut self) -> Result<(), EngineError> {
        self.runtime.enter_idle().map_err(EngineError::from)
    }

    pub(crate) fn load_dflash2(
        &mut self,
        draft_dir: &Path,
        target_hf_dir: &Path,
    ) -> Result<DFlash2Runner, EngineError> {
        let ctx = self.runtime.context().clone();
        let lm_dtype = self.lm_head.dtype();
        let list = self.runtime.compute()?;
        let dflash2 = DFlash2Runner::load_with_ctx_and_target(
            &ctx,
            list,
            draft_dir,
            Some((target_hf_dir, lm_dtype)),
            self.max_ctx,
        )?;
        if dflash2.config().hidden_size != self.cfg.hidden_size {
            return Err(EngineError::Runtime(
                "DFlash2 hidden_size mismatch with Qwen3.8-27B Target".into(),
            ));
        }
        Ok(dflash2)
    }
}
