//! Direct HuggingFace Safetensors 2-pass weight loading, GDN state allocation, Partial-RoPE table
//! generation, L2 snapshot definition, and lazy speculative rollback buffers for `Qwen3.8-27B`.

use std::path::{Path, PathBuf};
use std::time::Instant;

use xedeek_core::quant::kv_q4::KvQuantMode;
use xedeek_core::{ModelConfig, TensorDType};
use xedeek_hf::{
    concat_packed_linears, inspect_hf_dir, load_conv1d_tap_major_f32, load_deinterleaved_q_gate,
    load_linear, probe_linear_dtype, SafetensorsLoader,
};
use xedeek_l0::{
    ArenaAlloc, AttnGateType, DeviceArena, DeviceBuffer, ImmediateList, KernelCatalog, KernelUnit,
    L0Context, L0Runtime, PinnedHostBuffer,
};

use crate::causal_target::{
    qkv_scales_equal, upload_buf, with_upload_ring, AuxCaptureBuf, DenseNvfp4SeqBuf, DevSlice,
    MAX_VERIFY_M, ZERO_ALLOC,
};
use crate::kv::paged::PagedKvDevice;
use crate::lm_head::{LinearWeight, LmHeadDevice, WeightQuant};
use crate::models::l2_cache::{L2Snapshot, RadixSnapshotCache, L2_STAGE_CAP_BYTES};
use crate::models::loader::{
    load_embed_and_lm_head, opt_slice, reserve_if, upload_rope_tables_buf, ArenaUploader,
    DenseMlpAlloc, DenseMlpWeights, LinearAlloc, QkvWeight,
};
use crate::EngineError;

/// Maximum concurrent continuous-batching slots supported by [`Qwen38DenseTarget`] (`4`).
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
    (
        layers * 4 * gdn_qkv_dim * 2,
        layers * gdn_num_v_heads * gdn_head_dim * gdn_head_dim * 4,
    )
}

/// Host-RAM snapshot of `Qwen3.8-27B` Full-Attn KV pages and GDN conv/recurrent state.
#[derive(Debug, Clone)]
pub(crate) struct Qwen38L2Snapshot {
    pub(crate) tokens: Vec<i32>,
    pub(crate) kv_pages: Vec<u8>,
    pub(crate) gdn_conv: Vec<u8>,
    pub(crate) gdn_rec: Vec<u8>,
    pub(crate) exact_next_token: Option<i32>,
    pub(crate) lru_tick: u64,
}

impl L2Snapshot for Qwen38L2Snapshot {
    fn tokens(&self) -> &[i32] {
        &self.tokens
    }
    fn byte_size(&self) -> usize {
        self.kv_pages.len() + self.gdn_conv.len() + self.gdn_rec.len() + self.tokens.len() * 4
    }
    fn exact_next_token(&self) -> Option<i32> {
        self.exact_next_token
    }
    fn set_exact_next_token(&mut self, tok: Option<i32>) {
        self.exact_next_token = tok;
    }
    fn lru_tick(&self) -> u64 {
        self.lru_tick
    }
    fn set_lru_tick(&mut self, tick: u64) {
        self.lru_tick = tick;
    }
}

#[derive(Clone, Copy, Default)]
pub(crate) struct Q38LayerWeights {
    pub(crate) is_gdn: bool,
    pub(crate) kv_layer_idx: usize,
    pub(crate) gdn_layer_idx: usize,
    pub(crate) attn_norm: DevSlice,
    pub(crate) mlp_norm: DevSlice,
    pub(crate) mlp: DenseMlpWeights,
    // GDN weights
    pub(crate) gdn_qkv: LinearWeight,
    pub(crate) gdn_z: LinearWeight,
    pub(crate) gdn_a_w: DevSlice,
    pub(crate) gdn_b_w: DevSlice,
    pub(crate) gdn_conv_w: DevSlice,
    pub(crate) gdn_a_log: DevSlice,
    pub(crate) gdn_dt_bias: DevSlice,
    pub(crate) gdn_norm_w: DevSlice,
    pub(crate) gdn_out: LinearWeight,
    // Full-Attention weights (head_dim=256, 25% Partial-RoPE, output gate)
    pub(crate) qkv: QkvWeight,
    pub(crate) attn_gate: LinearWeight,
    pub(crate) q_norm: DevSlice,
    pub(crate) k_norm: DevSlice,
    pub(crate) o_proj: LinearWeight,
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
        let mut ptr_bytes = Vec::with_capacity(num_gdn * 24);
        for lw in layers.iter().filter(|l| l.is_gdn) {
            ptr_bytes.extend_from_slice(&lw.gdn_conv_w.addr.to_le_bytes());
            ptr_bytes.extend_from_slice(&lw.gdn_a_log.addr.to_le_bytes());
            ptr_bytes.extend_from_slice(&lw.gdn_dt_bias.addr.to_le_bytes());
        }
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
    pub(crate) l2_cache: RadixSnapshotCache<Qwen38L2Snapshot>,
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
        qkv: LinearAlloc,
        qkv_w_bytes: usize,
        qkv_s_bytes: usize,
        z_fused: bool,
        z: LinearAlloc,
        a_w: ArenaAlloc,
        b_w: ArenaAlloc,
        conv_w: ArenaAlloc,
        a_log: ArenaAlloc,
        dt_bias: ArenaAlloc,
        norm_w: ArenaAlloc,
        out: LinearAlloc,
    },
    FullAttn {
        qkv: LinearAlloc,
        gate: LinearAlloc,
        q_norm: ArenaAlloc,
        k_norm: ArenaAlloc,
        o: LinearAlloc,
    },
}

struct Q38LayerAllocs {
    attn_norm: ArenaAlloc,
    mlp_norm: ArenaAlloc,
    mlp: DenseMlpAlloc,
    branch: LayerBranchAllocs,
}

impl Qwen38DenseTarget {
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
            load_embed_and_lm_head(&loader, &ctx, list, &manifest, &cfg, MAX_VERIFY_M)?;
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
            let attn_norm = weight_arena.reserve(hidden * 4)?;
            let mlp_norm = weight_arena.reserve(hidden * 4)?;
            let mlp =
                DenseMlpWeights::reserve_probed(&mut weight_arena, &loader, &lp, inter, hidden)?;
            let branch = if is_gdn {
                num_gdn_layers += 1;
                let qkv_q = WeightQuant::from_tensor_dtype(probe_linear_dtype(
                    &loader,
                    &format!("{lp}.linear_attn.in_proj_qkv"),
                    TensorDType::W4A16G128,
                ))?;
                let z_q = WeightQuant::from_tensor_dtype(probe_linear_dtype(
                    &loader,
                    &format!("{lp}.linear_attn.in_proj_z"),
                    TensorDType::W4A16G128,
                ))?;
                let (qkv_wb, qkv_sb) = (
                    qkv_q.qweight_bytes(gdn_qkv, hidden),
                    qkv_q.scale_bytes(gdn_qkv, hidden),
                );
                let (z_wb, z_sb) = (
                    z_q.qweight_bytes(gdn_v, hidden),
                    z_q.scale_bytes(gdn_v, hidden),
                );
                let z_fused = qkv_q == WeightQuant::W4A16G128 && z_q == WeightQuant::W4A16G128;
                let (qkv, z) = if z_fused {
                    (
                        LinearAlloc {
                            w: weight_arena.reserve(qkv_wb + z_wb)?,
                            s: weight_arena.reserve(qkv_sb + z_sb)?,
                        },
                        LinearAlloc {
                            w: ZERO_ALLOC,
                            s: ZERO_ALLOC,
                        },
                    )
                } else {
                    (
                        LinearAlloc::reserve(&mut weight_arena, qkv_q, gdn_qkv, hidden)?,
                        LinearAlloc::reserve(&mut weight_arena, z_q, gdn_v, hidden)?,
                    )
                };
                LayerBranchAllocs::Gdn {
                    qkv,
                    qkv_w_bytes: qkv_wb,
                    qkv_s_bytes: qkv_sb,
                    z_fused,
                    z,
                    a_w: weight_arena.reserve(gdn_vh * hidden * 2)?,
                    b_w: weight_arena.reserve(gdn_vh * hidden * 2)?,
                    conv_w: weight_arena.reserve(gdn_conv_k * gdn_qkv * 4)?,
                    a_log: weight_arena.reserve(gdn_vh * 4)?,
                    dt_bias: weight_arena.reserve(gdn_vh * 4)?,
                    norm_w: weight_arena.reserve(gdn_hd * 4)?,
                    out: LinearAlloc::reserve_probed(
                        &mut weight_arena,
                        &loader,
                        &format!("{lp}.linear_attn.out_proj"),
                        TensorDType::W4A16G128,
                        hidden,
                        gdn_v,
                    )?,
                }
            } else {
                LayerBranchAllocs::FullAttn {
                    qkv: QkvWeight::reserve_probed(
                        &mut weight_arena,
                        &loader,
                        &lp,
                        qkv_dim,
                        hidden,
                    )?,
                    gate: LinearAlloc::reserve_probed(
                        &mut weight_arena,
                        &loader,
                        &format!("{lp}.self_attn.q_proj"),
                        TensorDType::W4A16G128,
                        q_dim,
                        hidden,
                    )?,
                    q_norm: weight_arena.reserve(head_dim * 4)?,
                    k_norm: weight_arena.reserve(head_dim * 4)?,
                    o: LinearAlloc::reserve_probed(
                        &mut weight_arena,
                        &loader,
                        &format!("{lp}.self_attn.o_proj"),
                        TensorDType::W4A16G128,
                        hidden,
                        q_dim,
                    )?,
                }
            };
            layer_allocs.push(Q38LayerAllocs {
                attn_norm,
                mlp_norm,
                mlp,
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
        let mut layers = Vec::with_capacity(n_layers);
        let (mut gdn_seq, mut kv_seq) = (0usize, 0usize);
        let (mut need_qkv_planar, mut need_nvfp4_seq) = (false, false);

        let final_norm = with_upload_ring(&ctx, list, |ring, list| {
            let mut up = ArenaUploader::new(&mut weight_arena, list, ring, &loader, fp8_block);
            let final_norm = up.norm(final_norm_key, true, final_norm_a)?;
            for (l, a) in layer_allocs.iter().enumerate() {
                let lp = format!("{layer_prefix}{l}");
                let is_gdn = matches!(a.branch, LayerBranchAllocs::Gdn { .. });
                let mut lw = Q38LayerWeights {
                    is_gdn,
                    attn_norm: up.norm(
                        &format!("{lp}.input_layernorm.weight"),
                        true,
                        a.attn_norm,
                    )?,
                    mlp_norm: up.norm(
                        &format!("{lp}.post_attention_layernorm.weight"),
                        true,
                        a.mlp_norm,
                    )?,
                    mlp: DenseMlpWeights::upload_from_hf(&mut up, &lp, a.mlp)?,
                    ..Default::default()
                };
                need_nvfp4_seq |= lw.mlp.gate_up_is_nvfp4();
                if is_gdn {
                    lw.gdn_layer_idx = gdn_seq;
                    gdn_seq += 1;
                } else {
                    lw.kv_layer_idx = kv_seq;
                    kv_seq += 1;
                }

                match &a.branch {
                    LayerBranchAllocs::Gdn {
                        qkv,
                        qkv_w_bytes,
                        qkv_s_bytes,
                        z_fused,
                        z,
                        a_w,
                        b_w,
                        conv_w,
                        a_log,
                        dt_bias,
                        norm_w,
                        out,
                    } => {
                        lw.gdn_qkv = up.linear(
                            *qkv,
                            &format!("{lp}.linear_attn.in_proj_qkv"),
                            TensorDType::W4A16G128,
                        )?;
                        let gz = load_linear(
                            &loader,
                            &format!("{lp}.linear_attn.in_proj_z"),
                            TensorDType::W4A16G128,
                            fp8_block,
                        )?;
                        lw.gdn_z = if *z_fused {
                            let zw = lw.gdn_qkv.w.offset_bytes(*qkv_w_bytes);
                            let zs = lw.gdn_qkv.s.offset_bytes(*qkv_s_bytes);
                            let res = crate::lm_head::upload_packed_linear_arena(
                                &mut weight_arena,
                                list,
                                ring,
                                &gz,
                                zw,
                                zs,
                            )?;
                            up = ArenaUploader::new(
                                &mut weight_arena,
                                list,
                                ring,
                                &loader,
                                fp8_block,
                            );
                            res
                        } else {
                            up.packed(*z, &gz)?
                        };
                        drop(gz);
                        lw.gdn_a_w = up.f16(&format!("{lp}.linear_attn.in_proj_a.weight"), *a_w)?;
                        lw.gdn_b_w = up.f16(&format!("{lp}.linear_attn.in_proj_b.weight"), *b_w)?;
                        let (_, _, conv_tm) = load_conv1d_tap_major_f32(
                            &loader,
                            &format!("{lp}.linear_attn.conv1d.weight"),
                        )?;
                        lw.gdn_conv_w = up.bytes(*conv_w, bytemuck::cast_slice(&conv_tm))?;
                        lw.gdn_a_log = up.f32(&format!("{lp}.linear_attn.A_log"), *a_log)?;
                        lw.gdn_dt_bias = up.f32(&format!("{lp}.linear_attn.dt_bias"), *dt_bias)?;
                        // Standard ones-initialized RMSNormGated: NO +1.0 shift.
                        lw.gdn_norm_w =
                            up.norm(&format!("{lp}.linear_attn.norm.weight"), false, *norm_w)?;
                        lw.gdn_out = up.linear(
                            *out,
                            &format!("{lp}.linear_attn.out_proj"),
                            TensorDType::W4A16G128,
                        )?;
                    }
                    LayerBranchAllocs::FullAttn {
                        qkv,
                        gate,
                        q_norm,
                        k_norm,
                        o,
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
                        let qkv_w = up.bytes(qkv.w, qkv_p.qweight_bytes())?;
                        let qkv_s = up.bytes(qkv.s, qkv_p.scale_bytes())?;
                        let qkv_gs = qkv_p.qkv_global_scales();
                        let qkv_quant = WeightQuant::from_tensor_dtype(qkv_p.dtype())?;
                        need_qkv_planar |=
                            qkv_quant == WeightQuant::Nvfp4G16 && !qkv_scales_equal(qkv_gs);
                        lw.qkv = QkvWeight {
                            quant: qkv_quant,
                            w: qkv_w,
                            s: qkv_s,
                            gs: qkv_gs,
                        };
                        drop(qkv_p);
                        lw.attn_gate = up.packed(*gate, &gate_p)?;
                        drop(gate_p);
                        lw.q_norm =
                            up.norm(&format!("{lp}.self_attn.q_norm.weight"), true, *q_norm)?;
                        lw.k_norm =
                            up.norm(&format!("{lp}.self_attn.k_norm.weight"), true, *k_norm)?;
                        lw.o_proj = up.linear(
                            *o,
                            &format!("{lp}.self_attn.o_proj"),
                            TensorDType::W4A16G128,
                        )?;
                    }
                }
                layers.push(lw);
            }
            Ok(final_norm)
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
        let (a_res, a_nrm, a_gqkv, a_gqkvc, a_gz, a_ga, a_gb, a_gout) = (
            ws_arena.reserve(prefill_chunk_m * hidden * 2)?,
            ws_arena.reserve(prefill_chunk_m * hidden * 2)?,
            ws_arena.reserve(prefill_chunk_m * gdn_qkv * 2)?,
            ws_arena.reserve(prefill_chunk_m * gdn_qkv * 2)?,
            ws_arena.reserve(prefill_chunk_m * gdn_v * 2)?,
            ws_arena.reserve(prefill_chunk_m * gdn_vh * 2)?,
            ws_arena.reserve(prefill_chunk_m * gdn_vh * 2)?,
            ws_arena.reserve(prefill_chunk_m * gdn_v * 2)?,
        );
        let (a_qkv, a_agate, a_qrot, a_aout, a_mlp) = (
            ws_arena.reserve(prefill_chunk_m * qkv_dim * 2)?,
            ws_arena.reserve(prefill_chunk_m * q_dim * 2)?,
            ws_arena.reserve(prefill_chunk_m * q_dim * 2)?,
            ws_arena.reserve(prefill_chunk_m * q_dim * 2)?,
            ws_arena.reserve(prefill_chunk_m * inter * 2)?,
        );
        let a_qkv_planar = reserve_if(
            &mut ws_arena,
            need_qkv_planar,
            prefill_chunk_m * qkv_dim * 2,
        )?;
        ws_arena.materialize(&ctx)?;

        let rot_dim = if cfg.partial_rotary_dim > 0 {
            cfg.partial_rotary_dim as usize
        } else {
            64
        };
        let (d_rope_cos, d_rope_sin) =
            upload_rope_tables_buf(&ctx, list, max_ctx, rot_dim, cfg.rope_theta)?;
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
            d_qkv_planar: opt_slice(&ws_arena, a_qkv_planar)?,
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

        let l2_cache = RadixSnapshotCache::new(opts.l2_cache_mb)?;
        let l2_stage = if l2_cache.enabled() {
            let stage_bytes = kv
                .bytes_per_page()
                .max(conv_slot_bytes.min(L2_STAGE_CAP_BYTES))
                .max(rec_slot_bytes.min(L2_STAGE_CAP_BYTES))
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
