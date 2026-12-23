//! Direct [`CheckpointSource`] (HuggingFace Safetensors & GGUF) 2-pass weight loading, GDN state
//! allocation, Partial-RoPE table generation, L2 NVMe prefix cache setup, and lazy speculative
//! rollback buffers for `Qwen3.5` / `Qwen3.8` dense hybrid models.

use std::path::{Path, PathBuf};
use std::time::Instant;

use xedeek_core::quant::kv_q4::KvQuantMode;
use xedeek_core::{ModelConfig, TensorDType};
use xedeek_hf::{concat_packed_linears, inspect_model_path, CheckpointSource};
use xedeek_l0::{
    AttnGateType, DeviceArena, DeviceBuffer, ImmediateList, KernelCatalog, KernelUnit, L0Context,
    L0Runtime, PinnedHostBuffer,
};

use crate::arena_upload::{alloc_arena_slices, check_packed_shape, run_two_pass};
use crate::causal_target::{
    qkv_scales_equal, upload_buf, AuxCaptureBuf, DenseNvfp4SeqBuf, DevSlice, MAX_VERIFY_M,
};
use crate::kv::paged::PagedKvDevice;
use crate::linear_dispatch::{upload_packed_linear_arena, LinearWeight, WeightQuant};
use crate::lm_head::LmHeadDevice;
use crate::models::loader::{
    embed_and_lm_keys, load_embed_and_lm_head, upload_rope_tables_buf, DenseMlpWeights, QkvWeight,
};
use crate::models::nvme_cache::{
    NvmeStateCache, DEFAULT_NVME_CACHE_DISK_GB, DEFAULT_NVME_CACHE_TTL_HOURS, NVME_STAGE_CAP_BYTES,
};
use crate::EngineError;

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
    pub(crate) d_mlp_up: DevSlice,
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
        let fallback = if opts.weight_precision == xedeek_core::model_registry::WeightPrecision::W4
        {
            TensorDType::W4A16G128
        } else {
            TensorDType::F16
        };
        if !source.is_gguf() {
            manifest.lm_head_dtype = fallback;
        }
        let mut cfg = manifest.config;
        if source.is_gguf() {
            cfg.active_lm_head_vocab = cfg.vocab_size;
        } else {
            cfg.normalize_active_vocab();
        }
        cfg.validate()?;
        if cfg.family != xedeek_core::ModelFamily::Qwen38Dense
            || cfg.head_dim != 256
            || cfg.partial_rotary_dim != 64
            || cfg.gdn_head_dim != 128
            || cfg.gdn_conv_k != 4
        {
            return Err(EngineError::Runtime(format!(
                "Qwen38DenseRunner requires dense Qwen3.5/Qwen3.8 checkpoint (head_dim=256, partial_rotary_dim=64, gdn_head_dim=128, gdn_conv_k=4; got head_dim={}, partial_rotary_dim={}, gdn_head_dim={}, gdn_conv_k={})",
                cfg.head_dim, cfg.partial_rotary_dim, cfg.gdn_head_dim, cfg.gdn_conv_k
            )));
        }
        let full_gate_type = cfg.attn_gate_type;
        let max_ctx = opts.max_ctx.clamp(1, cfg.max_position_embeddings as usize);
        let prefill_chunk_m = opts.prefill_chunk_m.clamp(1, 512);
        let layer_prefix = &manifest.layer_prefix;
        let fp8_block = manifest.fp8_block_size;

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

        let eff_lm_dt = if let Some(st_loader) = source.as_safetensors() {
            let (embed_k, lm_k) = embed_and_lm_keys(st_loader, &cfg)?;
            let lm_prefix = lm_k.unwrap_or(embed_k).trim_end_matches(".weight");
            source.probe_linear_dtype(lm_prefix, manifest.lm_head_dtype)?
        } else {
            manifest.lm_head_dtype
        };
        let mut need_w4_g32 = eff_lm_dt == TensorDType::W4A16G32Asym;
        let mut need_q8_mlp = false;
        for l in 0..n_layers {
            let lp = format!("{layer_prefix}{l}");
            let gu_dt = source.probe_gate_up_dtype(
                &format!("{lp}.mlp.gate_proj"),
                &format!("{lp}.mlp.up_proj"),
                fallback,
            )?;
            let dn_dt = source.probe_linear_dtype(&format!("{lp}.mlp.down_proj"), fallback)?;
            need_q8_mlp |= gu_dt == TensorDType::Q8_0;
            need_w4_g32 |= gu_dt == TensorDType::W4A16G32Asym || dn_dt == TensorDType::W4A16G32Asym;
            if cfg.is_gdn_layer(l as u32) {
                let qkv_dt = source
                    .probe_linear_dtype(&format!("{lp}.linear_attn.in_proj_qkv"), fallback)?;
                let z_dt =
                    source.probe_linear_dtype(&format!("{lp}.linear_attn.in_proj_z"), fallback)?;
                let out_dt =
                    source.probe_linear_dtype(&format!("{lp}.linear_attn.out_proj"), fallback)?;
                need_w4_g32 |= [qkv_dt, z_dt, out_dt].contains(&TensorDType::W4A16G32Asym);
            } else {
                let (qp, kp, vp) = (
                    format!("{lp}.self_attn.q_proj"),
                    format!("{lp}.self_attn.k_proj"),
                    format!("{lp}.self_attn.v_proj"),
                );
                let qkv_dt = source.probe_qkv_dtype(&qp, &kp, &vp, fallback)?;
                let gate_dt = source.probe_linear_dtype(&qp, fallback)?;
                let o_dt =
                    source.probe_linear_dtype(&format!("{lp}.self_attn.o_proj"), fallback)?;
                need_w4_g32 |= [qkv_dt, gate_dt, o_dt].contains(&TensorDType::W4A16G32Asym);
            }
        }

        let mut units = vec![
            KernelUnit::HcQsaPle,
            KernelUnit::GatedDeltanet,
            KernelUnit::GqaRope,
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

        let final_norm_key = source
            .find_first(&["model.language_model.norm.weight", "model.norm.weight"])
            .ok_or_else(|| {
                EngineError::Runtime("missing norm.weight in Qwen3.5/Qwen3.8 checkpoint".into())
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
                    let is_gdn = cfg.is_gdn_layer(l as u32);
                    let mut lw = Q38LayerWeights {
                        is_gdn,
                        attn_norm: p.norm(&format!("{lp}.input_layernorm.weight"), true, hidden)?,
                        mlp_norm: p.norm(
                            &format!("{lp}.post_attention_layernorm.weight"),
                            true,
                            hidden,
                        )?,
                        mlp: DenseMlpWeights::load_pass(p, &lp, inter, hidden, fallback)?,
                        ..Default::default()
                    };
                    if is_gdn {
                        lw.gdn_layer_idx = gdn_seq;
                        gdn_seq += 1;
                        let qkv_k = format!("{lp}.linear_attn.in_proj_qkv");
                        let z_k = format!("{lp}.linear_attn.in_proj_z");
                        let qkv_q = WeightQuant::from_tensor_dtype(
                            source.probe_linear_dtype(&qkv_k, fallback)?,
                        )?;
                        let z_q = WeightQuant::from_tensor_dtype(
                            source.probe_linear_dtype(&z_k, fallback)?,
                        )?;
                        let (qkv_wb, qkv_sb) = (
                            qkv_q.qweight_bytes(gdn_qkv, hidden),
                            qkv_q.scale_bytes(gdn_qkv, hidden),
                        );
                        let (z_wb, z_sb) = (
                            z_q.qweight_bytes(gdn_v, hidden),
                            z_q.scale_bytes(gdn_v, hidden),
                        );
                        let z_fused =
                            qkv_q == WeightQuant::W4A16G128 && z_q == WeightQuant::W4A16G128;
                        if z_fused {
                            let (aw, as_) =
                                (p.step_alloc(qkv_wb + z_wb)?, p.step_alloc(qkv_sb + z_sb)?);
                            if p.is_upload() {
                                let gq = source.load_linear(&qkv_k, fallback, fp8_block)?;
                                let gz = source.load_linear(&z_k, fallback, fp8_block)?;
                                check_packed_shape(&qkv_k, &gq, gdn_qkv, hidden)?;
                                check_packed_shape(&z_k, &gz, gdn_v, hidden)?;
                                p.upload_with(|arena, list, ring| {
                                    let w = DevSlice::from_alloc(arena, aw)?;
                                    let s = DevSlice::from_alloc(arena, as_)?;
                                    lw.gdn_qkv =
                                        upload_packed_linear_arena(arena, list, ring, &gq, w, s)?;
                                    lw.gdn_z = upload_packed_linear_arena(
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
                            lw.gdn_qkv =
                                p.linear_fixed(&qkv_k, qkv_q, fallback, gdn_qkv, hidden)?;
                            lw.gdn_z = p.linear_fixed(&z_k, z_q, fallback, gdn_v, hidden)?;
                        }
                        lw.gdn_a_w = p.f16(
                            &format!("{lp}.linear_attn.in_proj_a.weight"),
                            gdn_vh * hidden,
                        )?;
                        lw.gdn_b_w = p.f16(
                            &format!("{lp}.linear_attn.in_proj_b.weight"),
                            gdn_vh * hidden,
                        )?;
                        lw.gdn_conv_w = p.custom_f32s(gdn_conv_k * gdn_qkv, || {
                            Ok(source.load_conv1d_tap_major_f32(
                                &format!("{lp}.linear_attn.conv1d.weight"),
                                gdn_qkv,
                                gdn_conv_k,
                            )?)
                        })?;
                        lw.gdn_a_log = p.custom_f32s(gdn_vh, || {
                            Ok(source
                                .load_gdn_a_log_f32(&format!("{lp}.linear_attn.A_log"), gdn_vh)?)
                        })?;
                        lw.gdn_dt_bias = p.f32(&format!("{lp}.linear_attn.dt_bias"), gdn_vh)?;
                        // Standard ones-initialized RMSNormGated: NO +1.0 shift.
                        lw.gdn_norm_w =
                            p.norm(&format!("{lp}.linear_attn.norm.weight"), false, gdn_hd)?;
                        lw.gdn_out = p.linear_probed(
                            &format!("{lp}.linear_attn.out_proj"),
                            fallback,
                            hidden,
                            gdn_v,
                        )?;
                    } else {
                        lw.kv_layer_idx = kv_seq;
                        kv_seq += 1;
                        let (qp, kp, vp) = (
                            format!("{lp}.self_attn.q_proj"),
                            format!("{lp}.self_attn.k_proj"),
                            format!("{lp}.self_attn.v_proj"),
                        );
                        let qkv_dt = source.probe_qkv_dtype(&qp, &kp, &vp, fallback)?;
                        let gate_dt = source.probe_linear_dtype(&qp, fallback)?;
                        let (aw, as_, agw, alloc_gs) = if p.is_upload() {
                            (
                                p.step_alloc(0)?,
                                p.step_alloc(0)?,
                                p.step_alloc(0)?,
                                p.step_alloc(0)?,
                            )
                        } else {
                            let qkv_q = WeightQuant::from_tensor_dtype(qkv_dt)?;
                            let gate_q = WeightQuant::from_tensor_dtype(gate_dt)?;
                            (
                                p.step_alloc(qkv_q.qweight_bytes(qkv_dim, hidden))?,
                                p.step_alloc(qkv_q.scale_bytes(qkv_dim, hidden))?,
                                p.step_alloc(gate_q.qweight_bytes(q_dim, hidden))?,
                                p.step_alloc(gate_q.scale_bytes(q_dim, hidden))?,
                            )
                        };
                        if p.is_upload() {
                            let (q_p, gate_p) = source.load_deinterleaved_q_gate(
                                &qp, n_heads, head_dim, hidden, qkv_dt, gate_dt,
                            )?;
                            let k_p =
                                source.load_linear_with_target_dtype(&kp, qkv_dt, fp8_block)?;
                            let v_p =
                                source.load_linear_with_target_dtype(&vp, qkv_dt, fp8_block)?;
                            let qkv_p = concat_packed_linears(&[q_p, k_p, v_p])?;
                            check_packed_shape(
                                &format!("{lp}.self_attn.qkv"),
                                &qkv_p,
                                qkv_dim,
                                hidden,
                            )?;
                            check_packed_shape(
                                &format!("{lp}.self_attn.attn_gate"),
                                &gate_p,
                                q_dim,
                                hidden,
                            )?;
                            let qkv_w = p.upload_alloc(aw, qkv_p.qweight_bytes())?;
                            let qkv_s = p.upload_alloc(as_, qkv_p.scale_bytes())?;
                            let qkv_gs = qkv_p.qkv_global_scales();
                            let qkv_quant = WeightQuant::from_tensor_dtype(qkv_p.dtype())?;
                            p.need_qkv_planar |=
                                qkv_quant == WeightQuant::Nvfp4G16 && !qkv_scales_equal(qkv_gs);
                            p.need_f16_dense |=
                                qkv_quant == WeightQuant::F16 || gate_p.dtype() == TensorDType::F16;
                            lw.qkv = QkvWeight {
                                quant: qkv_quant,
                                w: qkv_w,
                                s: qkv_s,
                                bias: DevSlice::null(),
                                gs: qkv_gs,
                            };
                            p.upload_with(|arena, list, ring| {
                                let w = DevSlice::from_alloc(arena, agw)?;
                                let s = crate::arena_upload::opt_slice(arena, alloc_gs)?;
                                lw.attn_gate =
                                    upload_packed_linear_arena(arena, list, ring, &gate_p, w, s)?;
                                Ok(())
                            })?;
                        }
                        lw.q_norm =
                            p.norm(&format!("{lp}.self_attn.q_norm.weight"), true, head_dim)?;
                        lw.k_norm =
                            p.norm(&format!("{lp}.self_attn.k_norm.weight"), true, head_dim)?;
                        lw.o_proj = p.linear_probed(
                            &format!("{lp}.self_attn.o_proj"),
                            fallback,
                            hidden,
                            q_dim,
                        )?;
                    }
                    layers.push(lw);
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
            [d_residual, d_norm, d_gdn_qkv, d_gdn_qkv_conv, d_gdn_z, d_gdn_a, d_gdn_b, d_gdn_out, d_qkv, d_attn_gate, d_q_rot, d_attn_out, d_mlp_mid, d_mlp_up, d_qkv_planar],
        ) = alloc_arena_slices(
            &ctx,
            DeviceArena::new(),
            [
                prefill_chunk_m * hidden * 2,
                prefill_chunk_m * hidden * 2,
                prefill_chunk_m * gdn_qkv * 2,
                prefill_chunk_m * gdn_qkv * 2,
                prefill_chunk_m * gdn_v * 2,
                prefill_chunk_m * gdn_vh * 2,
                prefill_chunk_m * gdn_vh * 2,
                prefill_chunk_m * gdn_v * 2,
                prefill_chunk_m * qkv_dim * 2,
                prefill_chunk_m * q_dim * 2,
                prefill_chunk_m * q_dim * 2,
                prefill_chunk_m * q_dim * 2,
                prefill_chunk_m * inter * 2,
                if tp.need_mlp_up {
                    prefill_chunk_m * inter * 2
                } else {
                    0
                },
                if tp.need_qkv_planar {
                    prefill_chunk_m * qkv_dim * 2
                } else {
                    0
                },
            ],
        )?;

        let (d_rope_cos, d_rope_sin) = upload_rope_tables_buf(
            &ctx,
            list,
            max_ctx,
            cfg.partial_rotary_dim as usize,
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
            d_mlp_up,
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
