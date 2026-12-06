//! Direct HuggingFace Safetensors 2-pass weight loading, RoPE/KV allocation, and shared staging
//! helpers for dense Qwen3 (`0.6B` / `8B` / `14B`, `head_dim == 128`).

use std::path::{Path, PathBuf};
use std::time::Instant;

use xedeek_core::quant::kv_q4::KvQuantMode;
use xedeek_core::{ModelConfig, TensorDType};
use xedeek_hf::{
    inspect_hf_dir, load_fused_gate_up, load_fused_qkv, load_linear, load_norm_f32,
    load_tensor_f16_bytes, loader_has_nvfp4, loader_has_prequant, probe_gate_up_dtype,
    probe_linear_dtype, probe_qkv_dtype, SafetensorsLoader,
};
use xedeek_l0::{
    ArenaAlloc, DeviceArena, DeviceBuffer, ImmediateList, KernelCatalog, KernelUnit, L0Context,
    L0Runtime, PinnedHostBuffer,
};

use crate::causal_target::{
    qkv_scales_equal, upload_bytes_arena, upload_f32_arena, with_upload_ring, AuxCaptureBuf,
    DenseNvfp4SeqBuf, DevSlice, MAX_VERIFY_M, ZERO_ALLOC,
};
use crate::kv::paged::PagedKvDevice;
use crate::lm_head::{LmHeadDevice, WeightQuant};
use crate::EngineError;

const DENSE_HD: usize = 128;

/// Loader and runtime configuration for [`super::Qwen3DenseRunner`].
#[derive(Debug, Clone)]
pub struct Qwen3DenseOptions {
    /// Directory containing `xedeek_acm_g10.zebin_pack` or `.cpp.o` bundles.
    pub kernels_dir: PathBuf,
    /// Maximum sequence length in tokens (clamped to `config.max_position_embeddings`).
    pub max_ctx: usize,
    /// Maximum prompt tokens processed per prefill chunk (`1..=512`).
    pub prefill_chunk_m: usize,
    /// KV cache quantization format (`Q8_0` or `Q4_0`).
    pub kv_quant: KvQuantMode,
    /// Host RAM L2 radix prefix cache budget in MiB (`0` disables L2).
    pub l2_cache_mb: usize,
    /// Maximum concurrent active sequence slots (`1` = single-stream; `2..=8` = continuous batching).
    pub max_batch_size: usize,
}

impl Default for Qwen3DenseOptions {
    fn default() -> Self {
        Self {
            kernels_dir: xedeek_l0::resolve_kernels_path(),
            max_ctx: 4096,
            prefill_chunk_m: 512,
            kv_quant: KvQuantMode::Q8_0,
            l2_cache_mb: 512,
            max_batch_size: 1,
        }
    }
}

pub(crate) fn build_rope_tables(max_ctx: usize, rot_dim: usize, theta: f32) -> (Vec<u8>, Vec<u8>) {
    let half = rot_dim / 2;
    let theta_d = f64::from(theta);
    let dim_d = rot_dim as f64;
    let inv_freq: Vec<f64> = (0..half)
        .map(|i| 1.0 / theta_d.powf((2.0 * (i as f64)) / dim_d))
        .collect();
    let (mut cos_b, mut sin_b) = (
        Vec::with_capacity(max_ctx * half * 4),
        Vec::with_capacity(max_ctx * half * 4),
    );
    for pos in 0..max_ctx {
        let p = pos as f64;
        for &f in &inv_freq {
            let ang = p * f;
            cos_b.extend_from_slice(&(ang.cos() as f32).to_le_bytes());
            sin_b.extend_from_slice(&(ang.sin() as f32).to_le_bytes());
        }
    }
    (cos_b, sin_b)
}

pub(crate) fn upload_buf(
    ctx: &L0Context,
    list: &mut ImmediateList,
    bytes: &[u8],
) -> Result<DeviceBuffer, EngineError> {
    let mut dev = DeviceBuffer::alloc_aligned(ctx, bytes.len())?;
    let mut stage = PinnedHostBuffer::alloc_aligned(ctx, bytes.len())?;
    stage.write_bytes(bytes)?;
    list.copy_h2d(&mut dev, &stage, bytes.len(), None, &[])?;
    list.synchronize()?;
    Ok(dev)
}

pub(crate) fn stage_embed_rows(
    embed_mmap: &[u8],
    vocab_size: u32,
    hidden: usize,
    toks: &[i32],
    stage: &mut PinnedHostBuffer,
) -> Result<usize, EngineError> {
    let row_b = hidden * 2;
    let vmax = vocab_size.saturating_sub(1) as i32;
    let dst = stage.as_bytes_mut();
    for (ti, &tok) in toks.iter().enumerate() {
        let off = (tok.clamp(0, vmax) as usize) * row_b;
        let end = off + row_b;
        if end > embed_mmap.len() {
            return Err(EngineError::Runtime(
                "embed_tokens slice out of bounds".into(),
            ));
        }
        dst[ti * row_b..(ti + 1) * row_b].copy_from_slice(&embed_mmap[off..end]);
    }
    Ok(toks.len() * row_b)
}

#[derive(Clone, Copy)]
pub(crate) struct DenseLayerWeights {
    pub(crate) attn_norm: DevSlice,
    pub(crate) qkv_quant: WeightQuant,
    pub(crate) qkv_w: DevSlice,
    pub(crate) qkv_s: DevSlice,
    pub(crate) qkv_gs: [f32; 3],
    pub(crate) q_norm: DevSlice,
    pub(crate) k_norm: DevSlice,
    pub(crate) o_quant: WeightQuant,
    pub(crate) o_w: DevSlice,
    pub(crate) o_s: DevSlice,
    pub(crate) o_gs: f32,
    pub(crate) mlp_norm: DevSlice,
    pub(crate) gate_up_quant: WeightQuant,
    pub(crate) gate_up_w: DevSlice,
    pub(crate) gate_up_s: DevSlice,
    pub(crate) gate_up_gs: DevSlice,
    pub(crate) down_quant: WeightQuant,
    pub(crate) down_w: DevSlice,
    pub(crate) down_s: DevSlice,
    pub(crate) down_gs: f32,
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
    pub(crate) nvfp4_seq: Option<DenseNvfp4SeqBuf>,
    pub(crate) h_embed_stage: PinnedHostBuffer,
}

pub(crate) struct DenseLoaded {
    pub(crate) model_name: String,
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
        let t0 = Instant::now();
        let manifest = inspect_hf_dir(hf_dir)?;
        let loader = SafetensorsLoader::open(hf_dir)?;
        let mut cfg = manifest.config;
        cfg.validate()?;
        if cfg.family != xedeek_core::ModelFamily::Qwen3Dense || cfg.head_dim as usize != DENSE_HD {
            return Err(EngineError::Runtime(
                "Qwen3DenseRunner requires a dense Qwen3 HF directory with head_dim=128".into(),
            ));
        }
        cfg.normalize_active_vocab();

        let layer_prefix = &manifest.layer_prefix;
        let fp8_block = manifest.fp8_block_size;
        let has_qk_norm = loader.has(&format!("{layer_prefix}0.self_attn.q_norm.weight"))
            && loader.has(&format!("{layer_prefix}0.self_attn.k_norm.weight"));
        cfg.has_qk_norm = has_qk_norm;

        let max_ctx = opts
            .max_ctx
            .min(cfg.max_position_embeddings as usize)
            .max(1);
        let prefill_chunk_m = opts.prefill_chunk_m.clamp(1, 512);

        let ctx = L0Context::new()?;
        let mut runtime = L0Runtime::new(ctx.clone());
        let catalog = KernelCatalog::load_units_from_dir(
            &ctx,
            &opts.kernels_dir,
            &[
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
                "model.embed_tokens.weight",
                "model.language_model.embed_tokens.weight",
            ])
            .ok_or_else(|| {
                EngineError::Runtime("missing model.embed_tokens.weight in HF directory".into())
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

        let max_slots = opts.max_batch_size.clamp(1, MAX_VERIFY_M);
        let kv = PagedKvDevice::from_qwen3_config_with_slots(
            &cfg,
            &ctx,
            max_ctx,
            opts.kv_quant,
            opts.l2_cache_mb,
            max_slots,
        )?;

        let (n_layers, hidden, inter, q_dim, qkv_dim) = (
            cfg.num_hidden_layers as usize,
            cfg.hidden_size as usize,
            cfg.intermediate_size as usize,
            cfg.q_dim() as usize,
            cfg.qkv_dim() as usize,
        );

        // Pass 1: metadata-only dtype probing to reserve exact DeviceArena sizes upfront.
        let mut weight_arena = DeviceArena::new();
        let final_norm_a = weight_arena.reserve(hidden * 4)?;
        struct LayerAllocs {
            an: ArenaAlloc,
            qkv_quant: WeightQuant,
            qkv_w: ArenaAlloc,
            qkv_s: ArenaAlloc,
            qn: ArenaAlloc,
            kn: ArenaAlloc,
            o_quant: WeightQuant,
            o_w: ArenaAlloc,
            o_s: ArenaAlloc,
            mn: ArenaAlloc,
            gu_quant: WeightQuant,
            gu_w: ArenaAlloc,
            gu_s: ArenaAlloc,
            gu_gs: ArenaAlloc,
            dn_quant: WeightQuant,
            dn_w: ArenaAlloc,
            dn_s: ArenaAlloc,
        }
        let mut la = Vec::with_capacity(n_layers);
        for l in 0..n_layers {
            let lp = format!("{layer_prefix}{l}");
            let qkv_quant = WeightQuant::from_tensor_dtype(probe_qkv_dtype(
                &loader,
                &format!("{lp}.self_attn.q_proj"),
                &format!("{lp}.self_attn.k_proj"),
                &format!("{lp}.self_attn.v_proj"),
                TensorDType::W4A16G128,
            ))?;
            let o_quant = WeightQuant::from_tensor_dtype(probe_linear_dtype(
                &loader,
                &format!("{lp}.self_attn.o_proj"),
                TensorDType::W4A16G128,
            ))?;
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
            let gu_gs = if gu_quant == WeightQuant::Nvfp4G16 {
                weight_arena.reserve(8)?
            } else {
                ZERO_ALLOC
            };
            la.push(LayerAllocs {
                an: weight_arena.reserve(hidden * 4)?,
                qkv_quant,
                qkv_w: weight_arena.reserve(qkv_quant.qweight_bytes(qkv_dim, hidden))?,
                qkv_s: weight_arena.reserve(qkv_quant.scale_bytes(qkv_dim, hidden))?,
                qn: if has_qk_norm {
                    weight_arena.reserve(DENSE_HD * 4)?
                } else {
                    ZERO_ALLOC
                },
                kn: if has_qk_norm {
                    weight_arena.reserve(DENSE_HD * 4)?
                } else {
                    ZERO_ALLOC
                },
                o_quant,
                o_w: weight_arena.reserve(o_quant.qweight_bytes(hidden, q_dim))?,
                o_s: weight_arena.reserve(o_quant.scale_bytes(hidden, q_dim))?,
                mn: weight_arena.reserve(hidden * 4)?,
                gu_quant,
                gu_w: weight_arena.reserve(gu_quant.qweight_bytes(2 * inter, hidden))?,
                gu_s: weight_arena.reserve(gu_quant.scale_bytes(2 * inter, hidden))?,
                gu_gs,
                dn_quant,
                dn_w: weight_arena.reserve(dn_quant.qweight_bytes(hidden, inter))?,
                dn_s: weight_arena.reserve(dn_quant.scale_bytes(hidden, inter))?,
            });
        }
        weight_arena.materialize(&ctx)?;

        // Pass 2: stream layer-by-layer from Safetensors, upload immediately, drop host buffers.
        let final_norm_key = loader
            .find_first(&["model.norm.weight", "model.language_model.norm.weight"])
            .ok_or_else(|| {
                EngineError::Runtime("missing model.norm.weight in HF directory".into())
            })?;
        let final_norm = DevSlice::from_alloc(&weight_arena, final_norm_a)?;
        let mut layers = Vec::with_capacity(n_layers);
        let mut need_qkv_planar = false;
        let mut need_nvfp4_seq = false;
        with_upload_ring(&ctx, list, |ring, list| {
            let fn_vals = load_norm_f32(&loader, final_norm_key, false)?;
            upload_f32_arena(&mut weight_arena, list, ring, final_norm, &fn_vals)?;
            drop(fn_vals);

            for (l, a) in la.iter().enumerate() {
                let lp = format!("{layer_prefix}{l}");

                let attn_norm = DevSlice::from_alloc(&weight_arena, a.an)?;
                let an_vals =
                    load_norm_f32(&loader, &format!("{lp}.input_layernorm.weight"), false)?;
                upload_f32_arena(&mut weight_arena, list, ring, attn_norm, &an_vals)?;

                let qkv = load_fused_qkv(
                    &loader,
                    &format!("{lp}.self_attn.q_proj"),
                    &format!("{lp}.self_attn.k_proj"),
                    &format!("{lp}.self_attn.v_proj"),
                    TensorDType::W4A16G128,
                    fp8_block,
                )?;
                let qkv_w = DevSlice::from_alloc(&weight_arena, a.qkv_w)?;
                let qkv_s = DevSlice::from_alloc(&weight_arena, a.qkv_s)?;
                upload_bytes_arena(&mut weight_arena, list, ring, qkv_w, qkv.qweight_bytes())?;
                upload_bytes_arena(&mut weight_arena, list, ring, qkv_s, qkv.scale_bytes())?;
                let qkv_gs = qkv.qkv_global_scales();
                if a.qkv_quant == WeightQuant::Nvfp4G16 && !qkv_scales_equal(qkv_gs) {
                    need_qkv_planar = true;
                }
                drop(qkv);

                let (q_norm, k_norm) = if has_qk_norm {
                    let qn = DevSlice::from_alloc(&weight_arena, a.qn)?;
                    let kn = DevSlice::from_alloc(&weight_arena, a.kn)?;
                    let qn_v =
                        load_norm_f32(&loader, &format!("{lp}.self_attn.q_norm.weight"), false)?;
                    let kn_v =
                        load_norm_f32(&loader, &format!("{lp}.self_attn.k_norm.weight"), false)?;
                    upload_f32_arena(&mut weight_arena, list, ring, qn, &qn_v)?;
                    upload_f32_arena(&mut weight_arena, list, ring, kn, &kn_v)?;
                    (qn, kn)
                } else {
                    (DevSlice::null(), DevSlice::null())
                };

                let o = load_linear(
                    &loader,
                    &format!("{lp}.self_attn.o_proj"),
                    TensorDType::W4A16G128,
                    fp8_block,
                )?;
                let o_w = DevSlice::from_alloc(&weight_arena, a.o_w)?;
                let o_s = DevSlice::from_alloc(&weight_arena, a.o_s)?;
                upload_bytes_arena(&mut weight_arena, list, ring, o_w, o.qweight_bytes())?;
                upload_bytes_arena(&mut weight_arena, list, ring, o_s, o.scale_bytes())?;
                let o_gs = o.global_scale();
                drop(o);

                let mlp_norm = DevSlice::from_alloc(&weight_arena, a.mn)?;
                let mn_vals = load_norm_f32(
                    &loader,
                    &format!("{lp}.post_attention_layernorm.weight"),
                    false,
                )?;
                upload_f32_arena(&mut weight_arena, list, ring, mlp_norm, &mn_vals)?;

                let gu = load_fused_gate_up(
                    &loader,
                    &format!("{lp}.mlp.gate_proj"),
                    &format!("{lp}.mlp.up_proj"),
                    TensorDType::W4A16G128,
                    fp8_block,
                )?;
                let gate_up_w = DevSlice::from_alloc(&weight_arena, a.gu_w)?;
                let gate_up_s = DevSlice::from_alloc(&weight_arena, a.gu_s)?;
                upload_bytes_arena(&mut weight_arena, list, ring, gate_up_w, gu.qweight_bytes())?;
                upload_bytes_arena(&mut weight_arena, list, ring, gate_up_s, gu.scale_bytes())?;
                let gate_up_gs = if a.gu_quant == WeightQuant::Nvfp4G16 {
                    need_nvfp4_seq = true;
                    let pair = gu.gate_up_global_scales();
                    let ds = DevSlice::from_alloc(&weight_arena, a.gu_gs)?;
                    upload_f32_arena(&mut weight_arena, list, ring, ds, &pair)?;
                    ds
                } else {
                    DevSlice::null()
                };
                drop(gu);

                let dn = load_linear(
                    &loader,
                    &format!("{lp}.mlp.down_proj"),
                    TensorDType::W4A16G128,
                    fp8_block,
                )?;
                let down_w = DevSlice::from_alloc(&weight_arena, a.dn_w)?;
                let down_s = DevSlice::from_alloc(&weight_arena, a.dn_s)?;
                upload_bytes_arena(&mut weight_arena, list, ring, down_w, dn.qweight_bytes())?;
                upload_bytes_arena(&mut weight_arena, list, ring, down_s, dn.scale_bytes())?;
                let down_gs = dn.global_scale();
                drop(dn);

                layers.push(DenseLayerWeights {
                    attn_norm,
                    qkv_quant: a.qkv_quant,
                    qkv_w,
                    qkv_s,
                    qkv_gs,
                    q_norm,
                    k_norm,
                    o_quant: a.o_quant,
                    o_w,
                    o_s,
                    o_gs,
                    mlp_norm,
                    gate_up_quant: a.gu_quant,
                    gate_up_w,
                    gate_up_s,
                    gate_up_gs,
                    down_quant: a.dn_quant,
                    down_w,
                    down_s,
                    down_gs,
                });
            }
            Ok(())
        })?;

        let mut ws_arena = DeviceArena::new();
        let (r_res, r_nrm, r_qkv, r_qr, r_ao, r_mlp) = (
            ws_arena.reserve(prefill_chunk_m * hidden * 2)?,
            ws_arena.reserve(prefill_chunk_m * hidden * 2)?,
            ws_arena.reserve(prefill_chunk_m * qkv_dim * 2)?,
            ws_arena.reserve(prefill_chunk_m * q_dim * 2)?,
            ws_arena.reserve(prefill_chunk_m * q_dim * 2)?,
            ws_arena.reserve(prefill_chunk_m * inter * 2)?,
        );
        let r_qkv_planar = if need_qkv_planar {
            ws_arena.reserve(prefill_chunk_m * qkv_dim * 2)?
        } else {
            ZERO_ALLOC
        };
        ws_arena.materialize(&ctx)?;
        let (cos_b, sin_b) = build_rope_tables(max_ctx, DENSE_HD, cfg.rope_theta);
        let d_rope_cos = upload_buf(&ctx, list, &cos_b)?;
        let d_rope_sin = upload_buf(&ctx, list, &sin_b)?;
        let nvfp4_seq = need_nvfp4_seq
            .then(|| DenseNvfp4SeqBuf::allocate(&ctx, list, prefill_chunk_m.max(MAX_VERIFY_M)))
            .transpose()?;

        let ws = DenseWorkspace {
            d_rope_cos,
            d_rope_sin,
            d_residual: DevSlice::from_alloc(&ws_arena, r_res)?,
            d_norm: DevSlice::from_alloc(&ws_arena, r_nrm)?,
            d_qkv: DevSlice::from_alloc(&ws_arena, r_qkv)?,
            d_qkv_planar: if r_qkv_planar == ZERO_ALLOC {
                DevSlice::null()
            } else {
                DevSlice::from_alloc(&ws_arena, r_qkv_planar)?
            },
            d_q_rot: DevSlice::from_alloc(&ws_arena, r_qr)?,
            d_attn_out: DevSlice::from_alloc(&ws_arena, r_ao)?,
            d_mlp_mid: DevSlice::from_alloc(&ws_arena, r_mlp)?,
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

        Ok(Self {
            model_name,
            cfg,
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
            aux: AuxCaptureBuf::new(),
            layers,
            ws,
            vram_used_bytes,
            load_ms: t0.elapsed().as_secs_f64() * 1000.0,
            last_verify_pos_start: 0,
            last_verify_m: 0,
        })
    }
}
