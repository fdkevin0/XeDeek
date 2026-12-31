//! Direct HuggingFace Safetensors weight, 1-layer QSA KV cache, and scratch loader for
//! [`super::runner::EmbeddedMtpRunner`].

use std::path::Path;

use xedeek_core::quant::kv_q4::KvQuantMode;
use xedeek_core::{ModelConfig, TensorDType};
use xedeek_gpu::{DeviceArena, ImmediateList, L0Context, PinnedHostBuffer};
use xedeek_model_io::{
    dir_has_embedded_mtp, extract_pruned_lm_head_from_hf, load_embedded_mtp_manifest_and_vocab,
    loader_has_prequant, should_offload_embedded_mtp_experts, CheckpointSource, HfDynamicHcMeta,
    MoeQuantMode, SafetensorsLoader,
};

use crate::arena_upload::{define_arena_workspace, run_two_pass, ArenaLayout, WeightPass};
use crate::causal_target::{
    upload_bytes_arena, with_upload_ring, DevSlice, ExpertByteLens, ExpertQuant, MAX_VERIFY_M,
};
use crate::drafters::dflash2::loader::{DFLASH2_TOPK, DFLASH2_TOPK_BLOCKS};
use crate::kv::paged::KvPageLayout;
use crate::linear_dispatch::{LinearWeight, WeightQuant};
use crate::model_loader::load_shared_expert_pass;
use crate::models::compiled::loader::dhc::{load_dhc_pass, load_qsa_layer_pass};
use crate::models::compiled::{
    DynamicHcDeviceWeights, HcLayerWeights, PackedMoeLayerWeights, QsaLayerDeviceWeights,
};
use crate::moe::{
    load_routed_experts_pass, ExpertSeedPolicy, LayerColdBank, OwnedLayerExperts,
    RoutedExpertPassSpec, DEV_HOT_META_SIZE_BYTES, GPU_VERIFY_TOPK, SIZEOF_BATCH_ROUTED_PACK,
};
use crate::EngineError;

/// Maximum tokens processed per single MTP chunk (`== MAX_VERIFY_M = 8`).
pub(crate) const MTP_MAX_M: usize = MAX_VERIFY_M;
/// Upper bound on MTP's 1-layer local decode KV cache (`16,384` tokens = `~17 MiB` Q8_0 VRAM).
pub(crate) const MTP_MAX_LOCAL_KV_CTX: usize = 16_384;
const DEFAULT_MTP_PRUNED_VOCAB: usize = 32_768;
const DEFAULT_MTP_CJK_RATIO: f64 = 1.0 / 3.0;
const DENSE_FB_DT: TensorDType = TensorDType::Q8_0;

#[inline]
pub(crate) const fn effective_mtp_kv_ctx(model_max_ctx: usize) -> usize {
    if model_max_ctx == 0 {
        1
    } else if model_max_ctx > MTP_MAX_LOCAL_KV_CTX {
        MTP_MAX_LOCAL_KV_CTX
    } else {
        model_max_ctx
    }
}

/// 1-layer QSA + DHC + Packed MoE weights owned by [`super::runner::EmbeddedMtpRunner`].
pub(crate) struct MtpLayerWeights {
    pub(crate) attn_hc: HcLayerWeights,
    pub(crate) mlp_hc: HcLayerWeights,
    pub(crate) qsa: QsaLayerDeviceWeights,
    pub(crate) moe: PackedMoeLayerWeights,
}

/// All GPU weights and host vocab map loaded directly from embedded MTP HF weights.
pub(crate) struct MtpDeviceWeights {
    pub(crate) weight_arena: DeviceArena,
    /// `[pre_fc_norm_embed, pre_fc_norm_hidden]`.
    pub(crate) pre_fc_norm: [DevSlice; 2],
    /// `[fc_embed, fc_hidden]`.
    pub(crate) fc: [LinearWeight; 2],
    pub(crate) layer: MtpLayerWeights,
    pub(crate) final_dhc: DynamicHcDeviceWeights,
    pub(crate) d_slot_table: DevSlice,
    /// Host-CPU routed expert bank (`180B+` offload; `None` when GPU-resident).
    pub(crate) host_experts: Option<OwnedLayerExperts>,
    /// `[gu_quant, dn_quant]`.
    pub(crate) moe_quants: [ExpertQuant; 2],
    pub(crate) lm_head: LinearWeight,
    pub(crate) d_vocab_map: DevSlice,
    pub(crate) vocab_map: Vec<i32>,
    pub(crate) d_ones_post: DevSlice,
}

define_arena_workspace! {
    /// Single-arena device scratch + 1-layer QSA KV cache slices owned by [`MtpScratch`].
    pub(crate) struct MtpScratchSlices {
        spec: MtpScratchSpec,
        plan: MtpScratchPlan,
        fields: {
            k_pages, v_pages, k_scales, v_scales, page_table,
            x_hc, embed, embed_norm, hc_norm8k, last_target_hc,
            batch_meta, batch_routed_pack, logits_f16,
            topk_vals, topk_ids, topk16_scratch_vals, topk16_scratch_ids,
        }
    }
}

/// Compact arena-backed scratch & 1-layer QSA KV cache owned by [`super::runner::EmbeddedMtpRunner`].
pub(crate) struct MtpScratch {
    pub(crate) arena: DeviceArena,
    pub(crate) d: MtpScratchSlices,
    pub(crate) h_batch_routed_pack: PinnedHostBuffer,
    pub(crate) h_topk_vals: PinnedHostBuffer,
    pub(crate) h_topk_ids: PinnedHostBuffer,
    pub(crate) h_embed_stage: PinnedHostBuffer,
}

fn alloc_mtp_scratch(
    ctx: &L0Context,
    list: &mut ImmediateList,
    cfg: &ModelConfig,
    vocab: usize,
    max_ctx: usize,
) -> Result<(MtpScratch, usize, u64), EngineError> {
    let h = cfg.hidden_size as usize;
    let kv =
        KvPageLayout::plan_with_layers(cfg, 1, effective_mtp_kv_ctx(max_ctx), KvQuantMode::Q8_0)?;
    let (m_h2, t16) = (MTP_MAX_M * h * 2, DFLASH2_TOPK_BLOCKS * DFLASH2_TOPK * 4);
    let (mut arena, d) = MtpScratchSlices::allocate(
        ctx,
        DeviceArena::new(),
        MtpScratchSpec {
            k_pages: kv.data_bytes_per_layer,
            v_pages: kv.data_bytes_per_layer,
            k_scales: kv.scale_elems_per_layer * 2,
            v_scales: kv.scale_elems_per_layer * 2,
            page_table: kv.page_table_bytes,
            x_hc: 4 * m_h2,
            embed: m_h2,
            embed_norm: m_h2,
            hc_norm8k: 4 * m_h2,
            last_target_hc: 4 * h * 2,
            batch_meta: DEV_HOT_META_SIZE_BYTES,
            batch_routed_pack: SIZEOF_BATCH_ROUTED_PACK,
            logits_f16: vocab * 2,
            topk_vals: GPU_VERIFY_TOPK * 4,
            topk_ids: GPU_VERIFY_TOPK * 4,
            topk16_scratch_vals: t16,
            topk16_scratch_ids: t16,
        },
    )?;
    let pt_b: Vec<u8> = (0..kv.max_pages as i32)
        .flat_map(i32::to_le_bytes)
        .collect();
    with_upload_ring(ctx, list, |r, l| {
        upload_bytes_arena(&mut arena, l, r, d.page_table, &pt_b)
    })?;
    let vram = arena.total_reserved_bytes() as u64;
    let pin = |n| PinnedHostBuffer::alloc_aligned(ctx, n);
    Ok((
        MtpScratch {
            arena,
            d,
            h_batch_routed_pack: pin(SIZEOF_BATCH_ROUTED_PACK)?,
            h_topk_vals: pin(GPU_VERIFY_TOPK * 4)?,
            h_topk_ids: pin(GPU_VERIFY_TOPK * 4)?,
            h_embed_stage: pin(m_h2)?,
        },
        kv.max_tokens,
        vram,
    ))
}

fn load_mtp_dhc_pass(
    p: &mut WeightPass<'_>,
    rel: &str,
    has_inject: bool,
    h: usize,
    gguf_meta: Option<HfDynamicHcMeta>,
) -> Result<DynamicHcDeviceWeights, EngineError> {
    let hc_h = 4 * h;
    let hc_norm = p.norm(&format!("{rel}.hc_norm.weight"), true, hc_h)?;
    let meta = if let Some(mut m) = gguf_meta {
        m.has_inject = has_inject && m.has_inject;
        m
    } else {
        let (ld, pfx) = (p.loader()?, p.key(rel).into_owned());
        let lr = [("weight", 0), ("qweight", 1), ("weight_packed", 0)]
            .into_iter()
            .find_map(|(s, ax)| {
                let k = format!("{pfx}.input_mix_weight_down.{s}");
                ld.has(&k)
                    .then(|| ld.tensor_info(&k).ok())
                    .flatten()
                    .and_then(|(_, _, i)| (i.shape.len() == 2).then(|| i.shape[ax]))
            })
            .ok_or_else(|| EngineError::Runtime(format!("missing 2D DHC down weight for {pfx}")))?;
        let dhc_dt = if loader_has_prequant(ld, &format!("{pfx}.input_mix_weight_down")) {
            TensorDType::W4A16G128
        } else {
            DENSE_FB_DT
        };
        HfDynamicHcMeta {
            dtype: dhc_dt,
            lowrank: lr,
            up_k_pad: lr.next_multiple_of(128),
            has_inject,
        }
    };
    load_dhc_pass(p, rel, meta, hc_norm, h)
}

fn load_mtp_layer_pass(
    p: &mut WeightPass<'_>,
    cfg: &ModelConfig,
    [gq, dq]: [ExpertQuant; 2],
    gpu_experts: bool,
    (attn_dhc_meta, mlp_dhc_meta): (Option<HfDynamicHcMeta>, Option<HfDynamicHcMeta>),
) -> Result<(MtpLayerWeights, DevSlice, Option<OwnedLayerExperts>), EngineError> {
    let (h, ne, mi, src, fp8) = (
        cfg.hidden_size as usize,
        cfg.moe.num_experts as usize,
        cfg.moe.moe_intermediate_size as usize,
        p.source()?,
        p.fp8_block(),
    );
    let shared_expert = load_shared_expert_pass(p, cfg, DENSE_FB_DT)?;
    let attn_hc = HcLayerWeights {
        dhc: load_mtp_dhc_pass(p, "attn_hyper_connection", true, h, attn_dhc_meta)?,
        ..Default::default()
    };
    let mlp_hc = HcLayerWeights {
        dhc: load_mtp_dhc_pass(p, "mlp_hyper_connection", true, h, mlp_dhc_meta)?,
        ..Default::default()
    };
    let qsa = load_qsa_layer_pass(p, cfg, (DENSE_FB_DT, fp8), 0, false)?;
    let rb = "mlp.gate.e_score_correction_bias";
    let (router_w, router_bias) = (
        p.f16("mlp.gate.weight", ne * h)?,
        p.f32_if(src.has(&p.key(rb)), rb, ne)?,
    );
    let spec = RoutedExpertPassSpec::new(
        ne,
        h,
        usize::from(gpu_experts) * ne,
        (gq, dq),
        ExpertByteLens::compute(gq, dq, h, mi),
    );
    let (hot_experts, bank) =
        load_routed_experts_pass(p, &spec, ExpertSeedPolicy::Identity, None, || {
            Ok(src.load_moe_experts_layer(
                "mtp.layers.",
                0,
                ne,
                mi,
                h,
                MoeQuantMode::W3GuW4Dn,
                fp8,
            )?)
        })?;
    let slots: Vec<u8> = (0..ne as i16).flat_map(i16::to_le_bytes).collect();
    let d_slot_table = if gpu_experts {
        p.bytes(&slots)?
    } else {
        DevSlice::null()
    };
    let host_experts = bank.and_then(|b| match b {
        LayerColdBank::Hybrid(o) => Some(o),
        LayerColdBank::Direct { .. } => None,
    });
    Ok((
        MtpLayerWeights {
            attn_hc,
            mlp_hc,
            qsa,
            moe: PackedMoeLayerWeights {
                router_w,
                router_bias,
                shared_expert,
                hot_experts,
            },
        },
        d_slot_table,
        host_experts,
    ))
}

fn load_mtp_weights_pass(
    p: &mut WeightPass<'_>,
    cfg: &ModelConfig,
    moe_quants: [ExpertQuant; 2],
    gpu_experts: bool,
    (lm_dir, lm_q, active_vocab, vmap_u32): (&Path, WeightQuant, usize, &[u32]),
    gguf_dhc: (
        Option<HfDynamicHcMeta>,
        Option<HfDynamicHcMeta>,
        Option<HfDynamicHcMeta>,
    ),
) -> Result<MtpDeviceWeights, EngineError> {
    let (h, fp8) = (cfg.hidden_size as usize, p.fp8_block());
    let pre_fc_norm = [
        p.norm("mtp.pre_fc_norm_embedding.weight", true, h)?,
        p.norm("mtp.pre_fc_norm_hidden.weight", true, 4 * h)?,
    ];
    let fc = [
        p.linear_probed("mtp.fc_embedding", DENSE_FB_DT, h, h)?,
        p.linear_probed("mtp.fc_hidden", DENSE_FB_DT, h, h)?,
    ];
    let final_dhc = load_mtp_dhc_pass(p, "mtp.hyper_connection_mixer", false, h, gguf_dhc.2)?;
    let (aw, as_) = (
        p.step_alloc(lm_q.qweight_bytes(active_vocab, h))?,
        p.step_alloc(lm_q.scale_bytes(active_vocab, h))?,
    );
    let (w, s) = if p.is_upload() {
        let rows: Vec<u32> = if vmap_u32.is_empty() {
            (0..active_vocab as u32).collect()
        } else {
            vmap_u32.to_vec()
        };
        let pk = extract_pruned_lm_head_from_hf(lm_dir, &rows, fp8)?;
        (
            p.upload_alloc(aw, pk.qweight_bytes())?,
            p.upload_alloc(as_, pk.scale_bytes())?,
        )
    } else {
        (DevSlice::null(), DevSlice::null())
    };
    let lm_head = LinearWeight {
        quant: lm_q,
        w,
        s,
        global_scale: 1.0,
        out_features: active_vocab as i32,
        in_features: h as i32,
    };
    let d_ones_post = p.slice(&[1.0f32; MTP_MAX_M * 4])?;
    let d_vocab_map = p.opt_slice((!vmap_u32.is_empty()).then_some(vmap_u32))?;
    let (layer, d_slot_table, host_experts) = p.with_prefix("mtp.layers.0", |p| {
        load_mtp_layer_pass(p, cfg, moe_quants, gpu_experts, (gguf_dhc.0, gguf_dhc.1))
    })?;
    Ok(MtpDeviceWeights {
        weight_arena: DeviceArena::new(),
        pre_fc_norm,
        fc,
        layer,
        final_dhc,
        d_slot_table,
        host_experts,
        moe_quants,
        lm_head,
        d_ones_post,
        d_vocab_map,
        vocab_map: vmap_u32.iter().map(|&id| id as i32).collect(),
    })
}

/// Loads embedded 1-layer MTP (`mtp.*`) weights directly from `mtp_dir` into `ctx`.
pub(crate) fn load_mtp_hf_dir(
    ctx: &L0Context,
    list: &mut ImmediateList,
    mtp_dir: &Path,
    target_dir: &Path,
    target_cfg: &ModelConfig,
    max_ctx: usize,
) -> Result<(ModelConfig, MtpDeviceWeights, MtpScratch, usize, u64), EngineError> {
    if !dir_has_embedded_mtp(mtp_dir) {
        return Err(EngineError::InvalidInput(format!(
            "{} lacks mtp.* weights",
            mtp_dir.display()
        )));
    }
    let full_vocab = target_cfg.vocab_size as usize;
    let mf = load_embedded_mtp_manifest_and_vocab(
        mtp_dir,
        target_dir,
        full_vocab,
        DEFAULT_MTP_PRUNED_VOCAB,
        DEFAULT_MTP_CJK_RATIO,
    )?;
    let (cfg, fp8, vmap_u32) = (mf.config, mf.fp8_block, mf.vocab_map);
    let active_vocab = if vmap_u32.is_empty() {
        full_vocab
    } else {
        vmap_u32.len()
    };
    cfg.validate()?;
    if cfg.hidden_size != target_cfg.hidden_size || cfg.residual.hc_count != 4 {
        return Err(EngineError::Runtime(format!(
            "embedded MTP shape mismatch: hidden={} (target {}), hc_count={}",
            cfg.hidden_size, target_cfg.hidden_size, cfg.residual.hc_count
        )));
    }
    let source = CheckpointSource::open(mtp_dir)?;
    let (gu_dt, dn_dt) = source.probe_expert_dtypes("mtp.layers.", 0, MoeQuantMode::W3GuW4Dn)?;
    let moe_quants = [
        ExpertQuant::from_tensor_dtype(gu_dt)?,
        ExpertQuant::from_tensor_dtype(dn_dt)?,
    ];
    let gguf_dhc = source.probe_gguf_mtp_dhc()?.unwrap_or((None, None, None));
    let (lm_dir, lm_q) = if source.is_gguf() {
        let lm_pfx = if source.has("output.weight") {
            "output"
        } else {
            "token_embd"
        };
        let lm_dt = source.probe_linear_dtype(lm_pfx, TensorDType::Q8_0)?;
        (mtp_dir, WeightQuant::from_tensor_dtype(lm_dt)?)
    } else {
        let has_lm = mtp_dir.join("model.safetensors.index.json").is_file()
            || source.has("lm_head.weight")
            || source.has("lm_head.qweight");
        let lm_dir = if has_lm { mtp_dir } else { target_dir };
        let lm_q = SafetensorsLoader::open(lm_dir)
            .ok()
            .map_or(WeightQuant::Q8G128, |l| {
                if loader_has_prequant(&l, "lm_head") {
                    WeightQuant::W4A16G128
                } else if xedeek_model_io::loader_has_mxfp8(&l, "lm_head") {
                    WeightQuant::Mxfp8G32
                } else if xedeek_model_io::loader_has_fp8_per_channel(&l, "lm_head") {
                    WeightQuant::Fp8E4M3
                } else {
                    WeightQuant::Q8G128
                }
            });
        (lm_dir, lm_q)
    };
    let gpu_experts = !should_offload_embedded_mtp_experts(target_cfg);
    let mut tp = run_two_pass(ctx, list, DeviceArena::new(), Some(&source), fp8, |p| {
        load_mtp_weights_pass(
            p,
            &cfg,
            moe_quants,
            gpu_experts,
            (lm_dir, lm_q, active_vocab, &vmap_u32),
            gguf_dhc,
        )
    })?;
    let w_vram = tp.arena.total_reserved_bytes() as u64;
    tp.value.weight_arena = tp.arena;
    let (scratch, kv_max, s_vram) = alloc_mtp_scratch(ctx, list, &cfg, active_vocab, max_ctx)?;
    Ok((cfg, tp.value, scratch, kv_max, w_vram + s_vram))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn mtp_local_kv_ctx_is_capped_for_1m_models_within_vram_reserve() {
        assert_eq!(effective_mtp_kv_ctx(0), 1);
        assert_eq!(effective_mtp_kv_ctx(8_192), 8_192);
        assert_eq!(effective_mtp_kv_ctx(16_384), 16_384);
        assert_eq!(effective_mtp_kv_ctx(1_048_576), MTP_MAX_LOCAL_KV_CTX);

        let cfg = ModelConfig::qwen4_35b_a3b();
        let cap = effective_mtp_kv_ctx(1_048_576);
        let layout = KvPageLayout::plan_with_layers(&cfg, 1, cap, KvQuantMode::Q8_0).unwrap();
        assert_eq!(layout.max_tokens, MTP_MAX_LOCAL_KV_CTX);
        assert!(layout.total_vram_bytes < 20 * 1024 * 1024);
    }
}
