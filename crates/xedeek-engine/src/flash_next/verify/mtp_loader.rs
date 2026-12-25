//! Direct HuggingFace Safetensors weight, 1-layer QSA KV cache, and scratch loader for [`Qwen4MtpRunner`].

use std::path::Path;

use bytemuck::cast_slice;
use xedeek_core::quant::kv_q4::KvQuantMode;
use xedeek_core::{ModelConfig, TensorDType};
use xedeek_hf::{
    concat_packed_linears, dir_has_embedded_mtp, extract_pruned_lm_head_from_hf,
    load_deinterleaved_q_gate, load_dynamic_hc, load_fused_gate_up, load_linear,
    load_moe_experts_layer, load_qwen4_mtp_manifest_and_vocab, probe_expert_dtypes,
    probe_gate_up_dtype, probe_linear_dtype, probe_qkv_dtype, should_offload_qwen4_mtp_experts,
    CheckpointSource, MoeQuantMode, SafetensorsLoader,
};
use xedeek_l0::{DeviceArena, ImmediateList, L0Context, PinnedHostBuffer};

use crate::arena_upload::{define_arena_workspace, run_two_pass, ArenaLayout, WeightPass};
use crate::causal_target::{
    cpu_moe_fmt_to_expert_quant, tensor_dtype_cpu_moe_fmt, upload_bytes_arena, with_upload_ring,
    ExpertByteLens, ExpertQuant,
};
use crate::dflash2::loader::{DFLASH2_TOPK, DFLASH2_TOPK_BLOCKS};
use crate::flash_next::loader::ple::upload_dhc_packed_pass;
use crate::flash_next::model_types::{
    DevSlice, DynamicHcDeviceWeights, HcLayerWeights, LayerDeviceWeights, QsaLayerDeviceWeights,
    SharedExpertWeights, TokenMixerDeviceWeights,
};
use crate::flash_next::prep::budget::MAX_VERIFY_M;
use crate::flash_next::prep::kv_paged::KvPageLayout;
use crate::linear_dispatch::{LinearWeight, WeightQuant};
use crate::moe::{
    alloc_hot_experts, upload_initial_hot_experts, HotExpertSlices, OwnedLayerExperts,
    DEV_HOT_META_SIZE_BYTES, GPU_VERIFY_TOPK, SIZEOF_BATCH_ROUTED_PACK,
};
use crate::EngineError;

/// Maximum tokens processed per single MTP chunk (`== MAX_VERIFY_M = 8`).
pub(crate) const MTP_MAX_M: usize = MAX_VERIFY_M;
/// Upper bound on MTP's 1-layer local decode KV cache (`16,384` tokens = `~17 MiB` Q8_0 VRAM).
pub(crate) const MTP_MAX_LOCAL_KV_CTX: usize = 16_384;
const DEFAULT_MTP_PRUNED_VOCAB: usize = 32_768;
const DEFAULT_MTP_CJK_RATIO: f64 = 1.0 / 3.0;
const W4_DT: TensorDType = TensorDType::W4A16G128;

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

/// All GPU weights and host vocab map loaded directly from Qwen4 Native MTP HF weights.
pub(crate) struct MtpDeviceWeights {
    pub(crate) weight_arena: DeviceArena,
    /// `[pre_fc_norm_embed, pre_fc_norm_hidden]`.
    pub(crate) pre_fc_norm: [DevSlice; 2],
    /// `[fc_embed, fc_hidden]`.
    pub(crate) fc: [LinearWeight; 2],
    pub(crate) layer: LayerDeviceWeights,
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

/// Compact arena-backed scratch & 1-layer QSA KV cache owned by [`Qwen4MtpRunner`].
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
) -> Result<DynamicHcDeviceWeights, EngineError> {
    let (ld, hc_h, pfx) = (p.loader()?, 4 * h, p.key(rel).into_owned());
    let hc_norm = p.norm(&format!("{rel}.hc_norm.weight"), true, hc_h)?;
    if p.is_upload() {
        return upload_dhc_packed_pass(
            p,
            &load_dynamic_hc(ld, &pfx, false, has_inject)?,
            hc_norm,
            h,
        );
    }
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
    let q = WeightQuant::W4A16G128;
    for (r, c) in [(lr, hc_h), (hc_h, lr.next_multiple_of(128))] {
        p.step_alloc(q.qweight_bytes(r, c))?;
        p.step_alloc(q.scale_bytes(r, c))?;
    }
    p.step_alloc(if has_inject { 8 * hc_h } else { 0 })?;
    Ok(DynamicHcDeviceWeights::default())
}

fn load_mtp_qsa_pass(
    p: &mut WeightPass<'_>,
    cfg: &ModelConfig,
) -> Result<QsaLayerDeviceWeights, EngineError> {
    let (ld, h, nh, hd) = (
        p.loader()?,
        cfg.hidden_size as usize,
        cfg.num_attention_heads as usize,
        cfg.head_dim as usize,
    );
    let (qd, qkvd) = (cfg.q_dim() as usize, cfg.qkv_dim() as usize);
    let [qp, kp, vp] =
        ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"].map(|k| p.key(k).into_owned());
    let (qkv_dt, gate_dt) = (
        probe_qkv_dtype(ld, &qp, &kp, &vp, W4_DT),
        probe_linear_dtype(ld, &qp, W4_DT),
    );
    let (qkv_q, gate_q) = (
        WeightQuant::from_tensor_dtype(qkv_dt)?,
        WeightQuant::from_tensor_dtype(gate_dt)?,
    );
    let concat = qkv_dt == W4_DT && gate_dt == W4_DT;
    let (qw, qs) = (qkv_q.qweight_bytes(qkvd, h), qkv_q.scale_bytes(qkvd, h));
    let (gw_b, gs_b) = (gate_q.qweight_bytes(qd, h), gate_q.scale_bytes(qd, h));
    let qkv_w = p.alloc_slice(qw + if concat { gw_b } else { 0 })?;
    let qkv_s = p.alloc_slice(qs + if concat { gs_b } else { 0 })?;
    let (gate_w, gate_s) = if concat {
        (qkv_w.offset_bytes(qw), qkv_s.offset_bytes(qs))
    } else {
        (p.alloc_slice(gw_b)?, p.alloc_slice(gs_b)?)
    };
    let mut qsa = QsaLayerDeviceWeights {
        qkv_quant: qkv_q,
        qkv_w,
        qkv_s,
        gate_concat: concat,
        gate_quant: gate_q,
        gate_w,
        gate_s,
        ..QsaLayerDeviceWeights::default()
    };
    if p.is_upload() {
        let fp8 = p.fp8_block();
        let (qo, gp) = load_deinterleaved_q_gate(ld, &qp, nh, hd, W4_DT, fp8)?;
        let qkv_p = concat_packed_linears(&[
            qo,
            load_linear(ld, &kp, W4_DT, fp8)?,
            load_linear(ld, &vp, W4_DT, fp8)?,
        ])?;
        (qsa.qkv_quant, _) = p.packed_at(qkv_w, qkv_s, &qkv_p)?;
        qsa.qkv_gs = qkv_p.qkv_global_scales();
        (qsa.gate_quant, qsa.gate_gs) = p.packed_at(gate_w, gate_s, &gp)?;
    }
    let (qn, kn) = ("self_attn.q_norm.weight", "self_attn.k_norm.weight");
    qsa.q_norm = p.norm_if(ld.has(&p.key(qn)), qn, true, hd)?;
    qsa.k_norm = p.norm_if(ld.has(&p.key(kn)), kn, true, hd)?;
    qsa.o_proj = p.linear_probed("self_attn.o_proj", W4_DT, h, qd)?;
    Ok(qsa)
}

fn load_mtp_experts_pass(
    p: &mut WeightPass<'_>,
    cfg: &ModelConfig,
    [gq, dq]: [ExpertQuant; 2],
    gpu_experts: bool,
) -> Result<(HotExpertSlices, DevSlice, Option<OwnedLayerExperts>), EngineError> {
    let (h, ne, mi) = (
        cfg.hidden_size as usize,
        cfg.num_experts as usize,
        cfg.moe_intermediate_size as usize,
    );
    let lens = ExpertByteLens::compute(gq, dq, h, mi);
    let hot = alloc_hot_experts(p, if gpu_experts { ne } else { 0 }, lens, (gq, dq))?;
    let slots: Vec<u8> = (0..ne as i16).flat_map(i16::to_le_bytes).collect();
    let d_slots = if gpu_experts {
        p.bytes(&slots)?
    } else {
        DevSlice::null()
    };
    if !p.is_upload() {
        return Ok((hot, d_slots, None));
    }
    let (gu, dn) = load_moe_experts_layer(
        p.loader()?,
        "mtp.layers.",
        0,
        ne,
        mi,
        h,
        MoeQuantMode::W3GuW4Dn,
        p.fp8_block(),
    )?;
    if !gpu_experts {
        return Ok((hot, d_slots, Some(OwnedLayerExperts::from_banks(gu, dn))));
    }
    let eids: Vec<u32> = (0..ne as u32).collect();
    p.upload_with(|a, l, r| upload_initial_hot_experts(a, l, r, &hot, &eids, &gu, &dn, lens))?;
    Ok((hot, d_slots, None))
}

fn load_mtp_layer_pass(
    p: &mut WeightPass<'_>,
    cfg: &ModelConfig,
    moe_quants: [ExpertQuant; 2],
    gpu_experts: bool,
) -> Result<(LayerDeviceWeights, DevSlice, Option<OwnedLayerExperts>), EngineError> {
    let (h, num_e, fp8, ld) = (
        cfg.hidden_size as usize,
        cfg.num_experts as usize,
        p.fp8_block(),
        p.loader()?,
    );
    let [g, u] =
        ["mlp.shared_expert.gate_proj", "mlp.shared_expert.up_proj"].map(|k| p.key(k).into_owned());
    let (has_sh, si) = (
        ld.has(&format!("{g}.weight")),
        cfg.shared_inter.max(128) as usize,
    );
    let (shg, rb) = (
        "mlp.shared_expert_gate.weight",
        "mlp.gate.e_score_correction_bias",
    );
    let shared_expert = has_sh
        .then(|| -> Result<SharedExpertWeights, EngineError> {
            let q = WeightQuant::from_tensor_dtype(probe_gate_up_dtype(ld, &g, &u, W4_DT))?;
            let gu = p.custom_packed(q, 2 * si, h, || {
                Ok(load_fused_gate_up(ld, &g, &u, W4_DT, fp8)?)
            })?;
            let dn = p.linear_probed("mlp.shared_expert.down_proj", W4_DT, h, si)?;
            let gate_w = p.f16_if(ld.has(&p.key(shg)), shg, h)?;
            Ok(SharedExpertWeights {
                gu_quant: gu.quant,
                gu_w: gu.w,
                gu_s: gu.s,
                gu_gs: DevSlice::null(),
                dn,
                gate_w,
            })
        })
        .transpose()?;
    let attn_hc = HcLayerWeights {
        dhc: load_mtp_dhc_pass(p, "attn_hyper_connection", true, h)?,
        ..Default::default()
    };
    let mlp_hc = HcLayerWeights {
        dhc: load_mtp_dhc_pass(p, "mlp_hyper_connection", true, h)?,
        ..Default::default()
    };
    let qsa = load_mtp_qsa_pass(p, cfg)?;
    let router_w = p.f16("mlp.gate.weight", num_e * h)?;
    let router_bias = p.f32_if(ld.has(&p.key(rb)), rb, num_e)?;
    let (hot_experts, d_slot_table, host_experts) =
        load_mtp_experts_pass(p, cfg, moe_quants, gpu_experts)?;
    Ok((
        LayerDeviceWeights {
            attn_hc,
            mlp_hc,
            mixer: TokenMixerDeviceWeights::Qsa(qsa),
            shared_expert,
            router_w,
            router_bias,
            hot_experts,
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
    (lm_dir, active_vocab, vmap_u32): (&Path, usize, &[u32]),
) -> Result<MtpDeviceWeights, EngineError> {
    let (h, fp8) = (cfg.hidden_size as usize, p.fp8_block());
    let pre_fc_norm = [
        p.norm("mtp.pre_fc_norm_embedding.weight", true, h)?,
        p.norm("mtp.pre_fc_norm_hidden.weight", true, 4 * h)?,
    ];
    let fc = [
        p.linear_probed("mtp.fc_embedding", W4_DT, h, h)?,
        p.linear_probed("mtp.fc_hidden", W4_DT, h, h)?,
    ];
    let final_dhc = load_mtp_dhc_pass(p, "mtp.hyper_connection_mixer", false, h)?;
    let w4_q = WeightQuant::W4A16G128;
    let (aw, as_) = (
        p.step_alloc(w4_q.qweight_bytes(active_vocab, h))?,
        p.step_alloc(w4_q.scale_bytes(active_vocab, h))?,
    );
    let (w, s) = if p.is_upload() {
        let rows: Vec<u32> = if vmap_u32.is_empty() {
            (0..active_vocab as u32).collect()
        } else {
            vmap_u32.to_vec()
        };
        let (qw, sc) = extract_pruned_lm_head_from_hf(lm_dir, &rows, fp8)?;
        (
            p.upload_alloc(aw, cast_slice(&qw))?,
            p.upload_alloc(as_, cast_slice(&sc))?,
        )
    } else {
        (DevSlice::null(), DevSlice::null())
    };
    let lm_head = LinearWeight {
        quant: w4_q,
        w,
        s,
        global_scale: 1.0,
        out_features: active_vocab as i32,
        in_features: h as i32,
    };
    let d_ones_post = p.slice(&[1.0f32; MTP_MAX_M * 4])?;
    let d_vocab_map = p.opt_slice((!vmap_u32.is_empty()).then_some(vmap_u32))?;
    let (layer, d_slot_table, host_experts) = p.with_prefix("mtp.layers.0", |p| {
        load_mtp_layer_pass(p, cfg, moe_quants, gpu_experts)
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

/// Loads Qwen4 Native MTP (`mtp.*`) weights directly from `mtp_dir` into `ctx`.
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
    let mf = load_qwen4_mtp_manifest_and_vocab(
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
    if cfg.hidden_size != target_cfg.hidden_size || cfg.hc_count != 4 {
        return Err(EngineError::Runtime(format!(
            "Qwen4 MTP shape mismatch: hidden={} (target {}), hc_count={}",
            cfg.hidden_size, target_cfg.hidden_size, cfg.hc_count
        )));
    }
    let ld = SafetensorsLoader::open(mtp_dir)?;
    let (gu_dt, dn_dt) = probe_expert_dtypes(&ld, "mtp.layers.", 0, MoeQuantMode::W3GuW4Dn);
    let moe_quants = [
        cpu_moe_fmt_to_expert_quant(tensor_dtype_cpu_moe_fmt(gu_dt)?),
        cpu_moe_fmt_to_expert_quant(tensor_dtype_cpu_moe_fmt(dn_dt)?),
    ];
    let has_lm = mtp_dir.join("model.safetensors.index.json").is_file()
        || ld.has("lm_head.weight")
        || ld.has("lm_head.qweight");
    let lm_dir = if has_lm { mtp_dir } else { target_dir };
    let gpu_experts = !should_offload_qwen4_mtp_experts(target_cfg);
    let source = CheckpointSource::Safetensors(ld);
    let mut tp = run_two_pass(ctx, list, DeviceArena::new(), Some(&source), fp8, |p| {
        load_mtp_weights_pass(
            p,
            &cfg,
            moe_quants,
            gpu_experts,
            (lm_dir, active_vocab, &vmap_u32),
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
