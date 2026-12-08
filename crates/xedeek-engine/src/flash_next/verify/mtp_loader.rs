//! Direct HuggingFace Safetensors weight, 1-layer QSA KV cache, and scratch loader for [`Qwen4MtpRunner`].

use std::path::Path;

use bytemuck::cast_slice;
use xedeek_core::quant::kv_q4::KvQuantMode;
use xedeek_core::{ModelConfig, TensorDType};
use xedeek_cpu_moe::{CpuExpertView, MoeWeightFormat};
use xedeek_hf::{
    concat_packed_linears, dir_has_embedded_mtp, extract_pruned_lm_head_from_hf,
    load_deinterleaved_q_gate, load_dynamic_hc, load_fused_gate_up, load_linear,
    load_moe_experts_layer, load_norm_f32, load_qwen4_mtp_manifest_and_vocab,
    load_tensor_f16_bytes, should_offload_qwen4_mtp_experts, HfDynamicHcMeta, MoeQuantMode,
    PackedExpertBank, SafetensorsLoader,
};
use xedeek_l0::{DeviceArena, DeviceBuffer, ImmediateList, L0Context, PinnedHostBuffer};

use crate::causal_target::{upload_bytes_arena, upload_f32_arena, with_upload_ring};
use crate::flash_next::loader::experts::dtype_to_moe_fmt;
use crate::flash_next::loader::ple::{reserve_dhc, upload_dhc};
use crate::flash_next::model_types::{DevSlice, DynamicHcDeviceWeights, QsaLayerKvBuffers};
use crate::flash_next::moe_packs::{
    DEV_HOT_META_SIZE_BYTES, GPU_VERIFY_TOPK, SIZEOF_BATCH_ROUTED_PACK,
};
use crate::flash_next::prep::budget::MAX_VERIFY_M;
use crate::flash_next::prep::kv_paged::KvPageLayout;
use crate::EngineError;

/// Maximum tokens processed per single MTP chunk (`== MAX_VERIFY_M = 8`).
pub(crate) const MTP_MAX_M: usize = MAX_VERIFY_M;
/// Upper bound on MTP's 1-layer local decode KV cache (`16,384` tokens = `~17 MiB` Q8_0 VRAM),
/// matching `estimate_qwen4_mtp_vram` so `1M`-context targets never overshoot VRAM budget.
pub(crate) const MTP_MAX_LOCAL_KV_CTX: usize = 16_384;
/// Default pruned draft LM head vocabulary size (`32768`, multiple of `64`).
const DEFAULT_MTP_PRUNED_VOCAB: usize = 32_768;
/// Default bilingual CJK fraction for pruned MTP vocab.
const DEFAULT_MTP_CJK_RATIO: f64 = 1.0 / 3.0;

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

/// Backing storage for MTP's 1-layer routed experts (`GpuResident` on `<=35B`, `HostCpu` on `180B+`).
pub(crate) enum MtpRoutedExperts {
    GpuResident {
        hot_gu_qw: DevSlice,
        hot_gu_sc: DevSlice,
        hot_dn_qw: DevSlice,
        hot_dn_sc: DevSlice,
        d_slot_table: DevSlice,
    },
    HostCpu {
        gu_qw: Vec<u32>,
        gu_sc: Vec<u16>,
        dn_qw: Vec<u32>,
        dn_sc: Vec<u16>,
        gu_qw_per_e: usize,
        gu_sc_per_e: usize,
        dn_qw_per_e: usize,
        dn_sc_per_e: usize,
    },
}

impl MtpRoutedExperts {
    pub(crate) fn cpu_view(&self, eid: usize) -> Result<CpuExpertView<'_>, EngineError> {
        let Self::HostCpu {
            gu_qw,
            gu_sc,
            dn_qw,
            dn_sc,
            gu_qw_per_e,
            gu_sc_per_e,
            dn_qw_per_e,
            dn_sc_per_e,
        } = self
        else {
            return Err(EngineError::Runtime(
                "cpu_view called on GPU-resident MTP experts".into(),
            ));
        };
        let gu_q0 = eid * *gu_qw_per_e;
        let gu_s0 = eid * *gu_sc_per_e;
        let dn_q0 = eid * *dn_qw_per_e;
        let dn_s0 = eid * *dn_sc_per_e;
        Ok(CpuExpertView {
            gate_up_qw: &gu_qw[gu_q0..gu_q0 + *gu_qw_per_e],
            gate_up_sc: &gu_sc[gu_s0..gu_s0 + *gu_sc_per_e],
            down_qw: &dn_qw[dn_q0..dn_q0 + *dn_qw_per_e],
            down_sc: &dn_sc[dn_s0..dn_s0 + *dn_sc_per_e],
        })
    }
}

fn take_bank_u32_u16(
    bank: PackedExpertBank,
) -> Result<(Vec<u32>, Vec<u16>, usize, usize), EngineError> {
    match bank {
        PackedExpertBank::W4a16 {
            num_experts,
            qw,
            sc,
            ..
        }
        | PackedExpertBank::W3a16 {
            num_experts,
            qw,
            sc,
            ..
        } => {
            if num_experts == 0 {
                return Err(EngineError::Runtime("MTP expert bank has 0 experts".into()));
            }
            let qw_per = qw.len() / num_experts;
            let sc_per = sc.len() / num_experts;
            Ok((qw, sc, qw_per, sc_per))
        }
        PackedExpertBank::Nvfp4 { .. } => Err(EngineError::Runtime(
            "MTP CPU expert offload does not support NVFP4 banks".into(),
        )),
    }
}

/// All GPU weights and host vocab map loaded directly from Qwen4 Native MTP HF weights.
pub(crate) struct MtpDeviceWeights {
    pub(crate) _weight_arena: DeviceArena,
    pub(crate) pre_fc_norm_embed: DevSlice,
    pub(crate) pre_fc_norm_hidden: DevSlice,
    pub(crate) fc_embed_w: DevSlice,
    pub(crate) fc_embed_s: DevSlice,
    pub(crate) fc_hidden_w: DevSlice,
    pub(crate) fc_hidden_s: DevSlice,
    pub(crate) attn_dhc: DynamicHcDeviceWeights,
    pub(crate) mlp_dhc: DynamicHcDeviceWeights,
    pub(crate) final_dhc: DynamicHcDeviceWeights,
    pub(crate) qkv_w: DevSlice,
    pub(crate) qkv_s: DevSlice,
    pub(crate) gate_w: DevSlice,
    pub(crate) gate_s: DevSlice,
    pub(crate) qsa_gate_concat: bool,
    pub(crate) q_norm: DevSlice,
    pub(crate) k_norm: DevSlice,
    pub(crate) o_w: DevSlice,
    pub(crate) o_s: DevSlice,
    pub(crate) shared_gu_w: DevSlice,
    pub(crate) shared_gu_s: DevSlice,
    pub(crate) shared_dn_w: DevSlice,
    pub(crate) shared_dn_s: DevSlice,
    pub(crate) shared_gate_w: DevSlice,
    pub(crate) router_w: DevSlice,
    pub(crate) router_bias: DevSlice,
    pub(crate) experts: MtpRoutedExperts,
    pub(crate) gu_fmt: MoeWeightFormat,
    pub(crate) dn_fmt: MoeWeightFormat,
    pub(crate) lm_head_w: DevSlice,
    pub(crate) lm_head_s: DevSlice,
    pub(crate) d_vocab_map: DevSlice,
    pub(crate) vocab_map: Vec<i32>,
    pub(crate) d_ones_post: DevSlice,
}

/// Compact scratch & 1-layer QSA KV cache owned by [`Qwen4MtpRunner`].
pub(crate) struct MtpScratch {
    pub(crate) kv: QsaLayerKvBuffers,
    pub(crate) d_page_table: DeviceBuffer,
    pub(crate) d_x_hc: DeviceBuffer,
    pub(crate) d_embed: DeviceBuffer,
    pub(crate) d_embed_norm: DeviceBuffer,
    pub(crate) d_fc_embed_out: DeviceBuffer,
    pub(crate) d_hc_norm8k: DeviceBuffer,
    pub(crate) d_last_target_hc: DeviceBuffer,
    pub(crate) d_batch_meta: DeviceBuffer,
    pub(crate) d_batch_routed_pack: DeviceBuffer,
    pub(crate) h_batch_routed_pack: PinnedHostBuffer,
    pub(crate) d_logits_f16: DeviceBuffer,
    pub(crate) d_argmax_vals: DeviceBuffer,
    pub(crate) d_argmax_idxs: DeviceBuffer,
    pub(crate) d_argmax_out: DeviceBuffer,
    pub(crate) h_argmax_out: PinnedHostBuffer,
    pub(crate) d_topk_vals: DeviceBuffer,
    pub(crate) d_topk_ids: DeviceBuffer,
    pub(crate) h_topk_vals: PinnedHostBuffer,
    pub(crate) h_topk_ids: PinnedHostBuffer,
    pub(crate) h_embed_stage: PinnedHostBuffer,
}

fn upload_raw_buf(
    ctx: &L0Context,
    list: &mut ImmediateList,
    dst: &mut DeviceBuffer,
    bytes: &[u8],
) -> Result<(), EngineError> {
    let mut stage = PinnedHostBuffer::alloc_aligned(ctx, bytes.len())?;
    stage.write_bytes(bytes)?;
    list.copy_h2d(dst, &stage, bytes.len(), None, &[])?;
    list.synchronize()?;
    Ok(())
}

/// Loads Qwen4 Native MTP (`mtp.*`) weights directly from `mtp_dir` into `ctx`
/// (sharing Target's `L0Context` & embeddings, pruning `lm_head` from `target_dir`).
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
            "{} does not contain Qwen4 Native MTP (mtp.*) weights",
            mtp_dir.display()
        )));
    }
    let full_vocab = target_cfg.vocab_size as usize;
    let mtp_manifest = load_qwen4_mtp_manifest_and_vocab(
        mtp_dir,
        target_dir,
        full_vocab,
        DEFAULT_MTP_PRUNED_VOCAB,
        DEFAULT_MTP_CJK_RATIO,
    )?;
    let (cfg, fp8_block, vocab_map_u32) = (
        mtp_manifest.config,
        mtp_manifest.fp8_block,
        mtp_manifest.vocab_map,
    );
    let active_vocab = if vocab_map_u32.is_empty() {
        full_vocab
    } else {
        vocab_map_u32.len()
    };
    cfg.validate()?;
    if cfg.hidden_size != target_cfg.hidden_size {
        return Err(EngineError::Runtime(format!(
            "Qwen4 MTP hidden_size {} != Target hidden_size {}",
            cfg.hidden_size, target_cfg.hidden_size
        )));
    }
    if cfg.hc_count != 4 {
        return Err(EngineError::Runtime(format!(
            "Qwen4 MTP requires hc_count=4 (got {})",
            cfg.hc_count
        )));
    }

    let loader = SafetensorsLoader::open(mtp_dir)?;
    let hidden = cfg.hidden_size as usize;
    let num_experts = cfg.num_experts as usize;
    let moe_inter = cfg.moe_intermediate_size as usize;

    // Load & pack all 31 MTP tensors (parallelized across 256 experts via rayon).
    let pre_emb_v = load_norm_f32(&loader, "mtp.pre_fc_norm_embedding.weight", true)?;
    let pre_hid_v = load_norm_f32(&loader, "mtp.pre_fc_norm_hidden.weight", true)?;
    let fc_emb = load_linear(
        &loader,
        "mtp.fc_embedding",
        TensorDType::W4A16G128,
        fp8_block,
    )?;
    let fc_hid = load_linear(&loader, "mtp.fc_hidden", TensorDType::W4A16G128, fp8_block)?;

    let attn_norm_v = load_norm_f32(
        &loader,
        "mtp.layers.0.attn_hyper_connection.hc_norm.weight",
        true,
    )?;
    let mlp_norm_v = load_norm_f32(
        &loader,
        "mtp.layers.0.mlp_hyper_connection.hc_norm.weight",
        true,
    )?;
    let final_norm_v = load_norm_f32(&loader, "mtp.hyper_connection_mixer.hc_norm.weight", true)?;

    let attn_hc_p = load_dynamic_hc(&loader, "mtp.layers.0.attn_hyper_connection", false, true)?;
    let mlp_hc_p = load_dynamic_hc(&loader, "mtp.layers.0.mlp_hyper_connection", false, true)?;
    let final_hc_p = load_dynamic_hc(&loader, "mtp.hyper_connection_mixer", false, false)?;

    let (q_only, gate_p) = load_deinterleaved_q_gate(
        &loader,
        "mtp.layers.0.self_attn.q_proj",
        cfg.num_attention_heads as usize,
        cfg.head_dim as usize,
        TensorDType::W4A16G128,
        fp8_block,
    )?;
    let k_p = load_linear(
        &loader,
        "mtp.layers.0.self_attn.k_proj",
        TensorDType::W4A16G128,
        fp8_block,
    )?;
    let v_p = load_linear(
        &loader,
        "mtp.layers.0.self_attn.v_proj",
        TensorDType::W4A16G128,
        fp8_block,
    )?;
    let qkv_p = concat_packed_linears(&[q_only, k_p, v_p])?;
    let qsa_gate_concat = gate_p.dtype() == qkv_p.dtype();

    let q_norm_v = loader
        .has("mtp.layers.0.self_attn.q_norm.weight")
        .then(|| load_norm_f32(&loader, "mtp.layers.0.self_attn.q_norm.weight", true))
        .transpose()?;
    let k_norm_v = loader
        .has("mtp.layers.0.self_attn.k_norm.weight")
        .then(|| load_norm_f32(&loader, "mtp.layers.0.self_attn.k_norm.weight", true))
        .transpose()?;
    let o_p = load_linear(
        &loader,
        "mtp.layers.0.self_attn.o_proj",
        TensorDType::W4A16G128,
        fp8_block,
    )?;

    let has_shared = loader.has("mtp.layers.0.mlp.shared_expert.gate_proj.weight");
    let shared_gu = has_shared
        .then(|| {
            load_fused_gate_up(
                &loader,
                "mtp.layers.0.mlp.shared_expert.gate_proj",
                "mtp.layers.0.mlp.shared_expert.up_proj",
                TensorDType::W4A16G128,
                fp8_block,
            )
        })
        .transpose()?;
    let shared_dn = has_shared
        .then(|| {
            load_linear(
                &loader,
                "mtp.layers.0.mlp.shared_expert.down_proj",
                TensorDType::W4A16G128,
                fp8_block,
            )
        })
        .transpose()?;
    let shared_gate = (has_shared && loader.has("mtp.layers.0.mlp.shared_expert_gate.weight"))
        .then(|| load_tensor_f16_bytes(&loader, "mtp.layers.0.mlp.shared_expert_gate.weight"))
        .transpose()?
        .map(|(_, b)| b);

    let (_, router_w_bytes) = load_tensor_f16_bytes(&loader, "mtp.layers.0.mlp.gate.weight")?;
    let router_bias_v = loader
        .has("mtp.layers.0.mlp.gate.e_score_correction_bias")
        .then(|| loader.load_f32("mtp.layers.0.mlp.gate.e_score_correction_bias"))
        .transpose()?
        .map(|(_, v)| v);

    let (gu_bank, dn_bank) = load_moe_experts_layer(
        &loader,
        "mtp.layers.",
        0,
        num_experts,
        moe_inter,
        hidden,
        MoeQuantMode::W3GuW4Dn,
        fp8_block,
    )?;
    let gu_fmt = dtype_to_moe_fmt(gu_bank.dtype())?;
    let dn_fmt = dtype_to_moe_fmt(dn_bank.dtype())?;

    let lm_dir = if mtp_dir.join("model.safetensors.index.json").is_file()
        || loader.has("lm_head.weight")
        || loader.has("lm_head.qweight")
    {
        mtp_dir
    } else {
        target_dir
    };
    let lm_row_ids: Vec<u32> = if vocab_map_u32.is_empty() {
        (0..active_vocab as u32).collect()
    } else {
        vocab_map_u32.clone()
    };
    let (lm_qw, lm_sc) = extract_pruned_lm_head_from_hf(lm_dir, &lm_row_ids, fp8_block)?;

    // Pass 1: reserve single DeviceArena
    let mut arena = DeviceArena::new();
    let a_pre_emb = arena.reserve(pre_emb_v.len() * 4)?;
    let a_pre_hid = arena.reserve(pre_hid_v.len() * 4)?;
    let a_fc_emb_w = arena.reserve(fc_emb.qweight_bytes().len())?;
    let a_fc_emb_s = arena.reserve(fc_emb.scale_bytes().len())?;
    let a_fc_hid_w = arena.reserve(fc_hid.qweight_bytes().len())?;
    let a_fc_hid_s = arena.reserve(fc_hid.scale_bytes().len())?;
    let a_attn_norm = arena.reserve(attn_norm_v.len() * 4)?;
    let a_mlp_norm = arena.reserve(mlp_norm_v.len() * 4)?;
    let a_final_norm = arena.reserve(final_norm_v.len() * 4)?;

    let dhc_meta = |p: &xedeek_hf::DynamicHcPacked| HfDynamicHcMeta {
        dtype: p.dtype,
        lowrank: p.lowrank,
        up_k_pad: p.up_k_pad,
        has_inject: p.inject_f16.is_some(),
    };
    let attn_dhc_a = reserve_dhc(&mut arena, dhc_meta(&attn_hc_p), hidden)?;
    let mlp_dhc_a = reserve_dhc(&mut arena, dhc_meta(&mlp_hc_p), hidden)?;
    let final_dhc_a = reserve_dhc(&mut arena, dhc_meta(&final_hc_p), hidden)?;

    let qkv_w_bytes = qkv_p.qweight_bytes().len();
    let qkv_s_bytes = qkv_p.scale_bytes().len();
    let (a_qkv_w, a_qkv_s, a_gate_w, a_gate_s) = if qsa_gate_concat {
        (
            arena.reserve(qkv_w_bytes + gate_p.qweight_bytes().len())?,
            arena.reserve(qkv_s_bytes + gate_p.scale_bytes().len())?,
            None,
            None,
        )
    } else {
        (
            arena.reserve(qkv_w_bytes)?,
            arena.reserve(qkv_s_bytes)?,
            Some(arena.reserve(gate_p.qweight_bytes().len())?),
            Some(arena.reserve(gate_p.scale_bytes().len())?),
        )
    };
    let a_q_norm = q_norm_v
        .as_ref()
        .map(|v| arena.reserve(v.len() * 4))
        .transpose()?;
    let a_k_norm = k_norm_v
        .as_ref()
        .map(|v| arena.reserve(v.len() * 4))
        .transpose()?;
    let a_o_w = arena.reserve(o_p.qweight_bytes().len())?;
    let a_o_s = arena.reserve(o_p.scale_bytes().len())?;

    let a_sh_gu_w = shared_gu
        .as_ref()
        .map(|p| arena.reserve(p.qweight_bytes().len()))
        .transpose()?;
    let a_sh_gu_s = shared_gu
        .as_ref()
        .map(|p| arena.reserve(p.scale_bytes().len()))
        .transpose()?;
    let a_sh_dn_w = shared_dn
        .as_ref()
        .map(|p| arena.reserve(p.qweight_bytes().len()))
        .transpose()?;
    let a_sh_dn_s = shared_dn
        .as_ref()
        .map(|p| arena.reserve(p.scale_bytes().len()))
        .transpose()?;
    let a_sh_gate = shared_gate
        .as_ref()
        .map(|b| arena.reserve(b.len()))
        .transpose()?;

    let a_router_w = arena.reserve(router_w_bytes.len())?;
    let a_router_bias = router_bias_v
        .as_ref()
        .map(|v| arena.reserve(v.len() * 4))
        .transpose()?;
    let offload_experts = should_offload_qwen4_mtp_experts(target_cfg);
    let a_hot_experts = if offload_experts {
        None
    } else {
        Some((
            arena.reserve(gu_bank.qweight_bytes().len())?,
            arena.reserve(gu_bank.scale_bytes().len())?,
            arena.reserve(dn_bank.qweight_bytes().len())?,
            arena.reserve(dn_bank.scale_bytes().len())?,
            arena.reserve(num_experts * 2)?,
        ))
    };
    let a_lm_w = arena.reserve(lm_qw.len() * 4)?;
    let a_lm_s = arena.reserve(lm_sc.len() * 2)?;
    let a_vmap = (!vocab_map_u32.is_empty())
        .then(|| arena.reserve(vocab_map_u32.len() * 4))
        .transpose()?;
    let a_ones_post = arena.reserve(MTP_MAX_M * 4 * 4)?;

    arena.materialize(ctx)?;

    // Pass 2: upload all tensors via staging ring
    let (
        pre_fc_norm_embed,
        pre_fc_norm_hidden,
        fc_embed_w,
        fc_embed_s,
        fc_hidden_w,
        fc_hidden_s,
        attn_dhc,
        mlp_dhc,
        final_dhc,
        qkv_w,
        qkv_s,
        gate_w,
        gate_s,
        q_norm,
        k_norm,
        o_w,
        o_s,
        shared_gu_w,
        shared_gu_s,
        shared_dn_w,
        shared_dn_s,
        shared_gate_w,
        router_w,
        router_bias,
        gpu_experts,
        lm_head_w,
        lm_head_s,
        d_vocab_map,
        vocab_map,
        d_ones_post,
    ) = with_upload_ring(ctx, list, |ring, list| {
        let pre_fc_norm_embed = DevSlice::from_alloc(&arena, a_pre_emb)?;
        let pre_fc_norm_hidden = DevSlice::from_alloc(&arena, a_pre_hid)?;
        upload_f32_arena(&mut arena, list, ring, pre_fc_norm_embed, &pre_emb_v)?;
        upload_f32_arena(&mut arena, list, ring, pre_fc_norm_hidden, &pre_hid_v)?;

        let fc_embed_w = DevSlice::from_alloc(&arena, a_fc_emb_w)?;
        let fc_embed_s = DevSlice::from_alloc(&arena, a_fc_emb_s)?;
        let fc_hidden_w = DevSlice::from_alloc(&arena, a_fc_hid_w)?;
        let fc_hidden_s = DevSlice::from_alloc(&arena, a_fc_hid_s)?;
        upload_bytes_arena(&mut arena, list, ring, fc_embed_w, fc_emb.qweight_bytes())?;
        upload_bytes_arena(&mut arena, list, ring, fc_embed_s, fc_emb.scale_bytes())?;
        upload_bytes_arena(&mut arena, list, ring, fc_hidden_w, fc_hid.qweight_bytes())?;
        upload_bytes_arena(&mut arena, list, ring, fc_hidden_s, fc_hid.scale_bytes())?;

        let attn_norm = DevSlice::from_alloc(&arena, a_attn_norm)?;
        let mlp_norm = DevSlice::from_alloc(&arena, a_mlp_norm)?;
        let final_norm = DevSlice::from_alloc(&arena, a_final_norm)?;
        upload_f32_arena(&mut arena, list, ring, attn_norm, &attn_norm_v)?;
        upload_f32_arena(&mut arena, list, ring, mlp_norm, &mlp_norm_v)?;
        upload_f32_arena(&mut arena, list, ring, final_norm, &final_norm_v)?;

        let attn_dhc = upload_dhc(
            &mut arena,
            list,
            ring,
            &attn_hc_p,
            &attn_dhc_a,
            attn_norm,
            hidden,
        )?;
        let mlp_dhc = upload_dhc(
            &mut arena, list, ring, &mlp_hc_p, &mlp_dhc_a, mlp_norm, hidden,
        )?;
        let final_dhc = upload_dhc(
            &mut arena,
            list,
            ring,
            &final_hc_p,
            &final_dhc_a,
            final_norm,
            hidden,
        )?;

        let qkv_w = DevSlice::from_alloc(&arena, a_qkv_w)?;
        let qkv_s = DevSlice::from_alloc(&arena, a_qkv_s)?;
        upload_bytes_arena(&mut arena, list, ring, qkv_w, qkv_p.qweight_bytes())?;
        upload_bytes_arena(&mut arena, list, ring, qkv_s, qkv_p.scale_bytes())?;
        let (gate_w, gate_s) = if qsa_gate_concat {
            (
                qkv_w.offset_bytes(qkv_w_bytes),
                qkv_s.offset_bytes(qkv_s_bytes),
            )
        } else {
            let gw = DevSlice::from_alloc(
                &arena,
                a_gate_w.ok_or_else(|| EngineError::Runtime("missing MTP gate_w alloc".into()))?,
            )?;
            let gs = DevSlice::from_alloc(
                &arena,
                a_gate_s.ok_or_else(|| EngineError::Runtime("missing MTP gate_s alloc".into()))?,
            )?;
            (gw, gs)
        };
        upload_bytes_arena(&mut arena, list, ring, gate_w, gate_p.qweight_bytes())?;
        upload_bytes_arena(&mut arena, list, ring, gate_s, gate_p.scale_bytes())?;

        let q_norm = match (a_q_norm, q_norm_v.as_deref()) {
            (Some(a), Some(v)) => {
                let s = DevSlice::from_alloc(&arena, a)?;
                upload_f32_arena(&mut arena, list, ring, s, v)?;
                s
            }
            _ => DevSlice::null(),
        };
        let k_norm = match (a_k_norm, k_norm_v.as_deref()) {
            (Some(a), Some(v)) => {
                let s = DevSlice::from_alloc(&arena, a)?;
                upload_f32_arena(&mut arena, list, ring, s, v)?;
                s
            }
            _ => DevSlice::null(),
        };
        let o_w = DevSlice::from_alloc(&arena, a_o_w)?;
        let o_s = DevSlice::from_alloc(&arena, a_o_s)?;
        upload_bytes_arena(&mut arena, list, ring, o_w, o_p.qweight_bytes())?;
        upload_bytes_arena(&mut arena, list, ring, o_s, o_p.scale_bytes())?;

        let (shared_gu_w, shared_gu_s, shared_dn_w, shared_dn_s, shared_gate_w) =
            if let (Some(gu), Some(dn)) = (shared_gu.as_ref(), shared_dn.as_ref()) {
                let guw = DevSlice::from_alloc(
                    &arena,
                    a_sh_gu_w.ok_or_else(|| EngineError::Runtime("missing MTP sh_gu_w".into()))?,
                )?;
                let gus = DevSlice::from_alloc(
                    &arena,
                    a_sh_gu_s.ok_or_else(|| EngineError::Runtime("missing MTP sh_gu_s".into()))?,
                )?;
                let dnw = DevSlice::from_alloc(
                    &arena,
                    a_sh_dn_w.ok_or_else(|| EngineError::Runtime("missing MTP sh_dn_w".into()))?,
                )?;
                let dns = DevSlice::from_alloc(
                    &arena,
                    a_sh_dn_s.ok_or_else(|| EngineError::Runtime("missing MTP sh_dn_s".into()))?,
                )?;
                upload_bytes_arena(&mut arena, list, ring, guw, gu.qweight_bytes())?;
                upload_bytes_arena(&mut arena, list, ring, gus, gu.scale_bytes())?;
                upload_bytes_arena(&mut arena, list, ring, dnw, dn.qweight_bytes())?;
                upload_bytes_arena(&mut arena, list, ring, dns, dn.scale_bytes())?;
                let sg = match (a_sh_gate, shared_gate.as_deref()) {
                    (Some(a), Some(b)) => {
                        let s = DevSlice::from_alloc(&arena, a)?;
                        upload_bytes_arena(&mut arena, list, ring, s, b)?;
                        s
                    }
                    _ => DevSlice::null(),
                };
                (guw, gus, dnw, dns, sg)
            } else {
                (
                    DevSlice::null(),
                    DevSlice::null(),
                    DevSlice::null(),
                    DevSlice::null(),
                    DevSlice::null(),
                )
            };

        let router_w = DevSlice::from_alloc(&arena, a_router_w)?;
        upload_bytes_arena(&mut arena, list, ring, router_w, &router_w_bytes)?;
        let router_bias = match (a_router_bias, router_bias_v.as_deref()) {
            (Some(a), Some(v)) => {
                let s = DevSlice::from_alloc(&arena, a)?;
                upload_f32_arena(&mut arena, list, ring, s, v)?;
                s
            }
            _ => DevSlice::null(),
        };

        let gpu_experts = if let Some((a_gu_qw, a_gu_sc, a_dn_qw, a_dn_sc, a_slot_tbl)) =
            a_hot_experts
        {
            let hot_gu_qw = DevSlice::from_alloc(&arena, a_gu_qw)?;
            let hot_gu_sc = DevSlice::from_alloc(&arena, a_gu_sc)?;
            let hot_dn_qw = DevSlice::from_alloc(&arena, a_dn_qw)?;
            let hot_dn_sc = DevSlice::from_alloc(&arena, a_dn_sc)?;
            let d_slot_table = DevSlice::from_alloc(&arena, a_slot_tbl)?;
            upload_bytes_arena(&mut arena, list, ring, hot_gu_qw, gu_bank.qweight_bytes())?;
            upload_bytes_arena(&mut arena, list, ring, hot_gu_sc, gu_bank.scale_bytes())?;
            upload_bytes_arena(&mut arena, list, ring, hot_dn_qw, dn_bank.qweight_bytes())?;
            upload_bytes_arena(&mut arena, list, ring, hot_dn_sc, dn_bank.scale_bytes())?;
            let slot_bytes: Vec<u8> = (0..num_experts as i16).flat_map(i16::to_le_bytes).collect();
            upload_bytes_arena(&mut arena, list, ring, d_slot_table, &slot_bytes)?;
            Some((hot_gu_qw, hot_gu_sc, hot_dn_qw, hot_dn_sc, d_slot_table))
        } else {
            None
        };

        let lm_head_w = DevSlice::from_alloc(&arena, a_lm_w)?;
        let lm_head_s = DevSlice::from_alloc(&arena, a_lm_s)?;
        upload_bytes_arena(&mut arena, list, ring, lm_head_w, cast_slice(&lm_qw))?;
        upload_bytes_arena(&mut arena, list, ring, lm_head_s, cast_slice(&lm_sc))?;

        let (d_vocab_map, vocab_map) = if let Some(av) = a_vmap {
            let dst = DevSlice::from_alloc(&arena, av)?;
            upload_bytes_arena(&mut arena, list, ring, dst, cast_slice(&vocab_map_u32))?;
            let host_map: Vec<i32> = vocab_map_u32.iter().map(|&id| id as i32).collect();
            (dst, host_map)
        } else {
            (DevSlice::null(), Vec::new())
        };

        let d_ones_post = DevSlice::from_alloc(&arena, a_ones_post)?;
        let ones_v = vec![1.0f32; MTP_MAX_M * 4];
        upload_f32_arena(&mut arena, list, ring, d_ones_post, &ones_v)?;

        Ok((
            pre_fc_norm_embed,
            pre_fc_norm_hidden,
            fc_embed_w,
            fc_embed_s,
            fc_hidden_w,
            fc_hidden_s,
            attn_dhc,
            mlp_dhc,
            final_dhc,
            qkv_w,
            qkv_s,
            gate_w,
            gate_s,
            q_norm,
            k_norm,
            o_w,
            o_s,
            shared_gu_w,
            shared_gu_s,
            shared_dn_w,
            shared_dn_s,
            shared_gate_w,
            router_w,
            router_bias,
            gpu_experts,
            lm_head_w,
            lm_head_s,
            d_vocab_map,
            vocab_map,
            d_ones_post,
        ))
    })?;

    let experts =
        if let Some((hot_gu_qw, hot_gu_sc, hot_dn_qw, hot_dn_sc, d_slot_table)) = gpu_experts {
            MtpRoutedExperts::GpuResident {
                hot_gu_qw,
                hot_gu_sc,
                hot_dn_qw,
                hot_dn_sc,
                d_slot_table,
            }
        } else {
            let (gu_qw, gu_sc, gu_qw_per_e, gu_sc_per_e) = take_bank_u32_u16(gu_bank)?;
            let (dn_qw, dn_sc, dn_qw_per_e, dn_sc_per_e) = take_bank_u32_u16(dn_bank)?;
            MtpRoutedExperts::HostCpu {
                gu_qw,
                gu_sc,
                dn_qw,
                dn_sc,
                gu_qw_per_e,
                gu_sc_per_e,
                dn_qw_per_e,
                dn_sc_per_e,
            }
        };

    let weight_vram_bytes = arena.total_reserved_bytes() as u64;

    let mtp_max_ctx = effective_mtp_kv_ctx(max_ctx);
    let kv_layout = KvPageLayout::plan_with_layers(&cfg, 1, mtp_max_ctx, KvQuantMode::Q8_0)?;
    let kv = QsaLayerKvBuffers {
        k_pages: DeviceBuffer::alloc_aligned(ctx, kv_layout.data_bytes_per_layer)?,
        v_pages: DeviceBuffer::alloc_aligned(ctx, kv_layout.data_bytes_per_layer)?,
        k_scales: DeviceBuffer::alloc_aligned(ctx, kv_layout.scale_elems_per_layer * 2)?,
        v_scales: DeviceBuffer::alloc_aligned(ctx, kv_layout.scale_elems_per_layer * 2)?,
    };
    let mut d_page_table = DeviceBuffer::alloc_aligned(ctx, kv_layout.page_table_bytes)?;
    let pt_bytes: Vec<u8> = (0..kv_layout.max_pages as i32)
        .flat_map(i32::to_le_bytes)
        .collect();
    upload_raw_buf(ctx, list, &mut d_page_table, &pt_bytes)?;

    let d_x_hc = DeviceBuffer::alloc_aligned(ctx, MTP_MAX_M * 4 * hidden * 2)?;
    let d_embed = DeviceBuffer::alloc_aligned(ctx, MTP_MAX_M * hidden * 2)?;
    let d_embed_norm = DeviceBuffer::alloc_aligned(ctx, MTP_MAX_M * hidden * 2)?;
    let d_fc_embed_out = DeviceBuffer::alloc_aligned(ctx, MTP_MAX_M * hidden * 2)?;
    let d_hc_norm8k = DeviceBuffer::alloc_aligned(ctx, MTP_MAX_M * 4 * hidden * 2)?;
    let d_last_target_hc = DeviceBuffer::alloc_aligned(ctx, 4 * hidden * 2)?;
    let d_batch_meta = DeviceBuffer::alloc_aligned(ctx, DEV_HOT_META_SIZE_BYTES)?;
    let d_batch_routed_pack = DeviceBuffer::alloc_aligned(ctx, SIZEOF_BATCH_ROUTED_PACK)?;
    let h_batch_routed_pack = PinnedHostBuffer::alloc_aligned(ctx, SIZEOF_BATCH_ROUTED_PACK)?;
    let d_logits_f16 = DeviceBuffer::alloc_aligned(ctx, active_vocab * 2)?;
    let d_argmax_vals = DeviceBuffer::alloc_aligned(ctx, 32 * 4)?;
    let d_argmax_idxs = DeviceBuffer::alloc_aligned(ctx, 32 * 4)?;
    let d_argmax_out = DeviceBuffer::alloc_aligned(ctx, 64)?;
    let h_argmax_out = PinnedHostBuffer::alloc_aligned(ctx, 64)?;
    let d_topk_vals = DeviceBuffer::alloc_aligned(ctx, GPU_VERIFY_TOPK * 4)?;
    let d_topk_ids = DeviceBuffer::alloc_aligned(ctx, GPU_VERIFY_TOPK * 4)?;
    let h_topk_vals = PinnedHostBuffer::alloc_aligned(ctx, GPU_VERIFY_TOPK * 4)?;
    let h_topk_ids = PinnedHostBuffer::alloc_aligned(ctx, GPU_VERIFY_TOPK * 4)?;
    let h_embed_stage = PinnedHostBuffer::alloc_aligned(ctx, MTP_MAX_M * hidden * 2)?;

    let scratch_vram_bytes = (kv_layout.total_vram_bytes
        + d_x_hc.len()
        + d_embed.len()
        + d_embed_norm.len()
        + d_fc_embed_out.len()
        + d_hc_norm8k.len()
        + d_last_target_hc.len()
        + d_batch_meta.len()
        + d_batch_routed_pack.len()
        + d_logits_f16.len()
        + d_argmax_vals.len()
        + d_argmax_idxs.len()
        + d_argmax_out.len()
        + d_topk_vals.len()
        + d_topk_ids.len()) as u64;
    let total_vram_bytes = weight_vram_bytes + scratch_vram_bytes;

    Ok((
        cfg,
        MtpDeviceWeights {
            _weight_arena: arena,
            pre_fc_norm_embed,
            pre_fc_norm_hidden,
            fc_embed_w,
            fc_embed_s,
            fc_hidden_w,
            fc_hidden_s,
            attn_dhc,
            mlp_dhc,
            final_dhc,
            qkv_w,
            qkv_s,
            gate_w,
            gate_s,
            qsa_gate_concat,
            q_norm,
            k_norm,
            o_w,
            o_s,
            shared_gu_w,
            shared_gu_s,
            shared_dn_w,
            shared_dn_s,
            shared_gate_w,
            router_w,
            router_bias,
            experts,
            gu_fmt,
            dn_fmt,
            lm_head_w,
            lm_head_s,
            d_vocab_map,
            vocab_map,
            d_ones_post,
        },
        MtpScratch {
            kv,
            d_page_table,
            d_x_hc,
            d_embed,
            d_embed_norm,
            d_fc_embed_out,
            d_hc_norm8k,
            d_last_target_hc,
            d_batch_meta,
            d_batch_routed_pack,
            h_batch_routed_pack,
            d_logits_f16,
            d_argmax_vals,
            d_argmax_idxs,
            d_argmax_out,
            h_argmax_out,
            d_topk_vals,
            d_topk_ids,
            h_topk_vals,
            h_topk_ids,
            h_embed_stage,
        },
        kv_layout.max_tokens,
        total_vram_bytes,
    ))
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
        let layout = KvPageLayout::plan_with_layers(
            &cfg,
            1,
            effective_mtp_kv_ctx(1_048_576),
            KvQuantMode::Q8_0,
        )
        .expect("plan 1L MTP KV layout at 1M target ctx");
        assert_eq!(layout.max_tokens, MTP_MAX_LOCAL_KV_CTX);
        // Fits comfortably inside `estimate_qwen4_mtp_vram`'s 32 MiB DHC+KV+scratch reserve (~17 MiB).
        assert!(layout.total_vram_bytes < 20 * 1024 * 1024);
    }
}
