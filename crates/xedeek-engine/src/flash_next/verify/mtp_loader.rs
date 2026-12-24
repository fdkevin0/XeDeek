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
    load_tensor_f16_bytes, should_offload_qwen4_mtp_experts, DynamicHcPacked, MoeQuantMode,
    PackedExpertBank, SafetensorsLoader,
};
use xedeek_l0::{DeviceArena, DeviceBuffer, ImmediateList, L0Context, PinnedHostBuffer};

use crate::arena_upload::run_two_pass;
use crate::causal_target::{tensor_dtype_cpu_moe_fmt, with_upload_ring, Nvfp4ColdExpertView};
use crate::dflash2::loader::{DFLASH2_TOPK, DFLASH2_TOPK_BLOCKS};
use crate::flash_next::loader::ple::upload_dhc_packed_pass;
use crate::flash_next::model_types::{DevSlice, DynamicHcDeviceWeights, QsaLayerKvBuffers};
use crate::flash_next::moe_exec::ColdExpertSource;
use crate::flash_next::moe_packs::{
    DEV_HOT_META_SIZE_BYTES, GPU_VERIFY_TOPK, SIZEOF_BATCH_ROUTED_PACK,
};
use crate::flash_next::prep::budget::MAX_VERIFY_M;
use crate::flash_next::prep::kv_paged::KvPageLayout;
use crate::linear_dispatch::{LinearWeight, WeightQuant};
use crate::EngineError;

/// Maximum tokens processed per single MTP chunk (`== MAX_VERIFY_M = 8`).
pub(crate) const MTP_MAX_M: usize = MAX_VERIFY_M;
/// Upper bound on MTP's 1-layer local decode KV cache (`16,384` tokens = `~17 MiB` Q8_0 VRAM).
pub(crate) const MTP_MAX_LOCAL_KV_CTX: usize = 16_384;
const DEFAULT_MTP_PRUNED_VOCAB: usize = 32_768;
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
    /// `[hot_gu_qw, hot_gu_sc, hot_dn_qw, hot_dn_sc, d_slot_table]`.
    GpuResident([DevSlice; 5]),
    HostCpu {
        gu_qw: Vec<u32>,
        gu_sc: Vec<u16>,
        dn_qw: Vec<u32>,
        dn_sc: Vec<u16>,
        per_e: [usize; 4],
    },
}

impl MtpRoutedExperts {
    pub(crate) fn cpu_view(&self, eid: usize) -> Result<CpuExpertView<'_>, EngineError> {
        let Self::HostCpu {
            gu_qw,
            gu_sc,
            dn_qw,
            dn_sc,
            per_e: [gq, gs, dq, ds],
        } = self
        else {
            return Err(EngineError::Runtime("cpu_view on GPU MTP experts".into()));
        };
        Ok(CpuExpertView {
            gate_up_qw: &gu_qw[eid * gq..(eid + 1) * gq],
            gate_up_sc: &gu_sc[eid * gs..(eid + 1) * gs],
            down_qw: &dn_qw[eid * dq..(eid + 1) * dq],
            down_sc: &dn_sc[eid * ds..(eid + 1) * ds],
        })
    }
}

impl<'a> ColdExpertSource<'a> for &'a MtpRoutedExperts {
    fn cpu_view(&self, eid: usize) -> Result<CpuExpertView<'a>, EngineError> {
        MtpRoutedExperts::cpu_view(self, eid)
    }

    fn nvfp4_view(&self, _eid: usize) -> Result<Nvfp4ColdExpertView<'a>, EngineError> {
        Err(EngineError::Runtime("MTP CPU offload lacks NVFP4".into()))
    }
}

fn take_bank(bank: PackedExpertBank) -> Result<(Vec<u32>, Vec<u16>, usize, usize), EngineError> {
    match bank {
        PackedExpertBank::W4a16 {
            num_experts: n,
            qw,
            sc,
            ..
        }
        | PackedExpertBank::W4a16G32Asym {
            num_experts: n,
            qw,
            sc,
            ..
        }
        | PackedExpertBank::W3a16 {
            num_experts: n,
            qw,
            sc,
            ..
        } if n > 0 => {
            let q = qw.len() / n;
            let s = sc.len() / n;
            Ok((qw, sc, q, s))
        }
        PackedExpertBank::Nvfp4 { .. } => {
            Err(EngineError::Runtime("MTP CPU offload lacks NVFP4".into()))
        }
        _ => Err(EngineError::Runtime("MTP expert bank has 0 experts".into())),
    }
}

/// All GPU weights and host vocab map loaded directly from Qwen4 Native MTP HF weights.
pub(crate) struct MtpDeviceWeights {
    pub(crate) _weight_arena: DeviceArena,
    pub(crate) pre_fc_norm_embed: DevSlice,
    pub(crate) pre_fc_norm_hidden: DevSlice,
    pub(crate) fc_embed: LinearWeight,
    pub(crate) fc_hidden: LinearWeight,
    pub(crate) attn_dhc: DynamicHcDeviceWeights,
    pub(crate) mlp_dhc: DynamicHcDeviceWeights,
    pub(crate) final_dhc: DynamicHcDeviceWeights,
    pub(crate) qkv_w: DevSlice,
    pub(crate) qkv_s: DevSlice,
    pub(crate) gate: LinearWeight,
    pub(crate) qsa_gate_concat: bool,
    pub(crate) q_norm: DevSlice,
    pub(crate) k_norm: DevSlice,
    pub(crate) o_proj: LinearWeight,
    pub(crate) shared_gu: LinearWeight,
    pub(crate) shared_dn: LinearWeight,
    pub(crate) shared_gate_w: DevSlice,
    pub(crate) router_w: DevSlice,
    pub(crate) router_bias: DevSlice,
    pub(crate) experts: MtpRoutedExperts,
    pub(crate) gu_fmt: MoeWeightFormat,
    pub(crate) dn_fmt: MoeWeightFormat,
    pub(crate) lm_head: LinearWeight,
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
    pub(crate) d_argmax_out: DeviceBuffer,
    pub(crate) h_argmax_out: PinnedHostBuffer,
    pub(crate) d_topk_vals: DeviceBuffer,
    pub(crate) d_topk_ids: DeviceBuffer,
    pub(crate) d_topk16_scratch_vals: DeviceBuffer,
    pub(crate) d_topk16_scratch_ids: DeviceBuffer,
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
    let ctx_cap = effective_mtp_kv_ctx(max_ctx);
    let kv_l = KvPageLayout::plan_with_layers(cfg, 1, ctx_cap, KvQuantMode::Q8_0)?;
    let mut vram = kv_l.total_vram_bytes as u64;
    let mut dev = |n: usize| -> Result<DeviceBuffer, EngineError> {
        let b = DeviceBuffer::alloc_aligned(ctx, n)?;
        vram += b.len() as u64;
        Ok(b)
    };
    let pin = |n| PinnedHostBuffer::alloc_aligned(ctx, n);
    let buf = |n| DeviceBuffer::alloc_aligned(ctx, n);

    let kv = QsaLayerKvBuffers {
        k_pages: buf(kv_l.data_bytes_per_layer)?,
        v_pages: buf(kv_l.data_bytes_per_layer)?,
        k_scales: buf(kv_l.scale_elems_per_layer * 2)?,
        v_scales: buf(kv_l.scale_elems_per_layer * 2)?,
    };
    let mut d_page_table = buf(kv_l.page_table_bytes)?;
    let pt_b: Vec<u8> = (0..kv_l.max_pages as i32)
        .flat_map(i32::to_le_bytes)
        .collect();
    with_upload_ring(ctx, list, |r, l| {
        r.enqueue_device_buffer(l, &mut d_page_table, &pt_b)?;
        Ok(())
    })?;
    let m_h2 = MTP_MAX_M * h * 2;
    let s = MtpScratch {
        kv,
        d_page_table,
        d_x_hc: dev(4 * m_h2)?,
        d_embed: dev(m_h2)?,
        d_embed_norm: dev(m_h2)?,
        d_fc_embed_out: dev(m_h2)?,
        d_hc_norm8k: dev(4 * m_h2)?,
        d_last_target_hc: dev(4 * h * 2)?,
        d_batch_meta: dev(DEV_HOT_META_SIZE_BYTES)?,
        d_batch_routed_pack: dev(SIZEOF_BATCH_ROUTED_PACK)?,
        h_batch_routed_pack: pin(SIZEOF_BATCH_ROUTED_PACK)?,
        d_logits_f16: dev(vocab * 2)?,
        d_argmax_out: dev(64)?,
        h_argmax_out: pin(64)?,
        d_topk_vals: dev(GPU_VERIFY_TOPK * 4)?,
        d_topk_ids: dev(GPU_VERIFY_TOPK * 4)?,
        d_topk16_scratch_vals: dev(DFLASH2_TOPK_BLOCKS * DFLASH2_TOPK * 4)?,
        d_topk16_scratch_ids: dev(DFLASH2_TOPK_BLOCKS * DFLASH2_TOPK * 4)?,
        h_topk_vals: pin(GPU_VERIFY_TOPK * 4)?,
        h_topk_ids: pin(GPU_VERIFY_TOPK * 4)?,
        h_embed_stage: pin(m_h2)?,
    };
    Ok((s, kv_l.max_tokens, vram))
}

struct MtpHostWeights {
    norms: Vec<Vec<f32>>,
    dhc_p: Vec<DynamicHcPacked>,
    fc_emb: xedeek_hf::PackedLinear,
    fc_hid: xedeek_hf::PackedLinear,
    o_p: xedeek_hf::PackedLinear,
    qkv_p: xedeek_hf::PackedLinear,
    gate_p: xedeek_hf::PackedLinear,
    qsa_gate_concat: bool,
    q_norm_v: Option<Vec<f32>>,
    k_norm_v: Option<Vec<f32>>,
    sh_gu_p: Option<xedeek_hf::PackedLinear>,
    sh_dn_p: Option<xedeek_hf::PackedLinear>,
    sh_gate_b: Option<Vec<u8>>,
    router_w_b: Vec<u8>,
    router_bias_v: Option<Vec<f32>>,
    gu_bank: xedeek_hf::PackedExpertBank,
    dn_bank: xedeek_hf::PackedExpertBank,
    gu_fmt: MoeWeightFormat,
    dn_fmt: MoeWeightFormat,
    lm_qw: Vec<u32>,
    lm_sc: Vec<u16>,
}

struct MtpSharedAndRouterHost {
    sh_gu_p: Option<xedeek_hf::PackedLinear>,
    sh_dn_p: Option<xedeek_hf::PackedLinear>,
    sh_gate_b: Option<Vec<u8>>,
    router_w_b: Vec<u8>,
    router_bias_v: Option<Vec<f32>>,
}

fn load_mtp_shared_and_router(
    ld: &SafetensorsLoader,
    fp8: (usize, usize),
) -> Result<MtpSharedAndRouterHost, EngineError> {
    let has_sh = ld.has("mtp.layers.0.mlp.shared_expert.gate_proj.weight");
    let sh_gu_p = has_sh
        .then(|| {
            let g = "mtp.layers.0.mlp.shared_expert.gate_proj";
            let u = "mtp.layers.0.mlp.shared_expert.up_proj";
            load_fused_gate_up(ld, g, u, TensorDType::W4A16G128, fp8)
        })
        .transpose()?;
    let sh_dn_p = has_sh
        .then(|| {
            load_linear(
                ld,
                "mtp.layers.0.mlp.shared_expert.down_proj",
                TensorDType::W4A16G128,
                fp8,
            )
        })
        .transpose()?;
    let shg_k = "mtp.layers.0.mlp.shared_expert_gate.weight";
    let sh_gate_b = (has_sh && ld.has(shg_k))
        .then(|| load_tensor_f16_bytes(ld, shg_k))
        .transpose()?
        .map(|(_, b)| b);
    let (_, router_w_b) = load_tensor_f16_bytes(ld, "mtp.layers.0.mlp.gate.weight")?;
    let rb_k = "mtp.layers.0.mlp.gate.e_score_correction_bias";
    let router_bias_v = ld
        .has(rb_k)
        .then(|| ld.load_f32(rb_k))
        .transpose()?
        .map(|(_, v)| v);
    Ok(MtpSharedAndRouterHost {
        sh_gu_p,
        sh_dn_p,
        sh_gate_b,
        router_w_b,
        router_bias_v,
    })
}

fn load_mtp_host_weights(
    ld: &SafetensorsLoader,
    cfg: &ModelConfig,
    (mtp_dir, target_dir): (&Path, &Path),
    fp8: (usize, usize),
    (active_vocab, vmap_u32): (usize, &[u32]),
) -> Result<MtpHostWeights, EngineError> {
    let (h, num_e, moe_i) = (
        cfg.hidden_size as usize,
        cfg.num_experts as usize,
        cfg.moe_intermediate_size as usize,
    );
    let w4 = |n| load_linear(ld, n, TensorDType::W4A16G128, fp8);
    let opt_norm = |n| ld.has(n).then(|| load_norm_f32(ld, n, true)).transpose();

    let norms: Vec<Vec<f32>> = [
        "mtp.pre_fc_norm_embedding.weight",
        "mtp.pre_fc_norm_hidden.weight",
        "mtp.layers.0.attn_hyper_connection.hc_norm.weight",
        "mtp.layers.0.mlp_hyper_connection.hc_norm.weight",
        "mtp.hyper_connection_mixer.hc_norm.weight",
    ]
    .into_iter()
    .map(|n| load_norm_f32(ld, n, true))
    .collect::<Result<_, _>>()?;
    let dhc_p: Vec<DynamicHcPacked> = [
        ("mtp.layers.0.attn_hyper_connection", true),
        ("mtp.layers.0.mlp_hyper_connection", true),
        ("mtp.hyper_connection_mixer", false),
    ]
    .into_iter()
    .map(|(p, i)| load_dynamic_hc(ld, p, false, i))
    .collect::<Result<_, _>>()?;
    let (fc_emb, fc_hid, o_p) = (
        w4("mtp.fc_embedding")?,
        w4("mtp.fc_hidden")?,
        w4("mtp.layers.0.self_attn.o_proj")?,
    );
    let (nh, hd) = (cfg.num_attention_heads as usize, cfg.head_dim as usize);
    let qp = "mtp.layers.0.self_attn.q_proj";
    let (q_only, gate_p) = load_deinterleaved_q_gate(ld, qp, nh, hd, TensorDType::W4A16G128, fp8)?;
    let qkv_p = concat_packed_linears(&[
        q_only,
        w4("mtp.layers.0.self_attn.k_proj")?,
        w4("mtp.layers.0.self_attn.v_proj")?,
    ])?;
    let qsa_gate_concat = gate_p.dtype() == qkv_p.dtype();
    let q_norm_v = opt_norm("mtp.layers.0.self_attn.q_norm.weight")?;
    let k_norm_v = opt_norm("mtp.layers.0.self_attn.k_norm.weight")?;
    let sr = load_mtp_shared_and_router(ld, fp8)?;
    let (gu_bank, dn_bank) = load_moe_experts_layer(
        ld,
        "mtp.layers.",
        0,
        num_e,
        moe_i,
        h,
        MoeQuantMode::W3GuW4Dn,
        fp8,
    )?;
    let (gu_fmt, dn_fmt) = (
        tensor_dtype_cpu_moe_fmt(gu_bank.dtype())?,
        tensor_dtype_cpu_moe_fmt(dn_bank.dtype())?,
    );
    let has_lm = mtp_dir.join("model.safetensors.index.json").is_file()
        || ld.has("lm_head.weight")
        || ld.has("lm_head.qweight");
    let lm_rows: Vec<u32> = if vmap_u32.is_empty() {
        (0..active_vocab as u32).collect()
    } else {
        vmap_u32.to_vec()
    };
    let (lm_qw, lm_sc) =
        extract_pruned_lm_head_from_hf(if has_lm { mtp_dir } else { target_dir }, &lm_rows, fp8)?;
    Ok(MtpHostWeights {
        norms,
        dhc_p,
        fc_emb,
        fc_hid,
        o_p,
        qkv_p,
        gate_p,
        qsa_gate_concat,
        q_norm_v,
        k_norm_v,
        sh_gu_p: sr.sh_gu_p,
        sh_dn_p: sr.sh_dn_p,
        sh_gate_b: sr.sh_gate_b,
        router_w_b: sr.router_w_b,
        router_bias_v: sr.router_bias_v,
        gu_bank,
        dn_bank,
        gu_fmt,
        dn_fmt,
        lm_qw,
        lm_sc,
    })
}

struct MtpUploadedParts {
    pre_fc_norm_embed: DevSlice,
    pre_fc_norm_hidden: DevSlice,
    attn_dhc: DynamicHcDeviceWeights,
    mlp_dhc: DynamicHcDeviceWeights,
    final_dhc: DynamicHcDeviceWeights,
    fc_embed: LinearWeight,
    fc_hidden: LinearWeight,
    o_proj: LinearWeight,
    shared_gu: LinearWeight,
    shared_dn: LinearWeight,
    qkv_w: DevSlice,
    qkv_s: DevSlice,
    gate: LinearWeight,
    q_norm: DevSlice,
    k_norm: DevSlice,
    shared_gate_w: DevSlice,
    router_w: DevSlice,
    router_bias: DevSlice,
    gpu_exp: Option<[DevSlice; 5]>,
    lm_head: LinearWeight,
    d_ones_post: DevSlice,
    d_vocab_map: DevSlice,
}

fn build_mtp_device_weights(
    u: &MtpUploadedParts,
    hw: MtpHostWeights,
    arena: DeviceArena,
    vmap_u32: &[u32],
) -> Result<MtpDeviceWeights, EngineError> {
    let experts = if let Some(slices) = u.gpu_exp {
        MtpRoutedExperts::GpuResident(slices)
    } else {
        let (gu_qw, gu_sc, gq, gs) = take_bank(hw.gu_bank)?;
        let (dn_qw, dn_sc, dq, ds) = take_bank(hw.dn_bank)?;
        MtpRoutedExperts::HostCpu {
            gu_qw,
            gu_sc,
            dn_qw,
            dn_sc,
            per_e: [gq, gs, dq, ds],
        }
    };
    Ok(MtpDeviceWeights {
        pre_fc_norm_embed: u.pre_fc_norm_embed,
        pre_fc_norm_hidden: u.pre_fc_norm_hidden,
        fc_embed: u.fc_embed,
        fc_hidden: u.fc_hidden,
        attn_dhc: u.attn_dhc,
        mlp_dhc: u.mlp_dhc,
        final_dhc: u.final_dhc,
        qkv_w: u.qkv_w,
        qkv_s: u.qkv_s,
        gate: u.gate,
        qsa_gate_concat: hw.qsa_gate_concat,
        q_norm: u.q_norm,
        k_norm: u.k_norm,
        o_proj: u.o_proj,
        shared_gu: u.shared_gu,
        shared_dn: u.shared_dn,
        shared_gate_w: u.shared_gate_w,
        router_w: u.router_w,
        router_bias: u.router_bias,
        experts,
        gu_fmt: hw.gu_fmt,
        dn_fmt: hw.dn_fmt,
        lm_head: u.lm_head,
        d_vocab_map: u.d_vocab_map,
        vocab_map: vmap_u32.iter().map(|&id| id as i32).collect(),
        d_ones_post: u.d_ones_post,
        _weight_arena: arena,
    })
}

fn upload_mtp_device_weights(
    ctx: &L0Context,
    list: &mut ImmediateList,
    cfg: &ModelConfig,
    hw: MtpHostWeights,
    (gpu_experts, fp8, active_vocab): (bool, (usize, usize), usize),
    vmap_u32: &[u32],
) -> Result<(MtpDeviceWeights, u64), EngineError> {
    let (h, num_e) = (cfg.hidden_size as usize, cfg.num_experts as usize);
    let ones_post = [1.0f32; MTP_MAX_M * 4];
    let slot_bytes: Vec<u8> = (0..num_e as i16).flat_map(i16::to_le_bytes).collect();

    let tp = run_two_pass(ctx, list, DeviceArena::new(), None, fp8, |p| {
        let pre_fc_norm_embed = p.slice(&hw.norms[0])?;
        let pre_fc_norm_hidden = p.slice(&hw.norms[1])?;
        let n_attn = p.slice(&hw.norms[2])?;
        let n_mlp = p.slice(&hw.norms[3])?;
        let n_fin = p.slice(&hw.norms[4])?;
        let attn_dhc = upload_dhc_packed_pass(p, &hw.dhc_p[0], n_attn, h)?;
        let mlp_dhc = upload_dhc_packed_pass(p, &hw.dhc_p[1], n_mlp, h)?;
        let final_dhc = upload_dhc_packed_pass(p, &hw.dhc_p[2], n_fin, h)?;
        let (qkv_w, qkv_s, gate) = p.packed_concat(&hw.qkv_p, &hw.gate_p, hw.qsa_gate_concat)?;
        let gpu_exp = gpu_experts
            .then(|| {
                Ok::<_, EngineError>([
                    p.bytes(hw.gu_bank.qweight_bytes())?,
                    p.bytes(hw.gu_bank.scale_bytes())?,
                    p.bytes(hw.dn_bank.qweight_bytes())?,
                    p.bytes(hw.dn_bank.scale_bytes())?,
                    p.bytes(&slot_bytes)?,
                ])
            })
            .transpose()?;
        Ok(MtpUploadedParts {
            pre_fc_norm_embed,
            pre_fc_norm_hidden,
            attn_dhc,
            mlp_dhc,
            final_dhc,
            fc_embed: p.packed(&hw.fc_emb)?,
            fc_hidden: p.packed(&hw.fc_hid)?,
            o_proj: p.packed(&hw.o_p)?,
            shared_gu: p.opt_packed(hw.sh_gu_p.as_ref())?,
            shared_dn: p.opt_packed(hw.sh_dn_p.as_ref())?,
            qkv_w,
            qkv_s,
            gate,
            q_norm: p.opt_slice(hw.q_norm_v.as_deref())?,
            k_norm: p.opt_slice(hw.k_norm_v.as_deref())?,
            shared_gate_w: p.opt_slice(hw.sh_gate_b.as_deref())?,
            router_w: p.slice(&hw.router_w_b)?,
            router_bias: p.opt_slice(hw.router_bias_v.as_deref())?,
            gpu_exp,
            lm_head: p.raw_linear(
                WeightQuant::W4A16G128,
                active_vocab,
                h,
                cast_slice(&hw.lm_qw),
                cast_slice(&hw.lm_sc),
            )?,
            d_ones_post: p.slice(&ones_post)?,
            d_vocab_map: p.opt_slice((!vmap_u32.is_empty()).then_some(vmap_u32))?,
        })
    })?;
    let w_vram = tp.arena.total_reserved_bytes() as u64;
    let weights = build_mtp_device_weights(&tp.value, hw, tp.arena, vmap_u32)?;
    Ok((weights, w_vram))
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
    let hw = load_mtp_host_weights(
        &ld,
        &cfg,
        (mtp_dir, target_dir),
        fp8,
        (active_vocab, &vmap_u32),
    )?;
    let gpu_experts = !should_offload_qwen4_mtp_experts(target_cfg);
    let (weights, w_vram) = upload_mtp_device_weights(
        ctx,
        list,
        &cfg,
        hw,
        (gpu_experts, fp8, active_vocab),
        &vmap_u32,
    )?;
    let (scratch, kv_max, s_vram) = alloc_mtp_scratch(ctx, list, &cfg, active_vocab, max_ctx)?;
    Ok((cfg, weights, scratch, kv_max, w_vram + s_vram))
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
