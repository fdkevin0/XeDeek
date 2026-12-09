//! Direct HuggingFace Safetensors weight, 1-layer QSA KV cache, and scratch loader for [`Qwen4MtpRunner`].

use std::path::Path;

use bytemuck::{cast_slice, Pod};
use xedeek_core::quant::kv_q4::KvQuantMode;
use xedeek_core::{ModelConfig, TensorDType};
use xedeek_cpu_moe::{CpuExpertView, MoeWeightFormat};
use xedeek_hf::{
    concat_packed_linears, dir_has_embedded_mtp, extract_pruned_lm_head_from_hf,
    load_deinterleaved_q_gate, load_dynamic_hc, load_fused_gate_up, load_linear,
    load_moe_experts_layer, load_norm_f32, load_qwen4_mtp_manifest_and_vocab,
    load_tensor_f16_bytes, should_offload_qwen4_mtp_experts, DynamicHcPacked, HfDynamicHcMeta,
    MoeQuantMode, PackedExpertBank, PackedLinear, SafetensorsLoader,
};
use xedeek_l0::{
    ArenaAlloc, DeviceArena, DeviceBuffer, ImmediateList, L0Context, PinnedHostBuffer,
};

use crate::causal_target::{upload_bytes_arena, with_upload_ring};
use crate::flash_next::loader::experts::dtype_to_moe_fmt;
use crate::flash_next::loader::ple::{reserve_dhc, upload_dhc, DhcAllocs};
use crate::flash_next::model_types::{DevSlice, DynamicHcDeviceWeights, QsaLayerKvBuffers};
use crate::flash_next::moe_packs::{
    DEV_HOT_META_SIZE_BYTES, GPU_VERIFY_TOPK, SIZEOF_BATCH_ROUTED_PACK,
};
use crate::flash_next::prep::budget::MAX_VERIFY_M;
use crate::flash_next::prep::kv_paged::KvPageLayout;
use crate::lm_head::{upload_packed_linear_arena, LinearWeight, WeightQuant};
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

fn take_bank(bank: PackedExpertBank) -> Result<(Vec<u32>, Vec<u16>, usize, usize), EngineError> {
    match bank {
        PackedExpertBank::W4a16 {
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
    pub(crate) h_topk_vals: PinnedHostBuffer,
    pub(crate) h_topk_ids: PinnedHostBuffer,
    pub(crate) h_embed_stage: PinnedHostBuffer,
}

struct ArenaBatch<'a> {
    arena: DeviceArena,
    raw: Vec<(ArenaAlloc, &'a [u8])>,
    linears: Vec<(ArenaAlloc, ArenaAlloc, usize, usize, &'a PackedLinear)>,
    dhcs: Vec<(ArenaAlloc, DhcAllocs, &'a DynamicHcPacked)>,
}

impl<'a> ArenaBatch<'a> {
    fn new() -> Self {
        Self {
            arena: DeviceArena::new(),
            raw: Vec::new(),
            linears: Vec::new(),
            dhcs: Vec::new(),
        }
    }
    fn slice<T: Pod>(&mut self, data: &'a [T]) -> Result<ArenaAlloc, EngineError> {
        let bytes = cast_slice(data);
        let a = self.arena.reserve(bytes.len())?;
        self.raw.push((a, bytes));
        Ok(a)
    }
    fn opt_slice<T: Pod>(
        &mut self,
        data: Option<&'a [T]>,
    ) -> Result<Option<ArenaAlloc>, EngineError> {
        data.map(|d| self.slice(d)).transpose()
    }
    fn lin(&mut self, p: &'a PackedLinear) -> Result<usize, EngineError> {
        let aw = self.arena.reserve(p.qweight_bytes().len())?;
        let as_ = self.arena.reserve(p.scale_bytes().len())?;
        let idx = self.linears.len();
        self.linears.push((aw, as_, 0, 0, p));
        Ok(idx)
    }
    fn lin_concat(
        &mut self,
        qkv: &'a PackedLinear,
        gate: &'a PackedLinear,
        concat: bool,
    ) -> Result<(ArenaAlloc, ArenaAlloc, usize), EngineError> {
        if !concat {
            let aw = self.slice(qkv.qweight_bytes())?;
            let as_ = self.slice(qkv.scale_bytes())?;
            return Ok((aw, as_, self.lin(gate)?));
        }
        let qw_b = qkv.qweight_bytes().len();
        let qs_b = qkv.scale_bytes().len();
        let aw = self.arena.reserve(qw_b + gate.qweight_bytes().len())?;
        let as_ = self.arena.reserve(qs_b + gate.scale_bytes().len())?;
        self.raw.push((aw, qkv.qweight_bytes()));
        self.raw.push((as_, qkv.scale_bytes()));
        let idx = self.linears.len();
        self.linears.push((aw, as_, qw_b, qs_b, gate));
        Ok((aw, as_, idx))
    }
    fn dhc(&mut self, na: ArenaAlloc, p: &'a DynamicHcPacked, h: usize) -> Result<(), EngineError> {
        let meta = HfDynamicHcMeta {
            dtype: p.dtype,
            lowrank: p.lowrank,
            up_k_pad: p.up_k_pad,
            has_inject: p.inject_f16.is_some(),
        };
        let alloc = reserve_dhc(&mut self.arena, meta, h)?;
        self.dhcs.push((na, alloc, p));
        Ok(())
    }
    fn finish(
        mut self,
        ctx: &L0Context,
        list: &mut ImmediateList,
        h: usize,
    ) -> Result<(DeviceArena, Vec<LinearWeight>, Vec<DynamicHcDeviceWeights>), EngineError> {
        self.arena.materialize(ctx)?;
        let mut linears = Vec::with_capacity(self.linears.len());
        let mut dhcs = Vec::with_capacity(self.dhcs.len());
        with_upload_ring(ctx, list, |ring, list| {
            for (a, data) in self.raw {
                let dst = DevSlice::from_alloc(&self.arena, a)?;
                upload_bytes_arena(&mut self.arena, list, ring, dst, data)?;
            }
            for (aw, as_, ow, os, p) in self.linears {
                let w = DevSlice::from_alloc(&self.arena, aw)?.offset_bytes(ow);
                let s = DevSlice::from_alloc(&self.arena, as_)?.offset_bytes(os);
                linears.push(upload_packed_linear_arena(
                    &mut self.arena,
                    list,
                    ring,
                    p,
                    w,
                    s,
                )?);
            }
            for (na, alloc, p) in self.dhcs {
                let norm = DevSlice::from_alloc(&self.arena, na)?;
                dhcs.push(upload_dhc(&mut self.arena, list, ring, p, &alloc, norm, h)?);
            }
            Ok(())
        })?;
        Ok((self.arena, linears, dhcs))
    }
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
        h_topk_vals: pin(GPU_VERIFY_TOPK * 4)?,
        h_topk_ids: pin(GPU_VERIFY_TOPK * 4)?,
        h_embed_stage: pin(m_h2)?,
    };
    Ok((s, kv_l.max_tokens, vram))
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
    let (h, num_e, moe_i) = (
        cfg.hidden_size as usize,
        cfg.num_experts as usize,
        cfg.moe_intermediate_size as usize,
    );
    let w4 = |n| load_linear(&ld, n, TensorDType::W4A16G128, fp8);
    let opt_norm = |n| ld.has(n).then(|| load_norm_f32(&ld, n, true)).transpose();

    let norms: Vec<Vec<f32>> = [
        "mtp.pre_fc_norm_embedding.weight",
        "mtp.pre_fc_norm_hidden.weight",
        "mtp.layers.0.attn_hyper_connection.hc_norm.weight",
        "mtp.layers.0.mlp_hyper_connection.hc_norm.weight",
        "mtp.hyper_connection_mixer.hc_norm.weight",
    ]
    .into_iter()
    .map(|n| load_norm_f32(&ld, n, true))
    .collect::<Result<_, _>>()?;
    let dhc_p: Vec<DynamicHcPacked> = [
        ("mtp.layers.0.attn_hyper_connection", true),
        ("mtp.layers.0.mlp_hyper_connection", true),
        ("mtp.hyper_connection_mixer", false),
    ]
    .into_iter()
    .map(|(p, i)| load_dynamic_hc(&ld, p, false, i))
    .collect::<Result<_, _>>()?;
    let (fc_emb, fc_hid, o_p) = (
        w4("mtp.fc_embedding")?,
        w4("mtp.fc_hidden")?,
        w4("mtp.layers.0.self_attn.o_proj")?,
    );
    let (nh, hd) = (cfg.num_attention_heads as usize, cfg.head_dim as usize);
    let qp = "mtp.layers.0.self_attn.q_proj";
    let (q_only, gate_p) = load_deinterleaved_q_gate(&ld, qp, nh, hd, TensorDType::W4A16G128, fp8)?;
    let qkv_p = concat_packed_linears(&[
        q_only,
        w4("mtp.layers.0.self_attn.k_proj")?,
        w4("mtp.layers.0.self_attn.v_proj")?,
    ])?;
    let qsa_gate_concat = gate_p.dtype() == qkv_p.dtype();
    let q_norm_v = opt_norm("mtp.layers.0.self_attn.q_norm.weight")?;
    let k_norm_v = opt_norm("mtp.layers.0.self_attn.k_norm.weight")?;
    let has_sh = ld.has("mtp.layers.0.mlp.shared_expert.gate_proj.weight");
    let sh_gu_p = has_sh
        .then(|| {
            let g = "mtp.layers.0.mlp.shared_expert.gate_proj";
            let u = "mtp.layers.0.mlp.shared_expert.up_proj";
            load_fused_gate_up(&ld, g, u, TensorDType::W4A16G128, fp8)
        })
        .transpose()?;
    let sh_dn_p = has_sh
        .then(|| w4("mtp.layers.0.mlp.shared_expert.down_proj"))
        .transpose()?;
    let shg_k = "mtp.layers.0.mlp.shared_expert_gate.weight";
    let sh_gate_b = (has_sh && ld.has(shg_k))
        .then(|| load_tensor_f16_bytes(&ld, shg_k))
        .transpose()?
        .map(|(_, b)| b);
    let (_, router_w_b) = load_tensor_f16_bytes(&ld, "mtp.layers.0.mlp.gate.weight")?;
    let rb_k = "mtp.layers.0.mlp.gate.e_score_correction_bias";
    let router_bias_v = ld
        .has(rb_k)
        .then(|| ld.load_f32(rb_k))
        .transpose()?
        .map(|(_, v)| v);
    let (gu_bank, dn_bank) = load_moe_experts_layer(
        &ld,
        "mtp.layers.",
        0,
        num_e,
        moe_i,
        h,
        MoeQuantMode::W3GuW4Dn,
        fp8,
    )?;
    let (gu_fmt, dn_fmt) = (
        dtype_to_moe_fmt(gu_bank.dtype())?,
        dtype_to_moe_fmt(dn_bank.dtype())?,
    );
    let has_lm = mtp_dir.join("model.safetensors.index.json").is_file()
        || ld.has("lm_head.weight")
        || ld.has("lm_head.qweight");
    let lm_rows: Vec<u32> = if vmap_u32.is_empty() {
        (0..active_vocab as u32).collect()
    } else {
        vmap_u32.clone()
    };
    let (lm_qw, lm_sc) =
        extract_pruned_lm_head_from_hf(if has_lm { mtp_dir } else { target_dir }, &lm_rows, fp8)?;
    let ones_post = [1.0f32; MTP_MAX_M * 4];
    let slot_bytes: Vec<u8> = (0..num_e as i16).flat_map(i16::to_le_bytes).collect();

    let mut b = ArenaBatch::new();
    let a_norms: Vec<ArenaAlloc> = norms.iter().map(|v| b.slice(v)).collect::<Result<_, _>>()?;
    for (i, p) in dhc_p.iter().enumerate() {
        b.dhc(a_norms[i + 2], p, h)?;
    }
    let (i_fce, i_fch, i_o) = (b.lin(&fc_emb)?, b.lin(&fc_hid)?, b.lin(&o_p)?);
    let i_sgu = sh_gu_p.as_ref().map(|p| b.lin(p)).transpose()?;
    let i_sdn = sh_dn_p.as_ref().map(|p| b.lin(p)).transpose()?;
    let (a_qkv_w, a_qkv_s, i_gate) = b.lin_concat(&qkv_p, &gate_p, qsa_gate_concat)?;
    let a_qn = b.opt_slice(q_norm_v.as_deref())?;
    let a_kn = b.opt_slice(k_norm_v.as_deref())?;
    let a_shg = b.opt_slice(sh_gate_b.as_deref())?;
    let a_rw = b.slice(&router_w_b)?;
    let a_rb = b.opt_slice(router_bias_v.as_deref())?;
    let a_hot = (!should_offload_qwen4_mtp_experts(target_cfg))
        .then(|| {
            Ok::<_, EngineError>([
                b.slice(gu_bank.qweight_bytes())?,
                b.slice(gu_bank.scale_bytes())?,
                b.slice(dn_bank.qweight_bytes())?,
                b.slice(dn_bank.scale_bytes())?,
                b.slice(&slot_bytes)?,
            ])
        })
        .transpose()?;
    let (a_lmw, a_lms, a_ones) = (b.slice(&lm_qw)?, b.slice(&lm_sc)?, b.slice(&ones_post)?);
    let a_vmap = (!vmap_u32.is_empty())
        .then(|| b.slice(&vmap_u32))
        .transpose()?;

    let (arena, linears, dhcs) = b.finish(ctx, list, h)?;
    let w_vram = arena.total_reserved_bytes() as u64;
    let sl = |a| DevSlice::from_alloc(&arena, a);
    let so = |a: Option<ArenaAlloc>| a.map_or(Ok(DevSlice::null()), sl);
    let experts = if let Some([gq, gs, dq, ds, st]) = a_hot {
        MtpRoutedExperts::GpuResident([sl(gq)?, sl(gs)?, sl(dq)?, sl(ds)?, sl(st)?])
    } else {
        let (gu_qw, gu_sc, gq, gs) = take_bank(gu_bank)?;
        let (dn_qw, dn_sc, dq, ds) = take_bank(dn_bank)?;
        MtpRoutedExperts::HostCpu {
            gu_qw,
            gu_sc,
            dn_qw,
            dn_sc,
            per_e: [gq, gs, dq, ds],
        }
    };
    let lm_head = LinearWeight {
        quant: WeightQuant::W4A16G128,
        w: sl(a_lmw)?,
        s: sl(a_lms)?,
        global_scale: 1.0,
        out_features: active_vocab as i32,
        in_features: h as i32,
    };
    let weights = MtpDeviceWeights {
        pre_fc_norm_embed: sl(a_norms[0])?,
        pre_fc_norm_hidden: sl(a_norms[1])?,
        fc_embed: linears[i_fce],
        fc_hidden: linears[i_fch],
        attn_dhc: dhcs[0],
        mlp_dhc: dhcs[1],
        final_dhc: dhcs[2],
        qkv_w: sl(a_qkv_w)?,
        qkv_s: sl(a_qkv_s)?,
        gate: linears[i_gate],
        qsa_gate_concat,
        q_norm: so(a_qn)?,
        k_norm: so(a_kn)?,
        o_proj: linears[i_o],
        shared_gu: i_sgu.map_or_else(LinearWeight::default, |i| linears[i]),
        shared_dn: i_sdn.map_or_else(LinearWeight::default, |i| linears[i]),
        shared_gate_w: so(a_shg)?,
        router_w: sl(a_rw)?,
        router_bias: so(a_rb)?,
        experts,
        gu_fmt,
        dn_fmt,
        lm_head,
        d_vocab_map: so(a_vmap)?,
        vocab_map: vmap_u32.iter().map(|&id| id as i32).collect(),
        d_ones_post: sl(a_ones)?,
        _weight_arena: arena,
    };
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
