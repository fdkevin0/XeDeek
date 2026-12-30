//! GGUF family-specific MoE/MLA/GDN config population and Pass-1 FlashNext DHC/PLE/MTP probing.

use xedeek_core::{AttnGateType, ModelConfig, ModelFamily, TensorDType};

use super::dtype_scan::{
    dense_ggml_target_dtype_for_family, join_dense_dtype, kv_u32_or_nonzero_uniform_array,
    kv_u32_or_uniform_array, req_arch_u32, req_gguf_moe_inter_and_count,
    scan_all_moe_layers_expert_dtypes, GgufArchMeta, ScannedMoeQuants, MAX_GGUF_EXPERT_COUNT,
};
use super::{GgmlType, GgufLoader};
use crate::prequant::MoeQuantMode;
use crate::quant_ext::{HfDynamicHcMeta, HfPleDtype, HfPleMeta, HfPleShardSpan};
use crate::HfError;

#[derive(Default)]
pub(super) struct GgufMlaDims {
    pub(super) q_lora_rank: u32,
    pub(super) kv_lora_rank: u32,
    pub(super) qk_nope_head_dim: u32,
    pub(super) qk_rope_head_dim: u32,
    pub(super) v_head_dim: u32,
}

pub(super) fn populate_gguf_sigmoid_moe_config(
    gguf: &GgufLoader,
    arch: &str,
    family: ModelFamily,
    default_first_dense: u32,
    default_scale: f32,
    cfg: &mut ModelConfig,
) -> Result<ScannedMoeQuants, HfError> {
    let first_dense = gguf
        .kv_u32(&format!("{arch}.leading_dense_block_count"))
        .unwrap_or(default_first_dense);
    if first_dense > cfg.num_hidden_layers {
        return Err(HfError::InvalidInput(format!(
            "GGUF `{arch}.leading_dense_block_count`={first_dense} > block_count={}",
            cfg.num_hidden_layers
        )));
    }
    let moe_inter = req_arch_u32(gguf, arch, "expert_feed_forward_length")?;
    cfg.intermediate_size = if first_dense > 0 {
        req_arch_u32(gguf, arch, "feed_forward_length")?
    } else {
        kv_u32_or_uniform_array(gguf, &format!("{arch}.feed_forward_length"))?.unwrap_or(moe_inter)
    };
    let moe = &mut cfg.moe;
    moe.moe_intermediate_size = moe_inter;
    moe.num_experts = req_arch_u32(gguf, arch, "expert_count")?;
    if moe.num_experts == 0 || moe.num_experts > MAX_GGUF_EXPERT_COUNT {
        return Err(HfError::InvalidInput(format!(
            "GGUF `{arch}.expert_count`={} out of supported range 1..={MAX_GGUF_EXPERT_COUNT}",
            moe.num_experts
        )));
    }
    moe.num_experts_per_tok = req_arch_u32(gguf, arch, "expert_used_count")?;
    moe.norm_topk_prob = gguf
        .kv_bool(&format!("{arch}.expert_weights_norm"))
        .unwrap_or(true);
    moe.decoder_sparse_step = 1;
    moe.first_k_dense_replace = first_dense;
    moe.n_group = gguf
        .kv_u32(&format!("{arch}.expert_group_count"))
        .unwrap_or(1)
        .max(1);
    moe.topk_group = gguf
        .kv_u32(&format!("{arch}.expert_group_used_count"))
        .unwrap_or(1)
        .max(1);
    moe.routed_scaling_factor = gguf
        .kv_f32(&format!("{arch}.expert_weights_scale"))
        .unwrap_or(default_scale);

    let has_exp_bias = first_dense < cfg.num_hidden_layers
        && gguf.has_tensor(&format!("blk.{first_dense}.exp_probs_b.bias"));
    let gating_func = gguf.kv_u32(&format!("{arch}.expert_gating_func"));
    let is_sigmoid = match gating_func {
        Some(2) => true,
        None => has_exp_bias,
        Some(_) => false,
    };
    if !is_sigmoid {
        return Err(HfError::InvalidInput(format!(
            "GGUF {arch:?} uses unsupported router gating (`{arch}.expert_gating_func`={gating_func:?}, \
             `exp_probs_b.bias`={has_exp_bias}); `CompiledEngine` requires sigmoid `noaux_tc` routing"
        )));
    }
    moe.router_use_sigmoid = true;

    let shexp_gate = format!("blk.{first_dense}.ffn_gate_shexp.weight");
    let n_shared_kv = gguf.kv_u32(&format!("{arch}.expert_shared_count"));
    if first_dense < cfg.num_hidden_layers && gguf.has_tensor(&shexp_gate) {
        let shexp_rows = u32::try_from(gguf.tensor_info(&shexp_gate)?.total_rows)
            .map_err(|_| HfError::InvalidShape("ffn_gate_shexp rows > u32".into()))?;
        moe.shared_inter = shexp_rows;
        moe.num_shared_experts = n_shared_kv.unwrap_or(1).max(1);
    } else {
        let n_sh = n_shared_kv.unwrap_or(0);
        moe.num_shared_experts = n_sh;
        moe.shared_inter = if n_sh > 0 {
            moe_inter.saturating_mul(n_sh)
        } else {
            0
        };
    }

    scan_all_moe_layers_expert_dtypes(
        gguf,
        family,
        first_dense,
        cfg.num_hidden_layers,
        cfg.moe.num_experts,
    )
}

pub(super) fn populate_gguf_mla_config(
    gguf: &GgufLoader,
    arch: &str,
    mla: &GgufMlaDims,
    cfg: &mut ModelConfig,
) -> Result<ScannedMoeQuants, HfError> {
    let m = &mut cfg.mixer;
    m.q_lora_rank = mla.q_lora_rank;
    m.kv_lora_rank = mla.kv_lora_rank;
    m.qk_nope_head_dim = mla.qk_nope_head_dim;
    m.qk_rope_head_dim = mla.qk_rope_head_dim;
    m.v_head_dim = mla.v_head_dim;
    m.rope_interleave = true;
    m.mscale_all_dim = m.rope_yarn.map_or(0.0, |y| y.mscale_all_dim);
    populate_gguf_sigmoid_moe_config(gguf, arch, ModelFamily::MlaMoe, 1, 1.0, cfg)
}

fn populate_gguf_gdn_ssm_fields(
    gguf: &GgufLoader,
    arch: &str,
    full_attn_stride: u32,
    cfg: &mut ModelConfig,
) -> Result<(), HfError> {
    let m = &mut cfg.mixer;
    m.full_attn_stride = full_attn_stride;
    m.gdn_conv_k = req_arch_u32(gguf, arch, "ssm.conv_kernel")?;
    m.gdn_num_k_heads = req_arch_u32(gguf, arch, "ssm.group_count")?;
    m.gdn_head_dim = req_arch_u32(gguf, arch, "ssm.state_size")?;
    m.gdn_num_v_heads = req_arch_u32(gguf, arch, "ssm.time_step_rank")?;
    if m.gdn_head_dim != 128 {
        return Err(HfError::InvalidInput(format!(
            "GGUF `{arch}.ssm.state_size`={}; hybrid GDN requires gdn_head_dim=128",
            m.gdn_head_dim
        )));
    }
    if m.gdn_conv_k != 4 {
        return Err(HfError::InvalidInput(format!(
            "GGUF `{arch}.ssm.conv_kernel`={}; hybrid GDN requires gdn_conv_k=4",
            m.gdn_conv_k
        )));
    }
    if let Some(inner) = gguf.kv_u32(&format!("{arch}.ssm.inner_size")) {
        let exp_inner = m.gdn_num_v_heads.saturating_mul(m.gdn_head_dim);
        if inner != exp_inner {
            return Err(HfError::InvalidInput(format!(
                "GGUF `{arch}.ssm.inner_size`={inner} != time_step_rank * state_size ({exp_inner})"
            )));
        }
    }
    m.attn_gate_type = AttnGateType::Sigmoid;
    Ok(())
}

pub(super) fn populate_gguf_qwen38_config(
    gguf: &GgufLoader,
    arch: &str,
    full_attn_stride: u32,
    cfg: &mut ModelConfig,
) -> Result<ScannedMoeQuants, HfError> {
    cfg.intermediate_size = req_arch_u32(gguf, arch, "feed_forward_length")?;
    populate_gguf_gdn_ssm_fields(gguf, arch, full_attn_stride, cfg)?;
    cfg.mixer.gdn_gate_type = AttnGateType::Swish;
    Ok((
        MoeQuantMode::W4a16G32Asym,
        TensorDType::W4A16G32Asym,
        TensorDType::W4A16G32Asym,
        Vec::new(),
    ))
}

pub(super) fn populate_gguf_qwen4_config(
    gguf: &GgufLoader,
    arch: &str,
    full_attn_stride: u32,
    cfg: &mut ModelConfig,
) -> Result<ScannedMoeQuants, HfError> {
    populate_gguf_gdn_ssm_fields(gguf, arch, full_attn_stride, cfg)?;
    let (moe_inter, num_experts) = req_gguf_moe_inter_and_count(gguf, arch, None)?;
    cfg.intermediate_size = moe_inter;

    let (m, r, moe) = (&mut cfg.mixer, &mut cfg.residual, &mut cfg.moe);
    m.gdn_gate_type = AttnGateType::Sigmoid;
    if let Some(secs) = gguf
        .kv_val(&format!("{arch}.rope.dimension_sections"))
        .and_then(super::GgufValue::to_i32_vec)
    {
        if secs.len() >= 3 && secs[..3].iter().all(|&v| v > 0) {
            m.mrope_section = [secs[0] as u32, secs[1] as u32, secs[2] as u32];
            m.mrope_interleaved = true;
        }
    }
    m.qsa_indexer_heads = gguf
        .kv_u32(&format!("{arch}.attention.indexer.head_count"))
        .unwrap_or(0);
    m.qsa_indexer_head_dim = gguf
        .kv_u32(&format!("{arch}.attention.indexer.key_length"))
        .unwrap_or(128);
    m.qsa_budget = gguf
        .kv_u32(&format!("{arch}.attention.indexer.top_k"))
        .unwrap_or(2048);
    m.qsa_compress = kv_u32_or_nonzero_uniform_array(
        gguf,
        &format!("{arch}.attention.compress_ratios"),
        cfg.num_hidden_layers,
        Some(full_attn_stride),
    )?
    .unwrap_or(4);

    let hc_count = gguf
        .kv_u32(&format!("{arch}.hyper_connection.count"))
        .unwrap_or(4);
    if hc_count != 4 {
        return Err(HfError::InvalidInput(format!(
            "GGUF `{arch}.hyper_connection.count`={hc_count}; FlashNextMoe requires hc_count=4"
        )));
    }
    r.hc_count = hc_count;
    r.hc_lowrank = gguf
        .kv_u32(&format!("{arch}.hyper_connection.low_rank"))
        .unwrap_or(256);

    let ple_layers = gguf
        .kv_val(&format!("{arch}.ple.layers"))
        .and_then(super::GgufValue::to_i32_vec)
        .unwrap_or_default();
    if let Some(&first_ple) = ple_layers.first() {
        if ple_layers.len() != 1 || first_ple < 0 || (first_ple as u32) >= cfg.num_hidden_layers {
            return Err(HfError::InvalidInput(format!(
                "GGUF `{arch}.ple.layers`={ple_layers:?} must specify a single valid layer index"
            )));
        }
        let ngram_size = gguf.kv_u32(&format!("{arch}.ple.ngram_size")).unwrap_or(3);
        let heads_per_ngram = gguf
            .kv_u32(&format!("{arch}.ple.heads_per_ngram"))
            .unwrap_or(8);
        let n_heads = gguf
            .kv_val(&format!("{arch}.ple.head_vocab_sizes"))
            .and_then(super::GgufValue::to_i64_vec)
            .map_or_else(
                || ngram_size.saturating_sub(1).saturating_mul(heads_per_ngram),
                |v| v.len() as u32,
            );
        r.ple_layer = first_ple as u32;
        r.ple_ngram = ngram_size;
        r.ple_heads = n_heads;
        r.ple_dim = gguf
            .kv_u32(&format!("{arch}.embedding_length_per_layer_input"))
            .unwrap_or(128);
    }

    moe.num_experts = num_experts;
    moe.num_experts_per_tok = req_arch_u32(gguf, arch, "expert_used_count")?;
    moe.moe_intermediate_size = moe_inter;
    moe.norm_topk_prob = gguf
        .kv_bool(&format!("{arch}.expert_weights_norm"))
        .unwrap_or(true);
    moe.decoder_sparse_step = 1;
    let shared_inter = gguf
        .kv_u32(&format!("{arch}.expert_shared_feed_forward_length"))
        .unwrap_or(0);
    if shared_inter > 0 {
        moe.num_shared_experts = 1;
        moe.shared_inter = shared_inter;
    } else if gguf.has_tensor("blk.0.ffn_gate_shexp.weight") {
        let rows = u32::try_from(gguf.tensor_info("blk.0.ffn_gate_shexp.weight")?.total_rows)
            .map_err(|_| HfError::InvalidShape("ffn_gate_shexp rows > u32".into()))?;
        moe.num_shared_experts = 1;
        moe.shared_inter = rows;
    }

    scan_all_moe_layers_expert_dtypes(
        gguf,
        ModelFamily::FlashNextMoe,
        0,
        cfg.num_hidden_layers,
        cfg.moe.num_experts,
    )
}

/// Pass-1 FlashNext/Qwen4 DHC-4, PLE shard, and embedded-MTP metadata probed from GGUF headers.
#[derive(Debug, Clone, Default)]
pub struct GgufFlashNextExtras {
    /// Per-layer attention DHC-4 descriptors.
    pub layer_dhc: Vec<Option<HfDynamicHcMeta>>,
    /// Per-layer MLP DHC-4 descriptors.
    pub layer_mlp_dhc: Vec<Option<HfDynamicHcMeta>>,
    /// Final output-head DHC-4 descriptor (`output_hc_*`).
    pub final_dhc: Option<HfDynamicHcMeta>,
    /// External/split Layer-1 PLE N-gram table metadata (`per_layer_token_embd.weight`), if present.
    pub ple_meta: Option<HfPleMeta>,
    /// `true` when an embedded `nextn` MTP layer (`blk.{num_layers}.nextn.eh_proj.weight`) exists.
    pub has_embedded_mtp: bool,
}

fn probe_gguf_dhc_block(
    gguf: &GgufLoader,
    down_candidates: &[String],
    up_name: &str,
    inject_separate: Option<&str>,
    lowrank: usize,
) -> Result<Option<HfDynamicHcMeta>, HfError> {
    let Some(down_name) = down_candidates.iter().find(|k| gguf.has_tensor(k)) else {
        return Ok(None);
    };
    if !gguf.has_tensor(up_name) {
        return Ok(None);
    }
    let d_dt = dense_ggml_target_dtype_for_family(
        ModelFamily::FlashNextMoe,
        gguf.tensor_info(down_name)?.ggml_type,
        down_name,
    )?;
    let u_dt = dense_ggml_target_dtype_for_family(
        ModelFamily::FlashNextMoe,
        gguf.tensor_info(up_name)?.ggml_type,
        up_name,
    )?;
    let joined = join_dense_dtype(d_dt, u_dt);
    let dtype = match joined {
        TensorDType::Q6K
        | TensorDType::Q5K
        | TensorDType::Iq4Xs
        | TensorDType::Q3K
        | TensorDType::Iq3Xxs
        | TensorDType::Iq3S => TensorDType::Q8_0,
        other => other,
    };
    let up_k_pad = match dtype {
        TensorDType::Q8_0 => lowrank.next_multiple_of(128),
        _ => lowrank,
    };
    let has_inject = down_name.ends_with("_down_inject.weight")
        || inject_separate.is_some_and(|k| gguf.has_tensor(k));
    Ok(Some(HfDynamicHcMeta {
        dtype,
        lowrank,
        up_k_pad,
        has_inject,
    }))
}

fn probe_gguf_ple_meta(
    gguf: &GgufLoader,
    meta: &GgufArchMeta,
) -> Result<Option<HfPleMeta>, HfError> {
    let ple_l = meta.config.residual.ple_layer;
    let ple_key = format!("blk.{ple_l}.ple_key.weight");
    let ple_val = format!("blk.{ple_l}.ple_value.weight");
    if meta.config.residual.ple_dim == 0
        || !gguf.has_tensor("per_layer_token_embd.weight")
        || !gguf.has_tensor(&ple_key)
        || !gguf.has_tensor(&ple_val)
    {
        return Ok(None);
    }
    let (shard_path, byte_offset, info) = gguf.tensor_file_span("per_layer_token_embd.weight")?;
    if !info.ggml_type.is_supported_m1() {
        return Err(HfError::UnsupportedGgmlType {
            tensor: "per_layer_token_embd.weight".into(),
            ggml_type: info.ggml_type.name().to_owned(),
        });
    }
    let ple_dim = meta.config.residual.ple_dim as usize;
    if info.cols != ple_dim {
        return Err(HfError::InvalidShape(format!(
            "GGUF `per_layer_token_embd.weight` cols={} != ple_dim={ple_dim}",
            info.cols
        )));
    }
    let ple_dtype = match info.ggml_type {
        GgmlType::BF16 => HfPleDtype::Bf16,
        GgmlType::F16 => HfPleDtype::F16,
        other => HfPleDtype::Ggml {
            type_id: other as u32,
            block_elems: other.block_elems() as u16,
            block_bytes: other.block_bytes() as u16,
        },
    };
    let k_dt = dense_ggml_target_dtype_for_family(
        ModelFamily::FlashNextMoe,
        gguf.tensor_info(&ple_key)?.ggml_type,
        &ple_key,
    )?;
    let v_dt = dense_ggml_target_dtype_for_family(
        ModelFamily::FlashNextMoe,
        gguf.tensor_info(&ple_val)?.ggml_type,
        &ple_val,
    )?;
    let conv_k = gguf
        .kv_u32(&format!("{}.ple.conv_kernel", meta.arch))
        .unwrap_or(4) as usize;
    let eos_token_id = gguf
        .kv_val(&format!("{}.ple.eos_token_id", meta.arch))
        .and_then(super::GgufValue::as_i64)
        .unwrap_or(248_044);
    Ok(Some(HfPleMeta {
        proj_dtype: join_dense_dtype(k_dt, v_dt),
        conv_k,
        ple_dim,
        total_rows: info.total_rows as u64,
        shards: vec![HfPleShardSpan {
            shard_index: 0,
            path: shard_path.to_path_buf(),
            byte_offset,
            byte_len: info.byte_len,
            row_start: 0,
            row_count: info.total_rows as u64,
            dtype: ple_dtype,
            scale_span: None,
        }],
        weight_scale: None,
        eos_token_id,
    }))
}

/// Probes Pass-1 DHC-4, PLE N-gram shard spans, and MTP availability for `FlashNextMoe` GGUFs.
pub fn probe_gguf_flash_next_extras(
    gguf: &GgufLoader,
    meta: &GgufArchMeta,
) -> Result<GgufFlashNextExtras, HfError> {
    if meta.config.family != ModelFamily::FlashNextMoe {
        return Ok(GgufFlashNextExtras::default());
    }
    let nl = meta.config.num_hidden_layers as usize;
    let lr = meta.config.residual.hc_lowrank as usize;
    let mut layer_dhc = Vec::with_capacity(nl);
    let mut layer_mlp_dhc = Vec::with_capacity(nl);
    for l in 0..nl {
        layer_dhc.push(probe_gguf_dhc_block(
            gguf,
            &[
                format!("blk.{l}.hc_attn_down_inject.weight"),
                format!("blk.{l}.hc_attn_down.weight"),
            ],
            &format!("blk.{l}.hc_attn_up.weight"),
            Some(&format!("blk.{l}.hc_attn_inject.weight")),
            lr,
        )?);
        layer_mlp_dhc.push(probe_gguf_dhc_block(
            gguf,
            &[
                format!("blk.{l}.hc_ffn_down_inject.weight"),
                format!("blk.{l}.hc_ffn_down.weight"),
            ],
            &format!("blk.{l}.hc_ffn_up.weight"),
            Some(&format!("blk.{l}.hc_ffn_inject.weight")),
            lr,
        )?);
    }
    let final_dhc = probe_gguf_dhc_block(
        gguf,
        &["output_hc_down.weight".to_owned()],
        "output_hc_up.weight",
        None,
        lr,
    )?;
    let ple_meta = probe_gguf_ple_meta(gguf, meta)?;
    let has_embedded_mtp = gguf
        .kv_u32(&format!("{}.nextn_predict_layers", meta.arch))
        .unwrap_or(0)
        >= 1
        && gguf.has_tensor(&format!("blk.{nl}.nextn.eh_proj.weight"))
        && gguf.has_tensor(&format!("blk.{nl}.ffn_gate_exps.weight"))
        && gguf.has_tensor(&format!("blk.{nl}.ffn_down_exps.weight"));

    Ok(GgufFlashNextExtras {
        layer_dhc,
        layer_mlp_dhc,
        final_dhc,
        ple_meta,
        has_embedded_mtp,
    })
}

/// `(attn_dhc, mlp_dhc, head_dhc)` descriptors probed for an embedded GGUF MTP layer.
pub type GgufMtpDhcTriple = (
    Option<HfDynamicHcMeta>,
    Option<HfDynamicHcMeta>,
    Option<HfDynamicHcMeta>,
);

/// Probes Pass-1 DHC-4 descriptors `(attn_dhc, mlp_dhc, head_dhc)` for an embedded GGUF MTP layer
/// (`blk.{num_hidden_layers}.*`).
pub fn probe_gguf_mtp_dhc(
    gguf: &GgufLoader,
    meta: &GgufArchMeta,
) -> Result<GgufMtpDhcTriple, HfError> {
    let nl = meta.config.num_hidden_layers as usize;
    let lr = meta.config.residual.hc_lowrank as usize;
    let attn_dhc = probe_gguf_dhc_block(
        gguf,
        &[
            format!("blk.{nl}.hc_attn_down_inject.weight"),
            format!("blk.{nl}.hc_attn_down.weight"),
        ],
        &format!("blk.{nl}.hc_attn_up.weight"),
        Some(&format!("blk.{nl}.hc_attn_inject.weight")),
        lr,
    )?;
    let mlp_dhc = probe_gguf_dhc_block(
        gguf,
        &[
            format!("blk.{nl}.hc_ffn_down_inject.weight"),
            format!("blk.{nl}.hc_ffn_down.weight"),
        ],
        &format!("blk.{nl}.hc_ffn_up.weight"),
        Some(&format!("blk.{nl}.hc_ffn_inject.weight")),
        lr,
    )?;
    let head_dhc = probe_gguf_dhc_block(
        gguf,
        &[format!("blk.{nl}.nextn.hc_head_down.weight")],
        &format!("blk.{nl}.nextn.hc_head_up.weight"),
        None,
        lr,
    )?;
    Ok((attn_dhc, mlp_dhc, head_dhc))
}
