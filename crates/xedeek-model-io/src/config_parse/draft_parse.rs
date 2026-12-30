//! Speculative draft-model manifest inspection (`DFlash2`, `EAGLE-3`, and embedded MTP).

use std::path::Path;

use serde_json::Value;
use xedeek_core::quant::nvfp4::Nvfp4G16Spec;
use xedeek_core::quant::q8::Q8G128Spec;
use xedeek_core::{
    AttnGateType, DFlash2Config, ModelConfig, ModelFamily, MoeConfig, MtpConfig, ResidualConfig,
    TokenMixerConfig, EAGLE3_MAX_AUX_LAYERS,
};

use super::manifest::{
    parse_raw_hf_config, raw_fp8_block_size, raw_partial_rotary_dim, raw_rope_theta, raw_text,
    read_config_json, req_u32, HfDirManifest, HfDraftFamily, RawHfConfig,
};
use crate::error::HfError;
use crate::safetensors::SafetensorsLoader;

const DEFAULT_EMBEDDED_MTP_PRUNED_VOCAB: u32 = 32_768;
const DEFAULT_DFLASH2_PRUNED_VOCAB: u32 = 32_768;

fn first_in<T>(scopes: &[&RawHfConfig], f: impl Fn(&RawHfConfig) -> Option<T>) -> Option<T> {
    scopes.iter().find_map(|s| f(s))
}

struct DraftCoreDims {
    hidden: u32,
    inter: u32,
    n_heads: u32,
    n_kv: u32,
    head_dim: u32,
    vocab: u32,
}

fn parse_draft_core_dims(scopes: &[&RawHfConfig], label: &str) -> Result<DraftCoreDims, HfError> {
    let req = |f: fn(&RawHfConfig) -> Option<u32>, k: &str| {
        first_in(scopes, f)
            .ok_or_else(|| HfError::InvalidInput(format!("{label} config.json missing {k}")))
    };
    let hidden = req(|s| s.hidden_size, "hidden_size")?;
    let inter = req(|s| s.intermediate_size, "intermediate_size")?;
    let n_heads = req(|s| s.num_attention_heads, "num_attention_heads")?;
    Ok(DraftCoreDims {
        hidden,
        inter,
        n_heads,
        n_kv: first_in(scopes, |s| s.num_key_value_heads).unwrap_or(n_heads),
        head_dim: first_in(scopes, |s| s.head_dim).unwrap_or(hidden / n_heads.max(1)),
        vocab: first_in(scopes, |s| s.vocab_size).unwrap_or(151_936),
    })
}

fn parse_dflash2_aux_layers(
    dcfg: &RawHfConfig,
    raw: &RawHfConfig,
) -> Result<(u32, [u32; EAGLE3_MAX_AUX_LAYERS]), HfError> {
    let mut aux_layer_ids = [0u32; EAGLE3_MAX_AUX_LAYERS];
    let Some(arr) = dcfg
        .target_layer_ids
        .as_deref()
        .or(raw.target_layer_ids.as_deref())
    else {
        return Ok((0, aux_layer_ids));
    };
    if arr.len() > EAGLE3_MAX_AUX_LAYERS {
        return Err(HfError::InvalidInput(format!(
            "DFlash config.json has {} target_layer_ids, exceeding max {EAGLE3_MAX_AUX_LAYERS}",
            arr.len()
        )));
    }
    aux_layer_ids[..arr.len()].copy_from_slice(arr);
    Ok((arr.len() as u32, aux_layer_ids))
}

fn build_dflash2_config(
    loader: &SafetensorsLoader,
    scopes: &[&RawHfConfig],
    dcfg: &RawHfConfig,
    raw: &RawHfConfig,
) -> Result<DFlash2Config, HfError> {
    let sel_a = loader.find_first(&[
        "candidate_selector.predecessor_codebook",
        "candidate_selector.codebook_a.weight",
        "candidate_selector.A.weight",
        "selector.A.weight",
    ]);
    let has_selector = sel_a.is_some()
        && loader
            .find_first(&[
                "candidate_selector.successor_codebook",
                "candidate_selector.codebook_b.weight",
                "candidate_selector.B.weight",
                "selector.B.weight",
            ])
            .is_some();
    let selector_rank = match sel_a.filter(|_| has_selector) {
        Some(k) => loader.tensor_info(k)?.2.shape.get(1).copied().unwrap_or(0) as u32,
        None => 0,
    };
    let has_gated_conv = loader
        .tensor_names()
        .iter()
        .any(|k| k.contains("attention_conv.") || k.contains("mlp_conv."));
    let gated = |en: bool, f: fn(&RawHfConfig) -> Option<u32>, d: u32| {
        if en {
            first_in(scopes, f).unwrap_or(d)
        } else {
            0
        }
    };
    Ok(DFlash2Config {
        block_size: first_in(scopes, |s| s.block_size).unwrap_or(16),
        conv_group_size: gated(has_gated_conv, |s| s.conv_group_size, 16),
        sliding_window: first_in(scopes, |s| s.sliding_window).unwrap_or(2048),
        selector_rank,
        selector_top_k: gated(has_selector, |s| s.selector_top_k, 16),
        has_selector,
        mask_token_id: first_in(scopes, |s| s.mask_token_id).unwrap_or(151_669),
        has_gated_conv,
        causal_block_mask: dcfg.causal_block.or(raw.causal_block).unwrap_or(false),
    })
}

pub(crate) fn inspect_dflash2_dir(hf_dir: &Path) -> Result<HfDirManifest, HfError> {
    let raw = parse_raw_hf_config(&read_config_json(hf_dir)?)?;
    let loader = SafetensorsLoader::open(hf_dir)?;
    let dcfg = raw
        .dflash_config
        .as_deref()
        .or(raw.draft_config.as_deref())
        .unwrap_or(&raw);
    let tcfg = raw
        .transformer_layer_config
        .as_deref()
        .or(dcfg.transformer_layer_config.as_deref())
        .unwrap_or(&raw);
    let scopes = [tcfg, dcfg, &raw];
    let d = parse_draft_core_dims(&scopes, "DFlash")?;
    let lm_head_key = loader.find_first(&["lm_head.weight", "draft_model.lm_head.weight"]);
    let active_lm_head_vocab = match lm_head_key {
        Some(k) => loader
            .tensor_info(k)?
            .2
            .shape
            .first()
            .copied()
            .unwrap_or(d.vocab as usize) as u32,
        None => d.vocab,
    };
    let (num_aux_layers, aux_layer_ids) = parse_dflash2_aux_layers(dcfg, &raw)?;
    let dflash2 = build_dflash2_config(&loader, &scopes, dcfg, &raw)?;
    let rope_theta = first_in(&scopes, |s| s.rope_theta)
        .or_else(|| first_in(&scopes, |s| s.rope_parameters.as_ref()?.rope_theta))
        .or_else(|| first_in(&scopes, |s| s.rope_scaling.as_ref()?.rope_theta))
        .map_or(1_000_000.0, |v| v as f32);

    let config = ModelConfig {
        family: ModelFamily::Qwen3Dense,
        num_hidden_layers: first_in(&scopes, |s| s.num_hidden_layers).unwrap_or(5),
        hidden_size: d.hidden,
        intermediate_size: d.inter,
        num_attention_heads: d.n_heads,
        num_key_value_heads: d.n_kv,
        head_dim: d.head_dim,
        vocab_size: d.vocab,
        active_lm_head_vocab,
        max_position_embeddings: first_in(&scopes, |s| s.max_position_embeddings).unwrap_or(40_960),
        rms_norm_eps: first_in(&scopes, |s| s.rms_norm_eps).map_or(1e-6, |v| v as f32),
        rope_theta,
        mtp: MtpConfig {
            num_aux_layers,
            aux_layer_ids,
            ..Default::default()
        },
        ..ModelConfig::default()
    };
    let layer_prefix = ["layers.", "model.layers.", "draft_model.layers."]
        .into_iter()
        .find(|p| loader.has(&format!("{p}0.input_layernorm.weight")))
        .unwrap_or("layers.")
        .to_owned();
    let reserve = estimate_dflash2_vram(&config, lm_head_key.is_some());
    let mut m = HfDirManifest::draft_base(
        hf_dir,
        &config,
        ModelFamily::Qwen3Dense,
        HfDraftFamily::DFlash2,
        layer_prefix,
        reserve,
    )?;
    m.dflash2 = Some(dflash2);
    Ok(m)
}

pub(crate) fn inspect_eagle3_dir(hf_dir: &Path) -> Result<HfDirManifest, HfError> {
    let raw = parse_raw_hf_config(&read_config_json(hf_dir)?)?;
    let loader = SafetensorsLoader::open(hf_dir)?;
    let tcfg = raw_text(&raw);
    let scopes = [tcfg, &raw];
    let d = parse_draft_core_dims(&scopes, "EAGLE-3")?;
    let draft_vocab = first_in(&scopes, |s| s.draft_vocab_size).unwrap_or(d.vocab);
    let has_qk_norm = loader
        .find_first(&[
            "midlayer.self_attn.q_norm.weight",
            "layers.0.self_attn.q_norm.weight",
            "model.layers.0.self_attn.q_norm.weight",
        ])
        .is_some();
    let fc_key = loader
        .find_first(&["fc.weight", "model.fc.weight"])
        .ok_or_else(|| HfError::MissingAsset("EAGLE-3 missing fc.weight".into()))?;
    let num_aux_layers = (loader
        .tensor_info(fc_key)?
        .2
        .shape
        .get(1)
        .copied()
        .unwrap_or(3 * d.hidden as usize)
        / d.hidden.max(1) as usize)
        .clamp(1, EAGLE3_MAX_AUX_LAYERS) as u32;

    let mut aux_layer_ids = [0u32; EAGLE3_MAX_AUX_LAYERS];
    if let Some(arr) = raw
        .eagle_config
        .as_ref()
        .and_then(|e| e.aux_hidden_state_layers.as_deref())
        .or(raw.aux_hidden_state_layers.as_deref())
    {
        let n = arr.len().min(EAGLE3_MAX_AUX_LAYERS);
        aux_layer_ids[..n].copy_from_slice(&arr[..n]);
    }
    let norm_before_residual = raw
        .norm_before_residual
        .or_else(|| raw.eagle_config.as_ref()?.norm_before_residual)
        .unwrap_or(true);
    let config = ModelConfig {
        family: ModelFamily::Eagle3Draft,
        num_hidden_layers: 1,
        hidden_size: d.hidden,
        intermediate_size: d.inter,
        num_attention_heads: d.n_heads,
        num_key_value_heads: d.n_kv,
        head_dim: d.head_dim,
        vocab_size: d.vocab,
        active_lm_head_vocab: draft_vocab,
        max_position_embeddings: tcfg.max_position_embeddings.unwrap_or(40_960),
        rms_norm_eps: tcfg.rms_norm_eps.map_or(1e-6, |v| v as f32),
        rope_theta: tcfg.rope_theta.map_or(1_000_000.0, |v| v as f32),
        mixer: TokenMixerConfig {
            has_qk_norm,
            ..Default::default()
        },
        residual: ResidualConfig {
            norm_before_residual,
            ..Default::default()
        },
        mtp: MtpConfig {
            qkv_input_dim: 2 * d.hidden,
            num_aux_layers,
            aux_layer_ids,
            ..Default::default()
        },
        ..ModelConfig::default()
    };
    let w_bytes = (u64::from(draft_vocab) * u64::from(d.hidden)) / 2 + 128 * 1024 * 1024;
    HfDirManifest::draft_base(
        hf_dir,
        &config,
        ModelFamily::Eagle3Draft,
        HfDraftFamily::Eagle3,
        "midlayer.".to_owned(),
        w_bytes,
    )
}

fn single_layer_mtp_expert_bytes(cfg: &ModelConfig) -> u64 {
    let (e, h, inter) = (
        cfg.moe.num_experts as usize,
        cfg.hidden_size as usize,
        cfg.moe.moe_intermediate_size as usize,
    );
    if e == 0 || h == 0 || inter == 0 {
        return 0;
    }
    let expert_bytes = Nvfp4G16Spec::qweight_u32_count(2 * inter, h) * 4
        + Nvfp4G16Spec::scale_u8_count(2 * inter, h)
        + Nvfp4G16Spec::qweight_u32_count(h, inter) * 4
        + Nvfp4G16Spec::scale_u8_count(h, inter);
    (e * expert_bytes) as u64
}

/// Returns `true` when an embedded 1-layer MTP routed expert bank should remain in host DDR5 RAM.
pub fn should_offload_embedded_mtp_experts(cfg: &ModelConfig) -> bool {
    const SINGLE_LAYER_THRESHOLD_BYTES: u64 = 768 * 1024 * 1024;
    const TARGET_TOTAL_THRESHOLD_BYTES: u64 = 24 * 1024 * 1024 * 1024;
    let single_layer = single_layer_mtp_expert_bytes(cfg);
    single_layer > SINGLE_LAYER_THRESHOLD_BYTES
        || u64::from(cfg.num_hidden_layers).saturating_mul(single_layer)
            > TARGET_TOTAL_THRESHOLD_BYTES
}

pub(crate) fn estimate_embedded_mtp_vram(cfg: &ModelConfig) -> u64 {
    let (e, h) = (cfg.moe.num_experts as usize, cfg.hidden_size as usize);
    let v = (cfg.vocab_size.max(cfg.active_lm_head_vocab) as usize)
        .min(DEFAULT_EMBEDDED_MTP_PRUNED_VOCAB as usize)
        .max(64);
    let experts = if should_offload_embedded_mtp_experts(cfg) {
        0
    } else {
        single_layer_mtp_expert_bytes(cfg) as usize
    };
    let q8_bytes = |n: usize, k: usize| {
        Q8G128Spec::qweight_u32_count(n, k) * 4 + Q8G128Spec::scale_f16_count(n, k) * 2
    };
    let (q_dim, qkv_dim, shared_inter) = (
        cfg.q_dim() as usize,
        cfg.qkv_dim() as usize,
        cfg.moe.shared_inter as usize,
    );
    let lowrank = (cfg.residual.hc_lowrank as usize).max(16);
    let up_k_pad = lowrank.next_multiple_of(128);
    let dhc = 3 * (q8_bytes(lowrank, 4 * h) + q8_bytes(4 * h, up_k_pad));
    let lm_fc_qsa = q8_bytes(v, h)
        + 2 * q8_bytes(h, h)
        + q8_bytes(qkv_dim, h)
        + q8_bytes(q_dim, h)
        + q8_bytes(h, q_dim);
    let shared = if shared_inter > 0 {
        q8_bytes(2 * shared_inter, h) + q8_bytes(h, shared_inter) + h * 2
    } else {
        0
    };
    (experts + lm_fc_qsa + dhc + shared + e * (h * 2 + 4) + 32 * 1024 * 1024) as u64
}

fn estimate_dflash2_vram(cfg: &ModelConfig, has_own_lm_head: bool) -> u64 {
    let (l, h, inter) = (
        u64::from(cfg.num_hidden_layers),
        u64::from(cfg.hidden_size),
        u64::from(cfg.intermediate_size),
    );
    let layer_w =
        ((u64::from(cfg.qkv_dim()) * h + u64::from(cfg.q_dim()) * h + 3 * inter * h) * 55) / 100;
    let lm_vocab = if has_own_lm_head {
        u64::from(cfg.active_lm_head_vocab)
    } else if cfg.vocab_size > DEFAULT_DFLASH2_PRUNED_VOCAB {
        u64::from(DEFAULT_DFLASH2_PRUNED_VOCAB)
    } else {
        0
    };
    l * layer_w + (lm_vocab * h * 55) / 100 + 256 * 1024 * 1024
}

fn has_arch_substr(cfg: &RawHfConfig, substr: &str) -> bool {
    cfg.architectures
        .as_deref()
        .is_some_and(|a| a.iter().any(|s| s.to_ascii_lowercase().contains(substr)))
}

pub(crate) fn has_dflash2_config_markers(cfg: &RawHfConfig) -> bool {
    cfg.dflash_config.is_some()
        || cfg.mask_token_id.is_some()
        || cfg.block_size.is_some()
        || cfg.transformer_layer_config.is_some()
        || has_arch_substr(cfg, "dflash")
        || cfg
            .model_type
            .as_deref()
            .is_some_and(|s| s.to_ascii_lowercase().contains("dflash"))
}

pub(crate) fn has_eagle3_config_markers(cfg: &RawHfConfig) -> bool {
    cfg.eagle_config.is_some()
        || cfg.draft_vocab_size.is_some()
        || cfg.aux_hidden_state_layers.is_some()
        || has_arch_substr(cfg, "eagle")
}

/// Parses a 1-layer embedded MTP [`ModelConfig`] from `config.json`.
pub fn parse_embedded_mtp_config(
    hf_cfg: &Value,
    active_lm_head_vocab: u32,
) -> Result<ModelConfig, HfError> {
    parse_embedded_mtp_config_raw(&parse_raw_hf_config(hf_cfg)?, active_lm_head_vocab)
}

fn parse_embedded_mtp_config_raw(
    raw: &RawHfConfig,
    active_lm_head_vocab: u32,
) -> Result<ModelConfig, HfError> {
    let tcfg = raw_text(raw);
    let mtp_cfg = tcfg.mtp.as_ref();
    let head_dim = req_u32(tcfg.head_dim, "head_dim")?;
    let moe_intermediate_size = req_u32(tcfg.moe_intermediate_size, "moe_intermediate_size")?;
    let num_experts = req_u32(tcfg.num_experts, "num_experts")?;

    let cfg = ModelConfig {
        family: if num_experts > 0 {
            ModelFamily::FlashNextMoe
        } else {
            ModelFamily::Qwen38Dense
        },
        num_hidden_layers: mtp_cfg
            .and_then(|m| m.num_hidden_layers)
            .or(tcfg.mtp_num_hidden_layers)
            .unwrap_or(1),
        hidden_size: req_u32(tcfg.hidden_size, "hidden_size")?,
        intermediate_size: moe_intermediate_size,
        num_attention_heads: req_u32(tcfg.num_attention_heads, "num_attention_heads")?,
        num_key_value_heads: req_u32(tcfg.num_key_value_heads, "num_key_value_heads")?,
        head_dim,
        vocab_size: req_u32(tcfg.vocab_size, "vocab_size")?,
        active_lm_head_vocab,
        max_position_embeddings: tcfg.max_position_embeddings.unwrap_or(1_048_576),
        rms_norm_eps: tcfg.rms_norm_eps.map_or(1e-6, |v| v as f32),
        rope_theta: raw_rope_theta(tcfg, mtp_cfg.and_then(|m| m.rope_theta), 10_000_000.0),
        tie_word_embeddings: false,
        mixer: TokenMixerConfig {
            has_qk_norm: true,
            full_attn_stride: 1,
            gdn_num_k_heads: tcfg.linear_num_key_heads.unwrap_or(16),
            gdn_num_v_heads: tcfg.linear_num_value_heads.unwrap_or(32),
            gdn_head_dim: tcfg.linear_value_head_dim.unwrap_or(128),
            gdn_conv_k: tcfg.linear_conv_kernel_dim.unwrap_or(4),
            partial_rotary_dim: raw_partial_rotary_dim(tcfg, head_dim),
            attn_gate_type: AttnGateType::Sigmoid,
            qsa_indexer_heads: tcfg.indexer_n_heads.unwrap_or(4),
            qsa_indexer_head_dim: tcfg.indexer_head_dim.unwrap_or(128),
            qsa_compress: tcfg.indexer_compress_ratio.unwrap_or(4),
            qsa_budget: tcfg.indexer_budget.unwrap_or(2048),
            ..Default::default()
        },
        residual: ResidualConfig {
            hc_count: tcfg.hc_count.unwrap_or(4),
            hc_lowrank: tcfg.hc_lowrank.unwrap_or(256),
            ..Default::default()
        },
        moe: MoeConfig {
            num_experts,
            num_experts_per_tok: req_u32(super::manifest::raw_top_k(tcfg), "num_experts_per_tok")?,
            moe_intermediate_size,
            norm_topk_prob: tcfg.norm_topk_prob.unwrap_or(true),
            decoder_sparse_step: 1,
            num_shared_experts: 1,
            shared_inter: tcfg.shared_expert_intermediate_size.unwrap_or(512),
            ..Default::default()
        },
        ..ModelConfig::default()
    };
    cfg.validate()?;
    Ok(cfg)
}

/// Loads a pruned vocabulary map from `tokenizer.json` or embedded GGUF `tokenizer.ggml.tokens`.
pub(crate) fn load_pruned_vocab_from_dirs(
    primary_dir: &Path,
    fallback_dir: &Path,
    full_vocab: usize,
    eff_pruned: usize,
    bilingual_min: usize,
    cjk_ratio: f64,
) -> Result<Vec<u32>, HfError> {
    let tok_path = [
        primary_dir.join("tokenizer.json"),
        fallback_dir.join("tokenizer.json"),
    ]
    .into_iter()
    .find(|p| p.is_file());
    if let Some(tp) = tok_path {
        let tok_json: serde_json::Value = serde_json::from_str(&std::fs::read_to_string(&tp)?)?;
        let strategy =
            (eff_pruned >= bilingual_min).then_some(crate::vocab::VocabPruneStrategy::Bilingual);
        Ok(crate::vocab::build_pruned_vocab_map(
            &tok_json,
            eff_pruned,
            full_vocab,
            strategy,
            cjk_ratio,
            true,
            &[],
        )?
        .0)
    } else if let Some(gguf_path) = [primary_dir, fallback_dir]
        .into_iter()
        .find(|p| crate::gguf::is_gguf_model_path(p))
    {
        let gguf = crate::gguf::GgufLoader::open(gguf_path)?;
        if let Some(tokens) = gguf.kv_str_array("tokenizer.ggml.tokens") {
            let mut extra_pinned = Vec::new();
            if let Some(types) = gguf
                .kv_val("tokenizer.ggml.token_type")
                .and_then(crate::gguf::GgufValue::to_i32_vec)
            {
                for (i, &tt) in types.iter().enumerate() {
                    if tt == 3 || tt == 4 {
                        extra_pinned.push(i as u32);
                    }
                }
            }
            let ratio = if eff_pruned >= bilingual_min {
                cjk_ratio
            } else {
                0.0
            };
            crate::vocab::build_pruned_vocab_map_from_gguf_tokens(
                tokens,
                eff_pruned,
                full_vocab,
                ratio,
                &extra_pinned,
            )
        } else {
            Ok((0..eff_pruned as u32).collect())
        }
    } else {
        Ok((0..eff_pruned as u32).collect())
    }
}

/// Builds a deterministic pruned `draft_id -> target_id` vocabulary map of up to `pruned_vocab`
/// entries using `tokenizer.json` or GGUF tokens from `draft_dir` or `target_dir` (Bilingual 25% CJK).
pub fn load_pruned_draft_vocab_map(
    draft_dir: &Path,
    target_dir: &Path,
    full_vocab: usize,
    pruned_vocab: usize,
) -> Result<Option<Vec<u32>>, HfError> {
    let eff_pruned = pruned_vocab.min(full_vocab) & !63;
    if eff_pruned < 64 || eff_pruned >= full_vocab {
        return Ok(None);
    }
    Ok(Some(load_pruned_vocab_from_dirs(
        draft_dir, target_dir, full_vocab, eff_pruned, 32_768, 0.25,
    )?))
}

/// Parsed embedded 1-layer MTP configuration, FP8 scale block size, and optional pruned vocabulary map.
#[derive(Debug, Clone)]
pub struct EmbeddedMtpManifest {
    /// Validated 1-layer embedded MTP model configuration.
    pub config: ModelConfig,
    /// Blockwise FP8 scale granularity `(block_rows, block_cols)`.
    pub fp8_block: (usize, usize),
    /// Optional pruned vocabulary IDs (`empty` when using the full target vocabulary).
    pub vocab_map: Vec<u32>,
}

/// Loads an embedded 1-layer MTP [`EmbeddedMtpManifest`] directly from HF `config.json` +
/// `tokenizer.json` or from a GGUF checkpoint header (`blk.{nl}.nextn.*`).
pub fn load_embedded_mtp_manifest_and_vocab(
    mtp_dir: &Path,
    target_dir: &Path,
    full_vocab: usize,
    default_pruned_vocab: usize,
    cjk_ratio: f64,
) -> Result<EmbeddedMtpManifest, HfError> {
    let pruned_vocab = default_pruned_vocab.min(full_vocab) & !63;
    let vocab_map = if pruned_vocab < full_vocab {
        load_pruned_vocab_from_dirs(
            mtp_dir,
            target_dir,
            full_vocab,
            pruned_vocab,
            default_pruned_vocab,
            cjk_ratio,
        )?
    } else {
        Vec::new()
    };
    let active_vocab = if vocab_map.is_empty() {
        full_vocab
    } else {
        vocab_map.len()
    };
    if crate::gguf::is_gguf_model_path(mtp_dir) || crate::gguf::is_gguf_model_path(target_dir) {
        let gguf_path = if crate::gguf::is_gguf_model_path(mtp_dir) {
            mtp_dir
        } else {
            target_dir
        };
        let gguf = crate::gguf::GgufLoader::open(gguf_path)?;
        let meta = crate::gguf::config::parse_gguf_arch_meta(&gguf)?;
        let mut config = meta.config;
        config.num_hidden_layers = 1;
        config.active_lm_head_vocab = active_vocab as u32;
        config.tie_word_embeddings = false;
        config.mixer.full_attn_stride = 1;
        config.mixer.has_qk_norm = true;
        config.residual.ple_layer = 0;
        config.residual.ple_ngram = 0;
        config.residual.ple_heads = 0;
        config.residual.ple_dim = 0;
        config.validate()?;
        return Ok(EmbeddedMtpManifest {
            config,
            fp8_block: (128, 128),
            vocab_map,
        });
    }
    let cfg_dir = if mtp_dir.join("config.json").is_file() {
        mtp_dir
    } else {
        target_dir
    };
    let raw = parse_raw_hf_config(&read_config_json(cfg_dir)?)?;
    let fp8_block = raw_fp8_block_size(&raw);
    Ok(EmbeddedMtpManifest {
        config: parse_embedded_mtp_config_raw(&raw, active_vocab as u32)?,
        fp8_block,
        vocab_map,
    })
}

#[cfg(test)]
mod tests {
    use super::{estimate_embedded_mtp_vram, should_offload_embedded_mtp_experts};
    use xedeek_core::ModelConfig;

    #[test]
    fn estimate_embedded_mtp_vram_uses_pruned_vocab_and_exact_quant_specs() {
        const MIB: u64 = 1024 * 1024;
        let mut cfg = ModelConfig::qwen4_35b_a3b();
        cfg.normalize_active_vocab();
        assert_eq!(cfg.active_lm_head_vocab, 248_320);
        assert!(!should_offload_embedded_mtp_experts(&cfg));
        let reserve = estimate_embedded_mtp_vram(&cfg);
        assert!(
            (560 * MIB..=610 * MIB).contains(&reserve),
            "expected tight native MTP reserve in 560..=610 MiB, got {} MiB",
            reserve / MIB
        );
    }

    #[test]
    fn mtp_180b_offloads_512e_experts_to_reclaim_target_vram() {
        const MIB: u64 = 1024 * 1024;
        let mut cfg = ModelConfig::qwen4_35b_a3b();
        cfg.num_hidden_layers = 48;
        cfg.hidden_size = 2560;
        cfg.num_attention_heads = 24;
        cfg.num_key_value_heads = 2;
        cfg.moe.num_experts = 512;
        cfg.moe.moe_intermediate_size = 640;
        cfg.moe.shared_inter = 640;
        assert!(should_offload_embedded_mtp_experts(&cfg));
        let reserve = estimate_embedded_mtp_vram(&cfg);
        assert!(
            (170 * MIB..=230 * MIB).contains(&reserve),
            "expected CPU-offloaded 180B native MTP reserve in 170..=230 MiB, got {} MiB",
            reserve / MIB
        );
    }
}
