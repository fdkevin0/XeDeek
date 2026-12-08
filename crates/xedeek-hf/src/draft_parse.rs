//! Speculative draft-model manifest inspection (`DFlash2`, `EAGLE-3`, and `Qwen4` native MTP).

use std::fs;
use std::path::Path;

use serde_json::Value;
use xedeek_core::quant::w3a16::W3A16G64Spec;
use xedeek_core::quant::w4a16::W4A16G128Spec;
use xedeek_core::{
    AttnGateType, DFlash2Config, ModelConfig, ModelFamily, TensorDType, EAGLE3_MAX_AUX_LAYERS,
};

use crate::error::HfError;
use crate::manifest::{
    compute_hf_dir_fingerprint, opt_bool, opt_f32, opt_f64, opt_u32, parse_fp8_block_size, req_u32,
    sum_safetensors_bytes, HfDirManifest, HfDraftFamily,
};
use crate::prequant::{MoeQuantMode, PreQuantFormat};
use crate::safetensors::SafetensorsLoader;

pub(crate) fn inspect_dflash2_dir(hf_dir: &Path) -> Result<HfDirManifest, HfError> {
    let cfg_raw: Value = serde_json::from_str(&fs::read_to_string(hf_dir.join("config.json"))?)?;
    let loader = SafetensorsLoader::open(hf_dir)?;
    let dcfg = cfg_raw
        .get("dflash_config")
        .or_else(|| cfg_raw.get("draft_config"))
        .unwrap_or(&cfg_raw);
    let tcfg = cfg_raw
        .get("transformer_layer_config")
        .or_else(|| dcfg.get("transformer_layer_config"))
        .unwrap_or(&cfg_raw);

    let get_u32 = |k: &str| {
        opt_u32(tcfg, k)
            .or_else(|| opt_u32(dcfg, k))
            .or_else(|| opt_u32(&cfg_raw, k))
    };
    let get_f32 = |k: &str| {
        opt_f32(tcfg, k)
            .or_else(|| opt_f32(dcfg, k))
            .or_else(|| opt_f32(&cfg_raw, k))
    };

    let num_hidden_layers = get_u32("num_hidden_layers")
        .or_else(|| get_u32("num_draft_layers"))
        .unwrap_or(5);
    let hidden_size = get_u32("hidden_size")
        .ok_or_else(|| HfError::InvalidInput("DFlash config.json missing hidden_size".into()))?;
    let intermediate_size = get_u32("intermediate_size").ok_or_else(|| {
        HfError::InvalidInput("DFlash config.json missing intermediate_size".into())
    })?;
    let num_attention_heads = get_u32("num_attention_heads").ok_or_else(|| {
        HfError::InvalidInput("DFlash config.json missing num_attention_heads".into())
    })?;
    let num_key_value_heads = get_u32("num_key_value_heads").unwrap_or(num_attention_heads);
    let head_dim = get_u32("head_dim").unwrap_or(hidden_size / num_attention_heads.max(1));
    let vocab_size = get_u32("vocab_size").unwrap_or(151_936);

    let lm_head_key = loader.find_first(&["lm_head.weight", "draft_model.lm_head.weight"]);
    let active_lm_head_vocab = if let Some(k) = lm_head_key {
        let (_, _, info) = loader.tensor_info(k)?;
        info.shape.first().copied().unwrap_or(vocab_size as usize) as u32
    } else {
        vocab_size
    };

    let aux_arr_val = dcfg
        .get("target_layer_ids")
        .or_else(|| cfg_raw.get("target_layer_ids"))
        .or_else(|| dcfg.get("aux_layer_ids"))
        .or_else(|| cfg_raw.get("aux_layer_ids"));
    let mut aux_layer_ids = [0u32; EAGLE3_MAX_AUX_LAYERS];
    let mut num_aux_layers = 0u32;
    if let Some(Value::Array(arr)) = aux_arr_val {
        if arr.len() > EAGLE3_MAX_AUX_LAYERS {
            return Err(HfError::InvalidInput(format!(
                "DFlash config.json has {} target_layer_ids, exceeding max supported {}",
                arr.len(),
                EAGLE3_MAX_AUX_LAYERS
            )));
        }
        for (i, v) in arr.iter().enumerate() {
            if let Some(id) = v.as_u64() {
                aux_layer_ids[i] = id as u32;
                num_aux_layers += 1;
            }
        }
    }

    let sel_a = loader.find_first(&[
        "candidate_selector.predecessor_codebook",
        "candidate_selector.codebook_a.weight",
        "candidate_selector.A.weight",
        "selector.A.weight",
    ]);
    let sel_b = loader.find_first(&[
        "candidate_selector.successor_codebook",
        "candidate_selector.codebook_b.weight",
        "candidate_selector.B.weight",
        "selector.B.weight",
    ]);
    let has_selector = sel_a.is_some() && sel_b.is_some();
    let selector_rank = if let Some(k) = sel_a.filter(|_| has_selector) {
        let (_, _, info) = loader.tensor_info(k)?;
        info.shape.get(1).copied().unwrap_or(0) as u32
    } else {
        0
    };
    let has_gated_conv = loader
        .tensor_names()
        .iter()
        .any(|k| k.contains("attention_conv.") || k.contains("mlp_conv."));

    let rope_theta = get_f32("rope_theta")
        .or_else(|| {
            tcfg.get("rope_parameters")
                .or_else(|| dcfg.get("rope_parameters"))
                .or_else(|| cfg_raw.get("rope_parameters"))
                .and_then(|rp| opt_f32(rp, "rope_theta"))
        })
        .or_else(|| {
            tcfg.get("rope_scaling")
                .or_else(|| dcfg.get("rope_scaling"))
                .or_else(|| cfg_raw.get("rope_scaling"))
                .and_then(|rs| opt_f32(rs, "rope_theta"))
        })
        .unwrap_or(1_000_000.0);

    let config = ModelConfig {
        family: ModelFamily::Qwen3Dense,
        num_hidden_layers,
        hidden_size,
        intermediate_size,
        num_attention_heads,
        num_key_value_heads,
        head_dim,
        vocab_size,
        active_lm_head_vocab,
        max_position_embeddings: get_u32("max_position_embeddings").unwrap_or(40_960),
        rms_norm_eps: get_f32("rms_norm_eps").unwrap_or(1e-6),
        rope_theta,
        has_qk_norm: true,
        num_aux_layers,
        aux_layer_ids,
        ..ModelConfig::default()
    };

    let dflash2 = DFlash2Config {
        block_size: get_u32("block_size").unwrap_or(16),
        conv_group_size: if has_gated_conv {
            get_u32("conv_group_size").unwrap_or(16)
        } else {
            0
        },
        sliding_window: get_u32("sliding_window").unwrap_or(2048),
        selector_rank,
        selector_top_k: if has_selector {
            get_u32("selector_top_k").unwrap_or(16)
        } else {
            0
        },
        has_selector,
        mask_token_id: get_u32("mask_token_id").unwrap_or(151_669),
        has_gated_conv,
        causal_block_mask: opt_bool(dcfg, "causal_block")
            .or_else(|| opt_bool(&cfg_raw, "causal_block"))
            .unwrap_or(false),
    };

    let reserve = estimate_dflash2_vram(&config, lm_head_key.is_some());
    Ok(HfDirManifest {
        model_dir: hf_dir.to_path_buf(),
        config,
        family: ModelFamily::Qwen3Dense,
        draft_family: Some(HfDraftFamily::DFlash2),
        dflash2: Some(dflash2),
        prequant: PreQuantFormat::None,
        moe_quant: MoeQuantMode::W4a16G128,
        lm_head_dtype: TensorDType::W4A16G128,
        gu_dtype: TensorDType::W4A16G128,
        dn_dtype: TensorDType::W4A16G128,
        fp8_block_size: (128, 128),
        layer_prefix: detect_dflash_layer_prefix(&loader),
        has_vision: false,
        has_embedded_mtp: false,
        has_dspark_mtp: false,
        has_real_ple: false,
        ple_meta: None,
        layer_dhc: Vec::new(),
        final_dhc: None,
        total_safetensors_bytes: sum_safetensors_bytes(hf_dir),
        draft_reserve_bytes: reserve,
        fingerprint: compute_hf_dir_fingerprint(hf_dir)?,
    })
}

pub(crate) fn inspect_eagle3_dir(hf_dir: &Path) -> Result<HfDirManifest, HfError> {
    let cfg_raw: Value = serde_json::from_str(&fs::read_to_string(hf_dir.join("config.json"))?)?;
    let loader = SafetensorsLoader::open(hf_dir)?;
    let tcfg = cfg_raw.get("text_config").unwrap_or(&cfg_raw);
    let hidden_size = opt_u32(tcfg, "hidden_size")
        .or_else(|| opt_u32(&cfg_raw, "hidden_size"))
        .ok_or_else(|| HfError::InvalidInput("EAGLE-3 config.json missing hidden_size".into()))?;
    let intermediate_size = opt_u32(tcfg, "intermediate_size")
        .or_else(|| opt_u32(&cfg_raw, "intermediate_size"))
        .ok_or_else(|| {
            HfError::InvalidInput("EAGLE-3 config.json missing intermediate_size".into())
        })?;
    let num_attention_heads = opt_u32(tcfg, "num_attention_heads")
        .or_else(|| opt_u32(&cfg_raw, "num_attention_heads"))
        .ok_or_else(|| {
            HfError::InvalidInput("EAGLE-3 config.json missing num_attention_heads".into())
        })?;
    let num_key_value_heads = opt_u32(tcfg, "num_key_value_heads")
        .or_else(|| opt_u32(&cfg_raw, "num_key_value_heads"))
        .unwrap_or(num_attention_heads);
    let head_dim = opt_u32(tcfg, "head_dim")
        .or_else(|| opt_u32(&cfg_raw, "head_dim"))
        .unwrap_or(hidden_size / num_attention_heads.max(1));
    let vocab_size = opt_u32(tcfg, "vocab_size")
        .or_else(|| opt_u32(&cfg_raw, "vocab_size"))
        .unwrap_or(151_936);
    let draft_vocab = opt_u32(tcfg, "draft_vocab_size")
        .or_else(|| opt_u32(&cfg_raw, "draft_vocab_size"))
        .unwrap_or(vocab_size);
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
    let (_, _, fc_info) = loader.tensor_info(fc_key)?;
    let num_aux_layers = (fc_info
        .shape
        .get(1)
        .copied()
        .unwrap_or(3 * hidden_size as usize)
        / hidden_size.max(1) as usize)
        .clamp(1, EAGLE3_MAX_AUX_LAYERS) as u32;

    let mut aux_layer_ids = [0u32; EAGLE3_MAX_AUX_LAYERS];
    if let Some(Value::Array(arr)) = cfg_raw
        .get("eagle_config")
        .and_then(|e| e.get("aux_hidden_state_layers"))
        .or_else(|| cfg_raw.get("aux_hidden_state_layers"))
    {
        for (i, v) in arr.iter().take(EAGLE3_MAX_AUX_LAYERS).enumerate() {
            if let Some(id) = v.as_u64() {
                aux_layer_ids[i] = id as u32;
            }
        }
    }

    let norm_before_residual = opt_bool(&cfg_raw, "norm_before_residual")
        .or_else(|| {
            cfg_raw
                .get("eagle_config")
                .and_then(|e| opt_bool(e, "norm_before_residual"))
        })
        .unwrap_or(true);

    let config = ModelConfig {
        family: ModelFamily::Eagle3Draft,
        num_hidden_layers: 1,
        hidden_size,
        intermediate_size,
        num_attention_heads,
        num_key_value_heads,
        head_dim,
        vocab_size,
        active_lm_head_vocab: draft_vocab,
        max_position_embeddings: opt_u32(tcfg, "max_position_embeddings").unwrap_or(40_960),
        rms_norm_eps: opt_f32(tcfg, "rms_norm_eps").unwrap_or(1e-6),
        rope_theta: opt_f32(tcfg, "rope_theta").unwrap_or(1_000_000.0),
        norm_before_residual,
        has_qk_norm,
        qkv_input_dim: 2 * hidden_size,
        num_aux_layers,
        aux_layer_ids,
        ..ModelConfig::default()
    };

    let w_bytes = (u64::from(draft_vocab) * u64::from(hidden_size)) / 2 + 128 * 1024 * 1024;
    Ok(HfDirManifest {
        model_dir: hf_dir.to_path_buf(),
        config,
        family: ModelFamily::Eagle3Draft,
        draft_family: Some(HfDraftFamily::Eagle3),
        dflash2: None,
        prequant: PreQuantFormat::None,
        moe_quant: MoeQuantMode::W4a16G128,
        lm_head_dtype: TensorDType::W4A16G128,
        gu_dtype: TensorDType::W4A16G128,
        dn_dtype: TensorDType::W4A16G128,
        fp8_block_size: (128, 128),
        layer_prefix: "midlayer.".to_owned(),
        has_vision: false,
        has_embedded_mtp: false,
        has_dspark_mtp: false,
        has_real_ple: false,
        ple_meta: None,
        layer_dhc: Vec::new(),
        final_dhc: None,
        total_safetensors_bytes: sum_safetensors_bytes(hf_dir),
        draft_reserve_bytes: w_bytes,
        fingerprint: compute_hf_dir_fingerprint(hf_dir)?,
    })
}

fn detect_dflash_layer_prefix(loader: &SafetensorsLoader) -> String {
    for cand in ["layers.", "model.layers.", "draft_model.layers."] {
        if loader.has(&format!("{cand}0.input_layernorm.weight")) {
            return cand.to_owned();
        }
    }
    "layers.".to_owned()
}

const DEFAULT_QWEN4_MTP_PRUNED_VOCAB: u32 = 32_768;

/// Returns `true` when Qwen4-style MTP's 1-layer routed expert bank should remain in host DDR5 RAM
/// (`xedeek_cpu_moe`) rather than GPU VRAM.
///
/// Reclaims `~1.06 GiB` of GPU VRAM on single-GPU `180B+` (`E=512`) spills for extra Target
/// hot-expert slots across every Target layer, while keeping `<= 35B` models 100% GPU-resident.
pub fn should_offload_qwen4_mtp_experts(cfg: &ModelConfig) -> bool {
    const SINGLE_LAYER_THRESHOLD_BYTES: u64 = 768 * 1024 * 1024;
    const TARGET_TOTAL_THRESHOLD_BYTES: u64 = 16 * 1024 * 1024 * 1024;

    let e = cfg.num_experts as usize;
    let h = cfg.hidden_size as usize;
    let inter = cfg.moe_intermediate_size as usize;
    if e == 0 || h == 0 || inter == 0 {
        return false;
    }
    let single_layer = (e
        * (W3A16G64Spec::qweights_bytes(2 * inter, h)
            + W3A16G64Spec::scales_bytes(2 * inter, h)
            + W4A16G128Spec::total_weight_bytes(h, inter))) as u64;
    single_layer > SINGLE_LAYER_THRESHOLD_BYTES
        || u64::from(cfg.num_hidden_layers).saturating_mul(single_layer)
            > TARGET_TOTAL_THRESHOLD_BYTES
}

pub(crate) fn estimate_qwen4_mtp_vram(cfg: &ModelConfig) -> u64 {
    let e = cfg.num_experts as usize;
    let h = cfg.hidden_size as usize;
    let inter = cfg.moe_intermediate_size as usize;
    // `mtp_loader.rs` always prunes the MTP draft LM head to `DEFAULT_QWEN4_MTP_PRUNED_VOCAB`
    // (`32768`, aligned down to a multiple of 64) when the target vocabulary is larger.
    let v = (cfg.vocab_size.max(cfg.active_lm_head_vocab) as usize)
        .min(DEFAULT_QWEN4_MTP_PRUNED_VOCAB as usize)
        .max(64);
    let (gu, dn) = if should_offload_qwen4_mtp_experts(cfg) {
        (0, 0)
    } else {
        (
            e * (W3A16G64Spec::qweights_bytes(2 * inter, h)
                + W3A16G64Spec::scales_bytes(2 * inter, h)),
            e * W4A16G128Spec::total_weight_bytes(h, inter),
        )
    };
    let lm = W4A16G128Spec::total_weight_bytes(v, h);
    let fc = 2 * W4A16G128Spec::total_weight_bytes(h, h);
    let q_dim = cfg.q_dim() as usize;
    let qkv_dim = cfg.qkv_dim() as usize;
    let qsa = W4A16G128Spec::total_weight_bytes(qkv_dim, h)
        + W4A16G128Spec::total_weight_bytes(q_dim, h)
        + W4A16G128Spec::total_weight_bytes(h, q_dim);
    let shared_inter = cfg.shared_inter as usize;
    let shared = if shared_inter > 0 {
        W4A16G128Spec::total_weight_bytes(2 * shared_inter, h)
            + W4A16G128Spec::total_weight_bytes(h, shared_inter)
            + h * 2
    } else {
        0
    };
    let router = e * h * 2 + e * 4;
    // Covers 3x W4 DHC (~6.5 MiB), 1-layer Q8_0 QSA KV up to 16K (~17 MiB), scratch (~2 MiB), and arena slack.
    let dhc_kv_scratch = 32 * 1024 * 1024;
    (gu + dn + lm + fc + qsa + shared + router + dhc_kv_scratch) as u64
}

const DEFAULT_DFLASH2_PRUNED_VOCAB: u32 = 32_768;

fn estimate_dflash2_vram(cfg: &ModelConfig, has_own_lm_head: bool) -> u64 {
    let l = u64::from(cfg.num_hidden_layers);
    let h = u64::from(cfg.hidden_size);
    let inter = u64::from(cfg.intermediate_size);
    let qkv = u64::from(cfg.qkv_dim());
    let layer_w = ((qkv * h + u64::from(cfg.q_dim()) * h + 3 * inter * h) * 55) / 100;
    let lm_vocab = if has_own_lm_head {
        u64::from(cfg.active_lm_head_vocab)
    } else if cfg.vocab_size > DEFAULT_DFLASH2_PRUNED_VOCAB {
        u64::from(DEFAULT_DFLASH2_PRUNED_VOCAB)
    } else {
        0
    };
    let lm = (lm_vocab * h * 55) / 100;
    l * layer_w + lm + 256 * 1024 * 1024
}

pub(crate) fn has_dflash2_config_markers(cfg: &Value) -> bool {
    if cfg.get("dflash_config").is_some()
        || cfg.get("mask_token_id").is_some()
        || cfg.get("block_size").is_some()
        || cfg.get("transformer_layer_config").is_some()
    {
        return true;
    }
    if let Some(arch) = cfg.get("architectures").and_then(Value::as_array) {
        if arch
            .iter()
            .filter_map(Value::as_str)
            .any(|s| s.to_ascii_lowercase().contains("dflash"))
        {
            return true;
        }
    }
    cfg.get("model_type")
        .and_then(Value::as_str)
        .is_some_and(|s| s.to_ascii_lowercase().contains("dflash"))
}

pub(crate) fn has_eagle3_config_markers(cfg: &Value) -> bool {
    if cfg.get("eagle_config").is_some()
        || cfg.get("draft_vocab_size").is_some()
        || cfg.get("aux_hidden_state_layers").is_some()
    {
        return true;
    }
    if let Some(arch) = cfg.get("architectures").and_then(Value::as_array) {
        if arch
            .iter()
            .filter_map(Value::as_str)
            .any(|s| s.to_ascii_lowercase().contains("eagle"))
        {
            return true;
        }
    }
    false
}

/// Parses a 1-layer Qwen4 Native MTP [`ModelConfig`] from `config.json`.
///
/// # Errors
///
/// Returns [`HfError`] on missing keys or invalid dimensions.
pub fn parse_qwen4_mtp_config(
    hf_cfg: &Value,
    active_lm_head_vocab: u32,
) -> Result<ModelConfig, HfError> {
    let tcfg = hf_cfg.get("text_config").unwrap_or(hf_cfg);
    let empty = Value::Object(serde_json::Map::new());
    let rope_p = tcfg.get("rope_parameters").unwrap_or(&empty);
    let mtp_cfg = tcfg.get("mtp").unwrap_or(&empty);

    let head_dim = req_u32(tcfg, "head_dim")?;
    let partial_factor = opt_f64(tcfg, "partial_rotary_factor")
        .or_else(|| opt_f64(rope_p, "partial_rotary_factor"))
        .unwrap_or(0.25);
    let partial_rotary_dim = (f64::from(head_dim) * partial_factor).round_ties_even() as u32;

    let num_hidden_layers = opt_u32(mtp_cfg, "num_hidden_layers")
        .or_else(|| opt_u32(tcfg, "mtp_num_hidden_layers"))
        .unwrap_or(1);
    let hidden_size = req_u32(tcfg, "hidden_size")?;
    let moe_intermediate_size = req_u32(tcfg, "moe_intermediate_size")?;
    let num_attention_heads = req_u32(tcfg, "num_attention_heads")?;
    let num_key_value_heads = req_u32(tcfg, "num_key_value_heads")?;
    let vocab_size = req_u32(tcfg, "vocab_size")?;
    let num_experts = req_u32(tcfg, "num_experts")?;
    let num_experts_per_tok = req_u32(tcfg, "num_experts_per_tok")?;
    let rope_theta = opt_f64(mtp_cfg, "rope_theta")
        .or_else(|| opt_f64(rope_p, "rope_theta"))
        .or_else(|| opt_f64(tcfg, "rope_theta"))
        .unwrap_or(10_000_000.0) as f32;
    let rms_norm_eps = opt_f32(tcfg, "rms_norm_eps").unwrap_or(1e-6);
    let norm_topk_prob = opt_bool(tcfg, "norm_topk_prob").unwrap_or(true);

    let cfg = ModelConfig {
        family: if num_experts > 0 {
            ModelFamily::FlashNextMoe
        } else {
            ModelFamily::Qwen38Dense
        },
        num_hidden_layers,
        hidden_size,
        intermediate_size: moe_intermediate_size,
        num_attention_heads,
        num_key_value_heads,
        head_dim,
        vocab_size,
        active_lm_head_vocab,
        max_position_embeddings: opt_u32(tcfg, "max_position_embeddings").unwrap_or(1_048_576),
        rms_norm_eps,
        rope_theta,
        tie_word_embeddings: false,
        has_qk_norm: true,
        num_experts,
        num_experts_per_tok,
        moe_intermediate_size,
        norm_topk_prob,
        decoder_sparse_step: 1,
        num_shared_experts: 1,
        full_attn_stride: 1,
        gdn_num_k_heads: opt_u32(tcfg, "linear_num_key_heads").unwrap_or(16),
        gdn_num_v_heads: opt_u32(tcfg, "linear_num_value_heads").unwrap_or(32),
        gdn_head_dim: opt_u32(tcfg, "linear_value_head_dim").unwrap_or(128),
        gdn_conv_k: opt_u32(tcfg, "linear_conv_kernel_dim").unwrap_or(4),
        partial_rotary_dim,
        attn_gate_type: AttnGateType::Sigmoid,
        qsa_indexer_heads: opt_u32(tcfg, "indexer_n_heads").unwrap_or(4),
        qsa_indexer_head_dim: opt_u32(tcfg, "indexer_head_dim").unwrap_or(128),
        qsa_compress: opt_u32(tcfg, "indexer_compress_ratio").unwrap_or(4),
        qsa_budget: opt_u32(tcfg, "indexer_budget").unwrap_or(2048),
        hc_count: opt_u32(tcfg, "hc_count").unwrap_or(4),
        hc_lowrank: opt_u32(tcfg, "hc_lowrank").unwrap_or(256),
        shared_inter: opt_u32(tcfg, "shared_expert_intermediate_size").unwrap_or(512),
        ple_layer: 0,
        ple_ngram: 0,
        ple_heads: 0,
        ple_dim: 0,
        ..ModelConfig::default()
    };
    cfg.validate()?;
    Ok(cfg)
}

/// Parsed Qwen4 Native MTP configuration, FP8 scale block size, and optional pruned vocabulary map.
#[derive(Debug, Clone)]
pub struct Qwen4MtpManifest {
    /// Validated 1-layer Qwen4 MTP model configuration.
    pub config: ModelConfig,
    /// Blockwise FP8 scale granularity `(block_rows, block_cols)`.
    pub fp8_block: (usize, usize),
    /// Optional pruned vocabulary IDs (`empty` when using the full target vocabulary).
    pub vocab_map: Vec<u32>,
}

/// Loads Qwen4 Native MTP [`Qwen4MtpManifest`] directly from HF `config.json` and `tokenizer.json`.
///
/// # Errors
///
/// Returns [`HfError`] on missing/invalid JSON or invalid MTP config.
pub fn load_qwen4_mtp_manifest_and_vocab(
    mtp_dir: &Path,
    target_dir: &Path,
    full_vocab: usize,
    default_pruned_vocab: usize,
    cjk_ratio: f64,
) -> Result<Qwen4MtpManifest, HfError> {
    let cfg_path = if mtp_dir.join("config.json").is_file() {
        mtp_dir.join("config.json")
    } else {
        target_dir.join("config.json")
    };
    let hf_cfg: Value = serde_json::from_str(&fs::read_to_string(&cfg_path)?)?;
    let fp8_block = parse_fp8_block_size(&hf_cfg);

    let pruned_vocab = default_pruned_vocab.min(full_vocab) & !63;
    let tok_path = if mtp_dir.join("tokenizer.json").is_file() {
        Some(mtp_dir.join("tokenizer.json"))
    } else if target_dir.join("tokenizer.json").is_file() {
        Some(target_dir.join("tokenizer.json"))
    } else {
        None
    };
    let vocab_map: Vec<u32> = if pruned_vocab < full_vocab {
        if let Some(tp) = tok_path {
            let tok_json: Value = serde_json::from_str(&fs::read_to_string(&tp)?)?;
            let strategy = (pruned_vocab >= default_pruned_vocab)
                .then_some(crate::vocab::VocabPruneStrategy::Bilingual);
            crate::vocab::build_pruned_vocab_map(
                &tok_json,
                pruned_vocab,
                full_vocab,
                strategy,
                cjk_ratio,
                true,
                &[],
            )?
            .0
        } else {
            (0..pruned_vocab as u32).collect()
        }
    } else {
        Vec::new()
    };
    let active_vocab = if vocab_map.is_empty() {
        full_vocab
    } else {
        vocab_map.len()
    };
    let config = parse_qwen4_mtp_config(&hf_cfg, active_vocab as u32)?;
    Ok(Qwen4MtpManifest {
        config,
        fp8_block,
        vocab_map,
    })
}

#[cfg(test)]
mod tests {
    use super::{estimate_qwen4_mtp_vram, should_offload_qwen4_mtp_experts};
    use xedeek_core::ModelConfig;

    #[test]
    fn estimate_qwen4_mtp_vram_uses_pruned_vocab_and_exact_quant_specs() {
        const MIB: u64 = 1024 * 1024;
        let mut cfg = ModelConfig::qwen4_35b_a3b();
        cfg.normalize_active_vocab();
        assert_eq!(cfg.active_lm_head_vocab, 248_320);
        assert!(!should_offload_qwen4_mtp_experts(&cfg));

        let reserve = estimate_qwen4_mtp_vram(&cfg);
        // Actual Qwen4-35B-A3B MTP footprint is ~410 MiB (8K KV) to ~419 MiB (16K KV).
        assert!(
            (415 * MIB..=440 * MIB).contains(&reserve),
            "expected tight MTP reserve in 415..=440 MiB, got {} MiB",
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
        cfg.num_experts = 512;
        cfg.moe_intermediate_size = 640;
        cfg.shared_inter = 640;
        assert!(should_offload_qwen4_mtp_experts(&cfg));
        let reserve = estimate_qwen4_mtp_vram(&cfg);
        assert!(
            (95 * MIB..=140 * MIB).contains(&reserve),
            "expected CPU-offloaded 180B MTP reserve in 95..=140 MiB, got {} MiB",
            reserve / MIB
        );
    }
}
