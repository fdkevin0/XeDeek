//! Single-source-of-truth HuggingFace `config.json` + Safetensors header metadata inspector.
//!
//! Performs **Pass 1** inspection in `< 5 ms` without reading weight payload bytes:
//! - Detects [`ModelFamily`] and [`HfDraftFamily`] from `config.json` + safetensors header shapes.
//! - Parses [`ModelConfig`] and optional [`xedeek_core::DFlash2Config`] cleanly for every supported architecture.
//! - Extracts exact zero-copy PLE shard byte spans ([`HfPleMeta`]), Dynamic HC dimensions,
//!   vision weight presence, embedded MTP (`model_extra_tensors.safetensors` / `mtp.safetensors`)
//!   presence, VRAM reserve estimates, and deterministic directory fingerprints.

use std::fs;
use std::path::{Path, PathBuf};

use serde_json::Value;
use xedeek_core::quant::w4a16::W4A16G128Spec;
use xedeek_core::{AttnGateType, ModelConfig, ModelFamily, RopeYarnParams, TensorDType};

use crate::draft_parse::{
    estimate_qwen4_mtp_vram, has_dflash2_config_markers, has_eagle3_config_markers,
    inspect_dflash2_dir, inspect_eagle3_dir,
};
pub use crate::draft_parse::{
    load_qwen4_mtp_manifest_and_vocab, parse_qwen4_mtp_config, Qwen4MtpManifest,
};
pub use crate::manifest::{
    compute_hf_dir_fingerprint, parse_fp8_block_size, HfDirManifest, HfDraftFamily,
    HfDynamicHcMeta, HfPleDtype, HfPleMeta, HfPleShardSpan, PleRamQuant, EXPECTED_MTP_TENSORS,
    VISUAL_PREFIX,
};
use crate::manifest::{opt_bool, opt_f32, opt_f64, opt_u32, req_u32, sum_safetensors_bytes};
use crate::prequant::{
    detect_prequant_format, infer_prequant_moe_mode, loader_has_nvfp4, loader_has_prequant,
    MoeQuantMode, PreQuantFormat,
};
use crate::quant_ext::align_up_u64;
use crate::safetensors::{SafetensorsLoader, MTP_TENSORS_FILENAME};
use crate::HfError;

/// Auto-detects the XeDeek [`ModelFamily`] from a HuggingFace `config.json` value.
///
/// # Errors
///
/// Returns [`HfError::InvalidInput`] if `config.json` does not match a supported architecture.
pub fn detect_model_family(hf_cfg: &Value) -> Result<ModelFamily, HfError> {
    let tcfg = hf_cfg.get("text_config").unwrap_or(hf_cfg);

    let mut explicit_dense_only = false;
    if let Some(mtype) = tcfg
        .get("model_type")
        .or_else(|| hf_cfg.get("model_type"))
        .and_then(Value::as_str)
    {
        let lower = mtype.to_ascii_lowercase();
        if lower.starts_with("inkling") {
            return Ok(ModelFamily::InklingLoopedMoe);
        }
        if lower.starts_with("gpt_oss") {
            return Ok(ModelFamily::GptOssMoe);
        }
        if matches!(
            lower.as_str(),
            "glm4_moe_lite" | "deepseek_v3" | "deepseek_v2"
        ) {
            return Ok(ModelFamily::MlaMoe);
        }
        if matches!(lower.as_str(), "llama" | "mistral") {
            explicit_dense_only = true;
        } else if !lower.starts_with("qwen")
            && !lower.contains("eagle")
            && !lower.contains("dflash")
        {
            return Err(HfError::InvalidInput(format!(
                "unsupported HuggingFace model_type {mtype:?}"
            )));
        }
    }
    if tcfg.get("loop_config").is_some()
        || hf_cfg.get("loop_config").is_some()
        || opt_u32(tcfg, "loop_repeats").unwrap_or(1) > 1
        || opt_u32(tcfg, "loop_count").unwrap_or(1) > 1
    {
        return Ok(ModelFamily::InklingLoopedMoe);
    }

    let has_gdn = tcfg.get("linear_num_key_heads").is_some();
    let has_experts = tcfg.get("num_experts").and_then(Value::as_u64).unwrap_or(0) > 0;
    let has_flash_markers = tcfg.get("hc_count").is_some()
        || tcfg.get("ple_layer_ids").is_some()
        || tcfg.get("indexer_n_heads").is_some();

    if explicit_dense_only {
        if has_gdn || has_experts {
            return Err(HfError::InvalidInput(
                "llama/mistral checkpoints with MoE experts or linear attention are unsupported"
                    .into(),
            ));
        }
    } else {
        if has_gdn && (has_experts || has_flash_markers) {
            return Ok(ModelFamily::FlashNextMoe);
        }
        if has_gdn {
            return Ok(ModelFamily::Qwen38Dense);
        }
        if has_experts {
            return Ok(ModelFamily::HybridMoe);
        }
    }

    let has_dense_core = tcfg.get("num_hidden_layers").is_some()
        && tcfg.get("hidden_size").is_some()
        && tcfg.get("intermediate_size").is_some()
        && tcfg.get("num_attention_heads").is_some()
        && tcfg.get("num_key_value_heads").is_some()
        && tcfg.get("vocab_size").is_some();
    if has_dense_core {
        return Ok(ModelFamily::Qwen3Dense);
    }

    Err(HfError::InvalidInput(
        "could not detect supported XeDeek model family from config.json".into(),
    ))
}

/// Auto-detects the speculative drafter family ([`HfDraftFamily`]) from a local HuggingFace
/// checkpoint directory's `config.json` and `.safetensors` header metadata.
///
/// # Errors
///
/// Returns [`HfError`] if `hf_dir` is unreadable or does not match any supported drafter.
pub fn detect_draft_family(hf_dir: &Path) -> Result<HfDraftFamily, HfError> {
    if dir_has_dspark_mtp(hf_dir) {
        return Ok(HfDraftFamily::DsparkMtp);
    }
    if dir_has_embedded_mtp(hf_dir) {
        return Ok(HfDraftFamily::Qwen4Mtp);
    }
    let cfg_path = hf_dir.join("config.json");
    if !cfg_path.is_file() {
        return Err(HfError::MissingAsset(format!(
            "missing config.json in {}",
            hf_dir.display()
        )));
    }
    let hf_cfg: Value = serde_json::from_str(&fs::read_to_string(&cfg_path)?)?;

    if has_dflash2_config_markers(&hf_cfg) {
        return Ok(HfDraftFamily::DFlash2);
    }
    if has_eagle3_config_markers(&hf_cfg) {
        return Ok(HfDraftFamily::Eagle3);
    }

    let loader = SafetensorsLoader::open(hf_dir)?;
    let fc_name = loader.find_first(&["fc.weight", "model.fc.weight", "draft_model.fc.weight"]);
    let q_name = loader.find_first(&[
        "layers.0.self_attn.q_proj.weight",
        "midlayer.self_attn.q_proj.weight",
        "model.layers.0.self_attn.q_proj.weight",
        "draft_model.layers.0.self_attn.q_proj.weight",
    ]);

    if let (Some(fc_key), Some(q_key)) = (fc_name, q_name) {
        let (_, _, fc_info) = loader.tensor_info(fc_key)?;
        let (_, _, q_info) = loader.tensor_info(q_key)?;
        if fc_info.shape.len() == 2 && q_info.shape.len() == 2 {
            let hidden = fc_info.shape[0];
            if hidden > 0 && q_info.shape[1] == 2 * hidden {
                return Ok(HfDraftFamily::Eagle3);
            }
            if hidden > 0 && q_info.shape[1] == hidden {
                return Ok(HfDraftFamily::DFlash2);
            }
        }
    }

    Err(HfError::InvalidInput(format!(
        "could not detect supported drafter family (DFlash2, EAGLE-3, Qwen4-MTP, or DSpark-MTP) in {}",
        hf_dir.display()
    )))
}

/// Returns `true` if `hf_dir` contains Qwen3-VL / Qwen4 `model.visual.*` tensors.
#[must_use]
pub fn dir_has_vision_weights(hf_dir: &Path) -> bool {
    let Ok(loader) = SafetensorsLoader::open_path(hf_dir) else {
        return false;
    };
    loader
        .tensor_names()
        .iter()
        .any(|k| k.starts_with(VISUAL_PREFIX) || k.starts_with("visual."))
}

fn probe_linear_out_rows(
    loader: &SafetensorsLoader,
    prefix: &str,
) -> Result<Option<usize>, HfError> {
    let w_key = format!("{prefix}.weight");
    if loader.has(&w_key) {
        let (_, _, info) = loader.tensor_info(&w_key)?;
        return Ok(info.shape.first().copied());
    }
    let wp_key = format!("{prefix}.weight_packed");
    if loader.has(&wp_key) {
        let (_, _, info) = loader.tensor_info(&wp_key)?;
        return Ok(info.shape.first().copied());
    }
    let qw_key = format!("{prefix}.qweight");
    if loader.has(&qw_key) {
        let (_, _, info) = loader.tensor_info(&qw_key)?;
        return Ok(info.shape.get(1).copied());
    }
    Ok(None)
}

fn has_proj_tensor(loader: &SafetensorsLoader, prefix: &str) -> bool {
    loader.has(&format!("{prefix}.weight"))
        || loader.has(&format!("{prefix}.qweight"))
        || loader.has(&format!("{prefix}.weight_packed"))
}

fn loader_has_embedded_mtp(loader: &SafetensorsLoader) -> bool {
    let core_ok = EXPECTED_MTP_TENSORS
        .iter()
        .filter(|&&name| {
            name != "mtp.layers.0.mlp.experts.gate_up_proj"
                && name != "mtp.layers.0.mlp.experts.down_proj"
        })
        .all(|name| loader.has(name));
    if !core_ok {
        return false;
    }
    let fused_experts = loader.has("mtp.layers.0.mlp.experts.gate_up_proj")
        && loader.has("mtp.layers.0.mlp.experts.down_proj");
    let unfused_experts = has_proj_tensor(loader, "mtp.layers.0.mlp.experts.0.gate_proj")
        && has_proj_tensor(loader, "mtp.layers.0.mlp.experts.0.up_proj")
        && has_proj_tensor(loader, "mtp.layers.0.mlp.experts.0.down_proj");
    fused_experts || unfused_experts
}

/// Returns `true` if `hf_dir` contains Qwen4 Native `mtp.*` weights (including inside
/// auto-discovered `model_extra_tensors.safetensors`, with either fused 3D or unfused 2D
/// per-expert MoE tensors).
#[must_use]
pub fn dir_has_embedded_mtp(hf_dir: &Path) -> bool {
    let Ok(loader) = SafetensorsLoader::open(hf_dir) else {
        return false;
    };
    loader_has_embedded_mtp(&loader)
}

/// Returns `true` if `path` (either a directory containing `mtp.safetensors` or a `.safetensors`
/// file) contains Inkling-2-Mini 3-layer DSpark MTP weights.
#[must_use]
pub fn dir_has_dspark_mtp(path: &Path) -> bool {
    let st_path = if path.is_dir() {
        path.join(MTP_TENSORS_FILENAME)
    } else {
        path.to_path_buf()
    };
    if !st_path.is_file() {
        return false;
    }
    SafetensorsLoader::open_single_file(&st_path)
        .is_ok_and(|l| l.has("markov_head.markov_w1.weight") && l.has("fuse_weight"))
}

/// Returns `true` if a standalone `draft_model` path is configured (non-empty) or `model_dir`
/// contains embedded MTP (`Qwen4` native MTP or `Inkling-2-Mini` DSpark MTP) weights.
#[must_use]
pub fn has_available_draft(model_dir: &Path, draft_model: Option<&Path>) -> bool {
    if draft_model.is_some_and(|p| !p.as_os_str().is_empty()) {
        return true;
    }
    dir_has_embedded_mtp(model_dir) || dir_has_dspark_mtp(model_dir)
}

/// Resolves the tokenizer JSON path for `model_dir`.
///
/// Precedence:
/// 1. Explicit non-empty `override_path` (returned as-is).
/// 2. `<model_dir>/tokenizer.json` if present as a regular file.
/// 3. `<model_dir>/tokenizer-compat/tokenizer.json` if present as a regular file.
#[must_use]
pub fn resolve_tokenizer_path(model_dir: &Path, override_path: Option<&Path>) -> Option<PathBuf> {
    if let Some(path) = override_path.filter(|p| !p.as_os_str().is_empty()) {
        return Some(path.to_path_buf());
    }
    let primary = model_dir.join("tokenizer.json");
    if primary.is_file() {
        return Some(primary);
    }
    let compat = model_dir.join("tokenizer-compat").join("tokenizer.json");
    if compat.is_file() {
        return Some(compat);
    }
    None
}

/// Estimates the conservative GPU VRAM reserve (bytes) required for a speculative drafter
/// attached to `target_dir` (either an explicit standalone `draft_dir` or embedded MTP in
/// `target_dir`). Returns `0` if no drafter is present.
#[must_use]
pub fn estimate_draft_vram_reserve_bytes(target_dir: &Path, draft_dir: Option<&Path>) -> u64 {
    let dir = match draft_dir {
        Some(d) => d,
        None if dir_has_embedded_mtp(target_dir) || dir_has_dspark_mtp(target_dir) => target_dir,
        None => return 0,
    };
    if let Ok(m) = inspect_hf_draft_dir(dir) {
        return m.draft_reserve_bytes;
    }
    512 * 1024 * 1024
}

/// Inspects a local HuggingFace target model directory (`< 5 ms`, zero weight payload reads).
///
/// # Errors
///
/// Returns [`HfError`] on missing `config.json` / `.safetensors`, unsupported architecture,
/// or invalid configuration fields.
pub fn inspect_hf_dir(hf_dir: &Path) -> Result<HfDirManifest, HfError> {
    let cfg_path = hf_dir.join("config.json");
    if !cfg_path.is_file() {
        return Err(HfError::MissingAsset(format!(
            "missing config.json in {}",
            hf_dir.display()
        )));
    }
    let hf_cfg: Value = serde_json::from_str(&fs::read_to_string(&cfg_path)?)?;
    let family = detect_model_family(&hf_cfg)?;
    let prequant = detect_prequant_format(&hf_cfg)?;
    let loader = SafetensorsLoader::open(hf_dir)?;
    let fingerprint = compute_hf_dir_fingerprint(hf_dir)?;
    let total_safetensors_bytes = sum_safetensors_bytes(hf_dir);
    let fp8_block_size = parse_fp8_block_size(&hf_cfg);

    let has_vision = loader
        .tensor_names()
        .iter()
        .any(|k| k.starts_with(VISUAL_PREFIX) || k.starts_with("visual."));
    let has_embedded_mtp = loader_has_embedded_mtp(&loader);
    let has_dspark_mtp = dir_has_dspark_mtp(hf_dir);

    let (
        config,
        layer_prefix,
        moe_quant,
        lm_head_dtype,
        gu_dtype,
        dn_dtype,
        ple_meta,
        layer_dhc,
        final_dhc,
    ) = match family {
        ModelFamily::FlashNextMoe => parse_flash_next_manifest(&hf_cfg, &loader, prequant)?,
        ModelFamily::Qwen38Dense => parse_qwen38_dense_manifest(&hf_cfg, &loader)?,
        ModelFamily::HybridMoe => parse_hybrid_moe_manifest(&hf_cfg, &loader)?,
        ModelFamily::InklingLoopedMoe => parse_inkling_manifest(&hf_cfg, &loader)?,
        ModelFamily::GptOssMoe => parse_gpt_oss_manifest(&hf_cfg, &loader)?,
        ModelFamily::MlaMoe => parse_mla_moe_manifest(&hf_cfg, &loader, prequant)?,
        ModelFamily::Qwen3Dense | ModelFamily::Eagle3Draft => {
            parse_qwen3_dense_manifest(&hf_cfg, &loader)?
        }
    };

    let has_real_ple = ple_meta.is_some();
    let draft_family = if has_dspark_mtp {
        Some(HfDraftFamily::DsparkMtp)
    } else if has_embedded_mtp {
        Some(HfDraftFamily::Qwen4Mtp)
    } else {
        None
    };
    let draft_reserve_bytes = match draft_family {
        Some(HfDraftFamily::Qwen4Mtp) => estimate_qwen4_mtp_vram(&config),
        Some(HfDraftFamily::DsparkMtp) => 384 * 1024 * 1024,
        _ => 0,
    };

    Ok(HfDirManifest {
        model_dir: hf_dir.to_path_buf(),
        config,
        family,
        draft_family,
        dflash2: None,
        prequant,
        moe_quant,
        lm_head_dtype,
        gu_dtype,
        dn_dtype,
        fp8_block_size,
        layer_prefix,
        has_vision,
        has_embedded_mtp,
        has_dspark_mtp,
        has_real_ple,
        ple_meta,
        layer_dhc,
        final_dhc,
        total_safetensors_bytes,
        draft_reserve_bytes,
        fingerprint,
    })
}

/// Inspects a local HuggingFace speculative drafter directory (`DFlash2`, `EAGLE-3`, `Qwen4-MTP`,
/// or `DSpark-MTP`) in `< 5 ms` without reading weight payloads.
///
/// # Errors
///
/// Returns [`HfError`] if the directory does not match any supported drafter architecture.
pub fn inspect_hf_draft_dir(hf_dir: &Path) -> Result<HfDirManifest, HfError> {
    let draft_family = detect_draft_family(hf_dir)?;
    match draft_family {
        HfDraftFamily::DsparkMtp => {
            let mut m = inspect_hf_dir(hf_dir)?;
            m.draft_family = Some(HfDraftFamily::DsparkMtp);
            m.draft_reserve_bytes = 384 * 1024 * 1024;
            Ok(m)
        }
        HfDraftFamily::Qwen4Mtp => {
            let cfg_path = hf_dir.join("config.json");
            let hf_cfg: Value = serde_json::from_str(&fs::read_to_string(&cfg_path)?)?;
            let config = parse_qwen4_mtp_config(&hf_cfg, 32_768)?;
            let reserve = estimate_qwen4_mtp_vram(&config);
            Ok(HfDirManifest {
                model_dir: hf_dir.to_path_buf(),
                config,
                family: ModelFamily::FlashNextMoe,
                draft_family: Some(HfDraftFamily::Qwen4Mtp),
                dflash2: None,
                prequant: PreQuantFormat::None,
                moe_quant: MoeQuantMode::W3GuW4Dn,
                lm_head_dtype: TensorDType::W4A16G128,
                gu_dtype: TensorDType::W3A16G64,
                dn_dtype: TensorDType::W4A16G128,
                fp8_block_size: (128, 128),
                layer_prefix: "mtp.layers.".to_owned(),
                has_vision: false,
                has_embedded_mtp: true,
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
        HfDraftFamily::DFlash2 => inspect_dflash2_dir(hf_dir),
        HfDraftFamily::Eagle3 => inspect_eagle3_dir(hf_dir),
    }
}

type ParsedFamilyTuple = (
    ModelConfig,
    String,
    MoeQuantMode,
    TensorDType,
    TensorDType,
    TensorDType,
    Option<HfPleMeta>,
    Vec<Option<HfDynamicHcMeta>>,
    Option<HfDynamicHcMeta>,
);

fn parse_flash_next_manifest(
    hf_cfg: &Value,
    loader: &SafetensorsLoader,
    prequant: PreQuantFormat,
) -> Result<ParsedFamilyTuple, HfError> {
    let tcfg = hf_cfg.get("text_config").unwrap_or(hf_cfg);
    let rope_p = tcfg.get("rope_parameters");
    let head_dim = req_u32(tcfg, "head_dim")? as usize;
    let partial_factor = opt_f64(tcfg, "partial_rotary_factor")
        .or_else(|| rope_p.and_then(|r| opt_f64(r, "partial_rotary_factor")))
        .unwrap_or(0.25);
    let partial_rotary_dim = ((head_dim as f64) * partial_factor).round_ties_even() as u32;

    let ple_layer_ids: Vec<u32> = match tcfg.get("ple_layer_ids") {
        Some(Value::Array(arr)) => arr
            .iter()
            .filter_map(|v| v.as_u64().and_then(|n| u32::try_from(n).ok()))
            .collect(),
        Some(_) => Vec::new(),
        None => vec![2],
    };
    let ple_layer = ple_layer_ids.first().map_or(0, |&id| id.saturating_sub(1));
    let ngram_size = opt_u32(tcfg, "ngram_size").unwrap_or(3);
    let heads_per_ngram = opt_u32(tcfg, "heads_per_ngram").unwrap_or(8);
    let ple_heads = if ple_layer_ids.is_empty() {
        0
    } else {
        ngram_size.saturating_sub(1) * heads_per_ngram
    };
    let hidden = req_u32(tcfg, "hidden_size")? as usize;
    let ple_embed_dim = opt_u32(tcfg, "ple_embed_dim").unwrap_or(hidden as u32);
    let ple_dim = ple_embed_dim.checked_div(ple_heads).unwrap_or(0);

    let n_layers = req_u32(tcfg, "num_hidden_layers")?;
    let num_experts = req_u32(tcfg, "num_experts")?;
    let moe_inter = req_u32(tcfg, "moe_intermediate_size")?;
    let n_heads = req_u32(tcfg, "num_attention_heads")?;
    let n_kv = req_u32(tcfg, "num_key_value_heads")?;
    let vocab = req_u32(tcfg, "vocab_size")?;
    let gdn_v_head_dim = req_u32(tcfg, "linear_value_head_dim")?;
    if let Some(gdn_k_head_dim) = opt_u32(tcfg, "linear_key_head_dim") {
        if gdn_k_head_dim != gdn_v_head_dim {
            return Err(HfError::InvalidInput(format!(
                "FlashNextMoe requires linear_key_head_dim ({gdn_k_head_dim}) == linear_value_head_dim ({gdn_v_head_dim})"
            )));
        }
    }
    let gdn_conv_k = opt_u32(tcfg, "linear_conv_kernel_dim").unwrap_or(4);
    let rope_theta = rope_p
        .and_then(|r| opt_f64(r, "rope_theta"))
        .or_else(|| opt_f64(tcfg, "rope_theta"))
        .unwrap_or(10_000_000.0) as f32;
    let full_attn_stride = resolve_full_attn_stride(tcfg, n_layers)?;

    let layer_prefix = if loader.has("model.language_model.layers.0.input_layernorm.weight")
        || loader.has("model.language_model.layers.0.attn_hyper_connection.hc_norm.weight")
        || loader.has("model.language_model.embed_tokens.weight")
    {
        "model.language_model.layers.".to_owned()
    } else {
        "model.layers.".to_owned()
    };

    // Only allocate QSA sparse-indexer heads/state when configured or when indexer tensors exist.
    let has_indexer_tensors = (0..n_layers).any(|l| {
        let idx_prefix = format!("{layer_prefix}{l}.self_attn.indexer.index_qk_proj");
        has_proj_tensor(loader, &idx_prefix)
    });
    let qsa_indexer_heads = match opt_u32(tcfg, "indexer_n_heads") {
        Some(h) => h,
        None if has_indexer_tensors => 4,
        None => 0,
    };

    // FlashNextMoe kernels run a 4-stream HC path; models without dynamic HC weights
    // (e.g. Qwen3.5-35B-A3B, Qwen3-Coder-Next) execute exact identity via DEFAULT_HC_PARAMS.
    let raw_hc_count = opt_u32(tcfg, "hc_count").unwrap_or(4);
    if !matches!(raw_hc_count, 1 | 4) {
        return Err(HfError::InvalidInput(format!(
            "FlashNextMoe supports hc_count in {{1, 4}}, got {raw_hc_count}"
        )));
    }
    let hc_count = 4;

    let mtype_lower = tcfg
        .get("model_type")
        .or_else(|| hf_cfg.get("model_type"))
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_ascii_lowercase();
    // Qwen3.5 / Qwen3-Next GDN (`RMSNormGated`) gates output with SiLU (`Swish`) while
    // full-attention uses `Sigmoid`; Qwen4 / Flash-Next uses `Sigmoid` for both.
    let gdn_gate_type =
        if mtype_lower.starts_with("qwen3_5") || mtype_lower.starts_with("qwen3_next") {
            AttnGateType::Swish
        } else {
            AttnGateType::Sigmoid
        };

    let mut cfg = ModelConfig {
        family: ModelFamily::FlashNextMoe,
        num_hidden_layers: n_layers,
        hidden_size: hidden as u32,
        intermediate_size: moe_inter,
        num_attention_heads: n_heads,
        num_key_value_heads: n_kv,
        head_dim: head_dim as u32,
        vocab_size: vocab,
        active_lm_head_vocab: vocab,
        max_position_embeddings: opt_u32(tcfg, "max_position_embeddings").unwrap_or(262_144),
        rms_norm_eps: opt_f32(tcfg, "rms_norm_eps").unwrap_or(1e-6),
        rope_theta,
        tie_word_embeddings: opt_bool(tcfg, "tie_word_embeddings").unwrap_or(false),
        has_qk_norm: true,
        num_experts,
        num_experts_per_tok: req_u32(tcfg, "num_experts_per_tok")?,
        moe_intermediate_size: moe_inter,
        norm_topk_prob: opt_bool(tcfg, "norm_topk_prob").unwrap_or(true),
        decoder_sparse_step: 1,
        num_shared_experts: 1,
        full_attn_stride,
        gdn_num_k_heads: req_u32(tcfg, "linear_num_key_heads")?,
        gdn_num_v_heads: req_u32(tcfg, "linear_num_value_heads")?,
        gdn_head_dim: gdn_v_head_dim,
        gdn_conv_k,
        partial_rotary_dim,
        attn_gate_type: AttnGateType::Sigmoid,
        gdn_gate_type,
        qsa_indexer_heads,
        qsa_indexer_head_dim: opt_u32(tcfg, "indexer_head_dim").unwrap_or(128),
        qsa_compress: opt_u32(tcfg, "indexer_compress_ratio").unwrap_or(4),
        qsa_budget: opt_u32(tcfg, "indexer_budget").unwrap_or(2048),
        hc_count,
        hc_lowrank: opt_u32(tcfg, "hc_lowrank").unwrap_or(320),
        shared_inter: opt_u32(tcfg, "shared_expert_intermediate_size").unwrap_or(640),
        ple_layer,
        ple_ngram: ngram_size,
        ple_heads,
        ple_dim,
        ..ModelConfig::default()
    };
    cfg.validate()?;

    let moe_quant = infer_prequant_moe_mode(hf_cfg).unwrap_or(MoeQuantMode::W4a16G128);
    let is_autoround = prequant == PreQuantFormat::AutoRound;

    let e0_gate = format!("{layer_prefix}0.mlp.experts.0.gate_proj");
    let e0_down = format!("{layer_prefix}0.mlp.experts.0.down_proj");
    let gu_dtype = if loader_has_nvfp4(loader, &e0_gate) {
        TensorDType::Nvfp4G16
    } else {
        moe_quant.gate_up_dtype()
    };
    let dn_dtype = if loader_has_nvfp4(loader, &e0_down) {
        TensorDType::Nvfp4G16
    } else {
        moe_quant.down_dtype()
    };

    let lm_head_dtype = if loader_has_nvfp4(loader, "lm_head") {
        TensorDType::Nvfp4G16
    } else if loader_has_prequant(loader, "lm_head") {
        TensorDType::W4A16G128
    } else {
        TensorDType::Q8_0
    };

    let mut layer_dhc = Vec::with_capacity(n_layers as usize);
    for l in 0..n_layers {
        let down_prefix = format!("{layer_prefix}{l}.attn_hyper_connection.input_mix_weight_down");
        let meta = if let Some(lr_raw) = probe_linear_out_rows(loader, &down_prefix)? {
            let lr = if lr_raw > 0 {
                lr_raw
            } else {
                cfg.hc_lowrank as usize
            };
            let up_k_pad = align_up_u64(lr as u64, W4A16G128Spec::GROUP_SIZE as u64) as usize;
            let inj_key =
                format!("{layer_prefix}{l}.attn_hyper_connection.block_inject_weight.weight");
            let layer_dhc_dtype = if is_autoround || loader_has_prequant(loader, &down_prefix) {
                TensorDType::W4A16G128
            } else {
                TensorDType::Q8_0
            };
            Some(HfDynamicHcMeta {
                dtype: layer_dhc_dtype,
                lowrank: lr,
                up_k_pad,
                has_inject: loader.has(&inj_key),
            })
        } else {
            None
        };
        layer_dhc.push(meta);
    }

    let final_down_prefix = if layer_prefix.starts_with("model.language_model.") {
        "model.language_model.hyper_connection_mixer.input_mix_weight_down"
    } else {
        "model.hyper_connection_mixer.input_mix_weight_down"
    };
    let final_dhc = if let Some(lr_raw) = probe_linear_out_rows(loader, final_down_prefix)? {
        let lr = if lr_raw > 0 {
            lr_raw
        } else {
            cfg.hc_lowrank as usize
        };
        let up_k_pad = align_up_u64(lr as u64, W4A16G128Spec::GROUP_SIZE as u64) as usize;
        let final_dhc_dtype = if is_autoround || loader_has_prequant(loader, final_down_prefix) {
            TensorDType::W4A16G128
        } else {
            TensorDType::Q8_0
        };
        Some(HfDynamicHcMeta {
            dtype: final_dhc_dtype,
            lowrank: lr,
            up_k_pad,
            has_inject: false,
        })
    } else {
        None
    };

    let eos_token_id = match tcfg
        .get("eos_token_id")
        .or_else(|| hf_cfg.get("eos_token_id"))
    {
        Some(Value::Array(arr)) => arr.first().and_then(Value::as_i64).unwrap_or(248_044),
        Some(v) => v.as_i64().unwrap_or(248_044),
        None => 248_044,
    };
    let ple_meta = discover_ple_meta(
        loader,
        &layer_prefix,
        ple_layer,
        ple_dim as usize,
        is_autoround,
        eos_token_id,
    )?;
    if ple_meta.is_none() && tcfg.get("ple_layer_ids").is_none() {
        cfg.ple_heads = 0;
        cfg.ple_dim = 0;
        cfg.ple_layer = 0;
        cfg.ple_ngram = 0;
    }

    Ok((
        cfg,
        layer_prefix,
        moe_quant,
        lm_head_dtype,
        gu_dtype,
        dn_dtype,
        ple_meta,
        layer_dhc,
        final_dhc,
    ))
}

fn resolve_full_attn_stride(tcfg: &Value, n_layers: u32) -> Result<u32, HfError> {
    if let Some(interval) = opt_u32(tcfg, "full_attention_interval") {
        if interval == 0 {
            return Err(HfError::InvalidInput(
                "config.json full_attention_interval must be >= 1".into(),
            ));
        }
        return Ok(interval);
    }
    if let Some(arr) = tcfg.get("layer_types").and_then(Value::as_array) {
        if arr.is_empty() {
            return Ok(4);
        }
        let first_full = arr
            .iter()
            .position(|v| v.as_str() == Some("full_attention"));
        let Some(first_idx) = first_full else {
            return Ok(n_layers.saturating_add(1).max(1));
        };
        let stride = (first_idx + 1) as u32;
        for (idx, item) in arr.iter().enumerate() {
            let expected_full = ((idx as u32) + 1).is_multiple_of(stride);
            let is_full = match item.as_str() {
                Some("full_attention") => true,
                Some("linear_attention") => false,
                other => {
                    return Err(HfError::InvalidInput(format!(
                        "unsupported FlashNextMoe layer_types[{idx}] = {other:?}"
                    )));
                }
            };
            if is_full != expected_full {
                return Err(HfError::InvalidInput(format!(
                    "FlashNextMoe requires uniform full_attention stride ({stride}), mismatch at layer_types[{idx}]"
                )));
            }
        }
        return Ok(stride);
    }
    Ok(4)
}

fn discover_ple_meta(
    loader: &SafetensorsLoader,
    layer_prefix: &str,
    ple_layer: u32,
    ple_dim: usize,
    is_autoround: bool,
    eos_token_id: i64,
) -> Result<Option<HfPleMeta>, HfError> {
    if ple_dim == 0 {
        return Ok(None);
    }
    let key_proj_prefix = format!("{layer_prefix}{ple_layer}.ple.key_proj");
    if !has_proj_tensor(loader, &key_proj_prefix) {
        return Ok(None);
    }
    let conv_key = format!("{layer_prefix}{ple_layer}.ple.conv1d.weight");
    let conv_k = if loader.has(&conv_key) {
        let (_, _, info) = loader.tensor_info(&conv_key)?;
        info.shape.last().copied().unwrap_or(4)
    } else {
        4
    };

    let shard_prefix =
        format!("{layer_prefix}{ple_layer}.ple.ple_embedding.ngram_embedding.shard_");
    let mut raw_shards: Vec<(usize, String)> = loader
        .tensor_names()
        .into_iter()
        .filter_map(|name| {
            let after = name.strip_prefix(&shard_prefix)?;
            let idx_str = after.split('.').next()?;
            let idx: usize = idx_str.parse().ok()?;
            Some((idx, name))
        })
        .collect();
    raw_shards.sort_unstable_by_key(|&(idx, _)| idx);

    let mut shards = Vec::with_capacity(raw_shards.len());
    let mut running_row = 0u64;
    for (idx, name) in raw_shards {
        let span = loader.tensor_file_span(&name)?;
        let dtype = match span.info.dtype.as_str() {
            "BF16" => HfPleDtype::Bf16,
            "F16" => HfPleDtype::F16,
            "F8_E4M3" => HfPleDtype::Fp8E4M3,
            other => {
                return Err(HfError::UnsupportedDtype(format!(
                    "unsupported PLE shard dtype {other:?} for {name}"
                )));
            }
        };
        if span.info.shape.len() != 2 || span.info.shape[1] != ple_dim {
            return Err(HfError::InvalidShape(format!(
                "PLE shard {name} shape {:?} does not match ple_dim={ple_dim}",
                span.info.shape
            )));
        }
        let row_count = span.info.shape[0] as u64;
        shards.push(HfPleShardSpan {
            shard_index: idx,
            path: span.path,
            byte_offset: span.byte_offset,
            byte_len: span.byte_len,
            row_start: running_row,
            row_count,
            dtype,
        });
        running_row += row_count;
    }

    let scale_key =
        format!("{layer_prefix}{ple_layer}.ple.ple_embedding.ngram_embedding.weight_scale");
    let weight_scale = if loader.has(&scale_key) {
        let (_, vals) = loader.load_f32(&scale_key)?;
        vals.first().copied()
    } else {
        None
    };

    let proj_dtype = if is_autoround || loader_has_prequant(loader, &key_proj_prefix) {
        TensorDType::W4A16G128
    } else {
        TensorDType::Q8_0
    };

    Ok(Some(HfPleMeta {
        proj_dtype,
        conv_k,
        ple_dim,
        total_rows: running_row,
        shards,
        weight_scale,
        eos_token_id,
    }))
}

fn parse_qwen38_dense_manifest(
    hf_cfg: &Value,
    loader: &SafetensorsLoader,
) -> Result<ParsedFamilyTuple, HfError> {
    let tcfg = hf_cfg.get("text_config").unwrap_or(hf_cfg);
    let rope_p = tcfg.get("rope_parameters");
    let head_dim = req_u32(tcfg, "head_dim")? as usize;
    let partial_factor = opt_f64(tcfg, "partial_rotary_factor")
        .or_else(|| rope_p.and_then(|r| opt_f64(r, "partial_rotary_factor")))
        .unwrap_or(0.25);
    let partial_rotary_dim = ((head_dim as f64) * partial_factor).round_ties_even() as u32;
    let rope_theta = rope_p
        .and_then(|r| opt_f64(r, "rope_theta"))
        .or_else(|| opt_f64(tcfg, "rope_theta"))
        .unwrap_or(10_000_000.0) as f32;

    let vocab = req_u32(tcfg, "vocab_size")?;
    let cfg = ModelConfig {
        family: ModelFamily::Qwen38Dense,
        num_hidden_layers: req_u32(tcfg, "num_hidden_layers")?,
        hidden_size: req_u32(tcfg, "hidden_size")?,
        intermediate_size: req_u32(tcfg, "intermediate_size")?,
        num_attention_heads: req_u32(tcfg, "num_attention_heads")?,
        num_key_value_heads: req_u32(tcfg, "num_key_value_heads")?,
        head_dim: head_dim as u32,
        vocab_size: vocab,
        active_lm_head_vocab: vocab,
        max_position_embeddings: opt_u32(tcfg, "max_position_embeddings").unwrap_or(262_144),
        rms_norm_eps: opt_f32(tcfg, "rms_norm_eps").unwrap_or(1e-6),
        rope_theta,
        tie_word_embeddings: opt_bool(tcfg, "tie_word_embeddings").unwrap_or(false),
        full_attn_stride: opt_u32(tcfg, "full_attention_interval").unwrap_or(4),
        gdn_num_k_heads: req_u32(tcfg, "linear_num_key_heads")?,
        gdn_num_v_heads: req_u32(tcfg, "linear_num_value_heads")?,
        gdn_head_dim: req_u32(tcfg, "linear_value_head_dim")?,
        gdn_conv_k: opt_u32(tcfg, "linear_conv_kernel_dim").unwrap_or(4),
        partial_rotary_dim,
        attn_gate_type: AttnGateType::Sigmoid,
        gdn_gate_type: AttnGateType::Swish,
        ..ModelConfig::default()
    };
    cfg.validate()?;

    let layer_prefix = if loader.has("model.language_model.layers.0.input_layernorm.weight") {
        "model.language_model.layers.".to_owned()
    } else {
        "model.layers.".to_owned()
    };
    let lm_head_dtype = if loader_has_nvfp4(loader, "lm_head") {
        TensorDType::Nvfp4G16
    } else {
        TensorDType::W4A16G128
    };

    Ok((
        cfg,
        layer_prefix,
        MoeQuantMode::W4a16G128,
        lm_head_dtype,
        TensorDType::W4A16G128,
        TensorDType::W4A16G128,
        None,
        Vec::new(),
        None,
    ))
}

fn parse_hybrid_moe_manifest(
    hf_cfg: &Value,
    loader: &SafetensorsLoader,
) -> Result<ParsedFamilyTuple, HfError> {
    let n_layers = req_u32(hf_cfg, "num_hidden_layers")?;
    let h = req_u32(hf_cfg, "hidden_size")?;
    let n_heads = req_u32(hf_cfg, "num_attention_heads")?;
    let n_kv = req_u32(hf_cfg, "num_key_value_heads")?;
    let head_dim = opt_u32(hf_cfg, "head_dim").unwrap_or(h / n_heads.max(1));
    let vocab = req_u32(hf_cfg, "vocab_size")?;
    let num_e = req_u32(hf_cfg, "num_experts")?;
    let top_k = req_u32(hf_cfg, "num_experts_per_tok")?;
    let moe_inter = req_u32(hf_cfg, "moe_intermediate_size")?;
    let tie_embed = opt_bool(hf_cfg, "tie_word_embeddings").unwrap_or(false);

    let cfg = ModelConfig {
        family: ModelFamily::HybridMoe,
        num_hidden_layers: n_layers,
        hidden_size: h,
        intermediate_size: moe_inter,
        num_attention_heads: n_heads,
        num_key_value_heads: n_kv,
        head_dim,
        vocab_size: vocab,
        active_lm_head_vocab: vocab,
        max_position_embeddings: opt_u32(hf_cfg, "max_position_embeddings").unwrap_or(40_960),
        rms_norm_eps: opt_f32(hf_cfg, "rms_norm_eps").unwrap_or(1e-6),
        rope_theta: opt_f32(hf_cfg, "rope_theta").unwrap_or(1_000_000.0),
        tie_word_embeddings: tie_embed,
        num_experts: num_e,
        num_experts_per_tok: top_k,
        moe_intermediate_size: moe_inter,
        norm_topk_prob: opt_bool(hf_cfg, "norm_topk_prob").unwrap_or(true),
        decoder_sparse_step: opt_u32(hf_cfg, "decoder_sparse_step").unwrap_or(1),
        num_shared_experts: 0,
        ..ModelConfig::default()
    };
    cfg.validate()?;

    let lm_head_dtype = if !tie_embed && loader_has_nvfp4(loader, "lm_head") {
        TensorDType::Nvfp4G16
    } else if !tie_embed && loader_has_prequant(loader, "lm_head") {
        TensorDType::W4A16G128
    } else {
        TensorDType::Q8_0
    };
    let gu_dtype = if loader_has_nvfp4(loader, "model.layers.0.mlp.experts.0.gate_proj") {
        TensorDType::Nvfp4G16
    } else {
        TensorDType::W4A16G128
    };
    let dn_dtype = if loader_has_nvfp4(loader, "model.layers.0.mlp.experts.0.down_proj") {
        TensorDType::Nvfp4G16
    } else {
        TensorDType::W4A16G128
    };

    Ok((
        cfg,
        "model.layers.".to_owned(),
        MoeQuantMode::W4a16G128,
        lm_head_dtype,
        gu_dtype,
        dn_dtype,
        None,
        Vec::new(),
        None,
    ))
}

fn parse_inkling_manifest(
    hf_cfg: &Value,
    loader: &SafetensorsLoader,
) -> Result<ParsedFamilyTuple, HfError> {
    let raw_cfg = hf_cfg.get("text_config").unwrap_or(hf_cfg);
    let llm_prefix = if loader.has("model.llm.embed.weight") {
        "model.llm"
    } else {
        "model"
    };
    let is_real_inkling2 = loader.has(&format!("{llm_prefix}.embed.weight"));

    let num_layers = req_u32(raw_cfg, "num_hidden_layers")?;
    let hidden = req_u32(raw_cfg, "hidden_size")?;
    let n_heads = req_u32(raw_cfg, "num_attention_heads")?;
    let n_kv = req_u32(raw_cfg, "num_key_value_heads")?;
    let head_dim = opt_u32(raw_cfg, "head_dim").unwrap_or(hidden / n_heads.max(1));
    let vocab_size = req_u32(raw_cfg, "vocab_size")?;
    let num_experts = opt_u32(raw_cfg, "n_routed_experts")
        .or_else(|| opt_u32(raw_cfg, "num_experts"))
        .unwrap_or(0);
    let top_k = opt_u32(raw_cfg, "num_experts_per_tok")
        .or_else(|| opt_u32(raw_cfg, "moe_top_k"))
        .unwrap_or(if num_experts > 0 { 8 } else { 0 });
    let moe_inter = opt_u32(raw_cfg, "moe_intermediate_size")
        .or_else(|| opt_u32(raw_cfg, "intermediate_size"))
        .unwrap_or(1152);
    let loop_cfg = raw_cfg.get("loop_config");
    let loop_start = opt_u32(raw_cfg, "loop_start_layer")
        .or_else(|| loop_cfg.and_then(|lc| opt_u32(lc, "core_start")))
        .or_else(|| loop_cfg.and_then(|lc| opt_u32(lc, "start_layer")))
        .unwrap_or(0);
    let loop_end = opt_u32(raw_cfg, "loop_end_layer")
        .or_else(|| loop_cfg.and_then(|lc| opt_u32(lc, "core_end")))
        .or_else(|| loop_cfg.and_then(|lc| opt_u32(lc, "end_layer")))
        .unwrap_or(num_layers);
    let loop_repeats = opt_u32(raw_cfg, "loop_repeats")
        .or_else(|| opt_u32(raw_cfg, "loop_count"))
        .or_else(|| loop_cfg.and_then(|lc| opt_u32(lc, "num_passes")))
        .or_else(|| loop_cfg.and_then(|lc| opt_u32(lc, "num_loops")))
        .unwrap_or(2);
    let ctrl_rank = opt_u32(raw_cfg, "controller_rank")
        .or_else(|| loop_cfg.and_then(|lc| opt_u32(lc, "gate_rank")))
        .or_else(|| loop_cfg.and_then(|lc| opt_u32(lc, "controller_rank")))
        .unwrap_or(64);
    let use_gate_bias = opt_bool(raw_cfg, "use_gate_bias").unwrap_or(is_real_inkling2);
    let unpadded_vocab = opt_u32(raw_cfg, "unpadded_vocab_size").unwrap_or(vocab_size);
    let active_vocab = if is_real_inkling2 && unpadded_vocab < vocab_size {
        align_up_u64(u64::from(unpadded_vocab), W4A16G128Spec::TILE_N as u64) as u32
    } else {
        vocab_size
    };
    let attnres_block_size = opt_u32(raw_cfg, "n_layers_per_attn_res_block")
        .or_else(|| opt_u32(raw_cfg, "attnres_block_size"))
        .unwrap_or(6);

    let cfg = ModelConfig {
        family: ModelFamily::InklingLoopedMoe,
        num_hidden_layers: num_layers,
        hidden_size: hidden,
        intermediate_size: moe_inter,
        num_attention_heads: n_heads,
        num_key_value_heads: n_kv,
        head_dim,
        vocab_size,
        active_lm_head_vocab: active_vocab,
        max_position_embeddings: opt_u32(raw_cfg, "model_max_length")
            .or_else(|| opt_u32(raw_cfg, "max_position_embeddings"))
            .unwrap_or(1_048_576),
        rms_norm_eps: opt_f32(raw_cfg, "rms_norm_eps").unwrap_or(1e-6),
        rope_theta: opt_f32(raw_cfg, "rope_theta").unwrap_or(1_000_000.0),
        tie_word_embeddings: opt_bool(raw_cfg, "tie_word_embeddings").unwrap_or(false),
        num_experts,
        num_experts_per_tok: top_k,
        moe_intermediate_size: moe_inter,
        loop_start_layer: loop_start,
        loop_end_layer: loop_end,
        loop_count: loop_repeats,
        swa_window_size: opt_u32(raw_cfg, "sliding_window_size")
            .or_else(|| opt_u32(raw_cfg, "sliding_window"))
            .or_else(|| opt_u32(raw_cfg, "local_window"))
            .unwrap_or(1024),
        global_attn_stride: opt_u32(raw_cfg, "global_attn_stride").unwrap_or(6),
        sconv_taps: opt_u32(raw_cfg, "sconv_kernel_size").unwrap_or(4),
        controller_rank: ctrl_rank,
        swiglu_gate_cap: opt_f32(raw_cfg, "mlp_gate_softcap")
            .or_else(|| opt_f32(raw_cfg, "gate_cap"))
            .unwrap_or(4.0),
        swiglu_up_cap: opt_f32(raw_cfg, "mlp_up_softcap")
            .or_else(|| opt_f32(raw_cfg, "up_cap"))
            .unwrap_or(25.0),
        final_logit_softcap: opt_f32(raw_cfg, "final_logit_softcapping")
            .or_else(|| opt_f32(raw_cfg, "logit_softcap"))
            .unwrap_or(30.0),
        qk_clip: opt_f32(raw_cfg, "qk_l2_clip_threshold")
            .or_else(|| opt_f32(raw_cfg, "qk_clip"))
            .unwrap_or(22.627),
        rel_pos_clip: opt_f32(raw_cfg, "rel_l2_clip_threshold")
            .or_else(|| opt_f32(raw_cfg, "rel_clip"))
            .unwrap_or(8.0),
        route_scale: opt_f32(raw_cfg, "route_scale").unwrap_or(1.0),
        router_use_sigmoid: use_gate_bias
            || opt_bool(raw_cfg, "router_use_sigmoid")
                .or_else(|| opt_u32(raw_cfg, "router_use_sigmoid").map(|v| v != 0))
                .unwrap_or(false),
        attnres_block_size,
        ..ModelConfig::default()
    };
    cfg.validate()?;

    let lm_prefix = if loader_has_nvfp4(loader, &format!("{llm_prefix}.unembed")) {
        format!("{llm_prefix}.unembed")
    } else {
        "lm_head".to_owned()
    };
    let lm_head_dtype = if loader_has_nvfp4(loader, &lm_prefix) {
        TensorDType::Nvfp4G16
    } else {
        TensorDType::W4A16G128
    };
    let exp_prefix = format!("{llm_prefix}.layers.0.mlp.experts");
    let exp_is_nvfp4 = loader.has(&format!("{exp_prefix}.w13_weight_scale_2"))
        || (loader.has(&format!("{exp_prefix}.w13_weight_amax"))
            && loader.has(&format!("{exp_prefix}.w13_weight_outer_scale_denominator")))
        || loader_has_nvfp4(loader, &format!("{exp_prefix}.0.gate_proj"));
    let exp_dt = if exp_is_nvfp4 {
        TensorDType::Nvfp4G16
    } else {
        TensorDType::W4A16G128
    };

    Ok((
        cfg,
        format!("{llm_prefix}.layers."),
        MoeQuantMode::W4a16G128,
        lm_head_dtype,
        exp_dt,
        exp_dt,
        None,
        Vec::new(),
        None,
    ))
}

fn parse_qwen3_dense_manifest(
    hf_cfg: &Value,
    loader: &SafetensorsLoader,
) -> Result<ParsedFamilyTuple, HfError> {
    let tcfg = hf_cfg.get("text_config").unwrap_or(hf_cfg);
    let model_type = tcfg
        .get("model_type")
        .or_else(|| hf_cfg.get("model_type"))
        .and_then(Value::as_str)
        .map(str::to_ascii_lowercase);

    if opt_bool(tcfg, "attention_bias").unwrap_or(false)
        || opt_bool(tcfg, "qkv_bias").unwrap_or(false)
        || opt_bool(tcfg, "mlp_bias").unwrap_or(false)
    {
        return Err(HfError::InvalidInput(
            "Qwen3Dense does not support attention_bias, qkv_bias, or mlp_bias".into(),
        ));
    }
    let sliding_window_active = tcfg
        .get("sliding_window")
        .and_then(Value::as_u64)
        .is_some_and(|w| w > 0)
        && opt_bool(tcfg, "use_sliding_window").unwrap_or(true);
    if sliding_window_active {
        return Err(HfError::InvalidInput(
            "Qwen3Dense does not support sliding_window attention (only non-SWA dense checkpoints are supported)"
                .into(),
        ));
    }

    let num_layers = req_u32(tcfg, "num_hidden_layers")?;
    let hidden = req_u32(tcfg, "hidden_size")?;
    let inter = req_u32(tcfg, "intermediate_size")?;
    let n_heads = req_u32(tcfg, "num_attention_heads")?;
    let n_kv = req_u32(tcfg, "num_key_value_heads")?;
    let head_dim = opt_u32(tcfg, "head_dim").unwrap_or(hidden / n_heads.max(1));
    let vocab_size = req_u32(tcfg, "vocab_size")?;

    if matches!(model_type.as_deref(), Some("llama" | "mistral")) && head_dim != 128 {
        return Err(HfError::InvalidInput(format!(
            "model_type {:?} requires head_dim=128 on Qwen3Dense (got {head_dim})",
            model_type.as_deref().unwrap_or("")
        )));
    }

    let rope_p = tcfg.get("rope_parameters");
    let rope_theta = rope_p
        .and_then(|r| opt_f64(r, "rope_theta"))
        .or_else(|| opt_f64(tcfg, "rope_theta"))
        .unwrap_or(1_000_000.0) as f32;

    let layer_prefix = if loader.has("model.language_model.layers.0.input_layernorm.weight")
        || loader.has("model.language_model.embed_tokens.weight")
    {
        "model.language_model.layers.".to_owned()
    } else {
        "model.layers.".to_owned()
    };
    let has_qk_norm = loader.has(&format!("{layer_prefix}0.self_attn.q_norm.weight"))
        && loader.has(&format!("{layer_prefix}0.self_attn.k_norm.weight"));

    let cfg = ModelConfig {
        family: ModelFamily::Qwen3Dense,
        num_hidden_layers: num_layers,
        hidden_size: hidden,
        intermediate_size: inter,
        num_attention_heads: n_heads,
        num_key_value_heads: n_kv,
        head_dim,
        vocab_size,
        active_lm_head_vocab: vocab_size,
        max_position_embeddings: opt_u32(tcfg, "max_position_embeddings").unwrap_or(40_960),
        rms_norm_eps: opt_f32(tcfg, "rms_norm_eps").unwrap_or(1e-6),
        rope_theta,
        tie_word_embeddings: opt_bool(tcfg, "tie_word_embeddings").unwrap_or(false),
        has_qk_norm,
        ..ModelConfig::default()
    };
    cfg.validate()?;

    let lm_head_dtype = if loader_has_nvfp4(loader, "lm_head") {
        TensorDType::Nvfp4G16
    } else if loader_has_prequant(loader, "lm_head") {
        TensorDType::W4A16G128
    } else {
        TensorDType::Q8_0
    };

    Ok((
        cfg,
        layer_prefix,
        MoeQuantMode::W4a16G128,
        lm_head_dtype,
        TensorDType::W4A16G128,
        TensorDType::W4A16G128,
        None,
        Vec::new(),
        None,
    ))
}

fn resolve_gpt_oss_global_stride(tcfg: &Value) -> u32 {
    if let Some(arr) = tcfg.get("layer_types").and_then(Value::as_array) {
        if let Some(first_full) = arr
            .iter()
            .position(|v| v.as_str() == Some("full_attention"))
        {
            return (first_full as u32) + 1;
        }
        return 0;
    }
    opt_u32(tcfg, "global_attn_stride").unwrap_or(2)
}

fn parse_gpt_oss_manifest(
    hf_cfg: &Value,
    loader: &SafetensorsLoader,
) -> Result<ParsedFamilyTuple, HfError> {
    let tcfg = hf_cfg.get("text_config").unwrap_or(hf_cfg);
    let num_layers = req_u32(tcfg, "num_hidden_layers")?;
    let hidden = req_u32(tcfg, "hidden_size")?;
    let inter = req_u32(tcfg, "intermediate_size")?;
    let n_heads = req_u32(tcfg, "num_attention_heads")?;
    let n_kv = req_u32(tcfg, "num_key_value_heads")?;
    let head_dim = opt_u32(tcfg, "head_dim").unwrap_or(hidden / n_heads.max(1));
    let vocab_size = req_u32(tcfg, "vocab_size")?;
    let num_experts = opt_u32(tcfg, "num_local_experts")
        .or_else(|| opt_u32(tcfg, "num_experts"))
        .unwrap_or(32);
    let top_k = opt_u32(tcfg, "experts_per_token")
        .or_else(|| opt_u32(tcfg, "num_experts_per_tok"))
        .unwrap_or(4);
    let swa_window = opt_u32(tcfg, "sliding_window").unwrap_or(128);
    let global_attn_stride = resolve_gpt_oss_global_stride(tcfg);

    let rope_yarn = tcfg.get("rope_scaling").and_then(|rs| {
        let rtype = rs
            .get("rope_type")
            .or_else(|| rs.get("type"))
            .and_then(Value::as_str)
            .unwrap_or("");
        if !rtype.eq_ignore_ascii_case("yarn") {
            return None;
        }
        Some(RopeYarnParams {
            factor: opt_f32(rs, "factor").unwrap_or(32.0),
            original_max_pos: opt_u32(rs, "original_max_position_embeddings").unwrap_or(4096),
            beta_fast: opt_f32(rs, "beta_fast").unwrap_or(32.0),
            beta_slow: opt_f32(rs, "beta_slow").unwrap_or(1.0),
            truncate: opt_bool(rs, "truncate").unwrap_or(false),
            ..RopeYarnParams::default()
        })
    });

    let cfg = ModelConfig {
        family: ModelFamily::GptOssMoe,
        num_hidden_layers: num_layers,
        hidden_size: hidden,
        intermediate_size: inter,
        num_attention_heads: n_heads,
        num_key_value_heads: n_kv,
        head_dim,
        vocab_size,
        active_lm_head_vocab: vocab_size,
        max_position_embeddings: opt_u32(tcfg, "max_position_embeddings").unwrap_or(131_072),
        rms_norm_eps: opt_f32(tcfg, "rms_norm_eps").unwrap_or(1e-5),
        rope_theta: opt_f32(tcfg, "rope_theta").unwrap_or(150_000.0),
        tie_word_embeddings: opt_bool(tcfg, "tie_word_embeddings").unwrap_or(false),
        num_experts,
        num_experts_per_tok: top_k,
        moe_intermediate_size: inter,
        norm_topk_prob: true,
        decoder_sparse_step: 1,
        swa_window_size: swa_window,
        global_attn_stride,
        has_attention_bias: opt_bool(tcfg, "attention_bias").unwrap_or(true),
        swiglu_limit: opt_f32(tcfg, "swiglu_limit").unwrap_or(7.0),
        rope_yarn,
        ..ModelConfig::default()
    };
    cfg.validate()?;

    let layer_prefix = if loader.has("model.language_model.layers.0.input_layernorm.weight") {
        "model.language_model.layers.".to_owned()
    } else {
        "model.layers.".to_owned()
    };

    Ok((
        cfg,
        layer_prefix,
        MoeQuantMode::W4a16G128,
        TensorDType::Q8_0,
        TensorDType::Mxfp4G32,
        TensorDType::Mxfp4G32,
        None,
        Vec::new(),
        None,
    ))
}

fn parse_mla_moe_manifest(
    hf_cfg: &Value,
    loader: &SafetensorsLoader,
    _prequant: PreQuantFormat,
) -> Result<ParsedFamilyTuple, HfError> {
    let tcfg = hf_cfg.get("text_config").unwrap_or(hf_cfg);
    let rope_p = tcfg.get("rope_parameters");
    let num_layers = req_u32(tcfg, "num_hidden_layers")?;
    let hidden = req_u32(tcfg, "hidden_size")?;
    let inter = req_u32(tcfg, "intermediate_size")?;
    let n_heads = req_u32(tcfg, "num_attention_heads")?;
    let n_kv = opt_u32(tcfg, "num_key_value_heads").unwrap_or(n_heads);
    let vocab_size = req_u32(tcfg, "vocab_size")?;

    let q_lora_rank = req_u32(tcfg, "q_lora_rank")?;
    let kv_lora_rank = req_u32(tcfg, "kv_lora_rank")?;
    let qk_nope = req_u32(tcfg, "qk_nope_head_dim")?;
    let qk_rope = req_u32(tcfg, "qk_rope_head_dim")?;
    let v_head_dim = req_u32(tcfg, "v_head_dim")?;
    let head_dim = qk_nope + qk_rope;

    let num_experts = opt_u32(tcfg, "n_routed_experts")
        .or_else(|| opt_u32(tcfg, "num_experts"))
        .ok_or_else(|| {
            HfError::InvalidInput("MLA config.json missing n_routed_experts/num_experts".into())
        })?;
    let top_k = req_u32(tcfg, "num_experts_per_tok")?;
    let moe_inter = req_u32(tcfg, "moe_intermediate_size")?;
    let n_shared = opt_u32(tcfg, "n_shared_experts").unwrap_or(1);
    let shared_inter = opt_u32(tcfg, "shared_expert_intermediate_size")
        .unwrap_or(moe_inter.saturating_mul(n_shared.max(1)));
    let first_k_dense = opt_u32(tcfg, "first_k_dense_replace").unwrap_or(1);
    let n_group = opt_u32(tcfg, "n_group").unwrap_or(1);
    let topk_group = opt_u32(tcfg, "topk_group").unwrap_or(1);
    let routed_scaling_factor = opt_f32(tcfg, "routed_scaling_factor").unwrap_or(1.0);
    let norm_topk_prob = opt_bool(tcfg, "norm_topk_prob").unwrap_or(true);
    let rope_interleave = opt_bool(tcfg, "rope_interleave")
        .or_else(|| rope_p.and_then(|r| opt_bool(r, "rope_interleave")))
        .unwrap_or(true);
    let rope_theta = rope_p
        .and_then(|r| opt_f64(r, "rope_theta"))
        .or_else(|| opt_f64(tcfg, "rope_theta"))
        .unwrap_or(1_000_000.0) as f32;

    let rope_yarn = tcfg
        .get("rope_scaling")
        .or(rope_p)
        .filter(|v| !v.is_null())
        .and_then(|rs| {
            let rtype = rs
                .get("rope_type")
                .or_else(|| rs.get("type"))
                .and_then(Value::as_str)
                .unwrap_or("");
            if !rtype.eq_ignore_ascii_case("yarn") {
                return None;
            }
            Some(RopeYarnParams {
                factor: opt_f32(rs, "factor").unwrap_or(1.0),
                original_max_pos: opt_u32(rs, "original_max_position_embeddings").unwrap_or(4096),
                beta_fast: opt_f32(rs, "beta_fast").unwrap_or(32.0),
                beta_slow: opt_f32(rs, "beta_slow").unwrap_or(1.0),
                truncate: opt_bool(rs, "truncate").unwrap_or(true),
                mscale: opt_f32(rs, "mscale").unwrap_or(1.0),
                mscale_all_dim: opt_f32(rs, "mscale_all_dim").unwrap_or(0.0),
            })
        });
    let mscale_all_dim = rope_yarn.map_or(0.0, |y| y.mscale_all_dim);

    let cfg = ModelConfig {
        family: ModelFamily::MlaMoe,
        num_hidden_layers: num_layers,
        hidden_size: hidden,
        intermediate_size: inter,
        num_attention_heads: n_heads,
        num_key_value_heads: n_kv,
        head_dim,
        vocab_size,
        active_lm_head_vocab: vocab_size,
        max_position_embeddings: opt_u32(tcfg, "max_position_embeddings").unwrap_or(131_072),
        rms_norm_eps: opt_f32(tcfg, "rms_norm_eps").unwrap_or(1e-5),
        rope_theta,
        tie_word_embeddings: opt_bool(tcfg, "tie_word_embeddings").unwrap_or(false),
        has_qk_norm: false,
        num_experts,
        num_experts_per_tok: top_k,
        moe_intermediate_size: moe_inter,
        norm_topk_prob,
        decoder_sparse_step: 1,
        num_shared_experts: n_shared,
        shared_inter,
        router_use_sigmoid: true,
        q_lora_rank,
        kv_lora_rank,
        qk_nope_head_dim: qk_nope,
        qk_rope_head_dim: qk_rope,
        v_head_dim,
        first_k_dense_replace: first_k_dense,
        n_group,
        topk_group,
        routed_scaling_factor,
        rope_interleave,
        mscale_all_dim,
        rope_yarn,
        ..ModelConfig::default()
    };
    cfg.validate()?;

    let layer_prefix = if loader.has("model.language_model.layers.0.input_layernorm.weight") {
        "model.language_model.layers.".to_owned()
    } else {
        "model.layers.".to_owned()
    };

    let moe_quant = infer_prequant_moe_mode(hf_cfg).unwrap_or(MoeQuantMode::W4a16G128);
    let lm_head_dtype = if loader_has_prequant(loader, "lm_head") {
        TensorDType::W4A16G128
    } else {
        TensorDType::Q8_0
    };

    Ok((
        cfg,
        layer_prefix,
        moe_quant,
        lm_head_dtype,
        moe_quant.gate_up_dtype(),
        moe_quant.down_dtype(),
        None,
        Vec::new(),
        None,
    ))
}
