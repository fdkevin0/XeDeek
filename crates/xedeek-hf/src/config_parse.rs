//! Single-source-of-truth HuggingFace `config.json` + Safetensors header metadata inspector.
//!
//! Performs **Pass 1** inspection in `< 5 ms` without reading weight payload bytes.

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
use crate::manifest::{
    opt_bool, opt_f32, opt_f32_any, opt_u32, opt_u32_any, parse_partial_rotary_dim,
    parse_rope_theta, read_config_json, req_u32, sum_safetensors_bytes,
};
use crate::prequant::{
    detect_prequant_format, infer_prequant_moe_mode, loader_has_nvfp4, loader_has_prequant,
    MoeQuantMode, PreQuantFormat,
};
use crate::quant_ext::align_up_u64;
use crate::safetensors::{SafetensorsLoader, MTP_TENSORS_FILENAME};
use crate::HfError;

/// Auto-detects the XeDeek [`ModelFamily`] from a HuggingFace `config.json` value.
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
    let has_flash_markers = ["hc_count", "ple_layer_ids", "indexer_n_heads"]
        .iter()
        .any(|k| tcfg.get(*k).is_some());

    if explicit_dense_only {
        if has_gdn || has_experts {
            return Err(HfError::InvalidInput(
                "llama/mistral checkpoints with MoE experts or linear attention are unsupported"
                    .into(),
            ));
        }
    } else if has_gdn && (has_experts || has_flash_markers) {
        return Ok(ModelFamily::FlashNextMoe);
    } else if has_gdn {
        return Ok(ModelFamily::Qwen38Dense);
    } else if has_experts {
        return Ok(ModelFamily::HybridMoe);
    }

    let has_dense_core = [
        "num_hidden_layers",
        "hidden_size",
        "intermediate_size",
        "num_attention_heads",
        "num_key_value_heads",
        "vocab_size",
    ]
    .iter()
    .all(|k| tcfg.get(*k).is_some());
    if has_dense_core {
        return Ok(ModelFamily::Qwen3Dense);
    }
    Err(HfError::InvalidInput(
        "could not detect supported XeDeek model family from config.json".into(),
    ))
}

/// Auto-detects the speculative drafter family ([`HfDraftFamily`]) from a local HF directory.
pub fn detect_draft_family(hf_dir: &Path) -> Result<HfDraftFamily, HfError> {
    if dir_has_dspark_mtp(hf_dir) {
        return Ok(HfDraftFamily::DsparkMtp);
    }
    if dir_has_embedded_mtp(hf_dir) {
        return Ok(HfDraftFamily::Qwen4Mtp);
    }
    let hf_cfg = read_config_json(hf_dir)?;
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
        let ((_, _, fc_info), (_, _, q_info)) =
            (loader.tensor_info(fc_key)?, loader.tensor_info(q_key)?);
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
    SafetensorsLoader::open_path(hf_dir).is_ok_and(|l| {
        l.tensor_names()
            .iter()
            .any(|k| k.starts_with(VISUAL_PREFIX) || k.starts_with("visual."))
    })
}

fn probe_linear_out_rows(
    loader: &SafetensorsLoader,
    prefix: &str,
) -> Result<Option<usize>, HfError> {
    for (suffix, axis) in [(".weight", 0), (".weight_packed", 0), (".qweight", 1)] {
        let key = format!("{prefix}{suffix}");
        if loader.has(&key) {
            return Ok(loader.tensor_info(&key)?.2.shape.get(axis).copied());
        }
    }
    Ok(None)
}

fn has_proj_tensor(loader: &SafetensorsLoader, prefix: &str) -> bool {
    [".weight", ".qweight", ".weight_packed"]
        .iter()
        .any(|s| loader.has(&format!("{prefix}{s}")))
}

fn loader_has_embedded_mtp(loader: &SafetensorsLoader) -> bool {
    let core_ok = EXPECTED_MTP_TENSORS
        .iter()
        .filter(|&&n| {
            n != "mtp.layers.0.mlp.experts.gate_up_proj"
                && n != "mtp.layers.0.mlp.experts.down_proj"
        })
        .all(|n| loader.has(n));
    if !core_ok {
        return false;
    }
    (loader.has("mtp.layers.0.mlp.experts.gate_up_proj")
        && loader.has("mtp.layers.0.mlp.experts.down_proj"))
        || (has_proj_tensor(loader, "mtp.layers.0.mlp.experts.0.gate_proj")
            && has_proj_tensor(loader, "mtp.layers.0.mlp.experts.0.up_proj")
            && has_proj_tensor(loader, "mtp.layers.0.mlp.experts.0.down_proj"))
}

/// Returns `true` if `hf_dir` contains Qwen4 Native `mtp.*` weights.
#[must_use]
pub fn dir_has_embedded_mtp(hf_dir: &Path) -> bool {
    SafetensorsLoader::open(hf_dir).is_ok_and(|l| loader_has_embedded_mtp(&l))
}

/// Returns `true` if `path` contains Inkling-2-Mini 3-layer DSpark MTP weights.
#[must_use]
pub fn dir_has_dspark_mtp(path: &Path) -> bool {
    let st_path = if path.is_dir() {
        path.join(MTP_TENSORS_FILENAME)
    } else {
        path.to_path_buf()
    };
    st_path.is_file()
        && SafetensorsLoader::open_single_file(&st_path)
            .is_ok_and(|l| l.has("markov_head.markov_w1.weight") && l.has("fuse_weight"))
}

/// Returns `true` if a standalone `draft_model` is configured or `model_dir` has embedded MTP.
#[must_use]
pub fn has_available_draft(model_dir: &Path, draft_model: Option<&Path>) -> bool {
    draft_model.is_some_and(|p| !p.as_os_str().is_empty())
        || dir_has_embedded_mtp(model_dir)
        || dir_has_dspark_mtp(model_dir)
}

/// Resolves the tokenizer JSON path for `model_dir`.
#[must_use]
pub fn resolve_tokenizer_path(model_dir: &Path, override_path: Option<&Path>) -> Option<PathBuf> {
    if let Some(path) = override_path.filter(|p| !p.as_os_str().is_empty()) {
        return Some(path.to_path_buf());
    }
    [
        model_dir.join("tokenizer.json"),
        model_dir.join("tokenizer-compat").join("tokenizer.json"),
    ]
    .into_iter()
    .find(|p| p.is_file())
}

/// Estimates the conservative GPU VRAM reserve (bytes) required for a speculative drafter.
#[must_use]
pub fn estimate_draft_vram_reserve_bytes(target_dir: &Path, draft_dir: Option<&Path>) -> u64 {
    let dir = match draft_dir {
        Some(d) => d,
        None if dir_has_embedded_mtp(target_dir) || dir_has_dspark_mtp(target_dir) => target_dir,
        None => return 0,
    };
    inspect_hf_draft_dir(dir).map_or(512 * 1024 * 1024, |m| m.draft_reserve_bytes)
}

/// Inspects a local HuggingFace target model directory (`< 5 ms`, zero weight payload reads).
pub fn inspect_hf_dir(hf_dir: &Path) -> Result<HfDirManifest, HfError> {
    let hf_cfg = read_config_json(hf_dir)?;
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

    let parsed = match family {
        ModelFamily::FlashNextMoe => parse_flash_next_manifest(&hf_cfg, &loader, prequant)?,
        ModelFamily::Qwen38Dense => parse_qwen38_dense_manifest(&hf_cfg, &loader)?,
        ModelFamily::HybridMoe => parse_hybrid_moe_manifest(&hf_cfg, &loader)?,
        ModelFamily::InklingLoopedMoe => parse_inkling_manifest(&hf_cfg, &loader)?,
        ModelFamily::GptOssMoe => parse_gpt_oss_manifest(&hf_cfg, &loader)?,
        ModelFamily::MlaMoe => parse_mla_moe_manifest(&hf_cfg, &loader)?,
        ModelFamily::Qwen3Dense | ModelFamily::Eagle3Draft => {
            parse_qwen3_dense_manifest(&hf_cfg, &loader)?
        }
    };

    let draft_family = if has_dspark_mtp {
        Some(HfDraftFamily::DsparkMtp)
    } else if has_embedded_mtp {
        Some(HfDraftFamily::Qwen4Mtp)
    } else {
        None
    };
    let draft_reserve_bytes = match draft_family {
        Some(HfDraftFamily::Qwen4Mtp) => estimate_qwen4_mtp_vram(&parsed.config),
        Some(HfDraftFamily::DsparkMtp) => 384 * 1024 * 1024,
        _ => 0,
    };

    Ok(HfDirManifest {
        model_dir: hf_dir.to_path_buf(),
        config: parsed.config,
        family,
        draft_family,
        dflash2: None,
        prequant,
        moe_quant: parsed.moe_quant,
        lm_head_dtype: parsed.lm_head_dtype,
        gu_dtype: parsed.gu_dtype,
        dn_dtype: parsed.dn_dtype,
        fp8_block_size,
        layer_prefix: parsed.layer_prefix,
        has_vision,
        has_embedded_mtp,
        has_dspark_mtp,
        has_real_ple: parsed.ple_meta.is_some(),
        ple_meta: parsed.ple_meta,
        layer_dhc: parsed.layer_dhc,
        layer_mlp_dhc: parsed.layer_mlp_dhc,
        final_dhc: parsed.final_dhc,
        total_safetensors_bytes,
        draft_reserve_bytes,
        fingerprint,
    })
}

/// Inspects a local HuggingFace speculative drafter directory in `< 5 ms`.
pub fn inspect_hf_draft_dir(hf_dir: &Path) -> Result<HfDirManifest, HfError> {
    match detect_draft_family(hf_dir)? {
        HfDraftFamily::DsparkMtp => {
            let mut m = inspect_hf_dir(hf_dir)?;
            m.draft_family = Some(HfDraftFamily::DsparkMtp);
            m.draft_reserve_bytes = 384 * 1024 * 1024;
            Ok(m)
        }
        HfDraftFamily::Qwen4Mtp => {
            let hf_cfg = read_config_json(hf_dir)?;
            let config = parse_qwen4_mtp_config(&hf_cfg, 32_768)?;
            let reserve = estimate_qwen4_mtp_vram(&config);
            let mut m = HfDirManifest::draft_base(
                hf_dir,
                &config,
                ModelFamily::FlashNextMoe,
                HfDraftFamily::Qwen4Mtp,
                "mtp.layers.".to_owned(),
                reserve,
            )?;
            m.moe_quant = MoeQuantMode::W3GuW4Dn;
            m.gu_dtype = TensorDType::W3A16G64;
            m.has_embedded_mtp = true;
            Ok(m)
        }
        HfDraftFamily::DFlash2 => inspect_dflash2_dir(hf_dir),
        HfDraftFamily::Eagle3 => inspect_eagle3_dir(hf_dir),
    }
}

struct ParsedFamily {
    config: ModelConfig,
    layer_prefix: String,
    moe_quant: MoeQuantMode,
    lm_head_dtype: TensorDType,
    gu_dtype: TensorDType,
    dn_dtype: TensorDType,
    ple_meta: Option<HfPleMeta>,
    layer_dhc: Vec<Option<HfDynamicHcMeta>>,
    layer_mlp_dhc: Vec<Option<HfDynamicHcMeta>>,
    final_dhc: Option<HfDynamicHcMeta>,
}

impl ParsedFamily {
    fn basic(config: &ModelConfig, layer_prefix: String, lm_head_dtype: TensorDType) -> Self {
        Self {
            config: *config,
            layer_prefix,
            moe_quant: MoeQuantMode::W4a16G128,
            lm_head_dtype,
            gu_dtype: TensorDType::W4A16G128,
            dn_dtype: TensorDType::W4A16G128,
            ple_meta: None,
            layer_dhc: Vec::new(),
            layer_mlp_dhc: Vec::new(),
            final_dhc: None,
        }
    }
}

fn parse_core_config(tcfg: &Value, family: ModelFamily) -> Result<ModelConfig, HfError> {
    let (max_pos, rms_eps, rope_theta, req_hd, kv_def) = match family {
        ModelFamily::FlashNextMoe | ModelFamily::Qwen38Dense => {
            (262_144, 1e-6, 10_000_000.0, true, false)
        }
        ModelFamily::InklingLoopedMoe => (1_048_576, 1e-6, 1_000_000.0, false, false),
        ModelFamily::GptOssMoe => (131_072, 1e-5, 150_000.0, false, false),
        ModelFamily::MlaMoe => (131_072, 1e-5, 1_000_000.0, false, true),
        ModelFamily::HybridMoe | ModelFamily::Qwen3Dense | ModelFamily::Eagle3Draft => {
            (40_960, 1e-6, 1_000_000.0, false, false)
        }
    };
    let num_hidden_layers = req_u32(tcfg, "num_hidden_layers")?;
    let hidden_size = req_u32(tcfg, "hidden_size")?;
    let num_attention_heads = req_u32(tcfg, "num_attention_heads")?;
    let num_key_value_heads = if kv_def {
        opt_u32(tcfg, "num_key_value_heads").unwrap_or(num_attention_heads)
    } else {
        req_u32(tcfg, "num_key_value_heads")?
    };
    let head_dim = if req_hd {
        req_u32(tcfg, "head_dim")?
    } else {
        opt_u32(tcfg, "head_dim").unwrap_or(hidden_size / num_attention_heads.max(1))
    };
    let vocab_size = req_u32(tcfg, "vocab_size")?;
    Ok(ModelConfig {
        family,
        num_hidden_layers,
        hidden_size,
        num_attention_heads,
        num_key_value_heads,
        head_dim,
        vocab_size,
        active_lm_head_vocab: vocab_size,
        max_position_embeddings: opt_u32(tcfg, "max_position_embeddings").unwrap_or(max_pos),
        rms_norm_eps: opt_f32(tcfg, "rms_norm_eps").unwrap_or(rms_eps),
        rope_theta: parse_rope_theta(tcfg, None, rope_theta),
        tie_word_embeddings: opt_bool(tcfg, "tie_word_embeddings").unwrap_or(false),
        ..ModelConfig::default()
    })
}

fn parse_gdn_fields(tcfg: &Value, cfg: &mut ModelConfig) -> Result<(), HfError> {
    cfg.gdn_num_k_heads = req_u32(tcfg, "linear_num_key_heads")?;
    cfg.gdn_num_v_heads = req_u32(tcfg, "linear_num_value_heads")?;
    cfg.gdn_head_dim = req_u32(tcfg, "linear_value_head_dim")?;
    cfg.gdn_conv_k = opt_u32(tcfg, "linear_conv_kernel_dim").unwrap_or(4);
    cfg.partial_rotary_dim = parse_partial_rotary_dim(tcfg, cfg.head_dim);
    cfg.attn_gate_type = AttnGateType::Sigmoid;
    Ok(())
}

fn detect_lang_layer_prefix(loader: &SafetensorsLoader, extra: &[&str]) -> String {
    if loader.has("model.language_model.layers.0.input_layernorm.weight")
        || extra.iter().any(|k| loader.has(k))
    {
        "model.language_model.layers.".to_owned()
    } else {
        "model.layers.".to_owned()
    }
}

fn probe_lm_head_dtype(
    loader: &SafetensorsLoader,
    allow_nvfp4: bool,
    allow_prequant: bool,
    fallback: TensorDType,
) -> TensorDType {
    if allow_nvfp4 && loader_has_nvfp4(loader, "lm_head") {
        TensorDType::Nvfp4G16
    } else if allow_prequant && loader_has_prequant(loader, "lm_head") {
        TensorDType::W4A16G128
    } else {
        fallback
    }
}

fn parse_rope_yarn(
    tcfg: &Value,
    fallback_rope_params: bool,
    default_factor: f32,
    default_truncate: bool,
) -> Option<RopeYarnParams> {
    let rs = tcfg
        .get("rope_scaling")
        .or_else(|| {
            fallback_rope_params
                .then(|| tcfg.get("rope_parameters"))
                .flatten()
        })
        .filter(|v| !v.is_null())?;
    let rtype = rs
        .get("rope_type")
        .or_else(|| rs.get("type"))
        .and_then(Value::as_str)
        .unwrap_or("");
    if !rtype.eq_ignore_ascii_case("yarn") {
        return None;
    }
    Some(RopeYarnParams {
        factor: opt_f32(rs, "factor").unwrap_or(default_factor),
        original_max_pos: opt_u32(rs, "original_max_position_embeddings").unwrap_or(4096),
        beta_fast: opt_f32(rs, "beta_fast").unwrap_or(32.0),
        beta_slow: opt_f32(rs, "beta_slow").unwrap_or(1.0),
        truncate: opt_bool(rs, "truncate").unwrap_or(default_truncate),
        mscale: opt_f32(rs, "mscale").unwrap_or(1.0),
        mscale_all_dim: opt_f32(rs, "mscale_all_dim").unwrap_or(0.0),
    })
}

fn probe_dhc_meta(
    loader: &SafetensorsLoader,
    hc_prefix: &str,
    default_lowrank: usize,
    check_inject: bool,
) -> Result<Option<HfDynamicHcMeta>, HfError> {
    let down_prefix = format!("{hc_prefix}.input_mix_weight_down");
    let Some(lr_raw) = probe_linear_out_rows(loader, &down_prefix)? else {
        return Ok(None);
    };
    let lowrank = if lr_raw > 0 { lr_raw } else { default_lowrank };
    let up_k_pad = align_up_u64(lowrank as u64, W4A16G128Spec::GROUP_SIZE as u64) as usize;
    let up_prefix = format!("{hc_prefix}.input_mix_weight_up");
    // `dhc4_fused_2k` shares one format across `down` and `up`; only keep W4 when the whole block
    // is pre-quantized (or `up` is absent in header-only fixtures) so BF16 weights never degrade.
    let down_prequant = loader_has_prequant(loader, &down_prefix);
    let up_prequant =
        !has_proj_tensor(loader, &up_prefix) || loader_has_prequant(loader, &up_prefix);
    let dtype = if down_prequant && up_prequant {
        TensorDType::W4A16G128
    } else {
        TensorDType::Q8_0
    };
    let has_inject = check_inject && loader.has(&format!("{hc_prefix}.block_inject_weight.weight"));
    Ok(Some(HfDynamicHcMeta {
        dtype,
        lowrank,
        up_k_pad,
        has_inject,
    }))
}

fn parse_flash_next_manifest(
    hf_cfg: &Value,
    loader: &SafetensorsLoader,
    prequant: PreQuantFormat,
) -> Result<ParsedFamily, HfError> {
    let tcfg = hf_cfg.get("text_config").unwrap_or(hf_cfg);
    let mut cfg = parse_core_config(tcfg, ModelFamily::FlashNextMoe)?;
    parse_gdn_fields(tcfg, &mut cfg)?;
    if let Some(gdn_k) = opt_u32(tcfg, "linear_key_head_dim").filter(|&k| k != cfg.gdn_head_dim) {
        return Err(HfError::InvalidInput(format!(
            "FlashNextMoe requires linear_key_head_dim ({gdn_k}) == linear_value_head_dim ({})",
            cfg.gdn_head_dim
        )));
    }
    let raw_hc_count = opt_u32(tcfg, "hc_count").unwrap_or(4);
    if !matches!(raw_hc_count, 1 | 4) {
        return Err(HfError::InvalidInput(format!(
            "FlashNextMoe supports hc_count in {{1, 4}}, got {raw_hc_count}"
        )));
    }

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
    let ple_heads = if ple_layer_ids.is_empty() {
        0
    } else {
        ngram_size.saturating_sub(1) * opt_u32(tcfg, "heads_per_ngram").unwrap_or(8)
    };
    let ple_dim = opt_u32(tcfg, "ple_embed_dim")
        .unwrap_or(cfg.hidden_size)
        .checked_div(ple_heads)
        .unwrap_or(0);

    let layer_prefix = detect_lang_layer_prefix(
        loader,
        &[
            "model.language_model.layers.0.attn_hyper_connection.hc_norm.weight",
            "model.language_model.embed_tokens.weight",
        ],
    );
    let has_indexer_tensors = (0..cfg.num_hidden_layers).any(|l| {
        has_proj_tensor(
            loader,
            &format!("{layer_prefix}{l}.self_attn.indexer.index_qk_proj"),
        )
    });
    let mtype_lower = tcfg
        .get("model_type")
        .or_else(|| hf_cfg.get("model_type"))
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_ascii_lowercase();

    let moe_inter = req_u32(tcfg, "moe_intermediate_size")?;
    cfg.intermediate_size = moe_inter;
    cfg.has_qk_norm = true;
    cfg.num_experts = req_u32(tcfg, "num_experts")?;
    cfg.num_experts_per_tok = req_u32(tcfg, "num_experts_per_tok")?;
    cfg.moe_intermediate_size = moe_inter;
    cfg.norm_topk_prob = opt_bool(tcfg, "norm_topk_prob").unwrap_or(true);
    cfg.decoder_sparse_step = 1;
    cfg.num_shared_experts = 1;
    cfg.full_attn_stride = resolve_full_attn_stride(tcfg, cfg.num_hidden_layers)?;
    cfg.gdn_gate_type =
        if mtype_lower.starts_with("qwen3_5") || mtype_lower.starts_with("qwen3_next") {
            AttnGateType::Swish
        } else {
            AttnGateType::Sigmoid
        };
    cfg.qsa_indexer_heads = match opt_u32(tcfg, "indexer_n_heads") {
        Some(h) => h,
        None if has_indexer_tensors => 4,
        None => 0,
    };
    cfg.qsa_indexer_head_dim = opt_u32(tcfg, "indexer_head_dim").unwrap_or(128);
    cfg.qsa_compress = opt_u32(tcfg, "indexer_compress_ratio").unwrap_or(4);
    cfg.qsa_budget = opt_u32(tcfg, "indexer_budget").unwrap_or(2048);
    cfg.hc_count = 4;
    cfg.hc_lowrank = opt_u32(tcfg, "hc_lowrank").unwrap_or(320);
    cfg.shared_inter = opt_u32(tcfg, "shared_expert_intermediate_size").unwrap_or(640);
    (cfg.ple_layer, cfg.ple_ngram, cfg.ple_heads, cfg.ple_dim) =
        (ple_layer, ngram_size, ple_heads, ple_dim);
    cfg.validate()?;

    let moe_quant = infer_prequant_moe_mode(hf_cfg).unwrap_or(MoeQuantMode::W4a16G128);
    let is_autoround = prequant == PreQuantFormat::AutoRound;
    let (gu_dtype, dn_dtype) =
        crate::load::probe_expert_dtypes(loader, &layer_prefix, 0, moe_quant);

    let mut layer_dhc = Vec::with_capacity(cfg.num_hidden_layers as usize);
    let mut layer_mlp_dhc = Vec::with_capacity(cfg.num_hidden_layers as usize);
    for l in 0..cfg.num_hidden_layers {
        let attn_pfx = format!("{layer_prefix}{l}.attn_hyper_connection");
        let mlp_pfx = format!("{layer_prefix}{l}.mlp_hyper_connection");
        layer_dhc.push(probe_dhc_meta(
            loader,
            &attn_pfx,
            cfg.hc_lowrank as usize,
            true,
        )?);
        layer_mlp_dhc.push(probe_dhc_meta(
            loader,
            &mlp_pfx,
            cfg.hc_lowrank as usize,
            true,
        )?);
    }
    let final_hc = if layer_prefix.starts_with("model.language_model.") {
        "model.language_model.hyper_connection_mixer"
    } else {
        "model.hyper_connection_mixer"
    };
    let final_dhc = probe_dhc_meta(loader, final_hc, cfg.hc_lowrank as usize, false)?;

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
        (cfg.ple_heads, cfg.ple_dim, cfg.ple_layer, cfg.ple_ngram) = (0, 0, 0, 0);
    }

    Ok(ParsedFamily {
        config: cfg,
        layer_prefix,
        moe_quant,
        lm_head_dtype: probe_lm_head_dtype(loader, true, true, TensorDType::Q8_0),
        gu_dtype,
        dn_dtype,
        ple_meta,
        layer_dhc,
        layer_mlp_dhc,
        final_dhc,
    })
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
        let Some(first_idx) = arr
            .iter()
            .position(|v| v.as_str() == Some("full_attention"))
        else {
            return Ok(n_layers.saturating_add(1).max(1));
        };
        let stride = (first_idx + 1) as u32;
        for (idx, item) in arr.iter().enumerate() {
            let is_full = match item.as_str() {
                Some("full_attention") => true,
                Some("linear_attention") => false,
                other => {
                    return Err(HfError::InvalidInput(format!(
                        "unsupported FlashNextMoe layer_types[{idx}] = {other:?}"
                    )));
                }
            };
            if is_full != ((idx as u32) + 1).is_multiple_of(stride) {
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
    let key_proj_prefix = format!("{layer_prefix}{ple_layer}.ple.key_proj");
    if ple_dim == 0 || !has_proj_tensor(loader, &key_proj_prefix) {
        return Ok(None);
    }
    let conv_key = format!("{layer_prefix}{ple_layer}.ple.conv1d.weight");
    let conv_k = if loader.has(&conv_key) {
        loader
            .tensor_info(&conv_key)?
            .2
            .shape
            .last()
            .copied()
            .unwrap_or(4)
    } else {
        4
    };
    let shard_prefix =
        format!("{layer_prefix}{ple_layer}.ple.ple_embedding.ngram_embedding.shard_");
    let mut raw_shards: Vec<(usize, String)> = loader
        .tensor_names()
        .into_iter()
        .filter_map(|name| {
            let idx = name
                .strip_prefix(&shard_prefix)?
                .split('.')
                .next()?
                .parse()
                .ok()?;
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
    let weight_scale = loader
        .has(&scale_key)
        .then(|| loader.load_f32(&scale_key).map(|(_, v)| v.first().copied()))
        .transpose()?
        .flatten();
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
) -> Result<ParsedFamily, HfError> {
    let tcfg = hf_cfg.get("text_config").unwrap_or(hf_cfg);
    let mut cfg = parse_core_config(tcfg, ModelFamily::Qwen38Dense)?;
    parse_gdn_fields(tcfg, &mut cfg)?;
    cfg.intermediate_size = req_u32(tcfg, "intermediate_size")?;
    cfg.full_attn_stride = opt_u32(tcfg, "full_attention_interval").unwrap_or(4);
    cfg.gdn_gate_type = AttnGateType::Swish;
    cfg.validate()?;
    Ok(ParsedFamily::basic(
        &cfg,
        detect_lang_layer_prefix(loader, &[]),
        probe_lm_head_dtype(loader, true, false, TensorDType::W4A16G128),
    ))
}

fn parse_hybrid_moe_manifest(
    hf_cfg: &Value,
    loader: &SafetensorsLoader,
) -> Result<ParsedFamily, HfError> {
    let mut cfg = parse_core_config(hf_cfg, ModelFamily::HybridMoe)?;
    let moe_inter = req_u32(hf_cfg, "moe_intermediate_size")?;
    (cfg.intermediate_size, cfg.moe_intermediate_size) = (moe_inter, moe_inter);
    cfg.num_experts = req_u32(hf_cfg, "num_experts")?;
    cfg.num_experts_per_tok = req_u32(hf_cfg, "num_experts_per_tok")?;
    cfg.norm_topk_prob = opt_bool(hf_cfg, "norm_topk_prob").unwrap_or(true);
    cfg.decoder_sparse_step = opt_u32(hf_cfg, "decoder_sparse_step").unwrap_or(1);
    cfg.validate()?;

    let mut out = ParsedFamily::basic(
        &cfg,
        "model.layers.".to_owned(),
        probe_lm_head_dtype(
            loader,
            !cfg.tie_word_embeddings,
            !cfg.tie_word_embeddings,
            TensorDType::Q8_0,
        ),
    );
    (out.gu_dtype, out.dn_dtype) =
        crate::load::probe_expert_dtypes(loader, "model.layers.", 0, MoeQuantMode::W4a16G128);
    Ok(out)
}

fn parse_inkling_manifest(
    hf_cfg: &Value,
    loader: &SafetensorsLoader,
) -> Result<ParsedFamily, HfError> {
    let raw_cfg = hf_cfg.get("text_config").unwrap_or(hf_cfg);
    let llm_prefix = if loader.has("model.llm.embed.weight") {
        "model.llm"
    } else {
        "model"
    };
    let is_real_inkling2 = loader.has(&format!("{llm_prefix}.embed.weight"));
    let mut cfg = parse_core_config(raw_cfg, ModelFamily::InklingLoopedMoe)?;
    let num_experts = opt_u32_any(&[raw_cfg], &["n_routed_experts", "num_experts"]).unwrap_or(0);
    let moe_inter =
        opt_u32_any(&[raw_cfg], &["moe_intermediate_size", "intermediate_size"]).unwrap_or(1152);
    let empty = Value::Object(serde_json::Map::new());
    let loop_cfg = raw_cfg.get("loop_config").unwrap_or(&empty);
    let unpadded = opt_u32(raw_cfg, "unpadded_vocab_size").unwrap_or(cfg.vocab_size);
    if is_real_inkling2 && unpadded < cfg.vocab_size {
        cfg.active_lm_head_vocab =
            align_up_u64(u64::from(unpadded), W4A16G128Spec::TILE_N as u64) as u32;
    }
    (
        cfg.intermediate_size,
        cfg.moe_intermediate_size,
        cfg.num_experts,
    ) = (moe_inter, moe_inter, num_experts);
    let n_layers = cfg.num_hidden_layers;
    let u32_raw = |k: &[&str], d: u32| opt_u32_any(&[raw_cfg], k).unwrap_or(d);
    let u32_both = |k: &[&str], d: u32| opt_u32_any(&[raw_cfg, loop_cfg], k).unwrap_or(d);
    let f32_raw = |k: &[&str], d: f32| opt_f32_any(&[raw_cfg], k).unwrap_or(d);
    cfg.max_position_embeddings =
        u32_raw(&["model_max_length", "max_position_embeddings"], 1_048_576);
    cfg.num_experts_per_tok = u32_raw(
        &["num_experts_per_tok", "moe_top_k"],
        if num_experts > 0 { 8 } else { 0 },
    );
    cfg.loop_start_layer = u32_both(&["loop_start_layer", "core_start", "start_layer"], 0);
    cfg.loop_end_layer = u32_both(&["loop_end_layer", "core_end", "end_layer"], n_layers);
    cfg.loop_count = u32_both(
        &["loop_repeats", "loop_count", "num_passes", "num_loops"],
        2,
    );
    cfg.controller_rank = u32_both(&["controller_rank", "gate_rank"], 64);
    cfg.swa_window_size = u32_raw(
        &["sliding_window_size", "sliding_window", "local_window"],
        1024,
    );
    cfg.global_attn_stride = u32_raw(&["global_attn_stride"], 6);
    cfg.sconv_taps = u32_raw(&["sconv_kernel_size"], 4);
    cfg.attnres_block_size = u32_raw(&["n_layers_per_attn_res_block", "attnres_block_size"], 6);
    cfg.swiglu_gate_cap = f32_raw(&["mlp_gate_softcap", "gate_cap"], 4.0);
    cfg.swiglu_up_cap = f32_raw(&["mlp_up_softcap", "up_cap"], 25.0);
    cfg.final_logit_softcap = f32_raw(&["final_logit_softcapping", "logit_softcap"], 30.0);
    cfg.qk_clip = f32_raw(&["qk_l2_clip_threshold", "qk_clip"], 22.627);
    cfg.rel_pos_clip = f32_raw(&["rel_l2_clip_threshold", "rel_clip"], 8.0);
    cfg.route_scale = f32_raw(&["route_scale"], 1.0);
    cfg.router_use_sigmoid = opt_bool(raw_cfg, "use_gate_bias").unwrap_or(is_real_inkling2)
        || opt_bool(raw_cfg, "router_use_sigmoid")
            .or_else(|| opt_u32(raw_cfg, "router_use_sigmoid").map(|v| v != 0))
            .unwrap_or(false);
    cfg.validate()?;

    let lm_is_nvfp4 = loader_has_nvfp4(loader, &format!("{llm_prefix}.unembed"))
        || loader_has_nvfp4(loader, "lm_head");
    let exp_pfx = format!("{llm_prefix}.layers.0.mlp.experts");
    let exp_is_nvfp4 = loader.has(&format!("{exp_pfx}.w13_weight_scale_2"))
        || (loader.has(&format!("{exp_pfx}.w13_weight_amax"))
            && loader.has(&format!("{exp_pfx}.w13_weight_outer_scale_denominator")))
        || loader_has_nvfp4(loader, &format!("{exp_pfx}.0.gate_proj"));
    let pick = |b| {
        if b {
            TensorDType::Nvfp4G16
        } else {
            TensorDType::W4A16G128
        }
    };
    let mut out = ParsedFamily::basic(&cfg, format!("{llm_prefix}.layers."), pick(lm_is_nvfp4));
    (out.gu_dtype, out.dn_dtype) = (pick(exp_is_nvfp4), pick(exp_is_nvfp4));
    Ok(out)
}

fn parse_qwen3_dense_manifest(
    hf_cfg: &Value,
    loader: &SafetensorsLoader,
) -> Result<ParsedFamily, HfError> {
    let tcfg = hf_cfg.get("text_config").unwrap_or(hf_cfg);
    if ["attention_bias", "qkv_bias", "mlp_bias"]
        .iter()
        .any(|k| opt_bool(tcfg, k).unwrap_or(false))
    {
        return Err(HfError::InvalidInput(
            "Qwen3Dense does not support attention_bias, qkv_bias, or mlp_bias".into(),
        ));
    }
    let swa_active = tcfg
        .get("sliding_window")
        .and_then(Value::as_u64)
        .is_some_and(|w| w > 0)
        && opt_bool(tcfg, "use_sliding_window").unwrap_or(true);
    if swa_active {
        return Err(HfError::InvalidInput(
            "Qwen3Dense does not support sliding_window attention".into(),
        ));
    }
    let mut cfg = parse_core_config(tcfg, ModelFamily::Qwen3Dense)?;
    let model_type = tcfg
        .get("model_type")
        .or_else(|| hf_cfg.get("model_type"))
        .and_then(Value::as_str)
        .map(str::to_ascii_lowercase);
    if matches!(model_type.as_deref(), Some("llama" | "mistral")) && cfg.head_dim != 128 {
        return Err(HfError::InvalidInput(format!(
            "model_type {:?} requires head_dim=128 on Qwen3Dense (got {})",
            model_type.as_deref().unwrap_or(""),
            cfg.head_dim
        )));
    }
    let layer_prefix =
        detect_lang_layer_prefix(loader, &["model.language_model.embed_tokens.weight"]);
    cfg.intermediate_size = req_u32(tcfg, "intermediate_size")?;
    cfg.has_qk_norm = loader.has(&format!("{layer_prefix}0.self_attn.q_norm.weight"))
        && loader.has(&format!("{layer_prefix}0.self_attn.k_norm.weight"));
    cfg.validate()?;
    Ok(ParsedFamily::basic(
        &cfg,
        layer_prefix,
        probe_lm_head_dtype(loader, true, true, TensorDType::Q8_0),
    ))
}

fn parse_gpt_oss_manifest(
    hf_cfg: &Value,
    loader: &SafetensorsLoader,
) -> Result<ParsedFamily, HfError> {
    let tcfg = hf_cfg.get("text_config").unwrap_or(hf_cfg);
    let mut cfg = parse_core_config(tcfg, ModelFamily::GptOssMoe)?;
    let inter = req_u32(tcfg, "intermediate_size")?;
    (cfg.intermediate_size, cfg.moe_intermediate_size) = (inter, inter);
    cfg.num_experts = opt_u32_any(&[tcfg], &["num_local_experts", "num_experts"]).unwrap_or(32);
    cfg.num_experts_per_tok =
        opt_u32_any(&[tcfg], &["experts_per_token", "num_experts_per_tok"]).unwrap_or(4);
    cfg.norm_topk_prob = true;
    cfg.decoder_sparse_step = 1;
    cfg.swa_window_size = opt_u32(tcfg, "sliding_window").unwrap_or(128);
    cfg.global_attn_stride = tcfg
        .get("layer_types")
        .and_then(Value::as_array)
        .map_or_else(
            || opt_u32(tcfg, "global_attn_stride").unwrap_or(2),
            |arr| {
                arr.iter()
                    .position(|v| v.as_str() == Some("full_attention"))
                    .map_or(0, |i| (i as u32) + 1)
            },
        );
    cfg.has_attention_bias = opt_bool(tcfg, "attention_bias").unwrap_or(true);
    cfg.swiglu_limit = opt_f32(tcfg, "swiglu_limit").unwrap_or(7.0);
    cfg.rope_yarn = parse_rope_yarn(tcfg, false, 32.0, false);
    cfg.validate()?;

    let mut out = ParsedFamily::basic(
        &cfg,
        detect_lang_layer_prefix(loader, &[]),
        TensorDType::Q8_0,
    );
    (out.gu_dtype, out.dn_dtype) = (TensorDType::Mxfp4G32, TensorDType::Mxfp4G32);
    Ok(out)
}

fn parse_mla_moe_manifest(
    hf_cfg: &Value,
    loader: &SafetensorsLoader,
) -> Result<ParsedFamily, HfError> {
    let tcfg = hf_cfg.get("text_config").unwrap_or(hf_cfg);
    let mut cfg = parse_core_config(tcfg, ModelFamily::MlaMoe)?;
    let (qk_nope, qk_rope) = (
        req_u32(tcfg, "qk_nope_head_dim")?,
        req_u32(tcfg, "qk_rope_head_dim")?,
    );
    let moe_inter = req_u32(tcfg, "moe_intermediate_size")?;
    let n_shared = opt_u32(tcfg, "n_shared_experts").unwrap_or(1);
    let rope_yarn = parse_rope_yarn(tcfg, true, 1.0, true);
    cfg.intermediate_size = req_u32(tcfg, "intermediate_size")?;
    cfg.head_dim = qk_nope + qk_rope;
    cfg.has_qk_norm = false;
    cfg.num_experts =
        opt_u32_any(&[tcfg], &["n_routed_experts", "num_experts"]).ok_or_else(|| {
            HfError::InvalidInput("MLA config.json missing n_routed_experts/num_experts".into())
        })?;
    cfg.num_experts_per_tok = req_u32(tcfg, "num_experts_per_tok")?;
    cfg.moe_intermediate_size = moe_inter;
    cfg.norm_topk_prob = opt_bool(tcfg, "norm_topk_prob").unwrap_or(true);
    cfg.decoder_sparse_step = 1;
    cfg.num_shared_experts = n_shared;
    cfg.shared_inter = opt_u32(tcfg, "shared_expert_intermediate_size")
        .unwrap_or(moe_inter.saturating_mul(n_shared.max(1)));
    cfg.router_use_sigmoid = true;
    cfg.q_lora_rank = req_u32(tcfg, "q_lora_rank")?;
    cfg.kv_lora_rank = req_u32(tcfg, "kv_lora_rank")?;
    cfg.qk_nope_head_dim = qk_nope;
    cfg.qk_rope_head_dim = qk_rope;
    cfg.v_head_dim = req_u32(tcfg, "v_head_dim")?;
    cfg.first_k_dense_replace = opt_u32(tcfg, "first_k_dense_replace").unwrap_or(1);
    cfg.n_group = opt_u32(tcfg, "n_group").unwrap_or(1);
    cfg.topk_group = opt_u32(tcfg, "topk_group").unwrap_or(1);
    cfg.routed_scaling_factor = opt_f32(tcfg, "routed_scaling_factor").unwrap_or(1.0);
    cfg.rope_interleave = opt_bool(tcfg, "rope_interleave")
        .or_else(|| {
            tcfg.get("rope_parameters")
                .and_then(|r| opt_bool(r, "rope_interleave"))
        })
        .unwrap_or(true);
    cfg.mscale_all_dim = rope_yarn.map_or(0.0, |y| y.mscale_all_dim);
    cfg.rope_yarn = rope_yarn;
    cfg.validate()?;

    let moe_quant = infer_prequant_moe_mode(hf_cfg).unwrap_or(MoeQuantMode::W4a16G128);
    let mut out = ParsedFamily::basic(
        &cfg,
        detect_lang_layer_prefix(loader, &[]),
        probe_lm_head_dtype(loader, false, true, TensorDType::Q8_0),
    );
    out.moe_quant = moe_quant;
    out.gu_dtype = moe_quant.gate_up_dtype();
    out.dn_dtype = moe_quant.down_dtype();
    Ok(out)
}
