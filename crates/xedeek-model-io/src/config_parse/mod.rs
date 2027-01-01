//! Single-source-of-truth HuggingFace `config.json` + Safetensors header metadata inspector.
//!
//! Performs **Pass 1** inspection in `< 5 ms` without reading weight payload bytes.

pub(crate) mod draft_parse;
mod family;
mod manifest;
pub mod sniffer;

use std::path::{Path, PathBuf};

use serde_json::Value;
use xedeek_core::{
    AttnBias, AttnGateType, Mamba2Config, ModelConfig, ModelFamily, MoeConfig, MtpConfig,
    NemoChonkBlock, NemoChonkConfig, NemoChonkFfnKind, NemoChonkMixerKind, NemotronHLayerKind,
    TensorDType, TokenMixerConfig, NEMOCHONK_MAX_BLOCKS, NEMOTRON_H_MAX_LAYERS,
};

pub use self::manifest::{
    compute_hf_dir_fingerprint, parse_fp8_block_size, HfDirManifest, HfDraftFamily,
    HfDynamicHcMeta, HfPleDtype, HfPleMeta, HfPleScaleSpan, HfPleShardSpan, PleRamQuant,
    EXPECTED_MTP_TENSORS, VISUAL_PREFIX,
};
use self::manifest::{
    parse_raw_hf_config, raw_fp8_block_size, raw_model_type, raw_partial_rotary_dim,
    raw_rope_theta, raw_rope_yarn, raw_text, raw_top_k, read_config_json, req_u32,
    sum_safetensors_bytes, BoolOrU32, EosTokenId, RawHfConfig,
};
use crate::mone::load_mone_retained_map;
use crate::prequant::{
    detect_prequant_format, infer_prequant_moe_mode, loader_has_fp8_per_channel, loader_has_mxfp8,
    loader_has_nvfp4, loader_has_prequant, MoeQuantMode, PreQuantFormat,
};
use crate::quant_ext::align_up_u64;
use crate::safetensors::SafetensorsLoader;
use crate::HfError;
use draft_parse::{
    estimate_embedded_mtp_vram, has_dflash2_config_markers, has_eagle3_config_markers,
    inspect_dflash2_dir, inspect_eagle3_dir,
};
pub use draft_parse::{
    load_embedded_mtp_manifest_and_vocab, parse_embedded_mtp_config, EmbeddedMtpManifest,
};
pub use family::detect_model_family;
use family::{detect_model_family_raw, is_nemochonk_params};

/// Auto-detects the speculative drafter family ([`HfDraftFamily`]) from a local HF directory or GGUF.
pub fn detect_draft_family(hf_dir: &Path) -> Result<HfDraftFamily, HfError> {
    if crate::gguf::is_gguf_model_path(hf_dir) {
        if gguf_has_embedded_mtp(hf_dir) {
            return Ok(HfDraftFamily::Qwen4Mtp);
        }
        return Err(HfError::InvalidInput(format!(
            "GGUF checkpoint {} has no embedded MTP layer (blk.{{nl}}.nextn.*)",
            hf_dir.display()
        )));
    }
    if dir_matches_st(hf_dir, loader_has_nemochonk_mtp) {
        return Ok(HfDraftFamily::NemoChonkMtp);
    }
    if dir_matches_st(hf_dir, loader_has_dhc_embedded_mtp) {
        return Ok(HfDraftFamily::Qwen4Mtp);
    }
    let hf_cfg = read_config_json(hf_dir)?;
    let raw = parse_raw_hf_config(&hf_cfg)?;
    if has_dflash2_config_markers(&raw) {
        return Ok(HfDraftFamily::DFlash2);
    }
    if has_eagle3_config_markers(&raw) {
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
        "could not detect supported drafter family (DFlash2, EAGLE-3, or Qwen4/NemoChonk MTP) in {}",
        hf_dir.display()
    )))
}

/// Returns `true` if `hf_dir` contains Qwen3-VL / Qwen4 `model.visual.*` tensors.
#[must_use]
pub fn dir_has_vision_weights(hf_dir: &Path) -> bool {
    if crate::gguf::is_gguf_model_path(hf_dir) {
        return false;
    }
    SafetensorsLoader::open_path(hf_dir).is_ok_and(|l| {
        l.tensor_names()
            .iter()
            .any(|k| k.starts_with(VISUAL_PREFIX) || k.starts_with("visual."))
    })
}

fn has_proj_tensor(loader: &SafetensorsLoader, prefix: &str) -> bool {
    [".weight", ".qweight", ".weight_packed"]
        .iter()
        .any(|s| loader.has(&format!("{prefix}{s}")))
}

fn loader_has_nemochonk_mtp(loader: &SafetensorsLoader) -> bool {
    loader.has("mtp_layers.0.gate.weight")
}

fn loader_has_prequant_moe_expert(loader: &SafetensorsLoader, prefix: &str) -> bool {
    loader_has_prequant(loader, prefix) || loader_has_nvfp4(loader, prefix)
}

fn loader_has_dhc_embedded_mtp(loader: &SafetensorsLoader) -> bool {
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
    // Online lossy W4/W3 quantization is unsupported, so only advertise embedded DHC MTP
    // when its routed experts are already pre-quantized (AutoRound/compressed-tensors/NVFP4).
    loader_has_prequant_moe_expert(loader, "mtp.layers.0.mlp.experts.0.gate_proj")
        && loader_has_prequant_moe_expert(loader, "mtp.layers.0.mlp.experts.0.up_proj")
        && loader_has_prequant_moe_expert(loader, "mtp.layers.0.mlp.experts.0.down_proj")
}

fn dir_matches_st(hf_dir: &Path, pred: fn(&SafetensorsLoader) -> bool) -> bool {
    !crate::gguf::is_gguf_model_path(hf_dir)
        && SafetensorsLoader::open(hf_dir).is_ok_and(|l| pred(&l))
}

fn gguf_has_embedded_mtp(path: &Path) -> bool {
    crate::gguf::is_gguf_model_path(path)
        && crate::gguf::GgufLoader::open(path)
            .and_then(|g| inspect_gguf(&g, path))
            .is_ok_and(|m| m.has_embedded_mtp)
}

/// Builds a Pass-1 [`HfDirManifest`] for an open [`crate::gguf::GgufLoader`] (`< 5 ms`, zero weight reads).
pub fn inspect_gguf(
    gguf: &crate::gguf::GgufLoader,
    model_path: &Path,
) -> Result<HfDirManifest, HfError> {
    let meta = crate::gguf::config::parse_gguf_arch_meta(gguf)?;
    let extras = crate::gguf::config::probe_gguf_flash_next_extras(gguf, &meta)?;
    let fingerprint = crate::gguf::compute_gguf_fingerprint(gguf.shard_paths())?;
    let has_real_ple = extras.ple_meta.is_some();
    let draft_family = extras.has_embedded_mtp.then_some(HfDraftFamily::Qwen4Mtp);
    let draft_reserve_bytes = if extras.has_embedded_mtp {
        estimate_embedded_mtp_vram(&meta.config)
    } else {
        0
    };
    Ok(HfDirManifest {
        model_dir: model_path.to_path_buf(),
        config: meta.config,
        family: meta.config.family,
        draft_family,
        dflash2: None,
        prequant: PreQuantFormat::None,
        moe_quant: meta.moe_quant,
        lm_head_dtype: meta.lm_head_dtype,
        gu_dtype: meta.gu_dtype,
        dn_dtype: meta.dn_dtype,
        layer_moe_quants: meta.layer_moe_quants,
        fp8_block_size: (128, 128),
        layer_prefix: crate::gguf::config::GGUF_VIRTUAL_LAYER_PREFIX.to_owned(),
        has_vision: false,
        has_embedded_mtp: extras.has_embedded_mtp,
        has_real_ple,
        ple_meta: extras.ple_meta,
        layer_dhc: extras.layer_dhc,
        layer_mlp_dhc: extras.layer_mlp_dhc,
        final_dhc: extras.final_dhc,
        mone_retained: None,
        total_safetensors_bytes: gguf.total_bytes(),
        draft_reserve_bytes,
        fingerprint,
    })
}

/// Pass-1 metadata inspector (`< 5 ms`, zero weight payload reads) dispatching cleanly between
/// single/split GGUF checkpoints and HuggingFace/Mistral Safetensors directories.
pub fn inspect_model_path(path: &Path) -> Result<HfDirManifest, HfError> {
    if crate::gguf::is_gguf_model_path(path) {
        let gguf = crate::gguf::GgufLoader::open(path)?;
        inspect_gguf(&gguf, path)
    } else {
        inspect_hf_dir(path)
    }
}

/// Returns `true` if `hf_dir` contains embedded MTP weights (`Qwen4` `mtp.*`/GGUF `blk.{nl}.nextn.*`
/// or `NemoChonk` `mtp_layers.*`).
#[must_use]
pub fn dir_has_embedded_mtp(hf_dir: &Path) -> bool {
    if crate::gguf::is_gguf_model_path(hf_dir) {
        return gguf_has_embedded_mtp(hf_dir);
    }
    dir_matches_st(hf_dir, |l| {
        loader_has_nemochonk_mtp(l) || loader_has_dhc_embedded_mtp(l)
    })
}

/// Returns `true` if a standalone `draft_model` is configured or `model_dir` has embedded MTP.
#[must_use]
pub fn has_available_draft(model_dir: &Path, draft_model: Option<&Path>) -> bool {
    if let Some(d) = draft_model.filter(|p| !p.as_os_str().is_empty()) {
        if crate::gguf::is_gguf_model_path(d) {
            return gguf_has_embedded_mtp(d);
        }
        return !crate::gguf::is_gguf_model_path(model_dir);
    }
    dir_has_embedded_mtp(model_dir)
}

/// Resolves the tokenizer JSON path for `model_dir`.
#[must_use]
pub fn resolve_tokenizer_path(model_dir: &Path, override_path: Option<&Path>) -> Option<PathBuf> {
    if let Some(path) = override_path.filter(|p| !p.as_os_str().is_empty()) {
        return Some(path.to_path_buf());
    }
    if !model_dir.is_dir() {
        return None;
    }
    [
        model_dir.join("tokenizer.json"),
        model_dir.join("tekken.json"),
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
        None if dir_has_embedded_mtp(target_dir) => target_dir,
        None => return 0,
    };
    if crate::gguf::is_gguf_model_path(dir) {
        return inspect_model_path(dir)
            .ok()
            .filter(|m| m.has_embedded_mtp)
            .map_or(0, |m| m.draft_reserve_bytes);
    }
    if crate::gguf::is_gguf_model_path(target_dir) {
        return 0;
    }
    inspect_hf_draft_dir(dir).map_or(512 * 1024 * 1024, |m| m.draft_reserve_bytes)
}

/// Inspects a local HuggingFace target model directory (`< 5 ms`, zero weight payload reads).
pub fn inspect_hf_dir(hf_dir: &Path) -> Result<HfDirManifest, HfError> {
    let hf_cfg = read_config_json(hf_dir)?;
    let is_nc = is_nemochonk_params(&hf_cfg);
    let raw = if is_nc {
        RawHfConfig::default()
    } else {
        parse_raw_hf_config(&hf_cfg)?
    };
    let family = if is_nc {
        ModelFamily::NemoChonk
    } else {
        detect_model_family_raw(&raw)?
    };
    let prequant = detect_prequant_format(&hf_cfg)?;
    let loader = SafetensorsLoader::open(hf_dir)?;
    let fingerprint = compute_hf_dir_fingerprint(hf_dir)?;
    let total_safetensors_bytes = sum_safetensors_bytes(hf_dir);
    let fp8_block_size = raw_fp8_block_size(&raw);

    let has_vision = loader.tensor_names().iter().any(|k| {
        k.starts_with(VISUAL_PREFIX) || k.starts_with("visual.") || k.starts_with("vision_encoder.")
    });
    let has_nemochonk_mtp = is_nc && loader_has_nemochonk_mtp(&loader);
    let has_embedded_mtp = loader_has_dhc_embedded_mtp(&loader) || has_nemochonk_mtp;

    let parsed = match family {
        ModelFamily::FlashNextMoe => parse_flash_next_manifest(&raw, &hf_cfg, &loader, prequant)?,
        ModelFamily::Qwen38Dense => parse_qwen38_dense_manifest(&raw, &loader)?,
        ModelFamily::HybridMoe => parse_hybrid_moe_manifest(&raw, &loader)?,
        ModelFamily::InklingLoopedMoe => parse_inkling_manifest(&raw, &loader)?,
        ModelFamily::GptOssMoe => parse_gpt_oss_manifest(&raw, &loader)?,
        ModelFamily::MlaMoe => parse_mla_moe_manifest(&raw, &hf_cfg, &loader)?,
        ModelFamily::NemoChonk => parse_nemochonk_manifest(&hf_cfg, &loader)?,
        ModelFamily::NemotronH => parse_nemotron_h_manifest(&raw, &loader)?,
        ModelFamily::Qwen3Dense | ModelFamily::Eagle3Draft => {
            parse_qwen3_dense_manifest(&raw, &loader)?
        }
    };

    let draft_family = if has_nemochonk_mtp {
        Some(HfDraftFamily::NemoChonkMtp)
    } else if has_embedded_mtp {
        Some(HfDraftFamily::Qwen4Mtp)
    } else {
        None
    };
    let draft_reserve_bytes = match draft_family {
        Some(HfDraftFamily::Qwen4Mtp) => estimate_embedded_mtp_vram(&parsed.config),
        Some(HfDraftFamily::NemoChonkMtp) => 128 * 1024 * 1024,
        _ => 0,
    };

    let mone_retained = load_mone_retained_map(
        hf_dir,
        &parsed.layer_prefix,
        parsed.config.num_hidden_layers as usize,
        parsed.config.moe.num_experts as usize,
    )?;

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
        layer_moe_quants: Vec::new(),
        fp8_block_size,
        layer_prefix: parsed.layer_prefix,
        has_vision,
        has_embedded_mtp,
        has_real_ple: parsed.ple_meta.is_some(),
        ple_meta: parsed.ple_meta,
        layer_dhc: parsed.layer_dhc,
        layer_mlp_dhc: parsed.layer_mlp_dhc,
        final_dhc: parsed.final_dhc,
        mone_retained,
        total_safetensors_bytes,
        draft_reserve_bytes,
        fingerprint,
    })
}

/// Inspects a local HuggingFace speculative drafter directory in `< 5 ms`.
pub fn inspect_hf_draft_dir(hf_dir: &Path) -> Result<HfDirManifest, HfError> {
    if crate::gguf::is_gguf_model_path(hf_dir) {
        let gguf = crate::gguf::GgufLoader::open(hf_dir)?;
        let mut m = inspect_gguf(&gguf, hf_dir)?;
        if !m.has_embedded_mtp {
            return Err(HfError::InvalidInput(format!(
                "GGUF checkpoint {} has no embedded MTP layer",
                hf_dir.display()
            )));
        }
        m.config.num_hidden_layers = 1;
        m.config.mixer.full_attn_stride = 1;
        m.config.active_lm_head_vocab = m.config.vocab_size.min(32_768) & !63;
        "mtp.layers.".clone_into(&mut m.layer_prefix);
        m.draft_family = Some(HfDraftFamily::Qwen4Mtp);
        return Ok(m);
    }
    match detect_draft_family(hf_dir)? {
        HfDraftFamily::Qwen4Mtp => {
            let hf_cfg = read_config_json(hf_dir)?;
            let config = parse_embedded_mtp_config(&hf_cfg, 32_768)?;
            let reserve = estimate_embedded_mtp_vram(&config);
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
        HfDraftFamily::NemoChonkMtp => {
            let m = inspect_hf_dir(hf_dir)?;
            HfDirManifest::draft_base(
                hf_dir,
                &m.config,
                ModelFamily::NemoChonk,
                HfDraftFamily::NemoChonkMtp,
                "mtp_layers.".to_owned(),
                128 * 1024 * 1024,
            )
        }
    }
}

/// Resolves GDN output gate activation consistently across legacy manifest parsing and
/// `ModelSniffer`: Qwen3.5 / Qwen3-Next (including `qwen3_5_moe`) use `Swish`, while
/// Hyper-Connection (`hc_count`) and other MoE GDN checkpoints use `Sigmoid`.
pub(crate) fn resolve_gdn_gate_type(model_type: Option<&str>, tcfg: &RawHfConfig) -> AttnGateType {
    let mtype = model_type
        .or(tcfg.model_type.as_deref())
        .unwrap_or("")
        .to_ascii_lowercase();
    if mtype.starts_with("qwen3_5") || mtype.starts_with("qwen3_next") {
        AttnGateType::Swish
    } else if tcfg.hc_count.is_some() || tcfg.num_experts.unwrap_or(0) > 0 {
        AttnGateType::Sigmoid
    } else {
        AttnGateType::Swish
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

fn parse_core_config(tcfg: &RawHfConfig, family: ModelFamily) -> Result<ModelConfig, HfError> {
    let (max_pos, rms_eps, rope_theta, req_hd, kv_def) = match family {
        ModelFamily::FlashNextMoe | ModelFamily::Qwen38Dense => {
            (262_144, 1e-6, 10_000_000.0, true, false)
        }
        ModelFamily::InklingLoopedMoe => (1_048_576, 1e-6, 1_000_000.0, false, false),
        ModelFamily::GptOssMoe => (131_072, 1e-5, 150_000.0, false, false),
        ModelFamily::MlaMoe => (131_072, 1e-5, 1_000_000.0, false, true),
        ModelFamily::NemoChonk => (1_048_576, 1e-5, 10_000.0, false, false),
        ModelFamily::NemotronH => (1_048_576, 1e-5, 0.0, false, false),
        ModelFamily::HybridMoe | ModelFamily::Qwen3Dense | ModelFamily::Eagle3Draft => {
            (40_960, 1e-6, 1_000_000.0, false, false)
        }
    };
    let num_hidden_layers = req_u32(tcfg.num_hidden_layers, "num_hidden_layers")?;
    let hidden_size = req_u32(tcfg.hidden_size, "hidden_size")?;
    let num_attention_heads = req_u32(tcfg.num_attention_heads, "num_attention_heads")?;
    let num_key_value_heads = if kv_def {
        tcfg.num_key_value_heads.unwrap_or(num_attention_heads)
    } else {
        req_u32(tcfg.num_key_value_heads, "num_key_value_heads")?
    };
    let head_dim = if req_hd {
        req_u32(tcfg.head_dim, "head_dim")?
    } else {
        tcfg.head_dim
            .unwrap_or(hidden_size / num_attention_heads.max(1))
    };
    let vocab_size = req_u32(tcfg.vocab_size, "vocab_size")?;
    let mut cfg = ModelConfig {
        family,
        num_hidden_layers,
        hidden_size,
        num_attention_heads,
        num_key_value_heads,
        head_dim,
        vocab_size,
        active_lm_head_vocab: vocab_size,
        max_position_embeddings: tcfg.max_position_embeddings.unwrap_or(max_pos),
        rms_norm_eps: tcfg
            .rms_norm_eps
            .or(tcfg.layer_norm_epsilon)
            .or(tcfg.norm_eps)
            .map_or(rms_eps, |v| v as f32),
        rope_theta: raw_rope_theta(tcfg, None, rope_theta),
        tie_word_embeddings: tcfg.tie_word_embeddings.unwrap_or(false),
        ..ModelConfig::default()
    };
    if let Some(sec) = tcfg
        .rope_scaling
        .as_ref()
        .and_then(|r| r.mrope_section)
        .or_else(|| tcfg.rope_parameters.as_ref().and_then(|r| r.mrope_section))
    {
        cfg.mixer.mrope_section = sec;
    }
    if let Some(inter) = tcfg
        .rope_scaling
        .as_ref()
        .and_then(|r| r.mrope_interleaved)
        .or_else(|| {
            tcfg.rope_parameters
                .as_ref()
                .and_then(|r| r.mrope_interleaved)
        })
    {
        cfg.mixer.mrope_interleaved = inter;
    }
    Ok(cfg)
}

fn parse_gdn_fields(tcfg: &RawHfConfig, cfg: &mut ModelConfig) -> Result<(), HfError> {
    let m = &mut cfg.mixer;
    m.gdn_num_k_heads = req_u32(tcfg.linear_num_key_heads, "linear_num_key_heads")?;
    m.gdn_num_v_heads = req_u32(tcfg.linear_num_value_heads, "linear_num_value_heads")?;
    m.gdn_head_dim = req_u32(tcfg.linear_value_head_dim, "linear_value_head_dim")?;
    m.gdn_conv_k = tcfg.linear_conv_kernel_dim.unwrap_or(4);
    m.partial_rotary_dim = raw_partial_rotary_dim(tcfg, cfg.head_dim);
    m.attn_gate_type = AttnGateType::Sigmoid;
    Ok(())
}

fn detect_lang_layer_prefix(loader: &SafetensorsLoader, extra: &[&str]) -> String {
    if loader.has("model.language_model.layers.0.input_layernorm.weight")
        || extra.iter().any(|k| loader.has(k))
    {
        "model.language_model.layers.".to_owned()
    } else if loader.has("layers.0.input_layernorm.weight")
        && !loader.has("model.layers.0.input_layernorm.weight")
    {
        "layers.".to_owned()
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
    } else if loader_has_mxfp8(loader, "lm_head") {
        TensorDType::Mxfp8G32
    } else if loader_has_fp8_per_channel(loader, "lm_head") {
        TensorDType::Fp8E4M3
    } else {
        fallback
    }
}

#[inline]
const fn f16_or_q8_for_dims(rows: u32, cols: u32) -> TensorDType {
    if rows > 0 && rows.is_multiple_of(16) && cols > 0 && cols.is_multiple_of(64) {
        TensorDType::F16
    } else {
        TensorDType::Q8_0
    }
}

fn probe_dhc_meta(
    loader: &SafetensorsLoader,
    hc_prefix: &str,
    default_lowrank: usize,
    check_inject: bool,
) -> Result<Option<HfDynamicHcMeta>, HfError> {
    let down_prefix = format!("{hc_prefix}.input_mix_weight_down");
    let Some((lr_raw, _)) = crate::load::probe_linear_dims(loader, &down_prefix)? else {
        return Ok(None);
    };
    let lowrank = if lr_raw > 0 { lr_raw } else { default_lowrank };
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
    let k_align = dtype.quant_spec().map_or(1, |s| s.k_align) as u64;
    let up_k_pad = align_up_u64(lowrank as u64, k_align) as usize;
    let has_inject = check_inject && loader.has(&format!("{hc_prefix}.block_inject_weight.weight"));
    Ok(Some(HfDynamicHcMeta {
        dtype,
        lowrank,
        up_k_pad,
        has_inject,
    }))
}

type FlashNextDhcTables = (
    Vec<Option<HfDynamicHcMeta>>,
    Vec<Option<HfDynamicHcMeta>>,
    Option<HfDynamicHcMeta>,
);

fn probe_flash_next_dhc(
    loader: &SafetensorsLoader,
    layer_prefix: &str,
    num_hidden_layers: u32,
    hc_lowrank: usize,
) -> Result<FlashNextDhcTables, HfError> {
    let mut layer_dhc = Vec::with_capacity(num_hidden_layers as usize);
    let mut layer_mlp_dhc = Vec::with_capacity(num_hidden_layers as usize);
    for l in 0..num_hidden_layers {
        let attn_pfx = format!("{layer_prefix}{l}.attn_hyper_connection");
        let mlp_pfx = format!("{layer_prefix}{l}.mlp_hyper_connection");
        layer_dhc.push(probe_dhc_meta(loader, &attn_pfx, hc_lowrank, true)?);
        layer_mlp_dhc.push(probe_dhc_meta(loader, &mlp_pfx, hc_lowrank, true)?);
    }
    let final_hc = if layer_prefix.starts_with("model.language_model.") {
        "model.language_model.hyper_connection_mixer"
    } else {
        "model.hyper_connection_mixer"
    };
    let final_dhc = probe_dhc_meta(loader, final_hc, hc_lowrank, false)?;
    Ok((layer_dhc, layer_mlp_dhc, final_dhc))
}

fn resolve_flash_next_ple_dims(tcfg: &RawHfConfig, hidden_size: u32) -> (u32, u32, u32, u32) {
    let ple_layer_ids = tcfg.ple_layer_ids.as_deref().unwrap_or(&[2]);
    let ple_layer = ple_layer_ids.first().map_or(0, |&id| id.saturating_sub(1));
    let ngram_size = tcfg.ngram_size.unwrap_or(3);
    let ple_heads = if ple_layer_ids.is_empty() {
        0
    } else {
        ngram_size.saturating_sub(1) * tcfg.heads_per_ngram.unwrap_or(8)
    };
    let ple_dim = tcfg
        .ple_embed_dim
        .unwrap_or(hidden_size)
        .checked_div(ple_heads)
        .unwrap_or(0);
    (ple_layer, ngram_size, ple_heads, ple_dim)
}

fn parse_flash_next_manifest(
    raw: &RawHfConfig,
    hf_cfg: &Value,
    loader: &SafetensorsLoader,
    prequant: PreQuantFormat,
) -> Result<ParsedFamily, HfError> {
    let tcfg = raw_text(raw);
    let mut cfg = parse_core_config(tcfg, ModelFamily::FlashNextMoe)?;
    parse_gdn_fields(tcfg, &mut cfg)?;
    if let Some(gdn_k) = tcfg
        .linear_key_head_dim
        .filter(|&k| k != cfg.mixer.gdn_head_dim)
    {
        return Err(HfError::InvalidInput(format!(
            "FlashNextMoe requires linear_key_head_dim ({gdn_k}) == linear_value_head_dim ({})",
            cfg.mixer.gdn_head_dim
        )));
    }
    let raw_hc_count = tcfg.hc_count.unwrap_or(4);
    if !matches!(raw_hc_count, 1 | 4) {
        return Err(HfError::InvalidInput(format!(
            "FlashNextMoe supports hc_count in {{1, 4}}, got {raw_hc_count}"
        )));
    }

    let (ple_layer, ngram_size, ple_heads, ple_dim) =
        resolve_flash_next_ple_dims(tcfg, cfg.hidden_size);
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
    let mtype = raw_model_type(tcfg, raw);

    let moe_inter = req_u32(tcfg.moe_intermediate_size, "moe_intermediate_size")?;
    cfg.intermediate_size = moe_inter;
    let full_attn_stride = resolve_full_attn_stride(tcfg, cfg.num_hidden_layers)?;
    let (m, r, moe) = (&mut cfg.mixer, &mut cfg.residual, &mut cfg.moe);
    m.has_qk_norm = true;
    m.full_attn_stride = full_attn_stride;
    m.gdn_gate_type = resolve_gdn_gate_type(mtype, tcfg);
    m.qsa_indexer_heads = match tcfg.indexer_n_heads {
        Some(h) => h,
        None if has_indexer_tensors => 4,
        None => 0,
    };
    m.qsa_indexer_head_dim = tcfg.indexer_head_dim.unwrap_or(128);
    m.qsa_compress = tcfg.indexer_compress_ratio.unwrap_or(4);
    m.qsa_budget = tcfg.indexer_budget.unwrap_or(2048);
    moe.num_experts = req_u32(tcfg.num_experts, "num_experts")?;
    moe.num_experts_per_tok = req_u32(raw_top_k(tcfg), "num_experts_per_tok")?;
    moe.moe_intermediate_size = moe_inter;
    moe.norm_topk_prob = tcfg.norm_topk_prob.unwrap_or(true);
    moe.decoder_sparse_step = 1;
    moe.num_shared_experts = 1;
    moe.shared_inter = tcfg.shared_expert_intermediate_size.unwrap_or(640);
    // FlashNext runtime embeds 1-stream checkpoints (`raw_hc_count == 1`) into 4-stream static HC.
    r.hc_count = 4;
    r.hc_lowrank = tcfg.hc_lowrank.unwrap_or(320);
    (r.ple_layer, r.ple_ngram, r.ple_heads, r.ple_dim) =
        (ple_layer, ngram_size, ple_heads, ple_dim);
    cfg.validate()?;

    let moe_quant = infer_prequant_moe_mode(hf_cfg).unwrap_or(MoeQuantMode::W4a16G128);
    let (gu_dtype, dn_dtype) =
        crate::load::probe_expert_dtypes(loader, &layer_prefix, 0, moe_quant);
    let (layer_dhc, layer_mlp_dhc, final_dhc) = probe_flash_next_dhc(
        loader,
        &layer_prefix,
        cfg.num_hidden_layers,
        cfg.residual.hc_lowrank as usize,
    )?;

    let eos_token_id = tcfg
        .eos_token_id
        .as_ref()
        .or(raw.eos_token_id.as_ref())
        .and_then(EosTokenId::first)
        .unwrap_or(248_044);
    let ple_meta = discover_ple_meta(
        loader,
        &layer_prefix,
        ple_layer,
        ple_dim as usize,
        prequant == PreQuantFormat::AutoRound,
        eos_token_id,
    )?;
    if ple_meta.is_none() && tcfg.ple_layer_ids.is_none() {
        let r = &mut cfg.residual;
        (r.ple_heads, r.ple_dim, r.ple_layer, r.ple_ngram) = (0, 0, 0, 0);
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

fn resolve_full_attn_stride(tcfg: &RawHfConfig, n_layers: u32) -> Result<u32, HfError> {
    if let Some(interval) = tcfg.full_attention_interval {
        if interval == 0 {
            return Err(HfError::InvalidInput(
                "config.json full_attention_interval must be >= 1".into(),
            ));
        }
        return Ok(interval);
    }
    if let Some(arr) = tcfg.layer_types.as_deref() {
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

fn parse_ple_shard_span(
    loader: &SafetensorsLoader,
    shard_prefix: &str,
    idx: usize,
    name: &str,
    ple_dim: usize,
    row_start: u64,
) -> Result<HfPleShardSpan, HfError> {
    let span = loader.tensor_file_span(name)?;
    if span.info.shape.len() != 2 {
        return Err(HfError::InvalidShape(format!(
            "PLE shard {name} expected 2D shape, got {:?}",
            span.info.shape
        )));
    }
    let (dtype, scale_span) = match span.info.dtype.as_str() {
        "BF16" => (HfPleDtype::Bf16, None),
        "F16" => (HfPleDtype::F16, None),
        "F8_E4M3" => (HfPleDtype::Fp8E4M3, None),
        "U8" | "F4" | "E2M1" => {
            if !ple_dim.is_multiple_of(16) {
                return Err(HfError::InvalidShape(format!(
                    "NVFP4 PLE shard {name} requires ple_dim ({ple_dim}) divisible by 16"
                )));
            }
            let sc_name = format!("{shard_prefix}{idx}.weight_scale");
            let sc_span = loader.tensor_file_span(&sc_name)?;
            if !matches!(sc_span.info.dtype.as_str(), "F8_E4M3" | "U8") {
                return Err(HfError::UnsupportedDtype(format!(
                    "NVFP4 PLE scale {sc_name} expected F8_E4M3/U8, got {:?}",
                    sc_span.info.dtype
                )));
            }
            if sc_span.info.shape.len() != 2
                || sc_span.info.shape[0] != span.info.shape[0]
                || sc_span.info.shape[1] != ple_dim / 16
            {
                return Err(HfError::InvalidShape(format!(
                    "NVFP4 PLE scale {sc_name} shape {:?} != [{}, {}]",
                    sc_span.info.shape,
                    span.info.shape[0],
                    ple_dim / 16
                )));
            }
            (
                HfPleDtype::Nvfp4E2M1,
                Some(HfPleScaleSpan {
                    path: sc_span.path,
                    byte_offset: sc_span.byte_offset,
                    byte_len: sc_span.byte_len,
                }),
            )
        }
        other => {
            return Err(HfError::UnsupportedDtype(format!(
                "unsupported PLE shard dtype {other:?} for {name}"
            )));
        }
    };
    let expected_cols = match dtype {
        HfPleDtype::Nvfp4E2M1 => ple_dim / 2,
        _ => ple_dim,
    };
    if span.info.shape[1] != expected_cols {
        return Err(HfError::InvalidShape(format!(
            "PLE shard {name} shape {:?} does not match expected cols={expected_cols} (ple_dim={ple_dim})",
            span.info.shape
        )));
    }
    Ok(HfPleShardSpan {
        shard_index: idx,
        path: span.path,
        byte_offset: span.byte_offset,
        byte_len: span.byte_len,
        row_start,
        row_count: span.info.shape[0] as u64,
        dtype,
        scale_span,
    })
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
                .strip_suffix(".weight")?
                .parse()
                .ok()?;
            Some((idx, name))
        })
        .collect();
    raw_shards.sort_unstable_by_key(|&(idx, _)| idx);

    let mut shards = Vec::with_capacity(raw_shards.len());
    let mut running_row = 0u64;
    for (idx, name) in raw_shards {
        let shard = parse_ple_shard_span(loader, &shard_prefix, idx, &name, ple_dim, running_row)?;
        running_row += shard.row_count;
        shards.push(shard);
    }
    let has_nvfp4_shards = shards.iter().any(|s| s.dtype == HfPleDtype::Nvfp4E2M1);
    let scale_key =
        format!("{layer_prefix}{ple_layer}.ple.ple_embedding.ngram_embedding.weight_scale");
    let scale2_key =
        format!("{layer_prefix}{ple_layer}.ple.ple_embedding.ngram_embedding.weight_scale_2");
    let weight_scale = if has_nvfp4_shards {
        let gs = loader
            .load_f32(&scale2_key)?
            .1
            .first()
            .copied()
            .ok_or_else(|| HfError::InvalidShape(format!("empty NVFP4 PLE scale {scale2_key}")))?;
        if !gs.is_finite() {
            return Err(HfError::InvalidInput(format!(
                "non-finite NVFP4 PLE weight_scale_2 ({gs}) for {scale2_key}"
            )));
        }
        Some(gs)
    } else {
        loader
            .has(&scale_key)
            .then(|| loader.load_f32(&scale_key).map(|(_, v)| v.first().copied()))
            .transpose()?
            .flatten()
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
    raw: &RawHfConfig,
    loader: &SafetensorsLoader,
) -> Result<ParsedFamily, HfError> {
    let tcfg = raw_text(raw);
    let mut cfg = parse_core_config(tcfg, ModelFamily::Qwen38Dense)?;
    parse_gdn_fields(tcfg, &mut cfg)?;
    cfg.intermediate_size = req_u32(tcfg.intermediate_size, "intermediate_size")?;
    cfg.mixer.full_attn_stride = tcfg.full_attention_interval.unwrap_or(4);
    cfg.mixer.gdn_gate_type = AttnGateType::Swish;
    cfg.validate()?;
    Ok(ParsedFamily::basic(
        &cfg,
        detect_lang_layer_prefix(loader, &[]),
        probe_lm_head_dtype(loader, true, false, TensorDType::W4A16G128),
    ))
}

fn resolve_leading_dense_layers(
    tcfg: &RawHfConfig,
    num_layers: u32,
    default_dense: u32,
) -> Result<u32, HfError> {
    if let Some(types) = tcfg.mlp_layer_types.as_deref() {
        if types.len() != num_layers as usize {
            return Err(HfError::InvalidInput(format!(
                "mlp_layer_types len {} != num_hidden_layers {num_layers}",
                types.len()
            )));
        }
        let first_sparse = types
            .iter()
            .position(|t| t != "dense")
            .unwrap_or(types.len());
        if types[first_sparse..].iter().any(|t| t != "sparse") {
            return Err(HfError::InvalidInput(
                "mlp_layer_types must be leading \"dense\" layers followed by \"sparse\" layers"
                    .into(),
            ));
        }
        return Ok(first_sparse as u32);
    }
    let first_dense = tcfg.first_k_dense_replace.unwrap_or(default_dense);
    if first_dense > num_layers {
        return Err(HfError::InvalidInput(format!(
            "first_k_dense_replace ({first_dense}) > num_hidden_layers ({num_layers})"
        )));
    }
    Ok(first_dense)
}

fn parse_hybrid_moe_manifest(
    raw: &RawHfConfig,
    loader: &SafetensorsLoader,
) -> Result<ParsedFamily, HfError> {
    let tcfg = raw_text(raw);
    let is_minicpm5 =
        raw_model_type(tcfg, raw).is_some_and(|m| m.eq_ignore_ascii_case("minicpm5_moe"));
    if is_minicpm5 && tcfg.use_gated_attention == Some(false) {
        return Err(HfError::InvalidInput(
            "minicpm5_moe requires use_gated_attention=true".into(),
        ));
    }
    let mut cfg = parse_core_config(tcfg, ModelFamily::HybridMoe)?;
    if is_minicpm5 {
        cfg.max_position_embeddings = tcfg.max_position_embeddings.unwrap_or(524_288);
        cfg.rope_theta = raw_rope_theta(tcfg, None, 5_000_000.0);
        cfg.mixer.has_qk_norm = loader.has("model.layers.0.self_attn.q_norm.weight")
            && loader.has("model.layers.0.self_attn.k_norm.weight");
        cfg.mixer.attn_gate_type = AttnGateType::Sigmoid;
    } else if tcfg.use_gated_attention == Some(true) {
        cfg.mixer.attn_gate_type = AttnGateType::Sigmoid;
    }
    let first_dense =
        resolve_leading_dense_layers(tcfg, cfg.num_hidden_layers, u32::from(is_minicpm5))?;
    let moe_inter = req_u32(tcfg.moe_intermediate_size, "moe_intermediate_size")?;
    cfg.intermediate_size = if first_dense > 0 {
        req_u32(tcfg.intermediate_size, "intermediate_size")?
    } else {
        moe_inter
    };
    let n_shared = tcfg.n_shared_experts.unwrap_or(u32::from(is_minicpm5));
    let first_moe = first_dense as usize;
    let has_eb = first_moe < cfg.num_hidden_layers as usize
        && loader.has(&format!(
            "model.layers.{first_moe}.mlp.gate.e_score_correction_bias"
        ));
    let moe = &mut cfg.moe;
    moe.moe_intermediate_size = moe_inter;
    moe.num_experts = tcfg
        .n_routed_experts
        .or(tcfg.num_experts)
        .or(tcfg.num_local_experts)
        .ok_or_else(|| {
            HfError::InvalidInput("config.json missing integer key `num_experts`".into())
        })?;
    moe.num_experts_per_tok = req_u32(raw_top_k(tcfg), "num_experts_per_tok")?;
    moe.norm_topk_prob = tcfg.norm_topk_prob.unwrap_or(true);
    moe.decoder_sparse_step = tcfg.decoder_sparse_step.unwrap_or(1);
    moe.first_k_dense_replace = first_dense;
    moe.num_shared_experts = n_shared;
    moe.shared_inter = if n_shared > 0 {
        tcfg.shared_expert_intermediate_size
            .unwrap_or(moe_inter.saturating_mul(n_shared))
    } else {
        0
    };
    moe.router_use_sigmoid =
        is_minicpm5 || has_eb || tcfg.router_use_sigmoid.is_some_and(BoolOrU32::as_bool);
    moe.n_group = tcfg.n_group.unwrap_or(1);
    moe.topk_group = tcfg.topk_group.unwrap_or(1);
    moe.routed_scaling_factor =
        tcfg.routed_scaling_factor
            .unwrap_or(if is_minicpm5 { 3.66 } else { 1.0 });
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
    (out.gu_dtype, out.dn_dtype) = crate::load::probe_expert_dtypes(
        loader,
        "model.layers.",
        first_moe,
        MoeQuantMode::W4a16G128,
    );
    Ok(out)
}

fn parse_inkling_manifest(
    raw: &RawHfConfig,
    loader: &SafetensorsLoader,
) -> Result<ParsedFamily, HfError> {
    let tcfg = raw_text(raw);
    let llm_prefix = if loader.has("model.llm.embed.weight") {
        "model.llm"
    } else {
        "model"
    };
    let is_real_inkling2 = loader.has(&format!("{llm_prefix}.embed.weight"));
    let mut cfg = parse_core_config(tcfg, ModelFamily::InklingLoopedMoe)?;
    let num_experts = tcfg.n_routed_experts.or(tcfg.num_experts).unwrap_or(0);
    let moe_inter = tcfg
        .moe_intermediate_size
        .or(tcfg.intermediate_size)
        .unwrap_or(1152);
    let loop_cfg = tcfg.loop_config.as_ref();
    let unpadded = tcfg.unpadded_vocab_size.unwrap_or(cfg.vocab_size);
    if is_real_inkling2 && unpadded < cfg.vocab_size {
        let tile_n = TensorDType::W4A16G128.quant_spec().map_or(16, |s| s.tile_n) as u64;
        cfg.active_lm_head_vocab = align_up_u64(u64::from(unpadded), tile_n) as u32;
    }
    cfg.intermediate_size = moe_inter;
    let n_layers = cfg.num_hidden_layers;
    cfg.max_position_embeddings = tcfg
        .model_max_length
        .or(tcfg.max_position_embeddings)
        .unwrap_or(1_048_576);
    let (m, r, moe) = (&mut cfg.mixer, &mut cfg.residual, &mut cfg.moe);
    moe.moe_intermediate_size = moe_inter;
    moe.num_experts = num_experts;
    moe.num_experts_per_tok = raw_top_k(tcfg).unwrap_or(if num_experts > 0 { 8 } else { 0 });
    let lp = |a: Option<u32>, b: Option<u32>, d: u32| a.or(b).unwrap_or(d);
    r.loop_start_layer = lp(
        tcfg.loop_start_layer,
        loop_cfg.and_then(|c| c.loop_start_layer),
        0,
    );
    r.loop_end_layer = lp(
        tcfg.loop_end_layer,
        loop_cfg.and_then(|c| c.loop_end_layer),
        n_layers,
    );
    r.loop_count = lp(tcfg.loop_repeats, loop_cfg.and_then(|c| c.loop_repeats), 2);
    r.controller_rank = lp(
        tcfg.controller_rank,
        loop_cfg.and_then(|c| c.controller_rank),
        64,
    );
    m.swa_window_size = tcfg.sliding_window.unwrap_or(1024);
    m.global_attn_stride = tcfg.global_attn_stride.unwrap_or(6);
    m.sconv_taps = tcfg.sconv_kernel_size.unwrap_or(4);
    r.attnres_block_size = tcfg.n_layers_per_attn_res_block.unwrap_or(6);
    moe.swiglu_gate_cap = tcfg.mlp_gate_softcap.unwrap_or(4.0);
    moe.swiglu_up_cap = tcfg.mlp_up_softcap.unwrap_or(25.0);
    r.final_logit_softcap = tcfg.final_logit_softcapping.unwrap_or(30.0);
    m.qk_clip = tcfg.qk_l2_clip_threshold.unwrap_or(22.627);
    m.rel_pos_clip = tcfg.rel_l2_clip_threshold.unwrap_or(8.0);
    moe.route_scale = tcfg.route_scale.unwrap_or(1.0);
    moe.router_use_sigmoid = tcfg.use_gate_bias.unwrap_or(is_real_inkling2)
        || tcfg.router_use_sigmoid.is_some_and(BoolOrU32::as_bool);
    cfg.validate()?;

    let lm_is_nvfp4 = loader_has_nvfp4(loader, &format!("{llm_prefix}.unembed"))
        || loader_has_nvfp4(loader, "lm_head");
    let exp_pfx = format!("{llm_prefix}.layers.0.mlp.experts");
    let exp_is_nvfp4 = loader.has(&format!("{exp_pfx}.w13_weight_scale_2"))
        || (loader.has(&format!("{exp_pfx}.w13_weight_amax"))
            && loader.has(&format!("{exp_pfx}.w13_weight_outer_scale_denominator")))
        || loader_has_nvfp4(loader, &format!("{exp_pfx}.0.gate_proj"));
    let dt = |b| {
        if b {
            TensorDType::Nvfp4G16
        } else {
            TensorDType::W4A16G128
        }
    };
    let mut out = ParsedFamily::basic(&cfg, format!("{llm_prefix}.layers."), dt(lm_is_nvfp4));
    (out.gu_dtype, out.dn_dtype) = (dt(exp_is_nvfp4), dt(exp_is_nvfp4));
    Ok(out)
}

fn parse_qwen3_dense_manifest(
    raw: &RawHfConfig,
    loader: &SafetensorsLoader,
) -> Result<ParsedFamily, HfError> {
    let tcfg = raw_text(raw);
    if tcfg.attention_bias.unwrap_or(false)
        || tcfg.qkv_bias.unwrap_or(false)
        || tcfg.mlp_bias.unwrap_or(false)
    {
        return Err(HfError::InvalidInput(
            "Qwen3Dense does not support attention_bias, qkv_bias, or mlp_bias".into(),
        ));
    }
    if tcfg.sliding_window.is_some_and(|w| w > 0) && tcfg.use_sliding_window.unwrap_or(true) {
        return Err(HfError::InvalidInput(
            "Qwen3Dense does not support sliding_window attention".into(),
        ));
    }
    let mut cfg = parse_core_config(tcfg, ModelFamily::Qwen3Dense)?;
    let model_type = raw_model_type(tcfg, raw).map(str::to_ascii_lowercase);
    if matches!(model_type.as_deref(), Some("llama" | "mistral")) && cfg.head_dim != 128 {
        return Err(HfError::InvalidInput(format!(
            "model_type {:?} requires head_dim=128 on Qwen3Dense (got {})",
            model_type.as_deref().unwrap_or(""),
            cfg.head_dim
        )));
    }
    let layer_prefix =
        detect_lang_layer_prefix(loader, &["model.language_model.embed_tokens.weight"]);
    cfg.intermediate_size = req_u32(tcfg.intermediate_size, "intermediate_size")?;
    cfg.mixer.has_qk_norm = loader.has(&format!("{layer_prefix}0.self_attn.q_norm.weight"))
        && loader.has(&format!("{layer_prefix}0.self_attn.k_norm.weight"));
    cfg.validate()?;
    Ok(ParsedFamily::basic(
        &cfg,
        layer_prefix,
        probe_lm_head_dtype(loader, true, true, TensorDType::Q8_0),
    ))
}

fn parse_gpt_oss_manifest(
    raw: &RawHfConfig,
    loader: &SafetensorsLoader,
) -> Result<ParsedFamily, HfError> {
    let tcfg = raw_text(raw);
    let mut cfg = parse_core_config(tcfg, ModelFamily::GptOssMoe)?;
    let inter = req_u32(tcfg.intermediate_size, "intermediate_size")?;
    cfg.intermediate_size = inter;
    let (m, moe) = (&mut cfg.mixer, &mut cfg.moe);
    moe.moe_intermediate_size = inter;
    moe.num_experts = tcfg.num_local_experts.or(tcfg.num_experts).unwrap_or(32);
    moe.num_experts_per_tok = raw_top_k(tcfg).unwrap_or(4);
    moe.norm_topk_prob = true;
    moe.decoder_sparse_step = 1;
    moe.swiglu_limit = tcfg.swiglu_limit.unwrap_or(7.0);
    moe.uses_bias_router = true;
    m.swa_window_size = tcfg.sliding_window.unwrap_or(128);
    m.supports_mutable_m1_graph = cfg.head_dim == 64;
    m.global_attn_stride = tcfg.layer_types.as_deref().map_or_else(
        || tcfg.global_attn_stride.unwrap_or(2),
        |arr| {
            arr.iter()
                .position(|v| v.as_str() == Some("full_attention"))
                .map_or(0, |i| (i as u32) + 1)
        },
    );
    let has_bias = tcfg.attention_bias.unwrap_or(true);
    m.attn_bias = AttnBias::from_flags(has_bias, has_bias);
    m.rope_yarn = raw_rope_yarn(tcfg, false, 32.0, false);
    cfg.validate()?;

    let mut out = ParsedFamily::basic(
        &cfg,
        detect_lang_layer_prefix(loader, &[]),
        f16_or_q8_for_dims(cfg.vocab_size, cfg.hidden_size),
    );
    (out.gu_dtype, out.dn_dtype) = (TensorDType::Mxfp4G32, TensorDType::Mxfp4G32);
    Ok(out)
}

fn parse_mla_moe_manifest(
    raw: &RawHfConfig,
    hf_cfg: &Value,
    loader: &SafetensorsLoader,
) -> Result<ParsedFamily, HfError> {
    let tcfg = raw_text(raw);
    let mut cfg = parse_core_config(tcfg, ModelFamily::MlaMoe)?;
    let (qk_nope, qk_rope) = (
        req_u32(tcfg.qk_nope_head_dim, "qk_nope_head_dim")?,
        req_u32(tcfg.qk_rope_head_dim, "qk_rope_head_dim")?,
    );
    let moe_inter = req_u32(tcfg.moe_intermediate_size, "moe_intermediate_size")?;
    let n_shared = tcfg.n_shared_experts.unwrap_or(1);
    let rope_yarn = raw_rope_yarn(tcfg, true, 1.0, true);
    cfg.intermediate_size = req_u32(tcfg.intermediate_size, "intermediate_size")?;
    cfg.head_dim = qk_nope + qk_rope;
    let (m, moe) = (&mut cfg.mixer, &mut cfg.moe);
    m.has_qk_norm = false;
    (m.q_lora_rank, m.kv_lora_rank) = (
        req_u32(tcfg.q_lora_rank, "q_lora_rank")?,
        req_u32(tcfg.kv_lora_rank, "kv_lora_rank")?,
    );
    (m.qk_nope_head_dim, m.qk_rope_head_dim, m.v_head_dim) =
        (qk_nope, qk_rope, req_u32(tcfg.v_head_dim, "v_head_dim")?);
    m.rope_interleave = tcfg
        .rope_interleave
        .or_else(|| tcfg.rope_parameters.as_ref()?.rope_interleave)
        .unwrap_or(true);
    m.mscale_all_dim = rope_yarn.map_or(0.0, |y| y.mscale_all_dim);
    m.rope_yarn = rope_yarn;
    moe.num_experts = tcfg.n_routed_experts.or(tcfg.num_experts).ok_or_else(|| {
        HfError::InvalidInput("MLA config.json missing n_routed_experts/num_experts".into())
    })?;
    moe.num_experts_per_tok = req_u32(raw_top_k(tcfg), "num_experts_per_tok")?;
    (
        moe.moe_intermediate_size,
        moe.decoder_sparse_step,
        moe.num_shared_experts,
    ) = (moe_inter, 1, n_shared);
    moe.norm_topk_prob = tcfg.norm_topk_prob.unwrap_or(true);
    moe.shared_inter = tcfg
        .shared_expert_intermediate_size
        .unwrap_or(moe_inter.saturating_mul(n_shared.max(1)));
    moe.router_use_sigmoid = true;
    (moe.first_k_dense_replace, moe.n_group, moe.topk_group) = (
        tcfg.first_k_dense_replace.unwrap_or(1),
        tcfg.n_group.unwrap_or(1),
        tcfg.topk_group.unwrap_or(1),
    );
    moe.routed_scaling_factor = tcfg.routed_scaling_factor.unwrap_or(1.0);
    cfg.validate()?;

    let moe_quant = infer_prequant_moe_mode(hf_cfg).unwrap_or(MoeQuantMode::W4a16G128);
    let mut out = ParsedFamily::basic(
        &cfg,
        detect_lang_layer_prefix(loader, &[]),
        probe_lm_head_dtype(
            loader,
            false,
            true,
            f16_or_q8_for_dims(cfg.vocab_size, cfg.hidden_size),
        ),
    );
    out.moe_quant = moe_quant;
    out.gu_dtype = moe_quant.gate_up_dtype();
    out.dn_dtype = moe_quant.down_dtype();
    Ok(out)
}

fn json_u32(obj: &Value, key: &str) -> Result<u32, HfError> {
    obj.get(key)
        .and_then(Value::as_u64)
        .and_then(|v| u32::try_from(v).ok())
        .ok_or_else(|| HfError::InvalidInput(format!("params.json missing u32 field '{key}'")))
}

fn json_f32(obj: &Value, key: &str, default: f32) -> f32 {
    obj.get(key)
        .and_then(Value::as_f64)
        .map_or(default, |v| v as f32)
}

/// Parses a Mistral 5 Megatron `hybrid_layer_pattern` (e.g. `"M-M-M*EM..."`) into fused blocks.
///
/// # Errors
///
/// Returns [`HfError::InvalidInput`] on empty/unknown symbols, consecutive FFNs, or overflow.
pub fn parse_nemochonk_hybrid_pattern(
    pattern: &str,
    shortcut_moe_fused: bool,
) -> Result<(u32, u32, [NemoChonkBlock; NEMOCHONK_MAX_BLOCKS]), HfError> {
    let err = |msg: &str| HfError::InvalidInput(msg.into());
    let bytes = pattern.as_bytes();
    if bytes.is_empty() || u8::try_from(bytes.len()).is_err() {
        return Err(err("Invalid NemoChonk hybrid_layer_pattern length"));
    }
    let mut blocks = NemoChonkConfig::default().blocks;
    let mut num_blocks = 0usize;
    for (sub_idx, &ch) in bytes.iter().enumerate() {
        let sub = sub_idx as u8;
        match ch {
            b'M' | b'*' => {
                if num_blocks >= NEMOCHONK_MAX_BLOCKS {
                    return Err(err("NemoChonk block count exceeds NEMOCHONK_MAX_BLOCKS"));
                }
                let mixer = if ch == b'M' {
                    NemoChonkMixerKind::Gdp
                } else {
                    NemoChonkMixerKind::Dsa
                };
                blocks[num_blocks] = NemoChonkBlock {
                    mixer,
                    ffn: NemoChonkFfnKind::None,
                    mixer_sublayer: sub,
                    ffn_sublayer: sub,
                };
                num_blocks += 1;
            }
            b'-' | b'E' => {
                if num_blocks == 0 || !matches!(blocks[num_blocks - 1].ffn, NemoChonkFfnKind::None)
                {
                    return Err(err("NemoChonk FFN symbol must immediately follow a mixer"));
                }
                let blk = &mut blocks[num_blocks - 1];
                blk.ffn = if ch == b'-' {
                    NemoChonkFfnKind::Dense
                } else {
                    NemoChonkFfnKind::Moe
                };
                blk.ffn_sublayer = if ch == b'E' && shortcut_moe_fused {
                    blk.mixer_sublayer
                } else {
                    sub
                };
            }
            _ => return Err(err("Unknown symbol in NemoChonk hybrid_layer_pattern")),
        }
    }
    Ok((num_blocks as u32, bytes.len() as u32, blocks))
}

fn json_obj<'a>(obj: &'a Value, key: &str) -> Result<&'a Value, HfError> {
    obj.get(key)
        .ok_or_else(|| HfError::InvalidInput(format!("params.json missing {key}")))
}

fn parse_nemochonk_manifest(
    params: &Value,
    loader: &SafetensorsLoader,
) -> Result<ParsedFamily, HfError> {
    let (moe, gdp, dsa) = (
        json_obj(params, "moe")?,
        json_obj(params, "gdp")?,
        json_obj(params, "dsa")?,
    );
    let wr = params
        .get("residual")
        .and_then(|r| r.get("wide_residual"))
        .ok_or_else(|| {
            HfError::InvalidInput("params.json missing residual.wide_residual".into())
        })?;
    let pattern = params["hybrid_layer_pattern"]
        .as_str()
        .ok_or_else(|| HfError::InvalidInput("params.json missing hybrid_layer_pattern".into()))?;
    let (num_blocks, num_sublayers, blocks) = parse_nemochonk_hybrid_pattern(
        pattern,
        moe["shortcut_moe_pos1"].as_bool().unwrap_or(true),
    )?;
    let nc = NemoChonkConfig {
        num_blocks,
        num_sublayers,
        blocks,
        num_residual_streams: json_u32(wr, "num_residuals")?,
        wide_residual_max_forget: wr
            .get("retention")
            .map_or(0.1, |r| json_f32(r, "max_forget", 0.1)),
        gdp_num_heads: json_u32(gdp, "n_qk_heads")?,
        gdp_qk_head_dim: json_u32(gdp, "qk_head_dim")?,
        gdp_v_head_dim: json_u32(gdp, "v_head_dim")?,
        gdp_num_householder: json_u32(gdp, "num_householder")?,
        gdp_conv_k: json_u32(gdp, "conv_kernel_size")?,
        dsa_topk: json_u32(dsa, "topk")?,
        dsa_idx_heads: json_u32(dsa, "n_heads")?,
        dsa_idx_head_dim: json_u32(dsa, "head_dim")?,
        dsa_idx_norm_eps: json_f32(dsa, "norm_eps", 1e-6),
        moe_latent_dim: json_u32(moe, "expert_latent_dim")?,
        relu2_clamp_scale: json_f32(params, "squared_relu_tanh_clamp_scale", 16.0),
        router_bias_on_logits: moe["router_bias_space"].as_str() == Some("logit"),
    };
    let (vocab_size, expert_inter) = (
        json_u32(params, "vocab_size")?,
        json_u32(moe, "expert_hidden_dim")?,
    );
    let n_shared = moe["num_shared_experts"].as_u64().unwrap_or(1) as u32;
    let cfg = ModelConfig {
        family: ModelFamily::NemoChonk,
        num_hidden_layers: nc.num_blocks,
        hidden_size: json_u32(params, "dim")?,
        intermediate_size: json_u32(params, "hidden_dim")?,
        num_attention_heads: json_u32(params, "n_heads")?,
        num_key_value_heads: json_u32(params, "n_kv_heads")?,
        head_dim: json_u32(params, "head_dim")?,
        vocab_size,
        active_lm_head_vocab: vocab_size,
        max_position_embeddings: params["max_position_embeddings"]
            .as_u64()
            .unwrap_or(1_048_576) as u32,
        rms_norm_eps: json_f32(params, "norm_eps", 1e-5),
        rope_theta: json_f32(params, "rope_theta", 10_000.0),
        tie_word_embeddings: params["tied_embeddings"].as_bool().unwrap_or(false),
        mixer: TokenMixerConfig {
            has_qk_norm: false,
            ..Default::default()
        },
        moe: MoeConfig {
            num_experts: json_u32(moe, "num_experts")?,
            num_experts_per_tok: json_u32(moe, "num_experts_per_tok")?,
            moe_intermediate_size: expert_inter,
            norm_topk_prob: true,
            decoder_sparse_step: 1,
            num_shared_experts: n_shared,
            shared_inter: expert_inter.saturating_mul(n_shared.max(1)),
            route_scale: json_f32(moe, "routed_scale", 1.0),
            router_use_sigmoid: true,
            ..Default::default()
        },
        mtp: MtpConfig {
            depth: params["mtp"]["depth"].as_u64().unwrap_or(0) as u32,
            ..Default::default()
        },
        nemochonk: nc,
        ..ModelConfig::default()
    };
    cfg.validate()?;

    let mut out = ParsedFamily::basic(&cfg, "layers.".to_owned(), TensorDType::Q8_0);
    (out.gu_dtype, out.dn_dtype) = (TensorDType::Mxfp4G32, TensorDType::Mxfp4G32);
    let _ = loader;
    Ok(out)
}

fn parse_nemotron_h_layer_kinds(
    tcfg: &RawHfConfig,
    num_layers: u32,
) -> Result<[NemotronHLayerKind; NEMOTRON_H_MAX_LAYERS], HfError> {
    let parsed: Vec<NemotronHLayerKind> = if let Some(arr) = tcfg.layers_block_type.as_deref() {
        arr.iter()
            .enumerate()
            .map(|(i, s)| {
                NemotronHLayerKind::from_block_type(s).ok_or_else(|| {
                    HfError::InvalidInput(format!(
                        "unsupported nemotron_h layers_block_type[{i}] = {s:?}"
                    ))
                })
            })
            .collect::<Result<Vec<_>, _>>()?
    } else if let Some(pat) = tcfg.hybrid_override_pattern.as_deref() {
        pat.chars()
            .enumerate()
            .map(|(i, ch)| {
                NemotronHLayerKind::from_pattern_char(ch).ok_or_else(|| {
                    HfError::InvalidInput(format!(
                        "unsupported nemotron_h hybrid_override_pattern[{i}] = {ch:?}"
                    ))
                })
            })
            .collect::<Result<Vec<_>, _>>()?
    } else {
        return Err(HfError::InvalidInput(
            "nemotron_h config.json missing `layers_block_type` and `hybrid_override_pattern`"
                .into(),
        ));
    };
    if parsed.len() != num_layers as usize || parsed.len() > NEMOTRON_H_MAX_LAYERS {
        return Err(HfError::InvalidInput(format!(
            "nemotron_h layer pattern len {} != num_hidden_layers {num_layers} (max {NEMOTRON_H_MAX_LAYERS})",
            parsed.len()
        )));
    }
    let mut kinds = [NemotronHLayerKind::Mamba; NEMOTRON_H_MAX_LAYERS];
    kinds[..parsed.len()].copy_from_slice(&parsed);
    Ok(kinds)
}

fn populate_nemotron_h_moe_cfg(tcfg: &RawHfConfig, cfg: &mut ModelConfig) -> Result<(), HfError> {
    let moe_inter = req_u32(
        tcfg.moe_intermediate_size.or(tcfg.intermediate_size),
        "moe_intermediate_size",
    )?;
    cfg.intermediate_size = tcfg.intermediate_size.unwrap_or(moe_inter);
    let moe = &mut cfg.moe;
    moe.moe_intermediate_size = moe_inter;
    moe.num_experts = tcfg
        .n_routed_experts
        .or(tcfg.num_experts)
        .or(tcfg.num_local_experts)
        .ok_or_else(|| {
            HfError::InvalidInput(
                "nemotron_h config.json missing `n_routed_experts`/`num_experts`".into(),
            )
        })?;
    moe.num_experts_per_tok = req_u32(raw_top_k(tcfg), "num_experts_per_tok")?;
    moe.norm_topk_prob = tcfg.norm_topk_prob.unwrap_or(true);
    moe.decoder_sparse_step = 1;
    moe.router_use_sigmoid = true;
    moe.n_group = tcfg.n_group.unwrap_or(1).max(1);
    moe.topk_group = tcfg.topk_group.unwrap_or(1).max(1);
    moe.routed_scaling_factor = tcfg.routed_scaling_factor.unwrap_or(1.0);
    let sh_inter = tcfg
        .moe_shared_expert_intermediate_size
        .or(tcfg.shared_expert_intermediate_size)
        .unwrap_or(0);
    let n_shared = tcfg.n_shared_experts.unwrap_or(u32::from(sh_inter > 0));
    moe.num_shared_experts = n_shared;
    moe.shared_inter = if n_shared > 0 {
        if sh_inter > 0 {
            sh_inter
        } else {
            moe_inter.saturating_mul(n_shared)
        }
    } else {
        0
    };
    Ok(())
}

fn parse_nemotron_h_manifest(
    raw: &RawHfConfig,
    loader: &SafetensorsLoader,
) -> Result<ParsedFamily, HfError> {
    let tcfg = raw_text(raw);
    if let Some(act) = tcfg.mlp_hidden_act.as_deref() {
        if !act.eq_ignore_ascii_case("relu2") {
            return Err(HfError::InvalidInput(format!(
                "nemotron_h requires mlp_hidden_act=\"relu2\", got {act:?}"
            )));
        }
    }
    let mut cfg = parse_core_config(tcfg, ModelFamily::NemotronH)?;
    // Nemotron-H attention layers are strictly NoPE (no rotary position embedding).
    cfg.rope_theta = 0.0;
    let layer_kinds = parse_nemotron_h_layer_kinds(tcfg, cfg.num_hidden_layers)?;
    let active_kinds = &layer_kinds[..cfg.num_hidden_layers as usize];
    let has_moe = active_kinds.contains(&NemotronHLayerKind::Moe);
    let has_mlp = active_kinds.contains(&NemotronHLayerKind::Mlp);

    let (dt_min, dt_max) = tcfg.time_step_limit.map_or((0.0, 0.0), |[lo, hi]| {
        (lo, if hi.is_finite() && hi > 0.0 { hi } else { 0.0 })
    });
    cfg.mixer.has_qk_norm = false;
    cfg.mixer.mamba2 = Mamba2Config {
        num_heads: req_u32(tcfg.mamba_num_heads, "mamba_num_heads")?,
        head_dim: req_u32(tcfg.mamba_head_dim, "mamba_head_dim")?,
        ssm_state_size: tcfg.ssm_state_size.unwrap_or(128),
        n_groups: tcfg.n_groups.unwrap_or(8),
        conv_k: tcfg.conv_kernel.unwrap_or(4),
        use_conv_bias: tcfg.use_conv_bias.unwrap_or(true),
        dt_min,
        dt_max,
        num_pattern_layers: cfg.num_hidden_layers,
        pattern: layer_kinds,
    };

    cfg.moe.mlp_use_relu2 = true;
    if has_moe {
        populate_nemotron_h_moe_cfg(tcfg, &mut cfg)?;
    } else if has_mlp {
        cfg.intermediate_size = req_u32(tcfg.intermediate_size, "intermediate_size")?;
    } else {
        cfg.intermediate_size = tcfg.intermediate_size.unwrap_or(cfg.hidden_size);
    }

    let layer_prefix = if loader.has("backbone.layers.0.norm.weight")
        || loader.has("backbone.embeddings.weight")
    {
        "backbone.layers.".to_owned()
    } else {
        "model.layers.".to_owned()
    };
    cfg.validate()?;

    let q8_k_align = TensorDType::Q8_0.quant_spec().map_or(128, |s| s.k_align) as u32;
    let lm_fb = if cfg.hidden_size.is_multiple_of(q8_k_align) {
        TensorDType::Q8_0
    } else {
        TensorDType::F16
    };
    let mut out = ParsedFamily::basic(
        &cfg,
        layer_prefix.clone(),
        probe_lm_head_dtype(loader, true, true, lm_fb),
    );
    if let Some(first_moe) = active_kinds
        .iter()
        .position(|&k| k == NemotronHLayerKind::Moe)
    {
        (out.gu_dtype, out.dn_dtype) = crate::load::probe_relu2_expert_dtypes(
            loader,
            &layer_prefix,
            first_moe,
            MoeQuantMode::W4a16G128,
        );
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detect_draft_family_recognizes_nemochonk_mtp_before_qwen4_mtp() {
        let dir = tempfile::tempdir().expect("tempdir");
        let params = serde_json::json!({
            "dim": 256,
            "hidden_dim": 512,
            "n_heads": 4,
            "n_kv_heads": 1,
            "head_dim": 256,
            "vocab_size": 1024,
            "hybrid_layer_pattern": "ME",
            "gdp": {
                "n_qk_heads": 4,
                "qk_head_dim": 128,
                "v_head_dim": 64,
                "num_householder": 3,
                "conv_kernel_size": 4
            },
            "dsa": {
                "topk": 64,
                "n_heads": 2,
                "head_dim": 128,
                "norm_eps": 1e-6
            },
            "residual": {
                "wide_residual": {
                    "num_residuals": 3
                }
            },
            "moe": {
                "num_experts": 4,
                "num_experts_per_tok": 2,
                "expert_hidden_dim": 128,
                "expert_latent_dim": 64
            },
            "mtp": { "depth": 3 }
        });
        std::fs::write(
            dir.path().join("params.json"),
            serde_json::to_vec(&params).expect("serialize params"),
        )
        .expect("write params.json");

        let hdr = br#"{"mtp_layers.0.gate.weight":{"dtype":"F16","shape":[4,256],"data_offsets":[0,2048]}}"#;
        let mut st = Vec::with_capacity(8 + hdr.len() + 2048);
        st.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
        st.extend_from_slice(hdr);
        st.resize(8 + hdr.len() + 2048, 0);
        std::fs::write(dir.path().join("model.safetensors"), st).expect("write safetensors");

        assert_eq!(
            detect_draft_family(dir.path()).expect("detect_draft_family"),
            HfDraftFamily::NemoChonkMtp
        );
        let draft = inspect_hf_draft_dir(dir.path()).expect("inspect_hf_draft_dir");
        assert_eq!(draft.draft_family, Some(HfDraftFamily::NemoChonkMtp));
        assert_eq!(
            estimate_draft_vram_reserve_bytes(dir.path(), None),
            128 * 1024 * 1024
        );
    }

    #[test]
    fn resolve_gdn_gate_type_agrees_on_qwen35_moe_and_qwen4() {
        let q35_moe = RawHfConfig {
            model_type: Some("qwen3_5_moe".into()),
            num_experts: Some(256),
            ..RawHfConfig::default()
        };
        assert_eq!(
            resolve_gdn_gate_type(Some("qwen3_5_moe"), &q35_moe),
            AttnGateType::Swish
        );

        let qwen4 = RawHfConfig {
            model_type: Some("qwen4".into()),
            hc_count: Some(4),
            num_experts: Some(256),
            ..RawHfConfig::default()
        };
        assert_eq!(
            resolve_gdn_gate_type(Some("qwen4"), &qwen4),
            AttnGateType::Sigmoid
        );
    }
}
