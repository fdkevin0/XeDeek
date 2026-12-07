//! Single-source-of-truth HuggingFace `config.json` + Safetensors header metadata inspector.
//!
//! Performs **Pass 1** inspection in `< 5 ms` without reading weight payload bytes:
//! - Detects [`ModelFamily`] and [`HfDraftFamily`] from `config.json` + safetensors header shapes.
//! - Parses [`ModelConfig`] and optional [`DFlash2Config`] cleanly for every supported architecture.
//! - Extracts exact zero-copy PLE shard byte spans ([`HfPleMeta`]), Dynamic HC dimensions,
//!   vision weight presence, embedded MTP (`model_extra_tensors.safetensors` / `mtp.safetensors`)
//!   presence, VRAM reserve estimates, and deterministic directory fingerprints.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

use serde_json::Value;
use sha2::{Digest, Sha256};
use xedeek_core::quant::w3a16::W3A16G64Spec;
use xedeek_core::quant::w4a16::W4A16G128Spec;
use xedeek_core::{
    AttnGateType, DFlash2Config, ModelConfig, ModelFamily, TensorDType, EAGLE3_MAX_AUX_LAYERS,
};

use crate::prequant::{
    detect_prequant_format, infer_prequant_moe_mode, loader_has_nvfp4, loader_has_prequant,
    MoeQuantMode, PreQuantFormat,
};
use crate::quant_ext::align_up_u64;
use crate::safetensors::{SafetensorsLoader, MTP_TENSORS_FILENAME};
use crate::HfError;

/// Prefix identifying Qwen3-VL / Qwen4 Vision Transformer weights inside HF safetensors.
pub const VISUAL_PREFIX: &str = "model.visual.";

/// Canonical 31 `mtp.*` source tensor names required for Qwen4 Native MTP speculative decoding.
pub const EXPECTED_MTP_TENSORS: [&str; 31] = [
    "mtp.pre_fc_norm_embedding.weight",
    "mtp.pre_fc_norm_hidden.weight",
    "mtp.fc_embedding.weight",
    "mtp.fc_hidden.weight",
    "mtp.hyper_connection_mixer.hc_norm.weight",
    "mtp.hyper_connection_mixer.input_mix_weight_down.weight",
    "mtp.hyper_connection_mixer.input_mix_weight_up.weight",
    "mtp.layers.0.attn_hyper_connection.hc_norm.weight",
    "mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight",
    "mtp.layers.0.attn_hyper_connection.input_mix_weight_up.weight",
    "mtp.layers.0.attn_hyper_connection.block_inject_weight.weight",
    "mtp.layers.0.self_attn.q_proj.weight",
    "mtp.layers.0.self_attn.k_proj.weight",
    "mtp.layers.0.self_attn.v_proj.weight",
    "mtp.layers.0.self_attn.o_proj.weight",
    "mtp.layers.0.self_attn.q_norm.weight",
    "mtp.layers.0.self_attn.k_norm.weight",
    "mtp.layers.0.self_attn.indexer.index_qk_proj.weight",
    "mtp.layers.0.self_attn.indexer.q_layernorm.weight",
    "mtp.layers.0.self_attn.indexer.k_layernorm.weight",
    "mtp.layers.0.mlp_hyper_connection.hc_norm.weight",
    "mtp.layers.0.mlp_hyper_connection.input_mix_weight_down.weight",
    "mtp.layers.0.mlp_hyper_connection.input_mix_weight_up.weight",
    "mtp.layers.0.mlp_hyper_connection.block_inject_weight.weight",
    "mtp.layers.0.mlp.gate.weight",
    "mtp.layers.0.mlp.experts.gate_up_proj",
    "mtp.layers.0.mlp.experts.down_proj",
    "mtp.layers.0.mlp.shared_expert.gate_proj.weight",
    "mtp.layers.0.mlp.shared_expert.up_proj.weight",
    "mtp.layers.0.mlp.shared_expert.down_proj.weight",
    "mtp.layers.0.mlp.shared_expert_gate.weight",
];

/// Supported speculative drafter architecture families.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HfDraftFamily {
    /// Block-diffusion DFlash1 / DFlash2 standalone HF drafter.
    DFlash2,
    /// Single-layer feature-fusion EAGLE-3 standalone HF drafter.
    Eagle3,
    /// Qwen4 Native MTP (`mtp.*` inside target dir / `model_extra_tensors.safetensors` or standalone dir).
    Qwen4Mtp,
    /// Inkling-2-Mini 3-layer DSpark MTP (`mtp.safetensors`).
    DsparkMtp,
}

/// Raw storage dtype of HuggingFace PLE N-gram table shard tensors.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum HfPleDtype {
    /// IEEE bfloat16 (`2 * ple_dim` bytes/row).
    Bf16,
    /// IEEE binary16 (`2 * ple_dim` bytes/row).
    F16,
    /// OCP FP8 E4M3FN (`ple_dim` bytes/row, scaled by scalar `weight_scale`).
    Fp8E4M3,
}

impl HfPleDtype {
    /// Byte length of one raw row for `ple_dim`.
    #[must_use]
    pub const fn row_bytes(self, ple_dim: usize) -> usize {
        match self {
            Self::Bf16 | Self::F16 => ple_dim * 2,
            Self::Fp8E4M3 => ple_dim,
        }
    }
}

/// Optional PLE N-gram table backing mode (`bf16` default zero-copy mmap vs in-RAM `q8`/`w4`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PleRamQuant {
    /// Direct zero-copy mmap over HF `.safetensors` PLE shards (BF16/F16/FP8, 0 B extra disk, 0% extra loss).
    #[default]
    Bf16Direct,
    /// Pack HF PLE shards into an in-RAM per-row symmetric `Q8_0` buffer (`ple_dim + 2` B/row, 0 B disk).
    Q8_0,
    /// Pack HF PLE shards into an in-RAM per-row symmetric `W4A16` buffer (`ple_dim / 2 + 2` B/row, 0 B disk).
    W4a16,
}

impl PleRamQuant {
    /// Parses a configuration string (`"bf16"`, `"q8"`, `"w4"`).
    ///
    /// # Errors
    ///
    /// Returns [`HfError::InvalidInput`] on unknown modes.
    pub fn parse(s: &str) -> Result<Self, HfError> {
        match s {
            "bf16" => Ok(Self::Bf16Direct),
            "q8" => Ok(Self::Q8_0),
            "w4" => Ok(Self::W4a16),
            other => Err(HfError::InvalidInput(format!(
                "unknown ple_quant mode '{other}' (expected bf16, q8, or w4)"
            ))),
        }
    }
}

/// Exact file byte span for one HuggingFace PLE N-gram shard (`ngram_embedding.shard_<i>.weight`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct HfPleShardSpan {
    /// Shard ordinal `i` from `ngram_embedding.shard_<i>.weight`.
    pub shard_index: usize,
    /// Local `.safetensors` file path containing this shard.
    pub path: PathBuf,
    /// Absolute byte offset where row 0 of this shard begins inside `path`.
    pub byte_offset: u64,
    /// Exact payload byte length of this shard.
    pub byte_len: u64,
    /// Starting global row index covered by this shard.
    pub row_start: u64,
    /// Number of rows stored in this shard.
    pub row_count: u64,
    /// Raw safetensors element dtype.
    pub dtype: HfPleDtype,
}

/// Metadata for real Layer-1 PLE weights and zero-copy N-gram shards discovered in an HF directory.
#[derive(Debug, Clone, PartialEq)]
pub struct HfPleMeta {
    /// Packed projection dtype (`W4A16G128` or `Q8_0`) for `key_proj` / `val_proj`.
    pub proj_dtype: TensorDType,
    /// Causal dilated conv1d kernel tap count (`conv_k`, e.g. `4`).
    pub conv_k: usize,
    /// Embedding dimension per N-gram row (`ple_dim`).
    pub ple_dim: usize,
    /// Total rows across all discovered N-gram shards.
    pub total_rows: u64,
    /// Ordered shard byte spans covering `0..total_rows`.
    pub shards: Vec<HfPleShardSpan>,
    /// Optional scalar FP8 dequantization scale (`ngram_embedding.weight_scale`).
    pub weight_scale: Option<f32>,
    /// EOS / padding token ID from `config.json` (defaults to `248_044` for Qwen4).
    pub eos_token_id: i64,
}

/// Metadata for one Dynamic Hyper-Connections (`hc = 4`) block discovered from safetensors headers.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HfDynamicHcMeta {
    /// Target quantized dtype (`W4A16G128` or `Q8_0`).
    pub dtype: TensorDType,
    /// Low-rank projection width (`lowrank`).
    pub lowrank: usize,
    /// Padded up-projection input width (`>= lowrank`, multiple of `128`).
    pub up_k_pad: usize,
    /// Whether `block_inject_weight` is present.
    pub has_inject: bool,
}

/// Complete Pass-1 metadata manifest for a local HuggingFace Safetensors directory.
#[derive(Debug, Clone, PartialEq)]
pub struct HfDirManifest {
    /// Canonical or supplied HuggingFace checkpoint directory path.
    pub model_dir: PathBuf,
    /// Validated runtime model configuration.
    pub config: ModelConfig,
    /// Detected target architecture family.
    pub family: ModelFamily,
    /// Detected standalone/embedded drafter family, if applicable.
    pub draft_family: Option<HfDraftFamily>,
    /// Parsed DFlash1/2 drafter config when `draft_family == Some(HfDraftFamily::DFlash2)`.
    pub dflash2: Option<DFlash2Config>,
    /// Detected pre-quantization checkpoint format (`AutoRound`, `GptqSym`, `CompressedTensorsW4`, `None`).
    pub prequant: PreQuantFormat,
    /// Effective routed MoE expert quantization mode.
    pub moe_quant: MoeQuantMode,
    /// Effective `lm_head` packed dtype.
    pub lm_head_dtype: TensorDType,
    /// Effective routed MoE gate/up packed dtype (or `W4A16G128` for dense models).
    pub gu_dtype: TensorDType,
    /// Effective routed MoE down packed dtype (or `W4A16G128` for dense models).
    pub dn_dtype: TensorDType,
    /// Blockwise FP8 scale granularity (`(block_rows, block_cols)`), defaulting to `(128, 128)`.
    pub fp8_block_size: (usize, usize),
    /// Layer tensor prefix (`"model.language_model.layers."`, `"model.layers."`, or `"model.llm.layers."`).
    pub layer_prefix: String,
    /// `true` if `model.visual.*` weights are present in this HF directory.
    pub has_vision: bool,
    /// `true` if all 31 Qwen4 Native `mtp.*` tensors are present in this HF directory.
    pub has_embedded_mtp: bool,
    /// `true` if Inkling-2-Mini `mtp.safetensors` DSpark weights are present in this HF directory.
    pub has_dspark_mtp: bool,
    /// `true` if Layer-1 real PLE weights (`ple.key_proj` + `ngram_embedding.shard_*`) are present.
    pub has_real_ple: bool,
    /// Parsed Layer-1 PLE metadata and zero-copy shard spans when `has_real_ple == true`.
    pub ple_meta: Option<HfPleMeta>,
    /// Optional per-layer Dynamic HC metadata (`len == num_hidden_layers` for Flash-Next).
    pub layer_dhc: Vec<Option<HfDynamicHcMeta>>,
    /// Optional final Dynamic HC mixer metadata (`hyper_connection_mixer`).
    pub final_dhc: Option<HfDynamicHcMeta>,
    /// Total size in bytes of all `.safetensors` files in `model_dir`.
    pub total_safetensors_bytes: u64,
    /// Conservative VRAM reserve estimate (bytes) if this directory is loaded as a speculative drafter.
    pub draft_reserve_bytes: u64,
    /// Deterministic 64-hex-char directory fingerprint invalidating L3 prefix cache & hot-order caches on edit.
    pub fingerprint: String,
}

/// Auto-detects the XeDeek [`ModelFamily`] from a HuggingFace `config.json` value.
///
/// # Errors
///
/// Returns [`HfError::InvalidInput`] if `config.json` does not match a supported architecture.
pub fn detect_model_family(hf_cfg: &Value) -> Result<ModelFamily, HfError> {
    let tcfg = hf_cfg.get("text_config").unwrap_or(hf_cfg);

    if let Some(mtype) = tcfg
        .get("model_type")
        .or_else(|| hf_cfg.get("model_type"))
        .and_then(Value::as_str)
    {
        let lower = mtype.to_ascii_lowercase();
        if lower.starts_with("inkling") {
            return Ok(ModelFamily::InklingLoopedMoe);
        }
        if !lower.starts_with("qwen") && !lower.contains("eagle") && !lower.contains("dflash") {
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

    if has_gdn && (has_experts || has_flash_markers) {
        return Ok(ModelFamily::FlashNextMoe);
    }
    if has_gdn {
        return Ok(ModelFamily::Qwen38Dense);
    }
    if has_experts {
        return Ok(ModelFamily::HybridMoe);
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

/// Computes a deterministic 64-character lowercase hex SHA-256 fingerprint for a local HuggingFace
/// checkpoint directory (canonical path + `config.json` bytes + `model.safetensors.index.json` +
/// sorted `(rel_name, byte_size, mtime_ns)` of every `*.safetensors` shard).
///
/// # Errors
///
/// Returns [`HfError::MissingAsset`] or [`HfError::Io`] if `config.json` or `.safetensors` shards
/// are missing or unreadable.
pub fn compute_hf_dir_fingerprint(hf_dir: &Path) -> Result<String, HfError> {
    let cfg_path = hf_dir.join("config.json");
    if !cfg_path.is_file() {
        return Err(HfError::MissingAsset(format!(
            "missing config.json in {}",
            hf_dir.display()
        )));
    }
    let mut hasher = Sha256::new();
    hasher.update(b"xedeek-hf-dir-v1\0");

    let norm = fs::canonicalize(hf_dir).unwrap_or_else(|_| hf_dir.to_path_buf());
    hasher.update(norm.to_string_lossy().as_bytes());
    hasher.update([0u8]);

    let cfg_bytes = fs::read(&cfg_path)?;
    hasher.update((cfg_bytes.len() as u64).to_le_bytes());
    hasher.update(&cfg_bytes);

    let idx_path = hf_dir.join("model.safetensors.index.json");
    if idx_path.is_file() {
        let idx_bytes = fs::read(&idx_path)?;
        hasher.update([1u8]);
        hasher.update((idx_bytes.len() as u64).to_le_bytes());
        hasher.update(&idx_bytes);
    } else {
        hasher.update([0u8]);
    }

    let mut shards: Vec<(String, u64, u128)> = Vec::new();
    for entry in fs::read_dir(hf_dir)? {
        let entry = entry?;
        let path = entry.path();
        if path.extension().and_then(|s| s.to_str()) == Some("safetensors") && path.is_file() {
            let name = entry.file_name().to_string_lossy().into_owned();
            let meta = entry.metadata()?;
            let mtime_ns = meta
                .modified()
                .ok()
                .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                .map_or(0u128, |d| d.as_nanos());
            shards.push((name, meta.len(), mtime_ns));
        }
    }
    shards.sort_unstable_by(|a, b| a.0.cmp(&b.0));
    if shards.is_empty() {
        return Err(HfError::MissingAsset(format!(
            "no .safetensors shards found in {}",
            hf_dir.display()
        )));
    }
    hasher.update((shards.len() as u64).to_le_bytes());
    for (name, len, mtime) in &shards {
        hasher.update((name.len() as u64).to_le_bytes());
        hasher.update(name.as_bytes());
        hasher.update(len.to_le_bytes());
        hasher.update(mtime.to_le_bytes());
    }
    Ok(hex::encode(hasher.finalize()))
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

/// Parses and validates a 1-layer Qwen4 Native MTP [`ModelConfig`] from `config.json`.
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
    let gdn_conv_k = opt_u32(tcfg, "linear_conv_kernel_dim").unwrap_or(4);
    let rope_theta = rope_p
        .and_then(|r| opt_f64(r, "rope_theta"))
        .or_else(|| opt_f64(tcfg, "rope_theta"))
        .unwrap_or(10_000_000.0) as f32;

    let cfg = ModelConfig {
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
        full_attn_stride: opt_u32(tcfg, "full_attention_interval").unwrap_or(4),
        gdn_num_k_heads: req_u32(tcfg, "linear_num_key_heads")?,
        gdn_num_v_heads: req_u32(tcfg, "linear_num_value_heads")?,
        gdn_head_dim: req_u32(tcfg, "linear_value_head_dim")?,
        gdn_conv_k,
        partial_rotary_dim,
        attn_gate_type: AttnGateType::Sigmoid,
        qsa_indexer_heads: opt_u32(tcfg, "indexer_n_heads").unwrap_or(4),
        qsa_indexer_head_dim: opt_u32(tcfg, "indexer_head_dim").unwrap_or(128),
        qsa_compress: opt_u32(tcfg, "indexer_compress_ratio").unwrap_or(4),
        qsa_budget: opt_u32(tcfg, "indexer_budget").unwrap_or(2048),
        hc_count: opt_u32(tcfg, "hc_count").unwrap_or(4),
        hc_lowrank: opt_u32(tcfg, "hc_lowrank").unwrap_or(320),
        shared_inter: opt_u32(tcfg, "shared_expert_intermediate_size").unwrap_or(640),
        ple_layer,
        ple_ngram: ngram_size,
        ple_heads,
        ple_dim,
        ..ModelConfig::default()
    };
    cfg.validate()?;

    let layer_prefix = if loader.has("model.language_model.layers.0.input_layernorm.weight")
        || loader.has("model.language_model.layers.0.attn_hyper_connection.hc_norm.weight")
        || loader.has("model.language_model.embed_tokens.weight")
    {
        "model.language_model.layers.".to_owned()
    } else {
        "model.layers.".to_owned()
    };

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
    let num_layers = req_u32(hf_cfg, "num_hidden_layers")?;
    let hidden = req_u32(hf_cfg, "hidden_size")?;
    let inter = req_u32(hf_cfg, "intermediate_size")?;
    let n_heads = req_u32(hf_cfg, "num_attention_heads")?;
    let n_kv = req_u32(hf_cfg, "num_key_value_heads")?;
    let head_dim = opt_u32(hf_cfg, "head_dim").unwrap_or(hidden / n_heads.max(1));
    let vocab_size = req_u32(hf_cfg, "vocab_size")?;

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
        max_position_embeddings: opt_u32(hf_cfg, "max_position_embeddings").unwrap_or(40_960),
        rms_norm_eps: opt_f32(hf_cfg, "rms_norm_eps").unwrap_or(1e-6),
        rope_theta: opt_f32(hf_cfg, "rope_theta").unwrap_or(1_000_000.0),
        tie_word_embeddings: opt_bool(hf_cfg, "tie_word_embeddings").unwrap_or(false),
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
        "model.layers.".to_owned(),
        MoeQuantMode::W4a16G128,
        lm_head_dtype,
        TensorDType::W4A16G128,
        TensorDType::W4A16G128,
        None,
        Vec::new(),
        None,
    ))
}

fn inspect_dflash2_dir(hf_dir: &Path) -> Result<HfDirManifest, HfError> {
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

fn inspect_eagle3_dir(hf_dir: &Path) -> Result<HfDirManifest, HfError> {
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

fn estimate_qwen4_mtp_vram(cfg: &ModelConfig) -> u64 {
    let e = cfg.num_experts as usize;
    let h = cfg.hidden_size as usize;
    let inter = cfg.moe_intermediate_size as usize;
    // `mtp_loader.rs` always prunes the MTP draft LM head to `DEFAULT_QWEN4_MTP_PRUNED_VOCAB`
    // (`32768`, aligned down to a multiple of 64) when the target vocabulary is larger.
    let v = (cfg.vocab_size.max(cfg.active_lm_head_vocab) as usize)
        .min(DEFAULT_QWEN4_MTP_PRUNED_VOCAB as usize)
        .max(64);
    let gu =
        e * (W3A16G64Spec::qweights_bytes(2 * inter, h) + W3A16G64Spec::scales_bytes(2 * inter, h));
    let dn = e * W4A16G128Spec::total_weight_bytes(h, inter);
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

fn sum_safetensors_bytes(hf_dir: &Path) -> u64 {
    let Ok(rd) = fs::read_dir(hf_dir) else {
        return 0;
    };
    let mut total = 0u64;
    for entry in rd.flatten() {
        let p = entry.path();
        if p.extension().and_then(|s| s.to_str()) == Some("safetensors") && p.is_file() {
            if let Ok(m) = entry.metadata() {
                total = total.saturating_add(m.len());
            }
        }
    }
    total
}

fn has_dflash2_config_markers(cfg: &Value) -> bool {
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

fn has_eagle3_config_markers(cfg: &Value) -> bool {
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

/// Parses blockwise FP8 scale block shape `(block_rows, block_cols)` from `config.json`.
#[must_use]
pub fn parse_fp8_block_size(cfg_raw: &Value) -> (usize, usize) {
    let qcfg = cfg_raw.get("quantization_config").or_else(|| {
        cfg_raw
            .get("text_config")
            .and_then(|t| t.get("quantization_config"))
    });
    if let Some(arr) = qcfg
        .and_then(|q| q.get("weight_block_size"))
        .and_then(Value::as_array)
    {
        if arr.len() == 2 {
            if let (Some(r), Some(c)) = (arr[0].as_u64(), arr[1].as_u64()) {
                return (r as usize, c as usize);
            }
        }
    }
    (128, 128)
}

pub(crate) fn req_u32(val: &Value, key: &str) -> Result<u32, HfError> {
    opt_u32(val, key)
        .ok_or_else(|| HfError::InvalidInput(format!("config.json missing integer key `{key}`")))
}

pub(crate) fn opt_u32(val: &Value, key: &str) -> Option<u32> {
    val.get(key)
        .and_then(Value::as_u64)
        .and_then(|v| u32::try_from(v).ok())
}

pub(crate) fn opt_f32(val: &Value, key: &str) -> Option<f32> {
    opt_f64(val, key).map(|v| v as f32)
}

pub(crate) fn opt_f64(val: &Value, key: &str) -> Option<f64> {
    val.get(key).and_then(Value::as_f64)
}

pub(crate) fn opt_bool(val: &Value, key: &str) -> Option<bool> {
    val.get(key).and_then(Value::as_bool)
}

#[cfg(test)]
mod tests {
    use super::estimate_qwen4_mtp_vram;
    use xedeek_core::ModelConfig;

    #[test]
    fn estimate_qwen4_mtp_vram_uses_pruned_vocab_and_exact_quant_specs() {
        const MIB: u64 = 1024 * 1024;
        let mut cfg = ModelConfig::qwen4_35b_a3b();
        cfg.normalize_active_vocab();
        assert_eq!(cfg.active_lm_head_vocab, 248_320);

        let reserve = estimate_qwen4_mtp_vram(&cfg);
        // Actual Qwen4-35B-A3B MTP footprint is ~410 MiB (8K KV) to ~419 MiB (16K KV).
        assert!(
            (415 * MIB..=440 * MIB).contains(&reserve),
            "expected tight MTP reserve in 415..=440 MiB, got {} MiB",
            reserve / MIB
        );
    }
}
