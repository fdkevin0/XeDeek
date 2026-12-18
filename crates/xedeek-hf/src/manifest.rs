//! Core HuggingFace directory manifest types, fingerprinting, and JSON field accessors.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

use serde_json::Value;
use sha2::{Digest, Sha256};
use xedeek_core::{DFlash2Config, ModelConfig, ModelFamily, TensorDType};

use crate::prequant::{MoeQuantMode, PreQuantFormat};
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
    /// Direct zero-copy mmap over HF `.safetensors` PLE shards (BF16/F16/FP8, 0 B extra disk).
    #[default]
    Bf16Direct,
    /// Pack HF PLE shards into an in-RAM per-row symmetric `Q8_0` buffer (`ple_dim + 2` B/row).
    Q8_0,
    /// Pack HF PLE shards into an in-RAM per-row symmetric `W4A16` buffer (`ple_dim / 2 + 2` B/row).
    W4a16,
}

impl PleRamQuant {
    /// Parses a configuration string (`"bf16"`, `"q8"`, `"w4"`).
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
    /// Detected pre-quantization checkpoint format.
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
    /// Optional per-layer attention Dynamic HC metadata (`len == num_hidden_layers` for Flash-Next).
    pub layer_dhc: Vec<Option<HfDynamicHcMeta>>,
    /// Optional per-layer MLP Dynamic HC metadata (`len == num_hidden_layers` for Flash-Next).
    pub layer_mlp_dhc: Vec<Option<HfDynamicHcMeta>>,
    /// Optional final Dynamic HC mixer metadata (`hyper_connection_mixer`).
    pub final_dhc: Option<HfDynamicHcMeta>,
    /// Total size in bytes of all `.safetensors` files in `model_dir`.
    pub total_safetensors_bytes: u64,
    /// Conservative VRAM reserve estimate (bytes) if this directory is loaded as a speculative drafter.
    pub draft_reserve_bytes: u64,
    /// Deterministic 64-hex-char directory fingerprint invalidating L3 prefix & hot-order caches.
    pub fingerprint: String,
}

impl HfDirManifest {
    pub(crate) fn draft_base(
        hf_dir: &Path,
        config: &ModelConfig,
        family: ModelFamily,
        draft_family: HfDraftFamily,
        layer_prefix: String,
        draft_reserve_bytes: u64,
    ) -> Result<Self, HfError> {
        Ok(Self {
            model_dir: hf_dir.to_path_buf(),
            config: *config,
            family,
            draft_family: Some(draft_family),
            dflash2: None,
            prequant: PreQuantFormat::None,
            moe_quant: MoeQuantMode::W4a16G128,
            lm_head_dtype: TensorDType::W4A16G128,
            gu_dtype: TensorDType::W4A16G128,
            dn_dtype: TensorDType::W4A16G128,
            fp8_block_size: (128, 128),
            layer_prefix,
            has_vision: false,
            has_embedded_mtp: false,
            has_dspark_mtp: false,
            has_real_ple: false,
            ple_meta: None,
            layer_dhc: Vec::new(),
            layer_mlp_dhc: Vec::new(),
            final_dhc: None,
            total_safetensors_bytes: sum_safetensors_bytes(hf_dir),
            draft_reserve_bytes,
            fingerprint: compute_hf_dir_fingerprint(hf_dir)?,
        })
    }
}

/// Computes a deterministic 64-hex-char SHA-256 fingerprint for a local HuggingFace directory.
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
            let meta = entry.metadata()?;
            let mtime_ns = meta
                .modified()
                .ok()
                .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
                .map_or(0u128, |d| d.as_nanos());
            shards.push((
                entry.file_name().to_string_lossy().into_owned(),
                meta.len(),
                mtime_ns,
            ));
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

pub(crate) fn sum_safetensors_bytes(hf_dir: &Path) -> u64 {
    fs::read_dir(hf_dir).map_or(0, |rd| {
        rd.flatten()
            .filter(|e| {
                let p = e.path();
                p.extension().and_then(|s| s.to_str()) == Some("safetensors") && p.is_file()
            })
            .filter_map(|e| e.metadata().ok().map(|m| m.len()))
            .fold(0u64, u64::saturating_add)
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
        if let [r, c] = arr.as_slice() {
            if let (Some(r), Some(c)) = (r.as_u64(), c.as_u64()) {
                return (r as usize, c as usize);
            }
        }
    }
    (128, 128)
}

pub(crate) fn read_config_json(hf_dir: &Path) -> Result<Value, HfError> {
    let cfg_path = hf_dir.join("config.json");
    if !cfg_path.is_file() {
        return Err(HfError::MissingAsset(format!(
            "missing config.json in {}",
            hf_dir.display()
        )));
    }
    Ok(serde_json::from_str(&fs::read_to_string(&cfg_path)?)?)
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

pub(crate) fn opt_u32_any(vals: &[&Value], keys: &[&str]) -> Option<u32> {
    for &k in keys {
        for &v in vals {
            if let Some(n) = opt_u32(v, k) {
                return Some(n);
            }
        }
    }
    None
}

pub(crate) fn opt_f32(val: &Value, key: &str) -> Option<f32> {
    opt_f64(val, key).map(|v| v as f32)
}

pub(crate) fn opt_f32_any(vals: &[&Value], keys: &[&str]) -> Option<f32> {
    opt_f64_any(vals, keys).map(|v| v as f32)
}

pub(crate) fn opt_f64(val: &Value, key: &str) -> Option<f64> {
    val.get(key).and_then(Value::as_f64)
}

pub(crate) fn opt_f64_any(vals: &[&Value], keys: &[&str]) -> Option<f64> {
    for &k in keys {
        for &v in vals {
            if let Some(n) = opt_f64(v, k) {
                return Some(n);
            }
        }
    }
    None
}

pub(crate) fn opt_bool(val: &Value, key: &str) -> Option<bool> {
    val.get(key).and_then(Value::as_bool)
}

pub(crate) fn parse_partial_rotary_dim(tcfg: &Value, head_dim: u32) -> u32 {
    let factor = opt_f64(tcfg, "partial_rotary_factor")
        .or_else(|| {
            tcfg.get("rope_parameters")
                .and_then(|r| opt_f64(r, "partial_rotary_factor"))
        })
        .unwrap_or(0.25);
    (f64::from(head_dim) * factor).round_ties_even() as u32
}

pub(crate) fn parse_rope_theta(tcfg: &Value, extra_first: Option<&Value>, default: f32) -> f32 {
    extra_first
        .and_then(|v| opt_f64(v, "rope_theta"))
        .or_else(|| {
            tcfg.get("rope_parameters")
                .and_then(|r| opt_f64(r, "rope_theta"))
        })
        .or_else(|| opt_f64(tcfg, "rope_theta"))
        .map_or(default, |v| v as f32)
}
