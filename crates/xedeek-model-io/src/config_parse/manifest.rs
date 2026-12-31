//! Core HuggingFace directory manifest types, fingerprinting, and JSON field accessors.

use std::fs;
use std::path::{Path, PathBuf};
use std::time::UNIX_EPOCH;

use serde::Deserialize;
use serde_json::Value;
use sha2::{Digest, Sha256};
use xedeek_core::{DFlash2Config, ModelConfig, ModelFamily, RopeYarnParams, TensorDType};

use crate::mone::{MoneRetainedMap, MONE_RETAINED_EXPERTS_FILE};
use crate::prequant::{MoeQuantMode, PreQuantFormat};
pub use crate::quant_ext::{
    parse_fp8_block_size, HfPleDtype, HfPleMeta, HfPleScaleSpan, HfPleShardSpan, PleRamQuant,
};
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
    /// Mistral 5 (`NemoChonk`) embedded depth-3 MoE MTP (`mtp_layers.0.*`).
    NemoChonkMtp,
}

pub use crate::quant_ext::HfDynamicHcMeta;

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
    /// Optional per-layer routed MoE `(gate_up_dtype, down_dtype)` overrides for mixed-format
    /// GGUF RCO checkpoints (`empty` means uniform `(gu_dtype, dn_dtype)` across all layers).
    pub layer_moe_quants: Vec<(TensorDType, TensorDType)>,
    /// Blockwise FP8 scale granularity (`(block_rows, block_cols)`), defaulting to `(128, 128)`.
    pub fp8_block_size: (usize, usize),
    /// Layer tensor prefix (`"model.language_model.layers."`, `"model.layers."`, or `"model.llm.layers."`).
    pub layer_prefix: String,
    /// `true` if `model.visual.*` weights are present in this HF directory.
    pub has_vision: bool,
    /// `true` if all 31 Qwen4 Native `mtp.*` tensors are present in this HF directory.
    pub has_embedded_mtp: bool,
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
    /// Optional model-agnostic `MoNE` per-layer retained-expert mapping (`mone_retained_experts.json`).
    pub mone_retained: Option<MoneRetainedMap>,
    /// Total size in bytes of all `.safetensors` files in `model_dir`.
    pub total_safetensors_bytes: u64,
    /// Conservative VRAM reserve estimate (bytes) if this directory is loaded as a speculative drafter.
    pub draft_reserve_bytes: u64,
    /// Deterministic 64-hex-char directory fingerprint invalidating L3 prefix & hot-order caches.
    pub fingerprint: String,
}

impl HfDirManifest {
    /// Returns the effective `(gate_up_dtype, down_dtype)` for routed MoE `layer`.
    #[must_use]
    pub fn moe_layer_dtypes(&self, layer: usize) -> (TensorDType, TensorDType) {
        self.layer_moe_quants
            .get(layer)
            .copied()
            .unwrap_or((self.gu_dtype, self.dn_dtype))
    }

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
            layer_moe_quants: Vec::new(),
            fp8_block_size: (128, 128),
            layer_prefix,
            has_vision: false,
            has_embedded_mtp: false,
            has_real_ple: false,
            ple_meta: None,
            layer_dhc: Vec::new(),
            layer_mlp_dhc: Vec::new(),
            final_dhc: None,
            mone_retained: None,
            total_safetensors_bytes: sum_safetensors_bytes(hf_dir),
            draft_reserve_bytes,
            fingerprint: compute_hf_dir_fingerprint(hf_dir)?,
        })
    }
}

fn list_safetensors_shards(hf_dir: &Path) -> Result<Vec<(String, u64, u128)>, HfError> {
    let mut shards = Vec::new();
    for entry in fs::read_dir(hf_dir)? {
        let entry = entry?;
        let path = entry.path();
        if path.extension().and_then(|s| s.to_str()) == Some("safetensors") && path.is_file() {
            let meta = fs::metadata(&path)?;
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
    Ok(shards)
}

fn hash_len_bytes(hasher: &mut Sha256, bytes: &[u8]) {
    hasher.update((bytes.len() as u64).to_le_bytes());
    hasher.update(bytes);
}

fn find_config_path(hf_dir: &Path) -> Result<PathBuf, HfError> {
    [hf_dir.join("config.json"), hf_dir.join("params.json")]
        .into_iter()
        .find(|p| p.is_file())
        .ok_or_else(|| {
            HfError::MissingAsset(format!(
                "missing config.json or params.json in {}",
                hf_dir.display()
            ))
        })
}

/// Computes a deterministic 64-hex-char SHA-256 fingerprint for a local HuggingFace/Mistral
/// directory or single/split GGUF checkpoint.
pub fn compute_hf_dir_fingerprint(hf_dir: &Path) -> Result<String, HfError> {
    if crate::gguf::is_gguf_model_path(hf_dir) {
        let shards = crate::gguf::resolve_gguf_shards(hf_dir)?;
        return crate::gguf::compute_gguf_fingerprint(&shards);
    }
    let cfg_path = find_config_path(hf_dir)?;
    let mut hasher = Sha256::new();
    hasher.update(b"xedeek-hf-dir-v1\0");
    let norm = fs::canonicalize(hf_dir).unwrap_or_else(|_| hf_dir.to_path_buf());
    hasher.update(norm.to_string_lossy().as_bytes());
    hasher.update([0u8]);
    hash_len_bytes(&mut hasher, &fs::read(&cfg_path)?);

    let idx_path = [
        hf_dir.join("model.safetensors.index.json"),
        hf_dir.join("consolidated.safetensors.index.json"),
    ]
    .into_iter()
    .find(|p| p.is_file());
    if let Some(idx_path) = idx_path {
        hasher.update([1u8]);
        hash_len_bytes(&mut hasher, &fs::read(&idx_path)?);
    } else {
        hasher.update([0u8]);
    }
    let mone_path = hf_dir.join(MONE_RETAINED_EXPERTS_FILE);
    if mone_path.is_file() {
        hasher.update([1u8]);
        hash_len_bytes(&mut hasher, &fs::read(&mone_path)?);
    }

    let shards = list_safetensors_shards(hf_dir)?;
    if shards.is_empty() {
        return Err(HfError::MissingAsset(format!(
            "no .safetensors shards found in {}",
            hf_dir.display()
        )));
    }
    hasher.update((shards.len() as u64).to_le_bytes());
    for (name, len, mtime) in &shards {
        hash_len_bytes(&mut hasher, name.as_bytes());
        hasher.update(len.to_le_bytes());
        hasher.update(mtime.to_le_bytes());
    }
    Ok(xedeek_core::hex_encode(&hasher.finalize()))
}

pub(crate) fn sum_safetensors_bytes(hf_dir: &Path) -> u64 {
    list_safetensors_shards(hf_dir).map_or(0, |shards| {
        shards
            .into_iter()
            .fold(0u64, |acc, (_, len, _)| acc.saturating_add(len))
    })
}

pub(crate) fn read_config_json(hf_dir: &Path) -> Result<Value, HfError> {
    Ok(serde_json::from_str(&fs::read_to_string(
        find_config_path(hf_dir)?,
    )?)?)
}

#[derive(Debug, Clone, Deserialize)]
#[serde(untagged)]
pub(crate) enum EosTokenId {
    Single(i64),
    Many(Vec<i64>),
}

impl EosTokenId {
    pub(crate) fn first(&self) -> Option<i64> {
        match self {
            Self::Single(id) => Some(*id),
            Self::Many(ids) => ids.first().copied(),
        }
    }
}

#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(untagged)]
pub(crate) enum BoolOrU32 {
    Bool(bool),
    Int(u32),
}

impl BoolOrU32 {
    pub(crate) const fn as_bool(self) -> bool {
        match self {
            Self::Bool(b) => b,
            Self::Int(n) => n != 0,
        }
    }
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub(crate) struct RawQuantConfig {
    pub(crate) weight_block_size: Option<Vec<usize>>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub(crate) struct RawRopeConfig {
    #[serde(alias = "type")]
    pub(crate) rope_type: Option<String>,
    pub(crate) rope_theta: Option<f64>,
    pub(crate) partial_rotary_factor: Option<f64>,
    pub(crate) rope_interleave: Option<bool>,
    pub(crate) factor: Option<f32>,
    pub(crate) original_max_position_embeddings: Option<u32>,
    pub(crate) beta_fast: Option<f32>,
    pub(crate) beta_slow: Option<f32>,
    pub(crate) truncate: Option<bool>,
    pub(crate) mscale: Option<f32>,
    pub(crate) mscale_all_dim: Option<f32>,
    pub(crate) mrope_section: Option<[u32; 3]>,
    pub(crate) mrope_interleaved: Option<bool>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub(crate) struct RawLoopConfig {
    #[serde(alias = "core_start", alias = "start_layer")]
    pub(crate) loop_start_layer: Option<u32>,
    #[serde(alias = "core_end", alias = "end_layer")]
    pub(crate) loop_end_layer: Option<u32>,
    #[serde(alias = "loop_count", alias = "num_passes", alias = "num_loops")]
    pub(crate) loop_repeats: Option<u32>,
    #[serde(alias = "gate_rank")]
    pub(crate) controller_rank: Option<u32>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub(crate) struct RawMtpConfig {
    pub(crate) num_hidden_layers: Option<u32>,
    pub(crate) rope_theta: Option<f64>,
}

#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub(crate) struct RawEagleConfig {
    pub(crate) aux_hidden_state_layers: Option<Vec<u32>>,
    pub(crate) norm_before_residual: Option<bool>,
}

/// Typed HuggingFace `config.json` representation shared by target and draft parsers.
#[derive(Debug, Default, Deserialize)]
#[serde(default)]
pub(crate) struct RawHfConfig {
    pub(crate) text_config: Option<Box<RawHfConfig>>,
    pub(crate) quantization_config: Option<RawQuantConfig>,
    pub(crate) rope_parameters: Option<RawRopeConfig>,
    pub(crate) rope_scaling: Option<RawRopeConfig>,
    pub(crate) loop_config: Option<RawLoopConfig>,
    pub(crate) mtp: Option<RawMtpConfig>,
    pub(crate) dflash_config: Option<Box<RawHfConfig>>,
    pub(crate) draft_config: Option<Box<RawHfConfig>>,
    pub(crate) transformer_layer_config: Option<Box<RawHfConfig>>,
    pub(crate) eagle_config: Option<RawEagleConfig>,
    pub(crate) model_type: Option<String>,
    pub(crate) architectures: Option<Vec<String>>,
    pub(crate) eos_token_id: Option<EosTokenId>,
    #[serde(alias = "num_draft_layers")]
    pub(crate) num_hidden_layers: Option<u32>,
    pub(crate) mtp_num_hidden_layers: Option<u32>,
    pub(crate) hidden_size: Option<u32>,
    pub(crate) intermediate_size: Option<u32>,
    pub(crate) moe_intermediate_size: Option<u32>,
    pub(crate) num_attention_heads: Option<u32>,
    pub(crate) num_key_value_heads: Option<u32>,
    pub(crate) head_dim: Option<u32>,
    pub(crate) vocab_size: Option<u32>,
    pub(crate) unpadded_vocab_size: Option<u32>,
    pub(crate) draft_vocab_size: Option<u32>,
    pub(crate) max_position_embeddings: Option<u32>,
    pub(crate) model_max_length: Option<u32>,
    pub(crate) rms_norm_eps: Option<f64>,
    pub(crate) layer_norm_epsilon: Option<f64>,
    pub(crate) norm_eps: Option<f64>,
    pub(crate) rope_theta: Option<f64>,
    pub(crate) partial_rotary_factor: Option<f64>,
    pub(crate) rope_interleave: Option<bool>,
    pub(crate) tie_word_embeddings: Option<bool>,
    pub(crate) attention_bias: Option<bool>,
    pub(crate) use_gated_attention: Option<bool>,
    pub(crate) mlp_layer_types: Option<Vec<String>>,
    pub(crate) hybrid_override_pattern: Option<String>,
    pub(crate) layers_block_type: Option<Vec<String>>,
    pub(crate) mamba_num_heads: Option<u32>,
    pub(crate) mamba_head_dim: Option<u32>,
    pub(crate) ssm_state_size: Option<u32>,
    #[serde(alias = "mamba_n_groups")]
    pub(crate) n_groups: Option<u32>,
    pub(crate) conv_kernel: Option<u32>,
    pub(crate) use_conv_bias: Option<bool>,
    pub(crate) moe_shared_expert_intermediate_size: Option<u32>,
    pub(crate) mlp_hidden_act: Option<String>,
    pub(crate) time_step_limit: Option<[f32; 2]>,
    pub(crate) qkv_bias: Option<bool>,
    pub(crate) mlp_bias: Option<bool>,
    #[serde(alias = "sliding_window_size", alias = "local_window")]
    pub(crate) sliding_window: Option<u32>,
    pub(crate) use_sliding_window: Option<bool>,
    pub(crate) global_attn_stride: Option<u32>,
    pub(crate) linear_num_key_heads: Option<u32>,
    pub(crate) linear_num_value_heads: Option<u32>,
    pub(crate) linear_key_head_dim: Option<u32>,
    pub(crate) linear_value_head_dim: Option<u32>,
    pub(crate) linear_conv_kernel_dim: Option<u32>,
    pub(crate) full_attention_interval: Option<u32>,
    pub(crate) layer_types: Option<Vec<Value>>,
    pub(crate) hc_count: Option<u32>,
    pub(crate) hc_lowrank: Option<u32>,
    pub(crate) ple_layer_ids: Option<Vec<u32>>,
    pub(crate) ngram_size: Option<u32>,
    pub(crate) heads_per_ngram: Option<u32>,
    pub(crate) ple_embed_dim: Option<u32>,
    pub(crate) indexer_n_heads: Option<u32>,
    pub(crate) indexer_head_dim: Option<u32>,
    pub(crate) indexer_compress_ratio: Option<u32>,
    pub(crate) indexer_budget: Option<u32>,
    pub(crate) num_experts: Option<u32>,
    pub(crate) n_routed_experts: Option<u32>,
    pub(crate) num_local_experts: Option<u32>,
    #[serde(alias = "moe_top_k")]
    pub(crate) num_experts_per_tok: Option<u32>,
    pub(crate) experts_per_token: Option<u32>,
    pub(crate) norm_topk_prob: Option<bool>,
    pub(crate) decoder_sparse_step: Option<u32>,
    pub(crate) n_shared_experts: Option<u32>,
    pub(crate) shared_expert_intermediate_size: Option<u32>,
    pub(crate) swiglu_limit: Option<f32>,
    pub(crate) q_lora_rank: Option<u32>,
    pub(crate) kv_lora_rank: Option<u32>,
    pub(crate) qk_nope_head_dim: Option<u32>,
    pub(crate) qk_rope_head_dim: Option<u32>,
    pub(crate) v_head_dim: Option<u32>,
    pub(crate) first_k_dense_replace: Option<u32>,
    pub(crate) n_group: Option<u32>,
    pub(crate) topk_group: Option<u32>,
    pub(crate) routed_scaling_factor: Option<f32>,
    #[serde(alias = "core_start", alias = "start_layer")]
    pub(crate) loop_start_layer: Option<u32>,
    #[serde(alias = "core_end", alias = "end_layer")]
    pub(crate) loop_end_layer: Option<u32>,
    #[serde(alias = "loop_count", alias = "num_passes", alias = "num_loops")]
    pub(crate) loop_repeats: Option<u32>,
    #[serde(alias = "gate_rank")]
    pub(crate) controller_rank: Option<u32>,
    pub(crate) sconv_kernel_size: Option<u32>,
    #[serde(alias = "attnres_block_size")]
    pub(crate) n_layers_per_attn_res_block: Option<u32>,
    #[serde(alias = "gate_cap")]
    pub(crate) mlp_gate_softcap: Option<f32>,
    #[serde(alias = "up_cap")]
    pub(crate) mlp_up_softcap: Option<f32>,
    #[serde(alias = "logit_softcap")]
    pub(crate) final_logit_softcapping: Option<f32>,
    #[serde(alias = "qk_clip")]
    pub(crate) qk_l2_clip_threshold: Option<f32>,
    #[serde(alias = "rel_clip")]
    pub(crate) rel_l2_clip_threshold: Option<f32>,
    pub(crate) route_scale: Option<f32>,
    pub(crate) use_gate_bias: Option<bool>,
    pub(crate) router_use_sigmoid: Option<BoolOrU32>,
    #[serde(alias = "aux_layer_ids")]
    pub(crate) target_layer_ids: Option<Vec<u32>>,
    pub(crate) aux_hidden_state_layers: Option<Vec<u32>>,
    pub(crate) norm_before_residual: Option<bool>,
    pub(crate) block_size: Option<u32>,
    pub(crate) conv_group_size: Option<u32>,
    pub(crate) selector_top_k: Option<u32>,
    pub(crate) mask_token_id: Option<u32>,
    #[serde(alias = "is_causal")]
    pub(crate) causal_block: Option<bool>,
}

pub(crate) fn parse_raw_hf_config(val: &Value) -> Result<RawHfConfig, HfError> {
    RawHfConfig::deserialize(val)
        .map_err(|e| HfError::InvalidInput(format!("invalid config.json: {e}")))
}

pub(crate) fn raw_text(raw: &RawHfConfig) -> &RawHfConfig {
    raw.text_config.as_deref().unwrap_or(raw)
}

pub(crate) fn raw_model_type<'a>(tcfg: &'a RawHfConfig, root: &'a RawHfConfig) -> Option<&'a str> {
    tcfg.model_type.as_deref().or(root.model_type.as_deref())
}

pub(crate) fn raw_fp8_block_size(raw: &RawHfConfig) -> (usize, usize) {
    let qcfg = raw
        .quantization_config
        .as_ref()
        .or_else(|| raw.text_config.as_deref()?.quantization_config.as_ref());
    if let Some([r, c]) = qcfg.and_then(|q| q.weight_block_size.as_deref()) {
        return (*r, *c);
    }
    (128, 128)
}

pub(crate) fn raw_rope_theta(tcfg: &RawHfConfig, extra_first: Option<f64>, default: f32) -> f32 {
    extra_first
        .or_else(|| tcfg.rope_parameters.as_ref()?.rope_theta)
        .or(tcfg.rope_theta)
        .map_or(default, |v| v as f32)
}

pub(crate) fn raw_partial_rotary_dim(tcfg: &RawHfConfig, head_dim: u32) -> u32 {
    let factor = tcfg
        .partial_rotary_factor
        .or_else(|| tcfg.rope_parameters.as_ref()?.partial_rotary_factor)
        .unwrap_or(0.25);
    (f64::from(head_dim) * factor).round_ties_even() as u32
}

pub(crate) fn raw_rope_yarn(
    tcfg: &RawHfConfig,
    fallback_rope_params: bool,
    default_factor: f32,
    default_truncate: bool,
) -> Option<RopeYarnParams> {
    let rs = tcfg.rope_scaling.as_ref().or_else(|| {
        fallback_rope_params
            .then_some(tcfg.rope_parameters.as_ref())
            .flatten()
    })?;
    if !rs
        .rope_type
        .as_deref()
        .is_some_and(|s| s.eq_ignore_ascii_case("yarn"))
    {
        return None;
    }
    Some(RopeYarnParams {
        factor: rs.factor.unwrap_or(default_factor),
        original_max_pos: rs.original_max_position_embeddings.unwrap_or(4096),
        beta_fast: rs.beta_fast.unwrap_or(32.0),
        beta_slow: rs.beta_slow.unwrap_or(1.0),
        truncate: rs.truncate.unwrap_or(default_truncate),
        mscale: rs.mscale.unwrap_or(1.0),
        mscale_all_dim: rs.mscale_all_dim.unwrap_or(0.0),
    })
}

#[inline]
pub(crate) const fn raw_top_k(tcfg: &RawHfConfig) -> Option<u32> {
    match tcfg.num_experts_per_tok {
        Some(v) => Some(v),
        None => tcfg.experts_per_token,
    }
}

pub(crate) fn req_u32(val: Option<u32>, key: &str) -> Result<u32, HfError> {
    val.ok_or_else(|| HfError::InvalidInput(format!("config.json missing integer key `{key}`")))
}
