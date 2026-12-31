//! Unified [`CheckpointSource`] boundary (`Safetensors` | `Gguf`) decoupling model runners from
//! checkpoint container format while keeping Safetensors pre-quant probing isolated inside `load.rs`.

use std::path::Path;

use half::f16;
use xedeek_core::TensorDType;

use crate::config_parse::draft_parse::load_pruned_draft_vocab_map;
use crate::config_parse::parse_fp8_block_size;
pub use crate::config_parse::{inspect_gguf, inspect_model_path};
use crate::gguf::config::{
    parse_gguf_arch_meta, probe_gguf_mtp_dhc, GgufArchMeta, GgufMtpDhcTriple,
};
use crate::gguf::dequant::{
    dequantize_ggml_rows_to_f32, stream_gguf_mxfp4_experts_layer, stream_gguf_tensor_to_f16_bytes,
};
use crate::gguf::mla_gdn::{
    load_gguf_conv1d_tap_major_f32, load_gguf_deinterleaved_q_gate, load_gguf_gdn_a_log_f32,
    load_gguf_mamba2_a_neg_f32, load_gguf_mla_kv_b_proj, load_gguf_ple_meta,
    probe_gguf_mla_kv_b_dtype,
};
use crate::gguf::repack_lowbit::{
    stream_gguf_moe_experts_per_layer, stream_gguf_relu2_moe_experts_per_layer,
};
use crate::gguf::resolve::{
    gguf_has_virtual_key, load_gguf_dynamic_hc, load_gguf_f32, load_gguf_fused_gate_up,
    load_gguf_fused_qkv, load_gguf_fused_qkv_bias_f16, load_gguf_linear,
    load_gguf_linear_with_target, load_gguf_norm_f32, load_gguf_tensor_f16_bytes,
    probe_gguf_gate_up_dtype, probe_gguf_linear_dtype, probe_gguf_qkv_dtype,
};
use crate::gguf::{is_gguf_model_path, resolve_gguf_shards, GgmlType, GgufLoader};
use crate::load::{
    extract_pruned_lm_head_from_safetensors, load_conv1d_tap_major_f32,
    load_deinterleaved_q_gate_inner, load_dynamic_hc, load_fused_gate_up, load_fused_qkv,
    load_linear, load_mla_kv_b_proj, load_moe_experts_layer_with_mone, load_norm_f32,
    load_ple_meta, load_relu2_moe_experts_layer, load_tensor_f16_bytes, probe_expert_dtypes,
    probe_gate_up_dtype, probe_linear_dtype, probe_qkv_dtype, probe_relu2_expert_dtypes,
    MlaKvBProjPacked, PackedExpertBank, PackedLinear,
};
use crate::mone::{load_mone_novices_f32, MoneLayerMap};
use crate::mxfp4::{load_fused_qkv_bias_f16, load_mxfp4_experts_layer, PackedMxfp4Experts};
use crate::prequant::{loader_has_nvfp4, loader_has_prequant, MoeQuantMode};
use crate::quant_ext::{
    bf16_bytes_to_f32, dequantize_nvfp4_e2m1, fp8_e4m3fn_lut, pack_ple_q8_table,
    pack_ple_w4a16_table, DynamicHcPacked, HfPleDtype, HfPleMeta, PleMetaPacked, PleRamQuant,
};
use crate::safetensors::{read_exact_at_file, SafetensorsLoader};
use crate::HfError;

/// Packs HuggingFace or GGUF PLE N-gram shards into a contiguous in-RAM `W4A16` or `Q8_0` buffer.
pub fn pack_ple_ram_table(ple: &HfPleMeta, target: PleRamQuant) -> Result<Vec<u8>, HfError> {
    let row_bytes = match target {
        PleRamQuant::W4a16 => (ple.ple_dim / 2) + 2,
        PleRamQuant::Q8_0 => ple.ple_dim + 2,
        PleRamQuant::Bf16Direct => {
            return Err(HfError::InvalidInput(
                "pack_ple_ram_table expects W4A16 or Q8_0 (use DirectHfMmap for Bf16Direct)".into(),
            ));
        }
    };
    let mut out = vec![0u8; (ple.total_rows as usize) * row_bytes];
    let (scale, lut) = (ple.weight_scale.unwrap_or(1.0), fp8_e4m3fn_lut());
    for shard in &ple.shards {
        let len = usize::try_from(shard.byte_len)
            .map_err(|_| HfError::InvalidShape("PLE shard byte_len exceeds usize".into()))?;
        let mut raw = vec![0u8; len];
        read_exact_at_file(&shard.path, shard.byte_offset, &mut raw)?;
        let rows = shard.row_count as usize;
        let f32_rows: Vec<f32> = match shard.dtype {
            HfPleDtype::Bf16 => bf16_bytes_to_f32(&raw)?,
            HfPleDtype::F16 => raw
                .as_chunks::<2>()
                .0
                .iter()
                .map(|&b| f16::from_bits(u16::from_le_bytes(b)).to_f32())
                .collect(),
            HfPleDtype::Fp8E4M3 => raw.iter().map(|&b| lut[usize::from(b)] * scale).collect(),
            HfPleDtype::Nvfp4E2M1 => {
                let sc = shard.scale_span.as_ref().ok_or_else(|| {
                    HfError::MissingAsset(format!(
                        "NVFP4 PLE shard {} missing companion scale_span",
                        shard.shard_index
                    ))
                })?;
                let sc_len = usize::try_from(sc.byte_len).map_err(|_| {
                    HfError::InvalidShape("PLE scale shard byte_len exceeds usize".into())
                })?;
                let mut raw_sc = vec![0u8; sc_len];
                read_exact_at_file(&sc.path, sc.byte_offset, &mut raw_sc)?;
                dequantize_nvfp4_e2m1(&raw, &raw_sc, rows, ple.ple_dim, scale)?
            }
            HfPleDtype::Ggml { type_id, .. } => {
                let gt = GgmlType::from_u32(type_id)?;
                dequantize_ggml_rows_to_f32(
                    gt,
                    &raw,
                    rows,
                    ple.ple_dim,
                    "per_layer_token_embd.weight",
                )?
            }
        };
        let packed = match target {
            PleRamQuant::W4a16 => pack_ple_w4a16_table(&f32_rows, rows, ple.ple_dim)?,
            PleRamQuant::Q8_0 => pack_ple_q8_table(&f32_rows, rows, ple.ple_dim)?,
            PleRamQuant::Bf16Direct => unreachable!(),
        };
        let dst_off = (shard.row_start as usize) * row_bytes;
        out[dst_off..dst_off + packed.len()].copy_from_slice(&packed);
    }
    Ok(out)
}

/// Returns `true` if `path` is a valid HuggingFace/Mistral Safetensors directory, a `.gguf` file,
/// or a directory containing a single LLM GGUF quantization.
#[must_use]
pub fn is_supported_model_path(path: &Path) -> bool {
    if is_gguf_model_path(path) {
        return resolve_gguf_shards(path).is_ok();
    }
    path.is_dir()
        && (path.join("config.json").is_file() || path.join("params.json").is_file())
        && SafetensorsLoader::open(path).is_ok()
}

/// Extracts pruned `lm_head` rows directly from a local Safetensors or GGUF target checkpoint.
pub fn extract_pruned_lm_head_from_hf(
    target_hf_dir: impl AsRef<Path>,
    row_ids: &[u32],
    fp8_block: (usize, usize),
) -> Result<PackedLinear, HfError> {
    let target_path = target_hf_dir.as_ref();
    if is_gguf_model_path(target_path) {
        let gguf = GgufLoader::open(target_path)?;
        let meta = parse_gguf_arch_meta(&gguf)?;
        return crate::gguf::resolve::extract_pruned_gguf_lm_head(&gguf, &meta, row_ids);
    }
    extract_pruned_lm_head_from_safetensors(target_path, row_ids, fp8_block)
}

/// Pruned draft LM head weights and `draft_id -> target_id` mapping table.
#[derive(Debug, Clone)]
pub struct PrunedDraftLmHead {
    /// Packed pruned LM head linear weights (`[draft_vocab, hidden]`).
    pub linear: PackedLinear,
    /// Strictly increasing target vocabulary IDs (`len == draft_vocab`).
    pub draft_to_target: Vec<u32>,
}

/// Extracts a pruned draft LM head directly from `target_dir`'s `lm_head` / `embed_tokens`
/// when a drafter checkpoint omits its own `lm_head`.
pub fn load_pruned_draft_lm_head_for_dirs(
    draft_dir: &Path,
    target_dir: &Path,
    full_vocab: usize,
    pruned_vocab: usize,
) -> Result<Option<PrunedDraftLmHead>, HfError> {
    let Some(draft_to_target) =
        load_pruned_draft_vocab_map(draft_dir, target_dir, full_vocab, pruned_vocab)?
    else {
        return Ok(None);
    };
    let fp8_block = std::fs::read_to_string(target_dir.join("config.json"))
        .ok()
        .and_then(|s| serde_json::from_str::<serde_json::Value>(&s).ok())
        .map_or((128, 128), |v| parse_fp8_block_size(&v));
    let linear = extract_pruned_lm_head_from_hf(target_dir, &draft_to_target, fp8_block)?;
    Ok(Some(PrunedDraftLmHead {
        linear,
        draft_to_target,
    }))
}

/// Unified checkpoint weight source (`Safetensors(SafetensorsLoader)` | `Gguf(GgufLoader, Box<GgufArchMeta>)`).
pub enum CheckpointSource {
    /// Local HuggingFace Safetensors directory (or single `.safetensors` file).
    Safetensors(SafetensorsLoader),
    /// Single-file or split-shard GGUF v2/v3 checkpoint with cached Pass-1 [`GgufArchMeta`].
    Gguf(GgufLoader, Box<GgufArchMeta>),
}

impl CheckpointSource {
    /// Opens `path` as either a [`CheckpointSource::Gguf`] or [`CheckpointSource::Safetensors`].
    pub fn open(path: impl AsRef<Path>) -> Result<Self, HfError> {
        let p = path.as_ref();
        if is_gguf_model_path(p) {
            let gguf = GgufLoader::open(p)?;
            let meta = parse_gguf_arch_meta(&gguf)?;
            Ok(Self::Gguf(gguf, Box::new(meta)))
        } else {
            Ok(Self::Safetensors(SafetensorsLoader::open_path(p)?))
        }
    }

    /// Returns `true` when backed by a GGUF checkpoint.
    #[must_use]
    pub const fn is_gguf(&self) -> bool {
        matches!(self, Self::Gguf(_, _))
    }

    /// Borrows the underlying [`SafetensorsLoader`] if this is a Safetensors source.
    #[must_use]
    pub const fn as_safetensors(&self) -> Option<&SafetensorsLoader> {
        match self {
            Self::Safetensors(l) => Some(l),
            Self::Gguf(_, _) => None,
        }
    }

    /// Borrows the underlying [`GgufLoader`] if this is a GGUF source.
    #[must_use]
    pub const fn as_gguf(&self) -> Option<&GgufLoader> {
        match self {
            Self::Safetensors(_) => None,
            Self::Gguf(g, _) => Some(g),
        }
    }

    /// Borrows cached GGUF architectural metadata when backed by GGUF.
    #[must_use]
    pub fn gguf_arch_meta(&self) -> Option<&GgufArchMeta> {
        match self {
            Self::Safetensors(_) => None,
            Self::Gguf(_, meta) => Some(meta),
        }
    }

    /// Returns `true` if `key` (canonical HF key or GGUF key) exists in this checkpoint.
    #[must_use]
    pub fn has(&self, key: &str) -> bool {
        match self {
            Self::Safetensors(l) => l.has(key),
            Self::Gguf(g, meta) => gguf_has_virtual_key(g, meta, key),
        }
    }

    /// Returns the first candidate key present in this checkpoint.
    #[must_use]
    pub fn find_first<'a>(&self, candidates: &[&'a str]) -> Option<&'a str> {
        candidates.iter().copied().find(|&c| self.has(c))
    }

    /// Pass-1 probe returning the effective packed [`TensorDType`] for a single dense linear projection.
    pub fn probe_linear_dtype(
        &self,
        prefix: &str,
        fallback_dtype: TensorDType,
    ) -> Result<TensorDType, HfError> {
        match self {
            Self::Safetensors(l) => Ok(probe_linear_dtype(l, prefix, fallback_dtype)),
            Self::Gguf(g, meta) => probe_gguf_linear_dtype(g, meta, prefix),
        }
    }

    /// Pass-1 probe for a fused `(Q, K, V)` projection (joining mixed dtypes and promoting QKV-bias layers to `Q8_0`).
    pub fn probe_qkv_dtype(
        &self,
        q_prefix: &str,
        k_prefix: &str,
        v_prefix: &str,
        fallback_dtype: TensorDType,
    ) -> Result<TensorDType, HfError> {
        match self {
            Self::Safetensors(l) => {
                let has_b = l.has(&format!("{q_prefix}.bias"))
                    || l.has(&format!("{k_prefix}.bias"))
                    || l.has(&format!("{v_prefix}.bias"));
                let dt = probe_qkv_dtype(l, q_prefix, k_prefix, v_prefix, fallback_dtype);
                if has_b
                    && !matches!(
                        dt,
                        TensorDType::F16
                            | TensorDType::Q8_0
                            | TensorDType::Mxfp8G32
                            | TensorDType::Fp8E4M3
                            | TensorDType::Q6K
                            | TensorDType::Q5K
                    )
                {
                    Ok(TensorDType::Q8_0)
                } else {
                    Ok(dt)
                }
            }
            Self::Gguf(g, meta) => probe_gguf_qkv_dtype(g, meta, q_prefix, k_prefix, v_prefix),
        }
    }

    /// Pass-1 probe for a fused `(gate, up)` projection (joining mixed dtypes to `Q8_0`).
    pub fn probe_gate_up_dtype(
        &self,
        gate_prefix: &str,
        up_prefix: &str,
        fallback_dtype: TensorDType,
    ) -> Result<TensorDType, HfError> {
        match self {
            Self::Safetensors(l) => Ok(probe_gate_up_dtype(
                l,
                gate_prefix,
                up_prefix,
                fallback_dtype,
            )),
            Self::Gguf(g, meta) => probe_gguf_gate_up_dtype(g, meta, gate_prefix, up_prefix),
        }
    }

    /// Pass-1 probe returning per-layer `(up_dtype, down_dtype)` for single-projection `ReLU^2` MoE experts.
    pub fn probe_relu2_expert_dtypes(
        &self,
        layer_prefix: &str,
        layer: usize,
        moe_quant: MoeQuantMode,
    ) -> Result<(TensorDType, TensorDType), HfError> {
        match self {
            Self::Safetensors(l) => {
                Ok(probe_relu2_expert_dtypes(l, layer_prefix, layer, moe_quant))
            }
            Self::Gguf(_, meta) => Ok(meta
                .layer_moe_quants
                .get(layer)
                .copied()
                .unwrap_or((meta.gu_dtype, meta.dn_dtype))),
        }
    }

    /// Pass-1 probe returning per-layer `(gate_up_dtype, down_dtype)` for MoE routed experts.
    pub fn probe_expert_dtypes(
        &self,
        layer_prefix: &str,
        layer: usize,
        moe_quant: MoeQuantMode,
    ) -> Result<(TensorDType, TensorDType), HfError> {
        match self {
            Self::Safetensors(l) => Ok(probe_expert_dtypes(l, layer_prefix, layer, moe_quant)),
            Self::Gguf(_, meta) => {
                if layer_prefix == "mtp.layers." {
                    Ok(meta
                        .mtp_moe_quants
                        .unwrap_or((meta.gu_dtype, meta.dn_dtype)))
                } else {
                    Ok(meta
                        .layer_moe_quants
                        .get(layer)
                        .copied()
                        .unwrap_or((meta.gu_dtype, meta.dn_dtype)))
                }
            }
        }
    }

    /// Pass-1 probe returning `(attn_dhc, mlp_dhc, head_dhc)` for embedded GGUF MTP (`None` on Safetensors).
    pub fn probe_gguf_mtp_dhc(&self) -> Result<Option<GgufMtpDhcTriple>, HfError> {
        match self {
            Self::Safetensors(_) => Ok(None),
            Self::Gguf(g, meta) => Ok(Some(probe_gguf_mtp_dhc(g, meta)?)),
        }
    }

    /// Loads one dense linear projection into [`PackedLinear`].
    pub fn load_linear(
        &self,
        prefix: &str,
        fallback_dtype: TensorDType,
        fp8_block: (usize, usize),
    ) -> Result<PackedLinear, HfError> {
        match self {
            Self::Safetensors(l) => load_linear(l, prefix, fallback_dtype, fp8_block),
            Self::Gguf(g, meta) => load_gguf_linear(g, meta, prefix, None),
        }
    }

    /// Loads one dense linear projection explicitly packed to `target_dtype` (promoting GGUF `Q4_K`
    /// to `Q8_0` when joining mixed-dtype QKV projections).
    pub fn load_linear_with_target_dtype(
        &self,
        prefix: &str,
        target_dtype: TensorDType,
        fp8_block: (usize, usize),
    ) -> Result<PackedLinear, HfError> {
        match self {
            Self::Safetensors(l) => load_linear(l, prefix, target_dtype, fp8_block),
            Self::Gguf(g, meta) => load_gguf_linear_with_target(g, meta, prefix, target_dtype),
        }
    }

    /// Loads one dense linear projection into `PackedLinear::Q8` with input columns zero-padded to `pad_k` (GGUF only).
    pub fn load_linear_q8_padded_k(
        &self,
        prefix: &str,
        pad_k: usize,
    ) -> Result<PackedLinear, HfError> {
        match self {
            Self::Safetensors(_) => Err(HfError::UnsupportedDtype(
                "Safetensors padded-K Q8_0 bridge is retired; use native F16 dense weights".into(),
            )),
            Self::Gguf(g, meta) => load_gguf_linear(g, meta, prefix, Some(pad_k)),
        }
    }

    /// Loads and fuses `(q_proj, k_proj, v_proj)` into one [`PackedLinear`].
    pub fn load_fused_qkv(
        &self,
        q_prefix: &str,
        k_prefix: &str,
        v_prefix: &str,
        fallback_dtype: TensorDType,
        fp8_block: (usize, usize),
    ) -> Result<PackedLinear, HfError> {
        match self {
            Self::Safetensors(l) => {
                let has_b = l.has(&format!("{q_prefix}.bias"))
                    || l.has(&format!("{k_prefix}.bias"))
                    || l.has(&format!("{v_prefix}.bias"));
                let eff_fb = if has_b && fallback_dtype != TensorDType::F16 {
                    TensorDType::Q8_0
                } else {
                    fallback_dtype
                };
                load_fused_qkv(l, q_prefix, k_prefix, v_prefix, eff_fb, fp8_block)
            }
            Self::Gguf(g, meta) => load_gguf_fused_qkv(g, meta, q_prefix, k_prefix, v_prefix, None),
        }
    }

    /// Loads and fuses `(q_proj, k_proj, v_proj)` into `PackedLinear::Q8` with `K` zero-padded to `pad_k` (GGUF only).
    pub fn load_fused_qkv_q8_padded_k(
        &self,
        q_prefix: &str,
        k_prefix: &str,
        v_prefix: &str,
        pad_k: usize,
    ) -> Result<PackedLinear, HfError> {
        match self {
            Self::Safetensors(_) => Err(HfError::UnsupportedDtype(
                "Safetensors padded-K Q8_0 bridge is retired; use native F16 dense weights".into(),
            )),
            Self::Gguf(g, meta) => {
                load_gguf_fused_qkv(g, meta, q_prefix, k_prefix, v_prefix, Some(pad_k))
            }
        }
    }

    /// Loads optional fused `(q_bias, k_bias, v_bias)` as packed FP16 LE bytes (with RoPE 1D
    /// un-permutation on Q and K when required).
    pub fn load_fused_qkv_bias_f16(
        &self,
        q_prefix: &str,
        k_prefix: &str,
        v_prefix: &str,
    ) -> Result<Option<Vec<u8>>, HfError> {
        match self {
            Self::Safetensors(l) => load_fused_qkv_bias_f16(l, q_prefix, k_prefix, v_prefix),
            Self::Gguf(g, meta) => load_gguf_fused_qkv_bias_f16(g, meta, q_prefix),
        }
    }

    /// Loads and fuses `(gate_proj, up_proj)` into [`PackedLinear`] (tile-interleaved for W4/NVFP4,
    /// sequential `[gate, up]` for `Q8_0`).
    pub fn load_fused_gate_up(
        &self,
        gate_prefix: &str,
        up_prefix: &str,
        fallback_dtype: TensorDType,
        fp8_block: (usize, usize),
    ) -> Result<PackedLinear, HfError> {
        match self {
            Self::Safetensors(l) => {
                load_fused_gate_up(l, gate_prefix, up_prefix, fallback_dtype, fp8_block)
            }
            Self::Gguf(g, meta) => load_gguf_fused_gate_up(g, meta, gate_prefix, up_prefix),
        }
    }

    /// Loads host FP16 token embeddings (`0 B` VRAM, `< 4 MiB` streaming scratch on GGUF).
    pub fn load_embed_tokens_f16(&self) -> Result<(Vec<usize>, Vec<u8>), HfError> {
        match self {
            Self::Safetensors(l) => {
                let key = l
                    .find_first(&[
                        "model.embed_tokens.weight",
                        "model.language_model.embed_tokens.weight",
                        "backbone.embeddings.weight",
                        "embed_tokens.weight",
                    ])
                    .ok_or_else(|| {
                        HfError::MissingAsset(
                            "missing embed_tokens.weight / backbone.embeddings.weight in Safetensors checkpoint".into(),
                        )
                    })?;
                load_tensor_f16_bytes(l, key)
            }
            Self::Gguf(g, _) => stream_gguf_tensor_to_f16_bytes(g, "token_embd.weight"),
        }
    }

    /// Loads `lm_head` (or tied `embed_tokens`/`token_embd`), automatically padding GGUF output
    /// rows `N` to a multiple of `64` while `active_lm_head_vocab` stays locked to `real_vocab`.
    pub fn load_lm_head(
        &self,
        tie_word_embeddings: bool,
        lm_head_dtype: TensorDType,
        fp8_block: (usize, usize),
        pad_k_opt: Option<usize>,
    ) -> Result<PackedLinear, HfError> {
        match self {
            Self::Safetensors(l) => {
                let has_lm = l.has("lm_head.weight")
                    || loader_has_nvfp4(l, "lm_head")
                    || loader_has_prequant(l, "lm_head");
                let prefix = if tie_word_embeddings || !has_lm {
                    if l.has("model.language_model.embed_tokens.weight") {
                        "model.language_model.embed_tokens"
                    } else if l.has("backbone.embeddings.weight") {
                        "backbone.embeddings"
                    } else if l.has("embed_tokens.weight") && !l.has("model.embed_tokens.weight") {
                        "embed_tokens"
                    } else {
                        "model.embed_tokens"
                    }
                } else {
                    "lm_head"
                };
                if pad_k_opt.is_some() {
                    Err(HfError::UnsupportedDtype(
                        "Safetensors padded-K Q8_0 bridge is retired; use native F16 dense weights"
                            .into(),
                    ))
                } else {
                    load_linear(l, prefix, lm_head_dtype, fp8_block)
                }
            }
            Self::Gguf(g, meta) => {
                let prefix = if tie_word_embeddings || !g.has_tensor("output.weight") {
                    "token_embd"
                } else {
                    "output"
                };
                load_gguf_linear(g, meta, prefix, pad_k_opt)
            }
        }
    }

    /// Loads an RMSNorm 1D weight vector as `Vec<f32>` (ignoring `hf_zero_centered` on GGUF where
    /// `+1.0` is already folded).
    pub fn load_norm_f32(&self, key: &str, hf_zero_centered: bool) -> Result<Vec<f32>, HfError> {
        match self {
            Self::Safetensors(l) => load_norm_f32(l, key, hf_zero_centered),
            Self::Gguf(g, meta) => load_gguf_norm_f32(g, meta, key),
        }
    }

    /// Loads a float tensor as `(shape, Vec<f32>)`.
    pub fn load_f32(&self, key: &str) -> Result<(Vec<usize>, Vec<f32>), HfError> {
        match self {
            Self::Safetensors(l) => l.load_f32(key),
            Self::Gguf(g, meta) => load_gguf_f32(g, meta, key),
        }
    }

    /// Loads a tensor as `(shape, FP16_LE_bytes)`.
    pub fn load_tensor_f16_bytes(&self, key: &str) -> Result<(Vec<usize>, Vec<u8>), HfError> {
        match self {
            Self::Safetensors(l) => load_tensor_f16_bytes(l, key),
            Self::Gguf(g, meta) => load_gguf_tensor_f16_bytes(g, meta, key),
        }
    }

    /// Loads all `num_experts` single-projection `ReLU^2` routed MoE experts for `layer` into `(up_bank, down_bank)`.
    #[expect(
        clippy::too_many_arguments,
        reason = "public CheckpointSource ReLU^2 MoE loader matching load_moe_experts_layer"
    )]
    pub fn load_relu2_moe_experts_layer(
        &self,
        layer_prefix: &str,
        layer: usize,
        num_experts: usize,
        moe_inter: usize,
        hidden: usize,
        moe_quant: MoeQuantMode,
        fp8_block: (usize, usize),
    ) -> Result<(PackedExpertBank, PackedExpertBank), HfError> {
        match self {
            Self::Safetensors(l) => load_relu2_moe_experts_layer(
                l,
                layer_prefix,
                layer,
                num_experts,
                moe_inter,
                hidden,
                moe_quant,
                fp8_block,
            ),
            Self::Gguf(g, meta) => {
                let (up_dt, dn_dt) = meta
                    .layer_moe_quants
                    .get(layer)
                    .copied()
                    .unwrap_or((meta.gu_dtype, meta.dn_dtype));
                stream_gguf_relu2_moe_experts_per_layer(
                    g,
                    layer,
                    num_experts,
                    moe_inter,
                    hidden,
                    up_dt,
                    dn_dt,
                )
            }
        }
    }

    /// Loads all `num_experts` routed MoE experts for `layer` into `(gate_up_bank, down_bank)`.
    #[expect(
        clippy::too_many_arguments,
        reason = "public CheckpointSource MoE loader signature used by downstream engine loaders"
    )]
    pub fn load_moe_experts_layer(
        &self,
        layer_prefix: &str,
        layer: usize,
        num_experts: usize,
        moe_inter: usize,
        hidden: usize,
        moe_quant: MoeQuantMode,
        fp8_block: (usize, usize),
    ) -> Result<(PackedExpertBank, PackedExpertBank), HfError> {
        self.load_moe_experts_layer_with_mone(
            layer_prefix,
            layer,
            num_experts,
            moe_inter,
            hidden,
            moe_quant,
            fp8_block,
            None,
        )
    }

    /// Loads retained routed MoE experts for `layer` (honoring optional `MoNE` sparse map).
    #[expect(
        clippy::too_many_arguments,
        reason = "public MoNE-aware CheckpointSource MoE loader signature"
    )]
    pub fn load_moe_experts_layer_with_mone(
        &self,
        layer_prefix: &str,
        layer: usize,
        num_experts: usize,
        moe_inter: usize,
        hidden: usize,
        moe_quant: MoeQuantMode,
        fp8_block: (usize, usize),
        mone: Option<&MoneLayerMap>,
    ) -> Result<(PackedExpertBank, PackedExpertBank), HfError> {
        match self {
            Self::Safetensors(l) => load_moe_experts_layer_with_mone(
                l,
                layer_prefix,
                layer,
                num_experts,
                moe_inter,
                hidden,
                moe_quant,
                fp8_block,
                mone,
            ),
            Self::Gguf(g, meta) => {
                let (gguf_layer, (gu_dt, dn_dt)) = if layer_prefix == "mtp.layers." {
                    (
                        meta.config.num_hidden_layers as usize + layer,
                        meta.mtp_moe_quants
                            .unwrap_or((meta.gu_dtype, meta.dn_dtype)),
                    )
                } else {
                    (
                        layer,
                        meta.layer_moe_quants
                            .get(layer)
                            .copied()
                            .unwrap_or((meta.gu_dtype, meta.dn_dtype)),
                    )
                };
                stream_gguf_moe_experts_per_layer(
                    g,
                    gguf_layer,
                    num_experts,
                    moe_inter,
                    hidden,
                    gu_dt,
                    dn_dt,
                )
            }
        }
    }

    /// Loads optional MoNE constant novice output vectors (`{layer_prefix}{layer}.mlp.experts.novices`)
    /// as FP32 `[expected_novices, hidden]` (`Ok(None)` for GGUF or when absent).
    pub fn load_mone_novices_f32(
        &self,
        layer_prefix: &str,
        layer: usize,
        expected_novices: usize,
        hidden: usize,
    ) -> Result<Option<Vec<f32>>, HfError> {
        match self {
            Self::Safetensors(l) => {
                load_mone_novices_f32(l, layer_prefix, layer, expected_novices, hidden)
            }
            Self::Gguf(_, _) => Ok(None),
        }
    }

    /// Loads all `num_experts` `MXFP4_G32` experts and optional biases for one `gpt-oss` layer.
    pub fn load_mxfp4_experts_layer(
        &self,
        layer_prefix: &str,
        layer: usize,
        num_experts: usize,
        inter: usize,
        hidden: usize,
    ) -> Result<PackedMxfp4Experts, HfError> {
        match self {
            Self::Safetensors(l) => {
                load_mxfp4_experts_layer(l, layer_prefix, layer, num_experts, inter, hidden)
            }
            Self::Gguf(g, _) => {
                stream_gguf_mxfp4_experts_layer(g, layer, num_experts, inter, hidden)
            }
        }
    }

    /// Loads per-head interleaved `[n_heads, 2, head_dim, hidden]` Q+Gate projection (`Qwen38Dense`
    /// Full-Attn `q_proj` / `attn_q`) and splits it into `(Q, AttnOutGate)` at `(target_q, target_gate)`.
    pub fn load_deinterleaved_q_gate(
        &self,
        name: &str,
        n_heads: usize,
        head_dim: usize,
        hidden: usize,
        target_q: TensorDType,
        target_gate: TensorDType,
    ) -> Result<(PackedLinear, PackedLinear), HfError> {
        match self {
            Self::Safetensors(l) => load_deinterleaved_q_gate_inner(
                l,
                name,
                n_heads,
                head_dim,
                Some(hidden),
                target_q,
                target_gate,
                None,
            ),
            Self::Gguf(g, meta) => load_gguf_deinterleaved_q_gate(
                g,
                meta,
                name,
                n_heads,
                head_dim,
                hidden,
                target_q,
                target_gate,
            ),
        }
    }

    /// Loads a GDN causal conv1d weight tensor into tap-major `[conv_k, qkv_dim]` FP32 order,
    /// validating exact `(qkv_dim, conv_k)` dimensions.
    pub fn load_conv1d_tap_major_f32(
        &self,
        name: &str,
        qkv_dim: usize,
        conv_k: usize,
    ) -> Result<Vec<f32>, HfError> {
        match self {
            Self::Safetensors(l) => {
                let (got_k, got_c, out) = load_conv1d_tap_major_f32(l, name)?;
                if got_c != qkv_dim || got_k != conv_k {
                    return Err(HfError::InvalidShape(format!(
                        "conv1d `{name}` dims ({got_c}, {got_k}) != expected ({qkv_dim}, {conv_k})"
                    )));
                }
                Ok(out)
            }
            Self::Gguf(g, meta) => load_gguf_conv1d_tap_major_f32(g, meta, name, qkv_dim, conv_k),
        }
    }

    /// Loads Mamba-2 per-head decay `a_neg = -exp(A_log) < 0.0` (`[n_heads]` FP32).
    ///
    /// - Safetensors stores `A_log` -> computes `-exp(A_log)`.
    /// - GGUF `blk.{l}.ssm_a` ALREADY stores `-exp(A_log) < 0.0` -> loaded directly without `-exp`.
    pub fn load_mamba2_a_neg_f32(&self, name: &str, n_heads: usize) -> Result<Vec<f32>, HfError> {
        match self {
            Self::Safetensors(l) => {
                let (shape, vals) = l.load_f32(name)?;
                if shape.as_slice() != [n_heads] || vals.len() != n_heads {
                    return Err(HfError::InvalidShape(format!(
                        "Mamba-2 A_log `{name}` shape {shape:?} != expected [{n_heads}]"
                    )));
                }
                let mut out = Vec::with_capacity(n_heads);
                for (h, &v) in vals.iter().enumerate() {
                    if !v.is_finite() {
                        return Err(HfError::InvalidInput(format!(
                            "Mamba-2 A_log `{name}[{h}]` = {v} is non-finite"
                        )));
                    }
                    let a_neg = -v.exp();
                    if !a_neg.is_finite() {
                        return Err(HfError::InvalidInput(format!(
                            "Mamba-2 -exp(A_log) `{name}[{h}]` = {a_neg} is non-finite"
                        )));
                    }
                    out.push(a_neg);
                }
                Ok(out)
            }
            Self::Gguf(g, meta) => load_gguf_mamba2_a_neg_f32(g, meta, name, n_heads),
        }
    }

    /// Loads GDN `A_log` (`[n_v_heads]` FP32). On GGUF where `blk.{l}.ssm_a` stores pre-negated
    /// `-exp(A_log) < 0.0`, validates finite negative entries and inverts `a_log = ln(-ssm_a)`.
    pub fn load_gdn_a_log_f32(&self, name: &str, n_v_heads: usize) -> Result<Vec<f32>, HfError> {
        match self {
            Self::Safetensors(l) => {
                let (shape, vals) = l.load_f32(name)?;
                if shape.as_slice() != [n_v_heads] || vals.len() != n_v_heads {
                    return Err(HfError::InvalidShape(format!(
                        "GDN A_log `{name}` shape {shape:?} != expected [{n_v_heads}]"
                    )));
                }
                if let Some((vh, &bad)) = vals.iter().enumerate().find(|(_, v)| !v.is_finite()) {
                    return Err(HfError::InvalidInput(format!(
                        "GDN A_log `{name}[{vh}]` = {bad} is non-finite"
                    )));
                }
                Ok(vals)
            }
            Self::Gguf(g, meta) => load_gguf_gdn_a_log_f32(g, meta, name, n_v_heads),
        }
    }

    /// Pass-1 probe for MLA `kv_b_proj` dtype (`TensorDType::Q8_0` on GGUF as required by
    /// `launch_mla_expand_v_impl<true>`).
    pub fn probe_mla_kv_b_dtype(
        &self,
        key_prefix: &str,
        fallback: TensorDType,
    ) -> Result<TensorDType, HfError> {
        match self {
            Self::Safetensors(l) => Ok(probe_linear_dtype(l, key_prefix, fallback)),
            Self::Gguf(g, _) => probe_gguf_mla_kv_b_dtype(g, key_prefix),
        }
    }

    /// Loads MLA `kv_b_proj` (`[n_heads * (d_nope + d_v), kv_lora_rank]`) and pre-transposed
    /// `Q8_0_G64` `W_uk_T` (`[n_heads, kv_lora_rank, d_nope]`).
    #[expect(
        clippy::too_many_arguments,
        reason = "public CheckpointSource MLA kv_b loader matching load::load_mla_kv_b_proj"
    )]
    pub fn load_mla_kv_b_proj(
        &self,
        key_prefix: &str,
        fallback: TensorDType,
        fp8_block: (usize, usize),
        n_heads: usize,
        d_nope: usize,
        d_v: usize,
        kv_lora_rank: usize,
    ) -> Result<MlaKvBProjPacked, HfError> {
        match self {
            Self::Safetensors(l) => load_mla_kv_b_proj(
                l,
                key_prefix,
                fallback,
                fp8_block,
                n_heads,
                d_nope,
                d_v,
                kv_lora_rank,
            ),
            Self::Gguf(g, _) => {
                load_gguf_mla_kv_b_proj(g, key_prefix, n_heads, d_nope, d_v, kv_lora_rank)
            }
        }
    }

    /// Loads one Dynamic Hyper-Connections (`hc = 4`) block from Safetensors or GGUF.
    pub fn load_dynamic_hc(
        &self,
        prefix: &str,
        target_dtype: TensorDType,
        has_inject: bool,
    ) -> Result<DynamicHcPacked, HfError> {
        match self {
            Self::Safetensors(l) => {
                load_dynamic_hc(l, prefix, target_dtype == TensorDType::Q8_0, has_inject)
            }
            Self::Gguf(g, meta) => load_gguf_dynamic_hc(g, meta, prefix, target_dtype, has_inject),
        }
    }

    /// Loads Layer-1 PLE hash metadata, RMSNorm `(1+w)` vectors, and tap-major causal conv1d weights.
    pub fn load_ple_meta(
        &self,
        layer_prefix: &str,
        ple_layer: u32,
        eos_token_id: i64,
    ) -> Result<PleMetaPacked, HfError> {
        match self {
            Self::Safetensors(l) => load_ple_meta(l, layer_prefix, ple_layer, eos_token_id),
            Self::Gguf(g, meta) => {
                load_gguf_ple_meta(g, meta, layer_prefix, ple_layer, eos_token_id)
            }
        }
    }
}
