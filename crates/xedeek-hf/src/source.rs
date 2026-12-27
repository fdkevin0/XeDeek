//! Unified [`CheckpointSource`] boundary (`Safetensors` | `Gguf`) decoupling model runners from
//! checkpoint container format while keeping Safetensors pre-quant probing isolated inside `load.rs`.

use std::path::Path;

use xedeek_core::TensorDType;

use crate::config_parse::{inspect_hf_dir, HfDirManifest};
use crate::gguf::config::{parse_gguf_arch_meta, GgufArchMeta, GGUF_VIRTUAL_LAYER_PREFIX};
use crate::gguf::dequant::{
    stream_gguf_moe_experts_w4a16_g32_asym, stream_gguf_mxfp4_experts_layer,
    stream_gguf_tensor_to_f16_bytes,
};
use crate::gguf::mla_gdn::{
    load_gguf_conv1d_tap_major_f32, load_gguf_deinterleaved_q_gate, load_gguf_gdn_a_log_f32,
    load_gguf_mla_kv_b_proj, probe_gguf_mla_kv_b_dtype,
};
use crate::gguf::resolve::{
    gguf_has_virtual_key, load_gguf_f32, load_gguf_fused_gate_up, load_gguf_fused_qkv,
    load_gguf_fused_qkv_bias_f16, load_gguf_linear, load_gguf_linear_with_target,
    load_gguf_norm_f32, load_gguf_tensor_f16_bytes, probe_gguf_gate_up_dtype,
    probe_gguf_linear_dtype, probe_gguf_qkv_dtype,
};
use crate::gguf::{compute_gguf_fingerprint, is_gguf_model_path, resolve_gguf_shards, GgufLoader};
use crate::load::{
    load_conv1d_tap_major_f32, load_deinterleaved_q_gate_inner, load_fused_gate_up, load_fused_qkv,
    load_linear, load_mla_kv_b_proj, load_moe_experts_layer, load_norm_f32, load_tensor_f16_bytes,
    probe_expert_dtypes, probe_gate_up_dtype, probe_linear_dtype, probe_qkv_dtype,
    MlaKvBProjPacked, PackedExpertBank, PackedLinear,
};
use crate::mxfp4::{
    load_fused_qkv_bias_f16, load_fused_qkv_q8_padded_k, load_linear_q8_padded_k,
    load_mxfp4_experts_layer, PackedMxfp4Experts,
};
use crate::prequant::{loader_has_nvfp4, loader_has_prequant, MoeQuantMode, PreQuantFormat};
use crate::safetensors::SafetensorsLoader;
use crate::HfError;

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

/// Builds a Pass-1 [`HfDirManifest`] for an open [`GgufLoader`] (`< 5 ms`, zero weight reads).
pub fn inspect_gguf(gguf: &GgufLoader, model_path: &Path) -> Result<HfDirManifest, HfError> {
    let meta = parse_gguf_arch_meta(gguf)?;
    let fingerprint = compute_gguf_fingerprint(gguf.shard_paths())?;
    Ok(HfDirManifest {
        model_dir: model_path.to_path_buf(),
        config: meta.config,
        family: meta.config.family,
        draft_family: None,
        dflash2: None,
        prequant: PreQuantFormat::None,
        moe_quant: meta.moe_quant,
        lm_head_dtype: meta.lm_head_dtype,
        gu_dtype: meta.gu_dtype,
        dn_dtype: meta.dn_dtype,
        fp8_block_size: (128, 128),
        layer_prefix: GGUF_VIRTUAL_LAYER_PREFIX.to_owned(),
        has_vision: false,
        has_embedded_mtp: false,
        has_real_ple: false,
        ple_meta: None,
        layer_dhc: Vec::new(),
        layer_mlp_dhc: Vec::new(),
        final_dhc: None,
        total_safetensors_bytes: gguf.total_bytes(),
        draft_reserve_bytes: 0,
        fingerprint,
    })
}

/// Pass-1 metadata inspector (`< 5 ms`, zero weight payload reads) dispatching cleanly between
/// single/split GGUF checkpoints and HuggingFace/Mistral Safetensors directories.
pub fn inspect_model_path(path: &Path) -> Result<HfDirManifest, HfError> {
    if is_gguf_model_path(path) {
        let gguf = GgufLoader::open(path)?;
        inspect_gguf(&gguf, path)
    } else {
        inspect_hf_dir(path)
    }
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
                if has_b {
                    Ok(TensorDType::Q8_0)
                } else {
                    Ok(probe_qkv_dtype(
                        l,
                        q_prefix,
                        k_prefix,
                        v_prefix,
                        fallback_dtype,
                    ))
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

    /// Pass-1 probe returning unified `(gate_up_dtype, down_dtype)` for MoE routed experts.
    pub fn probe_expert_dtypes(
        &self,
        layer_prefix: &str,
        layer: usize,
        moe_quant: MoeQuantMode,
    ) -> Result<(TensorDType, TensorDType), HfError> {
        match self {
            Self::Safetensors(l) => Ok(probe_expert_dtypes(l, layer_prefix, layer, moe_quant)),
            Self::Gguf(_, meta) => Ok((meta.gu_dtype, meta.dn_dtype)),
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

    /// Loads one dense linear projection into `PackedLinear::Q8` with input columns zero-padded to `pad_k`.
    pub fn load_linear_q8_padded_k(
        &self,
        prefix: &str,
        pad_k: usize,
    ) -> Result<PackedLinear, HfError> {
        match self {
            Self::Safetensors(l) => load_linear_q8_padded_k(l, prefix, pad_k),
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
                let eff_fb = if l.has(&format!("{q_prefix}.bias"))
                    || l.has(&format!("{k_prefix}.bias"))
                    || l.has(&format!("{v_prefix}.bias"))
                {
                    TensorDType::Q8_0
                } else {
                    fallback_dtype
                };
                load_fused_qkv(l, q_prefix, k_prefix, v_prefix, eff_fb, fp8_block)
            }
            Self::Gguf(g, meta) => load_gguf_fused_qkv(g, meta, q_prefix, k_prefix, v_prefix, None),
        }
    }

    /// Loads and fuses `(q_proj, k_proj, v_proj)` into `PackedLinear::Q8` with `K` zero-padded to `pad_k`.
    pub fn load_fused_qkv_q8_padded_k(
        &self,
        q_prefix: &str,
        k_prefix: &str,
        v_prefix: &str,
        pad_k: usize,
    ) -> Result<PackedLinear, HfError> {
        match self {
            Self::Safetensors(l) => {
                load_fused_qkv_q8_padded_k(l, q_prefix, k_prefix, v_prefix, pad_k)
            }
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
                    ])
                    .ok_or_else(|| {
                        HfError::MissingAsset(
                            "missing model.embed_tokens.weight in Safetensors checkpoint".into(),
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
                    } else {
                        "model.embed_tokens"
                    }
                } else {
                    "lm_head"
                };
                if let Some(pad_k) = pad_k_opt {
                    load_linear_q8_padded_k(l, prefix, pad_k)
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
        match self {
            Self::Safetensors(l) => load_moe_experts_layer(
                l,
                layer_prefix,
                layer,
                num_experts,
                moe_inter,
                hidden,
                moe_quant,
                fp8_block,
            ),
            Self::Gguf(g, _) => {
                stream_gguf_moe_experts_w4a16_g32_asym(g, layer, num_experts, moe_inter, hidden)
            }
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
}
