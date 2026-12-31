//! Dual-source HuggingFace `config.json` + Safetensors header architectural sniffer.
//!
//! Performs `< 5 ms` header-only structural probing to construct a validated [`ModelPlan`]
//! without hardcoded model-name allowlists.

use std::collections::{BTreeMap, BTreeSet};
use std::path::Path;

use serde_json::Value;
use xedeek_core::arch::{
    AttnWindow, ChannelMixerSpec, CoreDims, LayerPlan, ModelPlan, ModelQuantSpec, ResidualSpec,
    RopeSpec, ScheduleSpec, TensorNamingSpec, TokenMixerSpec,
};
use xedeek_core::{AttnGateType, MtpConfig, TensorDType, WeightQuant};

use super::manifest::{
    compute_hf_dir_fingerprint, parse_raw_hf_config, raw_fp8_block_size, raw_partial_rotary_dim,
    raw_rope_theta, raw_rope_yarn, raw_text, read_config_json, RawHfConfig,
};
use crate::safetensors::SafetensorsLoader;
use crate::HfError;

/// Lightweight tensor header descriptor used for offline and directory-level sniffing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SniffTensorMeta {
    /// Safetensors dtype tag (e.g. `"BF16"`, `"F16"`, `"F32"`, `"F8_E4M3"`, `"I32"`, `"U8"`).
    pub dtype: String,
    /// Tensor dimensions.
    pub shape: Vec<usize>,
}

impl SniffTensorMeta {
    /// Constructs a tensor descriptor from a dtype string and shape.
    #[must_use]
    pub fn new(dtype: impl Into<String>, shape: Vec<usize>) -> Self {
        Self {
            dtype: dtype.into(),
            shape,
        }
    }
}

/// Result of dual-source sniffing: a validated declarative [`ModelPlan`] and optional fingerprint.
#[derive(Debug, Clone, PartialEq)]
pub struct SniffedModel {
    /// Validated declarative model architecture plan.
    pub plan: ModelPlan,
    /// Deterministic 64-hex-char directory fingerprint (`None` for pure metadata sniffs).
    pub fingerprint: Option<String>,
}

/// Stateless dual-source architectural sniffer (`config.json` + Safetensors header signatures).
pub struct ModelSniffer;

impl ModelSniffer {
    /// Sniffs a local HuggingFace checkpoint directory in `< 5 ms` (header-only, zero weight reads).
    pub fn sniff_dir(hf_dir: &Path) -> Result<SniffedModel, HfError> {
        let cfg_json = read_config_json(hf_dir)?;
        let loader = SafetensorsLoader::open(hf_dir)?;
        let catalog = TensorCatalog::from_loader(&loader)?;
        let mut sniffed = sniff_from_catalog(&cfg_json, &catalog)?;
        sniffed.fingerprint = compute_hf_dir_fingerprint(hf_dir).ok();
        Ok(sniffed)
    }

    /// Pure offline metadata-level sniff from parsed `config.json` and Safetensors tensor headers.
    pub fn sniff_from_metadata(
        config_json: &Value,
        tensors: &BTreeMap<String, SniffTensorMeta>,
    ) -> Result<SniffedModel, HfError> {
        sniff_from_catalog(
            config_json,
            &TensorCatalog {
                tensors: tensors.clone(),
            },
        )
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ProbedQuant {
    PreQuant(TensorDType),
    Fp8Source,
    FpSource,
}

impl ProbedQuant {
    const fn resolve_dtype(self, fp_default: TensorDType) -> TensorDType {
        match self {
            Self::PreQuant(dt) => dt,
            Self::Fp8Source | Self::FpSource => fp_default,
        }
    }
}

struct TensorCatalog {
    tensors: BTreeMap<String, SniffTensorMeta>,
}

impl TensorCatalog {
    fn from_loader(loader: &SafetensorsLoader) -> Result<Self, HfError> {
        let mut tensors = BTreeMap::new();
        for name in loader.tensor_names() {
            let (_, _, info) = loader.tensor_info(&name)?;
            tensors.insert(name, SniffTensorMeta::new(info.dtype, info.shape));
        }
        Ok(Self { tensors })
    }

    fn get(&self, key: &str) -> Option<&SniffTensorMeta> {
        self.tensors.get(key)
    }

    fn has_key(&self, key: &str) -> bool {
        self.tensors.contains_key(key)
    }

    fn has_prefix(&self, prefix: &str) -> bool {
        self.tensors
            .range(prefix.to_owned()..)
            .next()
            .is_some_and(|(k, _)| k.starts_with(prefix))
    }

    fn has_linear(&self, base: &str) -> bool {
        self.has_key(base)
            || [".weight", ".qweight", ".weight_packed", "_blocks"]
                .iter()
                .any(|s| self.has_key(&format!("{base}{s}")))
    }

    fn discover_layer_prefix(&self) -> Result<(String, String), HfError> {
        let mut candidates = BTreeSet::new();
        for key in self.tensors.keys() {
            if key.starts_with("mtp.")
                || key.starts_with("model.visual.")
                || key.starts_with("visual.")
            {
                continue;
            }
            if let Some(pos) = key.find("layers.0.") {
                if pos == 0 || key.as_bytes()[pos - 1] == b'.' {
                    candidates.insert(key[..pos + "layers.".len()].to_owned());
                }
            }
        }
        let layer_prefix = candidates
            .into_iter()
            .min_by_key(|p| (p.len(), p.clone()))
            .ok_or_else(|| {
                HfError::InvalidInput(
                    "could not discover transformer layer prefix (`*.layers.0.*`) from tensors"
                        .into(),
                )
            })?;
        let root_prefix = layer_prefix
            .strip_suffix(".layers.")
            .or_else(|| layer_prefix.strip_suffix("layers."))
            .unwrap_or("")
            .to_owned();
        Ok((root_prefix, layer_prefix))
    }

    fn discover_layer_count(&self, layer_prefix: &str) -> u32 {
        let mut indices = BTreeSet::new();
        for (key, _) in self.tensors.range(layer_prefix.to_owned()..) {
            let Some(rest) = key.strip_prefix(layer_prefix) else {
                break;
            };
            if let Some(idx) = rest
                .split_once('.')
                .and_then(|(n, _)| n.parse::<u32>().ok())
            {
                indices.insert(idx);
            }
        }
        indices.len() as u32
    }

    fn discover_top_level_keys(
        &self,
        root_prefix: &str,
    ) -> (Option<String>, Option<String>, String) {
        let dot = if root_prefix.is_empty() {
            String::new()
        } else {
            format!("{root_prefix}.")
        };
        let embed_key = [
            format!("{dot}embed_tokens.weight"),
            format!("{dot}embeddings.weight"),
            format!("{dot}embed.weight"),
            "model.embed_tokens.weight".to_owned(),
            "embed_tokens.weight".to_owned(),
        ]
        .into_iter()
        .find(|k| self.has_key(k));
        let lm_head_key = [
            "lm_head".to_owned(),
            format!("{dot}lm_head"),
            format!("{dot}unembed"),
            "unembed".to_owned(),
        ]
        .into_iter()
        .find(|b| self.has_linear(b))
        .map(|b| {
            let w = format!("{b}.weight");
            if self.has_key(&w) {
                w
            } else {
                b
            }
        });
        let final_norm_key = [
            format!("{dot}norm.weight"),
            format!("{dot}norm_f.weight"),
            format!("{dot}final_layernorm.weight"),
            "model.norm.weight".to_owned(),
            "norm.weight".to_owned(),
        ]
        .into_iter()
        .find(|k| self.has_key(k))
        .unwrap_or_else(|| format!("{dot}norm.weight"));
        (embed_key, lm_head_key, final_norm_key)
    }

    fn probe_quant(&self, base: &str) -> Option<ProbedQuant> {
        let ws = format!("{base}.weight_scale");
        if (self.has_key(&format!("{base}.weight_scale_2"))
            || self.has_key(&format!("{base}.weight_global_scale")))
            && self.has_key(&ws)
        {
            return Some(ProbedQuant::PreQuant(TensorDType::Nvfp4G16));
        }
        if self.has_key(&format!("{base}_blocks")) && self.has_key(&format!("{base}_scales")) {
            return Some(ProbedQuant::PreQuant(TensorDType::Mxfp4G32));
        }
        if let (Some(qw), Some(sc)) = (
            self.get(&format!("{base}.qweight")),
            self.get(&format!("{base}.scales")),
        ) {
            return Some(ProbedQuant::PreQuant(classify_qweight_dtype(qw, sc)));
        }
        if self.has_key(&format!("{base}.weight_packed")) && self.has_key(&ws) {
            return Some(ProbedQuant::PreQuant(TensorDType::W4A16G128));
        }
        let info = self
            .get(&format!("{base}.weight"))
            .or_else(|| self.get(base))?;
        if info.dtype == "F8_E4M3" {
            if let Some(sc) = self.get(&ws) {
                if sc.dtype == "U8" {
                    return Some(ProbedQuant::PreQuant(TensorDType::Mxfp8G32));
                }
                if info.shape.len() == 2
                    && info.shape[0] > 0
                    && info.shape[1] > 0
                    && info.shape[0].is_multiple_of(16)
                    && info.shape[1].is_multiple_of(32)
                    && matches!(sc.dtype.as_str(), "F32" | "BF16" | "F16")
                    && (matches!(sc.shape.as_slice(), [] | [1] | [1, 1])
                        || sc.shape.as_slice() == [info.shape[0]]
                        || sc.shape.as_slice() == [info.shape[0], 1])
                {
                    return Some(ProbedQuant::PreQuant(TensorDType::Fp8E4M3));
                }
            }
            return Some(ProbedQuant::Fp8Source);
        }
        if self.has_key(&format!("{base}.weight_scale_inv")) {
            return Some(ProbedQuant::Fp8Source);
        }
        if matches!(info.dtype.as_str(), "BF16" | "F16" | "F32") {
            return Some(ProbedQuant::FpSource);
        }
        (info.dtype == "I8" && self.has_key(&ws))
            .then_some(ProbedQuant::PreQuant(TensorDType::Q8_0))
    }

    fn linear_dims(&self, base: &str) -> Option<(u32, u32)> {
        if self.has_key(&format!("{base}.weight_scale_2")) {
            let w = self.get(&format!("{base}.weight"))?;
            return (w.shape.len() == 2).then_some((w.shape[0] as u32, (w.shape[1] * 2) as u32));
        }
        if self.has_key(&format!("{base}.weight_global_scale")) {
            let w = self.get(&format!("{base}.weight_packed"))?;
            return (w.shape.len() == 2).then_some((w.shape[0] as u32, (w.shape[1] * 2) as u32));
        }
        if let Some(wp) = self.get(&format!("{base}.weight_packed")) {
            if wp.shape.len() == 2 {
                return Some((wp.shape[0] as u32, (wp.shape[1] * 8) as u32));
            }
        }
        if let (Some(qw), Some(sc)) = (
            self.get(&format!("{base}.qweight")),
            self.get(&format!("{base}.scales")),
        ) {
            if qw.shape.len() == 2 && sc.shape.len() == 2 {
                if classify_qweight_dtype(qw, sc) == TensorDType::W3A16G64 {
                    return Some((qw.shape[1] as u32, ((qw.shape[0] / 3) * 32) as u32));
                }
                if qw.shape[1] == sc.shape[1] {
                    return Some((qw.shape[1] as u32, (qw.shape[0] * 8) as u32));
                }
                if qw.shape[0] == sc.shape[0] {
                    return Some((qw.shape[0] as u32, (qw.shape[1] * 8) as u32));
                }
            }
        }
        let w = self
            .get(&format!("{base}.weight"))
            .or_else(|| self.get(base))?;
        (w.shape.len() == 2).then_some((w.shape[0] as u32, w.shape[1] as u32))
    }
}

fn classify_qweight_dtype(qw: &SniffTensorMeta, sc: &SniffTensorMeta) -> TensorDType {
    if !qw.shape.is_empty() && !sc.shape.is_empty() && qw.shape[0].is_multiple_of(3) {
        let k_w3 = (qw.shape[0] / 3) * 32;
        if k_w3 > 0 && k_w3.is_multiple_of(64) && sc.shape[0] == k_w3 / 64 {
            return TensorDType::W3A16G64;
        }
    }
    TensorDType::W4A16G128
}

fn sniff_from_catalog(
    config_json: &Value,
    catalog: &TensorCatalog,
) -> Result<SniffedModel, HfError> {
    let raw = parse_raw_hf_config(config_json)?;
    let tcfg = raw_text(&raw);
    let (root_prefix, layer_prefix) = catalog.discover_layer_prefix()?;
    let discovered_layers = catalog.discover_layer_count(&layer_prefix);
    let num_layers = if discovered_layers > 0 {
        discovered_layers
    } else {
        tcfg.num_hidden_layers.ok_or_else(|| {
            HfError::InvalidInput("could not infer layer count from tensors or config.json".into())
        })?
    };

    let (embed_key_opt, lm_head_key, final_norm_key) =
        catalog.discover_top_level_keys(&root_prefix);
    let embed_dims = embed_key_opt
        .as_deref()
        .and_then(|k| catalog.get(k))
        .filter(|m| m.shape.len() == 2)
        .map(|m| (m.shape[0] as u32, m.shape[1] as u32));
    let hidden_size = embed_dims
        .map(|(_, h)| h)
        .or(tcfg.hidden_size)
        .ok_or_else(|| HfError::InvalidInput("could not infer hidden_size".into()))?;
    let vocab_size = embed_dims
        .map(|(v, _)| v)
        .or(tcfg.vocab_size)
        .ok_or_else(|| HfError::InvalidInput("could not infer vocab_size".into()))?;
    let active_vocab_size = tcfg
        .draft_vocab_size
        .or(tcfg.unpadded_vocab_size)
        .filter(|&v| v > 0 && v <= vocab_size)
        .unwrap_or(vocab_size);
    let tie_word_embeddings = lm_head_key.is_none() || tcfg.tie_word_embeddings.unwrap_or(false);

    let mut layers = Vec::with_capacity(num_layers as usize);
    for l in 0..num_layers {
        let lp = format!("{layer_prefix}{l}.");
        layers.push(LayerPlan {
            layer_idx: l,
            token_mixer: probe_token_mixer(catalog, &lp, l, tcfg, hidden_size)?,
            channel_mixer: probe_channel_mixer(catalog, &lp, tcfg, hidden_size)?,
        });
    }

    let tensor_map = TensorNamingSpec {
        layer_prefix: layer_prefix.clone(),
        embed_key: embed_key_opt.unwrap_or_else(|| {
            if root_prefix.is_empty() {
                "embed_tokens.weight".to_owned()
            } else {
                format!("{root_prefix}.embed_tokens.weight")
            }
        }),
        lm_head_key: (!tie_word_embeddings).then_some(lm_head_key).flatten(),
        final_norm_key,
    };
    let ple_layers = (0..num_layers)
        .filter(|&l| {
            catalog.has_linear(&format!("{layer_prefix}{l}.ple.key_proj"))
                || catalog.has_prefix(&format!(
                    "{layer_prefix}{l}.ple.ple_embedding.ngram_embedding.shard_"
                ))
        })
        .collect();

    let plan = ModelPlan {
        dims: CoreDims {
            hidden_size,
            vocab_size,
            active_vocab_size,
            max_position_embeddings: tcfg
                .max_position_embeddings
                .or(tcfg.model_max_length)
                .unwrap_or(40_960),
            rms_norm_eps: tcfg.rms_norm_eps.unwrap_or(1e-6) as f32,
            tie_word_embeddings,
            norm_add_one: layers
                .iter()
                .any(|l| matches!(l.token_mixer, TokenMixerSpec::Gdn { .. })),
        },
        rope: probe_rope(tcfg, &layers),
        residual: probe_residual(catalog, &layer_prefix, &root_prefix, num_layers, tcfg),
        schedule: probe_schedule(tcfg, &raw),
        ple_layers,
        sconv_taps: tcfg.sconv_kernel_size.unwrap_or(0),
        mtp: MtpConfig::default(),
        logit_softcap: tcfg.final_logit_softcapping.filter(|&v| v > 0.0),
        quant: probe_model_quant(
            catalog,
            &layer_prefix,
            tensor_map.lm_head_key.as_deref(),
            &raw,
            &layers,
        ),
        layers,
        tensor_map,
    };
    plan.validate()?;
    Ok(SniffedModel {
        plan,
        fingerprint: None,
    })
}

fn probe_gdn_mixer(
    catalog: &TensorCatalog,
    lp: &str,
    tcfg: &RawHfConfig,
) -> Option<TokenMixerSpec> {
    let gdn_qkvz = format!("{lp}linear_attn.in_proj_qkvz");
    let gdn_conv = format!("{lp}linear_attn.conv1d.weight");
    let gdn_out = format!("{lp}linear_attn.out_proj");
    if !(catalog.has_linear(&format!("{lp}linear_attn.in_proj_qkv"))
        || catalog.has_linear(&gdn_qkvz)
        || catalog.has_key(&gdn_conv)
        || catalog.has_linear(&gdn_out))
    {
        return None;
    }
    let head_dim = tcfg
        .linear_key_head_dim
        .or(tcfg.linear_value_head_dim)
        .unwrap_or(128);
    let n_v_heads = tcfg.linear_num_value_heads.unwrap_or_else(|| {
        catalog
            .linear_dims(&gdn_out)
            .map_or(32, |(_, in_f)| (in_f / head_dim.max(1)).max(1))
    });
    let has_z =
        catalog.has_linear(&format!("{lp}linear_attn.in_proj_z")) || catalog.has_linear(&gdn_qkvz);
    Some(TokenMixerSpec::Gdn {
        n_k_heads: tcfg.linear_num_key_heads.unwrap_or(n_v_heads),
        n_v_heads,
        head_dim,
        conv_k: catalog
            .get(&gdn_conv)
            .and_then(|i| i.shape.last().copied())
            .map(|v| v as u32)
            .or(tcfg.linear_conv_kernel_dim)
            .unwrap_or(4),
        gate_type: if has_z {
            super::resolve_gdn_gate_type(tcfg.model_type.as_deref(), tcfg)
        } else {
            AttnGateType::None
        },
    })
}

fn probe_mla_mixer(
    catalog: &TensorCatalog,
    lp: &str,
    tcfg: &RawHfConfig,
) -> Result<Option<TokenMixerSpec>, HfError> {
    let mla_qa = format!("{lp}self_attn.q_a_proj");
    if !(catalog.has_linear(&mla_qa)
        || catalog.has_linear(&format!("{lp}self_attn.kv_a_proj_with_mqa"))
        || catalog.has_linear(&format!("{lp}self_attn.kv_b_proj")))
    {
        return Ok(None);
    }
    let n_heads = tcfg.num_attention_heads.ok_or_else(|| {
        HfError::InvalidInput("MLA layer missing num_attention_heads in config.json".into())
    })?;
    let q_lora_rank = catalog
        .linear_dims(&mla_qa)
        .map(|(o, _)| o)
        .or(tcfg.q_lora_rank)
        .ok_or_else(|| HfError::InvalidInput("MLA layer missing q_lora_rank".into()))?;
    let kv_lora_rank = catalog
        .get(&format!("{lp}self_attn.kv_a_layernorm.weight"))
        .and_then(|i| i.shape.first().copied())
        .map(|v| v as u32)
        .or(tcfg.kv_lora_rank)
        .unwrap_or(512);
    Ok(Some(TokenMixerSpec::Mla {
        n_heads,
        q_lora_rank,
        kv_lora_rank,
        qk_nope_head_dim: tcfg.qk_nope_head_dim.unwrap_or(128),
        qk_rope_head_dim: tcfg.qk_rope_head_dim.unwrap_or(64),
        v_head_dim: tcfg.v_head_dim.unwrap_or(128),
    }))
}

fn probe_token_mixer(
    catalog: &TensorCatalog,
    lp: &str,
    layer_idx: u32,
    tcfg: &RawHfConfig,
    hidden_size: u32,
) -> Result<TokenMixerSpec, HfError> {
    if let Some(gdn) = probe_gdn_mixer(catalog, lp, tcfg) {
        return Ok(gdn);
    }
    if let Some(mla) = probe_mla_mixer(catalog, lp, tcfg)? {
        return Ok(mla);
    }

    let (q_base, k_base, o_base) = (
        format!("{lp}self_attn.q_proj"),
        format!("{lp}self_attn.k_proj"),
        format!("{lp}self_attn.o_proj"),
    );
    if !catalog.has_linear(&q_base) && !catalog.has_linear(&o_base) {
        return Err(HfError::InvalidInput(format!(
            "layer {layer_idx} has no recognized token mixer (GQA, GDN, or MLA)"
        )));
    }
    let n_heads = tcfg.num_attention_heads.unwrap_or(hidden_size / 128);
    let head_dim = tcfg.head_dim.unwrap_or_else(|| {
        catalog
            .linear_dims(&o_base)
            .map_or(128, |(_, in_f)| (in_f / n_heads.max(1)).max(1))
    });
    let n_kv_heads = tcfg.num_key_value_heads.unwrap_or_else(|| {
        catalog
            .linear_dims(&k_base)
            .map_or(n_heads, |(o, _)| (o / head_dim.max(1)).max(1))
    });
    let output_gate = if catalog.linear_dims(&q_base).map(|(o, _)| o)
        == Some(n_heads.saturating_mul(head_dim).saturating_mul(2))
    {
        if tcfg.hc_count.is_some()
            || tcfg.num_experts.unwrap_or(0) > 0
            || tcfg.n_routed_experts.unwrap_or(0) > 0
            || tcfg.use_gated_attention == Some(true)
        {
            AttnGateType::Sigmoid
        } else {
            AttnGateType::Swish
        }
    } else {
        AttnGateType::None
    };

    Ok(TokenMixerSpec::Gqa {
        n_heads,
        n_kv_heads,
        head_dim,
        qk_norm: catalog.has_key(&format!("{lp}self_attn.q_norm.weight"))
            && catalog.has_key(&format!("{lp}self_attn.k_norm.weight")),
        attn_bias: catalog.has_key(&format!("{lp}self_attn.q_proj.bias"))
            || tcfg.attention_bias.unwrap_or(false)
            || tcfg.qkv_bias.unwrap_or(false),
        has_o_bias: catalog.has_key(&format!("{lp}self_attn.o_proj.bias"))
            || tcfg.attention_bias.unwrap_or(false),
        output_gate,
        interleaved_q_gate: output_gate != AttnGateType::None,
        window: probe_attn_window(layer_idx, tcfg),
        sinks: catalog.has_key(&format!("{lp}self_attn.sinks")),
        qsa_indexer: catalog.has_linear(&format!("{lp}self_attn.indexer.index_qk_proj")),
        kv_source_layer: None,
    })
}

fn probe_attn_window(layer_idx: u32, tcfg: &RawHfConfig) -> AttnWindow {
    let swa = tcfg.sliding_window.unwrap_or(0);
    if swa == 0 {
        return AttnWindow::Full;
    }
    if let Some(val) = tcfg
        .layer_types
        .as_deref()
        .and_then(|t| t.get(layer_idx as usize))
        .and_then(Value::as_str)
    {
        return if val.contains("sliding") {
            AttnWindow::Sliding(swa)
        } else {
            AttnWindow::Full
        };
    }
    if let Some(stride) = tcfg.global_attn_stride.filter(|&s| s > 1) {
        return if (layer_idx + 1).is_multiple_of(stride) {
            AttnWindow::Full
        } else {
            AttnWindow::Sliding(swa)
        };
    }
    if tcfg.use_sliding_window.unwrap_or(false) {
        AttnWindow::Sliding(swa)
    } else {
        AttnWindow::Full
    }
}

fn probe_shared_inter(
    catalog: &TensorCatalog,
    lp: &str,
    tcfg: &RawHfConfig,
    moe_inter: u32,
) -> u32 {
    catalog
        .linear_dims(&format!("{lp}mlp.shared_experts.down_proj"))
        .map(|(_, i)| i)
        .or_else(|| {
            catalog
                .linear_dims(&format!("{lp}mlp.shared_experts.gate_proj"))
                .map(|(o, _)| o)
        })
        .or(tcfg.shared_expert_intermediate_size)
        .or_else(|| {
            tcfg.n_shared_experts
                .filter(|&n| n > 0)
                .map(|n| moe_inter.saturating_mul(n))
        })
        .unwrap_or(0)
}

fn probe_channel_mixer(
    catalog: &TensorCatalog,
    lp: &str,
    tcfg: &RawHfConfig,
    hidden_size: u32,
) -> Result<ChannelMixerSpec, HfError> {
    let router_base = [format!("{lp}mlp.gate"), format!("{lp}mlp.router")]
        .into_iter()
        .find(|b| catalog.has_linear(b));
    let expert_pair = [
        (
            format!("{lp}mlp.experts.gate_up_proj"),
            format!("{lp}mlp.experts.down_proj"),
            false,
        ),
        (
            format!("{lp}mlp.experts.0.gate_proj"),
            format!("{lp}mlp.experts.0.down_proj"),
            true,
        ),
        (
            format!("{lp}mlp.experts.w13_weight"),
            format!("{lp}mlp.experts.w2_weight"),
            false,
        ),
    ]
    .into_iter()
    .find(|(gu, _, _)| catalog.has_linear(gu));

    if let (Some(router_base), Some((gu_base, dn_base, is_split))) = (router_base, expert_pair) {
        let num_experts = tcfg
            .num_experts
            .or(tcfg.n_routed_experts)
            .or(tcfg.num_local_experts)
            .or_else(|| catalog.linear_dims(&router_base).map(|(o, _)| o))
            .ok_or_else(|| HfError::InvalidInput("MoE layer missing num_experts".into()))?;
        let moe_intermediate_size = tcfg
            .moe_intermediate_size
            .or_else(|| {
                if is_split {
                    catalog.linear_dims(&dn_base).map(|(_, i)| i)
                } else {
                    catalog
                        .get(&dn_base)
                        .and_then(|i| i.shape.last().copied())
                        .map(|v| v as u32)
                }
            })
            .or(tcfg.intermediate_size)
            .unwrap_or(hidden_size);
        let gu_dtype = catalog
            .probe_quant(&gu_base)
            .map_or(TensorDType::W4A16G128, |q| {
                q.resolve_dtype(TensorDType::W4A16G128)
            });
        let dn_dtype = catalog
            .probe_quant(&dn_base)
            .map_or(gu_dtype, |q| q.resolve_dtype(TensorDType::W4A16G128));
        let n_group = tcfg.n_group.unwrap_or(1).max(1);
        let shared_inter = probe_shared_inter(catalog, lp, tcfg, moe_intermediate_size);
        return Ok(ChannelMixerSpec::SparseMoe {
            num_experts,
            top_k: super::manifest::raw_top_k(tcfg)
                .unwrap_or(2)
                .min(num_experts),
            moe_intermediate_size,
            gu_dtype,
            dn_dtype,
            norm_topk_prob: tcfg.norm_topk_prob.unwrap_or(true),
            route_scale: tcfg.route_scale.unwrap_or(1.0),
            router_use_sigmoid: catalog.has_key(&format!("{lp}mlp.gate.e_score_correction_bias"))
                || tcfg
                    .router_use_sigmoid
                    .is_some_and(super::manifest::BoolOrU32::as_bool),
            n_group,
            topk_group: tcfg.topk_group.unwrap_or(1).clamp(1, n_group),
            routed_scaling_factor: tcfg.routed_scaling_factor.unwrap_or(1.0),
            shared_inter,
            swiglu_gate_cap: tcfg.mlp_gate_softcap.unwrap_or(0.0),
            swiglu_up_cap: tcfg.mlp_up_softcap.unwrap_or(0.0),
            tied_expert_layer: None,
        });
    }

    let intermediate_size = catalog
        .linear_dims(&format!("{lp}mlp.down_proj"))
        .map(|(_, i)| i)
        .or_else(|| {
            catalog
                .linear_dims(&format!("{lp}mlp.gate_proj"))
                .map(|(o, _)| o)
        })
        .or_else(|| {
            catalog
                .linear_dims(&format!("{lp}mlp.up_proj"))
                .map(|(o, _)| o)
        })
        .or(tcfg.intermediate_size)
        .ok_or_else(|| HfError::InvalidInput("DenseMlp layer missing intermediate_size".into()))?;
    Ok(ChannelMixerSpec::DenseMlp {
        intermediate_size,
        bias: catalog.has_key(&format!("{lp}mlp.down_proj.bias"))
            || catalog.has_key(&format!("{lp}mlp.gate_proj.bias"))
            || tcfg.mlp_bias.unwrap_or(false),
    })
}

fn probe_residual(
    catalog: &TensorCatalog,
    layer_prefix: &str,
    root_prefix: &str,
    num_layers: u32,
    tcfg: &RawHfConfig,
) -> ResidualSpec {
    for l in 0..num_layers {
        let dhc_down = format!("{layer_prefix}{l}.attn_hyper_connection.input_mix_weight_down");
        if catalog.has_linear(&dhc_down) {
            let final_prefix = if root_prefix.is_empty() {
                "hyper_connection_mixer.".to_owned()
            } else {
                format!("{root_prefix}.hyper_connection_mixer.")
            };
            return ResidualSpec::DynamicHc {
                streams: tcfg.hc_count.unwrap_or(4),
                lowrank: catalog
                    .linear_dims(&dhc_down)
                    .map(|(o, _)| o)
                    .or(tcfg.hc_lowrank)
                    .unwrap_or(64),
                has_final_mixer: catalog.has_prefix(&final_prefix),
            };
        }
    }
    if (0..num_layers).any(|l| catalog.has_prefix(&format!("{layer_prefix}{l}.attn_res_proj")))
        || tcfg.n_layers_per_attn_res_block.is_some_and(|b| b > 0)
    {
        return ResidualSpec::AttnRes {
            block_size: tcfg.n_layers_per_attn_res_block.unwrap_or(2).max(1),
        };
    }
    ResidualSpec::Standard
}

fn probe_schedule(tcfg: &RawHfConfig, raw: &RawHfConfig) -> ScheduleSpec {
    let lc = tcfg.loop_config.as_ref().or(raw.loop_config.as_ref());
    let repeats = lc
        .and_then(|c| c.loop_repeats)
        .or(tcfg.loop_repeats)
        .unwrap_or(1);
    let start = lc
        .and_then(|c| c.loop_start_layer)
        .or(tcfg.loop_start_layer);
    let end = lc.and_then(|c| c.loop_end_layer).or(tcfg.loop_end_layer);
    if let (true, Some(start), Some(end)) = (repeats > 1, start, end) {
        ScheduleSpec::Looped {
            start,
            end,
            repeats,
        }
    } else {
        ScheduleSpec::Linear
    }
}

fn probe_rope(tcfg: &RawHfConfig, layers: &[LayerPlan]) -> RopeSpec {
    let gqa_hd = layers.iter().find_map(|l| match l.token_mixer {
        TokenMixerSpec::Gqa { head_dim, .. } => Some(head_dim),
        _ => None,
    });
    let has_partial = tcfg.partial_rotary_factor.is_some()
        || tcfg
            .rope_parameters
            .as_ref()
            .is_some_and(|rp| rp.partial_rotary_factor.is_some());
    RopeSpec {
        theta: raw_rope_theta(tcfg, None, 1_000_000.0),
        partial_rotary_dim: if has_partial {
            raw_partial_rotary_dim(tcfg, gqa_hd.unwrap_or(128))
        } else {
            0
        },
        interleave: tcfg.rope_interleave.unwrap_or(false)
            || tcfg
                .rope_parameters
                .as_ref()
                .and_then(|rp| rp.rope_interleave)
                .unwrap_or(false),
        yarn: raw_rope_yarn(tcfg, true, 1.0, true),
        llama3: None,
        freqs: None,
        mrope: tcfg
            .rope_scaling
            .as_ref()
            .or(tcfg.rope_parameters.as_ref())
            .and_then(|r| r.rope_type.as_deref())
            .is_some_and(|s| s.eq_ignore_ascii_case("mrope")),
        mrope_section: tcfg
            .rope_scaling
            .as_ref()
            .and_then(|r| r.mrope_section)
            .or_else(|| tcfg.rope_parameters.as_ref().and_then(|r| r.mrope_section))
            .unwrap_or([11, 11, 10]),
        mrope_interleaved: tcfg
            .rope_scaling
            .as_ref()
            .and_then(|r| r.mrope_interleaved)
            .or_else(|| {
                tcfg.rope_parameters
                    .as_ref()
                    .and_then(|r| r.mrope_interleaved)
            })
            .unwrap_or(true),
    }
}

fn probe_model_quant(
    catalog: &TensorCatalog,
    layer_prefix: &str,
    lm_head_key: Option<&str>,
    raw: &RawHfConfig,
    layers: &[LayerPlan],
) -> ModelQuantSpec {
    let lp0 = format!("{layer_prefix}0.");
    let linear_probe = [
        "self_attn.o_proj",
        "linear_attn.out_proj",
        "self_attn.q_proj",
        "self_attn.q_a_proj",
    ]
    .into_iter()
    .find_map(|s| catalog.probe_quant(&format!("{lp0}{s}")));
    let prequant = matches!(linear_probe, Some(ProbedQuant::PreQuant(_)))
        || layers.iter().any(|l| {
            matches!(
                l.channel_mixer,
                ChannelMixerSpec::SparseMoe {
                    gu_dtype: TensorDType::Mxfp4G32 | TensorDType::Nvfp4G16 | TensorDType::W3A16G64,
                    ..
                }
            )
        });
    ModelQuantSpec {
        prequant,
        fp8_block_size: (linear_probe == Some(ProbedQuant::Fp8Source))
            .then(|| raw_fp8_block_size(raw).0 as u32),
        lm_head: lm_head_key
            .map(|k| k.strip_suffix(".weight").unwrap_or(k))
            .and_then(|b| catalog.probe_quant(b))
            .map_or(TensorDType::Q8_0, |q| q.resolve_dtype(TensorDType::Q8_0)),
        default_linear: match linear_probe {
            Some(ProbedQuant::PreQuant(TensorDType::Nvfp4G16)) => WeightQuant::Nvfp4G16,
            Some(ProbedQuant::PreQuant(TensorDType::Mxfp8G32)) => WeightQuant::Mxfp8G32,
            Some(ProbedQuant::PreQuant(TensorDType::Fp8E4M3)) => WeightQuant::Fp8E4M3,
            Some(ProbedQuant::PreQuant(TensorDType::Q8_0)) => WeightQuant::Q8G128,
            _ => WeightQuant::W4A16G128,
        },
    }
}
