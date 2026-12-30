//! Hardware-independent FP32 CPU reference [`CausalTarget`] and miniature synthetic
//! HuggingFace Safetensors fixture generator for offline engine verification.
//!
//! Exercises the real `xedeek-model-io` inspection/Safetensors loader, [`crate::ManagedCausalEngine`],
//! `SlotPool`, prefix-cache restore/checkpoint flow, and `spec_driver` verification
//! without requiring a physical Intel Arc GPU.

use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::Path;
use std::time::Instant;

use half::f16;
use xedeek_core::ModelConfig;
use xedeek_model_io::{
    inspect_hf_dir, write_safetensors, SafetensorsLoader, SafetensorsOutputTensor,
};
use xedeek_runtime::api::GenerateRequest;
use xedeek_runtime::sampler::DraftDist;
use xedeek_runtime::telemetry::ModelRuntimeInfo;

use crate::causal_target::{
    argmax_tie_smallest, CausalTarget, CustomSpecOutput, PrefixRestore, SpeculativeStats,
    MAX_VERIFY_M,
};
use crate::kv::nvme_cache::NvmeStateCache;
use crate::kv::{build_checkpoints, KV_PAGE_TOKENS};
use crate::lm_head::LM_VERIFY_TOPK;
use crate::policy::PromptLookupIndex;
use crate::spec_driver::{
    initial_recent, ms_since, new_sampler, record_draft_round_stats, verify_round, SpecIndexes,
};
use crate::EngineError;

/// Miniature dense Qwen3-style configuration for synthetic offline Safetensors fixtures
/// satisfying [`ModelConfig::validate`] (`hidden_size`, `q_dim`, and `kv_dim` multiples of `128`).
#[derive(Debug, Clone)]
pub struct TinyRefConfig {
    /// Hidden dimension (`H`, default `128`).
    pub hidden_size: usize,
    /// Number of Transformer layers (`L`, default `2`).
    pub num_hidden_layers: usize,
    /// Vocabulary size (`V`, default `256`).
    pub vocab_size: usize,
    /// Number of query attention heads (default `4`).
    pub num_attention_heads: usize,
    /// Number of key/value heads (default `2`).
    pub num_key_value_heads: usize,
    /// Per-head dimension (default `64`).
    pub head_dim: usize,
    /// SwiGLU MLP intermediate dimension (default `256`).
    pub intermediate_size: usize,
    /// Maximum sequence length in tokens (default `512`).
    pub max_position_embeddings: usize,
    /// RMSNorm epsilon (default `1e-6`).
    pub rms_norm_eps: f32,
    /// RoPE base theta (default `10_000.0`).
    pub rope_theta: f32,
    /// Whether `lm_head.weight` is tied to `model.embed_tokens.weight`.
    pub tie_word_embeddings: bool,
    /// Emit `F16` Safetensors payloads instead of `F32`.
    pub f16_weights: bool,
}

impl Default for TinyRefConfig {
    fn default() -> Self {
        Self {
            hidden_size: 128,
            num_hidden_layers: 2,
            vocab_size: 256,
            num_attention_heads: 4,
            num_key_value_heads: 2,
            head_dim: 64,
            intermediate_size: 256,
            max_position_embeddings: 512,
            rms_norm_eps: 1e-6,
            rope_theta: 10_000.0,
            tie_word_embeddings: false,
            f16_weights: false,
        }
    }
}

/// Speculative drafting mode for [`CpuRefCausalTarget`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CpuRefSpecMode {
    /// Disable target-owned speculative decoding (pure prefill + decode).
    #[default]
    Disabled,
    /// Draft `draft_k` (`1..=7`) tokens per round using prompt lookup plus an internal
    /// shadow lookahead, optionally corrupting a draft token at `corrupt_pos` every
    /// `corrupt_period` rounds (`0` disables corruption) to force mid-burst KV rollback.
    ShadowDrafter {
        /// Number of draft tokens proposed per round (`1..=7`).
        draft_k: usize,
        /// Period (in verify rounds) at which one draft token is intentionally perturbed (`0` = never).
        corrupt_period: usize,
        /// Zero-based draft slot index (`0..draft_k`) to perturb on corrupted rounds.
        corrupt_slot: usize,
    },
}

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_weight(&mut self, scale: f32) -> f32 {
        let u = ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32);
        (u * 2.0 - 1.0) * scale
    }
}

fn format_synthetic_config_json(cfg: &TinyRefConfig) -> String {
    format!(
        concat!(
            "{{\n",
            "  \"architectures\": [\"Qwen3ForCausalLM\"],\n",
            "  \"model_type\": \"qwen3\",\n",
            "  \"hidden_size\": {},\n",
            "  \"num_hidden_layers\": {},\n",
            "  \"vocab_size\": {},\n",
            "  \"num_attention_heads\": {},\n",
            "  \"num_key_value_heads\": {},\n",
            "  \"head_dim\": {},\n",
            "  \"intermediate_size\": {},\n",
            "  \"max_position_embeddings\": {},\n",
            "  \"rms_norm_eps\": {},\n",
            "  \"rope_theta\": {},\n",
            "  \"tie_word_embeddings\": {}\n",
            "}}\n"
        ),
        cfg.hidden_size,
        cfg.num_hidden_layers,
        cfg.vocab_size,
        cfg.num_attention_heads,
        cfg.num_key_value_heads,
        cfg.head_dim,
        cfg.intermediate_size,
        cfg.max_position_embeddings,
        cfg.rms_norm_eps,
        cfg.rope_theta,
        cfg.tie_word_embeddings,
    )
}

/// Writes a self-contained miniature HuggingFace checkpoint (`config.json` + `model.safetensors`)
/// readable by [`xedeek_model_io::inspect_hf_dir`] and [`CpuRefCausalTarget::from_hf_dir`].
pub fn write_synthetic_hf_dir(
    dir: &Path,
    cfg: &TinyRefConfig,
    seed: u64,
) -> Result<(), EngineError> {
    fs::create_dir_all(dir)?;
    fs::write(dir.join("config.json"), format_synthetic_config_json(cfg))?;

    let mut builder = FixtureBuilder {
        rng: SplitMix64(seed),
        f16_weights: cfg.f16_weights,
        storage: Vec::new(),
    };
    let dtype_tag = if cfg.f16_weights { "F16" } else { "F32" };

    let h = cfg.hidden_size;
    let q_dim = cfg.num_attention_heads * cfg.head_dim;
    let kv_dim = cfg.num_key_value_heads * cfg.head_dim;
    let inter = cfg.intermediate_size;
    let inv_sqrt_h = 1.0 / (h as f32).sqrt();
    let inv_sqrt_inter = 1.0 / (inter as f32).sqrt();

    builder.push_matrix("model.embed_tokens.weight", cfg.vocab_size, h, 0.25);
    for l in 0..cfg.num_hidden_layers {
        let p = format!("model.layers.{l}");
        builder.push_norm(&format!("{p}.input_layernorm.weight"), h);
        builder.push_matrix(
            &format!("{p}.self_attn.q_proj.weight"),
            q_dim,
            h,
            inv_sqrt_h,
        );
        builder.push_matrix(
            &format!("{p}.self_attn.k_proj.weight"),
            kv_dim,
            h,
            inv_sqrt_h,
        );
        builder.push_matrix(
            &format!("{p}.self_attn.v_proj.weight"),
            kv_dim,
            h,
            inv_sqrt_h,
        );
        builder.push_matrix(
            &format!("{p}.self_attn.o_proj.weight"),
            h,
            q_dim,
            inv_sqrt_h,
        );
        builder.push_norm(&format!("{p}.self_attn.q_norm.weight"), cfg.head_dim);
        builder.push_norm(&format!("{p}.self_attn.k_norm.weight"), cfg.head_dim);
        builder.push_norm(&format!("{p}.post_attention_layernorm.weight"), h);
        builder.push_matrix(&format!("{p}.mlp.gate_proj.weight"), inter, h, inv_sqrt_h);
        builder.push_matrix(&format!("{p}.mlp.up_proj.weight"), inter, h, inv_sqrt_h);
        builder.push_matrix(
            &format!("{p}.mlp.down_proj.weight"),
            h,
            inter,
            inv_sqrt_inter,
        );
    }
    builder.push_norm("model.norm.weight", h);
    if !cfg.tie_word_embeddings {
        builder.push_matrix("lm_head.weight", cfg.vocab_size, h, inv_sqrt_h);
    }

    let mut tensors: BTreeMap<String, SafetensorsOutputTensor<'_>> = BTreeMap::new();
    for (name, shape, bytes) in &builder.storage {
        tensors.insert(
            name.clone(),
            SafetensorsOutputTensor {
                dtype: dtype_tag,
                shape: shape.clone(),
                data: bytes.as_slice(),
            },
        );
    }
    write_safetensors(dir.join("model.safetensors"), &tensors, None)?;
    Ok(())
}

struct FixtureBuilder {
    rng: SplitMix64,
    f16_weights: bool,
    storage: Vec<(String, Vec<usize>, Vec<u8>)>,
}

impl FixtureBuilder {
    fn push_matrix(&mut self, name: &str, rows: usize, cols: usize, scale: f32) {
        let bytes = encode_tensor(&mut self.rng, rows * cols, scale, false, self.f16_weights);
        self.storage
            .push((name.to_owned(), vec![rows, cols], bytes));
    }

    fn push_norm(&mut self, name: &str, len: usize) {
        let bytes = encode_tensor(&mut self.rng, len, 0.05, true, self.f16_weights);
        self.storage.push((name.to_owned(), vec![len], bytes));
    }
}

fn encode_tensor(
    rng: &mut SplitMix64,
    len: usize,
    scale: f32,
    center_one: bool,
    as_f16: bool,
) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(len * if as_f16 { 2 } else { 4 });
    for _ in 0..len {
        let v = if center_one {
            1.0 + rng.next_weight(scale)
        } else {
            rng.next_weight(scale)
        };
        if as_f16 {
            bytes.extend_from_slice(&f16::from_f32(v).to_le_bytes());
        } else {
            bytes.extend_from_slice(&v.to_le_bytes());
        }
    }
    bytes
}

struct CpuLayerWeights {
    input_norm: Vec<f32>,
    q_proj: Vec<f32>,
    k_proj: Vec<f32>,
    v_proj: Vec<f32>,
    o_proj: Vec<f32>,
    q_norm: Option<Vec<f32>>,
    k_norm: Option<Vec<f32>>,
    post_attn_norm: Vec<f32>,
    gate_proj: Vec<f32>,
    up_proj: Vec<f32>,
    down_proj: Vec<f32>,
}

#[derive(Clone)]
struct SlotKvState {
    /// Per-layer cached K vectors `[pos * kv_dim .. (pos + 1) * kv_dim]`.
    k: Vec<Vec<f32>>,
    /// Per-layer cached V vectors `[pos * kv_dim .. (pos + 1) * kv_dim]`.
    v: Vec<Vec<f32>>,
    len: usize,
}

impl SlotKvState {
    fn new(num_layers: usize) -> Self {
        Self {
            k: vec![Vec::new(); num_layers],
            v: vec![Vec::new(); num_layers],
            len: 0,
        }
    }

    fn clear(&mut self) {
        for layer in &mut self.k {
            layer.clear();
        }
        for layer in &mut self.v {
            layer.clear();
        }
        self.len = 0;
    }

    fn truncate(&mut self, new_len: usize, kv_dim: usize) {
        let keep = new_len.min(self.len);
        for layer in &mut self.k {
            layer.truncate(keep * kv_dim);
        }
        for layer in &mut self.v {
            layer.truncate(keep * kv_dim);
        }
        self.len = keep;
    }

    fn snapshot_prefix(&self, tokens: usize, kv_dim: usize) -> Self {
        let keep = tokens.min(self.len);
        Self {
            k: self.k.iter().map(|l| l[..keep * kv_dim].to_vec()).collect(),
            v: self.v.iter().map(|l| l[..keep * kv_dim].to_vec()).collect(),
            len: keep,
        }
    }

    fn to_bytes(&self) -> Vec<u8> {
        let mut out = Vec::new();
        for layer in &self.k {
            out.extend_from_slice(bytemuck::cast_slice(layer));
        }
        for layer in &self.v {
            out.extend_from_slice(bytemuck::cast_slice(layer));
        }
        out
    }

    fn from_bytes(blob: &[u8], num_layers: usize, tokens: usize, kv_dim: usize) -> Option<Self> {
        let floats_per_layer = tokens.checked_mul(kv_dim)?;
        let bytes_per_layer = floats_per_layer.checked_mul(4)?;
        let expected = bytes_per_layer.checked_mul(num_layers)?.checked_mul(2)?;
        if blob.len() != expected {
            return None;
        }
        let read_vec = |off: usize| -> Vec<f32> {
            blob[off..off + bytes_per_layer]
                .as_chunks::<4>()
                .0
                .iter()
                .map(|b| f32::from_le_bytes(*b))
                .collect()
        };
        let mut k = Vec::with_capacity(num_layers);
        let mut v = Vec::with_capacity(num_layers);
        let mut off = 0usize;
        for _ in 0..num_layers {
            k.push(read_vec(off));
            off += bytes_per_layer;
        }
        for _ in 0..num_layers {
            v.push(read_vec(off));
            off += bytes_per_layer;
        }
        Some(Self { k, v, len: tokens })
    }
}

#[derive(Clone)]
struct PrefixEntry {
    kv: SlotKvState,
    exact_next_token: Option<i32>,
}

/// Pure Safe Rust FP32 CPU reference [`CausalTarget`] loaded from a real HuggingFace
/// Safetensors directory.
pub struct CpuRefCausalTarget {
    cfg: ModelConfig,
    max_ctx: usize,
    max_batch: usize,
    load_ms: f64,
    embed_tokens: Vec<f32>,
    layers: Vec<CpuLayerWeights>,
    final_norm: Vec<f32>,
    lm_head: Vec<f32>,
    slots: Vec<SlotKvState>,
    prefix_cache: HashMap<Vec<i32>, PrefixEntry>,
    nvme_cache: Option<NvmeStateCache>,
    last_slot0_argmax: Option<i32>,
    pending_verify_start: Option<usize>,
    pending_verify_len: usize,
    spec_mode: CpuRefSpecMode,
    lookup: PromptLookupIndex,
}

fn load_cpu_layer_weights(
    loader: &SafetensorsLoader,
    cfg: &ModelConfig,
    layer_prefix: &str,
    l: usize,
) -> Result<CpuLayerWeights, EngineError> {
    let hidden = cfg.hidden_size as usize;
    let q_dim = (cfg.num_attention_heads * cfg.head_dim) as usize;
    let kv_dim = (cfg.num_key_value_heads * cfg.head_dim) as usize;
    let inter = cfg.intermediate_size as usize;
    let head_dim = cfg.head_dim as usize;
    let p = format!("{layer_prefix}{l}");
    let q_norm = if cfg.mixer.has_qk_norm {
        Some(load_checked(
            loader,
            &format!("{p}.self_attn.q_norm.weight"),
            head_dim,
        )?)
    } else {
        None
    };
    let k_norm = if cfg.mixer.has_qk_norm {
        Some(load_checked(
            loader,
            &format!("{p}.self_attn.k_norm.weight"),
            head_dim,
        )?)
    } else {
        None
    };
    Ok(CpuLayerWeights {
        input_norm: load_checked(loader, &format!("{p}.input_layernorm.weight"), hidden)?,
        q_proj: load_checked(
            loader,
            &format!("{p}.self_attn.q_proj.weight"),
            q_dim * hidden,
        )?,
        k_proj: load_checked(
            loader,
            &format!("{p}.self_attn.k_proj.weight"),
            kv_dim * hidden,
        )?,
        v_proj: load_checked(
            loader,
            &format!("{p}.self_attn.v_proj.weight"),
            kv_dim * hidden,
        )?,
        o_proj: load_checked(
            loader,
            &format!("{p}.self_attn.o_proj.weight"),
            hidden * q_dim,
        )?,
        q_norm,
        k_norm,
        post_attn_norm: load_checked(
            loader,
            &format!("{p}.post_attention_layernorm.weight"),
            hidden,
        )?,
        gate_proj: load_checked(loader, &format!("{p}.mlp.gate_proj.weight"), inter * hidden)?,
        up_proj: load_checked(loader, &format!("{p}.mlp.up_proj.weight"), inter * hidden)?,
        down_proj: load_checked(loader, &format!("{p}.mlp.down_proj.weight"), hidden * inter)?,
    })
}

impl CpuRefCausalTarget {
    /// Inspects and loads a miniature dense HuggingFace Safetensors directory into CPU memory.
    pub fn from_hf_dir(dir: &Path, max_ctx: usize, max_batch: usize) -> Result<Self, EngineError> {
        let t0 = Instant::now();
        let manifest = inspect_hf_dir(dir)?;
        let cfg = manifest.config;
        let loader = SafetensorsLoader::open(dir)?;

        let hidden = cfg.hidden_size as usize;
        let vocab = cfg.vocab_size as usize;
        let n_layers = cfg.num_hidden_layers as usize;

        let embed_tokens = load_checked(&loader, "model.embed_tokens.weight", vocab * hidden)?;
        let mut layers = Vec::with_capacity(n_layers);
        for l in 0..n_layers {
            layers.push(load_cpu_layer_weights(
                &loader,
                &cfg,
                &manifest.layer_prefix,
                l,
            )?);
        }
        let final_norm = load_checked(&loader, "model.norm.weight", hidden)?;
        let lm_head = if cfg.tie_word_embeddings || !loader.has("lm_head.weight") {
            embed_tokens.clone()
        } else {
            load_checked(&loader, "lm_head.weight", vocab * hidden)?
        };

        let effective_max_ctx = max_ctx.min(cfg.max_position_embeddings as usize).max(16);
        let slots = vec![SlotKvState::new(n_layers); max_batch.max(1)];
        Ok(Self {
            cfg,
            max_ctx: effective_max_ctx,
            max_batch: max_batch.max(1),
            load_ms: ms_since(t0),
            embed_tokens,
            layers,
            final_norm,
            lm_head,
            slots,
            prefix_cache: HashMap::new(),
            nvme_cache: None,
            last_slot0_argmax: None,
            pending_verify_start: None,
            pending_verify_len: 0,
            spec_mode: CpuRefSpecMode::Disabled,
            lookup: PromptLookupIndex::new(),
        })
    }

    /// Configures the speculative drafting mode used by [`CausalTarget::generate_custom_speculative`].
    #[must_use]
    pub const fn with_spec_mode(mut self, mode: CpuRefSpecMode) -> Self {
        self.spec_mode = mode;
        self
    }

    /// Enables L2 `NvmeStateCache` persistence backed by `dir` for offline L2 prefix-cache parity tests.
    pub fn with_l2_nvme_dir(mut self, dir: &Path) -> Result<Self, EngineError> {
        let fp = format!(
            "cpu-ref|l={}|h={}|kv={}|hd={}|v={}",
            self.cfg.num_hidden_layers,
            self.cfg.hidden_size,
            self.cfg.num_key_value_heads,
            self.cfg.head_dim,
            self.cfg.vocab_size
        );
        self.nvme_cache = Some(NvmeStateCache::open(Some(dir), 0.1, 0.0, fp)?);
        Ok(self)
    }

    /// Returns the parsed [`ModelConfig`] loaded from `config.json`.
    #[must_use]
    pub const fn config(&self) -> &ModelConfig {
        &self.cfg
    }

    /// Returns the number of cached prefix entries currently held in L1 memory.
    #[must_use]
    pub fn prefix_cache_len(&self) -> usize {
        self.prefix_cache.len()
    }

    /// Runs token-by-token `decode_one` across `prompt_ids` followed by `gen_steps` greedy steps,
    /// returning `(last_prompt_logits, generated_ids)`.
    pub fn run_pure_decode_greedy(
        &mut self,
        prompt_ids: &[i32],
        gen_steps: usize,
    ) -> Result<(Vec<f32>, Vec<i32>), EngineError> {
        if prompt_ids.is_empty() {
            return Err(EngineError::InvalidInput(
                "prompt_ids cannot be empty".into(),
            ));
        }
        self.reset_state()?;
        let last_idx = prompt_ids.len() - 1;
        let mut last_logits = Vec::new();
        let mut next_tok = 0;
        for (pos, &tok) in prompt_ids.iter().enumerate() {
            let (argmax, logits) = self.decode_one(tok, pos, pos == last_idx)?;
            if let Some(l) = logits {
                last_logits = l;
            }
            next_tok = argmax;
        }
        let mut generated = Vec::with_capacity(gen_steps);
        if gen_steps > 0 {
            generated.push(next_tok);
            let mut pos = prompt_ids.len();
            while generated.len() < gen_steps {
                let (argmax, _) = self.decode_one(next_tok, pos, false)?;
                generated.push(argmax);
                next_tok = argmax;
                pos += 1;
            }
        }
        Ok((last_logits, generated))
    }

    /// Runs chunked `prefill` (`chunk_size` tokens per call) followed by `gen_steps` greedy steps,
    /// returning `(last_prompt_logits, generated_ids)`.
    pub fn run_chunked_prefill_greedy(
        &mut self,
        prompt_ids: &[i32],
        chunk_size: usize,
        gen_steps: usize,
    ) -> Result<(Vec<f32>, Vec<i32>), EngineError> {
        if prompt_ids.is_empty() || chunk_size == 0 {
            return Err(EngineError::InvalidInput(
                "prompt_ids and chunk_size must be non-empty".into(),
            ));
        }
        self.reset_state()?;
        let mut off = 0usize;
        let mut next_tok = 0;
        let mut last_logits = Vec::new();
        while off < prompt_ids.len() {
            let end = (off + chunk_size).min(prompt_ids.len());
            let is_last = end == prompt_ids.len();
            let (argmax, logits) = self.prefill(&prompt_ids[off..end], off, is_last, is_last)?;
            if is_last {
                next_tok = argmax;
                last_logits = logits.unwrap_or_default();
            }
            off = end;
        }
        let mut generated = Vec::with_capacity(gen_steps);
        if gen_steps > 0 {
            generated.push(next_tok);
            let mut pos = prompt_ids.len();
            while generated.len() < gen_steps {
                let (argmax, _) = self.decode_one(next_tok, pos, false)?;
                generated.push(argmax);
                next_tok = argmax;
                pos += 1;
            }
        }
        Ok((last_logits, generated))
    }

    fn kv_dim(&self) -> usize {
        (self.cfg.num_key_value_heads * self.cfg.head_dim) as usize
    }

    fn forward_token_in_slot(
        &mut self,
        slot: usize,
        token_id: i32,
        pos: usize,
        compute_logits: bool,
    ) -> Result<Option<Vec<f32>>, EngineError> {
        let vocab = self.cfg.vocab_size as usize;
        if token_id < 0 || (token_id as usize) >= vocab {
            return Err(EngineError::InvalidInput(format!(
                "token_id {token_id} out of range 0..{vocab}"
            )));
        }
        if slot >= self.slots.len() {
            return Err(EngineError::InvalidInput(format!(
                "slot {slot} out of range 0..{}",
                self.slots.len()
            )));
        }
        if pos >= self.max_ctx {
            return Err(EngineError::InvalidInput(format!(
                "position {pos} exceeds max_ctx {}",
                self.max_ctx
            )));
        }

        let hidden = self.cfg.hidden_size as usize;
        let n_heads = self.cfg.num_attention_heads as usize;
        let n_kv_heads = self.cfg.num_key_value_heads as usize;
        let head_dim = self.cfg.head_dim as usize;
        let inter = self.cfg.intermediate_size as usize;
        let kv_dim = n_kv_heads * head_dim;
        let eps = self.cfg.rms_norm_eps;
        let theta = self.cfg.rope_theta;

        let tok_off = (token_id as usize) * hidden;
        let mut x = self.embed_tokens[tok_off..tok_off + hidden].to_vec();

        if self.slots[slot].len > pos {
            self.slots[slot].truncate(pos, kv_dim);
        }
        if self.slots[slot].len != pos {
            return Err(EngineError::Runtime(format!(
                "slot {slot} KV len {} != expected pos {pos}",
                self.slots[slot].len
            )));
        }

        let mut normed = vec![0.0f32; hidden];
        let mut q = vec![0.0f32; n_heads * head_dim];
        let mut k = vec![0.0f32; kv_dim];
        let mut v = vec![0.0f32; kv_dim];
        let mut attn_out = vec![0.0f32; n_heads * head_dim];
        let mut proj = vec![0.0f32; hidden];
        let mut gate = vec![0.0f32; inter];
        let mut up = vec![0.0f32; inter];

        for (layer_idx, layer) in self.layers.iter().enumerate() {
            rms_norm(&x, &layer.input_norm, eps, &mut normed);
            matvec(&layer.q_proj, &normed, n_heads * head_dim, hidden, &mut q);
            matvec(&layer.k_proj, &normed, kv_dim, hidden, &mut k);
            matvec(&layer.v_proj, &normed, kv_dim, hidden, &mut v);

            if let (Some(qw), Some(kw)) = (&layer.q_norm, &layer.k_norm) {
                for h in 0..n_heads {
                    rms_norm_in_place(&mut q[h * head_dim..(h + 1) * head_dim], qw, eps);
                }
                for h in 0..n_kv_heads {
                    rms_norm_in_place(&mut k[h * head_dim..(h + 1) * head_dim], kw, eps);
                }
            }
            apply_rope_neox(&mut q, n_heads, head_dim, pos, theta);
            apply_rope_neox(&mut k, n_kv_heads, head_dim, pos, theta);

            let slot_state = &mut self.slots[slot];
            slot_state.k[layer_idx].extend_from_slice(&k);
            slot_state.v[layer_idx].extend_from_slice(&v);

            cpu_gqa_attention(
                &q,
                &slot_state.k[layer_idx],
                &slot_state.v[layer_idx],
                &mut attn_out,
                (n_heads, n_kv_heads, head_dim, pos + 1),
            );

            matvec(
                &layer.o_proj,
                &attn_out,
                hidden,
                n_heads * head_dim,
                &mut proj,
            );
            for (dst, &src) in x.iter_mut().zip(&proj) {
                *dst += src;
            }

            rms_norm(&x, &layer.post_attn_norm, eps, &mut normed);
            matvec(&layer.gate_proj, &normed, inter, hidden, &mut gate);
            matvec(&layer.up_proj, &normed, inter, hidden, &mut up);
            for (g, &u) in gate.iter_mut().zip(&up) {
                let silu = *g / (1.0 + (-*g).exp());
                *g = silu * u;
            }
            matvec(&layer.down_proj, &gate, hidden, inter, &mut proj);
            for (dst, &src) in x.iter_mut().zip(&proj) {
                *dst += src;
            }
        }
        self.slots[slot].len = pos + 1;

        if !compute_logits {
            return Ok(None);
        }
        rms_norm(&x, &self.final_norm, eps, &mut normed);
        let mut logits = vec![0.0f32; vocab];
        matvec(&self.lm_head, &normed, vocab, hidden, &mut logits);
        Ok(Some(logits))
    }

    fn draft_shadow_tokens(
        &mut self,
        cur_tok: i32,
        cur_pos: usize,
        k: usize,
        corrupt_slot: Option<usize>,
    ) -> Result<[i32; 8], EngineError> {
        let saved_kv = self.slots[0].clone();
        let mut batch = [0i32; 8];
        batch[0] = cur_tok;
        let mut tok = cur_tok;
        let vocab = self.cfg.vocab_size as i32;
        for step in 0..k {
            let logits = self
                .forward_token_in_slot(0, tok, cur_pos + step, true)?
                .ok_or_else(|| EngineError::Runtime("missing shadow logits".into()))?;
            let mut next = argmax_tie_smallest(&logits);
            if corrupt_slot == Some(step) {
                next = (next + 1) % vocab;
            }
            batch[step + 1] = next;
            tok = next;
        }
        self.slots[0] = saved_kv;
        Ok(batch)
    }

    fn prefill_initial_spec_token(
        &mut self,
        req: &GenerateRequest,
        restore: &PrefixRestore,
        sampler: &mut Option<xedeek_runtime::sampler::TokenSampler>,
        recent: &mut Vec<i32>,
    ) -> Result<i32, EngineError> {
        let prompt_ids = &req.prompt_ids;
        let greedy = req.sampling.is_pure_greedy();
        if let Some(exact) = restore.exact_next_token.filter(|_| greedy) {
            return Ok(exact);
        }
        let cps = build_checkpoints(prompt_ids.len(), restore.cached_tokens, 0, &req.cache_plan);
        let mut off = restore.cached_tokens;
        for &cp in &cps {
            if cp > off && cp < prompt_ids.len() {
                self.prefill(&prompt_ids[off..cp], off, false, false)?;
                let _ = self.save_prefix_checkpoint(&prompt_ids[..cp]);
                off = cp;
            }
        }
        let (argmax, logits) = self.prefill(&prompt_ids[off..], off, true, sampler.is_some())?;
        let _ = self.save_prefix_checkpoint(prompt_ids);
        Ok(match (sampler.as_mut(), logits) {
            (Some(smp), Some(mut l)) => {
                let tok = smp.sample(&mut l, recent);
                recent.push(tok);
                tok
            }
            _ => argmax,
        })
    }

    fn run_shadow_spec_loop(
        &mut self,
        ctx: &mut ShadowSpecLoopCtx<'_, '_, '_>,
        on_batch: &mut dyn FnMut(&[i32]) -> bool,
    ) -> Result<(), EngineError> {
        let mut vvals = [0.0f32; MAX_VERIFY_M * LM_VERIFY_TOPK];
        let mut vids = [0i32; MAX_VERIFY_M * LM_VERIFY_TOPK];
        let mut ddists = [DraftDist::default(); 8];
        let mut round = 0usize;

        while ctx.generated.len() < ctx.max_gen && ctx.cur_pos < self.max_ctx {
            let max_rem = (ctx.max_gen - ctx.generated.len()).min(self.max_ctx - ctx.cur_pos);
            let k = ctx.draft_k.min(max_rem.saturating_sub(1));
            if k == 0 {
                let (argmax, logits) =
                    self.decode_one(ctx.cur_tok, ctx.cur_pos, ctx.sampler.is_some())?;
                let next = match (ctx.sampler.as_mut(), logits) {
                    (Some(smp), Some(mut l)) => smp.sample(&mut l, ctx.recent),
                    _ => argmax,
                };
                ctx.idx
                    .emit(ctx.generated, ctx.recent, ctx.sampler.is_some(), next);
                ctx.cur_tok = next;
                ctx.cur_pos += 1;
                if !on_batch(&[next]) || ctx.stops.contains(next) {
                    break;
                }
                continue;
            }

            round += 1;
            let mut batch = [0i32; 8];
            let lookup_k =
                ctx.idx
                    .lookup_draft(k, max_rem, ctx.cur_tok, &mut batch, &mut ddists, ctx.greedy);
            let (used_lookup, burst_k) = if lookup_k > 0 {
                (true, lookup_k)
            } else {
                let corrupt = (ctx.corrupt_period > 0 && round.is_multiple_of(ctx.corrupt_period))
                    .then_some(ctx.corrupt_slot.min(k - 1));
                batch = self.draft_shadow_tokens(ctx.cur_tok, ctx.cur_pos, k, corrupt)?;
                if !ctx.greedy {
                    for (d, &t) in ddists.iter_mut().zip(&batch[1..=k]) {
                        *d = DraftDist::point_mass(t);
                    }
                }
                (false, k)
            };

            let verify_len = burst_k + 1;
            let tv0 = Instant::now();
            self.verify_batch_topk64(
                &batch[..verify_len],
                ctx.cur_pos,
                &[],
                false,
                &mut vvals[..verify_len * LM_VERIFY_TOPK],
                &mut vids[..verify_len * LM_VERIFY_TOPK],
            )?;
            ctx.stats.verify_ms += ms_since(tv0);
            ctx.stats.verify_rounds += 1;

            let before = ctx.generated.len();
            let v = verify_round(
                ctx.idx,
                burst_k,
                &batch,
                &vvals,
                &vids,
                &ddists,
                ctx.sampler.as_mut(),
                ctx.recent,
                ctx.generated,
                ctx.max_gen,
                ctx.stops,
                ctx.cur_tok,
            );
            let emitted = ctx.generated.len() - before;
            self.commit_verify(v.accepted + 1)?;
            record_draft_round_stats(ctx.stats, used_lookup, burst_k, v.accepted);
            ctx.cur_tok = v.cur_tok;
            ctx.cur_pos += emitted;

            if !on_batch(&ctx.generated[before..]) || v.hit_eos {
                break;
            }
        }
        Ok(())
    }
}

struct ShadowSpecLoopCtx<'a, 'b, 'c> {
    draft_k: usize,
    corrupt_period: usize,
    corrupt_slot: usize,
    greedy: bool,
    max_gen: usize,
    stops: xedeek_runtime::api::StopTokens<'a>,
    cur_tok: i32,
    cur_pos: usize,
    idx: &'b mut SpecIndexes<'c>,
    sampler: &'b mut Option<xedeek_runtime::sampler::TokenSampler>,
    recent: &'b mut Vec<i32>,
    generated: &'b mut Vec<i32>,
    stats: &'b mut SpeculativeStats,
}

fn cpu_gqa_attention(
    q: &[f32],
    k_cache: &[f32],
    v_cache: &[f32],
    attn_out: &mut [f32],
    dims: (usize, usize, usize, usize),
) {
    let (n_heads, n_kv_heads, head_dim, seq_len) = dims;
    let kv_dim = n_kv_heads * head_dim;
    let group = (n_heads / n_kv_heads).max(1);
    let scale = 1.0 / (head_dim as f32).sqrt();
    let mut scores = vec![0.0f32; seq_len];

    for h in 0..n_heads {
        let kvh = h / group;
        let q_head = &q[h * head_dim..(h + 1) * head_dim];
        let mut max_score = f32::NEG_INFINITY;
        for (t, slot_score) in scores.iter_mut().enumerate() {
            let k_off = t * kv_dim + kvh * head_dim;
            let s = dot(q_head, &k_cache[k_off..k_off + head_dim]) * scale;
            *slot_score = s;
            if s > max_score {
                max_score = s;
            }
        }
        let mut denom = 0.0f32;
        for s in &mut scores {
            *s = (*s - max_score).exp();
            denom += *s;
        }
        let inv_denom = 1.0 / denom;
        let out_head = &mut attn_out[h * head_dim..(h + 1) * head_dim];
        out_head.fill(0.0);
        for (t, &w) in scores.iter().enumerate() {
            let p = w * inv_denom;
            let v_off = t * kv_dim + kvh * head_dim;
            for d in 0..head_dim {
                out_head[d] += p * v_cache[v_off + d];
            }
        }
    }
}

impl CausalTarget for CpuRefCausalTarget {
    fn runtime_info(&self) -> ModelRuntimeInfo {
        ModelRuntimeInfo {
            model_name: "cpu-ref-tiny".into(),
            max_ctx: self.max_ctx as i32,
            hot_cap: 0,
            num_experts: 0,
            moe_quant: "f32_cpu_ref".into(),
            weight_precision: "native (F32 CPU)".into(),
            kv_precision: "F32".into(),
            vram_used_bytes: 0,
            vram_cap_bytes: 0,
            dflash2_enabled: false,
        }
    }

    fn load_ms(&self) -> f64 {
        self.load_ms
    }

    fn enter_idle(&mut self) -> Result<(), EngineError> {
        Ok(())
    }

    fn reset_state(&mut self) -> Result<(), EngineError> {
        self.reset_slot(0)
    }

    fn prefill(
        &mut self,
        prompt_ids: &[i32],
        pos_start: usize,
        compute_last: bool,
        want_logits: bool,
    ) -> Result<(i32, Option<Vec<f32>>), EngineError> {
        self.prefill_chunk_slot(0, prompt_ids, pos_start, compute_last, want_logits)
    }

    fn decode_one(
        &mut self,
        token_id: i32,
        pos: usize,
        want_logits: bool,
    ) -> Result<(i32, Option<Vec<f32>>), EngineError> {
        let logits = self
            .forward_token_in_slot(0, token_id, pos, true)?
            .ok_or_else(|| EngineError::Runtime("missing decode logits".into()))?;
        let argmax = argmax_tie_smallest(&logits);
        self.last_slot0_argmax = Some(argmax);
        Ok((argmax, want_logits.then_some(logits)))
    }

    fn try_restore_prefix(
        &mut self,
        prompt_ids: &[i32],
        max_restore_tokens: usize,
        need_logits: bool,
    ) -> Result<PrefixRestore, EngineError> {
        self.try_restore_prefix_slot(0, prompt_ids, max_restore_tokens, need_logits)
    }

    fn save_prefix_checkpoint(&mut self, tokens: &[i32]) -> Result<(), EngineError> {
        self.save_prefix_checkpoint_slot(0, tokens)
    }

    fn clear_prefix_cache(&mut self) {
        self.prefix_cache.clear();
        if let Some(nvme) = self.nvme_cache.as_ref() {
            nvme.flush();
        }
    }

    fn verify_batch_topk64(
        &mut self,
        tokens: &[i32],
        pos_start: usize,
        _aux_layer_ids: &[u32],
        _capture_aux: bool,
        out_topk_vals: &mut [f32],
        out_topk_ids: &mut [i32],
    ) -> Result<u64, EngineError> {
        if tokens.is_empty() || tokens.len() > MAX_VERIFY_M {
            return Err(EngineError::InvalidInput(format!(
                "verify_batch_topk64 expects 1..={MAX_VERIFY_M} tokens (got {})",
                tokens.len()
            )));
        }
        let kv_dim = self.kv_dim();
        self.slots[0].truncate(pos_start, kv_dim);
        self.pending_verify_start = Some(pos_start);
        self.pending_verify_len = tokens.len();

        for (row, &tok) in tokens.iter().enumerate() {
            let logits = self
                .forward_token_in_slot(0, tok, pos_start + row, true)?
                .ok_or_else(|| EngineError::Runtime("missing verify logits".into()))?;
            let off = row * LM_VERIFY_TOPK;
            write_topk64(
                &logits,
                &mut out_topk_vals[off..off + LM_VERIFY_TOPK],
                &mut out_topk_ids[off..off + LM_VERIFY_TOPK],
            );
        }
        Ok(0)
    }

    fn commit_verify(&mut self, n_valid: usize) -> Result<(), EngineError> {
        let start = self
            .pending_verify_start
            .take()
            .ok_or_else(|| EngineError::Runtime("commit_verify without pending verify".into()))?;
        let keep = n_valid.min(self.pending_verify_len);
        self.pending_verify_len = 0;
        let kv_dim = self.kv_dim();
        self.slots[0].truncate(start + keep, kv_dim);
        Ok(())
    }

    fn has_custom_speculative(&self) -> bool {
        !matches!(self.spec_mode, CpuRefSpecMode::Disabled)
    }

    fn generate_custom_speculative(
        &mut self,
        req: &GenerateRequest,
        max_gen: usize,
        on_batch: &mut dyn FnMut(&[i32]) -> bool,
    ) -> Result<Option<CustomSpecOutput>, EngineError> {
        let CpuRefSpecMode::ShadowDrafter {
            draft_k,
            corrupt_period,
            corrupt_slot,
        } = self.spec_mode
        else {
            return Ok(None);
        };
        let draft_k = draft_k.clamp(1, MAX_VERIFY_M - 1);
        let prompt_ids = &req.prompt_ids;
        let greedy = req.sampling.is_pure_greedy();
        let stops = req.stop_tokens();

        let max_restore = if greedy {
            prompt_ids.len()
        } else {
            prompt_ids.len().saturating_sub(1)
        };
        let restore = self.try_restore_prefix(prompt_ids, max_restore, !greedy)?;
        if restore.cached_tokens == 0 {
            self.reset_state()?;
        }

        let tp0 = Instant::now();
        let mut sampler = new_sampler(req);
        let mut recent = initial_recent(prompt_ids, &req.sampling, max_gen);
        let cur_tok_init =
            self.prefill_initial_spec_token(req, &restore, &mut sampler, &mut recent)?;
        let prefill_ms = ms_since(tp0);

        let mut lookup = std::mem::take(&mut self.lookup);
        lookup.reset();
        let mut idx = SpecIndexes::prompt_lookup_only(&mut lookup, true);
        let mut generated = Vec::with_capacity(max_gen);
        idx.begin(prompt_ids, &mut generated, cur_tok_init);

        let mut stats = SpeculativeStats {
            prefill_ms,
            total_emitted: 1,
            ..Default::default()
        };
        if !on_batch(&[cur_tok_init]) || stops.contains(cur_tok_init) || generated.len() >= max_gen
        {
            self.lookup = lookup;
            return Ok(Some(CustomSpecOutput {
                generated,
                stats,
                cache_tier: restore.cache_tier,
                cached_tokens: restore.cached_tokens,
                restore_ms: restore.restore_ms,
            }));
        }

        let t_dec = Instant::now();
        let mut loop_ctx = ShadowSpecLoopCtx {
            draft_k,
            corrupt_period,
            corrupt_slot,
            greedy,
            max_gen,
            stops,
            cur_tok: cur_tok_init,
            cur_pos: prompt_ids.len(),
            idx: &mut idx,
            sampler: &mut sampler,
            recent: &mut recent,
            generated: &mut generated,
            stats: &mut stats,
        };
        self.run_shadow_spec_loop(&mut loop_ctx, on_batch)?;

        stats.decode_ms = ms_since(t_dec);
        stats.total_emitted = generated.len();
        self.lookup = lookup;
        Ok(Some(CustomSpecOutput {
            generated,
            stats,
            cache_tier: restore.cache_tier,
            cached_tokens: restore.cached_tokens,
            restore_ms: restore.restore_ms,
        }))
    }

    fn max_batch_size(&self) -> usize {
        self.max_batch
    }

    fn reset_slot(&mut self, slot: usize) -> Result<(), EngineError> {
        if slot >= self.slots.len() {
            return Err(EngineError::InvalidInput(format!(
                "slot {slot} out of range 0..{}",
                self.slots.len()
            )));
        }
        self.slots[slot].clear();
        if slot == 0 {
            self.last_slot0_argmax = None;
            self.pending_verify_start = None;
            self.pending_verify_len = 0;
        }
        Ok(())
    }

    fn try_restore_prefix_slot(
        &mut self,
        slot: usize,
        prompt_ids: &[i32],
        max_restore_tokens: usize,
        need_logits: bool,
    ) -> Result<PrefixRestore, EngineError> {
        if slot >= self.slots.len() {
            return Err(EngineError::InvalidInput(format!(
                "slot {slot} out of range 0..{}",
                self.slots.len()
            )));
        }
        let t0 = Instant::now();
        let limit = prompt_ids.len().min(max_restore_tokens);
        if limit == 0 {
            return Ok(PrefixRestore::default());
        }

        // Exact full-prompt hit when greedy (no logits needed) and caller permits full restore.
        if !need_logits && limit == prompt_ids.len() {
            if let Some(entry) = self.prefix_cache.get(prompt_ids) {
                if let Some(next_tok) = entry.exact_next_token {
                    self.slots[slot] = entry.kv.clone();
                    return Ok(PrefixRestore {
                        cache_tier: 1,
                        cached_tokens: prompt_ids.len(),
                        restore_ms: ms_since(t0),
                        exact_next_token: Some(next_tok),
                    });
                }
            }
        }

        // Longest matching prefix snapshot with length <= limit (preferring page-aligned blocks).
        let mut best_len = 0usize;
        let mut best_kv: Option<SlotKvState> = None;
        for (key, entry) in &self.prefix_cache {
            let len = key.len();
            if len > best_len && len <= limit && prompt_ids.starts_with(key.as_slice()) {
                best_len = len;
                best_kv = Some(entry.kv.clone());
            }
        }
        if let Some(kv) = best_kv {
            self.slots[slot] = kv;
            return Ok(PrefixRestore {
                cache_tier: 1,
                cached_tokens: best_len,
                restore_ms: ms_since(t0),
                exact_next_token: None,
            });
        }
        if let Some(nvme) = self.nvme_cache.as_ref() {
            let n_layers = self.layers.len();
            let kv_dim = self.kv_dim();
            if let Some(loaded) =
                nvme.find_and_load_segments(prompt_ids, limit, need_logits, |n_tok| {
                    let bytes = n_tok.checked_mul(kv_dim)?.checked_mul(4)?.checked_mul(2)?;
                    Some(vec![bytes.checked_mul(n_layers)?])
                })
            {
                let n_tok = loaded.token_count();
                if let Some(segs) = loaded.segments() {
                    if let Some(kv) = SlotKvState::from_bytes(segs[0], n_layers, n_tok, kv_dim) {
                        self.slots[slot] = kv;
                        return Ok(PrefixRestore {
                            cache_tier: 2,
                            cached_tokens: n_tok,
                            restore_ms: loaded.elapsed_ms(),
                            exact_next_token: loaded
                                .exact_next_token_meta()
                                .filter(|_| !need_logits && n_tok == prompt_ids.len()),
                        });
                    }
                }
            }
        }
        Ok(PrefixRestore::default())
    }

    fn save_prefix_checkpoint_slot(
        &mut self,
        slot: usize,
        tokens: &[i32],
    ) -> Result<(), EngineError> {
        if slot >= self.slots.len() {
            return Err(EngineError::InvalidInput(format!(
                "slot {slot} out of range 0..{}",
                self.slots.len()
            )));
        }
        let kv_dim = self.kv_dim();
        let avail = tokens.len().min(self.slots[slot].len);
        let mut block = KV_PAGE_TOKENS;
        while block <= avail {
            let key = tokens[..block].to_vec();
            let snap = self.slots[slot].snapshot_prefix(block, kv_dim);
            if let Some(nvme) = self.nvme_cache.as_ref() {
                if nvme.can_store_exact(&key, false) {
                    nvme.store_bytes(&key, snap.to_bytes(), None);
                }
            }
            self.prefix_cache.entry(key).or_insert(PrefixEntry {
                kv: snap,
                exact_next_token: None,
            });
            block += KV_PAGE_TOKENS;
        }
        if avail >= 16 {
            let exact_next = if slot == 0 {
                self.last_slot0_argmax
            } else {
                None
            };
            let snap = self.slots[slot].snapshot_prefix(avail, kv_dim);
            if let Some(nvme) = self.nvme_cache.as_ref() {
                if nvme.can_store_exact(&tokens[..avail], exact_next.is_some()) {
                    nvme.store_bytes(&tokens[..avail], snap.to_bytes(), exact_next);
                }
            }
            self.prefix_cache.insert(
                tokens[..avail].to_vec(),
                PrefixEntry {
                    kv: snap,
                    exact_next_token: exact_next,
                },
            );
        }
        Ok(())
    }

    fn prefill_chunk_slot(
        &mut self,
        slot: usize,
        chunk_ids: &[i32],
        pos_start: usize,
        compute_last: bool,
        want_logits: bool,
    ) -> Result<(i32, Option<Vec<f32>>), EngineError> {
        if chunk_ids.is_empty() {
            return Err(EngineError::InvalidInput(
                "prefill chunk_ids cannot be empty".into(),
            ));
        }
        let last_idx = chunk_ids.len() - 1;
        let mut last_logits = None;
        for (i, &tok) in chunk_ids.iter().enumerate() {
            let need = compute_last && i == last_idx;
            last_logits = self.forward_token_in_slot(slot, tok, pos_start + i, need)?;
        }
        if let Some(logits) = last_logits {
            let argmax = argmax_tie_smallest(&logits);
            if slot == 0 {
                self.last_slot0_argmax = Some(argmax);
            }
            Ok((argmax, want_logits.then_some(logits)))
        } else {
            Ok((0, None))
        }
    }

    fn decode_batch_topk64(
        &mut self,
        slots: &[usize],
        tokens: &[i32],
        positions: &[usize],
        out_topk_vals: &mut [f32],
        out_topk_ids: &mut [i32],
    ) -> Result<(), EngineError> {
        if slots.len() != tokens.len() || slots.len() != positions.len() {
            return Err(EngineError::InvalidInput(
                "decode_batch_topk64 slice lengths mismatch".into(),
            ));
        }
        for (bi, ((&slot, &tok), &pos)) in slots
            .iter()
            .zip(tokens.iter())
            .zip(positions.iter())
            .enumerate()
        {
            let logits = self
                .forward_token_in_slot(slot, tok, pos, true)?
                .ok_or_else(|| EngineError::Runtime("missing batch decode logits".into()))?;
            let off = bi * LM_VERIFY_TOPK;
            write_topk64(
                &logits,
                &mut out_topk_vals[off..off + LM_VERIFY_TOPK],
                &mut out_topk_ids[off..off + LM_VERIFY_TOPK],
            );
        }
        Ok(())
    }
}

fn load_checked(
    loader: &SafetensorsLoader,
    name: &str,
    expected_len: usize,
) -> Result<Vec<f32>, EngineError> {
    let (_shape, data) = loader.load_f32(name)?;
    if data.len() != expected_len {
        return Err(EngineError::Runtime(format!(
            "tensor `{name}` element count {} != expected {expected_len}",
            data.len()
        )));
    }
    Ok(data)
}

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(&x, &y)| x * y).sum()
}

fn matvec(w: &[f32], x: &[f32], rows: usize, cols: usize, out: &mut [f32]) {
    for (r, slot) in out.iter_mut().take(rows).enumerate() {
        let row = &w[r * cols..(r + 1) * cols];
        *slot = dot(row, x);
    }
}

fn rms_norm(x: &[f32], w: &[f32], eps: f32, out: &mut [f32]) {
    let mean_sq = x.iter().map(|&v| v * v).sum::<f32>() / (x.len() as f32);
    let inv_rms = 1.0 / (mean_sq + eps).sqrt();
    for ((dst, &v), &wt) in out.iter_mut().zip(x).zip(w) {
        *dst = v * inv_rms * wt;
    }
}

fn rms_norm_in_place(x: &mut [f32], w: &[f32], eps: f32) {
    let mean_sq = x.iter().map(|&v| v * v).sum::<f32>() / (x.len() as f32);
    let inv_rms = 1.0 / (mean_sq + eps).sqrt();
    for (v, &wt) in x.iter_mut().zip(w) {
        *v = *v * inv_rms * wt;
    }
}

fn apply_rope_neox(buf: &mut [f32], n_heads: usize, head_dim: usize, pos: usize, theta: f32) {
    let half = head_dim / 2;
    let p = pos as f32;
    for h in 0..n_heads {
        let head = &mut buf[h * head_dim..(h + 1) * head_dim];
        for i in 0..half {
            let freq = 1.0 / theta.powf((2 * i) as f32 / (head_dim as f32));
            let angle = p * freq;
            let (sin, cos) = angle.sin_cos();
            let a = head[i];
            let b = head[i + half];
            head[i] = a * cos - b * sin;
            head[i + half] = a * sin + b * cos;
        }
    }
}

fn write_topk64(logits: &[f32], out_vals: &mut [f32], out_ids: &mut [i32]) {
    let mut pairs: Vec<(i32, f32)> = logits
        .iter()
        .enumerate()
        .map(|(i, &v)| (i as i32, v))
        .collect();
    pairs.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    let take = out_vals.len().min(pairs.len());
    for i in 0..take {
        out_ids[i] = pairs[i].0;
        out_vals[i] = pairs[i].1;
    }
    for i in take..out_vals.len() {
        out_ids[i] = -1;
        out_vals[i] = f32::NEG_INFINITY;
    }
}
