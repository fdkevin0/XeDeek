//! Pure Safe Rust, `0 B` GPU VRAM causal transformer embedding runner (`xedeek-engine`).
//!
//! Runs modern causal embedding models (e.g. `Qwen3-Embedding-0.6B`, `Qwen3-Embedding-4B`,
//! `Qwen2`/`Llama`/`Mistral` dense transformers in Safetensors or GGUF) strictly on CPU by
//! reusing [`xedeek_cpu::CpuMoeEngine`] (`QuantMatrix`, `PackedSgemmWeights`, AVX-512/AVX2
//! SGEMM + RMSNorm) and [`xedeek_model_io::CheckpointSource`].
//!
//! Pipeline per input sequence:
//! `embed_tokens -> L x (RMSNorm -> GQA + optional QK-RMSNorm + RoPE + Causal Attn -> SwiGLU)`
//! `-> last-token hidden state -> final RMSNorm -> optional MRL slice -> L2 normalize`.

use std::path::Path;
use std::sync::Arc;

use async_trait::async_trait;
use half::f16;
use xedeek_core::quant::lowbit::{
    decode_iq3_s_tile_blk, decode_iq3_xxs_tile_blk, decode_iq4_xs_tile_blk, decode_q3_k_tile_blk,
    dequantize_unpack_lowbit,
};
use xedeek_core::quant::mxfp8::dequantize_unpack_mxfp8_g32;
use xedeek_core::quant::q5_k::dequantize_unpack_q5_k;
use xedeek_core::quant::q6_k::dequantize_unpack_q6_k;
use xedeek_core::quant::{f16_bits_to_f32, f32_to_f16_bits};
use xedeek_core::{compute_rope_inv_freq_with_freqs, ModelConfig, ModelFamily, TensorDType};
use xedeek_cpu::{
    rms_norm_f32, sgemm_nn_rowmajor_isa, sgemm_nt_rowmajor_isa, CpuIsa, CpuMoeEngine,
    PackedSgemmWeights,
};
use xedeek_model_io::{inspect_model_path, CheckpointSource, PackedLinear};
use xedeek_runtime::api::{
    EmbeddingEngine, EmbeddingModelInfo, EmbeddingRequest, EmbeddingResponse, InferenceError,
};

use crate::linear_dispatch::cpu_dense::HostLinearWeight;
use crate::EngineError;

/// Query block size for tiled causal self-attention (`O(ATTN_Q_TILE * seq_len)` scratch).
const ATTN_Q_TILE: usize = 64;

enum CpuLinearWeight {
    Quant(HostLinearWeight),
    PackedF32(PackedSgemmWeights),
}

impl CpuLinearWeight {
    fn out_features(&self) -> usize {
        match self {
            Self::Quant(w) => w.out_features(),
            Self::PackedF32(w) => w.n(),
        }
    }

    fn in_features(&self) -> usize {
        match self {
            Self::Quant(w) => w.in_features(),
            Self::PackedF32(w) => w.k(),
        }
    }

    fn format_label(&self) -> &'static str {
        match self {
            Self::Quant(w) => w.format_name(),
            Self::PackedF32(_) => "F32_SGEMM",
        }
    }

    fn from_packed(packed: PackedLinear) -> Result<Self, EngineError> {
        let rows = packed.rows();
        let cols = packed.cols();
        match packed {
            PackedLinear::W4a16 { .. }
            | PackedLinear::W4a16G32Asym { .. }
            | PackedLinear::Q8 { .. }
            | PackedLinear::Nvfp4 { .. } => Ok(Self::Quant(HostLinearWeight::try_from(packed)?)),
            PackedLinear::F16 { weights, .. } => {
                let f32_w = decode_f16_le_to_f32(&weights, rows * cols)?;
                Ok(Self::PackedF32(PackedSgemmWeights::pack(
                    &f32_w, rows, cols,
                )))
            }
            PackedLinear::Mxfp8 { qw, sc, .. } => {
                let f32_w = dequantize_unpack_mxfp8_g32(&qw, &sc, rows, cols)?;
                Ok(Self::PackedF32(PackedSgemmWeights::pack(
                    &f32_w, rows, cols,
                )))
            }
            PackedLinear::Q6k { qw, sc, .. } => {
                let f32_w = dequantize_unpack_q6_k(&qw, &sc, rows, cols)?;
                Ok(Self::PackedF32(PackedSgemmWeights::pack(
                    &f32_w, rows, cols,
                )))
            }
            PackedLinear::Q5k { qw, sc, .. } => {
                let f32_w = dequantize_unpack_q5_k(&qw, &sc, rows, cols)?;
                Ok(Self::PackedF32(PackedSgemmWeights::pack(
                    &f32_w, rows, cols,
                )))
            }
            PackedLinear::LowBit { dtype, qw, sc, .. } => {
                let dec = match dtype {
                    TensorDType::Iq4Xs => decode_iq4_xs_tile_blk,
                    TensorDType::Q3K => decode_q3_k_tile_blk,
                    TensorDType::Iq3Xxs => decode_iq3_xxs_tile_blk,
                    TensorDType::Iq3S => decode_iq3_s_tile_blk,
                    other => {
                        return Err(EngineError::InvalidInput(format!(
                            "unsupported LowBit embedding weight dtype {other:?}"
                        )));
                    }
                };
                let spec = dtype.quant_spec().ok_or_else(|| {
                    EngineError::InvalidInput(format!("missing QuantSpec for {dtype:?}"))
                })?;
                let f32_w = dequantize_unpack_lowbit(
                    &qw,
                    &sc,
                    (rows, cols),
                    (spec.u32_per_tile_group, spec.scale_elems_per_tile_group),
                    dec,
                )?;
                Ok(Self::PackedF32(PackedSgemmWeights::pack(
                    &f32_w, rows, cols,
                )))
            }
        }
    }

    fn forward(
        &self,
        cpu: &CpuMoeEngine,
        x_f32: &[f32],
        x_f16_scratch: &mut Vec<u16>,
        m: usize,
        bias: Option<&[f32]>,
        out: &mut [f32],
    ) -> Result<(), EngineError> {
        let (n, k) = (self.out_features(), self.in_features());
        match self {
            Self::PackedF32(packed) => {
                cpu.sgemm_nt_packed_f32(packed, x_f32, m, bias, out)?;
            }
            Self::Quant(w) => {
                let need = m * k;
                x_f16_scratch.resize(need, 0);
                for (dst, &src) in x_f16_scratch[..need].iter_mut().zip(&x_f32[..need]) {
                    *dst = f32_to_f16_bits(src);
                }
                cpu.dense_linear_f32(w.as_view(), &x_f16_scratch[..need], m, n, k, out)?;
                if let Some(b) = bias {
                    for row in 0..m {
                        let dst = &mut out[row * n..(row + 1) * n];
                        for (y, &bv) in dst.iter_mut().zip(b) {
                            *y += bv;
                        }
                    }
                }
            }
        }
        Ok(())
    }
}

struct CpuEmbedLayer {
    input_norm: Vec<f32>,
    q_proj: CpuLinearWeight,
    k_proj: CpuLinearWeight,
    v_proj: CpuLinearWeight,
    o_proj: CpuLinearWeight,
    q_bias: Option<Vec<f32>>,
    k_bias: Option<Vec<f32>>,
    v_bias: Option<Vec<f32>>,
    o_bias: Option<Vec<f32>>,
    q_norm: Option<Vec<f32>>,
    k_norm: Option<Vec<f32>>,
    post_attn_norm: Vec<f32>,
    gate_proj: CpuLinearWeight,
    up_proj: CpuLinearWeight,
    down_proj: CpuLinearWeight,
}

struct CpuEmbeddingInner {
    info: EmbeddingModelInfo,
    cfg: ModelConfig,
    inv_freq: Vec<f64>,
    rope_mscale: f64,
    embed_tokens_f16: Vec<u16>,
    layers: Vec<CpuEmbedLayer>,
    final_norm: Vec<f32>,
    cpu: CpuMoeEngine,
}

/// Pure-CPU (`0 B` GPU VRAM) causal transformer embedding runner implementing [`EmbeddingEngine`].
pub struct CpuEmbeddingEngine {
    inner: Arc<CpuEmbeddingInner>,
}

impl std::fmt::Debug for CpuEmbeddingEngine {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CpuEmbeddingEngine")
            .field("info", &self.inner.info)
            .field("num_layers", &self.inner.layers.len())
            .finish_non_exhaustive()
    }
}

impl CpuEmbeddingEngine {
    /// Loads a dense causal Safetensors or GGUF checkpoint strictly into host RAM (`0 B` GPU VRAM).
    ///
    /// `max_ctx_override` clamps the runtime maximum input length when provided; `num_threads = 0`
    /// selects the detected physical core count via [`CpuMoeEngine::try_new`].
    pub fn load(
        model_id: impl Into<String>,
        model_path: impl AsRef<Path>,
        max_ctx_override: Option<usize>,
        num_threads: usize,
    ) -> Result<Self, EngineError> {
        let model_id = model_id.into();
        let path = model_path.as_ref();
        let manifest = inspect_model_path(path)?;
        let cfg = manifest.config;
        validate_causal_embedding_arch(&cfg, manifest.family)?;

        let source = CheckpointSource::open(path)?;
        let hidden = cfg.hidden_size as usize;
        let vocab = cfg.vocab_size as usize;
        let n_layers = cfg.num_hidden_layers as usize;

        let (_, embed_bytes) = source.load_embed_tokens_f16()?;
        let embed_tokens_f16 = decode_u16_le_checked(&embed_bytes, vocab * hidden, "embed_tokens")?;

        let mut layers = Vec::with_capacity(n_layers);
        for l in 0..n_layers {
            layers.push(load_embed_layer(
                &source,
                &cfg,
                &manifest.layer_prefix,
                l,
                manifest.fp8_block_size,
            )?);
        }
        let final_norm = load_final_norm(&source, &manifest.layer_prefix, hidden, false)?;

        let rot_dim = if cfg.mixer.partial_rotary_dim > 0 {
            cfg.mixer.partial_rotary_dim as usize
        } else {
            cfg.head_dim as usize
        };
        let (inv_freq, rope_mscale) = compute_rope_inv_freq_with_freqs(
            rot_dim,
            cfg.rope_theta,
            cfg.mixer.rope_yarn,
            cfg.mixer.rope_llama3,
            cfg.mixer.rope_freqs.as_deref(),
        )?;

        let max_pos = cfg.max_position_embeddings as usize;
        let max_ctx = max_ctx_override
            .filter(|&v| v > 0)
            .map_or(max_pos, |v| v.min(max_pos));
        let weight_precision = layers
            .first()
            .map_or("F32_SGEMM", |l| l.q_proj.format_label())
            .to_owned();
        let cpu = CpuMoeEngine::try_new(num_threads)?;

        let info = EmbeddingModelInfo {
            model_id,
            hidden_size: hidden,
            max_ctx,
            weight_precision,
            vram_used_bytes: 0,
        };
        Ok(Self {
            inner: Arc::new(CpuEmbeddingInner {
                info,
                cfg,
                inv_freq,
                rope_mscale,
                embed_tokens_f16,
                layers,
                final_norm,
                cpu,
            }),
        })
    }

    /// Synchronous embedding pass for direct unit testing and offline benchmarking.
    pub fn embed_sync(&self, req: &EmbeddingRequest) -> Result<EmbeddingResponse, InferenceError> {
        self.inner.embed_batch(req)
    }
}

#[async_trait]
impl EmbeddingEngine for CpuEmbeddingEngine {
    fn info(&self) -> EmbeddingModelInfo {
        self.inner.info.clone()
    }

    async fn embed(&self, req: EmbeddingRequest) -> Result<EmbeddingResponse, InferenceError> {
        let inner = Arc::clone(&self.inner);
        tokio::task::spawn_blocking(move || inner.embed_batch(&req))
            .await
            .map_err(|e| InferenceError::Execution(format!("CPU embedding task panicked: {e}")))?
    }
}

/// Applies optional Matryoshka Representation Learning (MRL) truncation (`1..=hidden.len()`)
/// followed by zero-norm-safe L2 normalization (never producing `NaN`).
pub fn finalize_embedding(
    last_hidden: &[f32],
    dimensions: Option<usize>,
) -> Result<Vec<f32>, InferenceError> {
    let hidden = last_hidden.len();
    if hidden == 0 {
        return Err(InferenceError::InvalidRequest(
            "embedding hidden vector must be non-empty".into(),
        ));
    }
    let target_dim = match dimensions {
        Some(d) if d == 0 || d > hidden => {
            return Err(InferenceError::InvalidRequest(format!(
                "`dimensions` must be between 1 and {hidden} (got {d})"
            )));
        }
        Some(d) => d,
        None => hidden,
    };
    let mut out = last_hidden[..target_dim].to_vec();
    let norm_sq: f64 = out.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
    let norm = norm_sq.sqrt();
    if norm > 0.0 && norm.is_finite() {
        for v in &mut out {
            *v = (f64::from(*v) / norm) as f32;
        }
    }
    Ok(out)
}

impl CpuEmbeddingInner {
    fn embed_batch(&self, req: &EmbeddingRequest) -> Result<EmbeddingResponse, InferenceError> {
        if req.token_ids.is_empty() {
            return Err(InferenceError::InvalidRequest(
                "`input` must contain at least one item".into(),
            ));
        }
        let hidden = self.cfg.hidden_size as usize;
        if let Some(d) = req.dimensions {
            if d == 0 || d > hidden {
                return Err(InferenceError::InvalidRequest(format!(
                    "`dimensions` must be between 1 and {hidden} (got {d})"
                )));
            }
        }
        let vocab = self.cfg.vocab_size as usize;
        let max_ctx = self.info.max_ctx;
        let mut prompt_tokens = 0usize;
        for (idx, seq) in req.token_ids.iter().enumerate() {
            if seq.is_empty() {
                return Err(InferenceError::InvalidRequest(format!(
                    "embedding input at index {idx} must be non-empty"
                )));
            }
            if seq.len() > max_ctx {
                return Err(InferenceError::InvalidRequest(format!(
                    "embedding input at index {idx} has {} tokens, exceeding max_ctx {max_ctx}",
                    seq.len()
                )));
            }
            if let Some(&bad) = seq.iter().find(|&&id| id < 0 || (id as usize) >= vocab) {
                return Err(InferenceError::InvalidRequest(format!(
                    "token ID {bad} at input index {idx} out of vocabulary range 0..{vocab}"
                )));
            }
            prompt_tokens = prompt_tokens.saturating_add(seq.len());
        }

        let mut embeddings = Vec::with_capacity(req.token_ids.len());
        for seq in &req.token_ids {
            let last_hidden = self
                .forward_last_hidden(seq)
                .map_err(EngineError::into_server_error)?;
            embeddings.push(finalize_embedding(&last_hidden, req.dimensions)?);
        }
        Ok(EmbeddingResponse {
            embeddings,
            prompt_tokens,
        })
    }

    fn forward_last_hidden(&self, tokens: &[i32]) -> Result<Vec<f32>, EngineError> {
        let seq_len = tokens.len();
        let hidden = self.cfg.hidden_size as usize;
        let eps = self.cfg.rms_norm_eps;
        let isa = self.cpu.active_isa();

        let mut x = vec![0.0f32; seq_len * hidden];
        for (t, &tok) in tokens.iter().enumerate() {
            let src =
                &self.embed_tokens_f16[(tok as usize) * hidden..((tok as usize) + 1) * hidden];
            let dst = &mut x[t * hidden..(t + 1) * hidden];
            for (d, &bits) in dst.iter_mut().zip(src) {
                *d = f16_bits_to_f32(bits);
            }
        }

        let mut work = ForwardWorkspace::new(&self.cfg, seq_len);
        for layer in &self.layers {
            self.run_layer(layer, isa, seq_len, &mut x, &mut work)?;
        }

        // Last-token pooling: apply final RMSNorm only to the final token's hidden state.
        let last_in = &x[(seq_len - 1) * hidden..seq_len * hidden];
        let mut last_out = vec![0.0f32; hidden];
        rms_norm_f32(isa, last_in, &self.final_norm, eps, 0.0, &mut last_out)?;
        Ok(last_out)
    }

    fn run_layer(
        &self,
        layer: &CpuEmbedLayer,
        isa: CpuIsa,
        seq_len: usize,
        x: &mut [f32],
        w: &mut ForwardWorkspace,
    ) -> Result<(), EngineError> {
        let hidden = self.cfg.hidden_size as usize;
        let n_heads = self.cfg.num_attention_heads as usize;
        let n_kv_heads = self.cfg.num_key_value_heads as usize;
        let head_dim = self.cfg.head_dim as usize;
        let eps = self.cfg.rms_norm_eps;

        rms_norm_rows(
            isa,
            x,
            &layer.input_norm,
            seq_len,
            hidden,
            eps,
            &mut w.normed,
        )?;
        layer.q_proj.forward(
            &self.cpu,
            &w.normed,
            &mut w.x_f16,
            seq_len,
            layer.q_bias.as_deref(),
            &mut w.q,
        )?;
        layer.k_proj.forward(
            &self.cpu,
            &w.normed,
            &mut w.x_f16,
            seq_len,
            layer.k_bias.as_deref(),
            &mut w.k,
        )?;
        layer.v_proj.forward(
            &self.cpu,
            &w.normed,
            &mut w.x_f16,
            seq_len,
            layer.v_bias.as_deref(),
            &mut w.v,
        )?;

        if let (Some(qw), Some(kw)) = (&layer.q_norm, &layer.k_norm) {
            apply_head_rmsnorm(isa, &mut w.q, qw, seq_len * n_heads, head_dim, eps)?;
            apply_head_rmsnorm(isa, &mut w.k, kw, seq_len * n_kv_heads, head_dim, eps)?;
        }

        let rope = RopeApplyCfg {
            inv_freq: &self.inv_freq,
            mscale: self.rope_mscale,
            head_dim,
            interleave: self.cfg.mixer.rope_interleave,
        };
        apply_rope_rows(&mut w.q, seq_len, n_heads, &rope);
        apply_rope_rows(&mut w.k, seq_len, n_kv_heads, &rope);

        causal_gqa_attention(
            isa,
            &w.q,
            &w.k,
            &w.v,
            &mut w.attn_out,
            &mut w.attn_scratch,
            CausalGqaDims {
                seq_len,
                n_heads,
                n_kv_heads,
                head_dim,
                swa_window: self.cfg.mixer.swa_window_size as usize,
            },
        );

        layer.o_proj.forward(
            &self.cpu,
            &w.attn_out,
            &mut w.x_f16,
            seq_len,
            layer.o_bias.as_deref(),
            &mut w.proj,
        )?;
        add_in_place(x, &w.proj);
        self.run_layer_mlp(layer, isa, seq_len, x, w)
    }

    fn run_layer_mlp(
        &self,
        layer: &CpuEmbedLayer,
        isa: CpuIsa,
        seq_len: usize,
        x: &mut [f32],
        w: &mut ForwardWorkspace,
    ) -> Result<(), EngineError> {
        let hidden = self.cfg.hidden_size as usize;
        let eps = self.cfg.rms_norm_eps;
        rms_norm_rows(
            isa,
            x,
            &layer.post_attn_norm,
            seq_len,
            hidden,
            eps,
            &mut w.normed,
        )?;
        layer.gate_proj.forward(
            &self.cpu,
            &w.normed,
            &mut w.x_f16,
            seq_len,
            None,
            &mut w.gate,
        )?;
        layer
            .up_proj
            .forward(&self.cpu, &w.normed, &mut w.x_f16, seq_len, None, &mut w.up)?;
        for (g, &u) in w.gate.iter_mut().zip(&w.up) {
            *g = (*g / (1.0 + (-*g).exp())) * u;
        }
        layer
            .down_proj
            .forward(&self.cpu, &w.gate, &mut w.x_f16, seq_len, None, &mut w.proj)?;
        add_in_place(x, &w.proj);
        Ok(())
    }
}

struct ForwardWorkspace {
    normed: Vec<f32>,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    attn_out: Vec<f32>,
    proj: Vec<f32>,
    gate: Vec<f32>,
    up: Vec<f32>,
    x_f16: Vec<u16>,
    attn_scratch: AttnScratch,
}

impl ForwardWorkspace {
    fn new(cfg: &ModelConfig, seq_len: usize) -> Self {
        let hidden = cfg.hidden_size as usize;
        let head_dim = cfg.head_dim as usize;
        let q_dim = (cfg.num_attention_heads as usize) * head_dim;
        let kv_dim = (cfg.num_key_value_heads as usize) * head_dim;
        let inter = cfg.intermediate_size as usize;
        Self {
            normed: vec![0.0f32; seq_len * hidden],
            q: vec![0.0f32; seq_len * q_dim],
            k: vec![0.0f32; seq_len * kv_dim],
            v: vec![0.0f32; seq_len * kv_dim],
            attn_out: vec![0.0f32; seq_len * q_dim],
            proj: vec![0.0f32; seq_len * hidden],
            gate: vec![0.0f32; seq_len * inter],
            up: vec![0.0f32; seq_len * inter],
            x_f16: Vec::new(),
            attn_scratch: AttnScratch::new(seq_len, head_dim),
        }
    }
}

fn validate_causal_embedding_arch(
    cfg: &ModelConfig,
    family: ModelFamily,
) -> Result<(), EngineError> {
    if family != ModelFamily::Qwen3Dense
        || cfg.moe.num_experts > 0
        || cfg.mixer.full_attn_stride > 0
        || cfg.mixer.q_lora_rank > 0
    {
        return Err(EngineError::InvalidInput(format!(
            "CPU embedding runner supports dense causal transformers (`Qwen3`/`Qwen2`/`Llama`/`Mistral`); got family {family:?}"
        )));
    }
    if cfg.num_attention_heads == 0
        || cfg.num_key_value_heads == 0
        || !cfg
            .num_attention_heads
            .is_multiple_of(cfg.num_key_value_heads)
    {
        return Err(EngineError::InvalidInput(
            "invalid GQA head counts for CPU embedding runner".into(),
        ));
    }
    Ok(())
}

fn decode_u16_le_checked(
    bytes: &[u8],
    expected: usize,
    label: &str,
) -> Result<Vec<u16>, EngineError> {
    if bytes.len() != expected * 2 {
        return Err(EngineError::InvalidInput(format!(
            "{label} byte length {} != expected {}",
            bytes.len(),
            expected * 2
        )));
    }
    Ok(bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&b| u16::from_le_bytes(b))
        .collect())
}

fn decode_f16_le_to_f32(bytes: &[u8], expected: usize) -> Result<Vec<f32>, EngineError> {
    if bytes.len() != expected * 2 {
        return Err(EngineError::InvalidInput(format!(
            "F16 weight byte length {} != expected {}",
            bytes.len(),
            expected * 2
        )));
    }
    Ok(bytes
        .as_chunks::<2>()
        .0
        .iter()
        .map(|&b| f16::from_bits(u16::from_le_bytes(b)).to_f32())
        .collect())
}

fn load_cpu_linear(
    source: &CheckpointSource,
    prefix: &str,
    expected_rows: usize,
    expected_cols: usize,
    fp8_block: (usize, usize),
) -> Result<CpuLinearWeight, EngineError> {
    let probed = source.probe_linear_dtype(prefix, TensorDType::F16)?;
    let weight = if probed == TensorDType::F16 {
        if let Some(st) = source.as_safetensors() {
            let key = format!("{prefix}.weight");
            if st.has(&key) {
                let (shape, vals) = st.load_f32(&key)?;
                if shape.as_slice() != [expected_rows, expected_cols] {
                    return Err(EngineError::InvalidInput(format!(
                        "{key} shape {shape:?} != expected [{expected_rows}, {expected_cols}]"
                    )));
                }
                CpuLinearWeight::PackedF32(PackedSgemmWeights::pack(
                    &vals,
                    expected_rows,
                    expected_cols,
                ))
            } else {
                CpuLinearWeight::from_packed(source.load_linear(
                    prefix,
                    TensorDType::F16,
                    fp8_block,
                )?)?
            }
        } else {
            CpuLinearWeight::from_packed(source.load_linear(
                prefix,
                TensorDType::F16,
                fp8_block,
            )?)?
        }
    } else {
        CpuLinearWeight::from_packed(source.load_linear(prefix, TensorDType::F16, fp8_block)?)?
    };

    if weight.out_features() != expected_rows || weight.in_features() != expected_cols {
        return Err(EngineError::InvalidInput(format!(
            "{prefix} dims [{}, {}] != expected [{expected_rows}, {expected_cols}]",
            weight.out_features(),
            weight.in_features()
        )));
    }
    Ok(weight)
}

fn load_final_norm(
    source: &CheckpointSource,
    layer_prefix: &str,
    hidden: usize,
    zero_centered: bool,
) -> Result<Vec<f32>, EngineError> {
    let candidates: [&str; 3] = if layer_prefix == "layers." {
        [
            "norm.weight",
            "model.norm.weight",
            "model.language_model.norm.weight",
        ]
    } else if layer_prefix == "model.language_model.layers." {
        [
            "model.language_model.norm.weight",
            "model.norm.weight",
            "norm.weight",
        ]
    } else {
        [
            "model.norm.weight",
            "norm.weight",
            "model.language_model.norm.weight",
        ]
    };
    let key = source.find_first(&candidates).unwrap_or(candidates[0]);
    let w = source.load_norm_f32(key, zero_centered)?;
    if w.len() != hidden {
        return Err(EngineError::InvalidInput(format!(
            "{key} len {} != hidden_size {hidden}",
            w.len()
        )));
    }
    Ok(w)
}

fn load_embed_layer(
    source: &CheckpointSource,
    cfg: &ModelConfig,
    layer_prefix: &str,
    l: usize,
    fp8_block: (usize, usize),
) -> Result<CpuEmbedLayer, EngineError> {
    let hidden = cfg.hidden_size as usize;
    let q_dim = (cfg.num_attention_heads * cfg.head_dim) as usize;
    let kv_dim = (cfg.num_key_value_heads * cfg.head_dim) as usize;
    let head_dim = cfg.head_dim as usize;
    let inter = cfg.intermediate_size as usize;
    let zc = false;
    let p = format!("{layer_prefix}{l}");

    let q_pfx = format!("{p}.self_attn.q_proj");
    let k_pfx = format!("{p}.self_attn.k_proj");
    let v_pfx = format!("{p}.self_attn.v_proj");
    let o_pfx = format!("{p}.self_attn.o_proj");

    let (q_bias, k_bias, v_bias) =
        if let Some(raw_qkv_b) = source.load_fused_qkv_bias_f16(&q_pfx, &k_pfx, &v_pfx)? {
            let all = decode_f16_le_to_f32(&raw_qkv_b, q_dim + 2 * kv_dim)?;
            (
                Some(all[..q_dim].to_vec()),
                Some(all[q_dim..q_dim + kv_dim].to_vec()),
                Some(all[q_dim + kv_dim..].to_vec()),
            )
        } else {
            (None, None, None)
        };
    let o_bias_key = format!("{o_pfx}.bias");
    let o_bias = if source.has(&o_bias_key) {
        let (_, vals) = source.load_f32(&o_bias_key)?;
        if vals.len() != hidden {
            return Err(EngineError::InvalidInput(format!(
                "{o_bias_key} len {} != hidden_size {hidden}",
                vals.len()
            )));
        }
        Some(vals)
    } else {
        None
    };

    let (q_norm, k_norm) = if cfg.mixer.has_qk_norm {
        let qn = source.load_norm_f32(&format!("{p}.self_attn.q_norm.weight"), zc)?;
        let kn = source.load_norm_f32(&format!("{p}.self_attn.k_norm.weight"), zc)?;
        if qn.len() != head_dim || kn.len() != head_dim {
            return Err(EngineError::InvalidInput(format!(
                "layer {l} Q/K norm len ({}, {}) != head_dim {head_dim}",
                qn.len(),
                kn.len()
            )));
        }
        (Some(qn), Some(kn))
    } else {
        (None, None)
    };

    Ok(CpuEmbedLayer {
        input_norm: source.load_norm_f32(&format!("{p}.input_layernorm.weight"), zc)?,
        q_proj: load_cpu_linear(source, &q_pfx, q_dim, hidden, fp8_block)?,
        k_proj: load_cpu_linear(source, &k_pfx, kv_dim, hidden, fp8_block)?,
        v_proj: load_cpu_linear(source, &v_pfx, kv_dim, hidden, fp8_block)?,
        o_proj: load_cpu_linear(source, &o_pfx, hidden, q_dim, fp8_block)?,
        q_bias,
        k_bias,
        v_bias,
        o_bias,
        q_norm,
        k_norm,
        post_attn_norm: source
            .load_norm_f32(&format!("{p}.post_attention_layernorm.weight"), zc)?,
        gate_proj: load_cpu_linear(
            source,
            &format!("{p}.mlp.gate_proj"),
            inter,
            hidden,
            fp8_block,
        )?,
        up_proj: load_cpu_linear(
            source,
            &format!("{p}.mlp.up_proj"),
            inter,
            hidden,
            fp8_block,
        )?,
        down_proj: load_cpu_linear(
            source,
            &format!("{p}.mlp.down_proj"),
            hidden,
            inter,
            fp8_block,
        )?,
    })
}

fn rms_norm_rows(
    isa: CpuIsa,
    x: &[f32],
    weight: &[f32],
    rows: usize,
    width: usize,
    eps: f32,
    out: &mut [f32],
) -> Result<(), EngineError> {
    for r in 0..rows {
        let range = r * width..(r + 1) * width;
        rms_norm_f32(isa, &x[range.clone()], weight, eps, 0.0, &mut out[range])?;
    }
    Ok(())
}

fn apply_head_rmsnorm(
    isa: CpuIsa,
    buf: &mut [f32],
    weight: &[f32],
    num_vecs: usize,
    head_dim: usize,
    eps: f32,
) -> Result<(), EngineError> {
    let mut tmp = vec![0.0f32; head_dim];
    for i in 0..num_vecs {
        let slice = &mut buf[i * head_dim..(i + 1) * head_dim];
        rms_norm_f32(isa, slice, weight, eps, 0.0, &mut tmp)?;
        slice.copy_from_slice(&tmp);
    }
    Ok(())
}

struct RopeApplyCfg<'a> {
    inv_freq: &'a [f64],
    mscale: f64,
    head_dim: usize,
    interleave: bool,
}

fn apply_rope_rows(buf: &mut [f32], seq_len: usize, num_heads: usize, cfg: &RopeApplyCfg<'_>) {
    let half = cfg.inv_freq.len();
    for pos in 0..seq_len {
        let p = pos as f64;
        for h in 0..num_heads {
            let head = &mut buf[(pos * num_heads + h) * cfg.head_dim..][..cfg.head_dim];
            for (i, &freq) in cfg.inv_freq.iter().enumerate() {
                let ang = p * freq;
                let c = (ang.cos() * cfg.mscale) as f32;
                let s = (ang.sin() * cfg.mscale) as f32;
                let (i0, i1) = if cfg.interleave {
                    (2 * i, 2 * i + 1)
                } else {
                    (i, i + half)
                };
                let (x0, x1) = (head[i0], head[i1]);
                head[i0] = x0 * c - x1 * s;
                head[i1] = x1 * c + x0 * s;
            }
        }
    }
}

struct AttnScratch {
    q_h: Vec<f32>,
    k_h: Vec<f32>,
    v_h: Vec<f32>,
    o_h: Vec<f32>,
    scores: Vec<f32>,
}

impl AttnScratch {
    fn new(seq_len: usize, head_dim: usize) -> Self {
        Self {
            q_h: vec![0.0f32; seq_len * head_dim],
            k_h: vec![0.0f32; seq_len * head_dim],
            v_h: vec![0.0f32; seq_len * head_dim],
            o_h: vec![0.0f32; seq_len * head_dim],
            scores: vec![0.0f32; ATTN_Q_TILE.min(seq_len) * seq_len],
        }
    }
}

#[derive(Clone, Copy)]
struct CausalGqaDims {
    seq_len: usize,
    n_heads: usize,
    n_kv_heads: usize,
    head_dim: usize,
    swa_window: usize,
}

fn causal_gqa_attention(
    isa: CpuIsa,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    out: &mut [f32],
    sc: &mut AttnScratch,
    dims: CausalGqaDims,
) {
    let heads_per_kv = dims.n_heads / dims.n_kv_heads;
    let scale = 1.0f32 / (dims.head_dim as f32).sqrt();
    let q_stride = dims.n_heads * dims.head_dim;
    let kv_stride = dims.n_kv_heads * dims.head_dim;

    for kv_h in 0..dims.n_kv_heads {
        for t in 0..dims.seq_len {
            let k_src = &k[t * kv_stride + kv_h * dims.head_dim..][..dims.head_dim];
            let v_src = &v[t * kv_stride + kv_h * dims.head_dim..][..dims.head_dim];
            sc.k_h[t * dims.head_dim..(t + 1) * dims.head_dim].copy_from_slice(k_src);
            sc.v_h[t * dims.head_dim..(t + 1) * dims.head_dim].copy_from_slice(v_src);
        }

        for q_h in (kv_h * heads_per_kv)..((kv_h + 1) * heads_per_kv) {
            for t in 0..dims.seq_len {
                let q_src = &q[t * q_stride + q_h * dims.head_dim..][..dims.head_dim];
                sc.q_h[t * dims.head_dim..(t + 1) * dims.head_dim].copy_from_slice(q_src);
            }

            let mut q0 = 0usize;
            while q0 < dims.seq_len {
                let bm = ATTN_Q_TILE.min(dims.seq_len - q0);
                let kv_len = q0 + bm;
                let scores_slice = &mut sc.scores[..bm * kv_len];
                sgemm_nt_rowmajor_isa(
                    isa,
                    &sc.q_h[q0 * dims.head_dim..(q0 + bm) * dims.head_dim],
                    &sc.k_h[..kv_len * dims.head_dim],
                    bm,
                    kv_len,
                    dims.head_dim,
                    scale,
                    scores_slice,
                );
                for r in 0..bm {
                    let pos = q0 + r;
                    let row = &mut scores_slice[r * kv_len..(r + 1) * kv_len];
                    let min_k = if dims.swa_window > 0 {
                        pos.saturating_sub(dims.swa_window - 1)
                    } else {
                        0
                    };
                    let mut max_v = f32::NEG_INFINITY;
                    for (j, s) in row.iter_mut().enumerate() {
                        if j < min_k || j > pos {
                            *s = f32::NEG_INFINITY;
                        } else if *s > max_v {
                            max_v = *s;
                        }
                    }
                    let mut denom = 0.0f32;
                    for s in row.iter_mut() {
                        if s.is_finite() {
                            *s = (*s - max_v).exp();
                            denom += *s;
                        } else {
                            *s = 0.0;
                        }
                    }
                    let inv = if denom > 0.0 { 1.0 / denom } else { 0.0 };
                    for s in row.iter_mut() {
                        *s *= inv;
                    }
                }
                sgemm_nn_rowmajor_isa(
                    isa,
                    scores_slice,
                    &sc.v_h[..kv_len * dims.head_dim],
                    bm,
                    dims.head_dim,
                    kv_len,
                    &mut sc.o_h[q0 * dims.head_dim..(q0 + bm) * dims.head_dim],
                );
                q0 += bm;
            }

            for t in 0..dims.seq_len {
                let dst = &mut out[t * q_stride + q_h * dims.head_dim..][..dims.head_dim];
                dst.copy_from_slice(&sc.o_h[t * dims.head_dim..(t + 1) * dims.head_dim]);
            }
        }
    }
}

fn add_in_place(dst: &mut [f32], src: &[f32]) {
    for (d, &s) in dst.iter_mut().zip(src) {
        *d += s;
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::fs;
    use std::path::Path;

    use super::*;
    use crate::cpu_ref::{write_synthetic_hf_dir, TinyRefConfig};
    use xedeek_core::quant::q8::quantize_pack_q8_g128;
    use xedeek_model_io::{write_safetensors, SafetensorsLoader, SafetensorsOutputTensor};

    fn ref_rms(v: &[f32], w: &[f32], eps: f32) -> Vec<f32> {
        let ss: f64 = v.iter().map(|&x| f64::from(x) * f64::from(x)).sum();
        let inv = (1.0 / (ss / (v.len() as f64) + f64::from(eps)).sqrt()) as f32;
        v.iter().zip(w).map(|(&x, &wi)| x * inv * wi).collect()
    }

    fn ref_mv(w: &[f32], x: &[f32], r: usize, c: usize) -> Vec<f32> {
        (0..r)
            .map(|i| {
                (0..c)
                    .map(|j| f64::from(w[i * c + j]) * f64::from(x[j]))
                    .sum::<f64>() as f32
            })
            .collect()
    }

    fn ref_rope(v: &mut [f32], heads: usize, hd: usize, pos: usize, theta: f32) {
        let half = hd / 2;
        for head_i in 0..heads {
            let sl = &mut v[head_i * hd..(head_i + 1) * hd];
            for i in 0..half {
                let freq = 1.0 / f64::from(theta).powf((2 * i) as f64 / (hd as f64));
                let ang = (pos as f64) * freq;
                let (c, s) = (ang.cos() as f32, ang.sin() as f32);
                let (x0, x1) = (sl[i], sl[i + half]);
                sl[i] = x0 * c - x1 * s;
                sl[i + half] = x1 * c + x0 * s;
            }
        }
    }

    fn ref_gqa_pos(
        qs: &[Vec<f32>],
        ks: &[Vec<f32>],
        vs: &[Vec<f32>],
        pos: usize,
        (nh, nkv, hd): (usize, usize, usize),
    ) -> Vec<f32> {
        let scale = 1.0 / (hd as f32).sqrt();
        let hpk = nh / nkv;
        let mut ao = vec![0.0f32; nh * hd];
        for hi in 0..nh {
            let kvh = hi / hpk;
            let qh = &qs[pos][hi * hd..(hi + 1) * hd];
            let mut sc: Vec<f32> = (0..=pos)
                .map(|j| {
                    let kh = &ks[j][kvh * hd..(kvh + 1) * hd];
                    qh.iter().zip(kh).map(|(&a, &b)| a * b).sum::<f32>() * scale
                })
                .collect();
            let m = sc.iter().copied().fold(f32::NEG_INFINITY, f32::max);
            let d: f32 = sc.iter().map(|&s| (s - m).exp()).sum();
            for s in &mut sc {
                *s = (*s - m).exp() / d;
            }
            for j in 0..=pos {
                let vh = &vs[j][kvh * hd..(kvh + 1) * hd];
                for c in 0..hd {
                    ao[hi * hd + c] += sc[j] * vh[c];
                }
            }
        }
        ao
    }

    fn ref_last_hidden_from_hf(dir: &Path, tokens: &[i32]) -> Vec<f32> {
        let manifest = inspect_model_path(dir).unwrap();
        let cfg = manifest.config;
        let loader = SafetensorsLoader::open(dir).unwrap();
        let (h, nh, nkv, hd, inter) = (
            cfg.hidden_size as usize,
            cfg.num_attention_heads as usize,
            cfg.num_key_value_heads as usize,
            cfg.head_dim as usize,
            cfg.intermediate_size as usize,
        );
        let (kv_dim, eps, theta) = (nkv * hd, cfg.rms_norm_eps, cfg.rope_theta);

        let emb_key = loader
            .find_first(&["model.embed_tokens.weight", "embed_tokens.weight"])
            .unwrap();
        let (_, emb) = loader.load_f32(emb_key).unwrap();
        let norm_key = loader
            .find_first(&["model.norm.weight", "norm.weight"])
            .unwrap();
        let (_, final_norm) = loader.load_f32(norm_key).unwrap();

        let seq_len = tokens.len();
        let mut xs: Vec<Vec<f32>> = tokens
            .iter()
            .map(|&t| emb[(t as usize) * h..((t as usize) + 1) * h].to_vec())
            .collect();

        for l in 0..(cfg.num_hidden_layers as usize) {
            let p = format!("{}{l}", manifest.layer_prefix);
            let (_, in_n) = loader
                .load_f32(&format!("{p}.input_layernorm.weight"))
                .unwrap();
            let (_, wq) = loader
                .load_f32(&format!("{p}.self_attn.q_proj.weight"))
                .unwrap();
            let (_, wk) = loader
                .load_f32(&format!("{p}.self_attn.k_proj.weight"))
                .unwrap();
            let (_, wv) = loader
                .load_f32(&format!("{p}.self_attn.v_proj.weight"))
                .unwrap();
            let (_, wo) = loader
                .load_f32(&format!("{p}.self_attn.o_proj.weight"))
                .unwrap();
            let (_, qn) = loader
                .load_f32(&format!("{p}.self_attn.q_norm.weight"))
                .unwrap();
            let (_, kn) = loader
                .load_f32(&format!("{p}.self_attn.k_norm.weight"))
                .unwrap();
            let (_, post_n) = loader
                .load_f32(&format!("{p}.post_attention_layernorm.weight"))
                .unwrap();
            let (_, wg) = loader
                .load_f32(&format!("{p}.mlp.gate_proj.weight"))
                .unwrap();
            let (_, wu) = loader.load_f32(&format!("{p}.mlp.up_proj.weight")).unwrap();
            let (_, wd) = loader
                .load_f32(&format!("{p}.mlp.down_proj.weight"))
                .unwrap();

            let (mut qs, mut ks, mut vs) = (
                Vec::with_capacity(seq_len),
                Vec::with_capacity(seq_len),
                Vec::with_capacity(seq_len),
            );
            for (pos, x) in xs.iter().enumerate() {
                let nx = ref_rms(x, &in_n, eps);
                let (mut q, mut k, v) = (
                    ref_mv(&wq, &nx, nh * hd, h),
                    ref_mv(&wk, &nx, kv_dim, h),
                    ref_mv(&wv, &nx, kv_dim, h),
                );
                for hi in 0..nh {
                    let r = ref_rms(&q[hi * hd..(hi + 1) * hd], &qn, eps);
                    q[hi * hd..(hi + 1) * hd].copy_from_slice(&r);
                }
                for hi in 0..nkv {
                    let r = ref_rms(&k[hi * hd..(hi + 1) * hd], &kn, eps);
                    k[hi * hd..(hi + 1) * hd].copy_from_slice(&r);
                }
                ref_rope(&mut q, nh, hd, pos, theta);
                ref_rope(&mut k, nkv, hd, pos, theta);
                qs.push(q);
                ks.push(k);
                vs.push(v);
            }
            for (pos, x_pos) in xs.iter_mut().enumerate().take(seq_len) {
                let ao = ref_gqa_pos(&qs, &ks, &vs, pos, (nh, nkv, hd));
                add_in_place(x_pos, &ref_mv(&wo, &ao, h, nh * hd));
                let nx = ref_rms(x_pos, &post_n, eps);
                let (g, u) = (ref_mv(&wg, &nx, inter, h), ref_mv(&wu, &nx, inter, h));
                let mid: Vec<f32> = g
                    .iter()
                    .zip(&u)
                    .map(|(&gv, &uv)| (gv / (1.0 + (-gv).exp())) * uv)
                    .collect();
                add_in_place(x_pos, &ref_mv(&wd, &mid, h, inter));
            }
        }
        ref_rms(&xs[seq_len - 1], &final_norm, eps)
    }

    fn strip_model_prefix_safetensors(src_dir: &Path, dst_dir: &Path) {
        fs::create_dir_all(dst_dir).unwrap();
        fs::copy(src_dir.join("config.json"), dst_dir.join("config.json")).unwrap();
        let loader = SafetensorsLoader::open(src_dir).unwrap();
        let mut owned = Vec::new();
        for name in loader.tensor_names() {
            if name == "lm_head.weight" {
                continue;
            }
            let (info, raw) = loader.load_raw_bytes(&name).unwrap();
            let stripped = name.strip_prefix("model.").unwrap_or(&name).to_owned();
            owned.push((stripped, info.dtype, info.shape, raw));
        }
        let mut out = BTreeMap::new();
        for (name, dtype, shape, raw) in &owned {
            let dt: &'static str = match dtype.as_str() {
                "F16" => "F16",
                "BF16" => "BF16",
                _ => "F32",
            };
            out.insert(
                name.clone(),
                SafetensorsOutputTensor {
                    dtype: dt,
                    shape: shape.clone(),
                    data: raw.as_slice(),
                },
            );
        }
        write_safetensors(dst_dir.join("model.safetensors"), &out, None).unwrap();
    }

    fn assert_vec_parity(got: &[f32], want: &[f32], tol: f32) {
        assert_eq!(got.len(), want.len());
        let max_diff = got
            .iter()
            .zip(want)
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_diff <= tol, "max_diff {max_diff} > tol {tol}");
        let norm: f32 = got.iter().map(|&v| v * v).sum::<f32>().sqrt();
        assert!(
            (norm - 1.0).abs() < 1e-5,
            "expected unit L2 norm, got {norm}"
        );
    }

    #[test]
    fn finalize_embedding_slices_before_l2_norm_and_handles_zero_norm() {
        let raw = vec![3.0f32, 4.0, 12.0, 0.0];
        let full = finalize_embedding(&raw, None).unwrap();
        assert_eq!(full.len(), 4);
        assert!((full[0] - 3.0 / 13.0).abs() < 1e-6);
        assert!((full[1] - 4.0 / 13.0).abs() < 1e-6);
        assert!((full[2] - 12.0 / 13.0).abs() < 1e-6);

        // MRL truncation BEFORE L2 norm: [3.0, 4.0] -> [0.6, 0.8] (unit norm after slice!).
        let mrl = finalize_embedding(&raw, Some(2)).unwrap();
        assert_eq!(mrl.len(), 2);
        assert!((mrl[0] - 0.6).abs() < 1e-6);
        assert!((mrl[1] - 0.8).abs() < 1e-6);

        // Zero-norm vector must stay finite zeros (never NaN).
        let zeros = finalize_embedding(&[0.0, 0.0, 0.0], Some(2)).unwrap();
        assert_eq!(zeros, vec![0.0, 0.0]);

        // Out-of-bounds dimensions rejected cleanly.
        assert!(finalize_embedding(&raw, Some(0)).is_err());
        assert!(finalize_embedding(&raw, Some(5)).is_err());
    }

    #[test]
    fn cpu_embedding_matches_reference_for_prefixed_and_qwen3_unprefixed_safetensors() {
        let tmp = tempfile::tempdir().unwrap();
        let prefixed = tmp.path().join("prefixed");
        let unprefixed = tmp.path().join("qwen3_embed_unprefixed");
        let cfg = TinyRefConfig {
            tie_word_embeddings: true,
            ..TinyRefConfig::default()
        };
        write_synthetic_hf_dir(&prefixed, &cfg, 0xE4BE_D001).unwrap();
        strip_model_prefix_safetensors(&prefixed, &unprefixed);

        let eng_prefixed = CpuEmbeddingEngine::load("tiny-prefixed", &prefixed, None, 2).unwrap();
        let eng_unprefixed =
            CpuEmbeddingEngine::load("qwen3-embed-tiny", &unprefixed, Some(256), 2).unwrap();
        assert_eq!(eng_unprefixed.info().vram_used_bytes, 0);
        assert_eq!(eng_unprefixed.info().hidden_size, 128);
        assert_eq!(eng_unprefixed.info().max_ctx, 256);

        let batch = vec![vec![5, 19, 42, 7], vec![12, 99]];
        let req = EmbeddingRequest {
            token_ids: batch.clone(),
            dimensions: Some(64),
        };
        let out_prefixed = eng_prefixed.embed_sync(&req).unwrap();
        let out_unprefixed = eng_unprefixed.embed_sync(&req).unwrap();
        assert_eq!(out_unprefixed.prompt_tokens, 6);

        let want0 =
            finalize_embedding(&ref_last_hidden_from_hf(&prefixed, &batch[0]), Some(64)).unwrap();
        let want1 =
            finalize_embedding(&ref_last_hidden_from_hf(&prefixed, &batch[1]), Some(64)).unwrap();
        assert_vec_parity(&out_prefixed.embeddings[0], &want0, 2e-4);
        assert_vec_parity(&out_prefixed.embeddings[1], &want1, 2e-4);
        assert_vec_parity(&out_unprefixed.embeddings[0], &want0, 2e-4);
        assert_vec_parity(&out_unprefixed.embeddings[1], &want1, 2e-4);
    }

    #[test]
    fn cpu_embedding_quant_q8_weight_matches_packed_f32_and_validates_inputs() {
        let cpu = CpuMoeEngine::try_new(2).unwrap();
        let (n, k, m) = (32usize, 128usize, 3usize);
        let w: Vec<f32> = (0..n * k)
            .map(|i| (((i * 37 + 11) % 97) as f32 / 97.0 - 0.5) * 0.4)
            .collect();
        let x: Vec<f32> = (0..m * k)
            .map(|i| (((i * 17 + 5) % 53) as f32 / 53.0 - 0.5) * 0.8)
            .collect();
        let bias: Vec<f32> = (0..n).map(|i| (i as f32) * 0.01 - 0.1).collect();

        let (qw, sc) = quantize_pack_q8_g128(&w, n, k).unwrap();
        let q_lin = CpuLinearWeight::from_packed(PackedLinear::Q8 {
            rows: n,
            cols: k,
            qw,
            sc,
        })
        .unwrap();
        let f_lin = CpuLinearWeight::PackedF32(PackedSgemmWeights::pack(&w, n, k));

        let (mut y_q, mut y_f, mut scratch) =
            (vec![0.0f32; m * n], vec![0.0f32; m * n], Vec::new());
        q_lin
            .forward(&cpu, &x, &mut scratch, m, Some(&bias), &mut y_q)
            .unwrap();
        f_lin
            .forward(&cpu, &x, &mut scratch, m, Some(&bias), &mut y_f)
            .unwrap();
        let max_err = y_q
            .iter()
            .zip(&y_f)
            .map(|(&a, &b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 0.03, "Q8 vs F32 max_err {max_err} too large");

        // Error validation checks.
        let tmp = tempfile::tempdir().unwrap();
        write_synthetic_hf_dir(tmp.path(), &TinyRefConfig::default(), 7).unwrap();
        let eng = CpuEmbeddingEngine::load("tiny", tmp.path(), Some(4), 1).unwrap();
        assert!(eng
            .embed_sync(&EmbeddingRequest {
                token_ids: vec![],
                dimensions: None,
            })
            .is_err());
        assert!(eng
            .embed_sync(&EmbeddingRequest {
                token_ids: vec![vec![]],
                dimensions: None,
            })
            .is_err());
        assert!(eng
            .embed_sync(&EmbeddingRequest {
                token_ids: vec![vec![1, 2, 3, 4, 5]],
                dimensions: None,
            })
            .is_err());
        assert!(eng
            .embed_sync(&EmbeddingRequest {
                token_ids: vec![vec![999_999]],
                dimensions: None,
            })
            .is_err());
        assert!(eng
            .embed_sync(&EmbeddingRequest {
                token_ids: vec![vec![1]],
                dimensions: Some(0),
            })
            .is_err());
        assert!(eng
            .embed_sync(&EmbeddingRequest {
                token_ids: vec![vec![1]],
                dimensions: Some(129),
            })
            .is_err());
    }
}
