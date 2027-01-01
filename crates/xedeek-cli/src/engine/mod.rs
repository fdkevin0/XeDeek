//! Thin CLI adapter over [`xedeek_engine::EngineBuilder`], tokenizer loading, and [`MockEngine`].

pub mod mock;
pub mod traits;

use std::path::Path;
use std::sync::Arc;

use anyhow::{bail, Context, Result};
use serde_json::{json, Value};
use xedeek_core::{ModelRegistry, ModelSpec};
pub use xedeek_engine::apply_spec_override;
use xedeek_engine::{
    normalize_optional_path, resolve_effective_draft_path, CausalTarget, CpuEmbeddingEngine,
    EngineBuilder, ManagedCausalEngine,
};
use xedeek_frontend::tokenizer::{build_byte_level_vocab, ModelTokenizer};
pub use xedeek_model_io::is_supported_model_path;
use xedeek_model_io::{is_gguf_model_path, resolve_tokenizer_path, GgufLoader, HfDirManifest};
use xedeek_server::DaemonConfig;
use xedeek_server::{
    EmbeddingEngine, EmbeddingSession, InferenceEngine, InferenceError, SessionConfig,
};
use xedeek_sys::XdgPaths;

use crate::calibrate::probe_sysfs_vram_and_driver;
pub use crate::mock::{MockEmbeddingEngine, MockEngine, MockEngineConfig};
pub use crate::traits::ManagedEngine;

impl<T: CausalTarget + 'static> ManagedEngine for ManagedCausalEngine<T> {
    fn as_inference_engine(self: Arc<Self>) -> Arc<dyn InferenceEngine> {
        self
    }
    fn load_ms(&self) -> f64 {
        Self::load_ms(self)
    }
    fn enter_idle(&self) -> std::result::Result<(), InferenceError> {
        Self::enter_idle(self).map_err(|e| InferenceError::Execution(e.to_string()))
    }
    fn set_vocab_pieces(
        &self,
        vocab: Arc<Vec<Vec<u8>>>,
    ) -> std::result::Result<(), InferenceError> {
        Self::set_vocab_pieces(self, vocab).map_err(|e| InferenceError::Execution(e.to_string()))
    }
    fn set_structured_vocab(
        &self,
        vocab: Arc<Vec<Vec<u8>>>,
        encoder: Option<xedeek_runtime::sampler::CanonicalByteEncoder>,
    ) -> std::result::Result<(), InferenceError> {
        Self::set_structured_vocab(self, vocab, encoder)
            .map_err(|e| InferenceError::Execution(e.to_string()))
    }
    fn profile_decode_ops(
        &self,
        prompt_ids: &[i32],
        batch_m: usize,
        warmup_steps: usize,
        measure_steps: usize,
        measured_d2d_bw_gb_s: f64,
    ) -> std::result::Result<Option<xedeek_engine::OpProfileReport>, InferenceError> {
        Self::profile_decode_ops(
            self,
            prompt_ids,
            batch_m,
            warmup_steps,
            measure_steps,
            measured_d2d_bw_gb_s,
        )
        .map_err(|e| InferenceError::Execution(e.to_string()))
    }
}

/// Derives a [`SessionConfig`] from a resolved [`ModelSpec`] and [`DaemonConfig`].
#[must_use]
pub fn session_config_from_spec(spec: &ModelSpec, daemon_cfg: &DaemonConfig) -> SessionConfig {
    SessionConfig {
        max_ctx: spec.max_ctx.unwrap_or(4096),
        default_max_tokens: spec.default_max_tokens.unwrap_or(0),
        eos_id: spec.eos_id.map_or(-1, |id| id as i32),
        max_batch_size: spec
            .max_batch_size
            .unwrap_or(daemon_cfg.max_batch_size)
            .clamp(1, 8),
        max_queued_requests: daemon_cfg.max_queued_requests,
        queue_wait_timeout_ms: daemon_cfg.queue_wait_timeout_ms,
        fail_fast_on_full: daemon_cfg.fail_fast_on_full,
    }
}

fn probe_active_gpu_fingerprint() -> Option<(String, String)> {
    let ctx = xedeek_gpu::L0Context::new().ok()?;
    let info = ctx.device_info();
    let (_, driver) = probe_sysfs_vram_and_driver(
        Path::new("/sys/class/drm"),
        Path::new("/proc/sys/kernel/osrelease"),
        info.vendor_id,
        info.device_id,
        info.max_mem_alloc_size,
    );
    Some((info.name.clone(), driver))
}

/// Resolves whether speculative decoding will be active after applying the static roofline gate.
#[must_use]
pub fn effective_spec_enabled(
    model_id: &str,
    spec: &ModelSpec,
    xdg: &XdgPaths,
    manifest: Option<&HfDirManifest>,
) -> bool {
    xedeek_engine::effective_spec_enabled(
        model_id,
        spec,
        xdg,
        manifest,
        probe_active_gpu_fingerprint,
    )
}

/// Default production/mock engine builder for `xedeek-cli`.
#[derive(Debug, Default, Clone, Copy)]
pub struct DefaultEngineBuilder;

impl DefaultEngineBuilder {
    /// Builds a [`ManagedEngine`] (or [`MockEngine`] when `mock_engine` is `true`)
    /// by delegating compiled assembly to [`xedeek_engine::EngineBuilder`].
    pub fn build(
        model_id: &str,
        spec: &ModelSpec,
        daemon_cfg: &DaemonConfig,
        xdg: &XdgPaths,
        mock_engine: bool,
    ) -> Result<Arc<dyn ManagedEngine>> {
        if mock_engine {
            return Ok(Arc::new(MockEngine::new(MockEngineConfig {
                model_name: model_id.to_owned(),
                max_ctx: spec.max_ctx.unwrap_or(32_768) as i32,
                dflash2_enabled: resolve_effective_draft_path(spec).is_some(),
                ..MockEngineConfig::default()
            })));
        }
        let kv_cache_dir = (daemon_cfg.kv_cache_disk_gb > 0.0)
            .then(|| daemon_cfg.effective_kv_cache_dir(xdg, model_id));
        let runtime = xedeek_engine::EngineRuntimeDefaults {
            moe_cpu_threads: daemon_cfg.moe_cpu_threads,
            kv_cache_dir: kv_cache_dir.as_deref(),
            kv_cache_disk_gb: daemon_cfg.kv_cache_disk_gb,
            kv_cache_ttl_hours: daemon_cfg.kv_cache_ttl_hours,
            max_batch_size: daemon_cfg.max_batch_size,
            zero_host_kv: daemon_cfg.zero_host_kv,
            dc_box: daemon_cfg.dc_box,
        };
        let runner = EngineBuilder::new(model_id, spec, runtime, xdg)
            .with_gpu_fingerprint_probe(probe_active_gpu_fingerprint)
            .build()?;
        Ok(finalize_loaded_engine(
            model_id,
            &spec.model,
            spec,
            Arc::new(runner),
        ))
    }
}

fn load_embedded_gguf_tokenizer(path: &Path, spec: &ModelSpec) -> Result<ModelTokenizer> {
    let gguf = GgufLoader::open(path)
        .with_context(|| format!("failed to open GGUF checkpoint at {}", path.display()))?;
    ModelTokenizer::from_gguf(&gguf, spec.chat_protocol).with_context(|| {
        format!(
            "failed to load embedded GGUF tokenizer from {}",
            path.display()
        )
    })
}

fn extract_structured_bpe_for_spec(
    model_id: &str,
    spec: &ModelSpec,
) -> Option<xedeek_frontend::tokenizer::BpeTokenizer> {
    let explicit = normalize_optional_path(spec.tokenizer.as_deref());
    let (res, label) = if explicit.is_none() && is_gguf_model_path(&spec.model) {
        (
            load_embedded_gguf_tokenizer(&spec.model, spec).map(|t| t.bpe().clone()),
            "embedded GGUF tokenizer",
        )
    } else {
        let p = resolve_tokenizer_path(&spec.model, explicit)?;
        (
            xedeek_frontend::tokenizer::BpeTokenizer::from_file(&p).map_err(anyhow::Error::new),
            "tokenizer.json",
        )
    };
    res.map_err(|err| tracing::warn!(model = %model_id, error = %err, "failed to extract tokenizer from {label}")).ok()
}

#[cfg(test)]
fn extract_vocab_pieces_for_spec(model_id: &str, spec: &ModelSpec) -> Option<Vec<Vec<u8>>> {
    extract_structured_bpe_for_spec(model_id, spec).map(|t| t.vocab_pieces())
}

fn finalize_loaded_engine(
    model_id: &str,
    model_path: &Path,
    spec: &ModelSpec,
    engine: Arc<dyn ManagedEngine>,
) -> Arc<dyn ManagedEngine> {
    if let Some(bpe) = extract_structured_bpe_for_spec(model_id, spec) {
        let pieces = bpe.vocab_pieces();
        if !pieces.is_empty() {
            let bpe = Arc::new(bpe);
            let encoder: xedeek_runtime::sampler::CanonicalByteEncoder = Arc::new(move |text| {
                bpe.encode(text).map_or_default(|ids| {
                    ids.into_iter()
                        .filter_map(|id| u32::try_from(id).ok())
                        .collect()
                })
            });
            if let Err(err) = engine.set_structured_vocab(Arc::new(pieces), Some(encoder)) {
                tracing::warn!(model = %model_id, error = %err, "failed to attach tokenizer vocab pieces for structured output masking");
            }
        }
    }
    let info = engine.runtime_info();
    tracing::info!(
        model = %model_path.display(), model_name = %info.model_name, spec = info.dflash2_enabled,
        weight_precision = %info.weight_precision, kv_precision = %info.kv_precision,
        load_ms = engine.load_ms(), max_ctx = info.max_ctx, hot_cap = info.hot_cap,
        vram_used_mib = info.vram_used_bytes / (1024 * 1024), "loaded engine"
    );
    engine
}

/// Builds an in-memory byte-level BPE tokenizer used when `--mock-engine` runs
/// without an external tokenizer file.
pub fn build_mock_tokenizer() -> Result<Arc<ModelTokenizer>> {
    let spec: Value = json!({
        "version": "2.0", "model": { "type": "BPE", "byte_level": true, "vocab": build_byte_level_vocab(), "merges": [] },
        "added_tokens": [
            {"id": 300, "content": "<|endoftext|>", "special": true},
            {"id": 301, "content": "<|im_start|>", "special": true},
            {"id": 302, "content": "<|im_end|>", "special": true},
            {"id": 303, "content": "<think>", "special": false},
            {"id": 304, "content": "</think>", "special": false}
        ]
    });
    Ok(Arc::new(
        ModelTokenizer::with_metadata(
            spec,
            &json!({"eos_token":"<|im_end|>", "chat_template": include_str!("mock.jinja")}),
            None,
        )
        .context("failed to build mock tokenizer")?,
    ))
}

/// Loads the tokenizer configured on `spec` (embedded GGUF metadata, `<model>/tokenizer.json`,
/// or a synthesized mock tokenizer when `mock_engine` is `true`).
pub fn load_tokenizer_for_spec(spec: &ModelSpec, mock_engine: bool) -> Result<Arc<ModelTokenizer>> {
    let explicit = normalize_optional_path(spec.tokenizer.as_deref());
    if explicit.is_none() && is_gguf_model_path(&spec.model) {
        return Ok(Arc::new(load_embedded_gguf_tokenizer(&spec.model, spec)?));
    }
    if let Some(path) = resolve_tokenizer_path(&spec.model, explicit) {
        let meta_dir = if spec.model.is_dir() {
            spec.model.as_path()
        } else {
            path.parent().unwrap_or(&path)
        };
        return Ok(Arc::new(
            ModelTokenizer::from_checkpoint(&path, meta_dir, spec.chat_protocol)
                .with_context(|| format!("failed to load tokenizer from {}", path.display()))?,
        ));
    }
    if mock_engine {
        return build_mock_tokenizer();
    }
    bail!(
        "model spec requires a `tokenizer` path or `tokenizer.json` inside {} unless `--mock-engine` is active",
        spec.model.display()
    )
}

/// Resolves a registered `models.json` ID or local Safetensors/GGUF path into a loaded
/// `0 B` GPU VRAM CPU [`EmbeddingSession`].
pub fn load_embedding_session(
    model_ref: &str,
    registry: &ModelRegistry,
    models_dir: &Path,
    num_threads: usize,
    mock_engine: bool,
) -> Result<Arc<EmbeddingSession>> {
    let trimmed = model_ref.trim();
    if trimmed.is_empty() {
        bail!("embedding model reference must not be empty");
    }
    let mut aliases = Vec::new();
    let (model_id, spec) = if let Some(spec) = registry.get(trimmed) {
        (trimmed.to_owned(), spec.resolve_paths(models_dir))
    } else {
        let direct = Path::new(trimmed);
        let candidate = if direct.exists() {
            direct.to_path_buf()
        } else {
            let joined = models_dir.join(trimmed);
            if joined.exists() {
                joined
            } else if mock_engine {
                let engine: Arc<dyn EmbeddingEngine> =
                    Arc::new(MockEmbeddingEngine::new(trimmed, 128, 4096));
                let tok = build_mock_tokenizer()?;
                return Ok(Arc::new(EmbeddingSession::new(trimmed, engine, tok)));
            } else {
                bail!(
                    "embedding model '{trimmed}' not found in models.json or as a local checkpoint path"
                );
            }
        };
        let derived_id = candidate
            .file_stem()
            .or_else(|| candidate.file_name())
            .map(|s| s.to_string_lossy().into_owned())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| trimmed.to_owned());
        if derived_id != trimmed {
            aliases.push(trimmed.to_owned());
        }
        (derived_id, ModelSpec::new(candidate))
    };

    let tokenizer = load_tokenizer_for_spec(&spec, mock_engine)?;
    let engine: Arc<dyn EmbeddingEngine> = if mock_engine && !is_supported_model_path(&spec.model) {
        Arc::new(MockEmbeddingEngine::new(
            &model_id,
            128,
            spec.max_ctx.unwrap_or(4096),
        ))
    } else {
        Arc::new(
            CpuEmbeddingEngine::load(&model_id, &spec.model, spec.max_ctx, num_threads)
                .with_context(|| {
                    format!(
                        "failed to load CPU embedding model '{model_id}' from {}",
                        spec.model.display()
                    )
                })?,
        )
    };
    let session = EmbeddingSession::new(model_id, engine, tokenizer).with_aliases(aliases);
    tracing::info!(
        model = %session.model_id,
        hidden_size = session.info.hidden_size,
        max_ctx = session.info.max_ctx,
        weight_precision = %session.info.weight_precision,
        vram_bytes = session.info.vram_used_bytes,
        "loaded 0-VRAM CPU embedding model"
    );
    Ok(Arc::new(session))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn push_gguf_str(buf: &mut Vec<u8>, s: &str) {
        buf.extend_from_slice(&(s.len() as u64).to_le_bytes());
        buf.extend_from_slice(s.as_bytes());
    }

    fn build_minimal_gguf_with_arch_and_tokenizer(arch: &str) -> Vec<u8> {
        let mut buf = Vec::new();
        buf.extend_from_slice(b"GGUF");
        buf.extend_from_slice(&3u32.to_le_bytes());
        buf.extend_from_slice(&0u64.to_le_bytes());
        buf.extend_from_slice(&6u64.to_le_bytes());

        push_gguf_str(&mut buf, "general.architecture");
        buf.extend_from_slice(&8u32.to_le_bytes());
        push_gguf_str(&mut buf, arch);

        push_gguf_str(&mut buf, "tokenizer.ggml.model");
        buf.extend_from_slice(&8u32.to_le_bytes());
        push_gguf_str(&mut buf, "gpt2");

        push_gguf_str(&mut buf, "tokenizer.ggml.pre");
        buf.extend_from_slice(&8u32.to_le_bytes());
        push_gguf_str(&mut buf, "qwen2");

        push_gguf_str(&mut buf, "tokenizer.ggml.tokens");
        buf.extend_from_slice(&9u32.to_le_bytes());
        buf.extend_from_slice(&8u32.to_le_bytes());
        buf.extend_from_slice(&3u64.to_le_bytes());
        push_gguf_str(&mut buf, "a");
        push_gguf_str(&mut buf, "b");
        push_gguf_str(&mut buf, "<|im_end|>");

        push_gguf_str(&mut buf, "tokenizer.ggml.token_type");
        buf.extend_from_slice(&9u32.to_le_bytes());
        buf.extend_from_slice(&5u32.to_le_bytes());
        buf.extend_from_slice(&3u64.to_le_bytes());
        buf.extend_from_slice(&1i32.to_le_bytes());
        buf.extend_from_slice(&1i32.to_le_bytes());
        buf.extend_from_slice(&3i32.to_le_bytes());

        push_gguf_str(&mut buf, "tokenizer.ggml.eos_token_id");
        buf.extend_from_slice(&4u32.to_le_bytes());
        buf.extend_from_slice(&2u32.to_le_bytes());
        buf
    }

    #[test]
    fn default_engine_builder_short_circuits_sniffer_for_gguf_errors() {
        let dir = tempfile::tempdir().expect("tempdir");
        let xdg = XdgPaths {
            config_dir: dir.path().join("cfg"),
            state_dir: dir.path().join("state"),
            cache_dir: dir.path().join("cache"),
            data_dir: dir.path().join("data"),
            runtime_dir: dir.path().join("run"),
        };
        let bad_file = dir.path().join("deferred.gguf");
        std::fs::write(
            &bad_file,
            build_minimal_gguf_with_arch_and_tokenizer("deepseek2"),
        )
        .expect("write gguf");

        let file_err = DefaultEngineBuilder::build(
            "m-file",
            &ModelSpec::new(&bad_file),
            &DaemonConfig::default(),
            &xdg,
            false,
        )
        .err()
        .expect("must fail");
        let file_chain = format!("{file_err:#}");
        assert!(file_err.to_string().contains("GGUF"), "{file_err}");
        assert!(file_chain.contains("deepseek2"), "{file_chain}");
        assert!(!file_chain.to_ascii_lowercase().contains("safetensors"));

        let gguf_dir = dir.path().join("single_quant_dir");
        std::fs::create_dir_all(&gguf_dir).expect("mkdir");
        std::fs::write(
            gguf_dir.join("model.gguf"),
            build_minimal_gguf_with_arch_and_tokenizer("glm4moe"),
        )
        .expect("write dir gguf");
        let dir_chain = format!(
            "{:#}",
            DefaultEngineBuilder::build(
                "m-dir",
                &ModelSpec::new(&gguf_dir),
                &DaemonConfig::default(),
                &xdg,
                false,
            )
            .err()
            .expect("must fail")
        );
        assert!(dir_chain.contains("glm4moe"), "{dir_chain}");
        assert!(!dir_chain.to_ascii_lowercase().contains("safetensors"));
    }

    #[test]
    fn load_tokenizer_for_spec_supports_embedded_gguf_and_explicit_override() {
        let dir = tempfile::tempdir().expect("tempdir");
        let gguf_path = dir.path().join("tok.gguf");
        std::fs::write(
            &gguf_path,
            build_minimal_gguf_with_arch_and_tokenizer("qwen3"),
        )
        .expect("write gguf");
        let spec = ModelSpec::new(&gguf_path);
        assert_eq!(
            load_tokenizer_for_spec(&spec, false)
                .expect("embedded gguf tokenizer")
                .vocab_size(),
            3
        );
        assert_eq!(
            extract_vocab_pieces_for_spec("tok", &spec)
                .expect("vocab pieces")
                .len(),
            3
        );

        let override_tok = dir.path().join("custom_tok.json");
        std::fs::write(
            &override_tok,
            serde_json::to_vec(&json!({
                "model": {
                    "type": "BPE",
                    "vocab": { "x": 0, "y": 1, "z": 2, "w": 3 },
                    "merges": []
                }
            }))
            .expect("json"),
        )
        .expect("write override tokenizer");
        let mut override_spec = ModelSpec::new(&gguf_path);
        override_spec.tokenizer = Some(override_tok);
        assert_eq!(
            load_tokenizer_for_spec(&override_spec, false)
                .expect("explicit override tokenizer")
                .vocab_size(),
            4
        );
    }
}
