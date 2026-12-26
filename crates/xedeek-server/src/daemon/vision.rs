//! Vision backend boundary seam, lazy CPU ViT loader, and process-local LRU embedding lookup.

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Instant;

use async_trait::async_trait;
use thiserror::Error;
use tokio::sync::OnceCell;
use xedeek_hf::vision::{
    CpuVisionEncoder, VisionCacheKey, VisionConfig, VisionEmbedding, VisionEmbeddingCache,
    VisionError,
};
use xedeek_runtime::telemetry::ServerMetrics;

/// Error returned by a [`VisionBackend`] during config/weight initialization or image encoding.
#[derive(Debug, Error)]
pub enum VisionBackendError {
    /// Failed to load lightweight `config.json` or ViT weights (HTTP 500 `vision_load_error`).
    #[error("vision backend load failed: {0}")]
    Load(String),
    /// Image bytes could not be decoded or encoded (HTTP 400 `invalid_image`).
    #[error(transparent)]
    Encode(#[from] VisionError),
}

/// Boundary seam decoupling [`ModelSession`](crate::session::ModelSession) from concrete CPU ViT
/// loading/encoding so header-only pre-queries load zero weights and offline tests can count ViT
/// invocations.
#[async_trait]
pub trait VisionBackend: Send + Sync {
    /// Returns [`VisionConfig`] without loading ViT weights.
    async fn vision_config(&self) -> Result<VisionConfig, VisionBackendError>;
    /// Encodes `images` into FP16 visual token embeddings (lazily loading ViT weights on first call).
    async fn encode_images(
        &self,
        images: Vec<Vec<u8>>,
    ) -> Result<Vec<VisionEmbedding>, VisionBackendError>;
}

pub(crate) struct LazyCpuVisionBackend {
    path: PathBuf,
    config: OnceCell<VisionConfig>,
    encoder: OnceCell<Arc<CpuVisionEncoder>>,
}

impl LazyCpuVisionBackend {
    pub(crate) fn new(path: PathBuf) -> Self {
        Self {
            path,
            config: OnceCell::new(),
            encoder: OnceCell::new(),
        }
    }
}

#[async_trait]
impl VisionBackend for LazyCpuVisionBackend {
    async fn vision_config(&self) -> Result<VisionConfig, VisionBackendError> {
        let path = self.path.clone();
        let cfg = self
            .config
            .get_or_try_init(|| async move {
                let p = path.clone();
                tokio::task::spawn_blocking(move || {
                    if p.is_dir() {
                        VisionConfig::from_hf_dir(&p)
                    } else {
                        Ok(VisionConfig::qwen4_35b_a3b())
                    }
                })
                .await
                .map_err(|e| VisionBackendError::Load(format!("vision config task failed: {e}")))?
                .map_err(|e| VisionBackendError::Load(e.to_string()))
            })
            .await?;
        Ok(cfg.clone())
    }

    async fn encode_images(
        &self,
        images: Vec<Vec<u8>>,
    ) -> Result<Vec<VisionEmbedding>, VisionBackendError> {
        let load_path = self.path.clone();
        let encoder = self
            .encoder
            .get_or_try_init(|| async move {
                let t0 = Instant::now();
                let p = load_path.clone();
                let enc = tokio::task::spawn_blocking(move || CpuVisionEncoder::load(&p))
                    .await
                    .map_err(|e| {
                        VisionBackendError::Load(format!("vision encoder load task failed: {e}"))
                    })?
                    .map_err(|e| VisionBackendError::Load(e.to_string()))?;
                tracing::info!(
                    path = %load_path.display(),
                    load_ms = format_args!("{:.1}", t0.elapsed().as_secs_f64() * 1000.0),
                    "loaded CPU vision encoder (0 B VRAM)"
                );
                Ok::<Arc<CpuVisionEncoder>, VisionBackendError>(Arc::new(enc))
            })
            .await?;
        let enc = Arc::clone(encoder);
        let embeddings = tokio::task::spawn_blocking(move || {
            images
                .iter()
                .map(|img| enc.encode_image_bytes(img))
                .collect::<Result<Vec<_>, VisionError>>()
        })
        .await
        .map_err(|e| VisionBackendError::Load(format!("vision encode task failed: {e}")))??;
        for (idx, emb) in embeddings.iter().enumerate() {
            tracing::debug!(
                batch_index = idx,
                grid_thw = ?emb.grid_thw,
                num_tokens = emb.num_tokens,
                encode_ms = format_args!("{:.1}", emb.encode_ms),
                "CPU ViT encoded image batch element"
            );
        }
        Ok(embeddings)
    }
}

/// Shared lookup context for process-local [`VisionEmbeddingCache`] resolution.
pub(crate) struct VisionCacheLookupCtx<'a> {
    pub(crate) backend: &'a Arc<dyn VisionBackend>,
    pub(crate) cache: &'a VisionEmbeddingCache,
    pub(crate) metrics: &'a ServerMetrics,
    pub(crate) model_id: &'a Arc<str>,
    pub(crate) vision_config_fingerprint: u64,
}

/// Resolves a single non-KV-cached image through [`VisionEmbeddingCache`] before invoking
/// [`VisionBackend::encode_images`], recording Prometheus/JSON counters and structured logs.
pub(crate) async fn resolve_cached_vision_image(
    ctx: &VisionCacheLookupCtx<'_>,
    image_index: usize,
    content_hash: [u8; 16],
    raw_bytes: Vec<u8>,
) -> Result<Arc<VisionEmbedding>, VisionBackendError> {
    let key = VisionCacheKey {
        content_hash,
        model_id: Arc::clone(ctx.model_id),
        vision_config_fingerprint: ctx.vision_config_fingerprint,
    };
    if let Some(cached) = ctx.cache.get(&key) {
        ctx.metrics.record_vision_cache_hit();
        let stats = ctx.cache.stats();
        tracing::info!(
            image_index,
            vision_cache = "hit",
            vision_cache_hits = stats.hits,
            vision_cache_misses = stats.misses,
            grid_thw = ?cached.grid_thw,
            num_tokens = cached.num_tokens,
            "reused cached vision embedding (0 B VRAM, 0 ViT)"
        );
        return Ok(cached);
    }

    let mut encoded = ctx.backend.encode_images(vec![raw_bytes]).await?;
    let Some(emb) = encoded.pop() else {
        return Err(VisionBackendError::Load(
            "Vision encoding output count mismatch".into(),
        ));
    };
    let emb = Arc::new(emb);
    let stored = ctx.cache.insert(key, Arc::clone(&emb));
    ctx.metrics.record_vision_cache_miss();
    let stats = ctx.cache.stats();
    tracing::info!(
        image_index,
        vision_cache = "miss",
        vision_cache_stored = stored,
        vision_cache_hits = stats.hits,
        vision_cache_misses = stats.misses,
        grid_thw = ?emb.grid_thw,
        num_tokens = emb.num_tokens,
        encode_ms = format_args!("{:.1}", emb.encode_ms),
        "CPU ViT encoded image (0 B VRAM)"
    );
    Ok(emb)
}
