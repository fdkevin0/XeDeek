//! Vision backend boundary seam, isolated CPU ViT coordinator/pool, and LRU embedding lookup.

use std::future::Future;
use std::path::PathBuf;
use std::sync::{Arc, OnceLock};
use std::time::Instant;

use async_trait::async_trait;
use thiserror::Error;
use tokio::sync::{OnceCell, Semaphore};
use tokio_util::sync::CancellationToken;
use xedeek_frontend::vision::{
    CpuVisionEncoder, VisionCacheKey, VisionConfig, VisionEmbedding, VisionEmbeddingCache,
    VisionError, VisionThreadPool,
};
use xedeek_runtime::telemetry::ServerMetrics;
use xedeek_sys::{
    detect_cpu_topology, pin_current_thread, plan_vit_core_isolation, spin_pool_cpus, VitCorePlan,
};

/// Default maximum concurrent CPU ViT encodes executing on [`VisionThreadPool`].
pub const DEFAULT_VIT_MAX_CONCURRENT: usize = 1;
/// Default maximum queued CPU ViT encodes waiting for an active ViT slot before HTTP 503.
pub const DEFAULT_VIT_MAX_QUEUED: usize = 8;

/// Error returned by a [`VisionBackend`] during config/weight initialization or image encoding.
#[derive(Debug, Error)]
pub enum VisionBackendError {
    /// Failed to load lightweight `config.json` or ViT weights (HTTP 500 `vision_load_error`).
    #[error("vision backend load failed: {0}")]
    Load(String),
    /// Image bytes could not be decoded or encoded (HTTP 400 `invalid_image`).
    #[error(transparent)]
    Encode(VisionError),
    /// Bounded ViT queue is saturated (HTTP 503 `vision_busy` + `Retry-After: 1`).
    #[error("vision encoder queue saturated")]
    Busy,
    /// Vision encode was cancelled due to client disconnect or session shutdown.
    #[error("vision encoding cancelled")]
    Cancelled,
}

impl From<VisionError> for VisionBackendError {
    fn from(err: VisionError) -> Self {
        match err {
            VisionError::Cancelled => Self::Cancelled,
            other => Self::Encode(other),
        }
    }
}

/// Bounded concurrency/queue coordinator and lazy core-isolated [`VisionThreadPool`] for CPU ViT.
pub struct VisionEncodeCoordinator {
    plan: VitCorePlan,
    spin_cpus: Vec<usize>,
    pool: OnceLock<Result<Arc<VisionThreadPool>, String>>,
    admission_sem: Arc<Semaphore>,
    active_sem: Arc<Semaphore>,
    max_concurrent: usize,
    max_queued: usize,
}

impl std::fmt::Debug for VisionEncodeCoordinator {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VisionEncodeCoordinator")
            .field("plan", &self.plan)
            .field("max_concurrent", &self.max_concurrent)
            .field("max_queued", &self.max_queued)
            .field(
                "available_admission_permits",
                &self.admission_sem.available_permits(),
            )
            .field(
                "available_active_permits",
                &self.active_sem.available_permits(),
            )
            .finish_non_exhaustive()
    }
}

impl Default for VisionEncodeCoordinator {
    fn default() -> Self {
        Self::for_host(0)
    }
}

impl VisionEncodeCoordinator {
    /// Plans ViT core isolation against the host's detected CPU topology and `moe_cpu_threads`.
    #[must_use]
    pub fn for_host(moe_cpu_threads: usize) -> Self {
        let topo = detect_cpu_topology();
        let spin_cpus = spin_pool_cpus(&topo, moe_cpu_threads);
        let plan = plan_vit_core_isolation(&topo, &spin_cpus, 0);
        Self::with_plan_and_limits(
            plan,
            spin_cpus,
            DEFAULT_VIT_MAX_CONCURRENT,
            DEFAULT_VIT_MAX_QUEUED,
        )
    }

    /// Creates a coordinator with an explicit [`VitCorePlan`] and concurrency/queue bounds.
    #[must_use]
    pub fn with_plan_and_limits(
        plan: VitCorePlan,
        spin_cpus: Vec<usize>,
        max_concurrent: usize,
        max_queued: usize,
    ) -> Self {
        let max_concurrent = max_concurrent.max(1);
        let admission_capacity = max_concurrent.saturating_add(max_queued);
        Self {
            plan,
            spin_cpus,
            pool: OnceLock::new(),
            admission_sem: Arc::new(Semaphore::new(admission_capacity)),
            active_sem: Arc::new(Semaphore::new(max_concurrent)),
            max_concurrent,
            max_queued,
        }
    }

    /// Planned CPU core affinity and isolation tier for the dedicated ViT thread pool.
    #[must_use]
    pub const fn core_plan(&self) -> &VitCorePlan {
        &self.plan
    }

    /// Currently free total admission permits (`active + queued` capacity).
    #[must_use]
    pub fn available_admission_permits(&self) -> usize {
        self.admission_sem.available_permits()
    }

    /// Currently free active ViT execution permits.
    #[must_use]
    pub fn available_active_permits(&self) -> usize {
        self.active_sem.available_permits()
    }

    /// Lazily initializes and returns the core-pinned [`VisionThreadPool`].
    pub fn thread_pool(&self) -> Result<Arc<VisionThreadPool>, VisionBackendError> {
        let res = self.pool.get_or_init(|| {
            let built = VisionThreadPool::new(self.plan.cpus.clone(), pin_current_thread)
                .map(Arc::new)
                .map_err(|e| e.to_string());
            if built.is_ok() {
                tracing::info!(
                    tier = ?self.plan.tier,
                    num_threads = self.plan.num_threads,
                    cpus = ?self.plan.cpus,
                    spin_cpus = ?self.spin_cpus,
                    max_concurrent = self.max_concurrent,
                    max_queued = self.max_queued,
                    "initialized isolated CPU vision thread pool"
                );
            }
            built
        });
        res.clone().map_err(VisionBackendError::Load)
    }

    /// Runs `encode_fn` under bounded queue admission, bounded concurrency, and biased cancel checks.
    ///
    /// Fails fast with [`VisionBackendError::Busy`] when the queue is full and aborts queued jobs
    /// immediately with [`VisionBackendError::Cancelled`] before invoking `encode_fn` when `cancel`
    /// triggers or the returned future is dropped.
    pub async fn run_encode<F, Fut, T>(
        &self,
        cancel: &CancellationToken,
        encode_fn: F,
    ) -> Result<T, VisionBackendError>
    where
        F: FnOnce(CancellationToken) -> Fut,
        Fut: Future<Output = Result<T, VisionBackendError>>,
    {
        if cancel.is_cancelled() {
            return Err(VisionBackendError::Cancelled);
        }
        let _admission_permit = Arc::clone(&self.admission_sem)
            .try_acquire_owned()
            .map_err(|_| VisionBackendError::Busy)?;
        let _active_permit = tokio::select! {
            biased;
            () = cancel.cancelled() => return Err(VisionBackendError::Cancelled),
            permit = Arc::clone(&self.active_sem).acquire_owned() => {
                permit.map_err(|_| VisionBackendError::Cancelled)?
            }
        };
        if cancel.is_cancelled() {
            return Err(VisionBackendError::Cancelled);
        }
        encode_fn(cancel.clone()).await
    }
}

/// Boundary seam decoupling [`ModelSession`](crate::session::ModelSession) from concrete CPU ViT
/// loading/encoding so header-only pre-queries load zero weights and offline tests can count ViT
/// invocations.
#[async_trait]
pub trait VisionBackend: Send + Sync {
    /// Returns [`VisionConfig`] without loading ViT weights.
    async fn vision_config(&self) -> Result<VisionConfig, VisionBackendError>;
    /// Encodes `images` into FP16 visual token embeddings (lazily loading ViT weights on first call),
    /// polling `cancel` cooperatively so disconnected requests abort without wasting CPU cores.
    async fn encode_images(
        &self,
        images: Vec<Vec<u8>>,
        cancel: CancellationToken,
    ) -> Result<Vec<VisionEmbedding>, VisionBackendError>;
}

pub(crate) struct LazyCpuVisionBackend {
    path: PathBuf,
    coordinator: Arc<VisionEncodeCoordinator>,
    config: OnceCell<VisionConfig>,
    encoder: OnceCell<Arc<CpuVisionEncoder>>,
}

impl LazyCpuVisionBackend {
    pub(crate) fn new(path: PathBuf, coordinator: Arc<VisionEncodeCoordinator>) -> Self {
        Self {
            path,
            coordinator,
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
                        Ok(VisionConfig::default_standard_vit())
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
        cancel: CancellationToken,
    ) -> Result<Vec<VisionEmbedding>, VisionBackendError> {
        if cancel.is_cancelled() {
            return Err(VisionBackendError::Cancelled);
        }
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
        if cancel.is_cancelled() {
            return Err(VisionBackendError::Cancelled);
        }
        let pool = self.coordinator.thread_pool()?;
        let enc = Arc::clone(encoder);
        let embeddings = tokio::task::spawn_blocking(move || {
            pool.install(|| {
                images
                    .iter()
                    .map(|img| enc.encode_image_bytes_cancellable(img, || cancel.is_cancelled()))
                    .collect::<Result<Vec<_>, VisionError>>()
            })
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
    pub(crate) coordinator: &'a VisionEncodeCoordinator,
    pub(crate) cancel: &'a CancellationToken,
    pub(crate) metrics: &'a ServerMetrics,
    pub(crate) model_id: &'a Arc<str>,
    pub(crate) vision_config_fingerprint: u64,
}

/// Resolves a single non-KV-cached image through [`VisionEmbeddingCache`] before invoking
/// [`VisionBackend::encode_images`] under [`VisionEncodeCoordinator`], recording counters and logs.
pub(crate) async fn resolve_cached_vision_image(
    ctx: &VisionCacheLookupCtx<'_>,
    image_index: usize,
    content_hash: [u8; 16],
    raw_bytes: Vec<u8>,
) -> Result<Arc<VisionEmbedding>, VisionBackendError> {
    if ctx.cancel.is_cancelled() {
        return Err(VisionBackendError::Cancelled);
    }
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

    let backend = Arc::clone(ctx.backend);
    let mut encoded = ctx
        .coordinator
        .run_encode(ctx.cancel, move |cancel| async move {
            backend.encode_images(vec![raw_bytes], cancel).await
        })
        .await?;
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
