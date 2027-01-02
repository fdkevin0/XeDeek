//! Generic prefix snapshot data model, [`PrefixCacheHost`] trait backed by [`crate::state::StateArena`],
//! and L2 NVMe persistence helpers.

use std::sync::Arc;

use xedeek_core::quant::kv_q4::KvQuantMode;
use xedeek_core::{ModelConfig, WeightQuant};
use xedeek_gpu::L0Runtime;
use xedeek_runtime::api::MultimodalSpanKey;

use crate::causal_target::align64;
use crate::kv::nvme::{ColdBoxDirectory, ColdExtentPayload, MountedCheckpointGuard};
use crate::kv::nvme_cache::NvmeStateCache;
use crate::kv::paged::{
    kv_page_byte_strides, PagedDeinterleaveSpec, PagedKvDevice, QsaLayerKvBuffers,
};
pub use crate::kv::MIN_EXACT_PREFIX_LEN;
use crate::kv::{DiskCheckpointMeta, NvmePrefixStore, PrefillPlan, KV_PAGE_TOKENS};
use crate::state::{SnapshotSegment, StateArena};
use crate::EngineError;

/// Cold NVMe session extent capture returned by [`PrefixCacheHost::capture_cold_extents`].
#[derive(Debug, Clone)]
pub(crate) struct ColdExtentCapture {
    /// Leading `L0` sink pages captured inline inside the `O(1)` hot state blob.
    pub hot_sink_pages: usize,
    /// First logical page index of the `L1_hot` tail captured inline in the `O(1)` hot blob.
    pub hot_tail_start_page: usize,
    /// Number of `L1_hot` tail pages captured inline in the `O(1)` hot blob.
    pub hot_tail_pages: usize,
    /// Compact `.box` metadata and immutable `.blk` cold KV extent payloads/refs.
    pub payload: ColdExtentPayload,
}

impl ColdExtentCapture {
    #[inline]
    pub(crate) const fn hot_pages_count(&self) -> usize {
        self.hot_sink_pages + self.hot_tail_pages
    }
}

/// Optional external (non-`StateArena`) KV cache geometry for Paged or Tiered models.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ExternalKvKind {
    /// All persistent state (including KV) lives directly in [`crate::state::StateArena`].
    None,
    /// Shared [`PagedKvDevice`] (`GQA-128`/`256`, `HybridMoE`).
    Paged { bytes_per_page: usize },
    /// Per-layer [`QsaLayerKvBuffers`] + optional `QsaHostSparseKv` / cold NVMe pool (`QSA-256`).
    Tiered {
        num_layers: usize,
        page_k_bytes: usize,
        page_s_bytes: usize,
    },
}

/// Mutable handle to external (non-`StateArena`) KV buffers during snapshot D2H/H2D transfer.
pub(crate) enum ExternalKvTransfer<'a> {
    None,
    Paged(&'a mut PagedKvDevice),
    Tiered(&'a mut [QsaLayerKvBuffers]),
}

/// Static model/KV metadata required to size checkpoints and plan prefix reuse.
#[derive(Clone, Copy)]
pub(crate) struct HostCacheMeta {
    pub max_ctx: usize,
    pub vram_kv_cap_tokens: usize,
    pub prefill_plan: PrefillPlan,
    pub can_rewind_default: bool,
    pub external_kv: ExternalKvKind,
}

/// Borrowed per-slot metadata for snapshot D2H/H2D transfer.
#[derive(Debug, Clone, Copy)]
pub(crate) struct SlotTransferMeta<'a> {
    pub tok_hist: [i32; 2],
    pub has_host_sparse_kv: bool,
    pub migrated: bool,
    pub use_paged_vram: bool,
    pub page_table: &'a [i32],
}

/// Concrete host operations required by [`super::PrefixCacheManager`] and its transfer layer.
pub(crate) trait PrefixCacheHost {
    fn cache_meta(&self) -> HostCacheMeta;
    fn slot_meta(&self, slot: usize) -> SlotTransferMeta<'_>;
    /// Returns all persistent [`crate::state::StateArena`] snapshot segments for `(slot, n_tok)`.
    fn arena_snapshot_segments(&self, slot: usize, n_tok: usize) -> Vec<SnapshotSegment>;
    fn state_transfer_mut(
        &mut self,
    ) -> (
        &mut L0Runtime,
        Option<&mut StateArena>,
        ExternalKvTransfer<'_>,
    );
    fn on_l1_hit(&mut self, cached_tokens: usize);
    /// Returns `true` when slot 0 can rewind live L1 KV/state in place from `resident_tokens`
    /// back to `keep_tokens` without corrupting recurrent or sliding-window state.
    fn can_rewind_l1_in_place(&self, _resident_tokens: usize, _keep_tokens: usize) -> bool {
        false
    }
    /// Rewinds live L1 slot-0 KV/state in place to `keep_tokens` (truncating trailing pages).
    fn rewind_l1_in_place(&mut self, _keep_tokens: usize) -> Result<(), EngineError> {
        Err(EngineError::Runtime(
            "in-place L1 prefix rewind not supported by host".into(),
        ))
    }
    fn reset_for_miss(&mut self, slot: usize, allow_l1: bool) -> Result<(), EngineError>;
    fn sync_gdn_rec_to_primary(&mut self) -> Result<(), EngineError>;
    fn read_host_kv_overflow(
        &mut self,
        slot: usize,
        qsa_layer: usize,
        pages: (usize, usize),
        page_bytes: (usize, usize),
        vram_and_len: (usize, usize, usize, usize),
        on_slices: impl FnOnce(&[u8], &[u8], &[u8], &[u8]),
    ) -> Result<(), EngineError>;
    fn extract_hot_sketch(&self, top_k: usize) -> Vec<u16>;
    fn prepare_restore_kv_backing(
        &mut self,
        slot: usize,
        snap_tokens: usize,
        restore_to_host: bool,
    ) -> Result<(bool, Vec<i32>), EngineError>;
    fn write_host_kv_overflow(
        &mut self,
        slot: usize,
        qsa_layer: usize,
        pages: (usize, usize),
        vram_bytes: (usize, usize),
        tails: [&[u8]; 4],
    ) -> Result<(), EngineError>;
    fn finish_restore_metadata(
        &mut self,
        slot: usize,
        tok_hist: [i32; 2],
        snap_lens: (usize, usize),
        hot_sketch: &[u16],
        use_paged_vram: bool,
    ) -> Result<(), EngineError>;
    /// Captures compact `.box` index + immutable `.blk` cold extent refs when the slot uses a
    /// cold-NVMe KV pool (`Ok(None)` falls back to full-slab persistence).
    fn capture_cold_extents(
        &mut self,
        _slot: usize,
        _num_tokens: usize,
    ) -> Result<Option<ColdExtentCapture>, EngineError> {
        Ok(None)
    }
    /// Lazily mounts cold `.blk`/`.box` extents by reference using `guard`, avoiding full-KV
    /// reload into VRAM/RAM. Returns `Ok(true)` when mounted.
    fn mount_cold_extents(
        &mut self,
        _slot: usize,
        _num_tokens: usize,
        _box_dir: &ColdBoxDirectory,
        _guard: MountedCheckpointGuard,
    ) -> Result<bool, EngineError> {
        Ok(false)
    }

    /// Optional offline deterministic BCS capture hook for Tier 1 unit tests (unused in production).
    #[cfg(test)]
    #[expect(
        clippy::too_many_arguments,
        reason = "test-only offline seam mirroring stage_snapshot_async_slot inputs"
    )]
    fn try_offline_async_capture(
        &mut self,
        _slot: usize,
        _tokens: &[i32],
        _multimodal_spans: &[MultimodalSpanKey],
        _next_token: Option<i32>,
        _tok_hist: [i32; 2],
        _layout: &StateLayout,
        _offs: &StateOffsets,
        _mut_plan: &MutableTailPlan,
    ) -> Option<Result<CaptureOutcome, EngineError>> {
        None
    }

    /// Optional offline deterministic restore hook for Tier 1 unit tests (unused in production).
    #[cfg(test)]
    fn try_offline_restore(
        &mut self,
        _slot: usize,
        _snap: &PrefixSnapshot,
    ) -> Option<Result<(), EngineError>> {
        None
    }
}

/// Number of top routed experts captured per layer in a snapshot's TinyLFU sketch.
pub(crate) const SKETCH_TOP_K: usize = 16;

/// Byte sizes of each state section inside a serialized [`PrefixSnapshot`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct StateLayout {
    /// Byte lengths of each [`crate::state::StateArena`] snapshot segment in deterministic order.
    pub arena_segments: Vec<usize>,
    /// Aligned byte total of all `arena_segments`.
    pub arena_total_bytes: usize,
    /// Number of external KV pages stored inline (`0` for Arena-only KV).
    pub kv_num_pages: usize,
    /// Per-layer external KV K/V data bytes (`Paged` total blob bytes when `external_kv_layers == 0`).
    pub kv_k_bytes_per_layer: usize,
    /// Per-layer external KV scale bytes (`0` for `None` or `Paged`).
    pub kv_s_bytes_per_layer: usize,
    /// Number of external Tiered KV layers (`0` for `None` or `Paged`).
    pub external_kv_layers: usize,
    /// Total 64B-aligned serialized blob size.
    pub total_bytes: usize,
}

/// Transient checkpoint snapshot materialized only during D2H store or H2D restore from L2 NVMe.
#[derive(Debug)]
pub(crate) struct PrefixSnapshot {
    pub tokens: Vec<i32>,
    pub next_token: Option<i32>,
    pub tok_hist: [i32; 2],
    pub layout: StateLayout,
    pub state_bytes: Arc<Vec<u8>>,
    pub hot_expert_sketch: Vec<u16>,
    pub cold_mount: Option<(ColdBoxDirectory, MountedCheckpointGuard)>,
}

/// Deferred Paged KV de-interleave span inside a pinned host staging buffer.
pub(crate) struct PagedDeinterleaveRegion {
    pub buf_off: usize,
    pub stage_off: usize,
    pub len: usize,
    pub spec: PagedDeinterleaveSpec,
}

/// Split of one `StateArena` segment into an immutable full-page prefix and a mutable tail.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct ArenaSplitPlan {
    pub(crate) seg_idx: usize,
    pub(crate) buf_off: usize,
    pub(crate) imm_len: usize,
    pub(crate) mut_len: usize,
    pub(crate) gpu_off: usize,
}

/// Mutable partial tail page plan for external [`PagedKvDevice`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct PagedTailPlan {
    pub(crate) buf_off: usize,
    pub(crate) full_pages: usize,
    pub(crate) page_bytes: usize,
    pub(crate) gpu_off: usize,
}

/// Mutable partial tail page plan for external Tiered [`QsaLayerKvBuffers`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct TieredTailPlan {
    pub(crate) imm_pages: usize,
    pub(crate) tail_logical_page: usize,
    pub(crate) tail_phys_page: usize,
    pub(crate) page_k_b: usize,
    pub(crate) page_s_b: usize,
    /// Per-layer 64B-aligned offsets `[k, v, k_scales, v_scales]` inside `stage_gpu`.
    pub(crate) layer_gpu_offs: Vec<[usize; 4]>,
}

/// Pure, deterministic CCS mutable-tail staging and BCS D2H layout plan.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct MutableTailPlan {
    pub(crate) arena: Vec<ArenaSplitPlan>,
    pub(crate) paged_tail: Option<PagedTailPlan>,
    pub(crate) tiered_tail: Option<TieredTailPlan>,
    pub(crate) mutable_gpu_bytes: usize,
    pub(crate) immutable_vram_pages: usize,
    pub(crate) host_stage_bytes: usize,
}

/// Deterministic offline fence seam used by Tier 1 unit tests without live GPU hardware.
#[cfg(test)]
pub(crate) trait OfflineBcsFence {
    fn is_complete(&self) -> bool;
    fn wait_and_read_stage(&mut self) -> Result<Vec<u8>, EngineError>;
}

/// Completion handle for an in-flight asynchronous BCS snapshot.
pub(crate) enum PendingFence {
    /// Live hardware BCS completion tracked by `AsyncSnapshotBuffers`.
    LiveGpu,
    /// Deterministic offline BCS queue completion handle for unit tests (zero `sleep`).
    #[cfg(test)]
    OfflineTest(Box<dyn OfflineBcsFence + Send>),
}

/// In-flight asynchronous BCS D2H snapshot awaiting hardware fence completion before L2 commit.
pub(crate) struct PendingBcsSnapshot {
    pub(crate) slot: usize,
    pub(crate) staged: StagedSnapshot,
    pub(crate) fence: PendingFence,
}

/// Outcome of initiating an L2 snapshot capture.
pub(crate) enum CaptureOutcome {
    /// Snapshot is already assembled in host memory (cold-NVMe 0-DMA or >`stage_cap` overflow).
    Ready {
        staged: StagedSnapshot,
        host_stall_ms: f64,
    },
    /// Hardware BCS D2H is in flight; CCS has already resumed Token-1 Decode with zero host wait.
    InFlight {
        pending: PendingBcsSnapshot,
        host_stall_ms: f64,
    },
}

pub(crate) enum StagedPayload {
    Staged {
        regions: Vec<(usize, usize, usize)>,
        paged_runs: Vec<PagedDeinterleaveRegion>,
        host_copies: Vec<(usize, Vec<u8>)>,
    },
    Assembled(Vec<u8>),
}

pub(crate) struct StagedSnapshot {
    pub tokens: Vec<i32>,
    pub multimodal_spans: Vec<MultimodalSpanKey>,
    pub next_token: Option<i32>,
    pub tok_hist: [i32; 2],
    pub layout: StateLayout,
    pub payload: StagedPayload,
    pub hot_expert_sketch: Vec<u16>,
    pub cold_extents: Option<ColdExtentPayload>,
}

impl StagedSnapshot {
    pub fn into_snapshot(
        self,
        stage_bytes: Option<&[u8]>,
    ) -> (
        PrefixSnapshot,
        Vec<MultimodalSpanKey>,
        Option<ColdExtentPayload>,
    ) {
        let buf = match self.payload {
            StagedPayload::Assembled(b) => b,
            StagedPayload::Staged {
                regions,
                paged_runs,
                host_copies,
            } => {
                let mut b = vec![0u8; self.layout.total_bytes];
                if let Some(src) = stage_bytes {
                    for (buf_off, st_off, len) in regions {
                        b[buf_off..buf_off + len].copy_from_slice(&src[st_off..st_off + len]);
                    }
                    for run in paged_runs {
                        run.spec.deinterleave(
                            &src[run.stage_off..run.stage_off + run.len],
                            &mut b[run.buf_off..run.buf_off + run.len],
                        );
                    }
                }
                for (buf_off, data) in host_copies {
                    b[buf_off..buf_off + data.len()].copy_from_slice(&data);
                }
                b
            }
        };
        (
            PrefixSnapshot {
                tokens: self.tokens,
                next_token: self.next_token,
                tok_hist: self.tok_hist,
                layout: self.layout,
                state_bytes: Arc::new(buf),
                hot_expert_sketch: self.hot_expert_sketch,
                cold_mount: None,
            },
            self.multimodal_spans,
            self.cold_extents,
        )
    }
}

/// Computes exact aligned snapshot layout for `n_tok` tokens on `host`.
#[must_use]
pub(crate) fn compute_state_layout<H: PrefixCacheHost>(host: &H, n_tok: usize) -> StateLayout {
    compute_state_layout_with_kv_pages(host, n_tok, n_tok.div_ceil(KV_PAGE_TOKENS))
}

pub(crate) fn compute_state_layout_from_parts(
    m: HostCacheMeta,
    arena_segs: &[SnapshotSegment],
    kv_pages: usize,
) -> StateLayout {
    let arena_segments: Vec<usize> = arena_segs.iter().map(|s| s.byte_len).collect();
    let arena_total_bytes: usize = arena_segments.iter().map(|&b| align64(b)).sum();
    let (kv_num_pages, kv_k_bytes_per_layer, kv_s_bytes_per_layer, external_kv_layers) =
        match m.external_kv {
            ExternalKvKind::None => (0, 0, 0, 0),
            ExternalKvKind::Paged { bytes_per_page } => (kv_pages, kv_pages * bytes_per_page, 0, 0),
            ExternalKvKind::Tiered {
                num_layers,
                page_k_bytes,
                page_s_bytes,
            } => (
                kv_pages,
                kv_pages * page_k_bytes,
                kv_pages * page_s_bytes,
                num_layers,
            ),
        };
    let mut layout = StateLayout {
        arena_segments,
        arena_total_bytes,
        kv_num_pages,
        kv_k_bytes_per_layer,
        kv_s_bytes_per_layer,
        external_kv_layers,
        total_bytes: 0,
    };
    layout.total_bytes = layout.offsets().total;
    layout
}

/// Computes exact aligned snapshot layout for `n_tok` tokens storing `kv_pages` inline.
#[must_use]
pub(crate) fn compute_state_layout_with_kv_pages<H: PrefixCacheHost>(
    host: &H,
    n_tok: usize,
    kv_pages: usize,
) -> StateLayout {
    compute_state_layout_from_parts(
        host.cache_meta(),
        &host.arena_snapshot_segments(0, n_tok),
        kv_pages,
    )
}

/// Byte offsets of one external Tiered KV layer's sections inside the serialized state blob.
#[derive(Debug, Clone, Copy)]
pub(crate) struct LayerOffsets {
    pub k: usize,
    pub v: usize,
    pub k_scales: usize,
    pub v_scales: usize,
}

/// Declarative `align64` section table of a serialized state blob:
/// `[StateArena segments... | optional Paged KV blob OR per-layer Tiered (K, V, Ks, Vs)...]`.
#[derive(Debug, Clone)]
pub(crate) struct StateOffsets {
    pub arena: Vec<(usize, usize)>,
    pub paged_kv: Option<(usize, usize)>,
    pub layers: Vec<LayerOffsets>,
    pub total: usize,
}

impl StateLayout {
    /// Walks the section table across all `StateArena` segments and optional external KV layers.
    #[must_use]
    pub(crate) fn offsets(&self) -> StateOffsets {
        let mut cur = 0usize;
        let mut section = |len: usize| {
            let off = cur;
            cur = align64(cur + len);
            off
        };
        let arena: Vec<(usize, usize)> = self
            .arena_segments
            .iter()
            .map(|&len| (section(len), len))
            .collect();
        let (paged_kv, layers) = if self.external_kv_layers > 0 {
            let (k_len, s_len) = (self.kv_k_bytes_per_layer, self.kv_s_bytes_per_layer);
            let ls = (0..self.external_kv_layers)
                .map(|_| LayerOffsets {
                    k: section(k_len),
                    v: section(k_len),
                    k_scales: section(s_len),
                    v_scales: section(s_len),
                })
                .collect();
            (None, ls)
        } else if self.kv_k_bytes_per_layer > 0 {
            let len = self.kv_k_bytes_per_layer;
            (Some((section(len), len)), Vec::new())
        } else {
            (None, Vec::new())
        };
        StateOffsets {
            arena,
            paged_kv,
            layers,
            total: cur,
        }
    }

    /// Maximum single D2H/H2D transfer chunk size for sizing the pinned staging buffer.
    #[must_use]
    pub(crate) fn max_transfer_bytes(&self) -> usize {
        self.arena_segments
            .iter()
            .copied()
            .max()
            .unwrap_or(0)
            .max(self.kv_k_bytes_per_layer)
            .max(self.kv_s_bytes_per_layer)
    }
}

/// Helper for computing Tiered KV [`ExternalKvKind`] from config & layer count.
#[must_use]
pub(crate) fn tiered_external_kv_kind(
    cfg: &ModelConfig,
    kv_quant: KvQuantMode,
    num_layers: usize,
) -> ExternalKvKind {
    let (page_k_bytes, page_s_bytes) = kv_page_byte_strides(
        kv_quant,
        cfg.num_key_value_heads as usize,
        cfg.head_dim as usize,
    );
    ExternalKvKind::Tiered {
        num_layers,
        page_k_bytes,
        page_s_bytes,
    }
}

/// Validates that a loaded L2 NVMe [`DiskCheckpointMeta`] matches `host`'s exact layout.
#[must_use]
pub(crate) fn layout_from_disk_meta<H: PrefixCacheHost>(
    host: &H,
    meta: &DiskCheckpointMeta,
) -> Option<StateLayout> {
    let n_tok = meta.token_count as usize;
    if n_tok == 0 || n_tok > host.cache_meta().max_ctx || meta.tokens.len() != n_tok {
        return None;
    }
    let full_pages = n_tok.div_ceil(KV_PAGE_TOKENS);
    let kv_pages = if meta.has_cold_extents() {
        let p = meta.qsa_num_pages as usize;
        if p > full_pages {
            return None;
        }
        p
    } else {
        full_pages
    };
    let exp = compute_state_layout_with_kv_pages(host, n_tok, kv_pages);
    let ok = meta.gdn_conv_bytes as usize == exp.arena_total_bytes
        && meta.gdn_rec_bytes as usize == exp.arena_segments.len()
        && meta.qsa_num_pages as usize == exp.kv_num_pages
        && meta.qsa_k_bytes_per_layer as usize == exp.kv_k_bytes_per_layer
        && meta.qsa_s_bytes_per_layer as usize == exp.kv_s_bytes_per_layer
        && meta.qsa_idx_bytes_per_layer as usize == exp.external_kv_layers
        && meta.state_bytes as usize == exp.total_bytes;
    ok.then_some(exp)
}

pub(crate) fn match_nvme_meta(
    nvme: &NvmeStateCache,
    plan: PrefillPlan,
    prompt_ids: &[i32],
    spans: &[MultimodalSpanKey],
    need_logits: bool,
    min_len: usize,
) -> Option<DiskCheckpointMeta> {
    let total = prompt_ids.len();
    let mut cap = total;
    while cap > min_len {
        let meta = nvme.find_longest(prompt_ids, spans, cap, need_logits)?;
        let n = meta.token_count as usize;
        cap = plan.checkpoint(n, total);
        if cap == n {
            return (n > min_len).then_some(meta);
        }
    }
    None
}

pub(crate) fn load_nvme_snapshot<H: PrefixCacheHost>(
    nvme: &NvmePrefixStore,
    host: &H,
    meta: &DiskCheckpointMeta,
) -> Option<PrefixSnapshot> {
    let layout = layout_from_disk_meta(host, meta)?;
    let mut state = vec![0u8; layout.total_bytes];
    nvme.load_blob(meta, &mut state, layout.total_bytes, None)
        .ok()?;
    let cold_mount = if meta.has_cold_extents() {
        let guard = nvme.mount_cold_extents(meta).ok()?;
        let box_bytes = guard.read_box_payload().ok()?;
        let box_dir = ColdBoxDirectory::decode(&box_bytes).ok()?;
        let hot_pages = (box_dir.hot_sink_pages + box_dir.hot_tail_pages) as usize;
        if hot_pages != layout.kv_num_pages {
            return None;
        }
        Some((box_dir, guard))
    } else {
        None
    };
    Some(PrefixSnapshot {
        tokens: meta.tokens.clone(),
        next_token: meta.has_next_token.then_some(meta.next_token),
        tok_hist: meta.tok_hist,
        layout,
        state_bytes: Arc::new(state),
        hot_expert_sketch: meta.hot_expert_sketch.clone(),
        cold_mount,
    })
}

pub(crate) fn finalize_staged_checkpoint(
    staged: StagedSnapshot,
    stage_bytes: Option<&[u8]>,
    nvme: Option<&NvmePrefixStore>,
    fingerprint: &str,
) {
    let Some(store) = nvme else {
        return;
    };
    let (snap, multimodal_spans, cold_extents) = staged.into_snapshot(stage_bytes);
    let mut meta = DiskCheckpointMeta::new(
        fingerprint.to_owned(),
        snap.tokens,
        snap.layout.total_bytes as u64,
    );
    meta.multimodal_spans = multimodal_spans;
    meta.has_next_token = snap.next_token.is_some();
    meta.next_token = snap.next_token.unwrap_or(0);
    meta.gdn_conv_bytes = snap.layout.arena_total_bytes as u64;
    meta.gdn_rec_bytes = snap.layout.arena_segments.len() as u64;
    meta.qsa_num_pages = snap.layout.kv_num_pages as u64;
    meta.qsa_k_bytes_per_layer = snap.layout.kv_k_bytes_per_layer as u64;
    meta.qsa_s_bytes_per_layer = snap.layout.kv_s_bytes_per_layer as u64;
    meta.qsa_idx_bytes_per_layer = snap.layout.external_kv_layers as u64;
    meta.ple_hist_bytes = 0;
    meta.tok_hist = snap.tok_hist;
    meta.hot_expert_sketch = snap.hot_expert_sketch;
    let state_len = snap.state_bytes.len();
    if let Some(extents) = cold_extents {
        store.store_cold_async(meta, Some(snap.state_bytes), state_len, None, extents);
    } else {
        store.store_async(meta, Some(snap.state_bytes), state_len, None);
    }
}

#[inline]
const fn weight_quant_tag(q: WeightQuant) -> u8 {
    match q {
        WeightQuant::W4A16G128 => 1,
        WeightQuant::Q8G128 => 2,
        WeightQuant::Nvfp4G16 => 3,
        WeightQuant::F16 => 4,
        WeightQuant::W4A16G32Asym => 5,
        WeightQuant::Mxfp8G32 => 6,
        WeightQuant::Fp8E4M3 => 13,
        WeightQuant::Q6K => 7,
        WeightQuant::Q5K => 8,
        WeightQuant::Iq4Xs => 9,
        WeightQuant::Q3K => 10,
        WeightQuant::Iq3Xxs => 11,
        WeightQuant::Iq3S => 12,
    }
}

/// Computes an FNV-1a 64-bit digest covering all runtime non-expert precision dimensions
/// (`lm_head`, `final_dhc`, `ple.{key_proj,val_proj}`, and per-layer `attn_dhc`/`mlp_dhc`).
#[must_use]
pub(crate) fn compute_precision_digest(
    lm_head_quant: WeightQuant,
    final_dhc: (bool, WeightQuant),
    ple_quants: Option<(WeightQuant, WeightQuant)>,
    layer_dhcs: impl IntoIterator<Item = ((bool, WeightQuant), (bool, WeightQuant))>,
) -> u64 {
    let mut h = xedeek_core::fnv1a_64(&[weight_quant_tag(lm_head_quant)]);
    h = xedeek_core::fnv1a_64_update(h, &[u8::from(final_dhc.0), weight_quant_tag(final_dhc.1)]);
    h = match ple_quants {
        Some((kq, vq)) => {
            xedeek_core::fnv1a_64_update(h, &[1, weight_quant_tag(kq), weight_quant_tag(vq)])
        }
        None => xedeek_core::fnv1a_64_update(h, &[0]),
    };
    for ((aa, aq), (ma, mq)) in layer_dhcs {
        h = xedeek_core::fnv1a_64_update(
            h,
            &[
                u8::from(aa),
                weight_quant_tag(aq),
                u8::from(ma),
                weight_quant_tag(mq),
            ],
        );
    }
    h
}

/// Formats the optional MoE top-p/min-k router pruning suffix for model fingerprints.
///
/// Returns an empty string when pruning is disabled (`!top_p.is_finite() || top_p >= 1.0`).
#[must_use]
pub(crate) fn format_moe_pruning_fingerprint(moe_top_p: f32, moe_min_k: i32) -> String {
    if !moe_top_p.is_finite() || moe_top_p >= 1.0 {
        String::new()
    } else {
        format!(
            "|moe_p={:08x},mink={moe_min_k}",
            moe_top_p.clamp(0.01, 1.0).to_bits()
        )
    }
}

/// Arithmetic fingerprint tag isolating L2 NVMe checkpoints across prefill parity plans
/// and indirect-expert execution paths.
#[inline]
#[must_use]
pub(crate) const fn prefill_arith_tag(plan: PrefillPlan, has_indirect_experts: bool) -> u8 {
    match plan {
        PrefillPlan::PageTail => 5,
        PrefillPlan::Chunked(_) if has_indirect_experts => 4,
        PrefillPlan::Chunked(_) => 3,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn offsets_follow_align64_section_order() {
        let layout = StateLayout {
            arena_segments: vec![100, 64, 8],
            arena_total_bytes: 128 + 64 + 64,
            kv_num_pages: 1,
            kv_k_bytes_per_layer: 70,
            kv_s_bytes_per_layer: 10,
            external_kv_layers: 2,
            total_bytes: 0,
        };
        let o = layout.offsets();
        assert_eq!(o.arena, vec![(0, 100), (128, 64), (192, 8)]);
        let l0 = o.layers[0];
        assert_eq!((l0.k, l0.v, l0.k_scales, l0.v_scales), (256, 384, 512, 576));
        assert_eq!(o.layers[1].k, 640);
        assert_eq!(o.total % 64, 0);
    }

    #[test]
    fn precision_digest_changes_on_single_layer_dhc_or_ple_or_lm_head_change() {
        let w4 = WeightQuant::W4A16G128;
        let q8 = WeightQuant::Q8G128;
        let base_layers = [((true, w4), (true, w4)), ((true, w4), (true, w4))];
        let d_base = compute_precision_digest(q8, (true, w4), Some((w4, w4)), base_layers);
        let d_same = compute_precision_digest(q8, (true, w4), Some((w4, w4)), base_layers);
        assert_eq!(d_base, d_same);

        let l1_attn_q8 = [((true, w4), (true, w4)), ((true, q8), (true, w4))];
        let l1_mlp_q8 = [((true, w4), (true, w4)), ((true, w4), (true, q8))];
        let d_l1_attn = compute_precision_digest(q8, (true, w4), Some((w4, w4)), l1_attn_q8);
        let d_l1_mlp = compute_precision_digest(q8, (true, w4), Some((w4, w4)), l1_mlp_q8);
        assert_ne!(d_l1_attn, d_base);
        assert_ne!(d_l1_mlp, d_base);
        assert_ne!(d_l1_attn, d_l1_mlp);

        let d_final_q8 = compute_precision_digest(q8, (true, q8), Some((w4, w4)), base_layers);
        let d_final_off = compute_precision_digest(q8, (false, w4), Some((w4, w4)), base_layers);
        let d_ple_val_q8 = compute_precision_digest(q8, (true, w4), Some((w4, q8)), base_layers);
        let d_lm_w4 = compute_precision_digest(w4, (true, w4), Some((w4, w4)), base_layers);
        let d_lm_w4g32 = compute_precision_digest(
            WeightQuant::W4A16G32Asym,
            (true, w4),
            Some((w4, w4)),
            base_layers,
        );
        assert_ne!(d_final_q8, d_base);
        assert_ne!(d_final_off, d_base);
        assert_ne!(d_ple_val_q8, d_base);
        assert_ne!(d_lm_w4, d_base);
        assert_ne!(d_lm_w4g32, d_base);
        assert_ne!(d_lm_w4g32, d_lm_w4);
    }

    #[test]
    fn moe_pruning_fingerprint_distinguishes_active_configs_and_keeps_default_empty() {
        let off = format_moe_pruning_fingerprint(1.0, 8);
        assert_eq!(off, "");
        assert_eq!(format_moe_pruning_fingerprint(1.5, 8), "");
        assert_eq!(format_moe_pruning_fingerprint(f32::NAN, 8), "");

        let p90_k2 = format_moe_pruning_fingerprint(0.9, 2);
        let p90_k2_dup = format_moe_pruning_fingerprint(0.9, 2);
        let p90_k4 = format_moe_pruning_fingerprint(0.9, 4);
        let p85_k2 = format_moe_pruning_fingerprint(0.85, 2);
        assert_eq!(p90_k2, p90_k2_dup);
        assert_ne!(p90_k2, off);
        assert_ne!(p90_k2, p90_k4);
        assert_ne!(p90_k2, p85_k2);
        assert_ne!(p90_k4, p85_k2);
    }

    #[test]
    fn prefill_arith_tag_isolates_fast_and_strict_bitwise_nvme_fingerprints() {
        assert_eq!(prefill_arith_tag(PrefillPlan::Chunked(512), false), 3);
        assert_eq!(prefill_arith_tag(PrefillPlan::Chunked(512), true), 4);
        assert_eq!(prefill_arith_tag(PrefillPlan::PageTail, true), 5);
    }

    #[test]
    fn match_nvme_meta_uses_longest_prefix_in_fast_and_chunk_aligned_in_strict_bitwise() {
        let dir = tempfile::tempdir().unwrap();
        let cache = NvmeStateCache::open(Some(dir.path()), 1.0, 24.0, "fp".into()).unwrap();
        let full: Vec<i32> = (100..774).collect();
        cache.store_bytes(&full[..512], vec![1u8; 64], None);
        cache.store_bytes(&full[..600], vec![2u8; 64], Some(999));
        cache.flush();

        let fast_partial =
            match_nvme_meta(&cache, PrefillPlan::Chunked(512), &full, &[], true, 0).unwrap();
        assert_eq!(fast_partial.token_count, 600);

        let strict_partial =
            match_nvme_meta(&cache, PrefillPlan::PageTail, &full, &[], true, 0).unwrap();
        assert_eq!(strict_partial.token_count, 512);

        let fast_exact = match_nvme_meta(
            &cache,
            PrefillPlan::Chunked(512),
            &full[..600],
            &[],
            false,
            0,
        )
        .unwrap();
        assert_eq!(
            (
                fast_exact.token_count,
                fast_exact.has_next_token,
                fast_exact.next_token
            ),
            (600, true, 999)
        );

        let strict_exact =
            match_nvme_meta(&cache, PrefillPlan::PageTail, &full[..600], &[], false, 0).unwrap();
        assert_eq!(
            (
                strict_exact.token_count,
                strict_exact.has_next_token,
                strict_exact.next_token
            ),
            (600, true, 999)
        );
    }
}
