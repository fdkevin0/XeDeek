//! Shared `4096 B`-aligned `O_DIRECT` + `io_uring` cold-block store (`ColdBlockStore`),
//! pre-I/O deduplication/coalescing (`PreIoReadPlan`), and page geometry descriptors
//! shared by `kv::tiered` and `kv::dc_box`.

use std::collections::HashMap;
use std::fs::{self, OpenOptions};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use xedeek_core::quant::kv_q4::{KvQ4G32Spec, KvQuantMode};
use xedeek_core::{fnv1a_64, ModelConfig};
use xedeek_sys::{
    new_io_activity_tracker, ApstKeepaliveConfig, DirectBlockIo, DirectBlockRead, DirectBlockWrite,
    NvmeApstKeepalive, DIRECT_BLOCK_ALIGN, DIRECT_BLOCK_DEFAULT_QD,
};

use crate::kv::paged::kv_page_plane_byte_strides;
use crate::kv::{KvError, KV_PAGE_TOKENS};

const COLD_BLOCK_MAGIC: [u8; 8] = *b"XDKDCB01";
const APST_PROBE_FILENAME: &str = ".xedeek_apst_probe";

/// Header bytes prepended to each `4096 B`-aligned cold KV page file.
pub const COLD_BLOCK_HEADER_BYTES: usize = 32;

/// Runtime absorbed-MLA key layout derived from [`ModelConfig`] (`kv_lora_rank`, `qk_rope_head_dim`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct DcBoxLayout {
    /// Absorbed `c_KV` latent dimension (positive multiple of `32`).
    pub kv_lora_dim: usize,
    /// Absorbed RoPE `k_pe` dimension (positive multiple of `32`).
    pub k_pe_dim: usize,
}

impl DcBoxLayout {
    /// Validates alignment (`dim > 0 && dim % 32 == 0`) and constructs a [`DcBoxLayout`].
    pub fn new(kv_lora_dim: usize, k_pe_dim: usize) -> Result<Self, KvError> {
        let layout = Self {
            kv_lora_dim,
            k_pe_dim,
        };
        layout.validate()?;
        Ok(layout)
    }

    /// Derives an absorbed-MLA [`DcBoxLayout`] from `cfg.mixer.{kv_lora_rank, qk_rope_head_dim}`.
    pub fn from_model_config(cfg: &ModelConfig) -> Result<Self, KvError> {
        Self::new(
            cfg.mixer.kv_lora_rank as usize,
            cfg.mixer.qk_rope_head_dim as usize,
        )
    }

    /// Validates that both MLA key dimensions are positive multiples of `32`.
    pub fn validate(self) -> Result<(), KvError> {
        if self.kv_lora_dim == 0
            || !self.kv_lora_dim.is_multiple_of(32)
            || self.k_pe_dim == 0
            || !self.k_pe_dim.is_multiple_of(32)
        {
            return Err(KvError::InvalidPlan(
                "DcBoxLayout requires positive kv_lora_dim and k_pe_dim aligned to 32",
            ));
        }
        Ok(())
    }

    /// Absorbed MLA `Q8_0_G32` scale groups per token (`kv_lora_dim / 32`).
    #[must_use]
    pub const fn kv_scale_groups(self) -> usize {
        self.kv_lora_dim / 32
    }

    /// Combined absorbed MLA key dimension (`kv_lora_dim + k_pe_dim`).
    #[must_use]
    pub const fn total_dim(self) -> usize {
        self.kv_lora_dim + self.k_pe_dim
    }

    /// Exact per-plane byte sizes `[c_kv_i8, c_kv_sc, k_pe_f16]` for a 64-token absorbed MLA page.
    #[must_use]
    pub const fn mla_plane_bytes(self) -> [usize; 3] {
        [
            KV_PAGE_TOKENS * self.kv_lora_dim,
            KV_PAGE_TOKENS * self.kv_scale_groups() * 2,
            KV_PAGE_TOKENS * self.k_pe_dim * 2,
        ]
    }
}

/// Logical cold-page identifier across layers, head groups, and page indices.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ColdBlockKey {
    /// KV layer index.
    pub layer: u16,
    /// KV head group index (`0` for page-wide GQA/MLA blocks).
    pub head_group: u16,
    /// Logical 64-token page index.
    pub page_id: u32,
}

impl ColdBlockKey {
    /// Constructs a [`ColdBlockKey`].
    #[must_use]
    pub const fn new(layer: u16, head_group: u16, page_id: u32) -> Self {
        Self {
            layer,
            head_group,
            page_id,
        }
    }
}

/// One requester's cold-page read demand prior to cross-query/slot deduplication.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ColdBlockRequest {
    /// Requester identifier (query index or continuous-batching slot ID).
    pub requester_id: usize,
    /// Logical cold block key.
    pub key: ColdBlockKey,
    /// Sector-aligned archive offset used for sequential NVMe coalescing.
    pub file_offset: u64,
}

/// One unique, non-VRAM-resident NVMe block read ordered by ascending `file_offset`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PlannedIoBlock {
    /// Logical cold block key.
    pub key: ColdBlockKey,
    /// Sector-aligned archive offset.
    pub file_offset: u64,
}

/// Resolution target for a single [`ColdBlockRequest`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResolvedBlockSource {
    /// Block is already resident in VRAM; no NVMe SQE is submitted.
    VramResident(ColdBlockKey),
    /// Block is fetched by `DirectBlockIo` at the given index inside [`PreIoReadPlan::io_blocks`].
    NvmeFetched(usize),
}

/// Deduplicated, VRAM-filtered, offset-sorted pre-I/O batch plan.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PreIoReadPlan {
    /// Unique cold blocks to fetch via `DirectBlockIo`, sorted by `(file_offset, key)`.
    pub io_blocks: Vec<PlannedIoBlock>,
    /// Per-input-request `(requester_id, source)` resolution preserving input request order.
    pub resolutions: Vec<(usize, ResolvedBlockSource)>,
    /// Count of requests satisfied directly from VRAM without NVMe I/O.
    pub vram_hits: usize,
    /// Count of duplicate cold-block requests eliminated before SQE submission.
    pub dedup_saved: usize,
}

impl PreIoReadPlan {
    /// Filters out VRAM-resident blocks, deduplicates overlapping keys, and sorts by `file_offset`.
    #[must_use]
    pub fn build(
        requests: &[ColdBlockRequest],
        is_vram_resident: impl Fn(ColdBlockKey) -> bool,
    ) -> Self {
        let mut unique: HashMap<ColdBlockKey, u64> = HashMap::new();
        let (mut vram_hits, mut dedup_saved) = (0, 0);
        let raw_res: Vec<_> = requests
            .iter()
            .map(|r| {
                if is_vram_resident(r.key) {
                    vram_hits += 1;
                    return (r.requester_id, None);
                }
                unique
                    .entry(r.key)
                    .and_modify(|off| {
                        dedup_saved += 1;
                        *off = (*off).min(r.file_offset);
                    })
                    .or_insert(r.file_offset);
                (r.requester_id, Some(r.key))
            })
            .collect();
        let mut io_blocks: Vec<_> = unique
            .into_iter()
            .map(|(key, file_offset)| PlannedIoBlock { key, file_offset })
            .collect();
        io_blocks.sort_unstable_by_key(|b| (b.file_offset, b.key));
        let key_idx: HashMap<_, _> = io_blocks
            .iter()
            .enumerate()
            .map(|(i, b)| (b.key, i))
            .collect();
        let resolutions = requests
            .iter()
            .zip(raw_res)
            .map(|(r, (rid, cold))| {
                let src = cold.map_or(ResolvedBlockSource::VramResident(r.key), |k| {
                    ResolvedBlockSource::NvmeFetched(key_idx[&k])
                });
                (rid, src)
            })
            .collect();
        Self {
            io_blocks,
            resolutions,
            vram_hits,
            dedup_saved,
        }
    }

    /// Drives `fetch_batch` over the deduplicated, offset-sorted cold block keys.
    pub fn drive_io<T, E>(
        &self,
        fetch_batch: impl FnOnce(&[ColdBlockKey]) -> Result<Vec<T>, E>,
    ) -> Result<Vec<T>, E> {
        let keys: Vec<_> = self.io_blocks.iter().map(|b| b.key).collect();
        let payloads = fetch_batch(&keys)?;
        debug_assert_eq!(payloads.len(), self.io_blocks.len());
        Ok(payloads)
    }

    /// Maps fetched payloads back to `requester_id` (`Some(&payload)` for NVMe, `None` for VRAM).
    #[must_use]
    pub fn resolve_for_requester<'a, T>(
        &self,
        requester_id: usize,
        fetched: &'a [T],
    ) -> Vec<(ColdBlockKey, Option<&'a T>)> {
        self.resolutions
            .iter()
            .filter(|&&(rid, _)| rid == requester_id)
            .map(|&(_, src)| match src {
                ResolvedBlockSource::VramResident(key) => (key, None),
                ResolvedBlockSource::NvmeFetched(i) => (self.io_blocks[i].key, fetched.get(i)),
            })
            .collect()
    }

    /// Groups consecutive `block_bytes`-spaced reads into sequential extents `(start_offset, count)`.
    #[must_use]
    pub fn contiguous_extents(&self, block_bytes: u64) -> Vec<(u64, usize)> {
        if self.io_blocks.is_empty() || block_bytes == 0 {
            return Vec::new();
        }
        let mut extents: Vec<(u64, usize)> = Vec::new();
        for blk in &self.io_blocks {
            match extents.last_mut() {
                Some((s, n)) if blk.file_offset == s.saturating_add((*n as u64) * block_bytes) => {
                    *n += 1;
                }
                _ => extents.push((blk.file_offset, 1)),
            }
        }
        extents
    }
}

/// Cold-block payload geometry for a single 64-token KV page (GQA, absorbed MLA, or raw 4-plane).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ColdPageGeometry {
    /// Paged GQA (`head_dim = 64 | 128 | 256`, `kv_quant = Q8_0 | Q4_0 | K8V4`).
    Gqa {
        /// KV quantization mode (`Q8_0`, `Q4_0`, or `K8V4`).
        kv_quant: KvQuantMode,
        /// Number of KV heads per layer.
        num_kv_heads: usize,
        /// Head dimension (`64`, `128`, or `256`).
        head_dim: usize,
    },
    /// Absorbed MLA (`c_KV[kv_lora_dim]` `Q8_0_G32` + `k_pe[k_pe_dim]` FP16, 1 shared KV head per layer).
    MlaAbsorbed(DcBoxLayout),
    /// Custom 4-plane paged KV block with explicit per-plane byte sizes `[p0, p1, p2, p3]`.
    RawQuad {
        /// Byte size of each of the 4 planes in a single 64-token page.
        plane_bytes: [usize; 4],
    },
}

impl ColdPageGeometry {
    /// Validates the geometry and returns `(payload_bytes, aligned_disk_bytes)`.
    pub fn validate(&self) -> Result<(usize, usize), KvError> {
        let payload = match *self {
            Self::Gqa {
                num_kv_heads,
                head_dim,
                ..
            } => {
                if num_kv_heads == 0
                    || !matches!(
                        head_dim,
                        64 | KvQ4G32Spec::HEAD_DIM | KvQ4G32Spec::HEAD_DIM_256
                    )
                {
                    return Err(KvError::InvalidPlan(
                        "GQA cold store requires num_kv_heads > 0 and head_dim 64, 128, or 256",
                    ));
                }
                self.payload_bytes()
            }
            Self::MlaAbsorbed(layout) => {
                layout.validate()?;
                self.payload_bytes()
            }
            Self::RawQuad { plane_bytes } => {
                if plane_bytes.contains(&0) {
                    return Err(KvError::InvalidPlan(
                        "RawQuad cold store requires positive plane byte sizes",
                    ));
                }
                plane_bytes
                    .into_iter()
                    .try_fold(0usize, usize::checked_add)
                    .ok_or(KvError::InvalidPlan("RawQuad payload size overflow"))?
            }
        };
        let disk = COLD_BLOCK_HEADER_BYTES
            .checked_add(payload)
            .and_then(|v| v.checked_next_multiple_of(DIRECT_BLOCK_ALIGN))
            .ok_or(KvError::InvalidPlan("cold block disk size overflow"))?;
        Ok((payload, disk))
    }

    /// Exact per-plane byte sizes `[k_data, k_scale, v_data, v_scale]` for GQA pages.
    #[must_use]
    pub const fn gqa_plane_bytes(&self) -> Option<[usize; 4]> {
        match *self {
            Self::Gqa {
                kv_quant,
                num_kv_heads,
                head_dim,
            } => Some(kv_page_plane_byte_strides(kv_quant, num_kv_heads, head_dim)),
            _ => None,
        }
    }

    /// Exact per-plane byte sizes for any 4-plane geometry (`Gqa` or `RawQuad`).
    #[must_use]
    pub const fn quad_plane_bytes(&self) -> Option<[usize; 4]> {
        match *self {
            Self::RawQuad { plane_bytes } => Some(plane_bytes),
            _ => self.gqa_plane_bytes(),
        }
    }

    /// Exact per-plane byte sizes `[c_kv_i8, c_kv_sc, k_pe_f16]` for absorbed MLA pages.
    #[must_use]
    pub const fn mla_plane_bytes(&self) -> Option<[usize; 3]> {
        match *self {
            Self::MlaAbsorbed(layout) => Some(layout.mla_plane_bytes()),
            _ => None,
        }
    }

    /// Total raw payload bytes per 64-token page before header and 4 KiB sector alignment.
    #[must_use]
    pub const fn payload_bytes(&self) -> usize {
        if let Some([a, b, c, d]) = self.quad_plane_bytes() {
            a + b + c + d
        } else if let Some([a, b, c]) = self.mla_plane_bytes() {
            a + b + c
        } else {
            0
        }
    }

    /// Stable 32-bit geometry tag persisted in cold-page headers for integrity checks.
    #[must_use]
    pub const fn geom_tag(&self) -> u32 {
        match *self {
            Self::Gqa {
                kv_quant,
                num_kv_heads,
                head_dim,
            } => {
                (1u32 << 28)
                    | ((kv_quant.index() as u32) << 24)
                    | (((num_kv_heads as u32) & 0x0FFF) << 12)
                    | ((head_dim as u32) & 0x0FFF)
            }
            Self::MlaAbsorbed(layout) => {
                (2u32 << 28)
                    | (((layout.kv_lora_dim as u32) & 0x0FFF) << 12)
                    | ((layout.k_pe_dim as u32) & 0x0FFF)
            }
            Self::RawQuad { plane_bytes: p } => {
                let mix = (p[0] as u32)
                    ^ (p[1] as u32).rotate_left(7)
                    ^ (p[2] as u32).rotate_left(14)
                    ^ (p[3] as u32).rotate_left(21);
                (3u32 << 28) | (mix & 0x0FFF_FFFF)
            }
        }
    }
}

/// Cumulative I/O statistics for [`ColdBlockStore`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ColdStoreStats {
    /// Total cold pages written through `DirectBlockIo`.
    pub pages_written: u64,
    /// Total unique cold pages read through `DirectBlockIo`.
    pub pages_read: u64,
    /// Total `PreIoReadPlan` batches executed.
    pub plan_batches: u64,
    /// Requests satisfied from VRAM without NVMe I/O across executed plans.
    pub vram_hits_skipped: u64,
    /// Duplicate cold-page requests coalesced before `DirectBlockIo` submission.
    pub dedup_saved: u64,
}

/// Copies a packed 4-plane payload into `slot` of strided destination planes `dst`.
pub(crate) fn unpack_quad_payload(
    payload: &[u8],
    strides: [usize; 4],
    slot: usize,
    dst: &mut [&mut [u8]; 4],
) {
    let mut rest = payload;
    for (p, b) in strides.into_iter().enumerate() {
        let (plane, tail) = rest.split_at(b);
        dst[p][slot * b..(slot + 1) * b].copy_from_slice(plane);
        rest = tail;
    }
}

fn io_err(e: xedeek_sys::SysError) -> KvError {
    KvError::Io(io::Error::other(e))
}

/// Sector-aligned (`4096 B`) NVMe cold-page block store powered strictly by [`DirectBlockIo`].
pub struct ColdBlockStore {
    root_dir: PathBuf,
    geometry: ColdPageGeometry,
    max_pages_per_layer: usize,
    payload_bytes: usize,
    disk_block_bytes: usize,
    geom_tag: u32,
    io: DirectBlockIo,
    io_activity: Arc<AtomicU64>,
    apst_keepalive: Option<NvmeApstKeepalive>,
    stats: ColdStoreStats,
}

impl ColdBlockStore {
    /// Creates an isolated temporary cold store under `base_dir` (auto-deleted on `Drop`).
    pub fn new_temp(
        base_dir: &Path,
        geometry: ColdPageGeometry,
        max_pages_per_layer: usize,
    ) -> Result<Self, KvError> {
        static NEXT_ID: AtomicU64 = AtomicU64::new(0);
        if base_dir.as_os_str().is_empty() {
            return Err(KvError::NvmeEmptyCacheDir);
        }
        if max_pages_per_layer == 0 {
            return Err(KvError::InvalidPlan(
                "ColdBlockStore max_pages_per_layer must be > 0",
            ));
        }
        let (payload_bytes, disk_block_bytes) = geometry.validate()?;
        let root_dir = base_dir.join(format!(
            "xedeek_cold_store_{}_{}",
            std::process::id(),
            NEXT_ID.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&root_dir)?;
        let io_activity = new_io_activity_tracker();
        let io = DirectBlockIo::new_with_activity_tracker(
            DIRECT_BLOCK_DEFAULT_QD,
            disk_block_bytes,
            Arc::clone(&io_activity),
        )
        .map_err(io_err)?;
        Ok(Self {
            root_dir,
            geometry,
            max_pages_per_layer,
            payload_bytes,
            disk_block_bytes,
            geom_tag: geometry.geom_tag(),
            io,
            io_activity,
            apst_keepalive: None,
            stats: ColdStoreStats::default(),
        })
    }

    /// Enables or disables the optional NVMe APST keepalive probe wired to this store's tracker.
    pub fn enable_apst_keepalive(&mut self, cfg: ApstKeepaliveConfig) -> Result<bool, KvError> {
        self.apst_keepalive = None;
        if !cfg.enabled || cfg.interval_ms == 0 {
            return Ok(false);
        }
        fs::create_dir_all(&self.root_dir)?;
        let probe_path = self.root_dir.join(APST_PROBE_FILENAME);
        let file = OpenOptions::new()
            .create(true)
            .write(true)
            .truncate(false)
            .open(&probe_path)?;
        if file.metadata()?.len() < DIRECT_BLOCK_ALIGN as u64 {
            file.set_len(DIRECT_BLOCK_ALIGN as u64)?;
        }
        drop(file);
        self.apst_keepalive =
            NvmeApstKeepalive::spawn(&probe_path, cfg, Arc::clone(&self.io_activity))
                .map_err(io_err)?;
        Ok(self.apst_keepalive.is_some())
    }

    /// Shared monotonic/epoch millisecond activity tracker updated on every `DirectBlockIo` I/O.
    #[must_use]
    pub fn io_activity_tracker(&self) -> &Arc<AtomicU64> {
        &self.io_activity
    }
    /// Number of APST keepalive pings issued (`0` when disabled).
    #[must_use]
    pub fn apst_ping_count(&self) -> u64 {
        self.apst_keepalive
            .as_ref()
            .map_or(0, NvmeApstKeepalive::ping_count)
    }
    /// Store root directory on disk.
    #[must_use]
    pub fn root_dir(&self) -> &Path {
        &self.root_dir
    }
    /// Exact unpadded payload bytes per 64-token page.
    #[must_use]
    pub const fn payload_bytes(&self) -> usize {
        self.payload_bytes
    }
    /// Exact `4096 B`-aligned on-disk bytes per page file.
    #[must_use]
    pub const fn disk_block_bytes(&self) -> usize {
        self.disk_block_bytes
    }
    /// Cumulative store I/O statistics.
    #[must_use]
    pub const fn stats(&self) -> ColdStoreStats {
        self.stats
    }

    /// Deterministic `4096 B`-aligned logical offset for sequential coalescing in [`PreIoReadPlan`].
    #[must_use]
    pub const fn file_offset_for(&self, key: ColdBlockKey) -> u64 {
        ((key.layer as u64) * (self.max_pages_per_layer as u64) + (key.page_id as u64))
            * (self.disk_block_bytes as u64)
    }

    /// Constructs a [`ColdBlockRequest`] with this store's exact sector-aligned offset.
    #[must_use]
    pub const fn make_request(&self, requester_id: usize, key: ColdBlockKey) -> ColdBlockRequest {
        ColdBlockRequest {
            requester_id,
            key,
            file_offset: self.file_offset_for(key),
        }
    }

    /// On-disk path for one cold page block.
    #[must_use]
    pub fn block_path(&self, key: ColdBlockKey) -> PathBuf {
        self.root_dir
            .join(format!("l{:02}_g{:02}", key.layer, key.head_group))
            .join(format!("p{:06}.dcb", key.page_id))
    }

    /// Writes a batch of raw payloads (each [`Self::payload_bytes`]) via `DirectBlockIo`.
    pub fn write_pages(&mut self, pages: &[(ColdBlockKey, &[u8])]) -> Result<(), KvError> {
        let mut encoded = Vec::with_capacity(pages.len());
        for &(k, p) in pages {
            self.check_payload_len(p)?;
            encoded.push((self.block_path(k), self.encode_slices(k, &[p])));
        }
        self.write_encoded_blocks(&encoded)
    }

    /// Writes a batch of 4-plane payloads `(key, [p0, p1, p2, p3])` via `DirectBlockIo`.
    pub fn write_quad_pages(
        &mut self,
        pages: &[(ColdBlockKey, [&[u8]; 4])],
    ) -> Result<(), KvError> {
        let expected = self
            .geometry
            .quad_plane_bytes()
            .ok_or(KvError::InvalidPlan("requires a 4-plane ColdPageGeometry"))?;
        let encoded = pages
            .iter()
            .map(|&(k, pl)| {
                check_plane_lengths(&pl, &expected)?;
                Ok((self.block_path(k), self.encode_slices(k, &pl)))
            })
            .collect::<Result<Vec<_>, KvError>>()?;
        self.write_encoded_blocks(&encoded)
    }

    /// Packs and writes one GQA page `[k_data, k_scale, v_data, v_scale]` via `DirectBlockIo`.
    pub fn write_gqa_page(&mut self, key: ColdBlockKey, planes: [&[u8]; 4]) -> Result<(), KvError> {
        if self.geometry.gqa_plane_bytes().is_none() {
            return Err(KvError::InvalidPlan("requires GQA ColdPageGeometry"));
        }
        self.write_quad_pages(&[(key, planes)])
    }

    /// Packs and writes one absorbed MLA page `[c_kv_i8, c_kv_sc, k_pe_f16]` via `DirectBlockIo`.
    pub fn write_mla_page(&mut self, key: ColdBlockKey, planes: [&[u8]; 3]) -> Result<(), KvError> {
        let expected = self.geometry.mla_plane_bytes().ok_or(KvError::InvalidPlan(
            "requires MlaAbsorbed ColdPageGeometry",
        ))?;
        check_plane_lengths(&planes, &expected)?;
        self.write_encoded_blocks(&[(self.block_path(key), self.encode_slices(key, &planes))])
    }

    fn write_encoded_blocks(&mut self, encoded: &[(PathBuf, Vec<u8>)]) -> Result<(), KvError> {
        if encoded.is_empty() {
            return Ok(());
        }
        let writes: Vec<_> = encoded
            .iter()
            .map(|(path, data)| DirectBlockWrite { path, data })
            .collect();
        self.io.write_blocks_batch(&writes).map_err(io_err)?;
        self.stats.pages_written += encoded.len() as u64;
        Ok(())
    }

    /// Executes a deduplicated, offset-sorted [`PreIoReadPlan`] via `DirectBlockIo`.
    pub fn fetch_plan(&mut self, plan: &PreIoReadPlan) -> Result<Vec<Vec<u8>>, KvError> {
        self.stats.plan_batches += 1;
        self.stats.vram_hits_skipped += plan.vram_hits as u64;
        self.stats.dedup_saved += plan.dedup_saved as u64;
        plan.drive_io(|keys| self.read_keys(keys))
    }

    /// Deduplicates and offset-sorts `(tag, key)` reads via [`PreIoReadPlan`].
    pub fn fetch_keys_with<E: From<KvError>>(
        &mut self,
        items: &[(usize, ColdBlockKey)],
        mut on_fetched: impl FnMut(usize, &[u8]) -> Result<(), E>,
    ) -> Result<(), E> {
        if items.is_empty() {
            return Ok(());
        }
        let reqs: Vec<_> = items
            .iter()
            .map(|&(_, k)| self.make_request(0, k))
            .collect();
        let plan = PreIoReadPlan::build(&reqs, |_| false);
        let fetched = self.fetch_plan(&plan)?;
        for (&(tag, _), (_, payload)) in items.iter().zip(plan.resolve_for_requester(0, &fetched)) {
            if let Some(bytes) = payload {
                on_fetched(tag, bytes)?;
            }
        }
        Ok(())
    }

    /// Submits asynchronous `DirectBlockIo::submit_read_blocks_async` reads for `keys`.
    pub fn submit_read_keys_async(&mut self, keys: &[ColdBlockKey]) -> Result<usize, KvError> {
        if keys.is_empty() {
            return Ok(0);
        }
        let paths: Vec<_> = keys.iter().map(|&k| self.block_path(k)).collect();
        let reads = self.make_block_reads(&paths);
        self.io.submit_read_blocks_async(&reads).map_err(io_err)
    }

    /// Reaps in-flight asynchronous reads matching `keys` and verifies headers and checksums.
    pub fn reap_read_keys_async(&mut self, keys: &[ColdBlockKey]) -> Result<Vec<Vec<u8>>, KvError> {
        if keys.is_empty() {
            return Ok(Vec::new());
        }
        let mut raw = vec![vec![0u8; self.disk_block_bytes]; keys.len()];
        let mut slices: Vec<_> = raw.iter_mut().map(Vec::as_mut_slice).collect();
        self.io
            .reap_read_blocks_async(&mut slices)
            .map_err(io_err)?;
        self.decode_batch(keys, &raw)
    }

    /// Drains and discards any pending asynchronous `DirectBlockIo` reads.
    pub fn cancel_pending_async_reads(&mut self) -> usize {
        let n = self.io.pending_async_reads();
        if n > 0 {
            let mut discard = vec![vec![0u8; self.disk_block_bytes]; n];
            let mut slices: Vec<_> = discard.iter_mut().map(Vec::as_mut_slice).collect();
            let _ = self.io.reap_read_blocks_async(&mut slices);
        }
        n
    }

    /// Number of in-flight asynchronous reads currently queued in `DirectBlockIo`.
    #[must_use]
    pub fn pending_async_reads(&self) -> usize {
        self.io.pending_async_reads()
    }

    /// Unlinks the on-disk block file for `key` if present.
    pub fn remove_block(&self, key: ColdBlockKey) {
        let _ = fs::remove_file(self.block_path(key));
    }

    /// Zero-copy splits a recovered GQA page payload into `[k_data, k_scale, v_data, v_scale]`.
    pub fn unpack_gqa_planes<'a>(&self, payload: &'a [u8]) -> Result<[&'a [u8]; 4], KvError> {
        let [b0, b1, b2, _] = self
            .geometry
            .gqa_plane_bytes()
            .ok_or(KvError::InvalidPlan("requires GQA ColdPageGeometry"))?;
        self.check_payload_len(payload)?;
        let (p0, r0) = payload.split_at(b0);
        let (p1, r1) = r0.split_at(b1);
        let (p2, p3) = r1.split_at(b2);
        Ok([p0, p1, p2, p3])
    }

    /// Zero-copy splits a recovered absorbed MLA payload into `[c_kv_i8, c_kv_sc, k_pe_f16]`.
    pub fn unpack_mla_planes<'a>(&self, payload: &'a [u8]) -> Result<[&'a [u8]; 3], KvError> {
        let [b0, b1, _] = self.geometry.mla_plane_bytes().ok_or(KvError::InvalidPlan(
            "requires MlaAbsorbed ColdPageGeometry",
        ))?;
        self.check_payload_len(payload)?;
        let (p0, r0) = payload.split_at(b0);
        let (p1, p2) = r0.split_at(b1);
        Ok([p0, p1, p2])
    }

    /// Copies a recovered 4-plane payload into `slot` of strided destination planes `dst`.
    pub fn unpack_quad_into_slot(
        &self,
        payload: &[u8],
        slot: usize,
        dst: &mut [&mut [u8]; 4],
    ) -> Result<(), KvError> {
        let strides = self
            .geometry
            .quad_plane_bytes()
            .ok_or(KvError::InvalidPlan("requires a 4-plane ColdPageGeometry"))?;
        self.check_payload_len(payload)?;
        unpack_quad_payload(payload, strides, slot, dst);
        Ok(())
    }

    fn check_payload_len(&self, payload: &[u8]) -> Result<(), KvError> {
        if payload.len() != self.payload_bytes {
            return Err(KvError::NvmeSizeMismatch(
                "cold page payload length mismatch",
            ));
        }
        Ok(())
    }

    fn make_block_reads<'a>(&self, paths: &'a [PathBuf]) -> Vec<DirectBlockRead<'a>> {
        paths
            .iter()
            .map(|path| DirectBlockRead {
                path,
                expected_len: self.disk_block_bytes,
            })
            .collect()
    }

    fn decode_batch(
        &mut self,
        keys: &[ColdBlockKey],
        raw: &[Vec<u8>],
    ) -> Result<Vec<Vec<u8>>, KvError> {
        self.stats.pages_read += keys.len() as u64;
        keys.iter()
            .zip(raw)
            .map(|(&k, buf)| self.decode_block(k, buf))
            .collect()
    }

    fn read_keys(&mut self, keys: &[ColdBlockKey]) -> Result<Vec<Vec<u8>>, KvError> {
        if keys.is_empty() {
            return Ok(Vec::new());
        }
        let paths: Vec<_> = keys.iter().map(|&k| self.block_path(k)).collect();
        let reads = self.make_block_reads(&paths);
        let mut raw = vec![Vec::new(); reads.len()];
        self.io
            .read_blocks_batch(&reads, &mut raw)
            .map_err(io_err)?;
        self.decode_batch(keys, &raw)
    }

    fn encode_slices(&self, key: ColdBlockKey, slices: &[&[u8]]) -> Vec<u8> {
        debug_assert!(self.disk_block_bytes.is_multiple_of(DIRECT_BLOCK_ALIGN));
        let mut buf = vec![0u8; self.disk_block_bytes];
        let mut off = COLD_BLOCK_HEADER_BYTES;
        for s in slices {
            buf[off..off + s.len()].copy_from_slice(s);
            off += s.len();
        }
        let sum =
            fnv1a_64(&buf[COLD_BLOCK_HEADER_BYTES..COLD_BLOCK_HEADER_BYTES + self.payload_bytes]);
        buf[0..8].copy_from_slice(&COLD_BLOCK_MAGIC);
        buf[8..10].copy_from_slice(&key.layer.to_le_bytes());
        buf[10..12].copy_from_slice(&key.head_group.to_le_bytes());
        buf[12..16].copy_from_slice(&key.page_id.to_le_bytes());
        buf[16..20].copy_from_slice(&(self.payload_bytes as u32).to_le_bytes());
        buf[20..24].copy_from_slice(&self.geom_tag.to_le_bytes());
        buf[24..32].copy_from_slice(&sum.to_le_bytes());
        buf
    }

    fn decode_block(&self, expected_key: ColdBlockKey, raw: &[u8]) -> Result<Vec<u8>, KvError> {
        if raw.len() != self.disk_block_bytes || raw[0..8] != COLD_BLOCK_MAGIC {
            return Err(KvError::NvmeCorruptBlob("invalid cold block header"));
        }
        let key = ColdBlockKey::new(
            u16::from_le_bytes([raw[8], raw[9]]),
            u16::from_le_bytes([raw[10], raw[11]]),
            u32::from_le_bytes([raw[12], raw[13], raw[14], raw[15]]),
        );
        let payload_len = u32::from_le_bytes([raw[16], raw[17], raw[18], raw[19]]) as usize;
        let geom_tag = u32::from_le_bytes([raw[20], raw[21], raw[22], raw[23]]);
        let stored_sum = u64::from_le_bytes(raw[24..32].try_into().unwrap_or([0; 8]));
        if key != expected_key || payload_len != self.payload_bytes || geom_tag != self.geom_tag {
            return Err(KvError::NvmeCorruptBlob("cold block metadata mismatch"));
        }
        let payload = &raw[COLD_BLOCK_HEADER_BYTES..COLD_BLOCK_HEADER_BYTES + payload_len];
        if fnv1a_64(payload) != stored_sum {
            return Err(KvError::NvmeCorruptBlob("cold block checksum mismatch"));
        }
        Ok(payload.to_vec())
    }
}

impl Drop for ColdBlockStore {
    fn drop(&mut self) {
        let _ = self.cancel_pending_async_reads();
        self.apst_keepalive = None;
        let _ = fs::remove_dir_all(&self.root_dir);
    }
}

fn check_plane_lengths(planes: &[&[u8]], expected: &[usize]) -> Result<(), KvError> {
    if planes.iter().zip(expected).any(|(p, &e)| p.len() != e) {
        return Err(KvError::NvmeSizeMismatch(
            "cold page plane byte length mismatch",
        ));
    }
    Ok(())
}
