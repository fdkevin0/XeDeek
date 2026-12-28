//! Filesystem-backed `4096 B`-aligned `O_DIRECT` + `io_uring` cold-page archive via
//! [`xedeek_cpu_moe::DirectBlockIo`] supporting GQA (`Q8_0`/`Q4_0`/`K8V4`, `d=128|256`) and
//! absorbed MLA (`c_KV[512], k_pe[64]`).

use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

use xedeek_core::fnv1a_64;
use xedeek_cpu_moe::{
    ApstKeepaliveConfig, DirectBlockIo, DirectBlockRead, DirectBlockWrite, NvmeApstKeepalive,
    DIRECT_BLOCK_ALIGN, DIRECT_BLOCK_DEFAULT_QD,
};

use crate::kv::KvError;

use super::working_set::{open_tracked_block_io, spawn_apst_keepalive_in_dir};
use super::{
    ColdBlockKey, ColdBlockRequest, DcBoxPageGeometry, PreIoReadPlan, DC_BOX_COLD_HEADER_BYTES,
};

const DC_BOX_COLD_MAGIC: [u8; 8] = *b"XDKDCB01";

/// Cumulative I/O statistics for [`DcBoxColdArchive`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DcBoxArchiveStats {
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

/// Sector-aligned (`4096 B`) NVMe cold-page archive powered strictly by [`DirectBlockIo`].
pub struct DcBoxColdArchive {
    root_dir: PathBuf,
    cleanup_on_drop: bool,
    geometry: DcBoxPageGeometry,
    max_pages_per_layer: usize,
    payload_bytes: usize,
    disk_block_bytes: usize,
    geom_tag: u32,
    io: DirectBlockIo,
    io_activity: Arc<AtomicU64>,
    apst_keepalive: Option<NvmeApstKeepalive>,
    stats: DcBoxArchiveStats,
}

impl DcBoxColdArchive {
    /// Creates an isolated temporary archive under `base_dir` (auto-deleted on `Drop`).
    pub fn new_temp(
        base_dir: &Path,
        geometry: DcBoxPageGeometry,
        max_pages_per_layer: usize,
    ) -> Result<Self, KvError> {
        static NEXT_ARCHIVE_ID: AtomicU64 = AtomicU64::new(0);
        let id = NEXT_ARCHIVE_ID.fetch_add(1, Ordering::Relaxed);
        let dir = base_dir.join(format!("xedeek_dcbox_cold_{}_{id}", std::process::id()));
        Self::open_internal(dir, true, geometry, max_pages_per_layer)
    }

    /// Opens a persistent archive at `root_dir` (retained on `Drop`).
    pub fn open(
        root_dir: impl Into<PathBuf>,
        geometry: DcBoxPageGeometry,
        max_pages_per_layer: usize,
    ) -> Result<Self, KvError> {
        Self::open_internal(root_dir.into(), false, geometry, max_pages_per_layer)
    }

    fn open_internal(
        root_dir: PathBuf,
        cleanup_on_drop: bool,
        geometry: DcBoxPageGeometry,
        max_pages_per_layer: usize,
    ) -> Result<Self, KvError> {
        if root_dir.as_os_str().is_empty() {
            return Err(KvError::NvmeEmptyCacheDir);
        }
        if max_pages_per_layer == 0 {
            return Err(KvError::InvalidPlan(
                "DcBoxColdArchive max_pages_per_layer must be > 0",
            ));
        }
        let (payload_bytes, disk_block_bytes) = geometry.validate()?;
        fs::create_dir_all(&root_dir)?;
        let (io, io_activity) = open_tracked_block_io(DIRECT_BLOCK_DEFAULT_QD, disk_block_bytes)
            .map_err(|e| KvError::Io(io::Error::other(e.to_string())))?;
        Ok(Self {
            root_dir,
            cleanup_on_drop,
            geometry,
            max_pages_per_layer,
            payload_bytes,
            disk_block_bytes,
            geom_tag: geometry.geom_tag(),
            io,
            io_activity,
            apst_keepalive: None,
            stats: DcBoxArchiveStats::default(),
        })
    }

    /// Enables or disables the optional NVMe APST keepalive probe wired to this archive's
    /// `DirectBlockIo` activity tracker. Returns `true` when the keepalive worker is active.
    pub fn enable_apst_keepalive(&mut self, cfg: ApstKeepaliveConfig) -> Result<bool, KvError> {
        self.apst_keepalive = None;
        self.apst_keepalive =
            spawn_apst_keepalive_in_dir(&self.root_dir, cfg, Arc::clone(&self.io_activity))?;
        Ok(self.apst_keepalive.is_some())
    }

    /// Shared monotonic/epoch millisecond activity tracker updated on every `DirectBlockIo` I/O.
    #[must_use]
    pub fn io_activity_tracker(&self) -> &Arc<AtomicU64> {
        &self.io_activity
    }

    /// Number of APST keepalive pings issued (`0` when keepalive is disabled).
    #[must_use]
    pub fn apst_ping_count(&self) -> u64 {
        self.apst_keepalive
            .as_ref()
            .map_or(0, NvmeApstKeepalive::ping_count)
    }

    /// Archive root directory on disk.
    #[must_use]
    pub fn root_dir(&self) -> &Path {
        &self.root_dir
    }

    /// Page geometry handled by this archive.
    #[must_use]
    pub const fn geometry(&self) -> DcBoxPageGeometry {
        self.geometry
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

    /// Cumulative archive I/O statistics.
    #[must_use]
    pub const fn stats(&self) -> DcBoxArchiveStats {
        self.stats
    }

    /// Deterministic `4096 B`-aligned logical archive offset for sequential coalescing in
    /// [`PreIoReadPlan`].
    #[must_use]
    pub const fn file_offset_for(&self, key: ColdBlockKey) -> u64 {
        let linear = (key.layer as u64) * (self.max_pages_per_layer as u64) + (key.page_id as u64);
        linear * (self.disk_block_bytes as u64)
    }

    /// Constructs a [`ColdBlockRequest`] with this archive's exact sector-aligned offset.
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

    /// Writes a batch of raw payloads (each exactly [`Self::payload_bytes`]) via `DirectBlockIo`.
    pub fn write_pages(&mut self, pages: &[(ColdBlockKey, &[u8])]) -> Result<(), KvError> {
        if pages.is_empty() {
            return Ok(());
        }
        let mut encoded = Vec::with_capacity(pages.len());
        for &(key, payload) in pages {
            if payload.len() != self.payload_bytes {
                return Err(KvError::NvmeSizeMismatch(
                    "DC-Box cold page payload length mismatch",
                ));
            }
            encoded.push((self.block_path(key), self.encode_slices(key, &[payload])));
        }
        self.write_encoded_blocks(&encoded)
    }

    /// Writes a batch of 4-plane payloads `(key, [p0, p1, p2, p3])` via `DirectBlockIo` for
    /// [`DcBoxPageGeometry::Gqa`] or [`DcBoxPageGeometry::RawQuad`].
    pub fn write_quad_pages(
        &mut self,
        pages: &[(ColdBlockKey, [&[u8]; 4])],
    ) -> Result<(), KvError> {
        let Some(expected) = self.geometry.quad_plane_bytes() else {
            return Err(KvError::InvalidPlan(
                "write_quad_pages requires a 4-plane DcBoxPageGeometry",
            ));
        };
        if pages.is_empty() {
            return Ok(());
        }
        let mut encoded = Vec::with_capacity(pages.len());
        for &(key, planes) in pages {
            check_plane_lengths(&planes, &expected)?;
            encoded.push((self.block_path(key), self.encode_slices(key, &planes)));
        }
        self.write_encoded_blocks(&encoded)
    }

    /// Packs and writes one GQA page `[k_data, k_scale, v_data, v_scale]` via `DirectBlockIo`.
    pub fn write_gqa_page(&mut self, key: ColdBlockKey, planes: [&[u8]; 4]) -> Result<(), KvError> {
        if self.geometry.gqa_plane_bytes().is_none() {
            return Err(KvError::InvalidPlan(
                "write_gqa_page requires GQA DcBoxPageGeometry",
            ));
        }
        self.write_quad_pages(&[(key, planes)])
    }

    /// Packs and writes one absorbed MLA page `[c_kv_i8, c_kv_sc, k_pe_f16]` via `DirectBlockIo`.
    pub fn write_mla_page(&mut self, key: ColdBlockKey, planes: [&[u8]; 3]) -> Result<(), KvError> {
        if self.geometry != DcBoxPageGeometry::MlaAbsorbed {
            return Err(KvError::InvalidPlan(
                "write_mla_page requires MlaAbsorbed DcBoxPageGeometry",
            ));
        }
        check_plane_lengths(&planes, &DcBoxPageGeometry::mla_plane_bytes())?;
        let encoded = [(self.block_path(key), self.encode_slices(key, &planes))];
        self.write_encoded_blocks(&encoded)
    }

    fn write_encoded_blocks(&mut self, encoded: &[(PathBuf, Vec<u8>)]) -> Result<(), KvError> {
        let writes: Vec<DirectBlockWrite<'_>> = encoded
            .iter()
            .map(|(path, data)| DirectBlockWrite { path, data })
            .collect();
        self.io
            .write_blocks_batch(&writes)
            .map_err(|e| KvError::Io(io::Error::other(e.to_string())))?;
        self.stats.pages_written += encoded.len() as u64;
        Ok(())
    }

    /// Executes a deduplicated, offset-sorted [`PreIoReadPlan`] via `DirectBlockIo` and returns
    /// verified unpadded payloads aligned 1-to-1 with `plan.io_blocks`.
    pub fn fetch_plan(&mut self, plan: &PreIoReadPlan) -> Result<Vec<Vec<u8>>, KvError> {
        self.stats.plan_batches += 1;
        self.stats.vram_hits_skipped += plan.vram_hits as u64;
        self.stats.dedup_saved += plan.dedup_saved as u64;
        plan.drive_io(|keys| self.read_keys(keys))
    }

    /// Deduplicates and offset-sorts `(tag, key)` reads via [`PreIoReadPlan`], fetches unique
    /// blocks via `DirectBlockIo`, and passes `(tag, payload)` to `on_fetched` in request order.
    pub fn fetch_keys_with<E: From<KvError>>(
        &mut self,
        items: &[(usize, ColdBlockKey)],
        mut on_fetched: impl FnMut(usize, &[u8]) -> Result<(), E>,
    ) -> Result<(), E> {
        if items.is_empty() {
            return Ok(());
        }
        let reqs: Vec<ColdBlockRequest> = items
            .iter()
            .map(|&(_, key)| self.make_request(0, key))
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
        let paths: Vec<PathBuf> = keys.iter().map(|&k| self.block_path(k)).collect();
        let reads: Vec<DirectBlockRead<'_>> = paths
            .iter()
            .map(|path| DirectBlockRead {
                path,
                expected_len: self.disk_block_bytes,
            })
            .collect();
        self.io
            .submit_read_blocks_async(&reads)
            .map_err(|e| KvError::Io(io::Error::other(e.to_string())))
    }

    /// Reaps in-flight asynchronous reads matching `keys` and verifies headers and checksums.
    pub fn reap_read_keys_async(&mut self, keys: &[ColdBlockKey]) -> Result<Vec<Vec<u8>>, KvError> {
        if keys.is_empty() {
            return Ok(Vec::new());
        }
        let mut raw_bufs = vec![vec![0u8; self.disk_block_bytes]; keys.len()];
        let mut slices: Vec<&mut [u8]> = raw_bufs.iter_mut().map(Vec::as_mut_slice).collect();
        self.io
            .reap_read_blocks_async(&mut slices)
            .map_err(|e| KvError::Io(io::Error::other(e.to_string())))?;
        self.stats.pages_read += keys.len() as u64;
        let mut payloads = Vec::with_capacity(keys.len());
        for (&key, raw) in keys.iter().zip(&raw_bufs) {
            payloads.push(self.decode_block(key, raw)?);
        }
        Ok(payloads)
    }

    /// Drains and discards any pending asynchronous `DirectBlockIo` reads, returning the count drained.
    pub fn cancel_pending_async_reads(&mut self) -> usize {
        let n = self.io.pending_async_reads();
        if n > 0 {
            let mut discard = vec![vec![0u8; self.disk_block_bytes]; n];
            let mut slices: Vec<&mut [u8]> = discard.iter_mut().map(Vec::as_mut_slice).collect();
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

    fn read_keys(&mut self, keys: &[ColdBlockKey]) -> Result<Vec<Vec<u8>>, KvError> {
        if keys.is_empty() {
            return Ok(Vec::new());
        }
        let paths: Vec<PathBuf> = keys.iter().map(|&k| self.block_path(k)).collect();
        let reads: Vec<DirectBlockRead<'_>> = paths
            .iter()
            .map(|path| DirectBlockRead {
                path,
                expected_len: self.disk_block_bytes,
            })
            .collect();
        let mut raw = vec![Vec::new(); reads.len()];
        self.io
            .read_blocks_batch(&reads, &mut raw)
            .map_err(|e| KvError::Io(io::Error::other(e.to_string())))?;
        self.stats.pages_read += reads.len() as u64;

        let mut payloads = Vec::with_capacity(raw.len());
        for (&key, buf) in keys.iter().zip(&raw) {
            payloads.push(self.decode_block(key, buf)?);
        }
        Ok(payloads)
    }

    /// Zero-copy splits a recovered GQA page payload into `[k_data, k_scale, v_data, v_scale]`.
    pub fn unpack_gqa_planes<'a>(&self, payload: &'a [u8]) -> Result<[&'a [u8]; 4], KvError> {
        let Some([b0, b1, b2, b3]) = self.geometry.gqa_plane_bytes() else {
            return Err(KvError::InvalidPlan(
                "unpack_gqa_planes requires GQA DcBoxPageGeometry",
            ));
        };
        if payload.len() != self.payload_bytes {
            return Err(KvError::NvmeSizeMismatch(
                "GQA page payload length mismatch",
            ));
        }
        let (p0, r0) = payload.split_at(b0);
        let (p1, r1) = r0.split_at(b1);
        let (p2, p3) = r1.split_at(b2);
        debug_assert_eq!(p3.len(), b3);
        Ok([p0, p1, p2, p3])
    }

    /// Zero-copy splits a recovered absorbed MLA payload into `[c_kv_i8, c_kv_sc, k_pe_f16]`.
    pub fn unpack_mla_planes<'a>(&self, payload: &'a [u8]) -> Result<[&'a [u8]; 3], KvError> {
        if self.geometry != DcBoxPageGeometry::MlaAbsorbed {
            return Err(KvError::InvalidPlan(
                "unpack_mla_planes requires MlaAbsorbed DcBoxPageGeometry",
            ));
        }
        if payload.len() != self.payload_bytes {
            return Err(KvError::NvmeSizeMismatch(
                "MLA page payload length mismatch",
            ));
        }
        let [b0, b1, b2] = DcBoxPageGeometry::mla_plane_bytes();
        let (p0, r0) = payload.split_at(b0);
        let (p1, p2) = r0.split_at(b1);
        debug_assert_eq!(p2.len(), b2);
        Ok([p0, p1, p2])
    }

    /// Copies a recovered 4-plane payload into `slot` of strided destination planes `dst`.
    pub fn unpack_quad_into_slot(
        &self,
        payload: &[u8],
        slot: usize,
        dst: &mut [&mut [u8]; 4],
    ) -> Result<(), KvError> {
        let Some(strides) = self.geometry.quad_plane_bytes() else {
            return Err(KvError::InvalidPlan(
                "unpack_quad_into_slot requires a 4-plane DcBoxPageGeometry",
            ));
        };
        if payload.len() != self.payload_bytes {
            return Err(KvError::NvmeSizeMismatch(
                "quad page payload length mismatch",
            ));
        }
        let mut rest = payload;
        for (p, b) in strides.into_iter().enumerate() {
            let (plane, tail) = rest.split_at(b);
            dst[p][slot * b..(slot + 1) * b].copy_from_slice(plane);
            rest = tail;
        }
        Ok(())
    }

    fn encode_slices(&self, key: ColdBlockKey, slices: &[&[u8]]) -> Vec<u8> {
        debug_assert!(self.disk_block_bytes.is_multiple_of(DIRECT_BLOCK_ALIGN));
        let mut buf = vec![0u8; self.disk_block_bytes];
        let mut off = DC_BOX_COLD_HEADER_BYTES;
        for s in slices {
            buf[off..off + s.len()].copy_from_slice(s);
            off += s.len();
        }
        debug_assert_eq!(off, DC_BOX_COLD_HEADER_BYTES + self.payload_bytes);
        let checksum =
            fnv1a_64(&buf[DC_BOX_COLD_HEADER_BYTES..DC_BOX_COLD_HEADER_BYTES + self.payload_bytes]);
        buf[0..8].copy_from_slice(&DC_BOX_COLD_MAGIC);
        buf[8..10].copy_from_slice(&key.layer.to_le_bytes());
        buf[10..12].copy_from_slice(&key.head_group.to_le_bytes());
        buf[12..16].copy_from_slice(&key.page_id.to_le_bytes());
        buf[16..20].copy_from_slice(&(self.payload_bytes as u32).to_le_bytes());
        buf[20..24].copy_from_slice(&self.geom_tag.to_le_bytes());
        buf[24..32].copy_from_slice(&checksum.to_le_bytes());
        buf
    }

    fn decode_block(&self, expected_key: ColdBlockKey, raw: &[u8]) -> Result<Vec<u8>, KvError> {
        if raw.len() != self.disk_block_bytes || raw[0..8] != DC_BOX_COLD_MAGIC {
            return Err(KvError::NvmeCorruptBlob("invalid DC-Box cold block header"));
        }
        let layer = u16::from_le_bytes([raw[8], raw[9]]);
        let head_group = u16::from_le_bytes([raw[10], raw[11]]);
        let page_id = u32::from_le_bytes([raw[12], raw[13], raw[14], raw[15]]);
        let payload_len = u32::from_le_bytes([raw[16], raw[17], raw[18], raw[19]]) as usize;
        let geom_tag = u32::from_le_bytes([raw[20], raw[21], raw[22], raw[23]]);
        let stored_sum = u64::from_le_bytes([
            raw[24], raw[25], raw[26], raw[27], raw[28], raw[29], raw[30], raw[31],
        ]);
        if ColdBlockKey::new(layer, head_group, page_id) != expected_key
            || payload_len != self.payload_bytes
            || geom_tag != self.geom_tag
        {
            return Err(KvError::NvmeCorruptBlob(
                "DC-Box cold block metadata mismatch",
            ));
        }
        let payload = &raw[DC_BOX_COLD_HEADER_BYTES..DC_BOX_COLD_HEADER_BYTES + payload_len];
        if fnv1a_64(payload) != stored_sum {
            return Err(KvError::NvmeCorruptBlob(
                "DC-Box cold block checksum mismatch",
            ));
        }
        Ok(payload.to_vec())
    }
}

impl Drop for DcBoxColdArchive {
    fn drop(&mut self) {
        let _ = self.cancel_pending_async_reads();
        self.apst_keepalive = None;
        if self.cleanup_on_drop {
            let _ = fs::remove_dir_all(&self.root_dir);
        }
    }
}

fn check_plane_lengths(planes: &[&[u8]], expected: &[usize]) -> Result<(), KvError> {
    for (plane, &exp) in planes.iter().zip(expected) {
        if plane.len() != exp {
            return Err(KvError::NvmeSizeMismatch(
                "DC-Box cold page plane byte length mismatch",
            ));
        }
    }
    Ok(())
}
