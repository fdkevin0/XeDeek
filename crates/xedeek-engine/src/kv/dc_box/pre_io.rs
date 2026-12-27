//! Pre-I/O cross-query/slot block deduplication, VRAM-resident filtering, and offset-sorted
//! NVMe coalescing before `DirectBlockIo` (`io_uring`) SQE submission.

use std::collections::HashMap;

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
    /// Builds a [`PreIoReadPlan`] from `requests`, filtering out blocks where `is_vram_resident`
    /// returns `true`, deduplicating overlapping cold keys across queries/slots, and sorting the
    /// remaining NVMe reads by ascending `file_offset` for sequential coalescing.
    #[must_use]
    pub fn build(
        requests: &[ColdBlockRequest],
        is_vram_resident: impl Fn(ColdBlockKey) -> bool,
    ) -> Self {
        let mut unique_offsets: HashMap<ColdBlockKey, u64> = HashMap::new();
        let mut raw_resolutions: Vec<(usize, Option<ColdBlockKey>)> =
            Vec::with_capacity(requests.len());
        let mut vram_hits = 0usize;
        let mut dedup_saved = 0usize;

        for req in requests {
            if is_vram_resident(req.key) {
                vram_hits += 1;
                raw_resolutions.push((req.requester_id, None));
                continue;
            }
            match unique_offsets.entry(req.key) {
                std::collections::hash_map::Entry::Vacant(v) => {
                    v.insert(req.file_offset);
                }
                std::collections::hash_map::Entry::Occupied(mut o) => {
                    dedup_saved += 1;
                    if req.file_offset < *o.get() {
                        *o.get_mut() = req.file_offset;
                    }
                }
            }
            raw_resolutions.push((req.requester_id, Some(req.key)));
        }

        let mut io_blocks: Vec<PlannedIoBlock> = unique_offsets
            .into_iter()
            .map(|(key, file_offset)| PlannedIoBlock { key, file_offset })
            .collect();
        io_blocks.sort_unstable_by_key(|b| (b.file_offset, b.key));

        let key_to_io_idx: HashMap<ColdBlockKey, usize> = io_blocks
            .iter()
            .enumerate()
            .map(|(idx, b)| (b.key, idx))
            .collect();

        let resolutions = requests
            .iter()
            .zip(raw_resolutions)
            .map(|(req, (requester_id, maybe_cold))| match maybe_cold {
                None => (requester_id, ResolvedBlockSource::VramResident(req.key)),
                Some(key) => (
                    requester_id,
                    ResolvedBlockSource::NvmeFetched(key_to_io_idx[&key]),
                ),
            })
            .collect();

        Self {
            io_blocks,
            resolutions,
            vram_hits,
            dedup_saved,
        }
    }

    /// Drives `fetch_batch` over the deduplicated, offset-sorted cold block keys and verifies
    /// the returned payload vector matches the planned block count.
    pub fn drive_io<T, E>(
        &self,
        fetch_batch: impl FnOnce(&[ColdBlockKey]) -> Result<Vec<T>, E>,
    ) -> Result<Vec<T>, E> {
        let keys: Vec<ColdBlockKey> = self.io_blocks.iter().map(|b| b.key).collect();
        let payloads = fetch_batch(&keys)?;
        debug_assert_eq!(payloads.len(), self.io_blocks.len());
        Ok(payloads)
    }

    /// Maps fetched payloads (1-to-1 with [`Self::io_blocks`]) back to `requester_id`.
    ///
    /// Returns `(key, Some(&payload))` for NVMe-fetched blocks and `(key, None)` for VRAM hits.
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
                ResolvedBlockSource::NvmeFetched(idx) => {
                    (self.io_blocks[idx].key, fetched.get(idx))
                }
            })
            .collect()
    }

    /// Groups consecutive `block_bytes`-spaced reads in [`Self::io_blocks`] into sequential extents
    /// `(start_offset, num_blocks)` for NVMe sequential-read coalescing analysis.
    #[must_use]
    pub fn contiguous_extents(&self, block_bytes: u64) -> Vec<(u64, usize)> {
        if self.io_blocks.is_empty() || block_bytes == 0 {
            return Vec::new();
        }
        let mut extents = Vec::new();
        let mut run_start = self.io_blocks[0].file_offset;
        let mut run_len = 1usize;
        for blk in &self.io_blocks[1..] {
            let expected = run_start.saturating_add((run_len as u64).saturating_mul(block_bytes));
            if blk.file_offset == expected {
                run_len += 1;
            } else {
                extents.push((run_start, run_len));
                run_start = blk.file_offset;
                run_len = 1;
            }
        }
        extents.push((run_start, run_len));
        extents
    }
}
