//! Binary types, content-addressed hashes, 4 KiB-aligned `.blk`/`.box` headers, and bounds-checked
//! `index.bin` (v5/v6/v7) codec for the L2 NVMe KV block pool and cold session extents.

use crate::kv::error::KvError;
use sha2::{Digest, Sha256};
use std::fmt;
use std::path::PathBuf;
use std::sync::Arc;
use xedeek_runtime::api::MultimodalSpanKey;

pub use xedeek_core::fnv1a_64;

/// Alignment granularity (4 KiB) for `O_DIRECT` block files and headers.
pub const DIRECT_IO_ALIGN: usize = 4096;
/// Maximum logical payload bytes stored in one content-addressed KV pool block (`1 MiB`).
pub const KV_BLOCK_DATA_BYTES: usize = 1024 * 1024;
/// Default bounded in-memory prefetch cache budget for multi-session L2 NVMe warm-up (`64 MiB`).
pub const DEFAULT_PREFETCH_CACHE_BYTES: usize = 64 * 1024 * 1024;
/// Magic header for `index.bin`.
pub const INDEX_MAGIC: [u8; 8] = *b"XDKIDX01";
/// Legacy v5 index format version (read-compatible on upgrade; text-only checkpoints).
pub const INDEX_VERSION_V5: u32 = 5;
/// Legacy v6 index format version (read-compatible on upgrade; adds `multimodal_spans`).
pub const INDEX_VERSION_V6: u32 = 6;
/// Current v7 index format version (adds generation-isolated `.box` / cold `.blk` extent refs).
pub const INDEX_VERSION_V7: u32 = 7;
/// Magic header for 4 KiB-aligned content-addressed `.box` cold session metadata files.
pub const BOX_MAGIC: [u8; 8] = *b"XDKBOX01";
const BOX_DIR_MAGIC: [u8; 8] = *b"XDKBDR01";
const BOX_DIR_VERSION: u32 = 1;
/// Upper bound on serialized `DC-Box` summary bytes inside one [`ColdBoxDirectory`] (`16 MiB`).
pub const MAX_COLD_BOX_SUMMARY_BYTES: usize = 16 * 1024 * 1024;

/// Physical file kind stored in the content-addressed NVMe block pool.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum PoolBlockKind {
    /// Content-addressed KV / hot-state `.blk` block (`BLOCK_MAGIC`).
    Blk,
    /// Content-addressed cold session `.box` index/summary block (`BOX_MAGIC`).
    Box,
}

impl PoolBlockKind {
    /// Returns the 8-byte on-disk header magic for this block kind.
    #[must_use]
    pub const fn magic(self) -> [u8; 8] {
        match self {
            Self::Blk => BLOCK_MAGIC,
            Self::Box => BOX_MAGIC,
        }
    }

    /// Returns the lowercase filename extension (`"blk"` or `"box"`).
    #[must_use]
    pub const fn ext(self) -> &'static str {
        match self {
            Self::Blk => "blk",
            Self::Box => "box",
        }
    }
}
/// Maximum `multimodal_spans` entries accepted per checkpoint during index decoding.
pub const MAX_MULTIMODAL_SPANS: usize = 64;
/// Maximum `hot_expert_sketch` element count accepted during index decoding.
pub const MAX_SKETCH_ELEMS: usize = 65_536;
/// Upper bound on `token_count` accepted during index decoding (~16 MiB).
pub const MAX_TOKEN_COUNT: usize = 4_194_304;
/// Upper bound on entry count accepted during index decoding.
pub const MAX_ENTRY_COUNT: usize = 1_048_576;
/// Upper bound on block references per single checkpoint (`262_144 * 1 MiB = 256 GiB`).
pub const MAX_BLOCK_COUNT: usize = 262_144;
/// Magic header for 4 KiB-aligned content-addressed `.blk` pool files.
pub const BLOCK_MAGIC: [u8; 8] = *b"XDKBLK01";
/// Current `.blk` file format version.
pub const BLOCK_VERSION: u32 = 1;
/// Fixed header size (4 KiB) at the start of every `.blk` file.
pub const BLOCK_HEADER_BYTES: usize = DIRECT_IO_ALIGN;

const BLOCK_PACKED_HEADER_BYTES: usize = 64;
const INDEX_HEADER_BYTES: usize = 24;

macro_rules! check_err {
    ($c:expr, $e:expr) => {
        if !($c) {
            return Err($e);
        }
    };
}

/// Returns `true` iff every span in `query_spans` starting before `prefix_len` matches
/// `cached_spans` element-for-element.
#[must_use]
pub(crate) fn spans_match_prefix(
    query_spans: &[MultimodalSpanKey],
    prefix_len: usize,
    cached_spans: &[MultimodalSpanKey],
) -> bool {
    let mut qi = query_spans.iter().filter(|s| s.token_offset < prefix_len);
    let mut ci = cached_spans.iter();
    loop {
        match (qi.next(), ci.next()) {
            (Some(q), Some(c)) if q == c => {}
            (None, None) => return true,
            _ => return false,
        }
    }
}

/// Collects the prefix subset of `spans` starting strictly before `prefix_len`.
#[must_use]
pub(crate) fn spans_for_prefix(
    spans: &[MultimodalSpanKey],
    prefix_len: usize,
) -> Vec<MultimodalSpanKey> {
    spans
        .iter()
        .copied()
        .filter(|s| s.token_offset < prefix_len)
        .collect()
}

/// Content-addressed 128-bit prefix of SHA-256, guaranteed to format as 32 lowercase hex chars.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PrefixHash([u8; 16]);

impl PrefixHash {
    fn from_sha256(mut h: Sha256, fp: &str, count: usize, feed: impl FnOnce(&mut Sha256)) -> Self {
        h.update((fp.len() as u64).to_le_bytes());
        h.update(fp.as_bytes());
        h.update((count as u64).to_le_bytes());
        feed(&mut h);
        let mut prefix = [0u8; 16];
        prefix.copy_from_slice(&h.finalize()[..16]);
        Self(prefix)
    }

    /// Computes the deterministic 128-bit checkpoint hash from `model_fingerprint` and `tokens`.
    pub fn compute(model_fingerprint: &str, tokens: &[i32]) -> Self {
        Self::compute_with_multimodal(model_fingerprint, tokens, &[])
    }

    /// Computes the deterministic 128-bit checkpoint hash from `model_fingerprint`, `tokens`,
    /// and `spans`. Returns the exact bit-identical digest as [`Self::compute`] when `spans` is empty.
    pub fn compute_with_multimodal(
        model_fingerprint: &str,
        tokens: &[i32],
        spans: &[MultimodalSpanKey],
    ) -> Self {
        Self::from_sha256(Sha256::new(), model_fingerprint, tokens.len(), |h| {
            for &t in tokens {
                h.update(t.to_le_bytes());
            }
            if !spans.is_empty() {
                h.update(b"XDKMM01");
                h.update((spans.len() as u64).to_le_bytes());
                for s in spans {
                    h.update((s.token_offset as u64).to_le_bytes());
                    h.update((s.num_tokens as u64).to_le_bytes());
                    for g in s.grid_thw {
                        h.update(g.to_le_bytes());
                    }
                    h.update(s.content_hash);
                }
            }
        })
    }

    /// Computes the deterministic 128-bit `.blk` hash from `model_fingerprint` and `payload`.
    pub fn compute_block(model_fingerprint: &str, payload: &[u8]) -> Self {
        Self::compute_pool_block(PoolBlockKind::Blk, model_fingerprint, payload)
    }

    /// Computes the deterministic 128-bit `.box` hash from `model_fingerprint` and `payload`.
    pub fn compute_box(model_fingerprint: &str, payload: &[u8]) -> Self {
        Self::compute_pool_block(PoolBlockKind::Box, model_fingerprint, payload)
    }

    /// Computes a domain-separated 128-bit content hash for `kind` (`.blk` or `.box`).
    pub fn compute_pool_block(
        kind: PoolBlockKind,
        model_fingerprint: &str,
        payload: &[u8],
    ) -> Self {
        let mut h = Sha256::new();
        h.update(kind.magic());
        Self::from_sha256(h, model_fingerprint, payload.len(), |h| h.update(payload))
    }

    /// Parses a 32-character lowercase hexadecimal string into a [`PrefixHash`].
    pub fn from_hex(s: &str) -> Result<Self, KvError> {
        let mut out = [0u8; 16];
        let ok = s.len() == 32
            && s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
            && xedeek_core::hex_decode_to_slice(s, &mut out);
        check_err!(ok, KvError::NvmeInvalidHash(s.to_owned()));
        Ok(Self(out))
    }

    /// Encodes the hash as a 32-byte lowercase ASCII hex array.
    pub fn to_hex_bytes(self) -> [u8; 32] {
        let mut out = [0u8; 32];
        let _ = xedeek_core::hex_encode_to_slice(&self.0, &mut out);
        out
    }

    /// Formats the hash as a 32-character lowercase hex `String`.
    pub fn to_hex(self) -> String {
        xedeek_core::hex_encode(&self.0)
    }
    /// Two-character hex shard directory prefix (e.g. `"ab"`).
    pub fn shard_prefix(self) -> String {
        xedeek_core::hex_encode(&self.0[..1])
    }
    /// Returns the raw 16-byte content hash.
    pub const fn as_bytes(self) -> [u8; 16] {
        self.0
    }
    /// Wraps a raw 16-byte hash digest.
    pub const fn from_bytes(bytes: [u8; 16]) -> Self {
        Self(bytes)
    }
}

impl fmt::Debug for PrefixHash {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_tuple("PrefixHash").field(&self.to_hex()).finish()
    }
}
impl fmt::Display for PrefixHash {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.to_hex())
    }
}
impl std::str::FromStr for PrefixHash {
    type Err = KvError;
    fn from_str(s: &str) -> Result<Self, Self::Err> {
        Self::from_hex(s)
    }
}

/// Metadata record persisted in `index.bin` (v5) for a content-addressed prefix checkpoint.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DiskCheckpointMeta {
    /// Process-local write identity for pending lookups. Assigned by `store_async` and
    /// omitted from `index.bin`, where the block hashes already identify the payload.
    pub write_id: u64,
    /// Content-addressed 128-bit prefix hash (`None` before `store_async` computes it).
    pub hash: Option<PrefixHash>,
    /// Model fingerprint invalidating stale caches when model weights change.
    pub model_fingerprint: String,
    /// Number of tokens in `tokens`.
    pub token_count: u32,
    /// Creation timestamp (epoch seconds).
    pub created_epoch_s: i64,
    /// Last access timestamp (epoch seconds).
    pub last_access_epoch_s: i64,
    /// Hit count used by H-GDSF utility scoring.
    pub hit_count: u32,
    /// Sum of 4 KiB-aligned on-disk sizes of all referenced `.blk` files.
    pub payload_bytes: u64,
    /// Logical `state_slab` payload size in bytes.
    pub state_bytes: u64,
    /// Whether `next_token` is populated.
    pub has_next_token: bool,
    /// Predicted next token ID when `has_next_token` is `true`.
    pub next_token: i32,
    /// Whether `aux_hidden` is populated.
    pub has_aux: bool,
    /// Start position of the auxiliary hidden-state window.
    pub aux_start_pos: i32,
    /// Number of rows in the auxiliary hidden-state window.
    pub aux_rows: u32,
    /// Number of auxiliary layers.
    pub num_aux_layers: u32,
    /// Number of 16-bit elements in `aux_hidden`.
    pub aux_elems: u64,
    /// GDN convolutional state byte size.
    pub gdn_conv_bytes: u64,
    /// GDN recurrent state byte size.
    pub gdn_rec_bytes: u64,
    /// QSA page count.
    pub qsa_num_pages: u64,
    /// QSA K bytes per layer.
    pub qsa_k_bytes_per_layer: u64,
    /// QSA S bytes per layer.
    pub qsa_s_bytes_per_layer: u64,
    /// QSA index bytes per layer.
    pub qsa_idx_bytes_per_layer: u64,
    /// PLE history byte size.
    pub ple_hist_bytes: u64,
    /// Recent two-token history.
    pub tok_hist: [i32; 2],
    /// Exact token prefix sequence.
    pub tokens: Vec<i32>,
    /// Optional hot expert sketch (`[num_layers * top_k]`).
    pub hot_expert_sketch: Vec<u16>,
    /// Ordered content-addressed `.blk` block hashes reconstructing `state_slab` + `aux_hidden`.
    pub block_hashes: Vec<PrefixHash>,
    /// Content-addressed multimodal spans covering images inside `tokens` (sorted by `token_offset`).
    pub multimodal_spans: Vec<MultimodalSpanKey>,
    /// Monotonic checkpoint generation assigned on persistence (`0` for legacy v5/v6 entries).
    pub checkpoint_gen: u64,
    /// Exact logical byte length of the serialized `.box` cold session metadata (`0` when absent).
    pub box_bytes: u64,
    /// Ordered content-addressed `.box` metadata block hashes (`BOX_MAGIC`).
    pub box_block_hashes: Vec<PrefixHash>,
    /// Exact unpadded logical payload bytes per cold KV `.blk` page extent (`0` when absent).
    pub cold_kv_page_bytes: u32,
    /// Logical count of cold KV pages persisted by reference (`0` = standard inline checkpoint).
    pub cold_kv_page_count: u32,
    /// Ordered content-addressed immutable `.blk` cold KV page extent hashes (`BLOCK_MAGIC`).
    pub cold_kv_block_hashes: Vec<PrefixHash>,
}

impl DiskCheckpointMeta {
    /// Creates metadata for `model_fingerprint`, `tokens`, and `state_bytes` with defaults.
    pub fn new(model_fingerprint: impl Into<String>, tokens: Vec<i32>, state_bytes: u64) -> Self {
        Self {
            model_fingerprint: model_fingerprint.into(),
            token_count: u32::try_from(tokens.len()).unwrap_or(u32::MAX),
            hit_count: 1,
            state_bytes,
            tokens,
            ..Self::default()
        }
    }

    pub(crate) fn validated_block_lens(&self) -> Result<(usize, usize, Vec<usize>), KvError> {
        let sz = KvError::NvmeSizeMismatch;
        let state = usize::try_from(self.state_bytes)
            .map_err(|_| sz("meta state_bytes overflows usize"))?;
        let aux = if self.has_aux {
            usize::try_from(self.aux_elems)
                .ok()
                .and_then(|n| n.checked_mul(2))
                .ok_or(sz("meta aux_bytes overflow"))?
        } else {
            0
        };
        let total = state
            .div_ceil(KV_BLOCK_DATA_BYTES)
            .checked_add(aux.div_ceil(KV_BLOCK_DATA_BYTES))
            .filter(|&n| n <= MAX_BLOCK_COUNT)
            .ok_or(sz("checkpoint block count exceeds cap"))?;
        let mut lens = Vec::with_capacity(total);
        for rem in [state, aux] {
            lens.extend(core::iter::repeat_n(
                KV_BLOCK_DATA_BYTES,
                rem / KV_BLOCK_DATA_BYTES,
            ));
            if rem % KV_BLOCK_DATA_BYTES != 0 {
                lens.push(rem % KV_BLOCK_DATA_BYTES);
            }
        }
        let ok = self.block_hashes.len() == lens.len();
        check_err!(
            ok,
            KvError::NvmeCorruptBlob("checkpoint block_hashes count mismatch")
        );
        Ok((state, aux, lens))
    }

    /// Returns `true` when this checkpoint carries `.box` / cold `.blk` extent references.
    #[must_use]
    pub fn has_cold_extents(&self) -> bool {
        !self.box_block_hashes.is_empty()
            || !self.cold_kv_block_hashes.is_empty()
            || self.cold_kv_page_count > 0
    }

    pub(crate) fn validated_box_lens(&self) -> Result<(usize, Vec<usize>), KvError> {
        let sz = KvError::NvmeSizeMismatch;
        let box_len =
            usize::try_from(self.box_bytes).map_err(|_| sz("meta box_bytes overflows usize"))?;
        let expected_blocks = box_len.div_ceil(KV_BLOCK_DATA_BYTES);
        check_err!(
            expected_blocks <= MAX_BLOCK_COUNT,
            sz("checkpoint box block count exceeds cap")
        );
        let mut lens = Vec::with_capacity(expected_blocks);
        lens.extend(core::iter::repeat_n(
            KV_BLOCK_DATA_BYTES,
            box_len / KV_BLOCK_DATA_BYTES,
        ));
        if box_len % KV_BLOCK_DATA_BYTES != 0 {
            lens.push(box_len % KV_BLOCK_DATA_BYTES);
        }
        check_err!(
            self.box_block_hashes.len() == lens.len(),
            KvError::NvmeCorruptBlob("checkpoint box_block_hashes count mismatch")
        );
        Ok((box_len, lens))
    }

    pub(crate) fn validated_cold_kv_lens(&self) -> Result<Vec<usize>, KvError> {
        if self.cold_kv_block_hashes.is_empty() {
            return Ok(Vec::new());
        }
        let pb = self.cold_kv_page_bytes as usize;
        let ok = (1..=KV_BLOCK_DATA_BYTES).contains(&pb)
            && self.cold_kv_block_hashes.len() <= MAX_BLOCK_COUNT;
        check_err!(
            ok,
            KvError::NvmeCorruptBlob("invalid cold_kv_page_bytes or extent count")
        );
        Ok(vec![pb; self.cold_kv_block_hashes.len()])
    }
}

/// Compact `.box` cold session directory mapping `(layer, logical_page)` coordinates to
/// immutable `.blk` extent indices inside [`DiskCheckpointMeta::cold_kv_block_hashes`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct ColdBoxDirectory {
    /// Number of KV layers covered by this cold session.
    pub num_kv_layers: u32,
    /// Total logical pages covered by the session (`token_count.div_ceil(KV_PAGE_TOKENS)`).
    pub total_pages: u32,
    /// Leading `L0` sink pages captured inline in the `O(1)` hot state blob.
    pub hot_sink_pages: u32,
    /// First logical page index of the `L1_hot` tail captured inline in the `O(1)` hot blob.
    pub hot_tail_start_page: u32,
    /// Number of `L1_hot` tail pages captured inline in the `O(1)` hot state blob.
    pub hot_tail_pages: u32,
    /// Ordered `(layer_idx, logical_page)` entries aligned 1-to-1 with `cold_kv_block_hashes`.
    pub cold_entries: Vec<(u16, u32)>,
    /// Optional compact serialized `DC-Box` / QSA summary bytes for instant sparse scoring.
    pub dc_box_summary: Vec<u8>,
}

impl ColdBoxDirectory {
    /// Encodes this cold session directory into a checksummed binary payload for `.box` storage.
    #[must_use]
    pub fn encode(&self) -> Vec<u8> {
        let entries = &self.cold_entries[..self.cold_entries.len().min(MAX_BLOCK_COUNT)];
        let summary =
            &self.dc_box_summary[..self.dc_box_summary.len().min(MAX_COLD_BOX_SUMMARY_BYTES)];
        let mut out = Vec::with_capacity(48 + entries.len() * 6 + summary.len());
        out.extend_from_slice(&BOX_DIR_MAGIC);
        BOX_DIR_VERSION.write_le(&mut out);
        self.num_kv_layers.write_le(&mut out);
        self.total_pages.write_le(&mut out);
        self.hot_sink_pages.write_le(&mut out);
        self.hot_tail_start_page.write_le(&mut out);
        self.hot_tail_pages.write_le(&mut out);
        (entries.len() as u32).write_le(&mut out);
        for &(layer, page) in entries {
            layer.write_le(&mut out);
            page.write_le(&mut out);
        }
        (summary.len() as u32).write_le(&mut out);
        out.extend_from_slice(summary);
        let csum = fnv1a_64(&out);
        csum.write_le(&mut out);
        out
    }

    /// Decodes and validates a [`ColdBoxDirectory`] payload read from `.box` storage.
    pub fn decode(raw: &[u8]) -> Result<Self, KvError> {
        let err = KvError::NvmeCorruptBlob;
        check_err!(
            raw.len() >= 48,
            err("cold box directory shorter than header")
        );
        let (body, tail) = raw.split_at(raw.len() - 8);
        let stored_csum = u64::from_le_bytes(tail.try_into().expect("8-byte checksum"));
        check_err!(
            fnv1a_64(body) == stored_csum,
            err("cold box directory checksum mismatch")
        );
        let mut r = SliceReader::new(body);
        check_err!(
            r.read_bytes(8)? == BOX_DIR_MAGIC,
            err("invalid cold box directory magic")
        );
        check_err!(
            r.le::<u32>()? == BOX_DIR_VERSION,
            err("unsupported cold box directory version")
        );
        let (num_kv_layers, total_pages, hot_sink_pages, hot_tail_start_page, hot_tail_pages) =
            (r.le()?, r.le()?, r.le()?, r.le()?, r.le()?);
        let cold_entries = r.read_vec(
            None,
            MAX_BLOCK_COUNT,
            6,
            "cold box entries exceed bounds",
            |r| Ok((r.le::<u16>()?, r.le::<u32>()?)),
        )?;
        let summary_len = r.le::<u32>()? as usize;
        check_err!(
            summary_len <= MAX_COLD_BOX_SUMMARY_BYTES,
            err("cold box summary exceeds cap")
        );
        let dc_box_summary = r.read_bytes(summary_len)?.to_vec();
        Ok(Self {
            num_kv_layers,
            total_pages,
            hot_sink_pages,
            hot_tail_start_page,
            hot_tail_pages,
            cold_entries,
            dc_box_summary,
        })
    }
}

/// Decoded 4 KiB `.blk` block header stored at offset `0` of every content-addressed block file.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct BlockHeader {
    /// Exact logical payload bytes stored in this block (`<= KV_BLOCK_DATA_BYTES`).
    pub payload_bytes: u32,
    /// Exact 4 KiB-aligned on-disk file length (`align_up_4k(4096 + payload_bytes)`).
    pub total_file_bytes: u32,
    /// FNV-1a 64-bit checksum over the logical payload bytes.
    pub payload_checksum: u64,
    /// 32-byte lowercase ASCII hex content hash of `(model_fingerprint, payload)`.
    pub hash_bytes: [u8; 32],
}

impl BlockHeader {
    /// Encodes this header into a zero-padded 4 KiB `.blk` header page (`BLOCK_MAGIC`).
    pub fn encode(&self) -> [u8; BLOCK_HEADER_BYTES] {
        self.encode_with_magic(BLOCK_MAGIC)
    }

    /// Encodes this header with `magic` (`BLOCK_MAGIC` or `BOX_MAGIC`) into a 4 KiB header page.
    pub fn encode_with_magic(&self, magic: [u8; 8]) -> [u8; BLOCK_HEADER_BYTES] {
        let mut b = [0u8; BLOCK_HEADER_BYTES];
        b[0..8].copy_from_slice(&magic);
        b[8..12].copy_from_slice(&BLOCK_VERSION.to_le_bytes());
        b[12..16].copy_from_slice(&(BLOCK_HEADER_BYTES as u32).to_le_bytes());
        b[16..20].copy_from_slice(&self.payload_bytes.to_le_bytes());
        b[20..24].copy_from_slice(&self.total_file_bytes.to_le_bytes());
        b[24..32].copy_from_slice(&self.payload_checksum.to_le_bytes());
        b[32..BLOCK_PACKED_HEADER_BYTES].copy_from_slice(&self.hash_bytes);
        b
    }

    /// Decodes and validates a 4 KiB `.blk` header block (`BLOCK_MAGIC`).
    pub fn decode(block: &[u8]) -> Result<Self, KvError> {
        Self::decode_with_magic(block, BLOCK_MAGIC)
    }

    /// Decodes and validates a 4 KiB `.blk` or `.box` header block matching `expected_magic`.
    pub fn decode_with_magic(block: &[u8], expected_magic: [u8; 8]) -> Result<Self, KvError> {
        let blk = KvError::NvmeCorruptBlob;
        check_err!(
            block.len() >= BLOCK_PACKED_HEADER_BYTES,
            blk("block header shorter than 64 bytes")
        );
        let mut r = SliceReader::new(block);
        check_err!(
            r.read_bytes(8)? == expected_magic,
            blk("invalid block magic")
        );
        let (ver, hdr_sz, pb, tb, csum): (u32, u32, u32, u32, u64) =
            (r.le()?, r.le()?, r.le()?, r.le()?, r.le()?);
        let v_ok = ver == BLOCK_VERSION && hdr_sz as usize == BLOCK_HEADER_BYTES;
        check_err!(v_ok, blk("unsupported block version or header size"));
        let exp = checked_align_up_4k(BLOCK_HEADER_BYTES + pb as usize)
            .ok_or(blk("block size overflow"))?;
        let s_ok = pb as usize <= KV_BLOCK_DATA_BYTES && tb as usize == exp;
        check_err!(s_ok, blk("invalid block payload or file size"));
        Ok(Self {
            payload_bytes: pb,
            total_file_bytes: tb,
            payload_checksum: csum,
            hash_bytes: r.read_array::<32>()?,
        })
    }
}

/// Computes the exact 4 KiB-aligned on-disk file byte length for a `.blk` payload of `payload_len`.
pub const fn block_disk_bytes(payload_len: usize) -> usize {
    align_up_4k(BLOCK_HEADER_BYTES + payload_len)
}
/// Rounds `n` up to the next multiple of [`DIRECT_IO_ALIGN`] (4 KiB), saturating on overflow.
pub const fn align_up_4k(n: usize) -> usize {
    n.div_ceil(DIRECT_IO_ALIGN).saturating_mul(DIRECT_IO_ALIGN)
}
/// Checked variant of [`align_up_4k`], returning `None` on overflow.
pub const fn checked_align_up_4k(n: usize) -> Option<usize> {
    n.div_ceil(DIRECT_IO_ALIGN).checked_mul(DIRECT_IO_ALIGN)
}
/// Rounds `u64` `n` up to the next multiple of [`DIRECT_IO_ALIGN`] (4 KiB), saturating on overflow.
pub const fn align_up_4k_u64(n: u64) -> u64 {
    n.div_ceil(DIRECT_IO_ALIGN as u64)
        .saturating_mul(DIRECT_IO_ALIGN as u64)
}

/// Configuration for [`crate::kv::nvme::NvmePrefixStore`].
#[derive(Clone)]
pub struct NvmePrefixStoreConfig {
    /// Root cache directory containing `index.bin` and `blocks/<shard>/<block_hash>.blk`.
    pub cache_dir: PathBuf,
    /// Maximum total unique `.blk` disk footprint before H-GDSF eviction triggers (default 32 GiB).
    pub max_disk_bytes: u64,
    /// Sliding TTL in seconds (`<= 0` disables TTL expiry; default 72 hours).
    pub ttl_seconds: i64,
    /// Maximum queued async write jobs before backpressure drops new jobs (default 32).
    pub max_pending_writes: usize,
    /// Maximum queued async write bytes before backpressure drops overflow (default 2 GiB).
    pub max_pending_write_bytes: usize,
    /// Bounded in-memory prefetch cache cap in bytes for `prefetch_session_blocks` (default 64 MiB).
    pub prefetch_cache_bytes: usize,
    /// Optional deterministic clock callback returning epoch seconds for tests.
    pub clock_epoch_s: Option<Arc<dyn Fn() -> i64 + Send + Sync>>,
}

impl Default for NvmePrefixStoreConfig {
    fn default() -> Self {
        Self {
            cache_dir: PathBuf::new(),
            max_disk_bytes: 32 * 1024 * 1024 * 1024,
            ttl_seconds: 72 * 3600,
            max_pending_writes: 32,
            max_pending_write_bytes: 2 * 1024 * 1024 * 1024,
            prefetch_cache_bytes: DEFAULT_PREFETCH_CACHE_BYTES,
            clock_epoch_s: None,
        }
    }
}

impl fmt::Debug for NvmePrefixStoreConfig {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("NvmePrefixStoreConfig")
            .field("cache_dir", &self.cache_dir)
            .field("max_disk_bytes", &self.max_disk_bytes)
            .field("ttl_seconds", &self.ttl_seconds)
            .field("max_pending_writes", &self.max_pending_writes)
            .field("max_pending_write_bytes", &self.max_pending_write_bytes)
            .field("prefetch_cache_bytes", &self.prefetch_cache_bytes)
            .field("clock_epoch_s", &self.clock_epoch_s.is_some())
            .finish()
    }
}

trait LeCodec: Sized {
    fn write_le(self, out: &mut Vec<u8>);
    fn read_le(r: &mut SliceReader<'_>) -> Result<Self, KvError>;
}

macro_rules! impl_le_codec {
    ($($t:ty => $n:literal),+ $(,)?) => {$(
        impl LeCodec for $t {
            fn write_le(self, out: &mut Vec<u8>) { out.extend_from_slice(&self.to_le_bytes()); }
            fn read_le(r: &mut SliceReader<'_>) -> Result<Self, KvError> {
                Ok(<$t>::from_le_bytes(r.read_array::<$n>()?))
            }
        }
    )+};
}
impl_le_codec!(u8 => 1, u16 => 2, u32 => 4, i32 => 4, u64 => 8, i64 => 8);

/// Single wire-order definition for all `DiskCheckpointMeta` scalar fields in `index.bin` v5.
macro_rules! meta_scalars {
    (write $m:expr, $out:expr) => {
        meta_scalars!(@each write $m, $out; created_epoch_s, last_access_epoch_s, payload_bytes, state_bytes);
        (u8::from($m.has_next_token) | (u8::from($m.has_aux) << 1)).write_le($out);
        meta_scalars!(@each write $m, $out;
            next_token, aux_start_pos, aux_rows, num_aux_layers, aux_elems,
            gdn_conv_bytes, gdn_rec_bytes, qsa_num_pages, qsa_k_bytes_per_layer,
            qsa_s_bytes_per_layer, qsa_idx_bytes_per_layer, ple_hist_bytes);
        $m.tok_hist[0].write_le($out);
        $m.tok_hist[1].write_le($out);
        $m.hit_count.write_le($out);
    };
    (read $m:expr, $r:expr) => {
        meta_scalars!(@each read $m, $r; created_epoch_s, last_access_epoch_s, payload_bytes, state_bytes);
        let flags: u8 = $r.le()?;
        ($m.has_next_token, $m.has_aux) = ((flags & 0x01) != 0, (flags & 0x02) != 0);
        meta_scalars!(@each read $m, $r;
            next_token, aux_start_pos, aux_rows, num_aux_layers, aux_elems,
            gdn_conv_bytes, gdn_rec_bytes, qsa_num_pages, qsa_k_bytes_per_layer,
            qsa_s_bytes_per_layer, qsa_idx_bytes_per_layer, ple_hist_bytes);
        $m.tok_hist = [$r.le()?, $r.le()?];
        $m.hit_count = $r.le()?;
    };
    (@each write $m:expr, $out:expr; $($f:ident),+) => { $($m.$f.write_le($out);)+ };
    (@each read $m:expr, $r:expr; $($f:ident),+) => { $($m.$f = $r.le()?;)+ };
}

fn write_len_le<T: LeCodec + Copy>(out: &mut Vec<u8>, s: &[T], cap: usize) {
    let s = &s[..s.len().min(cap)];
    (s.len() as u32).write_le(out);
    for &v in s {
        v.write_le(out);
    }
}

struct SliceReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> SliceReader<'a> {
    const fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }
    fn le<T: LeCodec>(&mut self) -> Result<T, KvError> {
        T::read_le(self)
    }

    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8], KvError> {
        let end = self
            .pos
            .checked_add(n)
            .filter(|&e| e <= self.data.len())
            .ok_or(KvError::NvmeCorruptIndex("unexpected EOF"))?;
        let slice = &self.data[self.pos..end];
        self.pos = end;
        Ok(slice)
    }

    fn read_array<const N: usize>(&mut self) -> Result<[u8; N], KvError> {
        let mut arr = [0u8; N];
        arr.copy_from_slice(self.read_bytes(N)?);
        Ok(arr)
    }

    fn read_utf8(&mut self, max_len: usize) -> Result<String, KvError> {
        let len = self.le::<u32>()? as usize;
        check_err!(
            len <= max_len,
            KvError::NvmeCorruptIndex("string exceeds max_len")
        );
        String::from_utf8(self.read_bytes(len)?.to_vec())
            .map_err(|_| KvError::NvmeCorruptIndex("invalid UTF-8 string"))
    }

    fn read_vec<T>(
        &mut self,
        count: Option<usize>,
        max: usize,
        elem: usize,
        err: &'static str,
        mut parse: impl FnMut(&mut Self) -> Result<T, KvError>,
    ) -> Result<Vec<T>, KvError> {
        let n = match count {
            Some(n) => n,
            None => self.le::<u32>()? as usize,
        };
        let ok = n <= max && n.saturating_mul(elem) <= self.data.len() - self.pos;
        check_err!(ok, KvError::NvmeCorruptIndex(err));
        (0..n).map(|_| parse(self)).collect()
    }
}

/// Serializes index entries into the `index.bin` v7 binary format (including `block_hashes`,
/// `multimodal_spans`, and generation-isolated `.box` / cold `.blk` extent refs).
pub fn encode_index<'a>(entries: impl ExactSizeIterator<Item = &'a DiskCheckpointMeta>) -> Vec<u8> {
    let count = entries.len();
    let mut out = vec![0u8; INDEX_HEADER_BYTES];
    out.reserve(count * 352);

    for m in entries {
        let hex = m
            .hash
            .unwrap_or_else(|| {
                PrefixHash::compute_with_multimodal(
                    &m.model_fingerprint,
                    &m.tokens,
                    &m.multimodal_spans,
                )
            })
            .to_hex_bytes();
        write_len_le(&mut out, &hex, 64);
        write_len_le(&mut out, m.model_fingerprint.as_bytes(), usize::MAX);
        (m.tokens.len() as u32).write_le(&mut out);
        meta_scalars!(write m, &mut out);
        for &t in &m.tokens {
            t.write_le(&mut out);
        }
        write_len_le(&mut out, &m.hot_expert_sketch, MAX_SKETCH_ELEMS);
        let blocks = &m.block_hashes[..m.block_hashes.len().min(MAX_BLOCK_COUNT)];
        (blocks.len() as u32).write_le(&mut out);
        for bh in blocks {
            out.extend_from_slice(&bh.as_bytes());
        }
        let spans = &m.multimodal_spans[..m.multimodal_spans.len().min(MAX_MULTIMODAL_SPANS)];
        (spans.len() as u32).write_le(&mut out);
        for s in spans {
            (s.token_offset as u64).write_le(&mut out);
            (s.num_tokens as u64).write_le(&mut out);
            for g in s.grid_thw {
                g.write_le(&mut out);
            }
            out.extend_from_slice(&s.content_hash);
        }
        m.checkpoint_gen.write_le(&mut out);
        m.box_bytes.write_le(&mut out);
        let boxes = &m.box_block_hashes[..m.box_block_hashes.len().min(MAX_BLOCK_COUNT)];
        (boxes.len() as u32).write_le(&mut out);
        for bh in boxes {
            out.extend_from_slice(&bh.as_bytes());
        }
        m.cold_kv_page_bytes.write_le(&mut out);
        m.cold_kv_page_count.write_le(&mut out);
        let cold = &m.cold_kv_block_hashes[..m.cold_kv_block_hashes.len().min(MAX_BLOCK_COUNT)];
        (cold.len() as u32).write_le(&mut out);
        for bh in cold {
            out.extend_from_slice(&bh.as_bytes());
        }
    }

    let csum = fnv1a_64(&out[INDEX_HEADER_BYTES..]);
    out[0..8].copy_from_slice(&INDEX_MAGIC);
    out[8..12].copy_from_slice(&INDEX_VERSION_V7.to_le_bytes());
    out[12..16].copy_from_slice(&(count as u32).to_le_bytes());
    out[16..24].copy_from_slice(&csum.to_le_bytes());
    out
}

/// Decodes `index.bin` (v5, v6, or v7) with checksum verification and allocation bounds checks.
pub fn decode_index(raw: &[u8]) -> Result<Vec<DiskCheckpointMeta>, KvError> {
    let idx = KvError::NvmeCorruptIndex;
    check_err!(
        raw.len() >= INDEX_HEADER_BYTES,
        idx("index shorter than 24-byte header")
    );
    let mut r = SliceReader::new(raw);
    check_err!(r.read_bytes(8)? == INDEX_MAGIC, idx("invalid index magic"));
    let version = r.le::<u32>()?;
    check_err!(
        matches!(
            version,
            INDEX_VERSION_V5 | INDEX_VERSION_V6 | INDEX_VERSION_V7
        ),
        idx("unsupported index version")
    );
    let count = r.le::<u32>()? as usize;
    check_err!(count <= MAX_ENTRY_COUNT, idx("entry count exceeds cap"));
    let csum_ok = fnv1a_64(&raw[INDEX_HEADER_BYTES..]) == r.le::<u64>()?;
    check_err!(csum_ok, idx("index checksum mismatch"));

    let mut out = Vec::with_capacity(count.min((raw.len() - INDEX_HEADER_BYTES) / 64));
    for _ in 0..count {
        let mut m = DiskCheckpointMeta {
            hash: PrefixHash::from_hex(&r.read_utf8(64)?).ok(),
            model_fingerprint: r.read_utf8(4096)?,
            token_count: r.le()?,
            ..DiskCheckpointMeta::default()
        };
        meta_scalars!(read m, r);
        let tn = Some(m.token_count as usize);
        let tok_err = "token_count exceeds bounds or remaining bytes";
        let sk_err = "sketch_count exceeds bounds or remaining bytes";
        let blk_err = "block_count exceeds bounds or remaining bytes";
        m.tokens = r.read_vec(tn, MAX_TOKEN_COUNT, 4, tok_err, SliceReader::le)?;
        m.hot_expert_sketch = r.read_vec(None, MAX_SKETCH_ELEMS, 2, sk_err, SliceReader::le)?;
        m.block_hashes = r.read_vec(None, MAX_BLOCK_COUNT, 16, blk_err, |r| {
            Ok(PrefixHash::from_bytes(r.read_array::<16>()?))
        })?;
        if version >= INDEX_VERSION_V6 {
            let mm_err = "multimodal_span_count exceeds bounds or remaining bytes";
            m.multimodal_spans = r.read_vec(None, MAX_MULTIMODAL_SPANS, 44, mm_err, |r| {
                let token_offset = usize::try_from(r.le::<u64>()?)
                    .map_err(|_| idx("multimodal token_offset overflows usize"))?;
                let num_tokens = usize::try_from(r.le::<u64>()?)
                    .map_err(|_| idx("multimodal num_tokens overflows usize"))?;
                let grid_thw = [r.le()?, r.le()?, r.le()?];
                let content_hash = r.read_array::<16>()?;
                Ok(MultimodalSpanKey {
                    token_offset,
                    num_tokens,
                    grid_thw,
                    content_hash,
                })
            })?;
        }
        if version >= INDEX_VERSION_V7 {
            let box_err = "box_block_count exceeds bounds or remaining bytes";
            let cold_err = "cold_kv_block_count exceeds bounds or remaining bytes";
            m.checkpoint_gen = r.le()?;
            m.box_bytes = r.le()?;
            m.box_block_hashes = r.read_vec(None, MAX_BLOCK_COUNT, 16, box_err, |r| {
                Ok(PrefixHash::from_bytes(r.read_array::<16>()?))
            })?;
            m.cold_kv_page_bytes = r.le()?;
            m.cold_kv_page_count = r.le()?;
            m.cold_kv_block_hashes = r.read_vec(None, MAX_BLOCK_COUNT, 16, cold_err, |r| {
                Ok(PrefixHash::from_bytes(r.read_array::<16>()?))
            })?;
        }
        out.push(m);
    }
    Ok(out)
}
