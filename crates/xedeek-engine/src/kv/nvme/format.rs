//! Binary types, content-addressed hashes, and 4 KiB-aligned `.blk` header definitions
//! for the L3 NVMe KV block pool.

use crate::kv::error::KvError;
use sha2::{Digest, Sha256};
use std::fmt;
use std::path::PathBuf;
use std::sync::Arc;

pub use crate::kv::nvme::codec::{decode_index, encode_index};

/// Alignment granularity (4 KiB) for `O_DIRECT` block files and headers.
pub const DIRECT_IO_ALIGN: usize = 4096;
/// Maximum logical payload bytes stored in one content-addressed KV pool block (`1 MiB`).
pub const KV_BLOCK_DATA_BYTES: usize = 1024 * 1024;
/// Default bounded in-memory prefetch cache budget for multi-session L3 warm-up (`64 MiB`).
pub const DEFAULT_PREFETCH_CACHE_BYTES: usize = 64 * 1024 * 1024;

/// Magic header for `index.bin`.
pub const INDEX_MAGIC: [u8; 8] = *b"XDKIDX01";
/// Current v5 index format version (content-addressed block pool manifest).
pub const INDEX_VERSION_V5: u32 = 5;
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

/// Content-addressed 128-bit prefix of SHA-256, guaranteed to format as 32 lowercase hex chars.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct PrefixHash([u8; 16]);

impl PrefixHash {
    /// Computes the deterministic 128-bit checkpoint hash from `model_fingerprint` and `tokens`.
    #[must_use]
    pub fn compute(model_fingerprint: &str, tokens: &[i32]) -> Self {
        let mut hasher = Sha256::new();
        hasher.update((model_fingerprint.len() as u64).to_le_bytes());
        hasher.update(model_fingerprint.as_bytes());
        hasher.update((tokens.len() as u64).to_le_bytes());
        for &tok in tokens {
            hasher.update(tok.to_le_bytes());
        }
        let digest = hasher.finalize();
        let mut prefix = [0u8; 16];
        prefix.copy_from_slice(&digest[..16]);
        Self(prefix)
    }

    /// Computes the deterministic content-addressed 128-bit block hash from `model_fingerprint`
    /// and raw block `payload` bytes so shared prefix blocks deduplicate across sessions.
    #[must_use]
    pub fn compute_block(model_fingerprint: &str, payload: &[u8]) -> Self {
        let mut hasher = Sha256::new();
        hasher.update(BLOCK_MAGIC);
        hasher.update((model_fingerprint.len() as u64).to_le_bytes());
        hasher.update(model_fingerprint.as_bytes());
        hasher.update((payload.len() as u64).to_le_bytes());
        hasher.update(payload);
        let digest = hasher.finalize();
        let mut prefix = [0u8; 16];
        prefix.copy_from_slice(&digest[..16]);
        Self(prefix)
    }

    /// Parses a 32-character lowercase hexadecimal string into a [`PrefixHash`].
    pub fn from_hex(s: &str) -> Result<Self, KvError> {
        if s.len() != 32 || !s.bytes().all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')) {
            return Err(KvError::NvmeInvalidHash(s.to_owned()));
        }
        let mut out = [0u8; 16];
        hex::decode_to_slice(s, &mut out).map_err(|_| KvError::NvmeInvalidHash(s.to_owned()))?;
        Ok(Self(out))
    }

    /// Encodes the hash as a 32-byte lowercase ASCII hex array.
    #[must_use]
    pub fn to_hex_bytes(self) -> [u8; 32] {
        let mut out = [0u8; 32];
        let _ = hex::encode_to_slice(self.0, &mut out);
        out
    }

    /// Formats the hash as a 32-character lowercase hex `String`.
    #[must_use]
    pub fn to_hex(self) -> String {
        hex::encode(self.0)
    }

    /// Two-character hex shard directory prefix (e.g. `"ab"`).
    #[must_use]
    pub fn shard_prefix(self) -> String {
        hex::encode(&self.0[..1])
    }

    /// Returns the raw 16-byte content hash.
    #[must_use]
    pub const fn as_bytes(self) -> [u8; 16] {
        self.0
    }

    /// Wraps a raw 16-byte hash digest.
    #[must_use]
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

/// Metadata record persisted in `index.bin` (v5) for a cached prefix checkpoint backed by
/// content-addressed 4 KiB-aligned blocks (`block_hashes`).
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DiskCheckpointMeta {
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
    /// Sum of 4 KiB-aligned on-disk sizes of all referenced `.blk` files (for H-GDSF cost scoring).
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
    pub real_ple_hist_bytes: u64,
    /// Recent two-token history.
    pub tok_hist: [i32; 2],
    /// Exact token prefix sequence.
    pub tokens: Vec<i32>,
    /// Optional hot expert sketch (`[num_layers * top_k]`).
    pub hot_expert_sketch: Vec<u16>,
    /// Ordered content-addressed `.blk` block hashes reconstructing `state_slab` + `aux_hidden`.
    pub block_hashes: Vec<PrefixHash>,
}

impl DiskCheckpointMeta {
    /// Creates metadata for `model_fingerprint`, `tokens`, and `state_bytes` with defaults.
    #[must_use]
    pub fn new(model_fingerprint: impl Into<String>, tokens: Vec<i32>, state_bytes: u64) -> Self {
        let token_count = u32::try_from(tokens.len()).unwrap_or(u32::MAX);
        Self {
            hash: None,
            model_fingerprint: model_fingerprint.into(),
            token_count,
            created_epoch_s: 0,
            last_access_epoch_s: 0,
            hit_count: 1,
            payload_bytes: 0,
            state_bytes,
            has_next_token: false,
            next_token: 0,
            has_aux: false,
            aux_start_pos: 0,
            aux_rows: 0,
            num_aux_layers: 0,
            aux_elems: 0,
            gdn_conv_bytes: 0,
            gdn_rec_bytes: 0,
            qsa_num_pages: 0,
            qsa_k_bytes_per_layer: 0,
            qsa_s_bytes_per_layer: 0,
            qsa_idx_bytes_per_layer: 0,
            real_ple_hist_bytes: 0,
            tok_hist: [0, 0],
            tokens,
            hot_expert_sketch: Vec::new(),
            block_hashes: Vec::new(),
        }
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
    /// Encodes this header into a zero-padded 4 KiB header page.
    #[must_use]
    pub fn encode(&self) -> [u8; BLOCK_HEADER_BYTES] {
        let mut block = [0u8; BLOCK_HEADER_BYTES];
        block[0..8].copy_from_slice(&BLOCK_MAGIC);
        block[8..12].copy_from_slice(&BLOCK_VERSION.to_le_bytes());
        block[12..16].copy_from_slice(&(BLOCK_HEADER_BYTES as u32).to_le_bytes());
        block[16..20].copy_from_slice(&self.payload_bytes.to_le_bytes());
        block[20..24].copy_from_slice(&self.total_file_bytes.to_le_bytes());
        block[24..32].copy_from_slice(&self.payload_checksum.to_le_bytes());
        block[32..BLOCK_PACKED_HEADER_BYTES].copy_from_slice(&self.hash_bytes);
        block
    }

    /// Decodes and validates a 4 KiB `.blk` header block.
    pub fn decode(block: &[u8]) -> Result<Self, KvError> {
        if block.len() < BLOCK_PACKED_HEADER_BYTES {
            return Err(KvError::NvmeCorruptBlob(
                "block header shorter than 64 bytes",
            ));
        }
        if block[0..8] != BLOCK_MAGIC {
            return Err(KvError::NvmeCorruptBlob("invalid block magic"));
        }
        let version = u32::from_le_bytes([block[8], block[9], block[10], block[11]]);
        let header_bytes = u32::from_le_bytes([block[12], block[13], block[14], block[15]]);
        if version != BLOCK_VERSION || header_bytes as usize != BLOCK_HEADER_BYTES {
            return Err(KvError::NvmeCorruptBlob(
                "unsupported block version or header size",
            ));
        }
        let payload_bytes = u32::from_le_bytes([block[16], block[17], block[18], block[19]]);
        let total_file_bytes = u32::from_le_bytes([block[20], block[21], block[22], block[23]]);
        let payload_checksum = u64::from_le_bytes([
            block[24], block[25], block[26], block[27], block[28], block[29], block[30], block[31],
        ]);
        let expected_total = checked_align_up_4k(BLOCK_HEADER_BYTES + payload_bytes as usize)
            .ok_or(KvError::NvmeCorruptBlob("block size overflow"))?;
        if payload_bytes as usize > KV_BLOCK_DATA_BYTES
            || total_file_bytes as usize != expected_total
        {
            return Err(KvError::NvmeCorruptBlob(
                "invalid block payload or file size",
            ));
        }
        let mut hash_bytes = [0u8; 32];
        hash_bytes.copy_from_slice(&block[32..BLOCK_PACKED_HEADER_BYTES]);
        Ok(Self {
            payload_bytes,
            total_file_bytes,
            payload_checksum,
            hash_bytes,
        })
    }
}

/// Computes the deterministic per-block logical payload lengths for a checkpoint with
/// `(state_bytes, aux_bytes)`, keeping state blocks independent from sliding `aux_hidden` tails.
pub(crate) fn expected_block_payload_lens(
    state_bytes: usize,
    aux_bytes: usize,
) -> Result<Vec<usize>, KvError> {
    let state_blocks = state_bytes.div_ceil(KV_BLOCK_DATA_BYTES);
    let aux_blocks = aux_bytes.div_ceil(KV_BLOCK_DATA_BYTES);
    let total_blocks = state_blocks
        .checked_add(aux_blocks)
        .filter(|&n| n <= MAX_BLOCK_COUNT)
        .ok_or(KvError::NvmeSizeMismatch(
            "checkpoint block count exceeds cap",
        ))?;
    let mut lens = Vec::with_capacity(total_blocks);
    let mut rem = state_bytes;
    while rem > 0 {
        let take = rem.min(KV_BLOCK_DATA_BYTES);
        lens.push(take);
        rem -= take;
    }
    let mut rem_aux = aux_bytes;
    while rem_aux > 0 {
        let take = rem_aux.min(KV_BLOCK_DATA_BYTES);
        lens.push(take);
        rem_aux -= take;
    }
    Ok(lens)
}

/// Computes the exact 4 KiB-aligned on-disk file byte length for a `.blk` payload of `payload_len`.
#[inline]
#[must_use]
pub const fn block_disk_bytes(payload_len: usize) -> usize {
    align_up_4k(BLOCK_HEADER_BYTES + payload_len)
}

/// Rounds `n` up to the next multiple of [`DIRECT_IO_ALIGN`] (4 KiB), saturating on overflow.
#[must_use]
pub const fn align_up_4k(n: usize) -> usize {
    n.div_ceil(DIRECT_IO_ALIGN).saturating_mul(DIRECT_IO_ALIGN)
}

/// Checked variant of [`align_up_4k`], returning `None` on overflow.
#[must_use]
pub const fn checked_align_up_4k(n: usize) -> Option<usize> {
    n.div_ceil(DIRECT_IO_ALIGN).checked_mul(DIRECT_IO_ALIGN)
}

/// Rounds `u64` `n` up to the next multiple of [`DIRECT_IO_ALIGN`] (4 KiB), saturating on overflow.
#[must_use]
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

pub use xedeek_core::fnv1a_64;
