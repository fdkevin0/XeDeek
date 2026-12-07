//! L3 NVMe SSD persistent content-addressed 4 KiB-aligned KV block pool.
//!
//! Splits on-disk binary codecs ([`mod@format`]), value-weighted eviction policy
//! ([`hgdsf`]), refcounted in-memory block index ([`index`]), and batched `O_DIRECT` + `io_uring`
//! async persistence ([`store`]) into clean modules so `index_mutex` is never held across disk
//! `fsync` or unlink syscalls.

mod codec;
pub mod format;
pub mod hgdsf;
pub mod index;
mod io;
pub mod store;

pub use format::{
    align_up_4k, align_up_4k_u64, block_disk_bytes, decode_index, encode_index, fnv1a_64,
    BlockHeader, DiskCheckpointMeta, PrefixHash, BLOCK_HEADER_BYTES, BLOCK_MAGIC, BLOCK_VERSION,
    DEFAULT_PREFETCH_CACHE_BYTES, DIRECT_IO_ALIGN, INDEX_MAGIC, INDEX_VERSION_V5,
    KV_BLOCK_DATA_BYTES, MAX_SKETCH_ELEMS, MAX_TOKEN_COUNT,
};
pub use hgdsf::{hgdsf_utility, is_expired};
pub use store::{NvmePrefixStore, NvmePrefixStoreConfig};
