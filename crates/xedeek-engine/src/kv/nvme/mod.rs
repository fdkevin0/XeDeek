//! L3 NVMe SSD persistent prefix cache store.
//!
//! Splits on-disk binary codecs ([`mod@format`]), value-weighted eviction policy
//! ([`hgdsf`]), in-memory index state ([`index`]), and async file persistence
//! ([`store`]) into clean modules so `index_mutex` is never held across disk
//! `fsync` or unlink syscalls.

mod codec;
pub mod format;
pub mod hgdsf;
pub mod index;
mod io;
pub mod store;

pub use format::{
    align_up_4k, align_up_4k_u64, decode_index, encode_index, fnv1a_64, BlobHeader,
    DiskCheckpointMeta, PrefixHash, BLOB_HEADER_BYTES, BLOB_MAGIC, BLOB_VERSION,
    BOUNCE_CHUNK_BYTES, DIRECT_IO_ALIGN, INDEX_MAGIC, INDEX_VERSION_V4, MAX_SKETCH_ELEMS,
    MAX_TOKEN_COUNT,
};
pub use hgdsf::{hgdsf_utility, is_expired};
pub use store::{NvmePrefixStore, NvmePrefixStoreConfig};
