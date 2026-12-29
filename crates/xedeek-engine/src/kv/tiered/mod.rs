//! Tiered VRAM + pinned Host-USM + NVMe sparse KV cache subsystem for long-context QSA layers,
//! layered on [`crate::kv::cold_store::ColdBlockPool`] and [`crate::kv::working_set`].

pub(crate) mod host_sparse;
pub(crate) mod lookahead;
pub(crate) mod sparse_qsa;
pub(crate) mod sparse_qsa_nvme;

pub use crate::kv::working_set::{
    gather_host_kv_tokens, HostSparseKvSlotCache, SparseSlotCacheStats,
};
pub use host_sparse::{
    host_sparse_kv_vram_cap_for_layers, HostSparseKvPlan, HOST_SPARSE_KV_VRAM_CAP_TOKENS,
};
pub use lookahead::{
    LookaheadReapOutcome, LookaheadTriggerOutcome, QsaLookaheadScheduler, QsaLookaheadStats,
};
