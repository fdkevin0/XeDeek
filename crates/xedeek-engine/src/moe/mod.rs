//! Unified MoE execution foundation: POD packs, grouped metadata builders, GPU kernel dispatch
//! across all 5 [`crate::causal_target::ExpertQuant`] formats, and cold CPU/NVFP4/MXFP4 helpers.
//!
//! Strictly one-way DAG: never imports from `crate::flash_next` or `crate::models`.

mod cold;
mod kernels;
mod meta;
mod packs;

pub(crate) use cold::{
    eval_cold_experts_batch, eval_cold_experts_m1, partition_m1_routes, populate_slot_table,
    stage_and_copy_expert_swap, ColdBatchRoutes, ColdExpertSource, ColdMoeSpec, ExpertSwapBuffers,
    ExpertSwapPayload, GroupedHotCsr, GroupedMoeRoutes, HotExpertSlices, M1RouteSplit,
    PreparedColdPrefill, INDIRECT_SLOT,
};
pub(crate) use kernels::{
    dispatch_grouped_moe_pair, dispatch_m1_moe_pair, dispatch_moe_dn_grouped, dispatch_moe_dn_m1,
    dispatch_moe_gu_grouped, dispatch_moe_gu_m1, GroupedMoeDispatch, GroupedMoeIo, HotExpertAddrs,
    HotExpertBiases, M1MoeDispatch, MoeActivation,
};
pub(crate) use meta::{
    build_batch_hot_meta_dev, build_prefill_hot_meta_dev, pack_prefill_hot_and_cold_groups,
    resident_prefill_max_groups, GroupedHotMeta, MoeMetaTarget,
};
pub(crate) use packs::{
    ChunkHotHit, DispatchPack, GpuColdEntry, MoeMetaAddrs, MoeMetaMut, PrefillMoeScratch,
    RoutedPack, VerifyRouteEntry, BATCH_ROUTED_KEFF_OFF, BATCH_ROUTED_WTS_OFF,
    DEV_HOT_META_SIZE_BYTES, LBL_META_MAX_GROUPS, LBL_WINDOW_TOKENS, MAX_ROUTED_EXPERTS_CAP,
    PREFILL_META_GROUP_STRIDE, PREFILL_META_MAX_GROUPS, SIZEOF_BATCH_ROUTED_PACK,
    SIZEOF_DISPATCH_PACK, SIZEOF_LBL_MOE_WAVE_META, SIZEOF_MOE_BATCH_META, SIZEOF_PREFILL_MOE_META,
    SIZEOF_PREFILL_ROUTED_PACK, SIZEOF_ROUTED_PACK,
};
pub use packs::{GPU_VERIFY_TOPK, PREFILL_CHUNK_M};
