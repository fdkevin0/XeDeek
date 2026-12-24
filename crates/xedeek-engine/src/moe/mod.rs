//! Unified MoE execution foundation: POD packs, grouped metadata builders, GPU kernel dispatch
//! across all 5 [`crate::causal_target::ExpertQuant`] formats, cold CPU/NVFP4/MXFP4 helpers,
//! and the unified [`MoeExecutor`] residency/execution engine.
//!
//! Strictly one-way DAG: never imports from `crate::flash_next` or `crate::models`.

mod cold;
mod executor;
mod kernels;
mod meta;
mod packs;

pub use cold::HostLayerColdExperts;
pub(crate) use cold::{
    partition_m1_routes, populate_slot_table, ColdBatchRoutes, ColdExpertSource, ColdMoeSpec,
    ExpertSwapBuffers, ExpertSwapPayload, HostColdLayerSource, HotExpertSlices,
    PreparedColdPrefill, INDIRECT_SLOT,
};
pub(crate) use executor::{
    alloc_hot_experts, collect_batch_routed_pack, eval_and_upload_cold_dev, record_decode_rows,
    submit_expert_swap, upload_initial_hot_experts, ColdEvalWork, ColdUploadBufs, ExpertSwapCommit,
    MoeDeviceScratch, MoeExecConfig, MoeExecMode, MoeExecutor, MoeGpuCtx, MoePass,
    OwnedLayerExperts, RouteProbe, RoutedStep, SplitMoeScratch, SplitRoutedStep, VerifyRouteBuffer,
};
#[cfg(test)]
pub(crate) use executor::{dispatch_resident_moe_step, ResidentMoeBufs};
pub(crate) use kernels::{
    dispatch_grouped_moe_pair, dispatch_m1_moe_pair, dispatch_moe_dn_grouped, dispatch_moe_dn_m1,
    dispatch_moe_gu_grouped, dispatch_moe_gu_m1, dispatch_router_512_topk, GroupedMoeDispatch,
    GroupedMoeIo, HotExpertAddrs, HotExpertBiases, M1MoeDispatch, MoeActivation, Router512Dispatch,
    Router512Mode,
};
pub(crate) use meta::{
    build_batch_hot_meta_dev, build_prefill_hot_meta_dev, pack_prefill_hot_and_cold_groups,
    resident_prefill_max_groups, route_prefill_tokens, try_build_resident_prefill_meta_dev,
    GroupedHotMeta, MoeMetaTarget,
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
