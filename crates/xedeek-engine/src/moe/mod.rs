//! Unified MoE execution foundation: POD packs, grouped metadata builders, GPU kernel dispatch
//! across all 5 [`crate::causal_target::ExpertQuant`] formats, cold CPU/NVFP4/MXFP4 helpers,
//! 2-bank PCIe wave streaming, and the unified [`MoeExecutor`] residency/execution engine.
//!
//! Strictly one-way DAG: never imports from `crate::flash_next`, `crate::model_loader`, or `crate::models`.

mod cold;
mod executor;
mod kernels;
mod loader;
mod meta;
mod packs;
mod waves;

pub(crate) use cold::{populate_slot_table, HotExpertSlices};
#[cfg(test)]
pub(crate) use executor::SwapExecMode;
pub(crate) use executor::{MoeExecutor, RouteProbe};
pub(crate) use kernels::{
    dispatch_grouped_moe_pair, dispatch_resident_packed_moe, GroupedMoeDispatch, GroupedMoeIo,
    HcDownInjectPlan, HotExpertBiases, MoeActivation, PackedLayerStep, PackedMoeIo,
    Router512Dispatch, SharedExpertWeights,
};
#[cfg(test)]
pub(crate) use kernels::{dispatch_moe_dn_m1, dispatch_moe_gu_m1, M1MoeDispatch};
pub(crate) use loader::{
    alloc_hot_experts, dispatch_resident_moe_step, init_default_residency,
    load_routed_experts_pass, upload_expert_planes, ExpertSeedPolicy, LayerColdBank,
    MoeDeviceScratch, MoeExecConfig, MoeExecMode, MoeGpuCtx, OwnedLayerExperts, ResidentMoeBufs,
    RoutedExpertPassSpec, RoutedStep, SplitMoeScratch, SplitRoutedStep,
};
#[cfg(test)]
pub(crate) use meta::GroupedHotMeta;
pub(crate) use meta::{
    build_batch_hot_meta_dev, build_prefill_hot_meta_dev, resident_prefill_max_groups,
    MoeMetaTarget, MoePass,
};
#[cfg(test)]
pub(crate) use packs::SIZEOF_ROUTED_PACK;
pub(crate) use packs::{
    moe_meta_bytes, DispatchPack, RoutedPack, DEV_HOT_META_SIZE_BYTES, LBL_WINDOW_TOKENS,
    SIZEOF_BATCH_ROUTED_PACK, SIZEOF_MOE_BATCH_META, SIZEOF_PREFILL_MOE_META,
    SIZEOF_PREFILL_ROUTED_PACK,
};
pub use packs::{GPU_VERIFY_TOPK, MAX_PCIE_MISSES, PREFILL_CHUNK_M};
pub(crate) use waves::{max_lbl_window_tokens, LblHostWorkspace};
