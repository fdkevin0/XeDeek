//! POD MoE routing/dispatch packs and host-device layout encoders matching C++ kernels.

use crate::policy::{ExpertWork, Placement};
use bytemuck::{Pod, Zeroable};
use xedeek_l0::{Event, L0Runtime, PinnedHostBuffer};

use crate::causal_target::MAX_VERIFY_M;
use crate::flash_next::prep::budget::PREFILL_CHUNK_M;
use crate::EngineError;

/// Maximum experts routed per token across C++ kernel ABI structs.
pub const MAX_ROUTED_EXPERTS_CAP: usize = 16;
/// GPU Top-K candidates extracted per verified token (`<= 4 KB` D2H).
pub const GPU_VERIFY_TOPK: usize = 64;
/// Byte size of C++ `BatchRoutedPack`: `ids[8*16] + wts[8*16] + k_eff[8]`.
pub(crate) const SIZEOF_BATCH_ROUTED_PACK: usize = MAX_VERIFY_M * (MAX_ROUTED_EXPERTS_CAP * 8 + 4);
/// Byte offset of `wts` inside C++ `BatchRoutedPack`.
pub(crate) const BATCH_ROUTED_WTS_OFF: usize = MAX_VERIFY_M * MAX_ROUTED_EXPERTS_CAP * 4;
/// Byte offset of `k_eff` inside C++ `BatchRoutedPack`.
pub(crate) const BATCH_ROUTED_KEFF_OFF: usize =
    BATCH_ROUTED_WTS_OFF + MAX_VERIFY_M * MAX_ROUTED_EXPERTS_CAP * 4;

/// Device-constructed batched hot-expert dispatch metadata matching C++
/// `xedeek::kernels::DeviceHotBatchMeta` (`src/kernels/esimd_abi_types.hpp`, `13,860 B`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct DeviceHotBatchMeta {
    /// Active VRAM hot slot index per expert group (`[128]`).
    pub group_slots: [i32; 128],
    /// Token count per active expert group (`[128]`).
    pub group_tok_cnt: [i32; 128],
    /// Token indices per `(group, slot)` (`[128 * 8]`).
    pub group_tok_ids: [i32; 1024],
    /// Pair indices per `(group, slot)` (`[128 * 8]`).
    pub group_pair_ids: [i32; 1024],
    /// Routing weights per `(group, slot)` (`[128 * 8]`).
    pub group_tok_wts: [f32; 1024],
    /// Active hot expert count per token (`[8]`).
    pub tok_hot_cnt: [i32; 8],
    /// Pair indices per `(token, k)` (`[8 * 16]`).
    pub tok_hot_pair_ids: [i32; 128],
    /// Total active expert groups written by the router/meta builder.
    pub num_groups: i32,
}

/// Per-GDN-layer device weight pointer triple matching C++ `GdnReplayLayerPtrs` (`24 B`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct GdnReplayLayerPtrs {
    /// Depthwise conv1d weight device address.
    pub conv_w: u64,
    /// `A_log` device address.
    pub a_log: u64,
    /// `dt_bias` device address.
    pub dt_bias: u64,
}

/// Device-side QSA step descriptor matching C++ `QsaStepBuffer` (`16 B`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct QsaStepBuffer {
    /// Current token position.
    pub pos: i32,
    /// Active KV sequence length.
    pub n_kv: i32,
    /// Active block ID / indexer count.
    pub n_bid: i32,
    /// Active sparse attention width.
    pub width: i32,
}

// Compile-time ABI layout assertions matching `src/kernels/esimd_abi_types.hpp`.
const _: () = {
    assert!(core::mem::size_of::<DeviceHotBatchMeta>() == 13_860);
    assert!(core::mem::align_of::<DeviceHotBatchMeta>() == 4);
    assert!(core::mem::offset_of!(DeviceHotBatchMeta, group_slots) == 0);
    assert!(core::mem::offset_of!(DeviceHotBatchMeta, group_tok_cnt) == 512);
    assert!(core::mem::offset_of!(DeviceHotBatchMeta, group_tok_ids) == 1_024);
    assert!(core::mem::offset_of!(DeviceHotBatchMeta, group_pair_ids) == 5_120);
    assert!(core::mem::offset_of!(DeviceHotBatchMeta, group_tok_wts) == 9_216);
    assert!(core::mem::offset_of!(DeviceHotBatchMeta, tok_hot_cnt) == 13_312);
    assert!(core::mem::offset_of!(DeviceHotBatchMeta, tok_hot_pair_ids) == 13_344);
    assert!(core::mem::offset_of!(DeviceHotBatchMeta, num_groups) == 13_856);

    assert!(core::mem::size_of::<GdnReplayLayerPtrs>() == 24);
    assert!(core::mem::align_of::<GdnReplayLayerPtrs>() == 8);
    assert!(core::mem::offset_of!(GdnReplayLayerPtrs, conv_w) == 0);
    assert!(core::mem::offset_of!(GdnReplayLayerPtrs, a_log) == 8);
    assert!(core::mem::offset_of!(GdnReplayLayerPtrs, dt_bias) == 16);

    assert!(core::mem::size_of::<QsaStepBuffer>() == 16);
    assert!(core::mem::align_of::<QsaStepBuffer>() == 4);
    assert!(core::mem::offset_of!(QsaStepBuffer, pos) == 0);
    assert!(core::mem::offset_of!(QsaStepBuffer, n_kv) == 4);
    assert!(core::mem::offset_of!(QsaStepBuffer, n_bid) == 8);
    assert!(core::mem::offset_of!(QsaStepBuffer, width) == 12);
};

/// Byte offsets derived directly from [`DeviceHotBatchMeta`] (`esimd_abi_types.hpp`).
pub(crate) const DEV_HOT_META_GROUP_SLOTS_OFF: usize =
    core::mem::offset_of!(DeviceHotBatchMeta, group_slots);
pub(crate) const DEV_HOT_META_GROUP_CNT_OFF: usize =
    core::mem::offset_of!(DeviceHotBatchMeta, group_tok_cnt);
pub(crate) const DEV_HOT_META_GROUP_TOKS_OFF: usize =
    core::mem::offset_of!(DeviceHotBatchMeta, group_tok_ids);
pub(crate) const DEV_HOT_META_GROUP_PAIRS_OFF: usize =
    core::mem::offset_of!(DeviceHotBatchMeta, group_pair_ids);
pub(crate) const DEV_HOT_META_GROUP_WTS_OFF: usize =
    core::mem::offset_of!(DeviceHotBatchMeta, group_tok_wts);
pub(crate) const DEV_HOT_META_TOK_CNT_OFF: usize =
    core::mem::offset_of!(DeviceHotBatchMeta, tok_hot_cnt);
pub(crate) const DEV_HOT_META_TOK_PAIRS_OFF: usize =
    core::mem::offset_of!(DeviceHotBatchMeta, tok_hot_pair_ids);
pub(crate) const DEV_HOT_META_SIZE_BYTES: usize = core::mem::size_of::<DeviceHotBatchMeta>();
/// Byte size of the non-`num_groups` prefix of [`DeviceHotBatchMeta`] (`13,856 B`).
pub(crate) const SIZEOF_MOE_BATCH_META: usize =
    core::mem::offset_of!(DeviceHotBatchMeta, num_groups);
/// Byte size of [`QsaStepBuffer`] (`16 B`).
pub(crate) const SIZEOF_QSA_STEP_BUFFER: usize = core::mem::size_of::<QsaStepBuffer>();
/// Byte size of [`RoutedPack`] (`132 B`).
pub(crate) const SIZEOF_ROUTED_PACK: usize = core::mem::size_of::<RoutedPack>();
/// Byte size of [`DispatchPack`] (`128 B`).
pub(crate) const SIZEOF_DISPATCH_PACK: usize = core::mem::size_of::<DispatchPack>();

/// Per-token routed expert list captured during speculative verification.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct VerifyRouteEntry {
    pub(crate) k_eff: u8,
    pub(crate) ids: [i32; MAX_ROUTED_EXPERTS_CAP],
}
/// Maximum groups inside device `PrefillMoeMeta` (`PREFILL_CHUNK_M * 16`).
pub const PREFILL_META_MAX_GROUPS: usize = PREFILL_CHUNK_M * MAX_ROUTED_EXPERTS_CAP;
/// Group token capacity inside device `PrefillMoeMeta`.
pub const PREFILL_META_GROUP_STRIDE: usize = 8;
/// Maximum tokens per Layer-by-Layer (`LBL`) prefill window (`4096`).
pub const LBL_WINDOW_TOKENS: usize = 4096;
/// Maximum groups inside `LblMoeWaveMeta` (`4096`).
pub const LBL_META_MAX_GROUPS: usize = 4096;

/// Byte size of the flat device `PrefillRoutedPack` buffer.
pub const SIZEOF_PREFILL_ROUTED_PACK: usize = PREFILL_CHUNK_M * (MAX_ROUTED_EXPERTS_CAP * 8 + 4);
/// Byte size of the flat device `PrefillMoeMeta` buffer.
pub const SIZEOF_PREFILL_MOE_META: usize = PREFILL_META_MAX_GROUPS
    * (4 + 4 + PREFILL_META_GROUP_STRIDE * 12)
    + PREFILL_CHUNK_M * (4 + MAX_ROUTED_EXPERTS_CAP * 4);
/// Byte size of the flat device `LblMoeWaveMeta` buffer (`704,512 B`).
pub const SIZEOF_LBL_MOE_WAVE_META: usize = LBL_META_MAX_GROUPS
    * (4 + 4 + PREFILL_META_GROUP_STRIDE * 12)
    + LBL_WINDOW_TOKENS * (4 + MAX_ROUTED_EXPERTS_CAP * 4);

/// GPU-routed single-token Top-K experts matching C++ `RoutedPack` (`132 B`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct RoutedPack {
    /// Selected expert IDs (`[16]`).
    pub ids: [i32; MAX_ROUTED_EXPERTS_CAP],
    /// Selected routing weights (`[16]`).
    pub wts: [f32; MAX_ROUTED_EXPERTS_CAP],
    /// Effective active expert count (`<= top_k`).
    pub k_eff: i32,
}

/// Device-constructed hot expert dispatch slots/weights matching C++ `DispatchPack` (`128 B`).
#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub struct DispatchPack {
    /// Hot VRAM slot index (`-1` for cold CPU misses).
    pub slots: [i32; MAX_ROUTED_EXPERTS_CAP],
    /// Aligned routing weights.
    pub wts: [f32; MAX_ROUTED_EXPERTS_CAP],
}

/// Zero-copy slice views of `h_prefill_routed_pack` (`ids`, `wts`, `k_eff`).
pub(crate) fn routed_pack_slices(bytes: &[u8]) -> (&[i32], &[f32], &[i32]) {
    let ids_b = PREFILL_CHUNK_M * MAX_ROUTED_EXPERTS_CAP * 4;
    let wts_b = PREFILL_CHUNK_M * MAX_ROUTED_EXPERTS_CAP * 4;
    let keff_b = PREFILL_CHUNK_M * 4;
    (
        bytemuck::cast_slice(&bytes[..ids_b]),
        bytemuck::cast_slice(&bytes[ids_b..ids_b + wts_b]),
        bytemuck::cast_slice(&bytes[ids_b + wts_b..ids_b + wts_b + keff_b]),
    )
}

/// Device field virtual addresses for `PrefillMoeMeta` or `LblMoeWaveMeta`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct MoeMetaAddrs {
    pub(crate) slots: u64,
    pub(crate) cnt: u64,
    pub(crate) tids: u64,
    pub(crate) pids: u64,
    pub(crate) wts: u64,
    pub(crate) hcnt: u64,
    pub(crate) hpids: u64,
}

#[inline]
pub(crate) fn moe_meta_addrs(base: u64, max_groups: usize, max_m: usize) -> MoeMetaAddrs {
    let g4 = (max_groups * 4) as u64;
    let g8_4 = (max_groups * PREFILL_META_GROUP_STRIDE * 4) as u64;
    let m4 = (max_m * 4) as u64;
    let cnt = base + g4;
    let tids = cnt + g4;
    let pids = tids + g8_4;
    let wts = pids + g8_4;
    let hcnt = wts + g8_4;
    let hpids = hcnt + m4;
    MoeMetaAddrs {
        slots: base,
        cnt,
        tids,
        pids,
        wts,
        hcnt,
        hpids,
    }
}

/// In-place mutable formatter over a pinned `PrefillMoeMeta` or `LblMoeWaveMeta` buffer.
pub(crate) struct MoeMetaMut<'a> {
    pub(crate) group_slots: &'a mut [i32],
    pub(crate) group_tok_cnt: &'a mut [i32],
    pub(crate) group_tok_ids: &'a mut [i32],
    pub(crate) group_pair_ids: &'a mut [i32],
    pub(crate) group_tok_wts: &'a mut [f32],
    pub(crate) tok_hot_cnt: &'a mut [i32],
    pub(crate) tok_hot_pair_ids: &'a mut [i32],
}

impl<'a> MoeMetaMut<'a> {
    pub(crate) fn from_bytes_mut(
        bytes: &'a mut [u8],
        max_groups: usize,
        max_m: usize,
        active_m: usize,
    ) -> Self {
        let g4 = max_groups * 4;
        let g8_4 = max_groups * PREFILL_META_GROUP_STRIDE * 4;
        let m4 = max_m * 4;
        let hp4 = max_m * MAX_ROUTED_EXPERTS_CAP * 4;
        let (s_slots, rest) = bytes.split_at_mut(g4);
        let (s_cnt, rest) = rest.split_at_mut(g4);
        let (s_tids, rest) = rest.split_at_mut(g8_4);
        let (s_pids, rest) = rest.split_at_mut(g8_4);
        let (s_wts, rest) = rest.split_at_mut(g8_4);
        let (s_hcnt, rest) = rest.split_at_mut(m4);
        let (s_hpids, _) = rest.split_at_mut(hp4);
        let tok_hot_cnt: &mut [i32] = bytemuck::cast_slice_mut(s_hcnt);
        tok_hot_cnt[..active_m].fill(0);
        Self {
            group_slots: bytemuck::cast_slice_mut(s_slots),
            group_tok_cnt: bytemuck::cast_slice_mut(s_cnt),
            group_tok_ids: bytemuck::cast_slice_mut(s_tids),
            group_pair_ids: bytemuck::cast_slice_mut(s_pids),
            group_tok_wts: bytemuck::cast_slice_mut(s_wts),
            tok_hot_cnt,
            tok_hot_pair_ids: bytemuck::cast_slice_mut(s_hpids),
        }
    }
}

/// Cold expert CSR slice scheduled for PCIe streaming onto A770.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct GpuColdEntry {
    pub(crate) eid: usize,
    pub(crate) off: usize,
    pub(crate) cnt: usize,
}

/// Per-chunk hot expert routing hit used by LBL CSR grouping.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct ChunkHotHit {
    pub(crate) tok: u16,
    pub(crate) eid: u16,
    pub(crate) wt: f32,
}

/// Reusable zero-alloc flat CSR routing and makespan scratch buffers owned by [`crate::flash_next::model_types::LoadedModel`].
pub(crate) struct PrefillMoeScratch {
    pub(crate) hot_eid_to_grp: Vec<i16>,
    pub(crate) cold_cnt: Vec<i32>,
    pub(crate) cold_off: Vec<i32>,
    pub(crate) cold_pairs: Vec<(usize, i32, f32)>,
    pub(crate) cold_tok_ids: Vec<usize>,
    pub(crate) cold_wts: Vec<f32>,
    pub(crate) gpu_cold_mask: Vec<u8>,
    pub(crate) gpu_cold_list: Vec<GpuColdEntry>,
    pub(crate) works: Vec<ExpertWork>,
    pub(crate) placements: Vec<Placement>,
    pub(crate) chunk_hot_cnt: Vec<i32>,
    pub(crate) hot_grp_base: Vec<i32>,
    pub(crate) hot_pair_base: Vec<i32>,
    pub(crate) hot_cur: Vec<i32>,
    pub(crate) chunk_hot_hits: Vec<ChunkHotHit>,
}

impl PrefillMoeScratch {
    pub(crate) fn new(num_experts: usize) -> Self {
        let cap = PREFILL_CHUNK_M * MAX_ROUTED_EXPERTS_CAP;
        Self {
            hot_eid_to_grp: vec![-1; num_experts],
            cold_cnt: vec![0; num_experts],
            cold_off: vec![0; num_experts],
            cold_pairs: Vec::with_capacity(cap),
            cold_tok_ids: Vec::with_capacity(cap),
            cold_wts: Vec::with_capacity(cap),
            gpu_cold_mask: vec![0; num_experts],
            gpu_cold_list: Vec::with_capacity(num_experts),
            works: Vec::with_capacity(num_experts),
            placements: Vec::with_capacity(num_experts),
            chunk_hot_cnt: vec![0; num_experts],
            hot_grp_base: vec![0; num_experts],
            hot_pair_base: vec![0; num_experts],
            hot_cur: vec![0; num_experts],
            chunk_hot_hits: Vec::with_capacity(cap),
        }
    }

    /// Builds flat CSR cold-expert token/weight arrays from `cold_cnt` and `cold_pairs`.
    pub(crate) fn build_csr_cold(&mut self, num_e: usize) {
        let mut total_cold_pairs = 0i32;
        for e in 0..num_e {
            let c = self.cold_cnt[e];
            if c > 0 {
                self.cold_off[e] = total_cold_pairs;
                total_cold_pairs += c;
            }
        }
        let tot = total_cold_pairs as usize;
        self.cold_tok_ids.resize(tot, 0);
        self.cold_wts.resize(tot, 0.0);
        for &(tok, eid, wt) in &self.cold_pairs {
            let eu = eid as usize;
            let idx = self.cold_off[eu] as usize;
            self.cold_off[eu] += 1;
            self.cold_tok_ids[idx] = tok;
            self.cold_wts[idx] = wt;
        }
        for e in 0..num_e {
            let c = self.cold_cnt[e];
            if c > 0 {
                self.cold_off[e] -= c;
            }
        }
    }
}

/// Lazily allocated pinned host buffers for `win_m <= 4096` Layer-by-Layer prefill.
pub(crate) struct LblHostWorkspace {
    pub(crate) cap_w: usize,
    pub(crate) x_hc: PinnedHostBuffer,
    pub(crate) x_norm: PinnedHostBuffer,
    pub(crate) shared_out: PinnedHostBuffer,
    pub(crate) hot_out: PinnedHostBuffer,
    pub(crate) y_cpu: PinnedHostBuffer,
    pub(crate) mlp_post: PinnedHostBuffer,
    pub(crate) shared_hc_post: PinnedHostBuffer,
    pub(crate) routed_ids: PinnedHostBuffer,
    pub(crate) routed_wts: PinnedHostBuffer,
    pub(crate) routed_keff: PinnedHostBuffer,
    pub(crate) h_hot_meta: [PinnedHostBuffer; 2],
    pub(crate) h_wave_meta: [PinnedHostBuffer; 2],
    pub(crate) hot_meta_ev: [Event; 2],
    pub(crate) clamped_toks: Vec<i32>,
    pub(crate) chunk_has_hot: Vec<bool>,
}

impl LblHostWorkspace {
    pub(crate) fn alloc(
        rt: &L0Runtime,
        want_w: usize,
        chunk_cap: usize,
        hidden: usize,
        top_k: usize,
    ) -> Result<Self, EngineError> {
        let ev_pool = rt.create_event_pool(2)?;
        Ok(Self {
            cap_w: want_w,
            x_hc: rt.alloc_pinned_aligned(want_w * 4 * hidden * 2)?,
            x_norm: rt.alloc_pinned_aligned(want_w * hidden * 2)?,
            shared_out: rt.alloc_pinned_aligned(want_w * hidden * 2)?,
            hot_out: rt.alloc_pinned_aligned(want_w * hidden * 2)?,
            y_cpu: rt.alloc_pinned_aligned(want_w * hidden * 2)?,
            mlp_post: rt.alloc_pinned_aligned(want_w * 4 * 4)?,
            shared_hc_post: rt.alloc_pinned_aligned(want_w * 4 * 4)?,
            routed_ids: rt.alloc_pinned_aligned(want_w * top_k * 4)?,
            routed_wts: rt.alloc_pinned_aligned(want_w * top_k * 4)?,
            routed_keff: rt.alloc_pinned_aligned(want_w * 4)?,
            h_hot_meta: [
                rt.alloc_pinned_aligned(SIZEOF_PREFILL_MOE_META)?,
                rt.alloc_pinned_aligned(SIZEOF_PREFILL_MOE_META)?,
            ],
            h_wave_meta: [
                rt.alloc_pinned_aligned(SIZEOF_LBL_MOE_WAVE_META)?,
                rt.alloc_pinned_aligned(SIZEOF_LBL_MOE_WAVE_META)?,
            ],
            hot_meta_ev: [ev_pool.create_event()?, ev_pool.create_event()?],
            clamped_toks: vec![0; want_w],
            chunk_has_hot: vec![false; want_w.div_ceil(chunk_cap)],
        })
    }
}
