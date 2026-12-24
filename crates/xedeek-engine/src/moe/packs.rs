//! POD MoE routing/dispatch packs and host-device layout encoders matching C++ kernels.

use crate::causal_target::MAX_VERIFY_M;
use crate::policy::{ExpertWork, Placement};
use bytemuck::{Pod, Zeroable};
use core::mem::{align_of, offset_of, size_of};

/// Maximum prefill chunk token count (`512`).
pub const PREFILL_CHUNK_M: usize = 512;
/// Maximum experts routed per token across C++ kernel ABI structs.
pub const MAX_ROUTED_EXPERTS_CAP: usize = 16;
/// GPU Top-K candidates extracted per verified token (`<= 4 KB` D2H).
pub const GPU_VERIFY_TOPK: usize = 64;
/// Byte size of C++ `BatchRoutedPack`: `ids[8*16] + wts[8*16] + k_eff[8]`.
pub(crate) const SIZEOF_BATCH_ROUTED_PACK: usize = MAX_VERIFY_M * (MAX_ROUTED_EXPERTS_CAP * 8 + 4);
/// Byte offset of `wts` inside C++ `BatchRoutedPack`.
pub(crate) const BATCH_ROUTED_WTS_OFF: usize = MAX_VERIFY_M * MAX_ROUTED_EXPERTS_CAP * 4;
/// Byte offset of `k_eff` inside C++ `BatchRoutedPack`.
pub(crate) const BATCH_ROUTED_KEFF_OFF: usize = BATCH_ROUTED_WTS_OFF * 2;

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

// Compile-time ABI layout assertions matching `src/kernels/esimd_abi_types.hpp`.
const _: () = {
    assert!(size_of::<DeviceHotBatchMeta>() == 13_860 && align_of::<DeviceHotBatchMeta>() == 4);
    assert!(
        offset_of!(DeviceHotBatchMeta, group_slots) == 0
            && offset_of!(DeviceHotBatchMeta, group_tok_cnt) == 512
    );
    assert!(
        offset_of!(DeviceHotBatchMeta, group_tok_ids) == 1_024
            && offset_of!(DeviceHotBatchMeta, group_pair_ids) == 5_120
    );
    assert!(
        offset_of!(DeviceHotBatchMeta, group_tok_wts) == 9_216
            && offset_of!(DeviceHotBatchMeta, tok_hot_cnt) == 13_312
    );
    assert!(
        offset_of!(DeviceHotBatchMeta, tok_hot_pair_ids) == 13_344
            && offset_of!(DeviceHotBatchMeta, num_groups) == 13_856
    );
};

/// Byte offsets derived directly from [`DeviceHotBatchMeta`] (`esimd_abi_types.hpp`).
pub(super) const DEV_HOT_META_GROUP_SLOTS_OFF: usize = offset_of!(DeviceHotBatchMeta, group_slots);
pub(super) const DEV_HOT_META_GROUP_CNT_OFF: usize = offset_of!(DeviceHotBatchMeta, group_tok_cnt);
pub(super) const DEV_HOT_META_GROUP_TOKS_OFF: usize = offset_of!(DeviceHotBatchMeta, group_tok_ids);
pub(super) const DEV_HOT_META_GROUP_PAIRS_OFF: usize =
    offset_of!(DeviceHotBatchMeta, group_pair_ids);
pub(super) const DEV_HOT_META_GROUP_WTS_OFF: usize = offset_of!(DeviceHotBatchMeta, group_tok_wts);
pub(super) const DEV_HOT_META_TOK_CNT_OFF: usize = offset_of!(DeviceHotBatchMeta, tok_hot_cnt);
pub(super) const DEV_HOT_META_TOK_PAIRS_OFF: usize =
    offset_of!(DeviceHotBatchMeta, tok_hot_pair_ids);
pub(crate) const DEV_HOT_META_SIZE_BYTES: usize = size_of::<DeviceHotBatchMeta>();
pub(crate) const SIZEOF_MOE_BATCH_META: usize = offset_of!(DeviceHotBatchMeta, num_groups);
pub(crate) const SIZEOF_ROUTED_PACK: usize = size_of::<RoutedPack>();
pub(crate) const SIZEOF_DISPATCH_PACK: usize = size_of::<DispatchPack>();

/// Per-token routed expert list captured during speculative verification.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct VerifyRouteEntry {
    pub(crate) k_eff: u8,
    pub(crate) ids: [i32; MAX_ROUTED_EXPERTS_CAP],
}

impl VerifyRouteEntry {
    pub(crate) fn capture(&mut self, ids: &[i32]) {
        self.k_eff = ids.len() as u8;
        self.ids[..ids.len()].copy_from_slice(ids);
    }
}

/// Maximum groups inside device `PrefillMoeMeta` (`PREFILL_CHUNK_M * 16`).
pub const PREFILL_META_MAX_GROUPS: usize = PREFILL_CHUNK_M * MAX_ROUTED_EXPERTS_CAP;
/// Group token capacity inside device `PrefillMoeMeta`.
pub const PREFILL_META_GROUP_STRIDE: usize = 8;
/// Maximum tokens per Layer-by-Layer (`LBL`) prefill window (`4096`).
pub const LBL_WINDOW_TOKENS: usize = 4096;
/// Maximum groups inside `LblMoeWaveMeta` (`4096`).
pub const LBL_META_MAX_GROUPS: usize = 4096;

pub(crate) const fn moe_meta_bytes(max_groups: usize, max_m: usize) -> usize {
    max_groups * (8 + PREFILL_META_GROUP_STRIDE * 12) + max_m * (4 + MAX_ROUTED_EXPERTS_CAP * 4)
}

/// Byte size of the flat device `PrefillRoutedPack` buffer.
pub const SIZEOF_PREFILL_ROUTED_PACK: usize = PREFILL_CHUNK_M * (MAX_ROUTED_EXPERTS_CAP * 8 + 4);
/// Byte size of the flat device `PrefillMoeMeta` buffer.
pub const SIZEOF_PREFILL_MOE_META: usize = moe_meta_bytes(PREFILL_META_MAX_GROUPS, PREFILL_CHUNK_M);
/// Byte size of the flat device `LblMoeWaveMeta` buffer (`704,512 B`).
pub const SIZEOF_LBL_MOE_WAVE_META: usize = moe_meta_bytes(LBL_META_MAX_GROUPS, LBL_WINDOW_TOKENS);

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
pub(super) const fn moe_meta_addrs(base: u64, max_groups: usize, max_m: usize) -> MoeMetaAddrs {
    let g = (max_groups * 4) as u64;
    let gs = g * (PREFILL_META_GROUP_STRIDE as u64);
    let hcnt = base + 2 * g + 3 * gs;
    MoeMetaAddrs {
        slots: base,
        cnt: base + g,
        tids: base + 2 * g,
        pids: base + 2 * g + gs,
        wts: base + 2 * g + 2 * gs,
        hcnt,
        hpids: hcnt + (max_m * 4) as u64,
    }
}

fn split_cast<T: Pod>(buf: &mut [u8], bytes: usize) -> (&mut [T], &mut [u8]) {
    let (head, tail) = buf.split_at_mut(bytes);
    (bytemuck::cast_slice_mut(head), tail)
}

/// In-place mutable formatter over a pinned `PrefillMoeMeta` or `LblMoeWaveMeta` buffer.
pub(crate) struct MoeMetaMut<'a> {
    group_slots: &'a mut [i32],
    group_tok_cnt: &'a mut [i32],
    group_tok_ids: &'a mut [i32],
    group_pair_ids: &'a mut [i32],
    group_tok_wts: &'a mut [f32],
    tok_hot_cnt: &'a mut [i32],
    tok_hot_pair_ids: &'a mut [i32],
}

impl<'a> MoeMetaMut<'a> {
    pub(crate) fn from_bytes_mut(
        bytes: &'a mut [u8],
        max_groups: usize,
        max_m: usize,
        active_m: usize,
    ) -> Self {
        let (g4, g8_4) = (max_groups * 4, max_groups * PREFILL_META_GROUP_STRIDE * 4);
        let (group_slots, r) = split_cast(bytes, g4);
        let (group_tok_cnt, r) = split_cast(r, g4);
        let (group_tok_ids, r) = split_cast(r, g8_4);
        let (group_pair_ids, r) = split_cast(r, g8_4);
        let (group_tok_wts, r) = split_cast(r, g8_4);
        let (tok_hot_cnt, r): (&mut [i32], _) = split_cast(r, max_m * 4);
        tok_hot_cnt[..active_m].fill(0);
        let (tok_hot_pair_ids, _) = split_cast(r, max_m * MAX_ROUTED_EXPERTS_CAP * 4);
        Self {
            group_slots,
            group_tok_cnt,
            group_tok_ids,
            group_pair_ids,
            group_tok_wts,
            tok_hot_cnt,
            tok_hot_pair_ids,
        }
    }

    /// Initializes group `g` with hot slot index `slot` and token count `cnt`.
    #[inline]
    pub(crate) fn init_group(&mut self, g: usize, slot: i32, cnt: i32) {
        (self.group_slots[g], self.group_tok_cnt[g]) = (slot, cnt);
    }

    /// Records one `(token, pair_id, weight)` entry into group slot offset `g` and token scatter table.
    #[inline]
    pub(crate) fn record_pair(&mut self, g: usize, tok: usize, pid: i32, wt: f32) {
        (
            self.group_tok_ids[g],
            self.group_pair_ids[g],
            self.group_tok_wts[g],
        ) = (tok as i32, pid, wt);
        let th = self.tok_hot_cnt[tok] as usize;
        self.tok_hot_pair_ids[tok * MAX_ROUTED_EXPERTS_CAP + th] = pid;
        self.tok_hot_cnt[tok] = (th + 1) as i32;
    }

    #[inline]
    pub(super) fn group_is_full(&self, g: usize) -> bool {
        self.group_tok_cnt[g] >= PREFILL_META_GROUP_STRIDE as i32
    }

    #[inline]
    pub(super) fn push_group_pair(&mut self, g: usize, tok: usize, pid: i32, wt: f32) {
        let pos = self.group_tok_cnt[g] as usize;
        self.group_tok_cnt[g] = (pos + 1) as i32;
        self.record_pair(g * PREFILL_META_GROUP_STRIDE + pos, tok, pid, wt);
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

/// Reusable zero-alloc flat CSR routing and makespan scratch buffers for prefill MoE execution.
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
        let mut total = 0i32;
        for e in 0..num_e {
            let c = self.cold_cnt[e];
            if c > 0 {
                (self.cold_off[e], total) = (total, total + c);
            }
        }
        self.cold_tok_ids.resize(total as usize, 0);
        self.cold_wts.resize(total as usize, 0.0);
        for &(tok, eid, wt) in &self.cold_pairs {
            let idx = self.cold_off[eid as usize] as usize;
            self.cold_off[eid as usize] += 1;
            (self.cold_tok_ids[idx], self.cold_wts[idx]) = (tok, wt);
        }
        for e in 0..num_e {
            self.cold_off[e] -= self.cold_cnt[e];
        }
    }

    /// Iterates non-empty CSR cold-expert `(eid, tok_ids, wts)` groups, optionally skipping GPU-masked experts.
    pub(crate) fn cold_csr_groups(
        &self,
        num_e: usize,
        skip_gpu_masked: bool,
    ) -> impl Iterator<Item = (usize, &[usize], &[f32])> {
        (0..num_e)
            .filter(move |&e| {
                self.cold_cnt[e] > 0 && (!skip_gpu_masked || self.gpu_cold_mask[e] == 0)
            })
            .map(|e| {
                let (o, c) = (self.cold_off[e] as usize, self.cold_cnt[e] as usize);
                (e, &self.cold_tok_ids[o..o + c], &self.cold_wts[o..o + c])
            })
    }
}
