//! Unified grouped hot-MoE dispatch metadata, pigeonhole group bounds, device meta builders,
//! and host prefill hot/cold CSR packing shared across all MoE runners.

use xedeek_l0::{ComputeSink, KernelCatalog, MoeBuildPrefillHotMetaParams, MoeKernels};

use crate::policy::ExpertResidencyTracker;
use crate::EngineError;

use super::packs::{
    moe_meta_addrs, MoeMetaAddrs, MoeMetaMut, PrefillMoeScratch, DEV_HOT_META_GROUP_CNT_OFF,
    DEV_HOT_META_GROUP_PAIRS_OFF, DEV_HOT_META_GROUP_SLOTS_OFF, DEV_HOT_META_GROUP_TOKS_OFF,
    DEV_HOT_META_GROUP_WTS_OFF, DEV_HOT_META_TOK_CNT_OFF, DEV_HOT_META_TOK_PAIRS_OFF,
    MAX_ROUTED_EXPERTS_CAP, PREFILL_CHUNK_M, PREFILL_META_GROUP_STRIDE, PREFILL_META_MAX_GROUPS,
    SIZEOF_PREFILL_MOE_META,
};

/// Target buffer layout for [`build_prefill_hot_meta_dev`].
#[derive(Debug, Clone, Copy)]
pub(crate) enum MoeMetaTarget {
    /// Contiguous flat device buffer (`PrefillMoeMeta` / `InklingPrefillMoeMeta` / `GptOssWsSlices`).
    Flat {
        base: u64,
        max_groups: usize,
        max_m: usize,
    },
}

impl MoeMetaTarget {
    /// Returns a flat `PrefillMoeMeta` target using standard prefill chunk bounds.
    #[inline]
    #[must_use]
    pub(crate) const fn flat_prefill(base: u64) -> Self {
        Self::Flat {
            base,
            max_groups: PREFILL_META_MAX_GROUPS,
            max_m: PREFILL_CHUNK_M,
        }
    }

    const fn resolve(self) -> MoeMetaAddrs {
        match self {
            Self::Flat {
                base,
                max_groups,
                max_m,
            } => moe_meta_addrs(base, max_groups, max_m),
        }
    }
}

/// Grouped MoE hot-expert dispatch table addresses shared across batch verify, prefill, and CSR paths.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct GroupedHotMeta {
    pub(crate) slots: u64,
    pub(crate) cnt: u64,
    pub(crate) tids: u64,
    pub(crate) pids: u64,
    pub(crate) wts: u64,
    pub(crate) hcnt: u64,
    pub(crate) hpids: u64,
    pub(crate) num_groups: i32,
    pub(crate) group_stride: i32,
    pub(crate) tok_pair_stride: i32,
}

impl GroupedHotMeta {
    /// Derives [`GroupedHotMeta`] from a device `DeviceHotBatchMeta` base address (`M <= 8`).
    #[inline]
    #[must_use]
    pub(crate) const fn from_batch_meta_addr(dm: u64, m: usize, top_k: usize) -> Self {
        Self {
            slots: dm + DEV_HOT_META_GROUP_SLOTS_OFF as u64,
            cnt: dm + DEV_HOT_META_GROUP_CNT_OFF as u64,
            tids: dm + DEV_HOT_META_GROUP_TOKS_OFF as u64,
            pids: dm + DEV_HOT_META_GROUP_PAIRS_OFF as u64,
            wts: dm + DEV_HOT_META_GROUP_WTS_OFF as u64,
            hcnt: dm + DEV_HOT_META_TOK_CNT_OFF as u64,
            hpids: dm + DEV_HOT_META_TOK_PAIRS_OFF as u64,
            num_groups: (m * top_k) as i32,
            group_stride: PREFILL_META_GROUP_STRIDE as i32,
            tok_pair_stride: top_k as i32,
        }
    }

    /// Wraps prefill/wave [`MoeMetaAddrs`] into a [`GroupedHotMeta`] with stride `8`.
    #[inline]
    #[must_use]
    const fn from_prefill_addrs(addrs: MoeMetaAddrs, num_groups: usize) -> Self {
        Self {
            slots: addrs.slots,
            cnt: addrs.cnt,
            tids: addrs.tids,
            pids: addrs.pids,
            wts: addrs.wts,
            hcnt: addrs.hcnt,
            hpids: addrs.hpids,
            num_groups: num_groups as i32,
            group_stride: PREFILL_META_GROUP_STRIDE as i32,
            tok_pair_stride: MAX_ROUTED_EXPERTS_CAP as i32,
        }
    }

    /// Computes [`GroupedHotMeta`] directly from a flat `PrefillMoeMeta` or `LblMoeWaveMeta` base address.
    #[inline]
    #[must_use]
    pub(crate) const fn from_prefill_base(
        base: u64,
        max_groups: usize,
        max_m: usize,
        num_groups: usize,
    ) -> Self {
        Self::from_prefill_addrs(moe_meta_addrs(base, max_groups, max_m), num_groups)
    }
}

/// Tight pigeonhole upper bound on 8-token MoE groups when routing `m` tokens across
/// `num_experts` with `top_k` selections per token:
/// `sum_e ceil(c_e / 8) <= floor((7 * min(num_experts, m * top_k) + m * top_k) / 8)`.
#[must_use]
pub(crate) fn resident_prefill_max_groups(m: usize, top_k: usize, num_experts: usize) -> usize {
    let total_pairs = m.saturating_mul(top_k);
    if total_pairs == 0 || num_experts == 0 {
        return 0;
    }
    let active_e = num_experts.min(total_pairs);
    ((7 * active_e + total_pairs) / PREFILL_META_GROUP_STRIDE).clamp(1, PREFILL_META_MAX_GROUPS)
}

/// Launches `moe_build_batch_hot_meta_dev` for `M <= 8` and returns the ready [`GroupedHotMeta`].
pub(crate) fn build_batch_hot_meta_dev<S: ComputeSink + ?Sized>(
    catalog: &KernelCatalog,
    sink: &mut S,
    routed: (u64, u64, Option<u64>),
    d_slot_table_layer: u64,
    d_batch_meta: u64,
    (m, top_k): (usize, usize),
) -> Result<GroupedHotMeta, EngineError> {
    MoeKernels::new(catalog).moe_build_batch_hot_meta_dev(
        sink,
        routed.0,
        routed.1,
        routed.2,
        d_slot_table_layer,
        d_batch_meta,
        m as i32,
        top_k as i32,
        None,
        &[],
    )?;
    Ok(GroupedHotMeta::from_batch_meta_addr(d_batch_meta, m, top_k))
}

/// Launches `moe_build_prefill_hot_meta_dev` into `target` and returns the ready [`GroupedHotMeta`].
pub(crate) fn build_prefill_hot_meta_dev<S: ComputeSink + ?Sized>(
    catalog: &KernelCatalog,
    sink: &mut S,
    routed: (u64, u64, Option<u64>),
    d_slot_table_layer: u64,
    target: MoeMetaTarget,
    (m, num_e, top_k, max_groups): (usize, usize, usize, usize),
) -> Result<GroupedHotMeta, EngineError> {
    let meta = GroupedHotMeta::from_prefill_addrs(target.resolve(), max_groups);
    MoeKernels::new(catalog).moe_build_prefill_hot_meta_dev(
        sink,
        &MoeBuildPrefillHotMetaParams {
            d_routed_ids: routed.0,
            d_routed_wts: routed.1,
            d_k_eff: routed.2.unwrap_or(0),
            d_slot_table_layer,
            group_slots: meta.slots,
            group_tok_cnt: meta.cnt,
            group_tok_ids: meta.tids,
            group_pair_ids: meta.pids,
            group_tok_wts: meta.wts,
            tok_hot_cnt: meta.hcnt,
            tok_hot_pair_ids: meta.hpids,
            m: m as i32,
            num_experts: num_e as i32,
            top_k: top_k as i32,
            max_groups_bound: max_groups as i32,
        },
        None,
        &[],
    )?;
    Ok(meta)
}

/// Builds device-side resident prefill hot-group metadata in `target` when
/// `m <= PREFILL_CHUNK_M`, `num_e <= 512`, `top_k <= MAX_ROUTED_EXPERTS_CAP`, and `max_g > 0`.
pub(crate) fn try_build_resident_prefill_meta_dev<S: ComputeSink + ?Sized>(
    catalog: &KernelCatalog,
    sink: &mut S,
    routed: (u64, u64, Option<u64>),
    d_slot_row: u64,
    target: MoeMetaTarget,
    (m, num_e, top_k): (usize, usize, usize),
) -> Result<Option<GroupedHotMeta>, EngineError> {
    if m > PREFILL_CHUNK_M || num_e > 512 || top_k > MAX_ROUTED_EXPERTS_CAP {
        return Ok(None);
    }
    let max_g = resident_prefill_max_groups(m, top_k, num_e);
    if max_g == 0 {
        return Ok(None);
    }
    Ok(Some(build_prefill_hot_meta_dev(
        catalog,
        sink,
        routed,
        d_slot_row,
        target,
        (m, num_e, top_k, max_g),
    )?))
}

/// Routes `cm` prefill tokens starting at `tok_base`, recording cold CSR pairs into `sc` and
/// forwarding hot-slot hits to `on_hot`.
pub(crate) fn route_prefill_tokens<F>(
    residency: &mut ExpertResidencyTracker,
    sc: &mut PrefillMoeScratch,
    slot_row: &[i16],
    (layer, num_e, top_k, tok_base, cm): (usize, usize, usize, usize, usize),
    (can_hot, record_residency): (bool, bool),
    (ids, wts, keff): (&[i32], &[f32], Option<&[i32]>),
    mut on_hot: F,
) -> Result<(), EngineError>
where
    F: FnMut(&mut PrefillMoeScratch, usize, usize, i16, f32),
{
    for tl in 0..cm {
        let t = tok_base + tl;
        let k_eff = keff
            .map_or(top_k, |ks| ks[t].max(0) as usize)
            .min(top_k)
            .min(MAX_ROUTED_EXPERTS_CAP);
        let row = t * top_k;
        if record_residency {
            residency.record_prefill_token(layer as u32, &ids[row..row + k_eff], top_k as u32)?;
        }
        for j in 0..k_eff {
            let eid = ids[row + j];
            if eid < 0 || (eid as usize) >= num_e {
                continue;
            }
            let (eu, wt) = (eid as usize, wts[row + j]);
            let slot = if can_hot { slot_row[eu] } else { -1 };
            if slot >= 0 {
                on_hot(sc, tl, eu, slot, wt);
            } else {
                sc.cold_cnt[eu] += 1;
                sc.cold_pairs.push((t, eid, wt));
            }
        }
    }
    Ok(())
}

/// Packs routed prefill tokens for one chunk (`tok_base..tok_base + cm`) into optional
/// `MoeMetaMut` hot groups (8 tokens/group) while appending cold hits into `sc.cold_{cnt,pairs}`.
pub(crate) fn pack_prefill_chunk_hot_and_cold(
    residency: &mut ExpertResidencyTracker,
    sc: &mut PrefillMoeScratch,
    meta_bytes: Option<&mut [u8]>,
    slot_row: &[i16],
    (layer, tok_base, cm, num_e, top_k): (usize, usize, usize, usize, usize),
    (can_hot, record_residency): (bool, bool),
    pack: (&[i32], &[f32], Option<&[i32]>),
) -> Result<usize, EngineError> {
    let mut meta = meta_bytes.map(|b| {
        MoeMetaMut::from_bytes_mut(
            &mut b[..SIZEOF_PREFILL_MOE_META],
            PREFILL_META_MAX_GROUPS,
            PREFILL_CHUNK_M,
            cm,
        )
    });
    if can_hot && meta.is_some() {
        sc.hot_eid_to_grp[..num_e].fill(-1);
    }
    let (mut ng, mut pair_cur) = (0usize, 0i32);
    route_prefill_tokens(
        residency,
        sc,
        slot_row,
        (layer, num_e, top_k, tok_base, cm),
        (can_hot && meta.is_some(), record_residency),
        pack,
        |sc, ti, eu, slot, wt| {
            let Some(ref mut meta) = meta else { return };
            let mut g = sc.hot_eid_to_grp[eu];
            if g < 0 || meta.group_is_full(g as usize) {
                if ng >= PREFILL_META_MAX_GROUPS {
                    return;
                }
                (g, ng) = (ng as i16, ng + 1);
                sc.hot_eid_to_grp[eu] = g;
                meta.init_group(g as usize, i32::from(slot), 0);
            }
            meta.push_group_pair(g as usize, ti, pair_cur, wt);
            pair_cur += 1;
        },
    )?;
    Ok(ng)
}

/// Packs routed prefill tokens into `MoeMetaMut` hot groups (8 tokens/group) and builds
/// flat CSR cold-expert arrays in `sc`. Shared by `flash_next` and `MoeExecutor`.
pub(crate) fn pack_prefill_hot_and_cold_groups(
    residency: &mut ExpertResidencyTracker,
    sc: &mut PrefillMoeScratch,
    meta_bytes: &mut [u8],
    slot_row: &[i16],
    (layer, m, num_e, top_k): (usize, usize, usize, usize),
    (can_hot, record_residency): (bool, bool),
    pack: (&[i32], &[f32], Option<&[i32]>),
) -> Result<usize, EngineError> {
    sc.cold_cnt[..num_e].fill(0);
    sc.cold_pairs.clear();
    let ng = pack_prefill_chunk_hot_and_cold(
        residency,
        sc,
        Some(meta_bytes),
        slot_row,
        (layer, 0, m, num_e, top_k),
        (can_hot, record_residency),
        pack,
    )?;
    sc.build_csr_cold(num_e);
    Ok(ng)
}

#[cfg(test)]
mod tests {
    use super::{
        build_batch_hot_meta_dev, build_prefill_hot_meta_dev, resident_prefill_max_groups,
        GroupedHotMeta, MoeMetaTarget,
    };
    use crate::moe::packs::{
        moe_meta_addrs, DEV_HOT_META_GROUP_CNT_OFF, DEV_HOT_META_GROUP_PAIRS_OFF,
        DEV_HOT_META_GROUP_SLOTS_OFF, DEV_HOT_META_GROUP_TOKS_OFF, DEV_HOT_META_GROUP_WTS_OFF,
        DEV_HOT_META_TOK_CNT_OFF, DEV_HOT_META_TOK_PAIRS_OFF, MAX_ROUTED_EXPERTS_CAP,
        PREFILL_CHUNK_M, PREFILL_META_GROUP_STRIDE, PREFILL_META_MAX_GROUPS,
    };
    use xedeek_l0::{KernelCatalog, RecordingComputeSink};

    #[test]
    fn resident_prefill_max_groups_matches_exact_pigeonhole_bounds() {
        assert_eq!(resident_prefill_max_groups(512, 8, 256), 736);
        assert_eq!(resident_prefill_max_groups(8, 8, 256), 64);
        assert_eq!(resident_prefill_max_groups(1, 8, 256), 8);
        assert_eq!(resident_prefill_max_groups(512, 8, 512), 960);
        assert_eq!(resident_prefill_max_groups(0, 8, 256), 0);
    }

    #[test]
    fn grouped_hot_meta_batch_and_prefill_builders_wire_exact_offsets() {
        let cat = KernelCatalog::mock_all();
        let mut sink = RecordingComputeSink::new();
        let dm = 0x1000_0000u64;
        let batch =
            build_batch_hot_meta_dev(&cat, &mut sink, (0x10, 0x20, Some(0x30)), 0x40, dm, (4, 8))
                .unwrap();
        assert_eq!(
            batch,
            GroupedHotMeta {
                slots: dm + DEV_HOT_META_GROUP_SLOTS_OFF as u64,
                cnt: dm + DEV_HOT_META_GROUP_CNT_OFF as u64,
                tids: dm + DEV_HOT_META_GROUP_TOKS_OFF as u64,
                pids: dm + DEV_HOT_META_GROUP_PAIRS_OFF as u64,
                wts: dm + DEV_HOT_META_GROUP_WTS_OFF as u64,
                hcnt: dm + DEV_HOT_META_TOK_CNT_OFF as u64,
                hpids: dm + DEV_HOT_META_TOK_PAIRS_OFF as u64,
                num_groups: 32,
                group_stride: PREFILL_META_GROUP_STRIDE as i32,
                tok_pair_stride: 8,
            }
        );
        let addrs = moe_meta_addrs(0x2000_0000, PREFILL_META_MAX_GROUPS, PREFILL_CHUNK_M);
        let pref = build_prefill_hot_meta_dev(
            &cat,
            &mut sink,
            (0x10, 0x20, None),
            0x40,
            MoeMetaTarget::Flat {
                base: 0x2000_0000,
                max_groups: PREFILL_META_MAX_GROUPS,
                max_m: PREFILL_CHUNK_M,
            },
            (64, 128, 8, 176),
        )
        .unwrap();
        assert_eq!(
            (
                pref.slots,
                pref.hpids,
                pref.num_groups,
                pref.tok_pair_stride
            ),
            (addrs.slots, addrs.hpids, 176, MAX_ROUTED_EXPERTS_CAP as i32)
        );
        assert_eq!(sink.launch_count(), 2);
    }
}
