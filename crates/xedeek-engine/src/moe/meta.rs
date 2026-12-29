//! Unified grouped hot-MoE dispatch metadata, pigeonhole group bounds, device meta builders,
//! and host prefill hot/cold CSR packing shared across all MoE runners.

use xedeek_gpu::{ComputeSink, KernelCatalog, MoeBuildPrefillHotMetaParams, MoeKernels};

use crate::causal_target::MAX_VERIFY_M;
use crate::policy::eplb::EplbRounds;
use crate::policy::{ExpertResidencyTracker, PolicyError, SwapDecision};
use crate::EngineError;

use super::packs::{
    moe_meta_addrs, MoeMetaAddrs, MoeMetaMut, PrefillMoeScratch, VerifyRouteEntry,
    DEV_HOT_META_GROUP_CNT_OFF, DEV_HOT_META_GROUP_PAIRS_OFF, DEV_HOT_META_GROUP_SLOTS_OFF,
    DEV_HOT_META_GROUP_TOKS_OFF, DEV_HOT_META_GROUP_WTS_OFF, DEV_HOT_META_TOK_CNT_OFF,
    DEV_HOT_META_TOK_PAIRS_OFF, MAX_ROUTED_EXPERTS_CAP, PREFILL_CHUNK_M, PREFILL_META_GROUP_STRIDE,
    PREFILL_META_MAX_GROUPS, SIZEOF_PREFILL_MOE_META,
};

/// Target buffer layout for [`build_prefill_hot_meta_dev`].
#[derive(Debug, Clone, Copy)]
pub(crate) enum MoeMetaTarget {
    /// Contiguous flat device buffer (`PrefillMoeMeta` / `InklingPrefillMoeMeta` / `CompiledWsSlices`).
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
        let Self::Flat {
            base,
            max_groups,
            max_m,
        } = self;
        moe_meta_addrs(base, max_groups, max_m)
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

/// Packs routed prefill tokens for one chunk (`tok_base..tok_base + cm`) into optional
/// `MoeMetaMut` hot groups (8 tokens/group) while appending cold hits into `sc.cold_{cnt,pairs}`.
pub(crate) fn pack_prefill_chunk_hot_and_cold(
    residency: &mut ExpertResidencyTracker,
    sc: &mut PrefillMoeScratch,
    meta_bytes: Option<&mut [u8]>,
    slot_row: &[i16],
    (layer, tok_base, cm, num_e, top_k): (usize, usize, usize, usize, usize),
    (can_hot, record_residency): (bool, bool),
    (ids, wts, keff): (&[i32], &[f32], Option<&[i32]>),
) -> Result<usize, EngineError> {
    let mut meta = meta_bytes.map(|b| {
        MoeMetaMut::from_bytes_mut(
            &mut b[..SIZEOF_PREFILL_MOE_META],
            PREFILL_META_MAX_GROUPS,
            PREFILL_CHUNK_M,
            cm,
        )
    });
    let hot_on = can_hot && meta.is_some();
    if hot_on {
        sc.hot_eid_to_grp[..num_e].fill(-1);
    }
    let (mut ng, mut pair_cur) = (0usize, 0i32);
    for tl in 0..cm {
        let (t, row) = (tok_base + tl, (tok_base + tl) * top_k);
        let k_eff = keff
            .map_or(top_k, |ks| ks[t].max(0) as usize)
            .min(top_k)
            .min(MAX_ROUTED_EXPERTS_CAP);
        if record_residency {
            residency.record_prefill_token(layer as u32, &ids[row..row + k_eff], top_k as u32)?;
        }
        for (&eid, &wt) in ids[row..row + k_eff]
            .iter()
            .zip(&wts[row..row + k_eff])
            .filter(|(&e, _)| e >= 0 && (e as usize) < num_e)
        {
            let eu = eid as usize;
            let slot = if hot_on { slot_row[eu] } else { -1 };
            if slot < 0 {
                sc.cold_cnt[eu] += 1;
                sc.cold_pairs.push((t, eid, wt));
            } else if let Some(ref mut meta) = meta {
                let mut g = sc.hot_eid_to_grp[eu];
                if g < 0 || meta.group_is_full(g as usize) {
                    if ng >= PREFILL_META_MAX_GROUPS {
                        continue;
                    }
                    (g, ng) = (ng as i16, ng + 1);
                    sc.hot_eid_to_grp[eu] = g;
                    meta.init_group(g as usize, i32::from(slot), 0);
                }
                meta.push_group_pair(g as usize, tl, pair_cur, wt);
                pair_cur += 1;
            }
        }
    }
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

/// Distinguishes prefill, online decode, and speculative verify passes sharing MoE kernels.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum MoePass {
    Prefill,
    Decode,
    DecodeNoEplb,
    Verify,
    VerifyAt(usize),
}

impl MoePass {
    #[inline]
    pub(crate) const fn is_verify(self) -> bool {
        matches!(self, Self::Verify | Self::VerifyAt(_))
    }
    #[inline]
    pub(crate) const fn is_decode(self) -> bool {
        matches!(self, Self::Decode | Self::DecodeNoEplb)
    }
}

/// Records one decode round across `rows`, counting each distinct expert once per round.
pub(crate) fn record_decode_rows<'a>(
    residency: &mut ExpertResidencyTracker,
    layer: usize,
    top_k: usize,
    rows: impl ExactSizeIterator<Item = &'a [i32]>,
) -> Result<(), PolicyError> {
    let (m, mut ids, mut n) = (rows.len(), [0; MAX_VERIFY_M * MAX_ROUTED_EXPERTS_CAP], 0);
    for row in rows {
        ids[n..n + row.len()].copy_from_slice(row);
        n += row.len();
    }
    residency.record_decode_round(layer as u32, &ids[..n], m, top_k)
}

/// Shared deferred speculative-verify route buffer and multi-round EPLB swap planner.
pub(crate) struct VerifyRouteBuffer {
    routes: Vec<VerifyRouteEntry>,
    pending: bool,
    eplb_rounds: EplbRounds,
    planned_swaps: Vec<SwapDecision>,
}

impl VerifyRouteBuffer {
    #[must_use]
    pub(crate) const fn empty() -> Self {
        Self {
            routes: Vec::new(),
            pending: false,
            eplb_rounds: EplbRounds::new(),
            planned_swaps: Vec::new(),
        }
    }

    pub(crate) fn ensure_layers(&mut self, n: usize) {
        self.routes
            .resize(n * MAX_VERIFY_M, VerifyRouteEntry::default());
    }
    pub(crate) const fn mark_pending(&mut self) {
        self.pending = true;
    }
    pub(crate) const fn clear_pending(&mut self) {
        self.pending = false;
    }

    pub(crate) fn record_pass<'a>(
        &mut self,
        pass: MoePass,
        residency: &mut ExpertResidencyTracker,
        layer: usize,
        top_k: usize,
        rows: impl ExactSizeIterator<Item = &'a [i32]>,
    ) -> Result<(), PolicyError> {
        match pass {
            MoePass::Prefill => {
                for ids in rows {
                    residency.record_prefill_token(layer as u32, ids, top_k as u32)?;
                }
            }
            MoePass::Decode | MoePass::DecodeNoEplb => {
                record_decode_rows(residency, layer, top_k, rows)?;
            }
            MoePass::Verify | MoePass::VerifyAt(_) => {
                let row_off = match pass {
                    MoePass::VerifyAt(r) => r,
                    _ => 0,
                };
                for (t, ids) in rows.enumerate() {
                    self.routes[layer * MAX_VERIFY_M + row_off + t].capture(ids);
                }
            }
        }
        Ok(())
    }

    /// Commits `n_valid` verified rows across `num_layers` to TinyLFU residency and plans EPLB swaps.
    pub(crate) fn commit_and_plan(
        &mut self,
        residency: &mut ExpertResidencyTracker,
        num_layers: usize,
        top_k: usize,
        n_valid: usize,
        enable_eplb: bool,
    ) -> Result<&[SwapDecision], EngineError> {
        self.planned_swaps.clear();
        if !std::mem::take(&mut self.pending) || n_valid == 0 {
            return Ok(&[]);
        }
        let (layers, _) = self.routes.as_chunks::<MAX_VERIFY_M>();
        for (layer, routes) in layers.iter().take(num_layers).enumerate() {
            let it = routes[..n_valid].iter().map(|e| &e.ids[..e.k_eff as usize]);
            record_decode_rows(residency, layer, top_k, it)?;
        }
        if enable_eplb {
            self.eplb_rounds.plan(residency, &mut self.planned_swaps)?;
        }
        Ok(&self.planned_swaps)
    }
}

#[cfg(test)]
mod tests {
    use super::{
        build_batch_hot_meta_dev, build_prefill_hot_meta_dev, resident_prefill_max_groups,
        GroupedHotMeta, MoeMetaTarget, MoePass, VerifyRouteBuffer,
    };
    use crate::moe::packs::{
        moe_meta_addrs, DEV_HOT_META_GROUP_CNT_OFF, DEV_HOT_META_GROUP_PAIRS_OFF,
        DEV_HOT_META_GROUP_SLOTS_OFF, DEV_HOT_META_GROUP_TOKS_OFF, DEV_HOT_META_GROUP_WTS_OFF,
        DEV_HOT_META_TOK_CNT_OFF, DEV_HOT_META_TOK_PAIRS_OFF, MAX_ROUTED_EXPERTS_CAP,
        PREFILL_CHUNK_M, PREFILL_META_GROUP_STRIDE, PREFILL_META_MAX_GROUPS,
    };
    use crate::policy::{ExpertResidencyConfig, ExpertResidencyTracker, PolicyError};
    use crate::EngineError;
    use xedeek_gpu::{KernelCatalog, RecordingComputeSink};

    fn tracker() -> Result<ExpertResidencyTracker, PolicyError> {
        ExpertResidencyTracker::new(ExpertResidencyConfig {
            num_layers: 1,
            num_experts: 4,
            hot_capacity: 2,
            ..Default::default()
        })
    }

    #[test]
    fn one_token_prefill_leaves_decode_frequency_unchanged() -> Result<(), PolicyError> {
        let (mut tr, mut buf) = (tracker()?, VerifyRouteBuffer::empty());
        buf.record_pass(MoePass::Prefill, &mut tr, 0, 2, std::iter::once(&[2][..]))?;
        let st = tr.stats(0)?;
        assert_eq!(
            (st.prefill_routed, st.decode_routed, tr.freq(0, 2)?),
            (1, 0, 0)
        );
        Ok(())
    }

    #[test]
    fn batch_decode_deduplicates_frequency_across_slots() -> Result<(), PolicyError> {
        let (mut tr, mut buf) = (tracker()?, VerifyRouteBuffer::empty());
        let rows = [&[2, 3][..], &[2][..]].into_iter();
        buf.record_pass(MoePass::Decode, &mut tr, 0, 2, rows)?;
        let st = tr.stats(0)?;
        assert_eq!(
            (
                st.prefill_routed,
                st.decode_routed,
                tr.freq(0, 2)?,
                tr.freq(0, 3)?
            ),
            (0, 3, 1, 1)
        );
        Ok(())
    }

    #[test]
    fn verify_route_buffer_defers_and_commits_n_valid_rows() -> Result<(), EngineError> {
        let (mut tr, mut buf) = (tracker()?, VerifyRouteBuffer::empty());
        buf.ensure_layers(1);
        buf.mark_pending();
        let rows = [&[2, 3][..], &[1][..]].into_iter();
        buf.record_pass(MoePass::Verify, &mut tr, 0, 2, rows)?;
        assert_eq!(tr.stats(0)?.total_routed, 0);
        assert_eq!(&buf.routes[0].ids[..buf.routes[0].k_eff as usize], &[2, 3]);
        assert_eq!(&buf.routes[1].ids[..buf.routes[1].k_eff as usize], &[1]);
        assert_eq!(buf.commit_and_plan(&mut tr, 1, 2, 1, false)?.len(), 0);
        assert_eq!(
            (tr.stats(0)?.decode_routed, tr.freq(0, 2)?, tr.freq(0, 1)?),
            (2, 1, 0)
        );
        assert_eq!(buf.commit_and_plan(&mut tr, 1, 2, 2, false)?.len(), 0);
        assert_eq!(tr.stats(0)?.decode_routed, 2);
        Ok(())
    }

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
