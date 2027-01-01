//! Format-agnostic PCIe expert-swap H2D/D2H staging and device slot-table updates.
//!
//! Operates purely on [`ExpertBlobLayout`] byte planes with zero `ExpertQuant` branches.

use bytemuck::cast_slice;
use xedeek_gpu::{DeviceArena, DeviceBuffer, Event, ImmediateList, PinnedHostBuffer};

use crate::causal_target::{DevSlice, ExpertByteLens};
use crate::moe::kernels::HotExpertAddrs;
use crate::policy::residency::{ExpertResidencyTracker, PreparedSwap};
use crate::EngineError;

use super::storage::{ExpertBlobLayout, HostColdLayerSource};

/// Device-resident hot-expert weight slices for one MoE layer.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct HotExpertSlices {
    pub(crate) gu_qw: DevSlice,
    pub(crate) gu_sc: DevSlice,
    pub(crate) gu_gs: DevSlice,
    pub(crate) dn_qw: DevSlice,
    pub(crate) dn_sc: DevSlice,
    pub(crate) dn_gs: DevSlice,
}

impl HotExpertSlices {
    /// Returns `[gu_qw, gu_sc, dn_qw, dn_sc, gu_gs, dn_gs]` matching swap staging order.
    #[inline]
    #[must_use]
    const fn as_swap_array(self) -> [DevSlice; 6] {
        [
            self.gu_qw, self.gu_sc, self.dn_qw, self.dn_sc, self.gu_gs, self.dn_gs,
        ]
    }

    /// Returns the 6 raw device addresses for kernel dispatch.
    #[inline]
    #[must_use]
    pub(crate) const fn addrs(self) -> HotExpertAddrs {
        HotExpertAddrs {
            gu_qw: self.gu_qw.addr(),
            gu_sc: self.gu_sc.addr(),
            gu_gs: self.gu_gs.addr(),
            dn_qw: self.dn_qw.addr(),
            dn_sc: self.dn_sc.addr(),
            dn_gs: self.dn_gs.addr(),
        }
    }
}

/// Marks a GPU-visible slot in an address table. Shared with `expert_plane` in ESIMD.
pub(crate) const INDIRECT_SLOT: i16 = 0x4000;

pub(crate) enum ExpertSwapPayload<'a> {
    Packed {
        raws: [&'a [u8]; 4],
        gu_gs: Option<&'a [f32]>,
        dn_gs: Option<f32>,
    },
    Exchange {
        cold: &'a mut PinnedHostBuffer,
        hot_slots: usize,
        lens: ExpertByteLens,
    },
}

/// Mutable staging + optional slot-table buffers shared by [`stage_and_copy_expert_swap`].
pub(crate) struct ExpertSwapBuffers<'a> {
    pub(crate) weight_arena: &'a mut DeviceArena,
    pub(crate) list: &'a mut ImmediateList,
    pub(crate) h_promo_stage: &'a mut PinnedHostBuffer,
    pub(crate) slot_table: Option<(&'a mut [i16], &'a mut DeviceBuffer)>,
    pub(crate) ev_promo: &'a Event,
}

/// Byte offsets and lengths of the 6 staged expert slices inside `h_promo_stage`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct SwapStageLayout {
    offs: [usize; 6],
    lens: [usize; 6],
    used: usize,
}

/// Placement decision for staging the updated `d_slot_table` row inside `h_promo_stage`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SlotRowStage {
    /// Append directly after the staged expert payload without synchronizing.
    Append(usize),
    /// Synchronize prior copies and wrap to offset `0` in `h_promo_stage`.
    WrapZero,
}

impl<'a> HostColdLayerSource<'a> {
    /// Builds an [`ExpertSwapPayload::Packed`] for `eid` with optional global-scale floats.
    ///
    /// `gu_gs_floats` is `0` when `gate_up`/`up` has no global scale, `1` for non-gated
    /// `ReLU^2` global scales, and `2` for paired gated global scales.
    pub(crate) fn swap_payload(
        &self,
        eid: usize,
        gu_gs_floats: usize,
        has_dn_gs: bool,
    ) -> Result<ExpertSwapPayload<'a>, EngineError> {
        let idx = self.bank_index(eid)?;
        let raws = self.host.view_raw_bytes_layout(idx, self.layout)?;
        let gu_gs = (gu_gs_floats > 0).then(|| {
            static DEF: [f32; 2] = [1.0, 1.0];
            self.gu_gs
                .get(idx * gu_gs_floats..(idx + 1) * gu_gs_floats)
                .unwrap_or(&DEF[..gu_gs_floats.min(2)])
        });
        let dn_gs = has_dn_gs.then(|| self.dn_gs.get(idx).copied().unwrap_or(1.0));
        Ok(ExpertSwapPayload::Packed { raws, gu_gs, dn_gs })
    }
}

fn stage_expert_swap_payload(
    stage: &mut [u8],
    raws: [&[u8]; 4],
    gu_gs: Option<&[f32]>,
    dn_gs: Option<f32>,
) -> Result<SwapStageLayout, EngineError> {
    let dn_b = dn_gs.map(f32::to_le_bytes);
    let srcs: [&[u8]; 6] = [
        raws[0],
        raws[1],
        raws[2],
        raws[3],
        gu_gs.map_or(&[], cast_slice),
        dn_b.as_ref().map_or(&[], |b| &b[..]),
    ];
    let blob = ExpertBlobLayout {
        qw_bytes: [srcs[0].len(), srcs[2].len()],
        sc_bytes: [srcs[1].len(), srcs[3].len()],
        gs_bytes: [srcs[4].len(), srcs[5].len()],
    };
    let (offs, used) = blob.swap_offsets()?;
    let lens = blob.swap_plane_sizes();
    if stage.len() < used {
        return Err(EngineError::Runtime(format!(
            "expert swap staging buffer too small: {} < {used}",
            stage.len()
        )));
    }
    for (i, src) in srcs.iter().enumerate() {
        stage[offs[i]..offs[i] + lens[i]].copy_from_slice(src);
    }
    Ok(SwapStageLayout { offs, lens, used })
}

fn slot_row_stage_offset(
    stage_len: usize,
    used: usize,
    row_b: usize,
) -> Result<SlotRowStage, EngineError> {
    if stage_len < row_b {
        return Err(EngineError::Runtime(format!(
            "promo staging buffer smaller than slot table row: {stage_len} < {row_b}"
        )));
    }
    Ok(if used.checked_add(row_b).is_some_and(|e| e <= stage_len) {
        SlotRowStage::Append(used)
    } else {
        SlotRowStage::WrapZero
    })
}

/// Stages one promoted expert + optional global scales into `h_promo_stage`, copies them H2D
/// into `hot` at `dec.vram_slot`, optionally updates `h_slot_table` + copies `d_slot_table`.
#[expect(
    clippy::too_many_lines,
    reason = "linear expert-swap staging, optional D2H exchange, and H2D upload"
)]
pub(crate) fn stage_and_copy_expert_swap(
    swap: &PreparedSwap<'_>,
    hot: &HotExpertSlices,
    payload: ExpertSwapPayload<'_>,
    bufs: &mut ExpertSwapBuffers<'_>,
    first_copy_wait: &[&Event],
) -> Result<(), EngineError> {
    let dec = swap.decision();
    let (slot, mut scratch) = (dec.vram_slot as usize, Vec::new());
    let row = swap.slot_row(&mut scratch);
    let row_base = dec.layer_idx as usize * row.len();
    let mut exchange = None;
    let layout = match payload {
        ExpertSwapPayload::Packed { raws, gu_gs, dn_gs } => stage_expert_swap_payload(
            bufs.h_promo_stage.as_bytes_mut(),
            raws,
            (hot.gu_gs.addr() != 0).then_some(gu_gs).flatten(),
            (hot.dn_gs.addr() != 0).then_some(dn_gs).flatten(),
        )?,
        ExpertSwapPayload::Exchange {
            cold,
            hot_slots,
            lens,
        } => {
            let blob = ExpertBlobLayout::from_lens_no_gs(lens);
            let (h_st, _) = bufs.slot_table.as_ref().ok_or_else(|| {
                EngineError::Runtime("Exchange swap requires a slot table".into())
            })?;
            let host_row = h_st.get(row_base..row_base + row.len()).ok_or_else(|| {
                EngineError::Runtime("expert swap host slot table is too small".into())
            })?;
            let promote = dec.promote_expert as usize;
            let off = ((host_row[promote] - INDIRECT_SLOT) as usize - hot_slots)
                * blob.total_core_bytes();
            let mut src = &cold.as_bytes()[off..off + blob.total_core_bytes()];
            let raws = blob
                .core_plane_sizes()
                .map(|n| src.split_off(..n).expect("packed expert plane"));
            let layout =
                stage_expert_swap_payload(bufs.h_promo_stage.as_bytes_mut(), raws, None, None)?;
            row.copy_from_slice(host_row);
            row.swap(promote, dec.evict_expert as usize);
            exchange = Some((cold, off));
            layout
        }
    };
    let row_stage = match bufs.slot_table.as_ref() {
        Some((h_st, d_st))
            if row_base + row.len() > h_st.len() || (row_base + row.len()) * 2 > d_st.len() =>
        {
            return Err(EngineError::Runtime(
                "expert swap slot table is too small".into(),
            ));
        }
        Some(_) => Some(slot_row_stage_offset(
            bufs.h_promo_stage.len(),
            layout.used,
            row.len() * 2,
        )?),
        None => None,
    };
    bufs.ev_promo.reset()?;
    let mut wait = first_copy_wait;
    if let Some((cold, base)) = exchange {
        for (i, src) in hot.as_swap_array().into_iter().take(4).enumerate() {
            let len = layout.lens[i];
            src.offset_bytes(slot * len).copy_d2h(
                bufs.weight_arena,
                bufs.list,
                cold,
                base + layout.offs[i],
                len,
                None,
                wait,
            )?;
            wait = &[];
        }
    }
    let last_plane = row_stage
        .is_none()
        .then(|| layout.lens.iter().rposition(|&l| l > 0))
        .flatten();
    for (i, dst) in hot.as_swap_array().into_iter().enumerate() {
        let len = layout.lens[i];
        if len > 0 {
            let sig = (last_plane == Some(i)).then_some(bufs.ev_promo);
            let (wa, l, st) = (
                &mut *bufs.weight_arena,
                &mut *bufs.list,
                &*bufs.h_promo_stage,
            );
            dst.offset_bytes(slot * len)
                .copy_h2d(wa, l, st, layout.offs[i], len, sig, wait)?;
            wait = &[];
        }
    }
    if let (Some(stage), Some((h_st, d_st))) = (row_stage, bufs.slot_table.as_mut()) {
        let row_data: &[u8] = cast_slice(row);
        let row_off = match stage {
            SlotRowStage::Append(off) => off,
            SlotRowStage::WrapZero => {
                bufs.list.synchronize()?;
                0
            }
        };
        bufs.h_promo_stage.as_bytes_mut()[row_off..row_off + row_data.len()]
            .copy_from_slice(row_data);
        bufs.list.copy_h2d_at(
            d_st,
            row_base * 2,
            bufs.h_promo_stage,
            row_off,
            row_data.len(),
            Some(bufs.ev_promo),
            wait,
        )?;
        h_st[row_base..row_base + row.len()].copy_from_slice(row);
    }
    Ok(())
}

/// Populates a flat `[num_layers * num_experts]` host slot table from `residency`.
pub(crate) fn populate_slot_table(
    residency: &ExpertResidencyTracker,
    num_layers: usize,
    num_experts: usize,
) -> Result<Vec<i16>, EngineError> {
    let mut table = vec![-1i16; num_layers.max(1) * num_experts];
    for (l, row) in table
        .chunks_exact_mut(num_experts)
        .take(num_layers)
        .enumerate()
    {
        for (e, dst) in row.iter_mut().enumerate() {
            *dst = residency.slot_of(l as u32, e as u32)?;
        }
    }
    Ok(table)
}

#[cfg(test)]
mod tests {
    use super::{
        populate_slot_table, slot_row_stage_offset, stage_expert_swap_payload, SlotRowStage,
        SwapStageLayout,
    };

    #[test]
    fn stage_expert_swap_payload_without_nvfp4_scales() {
        let raws = [
            &[1u8, 2, 3, 4][..],
            &[5u8, 6][..],
            &[7u8, 8, 9, 10][..],
            &[11u8, 12][..],
        ];
        let mut stage = [0xAAu8; 32];
        let layout = stage_expert_swap_payload(&mut stage, raws, None, None).unwrap();
        assert_eq!(
            layout,
            SwapStageLayout {
                offs: [0, 4, 6, 10, 12, 12],
                lens: [4, 2, 4, 2, 0, 0],
                used: 12,
            }
        );
        assert_eq!(&stage[..12], &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12]);
        assert_eq!(stage[12], 0xAA);
    }

    #[test]
    fn stage_expert_swap_payload_with_nvfp4_global_scales() {
        let raws = [
            &[1u8, 2, 3, 4][..],
            &[5u8][..],
            &[6u8, 7, 8, 9][..],
            &[10u8][..],
        ];
        let mut stage = [0u8; 32];
        let gu_gs = [1.5f32, -2.25f32];
        let dn_gs = 0.75f32;
        let layout =
            stage_expert_swap_payload(&mut stage, raws, Some(&gu_gs[..]), Some(dn_gs)).unwrap();
        assert_eq!(
            layout,
            SwapStageLayout {
                offs: [0, 4, 5, 9, 10, 18],
                lens: [4, 1, 4, 1, 8, 4],
                used: 22,
            }
        );
        assert_eq!(&stage[0..4], &[1, 2, 3, 4]);
        assert_eq!(&stage[4..5], &[5]);
        assert_eq!(&stage[5..9], &[6, 7, 8, 9]);
        assert_eq!(&stage[9..10], &[10]);
        assert_eq!(&stage[10..14], &gu_gs[0].to_le_bytes());
        assert_eq!(&stage[14..18], &gu_gs[1].to_le_bytes());
        assert_eq!(&stage[18..22], &dn_gs.to_le_bytes());
    }

    #[test]
    fn stage_expert_swap_payload_rejects_undersized_buffer() {
        let raws = [&[0u8; 4][..], &[0u8; 4][..], &[0u8; 4][..], &[0u8; 4][..]];
        let mut stage = [0u8; 20];
        // 16 + 8 = 24 > 20
        assert!(stage_expert_swap_payload(&mut stage, raws, Some(&[1.0, 2.0][..]), None).is_err());
    }

    #[test]
    fn only_a_current_decision_can_stage_a_slot_row() {
        use crate::policy::residency::{
            ExpertResidencyConfig, ExpertResidencyTracker, SwapDecision,
        };

        let mut tracker = ExpertResidencyTracker::new(ExpertResidencyConfig {
            num_layers: 2,
            num_experts: 4,
            hot_capacity: 2,
            ..Default::default()
        })
        .unwrap();
        tracker.init_hot_order(1, &[0, 2]).unwrap();
        let dec = SwapDecision {
            layer_idx: 1,
            evict_expert: 2,
            promote_expert: 3,
            vram_slot: 1,
            evict_freq: 1,
            promote_freq: 9,
        };
        let mut scratch = Vec::new();
        let row = tracker.prepare_swap(&dec).unwrap().slot_row(&mut scratch);
        assert_eq!(row, &[0, -1, -1, 1]);
        assert_eq!(tracker.slot_of(1, 2).unwrap(), 1);
        assert_eq!(tracker.slot_of(1, 3).unwrap(), -1);
        tracker.commit_swap(&dec, true).unwrap();
        assert_eq!(tracker.slot_of(0, 1).unwrap(), 1);
        assert_eq!(tracker.slot_of(1, 3).unwrap(), 1);

        // The old owner is stale even when the new candidate is still cold.
        assert!(tracker
            .prepare_swap(&SwapDecision {
                promote_expert: 1,
                ..dec
            })
            .is_err());
        assert_eq!(tracker.slot_of(1, 1).unwrap(), -1);
        assert_eq!(tracker.stats(1).unwrap().prefill_promotions, 1);
        assert!(tracker
            .prepare_swap(&SwapDecision {
                evict_expert: 4,
                ..dec
            })
            .is_err());
        assert!(tracker
            .prepare_swap(&SwapDecision {
                promote_expert: 4,
                ..dec
            })
            .is_err());
        assert!(tracker
            .prepare_swap(&SwapDecision {
                layer_idx: 2,
                ..dec
            })
            .is_err());
        assert!(tracker
            .prepare_swap(&SwapDecision {
                vram_slot: -1,
                ..dec
            })
            .is_err());
    }

    #[test]
    fn slot_row_stage_offset_appends_wraps_and_rejects() {
        assert_eq!(
            slot_row_stage_offset(64, 40, 24).unwrap(),
            SlotRowStage::Append(40)
        );
        assert_eq!(
            slot_row_stage_offset(64, 41, 24).unwrap(),
            SlotRowStage::WrapZero
        );
        assert!(slot_row_stage_offset(16, 0, 24).is_err());
    }

    #[test]
    fn populate_slot_table_matches_tracker_across_layers() {
        use crate::policy::residency::{ExpertResidencyConfig, ExpertResidencyTracker};

        let mut tracker = ExpertResidencyTracker::new(ExpertResidencyConfig {
            num_layers: 2,
            num_experts: 6,
            hot_capacity: 2,
            ..ExpertResidencyConfig::default()
        })
        .unwrap();
        tracker.init_hot_order(0, &[1, 4, 0, 2, 3, 5]).unwrap();
        tracker.init_hot_order(1, &[2, 5, 0, 1, 3, 4]).unwrap();

        let table = populate_slot_table(&tracker, 2, 6).unwrap();
        assert_eq!(table, [-1, 0, -1, -1, 1, -1, -1, -1, 0, -1, -1, 1]);
    }
}
