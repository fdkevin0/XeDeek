//! Format-agnostic cold-expert byte layout ([`ExpertBlobLayout`]), host backing storage
//! (Heap or unlinked `O_TMPFILE` mmap), and MoNE compact sparse remap + novice vectors.
//!
//! Operates strictly on byte offsets and sizes derived from [`ExpertByteLens`] with zero
//! `ExpertQuant` branches.

use std::ops::Range;
use std::path::Path;

use xedeek_cpu::{CpuExpertView, Nvfp4ExpertView};
use xedeek_model_io::mone::MoneLayerMap;
use xedeek_sys::{TempFileMmap, TempFileMmapWriter};

use crate::causal_target::{align64, ExpertByteLens};
use crate::EngineError;

/// Format-agnostic byte layout for one routed expert's packed planes (`gu` + `dn`).
///
/// Derived purely from [`ExpertByteLens`] and optional global-scale byte sizes so Heap,
/// `TempFileMmap`, MoNE compact banks, and PCIe swap/wave staging never branch on `ExpertQuant`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct ExpertBlobLayout {
    /// Packed quantized weight payload sizes `[gu_qw_bytes, dn_qw_bytes]`.
    pub(crate) qw_bytes: [usize; 2],
    /// Group-scale payload sizes `[gu_sc_bytes, dn_sc_bytes]`.
    pub(crate) sc_bytes: [usize; 2],
    /// Per-tensor global-scale payload sizes `[gu_gs_bytes, dn_gs_bytes]` (`0` when absent).
    pub(crate) gs_bytes: [usize; 2],
}

impl ExpertBlobLayout {
    /// Builds a layout from packed weight/scale byte lengths plus optional global-scale bytes.
    #[inline]
    #[must_use]
    pub(crate) const fn from_lens(
        lens: ExpertByteLens,
        gu_gs_bytes: usize,
        dn_gs_bytes: usize,
    ) -> Self {
        Self {
            qw_bytes: [lens.gu_qw, lens.dn_qw],
            sc_bytes: [lens.gu_sc, lens.dn_sc],
            gs_bytes: [gu_gs_bytes, dn_gs_bytes],
        }
    }

    /// Builds a layout from packed weight/scale byte lengths with zero global-scale bytes.
    #[inline]
    #[must_use]
    pub(crate) const fn from_lens_no_gs(lens: ExpertByteLens) -> Self {
        Self::from_lens(lens, 0, 0)
    }

    /// Core 4 packed plane sizes `[gu_qw, gu_sc, dn_qw, dn_sc]` in bytes.
    #[inline]
    #[must_use]
    pub(crate) const fn core_plane_sizes(self) -> [usize; 4] {
        [
            self.qw_bytes[0],
            self.sc_bytes[0],
            self.qw_bytes[1],
            self.sc_bytes[1],
        ]
    }

    /// Combined byte size of the 4 core packed planes (`gu_qw + gu_sc + dn_qw + dn_sc`).
    #[inline]
    #[must_use]
    pub(crate) const fn total_core_bytes(self) -> usize {
        self.qw_bytes[0] + self.sc_bytes[0] + self.qw_bytes[1] + self.sc_bytes[1]
    }

    /// 6-plane byte sizes `[gu_qw, gu_sc, dn_qw, dn_sc, gu_gs, dn_gs]` matching swap order.
    #[inline]
    #[must_use]
    pub(crate) const fn swap_plane_sizes(self) -> [usize; 6] {
        [
            self.qw_bytes[0],
            self.sc_bytes[0],
            self.qw_bytes[1],
            self.sc_bytes[1],
            self.gs_bytes[0],
            self.gs_bytes[1],
        ]
    }

    /// 6-plane byte sizes `[gu_qw, gu_sc, gu_gs, dn_qw, dn_gs, dn_sc]` matching 2-bank PCIe wave order.
    #[inline]
    #[must_use]
    pub(crate) const fn wave_plane_sizes(self) -> [usize; 6] {
        [
            self.qw_bytes[0],
            self.sc_bytes[0],
            self.gs_bytes[0],
            self.qw_bytes[1],
            self.gs_bytes[1],
            self.sc_bytes[1],
        ]
    }

    /// Computes contiguous byte offsets and total length across the 6 swap planes.
    pub(crate) fn swap_offsets(self) -> Result<([usize; 6], usize), EngineError> {
        let lens = self.swap_plane_sizes();
        let (mut offs, mut used) = ([0usize; 6], 0usize);
        for (i, &len) in lens.iter().enumerate() {
            offs[i] = used;
            used = used.checked_add(len).ok_or_else(|| {
                EngineError::Runtime("expert swap staging length overflow".into())
            })?;
        }
        Ok((offs, used))
    }

    /// Computes 64-byte-aligned section ranges and total file size for a 6-section `TempFileMmap`.
    #[must_use]
    pub(crate) fn mmap_section_ranges(section_lens: [usize; 6]) -> ([Range<usize>; 6], usize) {
        let (mut ranges, mut off) = (std::array::from_fn(|_| 0..0usize), 0usize);
        for (i, len) in section_lens.into_iter().enumerate() {
            off = if i > 0 { align64(off) } else { off };
            ranges[i] = off..off + len;
            off = ranges[i].end;
        }
        (ranges, off)
    }

    #[inline]
    #[must_use]
    pub(crate) const fn gu_qw_u32(self) -> usize {
        self.qw_bytes[0] / 4
    }

    #[inline]
    #[must_use]
    pub(crate) const fn dn_qw_u32(self) -> usize {
        self.qw_bytes[1] / 4
    }

    #[inline]
    #[must_use]
    pub(crate) const fn gu_sc_f16(self) -> usize {
        self.sc_bytes[0] / 2
    }

    #[inline]
    #[must_use]
    pub(crate) const fn dn_sc_f16(self) -> usize {
        self.sc_bytes[1] / 2
    }
}

enum ColdExpertStorage {
    Heap([Vec<u32>; 2], [Vec<u16>; 2], [Vec<u8>; 2]),
    TmpFileMmap {
        mmap: TempFileMmap,
        ranges: [Range<usize>; 6],
    },
}

impl Default for ColdExpertStorage {
    fn default() -> Self {
        Self::Heap(Default::default(), Default::default(), Default::default())
    }
}

/// Host backing storage for cold routed experts of one MoE layer (heap or unlinked `O_TMPFILE` mmap).
#[derive(Default)]
pub struct HostLayerColdExperts {
    storage: ColdExpertStorage,
}

type ColdExpertSlices<'a> = (
    &'a [u32],
    &'a [u16],
    &'a [u8],
    &'a [u32],
    &'a [u16],
    &'a [u8],
);
type U8ColdPlanes<'a> = (&'a [u32], &'a [u8], &'a [u32], &'a [u8]);

impl HostLayerColdExperts {
    /// Moves owned heap vectors into [`HostLayerColdExperts`] with zero copies.
    #[must_use]
    pub fn from_heap(
        gu_qw: Vec<u32>,
        gu_sc: Vec<u16>,
        gu_nv_sc: Vec<u8>,
        dn_qw: Vec<u32>,
        dn_sc: Vec<u16>,
        dn_nv_sc: Vec<u8>,
    ) -> Self {
        Self {
            storage: ColdExpertStorage::Heap([gu_qw, dn_qw], [gu_sc, dn_sc], [gu_nv_sc, dn_nv_sc]),
        }
    }

    /// Moves owned native `MXFP4_G32` host expert vectors into [`HostLayerColdExperts`].
    #[must_use]
    pub fn from_mxfp4(w1_qw: Vec<u32>, w1_sc: Vec<u8>, w2_qw: Vec<u32>, w2_sc: Vec<u8>) -> Self {
        Self::from_heap(w1_qw, Vec::new(), w1_sc, w2_qw, Vec::new(), w2_sc)
    }

    /// Streams one layer's packed expert buffers into an unlinked `O_TMPFILE` mapping in `spill_dir`.
    pub fn from_tmpfile_mmap(
        spill_dir: &Path,
        gu_qw: &[u32],
        gu_sc: &[u16],
        gu_nv_sc: &[u8],
        dn_qw: &[u32],
        dn_sc: &[u16],
        dn_nv_sc: &[u8],
    ) -> Result<Self, EngineError> {
        let chunks: [&[u8]; 6] = [
            bytemuck::cast_slice(gu_qw),
            bytemuck::cast_slice(gu_sc),
            gu_nv_sc,
            bytemuck::cast_slice(dn_qw),
            bytemuck::cast_slice(dn_sc),
            dn_nv_sc,
        ];
        let (ranges, total) = ExpertBlobLayout::mmap_section_ranges(chunks.map(<[u8]>::len));
        let mut writer = TempFileMmapWriter::create(spill_dir, total)?;
        let dst = writer.as_mut_slice();
        for (range, bytes) in ranges.iter().zip(chunks) {
            dst[range.clone()].copy_from_slice(bytes);
        }
        Ok(Self {
            storage: ColdExpertStorage::TmpFileMmap {
                mmap: writer.seal()?,
                ranges,
            },
        })
    }

    #[must_use]
    #[cfg(test)]
    pub fn is_tmpfile_mmap(&self) -> bool {
        matches!(self.storage, ColdExpertStorage::TmpFileMmap { .. })
    }

    fn slices(&self) -> ColdExpertSlices<'_> {
        match &self.storage {
            ColdExpertStorage::Heap([gq, dq], [gs, ds], [gn, dn]) => (gq, gs, gn, dq, ds, dn),
            ColdExpertStorage::TmpFileMmap { mmap, ranges: r } => (
                bytemuck::cast_slice(&mmap[r[0].clone()]),
                bytemuck::cast_slice(&mmap[r[1].clone()]),
                &mmap[r[2].clone()],
                bytemuck::cast_slice(&mmap[r[3].clone()]),
                bytemuck::cast_slice(&mmap[r[4].clone()]),
                &mmap[r[5].clone()],
            ),
        }
    }

    /// Returns a zero-copy [`CpuExpertView`] for `expert_id` (`W4A16_G128` / `W3A16_G64`).
    pub fn view(
        &self,
        expert_id: usize,
        gu_qw_u32: usize,
        gu_sc_f16: usize,
        dn_qw_u32: usize,
        dn_sc_f16: usize,
    ) -> Result<CpuExpertView<'_>, EngineError> {
        let (gu_qw, gu_sc, _, dn_qw, dn_sc, _) = self.slices();
        Ok(CpuExpertView {
            gate_up_qw: slice_owned_expert(gu_qw, expert_id, gu_qw_u32, "gu_qw")?,
            gate_up_sc: slice_owned_expert(gu_sc, expert_id, gu_sc_f16, "gu_sc")?,
            down_qw: slice_owned_expert(dn_qw, expert_id, dn_qw_u32, "dn_qw")?,
            down_sc: slice_owned_expert(dn_sc, expert_id, dn_sc_f16, "dn_sc")?,
        })
    }

    /// Returns raw byte slices `[gu_qw, gu_sc, dn_qw, dn_sc]` for `eid` using `layout`.
    pub(crate) fn view_raw_bytes_layout(
        &self,
        eid: usize,
        layout: ExpertBlobLayout,
    ) -> Result<[&[u8]; 4], EngineError> {
        let (gq, gs, gns, dq, ds, dns) = self.slices();
        let (gs_b, ds_b) = (
            if gns.is_empty() {
                bytemuck::cast_slice(gs)
            } else {
                gns
            },
            if dns.is_empty() {
                bytemuck::cast_slice(ds)
            } else {
                dns
            },
        );
        let sizes = layout.core_plane_sizes();
        Ok([
            slice_owned_expert(bytemuck::cast_slice(gq), eid, sizes[0], "gu_qw")?,
            slice_owned_expert(gs_b, eid, sizes[1], "gu_sc")?,
            slice_owned_expert(bytemuck::cast_slice(dq), eid, sizes[2], "dn_qw")?,
            slice_owned_expert(ds_b, eid, sizes[3], "dn_sc")?,
        ])
    }

    /// Returns raw byte slices `[gu_qw, gu_sc, dn_qw, dn_sc]` for `eid` across all formats.
    pub(crate) fn view_raw_bytes(
        &self,
        eid: usize,
        lens: ExpertByteLens,
    ) -> Result<[&[u8]; 4], EngineError> {
        self.view_raw_bytes_layout(eid, ExpertBlobLayout::from_lens_no_gs(lens))
    }

    pub(super) fn view_u8_planes(
        &self,
        eid: usize,
        layout: ExpertBlobLayout,
    ) -> Result<U8ColdPlanes<'_>, EngineError> {
        let (gq, _, gs, dq, _, ds) = self.slices();
        Ok((
            slice_owned_expert(gq, eid, layout.gu_qw_u32(), "gu_qw")?,
            slice_owned_expert(gs, eid, layout.sc_bytes[0], "gu_sc")?,
            slice_owned_expert(dq, eid, layout.dn_qw_u32(), "dn_qw")?,
            slice_owned_expert(ds, eid, layout.sc_bytes[1], "dn_sc")?,
        ))
    }

    pub(crate) fn view_nvfp4(
        &self,
        expert_id: usize,
        lens: ExpertByteLens,
        (gate_s2, up_s2, down_s2): (f32, f32, f32),
    ) -> Result<Nvfp4ExpertView<'_>, EngineError> {
        let (gate_up_qw, gate_up_sc, down_qw, down_sc) =
            self.view_u8_planes(expert_id, ExpertBlobLayout::from_lens_no_gs(lens))?;
        Ok(Nvfp4ExpertView {
            gate_up_qw,
            gate_up_sc,
            gate_s2,
            up_s2,
            down_qw,
            down_sc,
            down_s2,
        })
    }
}

/// Per-layer MoNE sparse expert remap + optional FP32 novice vectors (`[pruned_count * hidden]`).
///
/// `entry_by_orig[orig_eid]` encodes:
/// - `>= 0`: compact retained expert index in `0..retained_count` inside `HostLayerColdExperts`,
/// - `< 0`: pruned expert whose novice index is `(-entry - 1)` in `0..pruned_count`.
#[derive(Clone, Debug)]
pub(crate) struct MoneLayerCold {
    entry_by_orig: Vec<i32>,
    novices_f32: Vec<f32>,
    hidden: usize,
}

impl MoneLayerCold {
    /// Builds a [`MoneLayerCold`] table from a validated [`MoneLayerMap`] and optional novice vectors.
    pub(crate) fn new(
        map: &MoneLayerMap,
        novices_f32: Option<Vec<f32>>,
        hidden: usize,
    ) -> Result<Self, EngineError> {
        let entry_by_orig = map.compact_by_orig().to_vec();
        let novices_f32 = match novices_f32 {
            Some(v) => {
                let expected = map.pruned_count().saturating_mul(hidden);
                if v.len() != expected {
                    return Err(EngineError::Runtime(format!(
                        "MoNE novices_f32 len {} != expected {} ({}x{hidden})",
                        v.len(),
                        expected,
                        map.pruned_count()
                    )));
                }
                v
            }
            None => Vec::new(),
        };
        Ok(Self {
            entry_by_orig,
            novices_f32,
            hidden,
        })
    }

    /// Maps an original router expert ID to its compact bank index (`0..retained_count`).
    pub(crate) fn compact_of(&self, orig_eid: usize) -> Result<usize, EngineError> {
        let entry = self
            .entry_by_orig
            .get(orig_eid)
            .copied()
            .ok_or_else(|| EngineError::Runtime(format!("MoNE expert id {orig_eid} OOB")))?;
        if entry < 0 {
            return Err(EngineError::Runtime(format!(
                "MoNE pruned novice expert {orig_eid} has no MLP weights"
            )));
        }
        Ok(entry as usize)
    }

    /// Returns `Some(novice_vec)` (or `Some(&[])` for zero-novice) when `orig_eid` is pruned.
    pub(crate) fn novice_vec(&self, orig_eid: usize) -> Option<&[f32]> {
        let entry = self.entry_by_orig.get(orig_eid).copied()?;
        if entry >= 0 {
            return None;
        }
        if self.novices_f32.is_empty() {
            return Some(&[]);
        }
        let nov_idx = (-entry - 1) as usize;
        let off = nov_idx * self.hidden;
        Some(&self.novices_f32[off..off + self.hidden])
    }
}

/// Borrowed cold-expert view source combining [`HostLayerColdExperts`], [`ExpertBlobLayout`],
/// global scales, and optional MoNE compact remap + novice vectors.
#[derive(Clone, Copy)]
pub(crate) struct HostColdLayerSource<'a> {
    pub(super) host: &'a HostLayerColdExperts,
    pub(super) layout: ExpertBlobLayout,
    pub(super) lens: ExpertByteLens,
    pub(super) gu_gs: &'a [f32],
    pub(super) dn_gs: &'a [f32],
    pub(super) mone: Option<&'a MoneLayerCold>,
}

impl<'a> HostColdLayerSource<'a> {
    #[must_use]
    pub(crate) const fn new(
        host: &'a HostLayerColdExperts,
        lens: ExpertByteLens,
        gu_gs: &'a [f32],
        dn_gs: &'a [f32],
    ) -> Self {
        Self {
            host,
            layout: ExpertBlobLayout::from_lens_no_gs(lens),
            lens,
            gu_gs,
            dn_gs,
            mone: None,
        }
    }

    #[must_use]
    pub(crate) const fn with_mone(mut self, mone: Option<&'a MoneLayerCold>) -> Self {
        self.mone = mone;
        self
    }

    #[inline]
    pub(crate) fn bank_index(&self, eid: usize) -> Result<usize, EngineError> {
        match self.mone {
            Some(m) => m.compact_of(eid),
            None => Ok(eid),
        }
    }
}

fn slice_owned_expert<'a, T>(
    buf: &'a [T],
    expert_id: usize,
    per: usize,
    name: &str,
) -> Result<&'a [T], EngineError> {
    let start = expert_id
        .checked_mul(per)
        .and_then(|s| s.checked_add(per).map(|e| (s, e)))
        .ok_or_else(|| {
            EngineError::Runtime(format!(
                "cold expert {name} overflow (eid={expert_id}, stride={per})"
            ))
        })?;
    buf.get(start.0..start.1).ok_or_else(|| {
        EngineError::Runtime(format!(
            "cold expert {name} OOB: {}..{} > {} (eid={expert_id})",
            start.0,
            start.1,
            buf.len()
        ))
    })
}

#[cfg(test)]
mod tests {
    use super::{ExpertBlobLayout, HostLayerColdExperts};
    use crate::causal_target::ExpertByteLens;

    #[test]
    fn expert_blob_layout_derives_swap_wave_and_mmap_offsets_without_quant_branches() {
        let lens = ExpertByteLens {
            gu_qw: 64,
            gu_sc: 8,
            dn_qw: 32,
            dn_sc: 4,
        };
        let layout = ExpertBlobLayout::from_lens(lens, 8, 4);
        assert_eq!(layout.core_plane_sizes(), [64, 8, 32, 4]);
        assert_eq!(layout.total_core_bytes(), 108);
        assert_eq!(layout.swap_plane_sizes(), [64, 8, 32, 4, 8, 4]);
        assert_eq!(layout.wave_plane_sizes(), [64, 8, 8, 32, 4, 4]);
        let (offs, total) = layout.swap_offsets().unwrap();
        assert_eq!(offs, [0, 64, 72, 104, 108, 116]);
        assert_eq!(total, 120);

        let (ranges, mmap_total) = ExpertBlobLayout::mmap_section_ranges([10, 4, 0, 12, 2, 1]);
        assert_eq!(ranges[0], 0..10);
        assert_eq!(ranges[1], 64..68);
        assert_eq!(ranges[2], 128..128);
        assert_eq!(ranges[3], 128..140);
        assert_eq!(ranges[4], 192..194);
        assert_eq!(ranges[5], 256..257);
        assert_eq!(mmap_total, 257);
    }

    #[test]
    fn owned_cold_expert_view_rejects_oob_and_overflow_without_panicking() {
        let cold = HostLayerColdExperts::from_heap(
            vec![1, 2, 3, 4],
            vec![5, 6],
            Vec::new(),
            vec![7, 8],
            vec![9, 10],
            Vec::new(),
        );
        assert!(!cold.is_tmpfile_mmap());
        let ok = cold.view(0, 2, 1, 1, 1).unwrap();
        assert_eq!(ok.gate_up_qw, &[1, 2]);
        assert_eq!(ok.down_sc, &[9]);

        assert!(cold.view(2, 2, 1, 1, 1).is_err());
        assert!(cold.view(usize::MAX, 2, 1, 1, 1).is_err());
    }

    #[test]
    fn tmpfile_mmap_cold_expert_view_matches_heap_and_leaves_zero_files() {
        let dir = tempfile::tempdir().unwrap();
        let cold = HostLayerColdExperts::from_tmpfile_mmap(
            dir.path(),
            &[1, 2, 3, 4],
            &[5, 6],
            &[11, 12],
            &[7, 8],
            &[9, 10],
            &[13, 14],
        )
        .unwrap();
        assert!(cold.is_tmpfile_mmap());
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 0);

        let v0 = cold.view(0, 2, 1, 1, 1).unwrap();
        assert_eq!(v0.gate_up_qw, &[1, 2]);
        assert_eq!(v0.gate_up_sc, &[5]);
        assert_eq!(v0.down_qw, &[7]);
        assert_eq!(v0.down_sc, &[9]);

        let v1 = cold.view(1, 2, 1, 1, 1).unwrap();
        assert_eq!(v1.gate_up_qw, &[3, 4]);
        assert_eq!(v1.gate_up_sc, &[6]);
        assert_eq!(v1.down_qw, &[8]);
        assert_eq!(v1.down_sc, &[10]);

        let nv_lens = ExpertByteLens {
            gu_qw: 8,
            gu_sc: 1,
            dn_qw: 4,
            dn_sc: 1,
        };
        let nv1 = cold.view_nvfp4(1, nv_lens, (0.5, 0.25, 0.75)).unwrap();
        assert_eq!(nv1.gate_up_qw, &[3, 4]);
        assert_eq!(nv1.gate_up_sc, &[12]);
        assert_eq!(nv1.down_qw, &[8]);
        assert_eq!(nv1.down_sc, &[14]);

        let raw = cold.view_raw_bytes(1, nv_lens).unwrap();
        assert_eq!(raw[1], &[12]);
        assert_eq!(raw[3], &[14]);

        drop(cold);
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 0);
    }
}
