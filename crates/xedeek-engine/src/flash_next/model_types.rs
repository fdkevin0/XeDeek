//! Data structures, arena sub-slices, and loaded runtime state for
//! the heterogeneous `Qwen3.8-Flash-Next` engine.

use std::ops::Range;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use crate::policy::ExpertResidencyTracker;
use xedeek_core::quant::kv_q4::KvQuantMode;
use xedeek_core::ModelConfig;
use xedeek_cpu_moe::{CpuExpertView, CpuMoeEngine, TempFileMmap, TempFileMmapWriter};
use xedeek_l0::{
    DeviceArena, DeviceBuffer, Event, KernelCatalog, L0Context, L0Runtime, PinnedHostBuffer,
};

use crate::causal_target::{DenseNvfp4SeqBuf, ExpertByteLens, ExpertQuant, Nvfp4ColdExpertView};
pub use crate::flash_next::model_config_types::{
    ColdExpertBackingOverride, DevSlice, DynamicHcDeviceWeights, FlashNextLoadOptions,
    LinearWeight, PleRamQuant, WeightQuant, MAX_FLASH_NEXT_BATCH_SIZE,
};
use crate::flash_next::prep::kv_paged::{KvPageLayout, KvSlotAllocator};
use crate::flash_next::prep::ple_table::{PleCache, PleMetaBlob, PleTableBacking};
use crate::flash_next::prep::qsa_cold_pool::QsaColdBlockPool;
use crate::flash_next::prep::sparse_slot_cache::HostSparseKvSlotCache;
use crate::flash_next::step_metrics::{EngineStepTracker, PrecomputedStepBytes};
use crate::kv::paged::MultiSlotPagePool;
use crate::moe::{
    ColdExpertSource, ColdMoeSpec, HotExpertSlices, MoeActivation, PrefillMoeScratch,
    SIZEOF_LBL_MOE_WAVE_META, SIZEOF_PREFILL_MOE_META,
};
use crate::policy::hot_order::save_persisted_hot_order;
use crate::EngineError;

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
        let (h_bytes, a) = (want_w * hidden * 2, |n| rt.alloc_pinned_aligned(n));
        Ok(Self {
            cap_w: want_w,
            x_hc: a(h_bytes * 4)?,
            x_norm: a(h_bytes)?,
            shared_out: a(h_bytes)?,
            hot_out: a(h_bytes)?,
            y_cpu: a(h_bytes)?,
            mlp_post: a(want_w * 16)?,
            shared_hc_post: a(want_w * 16)?,
            routed_ids: a(want_w * top_k * 4)?,
            routed_wts: a(want_w * top_k * 4)?,
            routed_keff: a(want_w * 4)?,
            h_hot_meta: [a(SIZEOF_PREFILL_MOE_META)?, a(SIZEOF_PREFILL_MOE_META)?],
            h_wave_meta: [a(SIZEOF_LBL_MOE_WAVE_META)?, a(SIZEOF_LBL_MOE_WAVE_META)?],
            hot_meta_ev: [ev_pool.create_event()?, ev_pool.create_event()?],
            clamped_toks: vec![0; want_w],
            chunk_has_hot: vec![false; want_w.div_ceil(chunk_cap)],
        })
    }
}

/// Per-tensor FP32 global scale defaulting to `1.0`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct GlobalScale(pub(crate) f32);

impl Default for GlobalScale {
    fn default() -> Self {
        Self(1.0)
    }
}

/// Pre-sublayer norm, static Hyper-Connections vectors, and optional Dynamic HC-4 weights.
#[derive(Debug, Clone, Copy, Default)]
pub struct HcLayerWeights {
    pub(crate) norm: DevSlice,
    pub(crate) hc_pre: DevSlice,
    pub(crate) hc_post: DevSlice,
    pub(crate) hc_res: DevSlice,
    pub(crate) dhc: DynamicHcDeviceWeights,
}

impl HcLayerWeights {
    /// Returns `true` when Dynamic Hyper-Connections (`DHC`) is active for this sublayer.
    #[inline]
    #[must_use]
    pub(crate) const fn is_dhc_active(&self) -> bool {
        self.dhc.active
    }

    /// Returns the active post-injection scale address (`ws_hc_post` for DHC, static `hc_post` otherwise).
    #[inline]
    #[must_use]
    pub(crate) const fn post_addr(&self, ws_hc_post: DevSlice) -> u64 {
        if self.dhc.active {
            ws_hc_post.addr
        } else {
            self.hc_post.addr
        }
    }

    /// Returns the per-token FP32 stride for the active post-injection vector (`4` for DHC, `0` for broadcast static).
    #[inline]
    #[must_use]
    pub(crate) const fn post_stride(&self) -> i32 {
        if self.dhc.active {
            4
        } else {
            0
        }
    }
}

/// Device weight and recurrent state slices for a Gated DeltaNet (`GDN`) token-mixer layer.
#[derive(Debug, Clone, Default)]
pub struct GdnLayerDeviceWeights {
    pub(crate) gdn_idx: usize,
    pub(crate) qkv: LinearWeight,
    pub(crate) z: Option<LinearWeight>,
    pub(crate) a_w: DevSlice,
    pub(crate) b_w: DevSlice,
    pub(crate) conv_w: DevSlice,
    pub(crate) a_log: DevSlice,
    pub(crate) dt_bias: DevSlice,
    pub(crate) norm_w: DevSlice,
    pub(crate) out: LinearWeight,
    pub(crate) conv_state: DevSlice,
    pub(crate) rec_state: DevSlice,
}

impl GdnLayerDeviceWeights {
    /// Returns `true` when this GDN layer has a device-resident `in_proj_z` gate projection.
    #[inline]
    #[must_use]
    pub(crate) const fn has_z_proj(&self) -> bool {
        self.z.is_some()
    }
}

/// Device weight and indexer state slices for a Quadratic Sparse Attention (`QSA`) token-mixer layer.
#[derive(Debug, Clone, Default)]
pub struct QsaLayerDeviceWeights {
    pub(crate) qsa_idx: usize,
    pub(crate) qkv_quant: WeightQuant,
    pub(crate) qkv_w: DevSlice,
    pub(crate) qkv_s: DevSlice,
    pub(crate) qkv_gs: [GlobalScale; 3],
    pub(crate) gate_concat: bool,
    pub(crate) idx_concat: bool,
    pub(crate) gate_quant: WeightQuant,
    pub(crate) gate_w: DevSlice,
    pub(crate) gate_s: DevSlice,
    pub(crate) gate_gs: GlobalScale,
    pub(crate) q_norm: DevSlice,
    pub(crate) k_norm: DevSlice,
    pub(crate) o_proj: LinearWeight,
    pub(crate) idx_qk_quant: WeightQuant,
    pub(crate) idx_qk_w: DevSlice,
    pub(crate) idx_qk_s: DevSlice,
    pub(crate) idx_qk_gs: GlobalScale,
    pub(crate) idx_q_norm: DevSlice,
    pub(crate) idx_k_norm: DevSlice,
    pub(crate) idx_wt: DevSlice,
    pub(crate) k_idx_cache: DevSlice,
}

impl QsaLayerDeviceWeights {
    /// Returns `true` when this QSA layer has an attention output gate weight slice.
    #[inline]
    #[must_use]
    pub(crate) const fn has_gate_proj(&self) -> bool {
        self.gate_w.addr != 0
    }

    /// Returns `true` when this QSA layer has a sparse indexer QK projection slice.
    #[inline]
    #[must_use]
    pub(crate) const fn has_indexer(&self) -> bool {
        self.idx_qk_w.addr != 0
    }

    /// Returns `true` when this QSA layer has a compressed indexer key cache slice in VRAM.
    #[inline]
    #[must_use]
    pub(crate) const fn has_k_idx_cache(&self) -> bool {
        self.k_idx_cache.addr != 0
    }
}

/// Orthogonal token-mixer device weights for one transformer layer (`GDN` or `QSA`).
///
/// Enforces at compile time that a layer owns either GDN recurrent weights/state or QSA
/// attention/indexer weights/state — eliminating `is_gdn` flag gating, `-1` index
/// sentinels, and dead null `DevSlice` fields on the inactive branch.
#[derive(Debug, Clone)]
pub enum TokenMixerDeviceWeights {
    /// Gated DeltaNet linear-attention / recurrent layer.
    Gdn(GdnLayerDeviceWeights),
    /// Quadratic Sparse Attention (`QSA` / GQA) layer.
    Qsa(QsaLayerDeviceWeights),
}

impl TokenMixerDeviceWeights {
    /// Borrows the GDN weights if this layer is a GDN layer.
    #[inline]
    #[must_use]
    pub(crate) const fn as_gdn(&self) -> Option<&GdnLayerDeviceWeights> {
        match self {
            Self::Gdn(gdn) => Some(gdn),
            Self::Qsa(_) => None,
        }
    }

    /// Borrows the QSA weights if this layer is a QSA layer.
    #[inline]
    #[must_use]
    pub(crate) const fn as_qsa(&self) -> Option<&QsaLayerDeviceWeights> {
        match self {
            Self::Qsa(qsa) => Some(qsa),
            Self::Gdn(_) => None,
        }
    }

    /// Returns the mixer output projection [`LinearWeight`] (`gdn.out` or `qsa.o_proj`).
    #[inline]
    #[must_use]
    pub(crate) const fn out_proj(&self) -> &LinearWeight {
        match self {
            Self::Gdn(gdn) => &gdn.out,
            Self::Qsa(qsa) => &qsa.o_proj,
        }
    }
}

/// Device weight slices for an optional MoE shared expert.
#[derive(Debug, Clone, Copy, Default)]
pub struct SharedExpertWeights {
    pub(crate) gu_quant: WeightQuant,
    pub(crate) gu_w: DevSlice,
    pub(crate) gu_s: DevSlice,
    pub(crate) gu_gs: DevSlice,
    pub(crate) dn: LinearWeight,
    pub(crate) gate_w: DevSlice,
}

impl SharedExpertWeights {
    /// Returns `true` when the shared expert gate+up weight slice is populated (`gu_w.addr != 0`).
    #[inline]
    #[must_use]
    pub(crate) const fn is_present(&self) -> bool {
        self.gu_w.addr != 0
    }

    /// Returns `true` when a scalar sigmoid shared-expert gate weight slice is populated.
    #[inline]
    #[must_use]
    pub(crate) const fn has_gate(&self) -> bool {
        self.gate_w.addr != 0
    }
}

/// Device weight and recurrent state slices for one transformer layer.
#[derive(Debug, Clone)]
pub struct LayerDeviceWeights {
    pub(crate) attn_hc: HcLayerWeights,
    pub(crate) mlp_hc: HcLayerWeights,
    pub(crate) mixer: TokenMixerDeviceWeights,
    pub(crate) shared_expert: Option<SharedExpertWeights>,
    pub(crate) router_w: DevSlice,
    pub(crate) router_bias: DevSlice,
    pub(crate) hot_experts: HotExpertSlices,
}

impl LayerDeviceWeights {
    /// Constructs a GDN layer with default HC/MoE slices and the supplied GDN mixer weights.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn new_gdn(gdn: GdnLayerDeviceWeights) -> Self {
        Self {
            attn_hc: HcLayerWeights::default(),
            mlp_hc: HcLayerWeights::default(),
            mixer: TokenMixerDeviceWeights::Gdn(gdn),
            shared_expert: None,
            router_w: DevSlice::null(),
            router_bias: DevSlice::null(),
            hot_experts: HotExpertSlices::default(),
        }
    }

    /// Constructs a QSA layer with default HC/MoE slices and the supplied QSA mixer weights.
    #[cfg(test)]
    #[must_use]
    pub(crate) fn new_qsa(qsa: QsaLayerDeviceWeights) -> Self {
        Self {
            attn_hc: HcLayerWeights::default(),
            mlp_hc: HcLayerWeights::default(),
            mixer: TokenMixerDeviceWeights::Qsa(qsa),
            shared_expert: None,
            router_w: DevSlice::null(),
            router_bias: DevSlice::null(),
            hot_experts: HotExpertSlices::default(),
        }
    }

    /// Borrows the GDN mixer weights if this is a GDN layer.
    #[inline]
    #[must_use]
    pub(crate) const fn gdn(&self) -> Option<&GdnLayerDeviceWeights> {
        self.mixer.as_gdn()
    }

    /// Borrows the QSA mixer weights if this is a QSA layer.
    #[inline]
    #[must_use]
    pub(crate) const fn qsa(&self) -> Option<&QsaLayerDeviceWeights> {
        self.mixer.as_qsa()
    }

    /// Borrows the active shared expert weights if configured and non-null.
    #[inline]
    #[must_use]
    pub(crate) fn shared_expert(&self) -> Option<&SharedExpertWeights> {
        self.shared_expert.as_ref().filter(|sh| sh.is_present())
    }

    /// Returns the 6 device-resident hot-expert slices for this layer.
    #[inline]
    #[must_use]
    pub(crate) const fn hot_slices(&self) -> HotExpertSlices {
        self.hot_experts
    }
}

pub(crate) enum RoutedExperts {
    Hybrid(HostLayerColdExperts),
    Direct {
        hot: HotExpertSlices,
        cold: PinnedHostBuffer,
    },
}

impl RoutedExperts {
    pub(crate) const fn host(&self) -> Option<&HostLayerColdExperts> {
        match self {
            Self::Hybrid(host) => Some(host),
            Self::Direct { .. } => None,
        }
    }
}

enum ColdExpertStorage {
    Heap {
        gu_qw: Vec<u32>,
        gu_sc: Vec<u16>,
        gu_nv_sc: Vec<u8>,
        dn_qw: Vec<u32>,
        dn_sc: Vec<u16>,
        dn_nv_sc: Vec<u8>,
    },
    TmpFileMmap {
        mmap: TempFileMmap,
        gu_qw: Range<usize>,
        gu_sc: Range<usize>,
        gu_nv_sc: Range<usize>,
        dn_qw: Range<usize>,
        dn_sc: Range<usize>,
        dn_nv_sc: Range<usize>,
    },
}

impl Default for ColdExpertStorage {
    fn default() -> Self {
        Self::Heap {
            gu_qw: Vec::new(),
            gu_sc: Vec::new(),
            gu_nv_sc: Vec::new(),
            dn_qw: Vec::new(),
            dn_sc: Vec::new(),
            dn_nv_sc: Vec::new(),
        }
    }
}

/// Host backing storage for cold routed experts of one MoE layer.
///
/// Backed either by owned heap vectors (when cold experts fit comfortably in host RAM)
/// or by a single unlinked `O_TMPFILE` read-only mapping (`MADV_RANDOM`, 64-byte aligned
/// sub-regions) when total cold-expert size exceeds the host RAM threshold.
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
            storage: ColdExpertStorage::Heap {
                gu_qw,
                gu_sc,
                gu_nv_sc,
                dn_qw,
                dn_sc,
                dn_nv_sc,
            },
        }
    }

    /// Streams one layer's packed expert buffers into a single unlinked `O_TMPFILE` mapping
    /// inside `spill_dir`, seals it read-only (`MADV_RANDOM`), and closes the file descriptor.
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
        let mut ranges = std::array::from_fn(|_| 0..0usize);
        let mut off = 0usize;
        for (i, bytes) in chunks.iter().enumerate() {
            if i > 0 {
                off = align64(off);
            }
            ranges[i] = off..off + bytes.len();
            off = ranges[i].end;
        }
        let mut writer = TempFileMmapWriter::create(spill_dir, off)?;
        let dst = writer.as_mut_slice();
        for (range, bytes) in ranges.iter().zip(chunks) {
            dst[range.clone()].copy_from_slice(bytes);
        }
        let [r_gu_qw, r_gu_sc, r_gu_nv_sc, r_dn_qw, r_dn_sc, r_dn_nv_sc] = ranges;
        Ok(Self {
            storage: ColdExpertStorage::TmpFileMmap {
                mmap: writer.seal()?,
                gu_qw: r_gu_qw,
                gu_sc: r_gu_sc,
                gu_nv_sc: r_gu_nv_sc,
                dn_qw: r_dn_qw,
                dn_sc: r_dn_sc,
                dn_nv_sc: r_dn_nv_sc,
            },
        })
    }

    /// Returns `true` when this layer's cold experts are backed by an unlinked `O_TMPFILE` mmap.
    #[must_use]
    #[cfg(test)]
    pub fn is_tmpfile_mmap(&self) -> bool {
        matches!(self.storage, ColdExpertStorage::TmpFileMmap { .. })
    }

    fn slices(&self) -> ColdExpertSlices<'_> {
        match &self.storage {
            ColdExpertStorage::Heap {
                gu_qw,
                gu_sc,
                gu_nv_sc,
                dn_qw,
                dn_sc,
                dn_nv_sc,
            } => (gu_qw, gu_sc, gu_nv_sc, dn_qw, dn_sc, dn_nv_sc),
            ColdExpertStorage::TmpFileMmap {
                mmap,
                gu_qw,
                gu_sc,
                gu_nv_sc,
                dn_qw,
                dn_sc,
                dn_nv_sc,
            } => (
                bytemuck::cast_slice(&mmap[gu_qw.clone()]),
                bytemuck::cast_slice(&mmap[gu_sc.clone()]),
                &mmap[gu_nv_sc.clone()],
                bytemuck::cast_slice(&mmap[dn_qw.clone()]),
                bytemuck::cast_slice(&mmap[dn_sc.clone()]),
                &mmap[dn_nv_sc.clone()],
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

    /// Returns a zero-copy [`CpuExpertView`] for `expert_id` using [`ExpertByteLens`].
    pub(crate) fn view_with_lens(
        &self,
        expert_id: usize,
        lens: ExpertByteLens,
    ) -> Result<CpuExpertView<'_>, EngineError> {
        self.view(
            expert_id,
            lens.gu_qw_u32(),
            lens.gu_sc_f16(),
            lens.dn_qw_u32(),
            lens.dn_sc_f16(),
        )
    }

    /// Returns raw byte slices `[gu_qw, gu_sc, dn_qw, dn_sc]` for `expert_id` across all expert formats.
    pub(crate) fn view_raw_bytes(
        &self,
        expert_id: usize,
        lens: ExpertByteLens,
    ) -> Result<[&[u8]; 4], EngineError> {
        let (gu_qw, gu_sc, gu_nv_sc, dn_qw, dn_sc, dn_nv_sc) = self.slices();
        let gu_sc_all = if gu_nv_sc.is_empty() {
            bytemuck::cast_slice(gu_sc)
        } else {
            gu_nv_sc
        };
        let dn_sc_all = if dn_nv_sc.is_empty() {
            bytemuck::cast_slice(dn_sc)
        } else {
            dn_nv_sc
        };
        Ok([
            slice_owned_expert(bytemuck::cast_slice(gu_qw), expert_id, lens.gu_qw, "gu_qw")?,
            slice_owned_expert(gu_sc_all, expert_id, lens.gu_sc, "gu_sc")?,
            slice_owned_expert(bytemuck::cast_slice(dn_qw), expert_id, lens.dn_qw, "dn_qw")?,
            slice_owned_expert(dn_sc_all, expert_id, lens.dn_sc, "dn_sc")?,
        ])
    }

    /// Returns a zero-copy [`Nvfp4ColdExpertView`] for `expert_id`.
    pub(crate) fn view_nvfp4(
        &self,
        expert_id: usize,
        lens: ExpertByteLens,
        gate_s2: f32,
        up_s2: f32,
        down_s2: f32,
    ) -> Result<Nvfp4ColdExpertView<'_>, EngineError> {
        let (gu_qw, _, gu_nv_sc, dn_qw, _, dn_nv_sc) = self.slices();
        Ok(Nvfp4ColdExpertView {
            gate_up_qw: slice_owned_expert(gu_qw, expert_id, lens.gu_qw_u32(), "gu_qw")?,
            gate_up_sc: slice_owned_expert(gu_nv_sc, expert_id, lens.gu_sc, "gu_sc")?,
            gate_s2,
            up_s2,
            down_qw: slice_owned_expert(dn_qw, expert_id, lens.dn_qw_u32(), "dn_qw")?,
            down_sc: slice_owned_expert(dn_nv_sc, expert_id, lens.dn_sc, "dn_sc")?,
            down_s2,
        })
    }
}

/// Borrowed cold-expert view source combining one layer's [`HostLayerColdExperts`],
/// [`ExpertByteLens`], and optional per-expert NVFP4 global scales.
#[derive(Clone, Copy)]
pub(crate) struct HostColdLayerSource<'a> {
    host: &'a HostLayerColdExperts,
    lens: ExpertByteLens,
    gu_gs: &'a [f32],
    dn_gs: &'a [f32],
}

impl<'a> HostColdLayerSource<'a> {
    #[inline]
    #[must_use]
    pub(crate) const fn new(
        host: &'a HostLayerColdExperts,
        lens: ExpertByteLens,
        gu_gs: &'a [f32],
        dn_gs: &'a [f32],
    ) -> Self {
        Self {
            host,
            lens,
            gu_gs,
            dn_gs,
        }
    }
}

impl<'a> ColdExpertSource<'a> for HostColdLayerSource<'a> {
    fn cpu_view(&self, eid: usize) -> Result<CpuExpertView<'a>, EngineError> {
        self.host.view_with_lens(eid, self.lens)
    }

    fn nvfp4_view(&self, eid: usize) -> Result<Nvfp4ColdExpertView<'a>, EngineError> {
        let [gate_s2, up_s2] = self
            .gu_gs
            .get(eid * 2..eid * 2 + 2)
            .map_or([1.0, 1.0], |s| [s[0], s[1]]);
        let down_s2 = self.dn_gs.get(eid).copied().unwrap_or(1.0);
        self.host
            .view_nvfp4(eid, self.lens, gate_s2, up_s2, down_s2)
    }
}

fn slice_owned_expert<'a, T>(
    buf: &'a [T],
    expert_id: usize,
    per: usize,
    name: &str,
) -> Result<&'a [T], EngineError> {
    let start = expert_id.checked_mul(per).ok_or_else(|| {
        EngineError::Runtime(format!(
            "cold expert {name} offset overflow (expert_id={expert_id}, stride={per})"
        ))
    })?;
    let end = start.checked_add(per).ok_or_else(|| {
        EngineError::Runtime(format!(
            "cold expert {name} end overflow (expert_id={expert_id}, stride={per})"
        ))
    })?;
    buf.get(start..end).ok_or_else(|| {
        EngineError::Runtime(format!(
            "cold expert {name} out of bounds: {start}..{end} > {} (expert_id={expert_id})",
            buf.len()
        ))
    })
}

/// Per-QSA-layer VRAM paged KV cache buffers.
pub struct QsaLayerKvBuffers {
    pub(crate) k_pages: DeviceBuffer,
    pub(crate) v_pages: DeviceBuffer,
    pub(crate) k_scales: DeviceBuffer,
    pub(crate) v_scales: DeviceBuffer,
}

impl QsaLayerKvBuffers {
    pub(crate) fn paged_bufs(&self, page_table: u64) -> xedeek_l0::PagedKvBufs {
        xedeek_l0::PagedKvBufs {
            k_pages: self.k_pages.device_addr(),
            k_scales: self.k_scales.device_addr(),
            v_pages: self.v_pages.device_addr(),
            v_scales: self.v_scales.device_addr(),
            page_table,
        }
    }
}

/// Optional host-pinned sparse KV mirror used when `max_ctx > qsa_vram_cap_tokens`.
pub struct QsaHostSparseKv {
    pub(crate) host_layout: KvPageLayout,
    pub(crate) host_cap_tokens: usize,
    pub(crate) host_k_pages: Vec<PinnedHostBuffer>,
    pub(crate) host_v_pages: Vec<PinnedHostBuffer>,
    pub(crate) host_k_scales: Vec<PinnedHostBuffer>,
    pub(crate) host_v_scales: Vec<PinnedHostBuffer>,
    pub(crate) d_host_page_table: DeviceBuffer,
    /// Optional read page-table (`vram_cap_pages + window_pages`) when NVMe cold streaming is active.
    pub(crate) d_read_page_table: Option<DeviceBuffer>,
    /// Optional NVMe cold KV block pool (`Some` when `max_ctx > qsa_nvme_threshold_tokens`).
    pub(crate) cold_pool: Option<QsaColdBlockPool>,
    pub(crate) stage_k_pages: PinnedHostBuffer,
    pub(crate) stage_v_pages: PinnedHostBuffer,
    pub(crate) stage_k_scales: PinnedHostBuffer,
    pub(crate) stage_v_scales: PinnedHostBuffer,
    pub(crate) h_qsa_indices: PinnedHostBuffer,
    pub(crate) h_qsa_count: PinnedHostBuffer,
    pub(crate) h_qsa_upload_buf: Option<PinnedHostBuffer>,
    pub(crate) qsa_sel_scratch: Vec<i32>,
    pub(crate) slot_caches: Vec<HostSparseKvSlotCache>,
    pub(crate) slot_cache_begin: usize,
    pub(crate) migrated: bool,
}

impl QsaHostSparseKv {
    /// Minimum demand-sized host KV allocation floor (`65,536` tokens, `~774 MiB` vs `3.02 GiB` at `256K`).
    pub(crate) const MIN_HOST_BACKING_TOKENS: usize = 65_536;

    /// Computes demand-sized power-of-two host KV token capacity in
    /// `[min(MIN_HOST_BACKING_TOKENS, max_tokens), max_tokens]`.
    pub(crate) fn target_host_backing_tokens(needed_tokens: usize, max_tokens: usize) -> usize {
        let floor = Self::MIN_HOST_BACKING_TOKENS.min(max_tokens);
        let desired = needed_tokens.max(floor);
        let pow2 = desired.checked_next_power_of_two().unwrap_or(max_tokens);
        pow2.min(max_tokens).max(1)
    }

    /// Returns `true` when cold QSA KV pages spill/stream via [`QsaColdBlockPool`] over NVMe.
    #[inline]
    #[must_use]
    pub(crate) fn is_nvme_streaming(&self) -> bool {
        self.cold_pool.is_some()
    }

    /// Lazily allocates or grows pinned Host-USM KV backing buffers to cover `needed_tokens`.
    ///
    /// When [`QsaColdBlockPool`] NVMe streaming is active, Host-USM is strictly bounded at
    /// `pool.window_pages()` 64-token pages regardless of `needed_tokens` (up to `1M` ctx).
    pub(crate) fn ensure_host_backing_capacity(
        &mut self,
        ctx: &L0Context,
        runtime: Option<&mut L0Runtime>,
        needed_tokens: usize,
    ) -> Result<(), EngineError> {
        let n_kv = self.host_layout.num_kv_layers;
        if n_kv == 0 {
            return Ok(());
        }
        let page_tokens = crate::flash_next::prep::kv_paged::KV_PAGE_TOKENS;
        let (target_pages, new_cap_tokens) = if let Some(ref pool) = self.cold_pool {
            if self.host_k_pages.len() == n_kv {
                return Ok(());
            }
            (pool.window_pages(), self.host_layout.max_tokens)
        } else {
            if self.host_k_pages.len() == n_kv && needed_tokens <= self.host_cap_tokens {
                return Ok(());
            }
            let target_tokens =
                Self::target_host_backing_tokens(needed_tokens, self.host_layout.max_tokens);
            let pages = target_tokens
                .div_ceil(page_tokens)
                .min(self.host_layout.max_pages)
                .max(1);
            (pages, pages * page_tokens)
        };
        let page_stride = target_pages * self.host_layout.num_kv_heads * page_tokens;
        let data_bytes = page_stride * self.host_layout.data_bytes_per_ht;
        let scale_bytes = page_stride * self.host_layout.scale_halves_per_ht * 2;

        if self.host_k_pages.is_empty() {
            let alloc_vec = |bytes: usize| -> Result<Vec<PinnedHostBuffer>, EngineError> {
                (0..n_kv)
                    .map(|_| Ok(PinnedHostBuffer::alloc_aligned(ctx, bytes)?))
                    .collect()
            };
            self.host_k_pages = alloc_vec(data_bytes)?;
            self.host_v_pages = alloc_vec(data_bytes)?;
            self.host_k_scales = alloc_vec(scale_bytes)?;
            self.host_v_scales = alloc_vec(scale_bytes)?;
            self.host_cap_tokens = new_cap_tokens;
            return Ok(());
        }

        // Wait for any in-flight GPU kernels/DMAs referencing old host buffers before reallocating.
        if let Some(rt) = runtime {
            rt.synchronize_active()?;
        }
        let grow_buf = |slot: &mut PinnedHostBuffer, new_bytes: usize| -> Result<(), EngineError> {
            let mut next = PinnedHostBuffer::alloc_aligned(ctx, new_bytes)?;
            let copy_len = slot.len().min(new_bytes);
            next.as_bytes_mut()[..copy_len].copy_from_slice(&slot.as_bytes()[..copy_len]);
            *slot = next;
            Ok(())
        };
        for i in 0..n_kv {
            grow_buf(&mut self.host_k_pages[i], data_bytes)?;
            grow_buf(&mut self.host_v_pages[i], data_bytes)?;
            grow_buf(&mut self.host_k_scales[i], scale_bytes)?;
            grow_buf(&mut self.host_v_scales[i], scale_bytes)?;
        }
        self.host_cap_tokens = new_cap_tokens;
        Ok(())
    }

    /// Prepares the bounded NVMe cold write-ring for writing `[pos_start..pos_start + m)`.
    pub(crate) fn prepare_cold_write_range(
        &mut self,
        pos_start: usize,
        m: usize,
    ) -> Result<usize, EngineError> {
        let Some(ref mut pool) = self.cold_pool else {
            return Ok(0);
        };
        fn as_slices(v: &mut [PinnedHostBuffer]) -> Vec<&mut [u8]> {
            v.iter_mut().map(PinnedHostBuffer::as_bytes_mut).collect()
        }
        let (mut hk, mut hv, mut hks, mut hvs) = (
            as_slices(&mut self.host_k_pages),
            as_slices(&mut self.host_v_pages),
            as_slices(&mut self.host_k_scales),
            as_slices(&mut self.host_v_scales),
        );
        pool.prepare_write_range(pos_start, m, &mut hk, &mut hv, &mut hks, &mut hvs)
    }

    /// Reads contiguous logical pages `[start_page .. start_page + num_pages)` for layer `qi`
    /// into destination buffers (works identically for contiguous Host-USM and NVMe cold pool).
    #[expect(
        clippy::too_many_arguments,
        reason = "copies K/V pages and scales from either contiguous Host-USM or NVMe cold pool"
    )]
    pub(crate) fn read_logical_kv_pages(
        &mut self,
        qi: usize,
        start_page: usize,
        num_pages: usize,
        dst_k: &mut [u8],
        dst_v: &mut [u8],
        dst_ks: &mut [u8],
        dst_vs: &mut [u8],
    ) -> Result<(), EngineError> {
        if num_pages == 0 {
            return Ok(());
        }
        if let Some(ref mut pool) = self.cold_pool {
            return pool.read_logical_pages(
                qi,
                start_page,
                num_pages,
                self.host_k_pages[qi].as_bytes(),
                self.host_v_pages[qi].as_bytes(),
                self.host_k_scales[qi].as_bytes(),
                self.host_v_scales[qi].as_bytes(),
                dst_k,
                dst_v,
                dst_ks,
                dst_vs,
            );
        }
        let page_k_b = self.host_layout.num_kv_heads
            * crate::flash_next::prep::kv_paged::KV_PAGE_TOKENS
            * self.host_layout.data_bytes_per_ht;
        let page_s_b = self.host_layout.num_kv_heads
            * crate::flash_next::prep::kv_paged::KV_PAGE_TOKENS
            * self.host_layout.scale_halves_per_ht
            * 2;
        let k0 = start_page * page_k_b;
        let k_len = num_pages * page_k_b;
        let s0 = start_page * page_s_b;
        let s_len = num_pages * page_s_b;
        dst_k[..k_len].copy_from_slice(&self.host_k_pages[qi].as_bytes()[k0..k0 + k_len]);
        dst_v[..k_len].copy_from_slice(&self.host_v_pages[qi].as_bytes()[k0..k0 + k_len]);
        dst_ks[..s_len].copy_from_slice(&self.host_k_scales[qi].as_bytes()[s0..s0 + s_len]);
        dst_vs[..s_len].copy_from_slice(&self.host_v_scales[qi].as_bytes()[s0..s0 + s_len]);
        Ok(())
    }

    /// Invalidates cached sparse slots and cold NVMe pages at or beyond `valid_end`.
    pub(crate) fn invalidate_from(&mut self, valid_end: usize) {
        for sc in &mut self.slot_caches {
            sc.invalidate_from(valid_end as i32);
        }
        if let Some(ref mut pool) = self.cold_pool {
            pool.invalidate_from_pos(valid_end);
        }
    }
}

/// Real Layer-1 GPU + direct HF PLE table state.
pub struct PleTableState {
    pub(crate) backing: PleTableBacking,
    pub(crate) cache: PleCache,
    pub(crate) meta: PleMetaBlob,
    pub(crate) key_proj: LinearWeight,
    pub(crate) val_proj: LinearWeight,
    pub(crate) norm_key_w: DevSlice,
    pub(crate) norm_query_w: DevSlice,
    pub(crate) norm_conv_w: DevSlice,
    pub(crate) conv_w: DevSlice,
    pub(crate) conv_hist: DevSlice,
}

/// All workspace slices aliased or allocated inside `workspace_arena`.
#[derive(Debug, Clone, Copy)]
pub struct WorkspaceSlices {
    pub(crate) rope_cos: DevSlice,
    pub(crate) rope_sin: DevSlice,
    pub(crate) x_hc: DevSlice,
    pub(crate) x_in: DevSlice,
    pub(crate) norm: DevSlice,
    pub(crate) hc_post: DevSlice,
    pub(crate) ple_emb: DevSlice,
    pub(crate) ple_key: DevSlice,
    pub(crate) ple_val: DevSlice,
    pub(crate) hc_normed: DevSlice,
    pub(crate) hc_mid: DevSlice,
    pub(crate) hc_mid_pad: DevSlice,
    pub(crate) hc_gate: DevSlice,
    pub(crate) attn_proj: DevSlice,
    pub(crate) gdn_qkv: DevSlice,
    pub(crate) gdn_qkv_conv: DevSlice,
    pub(crate) gdn_z: DevSlice,
    pub(crate) gdn_a: DevSlice,
    pub(crate) gdn_b: DevSlice,
    pub(crate) gdn_out: DevSlice,
    pub(crate) qkv: DevSlice,
    pub(crate) q_rot: DevSlice,
    pub(crate) attn_gate: DevSlice,
    pub(crate) attn_out: DevSlice,
    pub(crate) qsa_idx_qk_f16: DevSlice,
    pub(crate) gqa_split_scratch: DevSlice,
    pub(crate) moe_pair_out: DevSlice,
    pub(crate) qsa_q_idx: DevSlice,
    pub(crate) qsa_k_idx_causal: DevSlice,
    pub(crate) qsa_scores: DevSlice,
    pub(crate) qsa_indices: DevSlice,
    pub(crate) qsa_count: DevSlice,
    pub(crate) shared_mid: DevSlice,
    pub(crate) shared_out: DevSlice,
    pub(crate) shared_hc_post: DevSlice,
    pub(crate) moe_mid: DevSlice,
    pub(crate) moe_out: DevSlice,
    pub(crate) y_cpu: DevSlice,
    pub(crate) router_logits: DevSlice,
    pub(crate) routed_pack: DevSlice,
    pub(crate) hot_pack: DevSlice,
    pub(crate) logits_f32: DevSlice,
    pub(crate) logits_f16: DevSlice,
    pub(crate) out_token: DevSlice,
    pub(crate) argmax_vals: DevSlice,
    pub(crate) argmax_idxs: DevSlice,
    pub(crate) pcie_gu_qw: DevSlice,
    pub(crate) pcie_gu_sc: DevSlice,
    pub(crate) pcie_gu_gs: DevSlice,
    pub(crate) pcie_dn_qw: DevSlice,
    pub(crate) pcie_dn_sc: DevSlice,
    pub(crate) pcie_dn_gs: DevSlice,
    pub(crate) qkv_planar: DevSlice,
}

/// Shared multi-slot VRAM KV page allocator + per-slot pinned staging mirror (allocated only when `max_batch_size > 1`).
pub struct FlashNextKvPool {
    pub(crate) pool: MultiSlotPagePool,
    /// Per-slot pinned mirror of each slot's device KV page table (`h_pt_stage[slot][page * 4..]`).
    pub(crate) h_pt_stage: Vec<PinnedHostBuffer>,
}

impl FlashNextKvPool {
    /// Creates a new multi-slot KV pool backed by `total_pages` shared physical pages.
    pub(crate) fn new(
        ctx: &L0Context,
        total_pages: usize,
        per_slot_max_pages: usize,
        max_slots: usize,
    ) -> Result<Self, EngineError> {
        let stage_bytes = (per_slot_max_pages * 4).max(64);
        let h_pt_stage = (0..max_slots)
            .map(|_| PinnedHostBuffer::alloc_aligned(ctx, stage_bytes))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(Self {
            pool: MultiSlotPagePool::new(total_pages, per_slot_max_pages, max_slots)?,
            h_pt_stage,
        })
    }
}

/// Device/host staging scratch shared by batched `M = B` decode and `M = 2..8` verify.
pub struct BatchDecodeScratch {
    pub(crate) d_batch_routed_pack: DeviceBuffer,
    pub(crate) h_batch_routed_pack: PinnedHostBuffer,
    pub(crate) d_dev_hot_batch_meta: DeviceBuffer,
    pub(crate) h_topk_vals: PinnedHostBuffer,
    pub(crate) h_topk_ids: PinnedHostBuffer,
}

impl BatchDecodeScratch {
    pub(crate) fn alloc(ctx: &L0Context, topk_bytes: usize) -> Result<Self, EngineError> {
        use crate::moe::{DEV_HOT_META_SIZE_BYTES, SIZEOF_BATCH_ROUTED_PACK};
        Ok(Self {
            d_batch_routed_pack: DeviceBuffer::alloc_aligned(ctx, SIZEOF_BATCH_ROUTED_PACK)?,
            h_batch_routed_pack: PinnedHostBuffer::alloc_aligned(ctx, SIZEOF_BATCH_ROUTED_PACK)?,
            d_dev_hot_batch_meta: DeviceBuffer::alloc_aligned(ctx, DEV_HOT_META_SIZE_BYTES)?,
            h_topk_vals: PinnedHostBuffer::alloc_aligned(ctx, topk_bytes)?,
            h_topk_ids: PinnedHostBuffer::alloc_aligned(ctx, topk_bytes)?,
        })
    }

    pub(crate) fn moe_addrs(&self) -> (u64, u64) {
        (
            self.d_batch_routed_pack.device_addr(),
            self.d_dev_hot_batch_meta.device_addr(),
        )
    }

    pub(crate) fn copy_topk64_slices(
        &self,
        m: usize,
        out_vals: Option<&mut [f32]>,
        out_ids: Option<&mut [i32]>,
    ) {
        let n = m * crate::moe::GPU_VERIFY_TOPK;
        let bytes = n * 4;
        if let Some(dv) = out_vals {
            dv[..n].copy_from_slice(bytemuck::cast_slice(&self.h_topk_vals.as_bytes()[..bytes]));
        }
        if let Some(di) = out_ids {
            di[..n].copy_from_slice(bytemuck::cast_slice(&self.h_topk_ids.as_bytes()[..bytes]));
        }
    }
}

/// Layer-1 PLE N-gram backend state owned by [`LoadedModel`].
///
/// Unifies real (GPU-resident weights + host mmap table) and synthetic (CPU-evaluated)
/// PLE paths together with their per-slot conv1d histories so dual-active states are
/// unrepresentable by construction.
pub(crate) enum PleBackend {
    /// Model has no PLE backend configured.
    None,
    /// Real Layer-1 PLE with GPU weights and per-slot VRAM causal conv1d histories.
    Real {
        state: Box<PleTableState>,
        extra_conv_hist: Vec<DevSlice>,
    },
}

impl PleBackend {
    /// Returns `true` when the Real GPU PLE backend is active.
    #[inline]
    #[must_use]
    pub(crate) const fn is_real(&self) -> bool {
        matches!(self, Self::Real { .. })
    }

    /// Borrows the Real PLE state if active.
    #[inline]
    #[must_use]
    pub(crate) fn real_state(&self) -> Option<&PleTableState> {
        match self {
            Self::Real { state, .. } => Some(state),
            Self::None => None,
        }
    }

    /// Mutably borrows the Real PLE state if active.
    #[inline]
    pub(crate) fn real_state_mut(&mut self) -> Option<&mut PleTableState> {
        match self {
            Self::Real { state, .. } => Some(state),
            Self::None => None,
        }
    }

    /// Real Layer-1 PLE causal conv1d history slice for `slot`.
    #[inline]
    #[must_use]
    pub(crate) fn real_conv_hist_slot(&self, slot: usize) -> DevSlice {
        match self {
            Self::Real {
                state,
                extra_conv_hist,
            } => {
                if slot == 0 {
                    state.conv_hist
                } else {
                    extra_conv_hist.get(slot - 1).copied().unwrap_or_default()
                }
            }
            Self::None => DevSlice::null(),
        }
    }
}

/// Execution strategy for a single MoE layer based on VRAM expert residency.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum MoeLayerMode {
    /// All experts in this layer reside in VRAM (`lcap >= num_experts > 0`);
    /// straight-line GPU-only execution with zero host sync, cold CPU eval, or EPLB.
    ResidentGpu,
    /// Partial or zero VRAM residency; hybrid GPU hot + host route sync + CPU/PCIe cold + EPLB.
    HybridOffload,
}

impl MoeLayerMode {
    /// Selects the MoE execution strategy for a layer given its hot capacity `lcap`
    /// and total expert count `num_experts`.
    #[inline]
    #[must_use]
    pub(crate) const fn for_layer(lcap: usize, num_experts: usize) -> Self {
        if num_experts > 0 && lcap >= num_experts {
            Self::ResidentGpu
        } else {
            Self::HybridOffload
        }
    }
}

/// Complete loaded GPU + host runtime state for `FlashNextRunner`.
pub struct LoadedModel {
    /// Validated model architecture configuration.
    pub config: ModelConfig,
    /// Human-readable model stem name.
    pub model_name: String,
    pub(crate) runtime: L0Runtime,
    pub(crate) catalog: KernelCatalog,
    pub(crate) cpu_engine: CpuMoeEngine,
    pub(crate) embed_tokens_f16: Vec<u8>,
    pub(crate) model_dir: PathBuf,
    pub(crate) hf_fingerprint: String,
    pub(crate) weight_precision: xedeek_core::model_registry::WeightPrecision,
    pub(crate) gu_quant: ExpertQuant,
    pub(crate) dn_quant: ExpertQuant,
    pub(crate) expert_lens: ExpertByteLens,
    pub(crate) layer_experts_gu_gs: Vec<Vec<f32>>,
    pub(crate) layer_experts_dn_gs: Vec<Vec<f32>>,
    pub(crate) nvfp4_seq: Option<DenseNvfp4SeqBuf>,
    /// Maximum context length configured for this model instance.
    pub max_ctx: usize,
    pub(crate) qsa_vram_cap_tokens: usize,
    /// Average hot expert capacity per layer.
    pub hot_cap: usize,
    pub(crate) layer_hot_caps: Vec<u32>,
    pub(crate) weight_arena: DeviceArena,
    pub(crate) state_arena: DeviceArena,
    pub(crate) workspace_arena: DeviceArena,
    /// Total VRAM bytes reserved for resident weights and hot experts.
    pub weight_vram_bytes: u64,
    /// Total VRAM bytes reserved for persistent GDN/QSA state and KV cache.
    pub state_kv_vram_bytes: u64,
    /// Total VRAM bytes reserved for scratch workspace tensors.
    pub workspace_vram_bytes: u64,
    pub(crate) vram_cap_bytes: u64,
    pub(crate) final_norm: DevSlice,
    pub(crate) lm_head: LinearWeight,
    pub(crate) mean_hc_weights: DevSlice,
    pub(crate) final_dhc: DynamicHcDeviceWeights,
    pub(crate) layers: Arc<[LayerDeviceWeights]>,
    pub(crate) expert_banks: Vec<RoutedExperts>,
    pub(crate) residency: ExpertResidencyTracker,
    pub(crate) d_slot_table: DeviceBuffer,
    pub(crate) h_slot_table: Vec<i16>,
    pub(crate) kv_layers: Vec<QsaLayerKvBuffers>,
    pub(crate) d_kv_page_table: DeviceBuffer,
    pub(crate) kv_quant: KvQuantMode,
    pub(crate) kv_alloc: KvSlotAllocator,
    pub(crate) host_sparse_kv: Option<QsaHostSparseKv>,
    pub(crate) gdn_conv_all: DevSlice,
    pub(crate) gdn_rec_all: DevSlice,
    /// Lazily allocated alternate GDN recurrent state buffer for Slot 0 (`0 B` VRAM when unused).
    /// Serves as the ping-pong target during `M=2` verify and as the BCS snapshot buffer for `M != 2`.
    pub(crate) gdn_rec_alt: Option<DeviceBuffer>,
    /// When `true`, Slot 0's authoritative GDN recurrent state resides in `gdn_rec_alt` rather than `gdn_rec_all`.
    pub(crate) gdn_rec_swapped: bool,
    pub(crate) num_gdn_layers: usize,
    pub(crate) ple: PleBackend,
    pub(crate) ws: WorkspaceSlices,
    pub(crate) d_prefill_routed_pack: DeviceBuffer,
    pub(crate) d_prefill_moe_meta: DeviceBuffer,
    pub(crate) ev_route: Event,
    pub(crate) ev_hot_moe: Event,
    pub(crate) ev_qsa_sync: Event,
    pub(crate) ev_promo: Event,
    pub(crate) ev_dma: [Event; 2],
    pub(crate) ev_wave_compute: [Event; 2],
    pub(crate) ev_wave_meta: [Event; 2],
    pub(crate) h_embed_stage: PinnedHostBuffer,
    pub(crate) h_x_norm: PinnedHostBuffer,
    pub(crate) h_y_cpu: PinnedHostBuffer,
    pub(crate) h_ple_emb: PinnedHostBuffer,
    pub(crate) h_routed_pack: PinnedHostBuffer,
    pub(crate) h_prefill_routed_pack: PinnedHostBuffer,
    pub(crate) h_prefill_moe_meta: PinnedHostBuffer,
    pub(crate) h_out_tok: PinnedHostBuffer,
    pub(crate) h_logits: PinnedHostBuffer,
    pub(crate) h_promo_stage: PinnedHostBuffer,
    pub(crate) h_pcie_stage: PinnedHostBuffer,
    pub(crate) h_wave_meta: [PinnedHostBuffer; 2],
    pub(crate) tok_hist: [i32; 2],
    pub(crate) prefill_plan: super::prep::budget::PrefillPlan,
    pub(crate) pcie_miss_cap: usize,
    pub(crate) enable_eplb: bool,
    pub(crate) moe_top_p: f32,
    pub(crate) moe_min_k: i32,
    pub(crate) moe_scratch: PrefillMoeScratch,
    pub(crate) lbl_ws: Option<LblHostWorkspace>,
    pub(crate) step_bytes: PrecomputedStepBytes,
    pub(crate) step_tracker: EngineStepTracker,
    pub(crate) hot_order_path: Option<PathBuf>,
    pub(crate) last_hot_order_save_routed: u64,
    /// Maximum concurrent continuous-batching slots (`1..=4`).
    pub max_batch_size: usize,
    pub(crate) kv_pool: Option<FlashNextKvPool>,
    pub(crate) extra_kv_page_tables: Vec<DeviceBuffer>,
    pub(crate) extra_host_sparse_kv: Vec<Option<QsaHostSparseKv>>,
    pub(crate) extra_gdn_conv_all: Vec<DevSlice>,
    pub(crate) extra_gdn_rec_all: Vec<DevSlice>,
    pub(crate) gdn_conv_layer_bytes: usize,
    pub(crate) gdn_rec_layer_bytes: usize,
    pub(crate) extra_qsa_k_idx: Vec<Vec<DevSlice>>,
    pub(crate) extra_tok_hist: Vec<[i32; 2]>,
    pub(crate) batch_scratch: Option<BatchDecodeScratch>,
    pub(crate) active_multimodal: Option<crate::flash_next::multimodal::ActiveMultimodalState>,
    /// Model cold-load duration in milliseconds.
    pub load_ms: f64,
}

const HOT_ORDER_CHECKPOINT_ROUTES: u64 = 4096;

impl LoadedModel {
    pub(crate) fn with_batch_scratch(
        &mut self,
        op: impl FnOnce(&mut Self, &mut BatchDecodeScratch) -> Result<(), EngineError>,
    ) -> Result<(), EngineError> {
        let mut scratch = self
            .batch_scratch
            .take()
            .ok_or_else(|| EngineError::Runtime("batch_scratch not initialized".into()))?;
        let result = op(self, &mut scratch);
        self.batch_scratch = Some(scratch);
        result
    }

    pub(crate) fn has_indirect_experts(&self) -> bool {
        self.expert_banks
            .iter()
            .any(|bank| matches!(bank, RoutedExperts::Direct { .. }))
    }

    #[inline]
    #[must_use]
    pub(crate) fn cold_moe_spec(&self) -> ColdMoeSpec {
        ColdMoeSpec {
            gu_quant: self.gu_quant,
            dn_quant: self.dn_quant,
            hidden: self.config.hidden_size as usize,
            inter: self.config.moe_intermediate_size as usize,
            activation: MoeActivation::SwiGlu {
                gate_cap: self.config.swiglu_gate_cap,
                up_cap: self.config.swiglu_up_cap,
            },
        }
    }

    /// Configures dynamic MoE top-p expert pruning (`top_p >= 1.0` disables pruning).
    pub fn set_moe_top_p(&mut self, top_p: f32, min_k: usize) {
        let top_k = self.config.num_experts_per_tok.max(1) as usize;
        if !top_p.is_finite() || top_p >= 1.0 {
            self.moe_top_p = 1.0;
            self.moe_min_k = top_k as i32;
        } else {
            self.moe_top_p = top_p.clamp(0.01, 1.0);
            let floor = if min_k == 0 { 2 } else { min_k };
            self.moe_min_k = floor.clamp(1, top_k) as i32;
        }
    }

    /// Persists updated `XDHOT02` rankings and lifetime counts if configured.
    pub fn save_hot_order(&mut self) {
        if !self.enable_eplb {
            return;
        }
        let Some(ref path) = self.hot_order_path else {
            return;
        };
        if save_persisted_hot_order(path, &self.residency).is_ok() {
            self.last_hot_order_save_routed = self.residency.lifetime_total_routed();
        }
    }

    /// Periodically persists updated `XDHOT02` counts once at least `4096` new routes occur.
    pub fn maybe_checkpoint_hot_order(&mut self) {
        if self.hot_order_path.is_some()
            && self
                .residency
                .lifetime_total_routed()
                .saturating_sub(self.last_hot_order_save_routed)
                >= HOT_ORDER_CHECKPOINT_ROUTES
        {
            self.save_hot_order();
        }
    }

    /// Returns `(rope_cos_addr, rope_sin_addr)` for QSA attention: standard 1D RoPE for
    /// text-only requests (`0%` overhead), or exact interleaved M-RoPE when multimodal inputs
    /// are active.
    #[inline]
    #[must_use]
    pub(crate) fn rope_addrs(&self) -> (u64, u64) {
        if let Some(ref mm) = self.active_multimodal {
            mm.rope_addrs()
        } else {
            (self.ws.rope_cos.addr, self.ws.rope_sin.addr)
        }
    }

    /// Configures per-request multimodal visual embeddings and uploads exact interleaved M-RoPE
    /// tables covering `0..cap_tokens`.
    pub(crate) fn set_multimodal_inputs(
        &mut self,
        prompt_len: usize,
        max_gen: usize,
        inputs: Vec<xedeek_runtime::api::MultimodalEmbedding>,
    ) -> Result<(), EngineError> {
        if inputs.is_empty() {
            self.active_multimodal = None;
            return Ok(());
        }
        if prompt_len > self.max_ctx {
            return Err(EngineError::Runtime(format!(
                "multimodal prompt_len ({prompt_len}) exceeds max_ctx ({})",
                self.max_ctx
            )));
        }
        let half_rot = (if self.config.partial_rotary_dim > 0 {
            self.config.partial_rotary_dim
        } else {
            self.config.head_dim
        } / 2) as usize;
        let cap_tokens = prompt_len
            .saturating_add(max_gen.min(4096))
            .clamp(prompt_len, self.max_ctx);
        let ctx = self.runtime.context().clone();
        let list = self.runtime.compute()?;
        let mm = crate::flash_next::multimodal::ActiveMultimodalState::build(
            &ctx,
            list,
            crate::flash_next::multimodal::MropeShape {
                prompt_len,
                cap_tokens,
                half_rot,
                rope_theta: self.config.rope_theta,
                hidden_size: self.config.hidden_size as usize,
            },
            inputs,
        )?;
        self.active_multimodal = Some(mm);
        Ok(())
    }

    pub(crate) fn ple_overlap_active(&self) -> bool {
        let l = self.config.ple_layer as usize;
        l >= 1
            && l < self.layers.len()
            && self.ple.is_real()
            && self.layers[l].attn_hc.is_dhc_active()
    }

    /// Ensures the active M-RoPE device table covers positions up to `end_pos` (no-op for text-only).
    pub(crate) fn ensure_mrope_pos(&mut self, end_pos: usize) -> Result<(), EngineError> {
        if self
            .active_multimodal
            .as_ref()
            .is_some_and(|mm| end_pos > mm.cap_tokens)
        {
            let ctx = self.runtime.context().clone();
            let list = self.runtime.compute()?;
            if let Some(ref mut mm) = self.active_multimodal {
                mm.ensure_capacity(&ctx, list, end_pos)?;
            }
        }
        Ok(())
    }

    pub(crate) fn gdn_conv_all_slot(&self, slot: usize) -> DevSlice {
        if slot == 0 {
            self.gdn_conv_all
        } else {
            self.extra_gdn_conv_all[slot - 1]
        }
    }

    pub(crate) fn gdn_rec_all_slot(&self, slot: usize) -> DevSlice {
        if slot == 0 {
            self.gdn_rec_all
        } else {
            self.extra_gdn_rec_all[slot - 1]
        }
    }

    pub(crate) fn gdn_conv_slot(&self, gdn: &GdnLayerDeviceWeights, slot: usize) -> DevSlice {
        if slot == 0 {
            gdn.conv_state
        } else {
            self.extra_gdn_conv_all[slot - 1].offset_bytes(gdn.gdn_idx * self.gdn_conv_layer_bytes)
        }
    }

    /// Lazily allocates the Slot 0 alternate GDN recurrent state buffer (`0 B` VRAM until needed).
    pub(crate) fn ensure_gdn_rec_alt(&mut self) -> Result<(), crate::EngineError> {
        if self.num_gdn_layers == 0 || self.gdn_rec_alt.is_some() {
            return Ok(());
        }
        let rec_bytes = self.num_gdn_layers * self.gdn_rec_layer_bytes;
        let ctx = self.runtime.context().clone();
        self.gdn_rec_alt = Some(DeviceBuffer::alloc_aligned(&ctx, rec_bytes)?);
        Ok(())
    }

    /// Returns `(s_cur, s_spec)` device addresses for zero-copy `M=2` GDN ping-pong on Slot 0.
    pub(crate) fn gdn_rec_pingpong_addrs(
        &self,
        gdn_idx: usize,
    ) -> Result<(u64, u64), crate::EngineError> {
        let alt = self.gdn_rec_alt.as_ref().ok_or_else(|| {
            crate::EngineError::Runtime("GDN ping-pong buffer unallocated".into())
        })?;
        let off = (gdn_idx * self.gdn_rec_layer_bytes) as u64;
        let (primary_addr, alt_addr) = (self.gdn_rec_all.addr + off, alt.device_addr() + off);
        Ok(if self.gdn_rec_swapped {
            (alt_addr, primary_addr)
        } else {
            (primary_addr, alt_addr)
        })
    }

    /// Materializes Slot 0's active GDN recurrent state back into `gdn_rec_all` if currently swapped.
    pub(crate) fn sync_gdn_rec_to_primary(&mut self) -> Result<(), crate::EngineError> {
        if !self.gdn_rec_swapped || self.num_gdn_layers == 0 {
            return Ok(());
        }
        let alt = self.gdn_rec_alt.as_ref().ok_or_else(|| {
            crate::EngineError::Runtime("GDN ping-pong buffer unallocated".into())
        })?;
        let rec_bytes = self.num_gdn_layers * self.gdn_rec_layer_bytes;
        let list = self.runtime.compute()?;
        self.gdn_rec_all.copy_d2d_from_buf(
            &mut self.state_arena,
            list,
            alt,
            0,
            rec_bytes,
            None,
            &[],
        )?;
        self.gdn_rec_swapped = false;
        Ok(())
    }

    /// Per-layer authoritative GDN recurrent state device address for `slot`.
    pub(crate) fn gdn_rec_addr(&self, gdn: &GdnLayerDeviceWeights, slot: usize) -> u64 {
        if slot == 0 {
            if self.gdn_rec_swapped {
                if let Some(alt) = self.gdn_rec_alt.as_ref() {
                    return alt.device_addr() + (gdn.gdn_idx * self.gdn_rec_layer_bytes) as u64;
                }
            }
            gdn.rec_state.addr
        } else {
            self.extra_gdn_rec_all[slot - 1]
                .offset_bytes(gdn.gdn_idx * self.gdn_rec_layer_bytes)
                .addr
        }
    }

    pub(crate) fn qsa_k_idx_slot(
        &self,
        layer: usize,
        qsa: &QsaLayerDeviceWeights,
        slot: usize,
    ) -> DevSlice {
        if slot == 0 {
            qsa.k_idx_cache
        } else {
            self.extra_qsa_k_idx[slot - 1][layer]
        }
    }

    pub(crate) fn kv_page_table_addr(&self, slot: usize) -> u64 {
        if slot == 0 {
            self.d_kv_page_table.device_addr()
        } else {
            self.extra_kv_page_tables[slot - 1].device_addr()
        }
    }

    pub(crate) fn host_sparse_kv_slot(&self, slot: usize) -> Option<&QsaHostSparseKv> {
        if slot == 0 {
            self.host_sparse_kv.as_ref()
        } else {
            self.extra_host_sparse_kv
                .get(slot - 1)
                .and_then(Option::as_ref)
        }
    }

    pub(crate) fn host_sparse_kv_slot_mut(&mut self, slot: usize) -> Option<&mut QsaHostSparseKv> {
        if slot == 0 {
            self.host_sparse_kv.as_mut()
        } else {
            self.extra_host_sparse_kv
                .get_mut(slot - 1)
                .and_then(Option::as_mut)
        }
    }

    pub(crate) fn tok_hist_slot(&self, slot: usize) -> [i32; 2] {
        if slot == 0 {
            self.tok_hist
        } else {
            self.extra_tok_hist[slot - 1]
        }
    }

    pub(crate) fn set_tok_hist_slot(&mut self, slot: usize, hist: [i32; 2]) {
        if slot == 0 {
            self.tok_hist = hist;
        } else {
            self.extra_tok_hist[slot - 1] = hist;
        }
    }

    pub(crate) fn advance_tok_hist_slot(&mut self, slot: usize, toks: &[i32]) {
        let mut h = self.tok_hist_slot(slot);
        for &t in toks {
            h = [h[1], t];
        }
        self.set_tok_hist_slot(slot, h);
    }

    pub(crate) fn kv_allocated_tokens_slot(&self, slot: usize) -> usize {
        self.kv_pool.as_ref().map_or_else(
            || self.kv_alloc.allocated_tokens(),
            |p| p.pool.allocated_tokens(slot),
        )
    }

    pub(crate) fn kv_page_table_host_slot(&self, slot: usize) -> &[i32] {
        self.kv_pool
            .as_ref()
            .map_or_else(|| self.kv_alloc.page_table(), |p| p.pool.page_table(slot))
    }

    pub(crate) fn can_fit_kv_slot(&self, slot: usize, total_tokens: usize) -> bool {
        let vram_need = total_tokens.min(self.qsa_vram_cap_tokens);
        self.kv_pool
            .as_ref()
            .map_or(vram_need <= self.qsa_vram_cap_tokens, |p| {
                p.pool.can_fit_tokens(slot, vram_need)
            })
    }
}

impl Drop for LoadedModel {
    fn drop(&mut self) {
        if self.hot_order_path.is_some()
            && self.residency.lifetime_total_routed() > self.last_hot_order_save_routed
        {
            self.save_hot_order();
        }
    }
}

pub use crate::causal_target::align64;

#[cfg(test)]
mod tests {
    use super::*;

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
        let nv1 = cold.view_nvfp4(1, nv_lens, 0.5, 0.25, 0.75).unwrap();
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

    fn fake_slice(addr: u64) -> DevSlice {
        DevSlice {
            addr,
            ..DevSlice::null()
        }
    }

    #[test]
    fn token_mixer_enum_enforces_orthogonality_and_reduces_footprint() {
        let gdn_out = LinearWeight {
            quant: WeightQuant::Q8G128,
            w: fake_slice(0x1000),
            ..LinearWeight::default()
        };
        let gdn_layer = LayerDeviceWeights::new_gdn(GdnLayerDeviceWeights {
            gdn_idx: 3,
            z: Some(LinearWeight {
                w: fake_slice(0x2000),
                ..LinearWeight::default()
            }),
            out: gdn_out,
            ..GdnLayerDeviceWeights::default()
        });
        assert!(gdn_layer.qsa().is_none());
        let gdn = gdn_layer.gdn().expect("GDN variant");
        assert_eq!(gdn.gdn_idx, 3);
        assert!(gdn.has_z_proj());
        assert_eq!(gdn_layer.mixer.out_proj().quant, WeightQuant::Q8G128);
        assert_eq!(gdn_layer.mixer.out_proj().w.addr, 0x1000);

        let qsa_out = LinearWeight {
            quant: WeightQuant::Nvfp4G16,
            w: fake_slice(0x3000),
            ..LinearWeight::default()
        };
        let qsa_layer = LayerDeviceWeights::new_qsa(QsaLayerDeviceWeights {
            qsa_idx: 2,
            gate_w: fake_slice(0x4000),
            idx_qk_w: fake_slice(0x5000),
            k_idx_cache: fake_slice(0x6000),
            o_proj: qsa_out,
            ..QsaLayerDeviceWeights::default()
        });
        assert!(qsa_layer.gdn().is_none());
        let qsa = qsa_layer.qsa().expect("QSA variant");
        assert_eq!(qsa.qsa_idx, 2);
        assert!(qsa.has_gate_proj());
        assert!(qsa.has_indexer());
        assert!(qsa.has_k_idx_cache());
        assert_eq!(qsa_layer.mixer.out_proj().quant, WeightQuant::Nvfp4G16);
        assert_eq!(qsa_layer.mixer.out_proj().w.addr, 0x3000);

        // Enum stores only the active branch (zero dead fields from the inactive mixer).
        assert!(
            std::mem::size_of::<TokenMixerDeviceWeights>()
                < std::mem::size_of::<GdnLayerDeviceWeights>()
                    + std::mem::size_of::<QsaLayerDeviceWeights>()
        );
    }

    #[test]
    fn hc_shared_expert_and_hot_slices_helpers_preserve_invariants() {
        let static_hc = HcLayerWeights {
            hc_post: fake_slice(0x1100),
            ..HcLayerWeights::default()
        };
        let ws_post = fake_slice(0x9900);
        assert!(!static_hc.is_dhc_active());
        assert_eq!(static_hc.post_addr(ws_post), 0x1100);
        assert_eq!(static_hc.post_stride(), 0);

        let dynamic_hc = HcLayerWeights {
            hc_post: fake_slice(0x1100),
            dhc: DynamicHcDeviceWeights {
                active: true,
                ..DynamicHcDeviceWeights::default()
            },
            ..HcLayerWeights::default()
        };
        assert!(dynamic_hc.is_dhc_active());
        assert_eq!(dynamic_hc.post_addr(ws_post), 0x9900);
        assert_eq!(dynamic_hc.post_stride(), 4);

        let mut layer = LayerDeviceWeights::new_gdn(GdnLayerDeviceWeights::default());
        assert!(layer.shared_expert().is_none());

        // A default/null shared expert is treated as absent by `shared_expert()`.
        layer.shared_expert = Some(SharedExpertWeights::default());
        assert!(layer.shared_expert().is_none());

        layer.shared_expert = Some(SharedExpertWeights {
            gu_w: fake_slice(0x2200),
            gate_w: fake_slice(0x2300),
            ..SharedExpertWeights::default()
        });
        let sh = layer.shared_expert().expect("populated shared expert");
        assert!(sh.is_present());
        assert!(sh.has_gate());

        layer.hot_experts = HotExpertSlices {
            gu_qw: fake_slice(0x10),
            gu_sc: fake_slice(0x20),
            gu_gs: fake_slice(0x30),
            dn_qw: fake_slice(0x40),
            dn_sc: fake_slice(0x50),
            dn_gs: fake_slice(0x60),
        };
        let a = layer.hot_slices().addrs();
        assert_eq!(
            [a.gu_qw, a.gu_sc, a.dn_qw, a.dn_sc, a.gu_gs, a.dn_gs],
            [0x10, 0x20, 0x40, 0x50, 0x30, 0x60]
        );
    }
}
