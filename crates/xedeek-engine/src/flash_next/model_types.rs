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

use crate::causal_target::{DenseNvfp4SeqBuf, ExpertQuant};
pub use crate::flash_next::model_config_types::{
    ColdExpertBackingOverride, DevSlice, DynamicHcDeviceWeights, FlashNextLoadOptions,
    LinearWeight, PleRamQuant, WeightQuant, MAX_FLASH_NEXT_BATCH_SIZE, ZERO_ALLOC,
};
use crate::flash_next::moe_packs::{LblHostWorkspace, PrefillMoeScratch};
use crate::flash_next::prep::hot_order::save_persisted_hot_order;
use crate::flash_next::prep::kv_paged::{KvPageLayout, KvSlotAllocator};
use crate::flash_next::prep::ple_table::{PleCache, PleMetaBlob, PleTableBacking};
use crate::flash_next::prep::qsa_cold_pool::QsaColdBlockPool;
use crate::flash_next::prep::sparse_slot_cache::HostSparseKvSlotCache;
use crate::flash_next::step_metrics::{EngineStepTracker, PrecomputedStepBytes};
use crate::kv::paged::MultiSlotPagePool;
use crate::EngineError;

/// Device weight and recurrent state slices for one transformer layer.
#[derive(Debug, Clone)]
pub struct LayerDeviceWeights {
    pub(crate) is_gdn: bool,
    pub(crate) gdn_idx: i32,
    pub(crate) qsa_idx: i32,
    pub(crate) attn_norm: DevSlice,
    pub(crate) mlp_norm: DevSlice,
    pub(crate) attn_hc_pre: DevSlice,
    pub(crate) attn_hc_post: DevSlice,
    pub(crate) attn_hc_res: DevSlice,
    pub(crate) mlp_hc_pre: DevSlice,
    pub(crate) mlp_hc_post: DevSlice,
    pub(crate) mlp_hc_res: DevSlice,
    pub(crate) attn_dhc: DynamicHcDeviceWeights,
    pub(crate) mlp_dhc: DynamicHcDeviceWeights,
    pub(crate) gdn_qkv_quant: WeightQuant,
    pub(crate) gdn_qkv_w: DevSlice,
    pub(crate) gdn_qkv_s: DevSlice,
    pub(crate) gdn_qkv_gs: f32,
    pub(crate) gdn_z_quant: WeightQuant,
    pub(crate) gdn_z_w: DevSlice,
    pub(crate) gdn_z_s: DevSlice,
    pub(crate) gdn_z_gs: f32,
    pub(crate) gdn_a_w: DevSlice,
    pub(crate) gdn_b_w: DevSlice,
    pub(crate) gdn_conv_w: DevSlice,
    pub(crate) gdn_a_log: DevSlice,
    pub(crate) gdn_dt_bias: DevSlice,
    pub(crate) gdn_norm_w: DevSlice,
    pub(crate) gdn_out: LinearWeight,
    pub(crate) gdn_conv_state: DevSlice,
    pub(crate) gdn_rec_state: DevSlice,
    pub(crate) qkv_quant: WeightQuant,
    pub(crate) qkv_w: DevSlice,
    pub(crate) qkv_s: DevSlice,
    pub(crate) qkv_gs: [f32; 3],
    pub(crate) qsa_gate_concat: bool,
    pub(crate) qsa_idx_concat: bool,
    pub(crate) gate_quant: WeightQuant,
    pub(crate) gate_w: DevSlice,
    pub(crate) gate_s: DevSlice,
    pub(crate) gate_gs: f32,
    pub(crate) q_norm: DevSlice,
    pub(crate) k_norm: DevSlice,
    pub(crate) o_proj: LinearWeight,
    pub(crate) idx_qk_quant: WeightQuant,
    pub(crate) idx_qk_w: DevSlice,
    pub(crate) idx_qk_s: DevSlice,
    pub(crate) idx_qk_gs: f32,
    pub(crate) idx_q_norm: DevSlice,
    pub(crate) idx_k_norm: DevSlice,
    pub(crate) idx_wt: DevSlice,
    pub(crate) qsa_k_idx_cache: DevSlice,
    pub(crate) shared_gu_quant: WeightQuant,
    pub(crate) shared_gu_w: DevSlice,
    pub(crate) shared_gu_s: DevSlice,
    pub(crate) shared_gu_gs: DevSlice,
    pub(crate) shared_dn: LinearWeight,
    pub(crate) shared_gate_w: DevSlice,
    pub(crate) router_w: DevSlice,
    pub(crate) router_bias: DevSlice,
    pub(crate) hot_gu_qw: DevSlice,
    pub(crate) hot_gu_sc: DevSlice,
    pub(crate) hot_gu_gs: DevSlice,
    pub(crate) hot_dn_qw: DevSlice,
    pub(crate) hot_dn_sc: DevSlice,
    pub(crate) hot_dn_gs: DevSlice,
}

impl Default for LayerDeviceWeights {
    fn default() -> Self {
        Self {
            is_gdn: false,
            gdn_idx: 0,
            qsa_idx: 0,
            attn_norm: DevSlice::default(),
            mlp_norm: DevSlice::default(),
            attn_hc_pre: DevSlice::default(),
            attn_hc_post: DevSlice::default(),
            attn_hc_res: DevSlice::default(),
            mlp_hc_pre: DevSlice::default(),
            mlp_hc_post: DevSlice::default(),
            mlp_hc_res: DevSlice::default(),
            attn_dhc: DynamicHcDeviceWeights::default(),
            mlp_dhc: DynamicHcDeviceWeights::default(),
            gdn_qkv_quant: WeightQuant::W4A16G128,
            gdn_qkv_w: DevSlice::default(),
            gdn_qkv_s: DevSlice::default(),
            gdn_qkv_gs: 1.0,
            gdn_z_quant: WeightQuant::W4A16G128,
            gdn_z_w: DevSlice::default(),
            gdn_z_s: DevSlice::default(),
            gdn_z_gs: 1.0,
            gdn_a_w: DevSlice::default(),
            gdn_b_w: DevSlice::default(),
            gdn_conv_w: DevSlice::default(),
            gdn_a_log: DevSlice::default(),
            gdn_dt_bias: DevSlice::default(),
            gdn_norm_w: DevSlice::default(),
            gdn_out: LinearWeight::default(),
            gdn_conv_state: DevSlice::default(),
            gdn_rec_state: DevSlice::default(),
            qkv_quant: WeightQuant::W4A16G128,
            qkv_w: DevSlice::default(),
            qkv_s: DevSlice::default(),
            qkv_gs: [1.0; 3],
            qsa_gate_concat: false,
            qsa_idx_concat: false,
            gate_quant: WeightQuant::W4A16G128,
            gate_w: DevSlice::default(),
            gate_s: DevSlice::default(),
            gate_gs: 1.0,
            q_norm: DevSlice::default(),
            k_norm: DevSlice::default(),
            o_proj: LinearWeight::default(),
            idx_qk_quant: WeightQuant::W4A16G128,
            idx_qk_w: DevSlice::default(),
            idx_qk_s: DevSlice::default(),
            idx_qk_gs: 1.0,
            idx_q_norm: DevSlice::default(),
            idx_k_norm: DevSlice::default(),
            idx_wt: DevSlice::default(),
            qsa_k_idx_cache: DevSlice::default(),
            shared_gu_quant: WeightQuant::W4A16G128,
            shared_gu_w: DevSlice::default(),
            shared_gu_s: DevSlice::default(),
            shared_gu_gs: DevSlice::default(),
            shared_dn: LinearWeight::default(),
            shared_gate_w: DevSlice::default(),
            router_w: DevSlice::default(),
            router_bias: DevSlice::default(),
            hot_gu_qw: DevSlice::default(),
            hot_gu_sc: DevSlice::default(),
            hot_gu_gs: DevSlice::default(),
            hot_dn_qw: DevSlice::default(),
            hot_dn_sc: DevSlice::default(),
            hot_dn_gs: DevSlice::default(),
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
        let gu_qw_b: &[u8] = bytemuck::cast_slice(gu_qw);
        let gu_sc_b: &[u8] = bytemuck::cast_slice(gu_sc);
        let dn_qw_b: &[u8] = bytemuck::cast_slice(dn_qw);
        let dn_sc_b: &[u8] = bytemuck::cast_slice(dn_sc);

        let r_gu_qw = 0..gu_qw_b.len();
        let off = align64(r_gu_qw.end);
        let r_gu_sc = off..off + gu_sc_b.len();
        let off = align64(r_gu_sc.end);
        let r_gu_nv_sc = off..off + gu_nv_sc.len();
        let off = align64(r_gu_nv_sc.end);
        let r_dn_qw = off..off + dn_qw_b.len();
        let off = align64(r_dn_qw.end);
        let r_dn_sc = off..off + dn_sc_b.len();
        let off = align64(r_dn_sc.end);
        let r_dn_nv_sc = off..off + dn_nv_sc.len();
        let total = r_dn_nv_sc.end;

        let mut writer = TempFileMmapWriter::create(spill_dir, total)?;
        let dst = writer.as_mut_slice();
        dst[r_gu_qw.clone()].copy_from_slice(gu_qw_b);
        dst[r_gu_sc.clone()].copy_from_slice(gu_sc_b);
        dst[r_gu_nv_sc.clone()].copy_from_slice(gu_nv_sc);
        dst[r_dn_qw.clone()].copy_from_slice(dn_qw_b);
        dst[r_dn_sc.clone()].copy_from_slice(dn_sc_b);
        dst[r_dn_nv_sc.clone()].copy_from_slice(dn_nv_sc);
        let mmap = writer.seal()?;

        Ok(Self {
            storage: ColdExpertStorage::TmpFileMmap {
                mmap,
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
    pub fn is_tmpfile_mmap(&self) -> bool {
        matches!(self.storage, ColdExpertStorage::TmpFileMmap { .. })
    }

    fn as_gu_qw(&self) -> &[u32] {
        match &self.storage {
            ColdExpertStorage::Heap { gu_qw, .. } => gu_qw,
            ColdExpertStorage::TmpFileMmap { mmap, gu_qw, .. } => {
                bytemuck::cast_slice(&mmap[gu_qw.clone()])
            }
        }
    }

    fn as_gu_sc(&self) -> &[u16] {
        match &self.storage {
            ColdExpertStorage::Heap { gu_sc, .. } => gu_sc,
            ColdExpertStorage::TmpFileMmap { mmap, gu_sc, .. } => {
                bytemuck::cast_slice(&mmap[gu_sc.clone()])
            }
        }
    }

    fn as_gu_nv_sc(&self) -> &[u8] {
        match &self.storage {
            ColdExpertStorage::Heap { gu_nv_sc, .. } => gu_nv_sc,
            ColdExpertStorage::TmpFileMmap { mmap, gu_nv_sc, .. } => &mmap[gu_nv_sc.clone()],
        }
    }

    fn as_dn_qw(&self) -> &[u32] {
        match &self.storage {
            ColdExpertStorage::Heap { dn_qw, .. } => dn_qw,
            ColdExpertStorage::TmpFileMmap { mmap, dn_qw, .. } => {
                bytemuck::cast_slice(&mmap[dn_qw.clone()])
            }
        }
    }

    fn as_dn_sc(&self) -> &[u16] {
        match &self.storage {
            ColdExpertStorage::Heap { dn_sc, .. } => dn_sc,
            ColdExpertStorage::TmpFileMmap { mmap, dn_sc, .. } => {
                bytemuck::cast_slice(&mmap[dn_sc.clone()])
            }
        }
    }

    fn as_dn_nv_sc(&self) -> &[u8] {
        match &self.storage {
            ColdExpertStorage::Heap { dn_nv_sc, .. } => dn_nv_sc,
            ColdExpertStorage::TmpFileMmap { mmap, dn_nv_sc, .. } => &mmap[dn_nv_sc.clone()],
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
        Ok(CpuExpertView {
            gate_up_qw: slice_owned_expert(self.as_gu_qw(), expert_id, gu_qw_u32, "gu_qw")?,
            gate_up_sc: slice_owned_expert(self.as_gu_sc(), expert_id, gu_sc_f16, "gu_sc")?,
            down_qw: slice_owned_expert(self.as_dn_qw(), expert_id, dn_qw_u32, "dn_qw")?,
            down_sc: slice_owned_expert(self.as_dn_sc(), expert_id, dn_sc_f16, "dn_sc")?,
        })
    }

    /// Returns raw byte slices `[gu_qw, gu_sc, dn_qw, dn_sc]` for `expert_id` across all expert formats.
    pub(crate) fn view_raw_bytes(
        &self,
        expert_id: usize,
        gu_qw_b: usize,
        gu_sc_b: usize,
        dn_qw_b: usize,
        dn_sc_b: usize,
    ) -> Result<[&[u8]; 4], EngineError> {
        let gu_qw_all: &[u8] = bytemuck::cast_slice(self.as_gu_qw());
        let gu_nv_sc = self.as_gu_nv_sc();
        let gu_sc_all: &[u8] = if gu_nv_sc.is_empty() {
            bytemuck::cast_slice(self.as_gu_sc())
        } else {
            gu_nv_sc
        };
        let dn_qw_all: &[u8] = bytemuck::cast_slice(self.as_dn_qw());
        let dn_nv_sc = self.as_dn_nv_sc();
        let dn_sc_all: &[u8] = if dn_nv_sc.is_empty() {
            bytemuck::cast_slice(self.as_dn_sc())
        } else {
            dn_nv_sc
        };
        Ok([
            slice_owned_expert(gu_qw_all, expert_id, gu_qw_b, "gu_qw")?,
            slice_owned_expert(gu_sc_all, expert_id, gu_sc_b, "gu_sc")?,
            slice_owned_expert(dn_qw_all, expert_id, dn_qw_b, "dn_qw")?,
            slice_owned_expert(dn_sc_all, expert_id, dn_sc_b, "dn_sc")?,
        ])
    }

    /// Returns a zero-copy [`crate::causal_target::Nvfp4ColdExpertView`] for `expert_id`.
    #[expect(
        clippy::too_many_arguments,
        reason = "mirrors NVFP4 cold-expert dimensions and per-expert FP32 global scales"
    )]
    pub(crate) fn view_nvfp4(
        &self,
        expert_id: usize,
        gu_qw_u32: usize,
        gu_sc_u8: usize,
        dn_qw_u32: usize,
        dn_sc_u8: usize,
        gate_s2: f32,
        up_s2: f32,
        down_s2: f32,
    ) -> Result<crate::causal_target::Nvfp4ColdExpertView<'_>, EngineError> {
        Ok(crate::causal_target::Nvfp4ColdExpertView {
            gate_up_qw: slice_owned_expert(self.as_gu_qw(), expert_id, gu_qw_u32, "gu_qw")?,
            gate_up_sc: slice_owned_expert(self.as_gu_nv_sc(), expert_id, gu_sc_u8, "gu_sc")?,
            gate_s2,
            up_s2,
            down_qw: slice_owned_expert(self.as_dn_qw(), expert_id, dn_qw_u32, "dn_qw")?,
            down_sc: slice_owned_expert(self.as_dn_nv_sc(), expert_id, dn_sc_u8, "dn_sc")?,
            down_s2,
        })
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
        if let Some(ref pool) = self.cold_pool {
            if self.host_k_pages.len() == n_kv {
                return Ok(());
            }
            let win_pages = pool.window_pages();
            let page_stride = win_pages
                * self.host_layout.num_kv_heads
                * crate::flash_next::prep::kv_paged::KV_PAGE_TOKENS;
            let data_bytes = page_stride * self.host_layout.data_bytes_per_ht;
            let scale_bytes = page_stride * self.host_layout.scale_halves_per_ht * 2;
            let mut host_k_pages = Vec::with_capacity(n_kv);
            let mut host_v_pages = Vec::with_capacity(n_kv);
            let mut host_k_scales = Vec::with_capacity(n_kv);
            let mut host_v_scales = Vec::with_capacity(n_kv);
            for _ in 0..n_kv {
                host_k_pages.push(PinnedHostBuffer::alloc_aligned(ctx, data_bytes)?);
                host_v_pages.push(PinnedHostBuffer::alloc_aligned(ctx, data_bytes)?);
                host_k_scales.push(PinnedHostBuffer::alloc_aligned(ctx, scale_bytes)?);
                host_v_scales.push(PinnedHostBuffer::alloc_aligned(ctx, scale_bytes)?);
            }
            self.host_k_pages = host_k_pages;
            self.host_v_pages = host_v_pages;
            self.host_k_scales = host_k_scales;
            self.host_v_scales = host_v_scales;
            self.host_cap_tokens = self.host_layout.max_tokens;
            return Ok(());
        }
        if self.host_k_pages.len() == n_kv && needed_tokens <= self.host_cap_tokens {
            return Ok(());
        }
        let target_tokens =
            Self::target_host_backing_tokens(needed_tokens, self.host_layout.max_tokens);
        let target_pages = target_tokens
            .div_ceil(crate::flash_next::prep::kv_paged::KV_PAGE_TOKENS)
            .min(self.host_layout.max_pages)
            .max(1);
        let page_stride = target_pages
            * self.host_layout.num_kv_heads
            * crate::flash_next::prep::kv_paged::KV_PAGE_TOKENS;
        let data_bytes = page_stride * self.host_layout.data_bytes_per_ht;
        let scale_bytes = page_stride * self.host_layout.scale_halves_per_ht * 2;

        if self.host_k_pages.is_empty() {
            let mut host_k_pages = Vec::with_capacity(n_kv);
            let mut host_v_pages = Vec::with_capacity(n_kv);
            let mut host_k_scales = Vec::with_capacity(n_kv);
            let mut host_v_scales = Vec::with_capacity(n_kv);
            for _ in 0..n_kv {
                host_k_pages.push(PinnedHostBuffer::alloc_aligned(ctx, data_bytes)?);
                host_v_pages.push(PinnedHostBuffer::alloc_aligned(ctx, data_bytes)?);
                host_k_scales.push(PinnedHostBuffer::alloc_aligned(ctx, scale_bytes)?);
                host_v_scales.push(PinnedHostBuffer::alloc_aligned(ctx, scale_bytes)?);
            }
            self.host_k_pages = host_k_pages;
            self.host_v_pages = host_v_pages;
            self.host_k_scales = host_k_scales;
            self.host_v_scales = host_v_scales;
            self.host_cap_tokens = target_pages * crate::flash_next::prep::kv_paged::KV_PAGE_TOKENS;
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
        self.host_cap_tokens = target_pages * crate::flash_next::prep::kv_paged::KV_PAGE_TOKENS;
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
        let mut hk: Vec<&mut [u8]> = self
            .host_k_pages
            .iter_mut()
            .map(PinnedHostBuffer::as_bytes_mut)
            .collect();
        let mut hv: Vec<&mut [u8]> = self
            .host_v_pages
            .iter_mut()
            .map(PinnedHostBuffer::as_bytes_mut)
            .collect();
        let mut hks: Vec<&mut [u8]> = self
            .host_k_scales
            .iter_mut()
            .map(PinnedHostBuffer::as_bytes_mut)
            .collect();
        let mut hvs: Vec<&mut [u8]> = self
            .host_v_scales
            .iter_mut()
            .map(PinnedHostBuffer::as_bytes_mut)
            .collect();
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

/// Shared multi-slot VRAM KV page allocator + per-slot H2D sync cursor (allocated only when `max_batch_size > 1`).
pub struct FlashNextKvPool {
    pub(crate) pool: MultiSlotPagePool,
    pub(crate) synced_pages: Vec<usize>,
    /// Per-slot pinned mirror of each slot's device KV page table (`h_pt_stage[slot][page * 4..]`).
    /// Disjoint per-slot buffers and monotonic per-page offsets allow async in-order `compute()`
    /// H2D copies without `list.synchronize()?` stalls (`reset_slot_state`/`reset_states` sync before reuse).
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
        let mut h_pt_stage = Vec::with_capacity(max_slots);
        for _ in 0..max_slots {
            h_pt_stage.push(PinnedHostBuffer::alloc_aligned(ctx, stage_bytes)?);
        }
        Ok(Self {
            pool: MultiSlotPagePool::new(total_pages, per_slot_max_pages, max_slots)?,
            synced_pages: vec![0; max_slots],
            h_pt_stage,
        })
    }

    /// Resets `slot` in the shared physical pool and clears its sync cursor.
    pub(crate) fn reset_slot(&mut self, slot: usize) {
        self.pool.reset_slot(slot);
        if let Some(s) = self.synced_pages.get_mut(slot) {
            *s = 0;
        }
    }

    /// Truncates `slot` to `valid_tokens` and clamps its sync cursor.
    pub(crate) fn truncate_to_tokens(&mut self, slot: usize, valid_tokens: usize) {
        self.pool.truncate_to_tokens(slot, valid_tokens);
        if let Some(s) = self.synced_pages.get_mut(slot) {
            *s = (*s).min(self.pool.page_table(slot).len());
        }
    }
}

/// Lightweight device/host staging scratch for batched `M = B` (`B >= 2, k = 0`) decode.
/// Allocated only when `max_batch_size > 1` (`~18 KiB` VRAM).
pub struct BatchDecodeScratch {
    pub(crate) d_batch_routed_pack: DeviceBuffer,
    pub(crate) h_batch_routed_pack: PinnedHostBuffer,
    pub(crate) d_dev_hot_batch_meta: DeviceBuffer,
    pub(crate) h_topk_vals: PinnedHostBuffer,
    pub(crate) h_topk_ids: PinnedHostBuffer,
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
    pub(crate) gu_quant: ExpertQuant,
    pub(crate) dn_quant: ExpertQuant,
    pub(crate) gu_qw_u32: usize,
    pub(crate) gu_sc_bytes: usize,
    pub(crate) dn_qw_u32: usize,
    pub(crate) dn_sc_bytes: usize,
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
    pub(crate) host_layers: Vec<HostLayerColdExperts>,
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
    pub(crate) prefill_chunk_m: usize,
    pub(crate) pcie_miss_cap: usize,
    pub(crate) enable_eplb: bool,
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
            prompt_len,
            cap_tokens,
            half_rot,
            self.config.rope_theta,
            self.config.hidden_size as usize,
            inputs,
        )?;
        self.active_multimodal = Some(mm);
        Ok(())
    }

    /// Releases any per-request multimodal state and temporary device M-RoPE buffers (`0 B` steady VRAM).
    pub(crate) fn clear_multimodal_inputs(&mut self) {
        self.active_multimodal = None;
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

    /// Contiguous GDN conv1d state slice for all GDN layers of `slot`.
    #[inline]
    #[must_use]
    pub(crate) fn gdn_conv_all_slot(&self, slot: usize) -> DevSlice {
        if slot == 0 {
            self.gdn_conv_all
        } else {
            self.extra_gdn_conv_all[slot - 1]
        }
    }

    /// Contiguous GDN recurrent state slice for all local GDN layers of `slot`.
    #[inline]
    #[must_use]
    pub(crate) fn gdn_rec_all_slot(&self, slot: usize) -> DevSlice {
        if slot == 0 {
            self.gdn_rec_all
        } else {
            self.extra_gdn_rec_all[slot - 1]
        }
    }

    /// Per-layer GDN conv1d state slice for `slot`.
    #[inline]
    #[must_use]
    pub(crate) fn layer_gdn_conv_slot(&self, layer: usize, slot: usize) -> DevSlice {
        if slot == 0 {
            self.layers[layer].gdn_conv_state
        } else {
            let gdn_idx = self.layers[layer].gdn_idx as usize;
            self.extra_gdn_conv_all[slot - 1].offset_bytes(gdn_idx * self.gdn_conv_layer_bytes)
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
        let primary_addr = self.gdn_rec_all.addr + off;
        let alt_addr = alt.device_addr() + off;
        Ok(if self.gdn_rec_swapped {
            (alt_addr, primary_addr)
        } else {
            (primary_addr, alt_addr)
        })
    }

    /// Flips Slot 0's active GDN recurrent buffer after an accepted `M=2` ping-pong verify step.
    #[inline]
    pub(crate) fn flip_gdn_rec_pingpong(&mut self) {
        self.gdn_rec_swapped = !self.gdn_rec_swapped;
    }

    /// Resets Slot 0's active GDN recurrent buffer back to `gdn_rec_all` (call when clearing/overwriting Slot 0).
    #[inline]
    pub(crate) fn reset_gdn_rec_pingpong(&mut self) {
        self.gdn_rec_swapped = false;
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
        let dst_slab = self.state_arena.slab_mut(self.gdn_rec_all.alloc.slab_idx)?;
        let dst_off = self.gdn_rec_all.alloc.offset + self.gdn_rec_all.inner_off;
        self.runtime
            .compute()?
            .copy_d2d_at(dst_slab, dst_off, alt, 0, rec_bytes, None, &[])?;
        self.gdn_rec_swapped = false;
        Ok(())
    }

    /// Per-layer authoritative GDN recurrent state device address for `slot`.
    #[inline]
    #[must_use]
    pub(crate) fn layer_gdn_rec_addr(&self, layer: usize, slot: usize) -> u64 {
        if slot == 0 {
            if self.gdn_rec_swapped {
                if let Some(alt) = self.gdn_rec_alt.as_ref() {
                    let gdn_idx = self.layers[layer].gdn_idx as usize;
                    return alt.device_addr() + (gdn_idx * self.gdn_rec_layer_bytes) as u64;
                }
            }
            self.layers[layer].gdn_rec_state.addr
        } else {
            let gdn_idx = self.layers[layer].gdn_idx as usize;
            self.extra_gdn_rec_all[slot - 1]
                .offset_bytes(gdn_idx * self.gdn_rec_layer_bytes)
                .addr
        }
    }

    /// Per-layer QSA compressed indexer key cache slice for `slot`.
    #[inline]
    #[must_use]
    pub(crate) fn layer_qsa_k_idx_slot(&self, layer: usize, slot: usize) -> DevSlice {
        if slot == 0 {
            self.layers[layer].qsa_k_idx_cache
        } else {
            self.extra_qsa_k_idx[slot - 1][layer]
        }
    }

    /// Device address of `slot`'s VRAM KV page table.
    #[inline]
    #[must_use]
    pub(crate) fn kv_page_table_addr(&self, slot: usize) -> u64 {
        if slot == 0 {
            self.d_kv_page_table.device_addr()
        } else {
            self.extra_kv_page_tables[slot - 1].device_addr()
        }
    }

    /// Mutable reference to `slot`'s host-sparse KV mirror, if allocated.
    #[inline]
    pub(crate) fn host_sparse_kv_slot(&self, slot: usize) -> Option<&QsaHostSparseKv> {
        if slot == 0 {
            self.host_sparse_kv.as_ref()
        } else {
            self.extra_host_sparse_kv
                .get(slot - 1)
                .and_then(Option::as_ref)
        }
    }

    /// Mutable reference to `slot`'s host-sparse KV mirror, if allocated.
    #[inline]
    pub(crate) fn host_sparse_kv_slot_mut(&mut self, slot: usize) -> Option<&mut QsaHostSparseKv> {
        if slot == 0 {
            self.host_sparse_kv.as_mut()
        } else {
            self.extra_host_sparse_kv
                .get_mut(slot - 1)
                .and_then(Option::as_mut)
        }
    }

    /// Two-token PLE N-gram history `[tok_prev2, tok_prev1]` for `slot`.
    #[inline]
    #[must_use]
    pub(crate) fn tok_hist_slot(&self, slot: usize) -> [i32; 2] {
        if slot == 0 {
            self.tok_hist
        } else {
            self.extra_tok_hist[slot - 1]
        }
    }

    /// Updates the two-token PLE N-gram history `[tok_prev2, tok_prev1]` for `slot`.
    #[inline]
    pub(crate) fn set_tok_hist_slot(&mut self, slot: usize, hist: [i32; 2]) {
        if slot == 0 {
            self.tok_hist = hist;
        } else {
            self.extra_tok_hist[slot - 1] = hist;
        }
    }

    /// Returns allocated VRAM KV token count for `slot`.
    #[inline]
    #[must_use]
    pub(crate) fn kv_allocated_tokens_slot(&self, slot: usize) -> usize {
        if let Some(pool) = self.kv_pool.as_ref() {
            pool.pool.allocated_tokens(slot)
        } else {
            self.kv_alloc.allocated_tokens()
        }
    }

    /// Returns the host-side logical-to-physical VRAM page table slice for `slot`.
    #[inline]
    #[must_use]
    pub(crate) fn kv_page_table_host_slot(&self, slot: usize) -> &[i32] {
        if let Some(pool) = self.kv_pool.as_ref() {
            pool.pool.page_table(slot)
        } else {
            self.kv_alloc.page_table()
        }
    }

    /// Returns `true` if `slot` can allocate enough shared VRAM KV pages to fit `total_tokens`.
    #[inline]
    #[must_use]
    pub(crate) fn can_fit_kv_slot(&self, slot: usize, total_tokens: usize) -> bool {
        let vram_need = total_tokens.min(self.qsa_vram_cap_tokens);
        if let Some(pool) = self.kv_pool.as_ref() {
            pool.pool.can_fit_tokens(slot, vram_need)
        } else {
            vram_need <= self.qsa_vram_cap_tokens
        }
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

        let nv1 = cold.view_nvfp4(1, 2, 1, 1, 1, 0.5, 0.25, 0.75).unwrap();
        assert_eq!(nv1.gate_up_qw, &[3, 4]);
        assert_eq!(nv1.gate_up_sc, &[12]);
        assert_eq!(nv1.down_qw, &[8]);
        assert_eq!(nv1.down_sc, &[14]);

        let raw = cold.view_raw_bytes(1, 8, 1, 4, 1).unwrap();
        assert_eq!(raw[1], &[12]);
        assert_eq!(raw[3], &[14]);

        drop(cold);
        assert_eq!(std::fs::read_dir(dir.path()).unwrap().count(), 0);
    }
}
