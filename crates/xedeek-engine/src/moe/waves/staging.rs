//! Host/device staging buffers, LBL host workspace, and raw byte-staging helpers for
//! 2-bank PCIe cold-expert waves.

use bytemuck::cast_slice;
use xedeek_gpu::{
    DeviceBuffer, Event, EventPool, L0Context, L0Runtime, PinnedHostBuffer, DEFAULT_ARENA_ALIGNMENT,
};

use crate::causal_target::{DevSlice, ExpertByteLens, ExpertQuant, MAX_VERIFY_M};
use crate::moe::cold::{ColdMoeSpec, ExpertBlobLayout, HostLayerColdExperts, MoneLayerCold};
use crate::moe::kernels::PackedMoeIo;
use crate::moe::loader::{MoeGpuCtx, PackedWaveStaging};
use crate::moe::packs::{
    moe_meta_bytes, LBL_WINDOW_TOKENS, PREFILL_CHUNK_M, PREFILL_META_GROUP_STRIDE,
    SIZEOF_LBL_MOE_WAVE_META, SIZEOF_PREFILL_MOE_META,
};
use crate::moe::plan::WaveExpertPlan;
use crate::EngineError;

pub(super) const NO_WAIT: &[&Event] = &[];

/// Minimum token chunk size (`M > MAX_VERIFY_M`) where SplitPhase (`NemoChonk`) streams cold
/// `MXFP4_G32` experts through 2-bank PCIe GPU waves instead of pure CPU `SpinPool`.
pub(in crate::moe) const SPLIT_WAVE_MIN_M: usize = MAX_VERIFY_M + 1;

/// Returns whether `SplitPhase` grouped MoE should stream cold experts via 2-bank PCIe GPU waves.
#[inline]
#[must_use]
pub(in crate::moe) const fn split_prefill_uses_waves(
    m: usize,
    has_cold: bool,
    has_staging: bool,
) -> bool {
    m >= SPLIT_WAVE_MIN_M && has_cold && has_staging
}

#[inline]
pub(super) const fn align256(n: usize) -> usize {
    (n + DEFAULT_ARENA_ALIGNMENT - 1) & !(DEFAULT_ARENA_ALIGNMENT - 1)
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
        let ev = rt.create_event_pool(2)?;
        let (hb, a) = (want_w * hidden * 2, |n| rt.alloc_pinned_aligned(n));
        Ok(Self {
            cap_w: want_w,
            x_hc: a(hb * 4)?,
            x_norm: a(hb)?,
            shared_out: a(hb)?,
            hot_out: a(hb)?,
            y_cpu: a(hb)?,
            mlp_post: a(want_w * 16)?,
            shared_hc_post: a(want_w * 16)?,
            routed_ids: a(want_w * top_k * 4)?,
            routed_wts: a(want_w * top_k * 4)?,
            routed_keff: a(want_w * 4)?,
            h_hot_meta: [a(SIZEOF_PREFILL_MOE_META)?, a(SIZEOF_PREFILL_MOE_META)?],
            h_wave_meta: [a(SIZEOF_LBL_MOE_WAVE_META)?, a(SIZEOF_LBL_MOE_WAVE_META)?],
            hot_meta_ev: [ev.create_event()?, ev.create_event()?],
            clamped_toks: vec![0; want_w],
            chunk_has_hot: vec![false; want_w.div_ceil(chunk_cap)],
        })
    }
}

/// Returns the maximum LBL window token count supported by scratch memory sizes.
#[must_use]
pub(crate) fn max_lbl_window_tokens(
    hidden: usize,
    top_k: usize,
    x_hc_alloc_bytes: usize,
    moe_pair_out_bytes: usize,
) -> usize {
    if hidden == 0 || top_k == 0 {
        return PREFILL_CHUNK_M;
    }
    let meta_b = usize::from(x_hc_alloc_bytes < SIZEOF_LBL_MOE_WAVE_META)
        * align256(SIZEOF_LBL_MOE_WAVE_META);
    let min_pair = align256(128 * hidden * 2);
    (1..=LBL_WINDOW_TOKENS / PREFILL_CHUNK_M)
        .rev()
        .map(|k| k * PREFILL_CHUNK_M)
        .find(|&w| 2 * align256(w * hidden * 2) + meta_b + min_pair <= moe_pair_out_bytes)
        .unwrap_or(PREFILL_CHUNK_M)
}

/// Borrowed 2-bank PCIe destination planes (arena `DevSlice`s for `Packed` or owned `DeviceBuffer`s for `SplitPhase`).
pub(in crate::moe) enum PcieDsts<'a> {
    Arena(&'a [DevSlice; 6]),
    Owned(&'a mut [Option<DeviceBuffer>; 6]),
}

impl PcieDsts<'_> {
    pub(super) fn addrs(&self) -> [u64; 6] {
        match self {
            Self::Arena(d) => d.map(DevSlice::addr),
            Self::Owned(d) => {
                std::array::from_fn(|i| d[i].as_ref().map_or(0, DeviceBuffer::device_addr))
            }
        }
    }

    pub(super) fn plane_bytes(&self, lens: ExpertByteLens, gu_gs_bytes: usize) -> [usize; 6] {
        let a = self.addrs();
        ExpertBlobLayout::from_lens(
            lens,
            usize::from(a[2] != 0) * gu_gs_bytes,
            usize::from(a[4] != 0) * 4,
        )
        .wave_plane_sizes()
    }

    pub(super) fn has_capacity(&self, cap: usize, eb: [usize; 6]) -> bool {
        (0..6).filter(|&p| eb[p] > 0).all(|p| {
            let need = cap.saturating_mul(eb[p]);
            match self {
                Self::Arena(d) => d[p].addr() != 0 && d[p].alloc_bytes() >= need,
                Self::Owned(d) => d[p].as_ref().is_some_and(|b| b.len() >= need),
            }
        })
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "copies one staged wave plane to arena or owned VRAM bank"
    )]
    pub(super) fn copy_h2d(
        &mut self,
        gpu: &mut MoeGpuCtx<'_>,
        plane: usize,
        dst_off: usize,
        stage: &PinnedHostBuffer,
        src_off: usize,
        len: usize,
        sig: Option<&Event>,
    ) -> Result<(), EngineError> {
        let copy_l = gpu.runtime.copy()?;
        match self {
            Self::Arena(d) => {
                d[plane].offset_bytes(dst_off).copy_h2d(
                    gpu.ws_arena,
                    copy_l,
                    stage,
                    src_off,
                    len,
                    sig,
                    NO_WAIT,
                )?;
            }
            Self::Owned(d) => {
                let dst = d[plane].as_mut().ok_or_else(|| {
                    EngineError::Runtime(format!("missing PCIe wave plane {plane}"))
                })?;
                copy_l.copy_h2d_at(dst, dst_off, stage, src_off, len, sig, NO_WAIT)?;
            }
        }
        Ok(())
    }
}

/// Borrowed 2-bank pinned staging and event handles shared between `PackedWaveStaging` and `SplitWaveStaging`.
pub(in crate::moe) struct WaveStagingRef<'a> {
    pub(in crate::moe) h_pcie_stage: &'a mut PinnedHostBuffer,
    pub(in crate::moe) h_wave_meta: &'a mut [PinnedHostBuffer; 2],
    pub(in crate::moe) ev_dma: &'a [Event; 2],
    pub(in crate::moe) ev_wc: &'a [Event; 2],
    pub(in crate::moe) ev_wm: &'a [Event; 2],
    pub(in crate::moe) pcie_miss_cap: usize,
    pub(in crate::moe) bank_busy: Option<&'a mut [bool; 2]>,
}

impl<'a> WaveStagingRef<'a> {
    pub(in crate::moe) fn from_packed(pk: &'a mut PackedWaveStaging) -> Self {
        Self {
            h_pcie_stage: &mut pk.h_pcie_stage,
            h_wave_meta: &mut pk.h_wave_meta,
            ev_dma: &pk.ev_dma,
            ev_wc: &pk.ev_wc,
            ev_wm: &pk.ev_wm,
            pcie_miss_cap: pk.pcie_miss_cap,
            bank_busy: None,
        }
    }
}

/// Owned 2-bank PCIe cold-expert staging buffers for `MoeExecMode::SplitPhase` (`NemoChonk`).
pub(in crate::moe) struct SplitWaveStaging {
    h_pcie_stage: PinnedHostBuffer,
    h_wave_meta: [PinnedHostBuffer; 2],
    ev_dma: [Event; 2],
    ev_wc: [Event; 2],
    ev_wm: [Event; 2],
    pcie_miss_cap: usize,
    gu_gs_bytes: usize,
    wave_max_groups: usize,
    wave_max_m: usize,
    wave_meta_bytes: usize,
    bank_busy: [bool; 2],
    d_pcie_dsts: [Option<DeviceBuffer>; 6],
}

impl SplitWaveStaging {
    pub(in crate::moe) fn alloc(
        ctx: &L0Context,
        ev_pool: &EventPool,
        lens: ExpertByteLens,
        (gu_q, dn_q, gu_gs_bytes): (ExpertQuant, ExpertQuant, usize),
        pcie_miss_cap: usize,
        max_chunk_m: usize,
    ) -> Result<Self, EngineError> {
        let cap = pcie_miss_cap.max(2);
        let bank_exp = (cap / 2).max(1);
        let wave_max_groups =
            (bank_exp * max_chunk_m.div_ceil(PREFILL_META_GROUP_STRIDE)).max(bank_exp);
        let wave_meta_bytes = moe_meta_bytes(wave_max_groups, max_chunk_m);
        let has_gs = |q: ExpertQuant| {
            q.to_tensor_dtype()
                .quant_spec()
                .is_some_and(|s| s.has_global_scale)
        };
        let eb = ExpertBlobLayout::from_lens(
            lens,
            usize::from(has_gs(gu_q)) * gu_gs_bytes,
            usize::from(has_gs(dn_q)) * 4,
        )
        .wave_plane_sizes();
        let stride: usize = eb.iter().sum();
        let mut d_pcie_dsts: [Option<DeviceBuffer>; 6] = [None, None, None, None, None, None];
        for p in 0..6 {
            if eb[p] > 0 {
                d_pcie_dsts[p] = Some(DeviceBuffer::alloc_aligned(ctx, cap * eb[p])?);
            }
        }
        let pin = |b: usize| PinnedHostBuffer::alloc_aligned(ctx, b.max(64));
        let ev = || ev_pool.create_event();
        Ok(Self {
            h_pcie_stage: pin(cap * stride)?,
            h_wave_meta: [pin(wave_meta_bytes)?, pin(wave_meta_bytes)?],
            ev_dma: [ev()?, ev()?],
            ev_wc: [ev()?, ev()?],
            ev_wm: [ev()?, ev()?],
            pcie_miss_cap: cap,
            gu_gs_bytes,
            wave_max_groups,
            wave_max_m: max_chunk_m,
            wave_meta_bytes,
            bank_busy: [false, false],
            d_pcie_dsts,
        })
    }

    pub(in crate::moe) fn vram_bytes(&self) -> u64 {
        self.d_pcie_dsts
            .iter()
            .flatten()
            .map(|b| b.len() as u64)
            .sum()
    }

    pub(in crate::moe) const fn wave_meta_cfg(&self) -> (usize, usize, usize) {
        (self.wave_max_groups, self.wave_max_m, self.wave_meta_bytes)
    }

    pub(in crate::moe) fn wait_banks_idle(&mut self) -> Result<(), EngineError> {
        for (busy, ev) in self.bank_busy.iter_mut().zip(&self.ev_wc) {
            if std::mem::take(busy) {
                ev.wait()?;
            }
        }
        Ok(())
    }

    pub(in crate::moe) fn can_stream(&self, lens: ExpertByteLens) -> bool {
        let exp_b = lens.total_bytes();
        let eb = ExpertBlobLayout::from_lens(
            lens,
            usize::from(self.d_pcie_dsts[2].is_some()) * self.gu_gs_bytes,
            usize::from(self.d_pcie_dsts[4].is_some()) * 4,
        )
        .wave_plane_sizes();
        let stride: usize = eb.iter().sum();
        let has_cap = (0..6).filter(|&p| eb[p] > 0).all(|p| {
            self.d_pcie_dsts[p]
                .as_ref()
                .is_some_and(|b| b.len() >= self.pcie_miss_cap.saturating_mul(eb[p]))
        });
        self.pcie_miss_cap >= 2
            && exp_b > 0
            && has_cap
            && self.h_pcie_stage.len() >= self.pcie_miss_cap.saturating_mul(stride)
    }

    pub(in crate::moe) const fn pcie_miss_cap(&self) -> usize {
        self.pcie_miss_cap
    }

    pub(super) fn staging_and_dsts(&mut self) -> (WaveStagingRef<'_>, PcieDsts<'_>) {
        (
            WaveStagingRef {
                h_pcie_stage: &mut self.h_pcie_stage,
                h_wave_meta: &mut self.h_wave_meta,
                ev_dma: &self.ev_dma,
                ev_wc: &self.ev_wc,
                ev_wm: &self.ev_wm,
                pcie_miss_cap: self.pcie_miss_cap,
                bank_busy: Some(&mut self.bank_busy),
            },
            PcieDsts::Owned(&mut self.d_pcie_dsts),
        )
    }
}

/// Checks whether a `PackedWaveStaging` and arena `pcie_dsts` can stream 2-bank PCIe cold waves.
pub(in crate::moe) fn packed_can_stream(
    pk: &PackedWaveStaging,
    dsts: &[DevSlice; 6],
    lens: ExpertByteLens,
    gu_gs_bytes: usize,
) -> bool {
    let exp_b = lens.total_bytes();
    let d = PcieDsts::Arena(dsts);
    let eb = d.plane_bytes(lens, gu_gs_bytes);
    let stride: usize = eb.iter().sum();
    pk.pcie_miss_cap >= 2
        && exp_b > 0
        && d.has_capacity(pk.pcie_miss_cap, eb)
        && pk.h_pcie_stage.len() >= pk.pcie_miss_cap.saturating_mul(stride)
}

/// Concrete borrowed GPU/DMA environment for [`super::run_cold_waves`] (0 `dyn`, 0 extra allocs).
pub(crate) struct ColdWaveEnv<'a, 'b> {
    pub(crate) gpu: &'a mut MoeGpuCtx<'b>,
    pub(in crate::moe) pk: WaveStagingRef<'a>,
    pub(in crate::moe) dsts: PcieDsts<'a>,
    pub(crate) num_experts: usize,
    pub(crate) top_k: usize,
    pub(crate) lens: ExpertByteLens,
    pub(crate) spec: ColdMoeSpec,
    pub(crate) io: PackedMoeIo,
}

impl ColdWaveEnv<'_, '_> {
    pub(super) fn can_stream_waves(&self) -> bool {
        let (exp_b, cap) = (self.lens.total_bytes(), self.pk.pcie_miss_cap);
        let eb = self
            .dsts
            .plane_bytes(self.lens, self.spec.activation.nvfp4_gu_gs_bytes());
        let stride: usize = eb.iter().sum();
        cap >= 2
            && exp_b > 0
            && self.dsts.has_capacity(cap, eb)
            && self.pk.h_pcie_stage.len() >= cap.saturating_mul(stride)
    }
}

pub(crate) enum ColdWaveMode<'a> {
    Chunk {
        m: usize,
        prior_init: bool,
        mcfg: (usize, usize, usize),
        d_meta: &'a mut DeviceBuffer,
        h_x_norm: &'a PinnedHostBuffer,
        h_y_cpu: &'a mut PinnedHostBuffer,
    },
    Lbl {
        lbl_ws: &'a mut LblHostWorkspace,
        win_m: usize,
        cap: usize,
        chunks: usize,
        any_hot: bool,
    },
}

#[inline]
pub(in crate::moe) fn read_prefill_gpu_min_toks_env() -> i32 {
    std::env::var("XEDEEK_PREFILL_GPU_MIN_TOKS")
        .ok()
        .and_then(|s| s.trim().parse::<i32>().ok())
        .unwrap_or(-1)
}

pub(super) struct ColdWaveGeom {
    pub(super) total_m: usize,
    pub(super) prior_init: bool,
    pub(super) mcfg: (usize, usize, usize),
    pub(super) io_addrs: [u64; 3],
    pub(super) moe_mid_addr: u64,
    pub(super) io: [DevSlice; 3],
}

pub(in crate::moe) fn stage_wave_bytes(
    stage: &mut [u8],
    host: &HostLayerColdExperts,
    mone: Option<&MoneLayerCold>,
    lens: ExpertByteLens,
    lgs: (&[f32], &[f32]),
    wave: &[WaveExpertPlan],
    (bank_exp, eb, pbk): (usize, [usize; 6], usize),
) -> Result<[usize; 6], EngineError> {
    let sbase = pbk * bank_exp;
    let mut offs = [sbase * eb.iter().sum::<usize>(); 6];
    for i in 1..6 {
        offs[i] = offs[i - 1] + bank_exp * eb[i - 1];
    }
    let gu_stride = eb[2] / 4;
    for (i, ge) in wave.iter().enumerate() {
        let bank_idx = match mone {
            Some(m) => m.compact_of(ge.expert_id)?,
            None => ge.expert_id,
        };
        let raws = host.view_raw_bytes(bank_idx, lens)?;
        let gg: &[u8] = if eb[2] > 0 && !lgs.0.is_empty() {
            cast_slice(&lgs.0[gu_stride * bank_idx..gu_stride * (bank_idx + 1)])
        } else {
            &[]
        };
        let dg_b = lgs.1.get(bank_idx).copied().unwrap_or(0.0).to_le_bytes();
        let dg = if eb[4] > 0 && !lgs.1.is_empty() {
            &dg_b[..]
        } else {
            &[]
        };
        for (p, src) in [raws[0], raws[1], gg, raws[2], dg, raws[3]]
            .into_iter()
            .enumerate()
            .filter(|(_, s)| !s.is_empty())
        {
            stage[offs[p] + i * eb[p]..offs[p] + (i + 1) * eb[p]].copy_from_slice(src);
        }
    }
    Ok(offs)
}
