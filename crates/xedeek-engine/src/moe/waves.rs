//! Thin 2-bank ping-pong PCIe cold-expert wave executor overlapped concurrently with
//! Zen 4 AVX-512 sparse tail execution for both `M <= 512` and `LBL`, driven by
//! [`super::plan::PcieWaveSchedule`].

use std::collections::BTreeMap;

use bytemuck::{cast_slice, cast_slice_mut};
use xedeek_cpu::CpuMoeEngine;
use xedeek_gpu::{
    DeviceBuffer, Event, EventPool, L0Context, L0Runtime, MiscKernels, PinnedHostBuffer,
    DEFAULT_ARENA_ALIGNMENT,
};

use crate::causal_target::{DevSlice, ExpertByteLens, ExpertQuant, MAX_VERIFY_M};
use crate::policy::ExpertResidencyTracker;
use crate::EngineError;

use super::cold::{
    ColdMoeSpec, HostLayerColdExperts, HotExpertSlices, MoneLayerCold, PreparedColdPrefill,
};
use super::kernels::{
    dispatch_grouped_moe_pair, GroupedMoeDispatch, GroupedMoeIo, HotExpertAddrs, PackedMoeIo,
};
use super::loader::{MoeGpuCtx, OwnedLayerExperts, PackedWaveStaging, SplitMoeScratch};
use super::meta::{record_prefill_rows, GroupedHotMeta};
use super::packs::{
    moe_meta_bytes, MoeMetaMut, LBL_META_MAX_GROUPS, LBL_WINDOW_TOKENS, PREFILL_CHUNK_M,
    PREFILL_META_GROUP_STRIDE, PREFILL_META_MAX_GROUPS, SIZEOF_LBL_MOE_WAVE_META,
    SIZEOF_PREFILL_MOE_META,
};
use super::plan::{
    plan_moe_step, plan_pcie_waves, ColdCpuWorkItem, ColdPlanMode, HotPlanMode, MoeRoutes,
    MoeStepConfig, PcieWaveSchedule, ResidencySnapshot, WaveExpertPlan, WavePlanConfig,
};

const NO_WAIT: &[&Event] = &[];
/// Minimum token chunk size (`M > MAX_VERIFY_M`) where SplitPhase (`NemoChonk`) streams cold
/// `MXFP4_G32` experts through 2-bank PCIe GPU waves instead of pure CPU `SpinPool`.
pub(super) const SPLIT_WAVE_MIN_M: usize = MAX_VERIFY_M + 1;

/// Returns whether `SplitPhase` grouped MoE should stream cold experts via 2-bank PCIe GPU waves.
#[inline]
#[must_use]
pub(super) const fn split_prefill_uses_waves(m: usize, has_cold: bool, has_staging: bool) -> bool {
    m >= SPLIT_WAVE_MIN_M && has_cold && has_staging
}

#[inline]
pub(crate) const fn align256(n: usize) -> usize {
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
pub(super) enum PcieDsts<'a> {
    Arena(&'a [DevSlice; 6]),
    Owned(&'a mut [Option<DeviceBuffer>; 6]),
}

impl PcieDsts<'_> {
    fn addrs(&self) -> [u64; 6] {
        match self {
            Self::Arena(d) => d.map(DevSlice::addr),
            Self::Owned(d) => {
                std::array::from_fn(|i| d[i].as_ref().map_or(0, DeviceBuffer::device_addr))
            }
        }
    }

    fn plane_bytes(&self, lens: ExpertByteLens, gu_gs_bytes: usize) -> [usize; 6] {
        let (pb, a) = (lens.as_bytes_array(), self.addrs());
        [
            pb[0],
            pb[1],
            usize::from(a[2] != 0) * gu_gs_bytes,
            pb[2],
            usize::from(a[4] != 0) * 4,
            pb[3],
        ]
    }

    fn has_capacity(&self, cap: usize, eb: [usize; 6]) -> bool {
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
    fn copy_h2d(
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
pub(super) struct WaveStagingRef<'a> {
    pub(super) h_pcie_stage: &'a mut PinnedHostBuffer,
    pub(super) h_wave_meta: &'a mut [PinnedHostBuffer; 2],
    pub(super) ev_dma: &'a [Event; 2],
    pub(super) ev_wc: &'a [Event; 2],
    pub(super) ev_wm: &'a [Event; 2],
    pub(super) pcie_miss_cap: usize,
    pub(super) bank_busy: Option<&'a mut [bool; 2]>,
}

impl<'a> WaveStagingRef<'a> {
    pub(super) fn from_packed(pk: &'a mut PackedWaveStaging) -> Self {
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
pub(super) struct SplitWaveStaging {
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
    pub(super) fn alloc(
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
        let pb = lens.as_bytes_array();
        let eb = [
            pb[0],
            pb[1],
            usize::from(gu_q == ExpertQuant::Nvfp4G16) * gu_gs_bytes,
            pb[2],
            usize::from(dn_q == ExpertQuant::Nvfp4G16) * 4,
            pb[3],
        ];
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

    pub(super) fn vram_bytes(&self) -> u64 {
        self.d_pcie_dsts
            .iter()
            .flatten()
            .map(|b| b.len() as u64)
            .sum()
    }

    pub(super) const fn wave_meta_cfg(&self) -> (usize, usize, usize) {
        (self.wave_max_groups, self.wave_max_m, self.wave_meta_bytes)
    }

    pub(super) fn wait_banks_idle(&mut self) -> Result<(), EngineError> {
        for (busy, ev) in self.bank_busy.iter_mut().zip(&self.ev_wc) {
            if std::mem::take(busy) {
                ev.wait()?;
            }
        }
        Ok(())
    }

    pub(super) fn can_stream(&self, lens: ExpertByteLens) -> bool {
        let exp_b = lens.total_bytes();
        let pb = lens.as_bytes_array();
        let eb = [
            pb[0],
            pb[1],
            usize::from(self.d_pcie_dsts[2].is_some()) * self.gu_gs_bytes,
            pb[2],
            usize::from(self.d_pcie_dsts[4].is_some()) * 4,
            pb[3],
        ];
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

    pub(super) const fn pcie_miss_cap(&self) -> usize {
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
pub(super) fn packed_can_stream(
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

/// Concrete borrowed GPU/DMA environment for [`run_cold_waves`] (0 `dyn`, 0 extra allocs).
pub(crate) struct ColdWaveEnv<'a, 'b> {
    pub(crate) gpu: &'a mut MoeGpuCtx<'b>,
    pub(super) pk: WaveStagingRef<'a>,
    pub(super) dsts: PcieDsts<'a>,
    pub(crate) num_experts: usize,
    pub(crate) top_k: usize,
    pub(crate) lens: ExpertByteLens,
    pub(crate) spec: ColdMoeSpec,
    pub(crate) io: PackedMoeIo,
}

impl ColdWaveEnv<'_, '_> {
    fn can_stream_waves(&self) -> bool {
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
pub(super) fn read_prefill_gpu_min_toks_env() -> i32 {
    std::env::var("XEDEEK_PREFILL_GPU_MIN_TOKS")
        .ok()
        .and_then(|s| s.trim().parse::<i32>().ok())
        .unwrap_or(-1)
}

struct ColdWaveGeom {
    total_m: usize,
    prior_init: bool,
    mcfg: (usize, usize, usize),
    io_addrs: [u64; 3],
    moe_mid_addr: u64,
    io: [DevSlice; 3],
}

pub(super) fn stage_wave_bytes(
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
        let gg: &[u8] = if eb[2] > 0 {
            cast_slice(&lgs.0[gu_stride * bank_idx..gu_stride * (bank_idx + 1)])
        } else {
            &[]
        };
        let dg_b = lgs.1.get(bank_idx).copied().unwrap_or(0.0).to_le_bytes();
        let dg = if eb[4] > 0 { &dg_b[..] } else { &[] };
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

/// Monomorphized backend decoupling the 2-bank PCIe wave loop from live Level Zero queues.
trait ColdWaveOps {
    fn weights(&self) -> HotExpertAddrs;
    fn plane_bytes(&self) -> [usize; 6];
    fn bank_exp(&self) -> usize;
    fn meta_base_addr(&self) -> u64;
    fn initial_bank_busy(&self) -> [bool; 2];
    fn stage_buf_mut(&mut self) -> &mut [u8];
    fn meta_buf_mut(&mut self, mbk: usize) -> &mut [u8];
    fn wait_bank_compute(&mut self, pbk: usize) -> Result<(), EngineError>;
    fn wait_meta_copy(&mut self, mbk: usize) -> Result<(), EngineError>;
    fn dma_wave_planes(
        &mut self,
        pbk: usize,
        sbase: usize,
        wave_len: usize,
        eb: [usize; 6],
        offs: [usize; 6],
    ) -> Result<(), EngineError>;
    fn empty_subchunk_sync(
        &mut self,
        wait_dma_bank: Option<usize>,
        zero_y_range: Option<(usize, usize)>,
    ) -> Result<(), EngineError>;
    fn upload_meta_and_dispatch(
        &mut self,
        mbk: usize,
        meta_len: usize,
        wait_dma_bank: Option<usize>,
        dispatch: &GroupedMoeDispatch,
    ) -> Result<(), EngineError>;
    fn signal_bank_compute(&mut self, pbk: usize) -> Result<(), EngineError>;
    fn finish_waves(
        &mut self,
        pcie_used: [bool; 2],
        meta_used: [bool; 2],
    ) -> Result<(), EngineError>;
}

struct LiveWaveOps<'a, 'b, 'c> {
    env: &'a mut ColdWaveEnv<'b, 'c>,
    d_meta: Result<&'a mut DeviceBuffer, DevSlice>,
    lbl_meta: Option<&'a mut [PinnedHostBuffer; 2]>,
    geom: &'a ColdWaveGeom,
    bank_exp: usize,
    hot_buf: Option<&'a mut PinnedHostBuffer>,
}

impl ColdWaveOps for LiveWaveOps<'_, '_, '_> {
    fn weights(&self) -> HotExpertAddrs {
        let a = self.env.dsts.addrs();
        HotExpertAddrs {
            gu_qw: a[0],
            gu_sc: a[1],
            gu_gs: a[2],
            dn_qw: a[3],
            dn_sc: a[5],
            dn_gs: a[4],
        }
    }

    fn plane_bytes(&self) -> [usize; 6] {
        self.env
            .dsts
            .plane_bytes(self.env.lens, self.env.spec.activation.nvfp4_gu_gs_bytes())
    }

    fn bank_exp(&self) -> usize {
        self.bank_exp
    }

    fn meta_base_addr(&self) -> u64 {
        match &self.d_meta {
            Ok(b) => b.device_addr(),
            Err(s) => s.addr(),
        }
    }

    fn initial_bank_busy(&self) -> [bool; 2] {
        self.env
            .pk
            .bank_busy
            .as_deref()
            .copied()
            .unwrap_or([false, false])
    }

    fn stage_buf_mut(&mut self) -> &mut [u8] {
        self.env.pk.h_pcie_stage.as_bytes_mut()
    }

    fn meta_buf_mut(&mut self, mbk: usize) -> &mut [u8] {
        let h_meta = self
            .lbl_meta
            .as_deref_mut()
            .unwrap_or(&mut *self.env.pk.h_wave_meta);
        h_meta[mbk].as_bytes_mut()
    }

    fn wait_bank_compute(&mut self, pbk: usize) -> Result<(), EngineError> {
        Ok(self.env.pk.ev_wc[pbk].wait()?)
    }

    fn wait_meta_copy(&mut self, mbk: usize) -> Result<(), EngineError> {
        Ok(self.env.pk.ev_wm[mbk].wait()?)
    }

    fn dma_wave_planes(
        &mut self,
        pbk: usize,
        sbase: usize,
        wave_len: usize,
        eb: [usize; 6],
        offs: [usize; 6],
    ) -> Result<(), EngineError> {
        let last_p = (0..6).rfind(|&p| eb[p] > 0);
        self.env.pk.ev_dma[pbk].reset()?;
        for p in (0..6).filter(|&p| eb[p] > 0) {
            let sig = (last_p == Some(p)).then_some(&self.env.pk.ev_dma[pbk]);
            self.env.dsts.copy_h2d(
                self.env.gpu,
                p,
                sbase * eb[p],
                self.env.pk.h_pcie_stage,
                offs[p],
                wave_len * eb[p],
                sig,
            )?;
        }
        Ok(())
    }

    fn empty_subchunk_sync(
        &mut self,
        wait_dma_bank: Option<usize>,
        zero_y_range: Option<(usize, usize)>,
    ) -> Result<(), EngineError> {
        let cl = self.env.gpu.runtime.compute()?;
        if let Some(pbk) = wait_dma_bank {
            cl.barrier(None, &[&self.env.pk.ev_dma[pbk]])?;
        }
        if let Some((off, len)) = zero_y_range {
            self.geom.io[2]
                .offset_bytes(off)
                .fill_zero(self.env.gpu.ws_arena, cl, len)?;
        }
        Ok(())
    }

    fn upload_meta_and_dispatch(
        &mut self,
        mbk: usize,
        meta_len: usize,
        wait_dma_bank: Option<usize>,
        dispatch: &GroupedMoeDispatch,
    ) -> Result<(), EngineError> {
        let cl = self.env.gpu.runtime.compute()?;
        self.env.pk.ev_wm[mbk].reset()?;
        let hm = &self
            .lbl_meta
            .as_deref()
            .unwrap_or(&*self.env.pk.h_wave_meta)[mbk];
        let sig = Some(&self.env.pk.ev_wm[mbk]);
        let dep_arr;
        let dep: &[&Event] = match wait_dma_bank {
            Some(pbk) => {
                dep_arr = [&self.env.pk.ev_dma[pbk]];
                &dep_arr
            }
            None => NO_WAIT,
        };
        match &mut self.d_meta {
            Ok(b) => cl.copy_h2d(b, hm, meta_len, sig, dep)?,
            Err(s) => s.copy_h2d(self.env.gpu.ws_arena, cl, hm, 0, meta_len, sig, dep)?,
        }
        dispatch_grouped_moe_pair(self.env.gpu.catalog, cl, dispatch, None)?;
        Ok(())
    }

    fn signal_bank_compute(&mut self, pbk: usize) -> Result<(), EngineError> {
        self.env.pk.ev_wc[pbk].reset()?;
        self.env
            .gpu
            .runtime
            .compute()?
            .barrier(Some(&self.env.pk.ev_wc[pbk]), NO_WAIT)?;
        Ok(())
    }

    fn finish_waves(
        &mut self,
        pcie_used: [bool; 2],
        meta_used: [bool; 2],
    ) -> Result<(), EngineError> {
        if let Some(busy) = self.env.pk.bank_busy.as_deref_mut() {
            *busy = pcie_used;
        }
        if let Some(hb) = self.hot_buf.as_deref_mut() {
            let row_b = self.geom.total_m * self.env.spec.hidden * 2;
            self.env.gpu.d2h(self.geom.io[2], hb, 0, row_b, None)?;
            self.env.gpu.runtime.compute()?.synchronize()?;
            if let Some(busy) = self.env.pk.bank_busy.as_deref_mut() {
                *busy = [false, false];
            }
        }
        for (u, ev) in meta_used.into_iter().zip(self.env.pk.ev_wm) {
            if u {
                ev.wait()?;
            }
        }
        Ok(())
    }
}

fn execute_gpu_cold_waves<O: ColdWaveOps>(
    ops: &mut O,
    (host, mone, lgs): (
        &HostLayerColdExperts,
        Option<&MoneLayerCold>,
        (&[f32], &[f32]),
    ),
    schedule: &PcieWaveSchedule,
    (lens, spec, geom): (ExpertByteLens, ColdMoeSpec, &ColdWaveGeom),
) -> Result<(), EngineError> {
    let (h, bank_exp, eb, weights, m_addr) = (
        spec.hidden,
        schedule.bank_capacity.max(ops.bank_exp()),
        ops.plane_bytes(),
        ops.weights(),
        ops.meta_base_addr(),
    );
    let (mut pcie_used, mut meta_used) = (ops.initial_bank_busy(), [false, false]);
    for wave in &schedule.waves {
        let (pbk, sbase) = (wave.bank, wave.slot_base);
        if pcie_used[pbk] {
            ops.wait_bank_compute(pbk)?;
        }
        let offs = stage_wave_bytes(
            ops.stage_buf_mut(),
            host,
            mone,
            lens,
            lgs,
            &wave.experts,
            (bank_exp, eb, pbk),
        )?;
        ops.dma_wave_planes(pbk, sbase, wave.experts.len(), eb, offs)?;
        for sub in &wave.subchunks {
            let (sub_m, mbk) = (sub.tok_hi - sub.tok_lo, sub.meta_bank);
            if meta_used[mbk] {
                ops.wait_meta_copy(mbk)?;
            }
            let mut meta = MoeMetaMut::from_bytes_mut(
                &mut ops.meta_buf_mut(mbk)[..geom.mcfg.2],
                geom.mcfg.0,
                geom.mcfg.1,
                sub_m,
            );
            let (mut wg, mut wp) = (0usize, 0i32);
            for (ge, &(lo, hi)) in wave.experts.iter().zip(&sub.expert_ranges) {
                for p in (lo..hi).step_by(PREFILL_META_GROUP_STRIDE) {
                    let gc = (hi - p).min(PREFILL_META_GROUP_STRIDE);
                    meta.init_group(wg, ge.wave_slot as i32, gc as i32);
                    for r in 0..gc {
                        meta.record_pair(
                            wg * PREFILL_META_GROUP_STRIDE + r,
                            ge.token_indices[p + r] - sub.tok_lo,
                            wp,
                            ge.route_weights[p + r],
                        );
                        wp += 1;
                    }
                    wg += 1;
                }
            }
            let byte_off = sub.tok_lo * h * 2;
            let wait_dma = sub.wait_dma.then_some(pbk);
            if wg == 0 {
                let zero = (!sub.accumulate_residual).then_some((byte_off, sub_m * h * 2));
                ops.empty_subchunk_sync(wait_dma, zero)?;
            } else {
                meta_used[mbk] = true;
                let y_addr = geom.io_addrs[2] + byte_off as u64;
                let io = GroupedMoeIo {
                    x: geom.io_addrs[0] + byte_off as u64,
                    mid: geom.moe_mid_addr,
                    pair_out: geom.io_addrs[1],
                    y: y_addr,
                    residual_add: sub.accumulate_residual.then_some(y_addr),
                };
                let gmeta = GroupedHotMeta::from_prefill_base(m_addr, geom.mcfg.0, geom.mcfg.1, wg);
                let d = spec.grouped_dispatch(weights, gmeta, io, sub_m);
                ops.upload_meta_and_dispatch(mbk, geom.mcfg.2, wait_dma, &d)?;
            }
        }
        ops.signal_bank_compute(pbk)?;
        pcie_used[pbk] = true;
    }
    ops.finish_waves(pcie_used, meta_used)
}

fn run_gpu_cold_waves(
    env: &mut ColdWaveEnv<'_, '_>,
    d_meta: Result<&mut DeviceBuffer, DevSlice>,
    lbl_meta: Option<&mut [PinnedHostBuffer; 2]>,
    (host, mone, lgs): (
        &HostLayerColdExperts,
        Option<&MoneLayerCold>,
        (&[f32], &[f32]),
    ),
    schedule: &PcieWaveSchedule,
    (bank_exp, geom, x_buf, hot_buf): (
        usize,
        &ColdWaveGeom,
        &PinnedHostBuffer,
        Option<&mut PinnedHostBuffer>,
    ),
) -> Result<(), EngineError> {
    let (lens, spec) = (env.lens, env.spec);
    if let Some(ref hb) = hot_buf {
        let row_b = geom.total_m * spec.hidden * 2;
        let cl = env.gpu.runtime.compute()?;
        geom.io[0].copy_h2d(env.gpu.ws_arena, cl, x_buf, 0, row_b, None, NO_WAIT)?;
        if geom.prior_init {
            geom.io[2].copy_h2d(env.gpu.ws_arena, cl, hb, 0, row_b, None, NO_WAIT)?;
        }
    }
    let mut ops = LiveWaveOps {
        env,
        d_meta,
        lbl_meta,
        geom,
        bank_exp,
        hot_buf,
    };
    execute_gpu_cold_waves(&mut ops, (host, mone, lgs), schedule, (lens, spec, geom))
}

fn build_lbl_wave_geom(
    env: &ColdWaveEnv<'_, '_>,
    lbl_ws: &mut LblHostWorkspace,
    (win_m, cap, chunks, any_hot, has_waves): (usize, usize, usize, bool, bool),
) -> (ColdWaveGeom, DevSlice) {
    let h = env.spec.hidden;
    if any_hot && has_waves {
        let hb = lbl_ws.hot_out.as_bytes_mut();
        for (c, &has) in lbl_ws.chunk_has_hot[..chunks].iter().enumerate() {
            if !has {
                let (co, cm) = (c * cap, (win_m - c * cap).min(cap));
                hb[co * 2 * h..(co + cm) * 2 * h].fill(0);
            }
        }
    }
    let (io_b, base) = (align256(win_m * h * 2), env.io.moe_pair_out);
    let in_xhc = env.io.x_hc.alloc_bytes() >= SIZEOF_LBL_MOE_WAVE_META;
    let off_p = 2 * io_b + usize::from(!in_xhc) * align256(SIZEOF_LBL_MOE_WAVE_META);
    let dm = if in_xhc {
        env.io.x_hc
    } else {
        base.offset_bytes(2 * io_b)
    };
    let io = [base, base.offset_bytes(off_p), base.offset_bytes(io_b)];
    let geom = ColdWaveGeom {
        total_m: win_m,
        prior_init: any_hot,
        mcfg: (
            LBL_META_MAX_GROUPS,
            LBL_WINDOW_TOKENS,
            SIZEOF_LBL_MOE_WAVE_META,
        ),
        io_addrs: io.map(DevSlice::addr),
        moe_mid_addr: env.io.moe_mid.addr(),
        io,
    };
    (geom, dm)
}

/// Executes a pre-planned [`PcieWaveSchedule`] concurrently with CPU sparse-tail work items.
pub(crate) fn run_cold_waves(
    env: &mut ColdWaveEnv<'_, '_>,
    cpu_engine: &CpuMoeEngine,
    owned: Option<&OwnedLayerExperts>,
    schedule: &PcieWaveSchedule,
    cpu_tail: &[ColdCpuWorkItem],
    mode: ColdWaveMode<'_>,
) -> Result<(bool, bool), EngineError> {
    let (h, bank_exp) = (env.spec.hidden, (env.pk.pcie_miss_cap / 2).max(1));
    let (geom, d_meta, x_buf, y_buf, hot_buf, lbl_meta) = match mode {
        ColdWaveMode::Chunk {
            m,
            prior_init,
            mcfg,
            d_meta,
            h_x_norm,
            h_y_cpu,
        } => {
            let io = [env.io.norm, env.io.moe_pair_out, env.io.moe_out];
            let geom = ColdWaveGeom {
                total_m: m,
                prior_init,
                mcfg,
                io_addrs: io.map(DevSlice::addr),
                moe_mid_addr: env.io.moe_mid.addr(),
                io,
            };
            (geom, Ok(d_meta), h_x_norm, h_y_cpu, None, None)
        }
        ColdWaveMode::Lbl {
            lbl_ws,
            win_m,
            cap,
            chunks,
            any_hot,
        } => {
            let (geom, dm) = build_lbl_wave_geom(
                env,
                lbl_ws,
                (win_m, cap, chunks, any_hot, !schedule.is_empty()),
            );
            (
                geom,
                Err(dm),
                &lbl_ws.x_norm,
                &mut lbl_ws.y_cpu,
                Some(&mut lbl_ws.hot_out),
                Some(&mut lbl_ws.h_wave_meta),
            )
        }
    };
    let Some(owned) = owned else {
        return Ok((false, false));
    };
    let (host, mone, lgs, spec) = (owned.host(), owned.mone(), owned.nvfp4_scales(), env.spec);
    let source = owned.source(env.lens);
    let cpu_g = PreparedColdPrefill::build(
        &source,
        spec,
        cpu_tail.iter().map(|it| {
            (
                it.expert_id,
                it.token_indices.as_slice(),
                it.route_weights.as_slice(),
            )
        }),
    )?;
    let (has_cpu, row_b) = (cpu_g.is_some(), geom.total_m * h * 2);
    let (x_u16, y_u16): (&[u16], &mut [u16]) = (
        cast_slice(&x_buf.as_bytes()[..row_b]),
        cast_slice_mut(&mut y_buf.as_bytes_mut()[..row_b]),
    );
    if schedule.is_empty() {
        if let Some(ref g) = cpu_g {
            g.eval(cpu_engine, spec, geom.total_m, x_u16, y_u16)?;
        }
        return Ok((false, has_cpu));
    }
    let (mut cpu_res, mut gpu_res) = (Ok(()), Ok(()));
    std::thread::scope(|s| {
        let cpu_h = cpu_g
            .as_ref()
            .map(|g| s.spawn(|| g.eval(cpu_engine, spec, geom.total_m, x_u16, y_u16)));
        gpu_res = run_gpu_cold_waves(
            env,
            d_meta,
            lbl_meta,
            (host, mone, lgs),
            schedule,
            (bank_exp, &geom, x_buf, hot_buf),
        );
        if let Some(ch) = cpu_h {
            cpu_res = ch
                .join()
                .unwrap_or_else(|_| Err(EngineError::Runtime("cpu cold worker panicked".into())));
        }
    });
    gpu_res?;
    cpu_res?;
    Ok((true, has_cpu))
}

fn lbl_wave_plan_config(
    env: &ColdWaveEnv<'_, '_>,
    win_m: usize,
    cap: usize,
    any_hot: bool,
) -> WavePlanConfig {
    let (h, tk) = (env.spec.hidden, env.top_k);
    let (io_b, base) = (align256(win_m * h * 2), env.io.moe_pair_out);
    let in_xhc = env.io.x_hc.alloc_bytes() >= SIZEOF_LBL_MOE_WAVE_META;
    let off_p = 2 * io_b + usize::from(!in_xhc) * align256(SIZEOF_LBL_MOE_WAVE_META);
    let mut mwp = (cap * tk)
        .min((base.alloc_bytes() - off_p) / (h * 2))
        .min(LBL_META_MAX_GROUPS * PREFILL_META_GROUP_STRIDE);
    if mwp >= 16 {
        mwp &= !7;
    }
    let io_us = (2.0 + f64::from(u8::from(any_hot))) * ((win_m * h * 2) as f64) / 22950.0;
    WavePlanConfig {
        expert_bytes: env.lens.total_bytes(),
        pcie_miss_cap: env.pk.pcie_miss_cap,
        can_stream: env.can_stream_waves(),
        ready_gpu_us: Some(io_us),
        min_gpu_experts: (env.pk.pcie_miss_cap / 2).max(1),
        override_min_toks: read_prefill_gpu_min_toks_env(),
        wave_max_pairs: mwp,
        wave_max_groups: LBL_META_MAX_GROUPS,
        wave_tok_step: (mwp / tk.max(1)).clamp(1, cap),
    }
}

fn submit_lbl_hot_chunk(
    env: &mut ColdWaveEnv<'_, '_>,
    hot: &HotExpertSlices,
    d_pref_meta: &mut DeviceBuffer,
    lbl_ws: &mut LblHostWorkspace,
    (co, cm, hbank, ng): (usize, usize, usize, usize),
) -> Result<(), EngineError> {
    let h = env.spec.hidden;
    let (xoff, xlen) = (co * 2 * h, cm * 2 * h);
    lbl_ws.hot_meta_ev[hbank].reset()?;
    env.gpu.h2d(env.io.norm, &lbl_ws.x_norm, xoff, xlen)?;
    let cl = env.gpu.runtime.compute()?;
    cl.copy_h2d(
        d_pref_meta,
        &lbl_ws.h_hot_meta[hbank],
        SIZEOF_PREFILL_MOE_META,
        Some(&lbl_ws.hot_meta_ev[hbank]),
        NO_WAIT,
    )?;
    let meta = GroupedHotMeta::from_prefill_base(
        d_pref_meta.device_addr(),
        PREFILL_META_MAX_GROUPS,
        PREFILL_CHUNK_M,
        ng,
    );
    let d = env
        .spec
        .grouped_dispatch(hot.addrs(), meta, env.io.grouped_io(), cm);
    dispatch_grouped_moe_pair(env.gpu.catalog, cl, &d, None)?;
    env.gpu
        .d2h(env.io.moe_out, &mut lbl_ws.hot_out, xoff, xlen, None)
}

/// Phase B of Layer-by-Layer prefill: plans and executes hot GPU experts chunk-by-chunk across the
/// window, then plans and overlaps 2-bank PCIe cold waves with Zen 4 CPU sparse tail execution.
#[expect(
    clippy::too_many_arguments,
    reason = "runs hot GPU grouped MoE per LBL chunk followed by concurrent PCIe/CPU cold waves"
)]
pub(crate) fn lbl_phase_b(
    env: &mut ColdWaveEnv<'_, '_>,
    cpu_engine: &CpuMoeEngine,
    residency: &mut ExpertResidencyTracker,
    slot_row: &[i16],
    d_pref_meta: &mut DeviceBuffer,
    (hot, owned): (HotExpertSlices, Option<&OwnedLayerExperts>),
    lbl_ws: &mut LblHostWorkspace,
    (layer, lcap, win_m, cap, chunks): (usize, usize, usize, usize, usize),
) -> Result<(bool, bool), EngineError> {
    let (tk, num_e) = (env.top_k, env.num_experts);
    let can_hot = lcap > 0 && hot.gu_qw.addr() != 0;
    let (mut any_hot, mut hm_used, mut hm_cur) = (false, [false, false], 0usize);
    let mut window_cold: BTreeMap<usize, (Vec<usize>, Vec<f32>)> = BTreeMap::new();
    let snap = ResidencySnapshot::new(layer, num_e, if can_hot { lcap } else { 0 }, slot_row);
    let chunk_cfg = MoeStepConfig {
        hot_mode: if can_hot {
            HotPlanMode::PrefillStride8 {
                max_groups: PREFILL_META_MAX_GROUPS,
            }
        } else {
            HotPlanMode::DeviceBuilt
        },
        cold_mode: ColdPlanMode::MultiTokenCsr(None),
        strict_bounds: false,
    };
    for c in 0..chunks {
        lbl_ws.chunk_has_hot[c] = false;
        let (co, cm, hbank) = (c * cap, (win_m - c * cap).min(cap), hm_cur & 1);
        if can_hot && hm_used[hbank] {
            lbl_ws.hot_meta_ev[hbank].wait()?;
            hm_used[hbank] = false;
        }
        let ids_all: &[i32] = cast_slice(&lbl_ws.routed_ids.as_bytes()[..win_m * tk * 4]);
        let wts_all: &[f32] = cast_slice(&lbl_ws.routed_wts.as_bytes()[..win_m * tk * 4]);
        let keff_all: &[i32] = cast_slice(&lbl_ws.routed_keff.as_bytes()[..win_m * 4]);
        let (c_ids, c_wts, c_keff) = (
            &ids_all[co * tk..(co + cm) * tk],
            &wts_all[co * tk..(co + cm) * tk],
            &keff_all[co..co + cm],
        );
        record_prefill_rows(residency, layer, cm, tk, c_ids, Some(c_keff))?;
        let plan = plan_moe_step(
            MoeRoutes {
                m: cm,
                top_k: tk,
                ids: c_ids,
                wts: c_wts,
                k_eff: Some(c_keff),
            },
            snap,
            0,
            chunk_cfg,
        )?;
        for item in plan.cold_cpu {
            let entry = window_cold.entry(item.expert_id).or_default();
            entry
                .0
                .extend(item.token_indices.into_iter().map(|t| co + t));
            entry.1.extend(item.route_weights);
        }
        let ng = if can_hot {
            plan.hot_gpu
                .encode_prefill_meta(lbl_ws.h_hot_meta[hbank].as_bytes_mut(), cm)
        } else {
            0
        };
        if ng == 0 {
            continue;
        }
        hm_cur += 1;
        submit_lbl_hot_chunk(env, &hot, d_pref_meta, lbl_ws, (co, cm, hbank, ng))?;
        hm_used[hbank] = true;
        lbl_ws.chunk_has_hot[c] = true;
        any_hot = true;
    }
    let window_items: Vec<ColdCpuWorkItem> = window_cold
        .into_iter()
        .map(
            |(expert_id, (token_indices, route_weights))| ColdCpuWorkItem {
                expert_id,
                token_indices,
                route_weights,
            },
        )
        .collect();
    let wave_cfg = lbl_wave_plan_config(env, win_m, cap, any_hot);
    let (schedule, cpu_tail) = plan_pcie_waves(
        window_items,
        win_m,
        any_hot,
        wave_cfg,
        residency.non_promotable_slice(layer as u32),
    )?;
    let mode = ColdWaveMode::Lbl {
        lbl_ws,
        win_m,
        cap,
        chunks,
        any_hot,
    };
    let res = run_cold_waves(env, cpu_engine, owned, &schedule, &cpu_tail, mode)?;
    for (u, ev) in hm_used.into_iter().zip(&lbl_ws.hot_meta_ev) {
        if u {
            ev.wait()?;
        }
    }
    Ok(res)
}

type SplitWaveBufs<'a> = (
    &'a SplitMoeScratch,
    &'a mut DeviceBuffer,
    &'a PinnedHostBuffer,
    &'a mut PinnedHostBuffer,
);

/// Executes pre-planned SplitPhase (`NemoChonk`) cold waves + CPU sparse tail.
#[expect(
    clippy::too_many_arguments,
    reason = "dispatches pre-planned SplitPhase cold waves over disjoint MoeExecutor fields"
)]
pub(super) fn run_split_cold_waves(
    gpu: &mut MoeGpuCtx<'_>,
    sw: &mut SplitWaveStaging,
    cpu_engine: &CpuMoeEngine,
    owned: Option<&OwnedLayerExperts>,
    schedule: &PcieWaveSchedule,
    cpu_tail: &[ColdCpuWorkItem],
    (scratch, d_meta, h_x_norm, h_y_cpu): SplitWaveBufs<'_>,
    (num_experts, top_k, m, lens, spec): (usize, usize, usize, ExpertByteLens, ColdMoeSpec),
    has_hot: bool,
) -> Result<DevSlice, EngineError> {
    let mcfg = sw.wave_meta_cfg();
    let (pk, dsts) = sw.staging_and_dsts();
    let io = PackedMoeIo {
        norm: scratch.d_x,
        moe_mid: scratch.d_moe_mid,
        moe_pair_out: scratch.d_moe_pair_out,
        moe_out: scratch.d_out,
        y_cpu: scratch.d_y_cpu,
        ..PackedMoeIo::default()
    };
    let mut env = ColdWaveEnv {
        gpu,
        pk,
        dsts,
        num_experts,
        top_k,
        lens,
        spec,
        io,
    };
    let mode = ColdWaveMode::Chunk {
        m,
        prior_init: has_hot,
        mcfg,
        d_meta,
        h_x_norm,
        h_y_cpu,
    };
    let (gpu_cold, has_cpu) =
        run_cold_waves(&mut env, cpu_engine, owned, schedule, cpu_tail, mode)?;
    let gpu_wrote = has_hot || gpu_cold;
    if has_cpu {
        gpu.h2d(scratch.d_y_cpu, h_y_cpu, 0, m * spec.hidden * 2)?;
        if gpu_wrote {
            let (list, n) = (gpu.runtime.compute()?, m * spec.hidden);
            let mut scope = gpu.ws_arena.disjoint_scope();
            MiscKernels::new(gpu.catalog).residual_add_f16_inplace(
                list,
                scratch.d_out.borrow_mut::<u16>(&mut scope, n)?,
                scratch.d_y_cpu.borrow_ref::<u16>(&mut scope, n)?,
                m as i32,
                spec.hidden as i32,
                None,
                &[],
            )?;
            return Ok(scratch.d_out);
        }
        return Ok(scratch.d_y_cpu);
    }
    if !gpu_wrote {
        gpu.zero(scratch.d_out, m * spec.hidden * 2)?;
    }
    Ok(scratch.d_out)
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use bytemuck::cast_slice;
    use half::f16;
    use xedeek_cpu::{CpuIsa, CpuMoeEngine, Mxfp4Relu2ExpertView, Mxfp4Relu2Group};
    use xedeek_gpu::{
        resolve_kernels_path, resolve_pack_path, KernelCatalog, RecordingComputeSink, ZebinPack,
    };

    use super::{
        execute_gpu_cold_waves, split_prefill_uses_waves, ColdWaveGeom, ColdWaveOps,
        SPLIT_WAVE_MIN_M,
    };
    use crate::causal_target::{DevSlice, ExpertByteLens, ExpertQuant, MAX_VERIFY_M};
    use crate::moe::cold::{
        ColdMoeSpec, HostColdLayerSource, HostLayerColdExperts, PreparedColdPrefill,
    };
    use crate::moe::kernels::{
        dispatch_grouped_moe_pair, GroupedMoeDispatch, HotExpertAddrs, MoeActivation,
    };
    use crate::moe::packs::{moe_meta_bytes, MAX_ROUTED_EXPERTS_CAP, PREFILL_META_GROUP_STRIDE};
    use crate::moe::plan::{plan_pcie_waves, ColdCpuWorkItem, WavePlanConfig};
    use crate::EngineError;

    #[derive(Debug, Clone, PartialEq, Eq)]
    enum WaveTrace {
        WaitBank(usize),
        Dma(usize, usize),
        Dispatch(usize, Option<usize>, bool, usize),
        EmptySync(Option<usize>, bool),
        SignalBank(usize),
    }

    struct MockMxfp4WaveOps {
        catalog: KernelCatalog,
        sink: RecordingComputeSink,
        has_real_pack: bool,
        spec: ColdMoeSpec,
        eb: [usize; 6],
        bank_exp: usize,
        mcfg: (usize, usize, usize),
        weights: HotExpertAddrs,
        d_x: u64,
        d_mid: u64,
        d_pair: u64,
        d_y: u64,
        d_meta: u64,
        stage: Vec<u8>,
        h_meta: [Vec<u8>; 2],
        vram_planes: [Vec<u8>; 6],
        x_f16: Vec<u16>,
        vram_y: Vec<u16>,
        bank_busy: [bool; 2],
        trace: Vec<WaveTrace>,
        cpu: CpuMoeEngine,
    }

    impl MockMxfp4WaveOps {
        fn open(
            spec: ColdMoeSpec,
            lens: ExpertByteLens,
            (m, max_pairs, pcie_cap, wave_max_groups): (usize, usize, usize, usize),
            x_f16: Vec<u16>,
            init_y: Vec<u16>,
        ) -> Self {
            let (catalog, mut sink, has_real_pack) = if let Some(p) =
                resolve_pack_path(&resolve_kernels_path()).filter(|p| p.is_file())
            {
                let pack = ZebinPack::from_file(&p).expect("load .zebin_pack");
                (
                    KernelCatalog::from_zebin_pack_offline(&pack).expect("offline catalog"),
                    RecordingComputeSink::strict().with_require_schema(true),
                    true,
                )
            } else {
                (
                    KernelCatalog::mock_all(),
                    RecordingComputeSink::strict(),
                    false,
                )
            };
            let pb = lens.as_bytes_array();
            let eb = [pb[0], pb[1], 0, pb[2], 0, pb[3]];
            let stride: usize = eb.iter().sum();
            let bank_exp = (pcie_cap / 2).max(1);
            let meta_bytes = moe_meta_bytes(wave_max_groups, m);
            let d_x = sink.alloc("x", (m * spec.hidden * 2) as u64).unwrap();
            let d_mid = sink
                .alloc("mid", (max_pairs * spec.inter * 2) as u64)
                .unwrap();
            let d_pair = sink
                .alloc("pair", (max_pairs * spec.hidden * 2) as u64)
                .unwrap();
            let d_y = sink.alloc("y", (m * spec.hidden * 2) as u64).unwrap();
            let d_meta = sink.alloc("meta", meta_bytes as u64).unwrap();
            let p_addrs: [u64; 6] = std::array::from_fn(|p| {
                if eb[p] > 0 {
                    sink.alloc("pcie_bank", (pcie_cap * eb[p]) as u64).unwrap()
                } else {
                    0
                }
            });
            let weights = HotExpertAddrs {
                gu_qw: p_addrs[0],
                gu_sc: p_addrs[1],
                gu_gs: p_addrs[2],
                dn_qw: p_addrs[3],
                dn_sc: p_addrs[5],
                dn_gs: p_addrs[4],
            };
            let vram_planes = std::array::from_fn(|p| vec![0u8; pcie_cap * eb[p]]);
            Self {
                catalog,
                sink,
                has_real_pack,
                spec,
                eb,
                bank_exp,
                mcfg: (wave_max_groups, m, meta_bytes),
                weights,
                d_x,
                d_mid,
                d_pair,
                d_y,
                d_meta,
                stage: vec![0u8; pcie_cap * stride],
                h_meta: [vec![0u8; meta_bytes], vec![0u8; meta_bytes]],
                vram_planes,
                x_f16,
                vram_y: init_y,
                bank_busy: [false, false],
                trace: Vec::new(),
                cpu: CpuMoeEngine::with_isa(1, CpuIsa::Scalar),
            }
        }

        fn geom(&self, m: usize, prior_init: bool) -> ColdWaveGeom {
            ColdWaveGeom {
                total_m: m,
                prior_init,
                mcfg: self.mcfg,
                io_addrs: [self.d_x, self.d_pair, self.d_y],
                moe_mid_addr: self.d_mid,
                io: [DevSlice::null(); 3],
            }
        }

        fn eval_dispatched_subchunk(&mut self, mbk: usize, dispatch: &GroupedMoeDispatch) {
            let (max_g, _max_m, _) = self.mcfg;
            let b = &self.h_meta[mbk];
            let g4 = max_g * 4;
            let g8 = max_g * PREFILL_META_GROUP_STRIDE * 4;
            let slots: &[i32] = cast_slice(&b[0..g4]);
            let cnts: &[i32] = cast_slice(&b[g4..2 * g4]);
            let tids: &[i32] = cast_slice(&b[2 * g4..2 * g4 + g8]);
            let wts: &[f32] = cast_slice(&b[2 * g4 + 2 * g8..2 * g4 + 3 * g8]);
            let sub_m = dispatch.m as usize;
            let tok_lo = ((dispatch.io.x - self.d_x) as usize) / (self.spec.hidden * 2);
            let mut by_slot: BTreeMap<usize, (Vec<usize>, Vec<f32>)> = BTreeMap::new();
            for g in 0..(dispatch.meta.num_groups as usize) {
                let (slot, cnt) = (slots[g] as usize, cnts[g] as usize);
                let e = by_slot.entry(slot).or_default();
                for r in 0..cnt {
                    let k = g * PREFILL_META_GROUP_STRIDE + r;
                    e.0.push(tids[k] as usize);
                    e.1.push(wts[k]);
                }
            }
            let clamp_scale = match self.spec.activation {
                MoeActivation::ClampedRelu2 { clamp_scale } => clamp_scale,
                _ => 0.0,
            };
            let w1_qw_all: &[u32] = cast_slice(&self.vram_planes[0]);
            let w1_sc_all: &[u8] = &self.vram_planes[1];
            let w2_qw_all: &[u32] = cast_slice(&self.vram_planes[3]);
            let w2_sc_all: &[u8] = &self.vram_planes[5];
            let (q1, s1, q2, s2) = (self.eb[0] / 4, self.eb[1], self.eb[3] / 4, self.eb[5]);
            let groups: Vec<Mxfp4Relu2Group<'_>> = by_slot
                .iter()
                .map(|(&slot, (t, w))| Mxfp4Relu2Group {
                    expert: Mxfp4Relu2ExpertView {
                        w1_qw: &w1_qw_all[slot * q1..(slot + 1) * q1],
                        w1_sc: &w1_sc_all[slot * s1..(slot + 1) * s1],
                        w2_qw: &w2_qw_all[slot * q2..(slot + 1) * q2],
                        w2_sc: &w2_sc_all[slot * s2..(slot + 1) * s2],
                    },
                    token_indices: t,
                    route_weights: w,
                })
                .collect();
            let h = self.spec.hidden;
            let mut sub_y = vec![0u16; sub_m * h];
            self.cpu
                .eval_mxfp4_relu2_grouped_f16(
                    &self.x_f16[tok_lo * h..(tok_lo + sub_m) * h],
                    sub_m,
                    &groups,
                    h,
                    self.spec.inter,
                    clamp_scale,
                    &mut sub_y,
                )
                .unwrap();
            let dst = &mut self.vram_y[tok_lo * h..(tok_lo + sub_m) * h];
            if dispatch.io.residual_add.is_some() {
                for (d, &s) in dst.iter_mut().zip(&sub_y) {
                    let sum = f16::from_bits(*d).to_f32() + f16::from_bits(s).to_f32();
                    *d = f16::from_f32(sum).to_bits();
                }
            } else {
                dst.copy_from_slice(&sub_y);
            }
        }
    }

    impl ColdWaveOps for MockMxfp4WaveOps {
        fn weights(&self) -> HotExpertAddrs {
            self.weights
        }
        fn plane_bytes(&self) -> [usize; 6] {
            self.eb
        }
        fn bank_exp(&self) -> usize {
            self.bank_exp
        }
        fn meta_base_addr(&self) -> u64 {
            self.d_meta
        }
        fn initial_bank_busy(&self) -> [bool; 2] {
            self.bank_busy
        }
        fn stage_buf_mut(&mut self) -> &mut [u8] {
            &mut self.stage
        }
        fn meta_buf_mut(&mut self, mbk: usize) -> &mut [u8] {
            &mut self.h_meta[mbk]
        }
        fn wait_bank_compute(&mut self, pbk: usize) -> Result<(), EngineError> {
            assert!(self.bank_busy[pbk], "waited on idle bank {pbk}");
            self.bank_busy[pbk] = false;
            self.trace.push(WaveTrace::WaitBank(pbk));
            Ok(())
        }
        fn wait_meta_copy(&mut self, _mbk: usize) -> Result<(), EngineError> {
            Ok(())
        }
        fn dma_wave_planes(
            &mut self,
            pbk: usize,
            sbase: usize,
            wave_len: usize,
            eb: [usize; 6],
            offs: [usize; 6],
        ) -> Result<(), EngineError> {
            assert_eq!(sbase, pbk * self.bank_exp);
            assert!(wave_len <= self.bank_exp);
            let stride: usize = eb.iter().sum();
            let bank_stage_lo = pbk * self.bank_exp * stride;
            let bank_stage_hi = (pbk + 1) * self.bank_exp * stride;
            for p in (0..6).filter(|&p| eb[p] > 0) {
                let len = wave_len * eb[p];
                let dst_lo = sbase * eb[p];
                let bank_dst_lo = pbk * self.bank_exp * eb[p];
                let bank_dst_hi = (pbk + 1) * self.bank_exp * eb[p];
                assert!(offs[p] >= bank_stage_lo && offs[p] + len <= bank_stage_hi);
                assert!(dst_lo >= bank_dst_lo && dst_lo + len <= bank_dst_hi);
                self.vram_planes[p][dst_lo..dst_lo + len]
                    .copy_from_slice(&self.stage[offs[p]..offs[p] + len]);
            }
            self.trace.push(WaveTrace::Dma(pbk, wave_len));
            Ok(())
        }
        fn empty_subchunk_sync(
            &mut self,
            wait_dma_bank: Option<usize>,
            zero_y_range: Option<(usize, usize)>,
        ) -> Result<(), EngineError> {
            if let Some((off_b, len_b)) = zero_y_range {
                let lo = off_b / 2;
                self.vram_y[lo..lo + len_b / 2].fill(0);
            }
            self.trace
                .push(WaveTrace::EmptySync(wait_dma_bank, zero_y_range.is_some()));
            Ok(())
        }
        fn upload_meta_and_dispatch(
            &mut self,
            mbk: usize,
            meta_len: usize,
            wait_dma_bank: Option<usize>,
            dispatch: &GroupedMoeDispatch,
        ) -> Result<(), EngineError> {
            assert_eq!(meta_len, self.mcfg.2);
            dispatch_grouped_moe_pair(&self.catalog, &mut self.sink, dispatch, None)?;
            self.eval_dispatched_subchunk(mbk, dispatch);
            self.trace.push(WaveTrace::Dispatch(
                mbk,
                wait_dma_bank,
                dispatch.io.residual_add.is_some(),
                dispatch.m as usize,
            ));
            Ok(())
        }
        fn signal_bank_compute(&mut self, pbk: usize) -> Result<(), EngineError> {
            self.bank_busy[pbk] = true;
            self.trace.push(WaveTrace::SignalBank(pbk));
            Ok(())
        }
        fn finish_waves(
            &mut self,
            pcie_used: [bool; 2],
            _meta_used: [bool; 2],
        ) -> Result<(), EngineError> {
            self.bank_busy = pcie_used;
            Ok(())
        }
    }

    fn make_mxfp4_fixture(
        num_e: usize,
        hidden: usize,
        inter: usize,
    ) -> (ColdMoeSpec, ExpertByteLens, HostLayerColdExperts) {
        let spec = ColdMoeSpec {
            gu_quant: ExpertQuant::Mxfp4G32,
            dn_quant: ExpertQuant::Mxfp4G32,
            hidden,
            inter,
            activation: MoeActivation::ClampedRelu2 { clamp_scale: 16.0 },
        };
        let lens = ExpertByteLens::compute_non_gated(
            ExpertQuant::Mxfp4G32,
            ExpertQuant::Mxfp4G32,
            hidden,
            inter,
        );
        let (q1, s1, q2, s2) = (lens.gu_qw_u32(), lens.gu_sc, lens.dn_qw_u32(), lens.dn_sc);
        let mut w1_qw = vec![0u32; num_e * q1];
        let mut w1_sc = vec![0u8; num_e * s1];
        let mut w2_qw = vec![0u32; num_e * q2];
        let mut w2_sc = vec![0u8; num_e * s2];
        // Distinct per-expert FP4 patterns (0x2222_2222 -> +1.0, 0x1111_1111 -> +0.5, etc.)
        // with small UE8M0 exponents (122..125 -> 2^-5..2^-2) to avoid FP16 overflow.
        let nibs = [0x1111_1111u32, 0x2222_2222, 0x3333_3333, 0x1212_1212];
        for e in 0..num_e {
            w1_qw[e * q1..(e + 1) * q1].fill(nibs[e % nibs.len()]);
            w1_sc[e * s1..(e + 1) * s1].fill(122 + (e % 3) as u8);
            w2_qw[e * q2..(e + 1) * q2].fill(nibs[(e + 1) % nibs.len()]);
            w2_sc[e * s2..(e + 1) * s2].fill(121 + (e % 3) as u8);
        }
        (
            spec,
            lens,
            HostLayerColdExperts::from_mxfp4(w1_qw, w1_sc, w2_qw, w2_sc),
        )
    }

    fn make_x_f16(m: usize, hidden: usize) -> Vec<u16> {
        (0..m * hidden)
            .map(|i| {
                let v = (((i % 7) as f32) - 2.5) * 0.125;
                f16::from_f32(v).to_bits()
            })
            .collect()
    }

    fn build_cold_routes(
        m: usize,
        cold_eids: &[usize],
        hits_per_tok: usize,
    ) -> BTreeMap<usize, (Vec<usize>, Vec<f32>)> {
        let mut map: BTreeMap<usize, (Vec<usize>, Vec<f32>)> = BTreeMap::new();
        if cold_eids.is_empty() {
            return map;
        }
        let k = hits_per_tok.min(cold_eids.len());
        for tok in 0..m {
            for r in 0..k {
                let eid = cold_eids[(tok + r * 3) % cold_eids.len()];
                let wt = 0.25 + 0.05 * ((tok + r) % 4) as f32;
                let entry = map.entry(eid).or_default();
                entry.0.push(tok);
                entry.1.push(wt);
            }
        }
        map
    }

    fn eval_cpu_reference(
        host: &HostLayerColdExperts,
        lens: ExpertByteLens,
        spec: ColdMoeSpec,
        m: usize,
        cold_map: &BTreeMap<usize, (Vec<usize>, Vec<f32>)>,
        x_f16: &[u16],
        prior_y: Option<&[u16]>,
    ) -> Vec<u16> {
        let cpu = CpuMoeEngine::with_isa(1, CpuIsa::Scalar);
        let src = HostColdLayerSource::new(host, lens, &[], &[]);
        let mut y = vec![0u16; m * spec.hidden];
        if let Some(p) = PreparedColdPrefill::build(
            &src,
            spec,
            cold_map
                .iter()
                .map(|(&e, (t, w))| (e, t.as_slice(), w.as_slice())),
        )
        .unwrap()
        {
            p.eval(&cpu, spec, m, x_f16, &mut y).unwrap();
        }
        if let Some(prev) = prior_y {
            for (d, &p) in y.iter_mut().zip(prev) {
                let sum = f16::from_bits(*d).to_f32() + f16::from_bits(p).to_f32();
                *d = f16::from_f32(sum).to_bits();
            }
        }
        y
    }

    fn max_abs_diff_f16(a: &[u16], b: &[u16]) -> f32 {
        a.iter()
            .zip(b)
            .map(|(&x, &y)| (f16::from_bits(x).to_f32() - f16::from_bits(y).to_f32()).abs())
            .fold(0.0f32, f32::max)
    }

    struct WaveCaseResult {
        trace: Vec<WaveTrace>,
        launch_names: Vec<String>,
        has_real_pack: bool,
        gpu_experts: usize,
        cpu_experts: usize,
        max_err: f32,
    }

    fn cold_map_to_items(
        cold_map: &BTreeMap<usize, (Vec<usize>, Vec<f32>)>,
    ) -> Vec<ColdCpuWorkItem> {
        cold_map
            .iter()
            .map(|(&expert_id, (t, w))| ColdCpuWorkItem {
                expert_id,
                token_indices: t.clone(),
                route_weights: w.clone(),
            })
            .collect()
    }

    fn run_mxfp4_wave_case(
        (num_e, m, pcie_cap, wave_max_groups): (usize, usize, usize, usize),
        cold_eids: &[usize],
        (hits_per_tok, prior_init, override_min_toks): (usize, bool, i32),
    ) -> WaveCaseResult {
        let (spec, lens, host) = make_mxfp4_fixture(num_e, 128, 128);
        let x_f16 = make_x_f16(m, spec.hidden);
        let init_y = if prior_init {
            make_x_f16(m, spec.hidden)
        } else {
            vec![0x7E00u16; m * spec.hidden] // NaN poison ensures wave 0 overwrites cleanly
        };
        let cold_map = build_cold_routes(m, cold_eids, hits_per_tok);
        let max_pairs = (m * hits_per_tok.max(1)).min(m * MAX_ROUTED_EXPERTS_CAP);
        let (schedule, cpu_tail) = plan_pcie_waves(
            cold_map_to_items(&cold_map),
            m,
            prior_init,
            WavePlanConfig {
                expert_bytes: lens.total_bytes(),
                pcie_miss_cap: pcie_cap,
                can_stream: true,
                ready_gpu_us: Some(0.0),
                min_gpu_experts: 1,
                override_min_toks,
                wave_max_pairs: max_pairs,
                wave_max_groups,
                wave_tok_step: m,
            },
            &[],
        )
        .unwrap();
        let mut ops = MockMxfp4WaveOps::open(
            spec,
            lens,
            (m, max_pairs, pcie_cap, wave_max_groups),
            x_f16.clone(),
            init_y.clone(),
        );
        let geom = ops.geom(m, prior_init);
        if !schedule.is_empty() {
            execute_gpu_cold_waves(
                &mut ops,
                (&host, None, (&[], &[])),
                &schedule,
                (lens, spec, &geom),
            )
            .unwrap();
        }
        let cpu = CpuMoeEngine::with_isa(1, CpuIsa::Scalar);
        let src = HostColdLayerSource::new(&host, lens, &[], &[]);
        let cpu_groups: Vec<_> = cpu_tail
            .iter()
            .map(|it| {
                (
                    it.expert_id,
                    it.token_indices.as_slice(),
                    it.route_weights.as_slice(),
                )
            })
            .collect();
        let cpu_experts = cpu_groups.len();
        let mut final_y = if schedule.is_empty() && !prior_init {
            vec![0u16; m * spec.hidden]
        } else {
            ops.vram_y.clone()
        };
        if let Some(prep) = PreparedColdPrefill::build(&src, spec, cpu_groups).unwrap() {
            let mut y_cpu = vec![0u16; m * spec.hidden];
            prep.eval(&cpu, spec, m, &x_f16, &mut y_cpu).unwrap();
            for (d, &v) in final_y.iter_mut().zip(&y_cpu) {
                let sum = f16::from_bits(*d).to_f32() + f16::from_bits(v).to_f32();
                *d = f16::from_f32(sum).to_bits();
            }
        }
        let ref_y = eval_cpu_reference(
            &host,
            lens,
            spec,
            m,
            &cold_map,
            &x_f16,
            prior_init.then_some(init_y.as_slice()),
        );
        WaveCaseResult {
            trace: ops.trace,
            launch_names: ops
                .sink
                .launches()
                .iter()
                .map(|l| l.kernel_name.clone())
                .collect(),
            has_real_pack: ops.has_real_pack,
            gpu_experts: schedule.total_gpu_experts(),
            cpu_experts,
            max_err: max_abs_diff_f16(&final_y, &ref_y),
        }
    }

    fn run_back_to_back_bank_busy_case() -> (Vec<WaveTrace>, f32) {
        let (num_e, m, pcie_cap, wave_max_groups) = (8, 16, 4, 16);
        let (spec, lens, host) = make_mxfp4_fixture(num_e, 128, 128);
        let x_f16 = make_x_f16(m, spec.hidden);
        let cold_map = build_cold_routes(m, &[0, 1, 2, 3], 4);
        let (schedule, _) = plan_pcie_waves(
            cold_map_to_items(&cold_map),
            m,
            false,
            WavePlanConfig {
                expert_bytes: lens.total_bytes(),
                pcie_miss_cap: pcie_cap,
                can_stream: true,
                ready_gpu_us: Some(0.0),
                min_gpu_experts: 1,
                override_min_toks: 1,
                wave_max_pairs: m * 4,
                wave_max_groups,
                wave_tok_step: m,
            },
            &[],
        )
        .unwrap();
        let mut ops = MockMxfp4WaveOps::open(
            spec,
            lens,
            (m, m * 4, pcie_cap, wave_max_groups),
            x_f16.clone(),
            vec![0x7E00u16; m * spec.hidden],
        );
        let geom = ops.geom(m, false);
        execute_gpu_cold_waves(
            &mut ops,
            (&host, None, (&[], &[])),
            &schedule,
            (lens, spec, &geom),
        )
        .unwrap();
        let second_start = ops.trace.len();
        execute_gpu_cold_waves(
            &mut ops,
            (&host, None, (&[], &[])),
            &schedule,
            (lens, spec, &geom),
        )
        .unwrap();
        let ref_y = eval_cpu_reference(&host, lens, spec, m, &cold_map, &x_f16, None);
        (
            ops.trace[second_start..].to_vec(),
            max_abs_diff_f16(&ops.vram_y, &ref_y),
        )
    }

    #[test]
    fn split_prefill_waves_keep_small_m_decode_on_cpu_and_enable_prefill_chunks() {
        assert_eq!(SPLIT_WAVE_MIN_M, MAX_VERIFY_M + 1);
        assert!(!split_prefill_uses_waves(1, true, true));
        assert!(!split_prefill_uses_waves(2, true, true));
        assert!(!split_prefill_uses_waves(4, true, true));
        assert!(!split_prefill_uses_waves(MAX_VERIFY_M, true, true));
        assert!(split_prefill_uses_waves(SPLIT_WAVE_MIN_M, true, true));
        assert!(split_prefill_uses_waves(16, true, true));
        assert!(split_prefill_uses_waves(128, true, true));
        assert!(!split_prefill_uses_waves(128, false, true));
        assert!(!split_prefill_uses_waves(128, true, false));
    }

    #[test]
    fn mxfp4_waves_strict_ze_info_ping_pong_and_zero_oob() {
        let cold_eids = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9];
        // pcie_cap = 4 -> bank_exp = 2 -> 5 waves: [2, 2, 2, 2, 2] alternating bank 0/1/0/1/0.
        let r = run_mxfp4_wave_case((16, 16, 4, 16), &cold_eids, (4, false, 1));
        let on_disk = resolve_pack_path(&resolve_kernels_path()).is_some_and(|p| p.is_file());
        assert_eq!(r.has_real_pack, on_disk);
        assert_eq!(
            (r.gpu_experts, r.cpu_experts, r.launch_names.len()),
            (10, 0, 15)
        );
        assert!(r.max_err <= 2e-2, "multi-wave max_err={}", r.max_err);
        assert!(r
            .launch_names
            .iter()
            .any(|n| n.contains("moe_mxfp4_up_relu2_grouped")));
        assert!(r
            .launch_names
            .iter()
            .any(|n| n.contains("moe_mxfp4_down_grouped")));
        assert!(r
            .launch_names
            .iter()
            .any(|n| n.contains("moe_w4a16_down_reduce_stage2")));
        assert_eq!(
            r.trace,
            vec![
                WaveTrace::Dma(0, 2),
                WaveTrace::Dispatch(0, Some(0), false, 16),
                WaveTrace::SignalBank(0),
                WaveTrace::Dma(1, 2),
                WaveTrace::Dispatch(1, Some(1), true, 16),
                WaveTrace::SignalBank(1),
                WaveTrace::WaitBank(0),
                WaveTrace::Dma(0, 2),
                WaveTrace::Dispatch(0, Some(0), true, 16),
                WaveTrace::SignalBank(0),
                WaveTrace::WaitBank(1),
                WaveTrace::Dma(1, 2),
                WaveTrace::Dispatch(1, Some(1), true, 16),
                WaveTrace::SignalBank(1),
                WaveTrace::WaitBank(0),
                WaveTrace::Dma(0, 2),
                WaveTrace::Dispatch(0, Some(0), true, 16),
                WaveTrace::SignalBank(0),
            ]
        );
    }

    #[test]
    fn mxfp4_waves_parity_across_zero_one_partial_and_multi_wave_sets() {
        let zero = run_mxfp4_wave_case((16, 16, 8, 16), &[], (4, false, 1));
        assert_eq!(
            (zero.gpu_experts, zero.cpu_experts, zero.launch_names.len()),
            (0, 0, 0)
        );
        assert_eq!(zero.max_err, 0.0);

        let one = run_mxfp4_wave_case((16, 16, 8, 16), &[3], (1, false, 1));
        assert_eq!(
            (one.gpu_experts, one.cpu_experts, one.launch_names.len()),
            (1, 0, 3)
        );
        assert_eq!((one.max_err, &one.trace[0]), (0.0, &WaveTrace::Dma(0, 1)));

        let partial = run_mxfp4_wave_case((16, 16, 8, 16), &[1, 4, 7], (2, false, 1));
        assert_eq!(
            (
                partial.gpu_experts,
                partial.cpu_experts,
                partial.launch_names.len()
            ),
            (3, 0, 3)
        );
        assert!(
            partial.max_err <= 1e-2,
            "partial max_err={}",
            partial.max_err
        );
        assert_eq!(partial.trace[0], WaveTrace::Dma(0, 3));

        // Partial tail wave across bank boundary (5 experts, bank_exp = 2 -> waves 2, 2, 1).
        let tail = run_mxfp4_wave_case((16, 16, 4, 16), &[0, 2, 5, 9, 11], (3, true, 1));
        assert_eq!(
            (tail.gpu_experts, tail.cpu_experts, tail.launch_names.len()),
            (5, 0, 9)
        );
        assert!(tail.max_err <= 2e-2, "tail max_err={}", tail.max_err);
        assert_eq!(tail.trace[7], WaveTrace::Dma(0, 1));
        assert_eq!(tail.trace[1], WaveTrace::Dispatch(0, Some(0), true, 16));
    }

    #[test]
    fn mxfp4_waves_makespan_hybrid_split_subchunking_and_cpu_fallback_parity() {
        let cold_eids: Vec<usize> = (0..24).collect();
        // Makespan planner (-1) splits heavy/sparse cold experts across GPU waves + CPU tail.
        let hybrid = run_mxfp4_wave_case((32, 64, 8, 32), &cold_eids, (6, true, -1));
        assert!(hybrid.gpu_experts > 0 && hybrid.cpu_experts > 0);
        assert_eq!(hybrid.gpu_experts + hybrid.cpu_experts, 24);
        assert!(hybrid.max_err <= 3e-2, "hybrid max_err={}", hybrid.max_err);

        // Explicit CPU fallback (override = 0) emits zero GPU launches with exact parity.
        let cpu_only = run_mxfp4_wave_case((32, 32, 8, 32), &cold_eids[..8], (4, false, 0));
        assert_eq!(
            (
                cpu_only.gpu_experts,
                cpu_only.cpu_experts,
                cpu_only.launch_names.len()
            ),
            (0, 8, 0)
        );
        assert_eq!(cpu_only.max_err, 0.0);

        // Tight wave_max_groups = 4 forces multi-subchunk token splitting on M = 24.
        let split = run_mxfp4_wave_case((16, 24, 4, 4), &[0, 1, 2, 3], (4, false, 1));
        assert_eq!(split.gpu_experts, 4);
        assert!(split.launch_names.len() > 6);
        assert!(split.max_err <= 2e-2, "subchunk max_err={}", split.max_err);

        // Missing staging capability (`can_stream = false`) falls back cleanly to CPU.
        let (no_stream_sched, no_stream_cpu) = plan_pcie_waves(
            cold_map_to_items(&build_cold_routes(16, &[0, 1, 2, 3], 4)),
            16,
            false,
            WavePlanConfig {
                expert_bytes: 1_671_168,
                pcie_miss_cap: 16,
                can_stream: false,
                ready_gpu_us: Some(0.0),
                min_gpu_experts: 1,
                override_min_toks: -1,
                wave_max_pairs: 64,
                wave_max_groups: 16,
                wave_tok_step: 16,
            },
            &[],
        )
        .unwrap();
        assert!(no_stream_sched.is_empty());
        assert_eq!(no_stream_cpu.len(), 4);

        // Cross-call bank_busy persistence waits on bank 0 and bank 1 before reuse.
        let (second_trace, second_err) = run_back_to_back_bank_busy_case();
        assert_eq!(second_trace[0], WaveTrace::WaitBank(0));
        assert_eq!(second_trace[4], WaveTrace::WaitBank(1));
        assert!(second_err <= 2e-2, "second_err={second_err}");
    }
}
