//! Shared MoE expert-swap H2D staging, host cold-expert storage, and
//! CPU/NVFP4/MXFP4 cold-expert evaluation helpers shared across all MoE runners.

use std::ops::Range;
use std::path::Path;
use std::time::{Duration, Instant};

use bytemuck::{cast_slice, cast_slice_mut};
use half::f16;
use xedeek_cpu::{
    CpuExpertBatchGroup, CpuExpertPrefillGroup, CpuExpertView, CpuMoeEngine, LowBitExpertGroup,
    LowBitExpertView, MoeWeightFormat, Mxfp4Relu2ExpertView, Mxfp4Relu2Group, Nvfp4ExpertGroup,
    Nvfp4ExpertView, Relu2ExpertGroup, Relu2ExpertView,
};
use xedeek_gpu::{DeviceArena, DeviceBuffer, Event, ImmediateList, PinnedHostBuffer};
use xedeek_model_io::mone::MoneLayerMap;
use xedeek_sys::{TempFileMmap, TempFileMmapWriter};

use crate::causal_target::{
    align64, expert_quant_cpu_moe_fmt, DevSlice, ExpertByteLens, ExpertQuant,
};
use crate::policy::residency::{ExpertResidencyTracker, PreparedSwap, MAX_EXPERTS};
use crate::EngineError;

use super::kernels::{
    GroupedMoeDispatch, GroupedMoeIo, HotExpertAddrs, HotExpertBiases, MoeActivation,
};
use super::meta::GroupedHotMeta;
use super::packs::MAX_ROUTED_EXPERTS_CAP;
use super::plan::{ColdCpuWorkItem, MAX_COLD_GROUPS};

/// Empty [`CpuExpertBatchGroup`] template for stack-allocated batched CPU MoE dispatch.
const EMPTY_BATCH_GROUP: CpuExpertBatchGroup<'static> = CpuExpertBatchGroup {
    expert: CpuExpertView {
        gate_up_qw: &[],
        gate_up_sc: &[],
        down_qw: &[],
        down_sc: &[],
    },
    num_tokens: 0,
    token_indices: [0; 8],
    route_weights: [0.0; 8],
};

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
    let total = srcs
        .iter()
        .try_fold(0usize, |a, s| a.checked_add(s.len()))
        .ok_or_else(|| EngineError::Runtime("expert swap staging length overflow".into()))?;
    if stage.len() < total {
        return Err(EngineError::Runtime(format!(
            "expert swap staging buffer too small: {} < {total}",
            stage.len()
        )));
    }
    let (mut offs, mut lens, mut used) = ([0; 6], [0; 6], 0);
    for (i, src) in srcs.iter().enumerate() {
        (offs[i], lens[i]) = (used, src.len());
        stage[used..used + src.len()].copy_from_slice(src);
        used += src.len();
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

/// Stages one promoted expert + optional NVFP4 global scales into `h_promo_stage`, copies them H2D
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
    let (slot, mut scratch) = (dec.vram_slot as usize, [0; MAX_EXPERTS]);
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
            let (h_st, _) = bufs.slot_table.as_ref().ok_or_else(|| {
                EngineError::Runtime("Exchange swap requires a slot table".into())
            })?;
            let host_row = h_st.get(row_base..row_base + row.len()).ok_or_else(|| {
                EngineError::Runtime("expert swap host slot table is too small".into())
            })?;
            let promote = dec.promote_expert as usize;
            let off =
                ((host_row[promote] - INDIRECT_SLOT) as usize - hot_slots) * lens.total_bytes();
            let mut src = &cold.as_bytes()[off..off + lens.total_bytes()];
            let raws = lens
                .as_bytes_array()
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

/// Geometry, quantization, and activation specification for CPU cold-expert evaluation.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct ColdMoeSpec {
    pub(crate) gu_quant: ExpertQuant,
    pub(crate) dn_quant: ExpertQuant,
    pub(crate) hidden: usize,
    pub(crate) inter: usize,
    pub(crate) activation: MoeActivation,
}

#[derive(Debug, Clone, Copy, PartialEq)]
enum ColdMoeBackend {
    Cpu(MoeWeightFormat, MoeWeightFormat),
    LowBit {
        gu: MoeWeightFormat,
        dn: MoeWeightFormat,
        gate_cap: f32,
        up_cap: f32,
    },
    Nvfp4 {
        gate_cap: f32,
        up_cap: f32,
    },
    Mxfp4Relu2 {
        clamp_scale: f32,
    },
    Relu2 {
        up: MoeWeightFormat,
        dn: MoeWeightFormat,
        clamp_scale: f32,
    },
}

const fn is_lowbit_cpu_fmt(f: MoeWeightFormat) -> bool {
    matches!(
        f,
        MoeWeightFormat::Iq4Xs
            | MoeWeightFormat::Q3K
            | MoeWeightFormat::Iq3Xxs
            | MoeWeightFormat::Iq3S
            | MoeWeightFormat::Q2K
            | MoeWeightFormat::Q2_0
            | MoeWeightFormat::Iq2Xxs
            | MoeWeightFormat::Iq2Xs
            | MoeWeightFormat::Iq2S
    )
}

impl ColdMoeSpec {
    /// Builds a grouped GPU MoE dispatch matching this cold spec's quants, activation, and latent dims.
    #[inline]
    #[must_use]
    pub(crate) const fn grouped_dispatch(
        self,
        weights: HotExpertAddrs,
        meta: GroupedHotMeta,
        io: GroupedMoeIo,
        m: usize,
    ) -> GroupedMoeDispatch {
        GroupedMoeDispatch {
            quants: (self.gu_quant, self.dn_quant),
            activation: self.activation,
            weights,
            biases: HotExpertBiases { gu: None, dn: None },
            meta,
            io,
            m: m as i32,
            hidden: self.hidden as i32,
            inter: self.inter as i32,
        }
    }

    fn backend(self) -> Result<ColdMoeBackend, EngineError> {
        let relu2_fmt = |q: ExpertQuant| match q {
            ExpertQuant::Nvfp4G16 => Some(MoeWeightFormat::Nvfp4G16),
            ExpertQuant::Mxfp4G32 => Some(MoeWeightFormat::Mxfp4G32),
            other => expert_quant_cpu_moe_fmt(other),
        };
        match (self.gu_quant, self.dn_quant, self.activation) {
            (
                ExpertQuant::Mxfp4G32,
                ExpertQuant::Mxfp4G32,
                MoeActivation::ClampedRelu2 { clamp_scale },
            ) => Ok(ColdMoeBackend::Mxfp4Relu2 { clamp_scale }),
            (gq, dq, MoeActivation::ClampedRelu2 { clamp_scale }) => {
                match (relu2_fmt(gq), relu2_fmt(dq)) {
                    (Some(up), Some(dn)) => Ok(ColdMoeBackend::Relu2 {
                        up,
                        dn,
                        clamp_scale,
                    }),
                    _ => Err(EngineError::Runtime(format!(
                        "unsupported ReLU2 cold expert formats ({gq:?}, {dq:?})"
                    ))),
                }
            }
            (
                ExpertQuant::Nvfp4G16,
                ExpertQuant::Nvfp4G16,
                MoeActivation::SwiGlu { gate_cap, up_cap },
            ) => Ok(ColdMoeBackend::Nvfp4 { gate_cap, up_cap }),
            (gq, dq, MoeActivation::SwiGlu { gate_cap, up_cap }) => {
                match (expert_quant_cpu_moe_fmt(gq), expert_quant_cpu_moe_fmt(dq)) {
                    (Some(gf), Some(df)) if is_lowbit_cpu_fmt(gf) || is_lowbit_cpu_fmt(df) => {
                        Ok(ColdMoeBackend::LowBit {
                            gu: gf,
                            dn: df,
                            gate_cap,
                            up_cap,
                        })
                    }
                    (Some(gf), Some(df)) => Ok(ColdMoeBackend::Cpu(gf, df)),
                    _ => Err(EngineError::Runtime(format!(
                        "unsupported mixed cold expert formats ({gq:?}, {dq:?})"
                    ))),
                }
            }
            (gq, dq, act) => Err(EngineError::Runtime(format!(
                "unsupported cold MoE backend ({gq:?}, {dq:?}, {act:?})"
            ))),
        }
    }
}

/// Zero-copy cold expert view provider for CPU (`W3A16`/`W4A16`), `NVFP4`, `MXFP4`, and MoNE novices.
pub(crate) trait ColdExpertSource<'a> {
    fn cpu_view(&self, _eid: usize) -> Result<CpuExpertView<'a>, EngineError> {
        Err(EngineError::Runtime("cpu_view unsupported".into()))
    }
    fn nvfp4_view(&self, _eid: usize) -> Result<Nvfp4ExpertView<'a>, EngineError> {
        Err(EngineError::Runtime("nvfp4_view unsupported".into()))
    }
    fn mxfp4_relu2_view(&self, _eid: usize) -> Result<Mxfp4Relu2ExpertView<'a>, EngineError> {
        Err(EngineError::Runtime("mxfp4_relu2_view unsupported".into()))
    }
    fn lowbit_view(&self, _eid: usize) -> Result<LowBitExpertView<'a>, EngineError> {
        Err(EngineError::Runtime("lowbit_view unsupported".into()))
    }
    fn relu2_view(&self, _eid: usize) -> Result<Relu2ExpertView<'a>, EngineError> {
        Err(EngineError::Runtime("relu2_view unsupported".into()))
    }
    /// Returns the constant FP32 novice vector for a MoNE-pruned expert (`Some(&[])` for zero novice),
    /// or `None` when `eid` is a retained full MLP expert.
    fn novice_vec(&self, _eid: usize) -> Option<&'a [f32]> {
        None
    }
}

/// Accumulates MoNE constant novice vectors (`y[tok, d] += w * novice[d]`) in FP32 onto FP16 `y_u16`.
fn accumulate_novices_f16(
    y_u16: &mut [u16],
    hidden: usize,
    novices: &[(&[f32], &[usize], &[f32])],
) {
    for &(vec, toks, wts) in novices {
        if vec.is_empty() {
            continue;
        }
        debug_assert_eq!(vec.len(), hidden);
        for (&tok, &w) in toks.iter().zip(wts) {
            let row = &mut y_u16[tok * hidden..(tok + 1) * hidden];
            for (dst, &nv) in row.iter_mut().zip(vec) {
                let sum = f16::from_bits(*dst).to_f32() + w * nv;
                *dst = f16::from_f32(sum).to_bits();
            }
        }
    }
}

fn eval_cold_mlp_m1<'a, S: ColdExpertSource<'a>>(
    cpu: &CpuMoeEngine,
    source: &S,
    spec: ColdMoeSpec,
    mlp_eids: &[usize],
    mlp_wts: &[f32],
    x_u16: &[u16],
    y_u16: &mut [u16],
) -> Result<(), EngineError> {
    if mlp_eids.is_empty() {
        y_u16[..spec.hidden].fill(0);
        return Ok(());
    }
    match spec.backend()? {
        ColdMoeBackend::Cpu(gf, df) => {
            let mut stack = [EMPTY_BATCH_GROUP.expert; MAX_ROUTED_EXPERTS_CAP];
            let heap: Vec<CpuExpertView<'_>>;
            let views: &[CpuExpertView<'_>] = if mlp_eids.len() <= MAX_ROUTED_EXPERTS_CAP {
                for (dst, &eid) in stack.iter_mut().zip(mlp_eids) {
                    *dst = source.cpu_view(eid)?;
                }
                &stack[..mlp_eids.len()]
            } else {
                heap = mlp_eids
                    .iter()
                    .map(|&e| source.cpu_view(e))
                    .collect::<Result<_, _>>()?;
                &heap
            };
            Ok(cpu.eval_cold_experts_f16(
                gf,
                df,
                x_u16,
                views,
                mlp_wts,
                spec.hidden,
                spec.inter,
                y_u16,
            )?)
        }
        ColdMoeBackend::LowBit {
            gu,
            dn,
            gate_cap,
            up_cap,
        } => {
            let views: Vec<_> = mlp_eids
                .iter()
                .map(|&e| source.lowbit_view(e))
                .collect::<Result<_, _>>()?;
            Ok(cpu.eval_lowbit_experts_f16(
                gu,
                dn,
                x_u16,
                &views,
                mlp_wts,
                (spec.hidden, spec.inter, gate_cap, up_cap),
                y_u16,
            )?)
        }
        ColdMoeBackend::Nvfp4 { gate_cap, up_cap } => {
            let views: Vec<_> = mlp_eids
                .iter()
                .map(|&e| source.nvfp4_view(e))
                .collect::<Result<_, _>>()?;
            Ok(cpu.eval_nvfp4_experts_f16(
                x_u16,
                &views,
                mlp_wts,
                spec.hidden,
                spec.inter,
                gate_cap,
                up_cap,
                y_u16,
            )?)
        }
        ColdMoeBackend::Mxfp4Relu2 { clamp_scale } => {
            let views = collect_expert_views(mlp_eids, |e| source.mxfp4_relu2_view(e))?;
            Ok(cpu.eval_mxfp4_relu2_experts_f16(
                x_u16,
                &views,
                mlp_wts,
                spec.hidden,
                spec.inter,
                clamp_scale,
                y_u16,
            )?)
        }
        ColdMoeBackend::Relu2 {
            up,
            dn,
            clamp_scale,
        } => {
            let views = collect_expert_views(mlp_eids, |e| source.relu2_view(e))?;
            Ok(cpu.eval_relu2_experts_f16(
                up,
                dn,
                x_u16,
                &views,
                mlp_wts,
                (spec.hidden, spec.inter, clamp_scale),
                y_u16,
            )?)
        }
    }
}

/// Evaluates `M = 1` cold experts on CPU (`W3A16`/`W4A16`/`MXFP4`), `NVFP4`, or MoNE novices into `y_u16`.
pub(crate) fn eval_cold_experts_m1<'a, S: ColdExpertSource<'a>>(
    cpu: &CpuMoeEngine,
    source: &S,
    spec: ColdMoeSpec,
    eids: &[usize],
    wts: &[f32],
    x_u16: &[u16],
    y_u16: &mut [u16],
) -> Result<(), EngineError> {
    if eids.is_empty() {
        return Ok(());
    }
    if !eids.iter().any(|&e| source.novice_vec(e).is_some()) {
        return eval_cold_mlp_m1(cpu, source, spec, eids, wts, x_u16, y_u16);
    }
    let mut mlp_eids = Vec::with_capacity(eids.len());
    let mut mlp_wts = Vec::with_capacity(wts.len());
    let mut novices: Vec<(&'a [f32], f32)> = Vec::new();
    for (&e, &w) in eids.iter().zip(wts) {
        if let Some(v) = source.novice_vec(e) {
            novices.push((v, w));
        } else {
            mlp_eids.push(e);
            mlp_wts.push(w);
        }
    }
    eval_cold_mlp_m1(cpu, source, spec, &mlp_eids, &mlp_wts, x_u16, y_u16)?;
    let row = &mut y_u16[..spec.hidden];
    for (vec, w) in novices {
        if vec.is_empty() {
            continue;
        }
        for (dst, &nv) in row.iter_mut().zip(vec) {
            let sum = f16::from_bits(*dst).to_f32() + w * nv;
            *dst = f16::from_f32(sum).to_bits();
        }
    }
    Ok(())
}

fn collect_expert_views<T>(
    eids: &[usize],
    f: impl Fn(usize) -> Result<T, EngineError>,
) -> Result<Vec<T>, EngineError> {
    eids.iter().map(|&e| f(e)).collect()
}

#[expect(
    clippy::too_many_arguments,
    reason = "stack-tiered helper avoids heap allocation on batched CPU MoE hot paths"
)]
fn eval_cold_cpu_batch_cap<'a, const CAP: usize, S: ColdExpertSource<'a>>(
    cpu: &CpuMoeEngine,
    source: &S,
    (gf, df): (MoeWeightFormat, MoeWeightFormat),
    spec: ColdMoeSpec,
    m: usize,
    routes: impl ExactSizeIterator<Item = (usize, &'a [usize], &'a [f32])>,
    x_u16: &[u16],
    y_u16: &mut [u16],
) -> Result<(), EngineError> {
    let (mut groups, n) = ([EMPTY_BATCH_GROUP; CAP], routes.len());
    for (dst, (eid, toks, wts)) in groups[..n].iter_mut().zip(routes) {
        let (mut ti, mut rw) = ([0; 8], [0.0; 8]);
        ti[..toks.len()].copy_from_slice(toks);
        rw[..wts.len()].copy_from_slice(wts);
        *dst = CpuExpertBatchGroup {
            expert: source.cpu_view(eid)?,
            num_tokens: toks.len(),
            token_indices: ti,
            route_weights: rw,
        };
    }
    Ok(cpu.eval_cold_experts_batch_f16(
        gf,
        df,
        x_u16,
        m,
        &groups[..n],
        spec.hidden,
        spec.inter,
        y_u16,
    )?)
}

fn collect_cold_groups<'a, T>(
    routes: impl IntoIterator<Item = (usize, &'a [usize], &'a [f32])>,
    mut make: impl FnMut(usize, &'a [usize], &'a [f32]) -> Result<T, EngineError>,
) -> Result<Vec<T>, EngineError> {
    routes.into_iter().map(|(e, t, w)| make(e, t, w)).collect()
}

/// Evaluates `M = 2..=8` batched cold experts on CPU (`W3A16`/`W4A16`/`MXFP4`), `NVFP4`, or MoNE novices into `y_u16`.
///
/// Stack-tiers CPU views by group count. A route pack has at most
/// `MAX_VERIFY_M * MAX_ROUTED_EXPERTS_CAP` visits, even when every order conflicts.
pub(crate) fn eval_cold_experts_batch<'a, S: ColdExpertSource<'a>>(
    cpu_engine: &CpuMoeEngine,
    source: &S,
    spec: ColdMoeSpec,
    m: usize,
    routes: impl ExactSizeIterator<Item = (usize, &'a [usize], &'a [f32])>,
    x_u16: &[u16],
    y_u16: &mut [u16],
) -> Result<(), EngineError> {
    match spec.backend()? {
        ColdMoeBackend::Cpu(gf, df) => {
            let mut mlp = Vec::with_capacity(routes.len());
            let mut novices = Vec::new();
            for (eid, toks, wts) in routes {
                if let Some(vec) = source.novice_vec(eid) {
                    novices.push((vec, toks, wts));
                } else {
                    mlp.push((eid, toks, wts));
                }
            }
            if mlp.is_empty() {
                y_u16[..m * spec.hidden].fill(0);
            } else {
                let run = match mlp.len() {
                    0..=24 => eval_cold_cpu_batch_cap::<24, _>,
                    25..=64 => eval_cold_cpu_batch_cap::<64, _>,
                    _ => eval_cold_cpu_batch_cap::<MAX_COLD_GROUPS, _>,
                };
                run(
                    cpu_engine,
                    source,
                    (gf, df),
                    spec,
                    m,
                    mlp.into_iter(),
                    x_u16,
                    y_u16,
                )?;
            }
            accumulate_novices_f16(y_u16, spec.hidden, &novices);
            Ok(())
        }
        ColdMoeBackend::LowBit { .. }
        | ColdMoeBackend::Nvfp4 { .. }
        | ColdMoeBackend::Mxfp4Relu2 { .. }
        | ColdMoeBackend::Relu2 { .. } => {
            if let Some(p) = PreparedColdPrefill::build(source, spec, routes)? {
                p.eval(cpu_engine, spec, m, x_u16, y_u16)?;
            }
            Ok(())
        }
    }
}

enum PreparedColdMlp<'a> {
    Nvfp4(f32, f32, Vec<Nvfp4ExpertGroup<'a>>),
    Cpu(
        MoeWeightFormat,
        MoeWeightFormat,
        Vec<CpuExpertPrefillGroup<'a>>,
    ),
    LowBit(
        MoeWeightFormat,
        MoeWeightFormat,
        f32,
        f32,
        Vec<LowBitExpertGroup<'a>>,
    ),
    Mxfp4Relu2(f32, Vec<Mxfp4Relu2Group<'a>>),
    Relu2(
        MoeWeightFormat,
        MoeWeightFormat,
        f32,
        Vec<Relu2ExpertGroup<'a>>,
    ),
}

/// Prepared CPU (`W3A16`/`W4A16`/`MXFP4`), low-bit GGUF, `NVFP4`, and MoNE novice groups for prefill (`M >= 2`).
pub(crate) struct PreparedColdPrefill<'a> {
    mlp: Option<PreparedColdMlp<'a>>,
    novices: Vec<(&'a [f32], &'a [usize], &'a [f32])>,
}

impl<'a> PreparedColdPrefill<'a> {
    /// Builds prefill cold-expert groups from `(expert_id, token_indices, route_weights)` tuples,
    /// returning `Ok(None)` when `groups` is empty.
    pub(crate) fn build<S: ColdExpertSource<'a>, I>(
        source: &S,
        spec: ColdMoeSpec,
        groups: I,
    ) -> Result<Option<Self>, EngineError>
    where
        I: IntoIterator<Item = (usize, &'a [usize], &'a [f32])>,
    {
        let mut mlp_routes = Vec::new();
        let mut novices = Vec::new();
        for (eid, toks, wts) in groups {
            if let Some(vec) = source.novice_vec(eid) {
                novices.push((vec, toks, wts));
            } else {
                mlp_routes.push((eid, toks, wts));
            }
        }
        if mlp_routes.is_empty() && novices.is_empty() {
            return Ok(None);
        }
        let mlp = if mlp_routes.is_empty() {
            None
        } else {
            let built = match spec.backend()? {
                ColdMoeBackend::Nvfp4 { gate_cap, up_cap } => PreparedColdMlp::Nvfp4(
                    gate_cap,
                    up_cap,
                    collect_cold_groups(mlp_routes, |eid, token_indices, route_weights| {
                        Ok(Nvfp4ExpertGroup {
                            expert: source.nvfp4_view(eid)?,
                            token_indices,
                            route_weights,
                        })
                    })?,
                ),
                ColdMoeBackend::Cpu(gf, df) => PreparedColdMlp::Cpu(
                    gf,
                    df,
                    collect_cold_groups(mlp_routes, |eid, token_indices, route_weights| {
                        Ok(CpuExpertPrefillGroup {
                            expert: source.cpu_view(eid)?,
                            token_indices,
                            route_weights,
                        })
                    })?,
                ),
                ColdMoeBackend::LowBit {
                    gu,
                    dn,
                    gate_cap,
                    up_cap,
                } => PreparedColdMlp::LowBit(
                    gu,
                    dn,
                    gate_cap,
                    up_cap,
                    collect_cold_groups(mlp_routes, |eid, token_indices, route_weights| {
                        Ok(LowBitExpertGroup {
                            expert: source.lowbit_view(eid)?,
                            token_indices,
                            route_weights,
                        })
                    })?,
                ),
                ColdMoeBackend::Mxfp4Relu2 { clamp_scale } => PreparedColdMlp::Mxfp4Relu2(
                    clamp_scale,
                    collect_cold_groups(mlp_routes, |eid, token_indices, route_weights| {
                        Ok(Mxfp4Relu2Group {
                            expert: source.mxfp4_relu2_view(eid)?,
                            token_indices,
                            route_weights,
                        })
                    })?,
                ),
                ColdMoeBackend::Relu2 {
                    up,
                    dn,
                    clamp_scale,
                } => PreparedColdMlp::Relu2(
                    up,
                    dn,
                    clamp_scale,
                    collect_cold_groups(mlp_routes, |eid, token_indices, route_weights| {
                        Ok(Relu2ExpertGroup {
                            expert: source.relu2_view(eid)?,
                            token_indices,
                            route_weights,
                        })
                    })?,
                ),
            };
            Some(built)
        };
        Ok(Some(Self { mlp, novices }))
    }

    /// Evaluates the prepared prefill groups (and any MoNE novices) into `y_u16`.
    pub(crate) fn eval(
        &self,
        cpu: &CpuMoeEngine,
        spec: ColdMoeSpec,
        m: usize,
        x_u16: &[u16],
        y_u16: &mut [u16],
    ) -> Result<(), EngineError> {
        match self.mlp.as_ref() {
            Some(PreparedColdMlp::Nvfp4(gc, uc, g)) => {
                cpu.eval_nvfp4_grouped_f16(x_u16, m, g, spec.hidden, spec.inter, *gc, *uc, y_u16)?;
            }
            Some(PreparedColdMlp::Cpu(gf, df, g)) => {
                cpu.eval_cold_experts_prefill_f16(
                    *gf,
                    *df,
                    x_u16,
                    m,
                    g,
                    spec.hidden,
                    spec.inter,
                    y_u16,
                )?;
            }
            Some(PreparedColdMlp::LowBit(gu, dn, gc, uc, g)) => {
                cpu.eval_lowbit_experts_grouped_f16(
                    *gu,
                    *dn,
                    x_u16,
                    m,
                    g,
                    (spec.hidden, spec.inter),
                    (*gc, *uc),
                    y_u16,
                )?;
            }
            Some(PreparedColdMlp::Mxfp4Relu2(cs, g)) => {
                cpu.eval_mxfp4_relu2_grouped_f16(x_u16, m, g, spec.hidden, spec.inter, *cs, y_u16)?;
            }
            Some(PreparedColdMlp::Relu2(up, dn, cs, g)) => {
                cpu.eval_relu2_experts_grouped_f16(
                    *up,
                    *dn,
                    x_u16,
                    m,
                    g,
                    (spec.hidden, spec.inter, *cs),
                    y_u16,
                )?;
            }
            None => y_u16[..m * spec.hidden].fill(0),
        }
        accumulate_novices_f16(y_u16, spec.hidden, &self.novices);
        Ok(())
    }
}

/// Work descriptor for unified cold-expert CPU evaluation and H2D upload.
#[derive(Clone, Copy)]
pub(crate) enum ColdEvalWork<'a> {
    M1(&'a [ColdCpuWorkItem]),
    Batch {
        m: usize,
        items: &'a [ColdCpuWorkItem],
    },
    Prefill {
        m: usize,
        items: &'a [ColdCpuWorkItem],
    },
}

/// Evaluates `work` on CPU/NVFP4/MXFP4 from `h_x` into `h_y` and enqueues H2D copy into `d_dst`.
#[expect(
    clippy::too_many_arguments,
    reason = "shared cold-expert CPU evaluation and H2D upload primitive"
)]
pub(crate) fn run_cold_eval_upload<'a, S: ColdExpertSource<'a>>(
    cpu: &CpuMoeEngine,
    h_x: &PinnedHostBuffer,
    h_y: &mut PinnedHostBuffer,
    check_hot: Option<&Event>,
    (ws, list, d_dst): (&mut DeviceArena, &mut ImmediateList, DevSlice),
    src: &S,
    spec: ColdMoeSpec,
    work: ColdEvalWork<'a>,
) -> Result<(Duration, bool), EngineError> {
    let m = match &work {
        ColdEvalWork::M1(_) => 1,
        ColdEvalWork::Batch { m, .. } | ColdEvalWork::Prefill { m, .. } => *m,
    };
    let bytes = m * spec.hidden * 2;
    let (x, y) = (
        cast_slice(&h_x.as_bytes()[..bytes]),
        cast_slice_mut(&mut h_y.as_bytes_mut()[..bytes]),
    );
    let t0 = Instant::now();
    match work {
        ColdEvalWork::M1(items) => {
            if items.len() <= MAX_ROUTED_EXPERTS_CAP {
                let (mut eids, mut wts) = (
                    [0usize; MAX_ROUTED_EXPERTS_CAP],
                    [0.0f32; MAX_ROUTED_EXPERTS_CAP],
                );
                for (i, it) in items.iter().enumerate() {
                    eids[i] = it.expert_id;
                    wts[i] = it.route_weights[0];
                }
                eval_cold_experts_m1(
                    cpu,
                    src,
                    spec,
                    &eids[..items.len()],
                    &wts[..items.len()],
                    x,
                    y,
                )?;
            } else {
                let eids: Vec<usize> = items.iter().map(|it| it.expert_id).collect();
                let wts: Vec<f32> = items.iter().map(|it| it.route_weights[0]).collect();
                eval_cold_experts_m1(cpu, src, spec, &eids, &wts, x, y)?;
            }
        }
        ColdEvalWork::Batch { m, items } => {
            let routes = items.iter().map(|it| {
                (
                    it.expert_id,
                    it.token_indices.as_slice(),
                    it.route_weights.as_slice(),
                )
            });
            eval_cold_experts_batch(cpu, src, spec, m, routes, x, y)?;
        }
        ColdEvalWork::Prefill { m, items } => {
            let routes = items.iter().map(|it| {
                (
                    it.expert_id,
                    it.token_indices.as_slice(),
                    it.route_weights.as_slice(),
                )
            });
            if let Some(prepared) = PreparedColdPrefill::build(src, spec, routes)? {
                prepared.eval(cpu, spec, m, x, y)?;
            }
        }
    }
    let elapsed = t0.elapsed();
    let cpu_dom = check_hot
        .map(Event::is_complete)
        .transpose()?
        .unwrap_or(false);
    d_dst.copy_h2d(ws, list, h_y, 0, bytes, None, &[])?;
    Ok((elapsed, cpu_dom))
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
        let (mut ranges, mut off) = (std::array::from_fn(|_| 0..0usize), 0usize);
        for (i, bytes) in chunks.iter().enumerate() {
            off = if i > 0 { align64(off) } else { off };
            ranges[i] = off..off + bytes.len();
            off = ranges[i].end;
        }
        let mut writer = TempFileMmapWriter::create(spill_dir, off)?;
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

    /// Returns raw byte slices `[gu_qw, gu_sc, dn_qw, dn_sc]` for `expert_id` across all formats.
    pub(crate) fn view_raw_bytes(
        &self,
        eid: usize,
        lens: ExpertByteLens,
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
        Ok([
            slice_owned_expert(bytemuck::cast_slice(gq), eid, lens.gu_qw, "gu_qw")?,
            slice_owned_expert(gs_b, eid, lens.gu_sc, "gu_sc")?,
            slice_owned_expert(bytemuck::cast_slice(dq), eid, lens.dn_qw, "dn_qw")?,
            slice_owned_expert(ds_b, eid, lens.dn_sc, "dn_sc")?,
        ])
    }

    fn view_u8_planes(
        &self,
        eid: usize,
        lens: ExpertByteLens,
    ) -> Result<U8ColdPlanes<'_>, EngineError> {
        let (gq, _, gs, dq, _, ds) = self.slices();
        Ok((
            slice_owned_expert(gq, eid, lens.gu_qw_u32(), "gu_qw")?,
            slice_owned_expert(gs, eid, lens.gu_sc, "gu_sc")?,
            slice_owned_expert(dq, eid, lens.dn_qw_u32(), "dn_qw")?,
            slice_owned_expert(ds, eid, lens.dn_sc, "dn_sc")?,
        ))
    }

    pub(crate) fn view_nvfp4(
        &self,
        expert_id: usize,
        lens: ExpertByteLens,
        (gate_s2, up_s2, down_s2): (f32, f32, f32),
    ) -> Result<Nvfp4ExpertView<'_>, EngineError> {
        let (gate_up_qw, gate_up_sc, down_qw, down_sc) = self.view_u8_planes(expert_id, lens)?;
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

/// Borrowed cold-expert view source combining [`HostLayerColdExperts`], [`ExpertByteLens`],
/// NVFP4 global scales, and optional MoNE compact remap + novice vectors.
#[derive(Clone, Copy)]
pub(crate) struct HostColdLayerSource<'a> {
    host: &'a HostLayerColdExperts,
    lens: ExpertByteLens,
    gu_gs: &'a [f32],
    dn_gs: &'a [f32],
    mone: Option<&'a MoneLayerCold>,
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

    /// Builds a [`ExpertSwapPayload::Packed`] for `eid` with optional NVFP4 global scales.
    ///
    /// `gu_gs_floats` is `0` when `gate_up`/`up` is not NVFP4, `1` for non-gated `ReLU^2` NVFP4,
    /// and `2` for paired gated NVFP4.
    pub(crate) fn swap_payload(
        &self,
        eid: usize,
        gu_gs_floats: usize,
        has_dn_gs: bool,
    ) -> Result<ExpertSwapPayload<'a>, EngineError> {
        let idx = self.bank_index(eid)?;
        let raws = self.host.view_raw_bytes(idx, self.lens)?;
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

impl<'a> ColdExpertSource<'a> for HostColdLayerSource<'a> {
    fn cpu_view(&self, eid: usize) -> Result<CpuExpertView<'a>, EngineError> {
        let idx = self.bank_index(eid)?;
        let l = self.lens;
        self.host.view(
            idx,
            l.gu_qw_u32(),
            l.gu_sc_f16(),
            l.dn_qw_u32(),
            l.dn_sc_f16(),
        )
    }

    fn nvfp4_view(&self, eid: usize) -> Result<Nvfp4ExpertView<'a>, EngineError> {
        let idx = self.bank_index(eid)?;
        let [g, u] = self
            .gu_gs
            .get(idx * 2..idx * 2 + 2)
            .map_or([1.0, 1.0], |s| [s[0], s[1]]);
        let d = self.dn_gs.get(idx).copied().unwrap_or(1.0);
        self.host.view_nvfp4(idx, self.lens, (g, u, d))
    }

    fn mxfp4_relu2_view(&self, eid: usize) -> Result<Mxfp4Relu2ExpertView<'a>, EngineError> {
        let idx = self.bank_index(eid)?;
        let (w1_qw, w1_sc, w2_qw, w2_sc) = self.host.view_u8_planes(idx, self.lens)?;
        Ok(Mxfp4Relu2ExpertView {
            w1_qw,
            w1_sc,
            w2_qw,
            w2_sc,
        })
    }

    fn lowbit_view(&self, eid: usize) -> Result<LowBitExpertView<'a>, EngineError> {
        let idx = self.bank_index(eid)?;
        let [gu_qw, gu_sc, dn_qw, dn_sc] = self.host.view_raw_bytes(idx, self.lens)?;
        Ok(LowBitExpertView {
            gate_up_qw: cast_slice(gu_qw),
            gate_up_sc: gu_sc,
            down_qw: cast_slice(dn_qw),
            down_sc: dn_sc,
        })
    }

    fn relu2_view(&self, eid: usize) -> Result<Relu2ExpertView<'a>, EngineError> {
        let idx = self.bank_index(eid)?;
        let [up_qw, up_sc, dn_qw, dn_sc] = self.host.view_raw_bytes(idx, self.lens)?;
        let up_s2 = self.gu_gs.get(idx).copied().unwrap_or(1.0);
        let down_s2 = self.dn_gs.get(idx).copied().unwrap_or(1.0);
        Ok(Relu2ExpertView {
            up_qw: cast_slice(up_qw),
            up_sc,
            up_s2,
            down_qw: cast_slice(dn_qw),
            down_sc: dn_sc,
            down_s2,
        })
    }

    fn novice_vec(&self, eid: usize) -> Option<&'a [f32]> {
        self.mone.and_then(|m| m.novice_vec(eid))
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
    use super::{
        eval_cold_experts_batch, populate_slot_table, slot_row_stage_offset,
        stage_expert_swap_payload, ColdExpertSource, ColdMoeBackend, ColdMoeSpec,
        HostLayerColdExperts, SlotRowStage, SwapStageLayout, EMPTY_BATCH_GROUP, MAX_COLD_GROUPS,
    };
    use crate::causal_target::{ExpertByteLens, ExpertQuant};
    use crate::EngineError;
    use xedeek_cpu::{CpuExpertView, CpuIsa, CpuMoeEngine, MoeWeightFormat};

    struct TestCpuSource {
        gu_qw: Vec<u32>,
        gu_sc: Vec<u16>,
        dn_qw: Vec<u32>,
        dn_sc: Vec<u16>,
        lens: ExpertByteLens,
    }

    impl<'a> ColdExpertSource<'a> for &'a TestCpuSource {
        fn cpu_view(&self, eid: usize) -> Result<CpuExpertView<'a>, EngineError> {
            let (gq, gs, dq, ds) = (
                self.lens.gu_qw_u32(),
                self.lens.gu_sc_f16(),
                self.lens.dn_qw_u32(),
                self.lens.dn_sc_f16(),
            );
            Ok(CpuExpertView {
                gate_up_qw: &self.gu_qw[eid * gq..(eid + 1) * gq],
                gate_up_sc: &self.gu_sc[eid * gs..(eid + 1) * gs],
                down_qw: &self.dn_qw[eid * dq..(eid + 1) * dq],
                down_sc: &self.dn_sc[eid * ds..(eid + 1) * ds],
            })
        }
    }

    #[test]
    fn last_of_128_cold_groups_contributes_to_the_last_token() {
        let engine = CpuMoeEngine::with_isa(1, CpuIsa::Scalar);
        let q = ExpertQuant::W4A16G128;
        let lens = ExpertByteLens::compute(q, q, 128, 128);
        let spec = ColdMoeSpec {
            gu_quant: q,
            dn_quant: q,
            hidden: 128,
            inter: 128,
            activation: crate::moe::MoeActivation::SwiGlu {
                gate_cap: 0.0,
                up_cap: 0.0,
            },
        };
        // Gate/up project ones to one. Only expert 127 has a nonzero down projection.
        let mut dn_qw = vec![0x8888_8888; 128 * 2048];
        dn_qw[127 * 2048..].fill(0x9999_9999);
        let host = TestCpuSource {
            gu_qw: vec![0x9999_9999; 128 * 4096],
            gu_sc: vec![0x2000; 128 * 256],
            dn_qw,
            dn_sc: vec![0x2000; 128 * 128],
            lens,
        };
        let source = &host;
        let tokens = [0, 1, 2, 3, 4, 5, 6, 7];
        let mut y = [0x7e00; 1024];
        eval_cold_experts_batch(
            &engine,
            &source,
            spec,
            8,
            (0..MAX_COLD_GROUPS).map(|i| (i, &tokens[i / 16..=i / 16], &[1.0][..])),
            &[0x3c00; 1024],
            &mut y,
        )
        .unwrap();
        assert_eq!(y[..896], [0; 896]);
        assert_eq!(y[896..], [0x39d9; 128]); // SiLU(1) rounded to FP16
    }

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
            ExpertResidencyConfig, ExpertResidencyTracker, SwapDecision, MAX_EXPERTS,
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
        let mut scratch = [0; MAX_EXPERTS];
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
    fn cold_moe_spec_backend_resolution_and_empty_batch_group() {
        assert_eq!(EMPTY_BATCH_GROUP.num_tokens, 0);
        assert_eq!(EMPTY_BATCH_GROUP.expert.gate_up_qw, [0u32; 0]);

        let cpu = ColdMoeSpec {
            gu_quant: ExpertQuant::W3A16G64,
            dn_quant: ExpertQuant::W4A16G128,
            hidden: 2560,
            inter: 640,
            activation: crate::moe::MoeActivation::SwiGlu {
                gate_cap: 0.0,
                up_cap: 0.0,
            },
        };
        assert_eq!(
            cpu.backend().unwrap(),
            ColdMoeBackend::Cpu(MoeWeightFormat::W3A16G64, MoeWeightFormat::W4A16G128)
        );

        let nvfp4 = ColdMoeSpec {
            gu_quant: ExpertQuant::Nvfp4G16,
            dn_quant: ExpertQuant::Nvfp4G16,
            hidden: 2560,
            inter: 640,
            activation: crate::moe::MoeActivation::SwiGlu {
                gate_cap: 7.0,
                up_cap: 7.0,
            },
        };
        assert_eq!(
            nvfp4.backend().unwrap(),
            ColdMoeBackend::Nvfp4 {
                gate_cap: 7.0,
                up_cap: 7.0,
            }
        );

        let mxfp4 = ColdMoeSpec {
            gu_quant: ExpertQuant::Mxfp4G32,
            dn_quant: ExpertQuant::Mxfp4G32,
            hidden: 1024,
            inter: 1536,
            activation: crate::moe::MoeActivation::ClampedRelu2 { clamp_scale: 16.0 },
        };
        assert_eq!(
            mxfp4.backend().unwrap(),
            ColdMoeBackend::Mxfp4Relu2 { clamp_scale: 16.0 }
        );

        let mixed = ColdMoeSpec {
            gu_quant: ExpertQuant::Nvfp4G16,
            dn_quant: ExpertQuant::W4A16G128,
            hidden: 2560,
            inter: 640,
            activation: crate::moe::MoeActivation::SwiGlu {
                gate_cap: 0.0,
                up_cap: 0.0,
            },
        };
        assert!(mixed.backend().is_err());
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

    #[test]
    fn cold_offload_runs_w4a16_g32_asym_and_nvfp4_end_to_end_zero_transpose() {
        use super::{eval_cold_experts_m1, HostColdLayerSource};
        use xedeek_core::quant::nvfp4::{interleave_nvfp4_gate_up, quantize_pack_nvfp4_g16};
        use xedeek_core::quant::w4a16_g32_asym::quantize_pack_w4a16_g32_asym;
        use xedeek_core::quant::{f16_bits_to_f32, f32_to_f16_bits};

        let engine = CpuMoeEngine::new(2);
        let (h, i) = (64usize, 64usize);
        let x = vec![f32_to_f16_bits(0.25); h];

        // 1) W4A16_G32_ASYM (GGUF asymmetric zero-transpose cold expert path)
        let gu_src: Vec<f32> = (0..(2 * i * h))
            .map(|k| ((k % 17) as f32 - 8.0) * 0.02)
            .collect();
        let dn_src: Vec<f32> = (0..(h * i))
            .map(|k| ((k % 13) as f32 - 6.0) * 0.02)
            .collect();
        let (gu_qw, gu_sc) = quantize_pack_w4a16_g32_asym(&gu_src, 2 * i, h).unwrap();
        let (dn_qw, dn_sc) = quantize_pack_w4a16_g32_asym(&dn_src, h, i).unwrap();
        let g32_cold =
            HostLayerColdExperts::from_heap(gu_qw, gu_sc, Vec::new(), dn_qw, dn_sc, Vec::new());
        let g32_lens =
            ExpertByteLens::compute(ExpertQuant::W4A16G32Asym, ExpertQuant::W4A16G32Asym, h, i);
        let g32_src = HostColdLayerSource::new(&g32_cold, g32_lens, &[], &[]);
        let g32_spec = ColdMoeSpec {
            gu_quant: ExpertQuant::W4A16G32Asym,
            dn_quant: ExpertQuant::W4A16G32Asym,
            hidden: h,
            inter: i,
            activation: crate::moe::MoeActivation::SwiGlu {
                gate_cap: 0.0,
                up_cap: 0.0,
            },
        };
        let mut y_g32 = vec![0u16; h];
        eval_cold_experts_m1(&engine, &g32_src, g32_spec, &[0], &[1.0], &x, &mut y_g32).unwrap();
        assert!(y_g32.iter().all(|&b| f16_bits_to_f32(b).is_finite()));
        assert!(y_g32.iter().any(|&b| f16_bits_to_f32(b).abs() > 1e-4));

        // 2) NVFP4_G16 routed through CpuMoeEngine SIMD backend (zero-transpose)
        let (g_qw, g_sc, g_s2) = quantize_pack_nvfp4_g16(&gu_src[..i * h], i, h).unwrap();
        let (u_qw, u_sc, u_s2) = quantize_pack_nvfp4_g16(&gu_src[i * h..], i, h).unwrap();
        let (nv_gu_qw, nv_gu_sc) =
            interleave_nvfp4_gate_up(&g_qw, &g_sc, &u_qw, &u_sc, i, h).unwrap();
        let (nv_dn_qw, nv_dn_sc, d_s2) = quantize_pack_nvfp4_g16(&dn_src, h, i).unwrap();
        let nv_cold = HostLayerColdExperts::from_heap(
            nv_gu_qw,
            Vec::new(),
            nv_gu_sc,
            nv_dn_qw,
            Vec::new(),
            nv_dn_sc,
        );
        let nv_lens = ExpertByteLens::compute(ExpertQuant::Nvfp4G16, ExpertQuant::Nvfp4G16, h, i);
        let gu_gs = [g_s2, u_s2];
        let dn_gs = [d_s2];
        let nv_src = HostColdLayerSource::new(&nv_cold, nv_lens, &gu_gs, &dn_gs);
        let nv_spec = ColdMoeSpec {
            gu_quant: ExpertQuant::Nvfp4G16,
            dn_quant: ExpertQuant::Nvfp4G16,
            hidden: h,
            inter: i,
            activation: crate::moe::MoeActivation::SwiGlu {
                gate_cap: 7.0,
                up_cap: 7.0,
            },
        };
        let mut y_nv = vec![0u16; h];
        eval_cold_experts_m1(&engine, &nv_src, nv_spec, &[0], &[1.0], &x, &mut y_nv).unwrap();
        assert!(y_nv.iter().all(|&b| f16_bits_to_f32(b).is_finite()));
        assert!(y_nv.iter().any(|&b| f16_bits_to_f32(b).abs() > 1e-4));
    }

    #[test]
    fn stage_wave_bytes_nvfp4_relu2_1float_stride_stages_last_expert_without_oob() {
        let lens =
            ExpertByteLens::compute_non_gated(ExpertQuant::Nvfp4G16, ExpertQuant::Nvfp4G16, 64, 64);
        let num_experts = 4usize;
        let host = HostLayerColdExperts::from_heap(
            vec![0x11u32; num_experts * lens.gu_qw_u32()],
            Vec::new(),
            vec![0x22u8; num_experts * lens.gu_sc],
            vec![0x33u32; num_experts * lens.dn_qw_u32()],
            Vec::new(),
            vec![0x44u8; num_experts * lens.dn_sc],
        );
        let gu_gs = [1.25f32, 2.5, 3.75, 4.5];
        let dn_gs = [0.5f32, 0.75, 1.0, 1.25];
        let pb = lens.as_bytes_array();
        let gu_gs_b =
            crate::moe::MoeActivation::ClampedRelu2 { clamp_scale: 0.0 }.nvfp4_gu_gs_bytes();
        assert_eq!(gu_gs_b, 4);
        let eb = [pb[0], pb[1], gu_gs_b, pb[2], 4, pb[3]];
        let bank_exp = 2usize;
        let stride: usize = eb.iter().sum();
        let mut stage = vec![0u8; 2 * bank_exp * stride];
        let wave = [
            crate::moe::plan::WaveExpertPlan {
                expert_id: 1,
                wave_slot: 0,
                token_indices: Vec::new(),
                route_weights: Vec::new(),
            },
            crate::moe::plan::WaveExpertPlan {
                expert_id: num_experts - 1,
                wave_slot: 1,
                token_indices: Vec::new(),
                route_weights: Vec::new(),
            },
        ];
        let offs = super::super::waves::stage_wave_bytes(
            &mut stage,
            &host,
            None,
            lens,
            (&gu_gs, &dn_gs),
            &wave,
            (bank_exp, eb, 0),
        )
        .unwrap();
        assert_eq!(&stage[offs[2]..offs[2] + 4], &gu_gs[1].to_le_bytes());
        assert_eq!(&stage[offs[2] + 4..offs[2] + 8], &gu_gs[3].to_le_bytes());
        assert_eq!(&stage[offs[4]..offs[4] + 4], &dn_gs[1].to_le_bytes());
        assert_eq!(&stage[offs[4] + 4..offs[4] + 8], &dn_gs[3].to_le_bytes());
        // Verify swap_payload uses explicit stride even when dn_gs is empty (mixed NVFP4-up + non-NVFP4-down).
        let src = super::HostColdLayerSource::new(&host, lens, &gu_gs, &[]);
        let payload = src.swap_payload(num_experts - 1, 1, false).unwrap();
        assert!(matches!(
            payload,
            super::ExpertSwapPayload::Packed {
                gu_gs: Some(&[4.5]),
                dn_gs: None,
                ..
            }
        ));
    }

    fn make_mone_nvfp4_fixture(
        h: usize,
        i: usize,
    ) -> (
        HostLayerColdExperts,
        [f32; 4],
        [f32; 2],
        ExpertByteLens,
        ColdMoeSpec,
    ) {
        use xedeek_core::quant::nvfp4::{interleave_nvfp4_gate_up, quantize_pack_nvfp4_g16};

        let gu_src: Vec<f32> = (0..(2 * i * h))
            .map(|k| ((k % 15) as f32 - 7.0) * 0.02)
            .collect();
        let dn_src: Vec<f32> = (0..(h * i))
            .map(|k| ((k % 11) as f32 - 5.0) * 0.02)
            .collect();
        let (g_qw, g_sc, g_s2) = quantize_pack_nvfp4_g16(&gu_src[..i * h], i, h).unwrap();
        let (u_qw, u_sc, u_s2) = quantize_pack_nvfp4_g16(&gu_src[i * h..], i, h).unwrap();
        let (gu_qw, gu_sc) = interleave_nvfp4_gate_up(&g_qw, &g_sc, &u_qw, &u_sc, i, h).unwrap();
        let (dn_qw, dn_sc, d_s2) = quantize_pack_nvfp4_g16(&dn_src, h, i).unwrap();
        let pad_u32 = |v: &[u32]| [vec![0u32; v.len()], v.to_vec()].concat();
        let pad_u8 = |v: &[u8]| [vec![0u8; v.len()], v.to_vec()].concat();
        let cold = HostLayerColdExperts::from_heap(
            pad_u32(&gu_qw),
            Vec::new(),
            pad_u8(&gu_sc),
            pad_u32(&dn_qw),
            Vec::new(),
            pad_u8(&dn_sc),
        );
        let lens = ExpertByteLens::compute(ExpertQuant::Nvfp4G16, ExpertQuant::Nvfp4G16, h, i);
        let spec = ColdMoeSpec {
            gu_quant: ExpertQuant::Nvfp4G16,
            dn_quant: ExpertQuant::Nvfp4G16,
            hidden: h,
            inter: i,
            activation: crate::moe::MoeActivation::SwiGlu {
                gate_cap: 7.0,
                up_cap: 7.0,
            },
        };
        (cold, [1.0, 1.0, g_s2, u_s2], [1.0, d_s2], lens, spec)
    }

    #[test]
    fn mone_cold_eval_mixes_retained_experts_novices_and_zero_novice_parity() {
        use super::{
            eval_cold_experts_m1, HostColdLayerSource, MoneLayerCold, PreparedColdPrefill,
        };
        use xedeek_core::quant::{f16_bits_to_f32, f32_to_f16_bits};
        use xedeek_model_io::mone::MoneLayerMap;

        let engine = CpuMoeEngine::with_isa(1, CpuIsa::Scalar);
        let (h, i) = (64usize, 64usize);
        let x: Vec<u16> = (0..(2 * h))
            .map(|k| f32_to_f16_bits(((k % 9) as f32 - 4.0) * 0.1))
            .collect();
        let map = MoneLayerMap::from_retained(4, vec![1, 3]).unwrap();
        let (cold, gu_gs, dn_gs, lens, spec) = make_mone_nvfp4_fixture(h, i);
        let novices = [vec![0.5f32; h], vec![-0.25f32; h]].concat();
        let mone = MoneLayerCold::new(&map, Some(novices), h).unwrap();
        let src = HostColdLayerSource::new(&cold, lens, &gu_gs, &dn_gs).with_mone(Some(&mone));

        let mut ref_e3 = vec![0u16; h];
        eval_cold_experts_m1(&engine, &src, spec, &[3], &[0.6], &x[..h], &mut ref_e3).unwrap();
        let mut y_m1 = vec![0u16; h];
        eval_cold_experts_m1(
            &engine,
            &src,
            spec,
            &[3, 0],
            &[0.6, 0.4],
            &x[..h],
            &mut y_m1,
        )
        .unwrap();
        let m1_err = y_m1
            .iter()
            .zip(&ref_e3)
            .map(|(&got, &base)| (f16_bits_to_f32(got) - (f16_bits_to_f32(base) + 0.2)).abs())
            .fold(0.0f32, f32::max);
        assert!(m1_err <= 2e-3, "MoNE M=1 mix max_err={m1_err}");

        let prep = PreparedColdPrefill::build(
            &src,
            spec,
            [
                (3usize, &[0usize][..], &[0.6f32][..]),
                (0usize, &[0usize][..], &[0.4f32][..]),
                (2usize, &[1usize][..], &[0.8f32][..]),
            ],
        )
        .unwrap()
        .expect("non-empty prepared prefill");
        let mut y_pre = vec![0x7E00u16; 2 * h];
        prep.eval(&engine, spec, 2, &x, &mut y_pre).unwrap();
        assert_eq!(&y_pre[..h], &y_m1[..]);
        let tok1_err = y_pre[h..]
            .iter()
            .map(|&got| (f16_bits_to_f32(got) - (-0.2)).abs())
            .fold(0.0f32, f32::max);
        assert!(
            tok1_err <= 1e-3,
            "MoNE novice-only token max_err={tok1_err}"
        );

        let zero_mone = MoneLayerCold::new(&map, None, h).unwrap();
        let zero_src =
            HostColdLayerSource::new(&cold, lens, &gu_gs, &dn_gs).with_mone(Some(&zero_mone));
        let mut y_zero = vec![0x7E00u16; h];
        eval_cold_experts_m1(
            &engine,
            &zero_src,
            spec,
            &[0, 2],
            &[0.5, 0.5],
            &x[..h],
            &mut y_zero,
        )
        .unwrap();
        assert_eq!(y_zero, vec![0u16; h]);
    }
}
