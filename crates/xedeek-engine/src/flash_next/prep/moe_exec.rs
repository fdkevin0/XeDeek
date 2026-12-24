//! Shared MoE expert-swap H2D staging and CPU/NVFP4 cold-expert evaluation helpers
//! used across both `flash_next/*` and `models/hybrid_moe_exec.rs`.

use std::collections::BTreeMap;

use xedeek_cpu_moe::{
    CpuExpertBatchGroup, CpuExpertPrefillGroup, CpuExpertView, CpuMoeEngine, MoeWeightFormat,
};
use xedeek_l0::{DeviceArena, DeviceBuffer, Event, ImmediateList, PinnedHostBuffer};

use crate::causal_target::{
    eval_cold_nvfp4_experts_f16, expert_quant_cpu_moe_fmt, DevSlice, ExpertByteLens, ExpertQuant,
    Nvfp4ColdExpertGroup, Nvfp4ColdExpertView, MAX_VERIFY_M,
};
use crate::flash_next::prep::moe_packs::MAX_ROUTED_EXPERTS_CAP;
use crate::policy::residency::{ExpertResidencyTracker, PreparedSwap, MAX_EXPERTS};
use crate::EngineError;

/// Maximum cold expert groups in a batched decode/verify step (`MAX_VERIFY_M * MAX_ROUTED_EXPERTS_CAP`).
const MAX_COLD_GROUPS: usize = MAX_VERIFY_M * MAX_ROUTED_EXPERTS_CAP;

#[derive(Clone, Copy, Default)]
struct ColdGroup {
    expert: usize,
    tokens: [usize; MAX_VERIFY_M],
    weights: [f32; MAX_VERIFY_M],
    len: usize,
}

/// A common supersequence of the rows' cold routes. At most one group
/// is needed per visit, and each group contains at most one visit per row.
pub(crate) struct ColdBatchRoutes {
    groups: [ColdGroup; MAX_COLD_GROUPS],
    order: [usize; MAX_COLD_GROUPS],
    count: usize,
    token: usize,
    next: usize,
    unique: u64,
    visits: u64,
}

impl ColdBatchRoutes {
    pub(crate) fn new() -> Self {
        Self {
            groups: [ColdGroup::default(); MAX_COLD_GROUPS],
            order: [0; MAX_COLD_GROUPS],
            count: 0,
            token: 0,
            next: 0,
            unique: 0,
            visits: 0,
        }
    }

    /// Receive row-major visits in their original router order.
    pub(crate) fn push(&mut self, token: usize, expert: usize, weight: f32) {
        if self.token != token {
            self.token = token;
            self.next = 0;
        }
        // Only reuse groups after this row's previous visit. Insert before
        // the untouched suffix so a new leading expert need not break reuse.
        let pending = &self.order[self.next..self.count];
        if let Some(offset) = pending
            .iter()
            .position(|&i| self.groups[i].expert == expert)
        {
            self.next += offset;
        } else {
            if !self.order[..self.next]
                .iter()
                .any(|&i| self.groups[i].expert == expert)
            {
                self.unique += 1;
            }
            self.groups[self.count].expert = expert;
            self.order.copy_within(self.next..self.count, self.next + 1);
            self.order[self.next] = self.count;
            self.count += 1;
        }
        let index = self.order[self.next];
        self.next += 1;
        let group = &mut self.groups[index];
        group.tokens[group.len] = token;
        group.weights[group.len] = weight;
        group.len += 1;
        self.visits += 1;
    }

    pub(crate) fn is_empty(&self) -> bool {
        self.count == 0
    }

    pub(crate) fn unique(&self) -> u64 {
        self.unique
    }

    pub(crate) fn visits(&self) -> u64 {
        self.visits
    }

    pub(crate) fn groups(&self) -> impl ExactSizeIterator<Item = (usize, &[usize], &[f32])> {
        self.order[..self.count].iter().map(|&i| {
            let g = &self.groups[i];
            (g.expert, &g.tokens[..g.len], &g.weights[..g.len])
        })
    }
}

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
    pub(crate) const fn as_swap_array(self) -> [DevSlice; 6] {
        [
            self.gu_qw, self.gu_sc, self.dn_qw, self.dn_sc, self.gu_gs, self.dn_gs,
        ]
    }
}

/// Marks a GPU-visible slot in an address table. Shared with `expert_plane` in ESIMD.
pub(crate) const INDIRECT_SLOT: i16 = 0x4000;

pub(crate) enum ExpertSwapPayload<'a> {
    Packed {
        raws: [&'a [u8]; 4],
        gu_gs: Option<[f32; 2]>,
        dn_gs: Option<f32>,
    },
    Exchange {
        cold: &'a mut PinnedHostBuffer,
        hot_slots: usize,
        lens: ExpertByteLens,
    },
}

/// Mutable staging + slot-table buffers shared by [`stage_and_copy_expert_swap`].
pub(crate) struct ExpertSwapBuffers<'a> {
    pub(crate) weight_arena: &'a mut DeviceArena,
    pub(crate) list: &'a mut ImmediateList,
    pub(crate) h_promo_stage: &'a mut PinnedHostBuffer,
    pub(crate) h_slot_table: &'a mut [i16],
    pub(crate) d_slot_table: &'a mut DeviceBuffer,
    pub(crate) ev_promo: &'a Event,
}

/// Byte offsets and lengths of the 6 staged expert slices inside `h_promo_stage`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct SwapStageLayout {
    pub(crate) offs: [usize; 6],
    pub(crate) lens: [usize; 6],
    pub(crate) used: usize,
}

/// Placement decision for staging the updated `d_slot_table` row inside `h_promo_stage`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum SlotRowStage {
    /// Append directly after the staged expert payload without synchronizing.
    Append(usize),
    /// Synchronize prior copies and wrap to offset `0` in `h_promo_stage`.
    WrapZero,
}

/// Packs `[gu_qw, gu_sc, dn_qw, dn_sc, optional gu_gs (8 B), optional dn_gs (4 B)]` sequentially into `stage`.
pub(crate) fn stage_expert_swap_payload(
    stage: &mut [u8],
    raws: [&[u8]; 4],
    gu_gs: Option<[f32; 2]>,
    dn_gs: Option<f32>,
) -> Result<SwapStageLayout, EngineError> {
    let gu_gs_bytes = gu_gs.map(|pair| {
        let mut out = [0u8; 8];
        out[..4].copy_from_slice(&pair[0].to_le_bytes());
        out[4..].copy_from_slice(&pair[1].to_le_bytes());
        out
    });
    let dn_gs_bytes = dn_gs.map(f32::to_le_bytes);
    let srcs: [&[u8]; 6] = [
        raws[0],
        raws[1],
        raws[2],
        raws[3],
        gu_gs_bytes.as_ref().map_or(&[], |b| &b[..]),
        dn_gs_bytes.as_ref().map_or(&[], |b| &b[..]),
    ];
    let total = srcs
        .iter()
        .try_fold(0usize, |acc, s| acc.checked_add(s.len()));
    let Some(total) = total else {
        return Err(EngineError::Runtime(
            "expert swap staging length overflow".into(),
        ));
    };
    if stage.len() < total {
        return Err(EngineError::Runtime(format!(
            "expert swap staging buffer too small: {} < {total}",
            stage.len()
        )));
    }
    let (mut offs, mut lens, mut used) = ([0usize; 6], [0usize; 6], 0usize);
    for (i, src) in srcs.iter().enumerate() {
        let len = src.len();
        offs[i] = used;
        lens[i] = len;
        if len > 0 {
            stage[used..used + len].copy_from_slice(src);
            used += len;
        }
    }
    Ok(SwapStageLayout { offs, lens, used })
}

/// Determines whether the updated slot-table row can append after `used` bytes or must wrap to offset `0`.
pub(crate) fn slot_row_stage_offset(
    stage_len: usize,
    used: usize,
    row_bytes: usize,
) -> Result<SlotRowStage, EngineError> {
    if stage_len < row_bytes {
        return Err(EngineError::Runtime(format!(
            "promo staging buffer smaller than slot table row: {stage_len} < {row_bytes}"
        )));
    }
    if used
        .checked_add(row_bytes)
        .is_some_and(|end| end <= stage_len)
    {
        Ok(SlotRowStage::Append(used))
    } else {
        Ok(SlotRowStage::WrapZero)
    }
}

/// Stages one promoted expert + optional NVFP4 global scales into `h_promo_stage`, copies them H2D
/// into `hot` at `dec.vram_slot`, updates `h_slot_table`, and copies the updated `d_slot_table` row
/// while resetting and signaling `ev_promo`.
pub(crate) fn stage_and_copy_expert_swap(
    swap: &PreparedSwap<'_>,
    hot: &HotExpertSlices,
    payload: ExpertSwapPayload<'_>,
    bufs: &mut ExpertSwapBuffers<'_>,
    first_copy_wait: &[&Event],
) -> Result<(), EngineError> {
    let dec = swap.decision();
    let slot = dec.vram_slot as usize;
    let mut scratch = [0; MAX_EXPERTS];
    let row = swap.slot_row(&mut scratch);
    let row_base = dec.layer_idx as usize * row.len();
    let row_end = row_base + row.len();
    let host_row = bufs
        .h_slot_table
        .get_mut(row_base..row_end)
        .ok_or_else(|| EngineError::Runtime("expert swap host slot table is too small".into()))?;
    if row_end * 2 > bufs.d_slot_table.len() {
        return Err(EngineError::Runtime(
            "expert swap device slot table is too small".into(),
        ));
    }
    let mut exchange = None;
    let layout = match payload {
        ExpertSwapPayload::Packed { raws, gu_gs, dn_gs } => stage_expert_swap_payload(
            bufs.h_promo_stage.as_bytes_mut(),
            raws,
            (hot.gu_gs.addr != 0).then_some(gu_gs).flatten(),
            (hot.dn_gs.addr != 0).then_some(dn_gs).flatten(),
        )?,
        ExpertSwapPayload::Exchange {
            cold,
            hot_slots,
            lens,
        } => {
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
    let row_data: &[u8] = bytemuck::cast_slice(row);
    let row_stage = slot_row_stage_offset(bufs.h_promo_stage.len(), layout.used, row_data.len())?;
    bufs.ev_promo.reset()?;
    let mut wait = first_copy_wait;
    // Snapshot the evicted planes before the in-order H2D and publish both slots together.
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
    for (i, dst) in hot.as_swap_array().into_iter().enumerate() {
        let len = layout.lens[i];
        if len > 0 {
            dst.offset_bytes(slot * len).copy_h2d(
                bufs.weight_arena,
                bufs.list,
                bufs.h_promo_stage,
                layout.offs[i],
                len,
                None,
                wait,
            )?;
            wait = &[];
        }
    }

    let row_off = match row_stage {
        SlotRowStage::Append(off) => off,
        SlotRowStage::WrapZero => {
            bufs.list.synchronize()?;
            0
        }
    };
    bufs.h_promo_stage.as_bytes_mut()[row_off..row_off + row_data.len()].copy_from_slice(row_data);
    bufs.list.copy_h2d_at(
        bufs.d_slot_table,
        row_base * 2,
        bufs.h_promo_stage,
        row_off,
        row_data.len(),
        Some(bufs.ev_promo),
        wait,
    )?;
    host_row.copy_from_slice(row);
    Ok(())
}

/// Geometry and quantization specification for CPU (`W3A16`/`W4A16`) or `NVFP4` cold-expert eval.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ColdMoeSpec {
    pub(crate) gu_quant: ExpertQuant,
    pub(crate) dn_quant: ExpertQuant,
    pub(crate) hidden: usize,
    pub(crate) inter: usize,
    pub(crate) swiglu_gate_cap: f32,
    pub(crate) swiglu_up_cap: f32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ColdExpertBackend {
    Cpu(MoeWeightFormat, MoeWeightFormat),
    Nvfp4,
}

impl ColdMoeSpec {
    /// Constructs a CPU-only (`W3A16`/`W4A16`) [`ColdMoeSpec`] from [`MoeWeightFormat`] pairs.
    #[must_use]
    pub(crate) const fn from_cpu_fmts(
        gu_fmt: MoeWeightFormat,
        dn_fmt: MoeWeightFormat,
        hidden: usize,
        inter: usize,
    ) -> Self {
        const fn to_quant(fmt: MoeWeightFormat) -> ExpertQuant {
            match fmt {
                MoeWeightFormat::W3A16G64 => ExpertQuant::W3A16G64,
                MoeWeightFormat::W4A16G128 => ExpertQuant::W4A16G128,
                MoeWeightFormat::W4A16G32Asym => ExpertQuant::W4A16G32Asym,
            }
        }
        Self {
            gu_quant: to_quant(gu_fmt),
            dn_quant: to_quant(dn_fmt),
            hidden,
            inter,
            swiglu_gate_cap: 0.0,
            swiglu_up_cap: 0.0,
        }
    }

    fn backend(self) -> Result<ColdExpertBackend, EngineError> {
        if self.gu_quant == ExpertQuant::Nvfp4G16 && self.dn_quant == ExpertQuant::Nvfp4G16 {
            Ok(ColdExpertBackend::Nvfp4)
        } else if let (Some(gf), Some(df)) = (
            expert_quant_cpu_moe_fmt(self.gu_quant),
            expert_quant_cpu_moe_fmt(self.dn_quant),
        ) {
            Ok(ColdExpertBackend::Cpu(gf, df))
        } else {
            Err(EngineError::Runtime(format!(
                "unsupported mixed NVFP4/non-NVFP4 CPU cold expert formats ({:?}, {:?})",
                self.gu_quant, self.dn_quant
            )))
        }
    }
}

/// Zero-copy cold expert view provider for CPU (`W3A16`/`W4A16`) and `NVFP4` evaluation.
pub(crate) trait ColdExpertSource<'a> {
    fn cpu_view(&self, eid: usize) -> Result<CpuExpertView<'a>, EngineError>;
    fn nvfp4_view(&self, eid: usize) -> Result<Nvfp4ColdExpertView<'a>, EngineError>;
}

/// Evaluates `M = 1` cold experts on CPU (`W3A16`/`W4A16`) or `NVFP4` into `y_u16`.
///
/// Uses stack-allocated view storage for `<= MAX_ROUTED_EXPERTS_CAP` experts (zero heap alloc).
pub(crate) fn eval_cold_experts_m1<'a, S: ColdExpertSource<'a>>(
    cpu_engine: &CpuMoeEngine,
    source: &S,
    spec: ColdMoeSpec,
    cold_eids: &[usize],
    cold_wts: &[f32],
    x_u16: &[u16],
    y_u16: &mut [u16],
) -> Result<(), EngineError> {
    if cold_eids.is_empty() {
        return Ok(());
    }
    match spec.backend()? {
        ColdExpertBackend::Cpu(gu_fmt, dn_fmt) => {
            if cold_eids.len() <= MAX_ROUTED_EXPERTS_CAP {
                let mut views = [EMPTY_BATCH_GROUP.expert; MAX_ROUTED_EXPERTS_CAP];
                for (dst, &eid) in views.iter_mut().zip(cold_eids) {
                    *dst = source.cpu_view(eid)?;
                }
                cpu_engine.eval_cold_experts_f16(
                    gu_fmt,
                    dn_fmt,
                    x_u16,
                    &views[..cold_eids.len()],
                    cold_wts,
                    spec.hidden,
                    spec.inter,
                    y_u16,
                )?;
            } else {
                let mut views = Vec::with_capacity(cold_eids.len());
                for &eid in cold_eids {
                    views.push(source.cpu_view(eid)?);
                }
                cpu_engine.eval_cold_experts_f16(
                    gu_fmt,
                    dn_fmt,
                    x_u16,
                    &views,
                    cold_wts,
                    spec.hidden,
                    spec.inter,
                    y_u16,
                )?;
            }
            Ok(())
        }
        ColdExpertBackend::Nvfp4 => {
            let tok0 = [0usize; 1];
            let mut groups = Vec::with_capacity(cold_eids.len());
            for (i, &eid) in cold_eids.iter().enumerate() {
                groups.push(Nvfp4ColdExpertGroup {
                    expert: source.nvfp4_view(eid)?,
                    token_indices: &tok0,
                    route_weights: &cold_wts[i..=i],
                });
            }
            eval_cold_nvfp4_experts_f16(
                x_u16,
                1,
                &groups,
                spec.hidden,
                spec.inter,
                spec.swiglu_gate_cap,
                spec.swiglu_up_cap,
                y_u16,
            )
        }
    }
}

#[inline]
fn make_cpu_batch_group<'a>(
    expert: CpuExpertView<'a>,
    toks: &[usize],
    wts: &[f32],
) -> CpuExpertBatchGroup<'a> {
    let cnt = toks.len();
    let (mut token_indices, mut route_weights) = ([0usize; 8], [0.0f32; 8]);
    token_indices[..cnt].copy_from_slice(toks);
    route_weights[..cnt].copy_from_slice(wts);
    CpuExpertBatchGroup {
        expert,
        num_tokens: cnt,
        token_indices,
        route_weights,
    }
}

#[expect(
    clippy::too_many_arguments,
    reason = "stack-tiered helper avoids heap allocation on batched CPU MoE hot paths"
)]
fn eval_cold_cpu_batch_cap<'a, const CAP: usize, S>(
    cpu_engine: &CpuMoeEngine,
    source: &S,
    gu_fmt: MoeWeightFormat,
    dn_fmt: MoeWeightFormat,
    spec: ColdMoeSpec,
    m: usize,
    routes: impl ExactSizeIterator<Item = (usize, &'a [usize], &'a [f32])>,
    x_u16: &[u16],
    y_u16: &mut [u16],
) -> Result<(), EngineError>
where
    S: ColdExpertSource<'a>,
{
    let mut groups = [EMPTY_BATCH_GROUP; CAP];
    let num_groups = routes.len();
    for (dst, (eid, toks, wts)) in groups[..num_groups].iter_mut().zip(routes) {
        *dst = make_cpu_batch_group(source.cpu_view(eid)?, toks, wts);
    }
    cpu_engine.eval_cold_experts_batch_f16(
        gu_fmt,
        dn_fmt,
        x_u16,
        m,
        &groups[..num_groups],
        spec.hidden,
        spec.inter,
        y_u16,
    )?;
    Ok(())
}

/// Evaluates `M = 2..=8` batched cold experts on CPU (`W3A16`/`W4A16`) or `NVFP4` into `y_u16`.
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
        ColdExpertBackend::Cpu(gu_fmt, dn_fmt) => {
            let run = match routes.len() {
                0..=24 => eval_cold_cpu_batch_cap::<24, _>,
                25..=64 => eval_cold_cpu_batch_cap::<64, _>,
                _ => eval_cold_cpu_batch_cap::<MAX_COLD_GROUPS, _>,
            };
            run(
                cpu_engine, source, gu_fmt, dn_fmt, spec, m, routes, x_u16, y_u16,
            )
        }
        ColdExpertBackend::Nvfp4 => {
            let mut groups = Vec::with_capacity(routes.len());
            for (eid, token_indices, route_weights) in routes {
                groups.push(Nvfp4ColdExpertGroup {
                    expert: source.nvfp4_view(eid)?,
                    token_indices,
                    route_weights,
                });
            }
            eval_cold_nvfp4_experts_f16(
                x_u16,
                m,
                &groups,
                spec.hidden,
                spec.inter,
                spec.swiglu_gate_cap,
                spec.swiglu_up_cap,
                y_u16,
            )
        }
    }
}

/// Prepared CPU (`W3A16`/`W4A16`) or `NVFP4` cold-expert groups for prefill (`M > 8`).
///
/// Separates view construction from evaluation so `flash_next/prefill/waves.rs` can build
/// views before spawning a scoped CPU thread overlapped with 2-bank PCIe GPU waves.
pub(crate) enum PreparedColdPrefill<'a> {
    Empty,
    Nvfp4(Vec<Nvfp4ColdExpertGroup<'a>>),
    Cpu(
        MoeWeightFormat,
        MoeWeightFormat,
        Vec<CpuExpertPrefillGroup<'a>>,
    ),
}

impl<'a> PreparedColdPrefill<'a> {
    /// Builds prefill cold-expert groups from `(expert_id, token_indices, route_weights)` tuples.
    pub(crate) fn build<S, I>(source: &S, spec: ColdMoeSpec, groups: I) -> Result<Self, EngineError>
    where
        S: ColdExpertSource<'a>,
        I: IntoIterator<Item = (usize, &'a [usize], &'a [f32])>,
    {
        let mut iter = groups.into_iter().peekable();
        if iter.peek().is_none() {
            return Ok(Self::Empty);
        }
        match spec.backend()? {
            ColdExpertBackend::Nvfp4 => {
                let (_, hi) = iter.size_hint();
                let mut out = Vec::with_capacity(hi.unwrap_or(0));
                for (eid, token_indices, route_weights) in iter {
                    out.push(Nvfp4ColdExpertGroup {
                        expert: source.nvfp4_view(eid)?,
                        token_indices,
                        route_weights,
                    });
                }
                Ok(Self::Nvfp4(out))
            }
            ColdExpertBackend::Cpu(gu_fmt, dn_fmt) => {
                let (_, hi) = iter.size_hint();
                let mut out = Vec::with_capacity(hi.unwrap_or(0));
                for (eid, token_indices, route_weights) in iter {
                    out.push(CpuExpertPrefillGroup {
                        expert: source.cpu_view(eid)?,
                        token_indices,
                        route_weights,
                    });
                }
                Ok(Self::Cpu(gu_fmt, dn_fmt, out))
            }
        }
    }

    #[inline]
    #[must_use]
    pub(crate) const fn is_empty(&self) -> bool {
        matches!(self, Self::Empty)
    }

    /// Evaluates the prepared prefill groups into `y_u16`.
    pub(crate) fn eval(
        &self,
        cpu_engine: &CpuMoeEngine,
        spec: ColdMoeSpec,
        m: usize,
        x_u16: &[u16],
        y_u16: &mut [u16],
    ) -> Result<(), EngineError> {
        match self {
            Self::Empty => Ok(()),
            Self::Nvfp4(g) => eval_cold_nvfp4_experts_f16(
                x_u16,
                m,
                g,
                spec.hidden,
                spec.inter,
                spec.swiglu_gate_cap,
                spec.swiglu_up_cap,
                y_u16,
            ),
            Self::Cpu(gf, df, g) => Ok(cpu_engine.eval_cold_experts_prefill_f16(
                *gf,
                *df,
                x_u16,
                m,
                g,
                spec.hidden,
                spec.inter,
                y_u16,
            )?),
        }
    }
}

/// Stack-allocated hot/cold partition of a single token's routed expert assignments.
///
/// Shared across `flash_next`, `HybridMoeExec`, and `NemoChonkTarget` so every MoE runner applies
/// identical slot lookup, bounds checking, and hot/cold splitting semantics.
#[derive(Debug, Clone, Copy)]
pub(crate) struct M1RouteSplit {
    hot_slots: [i32; MAX_ROUTED_EXPERTS_CAP],
    hot_wts: [f32; MAX_ROUTED_EXPERTS_CAP],
    hot_cnt: usize,
    cold_eids: [usize; MAX_ROUTED_EXPERTS_CAP],
    cold_wts: [f32; MAX_ROUTED_EXPERTS_CAP],
    cold_cnt: usize,
}

impl M1RouteSplit {
    #[inline]
    #[must_use]
    pub(crate) fn hot_slots(&self) -> &[i32] {
        &self.hot_slots[..self.hot_cnt]
    }

    #[inline]
    #[must_use]
    pub(crate) fn hot_wts(&self) -> &[f32] {
        &self.hot_wts[..self.hot_cnt]
    }

    #[inline]
    #[must_use]
    pub(crate) const fn hot_count(&self) -> usize {
        self.hot_cnt
    }

    #[inline]
    #[must_use]
    pub(crate) fn cold_eids(&self) -> &[usize] {
        &self.cold_eids[..self.cold_cnt]
    }

    #[inline]
    #[must_use]
    pub(crate) fn cold_wts(&self) -> &[f32] {
        &self.cold_wts[..self.cold_cnt]
    }

    #[inline]
    #[must_use]
    pub(crate) const fn cold_count(&self) -> usize {
        self.cold_cnt
    }
}

/// Partitions a single token's `(ids, wts)` into GPU-hot slot assignments and CPU-cold expert IDs.
///
/// When `strict_bounds` is `true`, an expert ID `>= num_experts` returns an error; otherwise
/// out-of-range and negative sentinel IDs are skipped.
pub(crate) fn partition_m1_routes(
    residency: &ExpertResidencyTracker,
    layer: usize,
    num_experts: usize,
    has_hot_pool: bool,
    ids: &[i32],
    wts: &[f32],
    strict_bounds: bool,
) -> Result<M1RouteSplit, EngineError> {
    let mut split = M1RouteSplit {
        hot_slots: [0; MAX_ROUTED_EXPERTS_CAP],
        hot_wts: [0.0; MAX_ROUTED_EXPERTS_CAP],
        hot_cnt: 0,
        cold_eids: [0; MAX_ROUTED_EXPERTS_CAP],
        cold_wts: [0.0; MAX_ROUTED_EXPERTS_CAP],
        cold_cnt: 0,
    };
    let n = ids.len().min(wts.len()).min(MAX_ROUTED_EXPERTS_CAP);
    for (&eid, &wt) in ids[..n].iter().zip(&wts[..n]) {
        if eid < 0 {
            continue;
        }
        if (eid as usize) >= num_experts {
            if strict_bounds {
                return Err(EngineError::Runtime(format!(
                    "router returned out-of-range expert id {eid} (num_e={num_experts}) at layer={layer} k_eff={n} ids={:?} wts={:?}",
                    &ids[..n],
                    &wts[..n]
                )));
            }
            continue;
        }
        let slot = if has_hot_pool {
            residency.slot_of(layer as u32, eid as u32)?
        } else {
            -1
        };
        if slot >= 0 {
            split.hot_slots[split.hot_cnt] = i32::from(slot);
            split.hot_wts[split.hot_cnt] = wt;
            split.hot_cnt += 1;
        } else {
            split.cold_eids[split.cold_cnt] = eid as usize;
            split.cold_wts[split.cold_cnt] = wt;
            split.cold_cnt += 1;
        }
    }
    Ok(split)
}

/// Bitset tracker for counting distinct GPU-hot expert IDs across a batched (`M=2..=8`) decode step.
pub(crate) struct HotExpertBitset {
    stack: [u64; 8],
    heap: Vec<u64>,
    unique: u64,
}

impl HotExpertBitset {
    pub(crate) fn new(num_experts: usize) -> Self {
        Self {
            stack: [0u64; 8],
            heap: if num_experts > 512 {
                vec![0u64; num_experts.div_ceil(64)]
            } else {
                Vec::new()
            },
            unique: 0,
        }
    }

    #[inline]
    pub(crate) fn mark(&mut self, eid: usize) {
        let bits: &mut [u64] = if self.heap.is_empty() {
            &mut self.stack
        } else {
            &mut self.heap
        };
        let mask = 1u64 << (eid & 63);
        if let Some(word) = bits.get_mut(eid >> 6) {
            if (*word & mask) == 0 {
                *word |= mask;
                self.unique += 1;
            }
        }
    }

    #[inline]
    #[must_use]
    pub(crate) const fn unique(&self) -> u64 {
        self.unique
    }
}

/// Pushes one token's routes into `cold` (for cold experts) or `hot_seen` (for hot experts).
#[expect(
    clippy::too_many_arguments,
    reason = "shared cross-module MoE route partition helper called from models/hybrid_moe_exec"
)]
pub(crate) fn push_batch_row_routes(
    residency: &ExpertResidencyTracker,
    layer: usize,
    num_experts: usize,
    token_idx: usize,
    ids: &[i32],
    wts: &[f32],
    cold: &mut ColdBatchRoutes,
    hot_seen: Option<&mut HotExpertBitset>,
) -> Result<(), EngineError> {
    let mut hot_seen = hot_seen;
    for (&eid, &wt) in ids.iter().zip(wts.iter()) {
        if eid < 0 || (eid as usize) >= num_experts {
            continue;
        }
        let eu = eid as usize;
        if residency.slot_of(layer as u32, eid as u32)? < 0 {
            cold.push(token_idx, eu, wt);
        } else if let Some(hs) = hot_seen.as_deref_mut() {
            hs.mark(eu);
        }
    }
    Ok(())
}

/// Dense grouped-expert CSR metadata ready to upload for multi-token (`M >= 2`) GPU MoE kernels.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct GroupedHotCsr {
    pub(crate) slots: Vec<i32>,
    pub(crate) cnts: Vec<i32>,
    pub(crate) tids: Vec<i32>,
    pub(crate) pids: Vec<i32>,
    pub(crate) wts: Vec<f32>,
    pub(crate) tok_cnt: Vec<i32>,
    pub(crate) tok_pair_ids: Vec<i32>,
}

/// Partitioned multi-token (`M >= 2`) MoE routes split into GPU-hot CSR metadata and CPU-cold
/// expert groups.
pub(crate) struct GroupedMoeRoutes {
    pub(crate) hot_csr: Option<GroupedHotCsr>,
    pub(crate) cold_by_eid: BTreeMap<usize, (Vec<usize>, Vec<f32>)>,
}

impl GroupedMoeRoutes {
    /// Partitions `m * top_k` row-major `(ids_all, wts_all)` into deterministic hot-slot CSR
    /// tables (stride `m`) and cold-expert `(token_indices, route_weights)` groups.
    pub(crate) fn partition(
        residency: &ExpertResidencyTracker,
        layer: usize,
        has_hot_pool: bool,
        m: usize,
        top_k: usize,
        ids_all: &[i32],
        wts_all: &[f32],
    ) -> Self {
        let mut hot_by_slot: BTreeMap<i32, Vec<(i32, f32)>> = BTreeMap::new();
        let mut cold_by_eid: BTreeMap<usize, (Vec<usize>, Vec<f32>)> = BTreeMap::new();
        for tok in 0..m {
            for k in 0..top_k {
                let idx = tok * top_k + k;
                let eid = ids_all[idx];
                let wt = wts_all[idx];
                if eid < 0 {
                    continue;
                }
                let slot = if has_hot_pool {
                    residency.slot_of(layer as u32, eid as u32).unwrap_or(-1)
                } else {
                    -1
                };
                if slot >= 0 {
                    hot_by_slot
                        .entry(i32::from(slot))
                        .or_default()
                        .push((tok as i32, wt));
                } else {
                    let entry = cold_by_eid.entry(eid as usize).or_default();
                    entry.0.push(tok);
                    entry.1.push(wt);
                }
            }
        }
        let hot_csr = (!hot_by_slot.is_empty()).then(|| {
            let num_groups = hot_by_slot.len();
            let stride = m;
            let mut slots = vec![0i32; num_groups];
            let mut cnts = vec![0i32; num_groups];
            let mut tids = vec![0i32; num_groups * stride];
            let mut pids = vec![0i32; num_groups * stride];
            let mut wts = vec![0.0f32; num_groups * stride];
            let mut tok_cnt = vec![0i32; m];
            let mut tok_pair_ids = vec![0i32; m * top_k];
            let mut pair_cursor = 0i32;

            for (g, (&slot, pairs)) in hot_by_slot.iter().enumerate() {
                slots[g] = slot;
                cnts[g] = pairs.len() as i32;
                for (j, &(tok, wt)) in pairs.iter().enumerate() {
                    let pid = pair_cursor;
                    pair_cursor += 1;
                    tids[g * stride + j] = tok;
                    pids[g * stride + j] = pid;
                    wts[g * stride + j] = wt;
                    let tu = tok as usize;
                    let c = tok_cnt[tu] as usize;
                    tok_pair_ids[tu * top_k + c] = pid;
                    tok_cnt[tu] += 1;
                }
            }
            GroupedHotCsr {
                slots,
                cnts,
                tids,
                pids,
                wts,
                tok_cnt,
                tok_pair_ids,
            }
        });
        Self {
            hot_csr,
            cold_by_eid,
        }
    }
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

/// Evaluates prefill (`M > 8`) cold experts on CPU (`W3A16`/`W4A16`) or `NVFP4` into `y_u16`.
pub(crate) fn eval_cold_experts_prefill<'a, S, I>(
    cpu_engine: &CpuMoeEngine,
    source: &S,
    spec: ColdMoeSpec,
    m: usize,
    groups: I,
    x_u16: &[u16],
    y_u16: &mut [u16],
) -> Result<(), EngineError>
where
    S: ColdExpertSource<'a>,
    I: IntoIterator<Item = (usize, &'a [usize], &'a [f32])>,
{
    let prepared = PreparedColdPrefill::build(source, spec, groups)?;
    prepared.eval(cpu_engine, spec, m, x_u16, y_u16)
}

#[cfg(test)]
mod tests {
    use super::{
        eval_cold_experts_batch, slot_row_stage_offset, stage_expert_swap_payload, ColdBatchRoutes,
        ColdExpertBackend, ColdMoeSpec, SlotRowStage, SwapStageLayout, EMPTY_BATCH_GROUP,
        MAX_COLD_GROUPS,
    };
    use crate::causal_target::{ExpertByteLens, ExpertQuant};
    use crate::flash_next::model_types::{HostColdLayerSource, HostLayerColdExperts};
    use xedeek_cpu_moe::{CpuMoeEngine, CpuMoeIsa, MoeWeightFormat};

    #[test]
    fn cold_batch_preserves_route_order_for_every_row() {
        let mut routes = ColdBatchRoutes::new();
        routes.push(0, 5, 0.6);
        routes.push(0, 7, 0.4);
        routes.push(1, 3, 0.5);
        routes.push(1, 5, 0.3);
        routes.push(1, 7, 0.2);
        routes.push(2, 7, 0.9);
        routes.push(2, 5, 0.1);

        assert_eq!((routes.unique(), routes.visits()), (3, 7));
        let groups: Vec<_> = routes.groups().collect();
        assert_eq!(
            groups,
            [
                (3, &[1][..], &[0.5][..]),
                (5, &[0, 1][..], &[0.6, 0.3][..]),
                (7, &[0, 1, 2][..], &[0.4, 0.2, 0.9][..]),
                (5, &[2][..], &[0.1][..]),
            ]
        );
    }

    #[test]
    fn last_of_128_cold_groups_contributes_to_the_last_token() {
        let engine = CpuMoeEngine::with_isa(1, CpuMoeIsa::Scalar);
        let q = ExpertQuant::W4A16G128;
        let lens = ExpertByteLens::compute(q, q, 128, 128);
        let fmt = MoeWeightFormat::W4A16G128;
        let spec = ColdMoeSpec::from_cpu_fmts(fmt, fmt, 128, 128);
        // Gate/up project ones to one. Only expert 127 has a nonzero down projection.
        let mut down = vec![0x8888_8888; 128 * 2048];
        down[127 * 2048..].fill(0x9999_9999);
        let host = HostLayerColdExperts::from_heap(
            vec![0x9999_9999; 128 * 4096],
            vec![0x2000; 128 * 256],
            vec![],
            down,
            vec![0x2000; 128 * 128],
            vec![],
        );
        let source = HostColdLayerSource::new(&host, lens, &[], &[]);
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
        let layout = stage_expert_swap_payload(&mut stage, raws, Some(gu_gs), Some(dn_gs)).unwrap();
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
        assert!(stage_expert_swap_payload(&mut stage, raws, Some([1.0, 2.0]), None).is_err());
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

        let cpu = ColdMoeSpec::from_cpu_fmts(
            MoeWeightFormat::W3A16G64,
            MoeWeightFormat::W4A16G128,
            2560,
            640,
        );
        assert_eq!(
            cpu.backend().unwrap(),
            ColdExpertBackend::Cpu(MoeWeightFormat::W3A16G64, MoeWeightFormat::W4A16G128)
        );

        let nvfp4 = ColdMoeSpec {
            gu_quant: ExpertQuant::Nvfp4G16,
            dn_quant: ExpertQuant::Nvfp4G16,
            hidden: 2560,
            inter: 640,
            swiglu_gate_cap: 7.0,
            swiglu_up_cap: 7.0,
        };
        assert_eq!(nvfp4.backend().unwrap(), ColdExpertBackend::Nvfp4);

        let mixed = ColdMoeSpec {
            gu_quant: ExpertQuant::Nvfp4G16,
            dn_quant: ExpertQuant::W4A16G128,
            hidden: 2560,
            inter: 640,
            swiglu_gate_cap: 0.0,
            swiglu_up_cap: 0.0,
        };
        assert!(mixed.backend().is_err());
    }

    #[test]
    fn unified_route_partitioning_and_slot_table_cover_m1_batch_and_grouped() {
        use super::{
            partition_m1_routes, populate_slot_table, push_batch_row_routes, GroupedMoeRoutes,
            HotExpertBitset,
        };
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

        // Slot table matches tracker across all layers.
        let table = populate_slot_table(&tracker, 2, 6).unwrap();
        assert_eq!(table, [-1, 0, -1, -1, 1, -1, -1, -1, 0, -1, -1, 1]);

        // M=1 partition splits hot slots and cold expert IDs cleanly, skipping negative sentinels.
        let split = partition_m1_routes(
            &tracker,
            0,
            6,
            true,
            &[4, 2, -1, 1],
            &[0.4, 0.3, 0.1, 0.2],
            true,
        )
        .unwrap();
        assert_eq!(split.hot_slots(), &[1, 0]);
        assert_eq!(split.hot_wts(), &[0.4, 0.2]);
        assert_eq!(split.cold_eids(), &[2]);
        assert_eq!(split.cold_wts(), &[0.3]);

        // Strict bounds check rejects out-of-range expert ID.
        assert!(partition_m1_routes(&tracker, 0, 6, true, &[6], &[1.0], true).is_err());

        // Batched row collector counts unique hot experts and groups cold routes.
        let mut cold = ColdBatchRoutes::new();
        let mut hot_seen = HotExpertBitset::new(6);
        push_batch_row_routes(
            &tracker,
            0,
            6,
            0,
            &[1, 3],
            &[0.6, 0.4],
            &mut cold,
            Some(&mut hot_seen),
        )
        .unwrap();
        push_batch_row_routes(
            &tracker,
            0,
            6,
            1,
            &[1, 4, 3],
            &[0.5, 0.3, 0.2],
            &mut cold,
            Some(&mut hot_seen),
        )
        .unwrap();
        assert_eq!(hot_seen.unique(), 2);
        assert_eq!((cold.unique(), cold.visits()), (1, 2));

        // Grouped M>=2 partition builds sorted CSR tables and cold groups.
        let grouped = GroupedMoeRoutes::partition(
            &tracker,
            0,
            true,
            2,
            2,
            &[4, 2, 1, 4],
            &[0.6, 0.4, 0.7, 0.3],
        );
        let csr = grouped.hot_csr.expect("hot CSR present");
        assert_eq!(csr.slots, [0, 1]);
        assert_eq!(csr.cnts, [1, 2]);
        assert_eq!(csr.tids, [1, 0, 0, 1]);
        assert_eq!(csr.pids, [0, 0, 1, 2]);
        assert_eq!(csr.tok_cnt, [1, 2]);
        assert_eq!(csr.tok_pair_ids, [1, 0, 0, 2]);
        assert_eq!(grouped.cold_by_eid.get(&2), Some(&(vec![0], vec![0.4])));
    }
}
