//! Pure, side-effect-free intra-layer MoE step planner (`plan_moe_step -> MoeStepPlan`).
//!
//! Separates routing partitioning, GPU-hot CSR grouping, CPU-cold work item construction,
//! 2-bank PCIe cold-streaming wave scheduling (`HeterogeneousMakespanPlanner`), and TinyLFU
//! BCS swap selection from GPU/CPU queue submission in [`super::MoeExecutor`] and [`super::waves`].

use std::collections::BTreeMap;

use crate::causal_target::MAX_VERIFY_M;
use crate::policy::{
    BranchReadyUs, CostCurve, DeviceTopologyProfile, ExpertResidencyTracker, ExpertStorage,
    ExpertWork, HeterogeneousMakespanPlanner, Placement, SwapDecision,
};
use crate::EngineError;

use super::packs::{
    MoeMetaMut, MAX_ROUTED_EXPERTS_CAP, PREFILL_CHUNK_M, PREFILL_META_GROUP_STRIDE,
    PREFILL_META_MAX_GROUPS, SIZEOF_PREFILL_MOE_META,
};

/// Maximum cold expert groups in a batched decode/verify step (`MAX_VERIFY_M * MAX_ROUTED_EXPERTS_CAP`).
pub(super) const MAX_COLD_GROUPS: usize = MAX_VERIFY_M * MAX_ROUTED_EXPERTS_CAP;
const EPLB_REBALANCE_INTERVAL: u64 = 6;
const EPLB_COOLDOWN_STEPS: u64 = 16;
const EPLB_HYSTERESIS_RATIO: f32 = 1.5;
const EPLB_MIN_FREQ_MARGIN: u32 = 5;
pub(super) const EPLB_DEFAULT_MAX_SWAPS: usize = 2;

/// Routing decisions for one intra-layer MoE step (`M = 1` decode, `2..=8` verify, or prefill chunk).
#[derive(Debug, Clone, Copy)]
pub(crate) struct MoeRoutes<'a> {
    /// Number of tokens `M` in this step.
    pub(crate) m: usize,
    /// Stride (nominal `top_k`) between consecutive token rows in `ids` and `wts`.
    pub(crate) top_k: usize,
    /// Row-major routed expert IDs (`[m * top_k]`; negative entries are skipped).
    pub(crate) ids: &'a [i32],
    /// Row-major routing weights (`[m * top_k]`).
    pub(crate) wts: &'a [f32],
    /// Optional per-token effective expert counts (`[m]`; `None` uses `top_k` for every token).
    pub(crate) k_eff: Option<&'a [i32]>,
}

impl<'a> MoeRoutes<'a> {
    #[inline]
    #[must_use]
    pub(crate) const fn new(
        m: usize,
        top_k: usize,
        ids: &'a [i32],
        wts: &'a [f32],
        k_eff: Option<&'a [i32]>,
    ) -> Self {
        Self {
            m,
            top_k,
            ids,
            wts,
            k_eff,
        }
    }
}

/// Read-only point-in-time snapshot of one MoE layer's VRAM residency and TinyLFU scores.
#[derive(Debug, Clone, Copy)]
pub(crate) struct ResidencySnapshot<'a> {
    /// Target MoE layer index.
    pub(crate) layer: usize,
    /// Total routed experts in this layer.
    pub(crate) num_experts: usize,
    /// Hot VRAM slot capacity (`0` disables hot GPU execution and swaps).
    pub(crate) hot_capacity: usize,
    /// VRAM slot index per expert (`>= 0` hot in VRAM, `< 0` cold in DDR5).
    /// Empty slice means no hot pool (all routed experts are cold).
    pub(crate) slots: &'a [i16],
    /// TinyLFU frequency score per expert (`[num_experts]`). Empty disables swap selection.
    pub(crate) freqs: &'a [u16],
    /// Optional per-expert swap eligibility mask (`true` = eligible, `false` = cooled-down/in-flight).
    /// Empty means every expert is eligible.
    pub(crate) eligible: &'a [bool],
    /// Optional per-expert non-streamable mask (`true` = CPU-only novice, never queued for PCIe waves).
    pub(crate) non_streamable: &'a [bool],
    /// Multiplicative TinyLFU hysteresis ratio (`>= 1.0`, default `1.5`).
    pub(crate) hysteresis_ratio: f32,
    /// Additive TinyLFU minimum frequency margin (default `5`).
    pub(crate) min_freq_margin: u32,
}

impl<'a> ResidencySnapshot<'a> {
    /// Creates a residency snapshot with default TinyLFU thresholds (`1.5x + 5`) and empty scores.
    #[inline]
    #[must_use]
    pub(crate) const fn new(
        layer: usize,
        num_experts: usize,
        hot_capacity: usize,
        slots: &'a [i16],
    ) -> Self {
        Self {
            layer,
            num_experts,
            hot_capacity,
            slots,
            freqs: &[],
            eligible: &[],
            non_streamable: &[],
            hysteresis_ratio: 1.5,
            min_freq_margin: 5,
        }
    }

    /// Attaches TinyLFU frequency scores, eligibility mask, and hysteresis thresholds.
    #[inline]
    #[must_use]
    pub(crate) const fn with_tinylfu(
        mut self,
        freqs: &'a [u16],
        eligible: &'a [bool],
        hysteresis_ratio: f32,
        min_freq_margin: u32,
    ) -> Self {
        self.freqs = freqs;
        self.eligible = eligible;
        self.hysteresis_ratio = hysteresis_ratio;
        self.min_freq_margin = min_freq_margin;
        self
    }

    /// Attaches a per-expert non-streamable mask (e.g. MoNE novices pinned to CPU).
    #[inline]
    #[must_use]
    pub(crate) const fn with_non_streamable(mut self, non_streamable: &'a [bool]) -> Self {
        self.non_streamable = non_streamable;
        self
    }

    /// Returns the physical VRAM slot for `eid`, or `-1` if cold or when `hot_capacity == 0`.
    #[inline]
    #[must_use]
    pub(crate) fn slot_of(&self, eid: usize) -> i16 {
        if self.hot_capacity == 0 {
            return -1;
        }
        self.slots.get(eid).copied().unwrap_or(-1)
    }

    #[inline]
    fn is_eligible(&self, eid: usize) -> bool {
        self.eligible.is_empty() || self.eligible.get(eid).copied().unwrap_or(false)
    }
}

/// Per-layer EPLB rebalance pacing, cooldown tracking, and reusable [`ResidencySnapshot`] buffers.
pub(super) struct EplbPacing {
    num_experts: usize,
    step_count: Vec<u64>,
    last_rebalance_step: Vec<u64>,
    cooldown_until: Vec<u64>,
    slots_buf: Vec<i16>,
    freqs_buf: Vec<u16>,
    eligible_buf: Vec<bool>,
}

impl EplbPacing {
    pub(super) fn new(num_layers: usize, num_experts: usize) -> Self {
        let nl = num_layers.max(1);
        Self {
            num_experts,
            step_count: vec![0; nl],
            last_rebalance_step: vec![0; nl],
            cooldown_until: vec![0; nl * num_experts],
            slots_buf: vec![-1; num_experts],
            freqs_buf: vec![0; num_experts],
            eligible_buf: vec![true; num_experts],
        }
    }

    pub(super) fn record_decode_step(&mut self, layer: usize) {
        if let Some(c) = self.step_count.get_mut(layer) {
            *c += 1;
        }
    }

    pub(super) fn mark_rebalanced(&mut self, layer: usize) {
        if let (Some(&step), Some(last)) = (
            self.step_count.get(layer),
            self.last_rebalance_step.get_mut(layer),
        ) {
            *last = step;
        }
    }

    pub(super) fn record_swap(&mut self, dec: SwapDecision) {
        let l = dec.layer_idx as usize;
        let Some(&step) = self.step_count.get(l) else {
            return;
        };
        let until = step + EPLB_COOLDOWN_STEPS;
        let base = l * self.num_experts;
        for eid in [dec.promote_expert as usize, dec.evict_expert as usize] {
            if let Some(cd) = self.cooldown_until.get_mut(base + eid) {
                *cd = until;
            }
        }
    }

    pub(super) fn take_swap_budget(
        &mut self,
        layer: usize,
        enable_eplb: bool,
        max_swaps: usize,
    ) -> usize {
        if !enable_eplb || max_swaps == 0 {
            return 0;
        }
        let Some(&step) = self.step_count.get(layer) else {
            return 0;
        };
        if step.saturating_sub(self.last_rebalance_step[layer]) < EPLB_REBALANCE_INTERVAL {
            return 0;
        }
        self.last_rebalance_step[layer] = step;
        max_swaps
    }

    pub(super) fn snapshot<'a>(
        &'a mut self,
        residency: &'a ExpertResidencyTracker,
        layer: usize,
        hot_cap: usize,
        has_hot_pool: bool,
        pending: Option<SwapDecision>,
        include_tinylfu: bool,
    ) -> Result<ResidencySnapshot<'a>, EngineError> {
        let ne = self.num_experts;
        let eff_cap = if has_hot_pool { hot_cap } else { 0 };
        if eff_cap > 0 {
            for (e, dst) in self.slots_buf.iter_mut().enumerate().take(ne) {
                *dst = residency.slot_of(layer as u32, e as u32)?;
            }
        }
        let slots: &[i16] = if eff_cap > 0 {
            &self.slots_buf[..ne]
        } else {
            &[]
        };
        let (freqs, eligible): (&[u16], &[bool]) = if include_tinylfu && eff_cap > 0 && eff_cap < ne
        {
            let step = self.step_count.get(layer).copied().unwrap_or(0);
            let base = layer * ne;
            let pend = pending.filter(|p| p.layer_idx as usize == layer);
            for e in 0..ne {
                self.freqs_buf[e] = residency.freq(layer as u32, e as u32)?;
                let cooled = step >= self.cooldown_until.get(base + e).copied().unwrap_or(0);
                let in_flight = pend.is_some_and(|p| {
                    e == p.promote_expert as usize
                        || e == p.evict_expert as usize
                        || (self.slots_buf[e] >= 0 && self.slots_buf[e] == p.vram_slot)
                });
                self.eligible_buf[e] =
                    cooled && !in_flight && !residency.is_non_promotable(layer as u32, e);
            }
            (&self.freqs_buf[..ne], &self.eligible_buf[..ne])
        } else {
            (&[], &[])
        };
        Ok(ResidencySnapshot::new(layer, ne, eff_cap, slots)
            .with_tinylfu(freqs, eligible, EPLB_HYSTERESIS_RATIO, EPLB_MIN_FREQ_MARGIN)
            .with_non_streamable(residency.non_promotable_slice(layer as u32)))
    }

    #[expect(
        clippy::too_many_arguments,
        reason = "disjoint-borrow helper combining EPLB pacing, snapshot fill, and plan_moe_step"
    )]
    pub(super) fn plan_step(
        &mut self,
        residency: &ExpertResidencyTracker,
        pending: Option<SwapDecision>,
        routes: MoeRoutes<'_>,
        layer: usize,
        (hot_cap, has_hot_pool): (usize, bool),
        (want_eplb, max_swaps): (bool, usize),
        cfg: MoeStepConfig,
    ) -> Result<MoeStepPlan, EngineError> {
        let swap_budget = self.take_swap_budget(layer, want_eplb, max_swaps);
        let snapshot = self.snapshot(
            residency,
            layer,
            hot_cap,
            has_hot_pool,
            pending,
            swap_budget > 0,
        )?;
        plan_moe_step(routes, snapshot, swap_budget, cfg)
    }
}

/// Hot-group packing strategy for a planned MoE step.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum HotPlanMode {
    /// GPU already built hot metadata on-device (or host skips building hot CSR);
    /// still tracks distinct hot/cold routing counts for telemetry.
    DeviceBuilt,
    /// Single-token (`M = 1`) hot slot/weight lists for `dispatch_m1_moe_pair`.
    SingleToken,
    /// Dense grouped hot CSR with stride `m` (`SplitPhase` / `NemoChonk`).
    DenseStrideM,
    /// Fixed 8-token-per-group prefill hot CSR (`PrefillMoeMeta` layout, up to `max_groups`).
    PrefillStride8 { max_groups: usize },
}

/// Geometry and makespan knobs for 2-bank PCIe cold-expert GPU wave streaming.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct WavePlanConfig {
    /// Packed bytes per expert (`ExpertByteLens::total_bytes()`).
    pub(crate) expert_bytes: usize,
    /// Total PCIe staging capacity across both banks (`>= 2` enables streaming;
    /// each bank holds `(pcie_miss_cap / 2).max(1)` experts).
    pub(crate) pcie_miss_cap: usize,
    /// Whether PCIe staging and VRAM wave destination buffers are available and sized.
    pub(crate) can_stream: bool,
    /// Optional explicit GPU ready time in microseconds; `None` estimates `(hot_groups * 1.5) us`.
    pub(crate) ready_gpu_us: Option<f64>,
    /// Minimum GPU-placed cold experts required to activate wave streaming (`>= 1`).
    pub(crate) min_gpu_experts: usize,
    /// Explicit token-count threshold matching `XEDEEK_PREFILL_GPU_MIN_TOKS`:
    /// `< 0` uses [`HeterogeneousMakespanPlanner`], `0` forces all-CPU,
    /// `> 0` sends cold experts with `routed_tokens >= override_min_toks` to GPU waves.
    pub(crate) override_min_toks: i32,
    /// Maximum `(token, expert)` pairs allowed per wave subchunk (`usize::MAX` for unbounded).
    pub(crate) wave_max_pairs: usize,
    /// Maximum 8-token groups allowed per wave subchunk.
    pub(crate) wave_max_groups: usize,
    /// Token-step granularity when subdividing a wave into subchunks.
    pub(crate) wave_tok_step: usize,
}

impl WavePlanConfig {
    /// Builds a chunk-mode 2-bank PCIe wave configuration with automatic hot-group ready estimate.
    #[inline]
    #[must_use]
    pub(crate) const fn chunk(
        expert_bytes: usize,
        pcie_miss_cap: usize,
        can_stream: bool,
        override_min_toks: i32,
        (wave_max_pairs, wave_max_groups, wave_tok_step): (usize, usize, usize),
    ) -> Self {
        Self {
            expert_bytes,
            pcie_miss_cap,
            can_stream,
            ready_gpu_us: None,
            min_gpu_experts: 1,
            override_min_toks,
            wave_max_pairs,
            wave_max_groups,
            wave_tok_step,
        }
    }
}

/// Cold-expert execution strategy for a planned MoE step.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum ColdPlanMode {
    /// Order-preserving supersequence (`M = 1` decode or `2..=8` verify) for CPU evaluation.
    CpuOrderPreserving,
    /// Multi-token CSR grouping (deduplicating expert IDs across tokens), with optional
    /// 2-bank PCIe GPU wave streaming overlapped with a CPU sparse tail.
    MultiTokenCsr(Option<WavePlanConfig>),
}

/// Per-step geometry and policy parameters for [`plan_moe_step`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct MoeStepConfig {
    pub(crate) hot_mode: HotPlanMode,
    pub(crate) cold_mode: ColdPlanMode,
    /// When `true`, an expert ID `>= num_experts` returns an error instead of being skipped.
    pub(crate) strict_bounds: bool,
}

impl MoeStepConfig {
    #[inline]
    #[must_use]
    pub(crate) const fn device_cpu_only(strict_bounds: bool) -> Self {
        Self {
            hot_mode: HotPlanMode::DeviceBuilt,
            cold_mode: ColdPlanMode::CpuOrderPreserving,
            strict_bounds,
        }
    }

    #[inline]
    #[must_use]
    pub(crate) const fn prefill(wave_cfg: Option<WavePlanConfig>) -> Self {
        Self {
            hot_mode: HotPlanMode::PrefillStride8 {
                max_groups: PREFILL_META_MAX_GROUPS,
            },
            cold_mode: ColdPlanMode::MultiTokenCsr(wave_cfg),
            strict_bounds: false,
        }
    }

    #[inline]
    #[must_use]
    pub(crate) const fn prefill_device_hot() -> Self {
        Self {
            hot_mode: HotPlanMode::DeviceBuilt,
            cold_mode: ColdPlanMode::MultiTokenCsr(None),
            strict_bounds: false,
        }
    }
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

/// One GPU-hot CSR group (`<= PREFILL_META_GROUP_STRIDE` tokens for one hot VRAM slot).
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct HotCsrGroup {
    pub(crate) vram_slot: i32,
    pub(crate) expert_id: usize,
    pub(crate) token_indices: Vec<usize>,
    pub(crate) route_weights: Vec<f32>,
}

/// Hot-expert GPU work produced by [`plan_moe_step`].
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum HotGpuPlan {
    /// No host-built hot CSR (zero hot hits or GPU constructed hot metadata on-device).
    None,
    /// Single-token (`M = 1`) hot VRAM slot indices and routing weights.
    SingleToken { slots: Vec<i32>, weights: Vec<f32> },
    /// Dense grouped hot CSR (`SplitPhase` stride `m`).
    DenseCsr(GroupedHotCsr),
    /// Fixed 8-token-per-group prefill CSR groups (`PrefillMoeMeta` layout).
    PrefillGroups(Vec<HotCsrGroup>),
}

impl HotGpuPlan {
    /// Number of active hot GPU groups (or single-token hot experts).
    #[must_use]
    pub(crate) fn num_groups(&self) -> usize {
        match self {
            Self::None => 0,
            Self::SingleToken { slots, .. } => slots.len(),
            Self::DenseCsr(csr) => csr.slots.len(),
            Self::PrefillGroups(groups) => groups.len(),
        }
    }

    /// Encodes `PrefillGroups` into a flat `PrefillMoeMeta` byte buffer and returns group count.
    pub(crate) fn encode_prefill_meta(&self, meta_bytes: &mut [u8], m: usize) -> usize {
        let Self::PrefillGroups(groups) = self else {
            return 0;
        };
        if groups.is_empty() {
            return 0;
        }
        let mut meta = MoeMetaMut::from_bytes_mut(
            &mut meta_bytes[..SIZEOF_PREFILL_MOE_META],
            PREFILL_META_MAX_GROUPS,
            PREFILL_CHUNK_M,
            m,
        );
        let mut pair_cur = 0i32;
        for (g, grp) in groups.iter().enumerate() {
            meta.init_group(g, grp.vram_slot, 0);
            for (&tok, &wt) in grp.token_indices.iter().zip(&grp.route_weights) {
                meta.push_group_pair(g, tok, pair_cur, wt);
                pair_cur += 1;
            }
        }
        groups.len()
    }
}

/// One cold-expert CPU work item: an expert ID with its routed `(token_indices, route_weights)`.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ColdCpuWorkItem {
    pub(crate) expert_id: usize,
    pub(crate) token_indices: Vec<usize>,
    pub(crate) route_weights: Vec<f32>,
}

/// One cold expert assigned to a 2-bank PCIe GPU wave.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct WaveExpertPlan {
    pub(crate) expert_id: usize,
    /// Physical slot inside the 2-bank PCIe staging/VRAM buffer (`slot_base + local_idx`).
    pub(crate) wave_slot: usize,
    pub(crate) token_indices: Vec<usize>,
    pub(crate) route_weights: Vec<f32>,
}

/// One token subchunk `[tok_lo..tok_hi)` within a PCIe wave, bounded by `wave_max_pairs` & `wave_max_groups`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct WaveSubchunkPlan {
    pub(crate) tok_lo: usize,
    pub(crate) tok_hi: usize,
    /// Per-expert `(start, end)` range into `WaveExpertPlan::{token_indices, route_weights}`.
    pub(crate) expert_ranges: Vec<(usize, usize)>,
    /// Number of 8-token GPU groups in this subchunk (`0` => empty subchunk sync/zero).
    pub(crate) num_groups: usize,
    /// Whether this subchunk is the first in its wave and must wait on the wave's H2D DMA event.
    pub(crate) wait_dma: bool,
    /// Metadata ping-pong bank (`0` or `1`).
    pub(crate) meta_bank: usize,
    /// Whether the destination buffer already contains prior hot or earlier-wave output.
    pub(crate) accumulate_residual: bool,
}

/// One wave of cold experts streamed over PCIe into bank `0` or `1`.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct PcieWavePlan {
    pub(crate) wave_index: usize,
    /// Ping-pong bank index (`wave_index & 1`: `0` or `1`).
    pub(crate) bank: usize,
    /// Starting slot offset in the 2-bank staging/VRAM buffer (`bank * bank_capacity`).
    pub(crate) slot_base: usize,
    /// Experts staged and DMA'd in this wave (`1 <= experts.len() <= bank_capacity`).
    pub(crate) experts: Vec<WaveExpertPlan>,
    /// Token subchunks covering `0..total_m` executed against this wave's staged experts.
    pub(crate) subchunks: Vec<WaveSubchunkPlan>,
}

/// Complete 2-bank PCIe wave schedule for multi-token cold GPU streaming.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct PcieWaveSchedule {
    /// Experts per bank (`(pcie_miss_cap / 2).max(1)` when streaming is enabled, else `0`).
    pub(crate) bank_capacity: usize,
    /// Ordered 2-bank ping-pong waves.
    pub(crate) waves: Vec<PcieWavePlan>,
}

impl PcieWaveSchedule {
    #[must_use]
    pub(crate) fn is_empty(&self) -> bool {
        self.waves.is_empty()
    }

    #[cfg(test)]
    #[must_use]
    pub(crate) fn total_gpu_experts(&self) -> usize {
        self.waves.iter().map(|w| w.experts.len()).sum()
    }
}

/// Deduplicated hot/cold routing counts for telemetry (`StepEvent::Moe`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) struct RouteStats {
    pub(crate) hot_unique: u64,
    pub(crate) cold_unique: u64,
    pub(crate) cold_visits: u64,
}

/// Complete, inspectable intra-layer execution plan produced by [`plan_moe_step`].
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct MoeStepPlan {
    /// Hot expert GPU dispatch groups (`None` / `SingleToken` / `DenseCsr` / `PrefillGroups`).
    pub(crate) hot_gpu: HotGpuPlan,
    /// Cold expert CPU work items (order-preserving decode/verify batch or prefill CPU sparse tail).
    pub(crate) cold_cpu: Vec<ColdCpuWorkItem>,
    /// 2-bank PCIe wave schedule for multi-token prefill/verify cold GPU streaming.
    pub(crate) pcie_waves: PcieWaveSchedule,
    /// BCS swap descriptors (TinyLFU promotion / eviction pairs bounded by `swap_budget`).
    pub(crate) bcs_swaps: Vec<SwapDecision>,
    /// Deduplicated hot/cold routing counts for telemetry.
    pub(crate) stats: RouteStats,
}

/// Bitset tracker for counting distinct routed expert IDs.
struct ExpertBitset {
    stack: [u64; 8],
    heap: Vec<u64>,
    unique: u64,
}

impl ExpertBitset {
    const fn new() -> Self {
        Self {
            stack: [0u64; 8],
            heap: Vec::new(),
            unique: 0,
        }
    }

    #[inline]
    fn mark(&mut self, eid: usize) {
        let word_idx = eid >> 6;
        let bits: &mut [u64] = if word_idx < 8 && self.heap.is_empty() {
            &mut self.stack
        } else {
            if self.heap.is_empty() {
                self.heap = self.stack.to_vec();
            }
            if word_idx >= self.heap.len() {
                self.heap.resize(word_idx + 1, 0);
            }
            &mut self.heap
        };
        let mask = 1u64 << (eid & 63);
        let word = &mut bits[word_idx];
        if (*word & mask) == 0 {
            *word |= mask;
            self.unique += 1;
        }
    }

    #[inline]
    const fn unique(&self) -> u64 {
        self.unique
    }
}

#[derive(Clone, Copy, Default)]
struct ColdBatchGroup {
    expert: usize,
    tokens: [usize; MAX_VERIFY_M],
    weights: [f32; MAX_VERIFY_M],
    len: usize,
}

/// Common-supersequence builder preserving per-token router order across `M <= MAX_VERIFY_M` rows.
struct ColdBatchSuperseq {
    groups: [ColdBatchGroup; MAX_COLD_GROUPS],
    order: [usize; MAX_COLD_GROUPS],
    count: usize,
    token: usize,
    next: usize,
    unique: u64,
    visits: u64,
}

impl ColdBatchSuperseq {
    fn new() -> Self {
        Self {
            groups: [ColdBatchGroup::default(); MAX_COLD_GROUPS],
            order: [0; MAX_COLD_GROUPS],
            count: 0,
            token: 0,
            next: 0,
            unique: 0,
            visits: 0,
        }
    }

    fn push(&mut self, token: usize, expert: usize, weight: f32) {
        if self.token != token {
            self.token = token;
            self.next = 0;
        }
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

    fn into_work_items(self) -> Vec<ColdCpuWorkItem> {
        self.order[..self.count]
            .iter()
            .map(|&i| {
                let g = &self.groups[i];
                ColdCpuWorkItem {
                    expert_id: g.expert,
                    token_indices: g.tokens[..g.len].to_vec(),
                    route_weights: g.weights[..g.len].to_vec(),
                }
            })
            .collect()
    }
}

fn build_dense_hot_csr(
    hot_by_slot: &BTreeMap<i32, Vec<(i32, f32)>>,
    m: usize,
    top_k: usize,
) -> HotGpuPlan {
    if hot_by_slot.is_empty() {
        return HotGpuPlan::None;
    }
    let ng = hot_by_slot.len();
    let (mut slots, mut cnts) = (vec![0i32; ng], vec![0i32; ng]);
    let (mut tids, mut pids, mut wts) =
        (vec![0i32; ng * m], vec![0i32; ng * m], vec![0.0f32; ng * m]);
    let (mut tok_cnt, mut tok_pair_ids, mut pid) = (vec![0i32; m], vec![0i32; m * top_k], 0i32);
    for (g, (&slot, pairs)) in hot_by_slot.iter().enumerate() {
        (slots[g], cnts[g]) = (slot, pairs.len() as i32);
        for (j, &(tok, wt)) in pairs.iter().enumerate() {
            (tids[g * m + j], pids[g * m + j], wts[g * m + j]) = (tok, pid, wt);
            let tu = tok as usize;
            tok_pair_ids[tu * top_k + tok_cnt[tu] as usize] = pid;
            tok_cnt[tu] += 1;
            pid += 1;
        }
    }
    HotGpuPlan::DenseCsr(GroupedHotCsr {
        slots,
        cnts,
        tids,
        pids,
        wts,
        tok_cnt,
        tok_pair_ids,
    })
}

/// Pure TinyLFU promotion / eviction selector bounded by `swap_budget`.
///
/// Selects eligible cold candidates (`slot < 0 && freq > 0`) in descending `(freq, -expert_id)`
/// order and eligible hot residents (`slot >= 0`) in ascending `(freq, -expert_id)` order,
/// emitting pairs that satisfy `cold.freq > hot.freq` and
/// `cold.freq >= ceil(hysteresis_ratio * hot.freq) + min_freq_margin`.
#[must_use]
pub(crate) fn plan_tinylfu_swaps(
    residency: ResidencySnapshot<'_>,
    swap_budget: usize,
) -> Vec<SwapDecision> {
    if swap_budget == 0
        || residency.hot_capacity == 0
        || residency.hot_capacity >= residency.num_experts
        || residency.freqs.len() < residency.num_experts
        || residency.slots.len() < residency.num_experts
        || !residency.hysteresis_ratio.is_finite()
        || residency.hysteresis_ratio < 1.0
    {
        return Vec::new();
    }
    let mut cold: Vec<(u32, u16)> = Vec::new();
    let mut hot: Vec<(u32, u16, i16)> = Vec::new();
    for e in 0..residency.num_experts {
        if !residency.is_eligible(e) {
            continue;
        }
        let slot = residency.slots[e];
        let freq = residency.freqs[e];
        if slot < 0 {
            if freq > 0 {
                cold.push((e as u32, freq));
            }
        } else {
            hot.push((e as u32, freq, slot));
        }
    }
    let limit = swap_budget.min(cold.len()).min(hot.len());
    if limit == 0 {
        return Vec::new();
    }
    cold.sort_unstable_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    hot.sort_unstable_by(|a, b| a.1.cmp(&b.1).then_with(|| b.0.cmp(&a.0)));
    let mut swaps = Vec::with_capacity(limit);
    for (&(ce, cf), &(he, hf, slot)) in cold[..limit].iter().zip(&hot[..limit]) {
        let min_req = ((residency.hysteresis_ratio * f32::from(hf)).ceil() as u32)
            .saturating_add(residency.min_freq_margin);
        if cf <= hf || u32::from(cf) < min_req {
            break;
        }
        swaps.push(SwapDecision {
            layer_idx: residency.layer as u32,
            promote_expert: ce,
            evict_expert: he,
            vram_slot: slot,
            promote_freq: cf,
            evict_freq: hf,
        });
    }
    swaps
}

fn find_wave_tok_hi(
    experts: &[WaveExpertPlan],
    cur: &[usize],
    (tok_lo, total_m, tok_step, max_pairs, max_groups): (usize, usize, usize, usize, usize),
    next_cur: &mut [usize],
    cand: &mut [usize],
) -> usize {
    let measure = |hi: usize, ends: &mut [usize]| {
        let (mut p, mut g) = (0, 0);
        for (i, ge) in experts.iter().enumerate() {
            let tk = ge.token_indices[cur[i]..].partition_point(|&t| t < hi);
            (ends[i], p, g) = (
                cur[i] + tk,
                p + tk,
                g + tk.div_ceil(PREFILL_META_GROUP_STRIDE),
            );
        }
        p <= max_pairs && g <= max_groups
    };
    if measure(total_m, next_cur) {
        return total_m;
    }
    let step = tok_step.max(1);
    let mut tok_hi = (tok_lo + step).min(total_m);
    if !measure(tok_hi, cand) {
        tok_hi = tok_lo + 1;
        let _ = measure(tok_hi, cand);
    }
    loop {
        next_cur.copy_from_slice(cand);
        let try_hi = (tok_hi + step).min(total_m);
        if tok_hi >= total_m || !measure(try_hi, cand) {
            break;
        }
        tok_hi = try_hi;
    }
    tok_hi
}

fn select_gpu_cold_flags(
    cold_items: &[ColdCpuWorkItem],
    bank_exp: usize,
    cfg: WavePlanConfig,
) -> Result<Vec<bool>, EngineError> {
    if cfg.override_min_toks > 0 {
        let min_toks = cfg.override_min_toks as usize;
        return Ok(cold_items
            .iter()
            .map(|it| it.token_indices.len() >= min_toks)
            .collect());
    }
    let works: Vec<ExpertWork> = cold_items
        .iter()
        .map(|it| ExpertWork {
            expert_id: it.expert_id as u32,
            routed_tokens: it.token_indices.len() as i32,
            packed_bytes: cfg.expert_bytes,
            storage: ExpertStorage::PinnedHost,
        })
        .collect();
    let mut placements = vec![Placement::Cpu; works.len()];
    let mut prof = DeviceTopologyProfile::a770_7500f_prefill(cfg.expert_bytes, bank_exp);
    prof.costs.cpu_kernel = CostCurve {
        intercept: 35.0,
        slope: 9.0,
        knee: 16.0,
        tail_slope: 11.0,
    };
    prof.costs.mmap_stage = CostCurve::linear(110.0);
    prof.costs.h2d = CostCurve::linear(125.0);
    prof.costs.cpu_dma_overlap = CostCurve::linear(0.15);
    let ready = BranchReadyUs {
        cpu: 0.0,
        gpu: cfg.ready_gpu_us.unwrap_or(0.0).max(0.0),
        copy: 0.0,
    };
    HeterogeneousMakespanPlanner::plan(&prof, &works, ready, &mut placements)?;
    let gpu_cnt = placements.iter().filter(|&&p| p == Placement::Gpu).count();
    if gpu_cnt >= cfg.min_gpu_experts.max(1) {
        Ok(placements
            .into_iter()
            .map(|p| p == Placement::Gpu)
            .collect())
    } else {
        Ok(vec![false; cold_items.len()])
    }
}

fn build_wave_subchunks(
    experts: &[WaveExpertPlan],
    total_m: usize,
    accumulate_residual: bool,
    cfg: WavePlanConfig,
    meta_cur: &mut usize,
) -> Vec<WaveSubchunkPlan> {
    let n = experts.len();
    let (mut cur, mut next_cur, mut cand) = (vec![0; n], vec![0; n], vec![0; n]);
    let (mut wait_dma, mut tok_lo) = (true, 0usize);
    let mut subchunks = Vec::new();
    while tok_lo < total_m {
        let tok_hi = find_wave_tok_hi(
            experts,
            &cur,
            (
                tok_lo,
                total_m,
                cfg.wave_tok_step,
                cfg.wave_max_pairs,
                cfg.wave_max_groups,
            ),
            &mut next_cur,
            &mut cand,
        );
        let meta_bank = *meta_cur & 1;
        *meta_cur += 1;
        let mut expert_ranges = Vec::with_capacity(n);
        let mut num_groups = 0usize;
        for i in 0..n {
            let (lo, hi) = (cur[i], next_cur[i]);
            num_groups += (hi - lo).div_ceil(PREFILL_META_GROUP_STRIDE);
            expert_ranges.push((lo, hi));
            cur[i] = hi;
        }
        subchunks.push(WaveSubchunkPlan {
            tok_lo,
            tok_hi,
            expert_ranges,
            num_groups,
            wait_dma,
            meta_bank,
            accumulate_residual,
        });
        wait_dma = false;
        tok_lo = tok_hi;
    }
    subchunks
}

/// Partitions cold CSR work items between 2-bank PCIe GPU waves and the CPU sparse tail,
/// then builds the concrete ping-pong wave and token-subchunk schedule.
/// Experts flagged `true` in `non_streamable` (e.g. MoNE novices) are always pinned to `cpu_tail`.
pub(crate) fn plan_pcie_waves(
    cold_items: Vec<ColdCpuWorkItem>,
    total_m: usize,
    prior_init: bool,
    cfg: WavePlanConfig,
    non_streamable: &[bool],
) -> Result<(PcieWaveSchedule, Vec<ColdCpuWorkItem>), EngineError> {
    if cold_items.is_empty()
        || !cfg.can_stream
        || cfg.pcie_miss_cap < 2
        || cfg.expert_bytes == 0
        || cfg.override_min_toks == 0
        || total_m == 0
    {
        return Ok((PcieWaveSchedule::default(), cold_items));
    }
    let (streamable, mut cpu_tail): (Vec<_>, Vec<_>) = cold_items
        .into_iter()
        .partition(|it| !non_streamable.get(it.expert_id).copied().unwrap_or(false));
    if streamable.is_empty() {
        return Ok((PcieWaveSchedule::default(), cpu_tail));
    }
    let bank_exp = (cfg.pcie_miss_cap / 2).max(1);
    let gpu_flags = select_gpu_cold_flags(&streamable, bank_exp, cfg)?;

    let mut gpu_items = Vec::new();
    for (item, on_gpu) in streamable.into_iter().zip(gpu_flags) {
        if on_gpu {
            gpu_items.push(item);
        } else {
            cpu_tail.push(item);
        }
    }
    if gpu_items.is_empty() {
        return Ok((PcieWaveSchedule::default(), cpu_tail));
    }

    let mut waves = Vec::with_capacity(gpu_items.len().div_ceil(bank_exp));
    let mut meta_cur = 0usize;
    let mut iter = gpu_items.into_iter();
    let mut wi = 0usize;
    loop {
        let bank = wi & 1;
        let slot_base = bank * bank_exp;
        let experts: Vec<WaveExpertPlan> = iter
            .by_ref()
            .take(bank_exp)
            .enumerate()
            .map(|(i, item)| WaveExpertPlan {
                expert_id: item.expert_id,
                wave_slot: slot_base + i,
                token_indices: item.token_indices,
                route_weights: item.route_weights,
            })
            .collect();
        if experts.is_empty() {
            break;
        }
        let subchunks =
            build_wave_subchunks(&experts, total_m, wi > 0 || prior_init, cfg, &mut meta_cur);
        waves.push(PcieWavePlan {
            wave_index: wi,
            bank,
            slot_base,
            experts,
            subchunks,
        });
        wi += 1;
    }

    Ok((
        PcieWaveSchedule {
            bank_capacity: bank_exp,
            waves,
        },
        cpu_tail,
    ))
}

enum HotAcc {
    None,
    SingleToken(Vec<i32>, Vec<f32>),
    Dense(BTreeMap<i32, Vec<(i32, f32)>>),
    Prefill {
        max_groups: usize,
        eid_to_grp: Vec<isize>,
        groups: Vec<HotCsrGroup>,
    },
}

impl HotAcc {
    fn new(mode: HotPlanMode, num_experts: usize) -> Self {
        match mode {
            HotPlanMode::DeviceBuilt => Self::None,
            HotPlanMode::SingleToken => Self::SingleToken(Vec::new(), Vec::new()),
            HotPlanMode::DenseStrideM => Self::Dense(BTreeMap::new()),
            HotPlanMode::PrefillStride8 { max_groups } => Self::Prefill {
                max_groups,
                eid_to_grp: vec![-1; num_experts],
                groups: Vec::new(),
            },
        }
    }

    fn push(&mut self, tok: usize, eid: usize, slot: i16, wt: f32) {
        match self {
            Self::None => {}
            Self::SingleToken(slots, wts) => {
                slots.push(i32::from(slot));
                wts.push(wt);
            }
            Self::Dense(by_slot) => {
                by_slot
                    .entry(i32::from(slot))
                    .or_default()
                    .push((tok as i32, wt));
            }
            Self::Prefill {
                max_groups,
                eid_to_grp,
                groups,
            } => {
                let mut g = eid_to_grp[eid];
                if g < 0 || groups[g as usize].token_indices.len() >= PREFILL_META_GROUP_STRIDE {
                    if groups.len() >= *max_groups {
                        return;
                    }
                    g = groups.len() as isize;
                    eid_to_grp[eid] = g;
                    groups.push(HotCsrGroup {
                        vram_slot: i32::from(slot),
                        expert_id: eid,
                        token_indices: Vec::with_capacity(PREFILL_META_GROUP_STRIDE),
                        route_weights: Vec::with_capacity(PREFILL_META_GROUP_STRIDE),
                    });
                }
                let grp = &mut groups[g as usize];
                grp.token_indices.push(tok);
                grp.route_weights.push(wt);
            }
        }
    }

    fn finish(self, m: usize, top_k: usize) -> HotGpuPlan {
        match self {
            Self::None => HotGpuPlan::None,
            Self::SingleToken(slots, weights) => {
                if slots.is_empty() {
                    HotGpuPlan::None
                } else {
                    HotGpuPlan::SingleToken { slots, weights }
                }
            }
            Self::Dense(by_slot) => build_dense_hot_csr(&by_slot, m, top_k),
            Self::Prefill { groups, .. } => {
                if groups.is_empty() {
                    HotGpuPlan::None
                } else {
                    HotGpuPlan::PrefillGroups(groups)
                }
            }
        }
    }
}

enum ColdAcc {
    OrderPreserving(Box<ColdBatchSuperseq>),
    Csr {
        by_eid: BTreeMap<usize, (Vec<usize>, Vec<f32>)>,
        visits: u64,
    },
}

impl ColdAcc {
    fn new(mode: ColdPlanMode) -> Self {
        match mode {
            ColdPlanMode::CpuOrderPreserving => {
                Self::OrderPreserving(Box::new(ColdBatchSuperseq::new()))
            }
            ColdPlanMode::MultiTokenCsr(_) => Self::Csr {
                by_eid: BTreeMap::new(),
                visits: 0,
            },
        }
    }

    fn push(&mut self, tok: usize, eid: usize, wt: f32) {
        match self {
            Self::OrderPreserving(seq) => seq.push(tok, eid, wt),
            Self::Csr { by_eid, visits } => {
                let entry = by_eid.entry(eid).or_default();
                entry.0.push(tok);
                entry.1.push(wt);
                *visits += 1;
            }
        }
    }

    fn finish(self) -> (Vec<ColdCpuWorkItem>, u64, u64) {
        match self {
            Self::OrderPreserving(seq) => {
                let (u, v) = (seq.unique, seq.visits);
                (seq.into_work_items(), u, v)
            }
            Self::Csr { by_eid, visits } => {
                let unique = by_eid.len() as u64;
                let items = by_eid
                    .into_iter()
                    .map(
                        |(expert_id, (token_indices, route_weights))| ColdCpuWorkItem {
                            expert_id,
                            token_indices,
                            route_weights,
                        },
                    )
                    .collect();
                (items, unique, visits)
            }
        }
    }
}

/// Pure, side-effect-free planner for one intra-layer Sparse MoE step.
///
/// Consumes routing decisions (`routes`), a read-only residency snapshot (`residency_snapshot`),
/// a BCS `swap_budget`, and step geometry (`cfg`), returning an inspectable [`MoeStepPlan`]
/// containing GPU-hot CSR groups, CPU-cold work items, a 2-bank PCIe wave schedule, and
/// TinyLFU BCS swap descriptors.
pub(crate) fn plan_moe_step(
    routes: MoeRoutes<'_>,
    residency_snapshot: ResidencySnapshot<'_>,
    swap_budget: usize,
    cfg: MoeStepConfig,
) -> Result<MoeStepPlan, EngineError> {
    let mut hot_acc = HotAcc::new(cfg.hot_mode, residency_snapshot.num_experts);
    let mut cold_acc = ColdAcc::new(cfg.cold_mode);
    let mut hot_seen = ExpertBitset::new();

    for tok in 0..routes.m {
        let row_start = tok * routes.top_k;
        let k_lim = routes
            .k_eff
            .and_then(|ks| ks.get(tok))
            .map_or(routes.top_k, |&k| (k.max(0) as usize).min(routes.top_k))
            .min(MAX_ROUTED_EXPERTS_CAP);
        let row_end = (row_start + k_lim)
            .min(routes.ids.len())
            .min(routes.wts.len());
        if row_start >= row_end {
            continue;
        }
        let (row_ids, row_wts) = (
            &routes.ids[row_start..row_end],
            &routes.wts[row_start..row_end],
        );
        for (&eid, &wt) in row_ids.iter().zip(row_wts) {
            if eid < 0 {
                continue;
            }
            let eu = eid as usize;
            if eu >= residency_snapshot.num_experts {
                if cfg.strict_bounds {
                    return Err(EngineError::Runtime(format!(
                        "router returned out-of-range expert id {eid} (num_e={}) at layer={} k_eff={} ids={row_ids:?} wts={row_wts:?}",
                        residency_snapshot.num_experts,
                        residency_snapshot.layer,
                        row_ids.len(),
                    )));
                }
                continue;
            }
            let slot = residency_snapshot.slot_of(eu);
            if slot >= 0 {
                hot_seen.mark(eu);
                hot_acc.push(tok, eu, slot, wt);
            } else {
                cold_acc.push(tok, eu, wt);
            }
        }
    }

    let hot_gpu = hot_acc.finish(routes.m, routes.top_k);
    let (cold_items, cold_unique, cold_visits) = cold_acc.finish();
    let (pcie_waves, cold_cpu) = match cfg.cold_mode {
        ColdPlanMode::CpuOrderPreserving | ColdPlanMode::MultiTokenCsr(None) => {
            (PcieWaveSchedule::default(), cold_items)
        }
        ColdPlanMode::MultiTokenCsr(Some(mut wave_cfg)) => {
            let hot_groups = hot_gpu.num_groups();
            if wave_cfg.ready_gpu_us.is_none() {
                wave_cfg.ready_gpu_us = Some((hot_groups as f64) * 1.5);
            }
            plan_pcie_waves(
                cold_items,
                routes.m,
                hot_groups > 0,
                wave_cfg,
                residency_snapshot.non_streamable,
            )?
        }
    };
    let bcs_swaps = plan_tinylfu_swaps(residency_snapshot, swap_budget);

    Ok(MoeStepPlan {
        hot_gpu,
        cold_cpu,
        pcie_waves,
        bcs_swaps,
        stats: RouteStats {
            hot_unique: hot_seen.unique(),
            cold_unique,
            cold_visits,
        },
    })
}

#[cfg(test)]
mod tests {
    use super::{
        plan_moe_step, ColdCpuWorkItem, ColdPlanMode, HotCsrGroup, HotGpuPlan, HotPlanMode,
        MoeRoutes, MoeStepConfig, PcieWaveSchedule, ResidencySnapshot, RouteStats, WavePlanConfig,
    };
    use crate::moe::packs::{PREFILL_META_GROUP_STRIDE, PREFILL_META_MAX_GROUPS};
    use crate::policy::SwapDecision;

    fn wave_cfg(
        pcie_miss_cap: usize,
        can_stream: bool,
        override_min_toks: i32,
        wave_max_groups: usize,
        wave_max_pairs: usize,
        tok_step: usize,
    ) -> WavePlanConfig {
        WavePlanConfig {
            expert_bytes: 1_048_576,
            pcie_miss_cap,
            can_stream,
            ready_gpu_us: Some(0.0),
            min_gpu_experts: 1,
            override_min_toks,
            wave_max_pairs,
            wave_max_groups,
            wave_tok_step: tok_step,
        }
    }

    fn build_uniform_routes(m: usize, eids: &[i32]) -> (Vec<i32>, Vec<f32>) {
        let mut ids = Vec::with_capacity(m * eids.len());
        let mut wts = Vec::with_capacity(m * eids.len());
        for tok in 0..m {
            for (r, &eid) in eids.iter().enumerate() {
                ids.push(eid);
                wts.push(0.25 + 0.05 * ((tok + r) % 4) as f32);
            }
        }
        (ids, wts)
    }

    #[test]
    fn plan_moe_step_all_hot_produces_zero_cold_waves_and_swaps() {
        let slots = [0i16, 1, 2, 3];
        let freqs = [12u16, 10, 8, 6];
        let snap = ResidencySnapshot::new(0, 4, 4, &slots).with_tinylfu(&freqs, &[], 1.5, 5);
        let ids = [0, 2, 1, 3];
        let wts = [0.6, 0.4, 0.7, 0.3];
        let routes = MoeRoutes {
            m: 2,
            top_k: 2,
            ids: &ids,
            wts: &wts,
            k_eff: None,
        };
        let cfg = MoeStepConfig {
            hot_mode: HotPlanMode::PrefillStride8 {
                max_groups: PREFILL_META_MAX_GROUPS,
            },
            cold_mode: ColdPlanMode::MultiTokenCsr(Some(wave_cfg(8, true, 1, 32, 64, 2))),
            strict_bounds: true,
        };

        let plan = plan_moe_step(routes, snap, 2, cfg).unwrap();
        assert_eq!(plan.hot_gpu.num_groups(), 4);
        assert_eq!(plan.cold_cpu, []);
        assert_eq!(plan.pcie_waves, PcieWaveSchedule::default());
        assert_eq!(plan.bcs_swaps, []);
        assert_eq!(
            plan.stats,
            RouteStats {
                hot_unique: 4,
                cold_unique: 0,
                cold_visits: 0,
            }
        );
    }

    #[test]
    fn plan_moe_step_all_cold_splits_decode_cpu_vs_prefill_pcie_waves() {
        let slots = [-1i16; 6];
        let snap = ResidencySnapshot::new(1, 6, 0, &slots);

        // Decode M=1: all-cold lands on CPU work items with zero PCIe waves and zero hot work.
        let dec_ids = [4, 2, -1, 5];
        let dec_wts = [0.5, 0.3, 0.1, 0.2];
        let dec_plan = plan_moe_step(
            MoeRoutes {
                m: 1,
                top_k: 4,
                ids: &dec_ids,
                wts: &dec_wts,
                k_eff: None,
            },
            snap,
            2,
            MoeStepConfig {
                hot_mode: HotPlanMode::SingleToken,
                cold_mode: ColdPlanMode::CpuOrderPreserving,
                strict_bounds: true,
            },
        )
        .unwrap();
        assert_eq!(dec_plan.hot_gpu, HotGpuPlan::None);
        assert!(dec_plan.pcie_waves.is_empty());
        assert_eq!(dec_plan.bcs_swaps, []);
        assert_eq!(
            dec_plan.cold_cpu,
            vec![
                ColdCpuWorkItem {
                    expert_id: 4,
                    token_indices: vec![0],
                    route_weights: vec![0.5],
                },
                ColdCpuWorkItem {
                    expert_id: 2,
                    token_indices: vec![0],
                    route_weights: vec![0.3],
                },
                ColdCpuWorkItem {
                    expert_id: 5,
                    token_indices: vec![0],
                    route_weights: vec![0.2],
                },
            ]
        );
        assert_eq!(
            dec_plan.stats,
            RouteStats {
                hot_unique: 0,
                cold_unique: 3,
                cold_visits: 3,
            }
        );

        // Prefill M=12: all-cold streams through 2-bank PCIe waves when streaming is enabled.
        let (pre_ids, pre_wts) = build_uniform_routes(12, &[0, 1, 2, 3]);
        let pre_plan = plan_moe_step(
            MoeRoutes {
                m: 12,
                top_k: 4,
                ids: &pre_ids,
                wts: &pre_wts,
                k_eff: None,
            },
            snap,
            0,
            MoeStepConfig {
                hot_mode: HotPlanMode::PrefillStride8 {
                    max_groups: PREFILL_META_MAX_GROUPS,
                },
                cold_mode: ColdPlanMode::MultiTokenCsr(Some(wave_cfg(4, true, 1, 32, 64, 12))),
                strict_bounds: false,
            },
        )
        .unwrap();
        assert_eq!(pre_plan.hot_gpu, HotGpuPlan::None);
        assert_eq!(pre_plan.cold_cpu, []);
        assert_eq!(pre_plan.pcie_waves.bank_capacity, 2);
        assert_eq!(pre_plan.pcie_waves.waves.len(), 2);
        assert_eq!(pre_plan.pcie_waves.total_gpu_experts(), 4);
        assert!(!pre_plan.pcie_waves.waves[0].subchunks[0].accumulate_residual);
        assert!(pre_plan.pcie_waves.waves[1].subchunks[0].accumulate_residual);
    }

    #[test]
    fn plan_moe_step_tinylfu_selects_promotions_and_evictions_with_hysteresis_and_eligibility() {
        // 6 experts: hot {0: slot 0, 1: slot 1, 2: slot 2}, cold {3, 4, 5}.
        let slots = [0i16, 1, 2, -1, -1, -1];
        // Hot freqs: e0=2, e1=20, e2=2 (tie with e0; higher eid evicted first).
        // Cold freqs: e3=12 (beats e2: 12 >= ceil(1.5*2)+5=8),
        //             e4=12 (tie with e3; lower eid promoted first),
        //             e5=34 (fails against e1=20 since ceil(1.5*20)+5 = 35 > 34).
        let freqs = [2u16, 20, 2, 12, 12, 34];
        let snap = ResidencySnapshot::new(3, 6, 3, &slots).with_tinylfu(&freqs, &[], 1.5, 5);
        let routes = MoeRoutes {
            m: 1,
            top_k: 2,
            ids: &[0, 3],
            wts: &[0.6, 0.4],
            k_eff: None,
        };
        let cfg = MoeStepConfig {
            hot_mode: HotPlanMode::DeviceBuilt,
            cold_mode: ColdPlanMode::CpuOrderPreserving,
            strict_bounds: true,
        };

        let plan = plan_moe_step(routes, snap, 4, cfg).unwrap();
        assert_eq!(
            plan.bcs_swaps,
            vec![
                SwapDecision {
                    layer_idx: 3,
                    promote_expert: 5,
                    evict_expert: 2,
                    vram_slot: 2,
                    promote_freq: 34,
                    evict_freq: 2,
                },
                SwapDecision {
                    layer_idx: 3,
                    promote_expert: 3,
                    evict_expert: 0,
                    vram_slot: 0,
                    promote_freq: 12,
                    evict_freq: 2,
                },
            ]
        );

        // Cooldown/in-flight eligibility mask excludes e5 and e2 from swaps.
        let eligible = [true, true, false, true, true, false];
        let masked_snap =
            ResidencySnapshot::new(3, 6, 3, &slots).with_tinylfu(&freqs, &eligible, 1.5, 5);
        let masked_plan = plan_moe_step(routes, masked_snap, 4, cfg).unwrap();
        assert_eq!(
            masked_plan.bcs_swaps,
            vec![SwapDecision {
                layer_idx: 3,
                promote_expert: 3,
                evict_expert: 0,
                vram_slot: 0,
                promote_freq: 12,
                evict_freq: 2,
            }]
        );
    }

    #[test]
    fn plan_moe_step_pcie_wave_boundaries_odd_even_ping_pong_and_subchunk_capacity() {
        let slots = [-1i16; 8];
        let snap = ResidencySnapshot::new(0, 8, 0, &slots);

        // Odd 5 cold experts with pcie_miss_cap=4 (bank_capacity=2) -> 3 waves: [2, 2, 1], banks [0, 1, 0].
        let (odd_ids, odd_wts) = build_uniform_routes(10, &[0, 1, 2, 3, 4]);
        let odd_routes = MoeRoutes {
            m: 10,
            top_k: 5,
            ids: &odd_ids,
            wts: &odd_wts,
            k_eff: None,
        };
        let odd_plan = plan_moe_step(
            odd_routes,
            snap,
            0,
            MoeStepConfig {
                hot_mode: HotPlanMode::DeviceBuilt,
                cold_mode: ColdPlanMode::MultiTokenCsr(Some(wave_cfg(4, true, 1, 16, 64, 10))),
                strict_bounds: false,
            },
        )
        .unwrap();
        let w = &odd_plan.pcie_waves.waves;
        assert_eq!((odd_plan.pcie_waves.bank_capacity, w.len()), (2, 3));
        assert_eq!(
            [
                (w[0].bank, w[0].slot_base, w[0].experts.len()),
                (w[1].bank, w[1].slot_base, w[1].experts.len()),
                (w[2].bank, w[2].slot_base, w[2].experts.len()),
            ],
            [(0, 0, 2), (1, 2, 2), (0, 0, 1)]
        );
        assert_eq!(w[2].experts[0].wave_slot, 0);

        // Even 4 cold experts with tight wave_max_groups=2 forces multi-subchunk splitting & meta ping-pong.
        let (even_ids, even_wts) = build_uniform_routes(16, &[0, 1, 2, 3]);
        let split_plan = plan_moe_step(
            MoeRoutes {
                m: 16,
                top_k: 4,
                ids: &even_ids,
                wts: &even_wts,
                k_eff: None,
            },
            snap,
            0,
            MoeStepConfig {
                hot_mode: HotPlanMode::DeviceBuilt,
                cold_mode: ColdPlanMode::MultiTokenCsr(Some(wave_cfg(4, true, 1, 2, 64, 8))),
                strict_bounds: false,
            },
        )
        .unwrap();
        let subs = &split_plan.pcie_waves.waves[0].subchunks;
        assert_eq!((split_plan.pcie_waves.waves.len(), subs.len()), (2, 2));
        assert_eq!(
            (
                subs[0].tok_lo,
                subs[0].tok_hi,
                subs[0].wait_dma,
                subs[0].meta_bank
            ),
            (0, 8, true, 0)
        );
        assert_eq!(
            (
                subs[1].tok_lo,
                subs[1].tok_hi,
                subs[1].wait_dma,
                subs[1].meta_bank
            ),
            (8, 16, false, 1)
        );

        // Streaming disabled (`can_stream = false`) routes all cold experts to CPU with zero waves.
        let fallback_plan = plan_moe_step(
            odd_routes,
            snap,
            0,
            MoeStepConfig {
                hot_mode: HotPlanMode::DeviceBuilt,
                cold_mode: ColdPlanMode::MultiTokenCsr(Some(wave_cfg(4, false, 1, 16, 64, 10))),
                strict_bounds: false,
            },
        )
        .unwrap();
        assert!(fallback_plan.pcie_waves.is_empty());
        assert_eq!(fallback_plan.cold_cpu.len(), 5);
    }

    #[test]
    fn plan_moe_step_enforces_swap_budget_caps_zero_one_and_partial() {
        let slots = [0i16, 1, 2, -1, -1, -1];
        let freqs = [1u16, 2, 3, 50, 40, 30];
        let snap = ResidencySnapshot::new(0, 6, 3, &slots).with_tinylfu(&freqs, &[], 1.5, 5);
        let routes = MoeRoutes {
            m: 1,
            top_k: 2,
            ids: &[0, 3],
            wts: &[0.5, 0.5],
            k_eff: None,
        };
        let cfg = MoeStepConfig {
            hot_mode: HotPlanMode::DeviceBuilt,
            cold_mode: ColdPlanMode::CpuOrderPreserving,
            strict_bounds: true,
        };

        let b0 = plan_moe_step(routes, snap, 0, cfg).unwrap();
        assert_eq!(b0.bcs_swaps, []);

        let b1 = plan_moe_step(routes, snap, 1, cfg).unwrap();
        assert_eq!(b1.bcs_swaps.len(), 1);
        assert_eq!(
            (b1.bcs_swaps[0].promote_expert, b1.bcs_swaps[0].evict_expert),
            (3, 0)
        );

        let b2 = plan_moe_step(routes, snap, 2, cfg).unwrap();
        assert_eq!(b2.bcs_swaps.len(), 2);
        assert_eq!(
            (b2.bcs_swaps[1].promote_expert, b2.bcs_swaps[1].evict_expert),
            (4, 1)
        );

        let b5 = plan_moe_step(routes, snap, 5, cfg).unwrap();
        assert_eq!(b5.bcs_swaps.len(), 3);
        assert_eq!(
            (b5.bcs_swaps[2].promote_expert, b5.bcs_swaps[2].evict_expert),
            (5, 2)
        );
    }

    #[test]
    fn mone_non_promotable_blocks_hot_slots_eplb_and_pcie_waves() {
        use super::{plan_pcie_waves, EplbPacing};
        use crate::policy::hot_order::seed_layer_hot_order;
        use crate::policy::{ExpertResidencyConfig, ExpertResidencyTracker};

        // 6 experts: pruned novices [0, 2], retained [1, 3, 4, 5], hot_capacity = 2.
        let mut residency = ExpertResidencyTracker::new(ExpertResidencyConfig {
            num_layers: 1,
            num_experts: 6,
            hot_capacity: 2,
            ..Default::default()
        })
        .unwrap();
        residency.set_non_promotable(0, &[0, 2]).unwrap();
        // Give novices the highest router bias; seed_layer_hot_order must still keep them cold.
        let bias = [100.0f32, 2.0, 90.0, 5.0, 1.0, 4.0];
        seed_layer_hot_order(&mut residency, 0, 6, 4, &[], Some(&bias), None).unwrap();
        assert_eq!(residency.slot_of(0, 0).unwrap(), -1);
        assert_eq!(residency.slot_of(0, 2).unwrap(), -1);
        assert!(residency.slot_of(0, 3).unwrap() >= 0);
        assert!(residency.slot_of(0, 5).unwrap() >= 0);

        // Even if novice 0 is routed repeatedly, EPLB must never promote it into VRAM.
        let mut pacing = EplbPacing::new(1, 6);
        (0..20).for_each(|_| {
            residency.record_decode_round(0, &[0, 2], 1, 2).unwrap();
            pacing.record_decode_step(0);
        });
        let mut tracker_swaps = Vec::new();
        residency.plan_rebalance(0, &mut tracker_swaps).unwrap();
        assert_eq!(tracker_swaps, []);

        let plan = pacing
            .plan_step(
                &residency,
                None,
                MoeRoutes::new(1, 2, &[0, 2], &[0.5, 0.5], None),
                0,
                (2, true),
                (true, 2),
                MoeStepConfig::device_cpu_only(true),
            )
            .unwrap();
        assert_eq!(plan.bcs_swaps, []);

        // PCIe wave planner pins novices (0, 2) to cpu_tail and streams only retained cold (1, 4).
        let items = [0usize, 1, 2, 4]
            .into_iter()
            .map(|expert_id| ColdCpuWorkItem {
                expert_id,
                token_indices: (0..12).collect(),
                route_weights: vec![0.25; 12],
            })
            .collect();
        let (sched, cpu_tail) = plan_pcie_waves(
            items,
            12,
            false,
            wave_cfg(4, true, 1, 32, 64, 12),
            residency.non_promotable_slice(0),
        )
        .unwrap();
        assert_eq!(sched.total_gpu_experts(), 2);
        let cpu_eids: Vec<usize> = cpu_tail.iter().map(|it| it.expert_id).collect();
        assert_eq!(cpu_eids, vec![0, 2]);
    }

    #[test]
    fn plan_moe_step_multi_token_verify_and_prefill_aggregation_deduplicates_csr() {
        // Hot experts: e1 -> slot 0, e4 -> slot 1. Cold experts: e0, e2, e3, e5.
        let slots = [-1i16, 0, -1, -1, 1, -1];
        let snap = ResidencySnapshot::new(0, 6, 2, &slots);

        // 1) Multi-token DenseStrideM CSR aggregation (deduplicating hot slots + cold eids).
        let dense_ids = [4, 2, 1, 4, 1, 2];
        let dense_wts = [0.6, 0.4, 0.7, 0.3, 0.5, 0.5];
        let dense_plan = plan_moe_step(
            MoeRoutes {
                m: 3,
                top_k: 2,
                ids: &dense_ids,
                wts: &dense_wts,
                k_eff: None,
            },
            snap,
            0,
            MoeStepConfig {
                hot_mode: HotPlanMode::DenseStrideM,
                cold_mode: ColdPlanMode::MultiTokenCsr(None),
                strict_bounds: true,
            },
        )
        .unwrap();
        let HotGpuPlan::DenseCsr(csr) = dense_plan.hot_gpu else {
            panic!("expected DenseCsr hot plan");
        };
        assert_eq!(csr.slots, [0, 1]);
        assert_eq!(csr.cnts, [2, 2]);
        assert_eq!(csr.tids, [1, 2, 0, 0, 1, 0]);
        assert_eq!(csr.pids, [0, 1, 0, 2, 3, 0]);
        assert_eq!(csr.tok_cnt, [1, 2, 1]);
        assert_eq!(csr.tok_pair_ids, [2, 0, 0, 3, 1, 0]);
        assert_eq!(
            dense_plan.cold_cpu,
            vec![ColdCpuWorkItem {
                expert_id: 2,
                token_indices: vec![0, 2],
                route_weights: vec![0.4, 0.5],
            }]
        );
        assert_eq!(
            dense_plan.stats,
            RouteStats {
                hot_unique: 2,
                cold_unique: 1,
                cold_visits: 2,
            }
        );

        // 2) PrefillStride8 splits 10 tokens hitting hot e1 into two groups [8, 2] and applies k_eff.
        let (pref_ids, pref_wts) = build_uniform_routes(10, &[1, 3]);
        let keff = [2, 2, 2, 2, 2, 2, 2, 2, 2, 1];
        let pref_plan = plan_moe_step(
            MoeRoutes {
                m: 10,
                top_k: 2,
                ids: &pref_ids,
                wts: &pref_wts,
                k_eff: Some(&keff),
            },
            snap,
            0,
            MoeStepConfig {
                hot_mode: HotPlanMode::PrefillStride8 {
                    max_groups: PREFILL_META_MAX_GROUPS,
                },
                cold_mode: ColdPlanMode::MultiTokenCsr(None),
                strict_bounds: true,
            },
        )
        .unwrap();
        let HotGpuPlan::PrefillGroups(groups) = pref_plan.hot_gpu else {
            panic!("expected PrefillGroups hot plan");
        };
        assert_eq!(groups.len(), 2);
        assert_eq!(groups[0].token_indices.len(), PREFILL_META_GROUP_STRIDE);
        assert_eq!(
            groups[1],
            HotCsrGroup {
                vram_slot: 0,
                expert_id: 1,
                token_indices: vec![8, 9],
                route_weights: vec![pref_wts[16], pref_wts[18]],
            }
        );
        // Token 9 had k_eff=1 so cold e3 only saw tokens 0..9.
        assert_eq!(pref_plan.cold_cpu.len(), 1);
        assert_eq!(pref_plan.cold_cpu[0].expert_id, 3);
        assert_eq!(
            pref_plan.cold_cpu[0].token_indices,
            vec![0, 1, 2, 3, 4, 5, 6, 7, 8]
        );
    }

    #[test]
    fn plan_moe_step_verify_batch_preserves_route_order_and_enforces_strict_bounds() {
        let slots = [-1i16, 0, -1, -1, 1, -1];
        let snap = ResidencySnapshot::new(0, 6, 2, &slots);

        // Verify order-preserving supersequence preserves per-token route order across rows.
        let verify_ids = [5, 3, -1, 2, 5, 3, 3, 5, -1];
        let verify_wts = [0.6, 0.4, 0.0, 0.5, 0.3, 0.2, 0.9, 0.1, 0.0];
        let verify_plan = plan_moe_step(
            MoeRoutes {
                m: 3,
                top_k: 3,
                ids: &verify_ids,
                wts: &verify_wts,
                k_eff: None,
            },
            ResidencySnapshot::new(0, 6, 0, &[]),
            0,
            MoeStepConfig {
                hot_mode: HotPlanMode::DeviceBuilt,
                cold_mode: ColdPlanMode::CpuOrderPreserving,
                strict_bounds: true,
            },
        )
        .unwrap();
        assert_eq!(
            verify_plan.cold_cpu,
            vec![
                ColdCpuWorkItem {
                    expert_id: 2,
                    token_indices: vec![1],
                    route_weights: vec![0.5],
                },
                ColdCpuWorkItem {
                    expert_id: 5,
                    token_indices: vec![0, 1],
                    route_weights: vec![0.6, 0.3],
                },
                ColdCpuWorkItem {
                    expert_id: 3,
                    token_indices: vec![0, 1, 2],
                    route_weights: vec![0.4, 0.2, 0.9],
                },
                ColdCpuWorkItem {
                    expert_id: 5,
                    token_indices: vec![2],
                    route_weights: vec![0.1],
                },
            ]
        );
        assert_eq!(
            verify_plan.stats,
            RouteStats {
                hot_unique: 0,
                cold_unique: 3,
                cold_visits: 7,
            }
        );

        // Strict bounds rejects out-of-range expert ID.
        assert!(plan_moe_step(
            MoeRoutes {
                m: 1,
                top_k: 1,
                ids: &[6],
                wts: &[1.0],
                k_eff: None,
            },
            snap,
            0,
            MoeStepConfig {
                hot_mode: HotPlanMode::SingleToken,
                cold_mode: ColdPlanMode::CpuOrderPreserving,
                strict_bounds: true,
            },
        )
        .is_err());
    }
}
