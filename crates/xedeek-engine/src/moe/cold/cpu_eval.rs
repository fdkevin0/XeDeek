//! CPU/NVFP4/MXFP4/low-bit/ReLU2 cold-expert evaluation helpers shared across all MoE runners.

use bytemuck::cast_slice;
use half::f16;
use xedeek_cpu::{
    CpuExpertBatchGroup, CpuExpertPrefillGroup, CpuExpertView, CpuMoeEngine, LowBitExpertGroup,
    LowBitExpertView, MoeWeightFormat, Mxfp4Relu2ExpertView, Mxfp4Relu2Group, Nvfp4ExpertGroup,
    Nvfp4ExpertView, Relu2ExpertGroup, Relu2ExpertView,
};

use crate::causal_target::{expert_quant_cpu_moe_fmt, ExpertQuant};
use crate::moe::kernels::{
    GroupedMoeDispatch, GroupedMoeIo, HotExpertAddrs, HotExpertBiases, MoeActivation,
};
use crate::moe::meta::GroupedHotMeta;
use crate::moe::packs::MAX_ROUTED_EXPERTS_CAP;
use crate::moe::plan::MAX_COLD_GROUPS;
use crate::EngineError;

use super::storage::HostColdLayerSource;

/// Empty [`CpuExpertBatchGroup`] template for stack-allocated batched CPU MoE dispatch.
pub(super) const EMPTY_BATCH_GROUP: CpuExpertBatchGroup<'static> = CpuExpertBatchGroup {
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
pub(super) enum ColdMoeBackend {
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
        MoeWeightFormat::Mxfp8G32
            | MoeWeightFormat::Iq4Xs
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

    pub(super) fn backend(self) -> Result<ColdMoeBackend, EngineError> {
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

impl<'a> ColdExpertSource<'a> for HostColdLayerSource<'a> {
    fn cpu_view(&self, eid: usize) -> Result<CpuExpertView<'a>, EngineError> {
        let idx = self.bank_index(eid)?;
        let l = self.layout;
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
        let (w1_qw, w1_sc, w2_qw, w2_sc) = self.host.view_u8_planes(idx, self.layout)?;
        Ok(Mxfp4Relu2ExpertView {
            w1_qw,
            w1_sc,
            w2_qw,
            w2_sc,
        })
    }

    fn lowbit_view(&self, eid: usize) -> Result<LowBitExpertView<'a>, EngineError> {
        let idx = self.bank_index(eid)?;
        let [gu_qw, gu_sc, dn_qw, dn_sc] = self.host.view_raw_bytes_layout(idx, self.layout)?;
        Ok(LowBitExpertView {
            gate_up_qw: cast_slice(gu_qw),
            gate_up_sc: gu_sc,
            down_qw: cast_slice(dn_qw),
            down_sc: dn_sc,
        })
    }

    fn relu2_view(&self, eid: usize) -> Result<Relu2ExpertView<'a>, EngineError> {
        let idx = self.bank_index(eid)?;
        let [up_qw, up_sc, dn_qw, dn_sc] = self.host.view_raw_bytes_layout(idx, self.layout)?;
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
            let views = collect_expert_views(mlp_eids, |e| source.lowbit_view(e))?;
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
            let views = collect_expert_views(mlp_eids, |e| source.nvfp4_view(e))?;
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
