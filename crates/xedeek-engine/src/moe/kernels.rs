//! Unified MoE GPU kernel dispatch across all 5 [`ExpertQuant`] formats
//! (`W3A16G64`, `W4A16G128`, `W4A16G32Asym`, `Nvfp4G16`, `Mxfp4G32`) and all 3 activations
//! (`SwiGlu`, `GptOssSwiGlu`, `ClampedRelu2`).

use xedeek_core::ModelConfig;
use xedeek_l0::{
    ComputeSink, Event, KernelCatalog, L0Error, L0Result, MoeDownReduceArgs, MoeKernels,
    Mxfp4Kernels, Nvfp4Kernels,
};

use crate::causal_target::ExpertQuant;

use super::meta::GroupedHotMeta;
use super::packs::PREFILL_CHUNK_M;

/// Dispatch variant for [`dispatch_router_512_topk`].
#[derive(Debug, Clone, Copy, Default)]
pub(crate) enum Router512Mode {
    /// Chunked prefill (`8 < m <= 512`) or 8-token batched routing without hot-pack/batch-meta.
    #[default]
    Chunked,
    /// `M=1` fused router + device hot-slot pack (`hot_slots`, `hot_wts`).
    M1HotPack {
        d_slot_row: u64,
        hot_slots: u64,
        hot_wts: u64,
    },
    /// `M=2..=4` fused router + device batch hot metadata (`dm`).
    BatchMeta { d_slot_row: u64, dm: u64 },
}

/// Configuration for 512-expert router top-K dispatch (`m <= 8` batched, `M=1` hot-pack,
/// `M=2..=4` batch-meta, or `m <= 512` prefill).
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct Router512Dispatch {
    pub(crate) x: u64,
    pub(crate) router_w: u64,
    pub(crate) router_bias: Option<u64>,
    pub(crate) router_logits: u64,
    pub(crate) out_ids: u64,
    pub(crate) out_wts: u64,
    pub(crate) out_keff: Option<u64>,
    pub(crate) num_experts: i32,
    pub(crate) hidden: i32,
    pub(crate) top_k: i32,
    pub(crate) m: usize,
    pub(crate) use_sigmoid: bool,
    pub(crate) norm_topk_prob: bool,
    pub(crate) route_scale: f32,
    pub(crate) top_p: f32,
    pub(crate) min_k: i32,
    pub(crate) shared_gate_w: Option<u64>,
    /// Optional `(base_addr, is_dynamic_hc)` for Hyper-Connections post weights.
    pub(crate) hc_post: Option<(u64, bool)>,
    pub(crate) shared_hc_post: Option<u64>,
    pub(crate) shared_gu: Option<crate::kernels::SharedGuFusedArgs>,
    pub(crate) mode: Router512Mode,
}

impl Router512Dispatch {
    #[must_use]
    pub(crate) fn from_config(cfg: &ModelConfig) -> Self {
        Self {
            num_experts: cfg.num_experts as i32,
            hidden: cfg.hidden_size as i32,
            top_k: cfg.num_experts_per_tok as i32,
            use_sigmoid: cfg.router_use_sigmoid,
            norm_topk_prob: cfg.norm_topk_prob,
            route_scale: cfg.route_scale,
            top_p: 1.0,
            min_k: cfg.num_experts_per_tok as i32,
            ..Self::default()
        }
    }
}

/// Dispatches 512-expert top-K routing across prefill (`8 < m <= 512`), `M=2..=4` fused batch-meta,
/// `M=1` fused hot-pack, and 8-token chunked paths.
pub(crate) fn dispatch_router_512_topk<S: ComputeSink + ?Sized>(
    cat: &KernelCatalog,
    sink: &mut S,
    d: &Router512Dispatch,
) -> L0Result<()> {
    let bcast = d.hc_post.is_some_and(|(_, dhc)| !dhc);
    macro_rules! call_router {
        ($fn:ident, $x:expr, $oi:expr, $ow:expr, $ok:expr, $po:expr, $sp:expr, $($tail:expr),+) => {
            crate::kernels::$fn(
                cat, sink, $x, d.router_w, d.router_bias, d.router_logits, $oi, $ow, $ok,
                d.num_experts, d.hidden, d.top_k, d.use_sigmoid, d.norm_topk_prob, d.route_scale,
                d.top_p, d.min_k, d.shared_gate_w, $po, $sp, $($tail),+
            )
        };
    }
    if let Router512Mode::BatchMeta { d_slot_row, dm } = d.mode {
        if (2..=4).contains(&d.m) {
            return call_router!(
                moe_router_512_topk_mb_with_batch_meta,
                d.x,
                d.out_ids,
                d.out_wts,
                d.out_keff,
                d.hc_post.map(|(b, _)| b),
                d.shared_hc_post,
                bcast,
                d_slot_row,
                dm,
                d.shared_gu,
                d.m as i32
            );
        }
    }
    let prefill = matches!(d.mode, Router512Mode::Chunked) && d.m > 8 && d.m <= PREFILL_CHUNK_M;
    let step = if prefill { d.m } else { 8 };
    let (slot_row, hot_slots, hot_wts) = match d.mode {
        Router512Mode::M1HotPack {
            d_slot_row,
            hot_slots,
            hot_wts,
        } => (Some(d_slot_row), Some(hot_slots), Some(hot_wts)),
        Router512Mode::Chunked | Router512Mode::BatchMeta { .. } => (None, None, None),
    };
    for off in (0..d.m).step_by(step) {
        let sm = (d.m - off).min(step) as i32;
        let x = d.x + (off * (d.hidden as usize) * 2) as u64;
        let oi = d.out_ids + (off * (d.top_k as usize) * 4) as u64;
        let ow = d.out_wts + (off * (d.top_k as usize) * 4) as u64;
        let ok = d.out_keff.map(|b| b + (off * 4) as u64);
        let po = d
            .hc_post
            .map(|(b, dhc)| if dhc { b + (off * 16) as u64 } else { b });
        let sp = d.shared_hc_post.map(|b| b + (off * 16) as u64);
        if prefill {
            call_router!(
                moe_router_512_topk_prefill,
                x,
                oi,
                ow,
                ok,
                po,
                sp,
                sm,
                bcast
            )?;
        } else {
            call_router!(
                moe_router_512_topk_with_hot_pack,
                x,
                oi,
                ow,
                ok,
                po,
                sp,
                sm,
                bcast,
                slot_row,
                hot_slots,
                hot_wts,
                d.shared_gu
            )?;
        }
    }
    Ok(())
}

/// Static zero-cost MoE gate/up activation specification.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) enum MoeActivation {
    /// Standard SwiGLU with optional tanh softcaps (`0.0` disables cap).
    SwiGlu { gate_cap: f32, up_cap: f32 },
    /// GPT-OSS clamped SwiGLU (`alpha = 1.702`, `limit = 7.0`).
    GptOssSwiGlu { alpha: f32, limit: f32 },
    /// Non-gated clamped squared-ReLU (`NemoChonk`).
    ClampedRelu2 { clamp_scale: f32 },
}

impl Default for MoeActivation {
    fn default() -> Self {
        Self::SwiGlu {
            gate_cap: 0.0,
            up_cap: 0.0,
        }
    }
}

/// Optional per-expert FP16 bias pointers for MoE gate+up and down projections.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct HotExpertBiases {
    pub(crate) gu: Option<u64>,
    pub(crate) dn: Option<u64>,
}

/// Flat device addresses for one layer's hot-expert weight planes.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct HotExpertAddrs {
    pub(crate) gu_qw: u64,
    pub(crate) gu_sc: u64,
    pub(crate) gu_gs: u64,
    pub(crate) dn_qw: u64,
    pub(crate) dn_sc: u64,
    pub(crate) dn_gs: u64,
}

/// I/O device buffer addresses for a grouped MoE Gate/Up + Down dispatch pair.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct GroupedMoeIo {
    pub(crate) x: u64,
    pub(crate) mid: u64,
    pub(crate) pair_out: u64,
    pub(crate) y: u64,
    pub(crate) residual_add: Option<u64>,
}

/// Complete specification for an `M=1` MoE Gate/Up + Down dispatch.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct M1MoeDispatch {
    pub(crate) quants: (ExpertQuant, ExpertQuant),
    pub(crate) activation: MoeActivation,
    pub(crate) weights: HotExpertAddrs,
    pub(crate) biases: HotExpertBiases,
    pub(crate) x: u64,
    pub(crate) mid: u64,
    pub(crate) y: u64,
    pub(crate) active_ids: u64,
    pub(crate) active_wts: u64,
    pub(crate) num_active: i32,
    pub(crate) hidden: i32,
    pub(crate) inter: i32,
    pub(crate) residual_add: Option<u64>,
    pub(crate) w4_split_k: i32,
}

/// Complete specification for a grouped MoE Gate/Up + Down dispatch.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct GroupedMoeDispatch {
    pub(crate) quants: (ExpertQuant, ExpertQuant),
    pub(crate) activation: MoeActivation,
    pub(crate) weights: HotExpertAddrs,
    pub(crate) biases: HotExpertBiases,
    pub(crate) meta: GroupedHotMeta,
    pub(crate) io: GroupedMoeIo,
    pub(crate) m: i32,
    pub(crate) hidden: i32,
    pub(crate) inter: i32,
}

macro_rules! m1_args {
    (gu $ty:ident, $d:expr, $($f:tt)*) => {
        xedeek_l0::$ty { x: $d.x, experts_qw: $d.weights.gu_qw, active_expert_ids: $d.active_ids, out_mid: $d.mid, num_active: $d.num_active, inter: $d.inter, hidden: $d.hidden, $($f)* }
    };
    (dn $ty:ident, $d:expr, $($f:tt)*) => {
        xedeek_l0::$ty { x_mid: $d.mid, experts_qw: $d.weights.dn_qw, active_expert_ids: $d.active_ids, active_expert_weights: $d.active_wts, y: $d.y, num_active: $d.num_active, hidden: $d.hidden, inter: $d.inter, residual_add: $d.residual_add, $($f)* }
    };
}

macro_rules! grp_args {
    (gu $ty:ident, $d:expr, $($f:tt)*) => {
        xedeek_l0::$ty { x: $d.io.x, experts_qw: $d.weights.gu_qw, groups: $d.meta.group_bufs(), out_mid: $d.io.mid, num_groups: $d.meta.num_groups, group_stride: $d.meta.group_stride, inter: $d.inter, hidden: $d.hidden, $($f)* }
    };
    (dn $ty:ident, $d:expr, $($f:tt)*) => {
        xedeek_l0::$ty { x_mid: $d.io.mid, experts_qw: $d.weights.dn_qw, groups: $d.meta.group_bufs(), pair_out_half: $d.io.pair_out, num_groups: $d.meta.num_groups, group_stride: $d.meta.group_stride, hidden: $d.hidden, inter: $d.inter, $($f)* }
    };
}

fn unsupported(quant: ExpertQuant, act: MoeActivation) -> L0Error {
    L0Error::InvalidArgument(format!("unsupported MoE activation {act:?} for {quant:?}"))
}

impl M1MoeDispatch {
    fn mxfp4_gu<S: ComputeSink + ?Sized>(&self, cat: &KernelCatalog, sink: &mut S) -> L0Result<()> {
        let k = Mxfp4Kernels::new(cat);
        match self.activation {
            MoeActivation::GptOssSwiGlu { alpha, limit } => {
                let a = m1_args!(gu MoeMxfp4GateUpArgs, self, experts_sc: self.weights.gu_sc, experts_bias: self.biases.gu, alpha, limit);
                k.moe_mxfp4_gate_up_swiglu(sink, &a, None, &[])
            }
            MoeActivation::ClampedRelu2 { clamp_scale } => {
                let a = m1_args!(gu MoeMxfp4UpRelu2Args, self, experts_sc: self.weights.gu_sc, clamp_scale);
                k.moe_mxfp4_up_relu2(sink, &a, None, &[])
            }
            act @ MoeActivation::SwiGlu { .. } => Err(unsupported(ExpertQuant::Mxfp4G32, act)),
        }
    }

    fn nvfp4_gu<S: ComputeSink + ?Sized>(
        &self,
        cat: &KernelCatalog,
        sink: &mut S,
        (gate_cap, up_cap): (f32, f32),
    ) -> L0Result<()> {
        let a = m1_args!(gu MoeNvfp4GateUpArgs, self, experts_sc: self.weights.gu_sc, experts_global_scales: self.weights.gu_gs, gate_cap, up_cap, split_k: 0);
        Nvfp4Kernels::new(cat).moe_nvfp4_gate_up_swiglu(sink, &a, None, &[])
    }

    fn w4_dn<S: ComputeSink + ?Sized>(
        &self,
        cat: &KernelCatalog,
        sink: &mut S,
        asym: bool,
        sig: Option<&Event>,
    ) -> L0Result<()> {
        let k = MoeKernels::new(cat);
        if asym {
            let a = m1_args!(dn MoeW4a16G32AsymDownAccumArgs, self, experts_sm: self.weights.dn_sc, split_k: self.w4_split_k);
            k.moe_w4a16_g32_asym_down_accum(sink, &a, sig, &[])
        } else {
            let a = m1_args!(dn MoeW4a16DownAccumArgs, self, experts_sc: self.weights.dn_sc, split_k: self.w4_split_k);
            k.moe_w4a16_down_accum(sink, &a, sig, &[])
        }
    }

    fn nvfp4_dn<S: ComputeSink + ?Sized>(
        &self,
        cat: &KernelCatalog,
        sink: &mut S,
        sig: Option<&Event>,
    ) -> L0Result<()> {
        let a = m1_args!(dn MoeNvfp4DownAccumArgs, self, experts_sc: self.weights.dn_sc, experts_global_scales: self.weights.dn_gs, split_k: 0);
        Nvfp4Kernels::new(cat).moe_nvfp4_down_accum(sink, &a, sig, &[])
    }

    fn mxfp4_dn<S: ComputeSink + ?Sized>(
        &self,
        cat: &KernelCatalog,
        sink: &mut S,
        sig: Option<&Event>,
    ) -> L0Result<()> {
        let a = m1_args!(dn MoeMxfp4DownAccumArgs, self, experts_sc: self.weights.dn_sc, experts_bias: self.biases.dn);
        Mxfp4Kernels::new(cat).moe_mxfp4_down_accum(sink, &a, sig, &[])
    }
}

impl GroupedMoeDispatch {
    fn mxfp4_gu<S: ComputeSink + ?Sized>(&self, cat: &KernelCatalog, sink: &mut S) -> L0Result<()> {
        let k = Mxfp4Kernels::new(cat);
        match self.activation {
            MoeActivation::GptOssSwiGlu { alpha, limit } => {
                let a = grp_args!(gu MoeMxfp4GateUpGroupedArgs, self, experts_sc: self.weights.gu_sc, experts_bias: self.biases.gu, alpha, limit);
                k.moe_mxfp4_gate_up_swiglu_grouped(sink, &a, None, &[])
            }
            MoeActivation::ClampedRelu2 { clamp_scale } => {
                let a = grp_args!(gu MoeMxfp4UpRelu2GroupedArgs, self, experts_sc: self.weights.gu_sc, clamp_scale);
                k.moe_mxfp4_up_relu2_grouped(sink, &a, None, &[])
            }
            act @ MoeActivation::SwiGlu { .. } => Err(unsupported(ExpertQuant::Mxfp4G32, act)),
        }
    }

    fn nvfp4_gu<S: ComputeSink + ?Sized>(
        &self,
        cat: &KernelCatalog,
        sink: &mut S,
        (gate_cap, up_cap): (f32, f32),
    ) -> L0Result<()> {
        let a = grp_args!(gu MoeNvfp4GateUpGroupedArgs, self, experts_sc: self.weights.gu_sc, experts_global_scales: self.weights.gu_gs, gate_cap, up_cap);
        Nvfp4Kernels::new(cat).moe_nvfp4_gate_up_swiglu_grouped(sink, &a, None, &[])
    }

    fn w4_asym_gu<S: ComputeSink + ?Sized>(
        &self,
        cat: &KernelCatalog,
        sink: &mut S,
        (gate_cap, up_cap): (f32, f32),
    ) -> L0Result<()> {
        let a = grp_args!(gu MoeW4a16G32AsymGateUpGroupedArgs, self, experts_sm: self.weights.gu_sc, gate_cap, up_cap);
        MoeKernels::new(cat).moe_w4a16_g32_asym_gate_up_swiglu_grouped(sink, &a, None, &[])
    }

    fn nvfp4_dn<S: ComputeSink + ?Sized>(
        &self,
        cat: &KernelCatalog,
        sink: &mut S,
        r: &MoeDownReduceArgs,
        sig: Option<&Event>,
    ) -> L0Result<()> {
        let s1 = grp_args!(dn MoeNvfp4DownGroupedStage1Args, self, experts_sc: self.weights.dn_sc, experts_global_scales: self.weights.dn_gs);
        Nvfp4Kernels::new(cat).moe_nvfp4_down_grouped_accum(sink, &s1, r, sig, &[])
    }

    fn w4_asym_dn<S: ComputeSink + ?Sized>(
        &self,
        cat: &KernelCatalog,
        sink: &mut S,
        r: &MoeDownReduceArgs,
        sig: Option<&Event>,
    ) -> L0Result<()> {
        let s1 = grp_args!(dn MoeW4a16G32AsymDownGroupedStage1Args, self, experts_sm: self.weights.dn_sc);
        MoeKernels::new(cat).moe_w4a16_g32_asym_down_grouped_accum(sink, &s1, r, sig, &[])
    }

    fn mxfp4_dn<S: ComputeSink + ?Sized>(
        &self,
        cat: &KernelCatalog,
        sink: &mut S,
        r: &MoeDownReduceArgs,
        sig: Option<&Event>,
    ) -> L0Result<()> {
        let s1 = grp_args!(dn MoeMxfp4DownGroupedStage1Args, self, experts_sc: self.weights.dn_sc, experts_bias: self.biases.dn);
        Mxfp4Kernels::new(cat).moe_mxfp4_down_grouped_accum(sink, &s1, r, sig, &[])
    }
}

/// Dispatches `M=1` MoE Gate+Up/Up projection + activation across all 5 [`ExpertQuant`]s.
pub(crate) fn dispatch_moe_gu_m1<S: ComputeSink + ?Sized>(
    cat: &KernelCatalog,
    sink: &mut S,
    d: &M1MoeDispatch,
) -> L0Result<()> {
    let w = d.weights;
    match (d.quants.0, d.activation) {
        (ExpertQuant::W3A16G64, MoeActivation::SwiGlu { gate_cap, up_cap }) => {
            let a = m1_args!(gu MoeW3a16GateUpArgs, d, experts_sc: w.gu_sc, gate_cap, up_cap, split_k: 0);
            MoeKernels::new(cat).moe_w3a16_gate_up_swiglu(sink, &a, None, &[])
        }
        (ExpertQuant::W4A16G128, MoeActivation::SwiGlu { gate_cap, up_cap }) => {
            crate::kernels::moe_w4a16_gate_up_swiglu(
                cat,
                sink,
                d.x,
                w.gu_qw,
                w.gu_sc,
                d.active_ids,
                d.mid,
                d.num_active,
                d.inter,
                d.hidden,
                gate_cap,
                up_cap,
                0,
            )
        }
        (ExpertQuant::W4A16G32Asym, MoeActivation::SwiGlu { gate_cap, up_cap }) => {
            let a = m1_args!(gu MoeW4a16G32AsymGateUpArgs, d, experts_sm: w.gu_sc, gate_cap, up_cap, split_k: 0);
            MoeKernels::new(cat).moe_w4a16_g32_asym_gate_up_swiglu(sink, &a, None, &[])
        }
        (ExpertQuant::Nvfp4G16, MoeActivation::SwiGlu { gate_cap, up_cap }) => {
            d.nvfp4_gu(cat, sink, (gate_cap, up_cap))
        }
        (ExpertQuant::Mxfp4G32, _) => d.mxfp4_gu(cat, sink),
        (q, act) => Err(unsupported(q, act)),
    }
}

/// Dispatches `M=1` MoE Down+Accum across all 5 [`ExpertQuant`]s.
pub(crate) fn dispatch_moe_dn_m1<S: ComputeSink + ?Sized>(
    cat: &KernelCatalog,
    sink: &mut S,
    d: &M1MoeDispatch,
    signal: Option<&Event>,
) -> L0Result<()> {
    match d.quants.1 {
        ExpertQuant::W3A16G64 => {
            if signal.is_some() {
                return Err(L0Error::InvalidArgument(
                    "moe_w3a16_down_accum does not support signal events".into(),
                ));
            }
            crate::kernels::moe_w3a16_down_accum(
                cat,
                sink,
                d.mid,
                d.weights.dn_qw,
                d.weights.dn_sc,
                d.active_ids,
                d.active_wts,
                d.y,
                d.num_active,
                d.hidden,
                d.inter,
                d.residual_add,
                0,
            )
        }
        ExpertQuant::W4A16G128 | ExpertQuant::W4A16G32Asym => {
            d.w4_dn(cat, sink, d.quants.1 == ExpertQuant::W4A16G32Asym, signal)
        }
        ExpertQuant::Nvfp4G16 => d.nvfp4_dn(cat, sink, signal),
        ExpertQuant::Mxfp4G32 => d.mxfp4_dn(cat, sink, signal),
    }
}

/// Dispatches grouped MoE Gate+Up/Up + activation across all 5 [`ExpertQuant`]s.
pub(crate) fn dispatch_moe_gu_grouped<S: ComputeSink + ?Sized>(
    cat: &KernelCatalog,
    sink: &mut S,
    d: &GroupedMoeDispatch,
) -> L0Result<()> {
    let (w, m) = (d.weights, d.meta);
    match (d.quants.0, d.activation) {
        (ExpertQuant::Nvfp4G16, MoeActivation::SwiGlu { gate_cap, up_cap }) => {
            d.nvfp4_gu(cat, sink, (gate_cap, up_cap))
        }
        (ExpertQuant::W4A16G32Asym, MoeActivation::SwiGlu { gate_cap, up_cap }) => {
            d.w4_asym_gu(cat, sink, (gate_cap, up_cap))
        }
        (
            ExpertQuant::W3A16G64 | ExpertQuant::W4A16G128,
            MoeActivation::SwiGlu { gate_cap, up_cap },
        ) => crate::kernels::moe_gate_up_swiglu_grouped(
            cat,
            sink,
            d.quants.0 == ExpertQuant::W3A16G64,
            d.io.x,
            w.gu_qw,
            w.gu_sc,
            m.slots,
            m.cnt,
            m.tids,
            m.pids,
            d.io.mid,
            m.num_groups,
            d.inter,
            d.hidden,
            gate_cap,
            up_cap,
        ),
        (ExpertQuant::Mxfp4G32, _) => d.mxfp4_gu(cat, sink),
        (q, act) => Err(unsupported(q, act)),
    }
}

/// Dispatches grouped MoE Down+Accum across all 5 [`ExpertQuant`]s.
pub(crate) fn dispatch_moe_dn_grouped<S: ComputeSink + ?Sized>(
    cat: &KernelCatalog,
    sink: &mut S,
    d: &GroupedMoeDispatch,
    signal: Option<&Event>,
) -> L0Result<()> {
    let (w, m) = (d.weights, d.meta);
    let r = MoeDownReduceArgs {
        pair_out_half: d.io.pair_out,
        tok_hot_cnt: m.hcnt,
        tok_hot_pair_ids: m.hpids,
        y: d.io.y,
        m: d.m,
        top_k: m.tok_pair_stride,
        hidden: d.hidden,
        residual_add: d.io.residual_add,
    };
    match d.quants.1 {
        ExpertQuant::Nvfp4G16 => d.nvfp4_dn(cat, sink, &r, signal),
        ExpertQuant::W4A16G32Asym => d.w4_asym_dn(cat, sink, &r, signal),
        ExpertQuant::W3A16G64 | ExpertQuant::W4A16G128 => {
            if signal.is_some() {
                return Err(L0Error::InvalidArgument(
                    "moe_down_grouped_accum does not support signal events".into(),
                ));
            }
            crate::kernels::moe_down_grouped_accum(
                cat,
                sink,
                d.quants.1 == ExpertQuant::W3A16G64,
                d.io.mid,
                w.dn_qw,
                w.dn_sc,
                m.slots,
                m.cnt,
                m.pids,
                m.wts,
                m.hcnt,
                m.hpids,
                d.io.pair_out,
                d.io.y,
                d.m,
                m.tok_pair_stride,
                m.num_groups,
                d.hidden,
                d.inter,
                d.io.residual_add,
            )
        }
        ExpertQuant::Mxfp4G32 => d.mxfp4_dn(cat, sink, &r, signal),
    }
}

/// Dispatches both `M=1` Gate/Up and `M=1` Down+Accum in one call.
pub(crate) fn dispatch_m1_moe_pair<S: ComputeSink + ?Sized>(
    cat: &KernelCatalog,
    sink: &mut S,
    d: &M1MoeDispatch,
    signal: Option<&Event>,
) -> L0Result<()> {
    dispatch_moe_gu_m1(cat, sink, d)?;
    dispatch_moe_dn_m1(cat, sink, d, signal)
}

/// Dispatches both grouped Gate/Up and grouped Down+Accum in one call.
pub(crate) fn dispatch_grouped_moe_pair<S: ComputeSink + ?Sized>(
    cat: &KernelCatalog,
    sink: &mut S,
    d: &GroupedMoeDispatch,
    signal: Option<&Event>,
) -> L0Result<()> {
    dispatch_moe_gu_grouped(cat, sink, d)?;
    dispatch_moe_dn_grouped(cat, sink, d, signal)
}

#[cfg(test)]
mod tests {
    use super::{
        dispatch_grouped_moe_pair, dispatch_m1_moe_pair, dispatch_moe_gu_m1,
        dispatch_router_512_topk, GroupedMoeDispatch, GroupedMoeIo, HotExpertAddrs,
        HotExpertBiases, M1MoeDispatch, MoeActivation, Router512Dispatch,
    };
    use crate::causal_target::ExpertQuant;
    use crate::moe::meta::GroupedHotMeta;
    use xedeek_l0::{KernelCatalog, RecordingComputeSink};

    #[test]
    fn mxfp4_dispatch_handles_gpt_oss_swiglu_and_nemochonk_relu2() {
        let cat = KernelCatalog::mock_all();
        let mut sink = RecordingComputeSink::new();
        let weights = HotExpertAddrs {
            gu_qw: 0x10,
            gu_sc: 0x20,
            dn_qw: 0x30,
            dn_sc: 0x40,
            ..Default::default()
        };
        let m1 = M1MoeDispatch {
            quants: (ExpertQuant::Mxfp4G32, ExpertQuant::Mxfp4G32),
            activation: MoeActivation::GptOssSwiGlu {
                alpha: 1.702,
                limit: 7.0,
            },
            weights,
            biases: HotExpertBiases {
                gu: Some(0x90),
                dn: Some(0x98),
            },
            x: 0x50,
            mid: 0x60,
            y: 0x80,
            active_ids: 0xA0,
            active_wts: 0xA8,
            num_active: 4,
            hidden: 256,
            inter: 256,
            residual_add: Some(0x80),
            ..Default::default()
        };
        dispatch_m1_moe_pair(&cat, &mut sink, &m1, None).unwrap();
        let grp = GroupedMoeDispatch {
            quants: m1.quants,
            activation: MoeActivation::ClampedRelu2 { clamp_scale: 16.0 },
            weights,
            meta: GroupedHotMeta::from_batch_meta_addr(0x1000, 4, 4),
            io: GroupedMoeIo {
                x: 0x50,
                mid: 0x60,
                pair_out: 0x70,
                y: 0x80,
                residual_add: Some(0x80),
            },
            m: 4,
            hidden: 256,
            inter: 256,
            ..Default::default()
        };
        dispatch_grouped_moe_pair(&cat, &mut sink, &grp, None).unwrap();
        assert_eq!(sink.launch_count(), 5);
        assert!(dispatch_moe_gu_m1(
            &cat,
            &mut sink,
            &M1MoeDispatch {
                quants: (ExpertQuant::W4A16G128, ExpertQuant::W4A16G128),
                activation: MoeActivation::ClampedRelu2 { clamp_scale: 16.0 },
                ..m1
            }
        )
        .is_err());

        let router = Router512Dispatch {
            x: 0x100,
            router_w: 0x200,
            router_logits: 0x300,
            out_ids: 0x400,
            out_wts: 0x500,
            out_keff: Some(0x600),
            num_experts: 128,
            hidden: 2048,
            top_k: 8,
            m: 1,
            norm_topk_prob: true,
            route_scale: 1.0,
            top_p: 1.0,
            min_k: 8,
            ..Router512Dispatch::default()
        };
        let before = sink.launch_count();
        dispatch_router_512_topk(&cat, &mut sink, &router).unwrap();
        let after_m1 = sink.launch_count();
        assert!(after_m1 > before);
        dispatch_router_512_topk(&cat, &mut sink, &Router512Dispatch { m: 32, ..router }).unwrap();
        assert!(sink.launch_count() > after_m1);
    }
}
