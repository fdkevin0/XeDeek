//! Unified MoE GPU kernel dispatch across all 5 [`ExpertQuant`] formats
//! (`W3A16G64`, `W4A16G128`, `W4A16G32Asym`, `Nvfp4G16`, `Mxfp4G32`) and all 3 activations
//! (`SwiGlu`, `GptOssSwiGlu`, `ClampedRelu2`).

use xedeek_core::ModelConfig;
use xedeek_l0::{
    ComputeSink, Event, KernelCatalog, L0Error, L0Result, MoeDownReduceArgs,
    MoeGroupedDownStage1Params, MoeGroupedGateUpParams, MoeKernels, MoeM1DownAccumParams,
    MoeM1GateUpParams, MoeRouter512PrefillParams, MoeRouter512Stage2MetaParams,
    MoeRouter512Stage2Params, MoeRouterStage1SharedGuParams, Mxfp4Kernels, Nvfp4Kernels,
};

use crate::causal_target::ExpertQuant;

use super::meta::GroupedHotMeta;
use super::packs::PREFILL_CHUNK_M;

/// Dispatch variant for [`Router512Dispatch::dispatch`].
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
    pub(crate) shared_gu: Option<MoeRouterStage1SharedGuParams>,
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
impl Router512Dispatch {
    fn prefill_params(&self, sm: i32) -> MoeRouter512PrefillParams {
        MoeRouter512PrefillParams {
            x: self.x,
            logits_scratch: self.router_logits,
            out_ids: self.out_ids,
            out_wts: self.out_wts,
            out_k_eff: self.out_keff.unwrap_or(0),
            shared_gate_w: self.shared_gate_w.unwrap_or(0),
            mlp_hc_post: self.hc_post.map_or(0, |(b, _)| b),
            out_shared_hc_post: self.shared_hc_post.unwrap_or(0),
            m: sm,
            num_experts: self.num_experts,
            hidden: self.hidden,
            top_k: self.top_k,
            moe_min_k: self.min_k,
            use_sigmoid: u32::from(self.use_sigmoid),
            norm_topk_prob: u32::from(self.norm_topk_prob),
            broadcast_mlp_post: u32::from(self.hc_post.is_some_and(|(_, dhc)| !dhc)),
            route_scale: self.route_scale,
            moe_top_p: self.top_p,
        }
    }

    fn meta_params(&self, d_slot_row: u64, dm: u64) -> MoeRouter512Stage2MetaParams {
        let b = self.prefill_params(self.m as i32);
        MoeRouter512Stage2MetaParams {
            x: b.x,
            logits_scratch: b.logits_scratch,
            out_ids: b.out_ids,
            out_wts: b.out_wts,
            out_k_eff: b.out_k_eff,
            shared_gate_w: b.shared_gate_w,
            mlp_hc_post: b.mlp_hc_post,
            out_shared_hc_post: b.out_shared_hc_post,
            slot_table_layer: d_slot_row,
            out_batch_meta: dm,
            num_experts: b.num_experts,
            hidden: b.hidden,
            top_k: b.top_k,
            moe_min_k: b.moe_min_k,
            use_sigmoid: b.use_sigmoid,
            norm_topk_prob: b.norm_topk_prob,
            broadcast_mlp_post: b.broadcast_mlp_post,
            route_scale: b.route_scale,
            moe_top_p: b.moe_top_p,
            pad: 0,
        }
    }

    fn stage2_params(
        &self,
        off: usize,
        slot_row: u64,
        hot_slots: u64,
        hot_wts: u64,
    ) -> MoeRouter512Stage2Params {
        let b = self.prefill_params(0);
        MoeRouter512Stage2Params {
            x: self.x + (off * (self.hidden as usize) * 2) as u64,
            logits_scratch: b.logits_scratch,
            out_ids: self.out_ids + (off * (self.top_k as usize) * 4) as u64,
            out_wts: self.out_wts + (off * (self.top_k as usize) * 4) as u64,
            out_k_eff: self.out_keff.map_or(0, |a| a + (off * 4) as u64),
            shared_gate_w: b.shared_gate_w,
            mlp_hc_post: self
                .hc_post
                .map_or(0, |(a, dhc)| if dhc { a + (off * 16) as u64 } else { a }),
            out_shared_hc_post: self.shared_hc_post.map_or(0, |a| a + (off * 16) as u64),
            slot_table_layer: slot_row,
            out_hot_slots: hot_slots,
            out_hot_wts: hot_wts,
            num_experts: b.num_experts,
            hidden: b.hidden,
            top_k: b.top_k,
            moe_min_k: b.moe_min_k,
            use_sigmoid: b.use_sigmoid,
            norm_topk_prob: b.norm_topk_prob,
            broadcast_mlp_post: b.broadcast_mlp_post,
            route_scale: b.route_scale,
            moe_top_p: b.moe_top_p,
            ..Default::default()
        }
    }
    /// Dispatch router stage-1/stage-2 across batch-meta, prefill, `M=1` hot-pack, and 8-token chunked paths.
    pub(crate) fn dispatch<S: ComputeSink + ?Sized>(
        &self,
        cat: &KernelCatalog,
        sink: &mut S,
    ) -> L0Result<()> {
        let moe = MoeKernels::new(cat);
        if let Router512Mode::BatchMeta { d_slot_row, dm } = self.mode {
            if (2..=4).contains(&self.m) {
                return moe.moe_router_512_topk_mb_with_batch_meta(
                    sink,
                    self.router_w,
                    self.router_bias,
                    &self.meta_params(d_slot_row, dm),
                    self.m as i32,
                    self.shared_gu.as_ref(),
                );
            }
        }
        if matches!(self.mode, Router512Mode::Chunked) && self.m > 8 && self.m <= PREFILL_CHUNK_M {
            return moe.moe_router_512_topk_prefill(
                sink,
                self.router_w,
                self.router_bias,
                &self.prefill_params(self.m as i32),
            );
        }
        let (slot_row, hot_slots, hot_wts) = match self.mode {
            Router512Mode::M1HotPack {
                d_slot_row,
                hot_slots,
                hot_wts,
            } => (d_slot_row, hot_slots, hot_wts),
            Router512Mode::Chunked | Router512Mode::BatchMeta { .. } => (0, 0, 0),
        };
        for off in (0..self.m).step_by(8) {
            let sm = (self.m - off).min(8) as i32;
            moe.moe_router_512_topk_with_hot_pack(
                sink,
                self.router_w,
                self.router_bias,
                &self.stage2_params(off, slot_row, hot_slots, hot_wts),
                sm,
                self.shared_gu.as_ref(),
            )?;
        }
        Ok(())
    }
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

fn unsupported(quant: ExpertQuant, act: MoeActivation) -> L0Error {
    L0Error::InvalidArgument(format!("unsupported MoE activation {act:?} for {quant:?}"))
}

impl M1MoeDispatch {
    #[inline]
    fn gu_params(&self, act_p0: f32, act_p1: f32) -> MoeM1GateUpParams {
        MoeM1GateUpParams {
            x: self.x,
            experts_qw: self.weights.gu_qw,
            experts_sc: self.weights.gu_sc,
            experts_global_scales: self.weights.gu_gs,
            experts_bias: self.biases.gu.unwrap_or(0),
            active_expert_ids: self.active_ids,
            out_mid: self.mid,
            inter: self.inter,
            act_p0,
            act_p1,
            ..Default::default()
        }
    }

    #[inline]
    fn dn_params(&self) -> MoeM1DownAccumParams {
        MoeM1DownAccumParams {
            x_mid: self.mid,
            experts_qw: self.weights.dn_qw,
            experts_sc: self.weights.dn_sc,
            experts_global_scales: self.weights.dn_gs,
            experts_bias: self.biases.dn.unwrap_or(0),
            active_expert_ids: self.active_ids,
            active_expert_weights: self.active_wts,
            residual_add: self.residual_add.unwrap_or(0),
            y: self.y,
            num_active: self.num_active,
            hidden: self.hidden,
            inter: self.inter,
            ..Default::default()
        }
    }
}

impl GroupedMoeDispatch {
    #[inline]
    fn gu_params(&self, act_p0: f32, act_p1: f32) -> MoeGroupedGateUpParams {
        MoeGroupedGateUpParams {
            x: self.io.x,
            experts_qw: self.weights.gu_qw,
            experts_sc: self.weights.gu_sc,
            experts_global_scales: self.weights.gu_gs,
            experts_bias: self.biases.gu.unwrap_or(0),
            group_slots: self.meta.slots,
            group_tok_cnt: self.meta.cnt,
            group_tok_ids: self.meta.tids,
            group_pair_ids: self.meta.pids,
            out_mid: self.io.mid,
            num_groups: self.meta.num_groups,
            group_stride: self.meta.group_stride,
            inter: self.inter,
            hidden: self.hidden,
            act_p0,
            act_p1,
            ..Default::default()
        }
    }

    #[inline]
    fn dn_params(&self) -> MoeGroupedDownStage1Params {
        MoeGroupedDownStage1Params {
            x_mid: self.io.mid,
            experts_qw: self.weights.dn_qw,
            experts_sc: self.weights.dn_sc,
            experts_global_scales: self.weights.dn_gs,
            experts_bias: self.biases.dn.unwrap_or(0),
            group_slots: self.meta.slots,
            group_tok_cnt: self.meta.cnt,
            group_pair_ids: self.meta.pids,
            group_tok_wts: self.meta.wts,
            pair_out_half: self.io.pair_out,
            num_groups: self.meta.num_groups,
            group_stride: self.meta.group_stride,
            hidden: self.hidden,
            inter: self.inter,
            ..Default::default()
        }
    }
}

/// Dispatches `M=1` MoE Gate+Up/Up projection + activation across all 5 [`ExpertQuant`]s.
pub(crate) fn dispatch_moe_gu_m1<S: ComputeSink + ?Sized>(
    cat: &KernelCatalog,
    sink: &mut S,
    d: &M1MoeDispatch,
) -> L0Result<()> {
    match (d.quants.0, d.activation) {
        (ExpertQuant::W3A16G64, MoeActivation::SwiGlu { gate_cap, up_cap }) => MoeKernels::new(cat)
            .moe_w3a16_gate_up_swiglu(
                sink,
                &d.gu_params(gate_cap, up_cap),
                (d.num_active, d.hidden),
                0,
                None,
                &[],
            ),
        (ExpertQuant::W4A16G128, MoeActivation::SwiGlu { gate_cap, up_cap }) => {
            MoeKernels::new(cat).moe_w4a16_gate_up_swiglu(
                sink,
                &d.gu_params(gate_cap, up_cap),
                d.num_active,
                d.hidden,
                0,
            )
        }
        (ExpertQuant::W4A16G32Asym, MoeActivation::SwiGlu { gate_cap, up_cap }) => {
            MoeKernels::new(cat).moe_w4a16_g32_asym_gate_up_swiglu(
                sink,
                &d.gu_params(gate_cap, up_cap),
                (d.num_active, d.hidden),
                0,
                None,
                &[],
            )
        }
        (ExpertQuant::Nvfp4G16, MoeActivation::SwiGlu { gate_cap, up_cap }) => {
            Nvfp4Kernels::new(cat).moe_nvfp4_gate_up_swiglu(
                sink,
                &d.gu_params(gate_cap, up_cap),
                (d.num_active, d.hidden),
                0,
                None,
                &[],
            )
        }
        (ExpertQuant::Mxfp4G32, MoeActivation::GptOssSwiGlu { alpha, limit }) => {
            Mxfp4Kernels::new(cat).moe_mxfp4_gate_up_swiglu(
                sink,
                &d.gu_params(alpha, limit),
                d.num_active,
                d.hidden,
                None,
                &[],
            )
        }
        (ExpertQuant::Mxfp4G32, MoeActivation::ClampedRelu2 { clamp_scale }) => {
            Mxfp4Kernels::new(cat).moe_mxfp4_up_relu2(
                sink,
                &d.gu_params(clamp_scale, 0.0),
                d.num_active,
                d.hidden,
                None,
                &[],
            )
        }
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
    let p = d.dn_params();
    match d.quants.1 {
        ExpertQuant::W3A16G64 => {
            if signal.is_some() {
                return Err(L0Error::InvalidArgument(
                    "moe_w3a16_down_accum does not support signal events".into(),
                ));
            }
            MoeKernels::new(cat).moe_w3a16_down_accum(sink, &p, 0)
        }
        ExpertQuant::W4A16G128 => {
            MoeKernels::new(cat).moe_w4a16_down_accum(sink, &p, d.w4_split_k, signal, &[])
        }
        ExpertQuant::W4A16G32Asym => {
            MoeKernels::new(cat).moe_w4a16_g32_asym_down_accum(sink, &p, d.w4_split_k, signal, &[])
        }
        ExpertQuant::Nvfp4G16 => {
            Nvfp4Kernels::new(cat).moe_nvfp4_down_accum(sink, &p, 0, signal, &[])
        }
        ExpertQuant::Mxfp4G32 => Mxfp4Kernels::new(cat).moe_mxfp4_down_accum(sink, &p, signal, &[]),
    }
}

/// Dispatches grouped MoE Gate+Up/Up + activation across all 5 [`ExpertQuant`]s.
pub(crate) fn dispatch_moe_gu_grouped<S: ComputeSink + ?Sized>(
    cat: &KernelCatalog,
    sink: &mut S,
    d: &GroupedMoeDispatch,
) -> L0Result<()> {
    match (d.quants.0, d.activation) {
        (ExpertQuant::Nvfp4G16, MoeActivation::SwiGlu { gate_cap, up_cap }) => Nvfp4Kernels::new(
            cat,
        )
        .moe_nvfp4_gate_up_swiglu_grouped(sink, &d.gu_params(gate_cap, up_cap), None, &[]),
        (ExpertQuant::W4A16G32Asym, MoeActivation::SwiGlu { gate_cap, up_cap }) => MoeKernels::new(
            cat,
        )
        .moe_w4a16_g32_asym_gate_up_swiglu_grouped(sink, &d.gu_params(gate_cap, up_cap), None, &[]),
        (
            ExpertQuant::W3A16G64 | ExpertQuant::W4A16G128,
            MoeActivation::SwiGlu { gate_cap, up_cap },
        ) => MoeKernels::new(cat).moe_gate_up_swiglu_grouped(
            sink,
            d.quants.0 == ExpertQuant::W3A16G64,
            &d.gu_params(gate_cap, up_cap),
        ),
        (ExpertQuant::Mxfp4G32, MoeActivation::GptOssSwiGlu { alpha, limit }) => Mxfp4Kernels::new(
            cat,
        )
        .moe_mxfp4_gate_up_swiglu_grouped(sink, &d.gu_params(alpha, limit), None, &[]),
        (ExpertQuant::Mxfp4G32, MoeActivation::ClampedRelu2 { clamp_scale }) => Mxfp4Kernels::new(
            cat,
        )
        .moe_mxfp4_up_relu2_grouped(sink, &d.gu_params(clamp_scale, 0.0), None, &[]),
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
    let s1 = d.dn_params();
    let r = MoeDownReduceArgs {
        pair_out_half: d.io.pair_out,
        tok_hot_cnt: d.meta.hcnt,
        tok_hot_pair_ids: d.meta.hpids,
        y: d.io.y,
        m: d.m,
        top_k: d.meta.tok_pair_stride,
        hidden: d.hidden,
        residual_add: d.io.residual_add,
    };
    match d.quants.1 {
        ExpertQuant::Nvfp4G16 => {
            Nvfp4Kernels::new(cat).moe_nvfp4_down_grouped_accum(sink, &s1, &r, signal, &[])
        }
        ExpertQuant::W4A16G32Asym => {
            MoeKernels::new(cat).moe_w4a16_g32_asym_down_grouped_accum(sink, &s1, &r, signal, &[])
        }
        ExpertQuant::W3A16G64 | ExpertQuant::W4A16G128 => {
            if signal.is_some() {
                return Err(L0Error::InvalidArgument(
                    "moe_down_grouped_accum does not support signal events".into(),
                ));
            }
            MoeKernels::new(cat).moe_down_grouped_accum(
                sink,
                d.quants.1 == ExpertQuant::W3A16G64,
                &s1,
                &r,
            )
        }
        ExpertQuant::Mxfp4G32 => {
            Mxfp4Kernels::new(cat).moe_mxfp4_down_grouped_accum(sink, &s1, &r, signal, &[])
        }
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
        dispatch_grouped_moe_pair, dispatch_m1_moe_pair, dispatch_moe_gu_m1, GroupedMoeDispatch,
        GroupedMoeIo, HotExpertAddrs, HotExpertBiases, M1MoeDispatch, MoeActivation,
        Router512Dispatch,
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
        router.dispatch(&cat, &mut sink).unwrap();
        let after_m1 = sink.launch_count();
        assert!(after_m1 > before);
        Router512Dispatch { m: 32, ..router }
            .dispatch(&cat, &mut sink)
            .unwrap();
        assert!(sink.launch_count() > after_m1);
    }
}
