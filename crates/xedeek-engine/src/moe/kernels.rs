//! Unified MoE GPU kernel dispatch across all 5 [`ExpertQuant`] formats
//! (`W3A16G64`, `W4A16G128`, `W4A16G32Asym`, `Nvfp4G16`, `Mxfp4G32`) and all 3 activations
//! (`SwiGlu`, `GptOssSwiGlu`, `ClampedRelu2`).

use xedeek_core::ModelConfig;
use xedeek_gpu::{
    ComputeSink, DenseQuantKernels, DeviceArena, Event, KernelCatalog, L0Error, L0Result,
    LowBitKernels, MoeDownReduceArgs, MoeDownReduceHcInjectParams, MoeGroupedDownStage1Params,
    MoeGroupedGateUpParams, MoeKernels, MoeM1DownAccumParams, MoeM1GateUpParams,
    MoeRouter512Stage2Params, MoeRouterStage1SharedGuParams, MoeW4a16DownAccumHcInjectParams,
    Mxfp4Kernels, Nvfp4Kernels,
};

use crate::causal_target::{DenseNvfp4SeqBuf, DevSlice, ExpertQuant, MAX_VERIFY_M};
use crate::linear_dispatch::{dispatch_shared_gu_silu, LinearWeight, WeightQuant};
use crate::telemetry::op_profiler::{
    OP_TAG_MOE_ROUTER_PACK, OP_TAG_MOE_W3_GU, OP_TAG_MOE_W4_DN, OP_TAG_SHARED_EXPERT,
};
use crate::EngineError;

use super::meta::{
    build_batch_hot_meta_dev, try_build_resident_prefill_meta_dev, GroupedHotMeta, MoeMetaTarget,
};
use super::packs::{
    BATCH_ROUTED_KEFF_OFF, BATCH_ROUTED_WTS_OFF, MAX_ROUTED_EXPERTS_CAP, PREFILL_CHUNK_M,
};

const MAX_FUSED_ROUTER_SHARED_INTER: i32 = 1024;

/// Returns whether a layer's shared expert can fuse its Gate+Up projection into Router512 Stage 1.
#[must_use]
pub(crate) const fn supports_fused_router_shared_gu(
    has_shared: bool,
    q: WeightQuant,
    h: i32,
    si: i32,
    ne: i32,
) -> bool {
    has_shared
        && matches!(q, WeightQuant::W4A16G128)
        && h >= 2048
        && (h % 128) == 0
        && si > 0
        && si <= MAX_FUSED_ROUTER_SHARED_INTER
        && (si % 16) == 0
        && ne > 0
        && ne <= 512
}

/// Device weight slices for an optional MoE shared expert (`gate_up`, `down`, optional sigmoid gate).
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
    /// Dispatches optional shared-expert Gate+Up+SiLU and Down projections on `sink`.
    pub(crate) fn dispatch<S: ComputeSink + ?Sized>(
        &self,
        (cat, w_arena, ws_arena): (&KernelCatalog, &DeviceArena, &mut DeviceArena),
        sink: &mut S,
        s: &PackedLayerStep<'_>,
        (skip_gu, skip_dn): (bool, bool),
    ) -> Result<(), EngineError> {
        if skip_gu && skip_dn {
            return Ok(());
        }
        sink.set_profile_tag(OP_TAG_SHARED_EXPERT);
        let (m, h, si) = (
            s.m as i32,
            s.cfg.hidden_size as i32,
            s.cfg.moe.shared_inter.max(128) as i32,
        );
        if !skip_gu {
            dispatch_shared_gu_silu(
                cat,
                sink,
                self.gu_quant,
                s.io.norm.addr(),
                self.gu_w.addr(),
                self.gu_s.addr(),
                self.gu_gs.addr(),
                s.nvfp4_seq,
                s.io.shared_mid.addr(),
                m,
                si,
                h,
            )?;
        }
        if !skip_dn {
            if !skip_gu {
                sink.append_barrier()?;
            }
            let io = (s.io.shared_mid, s.io.shared_out);
            self.dn.linear_f16(cat, sink, w_arena, ws_arena, io, m)?;
        }
        Ok(())
    }
}

/// Per-layer operands for packed-route MoE dispatch (`Router512` + shared expert + hot MoE).
pub(crate) struct PackedLayerStep<'a> {
    pub(crate) cfg: &'a ModelConfig,
    pub(crate) layer: usize,
    pub(crate) m: usize,
    pub(crate) quants: (ExpertQuant, ExpertQuant),
    pub(crate) hot_addrs: HotExpertAddrs,
    pub(crate) shared: Option<&'a SharedExpertWeights>,
    pub(crate) router_w: u64,
    pub(crate) router_bias: Option<u64>,
    pub(crate) router_logits: u64,
    pub(crate) nvfp4_seq: Option<&'a DenseNvfp4SeqBuf>,
    pub(crate) io: PackedMoeIo,
    pub(crate) hc_post: Option<(u64, bool)>,
    pub(crate) hc_plan: Option<HcDownInjectPlan>,
    pub(crate) moe_top_p: f32,
    pub(crate) moe_min_k: i32,
}

/// Target pack layout and fusion flags for [`Router512Dispatch::dispatch_routed`].
#[derive(Clone, Copy)]
pub(crate) enum RouterTarget {
    M1(DevSlice, DevSlice, bool, bool),
    Batch(u64, u64, bool, bool),
    Prefill(u64),
}

/// Optional HC-4 post-injection geometry for fused `W4A16G128` down-projection epilogues.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct HcDownInjectPlan {
    pub(crate) x_hc: u64,
    pub(crate) mlp_post: u64,
    pub(crate) sh_post: u64,
    pub(crate) mlp_post_stride: i32,
    pub(crate) sh_post_stride: i32,
}

/// Borrowed workspace slices for packed-route (`RoutedPack` / `BatchRoutedPack`) and PCIe wave MoE.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct PackedMoeIo {
    pub(crate) norm: DevSlice,
    pub(crate) moe_mid: DevSlice,
    pub(crate) moe_pair_out: DevSlice,
    pub(crate) moe_out: DevSlice,
    pub(crate) y_cpu: DevSlice,
    pub(crate) routed_pack: DevSlice,
    pub(crate) hot_pack: DevSlice,
    pub(crate) shared_mid: DevSlice,
    pub(crate) shared_out: DevSlice,
    pub(crate) shared_hc_post: DevSlice,
    /// `[pcie_gu_qw, pcie_gu_sc, pcie_gu_gs, pcie_dn_qw, pcie_dn_gs, pcie_dn_sc]`.
    pub(crate) pcie_dsts: [DevSlice; 6],
    pub(crate) x_hc: DevSlice,
}

impl PackedMoeIo {
    #[inline]
    #[must_use]
    pub(crate) const fn grouped_io(self) -> GroupedMoeIo {
        GroupedMoeIo {
            x: self.norm.addr(),
            mid: self.moe_mid.addr(),
            pair_out: self.moe_pair_out.addr(),
            y: self.moe_out.addr(),
            residual_add: None,
        }
    }
}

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
            num_experts: cfg.moe.num_experts as i32,
            hidden: cfg.hidden_size as i32,
            top_k: cfg.moe.num_experts_per_tok as i32,
            use_sigmoid: cfg.moe.router_use_sigmoid,
            norm_topk_prob: cfg.moe.norm_topk_prob,
            route_scale: cfg.moe.route_scale,
            top_p: 1.0,
            min_k: cfg.moe.num_experts_per_tok as i32,
            ..Self::default()
        }
    }

    /// Dispatch router stage-1/stage-2 across batch-meta, prefill, `M=1` hot-pack, and 8-token chunked paths.
    pub(crate) fn dispatch<S: ComputeSink + ?Sized>(
        &self,
        cat: &KernelCatalog,
        sink: &mut S,
    ) -> L0Result<()> {
        macro_rules! router_p {
            ($ty:ident { $($tt:tt)* }) => {
                $ty {
                    logits_scratch: self.router_logits,
                    shared_gate_w: self.shared_gate_w.unwrap_or(0),
                    num_experts: self.num_experts,
                    hidden: self.hidden,
                    top_k: self.top_k,
                    moe_min_k: self.min_k,
                    use_sigmoid: u32::from(self.use_sigmoid),
                    norm_topk_prob: u32::from(self.norm_topk_prob),
                    broadcast_mlp_post: u32::from(self.hc_post.is_some_and(|(_, dhc)| !dhc)),
                    route_scale: self.route_scale,
                    moe_top_p: self.top_p,
                    $($tt)*
                }
            };
        }
        let moe = MoeKernels::new(cat);
        let (out_k_eff, mlp_hc_post, out_shared_hc_post) = (
            self.out_keff.unwrap_or(0),
            self.hc_post.map_or(0, |(b, _)| b),
            self.shared_hc_post.unwrap_or(0),
        );
        if let Router512Mode::BatchMeta { d_slot_row, dm } = self.mode {
            if (2..=4).contains(&self.m) {
                let p = router_p!(MoeRouter512Stage2Params {
                    x: self.x,
                    out_ids: self.out_ids,
                    out_wts: self.out_wts,
                    out_k_eff,
                    mlp_hc_post,
                    out_shared_hc_post,
                    slot_table_layer: d_slot_row,
                    out_batch_meta: dm,
                    ..Default::default()
                });
                return moe.moe_router_512_topk_mb_with_batch_meta(
                    sink,
                    self.router_w,
                    self.router_bias,
                    &p,
                    self.m as i32,
                    self.shared_gu.as_ref(),
                );
            }
        }
        if matches!(self.mode, Router512Mode::Chunked) && self.m > 8 && self.m <= PREFILL_CHUNK_M {
            let p = router_p!(MoeRouter512Stage2Params {
                x: self.x,
                out_ids: self.out_ids,
                out_wts: self.out_wts,
                out_k_eff,
                mlp_hc_post,
                out_shared_hc_post,
                m: self.m as i32,
                ..Default::default()
            });
            return moe.moe_router_512_topk_prefill(sink, self.router_w, self.router_bias, &p);
        }
        let (slot_table_layer, out_hot_slots, out_hot_wts) = match self.mode {
            Router512Mode::M1HotPack {
                d_slot_row,
                hot_slots,
                hot_wts,
            } => (d_slot_row, hot_slots, hot_wts),
            Router512Mode::Chunked | Router512Mode::BatchMeta { .. } => (0, 0, 0),
        };
        let mut p = router_p!(MoeRouter512Stage2Params {
            slot_table_layer,
            out_hot_slots,
            out_hot_wts,
            ..Default::default()
        });
        for off in (0..self.m).step_by(8) {
            (p.x, p.out_ids, p.out_wts) = (
                self.x + (off * (self.hidden as usize) * 2) as u64,
                self.out_ids + (off * (self.top_k as usize) * 4) as u64,
                self.out_wts + (off * (self.top_k as usize) * 4) as u64,
            );
            p.out_k_eff = self.out_keff.map_or(0, |a| a + (off * 4) as u64);
            p.mlp_hc_post = self
                .hc_post
                .map_or(0, |(a, dhc)| a + u64::from(dhc) * (off * 16) as u64);
            p.out_shared_hc_post = self.shared_hc_post.map_or(0, |a| a + (off * 16) as u64);
            moe.moe_router_512_topk_with_hot_pack(
                sink,
                self.router_w,
                self.router_bias,
                &p,
                (self.m - off).min(8) as i32,
                self.shared_gu.as_ref(),
            )?;
        }
        Ok(())
    }

    /// Unified 512-expert routed dispatch across `M=1`, `M=2..=8` batch/verify, and prefill,
    /// returning `(fused_shared_gu, batch_meta_ready)`.
    pub(crate) fn dispatch_routed<S: ComputeSink + ?Sized>(
        cat: &KernelCatalog,
        sink: &mut S,
        s: &PackedLayerStep<'_>,
        d_slot_row: u64,
        target: RouterTarget,
    ) -> Result<(bool, bool), EngineError> {
        let (out_ids, out_wts, out_keff, mode, allow_sh, fm) = match target {
            RouterTarget::M1(rp, hp, has_hot, allow_fused) => {
                let st = MAX_ROUTED_EXPERTS_CAP * 4;
                let m = if has_hot {
                    Router512Mode::M1HotPack {
                        d_slot_row,
                        hot_slots: hp.addr(),
                        hot_wts: hp.offset_bytes(st).addr(),
                    }
                } else {
                    Router512Mode::Chunked
                };
                (
                    rp.addr(),
                    rp.offset_bytes(st).addr(),
                    rp.offset_bytes(2 * st).addr(),
                    m,
                    allow_fused,
                    false,
                )
            }
            RouterTarget::Batch(pa, dm, has_hot, allow_fused) => {
                let fm = allow_fused && (2..=4).contains(&s.m) && has_hot;
                let m = if fm {
                    Router512Mode::BatchMeta { d_slot_row, dm }
                } else {
                    Router512Mode::Chunked
                };
                (
                    pa,
                    pa + BATCH_ROUTED_WTS_OFF as u64,
                    pa + BATCH_ROUTED_KEFF_OFF as u64,
                    m,
                    allow_fused,
                    fm,
                )
            }
            RouterTarget::Prefill(base) => {
                let st = (PREFILL_CHUNK_M * MAX_ROUTED_EXPERTS_CAP * 4) as u64;
                (
                    base,
                    base + st,
                    base + 2 * st,
                    Router512Mode::Chunked,
                    false,
                    false,
                )
            }
        };
        let sh_inter = s.cfg.moe.shared_inter.max(128) as i32;
        let shared_gu = s
            .shared
            .filter(|sh| {
                allow_sh
                    && (1..=4).contains(&s.m)
                    && supports_fused_router_shared_gu(
                        true,
                        sh.gu_quant,
                        s.cfg.hidden_size as i32,
                        sh_inter,
                        s.cfg.moe.num_experts as i32,
                    )
            })
            .map(|sh| MoeRouterStage1SharedGuParams {
                shared_gu_qw: sh.gu_w.addr(),
                shared_gu_sc: sh.gu_s.addr(),
                shared_mid: s.io.shared_mid.addr(),
                sh_inter,
                ..Default::default()
            });
        sink.set_profile_tag(OP_TAG_MOE_ROUTER_PACK);
        Self {
            x: s.io.norm.addr(),
            router_w: s.router_w,
            router_bias: s.router_bias,
            router_logits: s.router_logits,
            out_ids,
            out_wts,
            out_keff: Some(out_keff),
            m: s.m,
            top_p: s.moe_top_p,
            min_k: s.moe_min_k,
            shared_gate_w: s.shared.and_then(|sh| sh.gate_w.opt_addr()),
            hc_post: s.hc_post,
            shared_hc_post: s.shared.map(|_| s.io.shared_hc_post.addr()),
            shared_gu,
            mode,
            ..Self::from_config(s.cfg)
        }
        .dispatch(cat, sink)?;
        Ok((shared_gu.is_some(), fm))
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

impl MoeActivation {
    /// Per-expert NVFP4 `gate_up`/`up` global scale float count (`1` for non-gated `ClampedRelu2`, `2` for gated).
    #[must_use]
    pub(crate) const fn nvfp4_gu_gs_floats(self) -> usize {
        match self {
            Self::ClampedRelu2 { .. } => 1,
            Self::SwiGlu { .. } | Self::GptOssSwiGlu { .. } => 2,
        }
    }

    /// Per-expert NVFP4 `gate_up`/`up` global scale byte stride (`4` or `8`).
    #[must_use]
    pub(crate) const fn nvfp4_gu_gs_bytes(self) -> usize {
        self.nvfp4_gu_gs_floats() * 4
    }
    #[inline]
    const fn params(self) -> (f32, f32) {
        match self {
            Self::SwiGlu { gate_cap, up_cap } => (gate_cap, up_cap),
            Self::GptOssSwiGlu { alpha, limit } => (alpha, limit),
            Self::ClampedRelu2 { clamp_scale } => (clamp_scale, 0.0),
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

#[inline]
const fn is_moe_lowbit(q: ExpertQuant) -> bool {
    matches!(
        q,
        ExpertQuant::Iq4Xs
            | ExpertQuant::Q3K
            | ExpertQuant::Iq3Xxs
            | ExpertQuant::Iq3S
            | ExpertQuant::Q2K
            | ExpertQuant::Q2_0
            | ExpertQuant::Iq2Xxs
            | ExpertQuant::Iq2Xs
            | ExpertQuant::Iq2S
    )
}

/// Dispatches `M=1` MoE Gate+Up/Up projection + activation across all [`ExpertQuant`]s.
pub(crate) fn dispatch_moe_gu_m1<S: ComputeSink + ?Sized>(
    cat: &KernelCatalog,
    sink: &mut S,
    d: &M1MoeDispatch,
) -> L0Result<()> {
    sink.set_profile_tag(OP_TAG_MOE_W3_GU);
    let (p0, p1) = d.activation.params();
    let (p, na, h) = (d.gu_params(p0, p1), d.num_active, d.hidden);
    let (mk, nk, xk) = (
        MoeKernels::new(cat),
        Nvfp4Kernels::new(cat),
        Mxfp4Kernels::new(cat),
    );
    use {ExpertQuant as Q, MoeActivation as A};
    if is_moe_lowbit(d.quants.0) && matches!(d.activation, A::SwiGlu { .. }) {
        return LowBitKernels::new(cat).moe_m1_gate_up_swiglu(
            sink,
            d.quants.0,
            &p,
            (na, h),
            None,
            &[],
        );
    }
    match (d.quants.0, d.activation) {
        (Q::W3A16G64, A::SwiGlu { .. }) => {
            mk.moe_w3a16_gate_up_swiglu(sink, &p, (na, h), 0, None, &[])
        }
        (Q::W4A16G128, A::SwiGlu { .. }) => mk.moe_w4a16_gate_up_swiglu(sink, &p, na, h, 0),
        (Q::W4A16G32Asym, A::SwiGlu { .. }) => {
            mk.moe_w4a16_g32_asym_gate_up_swiglu(sink, &p, (na, h), 0, None, &[])
        }
        (Q::W4A16G32Asym, A::ClampedRelu2 { .. }) => {
            mk.moe_w4a16_g32_asym_up_relu2(sink, &p, (na, h), 0, None, &[])
        }
        (Q::Nvfp4G16, A::SwiGlu { .. }) => {
            nk.moe_nvfp4_gate_up_swiglu(sink, &p, (na, h), 0, None, &[])
        }
        (Q::Nvfp4G16, A::ClampedRelu2 { .. }) => {
            nk.moe_nvfp4_up_relu2(sink, &p, (na, h), 0, None, &[])
        }
        (Q::Mxfp4G32, A::GptOssSwiGlu { .. }) => {
            xk.moe_mxfp4_gate_up_swiglu(sink, &p, na, h, None, &[])
        }
        (Q::Mxfp4G32, A::ClampedRelu2 { .. }) => xk.moe_mxfp4_up_relu2(sink, &p, na, h, None, &[]),
        (Q::Mxfp8G32, A::SwiGlu { .. }) => {
            DenseQuantKernels::new(cat).moe_mxfp8_gate_up_swiglu(sink, &p, (na, h), 0, None, &[])
        }
        (q, act) => Err(unsupported(q, act)),
    }
}

/// Dispatches `M=1` MoE Down+Accum across all [`ExpertQuant`]s.
pub(crate) fn dispatch_moe_dn_m1<S: ComputeSink + ?Sized>(
    cat: &KernelCatalog,
    sink: &mut S,
    d: &M1MoeDispatch,
    signal: Option<&Event>,
) -> L0Result<()> {
    sink.set_profile_tag(OP_TAG_MOE_W4_DN);
    let p = d.dn_params();
    if is_moe_lowbit(d.quants.1) {
        return LowBitKernels::new(cat).moe_m1_down_accum(sink, d.quants.1, &p, signal, &[]);
    }
    use ExpertQuant as Q;
    match d.quants.1 {
        Q::W3A16G64 if signal.is_some() => Err(L0Error::InvalidArgument(
            "moe_w3a16_down_accum does not support signal events".into(),
        )),
        Q::W3A16G64 => MoeKernels::new(cat).moe_w3a16_down_accum(sink, &p, 0),
        Q::W4A16G128 => {
            MoeKernels::new(cat).moe_w4a16_down_accum(sink, &p, d.w4_split_k, signal, &[])
        }
        Q::W4A16G32Asym => {
            MoeKernels::new(cat).moe_w4a16_g32_asym_down_accum(sink, &p, d.w4_split_k, signal, &[])
        }
        Q::Nvfp4G16 => Nvfp4Kernels::new(cat).moe_nvfp4_down_accum(sink, &p, 0, signal, &[]),
        Q::Mxfp4G32 => Mxfp4Kernels::new(cat).moe_mxfp4_down_accum(sink, &p, signal, &[]),
        Q::Mxfp8G32 => DenseQuantKernels::new(cat).moe_mxfp8_down_accum(sink, &p, 0, signal, &[]),
        _ => unreachable!("low-bit formats handled above"),
    }
}

/// Dispatches grouped MoE Gate+Up/Up + activation across all [`ExpertQuant`]s.
pub(crate) fn dispatch_moe_gu_grouped<S: ComputeSink + ?Sized>(
    cat: &KernelCatalog,
    sink: &mut S,
    d: &GroupedMoeDispatch,
) -> L0Result<()> {
    sink.set_profile_tag(OP_TAG_MOE_W3_GU);
    let (p0, p1) = d.activation.params();
    let p = d.gu_params(p0, p1);
    let (mk, nk, xk) = (
        MoeKernels::new(cat),
        Nvfp4Kernels::new(cat),
        Mxfp4Kernels::new(cat),
    );
    use {ExpertQuant as Q, MoeActivation as A};
    if is_moe_lowbit(d.quants.0) && matches!(d.activation, A::SwiGlu { .. }) {
        return LowBitKernels::new(cat).moe_grouped_gate_up_swiglu(sink, d.quants.0, &p, None, &[]);
    }
    match (d.quants.0, d.activation) {
        (Q::Nvfp4G16, A::SwiGlu { .. }) => nk.moe_nvfp4_gate_up_swiglu_grouped(sink, &p, None, &[]),
        (Q::Nvfp4G16, A::ClampedRelu2 { .. }) => nk.moe_nvfp4_up_relu2_grouped(sink, &p, None, &[]),
        (Q::W4A16G32Asym, A::SwiGlu { .. }) => {
            mk.moe_w4a16_g32_asym_gate_up_swiglu_grouped(sink, &p, None, &[])
        }
        (Q::W4A16G32Asym, A::ClampedRelu2 { .. }) => {
            mk.moe_w4a16_g32_asym_up_relu2_grouped(sink, &p, None, &[])
        }
        (Q::W3A16G64 | Q::W4A16G128, A::SwiGlu { .. }) => {
            mk.moe_gate_up_swiglu_grouped(sink, d.quants.0 == Q::W3A16G64, &p)
        }
        (Q::Mxfp4G32, A::GptOssSwiGlu { .. }) => {
            xk.moe_mxfp4_gate_up_swiglu_grouped(sink, &p, None, &[])
        }
        (Q::Mxfp4G32, A::ClampedRelu2 { .. }) => xk.moe_mxfp4_up_relu2_grouped(sink, &p, None, &[]),
        (Q::Mxfp8G32, A::SwiGlu { .. }) => {
            DenseQuantKernels::new(cat).moe_mxfp8_gate_up_swiglu_grouped(sink, &p, None, &[])
        }
        (q, act) => Err(unsupported(q, act)),
    }
}

/// Dispatches grouped MoE Down+Accum across all [`ExpertQuant`]s.
pub(crate) fn dispatch_moe_dn_grouped<S: ComputeSink + ?Sized>(
    cat: &KernelCatalog,
    sink: &mut S,
    d: &GroupedMoeDispatch,
    signal: Option<&Event>,
) -> L0Result<()> {
    sink.set_profile_tag(OP_TAG_MOE_W4_DN);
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
    if is_moe_lowbit(d.quants.1) {
        return LowBitKernels::new(cat).moe_grouped_down_accum(
            sink,
            d.quants.1,
            &s1,
            &r,
            signal,
            &[],
        );
    }
    use ExpertQuant as Q;
    match d.quants.1 {
        Q::Nvfp4G16 => {
            Nvfp4Kernels::new(cat).moe_nvfp4_down_grouped_accum(sink, &s1, &r, signal, &[])
        }
        Q::W4A16G32Asym => {
            MoeKernels::new(cat).moe_w4a16_g32_asym_down_grouped_accum(sink, &s1, &r, signal, &[])
        }
        Q::W3A16G64 | Q::W4A16G128 if signal.is_some() => Err(L0Error::InvalidArgument(
            "moe_down_grouped_accum does not support signal events".into(),
        )),
        Q::W3A16G64 | Q::W4A16G128 => {
            MoeKernels::new(cat).moe_down_grouped_accum(sink, d.quants.1 == Q::W3A16G64, &s1, &r)
        }
        Q::Mxfp4G32 => {
            Mxfp4Kernels::new(cat).moe_mxfp4_down_grouped_accum(sink, &s1, &r, signal, &[])
        }
        Q::Mxfp8G32 => {
            DenseQuantKernels::new(cat).moe_mxfp8_down_grouped_accum(sink, &s1, &r, signal, &[])
        }
        _ => unreachable!("low-bit formats handled above"),
    }
}

/// Builds a standard SwiGLU [`GroupedMoeDispatch`] from model config, quants, weights, meta, and IO.
#[inline]
pub(crate) fn make_grouped_moe_dispatch(
    cfg: &ModelConfig,
    quants: (ExpertQuant, ExpertQuant),
    weights: HotExpertAddrs,
    meta: GroupedHotMeta,
    io: GroupedMoeIo,
    m: usize,
) -> GroupedMoeDispatch {
    GroupedMoeDispatch {
        quants,
        activation: MoeActivation::SwiGlu {
            gate_cap: cfg.moe.swiglu_gate_cap,
            up_cap: cfg.moe.swiglu_up_cap,
        },
        weights,
        meta,
        io,
        m: m as i32,
        hidden: cfg.hidden_size as i32,
        inter: cfg.moe.moe_intermediate_size as i32,
        ..Default::default()
    }
}

/// Dispatches shared expert + hot MoE (`M=1` or `M=2..=8`) with optional fused HC-4 down epilogue.
#[expect(
    clippy::too_many_lines,
    reason = "monomorphic M=1 and grouped M=2..=8 packed MoE dispatch with optional fused HC-4 inject"
)]
pub(crate) fn dispatch_shared_and_hot_packed<S: ComputeSink + ?Sized>(
    (cat, w_arena, ws_arena): (&KernelCatalog, &DeviceArena, &mut DeviceArena),
    sink: &mut S,
    s: &PackedLayerStep<'_>,
    d_slot_row: u64,
    (has_hot, fused_sh_gu): (bool, bool),
    batch_meta: Option<(u64, u64, bool)>,
) -> Result<(), EngineError> {
    let sh_i = s.cfg.moe.shared_inter.max(128);
    let fuse_dn = s.hc_plan.is_some()
        && (1..=4).contains(&s.m)
        && sh_i == s.cfg.moe.moe_intermediate_size
        && s.shared
            .is_some_and(|sh| sh.dn.quant == WeightQuant::W4A16G128);
    if let Some(sh) = s.shared {
        sh.dispatch((cat, w_arena, ws_arena), sink, s, (fused_sh_gu, fuse_dn))?;
    }
    if !has_hot {
        return Ok(());
    }
    let shared_out = s
        .shared
        .filter(|_| !fuse_dn)
        .map_or(0, |_| s.io.shared_out.addr());
    let (shared_mid, shared_dn_qw, shared_dn_sc) =
        s.shared.filter(|_| fuse_dn).map_or((0, 0, 0), |sh| {
            (s.io.shared_mid.addr(), sh.dn.w.addr(), sh.dn.s.addr())
        });
    macro_rules! hc_p {
        ($ty:ident, $p:expr, $h:expr, $i:expr, { $($tt:tt)* }) => {
            $ty {
                x_hc: $p.x_hc,
                mlp_post: $p.mlp_post,
                shared_out,
                sh_post: $p.sh_post,
                shared_mid,
                shared_dn_qw,
                shared_dn_sc,
                hidden: $h,
                inter: $i,
                $($tt)*
            }
        };
    }
    let Some((pa, dm, meta_ready)) = batch_meta else {
        let d = M1MoeDispatch {
            quants: s.quants,
            activation: MoeActivation::SwiGlu {
                gate_cap: s.cfg.moe.swiglu_gate_cap,
                up_cap: s.cfg.moe.swiglu_up_cap,
            },
            weights: s.hot_addrs,
            x: s.io.norm.addr(),
            mid: s.io.moe_mid.addr(),
            y: s.io.moe_out.addr(),
            active_ids: s.io.hot_pack.addr(),
            active_wts: s
                .io
                .hot_pack
                .offset_bytes(MAX_ROUTED_EXPERTS_CAP * 4)
                .addr(),
            num_active: s.cfg.moe.num_experts_per_tok as i32,
            hidden: s.cfg.hidden_size as i32,
            inter: s.cfg.moe.moe_intermediate_size as i32,
            ..Default::default()
        };
        sink.set_profile_tag(OP_TAG_MOE_W3_GU);
        dispatch_moe_gu_m1(cat, sink, &d)?;
        sink.append_barrier()?;
        sink.set_profile_tag(OP_TAG_MOE_W4_DN);
        let Some(p) = s.hc_plan else {
            return Ok(dispatch_moe_dn_m1(cat, sink, &d, None)?);
        };
        let a = hc_p!(MoeW4a16DownAccumHcInjectParams, p, d.hidden, d.inter, {
            x_mid: d.mid,
            experts_qw: d.weights.dn_qw,
            experts_sc: d.weights.dn_sc,
            active_expert_ids: d.active_ids,
            active_expert_weights: d.active_wts,
            num_active: d.num_active,
            ..Default::default()
        });
        return Ok(MoeKernels::new(cat).moe_w4a16_down_accum_hc_inject(sink, &a, 0, None, &[])?);
    };
    let tk = s.cfg.moe.num_experts_per_tok as usize;
    let meta = if meta_ready {
        GroupedHotMeta::from_batch_meta_addr(dm, s.m, tk)
    } else {
        sink.set_profile_tag(OP_TAG_MOE_ROUTER_PACK);
        let r = (
            pa,
            pa + BATCH_ROUTED_WTS_OFF as u64,
            Some(pa + BATCH_ROUTED_KEFF_OFF as u64),
        );
        let m = build_batch_hot_meta_dev(cat, sink, r, d_slot_row, dm, (s.m, tk))?;
        sink.append_barrier()?;
        m
    };
    let d = make_grouped_moe_dispatch(s.cfg, s.quants, s.hot_addrs, meta, s.io.grouped_io(), s.m);
    sink.set_profile_tag(OP_TAG_MOE_W3_GU);
    dispatch_moe_gu_grouped(cat, sink, &d)?;
    sink.append_barrier()?;
    sink.set_profile_tag(OP_TAG_MOE_W4_DN);
    let Some(p) = s.hc_plan else {
        return Ok(dispatch_moe_dn_grouped(cat, sink, &d, None)?);
    };
    let s2 = hc_p!(MoeDownReduceHcInjectParams, p, d.hidden, d.inter, {
        pair_out_half: d.io.pair_out,
        tok_hot_cnt: d.meta.hcnt,
        tok_hot_pair_ids: d.meta.hpids,
        m: d.m,
        top_k: d.meta.tok_pair_stride,
        mlp_post_stride: p.mlp_post_stride,
        sh_post_stride: p.sh_post_stride,
        ..Default::default()
    });
    Ok(MoeKernels::new(cat).moe_w4a16_down_grouped_accum_hc_inject(sink, &d.dn_params(), &s2)?)
}

/// Dispatches a complete full-resident packed-route MoE layer (`M=1`, `M=2..=8`, or `M>8` prefill),
/// returning `Ok(false)` only when `M > 8` exceeds device prefill metadata bounds.
pub(crate) fn dispatch_resident_packed_moe<S: ComputeSink + ?Sized>(
    ctx: (&KernelCatalog, &DeviceArena, &mut DeviceArena),
    sink: &mut S,
    s: &PackedLayerStep<'_>,
    d_slot_row: u64,
    batch_addrs: Option<(u64, u64)>,
    prefill_addrs: (u64, u64),
    allow_fused: bool,
) -> Result<bool, EngineError> {
    let is_small = s.m <= MAX_VERIFY_M && (s.m == 1 || batch_addrs.is_some());
    let ba = (is_small && s.m > 1).then_some(batch_addrs).flatten();
    let target = if !is_small {
        RouterTarget::Prefill(prefill_addrs.0)
    } else if let Some((pa, dm)) = ba {
        RouterTarget::Batch(pa, dm, true, allow_fused)
    } else {
        RouterTarget::M1(s.io.routed_pack, s.io.hot_pack, true, allow_fused)
    };
    let (fused_gu, fm) = Router512Dispatch::dispatch_routed(ctx.0, sink, s, d_slot_row, target)?;
    sink.append_barrier()?;
    if is_small {
        let bm = ba.map(|(p, d)| (p, d, fm));
        dispatch_shared_and_hot_packed(ctx, sink, s, d_slot_row, (true, fused_gu), bm)?;
        return Ok(true);
    }
    let st = (PREFILL_CHUNK_M * MAX_ROUTED_EXPERTS_CAP * 4) as u64;
    let r = (
        prefill_addrs.0,
        prefill_addrs.0 + st,
        Some(prefill_addrs.0 + 2 * st),
    );
    let tgt = MoeMetaTarget::flat_prefill(prefill_addrs.1);
    let dims = (
        s.m,
        s.cfg.moe.num_experts as usize,
        s.cfg.moe.num_experts_per_tok as usize,
    );
    let meta = try_build_resident_prefill_meta_dev(ctx.0, sink, r, d_slot_row, tgt, dims)?;
    let cat = ctx.0;
    if let Some(sh) = s.shared {
        sh.dispatch(ctx, sink, s, (false, false))?;
    }
    let Some(meta) = meta else {
        return Ok(false);
    };
    sink.append_barrier()?;
    let d = make_grouped_moe_dispatch(s.cfg, s.quants, s.hot_addrs, meta, s.io.grouped_io(), s.m);
    dispatch_grouped_moe_pair(cat, sink, &d, None)?;
    Ok(true)
}

/// Dispatches both `M=1` Gate/Up and `M=1` Down+Accum in one call.
pub(crate) fn dispatch_m1_moe_pair<S: ComputeSink + ?Sized>(
    cat: &KernelCatalog,
    sink: &mut S,
    d: &M1MoeDispatch,
    signal: Option<&Event>,
) -> L0Result<()> {
    dispatch_moe_gu_m1(cat, sink, d)?;
    sink.append_barrier()?;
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
    sink.append_barrier()?;
    dispatch_moe_dn_grouped(cat, sink, d, signal)
}

#[cfg(test)]
mod tests {
    use super::{
        dispatch_grouped_moe_pair, dispatch_m1_moe_pair, dispatch_moe_gu_m1,
        supports_fused_router_shared_gu, GroupedMoeDispatch, GroupedMoeIo, HotExpertAddrs,
        HotExpertBiases, M1MoeDispatch, MoeActivation, Router512Dispatch,
    };
    use crate::causal_target::ExpertQuant;
    use crate::linear_dispatch::WeightQuant;
    use crate::moe::meta::GroupedHotMeta;
    use xedeek_gpu::{KernelCatalog, RecordingComputeSink};

    #[test]
    fn supports_fused_router_shared_gu_accepts_qwen4_512_and_qwen38_640() {
        let (f, w4) = (supports_fused_router_shared_gu, WeightQuant::W4A16G128);
        assert!(f(true, w4, 2048, 512, 256));
        assert!(f(true, w4, 2560, 640, 512));
        assert!(f(true, w4, 2560, 1024, 512));
        assert!(!f(true, w4, 2560, 1040, 512));
        assert!(!f(true, w4, 2560, 648, 512));
        assert!(!f(true, WeightQuant::Q8G128, 2560, 640, 512));
        assert!(!f(true, w4, 2560, 640, 513));
        assert!(!f(false, w4, 2560, 640, 512));
    }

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
