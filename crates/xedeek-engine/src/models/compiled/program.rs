//! Static `ModelPlan -> lower -> peephole_fuse -> CompiledProgram` IR with zero `Box<dyn>`
//! on the hot execution path.

use xedeek_core::arch::{AttnWindow, ChannelMixerSpec, ModelPlan, ScheduleSpec, TokenMixerSpec};
use xedeek_core::quant::kv_q4::KvQuantMode;
use xedeek_core::TensorDType;

use crate::EngineError;

/// Named GPU workspace buffer slot referenced by static [`FusedOp`] operands.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum WsSlot {
    /// Residual stream `[m, hidden]` FP16.
    Residual = 0,
    /// RMSNorm output `[m, hidden]` FP16.
    Norm = 1,
    /// Zero-padded RMSNorm output `[m, pad_k]` FP16 (`m > 1`).
    NormPad = 2,
    /// Permanently tail-zeroed RMSNorm output `[1, pad_k]` FP16 (`m == 1` pad elision).
    NormPadM1 = 3,
    /// Fused QKV projection output `[m, qkv_dim]` FP16.
    Qkv = 4,
    /// Rotated query buffer `[m, q_dim]` FP16.
    QRot = 5,
    /// Attention output `[m, q_dim]` FP16.
    AttnOut = 6,
    /// Standalone linear/MLP output `[m, hidden]` FP16.
    MlpOut = 7,
}

/// Static MoE activation variant carried inside [`FusedOp::MoeBlock`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum CompiledMoeAct {
    /// Standard SiLU-gated SwiGLU (`silu(gate) * up`).
    SwiGlu = 0,
    /// Clamped GptOss SwiGLU (`alpha=1.702`, `limit=swiglu_limit`).
    GptOssSwiGlu = 1,
}

/// Compact static IR instruction (`Copy`, zero `Box<dyn>` dispatch) executed straight-line
/// by [`super::CompiledEngine`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FusedOp {
    /// Input token embedding lookup into `dst`.
    EmbedLookup {
        /// Destination residual workspace slot.
        dst: WsSlot,
    },
    /// Standalone RMSNorm (`dst = rmsnorm(src, norm_weights[norm])`).
    RmsNorm {
        /// Source activation slot.
        src: WsSlot,
        /// Norm weight table index (`2*layer` = input, `2*layer+1` = post-attn, last = final).
        norm: u16,
        /// Destination normalized activation slot.
        dst: WsSlot,
    },
    /// Standalone residual accumulate (`acc += addend`).
    AddResidual {
        /// In-place residual accumulator slot.
        acc: WsSlot,
        /// Addend slot.
        addend: WsSlot,
    },
    /// Peephole-fused `AddResidual(acc += addend)` followed by `RmsNorm(acc -> norm_dst)`.
    FusedResidualRmsNorm {
        /// In-place residual accumulator slot.
        acc: WsSlot,
        /// Addend slot.
        addend: WsSlot,
        /// Norm weight table index.
        norm: u16,
        /// Destination normalized activation slot.
        norm_dst: WsSlot,
    },
    /// Zero-pad FP16 rows `[m, src_cols] -> [m, dst_cols]` (elided for `M=1` decode).
    ZeroPadRows {
        /// Source slot (`src_cols` columns).
        src: WsSlot,
        /// Destination padded slot (`dst_cols` columns).
        dst: WsSlot,
        /// Unpadded column width.
        src_cols: u16,
        /// Padded column width (`>= src_cols`).
        dst_cols: u16,
    },
    /// Unfused QKV linear projection (`src -> dst`).
    QkvProj {
        /// Physical layer index.
        layer: u16,
        /// Input activation slot.
        src: WsSlot,
        /// Output QKV buffer slot.
        dst: WsSlot,
    },
    /// Unfused rotary position embedding application (fused into [`Self::FusedQkvRopeKvWrite`]).
    Rope {
        /// Physical layer index.
        layer: u16,
        /// QKV buffer slot.
        qkv: WsSlot,
        /// Rotated query destination slot.
        q_rot: WsSlot,
    },
    /// Unfused KV cache write (fused into [`Self::FusedQkvRopeKvWrite`]).
    KvWrite {
        /// Physical layer index.
        layer: u16,
        /// Logical visit index into [`crate::state::StateArena`].
        visit: u16,
        /// QKV buffer slot.
        qkv: WsSlot,
        /// SWA ring capacity in tokens (`0` for unbounded full KV).
        swa_ring_cap: i32,
    },
    /// Peephole-fused `QkvProj + Rope + KvWrite`.
    FusedQkvRopeKvWrite {
        /// Physical layer index.
        layer: u16,
        /// Logical visit index into [`crate::state::StateArena`].
        visit: u16,
        /// Input normalized activation slot.
        src: WsSlot,
        /// Intermediate QKV buffer slot.
        qkv: WsSlot,
        /// Rotated query destination slot.
        q_rot: WsSlot,
        /// SWA ring capacity in tokens (`0` for unbounded full KV).
        swa_ring_cap: i32,
    },
    /// Grouped-Query Attention supporting `attn.sinks`, SWA ring window, full paged KV,
    /// `KvQuantMode::{Q8_0, Q4_0, K8V4}`, and optional `DC-Box` sparse page tables.
    GqaAttention {
        /// Physical layer index.
        layer: u16,
        /// Logical visit index into [`crate::state::StateArena`].
        visit: u16,
        /// Rotated query buffer slot.
        q_rot: WsSlot,
        /// Attention output slot.
        out: WsSlot,
        /// Per-head dimension (`64`, `128`, or `256`).
        head_dim: u16,
        /// Whether learned softmax sinks are enabled.
        sinks: bool,
        /// Sliding window span in tokens (`0` = full causal).
        swa_window: i32,
        /// SWA ring capacity in tokens (`0` = unbounded full KV).
        swa_ring_cap: i32,
        /// KV cache quantization mode.
        kv_quant: KvQuantMode,
    },
    /// Unfused output projection (`src -> dst`, fused into [`Self::OProjAddResidual`]).
    LinearProj {
        /// Physical layer index.
        layer: u16,
        /// Attention output slot.
        src: WsSlot,
        /// Output slot.
        dst: WsSlot,
    },
    /// Peephole-fused `o_proj [+ bias] + residual_add(acc)`.
    OProjAddResidual {
        /// Physical layer index.
        layer: u16,
        /// Attention output slot.
        src: WsSlot,
        /// Residual accumulator slot.
        acc: WsSlot,
    },
    /// Sparse Mixture-of-Experts block (router + resident/hybrid `MoeExecutor` + `XDHOT02`).
    MoeBlock {
        /// Physical layer index.
        layer: u16,
        /// Normalized input slot.
        src: WsSlot,
        /// Residual accumulator slot.
        acc: WsSlot,
        /// Expert SwiGLU activation variant.
        act: CompiledMoeAct,
    },
    /// Dense SwiGLU feed-forward MLP block accumulated into `acc`.
    DenseMlp {
        /// Physical layer index.
        layer: u16,
        /// Normalized input slot.
        src: WsSlot,
        /// Residual accumulator slot.
        acc: WsSlot,
    },
    /// Unfused LM head projection + argmax/Top-64 readout.
    LmHeadArgmax {
        /// Normalized final hidden slot.
        src: WsSlot,
    },
    /// Peephole-fused final `RmsNorm` + `LmHeadArgmax` readout.
    FusedFinalNormLmHead {
        /// Final residual stream slot.
        src: WsSlot,
        /// Final RMSNorm weight table index.
        norm: u16,
        /// Normalized buffer slot fed into LM head (`Norm`, `NormPad`, or `NormPadM1`).
        norm_dst: WsSlot,
    },
}

/// Verifiable counters emitted by [`peephole_fuse`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct FusionStats {
    /// Instruction count before peephole fusion.
    pub ops_before: usize,
    /// Instruction count after peephole fusion.
    pub ops_after: usize,
    /// Number of `RmsNorm + ZeroPadRows` sequences elided into `NormPadM1` (decode `M=1`).
    pub pad_elisions: usize,
    /// Number of `QkvProj + Rope + KvWrite` triples fused into `FusedQkvRopeKvWrite`.
    pub qkv_rope_kv_fusions: usize,
    /// Number of `LinearProj + AddResidual` pairs fused into `OProjAddResidual`.
    pub oproj_residual_fusions: usize,
    /// Number of `AddResidual + RmsNorm` pairs fused into `FusedResidualRmsNorm`.
    pub residual_norm_fusions: usize,
    /// Number of `RmsNorm [+ ZeroPadRows] + LmHeadArgmax` sequences fused into `FusedFinalNormLmHead`.
    pub final_norm_lm_head_fusions: usize,
}

impl FusionStats {
    /// Total number of peephole rewrite rules applied.
    #[must_use]
    pub const fn total_fusions(&self) -> usize {
        self.pad_elisions
            + self.qkv_rope_kv_fusions
            + self.oproj_residual_fusions
            + self.residual_norm_fusions
            + self.final_norm_lm_head_fusions
    }
}

/// Static lowering parameters derived from [`ModelPlan`] and runtime options.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LowerConfig {
    /// Padded GEMM input width (`hidden_size.next_multiple_of(128)`).
    pub pad_k: usize,
    /// SWA ring buffer capacity in tokens (`0` when no SWA layers exist).
    pub swa_ring_cap: i32,
    /// KV cache quantization mode.
    pub kv_quant: KvQuantMode,
    /// Whether MoE layers use clamped GptOss SwiGLU (`swiglu_limit > 0.0`).
    pub use_gpt_oss_swiglu: bool,
}

/// Pre-compiled, peephole-fused static instruction program built once at model load time.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CompiledProgram {
    unfused_op_count: usize,
    num_visits: usize,
    num_norm_weights: usize,
    decode_ops: Vec<FusedOp>,
    decode_stats: FusionStats,
    prefill_ops: Vec<FusedOp>,
    prefill_stats: FusionStats,
}

impl CompiledProgram {
    /// Compiles a declarative [`ModelPlan`] into fused `M=1` decode and `M>1` prefill tapes.
    pub fn compile(plan: &ModelPlan, cfg: &LowerConfig) -> Result<Self, EngineError> {
        let unfused = lower_model_plan(plan, cfg)?;
        let unfused_op_count = unfused.len();
        let num_visits = expand_plan_visits(plan).len();
        let num_norm_weights = plan.layers.len() * 2 + 1;
        let (decode_ops, decode_stats) = peephole_fuse(unfused.clone(), true);
        let (prefill_ops, prefill_stats) = peephole_fuse(unfused, false);
        Ok(Self {
            unfused_op_count,
            num_visits,
            num_norm_weights,
            decode_ops,
            decode_stats,
            prefill_ops,
            prefill_stats,
        })
    }

    /// Instruction count before peephole fusion.
    #[inline]
    #[must_use]
    pub const fn unfused_op_count(&self) -> usize {
        self.unfused_op_count
    }

    /// Total logical layer visits unrolled from [`ScheduleSpec`].
    #[inline]
    #[must_use]
    pub const fn num_visits(&self) -> usize {
        self.num_visits
    }

    /// Total RMSNorm weight table slots (`2 * num_layers + 1`).
    #[inline]
    #[must_use]
    pub const fn num_norm_weights(&self) -> usize {
        self.num_norm_weights
    }

    /// Peephole-fused straight-line instruction tape for `M == 1` decode.
    #[inline]
    #[must_use]
    pub fn decode_ops(&self) -> &[FusedOp] {
        &self.decode_ops
    }

    /// Peephole-fused straight-line instruction tape for `M > 1` prefill / batched decode.
    #[inline]
    #[must_use]
    pub fn prefill_ops(&self) -> &[FusedOp] {
        &self.prefill_ops
    }

    /// Selects the decode tape (`m == 1`) or prefill/batched tape (`m > 1`).
    #[inline]
    #[must_use]
    pub fn ops_for_m(&self, m: usize) -> &[FusedOp] {
        if m == 1 {
            &self.decode_ops
        } else {
            &self.prefill_ops
        }
    }

    /// Fusion statistics for the `M == 1` decode tape.
    #[inline]
    #[must_use]
    pub const fn decode_stats(&self) -> FusionStats {
        self.decode_stats
    }

    /// Fusion statistics for the `M > 1` prefill/batched tape.
    #[inline]
    #[must_use]
    pub const fn prefill_stats(&self) -> FusionStats {
        self.prefill_stats
    }
}

/// Unrolls a [`ModelPlan`]'s [`ScheduleSpec`] into ordered physical layer indices.
#[must_use]
pub fn expand_plan_visits(plan: &ModelPlan) -> Vec<usize> {
    match plan.schedule {
        ScheduleSpec::Linear => (0..plan.layers.len()).collect(),
        ScheduleSpec::Looped {
            start,
            end,
            repeats,
        } => {
            let (s, e) = (start as usize, end as usize);
            let mut out = Vec::with_capacity(
                s + (e.saturating_sub(s)) * (repeats as usize)
                    + plan.layers.len().saturating_sub(e),
            );
            out.extend(0..s);
            for _ in 0..repeats {
                out.extend(s..e);
            }
            out.extend(e..plan.layers.len());
            out
        }
    }
}

fn lower_channel_mixer(
    mixer: &ChannelMixerSpec,
    layer: u16,
    post_ln: u16,
    use_gpt_oss_swiglu: bool,
    ops: &mut Vec<FusedOp>,
) {
    match *mixer {
        ChannelMixerSpec::None => {}
        ChannelMixerSpec::DenseMlp { .. } => {
            ops.extend_from_slice(&[
                FusedOp::RmsNorm {
                    src: WsSlot::Residual,
                    norm: post_ln,
                    dst: WsSlot::Norm,
                },
                FusedOp::DenseMlp {
                    layer,
                    src: WsSlot::Norm,
                    acc: WsSlot::Residual,
                },
            ]);
        }
        ChannelMixerSpec::SparseMoe { gu_dtype, .. } => {
            let act = if use_gpt_oss_swiglu || gu_dtype == TensorDType::Mxfp4G32 {
                CompiledMoeAct::GptOssSwiGlu
            } else {
                CompiledMoeAct::SwiGlu
            };
            ops.extend_from_slice(&[
                FusedOp::RmsNorm {
                    src: WsSlot::Residual,
                    norm: post_ln,
                    dst: WsSlot::Norm,
                },
                FusedOp::MoeBlock {
                    layer,
                    src: WsSlot::Norm,
                    acc: WsSlot::Residual,
                    act,
                },
            ]);
        }
    }
}

fn lower_layer_visit(
    plan: &ModelPlan,
    cfg: &LowerConfig,
    (visit_idx, phys_l): (usize, usize),
    (h, pad_k, needs_pad): (usize, usize, bool),
    ops: &mut Vec<FusedOp>,
) -> Result<(), EngineError> {
    let lp = &plan.layers[phys_l];
    let layer = u16::try_from(phys_l)
        .map_err(|_| EngineError::Runtime(format!("layer index {phys_l} exceeds u16")))?;
    let visit = u16::try_from(visit_idx)
        .map_err(|_| EngineError::Runtime(format!("visit index {visit_idx} exceeds u16")))?;
    let (input_ln, post_ln) = (layer * 2, layer * 2 + 1);

    ops.push(FusedOp::RmsNorm {
        src: WsSlot::Residual,
        norm: input_ln,
        dst: WsSlot::Norm,
    });
    let qkv_src = if needs_pad {
        ops.push(FusedOp::ZeroPadRows {
            src: WsSlot::Norm,
            dst: WsSlot::NormPad,
            src_cols: h as u16,
            dst_cols: pad_k as u16,
        });
        WsSlot::NormPad
    } else {
        WsSlot::Norm
    };

    match lp.token_mixer {
        TokenMixerSpec::Gqa {
            head_dim,
            window,
            sinks,
            ..
        } => {
            let (swa_window, swa_ring_cap) = match window {
                AttnWindow::Full => (0, 0),
                AttnWindow::Sliding(w) => (w as i32, cfg.swa_ring_cap),
            };
            ops.extend_from_slice(&[
                FusedOp::QkvProj {
                    layer,
                    src: qkv_src,
                    dst: WsSlot::Qkv,
                },
                FusedOp::Rope {
                    layer,
                    qkv: WsSlot::Qkv,
                    q_rot: WsSlot::QRot,
                },
                FusedOp::KvWrite {
                    layer,
                    visit,
                    qkv: WsSlot::Qkv,
                    swa_ring_cap,
                },
                FusedOp::GqaAttention {
                    layer,
                    visit,
                    q_rot: WsSlot::QRot,
                    out: WsSlot::AttnOut,
                    head_dim: head_dim as u16,
                    sinks,
                    swa_window,
                    swa_ring_cap,
                    kv_quant: cfg.kv_quant,
                },
                FusedOp::LinearProj {
                    layer,
                    src: WsSlot::AttnOut,
                    dst: WsSlot::MlpOut,
                },
                FusedOp::AddResidual {
                    acc: WsSlot::Residual,
                    addend: WsSlot::MlpOut,
                },
            ]);
        }
        ref other => {
            return Err(EngineError::Runtime(format!(
                "CompiledProgram layer {phys_l} unsupported token mixer {other:?}"
            )));
        }
    }
    lower_channel_mixer(
        &lp.channel_mixer,
        layer,
        post_ln,
        cfg.use_gpt_oss_swiglu,
        ops,
    );
    Ok(())
}

/// Lowers a validated [`ModelPlan`] into an unfused straight-line [`FusedOp`] sequence.
pub fn lower_model_plan(plan: &ModelPlan, cfg: &LowerConfig) -> Result<Vec<FusedOp>, EngineError> {
    plan.validate()?;
    let h = plan.dims.hidden_size as usize;
    let pad_k = cfg.pad_k.max(h);
    let needs_pad = pad_k > h;
    let visits = expand_plan_visits(plan);
    let mut ops = Vec::with_capacity(visits.len() * 10 + 4);
    ops.push(FusedOp::EmbedLookup {
        dst: WsSlot::Residual,
    });
    for (visit_idx, phys_l) in visits.into_iter().enumerate() {
        lower_layer_visit(
            plan,
            cfg,
            (visit_idx, phys_l),
            (h, pad_k, needs_pad),
            &mut ops,
        )?;
    }

    let final_norm = (plan.layers.len() * 2) as u16;
    ops.push(FusedOp::RmsNorm {
        src: WsSlot::Residual,
        norm: final_norm,
        dst: WsSlot::Norm,
    });
    let lm_src = if needs_pad {
        ops.push(FusedOp::ZeroPadRows {
            src: WsSlot::Norm,
            dst: WsSlot::NormPad,
            src_cols: h as u16,
            dst_cols: pad_k as u16,
        });
        WsSlot::NormPad
    } else {
        WsSlot::Norm
    };
    ops.push(FusedOp::LmHeadArgmax { src: lm_src });
    Ok(ops)
}

fn rewrite_pad_consumer(op: FusedOp) -> FusedOp {
    match op {
        FusedOp::QkvProj {
            layer,
            src: WsSlot::NormPad,
            dst,
        } => FusedOp::QkvProj {
            layer,
            src: WsSlot::NormPadM1,
            dst,
        },
        FusedOp::LmHeadArgmax {
            src: WsSlot::NormPad,
        } => FusedOp::LmHeadArgmax {
            src: WsSlot::NormPadM1,
        },
        other => other,
    }
}

fn elide_decode_pads(ops: &[FusedOp], stats: &mut FusionStats) -> Vec<FusedOp> {
    let mut out = Vec::with_capacity(ops.len());
    let mut i = 0usize;
    while i < ops.len() {
        if let (
            Some(FusedOp::RmsNorm {
                src,
                norm,
                dst: WsSlot::Norm,
            }),
            Some(FusedOp::ZeroPadRows {
                src: WsSlot::Norm,
                dst: WsSlot::NormPad,
                ..
            }),
        ) = (ops.get(i).copied(), ops.get(i + 1).copied())
        {
            out.push(FusedOp::RmsNorm {
                src,
                norm,
                dst: WsSlot::NormPadM1,
            });
            stats.pad_elisions += 1;
            i += 2;
            if let Some(&next) = ops.get(i) {
                out.push(rewrite_pad_consumer(next));
                i += 1;
            }
            continue;
        }
        out.push(ops[i]);
        i += 1;
    }
    out
}

fn try_fuse_triple(win: &[FusedOp], stats: &mut FusionStats) -> Option<(FusedOp, usize)> {
    match *win {
        [FusedOp::QkvProj { layer, src, dst }, FusedOp::Rope {
            layer: l2,
            qkv,
            q_rot,
        }, FusedOp::KvWrite {
            layer: l3,
            visit,
            qkv: qkv2,
            swa_ring_cap,
        }, ..]
            if layer == l2 && layer == l3 && dst == qkv && dst == qkv2 =>
        {
            stats.qkv_rope_kv_fusions += 1;
            Some((
                FusedOp::FusedQkvRopeKvWrite {
                    layer,
                    visit,
                    src,
                    qkv: dst,
                    q_rot,
                    swa_ring_cap,
                },
                3,
            ))
        }
        [FusedOp::RmsNorm {
            src,
            norm,
            dst: WsSlot::Norm,
        }, FusedOp::ZeroPadRows {
            src: WsSlot::Norm,
            dst: WsSlot::NormPad,
            ..
        }, FusedOp::LmHeadArgmax {
            src: WsSlot::NormPad,
        }, ..] => {
            stats.final_norm_lm_head_fusions += 1;
            Some((
                FusedOp::FusedFinalNormLmHead {
                    src,
                    norm,
                    norm_dst: WsSlot::NormPad,
                },
                3,
            ))
        }
        _ => None,
    }
}

fn try_fuse_pair(win: &[FusedOp], stats: &mut FusionStats) -> Option<(FusedOp, usize)> {
    match *win {
        [FusedOp::LinearProj { layer, src, dst }, FusedOp::AddResidual { acc, addend }, ..]
            if dst == addend =>
        {
            stats.oproj_residual_fusions += 1;
            Some((FusedOp::OProjAddResidual { layer, src, acc }, 2))
        }
        [FusedOp::AddResidual { acc, addend }, FusedOp::RmsNorm { src, norm, dst }, ..]
            if acc == src =>
        {
            stats.residual_norm_fusions += 1;
            Some((
                FusedOp::FusedResidualRmsNorm {
                    acc,
                    addend,
                    norm,
                    norm_dst: dst,
                },
                2,
            ))
        }
        [FusedOp::RmsNorm { src, norm, dst }, FusedOp::LmHeadArgmax { src: lm_src }, ..]
            if dst == lm_src =>
        {
            stats.final_norm_lm_head_fusions += 1;
            Some((
                FusedOp::FusedFinalNormLmHead {
                    src,
                    norm,
                    norm_dst: dst,
                },
                2,
            ))
        }
        _ => None,
    }
}

/// Optimizes an unfused [`FusedOp`] sequence via deterministic multi-rule peephole fusion.
///
/// Rules applied in order:
/// 1. `M=1` pad elision: `RmsNorm(Norm) + ZeroPadRows(Norm -> NormPad) -> RmsNorm(NormPadM1)`
///    with consumer input rewritten to `NormPadM1`.
/// 2. `QkvProj + Rope + KvWrite -> FusedQkvRopeKvWrite`.
/// 3. `LinearProj + AddResidual -> OProjAddResidual`.
/// 4. `AddResidual + RmsNorm -> FusedResidualRmsNorm`.
/// 5. `RmsNorm [+ ZeroPadRows] + LmHeadArgmax -> FusedFinalNormLmHead`.
#[must_use]
pub fn peephole_fuse(ops: Vec<FusedOp>, is_decode: bool) -> (Vec<FusedOp>, FusionStats) {
    let mut stats = FusionStats {
        ops_before: ops.len(),
        ..FusionStats::default()
    };
    let stage1 = if is_decode {
        elide_decode_pads(&ops, &mut stats)
    } else {
        ops
    };
    let mut out = Vec::with_capacity(stage1.len());
    let mut i = 0usize;
    while i < stage1.len() {
        if let Some((fused, consumed)) = try_fuse_triple(&stage1[i..], &mut stats)
            .or_else(|| try_fuse_pair(&stage1[i..], &mut stats))
        {
            out.push(fused);
            i += consumed;
        } else {
            out.push(stage1[i]);
            i += 1;
        }
    }
    stats.ops_after = out.len();
    (out, stats)
}
