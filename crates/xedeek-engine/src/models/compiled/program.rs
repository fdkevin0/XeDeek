//! Static `ModelPlan -> lower -> peephole_fuse -> CompiledProgram` IR with zero `Box<dyn>`
//! on the hot execution path.

use xedeek_core::arch::{
    AttnWindow, ChannelMixerSpec, ModelPlan, ResidualSpec, ScheduleSpec, TokenMixerSpec,
};
use xedeek_core::quant::kv_q4::KvQuantMode;
use xedeek_core::{AttnBias, ModelConfig, ModelFamily, TensorDType, TokenMixerConfig};

use crate::EngineError;

use super::args;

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
    /// WideResidual mixer/FFN normalized input `[m, hidden]` FP16 (distinct from `Norm`/`d_last_h`).
    WideIn = 8,
    /// Shortcut Latent MoE normalized input `[m, hidden]` FP16.
    ShortcutIn = 9,
    /// Latent MoE shared expert output `[m, hidden]` FP16.
    SharedOut = 10,
    /// Dynamic Hyper-Connections 4-stream state `[m, 4, hidden]` FP16.
    Xhc = 11,
    /// Dynamic Hyper-Connections per-token post-injection weights `[m, 4]` FP32.
    HcPost = 12,
}

/// Role selector for WideResidual 3-stream read/write instructions.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum WideResRole {
    /// Mixer (GDP/DSA) sublayer connection & norm.
    Attn = 0,
    /// Pre-mixer Shortcut MoE reader & norm.
    Shortcut = 1,
    /// FFN (Dense Relu2 / Latent MoE) sublayer connection & norm.
    Ffn = 2,
}

/// Static MoE activation variant carried inside [`FusedOp::MoeBlock`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum CompiledMoeAct {
    /// Standard SiLU-gated SwiGLU (`silu(gate) * up`).
    SwiGlu = 0,
    /// Clamped GptOss SwiGLU (`alpha=1.702`, `limit=swiglu_limit`).
    GptOssSwiGlu = 1,
    /// Non-gated squared-ReLU (`relu(up)^2`, `nemotron_h`).
    Relu2 = 2,
}

/// Static MoE router variant carried inside [`FusedOp::MoeBlock`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum CompiledRouterKind {
    /// Linear softmax top-k router (`gpt-oss`).
    GptOss = 0,
    /// Sigmoid grouped `noaux_tc` router (`GLM-4.7-Flash`, `DeepSeek-V3`).
    NoAuxTc = 1,
    /// Softmax top-k / dynamic top-p router up to 512 experts (`HybridMoE` / `Qwen3-30B-A3B`).
    Router512 = 2,
}

/// Depth-norm role for [`FusedOp::AttnResDepthNorm`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum AttnResNormKind {
    /// Post-embedding RMSNorm (`embed_norm.weight`).
    Embed,
    /// Pre-attention `AttnRes` depth norm (`(is_global, is_boundary)`).
    PreAttn(bool, bool),
    /// Pre-MLP `AttnRes` depth norm.
    PreMlp,
    /// Final output `AttnRes` depth norm before LM head.
    Final,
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
        /// Logical visit index.
        visit: u16,
        /// Dense KV layer index (`0..num_kv_layers`).
        kv_idx: u16,
        /// QKV buffer slot.
        qkv: WsSlot,
        /// SWA ring capacity in tokens (`0` for unbounded full KV).
        swa_ring_cap: i32,
    },
    /// Peephole-fused `QkvProj + Rope + KvWrite`.
    FusedQkvRopeKvWrite {
        /// Physical layer index.
        layer: u16,
        /// Logical visit index.
        visit: u16,
        /// Dense KV layer index (`0..num_kv_layers`).
        kv_idx: u16,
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
        /// Logical visit index.
        visit: u16,
        /// Dense KV layer index (`0..num_kv_layers`).
        kv_idx: u16,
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
    /// Gated DeltaNet (`linear_attn`) recurrent/chunked token mixer accumulated into `acc`.
    GdnRecurrent {
        /// Physical layer index.
        layer: u16,
        /// Dense GDN layer index (`0..num_gdn_layers`).
        gdn_idx: u16,
        /// Normalized input activation slot.
        src: WsSlot,
        /// Residual accumulator slot.
        acc: WsSlot,
    },
    /// Mamba-2 selective state-space (SSD) token mixer accumulated into `acc`.
    Mamba2Recurrent {
        /// Physical layer index.
        layer: u16,
        /// Dense Mamba-2 layer index (`0..num_mamba2_layers`).
        mamba_idx: u16,
        /// Normalized input activation slot.
        src: WsSlot,
        /// Residual accumulator slot.
        acc: WsSlot,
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
    /// Multi-Head Latent Attention (`q_a`/`kv_a` LoRA, RoPE, latent KV write, absorbed decode /
    /// unabsorbed prefill, and `o_proj + residual` accumulated into `acc`).
    MlaAttention {
        /// Physical layer index.
        layer: u16,
        /// Logical visit index into [`crate::state::StateArena`].
        visit: u16,
        /// Normalized input activation slot.
        src: WsSlot,
        /// Residual accumulator slot.
        acc: WsSlot,
    },
    /// Sparse Mixture-of-Experts block (router + resident/hybrid `MoeExecutor` + `XDHOT02`).
    MoeBlock {
        /// Physical layer index.
        layer: u16,
        /// MoE-layer index (`0..num_moe_layers`, skipping leading dense MLP layers).
        moe_idx: u16,
        /// Normalized input slot.
        src: WsSlot,
        /// Residual accumulator slot.
        acc: WsSlot,
        /// Router kernel variant.
        router: CompiledRouterKind,
        /// Expert SwiGLU activation variant.
        act: CompiledMoeAct,
    },
    /// Always-active shared expert MLP accumulated into `acc` alongside [`Self::MoeBlock`].
    SharedExpert {
        /// Physical layer index.
        layer: u16,
        /// Normalized input slot.
        src: WsSlot,
        /// Residual accumulator slot.
        acc: WsSlot,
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
    /// Looped-core pass transition (`0` saves prelude; `> 0` restores prelude & prior-pass state).
    LoopPassPrep(u8),
    /// `AttnRes` depth-attention norm (`(layer, block_count, kind, use_prior)`).
    AttnResDepthNorm(u16, u8, AttnResNormKind, bool),
    /// Fused QRGS+K/V projection, Q/R clip, K/V `SConv4`, `Q8_0` KV store, and SWA/Global GQA-128.
    SwaRelAttn {
        /// Physical layer index.
        layer: u16,
        /// Logical visit index.
        visit: u16,
        /// `(is_global, distinct_inputs)`.
        flags: (bool, bool),
        /// Sliding window span (`0` for global).
        swa_window: i32,
        /// Configured KV quantization mode.
        kv_quant: KvQuantMode,
    },
    /// Output projection + static 4-tap `SConv` + optional residual (`(layer, visit, add_res)`).
    OProjSconvRes(u16, u16, bool),
    /// Sigmoid top-k/top-p SparseMoE + post-MLP `SConv4` + residual (`(layer, visit)`).
    MoeSconvBlock(u16, u16),
    /// Peephole-fused final `AttnRes` depth norm + LM head + softcap argmax (`block_count`).
    FusedAttnResFinalLmHead(u8),
    /// Initializes FP32 multi-stream Wide Residual state from `WsSlot::Residual` (`streams`).
    WideResInit(u8),
    /// Reads and RMS-normalizes one Wide Residual stream combination (`(layer, role, dst)`).
    WideResReadNorm(u16, WideResRole, WsSlot),
    /// Writes `src` (+ optional `extra`) back into Wide Residual streams (`(layer, role, src, extra, is_block_end)`).
    WideResWrite(u16, WideResRole, WsSlot, Option<WsSlot>, bool),
    /// Final Wide Residual readout + RMSNorm into `WsSlot::Norm` (skipped when `lm_mode == Skip`).
    WideResReadout,
    /// Gated DeltaProduct (`GDP`) Householder linear attention mixer (`(layer, gdp_idx, src, dst)`).
    GdpRecurrent(u16, u16, WsSlot, WsSlot),
    /// Dynamic Sparse Attention (`DSA` NoPE MQA-1 + Lightning Indexer + radix top-K) (`(layer, dsa_idx, src, dst)`).
    DsaAttention(u16, u16, WsSlot, WsSlot),
    /// Non-gated dense clamped squared-ReLU FFN (`(layer, src, dst)`).
    DenseRelu2Mlp(u16, WsSlot, WsSlot),
    /// Phase 1 of SplitPhase Latent MXFP4 MoE (`(layer, moe_idx, src)`).
    LatentMoeRoute(u16, u16, WsSlot),
    /// Always-active clamped squared-ReLU shared expert MLP (`(layer, src, dst)`).
    LatentSharedExpert(u16, WsSlot, WsSlot),
    /// Phase 2 of SplitPhase Latent MXFP4 MoE (`(layer, moe_idx, dst)`).
    LatentMoeFinish(u16, u16, WsSlot),
    /// Per-Layer Embedding (`PLE`) N-gram lookup + projection + conv + residual inject into `Xhc`.
    PleInject {
        /// Physical layer index carrying PLE.
        layer: u16,
    },
    /// Dynamic/Static Hyper-Connections 4-stream input mix (`src -> dst`, optional `post`).
    DhcInputMix {
        /// Physical layer index.
        layer: u16,
        /// `false` = pre-mixer (`attn_hc`), `true` = pre-MLP (`mlp_hc`).
        is_mlp: bool,
        /// 4-stream source slot (`WsSlot::Xhc`).
        src: WsSlot,
        /// Mixed normalized destination slot (`WsSlot::Norm`).
        dst: WsSlot,
        /// Dynamic post-injection vector destination slot (`WsSlot::HcPost`).
        post: WsSlot,
    },
    /// Quadratic Sparse Attention (`QSA-256`) with optional indexer, split-K GQA-256,
    /// host-sparse/NVMe tiered KV, MFlashKV lookahead, and output projection.
    QsaAttention {
        /// Physical layer index.
        layer: u16,
        /// Dense QSA layer index (`0..num_qsa_layers`).
        qsa_idx: u16,
        /// Normalized input slot (`WsSlot::Norm`).
        src: WsSlot,
        /// Output slot (`WsSlot::AttnOut`).
        out: WsSlot,
    },
    /// Injects `[m, hidden]` mixer block output back into `WsSlot::Xhc` (skipped when fused).
    DhcBlockInject {
        /// Physical layer index.
        layer: u16,
        /// Block output slot (`WsSlot::MlpOut`).
        block_out: WsSlot,
    },
    /// Packed DHC-4 Sparse MoE + shared expert + HC residual inject (`layer`, `moe_idx`).
    DhcMoeBlock {
        /// Physical layer index.
        layer: u16,
        /// Dense MoE layer index.
        moe_idx: u16,
        /// Normalized input slot (`WsSlot::Norm`).
        src: WsSlot,
    },
    /// Final 4-stream Hyper-Connections collapse (`final_dhc` or mean) + final norm into `dst`.
    DhcFinalCollapse {
        /// 4-stream source slot (`WsSlot::Xhc`).
        src: WsSlot,
        /// Normalized single-stream destination slot (`WsSlot::Norm`).
        dst: WsSlot,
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
    is_attn_res: bool,
    is_wide_res: bool,
    is_dhc: bool,
    decode_ops: Vec<FusedOp>,
    decode_stats: FusionStats,
    prefill_ops: Vec<FusedOp>,
    prefill_stats: FusionStats,
}

impl CompiledProgram {
    /// Compiles a declarative [`ModelPlan`] into fused `M=1` decode and `M>1` prefill tapes.
    pub fn compile(plan: &ModelPlan, cfg: &LowerConfig) -> Result<Self, EngineError> {
        let unfused = lower_model_plan(plan, cfg)?;
        let (unfused_op_count, num_visits) = (unfused.len(), expand_plan_visits(plan).len());
        let is_attn_res = matches!(plan.residual, ResidualSpec::AttnRes { .. });
        let is_wide_res = matches!(plan.residual, ResidualSpec::WideResidual { .. });
        let is_dhc = matches!(plan.residual, ResidualSpec::DynamicHc { .. });
        let num_norm_weights = if is_attn_res || is_dhc {
            0
        } else {
            plan.layers.len() * 2 + 1
        };
        let (decode_ops, decode_stats) = peephole_fuse(unfused.clone(), true);
        let (prefill_ops, prefill_stats) = peephole_fuse(unfused, false);
        Ok(
            args!(Self; unfused_op_count: unfused_op_count, num_visits: num_visits, num_norm_weights: num_norm_weights,
            is_attn_res: is_attn_res, is_wide_res: is_wide_res, is_dhc: is_dhc, decode_ops: decode_ops, decode_stats: decode_stats, prefill_ops: prefill_ops, prefill_stats: prefill_stats),
        )
    }

    /// Returns `true` when lowered from a `ResidualSpec::AttnRes` plan.
    #[inline]
    #[must_use]
    pub const fn is_attn_res(&self) -> bool {
        self.is_attn_res
    }
    /// Returns `true` when lowered from a `ResidualSpec::WideResidual` plan (`NemoChonk`).
    #[inline]
    #[must_use]
    pub const fn is_wide_res(&self) -> bool {
        self.is_wide_res
    }
    /// Returns `true` when lowered from a `ResidualSpec::DynamicHc` plan (`Qwen4` / `FlashNext`).
    #[inline]
    #[must_use]
    pub const fn is_dhc(&self) -> bool {
        self.is_dhc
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

    pub(crate) fn for_each_swa_rel_visit(&self, mut f: impl FnMut(usize, usize)) {
        for &op in &self.decode_ops {
            if let FusedOp::SwaRelAttn { layer, visit, .. } = op {
                f(layer as usize, visit as usize);
            }
        }
    }
}

/// Unrolls a [`ModelPlan`]'s [`ScheduleSpec`] into ordered `(phys_layer, pass_idx)` pairs.
#[must_use]
pub fn expand_plan_visits_with_pass(plan: &ModelPlan) -> Vec<(usize, usize)> {
    match plan.schedule {
        ScheduleSpec::Linear => (0..plan.layers.len()).map(|l| (l, 0)).collect(),
        ScheduleSpec::Looped {
            start,
            end,
            repeats,
        } => {
            let (s, e) = (start as usize, end as usize);
            let mut out = Vec::with_capacity(
                s + e.saturating_sub(s) * (repeats as usize) + plan.layers.len().saturating_sub(e),
            );
            out.extend((0..s).map(|l| (l, 0)));
            for p in 0..repeats as usize {
                out.extend((s..e).map(|l| (l, p)));
            }
            out.extend((e..plan.layers.len()).map(|l| (l, 0)));
            out
        }
    }
}

/// Unrolls a [`ModelPlan`]'s [`ScheduleSpec`] into ordered physical layer indices.
#[must_use]
pub fn expand_plan_visits(plan: &ModelPlan) -> Vec<usize> {
    expand_plan_visits_with_pass(plan)
        .into_iter()
        .map(|(l, _)| l)
        .collect()
}

fn lower_layer_visit(
    plan: &ModelPlan,
    cfg: &LowerConfig,
    (vi, pl, kv_idx, gdn_idx, mamba_idx, moe_idx): (usize, usize, u16, u16, u16, u16),
    (h, pad_k, pad, is_nemotron_h): (usize, usize, bool, bool),
    ops: &mut Vec<FusedOp>,
) -> Result<(), EngineError> {
    let lp = &plan.layers[pl];
    let layer =
        u16::try_from(pl).map_err(|_| EngineError::Runtime(format!("layer {pl} exceeds u16")))?;
    let visit =
        u16::try_from(vi).map_err(|_| EngineError::Runtime(format!("visit {vi} exceeds u16")))?;
    let is_mla = matches!(lp.token_mixer, TokenMixerSpec::Mla { .. });
    let is_gqa64 = matches!(lp.token_mixer, TokenMixerSpec::Gqa { head_dim: 64, .. });
    let has_token_mixer = !matches!(lp.token_mixer, TokenMixerSpec::None);
    if has_token_mixer {
        ops.push(
            args!(FusedOp::RmsNorm; src: WsSlot::Residual, norm: layer * 2, dst: WsSlot::Norm),
        );
    }
    let qkv_src = if pad && is_gqa64 {
        ops.push(args!(FusedOp::ZeroPadRows; src: WsSlot::Norm, dst: WsSlot::NormPad, src_cols: h as u16, dst_cols: pad_k as u16));
        WsSlot::NormPad
    } else {
        WsSlot::Norm
    };
    match lp.token_mixer {
        TokenMixerSpec::None => {}
        TokenMixerSpec::Gqa {
            head_dim: hd @ (64 | 128 | 256),
            window,
            sinks,
            ..
        } => {
            let (swa_w, swa_cap) = match window {
                AttnWindow::Full => (0, 0),
                AttnWindow::Sliding(w) => (w as i32, cfg.swa_ring_cap),
            };
            ops.extend_from_slice(&[
                args!(FusedOp::QkvProj; layer: layer, src: qkv_src, dst: WsSlot::Qkv),
                args!(FusedOp::Rope; layer: layer, qkv: WsSlot::Qkv, q_rot: WsSlot::QRot),
                args!(FusedOp::KvWrite; layer: layer, visit: visit, kv_idx: kv_idx, qkv: WsSlot::Qkv, swa_ring_cap: swa_cap),
                args!(FusedOp::GqaAttention; layer: layer, visit: visit, kv_idx: kv_idx, q_rot: WsSlot::QRot, out: WsSlot::AttnOut, head_dim: hd as u16, sinks: sinks, swa_window: swa_w, swa_ring_cap: swa_cap, kv_quant: cfg.kv_quant),
                args!(FusedOp::LinearProj; layer: layer, src: WsSlot::AttnOut, dst: WsSlot::MlpOut),
                args!(FusedOp::AddResidual; acc: WsSlot::Residual, addend: WsSlot::MlpOut),
            ]);
        }
        TokenMixerSpec::Gdn { .. } => ops.push(
            args!(FusedOp::GdnRecurrent; layer: layer, gdn_idx: gdn_idx, src: WsSlot::Norm, acc: WsSlot::Residual),
        ),
        TokenMixerSpec::Mamba2 { .. } => ops.push(
            args!(FusedOp::Mamba2Recurrent; layer: layer, mamba_idx: mamba_idx, src: WsSlot::Norm, acc: WsSlot::Residual),
        ),
        TokenMixerSpec::Mla { .. } => ops.push(
            args!(FusedOp::MlaAttention; layer: layer, visit: visit, src: WsSlot::Norm, acc: WsSlot::Residual),
        ),
        ref o => {
            return Err(EngineError::Runtime(format!(
                "layer {pl} unsupported token mixer {o:?}"
            )))
        }
    }
    let ch_norm = if has_token_mixer {
        layer * 2 + 1
    } else {
        layer * 2
    };
    match lp.channel_mixer {
        ChannelMixerSpec::None => {}
        ChannelMixerSpec::DenseMlp { .. } => ops.extend_from_slice(&[
            args!(FusedOp::RmsNorm; src: WsSlot::Residual, norm: ch_norm, dst: WsSlot::Norm),
            args!(FusedOp::DenseMlp; layer: layer, src: WsSlot::Norm, acc: WsSlot::Residual),
        ]),
        ChannelMixerSpec::SparseMoe {
            gu_dtype,
            router_use_sigmoid,
            shared_inter,
            ..
        } => {
            let is_oss =
                !is_nemotron_h && (cfg.use_gpt_oss_swiglu || gu_dtype == TensorDType::Mxfp4G32);
            let act = if is_nemotron_h {
                CompiledMoeAct::Relu2
            } else if is_oss {
                CompiledMoeAct::GptOssSwiGlu
            } else {
                CompiledMoeAct::SwiGlu
            };
            let router = if is_mla || router_use_sigmoid || is_nemotron_h {
                CompiledRouterKind::NoAuxTc
            } else if is_oss {
                CompiledRouterKind::GptOss
            } else {
                CompiledRouterKind::Router512
            };
            ops.extend_from_slice(&[
                args!(FusedOp::RmsNorm; src: WsSlot::Residual, norm: ch_norm, dst: WsSlot::Norm),
                args!(FusedOp::MoeBlock; layer: layer, moe_idx: moe_idx, src: WsSlot::Norm, acc: WsSlot::Residual, router: router, act: act),
            ]);
            if is_mla || shared_inter > 0 {
                ops.push(
                    args!(FusedOp::SharedExpert; layer: layer, src: WsSlot::Norm, acc: WsSlot::Residual),
                );
            }
        }
    }
    Ok(())
}

fn lower_attnres_plan(
    plan: &ModelPlan,
    cfg: &LowerConfig,
    block_size: usize,
) -> Result<Vec<FusedOp>, EngineError> {
    let visits = expand_plan_visits_with_pass(plan);
    let (ls, le) = match plan.schedule {
        ScheduleSpec::Looped { start, end, .. } => (start as usize, end as usize),
        ScheduleSpec::Linear => (usize::MAX, 0),
    };
    let mut ops = Vec::with_capacity(visits.len() * 6 + 4);
    ops.extend_from_slice(&[
        FusedOp::EmbedLookup { dst: WsSlot::Norm },
        FusedOp::AttnResDepthNorm(0, 0, AttnResNormKind::Embed, false),
    ]);
    let (mut bc, mut has_prior) = (0u8, false);
    for (vi, (pl, pi)) in visits.into_iter().enumerate() {
        let (layer, visit, in_l) = (pl as u16, vi as u16, (ls..le).contains(&pl));
        if in_l && pl == ls {
            ops.push(FusedOp::LoopPassPrep(pi as u8));
            if pi > 0 {
                (bc, has_prior) = (1, true);
            }
        }
        let (up, bnd) = (in_l && has_prior, pl.is_multiple_of(block_size));
        let (is_g, swa_w) = match plan.layers[pl].token_mixer {
            TokenMixerSpec::Gqa {
                window: AttnWindow::Sliding(w),
                ..
            } => (false, w as i32),
            TokenMixerSpec::Gqa {
                window: AttnWindow::Full,
                ..
            } => (true, 0),
            ref o => {
                return Err(EngineError::Runtime(format!(
                    "AttnRes layer {pl} requires GQA ({o:?})"
                )))
            }
        };
        ops.extend_from_slice(&[
            FusedOp::AttnResDepthNorm(layer, bc, AttnResNormKind::PreAttn(is_g, bnd), up),
            args!(FusedOp::SwaRelAttn; layer: layer, visit: visit, flags: (is_g, is_g || up), swa_window: swa_w, kv_quant: cfg.kv_quant),
            FusedOp::OProjSconvRes(layer, visit, !bnd),
        ]);
        bc += u8::from(bnd);
        ops.extend_from_slice(&[
            FusedOp::AttnResDepthNorm(layer, bc, AttnResNormKind::PreMlp, up),
            FusedOp::MoeSconvBlock(layer, visit),
        ]);
    }
    ops.extend_from_slice(&[
        FusedOp::AttnResDepthNorm(0, bc, AttnResNormKind::Final, false),
        FusedOp::LmHeadArgmax { src: WsSlot::Norm },
    ]);
    Ok(ops)
}

fn lower_wide_res_plan(plan: &ModelPlan, streams: u8) -> Result<Vec<FusedOp>, EngineError> {
    let mut ops = Vec::with_capacity(plan.layers.len() * 8 + 4);
    ops.extend_from_slice(&[
        FusedOp::EmbedLookup {
            dst: WsSlot::Residual,
        },
        FusedOp::WideResInit(streams),
    ]);
    let (mut gdp_idx, mut dsa_idx, mut moe_idx) = (0u16, 0u16, 0u16);
    for lp in &plan.layers {
        let l = u16::try_from(lp.layer_idx)
            .map_err(|_| EngineError::Runtime(format!("layer {} exceeds u16", lp.layer_idx)))?;
        let (is_moe, has_ffn) = (
            matches!(lp.channel_mixer, ChannelMixerSpec::SparseMoe { .. }),
            !matches!(lp.channel_mixer, ChannelMixerSpec::None),
        );
        ops.push(FusedOp::WideResReadNorm(
            l,
            WideResRole::Attn,
            WsSlot::WideIn,
        ));
        if is_moe {
            ops.extend_from_slice(&[
                FusedOp::WideResReadNorm(l, WideResRole::Shortcut, WsSlot::ShortcutIn),
                FusedOp::LatentMoeRoute(l, moe_idx, WsSlot::ShortcutIn),
            ]);
        }
        match lp.token_mixer {
            TokenMixerSpec::Gdp { .. } => {
                ops.push(FusedOp::GdpRecurrent(
                    l,
                    gdp_idx,
                    WsSlot::WideIn,
                    WsSlot::MlpOut,
                ));
                gdp_idx += 1;
            }
            TokenMixerSpec::Gqa { .. } => {
                ops.push(FusedOp::DsaAttention(
                    l,
                    dsa_idx,
                    WsSlot::WideIn,
                    WsSlot::MlpOut,
                ));
                dsa_idx += 1;
            }
            ref o => {
                return Err(EngineError::Runtime(format!(
                    "WideResidual layer {l} unsupported mixer {o:?}"
                )))
            }
        }
        ops.push(FusedOp::WideResWrite(
            l,
            WideResRole::Attn,
            WsSlot::MlpOut,
            None,
            !has_ffn,
        ));
        match lp.channel_mixer {
            ChannelMixerSpec::None => {}
            ChannelMixerSpec::DenseMlp { .. } => ops.extend_from_slice(&[
                FusedOp::WideResReadNorm(l, WideResRole::Ffn, WsSlot::WideIn),
                FusedOp::DenseRelu2Mlp(l, WsSlot::WideIn, WsSlot::MlpOut),
                FusedOp::WideResWrite(l, WideResRole::Ffn, WsSlot::MlpOut, None, true),
            ]),
            ChannelMixerSpec::SparseMoe { .. } => {
                ops.extend_from_slice(&[
                    FusedOp::WideResReadNorm(l, WideResRole::Ffn, WsSlot::WideIn),
                    FusedOp::LatentSharedExpert(l, WsSlot::WideIn, WsSlot::SharedOut),
                    FusedOp::LatentMoeFinish(l, moe_idx, WsSlot::MlpOut),
                    FusedOp::WideResWrite(
                        l,
                        WideResRole::Ffn,
                        WsSlot::MlpOut,
                        Some(WsSlot::SharedOut),
                        true,
                    ),
                ]);
                moe_idx += 1;
            }
        }
    }
    ops.extend_from_slice(&[
        FusedOp::WideResReadout,
        FusedOp::LmHeadArgmax { src: WsSlot::Norm },
    ]);
    Ok(ops)
}

fn lower_dhc_plan(plan: &ModelPlan) -> Result<Vec<FusedOp>, EngineError> {
    let mut ops = Vec::with_capacity(plan.layers.len() * 6 + 4);
    ops.push(FusedOp::EmbedLookup { dst: WsSlot::Xhc });
    let (mut gdn_idx, mut qsa_idx, mut moe_idx) = (0u16, 0u16, 0u16);
    for lp in &plan.layers {
        let layer = u16::try_from(lp.layer_idx)
            .map_err(|_| EngineError::Runtime(format!("layer {} exceeds u16", lp.layer_idx)))?;
        if plan.ple_layers.contains(&lp.layer_idx) {
            ops.push(FusedOp::PleInject { layer });
        }
        ops.push(args!(FusedOp::DhcInputMix; layer: layer, is_mlp: false, src: WsSlot::Xhc, dst: WsSlot::Norm, post: WsSlot::HcPost));
        match lp.token_mixer {
            TokenMixerSpec::Gdn { .. } => {
                ops.push(
                    args!(FusedOp::GdnRecurrent; layer: layer, gdn_idx: gdn_idx, src: WsSlot::Norm, acc: WsSlot::Xhc),
                );
                gdn_idx += 1;
            }
            TokenMixerSpec::Gqa { .. } => {
                ops.push(
                    args!(FusedOp::QsaAttention; layer: layer, qsa_idx: qsa_idx, src: WsSlot::Norm, out: WsSlot::AttnOut),
                );
                qsa_idx += 1;
            }
            ref o => {
                return Err(EngineError::Runtime(format!(
                    "DynamicHc layer {layer} unsupported mixer {o:?}"
                )))
            }
        }
        ops.push(args!(FusedOp::DhcBlockInject; layer: layer, block_out: WsSlot::MlpOut));
        ops.push(args!(FusedOp::DhcInputMix; layer: layer, is_mlp: true, src: WsSlot::Xhc, dst: WsSlot::Norm, post: WsSlot::HcPost));
        ops.push(args!(FusedOp::DhcMoeBlock; layer: layer, moe_idx: moe_idx, src: WsSlot::Norm));
        moe_idx += 1;
    }
    ops.extend_from_slice(&[
        args!(FusedOp::DhcFinalCollapse; src: WsSlot::Xhc, dst: WsSlot::Norm),
        FusedOp::LmHeadArgmax { src: WsSlot::Norm },
    ]);
    Ok(ops)
}

/// Lowers a validated [`ModelPlan`] into an unfused straight-line [`FusedOp`] sequence.
pub fn lower_model_plan(plan: &ModelPlan, cfg: &LowerConfig) -> Result<Vec<FusedOp>, EngineError> {
    plan.validate()?;
    if let ResidualSpec::AttnRes { block_size } = plan.residual {
        return lower_attnres_plan(plan, cfg, (block_size as usize).max(1));
    }
    if let ResidualSpec::WideResidual { streams } = plan.residual {
        return lower_wide_res_plan(plan, streams as u8);
    }
    if matches!(plan.residual, ResidualSpec::DynamicHc { .. }) {
        return lower_dhc_plan(plan);
    }
    let h = plan.dims.hidden_size as usize;
    let is_nemotron_h = plan
        .layers
        .iter()
        .any(|l| matches!(l.token_mixer, TokenMixerSpec::Mamba2 { .. }));
    let (pad_k, visits) = (cfg.pad_k.max(h), expand_plan_visits(plan));
    let (mut next_kv, mut next_gdn, mut next_mamba, mut next_moe) = (0u16, 0u16, 0u16, 0u16);
    let idx_map: Vec<(u16, u16, u16, u16)> = plan
        .layers
        .iter()
        .map(|l| {
            let out = (next_kv, next_gdn, next_mamba, next_moe);
            next_kv += u16::from(matches!(
                l.token_mixer,
                TokenMixerSpec::Gqa { .. } | TokenMixerSpec::Mla { .. }
            ));
            next_gdn += u16::from(matches!(l.token_mixer, TokenMixerSpec::Gdn { .. }));
            next_mamba += u16::from(matches!(l.token_mixer, TokenMixerSpec::Mamba2 { .. }));
            next_moe += u16::from(matches!(
                l.channel_mixer,
                ChannelMixerSpec::SparseMoe { .. }
            ));
            out
        })
        .collect();
    let mut ops = Vec::with_capacity(visits.len() * 10 + 4);
    ops.push(FusedOp::EmbedLookup {
        dst: WsSlot::Residual,
    });
    for (vi, pl) in visits.into_iter().enumerate() {
        let (kv_i, gdn_i, mamba_i, moe_i) = idx_map[pl];
        lower_layer_visit(
            plan,
            cfg,
            (vi, pl, kv_i, gdn_i, mamba_i, moe_i),
            (h, pad_k, pad_k > h, is_nemotron_h),
            &mut ops,
        )?;
    }
    ops.push(args!(FusedOp::RmsNorm; src: WsSlot::Residual, norm: (plan.layers.len() * 2) as u16, dst: WsSlot::Norm));
    let lm_src = if pad_k > h {
        ops.push(args!(FusedOp::ZeroPadRows; src: WsSlot::Norm, dst: WsSlot::NormPad, src_cols: h as u16, dst_cols: pad_k as u16));
        WsSlot::NormPad
    } else {
        WsSlot::Norm
    };
    ops.push(FusedOp::LmHeadArgmax { src: lm_src });
    Ok(ops)
}

fn elide_decode_pads(ops: &[FusedOp], stats: &mut FusionStats) -> Vec<FusedOp> {
    let (mut out, mut i) = (Vec::with_capacity(ops.len()), 0usize);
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
            out.push(args!(FusedOp::RmsNorm; src: src, norm: norm, dst: WsSlot::NormPadM1));
            stats.pad_elisions += 1;
            i += 2;
            if let Some(&next) = ops.get(i) {
                out.push(match next {
                    FusedOp::QkvProj {
                        layer,
                        src: WsSlot::NormPad,
                        dst,
                    } => args!(FusedOp::QkvProj; layer: layer, src: WsSlot::NormPadM1, dst: dst),
                    FusedOp::LmHeadArgmax {
                        src: WsSlot::NormPad,
                    } => FusedOp::LmHeadArgmax {
                        src: WsSlot::NormPadM1,
                    },
                    other => other,
                });
                i += 1;
            }
            continue;
        }
        out.push(ops[i]);
        i += 1;
    }
    out
}

fn try_fuse_window(win: &[FusedOp], stats: &mut FusionStats) -> Option<(FusedOp, usize)> {
    match *win {
        [FusedOp::QkvProj { layer, src, dst }, FusedOp::Rope {
            layer: l2,
            qkv,
            q_rot,
        }, FusedOp::KvWrite {
            layer: l3,
            visit,
            kv_idx,
            qkv: qkv2,
            swa_ring_cap,
        }, ..]
            if layer == l2 && layer == l3 && dst == qkv && dst == qkv2 =>
        {
            stats.qkv_rope_kv_fusions += 1;
            Some((
                args!(FusedOp::FusedQkvRopeKvWrite; layer: layer, visit: visit, kv_idx: kv_idx, src: src, qkv: dst, q_rot: q_rot, swa_ring_cap: swa_ring_cap),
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
                args!(FusedOp::FusedFinalNormLmHead; src: src, norm: norm, norm_dst: WsSlot::NormPad),
                3,
            ))
        }
        [FusedOp::LinearProj { layer, src, dst }, FusedOp::AddResidual { acc, addend }, ..]
            if dst == addend =>
        {
            stats.oproj_residual_fusions += 1;
            Some((
                args!(FusedOp::OProjAddResidual; layer: layer, src: src, acc: acc),
                2,
            ))
        }
        [FusedOp::AddResidual { acc, addend }, FusedOp::RmsNorm { src, norm, dst }, ..]
            if acc == src =>
        {
            stats.residual_norm_fusions += 1;
            Some((
                args!(FusedOp::FusedResidualRmsNorm; acc: acc, addend: addend, norm: norm, norm_dst: dst),
                2,
            ))
        }
        [FusedOp::RmsNorm { src, norm, dst }, FusedOp::LmHeadArgmax { src: lm_src }, ..]
            if dst == lm_src =>
        {
            stats.final_norm_lm_head_fusions += 1;
            Some((
                args!(FusedOp::FusedFinalNormLmHead; src: src, norm: norm, norm_dst: dst),
                2,
            ))
        }
        [FusedOp::AttnResDepthNorm(_, bc, AttnResNormKind::Final, _), FusedOp::LmHeadArgmax { .. }, ..] =>
        {
            stats.final_norm_lm_head_fusions += 1;
            Some((FusedOp::FusedAttnResFinalLmHead(bc), 2))
        }
        _ => None,
    }
}

/// Optimizes an unfused [`FusedOp`] sequence via deterministic multi-rule peephole fusion.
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
    let (mut out, mut i) = (Vec::with_capacity(stage1.len()), 0usize);
    while i < stage1.len() {
        if let Some((fused, consumed)) = try_fuse_window(&stage1[i..], &mut stats) {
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

/// Structural summary extracted when lowering a [`ModelPlan`] for `CompiledEngine::load_from_plan`.
#[derive(Debug, Clone, Default)]
pub(crate) struct CompiledPlanMeta {
    pub(crate) num_kv_layers: usize,
    pub(crate) num_gdn_layers: usize,
    pub(crate) num_mamba2_layers: usize,
    pub(crate) num_moe_layers: usize,
    pub(crate) has_dense_mlp: bool,
    pub(crate) has_gqa256_gate: bool,
    pub(crate) norm_add_one: bool,
}

#[expect(
    clippy::too_many_lines,
    reason = "validating and folding one LayerPlan token+channel mixer into ModelConfig"
)]
fn apply_plan_layer(
    idx: usize,
    layer: &xedeek_core::arch::LayerPlan,
    partial_rotary_dim: u32,
    cfg: &mut ModelConfig,
    meta: &mut CompiledPlanMeta,
) -> Result<(), EngineError> {
    let bad = |m: String| Err(EngineError::InvalidInput(m));
    match layer.token_mixer {
        TokenMixerSpec::Gqa {
            n_heads,
            n_kv_heads,
            head_dim: hd @ (128 | 256),
            qk_norm,
            attn_bias,
            has_o_bias,
            output_gate,
            interleaved_q_gate,
            window: AttnWindow::Full | AttnWindow::Sliding(_),
            sinks: false,
            qsa_indexer: false,
            kv_source_layer: None,
        } => {
            if hd == 128 && partial_rotary_dim != 0 && partial_rotary_dim != 128 {
                return bad("GQA-128 requires full rotary".into());
            }
            meta.has_gqa256_gate |= hd == 256 && interleaved_q_gate;
            if meta.num_kv_layers == 0 {
                (
                    cfg.num_attention_heads,
                    cfg.num_key_value_heads,
                    cfg.head_dim,
                ) = (n_heads, n_kv_heads, hd);
                (cfg.mixer.has_qk_norm, cfg.mixer.attn_gate_type) = (qk_norm, output_gate);
                cfg.mixer.attn_bias = AttnBias::from_flags(attn_bias, has_o_bias);
            } else if (n_heads, n_kv_heads, hd)
                != (
                    cfg.num_attention_heads,
                    cfg.num_key_value_heads,
                    cfg.head_dim,
                )
            {
                return bad(format!("layer {idx} GQA shape mismatch"));
            }
            meta.num_kv_layers += 1;
        }
        TokenMixerSpec::Gdn {
            n_k_heads,
            n_v_heads,
            head_dim: 128,
            conv_k: 4,
            gate_type,
        } => {
            let m = &mut cfg.mixer;
            if meta.num_gdn_layers == 0 {
                (
                    m.gdn_num_k_heads,
                    m.gdn_num_v_heads,
                    m.gdn_head_dim,
                    m.gdn_conv_k,
                    m.gdn_gate_type,
                ) = (n_k_heads, n_v_heads, 128, 4, gate_type);
            } else if (n_k_heads, n_v_heads) != (m.gdn_num_k_heads, m.gdn_num_v_heads) {
                return bad(format!("layer {idx} GDN heads mismatch"));
            }
            meta.num_gdn_layers += 1;
        }
        TokenMixerSpec::Mamba2 {
            n_heads,
            head_dim,
            ssm_state_size,
            n_groups,
            conv_k,
            use_conv_bias,
        } => {
            let m2 = &mut cfg.mixer.mamba2;
            if meta.num_mamba2_layers == 0 {
                m2.num_heads = n_heads;
                m2.head_dim = head_dim;
                m2.ssm_state_size = ssm_state_size;
                m2.n_groups = n_groups;
                m2.conv_k = conv_k;
                m2.use_conv_bias = use_conv_bias;
            } else if (n_heads, head_dim, ssm_state_size, n_groups)
                != (m2.num_heads, m2.head_dim, m2.ssm_state_size, m2.n_groups)
            {
                return bad(format!("layer {idx} Mamba2 shape mismatch"));
            }
            if idx < xedeek_core::NEMOTRON_H_MAX_LAYERS {
                m2.pattern[idx] = xedeek_core::NemotronHLayerKind::Mamba;
            }
            meta.num_mamba2_layers += 1;
        }
        TokenMixerSpec::None => {}
        ref o => return bad(format!("unsupported layer {idx} token mixer {o:?}")),
    }
    if matches!(layer.token_mixer, TokenMixerSpec::Gqa { .. })
        && idx < xedeek_core::NEMOTRON_H_MAX_LAYERS
    {
        cfg.mixer.mamba2.pattern[idx] = xedeek_core::NemotronHLayerKind::Attention;
    }
    match layer.channel_mixer {
        ChannelMixerSpec::None => {}
        ChannelMixerSpec::DenseMlp {
            intermediate_size,
            bias: false,
        } => {
            if matches!(layer.token_mixer, TokenMixerSpec::None)
                && idx < xedeek_core::NEMOTRON_H_MAX_LAYERS
            {
                cfg.mixer.mamba2.pattern[idx] = xedeek_core::NemotronHLayerKind::Mlp;
            }
            meta.has_dense_mlp = true;
            cfg.intermediate_size = cfg.intermediate_size.max(intermediate_size);
        }
        ChannelMixerSpec::SparseMoe {
            num_experts,
            top_k,
            moe_intermediate_size,
            norm_topk_prob,
            route_scale,
            router_use_sigmoid,
            n_group,
            topk_group,
            routed_scaling_factor,
            shared_inter,
            swiglu_gate_cap,
            swiglu_up_cap,
            tied_expert_layer: None,
            ..
        } => {
            if matches!(layer.token_mixer, TokenMixerSpec::None)
                && idx < xedeek_core::NEMOTRON_H_MAX_LAYERS
            {
                cfg.mixer.mamba2.pattern[idx] = xedeek_core::NemotronHLayerKind::Moe;
            }
            let mc = &mut cfg.moe;
            if meta.num_moe_layers == 0 {
                (
                    mc.num_experts,
                    mc.num_experts_per_tok,
                    mc.moe_intermediate_size,
                ) = (num_experts, top_k, moe_intermediate_size);
                (
                    mc.norm_topk_prob,
                    mc.route_scale,
                    mc.router_use_sigmoid,
                    mc.n_group,
                    mc.topk_group,
                    mc.routed_scaling_factor,
                    mc.num_shared_experts,
                    mc.shared_inter,
                    mc.swiglu_gate_cap,
                    mc.swiglu_up_cap,
                ) = (
                    norm_topk_prob,
                    route_scale,
                    router_use_sigmoid,
                    n_group,
                    topk_group,
                    routed_scaling_factor,
                    u32::from(shared_inter > 0),
                    shared_inter,
                    swiglu_gate_cap,
                    swiglu_up_cap,
                );
            } else if (num_experts, top_k, moe_intermediate_size)
                != (
                    mc.num_experts,
                    mc.num_experts_per_tok,
                    mc.moe_intermediate_size,
                )
            {
                return bad(format!("layer {idx} SparseMoe shape mismatch"));
            }
            meta.num_moe_layers += 1;
        }
        ref o => return bad(format!("unsupported layer {idx} channel mixer {o:?}")),
    }
    Ok(())
}

/// Validates and lowers a linear standard-residual [`ModelPlan`] (GQA-128/256, GDN, DenseMlp,
/// SparseMoE) into `(ModelConfig, CompiledPlanMeta)` for [`super::CompiledEngine::load_from_plan`].
pub(crate) fn plan_to_compiled_config(
    plan: &ModelPlan,
) -> Result<(ModelConfig, CompiledPlanMeta), EngineError> {
    plan.validate()?;
    if !matches!(plan.schedule, ScheduleSpec::Linear)
        || !matches!(plan.residual, ResidualSpec::Standard)
    {
        return Err(EngineError::InvalidInput(
            "CompiledEngine::load_from_plan requires Linear + Standard residual".into(),
        ));
    }
    let (d, r) = (&plan.dims, &plan.rope);
    let mut cfg = super::pod!(ModelConfig; num_hidden_layers = plan.layers.len() as u32, hidden_size = d.hidden_size,
        vocab_size = d.vocab_size, active_lm_head_vocab = d.active_vocab_size, max_position_embeddings = d.max_position_embeddings,
        rms_norm_eps = d.rms_norm_eps, tie_word_embeddings = d.tie_word_embeddings, rope_theta = r.theta,
        mixer = super::pod!(TokenMixerConfig; rope_yarn = r.yarn, rope_llama3 = r.llama3, rope_freqs = r.freqs,
            rope_interleave = r.interleave, partial_rotary_dim = r.partial_rotary_dim, mrope_section = r.mrope_section, mrope_interleaved = r.mrope_interleaved));
    let mut meta = super::pod!(CompiledPlanMeta; norm_add_one = d.norm_add_one);
    for (idx, layer) in plan.layers.iter().enumerate() {
        apply_plan_layer(idx, layer, r.partial_rotary_dim, &mut cfg, &mut meta)?;
    }
    if meta.num_kv_layers == 0 {
        return Err(EngineError::InvalidInput(
            "CompiledEngine::load_from_plan requires >=1 GQA layer".into(),
        ));
    }
    if !meta.has_dense_mlp {
        cfg.intermediate_size = cfg.moe.moe_intermediate_size;
    } else if meta.num_moe_layers > 0 {
        cfg.moe.first_k_dense_replace = plan
            .layers
            .iter()
            .take_while(|l| matches!(l.channel_mixer, ChannelMixerSpec::DenseMlp { .. }))
            .count() as u32;
    }
    if meta.num_mamba2_layers > 0 {
        cfg.mixer.mamba2.num_pattern_layers = plan.layers.len() as u32;
        cfg.moe.mlp_use_relu2 = true;
    }
    cfg.family = if meta.num_mamba2_layers > 0 {
        ModelFamily::NemotronH
    } else if meta.num_gdn_layers > 0 {
        cfg.mixer.full_attn_stride = (plan.layers.len() / meta.num_kv_layers).max(1) as u32;
        ModelFamily::Qwen38Dense
    } else if meta.num_moe_layers > 0 {
        ModelFamily::HybridMoe
    } else {
        ModelFamily::Qwen3Dense
    };
    cfg.normalize_active_vocab();
    Ok((cfg, meta))
}
