//! Generic per-op GPU hardware timestamp waterfall taxonomy, aggregation, and profiling loop.

use std::time::Instant;

use serde::{Deserialize, Serialize};
use xedeek_gpu::{L0Runtime, StepGpuTimestamps};

use crate::EngineError;

/// Dynamic Hyper-Connections (`dhc4_fused_2k`: split into `dhc_down` vs `dhc_up` by kernel name).
pub const OP_TAG_DHC: u8 = 1;
/// Hyper-Connections residual block injection (`hc_block_inject`, `hc_dual_block_inject_with_residual`).
pub const OP_TAG_HC_INJECT: u8 = 2;
/// GDN QKV + Z input projection.
pub const OP_TAG_GDN_QKV_Z: u8 = 3;
/// GDN A/B projection + causal Conv1D + SiLU.
pub const OP_TAG_GDN_AB_CONV: u8 = 4;
/// GDN linear recurrent state update step.
pub const OP_TAG_GDN_RECURRENT: u8 = 5;
/// GDN output projection.
pub const OP_TAG_GDN_OUT: u8 = 6;
/// QSA full-attention layers (QKV/gate/idx proj + QKNorm/RoPE/KV-write + indexer + GQA decode + O-proj).
pub const OP_TAG_QSA_ALL: u8 = 7;
/// MoE router top-k + device hot-pack builder.
pub const OP_TAG_MOE_ROUTER_PACK: u8 = 8;
/// MoE routed experts gate+up+SwiGLU (W3A16 or W4A16).
pub const OP_TAG_MOE_W3_GU: u8 = 9;
/// MoE routed experts down projection + weighted accumulate (W4A16 or W3A16).
pub const OP_TAG_MOE_W4_DN: u8 = 10;
/// Shared expert gate+up+SiLU and down projection.
pub const OP_TAG_SHARED_EXPERT: u8 = 11;
/// Layer-1 PLE N-gram projection + gate/conv/add + embedding staging.
pub const OP_TAG_PLE_EMBED: u8 = 12;
/// Final LM head projection + GPU argmax.
pub const OP_TAG_LM_HEAD_ARGMAX: u8 = 13;
/// Generic GQA / SWA attention (QKV proj, QK-norm, RoPE, KV-write, GQA decode, O-proj).
pub const OP_TAG_ATTN_GQA: u8 = 14;
/// Generic dense SwiGLU / GEGLU MLP (`gate_up` + `down`).
pub const OP_TAG_DENSE_MLP: u8 = 15;
/// RMSNorm, zero-pad, residual add, and stream mixing kernels.
pub const OP_TAG_NORM_RESIDUAL: u8 = 16;
/// Multi-Head Latent Attention (`MLA`) projection, RoPE, KV-write, and decode kernels.
pub const OP_TAG_MLA_ATTN: u8 = 17;
/// Gated Delta Product (`GDP`) recurrent attention projections, Conv1D, and state step.
pub const OP_TAG_GDP_RECURRENT: u8 = 18;
/// Dynamic Sparse Attention (`DSA`) Lightning Indexer + sparse decode attention.
pub const OP_TAG_DSA_ATTN: u8 = 19;
/// Looped `AttnRes` depth-norm and cross-pass controller kernels.
pub const OP_TAG_LOOP_ATTN_RES: u8 = 20;
/// Short-convolution (`SConv`) ring update kernels.
pub const OP_TAG_SCONV: u8 = 21;
/// Speculative GDN state snapshot copy (`gdn_state_copy`).
pub const OP_TAG_GDN_SNAPSHOT: u8 = 22;

const TIMESTAMP_POOL_CAPACITY: u32 = 2048;

const fn default_batch_m() -> usize {
    1
}

macro_rules! define_op_classes {
    ($($(#[$doc:meta])* $var:ident = $idx:expr => ($name:literal $(, $tag:ident)?)),+ $(,)?) => {
        /// Total number of [`OpClass`] buckets.
        pub(crate) const NUM_OP_CLASSES: usize = 0 $(+ { let _ = $idx; 1 })+;
        /// Disjoint op class buckets for `M=1` decode waterfall attribution.
        #[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
        #[repr(usize)]
        pub enum OpClass { $($(#[$doc])* $var = $idx),+ }

        impl OpClass {
            /// Ordered list of all op classes.
            pub const ALL: [Self; NUM_OP_CLASSES] = [$(Self::$var),+];
            /// Stable snake_case identifier for JSON and table output.
            #[must_use]
            pub const fn as_str(self) -> &'static str {
                const NAMES: [&str; NUM_OP_CLASSES] = [$($name),+];
                NAMES[self as usize]
            }
        }

        const OP_TAG_TO_CLASS: [OpClass; 23] = {
            let mut t = [OpClass::Other; 23];
            $($(t[$tag as usize] = OpClass::$var;)?)+
            t
        };
    };
}

define_op_classes! {
    /// Dynamic Hyper-Connections norm + down projection + SiLU.
    DhcDown = 0 => ("dhc_down", OP_TAG_DHC),
    /// Dynamic Hyper-Connections up projection + gated 4-stream mix.
    DhcUp = 1 => ("dhc_up"),
    /// Hyper-Connections residual block injection.
    HcInject = 2 => ("hc_inject", OP_TAG_HC_INJECT),
    /// GDN QKV + Z projection.
    GdnQkvZ = 3 => ("gdn_qkv_z", OP_TAG_GDN_QKV_Z),
    /// GDN A/B projection + Conv1D-SiLU.
    GdnAbConv = 4 => ("gdn_ab_conv", OP_TAG_GDN_AB_CONV),
    /// GDN recurrent state step.
    GdnRecurrent = 5 => ("gdn_recurrent", OP_TAG_GDN_RECURRENT),
    /// GDN output projection.
    GdnOut = 6 => ("gdn_out", OP_TAG_GDN_OUT),
    /// QSA attention layers (proj + norm/RoPE/KV + idx + GQA + out).
    QsaAll = 7 => ("qsa_all", OP_TAG_QSA_ALL),
    /// MoE router top-k + hot-pack build.
    MoeRouterPack = 8 => ("moe_router_pack", OP_TAG_MOE_ROUTER_PACK),
    /// MoE routed experts gate+up+SwiGLU.
    MoeW3Gu = 9 => ("moe_w3_gu", OP_TAG_MOE_W3_GU),
    /// MoE routed experts down+accum.
    MoeW4Dn = 10 => ("moe_w4_dn", OP_TAG_MOE_W4_DN),
    /// Shared expert gate+up+SiLU + down.
    SharedExpert = 11 => ("shared_expert", OP_TAG_SHARED_EXPERT),
    /// Layer-1 PLE projection + gate/conv/add.
    PleEmbed = 12 => ("ple_embed", OP_TAG_PLE_EMBED),
    /// LM head projection + GPU argmax.
    LmHeadArgmax = 13 => ("lm_head_argmax", OP_TAG_LM_HEAD_ARGMAX),
    /// Generic GQA / SWA attention layers.
    AttnGqa = 14 => ("attn_gqa", OP_TAG_ATTN_GQA),
    /// Generic dense MLP layers.
    DenseMlp = 15 => ("dense_mlp", OP_TAG_DENSE_MLP),
    /// RMSNorm and residual stream operations.
    NormResidual = 16 => ("norm_residual", OP_TAG_NORM_RESIDUAL),
    /// Multi-Head Latent Attention (MLA) layers.
    MlaAttn = 17 => ("mla_attn", OP_TAG_MLA_ATTN),
    /// Gated Delta Product (GDP) recurrent layers.
    GdpRecurrent = 18 => ("gdp_recurrent", OP_TAG_GDP_RECURRENT),
    /// Dynamic Sparse Attention (DSA) layers.
    DsaAttn = 19 => ("dsa_attn", OP_TAG_DSA_ATTN),
    /// Looped AttnRes depth-norm and cross-pass controller.
    LoopAttnRes = 20 => ("loop_attn_res", OP_TAG_LOOP_ATTN_RES),
    /// Short-convolution (SConv) ring kernels.
    Sconv = 21 => ("sconv", OP_TAG_SCONV),
    /// Speculative GDN state snapshot copy.
    GdnSnapshot = 22 => ("gdn_snapshot", OP_TAG_GDN_SNAPSHOT),
    /// Any other unclassified kernel launch.
    Other = 23 => ("other"),
}

/// Classifies a `(profile_tag, kernel_name)` pair into its [`OpClass`] bucket.
#[must_use]
pub fn classify_kernel_record(tag: u8, kernel_name: &str) -> OpClass {
    if tag == OP_TAG_DHC && (kernel_name.contains("up_gated") || kernel_name.contains("gated_mix"))
    {
        return OpClass::DhcUp;
    }
    OP_TAG_TO_CLASS
        .get(tag as usize)
        .copied()
        .unwrap_or(OpClass::Other)
}

/// Single op class row in the GPU hardware timestamp waterfall.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpProfileEntry {
    /// Op class identifier (e.g. `"moe_w3_gu"`, `"dhc_down"`).
    pub op_class: String,
    /// Mean number of kernel launches per decode token.
    pub launches_per_tok: f64,
    /// Mean GPU execution time in milliseconds per decode token.
    pub ms_per_tok: f64,
    /// Percentage of total step wall time.
    pub pct_of_step: f64,
    /// Exact VRAM bytes read/written per decode token for this op class.
    pub bytes_per_tok: u64,
    /// Achieved effective VRAM bandwidth in GB/s.
    pub achieved_gb_s: f64,
    /// Achieved bandwidth as a percentage of measured D2D bandwidth.
    pub pct_of_measured_bw: f64,
}

/// Complete per-op GPU hardware timestamp waterfall report across warm decode or verify steps.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpProfileReport {
    /// Batch size profiled per step (`1` for `decode_one`, `2..=8` for `verify_batch_topk64`).
    #[serde(default = "default_batch_m")]
    pub batch_m: usize,
    /// Number of unmeasured warmup decode steps executed before profiling.
    pub warmup_steps: usize,
    /// Number of warm decode steps averaged.
    pub measured_steps: usize,
    /// Prompt length used to seed KV/GDN state before decode profiling.
    pub prompt_tokens: usize,
    /// Mean end-to-end host wall time per decode step in milliseconds.
    pub mean_step_wall_ms: f64,
    /// Mean GPU active span `(last_kernel_end - first_kernel_start)` in milliseconds.
    pub mean_gpu_span_ms: f64,
    /// Mean sum of individual GPU kernel durations in milliseconds.
    pub mean_kernel_sum_ms: f64,
    /// Mean GPU inter-kernel dispatch / `PIPE_CONTROL` bubble time in ms.
    pub gpu_inter_kernel_bubbles_ms: f64,
    /// GPU inter-kernel bubbles as a percentage of `mean_step_wall_ms`.
    pub gpu_inter_kernel_bubbles_pct: f64,
    /// Mean host submission + synchronization overhead in ms.
    pub host_and_sync_overhead_ms: f64,
    /// Host + sync overhead as a percentage of `mean_step_wall_ms`.
    pub host_and_sync_overhead_pct: f64,
    /// Mean total kernel launches per decode token.
    pub total_launches_per_tok: f64,
    /// Total launches dropped due to timestamp pool exhaustion.
    pub dropped_launches: usize,
    /// Sum of exact VRAM bytes per token across all op classes.
    pub total_bytes_per_tok: u64,
    /// Whole-step effective bandwidth in GB/s.
    pub effective_step_gb_s: f64,
    /// Measured D2D bandwidth reference used to compute `pct_of_measured_bw`.
    pub measured_d2d_bw_gb_s: f64,
    /// Level Zero 1.2 device `timer_resolution`.
    pub timer_resolution: u64,
    /// Level Zero 1.2 device `kernel_timestamp_valid_bits`.
    pub kernel_timestamp_valid_bits: u32,
    /// Per-op class waterfall breakdown.
    pub ops: Vec<OpProfileEntry>,
}

#[inline]
fn gb_per_s(bytes: u64, ms: f64) -> f64 {
    if ms > 0.0 && bytes > 0 {
        (bytes as f64) / (ms * 1_000_000.0)
    } else {
        0.0
    }
}

/// Aggregates a batch of per-step [`StepGpuTimestamps`] + wall times into an [`OpProfileReport`].
#[must_use]
pub fn aggregate_op_profile(
    steps: &[(f64, StepGpuTimestamps)],
    bytes_per_op: &[u64; NUM_OP_CLASSES],
    [batch_m, warmup_steps, prompt_tokens]: [usize; 3],
    measured_d2d_bw_gb_s: f64,
) -> OpProfileReport {
    let n = steps.len().max(1) as f64;
    let (mut op_launches, mut op_ns, mut sums) = (
        [0u64; NUM_OP_CLASSES],
        [0.0f64; NUM_OP_CLASSES],
        [0.0f64; 5],
    );
    let (mut total_launches, mut dropped_launches, mut timer_resolution, mut valid_bits) =
        (0u64, 0usize, 0u64, 0u32);

    for (wall_ns, ts) in steps {
        for (dst, v) in sums.iter_mut().zip([
            *wall_ns,
            ts.gpu_span_ns,
            ts.kernel_sum_ns,
            ts.gpu_bubbles_ns,
            (*wall_ns - ts.gpu_span_ns).max(0.0),
        ]) {
            *dst += v;
        }
        dropped_launches += ts.dropped_launches;
        (timer_resolution, valid_bits) = (ts.timer_resolution, ts.valid_bits);
        for rec in &ts.records {
            let idx = classify_kernel_record(rec.tag, &rec.kernel_name) as usize;
            op_launches[idx] += 1;
            op_ns[idx] += rec.duration_ns;
            total_launches += 1;
        }
    }

    let mean_ms = |ns: f64| (ns / n) * 1e-6;
    let [wall_ms, gpu_span_ms, kernel_sum_ms, bubbles_ms, host_ms] = sums.map(mean_ms);
    let pct_div = if wall_ms > 0.0 { 100.0 / wall_ms } else { 0.0 };
    let (mut ops, mut total_bytes_per_tok) = (Vec::with_capacity(NUM_OP_CLASSES), 0u64);
    for cls in OpClass::ALL {
        let idx = cls as usize;
        if op_launches[idx] == 0 && bytes_per_op[idx] == 0 {
            continue;
        }
        let (ms_per_tok, b) = (mean_ms(op_ns[idx]), bytes_per_op[idx]);
        total_bytes_per_tok += b;
        let achieved_gb_s = gb_per_s(b, ms_per_tok);
        ops.push(OpProfileEntry {
            op_class: cls.as_str().to_owned(),
            launches_per_tok: (op_launches[idx] as f64) / n,
            ms_per_tok,
            pct_of_step: ms_per_tok * pct_div,
            bytes_per_tok: b,
            achieved_gb_s,
            pct_of_measured_bw: if measured_d2d_bw_gb_s > 0.0 && achieved_gb_s > 0.0 {
                (achieved_gb_s / measured_d2d_bw_gb_s) * 100.0
            } else {
                0.0
            },
        });
    }

    OpProfileReport {
        batch_m: batch_m.max(1),
        warmup_steps,
        measured_steps: steps.len(),
        prompt_tokens,
        mean_step_wall_ms: wall_ms,
        mean_gpu_span_ms: gpu_span_ms,
        mean_kernel_sum_ms: kernel_sum_ms,
        gpu_inter_kernel_bubbles_ms: bubbles_ms,
        gpu_inter_kernel_bubbles_pct: bubbles_ms * pct_div,
        host_and_sync_overhead_ms: host_ms,
        host_and_sync_overhead_pct: host_ms * pct_div,
        total_launches_per_tok: (total_launches as f64) / n,
        dropped_launches,
        total_bytes_per_tok,
        effective_step_gb_s: gb_per_s(total_bytes_per_tok, wall_ms),
        measured_d2d_bw_gb_s,
        timer_resolution,
        kernel_timestamp_valid_bits: valid_bits,
        ops,
    }
}

/// Optional collector populated during measured steps of [`run_op_profile_loop`].
pub(crate) type SampleOut<'a> = Option<&'a mut Vec<(f64, StepGpuTimestamps)>>;

/// Drains GPU kernel timestamps for a single profiled step and appends `(wall_ns, ts)` to `out`.
pub(crate) fn record_sample(
    runtime: &mut L0Runtime,
    t0: Instant,
    out: SampleOut<'_>,
) -> Result<(), EngineError> {
    if let Some(samples) = out {
        let wall_ns = t0.elapsed().as_secs_f64() * 1e9;
        if let Some(ts) = runtime.compute()?.drain_kernel_timestamps()? {
            samples.push((wall_ns, ts));
        }
    }
    Ok(())
}

/// Executes `warmup` unmeasured steps followed by `measure.max(1)` timestamped steps on `target`.
pub(crate) fn run_op_profile_loop<T, S>(
    target: &mut T,
    state: &mut S,
    [batch_m, warmup, measure, prompt_tokens]: [usize; 4],
    bw: f64,
    mut runtime_of: impl FnMut(&mut T) -> &mut L0Runtime,
    compute_bytes: impl FnOnce(&T, &S) -> [u64; NUM_OP_CLASSES],
    mut run_step: impl FnMut(&mut T, &mut S, SampleOut<'_>) -> Result<(), EngineError>,
) -> Result<OpProfileReport, EngineError> {
    let steps = measure.max(1);
    for _ in 0..warmup {
        run_step(target, state, None)?;
    }
    let bytes = compute_bytes(target, state);
    runtime_of(target)
        .compute()?
        .enable_kernel_profiling(TIMESTAMP_POOL_CAPACITY)?;
    let mut samples = Vec::with_capacity(steps);
    let res: Result<(), EngineError> = (|| {
        for _ in 0..steps {
            runtime_of(target).compute()?.clear_kernel_timestamps()?;
            run_step(target, state, Some(&mut samples))?;
        }
        Ok(())
    })();
    if let Ok(list) = runtime_of(target).compute() {
        list.disable_kernel_profiling();
    }
    res?;
    Ok(aggregate_op_profile(
        &samples,
        &bytes,
        [batch_m, warmup, prompt_tokens],
        bw,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use xedeek_gpu::KernelTimestampRecord;

    #[test]
    fn classifies_dhc_down_and_up_and_aggregates_waterfall_conservation() {
        use OpClass::{DhcDown, DhcUp, LmHeadArgmax, MoeW3Gu};
        let cls = classify_kernel_record;
        let d_k = "launch_dhc4_fused_norm_down_silu_rowsILi1ELi10EE";
        let u_k = "launch_dhc4_fused_up_gated_mix_implILi1ELi2EE";
        assert_eq!(cls(OP_TAG_DHC, d_k), DhcDown);
        assert_eq!(cls(OP_TAG_DHC, u_k), DhcUp);
        assert_eq!(cls(OP_TAG_MOE_W3_GU, "moe_w3a16_gate_up_swiglu"), MoeW3Gu);

        let rec = |tag, n: &str, s, e, ns| KernelTimestampRecord {
            tag,
            kernel_name: n.into(),
            start_tick: s,
            end_tick: e,
            duration_ns: ns,
        };
        let ts = StepGpuTimestamps {
            records: vec![
                rec(OP_TAG_MOE_W3_GU, "moe_w3a16_gate_up_swiglu", 100, 200, 2e6),
                rec(OP_TAG_LM_HEAD_ARGMAX, "w4a16_linear", 250, 350, 1e6),
            ],
            gpu_span_ns: 3.5e6,
            kernel_sum_ns: 3e6,
            gpu_bubbles_ns: 0.5e6,
            dropped_launches: 0,
            timer_resolution: 19_200_000,
            valid_bits: 32,
        };
        let mut bytes = [0u64; NUM_OP_CLASSES];
        bytes[MoeW3Gu as usize] = 400_000_000;
        bytes[LmHeadArgmax as usize] = 200_000_000;

        let r = aggregate_op_profile(&[(4e6, ts)], &bytes, [1, 4, 128], 400.0);
        assert_eq!(r.batch_m, 1);
        assert!((r.mean_step_wall_ms - 4.0).abs() < 1e-6);
        assert!((r.mean_kernel_sum_ms - 3.0).abs() < 1e-6);
        assert!((r.gpu_inter_kernel_bubbles_ms - 0.5).abs() < 1e-6);
        assert!((r.host_and_sync_overhead_ms - 0.5).abs() < 1e-6);
        let moe = r.ops.iter().find(|e| e.op_class == "moe_w3_gu").unwrap();
        assert!((moe.achieved_gb_s - 200.0).abs() < 1e-6);
        assert!((moe.pct_of_measured_bw - 50.0).abs() < 1e-6);
        assert_eq!(
            cls(OP_TAG_GDN_SNAPSHOT, "gdn_state_copy"),
            OpClass::GdnSnapshot
        );
    }
}
