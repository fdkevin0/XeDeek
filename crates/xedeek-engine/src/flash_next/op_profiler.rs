//! Per-op GPU hardware timestamp waterfall profiler for `Qwen3.8-Flash-Next` / `Qwen4-35B-A3B`
//! `M=1` decode steps (`--profile-ops`).

use std::time::Instant;

use serde::{Deserialize, Serialize};
use xedeek_l0::StepGpuTimestamps;

use crate::flash_next::decode::{forward_single_token, SingleTokenDecodeOpts};
use crate::flash_next::model_types::{
    DevSlice, DynamicHcDeviceWeights, LoadedModel, TokenMixerDeviceWeights,
};
use crate::flash_next::prefill::prefill_tokens;
use crate::flash_next::runtime_ops::reset_states;
#[cfg(test)]
use crate::flash_next::verify::target_verify::{commit_verify, verify_batch_argmax};
#[cfg(test)]
use crate::flash_next::verify::verify_ws::VerifyWorkspace;
use crate::linear_dispatch::LinearWeight;
use crate::EngineError;

pub use crate::flash_next::model_config_types::{
    OP_TAG_DHC, OP_TAG_GDN_AB_CONV, OP_TAG_GDN_OUT, OP_TAG_GDN_QKV_Z, OP_TAG_GDN_RECURRENT,
    OP_TAG_HC_INJECT, OP_TAG_LM_HEAD_ARGMAX, OP_TAG_MOE_ROUTER_PACK, OP_TAG_MOE_W3_GU,
    OP_TAG_MOE_W4_DN, OP_TAG_PLE_EMBED, OP_TAG_QSA_ALL, OP_TAG_SHARED_EXPERT,
};

const NUM_OP_CLASSES: usize = 15;
const TIMESTAMP_POOL_CAPACITY: u32 = 2048;

/// Disjoint op class buckets for `M=1` decode waterfall attribution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(usize)]
pub enum OpClass {
    /// Dynamic Hyper-Connections norm + down projection + SiLU.
    DhcDown = 0,
    /// Dynamic Hyper-Connections up projection + gated 4-stream mix.
    DhcUp = 1,
    /// Hyper-Connections residual block injection.
    HcInject = 2,
    /// GDN QKV + Z projection.
    GdnQkvZ = 3,
    /// GDN A/B projection + Conv1D-SiLU.
    GdnAbConv = 4,
    /// GDN recurrent state step.
    GdnRecurrent = 5,
    /// GDN output projection.
    GdnOut = 6,
    /// QSA attention layers (proj + norm/RoPE/KV + idx + GQA + out).
    QsaAll = 7,
    /// MoE router top-k + hot-pack build.
    MoeRouterPack = 8,
    /// MoE routed experts gate+up+SwiGLU.
    MoeW3Gu = 9,
    /// MoE routed experts down+accum.
    MoeW4Dn = 10,
    /// Shared expert gate+up+SiLU + down.
    SharedExpert = 11,
    /// Layer-1 PLE projection + gate/conv/add.
    PleEmbed = 12,
    /// LM head projection + GPU argmax.
    LmHeadArgmax = 13,
    /// Any other unclassified kernel launch.
    Other = 14,
}

const OP_CLASS_NAMES: [&str; NUM_OP_CLASSES] = [
    "dhc_down",
    "dhc_up",
    "hc_inject",
    "gdn_qkv_z",
    "gdn_ab_conv",
    "gdn_recurrent",
    "gdn_out",
    "qsa_all",
    "moe_router_pack",
    "moe_w3_gu",
    "moe_w4_dn",
    "shared_expert",
    "ple_embed",
    "lm_head_argmax",
    "other",
];

const OP_TAG_TO_CLASS: [OpClass; 14] = {
    let mut t = [OpClass::Other; 14];
    t[OP_TAG_DHC as usize] = OpClass::DhcDown;
    t[OP_TAG_HC_INJECT as usize] = OpClass::HcInject;
    t[OP_TAG_GDN_QKV_Z as usize] = OpClass::GdnQkvZ;
    t[OP_TAG_GDN_AB_CONV as usize] = OpClass::GdnAbConv;
    t[OP_TAG_GDN_RECURRENT as usize] = OpClass::GdnRecurrent;
    t[OP_TAG_GDN_OUT as usize] = OpClass::GdnOut;
    t[OP_TAG_QSA_ALL as usize] = OpClass::QsaAll;
    t[OP_TAG_MOE_ROUTER_PACK as usize] = OpClass::MoeRouterPack;
    t[OP_TAG_MOE_W3_GU as usize] = OpClass::MoeW3Gu;
    t[OP_TAG_MOE_W4_DN as usize] = OpClass::MoeW4Dn;
    t[OP_TAG_SHARED_EXPERT as usize] = OpClass::SharedExpert;
    t[OP_TAG_PLE_EMBED as usize] = OpClass::PleEmbed;
    t[OP_TAG_LM_HEAD_ARGMAX as usize] = OpClass::LmHeadArgmax;
    t
};

impl OpClass {
    /// Ordered list of all op classes.
    pub const ALL: [Self; NUM_OP_CLASSES] = [
        Self::DhcDown,
        Self::DhcUp,
        Self::HcInject,
        Self::GdnQkvZ,
        Self::GdnAbConv,
        Self::GdnRecurrent,
        Self::GdnOut,
        Self::QsaAll,
        Self::MoeRouterPack,
        Self::MoeW3Gu,
        Self::MoeW4Dn,
        Self::SharedExpert,
        Self::PleEmbed,
        Self::LmHeadArgmax,
        Self::Other,
    ];

    /// Stable snake_case identifier for JSON and table output.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        OP_CLASS_NAMES[self as usize]
    }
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

/// Complete per-op GPU hardware timestamp waterfall report across warm `M=1` decode steps.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct OpProfileReport {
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
fn sbytes(slices: &[DevSlice]) -> u64 {
    slices
        .iter()
        .map(|s| if s.addr != 0 { s.alloc.size as u64 } else { 0 })
        .sum()
}

#[inline]
fn lw_bytes(lw: &LinearWeight) -> u64 {
    sbytes(&[lw.w, lw.s])
}

#[inline]
fn add_dhc(dhc: &DynamicHcDeviceWeights, b: &mut [u64; NUM_OP_CLASSES]) {
    if dhc.active {
        b[OpClass::DhcDown as usize] += sbytes(&[dhc.hc_norm, dhc.inject_w]) + lw_bytes(&dhc.down);
        b[OpClass::DhcUp as usize] += lw_bytes(&dhc.up);
    }
}

/// Computes exact per-token VRAM bytes read/written for each [`OpClass`] from loaded model geometry.
#[must_use]
pub fn compute_op_bytes_per_tok(model: &LoadedModel, pos: usize) -> [u64; NUM_OP_CLASSES] {
    use OpClass::{
        GdnAbConv, GdnOut, GdnQkvZ, GdnRecurrent, HcInject, LmHeadArgmax, MoeRouterPack, MoeW3Gu,
        MoeW4Dn, PleEmbed, QsaAll, SharedExpert,
    };
    let mut b = [0u64; NUM_OP_CLASSES];
    let h = u64::from(model.config.hidden_size);
    let tk = u64::from(model.config.num_experts_per_tok);
    let gu_b = model.expert_lens.gu_bytes() as u64;
    let dn_b = model.expert_lens.dn_bytes() as u64;

    for dl in model.layers.iter() {
        add_dhc(&dl.attn_hc.dhc, &mut b);
        add_dhc(&dl.mlp_hc.dhc, &mut b);
        let sh = dl.shared_expert();
        b[HcInject as usize] += (18 + 2 * u64::from(sh.is_some())) * h;
        match &dl.mixer {
            TokenMixerDeviceWeights::Gdn(gdn) => {
                b[GdnQkvZ as usize] += lw_bytes(&gdn.qkv);
                b[GdnAbConv as usize] += sbytes(&[gdn.a_w, gdn.b_w, gdn.conv_w]);
                b[GdnRecurrent as usize] += sbytes(&[gdn.a_log, gdn.dt_bias, gdn.norm_w]);
                b[GdnOut as usize] += lw_bytes(&gdn.out);
            }
            TokenMixerDeviceWeights::Qsa(qsa) => {
                let mut q =
                    sbytes(&[qsa.qkv_w, qsa.qkv_s, qsa.q_norm, qsa.k_norm]) + lw_bytes(&qsa.o_proj);
                if !qsa.gate_concat {
                    q += sbytes(&[qsa.gate_w, qsa.gate_s]);
                }
                if !qsa.idx_concat {
                    q += sbytes(&[qsa.idx_qk_w, qsa.idx_qk_s]);
                }
                b[QsaAll as usize] += q;
            }
        }
        let sh_gate = sh.map_or(DevSlice::null(), |s| s.gate_w);
        b[MoeRouterPack as usize] += sbytes(&[dl.router_w, dl.router_bias, sh_gate]);
        b[MoeW3Gu as usize] += tk * gu_b;
        b[MoeW4Dn as usize] += tk * dn_b;
        if let Some(sh) = sh {
            b[SharedExpert as usize] += sbytes(&[sh.gu_w, sh.gu_s]) + lw_bytes(&sh.dn);
        }
    }

    b[GdnAbConv as usize] += 2 * sbytes(&[model.slots[0].gdn_conv_all]);
    b[GdnRecurrent as usize] += 2 * sbytes(&[model.slots[0].gdn_rec_all]);
    add_dhc(&model.final_dhc, &mut b);
    let kv_t = (pos + 1).min(model.step_bytes.qsa_budget) as u64;
    b[QsaAll as usize] += kv_t * model.step_bytes.kv_bytes_per_tok;
    if let Some(rp) = model.ple.as_deref() {
        let ns = sbytes(&[rp.norm_key_w, rp.norm_query_w, rp.norm_conv_w, rp.conv_w]);
        b[PleEmbed as usize] += lw_bytes(&rp.key_proj) + lw_bytes(&rp.val_proj) + ns;
    }
    b[LmHeadArgmax as usize] +=
        lw_bytes(&model.lm_head) + 4 * u64::from(model.config.active_lm_head_vocab);
    b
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
    warmup_steps: usize,
    prompt_tokens: usize,
    measured_d2d_bw_gb_s: f64,
) -> OpProfileReport {
    let n = steps.len().max(1) as f64;
    let mut op_launches = [0u64; NUM_OP_CLASSES];
    let mut op_ns = [0.0f64; NUM_OP_CLASSES];
    let mut sums = [0.0f64; 5];
    let mut total_launches = 0u64;
    let mut dropped_launches = 0usize;
    let mut timer_resolution = 0u64;
    let mut valid_bits = 0u32;

    for (wall_ns, ts) in steps {
        let host_ns = (*wall_ns - ts.gpu_span_ns).max(0.0);
        let row = [
            *wall_ns,
            ts.gpu_span_ns,
            ts.kernel_sum_ns,
            ts.gpu_bubbles_ns,
            host_ns,
        ];
        for (dst, v) in sums.iter_mut().zip(row) {
            *dst += v;
        }
        dropped_launches += ts.dropped_launches;
        timer_resolution = ts.timer_resolution;
        valid_bits = ts.valid_bits;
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
    let mut ops = Vec::with_capacity(NUM_OP_CLASSES);
    let mut total_bytes_per_tok = 0u64;
    for cls in OpClass::ALL {
        let idx = cls as usize;
        if cls == OpClass::Other && op_launches[idx] == 0 {
            continue;
        }
        let ms_per_tok = mean_ms(op_ns[idx]);
        let b = bytes_per_op[idx];
        total_bytes_per_tok += b;
        let achieved_gb_s = gb_per_s(b, ms_per_tok);
        let pct_of_measured_bw = if measured_d2d_bw_gb_s > 0.0 && achieved_gb_s > 0.0 {
            (achieved_gb_s / measured_d2d_bw_gb_s) * 100.0
        } else {
            0.0
        };
        ops.push(OpProfileEntry {
            op_class: cls.as_str().to_owned(),
            launches_per_tok: (op_launches[idx] as f64) / n,
            ms_per_tok,
            pct_of_step: ms_per_tok * pct_div,
            bytes_per_tok: b,
            achieved_gb_s,
            pct_of_measured_bw,
        });
    }

    OpProfileReport {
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

type SampleOut<'a> = Option<&'a mut Vec<(f64, StepGpuTimestamps)>>;

fn run_profile_harness<F>(
    model: &mut LoadedModel,
    prompt_ids: &[i32],
    [warmup, measure, mid_off]: [usize; 3],
    bw: f64,
    caller: &str,
    mut run_step: F,
) -> Result<OpProfileReport, EngineError>
where
    F: FnMut(&mut LoadedModel, &mut i32, &mut usize, SampleOut<'_>) -> Result<(), EngineError>,
{
    if prompt_ids.is_empty() {
        return Err(EngineError::Runtime(format!(
            "{caller} requires non-empty prompt_ids"
        )));
    }
    let steps = measure.max(1);
    reset_states(model)?;
    let (mut cur, _) = prefill_tokens(model, prompt_ids, 0, true, false)?;
    let mut pos = prompt_ids.len();
    for _ in 0..warmup {
        run_step(model, &mut cur, &mut pos, None)?;
    }

    let bytes = compute_op_bytes_per_tok(model, pos + mid_off);
    model
        .runtime
        .compute()?
        .enable_kernel_profiling(TIMESTAMP_POOL_CAPACITY)?;
    let mut samples = Vec::with_capacity(steps);
    let res: Result<(), EngineError> = (|| {
        for _ in 0..steps {
            model.runtime.compute()?.clear_kernel_timestamps()?;
            run_step(model, &mut cur, &mut pos, Some(&mut samples))?;
        }
        Ok(())
    })();
    if let Ok(list) = model.runtime.compute() {
        list.disable_kernel_profiling();
    }
    res?;
    Ok(aggregate_op_profile(
        &samples,
        &bytes,
        warmup,
        prompt_ids.len(),
        bw,
    ))
}

fn record_sample(
    model: &mut LoadedModel,
    t0: Instant,
    out: SampleOut<'_>,
) -> Result<(), EngineError> {
    if let Some(samples) = out {
        let wall_ns = t0.elapsed().as_secs_f64() * 1e9;
        if let Some(ts) = model.runtime.compute()?.drain_kernel_timestamps()? {
            samples.push((wall_ns, ts));
        }
    }
    Ok(())
}

/// Executes a calibrated per-op GPU hardware timestamp profile over `measure_steps` warm `M=1`
/// decode steps after prefilling `prompt_ids` and running `warmup_steps` unmeasured decode steps.
pub fn profile_decode_ops(
    model: &mut LoadedModel,
    prompt_ids: &[i32],
    warmup_steps: usize,
    measure_steps: usize,
    measured_d2d_bw_gb_s: f64,
) -> Result<OpProfileReport, EngineError> {
    let s = measure_steps.max(1);
    let cfg = [warmup_steps, s, s / 2];
    let step = |m: &mut LoadedModel, tok: &mut i32, pos: &mut usize, out: SampleOut<'_>| {
        let t0 = Instant::now();
        let (next, _) =
            forward_single_token(m, *tok, *pos, SingleTokenDecodeOpts::decode_no_eplb(false))?;
        record_sample(m, t0, out)?;
        *tok = next;
        *pos += 1;
        Ok(())
    };
    run_profile_harness(
        model,
        prompt_ids,
        cfg,
        measured_d2d_bw_gb_s,
        "profile_decode_ops",
        step,
    )
}

/// Executes a calibrated per-op GPU hardware timestamp profile over `measure_steps` warm `M=2`
/// greedy verify steps (`verify_batch_argmax`) after prefilling `prompt_ids` and running
/// `warmup_steps` unmeasured verify steps.
#[cfg(test)]
pub(crate) fn profile_verify_m2_ops(
    model: &mut LoadedModel,
    vws: &mut VerifyWorkspace,
    prompt_ids: &[i32],
    warmup_steps: usize,
    measure_steps: usize,
    measured_d2d_bw_gb_s: f64,
) -> Result<OpProfileReport, EngineError> {
    let s = measure_steps.max(1);
    if !prompt_ids.is_empty() {
        vws.ensure_allocated(model)?;
    }
    let mut draft = None;
    let mut ids = [0i32; 2];
    let cfg = [warmup_steps, s, s];
    let step = |m: &mut LoadedModel, tok: &mut i32, pos: &mut usize, out: SampleOut<'_>| {
        let measured = out.is_some();
        let t0 = Instant::now();
        verify_batch_argmax(m, vws, &[*tok, draft.unwrap_or(*tok)], *pos, &mut ids)?;
        record_sample(m, t0, out)?;
        commit_verify(m, vws, 2)?;
        if measured {
            m.runtime.compute()?.synchronize()?;
        }
        *tok = ids[1];
        draft = Some(ids[0]);
        *pos += 2;
        Ok(())
    };
    run_profile_harness(
        model,
        prompt_ids,
        cfg,
        measured_d2d_bw_gb_s,
        "profile_verify_m2_ops",
        step,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use xedeek_l0::KernelTimestampRecord;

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

        let r = aggregate_op_profile(&[(4e6, ts)], &bytes, 4, 128, 400.0);
        assert!((r.mean_step_wall_ms - 4.0).abs() < 1e-6);
        assert!((r.mean_kernel_sum_ms - 3.0).abs() < 1e-6);
        assert!((r.gpu_inter_kernel_bubbles_ms - 0.5).abs() < 1e-6);
        assert!((r.host_and_sync_overhead_ms - 0.5).abs() < 1e-6);
        let moe = r.ops.iter().find(|e| e.op_class == "moe_w3_gu").unwrap();
        assert!((moe.achieved_gb_s - 200.0).abs() < 1e-6);
        assert!((moe.pct_of_measured_bw - 50.0).abs() < 1e-6);
    }

    #[test]
    #[ignore = "requires live Arc A770 GPU and Qwen4-35B-A3B model"]
    fn profile_m1_vs_m2_op_classes() {
        use crate::flash_next::loader::load_flash_next_model;
        use crate::flash_next::model_types::FlashNextLoadOptions;
        use std::path::PathBuf;

        const PROMPT: [i32; 73] = [
            248045, 8678, 198, 2523, 513, 264, 22825, 34780, 2781, 261, 13, 6712, 678, 2923, 13909,
            28253, 31626, 4613, 220, 248068, 1076, 248069, 9212, 11, 1179, 2873, 25835, 279, 1534,
            7308, 1238, 220, 248069, 13, 248046, 198, 248045, 846, 198, 44712, 318, 18, 22, 348,
            220, 17, 24, 8, 471, 220, 16, 16, 23, 13, 6712, 678, 944, 303, 220, 248068, 1076,
            248069, 321, 2468, 279, 1534, 7308, 13, 248046, 198, 248045, 74455, 198,
        ];
        let dir = std::env::var_os("XEDEEK_TEST_MODEL_DIR")
            .map_or_else(|| PathBuf::from("models"), PathBuf::from);
        let opts = FlashNextLoadOptions {
            kernels_dir: xedeek_l0::resolve_kernels_path(),
            max_ctx: 16384,
            vram_extra_reserve_bytes: 460 * 1024 * 1024,
            max_batch_size: 1,
            ..FlashNextLoadOptions::default()
        };
        let mut model = load_flash_next_model(dir.join("qwen4-35b-a3b"), &opts).expect("load");
        let m1 = profile_decode_ops(&mut model, &PROMPT, 8, 16, 434.0).expect("profile m1");
        let mut vws = VerifyWorkspace::new();
        let m2 = profile_verify_m2_ops(&mut model, &mut vws, &PROMPT, 8, 16, 434.0).expect("m2");

        reset_states(&mut model).expect("reset");
        let (mut cur, _) = prefill_tokens(&mut model, &PROMPT, 0, true, false).expect("prefill");
        let (mut pos, mut draft, mut ids) = (PROMPT.len(), cur, [0i32; 2]);
        let mut step_m2 = |n: usize| {
            for _ in 0..n {
                verify_batch_argmax(&mut model, &mut vws, &[cur, draft], pos, &mut ids)
                    .expect("m2");
                commit_verify(&mut model, &mut vws, 2).expect("commit");
                (cur, draft, pos) = (ids[1], ids[0], pos + 2);
            }
        };
        step_m2(8);
        let t0 = Instant::now();
        step_m2(16);
        let unprof_ms = (t0.elapsed().as_secs_f64() * 1000.0) / 16.0;
        eprintln!(
            "\nUnprofiled T_verify(M=2)+commit={unprof_ms:.3}ms | M1={:.3}ms vs M2={:.3}ms",
            m1.mean_step_wall_ms, m2.mean_step_wall_ms
        );
    }
}
