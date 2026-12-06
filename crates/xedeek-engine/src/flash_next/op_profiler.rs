//! Per-op GPU hardware timestamp waterfall profiler for `Qwen3.8-Flash-Next` / `Qwen4-35B-A3B`
//! `M=1` decode steps (`--profile-ops`).
//!
//! Zero runtime overhead when disabled: `ImmediateList::set_profile_tag` writes a single `u8`
//! field, and `ImmediateList::launch` skips timestamp attachment whenever `profiler` is `None`.

use std::time::Instant;

use serde::{Deserialize, Serialize};
use xedeek_l0::StepGpuTimestamps;

use crate::flash_next::decode::forward_single_token;
use crate::flash_next::model_types::{DevSlice, LoadedModel};
use crate::flash_next::prefill::prefill_tokens;
use crate::flash_next::runtime_ops::reset_states;
use crate::flash_next::verify::target_verify::{commit_verify, verify_batch_argmax};
use crate::flash_next::verify::VerifyWorkspace;
use crate::EngineError;

pub use crate::flash_next::model_config_types::{
    OP_TAG_DHC, OP_TAG_GDN_AB_CONV, OP_TAG_GDN_OUT, OP_TAG_GDN_QKV_Z, OP_TAG_GDN_RECURRENT,
    OP_TAG_HC_INJECT, OP_TAG_LM_HEAD_ARGMAX, OP_TAG_MOE_ROUTER_PACK, OP_TAG_MOE_W3_GU,
    OP_TAG_MOE_W4_DN, OP_TAG_PLE_EMBED, OP_TAG_QSA_ALL, OP_TAG_SHARED_EXPERT, OP_TAG_UNCLASSIFIED,
};

/// Number of tracked op classes (including `Other`).
const NUM_OP_CLASSES: usize = 15;
/// Preallocated timestamp event pool size per decode step (Qwen4-35B-A3B launches ~690 kernels/tok).
const TIMESTAMP_POOL_CAPACITY: u32 = 2048;

/// Disjoint op class buckets for `M=1` decode waterfall attribution.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(usize)]
pub enum OpClass {
    /// Dynamic Hyper-Connections norm + down projection + SiLU (`81×`).
    DhcDown = 0,
    /// Dynamic Hyper-Connections up projection + gated 4-stream mix (`81×`).
    DhcUp = 1,
    /// Hyper-Connections residual block injection (`80×`).
    HcInject = 2,
    /// GDN QKV + Z projection (`30×`).
    GdnQkvZ = 3,
    /// GDN A/B projection + Conv1D-SiLU (`30×`).
    GdnAbConv = 4,
    /// GDN recurrent state step (`30×`).
    GdnRecurrent = 5,
    /// GDN output projection (`30×`).
    GdnOut = 6,
    /// QSA attention layers (`10×`: proj + norm/RoPE/KV + idx + GQA + out).
    QsaAll = 7,
    /// MoE router top-k + `moe_build_hot_pack_dev` (`40×`).
    MoeRouterPack = 8,
    /// MoE routed experts W3A16/W4A16 gate+up+SwiGLU (`40×`).
    MoeW3Gu = 9,
    /// MoE routed experts W4A16/W3A16 down+accum (`40×`).
    MoeW4Dn = 10,
    /// Shared expert gate+up+SiLU + down (`40×`).
    SharedExpert = 11,
    /// Layer-1 PLE projection + gate/conv/add (`1×`).
    PleEmbed = 12,
    /// LM head projection + GPU argmax (`1×`).
    LmHeadArgmax = 13,
    /// Any other unclassified kernel launch.
    Other = 14,
}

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
        match self {
            Self::DhcDown => "dhc_down",
            Self::DhcUp => "dhc_up",
            Self::HcInject => "hc_inject",
            Self::GdnQkvZ => "gdn_qkv_z",
            Self::GdnAbConv => "gdn_ab_conv",
            Self::GdnRecurrent => "gdn_recurrent",
            Self::GdnOut => "gdn_out",
            Self::QsaAll => "qsa_all",
            Self::MoeRouterPack => "moe_router_pack",
            Self::MoeW3Gu => "moe_w3_gu",
            Self::MoeW4Dn => "moe_w4_dn",
            Self::SharedExpert => "shared_expert",
            Self::PleEmbed => "ple_embed",
            Self::LmHeadArgmax => "lm_head_argmax",
            Self::Other => "other",
        }
    }
}

/// Classifies a `(profile_tag, kernel_name)` pair into its [`OpClass`] bucket.
#[must_use]
pub fn classify_kernel_record(tag: u8, kernel_name: &str) -> OpClass {
    match tag {
        OP_TAG_DHC => {
            if kernel_name.contains("up_gated") || kernel_name.contains("gated_mix") {
                OpClass::DhcUp
            } else {
                OpClass::DhcDown
            }
        }
        OP_TAG_HC_INJECT => OpClass::HcInject,
        OP_TAG_GDN_QKV_Z => OpClass::GdnQkvZ,
        OP_TAG_GDN_AB_CONV => OpClass::GdnAbConv,
        OP_TAG_GDN_RECURRENT => OpClass::GdnRecurrent,
        OP_TAG_GDN_OUT => OpClass::GdnOut,
        OP_TAG_QSA_ALL => OpClass::QsaAll,
        OP_TAG_MOE_ROUTER_PACK => OpClass::MoeRouterPack,
        OP_TAG_MOE_W3_GU => OpClass::MoeW3Gu,
        OP_TAG_MOE_W4_DN => OpClass::MoeW4Dn,
        OP_TAG_SHARED_EXPERT => OpClass::SharedExpert,
        OP_TAG_PLE_EMBED => OpClass::PleEmbed,
        OP_TAG_LM_HEAD_ARGMAX => OpClass::LmHeadArgmax,
        _ => OpClass::Other,
    }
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
    /// Percentage of total step wall time (`ms_per_tok / mean_step_wall_ms * 100`).
    pub pct_of_step: f64,
    /// Exact VRAM bytes read/written per decode token for this op class.
    pub bytes_per_tok: u64,
    /// Achieved effective VRAM bandwidth (`bytes_per_tok / (ms_per_tok * 1e6)`) in GB/s.
    pub achieved_gb_s: f64,
    /// Achieved bandwidth as a percentage of measured Arc A770 D2D bandwidth.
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
    /// Mean GPU inter-kernel dispatch / `PIPE_CONTROL` bubble time (`gpu_span - kernel_sum`) in ms.
    pub gpu_inter_kernel_bubbles_ms: f64,
    /// GPU inter-kernel bubbles as a percentage of `mean_step_wall_ms`.
    pub gpu_inter_kernel_bubbles_pct: f64,
    /// Mean host submission + synchronization overhead (`step_wall - gpu_span`) in ms.
    pub host_and_sync_overhead_ms: f64,
    /// Host + sync overhead as a percentage of `mean_step_wall_ms`.
    pub host_and_sync_overhead_pct: f64,
    /// Mean total kernel launches per decode token.
    pub total_launches_per_tok: f64,
    /// Total launches dropped due to timestamp pool exhaustion (should always be `0`).
    pub dropped_launches: usize,
    /// Sum of exact VRAM bytes per token across all op classes.
    pub total_bytes_per_tok: u64,
    /// Whole-step effective bandwidth (`total_bytes_per_tok / (mean_step_wall_ms * 1e6)`) in GB/s.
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
fn slice_bytes(s: DevSlice) -> u64 {
    if s.addr != 0 {
        s.alloc.size as u64
    } else {
        0
    }
}

/// Computes exact per-token VRAM bytes read/written for each [`OpClass`] from loaded model geometry.
#[must_use]
pub fn compute_op_bytes_per_tok(model: &LoadedModel, pos: usize) -> [u64; NUM_OP_CLASSES] {
    let mut bytes = [0u64; NUM_OP_CLASSES];
    let hidden = u64::from(model.config.hidden_size);
    let top_k = u64::from(model.config.num_experts_per_tok);
    let gu_expert_bytes = (model.gu_qw_u32 * 4 + model.gu_sc_bytes) as u64;
    let dn_expert_bytes = (model.dn_qw_u32 * 4 + model.dn_sc_bytes) as u64;

    let add_dhc_bytes = |dhc: &crate::flash_next::model_types::DynamicHcDeviceWeights,
                         b: &mut [u64; NUM_OP_CLASSES]| {
        if dhc.active {
            b[OpClass::DhcDown as usize] += slice_bytes(dhc.hc_norm)
                + slice_bytes(dhc.inject_w)
                + slice_bytes(dhc.down.w)
                + slice_bytes(dhc.down.s);
            b[OpClass::DhcUp as usize] += slice_bytes(dhc.up.w) + slice_bytes(dhc.up.s);
        }
    };

    for dl in model.layers.iter() {
        add_dhc_bytes(&dl.attn_dhc, &mut bytes);
        add_dhc_bytes(&dl.mlp_dhc, &mut bytes);

        // Attention/GDN hc_block_inject: read x_hc (4H f16) + block_out (H f16) + write x_hc (4H f16).
        bytes[OpClass::HcInject as usize] += (4 * hidden * 2) * 2 + hidden * 2;
        // MLP hc_dual_block_inject: read x_hc (4H f16) + moe_out (H f16) + shared_out (H f16) + write x_hc (4H f16).
        let has_shared = dl.shared_gu_w.addr != 0;
        bytes[OpClass::HcInject as usize] +=
            (4 * hidden * 2) * 2 + hidden * 2 + if has_shared { hidden * 2 } else { 0 };

        if dl.is_gdn {
            bytes[OpClass::GdnQkvZ as usize] +=
                slice_bytes(dl.gdn_qkv_w) + slice_bytes(dl.gdn_qkv_s);
            bytes[OpClass::GdnAbConv as usize] +=
                slice_bytes(dl.gdn_a_w) + slice_bytes(dl.gdn_b_w) + slice_bytes(dl.gdn_conv_w);
            bytes[OpClass::GdnRecurrent as usize] += slice_bytes(dl.gdn_a_log)
                + slice_bytes(dl.gdn_dt_bias)
                + slice_bytes(dl.gdn_norm_w);
            bytes[OpClass::GdnOut as usize] +=
                slice_bytes(dl.gdn_out.w) + slice_bytes(dl.gdn_out.s);
        } else {
            bytes[OpClass::QsaAll as usize] += slice_bytes(dl.qkv_w)
                + slice_bytes(dl.qkv_s)
                + if dl.qsa_gate_concat {
                    0
                } else {
                    slice_bytes(dl.gate_w) + slice_bytes(dl.gate_s)
                }
                + if dl.qsa_idx_concat {
                    0
                } else {
                    slice_bytes(dl.idx_qk_w) + slice_bytes(dl.idx_qk_s)
                }
                + slice_bytes(dl.q_norm)
                + slice_bytes(dl.k_norm)
                + slice_bytes(dl.o_proj.w)
                + slice_bytes(dl.o_proj.s);
        }

        bytes[OpClass::MoeRouterPack as usize] +=
            slice_bytes(dl.router_w) + slice_bytes(dl.router_bias) + slice_bytes(dl.shared_gate_w);
        bytes[OpClass::MoeW3Gu as usize] += top_k * gu_expert_bytes;
        bytes[OpClass::MoeW4Dn as usize] += top_k * dn_expert_bytes;
        if has_shared {
            bytes[OpClass::SharedExpert as usize] += slice_bytes(dl.shared_gu_w)
                + slice_bytes(dl.shared_gu_s)
                + slice_bytes(dl.shared_dn.w)
                + slice_bytes(dl.shared_dn.s);
        }
    }

    // Persistent GDN conv & recurrent state (R+W across all GDN layers for 1 active slot).
    bytes[OpClass::GdnAbConv as usize] += 2 * slice_bytes(model.gdn_conv_all);
    bytes[OpClass::GdnRecurrent as usize] += 2 * slice_bytes(model.gdn_rec_all);

    // Final DHC collapse (81st DHC)
    add_dhc_bytes(&model.final_dhc, &mut bytes);

    // QSA KV cache reads at current sequence position `pos`
    let attended = if pos >= model.step_bytes.qsa_budget {
        model.step_bytes.qsa_budget.min(pos + 1)
    } else {
        pos + 1
    };
    bytes[OpClass::QsaAll as usize] += (attended as u64) * model.step_bytes.kv_bytes_per_tok;

    // Layer-1 Real PLE weights
    if let Some(rp) = model.ple.real_state() {
        bytes[OpClass::PleEmbed as usize] += slice_bytes(rp.key_proj.w)
            + slice_bytes(rp.key_proj.s)
            + slice_bytes(rp.val_proj.w)
            + slice_bytes(rp.val_proj.s)
            + slice_bytes(rp.norm_key_w)
            + slice_bytes(rp.norm_query_w)
            + slice_bytes(rp.norm_conv_w)
            + slice_bytes(rp.conv_w);
    }

    // LM head weights + logits FP16 write/read for argmax
    let vocab = u64::from(model.config.active_lm_head_vocab);
    bytes[OpClass::LmHeadArgmax as usize] +=
        slice_bytes(model.lm_head.w) + slice_bytes(model.lm_head.s) + 2 * vocab * 2;

    bytes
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
    let mut sum_wall_ns = 0.0f64;
    let mut sum_gpu_span_ns = 0.0f64;
    let mut sum_kernel_ns = 0.0f64;
    let mut sum_bubbles_ns = 0.0f64;
    let mut sum_host_ns = 0.0f64;
    let mut total_launches = 0u64;
    let mut dropped_launches = 0usize;
    let mut timer_resolution = 0u64;
    let mut valid_bits = 0u32;

    for (wall_ns, ts) in steps {
        sum_wall_ns += *wall_ns;
        sum_gpu_span_ns += ts.gpu_span_ns;
        sum_kernel_ns += ts.kernel_sum_ns;
        sum_bubbles_ns += ts.gpu_bubbles_ns;
        sum_host_ns += (*wall_ns - ts.gpu_span_ns).max(0.0);
        dropped_launches += ts.dropped_launches;
        timer_resolution = ts.timer_resolution;
        valid_bits = ts.valid_bits;
        for rec in &ts.records {
            let cls = classify_kernel_record(rec.tag, &rec.kernel_name);
            op_launches[cls as usize] += 1;
            op_ns[cls as usize] += rec.duration_ns;
            total_launches += 1;
        }
    }

    let mean_step_wall_ms = (sum_wall_ns / n) / 1_000_000.0;
    let mean_gpu_span_ms = (sum_gpu_span_ns / n) / 1_000_000.0;
    let mean_kernel_sum_ms = (sum_kernel_ns / n) / 1_000_000.0;
    let gpu_inter_kernel_bubbles_ms = (sum_bubbles_ns / n) / 1_000_000.0;
    let host_and_sync_overhead_ms = (sum_host_ns / n) / 1_000_000.0;
    let pct_div = if mean_step_wall_ms > 0.0 {
        100.0 / mean_step_wall_ms
    } else {
        0.0
    };

    let mut ops = Vec::with_capacity(NUM_OP_CLASSES);
    let mut total_bytes_per_tok = 0u64;
    for cls in OpClass::ALL {
        let idx = cls as usize;
        if cls == OpClass::Other && op_launches[idx] == 0 {
            continue;
        }
        let launches_per_tok = (op_launches[idx] as f64) / n;
        let ms_per_tok = (op_ns[idx] / n) / 1_000_000.0;
        let pct_of_step = ms_per_tok * pct_div;
        let b = bytes_per_op[idx];
        total_bytes_per_tok += b;
        let achieved_gb_s = if ms_per_tok > 0.0 && b > 0 {
            (b as f64) / (ms_per_tok * 1_000_000.0)
        } else {
            0.0
        };
        let pct_of_measured_bw = if measured_d2d_bw_gb_s > 0.0 && achieved_gb_s > 0.0 {
            (achieved_gb_s / measured_d2d_bw_gb_s) * 100.0
        } else {
            0.0
        };
        ops.push(OpProfileEntry {
            op_class: cls.as_str().to_owned(),
            launches_per_tok,
            ms_per_tok,
            pct_of_step,
            bytes_per_tok: b,
            achieved_gb_s,
            pct_of_measured_bw,
        });
    }

    let effective_step_gb_s = if mean_step_wall_ms > 0.0 && total_bytes_per_tok > 0 {
        (total_bytes_per_tok as f64) / (mean_step_wall_ms * 1_000_000.0)
    } else {
        0.0
    };

    OpProfileReport {
        warmup_steps,
        measured_steps: steps.len(),
        prompt_tokens,
        mean_step_wall_ms,
        mean_gpu_span_ms,
        mean_kernel_sum_ms,
        gpu_inter_kernel_bubbles_ms,
        gpu_inter_kernel_bubbles_pct: gpu_inter_kernel_bubbles_ms * pct_div,
        host_and_sync_overhead_ms,
        host_and_sync_overhead_pct: host_and_sync_overhead_ms * pct_div,
        total_launches_per_tok: (total_launches as f64) / n,
        dropped_launches,
        total_bytes_per_tok,
        effective_step_gb_s,
        measured_d2d_bw_gb_s,
        timer_resolution,
        kernel_timestamp_valid_bits: valid_bits,
        ops,
    }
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
    if prompt_ids.is_empty() {
        return Err(EngineError::Runtime(
            "profile_decode_ops requires non-empty prompt_ids".into(),
        ));
    }
    let measure_steps = measure_steps.max(1);
    reset_states(model)?;

    let (mut cur_tok, _) = prefill_tokens(model, prompt_ids, 0, true, false)?;
    let mut pos = prompt_ids.len();

    for _ in 0..warmup_steps {
        let (next_tok, _) = forward_single_token(model, cur_tok, pos, true, false, false, false)?;
        cur_tok = next_tok;
        pos += 1;
    }

    let mid_pos = pos + measure_steps / 2;
    let bytes_per_op = compute_op_bytes_per_tok(model, mid_pos);

    model
        .runtime
        .compute()?
        .enable_kernel_profiling(TIMESTAMP_POOL_CAPACITY)?;

    let mut samples: Vec<(f64, StepGpuTimestamps)> = Vec::with_capacity(measure_steps);
    let profile_res: Result<(), EngineError> = (|| {
        for _ in 0..measure_steps {
            model.runtime.compute()?.clear_kernel_timestamps()?;
            let t0 = Instant::now();
            let (next_tok, _) =
                forward_single_token(model, cur_tok, pos, true, false, false, false)?;
            let wall_ns = t0.elapsed().as_secs_f64() * 1_000_000_000.0;
            if let Some(ts) = model.runtime.compute()?.drain_kernel_timestamps()? {
                samples.push((wall_ns, ts));
            }
            cur_tok = next_tok;
            pos += 1;
        }
        Ok(())
    })();

    if let Ok(list) = model.runtime.compute() {
        list.disable_kernel_profiling();
    }
    profile_res?;

    Ok(aggregate_op_profile(
        &samples,
        &bytes_per_op,
        warmup_steps,
        prompt_ids.len(),
        measured_d2d_bw_gb_s,
    ))
}

/// Executes a calibrated per-op GPU hardware timestamp profile over `measure_steps` warm `M=2`
/// greedy verify steps (`verify_batch_argmax`) after prefilling `prompt_ids` and running
/// `warmup_steps` unmeasured verify steps.
pub fn profile_verify_m2_ops(
    model: &mut LoadedModel,
    vws: &mut VerifyWorkspace,
    prompt_ids: &[i32],
    warmup_steps: usize,
    measure_steps: usize,
    measured_d2d_bw_gb_s: f64,
) -> Result<OpProfileReport, EngineError> {
    if prompt_ids.is_empty() {
        return Err(EngineError::Runtime(
            "profile_verify_m2_ops requires non-empty prompt_ids".into(),
        ));
    }
    let measure_steps = measure_steps.max(1);
    vws.ensure_allocated(model, &[])?;
    reset_states(model)?;

    let (mut cur_tok, _) = prefill_tokens(model, prompt_ids, 0, true, false)?;
    let mut pos = prompt_ids.len();
    let mut draft_tok = cur_tok;
    let mut argmax_ids = [0i32; 2];

    for _ in 0..warmup_steps {
        verify_batch_argmax(model, vws, &[cur_tok, draft_tok], pos, &mut argmax_ids)?;
        commit_verify(model, vws, 2)?;
        cur_tok = argmax_ids[1];
        draft_tok = argmax_ids[0];
        pos += 2;
    }

    let mid_pos = pos + measure_steps;
    let bytes_per_op = compute_op_bytes_per_tok(model, mid_pos);

    model
        .runtime
        .compute()?
        .enable_kernel_profiling(TIMESTAMP_POOL_CAPACITY)?;

    let mut samples: Vec<(f64, StepGpuTimestamps)> = Vec::with_capacity(measure_steps);
    let profile_res: Result<(), EngineError> = (|| {
        for _ in 0..measure_steps {
            model.runtime.compute()?.clear_kernel_timestamps()?;
            let t0 = Instant::now();
            verify_batch_argmax(model, vws, &[cur_tok, draft_tok], pos, &mut argmax_ids)?;
            let wall_ns = t0.elapsed().as_secs_f64() * 1_000_000_000.0;
            if let Some(ts) = model.runtime.compute()?.drain_kernel_timestamps()? {
                samples.push((wall_ns, ts));
            }
            commit_verify(model, vws, 2)?;
            model.runtime.compute()?.synchronize()?;
            cur_tok = argmax_ids[1];
            draft_tok = argmax_ids[0];
            pos += 2;
        }
        Ok(())
    })();

    if let Ok(list) = model.runtime.compute() {
        list.disable_kernel_profiling();
    }
    profile_res?;

    Ok(aggregate_op_profile(
        &samples,
        &bytes_per_op,
        warmup_steps,
        prompt_ids.len(),
        measured_d2d_bw_gb_s,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use xedeek_l0::KernelTimestampRecord;

    #[test]
    fn classifies_dhc_down_and_up_and_aggregates_waterfall_conservation() {
        assert_eq!(
            classify_kernel_record(
                OP_TAG_DHC,
                "launch_dhc4_fused_norm_down_silu_implILi1ELi10EE"
            ),
            OpClass::DhcDown
        );
        assert_eq!(
            classify_kernel_record(OP_TAG_DHC, "launch_dhc4_fused_up_gated_mix_implILi1ELi2EE"),
            OpClass::DhcUp
        );
        assert_eq!(
            classify_kernel_record(OP_TAG_MOE_W3_GU, "moe_w3a16_gate_up_swiglu"),
            OpClass::MoeW3Gu
        );

        let ts = StepGpuTimestamps {
            records: vec![
                KernelTimestampRecord {
                    tag: OP_TAG_MOE_W3_GU,
                    kernel_name: "moe_w3a16_gate_up_swiglu".into(),
                    start_tick: 100,
                    end_tick: 200,
                    duration_ns: 2_000_000.0,
                },
                KernelTimestampRecord {
                    tag: OP_TAG_LM_HEAD_ARGMAX,
                    kernel_name: "w4a16_linear".into(),
                    start_tick: 250,
                    end_tick: 350,
                    duration_ns: 1_000_000.0,
                },
            ],
            gpu_span_ns: 3_500_000.0,
            kernel_sum_ns: 3_000_000.0,
            gpu_bubbles_ns: 500_000.0,
            dropped_launches: 0,
            timer_resolution: 19_200_000,
            valid_bits: 32,
        };

        let mut bytes = [0u64; NUM_OP_CLASSES];
        bytes[OpClass::MoeW3Gu as usize] = 400_000_000;
        bytes[OpClass::LmHeadArgmax as usize] = 200_000_000;

        let report = aggregate_op_profile(&[(4_000_000.0, ts)], &bytes, 4, 128, 400.0);
        assert!((report.mean_step_wall_ms - 4.0).abs() < 1e-6);
        assert!((report.mean_kernel_sum_ms - 3.0).abs() < 1e-6);
        assert!((report.gpu_inter_kernel_bubbles_ms - 0.5).abs() < 1e-6);
        assert!((report.host_and_sync_overhead_ms - 0.5).abs() < 1e-6);
        let moe = report
            .ops
            .iter()
            .find(|e| e.op_class == "moe_w3_gu")
            .unwrap();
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
        let model_dir = std::env::var_os("XEDEEK_TEST_MODEL_DIR")
            .map_or_else(|| PathBuf::from("models"), PathBuf::from);
        let model_path = model_dir.join("qwen4-35b-a3b");
        let opts = FlashNextLoadOptions {
            kernels_dir: xedeek_l0::resolve_kernels_path(),
            max_ctx: 16384,
            vram_extra_reserve_bytes: 460 * 1024 * 1024,
            max_batch_size: 1,
            ..FlashNextLoadOptions::default()
        };
        let mut model = load_flash_next_model(&model_path, &opts).expect("load model");
        let min_cap = model.layer_hot_caps.iter().copied().min().unwrap_or(0);
        let max_cap = model.layer_hot_caps.iter().copied().max().unwrap_or(0);
        let m1 = profile_decode_ops(&mut model, &PROMPT, 8, 16, 434.0).expect("profile m1");
        let mut vws = VerifyWorkspace::new();
        let m2 =
            profile_verify_m2_ops(&mut model, &mut vws, &PROMPT, 8, 16, 434.0).expect("profile m2");

        // Unprofiled wall-time measurement (zero timestamp event overhead)
        reset_states(&mut model).expect("reset unprof");
        let (mut cur, _) =
            prefill_tokens(&mut model, &PROMPT, 0, true, false).expect("prefill unprof");
        let mut pos = PROMPT.len();
        let mut draft = cur;
        let mut argmax_ids = [0i32; 2];
        for _ in 0..8 {
            verify_batch_argmax(&mut model, &mut vws, &[cur, draft], pos, &mut argmax_ids)
                .expect("wu");
            commit_verify(&mut model, &mut vws, 2).expect("wu commit");
            cur = argmax_ids[1];
            draft = argmax_ids[0];
            pos += 2;
        }
        let t_m2 = Instant::now();
        for _ in 0..16 {
            verify_batch_argmax(&mut model, &mut vws, &[cur, draft], pos, &mut argmax_ids)
                .expect("m2");
            commit_verify(&mut model, &mut vws, 2).expect("m2 commit");
            cur = argmax_ids[1];
            draft = argmax_ids[0];
            pos += 2;
        }
        let unprof_m2_ms = (t_m2.elapsed().as_secs_f64() * 1000.0) / 16.0;
        eprintln!("\n>>> Unprofiled T_verify(M=2) + commit = {unprof_m2_ms:.3} ms <<<");

        eprintln!(
            "\n=== M=1 vs M=2 OpClass Waterfall (hot_cap={min_cap}..{max_cap}, 16 steps) ==="
        );
        eprintln!(
            "{:<18} | {:>7} {:>5} {:>6} | {:>7} {:>5} {:>6} | {:>8}",
            "op_class", "M1_ms", "M1_L", "M1_GBs", "M2_ms", "M2_L", "M2_GBs", "Delta_ms"
        );
        eprintln!("{}", "-".repeat(80));
        for cls in OpClass::ALL {
            let name = cls.as_str();
            let e1 = m1.ops.iter().find(|e| e.op_class == name);
            let e2 = m2.ops.iter().find(|e| e.op_class == name);
            let (ms1, l1, g1) = e1.map_or((0.0, 0.0, 0.0), |e| {
                (e.ms_per_tok, e.launches_per_tok, e.achieved_gb_s)
            });
            let (ms2, l2, g2) = e2.map_or((0.0, 0.0, 0.0), |e| {
                (e.ms_per_tok, e.launches_per_tok, e.achieved_gb_s)
            });
            if ms1 == 0.0 && ms2 == 0.0 && l1 == 0.0 && l2 == 0.0 {
                continue;
            }
            eprintln!(
                "{:<18} | {:>7.3} {:>5.1} {:>6.1} | {:>7.3} {:>5.1} {:>6.1} | {:>+8.3}",
                name,
                ms1,
                l1,
                g1,
                ms2,
                l2,
                g2,
                ms2 - ms1
            );
        }
        eprintln!("{}", "-".repeat(80));
        eprintln!(
            "{:<18} | {:>7.3} {:>5.1} {:>6.1} | {:>7.3} {:>5.1} {:>6.1} | {:>+8.3}",
            "kernel_sum",
            m1.mean_kernel_sum_ms,
            m1.total_launches_per_tok,
            0.0,
            m2.mean_kernel_sum_ms,
            m2.total_launches_per_tok,
            0.0,
            m2.mean_kernel_sum_ms - m1.mean_kernel_sum_ms
        );
        eprintln!(
            "{:<18} | {:>7.3} {:>5} {:>6} | {:>7.3} {:>5} {:>6} | {:>+8.3}",
            "gpu_bubbles",
            m1.gpu_inter_kernel_bubbles_ms,
            "",
            "",
            m2.gpu_inter_kernel_bubbles_ms,
            "",
            "",
            m2.gpu_inter_kernel_bubbles_ms - m1.gpu_inter_kernel_bubbles_ms
        );
        eprintln!(
            "{:<18} | {:>7.3} {:>5} {:>6} | {:>7.3} {:>5} {:>6} | {:>+8.3}",
            "host_sync",
            m1.host_and_sync_overhead_ms,
            "",
            "",
            m2.host_and_sync_overhead_ms,
            "",
            "",
            m2.host_and_sync_overhead_ms - m1.host_and_sync_overhead_ms
        );
        eprintln!(
            "{:<18} | {:>7.3} {:>5} {:>6.1} | {:>7.3} {:>5} {:>6.1} | {:>+8.3}",
            "STEP_WALL",
            m1.mean_step_wall_ms,
            "",
            m1.effective_step_gb_s,
            m2.mean_step_wall_ms,
            "",
            m2.effective_step_gb_s,
            m2.mean_step_wall_ms - m1.mean_step_wall_ms
        );
    }
}
