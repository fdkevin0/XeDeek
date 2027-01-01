//! First-principles bandwidth & latency roofline cost gate for speculative decoding.
//!
//! Predicts expected decode speedup `S = expected_tokens * T_target(1) / (T_draft + T_verify)`
//! from target active bytes per token, MoE sparsity / cold-expert amplification, draft VRAM
//! eviction overhead, and drafter strategy. Used to gate negative-ROI (`< 1.0x`) speculative
//! paths in automatic mode while still allowing explicit `--spec` overrides.

use xedeek_core::{ModelConfig, ModelFamily, ScaleKind, TensorDType};
use xedeek_gpu::GpuArchSpec;
use xedeek_sys::HardwareProfile;

/// Resolves sustained device VRAM bandwidth (`GB/s`) from a calibrated [`HardwareProfile`],
/// falling back to `0.65 * GpuArchSpec::theoretical_bw_gb_s` when uncalibrated.
#[must_use]
pub fn resolve_vram_bandwidth_gb_s(
    profile: Option<&HardwareProfile>,
    gpu_arch: Option<&GpuArchSpec>,
) -> f64 {
    if let Some(bw) = profile
        .map(|p| p.gpu.d2d_copy_gb_s)
        .filter(|v| v.is_finite() && *v > 0.0)
    {
        return bw;
    }
    gpu_arch
        .unwrap_or(GpuArchSpec::default_fallback())
        .estimated_sustained_bw_gb_s()
}

/// Speculative drafter architecture evaluated by [`evaluate_spec_roofline`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SpecStrategy {
    /// Target-embedded 1..3-layer MTP head reusing target hot-expert state.
    EmbeddedMtp,
    /// External 5-layer DFlash2 block-diffusion drafter with auxiliary hidden capture.
    DFlash2,
    /// External 1-layer EAGLE-3 autoregressive draft head.
    Eagle3,
}

impl SpecStrategy {
    /// Short lowercase label for logs and telemetry.
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::EmbeddedMtp => "embedded_mtp",
            Self::DFlash2 => "dflash2",
            Self::Eagle3 => "eagle3",
        }
    }
}

/// Physical and architectural parameters for speculative roofline cost estimation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SpecRooflineInput {
    /// Target model family.
    pub family: ModelFamily,
    /// Speculative drafter strategy under evaluation.
    pub strategy: SpecStrategy,
    /// Estimated active target weight bytes touched per single-token decode step.
    pub active_weight_bytes: u64,
    /// Total checkpoint weight bytes across all layers (including cold MoE experts).
    pub total_weight_bytes: u64,
    /// Number of target decoder layers (`L`).
    pub num_layers: usize,
    /// Configured speculative burst length (`k`, clamped to `1..=7`).
    pub draft_k: usize,
    /// Additional VRAM reserved by an external draft model (reduces MoE hot-expert capacity).
    pub draft_vram_reserve_bytes: u64,
    /// Effective VRAM budget available to the target runner.
    pub vram_cap_bytes: u64,
    /// Effective sustained device memory bandwidth (`GB/s`).
    pub vram_bandwidth_gb_s: f64,
}

impl SpecRooflineInput {
    /// Derives roofline cost inputs directly from a parsed [`ModelConfig`] assuming 4-bit
    /// effective weight density.
    #[must_use]
    pub fn from_model_config(
        cfg: &ModelConfig,
        strategy: SpecStrategy,
        draft_k: usize,
        draft_vram_reserve_bytes: u64,
        vram_cap_bytes: u64,
    ) -> Self {
        Self::from_model_config_with_dtype(
            cfg,
            None,
            strategy,
            draft_k,
            draft_vram_reserve_bytes,
            vram_cap_bytes,
        )
    }

    /// Derives roofline cost inputs from a parsed [`ModelConfig`] and effective weight [`TensorDType`].
    #[must_use]
    pub fn from_model_config_with_dtype(
        cfg: &ModelConfig,
        weight_dtype: Option<TensorDType>,
        strategy: SpecStrategy,
        draft_k: usize,
        draft_vram_reserve_bytes: u64,
        vram_cap_bytes: u64,
    ) -> Self {
        let (active_weight_bytes, total_weight_bytes) =
            estimate_active_and_total_bytes_for_dtype(cfg, weight_dtype);
        let active_layers = effective_active_layer_count(cfg);
        Self {
            family: cfg.family,
            strategy,
            active_weight_bytes,
            total_weight_bytes,
            num_layers: active_layers,
            draft_k: draft_k.clamp(1, 7),
            draft_vram_reserve_bytes,
            vram_cap_bytes,
            vram_bandwidth_gb_s: resolve_vram_bandwidth_gb_s(None, None),
        }
    }

    /// Injects sustained VRAM bandwidth from a calibrated [`HardwareProfile`] (or
    /// `0.65 * GpuArchSpec::theoretical_bw_gb_s` when uncalibrated).
    #[must_use]
    pub fn with_hardware_profile(
        self,
        profile: Option<&HardwareProfile>,
        gpu_arch: Option<&GpuArchSpec>,
    ) -> Self {
        self.with_bandwidth_gb_s(resolve_vram_bandwidth_gb_s(profile, gpu_arch))
    }

    /// Overrides the sustained device memory bandwidth (`GB/s`) when a measured profile is available.
    #[must_use]
    pub fn with_bandwidth_gb_s(mut self, bw_gb_s: f64) -> Self {
        if bw_gb_s.is_finite() && bw_gb_s > 0.0 {
            self.vram_bandwidth_gb_s = bw_gb_s;
        }
        self
    }
}

/// Outcome of [`evaluate_spec_roofline`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum SpecRooflineVerdict {
    /// Speculative decoding is predicted to achieve `>= 1.0x` decode speedup.
    Allow {
        /// Predicted steady-state decode speedup vs pure autoregressive decode (`>= 1.0`).
        predicted_speedup: f64,
        /// Estimated pure single-token target latency (`ms`).
        target_step_ms: f64,
        /// Estimated speculative round latency (`T_draft + T_verify`, `ms`).
        spec_round_ms: f64,
        /// Expected committed tokens per speculative round.
        expected_tokens: f64,
    },
    /// Speculative decoding is predicted to regress decode speed (`< 1.0x`) and should be gated
    /// unless explicitly forced by the user.
    Skip {
        /// Predicted steady-state decode speedup vs pure autoregressive decode (`< 1.0`).
        predicted_speedup: f64,
        /// Estimated pure single-token target latency (`ms`).
        target_step_ms: f64,
        /// Estimated speculative round latency (`T_draft + T_verify`, `ms`).
        spec_round_ms: f64,
        /// Expected committed tokens per speculative round.
        expected_tokens: f64,
        /// Concise physics-based explanation for skipping automatic speculation.
        reason: &'static str,
    },
}

impl SpecRooflineVerdict {
    /// Returns `true` when the roofline check predicts net speedup (`>= 1.0x`).
    #[must_use]
    pub const fn is_allow(self) -> bool {
        matches!(self, Self::Allow { .. })
    }

    /// Returns the predicted decode speedup ratio (`> 0.0`).
    #[must_use]
    pub const fn predicted_speedup(self) -> f64 {
        match self {
            Self::Allow {
                predicted_speedup, ..
            }
            | Self::Skip {
                predicted_speedup, ..
            } => predicted_speedup,
        }
    }
}

fn effective_active_layer_count(cfg: &ModelConfig) -> usize {
    let phys = cfg.num_hidden_layers.max(1) as usize;
    if cfg.residual.loop_count > 1 && cfg.residual.loop_end_layer > cfg.residual.loop_start_layer {
        let looped = (cfg.residual.loop_end_layer - cfg.residual.loop_start_layer) as usize;
        phys.saturating_add(looped.saturating_mul((cfg.residual.loop_count - 1) as usize))
    } else {
        phys
    }
}

/// Rational bytes-per-parameter `(num, den)` derived directly from [`xedeek_core::QuantSpec`].
const fn bytes_per_param_ratio(dtype: Option<TensorDType>) -> (u64, u64) {
    // Canonical reference tile `[16, 256]` is divisible by every format's `tile_n` and `k_block`.
    const REF_N: usize = 16;
    const REF_K: usize = 256;
    const REF_PARAMS: u64 = (REF_N * REF_K) as u64;
    match dtype {
        None => (9, 16),
        Some(dt) => match dt.quant_spec() {
            Some(spec) => {
                let qw_bytes = if spec.u32_per_tile_group == 0 {
                    REF_N * REF_K * 2
                } else {
                    (REF_N / spec.tile_n) * (REF_K / spec.group_size) * spec.u32_per_tile_group * 4
                };
                let sc_bytes = match spec.scale_kind {
                    ScaleKind::None => 0,
                    ScaleKind::F16 => {
                        (REF_N / spec.tile_n)
                            * (REF_K / spec.group_size)
                            * spec.scale_elems_per_tile_group
                            * 2
                    }
                    ScaleKind::U8 => {
                        (REF_N / spec.tile_n)
                            * (REF_K / spec.group_size)
                            * spec.scale_elems_per_tile_group
                    }
                    ScaleKind::F32PerChannel => REF_N * 4,
                };
                ((qw_bytes + sc_bytes) as u64, REF_PARAMS)
            }
            None => (4, 1),
        },
    }
}

/// Estimates active per-token bytes and total checkpoint bytes from `cfg` using quantized
/// W4A16/FP4 (~0.56 B/param) effective density.
#[must_use]
pub fn estimate_active_and_total_bytes(cfg: &ModelConfig) -> (u64, u64) {
    estimate_active_and_total_bytes_for_dtype(cfg, None)
}

/// Estimates active per-token bytes and total checkpoint bytes from `cfg`, honoring looped-depth
/// visits (for `InklingLoopedMoe`) and effective weight `dtype`.
#[must_use]
pub fn estimate_active_and_total_bytes_for_dtype(
    cfg: &ModelConfig,
    weight_dtype: Option<TensorDType>,
) -> (u64, u64) {
    let h = u64::from(cfg.hidden_size.max(1));
    let phys_l = u64::from(cfg.num_hidden_layers.max(1));
    let active_l = effective_active_layer_count(cfg) as u64;
    let q_dim = u64::from(cfg.num_attention_heads.max(1)) * u64::from(cfg.head_dim.max(1));
    let kv_dim = u64::from(cfg.num_key_value_heads.max(1)) * u64::from(cfg.head_dim.max(1));
    let attn_params_per_layer = h.saturating_mul(q_dim + 2 * kv_dim + q_dim);

    let (mlp_active_per_layer, mlp_total_per_layer) = if cfg.family.is_moe() {
        let moe = &cfg.moe;
        let inter = u64::from(moe.moe_intermediate_size.max(cfg.intermediate_size).max(1));
        let expert_params = 3u64.saturating_mul(h).saturating_mul(inter);
        let active_experts =
            u64::from(moe.num_experts_per_tok.max(1)) + u64::from(moe.num_shared_experts);
        let total_experts = u64::from(moe.num_experts.max(moe.num_experts_per_tok).max(1))
            + u64::from(moe.num_shared_experts);
        (
            expert_params.saturating_mul(active_experts),
            expert_params.saturating_mul(total_experts),
        )
    } else {
        let inter = u64::from(cfg.intermediate_size.max(1));
        let dense_params = 3u64.saturating_mul(h).saturating_mul(inter);
        (dense_params, dense_params)
    };

    let lm_head_params = u64::from(cfg.vocab_size.max(1)).saturating_mul(h);
    let (num, den) = bytes_per_param_ratio(weight_dtype);
    let to_bytes = |params: u64| params.saturating_mul(num) / den;

    let active_params = active_l
        .saturating_mul(attn_params_per_layer.saturating_add(mlp_active_per_layer))
        .saturating_add(lm_head_params);
    let total_params = phys_l
        .saturating_mul(attn_params_per_layer.saturating_add(mlp_total_per_layer))
        .saturating_add(lm_head_params.saturating_mul(2));

    (to_bytes(active_params), to_bytes(total_params))
}

fn estimate_strategy_round(
    input: &SpecRooflineInput,
    target_step_ms: f64,
    vram_gb: f64,
    draft_vram_gb: f64,
) -> (f64, f64, &'static str) {
    let k = input.draft_k.clamp(1, 7) as f64;
    let is_moe = input.family.is_moe();
    match input.strategy {
        SpecStrategy::EmbeddedMtp => {
            // Embedded MTP shares hot-expert VRAM (zero eviction) and drafts 1..3 lightweight layers.
            let expected = 1.0 + 0.42 * k.min(3.0);
            let draft_ms = 0.10 * target_step_ms + 0.6;
            let verify_mult = if is_moe {
                1.0 + 0.14 * k.min(3.0)
            } else {
                1.08
            };
            (
                expected,
                draft_ms + target_step_ms * verify_mult,
                "embedded MTP overhead exceeds single-token decode latency",
            )
        }
        SpecStrategy::DFlash2 => {
            // External 5-layer DFlash2 incurs ~11.5 ms fixed draft + aux capture + verify head cost.
            let draft_ms = 11.5 + 0.35 * k;
            if is_moe {
                // Sparse MoE verify activates distinct expert sets per verify row AND loses hot-bank
                // VRAM to the external draft model, amplifying cold-CPU sweeps across the burst.
                let eviction_penalty = if vram_gb > 0.0 {
                    1.0 + (draft_vram_gb / vram_gb).clamp(0.0, 0.5)
                } else {
                    1.15
                };
                let verify_mult = (1.0 + 0.45 * k.min(4.0)) * eviction_penalty;
                (
                    1.90,
                    draft_ms + target_step_ms * verify_mult,
                    "external DFlash2 on sparse MoE amplifies unique expert sweeps and evicts hot VRAM",
                )
            } else {
                // Dense target amortizes weight loads across the verify burst via XMX DPAS.
                (
                    2.35,
                    draft_ms + target_step_ms * 1.18 + 6.0,
                    "external DFlash2 fixed draft/verify overhead exceeds dense target step savings",
                )
            }
        }
        SpecStrategy::Eagle3 => {
            // Lightweight 1-layer EAGLE-3 draft head on dense targets.
            let expected = 1.0 + 0.35 * k.min(4.0);
            let draft_ms = 1.1 * k.min(4.0) + 0.8;
            (
                expected,
                draft_ms + target_step_ms * 1.12,
                "EAGLE-3 draft overhead exceeds single-token target latency",
            )
        }
    }
}

/// Evaluates whether speculative decoding is predicted to achieve net speedup (`>= 1.0x`).
#[must_use]
pub fn evaluate_spec_roofline(input: &SpecRooflineInput) -> SpecRooflineVerdict {
    let bw = input.vram_bandwidth_gb_s.max(1.0);
    let active_gb = (input.active_weight_bytes as f64) / 1e9;
    let total_gb = (input.total_weight_bytes.max(input.active_weight_bytes) as f64) / 1e9;
    let vram_gb = (input.vram_cap_bytes as f64) / 1e9;
    let draft_vram_gb = (input.draft_vram_reserve_bytes as f64) / 1e9;

    // Cold expert fraction spilled to host RAM/CPU when total MoE weights exceed VRAM cap.
    let effective_vram_gb = (vram_gb - draft_vram_gb).max(1.0);
    let cold_fraction = if input.family.is_moe() && vram_gb > 0.0 && total_gb > effective_vram_gb {
        ((total_gb - effective_vram_gb) / total_gb).clamp(0.0, 0.90)
    } else {
        0.0
    };

    // Pure single-token decode latency: VRAM weight sweep + CPU cold-expert sweep + launch floor.
    let vram_ms = (active_gb * (1.0 - cold_fraction)) / bw * 1000.0;
    // Host DDR5 CPU MoE throughput is ~10x slower than discrete GDDR6 per active byte.
    let cpu_cold_ms = (active_gb * cold_fraction) / (bw * 0.10) * 1000.0;
    let launch_floor_ms = 0.04 * (input.num_layers as f64);
    let target_step_ms = (vram_ms + cpu_cold_ms + launch_floor_ms).max(0.5);

    let (expected_tokens, spec_round_ms, skip_reason) =
        estimate_strategy_round(input, target_step_ms, vram_gb, draft_vram_gb);

    let predicted_speedup = (expected_tokens * target_step_ms) / spec_round_ms.max(1e-6);
    if predicted_speedup >= 1.0 {
        SpecRooflineVerdict::Allow {
            predicted_speedup,
            target_step_ms,
            spec_round_ms,
            expected_tokens,
        }
    } else {
        SpecRooflineVerdict::Skip {
            predicted_speedup,
            target_step_ms,
            spec_round_ms,
            expected_tokens,
            reason: skip_reason,
        }
    }
}
