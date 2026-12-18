//! OpenAI `usage` and XeDeek `timings` telemetry JSON builders.

use std::time::Instant;

use serde_json::{json, Map, Value};
use xedeek_runtime::api::StopTokens;
use xedeek_runtime::telemetry::{cache_tier_name, compute_submit_gap_ms, round_metric};

use crate::engine_trait::{GenMetrics, TokenLogprob};

/// Returns `true` if `token_id` matches either `eos_id` or any entry in `stop_token_ids`.
#[must_use]
pub fn is_eos_token_id(token_id: i32, eos_id: i32, stop_token_ids: &[i32]) -> bool {
    StopTokens::new(eos_id, stop_token_ids).contains(token_id)
}

/// Filters out EOS/stop token entries from a batch of [`TokenLogprob`]s.
pub(crate) fn filter_non_eos_logprobs(
    logprobs: Vec<TokenLogprob>,
    eos_id: i32,
    stop_token_ids: &[i32],
) -> Vec<TokenLogprob> {
    logprobs
        .into_iter()
        .filter(|lp| !is_eos_token_id(lp.token_id as i32, eos_id, stop_token_ids))
        .collect()
}

/// Computes OpenAI `finish_reason` from generated tokens and EOS ID.
#[must_use]
pub fn compute_finish_reason(generated: &[i32], eos_id: i32) -> &'static str {
    compute_finish_reason_with_stops(generated, eos_id, &[])
}

/// Computes OpenAI `finish_reason` from generated tokens, primary EOS ID, and additional stop token IDs.
#[must_use]
pub fn compute_finish_reason_with_stops(
    generated: &[i32],
    eos_id: i32,
    stop_token_ids: &[i32],
) -> &'static str {
    if generated
        .last()
        .is_some_and(|&tok| is_eos_token_id(tok, eos_id, stop_token_ids))
    {
        "stop"
    } else {
        "length"
    }
}

/// Computes user-perceived time to first token in milliseconds (`t_first - t_arrival`),
/// falling back to `queue_wait_ms + prefill_ms` when no batch arrived yet prefill ran.
#[must_use]
pub(crate) fn compute_ttft_ms(
    t_arrival: Instant,
    t_first: Option<Instant>,
    queue_wait_ms: f64,
    prefill_ms: f64,
) -> f64 {
    if let Some(tf) = t_first {
        tf.saturating_duration_since(t_arrival).as_secs_f64() * 1000.0
    } else if prefill_ms > 0.0 {
        queue_wait_ms + prefill_ms
    } else {
        0.0
    }
}

/// Computes mean time per output token in milliseconds.
#[must_use]
pub fn compute_tpot_ms(gen_count: usize, decode_ms: f64) -> f64 {
    if gen_count > 1 && decode_ms > 0.0 {
        decode_ms / ((gen_count - 1) as f64)
    } else {
        0.0
    }
}

/// Builds OpenAI `usage` JSON including cached-token details.
#[must_use]
pub fn make_usage_json(
    prompt_tokens: usize,
    completion_tokens: usize,
    cached_tokens: i32,
) -> Value {
    json!({
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "prompt_tokens_details": { "cached_tokens": cached_tokens },
    })
}

pub(crate) fn effective_submit_gap_ms(decode_ms: f64, m: &GenMetrics) -> f64 {
    if m.submit_gap_ms.is_finite() && m.submit_gap_ms > 0.0 {
        m.submit_gap_ms
    } else {
        compute_submit_gap_ms(
            decode_ms,
            m.route_wait_ms,
            m.cpu_cold_ms,
            m.draft_ms,
            m.lm_head_ms,
            m.commit_ms,
        )
    }
}

/// Builds XeDeek `timings` telemetry JSON attached to completion responses.
#[must_use]
pub fn make_timings_json(
    wall_s: f64,
    queue_wait_ms: f64,
    ttft_ms: f64,
    tpot_ms: f64,
    m: &GenMetrics,
) -> Value {
    let mut j = Map::new();
    for (k, v, dp) in [
        ("wall_seconds", wall_s, 4),
        ("queue_wait_ms", queue_wait_ms, 2),
        ("ttft_ms", ttft_ms, 2),
        ("tpot_ms", tpot_ms, 2),
        ("prefill_ms", m.prefill_ms, 2),
        ("decode_ms", m.decode_ms, 2),
        ("decode_tok_s", m.tok_s, 2),
        ("accept_rate", m.accept_rate, 4),
    ] {
        j.insert(k.into(), json!(round_metric(v, dp)));
    }
    j.insert("cached_tokens".into(), json!(m.cached_tokens));

    let gap = effective_submit_gap_ms(m.decode_ms, m);
    for (k, v, dp) in [
        ("avg_k", m.avg_k, 2),
        ("tokens_per_step", m.tokens_per_step, 2),
        ("ms_per_step", m.ms_per_step, 2),
        ("prefix_restore_ms", m.prefix_restore_ms, 2),
        ("route_wait_ms", m.route_wait_ms, 2),
        ("cpu_cold_ms", m.cpu_cold_ms, 2),
        ("host_ram_gb_s", m.host_ram_gb_s, 2),
        ("draft_ms", m.draft_ms, 2),
        ("lm_head_ms", m.lm_head_ms, 2),
        ("commit_ms", m.commit_ms, 2),
        ("submit_gap_ms", gap, 2),
        ("adaptive_k_rls_slope_ms", m.adaptive_k_rls_slope_ms, 3),
        ("mean_active_experts", m.mean_active_experts, 2),
    ] {
        if v > 0.0 {
            j.insert(k.into(), json!(round_metric(v, dp)));
        }
    }
    for (k, v) in [
        ("vram_hit_rate", m.vram_hit_rate),
        ("decode_vram_hit_rate", m.decode_vram_hit_rate),
        ("prefill_vram_hit_rate", m.prefill_vram_hit_rate),
        ("l3_prefetch_recall", m.l3_prefetch_recall),
    ] {
        if v >= 0.0 {
            j.insert(k.into(), json!(round_metric(v, 4)));
        }
    }
    let tier = cache_tier_name(m.cache_tier);
    if !tier.is_empty() {
        j.insert("cache_tier".into(), json!(tier));
    }
    let promos = m.prefill_promotions + m.decode_promotions;
    if promos > 0 {
        j.insert("eplb_promotions".into(), json!(promos));
        if m.prefill_promotions > 0 {
            j.insert("prefill_promotions".into(), json!(m.prefill_promotions));
        }
        if m.decode_promotions > 0 {
            j.insert("decode_promotions".into(), json!(m.decode_promotions));
        }
        if m.verify_rounds > 0 {
            j.insert(
                "eplb_swaps_per_round".into(),
                json!(round_metric(
                    (m.decode_promotions as f64) / (m.verify_rounds as f64),
                    3
                )),
            );
        }
    }
    j.insert("hw".into(), m.hw.to_json_value(m.generated.len()));
    Value::Object(j)
}
