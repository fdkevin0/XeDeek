//! OpenAI `usage` and XeDeek `timings` telemetry JSON builders.

use std::time::Instant;

use serde_json::{json, Map, Value};
use xedeek_runtime::telemetry::{
    cache_tier_name, compute_submit_gap_ms, round_metric, timestamp_iso8601_utc,
    CompletedRequestRecord,
};

use crate::engine_trait::GenMetrics;

/// Returns `true` if `token_id` matches either `eos_id` or any entry in `stop_token_ids`.
#[must_use]
pub fn is_eos_token_id(token_id: i32, eos_id: i32, stop_token_ids: &[i32]) -> bool {
    (eos_id >= 0 && token_id == eos_id) || stop_token_ids.contains(&token_id)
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
/// including tokenization, ViT encoding, and queue wait.
///
/// Falls back to `queue_wait_ms + prefill_ms` when the stream ends without emitting a token
/// batch yet compute prefill ran.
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
    j.insert("wall_seconds".into(), json!(round_metric(wall_s, 4)));
    j.insert(
        "queue_wait_ms".into(),
        json!(round_metric(queue_wait_ms, 2)),
    );
    j.insert("ttft_ms".into(), json!(round_metric(ttft_ms, 2)));
    j.insert("tpot_ms".into(), json!(round_metric(tpot_ms, 2)));
    j.insert("prefill_ms".into(), json!(round_metric(m.prefill_ms, 2)));
    j.insert("decode_ms".into(), json!(round_metric(m.decode_ms, 2)));
    j.insert("decode_tok_s".into(), json!(round_metric(m.tok_s, 2)));
    j.insert("cached_tokens".into(), json!(m.cached_tokens));
    j.insert("accept_rate".into(), json!(round_metric(m.accept_rate, 4)));
    if m.avg_k > 0.0 {
        j.insert("avg_k".into(), json!(round_metric(m.avg_k, 2)));
    }
    if m.tokens_per_step > 0.0 {
        j.insert(
            "tokens_per_step".into(),
            json!(round_metric(m.tokens_per_step, 2)),
        );
    }
    if m.ms_per_step > 0.0 {
        j.insert("ms_per_step".into(), json!(round_metric(m.ms_per_step, 2)));
    }
    if m.vram_hit_rate >= 0.0 {
        j.insert(
            "vram_hit_rate".into(),
            json!(round_metric(m.vram_hit_rate, 4)),
        );
    }
    if m.decode_vram_hit_rate >= 0.0 {
        j.insert(
            "decode_vram_hit_rate".into(),
            json!(round_metric(m.decode_vram_hit_rate, 4)),
        );
    }
    if m.prefill_vram_hit_rate >= 0.0 {
        j.insert(
            "prefill_vram_hit_rate".into(),
            json!(round_metric(m.prefill_vram_hit_rate, 4)),
        );
    }
    let tier = cache_tier_name(m.cache_tier);
    if !tier.is_empty() {
        j.insert("cache_tier".into(), json!(tier));
    }
    if m.prefix_restore_ms > 0.0 {
        j.insert(
            "prefix_restore_ms".into(),
            json!(round_metric(m.prefix_restore_ms, 2)),
        );
    }
    if m.route_wait_ms > 0.0 {
        j.insert(
            "route_wait_ms".into(),
            json!(round_metric(m.route_wait_ms, 2)),
        );
    }
    if m.cpu_cold_ms > 0.0 {
        j.insert("cpu_cold_ms".into(), json!(round_metric(m.cpu_cold_ms, 2)));
    }
    if m.host_ram_gb_s > 0.0 {
        j.insert(
            "host_ram_gb_s".into(),
            json!(round_metric(m.host_ram_gb_s, 2)),
        );
    }
    if m.draft_ms > 0.0 {
        j.insert("draft_ms".into(), json!(round_metric(m.draft_ms, 2)));
    }
    if m.lm_head_ms > 0.0 {
        j.insert("lm_head_ms".into(), json!(round_metric(m.lm_head_ms, 2)));
    }
    if m.commit_ms > 0.0 {
        j.insert("commit_ms".into(), json!(round_metric(m.commit_ms, 2)));
    }
    let gap = if m.submit_gap_ms.is_finite() && m.submit_gap_ms > 0.0 {
        m.submit_gap_ms
    } else {
        compute_submit_gap_ms(
            m.decode_ms,
            m.route_wait_ms,
            m.cpu_cold_ms,
            m.draft_ms,
            m.lm_head_ms,
            m.commit_ms,
        )
    };
    if gap > 0.0 {
        j.insert("submit_gap_ms".into(), json!(round_metric(gap, 2)));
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
    if m.adaptive_k_rls_slope_ms > 0.0 {
        j.insert(
            "adaptive_k_rls_slope_ms".into(),
            json!(round_metric(m.adaptive_k_rls_slope_ms, 3)),
        );
    }
    if m.l3_prefetch_recall >= 0.0 {
        j.insert(
            "l3_prefetch_recall".into(),
            json!(round_metric(m.l3_prefetch_recall, 4)),
        );
    }
    if m.mean_active_experts > 0.0 {
        j.insert(
            "mean_active_experts".into(),
            json!(round_metric(m.mean_active_experts, 2)),
        );
    }
    j.insert("hw".into(), m.hw.to_json_value(m.generated.len()));
    Value::Object(j)
}

/// Borrowed request-level metadata passed alongside [`GenMetrics`] to [`make_completed_record`].
#[derive(Debug, Clone, Copy)]
pub struct CompletedRecordInput<'a> {
    /// Client IP address (empty string normalizes to `"-"`).
    pub client_ip: &'a str,
    /// Whether the request used SSE streaming.
    pub stream: bool,
    /// Number of prompt tokens evaluated.
    pub prompt_tokens: usize,
    /// Time spent waiting in the admission queue in milliseconds.
    pub queue_wait_ms: f64,
    /// Time to first token in milliseconds.
    pub ttft_ms: f64,
    /// Decode phase duration in milliseconds.
    pub decode_ms: f64,
    /// Time per output token in milliseconds.
    pub tpot_ms: f64,
    /// Sampling temperature used for the request.
    pub temperature: f32,
    /// OpenAI finish reason (`"stop"`, `"length"`, `"tool_calls"`, etc.).
    pub finish_reason: &'a str,
    /// Total request wall-clock duration in seconds.
    pub wall_s: f64,
}

/// Builds a [`CompletedRequestRecord`] for [`xedeek_runtime::telemetry::ServerMetrics::end_request_with_id`].
#[must_use]
pub fn make_completed_record(
    input: &CompletedRecordInput<'_>,
    m: &GenMetrics,
) -> CompletedRequestRecord {
    let submit_gap_ms = if m.submit_gap_ms.is_finite() && m.submit_gap_ms > 0.0 {
        m.submit_gap_ms
    } else {
        compute_submit_gap_ms(
            input.decode_ms,
            m.route_wait_ms,
            m.cpu_cold_ms,
            m.draft_ms,
            m.lm_head_ms,
            m.commit_ms,
        )
    };
    CompletedRequestRecord {
        timestamp: timestamp_iso8601_utc(),
        client: if input.client_ip.is_empty() {
            "-".into()
        } else {
            input.client_ip.to_owned()
        },
        stream: input.stream,
        prompt_tokens: input.prompt_tokens,
        cached_tokens: m.cached_tokens,
        gen_tokens: m.generated.len(),
        ttft_ms: input.ttft_ms,
        decode_tok_s: m.tok_s,
        accept_rate: m.accept_rate,
        vram_hit_rate: m.vram_hit_rate,
        temperature: input.temperature,
        finish_reason: input.finish_reason.to_owned(),
        wall_s: input.wall_s,
        queue_wait_ms: input.queue_wait_ms,
        prefill_ms: m.prefill_ms,
        decode_ms: input.decode_ms,
        tpot_ms: input.tpot_ms,
        spec_proposed_tokens: m.spec_proposed_tokens,
        spec_accepted_tokens: m.spec_accepted_tokens,
        spec_verify_rounds: m.verify_rounds as u64,
        prefill_promotions: m.prefill_promotions,
        decode_promotions: m.decode_promotions,
        avg_k: m.avg_k,
        tokens_per_step: m.tokens_per_step,
        ms_per_step: m.ms_per_step,
        decode_vram_hit_rate: m.decode_vram_hit_rate,
        prefill_vram_hit_rate: m.prefill_vram_hit_rate,
        cache_tier: m.cache_tier,
        prefix_restore_ms: m.prefix_restore_ms,
        route_wait_ms: m.route_wait_ms,
        cpu_cold_ms: m.cpu_cold_ms,
        host_ram_gb_s: m.host_ram_gb_s,
        draft_ms: m.draft_ms,
        lm_head_ms: m.lm_head_ms,
        commit_ms: m.commit_ms,
        submit_gap_ms,
        adaptive_k_rls_slope_ms: m.adaptive_k_rls_slope_ms,
        l3_prefetch_recall: m.l3_prefetch_recall,
        k_hist: m.k_hist,
        hw: m.hw,
    }
}
