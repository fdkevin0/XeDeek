//! Shared prepared request metadata, completion outcome helpers, and JSONL session-forensics emission.

use std::time::Instant;

use serde_json::{json, Value};
use xedeek_frontend::tokenizer::ChatProtocol;
use xedeek_runtime::telemetry::{
    cache_tier_name, format_telemetry_diag, round_metric, timestamp_iso8601_utc,
    CompletedRequestRecord, ServerMetrics, SessionLogger, SessionRecord,
};

use crate::engine_trait::GenMetrics;
use crate::openai::RequestForensics;
use crate::timings::{effective_submit_gap_ms, make_usage_json};

/// Wire format for OpenAI completion responses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ResponseFormat {
    /// `/v1/chat/completions` (`chat.completion` / `chat.completion.chunk`).
    Chat(ChatProtocol),
    /// `/v1/completions` (`text_completion`, raw decoded text).
    TextCompletion,
}

/// Prepared request metadata shared across dispatch, streaming, non-streaming, and forensics.
#[expect(
    clippy::struct_excessive_bools,
    reason = "internal flattened request flags shared across HTTP, SSE, and forensics paths"
)]
pub(crate) struct PreparedRequest {
    pub(crate) format: ResponseFormat,
    pub(crate) cmpl_id: String,
    pub(crate) client_ip: String,
    pub(crate) model_name: String,
    pub(crate) session_log_enabled: bool,
    pub(crate) prompt_len: usize,
    pub(crate) effective_eos_id: i32,
    pub(crate) effective_stop_token_ids: Vec<i32>,
    pub(crate) temperature: f32,
    pub(crate) stop_sequences: Vec<String>,
    pub(crate) include_usage: bool,
    pub(crate) logprobs_enabled: bool,
    pub(crate) initially_in_think: bool,
    pub(crate) prev_turn_fnv1a: u64,
    pub(crate) has_tools: bool,
    pub(crate) t_arrival: Instant,
    pub(crate) t_enqueue: Instant,
    pub(crate) forensics: RequestForensics,
}

pub(crate) struct CompletionOutcome<'a> {
    pub(crate) stream: bool,
    pub(crate) finish_reason: &'a str,
    pub(crate) queue_wait_ms: f64,
    pub(crate) ttft_ms: f64,
    pub(crate) decode_ms: f64,
    pub(crate) tpot_ms: f64,
    pub(crate) wall_s: f64,
    pub(crate) content: &'a str,
    pub(crate) reasoning: &'a str,
    pub(crate) tool_calls: &'a Value,
    pub(crate) gen: &'a GenMetrics,
}

impl<'a> CompletionOutcome<'a> {
    pub(crate) fn aborted(
        finish_reason: &'a str,
        queue_wait_ms: f64,
        ttft_ms: f64,
        tpot_ms: f64,
        wall_s: f64,
        gen: &'a GenMetrics,
        empty_tc: &'a Value,
    ) -> Self {
        Self {
            stream: false,
            finish_reason,
            queue_wait_ms,
            ttft_ms,
            decode_ms: gen.decode_ms,
            tpot_ms,
            wall_s,
            content: "",
            reasoning: "",
            tool_calls: empty_tc,
            gen,
        }
    }
}

fn build_completed_request_record(
    client: &str,
    req: &PreparedRequest,
    outcome: &CompletionOutcome<'_>,
    submit_gap_ms: f64,
) -> CompletedRequestRecord {
    let g = outcome.gen;
    CompletedRequestRecord {
        timestamp: timestamp_iso8601_utc(),
        client: client.to_owned(),
        stream: outcome.stream,
        prompt_tokens: req.prompt_len,
        cached_tokens: g.cached_tokens,
        gen_tokens: g.generated.len(),
        ttft_ms: outcome.ttft_ms,
        decode_tok_s: g.tok_s,
        accept_rate: g.accept_rate,
        vram_hit_rate: g.vram_hit_rate,
        temperature: req.temperature,
        finish_reason: outcome.finish_reason.to_owned(),
        wall_s: outcome.wall_s,
        queue_wait_ms: outcome.queue_wait_ms,
        prefill_ms: g.prefill_ms,
        decode_ms: outcome.decode_ms,
        tpot_ms: outcome.tpot_ms,
        spec_proposed_tokens: g.spec_proposed_tokens,
        spec_accepted_tokens: g.spec_accepted_tokens,
        spec_verify_rounds: g.verify_rounds as u64,
        prefill_promotions: g.prefill_promotions,
        decode_promotions: g.decode_promotions,
        avg_k: g.avg_k,
        tokens_per_step: g.tokens_per_step,
        ms_per_step: g.ms_per_step,
        decode_vram_hit_rate: g.decode_vram_hit_rate,
        prefill_vram_hit_rate: g.prefill_vram_hit_rate,
        cache_tier: g.cache_tier,
        prefix_restore_ms: g.prefix_restore_ms,
        route_wait_ms: g.route_wait_ms,
        cpu_cold_ms: g.cpu_cold_ms,
        host_ram_gb_s: g.host_ram_gb_s,
        draft_ms: g.draft_ms,
        lm_head_ms: g.lm_head_ms,
        commit_ms: g.commit_ms,
        submit_gap_ms,
        adaptive_k_rls_slope_ms: g.adaptive_k_rls_slope_ms,
        l3_prefetch_recall: g.l3_prefetch_recall,
        k_hist: g.k_hist,
        hw: g.hw,
    }
}

fn log_session_forensics(
    session_logger: &SessionLogger,
    client: &str,
    model_name: &str,
    req: &PreparedRequest,
    outcome: &CompletionOutcome<'_>,
    submit_gap_ms: f64,
) {
    let g = outcome.gen;
    let f = &req.forensics;
    let mut cache_debug = json!({
        "cached_tokens": g.cached_tokens, "prompt_tokens": req.prompt_len,
        "best_lcp": f.lcp.best_lcp, "diff_at": f.lcp.first_diff_pos,
        "sliding_window_dropped_toks": f.lcp.sliding_window_dropped_toks,
        "splice_hits": f.splice_hits, "checkpoints": f.checkpoints,
        "allow_nvme_spill": f.allow_nvme_spill,
    });
    if let Some(obj) = cache_debug.as_object_mut() {
        if let Some(h) = f.cache_key_hash {
            obj.insert("cache_key".into(), json!(format!("{h:08x}")));
        }
        if !f.allow_nvme_spill {
            obj.insert("retention".into(), json!("mem"));
        }
    }
    let record = SessionRecord {
        req_id: req.cmpl_id.clone(),
        ts: timestamp_iso8601_utc(),
        client_ip: client.to_owned(),
        model: model_name.to_owned(),
        stream: outcome.stream,
        request: f.raw_request.clone(),
        response: json!({
            "content": outcome.content,
            "reasoning_content": outcome.reasoning,
            "tool_calls": if outcome.tool_calls.is_array() { outcome.tool_calls.clone() } else { json!([]) },
            "finish_reason": outcome.finish_reason,
            "usage": make_usage_json(req.prompt_len, g.generated.len(), g.cached_tokens),
        }),
        cache_debug,
        metrics: json!({
            "queue_wait_ms": round_metric(outcome.queue_wait_ms, 2),
            "ttft_ms": round_metric(outcome.ttft_ms, 2),
            "prefill_ms": round_metric(g.prefill_ms, 2),
            "decode_ms": round_metric(g.decode_ms, 2),
            "decode_tok_s": round_metric(g.tok_s, 2),
            "accept_rate": round_metric(g.accept_rate, 4),
            "vram_hit_rate": if g.vram_hit_rate >= 0.0 { round_metric(g.vram_hit_rate, 4) } else { -1.0 },
            "wall_s": round_metric(outcome.wall_s, 4),
            "route_wait_ms": round_metric(g.route_wait_ms, 2),
            "cpu_cold_ms": round_metric(g.cpu_cold_ms, 2),
            "host_ram_gb_s": round_metric(g.host_ram_gb_s, 2),
            "draft_ms": round_metric(g.draft_ms, 2),
            "lm_head_ms": round_metric(g.lm_head_ms, 2),
            "commit_ms": round_metric(g.commit_ms, 2),
            "submit_gap_ms": round_metric(submit_gap_ms, 2),
            "hw": g.hw.to_json_value(g.generated.len()),
        }),
    };
    let _ = session_logger.log_value(&record);
}

pub(crate) fn log_and_record_completion(
    metrics: &ServerMetrics,
    session_logger: &SessionLogger,
    model_name: &str,
    req: &PreparedRequest,
    outcome: &CompletionOutcome<'_>,
) {
    let g = outcome.gen;
    let client = if req.client_ip.is_empty() {
        "-"
    } else {
        req.client_ip.as_str()
    };
    let submit_gap_ms = effective_submit_gap_ms(outcome.decode_ms, g);
    let rec = build_completed_request_record(client, req, outcome, submit_gap_ms);
    let diag = format_telemetry_diag(&rec);
    metrics.end_request_with_id(&req.cmpl_id, rec);
    tracing::info!(
        client,
        cmpl_id = req.cmpl_id.as_str(),
        stream = outcome.stream,
        cached = g.cached_tokens,
        prompt_tokens = req.prompt_len,
        gen = g.generated.len(),
        ttft_ms = round_metric(outcome.ttft_ms, 1),
        decode_tok_s = round_metric(g.tok_s, 1),
        accept_pct = round_metric(g.accept_rate * 100.0, 1),
        temp = round_metric(f64::from(req.temperature), 2),
        finish = outcome.finish_reason,
        wall_s = round_metric(outcome.wall_s, 2),
        qwait_ms = round_metric(outcome.queue_wait_ms, 1),
        tier = cache_tier_name(g.cache_tier),
        splice_hits = req.forensics.splice_hits,
        assistant_turns = req.forensics.assistant_turns,
        diag,
        "completion"
    );

    if session_logger.enabled() {
        log_session_forensics(
            session_logger,
            client,
            model_name,
            req,
            outcome,
            submit_gap_ms,
        );
    }
}
