//! Shared request completion parameters, drop-cancellation guard, logging,
//! and JSONL session-forensics emission helpers.

use std::time::Instant;

use serde_json::{json, Value};
use tokio_util::sync::CancellationToken;
use xedeek_hf::tokenizer::ChatTemplateStyle;
use xedeek_runtime::telemetry::{
    cache_tier_name, format_telemetry_diag, round_metric, timestamp_iso8601_utc,
    CompletedRequestRecord, ServerMetrics, SessionLogger, SessionRecord,
};

use crate::engine_trait::GenMetrics;
use crate::openai::RequestForensics;

/// Cancels an engine request's [`CancellationToken`] on drop unless marked complete.
pub(crate) struct CancelOnDrop {
    cancel: CancellationToken,
    completed: bool,
}

impl CancelOnDrop {
    pub(crate) fn new(cancel: CancellationToken) -> Self {
        Self {
            cancel,
            completed: false,
        }
    }

    pub(crate) fn disarm(&mut self) {
        self.completed = true;
    }
}

impl Drop for CancelOnDrop {
    fn drop(&mut self) {
        if !self.completed {
            self.cancel.cancel();
        }
    }
}

/// Wire format for OpenAI completion responses.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ResponseFormat {
    /// `/v1/chat/completions` (`chat.completion` / `chat.completion.chunk`, dialect-aware think + tool parsing).
    Chat(ChatTemplateStyle),
    /// `/v1/completions` (`text_completion`, raw decoded text without chat/think/tool wrapping).
    TextCompletion,
}

/// Shared execution parameters passed to both streaming and non-streaming completion handlers.
pub(crate) struct ChatCompletionParams {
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

pub(crate) struct CompletionLog<'a> {
    pub(crate) cmpl_id: &'a str,
    pub(crate) client_ip: &'a str,
    pub(crate) stream: bool,
    pub(crate) prompt_tokens: usize,
    pub(crate) temperature: f32,
    pub(crate) finish_reason: &'a str,
    pub(crate) queue_wait_ms: f64,
    pub(crate) ttft_ms: f64,
    pub(crate) wall_s: f64,
    pub(crate) content: &'a str,
    pub(crate) reasoning: &'a str,
    pub(crate) tool_calls: &'a Value,
    pub(crate) gen: &'a GenMetrics,
    pub(crate) forensics: &'a RequestForensics,
}

pub(crate) fn log_and_record_completion(
    metrics: &ServerMetrics,
    session_logger: &SessionLogger,
    model_name: &str,
    ctx: &CompletionLog<'_>,
    rec: CompletedRequestRecord,
) {
    let diag = format_telemetry_diag(&rec);
    let submit_gap_ms = rec.submit_gap_ms;
    metrics.end_request_with_id(ctx.cmpl_id, rec);
    log_request_summary(ctx, &diag);
    emit_session_log(session_logger, model_name, ctx, submit_gap_ms);
}

fn log_request_summary(ctx: &CompletionLog<'_>, diag: &str) {
    let tier_sv = cache_tier_name(ctx.gen.cache_tier);
    let client = if ctx.client_ip.is_empty() {
        "-"
    } else {
        ctx.client_ip
    };
    tracing::info!(
        client,
        cmpl_id = ctx.cmpl_id,
        stream = ctx.stream,
        cached = ctx.gen.cached_tokens,
        prompt_tokens = ctx.prompt_tokens,
        gen = ctx.gen.generated.len(),
        ttft_ms = round_metric(ctx.ttft_ms, 1),
        decode_tok_s = round_metric(ctx.gen.tok_s, 1),
        accept_pct = round_metric(ctx.gen.accept_rate * 100.0, 1),
        temp = round_metric(f64::from(ctx.temperature), 2),
        finish = ctx.finish_reason,
        wall_s = round_metric(ctx.wall_s, 2),
        qwait_ms = round_metric(ctx.queue_wait_ms, 1),
        tier = tier_sv,
        splice_hits = ctx.forensics.splice_hits,
        assistant_turns = ctx.forensics.assistant_turns,
        diag,
        "completion"
    );
}

fn emit_session_log(
    session_logger: &SessionLogger,
    model_name: &str,
    ctx: &CompletionLog<'_>,
    submit_gap_ms: f64,
) {
    if !session_logger.enabled() {
        return;
    }
    let usage = json!({
        "prompt_tokens": ctx.prompt_tokens,
        "completion_tokens": ctx.gen.generated.len(),
        "total_tokens": ctx.prompt_tokens + ctx.gen.generated.len(),
        "prompt_tokens_details": { "cached_tokens": ctx.gen.cached_tokens },
    });
    let mut cache_debug = json!({
        "cached_tokens": ctx.gen.cached_tokens,
        "prompt_tokens": ctx.prompt_tokens,
        "best_lcp": ctx.forensics.lcp.best_lcp,
        "diff_at": ctx.forensics.lcp.first_diff_pos,
        "sliding_window_dropped_toks": ctx.forensics.lcp.sliding_window_dropped_toks,
        "splice_hits": ctx.forensics.splice_hits,
        "checkpoints": ctx.forensics.checkpoints,
        "allow_l3_spill": ctx.forensics.allow_l3_spill,
    });
    if let Some(obj) = cache_debug.as_object_mut() {
        if let Some(key_hash) = ctx.forensics.cache_key_hash {
            obj.insert("cache_key".into(), json!(format!("{key_hash:08x}")));
        }
        if !ctx.forensics.allow_l3_spill {
            obj.insert("retention".into(), json!("mem"));
        }
    }
    let record = SessionRecord {
        req_id: ctx.cmpl_id.to_owned(),
        ts: timestamp_iso8601_utc(),
        client_ip: if ctx.client_ip.is_empty() {
            "-".into()
        } else {
            ctx.client_ip.to_owned()
        },
        model: model_name.to_owned(),
        stream: ctx.stream,
        request: ctx.forensics.raw_request.clone(),
        response: json!({
            "content": ctx.content,
            "reasoning_content": ctx.reasoning,
            "tool_calls": if ctx.tool_calls.is_array() { ctx.tool_calls.clone() } else { json!([]) },
            "finish_reason": ctx.finish_reason,
            "usage": usage,
        }),
        cache_debug,
        metrics: json!({
            "queue_wait_ms": round_metric(ctx.queue_wait_ms, 2),
            "ttft_ms": round_metric(ctx.ttft_ms, 2),
            "prefill_ms": round_metric(ctx.gen.prefill_ms, 2),
            "decode_ms": round_metric(ctx.gen.decode_ms, 2),
            "decode_tok_s": round_metric(ctx.gen.tok_s, 2),
            "accept_rate": round_metric(ctx.gen.accept_rate, 4),
            "vram_hit_rate": if ctx.gen.vram_hit_rate >= 0.0 { round_metric(ctx.gen.vram_hit_rate, 4) } else { -1.0 },
            "wall_s": round_metric(ctx.wall_s, 4),
            "route_wait_ms": round_metric(ctx.gen.route_wait_ms, 2),
            "cpu_cold_ms": round_metric(ctx.gen.cpu_cold_ms, 2),
            "host_ram_gb_s": round_metric(ctx.gen.host_ram_gb_s, 2),
            "draft_ms": round_metric(ctx.gen.draft_ms, 2),
            "lm_head_ms": round_metric(ctx.gen.lm_head_ms, 2),
            "commit_ms": round_metric(ctx.gen.commit_ms, 2),
            "submit_gap_ms": round_metric(submit_gap_ms, 2),
            "hw": ctx.gen.hw.to_json_value(ctx.gen.generated.len()),
        }),
    };
    let _ = session_logger.log_value(&record);
}
