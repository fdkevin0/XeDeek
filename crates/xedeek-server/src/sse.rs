//! Non-blocking Server-Sent Events (SSE) streaming pipeline and chunk emitters.
//!
//! Reads [`TokenBatch`]es from a bounded `tokio::sync::mpsc::Receiver` while the
//! engine runs independently in its own Tokio task, ensuring GPU execution never
//! blocks on socket writes or client backpressure.

use std::convert::Infallible;
use std::time::Instant;

use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use serde_json::{json, Map, Value};
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;
use tokio_util::sync::CancellationToken;
use xedeek_hf::tokenizer::{ChatStreamOutput, ChatStreamParser, ParsedToolCall};

use crate::assistant_cache::StopHoldback;
use crate::engine_trait::{GenMetrics, InferenceError, TokenBatch, TokenLogprob};
use crate::forensics::{CancelOnDrop, ChatCompletionParams, CompletionOutcome, ResponseFormat};
use crate::openai::{
    format_chat_logprob_entries, format_text_logprobs, make_sse_chunk,
    make_sse_chunk_with_logprobs, make_text_sse_chunk, make_text_sse_chunk_with_logprobs,
    unix_epoch_sec,
};
use crate::session::{await_engine_task, ChatContext, EngineTaskHandle};
use crate::timings::{
    compute_finish_reason_with_stops, compute_tpot_ms, compute_ttft_ms, is_eos_token_id,
    make_timings_json, make_usage_json,
};

struct SseMeta {
    cmpl_id: String,
    created: i64,
    model_name: String,
    logprobs_enabled: bool,
    logged_content: String,
}

struct ChatSseState {
    sent_role: bool,
    emitted_tool_calls: bool,
    tool_call_index: usize,
    pending_logprobs: Vec<Value>,
    cached_reasoning: String,
    cached_content: String,
    logged_tool_calls: Vec<Value>,
    parser: ChatStreamParser,
}

enum EmitterMode {
    Chat(ChatSseState),
    Text {
        text_offset: usize,
        pending_logprobs: Vec<TokenLogprob>,
    },
}

struct SseEmitter {
    meta: SseMeta,
    mode: EmitterMode,
}

impl SseEmitter {
    fn new(params: &ChatCompletionParams, model_name: String) -> Self {
        let mode = match params.format {
            ResponseFormat::Chat(style) => EmitterMode::Chat(ChatSseState {
                sent_role: false,
                emitted_tool_calls: false,
                tool_call_index: 0,
                pending_logprobs: Vec::new(),
                cached_reasoning: String::new(),
                cached_content: String::new(),
                logged_tool_calls: Vec::new(),
                parser: ChatStreamParser::new(style, params.initially_in_think, params.has_tools),
            }),
            ResponseFormat::TextCompletion => EmitterMode::Text {
                text_offset: 0,
                pending_logprobs: Vec::new(),
            },
        };
        Self {
            meta: SseMeta {
                cmpl_id: params.cmpl_id.clone(),
                created: unix_epoch_sec(),
                model_name,
                logprobs_enabled: params.logprobs_enabled,
                logged_content: String::new(),
            },
            mode,
        }
    }

    fn emitted_tool_calls(&self) -> bool {
        matches!(&self.mode, EmitterMode::Chat(c) if c.emitted_tool_calls)
    }

    fn cached_chat_texts(&self) -> Option<(&str, &str)> {
        match &self.mode {
            EmitterMode::Chat(c) => Some((&c.cached_content, &c.cached_reasoning)),
            EmitterMode::Text { .. } => None,
        }
    }

    fn into_log_parts(self) -> (String, String, Vec<Value>) {
        match self.mode {
            EmitterMode::Chat(c) => (
                self.meta.logged_content,
                c.cached_reasoning,
                c.logged_tool_calls,
            ),
            EmitterMode::Text { .. } => (self.meta.logged_content, String::new(), Vec::new()),
        }
    }

    fn emit_batch(
        &mut self,
        text: &str,
        batch_logprobs: &[TokenLogprob],
        decode_token: impl FnMut(u32) -> String,
        log_enabled: bool,
        out: &mut Vec<Event>,
    ) {
        if self.meta.logprobs_enabled && !batch_logprobs.is_empty() {
            match &mut self.mode {
                EmitterMode::Chat(c) => {
                    c.pending_logprobs
                        .extend(format_chat_logprob_entries(batch_logprobs, decode_token));
                    self.emit_text(text, log_enabled, out);
                    return;
                }
                EmitterMode::Text {
                    pending_logprobs, ..
                } => {
                    pending_logprobs.extend_from_slice(batch_logprobs);
                }
            }
        }
        self.emit_text_with_decoder(text, decode_token, log_enabled, out);
    }

    fn emit_text(&mut self, text: &str, log_enabled: bool, out: &mut Vec<Event>) {
        self.emit_text_with_decoder(text, |_| String::new(), log_enabled, out);
    }

    fn emit_text_with_decoder(
        &mut self,
        text: &str,
        decode_token: impl FnMut(u32) -> String,
        log_enabled: bool,
        out: &mut Vec<Event>,
    ) {
        if text.is_empty() {
            return;
        }
        match &mut self.mode {
            EmitterMode::Chat(c) => {
                let parsed = c.parser.push(text);
                Self::emit_chat_parsed(&mut self.meta, c, &parsed, log_enabled, out);
            }
            EmitterMode::Text {
                text_offset,
                pending_logprobs,
            } => {
                if log_enabled {
                    self.meta.logged_content.push_str(text);
                }
                let lp = if self.meta.logprobs_enabled && !pending_logprobs.is_empty() {
                    format_text_logprobs(
                        &std::mem::take(pending_logprobs),
                        text_offset,
                        decode_token,
                    )
                } else {
                    Value::Null
                };
                let chunk = make_text_sse_chunk_with_logprobs(
                    &self.meta.cmpl_id,
                    self.meta.created,
                    &self.meta.model_name,
                    text,
                    lp,
                    None,
                );
                out.push(Event::default().data(chunk.to_string()));
            }
        }
    }

    fn flush_think_tail(&mut self, log_enabled: bool, out: &mut Vec<Event>) {
        if let EmitterMode::Chat(c) = &mut self.mode {
            let rem = c.parser.flush();
            Self::emit_chat_parsed(&mut self.meta, c, &rem, log_enabled, out);
        }
    }

    fn finish_stream(&mut self, decode_token: impl FnMut(u32) -> String, out: &mut Vec<Event>) {
        match &mut self.mode {
            EmitterMode::Chat(c) => {
                if !c.sent_role {
                    Self::emit_chat_field(&self.meta, c, "content", json!(""), out);
                } else if self.meta.logprobs_enabled && !c.pending_logprobs.is_empty() {
                    Self::emit_chat_delta(&self.meta, c, Map::new(), out);
                }
            }
            EmitterMode::Text {
                text_offset,
                pending_logprobs,
            } => {
                if self.meta.logprobs_enabled && !pending_logprobs.is_empty() {
                    let lp = format_text_logprobs(
                        &std::mem::take(pending_logprobs),
                        text_offset,
                        decode_token,
                    );
                    let chunk = make_text_sse_chunk_with_logprobs(
                        &self.meta.cmpl_id,
                        self.meta.created,
                        &self.meta.model_name,
                        "",
                        lp,
                        None,
                    );
                    out.push(Event::default().data(chunk.to_string()));
                }
            }
        }
    }

    fn push_final_chunks(
        &self,
        finish_reason: &str,
        usage: Option<Value>,
        timings: Value,
        out: &mut Vec<Event>,
    ) {
        let m = &self.meta;
        let (object, mut final_chunk) = match self.mode {
            EmitterMode::Chat(_) => (
                "chat.completion.chunk",
                make_sse_chunk(
                    &m.cmpl_id,
                    m.created,
                    &m.model_name,
                    json!({}),
                    Some(finish_reason),
                ),
            ),
            EmitterMode::Text { .. } => (
                "text_completion",
                make_text_sse_chunk(
                    &m.cmpl_id,
                    m.created,
                    &m.model_name,
                    "",
                    Some(finish_reason),
                ),
            ),
        };
        if let Some(usage) = usage {
            out.push(Event::default().data(final_chunk.to_string()));
            let usage_chunk = json!({
                "id": m.cmpl_id, "object": object, "created": m.created, "model": m.model_name,
                "choices": [], "usage": usage, "timings": timings,
            });
            out.push(Event::default().data(usage_chunk.to_string()));
        } else {
            final_chunk["timings"] = timings;
            out.push(Event::default().data(final_chunk.to_string()));
        }
        out.push(Event::default().data("[DONE]"));
    }

    fn emit_chat_parsed(
        meta: &mut SseMeta,
        c: &mut ChatSseState,
        parsed: &ChatStreamOutput,
        log_enabled: bool,
        out: &mut Vec<Event>,
    ) {
        c.cached_reasoning.push_str(&parsed.reasoning);
        c.cached_content.push_str(&parsed.raw_content);
        if !parsed.reasoning.is_empty() {
            Self::emit_chat_field(meta, c, "reasoning_content", json!(parsed.reasoning), out);
        }
        if !parsed.content.is_empty() {
            if log_enabled {
                meta.logged_content.push_str(&parsed.content);
            }
            Self::emit_chat_field(meta, c, "content", json!(parsed.content), out);
        }
        Self::emit_tool_calls(meta, c, &parsed.tool_calls, log_enabled, out);
    }

    fn emit_chat_field(
        meta: &SseMeta,
        c: &mut ChatSseState,
        key: &str,
        val: Value,
        out: &mut Vec<Event>,
    ) {
        let mut delta = Map::new();
        delta.insert(key.into(), val);
        Self::emit_chat_delta(meta, c, delta, out);
    }

    fn emit_chat_delta(
        meta: &SseMeta,
        c: &mut ChatSseState,
        mut delta: Map<String, Value>,
        out: &mut Vec<Event>,
    ) {
        if !c.sent_role {
            delta.insert("role".into(), json!("assistant"));
            c.sent_role = true;
        }
        let lp = if meta.logprobs_enabled && !c.pending_logprobs.is_empty() {
            json!({ "content": std::mem::take(&mut c.pending_logprobs) })
        } else {
            Value::Null
        };
        let chunk = make_sse_chunk_with_logprobs(
            &meta.cmpl_id,
            meta.created,
            &meta.model_name,
            Value::Object(delta),
            lp,
            None,
        );
        out.push(Event::default().data(chunk.to_string()));
    }

    fn emit_tool_calls(
        meta: &SseMeta,
        c: &mut ChatSseState,
        calls: &[ParsedToolCall],
        log_enabled: bool,
        out: &mut Vec<Event>,
    ) {
        for tc in calls {
            if log_enabled {
                c.logged_tool_calls.push(json!({
                    "id": tc.id, "type": "function",
                    "function": { "name": tc.name, "arguments": tc.arguments },
                }));
            }
            let idx = c.tool_call_index;
            c.tool_call_index += 1;
            c.emitted_tool_calls = true;
            Self::emit_chat_field(
                meta,
                c,
                "tool_calls",
                json!([{
                    "index": idx, "id": tc.id, "type": "function",
                    "function": { "name": tc.name, "arguments": tc.arguments },
                }]),
                out,
            );
        }
    }
}

pub(crate) fn spawn_sse_response(
    state: ChatContext,
    params: ChatCompletionParams,
    mut token_rx: mpsc::Receiver<TokenBatch>,
    engine_task: EngineTaskHandle,
    cancel: CancellationToken,
) -> Response {
    let (sse_tx, sse_rx) = mpsc::channel::<Result<Event, Infallible>>(64);

    tokio::spawn(async move {
        let mut guard = CancelOnDrop::new(cancel.clone());
        let log_enabled = params.session_log_enabled;
        let mut emitter = SseEmitter::new(&params, params.model_name.clone());
        let mut detok = state.new_detokenizer();
        let mut holdback = StopHoldback::new(params.stop_sequences.clone());
        let mut t_first: Option<Instant> = None;

        'stream: loop {
            let batch = tokio::select! {
                biased;
                () = sse_tx.closed() => { cancel.cancel(); break 'stream; }
                maybe_batch = token_rx.recv() => match maybe_batch {
                    Some(batch) => batch,
                    None => break 'stream,
                }
            };
            if batch.tokens.is_empty() {
                continue;
            }
            t_first.get_or_insert_with(Instant::now);
            state.record_active_tokens(&params.cmpl_id, batch.tokens.len());
            if holdback.hit_stop() {
                continue;
            }
            if let Ok(delta) = detok.push(&batch.tokens) {
                let safe = holdback.push(&delta);
                let mut events = Vec::new();
                if params.logprobs_enabled && !batch.logprobs.is_empty() && !holdback.hit_stop() {
                    let filtered: Vec<_> = batch
                        .logprobs
                        .into_iter()
                        .filter(|lp| {
                            !is_eos_token_id(
                                lp.token_id as i32,
                                params.effective_eos_id,
                                &params.effective_stop_token_ids,
                            )
                        })
                        .collect();
                    emitter.emit_batch(
                        &safe,
                        &filtered,
                        |id| state.decode_token(id),
                        log_enabled,
                        &mut events,
                    );
                } else {
                    emitter.emit_text(&safe, log_enabled, &mut events);
                }
                if holdback.hit_stop() {
                    cancel.cancel();
                }
                for ev in events {
                    if sse_tx.send(Ok(ev)).await.is_err() {
                        cancel.cancel();
                        break 'stream;
                    }
                }
            }
        }

        let (queue_wait_ms, gen_res, mut active_guard) =
            await_engine_task(engine_task, params.t_enqueue).await;
        let mut finish_reason = "error";
        let mut final_metrics = GenMetrics::default();
        let mut effective_decode_ms = 0.0;
        let mut ttft_ms = 0.0;

        match gen_res {
            Ok(m) => {
                final_metrics = m;
                ttft_ms = compute_ttft_ms(
                    params.t_arrival,
                    t_first,
                    queue_wait_ms,
                    final_metrics.prefill_ms,
                );
                let shutdown_hit = state.is_shutting_down();
                if !shutdown_hit && (!final_metrics.cancelled || holdback.hit_stop()) {
                    let mut events = Vec::new();
                    if !holdback.hit_stop() {
                        let tail = detok.flush().unwrap_or_default();
                        let rem = holdback.finish(&tail);
                        emitter.emit_text(&rem, log_enabled, &mut events);
                    }
                    emitter.flush_think_tail(log_enabled, &mut events);

                    if !holdback.hit_stop() {
                        if let Some((cached_content, cached_reasoning)) =
                            emitter.cached_chat_texts()
                        {
                            state.cache_assistant_turn(
                                params.prev_turn_fnv1a,
                                cached_content,
                                cached_reasoning,
                                &final_metrics.generated,
                                params.effective_eos_id,
                                &params.effective_stop_token_ids,
                                params.initially_in_think,
                            );
                        }
                    }

                    emitter.finish_stream(|id| state.decode_token(id), &mut events);
                    let t_end = Instant::now();
                    let wall_s = t_end
                        .saturating_duration_since(params.t_arrival)
                        .as_secs_f64();
                    effective_decode_ms = if final_metrics.decode_ms > 0.0 {
                        final_metrics.decode_ms
                    } else {
                        t_first.map_or(0.0, |tf| {
                            t_end.saturating_duration_since(tf).as_secs_f64() * 1000.0
                        })
                    };
                    let tpot_ms =
                        compute_tpot_ms(final_metrics.generated.len(), effective_decode_ms);
                    finish_reason = if emitter.emitted_tool_calls() {
                        "tool_calls"
                    } else if holdback.hit_stop() {
                        "stop"
                    } else {
                        compute_finish_reason_with_stops(
                            &final_metrics.generated,
                            params.effective_eos_id,
                            &params.effective_stop_token_ids,
                        )
                    };
                    let usage = params.include_usage.then(|| {
                        make_usage_json(
                            params.prompt_len,
                            final_metrics.generated.len(),
                            final_metrics.cached_tokens,
                        )
                    });
                    let timings =
                        make_timings_json(wall_s, queue_wait_ms, ttft_ms, tpot_ms, &final_metrics);
                    emitter.push_final_chunks(finish_reason, usage, timings, &mut events);
                    for ev in events {
                        if sse_tx.send(Ok(ev)).await.is_err() {
                            break;
                        }
                    }
                } else {
                    finish_reason = if shutdown_hit {
                        "shutdown"
                    } else {
                        "disconnect"
                    };
                }
            }
            Err(err) => {
                let (err_msg, err_type) = match &err {
                    InferenceError::InvalidRequest(msg) => (msg.as_str(), "invalid_request_error"),
                    InferenceError::Execution(msg) => {
                        tracing::error!(
                            cmpl_id = %params.cmpl_id,
                            error = %msg,
                            "streaming inference execution failed"
                        );
                        ("Internal inference error", "server_error")
                    }
                };
                let err_chunk =
                    json!({"error": {"message": err_msg, "type": err_type, "code": null}});
                let _ = sse_tx
                    .send(Ok(Event::default().data(err_chunk.to_string())))
                    .await;
                let _ = sse_tx.send(Ok(Event::default().data("[DONE]"))).await;
            }
        }

        let wall_s = params.t_arrival.elapsed().as_secs_f64();
        if effective_decode_ms <= 0.0 {
            effective_decode_ms = final_metrics.decode_ms;
        }
        let tpot_ms = compute_tpot_ms(final_metrics.generated.len(), effective_decode_ms);
        let (logged_content, cached_reasoning, logged_tool_calls) = emitter.into_log_parts();
        let tc_val = Value::Array(logged_tool_calls);
        state.finalize_completion(
            &params,
            &CompletionOutcome {
                stream: true,
                finish_reason,
                queue_wait_ms,
                ttft_ms,
                decode_ms: effective_decode_ms,
                tpot_ms,
                wall_s,
                content: &logged_content,
                reasoning: &cached_reasoning,
                tool_calls: &tc_val,
                gen: &final_metrics,
            },
            &mut active_guard,
            &mut guard,
        );
    });

    Sse::new(ReceiverStream::new(sse_rx))
        .keep_alive(KeepAlive::default())
        .into_response()
}
