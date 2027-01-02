//! Unified token-drain, stop-holdback, SSE streaming, and non-streaming JSON completion pipeline.

use std::convert::Infallible;
use std::pin::Pin;
use std::sync::Arc;
use std::task::{Context, Poll};
use std::time::Instant;

use axum::http::StatusCode;
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::Json;
use futures_core::Stream;
use serde_json::{json, Map, Value};
use tokio::sync::mpsc;
use tokio_util::sync::{CancellationToken, DropGuard};
use xedeek_frontend::tokenizer::{trim_ws, ChatStreamOutput, ChatStreamParser, ParsedToolCall};

pub(crate) struct EventStream {
    batches: mpsc::Receiver<Vec<Event>>,
    current: std::vec::IntoIter<Event>,
}

impl Stream for EventStream {
    type Item = Result<Event, Infallible>;

    fn poll_next(mut self: Pin<&mut Self>, cx: &mut Context<'_>) -> Poll<Option<Self::Item>> {
        loop {
            if let Some(event) = self.current.next() {
                return Poll::Ready(Some(Ok(event)));
            }
            let Some(batch) = std::task::ready!(self.batches.poll_recv(cx)) else {
                return Poll::Ready(None);
            };
            self.current = batch.into_iter();
        }
    }
}

use crate::assistant_cache::{find_earliest_stop, StopHoldback};
use crate::engine_trait::{GenMetrics, InferenceError, TokenBatch, TokenLogprob};
use crate::forensics::{CompletionOutcome, PreparedRequest, ResponseFormat};
use crate::openai::{
    format_chat_logprob_entries, format_text_logprobs, make_sse_chunk, openai_error_response,
    tool_calls_to_json, unix_epoch_sec, SseChunkBody,
};
use crate::session::{
    await_engine_task, ActiveRequestGuard, DaemonServices, EngineTaskHandle, ModelSession,
};
use crate::timings::{
    compute_finish_reason_with_stops, compute_tpot_ms, compute_ttft_ms, filter_non_eos_logprobs,
    make_timings_json, make_usage_json,
};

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

struct SseEmitter<'a> {
    req: &'a PreparedRequest,
    created: i64,
    logged_content: String,
    mode: EmitterMode,
}

impl<'a> SseEmitter<'a> {
    fn new(req: &'a PreparedRequest) -> Self {
        let mode = match req.format {
            ResponseFormat::Chat(style) => EmitterMode::Chat(ChatSseState {
                sent_role: false,
                emitted_tool_calls: false,
                tool_call_index: 0,
                pending_logprobs: Vec::new(),
                cached_reasoning: String::new(),
                cached_content: String::new(),
                logged_tool_calls: Vec::new(),
                parser: ChatStreamParser::new(style, req.initially_in_think, req.has_tools),
            }),
            ResponseFormat::TextCompletion => EmitterMode::Text {
                text_offset: 0,
                pending_logprobs: Vec::new(),
            },
        };
        Self {
            req,
            created: unix_epoch_sec(),
            logged_content: String::new(),
            mode,
        }
    }

    fn decode_batch(
        &mut self,
        detok: &mut xedeek_frontend::tokenizer::IncrementalDetokenizer<'_>,
        ids: &[i32],
    ) -> Result<String, xedeek_frontend::tokenizer::TokenizerError> {
        match &mut self.mode {
            EmitterMode::Chat(c) => c.parser.decode(detok, ids),
            EmitterMode::Text { .. } => detok.push(ids),
        }
    }

    fn emit_batch(
        &mut self,
        text: &str,
        batch_logprobs: &[TokenLogprob],
        mut decode_token: impl FnMut(u32) -> String,
        out: &mut Vec<Event>,
    ) {
        if self.req.logprobs_enabled && !batch_logprobs.is_empty() {
            match &mut self.mode {
                EmitterMode::Chat(c) => c.pending_logprobs.extend(format_chat_logprob_entries(
                    batch_logprobs,
                    &mut decode_token,
                )),
                EmitterMode::Text {
                    pending_logprobs, ..
                } => pending_logprobs.extend_from_slice(batch_logprobs),
            }
        }
        if text.is_empty() {
            return;
        }
        match &mut self.mode {
            EmitterMode::Chat(c) => {
                let parsed = c.parser.push(text);
                Self::emit_chat_parsed(
                    self.req,
                    self.created,
                    &mut self.logged_content,
                    c,
                    &parsed,
                    out,
                );
            }
            EmitterMode::Text {
                text_offset,
                pending_logprobs,
            } => {
                if self.req.session_log_enabled {
                    self.logged_content.push_str(text);
                }
                let lp = if self.req.logprobs_enabled && !pending_logprobs.is_empty() {
                    format_text_logprobs(
                        &std::mem::take(pending_logprobs),
                        text_offset,
                        decode_token,
                    )
                } else {
                    Value::Null
                };
                let chunk = make_sse_chunk(
                    &self.req.cmpl_id,
                    self.created,
                    &self.req.model_name,
                    SseChunkBody::Text(text),
                    lp,
                    None,
                );
                out.push(Event::default().data(chunk.to_string()));
            }
        }
    }

    fn emit_chat_parsed(
        req: &PreparedRequest,
        created: i64,
        logged_content: &mut String,
        c: &mut ChatSseState,
        parsed: &ChatStreamOutput,
        out: &mut Vec<Event>,
    ) {
        c.cached_reasoning.push_str(&parsed.reasoning);
        c.cached_content.push_str(&parsed.raw_content);
        if !parsed.reasoning.is_empty() {
            Self::emit_chat_delta(
                req,
                created,
                c,
                Map::from_iter([("reasoning_content".into(), json!(parsed.reasoning))]),
                out,
            );
        }
        if !parsed.content.is_empty() {
            if req.session_log_enabled {
                logged_content.push_str(&parsed.content);
            }
            Self::emit_chat_delta(
                req,
                created,
                c,
                Map::from_iter([("content".into(), json!(parsed.content))]),
                out,
            );
        }
        for tc in &parsed.tool_calls {
            if req.session_log_enabled {
                c.logged_tool_calls.push(json!({
                    "id": tc.id, "type": "function",
                    "function": { "name": tc.name, "arguments": tc.arguments },
                }));
            }
            let idx = c.tool_call_index;
            c.tool_call_index += 1;
            c.emitted_tool_calls = true;
            Self::emit_chat_delta(
                req,
                created,
                c,
                Map::from_iter([(
                    "tool_calls".into(),
                    json!([{
                        "index": idx, "id": tc.id, "type": "function",
                        "function": { "name": tc.name, "arguments": tc.arguments },
                    }]),
                )]),
                out,
            );
        }
    }

    fn emit_chat_delta(
        req: &PreparedRequest,
        created: i64,
        c: &mut ChatSseState,
        mut delta: Map<String, Value>,
        out: &mut Vec<Event>,
    ) {
        if !c.sent_role {
            delta.insert("role".into(), json!("assistant"));
            c.sent_role = true;
        }
        let lp = if req.logprobs_enabled && !c.pending_logprobs.is_empty() {
            json!({ "content": std::mem::take(&mut c.pending_logprobs) })
        } else {
            Value::Null
        };
        let chunk = make_sse_chunk(
            &req.cmpl_id,
            created,
            &req.model_name,
            SseChunkBody::ChatDelta(Value::Object(delta)),
            lp,
            None,
        );
        out.push(Event::default().data(chunk.to_string()));
    }

    fn flush_and_finish(&mut self, decode_token: impl FnMut(u32) -> String, out: &mut Vec<Event>) {
        match &mut self.mode {
            EmitterMode::Chat(c) => {
                let rem = c.parser.flush();
                Self::emit_chat_parsed(
                    self.req,
                    self.created,
                    &mut self.logged_content,
                    c,
                    &rem,
                    out,
                );
                if !c.sent_role {
                    Self::emit_chat_delta(
                        self.req,
                        self.created,
                        c,
                        Map::from_iter([("content".into(), json!(""))]),
                        out,
                    );
                } else if self.req.logprobs_enabled && !c.pending_logprobs.is_empty() {
                    Self::emit_chat_delta(self.req, self.created, c, Map::new(), out);
                }
            }
            EmitterMode::Text {
                text_offset,
                pending_logprobs,
            } if self.req.logprobs_enabled && !pending_logprobs.is_empty() => {
                let lp = format_text_logprobs(
                    &std::mem::take(pending_logprobs),
                    text_offset,
                    decode_token,
                );
                let chunk = make_sse_chunk(
                    &self.req.cmpl_id,
                    self.created,
                    &self.req.model_name,
                    SseChunkBody::Text(""),
                    lp,
                    None,
                );
                out.push(Event::default().data(chunk.to_string()));
            }
            EmitterMode::Text { .. } => {}
        }
    }

    fn push_final_chunks(
        &self,
        finish_reason: &str,
        usage: Option<Value>,
        timings: Value,
        out: &mut Vec<Event>,
    ) {
        let (object, body) = match self.mode {
            EmitterMode::Chat(_) => ("chat.completion.chunk", SseChunkBody::ChatDelta(json!({}))),
            EmitterMode::Text { .. } => ("text_completion", SseChunkBody::Text("")),
        };
        let mut final_chunk = make_sse_chunk(
            &self.req.cmpl_id,
            self.created,
            &self.req.model_name,
            body,
            Value::Null,
            Some(finish_reason),
        );
        if let Some(usage) = usage {
            out.push(Event::default().data(final_chunk.to_string()));
            let usage_chunk = json!({
                "id": self.req.cmpl_id, "object": object, "created": self.created,
                "model": self.req.model_name, "choices": [], "usage": usage, "timings": timings,
            });
            out.push(Event::default().data(usage_chunk.to_string()));
        } else {
            final_chunk["timings"] = timings;
            out.push(Event::default().data(final_chunk.to_string()));
        }
        out.push(Event::default().data("[DONE]"));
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
            EmitterMode::Chat(c) => (self.logged_content, c.cached_reasoning, c.logged_tool_calls),
            EmitterMode::Text { .. } => (self.logged_content, String::new(), Vec::new()),
        }
    }
}

pub(crate) trait SseBatchEmitter: Send {
    fn decode_batch(
        &mut self,
        detok: &mut xedeek_frontend::tokenizer::IncrementalDetokenizer<'_>,
        ids: &[i32],
    ) -> Result<String, xedeek_frontend::tokenizer::TokenizerError>;

    fn emit_batch(
        &mut self,
        text: &str,
        batch_logprobs: &[TokenLogprob],
        decode_token: &mut dyn FnMut(u32) -> String,
        out: &mut Vec<Event>,
    );
}

impl SseBatchEmitter for SseEmitter<'_> {
    fn decode_batch(
        &mut self,
        detok: &mut xedeek_frontend::tokenizer::IncrementalDetokenizer<'_>,
        ids: &[i32],
    ) -> Result<String, xedeek_frontend::tokenizer::TokenizerError> {
        SseEmitter::decode_batch(self, detok, ids)
    }

    fn emit_batch(
        &mut self,
        text: &str,
        batch_logprobs: &[TokenLogprob],
        decode_token: &mut dyn FnMut(u32) -> String,
        out: &mut Vec<Event>,
    ) {
        SseEmitter::emit_batch(self, text, batch_logprobs, decode_token, out);
    }
}

enum DrainSink<'a> {
    Sse {
        tx: &'a SseQueue,
        emitter: &'a mut (dyn SseBatchEmitter + Send),
    },
    Buffered {
        logprobs: Vec<TokenLogprob>,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum DrainEnd {
    Finished,
    MatchedStop,
    Closed,
    Overflow,
}

pub(crate) struct DrainOutcome {
    pub(crate) t_first: Option<Instant>,
    pub(crate) end: DrainEnd,
    pub(crate) tail: String,
    pub(crate) logprobs: Vec<TokenLogprob>,
}

pub(crate) struct SseQueue {
    batches: mpsc::Sender<Vec<Event>>,
    terminal: mpsc::OwnedPermit<Vec<Event>>,
}

impl SseQueue {
    pub(crate) fn channel(capacity: usize) -> (Self, EventStream) {
        // One token batch can emit several chat deltas. Keep them together and reserve
        // a separate slot for the entire finish/usage or error sequence and [DONE].
        let (batches, rx) = mpsc::channel(capacity + 1);
        let terminal = batches
            .clone()
            .try_reserve_owned()
            .expect("new SSE channel");
        let stream = EventStream {
            batches: rx,
            current: Vec::new().into_iter(),
        };
        (Self { batches, terminal }, stream)
    }

    async fn closed(&self) {
        self.batches.closed().await;
    }

    pub(crate) fn try_batch(
        &self,
        events: Vec<Event>,
        cancel: &CancellationToken,
    ) -> Result<(), DrainEnd> {
        if events.is_empty() {
            return Ok(());
        }
        self.batches.try_send(events).map_err(|err| {
            cancel.cancel();
            match err {
                mpsc::error::TrySendError::Closed(_) => DrainEnd::Closed,
                mpsc::error::TrySendError::Full(_) => DrainEnd::Overflow,
            }
        })
    }

    pub(crate) fn finish(self, events: Vec<Event>) {
        self.terminal.send(events);
    }

    fn finish_error(self, message: &str, kind: &str, code: Option<&str>) {
        let error = json!({"error": {"message": message, "type": kind, "code": code}});
        self.finish(vec![
            Event::default().data(error.to_string()),
            Event::default().data("[DONE]"),
        ]);
    }
}

async fn drain_token_stream(
    services: &DaemonServices,
    session: &ModelSession,
    req: &PreparedRequest,
    mut token_rx: mpsc::Receiver<TokenBatch>,
    cancel: &CancellationToken,
    mut sink: DrainSink<'_>,
) -> DrainOutcome {
    let mut detok = session.new_detokenizer(matches!(req.format, ResponseFormat::Chat(_)));
    let mut holdback = StopHoldback::new(req.stop_sequences.clone());
    let mut t_first: Option<Instant> = None;

    let end = 'stream: loop {
        let batch = match &sink {
            DrainSink::Sse { tx, .. } => tokio::select! {
                biased;
                () = session.cancelled() => break 'stream DrainEnd::Closed,
                () = tx.closed() => { cancel.cancel(); break 'stream DrainEnd::Closed; }
                maybe = token_rx.recv() => maybe,
            },
            DrainSink::Buffered { .. } => token_rx.recv().await,
        };
        let Some(batch) = batch else {
            break if holdback.hit_stop() {
                DrainEnd::MatchedStop
            } else {
                DrainEnd::Finished
            };
        };
        if batch.tokens.is_empty() {
            continue;
        }
        t_first.get_or_insert_with(Instant::now);
        services
            .metrics
            .on_active_tokens_for(&req.cmpl_id, batch.tokens.len(), None);
        if holdback.hit_stop() {
            continue;
        }
        let filtered_lp = if req.logprobs_enabled && !batch.logprobs.is_empty() {
            filter_non_eos_logprobs(
                batch.logprobs,
                req.effective_eos_id,
                &req.effective_stop_token_ids,
            )
        } else {
            Vec::new()
        };

        match &mut sink {
            DrainSink::Sse { tx, emitter } => {
                if let Ok(delta) = emitter.decode_batch(&mut detok, &batch.tokens) {
                    let safe = holdback.push(&delta);
                    let lp = if holdback.hit_stop() {
                        &[][..]
                    } else {
                        &filtered_lp
                    };
                    let mut events = Vec::new();
                    let mut decode_tok = |id| session.decode_token(id);
                    emitter.emit_batch(&safe, lp, &mut decode_tok, &mut events);
                    if holdback.hit_stop() {
                        cancel.cancel();
                    }
                    if let Err(end) = tx.try_batch(events, cancel) {
                        break 'stream end;
                    }
                }
            }
            DrainSink::Buffered { logprobs } => {
                logprobs.extend(filtered_lp);
                if !req.stop_sequences.is_empty() {
                    if let Ok(piece) = detok.push(&batch.tokens) {
                        let _ = holdback.push(&piece);
                        if holdback.hit_stop() {
                            cancel.cancel();
                        }
                    }
                }
            }
        }
    };

    let tail = if end == DrainEnd::Finished && matches!(sink, DrainSink::Sse { .. }) {
        holdback.finish(&detok.flush().unwrap_or_default())
    } else {
        String::new()
    };
    let logprobs = match sink {
        DrainSink::Buffered { logprobs } => logprobs,
        DrainSink::Sse { .. } => Vec::new(),
    };
    DrainOutcome {
        t_first,
        end,
        tail,
        logprobs,
    }
}

#[derive(Clone, Copy)]
struct StreamTimingsMs {
    queue_wait_ms: f64,
    ttft_ms: f64,
}

#[derive(Clone, Copy)]
struct AbortTimings {
    queue_wait_ms: f64,
    ttft_ms: f64,
    tpot_ms: f64,
    wall_s: f64,
}

#[derive(Clone, Copy)]
struct NonStreamingFinish {
    cache_assistant: bool,
    base_finish: &'static str,
}

struct RequestGuards<'a> {
    active: &'a mut Option<ActiveRequestGuard>,
    drop_guard: DropGuard,
}

fn finalize_sse_ok_stream(
    session: &ModelSession,
    req: &PreparedRequest,
    drain: &DrainOutcome,
    final_metrics: &GenMetrics,
    timings: StreamTimingsMs,
    emitter: &mut SseEmitter,
    sse_tx: SseQueue,
) -> (&'static str, f64) {
    let StreamTimingsMs {
        queue_wait_ms,
        ttft_ms,
    } = timings;
    let hit_stop = drain.end == DrainEnd::MatchedStop;
    if session.is_cancelled() {
        sse_tx.finish_error(
            "Server shutting down or model unloading",
            "server_error",
            Some("server_shutting_down"),
        );
        return ("shutdown", 0.0);
    }
    if drain.end == DrainEnd::Closed || (final_metrics.cancelled && !hit_stop) {
        return ("disconnect", 0.0);
    }
    let mut events = Vec::new();
    if !hit_stop {
        emitter.emit_batch(&drain.tail, &[], |_| String::new(), &mut events);
    }
    emitter.flush_and_finish(|id| session.decode_token(id), &mut events);
    if !hit_stop {
        if let Some((cached_content, cached_reasoning)) = emitter.cached_chat_texts() {
            session.cache_assistant_turn(
                req.prev_turn_fnv1a,
                cached_content,
                cached_reasoning,
                &final_metrics.generated,
                req.effective_eos_id,
                &req.effective_stop_token_ids,
            );
        }
    }
    let t_end = Instant::now();
    let wall_s = t_end.saturating_duration_since(req.t_arrival).as_secs_f64();
    let effective_decode_ms = if final_metrics.decode_ms > 0.0 {
        final_metrics.decode_ms
    } else {
        drain.t_first.map_or(0.0, |tf| {
            t_end.saturating_duration_since(tf).as_secs_f64() * 1000.0
        })
    };
    let tpot_ms = compute_tpot_ms(final_metrics.generated.len(), effective_decode_ms);
    let finish_reason = if emitter.emitted_tool_calls() {
        "tool_calls"
    } else if hit_stop {
        "stop"
    } else {
        compute_finish_reason_with_stops(
            &final_metrics.generated,
            req.effective_eos_id,
            &req.effective_stop_token_ids,
        )
    };
    let usage = req.include_usage.then(|| {
        make_usage_json(
            req.prompt_len,
            final_metrics.generated.len(),
            final_metrics.cached_tokens,
        )
    });
    let timings = make_timings_json(wall_s, queue_wait_ms, ttft_ms, tpot_ms, final_metrics);
    emitter.push_final_chunks(finish_reason, usage, timings, &mut events);
    sse_tx.finish(events);
    (finish_reason, effective_decode_ms)
}

pub(crate) fn sse_named_event(name: &str, payload: &Value) -> Event {
    Event::default().event(name).data(payload.to_string())
}

pub(crate) enum SseProtocolError<'a> {
    Overflow,
    Shutdown,
    Engine(&'a InferenceError),
}

pub(crate) trait SseProtocolEmitter: Send {
    fn initial_events(&mut self, req: &PreparedRequest) -> Vec<Event>;

    fn emit_parsed(&mut self, parsed: &ChatStreamOutput, out: &mut Vec<Event>);

    fn finish_ok(
        &mut self,
        req: &PreparedRequest,
        hit_stop: bool,
        base_finish: &'static str,
        metrics: &GenMetrics,
        out: &mut Vec<Event>,
    ) -> &'static str;

    fn emit_error(
        &mut self,
        req: &PreparedRequest,
        err: SseProtocolError<'_>,
        out: &mut Vec<Event>,
    );
}

struct ChatProtocolSseAdapter<E> {
    session_log_enabled: bool,
    parser: ChatStreamParser,
    cached_reasoning: String,
    cached_content: String,
    logged_content: String,
    logged_tool_calls: Vec<Value>,
    inner: E,
}

impl<E: SseProtocolEmitter> ChatProtocolSseAdapter<E> {
    fn new(req: &PreparedRequest, inner: E) -> Self {
        let style = match req.format {
            ResponseFormat::Chat(style) => style,
            ResponseFormat::TextCompletion => {
                unreachable!("Chat protocol SSE endpoint always prepares Chat format")
            }
        };
        Self {
            session_log_enabled: req.session_log_enabled,
            parser: ChatStreamParser::new(style, req.initially_in_think, req.has_tools),
            cached_reasoning: String::new(),
            cached_content: String::new(),
            logged_content: String::new(),
            logged_tool_calls: Vec::new(),
            inner,
        }
    }

    fn initial_events(&mut self, req: &PreparedRequest) -> Vec<Event> {
        self.inner.initial_events(req)
    }

    fn emit_error(
        &mut self,
        req: &PreparedRequest,
        err: SseProtocolError<'_>,
        out: &mut Vec<Event>,
    ) {
        self.inner.emit_error(req, err, out);
    }

    fn finish_ok(
        &mut self,
        req: &PreparedRequest,
        tail: &str,
        hit_stop: bool,
        base_finish: &'static str,
        metrics: &GenMetrics,
        out: &mut Vec<Event>,
    ) -> &'static str {
        if !tail.is_empty() {
            let parsed = self.parser.push(tail);
            self.record_and_emit(&parsed, out);
        }
        let rem = self.parser.flush();
        self.record_and_emit(&rem, out);
        self.inner
            .finish_ok(req, hit_stop, base_finish, metrics, out)
    }

    fn cached_texts(&self) -> (&str, &str) {
        (&self.cached_content, &self.cached_reasoning)
    }

    fn into_logged_parts(self) -> (String, String, Vec<Value>) {
        (
            self.logged_content,
            self.cached_reasoning,
            self.logged_tool_calls,
        )
    }

    fn record_and_emit(&mut self, parsed: &ChatStreamOutput, out: &mut Vec<Event>) {
        self.cached_reasoning.push_str(&parsed.reasoning);
        self.cached_content.push_str(&parsed.raw_content);
        if self.session_log_enabled {
            if !parsed.content.is_empty() {
                self.logged_content.push_str(&parsed.content);
            }
            for tc in &parsed.tool_calls {
                self.logged_tool_calls.push(json!({
                    "id": tc.id,
                    "type": "function",
                    "function": { "name": tc.name, "arguments": tc.arguments },
                }));
            }
        }
        self.inner.emit_parsed(parsed, out);
    }
}

impl<E: SseProtocolEmitter> SseBatchEmitter for ChatProtocolSseAdapter<E> {
    fn decode_batch(
        &mut self,
        detok: &mut xedeek_frontend::tokenizer::IncrementalDetokenizer<'_>,
        ids: &[i32],
    ) -> Result<String, xedeek_frontend::tokenizer::TokenizerError> {
        self.parser.decode(detok, ids)
    }

    fn emit_batch(
        &mut self,
        text: &str,
        _batch_logprobs: &[TokenLogprob],
        _decode_token: &mut dyn FnMut(u32) -> String,
        out: &mut Vec<Event>,
    ) {
        if text.is_empty() {
            return;
        }
        let parsed = self.parser.push(text);
        self.record_and_emit(&parsed, out);
    }
}

fn finalize_protocol_sse_ok<E: SseProtocolEmitter>(
    session: &ModelSession,
    req: &PreparedRequest,
    drain: &DrainOutcome,
    m: &GenMetrics,
    adapter: &mut ChatProtocolSseAdapter<E>,
    sse_tx: SseQueue,
) -> (&'static str, f64) {
    let hit_stop = drain.end == DrainEnd::MatchedStop;
    if session.is_cancelled() {
        let mut events = Vec::new();
        adapter.emit_error(req, SseProtocolError::Shutdown, &mut events);
        sse_tx.finish(events);
        return ("shutdown", 0.0);
    }
    if drain.end == DrainEnd::Closed || (m.cancelled && !hit_stop) {
        return ("disconnect", 0.0);
    }
    let base_finish = compute_finish_reason_with_stops(
        &m.generated,
        req.effective_eos_id,
        &req.effective_stop_token_ids,
    );
    let tail = if hit_stop { "" } else { drain.tail.as_str() };
    let mut events = Vec::new();
    let final_stop = adapter.finish_ok(req, tail, hit_stop, base_finish, m, &mut events);
    if !hit_stop {
        let (cached_content, cached_reasoning) = adapter.cached_texts();
        session.cache_assistant_turn(
            req.prev_turn_fnv1a,
            cached_content,
            cached_reasoning,
            &m.generated,
            req.effective_eos_id,
            &req.effective_stop_token_ids,
        );
    }
    sse_tx.finish(events);
    let t_end = Instant::now();
    let dec_ms = if m.decode_ms > 0.0 {
        m.decode_ms
    } else {
        drain.t_first.map_or(0.0, |tf| {
            t_end.saturating_duration_since(tf).as_secs_f64() * 1000.0
        })
    };
    (final_stop, dec_ms)
}

pub(crate) fn spawn_protocol_sse_response<E: SseProtocolEmitter + 'static>(
    services: DaemonServices,
    session: Arc<ModelSession>,
    req: PreparedRequest,
    token_rx: mpsc::Receiver<TokenBatch>,
    engine_task: EngineTaskHandle,
    cancel: CancellationToken,
    emitter: E,
) -> Response {
    let (sse_tx, sse_rx) = SseQueue::channel(token_rx.max_capacity() + 1);

    tokio::spawn(async move {
        let drop_guard = cancel.clone().drop_guard();
        let mut adapter = ChatProtocolSseAdapter::new(&req, emitter);
        let initial = adapter.initial_events(&req);
        if sse_tx.try_batch(initial, &cancel).is_err() {
            let (queue_wait_ms, gen_res, mut active_guard) =
                await_engine_task(engine_task, req.t_enqueue).await;
            let gen = gen_res.unwrap_or_default();
            let empty_tc = json!([]);
            session.finalize_completion(
                &services,
                &req,
                &CompletionOutcome::aborted(
                    "disconnect",
                    queue_wait_ms,
                    0.0,
                    0.0,
                    req.t_arrival.elapsed().as_secs_f64(),
                    &gen,
                    &empty_tc,
                ),
                &mut active_guard,
                drop_guard,
            );
            return;
        }

        let drain = drain_token_stream(
            &services,
            &session,
            &req,
            token_rx,
            &cancel,
            DrainSink::Sse {
                tx: &sse_tx,
                emitter: &mut adapter,
            },
        )
        .await;
        let (queue_wait_ms, gen_res, mut active_guard) =
            await_engine_task(engine_task, req.t_enqueue).await;
        let ttft_ms = gen_res.as_ref().map_or(0.0, |m| {
            compute_ttft_ms(req.t_arrival, drain.t_first, queue_wait_ms, m.prefill_ms)
        });

        let (finish_reason, final_metrics, mut effective_decode_ms) = match (drain.end, gen_res) {
            (DrainEnd::Overflow, Ok(m)) => {
                let mut events = Vec::new();
                adapter.emit_error(&req, SseProtocolError::Overflow, &mut events);
                sse_tx.finish(events);
                ("error", m, 0.0)
            }
            (_, Ok(m)) => {
                let (stop, dec_ms) =
                    finalize_protocol_sse_ok(&session, &req, &drain, &m, &mut adapter, sse_tx);
                (stop, m, dec_ms)
            }
            (_, Err(err)) => {
                let mut events = Vec::new();
                adapter.emit_error(&req, SseProtocolError::Engine(&err), &mut events);
                sse_tx.finish(events);
                ("error", GenMetrics::default(), 0.0)
            }
        };

        let wall_s = req.t_arrival.elapsed().as_secs_f64();
        if effective_decode_ms <= 0.0 {
            effective_decode_ms = final_metrics.decode_ms;
        }
        let tpot_ms = compute_tpot_ms(final_metrics.generated.len(), effective_decode_ms);
        let (logged_content, cached_reasoning, logged_tool_calls) = adapter.into_logged_parts();
        let tc_val = Value::Array(logged_tool_calls);
        session.finalize_completion(
            &services,
            &req,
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
            drop_guard,
        );
    });

    Sse::new(sse_rx)
        .keep_alive(KeepAlive::default())
        .into_response()
}

pub(crate) struct DecodedChatCompletion {
    pub(crate) text: String,
    pub(crate) reasoning: String,
    pub(crate) tool_calls: Vec<ParsedToolCall>,
    pub(crate) hit_stop: bool,
    pub(crate) base_finish: &'static str,
}

pub(crate) trait NonStreamingChatProtocol {
    fn map_engine_error(&self, err: InferenceError) -> Response;
    fn map_shutdown_error(&self) -> Response;
    fn build_payload(
        self,
        req: &PreparedRequest,
        metrics: &GenMetrics,
        decoded: &DecodedChatCompletion,
    ) -> (Value, &'static str);
}

fn decode_protocol_chat_completion(
    session: &ModelSession,
    req: &PreparedRequest,
    m: &GenMetrics,
    hit_stop: bool,
    logprobs: &mut Vec<TokenLogprob>,
) -> (DecodedChatCompletion, Value) {
    let (parser, raw_content, truncated_by_stop) =
        decode_non_streaming_text(session, req, &m.generated, logprobs);
    let mut parser = parser.expect("chat decoder created for chat protocol response");
    let (a, b) = (parser.push(&raw_content), parser.flush());
    let reasoning = format!("{}{}", a.reasoning, b.reasoning);
    let raw_cached = format!("{}{}", a.raw_content, b.raw_content);
    let mut text = format!("{}{}", a.content, b.content);
    let mut tool_calls = a.tool_calls;
    tool_calls.extend(b.tool_calls);
    if !tool_calls.is_empty() {
        text = trim_ws(&text).to_string();
    }
    if !hit_stop && !truncated_by_stop {
        session.cache_assistant_turn(
            req.prev_turn_fnv1a,
            &raw_cached,
            &reasoning,
            &m.generated,
            req.effective_eos_id,
            &req.effective_stop_token_ids,
        );
    }
    let base_finish = compute_finish_reason_with_stops(
        &m.generated,
        req.effective_eos_id,
        &req.effective_stop_token_ids,
    );
    let logged_tc = if tool_calls.is_empty() {
        json!([])
    } else {
        tool_calls_to_json(&tool_calls)
    };
    let decoded = DecodedChatCompletion {
        text,
        reasoning,
        tool_calls,
        hit_stop: hit_stop || truncated_by_stop,
        base_finish,
    };
    (decoded, logged_tc)
}

pub(crate) async fn finish_protocol_chat_non_streaming<P: NonStreamingChatProtocol>(
    services: DaemonServices,
    session: Arc<ModelSession>,
    req: PreparedRequest,
    token_rx: mpsc::Receiver<TokenBatch>,
    engine_task: EngineTaskHandle,
    cancel: CancellationToken,
    protocol: P,
) -> Response {
    let drop_guard = cancel.clone().drop_guard();
    let mut drain = drain_token_stream(
        &services,
        &session,
        &req,
        token_rx,
        &cancel,
        DrainSink::Buffered {
            logprobs: Vec::new(),
        },
    )
    .await;
    let (queue_wait_ms, gen_res, mut active_guard) =
        await_engine_task(engine_task, req.t_enqueue).await;
    let wall_s = req.t_arrival.elapsed().as_secs_f64();

    let m = match gen_res {
        Ok(m) => m,
        Err(err) => {
            let (empty, empty_tc) = (GenMetrics::default(), json!([]));
            session.finalize_completion(
                &services,
                &req,
                &CompletionOutcome::aborted(
                    "error",
                    queue_wait_ms,
                    0.0,
                    0.0,
                    wall_s,
                    &empty,
                    &empty_tc,
                ),
                &mut active_guard,
                drop_guard,
            );
            return protocol.map_engine_error(err);
        }
    };

    let ttft_ms = compute_ttft_ms(req.t_arrival, drain.t_first, queue_wait_ms, m.prefill_ms);
    let tpot_ms = compute_tpot_ms(m.generated.len(), m.decode_ms);
    let hit_stop = drain.end == DrainEnd::MatchedStop;
    if m.cancelled && !hit_stop {
        let shutting_down = session.is_cancelled();
        let empty_tc = json!([]);
        session.finalize_completion(
            &services,
            &req,
            &CompletionOutcome::aborted(
                if shutting_down {
                    "shutdown"
                } else {
                    "disconnect"
                },
                queue_wait_ms,
                ttft_ms,
                tpot_ms,
                wall_s,
                &m,
                &empty_tc,
            ),
            &mut active_guard,
            drop_guard,
        );
        return if shutting_down {
            protocol.map_shutdown_error()
        } else {
            StatusCode::from_u16(499)
                .unwrap_or(StatusCode::BAD_REQUEST)
                .into_response()
        };
    }

    let (decoded, logged_tc) =
        decode_protocol_chat_completion(&session, &req, &m, hit_stop, &mut drain.logprobs);
    let (payload, finish_reason) = protocol.build_payload(&req, &m, &decoded);
    session.finalize_completion(
        &services,
        &req,
        &CompletionOutcome {
            stream: false,
            finish_reason,
            queue_wait_ms,
            ttft_ms,
            decode_ms: m.decode_ms,
            tpot_ms,
            wall_s,
            content: &decoded.text,
            reasoning: &decoded.reasoning,
            tool_calls: &logged_tc,
            gen: &m,
        },
        &mut active_guard,
        drop_guard,
    );
    Json(payload).into_response()
}

pub(crate) fn spawn_sse_response(
    services: DaemonServices,
    session: Arc<ModelSession>,
    req: PreparedRequest,
    token_rx: mpsc::Receiver<TokenBatch>,
    engine_task: EngineTaskHandle,
    cancel: CancellationToken,
) -> Response {
    let (sse_tx, sse_rx) = SseQueue::channel(token_rx.max_capacity());

    tokio::spawn(async move {
        let drop_guard = cancel.clone().drop_guard();
        let mut emitter = SseEmitter::new(&req);
        let drain = drain_token_stream(
            &services,
            &session,
            &req,
            token_rx,
            &cancel,
            DrainSink::Sse {
                tx: &sse_tx,
                emitter: &mut emitter,
            },
        )
        .await;

        let (queue_wait_ms, gen_res, mut active_guard) =
            await_engine_task(engine_task, req.t_enqueue).await;
        let ttft_ms = gen_res.as_ref().map_or(0.0, |m| {
            compute_ttft_ms(req.t_arrival, drain.t_first, queue_wait_ms, m.prefill_ms)
        });

        let (finish_reason, final_metrics, mut effective_decode_ms) = match (drain.end, gen_res) {
            (DrainEnd::Overflow, Ok(m)) => {
                sse_tx.finish_error(
                    "Client did not consume the event stream fast enough",
                    "server_error",
                    Some("stream_capacity_exceeded"),
                );
                ("error", m, 0.0)
            }
            (_, Ok(m)) => {
                let (reason, dec_ms) = finalize_sse_ok_stream(
                    &session,
                    &req,
                    &drain,
                    &m,
                    StreamTimingsMs {
                        queue_wait_ms,
                        ttft_ms,
                    },
                    &mut emitter,
                    sse_tx,
                );
                (reason, m, dec_ms)
            }
            (_, Err(err)) => {
                let (err_msg, err_type) = match &err {
                    InferenceError::InvalidRequest(msg) => (msg.as_str(), "invalid_request_error"),
                    InferenceError::Execution(msg) => {
                        tracing::error!(cmpl_id = %req.cmpl_id, error = %msg, "streaming inference execution failed");
                        ("Internal inference error", "server_error")
                    }
                    InferenceError::MultimodalPrefixEvicted { required, actual } => {
                        tracing::error!(
                            cmpl_id = %req.cmpl_id,
                            required,
                            actual,
                            "streaming multimodal prefix eviction persisted after retry"
                        );
                        ("Internal inference error", "server_error")
                    }
                };
                sse_tx.finish_error(err_msg, err_type, None);
                ("error", GenMetrics::default(), 0.0)
            }
        };

        let wall_s = req.t_arrival.elapsed().as_secs_f64();
        if effective_decode_ms <= 0.0 {
            effective_decode_ms = final_metrics.decode_ms;
        }
        let tpot_ms = compute_tpot_ms(final_metrics.generated.len(), effective_decode_ms);
        let (logged_content, cached_reasoning, logged_tool_calls) = emitter.into_log_parts();
        let tc_val = Value::Array(logged_tool_calls);
        session.finalize_completion(
            &services,
            &req,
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
            drop_guard,
        );
    });

    Sse::new(sse_rx)
        .keep_alive(KeepAlive::default())
        .into_response()
}

struct NonStreamingChoice {
    object: &'static str,
    choice: Value,
    finish_reason: &'static str,
    logged_content: String,
    logged_reasoning: String,
    logged_tc: Value,
}

pub(crate) fn decode_non_streaming_text(
    session: &ModelSession,
    req: &PreparedRequest,
    generated: &[i32],
    logprobs: &mut Vec<TokenLogprob>,
) -> (Option<ChatStreamParser>, String, bool) {
    let mut parser = match req.format {
        ResponseFormat::Chat(style) => Some(ChatStreamParser::new(
            style,
            req.initially_in_think,
            req.has_tools,
        )),
        ResponseFormat::TextCompletion => None,
    };
    let mut raw_content = if let Some(parser) = &mut parser {
        let mut decoder = session.new_detokenizer(true);
        let mut text = parser.decode(&mut decoder, generated).unwrap_or_default();
        text.push_str(&decoder.flush().unwrap_or_default());
        text
    } else {
        session.decode_tokens(generated, false)
    };
    let mut truncated_by_stop = false;
    if let Some(pos) = (!req.stop_sequences.is_empty())
        .then(|| find_earliest_stop(&raw_content, &req.stop_sequences))
        .flatten()
    {
        raw_content.truncate(pos);
        truncated_by_stop = true;
    }
    if req.logprobs_enabled && truncated_by_stop {
        let mut kept_bytes = 0usize;
        let keep_n = logprobs
            .iter()
            .take_while(|lp| {
                kept_bytes += session.decode_token(lp.token_id).len();
                kept_bytes <= raw_content.len()
            })
            .count();
        logprobs.truncate(keep_n);
    }
    (parser, raw_content, truncated_by_stop)
}

fn build_non_streaming_choice(
    session: &ModelSession,
    req: &PreparedRequest,
    parser: Option<ChatStreamParser>,
    raw_content: String,
    logprobs: &[TokenLogprob],
    generated: &[i32],
    finish: NonStreamingFinish,
) -> NonStreamingChoice {
    let NonStreamingFinish {
        cache_assistant,
        base_finish,
    } = finish;
    match req.format {
        ResponseFormat::Chat(_) => {
            let mut parser = parser.expect("chat decoder created for chat response");
            let (a, b) = (parser.push(&raw_content), parser.flush());
            let reasoning = format!("{}{}", a.reasoning, b.reasoning);
            let raw_cached = format!("{}{}", a.raw_content, b.raw_content);
            let mut content = format!("{}{}", a.content, b.content);
            let mut tool_calls = a.tool_calls;
            tool_calls.extend(b.tool_calls);
            if !tool_calls.is_empty() {
                content = trim_ws(&content).to_string();
            }
            if cache_assistant {
                session.cache_assistant_turn(
                    req.prev_turn_fnv1a,
                    &raw_cached,
                    &reasoning,
                    generated,
                    req.effective_eos_id,
                    &req.effective_stop_token_ids,
                );
            }
            let finish_reason = if tool_calls.is_empty() {
                base_finish
            } else {
                "tool_calls"
            };
            let mut msg_obj = Map::from_iter([("role".into(), json!("assistant"))]);
            if !reasoning.is_empty() {
                msg_obj.insert("reasoning_content".into(), json!(reasoning));
            }
            let logged_tc = if tool_calls.is_empty() {
                msg_obj.insert("content".into(), json!(content));
                json!([])
            } else {
                let tc_arr = tool_calls_to_json(&tool_calls);
                msg_obj.insert(
                    "content".into(),
                    if content.is_empty() {
                        Value::Null
                    } else {
                        json!(content)
                    },
                );
                msg_obj.insert("tool_calls".into(), tc_arr.clone());
                tc_arr
            };
            let lp_val = if req.logprobs_enabled {
                json!({"content": format_chat_logprob_entries(logprobs, |id| session.decode_token(id))})
            } else {
                Value::Null
            };
            let choice = json!({
                "index": 0, "message": Value::Object(msg_obj),
                "logprobs": lp_val, "finish_reason": finish_reason,
            });
            NonStreamingChoice {
                object: "chat.completion",
                choice,
                finish_reason,
                logged_content: content,
                logged_reasoning: reasoning,
                logged_tc,
            }
        }
        ResponseFormat::TextCompletion => {
            let lp_val = if req.logprobs_enabled {
                let mut offset = 0usize;
                format_text_logprobs(logprobs, &mut offset, |id| session.decode_token(id))
            } else {
                Value::Null
            };
            let choice = json!({
                "text": raw_content, "index": 0,
                "logprobs": lp_val, "finish_reason": base_finish,
            });
            NonStreamingChoice {
                object: "text_completion",
                choice,
                finish_reason: base_finish,
                logged_content: raw_content,
                logged_reasoning: String::new(),
                logged_tc: json!([]),
            }
        }
    }
}

fn abort_non_streaming_error(
    services: &DaemonServices,
    session: &ModelSession,
    req: &PreparedRequest,
    timings: AbortTimings,
    err: InferenceError,
    guards: RequestGuards<'_>,
) -> Response {
    let (empty, empty_tc) = (GenMetrics::default(), json!([]));
    session.finalize_completion(
        services,
        req,
        &CompletionOutcome::aborted(
            "error",
            timings.queue_wait_ms,
            0.0,
            0.0,
            timings.wall_s,
            &empty,
            &empty_tc,
        ),
        guards.active,
        guards.drop_guard,
    );
    match err {
        InferenceError::InvalidRequest(msg) => openai_error_response(
            StatusCode::BAD_REQUEST,
            msg,
            "invalid_request_error",
            Some("invalid_request"),
        ),
        InferenceError::Execution(msg) => {
            tracing::error!(cmpl_id = %req.cmpl_id, error = %msg, "inference execution failed");
            openai_error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                "Internal inference error",
                "server_error",
                None,
            )
        }
        InferenceError::MultimodalPrefixEvicted { required, actual } => {
            tracing::error!(
                cmpl_id = %req.cmpl_id,
                required,
                actual,
                "multimodal prefix eviction persisted after retry"
            );
            openai_error_response(
                StatusCode::INTERNAL_SERVER_ERROR,
                "Internal inference error",
                "server_error",
                None,
            )
        }
    }
}

fn abort_non_streaming_cancelled(
    services: &DaemonServices,
    session: &ModelSession,
    req: &PreparedRequest,
    m: &GenMetrics,
    timings: AbortTimings,
    guards: RequestGuards<'_>,
) -> Response {
    let shutting_down = session.is_cancelled();
    let empty_tc = json!([]);
    let reason = if shutting_down {
        "shutdown"
    } else {
        "disconnect"
    };
    session.finalize_completion(
        services,
        req,
        &CompletionOutcome::aborted(
            reason,
            timings.queue_wait_ms,
            timings.ttft_ms,
            timings.tpot_ms,
            timings.wall_s,
            m,
            &empty_tc,
        ),
        guards.active,
        guards.drop_guard,
    );
    if shutting_down {
        openai_error_response(
            StatusCode::SERVICE_UNAVAILABLE,
            "Server shutting down or model unloading",
            "server_error",
            Some("server_shutting_down"),
        )
    } else {
        StatusCode::from_u16(499)
            .unwrap_or(StatusCode::BAD_REQUEST)
            .into_response()
    }
}

pub(crate) async fn finish_non_streaming(
    services: DaemonServices,
    session: Arc<ModelSession>,
    req: PreparedRequest,
    token_rx: mpsc::Receiver<TokenBatch>,
    engine_task: EngineTaskHandle,
    cancel: CancellationToken,
) -> Response {
    let drop_guard = cancel.clone().drop_guard();
    let mut drain = drain_token_stream(
        &services,
        &session,
        &req,
        token_rx,
        &cancel,
        DrainSink::Buffered {
            logprobs: Vec::new(),
        },
    )
    .await;
    let (queue_wait_ms, gen_res, mut active_guard) =
        await_engine_task(engine_task, req.t_enqueue).await;
    let wall_s = req.t_arrival.elapsed().as_secs_f64();

    let m = match gen_res {
        Ok(m) => m,
        Err(err) => {
            let timings = AbortTimings {
                queue_wait_ms,
                ttft_ms: 0.0,
                tpot_ms: 0.0,
                wall_s,
            };
            let guards = RequestGuards {
                active: &mut active_guard,
                drop_guard,
            };
            return abort_non_streaming_error(&services, &session, &req, timings, err, guards);
        }
    };

    let ttft_ms = compute_ttft_ms(req.t_arrival, drain.t_first, queue_wait_ms, m.prefill_ms);
    let tpot_ms = compute_tpot_ms(m.generated.len(), m.decode_ms);

    let hit_stop = drain.end == DrainEnd::MatchedStop;
    if m.cancelled && !hit_stop {
        let timings = AbortTimings {
            queue_wait_ms,
            ttft_ms,
            tpot_ms,
            wall_s,
        };
        let guards = RequestGuards {
            active: &mut active_guard,
            drop_guard,
        };
        return abort_non_streaming_cancelled(&services, &session, &req, &m, timings, guards);
    }

    let (parser, raw_content, truncated_by_stop) =
        decode_non_streaming_text(&session, &req, &m.generated, &mut drain.logprobs);
    let usage = make_usage_json(req.prompt_len, m.generated.len(), m.cached_tokens);
    let timings = make_timings_json(wall_s, queue_wait_ms, ttft_ms, tpot_ms, &m);
    let base_finish = if hit_stop || truncated_by_stop {
        "stop"
    } else {
        compute_finish_reason_with_stops(
            &m.generated,
            req.effective_eos_id,
            &req.effective_stop_token_ids,
        )
    };
    let built = build_non_streaming_choice(
        &session,
        &req,
        parser,
        raw_content,
        &drain.logprobs,
        &m.generated,
        NonStreamingFinish {
            cache_assistant: !hit_stop && !truncated_by_stop,
            base_finish,
        },
    );
    let payload = json!({
        "id": req.cmpl_id, "object": built.object, "created": unix_epoch_sec(),
        "model": req.model_name, "choices": [built.choice], "usage": usage, "timings": timings,
    });
    session.finalize_completion(
        &services,
        &req,
        &CompletionOutcome {
            stream: false,
            finish_reason: built.finish_reason,
            queue_wait_ms,
            ttft_ms,
            decode_ms: m.decode_ms,
            tpot_ms,
            wall_s,
            content: &built.logged_content,
            reasoning: &built.logged_reasoning,
            tool_calls: &built.logged_tc,
            gen: &m,
        },
        &mut active_guard,
        drop_guard,
    );
    Json(payload).into_response()
}

#[cfg(test)]
mod tests {
    use http_body_util::BodyExt;

    use super::*;

    async fn read_events(stream: EventStream) -> String {
        let body = Sse::new(stream).into_response().into_body();
        let bytes = body.collect().await.unwrap().to_bytes();
        String::from_utf8(bytes.to_vec()).unwrap()
    }

    #[tokio::test]
    async fn full_sse_queue_cancels_and_preserves_an_error_after_the_last_complete_batch() {
        let (queue, stream) = SseQueue::channel(1);
        let cancel = CancellationToken::new();
        let first = vec![
            Event::default().data("reasoning"),
            Event::default().data("content"),
        ];
        queue.try_batch(first, &cancel).unwrap();
        assert!(!cancel.is_cancelled());
        assert_eq!(
            queue.try_batch(vec![Event::default().data("lost")], &cancel),
            Err(DrainEnd::Overflow)
        );
        assert!(cancel.is_cancelled());
        queue.finish_error("full", "server_error", Some("stream_capacity_exceeded"));
        let body = read_events(stream).await;
        assert!(body.starts_with("data: reasoning\n\ndata: content\n\ndata: {"));
        assert!(body.contains("\"code\":\"stream_capacity_exceeded\""));
        assert!(!body.contains("lost"));
        assert!(body.ends_with("data: [DONE]\n\n"));
    }

    #[tokio::test]
    async fn matched_stop_flushes_safe_text_and_terminal_batch_even_when_generation_is_cancelled() {
        let (queue, stream) = SseQueue::channel(1);
        let cancel = CancellationToken::new();
        cancel.cancel();
        queue
            .try_batch(vec![Event::default().data("safe")], &cancel)
            .unwrap();
        queue.try_batch(Vec::new(), &cancel).unwrap();
        queue.finish(vec![
            Event::default().data("stop"),
            Event::default().data("usage"),
            Event::default().data("[DONE]"),
        ]);
        assert_eq!(
            read_events(stream).await,
            "data: safe\n\ndata: stop\n\ndata: usage\n\ndata: [DONE]\n\n"
        );
    }
}
