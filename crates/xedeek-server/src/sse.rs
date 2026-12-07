//! Non-blocking Server-Sent Events (SSE) streaming pipeline.
//!
//! Reads [`TokenBatch`]es from a bounded `tokio::sync::mpsc::Receiver` while the
//! engine runs independently in its own Tokio task, ensuring GPU execution never
//! blocks on socket writes or client backpressure.

use std::convert::Infallible;
use std::time::Instant;

use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use serde_json::{json, Value};
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;
use tokio_util::sync::CancellationToken;

use crate::assistant_cache::StopHoldback;
use crate::engine_trait::{GenMetrics, InferenceError, TokenBatch};
use crate::forensics::{CancelOnDrop, ChatCompletionParams, CompletionOutcome};
use crate::session::{ChatContext, EngineTaskHandle};
use crate::sse_emitter::SseEmitter;
use crate::timings::{
    compute_finish_reason_with_stops, compute_tpot_ms, compute_ttft_ms, is_eos_token_id,
    make_timings_json, make_usage_json,
};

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
                () = sse_tx.closed() => {
                    cancel.cancel();
                    break 'stream;
                }
                maybe_batch = token_rx.recv() => {
                    let Some(batch) = maybe_batch else {
                        break 'stream;
                    };
                    batch
                }
            };
            if batch.tokens.is_empty() {
                continue;
            }
            if t_first.is_none() {
                t_first = Some(Instant::now());
            }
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

        let (t_run, gen_res, mut active_guard) = match engine_task.await {
            Ok(triple) => triple,
            Err(e) => (
                params.t_enqueue,
                Err(InferenceError::Execution(format!(
                    "engine task panicked: {e}"
                ))),
                None,
            ),
        };
        let queue_wait_ms = t_run
            .saturating_duration_since(params.t_enqueue)
            .as_secs_f64()
            * 1000.0;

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

                    emitter.finish_stream(|id| state.decode_token(id), log_enabled, &mut events);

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
                let err_chunk = json!({
                    "error": {
                        "message": err_msg,
                        "type": err_type,
                        "code": null,
                    }
                });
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
