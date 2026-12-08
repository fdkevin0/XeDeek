//! Non-streaming `/v1/chat/completions` and `/v1/completions` response handler.

use std::time::Instant;

use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde_json::{json, Map, Value};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;
use xedeek_hf::tokenizer::{
    extract_tool_calls, trim_ws, ChatStreamParser, ChatTemplateStyle, ThinkStreamParser,
};

use crate::assistant_cache::{find_earliest_stop, StopHoldback};
use crate::engine_trait::{GenMetrics, InferenceError, TokenBatch, TokenLogprob};
use crate::forensics::{CancelOnDrop, ChatCompletionParams, CompletionOutcome, ResponseFormat};
use crate::openai::{
    format_chat_logprob_entries, format_text_logprobs, openai_error_response, tool_calls_to_json,
    unix_epoch_sec,
};
use crate::session::{await_engine_task, ChatContext, EngineTaskHandle};
use crate::timings::{
    compute_finish_reason_with_stops, compute_tpot_ms, compute_ttft_ms, is_eos_token_id,
    make_timings_json, make_usage_json,
};

pub(crate) async fn finish_non_streaming_chat(
    state: ChatContext,
    params: ChatCompletionParams,
    mut token_rx: mpsc::Receiver<TokenBatch>,
    engine_task: EngineTaskHandle,
    cancel: CancellationToken,
) -> Response {
    let mut drop_guard = CancelOnDrop::new(cancel.clone());
    let mut stop_detok = state.new_detokenizer();
    let mut stop_holdback = StopHoldback::new(params.stop_sequences.clone());
    let mut collected_logprobs: Vec<TokenLogprob> = Vec::new();
    let mut t_first: Option<Instant> = None;

    while let Some(batch) = token_rx.recv().await {
        if batch.tokens.is_empty() {
            continue;
        }
        t_first.get_or_insert_with(Instant::now);
        state.record_active_tokens(&params.cmpl_id, batch.tokens.len());
        if params.logprobs_enabled && !stop_holdback.hit_stop() {
            collected_logprobs.extend(batch.logprobs.into_iter().filter(|lp| {
                !is_eos_token_id(
                    lp.token_id as i32,
                    params.effective_eos_id,
                    &params.effective_stop_token_ids,
                )
            }));
        }
        if !params.stop_sequences.is_empty() && !stop_holdback.hit_stop() {
            if let Ok(piece) = stop_detok.push(&batch.tokens) {
                let _ = stop_holdback.push(&piece);
                if stop_holdback.hit_stop() {
                    cancel.cancel();
                }
            }
        }
    }
    let hit_stop_seq = stop_holdback.hit_stop();
    let (queue_wait_ms, gen_res, mut active_guard) =
        await_engine_task(engine_task, params.t_enqueue).await;
    let wall_s = params.t_arrival.elapsed().as_secs_f64();

    let m = match gen_res {
        Ok(m) => m,
        Err(err) => {
            let (empty, empty_tc) = (GenMetrics::default(), json!([]));
            state.finalize_completion(
                &params,
                &CompletionOutcome {
                    stream: false,
                    finish_reason: "error",
                    queue_wait_ms,
                    ttft_ms: 0.0,
                    decode_ms: 0.0,
                    tpot_ms: 0.0,
                    wall_s,
                    content: "",
                    reasoning: "",
                    tool_calls: &empty_tc,
                    gen: &empty,
                },
                &mut active_guard,
                &mut drop_guard,
            );
            return match err {
                InferenceError::InvalidRequest(msg) => openai_error_response(
                    StatusCode::BAD_REQUEST,
                    msg,
                    "invalid_request_error",
                    Some("invalid_request"),
                ),
                InferenceError::Execution(msg) => {
                    tracing::error!(cmpl_id = %params.cmpl_id, error = %msg, "inference execution failed");
                    openai_error_response(
                        StatusCode::INTERNAL_SERVER_ERROR,
                        "Internal inference error",
                        "server_error",
                        None,
                    )
                }
            };
        }
    };

    let ttft_ms = compute_ttft_ms(params.t_arrival, t_first, queue_wait_ms, m.prefill_ms);
    let tpot_ms = compute_tpot_ms(m.generated.len(), m.decode_ms);

    if m.cancelled && !hit_stop_seq {
        let shutting_down = state.is_shutting_down();
        let empty_tc = json!([]);
        state.finalize_completion(
            &params,
            &CompletionOutcome {
                stream: false,
                finish_reason: if shutting_down {
                    "shutdown"
                } else {
                    "disconnect"
                },
                queue_wait_ms,
                ttft_ms,
                decode_ms: m.decode_ms,
                tpot_ms,
                wall_s,
                content: "",
                reasoning: "",
                tool_calls: &empty_tc,
                gen: &m,
            },
            &mut active_guard,
            &mut drop_guard,
        );
        return if shutting_down {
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
        };
    }

    let mut raw_content = state.decode_tokens(&m.generated);
    let mut truncated_by_stop = false;
    if !params.stop_sequences.is_empty() {
        if let Some(pos) = find_earliest_stop(&raw_content, &params.stop_sequences) {
            raw_content.truncate(pos);
            truncated_by_stop = true;
        }
    }
    if params.logprobs_enabled && truncated_by_stop {
        let mut kept_bytes = 0usize;
        let keep_n = collected_logprobs
            .iter()
            .take_while(|lp| {
                kept_bytes += state.decode_token(lp.token_id).len();
                kept_bytes <= raw_content.len()
            })
            .count();
        collected_logprobs.truncate(keep_n);
    }

    let usage = make_usage_json(params.prompt_len, m.generated.len(), m.cached_tokens);
    let timings = make_timings_json(wall_s, queue_wait_ms, ttft_ms, tpot_ms, &m);
    let base_finish = if hit_stop_seq || truncated_by_stop {
        "stop"
    } else {
        compute_finish_reason_with_stops(
            &m.generated,
            params.effective_eos_id,
            &params.effective_stop_token_ids,
        )
    };

    let (object, choice, finish_reason, logged_content, logged_reasoning, logged_tc) = match params
        .format
    {
        ResponseFormat::Chat(style) => {
            let cache_turn = |content: &str, reasoning: &str| {
                if !hit_stop_seq && !truncated_by_stop {
                    state.cache_assistant_turn(
                        params.prev_turn_fnv1a,
                        content,
                        reasoning,
                        &m.generated,
                        params.effective_eos_id,
                        &params.effective_stop_token_ids,
                        params.initially_in_think,
                    );
                }
            };
            let (reasoning, content, tool_calls) = if matches!(
                style,
                ChatTemplateStyle::Inkling | ChatTemplateStyle::Harmony
            ) {
                let mut parser =
                    ChatStreamParser::new(style, params.initially_in_think, params.has_tools);
                let (a, b) = (parser.push(&raw_content), parser.flush());
                let reasoning = format!("{}{}", a.reasoning, b.reasoning);
                let mut content = format!("{}{}", a.content, b.content);
                let mut tool_calls = a.tool_calls;
                tool_calls.extend(b.tool_calls);
                if !tool_calls.is_empty() {
                    content = trim_ws(&content).to_owned();
                }
                cache_turn(&content, &reasoning);
                (reasoning, content, tool_calls)
            } else {
                let mut parser = ThinkStreamParser::new(params.initially_in_think);
                let (a, b) = (parser.push(&raw_content), parser.flush());
                let reasoning = format!("{}{}", a.reasoning, b.reasoning);
                let mut content = format!("{}{}", a.content, b.content);
                cache_turn(&content, &reasoning);
                let tool_calls = if params.has_tools {
                    extract_tool_calls(&mut content)
                } else {
                    Vec::new()
                };
                (reasoning, content, tool_calls)
            };

            let finish_reason = if tool_calls.is_empty() {
                base_finish
            } else {
                "tool_calls"
            };
            let mut msg_obj = Map::new();
            msg_obj.insert("role".into(), json!("assistant"));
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
            let logprobs = if params.logprobs_enabled {
                json!({"content": format_chat_logprob_entries(&collected_logprobs, |id| state.decode_token(id))})
            } else {
                Value::Null
            };
            let choice = json!({
                "index": 0, "message": Value::Object(msg_obj),
                "logprobs": logprobs, "finish_reason": finish_reason,
            });
            (
                "chat.completion",
                choice,
                finish_reason,
                content,
                reasoning,
                logged_tc,
            )
        }
        ResponseFormat::TextCompletion => {
            let logprobs = if params.logprobs_enabled {
                let mut offset = 0usize;
                format_text_logprobs(&collected_logprobs, &mut offset, |id| {
                    state.decode_token(id)
                })
            } else {
                Value::Null
            };
            let choice = json!({
                "text": raw_content, "index": 0,
                "logprobs": logprobs, "finish_reason": base_finish,
            });
            (
                "text_completion",
                choice,
                base_finish,
                raw_content,
                String::new(),
                json!([]),
            )
        }
    };

    let payload = json!({
        "id": params.cmpl_id,
        "object": object,
        "created": unix_epoch_sec(),
        "model": params.model_name,
        "choices": [choice],
        "usage": usage,
        "timings": timings,
    });
    state.finalize_completion(
        &params,
        &CompletionOutcome {
            stream: false,
            finish_reason,
            queue_wait_ms,
            ttft_ms,
            decode_ms: m.decode_ms,
            tpot_ms,
            wall_s,
            content: &logged_content,
            reasoning: &logged_reasoning,
            tool_calls: &logged_tc,
            gen: &m,
        },
        &mut active_guard,
        &mut drop_guard,
    );
    Json(payload).into_response()
}
