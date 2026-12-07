//! `/v1/chat/completions` request validation, cache-plan construction, and task dispatch.

use std::net::SocketAddr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use axum::body::Bytes;
use axum::extract::{ConnectInfo, Extension};
use axum::response::Response;
use serde_json::Value;
use xedeek_hf::tokenizer::ChatTemplateStyle;
use xedeek_runtime::telemetry::fnv1a_32;

use crate::dispatch::{dispatch_generation, GenerationDispatch};
use crate::engine_trait::GenerateRequest;
use crate::forensics::ResponseFormat;
use crate::openai::{
    build_prefill_checkpoints, format_turns_summary, unix_epoch_ms, RequestForensics,
    ValidatedChatRequest,
};
use crate::session::ChatContext;

static COMPLETION_SEQ: AtomicU64 = AtomicU64::new(0);

fn next_completion_id() -> String {
    let seq = COMPLETION_SEQ.fetch_add(1, Ordering::Relaxed) + 1;
    format!("chatcmpl-{}-{seq}", unix_epoch_ms())
}

pub(crate) async fn handle_chat_with_context(
    ctx: ChatContext,
    connect_info: Option<Extension<ConnectInfo<SocketAddr>>>,
    raw_body: Bytes,
) -> Response {
    let t_arrival = Instant::now();
    let mut validated = match ValidatedChatRequest::parse(&raw_body) {
        Ok(v) => v,
        Err(e) => return ctx.reject_bad_request(e.message, Some(e.code)),
    };

    // Gate heavy multimodal base64 decoding + CPU ViT encoding behind admission control.
    // Dropping `admitted` on any subsequent error automatically releases the slot/queue.
    let admitted = match ctx.admit_request() {
        Ok(slot) => slot,
        Err(resp) => return *resp,
    };

    let encoded = match ctx.encode_chat_request(&mut validated).await {
        Ok(enc) => enc,
        Err(resp) => return *resp,
    };

    if !validated.ignore_eos {
        let extra_stops: &[&str] = match encoded.template_style {
            ChatTemplateStyle::Harmony => &["<|call|>", "<|endoftext|>"],
            ChatTemplateStyle::Glm4 => &["<|user|>", "<|observation|>", "<|endoftext|>"],
            _ => &[],
        };
        for &stop in extra_stops {
            if !validated.stop_sequences.iter().any(|s| s == stop) {
                validated.stop_sequences.push(stop.to_owned());
            }
        }
    }

    let t_enqueue = Instant::now();
    let checkpoints = build_prefill_checkpoints(
        encoded.prompt_ids.len(),
        0,
        encoded.lcp.best_lcp,
        &encoded.cache_plan,
    );
    let tools_hash = validated
        .body
        .get("tools")
        .filter(|t| t.is_array())
        .map_or(0, |t| fnv1a_32(t.to_string().as_bytes()));

    let forensics = RequestForensics {
        tool_count: validated.tool_count,
        tools_hash,
        sys_tokens: encoded.sys_tokens,
        sys_hash: encoded
            .messages
            .first()
            .filter(|m| m.role == "system")
            .map_or(0, |m| fnv1a_32(m.content.as_bytes())),
        turns: format_turns_summary(&encoded.messages),
        splice_hits: encoded.splice_hits,
        assistant_turns: encoded.assistant_turns,
        enable_thinking: encoded.enable_thinking,
        checkpoints,
        cache_key_hash: encoded.cache_key_hash,
        allow_l3_spill: encoded.allow_l3_spill,
        lcp: encoded.lcp,
        raw_request: if encoded.session_log_enabled {
            validated.body
        } else {
            Value::Null
        },
    };

    dispatch_generation(
        ctx,
        admitted,
        GenerationDispatch {
            format: ResponseFormat::Chat(encoded.template_style),
            cmpl_id: next_completion_id(),
            connect_info,
            stream: validated.stream,
            model_name: encoded.model_name,
            session_log_enabled: encoded.session_log_enabled,
            gen_req: GenerateRequest {
                prompt_ids: encoded.prompt_ids,
                cache_plan: encoded.cache_plan,
                max_tokens: encoded.max_tokens,
                eos_id: encoded.effective_eos_id,
                sampling: validated.sampling,
                multimodal_inputs: encoded.multimodal_inputs,
            },
            stop_sequences: validated.stop_sequences,
            include_usage: validated.include_usage,
            initially_in_think: encoded.initially_in_think,
            prev_turn_fnv1a: encoded.prev_turn_fnv1a,
            has_tools: validated.has_tools,
            t_arrival,
            t_enqueue,
            forensics,
        },
    )
    .await
}
