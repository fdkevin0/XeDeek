//! Shared `/v1/chat/completions` and `/v1/completions` request handlers and generation dispatch.

use std::net::SocketAddr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use axum::body::Bytes;
use axum::extract::{ConnectInfo, Extension};
use axum::response::Response;
use serde_json::Value;
use xedeek_hf::tokenizer::ChatTemplateStyle;
use xedeek_runtime::sampler::SamplingParams;
use xedeek_runtime::telemetry::fnv1a_32;

use crate::engine_trait::GenerateRequest;
use crate::forensics::{ChatCompletionParams, ResponseFormat};
use crate::non_streaming::finish_non_streaming_chat;
use crate::openai::{
    build_prefill_checkpoints, format_turns_summary, unix_epoch_ms, RequestForensics,
    ValidatedChatRequest, ValidatedCompletionRequest,
};
use crate::session::{AdmittedSlot, ChatContext, EncodedPrompt};
use crate::sse::spawn_sse_response;

static COMPLETION_SEQ: AtomicU64 = AtomicU64::new(0);
static TEXT_COMPLETION_SEQ: AtomicU64 = AtomicU64::new(0);

fn next_id(seq: &AtomicU64, prefix: &str) -> String {
    format!(
        "{prefix}-{}-{}",
        unix_epoch_ms(),
        seq.fetch_add(1, Ordering::Relaxed) + 1
    )
}

struct DispatchMeta {
    format: ResponseFormat,
    cmpl_id: String,
    stream: bool,
    sampling: SamplingParams,
    stop_sequences: Vec<String>,
    include_usage: bool,
    initially_in_think: bool,
    prev_turn_fnv1a: u64,
    has_tools: bool,
    raw_body: Value,
    forensics: RequestForensics,
}

async fn finish_dispatch(
    ctx: ChatContext,
    admitted: AdmittedSlot,
    connect_info: Option<Extension<ConnectInfo<SocketAddr>>>,
    t_arrival: Instant,
    base: EncodedPrompt,
    mut meta: DispatchMeta,
) -> Response {
    let t_enqueue = Instant::now();
    let prompt_len = base.prompt_ids.len();
    meta.forensics.checkpoints =
        build_prefill_checkpoints(prompt_len, 0, base.lcp.best_lcp, &base.cache_plan);
    meta.forensics.cache_key_hash = base.cache_key_hash;
    meta.forensics.allow_nvme_spill = base.allow_nvme_spill;
    meta.forensics.lcp = base.lcp;
    meta.forensics.raw_request = if base.session_log_enabled {
        meta.raw_body
    } else {
        Value::Null
    };

    let client_ip = connect_info.map_or_else(String::new, |Extension(ConnectInfo(addr))| {
        addr.ip().to_string()
    });
    let params = ChatCompletionParams {
        format: meta.format,
        cmpl_id: meta.cmpl_id,
        client_ip,
        model_name: base.model_name,
        session_log_enabled: base.session_log_enabled,
        prompt_len,
        effective_eos_id: base.effective_eos_id,
        effective_stop_token_ids: base.effective_stop_token_ids.clone(),
        temperature: meta.sampling.temperature,
        stop_sequences: meta.stop_sequences,
        include_usage: meta.include_usage,
        logprobs_enabled: meta.sampling.logprobs.is_some(),
        initially_in_think: meta.initially_in_think,
        prev_turn_fnv1a: meta.prev_turn_fnv1a,
        has_tools: meta.has_tools,
        t_arrival,
        t_enqueue,
        forensics: meta.forensics,
    };
    let gen_req = GenerateRequest {
        prompt_ids: base.prompt_ids,
        cache_plan: base.cache_plan,
        max_tokens: base.max_tokens,
        eos_id: base.effective_eos_id,
        stop_token_ids: base.effective_stop_token_ids,
        sampling: meta.sampling,
        multimodal_inputs: base.multimodal_inputs,
    };
    let (token_rx, engine_task, child_cancel) =
        ctx.spawn_generation(params.cmpl_id.clone(), prompt_len, gen_req, admitted);
    if meta.stream {
        spawn_sse_response(ctx, params, token_rx, engine_task, child_cancel)
    } else {
        finish_non_streaming_chat(ctx, params, token_rx, engine_task, child_cancel).await
    }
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
    if !validated.ignore_eos && encoded.template_style == ChatTemplateStyle::Harmony {
        for &stop in &["<|call|>", "<|endoftext|>"] {
            if !validated.stop_sequences.iter().any(|s| s == stop) {
                validated.stop_sequences.push(stop.to_owned());
            }
        }
    }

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
        ..RequestForensics::default()
    };
    finish_dispatch(
        ctx,
        admitted,
        connect_info,
        t_arrival,
        encoded.base,
        DispatchMeta {
            format: ResponseFormat::Chat(encoded.template_style),
            cmpl_id: next_id(&COMPLETION_SEQ, "chatcmpl"),
            stream: validated.stream,
            sampling: validated.sampling,
            stop_sequences: validated.stop_sequences,
            include_usage: validated.include_usage,
            initially_in_think: encoded.initially_in_think,
            prev_turn_fnv1a: encoded.prev_turn_fnv1a,
            has_tools: validated.has_tools,
            raw_body: validated.body,
            forensics,
        },
    )
    .await
}

pub(crate) async fn handle_completion_with_context(
    ctx: ChatContext,
    connect_info: Option<Extension<ConnectInfo<SocketAddr>>>,
    raw_body: Bytes,
) -> Response {
    let t_arrival = Instant::now();
    let validated = match ValidatedCompletionRequest::parse(&raw_body) {
        Ok(v) => v,
        Err(e) => return ctx.reject_bad_request(e.message, Some(e.code)),
    };
    let admitted = match ctx.admit_request() {
        Ok(slot) => slot,
        Err(resp) => return *resp,
    };
    let base = match ctx.encode_completion_request(&validated).await {
        Ok(enc) => enc,
        Err(resp) => return *resp,
    };
    finish_dispatch(
        ctx,
        admitted,
        connect_info,
        t_arrival,
        base,
        DispatchMeta {
            format: ResponseFormat::TextCompletion,
            cmpl_id: next_id(&TEXT_COMPLETION_SEQ, "cmpl"),
            stream: validated.stream,
            sampling: validated.sampling,
            stop_sequences: validated.stop_sequences,
            include_usage: validated.include_usage,
            initially_in_think: false,
            prev_turn_fnv1a: 0,
            has_tools: false,
            raw_body: validated.body,
            forensics: RequestForensics {
                turns: "RAW".into(),
                ..RequestForensics::default()
            },
        },
    )
    .await
}
