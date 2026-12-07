//! Shared generation dispatch across `/v1/chat/completions` and `/v1/completions`.

use std::net::SocketAddr;
use std::time::Instant;

use axum::extract::{ConnectInfo, Extension};
use axum::response::Response;

use crate::engine_trait::GenerateRequest;
use crate::forensics::{ChatCompletionParams, ResponseFormat};
use crate::non_streaming::finish_non_streaming_chat;
use crate::openai::RequestForensics;
use crate::session::{AdmittedSlot, ChatContext};
use crate::sse::spawn_sse_response;

/// Endpoint-normalized parameters for spawning an engine generation task and
/// routing its output to either the SSE or non-streaming JSON responder.
pub(crate) struct GenerationDispatch {
    pub(crate) format: ResponseFormat,
    pub(crate) cmpl_id: String,
    pub(crate) connect_info: Option<Extension<ConnectInfo<SocketAddr>>>,
    pub(crate) stream: bool,
    pub(crate) model_name: String,
    pub(crate) session_log_enabled: bool,
    pub(crate) gen_req: GenerateRequest,
    pub(crate) stop_sequences: Vec<String>,
    pub(crate) include_usage: bool,
    pub(crate) initially_in_think: bool,
    pub(crate) prev_turn_fnv1a: u64,
    pub(crate) has_tools: bool,
    pub(crate) t_arrival: Instant,
    pub(crate) t_enqueue: Instant,
    pub(crate) forensics: RequestForensics,
}

/// Spawns generation on `ctx` with `admitted` slot and returns either an SSE
/// stream response or a completed JSON response.
pub(crate) async fn dispatch_generation(
    ctx: ChatContext,
    admitted: AdmittedSlot,
    req: GenerationDispatch,
) -> Response {
    let client_ip = req
        .connect_info
        .map_or_else(String::new, |Extension(ConnectInfo(addr))| {
            addr.ip().to_string()
        });
    let prompt_len = req.gen_req.prompt_ids.len();
    let effective_eos_id = req.gen_req.eos_id;
    let effective_stop_token_ids = req.gen_req.stop_token_ids.clone();
    let temperature = req.gen_req.sampling.temperature;
    let logprobs_enabled = req.gen_req.sampling.logprobs.is_some();

    let (token_rx, engine_task, child_cancel) =
        ctx.spawn_generation(req.cmpl_id.clone(), prompt_len, req.gen_req, admitted);

    let params = ChatCompletionParams {
        format: req.format,
        cmpl_id: req.cmpl_id,
        client_ip,
        model_name: req.model_name,
        session_log_enabled: req.session_log_enabled,
        prompt_len,
        effective_eos_id,
        effective_stop_token_ids,
        temperature,
        stop_sequences: req.stop_sequences,
        include_usage: req.include_usage,
        logprobs_enabled,
        initially_in_think: req.initially_in_think,
        prev_turn_fnv1a: req.prev_turn_fnv1a,
        has_tools: req.has_tools,
        t_arrival: req.t_arrival,
        t_enqueue: req.t_enqueue,
        forensics: req.forensics,
    };

    if req.stream {
        return spawn_sse_response(ctx, params, token_rx, engine_task, child_cancel);
    }

    finish_non_streaming_chat(ctx, params, token_rx, engine_task, child_cancel).await
}
