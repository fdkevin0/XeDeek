//! `/v1/completions` raw-prompt validation, cache-plan construction, and task dispatch.

use std::net::SocketAddr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use axum::body::Bytes;
use axum::extract::{ConnectInfo, Extension};
use axum::response::Response;
use serde_json::Value;

use crate::dispatch::{dispatch_generation, GenerationDispatch};
use crate::engine_trait::GenerateRequest;
use crate::forensics::ResponseFormat;
use crate::openai::{
    build_prefill_checkpoints, unix_epoch_ms, RequestForensics, ValidatedCompletionRequest,
};
use crate::session::ChatContext;

static TEXT_COMPLETION_SEQ: AtomicU64 = AtomicU64::new(0);

fn next_text_completion_id() -> String {
    let seq = TEXT_COMPLETION_SEQ.fetch_add(1, Ordering::Relaxed) + 1;
    format!("cmpl-{}-{seq}", unix_epoch_ms())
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

    // Gate tokenization and execution behind admission control.
    // Dropping `admitted` on any subsequent error automatically releases the slot/queue.
    let admitted = match ctx.admit_request() {
        Ok(slot) => slot,
        Err(resp) => return *resp,
    };

    let encoded = match ctx.encode_completion_request(&validated).await {
        Ok(enc) => enc,
        Err(resp) => return *resp,
    };

    let t_enqueue = Instant::now();
    let checkpoints = build_prefill_checkpoints(
        encoded.prompt_ids.len(),
        0,
        encoded.lcp.best_lcp,
        &encoded.cache_plan,
    );

    let forensics = RequestForensics {
        turns: "RAW".into(),
        checkpoints,
        cache_key_hash: encoded.cache_key_hash,
        allow_l3_spill: encoded.allow_l3_spill,
        lcp: encoded.lcp,
        raw_request: if encoded.session_log_enabled {
            validated.body
        } else {
            Value::Null
        },
        ..RequestForensics::default()
    };

    dispatch_generation(
        ctx,
        admitted,
        GenerationDispatch {
            format: ResponseFormat::TextCompletion,
            cmpl_id: next_text_completion_id(),
            connect_info,
            stream: validated.stream,
            model_name: encoded.model_name,
            session_log_enabled: encoded.session_log_enabled,
            gen_req: GenerateRequest {
                prompt_ids: encoded.prompt_ids,
                cache_plan: encoded.cache_plan,
                max_tokens: encoded.max_tokens,
                eos_id: encoded.effective_eos_id,
                stop_token_ids: encoded.effective_stop_token_ids,
                sampling: validated.sampling,
                multimodal_inputs: Vec::new(),
            },
            stop_sequences: validated.stop_sequences,
            include_usage: validated.include_usage,
            initially_in_think: false,
            prev_turn_fnv1a: 0,
            has_tools: false,
            t_arrival,
            t_enqueue,
            forensics,
        },
    )
    .await
}
