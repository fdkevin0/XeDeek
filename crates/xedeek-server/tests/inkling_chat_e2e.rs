//! End-to-end HTTP + SSE verification for Inkling-2-Mini native chat protocol
//! (`<|message_*|>`, `<|content_thinking|>`, `<|content_text|>`,
//! `<|content_invoke_tool_json|>`, `<|end_message|>`, `<|content_model_end_sampling|>`).

mod common;
#[path = "common/loaded.rs"]
mod loaded;

use std::sync::Arc;

use common::{http_tcp, make_test_tokenizer};
use loaded::{LoadedTestServer, ParsedSse, StaticReplyEngine};
use serde_json::{json, Value};
use xedeek_server::SessionConfig;

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn inkling_native_chat_reasoning_and_tool_calls_http_and_sse() {
    let tok = make_test_tokenizer("inkling");
    assert_eq!(tok.eos_token_id(), 200_006);

    let engine = Arc::new(StaticReplyEngine {
        model_name: "inkling-2-mini".into(),
        max_ctx: 4096,
        tok: Arc::clone(&tok),
        reply_text: "<|message_model|><|content_thinking|>step1<|end_message|><|message_model|>lookup_vault<|content_invoke_tool_json|>{\"name\":\"lookup_vault\",\"args\":{\"key\":\"v1\"}}<|end_message|>".into(),
    });
    let srv = LoadedTestServer::start(
        "inkling-2-mini",
        engine,
        tok,
        SessionConfig {
            max_ctx: 4096,
            ..Default::default()
        },
    )
    .await;

    let req = json!({
        "model": "inkling-2-mini", "messages": [{"role": "user", "content": "Lookup v1"}],
        "tools": [{"type": "function", "function": {"name": "lookup_vault"}}],
        "chat_template_kwargs": {"enable_thinking": true}, "stream": false
    })
    .to_string();
    let r = http_tcp(srv.addr, "POST", "/v1/chat/completions", Some(&req)).await;
    assert_eq!(r.status, 200);
    let j = r.json();
    assert_eq!(
        (
            j["choices"][0]["finish_reason"].as_str(),
            j["choices"][0]["message"]["reasoning_content"].as_str(),
            &j["choices"][0]["message"]["content"],
            j["choices"][0]["message"]["tool_calls"][0]["function"]["name"].as_str(),
            j["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"].as_str(),
        ),
        (
            Some("tool_calls"),
            Some("step1"),
            &Value::Null,
            Some("lookup_vault"),
            Some("{\"key\":\"v1\"}")
        )
    );

    let sse_req = json!({
        "model": "inkling-2-mini", "messages": [{"role": "user", "content": "Lookup v1"}],
        "tools": [{"type": "function", "function": {"name": "lookup_vault"}}],
        "chat_template_kwargs": {"enable_thinking": true}, "stream": true
    })
    .to_string();
    let rs = http_tcp(srv.addr, "POST", "/v1/chat/completions", Some(&sse_req)).await;
    assert_eq!(rs.status, 200);
    assert!(rs
        .header("content-type")
        .unwrap_or("")
        .starts_with("text/event-stream"));
    let sse = ParsedSse::parse(&rs.body);
    assert!(sse.saw_done);
    let (sse_reasoning, sse_content, sse_tcs, sse_finish) = sse.collect_chat_deltas();
    assert_eq!(
        (
            sse_reasoning.as_str(),
            sse_content.as_str(),
            sse_tcs[0]["function"]["name"].as_str(),
            sse_finish.as_deref()
        ),
        ("step1", "", Some("lookup_vault"), Some("tool_calls"))
    );

    srv.shutdown().await;
}
