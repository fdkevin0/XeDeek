//! End-to-end offline HTTP & SSE tests for native Anthropic `POST /v1/messages`,
//! dual `x-api-key` / `Authorization: Bearer` auth, `tool_choice` grammar constraints,
//! `thinking_budget` / `reasoning_effort`, and `min_p` / `logit_bias` request wiring.

mod common;

use std::sync::Arc;

use serde_json::{json, Value};
use xedeek_runtime::sampler::ResponseFormatMode;
use xedeek_server::SessionConfig;

use common::stub::{LoadedTestServer, StubEngine};
use common::{http_tcp, http_tcp_with_headers, qwen_tokenizer};

fn parse_named_sse(body: &str) -> Vec<(String, Value)> {
    let mut out = Vec::new();
    let mut current_event = String::new();
    for line in body.lines() {
        if let Some(ev) = line.strip_prefix("event:") {
            ev.trim().clone_into(&mut current_event);
        } else if let Some(data) = line.strip_prefix("data:") {
            let parsed: Value = serde_json::from_str(data.trim()).expect("valid SSE JSON data");
            out.push((current_event.clone(), parsed));
        }
    }
    out
}

fn find_sse_event<'a>(events: &'a [(String, Value)], name: &str) -> &'a Value {
    events.iter().find(|(ev, _)| ev == name).map_or_else(
        || panic!("missing SSE event `{name}` in {events:?}"),
        |(_, val)| val,
    )
}

fn collect_delta_text(events: &[(String, Value)], delta_type: &str, field: &str) -> String {
    events
        .iter()
        .filter(|(ev, val)| {
            ev == "content_block_delta" && val["delta"]["type"].as_str() == Some(delta_type)
        })
        .filter_map(|(_, val)| val["delta"][field].as_str())
        .collect::<Vec<_>>()
        .join("")
}

fn assert_think_budget(mode: &ResponseFormatMode, expected_budget: usize, expect_lark: bool) {
    let ResponseFormatMode::AfterThink { fence, format } = mode else {
        panic!("expected AfterThink, got {mode:?}");
    };
    assert_eq!(fence.budget_tokens, Some(expected_budget));
    assert_eq!(
        matches!(format.as_ref(), ResponseFormatMode::LarkGrammar(_)),
        expect_lark
    );
}

fn assert_lark_contains(mode: &ResponseFormatMode, needle: &str) {
    let ResponseFormatMode::LarkGrammar(grammar) = mode.inner_format() else {
        panic!("expected LarkGrammar, got {mode:?}");
    };
    assert!(
        grammar.contains(needle),
        "expected `{needle}` in grammar:\n{grammar}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn anthropic_non_streaming_thinking_budget_and_sampling_params() {
    let tok = qwen_tokenizer();
    let reply = "<think>step by step</think>The answer is 42.";
    let engine = StubEngine::text(Arc::clone(&tok), "mock-claude", reply)
        .text_opts(Some(302), 2)
        .build();
    let srv =
        LoadedTestServer::start("mock-claude", engine.clone(), tok, SessionConfig::default()).await;

    let body = json!({
        "model": "mock-claude",
        "max_tokens": 64,
        "system": [{"type": "text", "text": "Be concise."}],
        "thinking": {"type": "enabled", "budget_tokens": 16},
        "temperature": 0.4,
        "top_p": 0.9,
        "top_k": 32,
        "min_p": 0.05,
        "messages": [{"role": "user", "content": "What is 6 * 7?"}]
    })
    .to_string();
    let resp = http_tcp(srv.addr, "POST", "/v1/messages", Some(&body)).await;
    assert_eq!(resp.status, 200);
    let j = resp.ok_json();
    assert!(j["id"].as_str().unwrap().starts_with("msg-"));
    assert_eq!(j["type"], "message");
    assert_eq!(j["role"], "assistant");
    assert_eq!(j["model"], "mock-claude");
    assert_eq!(j["stop_reason"], "end_turn");
    assert_eq!(j["content"][0]["type"], "thinking");
    assert_eq!(j["content"][0]["thinking"], "step by step");
    assert_eq!(j["content"][1]["type"], "text");
    assert_eq!(j["content"][1]["text"], "The answer is 42.");
    assert!(j["usage"]["input_tokens"].as_u64().unwrap() > 0);
    assert!(j["usage"]["output_tokens"].as_u64().unwrap() > 0);

    let reqs = engine.requests();
    assert_eq!(reqs.len(), 1);
    assert!((reqs[0].sampling.min_p - 0.05).abs() < 1e-6);
    assert_eq!(reqs[0].sampling.top_k, 32);
    assert_think_budget(&reqs[0].sampling.response_format, 16, false);
    srv.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn anthropic_streaming_sse_emits_thinking_text_and_tool_use_blocks() {
    let tok = qwen_tokenizer();
    let reply = "<think>check city</think>Calling tool.<tool_call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Paris\"}}</tool_call>";
    let engine = StubEngine::text(Arc::clone(&tok), "mock-claude", reply)
        .text_opts(Some(302), 3)
        .build();
    let srv = LoadedTestServer::start("mock-claude", engine, tok, SessionConfig::default()).await;

    let body = json!({
        "model": "mock-claude",
        "max_tokens": 128,
        "stream": true,
        "thinking": {"type": "enabled", "budget_tokens": 24},
        "tools": [{
            "name": "get_weather",
            "description": "Lookup city weather",
            "input_schema": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"]
            }
        }],
        "messages": [{"role": "user", "content": "Weather in Paris?"}]
    })
    .to_string();
    let resp = http_tcp(srv.addr, "POST", "/v1/messages", Some(&body)).await;
    assert_eq!(resp.status, 200);
    let events = parse_named_sse(&resp.body);
    let start = find_sse_event(&events, "message_start");
    assert_eq!(start["message"]["role"], "assistant");
    assert_eq!(
        collect_delta_text(&events, "thinking_delta", "thinking"),
        "check city"
    );
    assert_eq!(
        collect_delta_text(&events, "text_delta", "text"),
        "Calling tool."
    );
    let partial_json = collect_delta_text(&events, "input_json_delta", "partial_json");
    let parsed_args: Value = serde_json::from_str(&partial_json).expect("valid tool input json");
    assert_eq!(parsed_args["city"], "Paris");

    let msg_delta = find_sse_event(&events, "message_delta");
    assert_eq!(msg_delta["delta"]["stop_reason"], "tool_use");
    assert!(msg_delta["usage"]["output_tokens"].as_u64().unwrap() > 0);
    assert_eq!(
        find_sse_event(&events, "message_stop")["type"],
        "message_stop"
    );
    srv.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn anthropic_tool_use_round_trip_and_tool_choice_grammar_enforcement() {
    let tok = qwen_tokenizer();
    let reply =
        "<tool_call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Tokyo\"}}</tool_call>";
    let engine = StubEngine::text(Arc::clone(&tok), "mock-claude", reply)
        .text_opts(Some(302), 4)
        .build();
    let srv =
        LoadedTestServer::start("mock-claude", engine.clone(), tok, SessionConfig::default()).await;

    let tools = json!([{
        "name": "get_weather",
        "description": "Get weather",
        "input_schema": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"]
        }
    }]);

    // Turn 1: explicit named tool_choice -> constrained LarkGrammar + parsed tool_use block.
    let turn1 = json!({
        "model": "mock-claude",
        "max_tokens": 128,
        "tools": tools,
        "tool_choice": {"type": "tool", "name": "get_weather"},
        "messages": [{"role": "user", "content": "Weather in Tokyo?"}]
    })
    .to_string();
    let r1 = http_tcp(srv.addr, "POST", "/v1/messages", Some(&turn1)).await;
    assert_eq!(r1.status, 200);
    let j1 = r1.ok_json();
    assert_eq!(j1["stop_reason"], "tool_use");
    assert_eq!(j1["content"][0]["type"], "tool_use");
    assert_eq!(j1["content"][0]["name"], "get_weather");
    assert_eq!(j1["content"][0]["input"]["city"], "Tokyo");
    let call_id = j1["content"][0]["id"].as_str().unwrap().to_owned();

    // Turn 2: feed assistant [thinking, tool_use] + user [tool_result, text] + tool_choice: any.
    let turn2 = json!({
        "model": "mock-claude",
        "max_tokens": 64,
        "system": "Answer in English.",
        "tools": tools,
        "tool_choice": {"type": "any"},
        "messages": [
            {"role": "user", "content": "Weather in Tokyo?"},
            {"role": "assistant", "content": [
                {"type": "thinking", "thinking": "need lookup"},
                {"type": "tool_use", "id": call_id, "name": "get_weather", "input": {"city": "Tokyo"}}
            ]},
            {"role": "user", "content": [
                {"type": "tool_result", "tool_use_id": call_id, "content": [{"type": "text", "text": "22C sunny"}]},
                {"type": "text", "text": "Double check."}
            ]}
        ]
    })
    .to_string();
    let r2 = http_tcp(srv.addr, "POST", "/v1/messages", Some(&turn2)).await;
    assert_eq!(r2.status, 200);

    let reqs = engine.requests();
    assert_eq!(reqs.len(), 2);
    assert_lark_contains(&reqs[0].sampling.response_format, "get_weather");
    assert_lark_contains(&reqs[1].sampling.response_format, "get_weather");
    srv.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn auth_middleware_accepts_x_api_key_and_bearer_for_anthropic_and_openai() {
    let tok = qwen_tokenizer();
    let engine = StubEngine::text(Arc::clone(&tok), "mock-auth", "ok")
        .text_opts(Some(302), 2)
        .build();
    let srv = LoadedTestServer::start_with_api_key(
        "mock-auth",
        engine,
        tok,
        SessionConfig::default(),
        Some("secret-agent-key"),
    )
    .await;

    let msg_body =
        r#"{"model":"mock-auth","max_tokens":16,"messages":[{"role":"user","content":"hi"}]}"#;
    let chat_body = r#"{"model":"mock-auth","messages":[{"role":"user","content":"hi"}]}"#;

    let unauth = http_tcp(srv.addr, "POST", "/v1/messages", Some(msg_body)).await;
    assert_eq!(unauth.status, 401);
    let err_json: Value = serde_json::from_str(&unauth.body).expect("anthropic 401 json");
    assert_eq!(err_json["type"], "error");
    assert_eq!(err_json["error"]["type"], "authentication_error");

    let wrong = http_tcp_with_headers(
        srv.addr,
        "POST",
        "/v1/messages",
        Some(msg_body),
        &[("x-api-key", "wrong-key")],
    )
    .await;
    assert_eq!(wrong.status, 401);

    let via_x_key = http_tcp_with_headers(
        srv.addr,
        "POST",
        "/v1/messages",
        Some(msg_body),
        &[("x-api-key", "secret-agent-key")],
    )
    .await;
    assert_eq!(via_x_key.status, 200);

    let via_bearer = http_tcp_with_headers(
        srv.addr,
        "POST",
        "/v1/messages",
        Some(msg_body),
        &[("Authorization", "Bearer secret-agent-key")],
    )
    .await;
    assert_eq!(via_bearer.status, 200);

    let openai_via_x_key = http_tcp_with_headers(
        srv.addr,
        "POST",
        "/v1/chat/completions",
        Some(chat_body),
        &[("x-api-key", "secret-agent-key")],
    )
    .await;
    assert_eq!(openai_via_x_key.status, 200);
    srv.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn anthropic_stop_sequences_validation_and_openai_agent_params_e2e() {
    let tok = qwen_tokenizer();
    let engine = StubEngine::text(Arc::clone(&tok), "mock-stop", "Hello STOP trailing")
        .text_opts(Some(302), 2)
        .build();
    let srv =
        LoadedTestServer::start("mock-stop", engine.clone(), tok, SessionConfig::default()).await;

    let stopped = http_tcp(
        srv.addr,
        "POST",
        "/v1/messages",
        Some(r#"{"model":"mock-stop","max_tokens":32,"stop_sequences":["STOP"],"messages":[{"role":"user","content":"say hi"}]}"#),
    )
    .await;
    assert_eq!(stopped.status, 200);
    let sj = stopped.ok_json();
    assert_eq!(sj["stop_reason"], "stop_sequence");
    assert_eq!(sj["content"][0]["text"], "Hello ");

    let bad_budget = http_tcp(
        srv.addr,
        "POST",
        "/v1/messages",
        Some(r#"{"model":"mock-stop","max_tokens":32,"thinking":{"type":"enabled"},"messages":[{"role":"user","content":"hi"}]}"#),
    )
    .await;
    assert_eq!(bad_budget.status, 400);
    let bj: Value = serde_json::from_str(&bad_budget.body).expect("400 json");
    assert_eq!(bj["type"], "error");
    assert_eq!(bj["error"]["type"], "invalid_request_error");

    let bad_tc = http_tcp(
        srv.addr,
        "POST",
        "/v1/messages",
        Some(r#"{"model":"mock-stop","max_tokens":32,"tool_choice":{"type":"any"},"messages":[{"role":"user","content":"hi"}]}"#),
    )
    .await;
    assert_eq!(bad_tc.status, 400);

    // OpenAI /v1/chat/completions wires min_p, logit_bias, reasoning_effort, and tool_choice.
    let oai = http_tcp(
        srv.addr,
        "POST",
        "/v1/chat/completions",
        Some(r#"{"model":"mock-stop","max_tokens":64,"min_p":0.1,"logit_bias":{"65":2.5},"reasoning_effort":"low","tools":[{"type":"function","function":{"name":"ping","parameters":{"type":"object"}}}],"tool_choice":"required","messages":[{"role":"user","content":"ping"}]}"#),
    )
    .await;
    assert_eq!(oai.status, 200);
    let reqs = engine.requests();
    let last = reqs.last().expect("recorded openai req");
    assert!((last.sampling.min_p - 0.1).abs() < 1e-6);
    assert_eq!(last.sampling.logit_bias.get(&65), Some(&2.5));
    assert_think_budget(&last.sampling.response_format, 62, true);
    srv.shutdown().await;
}
