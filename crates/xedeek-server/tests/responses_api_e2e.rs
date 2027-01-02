//! End-to-end offline HTTP & SSE contract tests for OpenAI `POST /v1/responses`:
//! non-streaming text/reasoning, streaming SSE lifecycle with monotonic `sequence_number`,
//! tool calling (`function_call` / `function_call_output` + `llguidance` grammar),
//! structured outputs (`text.format.type = "json_schema"`), 400 validation, and `XEDEEK_API_KEY` auth.

mod common;

use std::sync::Arc;

use serde_json::{json, Value};
use xedeek_runtime::sampler::ResponseFormatMode;
use xedeek_server::SessionConfig;

use common::stub::{LoadedTestServer, StubEngine};
use common::{http_tcp, http_tcp_with_headers, qwen_tokenizer};

struct ResponsesSseTrace {
    events: Vec<(String, Value)>,
}

impl ResponsesSseTrace {
    fn parse(raw: &str) -> Self {
        let mut events = Vec::new();
        let mut event_name = String::new();
        for line in raw.lines() {
            if let Some(ev) = line.strip_prefix("event:") {
                ev.trim().clone_into(&mut event_name);
            } else if let Some(data) = line.strip_prefix("data:") {
                let payload: Value =
                    serde_json::from_str(data.trim()).expect("valid Responses SSE JSON");
                assert_eq!(
                    payload["type"].as_str(),
                    Some(event_name.as_str()),
                    "SSE event header and JSON type must match"
                );
                events.push((event_name.clone(), payload));
            }
        }
        assert!(
            !events.is_empty(),
            "expected non-empty Responses SSE stream"
        );
        for (expected_seq, (_, payload)) in events.iter().enumerate() {
            assert_eq!(
                payload["sequence_number"].as_u64(),
                Some(expected_seq as u64),
                "expected monotonic sequence_number {expected_seq}, got {payload}"
            );
        }
        Self { events }
    }

    fn event_names(&self) -> Vec<&str> {
        self.events.iter().map(|(ev, _)| ev.as_str()).collect()
    }

    fn first(&self, name: &str) -> &Value {
        self.events
            .iter()
            .find(|(ev, _)| ev == name)
            .map_or_else(|| panic!("missing SSE event `{name}`"), |(_, v)| v)
    }

    fn concat_deltas(&self, event_name: &str) -> String {
        self.events
            .iter()
            .filter(|(ev, _)| ev == event_name)
            .filter_map(|(_, v)| v["delta"].as_str())
            .collect::<Vec<_>>()
            .join("")
    }
}

fn assert_subsequence(haystack: &[&str], needle: &[&str]) {
    let mut pos = 0usize;
    for &wanted in needle {
        let found = haystack[pos..].iter().position(|&ev| ev == wanted);
        let rel = found.unwrap_or_else(|| {
            panic!("missing ordered SSE event `{wanted}` after index {pos} in {haystack:?}")
        });
        pos += rel + 1;
    }
}

fn assert_json_schema_mode(mode: &ResponseFormatMode, expected_prop: &str) {
    let ResponseFormatMode::JsonSchema(schema) = mode.inner_format() else {
        panic!("expected JsonSchema response format, got {mode:?}");
    };
    assert!(
        schema["properties"].get(expected_prop).is_some(),
        "expected property `{expected_prop}` in schema {schema}"
    );
}

fn assert_tool_lark_grammar(mode: &ResponseFormatMode, tool_name: &str) {
    let ResponseFormatMode::LarkGrammar(grammar) = mode.inner_format() else {
        panic!("expected LarkGrammar for tool_choice, got {mode:?}");
    };
    assert!(
        grammar.contains(tool_name),
        "expected `{tool_name}` in grammar:\n{grammar}"
    );
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn responses_non_streaming_text_instructions_reasoning_and_usage() {
    let tok = qwen_tokenizer();
    let reply = "<think>compute product</think>The answer is 42.";
    let engine = StubEngine::text(Arc::clone(&tok), "mock-resp", reply)
        .text_opts(Some(302), 2)
        .build();
    let srv =
        LoadedTestServer::start("mock-resp", engine.clone(), tok, SessionConfig::default()).await;

    let body = json!({
        "model": "mock-resp",
        "instructions": "Be concise.",
        "input": "What is 6 * 7?",
        "max_output_tokens": 64,
        "temperature": 0.2,
        "top_p": 0.9,
        "reasoning": {"effort": "low", "summary": "concise"},
        "metadata": {"session": "s15"}
    })
    .to_string();
    let resp = http_tcp(srv.addr, "POST", "/v1/responses", Some(&body)).await;
    assert_eq!(resp.status, 200);
    let j = resp.ok_json();
    assert!(j["id"].as_str().unwrap().starts_with("resp_"));
    assert_eq!(j["object"], "response");
    assert_eq!(j["status"], "completed");
    assert_eq!(j["model"], "mock-resp");
    assert_eq!(j["instructions"], "Be concise.");
    assert_eq!(j["max_output_tokens"], 64);
    assert_eq!(j["metadata"]["session"], "s15");
    assert!(j["error"].is_null() && j["incomplete_details"].is_null());
    assert_eq!(j["output_text"], "The answer is 42.");
    assert_eq!(j["output"][0]["type"], "reasoning");
    assert_eq!(j["output"][0]["summary"][0]["text"], "compute product");
    assert_eq!(j["output"][1]["type"], "message");
    assert_eq!(j["output"][1]["role"], "assistant");
    assert_eq!(j["output"][1]["content"][0]["type"], "output_text");
    assert_eq!(j["output"][1]["content"][0]["text"], "The answer is 42.");
    let in_toks = j["usage"]["input_tokens"].as_u64().unwrap();
    let out_toks = j["usage"]["output_tokens"].as_u64().unwrap();
    assert!(in_toks > 0 && out_toks > 0);
    assert_eq!(j["usage"]["total_tokens"], in_toks + out_toks);

    let reqs = engine.requests();
    assert_eq!(reqs.len(), 1);
    assert_eq!(reqs[0].max_tokens, 64);
    srv.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn responses_streaming_sse_emits_monotonic_lifecycle_events() {
    let tok = qwen_tokenizer();
    let reply = "Hello from XeDeek Responses!";
    let engine = StubEngine::text(Arc::clone(&tok), "mock-stream", reply)
        .text_opts(Some(302), 3)
        .build();
    let srv = LoadedTestServer::start("mock-stream", engine, tok, SessionConfig::default()).await;

    let body = json!({
        "model": "mock-stream",
        "input": "Say hello.",
        "stream": true
    })
    .to_string();
    let resp = http_tcp(srv.addr, "POST", "/v1/responses", Some(&body)).await;
    assert_eq!(resp.status, 200);
    let trace = ResponsesSseTrace::parse(&resp.body);
    let names = trace.event_names();
    assert_subsequence(
        &names,
        &[
            "response.created",
            "response.in_progress",
            "response.output_item.added",
            "response.content_part.added",
            "response.output_text.delta",
            "response.output_text.done",
            "response.content_part.done",
            "response.output_item.done",
            "response.completed",
        ],
    );
    assert_eq!(
        trace.concat_deltas("response.output_text.delta"),
        "Hello from XeDeek Responses!"
    );
    let done = trace.first("response.output_text.done");
    assert_eq!(done["text"], "Hello from XeDeek Responses!");
    let completed = trace.first("response.completed");
    assert_eq!(completed["response"]["status"], "completed");
    assert_eq!(
        completed["response"]["output_text"],
        "Hello from XeDeek Responses!"
    );
    assert!(
        completed["response"]["usage"]["total_tokens"]
            .as_u64()
            .unwrap()
            > 0
    );
    srv.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn responses_tool_calling_sse_and_function_call_output_followup() {
    let tok = qwen_tokenizer();
    let reply =
        "<tool_call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Paris\"}}</tool_call>";
    let engine = StubEngine::text(Arc::clone(&tok), "mock-tools", reply)
        .text_opts(Some(302), 4)
        .build();
    let srv =
        LoadedTestServer::start("mock-tools", engine.clone(), tok, SessionConfig::default()).await;

    let tools = json!([{
        "type": "function",
        "name": "get_weather",
        "description": "Lookup city weather",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"]
        }
    }]);

    // Turn 1 (non-streaming): flat tool def + named tool_choice -> function_call output item.
    let turn1 = json!({
        "model": "mock-tools",
        "input": "Weather in Paris?",
        "tools": tools,
        "tool_choice": {"type": "function", "name": "get_weather"}
    })
    .to_string();
    let r1 = http_tcp(srv.addr, "POST", "/v1/responses", Some(&turn1)).await;
    let j1 = r1.ok_json();
    assert_eq!(j1["status"], "completed");
    assert_eq!(j1["output"][0]["type"], "function_call");
    assert_eq!(j1["output"][0]["name"], "get_weather");
    let call_id = j1["output"][0]["call_id"].as_str().unwrap().to_owned();
    let args: Value = serde_json::from_str(j1["output"][0]["arguments"].as_str().unwrap()).unwrap();
    assert_eq!(args["city"], "Paris");

    // Turn 2 (streaming): verify function_call_arguments.delta & .done SSE events.
    let turn2_sse = json!({
        "model": "mock-tools",
        "stream": true,
        "tools": tools,
        "tool_choice": "required",
        "input": [
            {"role": "user", "content": [{"type": "input_text", "text": "Weather in Paris?"}]},
            {"type": "function_call", "call_id": call_id, "name": "get_weather", "arguments": "{\"city\":\"Paris\"}"},
            {"type": "function_call_output", "call_id": call_id, "output": "19C sunny"}
        ]
    })
    .to_string();
    let r2 = http_tcp(srv.addr, "POST", "/v1/responses", Some(&turn2_sse)).await;
    assert_eq!(r2.status, 200);
    let trace = ResponsesSseTrace::parse(&r2.body);
    assert_subsequence(
        &trace.event_names(),
        &[
            "response.created",
            "response.in_progress",
            "response.output_item.added",
            "response.function_call_arguments.delta",
            "response.function_call_arguments.done",
            "response.output_item.done",
            "response.completed",
        ],
    );
    let delta_args: Value =
        serde_json::from_str(&trace.concat_deltas("response.function_call_arguments.delta"))
            .unwrap();
    assert_eq!(delta_args["city"], "Paris");
    assert_eq!(
        trace.first("response.function_call_arguments.done")["name"],
        "get_weather"
    );

    let reqs = engine.requests();
    assert_eq!(reqs.len(), 2);
    assert_tool_lark_grammar(&reqs[0].sampling.response_format, "get_weather");
    assert_tool_lark_grammar(&reqs[1].sampling.response_format, "get_weather");
    srv.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn responses_structured_output_wires_llguidance_json_schema() {
    let tok = qwen_tokenizer();
    let reply = r#"{"city":"Tokyo","temp_c":22}"#;
    let engine = StubEngine::text(Arc::clone(&tok), "mock-json", reply)
        .text_opts(Some(302), 4)
        .build();
    let srv =
        LoadedTestServer::start("mock-json", engine.clone(), tok, SessionConfig::default()).await;

    let body = json!({
        "model": "mock-json",
        "input": "Return Tokyo weather as JSON.",
        "text": {
            "format": {
                "type": "json_schema",
                "name": "weather_report",
                "strict": true,
                "schema": {
                    "type": "object",
                    "properties": {
                        "city": {"type": "string"},
                        "temp_c": {"type": "integer"}
                    },
                    "required": ["city", "temp_c"],
                    "additionalProperties": false
                }
            }
        }
    })
    .to_string();
    let resp = http_tcp(srv.addr, "POST", "/v1/responses", Some(&body)).await;
    let j = resp.ok_json();
    assert_eq!(j["output_text"], reply);
    let parsed: Value = serde_json::from_str(j["output_text"].as_str().unwrap()).unwrap();
    assert_eq!(parsed["city"], "Tokyo");
    assert_eq!(parsed["temp_c"], 22);

    let reqs = engine.requests();
    assert_eq!(reqs.len(), 1);
    assert_json_schema_mode(&reqs[0].sampling.response_format, "temp_c");
    srv.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn responses_validation_errors_and_api_key_authentication() {
    let tok = qwen_tokenizer();
    let engine = StubEngine::text(Arc::clone(&tok), "mock-auth", "ok")
        .text_opts(Some(302), 2)
        .build();
    let srv = LoadedTestServer::start_with_api_key(
        "mock-auth",
        engine,
        tok,
        SessionConfig::default(),
        Some("resp-secret-key"),
    )
    .await;

    let valid_body = r#"{"model":"mock-auth","input":"ping"}"#;
    let unauth = http_tcp(srv.addr, "POST", "/v1/responses", Some(valid_body)).await;
    assert_eq!(unauth.status, 401);
    assert_eq!(unauth.header("www-authenticate"), Some("Bearer"));
    assert_eq!(unauth.json()["error"]["code"], "invalid_api_key");

    let auth = [("Authorization", "Bearer resp-secret-key")];
    let ok =
        http_tcp_with_headers(srv.addr, "POST", "/v1/responses", Some(valid_body), &auth).await;
    assert_eq!(ok.status, 200);
    assert_eq!(ok.ok_json()["output_text"], "ok");

    let bad_empty = http_tcp_with_headers(
        srv.addr,
        "POST",
        "/v1/responses",
        Some(r#"{"model":"mock-auth","input":""}"#),
        &auth,
    )
    .await;
    assert_eq!(bad_empty.status, 400);
    assert_eq!(bad_empty.json()["error"]["code"], "empty_input");

    let bad_prev = http_tcp_with_headers(
        srv.addr,
        "POST",
        "/v1/responses",
        Some(r#"{"model":"mock-auth","input":"hi","previous_response_id":"resp_old"}"#),
        &auth,
    )
    .await;
    assert_eq!(bad_prev.status, 400);
    assert_eq!(bad_prev.json()["error"]["code"], "unsupported_parameter");
    srv.shutdown().await;
}
