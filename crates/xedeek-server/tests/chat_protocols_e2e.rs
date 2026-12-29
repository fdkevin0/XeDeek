//! Parameterized HTTP + SSE E2E verification for Harmony (`gpt-oss`) and Inkling chat protocols.

mod common;

use common::stub::{LoadedTestServer, StubEngine};
use common::{assert_json_subset, harmony_tokenizer, inkling_tokenizer};
use serde_json::{json, Value};
use std::sync::Arc;
use xedeek_frontend::tokenizer::ModelTokenizer;
use xedeek_server::SessionConfig;

struct ProtocolCase<'a> {
    tokenizer: std::sync::Arc<xedeek_frontend::tokenizer::ModelTokenizer>,
    model: &'a str,
    ctx: usize,
    reply: &'a str,
    req: Value,
    expected_ns: Value,
    expected_reasoning: &'a str,
    expected_content: &'a str,
    expected_finish: &'a str,
    expected_tool: Option<(&'a str, &'a str)>,
}

async fn run_protocol_case(case: ProtocolCase<'_>) {
    let srv = LoadedTestServer::start_text(case.tokenizer, case.model, case.ctx, case.reply).await;
    let mut ns_req = case.req.clone();
    ns_req["stream"] = json!(false);
    assert_json_subset(
        &srv.post_chat(&ns_req.to_string()).await.ok_json(),
        &case.expected_ns,
    );

    let mut sse_req = case.req;
    sse_req["stream"] = json!(true);
    let sse = srv.post_chat_sse(&sse_req.to_string()).await;
    assert!(sse.saw_done);
    let (reasoning, content, tcs, finish) = sse.collect_chat_deltas();
    assert_eq!(
        (reasoning.as_str(), content.as_str(), finish.as_deref()),
        (
            case.expected_reasoning,
            case.expected_content,
            Some(case.expected_finish)
        )
    );
    match case.expected_tool {
        None => assert_eq!(tcs.len(), 0),
        Some((name, args)) => {
            assert_eq!(tcs.len(), 1);
            assert_json_subset(
                &tcs[0],
                &json!({"function": {"name": name, "arguments": args}}),
            );
        }
    }
    srv.shutdown().await;
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn harmony_and_inkling_chat_protocols_http_and_sse() {
    assert_eq!(inkling_tokenizer().generation().primary(), 200_006);

    run_protocol_case(ProtocolCase {
        tokenizer:harmony_tokenizer(),
        model: "gpt-oss-20b",
        ctx: 16_384,
        reply: "<|channel|>analysis<|message|>Plan step.<|end|><|start|>assistant<|channel|>final<|message|>Hello!",
        req: json!({"model": "gpt-oss-20b", "messages": [{"role": "user", "content": "Say hi"}]}),
        expected_ns: json!({"choices": [{"finish_reason": "stop", "message": {"reasoning_content": "Plan step.", "content": "Hello!"}}]}),
        expected_reasoning: "Plan step.",
        expected_content: "Hello!",
        expected_finish: "stop",
        expected_tool: None,
    })
    .await;

    run_protocol_case(ProtocolCase {
        tokenizer:harmony_tokenizer(),
        model: "gpt-oss-20b",
        ctx: 16_384,
        reply: "<|channel|>analysis<|message|>Check weather.<|end|><|start|>assistant to=functions.get_weather<|channel|>commentary <|constrain|>json<|message|>{\"city\":\"Tokyo\"}<|call|>TRAILING",
        req: json!({
            "model": "gpt-oss-20b",
            "messages": [{"role": "user", "content": "Weather in Tokyo?"}],
            "tools": [{"type": "function", "function": {"name": "get_weather", "description": "Get weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}]
        }),
        expected_ns: json!({"choices": [{"finish_reason": "tool_calls", "message": {
            "reasoning_content": "Check weather.",
            "tool_calls": [{"function": {"name": "get_weather", "arguments": "{\"city\":\"Tokyo\"}"}}]
        }}]}),
        expected_reasoning: "Check weather.",
        expected_content: "",
        expected_finish: "tool_calls",
        expected_tool: Some(("get_weather", "{\"city\":\"Tokyo\"}")),
    })
    .await;

    run_protocol_case(ProtocolCase {
        tokenizer:inkling_tokenizer(),
        model: "inkling-2-mini",
        ctx: 4096,
        reply: "<|message_model|><|content_thinking|>step1<|end_message|><|message_model|>lookup_vault<|content_invoke_tool_json|>{\"name\":\"lookup_vault\",\"args\":{\"key\":\"v1\"}}<|end_message|>",
        req: json!({
            "model": "inkling-2-mini",
            "messages": [{"role": "user", "content": "Lookup v1"}],
            "tools": [{"type": "function", "function": {"name": "lookup_vault"}}],
            "chat_template_kwargs": {"enable_thinking": true}
        }),
        expected_ns: json!({"choices": [{"finish_reason": "tool_calls", "message": {
            "reasoning_content": "step1",
            "content": null,
            "tool_calls": [{"function": {"name": "lookup_vault", "arguments": "{\"key\":\"v1\"}"}}]
        }}]}),
        expected_reasoning: "step1",
        expected_content: "",
        expected_finish: "tool_calls",
        expected_tool: Some(("lookup_vault", "{\"key\":\"v1\"}")),
    })
    .await;
}

const SAMPLE: &str =
    "Example <think>plain</think> <tool_call>\n<function=hello>\n</function>\n</tool_call> end.";

async fn check_qwen4_tokens(tok: Arc<ModelTokenizer>) {
    let literal = tok.bpe().encode_ordinary(SAMPLE).unwrap();
    let control = tok.encode_text(SAMPLE).unwrap();
    assert_ne!(literal, control);
    assert_eq!(
        tok.bpe().decode(&literal, false).unwrap(),
        tok.bpe().decode(&control, false).unwrap()
    );
    let eos = tok.generation().primary();
    let mut req = json!({"messages":[{"role":"user","content":"give an example"}],"tools":[{"type":"function","function":{"name":"hello","parameters":{"type":"object","properties":{}}}}],"stop":["STOP_UNSEEN"]});
    let engine = StubEngine::batches(
        "q4",
        vec![literal[..2].to_vec(), literal[2..].to_vec(), vec![eos]],
    )
    .build();
    let server =
        LoadedTestServer::start("q4", engine.clone(), tok.clone(), SessionConfig::default()).await;
    let plain = server.post_chat(&req.to_string()).await.ok_json();
    let choice = &plain["choices"][0];
    assert_eq!(choice["message"]["content"], SAMPLE);
    assert_eq!(choice["finish_reason"], "stop");
    assert!(choice["message"].get("tool_calls").is_none());
    req["stream"] = json!(true);
    let (reasoning, text, calls, finish) = server
        .post_chat_sse(&req.to_string())
        .await
        .collect_chat_deltas();
    assert_eq!(text, SAMPLE);
    assert!(reasoning.is_empty() && calls.is_empty());
    assert_eq!(finish.as_deref(), Some("stop"));
    req["stream"] = json!(false);
    req["messages"][0]["content"] = json!([{"type":"image"}]);
    assert_eq!(server.post_chat(&req.to_string()).await.status, 400);
    assert_eq!(engine.requests().len(), 2);
    server.shutdown().await;

    let batches = control
        .into_iter()
        .chain([eos])
        .map(|id| vec![id])
        .collect();
    let engine = StubEngine::batches("q4", batches).build();
    let server = LoadedTestServer::start("q4", engine, tok, SessionConfig::default()).await;
    req["messages"][0]["content"] = json!("call hello");
    let response = server.post_chat(&req.to_string()).await.ok_json();
    let choice = &response["choices"][0];
    assert_eq!(choice["finish_reason"], "tool_calls");
    assert_eq!(
        choice["message"]["tool_calls"][0]["function"]["name"],
        "hello"
    );
    assert_eq!(choice["message"]["reasoning_content"], "plain");
    req["stream"] = json!(true);
    let (reasoning, _, calls, finish) = server
        .post_chat_sse(&req.to_string())
        .await
        .collect_chat_deltas();
    assert_eq!(finish.as_deref(), Some("tool_calls"));
    assert_eq!(reasoning, "plain");
    assert_eq!(calls[0]["function"]["name"], "hello");
    server.shutdown().await;
}

#[tokio::test]
async fn qwen4_only_control_ids_change_output_channels() {
    check_qwen4_tokens(common::qwen4_tokenizer()).await;
}

fn checkpoint(key: &str) -> Arc<ModelTokenizer> {
    let root = std::path::PathBuf::from(std::env::var_os("XEDEEK_TEST_MODEL_DIR").unwrap());
    Arc::new(ModelTokenizer::from_file(root.join(key).join("tokenizer.json")).unwrap())
}

#[tokio::test]
#[ignore = "requires local tokenizer files"]
async fn qwen4_real_control_ids() {
    check_qwen4_tokens(checkpoint("qwen4-35b-a3b")).await;
}

async fn check_parts(key: &str) {
    let tok = checkpoint(key);
    let engine = StubEngine::batches(key, vec![vec![tok.generation().primary()]]).build();
    let srv =
        LoadedTestServer::start(key, engine.clone(), tok.clone(), SessionConfig::default()).await;
    let req = json!({"messages":[{"role":"user","content":[{"type":"text","text":"alpha_123"},{"type":"text","text":"beta_456"}]}]});
    assert_eq!(srv.post_chat(&req.to_string()).await.status, 200);
    assert_eq!(
        srv.post_chat(r#"{"messages":[{"role":"user","content":"alpha_123beta_456"}]}"#)
            .await
            .status,
        200
    );
    let requests = engine.requests();
    assert_eq!(requests[0].prompt_ids, requests[1].prompt_ids);
    assert!(tok
        .bpe()
        .decode(&requests[0].prompt_ids, false)
        .unwrap()
        .contains("alpha_123beta_456"));
    srv.shutdown().await;
}

#[tokio::test]
#[ignore = "requires local tokenizer files"]
async fn text_templates_receive_all_user_parts() {
    check_parts("qwen3-30b-a3b").await;
    check_parts("qwen3-coder-30b-a3b").await;
    check_parts("meta-llama-3.1-8b").await;
    check_parts("qwen3-8b").await;
}

#[tokio::test]
#[ignore = "requires local tokenizer files"]
async fn qwen3_tool_response_round_trips_without_rewriting_null() {
    let tok = checkpoint("qwen3-8b");
    let mut ids = tok
        .encode_text(
            "<tool_call>\n{\"name\":\"time\",\"arguments\":{\"city\":\"London\"}}\n</tool_call>",
        )
        .unwrap();
    ids.push(tok.generation().primary());
    let engine = StubEngine::batches("q3", vec![ids]).build();
    let srv =
        LoadedTestServer::start("q3", engine.clone(), tok.clone(), SessionConfig::default()).await;
    let mut req = json!({"messages":[{"role":"user","content":"time?"}],"tools":[{"type":"function","function":{"name":"time","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}}]});
    let first = srv.post_chat(&req.to_string()).await.ok_json();
    let msg = &first["choices"][0]["message"];
    assert_eq!(msg.get("content"), Some(&Value::Null));
    req["messages"].as_array_mut().unwrap().extend([
        msg.clone(),
        json!({"role":"tool","tool_call_id":msg["tool_calls"][0]["id"],"content":"noon"}),
    ]);
    assert_eq!(srv.post_chat(&req.to_string()).await.status, 200);
    let prompt = tok
        .bpe()
        .decode(&engine.requests()[1].prompt_ids, false)
        .unwrap();
    assert!(prompt.contains("London") && prompt.contains("noon"));
    srv.shutdown().await;
}
