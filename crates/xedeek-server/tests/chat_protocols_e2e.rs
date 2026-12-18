//! Parameterized HTTP + SSE E2E verification for Harmony (`gpt-oss`) and Inkling chat protocols.

mod common;

use common::stub::LoadedTestServer;
use common::{assert_json_subset, make_test_tokenizer};
use serde_json::{json, Value};

struct ProtocolCase<'a> {
    style: &'a str,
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
    let srv = LoadedTestServer::start_text(case.style, case.model, case.ctx, case.reply).await;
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
    assert_eq!(make_test_tokenizer("inkling").eos_token_id(), 200_006);

    run_protocol_case(ProtocolCase {
        style: "harmony",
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
        style: "harmony",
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
        style: "inkling",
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
