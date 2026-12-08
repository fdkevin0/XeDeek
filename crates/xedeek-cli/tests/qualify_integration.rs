//! Deterministic loopback HTTP integration tests for `xedeek qualify`.

#[path = "common/http.rs"]
mod http;

use std::convert::Infallible;
use std::fmt::Write as _;
use std::fs;
use std::sync::Arc;

use bytes::Bytes;
use clap::Parser;
use http::{json_response, make_client, run_xedeek_args, sse_response, LoopbackHttpServer};
use http_body_util::{BodyExt, Full};
use hyper::{header, Method, Request, Response, StatusCode};
use serde_json::{json, Value};
use tempfile::tempdir;
use xedeek_cli::{
    format_qualify_summary, run_qualify, run_qualify_with_memory_probe, Cli, Command,
    MemoryGatePolicy, ProcMemorySample, PromptPanel, QualifyArgs, QualifyConfig, ResponseMode,
};

#[derive(Clone, Copy)]
enum ServerBehavior {
    HealthyJson,
    HealthySse,
    RequireBearerToken,
    ChatLooping,
    Http500OnChat,
    SseMidStreamError,
}

async fn start_server(behavior: ServerBehavior) -> LoopbackHttpServer {
    LoopbackHttpServer::start(move |req| handle_request(req, behavior)).await
}

fn qualify_cfg(needle_ctx: usize, concurrency: usize) -> QualifyConfig {
    QualifyConfig {
        needle_ctx,
        concurrency,
        memory_policy: MemoryGatePolicy::Skip,
    }
}

fn extract_needle_passkey(doc_text: &str, question_text: &str) -> String {
    let idx = question_text
        .rsplit("AUDIT RECORD #")
        .next()
        .and_then(|s| s.split('?').next())
        .unwrap_or("1");
    let marker = format!("[AUDIT RECORD #{idx} |");
    let Some(pos) = doc_text.find(&marker) else {
        return "MISSING".to_owned();
    };
    doc_text[pos..]
        .split("The exact passkey code is: ")
        .nth(1)
        .and_then(|s| s.split('.').next())
        .unwrap_or("MISSING")
        .to_owned()
}

fn reply_chat(
    stream: bool,
    content: &str,
    reasoning: Option<&str>,
    prompt_tokens: u64,
    completion_tokens: u64,
    cached_tokens: Option<u64>,
) -> Response<Full<Bytes>> {
    let mut usage = json!({
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens
    });
    if let Some(c) = cached_tokens {
        usage["prompt_tokens_details"] = json!({ "cached_tokens": c });
    }
    if stream {
        let mut sse = String::new();
        if let Some(r) = reasoning {
            let _ = write!(
                sse,
                "data: {}\n\n",
                json!({ "choices": [{ "delta": { "reasoning_content": r } }] })
            );
        }
        let chunk =
            json!({ "choices": [{ "delta": { "content": content }, "finish_reason": "stop" }] });
        let _ = write!(
            sse,
            "data: {chunk}\n\ndata: {}\n\ndata: [DONE]\n\n",
            json!({ "choices": [], "usage": usage })
        );
        return sse_response(sse);
    }
    let mut msg = json!({ "role": "assistant", "content": content });
    if let Some(r) = reasoning {
        msg["reasoning_content"] = json!(r);
    }
    json_response(
        StatusCode::OK,
        &json!({
            "choices": [{ "finish_reason": "stop", "message": msg }],
            "usage": usage
        }),
    )
}

async fn handle_request(
    req: Request<hyper::body::Incoming>,
    behavior: ServerBehavior,
) -> Result<Response<Full<Bytes>>, Infallible> {
    if matches!(behavior, ServerBehavior::RequireBearerToken) {
        let auth = req
            .headers()
            .get(header::AUTHORIZATION)
            .and_then(|v| v.to_str().ok());
        if auth != Some("Bearer qualify-secret-token") {
            return Ok(json_response(
                StatusCode::UNAUTHORIZED,
                &json!({ "error": { "message": "missing or invalid bearer token" } }),
            ));
        }
    }

    let (method, path) = (req.method().clone(), req.uri().path().to_owned());
    if method == Method::GET && path == "/v1/models" {
        return Ok(json_response(
            StatusCode::OK,
            &json!({ "object": "list", "data": [{ "id": "qwen4-test" }] }),
        ));
    }
    if method != Method::POST || path != "/v1/chat/completions" {
        return Ok(json_response(
            StatusCode::NOT_FOUND,
            &json!({ "error": { "message": "not found" } }),
        ));
    }
    if matches!(behavior, ServerBehavior::Http500OnChat) {
        return Ok(json_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            &json!({ "error": { "message": "simulated backend crash" } }),
        ));
    }
    if matches!(behavior, ServerBehavior::SseMidStreamError) {
        return Ok(sse_response(
            concat!(
                "data: {\"choices\":[{\"delta\":{\"content\":\"partial \"}}]}\n\n",
                "data: {\"error\":{\"message\":\"simulated GPU page fault\"}}\n\n"
            )
            .to_owned(),
        ));
    }

    let raw_body = req
        .into_body()
        .collect()
        .await
        .expect("read request body")
        .to_bytes();
    let body: Value = serde_json::from_slice(&raw_body).unwrap_or(Value::Null);
    let msgs = body["messages"].as_array().cloned().unwrap_or_default();
    let last_role = msgs.last().and_then(|m| m["role"].as_str()).unwrap_or("");
    let last_text = msgs
        .last()
        .and_then(|m| m["content"].as_str())
        .unwrap_or("");
    let has_tools = body["tools"].as_array().is_some_and(|t| !t.is_empty());
    let enable_thinking = body["chat_template_kwargs"]["enable_thinking"]
        .as_bool()
        .unwrap_or(false);
    let stream =
        matches!(behavior, ServerBehavior::HealthySse) || body["stream"].as_bool().unwrap_or(false);

    if has_tools && last_role == "user" {
        if stream {
            return Ok(sse_response(concat!(
                "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"type\":\"function\",\"function\":{\"name\":\"get_vault_passcode\",\"arguments\":\"{\\\"vault_id\\\":\"}}]}}]}\n\n",
                "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"\\\"ARC-770-VAULT\\\"}\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\n",
                "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":20,\"completion_tokens\":12}}\n\n",
                "data: [DONE]\n\n"
            ).to_owned()));
        }
        return Ok(json_response(
            StatusCode::OK,
            &json!({
                "choices": [{
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant", "content": "",
                        "tool_calls": [{ "id": "call_1", "type": "function",
                            "function": { "name": "get_vault_passcode", "arguments": "{\"vault_id\":\"ARC-770-VAULT\"}" } }]
                    }
                }],
                "usage": { "prompt_tokens": 20, "completion_tokens": 12 }
            }),
        ));
    }

    if last_role == "tool" {
        return Ok(reply_chat(
            stream,
            "Passcode: VLT-9482-XMX",
            None,
            40,
            6,
            None,
        ));
    }
    if enable_thinking {
        return Ok(reply_chat(
            stream,
            "955",
            Some("37*29=1073; 1073-118=955"),
            30,
            20,
            None,
        ));
    }
    if last_text.contains("AUDIT RECORD #") {
        let doc_text = msgs
            .get(1)
            .and_then(|m| m["content"].as_str())
            .unwrap_or(last_text);
        let code = extract_needle_passkey(doc_text, last_text);
        let cached = if msgs.len() > 2 { 128 } else { 0 };
        return Ok(reply_chat(stream, &code, None, 256, 4, Some(cached)));
    }
    let chat_content = if matches!(behavior, ServerBehavior::ChatLooping) {
        ["repeat this eight word loop phrase right now"; 12].join(" ")
    } else {
        "Decode is memory-bandwidth bound; prefill is compute bound.".to_owned()
    };
    Ok(reply_chat(stream, &chat_content, None, 24, 11, None))
}

#[test]
fn cli_parses_qualify_flags_and_aliases() {
    let cli = Cli::try_parse_from([
        "xedeek",
        "--json",
        "qualify",
        "--url",
        "http://127.0.0.1:18080",
        "--model",
        "qwen4-test",
        "--needle-ctx",
        "4096",
        "--pid",
        "4242",
        "--memory-cap-gib",
        "16.5",
        "--skip-vram-gate",
        "--timeout",
        "30",
        "--api-key",
        "secret-key",
        "--json-out",
        "/tmp/qualify.json",
        "--concurrency",
        "4",
        "--stream",
    ])
    .expect("parse qualify flags");

    assert!(cli.json);
    assert!(matches!(
        cli.command,
        Command::Qualify(QualifyArgs {
            ref base_url,
            ref model,
            needle_ctx: 4096,
            server_pid: Some(4242),
            skip_vram_gate: true,
            concurrency: 4,
            stream: true,
            ..
        }) if base_url == "http://127.0.0.1:18080" && model == "qwen4-test"
    ));

    let compat = Cli::try_parse_from([
        "xedeek",
        "qualify",
        "--base-url",
        "http://127.0.0.1:8080/v1",
        "--model",
        "qwen4-test",
        "--server-pid",
        "99",
    ])
    .expect("parse qualify CLI flags and aliases");
    assert!(matches!(
        compat.command,
        Command::Qualify(QualifyArgs {
            server_pid: Some(99),
            needle_ctx: 16_384,
            concurrency: 1,
            stream: false,
            skip_vram_gate: false,
            ..
        })
    ));
}

#[tokio::test]
async fn all_five_gates_pass_json_and_concurrent_modes() {
    let server = start_server(ServerBehavior::HealthyJson).await;
    let panel = PromptPanel::embedded().expect("load embedded prompts");
    let client = make_client(&server.base_url(), "qwen4-test", None, ResponseMode::Json);

    let report = run_qualify(&client, &panel, &qualify_cfg(1024, 1)).await;
    assert!(report.ok);
    assert_eq!(report.flags, Vec::<String>::new());
    assert_eq!(report.schema_version, 2);
    assert!(report.base_url.ends_with("/v1"));
    assert!(report.gates.load.passed);
    assert!(report.gates.chat.passed);
    assert!(report.gates.reasoning.passed);
    assert!(report.gates.tools.passed);
    assert!(report.gates.needle.passed);
    assert_eq!(report.gates.needle.turn2_cached_tokens, Some(128));
    assert!(report.memory.is_none());

    let serialized = serde_json::to_value(&report).expect("serialize report");
    assert_eq!(serialized["schema_version"], json!(2));
    assert_eq!(serialized["ok"], json!(true));
    assert_eq!(serialized["gates"]["load"]["passed"], json!(true));
    assert_eq!(serialized["gates"]["chat"]["passed"], json!(true));
    assert_eq!(serialized["gates"]["reasoning"]["passed"], json!(true));
    assert_eq!(serialized["gates"]["tools"]["passed"], json!(true));
    assert_eq!(serialized["gates"]["needle"]["passed"], json!(true));
    assert!(serialized.get("memory").is_none());

    let concurrent_report = run_qualify(&client, &panel, &qualify_cfg(1024, 4)).await;
    assert!(concurrent_report.ok);
    assert_eq!(concurrent_report.flags, Vec::<String>::new());

    let summary = format_qualify_summary(&report);
    assert!(summary.contains("XeDeek Qualification: PASS"));
    assert!(summary.contains("needle"));
}

#[tokio::test]
async fn all_five_gates_pass_in_sse_streaming_mode() {
    let server = start_server(ServerBehavior::HealthySse).await;
    let panel = PromptPanel::embedded().expect("load embedded prompts");
    let client = make_client(&server.base_url(), "qwen4-test", None, ResponseMode::Stream);

    let report = run_qualify(&client, &panel, &qualify_cfg(1024, 1)).await;
    assert!(report.ok);
    assert_eq!(report.flags, Vec::<String>::new());
    assert!(report.gates.load.passed);
    assert!(report.gates.chat.passed);
    assert!(report.gates.reasoning.passed);
    assert!(report.gates.tools.passed);
    assert!(report.gates.needle.passed);
}

#[tokio::test]
async fn chat_gate_fails_on_degenerate_repetition() {
    let server = start_server(ServerBehavior::ChatLooping).await;
    let panel = PromptPanel::embedded().expect("load embedded prompts");
    let client = make_client(&server.base_url(), "qwen4-test", None, ResponseMode::Json);

    let report = run_qualify(&client, &panel, &qualify_cfg(1024, 1)).await;
    assert!(!report.ok);
    assert_eq!(report.flags, vec!["FAIL_CHAT"]);
    assert!(!report.gates.chat.passed);
    assert_eq!(report.gates.chat.looping, Some(true));
    assert!(report.gates.load.passed);
    assert!(report.gates.reasoning.passed);
    assert!(report.gates.tools.passed);
    assert!(report.gates.needle.passed);
}

#[tokio::test]
async fn http_500_and_sse_stream_errors_surface_cleanly() {
    let panel = PromptPanel::embedded().expect("load embedded prompts");

    let http_err_srv = start_server(ServerBehavior::Http500OnChat).await;
    let http_client = make_client(
        &http_err_srv.base_url(),
        "qwen4-test",
        None,
        ResponseMode::Json,
    );
    let http_report = run_qualify(&http_client, &panel, &qualify_cfg(1024, 1)).await;
    assert!(!http_report.ok);
    assert!(http_report.gates.load.passed);
    assert!(!http_report.gates.chat.passed);
    assert!(http_report
        .gates
        .chat
        .error
        .as_deref()
        .is_some_and(|e| e.contains("HTTP 500")));
    assert_eq!(
        http_report.flags,
        vec!["FAIL_CHAT", "FAIL_REASONING", "FAIL_TOOLS", "FAIL_NEEDLE"]
    );

    let sse_err_srv = start_server(ServerBehavior::SseMidStreamError).await;
    let sse_client = make_client(
        &sse_err_srv.base_url(),
        "qwen4-test",
        None,
        ResponseMode::Stream,
    );
    let sse_report = run_qualify(&sse_client, &panel, &qualify_cfg(1024, 1)).await;
    assert!(!sse_report.ok);
    assert!(sse_report.gates.load.passed);
    assert!(!sse_report.gates.chat.passed);
    assert!(sse_report
        .gates
        .chat
        .error
        .as_deref()
        .is_some_and(|e| e.contains("simulated GPU page fault")));
}

#[tokio::test]
async fn vram_gate_probe_pass_fail_and_skip_policy() {
    let server = start_server(ServerBehavior::HealthyJson).await;
    let panel = PromptPanel::embedded().expect("load embedded prompts");
    let client = make_client(&server.base_url(), "qwen4-test", None, ResponseMode::Json);

    let gib = 1024 * 1024 * 1024u64;
    let probe = Arc::new(move || ProcMemorySample {
        drm_resident_bytes: 12 * gib,
        drm_vram_resident_bytes: 12 * gib,
        drm_gtt_resident_bytes: 0,
        drm_system_resident_bytes: 0,
        rss_bytes: 2 * gib,
        total_bytes: 14 * gib,
    });

    let under_cap =
        run_qualify_with_memory_probe(&client, &panel, 1024, 1, 7777, Some(16.0), probe.clone())
            .await;
    assert!(under_cap.ok);
    assert_eq!(under_cap.flags, Vec::<String>::new());
    assert_eq!(under_cap.peak_drm_vram_gib, Some(12.0));
    assert_eq!(under_cap.peak_rss_gib, Some(2.0));
    assert_eq!(
        under_cap.memory.as_ref().map(|m| m.cap_exceeded),
        Some(false)
    );

    let over_cap =
        run_qualify_with_memory_probe(&client, &panel, 1024, 1, 7777, Some(10.0), probe).await;
    assert!(!over_cap.ok);
    assert_eq!(over_cap.flags, vec!["MEMORY_CAP_EXCEEDED"]);
    assert_eq!(over_cap.memory.as_ref().map(|m| m.cap_exceeded), Some(true));

    let monitor = QualifyConfig::monitor_pid(7777, Some(10.0));
    assert!(matches!(
        monitor,
        MemoryGatePolicy::Monitor {
            pid: 7777,
            cap_gib: Some(cap),
            ..
        } if (cap - 10.0).abs() < 1e-6
    ));
}

#[tokio::test]
async fn bearer_auth_custom_prompts_file_and_load_gate_mismatch() {
    let server = start_server(ServerBehavior::RequireBearerToken).await;
    let tmp = tempdir().expect("create tempdir");
    let custom_prompts_path = tmp.path().join("custom_prompts.json");
    fs::write(
        &custom_prompts_path,
        xedeek_cli::qualify::EMBEDDED_PROMPTS_JSON,
    )
    .expect("write custom prompts file");
    let panel = PromptPanel::load(Some(&custom_prompts_path)).expect("load custom prompts");
    let cfg = qualify_cfg(1024, 1);

    let authed_client = make_client(
        &server.base_url(),
        "qwen4-test",
        Some("qualify-secret-token"),
        ResponseMode::Json,
    );
    assert!(run_qualify(&authed_client, &panel, &cfg).await.ok);

    let wrong_model_client = make_client(
        &server.base_url(),
        "nonexistent-model",
        Some("qualify-secret-token"),
        ResponseMode::Json,
    );
    let wrong_model_report = run_qualify(&wrong_model_client, &panel, &cfg).await;
    assert!(!wrong_model_report.ok);
    assert_eq!(wrong_model_report.flags, vec!["FAIL_LOAD"]);
    assert!(!wrong_model_report.gates.load.passed);

    let unauthed_client = make_client(&server.base_url(), "qwen4-test", None, ResponseMode::Json);
    let unauthed_report = run_qualify(&unauthed_client, &panel, &cfg).await;
    assert!(!unauthed_report.ok);
    assert!(unauthed_report
        .gates
        .load
        .error
        .as_deref()
        .is_some_and(|e| e.contains("HTTP 401")));
}

#[tokio::test]
async fn xedeek_qualify_binary_emits_json_file_summary_and_exit_codes() {
    let tmp = tempdir().expect("create tempdir");

    let ok_srv = start_server(ServerBehavior::HealthyJson).await;
    let json_out = tmp.path().join("nested").join("qualify_ok.json");
    let ok_output = run_xedeek_args(vec![
        "qualify".into(),
        "--url".into(),
        ok_srv.base_url(),
        "--model".into(),
        "qwen4-test".into(),
        "--needle-ctx".into(),
        "1024".into(),
        "--json-out".into(),
        json_out.to_string_lossy().into_owned(),
    ])
    .await;
    assert!(
        ok_output.status.success(),
        "expected exit 0, stderr={}",
        String::from_utf8_lossy(&ok_output.stderr)
    );
    assert!(String::from_utf8(ok_output.stdout)
        .expect("utf8 stdout")
        .contains("XeDeek Qualification: PASS"));

    let saved: Value = serde_json::from_str(&fs::read_to_string(&json_out).expect("read json_out"))
        .expect("parse json_out");
    assert_eq!(saved["schema_version"], json!(2));
    assert_eq!(saved["ok"], json!(true));
    assert_eq!(saved["flags"], json!([]));

    let fail_srv = start_server(ServerBehavior::ChatLooping).await;
    let fail_output = run_xedeek_args(vec![
        "--json".into(),
        "qualify".into(),
        "--base-url".into(),
        fail_srv.base_url(),
        "--model".into(),
        "qwen4-test".into(),
        "--needle-ctx".into(),
        "1024".into(),
    ])
    .await;
    assert_eq!(fail_output.status.code(), Some(1));
    let fail_json: Value =
        serde_json::from_slice(&fail_output.stdout).expect("stdout must remain pure JSON");
    assert_eq!(fail_json["ok"], json!(false));
    assert_eq!(fail_json["flags"], json!(["FAIL_CHAT"]));
}
