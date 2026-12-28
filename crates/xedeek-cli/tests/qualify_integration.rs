//! Deterministic loopback HTTP integration tests for `xedeek qualify`.

mod common;

use std::convert::Infallible;
use std::fmt::Write as _;
use std::fs;
use std::sync::Arc;

use bytes::Bytes;
use clap::Parser;
use common::http::{
    check_bearer, json_response, make_client, not_found, read_json_body, sse_response,
    LoopbackHttpServer,
};
use common::{
    assert_contains_all, assert_json_subset, mem_sample, read_json, run_xedeek, run_xedeek_ok,
};
use http_body_util::Full;
use hyper::{Method, Request, Response, StatusCode};
use serde_json::{json, Value};
use tempfile::tempdir;
use xedeek_cli::{
    format_qualify_summary, run_qualify, run_qualify_with_memory_probe, Cli, Command,
    MemoryGatePolicy, PromptPanel, QualifyConfig, QualifyReport, ResponseMode,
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

fn qualify_cfg(
    model: &str,
    mode: ResponseMode,
    needle_ctx: usize,
    concurrency: usize,
) -> QualifyConfig {
    QualifyConfig {
        model: model.to_owned(),
        mode,
        needle_ctx,
        concurrency,
        memory_policy: MemoryGatePolicy::Skip,
    }
}

fn assert_all_gates_passed(report: &QualifyReport) {
    assert!(report.ok && report.flags.is_empty());
    let g = &report.gates;
    assert!(
        g.load.passed && g.chat.passed && g.reasoning.passed && g.tools.passed && g.needle.passed
    );
}

fn extract_needle_passkey(doc: &str, question: &str) -> String {
    let idx = question
        .rsplit("AUDIT RECORD #")
        .next()
        .and_then(|s| s.split('?').next())
        .unwrap_or("1");
    let Some(pos) = doc.find(&format!("[AUDIT RECORD #{idx} |")) else {
        return "MISSING".to_owned();
    };
    doc[pos..]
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
    let mut usage =
        json!({ "prompt_tokens": prompt_tokens, "completion_tokens": completion_tokens });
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
        &json!({ "choices": [{ "finish_reason": "stop", "message": msg }], "usage": usage }),
    )
}

#[expect(
    clippy::too_many_lines,
    reason = "existing long integration test function"
)]
async fn handle_request(
    req: Request<hyper::body::Incoming>,
    behavior: ServerBehavior,
) -> Result<Response<Full<Bytes>>, Infallible> {
    if matches!(behavior, ServerBehavior::RequireBearerToken) {
        if let Some(resp) = check_bearer(&req, "qualify-secret-token") {
            return Ok(resp);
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
        return Ok(not_found());
    }
    if matches!(behavior, ServerBehavior::Http500OnChat) {
        return Ok(json_response(
            StatusCode::INTERNAL_SERVER_ERROR,
            &json!({ "error": { "message": "simulated backend crash" } }),
        ));
    }
    if matches!(behavior, ServerBehavior::SseMidStreamError) {
        return Ok(sse_response(concat!(
            "data: {\"choices\":[{\"delta\":{\"content\":\"partial \"}}]}\n\n",
            "data: {\"error\":{\"message\":\"simulated GPU page fault\"}}\n\n"
        )));
    }

    let body = read_json_body(req).await;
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
            )));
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
        let doc = msgs
            .get(1)
            .and_then(|m| m["content"].as_str())
            .unwrap_or(last_text);
        let code = extract_needle_passkey(doc, last_text);
        let cached = if msgs.len() > 2 { 128 } else { 0 };
        return Ok(reply_chat(stream, &code, None, 256, 4, Some(cached)));
    }
    let content = if matches!(behavior, ServerBehavior::ChatLooping) {
        ["repeat this eight word loop phrase right now"; 12].join(" ")
    } else {
        "Decode is memory-bandwidth bound; prefill is compute bound.".to_owned()
    };
    Ok(reply_chat(stream, &content, None, 24, 11, None))
}

#[test]
fn cli_parses_qualify_flags_and_aliases() {
    let args = "xedeek --json qualify --url http://127.0.0.1:18080 --model qwen4-test --needle-ctx 4096 --pid 4242 --memory-cap-gib 16.5 --skip-vram-gate --timeout 30 --api-key secret-key --json-out /tmp/qualify.json --concurrency 4 --stream";
    let cli = Cli::try_parse_from(args.split_whitespace()).expect("parse qualify flags");
    assert!(cli.json);
    let Command::Qualify(q) = cli.command else {
        panic!("expected Command::Qualify");
    };
    assert_eq!(
        (
            q.target.base_url.as_str(),
            q.target.model.as_str(),
            q.target.server_pid,
            q.target.concurrency,
            q.needle_ctx,
            q.skip_vram_gate,
            q.stream,
        ),
        (
            "http://127.0.0.1:18080",
            "qwen4-test",
            Some(4242),
            4,
            4096,
            true,
            true
        )
    );

    let compat_args =
        "xedeek qualify --base-url http://127.0.0.1:8080/v1 --model qwen4-test --server-pid 99";
    let compat = Cli::try_parse_from(compat_args.split_whitespace()).expect("parse aliases");
    let Command::Qualify(q) = compat.command else {
        panic!("expected Command::Qualify");
    };
    assert_eq!(
        (
            q.target.server_pid,
            q.target.concurrency,
            q.needle_ctx,
            q.stream,
            q.skip_vram_gate
        ),
        (Some(99), 1, 16_384, false, false)
    );
}

#[tokio::test]
async fn all_five_gates_pass_json_and_concurrent_modes() {
    let server = start_server(ServerBehavior::HealthyJson).await;
    let mut panel = PromptPanel::embedded().unwrap();
    panel.needle_config.run_id = Some(42);
    let client = make_client(&server.base_url(), None);

    let report = run_qualify(
        &client,
        &panel,
        &qualify_cfg("qwen4-test", ResponseMode::Json, 1024, 1),
    )
    .await;
    assert_all_gates_passed(&report);
    assert_eq!(
        (
            report.schema_version,
            report.gates.needle.detail_u64("turn2_cached_tokens")
        ),
        (2, Some(128))
    );
    assert!(report.base_url.ends_with("/v1") && report.memory.is_none());

    let s = serde_json::to_value(&report).unwrap();
    assert_json_subset(
        &s,
        &json!({
            "schema_version": 2,
            "ok": true,
            "gates": {
                "load": {"passed": true},
                "chat": {"passed": true},
                "reasoning": {"passed": true, "finish_reason": "stop", "completion_tokens": 20},
                "tools": {"passed": true},
                "needle": {"passed": true, "run_id": "42"}
            }
        }),
    );
    assert!(s.get("memory").is_none());

    assert_all_gates_passed(
        &run_qualify(
            &client,
            &panel,
            &qualify_cfg("qwen4-test", ResponseMode::Json, 1024, 4),
        )
        .await,
    );
    assert_contains_all(
        &format_qualify_summary(&report),
        &["XeDeek Qualification: PASS", "needle"],
    );
}

#[tokio::test]
async fn all_five_gates_pass_in_sse_streaming_mode() {
    let server = start_server(ServerBehavior::HealthySse).await;
    let panel = PromptPanel::embedded().unwrap();
    let client = make_client(&server.base_url(), None);
    assert_all_gates_passed(
        &run_qualify(
            &client,
            &panel,
            &qualify_cfg("qwen4-test", ResponseMode::Stream, 1024, 1),
        )
        .await,
    );
}

#[tokio::test]
async fn chat_gate_fails_on_degenerate_repetition() {
    let server = start_server(ServerBehavior::ChatLooping).await;
    let panel = PromptPanel::embedded().unwrap();
    let client = make_client(&server.base_url(), None);

    let r = run_qualify(
        &client,
        &panel,
        &qualify_cfg("qwen4-test", ResponseMode::Json, 1024, 1),
    )
    .await;
    assert!(!r.ok && !r.gates.chat.passed && r.gates.load.passed && r.gates.reasoning.passed);
    assert!(r.gates.tools.passed && r.gates.needle.passed);
    assert_eq!(r.flags, vec!["FAIL_CHAT"]);
    assert_eq!(r.gates.chat.detail_bool("looping"), Some(true));
}

#[tokio::test]
async fn chat_gate_rejects_only_reasoning_delimiters() {
    let server = LoopbackHttpServer::start(|_| async {
        Ok(reply_chat(
            false,
            "</think>\n\n</think>\n\n</think>",
            None,
            54,
            7,
            None,
        ))
    })
    .await;
    let gate = xedeek_cli::qualify::gate_chat(
        &make_client(&server.base_url(), None),
        "qwen4-test",
        ResponseMode::Json,
        &PromptPanel::embedded().unwrap(),
    )
    .await;
    assert!(!gate.passed && gate.detail_bool("has_answer") == Some(false));
}

#[tokio::test]
async fn http_500_and_sse_stream_errors_surface_cleanly() {
    let panel = PromptPanel::embedded().unwrap();

    let http_srv = start_server(ServerBehavior::Http500OnChat).await;
    let http_c = make_client(&http_srv.base_url(), None);
    let http_rep = run_qualify(
        &http_c,
        &panel,
        &qualify_cfg("qwen4-test", ResponseMode::Json, 1024, 1),
    )
    .await;
    assert!(!http_rep.ok && http_rep.gates.load.passed && !http_rep.gates.chat.passed);
    assert!(http_rep
        .gates
        .chat
        .error
        .as_deref()
        .is_some_and(|e| e.contains("HTTP 500")));
    assert_eq!(
        http_rep.flags,
        vec!["FAIL_CHAT", "FAIL_REASONING", "FAIL_TOOLS", "FAIL_NEEDLE"]
    );

    let sse_srv = start_server(ServerBehavior::SseMidStreamError).await;
    let sse_c = make_client(&sse_srv.base_url(), None);
    let sse_rep = run_qualify(
        &sse_c,
        &panel,
        &qualify_cfg("qwen4-test", ResponseMode::Stream, 1024, 1),
    )
    .await;
    assert!(!sse_rep.ok && sse_rep.gates.load.passed && !sse_rep.gates.chat.passed);
    assert!(sse_rep
        .gates
        .chat
        .error
        .as_deref()
        .is_some_and(|e| e.contains("simulated GPU page fault")));
}

#[tokio::test]
async fn vram_gate_probe_pass_fail_and_skip_policy() {
    let server = start_server(ServerBehavior::HealthyJson).await;
    let panel = PromptPanel::embedded().unwrap();
    let client = make_client(&server.base_url(), None);
    let cfg = qualify_cfg("qwen4-test", ResponseMode::Json, 1024, 1);
    let probe = Arc::new(|| mem_sample(12, 0, 2));

    let under =
        run_qualify_with_memory_probe(&client, &panel, &cfg, 7777, Some(16.0), probe.clone()).await;
    assert!(under.ok && under.flags.is_empty());
    assert_eq!(
        (under.peak_drm_vram_gib, under.peak_rss_gib),
        (Some(12.0), Some(2.0))
    );
    assert_eq!(under.memory.as_ref().map(|m| m.cap_exceeded), Some(false));

    let over = run_qualify_with_memory_probe(&client, &panel, &cfg, 7777, Some(10.0), probe).await;
    assert!(!over.ok && over.flags == vec!["MEMORY_CAP_EXCEEDED"]);
    assert_eq!(over.memory.as_ref().map(|m| m.cap_exceeded), Some(true));

    let MemoryGatePolicy::Monitor {
        pid,
        cap_gib: Some(cap),
        ..
    } = QualifyConfig::monitor_pid(7777, Some(10.0))
    else {
        panic!("expected MemoryGatePolicy::Monitor with cap_gib");
    };
    assert_eq!(pid, 7777);
    assert!((cap - 10.0).abs() < 1e-6);
}

#[tokio::test]
async fn bearer_auth_custom_prompts_file_and_load_gate_mismatch() {
    let server = start_server(ServerBehavior::RequireBearerToken).await;
    let tmp = tempdir().unwrap();
    let custom = tmp.path().join("custom_prompts.json");
    fs::write(&custom, xedeek_cli::qualify::EMBEDDED_PROMPTS_JSON).unwrap();
    let panel = PromptPanel::load(Some(&custom)).unwrap();
    let cfg = qualify_cfg("qwen4-test", ResponseMode::Json, 1024, 1);

    let authed = make_client(&server.base_url(), Some("qualify-secret-token"));
    assert!(run_qualify(&authed, &panel, &cfg).await.ok);

    let wrong_cfg = qualify_cfg("nonexistent-model", ResponseMode::Json, 1024, 1);
    let wrong_rep = run_qualify(&authed, &panel, &wrong_cfg).await;
    assert!(!wrong_rep.ok && !wrong_rep.gates.load.passed && wrong_rep.flags == vec!["FAIL_LOAD"]);

    let unauthed = make_client(&server.base_url(), None);
    let unauthed_rep = run_qualify(&unauthed, &panel, &cfg).await;
    assert!(
        !unauthed_rep.ok
            && unauthed_rep
                .gates
                .load
                .error
                .as_deref()
                .is_some_and(|e| e.contains("HTTP 401"))
    );
}

#[tokio::test]
async fn xedeek_qualify_binary_emits_json_file_summary_and_exit_codes() {
    let tmp = tempdir().unwrap();

    let ok_srv = start_server(ServerBehavior::HealthyJson).await;
    let json_out = tmp.path().join("nested/qualify_ok.json");
    let stdout = run_xedeek_ok(
        &format!(
            "qualify --url {} --model qwen4-test --needle-ctx 1024",
            ok_srv.base_url()
        ),
        Some(&json_out),
    )
    .await;
    assert!(stdout.contains("XeDeek Qualification: PASS"));
    assert_json_subset(
        &read_json(&json_out),
        &json!({"schema_version": 2, "ok": true, "flags": []}),
    );

    let fail_srv = start_server(ServerBehavior::ChatLooping).await;
    let fail_out = run_xedeek(
        &format!(
            "--json qualify --base-url {} --model qwen4-test --needle-ctx 1024",
            fail_srv.base_url()
        ),
        None,
    )
    .await;
    assert_eq!(fail_out.status.code(), Some(1));
    let fail_json: Value = serde_json::from_slice(&fail_out.stdout).expect("pure JSON stdout");
    assert_json_subset(&fail_json, &json!({"ok": false, "flags": ["FAIL_CHAT"]}));
}
