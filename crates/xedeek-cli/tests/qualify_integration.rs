//! Deterministic loopback HTTP integration tests for `xedeek qualify`.
//!
//! Covers:
//! - CLI flag & alias parsing (`--base-url`/`--url`, `--server-pid`/`--pid`, `--skip-vram-gate`,
//!   `--json-out`, `--concurrency`, `--stream`, `--json`)
//! - Full 5-gate pass against a loopback OpenAI HTTP/1.1 server (JSON & SSE streaming modes,
//!   sequential & concurrent execution)
//! - Degenerate looping / repetition detection (`FAIL_CHAT`)
//! - HTTP 5xx error handling and mid-stream SSE error handling
//! - Deterministic VRAM/RSS cap pass/fail seam (`MEMORY_CAP_EXCEEDED`) and `--skip-vram-gate`
//! - End-to-end `xedeek` binary execution verifying JSON stdout, `--json-out`, human summary,
//!   and exit code `0` vs `1`

use std::fs;
use std::net::SocketAddr;
use std::process::Command as StdCommand;
use std::sync::Arc;
use std::time::Duration;

use bytes::Bytes;
use clap::Parser;
use http_body_util::{BodyExt, Full};
use hyper::server::conn::http1;
use hyper::service::service_fn;
use hyper::{header, Method, Request, Response, StatusCode};
use hyper_util::rt::TokioIo;
use serde_json::{json, Value};
use tempfile::tempdir;
use tokio::net::TcpListener;
use tokio::sync::oneshot;
use xedeek_cli::{
    format_qualify_summary, run_qualify, run_qualify_with_memory_probe, Cli, Command,
    MemoryGatePolicy, OpenAiQualifyClient, ProcMemorySample, PromptPanel, QualifyArgs,
    QualifyConfig, ResponseMode,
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

struct LoopbackServer {
    addr: SocketAddr,
    shutdown_tx: Option<oneshot::Sender<()>>,
}

impl LoopbackServer {
    async fn start(behavior: ServerBehavior) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind loopback TcpListener");
        let addr = listener.local_addr().expect("listener local_addr");
        let (shutdown_tx, mut shutdown_rx) = oneshot::channel::<()>();

        tokio::spawn(async move {
            loop {
                tokio::select! {
                    biased;
                    _ = &mut shutdown_rx => break,
                    accepted = listener.accept() => {
                        let Ok((stream, _)) = accepted else {
                            break;
                        };
                        tokio::spawn(async move {
                            let io = TokioIo::new(stream);
                            let svc = service_fn(move |req| handle_request(req, behavior));
                            let _ = http1::Builder::new().serve_connection(io, svc).await;
                        });
                    }
                }
            }
        });

        Self {
            addr,
            shutdown_tx: Some(shutdown_tx),
        }
    }

    fn base_url(&self) -> String {
        format!("http://{}", self.addr)
    }
}

impl Drop for LoopbackServer {
    fn drop(&mut self) {
        if let Some(tx) = self.shutdown_tx.take() {
            let _ = tx.send(());
        }
    }
}

fn json_response(status: StatusCode, body: &Value) -> Response<Full<Bytes>> {
    let raw = serde_json::to_vec(body).expect("serialize JSON response");
    Response::builder()
        .status(status)
        .header(header::CONTENT_TYPE, "application/json")
        .body(Full::new(Bytes::from(raw)))
        .expect("build JSON HTTP response")
}

fn sse_response(payload: String) -> Response<Full<Bytes>> {
    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "text/event-stream")
        .body(Full::new(Bytes::from(payload)))
        .expect("build SSE HTTP response")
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
    let tail = &doc_text[pos..];
    tail.split("The exact passkey code is: ")
        .nth(1)
        .and_then(|s| s.split('.').next())
        .unwrap_or("MISSING")
        .to_owned()
}

async fn handle_request(
    req: Request<hyper::body::Incoming>,
    behavior: ServerBehavior,
) -> Result<Response<Full<Bytes>>, std::convert::Infallible> {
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

    let path = req.uri().path().to_owned();
    let method = req.method().clone();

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
        let sse = concat!(
            "data: {\"choices\":[{\"delta\":{\"content\":\"partial \"}}]}\n\n",
            "data: {\"error\":{\"message\":\"simulated GPU page fault\"}}\n\n"
        );
        return Ok(sse_response(sse.to_owned()));
    }

    let raw_body = req
        .into_body()
        .collect()
        .await
        .expect("read request body")
        .to_bytes();
    let body: Value = serde_json::from_slice(&raw_body).unwrap_or(Value::Null);
    let msgs = body
        .get("messages")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let last_role = msgs
        .last()
        .and_then(|m| m.get("role"))
        .and_then(Value::as_str)
        .unwrap_or("");
    let last_text = msgs
        .last()
        .and_then(|m| m.get("content"))
        .and_then(Value::as_str)
        .unwrap_or("");
    let has_tools = body
        .get("tools")
        .and_then(Value::as_array)
        .is_some_and(|t| !t.is_empty());
    let enable_thinking = body
        .get("chat_template_kwargs")
        .and_then(|k| k.get("enable_thinking"))
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let stream = matches!(behavior, ServerBehavior::HealthySse)
        || body.get("stream").and_then(Value::as_bool).unwrap_or(false);

    if has_tools && last_role == "user" {
        if stream {
            let sse = concat!(
                "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"type\":\"function\",\"function\":{\"name\":\"get_vault_passcode\",\"arguments\":\"{\\\"vault_id\\\":\"}}]}}]}\n\n",
                "data: {\"choices\":[{\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"\\\"ARC-770-VAULT\\\"}\"}}]},\"finish_reason\":\"tool_calls\"}]}\n\n",
                "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":20,\"completion_tokens\":12}}\n\n",
                "data: [DONE]\n\n"
            );
            return Ok(sse_response(sse.to_owned()));
        }
        return Ok(json_response(
            StatusCode::OK,
            &json!({
                "choices": [{
                    "finish_reason": "tool_calls",
                    "message": {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [{
                            "id": "call_1",
                            "type": "function",
                            "function": {
                                "name": "get_vault_passcode",
                                "arguments": "{\"vault_id\":\"ARC-770-VAULT\"}"
                            }
                        }]
                    }
                }],
                "usage": { "prompt_tokens": 20, "completion_tokens": 12 }
            }),
        ));
    }

    if last_role == "tool" {
        if stream {
            let sse = concat!(
                "data: {\"choices\":[{\"delta\":{\"content\":\"Passcode: \"}}]}\n\n",
                "data: {\"choices\":[{\"delta\":{\"content\":\"VLT-9482-XMX\"},\"finish_reason\":\"stop\"}]}\n\n",
                "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":40,\"completion_tokens\":6}}\n\n",
                "data: [DONE]\n\n"
            );
            return Ok(sse_response(sse.to_owned()));
        }
        return Ok(json_response(
            StatusCode::OK,
            &json!({
                "choices": [{
                    "finish_reason": "stop",
                    "message": { "role": "assistant", "content": "Passcode: VLT-9482-XMX" }
                }],
                "usage": { "prompt_tokens": 40, "completion_tokens": 6 }
            }),
        ));
    }

    if enable_thinking {
        if stream {
            let sse = concat!(
                "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"37*29=1073; 1073-118=955\"}}]}\n\n",
                "data: {\"choices\":[{\"delta\":{\"content\":\"955\"},\"finish_reason\":\"stop\"}]}\n\n",
                "data: {\"choices\":[],\"usage\":{\"prompt_tokens\":30,\"completion_tokens\":20}}\n\n",
                "data: [DONE]\n\n"
            );
            return Ok(sse_response(sse.to_owned()));
        }
        return Ok(json_response(
            StatusCode::OK,
            &json!({
                "choices": [{
                    "finish_reason": "stop",
                    "message": {
                        "role": "assistant",
                        "reasoning_content": "37*29=1073; 1073-118=955",
                        "content": "955"
                    }
                }],
                "usage": { "prompt_tokens": 30, "completion_tokens": 20 }
            }),
        ));
    }

    if last_text.contains("AUDIT RECORD #") {
        let doc_text = msgs
            .get(1)
            .and_then(|m| m.get("content"))
            .and_then(Value::as_str)
            .unwrap_or(last_text);
        let code = extract_needle_passkey(doc_text, last_text);
        let cached = if msgs.len() > 2 { 128u64 } else { 0u64 };
        if stream {
            let chunk = json!({
                "choices": [{ "delta": { "content": code }, "finish_reason": "stop" }]
            });
            let usage = json!({
                "choices": [],
                "usage": {
                    "prompt_tokens": 256,
                    "completion_tokens": 4,
                    "prompt_tokens_details": { "cached_tokens": cached }
                }
            });
            let sse = format!("data: {chunk}\n\ndata: {usage}\n\ndata: [DONE]\n\n");
            return Ok(sse_response(sse));
        }
        return Ok(json_response(
            StatusCode::OK,
            &json!({
                "choices": [{
                    "finish_reason": "stop",
                    "message": { "role": "assistant", "content": code }
                }],
                "usage": {
                    "prompt_tokens": 256,
                    "completion_tokens": 4,
                    "prompt_tokens_details": { "cached_tokens": cached }
                }
            }),
        ));
    }

    let chat_content = if matches!(behavior, ServerBehavior::ChatLooping) {
        ["repeat this eight word loop phrase right now"; 12].join(" ")
    } else {
        "Decode is memory-bandwidth bound; prefill is compute bound.".to_owned()
    };

    if stream {
        let chunk = json!({
            "choices": [{ "delta": { "content": chat_content }, "finish_reason": "stop" }]
        });
        let usage = json!({
            "choices": [],
            "usage": { "prompt_tokens": 24, "completion_tokens": 11 }
        });
        let sse = format!("data: {chunk}\n\ndata: {usage}\n\ndata: [DONE]\n\n");
        return Ok(sse_response(sse));
    }

    Ok(json_response(
        StatusCode::OK,
        &json!({
            "choices": [{
                "finish_reason": "stop",
                "message": { "role": "assistant", "content": chat_content }
            }],
            "usage": { "prompt_tokens": 24, "completion_tokens": 11 }
        }),
    ))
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
    let server = LoopbackServer::start(ServerBehavior::HealthyJson).await;
    let panel = PromptPanel::embedded().expect("load embedded prompts");
    let client = OpenAiQualifyClient::new(
        &server.base_url(),
        "qwen4-test",
        Duration::from_secs(10),
        None,
        ResponseMode::Json,
    )
    .expect("build client");

    let cfg = QualifyConfig {
        needle_ctx: 1024,
        concurrency: 1,
        memory_policy: MemoryGatePolicy::Skip,
    };
    let report = run_qualify(&client, &panel, &cfg).await;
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

    let concurrent_cfg = QualifyConfig {
        needle_ctx: 1024,
        concurrency: 4,
        memory_policy: MemoryGatePolicy::Skip,
    };
    let concurrent_report = run_qualify(&client, &panel, &concurrent_cfg).await;
    assert!(concurrent_report.ok);
    assert_eq!(concurrent_report.flags, Vec::<String>::new());

    let summary = format_qualify_summary(&report);
    assert!(summary.contains("XeDeek Qualification: PASS"));
    assert!(summary.contains("needle"));
}

#[tokio::test]
async fn all_five_gates_pass_in_sse_streaming_mode() {
    let server = LoopbackServer::start(ServerBehavior::HealthySse).await;
    let panel = PromptPanel::embedded().expect("load embedded prompts");
    let client = OpenAiQualifyClient::new(
        &server.base_url(),
        "qwen4-test",
        Duration::from_secs(10),
        None,
        ResponseMode::Stream,
    )
    .expect("build stream client");

    let cfg = QualifyConfig {
        needle_ctx: 1024,
        concurrency: 1,
        memory_policy: MemoryGatePolicy::Skip,
    };
    let report = run_qualify(&client, &panel, &cfg).await;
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
    let server = LoopbackServer::start(ServerBehavior::ChatLooping).await;
    let panel = PromptPanel::embedded().expect("load embedded prompts");
    let client = OpenAiQualifyClient::new(
        &server.base_url(),
        "qwen4-test",
        Duration::from_secs(10),
        None,
        ResponseMode::Json,
    )
    .expect("build client");

    let report = run_qualify(
        &client,
        &panel,
        &QualifyConfig {
            needle_ctx: 1024,
            ..QualifyConfig::default()
        },
    )
    .await;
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

    let http_err_srv = LoopbackServer::start(ServerBehavior::Http500OnChat).await;
    let http_client = OpenAiQualifyClient::new(
        &http_err_srv.base_url(),
        "qwen4-test",
        Duration::from_secs(10),
        None,
        ResponseMode::Json,
    )
    .expect("build http err client");
    let http_report = run_qualify(
        &http_client,
        &panel,
        &QualifyConfig {
            needle_ctx: 1024,
            ..QualifyConfig::default()
        },
    )
    .await;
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

    let sse_err_srv = LoopbackServer::start(ServerBehavior::SseMidStreamError).await;
    let sse_client = OpenAiQualifyClient::new(
        &sse_err_srv.base_url(),
        "qwen4-test",
        Duration::from_secs(10),
        None,
        ResponseMode::Stream,
    )
    .expect("build sse err client");
    let sse_report = run_qualify(
        &sse_client,
        &panel,
        &QualifyConfig {
            needle_ctx: 1024,
            ..QualifyConfig::default()
        },
    )
    .await;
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
    let server = LoopbackServer::start(ServerBehavior::HealthyJson).await;
    let panel = PromptPanel::embedded().expect("load embedded prompts");
    let client = OpenAiQualifyClient::new(
        &server.base_url(),
        "qwen4-test",
        Duration::from_secs(10),
        None,
        ResponseMode::Json,
    )
    .expect("build client");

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
    let server = LoopbackServer::start(ServerBehavior::RequireBearerToken).await;
    let tmp = tempdir().expect("create tempdir");
    let custom_prompts_path = tmp.path().join("custom_prompts.json");
    fs::write(
        &custom_prompts_path,
        xedeek_cli::qualify::EMBEDDED_PROMPTS_JSON,
    )
    .expect("write custom prompts file");
    let panel = PromptPanel::load(Some(&custom_prompts_path)).expect("load custom prompts");

    let authed_client = OpenAiQualifyClient::new(
        &server.base_url(),
        "qwen4-test",
        Duration::from_secs(10),
        Some("qualify-secret-token".to_owned()),
        ResponseMode::Json,
    )
    .expect("build authed client");
    let authed_report = run_qualify(
        &authed_client,
        &panel,
        &QualifyConfig {
            needle_ctx: 1024,
            ..QualifyConfig::default()
        },
    )
    .await;
    assert!(authed_report.ok);

    let wrong_model_client = OpenAiQualifyClient::new(
        &server.base_url(),
        "nonexistent-model",
        Duration::from_secs(10),
        Some("qualify-secret-token".to_owned()),
        ResponseMode::Json,
    )
    .expect("build wrong model client");
    let wrong_model_report = run_qualify(
        &wrong_model_client,
        &panel,
        &QualifyConfig {
            needle_ctx: 1024,
            ..QualifyConfig::default()
        },
    )
    .await;
    assert!(!wrong_model_report.ok);
    assert_eq!(wrong_model_report.flags, vec!["FAIL_LOAD"]);
    assert!(!wrong_model_report.gates.load.passed);

    let unauthed_client = OpenAiQualifyClient::new(
        &server.base_url(),
        "qwen4-test",
        Duration::from_secs(10),
        None,
        ResponseMode::Json,
    )
    .expect("build unauthed client");
    let unauthed_report = run_qualify(
        &unauthed_client,
        &panel,
        &QualifyConfig {
            needle_ctx: 1024,
            ..QualifyConfig::default()
        },
    )
    .await;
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
    let bin = env!("CARGO_BIN_EXE_xedeek");
    let tmp = tempdir().expect("create tempdir");

    // 1. Healthy server: exit 0, human summary on stdout, schema-v2 JSON written to --json-out.
    let ok_srv = LoopbackServer::start(ServerBehavior::HealthyJson).await;
    let json_out = tmp.path().join("nested").join("qualify_ok.json");
    let ok_url = ok_srv.base_url();
    let json_out_arg = json_out.clone();
    let ok_output = tokio::task::spawn_blocking(move || {
        StdCommand::new(bin)
            .args([
                "qualify",
                "--url",
                &ok_url,
                "--model",
                "qwen4-test",
                "--needle-ctx",
                "1024",
                "--json-out",
            ])
            .arg(&json_out_arg)
            .env_clear()
            .output()
            .expect("spawn xedeek qualify")
    })
    .await
    .expect("join ok command");

    assert!(
        ok_output.status.success(),
        "expected exit 0, stderr={}",
        String::from_utf8_lossy(&ok_output.stderr)
    );
    let stdout_text = String::from_utf8(ok_output.stdout).expect("utf8 stdout");
    assert!(stdout_text.contains("XeDeek Qualification: PASS"));

    let saved: Value = serde_json::from_str(&fs::read_to_string(&json_out).expect("read json_out"))
        .expect("parse json_out");
    assert_eq!(saved["schema_version"], json!(2));
    assert_eq!(saved["ok"], json!(true));
    assert_eq!(saved["flags"], json!([]));

    // 2. Failing server: exit 1, --json emits pure valid JSON on stdout.
    let fail_srv = LoopbackServer::start(ServerBehavior::ChatLooping).await;
    let fail_url = fail_srv.base_url();
    let fail_output = tokio::task::spawn_blocking(move || {
        StdCommand::new(bin)
            .args([
                "--json",
                "qualify",
                "--base-url",
                &fail_url,
                "--model",
                "qwen4-test",
                "--needle-ctx",
                "1024",
            ])
            .env_clear()
            .output()
            .expect("spawn failing xedeek qualify")
    })
    .await
    .expect("join failing command");

    assert_eq!(fail_output.status.code(), Some(1));
    let fail_json: Value =
        serde_json::from_slice(&fail_output.stdout).expect("stdout must remain pure JSON");
    assert_eq!(fail_json["ok"], json!(false));
    assert_eq!(fail_json["flags"], json!(["FAIL_CHAT"]));
}
