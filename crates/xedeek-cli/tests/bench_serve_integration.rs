//! Deterministic loopback HTTP/1.1 integration tests for `xedeek bench` (Workstream B)
//! and `xedeek bench serve` (Workstream C).
//!
//! Zero sleeps: concurrency is verified deterministically via `tokio::sync::Barrier`
//! inside the loopback server handler, and peak memory tracking uses the injected
//! `MemoryProbeFn` seam or `/api/metrics` JSON payload.

use std::fmt::Write as _;
use std::fs;
use std::net::SocketAddr;
use std::process::Command as StdCommand;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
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
use tokio::sync::{oneshot, Barrier};
use xedeek_cli::{
    format_bench_serve_markdown, run_bench_serve, run_bench_serve_with_memory_probe,
    BenchOutputFormat, BenchServeConfig, BenchSubcommand, CacheMode, Cli, Command,
    OpenAiQualifyClient, ProcMemorySample, ResponseMode, BENCH_SCHEMA_VERSION,
    BENCH_SERVE_SCHEMA_VERSION,
};

#[derive(Debug, Clone)]
struct RecordedChatRequest {
    model: String,
    stream: bool,
    include_usage: bool,
    ignore_eos: Option<bool>,
    max_tokens: usize,
    messages: Vec<Value>,
}

struct ServerState {
    recorded: Mutex<Vec<RecordedChatRequest>>,
    in_flight: AtomicUsize,
    max_in_flight: AtomicUsize,
    /// Optional barrier releasing once `N` concurrent requests have entered the handler.
    concurrency_barrier: Option<(Arc<Barrier>, usize)>,
    barrier_entered: AtomicUsize,
    api_metrics_hits: AtomicUsize,
    require_api_key: Option<String>,
}

impl ServerState {
    fn new(barrier_count: Option<usize>, require_api_key: Option<String>) -> Self {
        Self {
            recorded: Mutex::new(Vec::new()),
            in_flight: AtomicUsize::new(0),
            max_in_flight: AtomicUsize::new(0),
            concurrency_barrier: barrier_count.map(|n| (Arc::new(Barrier::new(n)), n)),
            barrier_entered: AtomicUsize::new(0),
            api_metrics_hits: AtomicUsize::new(0),
            require_api_key,
        }
    }
}

struct LoopbackBenchServer {
    addr: SocketAddr,
    state: Arc<ServerState>,
    shutdown_tx: Option<oneshot::Sender<()>>,
}

impl LoopbackBenchServer {
    async fn start(barrier_count: Option<usize>, require_api_key: Option<String>) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind loopback TcpListener");
        let addr = listener.local_addr().expect("listener local_addr");
        let state = Arc::new(ServerState::new(barrier_count, require_api_key));
        let (shutdown_tx, mut shutdown_rx) = oneshot::channel::<()>();

        let srv_state = Arc::clone(&state);
        tokio::spawn(async move {
            loop {
                tokio::select! {
                    biased;
                    _ = &mut shutdown_rx => break,
                    accepted = listener.accept() => {
                        let Ok((stream, _)) = accepted else {
                            break;
                        };
                        let conn_state = Arc::clone(&srv_state);
                        tokio::spawn(async move {
                            let io = TokioIo::new(stream);
                            let svc = service_fn(move |req| {
                                handle_request(req, Arc::clone(&conn_state))
                            });
                            let _ = http1::Builder::new().serve_connection(io, svc).await;
                        });
                    }
                }
            }
        });

        Self {
            addr,
            state,
            shutdown_tx: Some(shutdown_tx),
        }
    }

    fn base_url(&self) -> String {
        format!("http://{}", self.addr)
    }
}

impl Drop for LoopbackBenchServer {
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
        .expect("build JSON response")
}

fn sse_response(payload: String) -> Response<Full<Bytes>> {
    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "text/event-stream")
        .body(Full::new(Bytes::from(payload)))
        .expect("build SSE response")
}

async fn handle_request(
    req: Request<hyper::body::Incoming>,
    state: Arc<ServerState>,
) -> Result<Response<Full<Bytes>>, std::convert::Infallible> {
    if let Some(ref expected) = state.require_api_key {
        let auth = req
            .headers()
            .get(header::AUTHORIZATION)
            .and_then(|v| v.to_str().ok());
        let want = format!("Bearer {expected}");
        if auth != Some(want.as_str()) {
            return Ok(json_response(
                StatusCode::UNAUTHORIZED,
                &json!({ "error": { "message": "unauthorized" } }),
            ));
        }
    }

    let method = req.method().clone();
    let path = req.uri().path().to_owned();

    if method == Method::GET && path == "/api/metrics" {
        state.api_metrics_hits.fetch_add(1, Ordering::Relaxed);
        let gib = 1024 * 1024 * 1024u64;
        return Ok(json_response(
            StatusCode::OK,
            &json!({
                "runtime": {
                    "model_name": "qwen4-35b-a3b",
                    "max_ctx": 65536,
                    "moe_quant": "w3_gu_w4_dn",
                    "dflash2_enabled": true,
                    "vram_used_bytes": 14 * gib,
                    "vram_cap_bytes": 15 * gib
                },
                "hardware": {
                    "gpu_vram_total_bytes": 16 * gib,
                    "gpu_vram_resident_bytes": 13 * gib,
                    "gpu_gtt_resident_bytes": gib,
                    "gpu_clock_mhz": 2400,
                    "gpu_temp_pkg_c": 58.0
                },
                "host": {
                    "mem_used_bytes": 20 * gib
                }
            }),
        ));
    }

    if method != Method::POST || path != "/v1/chat/completions" {
        return Ok(json_response(
            StatusCode::NOT_FOUND,
            &json!({ "error": { "message": "not found" } }),
        ));
    }

    let raw_body = req
        .into_body()
        .collect()
        .await
        .expect("read request body")
        .to_bytes();
    let body: Value = serde_json::from_slice(&raw_body).unwrap_or(Value::Null);
    let model = body
        .get("model")
        .and_then(Value::as_str)
        .unwrap_or_default()
        .to_owned();
    let stream = body.get("stream").and_then(Value::as_bool).unwrap_or(false);
    let include_usage = body
        .get("stream_options")
        .and_then(|o| o.get("include_usage"))
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let ignore_eos = body.get("ignore_eos").and_then(Value::as_bool);
    let max_tokens = body.get("max_tokens").and_then(Value::as_u64).unwrap_or(4) as usize;
    let messages = body
        .get("messages")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();

    let cur = state.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
    state.max_in_flight.fetch_max(cur, Ordering::SeqCst);

    // Synchronize the first wave of `B` concurrent workers via barrier (deterministic, zero sleeps).
    if let Some((ref barrier, target)) = state.concurrency_barrier {
        let ticket = state.barrier_entered.fetch_add(1, Ordering::SeqCst);
        if ticket < target {
            barrier.wait().await;
        }
    }

    let prompt_tokens: u64 = 100;
    let cached_tokens: u64 = if messages.len() >= 3 {
        // Multi-turn follow-up turn hits shared system prefix + prior history.
        60
    } else if messages
        .first()
        .and_then(|m| m.get("role"))
        .and_then(Value::as_str)
        == Some("system")
    {
        // First turn with shared system prompt hits half when repeated.
        20
    } else {
        0
    };

    state
        .recorded
        .lock()
        .expect("lock recorded")
        .push(RecordedChatRequest {
            model,
            stream,
            include_usage,
            ignore_eos,
            max_tokens,
            messages,
        });

    let token_count = max_tokens.clamp(2, 8);
    let mut sse = String::new();
    for i in 0..token_count {
        let finish = if i + 1 == token_count {
            "\"length\""
        } else {
            "null"
        };
        let _ = write!(
            sse,
            "data: {{\"choices\":[{{\"delta\":{{\"content\":\"tok{i} \"}},\"finish_reason\":{finish}}}]}}\n\n"
        );
    }
    let _ = write!(
        sse,
        "data: {{\"choices\":[],\"usage\":{{\"prompt_tokens\":{prompt_tokens},\"completion_tokens\":{token_count},\"prompt_tokens_details\":{{\"cached_tokens\":{cached_tokens}}}}},\"timings\":{{\"accept_rate\":0.75,\"avg_k\":4.0,\"tokens_per_step\":3.25}}}}\n\n"
    );
    sse.push_str("data: [DONE]\n\n");

    state.in_flight.fetch_sub(1, Ordering::SeqCst);
    Ok(sse_response(sse))
}

#[test]
fn cli_parses_upgraded_bench_and_bench_serve_flags_with_backward_compat() {
    let direct = Cli::try_parse_from([
        "xedeek",
        "bench",
        "qwen4-35b-a3b",
        "--pp",
        "512,4096",
        "--tg",
        "32,128",
        "--depth",
        "0,512,4096",
        "--warmup",
        "2",
        "--repetitions",
        "5",
        "--cache-mode",
        "warm",
        "--format",
        "markdown",
        "--seed",
        "77",
        "--mock-engine",
    ])
    .expect("parse upgraded direct bench");
    let Command::Bench(b) = direct.command else {
        panic!("expected Command::Bench");
    };
    assert!(b.subcommand.is_none());
    assert_eq!(b.model.as_deref(), Some("qwen4-35b-a3b"));
    assert_eq!(b.prefill, vec![512, 4096]);
    assert_eq!(b.gen, vec![32, 128]);
    assert_eq!(b.depth, vec![0, 512, 4096]);
    assert_eq!(b.warmup, 2);
    assert_eq!(b.repetitions, 5);
    assert_eq!(b.cache_mode, CacheMode::Warm);
    assert_eq!(b.effective_format(false), BenchOutputFormat::Markdown);
    assert_eq!(b.seed, 77);

    // Global --json overrides default table when --format is omitted.
    let global_json = Cli::try_parse_from(["xedeek", "--json", "bench", "mock", "--mock-engine"])
        .expect("parse global json bench");
    assert!(global_json.json);
    let Command::Bench(bj) = global_json.command else {
        panic!("expected Command::Bench");
    };
    assert_eq!(
        bj.effective_format(global_json.json),
        BenchOutputFormat::Json
    );
    assert_eq!(bj.cache_mode, CacheMode::Cold);

    // Online `xedeek bench serve` with aliases and defaults.
    let serve = Cli::try_parse_from([
        "xedeek",
        "bench",
        "serve",
        "--url",
        "http://127.0.0.1:9000",
        "--model",
        "qwen4-test",
        "--concurrency",
        "4",
        "--isl",
        "256",
        "--osl",
        "64",
        "--prompts",
        "12",
        "--warmup",
        "2",
        "--multi-turn",
        "3",
        "--format",
        "markdown",
    ])
    .expect("parse bench serve");
    let Command::Bench(bs_outer) = serve.command else {
        panic!("expected Command::Bench");
    };
    let Some(BenchSubcommand::Serve(bs)) = bs_outer.subcommand else {
        panic!("expected BenchSubcommand::Serve");
    };
    assert_eq!(bs.base_url, "http://127.0.0.1:9000");
    assert_eq!(bs.model, "qwen4-test");
    assert_eq!(bs.concurrency, 4);
    assert_eq!(bs.isl, 256);
    assert_eq!(bs.osl, 64);
    assert_eq!(bs.prompts, 12);
    assert_eq!(bs.warmup, 2);
    assert_eq!(bs.multi_turn, 3);
    assert!(bs.ignore_eos);
    assert_eq!(bs.effective_format(false), BenchOutputFormat::Markdown);

    // Explicit --ignore-eos=false disables ignore_eos.
    let no_ignore = Cli::try_parse_from([
        "xedeek",
        "bench",
        "serve",
        "--model",
        "qwen4-test",
        "--ignore-eos=false",
    ])
    .expect("parse ignore_eos=false");
    let Command::Bench(ni_outer) = no_ignore.command else {
        panic!("expected Command::Bench");
    };
    let Some(BenchSubcommand::Serve(ni)) = ni_outer.subcommand else {
        panic!("expected BenchSubcommand::Serve");
    };
    assert!(!ni.ignore_eos);
}

#[tokio::test]
async fn bench_serve_b1_and_b3_concurrent_sse_ignore_eos_metrics_and_memory() {
    // --- B = 1 single-worker run with `/api/metrics` memory fallback ---
    let srv_b1 = LoopbackBenchServer::start(None, Some("bench-key".into())).await;
    let client_b1 = OpenAiQualifyClient::new(
        &srv_b1.base_url(),
        "qwen4-35b-a3b",
        Duration::from_secs(10),
        Some("bench-key".into()),
        ResponseMode::Stream,
    )
    .expect("build client b1");
    let cfg_b1 = BenchServeConfig {
        base_url: srv_b1.base_url(),
        model: "qwen4-35b-a3b".into(),
        concurrency: 1,
        isl: 64,
        osl: 6,
        prompts: 3,
        warmup: 1,
        multi_turn: 1,
        ignore_eos: true,
        seed: 42,
        server_pid: None,
        timeout: Duration::from_secs(10),
        api_key: Some("bench-key".into()),
    };

    let rep_b1 = run_bench_serve(&client_b1, &cfg_b1)
        .await
        .expect("run B=1 serve bench");
    assert_eq!(rep_b1.schema_version, BENCH_SERVE_SCHEMA_VERSION);
    assert_eq!(rep_b1.completed_requests, 3);
    assert_eq!(rep_b1.failed_requests, 0);
    assert_eq!(rep_b1.total_input_tokens, 300);
    assert_eq!(rep_b1.total_output_tokens, 18);
    assert_eq!(rep_b1.ttft_ms.samples, 3);
    assert_eq!(rep_b1.itl_ms.samples, 15); // 3 requests * (6 - 1) ITL intervals
    assert!(rep_b1.system_output_tok_s > 0.0);
    assert!(rep_b1.system_input_tok_s > 0.0);
    assert!(rep_b1.request_throughput_req_s > 0.0);
    assert_eq!(srv_b1.state.api_metrics_hits.load(Ordering::Relaxed), 1);

    let prov = rep_b1
        .server_provenance
        .as_ref()
        .expect("server provenance fetched from /api/metrics");
    assert_eq!(prov.model_name.as_deref(), Some("qwen4-35b-a3b"));
    assert_eq!(prov.max_ctx, Some(65536));
    assert_eq!(prov.moe_quant.as_deref(), Some("w3_gu_w4_dn"));
    assert_eq!(prov.dflash2_enabled, Some(true));

    let spec = rep_b1
        .speculative
        .as_ref()
        .expect("speculative metrics aggregated from timings");
    assert!((spec.accept_rate_mean - 0.75).abs() < 1e-4);
    assert!((spec.avg_k_mean - 4.0).abs() < 1e-4);
    assert!((spec.tokens_per_step_mean - 3.25).abs() < 1e-4);

    let api_mem = rep_b1
        .peak_memory
        .as_ref()
        .expect("fallback memory from /api/metrics");
    assert_eq!(api_mem.source, "api_metrics");
    assert!((api_mem.peak_drm_vram_gib - 13.0).abs() < 1e-4);
    assert!((api_mem.peak_drm_gtt_gib - 1.0).abs() < 1e-4);

    // 1 warmup + 3 measured = 4 total HTTP POSTs, all with ignore_eos: true + stream_options.
    {
        let rec_b1 = srv_b1.state.recorded.lock().expect("lock recorded b1");
        assert_eq!(rec_b1.len(), 4);
        assert_eq!(rec_b1[0].ignore_eos, Some(true));
        assert!(rec_b1[0].stream);
        assert!(rec_b1[0].include_usage);
        assert_eq!(rec_b1[0].model, "qwen4-35b-a3b");
        assert_eq!(rec_b1[0].max_tokens, 6);
    }

    // --- B = 3 true parallel concurrency run (barrier-proven) + proc memory probe ---
    let srv_b3 = LoopbackBenchServer::start(Some(3), None).await;
    let client_b3 = OpenAiQualifyClient::new(
        &srv_b3.base_url(),
        "qwen4-35b-a3b",
        Duration::from_secs(10),
        None,
        ResponseMode::Stream,
    )
    .expect("build client b3");
    let cfg_b3 = BenchServeConfig {
        base_url: srv_b3.base_url(),
        model: "qwen4-35b-a3b".into(),
        concurrency: 3,
        isl: 48,
        osl: 5,
        prompts: 6,
        warmup: 0,
        multi_turn: 1,
        ignore_eos: true,
        seed: 7,
        server_pid: None,
        timeout: Duration::from_secs(10),
        api_key: None,
    };
    let gib = 1024 * 1024 * 1024u64;
    let probe = Arc::new(move || ProcMemorySample {
        drm_resident_bytes: 15 * gib,
        drm_vram_resident_bytes: 14 * gib,
        drm_gtt_resident_bytes: gib,
        drm_system_resident_bytes: 0,
        rss_bytes: 6 * gib,
        total_bytes: 21 * gib,
    });
    let rep_b3 = run_bench_serve_with_memory_probe(&client_b3, &cfg_b3, probe)
        .await
        .expect("run B=3 concurrent bench");

    assert_eq!(rep_b3.completed_requests, 6);
    assert_eq!(rep_b3.failed_requests, 0);
    assert_eq!(srv_b3.state.max_in_flight.load(Ordering::SeqCst), 3);
    let proc_mem = rep_b3.peak_memory.as_ref().expect("proc memory captured");
    assert_eq!(proc_mem.source, "proc_pid");
    assert!((proc_mem.peak_drm_vram_gib - 14.0).abs() < 1e-4);
    assert!((proc_mem.peak_drm_gtt_gib - 1.0).abs() < 1e-4);
    assert!((proc_mem.peak_rss_gib - 6.0).abs() < 1e-4);

    let md = format_bench_serve_markdown(&rep_b3);
    assert!(md.contains("(B=3)"));
    assert!(md.contains("14.00 / 1.00 / 6.00"));
}

#[tokio::test]
async fn bench_serve_multi_turn_shares_system_prefix_and_accumulates_history() {
    let srv = LoopbackBenchServer::start(None, None).await;
    let client = OpenAiQualifyClient::new(
        &srv.base_url(),
        "qwen4-mt",
        Duration::from_secs(10),
        None,
        ResponseMode::Stream,
    )
    .expect("build multi-turn client");
    let cfg = BenchServeConfig {
        base_url: srv.base_url(),
        model: "qwen4-mt".into(),
        concurrency: 1,
        isl: 80,
        osl: 4,
        prompts: 2,
        warmup: 0,
        multi_turn: 3,
        ignore_eos: true,
        seed: 123,
        server_pid: None,
        timeout: Duration::from_secs(10),
        api_key: None,
    };

    let report = run_bench_serve(&client, &cfg)
        .await
        .expect("run multi-turn bench");
    assert_eq!(report.completed_requests, 6); // 2 prompts * 3 turns
    assert_eq!(report.total_input_tokens, 600);
    // Per prompt: turn 0 caches 20, turn 1 caches 60, turn 2 caches 60 -> 140 * 2 = 280 cached / 600 = 46.67%
    assert_eq!(report.total_cached_tokens, 280);
    assert!((report.prompt_cache_hit_pct - 46.67).abs() < 0.05);

    let rec = srv.state.recorded.lock().expect("lock recorded mt");
    assert_eq!(rec.len(), 6);
    let sys_p0_t0 = rec[0].messages[0]["content"].as_str().expect("system msg");
    let sys_p0_t1 = rec[1].messages[0]["content"].as_str().expect("system msg");
    let sys_p1_t0 = rec[3].messages[0]["content"].as_str().expect("system msg");
    assert_eq!(rec[0].messages[0]["role"], "system");
    assert_eq!(sys_p0_t0, sys_p0_t1);
    assert_eq!(sys_p0_t0, sys_p1_t0);
    // Turn 0: [system, user]; Turn 1: [system, user, assistant, user]; Turn 2: 6 messages.
    assert_eq!(rec[0].messages.len(), 2);
    assert_eq!(rec[1].messages.len(), 4);
    assert_eq!(rec[2].messages.len(), 6);
    assert_eq!(rec[1].messages[2]["role"], "assistant");
}

#[tokio::test]
async fn binary_executes_direct_bench_and_bench_serve_markdown_json_and_json_out() {
    let dir = tempdir().expect("tempdir");
    let bin = env!("CARGO_BIN_EXE_xedeek");

    // 1. Direct `xedeek bench` with --depth, --format markdown, --json-out.
    let direct_json_out = dir.path().join("direct_bench.json");
    let direct_out = StdCommand::new(bin)
        .args([
            "bench",
            "mock-model",
            "--pp",
            "32",
            "--tg",
            "8",
            "--depth",
            "0,32",
            "--warmup",
            "1",
            "--repetitions",
            "2",
            "--cache-mode",
            "cold",
            "--format",
            "markdown",
            "--json-out",
            direct_json_out.to_str().expect("utf8 path"),
            "--mock-engine",
        ])
        .env_clear()
        .output()
        .expect("run xedeek bench binary");
    assert!(
        direct_out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&direct_out.stderr)
    );
    let direct_stdout = String::from_utf8(direct_out.stdout).expect("utf8 stdout");
    assert!(direct_stdout.contains("### XeDeek Engine Benchmark"));
    assert!(direct_stdout.contains("| `pp32` |"));
    assert!(direct_stdout.contains("| `tg8@d0` |"));
    assert!(direct_stdout.contains("| `tg8@d32` |"));

    let direct_saved: Value =
        serde_json::from_str(&fs::read_to_string(&direct_json_out).expect("read direct json"))
            .expect("parse direct json");
    assert_eq!(direct_saved["schema_version"], BENCH_SCHEMA_VERSION);
    assert_eq!(direct_saved["cache_mode"], "cold");
    assert_eq!(direct_saved["repetitions"], 2);
    assert_eq!(direct_saved["decode"][0]["label"], "tg8@d0");
    assert_eq!(direct_saved["decode"][1]["label"], "tg8@d32");
    assert!(direct_saved["provenance"]["xedeek_version"].is_string());

    // 2. Online `xedeek bench serve` against loopback HTTP server (--format markdown + --json-out & --format json).
    let srv = LoopbackBenchServer::start(None, None).await;
    let serve_json_out = dir.path().join("serve_bench.json");
    let url = srv.base_url();
    let serve_json_out_str = serve_json_out.to_str().expect("utf8 path").to_owned();
    let bin_path = bin.to_owned();

    let md_output = tokio::task::spawn_blocking(move || {
        StdCommand::new(&bin_path)
            .args([
                "bench",
                "serve",
                "--url",
                &url,
                "--model",
                "qwen4-35b-a3b",
                "--concurrency",
                "2",
                "--isl",
                "32",
                "--osl",
                "5",
                "--prompts",
                "4",
                "--warmup",
                "1",
                "--format",
                "markdown",
                "--json-out",
                &serve_json_out_str,
            ])
            .env_clear()
            .output()
            .expect("run xedeek bench serve markdown")
    })
    .await
    .expect("join blocking md command");
    assert!(
        md_output.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&md_output.stderr)
    );
    let md_stdout = String::from_utf8(md_output.stdout).expect("utf8 md stdout");
    assert!(md_stdout.contains("### XeDeek Online Serving Benchmark"));
    assert!(md_stdout.contains("| TTFT (ms) |"));
    assert!(md_stdout.contains("| System Output (tok/s) |"));

    let saved_serve: Value =
        serde_json::from_str(&fs::read_to_string(&serve_json_out).expect("read serve json"))
            .expect("parse serve json");
    assert_eq!(saved_serve["schema_version"], BENCH_SERVE_SCHEMA_VERSION);
    assert_eq!(saved_serve["completed_requests"], 4);
    assert_eq!(saved_serve["config"]["concurrency"], 2);
    assert_eq!(saved_serve["config"]["ignore_eos"], true);

    let url2 = srv.base_url();
    let bin_path2 = bin.to_owned();
    let json_output = tokio::task::spawn_blocking(move || {
        StdCommand::new(&bin_path2)
            .args([
                "bench",
                "serve",
                "--base-url",
                &url2,
                "--model",
                "qwen4-35b-a3b",
                "--concurrency",
                "1",
                "--isl",
                "32",
                "--osl",
                "4",
                "--prompts",
                "2",
                "--warmup",
                "0",
                "--format",
                "json",
            ])
            .env_clear()
            .output()
            .expect("run xedeek bench serve json")
    })
    .await
    .expect("join blocking json command");
    assert!(
        json_output.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&json_output.stderr)
    );
    let parsed_stdout: Value =
        serde_json::from_slice(&json_output.stdout).expect("parse json stdout");
    assert_eq!(parsed_stdout["schema_version"], BENCH_SERVE_SCHEMA_VERSION);
    assert_eq!(parsed_stdout["completed_requests"], 2);
}
