//! Deterministic loopback HTTP/1.1 integration tests for `xedeek bench` (Workstream B)
//! and `xedeek bench serve` (Workstream C).

mod common;

use std::convert::Infallible;
use std::fmt::Write as _;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use bytes::Bytes;
use clap::Parser;
use common::http::{
    check_bearer, json_response, make_client, not_found, read_json_body, sse_response,
    LoopbackHttpServer,
};
use common::{assert_contains_all, assert_json_subset, mem_sample, read_json, run_xedeek_ok};
use http_body_util::Full;
use hyper::{Method, Request, Response, StatusCode};
use serde_json::{json, Value};
use tempfile::tempdir;
use tokio::sync::Barrier;
use xedeek_cli::{
    format_bench_serve_markdown, run_bench_serve, run_bench_serve_with_memory_probe,
    BenchOutputFormat, BenchServeConfig, BenchSubcommand, CacheMode, Cli, Command,
    BENCH_SCHEMA_VERSION, BENCH_SERVE_SCHEMA_VERSION,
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
    concurrency_barrier: Option<(Arc<Barrier>, usize)>,
    barrier_entered: AtomicUsize,
    api_metrics_hits: AtomicUsize,
    require_api_key: Option<String>,
}

async fn start_bench_server(
    barrier_count: Option<usize>,
    require_api_key: Option<&str>,
) -> (LoopbackHttpServer, Arc<ServerState>) {
    let state = Arc::new(ServerState {
        recorded: Mutex::new(Vec::new()),
        in_flight: AtomicUsize::new(0),
        max_in_flight: AtomicUsize::new(0),
        concurrency_barrier: barrier_count.map(|n| (Arc::new(Barrier::new(n)), n)),
        barrier_entered: AtomicUsize::new(0),
        api_metrics_hits: AtomicUsize::new(0),
        require_api_key: require_api_key.map(str::to_owned),
    });
    let st = Arc::clone(&state);
    let srv = LoopbackHttpServer::start(move |req| handle_request(req, Arc::clone(&st))).await;
    (srv, state)
}

fn serve_cfg(
    url: &str,
    model: &str,
    concurrency: usize,
    shape: (usize, usize, usize, usize, usize),
    seed: u64,
    api_key: Option<&str>,
) -> BenchServeConfig {
    let (isl, osl, prompts, warmup, multi_turn) = shape;
    BenchServeConfig {
        base_url: url.to_owned(),
        model: model.to_owned(),
        concurrency,
        isl,
        osl,
        prompts,
        warmup,
        multi_turn,
        ignore_eos: true,
        seed,
        server_pid: None,
        timeout: Duration::from_secs(10),
        api_key: api_key.map(str::to_owned),
    }
}

async fn handle_request(
    req: Request<hyper::body::Incoming>,
    state: Arc<ServerState>,
) -> Result<Response<Full<Bytes>>, Infallible> {
    if let Some(ref expected) = state.require_api_key {
        if let Some(resp) = check_bearer(&req, expected) {
            return Ok(resp);
        }
    }

    let (method, path) = (req.method().clone(), req.uri().path().to_owned());
    if method == Method::GET && path == "/api/metrics" {
        state.api_metrics_hits.fetch_add(1, Ordering::Relaxed);
        let gib = 1024 * 1024 * 1024u64;
        return Ok(json_response(
            StatusCode::OK,
            &json!({
                "runtime": {
                    "model_name": "qwen4-35b-a3b", "max_ctx": 65536,
                    "moe_quant": "w3_gu_w4_dn", "dflash2_enabled": true,
                    "vram_used_bytes": 14 * gib, "vram_cap_bytes": 15 * gib
                },
                "hardware": {
                    "gpu_vram_total_bytes": 16 * gib, "gpu_vram_resident_bytes": 13 * gib,
                    "gpu_gtt_resident_bytes": gib, "gpu_clock_mhz": 2400, "gpu_temp_pkg_c": 58.0
                },
                "host": { "mem_used_bytes": 20 * gib }
            }),
        ));
    }
    if method != Method::POST || path != "/v1/chat/completions" {
        return Ok(not_found());
    }

    let body = read_json_body(req).await;
    let max_tokens = body["max_tokens"].as_u64().unwrap_or(4) as usize;
    let messages = body["messages"].as_array().cloned().unwrap_or_default();

    let cur = state.in_flight.fetch_add(1, Ordering::SeqCst) + 1;
    state.max_in_flight.fetch_max(cur, Ordering::SeqCst);
    if let Some((ref barrier, target)) = state.concurrency_barrier {
        if state.barrier_entered.fetch_add(1, Ordering::SeqCst) < target {
            barrier.wait().await;
        }
    }

    let cached_tokens: u64 = if messages.len() >= 3 {
        60
    } else if messages.first().and_then(|m| m["role"].as_str()) == Some("system") {
        20
    } else {
        0
    };

    state.recorded.lock().unwrap().push(RecordedChatRequest {
        model: body["model"].as_str().unwrap_or_default().to_owned(),
        stream: body["stream"].as_bool().unwrap_or(false),
        include_usage: body["stream_options"]["include_usage"]
            .as_bool()
            .unwrap_or(false),
        ignore_eos: body["ignore_eos"].as_bool(),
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
        "data: {{\"choices\":[],\"usage\":{{\"prompt_tokens\":100,\"completion_tokens\":{token_count},\"prompt_tokens_details\":{{\"cached_tokens\":{cached_tokens}}}}},\"timings\":{{\"accept_rate\":0.75,\"avg_k\":4.0,\"tokens_per_step\":3.25}}}}\n\ndata: [DONE]\n\n"
    );

    state.in_flight.fetch_sub(1, Ordering::SeqCst);
    Ok(sse_response(sse))
}

fn parse_bench(line: &str) -> (bool, xedeek_cli::BenchArgs) {
    let cli = Cli::try_parse_from(line.split_whitespace()).expect("parse bench");
    let Command::Bench(b) = cli.command else {
        panic!("expected Command::Bench")
    };
    (cli.json, b)
}

fn parse_bench_serve(line: &str) -> xedeek_cli::BenchServeArgs {
    let (_, b) = parse_bench(line);
    let Some(BenchSubcommand::Serve(s)) = b.subcommand else {
        panic!("expected Serve")
    };
    s
}

#[test]
fn cli_parses_upgraded_bench_and_bench_serve_flags_with_backward_compat() {
    let (_, b) = parse_bench(
        "xedeek bench qwen4-35b-a3b --pp 512,4096 --tg 32,128 --depth 0,512,4096 --warmup 2 --repetitions 5 --cache-mode warm --format markdown --seed 77 --mock-engine",
    );
    assert!(b.subcommand.is_none());
    assert_eq!(
        (b.model.as_deref(), b.warmup, b.repetitions, b.seed),
        (Some("qwen4-35b-a3b"), 2, 5, 77)
    );
    assert_eq!(
        (&b.prefill, &b.gen, &b.depth),
        (&vec![512, 4096], &vec![32, 128], &vec![0, 512, 4096])
    );
    assert_eq!(
        (b.cache_mode, b.effective_format(false)),
        (CacheMode::Warm, BenchOutputFormat::Markdown)
    );

    let (json_flag, bj) = parse_bench("xedeek --json bench mock --mock-engine");
    assert!(json_flag);
    assert_eq!(
        (bj.effective_format(json_flag), bj.cache_mode),
        (BenchOutputFormat::Json, CacheMode::Cold)
    );

    let bs = parse_bench_serve(
        "xedeek bench serve --url http://127.0.0.1:9000 --model qwen4-test --concurrency 4 --isl 256 --osl 64 --prompts 12 --warmup 2 --multi-turn 3 --format markdown",
    );
    assert_eq!(
        (bs.target.base_url.as_str(), bs.target.model.as_str()),
        ("http://127.0.0.1:9000", "qwen4-test")
    );
    assert_eq!(
        (bs.target.concurrency, bs.isl, bs.osl, bs.prompts),
        (4, 256, 64, 12)
    );
    assert_eq!((bs.warmup, bs.multi_turn, bs.ignore_eos), (2, 3, true));
    assert_eq!(bs.effective_format(false), BenchOutputFormat::Markdown);

    assert!(
        !parse_bench_serve("xedeek bench serve --model qwen4-test --ignore-eos=false").ignore_eos
    );
}

#[tokio::test]
async fn bench_serve_b1_and_b3_concurrent_sse_ignore_eos_metrics_and_memory() {
    let (srv_b1, st_b1) = start_bench_server(None, Some("bench-key")).await;
    let c1 = make_client(&srv_b1.base_url(), Some("bench-key"));
    let cfg1 = serve_cfg(
        &srv_b1.base_url(),
        "qwen4-35b-a3b",
        1,
        (64, 6, 3, 1, 1),
        42,
        Some("bench-key"),
    );

    let r1 = run_bench_serve(&c1, &cfg1)
        .await
        .expect("run B=1 serve bench");
    assert_eq!(
        (r1.schema_version, r1.completed_requests, r1.failed_requests),
        (BENCH_SERVE_SCHEMA_VERSION, 3, 0)
    );
    assert_eq!(
        (
            r1.total_input_tokens,
            r1.total_output_tokens,
            r1.ttft_ms.samples,
            r1.itl_ms.samples
        ),
        (300, 18, 3, 15)
    );
    assert!(
        r1.system_output_tok_s > 0.0
            && r1.system_input_tok_s > 0.0
            && r1.request_throughput_req_s > 0.0
    );
    assert_eq!(st_b1.api_metrics_hits.load(Ordering::Relaxed), 1);

    let prov = r1.server_provenance.as_ref().expect("provenance");
    assert_eq!(
        (prov.model_name.as_deref(), prov.max_ctx),
        (Some("qwen4-35b-a3b"), Some(65536))
    );
    assert_eq!(
        (prov.moe_quant.as_deref(), prov.dflash2_enabled),
        (Some("w3_gu_w4_dn"), Some(true))
    );

    let spec = r1.speculative.as_ref().expect("speculative");
    assert!((spec.accept_rate_mean - 0.75).abs() < 1e-4);
    assert!(
        (spec.avg_k_mean - 4.0).abs() < 1e-4 && (spec.tokens_per_step_mean - 3.25).abs() < 1e-4
    );

    let api_mem = r1.peak_memory.as_ref().expect("fallback memory");
    assert_eq!(api_mem.source, "api_metrics");
    assert!(
        (api_mem.peak_drm_vram_gib - 13.0).abs() < 1e-4
            && (api_mem.peak_drm_gtt_gib - 1.0).abs() < 1e-4
    );

    let rec = st_b1.recorded.lock().unwrap().clone();
    assert_eq!(
        (rec.len(), rec[0].ignore_eos, rec[0].max_tokens),
        (4, Some(true), 6)
    );
    assert!(rec[0].stream && rec[0].include_usage && rec[0].model == "qwen4-35b-a3b");

    let (srv_b3, st_b3) = start_bench_server(Some(3), None).await;
    let c3 = make_client(&srv_b3.base_url(), None);
    let cfg3 = serve_cfg(
        &srv_b3.base_url(),
        "qwen4-35b-a3b",
        3,
        (48, 5, 6, 0, 1),
        7,
        None,
    );
    let r3 = run_bench_serve_with_memory_probe(&c3, &cfg3, Arc::new(|| mem_sample(14, 1, 6)))
        .await
        .unwrap();

    assert_eq!(
        (
            r3.completed_requests,
            r3.failed_requests,
            st_b3.max_in_flight.load(Ordering::SeqCst)
        ),
        (6, 0, 3)
    );
    let pm = r3.peak_memory.as_ref().expect("proc memory");
    assert_eq!(pm.source, "proc_pid");
    assert!((pm.peak_drm_vram_gib - 14.0).abs() < 1e-4 && (pm.peak_drm_gtt_gib - 1.0).abs() < 1e-4);
    assert!((pm.peak_rss_gib - 6.0).abs() < 1e-4);

    assert_contains_all(
        &format_bench_serve_markdown(&r3),
        &["(B=3)", "14.00 / 1.00 / 6.00"],
    );
}

#[tokio::test]
async fn bench_serve_multi_turn_shares_system_prefix_and_accumulates_history() {
    let (srv, st) = start_bench_server(None, None).await;
    let client = make_client(&srv.base_url(), None);
    let cfg = serve_cfg(&srv.base_url(), "qwen4-mt", 1, (80, 4, 2, 0, 3), 123, None);

    let report = run_bench_serve(&client, &cfg)
        .await
        .expect("run multi-turn bench");
    assert_eq!(
        (
            report.completed_requests,
            report.total_input_tokens,
            report.total_cached_tokens
        ),
        (6, 600, 280)
    );
    assert!((report.prompt_cache_hit_pct - 46.67).abs() < 0.05);

    let rec = st.recorded.lock().unwrap();
    assert_eq!(rec.len(), 6);
    let s0 = rec[0].messages[0]["content"].as_str().unwrap();
    assert_eq!(rec[0].messages[0]["role"], "system");
    assert_eq!(s0, rec[1].messages[0]["content"].as_str().unwrap());
    assert_eq!(s0, rec[3].messages[0]["content"].as_str().unwrap());
    assert_eq!(
        (
            rec[0].messages.len(),
            rec[1].messages.len(),
            rec[2].messages.len()
        ),
        (2, 4, 6)
    );
    assert_eq!(rec[1].messages[2]["role"], "assistant");
}

#[tokio::test]
async fn binary_executes_direct_bench_and_bench_serve_markdown_json_and_json_out() {
    let dir = tempdir().unwrap();

    let direct_out = dir.path().join("direct_bench.json");
    let direct_stdout = run_xedeek_ok(
        "bench mock-model --pp 32 --tg 8 --depth 0,32 --warmup 1 --repetitions 2 --cache-mode cold --format markdown --mock-engine",
        Some(&direct_out),
    )
    .await;
    assert_contains_all(
        &direct_stdout,
        &[
            "### XeDeek Engine Benchmark",
            "| `pp32` |",
            "| `tg8@d0` |",
            "| `tg8@d32` |",
        ],
    );

    let direct_saved = read_json(&direct_out);
    assert_json_subset(
        &direct_saved,
        &json!({
            "schema_version": BENCH_SCHEMA_VERSION,
            "cache_mode": "cold",
            "repetitions": 2,
            "decode": [{"label": "tg8@d0"}, {"label": "tg8@d32"}]
        }),
    );
    assert!(direct_saved["provenance"]["xedeek_version"].is_string());

    let (srv, _st) = start_bench_server(None, None).await;
    let url = srv.base_url();
    let serve_out = dir.path().join("serve_bench.json");
    let md_stdout = run_xedeek_ok(
        &format!("bench serve --url {url} --model qwen4-35b-a3b --concurrency 2 --isl 32 --osl 5 --prompts 4 --warmup 1 --format markdown"),
        Some(&serve_out),
    )
    .await;
    assert_contains_all(
        &md_stdout,
        &[
            "### XeDeek Online Serving Benchmark",
            "| TTFT (ms) |",
            "| System Output (tok/s) |",
        ],
    );

    assert_json_subset(
        &read_json(&serve_out),
        &json!({
            "schema_version": BENCH_SERVE_SCHEMA_VERSION,
            "completed_requests": 4,
            "config": {"concurrency": 2, "ignore_eos": true}
        }),
    );

    let json_stdout = run_xedeek_ok(
        &format!("bench serve --base-url {url} --model qwen4-35b-a3b --concurrency 1 --isl 32 --osl 4 --prompts 2 --warmup 0 --format json"),
        None,
    )
    .await;
    let parsed: Value = serde_json::from_str(&json_stdout).unwrap();
    assert_json_subset(
        &parsed,
        &json!({"schema_version": BENCH_SERVE_SCHEMA_VERSION, "completed_requests": 2}),
    );
}
