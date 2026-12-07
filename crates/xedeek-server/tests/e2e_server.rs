//! End-to-end HTTP + SSE integration tests for `xedeek-server` using a
//! deterministic mock [`InferenceEngine`] over a real loopback TCP listener.

use std::net::SocketAddr;
use std::sync::Arc;

use async_trait::async_trait;
use serde_json::{json, Map, Value};
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::{mpsc, oneshot};
use tokio_util::sync::CancellationToken;
use xedeek_core::{DaemonConfig, ModelRegistry, ModelSpec};
use xedeek_hf::tokenizer::BpeTokenizer;
use xedeek_runtime::telemetry::{HardwareCostMetrics, ModelRuntimeInfo};
use xedeek_server::{
    serve_daemon_tcp, ConfigLoader, DaemonState, GenMetrics, GenerateRequest, InferenceEngine,
    InferenceError, LifecycleProgressEvent, LoadRequest, RunnerBackend, RunnerControl, RunnerExit,
    RunnerSpawnRequest, SessionConfig, SpawnedRunner, TokenBatch,
};

struct HoldExitControl {
    _exit_tx: std::sync::Mutex<Option<oneshot::Sender<RunnerExit>>>,
}

#[async_trait]
impl RunnerControl for HoldExitControl {
    async fn enter_idle(&self) -> Result<(), InferenceError> {
        Ok(())
    }

    async fn shutdown(&self, _force: bool) -> Result<(), InferenceError> {
        let _ = self._exit_tx.lock().unwrap().take();
        Ok(())
    }
}

struct StaticRunnerBackend {
    engine: Arc<dyn InferenceEngine>,
    tok: Arc<BpeTokenizer>,
    session_cfg: SessionConfig,
}

#[async_trait]
impl RunnerBackend for StaticRunnerBackend {
    async fn spawn_runner(
        &self,
        _req: RunnerSpawnRequest,
        _progress_tx: mpsc::Sender<LifecycleProgressEvent>,
    ) -> Result<SpawnedRunner, InferenceError> {
        let (exit_tx, exit_rx) = oneshot::channel::<RunnerExit>();
        Ok(SpawnedRunner {
            runner_pid: None,
            engine: Arc::clone(&self.engine),
            tokenizer: Arc::clone(&self.tok),
            runtime_info: self.engine.runtime_info(),
            session_cfg: self.session_cfg.clone(),
            load_ms: 1.0,
            exit_rx,
            control: Arc::new(HoldExitControl {
                _exit_tx: std::sync::Mutex::new(Some(exit_tx)),
            }),
        })
    }
}

async fn start_loaded_daemon(
    model_id: &str,
    engine: Arc<dyn InferenceEngine>,
    tok: Arc<BpeTokenizer>,
    session_cfg: SessionConfig,
) -> (
    SocketAddr,
    Arc<DaemonState>,
    tokio::task::JoinHandle<std::io::Result<()>>,
    tokio::task::JoinHandle<()>,
) {
    let daemon_cfg = DaemonConfig {
        host: "127.0.0.1".into(),
        port: 0,
        max_batch_size: session_cfg.max_batch_size,
        fail_fast_on_full: session_cfg.fail_fast_on_full,
        ..DaemonConfig::default()
    };
    let mut reg = ModelRegistry::new();
    reg.insert(model_id, ModelSpec::new("mock-model")).unwrap();
    let loader: ConfigLoader = {
        let d = daemon_cfg.clone();
        let r = reg.clone();
        Arc::new(move || Ok((d.clone(), r.clone())))
    };
    let backend = Arc::new(StaticRunnerBackend {
        engine,
        tok,
        session_cfg,
    });
    let (state, actor_task) = DaemonState::start(daemon_cfg, reg, backend, loader);
    let (tx, _rx) = mpsc::channel(8);
    state
        .lifecycle()
        .load(
            LoadRequest {
                model_id: model_id.into(),
                ..LoadRequest::default()
            },
            tx,
        )
        .await
        .unwrap();

    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let server_handle = tokio::spawn(serve_daemon_tcp(listener, Arc::clone(&state)));
    (addr, state, server_handle, actor_task)
}

fn byte_level_char(b: u8) -> String {
    let cp = match b {
        33..=126 | 161..=172 | 174..=255 => u32::from(b),
        _ => {
            let mut extra = 0u32;
            for v in 0..b {
                if !matches!(v, 33..=126 | 161..=172 | 174..=255) {
                    extra += 1;
                }
            }
            256 + extra
        }
    };
    char::from_u32(cp).unwrap().to_string()
}

fn make_test_tokenizer() -> Arc<BpeTokenizer> {
    let mut vocab = Map::new();
    for b in 0..=255u8 {
        vocab.insert(byte_level_char(b), json!(b));
    }
    let added = json!([
        {"id": 300, "content": "<|endoftext|>", "special": true},
        {"id": 301, "content": "<|im_start|>", "special": true},
        {"id": 302, "content": "<|im_end|>", "special": true},
        {"id": 303, "content": "<think>", "special": false},
        {"id": 304, "content": "</think>", "special": false}
    ]);
    let tok = BpeTokenizer::from_json_value(json!({
        "model": { "type": "BPE", "vocab": vocab, "merges": [] },
        "added_tokens": added
    }))
    .unwrap();
    Arc::new(tok)
}

struct MockEngine {
    tok: Arc<BpeTokenizer>,
    reply_text: String,
    append_eos: bool,
}

#[async_trait]
impl InferenceEngine for MockEngine {
    fn runtime_info(&self) -> ModelRuntimeInfo {
        ModelRuntimeInfo {
            model_name: "mock-qwen3.8".into(),
            max_ctx: 4096,
            hot_cap: 16,
            num_experts: 128,
            moe_quant: "w3a16_g64".into(),
            vram_used_bytes: 1_000_000,
            vram_cap_bytes: 16_000_000,
            dflash2_enabled: true,
        }
    }

    async fn generate(
        &self,
        req: GenerateRequest,
        tx: mpsc::Sender<TokenBatch>,
        cancel: CancellationToken,
    ) -> Result<GenMetrics, InferenceError> {
        let mut ids = self.tok.encode(&self.reply_text).unwrap();
        if self.append_eos && req.eos_id >= 0 {
            ids.push(req.eos_id);
        }
        let max_len = ids.len().min(req.max_tokens);
        ids.truncate(max_len);

        let mut emitted = Vec::new();
        for chunk in ids.chunks(2) {
            if cancel.is_cancelled() {
                return Ok(GenMetrics {
                    generated: emitted,
                    cancelled: true,
                    ..Default::default()
                });
            }
            emitted.extend_from_slice(chunk);
            let _ = tx.send(TokenBatch::from_tokens(chunk.to_vec())).await;
            tokio::task::yield_now().await;
        }

        Ok(GenMetrics {
            generated: emitted,
            cached_tokens: 4,
            prefill_ms: 10.0,
            decode_ms: 25.0,
            tok_s: 120.0,
            verify_rounds: 3,
            spec_proposed_tokens: 9,
            spec_accepted_tokens: 7,
            accept_rate: 7.0 / 9.0,
            avg_k: 3.0,
            tokens_per_step: 3.33,
            ms_per_step: 8.33,
            cache_tier: 2,
            route_wait_ms: 2.0,
            cpu_cold_ms: 8.0,
            host_ram_gb_s: 32.0,
            draft_ms: 4.0,
            lm_head_ms: 1.5,
            commit_ms: 0.5,
            hw: HardwareCostMetrics {
                nvme_read_bytes: 2048,
                ddr5_read_bytes: 1_000_000,
                pcie_h2d_bytes: 4096,
                pcie_d2h_bytes: 512,
                vram_read_bytes: 8_000_000,
                gpu_joules: 1.25,
                cpu_utime_ms: 10.0,
                cpu_stime_ms: 2.0,
                cpu_nivcsw: 1,
                cpu_dominated_layers_pct: 25.0,
                itl_p95_ms: 12.0,
                max_stall_ms: 15.0,
                batch_cold_dedup_ratio: 1.25,
                eplb_hits_before_eviction: 9.5,
                spin_wait_fallback_rate: 0.1,
                ..Default::default()
            },
            ..Default::default()
        })
    }
}

async fn http_request(
    addr: std::net::SocketAddr,
    method: &str,
    path: &str,
    body: Option<&str>,
) -> (u16, String, String) {
    let mut stream = TcpStream::connect(addr).await.unwrap();
    let req = if let Some(b) = body {
        format!(
            "{method} {path} HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{b}",
            b.len()
        )
    } else {
        format!("{method} {path} HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
    };
    stream.write_all(req.as_bytes()).await.unwrap();

    let mut raw = Vec::new();
    stream.read_to_end(&mut raw).await.unwrap();
    let text = String::from_utf8_lossy(&raw).into_owned();
    let (head, body_part) = text.split_once("\r\n\r\n").unwrap();
    let status_line = head.lines().next().unwrap();
    let status: u16 = status_line
        .split_whitespace()
        .nth(1)
        .unwrap()
        .parse()
        .unwrap();
    (status, head.to_owned(), body_part.to_owned())
}

fn decode_chunked_if_needed(headers: &str, body: &str) -> String {
    if !headers
        .to_ascii_lowercase()
        .contains("transfer-encoding: chunked")
    {
        return body.to_owned();
    }
    let mut out = String::new();
    let mut rest = body;
    while let Some((len_line, after)) = rest.split_once("\r\n") {
        let len_hex = len_line.split(';').next().unwrap().trim();
        let Ok(sz) = usize::from_str_radix(len_hex, 16) else {
            break;
        };
        if sz == 0 {
            break;
        }
        out.push_str(&after[..sz]);
        rest = &after[sz + 2..];
    }
    out
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn end_to_end_http_and_sse_with_mock_engine() {
    let tok = make_test_tokenizer();
    let engine = Arc::new(MockEngine {
        tok: Arc::clone(&tok),
        reply_text: "<think>\nplan\n</think>\n\nHello 世界!".into(),
        append_eos: true,
    });
    let (addr, state, server_handle, actor_task) = start_loaded_daemon(
        "mock-qwen3.8",
        engine,
        tok,
        SessionConfig {
            max_ctx: 4096,
            ..Default::default()
        },
    )
    .await;

    let (st_health, _, body_health) = http_request(addr, "GET", "/health", None).await;
    assert_eq!(st_health, 200);
    let h_json: Value = serde_json::from_str(&body_health).unwrap();
    assert_eq!(h_json["status"], "ok");

    let (st_root, _, body_root) = http_request(addr, "GET", "/", None).await;
    assert_eq!(st_root, 200);
    assert!(body_root.contains("XeDeek Observability"));

    let (st_models, _, body_models) = http_request(addr, "GET", "/v1/models", None).await;
    assert_eq!(st_models, 200);
    let m_json: Value = serde_json::from_str(&body_models).unwrap();
    assert_eq!(m_json["data"][0]["id"], "mock-qwen3.8");

    let non_stream_req = json!({
        "model": "mock-qwen3.8",
        "messages": [{"role": "user", "content": "hi"}],
        "temperature": 0.0,
        "stream": false
    })
    .to_string();
    let (st_ns, _, body_ns) =
        http_request(addr, "POST", "/v1/chat/completions", Some(&non_stream_req)).await;
    assert_eq!(st_ns, 200);
    let ns_json: Value = serde_json::from_str(&body_ns).unwrap();
    assert_eq!(ns_json["object"], "chat.completion");
    assert_eq!(ns_json["choices"][0]["finish_reason"], "stop");
    assert_eq!(
        ns_json["choices"][0]["message"]["reasoning_content"],
        "plan\n"
    );
    assert_eq!(ns_json["choices"][0]["message"]["content"], "Hello 世界!");
    assert_eq!(
        ns_json["usage"]["prompt_tokens_details"]["cached_tokens"],
        4
    );
    assert_eq!(ns_json["timings"]["hw"]["ddr5_read_bytes"], 1_000_000);
    assert_eq!(ns_json["timings"]["hw"]["vram_read_bytes"], 8_000_000);
    assert_eq!(ns_json["timings"]["hw"]["cpu_dominated_layers_pct"], 25.0);

    let (st_dash, _, body_dash) = http_request(addr, "GET", "/dashboard", None).await;
    assert_eq!(st_dash, 200);
    assert!(body_dash.contains("XeDeek Observability"));

    let (st_bad, _, body_bad) =
        http_request(addr, "POST", "/v1/chat/completions", Some("{not-json")).await;
    assert_eq!(st_bad, 400);
    let bad_json: Value = serde_json::from_str(&body_bad).unwrap();
    assert_eq!(bad_json["error"]["code"], "invalid_json");

    let stop_req = json!({
        "model": "mock-qwen3.8",
        "messages": [{"role": "user", "content": "hi"}],
        "stop": ["世界"],
        "stream": false
    })
    .to_string();
    let (st_stop, _, body_stop) =
        http_request(addr, "POST", "/v1/chat/completions", Some(&stop_req)).await;
    assert_eq!(st_stop, 200);
    let stop_json: Value = serde_json::from_str(&body_stop).unwrap();
    assert_eq!(stop_json["choices"][0]["finish_reason"], "stop");
    assert_eq!(stop_json["choices"][0]["message"]["content"], "Hello ");

    let stream_req = json!({
        "model": "mock-qwen3.8",
        "messages": [{"role": "user", "content": "hi"}],
        "stream": true,
        "stream_options": { "include_usage": true }
    })
    .to_string();
    let (st_sse, hdr_sse, raw_sse) =
        http_request(addr, "POST", "/v1/chat/completions", Some(&stream_req)).await;
    assert_eq!(st_sse, 200);
    assert!(hdr_sse.to_ascii_lowercase().contains("text/event-stream"));
    let sse_body = decode_chunked_if_needed(&hdr_sse, &raw_sse);

    let mut streamed_reasoning = String::new();
    let mut streamed_content = String::new();
    let mut saw_done = false;
    let mut saw_usage = false;
    for line in sse_body.lines() {
        let Some(data) = line.strip_prefix("data: ") else {
            continue;
        };
        if data == "[DONE]" {
            saw_done = true;
            continue;
        }
        let chunk: Value = serde_json::from_str(data).unwrap();
        if chunk.get("usage").is_some() {
            saw_usage = true;
        }
        if let Some(delta) = chunk["choices"].get(0).and_then(|c| c.get("delta")) {
            if let Some(r) = delta.get("reasoning_content").and_then(Value::as_str) {
                streamed_reasoning.push_str(r);
            }
            if let Some(c) = delta.get("content").and_then(Value::as_str) {
                streamed_content.push_str(c);
            }
        }
    }
    assert!(saw_done);
    assert!(saw_usage);
    assert_eq!(streamed_reasoning, "plan\n");
    assert_eq!(streamed_content, "Hello 世界!");

    let (st_metrics, hdr_metrics, body_metrics) = http_request(addr, "GET", "/metrics", None).await;
    assert_eq!(st_metrics, 200);
    assert!(
        hdr_metrics
            .to_ascii_lowercase()
            .contains("content-type: application/openmetrics-text; version=1.0.0; charset=utf-8"),
        "expected OpenMetrics Content-Type header, got:\n{hdr_metrics}"
    );
    assert!(body_metrics
        .contains("xedeek_requests_total{model=\"mock-qwen3.8\",finish_reason=\"stop\"} 3"));
    assert!(body_metrics.contains("xedeek_http_rejections_total{code=\"400\"} 1"));
    assert!(
        body_metrics.contains("xedeek_time_to_first_token_seconds_count{model=\"mock-qwen3.8\"} 3")
    );
    assert!(
        body_metrics.contains("xedeek_inter_token_latency_seconds_count{model=\"mock-qwen3.8\"}")
    );
    assert!(body_metrics.contains("xedeek_request_prompt_tokens_count{model=\"mock-qwen3.8\"} 3"));
    assert!(
        body_metrics.contains("xedeek_request_generation_tokens_count{model=\"mock-qwen3.8\"} 3")
    );
    assert!(
        body_metrics.contains("xedeek_spec_accept_length_total{model=\"mock-qwen3.8\",len=\"0\"}")
    );
    assert!(body_metrics.contains("xedeek_kv_cache_usage_ratio{model=\"mock-qwen3.8\"} 0"));
    assert!(body_metrics.contains("xedeek_vram_read_bytes_total 16000000"));
    assert!(body_metrics.contains("xedeek_cpu_dominated_layers_pct 25"));

    let (st_api, _, body_api) = http_request(addr, "GET", "/api/metrics", None).await;
    assert_eq!(st_api, 200);
    let api_json: Value = serde_json::from_str(&body_api).unwrap();
    assert_eq!(api_json["prewarm_complete"], true);
    assert_eq!(api_json["requests"]["total"], 3);
    assert_eq!(api_json["recent_requests"].as_array().unwrap().len(), 3);
    assert_eq!(api_json["physics"]["cpu_dominated_layers_pct"], 25.0);
    assert_eq!(api_json["physics"]["max_stall_ms"], 15.0);
    assert_eq!(api_json["recent_requests"][0]["hw"]["pcie_h2d_bytes"], 4096);

    state.trigger_shutdown();
    server_handle.await.unwrap().unwrap();
    actor_task.await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn tool_calls_sse_and_non_streaming() {
    let tok = make_test_tokenizer();
    let engine = Arc::new(MockEngine {
        tok: Arc::clone(&tok),
        reply_text: "Checking.\n<tool_call>\n{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Tokyo\"}}\n</tool_call>".into(),
        append_eos: true,
    });
    let (addr, state, server_handle, actor_task) = start_loaded_daemon(
        "mock-tools",
        engine,
        tok,
        SessionConfig {
            max_ctx: 4096,
            ..Default::default()
        },
    )
    .await;

    let req = json!({
        "model": "mock-tools",
        "messages": [{"role": "user", "content": "Weather?"}],
        "tools": [{"type": "function", "function": {"name": "get_weather"}}],
        "stream": false
    })
    .to_string();
    let (st, _, body) = http_request(addr, "POST", "/v1/chat/completions", Some(&req)).await;
    assert_eq!(st, 200);
    let j: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(j["choices"][0]["finish_reason"], "tool_calls");
    assert_eq!(j["choices"][0]["message"]["content"], "Checking.");
    assert_eq!(
        j["choices"][0]["message"]["tool_calls"][0]["function"]["name"],
        "get_weather"
    );

    let sse_req = json!({
        "model": "mock-tools",
        "messages": [{"role": "user", "content": "Weather?"}],
        "tools": [{"type": "function", "function": {"name": "get_weather"}}],
        "stream": true
    })
    .to_string();
    let (st_s, hdr_s, raw_s) =
        http_request(addr, "POST", "/v1/chat/completions", Some(&sse_req)).await;
    assert_eq!(st_s, 200);
    let sse_body = decode_chunked_if_needed(&hdr_s, &raw_s);
    let mut saw_tool_call = false;
    let mut saw_finish_tool_calls = false;
    for line in sse_body.lines() {
        let Some(data) = line.strip_prefix("data: ") else {
            continue;
        };
        if data == "[DONE]" {
            continue;
        }
        let chunk: Value = serde_json::from_str(data).unwrap();
        if let Some(c0) = chunk["choices"].get(0) {
            if c0["delta"].get("tool_calls").is_some() {
                saw_tool_call = true;
            }
            if c0["finish_reason"] == "tool_calls" {
                saw_finish_tool_calls = true;
            }
        }
    }
    assert!(saw_tool_call);
    assert!(saw_finish_tool_calls);

    state.trigger_shutdown();
    server_handle.await.unwrap().unwrap();
    actor_task.await.unwrap();
}

struct BarrierMockEngine {
    entered: tokio::sync::mpsc::Sender<()>,
    release: Arc<tokio::sync::Notify>,
}

#[async_trait]
impl InferenceEngine for BarrierMockEngine {
    fn runtime_info(&self) -> ModelRuntimeInfo {
        ModelRuntimeInfo {
            model_name: "mock-cb".into(),
            max_ctx: 4096,
            ..Default::default()
        }
    }

    async fn generate(
        &self,
        _req: GenerateRequest,
        tx: mpsc::Sender<TokenBatch>,
        _cancel: CancellationToken,
    ) -> Result<GenMetrics, InferenceError> {
        let _ = self.entered.send(()).await;
        self.release.notified().await;
        let _ = tx.send(TokenBatch::from_tokens(vec![65])).await;
        Ok(GenMetrics {
            generated: vec![65],
            ..Default::default()
        })
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn ready_endpoint_and_503_fail_fast_overflow() {
    let tok = make_test_tokenizer();
    let (entered_tx, mut entered_rx) = mpsc::channel(4);
    let release = Arc::new(tokio::sync::Notify::new());
    let engine = Arc::new(BarrierMockEngine {
        entered: entered_tx,
        release: Arc::clone(&release),
    });
    let (addr, state, server_handle, actor_task) = start_loaded_daemon(
        "mock-cb",
        engine,
        tok,
        SessionConfig {
            max_ctx: 4096,
            max_batch_size: 2,
            fail_fast_on_full: true,
            ..Default::default()
        },
    )
    .await;

    // Ready state reports 200 with max_batch_size and available_slots.
    let (st_rdy, _, body_rdy) = http_request(addr, "GET", "/ready", None).await;
    assert_eq!(st_rdy, 200);
    let rdy_json: Value = serde_json::from_str(&body_rdy).unwrap();
    assert_eq!(rdy_json["status"], "ready");
    assert_eq!(rdy_json["max_batch_size"], 2);
    assert_eq!(rdy_json["available_slots"], 2);

    // Unloaded state returns 503 on /ready and /v1/chat/completions while /health stays 200.
    state.lifecycle().unload(false).await.unwrap();
    let (st_not_rdy, _, _) = http_request(addr, "GET", "/ready", None).await;
    assert_eq!(st_not_rdy, 503);
    let (st_health, _, _) = http_request(addr, "GET", "/health", None).await;
    assert_eq!(st_health, 200);
    let body = json!({
        "model": "mock-cb",
        "messages": [{"role": "user", "content": "hi"}],
        "stream": false
    })
    .to_string();
    let (st_rej_nr, _, body_nr) =
        http_request(addr, "POST", "/v1/chat/completions", Some(&body)).await;
    assert_eq!(st_rej_nr, 503);
    let nr_json: Value = serde_json::from_str(&body_nr).unwrap();
    assert_eq!(nr_json["error"]["code"], "no_model_loaded");

    // Reload model and fill both batch slots deterministically.
    let (tx, _rx) = mpsc::channel(8);
    state
        .lifecycle()
        .load(
            LoadRequest {
                model_id: "mock-cb".into(),
                ..LoadRequest::default()
            },
            tx,
        )
        .await
        .unwrap();
    let b1 = body.clone();
    let b2 = body.clone();
    let req1 =
        tokio::spawn(
            async move { http_request(addr, "POST", "/v1/chat/completions", Some(&b1)).await },
        );
    let req2 =
        tokio::spawn(
            async move { http_request(addr, "POST", "/v1/chat/completions", Some(&b2)).await },
        );
    entered_rx.recv().await.unwrap();
    entered_rx.recv().await.unwrap();

    let (st_full_rdy, _, body_full_rdy) = http_request(addr, "GET", "/ready", None).await;
    assert_eq!(st_full_rdy, 200);
    let full_json: Value = serde_json::from_str(&body_full_rdy).unwrap();
    assert_eq!(full_json["available_slots"], 0);

    // 3rd request overflows immediately with 503 + Retry-After: 1.
    let (st_ovf, hdr_ovf, body_ovf) =
        http_request(addr, "POST", "/v1/chat/completions", Some(&body)).await;
    assert_eq!(st_ovf, 503);
    assert!(hdr_ovf.to_ascii_lowercase().contains("retry-after: 1"));
    let ovf_json: Value = serde_json::from_str(&body_ovf).unwrap();
    assert_eq!(ovf_json["error"]["code"], "server_busy");

    // Multimodal request with invalid image URL must also be rejected with 503 BEFORE image parsing.
    let mm_body = json!({
        "messages": [{
            "role": "user",
            "content": [
                { "type": "image_url", "image_url": { "url": "https://example.com/disallowed.png" } }
            ]
        }]
    })
    .to_string();
    let (st_mm_ovf, _, body_mm_ovf) =
        http_request(addr, "POST", "/v1/chat/completions", Some(&mm_body)).await;
    assert_eq!(st_mm_ovf, 503);
    let mm_ovf_json: Value = serde_json::from_str(&body_mm_ovf).unwrap();
    assert_eq!(mm_ovf_json["error"]["code"], "server_busy");

    // Overflow rejections must be accounted under HTTP 503 (not 429).
    let (st_prom, _, prom_body) = http_request(addr, "GET", "/metrics", None).await;
    assert_eq!(st_prom, 200);
    assert!(
        prom_body.contains(r#"xedeek_http_rejections_total{code="503"} 2"#),
        "expected 503 rejection counter = 2, got:\n{prom_body}"
    );
    assert!(
        prom_body.contains(r#"xedeek_http_rejections_total{code="429"} 0"#),
        "expected 429 rejection counter = 0, got:\n{prom_body}"
    );

    // Release both active requests and verify clean completion.
    release.notify_waiters();
    let (st1, _, _) = req1.await.unwrap();
    let (st2, _, _) = req2.await.unwrap();
    assert_eq!(st1, 200);
    assert_eq!(st2, 200);

    state.trigger_shutdown();
    server_handle.await.unwrap().unwrap();
    actor_task.await.unwrap();
}

struct FailingEngine;

#[async_trait]
impl InferenceEngine for FailingEngine {
    fn runtime_info(&self) -> ModelRuntimeInfo {
        ModelRuntimeInfo {
            model_name: "failing-mock".into(),
            max_ctx: 2048,
            ..Default::default()
        }
    }

    async fn generate(
        &self,
        _req: GenerateRequest,
        _tx: mpsc::Sender<TokenBatch>,
        _cancel: CancellationToken,
    ) -> Result<GenMetrics, InferenceError> {
        Err(InferenceError::Execution(
            "/private/host/weights/secret-model: device lost".into(),
        ))
    }
}

#[tokio::test]
async fn strict_openai_validation_sanitized_500_and_cors_policy() {
    let tok = make_test_tokenizer();
    let engine = Arc::new(FailingEngine);
    let (addr, state, server_handle, actor_task) =
        start_loaded_daemon("failing-mock", engine, tok, SessionConfig::default()).await;

    // 1. Malformed OpenAI parameters must return HTTP 400 (never silently coerced).
    let bad_temp_type = r#"{"messages":[{"role":"user","content":"hi"}],"temperature":"hot"}"#;
    let (st, _, _) = http_request(addr, "POST", "/v1/chat/completions", Some(bad_temp_type)).await;
    assert_eq!(st, 400);

    let bad_temp_neg = r#"{"messages":[{"role":"user","content":"hi"}],"temperature":-0.5}"#;
    let (st, _, _) = http_request(addr, "POST", "/v1/chat/completions", Some(bad_temp_neg)).await;
    assert_eq!(st, 400);

    let bad_max_tokens = r#"{"messages":[{"role":"user","content":"hi"}],"max_tokens":-5}"#;
    let (st, _, _) = http_request(addr, "POST", "/v1/chat/completions", Some(bad_max_tokens)).await;
    assert_eq!(st, 400);

    let bad_top_p = r#"{"messages":[{"role":"user","content":"hi"}],"top_p":2.0}"#;
    let (st, _, _) = http_request(addr, "POST", "/v1/chat/completions", Some(bad_top_p)).await;
    assert_eq!(st, 400);

    // 2. Internal execution error returns HTTP 500 with sanitized message (no host path leak).
    let ok_req = r#"{"messages":[{"role":"user","content":"hi"}]}"#;
    let (st_err, _, body_err) =
        http_request(addr, "POST", "/v1/chat/completions", Some(ok_req)).await;
    assert_eq!(st_err, 500);
    assert!(!body_err.contains("/private/host/weights/secret-model"));
    let err_json: Value = serde_json::from_str(&body_err).unwrap();
    assert_eq!(err_json["error"]["message"], "Internal inference error");

    // 3. CORS policy defaults to permissive on loopback and same-origin on wildcard hosts.
    assert_eq!(
        xedeek_server::CorsPolicy::from_host_and_origins("127.0.0.1", None),
        xedeek_server::CorsPolicy::AllowAll
    );
    assert_eq!(
        xedeek_server::CorsPolicy::from_host_and_origins("::1", None),
        xedeek_server::CorsPolicy::AllowAll
    );
    assert_eq!(
        xedeek_server::CorsPolicy::from_host_and_origins("0.0.0.0", None),
        xedeek_server::CorsPolicy::SameOrigin
    );
    assert_eq!(
        xedeek_server::CorsPolicy::from_host_and_origins("0.0.0.0", Some("*")),
        xedeek_server::CorsPolicy::AllowAll
    );
    assert_eq!(
        xedeek_server::CorsPolicy::from_host_and_origins(
            "0.0.0.0",
            Some("https://app.example.com")
        ),
        xedeek_server::CorsPolicy::RestrictOrigins(vec![axum::http::HeaderValue::from_static(
            "https://app.example.com"
        )])
    );

    state.trigger_shutdown();
    server_handle.await.unwrap().unwrap();
    actor_task.await.unwrap();
}

struct RecordingEosEngine {
    seen_eos_ids: std::sync::Mutex<Vec<i32>>,
    seen_sys_prefixes: std::sync::Mutex<Vec<usize>>,
}

#[async_trait]
impl InferenceEngine for RecordingEosEngine {
    fn runtime_info(&self) -> ModelRuntimeInfo {
        ModelRuntimeInfo {
            model_name: "mock-eos".into(),
            max_ctx: 4096,
            ..Default::default()
        }
    }

    async fn generate(
        &self,
        req: GenerateRequest,
        tx: mpsc::Sender<TokenBatch>,
        _cancel: CancellationToken,
    ) -> Result<GenMetrics, InferenceError> {
        self.seen_eos_ids.lock().unwrap().push(req.eos_id);
        self.seen_sys_prefixes
            .lock()
            .unwrap()
            .push(req.cache_plan.sys_prefix_len);
        // Emit two ASCII tokens followed by tokenizer EOS token (302 = <|im_end|>).
        let tokens = vec![65, 66, 302];
        let _ = tx.send(TokenBatch::from_tokens(tokens.clone())).await;
        Ok(GenMetrics {
            generated: tokens,
            prefill_ms: 5.0,
            decode_ms: 10.0,
            ..Default::default()
        })
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn ignore_eos_sets_negative_one_and_preserves_prefix_checkpoints() {
    let tok = make_test_tokenizer();
    let engine = Arc::new(RecordingEosEngine {
        seen_eos_ids: std::sync::Mutex::new(Vec::new()),
        seen_sys_prefixes: std::sync::Mutex::new(Vec::new()),
    });
    let (addr, state, server_handle, actor_task) = start_loaded_daemon(
        "mock-eos",
        Arc::clone(&engine) as Arc<dyn InferenceEngine>,
        tok,
        SessionConfig {
            max_ctx: 4096,
            ..Default::default()
        },
    )
    .await;

    let normal_req = json!({
        "model": "mock-eos",
        "messages": [
            {"role": "system", "content": "You are a concise assistant."},
            {"role": "user", "content": "hi"}
        ],
        "max_tokens": 8,
        "stream": false
    })
    .to_string();
    let (st1, _, body1) =
        http_request(addr, "POST", "/v1/chat/completions", Some(&normal_req)).await;
    assert_eq!(st1, 200);
    let j1: Value = serde_json::from_str(&body1).unwrap();
    assert_eq!(j1["choices"][0]["finish_reason"], "stop");

    let ignore_eos_req = json!({
        "model": "mock-eos",
        "messages": [
            {"role": "system", "content": "You are a concise assistant."},
            {"role": "user", "content": "hi"}
        ],
        "max_tokens": 8,
        "ignore_eos": true,
        "stream": false
    })
    .to_string();
    let (st2, _, body2) =
        http_request(addr, "POST", "/v1/chat/completions", Some(&ignore_eos_req)).await;
    assert_eq!(st2, 200);
    let j2: Value = serde_json::from_str(&body2).unwrap();
    assert_eq!(j2["choices"][0]["finish_reason"], "length");

    // Non-boolean ignore_eos must fail strict boundary validation with HTTP 400.
    let bad_ignore_eos = r#"{"messages":[{"role":"user","content":"hi"}],"ignore_eos":"yes"}"#;
    let (st_bad, _, _) =
        http_request(addr, "POST", "/v1/chat/completions", Some(bad_ignore_eos)).await;
    assert_eq!(st_bad, 400);

    let eos_ids = engine.seen_eos_ids.lock().unwrap().clone();
    assert_eq!(eos_ids, vec![302, -1]);
    let sys_prefixes = engine.seen_sys_prefixes.lock().unwrap().clone();
    assert!(sys_prefixes[0] > 0);
    assert_eq!(sys_prefixes[0], sys_prefixes[1]);

    state.trigger_shutdown();
    server_handle.await.unwrap().unwrap();
    actor_task.await.unwrap();
}

struct GatedPrefillEngine {
    entered: mpsc::Sender<usize>,
    release: Arc<tokio::sync::Notify>,
    call_idx: std::sync::atomic::AtomicUsize,
    reported_prefill_ms: f64,
}

#[async_trait]
impl InferenceEngine for GatedPrefillEngine {
    fn runtime_info(&self) -> ModelRuntimeInfo {
        ModelRuntimeInfo {
            model_name: "mock-ttft".into(),
            max_ctx: 4096,
            ..Default::default()
        }
    }

    async fn generate(
        &self,
        _req: GenerateRequest,
        tx: mpsc::Sender<TokenBatch>,
        _cancel: CancellationToken,
    ) -> Result<GenMetrics, InferenceError> {
        let idx = self
            .call_idx
            .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
        let _ = self.entered.send(idx).await;
        self.release.notified().await;
        let _ = tx.send(TokenBatch::from_tokens(vec![65, 66])).await;
        Ok(GenMetrics {
            generated: vec![65, 66],
            prefill_ms: self.reported_prefill_ms,
            decode_ms: 2.0,
            ..Default::default()
        })
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn ttft_ms_tracks_arrival_to_first_token_distinct_from_compute_prefill() {
    let tok = make_test_tokenizer();
    let (entered_tx, mut entered_rx) = mpsc::channel(4);
    let release = Arc::new(tokio::sync::Notify::new());
    // Report a distinctive compute prefill_ms (42.5 ms) vs real arrival-to-first-token timing.
    let engine = Arc::new(GatedPrefillEngine {
        entered: entered_tx,
        release: Arc::clone(&release),
        call_idx: std::sync::atomic::AtomicUsize::new(0),
        reported_prefill_ms: 42.5,
    });
    let (addr, state, server_handle, actor_task) = start_loaded_daemon(
        "mock-ttft",
        engine,
        tok,
        SessionConfig {
            max_ctx: 4096,
            max_batch_size: 1,
            max_queued_requests: 4,
            fail_fast_on_full: false,
            ..Default::default()
        },
    )
    .await;

    // 1. Non-streaming request: release immediately once entered; ttft_ms must be actual
    // arrival-to-first-token wall time (distinct from reported compute prefill_ms = 42.5),
    // while prefill_ms remains 42.5.
    let ns_body = json!({
        "model": "mock-ttft",
        "messages": [{"role": "user", "content": "fast"}],
        "stream": false
    })
    .to_string();
    let ns_task = tokio::spawn(async move {
        http_request(addr, "POST", "/v1/chat/completions", Some(&ns_body)).await
    });
    assert_eq!(entered_rx.recv().await, Some(0));
    release.notify_one();
    let (st_ns, _, raw_ns) = ns_task.await.unwrap();
    assert_eq!(st_ns, 200);
    let ns_json: Value = serde_json::from_str(&raw_ns).unwrap();
    let ns_prefill_ms = ns_json["timings"]["prefill_ms"].as_f64().unwrap();
    let ns_ttft_ms = ns_json["timings"]["ttft_ms"].as_f64().unwrap();
    assert!((ns_prefill_ms - 42.5).abs() < 1e-6);
    assert!(ns_ttft_ms > 0.0);
    assert!(
        (ns_ttft_ms - 42.5).abs() > 1.0,
        "ttft_ms ({ns_ttft_ms}) should measure arrival-to-first-token, not copy prefill_ms (42.5)"
    );

    // 2. Queued SSE request behind an active slot: request 1 occupies the single slot while
    // request 2 (SSE with include_usage) arrives and waits in the queue.
    let blocker_body = json!({
        "model": "mock-ttft",
        "messages": [{"role": "user", "content": "blocker"}],
        "stream": false
    })
    .to_string();
    let queued_sse_body = json!({
        "model": "mock-ttft",
        "messages": [{"role": "user", "content": "queued"}],
        "stream": true,
        "stream_options": { "include_usage": true }
    })
    .to_string();
    let blocker_task = tokio::spawn(async move {
        http_request(addr, "POST", "/v1/chat/completions", Some(&blocker_body)).await
    });
    assert_eq!(entered_rx.recv().await, Some(1));

    let queued_task = tokio::spawn(async move {
        http_request(addr, "POST", "/v1/chat/completions", Some(&queued_sse_body)).await
    });
    // Wait deterministically until the second request is admitted to the queue.
    while state.queued_requests() == 0 {
        tokio::task::yield_now().await;
    }
    release.notify_one();
    assert_eq!(entered_rx.recv().await, Some(2));
    release.notify_one();

    let (st_b, _, _) = blocker_task.await.unwrap();
    assert_eq!(st_b, 200);
    let (st_q, hdr_q, raw_q) = queued_task.await.unwrap();
    assert_eq!(st_q, 200);
    let sse_body = decode_chunked_if_needed(&hdr_q, &raw_q);
    let usage_chunk: Value = sse_body
        .lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .filter(|d| *d != "[DONE]")
        .filter_map(|d| serde_json::from_str::<Value>(d).ok())
        .find(|v| v.get("timings").is_some())
        .expect("SSE response must emit timings chunk");
    let q_wait_ms = usage_chunk["timings"]["queue_wait_ms"].as_f64().unwrap();
    let q_ttft_ms = usage_chunk["timings"]["ttft_ms"].as_f64().unwrap();
    let q_prefill_ms = usage_chunk["timings"]["prefill_ms"].as_f64().unwrap();
    assert!(
        q_wait_ms > 0.0,
        "queued request must record queue_wait_ms > 0"
    );
    assert!(
        q_ttft_ms >= q_wait_ms,
        "user-perceived ttft_ms ({q_ttft_ms}) must include queue_wait_ms ({q_wait_ms})"
    );
    assert!((q_prefill_ms - 42.5).abs() < 1e-6);

    // Prometheus must record 3 distinct TTFT observations and 3 compute prefill observations (sum = 3 * 0.0425 = 0.1275s).
    let (st_m, _, prom) = http_request(addr, "GET", "/metrics", None).await;
    assert_eq!(st_m, 200);
    assert!(prom.contains("xedeek_time_to_first_token_seconds_count{model=\"mock-ttft\"} 3"));
    assert!(prom.contains("xedeek_request_prefill_time_seconds_count{model=\"mock-ttft\"} 3"));
    assert!(prom.contains("xedeek_request_prefill_time_seconds_sum{model=\"mock-ttft\"} 0.1275"));

    state.trigger_shutdown();
    server_handle.await.unwrap().unwrap();
    actor_task.await.unwrap();
}

struct RecordingCompletionEngine {
    tok: Arc<BpeTokenizer>,
    reply_text: String,
    seen_prompt_ids: std::sync::Mutex<Vec<Vec<i32>>>,
    seen_eos_ids: std::sync::Mutex<Vec<i32>>,
}

#[async_trait]
impl InferenceEngine for RecordingCompletionEngine {
    fn runtime_info(&self) -> ModelRuntimeInfo {
        ModelRuntimeInfo {
            model_name: "mock-raw".into(),
            max_ctx: 4096,
            ..Default::default()
        }
    }

    async fn generate(
        &self,
        req: GenerateRequest,
        tx: mpsc::Sender<TokenBatch>,
        cancel: CancellationToken,
    ) -> Result<GenMetrics, InferenceError> {
        self.seen_prompt_ids
            .lock()
            .unwrap()
            .push(req.prompt_ids.clone());
        self.seen_eos_ids.lock().unwrap().push(req.eos_id);

        let mut ids = self.tok.encode(&self.reply_text).unwrap();
        // Always append tokenizer EOS (302 = <|im_end|>) so ignore_eos vs normal stop is observable.
        ids.push(302);
        ids.truncate(ids.len().min(req.max_tokens));

        let mut emitted = Vec::new();
        for chunk in ids.chunks(2) {
            if cancel.is_cancelled() {
                return Ok(GenMetrics {
                    generated: emitted,
                    cancelled: true,
                    ..Default::default()
                });
            }
            emitted.extend_from_slice(chunk);
            let _ = tx.send(TokenBatch::from_tokens(chunk.to_vec())).await;
            tokio::task::yield_now().await;
        }

        Ok(GenMetrics {
            generated: emitted,
            cached_tokens: 4,
            prefill_ms: 8.5,
            decode_ms: 16.0,
            tok_s: 140.0,
            ..Default::default()
        })
    }
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn completions_non_streaming_and_streaming_raw_prompt_without_chat_template() {
    let tok = make_test_tokenizer();
    let engine = Arc::new(RecordingCompletionEngine {
        tok: Arc::clone(&tok),
        reply_text: "<think>raw</think> Hello 世界!".into(),
        seen_prompt_ids: std::sync::Mutex::new(Vec::new()),
        seen_eos_ids: std::sync::Mutex::new(Vec::new()),
    });
    let (addr, state, server_handle, actor_task) = start_loaded_daemon(
        "mock-raw",
        Arc::clone(&engine) as Arc<dyn InferenceEngine>,
        Arc::clone(&tok),
        SessionConfig {
            max_ctx: 4096,
            ..Default::default()
        },
    )
    .await;

    let raw_prompt = "Question: 2 + 2 =\nAnswer:";
    let expected_prompt_ids = tok.encode(raw_prompt).unwrap();

    // 1. Non-streaming /v1/completions: raw prompt tokens (no chat template), verbatim raw output.
    let ns_req = json!({
        "model": "mock-raw",
        "prompt": raw_prompt,
        "temperature": 0.0,
        "max_tokens": 64,
        "stream": false
    })
    .to_string();
    let (st_ns, _, body_ns) = http_request(addr, "POST", "/v1/completions", Some(&ns_req)).await;
    assert_eq!(st_ns, 200);
    let ns_json: Value = serde_json::from_str(&body_ns).unwrap();
    assert!(ns_json["id"].as_str().unwrap().starts_with("cmpl-"));
    assert_eq!(ns_json["object"], "text_completion");
    assert_eq!(ns_json["model"], "mock-raw");
    assert_eq!(ns_json["choices"][0]["index"], 0);
    assert!(ns_json["choices"][0]["logprobs"].is_null());
    assert_eq!(
        ns_json["choices"][0]["text"],
        "<think>raw</think> Hello 世界!"
    );
    assert_eq!(ns_json["choices"][0]["finish_reason"], "stop");
    assert_eq!(ns_json["usage"]["prompt_tokens"], expected_prompt_ids.len());
    assert_eq!(
        ns_json["usage"]["prompt_tokens_details"]["cached_tokens"],
        4
    );
    assert!(ns_json["timings"]["ttft_ms"].as_f64().unwrap() > 0.0);

    // 2. Single-element array prompt + stop sequence.
    let arr_stop_req = json!({
        "model": "mock-raw",
        "prompt": ["Hello"],
        "stop": "世界",
        "stream": false
    })
    .to_string();
    let (st_stop, _, body_stop) =
        http_request(addr, "POST", "/v1/completions", Some(&arr_stop_req)).await;
    assert_eq!(st_stop, 200);
    let stop_json: Value = serde_json::from_str(&body_stop).unwrap();
    assert_eq!(stop_json["object"], "text_completion");
    assert_eq!(stop_json["choices"][0]["text"], "<think>raw</think> Hello ");
    assert_eq!(stop_json["choices"][0]["finish_reason"], "stop");

    // 3. Streaming /v1/completions with stream_options.include_usage = true.
    let sse_req = json!({
        "model": "mock-raw",
        "prompt": raw_prompt,
        "stream": true,
        "stream_options": { "include_usage": true }
    })
    .to_string();
    let (st_sse, hdr_sse, raw_sse) =
        http_request(addr, "POST", "/v1/completions", Some(&sse_req)).await;
    assert_eq!(st_sse, 200);
    assert!(hdr_sse.to_ascii_lowercase().contains("text/event-stream"));
    let sse_body = decode_chunked_if_needed(&hdr_sse, &raw_sse);
    let data_lines: Vec<&str> = sse_body
        .lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .collect();
    assert_eq!(data_lines.last().copied(), Some("[DONE]"));

    let chunks: Vec<Value> = data_lines
        .iter()
        .copied()
        .filter(|d| *d != "[DONE]")
        .map(|d| serde_json::from_str(d).unwrap())
        .collect();
    assert!(chunks.len() >= 3);
    assert!(chunks.iter().all(|c| {
        c["object"] == "text_completion" && c["id"].as_str().unwrap().starts_with("cmpl-")
    }));

    let streamed_text: String = chunks
        .iter()
        .filter_map(|c| c["choices"].get(0).and_then(|ch| ch["text"].as_str()))
        .collect();
    assert_eq!(streamed_text, "<think>raw</think> Hello 世界!");
    assert!(chunks
        .iter()
        .filter_map(|c| c["choices"].get(0))
        .all(|ch| ch["index"] == 0 && ch["logprobs"].is_null()));

    let finish_chunk = &chunks[chunks.len() - 2];
    assert_eq!(finish_chunk["choices"][0]["finish_reason"], "stop");
    let usage_chunk = &chunks[chunks.len() - 1];
    assert_eq!(usage_chunk["choices"], json!([]));
    assert_eq!(
        usage_chunk["usage"]["prompt_tokens"],
        expected_prompt_ids.len()
    );
    assert_eq!(
        usage_chunk["usage"]["prompt_tokens_details"]["cached_tokens"],
        4
    );
    assert!(usage_chunk["timings"]["ttft_ms"].as_f64().unwrap() > 0.0);

    // Verify exact raw token IDs reached InferenceEngine without any chat-template tokens.
    let seen_prompts = engine.seen_prompt_ids.lock().unwrap().clone();
    assert_eq!(seen_prompts[0], expected_prompt_ids);
    assert_eq!(seen_prompts[1], tok.encode("Hello").unwrap());
    assert_eq!(seen_prompts[2], expected_prompt_ids);
    assert!(!seen_prompts[0].contains(&301)); // <|im_start|> must NOT be injected

    // Verify OpenMetrics /metrics recorded all 3 /v1/completions requests.
    let (st_m, _, prom) = http_request(addr, "GET", "/metrics", None).await;
    assert_eq!(st_m, 200);
    assert!(prom.contains("xedeek_requests_total{model=\"mock-raw\",finish_reason=\"stop\"} 3"));
    assert!(prom.contains("xedeek_time_to_first_token_seconds_count{model=\"mock-raw\"} 3"));
    assert!(prom.contains("xedeek_request_prompt_tokens_count{model=\"mock-raw\"} 3"));

    state.trigger_shutdown();
    server_handle.await.unwrap().unwrap();
    actor_task.await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn completions_ignore_eos_validation_errors_and_sanitized_500() {
    let tok = make_test_tokenizer();
    let engine = Arc::new(RecordingCompletionEngine {
        tok: Arc::clone(&tok),
        reply_text: "AB".into(),
        seen_prompt_ids: std::sync::Mutex::new(Vec::new()),
        seen_eos_ids: std::sync::Mutex::new(Vec::new()),
    });
    let (addr, state, server_handle, actor_task) = start_loaded_daemon(
        "mock-raw",
        Arc::clone(&engine) as Arc<dyn InferenceEngine>,
        Arc::clone(&tok),
        SessionConfig {
            max_ctx: 4096,
            ..Default::default()
        },
    )
    .await;

    // Normal request stops on EOS (302), ignore_eos forwards -1 and reports finish_reason = "length".
    let normal_req = json!({"prompt": "hi", "max_tokens": 8}).to_string();
    let (st1, _, body1) = http_request(addr, "POST", "/v1/completions", Some(&normal_req)).await;
    assert_eq!(st1, 200);
    let j1: Value = serde_json::from_str(&body1).unwrap();
    assert_eq!(j1["choices"][0]["finish_reason"], "stop");

    let ignore_eos_req = json!({"prompt": "hi", "max_tokens": 8, "ignore_eos": true}).to_string();
    let (st2, _, body2) =
        http_request(addr, "POST", "/v1/completions", Some(&ignore_eos_req)).await;
    assert_eq!(st2, 200);
    let j2: Value = serde_json::from_str(&body2).unwrap();
    assert_eq!(j2["choices"][0]["finish_reason"], "length");
    assert_eq!(*engine.seen_eos_ids.lock().unwrap(), vec![302, -1]);

    // Boundary validation rejections must return HTTP 400.
    let (st_bad_json, _, _) = http_request(addr, "POST", "/v1/completions", Some("{bad")).await;
    assert_eq!(st_bad_json, 400);
    let (st_empty, _, _) =
        http_request(addr, "POST", "/v1/completions", Some(r#"{"prompt":""}"#)).await;
    assert_eq!(st_empty, 400);
    let (st_batch, _, _) = http_request(
        addr,
        "POST",
        "/v1/completions",
        Some(r#"{"prompt":["a","b"]}"#),
    )
    .await;
    assert_eq!(st_batch, 400);
    let (st_echo, _, _) = http_request(
        addr,
        "POST",
        "/v1/completions",
        Some(r#"{"prompt":"hi","echo":true}"#),
    )
    .await;
    assert_eq!(st_echo, 400);
    let (st_temp, _, _) = http_request(
        addr,
        "POST",
        "/v1/completions",
        Some(r#"{"prompt":"hi","temperature":-0.5}"#),
    )
    .await;
    assert_eq!(st_temp, 400);
    let (st_top_p, _, _) = http_request(
        addr,
        "POST",
        "/v1/completions",
        Some(r#"{"prompt":"hi","top_p":1.5}"#),
    )
    .await;
    assert_eq!(st_top_p, 400);
    let (st_min_p, _, _) = http_request(
        addr,
        "POST",
        "/v1/completions",
        Some(r#"{"prompt":"hi","min_p":1.2}"#),
    )
    .await;
    assert_eq!(st_min_p, 400);
    let (st_max_tok, _, _) = http_request(
        addr,
        "POST",
        "/v1/completions",
        Some(r#"{"prompt":"hi","max_tokens":0}"#),
    )
    .await;
    assert_eq!(st_max_tok, 400);

    state.trigger_shutdown();
    server_handle.await.unwrap().unwrap();
    actor_task.await.unwrap();

    // Sanitized HTTP 500 & SSE error chunk on internal execution failure (no path leaks).
    let (fail_addr, fail_state, fail_srv, fail_actor) = start_loaded_daemon(
        "failing-mock",
        Arc::new(FailingEngine),
        tok,
        SessionConfig::default(),
    )
    .await;
    let (st_500, _, body_500) = http_request(
        fail_addr,
        "POST",
        "/v1/completions",
        Some(r#"{"prompt":"hi"}"#),
    )
    .await;
    assert_eq!(st_500, 500);
    assert!(!body_500.contains("/private/host/weights/secret-model"));
    let err_json: Value = serde_json::from_str(&body_500).unwrap();
    assert_eq!(err_json["error"]["message"], "Internal inference error");

    let (st_sse_err, hdr_sse_err, raw_sse_err) = http_request(
        fail_addr,
        "POST",
        "/v1/completions",
        Some(r#"{"prompt":"hi","stream":true}"#),
    )
    .await;
    assert_eq!(st_sse_err, 200);
    let sse_err_body = decode_chunked_if_needed(&hdr_sse_err, &raw_sse_err);
    assert!(!sse_err_body.contains("/private/host/weights/secret-model"));
    assert!(sse_err_body.contains("Internal inference error"));

    fail_state.trigger_shutdown();
    fail_srv.await.unwrap().unwrap();
    fail_actor.await.unwrap();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn completions_ttft_ms_tracks_arrival_to_first_token_and_queue_wait() {
    let tok = make_test_tokenizer();
    let (entered_tx, mut entered_rx) = mpsc::channel(4);
    let release = Arc::new(tokio::sync::Notify::new());
    let engine = Arc::new(GatedPrefillEngine {
        entered: entered_tx,
        release: Arc::clone(&release),
        call_idx: std::sync::atomic::AtomicUsize::new(0),
        reported_prefill_ms: 42.5,
    });
    let (addr, state, server_handle, actor_task) = start_loaded_daemon(
        "mock-ttft",
        engine,
        tok,
        SessionConfig {
            max_ctx: 4096,
            max_batch_size: 1,
            max_queued_requests: 4,
            fail_fast_on_full: false,
            ..Default::default()
        },
    )
    .await;

    let ns_body = json!({"model": "mock-ttft", "prompt": "fast", "stream": false}).to_string();
    let ns_task =
        tokio::spawn(
            async move { http_request(addr, "POST", "/v1/completions", Some(&ns_body)).await },
        );
    assert_eq!(entered_rx.recv().await, Some(0));
    release.notify_one();
    let (st_ns, _, raw_ns) = ns_task.await.unwrap();
    assert_eq!(st_ns, 200);
    let ns_json: Value = serde_json::from_str(&raw_ns).unwrap();
    let ns_prefill_ms = ns_json["timings"]["prefill_ms"].as_f64().unwrap();
    let ns_ttft_ms = ns_json["timings"]["ttft_ms"].as_f64().unwrap();
    assert!((ns_prefill_ms - 42.5).abs() < 1e-6);
    assert!(ns_ttft_ms > 0.0);
    assert!((ns_ttft_ms - 42.5).abs() > 1.0);

    let blocker_body =
        json!({"model": "mock-ttft", "prompt": "blocker", "stream": false}).to_string();
    let queued_sse_body = json!({
        "model": "mock-ttft",
        "prompt": "queued",
        "stream": true,
        "stream_options": { "include_usage": true }
    })
    .to_string();
    let blocker_task = tokio::spawn(async move {
        http_request(addr, "POST", "/v1/completions", Some(&blocker_body)).await
    });
    assert_eq!(entered_rx.recv().await, Some(1));

    let queued_task = tokio::spawn(async move {
        http_request(addr, "POST", "/v1/completions", Some(&queued_sse_body)).await
    });
    while state.queued_requests() == 0 {
        tokio::task::yield_now().await;
    }
    release.notify_one();
    assert_eq!(entered_rx.recv().await, Some(2));
    release.notify_one();

    let (st_b, _, _) = blocker_task.await.unwrap();
    assert_eq!(st_b, 200);
    let (st_q, hdr_q, raw_q) = queued_task.await.unwrap();
    assert_eq!(st_q, 200);
    let sse_body = decode_chunked_if_needed(&hdr_q, &raw_q);
    let usage_chunk: Value = sse_body
        .lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .filter(|d| *d != "[DONE]")
        .filter_map(|d| serde_json::from_str::<Value>(d).ok())
        .find(|v| v.get("timings").is_some())
        .expect("SSE response must emit timings chunk");
    let q_wait_ms = usage_chunk["timings"]["queue_wait_ms"].as_f64().unwrap();
    let q_ttft_ms = usage_chunk["timings"]["ttft_ms"].as_f64().unwrap();
    let q_prefill_ms = usage_chunk["timings"]["prefill_ms"].as_f64().unwrap();
    assert!(q_wait_ms > 0.0);
    assert!(q_ttft_ms >= q_wait_ms);
    assert!((q_prefill_ms - 42.5).abs() < 1e-6);

    let (st_m, _, prom) = http_request(addr, "GET", "/metrics", None).await;
    assert_eq!(st_m, 200);
    assert!(prom.contains("xedeek_time_to_first_token_seconds_count{model=\"mock-ttft\"} 3"));
    assert!(prom.contains("xedeek_request_prefill_time_seconds_count{model=\"mock-ttft\"} 3"));
    assert!(prom.contains("xedeek_request_prefill_time_seconds_sum{model=\"mock-ttft\"} 0.1275"));

    state.trigger_shutdown();
    server_handle.await.unwrap().unwrap();
    actor_task.await.unwrap();
}

struct LogprobAndFormatMockEngine {
    tok: Arc<BpeTokenizer>,
    seen_formats: Arc<std::sync::Mutex<Vec<xedeek_server::ResponseFormatMode>>>,
    seen_logprobs: Arc<std::sync::Mutex<Vec<Option<u8>>>>,
}

#[async_trait]
impl InferenceEngine for LogprobAndFormatMockEngine {
    fn runtime_info(&self) -> ModelRuntimeInfo {
        ModelRuntimeInfo {
            model_name: "mock-logprob".into(),
            max_ctx: 2048,
            ..Default::default()
        }
    }

    async fn generate(
        &self,
        req: GenerateRequest,
        tx: mpsc::Sender<TokenBatch>,
        _cancel: CancellationToken,
    ) -> Result<GenMetrics, InferenceError> {
        self.seen_formats
            .lock()
            .unwrap()
            .push(req.sampling.response_format.clone());
        self.seen_logprobs
            .lock()
            .unwrap()
            .push(req.sampling.logprobs);

        let reply = match req.sampling.response_format {
            xedeek_server::ResponseFormatMode::JsonObject => r#"{"ok":true}"#,
            xedeek_server::ResponseFormatMode::JsonSchema(_) => r#"{"answer":42,"ok":true}"#,
            xedeek_server::ResponseFormatMode::Text => "Hi",
        };
        let mut ids = self.tok.encode(reply).unwrap();
        let top_k = req.sampling.logprobs.map(usize::from);

        for &tok_id in &ids {
            let mut logits = vec![-2.0f32; 256];
            logits[tok_id as usize] = 4.0;
            logits[b'?' as usize] = 1.0;
            logits[b'!' as usize] = 0.0;
            let logprobs = top_k.map_or_else(Vec::new, |k| {
                vec![xedeek_runtime::sampler::compute_token_logprob(
                    &logits,
                    tok_id as u32,
                    k,
                )]
            });
            let _ = tx
                .send(TokenBatch {
                    tokens: vec![tok_id],
                    logprobs,
                })
                .await;
            tokio::task::yield_now().await;
        }
        if req.eos_id >= 0 {
            ids.push(req.eos_id);
            let _ = tx.send(TokenBatch::from_tokens(vec![req.eos_id])).await;
        }
        Ok(GenMetrics {
            generated: ids,
            prefill_ms: 4.0,
            decode_ms: 6.0,
            tok_s: 200.0,
            ..Default::default()
        })
    }
}

#[tokio::test]
async fn logprobs_and_response_format_end_to_end_http_and_sse() {
    let tok = make_test_tokenizer();
    let seen_formats = Arc::new(std::sync::Mutex::new(Vec::new()));
    let seen_logprobs = Arc::new(std::sync::Mutex::new(Vec::new()));
    let engine: Arc<dyn InferenceEngine> = Arc::new(LogprobAndFormatMockEngine {
        tok: Arc::clone(&tok),
        seen_formats: Arc::clone(&seen_formats),
        seen_logprobs: Arc::clone(&seen_logprobs),
    });
    let (addr, state, server_handle, actor_task) =
        start_loaded_daemon("mock-logprob", engine, tok, SessionConfig::default()).await;

    // 1. Validation errors (HTTP 400).
    let (st, _, raw) = http_request(
        addr,
        "POST",
        "/v1/chat/completions",
        Some(r#"{"messages":[{"role":"user","content":"hi"}],"top_logprobs":2}"#),
    )
    .await;
    assert_eq!(st, 400);
    let err: Value = serde_json::from_str(&raw).unwrap();
    assert_eq!(err["error"]["code"], "invalid_logprobs");

    let (st, _, raw) = http_request(
        addr,
        "POST",
        "/v1/chat/completions",
        Some(r#"{"messages":[{"role":"user","content":"hi"}],"logprobs":true,"top_logprobs":21}"#),
    )
    .await;
    assert_eq!(st, 400);
    let err: Value = serde_json::from_str(&raw).unwrap();
    assert_eq!(err["error"]["code"], "invalid_logprobs");

    // Missing `json_schema` payload, empty `name`, non-object `schema`, and invalid schema -> HTTP 400.
    let (st, _, raw) = http_request(
        addr,
        "POST",
        "/v1/chat/completions",
        Some(r#"{"messages":[{"role":"user","content":"hi"}],"response_format":{"type":"json_schema"}}"#),
    )
    .await;
    assert_eq!(st, 400);
    let err: Value = serde_json::from_str(&raw).unwrap();
    assert_eq!(err["error"]["code"], "invalid_response_format");

    let (st, _, raw) = http_request(
        addr,
        "POST",
        "/v1/chat/completions",
        Some(r#"{"messages":[{"role":"user","content":"hi"}],"response_format":{"type":"json_schema","json_schema":{"name":"   ","schema":{"type":"object"}}}}"#),
    )
    .await;
    assert_eq!(st, 400);
    let err: Value = serde_json::from_str(&raw).unwrap();
    assert_eq!(err["error"]["code"], "invalid_response_format");

    let (st, _, raw) = http_request(
        addr,
        "POST",
        "/v1/chat/completions",
        Some(r#"{"messages":[{"role":"user","content":"hi"}],"response_format":{"type":"json_schema","json_schema":{"name":"bad_schema","schema":[1,2,3]}}}"#),
    )
    .await;
    assert_eq!(st, 400);
    let err: Value = serde_json::from_str(&raw).unwrap();
    assert_eq!(err["error"]["code"], "invalid_response_format");

    let (st, _, raw) = http_request(
        addr,
        "POST",
        "/v1/chat/completions",
        Some(r##"{"messages":[{"role":"user","content":"hi"}],"response_format":{"type":"json_schema","json_schema":{"name":"bad_ref","schema":{"$ref":"#/$defs/DoesNotExist"}}}}"##),
    )
    .await;
    assert_eq!(st, 400);
    let err: Value = serde_json::from_str(&raw).unwrap();
    assert_eq!(err["error"]["code"], "invalid_response_format");

    let (st, _, raw) = http_request(
        addr,
        "POST",
        "/v1/completions",
        Some(r#"{"prompt":"hi","logprobs":25}"#),
    )
    .await;
    assert_eq!(st, 400);
    let err: Value = serde_json::from_str(&raw).unwrap();
    assert_eq!(err["error"]["code"], "invalid_logprobs");

    // 2. Chat completions non-streaming with logprobs + top_logprobs=2.
    let (st, _, raw) = http_request(
        addr,
        "POST",
        "/v1/chat/completions",
        Some(r#"{"model":"mock-logprob","messages":[{"role":"user","content":"hi"}],"logprobs":true,"top_logprobs":2,"stream":false}"#),
    )
    .await;
    assert_eq!(st, 200);
    let v: Value = serde_json::from_str(&raw).unwrap();
    assert_eq!(v["choices"][0]["message"]["content"], "Hi");
    let content_lps = v["choices"][0]["logprobs"]["content"].as_array().unwrap();
    assert_eq!(content_lps.len(), 2);
    assert_eq!(content_lps[0]["token"], "H");
    assert_eq!(content_lps[0]["bytes"], json!([72]));
    assert!(content_lps[0]["logprob"].as_f64().unwrap() <= 0.0);
    assert_eq!(content_lps[0]["top_logprobs"].as_array().unwrap().len(), 2);
    assert_eq!(content_lps[0]["top_logprobs"][0]["token"], "H");
    assert_eq!(content_lps[0]["top_logprobs"][1]["token"], "?");
    assert_eq!(content_lps[1]["token"], "i");
    assert_eq!(content_lps[1]["bytes"], json!([105]));

    // 3. Chat completions SSE streaming with logprobs + json_object forwarding.
    let (st, hdr, raw) = http_request(
        addr,
        "POST",
        "/v1/chat/completions",
        Some(r#"{"model":"mock-logprob","messages":[{"role":"user","content":"hi"}],"logprobs":true,"top_logprobs":2,"response_format":{"type":"json_object"},"stream":true}"#),
    )
    .await;
    assert_eq!(st, 200);
    let sse = decode_chunked_if_needed(&hdr, &raw);
    let chat_sse_lps: Vec<Value> = sse
        .lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .filter(|d| *d != "[DONE]")
        .filter_map(|d| serde_json::from_str::<Value>(d).ok())
        .filter_map(|v| v["choices"][0]["logprobs"]["content"].as_array().cloned())
        .flatten()
        .collect();
    assert_eq!(chat_sse_lps.len(), r#"{"ok":true}"#.len());
    assert_eq!(chat_sse_lps[0]["token"], "{");
    assert_eq!(chat_sse_lps[0]["top_logprobs"].as_array().unwrap().len(), 2);

    // 3b. Chat completions non-streaming with valid `json_schema` forwarding.
    let expected_schema = json!({
        "type": "object",
        "properties": {
            "answer": { "type": "integer" },
            "ok": { "type": "boolean" }
        },
        "required": ["answer", "ok"],
        "additionalProperties": false
    });
    let schema_req_body = json!({
        "model": "mock-logprob",
        "messages": [{"role": "user", "content": "hi"}],
        "response_format": {
            "type": "json_schema",
            "json_schema": {
                "name": "answer_payload",
                "description": "Structured answer",
                "strict": true,
                "schema": expected_schema
            }
        },
        "stream": false
    });
    let (st, _, raw) = http_request(
        addr,
        "POST",
        "/v1/chat/completions",
        Some(&schema_req_body.to_string()),
    )
    .await;
    assert_eq!(st, 200);
    let v: Value = serde_json::from_str(&raw).unwrap();
    assert_eq!(
        v["choices"][0]["message"]["content"],
        r#"{"answer":42,"ok":true}"#
    );

    // 4. Legacy /v1/completions non-streaming with logprobs=2.
    let (st, _, raw) = http_request(
        addr,
        "POST",
        "/v1/completions",
        Some(r#"{"model":"mock-logprob","prompt":"hello","logprobs":2,"stream":false}"#),
    )
    .await;
    assert_eq!(st, 200);
    let v: Value = serde_json::from_str(&raw).unwrap();
    assert_eq!(v["choices"][0]["text"], "Hi");
    let lp = &v["choices"][0]["logprobs"];
    assert_eq!(lp["tokens"], json!(["H", "i"]));
    assert_eq!(lp["text_offset"], json!([0, 1]));
    assert_eq!(lp["token_logprobs"].as_array().unwrap().len(), 2);
    assert_eq!(lp["top_logprobs"].as_array().unwrap().len(), 2);
    assert!(lp["top_logprobs"][0].get("H").is_some());
    assert!(lp["top_logprobs"][0].get("?").is_some());

    // 5. Legacy /v1/completions SSE streaming with logprobs=2.
    let (st, hdr, raw) = http_request(
        addr,
        "POST",
        "/v1/completions",
        Some(r#"{"model":"mock-logprob","prompt":"hello","logprobs":2,"stream":true}"#),
    )
    .await;
    assert_eq!(st, 200);
    let sse = decode_chunked_if_needed(&hdr, &raw);
    let text_lp_chunks: Vec<Value> = sse
        .lines()
        .filter_map(|l| l.strip_prefix("data: "))
        .filter(|d| *d != "[DONE]")
        .filter_map(|d| serde_json::from_str::<Value>(d).ok())
        .filter(|v| v["choices"][0]["logprobs"].is_object())
        .map(|v| v["choices"][0]["logprobs"].clone())
        .collect();
    assert_eq!(text_lp_chunks.len(), 2);
    assert_eq!(text_lp_chunks[0]["tokens"], json!(["H"]));
    assert_eq!(text_lp_chunks[0]["text_offset"], json!([0]));
    assert_eq!(text_lp_chunks[1]["tokens"], json!(["i"]));
    assert_eq!(text_lp_chunks[1]["text_offset"], json!([1]));

    assert_eq!(
        *seen_formats.lock().unwrap(),
        vec![
            xedeek_server::ResponseFormatMode::Text,
            xedeek_server::ResponseFormatMode::JsonObject,
            xedeek_server::ResponseFormatMode::JsonSchema(expected_schema),
            xedeek_server::ResponseFormatMode::Text,
            xedeek_server::ResponseFormatMode::Text,
        ]
    );
    assert_eq!(
        *seen_logprobs.lock().unwrap(),
        vec![Some(2), Some(2), None, Some(2), Some(2)]
    );

    state.trigger_shutdown();
    server_handle.await.unwrap().unwrap();
    actor_task.await.unwrap();
}

fn generate_masked_json_object(seed: u64, vocab: &[Vec<u8>], eos_id: u32) -> String {
    let mut mask = xedeek_runtime::sampler::StructuredOutputMask::json_object(vocab, Some(eos_id))
        .expect("built-in object schema");
    let mut sampler =
        xedeek_runtime::sampler::TokenSampler::new(xedeek_runtime::sampler::SamplingParams {
            temperature: 0.9,
            top_k: 0,
            top_p: 1.0,
            repetition_penalty: 1.0,
            seed,
            ..xedeek_runtime::sampler::SamplingParams::default()
        });
    let mut state = seed.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1);
    let mut out = Vec::new();
    for step in 0..80 {
        let mut logits = vec![0.0f32; vocab.len()];
        for (i, slot) in logits.iter_mut().enumerate() {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add((i as u64) + 1);
            let u = ((state >> 33) as f32) / (u32::MAX as f32);
            *slot = u * 2.0 - 1.0;
        }
        // Bias toward closing delimiters after step 20 so random walks finish promptly.
        if step > 20 {
            for (i, piece) in vocab.iter().enumerate() {
                if matches!(piece.as_slice(), b"}" | b"]" | b"\"") {
                    logits[i] += 6.0;
                }
            }
        }
        mask.mask_logits(&mut logits);
        let tok = sampler.sample(&mut logits, &[]) as u32;
        assert!(
            mask.advance_token(tok),
            "masked sampler picked invalid token {tok}"
        );
        if tok == eos_id {
            break;
        }
        out.extend_from_slice(&vocab[tok as usize]);
    }
    String::from_utf8(out).expect("masked JSON must be valid UTF-8")
}

#[test]
fn json_object_mask_guarantees_serde_json_parseable_objects() {
    let vocab: Vec<Vec<u8>> = vec![
        b"{".to_vec(),
        b"}".to_vec(),
        b"[".to_vec(),
        b"]".to_vec(),
        b":".to_vec(),
        b",".to_vec(),
        b"\"".to_vec(),
        b" ".to_vec(),
        b"a".to_vec(),
        b"0".to_vec(),
        b"1".to_vec(),
        b"-".to_vec(),
        b".".to_vec(),
        b"e".to_vec(),
        b"true".to_vec(),
        b"false".to_vec(),
        b"null".to_vec(),
        b"\"key\":".to_vec(),
        b"\\n".to_vec(),
        b"\\u0041".to_vec(),
        b"\\uD83D\\uDE00".to_vec(),
        b"invalid\nraw".to_vec(),
        b"01".to_vec(),
        b"}junk".to_vec(),
        Vec::new(), // EOS = 24
    ];
    let eos_id = (vocab.len() - 1) as u32;

    let doc1 = generate_masked_json_object(1, &vocab, eos_id);
    let v1: Value = serde_json::from_str(&doc1).expect("doc1 must be valid RFC 8259 JSON");
    assert!(v1.is_object(), "doc1 must be JSON object: {doc1}");

    let doc2 = generate_masked_json_object(2, &vocab, eos_id);
    let v2: Value = serde_json::from_str(&doc2).expect("doc2 must be valid RFC 8259 JSON");
    assert!(v2.is_object(), "doc2 must be JSON object: {doc2}");

    let doc3 = generate_masked_json_object(3, &vocab, eos_id);
    let v3: Value = serde_json::from_str(&doc3).expect("doc3 must be valid RFC 8259 JSON");
    assert!(v3.is_object(), "doc3 must be JSON object: {doc3}");

    let doc4 = generate_masked_json_object(42, &vocab, eos_id);
    let v4: Value = serde_json::from_str(&doc4).expect("doc4 must be valid RFC 8259 JSON");
    assert!(v4.is_object(), "doc4 must be JSON object: {doc4}");

    let doc5 = generate_masked_json_object(99, &vocab, eos_id);
    let v5: Value = serde_json::from_str(&doc5).expect("doc5 must be valid RFC 8259 JSON");
    assert!(v5.is_object(), "doc5 must be JSON object: {doc5}");
}
