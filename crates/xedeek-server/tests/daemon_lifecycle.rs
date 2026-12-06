//! Tier 1 integration tests for `xedeek-server` v2 daemon dual-lifetime state,
//! `LifecycleActor` state machine, data-plane HTTP status matrix across all 6 states,
//! UDS control-plane router, two-tier idle watchdog, and cache isolation across switches.

use std::collections::VecDeque;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use async_trait::async_trait;
use axum::body::Bytes;
use http_body_util::{BodyExt, Full};
use hyper::client::conn::http1;
use hyper::Request;
use hyper_util::rt::TokioIo;
use serde_json::{json, Map, Value};
use tokio::net::{TcpListener, TcpStream, UnixStream};
use tokio::sync::{mpsc, oneshot, Notify};
use tokio_util::sync::CancellationToken;
use xedeek_core::{DaemonConfig, ModelRegistry, ModelSpec};
use xedeek_hf::tokenizer::BpeTokenizer;
use xedeek_runtime::telemetry::{DaemonStateKind, ModelRuntimeInfo};
use xedeek_server::{
    bind_control_uds, serve_control_uds_listener, serve_daemon_tcp, ConfigLoader,
    DaemonModelsResponse, DaemonState, DaemonStatusResponse, GenMetrics, GenerateRequest,
    InferenceEngine, InferenceError, LifecycleProgressEvent, LoadRequest, ReloadConfigResponse,
    RunnerBackend, RunnerControl, RunnerExit, RunnerSpawnRequest, SessionConfig, SpawnedRunner,
    TokenBatch, UnloadResponse,
};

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
    char::from_u32(cp)
        .expect("valid unicode scalar")
        .to_string()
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
    .expect("build test tokenizer");
    Arc::new(tok)
}

fn make_registry() -> ModelRegistry {
    let mut reg = ModelRegistry::new();
    reg.insert("model-a", ModelSpec::new("a"))
        .expect("insert model-a");
    reg.insert("model-b", ModelSpec::new("b"))
        .expect("insert model-b");
    reg
}

fn static_config_loader(cfg: DaemonConfig, reg: ModelRegistry) -> ConfigLoader {
    Arc::new(move || Ok((cfg.clone(), reg.clone())))
}

struct MockControl {
    idle_calls: AtomicUsize,
    shutdown_calls: AtomicUsize,
    last_force: AtomicBool,
    idle_notified: Arc<Notify>,
    shutdown_gate: Mutex<Option<oneshot::Receiver<()>>>,
    shutdown_entered: Arc<Notify>,
}

impl MockControl {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            idle_calls: AtomicUsize::new(0),
            shutdown_calls: AtomicUsize::new(0),
            last_force: AtomicBool::new(false),
            idle_notified: Arc::new(Notify::new()),
            shutdown_gate: Mutex::new(None),
            shutdown_entered: Arc::new(Notify::new()),
        })
    }

    fn with_shutdown_gate(gate: oneshot::Receiver<()>) -> Arc<Self> {
        Arc::new(Self {
            idle_calls: AtomicUsize::new(0),
            shutdown_calls: AtomicUsize::new(0),
            last_force: AtomicBool::new(false),
            idle_notified: Arc::new(Notify::new()),
            shutdown_gate: Mutex::new(Some(gate)),
            shutdown_entered: Arc::new(Notify::new()),
        })
    }
}

#[async_trait]
impl RunnerControl for MockControl {
    async fn enter_idle(&self) -> Result<(), InferenceError> {
        self.idle_calls.fetch_add(1, Ordering::Relaxed);
        self.idle_notified.notify_one();
        Ok(())
    }

    async fn shutdown(&self, force: bool) -> Result<(), InferenceError> {
        self.shutdown_calls.fetch_add(1, Ordering::Relaxed);
        self.last_force.store(force, Ordering::Release);
        self.shutdown_entered.notify_one();
        let gate = self.shutdown_gate.lock().expect("gate lock").take();
        if let Some(rx) = gate {
            let _ = rx.await;
        }
        Ok(())
    }
}

struct MockEngine {
    tok: Arc<BpeTokenizer>,
    model_name: String,
    reply_text: String,
    started: Option<Arc<Notify>>,
    release: Mutex<Option<oneshot::Receiver<()>>>,
    cancelled_flag: Option<Arc<AtomicBool>>,
    cancelled_notify: Option<Arc<Notify>>,
}

impl MockEngine {
    fn fast(tok: Arc<BpeTokenizer>, model_name: &str, reply_text: &str) -> Arc<Self> {
        Arc::new(Self {
            tok,
            model_name: model_name.to_owned(),
            reply_text: reply_text.to_owned(),
            started: None,
            release: Mutex::new(None),
            cancelled_flag: None,
            cancelled_notify: None,
        })
    }

    fn blocking(
        tok: Arc<BpeTokenizer>,
        model_name: &str,
        started: Arc<Notify>,
        release: oneshot::Receiver<()>,
        cancelled_flag: Arc<AtomicBool>,
        cancelled_notify: Arc<Notify>,
    ) -> Arc<Self> {
        Arc::new(Self {
            tok,
            model_name: model_name.to_owned(),
            reply_text: "blocked-reply".into(),
            started: Some(started),
            release: Mutex::new(Some(release)),
            cancelled_flag: Some(cancelled_flag),
            cancelled_notify: Some(cancelled_notify),
        })
    }
}

#[async_trait]
impl InferenceEngine for MockEngine {
    fn runtime_info(&self) -> ModelRuntimeInfo {
        ModelRuntimeInfo {
            model_name: self.model_name.clone(),
            max_ctx: 4096,
            vram_used_bytes: 1_000_000,
            vram_cap_bytes: 16_000_000,
            ..Default::default()
        }
    }

    async fn generate(
        &self,
        req: GenerateRequest,
        tx: mpsc::Sender<TokenBatch>,
        cancel: CancellationToken,
    ) -> Result<GenMetrics, InferenceError> {
        if let Some(ref notify) = self.started {
            notify.notify_one();
        }
        let release = self.release.lock().expect("release lock").take();
        if let Some(rx) = release {
            tokio::select! {
                () = cancel.cancelled() => {
                    if let Some(ref flag) = self.cancelled_flag {
                        flag.store(true, Ordering::Release);
                    }
                    if let Some(ref notify) = self.cancelled_notify {
                        notify.notify_one();
                    }
                    return Ok(GenMetrics {
                        cancelled: true,
                        ..Default::default()
                    });
                }
                _ = rx => {}
            }
        }
        let mut ids = self.tok.encode(&self.reply_text).expect("encode reply");
        if req.eos_id >= 0 {
            ids.push(req.eos_id);
        }
        let _ = tx.send(TokenBatch::from_tokens(ids.clone())).await;
        Ok(GenMetrics {
            generated: ids,
            prefill_ms: 5.0,
            decode_ms: 10.0,
            tok_s: 100.0,
            ..Default::default()
        })
    }
}

enum SpawnPlan {
    Succeed {
        pid: Option<u32>,
        engine: Arc<dyn InferenceEngine>,
        control: Arc<MockControl>,
        exit_rx: oneshot::Receiver<RunnerExit>,
        gate: Option<(Arc<Notify>, oneshot::Receiver<()>)>,
    },
    Fail(String),
}

struct ScriptedBackend {
    tok: Arc<BpeTokenizer>,
    plans: Mutex<VecDeque<SpawnPlan>>,
}

impl ScriptedBackend {
    fn new(tok: Arc<BpeTokenizer>, plans: Vec<SpawnPlan>) -> Arc<Self> {
        Arc::new(Self {
            tok,
            plans: Mutex::new(VecDeque::from(plans)),
        })
    }
}

#[async_trait]
impl RunnerBackend for ScriptedBackend {
    async fn spawn_runner(
        &self,
        req: RunnerSpawnRequest,
        progress_tx: mpsc::Sender<LifecycleProgressEvent>,
    ) -> Result<SpawnedRunner, InferenceError> {
        let plan = self
            .plans
            .lock()
            .expect("plans lock")
            .pop_front()
            .expect("unexpected spawn_runner call");
        match plan {
            SpawnPlan::Succeed {
                pid,
                engine,
                control,
                exit_rx,
                gate,
            } => {
                let _ = progress_tx
                    .send(LifecycleProgressEvent::loading(
                        req.model_id.clone(),
                        "loading weights",
                        pid,
                    ))
                    .await;
                if let Some((entered, release)) = gate {
                    entered.notify_one();
                    let _ = release.await;
                }
                let runtime_info = engine.runtime_info();
                Ok(SpawnedRunner {
                    runner_pid: pid,
                    engine,
                    tokenizer: Arc::clone(&self.tok),
                    runtime_info,
                    session_cfg: SessionConfig {
                        max_ctx: 4096,
                        default_max_tokens: 64,
                        eos_id: 302,
                        max_batch_size: 1,
                        max_queued_requests: 4,
                        fail_fast_on_full: false,
                    },
                    load_ms: 12.5,
                    exit_rx,
                    control,
                })
            }
            SpawnPlan::Fail(msg) => Err(InferenceError::Execution(msg)),
        }
    }
}

async fn http_tcp(
    addr: std::net::SocketAddr,
    method: &str,
    path: &str,
    body: Option<&str>,
) -> (u16, Option<String>, String) {
    let stream = TcpStream::connect(addr).await.expect("connect tcp");
    let io = TokioIo::new(stream);
    let (mut sender, conn) = http1::handshake(io).await.expect("tcp handshake");
    tokio::spawn(async move {
        let _ = conn.await;
    });
    let payload = body.map_or_else(Bytes::new, |s| Bytes::from(s.to_owned()));
    let mut builder = Request::builder()
        .method(method)
        .uri(format!("http://localhost{path}"))
        .header("host", "localhost");
    if body.is_some() {
        builder = builder.header("content-type", "application/json");
    }
    let req = builder.body(Full::new(payload)).expect("build tcp req");
    let resp = sender.send_request(req).await.expect("send tcp req");
    let status = resp.status().as_u16();
    let retry_after = resp
        .headers()
        .get("retry-after")
        .and_then(|v| v.to_str().ok())
        .map(str::to_owned);
    let bytes = resp
        .into_body()
        .collect()
        .await
        .expect("read tcp body")
        .to_bytes();
    (
        status,
        retry_after,
        String::from_utf8_lossy(&bytes).into_owned(),
    )
}

async fn http_uds(sock_path: &Path, method: &str, path: &str, body: Option<&str>) -> (u16, String) {
    let stream = loop {
        match UnixStream::connect(sock_path).await {
            Ok(s) => break s,
            Err(_) => tokio::task::yield_now().await,
        }
    };
    let io = TokioIo::new(stream);
    let (mut sender, conn) = http1::handshake(io).await.expect("uds handshake");
    tokio::spawn(async move {
        let _ = conn.await;
    });
    let payload = body.map_or_else(Bytes::new, |s| Bytes::from(s.to_owned()));
    let mut builder = Request::builder()
        .method(method)
        .uri(format!("http://localhost{path}"))
        .header("host", "localhost");
    if body.is_some() {
        builder = builder.header("content-type", "application/json");
    }
    let req = builder.body(Full::new(payload)).expect("build uds req");
    let resp = sender.send_request(req).await.expect("send uds req");
    let status = resp.status().as_u16();
    let bytes = resp
        .into_body()
        .collect()
        .await
        .expect("read uds body")
        .to_bytes();
    (status, String::from_utf8_lossy(&bytes).into_owned())
}

async fn collect_progress(mut rx: mpsc::Receiver<LifecycleProgressEvent>) -> Vec<String> {
    let mut stages = Vec::new();
    while let Some(ev) = rx.recv().await {
        stages.push(ev.stage);
    }
    stages
}

async fn wait_for_state(state: &DaemonState, expected: DaemonStateKind) {
    while state.lifecycle_snapshot().state != expected {
        tokio::task::yield_now().await;
    }
}

#[tokio::test]
async fn lifecycle_state_machine_switch_unload_and_cache_reset() {
    let tok = make_test_tokenizer();
    let (_exit_tx_a, exit_rx_a) = oneshot::channel();
    let (_exit_tx_b, exit_rx_b) = oneshot::channel();
    let ctrl_a = MockControl::new();
    let ctrl_b = MockControl::new();

    let backend = ScriptedBackend::new(
        Arc::clone(&tok),
        vec![
            SpawnPlan::Succeed {
                pid: Some(41001),
                engine: MockEngine::fast(Arc::clone(&tok), "model-a", "hello from A"),
                control: Arc::clone(&ctrl_a),
                exit_rx: exit_rx_a,
                gate: None,
            },
            SpawnPlan::Succeed {
                pid: Some(41002),
                engine: MockEngine::fast(Arc::clone(&tok), "model-b", "hello from B"),
                control: Arc::clone(&ctrl_b),
                exit_rx: exit_rx_b,
                gate: None,
            },
        ],
    );

    let cfg = DaemonConfig::default();
    let reg = make_registry();
    let (daemon, actor_task) = DaemonState::start(
        cfg.clone(),
        reg.clone(),
        backend,
        static_config_loader(cfg, reg),
    );

    assert_eq!(daemon.lifecycle_snapshot().state, DaemonStateKind::Unloaded);
    assert!(daemon.active_session().is_none());

    // 1. Unloaded -> Loading(model-a) -> Ready(model-a)
    let (tx1, rx1) = mpsc::channel(16);
    let snap1 = daemon
        .lifecycle()
        .load(
            LoadRequest {
                model_id: "model-a".into(),
                force: false,
                drain_timeout_secs: None,
                spec_enabled: None,
                ..LoadRequest::default()
            },
            tx1,
        )
        .await
        .expect("load model-a");
    let stages1 = collect_progress(rx1).await;
    assert_eq!(stages1, vec!["spawning", "loading", "ready"]);
    assert_eq!(snap1.state, DaemonStateKind::Ready);
    assert_eq!(snap1.active_model.as_deref(), Some("model-a"));
    assert_eq!(snap1.runner_pid, Some(41001));

    // Populate model-a's prompt_tracker directly.
    let session_a = daemon.active_session().expect("session A active");
    assert_eq!(session_a.generation, 1);
    session_a.cache_assistant_tokens(12345, "hello from A", "", &[1, 2, 3], false);
    let lcp_a1 = session_a.record_prompt_lcp(&[10, 20, 30], 0);
    assert_eq!(lcp_a1.best_lcp, 0);
    let lcp_a2 = session_a.record_prompt_lcp(&[10, 20, 30], 0);
    assert_eq!(lcp_a2.best_lcp, 3);
    drop(session_a);

    // 2. Ready(model-a) -> Draining -> Unloading -> Loading(model-b) -> Ready(model-b)
    let (tx2, rx2) = mpsc::channel(16);
    let snap2 = daemon
        .lifecycle()
        .load(
            LoadRequest {
                model_id: "model-b".into(),
                force: false,
                drain_timeout_secs: None,
                spec_enabled: None,
                ..LoadRequest::default()
            },
            tx2,
        )
        .await
        .expect("switch to model-b");
    let stages2 = collect_progress(rx2).await;
    assert_eq!(
        stages2,
        vec!["draining", "unloading", "spawning", "loading", "ready"]
    );
    assert_eq!(snap2.state, DaemonStateKind::Ready);
    assert_eq!(snap2.active_model.as_deref(), Some("model-b"));
    assert_eq!(snap2.runner_pid, Some(41002));
    assert_eq!(ctrl_a.shutdown_calls.load(Ordering::Relaxed), 1);

    // Verify new ModelSession has fresh generation & purged RecentPromptTracker.
    let session_b = daemon.active_session().expect("session B active");
    assert_eq!(session_b.generation, 2);
    let lcp_b = session_b.record_prompt_lcp(&[10, 20, 30], 0);
    assert_eq!(lcp_b.best_lcp, 0);
    drop(session_b);

    // 3. Ready(model-b) -> Draining -> Unloading -> Unloaded
    let snap3 = daemon
        .lifecycle()
        .unload(false)
        .await
        .expect("unload model-b");
    assert_eq!(snap3.state, DaemonStateKind::Unloaded);
    assert!(snap3.active_model.is_none());
    assert!(daemon.active_session().is_none());
    assert_eq!(ctrl_b.shutdown_calls.load(Ordering::Relaxed), 1);

    daemon.trigger_shutdown();
    actor_task.await.expect("actor exits");
}

#[tokio::test]
async fn force_unload_cancels_in_flight_request_immediately() {
    let tok = make_test_tokenizer();
    let (_exit_tx, exit_rx) = oneshot::channel();
    let ctrl = MockControl::new();
    let req_started = Arc::new(Notify::new());
    let (_release_tx, release_rx) = oneshot::channel();
    let cancelled_flag = Arc::new(AtomicBool::new(false));
    let cancelled_notify = Arc::new(Notify::new());

    let engine = MockEngine::blocking(
        Arc::clone(&tok),
        "model-a",
        Arc::clone(&req_started),
        release_rx,
        Arc::clone(&cancelled_flag),
        Arc::clone(&cancelled_notify),
    );
    let backend = ScriptedBackend::new(
        Arc::clone(&tok),
        vec![SpawnPlan::Succeed {
            pid: Some(42001),
            engine,
            control: Arc::clone(&ctrl),
            exit_rx,
            gate: None,
        }],
    );

    let cfg = DaemonConfig::default();
    let reg = make_registry();
    let (daemon, actor_task) = DaemonState::start(
        cfg.clone(),
        reg.clone(),
        backend,
        static_config_loader(cfg, reg),
    );

    let (tx, _rx) = mpsc::channel(16);
    daemon
        .lifecycle()
        .load(
            LoadRequest {
                model_id: "model-a".into(),
                force: false,
                drain_timeout_secs: None,
                spec_enabled: None,
                ..LoadRequest::default()
            },
            tx,
        )
        .await
        .expect("load model-a");

    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind tcp");
    let addr = listener.local_addr().expect("local addr");
    let srv_state = Arc::clone(&daemon);
    let srv_task = tokio::spawn(async move { serve_daemon_tcp(listener, srv_state).await });

    let chat_task = tokio::spawn(async move {
        http_tcp(
            addr,
            "POST",
            "/v1/chat/completions",
            Some(r#"{"messages":[{"role":"user","content":"hi"}]}"#),
        )
        .await
    });

    req_started.notified().await;
    let snap = daemon.lifecycle().unload(true).await.expect("force unload");
    cancelled_notify.notified().await;

    assert!(cancelled_flag.load(Ordering::Acquire));
    assert_eq!(snap.state, DaemonStateKind::Unloaded);
    assert!(ctrl.last_force.load(Ordering::Acquire));
    let (chat_status, _, chat_body) = chat_task.await.expect("chat task joins");
    assert_eq!(chat_status, 503);
    assert!(chat_body.contains("server_shutting_down"));

    daemon.trigger_shutdown();
    actor_task.await.expect("actor exits");
    srv_task.await.expect("srv joins").expect("srv exits");
}

#[tokio::test]
async fn load_failure_and_unexpected_runner_crash_transition_to_failed_and_recover() {
    let tok = make_test_tokenizer();
    let (crash_tx, crash_rx) = oneshot::channel();
    let (_exit_tx_rec, exit_rx_rec) = oneshot::channel();

    let backend = ScriptedBackend::new(
        Arc::clone(&tok),
        vec![
            SpawnPlan::Fail("out of VRAM".into()),
            SpawnPlan::Succeed {
                pid: Some(43001),
                engine: MockEngine::fast(Arc::clone(&tok), "model-a", "ok"),
                control: MockControl::new(),
                exit_rx: crash_rx,
                gate: None,
            },
            SpawnPlan::Succeed {
                pid: Some(43002),
                engine: MockEngine::fast(Arc::clone(&tok), "model-b", "recovered"),
                control: MockControl::new(),
                exit_rx: exit_rx_rec,
                gate: None,
            },
        ],
    );

    let cfg = DaemonConfig::default();
    let reg = make_registry();
    let (daemon, actor_task) = DaemonState::start(
        cfg.clone(),
        reg.clone(),
        backend,
        static_config_loader(cfg, reg),
    );

    // 1. Load failure -> Failed
    let (tx1, rx1) = mpsc::channel(16);
    let err = daemon
        .lifecycle()
        .load(
            LoadRequest {
                model_id: "model-a".into(),
                force: false,
                drain_timeout_secs: None,
                spec_enabled: None,
                ..LoadRequest::default()
            },
            tx1,
        )
        .await
        .expect_err("expected load failure");
    let stages1 = collect_progress(rx1).await;
    assert_eq!(stages1, vec!["spawning", "error"]);
    assert!(err.to_string().contains("out of VRAM"));
    let failed_snap = daemon.lifecycle_snapshot();
    assert_eq!(failed_snap.state, DaemonStateKind::Failed);
    assert!(failed_snap
        .last_error
        .as_deref()
        .unwrap_or("")
        .contains("out of VRAM"));

    // 2. Recover from Failed -> Ready(model-a)
    let (tx2, _rx2) = mpsc::channel(16);
    let ready_snap = daemon
        .lifecycle()
        .load(
            LoadRequest {
                model_id: "model-a".into(),
                force: false,
                drain_timeout_secs: None,
                spec_enabled: None,
                ..LoadRequest::default()
            },
            tx2,
        )
        .await
        .expect("recover load model-a");
    assert_eq!(ready_snap.state, DaemonStateKind::Ready);
    assert!(daemon.active_session().is_some());

    // 3. Unexpected runner crash while Ready -> drops session -> Failed
    crash_tx
        .send(RunnerExit {
            exit_code: Some(139),
            message: "SIGSEGV".into(),
        })
        .expect("send crash");
    wait_for_state(&daemon, DaemonStateKind::Failed).await;
    assert!(daemon.active_session().is_none());
    let crashed_snap = daemon.lifecycle_snapshot();
    assert_eq!(crashed_snap.state, DaemonStateKind::Failed);
    assert!(crashed_snap
        .last_error
        .as_deref()
        .unwrap_or("")
        .contains("SIGSEGV"));

    // 4. Recover from crash -> Ready(model-b)
    let (tx3, _rx3) = mpsc::channel(16);
    let recovered = daemon
        .lifecycle()
        .load(
            LoadRequest {
                model_id: "model-b".into(),
                force: false,
                drain_timeout_secs: None,
                spec_enabled: None,
                ..LoadRequest::default()
            },
            tx3,
        )
        .await
        .expect("recover after crash");
    assert_eq!(recovered.state, DaemonStateKind::Ready);
    assert_eq!(recovered.active_model.as_deref(), Some("model-b"));

    daemon.trigger_shutdown();
    actor_task.await.expect("actor exits");
}

#[tokio::test]
async fn http_data_plane_status_matrix_across_all_six_states() {
    let tok = make_test_tokenizer();

    // Plan 1: gated Loading(model-a), with gated Draining (blocking engine) & gated Unloading (shutdown_gate).
    let load_entered = Arc::new(Notify::new());
    let (load_release_tx, load_release_rx) = oneshot::channel();
    let req_started = Arc::new(Notify::new());
    let (req_release_tx, req_release_rx) = oneshot::channel();
    let (unload_release_tx, unload_release_rx) = oneshot::channel();
    let ctrl_a = MockControl::with_shutdown_gate(unload_release_rx);
    let unload_entered = Arc::clone(&ctrl_a.shutdown_entered);
    let (_exit_tx_a, exit_rx_a) = oneshot::channel();

    let engine_a = MockEngine::blocking(
        Arc::clone(&tok),
        "model-a",
        Arc::clone(&req_started),
        req_release_rx,
        Arc::new(AtomicBool::new(false)),
        Arc::new(Notify::new()),
    );

    let backend = ScriptedBackend::new(
        Arc::clone(&tok),
        vec![
            SpawnPlan::Succeed {
                pid: Some(44001),
                engine: engine_a,
                control: ctrl_a,
                exit_rx: exit_rx_a,
                gate: Some((Arc::clone(&load_entered), load_release_rx)),
            },
            SpawnPlan::Fail("corrupt weights at /var/private/secret/model.safetensors".into()),
        ],
    );

    let cfg = DaemonConfig::default();
    let reg = make_registry();
    let (daemon, actor_task) = DaemonState::start(
        cfg.clone(),
        reg.clone(),
        backend,
        static_config_loader(cfg, reg),
    );

    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind tcp");
    let addr = listener.local_addr().expect("local addr");
    let srv_state = Arc::clone(&daemon);
    let srv_task = tokio::spawn(async move { serve_daemon_tcp(listener, srv_state).await });

    // --- State 1: Unloaded ---
    let (st, _, body) = http_tcp(addr, "GET", "/health", None).await;
    assert_eq!(st, 200);
    assert_eq!(
        serde_json::from_str::<Value>(&body).unwrap()["state"],
        "unloaded"
    );
    let (st, _, _) = http_tcp(addr, "GET", "/ready", None).await;
    assert_eq!(st, 503);
    let (st, _, body) = http_tcp(addr, "GET", "/v1/models", None).await;
    assert_eq!(st, 200);
    assert_eq!(
        serde_json::from_str::<Value>(&body).unwrap()["data"],
        json!([])
    );
    let (st, retry, body) = http_tcp(addr, "POST", "/v1/chat/completions", Some("{}")).await;
    assert_eq!(st, 503);
    assert!(retry.is_none());
    assert_eq!(
        serde_json::from_str::<Value>(&body).unwrap()["error"]["code"],
        "no_model_loaded"
    );
    let (st, _, _) = http_tcp(addr, "GET", "/", None).await;
    assert_eq!(st, 200);
    let (st, _, _) = http_tcp(addr, "GET", "/dashboard", None).await;
    assert_eq!(st, 200);
    let (st, _, prom) = http_tcp(addr, "GET", "/metrics", None).await;
    assert_eq!(st, 200);
    assert!(prom.contains(r#"xedeek_daemon_state{state="unloaded"} 1"#));
    let (st, _, _) = http_tcp(addr, "GET", "/api/metrics", None).await;
    assert_eq!(st, 200);

    // --- State 2: Loading ---
    let lc = Arc::clone(daemon.lifecycle());
    let load_task = tokio::spawn(async move {
        let (tx, _rx) = mpsc::channel(16);
        lc.load(
            LoadRequest {
                model_id: "model-a".into(),
                force: false,
                drain_timeout_secs: None,
                spec_enabled: None,
                ..LoadRequest::default()
            },
            tx,
        )
        .await
    });
    load_entered.notified().await;
    wait_for_state(&daemon, DaemonStateKind::Loading).await;

    let (st, _, body) = http_tcp(addr, "GET", "/health", None).await;
    assert_eq!(st, 200);
    assert_eq!(
        serde_json::from_str::<Value>(&body).unwrap()["state"],
        "loading"
    );
    let (st, _, _) = http_tcp(addr, "GET", "/ready", None).await;
    assert_eq!(st, 503);
    let (st, retry, body) = http_tcp(addr, "POST", "/v1/chat/completions", Some("{}")).await;
    assert_eq!(st, 503);
    assert_eq!(retry.as_deref(), Some("2"));
    assert_eq!(
        serde_json::from_str::<Value>(&body).unwrap()["error"]["code"],
        "model_transitioning"
    );

    // --- State 3: Ready ---
    load_release_tx.send(()).expect("release load");
    load_task.await.expect("load joins").expect("load succeeds");

    let (st, _, body) = http_tcp(addr, "GET", "/ready", None).await;
    assert_eq!(st, 200);
    let ready_json: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(ready_json["status"], "ready");
    assert_eq!(ready_json["model"], "model-a");
    assert_eq!(ready_json["max_batch_size"], 1);
    assert_eq!(ready_json["available_slots"], 1);

    let (st, _, body) = http_tcp(addr, "GET", "/v1/models", None).await;
    assert_eq!(st, 200);
    assert_eq!(
        serde_json::from_str::<Value>(&body).unwrap()["data"][0]["id"],
        "model-a"
    );

    // Start an in-flight chat request so Unload pauses in Draining.
    let inflight = tokio::spawn(async move {
        http_tcp(
            addr,
            "POST",
            "/v1/chat/completions",
            Some(r#"{"messages":[{"role":"user","content":"hello"}]}"#),
        )
        .await
    });
    req_started.notified().await;

    // --- State 4: Draining ---
    let lc2 = Arc::clone(daemon.lifecycle());
    let unload_task = tokio::spawn(async move { lc2.unload(false).await });
    wait_for_state(&daemon, DaemonStateKind::Draining).await;

    let (st, _, body) = http_tcp(addr, "GET", "/health", None).await;
    assert_eq!(st, 200);
    assert_eq!(
        serde_json::from_str::<Value>(&body).unwrap()["state"],
        "draining"
    );
    let (st, _, _) = http_tcp(addr, "GET", "/ready", None).await;
    assert_eq!(st, 503);
    let (st, retry, body) = http_tcp(addr, "POST", "/v1/chat/completions", Some("{}")).await;
    assert_eq!(st, 503);
    assert_eq!(retry.as_deref(), Some("2"));
    assert_eq!(
        serde_json::from_str::<Value>(&body).unwrap()["error"]["code"],
        "model_transitioning"
    );

    // Release in-flight request -> Draining finishes -> enters gated Unloading.
    req_release_tx.send(()).expect("release in-flight");
    let (inflight_st, _, _) = inflight.await.expect("inflight joins");
    assert_eq!(inflight_st, 200);

    // --- State 5: Unloading ---
    unload_entered.notified().await;
    wait_for_state(&daemon, DaemonStateKind::Unloading).await;

    let (st, _, body) = http_tcp(addr, "GET", "/health", None).await;
    assert_eq!(st, 200);
    assert_eq!(
        serde_json::from_str::<Value>(&body).unwrap()["state"],
        "unloading"
    );
    let (st, _, _) = http_tcp(addr, "GET", "/ready", None).await;
    assert_eq!(st, 503);
    let (st, retry, body) = http_tcp(addr, "POST", "/v1/chat/completions", Some("{}")).await;
    assert_eq!(st, 503);
    assert_eq!(retry.as_deref(), Some("2"));
    assert_eq!(
        serde_json::from_str::<Value>(&body).unwrap()["error"]["code"],
        "model_transitioning"
    );

    unload_release_tx.send(()).expect("release unload");
    unload_task.await.expect("unload joins").expect("unload ok");

    // --- State 6: Failed ---
    let (tx_fail, _rx_fail) = mpsc::channel(16);
    let _ = daemon
        .lifecycle()
        .load(
            LoadRequest {
                model_id: "model-b".into(),
                force: false,
                drain_timeout_secs: None,
                spec_enabled: None,
                ..LoadRequest::default()
            },
            tx_fail,
        )
        .await;
    assert_eq!(daemon.lifecycle_snapshot().state, DaemonStateKind::Failed);

    let (st, _, body) = http_tcp(addr, "GET", "/health", None).await;
    assert_eq!(st, 200);
    assert_eq!(
        serde_json::from_str::<Value>(&body).unwrap()["state"],
        "failed"
    );
    let (st, _, ready_body) = http_tcp(addr, "GET", "/ready", None).await;
    assert_eq!(st, 503);
    assert_eq!(
        serde_json::from_str::<Value>(&ready_body).unwrap()["reason"],
        xedeek_runtime::telemetry::REDACTED_DAEMON_ERROR
    );
    assert!(!ready_body.contains("/var/private/secret"));
    let (st, retry, body) = http_tcp(addr, "POST", "/v1/chat/completions", Some("{}")).await;
    assert_eq!(st, 503);
    assert!(retry.is_none());
    let fail_json: Value = serde_json::from_str(&body).unwrap();
    assert_eq!(fail_json["error"]["code"], "model_load_failed");
    assert_eq!(
        fail_json["error"]["message"],
        xedeek_runtime::telemetry::REDACTED_DAEMON_ERROR
    );
    assert!(!body.contains("/var/private/secret"));
    let (st, _, cmpl_body) = http_tcp(addr, "POST", "/v1/completions", Some("{}")).await;
    assert_eq!(st, 503);
    assert!(!cmpl_body.contains("/var/private/secret"));
    let (st, _, api_metrics_body) = http_tcp(addr, "GET", "/api/metrics", None).await;
    assert_eq!(st, 200);
    assert!(!api_metrics_body.contains("/var/private/secret"));
    assert_eq!(
        serde_json::from_str::<Value>(&api_metrics_body).unwrap()["daemon"]["last_error"],
        xedeek_runtime::telemetry::REDACTED_DAEMON_ERROR
    );
    // Owner-only lifecycle snapshot (served over 0600 UDS) preserves the full diagnostic.
    assert!(daemon
        .lifecycle_snapshot()
        .last_error
        .as_deref()
        .unwrap_or("")
        .contains("/var/private/secret"));
    let (st, _, prom) = http_tcp(addr, "GET", "/metrics", None).await;
    assert_eq!(st, 200);
    assert!(prom.contains(r#"xedeek_daemon_state{state="failed"} 1"#));
    let (st, _, _) = http_tcp(addr, "GET", "/api/metrics", None).await;
    assert_eq!(st, 200);

    daemon.trigger_shutdown();
    actor_task.await.expect("actor exits");
    srv_task.await.expect("srv joins").expect("srv exits");
}

#[tokio::test]
async fn two_tier_idle_watchdog_enters_idle_then_auto_unloads() {
    tokio::time::pause();

    let tok = make_test_tokenizer();
    let (_exit_tx, exit_rx) = oneshot::channel();
    let ctrl = MockControl::new();
    let idle_notified = Arc::clone(&ctrl.idle_notified);
    let shutdown_entered = Arc::clone(&ctrl.shutdown_entered);

    let backend = ScriptedBackend::new(
        Arc::clone(&tok),
        vec![SpawnPlan::Succeed {
            pid: Some(45001),
            engine: MockEngine::fast(Arc::clone(&tok), "model-a", "hi"),
            control: Arc::clone(&ctrl),
            exit_rx,
            gate: None,
        }],
    );

    let cfg = DaemonConfig {
        idle_timeout_secs: 10,
        keep_alive_secs: 20,
        ..DaemonConfig::default()
    };
    let reg = make_registry();
    let (daemon, actor_task) = DaemonState::start(
        cfg.clone(),
        reg.clone(),
        backend,
        static_config_loader(cfg, reg),
    );

    let (tx, _rx) = mpsc::channel(16);
    daemon
        .lifecycle()
        .load(
            LoadRequest {
                model_id: "model-a".into(),
                force: false,
                drain_timeout_secs: None,
                spec_enabled: None,
                ..LoadRequest::default()
            },
            tx,
        )
        .await
        .expect("load model-a");
    assert!(!daemon.lifecycle_snapshot().gpu_idle);

    // Advance virtual clock past Tier 1 (10s) -> enter_idle() fires.
    tokio::time::advance(Duration::from_secs(11)).await;
    idle_notified.notified().await;
    assert_eq!(ctrl.idle_calls.load(Ordering::Relaxed), 1);
    let idle_snap = daemon.lifecycle_snapshot();
    assert_eq!(idle_snap.state, DaemonStateKind::Ready);
    assert!(idle_snap.gpu_idle);
    assert_eq!(idle_snap.keep_alive_remaining_s, Some(20));

    // Advance virtual clock past Tier 2 (20s) -> auto-unload fires.
    tokio::time::advance(Duration::from_secs(21)).await;
    shutdown_entered.notified().await;
    wait_for_state(&daemon, DaemonStateKind::Unloaded).await;
    assert_eq!(ctrl.shutdown_calls.load(Ordering::Relaxed), 1);
    assert!(!ctrl.last_force.load(Ordering::Acquire));
    assert!(daemon.active_session().is_none());

    daemon.trigger_shutdown();
    actor_task.await.expect("actor exits");
}

#[tokio::test]
async fn control_plane_uds_routes_status_models_load_unload_and_reload() {
    let dir = tempfile::tempdir().expect("create tempdir");
    let sock_path = dir.path().join("daemon.sock");

    let tok = make_test_tokenizer();
    let (_exit_tx, exit_rx) = oneshot::channel();
    let backend = ScriptedBackend::new(
        Arc::clone(&tok),
        vec![SpawnPlan::Succeed {
            pid: Some(46001),
            engine: MockEngine::fast(Arc::clone(&tok), "model-a", "hi"),
            control: MockControl::new(),
            exit_rx,
            gate: None,
        }],
    );

    let cfg = DaemonConfig::default();
    let reg = make_registry();

    // Config loader returns an updated registry with a 3rd model when reload-config is called.
    let updated_cfg = DaemonConfig {
        port: 9091,
        ..DaemonConfig::default()
    };
    let mut updated_reg = make_registry();
    updated_reg
        .insert("model-c", ModelSpec::new("c"))
        .expect("insert model-c");
    let loader = static_config_loader(updated_cfg, updated_reg);

    let (daemon, actor_task) = DaemonState::start(cfg, reg, backend, loader);
    let uds_listener = bind_control_uds(&sock_path).expect("bind control uds");
    let srv_sock = sock_path.clone();
    let srv_state = Arc::clone(&daemon);
    let uds_task = tokio::spawn(async move {
        serve_control_uds_listener(uds_listener, &srv_sock, srv_state).await
    });

    // 1. GET /v1/daemon/status (Unloaded)
    let (st, body) = http_uds(&sock_path, "GET", "/v1/daemon/status", None).await;
    assert_eq!(st, 200);
    let status: DaemonStatusResponse = serde_json::from_str(&body).expect("parse status");
    assert_eq!(status.lifecycle.state, DaemonStateKind::Unloaded);
    assert_eq!(status.generation, 0);

    // 2. GET /v1/daemon/models
    let (st, body) = http_uds(&sock_path, "GET", "/v1/daemon/models", None).await;
    assert_eq!(st, 200);
    let models: DaemonModelsResponse = serde_json::from_str(&body).expect("parse models");
    assert_eq!(models.models.len(), 2);
    assert!(models.active_model.is_none());

    // 3. POST /v1/daemon/load (streams NDJSON)
    let (st, body) = http_uds(
        &sock_path,
        "POST",
        "/v1/daemon/load",
        Some(r#"{"model_id":"model-a"}"#),
    )
    .await;
    assert_eq!(st, 200);
    let stages: Vec<String> = body
        .lines()
        .map(|line| {
            serde_json::from_str::<LifecycleProgressEvent>(line)
                .expect("parse ndjson event")
                .stage
        })
        .collect();
    assert_eq!(stages, vec!["spawning", "loading", "ready"]);

    // 4. POST /v1/daemon/unload
    let (st, body) = http_uds(&sock_path, "POST", "/v1/daemon/unload", Some("{}")).await;
    assert_eq!(st, 200);
    let unload_resp: UnloadResponse = serde_json::from_str(&body).expect("parse unload");
    assert_eq!(unload_resp.status, "unloaded");
    assert_eq!(unload_resp.lifecycle.state, DaemonStateKind::Unloaded);

    // 5. POST /v1/daemon/reload-config
    let (st, body) = http_uds(&sock_path, "POST", "/v1/daemon/reload-config", None).await;
    assert_eq!(st, 200);
    let reload_resp: ReloadConfigResponse = serde_json::from_str(&body).expect("parse reload");
    assert_eq!(reload_resp.status, "reloaded");
    assert_eq!(reload_resp.models_count, 3);
    assert_eq!(reload_resp.daemon.port, 9091);

    daemon.trigger_shutdown();
    actor_task.await.expect("actor exits");
    uds_task.await.expect("uds joins").expect("uds exits");
    assert!(!sock_path.exists());
}

struct SpecAwareBackend {
    tok: Arc<BpeTokenizer>,
    spawns: Mutex<Vec<(String, Option<bool>)>>,
    _exit_txs: Mutex<Vec<oneshot::Sender<RunnerExit>>>,
}

impl SpecAwareBackend {
    fn new(tok: Arc<BpeTokenizer>) -> Arc<Self> {
        Arc::new(Self {
            tok,
            spawns: Mutex::new(Vec::new()),
            _exit_txs: Mutex::new(Vec::new()),
        })
    }

    fn spawns(&self) -> Vec<(String, Option<bool>)> {
        self.spawns.lock().expect("spawns lock").clone()
    }
}

struct SpecMockEngine {
    model_name: String,
    dflash2_enabled: bool,
}

#[async_trait]
impl InferenceEngine for SpecMockEngine {
    fn runtime_info(&self) -> ModelRuntimeInfo {
        ModelRuntimeInfo {
            model_name: self.model_name.clone(),
            max_ctx: 4096,
            dflash2_enabled: self.dflash2_enabled,
            ..Default::default()
        }
    }

    async fn generate(
        &self,
        _req: GenerateRequest,
        _tx: mpsc::Sender<TokenBatch>,
        _cancel: CancellationToken,
    ) -> Result<GenMetrics, InferenceError> {
        Ok(GenMetrics::default())
    }
}

#[async_trait]
impl RunnerBackend for SpecAwareBackend {
    async fn spawn_runner(
        &self,
        req: RunnerSpawnRequest,
        progress_tx: mpsc::Sender<LifecycleProgressEvent>,
    ) -> Result<SpawnedRunner, InferenceError> {
        self.spawns
            .lock()
            .expect("spawns lock")
            .push((req.model_id.clone(), req.spec.spec_enabled));
        let has_draft =
            xedeek_hf::has_available_draft(&req.spec.model, req.spec.draft_model.as_deref());
        let dflash2_enabled = req.spec.spec_enabled.unwrap_or(has_draft);
        let engine = Arc::new(SpecMockEngine {
            model_name: req.model_id.clone(),
            dflash2_enabled,
        });
        let runtime_info = engine.runtime_info();
        let (exit_tx, exit_rx) = oneshot::channel();
        self._exit_txs.lock().expect("exit_txs lock").push(exit_tx);
        let pid = Some(7000 + req.generation as u32);
        let _ = progress_tx
            .send(LifecycleProgressEvent::loading(
                req.model_id,
                "loading weights",
                pid,
            ))
            .await;
        Ok(SpawnedRunner {
            runner_pid: pid,
            engine,
            tokenizer: Arc::clone(&self.tok),
            runtime_info,
            session_cfg: SessionConfig::default(),
            load_ms: 5.0,
            exit_rx,
            control: MockControl::new(),
        })
    }
}

#[tokio::test]
async fn spec_enabled_toggle_propagates_to_runner_and_status() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let sock_path = tmp.path().join("daemon-spec.sock");
    let tok = make_test_tokenizer();
    let backend = SpecAwareBackend::new(tok);

    let mut reg = ModelRegistry::new();
    let mut with_draft = ModelSpec::new("a");
    with_draft.draft_model = Some("a-draft".into());
    reg.insert("model-with-draft", with_draft)
        .expect("insert model-with-draft");
    let mut spec_disabled = ModelSpec::new("c");
    spec_disabled.draft_model = Some("c-draft".into());
    spec_disabled.spec_enabled = Some(false);
    reg.insert("model-spec-disabled", spec_disabled)
        .expect("insert model-spec-disabled");
    reg.insert("model-no-draft", ModelSpec::new("b"))
        .expect("insert model-no-draft");

    let cfg = DaemonConfig::default();
    let loader = static_config_loader(cfg.clone(), reg.clone());
    let backend_dyn: Arc<dyn RunnerBackend> = backend.clone();
    let (daemon, actor_task) = DaemonState::start(cfg, reg, backend_dyn, loader);
    let uds_listener = bind_control_uds(&sock_path).expect("bind control uds");
    let srv_sock = sock_path.clone();
    let srv_state = Arc::clone(&daemon);
    let uds_task = tokio::spawn(async move {
        serve_control_uds_listener(uds_listener, &srv_sock, srv_state).await
    });

    // 1. Unloaded -> spec_enabled is false.
    let (st, body) = http_uds(&sock_path, "GET", "/v1/daemon/status", None).await;
    assert_eq!(st, 200);
    let status: DaemonStatusResponse = serde_json::from_str(&body).expect("parse status");
    assert!(!status.spec_enabled);

    // 2. Default load of model-with-draft -> spec_enabled becomes true.
    let (st, body) = http_uds(
        &sock_path,
        "POST",
        "/v1/daemon/load",
        Some(r#"{"model_id":"model-with-draft"}"#),
    )
    .await;
    assert_eq!(st, 200);
    assert!(body.contains(r#""stage":"ready""#));
    let (_, body) = http_uds(&sock_path, "GET", "/v1/daemon/status", None).await;
    let status: DaemonStatusResponse = serde_json::from_str(&body).expect("parse status");
    assert!(status.spec_enabled);
    assert_eq!(status.generation, 1);

    // 3. Re-requesting spec_enabled=true on already-spec-enabled model is an idempotent no-op.
    let (st, _) = http_uds(
        &sock_path,
        "POST",
        "/v1/daemon/load",
        Some(r#"{"model_id":"model-with-draft","spec_enabled":true}"#),
    )
    .await;
    assert_eq!(st, 200);
    let (_, body) = http_uds(&sock_path, "GET", "/v1/daemon/status", None).await;
    let status: DaemonStatusResponse = serde_json::from_str(&body).expect("parse status");
    assert!(status.spec_enabled);
    assert_eq!(status.generation, 1);

    // 4. Toggling spec_enabled=false hot-switches to generation 2 with spec_enabled=false.
    let (st, body) = http_uds(
        &sock_path,
        "POST",
        "/v1/daemon/load",
        Some(r#"{"model_id":"model-with-draft","spec_enabled":false}"#),
    )
    .await;
    assert_eq!(st, 200);
    assert!(body.contains(r#""stage":"ready""#));
    let (_, body) = http_uds(&sock_path, "GET", "/v1/daemon/status", None).await;
    let status: DaemonStatusResponse = serde_json::from_str(&body).expect("parse status");
    assert!(!status.spec_enabled);
    assert_eq!(status.generation, 2);

    // 5. Toggling spec_enabled=true hot-switches back to generation 3 with spec_enabled=true.
    let (st, body) = http_uds(
        &sock_path,
        "POST",
        "/v1/daemon/load",
        Some(r#"{"model_id":"model-with-draft","spec_enabled":true}"#),
    )
    .await;
    assert_eq!(st, 200);
    assert!(body.contains(r#""stage":"ready""#));
    let (_, body) = http_uds(&sock_path, "GET", "/v1/daemon/status", None).await;
    let status: DaemonStatusResponse = serde_json::from_str(&body).expect("parse status");
    assert!(status.spec_enabled);
    assert_eq!(status.generation, 3);

    // 6. Requesting spec_enabled=true on model-no-draft returns error without disturbing active model.
    let (st, body) = http_uds(
        &sock_path,
        "POST",
        "/v1/daemon/load",
        Some(r#"{"model_id":"model-no-draft","spec_enabled":true}"#),
    )
    .await;
    assert_eq!(st, 200);
    assert!(body.contains(r#""stage":"error""#));
    assert!(body.contains("draft_model"));
    let (_, body) = http_uds(&sock_path, "GET", "/v1/daemon/status", None).await;
    let status: DaemonStatusResponse = serde_json::from_str(&body).expect("parse status");
    assert_eq!(
        status.lifecycle.active_model.as_deref(),
        Some("model-with-draft")
    );
    assert!(status.spec_enabled);
    assert_eq!(status.generation, 3);

    // 7. Model with draft_model + spec_enabled=false defaults to spec=off, and explicit spec_enabled=true re-enables it.
    let (st, body) = http_uds(
        &sock_path,
        "POST",
        "/v1/daemon/load",
        Some(r#"{"model_id":"model-spec-disabled"}"#),
    )
    .await;
    assert_eq!(st, 200);
    assert!(body.contains(r#""stage":"ready""#));
    let (_, body) = http_uds(&sock_path, "GET", "/v1/daemon/status", None).await;
    let status: DaemonStatusResponse = serde_json::from_str(&body).expect("parse status");
    assert!(!status.spec_enabled);
    assert_eq!(status.generation, 4);

    let (st, body) = http_uds(
        &sock_path,
        "POST",
        "/v1/daemon/load",
        Some(r#"{"model_id":"model-spec-disabled","spec_enabled":true}"#),
    )
    .await;
    assert_eq!(st, 200);
    assert!(body.contains(r#""stage":"ready""#));
    let (_, body) = http_uds(&sock_path, "GET", "/v1/daemon/status", None).await;
    let status: DaemonStatusResponse = serde_json::from_str(&body).expect("parse status");
    assert!(status.spec_enabled);
    assert_eq!(status.generation, 5);

    assert_eq!(
        backend.spawns(),
        vec![
            ("model-with-draft".to_owned(), None),
            ("model-with-draft".to_owned(), Some(false)),
            ("model-with-draft".to_owned(), Some(true)),
            ("model-spec-disabled".to_owned(), Some(false)),
            ("model-spec-disabled".to_owned(), Some(true)),
        ]
    );

    daemon.trigger_shutdown();
    actor_task.await.expect("actor exits");
    uds_task.await.expect("uds joins").expect("uds exits");
}

struct RecordingSpecBackend {
    tok: Arc<BpeTokenizer>,
    recorded: Mutex<Vec<ModelSpec>>,
}

#[async_trait]
impl RunnerBackend for RecordingSpecBackend {
    async fn spawn_runner(
        &self,
        req: RunnerSpawnRequest,
        _progress_tx: mpsc::Sender<LifecycleProgressEvent>,
    ) -> Result<SpawnedRunner, InferenceError> {
        self.recorded
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .push(req.spec.clone());
        let (_exit_tx, exit_rx) = oneshot::channel();
        Ok(SpawnedRunner {
            runner_pid: None,
            engine: MockEngine::fast(Arc::clone(&self.tok), &req.model_id, "ok"),
            tokenizer: Arc::clone(&self.tok),
            runtime_info: ModelRuntimeInfo {
                model_name: req.model_id,
                ..ModelRuntimeInfo::default()
            },
            session_cfg: SessionConfig::default(),
            load_ms: 1.0,
            exit_rx,
            control: MockControl::new(),
        })
    }
}

#[tokio::test]
async fn lifecycle_resolves_relative_model_paths_against_xdg_and_daemon_models_dir() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let xdg = xedeek_core::XdgPaths {
        config_dir: tmp.path().join("config"),
        data_dir: tmp.path().join("data"),
        state_dir: tmp.path().join("state"),
        cache_dir: tmp.path().join("cache"),
        runtime_dir: tmp.path().join("run"),
    };
    let tok = make_test_tokenizer();
    let backend = Arc::new(RecordingSpecBackend {
        tok,
        recorded: Mutex::new(Vec::new()),
    });

    let mut reg = ModelRegistry::new();
    let mut rel_spec = ModelSpec::new("qwen4");
    rel_spec.tokenizer = Some("qwen4/tokenizer.json".into());
    reg.insert("rel-model", rel_spec).expect("insert rel-model");
    reg.insert("abs-model", ModelSpec::new("/opt/fixed/qwen4"))
        .expect("insert abs-model");

    // Tier 3 (empty daemon.models_dir) -> resolves against $XDG_DATA_HOME/xedeek/models.
    let cfg_reloaded = DaemonConfig {
        models_dir: tmp.path().join("custom-models"),
        ..DaemonConfig::default()
    };
    let loader = static_config_loader(cfg_reloaded, reg.clone());
    let backend_dyn: Arc<dyn RunnerBackend> = Arc::clone(&backend) as Arc<dyn RunnerBackend>;
    let (daemon, actor_task) = DaemonState::start_with_xdg(
        DaemonConfig::default(),
        reg,
        xdg.clone(),
        backend_dyn,
        loader,
    );

    let (ptx, _prx) = mpsc::channel(8);
    daemon
        .lifecycle()
        .load(
            LoadRequest {
                model_id: "rel-model".into(),
                ..LoadRequest::default()
            },
            ptx.clone(),
        )
        .await
        .expect("load rel-model under XDG models_dir");

    // Reload config with explicit daemon.models_dir -> Tier 2 overrides XDG default.
    daemon
        .lifecycle()
        .reload_config()
        .await
        .expect("reload config");
    daemon
        .lifecycle()
        .load(
            LoadRequest {
                model_id: "abs-model".into(),
                ..LoadRequest::default()
            },
            ptx.clone(),
        )
        .await
        .expect("load abs-model");
    daemon
        .lifecycle()
        .load(
            LoadRequest {
                model_id: "rel-model".into(),
                ..LoadRequest::default()
            },
            ptx,
        )
        .await
        .expect("reload rel-model under daemon.models_dir");

    let specs = backend
        .recorded
        .lock()
        .unwrap_or_else(std::sync::PoisonError::into_inner)
        .clone();
    assert_eq!(specs.len(), 3);
    assert_eq!(specs[0].model, xdg.models_dir().join("qwen4"));
    assert_eq!(
        specs[0].tokenizer,
        Some(xdg.models_dir().join("qwen4/tokenizer.json"))
    );
    assert_eq!(specs[1].model, std::path::PathBuf::from("/opt/fixed/qwen4"));
    assert_eq!(specs[2].model, tmp.path().join("custom-models/qwen4"));
    assert_eq!(
        specs[2].tokenizer,
        Some(tmp.path().join("custom-models/qwen4/tokenizer.json"))
    );

    daemon.trigger_shutdown();
    actor_task.await.expect("actor exits");
}
