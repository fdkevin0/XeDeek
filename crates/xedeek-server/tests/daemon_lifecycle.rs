//! Tier 1 integration tests for `xedeek-server` v2 daemon dual-lifetime state,
//! `LifecycleActor` state machine, data-plane HTTP status matrix across all 6 states,
//! UDS control-plane router, two-tier idle watchdog, and cache isolation across switches.

mod common;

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
use serde_json::json;
use tokio::net::{TcpListener, UnixStream};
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

use common::{http_tcp, make_test_tokenizer as build_tok};

fn make_test_tokenizer() -> Arc<BpeTokenizer> {
    build_tok("qwen")
}

fn make_registry() -> ModelRegistry {
    let mut reg = ModelRegistry::new();
    reg.insert("model-a", ModelSpec::new("a")).unwrap();
    reg.insert("model-b", ModelSpec::new("b")).unwrap();
    reg
}

fn static_config_loader(cfg: DaemonConfig, reg: ModelRegistry) -> ConfigLoader {
    Arc::new(move || Ok((cfg.clone(), reg.clone())))
}

fn load_req(model_id: &str) -> LoadRequest {
    LoadRequest {
        model_id: model_id.into(),
        ..LoadRequest::default()
    }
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
    fn new_with(gate: Option<oneshot::Receiver<()>>) -> Arc<Self> {
        Arc::new(Self {
            idle_calls: AtomicUsize::new(0),
            shutdown_calls: AtomicUsize::new(0),
            last_force: AtomicBool::new(false),
            idle_notified: Arc::new(Notify::new()),
            shutdown_gate: Mutex::new(gate),
            shutdown_entered: Arc::new(Notify::new()),
        })
    }

    fn new() -> Arc<Self> {
        Self::new_with(None)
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
        let gate = self.shutdown_gate.lock().unwrap().take();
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
        let release = self.release.lock().unwrap().take();
        if let Some(rx) = release {
            tokio::select! {
                () = cancel.cancelled() => {
                    if let Some(ref flag) = self.cancelled_flag { flag.store(true, Ordering::Release); }
                    if let Some(ref notify) = self.cancelled_notify { notify.notify_one(); }
                    return Ok(GenMetrics { cancelled: true, ..Default::default() });
                }
                _ = rx => {}
            }
        }
        let mut ids = self.tok.encode(&self.reply_text).unwrap();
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
            .unwrap()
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
                        req.model_id,
                        "loading weights",
                        pid,
                    ))
                    .await;
                if let Some((entered, release)) = gate {
                    entered.notify_one();
                    let _ = release.await;
                }
                Ok(SpawnedRunner {
                    runner_pid: pid,
                    runtime_info: engine.runtime_info(),
                    engine,
                    tokenizer: Arc::clone(&self.tok),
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

async fn http_uds(sock_path: &Path, method: &str, path: &str, body: Option<&str>) -> (u16, String) {
    let stream = loop {
        match UnixStream::connect(sock_path).await {
            Ok(s) => break s,
            Err(_) => tokio::task::yield_now().await,
        }
    };
    let (mut sender, conn) = http1::handshake(TokioIo::new(stream))
        .await
        .expect("uds handshake");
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
    let resp = sender
        .send_request(builder.body(Full::new(payload)).unwrap())
        .await
        .expect("send uds req");
    let status = resp.status().as_u16();
    let bytes = resp
        .into_body()
        .collect()
        .await
        .expect("read uds body")
        .to_bytes();
    (status, String::from_utf8_lossy(&bytes).into_owned())
}

async fn uds_status(sock_path: &Path) -> DaemonStatusResponse {
    let (st, body) = http_uds(sock_path, "GET", "/v1/daemon/status", None).await;
    assert_eq!(st, 200);
    serde_json::from_str(&body).expect("parse status")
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

async fn assert_transitioning_http(addr: std::net::SocketAddr, expected_state: &str) {
    let r = http_tcp(addr, "GET", "/health", None).await;
    assert_eq!(
        (r.status, r.json()["state"].as_str()),
        (200, Some(expected_state))
    );
    assert_eq!(http_tcp(addr, "GET", "/ready", None).await.status, 503);
    let r = http_tcp(addr, "POST", "/v1/chat/completions", Some("{}")).await;
    assert_eq!(
        (
            r.status,
            r.header("retry-after"),
            r.json()["error"]["code"].as_str()
        ),
        (503, Some("2"), Some("model_transitioning"))
    );
}

#[tokio::test]
async fn lifecycle_state_machine_switch_unload_and_cache_reset() {
    let tok = make_test_tokenizer();
    let (_tx_a, exit_rx_a) = oneshot::channel();
    let (_tx_b, exit_rx_b) = oneshot::channel();
    let (ctrl_a, ctrl_b) = (MockControl::new(), MockControl::new());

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
    let (cfg, reg) = (DaemonConfig::default(), make_registry());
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
        .load(load_req("model-a"), tx1)
        .await
        .unwrap();
    assert_eq!(
        collect_progress(rx1).await,
        vec!["spawning", "loading", "ready"]
    );
    assert_eq!(
        (snap1.state, snap1.active_model.as_deref(), snap1.runner_pid),
        (DaemonStateKind::Ready, Some("model-a"), Some(41001))
    );

    let session_a = daemon.active_session().expect("session A active");
    assert_eq!(session_a.generation, 1);
    session_a.cache_assistant_tokens(12345, "hello from A", "", &[1, 2, 3], false);
    assert_eq!(session_a.record_prompt_lcp(&[10, 20, 30], 0).best_lcp, 0);
    assert_eq!(session_a.record_prompt_lcp(&[10, 20, 30], 0).best_lcp, 3);
    drop(session_a);

    // 2. Ready(model-a) -> Draining -> Unloading -> Loading(model-b) -> Ready(model-b)
    let (tx2, rx2) = mpsc::channel(16);
    let snap2 = daemon
        .lifecycle()
        .load(load_req("model-b"), tx2)
        .await
        .unwrap();
    assert_eq!(
        collect_progress(rx2).await,
        vec!["draining", "unloading", "spawning", "loading", "ready"]
    );
    assert_eq!(
        (snap2.state, snap2.active_model.as_deref(), snap2.runner_pid),
        (DaemonStateKind::Ready, Some("model-b"), Some(41002))
    );
    assert_eq!(ctrl_a.shutdown_calls.load(Ordering::Relaxed), 1);

    let session_b = daemon.active_session().expect("session B active");
    assert_eq!(
        (
            session_b.generation,
            session_b.record_prompt_lcp(&[10, 20, 30], 0).best_lcp
        ),
        (2, 0)
    );
    drop(session_b);

    // 3. Ready(model-b) -> Unloaded
    let snap3 = daemon.lifecycle().unload(false).await.unwrap();
    assert_eq!(snap3.state, DaemonStateKind::Unloaded);
    assert!(snap3.active_model.is_none() && daemon.active_session().is_none());
    assert_eq!(ctrl_b.shutdown_calls.load(Ordering::Relaxed), 1);

    daemon.trigger_shutdown();
    actor_task.await.unwrap();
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
    let (cfg, reg) = (DaemonConfig::default(), make_registry());
    let (daemon, actor_task) = DaemonState::start(
        cfg.clone(),
        reg.clone(),
        backend,
        static_config_loader(cfg, reg),
    );

    let (tx, _rx) = mpsc::channel(16);
    daemon
        .lifecycle()
        .load(load_req("model-a"), tx)
        .await
        .unwrap();
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let srv_task = tokio::spawn(serve_daemon_tcp(listener, Arc::clone(&daemon)));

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
    let snap = daemon.lifecycle().unload(true).await.unwrap();
    cancelled_notify.notified().await;

    assert!(cancelled_flag.load(Ordering::Acquire));
    assert_eq!(snap.state, DaemonStateKind::Unloaded);
    assert!(ctrl.last_force.load(Ordering::Acquire));
    let chat = chat_task.await.unwrap();
    assert_eq!(chat.status, 503);
    assert!(chat.body.contains("server_shutting_down"));

    daemon.trigger_shutdown();
    actor_task.await.unwrap();
    srv_task.await.unwrap().unwrap();
}

#[tokio::test]
async fn load_failure_and_unexpected_runner_crash_transition_to_failed_and_recover() {
    let tok = make_test_tokenizer();
    let (crash_tx, crash_rx) = oneshot::channel();
    let (_tx_rec, exit_rx_rec) = oneshot::channel();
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
    let (cfg, reg) = (DaemonConfig::default(), make_registry());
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
        .load(load_req("model-a"), tx1)
        .await
        .expect_err("expected load failure");
    assert_eq!(collect_progress(rx1).await, vec!["spawning", "error"]);
    assert!(err.to_string().contains("out of VRAM"));
    let snap = daemon.lifecycle_snapshot();
    assert_eq!(snap.state, DaemonStateKind::Failed);
    assert!(snap
        .last_error
        .as_deref()
        .unwrap_or("")
        .contains("out of VRAM"));

    // 2. Recover -> Ready(model-a)
    let (tx2, _rx2) = mpsc::channel(16);
    assert_eq!(
        daemon
            .lifecycle()
            .load(load_req("model-a"), tx2)
            .await
            .unwrap()
            .state,
        DaemonStateKind::Ready
    );
    assert!(daemon.active_session().is_some());

    // 3. Unexpected crash -> Failed
    crash_tx
        .send(RunnerExit {
            exit_code: Some(139),
            message: "SIGSEGV".into(),
        })
        .unwrap();
    wait_for_state(&daemon, DaemonStateKind::Failed).await;
    assert!(daemon.active_session().is_none());
    assert!(daemon
        .lifecycle_snapshot()
        .last_error
        .as_deref()
        .unwrap_or("")
        .contains("SIGSEGV"));

    // 4. Recover -> Ready(model-b)
    let (tx3, _rx3) = mpsc::channel(16);
    let recovered = daemon
        .lifecycle()
        .load(load_req("model-b"), tx3)
        .await
        .unwrap();
    assert_eq!(
        (recovered.state, recovered.active_model.as_deref()),
        (DaemonStateKind::Ready, Some("model-b"))
    );

    daemon.trigger_shutdown();
    actor_task.await.unwrap();
}

#[tokio::test]
async fn http_data_plane_status_matrix_across_all_six_states() {
    let tok = make_test_tokenizer();
    let load_entered = Arc::new(Notify::new());
    let (load_release_tx, load_release_rx) = oneshot::channel();
    let req_started = Arc::new(Notify::new());
    let (req_release_tx, req_release_rx) = oneshot::channel();
    let (unload_release_tx, unload_release_rx) = oneshot::channel();
    let ctrl_a = MockControl::new_with(Some(unload_release_rx));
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
    let (cfg, reg) = (DaemonConfig::default(), make_registry());
    let (daemon, actor_task) = DaemonState::start(
        cfg.clone(),
        reg.clone(),
        backend,
        static_config_loader(cfg, reg),
    );
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let srv_task = tokio::spawn(serve_daemon_tcp(listener, Arc::clone(&daemon)));

    // State 1: Unloaded
    let r = http_tcp(addr, "GET", "/health", None).await;
    assert_eq!(
        (r.status, r.json()["state"].as_str()),
        (200, Some("unloaded"))
    );
    assert_eq!(http_tcp(addr, "GET", "/ready", None).await.status, 503);
    let r = http_tcp(addr, "GET", "/v1/models", None).await;
    assert_eq!((r.status, r.json()["data"].clone()), (200, json!([])));
    let r = http_tcp(addr, "POST", "/v1/chat/completions", Some("{}")).await;
    assert_eq!(
        (
            r.status,
            r.header("retry-after"),
            r.json()["error"]["code"].as_str()
        ),
        (503, None, Some("no_model_loaded"))
    );
    assert_eq!(http_tcp(addr, "GET", "/", None).await.status, 200);
    assert_eq!(http_tcp(addr, "GET", "/dashboard", None).await.status, 200);
    let prom = http_tcp(addr, "GET", "/metrics", None).await;
    assert_eq!(prom.status, 200);
    assert!(prom
        .body
        .contains(r#"xedeek_daemon_state{state="unloaded"} 1"#));
    assert_eq!(
        http_tcp(addr, "GET", "/api/metrics", None).await.status,
        200
    );

    // State 2: Loading
    let lc = Arc::clone(daemon.lifecycle());
    let load_task = tokio::spawn(async move {
        let (tx, _rx) = mpsc::channel(16);
        lc.load(load_req("model-a"), tx).await
    });
    load_entered.notified().await;
    wait_for_state(&daemon, DaemonStateKind::Loading).await;
    assert_transitioning_http(addr, "loading").await;

    // State 3: Ready
    load_release_tx.send(()).unwrap();
    load_task.await.unwrap().unwrap();
    let r = http_tcp(addr, "GET", "/ready", None).await;
    assert_eq!(r.status, 200);
    let rj = r.json();
    assert_eq!(
        (
            rj["status"].as_str(),
            rj["model"].as_str(),
            rj["max_batch_size"].as_u64(),
            rj["available_slots"].as_u64()
        ),
        (Some("ready"), Some("model-a"), Some(1), Some(1))
    );
    assert_eq!(
        http_tcp(addr, "GET", "/v1/models", None).await.json()["data"][0]["id"],
        "model-a"
    );

    // State 4: Draining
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
    let lc2 = Arc::clone(daemon.lifecycle());
    let unload_task = tokio::spawn(async move { lc2.unload(false).await });
    wait_for_state(&daemon, DaemonStateKind::Draining).await;
    assert_transitioning_http(addr, "draining").await;

    // State 5: Unloading
    req_release_tx.send(()).unwrap();
    assert_eq!(inflight.await.unwrap().status, 200);
    unload_entered.notified().await;
    wait_for_state(&daemon, DaemonStateKind::Unloading).await;
    assert_transitioning_http(addr, "unloading").await;
    unload_release_tx.send(()).unwrap();
    unload_task.await.unwrap().unwrap();

    // State 6: Failed
    let (tx_fail, _rx_fail) = mpsc::channel(16);
    let _ = daemon.lifecycle().load(load_req("model-b"), tx_fail).await;
    assert_eq!(daemon.lifecycle_snapshot().state, DaemonStateKind::Failed);
    assert_eq!(
        http_tcp(addr, "GET", "/health", None).await.json()["state"],
        "failed"
    );
    let r = http_tcp(addr, "GET", "/ready", None).await;
    assert_eq!(r.status, 503);
    assert_eq!(
        r.json()["reason"],
        xedeek_runtime::telemetry::REDACTED_DAEMON_ERROR
    );
    assert!(!r.body.contains("/var/private/secret"));
    let r = http_tcp(addr, "POST", "/v1/chat/completions", Some("{}")).await;
    assert_eq!((r.status, r.header("retry-after")), (503, None));
    assert_eq!(r.json()["error"]["code"], "model_load_failed");
    assert_eq!(
        r.json()["error"]["message"],
        xedeek_runtime::telemetry::REDACTED_DAEMON_ERROR
    );
    assert!(!r.body.contains("/var/private/secret"));
    let r = http_tcp(addr, "POST", "/v1/completions", Some("{}")).await;
    assert_eq!(r.status, 503);
    assert!(!r.body.contains("/var/private/secret"));
    let r = http_tcp(addr, "GET", "/api/metrics", None).await;
    assert_eq!(r.status, 200);
    assert!(!r.body.contains("/var/private/secret"));
    assert_eq!(
        r.json()["daemon"]["last_error"],
        xedeek_runtime::telemetry::REDACTED_DAEMON_ERROR
    );
    assert!(daemon
        .lifecycle_snapshot()
        .last_error
        .as_deref()
        .unwrap_or("")
        .contains("/var/private/secret"));
    assert!(http_tcp(addr, "GET", "/metrics", None)
        .await
        .body
        .contains(r#"xedeek_daemon_state{state="failed"} 1"#));

    daemon.trigger_shutdown();
    actor_task.await.unwrap();
    srv_task.await.unwrap().unwrap();
}

#[tokio::test]
async fn two_tier_idle_watchdog_enters_idle_then_auto_unloads() {
    tokio::time::pause();
    let tok = make_test_tokenizer();
    let (_exit_tx, exit_rx) = oneshot::channel();
    let ctrl = MockControl::new();
    let (idle_notified, shutdown_entered) = (
        Arc::clone(&ctrl.idle_notified),
        Arc::clone(&ctrl.shutdown_entered),
    );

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
        .load(load_req("model-a"), tx)
        .await
        .unwrap();
    assert!(!daemon.lifecycle_snapshot().gpu_idle);

    tokio::time::advance(Duration::from_secs(11)).await;
    idle_notified.notified().await;
    assert_eq!(ctrl.idle_calls.load(Ordering::Relaxed), 1);
    let snap = daemon.lifecycle_snapshot();
    assert_eq!(
        (snap.state, snap.gpu_idle, snap.keep_alive_remaining_s),
        (DaemonStateKind::Ready, true, Some(20))
    );

    tokio::time::advance(Duration::from_secs(21)).await;
    shutdown_entered.notified().await;
    wait_for_state(&daemon, DaemonStateKind::Unloaded).await;
    assert_eq!(ctrl.shutdown_calls.load(Ordering::Relaxed), 1);
    assert!(!ctrl.last_force.load(Ordering::Acquire) && daemon.active_session().is_none());

    daemon.trigger_shutdown();
    actor_task.await.unwrap();
}

#[tokio::test]
async fn control_plane_uds_routes_status_models_load_unload_and_reload() {
    let dir = tempfile::tempdir().unwrap();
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

    let mut updated_reg = make_registry();
    updated_reg.insert("model-c", ModelSpec::new("c")).unwrap();
    let loader = static_config_loader(
        DaemonConfig {
            port: 9091,
            ..DaemonConfig::default()
        },
        updated_reg,
    );
    let (daemon, actor_task) =
        DaemonState::start(DaemonConfig::default(), make_registry(), backend, loader);
    let uds_listener = bind_control_uds(&sock_path).unwrap();
    let (srv_sock, srv_state) = (sock_path.clone(), Arc::clone(&daemon));
    let uds_task = tokio::spawn(async move {
        serve_control_uds_listener(uds_listener, &srv_sock, srv_state).await
    });

    let status = uds_status(&sock_path).await;
    assert_eq!(
        (status.lifecycle.state, status.generation),
        (DaemonStateKind::Unloaded, 0)
    );

    let (st, body) = http_uds(&sock_path, "GET", "/v1/daemon/models", None).await;
    assert_eq!(st, 200);
    let models: DaemonModelsResponse = serde_json::from_str(&body).unwrap();
    assert_eq!(models.models.len(), 2);
    assert!(models.active_model.is_none());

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
        .map(|l| {
            serde_json::from_str::<LifecycleProgressEvent>(l)
                .unwrap()
                .stage
        })
        .collect();
    assert_eq!(stages, vec!["spawning", "loading", "ready"]);

    let (st, body) = http_uds(&sock_path, "POST", "/v1/daemon/unload", Some("{}")).await;
    assert_eq!(st, 200);
    let unload: UnloadResponse = serde_json::from_str(&body).unwrap();
    assert_eq!(
        (unload.status.as_str(), unload.lifecycle.state),
        ("unloaded", DaemonStateKind::Unloaded)
    );

    let (st, body) = http_uds(&sock_path, "POST", "/v1/daemon/reload-config", None).await;
    assert_eq!(st, 200);
    let reload: ReloadConfigResponse = serde_json::from_str(&body).unwrap();
    assert_eq!(
        (
            reload.status.as_str(),
            reload.models_count,
            reload.daemon.port
        ),
        ("reloaded", 3, 9091)
    );

    daemon.trigger_shutdown();
    actor_task.await.unwrap();
    uds_task.await.unwrap().unwrap();
    assert!(!sock_path.exists());
}

struct SpecAwareBackend {
    tok: Arc<BpeTokenizer>,
    spawns: Mutex<Vec<(String, Option<bool>)>>,
    exit_txs: Mutex<Vec<oneshot::Sender<RunnerExit>>>,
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
            .unwrap()
            .push((req.model_id.clone(), req.spec.spec_enabled));
        let has_draft =
            xedeek_hf::has_available_draft(&req.spec.model, req.spec.draft_model.as_deref());
        let engine = Arc::new(SpecMockEngine {
            model_name: req.model_id.clone(),
            dflash2_enabled: req.spec.spec_enabled.unwrap_or(has_draft),
        });
        let (exit_tx, exit_rx) = oneshot::channel();
        self.exit_txs.lock().unwrap().push(exit_tx);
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
            runtime_info: engine.runtime_info(),
            engine,
            tokenizer: Arc::clone(&self.tok),
            session_cfg: SessionConfig::default(),
            load_ms: 5.0,
            exit_rx,
            control: MockControl::new(),
        })
    }
}

#[tokio::test]
async fn spec_enabled_toggle_propagates_to_runner_and_status() {
    let tmp = tempfile::tempdir().unwrap();
    let sock_path = tmp.path().join("daemon-spec.sock");
    let backend = Arc::new(SpecAwareBackend {
        tok: make_test_tokenizer(),
        spawns: Mutex::new(Vec::new()),
        exit_txs: Mutex::new(Vec::new()),
    });

    let mut reg = ModelRegistry::new();
    let mut with_draft = ModelSpec::new("a");
    with_draft.draft_model = Some("a-draft".into());
    reg.insert("model-with-draft", with_draft).unwrap();
    let mut spec_disabled = ModelSpec::new("c");
    spec_disabled.draft_model = Some("c-draft".into());
    spec_disabled.spec_enabled = Some(false);
    reg.insert("model-spec-disabled", spec_disabled).unwrap();
    reg.insert("model-no-draft", ModelSpec::new("b")).unwrap();

    let cfg = DaemonConfig::default();
    let loader = static_config_loader(cfg.clone(), reg.clone());
    let (daemon, actor_task) = DaemonState::start(
        cfg,
        reg,
        Arc::clone(&backend) as Arc<dyn RunnerBackend>,
        loader,
    );
    let uds_listener = bind_control_uds(&sock_path).unwrap();
    let (srv_sock, srv_state) = (sock_path.clone(), Arc::clone(&daemon));
    let uds_task = tokio::spawn(async move {
        serve_control_uds_listener(uds_listener, &srv_sock, srv_state).await
    });

    assert!(!uds_status(&sock_path).await.spec_enabled);

    let (st, body) = http_uds(
        &sock_path,
        "POST",
        "/v1/daemon/load",
        Some(r#"{"model_id":"model-with-draft"}"#),
    )
    .await;
    assert_eq!(st, 200);
    assert!(body.contains(r#""stage":"ready""#));
    let s = uds_status(&sock_path).await;
    assert_eq!((s.spec_enabled, s.generation), (true, 1));

    assert_eq!(
        http_uds(
            &sock_path,
            "POST",
            "/v1/daemon/load",
            Some(r#"{"model_id":"model-with-draft","spec_enabled":true}"#)
        )
        .await
        .0,
        200
    );
    let s = uds_status(&sock_path).await;
    assert_eq!((s.spec_enabled, s.generation), (true, 1));

    let (st, body) = http_uds(
        &sock_path,
        "POST",
        "/v1/daemon/load",
        Some(r#"{"model_id":"model-with-draft","spec_enabled":false}"#),
    )
    .await;
    assert_eq!(st, 200);
    assert!(body.contains(r#""stage":"ready""#));
    let s = uds_status(&sock_path).await;
    assert_eq!((s.spec_enabled, s.generation), (false, 2));

    let (st, body) = http_uds(
        &sock_path,
        "POST",
        "/v1/daemon/load",
        Some(r#"{"model_id":"model-with-draft","spec_enabled":true}"#),
    )
    .await;
    assert_eq!(st, 200);
    assert!(body.contains(r#""stage":"ready""#));
    let s = uds_status(&sock_path).await;
    assert_eq!((s.spec_enabled, s.generation), (true, 3));

    let (st, body) = http_uds(
        &sock_path,
        "POST",
        "/v1/daemon/load",
        Some(r#"{"model_id":"model-no-draft","spec_enabled":true}"#),
    )
    .await;
    assert_eq!(st, 200);
    assert!(body.contains(r#""stage":"error""#) && body.contains("draft_model"));
    let s = uds_status(&sock_path).await;
    assert_eq!(
        (
            s.lifecycle.active_model.as_deref(),
            s.spec_enabled,
            s.generation
        ),
        (Some("model-with-draft"), true, 3)
    );

    let (st, body) = http_uds(
        &sock_path,
        "POST",
        "/v1/daemon/load",
        Some(r#"{"model_id":"model-spec-disabled"}"#),
    )
    .await;
    assert_eq!(st, 200);
    assert!(body.contains(r#""stage":"ready""#));
    let s = uds_status(&sock_path).await;
    assert_eq!((s.spec_enabled, s.generation), (false, 4));

    let (st, body) = http_uds(
        &sock_path,
        "POST",
        "/v1/daemon/load",
        Some(r#"{"model_id":"model-spec-disabled","spec_enabled":true}"#),
    )
    .await;
    assert_eq!(st, 200);
    assert!(body.contains(r#""stage":"ready""#));
    let s = uds_status(&sock_path).await;
    assert_eq!((s.spec_enabled, s.generation), (true, 5));

    assert_eq!(
        *backend.spawns.lock().unwrap(),
        vec![
            ("model-with-draft".to_owned(), None),
            ("model-with-draft".to_owned(), Some(false)),
            ("model-with-draft".to_owned(), Some(true)),
            ("model-spec-disabled".to_owned(), Some(false)),
            ("model-spec-disabled".to_owned(), Some(true)),
        ]
    );
    daemon.trigger_shutdown();
    actor_task.await.unwrap();
    uds_task.await.unwrap().unwrap();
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
        self.recorded.lock().unwrap().push(req.spec);
        let (_exit_tx, exit_rx) = oneshot::channel();
        Ok(SpawnedRunner {
            runner_pid: None,
            engine: MockEngine::fast(Arc::clone(&self.tok), &req.model_id, "ok"),
            tokenizer: Arc::clone(&self.tok),
            runtime_info: ModelRuntimeInfo {
                model_name: req.model_id,
                ..Default::default()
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
    let tmp = tempfile::tempdir().unwrap();
    let xdg = xedeek_core::XdgPaths {
        config_dir: tmp.path().join("config"),
        data_dir: tmp.path().join("data"),
        state_dir: tmp.path().join("state"),
        cache_dir: tmp.path().join("cache"),
        runtime_dir: tmp.path().join("run"),
    };
    let backend = Arc::new(RecordingSpecBackend {
        tok: make_test_tokenizer(),
        recorded: Mutex::new(Vec::new()),
    });

    let mut reg = ModelRegistry::new();
    let mut rel_spec = ModelSpec::new("qwen4");
    rel_spec.tokenizer = Some("qwen4/tokenizer.json".into());
    reg.insert("rel-model", rel_spec).unwrap();
    reg.insert("abs-model", ModelSpec::new("/opt/fixed/qwen4"))
        .unwrap();

    let loader = static_config_loader(
        DaemonConfig {
            models_dir: tmp.path().join("custom-models"),
            ..DaemonConfig::default()
        },
        reg.clone(),
    );
    let (daemon, actor_task) = DaemonState::start_with_xdg(
        DaemonConfig::default(),
        reg,
        xdg.clone(),
        Arc::clone(&backend) as Arc<dyn RunnerBackend>,
        loader,
    );

    let (ptx, _prx) = mpsc::channel(8);
    daemon
        .lifecycle()
        .load(load_req("rel-model"), ptx.clone())
        .await
        .unwrap();
    daemon.lifecycle().reload_config().await.unwrap();
    daemon
        .lifecycle()
        .load(load_req("abs-model"), ptx.clone())
        .await
        .unwrap();
    daemon
        .lifecycle()
        .load(load_req("rel-model"), ptx)
        .await
        .unwrap();

    let specs = backend.recorded.lock().unwrap().clone();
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
    actor_task.await.unwrap();
}
