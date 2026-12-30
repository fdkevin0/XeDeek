//! Tier 1 integration tests for `xedeek-server` v2 daemon dual-lifetime state,
//! `LifecycleActor` state machine, data-plane HTTP status matrix across all 6 states,
//! UDS control-plane router, two-tier idle watchdog, and cache isolation across switches.

mod common;

use std::net::SocketAddr;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::Duration;

use serde::de::DeserializeOwned;
use serde_json::json;
use tokio::net::TcpListener;
use tokio::sync::{mpsc, oneshot, Notify};
use xedeek_core::{ModelRegistry, ModelSpec};
use xedeek_runtime::telemetry::{DaemonStateKind, REDACTED_DAEMON_ERROR};
use xedeek_server::DaemonConfig;
use xedeek_server::{
    bind_control_uds, serve_control_uds_listener, serve_daemon_tcp, DaemonModelsResponse,
    DaemonState, DaemonStatusResponse, LifecycleProgressEvent, ReloadConfigResponse, RunnerBackend,
    RunnerExit, SessionConfig, UnloadResponse,
};
use xedeek_sys::XdgPaths;

use common::stub::{ScriptedBackend, SpawnPlan, StubControl, StubEngine};
use common::{
    assert_json_subset, collect_progress, http_tcp, http_uds, load_ok, load_req, qwen_tokenizer,
    start_daemon, static_config_loader, wait_for_state,
};

fn make_registry() -> ModelRegistry {
    let mut reg = ModelRegistry::new();
    reg.insert("model-a", ModelSpec::new("a")).unwrap();
    reg.insert("model-b", ModelSpec::new("b")).unwrap();
    reg
}

async fn uds_json<T: DeserializeOwned>(
    sock: &Path,
    method: &str,
    path: &str,
    body: Option<&str>,
) -> T {
    let r = http_uds(sock, method, path, body).await;
    assert_eq!(r.status, 200, "UDS {method} {path}: {}", r.body);
    serde_json::from_str(&r.body).expect("parse UDS JSON")
}

async fn uds_status(sock: &Path) -> DaemonStatusResponse {
    uds_json(sock, "GET", "/v1/daemon/status", None).await
}

async fn uds_load_ready(sock: &Path, body: &str) -> DaemonStatusResponse {
    let r = http_uds(sock, "POST", "/v1/daemon/load", Some(body)).await;
    assert!(
        r.status == 200 && r.body.contains(r#""stage":"ready""#),
        "{}",
        r.body
    );
    uds_status(sock).await
}

fn spawn_uds(
    sock: &Path,
    daemon: &Arc<DaemonState>,
) -> tokio::task::JoinHandle<std::io::Result<()>> {
    let listener = bind_control_uds(sock).unwrap();
    let (srv_sock, srv_state) = (sock.to_path_buf(), Arc::clone(daemon));
    tokio::spawn(async move { serve_control_uds_listener(listener, &srv_sock, srv_state).await })
}

async fn spawn_tcp(
    daemon: &Arc<DaemonState>,
) -> (SocketAddr, tokio::task::JoinHandle<std::io::Result<()>>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let task = tokio::spawn(serve_daemon_tcp(listener, Arc::clone(daemon)));
    (addr, task)
}

async fn assert_transitioning_http(addr: SocketAddr, expected_state: &str) {
    assert_eq!(
        http_tcp(addr, "GET", "/health", None).await.ok_json()["state"],
        expected_state
    );
    assert_eq!(http_tcp(addr, "GET", "/ready", None).await.status, 503);
    let r = http_tcp(addr, "POST", "/v1/chat/completions", Some("{}")).await;
    assert_eq!(r.status, 503);
    assert_eq!(r.header("retry-after"), Some("2"));
    assert_eq!(r.json()["error"]["code"], "model_transitioning");
}

#[tokio::test(start_paused = true)]
async fn lifecycle_state_machine_switch_unload_and_cache_reset() {
    let tok = qwen_tokenizer();
    let (tx_a, rx_a) = oneshot::channel();
    let ctrl_a = StubControl::new();
    let (ctrl_b, rx_b) = StubControl::exits_on_shutdown();

    let eng_a = StubEngine::text(Arc::clone(&tok), "model-a", "hello from A").build();
    let eng_b = StubEngine::text(Arc::clone(&tok), "model-b", "hello from B").build();
    let plans = vec![
        SpawnPlan::ok(41001, eng_a, Arc::clone(&ctrl_a), rx_a),
        SpawnPlan::ok(41002, eng_b, Arc::clone(&ctrl_b), rx_b),
    ];
    let backend = ScriptedBackend::queued(tok, plans);
    let (daemon, actor) = start_daemon(DaemonConfig::default(), make_registry(), backend);
    assert_eq!(daemon.lifecycle_snapshot().state, DaemonStateKind::Unloaded);
    assert!(daemon.active_session().is_none());

    let (snap1, stages1) = load_ok(&daemon, "model-a").await;
    assert_eq!(stages1, vec!["spawning", "loading", "ready"]);
    assert_eq!(snap1.state, DaemonStateKind::Ready);
    assert_eq!(
        (snap1.active_model.as_deref(), snap1.runner_pid),
        (Some("model-a"), Some(41001))
    );

    let session_a = daemon.active_session().expect("session A active");
    assert_eq!(session_a.generation, 1);
    assert!(Arc::ptr_eq(daemon.vision_cache(), session_a.vision_cache()));
    assert_eq!(session_a.record_prompt_lcp(&[10, 20, 30], 0).best_lcp, 0);
    assert_eq!(session_a.record_prompt_lcp(&[10, 20, 30], 0).best_lcp, 3);
    drop(session_a);

    let ((snap2, stages2), ()) = tokio::join!(load_ok(&daemon, "model-b"), async {
        ctrl_a.shutdown_entered.notified().await;
        // A 95B runner can take over six seconds to exit after acknowledging shutdown.
        assert!(
            tokio::time::timeout(Duration::from_secs(7), ctrl_a.shutdown_entered.notified())
                .await
                .is_err()
        );
        assert_eq!(
            daemon.lifecycle_snapshot().state,
            DaemonStateKind::Unloading
        );
        assert!(daemon.active_session().is_none());
        tx_a.send(RunnerExit {
            exit_code: Some(0),
            message: "model-a exited".into(),
        })
        .unwrap();
    });
    assert_eq!(
        stages2,
        vec!["draining", "unloading", "spawning", "loading", "ready"]
    );
    assert_eq!(snap2.state, DaemonStateKind::Ready);
    assert_eq!(
        (snap2.active_model.as_deref(), snap2.runner_pid),
        (Some("model-b"), Some(41002))
    );
    assert_eq!(ctrl_a.shutdown_calls.load(Ordering::Relaxed), 1);

    let session_b = daemon.active_session().expect("session B active");
    assert_eq!(session_b.generation, 2);
    assert!(Arc::ptr_eq(daemon.vision_cache(), session_b.vision_cache()));
    assert_eq!(session_b.record_prompt_lcp(&[10, 20, 30], 0).best_lcp, 0);

    let snap3 = daemon.lifecycle().unload(false).await.unwrap();
    assert_eq!(snap3.state, DaemonStateKind::Unloaded);
    assert!(session_b.is_cancelled());
    assert!(session_b.try_acquire_all_slots().is_none());
    assert!(snap3.active_model.is_none() && daemon.active_session().is_none());
    assert_eq!(ctrl_b.shutdown_calls.load(Ordering::Relaxed), 1);

    daemon.trigger_shutdown();
    actor.await.unwrap();
}

#[tokio::test(start_paused = true)]
async fn switch_escalates_then_blocks_retries_until_exit_is_confirmed() {
    let (exit_tx, exit_rx) = oneshot::channel();
    let control = StubControl::new();
    let (next, rx) = StubControl::exits_on_shutdown();
    let backend = ScriptedBackend::queued(
        qwen_tokenizer(),
        vec![
            SpawnPlan::ok(
                41001,
                StubEngine::empty("model-a").build(),
                Arc::clone(&control),
                exit_rx,
            ),
            SpawnPlan::ok(41002, StubEngine::empty("model-b").build(), next, rx),
        ],
    );
    let (daemon, actor) = start_daemon(DaemonConfig::default(), make_registry(), backend.clone());
    load_ok(&daemon, "model-a").await;
    let progress = daemon.spawn_load_model(load_req("model-b"));
    assert_eq!(
        collect_progress(progress).await,
        ["draining", "unloading", "error"]
    );
    assert_eq!(control.shutdown_calls.load(Ordering::Relaxed), 2);
    assert!(control.last_force.load(Ordering::Acquire));
    assert_eq!(daemon.lifecycle_snapshot().state, DaemonStateKind::Failed);
    assert!(daemon.active_session().is_none());

    let retry = daemon.spawn_load_model(load_req("model-b"));
    assert_eq!(collect_progress(retry).await, ["error"]);
    assert_eq!(backend.spawns.lock().unwrap().len(), 1);

    exit_tx
        .send(RunnerExit {
            exit_code: None,
            message: "signal".into(),
        })
        .unwrap();
    let (snap, _) = load_ok(&daemon, "model-b").await;
    assert_eq!(snap.runner_pid, Some(41002));
    daemon.trigger_shutdown();
    actor.await.unwrap();
}

#[tokio::test]
async fn closed_supervisor_channel_cannot_authorize_a_new_runner() {
    let (exit_tx, exit_rx) = oneshot::channel();
    let control = StubControl::new();
    let backend = ScriptedBackend::queued(
        qwen_tokenizer(),
        vec![SpawnPlan::ok(
            41001,
            StubEngine::empty("model-a").build(),
            Arc::clone(&control),
            exit_rx,
        )],
    );
    let (daemon, actor) = start_daemon(DaemonConfig::default(), make_registry(), backend.clone());
    load_ok(&daemon, "model-a").await;
    let (result, ()) = tokio::join!(daemon.lifecycle().unload(false), async {
        control.shutdown_entered.notified().await;
        drop(exit_tx);
    });
    assert!(result.unwrap_err().to_string().contains("confirm exit"));
    let progress = daemon.spawn_load_model(load_req("model-b"));
    assert_eq!(collect_progress(progress).await, ["error"]);
    assert_eq!(backend.spawns.lock().unwrap().len(), 1);
    daemon.trigger_shutdown();
    actor.await.unwrap();
}

#[tokio::test]
async fn force_unload_cancels_in_flight_request_immediately() {
    let tok = qwen_tokenizer();
    let (ctrl, exit_rx) = StubControl::exits_on_shutdown();
    let req_started = Arc::new(Notify::new());
    let cancelled_flag = Arc::new(AtomicBool::new(false));
    let cancelled_notify = Arc::new(Notify::new());

    let engine = StubEngine::text(Arc::clone(&tok), "model-a", "blocked-reply")
        .split_gate(
            Vec::new(),
            Arc::clone(&req_started),
            None,
            Some((Arc::clone(&cancelled_flag), Arc::clone(&cancelled_notify))),
        )
        .build();
    let backend = ScriptedBackend::queued(
        tok,
        vec![SpawnPlan::ok(42001, engine, Arc::clone(&ctrl), exit_rx)],
    );
    let (daemon, actor) = start_daemon(DaemonConfig::default(), make_registry(), backend);

    load_ok(&daemon, "model-a").await;
    let (addr, srv_task) = spawn_tcp(&daemon).await;

    let body = r#"{"messages":[{"role":"user","content":"hi"}]}"#;
    let chat_task =
        tokio::spawn(
            async move { http_tcp(addr, "POST", "/v1/chat/completions", Some(body)).await },
        );
    req_started.notified().await;
    let snap = daemon.lifecycle().unload(true).await.unwrap();
    cancelled_notify.notified().await;

    assert!(cancelled_flag.load(Ordering::Acquire) && ctrl.last_force.load(Ordering::Acquire));
    assert_eq!(snap.state, DaemonStateKind::Unloaded);
    let chat = chat_task.await.unwrap();
    assert!(chat.status == 503 && chat.body.contains("server_shutting_down"));

    daemon.trigger_shutdown();
    actor.await.unwrap();
    srv_task.await.unwrap().unwrap();
}

#[tokio::test]
async fn load_failure_and_unexpected_runner_crash_transition_to_failed_and_recover() {
    let tok = qwen_tokenizer();
    let (crash_tx, crash_rx) = oneshot::channel();
    let (ctrl_rec, exit_rx_rec) = StubControl::exits_on_shutdown();
    let eng_a = StubEngine::text(Arc::clone(&tok), "model-a", "ok").build();
    let eng_b = StubEngine::text(Arc::clone(&tok), "model-b", "recovered").build();
    let backend = ScriptedBackend::queued(
        tok,
        vec![
            SpawnPlan::Fail("out of VRAM".into()),
            SpawnPlan::ok(43001, eng_a, StubControl::new(), crash_rx),
            SpawnPlan::ok(43002, eng_b, ctrl_rec, exit_rx_rec),
        ],
    );
    let (daemon, actor) = start_daemon(DaemonConfig::default(), make_registry(), backend);

    let (tx1, rx1) = mpsc::channel(16);
    let err = daemon
        .lifecycle()
        .load(load_req("model-a"), tx1)
        .await
        .unwrap_err();
    assert_eq!(collect_progress(rx1).await, vec!["spawning", "error"]);
    assert!(err.to_string().contains("out of VRAM"));
    let snap = daemon.lifecycle_snapshot();
    assert_eq!(snap.state, DaemonStateKind::Failed);
    assert!(snap
        .last_error
        .as_deref()
        .unwrap_or("")
        .contains("out of VRAM"));

    assert_eq!(
        load_ok(&daemon, "model-a").await.0.state,
        DaemonStateKind::Ready
    );
    assert!(daemon.active_session().is_some());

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

    let (recovered, _) = load_ok(&daemon, "model-b").await;
    assert_eq!(recovered.state, DaemonStateKind::Ready);
    assert_eq!(recovered.active_model.as_deref(), Some("model-b"));

    daemon.trigger_shutdown();
    actor.await.unwrap();
}

struct SixStateDaemon {
    daemon: Arc<DaemonState>,
    actor: tokio::task::JoinHandle<()>,
    addr: SocketAddr,
    srv_task: tokio::task::JoinHandle<std::io::Result<()>>,
    _dir: tempfile::TempDir,
    sock: PathBuf,
    uds_task: tokio::task::JoinHandle<std::io::Result<()>>,
    load_entered: Arc<Notify>,
    load_release: Arc<Notify>,
    req_started: Arc<Notify>,
    req_release: Arc<Notify>,
    unload_entered: Arc<Notify>,
    unload_release: Arc<Notify>,
}

impl SixStateDaemon {
    async fn setup() -> Self {
        let tok = qwen_tokenizer();
        let load_entered = Arc::new(Notify::new());
        let load_release = Arc::new(Notify::new());
        let req_started = Arc::new(Notify::new());
        let req_release = Arc::new(Notify::new());
        let unload_release = Arc::new(Notify::new());
        let (exit_tx_a, exit_rx_a) = oneshot::channel();
        let ctrl_a = StubControl::with(Some(Arc::clone(&unload_release)), Some(exit_tx_a));
        let unload_entered = Arc::clone(&ctrl_a.shutdown_entered);

        let engine_a = StubEngine::text(Arc::clone(&tok), "model-a", "blocked-reply")
            .split_gate(
                Vec::new(),
                Arc::clone(&req_started),
                Some(Arc::clone(&req_release)),
                None,
            )
            .build();
        let backend = ScriptedBackend::queued(
            tok,
            vec![
                SpawnPlan::Succeed {
                    pid: Some(44001),
                    engine: engine_a,
                    control: ctrl_a,
                    exit_rx: exit_rx_a,
                    gate: Some((Arc::clone(&load_entered), Arc::clone(&load_release))),
                },
                SpawnPlan::Fail("corrupt weights at /var/private/secret/model.safetensors".into()),
            ],
        );
        let (daemon, actor) = start_daemon(DaemonConfig::default(), make_registry(), backend);
        let (addr, srv_task) = spawn_tcp(&daemon).await;
        let dir = tempfile::tempdir().unwrap();
        let sock = dir.path().join("daemon.sock");
        let uds_task = spawn_uds(&sock, &daemon);
        Self {
            daemon,
            actor,
            addr,
            srv_task,
            _dir: dir,
            sock,
            uds_task,
            load_entered,
            load_release,
            req_started,
            req_release,
            unload_entered,
            unload_release,
        }
    }

    async fn shutdown(self) {
        self.daemon.trigger_shutdown();
        self.actor.await.unwrap();
        self.srv_task.await.unwrap().unwrap();
        self.uds_task.await.unwrap().unwrap();
    }
}

#[tokio::test]
async fn http_data_plane_status_matrix_unloaded_loading_and_ready() {
    let f = SixStateDaemon::setup().await;

    // State 1: Unloaded
    assert_eq!(
        http_tcp(f.addr, "GET", "/health", None).await.ok_json()["state"],
        "unloaded"
    );
    assert_eq!(http_tcp(f.addr, "GET", "/ready", None).await.status, 503);
    assert_eq!(
        http_tcp(f.addr, "GET", "/v1/models", None).await.ok_json()["data"],
        json!([])
    );
    let r = http_tcp(f.addr, "POST", "/v1/chat/completions", Some("{}")).await;
    assert_eq!(r.status, 503);
    assert_eq!(r.header("retry-after"), None);
    assert_eq!(r.json()["error"]["code"], "no_model_loaded");
    assert_eq!(http_tcp(f.addr, "GET", "/", None).await.status, 200);
    assert_eq!(
        http_tcp(f.addr, "GET", "/dashboard", None).await.status,
        200
    );
    let prom = http_tcp(f.addr, "GET", "/metrics", None).await;
    assert!(
        prom.status == 200
            && prom
                .body
                .contains(r#"xedeek_daemon_state{state="unloaded"} 1"#)
    );
    assert_eq!(
        http_tcp(f.addr, "GET", "/api/metrics", None).await.status,
        200
    );

    // State 2: Loading
    let lc = Arc::clone(f.daemon.lifecycle());
    let load_task = tokio::spawn(async move {
        let (tx, _rx) = mpsc::channel(16);
        lc.load(load_req("model-a"), tx).await
    });
    f.load_entered.notified().await;
    wait_for_state(&f.daemon, DaemonStateKind::Loading).await;
    assert_transitioning_http(f.addr, "loading").await;
    assert_eq!(
        uds_status(&f.sock).await.lifecycle.state,
        DaemonStateKind::Loading
    );

    // State 3: Ready
    f.load_release.notify_one();
    load_task.await.unwrap().unwrap();
    assert_json_subset(
        &http_tcp(f.addr, "GET", "/ready", None).await.ok_json(),
        &json!({"status": "ready", "model": "model-a", "max_batch_size": 1, "available_slots": 1}),
    );
    assert_eq!(
        http_tcp(f.addr, "GET", "/v1/models", None).await.ok_json()["data"][0]["id"],
        "model-a"
    );

    f.unload_release.notify_one();
    f.shutdown().await;
}

#[tokio::test]
async fn http_data_plane_status_matrix_draining_unloading_and_failed() {
    let f = SixStateDaemon::setup().await;
    let lc = Arc::clone(f.daemon.lifecycle());
    let load_task = tokio::spawn(async move {
        let (tx, _rx) = mpsc::channel(16);
        lc.load(load_req("model-a"), tx).await
    });
    f.load_entered.notified().await;
    f.load_release.notify_one();
    load_task.await.unwrap().unwrap();

    // State 4: Draining
    let addr = f.addr;
    let body = r#"{"messages":[{"role":"user","content":"hello"}]}"#;
    let inflight =
        tokio::spawn(
            async move { http_tcp(addr, "POST", "/v1/chat/completions", Some(body)).await },
        );
    f.req_started.notified().await;
    let lc2 = Arc::clone(f.daemon.lifecycle());
    let unload_task = tokio::spawn(async move { lc2.unload(false).await });
    wait_for_state(&f.daemon, DaemonStateKind::Draining).await;
    assert_transitioning_http(f.addr, "draining").await;
    assert_eq!(
        uds_status(&f.sock).await.lifecycle.state,
        DaemonStateKind::Draining
    );

    // State 5: Unloading
    f.req_release.notify_one();
    assert_eq!(inflight.await.unwrap().status, 200);
    f.unload_entered.notified().await;
    wait_for_state(&f.daemon, DaemonStateKind::Unloading).await;
    assert_transitioning_http(f.addr, "unloading").await;
    assert_eq!(
        uds_status(&f.sock).await.lifecycle.state,
        DaemonStateKind::Unloading
    );
    f.unload_release.notify_one();
    unload_task.await.unwrap().unwrap();

    // State 6: Failed
    let (tx_fail, _rx_fail) = mpsc::channel(16);
    let _ = f
        .daemon
        .lifecycle()
        .load(load_req("model-b"), tx_fail)
        .await;
    assert_eq!(f.daemon.lifecycle_snapshot().state, DaemonStateKind::Failed);
    assert_eq!(
        http_tcp(f.addr, "GET", "/health", None).await.ok_json()["state"],
        "failed"
    );
    let r = http_tcp(f.addr, "GET", "/ready", None).await;
    assert_eq!(r.status, 503);
    assert_eq!(r.json()["reason"], REDACTED_DAEMON_ERROR);
    assert!(!r.body.contains("/var/private/secret"));
    let r = http_tcp(f.addr, "POST", "/v1/chat/completions", Some("{}")).await;
    assert_eq!(r.status, 503);
    assert_eq!(r.header("retry-after"), None);
    assert_json_subset(
        &r.json(),
        &json!({"error": {"code": "model_load_failed", "message": REDACTED_DAEMON_ERROR}}),
    );
    assert!(!r.body.contains("/var/private/secret"));
    let r = http_tcp(f.addr, "POST", "/v1/completions", Some("{}")).await;
    assert!(r.status == 503 && !r.body.contains("/var/private/secret"));
    let r = http_tcp(f.addr, "GET", "/api/metrics", None).await;
    assert!(r.status == 200 && !r.body.contains("/var/private/secret"));
    assert_eq!(r.json()["daemon"]["last_error"], REDACTED_DAEMON_ERROR);
    assert!(f
        .daemon
        .lifecycle_snapshot()
        .last_error
        .as_deref()
        .unwrap_or("")
        .contains("/var/private/secret"));
    assert!(http_tcp(f.addr, "GET", "/metrics", None)
        .await
        .body
        .contains(r#"xedeek_daemon_state{state="failed"} 1"#));

    f.shutdown().await;
}

#[tokio::test(start_paused = true)]
async fn stalled_idle_rpc_releases_slots_without_claiming_idle() {
    let (exit_tx, exit_rx) = oneshot::channel();
    let gate = Arc::new(Notify::new());
    let ctrl = StubControl::with(Some(Arc::clone(&gate)), Some(exit_tx));
    let engine = StubEngine::empty("model-a").build();
    let backend = ScriptedBackend::queued(
        qwen_tokenizer(),
        vec![SpawnPlan::ok(45002, engine, Arc::clone(&ctrl), exit_rx)],
    );
    let (daemon, actor) = start_daemon(DaemonConfig::default(), make_registry(), backend);
    load_ok(&daemon, "model-a").await;
    ctrl.idle_notified.notified().await;
    let session = daemon.active_session().unwrap();
    assert_eq!(session.available_slots(), 0);
    assert!(!daemon.lifecycle().snapshot().await.unwrap().gpu_idle);
    assert_eq!(session.available_slots(), session.max_batch_size());
    gate.notify_one();
    daemon.trigger_shutdown();
    actor.await.unwrap();
}

#[tokio::test]
async fn two_tier_idle_watchdog_enters_idle_then_auto_unloads() {
    tokio::time::pause();
    let tok = qwen_tokenizer();
    let (ctrl, exit_rx) = StubControl::exits_on_shutdown();
    let (idle_notified, shutdown_entered) = (
        Arc::clone(&ctrl.idle_notified),
        Arc::clone(&ctrl.shutdown_entered),
    );

    let eng = StubEngine::text(Arc::clone(&tok), "model-a", "hi").build();
    let backend = ScriptedBackend::queued(
        tok,
        vec![SpawnPlan::ok(45001, eng, Arc::clone(&ctrl), exit_rx)],
    );
    let cfg = DaemonConfig {
        idle_timeout_secs: 10,
        keep_alive_secs: 20,
        ..DaemonConfig::default()
    };
    let (daemon, actor) = start_daemon(cfg, make_registry(), backend);

    load_ok(&daemon, "model-a").await;
    assert!(!daemon.lifecycle_snapshot().gpu_idle);

    tokio::time::advance(Duration::from_secs(11)).await;
    idle_notified.notified().await;
    assert_eq!(ctrl.idle_calls.load(Ordering::Relaxed), 1);
    let snap = daemon.lifecycle_snapshot();
    assert_eq!(snap.state, DaemonStateKind::Ready);
    assert!(snap.gpu_idle && snap.keep_alive_remaining_s == Some(20));

    tokio::time::advance(Duration::from_secs(7)).await;
    assert_eq!(daemon.lifecycle_snapshot().keep_alive_remaining_s, Some(13));
    tokio::time::advance(Duration::from_secs(14)).await;
    shutdown_entered.notified().await;
    wait_for_state(&daemon, DaemonStateKind::Unloaded).await;
    assert_eq!(ctrl.shutdown_calls.load(Ordering::Relaxed), 1);
    assert!(!ctrl.last_force.load(Ordering::Acquire) && daemon.active_session().is_none());

    daemon.trigger_shutdown();
    actor.await.unwrap();
}

#[tokio::test]
async fn control_plane_uds_routes_status_models_load_unload_and_reload() {
    let dir = tempfile::tempdir().unwrap();
    let sock = dir.path().join("daemon.sock");
    let tok = qwen_tokenizer();
    let (ctrl, exit_rx) = StubControl::exits_on_shutdown();
    let eng = StubEngine::text(Arc::clone(&tok), "model-a", "hi").build();
    let backend = ScriptedBackend::queued(tok, vec![SpawnPlan::ok(46001, eng, ctrl, exit_rx)]);

    let mut updated_reg = make_registry();
    updated_reg.insert("model-c", ModelSpec::new("c")).unwrap();
    let loader = static_config_loader(
        DaemonConfig {
            port: 9091,
            ..DaemonConfig::default()
        },
        updated_reg,
    );
    let (daemon, actor) =
        DaemonState::start(DaemonConfig::default(), make_registry(), backend, loader);
    let uds_task = spawn_uds(&sock, &daemon);

    let status = uds_status(&sock).await;
    assert_eq!(
        (status.lifecycle.state, status.generation),
        (DaemonStateKind::Unloaded, 0)
    );

    let models: DaemonModelsResponse = uds_json(&sock, "GET", "/v1/daemon/models", None).await;
    assert!(models.models.len() == 2 && models.active_model.is_none());

    let r = http_uds(
        &sock,
        "POST",
        "/v1/daemon/load",
        Some(r#"{"model_id":"model-a"}"#),
    )
    .await;
    assert_eq!(r.status, 200);
    let stages: Vec<String> = r
        .body
        .lines()
        .map(|l| {
            serde_json::from_str::<LifecycleProgressEvent>(l)
                .unwrap()
                .stage
        })
        .collect();
    assert_eq!(stages, vec!["spawning", "loading", "ready"]);

    let unload: UnloadResponse = uds_json(&sock, "POST", "/v1/daemon/unload", Some("{}")).await;
    assert_eq!(
        (unload.status.as_str(), unload.lifecycle.state),
        ("unloaded", DaemonStateKind::Unloaded)
    );

    let reload: ReloadConfigResponse =
        uds_json(&sock, "POST", "/v1/daemon/reload-config", None).await;
    assert_eq!(reload.status, "reloaded");
    assert_eq!((reload.models_count, reload.daemon.port), (3, 9091));

    daemon.trigger_shutdown();
    actor.await.unwrap();
    uds_task.await.unwrap().unwrap();
    assert!(!sock.exists());
}

#[tokio::test]
async fn spec_enabled_toggle_propagates_to_runner_and_status() {
    let tmp = tempfile::tempdir().unwrap();
    let sock = tmp.path().join("daemon-spec.sock");
    let backend = dynamic_text_backend(|req| {
        let has_draft = req
            .spec
            .draft_model
            .as_deref()
            .is_some_and(|p| !p.as_os_str().is_empty());
        req.spec.spec_enabled.unwrap_or(has_draft)
    });

    let mut reg = ModelRegistry::new();
    let mut with_draft = ModelSpec::new("a");
    with_draft.draft_model = Some("a-draft".into());
    with_draft.weight_precision = Some(xedeek_core::model_registry::WeightPrecision::W4);
    reg.insert("model-with-draft", with_draft).unwrap();
    let mut spec_disabled = ModelSpec::new("c");
    spec_disabled.draft_model = Some("c-draft".into());
    spec_disabled.spec_enabled = Some(false);
    reg.insert("model-spec-disabled", spec_disabled).unwrap();
    reg.insert("model-no-draft", ModelSpec::new("b")).unwrap();

    let dyn_be: Arc<dyn RunnerBackend> = Arc::clone(&backend) as _;
    let (daemon, actor) = start_daemon(DaemonConfig::default(), reg, dyn_be);
    let uds_task = spawn_uds(&sock, &daemon);

    assert!(!uds_status(&sock).await.spec_enabled);

    let s = uds_load_ready(&sock, r#"{"model_id":"model-with-draft"}"#).await;
    assert_eq!((s.spec_enabled, s.generation), (true, 1));
    let s = uds_load_ready(
        &sock,
        r#"{"model_id":"model-with-draft","spec_enabled":true}"#,
    )
    .await;
    assert_eq!((s.spec_enabled, s.generation), (true, 1));
    let s = uds_load_ready(
        &sock,
        r#"{"model_id":"model-with-draft","spec_enabled":false}"#,
    )
    .await;
    assert_eq!((s.spec_enabled, s.generation), (false, 2));
    let s = uds_load_ready(
        &sock,
        r#"{"model_id":"model-with-draft","spec_enabled":true}"#,
    )
    .await;
    assert_eq!((s.spec_enabled, s.generation), (true, 3));

    let err_load = r#"{"model_id":"model-no-draft","spec_enabled":true}"#;
    let r = http_uds(&sock, "POST", "/v1/daemon/load", Some(err_load)).await;
    assert!(
        r.status == 200 && r.body.contains(r#""stage":"error""#) && r.body.contains("draft_model")
    );
    let s = uds_status(&sock).await;
    assert_eq!(
        s.lifecycle.active_model.as_deref(),
        Some("model-with-draft")
    );
    assert_eq!((s.spec_enabled, s.generation), (true, 3));

    let s = uds_load_ready(&sock, r#"{"model_id":"model-spec-disabled"}"#).await;
    assert_eq!((s.spec_enabled, s.generation), (false, 4));
    let s = uds_load_ready(
        &sock,
        r#"{"model_id":"model-spec-disabled","spec_enabled":true}"#,
    )
    .await;
    assert_eq!((s.spec_enabled, s.generation), (true, 5));

    let recorded: Vec<_> = backend
        .spawns
        .lock()
        .unwrap()
        .iter()
        .map(|r| (r.model_id.clone(), r.spec.spec_enabled))
        .collect();
    assert_eq!(
        recorded,
        vec![
            ("model-with-draft".to_owned(), None),
            ("model-with-draft".to_owned(), Some(false)),
            ("model-with-draft".to_owned(), Some(true)),
            ("model-spec-disabled".to_owned(), Some(false)),
            ("model-spec-disabled".to_owned(), Some(true)),
        ]
    );

    let g0 = uds_load_gen(&sock, r#"{"model_id":"model-no-draft"}"#).await;
    let g1 = uds_load_gen(
        &sock,
        r#"{"model_id":"model-no-draft","weight_precision":"auto"}"#,
    )
    .await;
    let g2 = uds_load_gen(
        &sock,
        r#"{"model_id":"model-no-draft","weight_precision":"native"}"#,
    )
    .await;
    let g3 = uds_load_gen(
        &sock,
        r#"{"model_id":"model-no-draft","weight_precision":"w4"}"#,
    )
    .await;
    assert_eq!((g0, g1, g2, g3), (6, 6, 7, 8));

    daemon.trigger_shutdown();
    actor.await.unwrap();
    uds_task.await.unwrap().unwrap();
}

async fn uds_load_gen(sock: &Path, body: &str) -> u64 {
    uds_load_ready(sock, body).await.generation
}

fn xdg_in(root: &Path) -> XdgPaths {
    XdgPaths {
        config_dir: root.join("config"),
        data_dir: root.join("data"),
        state_dir: root.join("state"),
        cache_dir: root.join("cache"),
        runtime_dir: root.join("run"),
    }
}

fn dynamic_text_backend(
    dflash_fn: impl Fn(&xedeek_server::RunnerSpawnRequest) -> bool + Send + Sync + 'static,
) -> Arc<ScriptedBackend> {
    let tok = qwen_tokenizer();
    let tok_cb = Arc::clone(&tok);
    ScriptedBackend::dynamic(tok, SessionConfig::default(), move |req| {
        let (tx, rx) = oneshot::channel();
        let dflash = dflash_fn(req);
        SpawnPlan::Succeed {
            pid: None,
            engine: StubEngine::text(Arc::clone(&tok_cb), &req.model_id, "ok")
                .with(|e| e.info.dflash2_enabled = dflash)
                .build(),
            control: StubControl::with(None, Some(tx)),
            exit_rx: rx,
            gate: None,
        }
    })
}

#[tokio::test]
async fn lifecycle_resolves_relative_model_paths_against_xdg_and_daemon_models_dir() {
    let tmp = tempfile::tempdir().unwrap();
    let xdg = xdg_in(tmp.path());
    let backend = dynamic_text_backend(|_| false);

    let mut reg = ModelRegistry::new();
    let mut rel_spec = ModelSpec::new("qwen4");
    rel_spec.tokenizer = Some("qwen4/tokenizer.json".into());
    reg.insert("rel-model", rel_spec).unwrap();
    reg.insert("abs-model", ModelSpec::new("/opt/fixed/qwen4"))
        .unwrap();

    let custom_cfg = DaemonConfig {
        models_dir: tmp.path().join("custom-models"),
        ..DaemonConfig::default()
    };
    let loader = static_config_loader(custom_cfg, reg.clone());
    let dyn_be: Arc<dyn RunnerBackend> = Arc::clone(&backend) as _;
    let (daemon, actor) =
        DaemonState::start_with_xdg(DaemonConfig::default(), reg, xdg.clone(), dyn_be, loader);

    load_ok(&daemon, "rel-model").await;
    daemon.lifecycle().reload_config().await.unwrap();
    load_ok(&daemon, "abs-model").await;
    load_ok(&daemon, "rel-model").await;

    let specs: Vec<_> = backend
        .spawns
        .lock()
        .unwrap()
        .iter()
        .map(|r| r.spec.clone())
        .collect();
    assert_eq!(specs.len(), 3);
    assert_eq!(specs[0].model, xdg.models_dir().join("qwen4"));
    assert_eq!(
        specs[0].tokenizer,
        Some(xdg.models_dir().join("qwen4/tokenizer.json"))
    );
    assert_eq!(specs[1].model, PathBuf::from("/opt/fixed/qwen4"));
    assert_eq!(specs[2].model, tmp.path().join("custom-models/qwen4"));
    assert_eq!(
        specs[2].tokenizer,
        Some(tmp.path().join("custom-models/qwen4/tokenizer.json"))
    );

    daemon.trigger_shutdown();
    actor.await.unwrap();
}

#[tokio::test]
async fn lifecycle_handles_gguf_model_spec_without_vision_or_draft_errors() {
    let tmp = tempfile::tempdir().unwrap();
    let xdg = xdg_in(tmp.path());
    let gguf_rel = PathBuf::from("qwen3-gguf-q4-k-m/Qwen3-0.6B-Q4_K_M.gguf");
    let gguf_abs = xdg.models_dir().join(&gguf_rel);
    std::fs::create_dir_all(gguf_abs.parent().unwrap()).unwrap();
    std::fs::write(&gguf_abs, b"GGUF\x03\x00\x00\x00").unwrap();

    let backend = dynamic_text_backend(|_| false);
    let mut reg = ModelRegistry::new();
    reg.insert("qwen3-gguf-q4-k-m", ModelSpec::new(&gguf_rel))
        .unwrap();
    let loader = static_config_loader(DaemonConfig::default(), reg.clone());
    let dyn_be: Arc<dyn RunnerBackend> = Arc::clone(&backend) as _;
    let (daemon, actor) =
        DaemonState::start_with_xdg(DaemonConfig::default(), reg, xdg, dyn_be, loader);

    let (ptx, _prx) = tokio::sync::mpsc::channel(8);
    let spec_err = daemon
        .lifecycle()
        .load(
            xedeek_server::LoadRequest {
                model_id: "qwen3-gguf-q4-k-m".into(),
                spec_enabled: Some(true),
                ..xedeek_server::LoadRequest::default()
            },
            ptx,
        )
        .await
        .unwrap_err()
        .to_string();
    assert!(spec_err.contains("draft_model"), "{spec_err}");

    load_ok(&daemon, "qwen3-gguf-q4-k-m").await;
    let spawned = backend.spawns.lock().unwrap()[0].spec.clone();
    assert_eq!(spawned.model, gguf_abs);
    assert_eq!(spawned.tokenizer, None);
    assert_eq!(spawned.spec_enabled, None);

    daemon.trigger_shutdown();
    actor.await.unwrap();
}

#[tokio::test]
async fn auto_spec_gated_off_by_roofline_does_not_spuriously_reload() {
    let tmp = tempfile::tempdir().unwrap();
    let sock = tmp.path().join("daemon-roofline.sock");
    // Simulate roofline gating auto-mode (`spec_enabled == None`) off while honoring explicit `Some(true)`.
    let backend = dynamic_text_backend(|req| req.spec.spec_enabled == Some(true));

    let mut reg = ModelRegistry::new();
    let mut with_draft = ModelSpec::new("/models/qwen3-8b");
    with_draft.draft_model = Some(PathBuf::from("/models/dflash2"));
    reg.insert("qwen3-8b", with_draft).unwrap();

    let dyn_be: Arc<dyn RunnerBackend> = Arc::clone(&backend) as _;
    let (daemon, actor) = start_daemon(DaemonConfig::default(), reg, dyn_be);
    let uds_task = spawn_uds(&sock, &daemon);

    let s1 = uds_load_ready(&sock, r#"{"model_id":"qwen3-8b"}"#).await;
    assert_eq!((s1.spec_enabled, s1.generation), (false, 1));

    // Second auto-mode load must reuse generation 1 instead of reloading.
    let s2 = uds_load_ready(&sock, r#"{"model_id":"qwen3-8b"}"#).await;
    assert_eq!((s2.spec_enabled, s2.generation), (false, 1));

    // Explicit `spec_enabled: true` must reload to force speculation on.
    let s3 = uds_load_ready(&sock, r#"{"model_id":"qwen3-8b","spec_enabled":true}"#).await;
    assert_eq!((s3.spec_enabled, s3.generation), (true, 2));

    daemon.trigger_shutdown();
    let _ = uds_task.await.unwrap();
    actor.await.unwrap();
}
