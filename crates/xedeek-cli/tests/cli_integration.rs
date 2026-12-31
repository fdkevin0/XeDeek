//! Tier 1 integration tests for `xedeek-cli`.

mod common;

use std::fs;
use std::net::SocketAddr;
use std::os::unix::fs::PermissionsExt;
use std::path::PathBuf;
use std::process::Command as StdCommand;
use std::sync::Mutex;
use std::time::Duration;

use common::http::{http_get_json, sse_response, LoopbackHttpServer};
use common::{
    assert_contains_all, assert_json_subset, isolated_cmd, isolated_xdg, run_cli, run_cli_json,
    run_cli_ok,
};
use hyper::StatusCode;
use serde_json::{json, Value};
use tempfile::tempdir;
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;
use xedeek_cli::{
    install_daemon_with, send_chat_completion, start_daemon_supervisor, uninstall_daemon_with,
    ChatOutcome, DaemonControlClient, DaemonInstallArgs, DaemonUninstallArgs, ProcessRunnerBackend,
    SystemCommandRunner,
};
use xedeek_core::{ModelRegistry, ModelSpec};
use xedeek_runtime::telemetry::DaemonStateKind;
use xedeek_server::DaemonConfig;
use xedeek_server::{
    xdg_config_loader, LoadRequest, RunnerBackend, RunnerSpawnRequest, UnloadRequest,
};
use xedeek_sys::XdgPaths;

#[derive(Default)]
struct RecordingRunner(Mutex<Vec<(String, Vec<String>)>>);

impl SystemCommandRunner for RecordingRunner {
    fn run(&self, program: &str, args: &[String]) -> anyhow::Result<i32> {
        self.0
            .lock()
            .unwrap()
            .push((program.to_owned(), args.to_vec()));
        Ok(0)
    }
}

async fn wait_for_daemon_state(
    client: &DaemonControlClient,
    expected: DaemonStateKind,
) -> xedeek_server::DaemonStatusResponse {
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            if let Ok(st) = client.status().await {
                if st.lifecycle.state == expected {
                    return st;
                }
            }
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("timed out waiting for daemon state")
}

async fn spawn_raw_sse(sse_body: &'static str) -> LoopbackHttpServer {
    LoopbackHttpServer::start(move |_| async move { Ok(sse_response(sse_body)) }).await
}

async fn start_mock_supervisor(xdg: &XdgPaths, reg: ModelRegistry) -> xedeek_cli::DaemonHandle {
    let cfg = DaemonConfig {
        host: "127.0.0.1".into(),
        port: 0,
        ..DaemonConfig::default()
    };
    let handle = start_daemon_supervisor(
        cfg,
        reg,
        xdg.clone(),
        PathBuf::from(env!("CARGO_BIN_EXE_xedeek")),
        true,
        xdg_config_loader(xdg.clone()),
    )
    .await
    .expect("start daemon supervisor");
    DaemonConfig {
        host: "127.0.0.1".into(),
        port: handle.addr.port(),
        ..DaemonConfig::default()
    }
    .save(xdg.daemon_config_path())
    .expect("save daemon.json");
    handle
}

async fn assert_ready_http(addr: SocketAddr, status: StatusCode, field: &str, val: &str) {
    let (st, body) = http_get_json(addr, "/ready").await;
    assert_eq!(st, status);
    assert_eq!(body[field], val);
}

async fn load_ready_pid(client: &DaemonControlClient, model: &str) -> u32 {
    let req = LoadRequest {
        model_id: model.into(),
        ..LoadRequest::default()
    };
    let events = client.load_stream(&req, |_| {}).await.expect("load model");
    let ready = events.last().expect("at least one event");
    assert_eq!(ready.stage, "ready");
    ready.runner_pid.expect("runner pid")
}

#[test]
fn systemd_install_generates_unit_and_preserves_existing_configs() {
    let tmp = tempdir().unwrap();
    let xdg = isolated_xdg(tmp.path());
    let home = tmp.path().join("home");
    let fake_exe = tmp.path().join("bin/xedeek");
    fs::create_dir_all(fake_exe.parent().unwrap()).unwrap();
    fs::write(&fake_exe, b"fake-xedeek-binary").unwrap();

    let runner = RecordingRunner::default();
    let args = DaemonInstallArgs {
        host: "0.0.0.0".into(),
        port: 9090,
        enable_linger: true,
        install_bin: true,
    };

    let rep = install_daemon_with(&args, &xdg, &fake_exe, Some(&home), &runner).unwrap();
    assert!(rep.created_daemon_config && rep.created_models_registry && !rep.has_kernel_pack);
    assert_eq!(rep.exe_path, home.join(".local/bin/xedeek"));
    assert!(rep.exe_path.is_file());

    // Sidecar packs next to a bare source binary are NOT copied into obsolete $XDG_DATA_HOME/xedeek/kernels/.
    let sibling = fake_exe.parent().unwrap().join("xedeek_acm_g10.zebin_pack");
    fs::write(&sibling, b"XZBP-test-pack").unwrap();
    let with_sidecar = install_daemon_with(&args, &xdg, &fake_exe, Some(&home), &runner).unwrap();
    assert!(!with_sidecar.has_kernel_pack);
    assert!(!xdg.data_dir.join("kernels").exists());

    let unit_text = fs::read_to_string(&rep.unit_path).unwrap();
    let exec_start = format!("ExecStart=\"{}\" daemon run", rep.exe_path.display());
    assert_contains_all(
        &unit_text,
        &[
            "Type=notify",
            &exec_start,
            "KillMode=control-group",
            "LimitMEMLOCK=infinity",
            "LimitNOFILE=65536",
            "Restart=on-failure",
            "RestartSec=3",
            "TimeoutStopSec=30",
        ],
    );

    let saved = DaemonConfig::load(xdg.daemon_config_path()).unwrap();
    assert_eq!((saved.host.as_str(), saved.port), ("0.0.0.0", 9090));

    let second_args = DaemonInstallArgs {
        host: "127.0.0.1".into(),
        port: 8080,
        enable_linger: false,
        install_bin: false,
    };
    let second = install_daemon_with(&second_args, &xdg, &fake_exe, Some(&home), &runner).unwrap();
    assert!(!second.created_daemon_config && !second.created_models_registry);
    assert_eq!(
        DaemonConfig::load(xdg.daemon_config_path()).unwrap().port,
        9090
    );

    let calls = runner.0.lock().unwrap().clone();
    assert!(calls
        .iter()
        .any(|(p, a)| p == "systemctl" && a == &["--user", "daemon-reload"]));
    assert!(calls
        .iter()
        .any(|(p, a)| p == "systemctl" && a == &["--user", "enable", "xedeek.service"]));
    assert!(calls
        .iter()
        .any(|(p, a)| p == "loginctl" && a == &["enable-linger"]));

    uninstall_daemon_with(&DaemonUninstallArgs { purge: true }, &xdg, &runner).unwrap();
    assert!(!rep.unit_path.exists() && !xdg.config_dir.exists());
}

#[test]
fn systemd_install_recognizes_embedded_xzfb_trailer_without_sidecar_copy() {
    let tmp = tempdir().unwrap();
    let xdg = isolated_xdg(tmp.path());
    let home = tmp.path().join("home");
    let fat_exe = tmp.path().join("bin/xedeek");
    fs::create_dir_all(fat_exe.parent().unwrap()).unwrap();

    let mut fat_bytes = vec![0u8; 16 + xedeek_gpu::FAT_BINARY_FOOTER_LEN];
    fat_bytes[0..4].copy_from_slice(b"\x7fELF");
    fat_bytes[16..20].copy_from_slice(&xedeek_gpu::FAT_BINARY_MAGIC);
    fs::write(&fat_exe, &fat_bytes).unwrap();
    fs::write(
        fat_exe.parent().unwrap().join("xedeek_acm_g10.zebin_pack"),
        b"XZBP-unused-sidecar",
    )
    .unwrap();

    let runner = RecordingRunner::default();
    let args = DaemonInstallArgs {
        host: "127.0.0.1".into(),
        port: 8080,
        enable_linger: false,
        install_bin: true,
    };

    let rep = install_daemon_with(&args, &xdg, &fat_exe, Some(&home), &runner).unwrap();
    assert!(rep.has_kernel_pack);
    assert!(!xdg.data_dir.join("kernels").exists());
    assert!(xedeek_gpu::has_embedded_trailer(&rep.exe_path));
}

#[tokio::test]
async fn supervisor_and_real_runner_subprocess_lifecycle_hot_switch_and_crash_recovery() {
    let tmp = tempdir().unwrap();
    let xdg = isolated_xdg(tmp.path());

    let mut reg = ModelRegistry::new();
    reg.insert("model-a", ModelSpec::new("a")).unwrap();
    reg.insert("model-b", ModelSpec::new("b")).unwrap();
    reg.save(xdg.models_registry_path()).unwrap();

    let handle = start_mock_supervisor(&xdg, reg).await;
    let client = DaemonControlClient::new(handle.socket_path.clone());

    assert_eq!(
        fs::metadata(&handle.socket_path)
            .unwrap()
            .permissions()
            .mode()
            & 0o777,
        0o600
    );
    assert_eq!(
        client.status().await.unwrap().lifecycle.state,
        DaemonStateKind::Unloaded
    );
    assert_ready_http(
        handle.addr,
        StatusCode::SERVICE_UNAVAILABLE,
        "state",
        "unloaded",
    )
    .await;

    let pid_a = load_ready_pid(&client, "model-a").await;
    assert!(xdg.runner_socket_path(1).exists());
    assert_ready_http(handle.addr, StatusCode::OK, "model", "model-a").await;

    let ip = handle.addr.ip().to_string();
    let chat = send_chat_completion(&ip, handle.addr.port(), "model-a", "ping", |_| {})
        .await
        .unwrap();
    let ChatOutcome::Completed(t) = chat else {
        panic!("expected ChatOutcome::Completed");
    };
    assert_eq!(t, "ok");

    let pid_b = load_ready_pid(&client, "model-b").await;
    assert_ne!(pid_a, pid_b);
    assert!(!xdg.runner_socket_path(1).exists());
    assert!(xdg.runner_socket_path(2).exists());
    assert_ready_http(handle.addr, StatusCode::OK, "model", "model-b").await;

    let unload = client
        .unload(&UnloadRequest {
            force: false,
            drain_timeout_secs: None,
        })
        .await
        .unwrap();
    assert_eq!(unload.lifecycle.state, DaemonStateKind::Unloaded);
    assert!(!xdg.runner_socket_path(2).exists());
    assert_ready_http(
        handle.addr,
        StatusCode::SERVICE_UNAVAILABLE,
        "state",
        "unloaded",
    )
    .await;

    let crash_pid = load_ready_pid(&client, "model-a").await;
    assert!(StdCommand::new("kill")
        .args(["-9", &crash_pid.to_string()])
        .status()
        .unwrap()
        .success());

    let failed = wait_for_daemon_state(&client, DaemonStateKind::Failed).await;
    assert_eq!(failed.lifecycle.state, DaemonStateKind::Failed);
    assert_ready_http(
        handle.addr,
        StatusCode::SERVICE_UNAVAILABLE,
        "state",
        "failed",
    )
    .await;

    load_ready_pid(&client, "model-b").await;
    assert_ready_http(handle.addr, StatusCode::OK, "model", "model-b").await;

    let forced = client
        .unload(&UnloadRequest {
            force: true,
            drain_timeout_secs: None,
        })
        .await
        .unwrap();
    assert_eq!(forced.lifecycle.state, DaemonStateKind::Unloaded);
    assert!(!xdg.runner_socket_path(4).exists());

    handle.shutdown();
    handle.wait().await.unwrap();
}

#[test]
fn binary_executes_bench_subcommand_json_end_to_end() {
    let dir = tempdir().unwrap();
    let args = "bench mock-model --prefill 32 --gen 8 --warmup 0 --repetitions 1 --verify-golden --mock-engine --json";
    let out = isolated_cmd(dir.path())
        .args(args.split_whitespace())
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let report: Value = serde_json::from_slice(&out.stdout).unwrap();
    assert_json_subset(
        &report,
        &json!({"model": "mock-model", "prefill": [{"label": "pp32"}], "decode": [{"label": "tg8"}]}),
    );
    assert!(report["golden_tokens"].is_array());
}

#[test]
fn binary_executes_doctor_json_in_isolated_xdg_without_touching_gpu() {
    let dir = tempdir().unwrap();
    let out = isolated_cmd(dir.path())
        .args(["doctor", "--json"])
        .env("XEDEEK_KERNELS_DIR", dir.path().join("missing.zebin_pack"))
        .env("XEDEEK_ZE_LOADER_PATH", dir.path().join("missing_ze.so"))
        .output()
        .unwrap();
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    let report: Value = serde_json::from_slice(&out.stdout).unwrap();
    let expected_prof = dir
        .path()
        .join("state/xedeek/hardware_profile.json")
        .display()
        .to_string();
    assert_json_subset(
        &report,
        &json!({
            "mode": "check",
            "daemon_running": false,
            "hardware_profile_path": expected_prof,
            "env_checks": [
                {"name": "zebin_pack", "status": "fail"},
                {"name": "level_zero", "status": "fail"},
                {"name": "drm_render"}
            ],
            "summary": {"op_ok": 0}
        }),
    );
    assert!(report["profile"].is_null());
    let checks = report["env_checks"].as_array().unwrap();
    let env_ok = report["summary"]["env_ok"].as_u64().unwrap() as usize;
    let env_warn = report["summary"]["env_warn"].as_u64().unwrap() as usize;
    let env_fail = report["summary"]["env_fail"].as_u64().unwrap() as usize;
    assert!(checks.len() >= 8);
    assert!(env_warn >= 5);
    assert_eq!(env_ok + env_warn + env_fail, checks.len());
}

#[tokio::test]
async fn unified_cli_use_save_status_and_chat_end_to_end_with_mock_engine() {
    let tmp = tempdir().unwrap();
    let xdg = isolated_xdg(tmp.path());

    let mut reg = ModelRegistry::new();
    let mut with_draft = ModelSpec::new("spec-model");
    with_draft.draft_model = Some("spec-draft".into());
    reg.insert("model-spec", with_draft).unwrap();
    reg.insert("model-plain", ModelSpec::new("plain-model"))
        .unwrap();
    reg.save(xdg.models_registry_path()).unwrap();

    assert_json_subset(
        &run_cli_json(tmp.path(), "--json status").await,
        &json!({"daemon_running": false, "state": "stopped", "models_count": 2}),
    );

    let handle = start_mock_supervisor(&xdg, reg).await;

    let out = run_cli(tmp.path(), "use --no-spec", None).await;
    assert!(
        !out.status.success()
            && String::from_utf8_lossy(&out.stderr).contains("no active model loaded")
    );

    run_cli_ok(tmp.path(), "use model-spec --no-spec --save", None).await;
    let saved = ModelRegistry::load(xdg.models_registry_path()).unwrap();
    let spec = saved.get("model-spec").unwrap();
    assert_eq!(spec.spec_enabled, Some(false));
    assert_eq!(spec.draft_model, Some(PathBuf::from("spec-draft")));

    run_cli_ok(tmp.path(), "use --spec --max-ctx 8192 --save", None).await;
    let saved = ModelRegistry::load(xdg.models_registry_path()).unwrap();
    let spec = saved.get("model-spec").unwrap();
    assert_eq!((spec.spec_enabled, spec.max_ctx), (Some(true), Some(8192)));
    assert_eq!(spec.draft_model, Some(PathBuf::from("spec-draft")));

    assert_json_subset(
        &run_cli_json(tmp.path(), "status --json").await,
        &json!({
            "daemon_running": true,
            "lifecycle": {"active_model": "model-spec"},
            "spec_enabled": true,
            "max_ctx": 8192,
            "weight_precision": "native (mock)",
            "kv_precision": "Q8_0"
        }),
    );

    assert_eq!(run_cli_ok(tmp.path(), "chat ping", None).await.trim(), "ok");
    assert_eq!(
        run_cli_ok(tmp.path(), "chat", Some(b"ping from stdin\n"))
            .await
            .trim(),
        "ok"
    );

    run_cli_ok(tmp.path(), "use model-plain", None).await;
    let out = run_cli(tmp.path(), "use --spec", None).await;
    assert!(!out.status.success() && String::from_utf8_lossy(&out.stderr).contains("draft_model"));

    assert_json_subset(
        &run_cli_json(tmp.path(), "--json status").await,
        &json!({"lifecycle": {"active_model": "model-plain"}, "spec_enabled": false}),
    );

    handle.shutdown();
    handle.wait().await.unwrap();
}

#[tokio::test]
async fn malformed_tokenizer_leaves_no_runner_socket() {
    let tmp = tempdir().unwrap();
    let xdg = isolated_xdg(tmp.path());
    fs::write(tmp.path().join("tokenizer.json"), "{").unwrap();
    let backend = ProcessRunnerBackend::new(env!("CARGO_BIN_EXE_xedeek"), xdg.clone(), true);
    let (tx, _rx) = mpsc::channel(8);
    let req = RunnerSpawnRequest {
        model_id: "invalid-tokenizer".into(),
        spec: ModelSpec::new(tmp.path()),
        daemon_cfg: DaemonConfig::default(),
        generation: 1,
        cancel: CancellationToken::new(),
    };
    let err = backend.spawn_runner(req, tx).await.unwrap_err();
    assert!(err.to_string().contains("tokenizer load failed"));
    assert!(!xdg.runner_socket_path(1).exists());
}

fn hung_runner(xdg: &XdgPaths) -> (ProcessRunnerBackend, RunnerSpawnRequest) {
    fs::create_dir_all(&xdg.runtime_dir).unwrap();
    let hung = xdg.runtime_dir.join("hung-runner.sh");
    fs::write(&hung, "#!/bin/sh\nexec /usr/bin/cat >/dev/null\n").unwrap();
    fs::set_permissions(&hung, fs::Permissions::from_mode(0o755)).unwrap();
    let req = RunnerSpawnRequest {
        model_id: "hung-model".into(),
        spec: ModelSpec::new(xdg.models_dir().join("hung-model")),
        daemon_cfg: DaemonConfig::default(),
        generation: 1,
        cancel: CancellationToken::new(),
    };
    (ProcessRunnerBackend::new(hung, xdg.clone(), true), req)
}

#[tokio::test]
async fn cancellation_reaps_a_runner_stalled_after_connecting() {
    use tokio::io::{AsyncBufReadExt, BufReader};

    let tmp = tempdir().unwrap();
    let xdg = isolated_xdg(tmp.path());
    let (backend, req) = hung_runner(&xdg);
    let socket = xdg.runner_socket_path(req.generation);
    let listener = tokio::net::UnixListener::bind(&socket).unwrap();
    let (tx, _rx) = mpsc::channel(8);
    let cancel = req.cancel.clone();
    let err = tokio::try_join!(backend.spawn_runner(req, tx), async {
        let (stream, _) = listener.accept().await.unwrap();
        let mut reader = BufReader::new(stream);
        assert!(reader.read_line(&mut String::new()).await.unwrap() > 0);
        cancel.cancel();
        Ok(reader)
    })
    .unwrap_err();
    assert!(
        err.to_string().contains("spawn cancelled"),
        "unexpected: {err}"
    );
    assert!(!socket.exists());
}

#[tokio::test]
async fn runner_startup_timeout_kills_hung_child_and_returns_error() {
    let tmp = tempdir().unwrap();
    let (backend, req) = hung_runner(&isolated_xdg(tmp.path()));
    let (tx, _rx) = mpsc::channel(8);
    let err = backend
        .with_startup_timeout(Duration::from_millis(100))
        .spawn_runner(req, tx)
        .await
        .expect_err("hung runner must time out");
    assert!(err.to_string().contains("timed out"), "unexpected: {err}");
}

#[tokio::test]
async fn send_chat_completion_surfaces_sse_error_chunks_and_corrupt_config_fails_loudly() {
    let srv = spawn_raw_sse(concat!(
        "data: {\"error\":{\"message\":\"Internal inference error\",\"type\":\"server_error\"}}\n\n",
        "data: [DONE]\n\n"
    ))
    .await;
    let err = send_chat_completion("127.0.0.1", srv.addr().port(), "m", "hi", |_| {})
        .await
        .expect_err("SSE error chunk must return Err");
    assert!(
        err.to_string().contains("Internal inference error"),
        "unexpected: {err}"
    );

    let tmp = tempdir().unwrap();
    let xdg = isolated_xdg(tmp.path());
    fs::create_dir_all(&xdg.config_dir).unwrap();
    fs::write(xdg.daemon_config_path(), b"{not valid json").unwrap();
    let err = xedeek_cli::commands::cmd_status(true, &xdg)
        .await
        .expect_err("corrupt daemon.json");
    assert!(err.to_string().contains("daemon.json"), "unexpected: {err}");
}

#[tokio::test]
async fn send_chat_completion_streams_reasoning_and_rejects_malformed_sse_json() {
    let srv = spawn_raw_sse(concat!(
        "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"plan\"}}]}\n\n",
        "data: {\"choices\":[{\"delta\":{\"content\":\"done\"}}]}\n\n",
        "data: [DONE]\n\n"
    ))
    .await;
    let mut streamed = String::new();
    let outcome = send_chat_completion("127.0.0.1", srv.addr().port(), "m", "hi", |chunk| {
        streamed.push_str(chunk);
    })
    .await
    .unwrap();
    assert_eq!(streamed, "<think>\nplan\n</think>\ndone");
    let ChatOutcome::Completed(s) = outcome else {
        panic!("expected ChatOutcome::Completed");
    };
    assert_eq!(s, "done");

    let bad_srv = spawn_raw_sse("data: {corrupt-json\n\n").await;
    let err = send_chat_completion("127.0.0.1", bad_srv.addr().port(), "m", "hi", |_| {})
        .await
        .expect_err("malformed SSE JSON");
    assert!(
        err.to_string().contains("malformed SSE JSON frame"),
        "unexpected: {err}"
    );
}

fn write_tiny_embed_checkpoint(dir: &std::path::Path) {
    let cfg = xedeek_engine::cpu_ref::TinyRefConfig {
        tie_word_embeddings: true,
        ..xedeek_engine::cpu_ref::TinyRefConfig::default()
    };
    xedeek_engine::cpu_ref::write_synthetic_hf_dir(dir, &cfg, 0xE4BE_D777).unwrap();
    let tok = json!({
        "version": "1.0",
        "model": {
            "type": "BPE",
            "byte_level": true,
            "vocab": xedeek_frontend::tokenizer::build_byte_level_vocab(),
            "merges": []
        }
    });
    fs::write(
        dir.join("tokenizer.json"),
        serde_json::to_vec(&tok).unwrap(),
    )
    .unwrap();
}

async fn http_post_json(addr: SocketAddr, path: &str, body: &Value) -> (StatusCode, Value) {
    let stream = tokio::net::TcpStream::connect(addr).await.unwrap();
    let (mut sender, conn) =
        hyper::client::conn::http1::handshake(hyper_util::rt::TokioIo::new(stream))
            .await
            .unwrap();
    tokio::spawn(async move {
        let _ = conn.await;
    });
    let payload = bytes::Bytes::from(serde_json::to_vec(body).unwrap());
    let req = hyper::Request::builder()
        .method("POST")
        .uri(format!("http://127.0.0.1{path}"))
        .header(hyper::header::HOST, "127.0.0.1")
        .header(hyper::header::CONTENT_TYPE, "application/json")
        .body(http_body_util::Full::new(payload))
        .unwrap();
    let resp = sender.send_request(req).await.unwrap();
    let status = resp.status();
    let raw = http_body_util::BodyExt::collect(resp.into_body())
        .await
        .unwrap()
        .to_bytes();
    (status, serde_json::from_slice(&raw).unwrap())
}

#[tokio::test]
async fn daemon_serves_real_cpu_embedding_model_with_zero_vram() {
    let tmp = tempdir().unwrap();
    let xdg = isolated_xdg(tmp.path());
    let model_dir = tmp.path().join("tiny-qwen3-embed");
    write_tiny_embed_checkpoint(&model_dir);

    let mut reg = ModelRegistry::new();
    reg.insert("tiny-embed", ModelSpec::new(&model_dir))
        .unwrap();
    let cfg = DaemonConfig {
        host: "127.0.0.1".into(),
        port: 0,
        embedding_models: vec!["tiny-embed".into()],
        moe_cpu_threads: 2,
        ..DaemonConfig::default()
    };

    let handle = start_daemon_supervisor(
        cfg,
        reg,
        xdg.clone(),
        PathBuf::from(env!("CARGO_BIN_EXE_xedeek")),
        false,
        xdg_config_loader(xdg.clone()),
    )
    .await
    .expect("start standalone CPU embedding daemon without GPU");

    let (ready_st, ready_body) = http_get_json(handle.addr, "/ready").await;
    assert_eq!(ready_st, StatusCode::OK);
    assert_eq!(ready_body["status"], "ready");
    assert_eq!(ready_body["embedding_models"], json!(["tiny-embed"]));

    let (models_st, models_body) = http_get_json(handle.addr, "/v1/models").await;
    assert_eq!(models_st, StatusCode::OK);
    assert_eq!(models_body["data"][0]["id"], "tiny-embed");
    assert_eq!(models_body["data"][0]["vram_bytes"], 0);
    assert_eq!(models_body["data"][0]["dimensions"], 128);

    let (emb_st, emb_body) = http_post_json(
        handle.addr,
        "/v1/embeddings",
        &json!({
            "model": "tiny-embed",
            "input": ["hello", "world"],
            "dimensions": 64
        }),
    )
    .await;
    assert_eq!(emb_st, StatusCode::OK);
    assert_eq!(emb_body["model"], "tiny-embed");
    assert_eq!(emb_body["data"].as_array().unwrap().len(), 2);
    assert_eq!(
        emb_body["data"][0]["embedding"].as_array().unwrap().len(),
        64
    );
    assert_eq!(emb_body["usage"]["prompt_tokens"], 10);

    handle.shutdown();
    handle.wait().await.unwrap();
}
