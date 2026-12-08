//! Tier 1 integration tests for `xedeek-cli`.

mod common;

use std::collections::BTreeMap;
use std::ffi::OsString;
use std::fs;
use std::io::Write as _;
use std::net::SocketAddr;
use std::os::unix::fs::PermissionsExt;
use std::path::{Path, PathBuf};
use std::process::{Command as StdCommand, Output, Stdio};
use std::sync::Mutex;
use std::time::Duration;

use bytes::Bytes;
use clap::Parser;
use common::isolated_cmd;
use http_body_util::{BodyExt, Full};
use hyper::client::conn::http1;
use hyper::{header, Request, StatusCode};
use hyper_util::rt::TokioIo;
use serde_json::Value;
use tempfile::tempdir;
use tokio::io::{AsyncReadExt, AsyncWriteExt};
use tokio::net::{TcpListener, TcpStream};
use tokio::sync::mpsc;
use tokio_util::sync::CancellationToken;
use xedeek_cli::{
    install_daemon_with, send_chat_completion, start_daemon_supervisor, uninstall_daemon_with,
    ChatArgs, ChatOutcome, Cli, Command, DaemonAction, DaemonControlClient, DaemonInstallArgs,
    DaemonUninstallArgs, ProcessRunnerBackend, SystemCommandRunner, UseArgs,
};
use xedeek_core::{DaemonConfig, ModelRegistry, ModelSpec, XdgPaths};
use xedeek_runtime::telemetry::DaemonStateKind;
use xedeek_server::{
    xdg_config_loader, LoadRequest, RunnerBackend, RunnerSpawnRequest, UnloadRequest,
};

#[derive(Default)]
struct RecordingRunner {
    calls: Mutex<Vec<(String, Vec<String>)>>,
}

impl RecordingRunner {
    fn snapshot(&self) -> Vec<(String, Vec<String>)> {
        self.calls.lock().expect("lock poisoned").clone()
    }
}

impl SystemCommandRunner for RecordingRunner {
    fn run(&self, program: &str, args: &[String]) -> anyhow::Result<i32> {
        self.calls
            .lock()
            .expect("lock poisoned")
            .push((program.to_owned(), args.to_vec()));
        Ok(0)
    }
}

fn isolated_xdg(root: &Path) -> XdgPaths {
    let vars = BTreeMap::from([
        ("HOME", root.join("home")),
        ("XDG_CONFIG_HOME", root.join("config")),
        ("XDG_STATE_HOME", root.join("state")),
        ("XDG_CACHE_HOME", root.join("cache")),
        ("XDG_DATA_HOME", root.join("data")),
        ("XDG_RUNTIME_DIR", root.join("run")),
    ]);
    XdgPaths::resolve_with(
        |key| vars.get(key).map(|p| OsString::from(p.as_os_str())),
        Some(1000),
    )
}

async fn http_get_json(addr: SocketAddr, path: &str) -> (StatusCode, Value) {
    let stream = TcpStream::connect(addr).await.expect("TCP connect");
    let (mut sender, conn) = http1::handshake(TokioIo::new(stream))
        .await
        .expect("HTTP/1.1 handshake");
    tokio::spawn(async move {
        let _ = conn.await;
    });
    let req = Request::builder()
        .method("GET")
        .uri(format!("http://localhost{path}"))
        .header(header::HOST, "localhost")
        .body(Full::new(Bytes::new()))
        .expect("build GET request");
    let resp = sender.send_request(req).await.expect("send GET request");
    let status = resp.status();
    let body = resp
        .into_body()
        .collect()
        .await
        .expect("read body")
        .to_bytes();
    (status, serde_json::from_slice(&body).expect("parse JSON"))
}

async fn wait_for_daemon_state(
    client: &DaemonControlClient,
    expected: DaemonStateKind,
) -> xedeek_server::DaemonStatusResponse {
    tokio::time::timeout(Duration::from_secs(5), async {
        loop {
            if let Ok(status) = client.status().await {
                if status.lifecycle.state == expected {
                    return status;
                }
            }
            tokio::task::yield_now().await;
        }
    })
    .await
    .expect("timed out waiting for daemon state transition")
}

async fn run_cli(root: &Path, args: &[&str], stdin_bytes: Option<&[u8]>) -> Output {
    let root = root.to_path_buf();
    let owned_args: Vec<String> = args.iter().map(|s| (*s).to_owned()).collect();
    let stdin_owned = stdin_bytes.map(<[u8]>::to_vec);
    tokio::task::spawn_blocking(move || {
        let mut cmd = isolated_cmd(&root);
        cmd.args(&owned_args);
        if let Some(bytes) = stdin_owned {
            let mut child = cmd
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .expect("spawn xedeek CLI");
            if let Some(mut stdin) = child.stdin.take() {
                stdin.write_all(&bytes).expect("write stdin");
            }
            child.wait_with_output().expect("wait xedeek CLI")
        } else {
            cmd.output().expect("execute xedeek CLI")
        }
    })
    .await
    .expect("join cli")
}

async fn spawn_raw_sse(sse_body: &'static str) -> (SocketAddr, tokio::task::JoinHandle<()>) {
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("local_addr");
    let handle = tokio::spawn(async move {
        let (mut sock, _) = listener.accept().await.expect("accept");
        let mut buf = [0u8; 2048];
        let _ = sock.read(&mut buf).await;
        let resp = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            sse_body.len(),
            sse_body
        );
        sock.write_all(resp.as_bytes()).await.expect("write resp");
    });
    (addr, handle)
}

async fn start_mock_supervisor(xdg: &XdgPaths, reg: ModelRegistry) -> xedeek_cli::DaemonHandle {
    let daemon_cfg = DaemonConfig {
        host: "127.0.0.1".into(),
        port: 0,
        ..DaemonConfig::default()
    };
    let handle = start_daemon_supervisor(
        daemon_cfg,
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
    .expect("save isolated daemon.json");
    handle
}

fn load_req(model_id: &str) -> LoadRequest {
    LoadRequest {
        model_id: model_id.into(),
        ..LoadRequest::default()
    }
}

#[test]
fn cli_parses_v2_subcommands_and_rejects_legacy_flat_flags() {
    let default_install =
        Cli::try_parse_from(["xedeek", "daemon", "install"]).expect("parse default daemon install");
    assert!(matches!(
        default_install.command,
        Command::Daemon {
            action: DaemonAction::Install(DaemonInstallArgs {
                ref host,
                port: 8080,
                enable_linger: false,
                install_bin: false,
            })
        } if host == "127.0.0.1"
    ));

    let install = Cli::try_parse_from([
        "xedeek",
        "daemon",
        "install",
        "--host",
        "0.0.0.0",
        "--port",
        "8080",
        "--enable-linger",
        "--install-bin",
    ])
    .expect("parse daemon install");
    assert!(!install.json);
    assert!(matches!(
        install.command,
        Command::Daemon {
            action: DaemonAction::Install(DaemonInstallArgs {
                port: 8080,
                enable_linger: true,
                install_bin: true,
                ..
            })
        }
    ));

    let status_before =
        Cli::try_parse_from(["xedeek", "--json", "status"]).expect("parse --json status");
    assert!(status_before.json);
    assert!(matches!(status_before.command, Command::Status));

    let status_after = Cli::try_parse_from(["xedeek", "ps", "--json"]).expect("parse ps --json");
    assert!(status_after.json);
    assert!(matches!(status_after.command, Command::Status));

    let ls_alias =
        Cli::try_parse_from(["xedeek", "models", "--json"]).expect("parse models --json");
    assert!(ls_alias.json);
    assert!(matches!(ls_alias.command, Command::Ls));

    let use_full = Cli::try_parse_from([
        "xedeek",
        "use",
        "qwen3.8-flash-next",
        "--max-ctx",
        "65536",
        "--max-batch-size",
        "4",
        "--keep-alive",
        "30m",
        "--no-spec",
        "--force",
        "--save",
    ])
    .expect("parse use");
    assert!(matches!(
        use_full.command,
        Command::Use(UseArgs {
            model: Some(_),
            spec: false,
            no_spec: true,
            force: true,
            save: true,
            ..
        })
    ));

    let use_in_place =
        Cli::try_parse_from(["xedeek", "use", "--no-spec", "--save"]).expect("parse in-place use");
    assert!(matches!(
        use_in_place.command,
        Command::Use(UseArgs {
            model: None,
            spec: false,
            no_spec: true,
            save: true,
            ..
        })
    ));

    let load_alias = Cli::try_parse_from(["xedeek", "load", "qwen3.8-flash-next", "--spec"])
        .expect("parse load alias");
    assert!(matches!(
        load_alias.command,
        Command::Use(UseArgs {
            spec: true,
            no_spec: false,
            ..
        })
    ));

    assert!(matches!(
        Cli::try_parse_from(["xedeek", "switch", "qwen3.8-flash-next"])
            .expect("parse switch alias")
            .command,
        Command::Use(_)
    ));
    assert!(
        Cli::try_parse_from(["xedeek", "use", "qwen3.8-flash-next", "--spec", "--no-spec"])
            .is_err()
    );
    assert!(matches!(
        Cli::try_parse_from(["xedeek", "stop", "--force"])
            .expect("parse stop alias")
            .command,
        Command::Unload(_)
    ));
    assert!(matches!(
        Cli::try_parse_from(["xedeek", "chat", "hello"])
            .expect("parse chat")
            .command,
        Command::Chat(ChatArgs { prompt: Some(_) })
    ));
    assert!(matches!(
        Cli::try_parse_from(["xedeek", "run"])
            .expect("parse run alias")
            .command,
        Command::Chat(ChatArgs { prompt: None })
    ));

    let doctor = Cli::try_parse_from(["xedeek", "doctor", "--tune", "--json", "--force"])
        .expect("parse doctor");
    assert!(doctor.json);
    assert!(matches!(
        doctor.command,
        Command::Doctor(xedeek_cli::DoctorArgs {
            tune: true,
            force: true,
        })
    ));

    assert!(matches!(
        Cli::try_parse_from([
            "xedeek",
            "bench",
            "qwen3.8-flash-next",
            "--prefill",
            "64,128",
            "--gen",
            "8,16",
            "--mock-engine",
        ])
        .expect("parse bench")
        .command,
        Command::Bench(_)
    ));

    assert!(Cli::try_parse_from(["xedeek", "spec", "status"]).is_err());
    assert!(Cli::try_parse_from(["xedeek", "calibrate"]).is_err());
    assert!(Cli::try_parse_from(["xedeek", "daemon", "status"]).is_err());
    assert!(Cli::try_parse_from(["xedeek", "--serve"]).is_err());
    assert!(Cli::try_parse_from(["xedeek", "--bench"]).is_err());
    assert!(Cli::try_parse_from(["xedeek", "--prompt", "hi"]).is_err());
    assert!(Cli::try_parse_from(["xedeek", "--calibrate-vram"]).is_err());
    assert!(Cli::try_parse_from(["xedeek", "--preset", "fast"]).is_err());
}

#[test]
fn systemd_install_generates_unit_and_preserves_existing_configs() {
    let tmp = tempdir().expect("tempdir");
    let xdg = isolated_xdg(tmp.path());
    let home = tmp.path().join("home");
    let fake_exe = tmp.path().join("bin").join("xedeek");
    fs::create_dir_all(fake_exe.parent().expect("parent")).expect("mkdir");
    fs::write(&fake_exe, b"fake-xedeek-binary").expect("write fake exe");

    let runner = RecordingRunner::default();
    let args = DaemonInstallArgs {
        host: "0.0.0.0".into(),
        port: 9090,
        enable_linger: true,
        install_bin: true,
    };

    let report =
        install_daemon_with(&args, &xdg, &fake_exe, Some(&home), &runner).expect("first install");
    assert!(report.created_daemon_config);
    assert!(report.created_models_registry);
    assert_eq!(report.installed_kernel_packs, Vec::<PathBuf>::new());
    assert!(!report.has_kernel_pack);
    assert_eq!(report.exe_path, home.join(".local/bin/xedeek"));
    assert!(report.exe_path.is_file());

    let sibling_pack = fake_exe
        .parent()
        .expect("exe parent")
        .join("xedeek_acm_g10.zebin_pack");
    fs::write(&sibling_pack, b"XZBP-test-pack").expect("write sibling pack");
    let with_pack = install_daemon_with(&args, &xdg, &fake_exe, Some(&home), &runner)
        .expect("install with sibling pack");
    let installed_pack = xdg.data_dir.join("kernels/xedeek_acm_g10.zebin_pack");
    assert_eq!(
        with_pack.installed_kernel_packs,
        vec![installed_pack.clone()]
    );
    assert!(with_pack.has_kernel_pack);
    assert_eq!(
        fs::read(&installed_pack).expect("read installed pack"),
        b"XZBP-test-pack"
    );

    let unit_text = fs::read_to_string(&report.unit_path).expect("read generated unit");
    assert!(unit_text.contains("Type=notify"));
    assert!(unit_text.contains(&format!(
        "ExecStart=\"{}\" daemon run",
        report.exe_path.display()
    )));
    assert!(unit_text.contains("KillMode=control-group"));
    assert!(unit_text.contains("LimitMEMLOCK=infinity"));
    assert!(unit_text.contains("LimitNOFILE=65536"));
    assert!(unit_text.contains("Restart=on-failure"));
    assert!(unit_text.contains("RestartSec=3"));
    assert!(unit_text.contains("TimeoutStopSec=30"));

    let saved_cfg = DaemonConfig::load(xdg.daemon_config_path()).expect("load daemon.json");
    assert_eq!(saved_cfg.host, "0.0.0.0");
    assert_eq!(saved_cfg.port, 9090);

    let second_args = DaemonInstallArgs {
        host: "127.0.0.1".into(),
        port: 8080,
        enable_linger: false,
        install_bin: false,
    };
    let second = install_daemon_with(&second_args, &xdg, &fake_exe, Some(&home), &runner)
        .expect("second install");
    assert!(!second.created_daemon_config);
    assert!(!second.created_models_registry);
    assert_eq!(
        DaemonConfig::load(xdg.daemon_config_path())
            .expect("reload daemon.json")
            .port,
        9090
    );

    let calls = runner.snapshot();
    assert!(calls
        .iter()
        .any(|(p, a)| p == "systemctl" && a == &["--user", "daemon-reload"]));
    assert!(calls
        .iter()
        .any(|(p, a)| p == "systemctl" && a == &["--user", "enable", "xedeek.service"]));
    assert!(calls
        .iter()
        .any(|(p, a)| p == "loginctl" && a == &["enable-linger"]));

    uninstall_daemon_with(&DaemonUninstallArgs { purge: true }, &xdg, &runner)
        .expect("uninstall with purge");
    assert!(!report.unit_path.exists());
    assert!(!xdg.config_dir.exists());
}

#[tokio::test]
async fn supervisor_and_real_runner_subprocess_lifecycle_hot_switch_and_crash_recovery() {
    let tmp = tempdir().expect("tempdir");
    let xdg = isolated_xdg(tmp.path());

    let mut reg = ModelRegistry::new();
    reg.insert("model-a", ModelSpec::new("a"))
        .expect("insert a");
    reg.insert("model-b", ModelSpec::new("b"))
        .expect("insert b");
    reg.save(xdg.models_registry_path())
        .expect("save models.json");

    let handle = start_mock_supervisor(&xdg, reg).await;
    let client = DaemonControlClient::new(handle.socket_path.clone());

    let sock_mode = fs::metadata(&handle.socket_path)
        .expect("control socket metadata")
        .permissions()
        .mode()
        & 0o777;
    assert_eq!(sock_mode, 0o600);
    assert_eq!(
        client
            .status()
            .await
            .expect("initial status")
            .lifecycle
            .state,
        DaemonStateKind::Unloaded
    );

    let (status, body) = http_get_json(handle.addr, "/ready").await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(body["state"], "unloaded");

    let load_a = client
        .load_stream(&load_req("model-a"), |_| {})
        .await
        .expect("load model-a");
    let ready_a = load_a.last().expect("at least one event");
    assert_eq!(ready_a.stage, "ready");
    let pid_a = ready_a.runner_pid.expect("runner pid for model-a");

    let (status, body) = http_get_json(handle.addr, "/ready").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["model"], "model-a");

    let chat = send_chat_completion(
        &handle.addr.ip().to_string(),
        handle.addr.port(),
        "model-a",
        "ping",
        |_| {},
    )
    .await
    .expect("chat completion");
    assert!(matches!(chat, ChatOutcome::Completed(ref t) if t == "ok"));

    let load_b = client
        .load_stream(&load_req("model-b"), |_| {})
        .await
        .expect("hot switch to model-b");
    let ready_b = load_b.last().expect("ready event");
    assert_eq!(ready_b.stage, "ready");
    assert_ne!(pid_a, ready_b.runner_pid.expect("runner pid for model-b"));

    let (status, body) = http_get_json(handle.addr, "/ready").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["model"], "model-b");

    let unload = client
        .unload(&UnloadRequest {
            force: false,
            drain_timeout_secs: None,
        })
        .await
        .expect("unload");
    assert_eq!(unload.lifecycle.state, DaemonStateKind::Unloaded);

    let (status, body) = http_get_json(handle.addr, "/ready").await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(body["state"], "unloaded");

    let reload_a = client
        .load_stream(&load_req("model-a"), |_| {})
        .await
        .expect("reload model-a");
    let crash_pid = reload_a
        .last()
        .and_then(|e| e.runner_pid)
        .expect("runner pid to kill");
    assert!(StdCommand::new("kill")
        .args(["-9", &crash_pid.to_string()])
        .status()
        .expect("invoke kill -9")
        .success());

    let failed = wait_for_daemon_state(&client, DaemonStateKind::Failed).await;
    assert_eq!(failed.lifecycle.state, DaemonStateKind::Failed);
    let (status, body) = http_get_json(handle.addr, "/ready").await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(body["state"], "failed");

    let recovered = client
        .load_stream(&load_req("model-b"), |_| {})
        .await
        .expect("recover by loading model-b");
    assert_eq!(recovered.last().expect("ready event").stage, "ready");
    let (status, body) = http_get_json(handle.addr, "/ready").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["model"], "model-b");

    handle.shutdown();
    handle.wait().await.expect("graceful daemon shutdown");
}

#[test]
fn binary_executes_bench_subcommand_json_end_to_end() {
    let dir = tempdir().expect("tempdir");
    let output = isolated_cmd(dir.path())
        .args([
            "bench",
            "mock-model",
            "--prefill",
            "32",
            "--gen",
            "8",
            "--warmup",
            "0",
            "--repetitions",
            "1",
            "--verify-golden",
            "--mock-engine",
            "--json",
        ])
        .output()
        .expect("execute xedeek bench");
    assert!(
        output.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );
    let report: Value = serde_json::from_slice(&output.stdout).expect("parse bench JSON");
    assert_eq!(report["model"], "mock-model");
    assert_eq!(report["prefill"][0]["label"], "pp32");
    assert_eq!(report["decode"][0]["label"], "tg8");
    assert!(report["golden_tokens"].is_array());
}

#[test]
fn binary_executes_doctor_json_in_isolated_xdg_without_touching_gpu() {
    let dir = tempdir().expect("create tempdir");
    let output = isolated_cmd(dir.path())
        .args(["doctor", "--json"])
        .env("XEDEEK_KERNELS_DIR", dir.path().join("missing.zebin_pack"))
        .env("XEDEEK_ZE_LOADER_PATH", dir.path().join("missing_ze.so"))
        .output()
        .expect("execute xedeek doctor --json");
    assert!(
        output.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&output.stderr)
    );

    let report: Value = serde_json::from_slice(&output.stdout).expect("parse doctor JSON");
    assert_eq!(report["mode"], "check");
    assert_eq!(report["daemon_running"], false);
    assert!(report["profile"].is_null());
    assert_eq!(
        report["hardware_profile_path"],
        dir.path()
            .join("state/xedeek/hardware_profile.json")
            .display()
            .to_string()
    );
    let checks = report["env_checks"].as_array().expect("env_checks array");
    assert_eq!(checks.len(), 8);
    assert_eq!(checks[0]["name"], "zebin_pack");
    assert_eq!(checks[0]["status"], "fail");
    assert_eq!(checks[1]["name"], "level_zero");
    assert_eq!(checks[1]["status"], "fail");
    assert_eq!(checks[2]["name"], "drm_render");
    assert_eq!(report["summary"]["env_warn"], 5);
    assert_eq!(report["summary"]["op_ok"], 0);
}

#[tokio::test]
async fn unified_cli_use_save_status_and_chat_end_to_end_with_mock_engine() {
    let tmp = tempdir().expect("tempdir");
    let xdg = isolated_xdg(tmp.path());

    let mut reg = ModelRegistry::new();
    let mut with_draft = ModelSpec::new("spec-model");
    with_draft.draft_model = Some("spec-draft".into());
    reg.insert("model-spec", with_draft)
        .expect("insert model-spec");
    reg.insert("model-plain", ModelSpec::new("plain-model"))
        .expect("insert model-plain");
    reg.save(xdg.models_registry_path())
        .expect("save models.json");

    let out = run_cli(tmp.path(), &["--json", "status"], None).await;
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let offline: Value = serde_json::from_slice(&out.stdout).expect("parse offline status JSON");
    assert_eq!(offline["daemon_running"], false);
    assert_eq!(offline["state"], "stopped");
    assert_eq!(offline["models_count"], 2);

    let handle = start_mock_supervisor(&xdg, reg).await;

    let out = run_cli(tmp.path(), &["use", "--no-spec"], None).await;
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("no active model loaded"));

    let out = run_cli(
        tmp.path(),
        &["use", "model-spec", "--no-spec", "--save"],
        None,
    )
    .await;
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let saved_reg = ModelRegistry::load(xdg.models_registry_path()).expect("reload models.json");
    let saved_spec = saved_reg.get("model-spec").expect("model-spec present");
    assert_eq!(saved_spec.spec_enabled, Some(false));
    assert_eq!(saved_spec.draft_model, Some(PathBuf::from("spec-draft")));

    let out = run_cli(tmp.path(), &["status"], None).await;
    assert!(out.status.success());
    let status_off = String::from_utf8_lossy(&out.stdout);
    assert!(status_off.contains("SPEC=off"), "status: {status_off}");
    assert!(status_off.contains("model-spec"), "status: {status_off}");

    let out = run_cli(
        tmp.path(),
        &["use", "--spec", "--max-ctx", "8192", "--save"],
        None,
    )
    .await;
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let saved_reg = ModelRegistry::load(xdg.models_registry_path()).expect("reload models.json");
    let saved_spec = saved_reg.get("model-spec").expect("model-spec present");
    assert_eq!(saved_spec.spec_enabled, Some(true));
    assert_eq!(saved_spec.max_ctx, Some(8192));
    assert_eq!(saved_spec.draft_model, Some(PathBuf::from("spec-draft")));

    let out = run_cli(tmp.path(), &["status", "--json"], None).await;
    assert!(out.status.success());
    let json_status: Value = serde_json::from_slice(&out.stdout).expect("parse status JSON");
    assert_eq!(json_status["daemon_running"], true);
    assert_eq!(json_status["lifecycle"]["active_model"], "model-spec");
    assert_eq!(json_status["spec_enabled"], true);
    assert_eq!(json_status["max_ctx"], 8192);

    let out = run_cli(tmp.path(), &["chat", "ping"], None).await;
    assert!(out.status.success());
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "ok");

    let out = run_cli(tmp.path(), &["chat"], Some(b"ping from stdin\n")).await;
    assert!(out.status.success());
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "ok");

    let out = run_cli(tmp.path(), &["use", "model-plain"], None).await;
    assert!(out.status.success());

    let out = run_cli(tmp.path(), &["use", "--spec"], None).await;
    assert!(!out.status.success());
    assert!(String::from_utf8_lossy(&out.stderr).contains("draft_model"));

    let out = run_cli(tmp.path(), &["--json", "status"], None).await;
    assert!(out.status.success());
    let json_status: Value = serde_json::from_slice(&out.stdout).expect("parse status JSON");
    assert_eq!(json_status["lifecycle"]["active_model"], "model-plain");
    assert_eq!(json_status["spec_enabled"], false);

    handle.shutdown();
    handle.wait().await.expect("graceful daemon shutdown");
}

#[tokio::test]
async fn runner_startup_timeout_kills_hung_child_and_returns_error() {
    let tmp = tempdir().expect("tempdir");
    let xdg = isolated_xdg(tmp.path());
    let hung_runner = tmp.path().join("hung-runner.sh");
    fs::write(&hung_runner, "#!/bin/sh\nexec cat >/dev/null\n").expect("write script");
    fs::set_permissions(&hung_runner, fs::Permissions::from_mode(0o755)).expect("chmod");

    let backend = ProcessRunnerBackend::new(&hung_runner, xdg, true)
        .with_startup_timeout(Duration::from_millis(100));
    let (tx, _rx) = mpsc::channel(8);
    let err = backend
        .spawn_runner(
            RunnerSpawnRequest {
                model_id: "hung-model".into(),
                spec: ModelSpec::new("hung-model"),
                daemon_cfg: DaemonConfig::default(),
                generation: 1,
                cancel: CancellationToken::new(),
            },
            tx,
        )
        .await
        .expect_err("hung runner must fail on startup timeout");
    assert!(err.to_string().contains("timed out"), "unexpected: {err}");
}

#[tokio::test]
async fn send_chat_completion_surfaces_sse_error_chunks_and_corrupt_config_fails_loudly() {
    let (addr, server) = spawn_raw_sse(concat!(
        "data: {\"error\":{\"message\":\"Internal inference error\",\"type\":\"server_error\"}}\n\n",
        "data: [DONE]\n\n"
    ))
    .await;
    let err = send_chat_completion("127.0.0.1", addr.port(), "m", "hi", |_| {})
        .await
        .expect_err("SSE error chunk must return Err");
    assert!(
        err.to_string().contains("Internal inference error"),
        "unexpected: {err}"
    );
    server.await.expect("server exits");

    let tmp = tempdir().expect("tempdir");
    let xdg = isolated_xdg(tmp.path());
    fs::create_dir_all(&xdg.config_dir).expect("mkdir config");
    fs::write(xdg.daemon_config_path(), b"{not valid json").expect("write corrupt daemon.json");
    let err = xedeek_cli::commands::cmd_status(true, &xdg)
        .await
        .expect_err("corrupt daemon.json must error");
    assert!(err.to_string().contains("daemon.json"), "unexpected: {err}");
}

#[tokio::test]
async fn send_chat_completion_streams_reasoning_and_rejects_malformed_sse_json() {
    let (addr, server) = spawn_raw_sse(concat!(
        "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"plan\"}}]}\n\n",
        "data: {\"choices\":[{\"delta\":{\"content\":\"done\"}}]}\n\n",
        "data: [DONE]\n\n"
    ))
    .await;
    let mut streamed = String::new();
    let outcome = send_chat_completion("127.0.0.1", addr.port(), "m", "hi", |chunk| {
        streamed.push_str(chunk);
    })
    .await
    .expect("reasoning + content SSE must succeed");
    assert_eq!(streamed, "<think>\nplan\n</think>\ndone");
    assert!(matches!(outcome, ChatOutcome::Completed(ref s) if s == "done"));
    server.await.expect("server exits");

    let (addr, server) = spawn_raw_sse("data: {corrupt-json\n\n").await;
    let err = send_chat_completion("127.0.0.1", addr.port(), "m", "hi", |_| {})
        .await
        .expect_err("malformed SSE JSON frame must return Err");
    assert!(
        err.to_string().contains("malformed SSE JSON frame"),
        "unexpected: {err}"
    );
    server.await.expect("server exits");
}
