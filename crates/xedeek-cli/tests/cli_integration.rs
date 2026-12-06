//! Tier 1 integration tests for `xedeek-cli`:
//! - Clean-slate Ollama-like subcommand parsing & rejection of legacy flat flags
//! - Isolated `HOME`/`XDG_*` systemd user unit generation & non-destructive config init
//! - End-to-end Supervisor (`daemon run --mock-engine`) <-> real spawned `xedeek __runner`
//!   child process lifecycle: `load A -> /ready 200 -> /v1/chat/completions -> load B (hot switch)
//!   -> unload -> /ready 503` and `SIGKILL` runner crash recovery
//! - `xedeek bench <model> --mock-engine` binary JSON execution

use std::collections::BTreeMap;
use std::ffi::OsString;
use std::fs;
use std::io::Write as _;
use std::net::SocketAddr;
use std::os::unix::fs::PermissionsExt;
use std::path::PathBuf;
use std::process::{Command as StdCommand, Stdio};
use std::sync::Mutex;
use std::time::Duration;

use bytes::Bytes;
use clap::Parser;
use http_body_util::{BodyExt, Full};
use hyper::client::conn::http1;
use hyper::{header, Request, StatusCode};
use hyper_util::rt::TokioIo;
use serde_json::Value;
use tempfile::tempdir;
use tokio::net::TcpStream;
use xedeek_cli::{
    install_daemon_with, send_chat_completion, start_daemon_supervisor, uninstall_daemon_with,
    ChatArgs, ChatOutcome, Cli, Command, DaemonAction, DaemonControlClient, DaemonInstallArgs,
    DaemonUninstallArgs, SystemCommandRunner, UseArgs,
};
use xedeek_core::{DaemonConfig, ModelRegistry, ModelSpec, XdgPaths};
use xedeek_runtime::telemetry::DaemonStateKind;
use xedeek_server::{xdg_config_loader, LoadRequest, UnloadRequest};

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

fn isolated_xdg(root: &std::path::Path) -> XdgPaths {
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
    let io = TokioIo::new(stream);
    let (mut sender, conn) = http1::handshake(io).await.expect("HTTP/1.1 handshake");
    let _driver = tokio::spawn(async move {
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
    let json = serde_json::from_slice(&body).expect("parse JSON");
    (status, json)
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

    // Global --json works before and after subcommands.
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

    // `use` (and aliases `load` / `switch`) with optional model and --save.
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

    let switch_alias = Cli::try_parse_from(["xedeek", "switch", "qwen3.8-flash-next"])
        .expect("parse switch alias");
    assert!(matches!(switch_alias.command, Command::Use(_)));

    assert!(
        Cli::try_parse_from(["xedeek", "use", "qwen3.8-flash-next", "--spec", "--no-spec"])
            .is_err()
    );

    let stop_alias = Cli::try_parse_from(["xedeek", "stop", "--force"]).expect("parse stop alias");
    assert!(matches!(stop_alias.command, Command::Unload(_)));

    let chat = Cli::try_parse_from(["xedeek", "chat", "hello"]).expect("parse chat");
    assert!(matches!(
        chat.command,
        Command::Chat(ChatArgs { prompt: Some(_) })
    ));

    let run_alias = Cli::try_parse_from(["xedeek", "run"]).expect("parse run alias");
    assert!(matches!(
        run_alias.command,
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

    let bench = Cli::try_parse_from([
        "xedeek",
        "bench",
        "qwen3.8-flash-next",
        "--prefill",
        "64,128",
        "--gen",
        "8,16",
        "--mock-engine",
    ])
    .expect("parse bench");
    assert!(matches!(bench.command, Command::Bench(_)));

    // Removed redundant commands are rejected.
    assert!(Cli::try_parse_from(["xedeek", "spec", "status"]).is_err());
    assert!(Cli::try_parse_from(["xedeek", "calibrate"]).is_err());
    assert!(Cli::try_parse_from(["xedeek", "daemon", "status"]).is_err());

    // Legacy flat flags are rejected.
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

    // Sibling kernel packs alongside `xedeek` must be atomically installed into
    // `$XDG_DATA_HOME/xedeek/kernels/` when `--install-bin` runs.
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

    // Second install must NOT overwrite existing user configs.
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
    let preserved_cfg = DaemonConfig::load(xdg.daemon_config_path()).expect("reload daemon.json");
    assert_eq!(preserved_cfg.port, 9090);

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

    let daemon_cfg = DaemonConfig {
        host: "127.0.0.1".into(),
        port: 0,
        ..DaemonConfig::default()
    };

    let exe_path = PathBuf::from(env!("CARGO_BIN_EXE_xedeek"));
    let handle = start_daemon_supervisor(
        daemon_cfg,
        reg,
        xdg.clone(),
        exe_path,
        true,
        xdg_config_loader(xdg.clone()),
    )
    .await
    .expect("start daemon supervisor");

    // Persist the test daemon's ephemeral port to isolated daemon.json so reload-config keeps it.
    DaemonConfig {
        host: "127.0.0.1".into(),
        port: handle.addr.port(),
        ..DaemonConfig::default()
    }
    .save(xdg.daemon_config_path())
    .expect("save isolated daemon.json");

    let client = DaemonControlClient::new(handle.socket_path.clone());

    // Control UDS socket is synchronously bound with owner-only 0600 permissions before return.
    let sock_mode = fs::metadata(&handle.socket_path)
        .expect("control socket metadata")
        .permissions()
        .mode()
        & 0o777;
    assert_eq!(sock_mode, 0o600);

    let initial = client
        .status()
        .await
        .expect("initial status over bound UDS");
    assert_eq!(initial.lifecycle.state, DaemonStateKind::Unloaded);

    // 1. Unloaded -> /ready returns 503.
    let (status, body) = http_get_json(handle.addr, "/ready").await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(body["state"], "unloaded");

    // 2. Load model-a -> real `xedeek __runner --mock-engine` spawns, /ready 200.
    let load_a_events = client
        .load_stream(
            &LoadRequest {
                model_id: "model-a".into(),
                force: false,
                drain_timeout_secs: None,
                spec_enabled: None,
                ..LoadRequest::default()
            },
            |_| {},
        )
        .await
        .expect("load model-a");
    let ready_a = load_a_events.last().expect("at least one event");
    assert_eq!(ready_a.stage, "ready");
    let pid_a = ready_a.runner_pid.expect("runner pid for model-a");

    let (status, body) = http_get_json(handle.addr, "/ready").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["model"], "model-a");

    // 3. /v1/chat/completions streams real tokens from spawned runner over UDS.
    let chat = send_chat_completion(
        &handle.addr.ip().to_string(),
        handle.addr.port(),
        "model-a",
        "ping",
        |_| {},
    )
    .await
    .expect("chat completion");
    match chat {
        ChatOutcome::Completed(text) => assert_eq!(text, "ok"),
        ChatOutcome::NotReady { message, .. } => panic!("unexpected not_ready: {message}"),
    }

    // 4. Hot switch to model-b -> new runner PID, /ready 200 with model-b.
    let load_b_events = client
        .load_stream(
            &LoadRequest {
                model_id: "model-b".into(),
                force: false,
                drain_timeout_secs: None,
                spec_enabled: None,
                ..LoadRequest::default()
            },
            |_| {},
        )
        .await
        .expect("hot switch to model-b");
    let ready_b = load_b_events.last().expect("ready event");
    assert_eq!(ready_b.stage, "ready");
    let pid_b = ready_b.runner_pid.expect("runner pid for model-b");
    assert_ne!(pid_a, pid_b);

    let (status, body) = http_get_json(handle.addr, "/ready").await;
    assert_eq!(status, StatusCode::OK);
    assert_eq!(body["model"], "model-b");

    // 5. Unload -> /ready returns 503.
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

    // 6. Crash recovery: load model-a, SIGKILL its runner child, verify Failed -> reload model-b -> Ready.
    let reload_a = client
        .load_stream(
            &LoadRequest {
                model_id: "model-a".into(),
                force: false,
                drain_timeout_secs: None,
                spec_enabled: None,
                ..LoadRequest::default()
            },
            |_| {},
        )
        .await
        .expect("reload model-a");
    let crash_pid = reload_a
        .last()
        .and_then(|e| e.runner_pid)
        .expect("runner pid to kill");

    let kill_status = StdCommand::new("kill")
        .args(["-9", &crash_pid.to_string()])
        .status()
        .expect("invoke kill -9");
    assert!(kill_status.success());

    let failed = wait_for_daemon_state(&client, DaemonStateKind::Failed).await;
    assert_eq!(failed.lifecycle.state, DaemonStateKind::Failed);
    let (status, body) = http_get_json(handle.addr, "/ready").await;
    assert_eq!(status, StatusCode::SERVICE_UNAVAILABLE);
    assert_eq!(body["state"], "failed");

    let recovered = client
        .load_stream(
            &LoadRequest {
                model_id: "model-b".into(),
                force: false,
                drain_timeout_secs: None,
                spec_enabled: None,
                ..LoadRequest::default()
            },
            |_| {},
        )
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
    let bin = env!("CARGO_BIN_EXE_xedeek");
    let output = StdCommand::new(bin)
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
        .env_clear()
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
    let home = dir.path().join("home");
    let config = dir.path().join("config");
    let state = dir.path().join("state");
    let cache = dir.path().join("cache");
    let data = dir.path().join("data");
    let runtime = dir.path().join("run");
    fs::create_dir_all(&home).expect("mkdir home");
    fs::create_dir_all(&config).expect("mkdir config");
    fs::create_dir_all(&state).expect("mkdir state");
    fs::create_dir_all(&cache).expect("mkdir cache");
    fs::create_dir_all(&data).expect("mkdir data");
    fs::create_dir_all(&runtime).expect("mkdir runtime");

    let bin = env!("CARGO_BIN_EXE_xedeek");
    let output = StdCommand::new(bin)
        .args(["doctor", "--json"])
        .env_clear()
        .env("HOME", &home)
        .env("XDG_CONFIG_HOME", &config)
        .env("XDG_STATE_HOME", &state)
        .env("XDG_CACHE_HOME", &cache)
        .env("XDG_DATA_HOME", &data)
        .env("XDG_RUNTIME_DIR", &runtime)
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
        state
            .join("xedeek")
            .join("hardware_profile.json")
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

fn run_isolated_cli(root: &std::path::Path, args: &[&str]) -> std::process::Output {
    let bin = env!("CARGO_BIN_EXE_xedeek");
    StdCommand::new(bin)
        .args(args)
        .env_clear()
        .env("HOME", root.join("home"))
        .env("XDG_CONFIG_HOME", root.join("config"))
        .env("XDG_STATE_HOME", root.join("state"))
        .env("XDG_CACHE_HOME", root.join("cache"))
        .env("XDG_DATA_HOME", root.join("data"))
        .env("XDG_RUNTIME_DIR", root.join("run"))
        .output()
        .expect("execute xedeek CLI")
}

fn run_isolated_cli_with_stdin(
    root: &std::path::Path,
    args: &[&str],
    stdin_bytes: &[u8],
) -> std::process::Output {
    let bin = env!("CARGO_BIN_EXE_xedeek");
    let mut child = StdCommand::new(bin)
        .args(args)
        .env_clear()
        .env("HOME", root.join("home"))
        .env("XDG_CONFIG_HOME", root.join("config"))
        .env("XDG_STATE_HOME", root.join("state"))
        .env("XDG_CACHE_HOME", root.join("cache"))
        .env("XDG_DATA_HOME", root.join("data"))
        .env("XDG_RUNTIME_DIR", root.join("run"))
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn xedeek CLI");
    if let Some(mut stdin) = child.stdin.take() {
        stdin.write_all(stdin_bytes).expect("write stdin");
    }
    child.wait_with_output().expect("wait xedeek CLI")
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

    let root = tmp.path().to_path_buf();

    // 0. Before daemon starts: `xedeek --json status` falls back cleanly to offline status.
    let root_c = root.clone();
    let out = tokio::task::spawn_blocking(move || run_isolated_cli(&root_c, &["--json", "status"]))
        .await
        .expect("join cli");
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    let offline: Value = serde_json::from_slice(&out.stdout).expect("parse offline status JSON");
    assert_eq!(offline["daemon_running"], false);
    assert_eq!(offline["state"], "stopped");
    assert_eq!(offline["models_count"], 2);

    let daemon_cfg = DaemonConfig {
        host: "127.0.0.1".into(),
        port: 0,
        ..DaemonConfig::default()
    };

    let exe_path = PathBuf::from(env!("CARGO_BIN_EXE_xedeek"));
    let handle = start_daemon_supervisor(
        daemon_cfg,
        reg,
        xdg.clone(),
        exe_path,
        true,
        xdg_config_loader(xdg.clone()),
    )
    .await
    .expect("start daemon supervisor");

    // Persist the test daemon's ephemeral port to isolated daemon.json so reload-config keeps it.
    DaemonConfig {
        host: "127.0.0.1".into(),
        port: handle.addr.port(),
        ..DaemonConfig::default()
    }
    .save(xdg.daemon_config_path())
    .expect("save isolated daemon.json");

    // 1. Unloaded: `xedeek use --no-spec` without model name errors cleanly.
    let root_c = root.clone();
    let out = tokio::task::spawn_blocking(move || run_isolated_cli(&root_c, &["use", "--no-spec"]))
        .await
        .expect("join cli");
    assert!(!out.status.success());
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(
        stderr.contains("no active model loaded"),
        "stderr: {stderr}"
    );

    // 2. `xedeek use model-spec --no-spec --save` persists spec_enabled=false while preserving draft_model.
    let root_c = root.clone();
    let out = tokio::task::spawn_blocking(move || {
        run_isolated_cli(&root_c, &["use", "model-spec", "--no-spec", "--save"])
    })
    .await
    .expect("join cli");
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    let saved_reg = ModelRegistry::load(xdg.models_registry_path()).expect("reload models.json");
    let saved_spec = saved_reg.get("model-spec").expect("model-spec present");
    assert_eq!(saved_spec.spec_enabled, Some(false));
    assert_eq!(saved_spec.draft_model, Some(PathBuf::from("spec-draft")));

    let root_c = root.clone();
    let out = tokio::task::spawn_blocking(move || run_isolated_cli(&root_c, &["status"]))
        .await
        .expect("join cli");
    assert!(out.status.success());
    let status_off = String::from_utf8_lossy(&out.stdout);
    assert!(
        status_off.contains("SPEC=off"),
        "status output: {status_off}"
    );
    assert!(
        status_off.contains("model-spec"),
        "status output: {status_off}"
    );

    // 3. In-place `xedeek use --spec --max-ctx 8192 --save` (omitting model name!) re-enables spec & updates max_ctx.
    let root_c = root.clone();
    let out = tokio::task::spawn_blocking(move || {
        run_isolated_cli(&root_c, &["use", "--spec", "--max-ctx", "8192", "--save"])
    })
    .await
    .expect("join cli");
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

    let root_c = root.clone();
    let out = tokio::task::spawn_blocking(move || run_isolated_cli(&root_c, &["status", "--json"]))
        .await
        .expect("join cli");
    assert!(out.status.success());
    let json_status: Value = serde_json::from_slice(&out.stdout).expect("parse status JSON");
    assert_eq!(json_status["daemon_running"], true);
    assert_eq!(json_status["lifecycle"]["active_model"], "model-spec");
    assert_eq!(json_status["spec_enabled"], true);
    assert_eq!(json_status["max_ctx"], 8192);

    // 4. `xedeek chat "ping"` and piped stdin `xedeek chat` default to active model without naming it.
    let root_c = root.clone();
    let out = tokio::task::spawn_blocking(move || run_isolated_cli(&root_c, &["chat", "ping"]))
        .await
        .expect("join cli");
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "ok");

    let root_c = root.clone();
    let out = tokio::task::spawn_blocking(move || {
        run_isolated_cli_with_stdin(&root_c, &["chat"], b"ping from stdin\n")
    })
    .await
    .expect("join cli");
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "ok");

    // 5. Loading a model without draft_model and running `xedeek use --spec` errors cleanly without disturbing active model.
    let root_c = root.clone();
    let out =
        tokio::task::spawn_blocking(move || run_isolated_cli(&root_c, &["use", "model-plain"]))
            .await
            .expect("join cli");
    assert!(
        out.status.success(),
        "stderr: {}",
        String::from_utf8_lossy(&out.stderr)
    );

    let root_c = root.clone();
    let out = tokio::task::spawn_blocking(move || run_isolated_cli(&root_c, &["use", "--spec"]))
        .await
        .expect("join cli");
    assert!(!out.status.success());
    let stderr = String::from_utf8_lossy(&out.stderr);
    assert!(stderr.contains("draft_model"), "stderr: {stderr}");

    let root_c = root.clone();
    let out = tokio::task::spawn_blocking(move || run_isolated_cli(&root_c, &["--json", "status"]))
        .await
        .expect("join cli");
    assert!(out.status.success());
    let json_status: Value = serde_json::from_slice(&out.stdout).expect("parse status JSON");
    assert_eq!(json_status["lifecycle"]["active_model"], "model-plain");
    assert_eq!(json_status["spec_enabled"], false);

    handle.shutdown();
    handle.wait().await.expect("graceful daemon shutdown");
}

#[tokio::test]
async fn runner_startup_timeout_kills_hung_child_and_returns_error() {
    use tokio::sync::mpsc;
    use tokio_util::sync::CancellationToken;
    use xedeek_cli::ProcessRunnerBackend;
    use xedeek_server::{RunnerBackend, RunnerSpawnRequest};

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
    assert!(
        err.to_string().contains("timed out"),
        "unexpected error: {err}"
    );
}

#[tokio::test]
async fn send_chat_completion_surfaces_sse_error_chunks_and_corrupt_config_fails_loudly() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    // 1. SSE error chunk must fail instead of returning empty Ok(Completed("")).
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("local_addr");
    let server = tokio::spawn(async move {
        let (mut sock, _) = listener.accept().await.expect("accept");
        let mut buf = [0u8; 2048];
        let _ = sock.read(&mut buf).await;
        let sse_body = concat!(
            "data: {\"error\":{\"message\":\"Internal inference error\",\"type\":\"server_error\"}}\n\n",
            "data: [DONE]\n\n"
        );
        let resp = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            sse_body.len(),
            sse_body
        );
        sock.write_all(resp.as_bytes()).await.expect("write resp");
    });

    let err = send_chat_completion("127.0.0.1", addr.port(), "m", "hi", |_| {})
        .await
        .expect_err("SSE error chunk must return Err");
    assert!(
        err.to_string().contains("Internal inference error"),
        "unexpected error: {err}"
    );
    server.await.expect("server exits");

    // 2. Corrupt daemon.json must fail loudly rather than silently falling back to defaults.
    let tmp = tempdir().expect("tempdir");
    let xdg = isolated_xdg(tmp.path());
    fs::create_dir_all(&xdg.config_dir).expect("mkdir config");
    fs::write(xdg.daemon_config_path(), b"{not valid json").expect("write corrupt daemon.json");
    let err = xedeek_cli::commands::cmd_status(true, &xdg)
        .await
        .expect_err("corrupt daemon.json must error");
    assert!(
        err.to_string().contains("daemon.json"),
        "unexpected error: {err}"
    );
}

#[tokio::test]
async fn send_chat_completion_streams_reasoning_and_rejects_malformed_sse_json() {
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::TcpListener;

    // 1. Reasoning + content deltas stream cleanly via shared SSE reader.
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("local_addr");
    let server = tokio::spawn(async move {
        let (mut sock, _) = listener.accept().await.expect("accept");
        let mut buf = [0u8; 2048];
        let _ = sock.read(&mut buf).await;
        let sse_body = concat!(
            "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"plan\"}}]}\n\n",
            "data: {\"choices\":[{\"delta\":{\"content\":\"done\"}}]}\n\n",
            "data: [DONE]\n\n"
        );
        let resp = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            sse_body.len(),
            sse_body
        );
        sock.write_all(resp.as_bytes()).await.expect("write resp");
    });

    let mut streamed = String::new();
    let outcome = send_chat_completion("127.0.0.1", addr.port(), "m", "hi", |chunk| {
        streamed.push_str(chunk);
    })
    .await
    .expect("reasoning + content SSE must succeed");
    assert_eq!(streamed, "<think>\nplan\n</think>\ndone");
    assert!(matches!(outcome, ChatOutcome::Completed(ref s) if s == "done"));
    server.await.expect("server exits");

    // 2. Malformed SSE JSON frame must fail loudly rather than being silently ignored.
    let listener = TcpListener::bind("127.0.0.1:0").await.expect("bind");
    let addr = listener.local_addr().expect("local_addr");
    let server = tokio::spawn(async move {
        let (mut sock, _) = listener.accept().await.expect("accept");
        let mut buf = [0u8; 2048];
        let _ = sock.read(&mut buf).await;
        let sse_body = "data: {corrupt-json\n\n";
        let resp = format!(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{}",
            sse_body.len(),
            sse_body
        );
        sock.write_all(resp.as_bytes()).await.expect("write resp");
    });

    let err = send_chat_completion("127.0.0.1", addr.port(), "m", "hi", |_| {})
        .await
        .expect_err("malformed SSE JSON frame must return Err");
    assert!(
        err.to_string().contains("malformed SSE JSON frame"),
        "unexpected error: {err}"
    );
    server.await.expect("server exits");
}
