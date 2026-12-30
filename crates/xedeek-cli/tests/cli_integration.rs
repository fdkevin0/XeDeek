//! Tier 1 integration tests for `xedeek-cli`.

mod common;

use std::fs;
use std::net::SocketAddr;
use std::os::unix::fs::PermissionsExt;
use std::path::PathBuf;
use std::process::Command as StdCommand;
use std::sync::Mutex;
use std::time::Duration;

use clap::Parser;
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
    ChatArgs, ChatOutcome, Cli, Command, DaemonAction, DaemonControlClient, DaemonInstallArgs,
    DaemonUninstallArgs, DoctorArgs, LsArgs, ProcessRunnerBackend, RunArgs, SystemCommandRunner,
    UseArgs,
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

fn parse_cli(line: &str) -> Cli {
    Cli::try_parse_from(line.split_whitespace()).unwrap_or_else(|e| panic!("parse `{line}`: {e}"))
}

fn assert_parse_err(cases: &[&str]) {
    for line in cases {
        assert!(
            Cli::try_parse_from(line.split_whitespace()).is_err(),
            "expected err: `{line}`"
        );
    }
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
fn cli_parses_v2_subcommands_and_rejects_legacy_flat_flags() {
    let Command::Daemon {
        action: DaemonAction::Install(a),
    } = parse_cli("xedeek daemon install").command
    else {
        panic!("expected Daemon::Install");
    };
    assert_eq!(
        (a.host.as_str(), a.port, a.enable_linger, a.install_bin),
        ("127.0.0.1", 8080, false, false)
    );

    let install =
        parse_cli("xedeek daemon install --host 0.0.0.0 --port 8080 --enable-linger --install-bin");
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

    let s1 = parse_cli("xedeek --json status");
    assert!(s1.json && matches!(s1.command, Command::Status));
    let s2 = parse_cli("xedeek ps --json");
    assert!(s2.json && matches!(s2.command, Command::Status));
    let ls = parse_cli("xedeek models --json");
    assert!(ls.json && matches!(ls.command, Command::Ls(LsArgs { recommend: false })));
    let ls_rec = parse_cli("xedeek models --recommend --json");
    assert!(ls_rec.json && matches!(ls_rec.command, Command::Ls(LsArgs { recommend: true })));

    assert!(matches!(
        parse_cli("xedeek use qwen3.8-flash-next --max-ctx 65536 --max-batch-size 4 --keep-alive 30m --no-spec --force --save").command,
        Command::Use(UseArgs { model: Some(_), spec: false, no_spec: true, force: true, save: true, .. })
    ));
    assert!(matches!(
        parse_cli("xedeek use --no-spec --save").command,
        Command::Use(UseArgs {
            model: None,
            spec: false,
            no_spec: true,
            save: true,
            ..
        })
    ));
    assert!(matches!(
        parse_cli("xedeek load qwen3.8-flash-next --spec").command,
        Command::Use(UseArgs {
            spec: true,
            no_spec: false,
            ..
        })
    ));
    assert!(matches!(
        parse_cli("xedeek switch qwen3.8-flash-next").command,
        Command::Use(_)
    ));
    assert!(matches!(
        parse_cli("xedeek stop --force").command,
        Command::Unload(_)
    ));
    assert!(matches!(
        parse_cli("xedeek chat hello").command,
        Command::Chat(ChatArgs { prompt: Some(_) })
    ));
    assert_eq!(
        parse_cli("xedeek run qwen4-35b").command,
        Command::Run(RunArgs {
            model: "qwen4-35b".into(),
            prompt: None
        })
    );

    let doctor = parse_cli("xedeek doctor --tune --json --force");
    assert!(doctor.json);
    assert!(matches!(
        doctor.command,
        Command::Doctor(DoctorArgs {
            tune: true,
            force: true,
            device: None,
        })
    ));
    assert!(matches!(
        parse_cli("xedeek bench qwen3.8-flash-next --prefill 64,128 --gen 8,16 --mock-engine")
            .command,
        Command::Bench(_)
    ));

    assert_parse_err(&[
        "xedeek use qwen3.8-flash-next --spec --no-spec",
        "xedeek spec status",
        "xedeek calibrate",
        "xedeek daemon status",
        "xedeek --serve",
        "xedeek --bench",
        "xedeek --prompt hi",
        "xedeek --calibrate-vram",
        "xedeek --preset fast",
    ]);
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

    let piped = isolated_cmd(dir.path())
        .args(["doctor"])
        .env("XEDEEK_KERNELS_DIR", dir.path().join("missing.zebin_pack"))
        .env("XEDEEK_ZE_LOADER_PATH", dir.path().join("missing_ze.so"))
        .output()
        .unwrap();
    assert!(piped.status.success());
    let plain_text = String::from_utf8(piped.stdout).unwrap();
    assert!(!plain_text.contains('\x1b'));
    assert!(plain_text.starts_with("XeDeek Doctor (check)"));
    assert!(!plain_text.contains("╭─") && !plain_text.contains("Op Health"));
    assert!((6..=8).contains(&plain_text.lines().count()));
    assert!(
        plain_text.contains("▲ profile")
            && plain_text.contains("outdated → run xedeek doctor --tune")
    );

    let forced_rich = isolated_cmd(dir.path())
        .args(["doctor"])
        .env("CLICOLOR_FORCE", "1")
        .env("XEDEEK_KERNELS_DIR", dir.path().join("missing.zebin_pack"))
        .env("XEDEEK_ZE_LOADER_PATH", dir.path().join("missing_ze.so"))
        .output()
        .unwrap();
    assert!(forced_rich.status.success());
    let rich_text = String::from_utf8(forced_rich.stdout).unwrap();
    assert!(rich_text.contains('\x1b') && !rich_text.contains("╭─"));

    let no_color = isolated_cmd(dir.path())
        .args(["doctor"])
        .env("CLICOLOR_FORCE", "1")
        .env("NO_COLOR", "1")
        .env("XEDEEK_KERNELS_DIR", dir.path().join("missing.zebin_pack"))
        .env("XEDEEK_ZE_LOADER_PATH", dir.path().join("missing_ze.so"))
        .output()
        .unwrap();
    assert!(no_color.status.success());
    let no_color_text = String::from_utf8(no_color.stdout).unwrap();
    assert!(!no_color_text.contains('\x1b'));
    assert_eq!(no_color_text, plain_text);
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

    let status_off = run_cli_ok(tmp.path(), "status", None).await;
    assert_contains_all(
        &status_off,
        &[
            "SPEC=off",
            "model-spec",
            "Weights  : native (mock)",
            "KV=Q8_0",
        ],
    );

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

#[tokio::test]
async fn cli_version_flag_prints_compile_time_xedeek_version() {
    let tmp = tempdir().unwrap();
    let stdout = run_cli_ok(tmp.path(), "--version", None).await;
    assert_eq!(
        stdout.trim(),
        format!("xedeek {}", xedeek_cli::XEDEEK_VERSION)
    );
}
