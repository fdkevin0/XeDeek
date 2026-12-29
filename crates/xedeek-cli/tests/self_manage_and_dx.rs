//! Deterministic offline integration tests for `xedeek self`, `xedeek completions`,
//! `xedeek models --recommend`, curated aliases, and `xedeek run`.

mod common;

use std::ffi::OsStr;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use clap::Parser;
use common::http::{bytes_response, not_found, LoopbackHttpServer};
use common::{assert_contains_all, isolated_xdg, run_cli_json, run_cli_ok};
use flate2::write::GzEncoder;
use flate2::Compression;
use hyper::{header, Response, StatusCode};
use sha2::{Digest, Sha256};
use tempfile::tempdir;
use xedeek_cli::commands::{resolve_run_model, RunModelTarget};
use xedeek_cli::{
    install_self_with, prev_backup_path, recommend_models, resolve_curated_alias,
    start_daemon_supervisor, uninstall_self_with, update_self_with, Cli, Command, CompletionShell,
    CompletionsArgs, HardwareCapacity, LsArgs, RunArgs, SelfAction, SelfInstallArgs,
    SelfInstallEnv, SelfUninstallArgs, SelfUpdateArgs, SelfUpdateEnv, SelfUpdateStatus,
    SystemCommandRunner,
};
use xedeek_core::{ModelRegistry, ModelSpec};
use xedeek_server::{xdg_config_loader, DaemonConfig};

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

fn build_release_tarball(tag: &str, binary_payload: &[u8]) -> (Vec<u8>, String) {
    let mut encoder = GzEncoder::new(Vec::new(), Compression::fast());
    {
        let mut tar = tar::Builder::new(&mut encoder);
        let mut hdr = tar::Header::new_gnu();
        hdr.set_size(binary_payload.len() as u64);
        hdr.set_mode(0o755);
        hdr.set_cksum();
        tar.append_data(
            &mut hdr,
            format!("xedeek-{tag}-linux-x86_64/xedeek"),
            binary_payload,
        )
        .expect("append xedeek entry");
        tar.finish().expect("finish tar");
    }
    let archive = encoder.finish().expect("finish gzip");
    let sha = xedeek_core::hex_encode(&Sha256::digest(&archive));
    (archive, sha)
}

async fn spawn_release_mock(
    tag: String,
    archive_bytes: Vec<u8>,
    checksums_body: String,
    health_ok: Arc<AtomicBool>,
) -> LoopbackHttpServer {
    let asset = format!("xedeek-{tag}-linux-x86_64.tar.gz");
    let dl_archive = format!("/releases/download/{tag}/{asset}");
    let dl_sums = format!("/releases/download/{tag}/SHA256SUMS.txt");
    let redirect_loc = format!("/releases/tag/{tag}");
    LoopbackHttpServer::start(move |req| {
        let dl_archive = dl_archive.clone();
        let dl_sums = dl_sums.clone();
        let redirect_loc = redirect_loc.clone();
        let archive_bytes = archive_bytes.clone();
        let checksums_body = checksums_body.clone();
        let health_ok = Arc::clone(&health_ok);
        async move {
            let path = req.uri().path();
            let resp = if path == "/releases/latest" {
                Response::builder()
                    .status(StatusCode::FOUND)
                    .header(header::LOCATION, redirect_loc)
                    .body(http_body_util::Full::new(bytes::Bytes::new()))
                    .expect("redirect response")
            } else if path == dl_sums {
                bytes_response(StatusCode::OK, "text/plain", checksums_body)
            } else if path == dl_archive {
                bytes_response(StatusCode::OK, "application/gzip", archive_bytes)
            } else if path == "/health" {
                if health_ok.load(Ordering::SeqCst) {
                    bytes_response(StatusCode::OK, "application/json", r#"{"status":"ok"}"#)
                } else {
                    bytes_response(
                        StatusCode::SERVICE_UNAVAILABLE,
                        "application/json",
                        r#"{"status":"unhealthy"}"#,
                    )
                }
            } else {
                not_found()
            };
            Ok(resp)
        }
    })
    .await
}

fn count_restarts(runner: &RecordingRunner) -> usize {
    runner
        .0
        .lock()
        .unwrap()
        .iter()
        .filter(|(p, a)| p == "systemctl" && a == &["--user", "restart", "xedeek.service"])
        .count()
}

fn parse_cli(line: &str) -> Cli {
    Cli::try_parse_from(line.split_whitespace()).unwrap_or_else(|e| panic!("parse `{line}`: {e}"))
}

#[tokio::test]
async fn self_update_check_and_verified_swap_with_prev_backup() {
    let tag = "v0.20261229.9";
    let asset = format!("xedeek-{tag}-linux-x86_64.tar.gz");
    let new_bin = b"#!/bin/sh\necho xedeek-new-v0.20261229.9\n";
    let old_bin = b"#!/bin/sh\necho xedeek-old-v0.20261229.1\n";
    let (archive, sha) = build_release_tarball(tag, new_bin);
    let sums = format!("{sha}  {asset}\n");
    let health_ok = Arc::new(AtomicBool::new(true));
    let server = spawn_release_mock(tag.to_owned(), archive, sums, Arc::clone(&health_ok)).await;
    let base_url = server.base_url();
    let health_url = format!("{base_url}/health");

    let tmp = tempdir().expect("tempdir");
    let target_exe = tmp.path().join("bin/xedeek");
    fs::create_dir_all(target_exe.parent().unwrap()).expect("mkdir");
    fs::write(&target_exe, old_bin).expect("write old bin");

    let check_url = base_url.clone();
    let check_exe = target_exe.clone();
    let check_rep = tokio::task::spawn_blocking(move || {
        let env = SelfUpdateEnv {
            release_base_url: &check_url,
            current_version: "0.20261229.1",
            target_exe: &check_exe,
            service_active: false,
            health_url: None,
            health_retries: 1,
            health_retry_delay: Duration::ZERO,
        };
        update_self_with(
            &SelfUpdateArgs {
                tag: None,
                check: true,
            },
            &env,
            &RecordingRunner::default(),
        )
    })
    .await
    .unwrap()
    .expect("check update");
    assert_eq!(check_rep.status, SelfUpdateStatus::UpdateAvailable);
    assert_eq!(check_rep.target_tag, tag);
    assert_eq!(fs::read(&target_exe).unwrap(), old_bin);

    let upd_exe = target_exe.clone();
    let (upd_rep, restarts_ok) = tokio::task::spawn_blocking(move || {
        let runner = RecordingRunner::default();
        let env = SelfUpdateEnv {
            release_base_url: &base_url,
            current_version: "0.20261229.1",
            target_exe: &upd_exe,
            service_active: true,
            health_url: Some(&health_url),
            health_retries: 2,
            health_retry_delay: Duration::ZERO,
        };
        let rep = update_self_with(&SelfUpdateArgs::default(), &env, &runner).expect("update");
        (rep, count_restarts(&runner))
    })
    .await
    .unwrap();
    assert_eq!(upd_rep.status, SelfUpdateStatus::Updated);
    assert_eq!(upd_rep.verified_sha256.as_deref(), Some(sha.as_str()));
    assert!(upd_rep.service_restarted);
    assert_eq!(restarts_ok, 1);
    assert_eq!(fs::read(&target_exe).unwrap(), new_bin);
    assert_eq!(fs::read(prev_backup_path(&target_exe)).unwrap(), old_bin);
}

#[tokio::test]
async fn self_update_rejects_checksum_mismatch_and_rolls_back_on_health_failure() {
    let tag = "v0.20261229.9";
    let asset = format!("xedeek-{tag}-linux-x86_64.tar.gz");
    let new_bin = b"#!/bin/sh\necho xedeek-new-v0.20261229.9\n";
    let old_bin = b"#!/bin/sh\necho xedeek-old-v0.20261229.1\n";
    let (archive, sha) = build_release_tarball(tag, new_bin);
    let sums = format!("{sha}  {asset}\n");
    let server = spawn_release_mock(
        tag.to_owned(),
        archive.clone(),
        sums,
        Arc::new(AtomicBool::new(false)),
    )
    .await;
    let base_url = server.base_url();
    let health_url = format!("{base_url}/health");

    let tmp = tempdir().expect("tempdir");
    let target_exe = tmp.path().join("bin/xedeek");
    fs::create_dir_all(target_exe.parent().unwrap()).expect("mkdir");
    fs::write(&target_exe, old_bin).expect("write old bin");

    let rb_exe = target_exe.clone();
    let (rb_err, restarts_rb) = tokio::task::spawn_blocking(move || {
        let rb_runner = RecordingRunner::default();
        let env = SelfUpdateEnv {
            release_base_url: &base_url,
            current_version: "0.20261229.1",
            target_exe: &rb_exe,
            service_active: true,
            health_url: Some(&health_url),
            health_retries: 2,
            health_retry_delay: Duration::ZERO,
        };
        let err = update_self_with(&SelfUpdateArgs::default(), &env, &rb_runner)
            .expect_err("failed health check must trigger rollback");
        (err.to_string(), count_restarts(&rb_runner))
    })
    .await
    .unwrap();
    assert!(rb_err.contains("rolled back"));
    assert_eq!(restarts_rb, 2);
    assert_eq!(fs::read(&target_exe).unwrap(), old_bin);

    let bad_sums = format!("{}  {asset}\n", "0".repeat(64));
    let bad_server = spawn_release_mock(
        tag.to_owned(),
        archive,
        bad_sums,
        Arc::new(AtomicBool::new(true)),
    )
    .await;
    let bad_url = bad_server.base_url();
    let bad_exe = target_exe.clone();
    let bad_err = tokio::task::spawn_blocking(move || {
        let env = SelfUpdateEnv {
            release_base_url: &bad_url,
            current_version: "0.20261229.1",
            target_exe: &bad_exe,
            service_active: false,
            health_url: None,
            health_retries: 1,
            health_retry_delay: Duration::ZERO,
        };
        update_self_with(
            &SelfUpdateArgs::default(),
            &env,
            &RecordingRunner::default(),
        )
        .expect_err("checksum mismatch must fail")
        .to_string()
    })
    .await
    .unwrap();
    assert!(bad_err.contains("SHA-256 mismatch"));
    assert_eq!(fs::read(&target_exe).unwrap(), old_bin);
}

#[test]
fn self_install_and_uninstall_isolated_tempdir() {
    let tmp = tempdir().expect("tempdir");
    let xdg = isolated_xdg(tmp.path());
    let home = tmp.path().join("home");
    let src_exe = tmp.path().join("src/xedeek");
    fs::create_dir_all(src_exe.parent().unwrap()).expect("mkdir src");
    fs::create_dir_all(&home).expect("mkdir home");
    fs::write(&src_exe, b"fake-xedeek-binary").expect("write src");

    let custom_dir = tmp.path().join("custom-bin");
    let runner = RecordingRunner::default();
    let env = SelfInstallEnv {
        current_exe: &src_exe,
        home_dir: &home,
        path_env: Some(OsStr::new("/usr/bin:/bin")),
        shell: Some("/bin/bash"),
        missing_gpu_groups: vec!["render".into(), "video".into()],
    };
    let install_args = SelfInstallArgs {
        dir: Some(custom_dir.clone()),
        with_daemon: true,
        modify_path: true,
    };
    let rep = install_self_with(&install_args, &xdg, &env, &runner).expect("install self");
    assert_eq!(rep.installed_exe, custom_dir.join("xedeek"));
    assert!(rep.installed_exe.is_file());
    assert!(!rep.in_path);
    assert_eq!(rep.modified_rc_file, Some(home.join(".bashrc")));
    assert_eq!(
        rep.gpu_group_guidance.as_deref(),
        Some("sudo usermod -aG render,video $USER")
    );
    let unit_path = rep.daemon_unit_path.expect("daemon unit installed");
    assert!(unit_path.is_file());

    let bashrc = fs::read_to_string(home.join(".bashrc")).expect("read .bashrc");
    assert!(bashrc.contains(&format!("export PATH=\"{}:$PATH\"", custom_dir.display())));

    // Second install is idempotent on .bashrc.
    let rep2 = install_self_with(&install_args, &xdg, &env, &runner).expect("reinstall");
    assert_eq!(rep2.modified_rc_file, None);

    // Write a .prev backup and verify uninstall --purge cleans binary, .prev, unit, and XDG dirs.
    let backup = prev_backup_path(&rep.installed_exe);
    fs::write(&backup, b"prev-binary").expect("write prev");
    fs::create_dir_all(&xdg.cache_dir).expect("mkdir cache");
    fs::create_dir_all(&xdg.state_dir).expect("mkdir state");

    let uninst = uninstall_self_with(
        &SelfUninstallArgs { purge: true },
        &xdg,
        &custom_dir,
        &runner,
    )
    .expect("uninstall self");
    assert_eq!(uninst.removed_exe, Some(custom_dir.join("xedeek")));
    assert_eq!(uninst.removed_backup, Some(backup.clone()));
    assert!(uninst.purged);
    assert!(!custom_dir.join("xedeek").exists());
    assert!(!backup.exists());
    assert!(!unit_path.exists());
    assert!(!xdg.config_dir.exists());
    assert!(!xdg.cache_dir.exists());
    assert!(!xdg.state_dir.exists());
}

#[tokio::test]
async fn cli_completions_and_models_recommend_emit_valid_output() {
    let tmp = tempdir().expect("tempdir");

    let bash = run_cli_ok(tmp.path(), "completions bash", None).await;
    assert_contains_all(&bash, &["xedeek", "complete"]);

    let zsh = run_cli_ok(tmp.path(), "completions zsh", None).await;
    assert_contains_all(&zsh, &["#compdef xedeek", "completions"]);

    let fish = run_cli_ok(tmp.path(), "completions fish", None).await;
    assert_contains_all(&fish, &["complete -c xedeek"]);

    let rec_json = run_cli_json(tmp.path(), "models --recommend --json").await;
    assert!(rec_json["hardware"]["host_ram_gib"].is_number());
    assert!(rec_json["recommendations"].is_array());
}

#[test]
fn cli_parses_self_completions_run_and_models_recommend() {
    assert!(matches!(
        parse_cli("xedeek self install --dir /tmp/bin --with-daemon --modify-path").command,
        Command::SelfManage {
            action: SelfAction::Install(SelfInstallArgs {
                dir: Some(_),
                with_daemon: true,
                modify_path: true,
            })
        }
    ));
    assert!(matches!(
        parse_cli("xedeek self update --tag v0.20261229.8 --check").command,
        Command::SelfManage {
            action: SelfAction::Update(SelfUpdateArgs {
                tag: Some(_),
                check: true,
            })
        }
    ));
    assert!(matches!(
        parse_cli("xedeek self uninstall --purge").command,
        Command::SelfManage {
            action: SelfAction::Uninstall(SelfUninstallArgs { purge: true })
        }
    ));
    assert!(matches!(
        parse_cli("xedeek completions zsh").command,
        Command::Completions(CompletionsArgs {
            shell: CompletionShell::Zsh
        })
    ));
    assert!(matches!(
        parse_cli("xedeek ls --recommend").command,
        Command::Ls(LsArgs { recommend: true })
    ));
    assert_eq!(
        parse_cli("xedeek run qwen4-35b").command,
        Command::Run(RunArgs {
            model: "qwen4-35b".into(),
            prompt: None,
        })
    );
    assert!(Cli::try_parse_from(["xedeek", "run"]).is_err());

    let mut reg = ModelRegistry::new();
    reg.insert("qwen4-35b-a3b", ModelSpec::new("qwen4-35b-a3b"))
        .expect("insert");
    assert_eq!(
        resolve_run_model("qwen4-35b", &reg).expect("sibling reuse"),
        RunModelTarget::Registered("qwen4-35b-a3b".into())
    );
    assert_eq!(
        resolve_run_model("gpt-oss-20b", &reg).expect("curated pull"),
        RunModelTarget::Pull {
            repo_id: "openai/gpt-oss-20b".into(),
            alias: Some("gpt-oss-20b".into()),
        }
    );
    assert_eq!(
        resolve_run_model("Intel/Qwen3-8B-int4-AutoRound", &reg).expect("raw hf pull"),
        RunModelTarget::Pull {
            repo_id: "Intel/Qwen3-8B-int4-AutoRound".into(),
            alias: None,
        }
    );
    assert!(resolve_run_model("unknown-alias", &reg).is_err());

    // Synthetic recommendation verification across hardware profiles.
    let rep_16g = recommend_models(&HardwareCapacity::from_gib(16, 64, None), &reg);
    let rep_8g = recommend_models(&HardwareCapacity::from_gib(8, 32, None), &reg);
    assert!(rep_16g.recommendations.len() > rep_8g.recommendations.len());
    assert_eq!(
        resolve_curated_alias("glm-4.7-flash").map(|m| m.hf_repo),
        Some("Intel/GLM-4.7-Flash-int4-AutoRound")
    );
}

#[tokio::test]
async fn xedeek_run_reuses_running_daemon_without_doctor_tune_profile() {
    let tmp = tempdir().expect("tempdir");
    let xdg = isolated_xdg(tmp.path());
    let mut reg = ModelRegistry::new();
    reg.insert("qwen4-35b-a3b", ModelSpec::new("qwen4-35b-a3b"))
        .expect("insert");
    reg.save(xdg.models_registry_path()).expect("save registry");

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
    .expect("start mock supervisor");
    DaemonConfig {
        host: "127.0.0.1".into(),
        port: handle.addr.port(),
        ..DaemonConfig::default()
    }
    .save(xdg.daemon_config_path())
    .expect("save daemon.json");

    // Verify `hardware_profile.json` and `calibration.json` are absent yet `xedeek run` succeeds.
    assert!(!xdg.hardware_profile_path().exists());
    assert!(!xdg.calibration_path().exists());

    let out = run_cli_ok(tmp.path(), "run qwen4-35b hello", None).await;
    assert_ne!(out.trim(), "");

    handle.shutdown();
    handle.wait().await.expect("daemon shutdown");
}
