//! Shared isolated XDG, subprocess, JSON, and memory-probe helpers for `xedeek-cli` tests.
#![allow(
    dead_code,
    reason = "shared across xedeek-cli integration test binaries"
)]

pub mod http;

use std::collections::BTreeMap;
use std::ffi::OsString;
use std::fs;
use std::io::Write as _;
use std::path::Path;
use std::process::{Command as StdCommand, Output, Stdio};

use serde_json::Value;
use xedeek_cli::ProcMemorySample;
use xedeek_core::XdgPaths;

pub fn isolated_xdg(root: &Path) -> XdgPaths {
    let vars = BTreeMap::from([
        ("HOME", root.join("home")),
        ("XDG_CONFIG_HOME", root.join("config")),
        ("XDG_STATE_HOME", root.join("state")),
        ("XDG_CACHE_HOME", root.join("cache")),
        ("XDG_DATA_HOME", root.join("data")),
        ("XDG_RUNTIME_DIR", root.join("run")),
    ]);
    XdgPaths::resolve_with(
        |k| vars.get(k).map(|p| OsString::from(p.as_os_str())),
        Some(1000),
    )
}

pub fn isolated_cmd(root: &Path) -> StdCommand {
    let mut cmd = StdCommand::new(env!("CARGO_BIN_EXE_xedeek"));
    cmd.env_clear()
        .env("HOME", root.join("home"))
        .env("XDG_CONFIG_HOME", root.join("config"))
        .env("XDG_STATE_HOME", root.join("state"))
        .env("XDG_CACHE_HOME", root.join("cache"))
        .env("XDG_DATA_HOME", root.join("data"))
        .env("XDG_RUNTIME_DIR", root.join("run"))
        .env("TMPDIR", root.join("tmp"));
    fs::create_dir_all(root.join("tmp")).expect("create tmpdir");
    cmd
}

pub async fn run_cli(root: &Path, args: &str, stdin_bytes: Option<&[u8]>) -> Output {
    let root = root.to_path_buf();
    let argv: Vec<String> = args.split_whitespace().map(str::to_owned).collect();
    let stdin_owned = stdin_bytes.map(<[u8]>::to_vec);
    tokio::task::spawn_blocking(move || {
        let mut cmd = isolated_cmd(&root);
        cmd.args(&argv);
        if let Some(bytes) = stdin_owned {
            let mut child = cmd
                .stdin(Stdio::piped())
                .stdout(Stdio::piped())
                .stderr(Stdio::piped())
                .spawn()
                .expect("spawn xedeek CLI");
            child
                .stdin
                .take()
                .unwrap()
                .write_all(&bytes)
                .expect("write stdin");
            child.wait_with_output().expect("wait xedeek CLI")
        } else {
            cmd.output().expect("execute xedeek CLI")
        }
    })
    .await
    .expect("join cli")
}

pub async fn run_cli_ok(root: &Path, args: &str, stdin_bytes: Option<&[u8]>) -> String {
    let out = run_cli(root, args, stdin_bytes).await;
    assert!(
        out.status.success(),
        "xedeek {args} failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout).expect("utf8 stdout")
}

pub async fn run_cli_json(root: &Path, args: &str) -> Value {
    serde_json::from_str(&run_cli_ok(root, args, None).await).expect("parse JSON stdout")
}

pub async fn run_xedeek(args: &str, json_out: Option<&Path>) -> Output {
    let argv: Vec<String> = args.split_whitespace().map(str::to_owned).collect();
    let json_out = json_out.map(Path::to_path_buf);
    tokio::task::spawn_blocking(move || {
        let mut cmd = StdCommand::new(env!("CARGO_BIN_EXE_xedeek"));
        cmd.args(&argv).env_clear();
        if let Some(p) = json_out {
            cmd.arg("--json-out").arg(p);
        }
        cmd.output().expect("spawn xedeek")
    })
    .await
    .expect("join xedeek")
}

pub async fn run_xedeek_ok(args: &str, json_out: Option<&Path>) -> String {
    let out = run_xedeek(args, json_out).await;
    assert!(
        out.status.success(),
        "xedeek {args} failed: {}",
        String::from_utf8_lossy(&out.stderr)
    );
    String::from_utf8(out.stdout).expect("utf8 stdout")
}

pub fn read_json(path: &Path) -> Value {
    serde_json::from_str(&fs::read_to_string(path).expect("read json")).expect("parse json")
}

pub fn mem_sample(vram_gib: u64, gtt_gib: u64, rss_gib: u64) -> ProcMemorySample {
    let gib = 1024 * 1024 * 1024u64;
    let drm = (vram_gib + gtt_gib) * gib;
    ProcMemorySample {
        drm_resident_bytes: drm,
        drm_vram_resident_bytes: vram_gib * gib,
        drm_gtt_resident_bytes: gtt_gib * gib,
        drm_system_resident_bytes: 0,
        rss_bytes: rss_gib * gib,
        total_bytes: drm + rss_gib * gib,
    }
}

pub fn assert_contains_all(haystack: &str, needles: &[&str]) {
    for &n in needles {
        assert!(haystack.contains(n), "missing `{n}` in:\n{haystack}");
    }
}

pub fn assert_json_subset(actual: &Value, expected: &Value) {
    match (actual, expected) {
        (Value::Object(act), Value::Object(exp)) => {
            for (k, v) in exp {
                let got = act
                    .get(k)
                    .unwrap_or_else(|| panic!("missing `{k}` in {actual}"));
                assert_json_subset(got, v);
            }
        }
        (Value::Array(act), Value::Array(exp)) => {
            assert!(
                act.len() >= exp.len(),
                "array len {} < {}",
                act.len(),
                exp.len()
            );
            for (a, e) in act.iter().zip(exp) {
                assert_json_subset(a, e);
            }
        }
        _ => assert_eq!(actual, expected),
    }
}
