//! Rust-side single-source-of-truth parity gate verifying `schemas/{daemon,models}.schema.json`
//! and `examples/{daemon,models}.json.example` against `schemars::schema_for!` on
//! `xedeek_server::DaemonConfig` and `xedeek_core::ModelRegistry`.

use std::fs;
use std::path::{Path, PathBuf};

use serde_json::Value;
use xedeek_core::ModelRegistry;
use xedeek_server::DaemonConfig;

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .and_then(Path::parent)
        .expect("xedeek-cli resides under crates/xedeek-cli")
        .to_path_buf()
}

#[test]
fn legacy_v1_schema_and_example_files_are_absent() {
    let root = repo_root();
    assert!(
        !root.join("xedeek.schema.json").exists(),
        "legacy v1 xedeek.schema.json must not exist"
    );
    assert!(
        !root.join("xedeek.json.example").exists(),
        "legacy v1 xedeek.json.example must not exist"
    );
}

#[test]
fn daemon_schema_and_example_match_schemars_single_source_of_truth() {
    let root = repo_root();
    let example_path = root.join("examples/daemon.json.example");
    let schema_path = root.join("schemas/daemon.schema.json");

    // 1. Example file must load & validate cleanly through DaemonConfig::load.
    let loaded = DaemonConfig::load(&example_path)
        .expect("examples/daemon.json.example must parse and validate via DaemonConfig::load");
    assert_eq!(loaded.host, "127.0.0.1");
    assert_eq!(loaded.port, 8080);

    // 2. Checked-in schemas/daemon.schema.json must match schemars::schema_for!(DaemonConfig) exactly.
    let expected = serde_json::to_value(schemars::schema_for!(DaemonConfig))
        .expect("serialize schemars DaemonConfig schema");
    let checked_in: Value =
        serde_json::from_str(&fs::read_to_string(&schema_path).expect("read daemon.schema.json"))
            .expect("parse daemon.schema.json");
    assert_eq!(
        checked_in, expected,
        "schemas/daemon.schema.json drifted from schemars::schema_for!(DaemonConfig)"
    );
}

#[test]
fn models_schema_and_example_match_schemars_single_source_of_truth() {
    let root = repo_root();
    let daemon_example_path = root.join("examples/daemon.json.example");
    let models_example_path = root.join("examples/models.json.example");
    let schema_path = root.join("schemas/models.schema.json");

    // 1. Example file must load & validate cleanly through ModelRegistry::load.
    let reg = ModelRegistry::load(&models_example_path)
        .expect("examples/models.json.example must parse and validate via ModelRegistry::load");
    assert!(
        !reg.is_empty(),
        "examples/models.json.example must declare at least one model"
    );
    assert!(reg.contains("qwen4-35b-a3b"));

    // 2. Cross-check daemon.json.example default_model exists in models.json.example.
    let daemon_cfg = DaemonConfig::load(&daemon_example_path)
        .expect("examples/daemon.json.example must parse and validate");
    let default_model = daemon_cfg
        .default_model
        .as_deref()
        .expect("examples/daemon.json.example declares a default_model");
    assert!(
        reg.contains(default_model),
        "examples/daemon.json.example default_model '{default_model}' missing from examples/models.json.example"
    );

    // 3. Checked-in schemas/models.schema.json must match schemars::schema_for!(ModelRegistry) exactly.
    let expected = serde_json::to_value(schemars::schema_for!(ModelRegistry))
        .expect("serialize schemars ModelRegistry schema");
    let checked_in: Value =
        serde_json::from_str(&fs::read_to_string(&schema_path).expect("read models.schema.json"))
            .expect("parse models.schema.json");
    assert_eq!(
        checked_in, expected,
        "schemas/models.schema.json drifted from schemars::schema_for!(ModelRegistry)"
    );
}
