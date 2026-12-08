//! Shared isolated subprocess helper for `xedeek-cli` integration tests.

use std::fs;
use std::path::Path;
use std::process::Command as StdCommand;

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
