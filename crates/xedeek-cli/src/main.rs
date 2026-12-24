//! Binary entrypoint for `xedeek` (Ollama-like daemon supervisor and CLI).

#![forbid(unsafe_code)]
#![cfg_attr(not(test), warn(clippy::unwrap_used))]
#![warn(
    missing_docs,
    clippy::too_many_lines,
    clippy::too_many_arguments,
    clippy::struct_excessive_bools,
    clippy::fn_params_excessive_bools
)]

use anyhow::{Context, Result};
use clap::Parser;
use tracing_subscriber::EnvFilter;
#[cfg(feature = "tui")]
use xedeek_cli::tui;
use xedeek_cli::{
    commands, daemon, install_daemon_with, journalctl_logs, runner, systemctl_action,
    uninstall_daemon_with, Cli, Command, DaemonAction, OsCommandRunner,
};
use xedeek_core::XdgPaths;

fn init_tracing() {
    let filter = EnvFilter::try_from_default_env()
        .unwrap_or_else(|_| EnvFilter::new("xedeek_cli=info,xedeek_server=info,warn"));
    let _ = tracing_subscriber::fmt()
        .with_env_filter(filter)
        .with_target(false)
        .try_init();
}

#[expect(clippy::print_stdout, reason = "CLI install/uninstall summary output")]
async fn run() -> Result<()> {
    let cli = Cli::parse();
    if !matches!(cli.command, Command::Tui(_)) {
        init_tracing();
    }
    let xdg = XdgPaths::from_env();

    match cli.command {
        Command::Status => commands::cmd_status(cli.json, &xdg).await?,
        Command::Ls => commands::cmd_ls(cli.json, &xdg).await?,
        Command::Pull(args) => {
            #[cfg(feature = "hub")]
            {
                let json = cli.json;
                tokio::task::spawn_blocking(move || commands::cmd_pull(&args, json, &xdg))
                    .await
                    .context("pull task panicked")??;
            }
            #[cfg(not(feature = "hub"))]
            {
                let _ = args;
                anyhow::bail!("xedeek was built without the 'hub' feature");
            }
        }
        Command::Use(args) => commands::cmd_use(&args, &xdg).await?,
        Command::Unload(args) => commands::cmd_unload(&args, &xdg).await?,
        Command::Chat(args) => commands::cmd_chat(&args, &xdg).await?,
        Command::Tui(args) => {
            #[cfg(feature = "tui")]
            tui::run_tui(&args, &xdg).await?;
            #[cfg(not(feature = "tui"))]
            {
                let _ = args;
                anyhow::bail!("xedeek was built without the 'tui' feature");
            }
        }
        Command::Doctor(args) => commands::cmd_doctor(&args, cli.json, &xdg).await?,
        Command::Bench(args) => commands::cmd_bench(&args, cli.json, &xdg).await?,
        Command::Qualify(args) => commands::cmd_qualify(&args, cli.json).await?,
        Command::Daemon { action } => match action {
            DaemonAction::Install(args) => {
                let exe = std::env::current_exe()
                    .context("failed to determine current xedeek executable path")?;
                let report = install_daemon_with(&args, &xdg, &exe, None, &OsCommandRunner)?;
                println!(
                    "Installed systemd user unit: {}",
                    report.unit_path.display()
                );
                println!("ExecStart: {} daemon run", report.exe_path.display());
                for pack in &report.installed_kernel_packs {
                    println!("Installed kernel pack: {}", pack.display());
                }
                if !report.has_kernel_pack {
                    eprintln!(
                        "Warning: no xedeek_*.zebin_pack found next to the binary or in {}/kernels/.",
                        xdg.data_dir.display()
                    );
                    eprintln!(
                        "  Download xedeek_acm_g10.zebin_pack (Arc A770) or xedeek_bmg_g21.zebin_pack (Arc B580) from https://github.com/fdkevin0/XeDeek/releases into {}/kernels/, or build via `./scripts/build_zebin_pack.sh`.",
                        xdg.data_dir.display()
                    );
                }
                if report.created_daemon_config {
                    println!("Initialized {}", xdg.daemon_config_path().display());
                }
                if report.created_models_registry {
                    println!("Initialized {}", xdg.models_registry_path().display());
                }
            }
            DaemonAction::Uninstall(args) => {
                uninstall_daemon_with(&args, &xdg, &OsCommandRunner)?;
                println!("Uninstalled xedeek.service");
            }
            DaemonAction::Start => systemctl_action("start", &OsCommandRunner)?,
            DaemonAction::Stop => systemctl_action("stop", &OsCommandRunner)?,
            DaemonAction::Restart => systemctl_action("restart", &OsCommandRunner)?,
            DaemonAction::Logs(args) => journalctl_logs(&args, &OsCommandRunner)?,
            DaemonAction::Run(args) => daemon::run_daemon_foreground(&args).await?,
        },
        Command::Runner(args) => runner::run_runner_subprocess(&args).await?,
    }
    Ok(())
}

#[tokio::main]
async fn main() -> Result<()> {
    run().await
}
