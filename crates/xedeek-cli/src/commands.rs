//! User-facing CLI command handlers (`status`, `ls`, `use`, `unload`, `chat`, `doctor`, `bench`, `qualify`).

use std::fs::{self, OpenOptions};
use std::io::{self, BufRead, IsTerminal, Read, Write};
use std::path::Path;
use std::process::{Command as StdCommand, Stdio};
use std::time::{Duration, Instant};

use anyhow::{bail, Context, Result};
use serde::Serialize;
use serde_json::json;
use xedeek_core::{ModelRegistry, ModelSpec};
use xedeek_model_io::safetensors::validate_safe_rel_path;
use xedeek_model_io::{
    discover_cached_hf_model, has_available_draft, inspect_model_path, DEFAULT_HF_REVISION,
};
use xedeek_runtime::telemetry::DaemonStateKind;
use xedeek_server::DaemonConfig;
use xedeek_server::{DaemonStatusResponse, LoadRequest, UnloadRequest};
use xedeek_sys::XdgPaths;

use crate::bench::{
    collect_bench_provenance, format_bench_markdown, format_bench_serve_markdown,
    format_bench_serve_table, format_bench_table, format_op_profile_summary, run_bench,
    run_bench_serve, BenchConfig, BenchOutputFormat, BenchServeConfig,
};
use crate::catalog::{
    find_registered_for_curated, format_recommendations, probe_hardware_capacity, recommend_models,
    resolve_curated_alias,
};
use crate::cli::{
    apply_cli_gpu_device, parse_duration_secs, BenchArgs, BenchServeArgs, BenchSubcommand,
    ChatArgs, CompletionsArgs, DoctorArgs, LsArgs, QualifyArgs, RunArgs, SelfAction, UnloadArgs,
    UseArgs,
};
use crate::client::{send_chat_messages, ChatOutcome, DaemonControlClient, HttpDaemonClient};
use crate::daemon::systemd::{
    query_systemd_active_state, systemctl_action, systemd_unit_path, OsCommandRunner,
};
use crate::doctor::{format_doctor_report, run_doctor};
use crate::engine::{apply_spec_override, is_supported_model_path, DefaultEngineBuilder};
#[cfg(feature = "hub")]
pub use crate::pull::cmd_pull;
use crate::qualify::{
    format_qualify_summary, run_qualify, MemoryGatePolicy, PromptPanel, QualifyConfig, ResponseMode,
};
use crate::self_manage::{
    daemon_health_url, detect_missing_gpu_groups, format_self_install_report,
    format_self_uninstall_report, format_self_update_report, install_self_with,
    is_systemd_service_active, uninstall_self_with, update_self_with, write_completions,
    SelfInstallEnv, SelfUpdateEnv, GITHUB_REPO_URL,
};

#[derive(Debug, Serialize)]
struct ModelListRow {
    id: String,
    active: bool,
    model_path: String,
    size_gib: Option<f64>,
    arch: String,
    max_ctx: Option<usize>,
}

#[derive(Debug, Serialize)]
#[serde(untagged)]
enum StatusJsonOutput {
    Running {
        daemon_running: bool,
        #[serde(flatten)]
        status: DaemonStatusResponse,
    },
    Stopped {
        daemon_running: bool,
        state: &'static str,
        socket_path: String,
        #[serde(skip_serializing_if = "Option::is_none")]
        systemd_state: Option<String>,
        configured_endpoint: String,
        models_count: usize,
    },
}

struct CliContext<'a>(&'a XdgPaths);

impl CliContext<'_> {
    fn daemon_config(&self) -> Result<DaemonConfig> {
        let path = self.0.daemon_config_path();
        DaemonConfig::load_or_default(&path)
            .with_context(|| format!("failed to load {}", path.display()))
    }

    fn registry(&self) -> Result<ModelRegistry> {
        let path = self.0.models_registry_path();
        ModelRegistry::load_or_empty(&path)
            .with_context(|| format!("failed to load {}", path.display()))
    }

    fn control_client(&self) -> DaemonControlClient {
        let socket_path = DaemonConfig::load_or_default(self.0.daemon_config_path()).map_or_else(
            |_| self.0.daemon_socket_path(),
            |cfg| cfg.effective_socket_path(self.0),
        );
        DaemonControlClient::new(socket_path)
    }

    async fn ensure_gpu_idle(&self, action: &str) -> Result<()> {
        if let Ok(status) = self.control_client().status().await {
            if status.lifecycle.state != DaemonStateKind::Unloaded {
                let active = status
                    .lifecycle
                    .active_model
                    .as_deref()
                    .or(status.lifecycle.target_model.as_deref())
                    .unwrap_or("<unknown>");
                bail!(
                    "cannot run `{action}` while daemon has model '{active}' in state `{}` on GPU; run `xedeek unload` first",
                    status.lifecycle.state
                );
            }
        }
        Ok(())
    }
}

#[expect(
    clippy::print_stdout,
    reason = "CLI command writes JSON report to stdout"
)]
fn print_json<T: Serialize>(value: &T) -> Result<()> {
    println!("{}", serde_json::to_string_pretty(value)?);
    Ok(())
}

#[expect(
    clippy::print_stdout,
    reason = "CLI command writes report output to stdout"
)]
fn emit_json_or_text<T: Serialize>(report: &T, json: bool, fmt: fn(&T) -> String) -> Result<()> {
    if json {
        print_json(report)?;
    } else {
        print!("{}", fmt(report));
    }
    Ok(())
}

fn emit_bench_report<T: Serialize>(
    report: &T,
    format: BenchOutputFormat,
    format_md: fn(&T) -> String,
    format_tbl: fn(&T) -> String,
) -> Result<()> {
    match format {
        BenchOutputFormat::Json => print_json(report),
        BenchOutputFormat::Markdown => emit_json_or_text(report, false, format_md),
        BenchOutputFormat::Table => emit_json_or_text(report, false, format_tbl),
    }
}

fn format_vram(used_bytes: u64, cap_bytes: u64) -> String {
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    match (used_bytes, cap_bytes) {
        (0, 0) => "-".to_owned(),
        (u, 0) => format!("{:.2} GiB", u as f64 / GIB),
        (u, c) => format!("{:.2}/{:.2} GiB", u as f64 / GIB, c as f64 / GIB),
    }
}

fn build_model_row(id: String, active: bool, spec: &ModelSpec, models_dir: &Path) -> ModelListRow {
    let resolved = spec.resolve_paths(models_dir);
    let (size_gib, arch) = inspect_model_path(&resolved.model).map_or_else(
        |_| (None, "-".to_owned()),
        |m| {
            let gib = (m.total_safetensors_bytes > 0)
                .then_some(m.total_safetensors_bytes as f64 / (1024.0 * 1024.0 * 1024.0));
            (
                gib,
                format!("{} ({}L)", m.family.as_str(), m.config.num_hidden_layers),
            )
        },
    );
    ModelListRow {
        id,
        active,
        model_path: resolved.model.display().to_string(),
        size_gib,
        arch,
        max_ctx: resolved.max_ctx,
    }
}

/// Executes `xedeek status` (alias `ps`).
#[expect(
    clippy::print_stdout,
    reason = "CLI command writes unified status to stdout"
)]
pub async fn cmd_status(json: bool, xdg: &XdgPaths) -> Result<()> {
    let ctx = CliContext(xdg);
    let daemon_cfg = ctx.daemon_config()?;
    let socket_path = daemon_cfg.effective_socket_path(xdg);
    let client = DaemonControlClient::new(socket_path.clone());

    if let Ok(status) = client.status().await {
        if json {
            return print_json(&StatusJsonOutput::Running {
                daemon_running: true,
                status,
            });
        }
        let lc = &status.lifecycle;
        let model = lc
            .active_model
            .as_deref()
            .or(lc.target_model.as_deref())
            .unwrap_or("-");
        let pid = lc
            .runner_pid
            .map_or_else(|| "-".to_owned(), |p| p.to_string());
        let gpu = if lc.gpu_idle {
            "idle (gt-c0)"
        } else {
            "active"
        };
        let vram = format_vram(status.vram_used_bytes, status.vram_cap_bytes);
        let spec = match (lc.active_model.is_some(), status.spec_enabled) {
            (false, _) => "-",
            (true, true) => "on",
            (true, false) => "off",
        };
        let max_ctx = if status.max_ctx > 0 {
            status.max_ctx.to_string()
        } else {
            "-".to_owned()
        };
        let weights = if status.weight_precision.is_empty() {
            "-"
        } else {
            status.weight_precision.as_str()
        };
        let kv = if status.kv_precision.is_empty() {
            "-"
        } else {
            status.kv_precision.as_str()
        };
        let ttl = lc
            .keep_alive_remaining_s
            .map_or_else(|| "forever".to_owned(), |s| format!("{s}s"));
        println!(
            "Daemon   : running (http://{}:{})\nModel    : {model} (state={}, pid={pid})\nGPU      : {gpu} | VRAM={vram} | SPEC={spec}\nWeights  : {weights} | KV={kv}\nRuntime  : slots={}/{} | max_ctx={max_ctx} | ttl={ttl}",
            status.host, status.port, lc.state.as_str(), status.available_slots, status.max_batch_size
        );
        if let Some(ref err) = lc.last_error {
            println!("Error    : {err}");
        }
        Ok(())
    } else {
        let systemd_state = query_systemd_active_state();
        let models_count = ctx.registry()?.len();
        let configured_endpoint = daemon_cfg.endpoint_url();
        if json {
            return print_json(&StatusJsonOutput::Stopped {
                daemon_running: false,
                state: "stopped",
                socket_path: socket_path.display().to_string(),
                systemd_state,
                configured_endpoint,
                models_count,
            });
        }
        let svc = systemd_state.as_deref().unwrap_or("unavailable");
        println!(
            "Daemon   : stopped (systemd={svc})\nSocket   : {} (not listening)\nEndpoint : {configured_endpoint} (configured)\nModels   : {models_count} registered in {}\nHint     : start with `xedeek daemon start`",
            socket_path.display(),
            xdg.models_registry_path().display()
        );
        Ok(())
    }
}

/// Executes `xedeek ls [--recommend]` (alias `models`).
#[expect(
    clippy::print_stdout,
    reason = "CLI command writes model list or recommendations to stdout"
)]
pub async fn cmd_ls(args: &LsArgs, json: bool, xdg: &XdgPaths) -> Result<()> {
    let ctx = CliContext(xdg);
    if args.recommend {
        let hw = probe_hardware_capacity(xdg);
        let reg = ctx.registry()?;
        let report = recommend_models(&hw, &reg);
        return emit_json_or_text(&report, json, format_recommendations);
    }
    let daemon_cfg = ctx.daemon_config()?;
    let models_dir = daemon_cfg.effective_models_dir(xdg);
    let client = DaemonControlClient::new(daemon_cfg.effective_socket_path(xdg));

    let rows: Vec<ModelListRow> = if let Ok(resp) = client.models().await {
        resp.models
            .into_iter()
            .map(|e| build_model_row(e.id, e.active, &e.spec, &models_dir))
            .collect()
    } else {
        ctx.registry()?
            .iter()
            .map(|(id, spec)| build_model_row(id.to_owned(), false, spec, &models_dir))
            .collect()
    };

    if json {
        return print_json(&rows);
    }
    if rows.is_empty() {
        println!(
            "No models registered in {}",
            xdg.models_registry_path().display()
        );
        return Ok(());
    }
    println!(
        "{:<24} {:<8} {:<20} {:<10} {:<10}",
        "NAME", "ACTIVE", "ARCH", "SIZE", "MAX_CTX"
    );
    for row in rows {
        let size = row
            .size_gib
            .map_or_else(|| "-".to_owned(), |g| format!("{g:.1} GiB"));
        let ctx_s = row
            .max_ctx
            .map_or_else(|| "default".to_owned(), |c| c.to_string());
        println!(
            "{:<24} {:<8} {:<20} {:<10} {:<10}",
            row.id,
            if row.active { "*" } else { "-" },
            row.arch,
            size,
            ctx_s
        );
    }
    Ok(())
}

fn persist_use_overrides(
    xdg: &XdgPaths,
    model_id: &str,
    args: &UseArgs,
    keep_alive_secs: Option<u64>,
) -> Result<()> {
    let ctx = CliContext(xdg);
    let models_path = xdg.models_registry_path();
    let mut reg = ctx.registry()?;
    let Some(mut spec) = reg.get(model_id).cloned() else {
        bail!(
            "cannot --save: model '{model_id}' not found in {}",
            models_path.display()
        );
    };
    if args.spec {
        let resolved = spec.resolve_paths(&ctx.daemon_config()?.effective_models_dir(xdg));
        if !has_available_draft(&resolved.model, resolved.draft_model.as_deref()) {
            bail!("speculative decoding requested for '{model_id}', but no `draft_model` or embedded MTP weights are present");
        }
    }
    spec.spec_enabled = args.spec_enabled_override().or(spec.spec_enabled);
    spec.max_ctx = args.max_ctx.or(spec.max_ctx);
    spec.max_batch_size = args.max_batch_size.map(usize::from).or(spec.max_batch_size);
    spec.zero_host_kv = args.zero_host_kv_override().or(spec.zero_host_kv);
    spec.dc_box = args.dc_box.merge_into(spec.dc_box);

    reg.insert(model_id, spec)
        .with_context(|| format!("invalid model spec update for '{model_id}'"))?;
    reg.save(&models_path)
        .with_context(|| format!("failed to save {}", models_path.display()))?;
    if let Some(ka) = keep_alive_secs {
        let p = xdg.daemon_config_path();
        DaemonConfig::save_keep_alive_secs(&p, ka)
            .with_context(|| format!("failed to update {}", p.display()))?;
    }
    Ok(())
}

/// Executes `xedeek use [model] ...` (aliases `load`, `switch`).
#[expect(
    clippy::print_stdout,
    reason = "CLI command streams load progress to stdout"
)]
pub async fn cmd_use(args: &UseArgs, xdg: &XdgPaths) -> Result<()> {
    if args.max_ctx == Some(0) {
        bail!("--max-ctx must be >= 1");
    }
    let dc_box = args.dc_box.override_config()?;
    let keep_alive_secs = args
        .keep_alive
        .as_deref()
        .map(parse_duration_secs)
        .transpose()?;
    let client = CliContext(xdg).control_client();
    let model_id = match args.model {
        Some(ref model) => model.clone(),
        None => client
            .status()
            .await?
            .lifecycle
            .active_model
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "no active model loaded; specify a model name, e.g. 'xedeek use qwen4-35b-a3b'"
                )
            })?,
    };
    if args.save {
        persist_use_overrides(xdg, &model_id, args, keep_alive_secs)?;
        client
            .reload_config()
            .await
            .context("failed to reload daemon config after --save")?;
    }
    let req = LoadRequest {
        model_id,
        force: args.force,
        drain_timeout_secs: None,
        spec_enabled: args.spec_enabled_override(),
        max_ctx: args.max_ctx,
        max_batch_size: args.max_batch_size.map(usize::from),
        keep_alive_secs,
        zero_host_kv: args.zero_host_kv_override(),
        dc_box,
    };
    client
        .load_stream(&req, |ev| {
            let msg = ev.message.as_deref().unwrap_or("");
            match ev.load_ms {
                Some(ms) => println!("[{}] {msg} ({ms:.0} ms)", ev.stage),
                None => println!("[{}] {msg}", ev.stage),
            }
        })
        .await?;
    Ok(())
}

/// Executes `xedeek unload [--force]` (alias `stop`).
#[expect(
    clippy::print_stdout,
    reason = "CLI command writes unload status to stdout"
)]
pub async fn cmd_unload(args: &UnloadArgs, xdg: &XdgPaths) -> Result<()> {
    let resp = CliContext(xdg)
        .control_client()
        .unload(&UnloadRequest {
            force: args.force,
            drain_timeout_secs: None,
        })
        .await?;
    println!("Status: {} (state={})", resp.status, resp.lifecycle.state);
    Ok(())
}

/// Resolution outcome for `xedeek run <model>` against `models.json` and the curated catalog.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RunModelTarget {
    /// Model is already registered in `models.json` under this ID.
    Registered(String),
    /// Model is not yet installed locally and should be auto-pulled from HuggingFace.
    Pull {
        /// HuggingFace `<org>/<repo>[:<quant>]` to pull.
        repo_id: String,
        /// Optional logical alias to register under (curated short alias when matched).
        alias: Option<String>,
    },
}

/// Resolves `<model>` for `xedeek run`: checks registered models first, then curated short
/// aliases (reusing any already-registered sibling alias), then raw `<org>/<repo>` identifiers.
pub fn resolve_run_model(raw: &str, registry: &ModelRegistry) -> Result<RunModelTarget> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        bail!("model argument must not be empty");
    }
    if registry.get(trimmed).is_some() {
        return Ok(RunModelTarget::Registered(trimmed.to_owned()));
    }
    if let Some(entry) = resolve_curated_alias(trimmed) {
        if let Some(existing) = find_registered_for_curated(entry, registry) {
            return Ok(RunModelTarget::Registered(existing.to_owned()));
        }
        return Ok(RunModelTarget::Pull {
            repo_id: entry.hf_repo.to_owned(),
            alias: Some(entry.alias.to_owned()),
        });
    }
    if trimmed.contains('/') && !trimmed.contains("://") {
        return Ok(RunModelTarget::Pull {
            repo_id: trimmed.to_owned(),
            alias: None,
        });
    }
    bail!(
        "unknown model '{trimmed}': pass a registered model, a curated alias (e.g. `qwen4-35b`, `gpt-oss-20b`, `glm-4.7-flash`, `nemochonk-nano`), or `<org>/<repo>`. Run `xedeek models --recommend` to see recommended models."
    )
}

async fn poll_daemon_ready(
    client: &DaemonControlClient,
    mut child: Option<std::process::Child>,
    log_path: Option<&Path>,
    deadline: Duration,
) -> Result<DaemonStatusResponse> {
    let started = Instant::now();
    while started.elapsed() < deadline {
        if let Ok(status) = client.status().await {
            return Ok(status);
        }
        if let Some(ref mut proc) = child {
            if let Some(exit) = proc.try_wait().context("failed to poll spawned daemon")? {
                let hint = log_path.map_or_default(|p| format!(" (see {})", p.display()));
                bail!("xedeek daemon exited prematurely with status {exit}{hint}");
            }
        }
        tokio::time::sleep(Duration::from_millis(100)).await;
    }
    bail!("timed out waiting for XeDeek daemon to start")
}

async fn ensure_daemon_running(
    xdg: &XdgPaths,
    client: &DaemonControlClient,
) -> Result<DaemonStatusResponse> {
    if let Ok(status) = client.status().await {
        return Ok(status);
    }

    eprintln!("Starting XeDeek daemon...");
    if systemd_unit_path(xdg).exists() && systemctl_action("start", &OsCommandRunner).is_ok() {
        if let Ok(status) = poll_daemon_ready(client, None, None, Duration::from_secs(15)).await {
            return Ok(status);
        }
    }

    let exe = std::env::current_exe().context("failed to locate current xedeek executable")?;
    let log_path = xdg.state_dir.join("daemon.log");
    if let Some(parent) = log_path.parent() {
        fs::create_dir_all(parent)
            .with_context(|| format!("failed to create {}", parent.display()))?;
    }
    let log_file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&log_path)
        .with_context(|| format!("failed to open daemon log {}", log_path.display()))?;
    let err_file = log_file
        .try_clone()
        .context("failed to clone daemon log file descriptor")?;

    let child = StdCommand::new(&exe)
        .args(["daemon", "run"])
        .stdin(Stdio::null())
        .stdout(Stdio::from(log_file))
        .stderr(Stdio::from(err_file))
        .spawn()
        .with_context(|| format!("failed to spawn `{} daemon run`", exe.display()))?;

    poll_daemon_ready(
        client,
        Some(child),
        Some(&log_path),
        Duration::from_secs(15),
    )
    .await
}

#[expect(
    clippy::print_stdout,
    reason = "CLI chat/run streams model response to stdout"
)]
async fn stream_chat_turn(
    host: &str,
    port: u16,
    model: &str,
    messages: &[serde_json::Value],
) -> Result<String> {
    let mut stdout = io::stdout();
    match send_chat_messages(host, port, model, messages, |chunk| {
        let _ = stdout.write_all(chunk.as_bytes());
        let _ = stdout.flush();
    })
    .await?
    {
        ChatOutcome::Completed(reply) => {
            println!();
            Ok(reply)
        }
        ChatOutcome::NotReady { code, message } => {
            if code.as_deref() == Some("no_model_loaded") {
                bail!("model '{model}' is not loaded. Run `xedeek use {model}` first.");
            }
            bail!("daemon not ready: {message}");
        }
    }
}

#[expect(
    clippy::print_stdout,
    reason = "Interactive REPL writes user prompt marker to stdout"
)]
async fn run_interactive_chat(host: &str, port: u16, model: &str) -> Result<()> {
    eprintln!("Chatting with {model} (type /exit to quit, /clear to reset history).");
    let stdin = io::stdin();
    let mut stdout = io::stdout();
    let mut history: Vec<serde_json::Value> = Vec::new();
    let mut line = String::new();
    let mut reader = stdin.lock();

    loop {
        line.clear();
        print!(">>> ");
        stdout.flush()?;
        let read = reader
            .read_line(&mut line)
            .context("failed to read interactive prompt")?;
        if read == 0 {
            println!();
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if matches!(trimmed, "/exit" | "/quit" | "/bye") {
            break;
        }
        if trimmed == "/clear" {
            history.clear();
            eprintln!("Cleared conversation history.");
            continue;
        }
        history.push(json!({"role": "user", "content": trimmed}));
        match stream_chat_turn(host, port, model, &history).await {
            Ok(reply) => history.push(json!({"role": "assistant", "content": reply})),
            Err(err) => {
                history.pop();
                eprintln!("Error: {err}");
            }
        }
    }
    Ok(())
}

/// Executes zero-friction `xedeek run <model> [prompt]`: resolves curated aliases or registered
/// models, auto-pulls if unregistered, starts or reuses the daemon, loads the model with safe
/// built-in defaults (without requiring `doctor --tune`), and chats interactively or single-shot.
pub async fn cmd_run(args: &RunArgs, xdg: &XdgPaths) -> Result<()> {
    let ctx = CliContext(xdg);
    let registry = ctx.registry()?;
    let target = resolve_run_model(&args.model, &registry)?;

    let (model_id, newly_pulled) = match target {
        RunModelTarget::Registered(id) => (id, false),
        RunModelTarget::Pull { repo_id, alias } => {
            #[cfg(feature = "hub")]
            {
                eprintln!("Resolving '{}' ({repo_id})...", args.model);
                let pull_args = crate::cli::PullArgs {
                    repo_id,
                    quant: None,
                    file: None,
                    name: alias,
                    hf_endpoint: None,
                    modelscope: false,
                    no_register: false,
                    force: false,
                    timeout: 1800,
                };
                let xdg_owned = xdg.clone();
                let report = tokio::task::spawn_blocking(move || {
                    crate::pull::run_pull(&pull_args, &xdg_owned)
                })
                .await
                .context("auto-pull task panicked")??;
                (report.model_name, true)
            }
            #[cfg(not(feature = "hub"))]
            {
                let _ = (repo_id, alias);
                bail!(
                    "model '{}' is not registered and xedeek was built without the 'hub' feature",
                    args.model
                );
            }
        }
    };

    let client = ctx.control_client();
    let mut status = ensure_daemon_running(xdg, &client).await?;
    if newly_pulled {
        let _ = client.reload_config().await;
    }

    let already_ready = status.lifecycle.state == DaemonStateKind::Ready
        && status.lifecycle.active_model.as_deref() == Some(model_id.as_str());
    if !already_ready {
        eprintln!("Loading '{model_id}'...");
        let req = LoadRequest {
            model_id: model_id.clone(),
            ..LoadRequest::default()
        };
        client
            .load_stream(&req, |ev| {
                let msg = ev.message.as_deref().unwrap_or("");
                match ev.load_ms {
                    Some(ms) => eprintln!("[{}] {msg} ({ms:.0} ms)", ev.stage),
                    None => eprintln!("[{}] {msg}", ev.stage),
                }
            })
            .await?;
        status = client.status().await?;
    }

    if args.prompt.is_some() || !io::stdin().is_terminal() {
        let prompt = read_cli_prompt(args.prompt.as_deref())?;
        let messages = [json!({"role": "user", "content": prompt})];
        let _ = stream_chat_turn(&status.host, status.port, &model_id, &messages).await?;
    } else {
        run_interactive_chat(&status.host, status.port, &model_id).await?;
    }
    Ok(())
}

/// Executes `xedeek self <install|update|uninstall>`.
pub async fn cmd_self(action: SelfAction, json: bool, xdg: &XdgPaths) -> Result<()> {
    match action {
        SelfAction::Install(args) => {
            let exe = std::env::current_exe()
                .context("failed to determine current xedeek executable path")?;
            let home = crate::daemon::systemd::resolve_home_dir(xdg)
                .context("HOME environment variable is not set")?;
            let path_env = std::env::var_os("PATH");
            let shell = std::env::var("SHELL").ok();
            let env = SelfInstallEnv {
                current_exe: &exe,
                home_dir: &home,
                path_env: path_env.as_deref(),
                shell: shell.as_deref(),
                missing_gpu_groups: detect_missing_gpu_groups(),
            };
            let report = install_self_with(&args, xdg, &env, &OsCommandRunner)?;
            emit_json_or_text(&report, json, format_self_install_report)
        }
        SelfAction::Update(args) => {
            let exe = std::env::current_exe()
                .context("failed to determine current xedeek executable path")?;
            let service_active = is_systemd_service_active();
            let health_url = daemon_health_url(xdg);
            let report = tokio::task::spawn_blocking(move || {
                let env = SelfUpdateEnv {
                    release_base_url: GITHUB_REPO_URL,
                    current_version: crate::XEDEEK_VERSION,
                    target_exe: &exe,
                    service_active,
                    health_url: Some(&health_url),
                    health_retries: 30,
                    health_retry_delay: Duration::from_millis(500),
                };
                update_self_with(&args, &env, &OsCommandRunner)
            })
            .await
            .context("self update task panicked")??;
            emit_json_or_text(&report, json, format_self_update_report)
        }
        SelfAction::Uninstall(args) => {
            let home = crate::daemon::systemd::resolve_home_dir(xdg)
                .context("HOME environment variable is not set")?;
            let install_dir = home.join(".local").join("bin");
            let report = uninstall_self_with(&args, xdg, &install_dir, &OsCommandRunner)?;
            emit_json_or_text(&report, json, format_self_uninstall_report)
        }
    }
}

/// Executes `xedeek completions <bash|zsh|fish>`.
pub fn cmd_completions(args: &CompletionsArgs) {
    let mut stdout = io::stdout();
    write_completions(args.shell, &mut stdout);
}

/// Executes `xedeek chat [prompt]`.
pub async fn cmd_chat(args: &ChatArgs, xdg: &XdgPaths) -> Result<()> {
    let status = CliContext(xdg).control_client().status().await?;
    if status.lifecycle.state != DaemonStateKind::Ready {
        bail!(
            "no ready model is currently loaded (state={}); run `xedeek use <model>` first",
            status.lifecycle.state
        );
    }
    let Some(model) = status.lifecycle.active_model else {
        bail!("no active model loaded; run `xedeek use <model>` first");
    };
    let prompt = read_cli_prompt(args.prompt.as_deref())?;
    let messages = [json!({"role": "user", "content": prompt})];
    let _ = stream_chat_turn(&status.host, status.port, &model, &messages).await?;
    Ok(())
}

fn read_cli_prompt(explicit: Option<&str>) -> Result<String> {
    if let Some(p) = explicit {
        return Ok(p.to_owned());
    }
    if !io::stdin().is_terminal() {
        let mut buf = String::new();
        io::stdin()
            .read_to_string(&mut buf)
            .context("failed to read prompt from stdin")?;
        let trimmed = buf.trim().to_owned();
        if trimmed.is_empty() {
            bail!("prompt must not be empty");
        }
        return Ok(trimmed);
    }
    bail!("no prompt provided; pass a prompt argument or pipe text via stdin")
}

/// Resolves a local model specifier for offline/direct commands (`xedeek bench`) in priority order:
/// 1. Registered model in `models.json` (resolving relative paths against `models_dir`),
/// 2. Explicit local filesystem path (Safetensors directory or GGUF file/directory),
/// 3. Pre-existing complete snapshot in standard HF Hub cache (by curated alias or `<org>/<repo>[:<quant>]`),
/// 4. Legacy read-only `$XDG_DATA_HOME/xedeek/models/<name>` directory/file fallback.
pub fn resolve_local_model_spec(
    model_arg: &str,
    registry: &ModelRegistry,
    models_dir: &Path,
    hf_cache_root: &Path,
) -> Result<ModelSpec> {
    if let Some(registered) = registry.get(model_arg) {
        return Ok(registered.resolve_paths(models_dir));
    }
    if is_supported_model_path(Path::new(model_arg)) {
        return Ok(ModelSpec::new(model_arg));
    }
    if let Some(entry) = resolve_curated_alias(model_arg) {
        if let Ok(Some(cached)) =
            discover_cached_hf_model(hf_cache_root, entry.hf_repo, None, DEFAULT_HF_REVISION)
        {
            return Ok(ModelSpec::new(cached.model_path));
        }
    }
    if model_arg.contains('/') && !model_arg.contains("://") {
        let (base_repo, selector) = model_arg
            .trim()
            .split_once(':')
            .map_or((model_arg.trim(), None), |(b, s)| {
                (b.trim(), (!s.trim().is_empty()).then_some(s.trim()))
            });
        if let Ok(Some(cached)) =
            discover_cached_hf_model(hf_cache_root, base_repo, selector, DEFAULT_HF_REVISION)
        {
            return Ok(ModelSpec::new(cached.model_path));
        }
    }
    if validate_safe_rel_path(model_arg).is_ok() {
        let legacy_path = models_dir.join(model_arg);
        if is_supported_model_path(&legacy_path) {
            return Ok(ModelSpec::new(legacy_path));
        }
    }
    bail!(
        "model '{model_arg}' not found in registry, HuggingFace Hub cache ({}), legacy models dir ({}), or as a local checkpoint path",
        hf_cache_root.display(),
        models_dir.display()
    )
}

/// Executes `xedeek bench <model> ...` or dispatches `xedeek bench serve ...`.
pub async fn cmd_bench(args: &BenchArgs, json: bool, xdg: &XdgPaths) -> Result<()> {
    if let Some(BenchSubcommand::Serve(ref serve_args)) = args.subcommand {
        return cmd_bench_serve(serve_args, json).await;
    }
    let Some(ref model_arg) = args.model else {
        bail!("missing <MODEL> argument (or run `xedeek bench serve --model <MODEL>` for online serving benchmarks)");
    };
    let _ = apply_cli_gpu_device(args.device.as_deref())?;
    if args.repetitions == 0 {
        bail!("--repetitions must be >= 1");
    }

    let ctx = CliContext(xdg);
    if !args.mock_engine {
        ctx.ensure_gpu_idle("xedeek bench").await?;
    }
    let daemon_cfg = ctx.daemon_config()?;
    let registry = ctx.registry()?;
    let models_dir = daemon_cfg.effective_models_dir(xdg);
    let hf_cache_root = xdg.hf_hub_cache_dir();

    let mut spec = match resolve_local_model_spec(model_arg, &registry, &models_dir, &hf_cache_root)
    {
        Ok(spec) => spec,
        Err(_) if args.mock_engine => ModelSpec::new(model_arg),
        Err(err) => return Err(err),
    };
    apply_spec_override(model_arg, &mut spec, None)?;
    args.apply_model_overrides(&mut spec);
    if let Some(dc_box) = spec.dc_box {
        dc_box.validate()?;
    }

    let d2d_bandwidth = if args.profile_ops && !args.mock_engine {
        Some(
            tokio::task::spawn_blocking(|| -> Result<xedeek_gpu::D2dBandwidthReport> {
                let l0 = xedeek_gpu::L0Context::new()
                    .context("failed to initialize Level Zero context for D2D bandwidth check")?;
                xedeek_gpu::measure_d2d_copy_bandwidth_gb_s(&l0, 256 * 1024 * 1024, 10)
                    .context("D2D bandwidth microbenchmark failed")
            })
            .await
            .context("D2D bandwidth benchmark task panicked")??,
        )
    } else {
        None
    };

    let (model_id, spec_c, daemon_c, xdg_c, mock) = (
        model_arg.clone(),
        spec.clone(),
        if args.cache_mode == crate::CacheMode::Cold {
            // Cold sweeps salt every prompt uniquely, so NVMe checkpoint spills would never be hit
            // and only add D2H/SSD contention inside decode ITL.
            daemon_cfg.clone().without_disk_kv_cache()
        } else {
            daemon_cfg.clone()
        },
        xdg.clone(),
        args.mock_engine,
    );
    let engine = tokio::task::spawn_blocking(move || {
        DefaultEngineBuilder::build(&model_id, &spec_c, &daemon_c, &xdg_c, mock)
    })
    .await
    .context("bench engine build task panicked")??;

    let effective_ctx = spec.max_ctx.unwrap_or(32_768);
    let mut bench_cfg =
        BenchConfig::from_args(args, effective_ctx, spec.eos_id.map_or(-1, |id| id as i32));
    bench_cfg.d2d_bandwidth = d2d_bandwidth;
    bench_cfg.provenance = collect_bench_provenance(
        model_arg,
        &spec,
        xdg,
        effective_ctx,
        args.cache_mode,
        args.mock_engine,
    );
    let report = run_bench(
        engine,
        &bench_cfg,
        daemon_cfg.moe_cpu_threads as u32,
        args.mock_engine,
    )
    .await?;

    if let Some(ref path) = args.json_out {
        report.write_json(path)?;
    }
    if let Some(ref prof) = report.op_profile {
        eprint!(
            "{}",
            format_op_profile_summary(
                report.d2d_bandwidth.as_ref(),
                prof,
                &report.verify_op_profiles,
            )
        );
    }
    emit_bench_report(
        &report,
        args.effective_format(json),
        format_bench_markdown,
        format_bench_table,
    )
}

/// Executes `xedeek bench serve --model <MODEL> ...`.
pub async fn cmd_bench_serve(args: &BenchServeArgs, json: bool) -> Result<()> {
    let cfg = BenchServeConfig::from_args(args)?;
    let client = HttpDaemonClient::new(&cfg.base_url, cfg.timeout, cfg.api_key.clone())?;
    let report = run_bench_serve(&client, &cfg).await?;
    if let Some(ref path) = args.target.json_out {
        report.write_json(path)?;
    }
    emit_bench_report(
        &report,
        crate::cli::resolve_bench_format(args.format, json),
        format_bench_serve_markdown,
        format_bench_serve_table,
    )?;
    if report.completed_requests == 0 && report.failed_requests > 0 {
        bail!(
            "all {} serving benchmark requests failed (first error: {})",
            report.failed_requests,
            report
                .errors
                .first()
                .map_or("unknown error", String::as_str)
        );
    }
    Ok(())
}

/// Executes `xedeek doctor [--tune] [--force] [--device <INDEX|PATH>]`.
pub async fn cmd_doctor(args: &DoctorArgs, json: bool, xdg: &XdgPaths) -> Result<()> {
    let _ = apply_cli_gpu_device(args.device.as_deref())?;
    let report = run_doctor(args, xdg).await?;
    emit_json_or_text(&report, json, format_doctor_report)
}

/// Executes `xedeek qualify --model <MODEL> [--base-url <URL>] ...`.
pub async fn cmd_qualify(args: &QualifyArgs, json: bool) -> Result<()> {
    let t = &args.target;
    if args.needle_ctx == 0 {
        bail!("--needle-ctx must be >= 1");
    }
    if !t.timeout.is_finite() || t.timeout <= 0.0 {
        bail!("--timeout must be a finite positive number of seconds");
    }
    if args
        .memory_cap_gib
        .is_some_and(|c| !c.is_finite() || c <= 0.0)
    {
        bail!("--memory-cap-gib must be a finite positive number of GiB");
    }
    let panel = PromptPanel::load(args.prompts.as_deref())?;
    let client = HttpDaemonClient::new(
        &t.base_url,
        Duration::from_secs_f64(t.timeout),
        t.api_key.clone(),
    )?;
    let memory_policy = (!args.skip_vram_gate)
        .then_some(t.server_pid)
        .flatten()
        .map_or(MemoryGatePolicy::Skip, |pid| {
            QualifyConfig::monitor_pid(pid, args.memory_cap_gib)
        });
    let cfg = QualifyConfig {
        model: t.model.clone(),
        mode: if args.stream {
            ResponseMode::Stream
        } else {
            ResponseMode::Json
        },
        needle_ctx: args.needle_ctx,
        concurrency: usize::from(t.concurrency),
        memory_policy,
    };
    let report = run_qualify(&client, &panel, &cfg).await;
    if let Some(ref path) = t.json_out {
        report.write_json(path)?;
    }
    emit_json_or_text(&report, json, format_qualify_summary)?;
    if !report.ok {
        bail!("qualification failed: {}", report.flags.join(", "));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::fs;
    use tempfile::tempdir;
    use xedeek_core::{ModelRegistry, ModelSpec};
    use xedeek_sys::XdgPaths;

    use super::persist_use_overrides;
    use crate::cli::{DcBoxCliArgs, UseArgs};

    fn test_xdg(root: &std::path::Path) -> XdgPaths {
        XdgPaths {
            config_dir: root.join("config"),
            state_dir: root.join("state"),
            cache_dir: root.join("cache"),
            data_dir: root.join("data"),
            runtime_dir: root.join("run"),
        }
    }

    fn write_minimal_embedded_mtp(dir: &std::path::Path) {
        let hdr =
            br#"{"mtp_layers.0.gate.weight":{"dtype":"F16","shape":[1],"data_offsets":[0,2]}}"#;
        let mut bytes = Vec::with_capacity(8 + hdr.len() + 2);
        bytes.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
        bytes.extend_from_slice(hdr);
        bytes.extend_from_slice(&[0u8; 2]);
        fs::write(dir.join("model.safetensors"), bytes).expect("write valid model.safetensors");
    }

    #[test]
    fn persist_use_overrides_allows_spec_save_for_embedded_mtp_and_rejects_without_draft() {
        let tmp = tempdir().expect("tempdir");
        let xdg = test_xdg(tmp.path());
        let models_dir = xdg.data_dir.join("models");
        let (mtp_dir, plain_dir) = (models_dir.join("qwen4-mtp"), models_dir.join("plain-model"));
        fs::create_dir_all(&mtp_dir).expect("mkdir mtp");
        fs::create_dir_all(&plain_dir).expect("mkdir plain");
        write_minimal_embedded_mtp(&mtp_dir);

        let mut reg = ModelRegistry::new();
        reg.insert("qwen4-mtp", ModelSpec::new("qwen4-mtp"))
            .expect("insert mtp");
        reg.insert("plain", ModelSpec::new("plain-model"))
            .expect("insert plain");
        reg.save(xdg.models_registry_path()).expect("save reg");

        let spec_args = UseArgs {
            model: Some("qwen4-mtp".into()),
            force: false,
            spec: true,
            no_spec: false,
            max_ctx: None,
            max_batch_size: None,
            keep_alive: None,
            save: true,
            zero_host_kv: true,
            dc_box: DcBoxCliArgs {
                dc_box: false,
                dc_box_min_ctx: Some(8192),
                dc_box_top_k: Some(24),
            },
        };
        persist_use_overrides(&xdg, "qwen4-mtp", &spec_args, None)
            .expect("embedded MTP model must allow --spec --save");
        let reloaded = ModelRegistry::load_or_empty(xdg.models_registry_path()).expect("reload");
        assert_eq!(
            reloaded.get("qwen4-mtp").and_then(|s| s.spec_enabled),
            Some(true)
        );
        assert_eq!(
            reloaded.get("qwen4-mtp").and_then(|s| s.zero_host_kv),
            Some(true)
        );
        assert_eq!(
            reloaded.get("qwen4-mtp").and_then(|s| s.dc_box),
            Some(xedeek_core::DcBoxConfig {
                min_context_tokens: 8192,
                top_k_ub: 24,
                top_k_mid: 24,
                ..xedeek_core::DcBoxConfig::default()
            })
        );

        let err = persist_use_overrides(&xdg, "plain", &spec_args, None)
            .expect_err("model without draft_model or embedded MTP must reject --spec --save");
        assert!(err.to_string().contains("embedded MTP"));
    }

    fn write_minimal_hf_checkpoint(dir: &std::path::Path) {
        fs::create_dir_all(dir).expect("mkdir checkpoint");
        fs::write(dir.join("config.json"), b"{\"model_type\":\"qwen3\"}").expect("write config");
        write_minimal_embedded_mtp(dir);
    }

    #[test]
    fn resolve_local_model_spec_checks_registry_explicit_hf_cache_and_legacy_dir() {
        let tmp = tempdir().expect("tempdir");
        let models_dir = tmp.path().join("legacy-models");
        let hf_cache = tmp.path().join("hf-hub");
        let explicit_dir = tmp.path().join("explicit-local");

        let legacy_reg_dir = models_dir.join("legacy-reg");
        let legacy_unreg_dir = models_dir.join("legacy-unreg");
        write_minimal_hf_checkpoint(&legacy_reg_dir);
        write_minimal_hf_checkpoint(&legacy_unreg_dir);
        write_minimal_hf_checkpoint(&explicit_dir);

        let repo_dir =
            xedeek_model_io::hf_repo_cache_dir(&hf_cache, "Intel/Qwen3-8B-int4-AutoRound").unwrap();
        let blobs = repo_dir.join("blobs");
        fs::create_dir_all(&blobs).unwrap();
        fs::write(blobs.join("cfg1"), b"{\"model_type\":\"qwen3\"}").unwrap();
        let hdr = br#"{"w":{"dtype":"F16","shape":[1],"data_offsets":[0,2]}}"#;
        let mut st = Vec::with_capacity(8 + hdr.len() + 2);
        st.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
        st.extend_from_slice(hdr);
        st.extend_from_slice(&[0u8; 2]);
        fs::write(blobs.join("st1"), st).unwrap();
        let commit = "11223344556677889900aabbccddeeff00112233";
        xedeek_model_io::link_snapshot_file(&repo_dir, commit, "config.json", "cfg1").unwrap();
        xedeek_model_io::link_snapshot_file(&repo_dir, commit, "model.safetensors", "st1").unwrap();
        xedeek_model_io::write_hf_ref(&repo_dir, xedeek_model_io::DEFAULT_HF_REVISION, commit)
            .unwrap();
        let expected_snap = repo_dir.join("snapshots").join(commit);

        let mut reg = ModelRegistry::new();
        reg.insert("reg-alias", ModelSpec::new("legacy-reg"))
            .unwrap();

        let r1 =
            super::resolve_local_model_spec("reg-alias", &reg, &models_dir, &hf_cache).unwrap();
        assert_eq!(r1.model, legacy_reg_dir);

        let r2 = super::resolve_local_model_spec(
            explicit_dir.to_str().unwrap(),
            &reg,
            &models_dir,
            &hf_cache,
        )
        .unwrap();
        assert_eq!(r2.model, explicit_dir);

        let r3 = super::resolve_local_model_spec("qwen3-8b", &reg, &models_dir, &hf_cache).unwrap();
        assert_eq!(r3.model, expected_snap);

        let r4 = super::resolve_local_model_spec(
            "Intel/Qwen3-8B-int4-AutoRound",
            &reg,
            &models_dir,
            &hf_cache,
        )
        .unwrap();
        assert_eq!(r4.model, expected_snap);

        let r5 =
            super::resolve_local_model_spec("legacy-unreg", &reg, &models_dir, &hf_cache).unwrap();
        assert_eq!(r5.model, legacy_unreg_dir);

        assert!(super::resolve_local_model_spec("missing", &reg, &models_dir, &hf_cache).is_err());
    }
}
