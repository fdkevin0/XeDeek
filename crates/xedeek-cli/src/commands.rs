//! User-facing CLI command handlers (`status`, `ls`, `use`, `unload`, `chat`, `doctor`, `bench`).

use std::io::{self, IsTerminal, Read, Write};
use std::path::Path;
use std::time::Duration;

use anyhow::{bail, Context, Result};
use serde::Serialize;
use xedeek_core::{DaemonConfig, ModelRegistry, ModelSpec, XdgPaths};
use xedeek_hf::{has_available_draft, inspect_hf_dir};
use xedeek_runtime::telemetry::DaemonStateKind;
use xedeek_server::{DaemonStatusResponse, LoadRequest, UnloadRequest};

use crate::bench::{
    collect_bench_provenance, format_bench_markdown, format_bench_serve_markdown,
    format_bench_serve_table, format_bench_table, format_op_profile_summary, run_bench,
    run_bench_serve, BenchConfig, BenchOutputFormat, BenchServeConfig,
};
use crate::cli::{
    parse_duration_secs, BenchArgs, BenchServeArgs, BenchSubcommand, ChatArgs, DoctorArgs,
    QualifyArgs, UnloadArgs, UseArgs,
};
use crate::client::{send_chat_completion, ChatOutcome, DaemonControlClient};
use crate::doctor::{format_doctor_report, run_doctor};
use crate::engine::{apply_spec_override, is_hf_model_dir, DefaultEngineBuilder};
pub use crate::pull::cmd_pull;
use crate::qualify::{
    format_qualify_summary, run_qualify, MemoryGatePolicy, OpenAiQualifyClient, PromptPanel,
    QualifyConfig, ResponseMode,
};
use crate::systemd::query_systemd_active_state;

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

fn control_client_for(xdg: &XdgPaths) -> DaemonControlClient {
    let socket_path = DaemonConfig::load_or_default(xdg.daemon_config_path()).map_or_else(
        |_| xdg.daemon_socket_path(),
        |cfg| cfg.effective_socket_path(xdg),
    );
    DaemonControlClient::new(socket_path)
}

fn inspect_hf_dir_meta(spec: &ModelSpec) -> (Option<f64>, String) {
    inspect_hf_dir(&spec.model).map_or_else(
        |_| (None, "-".to_owned()),
        |manifest| {
            let size_gib = (manifest.total_safetensors_bytes > 0)
                .then_some((manifest.total_safetensors_bytes as f64) / (1024.0 * 1024.0 * 1024.0));
            (
                size_gib,
                format!(
                    "{} ({}L)",
                    manifest.family.as_str(),
                    manifest.config.num_hidden_layers
                ),
            )
        },
    )
}

/// Checks whether the daemon currently has a model occupying GPU VRAM.
async fn ensure_daemon_gpu_idle(xdg: &XdgPaths, action: &str) -> Result<()> {
    let client = control_client_for(xdg);
    if let Ok(status) = client.status().await {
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

fn format_vram(used_bytes: u64, cap_bytes: u64) -> String {
    const GIB: f64 = 1024.0 * 1024.0 * 1024.0;
    match (used_bytes, cap_bytes) {
        (0, 0) => "-".to_owned(),
        (u, 0) => format!("{:.2} GiB", u as f64 / GIB),
        (u, c) => format!("{:.2}/{:.2} GiB", u as f64 / GIB, c as f64 / GIB),
    }
}

/// Executes `xedeek status` (alias `ps`).
///
/// Queries the daemon UDS control plane and falls back cleanly to systemd + offline
/// configuration summary when the daemon is stopped.
#[expect(
    clippy::print_stdout,
    reason = "CLI command writes unified status to stdout"
)]
pub async fn cmd_status(json: bool, xdg: &XdgPaths) -> Result<()> {
    let daemon_cfg_path = xdg.daemon_config_path();
    let daemon_cfg = DaemonConfig::load_or_default(&daemon_cfg_path)
        .with_context(|| format!("failed to load {}", daemon_cfg_path.display()))?;
    let socket_path = daemon_cfg.effective_socket_path(xdg);
    let client = DaemonControlClient::new(socket_path.clone());

    if let Ok(status) = client.status().await {
        if json {
            let payload = StatusJsonOutput::Running {
                daemon_running: true,
                status,
            };
            println!("{}", serde_json::to_string_pretty(&payload)?);
            return Ok(());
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
        let spec = if lc.active_model.is_some() {
            if status.spec_enabled {
                "on"
            } else {
                "off"
            }
        } else {
            "-"
        };
        let max_ctx = if status.max_ctx > 0 {
            status.max_ctx.to_string()
        } else {
            "-".to_owned()
        };
        let ttl = lc
            .keep_alive_remaining_s
            .map_or_else(|| "forever".to_owned(), |s| format!("{s}s"));

        println!(
            "Daemon   : running (http://{}:{})",
            status.host, status.port
        );
        println!(
            "Model    : {model} (state={}, pid={pid})",
            lc.state.as_str()
        );
        println!("GPU      : {gpu} | VRAM={vram} | SPEC={spec}");
        println!(
            "Runtime  : slots={}/{} | max_ctx={max_ctx} | ttl={ttl}",
            status.available_slots, status.max_batch_size
        );
        if let Some(ref err) = lc.last_error {
            println!("Error    : {err}");
        }
        Ok(())
    } else {
        let systemd_state = query_systemd_active_state();
        let models_path = xdg.models_registry_path();
        let models_count = ModelRegistry::load_or_empty(&models_path)
            .with_context(|| format!("failed to load {}", models_path.display()))?
            .len();
        let configured_endpoint = format!("http://{}:{}", daemon_cfg.host, daemon_cfg.port);

        if json {
            let payload = StatusJsonOutput::Stopped {
                daemon_running: false,
                state: "stopped",
                socket_path: socket_path.display().to_string(),
                systemd_state,
                configured_endpoint,
                models_count,
            };
            println!("{}", serde_json::to_string_pretty(&payload)?);
            return Ok(());
        }

        let svc = systemd_state.as_deref().unwrap_or("unavailable");
        println!("Daemon   : stopped (systemd={svc})");
        println!("Socket   : {} (not listening)", socket_path.display());
        println!("Endpoint : {configured_endpoint} (configured)");
        println!(
            "Models   : {models_count} registered in {}",
            xdg.models_registry_path().display()
        );
        println!("Hint     : start with `xedeek daemon start`");
        Ok(())
    }
}

/// Executes `xedeek ls` (alias `models`).
#[expect(
    clippy::print_stdout,
    reason = "CLI command writes model list to stdout"
)]
pub async fn cmd_ls(json: bool, xdg: &XdgPaths) -> Result<()> {
    let daemon_cfg_path = xdg.daemon_config_path();
    let daemon_cfg = DaemonConfig::load_or_default(&daemon_cfg_path)
        .with_context(|| format!("failed to load {}", daemon_cfg_path.display()))?;
    let models_dir = daemon_cfg.effective_models_dir(xdg);
    let client = DaemonControlClient::new(daemon_cfg.effective_socket_path(xdg));

    let rows: Vec<ModelListRow> = if let Ok(resp) = client.models().await {
        resp.models
            .into_iter()
            .map(|entry| {
                let resolved = entry.spec.resolve_paths(&models_dir);
                let (size_gib, arch) = inspect_hf_dir_meta(&resolved);
                ModelListRow {
                    id: entry.id,
                    active: entry.active,
                    model_path: resolved.model.display().to_string(),
                    size_gib,
                    arch,
                    max_ctx: resolved.max_ctx,
                }
            })
            .collect()
    } else {
        let reg = ModelRegistry::load_or_empty(xdg.models_registry_path())
            .context("failed to read offline models.json")?;
        reg.iter()
            .map(|(id, spec)| {
                let resolved = spec.resolve_paths(&models_dir);
                let (size_gib, arch) = inspect_hf_dir_meta(&resolved);
                ModelListRow {
                    id: id.to_owned(),
                    active: false,
                    model_path: resolved.model.display().to_string(),
                    size_gib,
                    arch,
                    max_ctx: resolved.max_ctx,
                }
            })
            .collect()
    };

    if json {
        println!("{}", serde_json::to_string_pretty(&rows)?);
        return Ok(());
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
        let active = if row.active { "*" } else { "-" };
        let size = row
            .size_gib
            .map_or_else(|| "-".to_owned(), |g| format!("{g:.1} GiB"));
        let ctx = row
            .max_ctx
            .map_or_else(|| "default".to_owned(), |c| c.to_string());
        println!(
            "{:<24} {:<8} {:<20} {:<10} {:<10}",
            row.id, active, row.arch, size, ctx
        );
    }
    Ok(())
}

#[expect(
    clippy::print_stdout,
    reason = "CLI command streams load progress to stdout"
)]
async fn stream_load_progress(client: &DaemonControlClient, req: &LoadRequest) -> Result<()> {
    client
        .load_stream(req, |ev| {
            let msg = ev.message.as_deref().unwrap_or("");
            if let Some(ms) = ev.load_ms {
                println!("[{}] {} ({:.0} ms)", ev.stage, msg, ms);
            } else {
                println!("[{}] {}", ev.stage, msg);
            }
        })
        .await?;
    Ok(())
}

fn persist_use_overrides(
    xdg: &XdgPaths,
    model_id: &str,
    args: &UseArgs,
    keep_alive_secs: Option<u64>,
) -> Result<()> {
    let models_path = xdg.models_registry_path();
    let mut reg = ModelRegistry::load_or_empty(&models_path)
        .with_context(|| format!("failed to load {}", models_path.display()))?;
    let Some(mut spec) = reg.get(model_id).cloned() else {
        bail!(
            "cannot --save: model '{model_id}' not found in {}",
            models_path.display()
        );
    };

    if args.spec {
        let daemon_path = xdg.daemon_config_path();
        let daemon_cfg = DaemonConfig::load_or_default(&daemon_path)
            .with_context(|| format!("failed to load {}", daemon_path.display()))?;
        let resolved = spec.resolve_paths(&daemon_cfg.effective_models_dir(xdg));
        if !has_available_draft(&resolved.model, resolved.draft_model.as_deref()) {
            bail!(
                "speculative decoding requested for '{model_id}', \
                 but no `draft_model` or embedded MTP weights are present"
            );
        }
    }

    if let Some(spec_override) = args.spec_enabled_override() {
        // Persist spec_enabled without deleting draft_model so `--spec --save` can re-enable later.
        spec.spec_enabled = Some(spec_override);
    }
    if let Some(ctx) = args.max_ctx {
        spec.max_ctx = Some(ctx);
    }
    if let Some(bs) = args.max_batch_size {
        spec.max_batch_size = Some(usize::from(bs));
    }

    reg.insert(model_id, spec)
        .with_context(|| format!("invalid model spec update for '{model_id}'"))?;
    reg.save(&models_path)
        .with_context(|| format!("failed to save {}", models_path.display()))?;

    if let Some(ka_secs) = keep_alive_secs {
        let daemon_path = xdg.daemon_config_path();
        let mut cfg = DaemonConfig::load_or_default(&daemon_path)
            .with_context(|| format!("failed to load {}", daemon_path.display()))?;
        cfg.keep_alive_secs = ka_secs;
        cfg.save(&daemon_path)
            .with_context(|| format!("failed to save {}", daemon_path.display()))?;
    }

    Ok(())
}

/// Executes `xedeek use [model] ...` (aliases `load`, `switch`).
pub async fn cmd_use(args: &UseArgs, xdg: &XdgPaths) -> Result<()> {
    if args.max_ctx == Some(0) {
        bail!("--max-ctx must be >= 1");
    }
    let keep_alive_secs = args
        .keep_alive
        .as_deref()
        .map(parse_duration_secs)
        .transpose()?;

    let client = control_client_for(xdg);
    let model_id = if let Some(ref model) = args.model {
        model.clone()
    } else {
        let status = client.status().await?;
        let Some(active) = status.lifecycle.active_model else {
            bail!("no active model loaded; specify a model name, e.g. 'xedeek use qwen4-35b-a3b'");
        };
        active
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
    };

    stream_load_progress(&client, &req).await
}

/// Executes `xedeek unload [--force]` (alias `stop`).
#[expect(
    clippy::print_stdout,
    reason = "CLI command writes unload status to stdout"
)]
pub async fn cmd_unload(args: &UnloadArgs, xdg: &XdgPaths) -> Result<()> {
    let client = control_client_for(xdg);
    let resp = client
        .unload(&UnloadRequest {
            force: args.force,
            drain_timeout_secs: None,
        })
        .await?;
    println!("Status: {} (state={})", resp.status, resp.lifecycle.state);
    Ok(())
}

/// Executes `xedeek chat [prompt]` (alias `run`).
#[expect(
    clippy::print_stdout,
    reason = "CLI command streams chat response to stdout"
)]
pub async fn cmd_chat(args: &ChatArgs, xdg: &XdgPaths) -> Result<()> {
    let client = control_client_for(xdg);
    let status = client.status().await?;

    if status.lifecycle.state != DaemonStateKind::Ready {
        bail!(
            "no ready model is currently loaded (state={}); run `xedeek use <model>` first",
            status.lifecycle.state
        );
    }
    let Some(model) = status.lifecycle.active_model else {
        bail!("no active model loaded; run `xedeek use <model>` first");
    };

    let prompt = if let Some(p) = args.prompt.as_deref() {
        p.to_owned()
    } else if !io::stdin().is_terminal() {
        let mut buf = String::new();
        io::stdin()
            .read_to_string(&mut buf)
            .context("failed to read prompt from stdin")?;
        let trimmed = buf.trim().to_owned();
        if trimmed.is_empty() {
            bail!("prompt must not be empty");
        }
        trimmed
    } else {
        bail!("no prompt provided; pass a prompt argument or pipe text via stdin");
    };

    let mut stdout = io::stdout();
    match send_chat_completion(&status.host, status.port, &model, &prompt, |chunk| {
        let _ = stdout.write_all(chunk.as_bytes());
        let _ = stdout.flush();
    })
    .await?
    {
        ChatOutcome::Completed(_) => {
            println!();
            Ok(())
        }
        ChatOutcome::NotReady { code, message } => {
            if code.as_deref() == Some("no_model_loaded") {
                bail!("model '{model}' is not loaded. Run `xedeek use {model}` first.");
            }
            bail!("daemon not ready: {message}");
        }
    }
}

/// Executes `xedeek bench <model> ...` or dispatches `xedeek bench serve ...`.
#[expect(
    clippy::print_stdout,
    reason = "CLI command writes benchmark table, markdown, or JSON to stdout"
)]
pub async fn cmd_bench(args: &BenchArgs, json: bool, xdg: &XdgPaths) -> Result<()> {
    if let Some(BenchSubcommand::Serve(ref serve_args)) = args.subcommand {
        return cmd_bench_serve(serve_args, json).await;
    }

    let Some(ref model_arg) = args.model else {
        bail!("missing <MODEL> argument (or run `xedeek bench serve --model <MODEL>` for online serving benchmarks)");
    };
    if args.repetitions == 0 {
        bail!("--repetitions must be >= 1");
    }

    if !args.mock_engine {
        ensure_daemon_gpu_idle(xdg, "xedeek bench").await?;
    }

    let daemon_cfg_path = xdg.daemon_config_path();
    let daemon_cfg = DaemonConfig::load_or_default(&daemon_cfg_path)
        .with_context(|| format!("failed to load {}", daemon_cfg_path.display()))?;
    let models_path = xdg.models_registry_path();
    let registry = ModelRegistry::load_or_empty(&models_path)
        .with_context(|| format!("failed to load {}", models_path.display()))?;

    let models_dir = daemon_cfg.effective_models_dir(xdg);
    let mut spec = if let Some(registered) = registry.get(model_arg) {
        registered.resolve_paths(&models_dir)
    } else if is_hf_model_dir(Path::new(model_arg)) || args.mock_engine {
        ModelSpec::new(model_arg)
    } else {
        bail!(
            "model '{model_arg}' not found in {} and is not an existing HuggingFace Safetensors directory",
            xdg.models_registry_path().display()
        );
    };

    apply_spec_override(model_arg, &mut spec, None)?;

    let max_pp = args.effective_prefill().into_iter().max().unwrap_or(4096);
    let max_depth = args.effective_depth().iter().copied().max().unwrap_or(0);
    let max_tg = args.effective_gen().into_iter().max().unwrap_or(128);
    let min_ctx = (max_pp + 256).max(max_depth + max_tg + 64).max(4096);
    if let Some(ctx) = args.max_ctx {
        spec.max_ctx = Some(ctx);
    } else if spec.max_ctx.is_none() {
        spec.max_ctx = Some(min_ctx);
    }
    if let Some(ple_quant) = args.ple_quant {
        spec.ple_quant = Some(ple_quant.as_str().to_owned());
    }
    if let Some(bs) = args.max_batch_size {
        spec.max_batch_size = Some(bs.into());
    }
    if let Some(vram_gb) = args.vram_cap_gb {
        spec.vram_cap_gb = Some(vram_gb);
    }

    let d2d_bandwidth = if args.profile_ops && !args.mock_engine {
        let bw = tokio::task::spawn_blocking(|| -> Result<xedeek_l0::D2dBandwidthReport> {
            let ctx = xedeek_l0::L0Context::new()
                .context("failed to initialize Level Zero context for D2D bandwidth check")?;
            xedeek_l0::measure_d2d_copy_bandwidth_gb_s(&ctx, 256 * 1024 * 1024, 10)
                .context("D2D bandwidth microbenchmark failed")
        })
        .await
        .context("D2D bandwidth benchmark task panicked")??;
        Some(bw)
    } else {
        None
    };

    let model_id = model_arg.clone();
    let spec_clone = spec.clone();
    let daemon_clone = daemon_cfg.clone();
    let xdg_clone = xdg.clone();
    let mock_engine = args.mock_engine;

    let engine = tokio::task::spawn_blocking(move || {
        DefaultEngineBuilder.build(
            &model_id,
            &spec_clone,
            &daemon_clone,
            &xdg_clone,
            mock_engine,
        )
    })
    .await
    .context("bench engine build task panicked")??;

    let effective_ctx = spec.max_ctx.unwrap_or(32_768);
    let provenance = collect_bench_provenance(
        model_arg,
        &spec,
        xdg,
        effective_ctx,
        args.cache_mode,
        args.mock_engine,
    );

    let mut bench_cfg =
        BenchConfig::from_args(args, effective_ctx, spec.eos_id.map_or(-1, |id| id as i32));
    bench_cfg.d2d_bandwidth = d2d_bandwidth;
    bench_cfg.provenance = provenance;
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
            format_op_profile_summary(report.d2d_bandwidth.as_ref(), prof)
        );
    }

    match args.effective_format(json) {
        BenchOutputFormat::Json => println!("{}", serde_json::to_string_pretty(&report)?),
        BenchOutputFormat::Markdown => print!("{}", format_bench_markdown(&report)),
        BenchOutputFormat::Table => print!("{}", format_bench_table(&report)),
    }
    Ok(())
}

/// Executes `xedeek bench serve --model <MODEL> ...`.
#[expect(
    clippy::print_stdout,
    reason = "CLI command writes serving benchmark table, markdown, or JSON to stdout"
)]
pub async fn cmd_bench_serve(args: &BenchServeArgs, json: bool) -> Result<()> {
    if !args.timeout.is_finite() || args.timeout <= 0.0 {
        bail!("--timeout must be a finite positive number of seconds");
    }
    if args.isl == 0 {
        bail!("--isl must be >= 1");
    }
    if args.osl == 0 {
        bail!("--osl must be >= 1");
    }
    if args.prompts == 0 {
        bail!("--prompts must be >= 1");
    }
    if args.multi_turn == 0 {
        bail!("--multi-turn must be >= 1");
    }

    let client = OpenAiQualifyClient::new(
        &args.base_url,
        &args.model,
        Duration::from_secs_f64(args.timeout),
        args.api_key.clone(),
        ResponseMode::Stream,
    )?;

    let cfg = BenchServeConfig {
        base_url: args.base_url.clone(),
        model: args.model.clone(),
        concurrency: usize::from(args.concurrency),
        isl: args.isl,
        osl: args.osl,
        prompts: args.prompts,
        warmup: args.warmup,
        multi_turn: args.multi_turn,
        ignore_eos: args.ignore_eos,
        seed: args.seed,
        server_pid: args.server_pid,
        timeout: Duration::from_secs_f64(args.timeout),
        api_key: args.api_key.clone(),
    };

    let report = run_bench_serve(&client, &cfg).await?;
    if let Some(ref path) = args.json_out {
        report.write_json(path)?;
    }

    match args.effective_format(json) {
        BenchOutputFormat::Json => println!("{}", serde_json::to_string_pretty(&report)?),
        BenchOutputFormat::Markdown => print!("{}", format_bench_serve_markdown(&report)),
        BenchOutputFormat::Table => print!("{}", format_bench_serve_table(&report)),
    }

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

/// Executes `xedeek doctor [--tune] [--force]`.
#[expect(
    clippy::print_stdout,
    reason = "CLI command writes doctor report to stdout"
)]
pub async fn cmd_doctor(args: &DoctorArgs, json: bool, xdg: &XdgPaths) -> Result<()> {
    let report = run_doctor(args, xdg).await?;
    if json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        print!("{}", format_doctor_report(&report));
    }
    Ok(())
}

/// Executes `xedeek qualify --model <MODEL> [--base-url <URL>] ...`.
///
/// Emits schema-v2 JSON to stdout when `--json` is passed (otherwise a concise human-readable
/// gate summary table), optionally saves JSON to `--json-out`, and returns an error (exit code 1)
/// if any qualification gate or memory cap fails.
#[expect(
    clippy::print_stdout,
    reason = "CLI command writes qualification report or summary to stdout"
)]
pub async fn cmd_qualify(args: &QualifyArgs, json: bool) -> Result<()> {
    if args.needle_ctx == 0 {
        bail!("--needle-ctx must be >= 1");
    }
    if !args.timeout.is_finite() || args.timeout <= 0.0 {
        bail!("--timeout must be a finite positive number of seconds");
    }
    if let Some(cap) = args.memory_cap_gib {
        if !cap.is_finite() || cap <= 0.0 {
            bail!("--memory-cap-gib must be a finite positive number of GiB");
        }
    }

    let panel = PromptPanel::load(args.prompts.as_deref())?;
    let mode = if args.stream {
        ResponseMode::Stream
    } else {
        ResponseMode::Json
    };
    let client = OpenAiQualifyClient::new(
        &args.base_url,
        &args.model,
        Duration::from_secs_f64(args.timeout),
        args.api_key.clone(),
        mode,
    )?;

    let memory_policy = if args.skip_vram_gate {
        MemoryGatePolicy::Skip
    } else if let Some(pid) = args.server_pid {
        QualifyConfig::monitor_pid(pid, args.memory_cap_gib)
    } else {
        MemoryGatePolicy::Skip
    };

    let cfg = QualifyConfig {
        needle_ctx: args.needle_ctx,
        concurrency: usize::from(args.concurrency),
        memory_policy,
    };

    let report = run_qualify(&client, &panel, &cfg).await;
    if let Some(ref path) = args.json_out {
        report.write_json(path)?;
    }

    if json {
        println!("{}", serde_json::to_string_pretty(&report)?);
    } else {
        print!("{}", format_qualify_summary(&report));
    }

    if !report.ok {
        bail!("qualification failed: {}", report.flags.join(", "));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::fs;
    use tempfile::tempdir;
    use xedeek_core::{ModelRegistry, ModelSpec, XdgPaths};

    use super::persist_use_overrides;
    use crate::cli::UseArgs;

    fn test_xdg(root: &std::path::Path) -> XdgPaths {
        XdgPaths {
            config_dir: root.join("config"),
            state_dir: root.join("state"),
            cache_dir: root.join("cache"),
            data_dir: root.join("data"),
            runtime_dir: root.join("run"),
        }
    }

    fn write_minimal_dspark_mtp(dir: &std::path::Path) {
        let hdr = br#"{"markov_head.markov_w1.weight":{"dtype":"F16","shape":[1],"data_offsets":[0,2]},"fuse_weight":{"dtype":"F16","shape":[1],"data_offsets":[2,4]}}"#;
        let mut bytes = Vec::with_capacity(8 + hdr.len() + 4);
        bytes.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
        bytes.extend_from_slice(hdr);
        bytes.extend_from_slice(&[0u8; 4]);
        fs::write(dir.join("mtp.safetensors"), bytes).expect("write valid mtp.safetensors");
    }

    #[test]
    fn persist_use_overrides_allows_spec_save_for_embedded_mtp_and_rejects_without_draft() {
        let tmp = tempdir().expect("tempdir");
        let xdg = test_xdg(tmp.path());
        let models_dir = xdg.data_dir.join("models");
        let mtp_dir = models_dir.join("qwen4-mtp");
        let plain_dir = models_dir.join("plain-model");
        fs::create_dir_all(&mtp_dir).expect("mkdir mtp");
        fs::create_dir_all(&plain_dir).expect("mkdir plain");
        write_minimal_dspark_mtp(&mtp_dir);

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
        };
        persist_use_overrides(&xdg, "qwen4-mtp", &spec_args, None)
            .expect("embedded MTP model must allow --spec --save");
        let reloaded = ModelRegistry::load_or_empty(xdg.models_registry_path()).expect("reload");
        assert_eq!(
            reloaded.get("qwen4-mtp").and_then(|s| s.spec_enabled),
            Some(true)
        );

        let err = persist_use_overrides(&xdg, "plain", &spec_args, None)
            .expect_err("model without draft_model or embedded MTP must reject --spec --save");
        assert!(err.to_string().contains("embedded MTP"));
    }
}
