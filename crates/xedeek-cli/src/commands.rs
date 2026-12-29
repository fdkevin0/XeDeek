//! User-facing CLI command handlers (`status`, `ls`, `use`, `unload`, `chat`, `doctor`, `bench`, `qualify`).

use std::io::{self, IsTerminal, Read, Write};
use std::path::Path;
use std::time::Duration;

use anyhow::{bail, Context, Result};
use serde::Serialize;
use xedeek_core::{ModelRegistry, ModelSpec};
use xedeek_model_io::{has_available_draft, inspect_model_path};
use xedeek_runtime::telemetry::DaemonStateKind;
use xedeek_server::DaemonConfig;
use xedeek_server::{DaemonStatusResponse, LoadRequest, UnloadRequest};
use xedeek_sys::XdgPaths;

use crate::bench::{
    collect_bench_provenance, format_bench_markdown, format_bench_serve_markdown,
    format_bench_serve_table, format_bench_table, format_op_profile_summary, run_bench,
    run_bench_serve, BenchConfig, BenchOutputFormat, BenchServeConfig,
};
use crate::cli::{
    apply_cli_gpu_device, parse_duration_secs, BenchArgs, BenchServeArgs, BenchSubcommand,
    ChatArgs, DoctorArgs, QualifyArgs, UnloadArgs, UseArgs,
};
use crate::client::{send_chat_completion, ChatOutcome, DaemonControlClient, HttpDaemonClient};
use crate::doctor::{format_doctor_report, run_doctor};
use crate::engine::{apply_spec_override, is_supported_model_path, DefaultEngineBuilder};
#[cfg(feature = "hub")]
pub use crate::pull::cmd_pull;
use crate::qualify::{
    format_qualify_summary, run_qualify, MemoryGatePolicy, PromptPanel, QualifyConfig, ResponseMode,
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
        let ttl = lc
            .keep_alive_remaining_s
            .map_or_else(|| "forever".to_owned(), |s| format!("{s}s"));
        println!(
            "Daemon   : running (http://{}:{})\nModel    : {model} (state={}, pid={pid})\nGPU      : {gpu} | VRAM={vram} | SPEC={spec}\nRuntime  : slots={}/{} | max_ctx={max_ctx} | ttl={ttl}",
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

/// Executes `xedeek ls` (alias `models`).
#[expect(
    clippy::print_stdout,
    reason = "CLI command writes model list to stdout"
)]
pub async fn cmd_ls(json: bool, xdg: &XdgPaths) -> Result<()> {
    let ctx = CliContext(xdg);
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
    spec.weight_precision = args.weight_precision.or(spec.weight_precision);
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
        weight_precision: args.weight_precision,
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

/// Executes `xedeek chat [prompt]` (alias `run`).
#[expect(
    clippy::print_stdout,
    reason = "CLI command streams chat response to stdout"
)]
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

    let mut spec = if let Some(registered) = registry.get(model_arg) {
        registered.resolve_paths(&models_dir)
    } else if is_supported_model_path(Path::new(model_arg)) || args.mock_engine {
        ModelSpec::new(model_arg)
    } else {
        bail!(
            "model '{model_arg}' not found in {} and is not an existing HuggingFace Safetensors directory or GGUF checkpoint",
            xdg.models_registry_path().display()
        );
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
        daemon_cfg.clone(),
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
            format_op_profile_summary(report.d2d_bandwidth.as_ref(), prof)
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
            weight_precision: None,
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
}
