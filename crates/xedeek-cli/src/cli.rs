//! Clean Ollama-like subcommand tree (`clap`) and duration parsing for `xedeek`.

use std::fmt;
use std::path::PathBuf;
use std::time::Duration;

use anyhow::{bail, Result};
use clap::{Args, Parser, Subcommand, ValueEnum};
use serde::{Deserialize, Serialize};
use xedeek_core::DcBoxConfig;

/// Prefix-cache control mode for direct-engine `xedeek bench` sweeps.
#[derive(ValueEnum, Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum CacheMode {
    /// Generate uniquely salted prompts per sweep point and repetition to prevent
    /// accidental L1/L2 prefix-cache contamination (default, `llama-bench` parity).
    #[default]
    Cold,
    /// Reuse the identical prompt across warmup and measured repetitions within each
    /// sweep point to benchmark warm prefix-cache hit paths explicitly.
    Warm,
}

impl fmt::Display for CacheMode {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Cold => f.write_str("cold"),
            Self::Warm => f.write_str("warm"),
        }
    }
}

/// Output serialization format for `xedeek bench` and `xedeek bench serve`.
#[derive(ValueEnum, Debug, Clone, Copy, Default, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum BenchOutputFormat {
    /// Human-readable aligned terminal table (default unless `--json` is passed).
    #[default]
    Table,
    /// Disclosure-ready GitHub Flavored Markdown table suitable for `docs/BENCHMARKS.md`.
    Markdown,
    /// Structured pretty-printed JSON (`schema_version = 2`).
    Json,
}

impl fmt::Display for BenchOutputFormat {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Table => f.write_str("table"),
            Self::Markdown => f.write_str("markdown"),
            Self::Json => f.write_str("json"),
        }
    }
}

/// PLE N-gram table backing mode for `xedeek bench --ple-quant`.
#[derive(ValueEnum, Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PleQuantArg {
    /// Zero-copy read-only mmap directly over HuggingFace safetensors shards (default).
    Bf16,
    /// Compress PLE rows in host RAM to symmetric `Q8_0` (`~2x` RAM reduction).
    Q8,
    /// Compress PLE rows in host RAM to symmetric `W4A16_G128` (`~4x` RAM reduction).
    W4,
}

impl PleQuantArg {
    /// Canonical lowercase configuration string accepted by [`xedeek_model_io::PleRamQuant::parse`].
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::Q8 => "q8",
            Self::W4 => "w4",
        }
    }
}

/// Top-level `xedeek` CLI entrypoint.
#[derive(Parser, Debug, Clone, PartialEq)]
#[command(
    name = "xedeek",
    version = crate::XEDEEK_VERSION,
    about = "XeDeek Pure-Rust LLM Inference Daemon & CLI"
)]
pub struct Cli {
    /// Emit machine-readable JSON instead of human-readable tables.
    #[arg(long, global = true)]
    pub json: bool,

    /// Subcommand to execute.
    #[command(subcommand)]
    pub command: Command,
}

/// Top-level `xedeek` subcommands.
#[derive(Subcommand, Debug, Clone, PartialEq)]
#[expect(
    clippy::large_enum_variant,
    reason = "top-level CLI Command enum is parsed once at startup"
)]
pub enum Command {
    /// Show unified daemon, active model, VRAM, slots, spec, context, TTL, and endpoint status.
    #[command(visible_alias = "ps")]
    Status,
    /// List registered models (via daemon UDS or offline `models.json`) or recommend models for this machine.
    #[command(visible_alias = "models")]
    Ls(LsArgs),
    /// Download a standard HuggingFace (or ModelScope) model repository or curated alias into `models_dir` and register it.
    Pull(PullArgs),
    /// Load, hot-switch, or modify the active model in-place.
    #[command(visible_aliases = ["load", "switch"])]
    Use(UseArgs),
    /// Unload the currently active model from GPU VRAM.
    #[command(visible_alias = "stop")]
    Unload(UnloadArgs),
    /// Resolve, pull if needed, start the daemon if needed, load `<model>`, and start chatting.
    Run(RunArgs),
    /// Send a chat prompt to the currently loaded model via the daemon HTTP API.
    Chat(ChatArgs),
    /// Launch the interactive terminal workbench (streaming chat, live telemetry, parameters, models).
    Tui(TuiArgs),
    /// Diagnose environment health, roofline baselines, and auto-tune CPU/GPU dispatch + VRAM cap.
    Doctor(DoctorArgs),
    /// Run a direct engine benchmark (`xedeek bench <model>`) or online concurrency benchmark (`xedeek bench serve`).
    Bench(BenchArgs),
    /// Run the 5-gate OpenAI correctness & memory qualification harness against a live server.
    Qualify(QualifyArgs),
    /// Install, update, or uninstall the `xedeek` binary and local environment.
    #[command(name = "self")]
    SelfManage {
        /// Self-management action.
        #[command(subcommand)]
        action: SelfAction,
    },
    /// Print shell completion script (`bash`, `zsh`, or `fish`) to stdout.
    Completions(CompletionsArgs),
    /// Manage or run the XeDeek background daemon service.
    Daemon {
        /// Daemon management action.
        #[command(subcommand)]
        action: DaemonAction,
    },
    /// Internal isolated model runner subprocess (spawned by `xedeek daemon run`).
    #[command(name = "__runner", hide = true)]
    Runner(RunnerArgs),
}

/// Subcommands under `xedeek daemon`.
#[derive(Subcommand, Debug, Clone, PartialEq, Eq)]
pub enum DaemonAction {
    /// Generate and enable the systemd user service and default XDG configs.
    Install(DaemonInstallArgs),
    /// Disable and remove the systemd user service.
    Uninstall(DaemonUninstallArgs),
    /// Start the systemd user service (`xedeek.service`).
    Start,
    /// Stop the systemd user service (`xedeek.service`).
    Stop,
    /// Restart the systemd user service (`xedeek.service`).
    Restart,
    /// Stream or inspect `journalctl --user` logs for `xedeek.service`.
    Logs(DaemonLogsArgs),
    /// Run the daemon supervisor in the foreground (used by systemd `ExecStart`).
    Run(DaemonRunArgs),
}

/// Arguments for `xedeek daemon install`.
#[derive(Args, Debug, Clone, PartialEq, Eq)]
pub struct DaemonInstallArgs {
    /// HTTP data-plane bind host written to default `daemon.json` if absent.
    #[arg(long, default_value = "127.0.0.1")]
    pub host: String,
    /// HTTP data-plane bind port written to default `daemon.json` if absent.
    #[arg(long, default_value_t = 8080, value_parser = clap::value_parser!(u16).range(1..))]
    pub port: u16,
    /// Run `loginctl enable-linger` so the user service starts at boot.
    #[arg(long)]
    pub enable_linger: bool,
    /// Copy the current `xedeek` binary to `~/.local/bin/xedeek` and point the service at it.
    #[arg(long)]
    pub install_bin: bool,
}

/// Arguments for `xedeek daemon uninstall`.
#[derive(Args, Debug, Clone, PartialEq, Eq)]
pub struct DaemonUninstallArgs {
    /// Also delete XeDeek XDG config, state, cache, and runtime directories.
    #[arg(long)]
    pub purge: bool,
}

/// Arguments for `xedeek daemon logs`.
#[derive(Args, Debug, Clone, PartialEq, Eq)]
pub struct DaemonLogsArgs {
    /// Follow log output continuously (`journalctl -f`).
    #[arg(short = 'f', long)]
    pub follow: bool,
    /// Number of recent log lines to display (`journalctl -n`).
    #[arg(short = 'n', long, default_value_t = 100)]
    pub lines: usize,
}

/// Shared `--dc-box*` CLI flags flattened into `daemon run`, `use`, and `bench`.
#[derive(Args, Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct DcBoxCliArgs {
    /// Enable `DC-Box` dual-channel sparse KV page selection with default thresholds.
    #[arg(long)]
    pub dc_box: bool,
    /// Enable `DC-Box` sparse KV selection with minimum active context length `<N>` tokens.
    #[arg(long = "dc-box-min-ctx", value_name = "N")]
    pub dc_box_min_ctx: Option<u32>,
    /// Enable `DC-Box` sparse KV selection with `top_k_ub = K` and `top_k_mid = K`.
    #[arg(long = "dc-box-top-k", value_name = "K")]
    pub dc_box_top_k: Option<u32>,
}

impl DcBoxCliArgs {
    /// Returns `true` when any `--dc-box*` flag was supplied on the CLI.
    #[must_use]
    pub const fn is_set(&self) -> bool {
        self.dc_box || self.dc_box_min_ctx.is_some() || self.dc_box_top_k.is_some()
    }

    /// Merges CLI `--dc-box*` overrides on top of an existing `base` configuration.
    #[must_use]
    pub fn merge_into(&self, base: Option<DcBoxConfig>) -> Option<DcBoxConfig> {
        if !self.is_set() {
            return base;
        }
        let mut cfg = base.unwrap_or_default();
        if let Some(min_ctx) = self.dc_box_min_ctx {
            cfg.min_context_tokens = min_ctx as usize;
        }
        if let Some(top_k) = self.dc_box_top_k {
            cfg.top_k_ub = top_k as usize;
            cfg.top_k_mid = top_k as usize;
        }
        Some(cfg)
    }

    /// Builds and validates a standalone [`DcBoxConfig`] override from CLI flags (`None` if unset).
    pub fn override_config(&self) -> Result<Option<DcBoxConfig>> {
        let Some(cfg) = self.merge_into(None) else {
            return Ok(None);
        };
        cfg.validate()?;
        Ok(Some(cfg))
    }
}

/// Arguments for `xedeek daemon run`.
#[derive(Args, Debug, Clone, PartialEq, Eq)]
pub struct DaemonRunArgs {
    /// Explicit path to `daemon.json` (defaults to `$XDG_CONFIG_HOME/xedeek/daemon.json`).
    #[arg(long)]
    pub config: Option<PathBuf>,
    /// Use the deterministic in-process/subprocess mock engine (no GPU required).
    #[arg(long)]
    pub mock_engine: bool,
    /// Enable zero-Host-USM direct-to-NVMe cold KV spilling by default (`0 B` Host-USM KV cache).
    #[arg(long)]
    pub zero_host_kv: bool,
    /// Target Intel GPU device (`auto`, numeric index like `0`/`1`, or render node like `/dev/dri/renderD129`; overrides `XEDEEK_GPU_DEVICE`).
    #[arg(long, value_name = "INDEX|PATH")]
    pub device: Option<String>,
    /// Optional default `DC-Box` sparse KV flags (`--dc-box`, `--dc-box-min-ctx`, `--dc-box-top-k`).
    #[command(flatten)]
    pub dc_box: DcBoxCliArgs,
}

/// Arguments for `xedeek pull <REPO_ID[:QUANT]>`.
#[derive(Args, Debug, Clone, PartialEq, Eq)]
pub struct PullArgs {
    /// HuggingFace (or opt-in ModelScope) repository ID, with optional `:QUANT` GGUF selector
    /// (e.g. `Qwen/Qwen3-8B` or `unsloth/Qwen3-8B-GGUF:Q4_K_M`).
    pub repo_id: String,
    /// Optional GGUF quantization tag selector (e.g. `Q4_K_M`, `UD-Q4_K_XL`, `Q8_0`).
    #[arg(long, conflicts_with = "file")]
    pub quant: Option<String>,
    /// Optional GGUF filename or glob selector (e.g. `*Q4_K_M*.gguf`).
    #[arg(long, conflicts_with = "quant")]
    pub file: Option<String>,
    /// Optional logical model alias and subdirectory name under `models_dir` (defaults to lowercased repo basename, plus `-<quant>` for GGUF selectors).
    #[arg(long)]
    pub name: Option<String>,
    /// Optional explicit HuggingFace Hub endpoint override (defaults to `HF_ENDPOINT` / `https://huggingface.co`).
    #[arg(long)]
    pub hf_endpoint: Option<String>,
    /// Download via ModelScope mirror (opt-in; default is HuggingFace Hub).
    #[arg(long)]
    pub modelscope: bool,
    /// Download files without registering or updating an entry in `models.json`.
    #[arg(long)]
    pub no_register: bool,
    /// Re-download files even when local copies with matching size already exist.
    #[arg(long)]
    pub force: bool,
    /// Per-request HTTP timeout in seconds (default `1800`).
    #[arg(long, default_value_t = 1800)]
    pub timeout: u64,
}

/// Arguments for `xedeek use [model] ...`.
#[derive(Args, Debug, Clone, PartialEq, Eq)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "clap Args struct with four independent CLI flags (--spec, --no-spec, --force, --save)"
)]
pub struct UseArgs {
    /// Registered model ID from `models.json` (omit to modify the currently loaded model in-place).
    pub model: Option<String>,
    /// Require speculative decoding using the model's configured `draft_model` or embedded MTP weights.
    #[arg(long, conflicts_with = "no_spec")]
    pub spec: bool,
    /// Disable speculative decoding even if `draft_model` or embedded MTP is present.
    #[arg(long, conflicts_with = "spec")]
    pub no_spec: bool,
    /// Override the checkpoint policy (`native`, `w4`, `q8`).
    #[arg(long)]
    pub weight_precision: Option<xedeek_core::model_registry::WeightPrecision>,
    /// Optional context length override.
    #[arg(long)]
    pub max_ctx: Option<usize>,
    /// Optional continuous-batching concurrency override (`1..=8`).
    #[arg(long, value_parser = clap::value_parser!(u8).range(1..=8))]
    pub max_batch_size: Option<u8>,
    /// Optional idle auto-unload TTL (e.g. `30m`, `1h`, `90s`, `0` to disable).
    #[arg(long)]
    pub keep_alive: Option<String>,
    /// Immediately cancel in-flight requests instead of waiting for graceful drain.
    #[arg(long)]
    pub force: bool,
    /// Persist overrides (`--weight-precision`, `--spec`/`--no-spec`, `--max-ctx`, `--max-batch-size`, `--keep-alive`, `--zero-host-kv`, `--dc-box*`)
    /// into `models.json` (and `daemon.json` for `--keep-alive`).
    #[arg(long)]
    pub save: bool,
    /// Enable zero-Host-USM direct-to-NVMe cold KV spilling (`0 B` Host-USM KV cache).
    #[arg(long)]
    pub zero_host_kv: bool,
    /// Optional `DC-Box` sparse KV overrides (`--dc-box`, `--dc-box-min-ctx`, `--dc-box-top-k`).
    #[command(flatten)]
    pub dc_box: DcBoxCliArgs,
}

impl UseArgs {
    /// Resolves the `--spec` / `--no-spec` flags into `LoadRequest::spec_enabled`.
    #[must_use]
    pub const fn spec_enabled_override(&self) -> Option<bool> {
        if self.spec {
            Some(true)
        } else if self.no_spec {
            Some(false)
        } else {
            None
        }
    }

    /// Resolves `--zero-host-kv` into `LoadRequest::zero_host_kv`.
    #[must_use]
    pub const fn zero_host_kv_override(&self) -> Option<bool> {
        if self.zero_host_kv {
            Some(true)
        } else {
            None
        }
    }
}

/// Arguments for `xedeek unload`.
#[derive(Args, Debug, Clone, PartialEq, Eq)]
pub struct UnloadArgs {
    /// Immediately cancel in-flight requests instead of waiting for graceful drain.
    #[arg(long)]
    pub force: bool,
}

/// Arguments for `xedeek ls` (alias `models`).
#[derive(Args, Debug, Clone, Default, PartialEq, Eq)]
pub struct LsArgs {
    /// Recommend curated models, quantization tiers, and context ceilings for this machine's GPU VRAM and host RAM.
    #[arg(long)]
    pub recommend: bool,
}

/// Arguments for `xedeek run <model> [prompt]`.
#[derive(Args, Debug, Clone, PartialEq, Eq)]
pub struct RunArgs {
    /// Registered model ID, curated short alias (e.g. `qwen4-35b`, `gpt-oss-20b`), or HuggingFace `<org>/<repo>[:<quant>]`.
    pub model: String,
    /// Optional single-shot prompt (if omitted on a TTY, enters interactive chat).
    pub prompt: Option<String>,
}

/// Subcommands under `xedeek self`.
#[derive(Subcommand, Debug, Clone, PartialEq, Eq)]
pub enum SelfAction {
    /// Atomically install `xedeek` into `~/.local/bin` (or `--dir`), check PATH & GPU groups, and optionally install `xedeek.service`.
    Install(SelfInstallArgs),
    /// Check for or atomically install the latest verified GitHub release binary (with `.prev` backup and health-checked rollback).
    Update(SelfUpdateArgs),
    /// Remove the installed `xedeek` binary, `.prev` backup, `xedeek.service`, and optionally purge XDG directories.
    Uninstall(SelfUninstallArgs),
}

/// Arguments for `xedeek self install`.
#[derive(Args, Debug, Clone, Default, PartialEq, Eq)]
pub struct SelfInstallArgs {
    /// Target directory for the `xedeek` binary (defaults to `~/.local/bin`).
    #[arg(long)]
    pub dir: Option<PathBuf>,
    /// Also install and enable the `xedeek.service` systemd user unit.
    #[arg(long)]
    pub with_daemon: bool,
    /// Append a clean `PATH` export snippet to your shell profile if `<dir>` is not on `PATH`.
    #[arg(long)]
    pub modify_path: bool,
}

/// Arguments for `xedeek self update`.
#[derive(Args, Debug, Clone, Default, PartialEq, Eq)]
pub struct SelfUpdateArgs {
    /// Install a specific CalVer release tag (e.g. `v0.20261229.8`; defaults to latest GitHub release).
    #[arg(long)]
    pub tag: Option<String>,
    /// Report current vs latest release version without modifying the installed binary.
    #[arg(long)]
    pub check: bool,
}

/// Arguments for `xedeek self uninstall`.
#[derive(Args, Debug, Clone, Default, PartialEq, Eq)]
pub struct SelfUninstallArgs {
    /// Also remove XeDeek XDG config, state, cache, and runtime directories.
    #[arg(long)]
    pub purge: bool,
}

/// Target shell for `xedeek completions <shell>`.
#[derive(ValueEnum, Debug, Clone, Copy, PartialEq, Eq)]
pub enum CompletionShell {
    /// GNU Bash completions.
    Bash,
    /// Zsh completions.
    Zsh,
    /// Fish completions.
    Fish,
}

/// Arguments for `xedeek completions <bash|zsh|fish>`.
#[derive(Args, Debug, Clone, Copy, PartialEq, Eq)]
pub struct CompletionsArgs {
    /// Target shell (`bash`, `zsh`, or `fish`).
    #[arg(value_enum)]
    pub shell: CompletionShell,
}

/// Arguments for `xedeek chat [prompt]`.
#[derive(Args, Debug, Clone, PartialEq, Eq)]
pub struct ChatArgs {
    /// Prompt text (if omitted and stdin is piped, reads from stdin).
    pub prompt: Option<String>,
}

/// Arguments for `xedeek tui [--base-url <URL>] [--model <NAME>]`.
#[derive(Args, Debug, Clone, PartialEq, Eq)]
pub struct TuiArgs {
    /// Optional OpenAI server base URL override (defaults to daemon.json `http://<host>:<port>`).
    #[arg(long)]
    pub base_url: Option<String>,
    /// Optional initial model ID override (switches active model or targets this model in requests).
    #[arg(long)]
    pub model: Option<String>,
}

/// Subcommands under `xedeek bench`.
#[derive(Subcommand, Debug, Clone, PartialEq)]
pub enum BenchSubcommand {
    /// Run a native zero-Python online concurrency benchmark against an OpenAI-compatible server.
    Serve(BenchServeArgs),
}

/// Arguments for `xedeek bench`.
#[derive(Args, Debug, Clone, PartialEq)]
#[expect(
    clippy::struct_excessive_bools,
    reason = "clap Args struct with four independent CLI flags (--verify-golden, --profile-ops, --mock-engine, --zero-host-kv)"
)]
#[command(args_conflicts_with_subcommands = true)]
pub struct BenchArgs {
    /// Optional subcommand (e.g. `xedeek bench serve` for online HTTP/SSE benchmarking).
    #[command(subcommand)]
    pub subcommand: Option<BenchSubcommand>,
    /// Registered model ID from `models.json` or direct path to a HuggingFace Safetensors directory / `.gguf` checkpoint.
    pub model: Option<String>,
    /// Model weight policy (`native`, `w4`, `q8`).
    #[arg(long)]
    pub weight_precision: Option<xedeek_core::model_registry::WeightPrecision>,
    /// Online dense-projection quantization mode for WideResidual (`NemoChonk`) models (`q8_0`, `w4a16_g128`, `w4a16_g128_conservative`).
    #[arg(long)]
    pub dense_quant: Option<xedeek_core::DenseQuantMode>,
    /// Comma-separated prefill prompt lengths (default: `512,4096`).
    #[arg(long = "pp", visible_alias = "prefill", value_delimiter = ',')]
    pub prefill: Vec<usize>,
    /// Comma-separated decode step counts (default: `32,128`).
    #[arg(long = "tg", visible_alias = "gen", value_delimiter = ',')]
    pub gen: Vec<usize>,
    /// Comma-separated KV context-depth sweep lengths for decode (e.g. `0,512,4096`).
    #[arg(long, value_delimiter = ',')]
    pub depth: Vec<usize>,
    /// Number of unmeasured warmup runs per sweep point (default: `1`).
    #[arg(long, default_value_t = 1)]
    pub warmup: usize,
    /// Number of measured repetitions aggregated per sweep point (default: `3`).
    #[arg(long, visible_alias = "reps", default_value_t = 3)]
    pub repetitions: usize,
    /// Prefix-cache mode: `cold` (default, uniquely salted prompts) or `warm` (reused prompts).
    #[arg(long, value_enum, default_value_t = CacheMode::Cold)]
    pub cache_mode: CacheMode,
    /// Output format (`table`, `markdown`, or `json`; defaults to `table`, or `json` when global `--json` is passed).
    #[arg(long, value_enum)]
    pub format: Option<BenchOutputFormat>,
    /// Write the structured schema-v2 JSON benchmark report to this file path.
    #[arg(long)]
    pub json_out: Option<PathBuf>,
    /// Deterministic PRNG seed for synthetic prompt generation.
    #[arg(long, default_value_t = 42)]
    pub seed: u64,
    /// Run a short greedy determinism check and include `golden_tokens` in JSON output.
    #[arg(long)]
    pub verify_golden: bool,
    /// Capture true GPU hardware timestamp per-op waterfall (`M=1` decode) and measured D2D bandwidth.
    #[arg(long)]
    pub profile_ops: bool,
    /// Optional PLE N-gram table mode (`bf16` zero-copy mmap default, or `q8`/`w4` in-RAM compression).
    #[arg(long, value_enum)]
    pub ple_quant: Option<PleQuantArg>,
    /// Optional context length override.
    #[arg(long)]
    pub max_ctx: Option<usize>,
    /// Optional continuous-batching concurrency override (`1..=8`).
    #[arg(long, value_parser = clap::value_parser!(u8).range(1..=8))]
    pub max_batch_size: Option<u8>,
    /// Optional GPU VRAM cap override in GiB (e.g. `15.375` for 15744 MiB calibrated cap).
    #[arg(long)]
    pub vram_cap_gb: Option<f64>,
    /// Use the deterministic mock engine (skips GPU and daemon conflict check).
    #[arg(long)]
    pub mock_engine: bool,
    /// Enable zero-Host-USM direct-to-NVMe cold KV spilling (`0 B` Host-USM KV cache).
    #[arg(long)]
    pub zero_host_kv: bool,
    /// Target Intel GPU device (`auto`, numeric index like `0`/`1`, or render node like `/dev/dri/renderD129`; overrides `XEDEEK_GPU_DEVICE`).
    #[arg(long, value_name = "INDEX|PATH")]
    pub device: Option<String>,
    /// Optional `DC-Box` sparse KV overrides (`--dc-box`, `--dc-box-min-ctx`, `--dc-box-top-k`).
    #[command(flatten)]
    pub dc_box: DcBoxCliArgs,
}

pub(crate) const fn resolve_bench_format(
    explicit: Option<BenchOutputFormat>,
    global_json: bool,
) -> BenchOutputFormat {
    match (explicit, global_json) {
        (Some(fmt), _) => fmt,
        (None, true) => BenchOutputFormat::Json,
        (None, false) => BenchOutputFormat::Table,
    }
}

impl BenchArgs {
    pub(crate) fn apply_model_overrides(&self, spec: &mut xedeek_core::ModelSpec) {
        spec.max_ctx = self.max_ctx.or(spec.max_ctx).or_else(|| {
            let max_pp = self.effective_prefill().into_iter().max().unwrap_or(4096);
            let max_depth = self.effective_depth().iter().copied().max().unwrap_or(0);
            let max_tg = self.effective_gen().into_iter().max().unwrap_or(128);
            Some((max_pp + 256).max(max_depth + max_tg + 64).max(4096))
        });
        spec.weight_precision = self.weight_precision.or(spec.weight_precision);
        spec.dense_quant = self.dense_quant.or(spec.dense_quant);
        if let Some(q) = self.ple_quant {
            spec.ple_quant = Some(q.as_str().to_owned());
        }
        spec.max_batch_size = self.max_batch_size.map(usize::from).or(spec.max_batch_size);
        spec.vram_cap_gb = self.vram_cap_gb.or(spec.vram_cap_gb);
        if self.zero_host_kv {
            spec.zero_host_kv = Some(true);
        }
        spec.dc_box = self.dc_box.merge_into(spec.dc_box);
    }

    /// Effective prefill lengths to sweep (defaults to `[512, 4096]`).
    #[must_use]
    pub fn effective_prefill(&self) -> Vec<usize> {
        if self.prefill.is_empty() {
            vec![512, 4096]
        } else {
            self.prefill.clone()
        }
    }

    /// Effective decode step counts to sweep (defaults to `[32, 128]`).
    #[must_use]
    pub fn effective_gen(&self) -> Vec<usize> {
        if self.gen.is_empty() {
            vec![32, 128]
        } else {
            self.gen.clone()
        }
    }

    /// Configured KV context-depth sweep points (empty = default single depth).
    #[must_use]
    pub fn effective_depth(&self) -> &[usize] {
        &self.depth
    }

    /// Resolves effective output format (`--format` > global `--json` > `table`).
    #[must_use]
    pub const fn effective_format(&self, global_json: bool) -> BenchOutputFormat {
        resolve_bench_format(self.format, global_json)
    }
}

/// Shared OpenAI server target, auth, timeout, concurrency, PID, and `--json-out` flags
/// flattened into `xedeek bench serve` and `xedeek qualify`.
#[derive(Args, Debug, Clone, PartialEq)]
pub struct ServerTargetArgs {
    /// OpenAI-compatible server base URL (e.g. `http://127.0.0.1:8080`).
    #[arg(long, visible_alias = "url", default_value = "http://127.0.0.1:8080")]
    pub base_url: String,
    /// Served model identifier passed in `/v1/chat/completions`.
    #[arg(long)]
    pub model: String,
    /// Concurrent in-flight worker slots (`1..=16`, default `1`).
    #[arg(long, default_value_t = 1, value_parser = clap::value_parser!(u8).range(1..=16))]
    pub concurrency: u8,
    /// Optional server PID for peak Linux DRM VRAM/GTT + `VmRSS` sampling.
    #[arg(long, visible_alias = "pid")]
    pub server_pid: Option<u32>,
    /// Per-request HTTP timeout in seconds (default `600`).
    #[arg(long, default_value_t = 600.0)]
    pub timeout: f64,
    /// Optional Bearer API key for authenticated OpenAI endpoints.
    #[arg(long)]
    pub api_key: Option<String>,
    /// Write the structured schema-v2 JSON report to this file path.
    #[arg(long)]
    pub json_out: Option<PathBuf>,
}

/// Arguments for `xedeek bench serve`.
#[derive(Args, Debug, Clone, PartialEq)]
pub struct BenchServeArgs {
    /// Shared OpenAI server connection, auth, timeout, concurrency, PID, and `--json-out` flags.
    #[command(flatten)]
    pub target: ServerTargetArgs,
    /// Target input prompt length in approximate tokens (default `512`).
    #[arg(long, default_value_t = 512)]
    pub isl: usize,
    /// Target output length (`max_tokens`, default `128`).
    #[arg(long, default_value_t = 128)]
    pub osl: usize,
    /// Number of measured prompt chains/conversations (default `8`).
    #[arg(long, default_value_t = 8)]
    pub prompts: usize,
    /// Number of unmeasured warmup requests executed before timing starts (default `1`).
    #[arg(long, default_value_t = 1)]
    pub warmup: usize,
    /// Turns per conversation sharing a common system prefix + history (default `1`).
    #[arg(long, default_value_t = 1)]
    pub multi_turn: usize,
    /// Pass `"ignore_eos": true` in request JSON so decode runs to exact `--osl` (default `true`).
    #[arg(long, default_value_t = true, num_args = 0..=1, default_missing_value = "true", action = clap::ArgAction::Set)]
    pub ignore_eos: bool,
    /// Deterministic PRNG seed for synthetic prompt generation.
    #[arg(long, default_value_t = 42)]
    pub seed: u64,
    /// Output format (`table`, `markdown`, or `json`; defaults to `table`, or `json` when global `--json` is passed).
    #[arg(long, value_enum)]
    pub format: Option<BenchOutputFormat>,
}

impl BenchServeArgs {
    /// Resolves effective output format (`--format` > global `--json` > `table`).
    #[must_use]
    pub const fn effective_format(&self, global_json: bool) -> BenchOutputFormat {
        resolve_bench_format(self.format, global_json)
    }
}

/// Arguments for `xedeek doctor`.
#[derive(Args, Debug, Clone, PartialEq, Eq)]
pub struct DoctorArgs {
    /// Run live CPU/GPU roofline probes + VRAM calibration and save `hardware_profile.json` and `calibration.json`.
    #[arg(long)]
    pub tune: bool,
    /// Run `--tune` even when the daemon currently has a model loaded on GPU.
    #[arg(long)]
    pub force: bool,
    /// Target Intel GPU device (`auto`, numeric index like `0`/`1`, or render node like `/dev/dri/renderD129`; overrides `XEDEEK_GPU_DEVICE`).
    #[arg(long, value_name = "INDEX|PATH")]
    pub device: Option<String>,
}

/// Arguments for `xedeek qualify`.
#[derive(Args, Debug, Clone, PartialEq)]
pub struct QualifyArgs {
    /// Shared OpenAI server connection, auth, timeout, concurrency, PID, and `--json-out` flags.
    #[command(flatten)]
    pub target: ServerTargetArgs,
    /// Optional path to a custom `prompts.json` panel (defaults to embedded `bench/prompts.json`).
    #[arg(long)]
    pub prompts: Option<PathBuf>,
    /// Target context tokens for the long-context needle retrieval gate.
    #[arg(long, default_value_t = 16_384)]
    pub needle_ctx: usize,
    /// Fail qualification (`MEMORY_CAP_EXCEEDED`) if peak DRM + RSS exceeds this GiB cap.
    #[arg(long)]
    pub memory_cap_gib: Option<f64>,
    /// Skip DRM VRAM/RSS memory sampling and cap checks even when `--server-pid` is provided.
    #[arg(long)]
    pub skip_vram_gate: bool,
    /// Use SSE streaming (`"stream": true`) for chat completion gates instead of non-streaming JSON.
    #[arg(long)]
    pub stream: bool,
}

/// Hidden arguments for `xedeek __runner`.
///
/// The [`crate::RunnerLaunchPayload`] JSON is delivered as a single newline-terminated
/// line on `stdin` rather than via argv (preventing `/proc/<pid>/cmdline` exposure).
#[derive(Args, Debug, Clone, PartialEq, Eq)]
pub struct RunnerArgs {
    /// Unix domain socket path to bind (`runner-<pid>-<gen>.sock`).
    #[arg(long)]
    pub socket: PathBuf,
    /// Logical model identifier being served.
    #[arg(long)]
    pub model_id: String,
    /// Use the deterministic mock engine instead of Level Zero GPU hardware.
    #[arg(long)]
    pub mock_engine: bool,
    /// Target Intel GPU device (`auto`, numeric index like `0`/`1`, or render node like `/dev/dri/renderD129`; overrides `XEDEEK_GPU_DEVICE`).
    #[arg(long, value_name = "INDEX|PATH")]
    pub device: Option<String>,
}

/// Validates an optional `--device` CLI flag (or `XEDEEK_GPU_DEVICE` env var) and registers it
/// as the process-wide default [`xedeek_gpu::GpuDeviceSelection`].
pub fn apply_cli_gpu_device(raw: Option<&str>) -> Result<Option<String>> {
    let parsed = match raw.map(str::trim).filter(|s| !s.is_empty()) {
        Some(val) => xedeek_gpu::GpuDeviceSelection::parse(val)
            .map_err(|e| anyhow::anyhow!("invalid --device `{val}`: {e}"))?,
        None => xedeek_gpu::GpuDeviceSelection::from_env()
            .map_err(|e| anyhow::anyhow!("invalid {}: {e}", xedeek_gpu::GPU_DEVICE_ENV_VAR))?,
    };
    let forwarded = parsed.as_cli_arg();
    if forwarded.is_some() {
        xedeek_gpu::set_default_gpu_device_selection(Some(parsed));
    }
    Ok(forwarded)
}

/// Parses a human duration string (`"30m"`, `"1h"`, `"1h 30m"`, `"1m30s"`, `"90s"`, `"45"`, `"0"`)
/// into whole seconds.
///
/// Accepts bare integer seconds as well as one or more `<amount><unit>` segments separated by
/// optional whitespace (`ns`, `us`/`µs`, `ms`, `s`/`sec`/`secs`, `m`/`min`/`mins`,
/// `h`/`hr`/`hrs`/`hour`/`hours`, `d`/`day`/`days`, `w`/`wk`/`week`/`weeks`).
///
/// # Errors
///
/// Returns an error if the string is empty, malformed, overflows [`Duration`], or represents a
/// non-zero sub-second duration that would silently truncate to `0` (disabling keep-alive).
pub fn parse_duration_secs(raw: &str) -> Result<u64> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        bail!("duration must not be empty");
    }
    if let Ok(secs) = trimmed.parse::<u64>() {
        return Ok(secs);
    }
    let (mut total, mut rest) = (Duration::ZERO, trimmed);
    while !rest.is_empty() {
        let d_end = rest
            .find(|c: char| !c.is_ascii_digit())
            .unwrap_or(rest.len());
        if d_end == 0 {
            bail!("invalid duration '{trimmed}': expected digits near '{rest}'");
        }
        let val: u64 = rest[..d_end]
            .parse()
            .map_err(|_| anyhow::anyhow!("invalid duration '{trimmed}': integer overflow"))?;
        rest = rest[d_end..].trim_start();
        let u_end = rest
            .find(|c: char| c.is_ascii_digit() || c.is_whitespace())
            .unwrap_or(rest.len());
        if u_end == 0 {
            bail!("invalid duration '{trimmed}': missing time unit after '{val}'");
        }
        let seg = match &rest[..u_end] {
            "ns" | "nsec" | "nsecs" | "nanosecond" | "nanoseconds" => Duration::from_nanos(val),
            "us" | "µs" | "μs" | "usec" | "usecs" | "microsecond" | "microseconds" => {
                Duration::from_micros(val)
            }
            "ms" | "msec" | "msecs" | "millisecond" | "milliseconds" => Duration::from_millis(val),
            unit => {
                let scale = match unit {
                    "s" | "sec" | "secs" | "second" | "seconds" => 1,
                    "m" | "min" | "mins" | "minute" | "minutes" => 60,
                    "h" | "hr" | "hrs" | "hour" | "hours" => 3_600,
                    "d" | "day" | "days" => 86_400,
                    "w" | "wk" | "wks" | "week" | "weeks" => 604_800,
                    other => bail!("invalid duration '{trimmed}': unknown unit '{other}'"),
                };
                val.checked_mul(scale)
                    .map(Duration::from_secs)
                    .ok_or_else(|| anyhow::anyhow!("invalid duration '{trimmed}': overflow"))?
            }
        };
        total = total
            .checked_add(seg)
            .ok_or_else(|| anyhow::anyhow!("invalid duration '{trimmed}': total overflow"))?;
        rest = rest[u_end..].trim_start();
    }
    if !total.is_zero() && total.as_secs() == 0 {
        bail!("duration '{trimmed}' must be at least 1s (or 0 to disable)");
    }
    Ok(total.as_secs())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_duration_suffixes() {
        assert_eq!(parse_duration_secs("0").unwrap(), 0);
        assert_eq!(parse_duration_secs("0s").unwrap(), 0);
        assert_eq!(parse_duration_secs("0ms").unwrap(), 0);
        assert_eq!(parse_duration_secs("45").unwrap(), 45);
        assert_eq!(parse_duration_secs("90s").unwrap(), 90);
        assert_eq!(parse_duration_secs("30m").unwrap(), 1800);
        assert_eq!(parse_duration_secs("2h").unwrap(), 7200);
        assert_eq!(parse_duration_secs("1d").unwrap(), 86_400);
        assert_eq!(parse_duration_secs("1w").unwrap(), 604_800);
        assert_eq!(parse_duration_secs("1h 30m").unwrap(), 5400);
        assert_eq!(parse_duration_secs("1m30s").unwrap(), 90);
        assert_eq!(parse_duration_secs("1000ms").unwrap(), 1);
        assert_eq!(parse_duration_secs("2 min 5 sec").unwrap(), 125);
        assert!(parse_duration_secs("500ms").is_err());
        assert!(parse_duration_secs("1ns").is_err());
        assert!(parse_duration_secs("999us").is_err());
        assert!(parse_duration_secs("").is_err());
        assert!(parse_duration_secs("   ").is_err());
        assert!(parse_duration_secs("10x").is_err());
        assert!(parse_duration_secs("-5m").is_err());
        assert!(parse_duration_secs("1h 30").is_err());
        assert!(parse_duration_secs("99999999999999999999d").is_err());
    }

    #[test]
    fn parses_bench_ple_quant_and_rejects_removed_convert_commands() {
        let bench = Cli::try_parse_from(["xedeek", "bench", "qwen4-35b-a3b", "--ple-quant", "q8"])
            .expect("parse bench with --ple-quant");
        let Command::Bench(args) = bench.command else {
            panic!("expected Bench command");
        };
        assert_eq!(args.ple_quant, Some(PleQuantArg::Q8));
        assert!(Cli::try_parse_from(["xedeek", "convert", "qwen3"]).is_err());
        assert!(Cli::try_parse_from(["xedeek", "verify", "model.bin"]).is_err());
        assert!(Cli::try_parse_from(["xedeek", "repack", "a", "b"]).is_err());
        assert!(Cli::try_parse_from(["xedeek", "pull", "Qwen/Qwen3-8B", "--precompile"]).is_err());
    }

    #[test]
    fn parses_zero_host_kv_flag_across_use_bench_and_daemon_run() {
        let Command::Use(use_args) =
            Cli::try_parse_from(["xedeek", "use", "qwen4-35b-a3b", "--zero-host-kv"])
                .expect("parse use --zero-host-kv")
                .command
        else {
            panic!("expected Use command");
        };
        assert!(use_args.zero_host_kv);
        assert_eq!(use_args.zero_host_kv_override(), Some(true));

        let Command::Bench(bench_args) =
            Cli::try_parse_from(["xedeek", "bench", "qwen4-35b-a3b", "--zero-host-kv"])
                .expect("parse bench --zero-host-kv")
                .command
        else {
            panic!("expected Bench command");
        };
        assert!(bench_args.zero_host_kv);
        let mut spec = xedeek_core::ModelSpec::new("qwen4-35b-a3b");
        bench_args.apply_model_overrides(&mut spec);
        assert_eq!(spec.zero_host_kv, Some(true));

        let Command::Daemon {
            action: DaemonAction::Run(run_args),
        } = Cli::try_parse_from(["xedeek", "daemon", "run", "--zero-host-kv"])
            .expect("parse daemon run --zero-host-kv")
            .command
        else {
            panic!("expected Daemon::Run command");
        };
        assert!(run_args.zero_host_kv);
    }

    #[test]
    fn parses_dc_box_flags_and_precedence_across_use_bench_and_daemon_run() {
        let Command::Use(use_default) =
            Cli::try_parse_from(["xedeek", "use", "qwen4-35b-a3b", "--dc-box"])
                .expect("parse use --dc-box")
                .command
        else {
            panic!("expected Use command");
        };
        assert_eq!(
            use_default.dc_box.override_config().unwrap(),
            Some(DcBoxConfig::default())
        );

        let Command::Use(use_tuned) = Cli::try_parse_from([
            "xedeek",
            "use",
            "qwen4-35b-a3b",
            "--dc-box-min-ctx",
            "8192",
            "--dc-box-top-k",
            "24",
        ])
        .expect("parse use --dc-box-min-ctx --dc-box-top-k")
        .command
        else {
            panic!("expected Use command");
        };
        assert_eq!(
            use_tuned.dc_box.override_config().unwrap(),
            Some(DcBoxConfig {
                min_context_tokens: 8192,
                top_k_ub: 24,
                top_k_mid: 24,
                ..DcBoxConfig::default()
            })
        );

        let Command::Bench(bench_top_k) =
            Cli::try_parse_from(["xedeek", "bench", "qwen4-35b-a3b", "--dc-box-top-k", "32"])
                .expect("parse bench --dc-box-top-k")
                .command
        else {
            panic!("expected Bench command");
        };
        let mut spec = xedeek_core::ModelSpec {
            dc_box: Some(DcBoxConfig {
                min_context_tokens: 16_384,
                sink_pages: 2,
                ..DcBoxConfig::default()
            }),
            ..xedeek_core::ModelSpec::new("qwen4-35b-a3b")
        };
        bench_top_k.apply_model_overrides(&mut spec);
        assert_eq!(
            spec.dc_box,
            Some(DcBoxConfig {
                min_context_tokens: 16_384,
                sink_pages: 2,
                top_k_ub: 32,
                top_k_mid: 32,
                ..DcBoxConfig::default()
            })
        );

        let Command::Daemon {
            action: DaemonAction::Run(run_args),
        } = Cli::try_parse_from(["xedeek", "daemon", "run", "--dc-box-min-ctx", "12288"])
            .expect("parse daemon run --dc-box-min-ctx")
            .command
        else {
            panic!("expected Daemon::Run command");
        };
        assert_eq!(
            run_args.dc_box.override_config().unwrap(),
            Some(DcBoxConfig {
                min_context_tokens: 12_288,
                ..DcBoxConfig::default()
            })
        );

        let Command::Use(invalid_zero) =
            Cli::try_parse_from(["xedeek", "use", "qwen4-35b-a3b", "--dc-box-top-k", "0"])
                .expect("parse use --dc-box-top-k 0")
                .command
        else {
            panic!("expected Use command");
        };
        assert!(invalid_zero.dc_box.override_config().is_err());
    }

    #[test]
    fn parses_bench_dense_quant_and_applies_model_override() {
        let Command::Bench(bench_w4) = Cli::try_parse_from([
            "xedeek",
            "bench",
            "nemochonk-nano",
            "--weight-precision",
            "q8",
            "--dense-quant",
            "w4a16_g128",
        ])
        .expect("parse bench --dense-quant w4a16_g128")
        .command
        else {
            panic!("expected Bench command");
        };
        assert_eq!(
            bench_w4.dense_quant,
            Some(xedeek_core::DenseQuantMode::W4A16G128)
        );
        let mut spec = xedeek_core::ModelSpec::new("nemochonk-nano");
        bench_w4.apply_model_overrides(&mut spec);
        assert_eq!(
            spec.dense_quant,
            Some(xedeek_core::DenseQuantMode::W4A16G128)
        );

        let Command::Bench(bench_cons) = Cli::try_parse_from([
            "xedeek",
            "bench",
            "nemochonk-nano",
            "--dense-quant",
            "w4a16-conservative",
        ])
        .expect("parse bench --dense-quant w4a16-conservative")
        .command
        else {
            panic!("expected Bench command");
        };
        assert_eq!(
            bench_cons.dense_quant,
            Some(xedeek_core::DenseQuantMode::W4A16G128Conservative)
        );
        assert!(Cli::try_parse_from([
            "xedeek",
            "bench",
            "nemochonk-nano",
            "--dense-quant",
            "invalid"
        ])
        .is_err());
    }

    #[test]
    fn parses_gpu_device_flag_across_daemon_bench_doctor_and_runner() {
        let Command::Daemon {
            action: DaemonAction::Run(run_args),
        } = Cli::try_parse_from(["xedeek", "daemon", "run", "--device", "/dev/dri/renderD129"])
            .expect("daemon run --device")
            .command
        else {
            panic!("expected Daemon::Run");
        };
        assert_eq!(run_args.device.as_deref(), Some("/dev/dri/renderD129"));

        let Command::Bench(bench_args) =
            Cli::try_parse_from(["xedeek", "bench", "qwen4", "--device", "1"])
                .expect("bench --device")
                .command
        else {
            panic!("expected Bench");
        };
        assert_eq!(bench_args.device.as_deref(), Some("1"));

        let Command::Doctor(doc_args) =
            Cli::try_parse_from(["xedeek", "doctor", "--device", "renderD128"])
                .expect("doctor --device")
                .command
        else {
            panic!("expected Doctor");
        };
        assert_eq!(doc_args.device.as_deref(), Some("renderD128"));

        let Command::Runner(runner_args) = Cli::try_parse_from([
            "xedeek",
            "__runner",
            "--socket",
            "/tmp/r.sock",
            "--model-id",
            "m",
            "--device",
            "0",
        ])
        .expect("__runner --device")
        .command
        else {
            panic!("expected Runner");
        };
        assert_eq!(runner_args.device.as_deref(), Some("0"));
    }
}
