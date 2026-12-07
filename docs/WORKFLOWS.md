# CLI Workflows, Pulling & Quantization

Every end-user workflow runs in the single `xedeek` binary with zero Python runtime dependencies. All subcommands support global `--json` for machine-readable output.

## 1. Pull Models & XDG Store Layout

`xedeek pull <hf-repo>` downloads a standard HuggingFace Safetensors repo into `<models_dir>/<name>/` and registers a portable relative-path entry in `$XDG_CONFIG_HOME/xedeek/models.json` (honors `HF_ENDPOINT`, `HF_TOKEN` / `HUGGING_FACE_HUB_TOKEN`, and opt-in `--modelscope`):

```bash
xedeek pull fdkevin/Qwen4-35B-A3B-W3GuW4Dn-AutoRound --name qwen4-35b-a3b
xedeek pull z-lab/Qwen3-8B-DFlash-b16 --no-register
```

Options: `--name <ALIAS>`, `--hf-endpoint <URL>`, `--modelscope`, `--no-register`, `--force`, `--timeout <SECS>`.

Relative paths in `models.json` resolve via strict 3-tier precedence (absolute paths are preserved unchanged):

1. `XEDEEK_MODELS_DIR` (environment variable, when non-empty)
2. `models_dir` in `$XDG_CONFIG_HOME/xedeek/daemon.json` (when non-empty)
3. `$XDG_DATA_HOME/xedeek/models` (fallback: `~/.local/share/xedeek/models`)

## 2. Calibrate & Run the Background Daemon

```bash
# Check environment health and calibrate VRAM no-eviction cap + CPU/GPU dispatch
xedeek doctor
xedeek doctor --tune

# Install & start systemd user service (initializes ~/.config/xedeek/{daemon,models}.json)
xedeek daemon install --host 127.0.0.1 --port 8080 --install-bin --enable-linger
xedeek daemon start
xedeek daemon logs -f
```

Manage loaded models and run quick prompts against the daemon:

```bash
xedeek status                                   # alias: ps (daemon, model, VRAM, slots, TTL)
xedeek ls                                       # alias: models
xedeek use qwen4-35b-a3b                        # aliases: load, switch
xedeek use --no-spec --max-ctx 65536 --save     # update active model in-place and persist
xedeek chat "Explain Level Zero immediate command lists."   # alias: run (also reads stdin)
xedeek tui [--base-url http://127.0.0.1:8080] [--model <name>]  # interactive terminal workbench
xedeek unload                                   # alias: stop (zero-VRAM idle)
```

HTTP endpoints exposed by `xedeek daemon`:

- `POST /v1/chat/completions`, `POST /v1/completions`, `GET /v1/models` — OpenAI chat & raw completions (SSE streaming, tool calls, multimodal `image_url`, `logprobs`/`top_logprobs <= 20`, `response_format` `json_object`/`json_schema` via `llguidance`, `stream_options.include_usage`, `ignore_eos`)
- `GET /health`, `GET /ready` — liveness & capacity-aware readiness (`503` when full under `fail_fast_on_full`)
- `GET /metrics`, `GET /api/metrics`, `GET /dashboard` — OpenMetrics Prometheus scrape, JSON snapshot, and zero-CDN dashboard

## 3. Benchmark & Qualify (Pure Rust)

```bash
# Direct engine sweep (cold salted prompts, Markdown/JSON output, optional --ple-quant / --profile-ops)
xedeek bench qwen4-35b-a3b \
  --pp 512,4096 --tg 32,128 --depth 0,512,4096 \
  --warmup 1 --repetitions 3 --cache-mode cold --format markdown --json-out /tmp/bench.json

# Online concurrency sweep (client-side SSE TTFT/ITL/TPOT + /api/metrics provenance)
xedeek bench serve \
  --model qwen4-35b-a3b --base-url http://127.0.0.1:8080 \
  --concurrency 1 --isl 512 --osl 128 --prompts 8 --warmup 1 --ignore-eos --format markdown

# Live 5-gate qualification (load, chat, reasoning, tools, long-context needle + DRM VRAM/RSS)
xedeek qualify --base-url http://127.0.0.1:8080 --model qwen4-35b-a3b --needle-ctx 16384
```

See [docs/BENCHMARKS.md](BENCHMARKS.md) for measured results and [docs/MODELS.md](MODELS.md) for per-model configuration recipes.

## 4. Optional Python Tooling (Calibration & External Evals)

Optional developer scripts under `tools/` are never required to pull, benchmark, qualify, or serve models:

- **Intel AutoRound Self-Quantization (`tools/quantize_autoround.py`)**: Exports lossless standard HF AutoRound checkpoints (`--preset w3gu-w4dn` or `w4a16`; requires `transformers>=5.0`, `auto-round>=0.18.0`, `torch` on a calibration GPU):

  ```bash
  python3 tools/quantize_autoround.py --verify-env --output-dir ./out_w3gu_w4dn
  python3 tools/quantize_autoround.py \
    --model Qwen/Qwen4-35B-A3B --preset w3gu-w4dn \
    --output-dir ./out_w3gu_w4dn --offload-dir ./offload \
    --batch-size 2 --gradient-accumulate-steps 4 --iters 200 --nsamples 128 --seqlen 2048
  ```

- **Declarative Matrix & External Eval Wrappers (`tools/bench.py` & `lm-evaluation-harness`)**:

  ```bash
  uv run --frozen python tools/bench.py run --model qwen4-35b-a3b --host a770-16g-zen4 --layer all
  uv run --frozen python tools/bench.py render --write
  uv run --frozen python tools/bench.py check
  uv run --frozen python tools/run_lm_eval.py \
    --base-url http://127.0.0.1:8080/v1/chat/completions --model qwen4-35b-a3b --tasks gsm8k --limit 100
  ```
