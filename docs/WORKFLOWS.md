# CLI Workflows

Single `xedeek` binary (zero Python deps; global `--json`).

## 1. Pull & XDG Store

`xedeek pull <hf-repo> [--name <alias> | --no-register]` saves HF Safetensors to `<models_dir>/<name>/` and registers `$XDG_CONFIG_HOME/xedeek/models.json` (honors `HF_ENDPOINT`, `HF_TOKEN`/`HUGGING_FACE_HUB_TOKEN`, `--modelscope`).

```bash
xedeek pull fdkevin/Qwen4-35B-A3B-W3GuW4Dn-AutoRound --name qwen4-35b-a3b
```

Relative path precedence: `XEDEEK_MODELS_DIR` → `daemon.json.models_dir` → `$XDG_DATA_HOME/xedeek/models` (`~/.local/share/xedeek/models`).

## 2. Daemon & HTTP API

```bash
xedeek doctor --tune && xedeek daemon install --host 127.0.0.1 --port 8080 --install-bin --enable-linger
xedeek daemon start && xedeek daemon logs -f
xedeek status | ls | use <name> [--no-spec --max-ctx 65536 --save] | chat "prompt" | tui | unload
```

- `POST /v1/chat/completions`, `POST /v1/completions`, `GET /v1/models` (SSE, tools, `image_url`, `logprobs<=20`, `json_schema`, `include_usage`, `ignore_eos`)
- `GET /health`, `GET /ready` (`503` on `fail_fast_on_full`), `GET /metrics`, `GET /api/metrics`, `GET /dashboard`

## 3. Bench & Qualify

```bash
xedeek bench qwen4-35b-a3b --pp 512,4096 --tg 32,128 --depth 0,512,4096 --warmup 1 --repetitions 3 --cache-mode cold --format markdown --json-out /tmp/bench.json
xedeek bench serve --model qwen4-35b-a3b --base-url http://127.0.0.1:8080 --concurrency 1 --isl 512 --osl 128 --prompts 8 --warmup 1 --ignore-eos --format markdown
xedeek qualify --base-url http://127.0.0.1:8080 --model qwen4-35b-a3b --needle-ctx 16384
```

See [BENCHMARKS.md](BENCHMARKS.md) & [MODELS.md](MODELS.md).

## 4. Optional Python (`tools/`)

```bash
# AutoRound (GPU: transformers>=5.0, auto-round>=0.18.0, torch)
python3 tools/quantize_autoround.py --model Qwen/Qwen4-35B-A3B --preset w3gu-w4dn \
  --output-dir ./out_w3gu_w4dn --offload-dir ./offload --batch-size 2 --gradient-accumulate-steps 4 --iters 200 --nsamples 128 --seqlen 2048

# lm-evaluation-harness via uvx
uv run --frozen python tools/run_lm_eval.py --base-url http://127.0.0.1:8080/v1/chat/completions --model qwen4-35b-a3b --tasks gsm8k --limit 100
```
