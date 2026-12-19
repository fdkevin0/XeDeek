# CLI Workflows

## Pull & XDG Precedence

`xedeek pull <hf-repo> [--name <alias> | --no-register]` honors `HF_ENDPOINT`, `HF_TOKEN`/`HUGGING_FACE_HUB_TOKEN`, `--modelscope`, and registers `$XDG_CONFIG_HOME/xedeek/models.json` ([example](../examples/models.json.example), [schema](../schemas/models.schema.json); global `--json` on all subcommands; tokenizer, CPU ViT, and embedded MTP auto-detect, `--no-spec` disables).

Relative path order: `XEDEEK_MODELS_DIR` → `daemon.json.models_dir` → `$XDG_DATA_HOME/xedeek/models` (`~/.local/share/xedeek/models`).

## Daemon & HTTP API

`xedeek status` shows progress during a load or drain. Each shutdown request has a three-second deadline. After the request returns, the supervisor allows up to ten seconds for the process to exit. A timeout during graceful shutdown triggers one forced attempt with the same limits. A new model can load only after the supervisor confirms the previous runner has exited.

```bash
xedeek daemon install --host 127.0.0.1 --port 8080 --install-bin --enable-linger
xedeek daemon logs -f | status | ls | use <name> [--no-spec --max-ctx 65536 --save] | unload
```

- `POST /v1/chat/completions`, `POST /v1/completions`, `GET /v1/models` (SSE, tools, `image_url`, `logprobs<=20`, `json_schema`, `include_usage`, `ignore_eos`)
- `GET /health`, `GET /ready` (`503` on `fail_fast_on_full`), `GET /metrics`, `GET /api/metrics`, `GET /dashboard`

A full SSE output queue cancels only the slow request. Clients receive `stream_capacity_exceeded` followed by `[DONE]`. Unloading a model cancels unfinished streams with `server_shutting_down`.

## Bench & Qualify

```bash
xedeek bench qwen4-35b-a3b --pp 512,4096 --tg 32,128 --depth 0,512,4096 --cache-mode cold --format markdown
xedeek bench serve --model qwen4-35b-a3b --base-url http://127.0.0.1:8080 --concurrency 1 --isl 512 --osl 128 --ignore-eos
xedeek qualify --base-url http://127.0.0.1:8080 --model qwen4-35b-a3b --needle-ctx 16384
```

### Qwen4 MTP checks

Set `XEDEEK_TEST_MODEL_DIR` to the directory containing `qwen4-35b-a3b` and `XEDEEK_KERNELS_DIR` to the matching A770 pack. Run the GPU checks serially.

```bash
cargo test --release -p xedeek-engine --lib q8_verify_rows -- --ignored
cargo test --release -p xedeek-engine --lib mtp_streams -- --ignored
cargo test --release -p xedeek-engine --lib mtp_resumes -- --ignored
cargo test --release -p xedeek-engine --test mtp_live qwen4_mtp_live_parity_and_acceptance -- --ignored --nocapture
```

The first three checks cover Q8 scores, first-token sampling with prefix caching, and recovery after draft KV exhaustion. The last run reports the first differing token and the actual K histogram under adaptive placement. It keeps the four original ID sequences and adds two prompts encoded with the model tokenizer. Read the parity column separately from the test exit status.

## Optional Python (`tools/`)

```bash
python3 tools/quantize_autoround.py --model Qwen/Qwen4-35B-A3B --preset w3gu-w4dn --output-dir ./out --offload-dir ./offload
uv run --frozen python tools/run_lm_eval.py --model qwen4-35b-a3b --tasks gsm8k --limit 100
```
