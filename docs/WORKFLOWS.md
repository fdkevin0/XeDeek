# CLI Workflows

## Pull & XDG Precedence

`xedeek pull <hf-repo>[:<quant>] [--quant <tag> | --file <glob>] [--name <alias> | --no-register]` honors `HF_ENDPOINT`, `HF_TOKEN`/`HUGGING_FACE_HUB_TOKEN`, `--modelscope`, selects single or split-shard GGUF quantizations (listing available quant tags on multi-quant GGUF repos when omitted), and registers `$XDG_CONFIG_HOME/xedeek/models.json` ([example](../examples/models.json.example), [schema](../schemas/models.schema.json); global `--json` on all subcommands; Safetensors or embedded GGUF tokenizer, CPU ViT, and compatible embedded MTP auto-detect, `--no-spec` disables).

Relative path order: `XEDEEK_MODELS_DIR` → `daemon.json.models_dir` → `$XDG_DATA_HOME/xedeek/models` (`~/.local/share/xedeek/models`).

## Weight precision

Omitting `weight_precision` selects `native` (`auto` and `f16` also alias to `native`). XeDeek repacks supported prequantized projections without requantizing and runs remaining floating projections (including BF16) in FP16 using the updated kernel pack. Pass `--weight-precision` to `use` (with optional `--save` to persist in [models.json](../examples/models.json.example)) or `bench`. KV cache (`kv_quant`) and PLE table storage (`ple_quant`) are independent; prefix caches distinguish weight policies.

| Backend | Supported policies | Notes |
| --- | --- | --- |
| Qwen3 dense and compatible GQA-128 | `native`, `q8`, `w4` | Integer profiles use a Q8 output head. |
| Qwen3.5 dense GDN | `native`, `w4` | `w4` includes the output head. |
| Qwen3 hybrid MoE, Qwen4 and Flash-Next | `native`, `w4` | `native` requires packed routed experts; `w4` uses Q8 floating head and DHC. |
| GPT-OSS, NemoChonk and MLA | `q8` | Explicit `q8` required. |
| Inkling | `w4` | Explicit `w4` required. |

Unsupported policies are rejected at load time. DFlash2, EAGLE-3 and Qwen4 MTP require explicit `weight_precision: w4`; automatic draft activation is disabled under `native` (remove `spec_enabled: true` or pass `--no-spec` to run the target alone).

```bash
xedeek use qwen4-35b-a3b --weight-precision w4 --spec --save
xedeek bench qwen3-0.6b --weight-precision q8 --pp 512 --tg 64 --depth 0 --repetitions 6
xedeek qualify --model qwen3-0.6b --needle-ctx 16384 --json-out result.json
```

For reproducible A/B runs, copy `bench/prompts.json`, set integer `needle_config.run_id`, and pass `--prompts` with independent caches.

## Chat encoding

The model directory supplies generation defaults and chat metadata even when the registry overrides the tokenizer path. For Jinja, the loader reads `chat_template.jinja`, then the string in `tokenizer_config.json`, then `tokenizer-compat/chat_template.jinja`. MiniJinja renders the complete prompt before tokenization. Prefix checkpoints require an exact token match. To bound rendering work, Jinja probes only the system prefix, the history before the last turn and the newest explicit cache breakpoint.

The optional model registry field `chat_protocol` accepts `jinja`, `jinja_parts`, `deepseek_v3`, `inkling`, `qwen4`, `mistral5` or `harmony`. Without an override, Qwen4Tokenizer, Tekken v15 and Harmony's declared return token select native encoders. Inkling's declared sampling delimiter selects Jinja with Inkling output parsing. Qwen3VLProcessor selects structured Jinja content. Other templates receive concatenated text by default. Set `"chat_protocol": "jinja_parts"` for templates that expect lists of text and image parts. Set `"chat_protocol": "deepseek_v3"` for DeepSeek-V3 templates that concatenate raw JSON argument strings and require null assistant content for tool calls. A checkpoint without a recognized protocol or template supports text completions only.

Use `reasoning_effort` for native encoding. With thinking disabled/enabled and no explicit effort, Qwen4 uses off/high, Mistral5 low/high and Harmony low/medium. Only native encoders reuse verified assistant segments.

For tokenizer parity, put each checkpoint's tokenizer and metadata under `$XEDEEK_TEST_MODEL_DIR/<model key>` using keys from `benchmarks/matrix.json`. The fixtures in `crates/xedeek-hf/tests/fixtures/chat` record IDs from Jinja2 with Hugging Face tokenizers 0.22.2, Qwen4's encoding script with tiktoken, mistral-common 2.0.0rc1 and openai-harmony 0.0.8. Place the DeepSeek-V3 tokenizer files under `deepseek/` for the additional tool history check. No weights are required.

```bash
cargo test --locked -p xedeek-hf --features tokenizer --test chat_live -- --ignored --test-threads=3
cargo test --locked -p xedeek-server --test chat_protocols_e2e -- --include-ignored
```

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

### Verify an A770 release pair

Build the executable and kernel pack from the same clean revision. Keep both files and the checksum manifest together for upgrades and rollbacks. The verification kernels use new W4 specializations that can be resolved lazily after a successful model load.

```bash
stage=$(mktemp -d)
git rev-parse HEAD > "$stage/revision"
just build
cp "${CARGO_TARGET_DIR:-target}/release/xedeek" "$stage/"
export XEDEEK_KERNELS_DIR="$stage/xedeek_acm_g10.zebin_pack"
./scripts/build_zebin_pack.sh --arch acm-g10 --out "$XEDEEK_KERNELS_DIR"
(cd "$stage" && sha256sum xedeek xedeek_acm_g10.zebin_pack revision > SHA256SUMS)
cargo test --locked --release -p xedeek-l0 --test zebin_pack_tests --test a770_live_zebin -- --include-ignored --test-threads=1
cargo test --locked --release -p xedeek-engine --test kernels_ext_smoke -- --include-ignored --test-threads=1
(cd "$stage" && sha256sum --check SHA256SUMS)
```

Run `--install-bin` from the verified staging directory if installing. It searches beside the invoking executable first and ignores `XEDEEK_KERNELS_DIR` when copying. Verify both installed checksums and the runtime pack path before serving traffic.

### Qwen4 MTP checks

Set `XEDEEK_TEST_MODEL_DIR` to the directory containing `qwen4-35b-a3b` with embedded MTP weights. Use the matching `XEDEEK_KERNELS_DIR` above.

```bash
cargo test --release -p xedeek-engine --lib q8_verify_rows -- --ignored
cargo test --release -p xedeek-engine --lib mtp_streams -- --ignored
cargo test --release -p xedeek-engine --lib mtp_resumes -- --ignored
cargo test --release -p xedeek-engine --lib target_verify::tests -- --ignored --test-threads=1
cargo test --release -p xedeek-engine --lib moving_an_active_expert -- --ignored
cargo test --release -p xedeek-engine --lib waterfilled_layers -- --ignored
cargo test --release -p xedeek-engine --test mtp_live qwen4_mtp_fixed_layout_parity -- --ignored --nocapture
cargo test --release -p xedeek-engine --test mtp_live qwen4_mtp_live_parity_and_acceptance -- --ignored --nocapture
cargo test --release -p xedeek-engine --test mtp_live qwen4_mtp_ab_k1_k2_k3_bilingual -- --ignored --nocapture
cargo test --release -p xedeek-engine --test mtp_live qwen4_cached_greedy -- --ignored --nocapture
```

The library checks cover Q8 scores, first-token sampling, draft KV exhaustion, partial acceptance and QSA boundaries. The swap check moves a selected expert from VRAM to host memory and back. It compares every FP32 logit after each move.

The fixed test pins 237 experts per layer and disables EPLB. The default-placement test interleaves greedy and MTP requests with EPLB enabled. Both retain the original four ID sequences and two tokenizer-generated prompts. Each checks every ID and length, then repeats ordinary greedy in reverse order. The bilingual test exercises K=1, 2, 3 and adaptive K under EPLB across five English, Rust and Chinese prompts. A first difference fails the test.

The prefix test uses an isolated temporary directory for the NVMe store. It checks every logit for a partial L1 hit, verifies exact L2 and L1 hits with drafting resumed, then reloads the runner. The first 600 tokens are saved without any prefix hints. A 674-token follow-up must reuse the automatic 512-token snapshot even when the longer 600-token match exists.

For an external draft, also place the Qwen4 DFlash2 weights in `qwen4-35b-a3b-dflash2` under the same model root. This test compares output with disk caching off and on for the same 520-token prompt. A snapshot at 512 would shorten the 64-row auxiliary tail to eight rows.

```sh
cargo test --release -p xedeek-engine --test dflash2_live qwen4_dflash2 -- --ignored
```

Use the paired kernel pack and enough system RAM for the default in-memory expert plan. The mixed Qwen4 path runs W3 gate/up and W4 down on the GPU across both host and device slots. A stale pack fails at load time. Disk-backed expert banks and CPU-only layers retain CPU offload, and these placement checks do not establish parity for that configuration.

## Optional Python (`tools/`)

```bash
python3 tools/quantize_autoround.py --model Qwen/Qwen4-35B-A3B --preset w3gu-w4dn --output-dir ./out --offload-dir ./offload
uv run --frozen python tools/run_lm_eval.py --model qwen4-35b-a3b --tasks gsm8k --limit 100
```
