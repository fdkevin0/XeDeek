# CLI Workflows

## Pull & Cache Precedence

`xedeek pull <hf-repo>[:<quant>] [--quant <tag> | --file <glob>] [--name <alias> | --no-register]` honors `HF_ENDPOINT`, `HF_TOKEN`/`HUGGING_FACE_HUB_TOKEN`, `--modelscope` / `ms:<org>/<repo>`, selects single or split-shard GGUF quantizations (listing available quant tags on multi-quant GGUF repos when omitted), and registers `$XDG_CONFIG_HOME/xedeek/models.json` ([example](../examples/models.json.example), [schema](../schemas/models.schema.json); global `--json` on all subcommands; Safetensors or embedded GGUF tokenizer, CPU ViT, and compatible embedded MTP auto-detect, `--no-spec` disables).

HuggingFace pulls write and zero-copy reuse the standard HuggingFace Hub cache layout (`models--<org>--<repo>/{blobs,refs,snapshots}/` with atomic `.incomplete` HTTP Range resume and relative symlinks), sharing snapshots seamlessly with `hf`, `transformers`, and `vLLM`:

- **HF Hub cache order**: `HUGGINGFACE_HUB_CACHE` → `$HF_HOME/hub` → `$XDG_CACHE_HOME/huggingface/hub` → `~/.cache/huggingface/hub`.
- **Legacy & ModelScope relative path order**: `XEDEEK_MODELS_DIR` → `daemon.json.models_dir` → `$XDG_DATA_HOME/xedeek/models` (`~/.local/share/xedeek/models`). Existing `models.json` records, explicit local paths, and legacy `$XDG_DATA_HOME/xedeek/models/` directories remain supported read-through.

## Weight precision ("What You Pull Is What You Run")

XeDeek runs checkpoints in their native precision without online lossy 4-bit or 3-bit RTN downgrade. Pre-quantized checkpoints (ModelOpt `NVFP4_G16+MXFP8` / `MIXED_PRECISION` `NVFP4+FP8`, `compressed-tensors` `mixed-precision` `NVFP4+FP8` with optional `MoNE` `mone_retained_experts.json` sparse expert maps, AutoRound `W4A16_G128` / `W3_GU_W4_DN`, `MXFP4_G32`, GPTQ, and GGUF `Q3_K_XXS`/`Q4_K_M`/`Q8_0`) run natively straight-through; floating attention/dense projections run in native `FP16` (or lossless 8-bit `Q8_0` only for architectures that require 8-bit dense kernels). Built-in official MTP and draft heads (`DFlash2`, `EAGLE-3`, Qwen4 native MTP — including current Hub GGUFs that already embed `blk.40.*` MTP weights natively; upstream `mtp-patch/` is only an in-place patcher for older pre-Dec 7 files) activate automatically without requiring W4 re-quantization (pass `--no-spec` or `"spec_enabled": false` to disable). Legacy `weight_precision` and `dense_quant` fields in existing `models.json` files are silently ignored on load and stripped on save. KV cache (`kv_quant`: `q8`/`q4`/`k8v4`) and PLE table storage (`ple_quant`) remain independently configurable.

```bash
xedeek use qwen4-35b-a3b --spec --save
xedeek bench qwen3-0.6b --pp 512 --tg 64 --depth 0 --repetitions 6
xedeek qualify --model qwen3-0.6b --needle-ctx 16384 --json-out result.json
```

For reproducible A/B runs, copy `bench/prompts.json`, set integer `needle_config.run_id`, and pass `--prompts` with independent caches.

## Chat encoding

The model directory supplies generation defaults and chat metadata even when the registry overrides the tokenizer path. For Jinja, the loader reads `chat_template.jinja`, then the string in `tokenizer_config.json`, then `tokenizer-compat/chat_template.jinja`. MiniJinja renders the complete prompt before tokenization. Prefix checkpoints require an exact token match. To bound rendering work, Jinja probes only the system prefix, the history before the last turn and the newest explicit cache breakpoint.

The optional model registry field `chat_protocol` accepts `jinja`, `jinja_parts`, `deepseek_v3`, `inkling`, `qwen4`, `mistral5` or `harmony`. Without an override, Qwen4Tokenizer, Tekken v15 and Harmony's declared return token select native encoders. Inkling's declared sampling delimiter selects Jinja with Inkling output parsing. Qwen3VLProcessor selects structured Jinja content. Other templates receive concatenated text by default. Set `"chat_protocol": "jinja_parts"` for templates that expect lists of text and image parts. Set `"chat_protocol": "deepseek_v3"` for DeepSeek-V3 templates that concatenate raw JSON argument strings and require null assistant content for tool calls. A checkpoint without a recognized protocol or template supports text completions only.

Use `reasoning_effort` for native encoding. With thinking disabled/enabled and no explicit effort, Qwen4 uses off/high, Mistral5 low/high and Harmony low/medium. Only native encoders reuse verified assistant segments.

For tokenizer parity, put each checkpoint's tokenizer and metadata under `$XEDEEK_TEST_MODEL_DIR/<model key>` using keys from `benchmarks/matrix.json`. The fixtures in `crates/xedeek-frontend/tests/fixtures/chat` record IDs from Jinja2 with Hugging Face tokenizers 0.22.2, Qwen4's encoding script with tiktoken, mistral-common 2.0.0rc1 and openai-harmony 0.0.8. Place the DeepSeek-V3 tokenizer files under `deepseek/` for the additional tool history check. No weights are required.

```bash
cargo test --locked -p xedeek-frontend --features tokenizer --test chat_live -- --ignored --test-threads=3
cargo test --locked -p xedeek-server --test chat_protocols_e2e -- --include-ignored
```

## Daemon & HTTP API

`xedeek status` shows progress during a load or drain. Each shutdown request has a three-second deadline. After the request returns, the supervisor allows up to ten seconds for the process to exit. A timeout during graceful shutdown triggers one forced attempt with the same limits. A new model can load only after the supervisor confirms the previous runner has exited.

```bash
xedeek daemon install --host 127.0.0.1 --port 8080 --install-bin --enable-linger
xedeek daemon logs -f | status | ls | use <name> [--no-spec --max-ctx 65536 --save] | unload
```

- `POST /v1/responses` (OpenAI Responses API / Codex compatibility: string & structured `input` items, `instructions`, `tools` / `tool_choice`, `function_call` / `function_call_output`, `text.format` `json_schema` / `json_object`, `reasoning.effort`, and SSE lifecycle events with monotonic `sequence_number`)
- `POST /v1/chat/completions`, `POST /v1/completions`, `POST /v1/messages` (Anthropic Messages API), `POST /v1/embeddings`, `GET /v1/models` (SSE, tools, `image_url`, `logprobs<=20`, `json_schema`, `include_usage`, `ignore_eos`, 0-VRAM CPU embeddings via `--embedding-model <REF>` or `daemon.json.embedding_models` with MRL `dimensions` and `float`/`base64` encoding)
- `GET /health`, `GET /ready` (`503` on `fail_fast_on_full`), `GET /metrics`, `GET /api/metrics`, `GET /dashboard`
- Optional auth: set `XEDEEK_API_KEY` to require `Authorization: Bearer <XEDEEK_API_KEY>` when binding non-loopback HTTP addresses.

A full SSE output queue cancels only the slow request. Clients receive `stream_capacity_exceeded` followed by `[DONE]`. Unloading a model cancels unfinished streams with `server_shutting_down`.

## Bench & Qualify

```bash
xedeek bench qwen4-35b-a3b --pp 512,4096 --tg 32,128 --depth 0,512,4096 --cache-mode cold --format markdown
xedeek bench serve --model qwen4-35b-a3b --base-url http://127.0.0.1:8080 --concurrency 1 --isl 512 --osl 128 --ignore-eos
xedeek qualify --base-url http://127.0.0.1:8080 --model qwen4-35b-a3b --needle-ctx 16384
```

### Build & verify a self-contained fat binary

XeDeek cuts Zero-PR Continuous CalVer releases (`v0.YYYYMMDD.N`) automatically on `feat`/`fix`/`perf` commits landing on `main`, shipping `xedeek-<tag>-linux-x86_64.tar.gz`, `xedeek_<ver>_amd64.deb`, and `xedeek-<ver>-1.x86_64.rpm` with `SHA256SUMS.txt` and SLSA build provenance (`.deb` and `.rpm` install `/usr/bin/xedeek` unstripped with the `XZFB` trailer intact plus `/usr/lib/systemd/user/xedeek.service`). Release builds embed zstd-compressed `XZBP` v2 packs (`acm-g10`, `bmg-g21` AOT + `spir64` SPIR-V JIT fallback) as a post-link `XZFB` ELF trailer stamped with compile-time `EXPECTED_KERNEL_ABI_SHA256`. On Linux `xe.ko` (`acm-g10`/`bmg-g21`), `Direct-xe` is the default zero-UMD GPU backend (`XEDEEK_GPU_BACKEND=auto|xe|l0`, requiring no `libze_loader.so.1` or `intel-level-zero-gpu`); Level Zero is only required for `i915` or `spir64` JIT fallback. At runtime, discovery checks `XEDEEK_KERNELS_DIR`, then the embedded `XZFB` trailer in `/proc/self/exe`, then `./kernels/`; GPUs without a matching AOT slice JIT the `spir64` slice via Level Zero and persist derived native packs under `$XDG_CACHE_HOME/xedeek/kernels/`.

Install via native Linux package (glibc >= 2.35):

```bash
sudo apt install ./xedeek_<ver>_amd64.deb
sudo dnf install ./xedeek-<ver>-1.x86_64.rpm
systemctl --user enable --now xedeek.service
```

Install or atomically upgrade a prebuilt release binary (safe against `ETXTBSY` while `xedeek.service` is running):

```bash
curl -fsSL https://raw.githubusercontent.com/fdkevin0/XeDeek/main/scripts/install.sh | sh
./scripts/install.sh --tag v0.20261227.0 --dir "$HOME/.local/bin" --force
just upgrade-service   # installs latest release and restarts xedeek.service
```

### OCI Container (Zero-UMD Direct-xe)

Each CalVer release also publishes a minimal distroless Debian 12 OCI image (`ghcr.io/fdkevin0/xedeek:<tag>` and `:latest`) containing only the self-contained glibc 2.35 fat binary and default `0.0.0.0:8080` daemon config — zero Intel userspace GPU drivers (`libze_loader.so.1` / `intel-level-zero-gpu`), zero Python, and zero shell:

```bash
docker run --device=/dev/dri -p 8080:8080 ghcr.io/fdkevin0/xedeek
```

Persist models and config across restarts by mounting XDG paths (and set `XEDEEK_API_KEY` when exposing non-loopback ports). The image defaults to UID 0 so `/dev/dri/renderD*` works across distros without host-specific `render` GIDs; for non-root execution pass `--user "$(id -u):$(id -g)" --group-add "$(stat -c %g /dev/dri/renderD128)"`.

```bash
docker run --rm --device=/dev/dri -p 8080:8080 \
  -e XEDEEK_API_KEY="change-me" \
  -v "$HOME/.local/share/xedeek/models:/root/.local/share/xedeek/models" \
  ghcr.io/fdkevin0/xedeek
```

To build and verify a fat binary from source:

```bash
stage=$(mktemp -d)
git rev-parse HEAD > "$stage/revision"
RUSTFLAGS="-Ctarget-cpu=x86-64-v3" cargo build --release --locked -p xedeek-cli --bin xedeek
cargo build --release --locked -p xedeek-gpu --features pack-zstd --bin xedeek-pack-zebin
cp "${CARGO_TARGET_DIR:-target}/release/xedeek" "$stage/xedeek"
strip "$stage/xedeek"
./scripts/build_zebin_pack.sh --arch acm-g10 --out "$stage/xedeek_acm_g10.zebin_pack"
./scripts/build_zebin_pack.sh --arch spir64 --out "$stage/xedeek_spir64.zebin_pack"
"${CARGO_TARGET_DIR:-target}/release/xedeek-pack-zebin" embed \
  --binary "$stage/xedeek" \
  --pack "$stage/xedeek_acm_g10.zebin_pack" \
  --pack "$stage/xedeek_spir64.zebin_pack"
"${CARGO_TARGET_DIR:-target}/release/xedeek-pack-zebin" verify "$stage/xedeek"
(cd "$stage" && sha256sum xedeek revision > SHA256SUMS)
XEDEEK_KERNELS_DIR="$stage/xedeek" cargo test --locked --release -p xedeek-gpu --test zebin_pack_tests --test a770_live_zebin -- --include-ignored --test-threads=1
XEDEEK_KERNELS_DIR="$stage/xedeek" cargo test --locked --release -p xedeek-engine --test kernels_ext_smoke -- --include-ignored --test-threads=1
(cd "$stage" && sha256sum --check SHA256SUMS)
```

Run `"$stage/xedeek" daemon install --install-bin` to install the single self-contained binary to `~/.local/bin/xedeek` (embedded `XZFB` trailers require no sidecar `.zebin_pack` copy), then confirm embedded slices and `abi_sha256` via `xedeek doctor`.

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

The prefix test opts into `PrefillParityMode::StrictBitwise` (whereas normal serving and `xedeek bench` default to `PrefillParityMode::Fast` wide chunked prefill with no `0–63` decode-tile tail fallback or extra boundary snapshot) and uses an isolated temporary directory for the NVMe store. It checks every logit for a partial L1 hit, verifies exact L2 and L1 hits with drafting resumed, then reloads the runner. The first 600 tokens are saved without any prefix hints. Under `StrictBitwise`, a 674-token follow-up reuses the automatic 512-token snapshot even when the longer 600-token match exists.

Use the paired kernel pack and enough system RAM for the default in-memory expert plan. The mixed Qwen4 path runs W3 gate/up and W4 down on the GPU across both host and device slots. A stale pack fails at load time. Disk-backed expert banks and CPU-only layers retain CPU offload, and these placement checks do not establish parity for that configuration.

## Optional Python (`tools/`)

```bash
python3 tools/quantize_autoround.py --model Qwen/Qwen4-35B-A3B --preset w3gu-w4dn --output-dir ./out --offload-dir ./offload
uv run --frozen python tools/run_lm_eval.py --model qwen4-35b-a3b --tasks gsm8k --limit 100
```
