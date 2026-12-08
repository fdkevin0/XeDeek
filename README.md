# XeDeek

**XeDeek** is a Pure Safe Rust (`#![forbid(unsafe_code)]` across 6 of 8 workspace crates) and zero-SYCL Intel Level Zero ESIMD LLM inference engine for **Intel Arc A770 16GB** (`acm-g10`) and heterogeneous **AVX-512 / AVX2 CPU MoE**.

- **Direct HuggingFace Safetensors, Zero Disk Cache**: Loads standard HF checkpoints (Intel AutoRound, native lossless `MXFP4_G32` and `NVFP4_G16`, symmetric GPTQ, `compressed-tensors`, FP8/BF16, plus standalone `DFlash`/`DFlash2`/`EAGLE-3` drafters) straight into VRAM and host RAM with zero custom weight format and zero duplicate disk storage.
- **Zero-SYCL Runtime, Single Binary**: One native `xedeek` binary handles pulling models, daemon serving (OpenAI `/v1/chat/completions`, `/v1/completions`, `json_schema`, `logprobs`, CPU Vision `image_url`, `/metrics`, `/dashboard`), hardware calibration, benchmarking, and qualification—with zero `libsycl` or Python runtime dependencies.

## Headline Benchmarks (Arc A770 16GB)

Measured live on a single Intel Arc A770 16GB (`16.0 Gbps` GDDR6) + Ryzen 5 7500F with direct HuggingFace Safetensors loading (`0 B` compiled disk cache). See [docs/BENCHMARKS.md](docs/BENCHMARKS.md) for full hardware, online serving, EPYC, and qualification tables.

| Model | Quant | Prefill (`pp512`) | Decode (`tg128`) | Peak (Spec / Batch) |
|---|---|---:|---:|---|
| `Qwen4-35B-A3B` | `W3_GU_W4_DN` | `1,990 tok/s` | `137.1 tok/s` | `155.8` MTP (Spec-Bench) · `162.5` (`B=4`) |
| `Qwen3.8-Flash-Next` (180B) | `W3_GU_W4_DN` | `468 tok/s` | `51.1 tok/s` | `53.4` MTP (Spec-Bench) · `-8.2 GiB` RAM vs W4 |
| `Qwen3.8-Flash-Next` (180B) | `W4A16_G128` | `446 tok/s` | `54.0 tok/s` | `47.2` MTP (Spec-Bench) · `72.3` DFlash2 (code) |
| `Qwen3.5-35B-A3B` | `W4A16_G128` | `1,200 tok/s` | `143.2 tok/s` | `130.5` Pure (Spec-Bench) |
| `Qwen3-Coder-30B-A3B` | `W4A16_G128` | `1,493 tok/s` | `142.5 tok/s` | `140.9` Pure (Spec-Bench) |
| `Qwen3-30B-A3B` | `W4A16_G128` | `891 tok/s` | `140.6 tok/s` | `140.5` Pure (Spec-Bench) · `162.6` (`B=2`) |
| `Qwen3.5-27B` | `W4A16_G128` | `900 tok/s` | `27.0 tok/s` | `53.6` DFlash (Spec-Bench, `+98%`) |
| `Llama-3.1-8B-Instruct` | `W4A16_G128` | `3,716 tok/s` | `86.5 tok/s` | `87.5` Pure (Spec-Bench) |
| `Qwen3-8B` | `W4A16_G128` | `3,591 tok/s` | `80.9 tok/s` | `155.5` DFlash (`d4096`) · `268.7` (`B=8`) |
| `Inkling-2-Mini` | `NVFP4_G16` | `660 tok/s` | `89.1 tok/s` | `104.9` DSpark (`d4096`) |
| `gpt-oss-20b` | `MXFP4_G32` | `622 tok/s` | `108.7 tok/s` | `110.6` Pure (Spec-Bench) · `128K` in `12.25 GiB` |
| `GLM-4.7-Flash` | `W4A16_G128` | `698 tok/s` | `59.4 tok/s` | `56.9` Pure (Spec-Bench) · `128K` MLA in `15.30 GiB` |

## Quick Start

**Prerequisites**: Linux (`xe` or `i915` kernel driver), Intel Level Zero GPU runtime (`libze_loader.so.1` + `intel-level-zero-gpu`), and user membership in the `render` group (`sudo usermod -aG render,video $USER`).

**Option A — Prebuilt Release (recommended)**: Download the `linux-x86_64` tarball + `xedeek_acm_g10.zebin_pack` (Arc A770) or `xedeek_bmg_g21.zebin_pack` (Arc B580) from [GitHub Releases](https://github.com/fdkevin0/XeDeek/releases) (verify with `sha256sum -c SHA256SUMS.txt --ignore-missing`), extract `xedeek` alongside the `.zebin_pack`, and install:

```bash
# Installs ~/.local/bin/xedeek, ~/.local/share/xedeek/kernels/*.zebin_pack, and xedeek.service
./xedeek daemon install --install-bin
export PATH="$HOME/.local/bin:$PATH"   # ensure ~/.local/bin is on PATH
```

**Option B — Build from Source**: Compiled `.zebin_pack` archives are not checked into Git. Build the binary, then place a release `.zebin_pack` in `~/.local/share/xedeek/kernels/` (or compile it locally with Intel `icpx` via `./scripts/build_zebin_pack.sh`):

```bash
RUSTFLAGS="-Ctarget-cpu=x86-64-v3" cargo build --release --locked --bin xedeek
./target/release/xedeek daemon install --install-bin
export PATH="$HOME/.local/bin:$PATH"
```

Calibrate VRAM, start the daemon, pull any supported HuggingFace Safetensors checkpoint, and chat over the OpenAI-compatible API (`http://127.0.0.1:8080/v1`):

```bash
# 1. Verify runtime + calibrate VRAM no-eviction cap, then start the background daemon
xedeek doctor --tune
xedeek daemon start

# 2. Pull a HuggingFace checkpoint and load it directly (zero conversion)
xedeek pull fdkevin/Qwen4-35B-A3B-W3GuW4Dn-AutoRound --name qwen4-35b-a3b
xedeek use qwen4-35b-a3b
xedeek chat "Explain Level Zero immediate command lists."
xedeek tui                             # interactive streaming chat, telemetry & model workbench
```

## Documentation

| Document | Open when you need... |
|---|---|
| [docs/BENCHMARKS.md](docs/BENCHMARKS.md) | Full offline/serving benchmark tables, EPYC secondary host results, and reproduction commands |
| [docs/MODELS.md](docs/MODELS.md) | Verified HuggingFace repos, `models.json` recipes, and per-family capabilities |
| [docs/WORKFLOWS.md](docs/WORKFLOWS.md) | CLI reference (`pull`, `daemon`, `bench`, `qualify`, `doctor`) and AutoRound quantization |
| [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) | 8-crate safety boundaries, ESIMD `.zebin_pack` physics, and observability contract |
| [CONTRIBUTING.md](CONTRIBUTING.md) | Local check suite (`just check` / `./scripts/check.sh`), testing tiers, and PR workflow |
| [SECURITY.md](SECURITY.md) | Private vulnerability reporting and log/config redaction policy |

Configuration schemas live in [schemas/models.schema.json](schemas/models.schema.json) and [schemas/daemon.schema.json](schemas/daemon.schema.json) (examples in `examples/`).

## License

Dual-licensed under [Apache-2.0](LICENSE-APACHE) or [MIT](LICENSE-MIT), at your option.
