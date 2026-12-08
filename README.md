# XeDeek

Pure Safe Rust (`6/8` `#![forbid(unsafe_code)]`) + zero-SYCL Intel Level Zero ESIMD LLM engine for **Intel Arc A770 16GB** (`acm-g10`) and **AVX-512/AVX2 CPU MoE**.

- **Direct HF Safetensors (`0 B` cache)**: AutoRound (`W3_GU_W4_DN`, `W4A16_G128`), `MXFP4_G32`, `NVFP4_G16`, GPTQ/`compressed-tensors`, FP8/BF16, `DFlash`/`DFlash2`/`EAGLE-3`.
- **Single Binary**: `pull`, OpenAI HTTP/SSE daemon (`/v1/chat/completions`, `/v1/completions`, `json_schema`, `logprobs`, CPU ViT `image_url`, `/metrics`, `/dashboard`), `doctor`, `bench`, `qualify`, `tui` (zero `libsycl`/Python deps).

## Benchmarks (Arc A770 16GB)

5 highlights on A770 16GB + Ryzen 5 7500F; full 12-model matrix, EPYC, and qualification in [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

| Model | `pp512` | `tg128` | Spec-Bench / Fit |
|---|---:|---:|---|
| `Qwen4-35B-A3B` (`W3/W4`) | `1,990` | `137.1` | `155.8` MTP · `162.5` (`B=4`) |
| `Qwen3.8-Flash-Next` (`180B W3/W4`) | `468` | `51.1` | `53.4` MTP · `55.1 GiB` RAM |
| `GLM-4.7-Flash` (`30B MLA`) | `698` | `59.4` | `16K` 64/64 · `128K` in `15.3G` |
| `gpt-oss-20b` (`MXFP4`) | `622` | `108.7` | `110.6` · `128K` in `12.25G` |
| `Llama-3.1-8B-Instruct` | `3,716` | `86.5` | `87.5` · `4.93G` VRAM |

## Quick Start

Linux (`xe`/`i915`), Level Zero (`libze_loader.so.1`, `intel-level-zero-gpu`), `sudo usermod -aG render,video $USER`.

- **Prebuilt**: Download tarball + `xedeek_{acm_g10,bmg_g21}.zebin_pack` from [Releases](https://github.com/fdkevin0/XeDeek/releases), verify `sha256sum -c SHA256SUMS.txt --ignore-missing`, run `./xedeek daemon install --install-bin`.
- **Source**: `RUSTFLAGS="-Ctarget-cpu=x86-64-v3" cargo build --release --locked --bin xedeek`; place `.zebin_pack` in `~/.local/share/xedeek/kernels/` (or `./scripts/build_zebin_pack.sh`), then `./target/release/xedeek daemon install --install-bin`.

```bash
export PATH="$HOME/.local/bin:$PATH"
xedeek doctor --tune && xedeek daemon start
xedeek pull fdkevin/Qwen4-35B-A3B-W3GuW4Dn-AutoRound --name qwen4-35b-a3b
xedeek use qwen4-35b-a3b && xedeek chat "Hello"   # or: xedeek tui
```

## Docs

- [docs/BENCHMARKS.md](docs/BENCHMARKS.md) — 12-model matrix, EPYC, repro
- [docs/MODELS.md](docs/MODELS.md) — Verified HF repos, capabilities, tuning
- [docs/WORKFLOWS.md](docs/WORKFLOWS.md) — CLI, XDG store, HTTP API, AutoRound, `lm_eval`
- [docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) — Safety boundaries, ESIMD invariants, roadmap
- [CONTRIBUTING.md](CONTRIBUTING.md) · [SECURITY.md](SECURITY.md) · [schemas/models.schema.json](schemas/models.schema.json) · [schemas/daemon.schema.json](schemas/daemon.schema.json)

Dual-licensed: [Apache-2.0](LICENSE-APACHE) or [MIT](LICENSE-MIT).
