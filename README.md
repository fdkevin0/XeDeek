# XeDeek

Pure Safe Rust LLM inference engine (`7/10` `#![forbid(unsafe_code)]`) for Intel Arc GPUs using zero-UMD Linux `Direct-xe` (`xe.ko`) ESIMD kernels and hybrid AVX-512/AVX2 CPU MoE.

## Highlights

- **Zero-UMD `Direct-xe` default**: Speaks directly to Linux `xe.ko` (`acm-g10` / `bmg-g21`) with embedded `XZFB` AOT kernel packs — no `libsycl`, no Python runtime, and no `intel-level-zero-gpu` / `libze_loader.so.1` required (`spir64` Level Zero JIT fallback included).
- **Direct HF Safetensors & GGUF v2/v3 (`0 B` cache)**: AutoRound (`W3_GU_W4_DN`, `W4A16_G128`), GGUF (`Q4_K`/`Q4_0`/`IQ4_*` → `W4A16_G32_ASYM`, `Q5`/`Q6_K`/`Q8_0`/`F16`/`BF16` → `Q8_0`, `MXFP4`), `MXFP4_G32`, `NVFP4_G16`, GPTQ/`compressed-tensors`, FP8/BF16, and Embedded MTP / `DFlash` / `DFlash2` / `EAGLE-3`.
- **Single self-contained binary**: CalVer (`v0.YYYYMMDD.N`) release with `xedeek self update` (SHA-256 verified + automatic `.prev` rollback), `xedeek models --recommend`, and `xedeek run <alias>`.

## Quick Start

```bash
curl -fsSL https://raw.githubusercontent.com/fdkevin0/XeDeek/main/scripts/install.sh | sh
xedeek run qwen4-35b          # auto-pulls, starts daemon, loads model, opens chat
xedeek doctor                 # verify Direct-xe, VRAM, and optional --tune
```

Or run the zero-UMD distroless container directly (`ghcr.io/fdkevin0/xedeek`, no Intel userspace GPU drivers or Python; see [OCI Container](docs/WORKFLOWS.md#oci-container-zero-umd-direct-xe)):

```bash
docker run --device=/dev/dri -p 8080:8080 ghcr.io/fdkevin0/xedeek
```

Need a recommendation for your GPU VRAM and host RAM? Run `xedeek models --recommend`, or inspect curated aliases (`qwen4-35b`, `nemochonk-nano`, `glm-4.7-flash`, `gpt-oss-20b`, `qwen3-8b`).

## Headline Benchmarks (Intel Arc A770 16GB)

Verified numbers from [Models & Benchmarks](docs/BENCHMARKS.md) (`a770-16g-zen4`: Arc A770 16GB + Ryzen 5 7500F / 91.7 GiB DDR5; `a770-16g-epyc`: Arc A770 16GB + EPYC 7532 / 192 GiB DDR4; cold prompts, `128-GRF` `0 B`-spill kernels):

| Model | Alias | Quant | Host | `pp512` | `tg128@d0` | `spec_bench` MTP | Peak VRAM | Qualify |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| [`Qwen4-35B-A3B`](https://huggingface.co/fdkevin/Qwen4-35B-A3B-W3GuW4Dn-AutoRound) | `qwen4-35b` | `W3_GU_W4_DN` | `a770-16g-zen4` | `1,974.3 tok/s` | `125.9 tok/s` | `153.1 tok/s` (`1.19x`) | `15.17 GiB` | `6/6` |
| [`Qwen3.8-Flash-Next (180B W3/W4)`](https://huggingface.co/fdkevin/Qwen3.8-Flash-Next-W3GuW4Dn-AutoRound) | `qwen3.8-flash-next` | `W3_GU_W4_DN` | `a770-16g-zen4` | `468.3 tok/s` | `53.8 tok/s` | `55.8 tok/s` (`1.20x`) | `15.26 GiB` | `6/6` |
| [`NemoChonk-Nano-95B`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) | `nemochonk-nano` | `MXFP4_G32` | `a770-16g-epyc` | `92.7 tok/s` | `25.6 tok/s` | `34.1 tok/s` (`1.30x`) | `14.99 GiB` | `6/6` |
| [`gpt-oss-20b`](https://huggingface.co/openai/gpt-oss-20b) | `gpt-oss-20b` | `MXFP4_G32` | `a770-16g-zen4` | `1,412.7 tok/s` | `109.3 tok/s` | — | `11.08 GiB` | `6/6` |
| [`GLM-4.7-Flash`](https://huggingface.co/Intel/GLM-4.7-Flash-int4-AutoRound) | `glm-4.7-flash` | `W4A16_G128` | `a770-16g-zen4` | `1,184.0 tok/s` | `79.8 tok/s` | — | `15.32 GiB` | `6/6` |
| [`Llama-3.1-8B-Instruct`](https://huggingface.co/OPEA/Meta-Llama-3.1-8B-Instruct-int4-sym-inc) | `llama-3.1-8b` | `W4A16_G128` | `a770-16g-zen4` | `3,715.7 tok/s` | `86.5 tok/s` | — | `4.93 GiB` | `6/6` |

## Documentation

- [Models & Benchmarks](docs/BENCHMARKS.md) — Full Layer 1–3 roofline, speculative decoding, and qualification tables
- [CLI Workflows](docs/WORKFLOWS.md) — `pull`, `run`, `daemon`, `self`, `completions`, HTTP API, and fat-binary builds
- [Architecture](docs/ARCHITECTURE.md) — 10-crate workspace layout, `Direct-xe`, and kernel invariants
- [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md) · [models.schema.json](schemas/models.schema.json) · [daemon.schema.json](schemas/daemon.schema.json)

## License

Dual-licensed under [Apache-2.0](LICENSE-APACHE) or [MIT](LICENSE-MIT).

Download the unmodified sources for [colored 3.1.1](https://static.crates.io/crates/colored/colored-3.1.1.crate) ([MPL-2.0](https://www.mozilla.org/en-US/MPL/2.0/)) and [xxhash-rust 0.8.21](https://static.crates.io/crates/xxhash-rust/xxhash-rust-0.8.21.crate) ([BSL-1.0](https://www.boost.org/LICENSE_1_0.txt)).
