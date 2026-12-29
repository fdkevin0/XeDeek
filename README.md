# XeDeek

Pure Safe Rust (`7/10` `#![forbid(unsafe_code)]`, 10-crate workspace) + zero-SYCL, zero-UMD Linux `Direct-xe` (`xe.ko`) ESIMD LLM engine for **Intel Arc A770 16GB** (`acm-g10`), **Zen 4 AVX-512 BF16 / AVX2 CPU MoE**, and **0-VRAM AVX-512/AVX2 CPU ViT SGEMM (`81×–98×`)**.

Direct HF Safetensors & GGUF v2/v3 loading (`0 B` cache): AutoRound (`W3_GU_W4_DN`, `W4A16_G128`), GGUF (`Q4_K`/`Q4_0`/`Q4_1`/`IQ4_NL`/`IQ4_XS` → `W4A16_G32_ASYM`, `Q5`/`Q6_K`/`Q8_0`/`F16`/`BF16` → `Q8_0`, `MXFP4`, embedded tokenizers), `MXFP4_G32`, `NVFP4_G16`, GPTQ/`compressed-tensors`, FP8/BF16, `DFlash`/`DFlash2`/`EAGLE-3`/Embedded MTP, zero `libsycl`/Python runtime deps.

## Quick Start

Linux `xe.ko` (`Direct-xe` default on `acm-g10`/`bmg-g21` — **no Intel userspace GPU drivers**, `libze_loader.so.1`, or `intel-level-zero-gpu` required; Level Zero is only needed for `i915` or `spir64` JIT fallback), `sudo usermod -aG render,video $USER`. Set `XEDEEK_API_KEY` to enable optional Bearer auth (`Authorization: Bearer <XEDEEK_API_KEY>`) on non-loopback HTTP binds.

- **Prebuilt (`v0.YYYYMMDD.N` Zero-PR Continuous CalVer)**: Single self-contained three-slice `XZFB` fat binary with embedded `acm-g10`/`bmg-g21` AOT kernels and `spir64` SPIR-V JIT fallback (zero `libsycl`/`libzstd` runtime deps, SLSA provenance + `SHA256SUMS.txt` on [Releases](https://github.com/fdkevin0/XeDeek/releases)):
  - Quick install / upgrade: `curl -fsSL https://raw.githubusercontent.com/fdkevin0/XeDeek/main/scripts/install.sh | sh` (supports `--tag`, `--dir`, `--force`; upgrade a running user service via `just upgrade-service`).
  - Manual tarball: download `xedeek-<tag>-linux-x86_64.tar.gz` and `SHA256SUMS.txt`, verify `sha256sum -c SHA256SUMS.txt`, extract, and run `./xedeek-<tag>-linux-x86_64/xedeek daemon install --install-bin`.
- **Source**: `RUSTFLAGS="-Ctarget-cpu=x86-64-v3" cargo build --release --locked --bin xedeek`; build kernel packs via `./scripts/build_zebin_pack.sh`, then for systemd embed them into the binary via `xedeek-pack-zebin embed` before running `./target/release/xedeek daemon install --install-bin` (or set `XEDEEK_KERNELS_DIR` in the service environment).

```bash
export PATH="$HOME/.local/bin:$PATH"
xedeek doctor --tune && xedeek daemon start
xedeek pull fdkevin/Qwen4-35B-A3B-W3GuW4Dn-AutoRound --name qwen4-35b-a3b
xedeek use qwen4-35b-a3b && xedeek chat "Hello"   # or: xedeek tui
```

## Docs

[Models & Benchmarks](docs/BENCHMARKS.md) · [Workflows](docs/WORKFLOWS.md) · [Architecture](docs/ARCHITECTURE.md) · [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md) · [models.schema.json](schemas/models.schema.json) · [daemon.schema.json](schemas/daemon.schema.json)

Dual-licensed: [Apache-2.0](LICENSE-APACHE) or [MIT](LICENSE-MIT).

Download the unmodified sources for [colored 3.1.1](https://static.crates.io/crates/colored/colored-3.1.1.crate) ([MPL-2.0](https://www.mozilla.org/en-US/MPL/2.0/)) and [xxhash-rust 0.8.21](https://static.crates.io/crates/xxhash-rust/xxhash-rust-0.8.21.crate) ([BSL-1.0](https://www.boost.org/LICENSE_1_0.txt)).
