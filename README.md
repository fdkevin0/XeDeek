# XeDeek

Pure Safe Rust LLM inference engine (`7/10` `#![forbid(unsafe_code)]`) for Intel Arc GPUs using zero-UMD Linux `Direct-xe` (`xe.ko`) ESIMD kernels and hybrid AVX-512/AVX2 CPU MoE.

## Highlights

- **Zero-UMD `Direct-xe` default**: Speaks directly to Linux `xe.ko` (`acm-g10` / `bmg-g21`) with embedded `XZFB` AOT kernel packs — no `libsycl`, no Python runtime, and no `intel-level-zero-gpu` / `libze_loader.so.1` required (`spir64` Level Zero JIT fallback included).
- **Direct HF Safetensors & GGUF v2/v3 ("What You Pull Is What You Run", unified HF Hub cache)**: Zero-copy shares the standard HuggingFace Hub cache (`$HUGGINGFACE_HUB_CACHE` → `$HF_HOME/hub` → `$XDG_CACHE_HOME/huggingface/hub` → `~/.cache/huggingface/hub`) with `hf`/`transformers`/`vLLM`, running pre-quantized checkpoints natively without silent lossy W4/W3 downgrade or `MXFP8`/`FP8` transcoding — NVIDIA ModelOpt `MIXED_PRECISION` (`NVFP4_G16+MXFP8_G32`, `NVFP4_G16+FP8_E4M3` including hybrid Mamba-2 + ReLU² MoE `nemotron_h`), `compressed-tensors` mixed-precision (`NVFP4_G16+FP8_E4M3`) & model-agnostic `MoNE` (`mone_retained_experts.json`), AutoRound (`W3_GU_W4_DN`, `W4A16_G128`), native GGUF (`Q6_K`/`Q5_K`/`Q4_K`/`Q4_0`/`IQ4_XS`/`Q3_K`/`IQ3_XXS`/`IQ3_S`/`Q2_K`/`Q2_0`/`IQ2_*`/`MXFP4` + mixed-RCO layers + embedded `blk.{N}.*` MTP), `MXFP4_G32+F16`, `NVFP4_G16`, GPTQ, FP8/BF16, and native Embedded MTP / `DFlash` / `DFlash2` / `EAGLE-3`.
- **Single self-contained binary**: CalVer (`v0.YYYYMMDD.N`) release with `xedeek self update` (SHA-256 verified + automatic `.prev` rollback), `xedeek models --recommend`, and `xedeek run <alias>`.

## Quick Start

```bash
curl -fsSL https://raw.githubusercontent.com/fdkevin0/XeDeek/main/scripts/install.sh | sh
xedeek run qwen4-35b          # auto-pulls NVIDIA ModelOpt FP4-Local, starts daemon, opens chat
xedeek doctor                 # verify Direct-xe, VRAM, and optional --tune
```

Single-file GGUF quick start for 16GB Arc GPUs (100% VRAM-resident MoE):

```bash
xedeek pull openbmb/MiniCPM5-15B-A2.5B-GGUF:Q4_K_M            # 160/160 experts in 9.0 GiB VRAM (native Q4_K+Q6_K)
xedeek pull ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF:IQ3_XXS    # 256/256 experts in 13.6–14.3 GiB VRAM (88.3/100.3 tok/s Pure/MTP)
xedeek pull ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF:Q3_K_XXS   # 256/256 experts in 12.4–13.0 GiB VRAM (85.3/90.4 tok/s Pure/MTP)
```

Or install a native `.deb` / `.rpm` package from [GitHub Releases](https://github.com/fdkevin0/XeDeek/releases) (installs `/usr/bin/xedeek` and `/usr/lib/systemd/user/xedeek.service`, glibc >= 2.35), or run the zero-UMD distroless container directly (`ghcr.io/fdkevin0/xedeek`, no Intel userspace GPU drivers or Python; see [OCI Container](docs/WORKFLOWS.md#oci-container-zero-umd-direct-xe)):

```bash
sudo apt install ./xedeek_<ver>_amd64.deb      # Debian / Ubuntu
sudo dnf install ./xedeek-<ver>-1.x86_64.rpm   # Fedora / RHEL / openSUSE
docker run --device=/dev/dri -p 8080:8080 ghcr.io/fdkevin0/xedeek
```

Need a recommendation for your GPU VRAM and host RAM? Run `xedeek models --recommend`, or inspect curated aliases (`nemotron-3.5-lightning`, `qwen4-35b`, `qwen3.5-35b`, `qwen3-coder-30b`, `nemochonk-nano`, `glm-4.7-flash`, `gpt-oss-20b`, `qwen3-8b`).

## Headline Benchmarks (Intel Arc A770 16GB)

Verified Zero-UMD `Direct-xe` (`a770-16g-zen4`: Arc A770 16GB + Ryzen 5 7500F / 91.7 GiB DDR5; `a770-16g-epyc`: Arc A770 16GB + EPYC 7532 / 192 GiB DDR4; cold prompts, `128-GRF` `0 B`-spill kernels) from [Models & Benchmarks](docs/BENCHMARKS.md):

| Model | Alias / Pull | Quant | Host | `pp512` | `tg128@d0` | `tg128@d4096` | Peak VRAM | Qualify |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| [`NVIDIA-Nemotron-3.5-Lightning-30B-A3B (NVFP4)`](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4) | `nemotron-3.5-lightning` | `NVFP4_G16+FP8_E4M3` (Native Mamba-2+MoE) | `a770-16g-zen4` | `674.9 tok/s` | `94.0 tok/s` | `94.4 tok/s` (`89.1` d16k) | `15.43 GiB` | `6/6` |
| [`NVIDIA-Nemotron-3.5-Lightning-30B-A3B (Q4_0)`](https://huggingface.co/ggml-org/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF) | `:Q4_0` | `GGUF_Q4_0` (Native Mamba-2+MoE) | `a770-16g-zen4` | `617.5 tok/s` | `85.0 tok/s` | `88.9 tok/s` (`73.3` d16k) | `15.35 GiB` | `6/6` |
| [`Qwen4-35B-A3B (ModelOpt FP4)`](https://huggingface.co/nvidia/Qwen4-35B-A3B-FP4-Local) | `qwen4-35b` | `NVFP4_G16+MXFP8_G32` (Native) | `a770-16g-zen4` | `728.3 tok/s` | `45.9 tok/s` | `46.3 tok/s` (`48.9` MTP) | `15.41 GiB` | `6/6` |
| [`Qwen4-35B-A3B (ISTA Q3_K_XXS)`](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) | `:Q3_K_XXS` | `GGUF_Q3_K_XXS` (Native RCO, `256/256`) | `a770-16g-zen4` | `1,119.2 tok/s` | `85.3 tok/s` | `77.5 tok/s` (`90.4` MTP) | `12.38 GiB` | `6/6` |
| [`Qwen4-35B-A3B (ISTA IQ3_XXS)`](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) | `:IQ3_XXS` | `GGUF_IQ3_XXS` (Native RCO, `256/256`) | `a770-16g-zen4` | `904.4 tok/s` | `88.3 tok/s` (`100.3` MTP) | `80.4 tok/s` (`90.3` MTP) | `13.63 GiB` | `6/6` |
| [`MiniCPM5-15B-A2.5B (Q4_K_M)`](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-GGUF) | `:Q4_K_M` | `GGUF_Q4_K_M` (`Q4_K+Q6_K`, `160/160`) | `a770-16g-zen4` | `1,840.5 tok/s` | `91.5 tok/s` | `68.4 tok/s` | `9.01 GiB` | `6/6` |
| [`Qwen3.5-35B-A3B`](https://huggingface.co/Intel/Qwen3.5-35B-A3B-int4-AutoRound) | `qwen3.5-35b` | `W4A16_G128` | `a770-16g-zen4` | `1,076.8 tok/s` | `99.9 tok/s` | `93.5 tok/s` | `15.48 GiB` | `5/6` |
| [`Qwen3-Coder-30B-A3B`](https://huggingface.co/Intel/Qwen3-Coder-30B-A3B-Instruct-int4-AutoRound) | `qwen3-coder-30b` | `W4A16_G128` | `a770-16g-zen4` | `1,010.7 tok/s` | `133.2 tok/s` | `59.0 tok/s` | `15.36 GiB` | `5/6` |
| [`gpt-oss-20b`](https://huggingface.co/openai/gpt-oss-20b) | `gpt-oss-20b` | `MXFP4_G32+F16` | `a770-16g-zen4` | `458.6 tok/s` | `80.4 tok/s` | `72.9 tok/s` | `11.99 GiB` | `6/6` |
| [`GLM-4.7-Flash`](https://huggingface.co/Intel/GLM-4.7-Flash-int4-AutoRound) | `glm-4.7-flash` | `W4A16+F16` | `a770-16g-zen4` | `476.2 tok/s` | `61.3 tok/s` | `56.6 tok/s` | `15.23 GiB` | `6/6` |
| [`NemoChonk-Nano-95B`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) | `nemochonk-nano` | `MXFP4_G32` (`34.1` MTP) | `a770-16g-epyc` | `92.7 tok/s` | `25.6 tok/s` | `25.6 tok/s` | `14.99 GiB` | `6/6` |

## Documentation

- [Models & Benchmarks](docs/BENCHMARKS.md) — Full Layer 1–3 roofline, speculative decoding, and qualification tables
- [CLI Workflows](docs/WORKFLOWS.md) — `pull`, `run`, `daemon`, `self`, `completions`, HTTP API, and fat-binary builds
- [Architecture](docs/ARCHITECTURE.md) — 10-crate workspace layout, `Direct-xe`, and kernel invariants
- [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md) · [models.schema.json](schemas/models.schema.json) · [daemon.schema.json](schemas/daemon.schema.json)

## License

Dual-licensed under [Apache-2.0](LICENSE-APACHE) or [MIT](LICENSE-MIT).

Download the unmodified sources for [colored 3.1.1](https://static.crates.io/crates/colored/colored-3.1.1.crate) ([MPL-2.0](https://www.mozilla.org/en-US/MPL/2.0/)) and [xxhash-rust 0.8.21](https://static.crates.io/crates/xxhash-rust/xxhash-rust-0.8.21.crate) ([BSL-1.0](https://www.boost.org/LICENSE_1_0.txt)).
