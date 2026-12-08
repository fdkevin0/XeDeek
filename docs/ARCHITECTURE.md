# Architecture

Safety boundaries, silicon invariants, and roadmap. See [BENCHMARKS.md](BENCHMARKS.md), [MODELS.md](MODELS.md), [WORKFLOWS.md](WORKFLOWS.md).

## 1. Crates (`6/8` `#![forbid(unsafe_code)]`, zero `libsycl`/Python)

- **Safe**: `xedeek-core` (configs/XDG/quant), `xedeek-runtime` (trait, `llguidance`, `/metrics`, `/dashboard`), `xedeek-hf` (Safetensors repacker, `pull`, multi-EOS/ChatML/Inkling/Harmony/GLM-4/DS-V3 tokenizers, 0-VRAM ViT), `xedeek-server` (Axum OpenAI/SSE, UDS daemon), `xedeek-engine` (immortal `xedeek-gpu` thread, 7 runners, spec decode, L1–L3 KV, `TinyLFU`), `xedeek-cli` (CLI/`tui`).
- **Quarantined `unsafe`**: `xedeek-l0` (`libze_loader.so.1` FFI, `DeviceArena`, `ZebinPack`), `xedeek-cpu-moe` (AVX-512/AVX2 cold MoE, CCX `SpinPool`, `O_DIRECT`+`io_uring` `DirectIo`).
- **AOT (`src/kernels/`)**: 16 ESIMD TUs → SHA-256 `XZBP` packs (`128-GRF`, `0 B` spill on `acm-g10`/`bmg-g21`; B580 untested).

## 2. Invariants

- **Compute**: Decode is BW-bound (`(BW / Bytes) × Accepted`); `128-GRF`, `0 B` spill, `256 B` LSC (`L1::streaming, L2::cached`). `M=1` SLM Split-K GEMV (`W4`/`W3`/`NVFP4`/`MXFP4`), `M=2..8` XMX `dpas`, `M>8` XMX GEMM + FlashAttention-2 + WY-GDN.
- **MoE / PLE**: `TinyLFU`+`XDHOT02` hot VRAM; CCX `SpinPool` cold CPU; PLE uses mmap or `DirectIoUring`+FP16 LRU (`0` page-cache thrash); CPU ViT uses `0 B` VRAM.
- **Long Context**: QSA overflows to pinned Host-USM (`16K–128K`) & `DirectBlockIo` NVMe (`128K–1M`); `MlaMoe` compresses KV to `672 B/tok/layer` (`Q8_0 c_kv[512]`+`FP16 k_pe[64]`) via 32-thr XMX FlashDecoding; L1–L3 share prefix checkpoints.
- **Metrics**: `ttft_ms` = arrival to first token; decode = `(gen-1)/decode_s`; `/metrics` resets model histograms on swap.

## 3. Why Not

- **No weight cache**: Direct HF loads in `4–45 s` without doubling SSD usage.
- **ESIMD over WGSL/`iga64`**: WGSL lacks XMX/LSC hints; raw `iga64` loses `bmg-g21` portability.
- **Single GPU thread**: Isolates `libze_intel_gpu` TLS against cross-thread `SIGSEGV`.
- **No graph replay / BCS staging / W4A8**: Hurt idle power, contended with `SpinPool`, or broke parity.
- **DP-2 over TP/EP**: Independent replicas + `/ready` `503` avoid 2.5 GbE barriers.

## 4. Roadmap

- Opt-in raw-NVMe P2P (`drm/xe` `dma-buf` + `io_uring`).
- Tier-1: `Qwen3-Coder-Next`, `Mistral`, optional `qkv_bias`/`shared_expert`, `InklingTarget` L1 prefix reuse.
- Tier-2: CPU-GPU `MXFP4_G32` (`gpt-oss-120b`), `Gemma 4 26B-A4B` (`GeGLU`/`hd=512`), physical Arc B580.
- Non-goals: `>=11B`-active MoEs & Mamba-2 SSMs (host-DRAM bound).
