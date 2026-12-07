# XeDeek Architecture & First Principles

This document records XeDeek's crate safety boundaries, permanent silicon/protocol invariants, observability contract, and rejected design directions. For benchmarks see [docs/BENCHMARKS.md](BENCHMARKS.md); for model recipes see [docs/MODELS.md](MODELS.md); for CLI usage see [docs/WORKFLOWS.md](WORKFLOWS.md).

## 1. Workspace & Safety Boundaries

XeDeek separates its pure-Rust control plane from hardware FFI, CPU SIMD kernels, and offline GPU shaders across **8 workspace crates** (**6 of 8** `#![forbid(unsafe_code)]`) plus an offline `.zebin_pack` data plane:

| Crate / Artifact | Safety Boundary | Responsibilities |
|---|---|---|
| `xedeek-core` | `#![forbid(unsafe_code)]` | Sync, tokio-free core: `ModelConfig`, `ModelFamily` + capabilities, `XdgPaths`, `DaemonConfig` / `ModelRegistry`, canonical `WeightQuant` / `ExpertQuant` specs, atomic I/O, FNV-1a |
| `xedeek-runtime` | `#![forbid(unsafe_code)]` | Serving contract (`api`: `InferenceEngine`, `InferenceError`, DTOs), deterministic NaN-safe sampling & `llguidance` constrained decoding (`sampler`), OpenMetrics `/metrics` & zero-CDN `/dashboard` (`telemetry`) |
| `xedeek-hf` | `#![forbid(unsafe_code)]` | Direct HF Safetensors streaming loader & lossless repacker (`auto-round`, `NVFP4_G16`, `gptq`, `compressed-tensors`, FP8/BF16), zero-copy PLE spans, pruned draft LM heads, plus feature-gated Hub downloader (`hub`), BPE/ChatML/Inkling tokenizers (`tokenizer`), and 0-VRAM CPU ViT (`vision`) |
| `xedeek-server` | `#![forbid(unsafe_code)]` | Axum OpenAI HTTP/SSE router (`/v1/chat/completions`, `/v1/completions`), daemon lifecycle actor & UDS control plane, bounded `mpsc` streams, `AssistantTokenCache` |
| `xedeek-engine` | `#![forbid(unsafe_code)]` | Immortal `xedeek-gpu` OS thread, all 5 family runners (`flash_next`, `hybrid_moe`, `qwen38_dense`, `qwen3_dense`, `inkling`), `dflash2` / `eagle3` / `mtp` / `dspark` speculation, L1/L2/L3 KV prefix cache (`kv`), `TinyLFU`/`AdaptiveK`/makespan scheduling (`policy`) |
| `xedeek-cli` | `#![forbid(unsafe_code)]` | Single-binary `xedeek` CLI, daemon supervisor, isolated runner subprocess, `doctor`/`bench`/`qualify`/`pull` |
| `xedeek-l0` | Quarantined `unsafe` | Dynamic `libze_loader.so.1` FFI, `L0Context`, `DeviceArena`, `ImmediateList`, `EventPool`, lazy multi-arch `ZebinPack` (`acm-g10` + `bmg-g21` auto-selection) |
| `xedeek-cpu-moe` | Quarantined `unsafe` | AVX-512 & zero-spill AVX2 cold-MoE kernels (`core::arch`), CCX-contiguous `SpinPool`, `ReadOnlyMmap`, `O_DIRECT` + `io_uring` `DirectPleReader` |
| `src/kernels/` → `kernels/*.zebin_pack` | Offline AOT shaders | 13 C++20 ESIMD/SYCL TUs compiled offline via `icpx` into SHA-256-verified `XZBP` v1 archives (`128-GRF`, `0 B` GRF spill on `acm-g10` and `bmg-g21`; physical B580 hardware untested) |

Runtime binaries have zero linkage to `libsycl` or `libur_loader` and require zero Python runtime.

## 2. Silicon & Serving First Principles

- **Memory-Bound Decode & 16-Channel GDDR6 Physics**: Autoregressive decode obeys `tok/s = (Effective BW / Bytes Read per Step) × Accepted Tokens`. Arc A770's 16 independent 16-bit GDDR6 pseudo-channels pay half-duplex `tRTW`/`tWTR` DQ bus turnarounds on read/write copies, so pure weight-streaming GEMV exceeds 1:1 D2D copy bandwidth. All `.zebin_pack` kernels target `128-GRF` with `0 B` register spill and `256 B` LSC `send.ugm` loads (`L1::streaming, L2::cached`).
- **Three Arithmetic-Intensity Regimes**:
  1. **`M=1` Decode**: Memory-bound SLM Split-K ESIMD GEMV (zero-shift FP32 magic unpack or FP4 E2M1 LUT unpack for native lossless `NVFP4_G16`) with fused residual/DHC/router epilogues.
  2. **`M=2..8` Verify & Continuous Batching**: Reads quantized weights once via dual-magic FP16 VNNI into `esimd::xmx::dpas`, amortizing weight reads across speculative tokens and concurrent slots (`B=1..8`).
  3. **`M>8` Prefill**: Compute- and SLM-bound XMX DPAS GEMM, ping-pong FlashAttention-2, chunked WY-form GDN, and zero-sync resident MoE routing.
- **Heterogeneous CPU-GPU MoE & Zero-VRAM CPU Vision**: Hot experts stay in GDDR6 VRAM (`TinyLFU` + fingerprint-keyed `XDHOT02` seeding); cold misses run on host RAM via `SpinPool` (CCX-contiguous L3-domain pinning, `tid=0` inline on `xedeek-gpu`, `200_000`-cycle spin before park). PLE N-gram tables use zero-copy HF safetensors mmap (`DirectHfMmap`) when RAM accommodates prewarm, or batched `O_DIRECT` + `io_uring` Layer-0 prefetch (`DirectIoUring`) with a bounded user-space FP16 LRU cache when PLE exceeds RAM (eliminating Linux Page Cache eviction of cold experts). The CPU Vision Transformer (`xedeek-hf::vision`, `faer` + `rayon`) consumes `0 B` VRAM.
- **Long-Context QSA (`256K`) & Multi-Tier Prefix Caching**: `FlashNextMoe` pairs gather-free in-VRAM sparse QSA with dual-source GPU-mapped pinned Host-USM overflow above `16K`; L1 VRAM, host-RAM `RadixKvPoolL2`, and `O_DIRECT` L3 NVMe storage share deterministic prefix checkpoints.
- **Standardized Observability Contract**: `ttft_ms` measures true HTTP arrival-to-first-token (`t_first - t_arrival`) separately from GPU `prefill_ms`; decode throughput uses `(gen - 1) / decode_s`; OpenMetrics `/metrics` resets per-model histograms cleanly on model swap while preserving process uptime and HTTP 4xx/5xx counters.

## 3. Rejected Design Directions ("Why Not")

- **No Custom Weight Container or Compiled Disk Cache**: Parallel lossless repacking from standard HF Safetensors + zero-copy PLE mmap loads in `4–20 s` directly off NVMe without doubling `50–100+ GiB` SSD usage or managing cache invalidation.
- **C++20 ESIMD `.zebin_pack` Over `wgpu`/`rust-gpu` or Raw `iga64`**: WGSL/CubeCL cannot express DG2 XMX `dpas` or LSC `L1::streaming` hints, while raw `iga64` across 13 TUs sacrifices Battlemage (`bmg-g21`) portability for negligible gain over `128-GRF`, `0 B`-spill ESIMD.
- **Immortal `xedeek-gpu` OS Thread**: Intel's `libze_intel_gpu` binds command-list and `tcache` state to OS thread-local storage; isolating all Level Zero calls on one dedicated OS thread eliminates cross-thread TLS `SIGSEGV` faults permanently.
- **No Recorded Graph Replay, BCS Cold Staging, or W4A8 VNNI**: Level Zero graph replay defeated `gt-c0` idle power drain and added barrier overhead; verify-time BCS cold-MoE staging contended with `SpinPool` on host DDR5; single-plane INT8 activation quantization (`W4A8`) broke lossless greedy parity while FP32 AVX-512/AVX2 already saturates host DRAM bandwidth.
- **DP-2 Over TP/EP/PP-2 on 2.5 GbE**: Independent `xedeek daemon` replicas with continuous batching (`B=1..8`) and `/ready` + `503` backpressure behind an L7 router avoid per-layer network barriers and cross-node failure coupling.

## 4. Roadmap

- **Unified `io_uring` + `O_DIRECT` 4 KiB Async I/O Engine**: Phase 1 delivers Layer-0 batched PLE prefetch + bounded user-space Hot-Row LRU caching with zero OS page-cache pollution; Phase 2 reuses the same `io_uring` `O_DIRECT` engine for L3 NVMe KV storage.
- **`1M`-Context Multi-Session KV Block Pool**: Unify L2 Pinned Host-USM and L3 NVMe into a content-addressed 4 KiB aligned block store with cross-session Radix prefix deduplication, background session prefetch, and QSA sparse on-demand block fetching (`k_idx` resident, top-K cold KV blocks streamed via `io_uring` into Pinned Host-USM with zero new ESIMD shaders).
- **Optional Experimental Raw-NVMe P2P (`drm/xe` `dma-buf` + `io_uring`)**: Layer onto the same `io_uring` fixed-buffer abstraction on dedicated raw NVMe namespaces and P2P-capable topologies, keeping standard filesystem Pinned Host-USM as the default portable path.
- **Tier 0 / Tier 1 Zero- & Low-Cost Validation**: Live-verify already-wired `Qwen3-Coder-30B-A3B`, `Qwen3.5-35B-A3B`, `Qwen3-Coder-Next`, and `Llama-3.x`/`Mistral`; optionally add `qkv_bias` (`Qwen2.5`) and `HybridMoe` `shared_expert`.
- **Tier 2 Strategic New Kernels (16 GB Sweet Spot)**: (1) `openai/gpt-oss-20b` & `120b` (`MXFP4` UE8M0 block-32 + `hd=64` SWA/sink/bias), (2) unified **MLA** ESIMD kernel (`GLM-4.7-Flash` 30B-A3B & `DeepSeek-V3/R1`), (3) `Gemma 4 26B-A4B` (`GeGLU` + 4-norm + `hd=512`), plus `Qwen3.8-Flash-Next` `W3_GU_W4_DN` checkpoints and physical Arc B580 (`bmg-g21`) validation.
- **Explicit Non-Goals**: High-active-parameter MoEs (`>=11B–40B` active/tok such as `Step-3.5-Flash`, `Llama-4-Scout`, `DeepSeek-V4`, `GLM-5`) and standalone Mamba-2 SSM families remain outside single-16 GB Arc scope (bandwidth-bound on host DDR5).
