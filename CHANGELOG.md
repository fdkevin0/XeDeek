# Changelog

All notable changes to XeDeek are documented here following [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added

- **100% Declarative Benchmark Matrix Coverage (`12/12` models)**: Backfilled locked 3-layer `v0.2.0` ledgers for `Qwen3-30B-A3B` (`6/6` `16K` qualify PASS), `Qwen3.5-27B` (`+97.6%` `DFlash` speedup on Spec-Bench), `Qwen3-8B`, and `Inkling-2-Mini`, plus `Qwen4-35B-A3B` `DFlash2` Spec-Bench, and retired the obsolete pre-matrix sweep tables from `docs/BENCHMARKS.md`.

### Fixed

- Stripped untrained `<think>`/`</think>` `added_tokens` on non-thinking Instruct checkpoints whose Jinja templates only reference `<think>` in assistant-history stripping branches (`Qwen3-30B-A3B-Instruct-2507`).
- Switched `xedeek qualify` needle-haystack headroom to proportional `target_ctx / 7`, eliminating `16K` context overshoots on denser tokenizers (`Inkling-2-Mini`).

## [0.2.0] - 2026-12-08

### Added

- **Unified Multi-Head Latent Attention (`MlaMoe`)** runner & `0 B`-spill ESIMD kernel suite (`src/kernels/esimd_mla.cpp`) for **`GLM-4.7-Flash`** (`glm4_moe_lite`) and **`DeepSeek-V3 / R1`** (`deepseek_v3`): compressed `Q8_0_G32 + FP16 k_pe` MLA KV (`672 B/tok/layer`), 32-thread XMX DPAS multi-head absorbed FlashDecoding, `noaux_tc` sigmoid+bias MoE routing with hybrid `xedeek-cpu-moe` fallback, first-principles multi-EOS stop token IDs (`GenerateRequest::stop_token_ids`), exact GLM-4 chat/tool template fidelity, `16K` `64/64` full-VRAM fit (`15.25 GiB` VRAM / `1.85 GiB` RSS), native `128K` boot (`15.30 GiB` VRAM), and live 3-layer benchmark ledger (`6/6` `16K` qualify PASS).
- **Native `openai/gpt-oss-20b` (`GptOssMoe`)** support: lossless OCP `MXFP4_G32` (`esimd_mxfp4.cpp`), `head_dim=64` SWA-128 / learned-sink attention (`esimd_gqa64_sink.cpp`, aligned `kScaleLoad8`), OpenAI Harmony chat/reasoning/tool protocol, `128K` native context in `12.25 GiB` VRAM (`0.00 GiB` GTT), and live 3-layer benchmark ledger (`6/6` `16K` qualify PASS).
- **`Qwen3.8-Flash-Next` 180B `W3_GU_W4_DN` & `DirectIoUring` Enhancements**: Live 3-layer benchmark ledger and verified docs for `fdkevin/Qwen3.8-Flash-Next-W3GuW4Dn-AutoRound` (`32` isolated pure-PLE shards): `+13.2%` Spec-Bench MTP (`53.43` mean / `54.71` p50 tok/s), `+7.3%` Pure (`45.87` tok/s), `-8.20 GiB` host RSS (`55.13 GiB`, `Δmajflt = 0`, `Δswap = 0 B`), `126/512` hot VRAM experts, and `6/6` `16K` qualify PASS on both `mtp` and `pure`.
- **1M-Context QSA NVMe Sparse KV Streaming**: `io_uring` `O_DIRECT` top-`k` block streaming for `Qwen3.8-Flash-Next` long-context sparse attention (`qsa_nvme_kv`), extending context well beyond VRAM capacity with bounded host memory.
- **Content-Addressed L3 NVMe KV Block Pool**: 4 KiB-aligned `DirectBlockIo` + `io_uring` `O_DIRECT` L3 KV store with cross-session Radix prefix deduplication, refcounted eviction, and non-blocking session prefetch.
- **Interactive Terminal Workbench (`xedeek tui`)**: Pure Safe Rust TUI with streaming chat, live `/api/metrics` telemetry, and model switching.
- **Tier-0 Model Validation & Compatibility**: Live 3-layer benchmark ledgers and loader/tokenizer fixes for `Qwen3.5-35B-A3B` (pre-quantized GDN linear projections + Swish GDN gate), `Qwen3-Coder-30B-A3B` (disabling baked-in `tokenizer.json` truncation + non-thinking template detection), and `Llama-3.1-8B-Instruct`.
- **Declarative 3-Layer Benchmark Matrix**: `benchmarks/matrix.json` (`12` models, `8` verified ledgers), `schemas/benchmark-matrix.schema.json`, and `tools/bench.py` (`aiperf spec_bench`) with automated CI drift checks (`just bench-check`).

### Changed

- Expanded standalone AOT `.zebin_pack` bundles (`acm-g10` and `bmg-g21`) to **16 ESIMD translation units** (`0 B` spill verified across all kernels on both architectures).
- Consolidated `O_DIRECT` + `io_uring` DMA pooling into shared `xedeek-cpu-moe::mmap::direct_io` and unified host memory budgeting into deterministic `HostMemoryPlan::plan()`.
- Renamed `ddr5_gb_s` telemetry field to `host_ram_gb_s` and cleared all production allowlist entries from `.deslop-allow` (`0` production entries).

## [0.1.1] - 2026-12-07

### Added

- `O_DIRECT` + `io_uring` Layer-0 batched PLE prefetch (`DirectPleReader`) with dynamic 8-way LRU caching (`majflt = 0` on `91.7 GiB` hosts running `Qwen3.8-Flash-Next` 180B).
- Zero-spill AVX2 `M >= 2` cold-MoE kernels, CCD-spread thread pinning on multi-CCX EPYC hosts, and accelerated cold `XDHOT02` warmup.

### Security

- Updated `serde_json` to `1.0.157` (`RUSTSEC-2026-0649`).

## [0.1.0] - 2026-12-07

### Added

- Initial open-source release of XeDeek: 8-crate Pure Safe Rust (`6/8` `#![forbid(unsafe_code)]`) and zero-SYCL Intel Level Zero ESIMD inference engine for Intel Arc A770 16GB (`acm-g10`, plus AOT `bmg-g21` shader pack) and heterogeneous AVX-512 / AVX2 CPU MoE.
- Direct HuggingFace Safetensors loading with zero compiled disk cache across `FlashNextMoe`, `HybridMoe`, `Qwen38Dense`, `Qwen3Dense`, and `InklingLoopedMoe`, plus CPU Vision (`0 B` VRAM), speculative decoding (MTP, `DFlash`/`DFlash2`, `EAGLE-3`, `DSpark`), and single-binary daemon CLI (`pull`, `daemon`, `use`, `chat`, `bench`, `qualify`, `doctor`).

[Unreleased]: https://github.com/fdkevin0/XeDeek/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/fdkevin0/XeDeek/compare/v0.1.1...v0.2.0
[0.1.1]: https://github.com/fdkevin0/XeDeek/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/fdkevin0/XeDeek/releases/tag/v0.1.0
