# Changelog

[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) + [SemVer](https://semver.org/). Metrics: [docs/BENCHMARKS.md](docs/BENCHMARKS.md).

## [Unreleased]

### Added

- `12/12` declarative benchmark matrix (`Qwen3-30B-A3B`, `Qwen3.5-27B`, `Qwen3-8B`, `Inkling-2-Mini`, `Qwen4-35B-A3B` `DFlash2`); retired pre-matrix tables.

### Fixed

- Stripped untrained `<think>` tokens on non-thinking Instruct templates (`Qwen3-30B-A3B-Instruct-2507`); proportional `needle@16K` headroom (`Inkling-2-Mini`).

## [0.2.0] - 2026-12-08

### Added

- **Unified `MlaMoe`** (`esimd_mla.cpp`) for `GLM-4.7-Flash` & `DeepSeek-V3/R1`: compressed MLA KV, XMX FlashDecoding, `noaux_tc` routing, multi-EOS stop IDs, GLM-4 templates/tools.
- **Native `gpt-oss-20b`** (`GptOssMoe`): `MXFP4_G32` (`esimd_mxfp4.cpp`), `hd=64` SWA/sink (`esimd_gqa64_sink.cpp`), Harmony protocol, `128K` fit.
- `Qwen3.8-Flash-Next` 180B `W3_GU_W4_DN`, `1M` QSA NVMe streaming, L3 NVMe KV pool, `xedeek tui`, Tier-0 fixes (`Qwen3.5-35B-A3B`, `Qwen3-Coder-30B-A3B`, `Llama-3.1-8B`), and declarative matrix (`just bench-check`).

### Changed

- 16-TU `0 B`-spill `.zebin_pack` (`acm-g10`/`bmg-g21`); shared `direct_io` & `HostMemoryPlan::plan()`; `ddr5_gb_s` → `host_ram_gb_s`; cleared `.deslop-allow` prod entries.

## [0.1.1] - 2026-12-07

### Added

- `DirectPleReader` (`O_DIRECT`+`io_uring` PLE + 8-way LRU), zero-spill AVX2 `M>=2` cold-MoE, EPYC CCX pinning, faster `XDHOT02`.

### Security

- `serde_json` `1.0.157` (`RUSTSEC-2026-0649`).

## [0.1.0] - 2026-12-07

### Added

- Initial OSS release: 8-crate Safe Rust (`6/8`) + zero-SYCL ESIMD engine (`FlashNextMoe`, `HybridMoe`, `Qwen38Dense`, `Qwen3Dense`, `InklingLoopedMoe`), CPU ViT, spec decode, `xedeek` daemon CLI.

[Unreleased]: https://github.com/fdkevin0/XeDeek/compare/v0.2.0...HEAD
[0.2.0]: https://github.com/fdkevin0/XeDeek/compare/v0.1.1...v0.2.0
[0.1.1]: https://github.com/fdkevin0/XeDeek/compare/v0.1.0...v0.1.1
[0.1.0]: https://github.com/fdkevin0/XeDeek/releases/tag/v0.1.0
