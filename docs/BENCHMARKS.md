# XeDeek Benchmarks

Single source of truth for measured Intel Arc A770 and host CPU MoE performance. Every figure below is measured live using Pure-Rust direct HuggingFace Safetensors loading with **`0 B` compiled disk cache**.

## Testbed

- **Primary Host (Arc A770 16GB @ `16.0 Gbps` + Ryzen 5 7500F)**: Intel Arc A770 16GB (`acm-g10`, `16.0 Gbps` = `512 GB/s` raw pin, `429–438 GB/s` D2D, calibrated `safe_cap = 15.38 GiB`), PCIe Gen4 x16 (`22.95 H2D / 22.44 D2H GB/s`), AMD Ryzen 5 7500F (6C/12T Zen 4 AVX-512 VNNI, `63.7 GB/s` live @ `6T`), `91.7 GiB` DDR5-6400, NVMe L3 prefix cache.
- **Secondary Host (Arc A770 16GB @ `17.5 Gbps` + EPYC 7532)**: Intel Arc A770 16GB (`17.5 Gbps` = `560 GB/s` raw pin, `450.8 GB/s` D2D), AMD EPYC 7532 (32C Zen 2, container `cpuset` across `15` L3 CCX domains), `192 GiB` DDR4.
- **Runtime**: Ubuntu 26.04 Linux `xe`, Intel `compute-runtime 26.44.40734.8`, Level Zero `1.36.0`, `icpx 2026.2.1`, standalone `acm-g10` `.zebin_pack` (`128-GRF`, `0 B` spill, zero `libsycl`).
- **Release Line**: Measured on `v0.1.1`–`v0.2.0` (direct HF Safetensors engine, `0 B` compiled disk cache).

## Declarative Benchmark Matrix

<!-- BENCHMARK_MATRIX:START -->
Locked protocol SHA-256: `39368d7bdb78` (source: `benchmarks/matrix.json`).

### Layer 1: Hardware Roofline — Pure Only (`xedeek bench`, `spec = off`)

Cold salted prompts (`--pp 512,2048 --tg 128 --depth 0,4096 --warmup 1 --repetitions 2 --cache-mode cold`):

| Model | Quant | Host | Cold Load | `pp512` | `pp2048` | `tg128@d0` | `tg128@d4096` | Peak VRAM |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `Qwen4-35B-A3B` | `W3_GU_W4_DN` | `a770-16g-zen4` | `10.7 s` | `1,990.3 tok/s` | `2,036.2 tok/s` | `137.1 tok/s` | `95.7 tok/s` | `15.00 GiB` |
| `Qwen3.8-Flash-Next (180B)` | `W4A16_G128` | `a770-16g-zen4` | `45.1 s` | `446.0 tok/s` | `697.0 tok/s` | `54.0 tok/s` | `42.8 tok/s` | `15.21 GiB` |
| `Qwen3.8-Flash-Next (180B W3/W4)` | `W3_GU_W4_DN` | `a770-16g-zen4` | `40.0 s` | `468.3 tok/s` | `695.3 tok/s` | `51.0 tok/s` | `43.6 tok/s` | `15.26 GiB` |
| `Qwen3.5-35B-A3B` | `W4A16_G128` | `a770-16g-zen4` | `12.5 s` | `1,199.8 tok/s` | `1,179.0 tok/s` | `143.2 tok/s` | `114.3 tok/s` | `15.32 GiB` |
| `Qwen3-Coder-30B-A3B` | `W4A16_G128` | `a770-16g-zen4` | `8.3 s` | `1,493.4 tok/s` | `1,417.0 tok/s` | `142.5 tok/s` | `90.0 tok/s` | `15.28 GiB` |
| `Llama-3.1-8B-Instruct` | `W4A16_G128` | `a770-16g-zen4` | `5.3 s` | `3,715.7 tok/s` | `3,362.1 tok/s` | `86.5 tok/s` | `71.2 tok/s` | `4.93 GiB` |
| `Qwen3-30B-A3B` | `W4A16_G128` | `a770-16g-zen4` | `8.3 s` | `891.4 tok/s` | `869.8 tok/s` | `140.6 tok/s` | `89.8 tok/s` | `15.28 GiB` |
| `Qwen3.5-27B` | `W4A16_G128` | `a770-16g-zen4` | `9.2 s` | `899.9 tok/s` | `931.9 tok/s` | `27.0 tok/s` | `25.7 tok/s` | `13.58 GiB` |
| `Qwen3-8B` | `W4A16_G128` | `a770-16g-zen4` | `3.6 s` | `3,590.6 tok/s` | `3,226.7 tok/s` | `80.9 tok/s` | `65.8 tok/s` | `5.13 GiB` |
| `Inkling-2-Mini` | `NVFP4_G16` | `a770-16g-zen4` | `16.5 s` | `659.9 tok/s` | `623.7 tok/s` | `89.1 tok/s` | `71.0 tok/s` | `13.66 GiB` |
| `gpt-oss-20b` | `MXFP4_G32` | `a770-16g-zen4` | `12.8 s` | `622.4 tok/s` | `606.4 tok/s` | `108.7 tok/s` | `97.7 tok/s` | `11.08 GiB` |
| `GLM-4.7-Flash` | `W4A16_G128` | `a770-16g-zen4` | `8.9 s` | `697.8 tok/s` | `514.6 tok/s` | `59.4 tok/s` | `49.2 tok/s` | `15.31 GiB` |

### Layer 2: Real-Workload Speculative Decoding (`aiperf spec_bench`, `B=1`)

Locked dataset (`--public-dataset spec_bench --tokenizer builtin --warmup-request-count 8 --request-count 24 --random-seed 42`, `temperature=0.0`, `max_tokens=256`):

| Model | Strategy | Host | TTFT p50 | ITL p50 | User tok/s (p50 / mean) | Sys tok/s | Accept / T/STP | Speedup vs Pure |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `Qwen4-35B-A3B` | Pure | `a770-16g-zen4` | `98.0 ms` | `7.48 ms` | `133.7 / 133.1` | `126.1 tok/s` | — | `1.00x` |
| `Qwen4-35B-A3B` | Embedded MTP | `a770-16g-zen4` | `167.6 ms` | `6.44 ms` | `155.3 / 155.8` | `134.1 tok/s` | `53.5% / 1.53` | `1.17x` |
| `Qwen4-35B-A3B` | DFlash2 | `a770-16g-zen4` | `231.1 ms` | `9.19 ms` | `108.8 / 113.4` | `96.2 tok/s` | — | `0.85x` |
| `Qwen3.8-Flash-Next (180B)` | Pure | `a770-16g-zen4` | `531.5 ms` | `23.65 ms` | `42.3 / 42.8` | `38.2 tok/s` | — | `1.00x` |
| `Qwen3.8-Flash-Next (180B)` | Embedded MTP | `a770-16g-zen4` | `891.4 ms` | `21.15 ms` | `47.3 / 47.2` | `37.1 tok/s` | `69.5% / 1.69` | `1.10x` |
| `Qwen3.8-Flash-Next (180B)` | DFlash2 | `a770-16g-zen4` | `881.1 ms` | `33.34 ms` | `30.0 / 30.1` | `24.8 tok/s` | `— / 1.91` | `0.70x` |
| `Qwen3.8-Flash-Next (180B W3/W4)` | Pure | `a770-16g-zen4` | `426.8 ms` | `21.73 ms` | `46.0 / 45.9` | `41.9 tok/s` | — | `1.00x` |
| `Qwen3.8-Flash-Next (180B W3/W4)` | Embedded MTP | `a770-16g-zen4` | `945.3 ms` | `18.28 ms` | `54.7 / 53.4` | `41.2 tok/s` | — | `1.16x` |
| `Qwen3.8-Flash-Next (180B W3/W4)` | DFlash2 | `a770-16g-zen4` | `901.2 ms` | `28.57 ms` | `35.0 / 34.7` | `28.7 tok/s` | — | `0.76x` |
| `Qwen3.5-35B-A3B` | Pure | `a770-16g-zen4` | `97.2 ms` | `7.50 ms` | `133.3 / 130.5` | `123.4 tok/s` | — | `1.00x` |
| `Qwen3-Coder-30B-A3B` | Pure | `a770-16g-zen4` | `60.8 ms` | `7.11 ms` | `140.7 / 140.9` | `134.7 tok/s` | — | `1.00x` |
| `Llama-3.1-8B-Instruct` | Pure | `a770-16g-zen4` | `42.2 ms` | `11.63 ms` | `86.0 / 87.5` | `84.3 tok/s` | — | `1.00x` |
| `Qwen3-30B-A3B` | Pure | `a770-16g-zen4` | `63.8 ms` | `7.16 ms` | `139.7 / 140.5` | `133.7 tok/s` | — | `1.00x` |
| `Qwen3.5-27B` | Pure | `a770-16g-zen4` | `201.8 ms` | `37.07 ms` | `27.0 / 27.1` | `26.4 tok/s` | — | `1.00x` |
| `Qwen3.5-27B` | DFlash | `a770-16g-zen4` | `431.7 ms` | `20.03 ms` | `49.9 / 53.6` | `45.0 tok/s` | — | `1.98x` |
| `Qwen3-8B` | Pure | `a770-16g-zen4` | `46.2 ms` | `12.43 ms` | `80.5 / 80.6` | `79.0 tok/s` | — | `1.00x` |
| `Qwen3-8B` | DFlash | `a770-16g-zen4` | `123.1 ms` | `22.50 ms` | `44.5 / 51.0` | `46.5 tok/s` | — | `0.63x` |
| `Inkling-2-Mini` | Pure | `a770-16g-zen4` | `175.4 ms` | `11.35 ms` | `88.1 / 88.7` | `82.3 tok/s` | — | `1.00x` |
| `Inkling-2-Mini` | DSpark | `a770-16g-zen4` | `198.2 ms` | `22.08 ms` | `45.3 / 48.0` | `43.8 tok/s` | — | `0.54x` |
| `gpt-oss-20b` | Pure | `a770-16g-zen4` | `139.6 ms` | `9.20 ms` | `108.7 / 110.6` | `101.0 tok/s` | — | `1.00x` |
| `GLM-4.7-Flash` | Pure | `a770-16g-zen4` | `107.6 ms` | `19.03 ms` | `52.6 / 56.9` | `51.5 tok/s` | — | `1.00x` |

### Layer 3: Qualification (`xedeek qualify`, `--needle-ctx 16384`)

| Model | Host | Verdict | Gates | Peak VRAM |
|---|---|---|---|---:|
| `Qwen4-35B-A3B` | `a770-16g-zen4` | `PASS` | `6/6` | `15.47 GiB` |
| `Qwen3.8-Flash-Next (180B)` | `a770-16g-zen4` | `PASS` | `6/6` | `15.31 GiB` |
| `Qwen3.8-Flash-Next (180B W3/W4)` | `a770-16g-zen4` | `PASS` | `6/6` | `15.83 GiB` |
| `Qwen3.5-35B-A3B` | `a770-16g-zen4` | `PASS` | `6/6` | `15.71 GiB` |
| `Qwen3-Coder-30B-A3B` | `a770-16g-zen4` | `PASS` | `6/6` | `15.29 GiB` |
| `Llama-3.1-8B-Instruct` | `a770-16g-zen4` | `PASS` | `6/6` | `4.93 GiB` |
| `Qwen3-30B-A3B` | `a770-16g-zen4` | `PASS` | `6/6` | `15.29 GiB` |
| `Qwen3.5-27B` | `a770-16g-zen4` | `FAIL` | `5/6` | `13.58 GiB` |
| `Qwen3-8B` | `a770-16g-zen4` | `FAIL` | `5/6` | `5.13 GiB` |
| `Inkling-2-Mini` | `a770-16g-zen4` | `FAIL` | `5/6` | `14.53 GiB` |
| `gpt-oss-20b` | `a770-16g-zen4` | `PASS` | `6/6` | `11.09 GiB` |
| `GLM-4.7-Flash` | `a770-16g-zen4` | `PASS` | `6/6` | `15.34 GiB` |
<!-- BENCHMARK_MATRIX:END -->

## Notes

- **`Qwen4-35B-A3B`**: Peak continuous batching reaches `162.5 tok/s` at `B=4` (`15.7×` `16K` L2/L3 warm cache speedup), and its 27L CPU Vision encoder (`xedeek-hf::vision`) verifies at `cos = 0.99999998` with `0 B` VRAM. Embedded MTP (`155.8 tok/s`) outperforms standalone `DFlash2` (`113.4 tok/s`, `0.43 req/s`) on `W3_GU_W4_DN`.
- **`Qwen3.8-Flash-Next` (`180B`)**: Reaches `72.3 tok/s` on high-acceptance multi-turn code editing with `DFlash2` (`majflt = 0`), and `71.3 tok/s` MTP `d0` on the `192 GiB` Secondary Host (`ram_prewarm` + CCD-spread `16T` AVX2). Its `W3_GU_W4_DN` checkpoint (`fdkevin/Qwen3.8-Flash-Next-W3GuW4Dn-AutoRound`, 32 isolated pure-PLE shards) fits `+18` more hot experts in VRAM (`126/512`), cuts host RSS by `-8.20 GiB` (`55.13 GiB`, `Δmajflt = 0`, `Δswap = 0 B`), boosts Spec-Bench MTP by `+13.2%` (`53.43` mean / `54.71` p50 tok/s; L1 `tg128@d4096 = 56.96 tok/s`, `1.80 tok/stp`), and passes `6/6` `16K` qualify on both `mtp` (`16.0×` L1 speedup) and `pure` (`15.7×`).
- **`Qwen3.5-27B`**: `z-lab/Qwen3.5-27B-DFlash` delivers **`+97.6%`** on real-workload Spec-Bench (`53.56` vs `27.10 tok/s`) and **`2.27×`** on L1 `d4096` (`58.43` vs `25.70 tok/s`, `3.46 tok/stp`) while sharing Target's 4-bit LM head (`14.82 GiB` VRAM); warm `needle@16384` speeds up `22.4×` (`21.50 s` → `0.96 s`), and `reasoning` emits coherent `<think>` separation hitting prose/token budget.
- **`Qwen3-30B-A3B`**: Passes `6/6` `16K` qualify (`17.4×` warm needle speedup, `119/128` hot experts at `32K` `q8`; packs `128/128` resident at `16K` with `1.49 GiB` RSS), reaching `162.6 tok/s` at `B=2` continuous batching (`0.63 req/s` on Spec-Bench).
- **`Qwen3-8B`**: Reaches `155.48 tok/s` (`4.17 tok/stp`) with `DFlash` at `d4096` and `268.7 tok/s` at `B=8` continuous batching (`11.4×` warm `needle@16384` speedup); its `reasoning` gate exhausts the `1,024`-token cap inside `<think>` before closing `</think>`.
- **`Inkling-2-Mini`**: Lossless `NVFP4_G16` (`128/128` experts in `13.66 GiB` VRAM) reaches `104.93 tok/s` (`5.09 tok/stp`) with `DSpark` at `d4096`. On `qualify --needle-ctx 16384`, `load`/`chat`/`reasoning` (`955`)/`tools`/`memory` and BOTH needle retrieval turns (`t1_hit=true`, `t2_hit=true` at `15.4K` tokens) succeed; `needle` reports `FAIL` solely because `InklingTarget` does not yet implement L1 in-place prefix reuse (`t2_cached=0`).
- **`gpt-oss-20b`**: Native `MXFP4_G32` (`32/32` experts resident, `0.00 GiB` GTT) achieves `40.1×` L1 warm prefix-cache speedup on `needle@16384` (`0.700 s` Turn 2), `0.516 req/s` (`195.71` avg output tokens) on Spec-Bench, bit-exact cold/warm greedy parity, and boots native `128K` context in `12.25 GiB` VRAM / `0.00 GiB` GTT (`tg16@d512 = 105.50 tok/s`).
- **`GLM-4.7-Flash`**: Unified `MlaMoe` (compressed `672 B/tok/layer` `Q8_0_G32 + FP16 k_pe` MLA KV) achieves `68.0×` L1 warm prefix-cache speedup on `needle@16384` (`1.174 s` Turn 2), `0.304 req/s` (`169.25` avg output tokens) on Spec-Bench, bit-exact `541/541` cold/warm parity, fits `64/64` experts 100%-VRAM resident at `16K` (`15.25 GiB` VRAM / `1.85 GiB` RSS, `861.3 pp512` / `60.60 tg128`), and boots native `128K` in `15.30 GiB` VRAM / `0.03 GiB` GTT (`48/64` hot, `tg16@d512 = 51.00 tok/s`).

## Secondary Host (Arc A770 16GB @ `17.5 Gbps` + EPYC 7532)

- **GPU Bandwidth**: `17.5 Gbps` GDDR6 (`450.8 GB/s` D2D copy).
- **CCX-Aware CPU MoE**: Contiguous L3-CCX pinning (`20T` AVX2) achieves `24.5 GB/s` (`W4A16`) and `24.7 GB/s` (`W3A16`)—`+33.8%` and `+63.7%` over naive `26T` scatter (`1.24 µs` empty launch).
- **Virtualization Caveat**: VFIO GPU passthrough on this host caps PCIe D2H at `1.96 GB/s` (vs `22.44 GB/s` bare metal), which bounds hybrid CPU-cold MoE workloads that rely on D2H routing reads.

## Reproduce

Every benchmark protocol knob is locked in [benchmarks/matrix.json](../benchmarks/matrix.json) (schema: [schemas/benchmark-matrix.schema.json](../schemas/benchmark-matrix.schema.json)), using standardized vLLM / `llama-bench` definitions (`decode_tok_s = (gen - 1) / decode_s`, arrival-to-first-token `TTFT`). See [docs/WORKFLOWS.md](WORKFLOWS.md) for standalone `xedeek bench` / `qualify` flags and [docs/MODELS.md](MODELS.md) for model setup.

```bash
# 1. Run locked Layer 1 (xedeek bench Pure), Layer 2 (aiperf spec_bench), and Layer 3 (xedeek qualify)
uv run --frozen python tools/bench.py run --model qwen4-35b-a3b --host a770-16g-zen4 --layer all

# 2. Deterministically render tracked ledgers into docs/BENCHMARKS.md and verify zero protocol drift
just bench-render
just bench-check
```
