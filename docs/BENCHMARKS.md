# XeDeek Benchmarks

Live `v0.1.1`–`v0.2.0` measurements, direct HF Safetensors (`0 B` disk cache), Ubuntu 26.04 `xe`, `compute-runtime 26.44.40734.8`, L0 `1.36.0`, `icpx 2026.2.1`, `128-GRF` `0 B`-spill `.zebin_pack`.

- **`a770-16g-zen4`**: A770 16GB (`16.0 Gbps`, `429–438 GB/s` D2D, `safe_cap 15.38 GiB`, PCIe4 x16 `22.95/22.44 GB/s`), Ryzen 5 7500F (6C AVX-512, `63.7 GB/s`), `91.7 GiB` DDR5, NVMe L3.
- **`a770-16g-epyc`**: A770 16GB (`17.5 Gbps`, `450.8 GB/s` D2D, VFIO D2H `1.96 GB/s`), EPYC 7532 (32C Zen 2, `192 GiB` DDR4; CCX `20T` AVX2 `24.5/24.7 GB/s`, `+34–64%`).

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

- **Batch / ViT**: `Qwen3-8B` `268.7` (`B=8`), `Qwen3-30B-A3B` `162.6` (`B=2`), `Qwen4-35B-A3B` `162.5` (`B=4`; 27L CPU ViT `cos=0.99999998`, `0 B` VRAM).
- **180B**: `W3/W4` `+18` hot VRAM (`126/512`), `-8.2 GiB` RSS (`55.1 GiB`, `Δmajflt=0`, `Δswap=0`), `57.0` L1 MTP `d4096`; `DFlash2` code `72.3`; EPYC `192 GiB` MTP `d0` `71.3`.
- **`128K` / `16K`**: `gpt-oss-20b` `128K` `12.25G` VRAM / `0 GTT` (`105.5 tok/s`, `40.1×` needle); `GLM-4.7-Flash` `16K` `64/64` VRAM (`15.25G`/`1.85G` RSS, `861 pp512`, `60.6 tg128`) & `128K` `15.30G` (`48/64`, `51.0 tg16`, `68.0×` needle).
- **L1 Spec (`d4096`)**: `Qwen3-8B` DFlash `155.5` (`4.17 t/s`), `Inkling-2-Mini` DSpark `104.9` (`5.09 t/s`), `Qwen3.5-27B` DFlash `58.4` (`3.46 t/s`).
- **`5/6` Causes**: `Qwen3-8B`/`Qwen3.5-27B` hit `1,024`-tok `<think>` cap on `reasoning`; `Inkling-2-Mini` passes both `16K` needles (`t1_hit`/`t2_hit=true`) without L1 prefix reuse (`t2_cached=0`).

## Reproduce

[benchmarks/matrix.json](../benchmarks/matrix.json) ([schema](../schemas/benchmark-matrix.schema.json)); [WORKFLOWS.md](WORKFLOWS.md), [MODELS.md](MODELS.md).

```bash
uv run --frozen python tools/bench.py run --model qwen4-35b-a3b --host a770-16g-zen4 --layer all
just bench-render && just bench-check
```
