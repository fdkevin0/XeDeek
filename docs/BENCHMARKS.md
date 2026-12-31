# Models & Benchmarks

Live `v0.1.1`–`main` measurements, direct HF Safetensors (`0 B` disk cache), `128-GRF` `0 B`-spill `.zebin_pack`, `compute-runtime 26.44.40734.8`, L0 `1.36.0`, `icpx 2026.2.1`:

- `a770-16g-zen4`: Arc A770 16GB (`16.0 Gbps`, `safe_cap 15.38 GiB`, PCIe4 x16), Ryzen 5 7500F (AVX-512), `91.7 GiB` DDR5, NVMe L3, Ubuntu 26.04 `xe`.
- `a770-16g-epyc`: Arc A770 16GB (`17.5 Gbps`, VFIO), EPYC 7532 (32C Zen 2 AVX2), `192 GiB` DDR4 (`ram_prewarm`).

## Declarative Benchmark Matrix

<!-- BENCHMARK_MATRIX:START -->
Locked protocol SHA-256: `39368d7bdb78` (source: `benchmarks/matrix.json`).

### Layer 1: Hardware Roofline — Pure Only (`xedeek bench`, `spec = off`)

Cold salted prompts (`--pp 512,2048 --tg 128 --depth 0,4096 --warmup 1 --repetitions 2 --cache-mode cold`):

| Model | Quant | Host | Cold Load | `pp512` | `pp2048` | `tg128@d0` | `tg128@d4096` | Peak VRAM |
|---|---|---|---:|---:|---:|---:|---:|---:|
| [`Qwen3.8-Flash-Next (180B W3/W4)`](https://huggingface.co/fdkevin/Qwen3.8-Flash-Next-W3GuW4Dn-AutoRound) | `W3_GU_W4_DN` | `a770-16g-epyc` | — | — | — | `42.2 tok/s` | `41.6 tok/s` | `15.58 GiB` |
| [`NemoChonk-Nano-95B`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) | `MXFP4_G32` | `a770-16g-epyc` | `50.3 s` | `92.7 tok/s` | `90.2 tok/s` | `25.6 tok/s` | `25.6 tok/s` | `14.99 GiB` |
| [`gpt-oss-20b`](https://huggingface.co/openai/gpt-oss-20b) | `MXFP4_G32+F16` | `a770-16g-epyc` | — | `1,412.3 tok/s` | `1,390.8 tok/s` | `110.2 tok/s` | `99.6 tok/s` | `11.08 GiB` |
| [`GLM-4.7-Flash`](https://huggingface.co/Intel/GLM-4.7-Flash-int4-AutoRound) | `W4A16+F16` | `a770-16g-epyc` | — | `1,338.1 tok/s` | `1,096.0 tok/s` | `80.4 tok/s` | `80.8 tok/s` | `14.90 GiB` |
| [`NVIDIA-Nemotron-3.5-Lightning-30B-A3B (NVFP4)`](https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-NVFP4) | `NVFP4_G16+FP8_E4M3` | `a770-16g-zen4` | `10.2 s` | `674.9 tok/s` | `676.6 tok/s` | `94.0 tok/s` | `94.4 tok/s` | `15.43 GiB` |
| [`NVIDIA-Nemotron-3.5-Lightning-30B-A3B (Q4_0)`](https://huggingface.co/ggml-org/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-GGUF) | `GGUF_Q4_0` | `a770-16g-zen4` | `11.1 s` | `617.5 tok/s` | `589.4 tok/s` | `85.0 tok/s` | `88.9 tok/s` | `15.35 GiB` |
| [`Qwen4-35B-A3B (ModelOpt FP4)`](https://huggingface.co/nvidia/Qwen4-35B-A3B-FP4-Local) | `NVFP4_G16+MXFP8_G32` | `a770-16g-zen4` | `11.4 s` | `728.3 tok/s` | `811.0 tok/s` | `45.9 tok/s` | `46.2 tok/s` | `15.41 GiB` |
| [`Qwen4-35B-A3B (ISTA Q3_K_XXS)`](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) | `GGUF_Q3_K_XXS` | `a770-16g-zen4` | `10.1 s` | `1,119.2 tok/s` | `1,111.0 tok/s` | `85.3 tok/s` | `77.5 tok/s` | `12.38 GiB` |
| [`Qwen4-35B-A3B (ISTA IQ3_XXS)`](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) | `GGUF_IQ3_XXS` | `a770-16g-zen4` | `7.8 s` | `1,080.0 tok/s` | `1,071.8 tok/s` | `90.6 tok/s` | `85.6 tok/s` | `13.63 GiB` |
| [`MiniCPM5-15B-A2.5B (Q4_K_M)`](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-GGUF) | `GGUF_Q4_K_M` | `a770-16g-zen4` | `7.2 s` | `1,840.5 tok/s` | `1,768.7 tok/s` | `91.5 tok/s` | `68.4 tok/s` | `9.01 GiB` |
| [`Qwen3.8-Flash-Next (180B)`](https://huggingface.co/Intel/Qwen3.8-Flash-Next-W4A16-AutoRound) | `W4A16_G128` | `a770-16g-zen4` | `45.1 s` | `446.0 tok/s` | `697.0 tok/s` | `54.0 tok/s` | `42.8 tok/s` | `15.21 GiB` |
| [`Qwen3.8-Flash-Next (180B W3/W4)`](https://huggingface.co/fdkevin/Qwen3.8-Flash-Next-W3GuW4Dn-AutoRound) | `W3_GU_W4_DN` | `a770-16g-zen4` | `40.0 s` | `468.3 tok/s` | `695.3 tok/s` | `53.8 tok/s` | `51.0 tok/s` | `15.26 GiB` |
| [`NemoChonk-Nano-95B`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) | `MXFP4_G32` | `a770-16g-zen4` | `41.3 s` | `292.7 tok/s` | `362.0 tok/s` | `22.5 tok/s` | `24.4 tok/s` | `15.42 GiB` |
| [`Qwen3.5-35B-A3B`](https://huggingface.co/Intel/Qwen3.5-35B-A3B-int4-AutoRound) | `W4A16_G128` | `a770-16g-zen4` | `9.3 s` | `1,208.8 tok/s` | `1,184.8 tok/s` | `114.1 tok/s` | `111.0 tok/s` | `15.48 GiB` |
| [`Qwen3-Coder-30B-A3B`](https://huggingface.co/Intel/Qwen3-Coder-30B-A3B-Instruct-int4-AutoRound) | `W4A16_G128` | `a770-16g-zen4` | `8.3 s` | `1,477.3 tok/s` | `1,406.8 tok/s` | `139.5 tok/s` | `112.0 tok/s` | `15.36 GiB` |
| [`Llama-3.1-8B-Instruct`](https://huggingface.co/OPEA/Meta-Llama-3.1-8B-Instruct-int4-sym-inc) | `W4A16_G128` | `a770-16g-zen4` | `5.3 s` | `3,715.7 tok/s` | `3,362.1 tok/s` | `86.5 tok/s` | `71.2 tok/s` | `4.93 GiB` |
| [`Qwen3-30B-A3B`](https://huggingface.co/Intel/Qwen3-30B-A3B-Instruct-2507-int4-AutoRound) | `W4A16_G128` | `a770-16g-zen4` | `8.3 s` | `891.4 tok/s` | `869.8 tok/s` | `140.6 tok/s` | `89.8 tok/s` | `15.28 GiB` |
| [`Qwen3.5-27B`](https://huggingface.co/Intel/Qwen3.5-27B-int4-AutoRound) | `W4A16_G128` | `a770-16g-zen4` | `9.2 s` | `899.9 tok/s` | `931.9 tok/s` | `27.0 tok/s` | `25.7 tok/s` | `13.58 GiB` |
| [`Qwen3-8B`](https://huggingface.co/Intel/Qwen3-8B-int4-AutoRound) | `W4A16_G128` | `a770-16g-zen4` | `3.6 s` | `3,590.6 tok/s` | `3,226.7 tok/s` | `80.9 tok/s` | `65.8 tok/s` | `5.13 GiB` |
| [`Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) | `NVFP4_G16` | `a770-16g-zen4` | `16.5 s` | `659.9 tok/s` | `623.7 tok/s` | `89.1 tok/s` | `71.0 tok/s` | `13.66 GiB` |
| [`gpt-oss-20b`](https://huggingface.co/openai/gpt-oss-20b) | `MXFP4_G32+F16` | `a770-16g-zen4` | `13.5 s` | `458.6 tok/s` | `458.5 tok/s` | `80.3 tok/s` | `72.9 tok/s` | `11.99 GiB` |
| [`GLM-4.7-Flash`](https://huggingface.co/Intel/GLM-4.7-Flash-int4-AutoRound) | `W4A16+F16` | `a770-16g-zen4` | `9.3 s` | `476.2 tok/s` | `443.7 tok/s` | `61.3 tok/s` | `56.6 tok/s` | `15.23 GiB` |

### Layer 2: Real-Workload Speculative Decoding (`aiperf spec_bench`, `B=1`)

Locked dataset (`--public-dataset spec_bench --tokenizer builtin --warmup-request-count 8 --request-count 24 --random-seed 42`, `temperature=0.0`, `max_tokens=256`):

| Model | Strategy | Host | TTFT p50 | ITL p50 | User tok/s (p50 / mean) | Sys tok/s | Accept / T/STP | Speedup vs Pure |
|---|---|---|---:|---:|---:|---:|---:|---:|
| `Qwen3.8-Flash-Next (180B W3/W4)` | Pure | `a770-16g-epyc` | — | — | `37.7 tok/s` | — | — | `1.00x` |
| `Qwen3.8-Flash-Next (180B W3/W4)` | Embedded MTP | `a770-16g-epyc` | — | `20.14 ms` | `49.6 / 48.8` | `37.3 tok/s` | — | `1.29x` |
| `NemoChonk-Nano-95B` | Pure | `a770-16g-epyc` | `546.9 ms` | `38.09 ms` | `26.2 / 26.3` | `24.3 tok/s` | — | `1.00x` |
| `NemoChonk-Nano-95B` | Embedded MTP | `a770-16g-epyc` | `613.1 ms` | `29.30 ms` | `34.1 / 34.0` | `29.9 tok/s` | `55.4% / 2.04` | `1.30x` |
| `gpt-oss-20b` | Pure | `a770-16g-epyc` | `112.8 ms` | — | `110.8 / 112.4` | `104.4 tok/s` | — | `1.00x` |
| `GLM-4.7-Flash` | Pure | `a770-16g-epyc` | — | `11.15 ms` | `89.7 / 90.9` | `86.5 tok/s` | — | `1.00x` |
| `Qwen3.8-Flash-Next (180B)` | Pure | `a770-16g-zen4` | `531.5 ms` | `23.65 ms` | `42.3 / 42.8` | `38.2 tok/s` | — | `1.00x` |
| `Qwen3.8-Flash-Next (180B)` | Embedded MTP | `a770-16g-zen4` | `891.4 ms` | `21.15 ms` | `47.3 / 47.2` | `37.1 tok/s` | `69.5% / 1.69` | `1.10x` |
| `Qwen3.8-Flash-Next (180B)` | DFlash2 | `a770-16g-zen4` | `881.1 ms` | `33.34 ms` | `30.0 / 30.1` | `24.8 tok/s` | `— / 1.91` | `0.70x` |
| `Qwen3.8-Flash-Next (180B W3/W4)` | Pure | `a770-16g-zen4` | `426.8 ms` | `21.73 ms` | `46.0 / 46.4` | `41.9 tok/s` | — | `1.00x` |
| `Qwen3.8-Flash-Next (180B W3/W4)` | Embedded MTP | `a770-16g-zen4` | `924.3 ms` | `17.91 ms` | `55.8 / 55.6` | `41.9 tok/s` | `74.8% / 1.75` | `1.20x` |
| `Qwen3.8-Flash-Next (180B W3/W4)` | DFlash2 | `a770-16g-zen4` | `901.2 ms` | `28.57 ms` | `35.0 / 34.7` | `28.7 tok/s` | — | `0.75x` |
| `Llama-3.1-8B-Instruct` | Pure | `a770-16g-zen4` | `42.2 ms` | `11.63 ms` | `86.0 / 87.5` | `84.3 tok/s` | — | `1.00x` |
| `Qwen3-30B-A3B` | Pure | `a770-16g-zen4` | `63.8 ms` | `7.16 ms` | `139.7 / 140.5` | `133.7 tok/s` | — | `1.00x` |
| `Qwen3.5-27B` | Pure | `a770-16g-zen4` | `201.8 ms` | `37.07 ms` | `27.0 / 27.1` | `26.4 tok/s` | — | `1.00x` |
| `Qwen3.5-27B` | DFlash | `a770-16g-zen4` | `431.7 ms` | `20.03 ms` | `49.9 / 53.6` | `45.0 tok/s` | — | `1.98x` |
| `Qwen3-8B` | Pure | `a770-16g-zen4` | `46.2 ms` | `12.43 ms` | `80.5 / 80.6` | `79.0 tok/s` | — | `1.00x` |
| `Qwen3-8B` | DFlash | `a770-16g-zen4` | `123.1 ms` | `22.50 ms` | `44.5 / 51.0` | `46.5 tok/s` | — | `0.63x` |
| `Inkling-2-Mini` | Pure | `a770-16g-zen4` | `175.4 ms` | `11.35 ms` | `88.1 / 88.7` | `82.3 tok/s` | — | `1.00x` |
| `Inkling-2-Mini` | DSpark | `a770-16g-zen4` | `198.2 ms` | `22.08 ms` | `45.3 / 48.0` | `43.8 tok/s` | — | `0.54x` |

### Layer 3: Qualification (`xedeek qualify`, `--needle-ctx 16384`)

| Model | Host | Verdict | Gates | Peak VRAM |
|---|---|---|---|---:|
| `Qwen3.8-Flash-Next (180B W3/W4)` | `a770-16g-epyc` | `PASS` | `6/6` | `15.58 GiB` |
| `NemoChonk-Nano-95B` | `a770-16g-epyc` | `PASS` | `6/6` | `15.00 GiB` |
| `gpt-oss-20b` | `a770-16g-epyc` | `PASS` | `6/6` | `11.08 GiB` |
| `GLM-4.7-Flash` | `a770-16g-epyc` | `PASS` | `6/6` | `14.93 GiB` |
| `NVIDIA-Nemotron-3.5-Lightning-30B-A3B (NVFP4)` | `a770-16g-zen4` | `PASS` | `6/6` | `15.45 GiB` |
| `NVIDIA-Nemotron-3.5-Lightning-30B-A3B (Q4_0)` | `a770-16g-zen4` | `PASS` | `6/6` | `15.35 GiB` |
| `Qwen4-35B-A3B (ModelOpt FP4)` | `a770-16g-zen4` | `PASS` | `6/6` | `15.50 GiB` |
| `Qwen4-35B-A3B (ISTA Q3_K_XXS)` | `a770-16g-zen4` | `PASS` | `6/6` | `12.38 GiB` |
| `Qwen4-35B-A3B (ISTA IQ3_XXS)` | `a770-16g-zen4` | `PASS` | `6/6` | `14.27 GiB` |
| `MiniCPM5-15B-A2.5B (Q4_K_M)` | `a770-16g-zen4` | `PASS` | `6/6` | `9.01 GiB` |
| `Qwen3.8-Flash-Next (180B)` | `a770-16g-zen4` | `PASS` | `6/6` | `15.31 GiB` |
| `Qwen3.8-Flash-Next (180B W3/W4)` | `a770-16g-zen4` | `PASS` | `6/6` | `15.96 GiB` |
| `NemoChonk-Nano-95B` | `a770-16g-zen4` | `PASS` | `6/6` | `15.30 GiB` |
| `Qwen3.5-35B-A3B` | `a770-16g-zen4` | `PASS` | `6/6` | `15.48 GiB` |
| `Qwen3-Coder-30B-A3B` | `a770-16g-zen4` | `PASS` | `6/6` | `15.36 GiB` |
| `Llama-3.1-8B-Instruct` | `a770-16g-zen4` | `PASS` | `6/6` | `4.93 GiB` |
| `Qwen3-30B-A3B` | `a770-16g-zen4` | `PASS` | `6/6` | `15.29 GiB` |
| `Qwen3.5-27B` | `a770-16g-zen4` | `FAIL` | `5/6` | `13.58 GiB` |
| `Qwen3-8B` | `a770-16g-zen4` | `FAIL` | `5/6` | `5.13 GiB` |
| `Inkling-2-Mini` | `a770-16g-zen4` | `FAIL` | `5/6` | `14.53 GiB` |
| `gpt-oss-20b` | `a770-16g-zen4` | `PASS` | `6/6` | `11.99 GiB` |
| `GLM-4.7-Flash` | `a770-16g-zen4` | `PASS` | `6/6` | `15.23 GiB` |
<!-- BENCHMARK_MATRIX:END -->

`5/6` qualify notes: `Qwen3-8B`/`Qwen3.5-27B` hit the `1,024`-tok `<think>` cap on `reasoning`; `Qwen3-Coder-30B-A3B` is a non-thinking Instruct model (`FAIL_REASONING`, `chat`/`tools`/`needle`/`memory` PASS); `Inkling-2-Mini` and `Qwen3.5-35B-A3B` pass both `16K` needles (`t1_hit`/`t2_hit=true`) without L1 prefix reuse (`t2_cached=0`).

## Reproduce

```bash
uv run --frozen python tools/bench.py run --model qwen4-35b-a3b --host a770-16g-zen4 --layer all
just bench-render && just bench-check
```
