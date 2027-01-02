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
| [`Qwen4-35B-A3B (ModelOpt FP4)`](https://huggingface.co/nvidia/Qwen4-35B-A3B-FP4-Local) | `NVFP4_G16+MXFP8_G32` | `a770-16g-zen4` | `16.2 s` | `1,004.9 tok/s` | `1,195.2 tok/s` | `65.7 tok/s` | `65.2 tok/s` | `15.34 GiB` |
| [`Qwen4-35B-A3B (ISTA Q3_K_XXS)`](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) | `GGUF_Q3_K_XXS` | `a770-16g-zen4` | `10.1 s` | `1,119.2 tok/s` | `1,111.0 tok/s` | `85.3 tok/s` | `77.5 tok/s` | `12.38 GiB` |
| [`Qwen4-35B-A3B (ISTA IQ3_XXS)`](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) | `GGUF_IQ3_XXS` | `a770-16g-zen4` | `11.2 s` | `1,101.0 tok/s` | `1,095.2 tok/s` | `89.0 tok/s` | `84.0 tok/s` | `13.63 GiB` |
| [`Qwen4-35B-A3B (ISTA Q4_K_S)`](https://huggingface.co/ISTA-DASLab/Qwen4-35B-A3B-GSQ-RCO-GGUF) | `GGUF_Q4_K_S` | `a770-16g-zen4` | `13.3 s` | `841.6 tok/s` | `994.1 tok/s` | `73.8 tok/s` | `76.2 tok/s` | `15.44 GiB` |
| [`MiniCPM5-15B-A2.5B (Q4_K_M)`](https://huggingface.co/openbmb/MiniCPM5-15B-A2.5B-GGUF) | `GGUF_Q4_K_M` | `a770-16g-zen4` | `7.2 s` | `1,840.5 tok/s` | `1,768.7 tok/s` | `91.5 tok/s` | `68.4 tok/s` | `9.01 GiB` |
| [`Qwen3.8-Flash-Next (180B)`](https://huggingface.co/Intel/Qwen3.8-Flash-Next-W4A16-AutoRound) | `W4A16_G128` | `a770-16g-zen4` | `46.4 s` | `296.6 tok/s` | `389.5 tok/s` | `26.7 tok/s` | `24.2 tok/s` | `15.21 GiB` |
| [`Qwen3.8-Flash-Next (180B W3/W4)`](https://huggingface.co/fdkevin/Qwen3.8-Flash-Next-W3GuW4Dn-AutoRound) | `W3_GU_W4_DN` | `a770-16g-zen4` | `43.3 s` | `299.5 tok/s` | `396.5 tok/s` | `17.4 tok/s` | `16.9 tok/s` | `15.26 GiB` |
| [`NemoChonk-Nano-95B`](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview) | `MXFP4_G32` | `a770-16g-zen4` | `41.3 s` | `292.7 tok/s` | `362.0 tok/s` | `22.5 tok/s` | `24.4 tok/s` | `15.42 GiB` |
| [`Qwen3.5-35B-A3B`](https://huggingface.co/Intel/Qwen3.5-35B-A3B-int4-AutoRound) | `W4A16_G128` | `a770-16g-zen4` | `9.3 s` | `1,208.8 tok/s` | `1,184.8 tok/s` | `114.1 tok/s` | `111.0 tok/s` | `15.48 GiB` |
| [`Qwen3-Coder-30B-A3B`](https://huggingface.co/Intel/Qwen3-Coder-30B-A3B-Instruct-int4-AutoRound) | `W4A16_G128` | `a770-16g-zen4` | `8.3 s` | `1,477.3 tok/s` | `1,406.8 tok/s` | `139.5 tok/s` | `112.0 tok/s` | `15.36 GiB` |
| [`Llama-3.1-8B-Instruct`](https://huggingface.co/OPEA/Meta-Llama-3.1-8B-Instruct-int4-sym-inc) | `W4A16_G128` | `a770-16g-zen4` | `3.5 s` | `3,982.6 tok/s` | `3,617.1 tok/s` | `77.3 tok/s` | `70.9 tok/s` | `5.42 GiB` |
| [`Qwen3-30B-A3B`](https://huggingface.co/Intel/Qwen3-30B-A3B-Instruct-2507-int4-AutoRound) | `W4A16_G128` | `a770-16g-zen4` | `8.4 s` | `1,067.7 tok/s` | `1,042.9 tok/s` | `136.6 tok/s` | `111.6 tok/s` | `15.36 GiB` |
| [`Qwen3.5-27B`](https://huggingface.co/Intel/Qwen3.5-27B-int4-AutoRound) | `W4A16_G128` | `a770-16g-zen4` | `10.4 s` | `974.6 tok/s` | `939.8 tok/s` | `23.9 tok/s` | `22.9 tok/s` | `15.35 GiB` |
| [`Qwen3-8B`](https://huggingface.co/Intel/Qwen3-8B-int4-AutoRound) | `W4A16_G128` | `a770-16g-zen4` | `5.6 s` | `3,996.4 tok/s` | `3,581.4 tok/s` | `73.7 tok/s` | `66.7 tok/s` | `5.71 GiB` |
| [`Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) | `NVFP4_G16` | `a770-16g-zen4` | `17.7 s` | `644.1 tok/s` | `607.6 tok/s` | `59.5 tok/s` | `50.5 tok/s` | `15.27 GiB` |
| [`gpt-oss-20b`](https://huggingface.co/openai/gpt-oss-20b) | `MXFP4_G32+F16` | `a770-16g-zen4` | `12.2 s` | `1,117.1 tok/s` | `1,102.3 tok/s` | `86.2 tok/s` | `79.4 tok/s` | `11.99 GiB` |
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

### Layer 3: Qualification (`xedeek qualify`, `--needle-ctx 16384`)

| Model | Host | Verdict | Gates | Peak VRAM |
|---|---|---|---|---:|
| `Qwen3.8-Flash-Next (180B W3/W4)` | `a770-16g-epyc` | `PASS` | `6/6` | `15.58 GiB` |
| `NemoChonk-Nano-95B` | `a770-16g-epyc` | `PASS` | `6/6` | `15.00 GiB` |
| `gpt-oss-20b` | `a770-16g-epyc` | `PASS` | `6/6` | `11.08 GiB` |
| `GLM-4.7-Flash` | `a770-16g-epyc` | `PASS` | `6/6` | `14.93 GiB` |
| `NVIDIA-Nemotron-3.5-Lightning-30B-A3B (NVFP4)` | `a770-16g-zen4` | `PASS` | `6/6` | `15.45 GiB` |
| `NVIDIA-Nemotron-3.5-Lightning-30B-A3B (Q4_0)` | `a770-16g-zen4` | `PASS` | `6/6` | `15.35 GiB` |
| `Qwen4-35B-A3B (ModelOpt FP4)` | `a770-16g-zen4` | `PASS` | `6/6` | `14.64 GiB` |
| `Qwen4-35B-A3B (ISTA Q3_K_XXS)` | `a770-16g-zen4` | `PASS` | `6/6` | `12.38 GiB` |
| `Qwen4-35B-A3B (ISTA IQ3_XXS)` | `a770-16g-zen4` | `PASS` | `6/6` | `14.33 GiB` |
| `Qwen4-35B-A3B (ISTA Q4_K_S)` | `a770-16g-zen4` | `PASS` | `6/6` | `14.76 GiB` |
| `MiniCPM5-15B-A2.5B (Q4_K_M)` | `a770-16g-zen4` | `PASS` | `6/6` | `9.01 GiB` |
| `Qwen3.8-Flash-Next (180B)` | `a770-16g-zen4` | `PASS` | `6/6` | `15.21 GiB` |
| `Qwen3.8-Flash-Next (180B W3/W4)` | `a770-16g-zen4` | `PASS` | `6/6` | `15.26 GiB` |
| `NemoChonk-Nano-95B` | `a770-16g-zen4` | `PASS` | `6/6` | `15.30 GiB` |
| `Qwen3.5-35B-A3B` | `a770-16g-zen4` | `PASS` | `6/6` | `15.48 GiB` |
| `Qwen3-Coder-30B-A3B` | `a770-16g-zen4` | `PASS` | `6/6` | `15.36 GiB` |
| `Llama-3.1-8B-Instruct` | `a770-16g-zen4` | `PASS` | `6/6` | `5.42 GiB` |
| `Qwen3-30B-A3B` | `a770-16g-zen4` | `PASS` | `6/6` | `15.36 GiB` |
| `Qwen3.5-27B` | `a770-16g-zen4` | `PASS` | `6/6` | `15.35 GiB` |
| `Qwen3-8B` | `a770-16g-zen4` | `FAIL` | `5/6` | `5.71 GiB` |
| `Inkling-2-Mini` | `a770-16g-zen4` | `PASS` | `6/6` | `15.27 GiB` |
| `gpt-oss-20b` | `a770-16g-zen4` | `PASS` | `6/6` | `11.99 GiB` |
| `GLM-4.7-Flash` | `a770-16g-zen4` | `PASS` | `6/6` | `15.23 GiB` |
<!-- BENCHMARK_MATRIX:END -->

`5/6` qualify note: `Qwen3-8B` hits the `1,024`-tok `<think>` cap on `reasoning` (`chat`/`tools`/`needle`/`memory` PASS).

## Reproduce

```bash
uv run --frozen python tools/bench.py run --model qwen4-35b-a3b --host a770-16g-zen4 --layer all
just bench-render && just bench-check
```
