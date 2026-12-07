# XeDeek Benchmarks

Single source of truth for measured Intel Arc A770 and host CPU MoE performance. Every figure below is measured live using Pure-Rust direct HuggingFace Safetensors loading with **`0 B` compiled disk cache**.

## Testbed

- **Primary Host (Arc A770 16GB @ `16.0 Gbps` + Ryzen 5 7500F)**: Intel Arc A770 16GB (`acm-g10`, `16.0 Gbps` = `512 GB/s` raw pin, `429–438 GB/s` D2D, calibrated `safe_cap = 15.38 GiB`), PCIe Gen4 x16 (`22.95 H2D / 22.44 D2H GB/s`), AMD Ryzen 5 7500F (6C/12T Zen 4 AVX-512 VNNI, `63.7 GB/s` live @ `6T`), `91.7 GiB` DDR5-6400, NVMe L3 prefix cache.
- **Secondary Host (Arc A770 16GB @ `17.5 Gbps` + EPYC 7532)**: Intel Arc A770 16GB (`17.5 Gbps` = `560 GB/s` raw pin, `450.8 GB/s` D2D), AMD EPYC 7532 (32C Zen 2, container `cpuset` across `15` L3 CCX domains), `192 GiB` DDR4.
- **Runtime**: Ubuntu 26.04 Linux `xe`, Intel `compute-runtime 26.44.40734.8`, Level Zero `1.36.0`, `icpx 2026.2.1`, standalone `acm-g10` `.zebin_pack` (`128-GRF`, `0 B` spill, zero `libsycl`).
- **Release Line**: Measured on `v0.1.1` (direct HF Safetensors engine, `0 B` compiled disk cache).

## Offline Hardware (`xedeek bench`)

Cold salted prompts (`--cache-mode cold --warmup 1 --repetitions 2`, greedy `temp = 0.0`), measured on the Primary Host:

| Model | Quant | Cold Load | `pp512` | `pp2048` | Pure `tg128` | Spec `tg128` | Peak VRAM |
|---|---|---:|---:|---:|---:|---:|---:|
| `Qwen4-35B-A3B` | `W3_GU_W4_DN` | `10.9 s` | `1,992 tok/s` | `2,028 tok/s` | `137.4 tok/s` | `155.2 tok/s` (MTP) | `14.9 / 15.4 GiB` |
| `Qwen3.8-Flash-Next` (180B) | `W4A16_G128` | `76.7 s` | `93 tok/s` | `417 tok/s` | `16.9 tok/s` (`d0`) | `41.5 tok/s` (MTP `d512`) | `15.3 GiB` |
| `Qwen3-30B-A3B` | `W4A16_G128` | `10.2 s` | `2,087 tok/s` | `1,964 tok/s` | `161.4 tok/s` | — | `15.2 GiB` |
| `Qwen3.5-27B` | `W4A16_G128` | `16.0 s` | `991 tok/s` | `951 tok/s` | `27.0 tok/s` | `82.3 tok/s` (DFlash) | `12.8 / 14.1 GiB` |
| `Qwen3-8B` | `W4A16_G128` | `4.1 s` | `4,222 tok/s` | `3,233 tok/s` | `80.9 tok/s` | `196.9 tok/s` (DFlash) | `4.3 / 5.2 GiB` |
| `Inkling-2-Mini` | `NVFP4_G16` | `20.1 s` | `739 tok/s` | `692 tok/s` | `90.1 tok/s` | `131.3 tok/s` (DSpark) | `13.7 / 13.9 GiB` |

Notes:

- `Qwen4-35B-A3B` runs `256/256` experts resident in VRAM (`Q8_0` LM head retained) with `ram_prewarm` BF16 PLE mmap at calibrated `15.375 GiB` for both pure decode and `B=1` embedded MTP (`k=1`; `Spec tg128` measured at `d0`, `α=0.54`).
- `Qwen3.8-Flash-Next` (`180B`, `48L × 512E`) automatically streams cold experts into an unlinked `O_TMPFILE` mmap (`0 B` persistent disk cache) paired with `bf16-mmap` PLE so both share Linux page cache smoothly on `91.7 GiB` RAM (`bf16-mmap` beats `--ple-quant w4` by `1.8–2.7×`; `pp2048` is `417 tok/s` with `DFlash2` and `340 tok/s` with embedded MTP).
- `Qwen3-30B-A3B` runs `128/128` experts resident in VRAM at calibrated `15.375 GiB` (`1.49 GiB` host RSS).
- `Qwen3-8B` and `Qwen4-35B-A3B` speculative rows use synthesized `32K` `W4A16_G128` pruned draft LM heads; `Qwen3.5-27B` shares Target's full-vocab 4-bit LM head (`83.7%` D2D ceiling on pure decode).
- `Inkling-2-Mini` `pp512`/`pp2048` reflect Dynamic Top-K (`0.85/4`; exact top-8 prefill is `664` / `628 tok/s`) with per-head `Q8_0` KV (`16K` context in `13.66 GiB` VRAM).

## Online Serving & Qualification (`xedeek bench serve` & `xedeek qualify`)

Continuous-batching sweeps at `ISL = 512, OSL = 128, ignore_eos = true` plus live 5-gate qualification (`load`, `chat`, `reasoning`, `tools`, `needle`, DRM memory) on the Primary Host:

| Model | `B=1` Decode | Peak Batch (Sys Out) | Warm Prefix Cache | Qualification | Peak VRAM |
|---|---:|---:|---|---|---:|
| `Qwen4-35B-A3B` | `140.8 tok/s` (MTP) | `162.5 tok/s` (`B=4`) | `15.7×` (`16K` L2/L3) | `16K` needle, reasoning, tools PASS | `15.4 GiB` |
| `Qwen3.8-Flash-Next` (180B) | `28.6 tok/s` (DFlash2) | `B=1` | `16,073` cached (`1.04 s` @ `16K`) | `6/6` `16K` PASS (`chat`, `reasoning`, `tools`, `needle`) | `15.3 GiB` (`60.8 GiB` RSS) |
| `Qwen3-30B-A3B` | `136.8 tok/s` | `162.6 tok/s` (`B=2`) | `16.0×` (`8K` L2) | `8K` needle, chat, tools PASS | `15.2 GiB` |
| `Qwen3.5-27B` | `39.3 tok/s` (DFlash) | `38.1 tok/s` (`B=2`) | `13.7×` pure / `6.2×` DFlash (`8K` L2) | `8K` needle, chat, tools PASS | `12.8 / 14.1 GiB` |
| `Qwen3-8B` | `92.8 tok/s` (DFlash) | `268.7 tok/s` (`B=8`) | `7,680` cached (`0.34 s` @ `8K`) | `8K` needle, chat, tools PASS | `5.2 / 9.7 GiB` |
| `Inkling-2-Mini` | `80.9 tok/s` (`1.07 s` TTFT) | `B=1` only | N/A | `8K` needle, chat, reasoning, tools PASS | `13.7 / 14.5 GiB` |

Notes:

- `Qwen4-35B-A3B` pure `B=1` serving reaches `129.2 tok/s` per-user (`95.1 tok/s` sys, `363.3 ms` TTFT, `14.9 GiB` VRAM); standalone `RadixArk/Qwen4-35B-A3B-Dflash2` reaches `95.9 tok/s` per-user at `B=1` (`14.4 GiB` VRAM), while embedded MTP (`k=1`) is faster on AutoRound `W3_GU_W4_DN`.
- `Qwen3.8-Flash-Next` (`180B` + `DFlash2`, `B=1`) reaches `28.6 tok/s` mean (`p50 31.4`, peaking `36.1 tok/s` warm) and passes all `6/6` `16K` qualification gates (`chat`, `reasoning`, `tools`, `needle`, `memory`).
- `Qwen4-35B-A3B` `chat` gate hits the default `512`-token length cap with coherent non-looping output; `Qwen3-8B` and `Qwen3.5-27B` `reasoning` gates exceed the default token budget inside `<think>` blocks; `Qwen3-30B-A3B-Instruct-2507` is a non-thinking checkpoint (`exact_match = true`, `think_sep = false`).
- `Qwen4-35B-A3B` CPU Vision encoder (`xedeek-hf::vision`, 27L ViT) verifies at `cos = 0.99999998` with `0 B` VRAM.

## Secondary Host (Arc A770 16GB @ `17.5 Gbps` + EPYC 7532)

- **GPU Bandwidth**: `17.5 Gbps` GDDR6 (`450.8 GB/s` D2D copy).
- **CCX-Aware CPU MoE**: Contiguous L3-CCX pinning (`20T` AVX2) achieves `24.5 GB/s` (`W4A16`) and `24.7 GB/s` (`W3A16`)—`+33.8%` and `+63.7%` over naive `26T` scatter (`1.24 µs` empty launch).
- **Virtualization Caveat**: VFIO GPU passthrough on this host caps PCIe D2H at `1.96 GB/s` (vs `22.44 GB/s` bare metal), which bounds hybrid CPU-cold MoE workloads that rely on D2H routing reads.

## Reproduce

Every metric uses the standardized vLLM / `llama-bench` definitions (`decode_tok_s = (gen - 1) / decode_s`, user-perceived arrival-to-first-token `TTFT`). See [docs/WORKFLOWS.md](WORKFLOWS.md) for all flags and [docs/MODELS.md](MODELS.md) for model setup.

```bash
# 1. Offline hardware sweep (cold salted prompts, Markdown output)
xedeek bench qwen4-35b-a3b \
  --pp 512,2048,4096 --tg 128 --depth 0,512,4096 \
  --warmup 1 --repetitions 3 --cache-mode cold --format markdown

# 2. Online continuous-batching sweep (client-side SSE TTFT/ITL/TPOT)
xedeek bench serve \
  --model qwen4-35b-a3b --base-url http://127.0.0.1:8080 \
  --concurrency 1 --isl 512 --osl 128 --prompts 8 --warmup 1 --ignore-eos --format markdown

# 3. Live 5-gate qualification & DRM VRAM/RSS audit
xedeek qualify --base-url http://127.0.0.1:8080 --model qwen4-35b-a3b --needle-ctx 16384
```
