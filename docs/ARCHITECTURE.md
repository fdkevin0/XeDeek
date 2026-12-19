# Architecture

## Crates (`6/8` `#![forbid(unsafe_code)]`, zero `libsycl`/Python)

- **Safe**: `xedeek-core` (configs/XDG/quant), `xedeek-runtime` (trait, `llguidance`, `/metrics`, `/dashboard`), `xedeek-hf` (Safetensors repacker, `pull`, multi-EOS/ChatML/Inkling/Harmony/GLM-4/DS-V3/Tekken tokenizers, 0-VRAM ViT), `xedeek-server` (Axum OpenAI/SSE, UDS daemon), `xedeek-engine` (single `xedeek-gpu` thread isolating `libze_intel_gpu` TLS, family runners, spec decode, L1–L2 VRAM+NVMe KV, `TinyLFU`), `xedeek-cli` (CLI/`tui`).
- **Quarantined `unsafe`**: `xedeek-l0` (`libze_loader.so.1` FFI, `DeviceArena`, `ZebinPack`), `xedeek-cpu-moe` (AVX-512/AVX2 cold MoE, CCX `SpinPool`, `O_DIRECT`+`io_uring` `DirectIo`).
- **AOT (`src/kernels/`)**: ESIMD TUs → SHA-256 `XZBP` packs (`128-GRF`, `0 B` spill on `acm-g10`/`bmg-g21`; B580 untested).

## Invariants

- **Scheduling**: Multi-slot runners interleave chunked prefill and batched decode. Multimodal, grammar and logprob requests wait for exclusive use of slot 0. A declined speculative request enters ordinary admission in the same iteration.
- **Compute**: Bandwidth-bound decode (`(BW / Bytes) × Accepted`); `128-GRF`, `0 B` spill, `256 B` LSC (`L1::streaming, L2::cached`). `M=1` SLM Split-K GEMV (`W4`/`W3`/`NVFP4`/`MXFP4`), `M=2..8` XMX `dpas`, `M>8` XMX GEMM + FlashAttention-2 + WY-GDN.
- **Precision (Flash-Next)**: Each DHC block (`attn_hyper_connection`, `mlp_hyper_connection`, `hyper_connection_mixer`) probes both `down` and `up` tensors and packs as `Q8_0` unless the whole block is pre-quantized `W4A16_G128`; AutoRound PLE projections remain `W4A16_G128`.
- Speculative and ordinary decode use the same primary and additional stop tokens. A batch handoff transfers the sampler state. FlashNext caches only a verified target argmax for exact greedy reuse, and fingerprints the ordered DFlash2 feature layers.
- **MoE / PLE**: `TinyLFU`+`XDHOT02` hot VRAM; CCX `SpinPool` cold CPU; PLE uses mmap or `DirectIoUring`+FP16 LRU; CPU ViT uses `0 B` VRAM.
- With Qwen4 embedded MTP weights, in-memory W3 gate/up and W4 down banks use the same GPU reductions for resident and nonresident experts when each layer has at least one VRAM slot. Nonresident weights occupy pinned host slots. A promotion exchanges the weights in the two physical slots before publishing the new routing row. Counters still report actual VRAM hits. This also applies with speculation disabled.
- Hybrid MoE counts prompt rows as prefill, combines decode slots into one TinyLFU round, and counts only committed verification rows. Verification shares a round-robin swap budget across layers. Unrelated layers poll a pending copy. Reusing its layer or staging buffer requires completion.
- **Long Context**: QSA overflows to pinned Host-USM (`16K–128K`) & `DirectBlockIo` NVMe (`128K–1M`); `MlaMoe` compresses KV to `672 B/tok/layer` (`Q8_0 c_kv[512]`+`FP16 k_pe[64]`) via 32-thr XMX FlashDecoding; `NemoChonk` pairs 32 Householder-3 GDP layers, 8 sparse DSA NoPE MQA-1 (`head_dim=256`, Lightning Indexer + radix top-K) layers, FP32 3-stream Wide Residual, Shortcut Latent `MXFP4_G32` MoE (`XDHOT02` hot VRAM + AVX-512/AVX2 cold CPU), and Depth-3 MoE MTP with KV-only prefill; L1 VRAM + L2 NVMe (`DirectBlockIo` `1 MiB` `O_DIRECT`+`io_uring`) share prefix checkpoints with zero host-RAM KV pool.
- L2 publishes the new index before reclaiming retired blocks. Restores pin reads across batched I/O. Pending lookups follow the selected write through commit. Losing that write causes a cache miss. A failed publication defers reclamation and blocks new disk allocations until publication succeeds. Each cache directory has one writer.
- **Metrics**: `ttft_ms` = arrival to first token; decode = `(gen-1)/decode_s`; `/metrics` resets model histograms on swap.
