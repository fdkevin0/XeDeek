# Supported Models

Direct HF Safetensors (`0 B` cache) across 7 `ModelFamily` runners: AutoRound (`W3_GU_W4_DN`, `W4A16_G128`), `MXFP4_G32`, `NVFP4_G16`, symmetric GPTQ (`desc_act=false`), `compressed-tensors` (`g=128`), BF16/FP8.

## Verified Checkpoints

| Model (HF Link) | Family | Features | Ctx |
|---|---|---|---|
| [`Qwen4-35B-A3B` (`W3/W4`)](https://huggingface.co/fdkevin/Qwen4-35B-A3B-W3GuW4Dn-AutoRound) | `FlashNextMoe` | MTP, `DFlash2`, ViT | `256K` |
| [`Qwen3.8-Flash-Next` (`180B W3/W4`)](https://huggingface.co/fdkevin/Qwen3.8-Flash-Next-W3GuW4Dn-AutoRound) | `FlashNextMoe` | MTP, `DFlash2`, 32 PLE | `256K` |
| [`Qwen3.8-Flash-Next` (`180B W4`)](https://huggingface.co/Intel/Qwen3.8-Flash-Next-W4A16-AutoRound) | `FlashNextMoe` | MTP, `incoai/...-DFlash2` | `256K` |
| [`Qwen3.5-35B-A3B`](https://huggingface.co/Intel/Qwen3.5-35B-A3B-int4-AutoRound) | `FlashNextMoe` | Pure | `256K` |
| [`Qwen3-Coder-30B-A3B`](https://huggingface.co/Intel/Qwen3-Coder-30B-A3B-Instruct-int4-AutoRound) | `HybridMoe` | `PromptLookup` | `32K+` |
| [`Qwen3-30B-A3B`](https://huggingface.co/Intel/Qwen3-30B-A3B-Instruct-2507-int4-AutoRound) | `HybridMoe` | `DFlash`/`DFlash2` | `32K+` |
| [`Qwen3.5-27B`](https://huggingface.co/Intel/Qwen3.5-27B-int4-AutoRound) | `Qwen38Dense` | `z-lab/Qwen3.5-27B-DFlash` | `32K+` |
| [`Llama-3.1-8B-Instruct`](https://huggingface.co/OPEA/Meta-Llama-3.1-8B-Instruct-int4-sym-inc) | `Qwen3Dense` | Pure | `128K` |
| [`Qwen3-8B`](https://huggingface.co/Intel/Qwen3-8B-int4-AutoRound) | `Qwen3Dense` | `z-lab/Qwen3-8B-DFlash-b16`, `EAGLE-3` | `32K+` |
| [`Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) | `InklingLoopedMoe` | `NVFP4`, `DSpark` | `16K` |
| [`gpt-oss-20b`](https://huggingface.co/openai/gpt-oss-20b) | `GptOssMoe` | `MXFP4`, Harmony | `128K` |
| [`GLM-4.7-Flash`](https://huggingface.co/Intel/GLM-4.7-Flash-int4-AutoRound) | `MlaMoe` | Compressed MLA KV | `128K` |

Siblings: `DeepSeek-V3/R1` (`MlaMoe`), `Qwen4-35B-W4A16`, `Qwen3.8-27B`, `Qwen3.5-9B`, `Qwen3-Coder-Next`, `Qwen3-{0.6..32B}`, `Llama-3.2/3.3`, non-SWA `Mistral` (`hd=128`; >24B W4 > 16 GB).

## `models.json` & Capabilities

Path: `$XDG_CONFIG_HOME/xedeek/models.json` ([example](../examples/models.json.example), [schema](../schemas/models.schema.json)). Tokenizer, ViT, and embedded MTP auto-detect (`--no-spec` disables).

| Family | KV / PLE | Cache | Batch | Extra Knobs |
|---|---|---|---:|---|
| `FlashNextMoe` | `Q8` QSA · `ple_quant` | L1–L3 | `1..=8` | `vram_cap_gb` |
| `HybridMoe` | `kv_quant` (`q8`/`q4`) | L1–L3 | `1..=8` | `vram_cap_gb`, `vram_headroom_mb`, `moe_top_p` |
| `Qwen38Dense` | `Q8` | L1–L2 | `1..=4` | `l2_cache_mb` (KV+GDN) |
| `Qwen3Dense` | `kv_quant` (`q8`/`q4`) | L1–L2 | `1..=8` | `l2_cache_mb` |
| `InklingLoopedMoe` | `Q8_0` | — | `1` | `moe_top_p: 0.85, moe_min_k: 4` (`+7–11%`) |
| `GptOssMoe` | `Q8_0` | L1 | `1` | Harmony `<\|channel\|>` |
| `MlaMoe` | `Q8_0` MLA | L1–L2 | `1` | `vram_cap_gb`, `vram_headroom_mb` |

- **180B (`FlashNextMoe`)**: Prefer `W3/W4` + MTP (`k=1`); QSA overflows to Host-USM (`>16K`) & NVMe (`>128K`); `<=64 GiB` uses `O_TMPFILE`, `>=192 GiB` uses `ram_prewarm`.
- **`HybridMoe` / `MlaMoe`**: `xedeek doctor --tune` (`15.375 GiB`) packs `128/128` (`Qwen3-30B-A3B`) or `64/64` (`GLM-4.7-Flash`) VRAM at `16K`.
