# Supported Models & `models.json` Recipes

XeDeek loads **standard HuggingFace Safetensors directories** directly with zero conversion and zero disk caching across 7 target `ModelFamily` implementations. Supported weight formats: Intel AutoRound (`W3_GU_W4_DN`, `W4A16_G128`), native lossless `MXFP4_G32` and `NVFP4_G16`, symmetric GPTQ (`sym=true, desc_act=false`), symmetric `compressed-tensors` (`g=128`), and unquantized BF16/FP8 (quantized on load).

## Verified HuggingFace Checkpoints

| Model | `ModelFamily` | Verified HF Repo | Quant | Spec / Vision | Max Ctx |
|---|---|---|---|---|---|
| `Qwen4-35B-A3B` | `FlashNextMoe` | [`fdkevin/Qwen4-35B-A3B-W3GuW4Dn-AutoRound`](https://huggingface.co/fdkevin/Qwen4-35B-A3B-W3GuW4Dn-AutoRound) | `W3_GU_W4_DN` | Embedded MTP, `DFlash2`, CPU ViT | `256K` |
| `Qwen3.8-Flash-Next` (180B W3/W4) | `FlashNextMoe` | [`fdkevin/Qwen3.8-Flash-Next-W3GuW4Dn-AutoRound`](https://huggingface.co/fdkevin/Qwen3.8-Flash-Next-W3GuW4Dn-AutoRound) | `W3_GU_W4_DN` | Embedded MTP (`+13%` vs W4), `DFlash2`, 32 pure-PLE shards | `256K` |
| `Qwen3.8-Flash-Next` (180B) | `FlashNextMoe` | [`Intel/Qwen3.8-Flash-Next-W4A16-AutoRound`](https://huggingface.co/Intel/Qwen3.8-Flash-Next-W4A16-AutoRound) | `W4A16_G128` | Embedded MTP, `incoai/Qwen3.8-Flash-Next-DFlash2` | `256K` |
| `Qwen3.5-35B-A3B` | `FlashNextMoe` | [`Intel/Qwen3.5-35B-A3B-int4-AutoRound`](https://huggingface.co/Intel/Qwen3.5-35B-A3B-int4-AutoRound) | `W4A16_G128` | Pure (`16K` 6/6 qualify) | `256K` |
| `Qwen3-Coder-30B-A3B` | `HybridMoe` | [`Intel/Qwen3-Coder-30B-A3B-Instruct-int4-AutoRound`](https://huggingface.co/Intel/Qwen3-Coder-30B-A3B-Instruct-int4-AutoRound) | `W4A16_G128` | `PromptLookup` (`16K` 6/6 qualify) | `32K+` |
| `Qwen3-30B-A3B` | `HybridMoe` | [`Intel/Qwen3-30B-A3B-Instruct-2507-int4-AutoRound`](https://huggingface.co/Intel/Qwen3-30B-A3B-Instruct-2507-int4-AutoRound) | `W4A16_G128` | `DFlash`/`DFlash2`, `PromptLookup` | `32K+` |
| `Qwen3.5-27B` | `Qwen38Dense` | [`Intel/Qwen3.5-27B-int4-AutoRound`](https://huggingface.co/Intel/Qwen3.5-27B-int4-AutoRound) | `W4A16_G128` | `z-lab/Qwen3.5-27B-DFlash` | `32K+` |
| `Llama-3.1-8B-Instruct` | `Qwen3Dense` | [`OPEA/Meta-Llama-3.1-8B-Instruct-int4-sym-inc`](https://huggingface.co/OPEA/Meta-Llama-3.1-8B-Instruct-int4-sym-inc) | `W4A16_G128` | Pure (`16K` 6/6 qualify) | `128K` |
| `Qwen3-8B` | `Qwen3Dense` | [`Intel/Qwen3-8B-int4-AutoRound`](https://huggingface.co/Intel/Qwen3-8B-int4-AutoRound) | `W4A16_G128` | `z-lab/Qwen3-8B-DFlash-b16`, `EAGLE-3` | `32K+` |
| `Inkling-2-Mini` | `InklingLoopedMoe` | [`thinkingmachines/Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) | `NVFP4_G16` | Embedded `DSpark` MTP (`mtp.safetensors`) | `16K` |
| `gpt-oss-20b` | `GptOssMoe` | [`openai/gpt-oss-20b`](https://huggingface.co/openai/gpt-oss-20b) | `MXFP4_G32` | Harmony reasoning/tools (`16K` 6/6 qualify, `128K` in `12.25 GiB`) | `128K` |
| `GLM-4.7-Flash` | `MlaMoe` | [`Intel/GLM-4.7-Flash-int4-AutoRound`](https://huggingface.co/Intel/GLM-4.7-Flash-int4-AutoRound) | `W4A16_G128` | Compressed MLA KV (`16K` 64/64 VRAM, `128K` in `15.30 GiB`) | `128K` |

Available sibling checkpoints supported by the same loaders include `DeepSeek-V3/R1` (`MlaMoe` `deepseek_v3` architecture), `Qwen4-35B-A3B-W4A16-AutoRound`, `Qwen3.8-27B`, `Qwen3.5-9B`, `Qwen3-Coder-Next`, `Qwen3-{0.6B,1.7B,4B,14B,32B}`, `Llama-3.2/3.3` (`head_dim=128`), and non-SWA `Mistral` (`head_dim=128`, e.g. `Mistral-Small-24B`; note: >24B W4 models exceed a single 16 GB Arc A770).

## Ready-to-Use `models.json` Recipes

Place under `$XDG_CONFIG_HOME/xedeek/models.json`. Relative paths resolve against `XEDEEK_MODELS_DIR` → `daemon.json.models_dir` → `$XDG_DATA_HOME/xedeek/models`. See [schemas/models.schema.json](../schemas/models.schema.json) and [examples/models.json.example](../examples/models.json.example) for the complete 20-field specification.

```json
{
  "qwen4-35b-a3b": {
    "model": "qwen4-35b-a3b-w3guw4dn-autoround",
    "max_ctx": 32768,
    "draft_k": 1,
    "l2_cache_mb": 4096,
    "max_batch_size": 4
  },
  "qwen3.8-flash-next": {
    "model": "qwen3.8-flash-next-w4a16-autoround",
    "max_ctx": 16384,
    "draft_k": 1,
    "l2_cache_mb": 2048
  },
  "qwen3-30b-a3b": {
    "model": "qwen3-30b-a3b-instruct-2507-int4-autoround",
    "max_ctx": 16384,
    "kv_quant": "q8",
    "l2_cache_mb": 2048,
    "max_batch_size": 4
  },
  "qwen3.5-27b": {
    "model": "qwen3.5-27b-int4-autoround",
    "draft_model": "qwen3.5-27b-dflash",
    "max_ctx": 16384,
    "l2_cache_mb": 2048,
    "max_batch_size": 2
  },
  "qwen3-8b": {
    "model": "qwen3-8b-int4-autoround",
    "draft_model": "qwen3-8b-dflash-b16",
    "max_ctx": 16384,
    "kv_quant": "q8",
    "l2_cache_mb": 2048,
    "max_batch_size": 8
  },
  "inkling-2-mini": {
    "model": "inkling-2-mini",
    "max_ctx": 16384
  }
}
```

Tokenizer (`tokenizer.json`), CPU Vision weights (`model.visual.*`), and embedded MTP (`model_extra_tensors.safetensors`, `mtp.safetensors`) are auto-detected inside `"model"`; set `"spec_enabled": false` (or `xedeek use --no-spec`) to disable speculation and reclaim drafter VRAM.

## Family Capability Differences

All 7 families share `model`, `tokenizer`, `draft_model`, `spec_enabled`, `max_ctx`, `default_max_tokens`, and `eos_id`. Only knobs that differ by family are listed below (unsupported options log a startup warning):

| `ModelFamily` | `ple_quant` | `kv_quant` | `l2_cache_mb` | L3 NVMe | `moe_top_p` / `min_k` | `max_batch_size` | Auto Vision / MTP |
|---|---|---|---|---|---|---:|---|
| `FlashNextMoe` | Yes (`bf16`/`q8`/`w4`) | — (`Q8` QSA) | Yes | Yes | — | `1..=8` | Vision + Qwen4 MTP |
| `HybridMoe` | — | Yes (`q8`/`q4`) | Yes | Yes | Yes | `1..=8` | — |
| `Qwen38Dense` | — | — (`Q8`) | Yes | — | — | `1..=4` | — |
| `Qwen3Dense` | — | Yes (`q8`/`q4`) | Yes | — | — | `1..=8` | — |
| `InklingLoopedMoe` | — | — (`Q8_0`) | — | — | Yes | `1` | `DSpark` MTP |
| `GptOssMoe` | — | — (`Q8_0`) | — | — | — | `1` | Harmony template |
| `MlaMoe` | — | — (`Q8_0` MLA) | Yes | — | — | `1` | GLM-4 / DeepSeek-V3 |

`vram_cap_gb` applies to hybrid MoE families (`FlashNextMoe`, `HybridMoe`, `MlaMoe`); `vram_headroom_mb` applies to `HybridMoe` and `MlaMoe`.

## Model-Specific Tuning Notes

- **`Qwen4-35B-A3B` (`FlashNextMoe`)**: Defaults to zero-copy BF16 PLE shard mmap (`0 B` VRAM); pass `"ple_quant": "q8"` (`~2×` less RAM) or `"w4"` (`~4×` less RAM) on RAM-constrained hosts. Above `16K` context, QSA automatically overflows to GPU-mapped pinned Host USM up to `256K`. Embedded MTP (`k=1`, `32K` bilingual pruned head) outperforms standalone `RadixArk/Qwen4-35B-A3B-Dflash2` on `W3_GU_W4_DN`.
- **`Qwen3.8-Flash-Next` (180B, `FlashNextMoe`)**: Prefer `fdkevin/Qwen3.8-Flash-Next-W3GuW4Dn-AutoRound` (`W3_GU_W4_DN` with 32 isolated pure-PLE shards): on `96 GiB` hosts it packs `126/512` hot experts in VRAM (`+18` vs `W4A16`), trims host RSS by `-8.2 GiB` (`55.1 GiB` vs `63.3 GiB`, `Δmajflt = 0`, `Δswap = 0 B`), and reaches `53.4 tok/s` mean (`54.7` p50) on Spec-Bench with Embedded MTP (`+13.2%` vs `W4A16`). Automatically falls back to unlinked `O_TMPFILE` on `<= 64 GiB` hosts or upgrades to `ram_prewarm` BF16 PLE on `>= 192 GiB` hosts; reserve `DFlash2` for high-acceptance code editing (`T/STP >= 4–5`).
- **`Qwen3-30B-A3B` (`HybridMoe`)**: Run `xedeek doctor --tune` (or set `"vram_cap_gb": 15.375` on A770 16GB) so shared KV pooling packs all `128/128` experts in VRAM, unlocking the zero-sync fast path and cutting host RSS from `~15.8 GiB` to `1.49 GiB`. Auto-detects non-thinking `Qwen3Instruct` chat templates from sibling `chat_template.jinja`.
- **`Qwen3.5-27B` (`Qwen38Dense`)**: Set `"l2_cache_mb": 2048` to cache both Full-Attn KV pages and 48-layer GDN recurrent/conv states (`13.7×` pure / `6.2×` DFlash warm `8K` speedup). `z-lab/Qwen3.5-27B-DFlash` automatically uses all 8 aux layers, nested `rope_parameters.rope_theta`, and Target's 4-bit LM head with zero extra head VRAM.
- **`Qwen3-8B` (`Qwen3Dense`)**: Pairing with `z-lab/Qwen3-8B-DFlash-b16` automatically synthesizes a lossless `32K` `W4A16_G128` draft LM head (`~197 tok/s` @ `4K` depth). Switch `"kv_quant": "q4"` for extended context budgets.
- **`Inkling-2-Mini` (`InklingLoopedMoe`)**: Packs official `NVFP4_G16` weights verbatim with per-head `Q8_0` KV (`16K` context in `13.66 GiB` VRAM) and auto-selects the native Inkling `<|message_*|>` chat/tool/thinking template. Optional `"moe_top_p": 0.85, "moe_min_k": 4` raises pure prefill/decode by `+7–11%`.
- **`gpt-oss-20b` (`GptOssMoe`)**: Losslessly tiles official OCP `MXFP4_G32` (`E2M1` + `UE8M0`, `4.25 bpp`) expert weights with `32/32` experts resident in VRAM (`11.08 GiB` VRAM / `0.00 GiB` GTT at `32K`; `12.25 GiB` VRAM / `0.00 GiB` GTT at native `128K`), alternating SWA-128 / Full-Attn `head_dim=64` with learned attention sinks & YaRN RoPE, and auto-selects the OpenAI Harmony `<|channel|>` chat/reasoning/tool protocol.
- **`GLM-4.7-Flash` (`MlaMoe`)**: Uses unified absorbed MLA (`esimd_mla.cpp`) with compressed `Q8_0_G32 + FP16 k_pe` KV (`672 B/tok/layer`), auto-selecting GLM-4 `<|system|>`/`<|user|>`/`<|assistant|>`/`<|observation|>` templates, `<tool_call><arg_key>` parsing, and multi-EOS stop token IDs (`[154820, 154827, 154829]`). At `--max-ctx 16384`, all `64/64` experts stay 100% resident in VRAM (`15.25 GiB` VRAM, `1.85 GiB` RSS, `861 tok/s` `pp512`, `60.6 tok/s` `tg128`); at `32K` (`62/64` hot) or native `128K` (`48/64` hot), cold misses fall back seamlessly to `xedeek-cpu-moe` while staying under `15.31 GiB` VRAM (`0.03 GiB` GTT).
