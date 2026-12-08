# Supported Models

<!-- MODELS_TABLE:START -->
| Model | Quant | Strategies |
|---|---|---|
| [`Qwen4-35B-A3B`](https://huggingface.co/fdkevin/Qwen4-35B-A3B-W3GuW4Dn-AutoRound) | `W3_GU_W4_DN` | Pure, Embedded MTP, DFlash2 |
| [`Qwen3.8-Flash-Next (180B)`](https://huggingface.co/Intel/Qwen3.8-Flash-Next-W4A16-AutoRound) | `W4A16_G128` | Pure, Embedded MTP, DFlash2 |
| [`Qwen3.8-Flash-Next (180B W3/W4)`](https://huggingface.co/fdkevin/Qwen3.8-Flash-Next-W3GuW4Dn-AutoRound) | `W3_GU_W4_DN` | Pure, Embedded MTP, DFlash2 |
| [`Qwen3.5-35B-A3B`](https://huggingface.co/Intel/Qwen3.5-35B-A3B-int4-AutoRound) | `W4A16_G128` | Pure |
| [`Qwen3-Coder-30B-A3B`](https://huggingface.co/Intel/Qwen3-Coder-30B-A3B-Instruct-int4-AutoRound) | `W4A16_G128` | Pure |
| [`Llama-3.1-8B-Instruct`](https://huggingface.co/OPEA/Meta-Llama-3.1-8B-Instruct-int4-sym-inc) | `W4A16_G128` | Pure |
| [`Qwen3-30B-A3B`](https://huggingface.co/Intel/Qwen3-30B-A3B-Instruct-2507-int4-AutoRound) | `W4A16_G128` | Pure |
| [`Qwen3.5-27B`](https://huggingface.co/Intel/Qwen3.5-27B-int4-AutoRound) | `W4A16_G128` | Pure, DFlash |
| [`Qwen3-8B`](https://huggingface.co/Intel/Qwen3-8B-int4-AutoRound) | `W4A16_G128` | Pure, DFlash |
| [`Inkling-2-Mini`](https://huggingface.co/thinkingmachines/Inkling-2-Mini) | `NVFP4_G16` | Pure, DSpark |
| [`gpt-oss-20b`](https://huggingface.co/openai/gpt-oss-20b) | `MXFP4_G32` | Pure |
| [`GLM-4.7-Flash`](https://huggingface.co/Intel/GLM-4.7-Flash-int4-AutoRound) | `W4A16_G128` | Pure |
<!-- MODELS_TABLE:END -->

Config: `$XDG_CONFIG_HOME/xedeek/models.json` ([example](../examples/models.json.example), [schema](../schemas/models.schema.json)); tokenizer, CPU ViT, and embedded MTP auto-detect (`--no-spec` disables).
