"""Offline Tier-1 unit tests for `tools/quantize_autoround.py` (zero torch dependency)."""

from __future__ import annotations

import json
import re
import struct
import subprocess
import sys
from pathlib import Path
from typing import Any, cast

import pytest

import quantize_autoround as qa

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "tools" / "quantize_autoround.py"

QWEN4_SAMPLE_MODULES = [
    "model.language_model.embed_tokens.weight",
    "lm_head.weight",
    "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight",
    "model.language_model.layers.0.attn_hyper_connection.block_inject_weight.weight",
    "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
    "model.language_model.layers.0.linear_attn.out_proj.weight",
    "model.language_model.layers.0.mlp.gate.weight",
    "model.language_model.layers.0.mlp.shared_expert.gate_proj.weight",
    "model.language_model.layers.0.mlp.shared_expert.down_proj.weight",
    "model.language_model.layers.0.mlp.shared_expert_gate.weight",
    "model.language_model.layers.0.mlp.experts.0.gate_proj.weight",
    "model.language_model.layers.0.mlp.experts.0.up_proj.weight",
    "model.language_model.layers.0.mlp.experts.0.down_proj.weight",
    "model.language_model.layers.1.ple.key_proj.weight",
    "model.language_model.layers.3.self_attn.q_proj.weight",
    "model.language_model.layers.3.self_attn.o_proj.weight",
    "model.language_model.layers.3.self_attn.indexer.index_qk_proj.weight",
    "model.visual.blocks.0.attn.qkv.weight",
    "mtp.layers.0.mlp.experts.0.gate_proj.weight",
]

DENSE_SAMPLE_MODULES = [
    "model.language_model.embed_tokens.weight",
    "lm_head.weight",
    "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
    "model.language_model.layers.0.linear_attn.in_proj_a.weight",
    "model.language_model.layers.0.linear_attn.out_proj.weight",
    "model.language_model.layers.0.mlp.gate_proj.weight",
    "model.language_model.layers.0.mlp.up_proj.weight",
    "model.language_model.layers.0.mlp.down_proj.weight",
    "model.language_model.layers.3.self_attn.q_proj.weight",
    "model.language_model.layers.3.self_attn.o_proj.weight",
]


def _isolated_python_env(tmp_path: Path, *, hf_token: str | None = None) -> dict[str, str]:
    env = {
        "PATH": "/usr/bin:/bin",
        "HOME": str(tmp_path),
        "TMPDIR": str(tmp_path),
        "PYTHONNOUSERSITE": "1",
    }
    if hf_token is not None:
        env["HF_TOKEN"] = hf_token
    return env


def _write_minimal_safetensors(path: Path, tensors: dict[str, bytes]) -> None:
    header: dict[str, Any] = {}
    payload = bytearray()
    for name, raw in tensors.items():
        start = len(payload)
        payload.extend(raw)
        header[name] = {
            "dtype": "U8",
            "shape": [len(raw)],
            "data_offsets": [start, len(payload)],
        }
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(header_bytes)) + header_bytes + bytes(payload))


def _dummy_strict_init(self: Any, bits: int = 4, low_gpu_mem_usage: bool = False) -> None:
    del self, bits, low_gpu_mem_usage


def _dummy_open_init(self: Any, **kwargs: Any) -> None:
    del self, kwargs


def test_build_layer_config_qwen4_moe_w4a16_protects_dense_and_critical_layers() -> None:
    cfg = qa.build_layer_config(QWEN4_SAMPLE_MODULES, "w4a16")
    stats = qa.summarize_layer_config(cfg)

    assert stats.is_moe is True
    assert stats.w4_modules == 3
    assert stats.w3_modules == 0
    assert stats.bf16_modules == 16

    assert cfg["model.language_model.layers.0.mlp.experts.0.gate_proj"] == qa.W4A16_G128_SPEC
    assert cfg["model.language_model.layers.0.mlp.experts.0.up_proj"] == qa.W4A16_G128_SPEC
    assert cfg["model.language_model.layers.0.mlp.experts.0.down_proj"] == qa.W4A16_G128_SPEC

    assert cfg["model.language_model.layers.0.linear_attn.in_proj_qkv"] == qa.BF16_SPEC
    assert cfg["model.language_model.layers.3.self_attn.q_proj"] == qa.BF16_SPEC
    assert cfg["model.language_model.layers.0.mlp.shared_expert.gate_proj"] == qa.BF16_SPEC
    assert cfg["model.language_model.layers.0.mlp.gate"] == qa.BF16_SPEC
    assert cfg["model.language_model.layers.1.ple.key_proj"] == qa.BF16_SPEC
    assert cfg["model.visual.blocks.0.attn.qkv"] == qa.BF16_SPEC
    assert cfg["mtp.layers.0.mlp.experts.0.gate_proj"] == qa.BF16_SPEC
    assert cfg["lm_head"] == qa.BF16_SPEC


def test_build_layer_config_qwen4_moe_w3gu_w4dn_assigns_asymmetric_expert_bits() -> None:
    cfg = qa.build_layer_config(QWEN4_SAMPLE_MODULES, "w3gu-w4dn")
    stats = qa.summarize_layer_config(cfg)

    assert stats.is_moe is True
    assert stats.w3_modules == 2
    assert stats.w4_modules == 1
    assert stats.bf16_modules == 16

    assert cfg["model.language_model.layers.0.mlp.experts.0.gate_proj"] == qa.W3A16_G64_SPEC
    assert cfg["model.language_model.layers.0.mlp.experts.0.up_proj"] == qa.W3A16_G64_SPEC
    assert cfg["model.language_model.layers.0.mlp.experts.0.down_proj"] == qa.W4A16_G128_SPEC
    assert cfg["model.language_model.layers.0.linear_attn.out_proj"] == qa.BF16_SPEC
    assert cfg["model.language_model.layers.0.mlp.shared_expert.down_proj"] == qa.BF16_SPEC


def test_build_layer_config_dense_models_quantizes_transformer_linears() -> None:
    cfg_w4 = qa.build_layer_config(DENSE_SAMPLE_MODULES, "w4a16")
    stats_w4 = qa.summarize_layer_config(cfg_w4)
    assert stats_w4.is_moe is False
    assert stats_w4.w4_modules == 7
    assert stats_w4.bf16_modules == 3
    assert cfg_w4["model.language_model.layers.0.linear_attn.in_proj_a"] == qa.BF16_SPEC
    assert cfg_w4["model.language_model.layers.3.self_attn.q_proj"] == qa.W4A16_G128_SPEC

    cfg_w3 = qa.build_layer_config(DENSE_SAMPLE_MODULES, "w3gu-w4dn")
    stats_w3 = qa.summarize_layer_config(cfg_w3)
    assert stats_w3.w3_modules == 2
    assert stats_w3.w4_modules == 5
    assert cfg_w3["model.language_model.layers.0.mlp.gate_proj"] == qa.W3A16_G64_SPEC
    assert cfg_w3["model.language_model.layers.0.mlp.up_proj"] == qa.W3A16_G64_SPEC
    assert cfg_w3["model.language_model.layers.0.mlp.down_proj"] == qa.W4A16_G128_SPEC


def test_validate_output_config_accepts_valid_w4a16_and_w3gu_w4dn() -> None:
    base_cfg: dict[str, Any] = {
        "text_config": {"num_experts": 256},
        "quantization_config": {
            "quant_method": "auto-round",
            "packing_format": "auto_round:auto_gptq",
            "bits": 4,
            "group_size": 128,
            "sym": True,
            "scale_dtype": "torch.float16",
            "extra_config": {
                "model.language_model.layers.0.linear_attn.in_proj_qkv": {
                    "bits": 16,
                    "data_type": "float",
                },
                "model.language_model.layers.0.mlp.shared_expert_gate": {
                    "bits": 16,
                    "data_type": "fp",
                },
            },
        },
    }
    assert qa.validate_output_config(base_cfg, "w4a16") == []

    mixed_cfg = json.loads(json.dumps(base_cfg))
    mixed_cfg["quantization_config"]["extra_config"][
        "model.language_model.layers.0.mlp.experts.0.gate_proj"
    ] = {"bits": 3, "group_size": 64, "sym": True, "data_type": "int"}
    assert qa.validate_output_config(mixed_cfg, "w3gu-w4dn") == []


def test_validate_output_config_rejects_asymmetric_wrong_group_size_and_unprotected_dense() -> None:
    bad_cfg: dict[str, Any] = {
        "text_config": {"num_experts": 256},
        "quantization_config": {
            "quant_method": "auto-round",
            "packing_format": "auto_round:auto_gptq",
            "bits": 4,
            "group_size": 64,
            "sym": False,
            "extra_config": {
                "model.language_model.layers.0.linear_attn.out_proj": {
                    "bits": 4,
                    "group_size": 128,
                    "sym": True,
                },
                "model.language_model.layers.0.mlp.experts.0.down_proj": {
                    "bits": 3,
                    "group_size": 128,
                    "sym": False,
                },
            },
        },
    }
    errs = qa.validate_output_config(bad_cfg, "w3gu-w4dn")
    joined = "\n".join(errs)
    assert "group_size=64" in joined
    assert "sym=False" in joined
    assert "linear_attn.out_proj" in joined
    assert "not a gate/up projection" in joined


def test_render_model_card_contains_frontmatter_attribution_and_xedeek_commands() -> None:
    stats = qa.QuantSummary(
        is_moe=True, total_modules=31000, bf16_modules=280, w4_modules=10240, w3_modules=20480
    )
    card = qa.render_model_card(
        source_repo="Qwen/Qwen4-35B-A3B",
        source_revision="abc1234",
        preset="w3gu-w4dn",
        args={"iters": 200, "nsamples": 128, "seqlen": 2048, "batch_size": 1},
        quant_stats=stats,
    )
    assert card.startswith("---\nbase_model: Qwen/Qwen4-35B-A3B\nlicense: apache-2.0\n")
    assert "w3a16-g64" in card
    assert "`abc1234`" in card
    assert "xedeek pull <your-org>/<this-repo> --name qwen4-35b-a3b" in card
    assert "xedeek use qwen4-35b-a3b" in card
    assert "xedeek convert" not in card
    assert ".q3a" not in card


def test_partition_safetensors_shards_separates_pure_ple_vision_and_keeps_mixed_shards() -> None:
    weight_map = {
        "model.language_model.layers.0.mlp.experts.0.gate_proj.weight": "model-00001-of-00004.safetensors",
        "model.language_model.layers.0.ple.table.weight": "model-00002-of-00004.safetensors",
        "model.language_model.embed_tokens_per_layer.weight": "model-00002-of-00004.safetensors",
        "model.visual.blocks.0.attn.qkv.weight": "model-00003-of-00004.safetensors",
        "model.language_model.layers.1.self_attn.q_proj.weight": "model-00004-of-00004.safetensors",
        "model.language_model.layers.1.ple.key_proj.weight": "model-00004-of-00004.safetensors",
    }
    part = qa.partition_safetensors_shards(weight_map, skip_families=("ple", "vision"))

    assert part.skipped_shards == (
        "model-00002-of-00004.safetensors",
        "model-00003-of-00004.safetensors",
    )
    assert part.kept_shards == (
        "model-00001-of-00004.safetensors",
        "model-00004-of-00004.safetensors",
    )
    assert part.mixed_shards == ("model-00004-of-00004.safetensors",)
    assert set(part.skipped_weight_map) == {
        "model.language_model.layers.0.ple.table.weight",
        "model.language_model.embed_tokens_per_layer.weight",
        "model.visual.blocks.0.attn.qkv.weight",
    }
    assert "model.language_model.layers.1.ple.key_proj.weight" in part.kept_weight_map


def test_stage_and_merge_skipped_shards_preserves_bytes_and_reconciles_index(
    tmp_path: Path,
) -> None:
    src_dir = tmp_path / "src_bf16"
    src_dir.mkdir()
    _write_minimal_safetensors(
        src_dir / "model-00001-of-00003.safetensors",
        {"model.language_model.layers.0.mlp.experts.0.gate_proj.weight": b"LLM_BF16"},
    )
    _write_minimal_safetensors(
        src_dir / "model-00002-of-00003.safetensors",
        {"model.language_model.embed_tokens_per_layer.weight": b"PLE_40GB_RAW_BYTES"},
    )
    _write_minimal_safetensors(
        src_dir / "model-00003-of-00003.safetensors",
        {"model.visual.blocks.0.attn.qkv.weight": b"VISION_BF16"},
    )
    src_weight_map = {
        "model.language_model.layers.0.mlp.experts.0.gate_proj.weight": "model-00001-of-00003.safetensors",
        "model.language_model.embed_tokens_per_layer.weight": "model-00002-of-00003.safetensors",
        "model.visual.blocks.0.attn.qkv.weight": "model-00003-of-00003.safetensors",
    }
    (src_dir / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 37}, "weight_map": src_weight_map}),
        encoding="utf-8",
    )
    (src_dir / "config.json").write_text('{"model_type": "qwen4"}', encoding="utf-8")

    part = qa.partition_safetensors_shards(src_weight_map, skip_families=("ple", "vision"))
    stage_dir = tmp_path / "stage"
    qa.stage_calibration_checkpoint(src_dir, stage_dir, part)

    assert (stage_dir / "model-00001-of-00003.safetensors").is_symlink()
    assert not (stage_dir / "model-00002-of-00003.safetensors").exists()
    assert not (stage_dir / "model-00003-of-00003.safetensors").exists()
    staged_idx = json.loads(
        (stage_dir / "model.safetensors.index.json").read_text(encoding="utf-8")
    )
    assert list(staged_idx["weight_map"].keys()) == [
        "model.language_model.layers.0.mlp.experts.0.gate_proj.weight"
    ]
    assert staged_idx["metadata"]["total_size"] == len(b"LLM_BF16")

    # Simulate an AutoRound export whose shard filename collides with skipped shard #2.
    out_dir = tmp_path / "out_quant"
    out_dir.mkdir()
    _write_minimal_safetensors(
        out_dir / "model-00002-of-00003.safetensors",
        {"model.language_model.layers.0.mlp.experts.0.gate_proj.qweight": b"Q4"},
    )
    (out_dir / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"total_size": 2},
                "weight_map": {
                    "model.language_model.layers.0.mlp.experts.0.gate_proj.qweight": "model-00002-of-00003.safetensors"
                },
            }
        ),
        encoding="utf-8",
    )

    merged = qa.merge_skipped_shards(src_dir, out_dir, part.skipped_weight_map)
    assert merged["restored_tensors"] == 2
    assert merged["total_tensors"] == 3
    assert "preserved-model-00002-of-00003.safetensors" in merged["restored_shards"]
    assert "model-00003-of-00003.safetensors" in merged["restored_shards"]

    final_idx = json.loads((out_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    assert (
        final_idx["weight_map"]["model.language_model.embed_tokens_per_layer.weight"]
        == "preserved-model-00002-of-00003.safetensors"
    )
    assert (
        final_idx["weight_map"]["model.visual.blocks.0.attn.qkv.weight"]
        == "model-00003-of-00003.safetensors"
    )
    assert final_idx["metadata"]["total_size"] == len(b"Q4") + len(b"PLE_40GB_RAW_BYTES") + len(
        b"VISION_BF16"
    )
    assert (out_dir / "preserved-model-00002-of-00003.safetensors").read_bytes() == (
        src_dir / "model-00002-of-00003.safetensors"
    ).read_bytes()


def test_merge_skipped_shards_upgrades_single_file_export_to_indexed_repo(tmp_path: Path) -> None:
    src_dir = tmp_path / "src"
    out_dir = tmp_path / "out"
    src_dir.mkdir()
    out_dir.mkdir()

    _write_minimal_safetensors(
        src_dir / "ple-shard.safetensors",
        {"model.language_model.embed_tokens_per_layer.weight": b"PLE_DATA"},
    )
    _write_minimal_safetensors(
        out_dir / "model.safetensors",
        {"model.language_model.layers.0.mlp.experts.0.gate_proj.qweight": b"QUANT"},
    )

    merged = qa.merge_skipped_shards(
        src_dir,
        out_dir,
        {"model.language_model.embed_tokens_per_layer.weight": "ple-shard.safetensors"},
    )
    assert merged["total_tensors"] == 2
    idx = json.loads((out_dir / "model.safetensors.index.json").read_text(encoding="utf-8"))
    assert idx["weight_map"] == {
        "model.language_model.embed_tokens_per_layer.weight": "ple-shard.safetensors",
        "model.language_model.layers.0.mlp.experts.0.gate_proj.qweight": "model.safetensors",
    }
    assert idx["metadata"]["total_size"] == len(b"PLE_DATA") + len(b"QUANT")


def test_configure_hf_transfer_and_filter_supported_kwargs() -> None:
    env_disabled = {"HF_HUB_ENABLE_HF_TRANSFER": "0"}
    assert qa.configure_hf_transfer(env_disabled) is False
    assert env_disabled["HF_HUB_ENABLE_HF_TRANSFER"] == "0"

    env_enabled = {"HF_HUB_ENABLE_HF_TRANSFER": "1"}
    assert qa.configure_hf_transfer(env_enabled) is True

    filtered_strict = qa._filter_supported_kwargs(
        _dummy_strict_init,
        {"bits": 4, "low_gpu_mem_usage": True, "offload_folder": "/tmp/offload"},
    )
    assert filtered_strict == {"bits": 4, "low_gpu_mem_usage": True}

    filtered_open = qa._filter_supported_kwargs(
        _dummy_open_init,
        {"bits": 4, "low_gpu_mem_usage": True, "offload_folder": "/tmp/offload"},
    )
    assert filtered_open == {"bits": 4, "low_gpu_mem_usage": True, "offload_folder": "/tmp/offload"}


def test_cli_dry_run_exits_zero_without_torch_and_never_leaks_hf_token(tmp_path: Path) -> None:
    secret_token = "hf_test_secret_token_never_print_me"
    out_dir = tmp_path / "exported"
    offload_dir = tmp_path / "offload"
    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPT_PATH),
            "--model",
            "Qwen/Qwen4-35B-A3B",
            "--preset",
            "w3gu-w4dn",
            "--output-dir",
            str(out_dir),
            "--offload-dir",
            str(offload_dir),
            "--skip-unquantized-shards",
            "--dry-run",
        ],
        check=True,
        capture_output=True,
        text=True,
        env=_isolated_python_env(tmp_path, hf_token=secret_token),
    )
    assert secret_token not in proc.stdout
    assert secret_token not in proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["dry_run"] is True
    assert payload["preset"] == "w3gu-w4dn"
    assert payload["hf_token_set"] is True
    assert payload["offload_dir"] == str(offload_dir)
    assert payload["low_memory"] == {
        "disk_stream": True,
        "low_cpu_mem_usage": True,
        "low_gpu_mem_usage": True,
        "skip_unquantized_shards": True,
        "skip_shard_families": ["ple", "vision"],
    }
    assert payload["stats"]["is_moe"] is True
    assert payload["stats"]["w3_modules"] == 2
    assert payload["stats"]["w4_modules"] == 1


def test_cli_check_memory_preflight_runs_standalone_without_torch_or_token_leak(
    tmp_path: Path,
) -> None:
    secret_token = "hf_check_mem_secret_never_print"
    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPT_PATH),
            "--check-memory",
            "--output-dir",
            str(tmp_path / "out"),
        ],
        check=True,
        capture_output=True,
        text=True,
        env=_isolated_python_env(tmp_path, hf_token=secret_token),
    )
    assert secret_token not in proc.stdout
    assert secret_token not in proc.stderr
    report = json.loads(proc.stdout)
    assert report["output_disk_free_gib"] > 0
    assert report["hf_token_set"] is True
    assert report["recommendations"]["low_cpu_mem_usage"] is True
    assert "auto_round" in report["packages"]


def test_build_layer_config_rejects_unknown_preset() -> None:
    with pytest.raises(ValueError, match="Unsupported preset"):
        qa.build_layer_config(QWEN4_SAMPLE_MODULES, cast(Any, "invalid"))


def test_parse_skip_shard_families_rejects_unknown_family() -> None:
    with pytest.raises(ValueError, match="Unknown skip shard families"):
        qa.parse_skip_shard_families("ple,bogus")


def test_extract_module_names_from_checkpoint_captures_fused_3d_qwen4_experts(
    tmp_path: Path,
) -> None:
    ckpt = tmp_path / "qwen4_bf16"
    ckpt.mkdir()
    weight_map = {
        "model.language_model.layers.0.mlp.experts.gate_up_proj": "model-00012-of-00033.safetensors",
        "model.language_model.layers.0.mlp.experts.down_proj": "model-00012-of-00033.safetensors",
        "model.language_model.layers.0.linear_attn.in_proj_qkv.weight": "model-00017-of-00033.safetensors",
        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight": "model-00001-of-00033.safetensors",
    }
    (ckpt / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map}),
        encoding="utf-8",
    )

    mods = qa.extract_module_names_from_checkpoint(ckpt)
    cfg = qa.build_layer_config(mods, "w3gu-w4dn")
    stats = qa.summarize_layer_config(cfg)

    assert stats.is_moe is True
    assert stats.w3_modules == 1
    assert stats.w4_modules == 1
    assert stats.bf16_modules == 2
    assert cfg["model.language_model.layers.0.mlp.experts.gate_up_proj"] == qa.W3A16_G64_SPEC
    assert cfg["model.language_model.layers.0.mlp.experts.down_proj"] == qa.W4A16_G128_SPEC
    assert cfg["model.language_model.layers.0.linear_attn.in_proj_qkv"] == qa.BF16_SPEC


def test_build_autoround_regex_rules_matches_unfused_qwen4_experts_and_excludes_mtp() -> None:
    rules = qa.build_autoround_regex_rules("w3gu-w4dn", is_moe=True)
    w3_unfused = qa._MOE_W3_GATE_UP_REGEXES[0]
    w3_fused = qa._MOE_W3_GATE_UP_REGEXES[1]

    assert rules[w3_unfused] == qa.W3A16_G64_SPEC
    assert rules[w3_fused] == qa.W3A16_G64_SPEC
    assert rules[".*mtp.*"] == qa.BF16_SPEC

    assert re.search(w3_unfused, "model.language_model.layers.0.mlp.experts.127.gate_proj")
    assert re.search(w3_unfused, "model.language_model.layers.39.mlp.experts.255.up_proj")
    assert not re.search(w3_unfused, "model.language_model.layers.0.mlp.experts.127.down_proj")
    assert not re.search(w3_unfused, "mtp.layers.0.mlp.experts.0.gate_proj")
    assert re.search(w3_fused, "model.language_model.layers.0.mlp.experts.gate_up_proj")
    assert not re.search(r".*\.mlp\.gate$", "model.language_model.layers.0.mlp.gate_proj")
    assert re.search(r".*\.mlp\.gate$", "model.language_model.layers.0.mlp.gate")

    cfg_with_regex = {
        "text_config": {"num_experts": 256},
        "quantization_config": {
            "quant_method": "auto-round",
            "packing_format": "auto_round:auto_gptq",
            "bits": 4,
            "group_size": 128,
            "sym": True,
            "scale_dtype": "torch.float16",
            "extra_config": rules,
        },
    }
    assert qa.validate_output_config(cfg_with_regex, "w3gu-w4dn") == []


def test_check_autoround_qwen4_ngram_compat_detects_and_patches_idempotently(
    tmp_path: Path,
) -> None:
    fake_model_py = tmp_path / "model.py"
    fake_model_py.write_text(
        'def get_block_names(m):\n    if hasattr(type(m), "__name__") and "NgramEmbedding" in type(m).__name__:\n        return []\n',
        encoding="utf-8",
    )

    ok_before, note_before = qa.check_autoround_qwen4_ngram_compat(
        apply_patch=False, model_py_path=fake_model_py
    )
    assert ok_before is False
    assert "case-sensitive" in note_before

    ok_patched, _ = qa.check_autoround_qwen4_ngram_compat(
        apply_patch=True, model_py_path=fake_model_py
    )
    assert ok_patched is True
    assert qa._AUTOROUND_NGRAM_BUG_NEW in fake_model_py.read_text(encoding="utf-8")

    ok_again, note_again = qa.check_autoround_qwen4_ngram_compat(
        apply_patch=True, model_py_path=fake_model_py
    )
    assert ok_again is True
    assert "already case-insensitive" in note_again


def test_is_multimodal_checkpoint_detects_qwen4_moe(tmp_path: Path) -> None:
    qwen4_dir = tmp_path / "qwen4"
    qwen4_dir.mkdir()
    (qwen4_dir / "config.json").write_text(
        json.dumps(
            {"model_type": "qwen4_moe", "architectures": ["Qwen4MoeForConditionalGeneration"]}
        ),
        encoding="utf-8",
    )
    assert qa._is_multimodal_checkpoint(qwen4_dir) is True

    dense_dir = tmp_path / "qwen3"
    dense_dir.mkdir()
    (dense_dir / "config.json").write_text(
        json.dumps({"model_type": "qwen3", "architectures": ["Qwen3ForCausalLM"]}),
        encoding="utf-8",
    )
    assert qa._is_multimodal_checkpoint(dense_dir) is False


def test_resolve_exported_checkpoint_dir_handles_flat_nested_ambiguous_and_missing(
    tmp_path: Path,
) -> None:
    flat_dir = tmp_path / "flat"
    flat_dir.mkdir()
    (flat_dir / "config.json").write_text("{}", encoding="utf-8")
    assert qa.resolve_exported_checkpoint_dir(flat_dir) == flat_dir

    nested_root = tmp_path / "nested_root"
    nested_ckpt = nested_root / "Qwen4-35B-A3B-w4g128"
    nested_ckpt.mkdir(parents=True)
    (nested_ckpt / "config.json").write_text("{}", encoding="utf-8")
    _write_minimal_safetensors(nested_ckpt / "model-00001-of-00014.safetensors", {"w": b"1234"})
    # Hidden staging dir and config-only dir must be ignored.
    hidden_stage = nested_root / ".autoround_calibration_stage"
    hidden_stage.mkdir()
    (hidden_stage / "config.json").write_text("{}", encoding="utf-8")
    _write_minimal_safetensors(hidden_stage / "model.safetensors", {"w": b"1234"})
    config_only = nested_root / "notes"
    config_only.mkdir()
    (config_only / "config.json").write_text("{}", encoding="utf-8")
    assert qa.resolve_exported_checkpoint_dir(nested_root) == nested_ckpt

    ambig_root = tmp_path / "ambig_root"
    ckpt_a = ambig_root / "export-a"
    ckpt_b = ambig_root / "export-b"
    ckpt_a.mkdir(parents=True)
    ckpt_b.mkdir(parents=True)
    (ckpt_a / "config.json").write_text("{}", encoding="utf-8")
    (ckpt_b / "config.json").write_text("{}", encoding="utf-8")
    _write_minimal_safetensors(ckpt_a / "model.safetensors", {"w": b"1"})
    _write_minimal_safetensors(ckpt_b / "model.safetensors", {"w": b"2"})
    with pytest.raises(RuntimeError, match="Ambiguous exported checkpoint directories"):
        qa.resolve_exported_checkpoint_dir(ambig_root)

    empty_root = tmp_path / "empty_root"
    empty_root.mkdir()
    with pytest.raises(FileNotFoundError, match="No exported checkpoint"):
        qa.resolve_exported_checkpoint_dir(empty_root)


def test_validate_output_config_accepts_live_autoround_018_w3gu_w4dn_regex_and_inherited_sym() -> (
    None
):
    live_style_cfg: dict[str, Any] = {
        "text_config": {"num_experts": 256},
        "quantization_config": {
            "quant_method": "auto-round",
            "packing_format": "auto_round:auto_gptq",
            "bits": 4,
            "group_size": 128,
            "sym": True,
            "scale_dtype": "torch.float16",
            "extra_config": {
                ".*linear_attn.*": {"bits": 16, "data_type": "float"},
                # Per-layer AutoRound 0.18.0 entries omit "sym" and inherit top-level sym=True.
                "model.language_model.layers.0.mlp.experts.0.gate_proj": {
                    "bits": 3,
                    "group_size": 64,
                },
                "model.language_model.layers.0.mlp.experts.0.up_proj": {
                    "bits": 3,
                    "group_size": 64,
                },
                # Compressed AutoRound 0.18.0 regexes include escaped dots and trailing `.*`.
                r".*model\.language_model\.layers\.[0-1]\.mlp\.experts\.gate_up_proj.*": {
                    "bits": 3,
                    "group_size": 64,
                },
                r".*model\.language_model\.layers\.(?:[2-3](?:[0-9]|)|[4-9]|1[0-9])\.mlp\.experts\.gate_up_proj.*": {
                    "bits": 3,
                    "group_size": 64,
                },
            },
        },
    }
    assert qa.validate_output_config(live_style_cfg, "w3gu-w4dn") == []

    # Compressed regex targeting down_proj at 3-bit must still be rejected.
    bad_regex_cfg = json.loads(json.dumps(live_style_cfg))
    bad_regex_cfg["quantization_config"]["extra_config"][
        r".*model\.language_model\.layers\.[0-1]\.mlp\.experts\.down_proj.*"
    ] = {"bits": 3, "group_size": 64}
    errs = qa.validate_output_config(bad_regex_cfg, "w3gu-w4dn")
    assert _has_error_containing(errs, "not a gate/up projection")


def _has_error_containing(errors: list[str], needle: str) -> bool:
    return any(needle in err for err in errors)


def test_shard_path_traversal_and_symlink_escape_rejected(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="path separators forbidden"):
        qa.partition_safetensors_shards(
            {"model.language_model.embed_tokens_per_layer.weight": "../secret.safetensors"}
        )
    with pytest.raises(ValueError, match="path separators forbidden"):
        qa.partition_safetensors_shards(
            {"model.language_model.embed_tokens_per_layer.weight": "/etc/passwd"}
        )
    with pytest.raises(ValueError, match="path separators forbidden"):
        qa.partition_safetensors_shards(
            {"model.language_model.embed_tokens_per_layer.weight": "sub/shard.safetensors"}
        )

    outside = tmp_path / "outside.safetensors"
    outside.write_bytes(b"SECRET")
    src_dir = tmp_path / "src"
    out_dir = tmp_path / "out"
    src_dir.mkdir()
    out_dir.mkdir()
    (src_dir / "escape.safetensors").symlink_to(outside)
    _write_minimal_safetensors(out_dir / "model.safetensors", {"w": b"1234"})

    with pytest.raises(ValueError, match="resolves outside"):
        qa.merge_skipped_shards(
            src_dir,
            out_dir,
            {"model.language_model.embed_tokens_per_layer.weight": "escape.safetensors"},
        )


def test_security_defaults_license_and_push_to_hub_fails_fast(tmp_path: Path) -> None:
    ap = qa.build_arg_parser()
    parsed = ap.parse_args([])
    assert parsed.trust_remote_code is False
    assert parsed.auto_patch_autoround is False
    assert parsed.license == "apache-2.0"

    stats = qa.QuantSummary(
        is_moe=True, total_modules=10, bf16_modules=4, w4_modules=6, w3_modules=0
    )
    card = qa.render_model_card(
        source_repo="org/custom-model",
        source_revision="main",
        preset="w4a16",
        args={"license": "mit"},
        quant_stats=stats,
    )
    assert "license: mit\n" in card
    assert "**mit** license" in card

    ro_model_py = tmp_path / "ro_model.py"
    ro_model_py.write_text(
        'def get_block_names(m):\n    if hasattr(type(m), "__name__") and "NgramEmbedding" in type(m).__name__:\n        return []\n',
        encoding="utf-8",
    )
    ro_model_py.chmod(0o444)
    ok_ro, note_ro = qa.check_autoround_qwen4_ngram_compat(
        apply_patch=True, model_py_path=ro_model_py
    )
    ro_model_py.chmod(0o644)
    assert ok_ro is False
    assert "cannot patch read-only" in note_ro

    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPT_PATH),
            "--model",
            "Qwen/Qwen4-35B-A3B",
            "--output-dir",
            str(tmp_path / "export"),
            "--push-to-hub",
            "org/target-repo",
        ],
        capture_output=True,
        text=True,
        check=False,
        env=_isolated_python_env(tmp_path),
    )
    assert proc.returncode == 2
    assert "HF_TOKEN" in proc.stderr
