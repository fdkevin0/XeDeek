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

SCRIPT_PATH = Path(__file__).resolve().parents[2] / "tools" / "quantize_autoround.py"

QWEN4_MODULES = [
    "model.language_model.embed_tokens.weight",
    "lm_head.weight",
    "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight",
    "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
    "model.language_model.layers.0.mlp.gate.weight",
    "model.language_model.layers.0.mlp.shared_expert.gate_proj.weight",
    "model.language_model.layers.0.mlp.shared_expert_gate.weight",
    "model.language_model.layers.0.mlp.experts.0.gate_proj.weight",
    "model.language_model.layers.0.mlp.experts.0.up_proj.weight",
    "model.language_model.layers.0.mlp.experts.0.down_proj.weight",
    "model.language_model.layers.1.ple.key_proj.weight",
    "model.language_model.layers.3.self_attn.q_proj.weight",
    "model.language_model.layers.3.self_attn.indexer.index_qk_proj.weight",
    "model.visual.blocks.0.attn.qkv.weight",
    "mtp.layers.0.mlp.experts.0.gate_proj.weight",
]

DENSE_MODULES = [
    "model.language_model.embed_tokens.weight",
    "lm_head.weight",
    "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
    "model.language_model.layers.0.linear_attn.in_proj_a.weight",
    "model.language_model.layers.0.mlp.gate_proj.weight",
    "model.language_model.layers.0.mlp.up_proj.weight",
    "model.language_model.layers.0.mlp.down_proj.weight",
    "model.language_model.layers.3.self_attn.q_proj.weight",
]


def _iso_env(tmp_path: Path, *, hf_token: str | None = None) -> dict[str, str]:
    env = {
        "PATH": "/usr/bin:/bin",
        "HOME": str(tmp_path),
        "TMPDIR": str(tmp_path),
        "PYTHONNOUSERSITE": "1",
    }
    if hf_token is not None:
        env["HF_TOKEN"] = hf_token
    return env


def _write_st(path: Path, tensors: dict[str, bytes]) -> None:
    hdr: dict[str, Any] = {}
    buf = bytearray()
    for name, raw in tensors.items():
        start = len(buf)
        buf.extend(raw)
        hdr[name] = {"dtype": "U8", "shape": [len(raw)], "data_offsets": [start, len(buf)]}
    hb = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    path.write_bytes(struct.pack("<Q", len(hb)) + hb + bytes(buf))


def _base_valid_cfg(extra: dict[str, Any]) -> dict[str, Any]:
    return {
        "text_config": {"num_experts": 256},
        "quantization_config": {
            "quant_method": "auto-round",
            "packing_format": "auto_round:auto_gptq",
            "bits": 4,
            "group_size": 128,
            "sym": True,
            "scale_dtype": "torch.float16",
            "extra_config": extra,
        },
    }


def test_build_layer_config_moe_and_dense_presets() -> None:
    w4 = qa.build_layer_config(QWEN4_MODULES, "w4a16")
    assert qa.summarize_layer_config(w4) == qa.QuantSummary(True, 15, 12, 3, 0)
    assert w4["model.language_model.layers.0.mlp.experts.0.gate_proj"] == qa.W4A16_G128_SPEC
    assert w4["model.language_model.layers.0.linear_attn.in_proj_qkv"] == qa.BF16_SPEC
    assert w4["mtp.layers.0.mlp.experts.0.gate_proj"] == qa.BF16_SPEC

    w3 = qa.build_layer_config(QWEN4_MODULES, "w3gu-w4dn")
    assert qa.summarize_layer_config(w3) == qa.QuantSummary(True, 15, 12, 1, 2)
    assert w3["model.language_model.layers.0.mlp.experts.0.gate_proj"] == qa.W3A16_G64_SPEC
    assert w3["model.language_model.layers.0.mlp.experts.0.down_proj"] == qa.W4A16_G128_SPEC

    dense_w3 = qa.build_layer_config(DENSE_MODULES, "w3gu-w4dn")
    assert qa.summarize_layer_config(dense_w3) == qa.QuantSummary(False, 8, 3, 3, 2)
    assert dense_w3["model.language_model.layers.0.linear_attn.in_proj_a"] == qa.BF16_SPEC
    assert dense_w3["model.language_model.layers.0.mlp.gate_proj"] == qa.W3A16_G64_SPEC
    assert dense_w3["model.language_model.layers.0.mlp.down_proj"] == qa.W4A16_G128_SPEC

    with pytest.raises(ValueError, match="Unsupported preset"):
        qa.build_layer_config(QWEN4_MODULES, cast(Any, "invalid"))


def test_validate_output_config_and_autoround_018_regexes() -> None:
    extra = {
        ".*linear_attn.*": {"bits": 16, "data_type": "float"},
        "model.language_model.layers.0.mlp.experts.0.gate_proj": {"bits": 3, "group_size": 64},
        r".*model\.language_model\.layers\.[0-1]\.mlp\.experts\.gate_up_proj.*": {
            "bits": 3,
            "group_size": 64,
        },
    }
    assert (
        qa.validate_output_config(
            _base_valid_cfg({".*linear_attn.*": {"bits": 16, "data_type": "float"}}), "w4a16"
        )
        == []
    )
    assert qa.validate_output_config(_base_valid_cfg(extra), "w3gu-w4dn") == []

    bad = _base_valid_cfg(
        {
            "model.language_model.layers.0.linear_attn.out_proj": {
                "bits": 4,
                "group_size": 128,
                "sym": True,
            },
            r".*model\.language_model\.layers\.[0-1]\.mlp\.experts\.down_proj.*": {
                "bits": 3,
                "group_size": 128,
                "sym": False,
            },
        }
    )
    bad["quantization_config"]["group_size"] = 64
    bad["quantization_config"]["sym"] = False
    joined = "\n".join(qa.validate_output_config(bad, "w3gu-w4dn"))
    assert "group_size=64" in joined
    assert "sym=False" in joined
    assert "linear_attn.out_proj" in joined
    assert "not a gate/up projection" in joined


def test_extract_fused_3d_experts_and_regex_rules(tmp_path: Path) -> None:
    ckpt = tmp_path / "qwen4"
    ckpt.mkdir()
    (ckpt / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {},
                "weight_map": {
                    "model.language_model.layers.0.mlp.experts.gate_up_proj": "s1.safetensors",
                    "model.language_model.layers.0.mlp.experts.down_proj": "s1.safetensors",
                    "model.language_model.layers.0.linear_attn.in_proj_qkv.weight": "s2.safetensors",
                },
            }
        ),
        encoding="utf-8",
    )
    cfg = qa.build_layer_config(qa.extract_module_names_from_checkpoint(ckpt), "w3gu-w4dn")
    assert cfg["model.language_model.layers.0.mlp.experts.gate_up_proj"] == qa.W3A16_G64_SPEC
    assert cfg["model.language_model.layers.0.mlp.experts.down_proj"] == qa.W4A16_G128_SPEC

    rules = qa.build_autoround_regex_rules("w3gu-w4dn", is_moe=True)
    assert re.search(
        qa._MOE_W3_GATE_UP_REGEXES[0], "model.language_model.layers.39.mlp.experts.255.up_proj"
    )
    assert not re.search(qa._MOE_W3_GATE_UP_REGEXES[0], "mtp.layers.0.mlp.experts.0.gate_proj")
    assert qa.validate_output_config(_base_valid_cfg(rules), "w3gu-w4dn") == []


def test_stage_merge_and_single_file_upgrade(tmp_path: Path) -> None:
    src, out = tmp_path / "src", tmp_path / "out"
    src.mkdir()
    out.mkdir()
    _write_st(
        src / "s1.safetensors",
        {"model.language_model.layers.0.mlp.experts.0.gate_proj.weight": b"LLM"},
    )
    _write_st(
        src / "s2.safetensors", {"model.language_model.embed_tokens_per_layer.weight": b"PLE_BYTES"}
    )
    _write_st(src / "s3.safetensors", {"model.visual.blocks.0.attn.qkv.weight": b"VIS"})
    wm = {
        "model.language_model.layers.0.mlp.experts.0.gate_proj.weight": "s1.safetensors",
        "model.language_model.embed_tokens_per_layer.weight": "s2.safetensors",
        "model.visual.blocks.0.attn.qkv.weight": "s3.safetensors",
    }
    (src / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": 15}, "weight_map": wm}), encoding="utf-8"
    )

    part = qa.partition_safetensors_shards(wm, skip_families=("ple", "vision"))
    assert part.skipped_shards == ("s2.safetensors", "s3.safetensors")
    stage = qa.stage_calibration_checkpoint(src, tmp_path / "stage", part)
    assert (stage / "s1.safetensors").is_symlink()
    assert not (stage / "s2.safetensors").exists()

    # Collision with s2.safetensors
    _write_st(
        out / "s2.safetensors",
        {"model.language_model.layers.0.mlp.experts.0.gate_proj.qweight": b"Q4"},
    )
    (out / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {},
                "weight_map": {
                    "model.language_model.layers.0.mlp.experts.0.gate_proj.qweight": "s2.safetensors"
                },
            }
        ),
        encoding="utf-8",
    )
    merged = qa.merge_skipped_shards(src, out, part.skipped_weight_map)
    assert merged["restored_tensors"] == 2
    assert "preserved-s2.safetensors" in merged["restored_shards"]
    idx = json.loads((out / "model.safetensors.index.json").read_text(encoding="utf-8"))
    assert idx["metadata"]["total_size"] == len(b"Q4") + len(b"PLE_BYTES") + len(b"VIS")

    # Single-file export upgrade
    single_out = tmp_path / "single_out"
    single_out.mkdir()
    _write_st(single_out / "model.safetensors", {"w.qweight": b"QUANT"})
    merged2 = qa.merge_skipped_shards(
        src, single_out, {"model.visual.blocks.0.attn.qkv.weight": "s3.safetensors"}
    )
    assert merged2["total_tensors"] == 2


def test_shard_security_and_invalid_families(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="Unknown skip shard families"):
        qa.parse_skip_shard_families("ple,bogus")
    with pytest.raises(ValueError, match="path separators forbidden"):
        qa.partition_safetensors_shards({"a": "../secret.safetensors"})

    outside = tmp_path / "outside.safetensors"
    outside.write_bytes(b"SECRET")
    src, out = tmp_path / "s", tmp_path / "o"
    src.mkdir()
    out.mkdir()
    (src / "escape.safetensors").symlink_to(outside)
    _write_st(out / "model.safetensors", {"w": b"1"})
    with pytest.raises(ValueError, match="resolves outside"):
        qa.merge_skipped_shards(src, out, {"k": "escape.safetensors"})


def test_ngram_compat_resolve_export_and_card(tmp_path: Path) -> None:
    model_py = tmp_path / "model.py"
    model_py.write_text(
        f"def f(m):\n    {qa._AUTOROUND_NGRAM_BUG_OLD}\n        return []\n", encoding="utf-8"
    )
    assert (
        qa.check_autoround_qwen4_ngram_compat(apply_patch=False, model_py_path=model_py)[0] is False
    )
    assert (
        qa.check_autoround_qwen4_ngram_compat(apply_patch=True, model_py_path=model_py)[0] is True
    )
    assert (
        "already case-insensitive"
        in qa.check_autoround_qwen4_ngram_compat(apply_patch=True, model_py_path=model_py)[1]
    )

    nested = tmp_path / "root" / "export"
    nested.mkdir(parents=True)
    (nested / "config.json").write_text("{}", encoding="utf-8")
    _write_st(nested / "model.safetensors", {"w": b"1"})
    assert qa.resolve_exported_checkpoint_dir(tmp_path / "root") == nested

    card = qa.render_model_card(
        "Qwen/Qwen4-35B-A3B",
        "abc1234",
        "w3gu-w4dn",
        {"license": "mit"},
        qa.QuantSummary(True, 10, 4, 2, 4),
    )
    assert card.startswith("---\nbase_model: Qwen/Qwen4-35B-A3B\nlicense: mit\n")
    assert "w3a16-g64" in card
    assert "xedeek pull <your-org>/<this-repo> --name qwen4-35b-a3b" in card


def test_cli_dry_run_security_defaults_and_push_fail_fast(tmp_path: Path) -> None:
    secret = "hf_test_secret_token_never_print_me"
    proc = subprocess.run(
        [
            sys.executable,
            str(SCRIPT_PATH),
            "--model",
            "Qwen/Qwen4-35B-A3B",
            "--preset",
            "w3gu-w4dn",
            "--output-dir",
            str(tmp_path / "out"),
            "--skip-unquantized-shards",
            "--dry-run",
        ],
        check=True,
        capture_output=True,
        text=True,
        env=_iso_env(tmp_path, hf_token=secret),
    )
    assert secret not in proc.stdout
    assert secret not in proc.stderr
    payload = json.loads(proc.stdout)
    assert payload["dry_run"] is True
    assert payload["hf_token_set"] is True
    assert payload["stats"]["w3_modules"] == 2

    fail = subprocess.run(
        [
            sys.executable,
            str(SCRIPT_PATH),
            "--model",
            "Qwen/Qwen4-35B-A3B",
            "--output-dir",
            str(tmp_path / "o"),
            "--push-to-hub",
            "org/repo",
        ],
        capture_output=True,
        text=True,
        check=False,
        env=_iso_env(tmp_path),
    )
    assert fail.returncode == 2
    assert "HF_TOKEN" in fail.stderr
