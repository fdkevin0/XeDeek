"""Tier-1 unit tests for independent FP64 golden reference oracles in `tools/golden/`."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

import quantize_autoround as qa
from golden import _hf_synth as synth
from golden import synthetic_flash_next

REPO_ROOT = Path(__file__).resolve().parents[2]
SYNTH_FLASH_SCRIPT = REPO_ROOT / "tools" / "golden" / "synthetic_flash_next.py"


def _isolated_python_env(tmp_path: Path) -> dict[str, str]:
    return {
        "PATH": "/usr/bin:/bin",
        "HOME": str(tmp_path),
        "TMPDIR": str(tmp_path),
        "PYTHONNOUSERSITE": "1",
    }


def test_synthetic_flash_next_cli_generates_hf_safetensors_and_golden(tmp_path: Path) -> None:
    out_dir = tmp_path / "synth_w3_hf"
    out_golden = tmp_path / "synth_w3.json"
    proc = subprocess.run(
        [
            sys.executable,
            str(SYNTH_FLASH_SCRIPT),
            "--synthetic-flash-next",
            "--moe-quant",
            "w3_gu_w4_dn",
            "--out-dir",
            str(out_dir),
            "--golden-out",
            str(out_golden),
        ],
        check=True,
        capture_output=True,
        text=True,
        env=_isolated_python_env(tmp_path),
    )
    assert "Generated synthetic Flash-Next HF dir" in proc.stdout
    cfg_path = out_dir / "config.json"
    st_path = out_dir / "model.safetensors"
    assert cfg_path.is_file()
    assert st_path.is_file()
    assert out_golden.is_file()

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert cfg["architectures"] == ["Qwen4MoeForConditionalGeneration"]
    assert cfg["text_config"]["num_hidden_layers"] == 4
    assert qa.validate_output_config(cfg, "w3gu-w4dn") == []

    hdr = synth.read_safetensors_header(st_path)
    assert hdr["model.language_model.embed_tokens.weight"]["dtype"] == "BF16"
    assert hdr["model.language_model.embed_tokens.weight"]["shape"] == [512, 256]
    assert hdr["model.language_model.hyper_connection_mixer.hc_norm.weight"]["shape"] == [1024]
    assert hdr["model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight"][
        "shape"
    ] == [1024, 16]
    # W3A16-G64 gate_proj (K=256 -> 24 packed rows, N=128) and W4A16-G128 down_proj (K=128 -> 16 rows, N=256)
    assert hdr["model.language_model.layers.0.mlp.experts.0.gate_proj.qweight"]["dtype"] == "I32"
    assert hdr["model.language_model.layers.0.mlp.experts.0.gate_proj.qweight"]["shape"] == [
        24,
        128,
    ]
    assert hdr["model.language_model.layers.0.mlp.experts.0.down_proj.qweight"]["dtype"] == "I32"
    assert hdr["model.language_model.layers.0.mlp.experts.0.down_proj.qweight"]["shape"] == [
        16,
        256,
    ]

    golden = json.loads(out_golden.read_text(encoding="utf-8"))
    assert golden["prompt_ids"] == [1, 42, 7, 199, 13, 88]
    assert len(golden["prefill_last_logits_head16"]) == 16
    assert np.all(np.isfinite(np.asarray(golden["prefill_last_logits_head16"])))
    assert len(golden["generated_ids"]) == 8


def test_synthetic_flash_next_is_deterministic_for_w4a16(tmp_path: Path) -> None:
    dir1 = tmp_path / "run1_hf"
    dir2 = tmp_path / "run2_hf"
    g1 = synthetic_flash_next.generate_synthetic_flash_next(
        dir1, tmp_path / "run1.json", seed=2026, gen_steps=4
    )
    g2 = synthetic_flash_next.generate_synthetic_flash_next(
        dir2, tmp_path / "run2.json", seed=2026, gen_steps=4
    )
    assert g1 == g2
    assert (dir1 / "config.json").read_bytes() == (dir2 / "config.json").read_bytes()
    assert (dir1 / "model.safetensors").read_bytes() == (dir2 / "model.safetensors").read_bytes()
    cfg = json.loads((dir1 / "config.json").read_text(encoding="utf-8"))
    assert qa.validate_output_config(cfg, "w4a16") == []


def test_synthetic_flash_next_bf16_mode_emits_fused_experts(tmp_path: Path) -> None:
    out_dir = tmp_path / "bf16_hf"
    out_golden = tmp_path / "bf16_golden.json"
    golden = synthetic_flash_next.generate_synthetic_flash_next(
        out_dir, out_golden, seed=99, gen_steps=3, moe_quant="bf16"
    )
    cfg = json.loads((out_dir / "config.json").read_text(encoding="utf-8"))
    assert "quantization_config" not in cfg
    hdr = synth.read_safetensors_header(out_dir / "model.safetensors")
    assert hdr["model.language_model.layers.0.mlp.experts.gate_up_proj"]["dtype"] == "BF16"
    assert hdr["model.language_model.layers.0.mlp.experts.gate_up_proj"]["shape"] == [20, 256, 256]
    assert hdr["model.language_model.layers.0.mlp.experts.down_proj"]["shape"] == [20, 256, 128]
    assert len(golden["generated_ids"]) == 3


def test_hf_synth_autoround_pack_unpack_and_bf16_roundtrip() -> None:
    rng = np.random.default_rng(123)
    w = (rng.standard_normal((128, 256)) * 0.2).astype(np.float32)

    qw4, qz4, sc4, dq4 = synth.quantize_autoround_w4_g128(w)
    assert qw4.shape == (32, 128)
    assert qz4.shape == (2, 16)
    assert sc4.shape == (2, 128)
    assert np.all(qz4.view(np.uint32) == synth.AUTOGPTQ_SYM_QZEROS_WORD)
    assert np.array_equal(synth.unpack_autoround_w4_g128(qw4, sc4), dq4)

    qw3, qz3, sc3, dq3 = synth.quantize_autoround_w3_g64(w)
    assert qw3.shape == (24, 128)
    assert qz3.shape == (4, 12)
    assert sc3.shape == (4, 128)
    expected_qz3 = np.tile(np.array(synth.AUTOGPTQ_SYM_QZEROS_3BIT_WORDS, dtype=np.uint32), (4, 4))
    assert np.array_equal(qz3.view(np.uint32), expected_qz3)
    assert np.array_equal(synth.unpack_autoround_w3_g64(qw3, sc3), dq3)

    bf16_vals = np.array([0.0, 1.0, -1.5, 3.25], dtype=np.float32)
    raw = synth.f32_to_bf16_bytes(bf16_vals)
    assert np.array_equal(synth.bf16_bytes_to_f32(raw, (4,)), bf16_vals)
