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


def _iso_env(tmp_path: Path) -> dict[str, str]:
    return {
        "PATH": "/usr/bin:/bin",
        "HOME": str(tmp_path),
        "TMPDIR": str(tmp_path),
        "PYTHONNOUSERSITE": "1",
    }


def test_synthetic_flash_next_cli_generates_hf_safetensors_and_golden(tmp_path: Path) -> None:
    out_dir, out_golden = tmp_path / "synth_w3_hf", tmp_path / "synth_w3.json"
    cmd = [
        sys.executable,
        str(SYNTH_FLASH_SCRIPT),
        "--synthetic-flash-next",
        "--moe-quant",
        "w3_gu_w4_dn",
        "--out-dir",
        str(out_dir),
        "--golden-out",
        str(out_golden),
    ]
    proc = subprocess.run(cmd, check=True, capture_output=True, text=True, env=_iso_env(tmp_path))
    assert "Generated synthetic Flash-Next HF dir" in proc.stdout
    cfg_path, st_path = out_dir / "config.json", out_dir / "model.safetensors"
    assert cfg_path.is_file()
    assert st_path.is_file()
    assert out_golden.is_file()

    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    assert cfg["architectures"] == ["Qwen4MoeForConditionalGeneration"]
    assert cfg["text_config"]["num_hidden_layers"] == 4
    assert qa.validate_output_config(cfg, "w3gu-w4dn") == []

    hdr = qa.read_safetensors_header(st_path)
    assert hdr["model.language_model.embed_tokens.weight"]["dtype"] == "BF16"
    assert hdr["model.language_model.embed_tokens.weight"]["shape"] == [512, 256]
    assert hdr["model.language_model.hyper_connection_mixer.hc_norm.weight"]["shape"] == [1024]
    ple_k = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.shard_0.weight"
    assert hdr[ple_k]["shape"] == [1024, 16]
    g_k = "model.language_model.layers.0.mlp.experts.0.gate_proj.qweight"
    d_k = "model.language_model.layers.0.mlp.experts.0.down_proj.qweight"
    assert hdr[g_k]["dtype"] == "I32"
    assert hdr[g_k]["shape"] == [24, 128]
    assert hdr[d_k]["dtype"] == "I32"
    assert hdr[d_k]["shape"] == [16, 256]

    golden = json.loads(out_golden.read_text(encoding="utf-8"))
    assert golden["prompt_ids"] == [1, 42, 7, 199, 13, 88]
    assert len(golden["prefill_last_logits_head16"]) == 16
    assert np.all(np.isfinite(np.asarray(golden["prefill_last_logits_head16"])))
    assert len(golden["generated_ids"]) == 8


def test_synthetic_flash_next_is_deterministic_for_w4a16(tmp_path: Path) -> None:
    d1, d2 = tmp_path / "run1_hf", tmp_path / "run2_hf"
    g1 = synthetic_flash_next.generate_synthetic_flash_next(
        d1, tmp_path / "r1.json", seed=2026, gen_steps=4
    )
    g2 = synthetic_flash_next.generate_synthetic_flash_next(
        d2, tmp_path / "r2.json", seed=2026, gen_steps=4
    )
    assert g1 == g2
    assert (d1 / "config.json").read_bytes() == (d2 / "config.json").read_bytes()
    assert (d1 / "model.safetensors").read_bytes() == (d2 / "model.safetensors").read_bytes()
    assert (
        qa.validate_output_config(
            json.loads((d1 / "config.json").read_text(encoding="utf-8")), "w4a16"
        )
        == []
    )


def test_synthetic_flash_next_bf16_mode_emits_fused_experts(tmp_path: Path) -> None:
    out_dir = tmp_path / "bf16_hf"
    g = synthetic_flash_next.generate_synthetic_flash_next(
        out_dir, tmp_path / "b.json", seed=99, gen_steps=3, moe_quant="bf16"
    )
    assert "quantization_config" not in json.loads(
        (out_dir / "config.json").read_text(encoding="utf-8")
    )
    hdr = qa.read_safetensors_header(out_dir / "model.safetensors")
    assert hdr["model.language_model.layers.0.mlp.experts.gate_up_proj"]["dtype"] == "BF16"
    assert hdr["model.language_model.layers.0.mlp.experts.gate_up_proj"]["shape"] == [20, 256, 256]
    assert hdr["model.language_model.layers.0.mlp.experts.down_proj"]["shape"] == [20, 256, 128]
    assert len(g["generated_ids"]) == 3


def test_hf_synth_autoround_pack_unpack_and_bf16_roundtrip() -> None:
    w = (np.random.default_rng(123).standard_normal((128, 256)) * 0.2).astype(np.float32)
    qw4, qz4, sc4, dq4 = synth.quantize_autoround_w4_g128(w)
    assert (qw4.shape, qz4.shape, sc4.shape) == ((32, 128), (2, 16), (2, 128))
    assert np.all(qz4.view(np.uint32) == synth.AUTOGPTQ_SYM_QZEROS_WORD)
    assert np.array_equal(synth.unpack_autoround_w4_g128(qw4, sc4), dq4)

    qw3, qz3, sc3, dq3 = synth.quantize_autoround_w3_g64(w)
    assert (qw3.shape, qz3.shape, sc3.shape) == ((24, 128), (4, 12), (4, 128))
    exp_qz3 = np.tile(np.array(synth.AUTOGPTQ_SYM_QZEROS_3BIT_WORDS, dtype=np.uint32), (4, 4))
    assert np.array_equal(qz3.view(np.uint32), exp_qz3)
    assert np.array_equal(synth.unpack_autoround_w3_g64(qw3, sc3), dq3)

    bf16 = np.array([0.0, 1.0, -1.5, 3.25], dtype=np.float32)
    assert np.array_equal(synth.bf16_bytes_to_f32(synth.f32_to_bf16_bytes(bf16), (4,)), bf16)
