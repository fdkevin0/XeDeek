"""Tier-1 unit tests for independent FP64 golden reference oracles in `tools/golden/`."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

import quantize_autoround as qa
from golden import _hf_synth as synth
from golden import golden_ref, inkling_ref, synthetic_flash_next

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


def test_golden_ref_primitives_and_quantized_forward() -> None:
    x = np.array([3.0, 4.0], dtype=np.float32)
    w = np.array([1.0, 1.0], dtype=np.float32)
    normed = golden_ref.rms_norm(x, w, eps=0.0)
    expected_rms = np.sqrt(12.5)
    assert np.allclose(normed, x / expected_rms, atol=1e-6)

    rope_zero = golden_ref.apply_rope_neox(np.ones((2, 4), dtype=np.float32), pos=0, theta=10000.0)
    assert np.allclose(rope_zero, np.ones((2, 4), dtype=np.float32), atol=1e-6)
    assert np.isclose(float(golden_ref.silu(np.array([0.0], dtype=np.float32))[0]), 0.0)

    rng = np.random.default_rng(7)
    h_dim, inter, vocab = 128, 128, 32
    cfg = {
        "num_hidden_layers": 1,
        "hidden_size": h_dim,
        "intermediate_size": inter,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "head_dim": 64,
        "rms_norm_eps": 1e-6,
        "rope_theta": 10000.0,
        "active_lm_head_vocab": vocab,
    }
    qkv_qw, qkv_sc = synth.quantize_pack_w4a16_g128(
        (rng.standard_normal((3 * h_dim, h_dim)) * 0.05).astype(np.float32)
    )
    o_qw, o_sc = synth.quantize_pack_w4a16_g128(
        (rng.standard_normal((h_dim, h_dim)) * 0.05).astype(np.float32)
    )
    gu_qw, gu_sc = synth.quantize_pack_w4a16_g128(
        synth.interleave_gate_up(
            (rng.standard_normal((inter, h_dim)) * 0.05).astype(np.float32),
            (rng.standard_normal((inter, h_dim)) * 0.05).astype(np.float32),
        )
    )
    d_qw, d_sc = synth.quantize_pack_w4a16_g128(
        (rng.standard_normal((h_dim, inter)) * 0.05).astype(np.float32)
    )
    lm_qw, lm_sc = synth.quantize_pack_q8_g128(
        (rng.standard_normal((vocab, h_dim)) * 0.1).astype(np.float32)
    )
    res = golden_ref.run_quantized_reference(
        cfg=cfg,
        embed_f16=(rng.standard_normal((vocab, h_dim)) * 0.1).astype(np.float16),
        final_norm=np.ones(h_dim, dtype=np.float32),
        lm_qw=lm_qw,
        lm_sc=lm_sc,
        layer_weights=[
            {
                "attn_norm": np.ones(h_dim, dtype=np.float32),
                "qkv_qw": qkv_qw,
                "qkv_sc": qkv_sc,
                "qkv_shape": (3 * h_dim, h_dim),
                "q_norm": np.ones(64, dtype=np.float32),
                "k_norm": np.ones(64, dtype=np.float32),
                "o_qw": o_qw,
                "o_sc": o_sc,
                "o_shape": (h_dim, h_dim),
                "mlp_norm": np.ones(h_dim, dtype=np.float32),
                "gu_qw": gu_qw,
                "gu_sc": gu_sc,
                "gu_shape": (2 * inter, h_dim),
                "d_qw": d_qw,
                "d_sc": d_sc,
                "d_shape": (h_dim, inter),
            }
        ],
        prompt_ids=[1, 2, 3],
        decode_steps=3,
    )
    assert len(res["generated_ids"]) == 3
    assert len(res["prefill_last_logits_head16"]) == 16


def _make_inkling_layer_weights(
    rng: np.random.Generator,
    *,
    h_dim: int,
    moe_inter: int,
    n_heads: int,
    head_dim: int,
    num_experts: int,
    with_controller: bool,
) -> dict[str, object]:
    qkv_qw, qkv_sc = synth.quantize_pack_w4a16_g128(
        (rng.standard_normal((3 * h_dim, h_dim)) * 0.05).astype(np.float32)
    )
    o_qw, o_sc = synth.quantize_pack_w4a16_g128(
        (rng.standard_normal((h_dim, h_dim)) * 0.05).astype(np.float32)
    )
    og_qw, og_sc = synth.quantize_pack_w4a16_g128(
        (rng.standard_normal((h_dim, h_dim)) * 0.05).astype(np.float32)
    )
    experts = []
    for _ in range(num_experts):
        gu_qw, gu_sc = synth.quantize_pack_w4a16_g128(
            synth.interleave_gate_up(
                (rng.standard_normal((moe_inter, h_dim)) * 0.05).astype(np.float32),
                (rng.standard_normal((moe_inter, h_dim)) * 0.05).astype(np.float32),
            )
        )
        d_qw, d_sc = synth.quantize_pack_w4a16_g128(
            (rng.standard_normal((h_dim, moe_inter)) * 0.05).astype(np.float32)
        )
        experts.append(
            {
                "gu_qw": gu_qw,
                "gu_sc": gu_sc,
                "gu_shape": (2 * moe_inter, h_dim),
                "d_qw": d_qw,
                "d_sc": d_sc,
                "d_shape": (h_dim, moe_inter),
            }
        )
    layer: dict[str, object] = {
        "attn_norm": np.ones(h_dim, dtype=np.float32),
        "sconv_w_static": np.full((4, h_dim), 0.25, dtype=np.float32),
        "sconv_dyn_proj": (rng.standard_normal((32, h_dim)) * 0.02).astype(np.float32),
        "sconv_bias": np.zeros(h_dim, dtype=np.float32),
        "qkv_qw": qkv_qw,
        "qkv_sc": qkv_sc,
        "qkv_shape": (3 * h_dim, h_dim),
        "q_norm": np.ones(head_dim, dtype=np.float32),
        "k_norm": np.ones(head_dim, dtype=np.float32),
        "rel_bias": np.zeros((n_heads, 8), dtype=np.float32),
        "attn_sinks": np.zeros(n_heads, dtype=np.float32),
        "o_gate_qw": og_qw,
        "o_gate_sc": og_sc,
        "o_gate_shape": (h_dim, h_dim),
        "o_qw": o_qw,
        "o_sc": o_sc,
        "o_shape": (h_dim, h_dim),
        "mlp_norm": np.ones(h_dim, dtype=np.float32),
        "router_w": (rng.standard_normal((num_experts, h_dim)) * 0.05).astype(np.float32),
        "experts": experts,
        "attnres_q": (rng.standard_normal(h_dim) * 0.05).astype(np.float32),
        "attnres_key_norm": np.ones(h_dim, dtype=np.float32),
    }
    if with_controller:
        rank = 16
        layer["ctrl_w_down"] = (rng.standard_normal((rank, h_dim)) * 0.05).astype(np.float32)
        layer["ctrl_w_up_forget"] = (rng.standard_normal((rank, h_dim)) * 0.05).astype(np.float32)
        layer["ctrl_w_up_gain"] = (rng.standard_normal((rank, h_dim)) * 0.05).astype(np.float32)
        layer["ctrl_b_forget"] = np.zeros(h_dim, dtype=np.float32)
        layer["ctrl_b_gain"] = np.zeros(h_dim, dtype=np.float32)
    return layer


def test_inkling_ref_self_test_and_schedule() -> None:
    inkling_ref._run_self_test()
    sched = inkling_ref.build_visit_schedule(
        num_prelude=1, num_loop_core=2, loop_repeats=3, num_coda=1
    )
    assert sched == [(0, 0), (1, 0), (2, 0), (1, 1), (2, 1), (1, 2), (2, 2), (3, 0)]


def test_inkling_ref_end_to_end_looped_forward() -> None:
    rng = np.random.default_rng(19)
    h_dim, moe_inter, vocab = 128, 128, 32
    cfg = {
        "hidden_size": h_dim,
        "moe_intermediate_size": moe_inter,
        "num_attention_heads": 2,
        "num_key_value_heads": 2,
        "head_dim": 64,
        "rms_norm_eps": 1e-6,
        "active_lm_head_vocab": vocab,
        "num_experts": 2,
        "num_experts_per_tok": 1,
        "num_prelude_layers": 1,
        "num_loop_core_layers": 1,
        "loop_repeats": 2,
        "num_coda_layers": 1,
        "global_layer_ids": [0, 2],
        "attnres_block_size": 2,
        "logit_softcap": 30.0,
    }
    lm_qw, lm_sc = synth.quantize_pack_w4a16_g128(
        (rng.standard_normal((vocab, h_dim)) * 0.1).astype(np.float32)
    )
    layers = [
        _make_inkling_layer_weights(
            rng,
            h_dim=h_dim,
            moe_inter=moe_inter,
            n_heads=2,
            head_dim=64,
            num_experts=2,
            with_controller=False,
        ),
        _make_inkling_layer_weights(
            rng,
            h_dim=h_dim,
            moe_inter=moe_inter,
            n_heads=2,
            head_dim=64,
            num_experts=2,
            with_controller=True,
        ),
        _make_inkling_layer_weights(
            rng,
            h_dim=h_dim,
            moe_inter=moe_inter,
            n_heads=2,
            head_dim=64,
            num_experts=2,
            with_controller=False,
        ),
    ]
    res = inkling_ref.run_inkling2_reference(
        cfg=cfg,
        embed_f16=(rng.standard_normal((vocab, h_dim)) * 0.1).astype(np.float16),
        final_norm=np.ones(h_dim, dtype=np.float32),
        lm_qw=lm_qw,
        lm_sc=lm_sc,
        lm_head_quant="w4a16",
        layer_weights=layers,
        prompt_ids=[1, 2],
        decode_steps=2,
    )
    assert res["arch"] == "inkling2_loop"
    assert res["num_logical_visits"] == 4
    assert res["schedule"] == [[0, 0], [1, 0], [1, 1], [2, 0]]
    assert len(res["generated_ids"]) == 2
    assert len(res["prefill_last_logits_head16"]) == 16
    assert res["prefill_max_abs_logit"] <= 30.0
