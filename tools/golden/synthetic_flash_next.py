#!/usr/bin/env python3
"""Independent FP64 synthetic Qwen4 / Flash-Next HF Safetensors & golden-trace generator.

Generates a compact, standard HuggingFace Safetensors model directory (`config.json` +
`model.safetensors`) matching `Qwen4MoeForConditionalGeneration` (4-stream Dynamic HC-4,
Real Layer-1 PLE N-gram embedding, 3 GDN layers + 1 QSA full-attention layer, 20 routed
MoE experts + shared expert) along with exact FP64 golden JSON traces (`prompt_ids`,
`prefill_last_logits_head16`, `generated_ids`) consumed by Rust GPU parity tests.
"""

from __future__ import annotations

import argparse
import json
import math
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

if __package__:
    from ._hf_synth import (
        quantize_autoround_w3_g64,
        quantize_autoround_w4_g128,
        quantize_pack_q8_g128,
        quantize_pack_w4a16_g128,
        round_to_bf16_f32,
        tensor_entry,
        unpack_q8_g128,
        unpack_w4a16_g128,
        write_safetensors,
    )
else:
    from _hf_synth import (
        quantize_autoround_w3_g64,
        quantize_autoround_w4_g128,
        quantize_pack_q8_g128,
        quantize_pack_w4a16_g128,
        round_to_bf16_f32,
        tensor_entry,
        unpack_q8_g128,
        unpack_w4a16_g128,
        write_safetensors,
    )

MASK64 = (1 << 64) - 1
MOE_QUANT_CHOICES = ("w4a16_g128", "w3_gu_w4_dn", "bf16")
DEFAULT_PROMPT_IDS = [1, 42, 7, 199, 13, 88]
PLE_LAYER_MULTIPLIERS = (1000003, 1000033, 1000037)


def rmsnorm_f64(x: np.ndarray, w: np.ndarray, eps: float) -> np.ndarray:
    rms = np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    return (x / rms) * w


def sigmoid_f64(x: np.ndarray | float) -> np.ndarray:
    return np.asarray(1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0))), dtype=np.float64)


def silu_f64(x: np.ndarray) -> np.ndarray:
    return x * sigmoid_f64(x)


def softplus_f64(x: np.ndarray) -> np.ndarray:
    return np.where(x > 20.0, x, np.log1p(np.exp(np.minimum(x, 20.0))))


def _quant_dequant_linear(w_bf16_f32: np.ndarray, *, use_q8: bool) -> np.ndarray:
    n, k = w_bf16_f32.shape
    if use_q8:
        qw, sc = quantize_pack_q8_g128(w_bf16_f32)
        return unpack_q8_g128(qw, sc, n, k).astype(np.float64)
    qw, sc = quantize_pack_w4a16_g128(w_bf16_f32)
    return unpack_w4a16_g128(qw, sc, n, k).astype(np.float64)


def _quant_dequant_dhc_up(up_bf16_f32: np.ndarray, *, use_q8: bool) -> np.ndarray:
    rows, lowrank = up_bf16_f32.shape
    k_pad = ((lowrank + 127) // 128) * 128
    padded = np.zeros((rows, k_pad), dtype=np.float32)
    padded[:, :lowrank] = up_bf16_f32
    return _quant_dequant_linear(padded, use_q8=use_q8)[:, :lowrank]


def _run_dynamic_hc_f64(
    x_hc: np.ndarray,
    hc_norm_p1: np.ndarray,
    down_w: np.ndarray,
    up_w: np.ndarray,
    inject_w: np.ndarray | None,
    eps: float,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Exact FP64 4-stream Dynamic Hyper-Connection mixer matching `esimd_hc_qsa_ple.cpp`."""
    hc_count, h_dim = x_hc.shape
    norm_4 = hc_norm_p1.reshape(hc_count, h_dim)
    hc_normed = np.empty_like(x_hc)
    for s in range(hc_count):
        hc_normed[s] = rmsnorm_f64(x_hc[s], norm_4[s], eps)

    flat = hc_normed.reshape(-1)
    post: np.ndarray | None = None
    if inject_w is not None:
        dots = 0.25 * (inject_w @ flat)
        post = 2.0 * sigmoid_f64(dots)

    mid = silu_f64(0.25 * (down_w @ flat))
    gate = (up_w @ mid).reshape(hc_count, h_dim)
    mixed = 0.25 * np.sum(sigmoid_f64(gate) * hc_normed, axis=0)
    return mixed, post


def _ple_lookup_f64(
    tok_cur: int,
    tok_prev1: int,
    tok_prev2: int,
    pos: int,
    eos_token_id: int,
    multipliers: tuple[int, int, int],
    vocab_sizes: np.ndarray,
    offsets: np.ndarray,
    ple_table: np.ndarray,
) -> np.ndarray:
    """Exact Layer-1 PLE N-gram hash matching `xedeek_engine::flash_next::prep::ple_real`."""
    t0 = tok_cur & MASK64
    t1 = (
        tok_prev1 & MASK64
        if (pos >= 1 and tok_prev1 >= 0 and tok_prev1 != eos_token_id)
        else eos_token_id & MASK64
    )
    t2 = (
        tok_prev2 & MASK64
        if (
            pos >= 2
            and t1 != (eos_token_id & MASK64)
            and tok_prev2 >= 0
            and tok_prev2 != eos_token_id
        )
        else eos_token_id & MASK64
    )
    m0, m1, m2 = (m & MASK64 for m in multipliers)
    mix2 = ((t0 * m0) & MASK64) ^ ((t1 * m1) & MASK64)
    mix3 = mix2 ^ ((t2 * m2) & MASK64)

    n_heads = int(vocab_sizes.shape[0])
    heads_per_ngram = n_heads // 2
    ple_dim = int(ple_table.shape[1])
    emb = np.empty(n_heads * ple_dim, dtype=np.float64)
    for h in range(n_heads):
        mixed = mix2 if h < heads_per_ngram else mix3
        row = int(mixed % int(vocab_sizes[h])) + int(offsets[h])
        emb[h * ple_dim : (h + 1) * ple_dim] = ple_table[row]
    return emb


def run_fp64_golden(
    text_cfg: dict[str, Any],
    weights: dict[str, Any],
    prompt_ids: list[int],
    gen_steps: int = 8,
) -> dict[str, Any]:
    """Exact FP64 reference matching Qwen4 / Flash-Next (DHC-4 + Real PLE + GDN + QSA + MoE)."""
    n_layers = int(text_cfg["num_hidden_layers"])
    hidden = int(text_cfg["hidden_size"])
    eps = float(text_cfg["rms_norm_eps"])
    rope_cfg = text_cfg["rope_parameters"]
    rope_theta = float(rope_cfg["rope_theta"])
    n_heads = int(text_cfg["num_attention_heads"])
    n_kv = int(text_cfg["num_key_value_heads"])
    head_dim = int(text_cfg["head_dim"])
    rot_dim = round(head_dim * float(rope_cfg["partial_rotary_factor"]))
    half_rot = rot_dim // 2
    gqa = n_heads // n_kv
    full_stride = int(text_cfg["full_attention_interval"])
    gdn_kh = int(text_cfg["linear_num_key_heads"])
    gdn_vh = int(text_cfg["linear_num_value_heads"])
    gdn_hd = int(text_cfg["linear_key_head_dim"])
    gdn_qkv_dim = (2 * gdn_kh + gdn_vh) * gdn_hd
    gdn_q_scale = 1.0 / math.sqrt(gdn_hd)
    top_k = int(text_cfg["num_experts_per_tok"])
    norm_topk = bool(text_cfg.get("norm_topk_prob", True))
    hc_count = int(text_cfg["hc_count"])
    ple_layer = int(text_cfg["ple_layer_ids"][0]) - 1
    eos_token_id = int(text_cfg["eos_token_id"])

    gdn_conv_state = {
        layer_idx: np.zeros((4, gdn_qkv_dim), dtype=np.float64)
        for layer_idx in range(n_layers)
        if ((layer_idx + 1) % full_stride) != 0
    }
    gdn_rec_state = {
        layer_idx: np.zeros((gdn_vh, gdn_hd, gdn_hd), dtype=np.float64)
        for layer_idx in range(n_layers)
        if ((layer_idx + 1) % full_stride) != 0
    }
    kv_k: dict[int, list[np.ndarray]] = {
        layer_idx: [] for layer_idx in range(n_layers) if ((layer_idx + 1) % full_stride) == 0
    }
    kv_v: dict[int, list[np.ndarray]] = {
        layer_idx: [] for layer_idx in range(n_layers) if ((layer_idx + 1) % full_stride) == 0
    }
    ple_conv_hist: list[np.ndarray] = []
    tok_hist = [-1, -1]

    def step_token(tok_id: int, pos: int) -> np.ndarray:
        emb = weights["embed"][tok_id]
        x_hc = np.tile(emb[None, :], (hc_count, 1))

        tok_prev2 = tok_hist[0] if pos >= 2 else -1
        tok_prev1 = tok_hist[1] if pos >= 1 else -1
        tok_hist[0] = tok_hist[1]
        tok_hist[1] = tok_id

        for layer_idx in range(n_layers):
            lw = weights["layers"][layer_idx]
            is_gdn = ((layer_idx + 1) % full_stride) != 0

            if layer_idx == ple_layer:
                ple = lw["ple"]
                ple_emb = _ple_lookup_f64(
                    tok_id,
                    tok_prev1,
                    tok_prev2,
                    pos,
                    eos_token_id,
                    ple["multipliers"],
                    ple["vocab_sizes"],
                    ple["offsets"],
                    ple["table"],
                )
                ple_key = (ple["key_proj"] @ ple_emb).reshape(hc_count, hidden)
                ple_val = ple["val_proj"] @ ple_emb
                nk_w = ple["norm_key"].reshape(hc_count, hidden)
                nq_w = ple["norm_query"].reshape(hc_count, hidden)
                nc_w = ple["norm_conv"].reshape(hc_count, hidden)
                conv_w = ple["conv_w"].reshape(4, hc_count, hidden)

                gated_4 = np.empty((hc_count, hidden), dtype=np.float64)
                normed_4 = np.empty((hc_count, hidden), dtype=np.float64)
                inv_sqrt_h = 1.0 / math.sqrt(hidden)
                for s in range(hc_count):
                    nk = rmsnorm_f64(ple_key[s], nk_w[s], eps)
                    nq = rmsnorm_f64(x_hc[s], nq_w[s], eps)
                    dot = float(np.dot(nk, nq)) * inv_sqrt_h
                    mag = math.sqrt(max(abs(dot), 1e-6))
                    g = mag if dot >= 0.0 else -mag
                    sig = float(sigmoid_f64(g))
                    gated_4[s] = sig * ple_val
                    normed_4[s] = rmsnorm_f64(gated_4[s], nc_w[s], eps)

                ple_conv_hist.append(normed_4)
                acc = conv_w[3] * normed_4
                if pos >= 3:
                    acc = acc + conv_w[2] * ple_conv_hist[pos - 3]
                if pos >= 6:
                    acc = acc + conv_w[1] * ple_conv_hist[pos - 6]
                if pos >= 9:
                    acc = acc + conv_w[0] * ple_conv_hist[pos - 9]
                x_hc = x_hc + gated_4 + silu_f64(acc)

            x_norm, a_post = _run_dynamic_hc_f64(
                x_hc,
                lw["attn_hc_norm"],
                lw["attn_hc_down"],
                lw["attn_hc_up"],
                lw["attn_hc_inject"],
                eps,
            )
            assert a_post is not None

            if is_gdn:
                qkv = lw["gdn_qkv"] @ x_norm
                z = lw["gdn_z"] @ x_norm
                a = lw["gdn_a"] @ x_norm
                b = lw["gdn_b"] @ x_norm

                cstate = gdn_conv_state[layer_idx]
                s0 = cstate[(pos - 3) & 3].copy()
                s1 = cstate[(pos - 2) & 3].copy()
                s2 = cstate[(pos - 1) & 3].copy()
                cstate[pos & 3] = qkv
                cw = lw["gdn_conv_w"]
                qkv_conv = silu_f64(cw[0] * s0 + cw[1] * s1 + cw[2] * s2 + cw[3] * qkv)

                q_all = qkv_conv[: gdn_kh * gdn_hd].reshape(gdn_kh, gdn_hd)
                k_all = qkv_conv[gdn_kh * gdn_hd : 2 * gdn_kh * gdn_hd].reshape(gdn_kh, gdn_hd)
                v_all = qkv_conv[2 * gdn_kh * gdn_hd :].reshape(gdn_vh, gdn_hd)
                z_all = z.reshape(gdn_vh, gdn_hd)
                kv_ratio = gdn_vh // gdn_kh

                gdn_out = np.empty((gdn_vh, gdn_hd), dtype=np.float64)
                for vh in range(gdn_vh):
                    kh = vh // kv_ratio
                    qv = q_all[kh]
                    kv = k_all[kh]
                    qv = (qv / math.sqrt(float(np.sum(qv * qv)) + eps)) * gdn_q_scale
                    kv = kv / math.sqrt(float(np.sum(kv * kv)) + eps)
                    g_val = math.exp(
                        -math.exp(float(lw["gdn_a_log"][vh]))
                        * float(softplus_f64(a[vh] + lw["gdn_dt_bias"][vh]))
                    )
                    beta = float(sigmoid_f64(b[vh]))
                    state_s = gdn_rec_state[layer_idx][vh] * g_val
                    kv_mem = state_s @ kv
                    state_s = state_s + np.outer((v_all[vh] - kv_mem) * beta, kv)
                    gdn_rec_state[layer_idx][vh] = state_s
                    o_v = state_s @ qv
                    y_v = rmsnorm_f64(o_v, lw["gdn_norm_w"], eps) * sigmoid_f64(z_all[vh])
                    gdn_out[vh] = y_v

                attn_proj = lw["gdn_out"] @ gdn_out.reshape(-1)
            else:
                q_dim = n_heads * head_dim
                kv_dim = n_kv * head_dim
                qkv = lw["qkv"] @ x_norm
                q = qkv[:q_dim].reshape(n_heads, head_dim)
                k = qkv[q_dim : q_dim + kv_dim].reshape(n_kv, head_dim)
                v = qkv[q_dim + kv_dim :].reshape(n_kv, head_dim)

                q = rmsnorm_f64(q, lw["q_norm"], eps)
                k = rmsnorm_f64(k, lw["k_norm"], eps)

                freqs = 1.0 / (
                    rope_theta ** (2.0 * np.arange(half_rot, dtype=np.float64) / rot_dim)
                )
                angles = pos * freqs
                c_ang = np.cos(angles)
                s_ang = np.sin(angles)

                q0, q1 = q[:, :half_rot].copy(), q[:, half_rot:rot_dim].copy()
                q[:, :half_rot] = q0 * c_ang - q1 * s_ang
                q[:, half_rot:rot_dim] = q1 * c_ang + q0 * s_ang

                k0, k1 = k[:, :half_rot].copy(), k[:, half_rot:rot_dim].copy()
                k[:, :half_rot] = k0 * c_ang - k1 * s_ang
                k[:, half_rot:rot_dim] = k1 * c_ang + k0 * s_ang

                kv_k[layer_idx].append(k.copy())
                kv_v[layer_idx].append(v.copy())

                k_mat = np.stack(kv_k[layer_idx], axis=0)
                v_mat = np.stack(kv_v[layer_idx], axis=0)
                attn_out = np.empty((n_heads, head_dim), dtype=np.float64)
                scale = 1.0 / math.sqrt(head_dim)
                for h_i in range(n_heads):
                    kvh = h_i // gqa
                    scores = (k_mat[:, kvh, :] @ q[h_i]) * scale
                    scores = scores - np.max(scores)
                    probs = np.exp(scores)
                    probs = probs / np.sum(probs)
                    attn_out[h_i] = probs @ v_mat[:, kvh, :]

                ag = lw["attn_gate"] @ x_norm
                attn_flat = attn_out.reshape(-1) * sigmoid_f64(ag)
                attn_proj = lw["o_proj"] @ attn_flat

            x_hc = x_hc + np.outer(a_post, attn_proj)

            x_norm, m_post = _run_dynamic_hc_f64(
                x_hc,
                lw["mlp_hc_norm"],
                lw["mlp_hc_down"],
                lw["mlp_hc_up"],
                lw["mlp_hc_inject"],
                eps,
            )
            assert m_post is not None

            r_logits = lw["router_w"] @ x_norm
            r_logits = r_logits - np.max(r_logits)
            r_probs = np.exp(r_logits)
            r_probs = r_probs / np.sum(r_probs)

            order = sorted(range(len(r_probs)), key=lambda i: (-float(r_probs[i]), i))
            top_ids = order[:top_k]
            top_wts = np.array([r_probs[i] for i in top_ids], dtype=np.float64)
            if norm_topk:
                top_wts = top_wts / np.sum(top_wts)

            moe_out = np.zeros(hidden, dtype=np.float64)
            for eid, wt in zip(top_ids, top_wts, strict=True):
                g_e = lw["exp_gate"][eid] @ x_norm
                u_e = lw["exp_up"][eid] @ x_norm
                mid_e = silu_f64(g_e) * u_e
                moe_out += wt * (lw["exp_down"][eid] @ mid_e)

            sg = lw["shared_gate"] @ x_norm
            su = lw["shared_up"] @ x_norm
            smid = silu_f64(sg) * su
            sout = lw["shared_down"] @ smid
            sgate = float(sigmoid_f64(float(lw["shared_expert_gate"] @ x_norm)))

            x_hc = x_hc + np.outer(m_post, moe_out + sgate * sout)

        x_final, _ = _run_dynamic_hc_f64(
            x_hc,
            weights["final_hc_norm"],
            weights["final_hc_down"],
            weights["final_hc_up"],
            None,
            eps,
        )
        return weights["lm_head"] @ x_final

    last_logits = None
    for pos, tok in enumerate(prompt_ids):
        last_logits = step_token(tok, pos)
    assert last_logits is not None
    prefill_logits16 = [float(v) for v in last_logits[:16]]

    generated: list[int] = []
    next_tok = int(np.argmax(last_logits))
    generated.append(next_tok)
    cur_pos = len(prompt_ids)
    for _ in range(1, gen_steps):
        logits = step_token(next_tok, cur_pos)
        cur_pos += 1
        next_tok = int(np.argmax(logits))
        generated.append(next_tok)

    return {
        "prompt_ids": prompt_ids,
        "prefill_last_logits_head16": prefill_logits16,
        "generated_ids": generated,
    }


def _build_hf_config(text_cfg: dict[str, Any], moe_quant: str) -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "model_type": "qwen4_moe",
        "text_config": text_cfg,
    }
    if moe_quant == "bf16":
        return cfg

    n_layers = int(text_cfg["num_hidden_layers"])
    n_experts = int(text_cfg["num_experts"])
    full_stride = int(text_cfg["full_attention_interval"])
    ple_layer = int(text_cfg["ple_layer_ids"][0]) - 1

    bf16_spec = {"bits": 16, "data_type": "bf16"}
    w3_spec = {"bits": 3, "group_size": 64, "sym": True, "data_type": "int"}
    extra_config: dict[str, dict[str, Any]] = {
        "model.language_model.embed_tokens": dict(bf16_spec),
        "lm_head": dict(bf16_spec),
        "model.language_model.hyper_connection_mixer.input_mix_weight_down": dict(bf16_spec),
        "model.language_model.hyper_connection_mixer.input_mix_weight_up": dict(bf16_spec),
    }
    for layer_idx in range(n_layers):
        p = f"model.language_model.layers.{layer_idx}"
        extra_config[f"{p}.attn_hyper_connection.input_mix_weight_down"] = dict(bf16_spec)
        extra_config[f"{p}.attn_hyper_connection.input_mix_weight_up"] = dict(bf16_spec)
        extra_config[f"{p}.mlp_hyper_connection.input_mix_weight_down"] = dict(bf16_spec)
        extra_config[f"{p}.mlp_hyper_connection.input_mix_weight_up"] = dict(bf16_spec)
        if layer_idx == ple_layer:
            extra_config[f"{p}.ple.key_proj"] = dict(bf16_spec)
            extra_config[f"{p}.ple.value_proj"] = dict(bf16_spec)
        if ((layer_idx + 1) % full_stride) != 0:
            for proj in ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj"):
                extra_config[f"{p}.linear_attn.{proj}"] = dict(bf16_spec)
        else:
            for proj in ("q_proj", "k_proj", "v_proj", "o_proj"):
                extra_config[f"{p}.self_attn.{proj}"] = dict(bf16_spec)
            extra_config[f"{p}.self_attn.indexer.index_qk_proj"] = dict(bf16_spec)
        extra_config[f"{p}.mlp.gate"] = dict(bf16_spec)
        extra_config[f"{p}.mlp.shared_expert_gate"] = dict(bf16_spec)
        for proj in ("gate_proj", "up_proj", "down_proj"):
            extra_config[f"{p}.mlp.shared_expert.{proj}"] = dict(bf16_spec)
        if moe_quant == "w3_gu_w4_dn":
            for eid in range(n_experts):
                extra_config[f"{p}.mlp.experts.{eid}.gate_proj"] = dict(w3_spec)
                extra_config[f"{p}.mlp.experts.{eid}.up_proj"] = dict(w3_spec)

    cfg["quantization_config"] = {
        "quant_method": "auto-round",
        "packing_format": "auto_round:auto_gptq",
        "bits": 4,
        "group_size": 128,
        "sym": True,
        "data_type": "int",
        "scale_dtype": "torch.float16",
        "extra_config": extra_config,
    }
    return cfg


def generate_synthetic_flash_next(
    out_dir: Path,
    out_golden: Path,
    seed: int = 2026,
    gen_steps: int = 8,
    moe_quant: str = "w4a16_g128",
) -> dict[str, Any]:
    """Generate a synthetic Qwen4 / Flash-Next HF Safetensors directory + FP64 golden JSON."""
    if moe_quant not in MOE_QUANT_CHOICES:
        raise ValueError(
            f"Unsupported moe_quant={moe_quant!r}, expected one of {MOE_QUANT_CHOICES}"
        )
    is_autoround = moe_quant != "bf16"
    use_q8_sensitive = not is_autoround
    rng = np.random.default_rng(seed)

    text_cfg: dict[str, Any] = {
        "model_type": "qwen4_moe_text",
        "num_hidden_layers": 4,
        "hidden_size": 256,
        "moe_intermediate_size": 128,
        "shared_expert_intermediate_size": 128,
        "num_experts": 20,
        "num_experts_per_tok": 4,
        "norm_topk_prob": True,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
        "head_dim": 256,
        "vocab_size": 512,
        "max_position_embeddings": 4096,
        "rms_norm_eps": 1e-6,
        "rope_parameters": {
            "rope_theta": 10000000.0,
            "partial_rotary_factor": 0.25,
        },
        "tie_word_embeddings": False,
        "full_attention_interval": 4,
        "layer_types": [
            "linear_attention",
            "linear_attention",
            "linear_attention",
            "full_attention",
        ],
        "linear_num_key_heads": 2,
        "linear_num_value_heads": 4,
        "linear_key_head_dim": 128,
        "linear_value_head_dim": 128,
        "linear_conv_kernel_dim": 4,
        "indexer_n_heads": 4,
        "indexer_head_dim": 128,
        "indexer_compress_ratio": 4,
        "indexer_budget": 2048,
        "hc_count": 4,
        "hc_lowrank": 32,
        "ple_layer_ids": [2],
        "ngram_size": 3,
        "heads_per_ngram": 8,
        "ple_embed_dim": 256,
        "eos_token_id": 511,
    }

    h_dim = int(text_cfg["hidden_size"])
    hc_count = int(text_cfg["hc_count"])
    hc_hidden = hc_count * h_dim
    hc_lowrank = int(text_cfg["hc_lowrank"])
    vocab = int(text_cfg["vocab_size"])
    n_exp = int(text_cfg["num_experts"])
    i_moe = int(text_cfg["moe_intermediate_size"])
    i_sh = int(text_cfg["shared_expert_intermediate_size"])
    n_heads = int(text_cfg["num_attention_heads"])
    head_dim = int(text_cfg["head_dim"])
    kv_dim = int(text_cfg["num_key_value_heads"]) * head_dim
    gdn_qkv_dim = (
        2 * int(text_cfg["linear_num_key_heads"]) + int(text_cfg["linear_num_value_heads"])
    ) * int(text_cfg["linear_key_head_dim"])
    gdn_v_dim = int(text_cfg["linear_num_value_heads"]) * int(text_cfg["linear_value_head_dim"])
    gdn_vh = int(text_cfg["linear_num_value_heads"])
    idx_qk_dim = (int(text_cfg["indexer_n_heads"]) + 1) * int(text_cfg["indexer_head_dim"])
    ple_layer = int(text_cfg["ple_layer_ids"][0]) - 1
    ple_heads = int(text_cfg["heads_per_ngram"]) * (int(text_cfg["ngram_size"]) - 1)
    ple_dim = int(text_cfg["ple_embed_dim"]) // ple_heads
    ple_rows_per_head = 64
    ple_total_rows = ple_heads * ple_rows_per_head

    def rand_bf16(shape: tuple[int, ...], std: float = 0.06) -> np.ndarray:
        return round_to_bf16_f32((rng.standard_normal(shape) * std).astype(np.float32))

    def rand_norm_p1(size: int) -> tuple[np.ndarray, np.ndarray]:
        """Return `(stored_w_minus_1, effective_w)` for Qwen4 `RMSNorm(1 + w)` vectors."""
        eff = (1.0 + rng.standard_normal(size) * 0.05).astype(np.float32)
        stored = (eff - np.float32(1.0)).astype(np.float32)
        return stored, (stored + np.float32(1.0)).astype(np.float32)

    tensors: dict[str, tuple[str, tuple[int, ...], bytes]] = {}
    weights: dict[str, Any] = {"layers": []}

    # Global embeddings, lm_head, and final Dynamic HC-4 mixer
    embed_f32 = rand_bf16((vocab, h_dim), std=0.25)
    tensors["model.language_model.embed_tokens.weight"] = tensor_entry(embed_f32, as_bf16=True)
    weights["embed"] = embed_f32.astype(np.float16).astype(np.float64)

    lm_f32 = rand_bf16((vocab, h_dim), std=0.18)
    tensors["lm_head.weight"] = tensor_entry(lm_f32, as_bf16=True)
    weights["lm_head"] = _quant_dequant_linear(lm_f32, use_q8=True)

    fhc_norm_stored, fhc_norm_p1 = rand_norm_p1(hc_hidden)
    fhc_down = rand_bf16((hc_lowrank, hc_hidden), std=0.05)
    fhc_up = rand_bf16((hc_hidden, hc_lowrank), std=0.05)
    fhc_prefix = "model.language_model.hyper_connection_mixer"
    tensors[f"{fhc_prefix}.hc_norm.weight"] = tensor_entry(fhc_norm_stored)
    tensors[f"{fhc_prefix}.input_mix_weight_down.weight"] = tensor_entry(fhc_down, as_bf16=True)
    tensors[f"{fhc_prefix}.input_mix_weight_up.weight"] = tensor_entry(fhc_up, as_bf16=True)
    weights["final_hc_norm"] = fhc_norm_p1.astype(np.float64)
    weights["final_hc_down"] = _quant_dequant_linear(fhc_down, use_q8=use_q8_sensitive)
    weights["final_hc_up"] = _quant_dequant_dhc_up(fhc_up, use_q8=use_q8_sensitive)

    for layer_idx in range(int(text_cfg["num_hidden_layers"])):
        p = f"model.language_model.layers.{layer_idx}"
        lw: dict[str, Any] = {}
        is_gdn = ((layer_idx + 1) % int(text_cfg["full_attention_interval"])) != 0

        # Attention & MLP Dynamic HC-4 mixers
        for kind in ("attn", "mlp"):
            hc_norm_stored, hc_norm_p1 = rand_norm_p1(hc_hidden)
            hc_down = rand_bf16((hc_lowrank, hc_hidden), std=0.05)
            hc_up = rand_bf16((hc_hidden, hc_lowrank), std=0.05)
            hc_inject = (rng.standard_normal((hc_count, hc_hidden)) * 0.04).astype(np.float32)
            hp = f"{p}.{kind}_hyper_connection"
            tensors[f"{hp}.hc_norm.weight"] = tensor_entry(hc_norm_stored)
            tensors[f"{hp}.input_mix_weight_down.weight"] = tensor_entry(hc_down, as_bf16=True)
            tensors[f"{hp}.input_mix_weight_up.weight"] = tensor_entry(hc_up, as_bf16=True)
            tensors[f"{hp}.block_inject_weight.weight"] = tensor_entry(hc_inject)
            lw[f"{kind}_hc_norm"] = hc_norm_p1.astype(np.float64)
            lw[f"{kind}_hc_down"] = _quant_dequant_linear(hc_down, use_q8=use_q8_sensitive)
            lw[f"{kind}_hc_up"] = _quant_dequant_dhc_up(hc_up, use_q8=use_q8_sensitive)
            lw[f"{kind}_hc_inject"] = hc_inject.astype(np.float64)

        # Layer-1 Real PLE module
        if layer_idx == ple_layer:
            ple_key = rand_bf16((hc_hidden, h_dim), std=0.05)
            ple_val = rand_bf16((h_dim, h_dim), std=0.05)
            nk_stored, nk_p1 = rand_norm_p1(hc_hidden)
            nq_stored, nq_p1 = rand_norm_p1(hc_hidden)
            nc_stored, nc_p1 = rand_norm_p1(hc_hidden)
            ple_conv_hf = (rng.standard_normal((hc_hidden, 1, 4)) * 0.12).astype(np.float32)
            ple_mults = np.array(PLE_LAYER_MULTIPLIERS, dtype=np.int64)
            ple_vsizes = np.full(ple_heads, ple_rows_per_head, dtype=np.int64)
            ple_offsets = np.arange(ple_heads, dtype=np.int64) * ple_rows_per_head
            ple_table = rand_bf16((ple_total_rows, ple_dim), std=0.35)

            tensors[f"{p}.ple.key_proj.weight"] = tensor_entry(ple_key, as_bf16=True)
            tensors[f"{p}.ple.value_proj.weight"] = tensor_entry(ple_val, as_bf16=True)
            tensors[f"{p}.ple.norm_key.weight"] = tensor_entry(nk_stored)
            tensors[f"{p}.ple.norm_query.weight"] = tensor_entry(nq_stored)
            tensors[f"{p}.ple.norm_conv.weight"] = tensor_entry(nc_stored)
            tensors[f"{p}.ple.conv1d.weight"] = tensor_entry(ple_conv_hf)
            tensors[f"{p}.ple.ple_embedding.layer_multipliers"] = tensor_entry(ple_mults)
            tensors[f"{p}.ple.ple_embedding.ngram_heads_vocab_sizes"] = tensor_entry(ple_vsizes)
            tensors[f"{p}.ple.ple_embedding.ngram_heads_offsets"] = tensor_entry(ple_offsets)
            tensors[f"{p}.ple.ple_embedding.ngram_embedding.shard_0.weight"] = tensor_entry(
                ple_table, as_bf16=True
            )

            lw["ple"] = {
                "key_proj": _quant_dequant_linear(ple_key, use_q8=use_q8_sensitive),
                "val_proj": _quant_dequant_linear(ple_val, use_q8=use_q8_sensitive),
                "norm_key": nk_p1.astype(np.float64),
                "norm_query": nq_p1.astype(np.float64),
                "norm_conv": nc_p1.astype(np.float64),
                "conv_w": ple_conv_hf[:, 0, :].T.astype(np.float64),
                "multipliers": PLE_LAYER_MULTIPLIERS,
                "vocab_sizes": ple_vsizes,
                "offsets": ple_offsets,
                "table": ple_table.astype(np.float64),
            }

        if is_gdn:
            gqkv = rand_bf16((gdn_qkv_dim, h_dim))
            gz = rand_bf16((gdn_v_dim, h_dim))
            ga = rand_bf16((gdn_vh, h_dim), std=0.05)
            gb = rand_bf16((gdn_vh, h_dim), std=0.05)
            gconv_hf = (rng.standard_normal((gdn_qkv_dim, 1, 4)) * 0.12).astype(np.float32)
            galog = rng.uniform(-1.5, -0.3, size=gdn_vh).astype(np.float32)
            gdt = rng.uniform(-0.2, 0.2, size=gdn_vh).astype(np.float32)
            # `linear_attn.norm.weight` is unshifted in Qwen4 (no +1.0 offset).
            gnorm = (1.0 + rng.standard_normal(int(text_cfg["linear_key_head_dim"])) * 0.05).astype(
                np.float32
            )
            gout = rand_bf16((h_dim, gdn_v_dim))

            tensors[f"{p}.linear_attn.in_proj_qkv.weight"] = tensor_entry(gqkv, as_bf16=True)
            tensors[f"{p}.linear_attn.in_proj_z.weight"] = tensor_entry(gz, as_bf16=True)
            tensors[f"{p}.linear_attn.in_proj_a.weight"] = tensor_entry(ga, as_bf16=True)
            tensors[f"{p}.linear_attn.in_proj_b.weight"] = tensor_entry(gb, as_bf16=True)
            tensors[f"{p}.linear_attn.conv1d.weight"] = tensor_entry(gconv_hf)
            tensors[f"{p}.linear_attn.A_log"] = tensor_entry(galog)
            tensors[f"{p}.linear_attn.dt_bias"] = tensor_entry(gdt)
            tensors[f"{p}.linear_attn.norm.weight"] = tensor_entry(gnorm)
            tensors[f"{p}.linear_attn.out_proj.weight"] = tensor_entry(gout, as_bf16=True)

            lw["gdn_qkv"] = _quant_dequant_linear(gqkv, use_q8=False)
            lw["gdn_z"] = _quant_dequant_linear(gz, use_q8=False)
            lw["gdn_a"] = ga.astype(np.float16).astype(np.float64)
            lw["gdn_b"] = gb.astype(np.float16).astype(np.float64)
            lw["gdn_conv_w"] = gconv_hf[:, 0, :].T.astype(np.float64)
            lw["gdn_a_log"] = galog.astype(np.float64)
            lw["gdn_dt_bias"] = gdt.astype(np.float64)
            lw["gdn_norm_w"] = gnorm.astype(np.float64)
            lw["gdn_out"] = _quant_dequant_linear(gout, use_q8=False)
        else:
            q_w = rand_bf16((n_heads * head_dim, h_dim))
            ag_w = rand_bf16((n_heads * head_dim, h_dim))
            k_w = rand_bf16((kv_dim, h_dim))
            v_w = rand_bf16((kv_dim, h_dim))
            # Qwen4 stores `self_attn.q_proj` interleaved per head: [Q_h(head_dim), Gate_h(head_dim)].
            q_proj_hf = np.stack(
                [q_w.reshape(n_heads, head_dim, h_dim), ag_w.reshape(n_heads, head_dim, h_dim)],
                axis=1,
            ).reshape(2 * n_heads * head_dim, h_dim)
            qn_stored, qn_p1 = rand_norm_p1(head_dim)
            kn_stored, kn_p1 = rand_norm_p1(head_dim)
            o_w = rand_bf16((h_dim, n_heads * head_dim))
            iqk_w = rand_bf16((idx_qk_dim, h_dim))
            iqn_stored = np.zeros(int(text_cfg["indexer_head_dim"]), dtype=np.float32)
            ikn_stored = np.zeros(int(text_cfg["indexer_head_dim"]), dtype=np.float32)

            tensors[f"{p}.self_attn.q_proj.weight"] = tensor_entry(q_proj_hf, as_bf16=True)
            tensors[f"{p}.self_attn.k_proj.weight"] = tensor_entry(k_w, as_bf16=True)
            tensors[f"{p}.self_attn.v_proj.weight"] = tensor_entry(v_w, as_bf16=True)
            tensors[f"{p}.self_attn.q_norm.weight"] = tensor_entry(qn_stored)
            tensors[f"{p}.self_attn.k_norm.weight"] = tensor_entry(kn_stored)
            tensors[f"{p}.self_attn.o_proj.weight"] = tensor_entry(o_w, as_bf16=True)
            tensors[f"{p}.self_attn.indexer.index_qk_proj.weight"] = tensor_entry(
                iqk_w, as_bf16=True
            )
            tensors[f"{p}.self_attn.indexer.q_layernorm.weight"] = tensor_entry(iqn_stored)
            tensors[f"{p}.self_attn.indexer.k_layernorm.weight"] = tensor_entry(ikn_stored)

            qkv_cat = np.concatenate([q_w, k_w, v_w], axis=0)
            lw["qkv"] = _quant_dequant_linear(qkv_cat, use_q8=False)
            lw["q_norm"] = qn_p1.astype(np.float64)
            lw["k_norm"] = kn_p1.astype(np.float64)
            lw["attn_gate"] = _quant_dequant_linear(ag_w, use_q8=False)
            lw["o_proj"] = _quant_dequant_linear(o_w, use_q8=False)

        # Shared expert & router
        sh_g = rand_bf16((i_sh, h_dim))
        sh_u = rand_bf16((i_sh, h_dim))
        sh_dn = rand_bf16((h_dim, i_sh))
        sh_gate = rand_bf16((1, h_dim), std=0.08)
        router = rand_bf16((n_exp, h_dim), std=0.20)

        tensors[f"{p}.mlp.shared_expert.gate_proj.weight"] = tensor_entry(sh_g, as_bf16=True)
        tensors[f"{p}.mlp.shared_expert.up_proj.weight"] = tensor_entry(sh_u, as_bf16=True)
        tensors[f"{p}.mlp.shared_expert.down_proj.weight"] = tensor_entry(sh_dn, as_bf16=True)
        tensors[f"{p}.mlp.shared_expert_gate.weight"] = tensor_entry(sh_gate, as_bf16=True)
        tensors[f"{p}.mlp.gate.weight"] = tensor_entry(router, as_bf16=True)

        lw["shared_gate"] = _quant_dequant_linear(sh_g, use_q8=False)
        lw["shared_up"] = _quant_dequant_linear(sh_u, use_q8=False)
        lw["shared_down"] = _quant_dequant_linear(sh_dn, use_q8=False)
        lw["shared_expert_gate"] = sh_gate.reshape(-1).astype(np.float64)
        lw["router_w"] = router.astype(np.float16).astype(np.float64)

        # Routed MoE experts
        exp_gates: list[np.ndarray] = []
        exp_ups: list[np.ndarray] = []
        exp_downs: list[np.ndarray] = []
        if is_autoround:
            gu_quant = (
                quantize_autoround_w3_g64
                if moe_quant == "w3_gu_w4_dn"
                else quantize_autoround_w4_g128
            )
            for eid in range(n_exp):
                eg = rand_bf16((i_moe, h_dim))
                eu = rand_bf16((i_moe, h_dim))
                ed = rand_bf16((h_dim, i_moe))
                g_qw, g_qz, g_sc, g_dq = gu_quant(eg)
                u_qw, u_qz, u_sc, u_dq = gu_quant(eu)
                d_qw, d_qz, d_sc, d_dq = quantize_autoround_w4_g128(ed)

                ep = f"{p}.mlp.experts.{eid}"
                for proj_name, (qw, qz, sc) in (
                    ("gate_proj", (g_qw, g_qz, g_sc)),
                    ("up_proj", (u_qw, u_qz, u_sc)),
                    ("down_proj", (d_qw, d_qz, d_sc)),
                ):
                    tensors[f"{ep}.{proj_name}.qweight"] = tensor_entry(qw)
                    tensors[f"{ep}.{proj_name}.qzeros"] = tensor_entry(qz)
                    tensors[f"{ep}.{proj_name}.scales"] = tensor_entry(sc)

                exp_gates.append(g_dq.astype(np.float64))
                exp_ups.append(u_dq.astype(np.float64))
                exp_downs.append(d_dq.astype(np.float64))
        else:
            fused_gu = np.empty((n_exp, 2 * i_moe, h_dim), dtype=np.float32)
            fused_dn = np.empty((n_exp, h_dim, i_moe), dtype=np.float32)
            for eid in range(n_exp):
                eg = rand_bf16((i_moe, h_dim))
                eu = rand_bf16((i_moe, h_dim))
                ed = rand_bf16((h_dim, i_moe))
                fused_gu[eid, :i_moe, :] = eg
                fused_gu[eid, i_moe:, :] = eu
                fused_dn[eid] = ed
                exp_gates.append(_quant_dequant_linear(eg, use_q8=False))
                exp_ups.append(_quant_dequant_linear(eu, use_q8=False))
                exp_downs.append(_quant_dequant_linear(ed, use_q8=False))
            tensors[f"{p}.mlp.experts.gate_up_proj"] = tensor_entry(fused_gu, as_bf16=True)
            tensors[f"{p}.mlp.experts.down_proj"] = tensor_entry(fused_dn, as_bf16=True)

        lw["exp_gate"] = exp_gates
        lw["exp_up"] = exp_ups
        lw["exp_down"] = exp_downs
        weights["layers"].append(lw)

    out_dir.mkdir(parents=True, exist_ok=True)
    hf_config = _build_hf_config(text_cfg, moe_quant)
    (out_dir / "config.json").write_text(json.dumps(hf_config, indent=2) + "\n", encoding="utf-8")
    write_safetensors(
        out_dir / "model.safetensors",
        tensors,
        metadata={"format": "pt", "generator": "xedeek-synthetic-flash-next"},
    )

    golden = run_fp64_golden(text_cfg, weights, list(DEFAULT_PROMPT_IDS), gen_steps=gen_steps)
    out_golden.parent.mkdir(parents=True, exist_ok=True)
    out_golden.write_text(json.dumps(golden, indent=2) + "\n", encoding="utf-8")
    return golden


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Synthetic Qwen4 / Flash-Next HF Safetensors + FP64 golden trace generator"
    )
    ap.add_argument(
        "--synthetic-flash-next",
        action="store_true",
        help="Generate synthetic HF Safetensors directory + FP64 golden JSON",
    )
    ap.add_argument(
        "--out-dir",
        "--out",
        dest="out_dir",
        type=Path,
        help="Output HuggingFace model directory (writes config.json + model.safetensors)",
    )
    ap.add_argument("--golden-out", type=Path, help="Output FP64 golden JSON path")
    ap.add_argument("--seed", type=int, default=2026, help="PRNG seed")
    ap.add_argument("--gen-steps", type=int, default=8, help="Greedy decode steps")
    ap.add_argument(
        "--moe-quant",
        choices=MOE_QUANT_CHOICES,
        default="w4a16_g128",
        help="Routed MoE expert format in model.safetensors",
    )
    ap.add_argument("--self-test", action="store_true", help="Run built-in synthetic self-test")
    args = ap.parse_args(argv)

    if args.self_test:
        with tempfile.TemporaryDirectory(prefix="xedeek_synth_flash_") as td:
            tdp = Path(td)
            g = generate_synthetic_flash_next(
                tdp / "synth_hf", tdp / "golden.json", moe_quant=args.moe_quant
            )
            assert len(g["generated_ids"]) == args.gen_steps
            print(f"synthetic_flash_next self-test PASS: gen={g['generated_ids']}")
        return 0

    if not args.synthetic_flash_next:
        ap.error("Specify --synthetic-flash-next or --self-test")
    if args.out_dir is None or args.golden_out is None:
        ap.error("--synthetic-flash-next requires --out-dir and --golden-out")

    golden = generate_synthetic_flash_next(
        args.out_dir,
        args.golden_out,
        seed=args.seed,
        gen_steps=args.gen_steps,
        moe_quant=args.moe_quant,
    )
    print(
        f"Generated synthetic Flash-Next HF dir -> {args.out_dir} (gen={golden['generated_ids']})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
