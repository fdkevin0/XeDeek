#!/usr/bin/env python3
"""Exact FP32/FP64 reference implementation of the quantized Qwen3 forward pass.

Evaluates the exact W4A16_G128 + Q8_0 dequantized weights with QK-Norm,
Neox-style RoPE, GQA attention, SwiGLU MLP, and greedy decoding so Rust/ESIMD
engines can verify layer-by-layer and end-to-end token-exact correctness.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

if __package__:
    from ._hf_synth import TILE_N, unpack_q8_g128, unpack_w4a16_g128
else:
    from _hf_synth import TILE_N, unpack_q8_g128, unpack_w4a16_g128


def rms_norm(x: np.ndarray, weight: np.ndarray, eps: float) -> np.ndarray:
    x64 = x.astype(np.float64)
    inv = 1.0 / np.sqrt(np.mean(x64 * x64, axis=-1, keepdims=True) + eps)
    return (x64 * inv * weight.astype(np.float64)).astype(np.float32)


def apply_rope_neox(x: np.ndarray, pos: int, theta: float) -> np.ndarray:
    """Neox-style half-split RoPE on shape [n_heads, head_dim]."""
    d = x.shape[-1]
    half = d // 2
    idx = np.arange(half, dtype=np.float64)
    freqs = 1.0 / (theta ** (2.0 * idx / d))
    angles = pos * freqs
    c = np.cos(angles)
    s = np.sin(angles)
    x0 = x[..., :half].astype(np.float64)
    x1 = x[..., half:].astype(np.float64)
    out0 = x0 * c - x1 * s
    out1 = x1 * c + x0 * s
    return np.concatenate([out0, out1], axis=-1).astype(np.float32)


def silu(x: np.ndarray) -> np.ndarray:
    x64 = x.astype(np.float64)
    return (x64 / (1.0 + np.exp(-x64))).astype(np.float32)


def run_quantized_reference(
    cfg: dict[str, Any],
    embed_f16: np.ndarray,
    final_norm: np.ndarray,
    lm_qw: np.ndarray,
    lm_sc: np.ndarray,
    layer_weights: list[dict[str, Any]],
    prompt_ids: list[int],
    decode_steps: int,
    capture_aux_layers: list[int] | None = None,
) -> dict[str, Any]:
    layers = cfg["num_hidden_layers"]
    hidden = cfg["hidden_size"]
    inter = cfg["intermediate_size"]
    n_heads = cfg["num_attention_heads"]
    n_kv = cfg["num_key_value_heads"]
    head_dim = cfg["head_dim"]
    q_dim = n_heads * head_dim
    kv_dim = n_kv * head_dim
    gqa = n_heads // n_kv
    eps = cfg["rms_norm_eps"]
    theta = cfg["rope_theta"]
    vocab = cfg["active_lm_head_vocab"]

    w_lm = unpack_q8_g128(lm_qw, lm_sc, vocab, hidden)
    dequant_layers = []
    for lw in layer_weights:
        wqkv = unpack_w4a16_g128(lw["qkv_qw"], lw["qkv_sc"], *lw["qkv_shape"])
        wo = unpack_w4a16_g128(lw["o_qw"], lw["o_sc"], *lw["o_shape"])
        wgu = unpack_w4a16_g128(lw["gu_qw"], lw["gu_sc"], *lw["gu_shape"])
        nt = inter // TILE_N
        wgu_tiles = wgu.reshape(nt, 2, TILE_N, hidden)
        wgate = wgu_tiles[:, 0].reshape(inter, hidden)
        wup = wgu_tiles[:, 1].reshape(inter, hidden)
        wdown = unpack_w4a16_g128(lw["d_qw"], lw["d_sc"], *lw["d_shape"])
        dequant_layers.append(
            dict(
                attn_norm=lw["attn_norm"],
                wqkv=wqkv,
                q_norm=lw["q_norm"],
                k_norm=lw["k_norm"],
                wo=wo,
                mlp_norm=lw["mlp_norm"],
                wgate=wgate,
                wup=wup,
                wdown=wdown,
            )
        )

    k_cache: list[list[np.ndarray]] = [[] for _ in range(layers)]
    v_cache: list[list[np.ndarray]] = [[] for _ in range(layers)]
    aux_slots = {lid: i for i, lid in enumerate(capture_aux_layers or [])}
    captured_prompt_aux: list[np.ndarray] = []

    def step_token(token_id: int, pos: int, record_aux: bool = False) -> np.ndarray:
        x = embed_f16[token_id].astype(np.float32)
        aux_buf: list[np.ndarray | None] = [None] * len(aux_slots)
        for layer_idx in range(layers):
            if record_aux and layer_idx in aux_slots:
                aux_buf[aux_slots[layer_idx]] = x.copy()
            lw = dequant_layers[layer_idx]
            h = rms_norm(x, lw["attn_norm"], eps)
            qkv = lw["wqkv"] @ h
            q = qkv[:q_dim].reshape(n_heads, head_dim)
            k = qkv[q_dim : q_dim + kv_dim].reshape(n_kv, head_dim)
            v = qkv[q_dim + kv_dim :].reshape(n_kv, head_dim)

            q = apply_rope_neox(rms_norm(q, lw["q_norm"], eps), pos, theta)
            k = apply_rope_neox(rms_norm(k, lw["k_norm"], eps), pos, theta)
            k_cache[layer_idx].append(k)
            v_cache[layer_idx].append(v)

            ks = np.stack(k_cache[layer_idx], axis=0)
            vs = np.stack(v_cache[layer_idx], axis=0)
            attn_out = np.zeros((n_heads, head_dim), dtype=np.float32)
            scale = 1.0 / math.sqrt(head_dim)
            for head in range(n_heads):
                kvh = head // gqa
                scores = (ks[:, kvh, :] @ q[head]) * scale
                scores = scores - np.max(scores)
                probs = np.exp(scores)
                probs = probs / np.sum(probs)
                attn_out[head] = probs @ vs[:, kvh, :]

            x = x + lw["wo"] @ attn_out.reshape(q_dim)
            h2 = rms_norm(x, lw["mlp_norm"], eps)
            mlp_mid = silu(lw["wgate"] @ h2) * (lw["wup"] @ h2)
            x = x + lw["wdown"] @ mlp_mid

        if record_aux and aux_slots:
            captured_prompt_aux.append(
                np.concatenate([b for b in aux_buf if b is not None], axis=0)
            )
        x_final = rms_norm(x, final_norm, eps)
        return (w_lm @ x_final).astype(np.float32)

    last_logits = None
    for pos, tid in enumerate(prompt_ids):
        last_logits = step_token(tid, pos, record_aux=bool(aux_slots))

    assert last_logits is not None
    prefill_last_logits = last_logits.copy()
    generated: list[int] = []
    cur_pos = len(prompt_ids)
    next_tok = int(np.argmax(last_logits))
    generated.append(next_tok)

    for _ in range(decode_steps - 1):
        logits = step_token(next_tok, cur_pos)
        cur_pos += 1
        next_tok = int(np.argmax(logits))
        generated.append(next_tok)

    out: dict[str, Any] = {
        "prompt_ids": prompt_ids,
        "generated_ids": generated,
        "prefill_last_logits_head16": [float(v) for v in prefill_last_logits[:16]],
        "prefill_top1_id": int(np.argmax(prefill_last_logits)),
        "prefill_top1_val": float(np.max(prefill_last_logits)),
    }
    if aux_slots:
        out["prompt_aux_hidden"] = np.stack(captured_prompt_aux, axis=0)
    return out
