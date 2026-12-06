#!/usr/bin/env python3
"""Self-contained FP64 golden reference for Inkling-2-Mini looped MoE inference.

Implements the exact mathematical specification of Inkling-2-Mini:
  - Looped transformer schedule: Prelude (1x) -> Loop Core (3x shared weights,
    distinct per-visit KV cache & 16-slot sconv ring) -> Coda (1x)
  - 4-tap short convolution (sconv4) static + dynamic ([32, hidden] proj) ring
  - Hybrid global / local sliding-window attention with QK-norm, QK-clip (22.627),
    learned relative position bias (rel_clip=8.0), learned attention sinks,
    log-scale floor (8192), and attention output gate
  - Top-k routed MoE with softcapped SwiGLU (gate_cap=4.0, up_cap=25.0)
  - AttnRes block-boundary depth-attention weighted sum + RMSNorm
  - Low-rank (rank=64) forget/gain cross-pass controller on loop passes 1..2
  - Final RMSNorm + lm_head + logit softcap (cap=30.0)
"""

from __future__ import annotations

import argparse
import math
from typing import Any

import numpy as np

if __package__:
    from ._hf_synth import TILE_N, unpack_q8_g128, unpack_w4a16_g128
else:
    from _hf_synth import TILE_N, unpack_q8_g128, unpack_w4a16_g128

SCONV_TAPS = 4
SCONV_RING_SLOTS = 16
SCONV_DYN_GROUPS = 8


def softcap_fp64(x: np.ndarray, cap: float) -> np.ndarray:
    x64 = np.asarray(x, dtype=np.float64)
    return cap * np.tanh(x64 / cap)


def sigmoid_fp64(x: np.ndarray) -> np.ndarray:
    x64 = np.clip(np.asarray(x, dtype=np.float64), -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-x64))


def silu_fp64(x: np.ndarray) -> np.ndarray:
    x64 = np.asarray(x, dtype=np.float64)
    return x64 * sigmoid_fp64(x64)


def rms_norm_fp64(x: np.ndarray, weight: np.ndarray | None, eps: float) -> np.ndarray:
    x64 = np.asarray(x, dtype=np.float64)
    inv_rms = 1.0 / np.sqrt(np.mean(x64 * x64, axis=-1, keepdims=True) + eps)
    y = x64 * inv_rms
    if weight is not None:
        y = y * np.asarray(weight, dtype=np.float64)
    return y


def sconv4_ring_update_fp64(
    x: np.ndarray,
    ring: np.ndarray,
    ring_pos: int,
    w_static: np.ndarray,
    dyn_proj: np.ndarray | None = None,
    bias: np.ndarray | None = None,
) -> np.ndarray:
    """Single-token FP64 reference matching Inkling 4-tap short convolution."""
    x64 = np.asarray(x, dtype=np.float64)
    hidden = x64.shape[-1]
    cur_slot = ring_pos & (SCONV_RING_SLOTS - 1)
    ring[cur_slot] = x64

    u = None
    if dyn_proj is not None:
        u = np.asarray(dyn_proj, dtype=np.float64) @ x64  # [32]

    y = (
        np.zeros(hidden, dtype=np.float64)
        if bias is None
        else np.asarray(bias, dtype=np.float64).copy()
    )
    group_idx = (np.arange(hidden) * SCONV_DYN_GROUPS) // hidden
    for t in range(SCONV_TAPS):
        slot = (ring_pos - t) & (SCONV_RING_SLOTS - 1)
        wt = np.asarray(w_static[t], dtype=np.float64)
        if u is not None:
            wt = wt + u[t * SCONV_DYN_GROUPS + group_idx]
        y += wt * ring[slot]
    return y


def attnres_depth_mix_fp64(
    block_states: list[np.ndarray],
    q_depth: np.ndarray,
    key_norm_w: np.ndarray | None,
    out_norm_w: np.ndarray | None,
    eps: float,
    score_scale: float = 1.0,
) -> tuple[np.ndarray, np.ndarray]:
    """FP64 reference for Inkling AttnRes depth-attention residual mixing."""
    q64 = np.asarray(q_depth, dtype=np.float64)
    logits = np.empty(len(block_states), dtype=np.float64)
    for b, state in enumerate(block_states):
        k = rms_norm_fp64(state, key_norm_w, eps)
        logits[b] = float(np.dot(q64, k)) * score_scale
    logits -= np.max(logits)
    exps = np.exp(logits)
    alpha = exps / np.sum(exps)

    mixed = np.zeros_like(block_states[0], dtype=np.float64)
    for b, state in enumerate(block_states):
        mixed += alpha[b] * np.asarray(state, dtype=np.float64)
    out = rms_norm_fp64(mixed, out_norm_w, eps) if out_norm_w is not None else mixed.copy()
    return out, mixed


def cross_pass_controller_fp64(
    h_curr: np.ndarray,
    h_prev: np.ndarray,
    w_down: np.ndarray,
    w_up_forget: np.ndarray,
    w_up_gain: np.ndarray,
    bias_forget: np.ndarray | None = None,
    bias_gain: np.ndarray | None = None,
    use_silu_bottleneck: bool = True,
) -> np.ndarray:
    """FP64 reference for Inkling cross-pass forget/gain loop controller."""
    hc = np.asarray(h_curr, dtype=np.float64)
    hp = np.asarray(h_prev, dtype=np.float64)
    z = np.asarray(w_down, dtype=np.float64) @ hc
    if use_silu_bottleneck:
        z = silu_fp64(z)
    f_pre = z @ np.asarray(w_up_forget, dtype=np.float64)
    g_pre = z @ np.asarray(w_up_gain, dtype=np.float64)
    if bias_forget is not None:
        f_pre = f_pre + np.asarray(bias_forget, dtype=np.float64)
    if bias_gain is not None:
        g_pre = g_pre + np.asarray(bias_gain, dtype=np.float64)
    return sigmoid_fp64(f_pre) * hp + sigmoid_fp64(g_pre) * hc


def build_visit_schedule(
    num_prelude: int, num_loop_core: int, loop_repeats: int, num_coda: int
) -> list[tuple[int, int]]:
    """Return list of `(physical_layer_idx, loop_pass_idx)` for each logical visit."""
    schedule: list[tuple[int, int]] = []
    for layer_idx in range(num_prelude):
        schedule.append((layer_idx, 0))
    for p in range(loop_repeats):
        for layer_idx in range(num_prelude, num_prelude + num_loop_core):
            schedule.append((layer_idx, p))
    for layer_idx in range(num_prelude + num_loop_core, num_prelude + num_loop_core + num_coda):
        schedule.append((layer_idx, 0))
    return schedule


def _deinterleave_tiled_gu(
    wgu: np.ndarray, inter: int, hidden: int
) -> tuple[np.ndarray, np.ndarray]:
    nt = inter // TILE_N
    tiles = wgu.reshape(nt, 2, TILE_N, hidden)
    return tiles[:, 0].reshape(inter, hidden), tiles[:, 1].reshape(inter, hidden)


def run_inkling2_reference(
    cfg: dict[str, Any],
    embed_f16: np.ndarray,
    final_norm: np.ndarray,
    lm_qw: np.ndarray,
    lm_sc: np.ndarray,
    lm_head_quant: str,
    layer_weights: list[dict[str, Any]],
    prompt_ids: list[int],
    decode_steps: int = 6,
) -> dict[str, Any]:
    """Run an exact FP64 prefill + greedy decode trace of Inkling-2-Mini."""
    hidden = int(cfg["hidden_size"])
    moe_inter = int(cfg["moe_intermediate_size"])
    n_heads = int(cfg["num_attention_heads"])
    n_kv = int(cfg["num_key_value_heads"])
    head_dim = int(cfg["head_dim"])
    q_dim = n_heads * head_dim
    kv_dim = n_kv * head_dim
    gqa = n_heads // n_kv
    eps = float(cfg["rms_norm_eps"])
    vocab = int(cfg["active_lm_head_vocab"])
    num_experts = int(cfg["num_experts"])
    top_k = int(cfg["num_experts_per_tok"])
    num_prelude = int(cfg["num_prelude_layers"])
    num_loop_core = int(cfg["num_loop_core_layers"])
    loop_repeats = int(cfg["loop_repeats"])
    num_coda = int(cfg["num_coda_layers"])
    global_layers = {int(x) for x in cfg["global_layer_ids"]}
    local_window = int(cfg.get("local_window", 1024))
    qk_clip = float(cfg.get("qk_clip", 22.627))
    rel_clip = float(cfg.get("rel_clip", 8.0))
    log_scale_floor = float(cfg.get("log_scale_floor", 8192.0))
    gate_cap = float(cfg.get("gate_cap", 4.0))
    up_cap = float(cfg.get("up_cap", 25.0))
    logit_softcap = float(cfg.get("logit_softcap", 30.0))
    attnres_block_size = int(cfg.get("attnres_block_size", 2))

    schedule = build_visit_schedule(num_prelude, num_loop_core, loop_repeats, num_coda)
    num_visits = len(schedule)

    if lm_head_quant == "q8_0":
        w_lm = unpack_q8_g128(lm_qw, lm_sc, vocab, hidden).astype(np.float64)
    else:
        w_lm = unpack_w4a16_g128(lm_qw, lm_sc, vocab, hidden).astype(np.float64)

    dequant_layers: list[dict[str, Any]] = []
    for lw in layer_weights:
        wqkv = unpack_w4a16_g128(lw["qkv_qw"], lw["qkv_sc"], *lw["qkv_shape"]).astype(np.float64)
        wo = unpack_w4a16_g128(lw["o_qw"], lw["o_sc"], *lw["o_shape"]).astype(np.float64)
        wo_gate = unpack_w4a16_g128(lw["o_gate_qw"], lw["o_gate_sc"], *lw["o_gate_shape"]).astype(
            np.float64
        )

        experts = []
        for e in range(num_experts):
            ew = lw["experts"][e]
            wgu = unpack_w4a16_g128(ew["gu_qw"], ew["gu_sc"], *ew["gu_shape"]).astype(np.float64)
            wgate, wup = _deinterleave_tiled_gu(wgu, moe_inter, hidden)
            wdown = unpack_w4a16_g128(ew["d_qw"], ew["d_sc"], *ew["d_shape"]).astype(np.float64)
            experts.append(dict(wgate=wgate, wup=wup, wdown=wdown))

        entry: dict[str, Any] = dict(
            attn_norm=lw["attn_norm"].astype(np.float64),
            sconv_w_static=lw["sconv_w_static"].astype(np.float64),
            sconv_dyn_proj=lw["sconv_dyn_proj"].astype(np.float64),
            sconv_bias=lw["sconv_bias"].astype(np.float64),
            wqkv=wqkv,
            q_norm=lw["q_norm"].astype(np.float64),
            k_norm=lw["k_norm"].astype(np.float64),
            rel_bias=lw["rel_bias"].astype(np.float64),
            attn_sinks=lw["attn_sinks"].astype(np.float64),
            wo_gate=wo_gate,
            wo=wo,
            mlp_norm=lw["mlp_norm"].astype(np.float64),
            router_w=lw["router_w"].astype(np.float64),
            experts=experts,
            attnres_q=lw["attnres_q"].astype(np.float64),
            attnres_key_norm=lw["attnres_key_norm"].astype(np.float64),
        )
        if "ctrl_w_down" in lw:
            entry["ctrl_w_down"] = lw["ctrl_w_down"].astype(np.float64)
            entry["ctrl_w_up_forget"] = lw["ctrl_w_up_forget"].astype(np.float64)
            entry["ctrl_w_up_gain"] = lw["ctrl_w_up_gain"].astype(np.float64)
            entry["ctrl_b_forget"] = lw["ctrl_b_forget"].astype(np.float64)
            entry["ctrl_b_gain"] = lw["ctrl_b_gain"].astype(np.float64)
        dequant_layers.append(entry)

    k_cache: list[list[np.ndarray]] = [[] for _ in range(num_visits)]
    v_cache: list[list[np.ndarray]] = [[] for _ in range(num_visits)]
    sconv_rings: list[np.ndarray] = [
        np.zeros((SCONV_RING_SLOTS, hidden), dtype=np.float64) for _ in range(num_visits)
    ]

    def step_token(token_id: int, pos: int) -> np.ndarray:
        x = embed_f16[token_id].astype(np.float64)
        block_states: list[np.ndarray] = [x.copy()]
        prev_pass_states: dict[int, np.ndarray] = {}

        for visit_idx, (phys_l, pass_idx) in enumerate(schedule):
            lw = dequant_layers[phys_l]

            if pass_idx > 0 and phys_l in prev_pass_states and "ctrl_w_down" in lw:
                x = cross_pass_controller_fp64(
                    h_curr=x,
                    h_prev=prev_pass_states[phys_l],
                    w_down=lw["ctrl_w_down"],
                    w_up_forget=lw["ctrl_w_up_forget"],
                    w_up_gain=lw["ctrl_w_up_gain"],
                    bias_forget=lw["ctrl_b_forget"],
                    bias_gain=lw["ctrl_b_gain"],
                    use_silu_bottleneck=True,
                )
            prev_pass_states[phys_l] = x.copy()

            if visit_idx > 0 and (visit_idx % attnres_block_size) == 0:
                h_attn, x = attnres_depth_mix_fp64(
                    block_states=[*block_states, x],
                    q_depth=lw["attnres_q"],
                    key_norm_w=lw["attnres_key_norm"],
                    out_norm_w=lw["attn_norm"],
                    eps=eps,
                    score_scale=1.0 / math.sqrt(hidden),
                )
            else:
                h_attn = rms_norm_fp64(x, lw["attn_norm"], eps)

            h_conv = sconv4_ring_update_fp64(
                x=h_attn,
                ring=sconv_rings[visit_idx],
                ring_pos=pos,
                w_static=lw["sconv_w_static"],
                dyn_proj=lw["sconv_dyn_proj"],
                bias=lw["sconv_bias"],
            )

            qkv = lw["wqkv"] @ h_conv
            q = rms_norm_fp64(qkv[:q_dim].reshape(n_heads, head_dim), lw["q_norm"], eps)
            k = rms_norm_fp64(
                qkv[q_dim : q_dim + kv_dim].reshape(n_kv, head_dim), lw["k_norm"], eps
            )
            v = qkv[q_dim + kv_dim :].reshape(n_kv, head_dim)
            q = np.clip(q, -qk_clip, qk_clip)
            k = np.clip(k, -qk_clip, qk_clip)

            k_cache[visit_idx].append(k)
            v_cache[visit_idx].append(v)

            is_global = phys_l in global_layers
            ks_all = k_cache[visit_idx]
            vs_all = v_cache[visit_idx]
            start_t = 0 if is_global else max(0, len(ks_all) - local_window)
            ks = np.stack(ks_all[start_t:], axis=0)
            vs = np.stack(vs_all[start_t:], axis=0)
            win_len = ks.shape[0]

            inv_sqrt_d = 1.0 / math.sqrt(head_dim)
            if is_global and win_len > 1:
                log_mult = max(1.0, math.log(float(win_len)) / math.log(log_scale_floor))
            else:
                log_mult = 1.0
            attn_scale = inv_sqrt_d * log_mult

            dists = np.arange(win_len - 1, -1, -1, dtype=np.int64)
            max_bucket = lw["rel_bias"].shape[1] - 1
            buckets = np.minimum(dists, max_bucket)
            rel_b = np.clip(lw["rel_bias"][:, buckets], -rel_clip, rel_clip)

            attn_out = np.zeros((n_heads, head_dim), dtype=np.float64)
            for head in range(n_heads):
                kvh = head // gqa
                scores = (ks[:, kvh, :] @ q[head]) * attn_scale + rel_b[head]
                sink_logit = float(lw["attn_sinks"][head])
                all_scores = np.append(scores, sink_logit)
                all_scores -= np.max(all_scores)
                probs = np.exp(all_scores)
                probs /= np.sum(probs)
                attn_out[head] = probs[:-1] @ vs[:, kvh, :]

            o_gate = sigmoid_fp64(lw["wo_gate"] @ h_conv)
            x = x + lw["wo"] @ (attn_out.reshape(q_dim) * o_gate)

            h_mlp = rms_norm_fp64(x, lw["mlp_norm"], eps)
            router_logits = lw["router_w"] @ h_mlp
            top_idx = np.argsort(-router_logits, kind="stable")[:top_k]
            top_scores = router_logits[top_idx]
            top_scores -= np.max(top_scores)
            top_w = np.exp(top_scores)
            top_w /= np.sum(top_w)

            moe_out = np.zeros(hidden, dtype=np.float64)
            for rank_i, exp_id in enumerate(top_idx):
                ew = lw["experts"][int(exp_id)]
                gate = softcap_fp64(ew["wgate"] @ h_mlp, gate_cap)
                up = softcap_fp64(ew["wup"] @ h_mlp, up_cap)
                mid = silu_fp64(gate) * up
                moe_out += float(top_w[rank_i]) * (ew["wdown"] @ mid)
            x = x + moe_out

            if ((visit_idx + 1) % attnres_block_size) == 0:
                block_states.append(x.copy())

        x_final = rms_norm_fp64(x, final_norm, eps)
        raw_logits = w_lm @ x_final
        return softcap_fp64(raw_logits, logit_softcap)

    last_logits: np.ndarray | None = None
    for pos, tid in enumerate(prompt_ids):
        last_logits = step_token(tid, pos)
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

    return {
        "arch": "inkling2_loop",
        "num_physical_layers": len(layer_weights),
        "num_logical_visits": num_visits,
        "schedule": [[layer_idx, pass_idx] for layer_idx, pass_idx in schedule],
        "prompt_ids": list(prompt_ids),
        "generated_ids": generated,
        "prefill_last_logits_head16": [float(v) for v in prefill_last_logits[:16]],
        "prefill_top1_id": int(np.argmax(prefill_last_logits)),
        "prefill_top1_val": float(np.max(prefill_last_logits)),
        "prefill_max_abs_logit": float(np.max(np.abs(prefill_last_logits))),
    }


def _run_self_test() -> None:
    rng = np.random.default_rng(2026)
    schedule = build_visit_schedule(num_prelude=2, num_loop_core=2, loop_repeats=3, num_coda=2)
    assert len(schedule) == 10

    ring = np.zeros((SCONV_RING_SLOTS, 16), dtype=np.float64)
    w_static = np.ones((SCONV_TAPS, 16), dtype=np.float64) * 0.25
    out = sconv4_ring_update_fp64(np.ones(16), ring, ring_pos=17, w_static=w_static)
    assert np.allclose(out, 0.25, atol=1e-12)

    capped = softcap_fp64(np.array([1000.0, -1000.0]), cap=30.0)
    assert np.allclose(capped, [30.0, -30.0], atol=1e-12)

    states = [rng.standard_normal(16), rng.standard_normal(16)]
    out_ar, mixed = attnres_depth_mix_fp64(
        states, np.ones(16), np.ones(16), np.ones(16), eps=1e-6, score_scale=0.25
    )
    assert out_ar.shape == (16,)
    assert mixed.shape == (16,)
    print("inkling_ref self-test PASS")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Inkling-2-Mini FP64 golden reference")
    parser.add_argument("--self-test", action="store_true", help="Run built-in FP64 self-tests")
    args = parser.parse_args()
    if args.self_test:
        _run_self_test()
    else:
        parser.print_help()
