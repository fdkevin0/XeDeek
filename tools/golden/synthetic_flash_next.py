#!/usr/bin/env python3
"""Independent FP64 synthetic Qwen4 / Flash-Next HF Safetensors & golden-trace generator."""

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
        fake_quant_g128,
        quantize_autoround_w3_g64,
        quantize_autoround_w4_g128,
        round_to_bf16_f32,
        tensor_entry,
        write_safetensors,
    )
else:
    from _hf_synth import (
        fake_quant_g128,
        quantize_autoround_w3_g64,
        quantize_autoround_w4_g128,
        round_to_bf16_f32,
        tensor_entry,
        write_safetensors,
    )

MASK64 = (1 << 64) - 1
MOE_QUANT_CHOICES = ("w4a16_g128", "w3_gu_w4_dn", "bf16")
DEFAULT_PROMPT_IDS = [1, 42, 7, 199, 13, 88]
PLE_LAYER_MULTIPLIERS = (1000003, 1000033, 1000037)


def rmsnorm_f64(x: np.ndarray, w: np.ndarray, eps: float) -> np.ndarray:
    return (x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)) * w


def sigmoid_f64(x: np.ndarray | float) -> np.ndarray:
    return np.asarray(1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0))), dtype=np.float64)


def silu_f64(x: np.ndarray) -> np.ndarray:
    return x * sigmoid_f64(x)


def softplus_f64(x: np.ndarray) -> np.ndarray:
    return np.where(x > 20.0, x, np.log1p(np.exp(np.minimum(x, 20.0))))


def _softmax_f64(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - np.max(x))
    return e / np.sum(e)


def _qd(w: np.ndarray, *, use_q8: bool = False) -> np.ndarray:
    return fake_quant_g128(w, bits=8 if use_q8 else 4).astype(np.float64)


def _qd_dhc_up(up: np.ndarray) -> np.ndarray:
    rows, lr = up.shape
    padded = np.zeros((rows, ((lr + 127) // 128) * 128), dtype=np.float32)
    padded[:, :lr] = up
    return _qd(padded, use_q8=True)[:, :lr]


def _run_hc(
    x_hc: np.ndarray,
    hc_norm_p1: np.ndarray,
    down_w: np.ndarray,
    up_w: np.ndarray,
    inject_w: np.ndarray | None,
    eps: float,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Exact FP64 4-stream Dynamic Hyper-Connection mixer matching `esimd_hc_qsa_ple.cpp`."""
    hc_count, h_dim = x_hc.shape
    hc_normed = rmsnorm_f64(x_hc, hc_norm_p1.reshape(hc_count, h_dim), eps)
    flat = hc_normed.reshape(-1)
    post = 2.0 * sigmoid_f64(0.25 * (inject_w @ flat)) if inject_w is not None else None
    gate = (up_w @ silu_f64(0.25 * (down_w @ flat))).reshape(hc_count, h_dim)
    return 0.25 * np.sum(sigmoid_f64(gate) * hc_normed, axis=0), post


def _ple_lookup(tok: int, p1: int, p2: int, pos: int, eos: int, ple: dict[str, Any]) -> np.ndarray:
    """Exact Layer-1 PLE N-gram hash matching `xedeek_engine::flash_next::prep::ple_real`."""
    em, t0 = eos & MASK64, tok & MASK64
    t1 = p1 & MASK64 if (pos >= 1 and p1 >= 0 and p1 != eos) else em
    t2 = p2 & MASK64 if (pos >= 2 and t1 != em and p2 >= 0 and p2 != eos) else em
    m0, m1, m2 = (m & MASK64 for m in ple["multipliers"])
    mix2 = ((t0 * m0) & MASK64) ^ ((t1 * m1) & MASK64)
    mix3 = mix2 ^ ((t2 * m2) & MASK64)
    vs, offs, tbl = ple["vocab_sizes"], ple["offsets"], ple["table"]
    nh, pd = int(vs.shape[0]), int(tbl.shape[1])
    emb = np.empty(nh * pd, dtype=np.float64)
    for h in range(nh):
        row = int((mix2 if h < nh // 2 else mix3) % int(vs[h])) + int(offs[h])
        emb[h * pd : (h + 1) * pd] = tbl[row]
    return emb


def _apply_rope(x: np.ndarray, c: np.ndarray, s: np.ndarray, hr: int, rd: int) -> None:
    x0, x1 = x[:, :hr].copy(), x[:, hr:rd].copy()
    x[:, :hr], x[:, hr:rd] = x0 * c - x1 * s, x1 * c + x0 * s


def run_fp64_golden(
    text_cfg: dict[str, Any], weights: dict[str, Any], prompt_ids: list[int], gen_steps: int = 8
) -> dict[str, Any]:
    """Exact FP64 reference matching Qwen4 / Flash-Next (DHC-4 + Real PLE + GDN + QSA + MoE)."""
    tc = text_cfg
    n_layers, hidden, eps = (
        int(tc["num_hidden_layers"]),
        int(tc["hidden_size"]),
        float(tc["rms_norm_eps"]),
    )
    rope = tc["rope_parameters"]
    n_heads, n_kv, hd = (
        int(tc["num_attention_heads"]),
        int(tc["num_key_value_heads"]),
        int(tc["head_dim"]),
    )
    rot_dim = round(hd * float(rope["partial_rotary_factor"]))
    hr, gqa, stride = rot_dim // 2, n_heads // n_kv, int(tc["full_attention_interval"])
    gkh, gvh, ghd = (
        int(tc["linear_num_key_heads"]),
        int(tc["linear_num_value_heads"]),
        int(tc["linear_key_head_dim"]),
    )
    gqkv_d, gq_s = (2 * gkh + gvh) * ghd, 1.0 / math.sqrt(ghd)
    top_k, norm_tk = int(tc["num_experts_per_tok"]), bool(tc.get("norm_topk_prob", True))
    hc_c, ple_li, eos = (
        int(tc["hc_count"]),
        int(tc["ple_layer_ids"][0]) - 1,
        int(tc["eos_token_id"]),
    )
    freqs = 1.0 / (float(rope["rope_theta"]) ** (2.0 * np.arange(hr, dtype=np.float64) / rot_dim))

    gdn_conv = {
        i: np.zeros((4, gqkv_d), dtype=np.float64) for i in range(n_layers) if (i + 1) % stride
    }
    gdn_rec = {i: np.zeros((gvh, ghd, ghd), dtype=np.float64) for i in gdn_conv}
    kv_k: dict[int, list[np.ndarray]] = {i: [] for i in range(n_layers) if (i + 1) % stride == 0}
    kv_v: dict[int, list[np.ndarray]] = {i: [] for i in kv_k}
    ple_hist: list[np.ndarray] = []
    tok_hist = [-1, -1]

    def step_token(tok: int, pos: int) -> np.ndarray:
        x_hc = np.tile(weights["embed"][tok][None, :], (hc_c, 1))
        p2, p1 = (tok_hist[0] if pos >= 2 else -1), (tok_hist[1] if pos >= 1 else -1)
        tok_hist[0], tok_hist[1] = tok_hist[1], tok

        for li in range(n_layers):
            lw = weights["layers"][li]
            if li == ple_li:
                ple = lw["ple"]
                pe = _ple_lookup(tok, p1, p2, pos, eos, ple)
                pk, pv = (ple["key_proj"] @ pe).reshape(hc_c, hidden), ple["val_proj"] @ pe
                nk_w = ple["norm_key"].reshape(hc_c, hidden)
                nq_w = ple["norm_query"].reshape(hc_c, hidden)
                nc_w = ple["norm_conv"].reshape(hc_c, hidden)
                cw = ple["conv_w"].reshape(4, hc_c, hidden)
                gated, normed = np.empty((hc_c, hidden)), np.empty((hc_c, hidden))
                inv_sh = 1.0 / math.sqrt(hidden)
                for s in range(hc_c):
                    nk, nq = rmsnorm_f64(pk[s], nk_w[s], eps), rmsnorm_f64(x_hc[s], nq_w[s], eps)
                    dot = float(np.dot(nk, nq)) * inv_sh
                    mag = math.sqrt(max(abs(dot), 1e-6))
                    gated[s] = float(sigmoid_f64(mag if dot >= 0.0 else -mag)) * pv
                    normed[s] = rmsnorm_f64(gated[s], nc_w[s], eps)
                ple_hist.append(normed)
                acc = cw[3] * normed
                for lag, ci in ((3, 2), (6, 1), (9, 0)):
                    if pos >= lag:
                        acc = acc + cw[ci] * ple_hist[pos - lag]
                x_hc = x_hc + gated + silu_f64(acc)

            xn, ap = _run_hc(
                x_hc,
                lw["attn_hc_norm"],
                lw["attn_hc_down"],
                lw["attn_hc_up"],
                lw["attn_hc_inject"],
                eps,
            )
            assert ap is not None

            if (li + 1) % stride:
                qkv, z, a, b = (lw[k] @ xn for k in ("gdn_qkv", "gdn_z", "gdn_a", "gdn_b"))
                cs, cw = gdn_conv[li], lw["gdn_conv_w"]
                s0, s1, s2 = (
                    cs[(pos - 3) & 3].copy(),
                    cs[(pos - 2) & 3].copy(),
                    cs[(pos - 1) & 3].copy(),
                )
                cs[pos & 3] = qkv
                qc = silu_f64(cw[0] * s0 + cw[1] * s1 + cw[2] * s2 + cw[3] * qkv)
                kd = gkh * ghd
                qa, ka = qc[:kd].reshape(gkh, ghd), qc[kd : 2 * kd].reshape(gkh, ghd)
                va, za = qc[2 * kd :].reshape(gvh, ghd), z.reshape(gvh, ghd)
                gout = np.empty((gvh, ghd), dtype=np.float64)
                for vh in range(gvh):
                    kh = vh // (gvh // gkh)
                    qv = (qa[kh] / math.sqrt(float(np.sum(qa[kh] * qa[kh])) + eps)) * gq_s
                    kv = ka[kh] / math.sqrt(float(np.sum(ka[kh] * ka[kh])) + eps)
                    sp = float(softplus_f64(a[vh] + lw["gdn_dt_bias"][vh]))
                    st = gdn_rec[li][vh] * math.exp(-math.exp(float(lw["gdn_a_log"][vh])) * sp)
                    st = st + np.outer((va[vh] - st @ kv) * float(sigmoid_f64(b[vh])), kv)
                    gdn_rec[li][vh] = st
                    gout[vh] = rmsnorm_f64(st @ qv, lw["gdn_norm_w"], eps) * sigmoid_f64(za[vh])
                aproj = lw["gdn_out"] @ gout.reshape(-1)
            else:
                qd, kvd = n_heads * hd, n_kv * hd
                qkv = lw["qkv"] @ xn
                q = rmsnorm_f64(qkv[:qd].reshape(n_heads, hd), lw["q_norm"], eps)
                k = rmsnorm_f64(qkv[qd : qd + kvd].reshape(n_kv, hd), lw["k_norm"], eps)
                v = qkv[qd + kvd :].reshape(n_kv, hd)
                ca, sa = np.cos(pos * freqs), np.sin(pos * freqs)
                _apply_rope(q, ca, sa, hr, rot_dim)
                _apply_rope(k, ca, sa, hr, rot_dim)
                kv_k[li].append(k.copy())
                kv_v[li].append(v.copy())
                km, vm = np.stack(kv_k[li], axis=0), np.stack(kv_v[li], axis=0)
                aout = np.empty((n_heads, hd), dtype=np.float64)
                inv_shd = 1.0 / math.sqrt(hd)
                for hi in range(n_heads):
                    kvh = hi // gqa
                    aout[hi] = _softmax_f64((km[:, kvh, :] @ q[hi]) * inv_shd) @ vm[:, kvh, :]
                aproj = lw["o_proj"] @ (aout.reshape(-1) * sigmoid_f64(lw["attn_gate"] @ xn))

            x_hc = x_hc + np.outer(ap, aproj)
            xn, mp = _run_hc(
                x_hc,
                lw["mlp_hc_norm"],
                lw["mlp_hc_down"],
                lw["mlp_hc_up"],
                lw["mlp_hc_inject"],
                eps,
            )
            assert mp is not None

            rp = _softmax_f64(lw["router_w"] @ xn)
            tids = sorted(range(len(rp)), key=lambda i: (-float(rp[i]), i))[:top_k]
            twts = np.array([rp[i] for i in tids], dtype=np.float64)
            if norm_tk:
                twts = twts / np.sum(twts)
            moe = np.zeros(hidden, dtype=np.float64)
            for eid, wt in zip(tids, twts, strict=True):
                mid = silu_f64(lw["exp_gate"][eid] @ xn) * (lw["exp_up"][eid] @ xn)
                moe += wt * (lw["exp_down"][eid] @ mid)
            sout = lw["shared_down"] @ (silu_f64(lw["shared_gate"] @ xn) * (lw["shared_up"] @ xn))
            sg = float(sigmoid_f64(float(lw["shared_expert_gate"] @ xn)))
            x_hc = x_hc + np.outer(mp, moe + sg * sout)

        xf, _ = _run_hc(
            x_hc,
            weights["final_hc_norm"],
            weights["final_hc_down"],
            weights["final_hc_up"],
            None,
            eps,
        )
        return weights["lm_head"] @ xf

    last = None
    for pos, tok in enumerate(prompt_ids):
        last = step_token(tok, pos)
    assert last is not None
    head16 = [float(v) for v in last[:16]]
    gen = [int(np.argmax(last))]
    for step in range(1, gen_steps):
        gen.append(int(np.argmax(step_token(gen[-1], len(prompt_ids) + step - 1))))
    return {"prompt_ids": prompt_ids, "prefill_last_logits_head16": head16, "generated_ids": gen}


def _build_hf_config(text_cfg: dict[str, Any], moe_quant: str) -> dict[str, Any]:
    cfg: dict[str, Any] = {
        "architectures": ["Qwen4MoeForConditionalGeneration"],
        "model_type": "qwen4_moe",
        "text_config": text_cfg,
    }
    if moe_quant == "bf16":
        return cfg

    n_layers, n_exp = int(text_cfg["num_hidden_layers"]), int(text_cfg["num_experts"])
    stride, ple_li = int(text_cfg["full_attention_interval"]), int(text_cfg["ple_layer_ids"][0]) - 1
    bf16 = {"bits": 16, "data_type": "bf16"}
    w3 = {"bits": 3, "group_size": 64, "sym": True, "data_type": "int"}
    extra: dict[str, dict[str, Any]] = {
        k: dict(bf16)
        for k in (
            "model.language_model.embed_tokens",
            "lm_head",
            "model.language_model.hyper_connection_mixer.input_mix_weight_down",
            "model.language_model.hyper_connection_mixer.input_mix_weight_up",
        )
    }
    for li in range(n_layers):
        p = f"model.language_model.layers.{li}"
        keys = [
            f"{p}.{k}_hyper_connection.input_mix_weight_{d}"
            for k in ("attn", "mlp")
            for d in ("down", "up")
        ]
        if li == ple_li:
            keys += [f"{p}.ple.key_proj", f"{p}.ple.value_proj"]
        if (li + 1) % stride:
            keys += [
                f"{p}.linear_attn.{pr}"
                for pr in ("in_proj_qkv", "in_proj_z", "in_proj_a", "in_proj_b", "out_proj")
            ]
        else:
            keys += [
                f"{p}.self_attn.{pr}"
                for pr in ("q_proj", "k_proj", "v_proj", "o_proj", "indexer.index_qk_proj")
            ]
        keys += [f"{p}.mlp.gate", f"{p}.mlp.shared_expert_gate"]
        keys += [f"{p}.mlp.shared_expert.{pr}" for pr in ("gate_proj", "up_proj", "down_proj")]
        for k in keys:
            extra[k] = dict(bf16)
        if moe_quant == "w3_gu_w4_dn":
            for eid in range(n_exp):
                extra[f"{p}.mlp.experts.{eid}.gate_proj"] = dict(w3)
                extra[f"{p}.mlp.experts.{eid}.up_proj"] = dict(w3)

    cfg["quantization_config"] = {
        "quant_method": "auto-round",
        "packing_format": "auto_round:auto_gptq",
        "bits": 4,
        "group_size": 128,
        "sym": True,
        "data_type": "int",
        "scale_dtype": "torch.float16",
        "extra_config": extra,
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
    is_ar, use_q8 = moe_quant != "bf16", moe_quant == "bf16"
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
        "rope_parameters": {"rope_theta": 10000000.0, "partial_rotary_factor": 0.25},
        "tie_word_embeddings": False,
        "full_attention_interval": 4,
        "layer_types": ["linear_attention"] * 3 + ["full_attention"],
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

    h_dim, hc_c, hc_lr, hc_hid = 256, 4, 32, 1024
    vocab, n_exp, i_moe, i_sh = 512, 20, 128, 128
    n_heads, hd, kv_dim = 4, 256, 512
    gqkv_d, gv_d, gvh, idx_d = 1024, 512, 4, 640
    ple_li, ple_h, ple_d, ple_rph = 1, 16, 16, 64

    def rbf(shape: tuple[int, ...], std: float = 0.06) -> np.ndarray:
        return round_to_bf16_f32((rng.standard_normal(shape) * std).astype(np.float32))

    def rnorm_p1(size: int) -> tuple[np.ndarray, np.ndarray]:
        eff = (1.0 + rng.standard_normal(size) * 0.05).astype(np.float32)
        st = (eff - np.float32(1.0)).astype(np.float32)
        return st, (st + np.float32(1.0)).astype(np.float32)

    tensors: dict[str, tuple[str, tuple[int, ...], bytes]] = {}
    weights: dict[str, Any] = {"layers": []}

    def put(k: str, arr: np.ndarray, bf16: bool = False) -> None:
        tensors[k] = tensor_entry(arr, as_bf16=bf16)

    def put_hc(pfx: str, dst: dict[str, Any], kp: str, *, inj: bool) -> None:
        ns, np1 = rnorm_p1(hc_hid)
        dn, up = rbf((hc_lr, hc_hid), 0.05), rbf((hc_hid, hc_lr), 0.05)
        put(f"{pfx}.hc_norm.weight", ns)
        put(f"{pfx}.input_mix_weight_down.weight", dn, True)
        put(f"{pfx}.input_mix_weight_up.weight", up, True)
        dst[f"{kp}_norm"] = np1.astype(np.float64)
        dst[f"{kp}_down"] = _qd(dn, use_q8=True)
        dst[f"{kp}_up"] = _qd_dhc_up(up)
        if inj:
            iw = (rng.standard_normal((hc_c, hc_hid)) * 0.04).astype(np.float32)
            put(f"{pfx}.block_inject_weight.weight", iw)
            dst[f"{kp}_inject"] = iw.astype(np.float64)

    embed, lm_w = rbf((vocab, h_dim), 0.25), rbf((vocab, h_dim), 0.18)
    put("model.language_model.embed_tokens.weight", embed, True)
    put("lm_head.weight", lm_w, True)
    weights["embed"], weights["lm_head"] = (
        embed.astype(np.float16).astype(np.float64),
        _qd(lm_w, use_q8=True),
    )
    put_hc("model.language_model.hyper_connection_mixer", weights, "final_hc", inj=False)

    for li in range(4):
        p = f"model.language_model.layers.{li}"
        lw: dict[str, Any] = {}
        for kind in ("attn", "mlp"):
            put_hc(f"{p}.{kind}_hyper_connection", lw, f"{kind}_hc", inj=True)

        if li == ple_li:
            pk, pv = rbf((hc_hid, h_dim), 0.05), rbf((h_dim, h_dim), 0.05)
            nks, nkp = rnorm_p1(hc_hid)
            nqs, nqp = rnorm_p1(hc_hid)
            ncs, ncp = rnorm_p1(hc_hid)
            pconv = (rng.standard_normal((hc_hid, 1, 4)) * 0.12).astype(np.float32)
            pmults = np.array(PLE_LAYER_MULTIPLIERS, dtype=np.int64)
            pvs = np.full(ple_h, ple_rph, dtype=np.int64)
            poffs = np.arange(ple_h, dtype=np.int64) * ple_rph
            ptbl = rbf((ple_h * ple_rph, ple_d), 0.35)
            for sfx, arr, bf in (
                ("key_proj.weight", pk, True),
                ("value_proj.weight", pv, True),
                ("norm_key.weight", nks, False),
                ("norm_query.weight", nqs, False),
                ("norm_conv.weight", ncs, False),
                ("conv1d.weight", pconv, False),
                ("ple_embedding.layer_multipliers", pmults, False),
                ("ple_embedding.ngram_heads_vocab_sizes", pvs, False),
                ("ple_embedding.ngram_heads_offsets", poffs, False),
                ("ple_embedding.ngram_embedding.shard_0.weight", ptbl, True),
            ):
                put(f"{p}.ple.{sfx}", arr, bf)
            lw["ple"] = {
                "key_proj": _qd(pk, use_q8=use_q8),
                "val_proj": _qd(pv, use_q8=use_q8),
                "norm_key": nkp.astype(np.float64),
                "norm_query": nqp.astype(np.float64),
                "norm_conv": ncp.astype(np.float64),
                "conv_w": pconv[:, 0, :].T.astype(np.float64),
                "multipliers": PLE_LAYER_MULTIPLIERS,
                "vocab_sizes": pvs,
                "offsets": poffs,
                "table": ptbl.astype(np.float64),
            }

        if (li + 1) % 4:
            gqkv, gz = rbf((gqkv_d, h_dim)), rbf((gv_d, h_dim))
            ga, gb = rbf((gvh, h_dim), 0.05), rbf((gvh, h_dim), 0.05)
            gconv = (rng.standard_normal((gqkv_d, 1, 4)) * 0.12).astype(np.float32)
            galog = rng.uniform(-1.5, -0.3, size=gvh).astype(np.float32)
            gdt = rng.uniform(-0.2, 0.2, size=gvh).astype(np.float32)
            gnorm = (1.0 + rng.standard_normal(128) * 0.05).astype(np.float32)
            gout = rbf((h_dim, gv_d))
            for sfx, arr, bf in (
                ("in_proj_qkv.weight", gqkv, True),
                ("in_proj_z.weight", gz, True),
                ("in_proj_a.weight", ga, True),
                ("in_proj_b.weight", gb, True),
                ("conv1d.weight", gconv, False),
                ("A_log", galog, False),
                ("dt_bias", gdt, False),
                ("norm.weight", gnorm, False),
                ("out_proj.weight", gout, True),
            ):
                put(f"{p}.linear_attn.{sfx}", arr, bf)
            lw.update(
                {
                    "gdn_qkv": _qd(gqkv),
                    "gdn_z": _qd(gz),
                    "gdn_a": ga.astype(np.float16).astype(np.float64),
                    "gdn_b": gb.astype(np.float16).astype(np.float64),
                    "gdn_conv_w": gconv[:, 0, :].T.astype(np.float64),
                    "gdn_a_log": galog.astype(np.float64),
                    "gdn_dt_bias": gdt.astype(np.float64),
                    "gdn_norm_w": gnorm.astype(np.float64),
                    "gdn_out": _qd(gout),
                }
            )
        else:
            qw, agw = rbf((n_heads * hd, h_dim)), rbf((n_heads * hd, h_dim))
            kw, vw = rbf((kv_dim, h_dim)), rbf((kv_dim, h_dim))
            q_hf = np.stack(
                [qw.reshape(n_heads, hd, h_dim), agw.reshape(n_heads, hd, h_dim)], axis=1
            ).reshape(2 * n_heads * hd, h_dim)
            qns, qnp = rnorm_p1(hd)
            kns, knp = rnorm_p1(hd)
            ow, iqk, z128 = (
                rbf((h_dim, n_heads * hd)),
                rbf((idx_d, h_dim)),
                np.zeros(128, dtype=np.float32),
            )
            for sfx, arr, bf in (
                ("q_proj.weight", q_hf, True),
                ("k_proj.weight", kw, True),
                ("v_proj.weight", vw, True),
                ("q_norm.weight", qns, False),
                ("k_norm.weight", kns, False),
                ("o_proj.weight", ow, True),
                ("indexer.index_qk_proj.weight", iqk, True),
                ("indexer.q_layernorm.weight", z128, False),
                ("indexer.k_layernorm.weight", z128, False),
            ):
                put(f"{p}.self_attn.{sfx}", arr, bf)
            lw.update(
                {
                    "qkv": _qd(np.concatenate([qw, kw, vw], axis=0)),
                    "q_norm": qnp.astype(np.float64),
                    "k_norm": knp.astype(np.float64),
                    "attn_gate": _qd(agw),
                    "o_proj": _qd(ow),
                }
            )

        sh_g, sh_u, sh_dn = rbf((i_sh, h_dim)), rbf((i_sh, h_dim)), rbf((h_dim, i_sh))
        sh_gate, router = rbf((1, h_dim), 0.08), rbf((n_exp, h_dim), 0.20)
        for sfx, arr in (
            ("shared_expert.gate_proj.weight", sh_g),
            ("shared_expert.up_proj.weight", sh_u),
            ("shared_expert.down_proj.weight", sh_dn),
            ("shared_expert_gate.weight", sh_gate),
            ("gate.weight", router),
        ):
            put(f"{p}.mlp.{sfx}", arr, True)
        lw.update(
            {
                "shared_gate": _qd(sh_g),
                "shared_up": _qd(sh_u),
                "shared_down": _qd(sh_dn),
                "shared_expert_gate": sh_gate.reshape(-1).astype(np.float64),
                "router_w": router.astype(np.float16).astype(np.float64),
            }
        )

        exp_g, exp_u, exp_d = [], [], []
        gu_q = (
            quantize_autoround_w3_g64 if moe_quant == "w3_gu_w4_dn" else quantize_autoround_w4_g128
        )
        if is_ar:
            for eid in range(n_exp):
                eg, eu, ed = rbf((i_moe, h_dim)), rbf((i_moe, h_dim)), rbf((h_dim, i_moe))
                ep = f"{p}.mlp.experts.{eid}"
                for proj, arr, qfn, dl in (
                    ("gate_proj", eg, gu_q, exp_g),
                    ("up_proj", eu, gu_q, exp_u),
                    ("down_proj", ed, quantize_autoround_w4_g128, exp_d),
                ):
                    qw_, qz_, sc_, dq_ = qfn(arr)
                    put(f"{ep}.{proj}.qweight", qw_)
                    put(f"{ep}.{proj}.qzeros", qz_)
                    put(f"{ep}.{proj}.scales", sc_)
                    dl.append(dq_.astype(np.float64))
        else:
            fgu = np.empty((n_exp, 2 * i_moe, h_dim), dtype=np.float32)
            fdn = np.empty((n_exp, h_dim, i_moe), dtype=np.float32)
            for eid in range(n_exp):
                eg, eu, ed = rbf((i_moe, h_dim)), rbf((i_moe, h_dim)), rbf((h_dim, i_moe))
                fgu[eid, :i_moe, :], fgu[eid, i_moe:, :], fdn[eid] = eg, eu, ed
                exp_g.append(_qd(eg))
                exp_u.append(_qd(eu))
                exp_d.append(_qd(ed))
            put(f"{p}.mlp.experts.gate_up_proj", fgu, True)
            put(f"{p}.mlp.experts.down_proj", fdn, True)
        lw.update({"exp_gate": exp_g, "exp_up": exp_u, "exp_down": exp_d})
        weights["layers"].append(lw)

    out_dir.mkdir(parents=True, exist_ok=True)
    cfg_json = json.dumps(_build_hf_config(text_cfg, moe_quant), indent=2) + "\n"
    (out_dir / "config.json").write_text(cfg_json, encoding="utf-8")
    meta = {"format": "pt", "generator": "xedeek-synthetic-flash-next"}
    write_safetensors(out_dir / "model.safetensors", tensors, metadata=meta)
    golden = run_fp64_golden(text_cfg, weights, list(DEFAULT_PROMPT_IDS), gen_steps=gen_steps)
    out_golden.parent.mkdir(parents=True, exist_ok=True)
    out_golden.write_text(json.dumps(golden, indent=2) + "\n", encoding="utf-8")
    return golden


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Synthetic Qwen4 / Flash-Next HF + FP64 golden generator"
    )
    ap.add_argument("--synthetic-flash-next", action="store_true")
    ap.add_argument("--out-dir", "--out", dest="out_dir", type=Path)
    ap.add_argument("--golden-out", type=Path)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--gen-steps", type=int, default=8)
    ap.add_argument("--moe-quant", choices=MOE_QUANT_CHOICES, default="w4a16_g128")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args(argv)
    if args.self_test:
        with tempfile.TemporaryDirectory(prefix="xedeek_synth_flash_") as td:
            g = generate_synthetic_flash_next(
                Path(td) / "synth_hf", Path(td) / "golden.json", moe_quant=args.moe_quant
            )
            assert len(g["generated_ids"]) == args.gen_steps
            print(f"synthetic_flash_next self-test PASS: gen={g['generated_ids']}")
        return 0
    if not args.synthetic_flash_next:
        ap.error("Specify --synthetic-flash-next or --self-test")
    if args.out_dir is None or args.golden_out is None:
        ap.error("--synthetic-flash-next requires --out-dir and --golden-out")
    g = generate_synthetic_flash_next(
        args.out_dir,
        args.golden_out,
        seed=args.seed,
        gen_steps=args.gen_steps,
        moe_quant=args.moe_quant,
    )
    print(f"Generated synthetic Flash-Next HF dir -> {args.out_dir} (gen={g['generated_ids']})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
