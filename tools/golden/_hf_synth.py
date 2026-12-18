"""Pure-stdlib HuggingFace Safetensors writer and quantization helpers for FP64 golden oracles."""

from __future__ import annotations

import json
import struct
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

GROUP_SIZE, GROUP_SIZE_W3, TILE_N = 128, 64, 16
AUTOGPTQ_SYM_QZEROS_WORD = 0x77777777
AUTOGPTQ_SYM_QZEROS_3BIT_WORDS = (0xDB6DB6DB, 0xB6DB6DB6, 0x6DB6DB6D)

_NP_TO_ST: dict[np.dtype[Any], str] = {
    np.dtype(np.float16): "F16",
    np.dtype(np.float32): "F32",
    np.dtype(np.int32): "I32",
    np.dtype(np.int64): "I64",
    np.dtype(np.uint32): "U32",
    np.dtype(np.uint8): "U8",
}


def f32_to_bf16_bytes(arr: np.ndarray) -> bytes:
    """Round an FP32 array to IEEE-754 BF16 (round-to-nearest-even) little-endian bytes."""
    u32 = np.ascontiguousarray(arr, dtype="<f4").view("<u4")
    nan = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    rnd = u32 + np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    bf16 = np.where(nan, (u32 >> np.uint32(16)) | np.uint32(0x0040), rnd >> np.uint32(16)).astype(
        "<u2"
    )
    return bf16.tobytes()


def bf16_bytes_to_f32(raw: bytes, shape: tuple[int, ...]) -> np.ndarray:
    """Decode little-endian BF16 bytes into an FP32 array of `shape`."""
    return (
        (np.frombuffer(raw, dtype="<u2").reshape(shape).astype("<u4") << np.uint32(16))
        .view("<f4")
        .copy()
    )


def round_to_bf16_f32(arr: np.ndarray) -> np.ndarray:
    """Round an array through BF16 and return the exact BF16-representable FP32 values."""
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    return bf16_bytes_to_f32(f32_to_bf16_bytes(f32), f32.shape)


def tensor_entry(arr: np.ndarray, *, as_bf16: bool = False) -> tuple[str, tuple[int, ...], bytes]:
    """Convert a NumPy array into a `(dtype, shape, raw_bytes)` Safetensors entry."""
    shape = tuple(int(d) for d in arr.shape)
    if as_bf16:
        return ("BF16", shape, f32_to_bf16_bytes(arr))
    base = np.dtype(arr.dtype.type)
    if (st := _NP_TO_ST.get(base)) is None:
        raise ValueError(f"Unsupported safetensors ndarray dtype: {arr.dtype}")
    return (st, shape, np.ascontiguousarray(arr, dtype=base.newbyteorder("<")).tobytes())


def write_safetensors(
    path: Path,
    tensors: Mapping[str, tuple[str, tuple[int, ...], bytes]],
    metadata: Mapping[str, str] | None = None,
) -> None:
    """Write a standard HuggingFace `.safetensors` file using only the Python stdlib."""
    hdr: dict[str, Any] = {}
    if metadata:
        hdr["__metadata__"] = {str(k): str(v) for k, v in sorted(metadata.items())}
    chunks, off = [], 0
    for key in sorted(tensors):
        dtype, shape, raw = tensors[key]
        hdr[key] = {"dtype": dtype, "shape": list(shape), "data_offsets": [off, off + len(raw)]}
        chunks.append(raw)
        off += len(raw)
    hb = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fp:
        fp.write(struct.pack("<Q", len(hb)) + hb)
        fp.writelines(chunks)


def _quant_g128(w_f32: np.ndarray, *, bits: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    w = np.ascontiguousarray(w_f32, dtype=np.float32)
    n, k = w.shape
    if n % TILE_N != 0 or k % GROUP_SIZE != 0:
        raise ValueError(f"G128 quant requires N%16==0 and K%128==0, got ({n}, {k})")
    qmin, qmax = (-127, 127) if bits == 8 else (-8, 7)
    wg = w.reshape(n, k // GROUP_SIZE, GROUP_SIZE)
    sf16 = (np.max(np.abs(wg), axis=2) / np.float32(qmax)).astype(np.float16)
    sf32 = sf16.astype(np.float32)
    inv = np.divide(np.float32(1.0), sf32, out=np.zeros_like(sf32), where=sf32 > 0.0)
    q = np.clip(np.rint(wg * inv[:, :, None]), qmin, qmax).astype(np.int32)
    return q, sf16, (q.astype(np.float32) * sf32[:, :, None]).reshape(n, k)


def fake_quant_g128(w_f32: np.ndarray, *, bits: int) -> np.ndarray:
    """Symmetric group-128 fake-quantize (`bits=4` W4A16 or `bits=8` Q8_0) with FP16 scales."""
    return _quant_g128(w_f32, bits=bits)[2]


def _select_w3_g64_scales(wg: np.ndarray) -> np.ndarray:
    n, ng, _ = wg.shape
    s0 = np.maximum(
        np.maximum(np.max(wg, axis=2), np.float32(0.0)) / np.float32(3.0),
        np.maximum(-np.min(wg, axis=2), np.float32(0.0)) / np.float32(4.0),
    )
    best_err, best_s = (
        np.full((n, ng), np.inf, dtype=np.float32),
        np.zeros((n, ng), dtype=np.float16),
    )
    for mult in np.linspace(0.65, 1.00, 15, dtype=np.float32):
        cf16 = (s0 * mult).astype(np.float16)
        cf32 = cf16.astype(np.float32)
        inv = np.divide(1.0, cf32, out=np.zeros_like(cf32), where=cf32 > 0.0)
        diff = wg - np.clip(np.rint(wg * inv[:, :, None]), -4.0, 3.0) * cf32[:, :, None]
        err = np.sum(diff * diff, axis=2)
        better = err < best_err
        best_err, best_s = np.where(better, err, best_err), np.where(better, cf16, best_s)
    return best_s


def quantize_autoround_w4_g128(
    w_f32: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pack `[N, K]` FP32 into standard HF AutoRound symmetric W4A16-G128 tensors."""
    q, sf16, dequant = _quant_g128(w_f32, bits=4)
    n, k = dequant.shape
    u = (q + 8).astype(np.uint32).reshape(n, k // 8, 8)
    packed = np.sum(
        u << (np.arange(8, dtype=np.uint32) * 4)[None, None, :], axis=2, dtype=np.uint32
    )
    qw = np.ascontiguousarray(packed.T, dtype=np.uint32).view(np.int32)
    qz = np.full((k // GROUP_SIZE, n // 8), AUTOGPTQ_SYM_QZEROS_WORD, dtype=np.uint32).view(
        np.int32
    )
    return qw, qz, np.ascontiguousarray(sf16.T, dtype=np.float16), dequant


def unpack_autoround_w4_g128(qweight: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """Dequantize standard HF AutoRound symmetric W4A16-G128 `(qweight, scales)` into `[N, K]`."""
    k, n = qweight.shape[0] * 8, qweight.shape[1]
    packed = np.ascontiguousarray(qweight.T).view(np.uint32)
    shifts = (np.arange(8, dtype=np.uint32) * 4)[None, None, :]
    nib = ((packed[:, :, None] >> shifts) & np.uint32(0xF)).astype(np.int32) - 8
    return (
        nib.reshape(n, k // GROUP_SIZE, GROUP_SIZE).astype(np.float32)
        * scales.T.astype(np.float32)[:, :, None]
    ).reshape(n, k)


def quantize_autoround_w3_g64(
    w_f32: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pack `[N, K]` FP32 into standard HF AutoRound symmetric W3A16-G64 tensors."""
    w = np.ascontiguousarray(w_f32, dtype=np.float32)
    n, k = w.shape
    if n % 32 != 0 or k % GROUP_SIZE_W3 != 0:
        raise ValueError(f"AutoRound W3A16-G64 requires N%32==0 and K%64==0, got ({n}, {k})")
    ng, nc = k // GROUP_SIZE_W3, k // 32
    wg = w.reshape(n, ng, GROUP_SIZE_W3)
    sf16 = _select_w3_g64_scales(wg)
    sf32 = sf16.astype(np.float32)
    inv = np.divide(1.0, sf32, out=np.zeros_like(sf32), where=sf32 > 0.0)
    q = np.clip(np.rint(wg * inv[:, :, None]), -4, 3).astype(np.int32)
    dequant = (q.astype(np.float32) * sf32[:, :, None]).reshape(n, k)
    u = (q + 4).astype(np.uint32).reshape(n, nc, 32)
    s0, s1, s2 = (np.arange(10, dtype=np.uint32) * 3 + d for d in (0, 1, 2))
    w0 = np.sum(u[:, :, 0:10] << s0[None, None, :], axis=2, dtype=np.uint32) | (
        (u[:, :, 10] & np.uint32(3)) << np.uint32(30)
    )
    w1 = (
        ((u[:, :, 10] >> np.uint32(2)) & np.uint32(1))
        | np.sum(u[:, :, 11:21] << s1[None, None, :], axis=2, dtype=np.uint32)
        | ((u[:, :, 21] & np.uint32(1)) << np.uint32(31))
    )
    w2 = ((u[:, :, 21] >> np.uint32(1)) & np.uint32(3)) | np.sum(
        u[:, :, 22:32] << s2[None, None, :], axis=2, dtype=np.uint32
    )
    qw = np.ascontiguousarray(
        np.stack([w0, w1, w2], axis=2).reshape(n, nc * 3).T, dtype=np.uint32
    ).view(np.int32)
    qz = np.ascontiguousarray(
        np.tile(np.array(AUTOGPTQ_SYM_QZEROS_3BIT_WORDS, dtype=np.uint32), (ng, n // 32)),
        dtype=np.uint32,
    ).view(np.int32)
    return qw, qz, np.ascontiguousarray(sf16.T, dtype=np.float16), dequant


def unpack_autoround_w3_g64(qweight: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """Dequantize standard HF AutoRound symmetric W3A16-G64 `(qweight, scales)` into `[N, K]`."""
    nc, n = qweight.shape[0] // 3, qweight.shape[1]
    k = nc * 32
    words = np.ascontiguousarray(qweight.T).view(np.uint32).reshape(n, nc, 3)
    w0, w1, w2 = words[:, :, 0], words[:, :, 1], words[:, :, 2]
    u = np.empty((n, nc, 32), dtype=np.uint32)
    s0, s1, s2 = (np.arange(10, dtype=np.uint32) * 3 + d for d in (0, 1, 2))
    u[:, :, 0:10] = (w0[:, :, None] >> s0[None, None, :]) & np.uint32(7)
    u[:, :, 10] = ((w0 >> np.uint32(30)) & np.uint32(3)) | ((w1 & np.uint32(1)) << np.uint32(2))
    u[:, :, 11:21] = (w1[:, :, None] >> s1[None, None, :]) & np.uint32(7)
    u[:, :, 21] = ((w1 >> np.uint32(31)) & np.uint32(1)) | ((w2 & np.uint32(3)) << np.uint32(1))
    u[:, :, 22:32] = (w2[:, :, None] >> s2[None, None, :]) & np.uint32(7)
    q = u.astype(np.int32) - 4
    return (
        q.reshape(n, k // GROUP_SIZE_W3, GROUP_SIZE_W3).astype(np.float32)
        * scales.T.astype(np.float32)[:, :, None]
    ).reshape(n, k)
