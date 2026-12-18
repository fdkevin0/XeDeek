"""Pure-stdlib HuggingFace Safetensors writer and quantization helpers for FP64 golden oracles."""

from __future__ import annotations

import json
import struct
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

GROUP_SIZE = 128
GROUP_SIZE_W3 = 64
TILE_N = 16

# Canonical AutoGPTQ / AutoRound symmetric zero-point words (`zp - 1`).
AUTOGPTQ_SYM_QZEROS_WORD = 0x77777777
AUTOGPTQ_SYM_QZEROS_3BIT_WORDS = (0xDB6DB6DB, 0xB6DB6DB6, 0x6DB6DB6D)

_NP_TO_SAFETENSORS_DTYPE: dict[np.dtype[Any], str] = {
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
    nan_mask = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    rounded = u32 + np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    bf16 = np.where(
        nan_mask, (u32 >> np.uint32(16)) | np.uint32(0x0040), rounded >> np.uint32(16)
    ).astype("<u2")
    return bf16.tobytes()


def bf16_bytes_to_f32(raw: bytes, shape: tuple[int, ...]) -> np.ndarray:
    """Decode little-endian BF16 bytes into an FP32 array of `shape`."""
    bf16 = np.frombuffer(raw, dtype="<u2").reshape(shape)
    return (bf16.astype("<u4") << np.uint32(16)).view("<f4").copy()


def round_to_bf16_f32(arr: np.ndarray) -> np.ndarray:
    """Round an array through BF16 and return the exact BF16-representable FP32 values."""
    f32 = np.ascontiguousarray(arr, dtype=np.float32)
    return bf16_bytes_to_f32(f32_to_bf16_bytes(f32), f32.shape)


def tensor_entry(arr: np.ndarray, *, as_bf16: bool = False) -> tuple[str, tuple[int, ...], bytes]:
    """Convert a NumPy array into a `(dtype, shape, raw_bytes)` Safetensors entry."""
    shape = tuple(int(dim) for dim in arr.shape)
    if as_bf16:
        return ("BF16", shape, f32_to_bf16_bytes(arr))
    base_dtype = np.dtype(arr.dtype.type)
    st_dtype = _NP_TO_SAFETENSORS_DTYPE.get(base_dtype)
    if st_dtype is None:
        raise ValueError(f"Unsupported safetensors ndarray dtype: {arr.dtype}")
    return (
        st_dtype,
        shape,
        np.ascontiguousarray(arr, dtype=base_dtype.newbyteorder("<")).tobytes(),
    )


def write_safetensors(
    path: Path,
    tensors: Mapping[str, tuple[str, tuple[int, ...], bytes]],
    metadata: Mapping[str, str] | None = None,
) -> None:
    """Write a standard HuggingFace `.safetensors` file using only the Python stdlib."""
    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in sorted(metadata.items())}
    chunks: list[bytes] = []
    offset = 0
    for key in sorted(tensors):
        dtype, shape, raw = tensors[key]
        header[key] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        chunks.append(raw)
        offset += len(raw)
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fp:
        fp.write(struct.pack("<Q", len(header_bytes)))
        fp.write(header_bytes)
        fp.writelines(chunks)


def fake_quant_g128(w_f32: np.ndarray, *, bits: int) -> np.ndarray:
    """Symmetric group-128 fake-quantize (`bits=4` W4A16 or `bits=8` Q8_0) with FP16 scales."""
    w = np.ascontiguousarray(w_f32, dtype=np.float32)
    n, k = w.shape
    if n % TILE_N != 0 or k % GROUP_SIZE != 0:
        raise ValueError(f"G128 quant requires N%16==0 and K%128==0, got ({n}, {k})")
    qmin, qmax = (-127, 127) if bits == 8 else (-8, 7)
    w_grp = w.reshape(n, k // GROUP_SIZE, GROUP_SIZE)
    scale_f32 = (
        (np.max(np.abs(w_grp), axis=2) / np.float32(qmax)).astype(np.float16).astype(np.float32)
    )
    inv_scale = np.divide(
        np.float32(1.0), scale_f32, out=np.zeros_like(scale_f32), where=scale_f32 > 0.0
    )
    q = np.clip(np.rint(w_grp * inv_scale[:, :, None]), qmin, qmax).astype(np.int32)
    return (q.astype(np.float32) * scale_f32[:, :, None]).reshape(n, k)


def _select_w3_g64_scales(w_grp: np.ndarray) -> np.ndarray:
    n, num_kg, _ = w_grp.shape
    max_pos = np.maximum(np.max(w_grp, axis=2), np.float32(0.0))
    max_neg = np.maximum(-np.min(w_grp, axis=2), np.float32(0.0))
    s0 = np.maximum(max_pos / np.float32(3.0), max_neg / np.float32(4.0))
    best_err = np.full((n, num_kg), np.inf, dtype=np.float32)
    best_scale_f16 = np.zeros((n, num_kg), dtype=np.float16)
    for mult in np.linspace(0.65, 1.00, 15, dtype=np.float32):
        cand_f16 = (s0 * mult).astype(np.float16)
        cand_f32 = cand_f16.astype(np.float32)
        inv_s = np.divide(1.0, cand_f32, out=np.zeros_like(cand_f32), where=cand_f32 > 0.0)
        q_cand = np.clip(np.rint(w_grp * inv_s[:, :, None]), -4.0, 3.0)
        diff = w_grp - q_cand * cand_f32[:, :, None]
        err = np.sum(diff * diff, axis=2)
        better = err < best_err
        best_err = np.where(better, err, best_err)
        best_scale_f16 = np.where(better, cand_f16, best_scale_f16)
    return best_scale_f16


def quantize_autoround_w4_g128(
    w_f32: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pack `[N, K]` FP32 into standard HF AutoRound symmetric W4A16-G128 tensors."""
    w = np.ascontiguousarray(w_f32, dtype=np.float32)
    n, k = w.shape
    if n % TILE_N != 0 or k % GROUP_SIZE != 0:
        raise ValueError(f"AutoRound W4A16-G128 requires N%16==0 and K%128==0, got ({n}, {k})")
    num_kg = k // GROUP_SIZE
    w_grp = w.reshape(n, num_kg, GROUP_SIZE)
    scale_f16 = (np.max(np.abs(w_grp), axis=2) / 7.0).astype(np.float16)
    scale_f32 = scale_f16.astype(np.float32)
    inv_scale = np.where(scale_f32 > 0.0, 1.0 / scale_f32, 0.0)
    q = np.clip(np.rint(w_grp * inv_scale[:, :, None]), -8, 7).astype(np.int32)
    dequant = (q.astype(np.float32) * scale_f32[:, :, None]).reshape(n, k)
    u = (q + 8).astype(np.uint32).reshape(n, k // 8, 8)
    shifts = np.arange(8, dtype=np.uint32) * 4
    packed_nk = np.sum(u << shifts[None, None, :], axis=2, dtype=np.uint32)
    qweight = np.ascontiguousarray(packed_nk.T, dtype=np.uint32).view(np.int32)
    qzeros = np.full((num_kg, n // 8), AUTOGPTQ_SYM_QZEROS_WORD, dtype=np.uint32).view(np.int32)
    return qweight, qzeros, np.ascontiguousarray(scale_f16.T, dtype=np.float16), dequant


def unpack_autoround_w4_g128(qweight: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """Dequantize standard HF AutoRound symmetric W4A16-G128 `(qweight, scales)` into `[N, K]`."""
    k_div_8, n = qweight.shape
    k = k_div_8 * 8
    packed_nk = np.ascontiguousarray(qweight.T).view(np.uint32)
    shifts = np.arange(8, dtype=np.uint32) * 4
    nibbles = ((packed_nk[:, :, None] >> shifts[None, None, :]) & np.uint32(0xF)).astype(
        np.int32
    ) - 8
    return (
        nibbles.reshape(n, k // GROUP_SIZE, GROUP_SIZE).astype(np.float32)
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
    num_kg, num_chunks = k // GROUP_SIZE_W3, k // 32
    w_grp = w.reshape(n, num_kg, GROUP_SIZE_W3)
    best_scale_f16 = _select_w3_g64_scales(w_grp)
    scale_f32 = best_scale_f16.astype(np.float32)
    inv_scale = np.divide(1.0, scale_f32, out=np.zeros_like(scale_f32), where=scale_f32 > 0.0)
    q = np.clip(np.rint(w_grp * inv_scale[:, :, None]), -4, 3).astype(np.int32)
    dequant = (q.astype(np.float32) * scale_f32[:, :, None]).reshape(n, k)
    u = (q + 4).astype(np.uint32).reshape(n, num_chunks, 32)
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
    packed_nk = np.stack([w0, w1, w2], axis=2).reshape(n, num_chunks * 3)
    qweight = np.ascontiguousarray(packed_nk.T, dtype=np.uint32).view(np.int32)
    qzeros = np.ascontiguousarray(
        np.tile(np.array(AUTOGPTQ_SYM_QZEROS_3BIT_WORDS, dtype=np.uint32), (num_kg, n // 32)),
        dtype=np.uint32,
    ).view(np.int32)
    return qweight, qzeros, np.ascontiguousarray(best_scale_f16.T, dtype=np.float16), dequant


def unpack_autoround_w3_g64(qweight: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """Dequantize standard HF AutoRound symmetric W3A16-G64 `(qweight, scales)` into `[N, K]`."""
    k_packed, n = qweight.shape
    num_chunks = k_packed // 3
    k = num_chunks * 32
    words = np.ascontiguousarray(qweight.T).view(np.uint32).reshape(n, num_chunks, 3)
    w0, w1, w2 = words[:, :, 0], words[:, :, 1], words[:, :, 2]
    u = np.empty((n, num_chunks, 32), dtype=np.uint32)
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
