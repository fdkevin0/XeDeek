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
# 4-bit symmetric (`zp = 8`, stored as 7 = 0b0111 repeated 8 times).
AUTOGPTQ_SYM_QZEROS_WORD = 0x77777777
# 3-bit symmetric (`zp = 4`, stored as 3 = 0b011 repeated 32 times across 96 bits).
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
    f32 = np.ascontiguousarray(arr, dtype="<f4")
    u32 = f32.view("<u4")
    nan_mask = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    rounded = u32 + np.uint32(0x7FFF) + lsb
    bf16 = np.where(
        nan_mask,
        (u32 >> np.uint32(16)) | np.uint32(0x0040),
        rounded >> np.uint32(16),
    ).astype("<u2")
    return bf16.tobytes()


def bf16_bytes_to_f32(raw: bytes, shape: tuple[int, ...]) -> np.ndarray:
    """Decode little-endian BF16 bytes into an FP32 array of `shape`."""
    bf16 = np.frombuffer(raw, dtype="<u2").reshape(shape)
    u32 = bf16.astype("<u4") << np.uint32(16)
    return u32.view("<f4").copy()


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
    le_arr = np.ascontiguousarray(arr, dtype=base_dtype.newbyteorder("<"))
    return (st_dtype, shape, le_arr.tobytes())


def write_safetensors(
    path: Path,
    tensors: Mapping[str, tuple[str, tuple[int, ...], bytes]],
    metadata: Mapping[str, str] | None = None,
) -> None:
    """Write a standard HuggingFace `.safetensors` file using only the Python stdlib."""
    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in sorted(metadata.items())}

    ordered_keys = sorted(tensors.keys())
    chunks: list[bytes] = []
    offset = 0
    for key in ordered_keys:
        dtype, shape, raw = tensors[key]
        end = offset + len(raw)
        header[key] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [offset, end],
        }
        chunks.append(raw)
        offset = end

    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as fp:
        fp.write(struct.pack("<Q", len(header_bytes)))
        fp.write(header_bytes)
        for chunk in chunks:
            fp.write(chunk)


def read_safetensors_header(path: Path) -> dict[str, Any]:
    """Read the JSON header of a `.safetensors` file using only the Python stdlib."""
    with path.open("rb") as fp:
        raw_len = fp.read(8)
        if len(raw_len) != 8:
            raise ValueError(f"Truncated safetensors header length in {path}")
        (header_len,) = struct.unpack("<Q", raw_len)
        header_bytes = fp.read(header_len)
        if len(header_bytes) != header_len:
            raise ValueError(f"Truncated safetensors JSON header in {path}")
    parsed = json.loads(header_bytes.decode("utf-8"))
    if not isinstance(parsed, dict):
        raise ValueError(f"Invalid safetensors header object in {path}")
    return parsed


def quantize_pack_w4a16_g128(w_f32: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    w = np.ascontiguousarray(w_f32, dtype=np.float32)
    n, k = w.shape
    if n % TILE_N != 0 or k % GROUP_SIZE != 0:
        raise ValueError(f"W4A16_G128 requires N%16==0 and K%128==0, got ({n}, {k})")
    num_kg = k // GROUP_SIZE
    num_nt = n // TILE_N

    w_grp = w.reshape(n, num_kg, GROUP_SIZE)
    max_abs = np.max(np.abs(w_grp), axis=2)
    scale_f16 = (max_abs / 7.0).astype(np.float16)
    scale_f32 = scale_f16.astype(np.float32)
    inv_scale = np.where(scale_f32 > 0.0, 1.0 / scale_f32, 0.0)

    q = np.clip(np.rint(w_grp * inv_scale[:, :, None]), -8, 7).astype(np.int32)
    u = (q + 8).astype(np.uint32).reshape(n, num_kg, 16, 8)
    shifts = np.arange(8, dtype=np.uint32) * 4
    # Disjoint 4-bit fields: uint32 sum is bit-exact with bitwise OR.
    packed = np.sum(u << shifts[None, None, None, :], axis=3, dtype=np.uint32)

    packed = packed.reshape(num_nt, TILE_N, num_kg, 16).transpose(0, 2, 3, 1)
    scales = scale_f16.reshape(num_nt, TILE_N, num_kg).transpose(0, 2, 1)
    return (
        np.ascontiguousarray(packed, dtype=np.uint32),
        np.ascontiguousarray(scales, dtype=np.float16),
    )


def unpack_w4a16_g128(qw: np.ndarray, sc: np.ndarray, n: int, k: int) -> np.ndarray:
    num_nt = n // TILE_N
    num_kg = k // GROUP_SIZE
    p = qw.reshape(num_nt, num_kg, 16, TILE_N).transpose(0, 3, 1, 2).reshape(n, num_kg, 16)
    shifts = np.arange(8, dtype=np.uint32) * 4
    nibbles = ((p[:, :, :, None] >> shifts[None, None, None, :]) & 0xF).astype(np.int32) - 8
    s = (
        sc.astype(np.float32)
        .reshape(num_nt, num_kg, TILE_N)
        .transpose(0, 2, 1)
        .reshape(n, num_kg, 1)
    )
    return (nibbles.reshape(n, num_kg, GROUP_SIZE).astype(np.float32) * s).reshape(n, k)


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


def quantize_pack_w3a16_g64(w_f32: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    w = np.ascontiguousarray(w_f32, dtype=np.float32)
    n, k = w.shape
    if n % TILE_N != 0 or k % GROUP_SIZE_W3 != 0:
        raise ValueError(f"W3A16_G64 requires N%16==0 and K%64==0, got ({n}, {k})")
    num_kg = k // GROUP_SIZE_W3
    num_nt = n // TILE_N

    w_grp = w.reshape(n, num_kg, GROUP_SIZE_W3)
    best_scale_f16 = _select_w3_g64_scales(w_grp)

    scale_f32 = best_scale_f16.astype(np.float32)
    inv_scale = np.divide(1.0, scale_f32, out=np.zeros_like(scale_f32), where=scale_f32 > 0.0)
    q = np.clip(np.rint(w_grp * inv_scale[:, :, None]), -4, 3).astype(np.int32)
    u = (q + 4).astype(np.uint32)

    u_tile = u.reshape(num_nt, TILE_N, num_kg, GROUP_SIZE_W3).transpose(0, 2, 1, 3)

    shifts_lo = np.arange(16, dtype=np.uint32) * 2
    u_lo = (u_tile & np.uint32(3)).reshape(num_nt, num_kg, TILE_N, 4, 16)
    lo2 = (
        np.sum(u_lo << shifts_lo[None, None, None, None, :], axis=4, dtype=np.uint32)
        .transpose(0, 1, 3, 2)
        .reshape(num_nt, num_kg, 64)
    )

    shifts_hi = np.arange(32, dtype=np.uint32)
    u_hi = ((u_tile >> np.uint32(2)) & np.uint32(1)).reshape(num_nt, num_kg, TILE_N, 2, 32)
    hi1 = (
        np.sum(u_hi << shifts_hi[None, None, None, None, :], axis=4, dtype=np.uint32)
        .transpose(0, 1, 3, 2)
        .reshape(num_nt, num_kg, 32)
    )

    packed = np.concatenate([lo2, hi1], axis=2)
    scales = best_scale_f16.reshape(num_nt, TILE_N, num_kg).transpose(0, 2, 1)
    return (
        np.ascontiguousarray(packed, dtype=np.uint32),
        np.ascontiguousarray(scales, dtype=np.float16),
    )


def unpack_w3a16_g64(qw: np.ndarray, sc: np.ndarray, n: int, k: int) -> np.ndarray:
    num_nt = n // TILE_N
    num_kg = k // GROUP_SIZE_W3
    blk = qw.reshape(num_nt, num_kg, 96)

    lo2 = blk[:, :, :64].reshape(num_nt, num_kg, 4, TILE_N).transpose(0, 1, 3, 2)
    shifts_lo = np.arange(16, dtype=np.uint32) * 2
    u_lo = ((lo2[:, :, :, :, None] >> shifts_lo[None, None, None, None, :]) & np.uint32(3)).reshape(
        num_nt, num_kg, TILE_N, GROUP_SIZE_W3
    )

    hi1 = blk[:, :, 64:].reshape(num_nt, num_kg, 2, TILE_N).transpose(0, 1, 3, 2)
    shifts_hi = np.arange(32, dtype=np.uint32)
    u_hi = ((hi1[:, :, :, :, None] >> shifts_hi[None, None, None, None, :]) & np.uint32(1)).reshape(
        num_nt, num_kg, TILE_N, GROUP_SIZE_W3
    )

    q = (u_lo | (u_hi << np.uint32(2))).astype(np.int32) - 4
    q_nk = q.transpose(0, 2, 1, 3).reshape(n, num_kg, GROUP_SIZE_W3)
    s = (
        sc.astype(np.float32)
        .reshape(num_nt, num_kg, TILE_N)
        .transpose(0, 2, 1)
        .reshape(n, num_kg, 1)
    )
    return (q_nk.astype(np.float32) * s).reshape(n, k)


def quantize_pack_q8_g128(w_f32: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    w = np.ascontiguousarray(w_f32, dtype=np.float32)
    n, k = w.shape
    if n % TILE_N != 0 or k % GROUP_SIZE != 0:
        raise ValueError(f"Q8_0 requires N%16==0 and K%128==0, got ({n}, {k})")
    num_kg = k // GROUP_SIZE
    num_nt = n // TILE_N

    w_grp = w.reshape(n, num_kg, GROUP_SIZE)
    max_abs = np.max(np.abs(w_grp), axis=2)
    scale_f16 = (max_abs / 127.0).astype(np.float16)
    scale_f32 = scale_f16.astype(np.float32)
    inv_scale = np.where(scale_f32 > 0.0, 1.0 / scale_f32, 0.0)

    q = np.clip(np.rint(w_grp * inv_scale[:, :, None]), -127, 127).astype(np.int8)
    q_u8 = q.view(np.uint8).reshape(n, num_kg, 32, 4).astype(np.uint32)
    shifts = np.arange(4, dtype=np.uint32) * 8
    packed = np.sum(q_u8 << shifts[None, None, None, :], axis=3, dtype=np.uint32)

    packed = packed.reshape(num_nt, TILE_N, num_kg, 32).transpose(0, 2, 3, 1)
    scales = scale_f16.reshape(num_nt, TILE_N, num_kg).transpose(0, 2, 1)
    return (
        np.ascontiguousarray(packed, dtype=np.uint32),
        np.ascontiguousarray(scales, dtype=np.float16),
    )


def unpack_q8_g128(qw: np.ndarray, sc: np.ndarray, n: int, k: int) -> np.ndarray:
    num_nt = n // TILE_N
    num_kg = k // GROUP_SIZE
    p = qw.reshape(num_nt, num_kg, 32, TILE_N).transpose(0, 3, 1, 2).reshape(n, num_kg, 32)
    shifts = np.arange(4, dtype=np.uint32) * 8
    raw_bytes = ((p[:, :, :, None] >> shifts[None, None, None, :]) & 0xFF).astype(np.uint8)
    q = raw_bytes.view(np.int8).astype(np.float32).reshape(n, num_kg, GROUP_SIZE)
    s = (
        sc.astype(np.float32)
        .reshape(num_nt, num_kg, TILE_N)
        .transpose(0, 2, 1)
        .reshape(n, num_kg, 1)
    )
    return (q * s).reshape(n, k)


def quantize_autoround_w4_g128(
    w_f32: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pack `[N, K]` FP32 into standard HF AutoRound symmetric W4A16-G128 tensors.

    Returns `(qweight[K//8, N] int32, qzeros[K//128, N//8] int32, scales[K//128, N] float16,
    dequant[N, K] float32)` bit-exact with `xedeek_hf::quant_ext::repack_autoround_w4a16_g128`.
    """
    w = np.ascontiguousarray(w_f32, dtype=np.float32)
    n, k = w.shape
    if n % TILE_N != 0 or k % GROUP_SIZE != 0:
        raise ValueError(f"AutoRound W4A16-G128 requires N%16==0 and K%128==0, got ({n}, {k})")
    num_kg = k // GROUP_SIZE

    w_grp = w.reshape(n, num_kg, GROUP_SIZE)
    max_abs = np.max(np.abs(w_grp), axis=2)
    scale_f16 = (max_abs / 7.0).astype(np.float16)
    scale_f32 = scale_f16.astype(np.float32)
    inv_scale = np.where(scale_f32 > 0.0, 1.0 / scale_f32, 0.0)

    q = np.clip(np.rint(w_grp * inv_scale[:, :, None]), -8, 7).astype(np.int32)
    dequant = (q.astype(np.float32) * scale_f32[:, :, None]).reshape(n, k)

    u = (q + 8).astype(np.uint32).reshape(n, k // 8, 8)
    shifts = np.arange(8, dtype=np.uint32) * 4
    packed_nk = np.sum(u << shifts[None, None, :], axis=2, dtype=np.uint32)
    qweight = np.ascontiguousarray(packed_nk.T, dtype=np.uint32).view(np.int32)
    qzeros = np.full((num_kg, n // 8), AUTOGPTQ_SYM_QZEROS_WORD, dtype=np.uint32).view(np.int32)
    scales = np.ascontiguousarray(scale_f16.T, dtype=np.float16)
    return qweight, qzeros, scales, dequant


def unpack_autoround_w4_g128(qweight: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """Dequantize standard HF AutoRound symmetric W4A16-G128 `(qweight, scales)` into `[N, K]`."""
    k_div_8, n = qweight.shape
    k = k_div_8 * 8
    num_kg = k // GROUP_SIZE
    packed_nk = np.ascontiguousarray(qweight.T).view(np.uint32)
    shifts = np.arange(8, dtype=np.uint32) * 4
    nibbles = ((packed_nk[:, :, None] >> shifts[None, None, :]) & np.uint32(0xF)).astype(
        np.int32
    ) - 8
    s = scales.T.astype(np.float32)[:, :, None]
    return (nibbles.reshape(n, num_kg, GROUP_SIZE).astype(np.float32) * s).reshape(n, k)


def quantize_autoround_w3_g64(
    w_f32: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Pack `[N, K]` FP32 into standard HF AutoRound symmetric W3A16-G64 tensors.

    Returns `(qweight[(K//32)*3, N] int32, qzeros[K//64, (N//32)*3] int32,
    scales[K//64, N] float16, dequant[N, K] float32)` bit-exact with
    `xedeek_hf::quant_ext::repack_autoround_w3a16_g64`.
    """
    w = np.ascontiguousarray(w_f32, dtype=np.float32)
    n, k = w.shape
    if n % 32 != 0 or k % GROUP_SIZE_W3 != 0:
        raise ValueError(f"AutoRound W3A16-G64 requires N%32==0 and K%64==0, got ({n}, {k})")
    num_kg = k // GROUP_SIZE_W3
    num_chunks = k // 32

    w_grp = w.reshape(n, num_kg, GROUP_SIZE_W3)
    best_scale_f16 = _select_w3_g64_scales(w_grp)
    scale_f32 = best_scale_f16.astype(np.float32)
    inv_scale = np.divide(1.0, scale_f32, out=np.zeros_like(scale_f32), where=scale_f32 > 0.0)

    q = np.clip(np.rint(w_grp * inv_scale[:, :, None]), -4, 3).astype(np.int32)
    dequant = (q.astype(np.float32) * scale_f32[:, :, None]).reshape(n, k)

    u = (q + 4).astype(np.uint32).reshape(n, num_chunks, 32)
    s0 = np.arange(10, dtype=np.uint32) * 3
    s1 = np.arange(10, dtype=np.uint32) * 3 + 1
    s2 = np.arange(10, dtype=np.uint32) * 3 + 2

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

    triple = np.array(AUTOGPTQ_SYM_QZEROS_3BIT_WORDS, dtype=np.uint32)
    qzeros_u32 = np.tile(triple, (num_kg, n // 32))
    qzeros = np.ascontiguousarray(qzeros_u32, dtype=np.uint32).view(np.int32)
    scales = np.ascontiguousarray(best_scale_f16.T, dtype=np.float16)
    return qweight, qzeros, scales, dequant


def unpack_autoround_w3_g64(qweight: np.ndarray, scales: np.ndarray) -> np.ndarray:
    """Dequantize standard HF AutoRound symmetric W3A16-G64 `(qweight, scales)` into `[N, K]`."""
    k_packed, n = qweight.shape
    num_chunks = k_packed // 3
    k = num_chunks * 32
    num_kg = k // GROUP_SIZE_W3
    words = np.ascontiguousarray(qweight.T).view(np.uint32).reshape(n, num_chunks, 3)
    w0, w1, w2 = words[:, :, 0], words[:, :, 1], words[:, :, 2]

    u = np.empty((n, num_chunks, 32), dtype=np.uint32)
    s0 = np.arange(10, dtype=np.uint32) * 3
    s1 = np.arange(10, dtype=np.uint32) * 3 + 1
    s2 = np.arange(10, dtype=np.uint32) * 3 + 2
    u[:, :, 0:10] = (w0[:, :, None] >> s0[None, None, :]) & np.uint32(7)
    u[:, :, 10] = ((w0 >> np.uint32(30)) & np.uint32(3)) | ((w1 & np.uint32(1)) << np.uint32(2))
    u[:, :, 11:21] = (w1[:, :, None] >> s1[None, None, :]) & np.uint32(7)
    u[:, :, 21] = ((w1 >> np.uint32(31)) & np.uint32(1)) | ((w2 & np.uint32(3)) << np.uint32(1))
    u[:, :, 22:32] = (w2[:, :, None] >> s2[None, None, :]) & np.uint32(7)

    q = u.astype(np.int32) - 4
    s = scales.T.astype(np.float32)[:, :, None]
    return (q.reshape(n, num_kg, GROUP_SIZE_W3).astype(np.float32) * s).reshape(n, k)


def interleave_gate_up(w_gate: np.ndarray, w_up: np.ndarray) -> np.ndarray:
    if w_gate.shape != w_up.shape:
        raise ValueError(f"Gate/up shape mismatch: {w_gate.shape} vs {w_up.shape}")
    inter, hidden = w_gate.shape
    if inter % TILE_N != 0:
        raise ValueError(f"Gate/up intermediate size {inter} must be divisible by {TILE_N}")
    nt = inter // TILE_N
    g = w_gate.reshape(nt, TILE_N, hidden)
    u = w_up.reshape(nt, TILE_N, hidden)
    return np.ascontiguousarray(np.stack([g, u], axis=1).reshape(2 * inter, hidden))
