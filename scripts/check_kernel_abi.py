#!/usr/bin/env python3
"""Offline C++ <-> Rust GPU kernel ABI & TU manifest parity verifier."""

from __future__ import annotations

import os
import re
import sys

ENUM_CHECKS = (
    (
        "AttnGateType",
        "crates/xedeek-core/src/roles.rs",
        {"kNone": "None", "kSwish": "Swish", "kSigmoid": "Sigmoid"},
    ),
    ("KvQuantMode", "crates/xedeek-core/src/quant/kv_q4.rs", {"kQ8_0": "Q8_0", "kQ4_0": "Q4_0"}),
)
_FP4_PAIRS = (
    ("kGroupSize", "GROUP_SIZE"),
    ("kKBlock", "K_BLOCK"),
    ("kPackPerU32", "PACK_PER_U32"),
    ("kTileN", "TILE_N"),
)
SPEC_CHECKS = (
    (
        "W4A16G128Spec",
        "crates/xedeek-core/src/quant/w4a16.rs",
        (
            ("kGroupSize", "GROUP_SIZE"),
            ("kPackPerU32", "PACK_PER_U32"),
            ("kTileN", "TILE_N"),
            ("kZeroOffset", "ZERO_OFFSET"),
        ),
    ),
    (
        "W3A16G64Spec",
        "crates/xedeek-core/src/quant/w3a16.rs",
        (
            ("kGroupSize", "GROUP_SIZE"),
            ("kTileN", "TILE_N"),
            ("kLo2SubsPerGroup", "LO2_SUBS_PER_GROUP"),
            ("kHi1SubsPerGroup", "HI1_SUBS_PER_GROUP"),
            ("kLo2U32PerGroup", "LO2_U32_PER_GROUP"),
            ("kHi1U32PerGroup", "HI1_U32_PER_GROUP"),
            ("kU32PerTileGroup", "U32_PER_TILE_GROUP"),
            ("kZeroOffset", "ZERO_OFFSET"),
            ("kQMin", "Q_MIN"),
            ("kQMax", "Q_MAX"),
        ),
    ),
    (
        "Q8G128Spec",
        "crates/xedeek-core/src/quant/q8.rs",
        (("kGroupSize", "GROUP_SIZE"), ("kPackPerU32", "PACK_PER_U32"), ("kTileN", "TILE_N")),
    ),
    ("Nvfp4G16Spec", "crates/xedeek-core/src/quant/nvfp4.rs", _FP4_PAIRS),
    ("Mxfp4G32Spec", "crates/xedeek-core/src/quant/mxfp4.rs", _FP4_PAIRS),
    (
        "W4A16G32AsymSpec",
        "crates/xedeek-core/src/quant/w4a16_g32_asym.rs",
        (
            *_FP4_PAIRS,
            ("kU32PerTileGroup", "U32_PER_TILE_GROUP"),
            ("kU32PerTileKBlock", "U32_PER_TILE_KBLOCK"),
            ("kScaleMinF16PerTileGroup", "SCALE_MIN_F16_PER_TILE_GROUP"),
            ("kScaleMinF16PerTileKBlock", "SCALE_MIN_F16_PER_TILE_KBLOCK"),
        ),
    ),
)
POD_LAYOUTS = {
    "PlanarSplit3": (40, 8, {"y0": 0, "y1": 8, "y2": 16, "n0": 24, "n1": 28, "n2": 32, "pad": 36}),
    "DeviceHotBatchMeta": (
        13860,
        4,
        {
            "group_slots": 0,
            "group_tok_cnt": 512,
            "group_tok_ids": 1024,
            "group_pair_ids": 5120,
            "group_tok_wts": 9216,
            "tok_hot_cnt": 13312,
            "tok_hot_pair_ids": 13344,
            "num_groups": 13856,
        },
    ),
    "GdnReplayLayerPtrs": (24, 8, {"conv_w": 0, "a_log": 8, "dt_bias": 16}),
    "QsaStepBuffer": (16, 4, {"pos": 0, "n_kv": 4, "n_bid": 8, "width": 12}),
}


def _read(root: str, rel: str) -> str:
    with open(os.path.join(root, rel), encoding="utf-8") as fh:
        return fh.read()


def _parse_block(
    src: str, block_pat: str, item_pat: str, label: str, flags: int = 0
) -> dict[str, str]:
    if not (m := re.search(block_pat, src, re.S)):
        raise ValueError(f"{label} not found")
    return {it.group(1): it.group(2).strip() for it in re.finditer(item_pat, m.group(1), flags)}


def main() -> int:
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    errors: list[str] = []
    abi = _read(root, "src/kernels/esimd_abi_types.hpp")

    for ename, rs_rel, mapping in ENUM_CHECKS:
        cpp_e = _parse_block(
            abi,
            rf"enum\s+class\s+{re.escape(ename)}\s*:\s*\w+\s*\{{([^}}]+)\}}",
            r"\b(k\w+)\s*=\s*(\d+)",
            f"C++ enum {ename}",
        )
        rs_e = _parse_block(
            _read(root, rs_rel),
            rf"pub\s+enum\s+{re.escape(ename)}\s*\{{([^}}]+)\}}",
            r"^\s*([A-Z]\w*)\s*=\s*(\d+)\s*,",
            f"Rust enum {ename}",
            re.M,
        )
        errors.extend(
            f"{ename} drift: C++ {ck}={cpp_e.get(ck)} vs Rust {rk}={rs_e.get(rk)}"
            for ck, rk in mapping.items()
            if cpp_e.get(ck) != rs_e.get(rk)
        )

    for sname, rs_rel, pairs in SPEC_CHECKS:
        cpp_s = _parse_block(
            abi,
            rf"struct\s+{re.escape(sname)}\s*\{{([^}}]+)\}}",
            r"static\s+constexpr\s+(?:int|float|size_t)\s+(k\w+)\s*=\s*([^;]+);",
            f"C++ struct {sname}",
        )
        rs_s = _parse_block(
            _read(root, rs_rel),
            rf"impl\s+{re.escape(sname)}\s*\{{([^}}]+)\}}",
            r"pub\s+const\s+([A-Z0-9_]+)\s*:\s*[^=]+=\s*([^;]+);",
            f"Rust impl {sname}",
        )
        errors.extend(
            f"{sname} drift: C++ {ck}={cpp_s.get(ck)} vs Rust {rk}={rs_s.get(rk)}"
            for ck, rk in pairs
            if cpp_s.get(ck) != rs_s.get(rk)
        )
        if sname == "W3A16G64Spec" and float(cpp_s.get("kZeroPoint", "nan").rstrip("fF")) != float(
            rs_s.get("ZERO_POINT", "nan")
        ):
            errors.append(
                f"W3A16G64Spec drift: C++ kZeroPoint={cpp_s.get('kZeroPoint')} vs Rust ZERO_POINT={rs_s.get('ZERO_POINT')}"
            )

    for sname, (exp_sz, exp_al, exp_offs) in POD_LAYOUTS.items():
        esc = re.escape(sname)
        sz_m = re.search(rf"static_assert\s*\(\s*sizeof\s*\(\s*{esc}\s*\)\s*==\s*(\d+)\s*\)", abi)
        al_m = re.search(rf"static_assert\s*\(\s*alignof\s*\(\s*{esc}\s*\)\s*==\s*(\d+)\s*\)", abi)
        if not re.search(
            rf"static_assert\s*\(\s*std::is_trivially_copyable_v\s*<\s*{esc}\s*>\s*\)", abi
        ):
            errors.append(
                f"esimd_abi_types.hpp missing std::is_trivially_copyable_v<{sname}> static_assert"
            )
        got_sa = (int(sz_m.group(1)) if sz_m else None, int(al_m.group(1)) if al_m else None)
        if got_sa != (exp_sz, exp_al):
            errors.append(
                f"esimd_abi_types.hpp {sname} size/align mismatch: got {got_sa}, expected ({exp_sz}, {exp_al})"
            )
        offs = {
            m.group(1): int(m.group(2))
            for m in re.finditer(
                rf"static_assert\s*\(\s*offsetof\s*\(\s*{esc}\s*,\s*(\w+)\s*\)\s*==\s*(\d+)\s*\)",
                abi,
            )
        }
        if offs != exp_offs:
            errors.append(
                f"esimd_abi_types.hpp {sname} offsetof mismatch: got {offs}, expected {exp_offs}"
            )

    if "pub fn to_le_bytes(&self) -> [u8; 40]" not in _read(
        root, "crates/xedeek-l0/src/ops/w4a16.rs"
    ):
        errors.append(
            "crates/xedeek-l0/src/ops/w4a16.rs PlanarSplit3::to_le_bytes must return [u8; 40]"
        )

    sh_tus: set[str] = set()
    if not (
        m := re.search(r"TUS=\(\s*([^)]+)\)", _read(root, "scripts/build_zebin_pack.sh"), re.S)
    ):
        errors.append("scripts/build_zebin_pack.sh missing TUS=(...) array")
    else:
        sh_tus = {tok.strip() for tok in m.group(1).split() if tok.strip()}
        rs_objs = set(
            re.findall(r'"([a-z0-9_]+\.cpp)\.o"', _read(root, "crates/xedeek-l0/src/unit.rs"))
        )
        if sh_tus != rs_objs:
            errors.append(
                f"TU manifest drift: only_in_sh={sorted(sh_tus - rs_objs)}, only_in_rust={sorted(rs_objs - sh_tus)}"
            )
        errors.extend(
            f"build_zebin_pack.sh TU missing on disk: src/kernels/{tu}"
            for tu in sorted(sh_tus)
            if not os.path.isfile(os.path.join(root, "src/kernels", tu))
        )

    if errors:
        print(
            f"ERROR: kernel ABI parity check failed ({len(errors)} issue(s)):\n"
            + "\n".join(f"  - {e}" for e in errors),
            file=sys.stderr,
        )
        return 1
    print(
        f"Kernel ABI parity check PASSED (enums, W4/W3/Q8/NVFP4/MXFP4 quant specs, {len(POD_LAYOUTS)} POD layouts, {len(sh_tus)}-TU manifest)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
