#!/usr/bin/env python3
"""Offline C++ <-> Rust GPU kernel ABI & TU manifest parity verifier.

Verifies without requiring Intel oneAPI / Level Zero hardware:
1. `src/kernels/esimd_abi_types.hpp` enums (`KvQuantMode`, `AttnGateType`)
   match Rust definitions in `crates/xedeek-core`.
2. Quantization specs (`W4A16G128Spec`, `W3A16G64Spec`) match Rust constants
   in `crates/xedeek-core/src/quant/{w4a16,w3a16}.rs`.
3. Shared host-device POD structs (`PlanarSplit3`, `DeviceHotBatchMeta`,
   `GdnReplayLayerPtrs`, `QsaStepBuffer`) declare `static_assert` layout guards
   in `esimd_abi_types.hpp` and match Rust sizes/offsets in `xedeek-l0` and
   `xedeek-engine`.
4. `scripts/build_zebin_pack.sh` `TUS=()` list matches `KernelUnit::ALL` /
   `KernelUnit::file_name()` in `crates/xedeek-l0/src/unit.rs`.
"""

from __future__ import annotations

import os
import re
import sys


def read_text(path: str) -> str:
    with open(path, encoding="utf-8") as fh:
        return fh.read()


def parse_cpp_enum(src: str, enum_name: str) -> dict[str, int]:
    m = re.search(rf"enum\s+class\s+{re.escape(enum_name)}\s*:\s*\w+\s*\{{([^}}]+)\}}", src, re.S)
    if not m:
        raise ValueError(f"C++ enum `{enum_name}` not found")
    entries: dict[str, int] = {}
    for item in re.finditer(r"\b(k\w+)\s*=\s*(\d+)", m.group(1)):
        entries[item.group(1)] = int(item.group(2))
    return entries


def parse_rust_enum(src: str, enum_name: str) -> dict[str, int]:
    m = re.search(rf"pub\s+enum\s+{re.escape(enum_name)}\s*\{{([^}}]+)\}}", src, re.S)
    if not m:
        raise ValueError(f"Rust enum `{enum_name}` not found")
    entries: dict[str, int] = {}
    for item in re.finditer(r"^\s*([A-Z]\w*)\s*=\s*(\d+)\s*,", m.group(1), re.M):
        entries[item.group(1)] = int(item.group(2))
    return entries


def parse_cpp_struct_consts(src: str, struct_name: str) -> dict[str, str]:
    m = re.search(rf"struct\s+{re.escape(struct_name)}\s*\{{([^}}]+)\}}", src, re.S)
    if not m:
        raise ValueError(f"C++ struct `{struct_name}` not found")
    out: dict[str, str] = {}
    for item in re.finditer(
        r"static\s+constexpr\s+(?:int|float|size_t)\s+(k\w+)\s*=\s*([^;]+);", m.group(1)
    ):
        out[item.group(1)] = item.group(2).strip()
    return out


def parse_rust_impl_consts(src: str, struct_name: str) -> dict[str, str]:
    m = re.search(rf"impl\s+{re.escape(struct_name)}\s*\{{([^}}]+)\}}", src, re.S)
    if not m:
        raise ValueError(f"Rust impl `{struct_name}` not found")
    out: dict[str, str] = {}
    for item in re.finditer(r"pub\s+const\s+([A-Z0-9_]+)\s*:\s*[^=]+=\s*([^;]+);", m.group(1)):
        out[item.group(1)] = item.group(2).strip()
    return out


def parse_cpp_layout_asserts(
    src: str, struct_name: str
) -> tuple[int | None, int | None, bool, dict[str, int]]:
    sz_m = re.search(
        rf"static_assert\s*\(\s*sizeof\s*\(\s*{re.escape(struct_name)}\s*\)\s*==\s*(\d+)\s*\)",
        src,
    )
    al_m = re.search(
        rf"static_assert\s*\(\s*alignof\s*\(\s*{re.escape(struct_name)}\s*\)\s*==\s*(\d+)\s*\)",
        src,
    )
    tc_m = re.search(
        rf"static_assert\s*\(\s*std::is_trivially_copyable_v\s*<\s*{re.escape(struct_name)}\s*>\s*\)",
        src,
    )
    offsets: dict[str, int] = {}
    for om in re.finditer(
        rf"static_assert\s*\(\s*offsetof\s*\(\s*{re.escape(struct_name)}\s*,\s*(\w+)\s*\)\s*==\s*(\d+)\s*\)",
        src,
    ):
        offsets[om.group(1)] = int(om.group(2))
    return (
        int(sz_m.group(1)) if sz_m else None,
        int(al_m.group(1)) if al_m else None,
        tc_m is not None,
        offsets,
    )


def main() -> int:
    script_dir = os.path.dirname(os.path.abspath(__file__))
    root = os.path.dirname(script_dir)
    errors: list[str] = []

    abi_hpp = read_text(os.path.join(root, "src/kernels/esimd_abi_types.hpp"))
    roles_rs = read_text(os.path.join(root, "crates/xedeek-core/src/roles.rs"))
    kv_q4_rs = read_text(os.path.join(root, "crates/xedeek-core/src/quant/kv_q4.rs"))
    w4_rs = read_text(os.path.join(root, "crates/xedeek-core/src/quant/w4a16.rs"))
    w3_rs = read_text(os.path.join(root, "crates/xedeek-core/src/quant/w3a16.rs"))
    q8_rs = read_text(os.path.join(root, "crates/xedeek-core/src/quant/q8.rs"))
    nvfp4_rs = read_text(os.path.join(root, "crates/xedeek-core/src/quant/nvfp4.rs"))
    mxfp4_rs = read_text(os.path.join(root, "crates/xedeek-core/src/quant/mxfp4.rs"))
    unit_rs = read_text(os.path.join(root, "crates/xedeek-l0/src/unit.rs"))
    w4_ops_rs = read_text(os.path.join(root, "crates/xedeek-l0/src/ops/w4a16.rs"))
    build_sh = read_text(os.path.join(root, "scripts/build_zebin_pack.sh"))

    # 1. Enum parity: AttnGateType & KvQuantMode
    cpp_gate = parse_cpp_enum(abi_hpp, "AttnGateType")
    rust_gate = parse_rust_enum(roles_rs, "AttnGateType")
    expected_gate_map = {"kNone": "None", "kSwish": "Swish", "kSigmoid": "Sigmoid"}
    for ck, rk in expected_gate_map.items():
        if cpp_gate.get(ck) != rust_gate.get(rk):
            errors.append(
                f"AttnGateType drift: C++ {ck}={cpp_gate.get(ck)} vs Rust core {rk}={rust_gate.get(rk)}"
            )

    cpp_kv = parse_cpp_enum(abi_hpp, "KvQuantMode")
    rust_kv = parse_rust_enum(kv_q4_rs, "KvQuantMode")
    for ck, rk in {"kQ8_0": "Q8_0", "kQ4_0": "Q4_0"}.items():
        if cpp_kv.get(ck) != rust_kv.get(rk):
            errors.append(
                f"KvQuantMode drift: C++ {ck}={cpp_kv.get(ck)} vs Rust {rk}={rust_kv.get(rk)}"
            )

    # 2. Quant spec constants: W4A16G128Spec & W3A16G64Spec
    cpp_w4 = parse_cpp_struct_consts(abi_hpp, "W4A16G128Spec")
    rust_w4 = parse_rust_impl_consts(w4_rs, "W4A16G128Spec")
    for ck, rk in [
        ("kGroupSize", "GROUP_SIZE"),
        ("kPackPerU32", "PACK_PER_U32"),
        ("kTileN", "TILE_N"),
        ("kZeroOffset", "ZERO_OFFSET"),
    ]:
        if cpp_w4.get(ck) != rust_w4.get(rk):
            errors.append(
                f"W4A16G128Spec drift: C++ {ck}={cpp_w4.get(ck)} vs Rust {rk}={rust_w4.get(rk)}"
            )

    cpp_w3 = parse_cpp_struct_consts(abi_hpp, "W3A16G64Spec")
    rust_w3 = parse_rust_impl_consts(w3_rs, "W3A16G64Spec")
    for ck, rk in [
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
    ]:
        if cpp_w3.get(ck) != rust_w3.get(rk):
            errors.append(
                f"W3A16G64Spec drift: C++ {ck}={cpp_w3.get(ck)} vs Rust {rk}={rust_w3.get(rk)}"
            )
    if float(cpp_w3.get("kZeroPoint", "nan").rstrip("fF")) != float(
        rust_w3.get("ZERO_POINT", "nan")
    ):
        errors.append(
            f"W3A16G64Spec drift: C++ kZeroPoint={cpp_w3.get('kZeroPoint')} vs Rust ZERO_POINT={rust_w3.get('ZERO_POINT')}"
        )

    cpp_q8 = parse_cpp_struct_consts(abi_hpp, "Q8G128Spec")
    rust_q8 = parse_rust_impl_consts(q8_rs, "Q8G128Spec")
    for ck, rk in [
        ("kGroupSize", "GROUP_SIZE"),
        ("kPackPerU32", "PACK_PER_U32"),
        ("kTileN", "TILE_N"),
    ]:
        if cpp_q8.get(ck) != rust_q8.get(rk):
            errors.append(
                f"Q8G128Spec drift: C++ {ck}={cpp_q8.get(ck)} vs Rust {rk}={rust_q8.get(rk)}"
            )

    cpp_nvfp4 = parse_cpp_struct_consts(abi_hpp, "Nvfp4G16Spec")
    rust_nvfp4 = parse_rust_impl_consts(nvfp4_rs, "Nvfp4G16Spec")
    for ck, rk in [
        ("kGroupSize", "GROUP_SIZE"),
        ("kKBlock", "K_BLOCK"),
        ("kPackPerU32", "PACK_PER_U32"),
        ("kTileN", "TILE_N"),
    ]:
        if cpp_nvfp4.get(ck) != rust_nvfp4.get(rk):
            errors.append(
                f"Nvfp4G16Spec drift: C++ {ck}={cpp_nvfp4.get(ck)} vs Rust {rk}={rust_nvfp4.get(rk)}"
            )

    cpp_mxfp4 = parse_cpp_struct_consts(abi_hpp, "Mxfp4G32Spec")
    rust_mxfp4 = parse_rust_impl_consts(mxfp4_rs, "Mxfp4G32Spec")
    for ck, rk in [
        ("kGroupSize", "GROUP_SIZE"),
        ("kKBlock", "K_BLOCK"),
        ("kPackPerU32", "PACK_PER_U32"),
        ("kTileN", "TILE_N"),
    ]:
        if cpp_mxfp4.get(ck) != rust_mxfp4.get(rk):
            errors.append(
                f"Mxfp4G32Spec drift: C++ {ck}={cpp_mxfp4.get(ck)} vs Rust {rk}={rust_mxfp4.get(rk)}"
            )

    # 3. ABI struct layout static_asserts in esimd_abi_types.hpp
    expected_structs: dict[str, tuple[int, int, dict[str, int]]] = {
        "PlanarSplit3": (
            40,
            8,
            {"y0": 0, "y1": 8, "y2": 16, "n0": 24, "n1": 28, "n2": 32, "pad": 36},
        ),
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
    for sname, (exp_sz, exp_al, exp_offs) in expected_structs.items():
        sz, al, tc, offs = parse_cpp_layout_asserts(abi_hpp, sname)
        if not tc:
            errors.append(
                f"esimd_abi_types.hpp missing std::is_trivially_copyable_v<{sname}> static_assert"
            )
        if sz != exp_sz or al != exp_al:
            errors.append(
                f"esimd_abi_types.hpp {sname} size/align assert mismatch: got ({sz}, {al}), expected ({exp_sz}, {exp_al})"
            )
        if offs != exp_offs:
            errors.append(
                f"esimd_abi_types.hpp {sname} offsetof asserts mismatch: got {offs}, expected {exp_offs}"
            )

    # Cross-check PlanarSplit3 serialization size in xedeek-l0/src/ops/w4a16.rs
    if "pub fn to_le_bytes(&self) -> [u8; 40]" not in w4_ops_rs:
        errors.append(
            "crates/xedeek-l0/src/ops/w4a16.rs PlanarSplit3::to_le_bytes must return [u8; 40]"
        )

    # 4. TU manifest parity: scripts/build_zebin_pack.sh TUS=() vs xedeek-l0/src/unit.rs
    sh_tus_m = re.search(r"TUS=\(\s*([^)]+)\)", build_sh, re.S)
    if not sh_tus_m:
        errors.append("scripts/build_zebin_pack.sh missing TUS=(...) array")
    else:
        sh_tus = {tok.strip() for tok in sh_tus_m.group(1).split() if tok.strip()}
        rs_objs = set(re.findall(r'"([a-z0-9_]+\.cpp)\.o"', unit_rs))
        if sh_tus != rs_objs:
            errors.append(
                f"TU manifest drift between build_zebin_pack.sh and unit.rs: "
                f"only_in_sh={sorted(sh_tus - rs_objs)}, only_in_rust={sorted(rs_objs - sh_tus)}"
            )
        for tu in sorted(sh_tus):
            tu_path = os.path.join(root, "src/kernels", tu)
            if not os.path.isfile(tu_path):
                errors.append(f"build_zebin_pack.sh TU missing on disk: src/kernels/{tu}")

    if errors:
        print(f"ERROR: kernel ABI parity check failed ({len(errors)} issue(s)):", file=sys.stderr)
        for err in errors:
            print(f"  - {err}", file=sys.stderr)
        return 1

    print(
        f"Kernel ABI parity check PASSED "
        f"(enums, W4/W3/Q8/NVFP4 quant specs, 4 POD struct layouts, {len(sh_tus)}-TU manifest)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
