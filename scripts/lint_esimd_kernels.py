#!/usr/bin/env python3
"""Static ESIMD kernel safety lint (offline, zero oneAPI dependency).

Checks all `src/kernels/*.{cpp,hpp}` files for:
1. Unattributed 8-byte `esimd::{slm_,}block_{load,store}<T, N>` transfers
   (including file-local `constexpr` integer counts), requiring an explicit
   8-byte alignment property (`alignment<8>` or `esimd_lsc::*8` alias) to
   prevent silent OWORD 16B truncation on Intel Arc/Xe GPUs.
2. Unintended `parallel_for(sycl::range<...>)` calls that emit SYCL
   `RoundedRangeKernel` wrapper bloat instead of explicit `sycl::nd_range`.
"""

from __future__ import annotations

import ast
import glob
import operator
import os
import re
import sys
from collections.abc import Callable

TYPE_SIZES: dict[str, int] = {
    "int8_t": 1,
    "uint8_t": 1,
    "char": 1,
    "signed char": 1,
    "unsigned char": 1,
    "std::byte": 1,
    "sycl::half": 2,
    "half": 2,
    "int16_t": 2,
    "uint16_t": 2,
    "short": 2,
    "unsigned short": 2,
    "bfloat16": 2,
    "sycl::ext::oneapi::bfloat16": 2,
    "float": 4,
    "int32_t": 4,
    "uint32_t": 4,
    "int": 4,
    "unsigned": 4,
    "unsigned int": 4,
    "double": 8,
    "int64_t": 8,
    "uint64_t": 8,
    "long long": 8,
    "unsigned long long": 8,
    "size_t": 8,
}

# Known canonical 8-byte-aligned LSC property identifiers from `esimd_lsc_props.hpp`.
CANONICAL_ALIGN8_PROPS: set[str] = {
    "kAlign8",
    "kLoadCached8",
    "kStoreStream8",
    "esimd_lsc::kAlign8",
    "esimd_lsc::kLoadCached8",
    "esimd_lsc::kStoreStream8",
    "xedeek::esimd_lsc::kAlign8",
    "xedeek::esimd_lsc::kLoadCached8",
    "xedeek::esimd_lsc::kStoreStream8",
}

# Active legacy scalar fallback explicitly matched by `HotKernel::F16ToF32Scalar`.
ALLOWED_SYCL_RANGE_FILES: dict[str, int] = {
    "sycl_embed_sample.cpp": 1,
}

COMMENT_RE = re.compile(r"//[^\n]*|/\*.*?\*/", re.DOTALL)
CALL_RE = re.compile(
    r"\besimd::(?:slm_)?block_(?:load|store)\s*<\s*([^,>]+?)\s*,\s*([^,>]+?)\s*>\s*\("
)
CONSTEXPR_INT_RE = re.compile(
    r"\bconstexpr\s+(?:int|unsigned|size_t|uint32_t|int32_t)\s+([A-Za-z_]\w*)\s*=\s*([^;]+);"
)
PROP_ALIAS_RE = re.compile(
    r"\bconstexpr\s+(?:auto|esimd::properties)\s+([A-Za-z_]\w*)\s*(?:=\s*([^;]+)|\{([^}]+)\})\s*;",
    re.DOTALL,
)
ALIGN8_RE = re.compile(r"\balignment\s*<\s*8[uUlL]*\s*>")
SYCL_RANGE_PFOR_RE = re.compile(r"\bparallel_for\s*\(\s*sycl::range\s*<")

SAFE_BINOPS: dict[type[ast.operator], Callable[[int, int], int]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.FloorDiv: operator.floordiv,
    ast.Div: operator.floordiv,
    ast.Mod: operator.mod,
    ast.LShift: operator.lshift,
    ast.RShift: operator.rshift,
}


def strip_comments_preserve_lines(src: str) -> str:
    def repl(match: re.Match[str]) -> str:
        return "".join("\n" if ch == "\n" else " " for ch in match.group(0))

    return COMMENT_RE.sub(repl, src)


def safe_eval_int_expr(expr: str, env: dict[str, int]) -> int | None:
    cleaned = re.sub(r"\b(\d+)[uUlL]+\b", r"\1", expr.strip())
    try:
        tree = ast.parse(cleaned, mode="eval")
    except SyntaxError:
        return None

    def _eval(node: ast.AST) -> int | None:
        if isinstance(node, ast.Constant) and isinstance(node.value, int):
            return int(node.value)
        if isinstance(node, ast.Name):
            return env.get(node.id)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            val = _eval(node.operand)
            if val is None:
                return None
            return val if isinstance(node.op, ast.UAdd) else -val
        if isinstance(node, ast.BinOp):
            op_fn = SAFE_BINOPS.get(type(node.op))
            if op_fn is None:
                return None
            left = _eval(node.left)
            right = _eval(node.right)
            if left is None or right is None:
                return None
            if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0:
                return None
            return op_fn(left, right)
        return None

    return _eval(tree.body)


def collect_file_constexprs(clean_src: str) -> dict[str, int]:
    """Collect unambiguously defined file-local constexpr integer values."""
    raw_defs: dict[str, list[str]] = {}
    for m in CONSTEXPR_INT_RE.finditer(clean_src):
        raw_defs.setdefault(m.group(1), []).append(m.group(2).strip())

    # Only keep symbols whose value is consistent across the file.
    resolved: dict[str, int] = {}
    for _ in range(4):
        progressed = False
        for name, exprs in raw_defs.items():
            if name in resolved:
                continue
            vals = [safe_eval_int_expr(e, resolved) for e in exprs]
            first = vals[0] if vals else None
            if first is not None and all(v == first for v in vals):
                resolved[name] = first
                progressed = True
        if not progressed:
            break
    return resolved


def collect_align8_prop_names(clean_src: str) -> set[str]:
    """Collect local constexpr property identifiers guaranteed to carry alignment<8>."""
    align8_names = set(CANONICAL_ALIGN8_PROPS)
    for _ in range(3):
        progressed = False
        for m in PROP_ALIAS_RE.finditer(clean_src):
            name = m.group(1)
            if name in align8_names:
                continue
            rhs = (m.group(2) or m.group(3) or "").strip()
            if ALIGN8_RE.search(rhs) or rhs in align8_names:
                align8_names.add(name)
                progressed = True
        if not progressed:
            break
    return align8_names


def extract_paren_body(src: str, open_paren_idx: int) -> str:
    depth = 0
    for idx in range(open_paren_idx, len(src)):
        ch = src[idx]
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
            if depth == 0:
                return src[open_paren_idx + 1 : idx]
    return src[open_paren_idx + 1 :]


def split_top_level_args(arg_str: str) -> list[str]:
    args: list[str] = []
    cur: list[str] = []
    depth_paren = 0
    depth_brace = 0
    depth_angle = 0
    for ch in arg_str:
        if ch == "(":
            depth_paren += 1
        elif ch == ")":
            depth_paren -= 1
        elif ch == "{":
            depth_brace += 1
        elif ch == "}":
            depth_brace -= 1
        elif ch == "<":
            depth_angle += 1
        elif ch == ">" and depth_angle > 0:
            depth_angle -= 1
        elif ch == "," and depth_paren == 0 and depth_brace == 0 and depth_angle == 0:
            args.append("".join(cur).strip())
            cur = []
            continue
        cur.append(ch)
    tail = "".join(cur).strip()
    if tail:
        args.append(tail)
    return args


def has_explicit_align8(prop_arg: str, align8_names: set[str]) -> bool:
    trimmed = prop_arg.strip()
    if ALIGN8_RE.search(trimmed):
        return True
    if trimmed in align8_names:
        return True
    return any(re.search(rf"\b{re.escape(name)}\b", trimmed) for name in align8_names)


def lint_kernels_dir(kernels_dir: str) -> int:
    files = sorted(
        glob.glob(os.path.join(kernels_dir, "*.cpp"))
        + glob.glob(os.path.join(kernels_dir, "*.hpp"))
    )
    if not files:
        print(f"ERROR: no kernel files found in {kernels_dir}", file=sys.stderr)
        return 1

    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(kernels_dir)))
    violations: list[str] = []
    resolved_symbolic_calls = 0

    for path in files:
        with open(path, encoding="utf-8") as fh:
            raw = fh.read()
        clean = strip_comments_preserve_lines(raw)
        rel = os.path.relpath(path, repo_root)
        base = os.path.basename(path)

        consts = collect_file_constexprs(clean)
        align8_names = collect_align8_prop_names(clean)

        # 1. Check 8-byte block_load / block_store alignment properties.
        for m in CALL_RE.finditer(clean):
            elem_type = " ".join(m.group(1).strip().split())
            count_tok = m.group(2).strip()
            if elem_type not in TYPE_SIZES:
                continue

            count_clean = count_tok.rstrip("uUlL")
            try:
                count = int(count_clean, 0)
            except ValueError:
                resolved = safe_eval_int_expr(count_tok, consts)
                if resolved is None:
                    continue
                count = resolved
                resolved_symbolic_calls += 1

            byte_width = TYPE_SIZES[elem_type] * count
            if byte_width != 8:
                continue

            call_text = m.group(0)
            is_store = "block_store" in call_text
            body = extract_paren_body(clean, m.end() - 1)
            args = split_top_level_args(body)

            # block_load(ptr[, props]) -> props is arg[1];
            # block_store(ptr, val[, props]) -> props is arg[2].
            prop_idx = 2 if is_store else 1
            prop_arg = args[prop_idx] if len(args) > prop_idx else ""
            if not prop_arg or not has_explicit_align8(prop_arg, align8_names):
                line_no = clean.count("\n", 0, m.start()) + 1
                snippet = " ".join(call_text.split())
                violations.append(
                    f"  {rel}:{line_no}: 8-byte {snippet}...) "
                    f"[{elem_type} x {count} = 8B] missing explicit alignment<8> property "
                    f"(got `{prop_arg or '<none>'}`) — use `xedeek::esimd_lsc::kAlign8` / "
                    f"`kLoadCached8` / `kStoreStream8`"
                )

        # 2. Check parallel_for(sycl::range<...>) RoundedRangeKernel regressions.
        range_hits = list(SYCL_RANGE_PFOR_RE.finditer(clean))
        allowed = ALLOWED_SYCL_RANGE_FILES.get(base, 0)
        if len(range_hits) > allowed:
            for m in range_hits:
                line_no = clean.count("\n", 0, m.start()) + 1
                violations.append(
                    f"  {rel}:{line_no}: `parallel_for(sycl::range<...>)` emits "
                    f"RoundedRangeKernel wrapper bloat — use explicit `sycl::nd_range<...>`"
                )

    if violations:
        print(
            f"ERROR: ESIMD kernel lint failed ({len(violations)} violation(s)):",
            file=sys.stderr,
        )
        for v in violations:
            print(v, file=sys.stderr)
        return 1

    print(
        f"ESIMD kernel lint PASSED across {len(files)} file(s) "
        f"(resolved {resolved_symbolic_calls} symbolic constexpr block_load/store counts)."
    )
    return 0


def main() -> int:
    if len(sys.argv) > 2:
        print(f"Usage: {sys.argv[0]} [src/kernels_dir]", file=sys.stderr)
        return 2
    script_dir = os.path.dirname(os.path.abspath(__file__))
    default_dir = os.path.join(os.path.dirname(script_dir), "src", "kernels")
    kernels_dir = sys.argv[1] if len(sys.argv) == 2 else default_dir
    return lint_kernels_dir(kernels_dir)


if __name__ == "__main__":
    raise SystemExit(main())
