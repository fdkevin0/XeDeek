#!/usr/bin/env python3
"""Static ESIMD kernel safety lint (offline, zero oneAPI dependency)."""

from __future__ import annotations

import ast
import glob
import operator
import os
import re
import sys
from collections.abc import Callable

TYPE_SIZES: dict[str, int] = {
    **dict.fromkeys(("int8_t", "uint8_t", "char", "signed char", "unsigned char", "std::byte"), 1),
    **dict.fromkeys(
        (
            "sycl::half",
            "half",
            "int16_t",
            "uint16_t",
            "short",
            "unsigned short",
            "bfloat16",
            "sycl::ext::oneapi::bfloat16",
        ),
        2,
    ),
    **dict.fromkeys(("float", "int32_t", "uint32_t", "int", "unsigned", "unsigned int"), 4),
    **dict.fromkeys(
        ("double", "int64_t", "uint64_t", "long long", "unsigned long long", "size_t"), 8
    ),
}
CANONICAL_ALIGN8_PROPS = {
    f"{p}{n}"
    for p in ("", "esimd_lsc::", "xedeek::esimd_lsc::")
    for n in ("kAlign8", "kLoadCached8", "kStoreStream8")
}
ALLOWED_SYCL_RANGE_FILES = {"sycl_embed_sample.cpp": 1}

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
    return COMMENT_RE.sub(lambda m: re.sub(r"[^\n]", " ", m.group(0)), src)


def safe_eval_int_expr(expr: str, env: dict[str, int]) -> int | None:
    try:
        tree = ast.parse(re.sub(r"\b(\d+)[uUlL]+\b", r"\1", expr.strip()), mode="eval")
    except SyntaxError:
        return None

    def _ev(n: ast.AST) -> int | None:
        if isinstance(n, ast.Constant) and isinstance(n.value, int):
            return int(n.value)
        if isinstance(n, ast.Name):
            return env.get(n.id)
        if isinstance(n, ast.UnaryOp) and isinstance(n.op, (ast.UAdd, ast.USub)):
            v = _ev(n.operand)
            return None if v is None else (v if isinstance(n.op, ast.UAdd) else -v)
        if isinstance(n, ast.BinOp) and (fn := SAFE_BINOPS.get(type(n.op))) is not None:
            lval, rval = _ev(n.left), _ev(n.right)
            if (
                lval is None
                or rval is None
                or (isinstance(n.op, (ast.Div, ast.FloorDiv, ast.Mod)) and rval == 0)
            ):
                return None
            return fn(lval, rval)
        return None

    return _ev(tree.body)


def collect_file_constexprs(clean_src: str) -> dict[str, int]:
    raw: dict[str, list[str]] = {}
    for m in CONSTEXPR_INT_RE.finditer(clean_src):
        raw.setdefault(m.group(1), []).append(m.group(2).strip())
    res: dict[str, int] = {}
    for _ in range(4):
        prog = False
        for name, exprs in raw.items():
            if name not in res:
                vals = [safe_eval_int_expr(e, res) for e in exprs]
                if vals and vals[0] is not None and all(v == vals[0] for v in vals):
                    res[name], prog = vals[0], True
        if not prog:
            break
    return res


def collect_align8_prop_names(clean_src: str) -> set[str]:
    names = set(CANONICAL_ALIGN8_PROPS)
    for _ in range(3):
        prog = False
        for m in PROP_ALIAS_RE.finditer(clean_src):
            name, rhs = m.group(1), (m.group(2) or m.group(3) or "").strip()
            if name not in names and (ALIGN8_RE.search(rhs) or rhs in names):
                names.add(name)
                prog = True
        if not prog:
            break
    return names


def split_call_args(src: str, open_idx: int) -> list[str]:
    depth, end = 0, len(src)
    for i in range(open_idx, len(src)):
        depth += (src[i] == "(") - (src[i] == ")")
        if depth == 0:
            end = i
            break
    args, cur, dp, db, da = [], [], 0, 0, 0
    for ch in src[open_idx + 1 : end]:
        if ch == "," and dp == db == da == 0:
            args.append("".join(cur).strip())
            cur = []
            continue
        dp += (ch == "(") - (ch == ")")
        db += (ch == "{") - (ch == "}")
        da += (ch == "<") - (ch == ">" and da > 0)
        cur.append(ch)
    if tail := "".join(cur).strip():
        args.append(tail)
    return args


def has_explicit_align8(prop_arg: str, align8_names: set[str]) -> bool:
    t = prop_arg.strip()
    return bool(
        ALIGN8_RE.search(t)
        or t in align8_names
        or any(re.search(rf"\b{re.escape(n)}\b", t) for n in align8_names)
    )


def lint_kernels_dir(kernels_dir: str) -> int:
    files = sorted(
        glob.glob(os.path.join(kernels_dir, "*.cpp"))
        + glob.glob(os.path.join(kernels_dir, "*.hpp"))
    )
    if not files:
        print(f"ERROR: no kernel files found in {kernels_dir}", file=sys.stderr)
        return 1
    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(kernels_dir)))
    violations, symbolic = [], 0
    for path in files:
        with open(path, encoding="utf-8") as fh:
            clean = strip_comments_preserve_lines(fh.read())
        rel, base = os.path.relpath(path, repo_root), os.path.basename(path)
        consts, align8 = collect_file_constexprs(clean), collect_align8_prop_names(clean)
        for m in CALL_RE.finditer(clean):
            etype, ctok = " ".join(m.group(1).strip().split()), m.group(2).strip()
            if etype not in TYPE_SIZES:
                continue
            try:
                cnt = int(ctok.rstrip("uUlL"), 0)
            except ValueError:
                if (resolved := safe_eval_int_expr(ctok, consts)) is None:
                    continue
                cnt, symbolic = resolved, symbolic + 1
            if TYPE_SIZES[etype] * cnt != 8:
                continue
            args = split_call_args(clean, m.end() - 1)
            pidx = 2 if "block_store" in m.group(0) else 1
            parg = args[pidx] if len(args) > pidx else ""
            if not parg or not has_explicit_align8(parg, align8):
                lno, snip = clean.count("\n", 0, m.start()) + 1, " ".join(m.group(0).split())
                violations.append(
                    f"  {rel}:{lno}: 8-byte {snip}...) [{etype} x {cnt} = 8B] missing explicit alignment<8> property "
                    f"(got `{parg or '<none>'}`) — use `xedeek::esimd_lsc::kAlign8` / `kLoadCached8` / `kStoreStream8`"
                )
        hits = list(SYCL_RANGE_PFOR_RE.finditer(clean))
        if len(hits) > ALLOWED_SYCL_RANGE_FILES.get(base, 0):
            for m in hits:
                lno = clean.count("\n", 0, m.start()) + 1
                violations.append(
                    f"  {rel}:{lno}: `parallel_for(sycl::range<...>)` emits RoundedRangeKernel wrapper bloat — use explicit `sycl::nd_range<...>`"
                )
    if violations:
        print(
            f"ERROR: ESIMD kernel lint failed ({len(violations)} violation(s)):\n"
            + "\n".join(violations),
            file=sys.stderr,
        )
        return 1
    print(
        f"ESIMD kernel lint PASSED across {len(files)} file(s) (resolved {symbolic} symbolic constexpr block_load/store counts)."
    )
    return 0


def main() -> int:
    if len(sys.argv) > 2:
        print(f"Usage: {sys.argv[0]} [src/kernels_dir]", file=sys.stderr)
        return 2
    default_dir = os.path.join(
        os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src", "kernels"
    )
    return lint_kernels_dir(sys.argv[1] if len(sys.argv) == 2 else default_dir)


if __name__ == "__main__":
    raise SystemExit(main())
