#!/usr/bin/env python3
"""Fail CI when two distinct workspace crates define isomorphic `pub enum` types."""

from __future__ import annotations

import argparse
import re
import sys
from dataclasses import dataclass
from pathlib import Path

DEFAULT_THRESHOLD = 0.60
DEFAULT_MIN_VARIANTS = 3
LEX_RE = re.compile(
    r'//[^\n]*|/\*|(?<![A-Za-z0-9_])(?:b|c)?r(#*)".*?"\1'
    r'|"(?:\\.|[^"\\])*"|\'(?:\\[^\\\'\n]{1,10}|[^\'\\\n])\'',
    re.DOTALL,
)
BLOCK_RE = re.compile(r"/\*|\*/")
CFG_TEST_RE = re.compile(r"#\[\s*cfg\s*\(\s*test\s*\)\s*\]")
PUB_ENUM_RE = re.compile(r"\bpub\s+enum\s+([A-Za-z_][A-Za-z0-9_]*)\b")
IDENT_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)")


@dataclass(frozen=True)
class EnumDef:
    crate: str
    path: str
    line: int
    name: str
    variants: frozenset[str]
    has_payload: bool


@dataclass(frozen=True)
class IsomorphicPair:
    left: EnumDef
    right: EnumDef
    jaccard: float
    shared: tuple[str, ...]


def _skip_balanced(text: str, start: int, open_ch: str, close_ch: str) -> int:
    depth = 0
    for i in range(start, len(text)):
        depth += (text[i] == open_ch) - (text[i] == close_ch)
        if depth == 0:
            return i + 1
    return len(text)


def strip_rust_comments_and_literals(src: str) -> str:
    """Blank Rust comments and string/char literals while preserving line numbers."""
    out: list[str] = []
    pos, n = 0, len(src)
    while (match := LEX_RE.search(src, pos)) is not None:
        out.append(src[pos : match.start()])
        tok = match.group(0)
        if tok == "/*":
            depth, end = 1, match.end()
            while depth > 0 and (bm := BLOCK_RE.search(src, end)) is not None:
                depth += 1 if bm.group(0) == "/*" else -1
                end = bm.end()
            end = end if depth == 0 else n
            out.append("\n" * src[match.start() : end].count("\n"))
            pos = end
        else:
            out.append(" " + "\n" * tok.count("\n"))
            pos = match.end()
    out.append(src[pos:])
    return "".join(out)


def strip_cfg_test_items(clean: str) -> str:
    """Blank items annotated with `#[cfg(test)]`, preserving line numbers."""
    out: list[str] = []
    pos, n = 0, len(clean)
    while (match := CFG_TEST_RE.search(clean, pos)) is not None:
        out.append(clean[pos : match.start()])
        i = match.end()
        while i < n:
            while i < n and clean[i].isspace():
                i += 1
            if clean[i : i + 2] == "#[":
                i = _skip_balanced(clean, i + 1, "[", "]")
            else:
                break
        while i < n and clean[i] not in "{;":
            i += 1
        end = _skip_balanced(clean, i, "{", "}") if i < n and clean[i] == "{" else min(i + 1, n)
        out.append("\n" * clean[match.start() : end].count("\n"))
        pos = end
    out.append(clean[pos:])
    return "".join(out)


def _parse_enum_variants(body: str) -> tuple[frozenset[str], bool]:
    parts, cur, depth = [], [], 0
    for ch in body:
        if ch in "([{":
            depth += 1
        elif ch in ")]}":
            depth = max(0, depth - 1)
        elif ch == "," and depth == 0:
            parts.append("".join(cur))
            cur = []
            continue
        cur.append(ch)
    if cur:
        parts.append("".join(cur))
    variants: set[str] = set()
    has_payload = False
    for raw in parts:
        s = raw.lstrip()
        while s.startswith("#["):
            s = s[_skip_balanced(s, 1, "[", "]") :].lstrip()
        if m := IDENT_RE.match(s):
            variants.add(m.group(1))
            has_payload |= s[m.end() :].lstrip().startswith(("(", "{"))
    return frozenset(variants), has_payload


def extract_pub_enums(src: str, crate: str, rel_path: str) -> list[EnumDef]:
    """Extract all production `pub enum` definitions from a Rust source string."""
    if "@generated" in "\n".join(src.splitlines()[:20]):
        return []
    clean = strip_cfg_test_items(strip_rust_comments_and_literals(src))
    results, n = [], len(clean)
    for match in PUB_ENUM_RE.finditer(clean):
        i, angle = match.end(), 0
        while i < n and not (angle == 0 and clean[i] in "{;"):
            angle = max(0, angle + (clean[i] == "<") - (clean[i] == ">"))
            i += 1
        if i >= n or clean[i] != "{":
            continue
        end = _skip_balanced(clean, i, "{", "}")
        variants, has_payload = _parse_enum_variants(clean[i + 1 : end - 1])
        line = clean.count("\n", 0, match.start()) + 1
        results.append(EnumDef(crate, rel_path, line, match.group(1), variants, has_payload))
    return results


def scan_workspace_enums(repo_root: Path) -> list[EnumDef]:
    """Scan all `crates/*/src/**/*.rs` files under `repo_root`."""
    crates_dir = repo_root / "crates"
    if not crates_dir.is_dir():
        return []
    enums: list[EnumDef] = []
    for rs_path in sorted(crates_dir.glob("*/src/**/*.rs")):
        rel = rs_path.relative_to(repo_root)
        enums.extend(extract_pub_enums(rs_path.read_text("utf-8"), rel.parts[1], rel.as_posix()))
    return enums


def find_isomorphic_pairs(
    enums: list[EnumDef],
    *,
    threshold: float = DEFAULT_THRESHOLD,
    min_variants: int = DEFAULT_MIN_VARIANTS,
) -> list[IsomorphicPair]:
    """Return cross-crate enum pairs whose variant Jaccard similarity >= `threshold`."""
    eligible = [e for e in enums if len(e.variants) >= min_variants]
    pairs: list[IsomorphicPair] = []
    for idx, left in enumerate(eligible):
        for right in eligible[idx + 1 :]:
            # Pure tag enums (e.g. `WeightQuant`) and downstream typed-handle ADTs are distinct.
            if left.crate == right.crate or left.has_payload != right.has_payload:
                continue
            shared = left.variants & right.variants
            if shared:
                jaccard = len(shared) / len(left.variants | right.variants)
                if jaccard >= threshold:
                    pairs.append(IsomorphicPair(left, right, jaccard, tuple(sorted(shared))))
    return sorted(
        pairs, key=lambda p: (-p.jaccard, p.left.crate, p.left.name, p.right.crate, p.right.name)
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--threshold", type=float, default=DEFAULT_THRESHOLD)
    parser.add_argument("--min-variants", type=int, default=DEFAULT_MIN_VARIANTS)
    args = parser.parse_args(argv)

    enums = scan_workspace_enums(args.root)
    violations = find_isomorphic_pairs(
        enums, threshold=args.threshold, min_variants=args.min_variants
    )
    eligible = sum(1 for e in enums if len(e.variants) >= args.min_variants)
    if violations:
        sys.stderr.write(
            f"FAIL [rust-enums]: {len(violations)} cross-crate isomorphic pub enum pair(s) "
            f"(Jaccard >= {args.threshold:.2f}, min_variants={args.min_variants}):\n"
        )
        for p in violations:
            a, b = p.left, p.right
            sys.stderr.write(
                f"  - {p.jaccard:.3f}  {a.crate}::{a.name} ({a.path}:{a.line}, {len(a.variants)} "
                f"variants) <-> {b.crate}::{b.name} ({b.path}:{b.line}, {len(b.variants)} "
                f"variants) shared={list(p.shared)}\n"
            )
        return 1
    print(
        f"OK [rust-enums]: 0 cross-crate isomorphic pub enum pairs across {eligible} "
        f"production pub enums (threshold={args.threshold:.2f}, min_variants={args.min_variants})."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
