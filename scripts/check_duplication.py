#!/usr/bin/env python3
"""Offline anti-regression guard for cross-file Rust and ESIMD C++ duplication.

Supports three scopes:
- `prod` (`rust-cpd`): PMD CPD (zero cross-file Type-2 clones at >=100 tokens,
  ignoring identifiers and literals) and jscpd (<=1.0% duplication) across
  staged production Rust sources (test files, `@generated` files, and inline
  `#[cfg(test)]` blocks stripped while preserving line numbers).
- `tests` (`test-cpd`): PMD CPD (zero cross-file Type-2 clones at >=150 tokens,
  ignoring identifiers and literals) across all Rust test files plus extracted
  inline `#[cfg(test)]` blocks (preserving 1-based line numbers, skipping
  `@generated` files).
- `kernels` (`kernels-cpd`): PMD CPD (zero cross-file Type-2 clones at >=100
  tokens, ignoring identifiers and literals) across C++ ESIMD kernel sources
  under `src/kernels/` (`*.cpp`, `*.hpp`), skipping `@generated` files.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from pathlib import Path

CFG_TEST_RE = re.compile(r"^\s*#\[cfg\(\s*(?:test|all\([^)]*\btest\b[^)]*\))\s*\)\]")
MIN_TOKENS = 100
TEST_MIN_TOKENS = 150
JSCPD_MAX_PCT = 1.0


def is_test_file(rel: Path) -> bool:
    parts = rel.parts
    return "tests" in parts or rel.name == "tests.rs" or rel.name.endswith("_tests.rs")


def is_generated_file(head_lines: list[str]) -> bool:
    return any("@generated" in line for line in head_lines[:10])


def is_excluded_file(rel: Path, head_lines: list[str]) -> bool:
    return is_test_file(rel) or is_generated_file(head_lines)


def _is_ident_char(ch: str) -> bool:
    return ch.isalnum() or ch == "_"


def _try_raw_string_start(line: str, pos: int) -> tuple[int, int] | None:
    """If `line[pos:]` starts a Rust raw string (`r#*"`, `br#*"`, `cr#*"`), return `(hashes, next_pos)`."""
    if line[pos] != "r":
        return None
    if pos > 0 and _is_ident_char(line[pos - 1]):
        is_prefix = line[pos - 1] in ("b", "c") and (pos == 1 or not _is_ident_char(line[pos - 2]))
        if not is_prefix:
            return None
    k = pos + 1
    line_len = len(line)
    while k < line_len and line[k] == "#":
        k += 1
    if k < line_len and line[k] == '"':
        return (k - (pos + 1), k + 1)
    return None


def _try_char_literal_end(line: str, pos: int) -> int | None:
    """If `line[pos:]` starts a Rust char/byte literal (not a lifetime), return index after closing `'`."""
    line_len = len(line)
    if pos + 1 >= line_len:
        return None
    if line[pos + 1] == "\\":
        # Escaped char literal: '\'', '\\', '\n', '\x7b', '\u{7b}'.
        k = pos + 3
        while k < line_len and line[k] != "'":
            k += 1
        return k + 1 if k < line_len else None
    if pos + 2 < line_len and line[pos + 1] != "'" and line[pos + 2] == "'":
        return pos + 3
    return None


def _cfg_test_line_mask(lines: list[str]) -> list[bool]:
    """Return a boolean mask indicating which lines belong to `#[cfg(test)]` items."""
    n = len(lines)
    mask = [False] * n
    i = 0
    while i < n:
        if not CFG_TEST_RE.match(lines[i]):
            i += 1
            continue
        # Mark the #[cfg(test)] attribute and any stacked attributes/doc comments,
        # then consume until the item's matching closing brace or terminating ';'.
        depth = 0
        seen_brace = False
        in_str = False
        escape = False
        raw_str_hashes: int | None = None
        block_comment_depth = 0
        while i < n:
            line = lines[i]
            mask[i] = True
            pos = 0
            line_len = len(line)
            while pos < line_len:
                if block_comment_depth > 0:
                    if line[pos : pos + 2] == "/*":
                        block_comment_depth += 1
                        pos += 2
                    elif line[pos : pos + 2] == "*/":
                        block_comment_depth -= 1
                        pos += 2
                    else:
                        pos += 1
                    continue
                if raw_str_hashes is not None:
                    if line[pos] == '"':
                        end = pos + 1 + raw_str_hashes
                        if end <= line_len and line[pos + 1 : end] == "#" * raw_str_hashes:
                            raw_str_hashes = None
                            pos = end
                            continue
                    pos += 1
                    continue
                if in_str:
                    if escape:
                        escape = False
                    elif line[pos] == "\\":
                        escape = True
                    elif line[pos] == '"':
                        in_str = False
                    pos += 1
                    continue

                if line[pos : pos + 2] == "//":
                    break
                if line[pos : pos + 2] == "/*":
                    block_comment_depth = 1
                    pos += 2
                    continue
                raw_start = _try_raw_string_start(line, pos)
                if raw_start is not None:
                    raw_str_hashes, pos = raw_start
                    continue
                if line[pos] == '"':
                    in_str = True
                    pos += 1
                    continue
                if line[pos] == "'":
                    char_end = _try_char_literal_end(line, pos)
                    pos = char_end if char_end is not None else pos + 1
                    continue

                ch = line[pos]
                if ch == "{":
                    depth += 1
                    seen_brace = True
                elif ch == "}":
                    depth -= 1
                    if seen_brace and depth <= 0:
                        break
                elif ch == ";" and not seen_brace:
                    depth = -1
                    break
                pos += 1
            i += 1
            if (seen_brace and depth <= 0) or (not seen_brace and depth < 0):
                break
    return mask


def strip_cfg_test_blocks(source: str) -> str:
    """Blank out `#[cfg(test)]` items while preserving 1-based line numbers."""
    lines = source.splitlines(keepends=True)
    mask = _cfg_test_line_mask(lines)
    return "".join(
        ("\n" if line.endswith("\n") else "") if is_test else line
        for line, is_test in zip(lines, mask, strict=True)
    )


def extract_cfg_test_blocks(source: str) -> str:
    """Keep only `#[cfg(test)]` items while preserving 1-based line numbers."""
    lines = source.splitlines(keepends=True)
    mask = _cfg_test_line_mask(lines)
    return "".join(
        line if is_test else ("\n" if line.endswith("\n") else "")
        for line, is_test in zip(lines, mask, strict=True)
    )


def stage_prod_rust(repo_root: Path, stage_root: Path) -> int:
    crates_dir = repo_root / "crates"
    staged = 0
    for src in sorted(crates_dir.rglob("*.rs")):
        rel = src.relative_to(repo_root)
        text = src.read_text(encoding="utf-8")
        if is_excluded_file(rel, text.splitlines()[:10]):
            continue
        dst = stage_root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(strip_cfg_test_blocks(text), encoding="utf-8")
        staged += 1
    return staged


def stage_test_rust(repo_root: Path, stage_root: Path) -> int:
    crates_dir = repo_root / "crates"
    staged = 0
    for src in sorted(crates_dir.rglob("*.rs")):
        rel = src.relative_to(repo_root)
        text = src.read_text(encoding="utf-8")
        if is_generated_file(text.splitlines()[:10]):
            continue
        if is_test_file(rel):
            content = text
        else:
            content = extract_cfg_test_blocks(text)
            if not content.strip():
                continue
        dst = stage_root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(content, encoding="utf-8")
        staged += 1
    return staged


def stage_kernels_cpp(repo_root: Path, stage_root: Path) -> int:
    kernels_dir = repo_root / "src" / "kernels"
    if not kernels_dir.is_dir():
        return 0
    staged = 0
    sources = sorted(
        p for p in kernels_dir.iterdir() if p.is_file() and p.suffix in (".cpp", ".hpp")
    )
    for src in sources:
        rel = src.relative_to(repo_root)
        text = src.read_text(encoding="utf-8")
        if is_generated_file(text.splitlines()[:10]):
            continue
        dst = stage_root / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(text, encoding="utf-8")
        staged += 1
    return staged


def _scope_config(scope: str) -> tuple[str, int, str, str, str, str]:
    if scope == "tests":
        return ("test-cpd", TEST_MIN_TOKENS, "test", "rust", "Rust", "crates")
    if scope == "kernels":
        return ("kernels-cpd", MIN_TOKENS, "kernel", "cpp", "C++", "src/kernels")
    return ("rust-cpd", MIN_TOKENS, "prod", "rust", "Rust", "crates")


def run_pmd_cpd(stage_root: Path, staged_count: int, scope: str = "prod") -> int:
    label, min_tokens, kind, lang_arg, lang_name, subdir = _scope_config(scope)
    if staged_count == 0:
        print(
            f"OK [{label}]: 0 cross-file {lang_name} Type-2 clones "
            f"(pmd cpd, min-tokens={min_tokens}, 0 {kind} files)."
        )
        return 0
    cmd = [
        "pmd",
        "cpd",
        "--language",
        lang_arg,
        "--minimum-tokens",
        str(min_tokens),
        "--ignore-identifiers",
        "--ignore-literals",
        "--no-fail-on-error",
        "--no-fail-on-violation",
        "--dir",
        str(stage_root / subdir),
        "--format",
        "xml",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if not res.stdout.strip():
        sys.stderr.write(f"FAIL [{label}]: pmd cpd produced no XML output:\n{res.stderr}\n")
        return 1
    tree = ET.fromstring(res.stdout)
    cross_clones: list[tuple[int, int, list[tuple[str, int, int]]]] = []
    stage_resolved = stage_root.resolve()
    for dup in tree.iter():
        if not dup.tag.endswith("duplication"):
            continue
        occurrences: list[tuple[str, int, int]] = []
        for f in dup:
            if not f.tag.endswith("file"):
                continue
            rel = str(Path(f.attrib["path"]).resolve().relative_to(stage_resolved))
            occurrences.append((rel, int(f.attrib["line"]), int(f.attrib["endline"])))
        if len({path for path, _, _ in occurrences}) >= 2:
            cross_clones.append((int(dup.attrib["lines"]), int(dup.attrib["tokens"]), occurrences))

    if cross_clones:
        sys.stderr.write(
            f"FAIL [{label}]: found {len(cross_clones)} cross-file {lang_name} Type-2 clone(s) "
            f"(min-tokens={min_tokens}):\n"
        )
        for lines_cnt, tokens_cnt, occs in cross_clones:
            locs = ", ".join(f"{p}:{start}-{end}" for p, start, end in occs)
            sys.stderr.write(f"  - {lines_cnt} lines ({tokens_cnt} tokens): {locs}\n")
        return 1

    print(
        f"OK [{label}]: 0 cross-file {lang_name} Type-2 clones "
        f"(pmd cpd, min-tokens={min_tokens}, {staged_count} {kind} files)."
    )
    return 0


def run_jscpd(stage_root: Path, staged_count: int, scope: str = "prod") -> int:
    label, min_tokens, kind, lang_arg, lang_name, subdir = _scope_config(scope)
    if staged_count == 0:
        print(
            f"OK [{label}]: jscpd duplication 0.00% "
            f"(0 cross-file clones, min-tokens={min_tokens}, 0 {kind} files)."
        )
        return 0
    report_dir = stage_root / ".jscpd-report"
    threshold = "100" if scope in ("tests", "kernels") else str(JSCPD_MAX_PCT)
    cmd = [
        "jscpd",
        "--format",
        lang_arg,
        "--min-tokens",
        str(min_tokens),
        "--threshold",
        threshold,
        "--silent",
        "--reporters",
        "json",
        "--output",
        str(report_dir),
        str(stage_root / subdir),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    report_path = report_dir / "jscpd-report.json"
    if not report_path.exists():
        sys.stderr.write(
            f"FAIL [{label}]: jscpd failed (rc={res.returncode}):\n{res.stdout}{res.stderr}\n"
        )
        return 1
    data = json.loads(report_path.read_text(encoding="utf-8"))
    pct = float(data["statistics"]["total"]["percentage"])
    dups = data.get("duplicates", [])
    cross_dups = [d for d in dups if d["firstFile"]["name"] != d["secondFile"]["name"]]
    if scope in ("tests", "kernels"):
        if cross_dups:
            sys.stderr.write(
                f"FAIL [{label}]: found {len(cross_dups)} cross-file {lang_name} {kind} clone(s) "
                f"(min-tokens={min_tokens}).\n"
            )
            return 1
        print(
            f"OK [{label}]: 0 cross-file {lang_name} {kind} clones "
            f"(jscpd, min-tokens={min_tokens}, {staged_count} {kind} files)."
        )
        return 0
    if res.returncode != 0 or pct > JSCPD_MAX_PCT:
        sys.stderr.write(
            f"FAIL [{label}]: jscpd duplication {pct:.2f}% exceeds {JSCPD_MAX_PCT:.1f}% "
            f"({len(cross_dups)} cross-file, {len(dups)} total clones).\n"
        )
        return 1
    print(
        f"OK [{label}]: jscpd duplication {pct:.2f}% <= {JSCPD_MAX_PCT:.1f}% "
        f"({len(cross_dups)} cross-file clones, min-tokens={min_tokens}, {staged_count} {kind} files)."
    )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Check Rust and ESIMD C++ files for code duplication.")
    ap.add_argument("--tool", choices=("auto", "pmd", "jscpd"), default="auto")
    ap.add_argument("--scope", choices=("prod", "tests", "kernels"), default="prod")
    args = ap.parse_args()

    tool = args.tool
    if tool == "auto":
        if shutil.which("pmd"):
            tool = "pmd"
        elif shutil.which("jscpd"):
            tool = "jscpd"
        else:
            sys.stderr.write("No duplication tool found (expected `pmd` or `jscpd`).\n")
            return 2

    repo_root = Path.cwd().resolve()
    with tempfile.TemporaryDirectory(prefix="xedeek-cpd-") as tmp:
        stage_root = Path(tmp)
        if args.scope == "tests":
            staged_count = stage_test_rust(repo_root, stage_root)
        elif args.scope == "kernels":
            staged_count = stage_kernels_cpp(repo_root, stage_root)
        else:
            staged_count = stage_prod_rust(repo_root, stage_root)
        if tool == "pmd":
            return run_pmd_cpd(stage_root, staged_count, scope=args.scope)
        return run_jscpd(stage_root, staged_count, scope=args.scope)


if __name__ == "__main__":
    raise SystemExit(main())
