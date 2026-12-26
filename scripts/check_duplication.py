#!/usr/bin/env python3
"""Offline anti-regression guard for cross-file production Rust duplication.

Supports PMD CPD (zero cross-file Type-2 clones at >=100 tokens, ignoring
identifiers and literals) and jscpd (<=1.0% duplication across staged
production Rust sources). Test files, `@generated` files, and inline
`#[cfg(test)]` blocks are stripped before scanning while preserving line
numbers for accurate diagnostics.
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

CFG_TEST_RE = re.compile(r"^\s*#\[cfg\(test\)\]")
MIN_TOKENS = 100
JSCPD_MAX_PCT = 1.0


def is_excluded_file(rel: Path, head_lines: list[str]) -> bool:
    parts = rel.parts
    if "tests" in parts or rel.name == "tests.rs" or rel.name.endswith("_tests.rs"):
        return True
    if rel.name.endswith("pod_abi_gen.rs"):
        return True
    return any("@generated" in line for line in head_lines[:10])


def strip_cfg_test_blocks(source: str) -> str:
    """Blank out `#[cfg(test)]` items while preserving 1-based line numbers."""
    lines = source.splitlines(keepends=True)
    out: list[str] = []
    i = 0
    n = len(lines)
    while i < n:
        if not CFG_TEST_RE.match(lines[i]):
            out.append(lines[i])
            i += 1
            continue
        # Blank the #[cfg(test)] attribute and any stacked attributes/doc comments,
        # then skip until the item's matching closing brace or terminating ';'.
        depth = 0
        seen_brace = False
        while i < n:
            line = lines[i]
            out.append("\n" if line.endswith("\n") else "")
            in_str = False
            escape = False
            for ch in line:
                if escape:
                    escape = False
                    continue
                if ch == "\\" and in_str:
                    escape = True
                    continue
                if ch == '"':
                    in_str = not in_str
                    continue
                if in_str:
                    continue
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
            i += 1
            if (seen_brace and depth <= 0) or (not seen_brace and depth < 0):
                break
    return "".join(out)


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


def run_pmd_cpd(stage_root: Path, staged_count: int) -> int:
    cmd = [
        "pmd",
        "cpd",
        "--language",
        "rust",
        "--minimum-tokens",
        str(MIN_TOKENS),
        "--ignore-identifiers",
        "--ignore-literals",
        "--no-fail-on-error",
        "--no-fail-on-violation",
        "--skip-lexical-errors",
        "--dir",
        str(stage_root / "crates"),
        "--format",
        "xml",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    if not res.stdout.strip():
        sys.stderr.write(f"FAIL [rust-cpd]: pmd cpd produced no XML output:\n{res.stderr}\n")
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
            f"FAIL [rust-cpd]: found {len(cross_clones)} cross-file Rust Type-2 clone(s) "
            f"(min-tokens={MIN_TOKENS}):\n"
        )
        for lines_cnt, tokens_cnt, occs in cross_clones:
            locs = ", ".join(f"{p}:{start}-{end}" for p, start, end in occs)
            sys.stderr.write(f"  - {lines_cnt} lines ({tokens_cnt} tokens): {locs}\n")
        return 1

    print(
        f"OK [rust-cpd]: 0 cross-file Rust Type-2 clones "
        f"(pmd cpd, min-tokens={MIN_TOKENS}, {staged_count} prod files)."
    )
    return 0


def run_jscpd(stage_root: Path, staged_count: int) -> int:
    report_dir = stage_root / ".jscpd-report"
    cmd = [
        "jscpd",
        "--format",
        "rust",
        "--min-tokens",
        str(MIN_TOKENS),
        "--threshold",
        str(JSCPD_MAX_PCT),
        "--silent",
        "--reporters",
        "json",
        "--output",
        str(report_dir),
        str(stage_root / "crates"),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    report_path = report_dir / "jscpd-report.json"
    if not report_path.exists():
        sys.stderr.write(
            f"FAIL [rust-cpd]: jscpd failed (rc={res.returncode}):\n{res.stdout}{res.stderr}\n"
        )
        return 1
    data = json.loads(report_path.read_text(encoding="utf-8"))
    pct = float(data["statistics"]["total"]["percentage"])
    dups = data.get("duplicates", [])
    cross_dups = [d for d in dups if d["firstFile"]["name"] != d["secondFile"]["name"]]
    if res.returncode != 0 or pct > JSCPD_MAX_PCT:
        sys.stderr.write(
            f"FAIL [rust-cpd]: jscpd duplication {pct:.2f}% exceeds {JSCPD_MAX_PCT:.1f}% "
            f"({len(cross_dups)} cross-file, {len(dups)} total clones).\n"
        )
        return 1
    print(
        f"OK [rust-cpd]: jscpd duplication {pct:.2f}% <= {JSCPD_MAX_PCT:.1f}% "
        f"({len(cross_dups)} cross-file clones, min-tokens={MIN_TOKENS}, {staged_count} prod files)."
    )
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description="Check production Rust files for code duplication.")
    ap.add_argument("--tool", choices=("auto", "pmd", "jscpd"), default="auto")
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
        staged_count = stage_prod_rust(repo_root, stage_root)
        if tool == "pmd":
            return run_pmd_cpd(stage_root, staged_count)
        return run_jscpd(stage_root, staged_count)


if __name__ == "__main__":
    raise SystemExit(main())
