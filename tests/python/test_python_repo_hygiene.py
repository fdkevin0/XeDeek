"""Static hygiene guards for Python dev/eval tooling, golden oracles, and test trees."""

from __future__ import annotations

import re
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
TOOLS_DIR = REPO_ROOT / "tools"
TESTS_DIR = REPO_ROOT / "tests" / "python"


def _python_files(root: Path) -> list[Path]:
    return sorted(p for p in root.rglob("*.py") if "__pycache__" not in p.parts)


def _find_matches(files: list[Path], pattern: str) -> list[str]:
    regex = re.compile(pattern)
    return [
        f"{path.relative_to(REPO_ROOT)}:{lineno}: {line.strip()}"
        for path in files
        for lineno, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1)
        if regex.search(line)
    ]


def test_no_personal_home_paths_in_python_sources() -> None:
    files = _python_files(TOOLS_DIR) + [
        p for p in _python_files(TESTS_DIR) if p.name != Path(__file__).name
    ]
    hits = _find_matches(files, r"(/home/|/Users/|/root/)")
    assert hits == []


def test_no_default_third_party_mirrors_in_tools() -> None:
    hits = _find_matches(_python_files(TOOLS_DIR), r"hf-mirror\.com")
    assert hits == []


def test_no_sys_path_mutations_in_tools_or_tests() -> None:
    files = _python_files(TOOLS_DIR) + [
        p for p in _python_files(TESTS_DIR) if p.name != Path(__file__).name
    ]
    hits = _find_matches(files, r"sys\.path\.(insert|append)\(")
    assert hits == []


def test_no_stale_cpp_or_retired_converter_references_in_tools() -> None:
    hits = _find_matches(
        _python_files(TOOLS_DIR),
        r"(src/common/|xedeek_tools|qualify_server\.py|convert_qwen38_flash_next\.py|_q3a_synth|\.q3a\b|\.q3p\b|xedeek convert)",
    )
    assert hits == []
