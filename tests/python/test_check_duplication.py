"""Unit tests for `scripts/check_duplication.py` lexical `#[cfg(test)]` stripping."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from types import ModuleType

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "check_duplication.py"


def _load_check_duplication() -> ModuleType:
    spec = importlib.util.spec_from_file_location("check_duplication", SCRIPT_PATH)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


_MOD = _load_check_duplication()


def test_strip_cfg_test_ignores_braces_in_comments_chars_and_raw_strings() -> None:
    source = (
        "pub fn before() -> usize {\n"
        "    1\n"
        "}\n"
        "\n"
        "#[cfg(test)]\n"
        "mod tests {\n"
        "    #[test]\n"
        "    fn lexical_edge_cases() {\n"
        "        // { unmatched open brace in line comment\n"
        "        /* } /* nested { */ block comment */\n"
        "        let open = '{';\n"
        "        let close = '}';\n"
        "        let escaped_quote = '\\'';\n"
        "        let unicode_brace = '\\u{7d}';\n"
        '        let raw_open = r#"{"#;\n'
        '        let raw_close = r##"}"##;\n'
        '        let byte_raw = br#"}"#;\n'
        '        let multiline_raw = r#"\n'
        "}\n"
        "}\n"
        '"#;\n'
        '        let lifetime: &\'static str = "}}";\n'
        "        let _ = (open, close, escaped_quote, unicode_brace, raw_open, raw_close, byte_raw, multiline_raw, lifetime);\n"
        "    }\n"
        "}\n"
        "\n"
        "pub fn after() -> usize {\n"
        "    2\n"
        "}\n"
    )

    stripped = _MOD.strip_cfg_test_blocks(source)
    orig_lines = source.splitlines()
    stripped_lines = stripped.splitlines()

    assert len(stripped_lines) == len(orig_lines)
    assert stripped_lines[0:3] == orig_lines[0:3]
    assert stripped_lines[4:25] == [""] * 21
    assert stripped_lines[26:29] == [
        "pub fn after() -> usize {",
        "    2",
        "}",
    ]


def test_strip_cfg_test_handles_doc_comment_semicolon_and_mod_decl() -> None:
    source = (
        "pub fn alpha() {}\n"
        "#[cfg(test)]\n"
        "/// doc comment with ; does not close early\n"
        "mod inline_tests {\n"
        "    #[test]\n"
        "    fn ok() {}\n"
        "}\n"
        "#[cfg(test)]\n"
        "mod external_tests;\n"
        "pub fn beta() {}\n"
    )

    stripped = _MOD.strip_cfg_test_blocks(source)
    stripped_lines = stripped.splitlines()

    assert len(stripped_lines) == 10
    assert stripped_lines[0] == "pub fn alpha() {}"
    assert stripped_lines[1:9] == [""] * 8
    assert stripped_lines[9] == "pub fn beta() {}"


def test_is_excluded_file_uses_generated_header_without_legacy_suffix() -> None:
    assert _MOD.is_excluded_file(Path("crates/foo/tests/integration.rs"), []) is True
    assert _MOD.is_excluded_file(Path("crates/foo/src/offline_tests.rs"), []) is True
    assert _MOD.is_excluded_file(Path("crates/foo/src/tests.rs"), []) is True
    assert (
        _MOD.is_excluded_file(
            Path("crates/xedeek-l0/src/pack/pod_abi.rs"),
            ["//! `@generated` by script"],
        )
        is True
    )
    assert (
        _MOD.is_excluded_file(
            Path("crates/xedeek-l0/src/pack/pod_abi_gen.rs"),
            ["//! Hand-written module without generated marker"],
        )
        is False
    )
    assert (
        _MOD.is_excluded_file(
            Path("crates/xedeek-core/src/config.rs"),
            ["//! Normal production module"],
        )
        is False
    )
