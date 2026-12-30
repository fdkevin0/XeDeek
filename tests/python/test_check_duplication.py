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
            Path("crates/xedeek-gpu/src/pack/pod_abi.rs"),
            ["//! `@generated` by script"],
        )
        is True
    )
    assert (
        _MOD.is_excluded_file(
            Path("crates/xedeek-gpu/src/pack/pod_abi_gen.rs"),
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


def test_extract_cfg_test_blocks_is_line_preserving_inverse_of_strip() -> None:
    source = (
        "pub fn alpha() -> usize {\n"
        "    1\n"
        "}\n"
        "\n"
        "#[cfg(test)]\n"
        "mod tests {\n"
        "    #[test]\n"
        "    fn ok() {\n"
        "        assert_eq!(1, 1);\n"
        "    }\n"
        "}\n"
        "\n"
        '#[cfg(all(test, target_os = "linux"))]\n'
        "mod linux_tests {\n"
        "    #[test]\n"
        "    fn linux_ok() {}\n"
        "}\n"
        "pub fn beta() -> usize {\n"
        "    2\n"
        "}\n"
    )

    extracted = _MOD.extract_cfg_test_blocks(source)
    stripped = _MOD.strip_cfg_test_blocks(source)
    orig_lines = source.splitlines()
    ext_lines = extracted.splitlines()
    str_lines = stripped.splitlines()

    assert len(ext_lines) == len(orig_lines)
    assert ext_lines[0:4] == ["", "", "", ""]
    assert ext_lines[4:11] == orig_lines[4:11]
    assert ext_lines[11] == ""
    assert ext_lines[12:17] == orig_lines[12:17]
    assert ext_lines[17:20] == ["", "", ""]
    assert str_lines[0:3] == orig_lines[0:3]
    assert str_lines[4:17] == [""] * 13
    assert str_lines[17:20] == orig_lines[17:20]


def test_stage_test_rust_stages_test_files_and_cfg_test_blocks_skipping_generated(
    tmp_path: Path,
) -> None:
    repo = tmp_path / "repo"
    stage = tmp_path / "stage"

    prod_only = repo / "crates" / "demo" / "src" / "pure.rs"
    prod_only.parent.mkdir(parents=True)
    prod_only.write_text("pub fn pure() -> usize { 42 }\n", encoding="utf-8")

    mixed = repo / "crates" / "demo" / "src" / "mixed.rs"
    mixed.write_text(
        "pub fn prod() -> usize { 1 }\n#[cfg(test)]\nmod tests {\n    fn helper() {}\n}\n",
        encoding="utf-8",
    )

    unit_file = repo / "crates" / "demo" / "src" / "foo_tests.rs"
    unit_file.write_text("#[test]\nfn unit_case() {}\n", encoding="utf-8")

    integ_file = repo / "crates" / "demo" / "tests" / "integ.rs"
    integ_file.parent.mkdir(parents=True)
    integ_file.write_text("#[test]\nfn integ_case() {}\n", encoding="utf-8")

    gen_file = repo / "crates" / "demo" / "tests" / "gen.rs"
    gen_file.write_text("//! @generated\n#[test]\nfn ignored_gen() {}\n", encoding="utf-8")

    staged_count = _MOD.stage_test_rust(repo, stage)

    assert staged_count == 3
    assert not (stage / "crates" / "demo" / "src" / "pure.rs").exists()
    assert not (stage / "crates" / "demo" / "tests" / "gen.rs").exists()
    assert (stage / "crates" / "demo" / "src" / "mixed.rs").read_text(encoding="utf-8") == (
        "\n#[cfg(test)]\nmod tests {\n    fn helper() {}\n}\n"
    )
    assert (stage / "crates" / "demo" / "src" / "foo_tests.rs").read_text(encoding="utf-8") == (
        "#[test]\nfn unit_case() {}\n"
    )
    assert (stage / "crates" / "demo" / "tests" / "integ.rs").read_text(encoding="utf-8") == (
        "#[test]\nfn integ_case() {}\n"
    )


def test_stage_kernels_cpp_stages_cpp_and_hpp_skipping_generated(tmp_path: Path) -> None:
    repo = tmp_path / "repo"
    stage = tmp_path / "stage"
    kdir = repo / "src" / "kernels"
    kdir.mkdir(parents=True)

    (kdir / "esimd_a.cpp").write_text("void a() {}\n", encoding="utf-8")
    (kdir / "esimd_common.hpp").write_text("#pragma once\nvoid b() {}\n", encoding="utf-8")
    (kdir / "esimd_pod_abi_gen.hpp").write_text(
        "#pragma once\n// @generated by script\nstruct S {};\n",
        encoding="utf-8",
    )
    (kdir / "pod_abi.toml").write_text("version = 1\n", encoding="utf-8")

    staged_count = _MOD.stage_kernels_cpp(repo, stage)

    assert staged_count == 2
    assert (stage / "src" / "kernels" / "esimd_a.cpp").read_text(
        encoding="utf-8"
    ) == "void a() {}\n"
    assert (stage / "src" / "kernels" / "esimd_common.hpp").read_text(encoding="utf-8") == (
        "#pragma once\nvoid b() {}\n"
    )
    assert not (stage / "src" / "kernels" / "esimd_pod_abi_gen.hpp").exists()
    assert not (stage / "src" / "kernels" / "pod_abi.toml").exists()
