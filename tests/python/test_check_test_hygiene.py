"""Unit tests for `scripts/check_test_hygiene.py`."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "scripts" / "check_test_hygiene.py"


def _load_check_test_hygiene() -> ModuleType:
    spec = importlib.util.spec_from_file_location("check_test_hygiene", SCRIPT_PATH)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


_MOD = _load_check_test_hygiene()


def _rules_and_lines(rel: str, source: str) -> list[tuple[str, int]]:
    violations = _MOD.check_source(Path(rel), source)
    return [(v.rule, v.line) for v in violations]


def test_strip_rust_lexical_preserves_newlines_across_strings_comments_and_continuations() -> None:
    source = (
        'let a = "if match sleep() \\\n'
        'still in string";\n'
        'let b = r#"for while std::env::set_var("K", "V")\n'
        'inside raw"#;\n'
        "/* nested /* comment\n"
        "   if for */ still comment */\n"
        "// thread::sleep(d)\n"
        'let c: &\'static str = "ok";\n'
        "let ch = '}';\n"
        "let esc = '\\'';\n"
        "assert_eq!(ch, '}');\n"
    )

    stripped = _MOD.strip_rust_lexical(source)

    assert len(stripped) == len(source)
    assert stripped.count("\n") == source.count("\n")
    assert "sleep" not in stripped
    assert "set_var" not in stripped
    assert "match" not in stripped
    assert "&'static str" in stripped
    assert "assert_eq!(ch,    );" in stripped


def test_rule1_no_sleep_catches_qualified_and_imported_in_offline_tests() -> None:
    source = (
        "use std::thread::sleep;\n"
        "use std::time::Duration;\n"
        "\n"
        "fn helper() {\n"
        "    std::thread::sleep(Duration::from_millis(1));\n"
        "    tokio::time::sleep(Duration::from_millis(1));\n"
        "    sleep(Duration::from_millis(1));\n"
        "}\n"
        "\n"
        "#[test]\n"
        "fn offline_case() {\n"
        "    helper();\n"
        "    assert!(true);\n"
        "}\n"
    )

    assert _rules_and_lines("crates/xedeek-core/tests/unit.rs", source) == [
        ("no-sleep", 5),
        ("no-sleep", 6),
        ("no-sleep", 7),
    ]


def test_rule1_no_sleep_allows_ignored_tests_live_files_prod_code_and_strings() -> None:
    ignored_source = (
        '#[ignore = "slow"]\n'
        "#[test]\n"
        "fn slow_case() {\n"
        "    std::thread::sleep(std::time::Duration::from_millis(1));\n"
        "    assert!(true);\n"
        "}\n"
        "\n"
        "#[test]\n"
        "fn string_mention_only() {\n"
        '    let s = "tokio::time::sleep(1)";\n'
        "    assert!(!s.is_empty());\n"
        "}\n"
    )
    prod_source = (
        "pub fn wait_prod() {\n"
        "    std::thread::sleep(std::time::Duration::from_millis(1));\n"
        "}\n"
        "#[cfg(test)]\n"
        "mod tests {\n"
        "    #[test]\n"
        "    fn ok() {\n"
        "        assert_eq!(1, 1);\n"
        "    }\n"
        "}\n"
    )

    assert _rules_and_lines("crates/xedeek-core/tests/unit.rs", ignored_source) == []
    assert _rules_and_lines("crates/xedeek-engine/tests/dense_models_live.rs", ignored_source) == []
    assert _rules_and_lines("crates/xedeek-core/src/wait.rs", prod_source) == []


def test_rule2_no_env_mutation_catches_in_all_tests_including_live_and_ignored() -> None:
    source = (
        "#[test]\n"
        "#[ignore]\n"
        "fn mutate() {\n"
        '    std::env::set_var("A", "1");\n'
        '    env::remove_var("A");\n'
        '    set_var("B", "2");\n'
        "    assert!(true);\n"
        "}\n"
    )

    assert _rules_and_lines("crates/xedeek-gpu/tests/a770_live_zebin/core_ops.rs", source) == [
        ("no-env-mutation", 4),
        ("no-env-mutation", 5),
        ("no-env-mutation", 6),
    ]


def test_rule2_no_env_mutation_ignores_method_calls_and_prod_code() -> None:
    test_source = (
        "#[test]\n"
        "fn clean_env_builder() {\n"
        '    cmd.env_remove("A");\n'
        '    builder.set_var("A", "1");\n'
        "    assert!(true);\n"
        "}\n"
    )
    prod_source = (
        "pub fn init() {\n"
        '    std::env::set_var("A", "1");\n'
        "}\n"
        "#[cfg(test)]\n"
        "mod tests {\n"
        "    #[test]\n"
        "    fn ok() {\n"
        "        assert!(true);\n"
        "    }\n"
        "}\n"
    )

    assert _rules_and_lines("crates/xedeek-cli/tests/cli_integration.rs", test_source) == []
    assert _rules_and_lines("crates/xedeek-cli/src/main.rs", prod_source) == []


def test_rule3_no_test_control_flow_catches_branches_and_loops_in_offline_tests() -> None:
    source = (
        "#[tokio::test]\n"
        "async fn bad_control_flow() {\n"
        "    for x in 0..2 {\n"
        "        if x > 0 {\n"
        "            match x {\n"
        "                _ => assert!(true),\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    while false {}\n"
        "}\n"
    )

    assert _rules_and_lines("crates/xedeek-server/tests/e2e_server.rs", source) == [
        ("no-test-control-flow", 3),
        ("no-test-control-flow", 4),
        ("no-test-control-flow", 5),
        ("no-test-control-flow", 10),
    ]


def test_rule3_no_test_control_flow_exempts_helpers_ignored_and_live_files() -> None:
    source = (
        "fn verify_items(xs: &[usize]) {\n"
        "    for x in xs {\n"
        "        if *x > 0 {\n"
        "            assert!(*x < 100);\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "#[test]\n"
        "fn linear_test() {\n"
        "    verify_items(&[1, 2]);\n"
        "}\n"
        "\n"
        "#[test]\n"
        "#[ignore]\n"
        "fn ignored_loop() {\n"
        "    for x in 0..3 {\n"
        "        assert!(x < 3);\n"
        "    }\n"
        "}\n"
    )
    live_source = (
        "#[test]\nfn live_loop() {\n    for x in 0..3 {\n        assert!(x < 3);\n    }\n}\n"
    )

    assert _rules_and_lines("crates/xedeek-core/tests/unit.rs", source) == []
    assert _rules_and_lines("crates/xedeek-engine/tests/hybrid_moe_live.rs", live_source) == []
    assert _rules_and_lines("crates/xedeek-frontend/tests/chat_live.rs", live_source) == []


def test_rule4_max_test_lines_catches_120_and_allows_119_and_helpers() -> None:
    body_118 = "    let _ = 1;\n" * 117 + "    assert!(true);\n"
    fn_120 = "#[test]\nfn exactly_120() {\n" + body_118 + "}\n"

    body_117 = "    let _ = 1;\n" * 116 + "    assert!(true);\n"
    fn_119 = "#[test]\nfn exactly_119() {\n" + body_117 + "}\n"

    long_helper = "fn long_helper() {\n" + ("    let _ = 1;\n" * 130) + "}\n"

    assert _rules_and_lines("crates/xedeek-core/tests/unit.rs", fn_120) == [
        ("max-test-lines", 2),
    ]
    assert _rules_and_lines("crates/xedeek-core/tests/unit.rs", fn_119) == []
    assert _rules_and_lines("crates/xedeek-core/tests/unit.rs", long_helper) == []


def test_rule5_no_too_many_lines_allow_catches_test_files_and_cfg_test_modules() -> None:
    test_file = "#![allow(clippy::too_many_lines)]\n#[test]\nfn ok() {\n    assert!(true);\n}\n"
    cfg_above = (
        "pub fn prod() {}\n"
        "#[allow(clippy::too_many_lines)]\n"
        "#[cfg(test)]\n"
        "mod tests {\n"
        "    #[test]\n"
        "    fn ok() {\n"
        "        assert!(true);\n"
        "    }\n"
        "}\n"
    )
    cfg_below = (
        "pub fn prod() {}\n"
        "#[cfg(test)]\n"
        "#[allow(dead_code, clippy::too_many_lines)]\n"
        "mod tests {\n"
        "    #[test]\n"
        "    fn ok() {\n"
        "        assert!(true);\n"
        "    }\n"
        "}\n"
    )
    prod_allow = (
        "#![allow(clippy::too_many_lines)]\n"
        "pub fn prod() {}\n"
        "#[cfg(test)]\n"
        "mod tests {\n"
        "    #[test]\n"
        "    fn ok() {\n"
        "        assert!(true);\n"
        "    }\n"
        "}\n"
    )

    assert _rules_and_lines("crates/xedeek-core/tests/unit.rs", test_file) == [
        ("no-too-many-lines-allow", 1),
    ]
    assert _rules_and_lines("crates/xedeek-core/src/mod_a.rs", cfg_above) == [
        ("no-too-many-lines-allow", 2),
    ]
    assert _rules_and_lines("crates/xedeek-core/src/mod_b.rs", cfg_below) == [
        ("no-too-many-lines-allow", 3),
    ]
    assert _rules_and_lines("crates/xedeek-core/src/lib.rs", prod_allow) == []


def test_rule6_no_launches_matching_len_catches_in_any_test_code() -> None:
    source = (
        "#[test]\n"
        "fn count_check() {\n"
        '    assert_eq!(sink.launches_matching("rmsnorm").len(), 2);\n'
        "}\n"
    )
    clean_source = (
        "#[test]\n"
        "fn explicit_check() {\n"
        '    let launches = sink.launches_matching("rmsnorm");\n'
        "    assert!(!launches.is_empty());\n"
        "}\n"
    )

    assert _rules_and_lines("crates/xedeek-engine/src/models/foo/offline_tests.rs", source) == [
        ("no-launches-matching-len", 3),
    ]
    assert (
        _rules_and_lines("crates/xedeek-engine/src/models/foo/offline_tests.rs", clean_source) == []
    )


def test_rule7_no_assertion_free_test_catches_empty_runs() -> None:
    source = (
        "fn do_setup() {\n"
        "    let _ = 1 + 2;\n"
        "}\n"
        "\n"
        "#[test]\n"
        "fn smoke_without_assert() {\n"
        "    do_setup();\n"
        "}\n"
    )

    assert _rules_and_lines("crates/xedeek-core/tests/unit.rs", source) == [
        ("no-assertion-free-test", 6),
    ]


def test_rule7_no_assertion_free_test_accepts_direct_transitive_turbofish_and_exemptions() -> None:
    source = (
        "fn leaf_assert() {\n"
        "    assert_eq!(2 + 2, 4);\n"
        "}\n"
        "\n"
        "fn middle_runner() {\n"
        "    leaf_assert();\n"
        "}\n"
        "\n"
        "#[test]\n"
        "fn calls_transitive_helper() {\n"
        "    middle_runner();\n"
        "}\n"
        "\n"
        "#[test]\n"
        "fn calls_turbofish_assert_helper() {\n"
        "    assert_send_sync::<usize>();\n"
        "}\n"
        "\n"
        "#[test]\n"
        "fn calls_check_macro() {\n"
        "    check_run!(1, 2);\n"
        "}\n"
        "\n"
        "#[test]\n"
        "fn checks_unwrap_err() {\n"
        '    let _ = Err::<(), &str>("boom").unwrap_err();\n'
        "}\n"
        "\n"
        "#[test]\n"
        '#[should_panic(expected = "boom")]\n'
        "fn panics_as_expected() {\n"
        "    let _ = None::<usize>.unwrap();\n"
        "}\n"
        "\n"
        "#[test]\n"
        "fn returns_result() -> Result<(), String> {\n"
        "    Ok(())\n"
        "}\n"
        "\n"
        "proptest! {\n"
        "    #[test]\n"
        "    fn decode_never_panic_on_corrupt_bytes(x in 0u8..10u8) {\n"
        "        let _ = x;\n"
        "    }\n"
        "}\n"
    )

    assert _rules_and_lines("crates/xedeek-core/tests/unit.rs", source) == []


def test_rule8_no_spike_or_levers_test_rejects_under_tests_only() -> None:
    ok_test = "#[test]\nfn ok() {\n    assert!(true);\n}\n"

    assert _rules_and_lines("crates/xedeek-gpu/tests/a770_live_zebin/foo_spike.rs", ok_test) == [
        ("no-spike-or-levers-test", 1),
    ]
    assert _rules_and_lines("crates/xedeek-gpu/tests/xe_direct_levers.rs", ok_test) == [
        ("no-spike-or-levers-test", 1),
    ]
    assert _rules_and_lines("crates/xedeek-gpu/tests/foo_spike_extra.rs", ok_test) == [
        ("no-spike-or-levers-test", 1),
    ]
    assert _rules_and_lines("crates/xedeek-gpu/tests/xe_direct_live.rs", ok_test) == []


def test_rule9_max_any_test_lines_enforces_150_on_live_and_ignored_tests() -> None:
    body_149 = "    let _ = 1;\n" * 148 + "    assert!(true);\n"
    fn_151_ignored = '#[test]\n#[ignore = "gpu"]\nfn too_long_ignored() {\n' + body_149 + "}\n"

    body_148 = "    let _ = 1;\n" * 147 + "    assert!(true);\n"
    fn_150_ignored = '#[test]\n#[ignore = "gpu"]\nfn exact_150_ignored() {\n' + body_148 + "}\n"

    fn_151_live = "#[test]\nfn too_long_live() {\n" + body_149 + "}\n"
    fn_150_live = "#[test]\nfn exact_150_live() {\n" + body_148 + "}\n"

    assert _rules_and_lines("crates/xedeek-core/tests/unit.rs", fn_151_ignored) == [
        ("max-any-test-lines", 3),
    ]
    assert _rules_and_lines("crates/xedeek-core/tests/unit.rs", fn_150_ignored) == []
    assert _rules_and_lines("crates/xedeek-gpu/tests/a770_live_zebin/core_ops.rs", fn_151_live) == [
        ("max-any-test-lines", 2),
    ]
    assert (
        _rules_and_lines("crates/xedeek-gpu/tests/a770_live_zebin/core_ops.rs", fn_150_live) == []
    )
