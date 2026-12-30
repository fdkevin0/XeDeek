#!/usr/bin/env python3
"""Offline anti-regression guard for Rust test hygiene across XeDeek crates.

Enforces nine rules using lexical Rust stripping (comments, normal/byte/c
strings, raw strings, and char literals) while preserving exact 1-based line
numbers:
1. No `thread::sleep` / `tokio::time::sleep` in offline tests (helpers & bodies,
   skipping `#[ignore]` tests and live test binaries).
2. No `env::set_var` / `env::remove_var` in any test code.
3. No `for`/`while`/`if`/`match` directly inside offline `#[test]` /
   `#[tokio::test]` bodies (helpers, `#[ignore]`, and live binaries exempt).
4. No offline `#[test]` / `#[tokio::test]` function >= 120 lines (`fn` line
   through closing `}` inclusive).
5. No test-file top-level `#![allow(clippy::too_many_lines)]` or
   `#[allow(...clippy::too_many_lines...)]` on `#[cfg(test)]` modules.
6. No `launches_matching(...).len()` in any test code.
7. No assertion-free offline `#[test]` / `#[tokio::test]` (exempting
   `#[should_panic]`, value-returning `->` tests, and `never_panic` proptest
   fuzzers; checking direct assertions and transitive same-file helper calls).
8. No `*_spike*` or `*_levers*` test files under `tests/`.
9. Hard upper bound of <= 150 lines on every `#[test]` / `#[tokio::test]`
   function across the entire repo (including live and `#[ignore]` tests).
"""

from __future__ import annotations

import argparse
import bisect
import re
import sys
from dataclasses import dataclass
from pathlib import Path

MAX_TEST_LINES = 120
MAX_ANY_TEST_LINES = 150
SPIKE_OR_LEVERS_RE = re.compile(r"_(?:spike|levers)")

CFG_TEST_ATTR_RE = re.compile(r"#\[\s*cfg\(\s*(?:test|all\([^)]*\btest\b[^)]*\))\s*\)\s*\]")
TEST_ATTR_RE = re.compile(r"#\[\s*(?:test|tokio::test(?:\s*\([^]]*\))?)\s*\]")
IGNORE_ATTR_RE = re.compile(r"#\[\s*ignore\b[^]]*\]")
SHOULD_PANIC_ATTR_RE = re.compile(r"#\[\s*should_panic\b[^]]*\]")
INNER_TOO_MANY_LINES_RE = re.compile(r"#!\s*\[\s*allow\s*\([^)]*clippy::too_many_lines")
OUTER_TOO_MANY_LINES_RE = re.compile(r"#\s*\[\s*allow\s*\([^)]*clippy::too_many_lines")

SLEEP_QUALIFIED_RE = re.compile(r"\b(?:(?:std::)?thread::sleep|(?:tokio::)?time::sleep)\s*\(")
SLEEP_IMPORT_RE = re.compile(r"\buse\b[^;]*::\s*(?:\{[^}]*\bsleep\b|sleep\b)")
SLEEP_BARE_RE = re.compile(r"(?<!\.)\bsleep\s*\(")
ENV_MUTATION_RE = re.compile(r"(?<!\.)\b(?:(?:std::)?env::)?(?:set_var|remove_var)\s*\(")
CONTROL_FLOW_RE = re.compile(r"\b(?:for|while|if|match)\b")
LAUNCHES_LEN_RE = re.compile(r"\blaunches_matching\s*\([^)]*\)\s*\.len\s*\(\s*\)")

DIRECT_ASSERT_MACRO_RE = re.compile(
    r"\b(?:assert|assert_eq|assert_ne|assert_matches|"
    r"debug_assert|debug_assert_eq|debug_assert_ne|"
    r"prop_assert|prop_assert_eq|prop_assert_ne|"
    r"panic|unreachable)\s*!"
)
UNWRAP_ERR_RE = re.compile(r"\.unwrap_err\s*\(")
ASSERT_HELPER_CALL_RE = re.compile(
    r"\b(?:assert_[A-Za-z0-9_]*|check_[A-Za-z0-9_]*|verify_[A-Za-z0-9_]*|"
    r"validate_[A-Za-z0-9_]*|expect_[A-Za-z0-9_]*|require_[A-Za-z0-9_]*|"
    r"ensure_[A-Za-z0-9_]*|approx[A-Za-z0-9_]*|eq_[A-Za-z0-9_]*)"
    r"(?:!|::<[^>]+>)?\s*\("
)
CALL_IDENT_RE = re.compile(r"\b([A-Za-z_][A-Za-z0-9_]*)(?:::<[^>]+>)?\s*\(")
IDENT_RE = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")

FN_QUALIFIERS = frozenset({"pub", "default", "const", "async", "unsafe", "extern"})


@dataclass(frozen=True)
class Violation:
    rule: str
    path: str
    line: int
    message: str


@dataclass(frozen=True)
class ParsedFn:
    name: str
    fn_pos: int
    body_start: int
    body_end: int
    start_line: int
    end_line: int
    header: str
    body: str
    attrs: str
    is_test: bool
    is_ignored: bool
    is_should_panic: bool
    has_return_type: bool


def is_test_file(rel: Path) -> bool:
    parts = rel.parts
    return "tests" in parts or rel.name == "tests.rs" or rel.name.endswith("_tests.rs")


def is_generated_file(source: str) -> bool:
    return any("@generated" in line for line in source.splitlines()[:10])


def is_live_test_file(rel: Path) -> bool:
    """Mirror `scripts/check.sh:collect_offline_integration_tests` + live test binaries."""
    parts = rel.parts
    if len(parts) < 4 or parts[0] != "crates" or parts[2] != "tests":
        return False
    crate, entry = parts[1], parts[3]
    if crate == "xedeek-engine":
        return entry not in ("prep_unit", "kv_unit", "policy_unit", "dst_scheduler.rs", "common")
    if crate == "xedeek-gpu":
        return entry == "a770_live_zebin"
    if crate == "xedeek-frontend":
        return entry in ("vision_golden_parity.rs", "chat_live.rs")
    return False


def _is_ident_char(ch: str) -> bool:
    return ch.isalnum() or ch == "_"


def _try_raw_string_start(source: str, pos: int) -> tuple[int, int] | None:
    """If `source[pos:]` starts `r#*"`, `br#*"`, or `cr#*"`, return `(hashes, after_quote)`."""
    n = len(source)
    if pos > 0 and _is_ident_char(source[pos - 1]):
        return None
    start = pos
    if source[start] in ("b", "c") and start + 1 < n and source[start + 1] == "r":
        start += 1
    if source[start] != "r":
        return None
    k = start + 1
    while k < n and source[k] == "#":
        k += 1
    if k < n and source[k] == '"':
        return (k - (start + 1), k + 1)
    return None


def _try_char_literal_end(source: str, pos: int) -> int | None:
    """If `source[pos:]` starts a Rust char/byte literal (not a lifetime), return end index."""
    n = len(source)
    start = pos
    if source[start] == "b" and start + 1 < n and source[start + 1] == "'":
        if pos > 0 and _is_ident_char(source[pos - 1]):
            return None
        start += 1
    if source[start] != "'" or start + 1 >= n:
        return None
    if source[start + 1] == "\\":
        # Escaped char literal: '\'', '\\', '\n', '\x7b', '\u{7b}'.
        k = start + 3
        while k < n and source[k] not in ("'", "\n"):
            k += 1
        return k + 1 if k < n and source[k] == "'" else None
    if start + 2 < n and source[start + 1] not in ("'", "\n") and source[start + 2] == "'":
        return start + 3
    return None


def strip_rust_lexical(source: str) -> str:
    """Replace Rust comments, strings, raw strings, and char literals with spaces.

    Preserves exact string length and all newline positions so 1-based line
    numbers and character offsets stay aligned with `source`.
    """
    n = len(source)
    out = [" "] * n
    i = 0
    while i < n:
        ch = source[i]
        # Line comment.
        if ch == "/" and i + 1 < n and source[i + 1] == "/":
            i += 2
            while i < n and source[i] != "\n":
                i += 1
            continue
        # Nested block comment.
        if ch == "/" and i + 1 < n and source[i + 1] == "*":
            depth = 1
            i += 2
            while i < n and depth > 0:
                if source[i] == "\n":
                    out[i] = "\n"
                    i += 1
                elif source[i : i + 2] == "/*":
                    depth += 1
                    i += 2
                elif source[i : i + 2] == "*/":
                    depth -= 1
                    i += 2
                else:
                    i += 1
            continue
        # Raw string literal: r#*"..."#*, br#*"..."#*, cr#*"..."#*.
        if ch in ("r", "b", "c"):
            raw = _try_raw_string_start(source, i)
            if raw is not None:
                hashes, i = raw
                closing = '"' + "#" * hashes
                close_len = len(closing)
                while i < n:
                    if source[i] == "\n":
                        out[i] = "\n"
                        i += 1
                    elif source[i : i + close_len] == closing:
                        i += close_len
                        break
                    else:
                        i += 1
                continue
        # Normal / byte / c string literal: "...", b"...", c"...".
        if ch == '"' or (
            ch in ("b", "c")
            and i + 1 < n
            and source[i + 1] == '"'
            and (i == 0 or not _is_ident_char(source[i - 1]))
        ):
            i += 1 if ch == '"' else 2
            while i < n:
                c = source[i]
                if c == "\n":
                    out[i] = "\n"
                    i += 1
                elif c == "\\":
                    i += 1
                    if i < n:
                        # Preserve newline even on trailing `\` line continuation.
                        if source[i] == "\n":
                            out[i] = "\n"
                        i += 1
                elif c == '"':
                    i += 1
                    break
                else:
                    i += 1
            continue
        # Char / byte literal (not a lifetime).
        if ch == "'" or (ch == "b" and i + 1 < n and source[i + 1] == "'"):
            char_end = _try_char_literal_end(source, i)
            if char_end is not None:
                i = char_end
                continue
        out[i] = ch
        i += 1
    return "".join(out)


def _build_line_starts(text: str) -> list[int]:
    starts = [0]
    pos = text.find("\n")
    while pos != -1:
        starts.append(pos + 1)
        pos = text.find("\n", pos + 1)
    return starts


def _line_of(line_starts: list[int], offset: int) -> int:
    return bisect.bisect_right(line_starts, offset)


def _match_balanced(text: str, open_pos: int, open_ch: str, close_ch: str) -> int:
    """Return index of matching `close_ch` for `text[open_pos] == open_ch`, or `len(text) - 1`."""
    depth = 0
    n = len(text)
    i = open_pos
    while i < n:
        ch = text[i]
        if ch == open_ch:
            depth += 1
        elif ch == close_ch:
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return n - 1


def _skip_ws(text: str, pos: int, end: int) -> int:
    while pos < end and text[pos].isspace():
        pos += 1
    return pos


def _blank_spans(text: str, spans: list[tuple[int, int]], keep_spans: bool) -> str:
    """Keep or blank out `[start, end)` ranges while preserving exact newlines and offsets."""
    if not spans:
        return text if not keep_spans else "".join("\n" if ch == "\n" else " " for ch in text)
    chars = list(text)
    n = len(chars)
    if keep_spans:
        keep = [False] * n
        for start, end in spans:
            for idx in range(max(0, start), min(n, end)):
                keep[idx] = True
        for idx in range(n):
            if not keep[idx] and chars[idx] != "\n":
                chars[idx] = " "
    else:
        for start, end in spans:
            for idx in range(max(0, start), min(n, end)):
                if chars[idx] != "\n":
                    chars[idx] = " "
    return "".join(chars)


def _find_cfg_test_spans(stripped: str) -> tuple[list[tuple[int, int]], list[tuple[int, str]]]:
    """Return `(item_spans, cfg_test_attr_blocks)` for `#[cfg(test)]` items in `stripped`.

    Each entry in `cfg_test_attr_blocks` is `(offset, full_attr_block_text)` covering
    both outer attributes immediately preceding and following `#[cfg(test)]`.
    """
    n = len(stripped)
    item_spans: list[tuple[int, int]] = []
    attr_blocks: list[tuple[int, str]] = []
    pos = 0
    while pos < n:
        pos = _skip_ws(stripped, pos, n)
        if pos >= n:
            break
        if stripped[pos : pos + 2] == "#[":
            # Collect contiguous outer attributes.
            attrs_start = pos
            attrs_list: list[tuple[int, int]] = []
            while pos < n and stripped[pos : pos + 2] == "#[":
                close = _match_balanced(stripped, pos + 1, "[", "]")
                attrs_list.append((pos, close + 1))
                pos = _skip_ws(stripped, close + 1, n)
            block_text = stripped[attrs_start:pos]
            if CFG_TEST_ATTR_RE.search(block_text):
                attr_blocks.append((attrs_start, block_text))
                # Consume item until matching `{ ... }` or terminating `;`.
                scan = pos
                while scan < n:
                    ch = stripped[scan]
                    if ch == "{":
                        end = _match_balanced(stripped, scan, "{", "}") + 1
                        item_spans.append((attrs_start, end))
                        pos = end
                        break
                    if ch == ";":
                        item_spans.append((attrs_start, scan + 1))
                        pos = scan + 1
                        break
                    scan += 1
                else:
                    item_spans.append((attrs_start, n))
                    pos = n
            continue
        if stripped[pos] == "{":
            pos = _match_balanced(stripped, pos, "{", "}") + 1
            continue
        pos += 1
    return item_spans, attr_blocks


def _parse_scope_functions(
    text: str,
    start: int,
    end: int,
    line_starts: list[int],
    out: list[ParsedFn],
) -> None:
    """Recursively collect `fn` items inside `[start, end)` of lexically stripped Rust code."""
    pos = start
    pending_attrs: list[str] = []
    while pos < end:
        pos = _skip_ws(text, pos, end)
        if pos >= end:
            break
        ch = text[pos]
        # Inner attribute `#![...]` does not attach to a following item.
        if text[pos : pos + 3] == "#![":
            close = _match_balanced(text, pos + 2, "[", "]")
            pos = close + 1
            continue
        # Outer attribute `#[...]`.
        if text[pos : pos + 2] == "#[":
            close = _match_balanced(text, pos + 1, "[", "]")
            pending_attrs.append(text[pos : close + 1])
            pos = close + 1
            continue
        if ch == ";":
            pending_attrs.clear()
            pos += 1
            continue
        if ch == "{":
            close = _match_balanced(text, pos, "{", "}")
            pending_attrs.clear()
            pos = close + 1
            continue

        m = IDENT_RE.match(text, pos, end)
        if m is None:
            pos += 1
            continue
        ident = m.group(0)
        next_pos = _skip_ws(text, m.end(), end)

        if ident == "macro_rules" and next_pos < end and text[next_pos] == "!":
            pending_attrs.clear()
            pos = _skip_ws(text, next_pos + 1, end)
            name_m = IDENT_RE.match(text, pos, end)
            if name_m:
                pos = _skip_ws(text, name_m.end(), end)
            if pos < end and text[pos] in ("{", "(", "["):
                close_map = {"{": "}", "(": ")", "[": "]"}
                pos = _match_balanced(text, pos, text[pos], close_map[text[pos]]) + 1
            continue

        if ident == "proptest" and next_pos < end and text[next_pos] == "!":
            pending_attrs.clear()
            brace = _skip_ws(text, next_pos + 1, end)
            if brace < end and text[brace] == "{":
                close = _match_balanced(text, brace, "{", "}")
                _parse_scope_functions(text, brace + 1, close, line_starts, out)
                pos = close + 1
            else:
                pos = next_pos + 1
            continue

        if ident in FN_QUALIFIERS:
            pos = next_pos
            if ident == "pub" and pos < end and text[pos] == "(":
                pos = _match_balanced(text, pos, "(", ")") + 1
            continue

        if ident == "mod":
            pending_attrs.clear()
            name_m = IDENT_RE.match(text, next_pos, end)
            scan = _skip_ws(text, name_m.end() if name_m else next_pos, end)
            if scan < end and text[scan] == "{":
                close = _match_balanced(text, scan, "{", "}")
                _parse_scope_functions(text, scan + 1, close, line_starts, out)
                pos = close + 1
            elif scan < end and text[scan] == ";":
                pos = scan + 1
            else:
                pos = scan
            continue

        if ident == "impl":
            pending_attrs.clear()
            scan = next_pos
            while scan < end and text[scan] != "{":
                if text[scan] in ("(", "["):
                    close_map = {"(": ")", "[": "]"}
                    scan = _match_balanced(text, scan, text[scan], close_map[text[scan]]) + 1
                else:
                    scan += 1
            if scan < end and text[scan] == "{":
                close = _match_balanced(text, scan, "{", "}")
                _parse_scope_functions(text, scan + 1, close, line_starts, out)
                pos = close + 1
            else:
                pos = scan
            continue

        if ident == "fn":
            fn_pos = pos
            attrs_text = "\n".join(pending_attrs)
            pending_attrs.clear()
            name_m = IDENT_RE.match(text, next_pos, end)
            if name_m is None:
                pos = next_pos
                continue
            fn_name = name_m.group(0)
            scan = _skip_ws(text, name_m.end(), end)
            # Skip optional generic parameter list `<...>`.
            if scan < end and text[scan] == "<":
                scan = _match_balanced(text, scan, "<", ">") + 1
                scan = _skip_ws(text, scan, end)
            # Match parameter list `(...)`.
            if scan >= end or text[scan] != "(":
                pos = scan
                continue
            param_end = _match_balanced(text, scan, "(", ")") + 1
            # Scan return type & where clause until `{` or `;`.
            sig_scan = param_end
            body_start = -1
            while sig_scan < end:
                sc = text[sig_scan]
                if sc == "{":
                    body_start = sig_scan
                    break
                if sc == ";":
                    break
                if sc in ("(", "["):
                    close_map = {"(": ")", "[": "]"}
                    sig_scan = _match_balanced(text, sig_scan, sc, close_map[sc]) + 1
                else:
                    sig_scan += 1
            if body_start == -1:
                pos = sig_scan + 1
                continue
            body_end = _match_balanced(text, body_start, "{", "}")
            header = text[param_end:body_start]
            body = text[body_start + 1 : body_end]
            out.append(
                ParsedFn(
                    name=fn_name,
                    fn_pos=fn_pos,
                    body_start=body_start,
                    body_end=body_end,
                    start_line=_line_of(line_starts, fn_pos),
                    end_line=_line_of(line_starts, body_end),
                    header=header,
                    body=body,
                    attrs=attrs_text,
                    is_test=bool(TEST_ATTR_RE.search(attrs_text)),
                    is_ignored=bool(IGNORE_ATTR_RE.search(attrs_text)),
                    is_should_panic=bool(SHOULD_PANIC_ATTR_RE.search(attrs_text)),
                    has_return_type="->" in header,
                )
            )
            pos = body_end + 1
            continue

        # Any other top-level item (`use`, `const`, `static`, `struct`, `enum`, `trait`, macro call).
        pending_attrs.clear()
        scan = next_pos
        if scan < end and text[scan] == "!":
            # Macro invocation `foo!(...)`, `foo![...]`, `foo!{...}`.
            scan = _skip_ws(text, scan + 1, end)
            if scan < end and text[scan] in ("{", "(", "["):
                close_map = {"{": "}", "(": ")", "[": "]"}
                scan = _match_balanced(text, scan, text[scan], close_map[text[scan]]) + 1
            pos = scan
            continue
        while scan < end:
            sc = text[scan]
            if sc == ";":
                scan += 1
                break
            if sc == "{":
                scan = _match_balanced(text, scan, "{", "}") + 1
                break
            if sc in ("(", "["):
                close_map = {"(": ")", "[": "]"}
                scan = _match_balanced(text, scan, sc, close_map[sc]) + 1
            else:
                scan += 1
        pos = scan


def parse_functions(stripped_test_text: str) -> list[ParsedFn]:
    line_starts = _build_line_starts(stripped_test_text)
    out: list[ParsedFn] = []
    _parse_scope_functions(stripped_test_text, 0, len(stripped_test_text), line_starts, out)
    return out


def _has_direct_assertion(body: str) -> bool:
    return bool(
        DIRECT_ASSERT_MACRO_RE.search(body)
        or UNWRAP_ERR_RE.search(body)
        or ASSERT_HELPER_CALL_RE.search(body)
    )


def _compute_asserting_helpers(funcs: list[ParsedFn]) -> set[str]:
    """Compute same-file helper names that directly or transitively perform an assertion."""
    callees: dict[str, set[str]] = {}
    asserting: set[str] = set()
    for fn in funcs:
        if _has_direct_assertion(fn.body):
            asserting.add(fn.name)
        callees.setdefault(fn.name, set()).update(CALL_IDENT_RE.findall(fn.body))

    changed = True
    while changed:
        changed = False
        for name, calls in callees.items():
            if name not in asserting and (calls & asserting):
                asserting.add(name)
                changed = True
    return asserting


def check_source(rel: Path, source: str) -> list[Violation]:
    """Audit a single Rust file's source and return all hygiene violations."""
    if is_generated_file(source):
        return []

    rel_str = str(rel)
    stripped = strip_rust_lexical(source)
    line_starts = _build_line_starts(stripped)
    file_is_test = is_test_file(rel)
    file_is_live = is_live_test_file(rel)
    violations: list[Violation] = []

    if file_is_test:
        # Rule 8: No `*_spike*` or `*_levers*` files under `tests/`.
        if "tests" in rel.parts and SPIKE_OR_LEVERS_RE.search(rel.stem):
            violations.append(
                Violation(
                    rule="no-spike-or-levers-test",
                    path=rel_str,
                    line=1,
                    message=f"one-off spike/levers test file `{rel.name}` is not allowed under `tests/`",
                )
            )
        test_text = stripped
        # Rule 5: top-level `#![allow(clippy::too_many_lines)]` in test files.
        for m in INNER_TOO_MANY_LINES_RE.finditer(test_text):
            violations.append(
                Violation(
                    rule="no-too-many-lines-allow",
                    path=rel_str,
                    line=_line_of(line_starts, m.start()),
                    message="test file must not use `#![allow(clippy::too_many_lines)]`",
                )
            )
    else:
        item_spans, cfg_attr_blocks = _find_cfg_test_spans(stripped)
        if not item_spans:
            return []
        # Rule 5: `#[allow(...clippy::too_many_lines...)]` on `#[cfg(test)]` modules.
        for block_off, block_text in cfg_attr_blocks:
            for m in OUTER_TOO_MANY_LINES_RE.finditer(block_text):
                violations.append(
                    Violation(
                        rule="no-too-many-lines-allow",
                        path=rel_str,
                        line=_line_of(line_starts, block_off + m.start()),
                        message="`#[cfg(test)]` module must not allow `clippy::too_many_lines`",
                    )
                )
        test_text = _blank_spans(stripped, item_spans, keep_spans=True)
        for m in INNER_TOO_MANY_LINES_RE.finditer(test_text):
            violations.append(
                Violation(
                    rule="no-too-many-lines-allow",
                    path=rel_str,
                    line=_line_of(line_starts, m.start()),
                    message="`#[cfg(test)]` module must not use `#![allow(clippy::too_many_lines)]`",
                )
            )

    # Rule 2: No `env::set_var` / `env::remove_var` in ANY test code.
    for m in ENV_MUTATION_RE.finditer(test_text):
        violations.append(
            Violation(
                rule="no-env-mutation",
                path=rel_str,
                line=_line_of(line_starts, m.start()),
                message="test code must not mutate process env (`set_var` / `remove_var`)",
            )
        )

    # Rule 6: No `launches_matching(...).len()` in ANY test code.
    for m in LAUNCHES_LEN_RE.finditer(test_text):
        violations.append(
            Violation(
                rule="no-launches-matching-len",
                path=rel_str,
                line=_line_of(line_starts, m.start()),
                message="use explicit launch assertions instead of `launches_matching(...).len()`",
            )
        )

    funcs = parse_functions(test_text)

    # Rule 9: Hard upper bound of <= 150 lines on EVERY `#[test]` / `#[tokio::test]` (including live & `#[ignore]`).
    for fn in funcs:
        if not fn.is_test:
            continue
        fn_lines = fn.end_line - fn.start_line + 1
        if fn_lines > MAX_ANY_TEST_LINES and (file_is_live or fn.is_ignored):
            violations.append(
                Violation(
                    rule="max-any-test-lines",
                    path=rel_str,
                    line=fn.start_line,
                    message=(
                        f"test `{fn.name}` is {fn_lines} lines (must be <= {MAX_ANY_TEST_LINES})"
                    ),
                )
            )

    if file_is_live:
        return violations

    # Rule 1: No `sleep` in offline tests (skipping `#[ignore]` bodies).
    ignored_spans = [(fn.fn_pos, fn.body_end + 1) for fn in funcs if fn.is_test and fn.is_ignored]
    offline_active_text = _blank_spans(test_text, ignored_spans, keep_spans=False)
    sleep_seen_lines: set[int] = set()
    for m in SLEEP_QUALIFIED_RE.finditer(offline_active_text):
        ln = _line_of(line_starts, m.start())
        sleep_seen_lines.add(ln)
        violations.append(
            Violation(
                rule="no-sleep",
                path=rel_str,
                line=ln,
                message="offline test code must not call `thread::sleep` or `tokio::time::sleep`",
            )
        )
    if SLEEP_IMPORT_RE.search(test_text):
        for m in SLEEP_BARE_RE.finditer(offline_active_text):
            ln = _line_of(line_starts, m.start())
            if ln not in sleep_seen_lines:
                sleep_seen_lines.add(ln)
                violations.append(
                    Violation(
                        rule="no-sleep",
                        path=rel_str,
                        line=ln,
                        message="offline test code must not call imported `sleep(...)`",
                    )
                )

    asserting_helpers = _compute_asserting_helpers(funcs)

    for fn in funcs:
        if not fn.is_test or fn.is_ignored:
            continue

        # Rule 3: No `for`/`while`/`if`/`match` directly inside offline `#[test]` bodies.
        for m in CONTROL_FLOW_RE.finditer(fn.body):
            violations.append(
                Violation(
                    rule="no-test-control-flow",
                    path=rel_str,
                    line=_line_of(line_starts, fn.body_start + 1 + m.start()),
                    message=f"offline test `{fn.name}` contains control flow `{m.group(0)}`",
                )
            )

        # Rule 4: No offline `#[test]` >= 120 lines (`fn` line through closing `}` inclusive).
        fn_lines = fn.end_line - fn.start_line + 1
        if fn_lines >= MAX_TEST_LINES:
            violations.append(
                Violation(
                    rule="max-test-lines",
                    path=rel_str,
                    line=fn.start_line,
                    message=(
                        f"offline test `{fn.name}` is {fn_lines} lines (must be < {MAX_TEST_LINES})"
                    ),
                )
            )

        # Rule 7: No assertion-free empty-run offline `#[test]`.
        if fn.is_should_panic or fn.has_return_type or "never_panic" in fn.name:
            continue
        if not _has_direct_assertion(fn.body):
            called = set(CALL_IDENT_RE.findall(fn.body))
            if not (called & asserting_helpers):
                violations.append(
                    Violation(
                        rule="no-assertion-free-test",
                        path=rel_str,
                        line=fn.start_line,
                        message=f"offline test `{fn.name}` has no assertion or assertion helper call",
                    )
                )

    return violations


def check_repo(repo_root: Path) -> tuple[list[Violation], int]:
    crates_dir = repo_root / "crates"
    all_violations: list[Violation] = []
    scanned_files = 0
    for src in sorted(crates_dir.rglob("*.rs")):
        rel = src.relative_to(repo_root)
        text = src.read_text(encoding="utf-8")
        if is_generated_file(text):
            continue
        scanned_files += 1
        all_violations.extend(check_source(rel, text))
    return all_violations, scanned_files


def main() -> int:
    ap = argparse.ArgumentParser(description="Check Rust tests for governance hygiene rules.")
    ap.add_argument(
        "--root",
        type=Path,
        default=None,
        help="Repository root containing `crates/` (defaults to cwd).",
    )
    args = ap.parse_args()
    repo_root = (args.root or Path.cwd()).resolve()
    violations, scanned = check_repo(repo_root)
    if violations:
        sys.stderr.write(f"FAIL [test-hygiene]: found {len(violations)} violation(s):\n")
        for v in violations:
            sys.stderr.write(f"  - [{v.rule}] {v.path}:{v.line}: {v.message}\n")
        return 1
    print(f"OK [test-hygiene]: 0 violations across {scanned} Rust files.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
