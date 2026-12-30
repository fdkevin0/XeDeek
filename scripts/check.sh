#!/usr/bin/env bash
# Unified offline governance & verification runner shared between local dev (just) and CI.
set -euo pipefail

cd "$(git rev-parse --show-toplevel)"

STRICT=0
COMMANDS=()

usage() {
  cat <<'EOF'
Usage: ./scripts/check.sh [--strict] [subcommand...]
Options:
  --strict   Fail if any optional tool is missing (CI mode).
Subcommands (default: all):
  hygiene shell toml docs typos workflows xe-genxml rust-fmt rust-lint rust-arch
  rust-cpd test-cpd kernels-cpd test-hygiene rust-dsm rust-enums rust-doc rust-test python-fmt
  python-lint python-test kernels schema deps all
EOF
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --strict) STRICT=1; shift ;;
    -h|--help) usage; exit 0 ;;
    -*) echo "Unknown option: $1" >&2; usage >&2; exit 2 ;;
    *) COMMANDS+=("$1"); shift ;;
  esac
done
[ "${#COMMANDS[@]}" -gt 0 ] || COMMANDS=("all")

step() { printf '\n==> [%s]\n' "$1"; }
have_tool() { command -v "$1" >/dev/null 2>&1; }
have_cargo_subcmd() { CARGO_TERM_COLOR=never cargo --list 2>/dev/null | awk '{print $1}' | grep -Fx "$1" >/dev/null; }

warn_or_fail() {
  if [ "$STRICT" -eq 1 ]; then echo "FAIL [--strict]: $1" >&2; return 1; fi
  echo "SKIP: $1" >&2
}

run_tool() {
  local bin="$1" msg="$2"; shift 2
  if have_tool "$bin"; then "$bin" "$@"; else warn_or_fail "$msg"; fi
}

run_or_uvx() {
  local bin="$1" pkg="$2" msg="$3"; shift 3
  if have_tool "$bin"; then
    "$bin" "$@"
  elif [ "$bin" = "ty" ] && [ -x ".venv/bin/ty" ]; then
    .venv/bin/ty "$@"
  elif have_tool uvx; then
    if [ -n "$pkg" ]; then uvx --from "$pkg" "$bin" "$@"; else uvx "$bin" "$@"; fi
  else
    warn_or_fail "$msg"
  fi
}

run_hygiene() { step "hygiene"; ./scripts/check_hygiene.sh; }

run_shell() {
  step "shell"
  shopt -s nullglob; local scripts=(scripts/*.sh); shopt -u nullglob
  [ "${#scripts[@]}" -gt 0 ] || return 0
  bash -n "${scripts[@]}"
  run_or_uvx shellcheck shellcheck-py "shellcheck not installed" "${scripts[@]}"
}

run_toml() {
  step "toml"
  if have_tool taplo; then taplo check && taplo format --check
  else warn_or_fail "taplo is not installed (cargo binstall taplo-cli)"; fi
}

run_docs() {
  step "docs"
  run_tool rumdl "rumdl not installed (cargo binstall rumdl)" check .
  run_tool lychee "lychee not installed (cargo binstall lychee)" \
    --offline --include-fragments README.md CODE_OF_CONDUCT.md CONTRIBUTING.md SECURITY.md docs
}

run_typos() { step "typos"; run_tool typos "typos not installed (cargo binstall typos-cli)"; }

run_workflows() {
  step "workflows"
  shopt -s nullglob; local wf=(.github/workflows/*.yml .github/workflows/*.yaml); shopt -u nullglob
  [ "${#wf[@]}" -gt 0 ] || return 0
  run_or_uvx actionlint actionlint-py "actionlint not installed" "${wf[@]}"
  run_or_uvx zizmor "" "zizmor not installed" --no-online-audits .github/workflows/
}

run_xe_genxml() { step "xe-genxml"; python3 scripts/gen_xe_packets.py --check; }
run_rust_fmt() { step "rust-fmt"; cargo fmt --all -- --check; }
run_rust_lint() { step "rust-lint"; cargo clippy --workspace --all-targets --locked -- -D warnings; }
run_rust_arch() { step "rust-arch"; run_tool deslop-please "deslop-please not installed" --allow .deslop-allow; }

run_rust_cpd() {
  step "rust-cpd"
  if have_tool pmd || have_tool jscpd; then
    python3 scripts/check_duplication.py --scope prod
  else
    warn_or_fail "neither pmd nor jscpd is installed (brew install pmd or npm install -g jscpd)"
  fi
}

run_test_cpd() {
  step "test-cpd"
  if have_tool pmd || have_tool jscpd; then
    python3 scripts/check_duplication.py --scope tests
  else
    warn_or_fail "neither pmd nor jscpd is installed (brew install pmd or npm install -g jscpd)"
  fi
}

run_test_hygiene() { step "test-hygiene"; python3 scripts/check_test_hygiene.py; }

run_rust_dsm() {
  step "rust-dsm"
  if have_cargo_subcmd modules; then
    python3 scripts/check_dsm_scc.py
  else
    warn_or_fail "cargo-modules not installed (cargo binstall cargo-modules)"
  fi
}

run_rust_enums() { step "rust-enums"; python3 scripts/check_isomorphic_enums.py; }

run_rust_doc() { step "rust-doc"; RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --locked; }

collect_offline_integration_tests() {
  local test_file crate_name test_name
  OFFLINE_INTEGRATION_TEST_ARGS=()
  shopt -s nullglob
  for test_file in crates/*/tests/*.rs crates/*/tests/*/main.rs; do
    crate_name="${test_file#crates/}"; crate_name="${crate_name%%/*}"
    if [[ "$test_file" == */main.rs ]]; then test_name="$(basename "$(dirname "$test_file")")"
    else test_name="$(basename "$test_file" .rs)"; fi
    # Exclude live-GPU / hardware-only integration test binaries from offline runs.
    if [ "$crate_name" = "xedeek-engine" ] && [[ "$test_name" != @(prep_unit|kv_unit|policy_unit|dst_scheduler) ]]; then continue; fi
    if [ "$crate_name" = "xedeek-gpu" ] && [ "$test_name" = "a770_live_zebin" ]; then continue; fi
    if [ "$crate_name" = "xedeek-frontend" ] && [ "$test_name" = "vision_golden_parity" ]; then continue; fi
    OFFLINE_INTEGRATION_TEST_ARGS+=(--test "$test_name")
  done
  shopt -u nullglob
}

run_rust_test() {
  step "rust-test"
  collect_offline_integration_tests
  if have_tool cargo-nextest; then
    cargo nextest run --workspace --locked --lib --bins "${OFFLINE_INTEGRATION_TEST_ARGS[@]}"
  else
    cargo test --workspace --locked --lib --bins "${OFFLINE_INTEGRATION_TEST_ARGS[@]}"
  fi
  cargo test --workspace --doc --locked
}

run_python_fmt() { step "python-fmt"; uv run --frozen --group dev ruff format --check tools tests scripts; }
run_python_lint() {
  step "python-lint"
  uv run --frozen --group dev ruff check tools tests scripts
  run_or_uvx ty "" "ty not installed" check --python .venv
}
run_python_test() {
  step "python-test"
  uv run --frozen --group dev pytest -v
  uv run --frozen --group dev python tools/bench.py check
}

run_kernels_cpd() {
  step "kernels-cpd"
  if have_tool pmd; then
    python3 scripts/check_duplication.py --tool pmd --scope kernels
  else
    warn_or_fail "pmd is not installed (brew install pmd)"
  fi
}

run_kernels() {
  step "kernels"
  shopt -s nullglob; local kf=(src/kernels/*.cpp src/kernels/*.hpp); shopt -u nullglob
  if [ "${#kf[@]}" -gt 0 ]; then
    run_tool clang-format "clang-format not installed" --dry-run --Werror "${kf[@]}"
  fi
  python3 scripts/lint_esimd_kernels.py
  python3 scripts/check_kernel_abi.py
}

run_schema() { step "schema"; cargo test --locked -p xedeek-cli --test schema_parity; }

run_deps() {
  step "deps"
  if have_cargo_subcmd deny; then cargo deny check; else warn_or_fail "cargo-deny not installed"; fi
  if have_cargo_subcmd machete; then cargo machete; else warn_or_fail "cargo-machete not installed"; fi
}

ALL_CHECKS=(
  hygiene shell toml docs typos workflows xe-genxml
  rust-fmt rust-lint rust-arch rust-cpd test-cpd test-hygiene rust-dsm rust-enums rust-doc rust-test
  python-fmt python-lint python-test kernels kernels-cpd schema deps
)

run_one() {
  if [ "$1" = "all" ]; then
    local c; for c in "${ALL_CHECKS[@]}"; do run_one "$c"; done; return
  fi
  local fn="run_${1//-/_}"
  if declare -F "$fn" >/dev/null 2>&1; then "$fn"
  else echo "Unknown subcommand: $1" >&2; usage >&2; exit 2; fi
}

for cmd in "${COMMANDS[@]}"; do run_one "$cmd"; done
