#!/usr/bin/env bash
# Unified offline governance & verification runner shared between local dev (just) and CI.
set -euo pipefail

REPO_ROOT="$(git rev-parse --show-toplevel)"
cd "$REPO_ROOT"

STRICT=0
COMMANDS=()

usage() {
  cat <<'EOF'
Usage: ./scripts/check.sh [--strict] [subcommand...]

Options:
  --strict      Fail if any optional linter, parity script, or tool is missing (used in CI).
  -h, --help    Show this help message.

Subcommands (default: all):
  hygiene       Check tracked files for personal paths, secrets, bad URLs, forbidden artifacts
  shell         Syntax-check (`bash -n`) and lint (`shellcheck`) scripts/*.sh
  toml          Validate and format-check tracked TOML files (`taplo`)
  docs          Lint Markdown (`rumdl`) and offline doc links/fragments (`lychee`)
  typos         Spell-check source and docs (`typos`)
  workflows     Lint and security-audit GitHub Actions workflows (`actionlint`, `zizmor`)
  rust-fmt      Check Rust formatting (`cargo fmt --all -- --check`)
  rust-lint     Run Clippy across workspace & all targets (`--locked -D warnings`)
  rust-arch     Run architectural lint ratchet (`deslop-please --allow .deslop-allow`)
  rust-doc      Build workspace rustdoc with `-D warnings`
  rust-test     Run all offline Rust unit, doc, and integration tests (`--locked`)
  python-fmt    Check Python formatting (`ruff format --check`)
  python-lint   Lint and type-check Python (`ruff check` + `ty check`)
  python-test   Run Python offline unit tests (`pytest`)
  kernels       Check C++/ESIMD formatting (`clang-format`), alignment lint, and ABI parity
  schema        Check `schemars` Rust config <-> JSON schemas & examples parity
  deps          Run dependency policy & unused-dep checks (`cargo-deny`, `cargo-machete`)
  all           Run all subcommands in order
EOF
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --strict)
      STRICT=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    -*)
      echo "Unknown option: $1" >&2
      usage >&2
      exit 2
      ;;
    *)
      COMMANDS+=("$1")
      shift
      ;;
  esac
done

if [ "${#COMMANDS[@]}" -eq 0 ]; then
  COMMANDS=("all")
fi

step() {
  printf '\n==> [%s]\n' "$1"
}

warn_or_fail() {
  local msg="$1"
  if [ "$STRICT" -eq 1 ]; then
    echo "FAIL [--strict]: $msg" >&2
    return 1
  fi
  echo "SKIP: $msg" >&2
  return 0
}

have_tool() {
  command -v "$1" >/dev/null 2>&1
}

have_cargo_subcmd() {
  cargo --list 2>/dev/null | awk '{print $1}' | grep -Fxq "$1"
}

run_hygiene() {
  step "hygiene"
  ./scripts/check_hygiene.sh
}

run_shell() {
  step "shell"
  shopt -s nullglob
  local scripts=(scripts/*.sh)
  shopt -u nullglob
  if [ "${#scripts[@]}" -eq 0 ]; then
    echo "No shell scripts found under scripts/."
    return 0
  fi
  bash -n "${scripts[@]}"
  if have_tool shellcheck; then
    shellcheck "${scripts[@]}"
  elif have_tool uvx; then
    uvx --from shellcheck-py shellcheck "${scripts[@]}"
  else
    warn_or_fail "shellcheck is not installed (skipping static shell lint)"
  fi
}

run_toml() {
  step "toml"
  if have_tool taplo; then
    taplo check
    taplo format --check
  else
    warn_or_fail "taplo is not installed (install via: cargo binstall taplo-cli)"
  fi
}

run_docs() {
  step "docs"
  if have_tool rumdl; then
    rumdl check .
  else
    warn_or_fail "rumdl is not installed (install via: cargo binstall rumdl)"
  fi

  if have_tool lychee; then
    lychee --offline --include-fragments README.md CODE_OF_CONDUCT.md CONTRIBUTING.md SECURITY.md docs
  else
    warn_or_fail "lychee is not installed (install via: cargo binstall lychee)"
  fi
}

run_typos() {
  step "typos"
  if have_tool typos; then
    typos
  else
    warn_or_fail "typos is not installed (install via: cargo binstall typos-cli)"
  fi
}

run_workflows() {
  step "workflows"
  shopt -s nullglob
  local workflows=(.github/workflows/*.yml .github/workflows/*.yaml)
  shopt -u nullglob
  if [ "${#workflows[@]}" -eq 0 ]; then
    echo "No workflow files found under .github/workflows/."
    return 0
  fi

  if have_tool actionlint; then
    actionlint "${workflows[@]}"
  elif have_tool uvx; then
    uvx --from actionlint-py actionlint "${workflows[@]}"
  else
    warn_or_fail "actionlint is not installed (skipping workflow syntax lint)"
  fi

  if have_tool zizmor; then
    zizmor --no-online-audits .github/workflows/
  elif have_tool uvx; then
    uvx zizmor --no-online-audits .github/workflows/
  else
    warn_or_fail "zizmor is not installed (install via: cargo binstall zizmor)"
  fi
}

run_rust_fmt() {
  step "rust-fmt"
  cargo fmt --all -- --check
}

run_rust_lint() {
  step "rust-lint"
  cargo clippy --workspace --all-targets --locked -- -D warnings
}

run_rust_arch() {
  step "rust-arch"
  if have_tool deslop-please; then
    deslop-please --allow .deslop-allow
  else
    warn_or_fail "deslop-please is not installed (install via: cargo binstall deslop-please@0.1.6)"
  fi
}

run_rust_doc() {
  step "rust-doc"
  RUSTDOCFLAGS="-D warnings" cargo doc --workspace --no-deps --locked
}

collect_offline_integration_tests() {
  local test_file crate_name test_name
  OFFLINE_INTEGRATION_TEST_ARGS=()
  shopt -s nullglob
  for test_file in crates/*/tests/*.rs crates/*/tests/*/main.rs; do
    crate_name="${test_file#crates/}"
    crate_name="${crate_name%%/*}"
    if [[ "$test_file" == */main.rs ]]; then
      test_name="$(basename "$(dirname "$test_file")")"
    else
      test_name="$(basename "$test_file" .rs)"
    fi
    # Exclude live-GPU / hardware-only integration test binaries from offline runs.
    if [ "$crate_name" = "xedeek-engine" ] \
      && [ "$test_name" != "prep_unit" ] \
      && [ "$test_name" != "kv_unit" ] \
      && [ "$test_name" != "policy_unit" ]; then
      continue
    fi
    if [ "$crate_name" = "xedeek-l0" ] && [ "$test_name" = "a770_live_zebin" ]; then
      continue
    fi
    if [ "$crate_name" = "xedeek-hf" ] && [ "$test_name" = "vision_golden_parity" ]; then
      continue
    fi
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

run_python_fmt() {
  step "python-fmt"
  uv run --frozen --group dev ruff format --check tools tests scripts
}

run_python_lint() {
  step "python-lint"
  uv run --frozen --group dev ruff check tools tests scripts
  if have_tool ty; then
    ty check --python .venv
  elif [ -x ".venv/bin/ty" ]; then
    .venv/bin/ty check --python .venv
  elif have_tool uvx; then
    uvx ty check --python .venv
  else
    warn_or_fail "ty is not installed (skipping Python type check)"
  fi
}

run_python_test() {
  step "python-test"
  uv run --frozen --group dev pytest -v
  uv run --frozen --group dev python tools/bench.py check
}

run_kernels() {
  step "kernels"
  shopt -s nullglob
  local kernel_files=(src/kernels/*.cpp src/kernels/*.hpp)
  shopt -u nullglob
  if [ "${#kernel_files[@]}" -gt 0 ]; then
    if have_tool clang-format; then
      clang-format --dry-run --Werror "${kernel_files[@]}"
    else
      warn_or_fail "clang-format is not installed (skipping C++/ESIMD format check)"
    fi
  fi

  if [ -f "scripts/lint_esimd_kernels.py" ]; then
    python3 scripts/lint_esimd_kernels.py
  else
    warn_or_fail "scripts/lint_esimd_kernels.py not found"
  fi

  if [ -f "scripts/check_kernel_abi.py" ]; then
    python3 scripts/check_kernel_abi.py
  else
    warn_or_fail "scripts/check_kernel_abi.py not found"
  fi
}

run_schema() {
  step "schema"
  cargo test --locked -p xedeek-cli --test schema_parity
}

run_deps() {
  step "deps"
  if have_cargo_subcmd deny; then
    cargo deny check
  else
    warn_or_fail "cargo-deny is not installed (install via: cargo binstall cargo-deny)"
  fi

  if have_cargo_subcmd machete; then
    cargo machete
  else
    warn_or_fail "cargo-machete is not installed (install via: cargo binstall cargo-machete)"
  fi
}

run_one() {
  case "$1" in
    hygiene)     run_hygiene ;;
    shell)       run_shell ;;
    toml)        run_toml ;;
    docs)        run_docs ;;
    typos)       run_typos ;;
    workflows)   run_workflows ;;
    rust-fmt)    run_rust_fmt ;;
    rust-lint)   run_rust_lint ;;
    rust-arch)   run_rust_arch ;;
    rust-doc)    run_rust_doc ;;
    rust-test)   run_rust_test ;;
    python-fmt)  run_python_fmt ;;
    python-lint) run_python_lint ;;
    python-test) run_python_test ;;
    kernels)     run_kernels ;;
    schema)      run_schema ;;
    deps)        run_deps ;;
    all)
      run_hygiene
      run_shell
      run_toml
      run_docs
      run_typos
      run_workflows
      run_rust_fmt
      run_rust_lint
      run_rust_arch
      run_rust_doc
      run_rust_test
      run_python_fmt
      run_python_lint
      run_python_test
      run_kernels
      run_schema
      run_deps
      ;;
    *)
      echo "Unknown subcommand: $1" >&2
      usage >&2
      exit 2
      ;;
  esac
}

for cmd in "${COMMANDS[@]}"; do
  run_one "$cmd"
done
