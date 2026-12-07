# Thin developer UX wrapper over scripts/check.sh (single source of truth with CI).
set shell := ["bash", "-euo", "pipefail", "-c"]

# List available recipes
default:
    @just --list

# Run all offline checks (formatting, lints, docs, hygiene, parity, tests)
check:
    ./scripts/check.sh all

# Run all offline checks in CI strict mode (fail if optional tools are missing)
check-strict:
    ./scripts/check.sh --strict all

# Check tracked repo hygiene (personal paths, secrets, forbidden artifacts)
hygiene:
    ./scripts/check.sh hygiene

# Syntax-check and lint shell scripts
shell:
    ./scripts/check.sh shell

# Validate and format-check tracked TOML files (taplo)
toml:
    ./scripts/check.sh toml

# Lint Markdown and verify offline doc links/fragments (rumdl, lychee)
docs:
    ./scripts/check.sh docs

# Spell-check source and documentation (typos)
typos:
    ./scripts/check.sh typos

# Lint and security-audit GitHub Actions workflows (actionlint, zizmor)
workflows:
    ./scripts/check.sh workflows

# Check Rust formatting
rust-fmt:
    ./scripts/check.sh rust-fmt

# Run Rust Clippy with -D warnings
rust-lint:
    ./scripts/check.sh rust-lint

# Run architectural lint ratchet (deslop-please)
rust-arch:
    ./scripts/check.sh rust-arch

# Build Rust workspace documentation with -D warnings
rust-doc:
    ./scripts/check.sh rust-doc

# Run offline Rust unit, doc, and integration tests
rust-test:
    ./scripts/check.sh rust-test

# Check Python formatting
python-fmt:
    ./scripts/check.sh python-fmt

# Lint Python code
python-lint:
    ./scripts/check.sh python-lint

# Run Python offline unit tests
python-test:
    ./scripts/check.sh python-test

# Verify declarative benchmark matrix, ledgers, and docs/BENCHMARKS.md parity
bench-check:
    uv run --frozen --group dev python tools/bench.py check

# Render tracked benchmark ledgers into docs/BENCHMARKS.md
bench-render:
    uv run --frozen --group dev python tools/bench.py render --write

# Check C++/ESIMD kernel formatting, alignment lint, and ABI parity
kernels:
    ./scripts/check.sh kernels

# Check `schemars` Rust config <-> JSON schemas ({daemon,models}.schema.json) & examples parity
schema:
    ./scripts/check.sh schema

# Run supply-chain and unused-dependency checks (cargo-deny, cargo-machete)
deps:
    ./scripts/check.sh deps

# Run all offline Rust and Python tests
test:
    ./scripts/check.sh rust-test python-test

# Auto-format Rust, Python, C++/ESIMD, and TOML sources in place
fmt:
    cargo fmt --all
    uv run --frozen --group dev ruff format tools tests scripts
    clang-format -i src/kernels/*.cpp src/kernels/*.hpp
    if command -v taplo >/dev/null 2>&1; then taplo format; fi

# Build portable release binary (zero libsycl / libur_loader runtime linkage)
build:
    RUSTFLAGS="-Ctarget-cpu=x86-64-v3" cargo build --release --locked --bin xedeek

# Rebuild standalone AOT Level Zero shader pack from src/kernels/ (requires Intel oneAPI icpx)
build-kernels:
    ./scripts/build_zebin_pack.sh
