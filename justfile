# Thin developer UX wrapper over scripts/check.sh (single source of truth with CI).
set shell := ["bash", "-euo", "pipefail", "-c"]

# List available recipes
default:
    @just --list

# Run offline checks (default: all; pass any scripts/check.sh target or --strict)
check *args:
    ./scripts/check.sh {{ if args == "" { "all" } else { args } }}

# Verify declarative benchmark matrix, ledgers, and docs/BENCHMARKS.md parity
bench-check:
    uv run --frozen --group dev python tools/bench.py check

# Render tracked benchmark ledgers into docs/BENCHMARKS.md
bench-render:
    uv run --frozen --group dev python tools/bench.py render --write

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

# Download and atomically install the latest xedeek release, then restart xedeek.service
upgrade-service *args:
    ./scripts/install.sh {{ args }}
    systemctl --user restart xedeek.service
    systemctl --user status --no-pager xedeek.service
