#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"

LINT_ONLY=0
OUT_PACK=""
POSITIONAL_SEEN=0

usage() {
  cat <<EOF
Usage: $0 [--lint-only] [--arch <target>] [--jobs <n>] [--out|--output <pack_path>] [out_pack_path]

Options:
  --lint-only             Run offline ESIMD kernel & ABI parity checks only (no icpx required)
  --arch <target>         AOT target device (default: \${XEDEEK_AOT_TARGET:-acm-g10}, e.g. acm-g10, bmg-g21)
  --jobs <n>              Max parallel icpx compilations (default: \${XEDEEK_BUILD_JOBS:-4})
  --out, --output <path>  Output .zebin_pack path (default: kernels/xedeek_<arch>.zebin_pack)
  -h, --help              Show this help message
EOF
}

AOT_TARGET="${XEDEEK_AOT_TARGET:-acm-g10}"
DEFAULT_JOBS=4
if command -v nproc >/dev/null 2>&1; then
  HALF_CORES=$(( $(nproc) / 2 ))
  if [[ "$HALF_CORES" -ge 1 && "$HALF_CORES" -lt "$DEFAULT_JOBS" ]]; then
    DEFAULT_JOBS="$HALF_CORES"
  fi
fi
BUILD_JOBS="${XEDEEK_BUILD_JOBS:-$DEFAULT_JOBS}"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --lint-only)
      LINT_ONLY=1
      shift
      ;;
    --arch)
      [[ $# -ge 2 ]] || { echo "error: --arch requires a value" >&2; exit 2; }
      AOT_TARGET="$2"
      shift 2
      ;;
    --jobs|-j)
      [[ $# -ge 2 ]] || { echo "error: $1 requires a value" >&2; exit 2; }
      BUILD_JOBS="$2"
      shift 2
      ;;
    --out|--output|-o)
      [[ $# -ge 2 ]] || { echo "error: $1 requires a value" >&2; exit 2; }
      OUT_PACK="$2"
      shift 2
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    -*)
      echo "error: unknown flag '$1'" >&2
      usage >&2
      exit 2
      ;;
    *)
      if [[ "$POSITIONAL_SEEN" -ne 0 ]]; then
        echo "error: unexpected extra positional argument '$1'" >&2
        usage >&2
        exit 2
      fi
      OUT_PACK="$1"
      POSITIONAL_SEEN=1
      shift
      ;;
  esac
done

if [[ -z "$OUT_PACK" ]]; then
  OUT_PACK="$ROOT_DIR/kernels/xedeek_${AOT_TARGET//-/_}.zebin_pack"
fi

if ! [[ "$BUILD_JOBS" =~ ^[1-9][0-9]*$ ]]; then
  echo "error: --jobs / XEDEEK_BUILD_JOBS must be a positive integer (got '$BUILD_JOBS')" >&2
  exit 2
fi

# Layer 1: Offline ESIMD alignment/safety lint & C++<->Rust ABI parity check.
python3 "$ROOT_DIR/scripts/lint_esimd_kernels.py" "$ROOT_DIR/src/kernels"
python3 "$ROOT_DIR/scripts/check_kernel_abi.py"

if [[ "$LINT_ONLY" -eq 1 ]]; then
  exit 0
fi

ONEAPI_ROOT="${ONEAPI_ROOT:-/opt/intel/oneapi}"
if ! command -v icpx >/dev/null 2>&1; then
  if [[ -f "$ONEAPI_ROOT/setvars.sh" ]]; then
    set +u
    # shellcheck disable=SC1091
    source "$ONEAPI_ROOT/setvars.sh" --force >/dev/null
    set -u
  else
    echo "error: icpx not found and $ONEAPI_ROOT/setvars.sh is absent (set ONEAPI_ROOT)" >&2
    exit 1
  fi
fi

TMP_DIR="$(mktemp -d)"
ACTIVE_PIDS=()

cleanup() {
  local pid
  for pid in "${ACTIVE_PIDS[@]}"; do
    if kill -0 "$pid" 2>/dev/null; then
      kill "$pid" 2>/dev/null || true
    fi
  done
  for pid in "${ACTIVE_PIDS[@]}"; do
    wait "$pid" 2>/dev/null || true
  done
  rm -rf "$TMP_DIR"
}
trap cleanup EXIT INT TERM

TUS=(
  esimd_w4a16_gemv.cpp
  esimd_moe_w4a16.cpp
  esimd_moe_w3a16.cpp
  esimd_nvfp4.cpp
  esimd_mxfp4.cpp
  esimd_norms_rope.cpp
  esimd_flash_attn.cpp
  esimd_loop_ops.cpp
  esimd_swa_attn.cpp
  esimd_gqa64_sink.cpp
  esimd_mla.cpp
  esimd_dflash2.cpp
  esimd_gated_deltanet.cpp
  esimd_gqa_rope.cpp
  esimd_hc_qsa_ple.cpp
  sycl_embed_sample.cpp
)

echo "Compiling ${#TUS[@]} GPU kernel TUs for target=${AOT_TARGET} (jobs=${BUILD_JOBS}) into ${TMP_DIR}..."
icpx --version | head -n 1

FAILED=0
wait_one_slot() {
  local new_pids=()
  local pid
  # Poll/reap finished PIDs; if still at capacity, wait on the oldest PID.
  while [[ "${#ACTIVE_PIDS[@]}" -ge "$BUILD_JOBS" ]]; do
    local first_pid="${ACTIVE_PIDS[0]}"
    if ! wait "$first_pid"; then
      FAILED=1
    fi
    new_pids=("${ACTIVE_PIDS[@]:1}")
    ACTIVE_PIDS=("${new_pids[@]}")
    if [[ "$FAILED" -ne 0 ]]; then
      return 1
    fi
  done
}

for tu in "${TUS[@]}"; do
  if ! wait_one_slot; then
    break
  fi
  (
    icpx -c -fsycl -fno-sycl-rdc -O3 -std=c++20 -Wall -Wextra -Wpedantic -Werror \
      -I"$ROOT_DIR/src" \
      -fsycl-targets=spir64_gen \
      -Xsycl-target-backend=spir64_gen "-device ${AOT_TARGET} -options '-ze-intel-greater-than-4GB-buffer-required'" \
      "$ROOT_DIR/src/kernels/$tu" \
      -o "$TMP_DIR/${tu}.o"
  ) &
  ACTIVE_PIDS+=("$!")
done

for pid in "${ACTIVE_PIDS[@]}"; do
  if ! wait "$pid"; then
    FAILED=1
  fi
done
ACTIVE_PIDS=()

if [[ "$FAILED" -ne 0 ]]; then
  echo "error: one or more GPU kernel compilations failed" >&2
  exit 1
fi

MANIFEST="$ROOT_DIR/Cargo.toml"
mkdir -p "$(dirname "$OUT_PACK")"
cargo run --manifest-path "$MANIFEST" --release --locked -p xedeek-l0 --bin xedeek-pack-zebin -- \
  --kernels-dir "$TMP_DIR" --arch "$AOT_TARGET" --out "$OUT_PACK"

sha256sum "$OUT_PACK"
