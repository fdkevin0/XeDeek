#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
LINT_ONLY=0
OUT_PACK=""
POSITIONAL_SEEN=0
AOT_TARGET="${XEDEEK_AOT_TARGET:-acm-g10}"

DEFAULT_JOBS=4
if command -v nproc >/dev/null 2>&1; then
  HALF_CORES=$(( $(nproc) / 2 ))
  (( HALF_CORES >= 1 && HALF_CORES < DEFAULT_JOBS )) && DEFAULT_JOBS="$HALF_CORES"
fi
BUILD_JOBS="${XEDEEK_BUILD_JOBS:-$DEFAULT_JOBS}"

usage() {
  cat <<EOF
Usage: $0 [--lint-only] [--arch <target>] [--jobs <n>] [--out|--output <pack_path>] [out_pack_path]
EOF
}

while [[ $# -gt 0 ]]; do
  case "$1" in
    --lint-only) LINT_ONLY=1; shift ;;
    --arch) [[ $# -ge 2 ]] || { echo "error: --arch requires a value" >&2; exit 2; }; AOT_TARGET="$2"; shift 2 ;;
    --jobs|-j) [[ $# -ge 2 ]] || { echo "error: $1 requires a value" >&2; exit 2; }; BUILD_JOBS="$2"; shift 2 ;;
    --out|--output|-o) [[ $# -ge 2 ]] || { echo "error: $1 requires a value" >&2; exit 2; }; OUT_PACK="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    -*) echo "error: unknown flag '$1'" >&2; usage >&2; exit 2 ;;
    *)
      [[ "$POSITIONAL_SEEN" -eq 0 ]] || { echo "error: unexpected extra positional argument '$1'" >&2; exit 2; }
      OUT_PACK="$1"; POSITIONAL_SEEN=1; shift ;;
  esac
done

OUT_PACK="${OUT_PACK:-$ROOT_DIR/kernels/xedeek_${AOT_TARGET//-/_}.zebin_pack}"
[[ "$BUILD_JOBS" =~ ^[1-9][0-9]*$ ]] || { echo "error: --jobs must be a positive integer (got '$BUILD_JOBS')" >&2; exit 2; }

# Layer 1: Offline ESIMD alignment/safety lint & C++<->Rust ABI parity check.
python3 "$ROOT_DIR/scripts/lint_esimd_kernels.py" "$ROOT_DIR/src/kernels"
python3 "$ROOT_DIR/scripts/check_kernel_abi.py"
[[ "$LINT_ONLY" -eq 0 ]] || exit 0

ONEAPI_ROOT="${ONEAPI_ROOT:-/opt/intel/oneapi}"
if ! command -v icpx >/dev/null 2>&1; then
  [[ -f "$ONEAPI_ROOT/setvars.sh" ]] || { echo "error: icpx not found and $ONEAPI_ROOT/setvars.sh absent" >&2; exit 1; }
  set +u
  # shellcheck disable=SC1091
  source "$ONEAPI_ROOT/setvars.sh" --force >/dev/null
  set -u
fi

TMP_DIR="$(mktemp -d)"
ACTIVE_PIDS=()
cleanup() {
  local pid
  for pid in "${ACTIVE_PIDS[@]}"; do kill "$pid" 2>/dev/null || true; done
  for pid in "${ACTIVE_PIDS[@]}"; do wait "$pid" 2>/dev/null || true; done
  rm -rf "$TMP_DIR"
}
trap cleanup EXIT INT TERM

TUS=(
  esimd_w4a16_gemv.cpp
  esimd_w4a16_g32_asym.cpp
  esimd_moe_w4a16.cpp
  esimd_moe_w4a16_g32_asym.cpp
  esimd_moe_w3a16.cpp
  esimd_nvfp4.cpp
  esimd_mxfp4.cpp
  esimd_norms_rope.cpp
  esimd_flash_attn.cpp
  esimd_loop_ops.cpp
  esimd_swa_attn.cpp
  esimd_gqa64_sink.cpp
  esimd_mla.cpp
  esimd_nemochonk.cpp
  esimd_dflash2.cpp
  esimd_gated_deltanet.cpp
  esimd_mamba2.cpp
  esimd_gqa_rope.cpp
  esimd_hc_qsa_ple.cpp
  esimd_dense_quant.cpp
  esimd_lowbit_dense.cpp
  esimd_moe_lowbit.cpp
  sycl_embed_sample.cpp
)

echo "Compiling ${#TUS[@]} GPU kernel TUs for target=${AOT_TARGET} (jobs=${BUILD_JOBS}) into ${TMP_DIR}..."
icpx --version | head -n 1

FAILED=0
for tu in "${TUS[@]}"; do
  while (( ${#ACTIVE_PIDS[@]} >= BUILD_JOBS )); do
    wait -n || FAILED=1
    local_pids=()
    for pid in "${ACTIVE_PIDS[@]}"; do kill -0 "$pid" 2>/dev/null && local_pids+=("$pid"); done
    ACTIVE_PIDS=("${local_pids[@]}")
    (( FAILED == 0 )) || break
  done
  (( FAILED == 0 )) || break
  if [[ "$AOT_TARGET" == "spir64" ]]; then
    (
      icpx -fsycl -fno-sycl-rdc -shared -fPIC -O3 -std=c++20 -Wall -Wextra -Wpedantic -Werror \
        -I"$ROOT_DIR/src" -fsycl-targets=spir64 \
        "$ROOT_DIR/src/kernels/$tu" -o "$TMP_DIR/${tu}.so"
    ) &
  else
    (
      icpx -c -fsycl -fno-sycl-rdc -O3 -std=c++20 -Wall -Wextra -Wpedantic -Werror \
        -I"$ROOT_DIR/src" -fsycl-targets=spir64_gen \
        -Xsycl-target-backend=spir64_gen "-device ${AOT_TARGET} -options '-ze-intel-greater-than-4GB-buffer-required'" \
        "$ROOT_DIR/src/kernels/$tu" -o "$TMP_DIR/${tu}.o"
    ) &
  fi
  ACTIVE_PIDS+=("$!")
done

for pid in "${ACTIVE_PIDS[@]}"; do wait "$pid" || FAILED=1; done
ACTIVE_PIDS=()
(( FAILED == 0 )) || { echo "error: one or more GPU kernel compilations failed" >&2; exit 1; }

mkdir -p "$(dirname "$OUT_PACK")"
if [[ -n "${XEDEEK_PACK_ZEBIN_BIN:-}" ]]; then
  "$XEDEEK_PACK_ZEBIN_BIN" --kernels-dir "$TMP_DIR" --arch "$AOT_TARGET" --out "$OUT_PACK"
else
  cargo run --manifest-path "$ROOT_DIR/Cargo.toml" --release --locked -p xedeek-gpu --features pack-zstd --bin xedeek-pack-zebin -- \
    --kernels-dir "$TMP_DIR" --arch "$AOT_TARGET" --out "$OUT_PACK"
fi
sha256sum "$OUT_PACK"
