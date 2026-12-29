#!/bin/sh
# Download, verify, and delegate installation to `xedeek self install`.
set -eu

REPO="fdkevin0/XeDeek"
TAG=""
OS="$(uname -s)"; ARCH="$(uname -m)"
if [ "$OS" != "Linux" ] || [ "$ARCH" != "x86_64" ]; then
  printf 'error: Linux x86_64 only (got %s %s)\n' "$OS" "$ARCH" >&2
  exit 1
fi
for cmd in curl awk tar sha256sum mktemp; do
  command -v "$cmd" >/dev/null 2>&1 || { printf 'error: missing required tool: %s\n' "$cmd" >&2; exit 1; }
done

n=$#
while [ "$n" -gt 0 ]; do
  case "$1" in
    --tag)
      if [ "$n" -lt 2 ] || [ -z "$2" ]; then
        printf 'error: --tag requires a value\n' >&2
        exit 2
      fi
      TAG="$2"; shift 2; n=$((n - 2)) ;;
    --tag=*)
      TAG="${1#--tag=}"; [ -n "$TAG" ] || { printf 'error: --tag requires a value\n' >&2; exit 2; }
      shift; n=$((n - 1)) ;;
    *) set -- "$@" "$1"; shift; n=$((n - 1)) ;;
  esac
done

if [ -z "$TAG" ]; then
  LATEST_URL="$(curl -fsSL -o /dev/null -w '%{url_effective}' "https://github.com/${REPO}/releases/latest")"
  TAG="${LATEST_URL##*/}"
fi
case "$TAG" in
  ""|*..*|*[!0-9A-Za-z._-]*) printf 'error: invalid release tag "%s"\n' "$TAG" >&2; exit 1 ;;
  v[0-9]*) ;;
  *) printf 'error: invalid release tag "%s"\n' "$TAG" >&2; exit 1 ;;
esac

WORK_DIR="$(mktemp -d)"
trap 'rm -rf "$WORK_DIR"' EXIT HUP INT TERM
ASSET="xedeek-${TAG}-linux-x86_64.tar.gz"
BASE_URL="https://github.com/${REPO}/releases/download/${TAG}"
curl -fsSL "${BASE_URL}/${ASSET}" -o "${WORK_DIR}/${ASSET}"
curl -fsSL "${BASE_URL}/SHA256SUMS.txt" -o "${WORK_DIR}/SHA256SUMS.txt"
awk -v a="$ASSET" '$2 == a { print; found=1 } END { exit !found }' "${WORK_DIR}/SHA256SUMS.txt" \
  | (cd "$WORK_DIR" && sha256sum -c -) >/dev/null
tar -xzf "${WORK_DIR}/${ASSET}" -C "$WORK_DIR"
TMP_BIN="${WORK_DIR}/xedeek-${TAG}-linux-x86_64/xedeek"
[ -f "$TMP_BIN" ] || TMP_BIN="${WORK_DIR}/xedeek"
[ -f "$TMP_BIN" ] || { printf 'error: archive missing xedeek binary\n' >&2; exit 1; }
chmod 0755 "$TMP_BIN"
"$TMP_BIN" self install "$@"
