#!/bin/sh
# Download, verify, and atomically install the single-file XeDeek release binary.
set -eu

REPO="fdkevin0/XeDeek"
INSTALL_DIR="${HOME}/.local/bin"
TAG=""
FORCE=0

usage() {
  cat <<'EOF'
Usage: install.sh [--tag <v0.YYYYMMDD.N>] [--dir <install_dir>] [--force]

Options:
  --tag <tag>   Install a specific release tag (default: latest GitHub release).
  --dir <dir>   Target directory for the xedeek binary (default: $HOME/.local/bin).
  --force       Reinstall even if the installed xedeek already matches the target version.
  -h, --help    Show this help message.
EOF
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --tag)
      if [ "$#" -lt 2 ] || [ -z "$2" ]; then
        printf 'error: --tag requires a non-empty value\n' >&2
        exit 2
      fi
      TAG="$2"
      shift 2
      ;;
    --dir)
      [ "$#" -ge 2 ] || { printf 'error: --dir requires a value\n' >&2; exit 2; }
      INSTALL_DIR="$2"
      shift 2
      ;;
    --force)
      FORCE=1
      shift
      ;;
    -h|--help)
      usage
      exit 0
      ;;
    *)
      printf 'error: unknown argument: %s\n' "$1" >&2
      usage >&2
      exit 2
      ;;
  esac
done

OS="$(uname -s)"
ARCH="$(uname -m)"
if [ "$OS" != "Linux" ] || [ "$ARCH" != "x86_64" ]; then
  printf 'error: prebuilt xedeek releases currently support Linux x86_64 only (detected %s %s)\n' "$OS" "$ARCH" >&2
  exit 1
fi

for cmd in awk curl tar sha256sum mktemp; do
  if ! command -v "$cmd" >/dev/null 2>&1; then
    printf 'error: required tool not found in PATH: %s\n' "$cmd" >&2
    exit 1
  fi
done

if [ -z "$TAG" ]; then
  LATEST_URL="$(curl -fsSL -o /dev/null -w '%{url_effective}' "https://github.com/${REPO}/releases/latest")"
  TAG="${LATEST_URL##*/}"
fi

case "$TAG" in
  ""|*..*|*[!0-9A-Za-z._-]*)
    printf 'error: invalid release tag "%s"\n' "$TAG" >&2
    exit 1
    ;;
  v[0-9]*) ;;
  *)
    printf 'error: could not resolve a valid release tag (got "%s")\n' "$TAG" >&2
    exit 1
    ;;
esac

WANT_VER="${TAG#v}"
if [ "$FORCE" -eq 0 ] && [ -x "${INSTALL_DIR}/xedeek" ]; then
  INSTALLED_OUT="$("${INSTALL_DIR}/xedeek" --version 2>/dev/null || true)"
  INSTALLED_VER="${INSTALLED_OUT#xedeek }"
  INSTALLED_VER="${INSTALLED_VER#v}"
  if [ "$INSTALLED_VER" = "$WANT_VER" ]; then
    printf 'xedeek %s is already up to date at %s\n' "$WANT_VER" "${INSTALL_DIR}/xedeek"
    exit 0
  fi
fi

WORK_DIR=""
STAGE_BIN=""
cleanup() {
  [ -z "$STAGE_BIN" ] || rm -f "$STAGE_BIN"
  [ -z "$WORK_DIR" ] || rm -rf "$WORK_DIR"
}
trap cleanup EXIT HUP INT TERM

WORK_DIR="$(mktemp -d)"
ASSET="xedeek-${TAG}-linux-x86_64.tar.gz"
BASE_URL="https://github.com/${REPO}/releases/download/${TAG}"

printf 'Downloading %s (%s)...\n' "$ASSET" "$TAG"
curl -fsSL "${BASE_URL}/${ASSET}" -o "${WORK_DIR}/${ASSET}"
curl -fsSL "${BASE_URL}/SHA256SUMS.txt" -o "${WORK_DIR}/SHA256SUMS.txt"

if ! awk -v a="$ASSET" '$2 == a { print; found=1 } END { exit !found }' "${WORK_DIR}/SHA256SUMS.txt" \
  | (cd "$WORK_DIR" && sha256sum -c -); then
  printf 'error: checksum verification failed for %s\n' "$ASSET" >&2
  exit 1
fi

tar -xzf "${WORK_DIR}/${ASSET}" -C "$WORK_DIR"

EXTRACTED_BIN="${WORK_DIR}/xedeek-${TAG}-linux-x86_64/xedeek"
if [ ! -f "$EXTRACTED_BIN" ] && [ -f "${WORK_DIR}/xedeek" ]; then
  EXTRACTED_BIN="${WORK_DIR}/xedeek"
fi
if [ ! -f "$EXTRACTED_BIN" ]; then
  printf 'error: extracted archive did not contain xedeek binary\n' >&2
  exit 1
fi

mkdir -p "$INSTALL_DIR"
STAGE_BIN="$(mktemp "${INSTALL_DIR}/.xedeek.XXXXXX")"
cp "$EXTRACTED_BIN" "$STAGE_BIN"
chmod 0755 "$STAGE_BIN"
mv -f "$STAGE_BIN" "${INSTALL_DIR}/xedeek"
STAGE_BIN=""

printf 'Installed %s (%s)\n' "${INSTALL_DIR}/xedeek" "$("${INSTALL_DIR}/xedeek" --version)"
