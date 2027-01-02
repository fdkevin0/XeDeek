#!/usr/bin/env bash
# Package the self-contained xedeek fat binary (with embedded XZFB kernel trailer)
# into native Linux .deb and .rpm packages without stripping the ELF trailer.
set -euo pipefail

BINARY=""
VERSION=""
OUT_DIR="dist"
FORMAT="all"
VERIFY_TOOL=""
WORK_DIR=""

cleanup() {
  if [ -n "$WORK_DIR" ] && [ -d "$WORK_DIR" ]; then
    rm -rf "$WORK_DIR"
  fi
}
trap cleanup EXIT

usage() {
  cat <<'EOF'
Usage: ./scripts/package_linux.sh --binary <path> --version <semver> [options]
Options:
  --binary <path>              Path to embedded xedeek fat binary (required)
  --version <ver>              Package version without leading 'v', e.g. 0.20270102.0 (required)
  --out-dir <dir>              Output directory (default: dist)
  --format <deb|rpm|all>       Package format to build (default: all)
  --verify-binary-tool <path>  Optional xedeek-pack-zebin binary to verify extracted XZFB trailer
EOF
}

while [ "$#" -gt 0 ]; do
  case "$1" in
    --binary) BINARY="$2"; shift 2 ;;
    --version) VERSION="$2"; shift 2 ;;
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --format) FORMAT="$2"; shift 2 ;;
    --verify-binary-tool) VERIFY_TOOL="$2"; shift 2 ;;
    -h|--help) usage; exit 0 ;;
    *) echo "error: unknown option '$1'" >&2; usage >&2; exit 2 ;;
  esac
done

if [ -z "$BINARY" ] || [ -z "$VERSION" ]; then
  echo "error: --binary and --version are required" >&2
  usage >&2
  exit 2
fi
if [ ! -f "$BINARY" ]; then
  echo "error: binary not found: $BINARY" >&2
  exit 1
fi
if ! [[ "$VERSION" =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]]; then
  echo "error: --version '$VERSION' must match N.N.N (without leading 'v')" >&2
  exit 1
fi
case "$FORMAT" in
  deb|rpm|all) ;;
  *) echo "error: --format must be deb, rpm, or all" >&2; exit 2 ;;
esac

mkdir -p "$OUT_DIR"
WORK_DIR="$(mktemp -d)"
BINARY_ABS="$(realpath "$BINARY")"
OUT_DIR_ABS="$(realpath "$OUT_DIR")"
VERIFY_TOOL_ABS=""
if [ -n "$VERIFY_TOOL" ]; then
  VERIFY_TOOL_ABS="$(realpath "$VERIFY_TOOL")"
fi

UNIT_FILE="${WORK_DIR}/xedeek.service"
cat > "$UNIT_FILE" <<'EOF'
[Unit]
Description=XeDeek Inference Daemon
After=network-online.target
Wants=network-online.target

[Service]
Type=notify
ExecStart=/usr/bin/xedeek daemon run
KillMode=control-group
LimitMEMLOCK=infinity
LimitNOFILE=65536
Restart=on-failure
RestartSec=3
TimeoutStopSec=30

[Install]
WantedBy=default.target
EOF

verify_extracted_binary() {
  local pkg_label="$1"
  local extracted_bin="$2"
  local extracted_unit="$3"

  if [ ! -f "$extracted_bin" ] || [ ! -x "$extracted_bin" ]; then
    echo "error: ${pkg_label} missing executable /usr/bin/xedeek" >&2
    exit 1
  fi
  if [ ! -f "$extracted_unit" ]; then
    echo "error: ${pkg_label} missing /usr/lib/systemd/user/xedeek.service" >&2
    exit 1
  fi
  if ! cmp -s "$BINARY_ABS" "$extracted_bin"; then
    echo "error: ${pkg_label} modified /usr/bin/xedeek (ELF strip or trailer corruption detected!)" >&2
    exit 1
  fi
  if [ -n "$VERIFY_TOOL_ABS" ]; then
    "$VERIFY_TOOL_ABS" verify "$extracted_bin"
    local actual_ver
    actual_ver="$("$extracted_bin" --version)"
    echo "${pkg_label} extracted --version: ${actual_ver}"
    if [[ "$actual_ver" != *"$VERSION"* ]]; then
      echo "error: ${pkg_label} --version '${actual_ver}' does not contain '${VERSION}'" >&2
      exit 1
    fi
  fi
  echo "OK [${pkg_label}]: /usr/bin/xedeek byte-identical to input fat binary (XZFB trailer intact)."
}

build_deb() {
  local deb_root="${WORK_DIR}/deb-root"
  local out_deb="${OUT_DIR_ABS}/xedeek_${VERSION}_amd64.deb"
  mkdir -p "${deb_root}/DEBIAN" "${deb_root}/usr/bin" "${deb_root}/usr/lib/systemd/user"
  install -m 0755 "$BINARY_ABS" "${deb_root}/usr/bin/xedeek"
  install -m 0644 "$UNIT_FILE" "${deb_root}/usr/lib/systemd/user/xedeek.service"

  local installed_kib
  installed_kib="$(du -sk "${deb_root}/usr" | awk '{print $1}')"
  cat > "${deb_root}/DEBIAN/control" <<EOF
Package: xedeek
Version: ${VERSION}
Architecture: amd64
Maintainer: XeDeek Maintainers <xedeek@users.noreply.github.com>
Section: utils
Priority: optional
Installed-Size: ${installed_kib}
Depends: libc6 (>= 2.35)
Homepage: https://github.com/fdkevin0/XeDeek
Description: Pure-Rust Intel Arc LLM inference engine (Zero-UMD Direct-xe)
 Self-contained XeDeek CLI and daemon with embedded Intel Arc AOT kernels
 (acm-g10, bmg-g21) and spir64 SPIR-V fallback, zero SYCL/UMD dependencies.
EOF
  chmod 0644 "${deb_root}/DEBIAN/control"

  dpkg-deb --root-owner-group --build "$deb_root" "$out_deb"
  dpkg-deb --info "$out_deb"
  dpkg-deb --contents "$out_deb"

  local verify_dir="${WORK_DIR}/verify-deb"
  mkdir -p "$verify_dir"
  dpkg-deb -x "$out_deb" "$verify_dir"
  verify_extracted_binary "deb" "${verify_dir}/usr/bin/xedeek" "${verify_dir}/usr/lib/systemd/user/xedeek.service"
}

build_rpm() {
  local rpm_top="${WORK_DIR}/rpmbuild"
  local out_rpm="${OUT_DIR_ABS}/xedeek-${VERSION}-1.x86_64.rpm"
  mkdir -p "${rpm_top}/BUILD" "${rpm_top}/RPMS" "${rpm_top}/SOURCES" "${rpm_top}/SPECS" "${rpm_top}/SRPMS"
  cp "$BINARY_ABS" "${rpm_top}/SOURCES/xedeek"
  cp "$UNIT_FILE" "${rpm_top}/SOURCES/xedeek.service"

  local spec_file="${rpm_top}/SPECS/xedeek.spec"
  cat > "$spec_file" <<EOF
%global debug_package %{nil}
%global __os_install_post %{nil}
%global __strip /bin/true
%define _build_id_links none

Name:           xedeek
Version:        ${VERSION}
Release:        1
Summary:        Pure-Rust Intel Arc LLM inference engine (Zero-UMD Direct-xe)
License:        MIT OR Apache-2.0
URL:            https://github.com/fdkevin0/XeDeek
AutoReqProv:    no
Requires:       glibc >= 2.35

%description
Self-contained XeDeek CLI and daemon with embedded Intel Arc AOT kernels
(acm-g10, bmg-g21) and spir64 SPIR-V fallback, zero SYCL/UMD dependencies.

%install
install -Dm0755 %{_sourcedir}/xedeek %{buildroot}/usr/bin/xedeek
install -Dm0644 %{_sourcedir}/xedeek.service %{buildroot}/usr/lib/systemd/user/xedeek.service

%files
%attr(0755,root,root) /usr/bin/xedeek
%attr(0644,root,root) /usr/lib/systemd/user/xedeek.service
EOF

  rpmbuild -bb --target x86_64 --define "_topdir ${rpm_top}" "$spec_file"
  cp "${rpm_top}/RPMS/x86_64/xedeek-${VERSION}-1.x86_64.rpm" "$out_rpm"
  rpm -qip "$out_rpm"
  rpm -qlp "$out_rpm"

  local verify_dir="${WORK_DIR}/verify-rpm"
  mkdir -p "$verify_dir"
  (cd "$verify_dir" && rpm2cpio "$out_rpm" | cpio -idmu --quiet)
  verify_extracted_binary "rpm" "${verify_dir}/usr/bin/xedeek" "${verify_dir}/usr/lib/systemd/user/xedeek.service"
}

if [ "$FORMAT" = "deb" ] || [ "$FORMAT" = "all" ]; then
  build_deb
fi
if [ "$FORMAT" = "rpm" ] || [ "$FORMAT" = "all" ]; then
  build_rpm
fi
