#!/usr/bin/env bash
# Repository hygiene guard for tracked files (zero external dependencies beyond git + bash + grep).
set -euo pipefail

REPO_ROOT="$(git rev-parse --show-toplevel)"
cd "$REPO_ROOT"

FAILED=0

report_fail() {
  local title="$1"
  local output="$2"
  echo "FAIL [hygiene]: $title" >&2
  printf '%s\n' "$output" >&2
  FAILED=1
}

# 1. Forbidden tracked artifacts (local configs, weights, compiled shaders, keys, secrets, scratch dirs)
FORBIDDEN_FILES="$(
  git ls-files | grep -E '(^xedeek\.json$|\.zebin_pack$|\.q3a$|\.q3p$|\.safetensors$|\.gguf$|(^|/)\.env(\.|$)|^\.pi/|^models$|^\.agents/|^skills-lock\.json$|\.(pem|key|p12|pfx)$|(^|/)id_(rsa|ed25519)(\.pub)?$)' || true
)"
if [ -n "$FORBIDDEN_FILES" ]; then
  report_fail "Forbidden local/binary/secret files are tracked by git" "$FORBIDDEN_FILES"
fi

# 2. Hardcoded personal home paths in tracked files (allow only synthetic XDG unit-test fixtures)
PERSONAL_PATHS="$(
  git grep -n -E '(/home/[A-Za-z0-9._-]+|/Users/[A-Za-z0-9._-]+|C:\\Users\\[A-Za-z0-9._-]+)' \
    -- ':!Cargo.lock' ':!uv.lock' ':!scripts/check_hygiene.sh' \
    | grep -v -E '^crates/.+\.rs:.*"/home/(alice|bob|carol|test|runner|user)(/|")' || true
)"
if [ -n "$PERSONAL_PATHS" ]; then
  report_fail "Hardcoded personal filesystem paths found in tracked files" "$PERSONAL_PATHS"
fi

# 3. Wrong GitHub repository owner URL (missing '0' in fdkevin0/XeDeek)
WRONG_REPO_URLS="$(
  git grep -n -E 'github\.com/fdkevin/XeDeek' \
    -- ':!Cargo.lock' ':!uv.lock' ':!scripts/check_hygiene.sh' || true
)"
if [ -n "$WRONG_REPO_URLS" ]; then
  report_fail "Wrong repository URL (expected github.com/fdkevin0/XeDeek)" "$WRONG_REPO_URLS"
fi

# 4. Private RFC1918 / Tailscale CGNAT IPs and private/mesh DNS suffixes
PRIVATE_NET_HITS="$(
  git grep -n -E '(\b192\.168\.[0-9]{1,3}\.[0-9]{1,3}\b|\b10\.[0-9]{1,3}\.[0-9]{1,3}\.[0-9]{1,3}\b|\b172\.(1[6-9]|2[0-9]|3[01])\.[0-9]{1,3}\.[0-9]{1,3}\b|\b100\.(6[4-9]|[7-9][0-9]|1[01][0-9]|12[0-7])\.[0-9]{1,3}\.[0-9]{1,3}\b|[A-Za-z0-9_-]+\.(ts\.net|lan)\b)' \
    -- ':!Cargo.lock' ':!uv.lock' ':!scripts/check_hygiene.sh' || true
)"
if [ -n "$PRIVATE_NET_HITS" ]; then
  report_fail "Private IP addresses or mesh/LAN hostnames found in tracked files" "$PRIVATE_NET_HITS"
fi

# 5. Personal email provider addresses in tracked files
PERSONAL_EMAIL_HITS="$(
  git grep -n -i -E '[A-Za-z0-9._%+-]+@(gmail|qq|163|126|outlook|hotmail|icloud|proton|protonmail|foxmail)\.[A-Za-z]{2,}' \
    -- ':!Cargo.lock' ':!uv.lock' ':!scripts/check_hygiene.sh' || true
)"
if [ -n "$PERSONAL_EMAIL_HITS" ]; then
  report_fail "Personal email addresses found in tracked files" "$PERSONAL_EMAIL_HITS"
fi

# 6. Regional mirror URLs baked into lockfiles or tracked sources
MIRROR_URL_HITS="$(
  git grep -n -i -E '(mirrors\.ustc\.edu\.cn|pypi\.mirrors\.ustc\.edu\.cn|tuna\.tsinghua\.edu\.cn|mirrors\.aliyun\.com)' \
    -- ':!scripts/check_hygiene.sh' || true
)"
if [ -n "$MIRROR_URL_HITS" ]; then
  report_fail "Regional mirror URLs found in tracked files (regenerate lockfiles against upstream)" "$MIRROR_URL_HITS"
fi

# 7. Obvious secret / credential / proxy / private-key patterns in tracked files
SECRET_HITS="$(
  git grep -n -E '(hf_[A-Za-z0-9]{20,}|gh[pos]_[A-Za-z0-9]{20,}|github_pat_[A-Za-z0-9_]{20,}|sk-[A-Za-z0-9]{20,}|xox[baprs]-[A-Za-z0-9-]{10,}|npm_[A-Za-z0-9]{20,}|pypi-[A-Za-z0-9_-]{20,}|AKIA[0-9A-Z]{16}|AIza[0-9A-Za-z_-]{35}|-----BEGIN (RSA |EC |OPENSSH |PGP |DSA )?PRIVATE KEY-----|\bmihomo\b)' \
    -- ':!Cargo.lock' ':!uv.lock' ':!scripts/check_hygiene.sh' || true
)"
if [ -n "$SECRET_HITS" ]; then
  report_fail "Potential secrets, proxy configs, or private keys found in tracked files" "$SECRET_HITS"
fi

# 8. Anti-regression guard: ban personal-host / model-specific hardcodes in engine & gpu sources
HARDCODE_HITS="$(
  {
    git grep -n -i -E '(\ba770_7500f\b|\b7500f\b|\bwith_initial_timings\()' \
      -- 'crates/xedeek-engine/src' 'crates/xedeek-gpu/src' || true
    git grep -n -E '\bQWEN38_[A-Z0-9_]+' \
      -- 'crates/xedeek-engine/src' 'crates/xedeek-gpu/src' || true
    git grep -n -i -E '\ba770\b' \
      -- 'crates/xedeek-engine/src' 'crates/xedeek-gpu/src' \
         ':!crates/xedeek-gpu/src/pack/arch_spec.rs' \
         ':!*tests*.rs' ':!*/tests/*' \
      | grep -v -E '^[^:]+:[0-9]+:[[:space:]]*//' || true
  } | sort -u
)"
if [ -n "$HARDCODE_HITS" ]; then
  report_fail "Hardcoded host/model-specific constants or timing priors found in engine/gpu sources" "$HARDCODE_HITS"
fi

if [ "$FAILED" -ne 0 ]; then
  exit 1
fi

echo "OK [hygiene]: tracked files clean (no forbidden artifacts, personal paths, private nets/emails, regional mirrors, bad URLs, secrets, or engine/gpu host hardcodes)."
