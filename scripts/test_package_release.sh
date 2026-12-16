#!/usr/bin/env bash
# test_package_release.sh — deterministic smoke checks for packaging/install/
# version/API identity of the Mei Apple Silicon release artifact.
#
# Requires a built release binary (scripts/package_release.sh --skip-build uses
# .build/release/mei). Requires network-free metallib provisioning, so it runs
# in the release-prep pipeline rather than in weight-free unit CI. Never
# touches external side effects (no push, no release, no Homebrew publish).
#
# Verifies:
#   - package_release.sh exists, is executable, and fails on a version mismatch
#   - the produced tarball exists, sha256 round-trips, member list is sane
#   - no synthetic AppleDouble (._*) sidecar members are in the tarball
#   - the extracted bundle exposes bin/mei, executable, reporting "mei <VERSION>"
#   - no model-weight blobs (.safetensors/.gguf/.bin) are bundled
#   - Metal kernel libraries (mlx.metallib) are present next to the binary
#   - docs/INFERENCE-SCHEDULING.md ships in the bundle and documents the
#     opt-in --max-active-generations flag
#   - API identity: GET /v1/models requires a live server + model, so identity
#     is asserted via the version string; runtime load probes are out of scope
#     here (they need a stage + GPU on a target machine).
#
# Usage: scripts/test_package_release.sh [VERSION]
set -u
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$SCRIPT_DIR/.." && pwd)"
VERSION="${1:-}"
if [[ -z "$VERSION" ]]; then
  VERSION="$(sed -n 's/.*static let version = "\([^"]*\)".*/\1/p' \
    "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/Sources/MeiCore/ServerConfig.swift" | head -1)"
fi
PACKAGER="$SCRIPT_DIR/package_release.sh"

PASS=0; FAIL=0
T="$(mktemp -d "${TMPDIR:-/tmp}/mei-pkg-test.XXXXXX")"
trap 'rm -rf "$T"' EXIT
die() { echo "TEST HARNESS ERROR: $*" >&2; exit 70; }
ok()   { PASS=$((PASS+1)); echo "ok   - $*"; }
bad()  { FAIL=$((FAIL+1)); echo "FAIL - $*"; }
assert() { if "$@" >/dev/null 2>&1; then ok "$*"; else bad "$*"; fi }
assert_fail() { if "$@" >/dev/null 2>&1; then bad "(expected failure) $*"; else ok "(expected failure) $*"; fi }

# --- 0. packager present + executable -----------------------------------------
[[ -f "$PACKAGER" ]] || die "packager missing at $PACKAGER"
assert test -x "$PACKAGER"

DIST="$REPO/dist"
TARBALL="$DIST/mei-${VERSION}-macos-arm64.tar.gz"
BUNDLE="$DIST/mei-${VERSION}-macos-arm64"

# --- 1. version mismatch is rejected before any artifact is written ----------
assert_fail bash "$PACKAGER" 9.9.9 --skip-build

# --- 2. packaging (skip-build uses .build/release/mei) -----------------------
echo "== packaging (skip-build) =="
if [[ "$(uname -m)" == "arm64" ]]; then
  if [[ -n "${MEI_TEST_BINARY:-}" ]]; then
    bash "$PACKAGER" "$VERSION" --binary "$MEI_TEST_BINARY" || die "packaging failed"
  else
    bash "$PACKAGER" "$VERSION" --skip-build || die "packaging failed"
  fi
else
  ok "skip packaging on non-arm64 host (no .build/release/mei expected)"
fi

[[ -f "$TARBALL" ]] || die "package_release.sh did not produce $TARBALL"
ok "tarball produced: $(basename "$TARBALL")"

# --- 3. checksum works after downloading both files to another directory ------
cp "$TARBALL" "$T/$(basename "$TARBALL")" || die "copy tarball failed"
cp "$TARBALL.sha256" "$T/$(basename "$TARBALL").sha256" || die "copy checksum failed"
if ( cd "$T" && shasum -a 256 -c "$(basename "$TARBALL").sha256" ) >/dev/null 2>&1; then
  ok "downloaded checksum verifies in a different directory"
else
  bad "downloaded checksum verifies in a different directory"
fi

# The same source and binary must produce the same archive in another timezone.
if [[ "$(uname -m)" == "arm64" ]]; then
  if [[ -n "${MEI_TEST_BINARY:-}" ]]; then
    TZ=Pacific/Honolulu bash "$PACKAGER" "$VERSION" --binary "$MEI_TEST_BINARY" > "$T/timezone-build.log" 2>&1
  else
    TZ=Pacific/Honolulu bash "$PACKAGER" "$VERSION" --skip-build > "$T/timezone-build.log" 2>&1
  fi
  if [[ $? -eq 0 ]] && cmp -s "$T/$(basename "$TARBALL")" "$TARBALL"; then
    ok "package is byte-identical across timezones"
  else
    bad "package is byte-identical across timezones"
  fi
fi

# --- 4. no synthetic AppleDouble (._*) sidecars in the tarball ----------------
# macOS bsdtar synthesizes AppleDouble ._<name> members from extended
# attributes unless COPYFILE_DISABLE=1 is set for the tar process (see
# package_release.sh). bsdtar -t HIDES those members when listing, so read
# raw member names via Python's tarfile instead of trusting `tar -tzf`.
if ! sidecars="$(python3 - "$TARBALL" <<'PY'
import sys, tarfile
with tarfile.open(sys.argv[1]) as tf:
    print("\n".join(
        n for n in tf.getnames()
        if any(part.startswith("._") for part in n.split("/"))
    ))
PY
)"; then
  bad "could not read raw member list from $(basename "$TARBALL")"
elif [[ -n "$sidecars" ]]; then
  bad "tarball contains AppleDouble sidecar members: $(printf '%s' "$sidecars" | tr '\n' ' ')"
else
  ok "no AppleDouble (._*) sidecar members in tarball"
fi

# --- 5. extract + structured checks -------------------------------------------
echo "== extracted bundle checks =="
tar_path="$T"
tar -xzf "$TARBALL" -C "$tar_path" 2>/dev/null && ok "tarball extracts" || bad "tarball extracts"
B="$tar_path/mei-${VERSION}-macos-arm64"
assert test -d "$B"
assert test -x "$B/bin/mei"
assert test -x "$B/bin/mei-majorana"
assert grep -Fq "Patch SHA-256 $(shasum -a 256 "$REPO/scripts/majorana-prefix.patch" | cut -d' ' -f1)" "$B/NOTICE.md"
assert grep -Fq 'SyzygyResearch/llama.cpp-mach.git @ 1973ce52' "$B/NOTICE.md"
assert grep -Fq 'vendor/cpp-httplib/LICENSE' "$B/NOTICE.md"
assert test -f "$B/bin/mlx.metallib"
assert test -f "$B/bin/libswiftCompatibilitySpan.dylib"
assert codesign --verify --strict "$B/bin/libswiftCompatibilitySpan.dylib"
expected_utc="$(date -u -r "$(git -C "$REPO" log -1 --format=%ct)" +%Y-%m-%dT%H:%M:%SZ)"
assert grep -Fx "installed_at: $expected_utc" "$B/bin/mlx.metallib.provenance"
assert test -f "$B/LICENSE"
assert test -f "$B/THIRD-PARTY-NOTICES.md"
assert grep -Fq "The Mei source in this repository" "$B/NOTICE.md"
assert grep -Fq "Copyright (c) 2020 YaoYuan" "$B/NOTICE.md"
assert grep -Fq "The SwiftNIO Project" "$B/NOTICE.md"
assert grep -Fq "/ google/boringssl @" "$B/NOTICE.md"
assert grep -Fq "vmlx-swift/Source/Cmlx/mlx @" "$B/NOTICE.md"
assert grep -Fq "Libraries/MLXCXGrammar/xgrammar/NOTICE" "$B/NOTICE.md"
assert grep -Fq "Norbert Juffa" "$B/NOTICE.md"
assert grep -Fq "2018 the V8 project authors" "$B/NOTICE.md"
assert cmp "$REPO/THIRD-PARTY-NOTICES.md" "$B/THIRD-PARTY-NOTICES.md"
assert cmp "$REPO/Package.resolved" "$B/Package.resolved"
assert test -f "$B/docs/RUNTIME-POLICIES.md"
assert test -f "$B/docs/MODELS.md"
assert test -f "$B/CHANGELOG.md"
assert test -f "$B/README.md"
# feature-contract doc: the release notes link docs/INFERENCE-SCHEDULING.md,
# so the bundle must ship it with the opt-in overlap flag documented
assert test -f "$B/docs/INFERENCE-SCHEDULING.md"
assert grep -q -- "--max-active-generations" "$B/docs/INFERENCE-SCHEDULING.md"
assert grep -q "opt-in" "$B/docs/INFERENCE-SCHEDULING.md"

# version + API identity (version string is the offline /v1/models identity proxy)
if "$B/bin/mei" --version > "$T/ver.txt" 2>&1; then
  if grep -qx "mei $VERSION" "$T/ver.txt"; then
    ok "bin/mei --version == 'mei $VERSION'"
  else
    bad "bin/mei --version printed '$(cat "$T/ver.txt")' but expected 'mei $VERSION'"
  fi
else
  bad "bin/mei --version (offline, no model) failed"
fi

# no model weights / caches bundled
if find "$B" -type f \( -name '*.safetensors' -o -name '*.gguf' -o -name '*.bin' \) | grep -q .; then
  bad "bundle contains model-weight blobs"
else
  ok "no model-weight blobs bundled"
fi

# --- 6. bundle dir still present in dist (artifact) ---------------------------
assert test -f "$BUNDLE/bin/mei"

echo
echo "RESULT: $PASS ok, $FAIL failed"
[[ $FAIL -eq 0 ]]
