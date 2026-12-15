#!/bin/bash
# Build from the verified release archive. Only the staged executable is re-signed.
set -euo pipefail
cd "$(dirname "$0")/.."
version=$(awk -F'"' '/public static let version = /{print $2}' Sources/MeiCore/ServerConfig.swift)
[[ $version =~ ^[0-9]+\.[0-9]+\.[0-9]+$ ]]
name=mei-$version-macos-arm64
out="$PWD/dist/$name.unnotarized.pkg"
[[ ! -e "$out" ]] || { echo "Already exists: $out" >&2; exit 1; }
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
export COPYFILE_DISABLE=1
(cd dist && [[ "$(shasum -a 256 "$name.tar.gz")" == "$(cat "$name.tar.gz.sha256")" ]])
tar -xzf "dist/$name.tar.gz" -C "$work"
src="$work/$name"
dest="$work/root/lib/mei"
mkdir -p "$dest" "$work/root/bin" "$work/resources" "$work/scripts"
install -m 755 "$src/bin/mei" "$src/bin/mei-majorana" "$src/bin/libswiftCompatibilitySpan.dylib" "$dest/"
install -m 644 "$src"/bin/*.metallib* "$src"/{LICENSE,NOTICE.md,THIRD-PARTY-NOTICES.md} "$dest/"
ln -s ../lib/mei/mei "$work/root/bin/mei"
[[ "$( "$work/root/bin/mei" --version )" == "mei $version" ]]
keychain=()
if [[ -n ${MEI_SIGNING_KEYCHAIN:-} ]]; then keychain=(--keychain "$MEI_SIGNING_KEYCHAIN"); fi
codesign ${keychain[@]+"${keychain[@]}"} --force --timestamp --options runtime \
    --sign "${MEI_APP_ID:?Set the Developer ID Application identity}" "$dest/libswiftCompatibilitySpan.dylib"
codesign ${keychain[@]+"${keychain[@]}"} --force --timestamp --options runtime --identifier computer.mei.cli \
    --sign "${MEI_APP_ID:?Set the Developer ID Application identity}" "$dest/mei"
codesign ${keychain[@]+"${keychain[@]}"} --force --timestamp --options runtime --identifier computer.mei.majorana \
    --sign "$MEI_APP_ID" "$dest/mei-majorana"
codesign --verify --strict "$dest/mei-majorana"
codesign --verify --strict "$dest/mei"
codesign -dvv "$dest/mei" 2>&1 | grep '^Authority=Developer ID Application:'
install -m 755 scripts/installer/{preinstall,postinstall} "$work/scripts/"
for page in welcome conclusion; do
    sed "s/@VERSION@/$version/g" "scripts/installer/$page.html" > "$work/resources/$page.html"
done
sed "s/@VERSION@/$version/g" scripts/installer/distribution.xml > "$work/distribution.xml"
pkgbuild --root "$dest" --ownership recommended --scripts "$work/scripts" \
    --identifier computer.mei.cli --version "$version" --install-location /usr/local/lib/mei "$work/mei.pkg"
productbuild --distribution "$work/distribution.xml" --resources "$work/resources" \
    --package-path "$work" "$out"
