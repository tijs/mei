#!/bin/bash
# Inspect the actual package and run its scripts against a private fixture only.
set -euo pipefail
cd "$(dirname "$0")/.."
version=$(awk -F'"' '/public static let version = /{print $2}' Sources/MeiCore/ServerConfig.swift)
name=mei-$version-macos-arm64
pkg=${1:-dist/$name.pkg}
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT
/usr/sbin/installer -pkg "$pkg" -target / -showChoicesXML > "$work/choices.plist"
[[ "$(plutil -extract 0.childItems.0.choiceIsSelected raw "$work/choices.plist")" == true ]]
pkgutil --expand-full "$pkg" "$work/product"
part="$work/product/mei.pkg"
grep -q 'install-location="/usr/local/lib/mei"' "$part/PackageInfo"
grep -q 'identifier="computer.mei.cli"' "$part/PackageInfo"
grep -q "version=\"$version\"" "$part/PackageInfo"
grep -q 'hostArchitectures="arm64"' "$work/product/Distribution"
grep -q 'min="15.0"' "$work/product/Distribution"
for script in preinstall postinstall; do
    cmp "scripts/installer/$script" "$part/Scripts/$script"
done
root="$work/volume"
base="$root/usr/local"
mkdir -p "$base/bin"
pre="$part/Scripts/preinstall"
post="$part/Scripts/postinstall"
echo keep > "$base/bin/mei"
if "$pre" "$pkg" /usr/local/lib/mei "$root"; then exit 1; fi
if "$post" "$pkg" /usr/local/lib/mei "$root"; then exit 1; fi
grep -qx keep "$base/bin/mei"
rm "$base/bin/mei"
ln -s /unrelated "$base/bin/mei"
if "$pre" "$pkg" /usr/local/lib/mei "$root"; then exit 1; fi
rm "$base/bin/mei"
rmdir "$base/bin"
"$pre" "$pkg" /usr/local/lib/mei "$root"
mkdir -p "$base/lib/mei"
"$pre" "$pkg" /usr/local/lib/mei "$root"
echo keep > "$base/lib/mei/.other"
if "$pre" "$pkg" /usr/local/lib/mei "$root"; then exit 1; fi
rm "$base/lib/mei/.other"
rmdir "$base/lib/mei"
cp -R "$part/Payload" "$base/lib/mei"
"$post" "$pkg" /usr/local/lib/mei "$root"
"$post" "$pkg" /usr/local/lib/mei "$root"
[[ "$(readlink "$base/bin/mei")" == ../lib/mei/mei ]]
[[ "$("$base/bin/mei" --version)" == "mei $version" ]]
codesign --verify --strict "$base/lib/mei/mei-majorana"
codesign -dvv "$base/lib/mei/mei-majorana" 2> "$work/majorana-signature"
grep -q '^Authority=Developer ID Application:' "$work/majorana-signature"
grep -q 'flags=.*(runtime)' "$work/majorana-signature"
grep -q '^Timestamp=' "$work/majorana-signature"
codesign --verify --strict "$base/lib/mei/mei"
codesign --verify --strict "$base/lib/mei/libswiftCompatibilitySpan.dylib"
codesign -dvv "$base/lib/mei/libswiftCompatibilitySpan.dylib" 2> "$work/swift-signature"
grep -q '^Authority=Developer ID Application:' "$work/swift-signature"
grep -q '^Timestamp=' "$work/swift-signature"
codesign -dvv "$base/lib/mei/mei" 2> "$work/signature"
grep -q 'Authority=Developer ID Application:' "$work/signature"
grep -q 'flags=.*(runtime)' "$work/signature"
grep -q '^Timestamp=' "$work/signature"
tar -xzf "dist/$name.tar.gz" -C "$work"
for file in "$work/$name"/bin/*.metallib* "$work/$name"/{LICENSE,NOTICE.md,THIRD-PARTY-NOTICES.md}; do
    cmp "$file" "$base/lib/mei/${file##*/}"
done
if [[ "$pkg" != *.unnotarized.pkg ]]; then
    pkgutil --check-signature "$pkg" | grep 'Developer ID Installer:'
    xcrun stapler validate "$pkg"
    spctl --assess --type install -vv "$pkg"
fi
echo "Mei $version installer checks passed"
