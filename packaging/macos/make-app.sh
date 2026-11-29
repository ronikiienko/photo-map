#!/bin/sh
# Builds the app (cargo build --release), wraps it into "Photo map.app" (ad-hoc signed only) and zips it.
# The icon is made from assets/icon.png with sips and iconutil.
# Usage: packaging/macos/make-app.sh [out dir, default: <target dir>/release]
set -eu
root=$(cd "$(dirname "$0")/../.." && pwd)
here="$root/packaging/macos"
cargo build --release --manifest-path "$root/Cargo.toml"
target=${CARGO_TARGET_DIR:-$root/target}
out=${1:-$target/release}
version=$(sed -n 's/^version = "\(.*\)"/\1/p' "$root/Cargo.toml" | head -1)
app="$out/Photo map.app"
rm -rf "$app"
mkdir -p "$app/Contents/MacOS" "$app/Contents/Resources"
cp "$target/release/photo-map" "$app/Contents/MacOS/photo-map"
strip -x "$app/Contents/MacOS/photo-map" # local symbols only; exported ones stay
sed "s/VERSION/$version/g" "$here/Info.plist" > "$app/Contents/Info.plist"
iconset="$out/AppIcon.iconset"
rm -rf "$iconset"
mkdir -p "$iconset"
for s in 16 32 128 256 512; do
  sips -z $s $s "$root/assets/icon.png" --out "$iconset/icon_${s}x${s}.png" >/dev/null
  sips -z $((s * 2)) $((s * 2)) "$root/assets/icon.png" --out "$iconset/icon_${s}x${s}@2x.png" >/dev/null
done
iconutil -c icns "$iconset" -o "$app/Contents/Resources/AppIcon.icns"
rm -rf "$iconset"
codesign --force --sign - "$app"
(cd "$out" && rm -f photo-map-macos-arm64.zip && ditto -c -k --keepParent "Photo map.app" photo-map-macos-arm64.zip)
echo "$out/photo-map-macos-arm64.zip"
