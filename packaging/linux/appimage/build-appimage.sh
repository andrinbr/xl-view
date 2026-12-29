#!/bin/sh
set -eu

# Use the fixed paths provided by the builder image.
APPLICATION_ID=io.github.andrinbr.xl-view
OUTPUT_DIR=/work/target/appimage
PACKAGER_CONFIG=packaging/linux/Packager.toml
# The container runs natively, so the machine architecture (x86_64 or aarch64)
# is the package architecture. Each AppImage updates only from its own .zsync.
ARCH=$(uname -m)
UPDATE_INFORMATION="gh-releases-zsync|andrinbr|xl-view|latest|xl-view-*-linux-$ARCH.AppImage.zsync"
release_dir=${CARGO_TARGET_DIR:?CARGO_TARGET_DIR must be set by the builder image}/release

# Create an isolated workspace for packaging and inspection.
staging_root=$(mktemp -d)
trap 'rm -rf "$staging_root"' EXIT HUP INT TERM
package_dir="$staging_root/package"
audit_dir="$staging_root/audit"
mkdir -p "$package_dir" "$audit_dir"

# Compile the release binary into the mounted target directory.
cd /work
cargo build --release --locked

# Stage the binary where cargo-packager expects it.
install -m 0755 \
    "$release_dir/xl-view" \
    "$package_dir/xl-view"

# cargo-packager downloads an AppRun that changes the working directory, which
# breaks relative paths on the command line. It uses this file if it exists.
APP_RUN=packaging/linux/appimage/AppRun.sh
install -D -m 0755 "$APP_RUN" "$HOME/.cache/.cargo-packager/AppImage/AppRun-$ARCH"

# Package the binary and metadata as an AppImage.
APPIMAGE_EXTRACT_AND_RUN=1 LDAI_UPDATE_INFORMATION="$UPDATE_INFORMATION" cargo packager \
    --config "$PACKAGER_CONFIG" \
    --out-dir "$package_dir"

# Select the single AppImage produced by cargo-packager.
set -- "$package_dir"/*.AppImage
if [ "$#" -ne 1 ] || [ ! -f "$1" ]; then
    echo "cargo-packager did not produce exactly one AppImage" >&2
    exit 1
fi
appimage=$1

# Extract the finished package and validate its important integration points.
(
    cd "$audit_dir"
    "$appimage" --appimage-extract >/dev/null
)

# Locate the packaged files used by the audit.
appdir="$audit_dir/squashfs-root"
binary="$appdir/usr/bin/xl-view"
desktop="$appdir/usr/share/applications/$APPLICATION_ID.desktop"
metainfo="$appdir/usr/share/metainfo/$APPLICATION_ID.metainfo.xml"
license_dir="$appdir/usr/share/licenses/xl-view"

# AppRun must also be executable by non-owners, such as in Firejail mounts.
test "$(stat -c '%a' "$appdir/AppRun")" = 755 \
    || { echo "AppRun must have mode 0755 so non-owners can execute it" >&2; exit 1; }

# Updaters find new releases through the embedded update information.
test "$("$appimage" --appimage-updateinformation)" = "$UPDATE_INFORMATION" \
    || { echo "AppImage update information is missing or wrong" >&2; exit 1; }

# Check AppImage integration files and license payloads.
for file in \
    "$appdir/$APPLICATION_ID.desktop" \
    "$appdir/.DirIcon" \
    "$appdir/usr/share/icons/hicolor/512x512/apps/$APPLICATION_ID.png" \
    "$appdir/usr/share/icons/hicolor/scalable/apps/$APPLICATION_ID.svg" \
    "$license_dir/COPYRIGHT" \
    "$license_dir/LICENSE" \
    "$license_dir/THIRD-PARTY-LICENSES.html" \
    "$license_dir/AppImage-RUNTIME-LICENSE.txt"
do
    test -s "$file" || { echo "missing or empty file: $file" >&2; exit 1; }
done

# Validate desktop and AppStream metadata.
desktop-file-validate "$desktop"
appstreamcli validate --no-net "$metainfo"
grep -Fqx "Exec=xl-view %f" "$desktop"
grep -Fqx "Icon=$APPLICATION_ID" "$desktop"
grep -Fq "<launchable type=\"desktop-id\">$APPLICATION_ID.desktop</launchable>" "$metainfo"

# Display and GPU libraries must come from the host.
dynamic_info="$audit_dir/dynamic.txt"
readelf -d "$binary" > "$dynamic_info"
if grep -qE 'NEEDED.*(libX11|libGL|libEGL|libGLES|libvulkan|libwayland)' "$dynamic_info"; then
    echo "binary has a forbidden direct display/GPU dependency" >&2
    exit 1
fi

library_paths="$audit_dir/libraries.txt"
find "$appdir" -name '*.so*' > "$library_paths"
if grep -qE '/(libX11|libGL|libEGL|libGLES|libvulkan|libwayland|libdrm|libgbm)[^/]*\.so' "$library_paths"; then
    echo "AppImage bundles a forbidden host display/GPU library" >&2
    exit 1
fi

cmp "$APP_RUN" "$appdir/AppRun" \
    || { echo "AppImage does not contain $APP_RUN" >&2; exit 1; }

# The binary's --version reflects Cargo.toml. The Packager config and the
# AppStream release entry must agree with it.
version=$(APPIMAGE_EXTRACT_AND_RUN=1 "$appimage" --version)
version=${version#xl-view }
grep -Fqx "version = \"$version\"" "$PACKAGER_CONFIG" \
    || { echo "$PACKAGER_CONFIG version does not match xl-view $version" >&2; exit 1; }
grep -Fq "<release version=\"$version\"" "$metainfo" \
    || { echo "$metainfo has no <release version=\"$version\"> entry" >&2; exit 1; }

# Publish only the audited AppImage to the mounted source tree.
OUTPUT="$OUTPUT_DIR/xl-view-v${version}-linux-${ARCH}.AppImage"
mkdir -p "$OUTPUT_DIR"
install -m 0755 "$appimage" "$OUTPUT"

# The .zsync records the published file name, so create it after renaming.
zsyncmake -o "$OUTPUT.zsync" \
    -u "https://github.com/andrinbr/xl-view/releases/download/v$version/${OUTPUT##*/}" \
    "$OUTPUT"
printf '%s\n' "AppImage built and audited: $OUTPUT"
