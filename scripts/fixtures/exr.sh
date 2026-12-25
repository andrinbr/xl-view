#!/bin/sh
set -eu

root=$(CDPATH='' cd -- "$(dirname -- "$0")/../.." && pwd)
fixtures="$root/tests/fixtures/exr"
jxl_fixtures="$root/tests/fixtures/jxl"
sources="$root/tests/fixtures/sources"
work=$(mktemp -d)
trap 'rm -rf "$work"' 0
trap 'exit 1' HUP INT TERM
mkdir -p "$fixtures"

# OpenEXR holds linear light. ImageMagick writes the values of its input, so
# sRGB sources are converted with -colorspace RGB.

# Linear highlights up to 4.0 in BT.2020. The primaries go to an attribute.
djxl "$jxl_fixtures/linear-highlights.jxl" "$work/highlights.pfm" \
    --output_format=pfm --color_space=RGB_D65_202_Rel_Lin \
    --num_threads=1 --quiet
magick "$work/highlights.pfm" -set colorspace RGB -depth 16 \
    -compress RLE "$work/highlights.exr"
exrstdattr -chromaticities 0.708 0.292 0.17 0.797 0.131 0.046 0.3127 0.329 \
    "$work/highlights.exr" "$fixtures/linear-highlights.exr"

# The test pattern in tiles with smaller copies of the image, and with partly
# filled tiles at the right and bottom edges. It has no attribute for its sRGB
# primaries.
djxl "$jxl_fixtures/pattern-srgb.jxl" "$work/pattern.png" --num_threads=1 --quiet
magick "$work/pattern.png" -colorspace RGB -depth 16 -compress Zip "$work/pattern.exr"
exrmaketiled -m -t 240 240 -z zip "$work/pattern.exr" "$fixtures/tiled.exr"

# The EXIF fields of metadata.jxl that OpenEXR has attributes for.
magick "$sources/rgb.ppm" -colorspace RGB -depth 16 -compress None "$work/rgb.exr"
exrstdattr \
    -owner 'CC0 fixture' \
    -capDate '2026:07:13 12:34:56' \
    -expTime 0.008 \
    -aperture 2.8 \
    -isoSpeed 200 \
    -latitude 47.369704 \
    -longitude 8.538950 \
    -altitude 409.2 \
    -string cameraMake ACME \
    -string cameraModel 'Photon 1' \
    -string lensMake 'ACME Optics' \
    -string lensModel 'Prime 50' \
    -string software 'Fixture Maker 1.0' \
    "$work/rgb.exr" "$fixtures/metadata.exr"

# Print each fixture's header for manual review before committing bytes. The
# glob also lists a .exr file that the script no longer writes, so a stale
# fixture shows up here.
exrheader "$fixtures"/*.exr

# Print checksums so reviewers can confirm byte-for-byte reproducibility.
sha256sum "$fixtures"/*.exr
