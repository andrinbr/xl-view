#!/bin/sh
set -eu

root=$(CDPATH='' cd -- "$(dirname -- "$0")/../.." && pwd)
fixtures="$root/tests/fixtures/tiff"
jxl_fixtures="$root/tests/fixtures/jxl"
sources="$root/tests/fixtures/sources"
work=$(mktemp -d)
trap 'rm -rf "$work"' 0
trap 'exit 1' HUP INT TERM
mkdir -p "$fixtures"

# Convert image $1 to TIFF $2 with the ImageMagick options that follow.
# ImageMagick copies the text and dates of its input to TIFF tags, so leave
# them out. An ICC profile stays.
to_tiff() {
    input=$1
    output=$2
    shift 2
    magick "$input" +set comment +set date:create +set date:modify \
        +set date:timestamp "$@" "$output"
}

# Twins of JPEG XL fixtures: the test pattern, 3x2 grayscale, 3x2 RGB with an
# Adobe RGB profile, 3x2 RGB with alpha, and 3x1 PQ with P3 primaries. TIFF has
# no other way to name PQ than the ICC profile, which djxl writes.
for name in pattern-srgb grayscale icc alpha hdr-p3-pq
do
    djxl "$jxl_fixtures/$name.jxl" "$work/$name.png" --num_threads=1 --quiet
done
to_tiff "$work/pattern-srgb.png" "$fixtures/pattern-srgb.tif" \
    -compress LZW -define tiff:predictor=2 -define tiff:rows-per-strip=100
to_tiff "$work/grayscale.png" "$fixtures/grayscale.tif" -compress None
to_tiff "$work/icc.png" "$fixtures/icc.tif" -compress Zip
to_tiff "$work/hdr-p3-pq.png" "$fixtures/hdr-p3-pq-icc.tif" -compress None
to_tiff "$work/alpha.png" "$fixtures/alpha.tif" \
    -compress RLE -define tiff:alpha=unassociated
to_tiff "$work/alpha.png" "$fixtures/alpha-associated.tif" \
    -compress RLE -define tiff:alpha=associated

# Gray with an opaque alpha channel, two samples per pixel.
to_tiff "$work/grayscale.png" "$fixtures/gray-alpha.tif" \
    -alpha opaque -compress None -define tiff:alpha=unassociated

# The test pattern as a big-endian BigTIFF in tiles, with partly filled tiles
# at the right and bottom edges.
to_tiff "$work/pattern-srgb.png" "TIFF64:$fixtures/tiled.tif" \
    -compress Zip -define tiff:predictor=2 -define tiff:endian=msb \
    -define tiff:tile-geometry=240x240

# The test pattern as JPEG data in YCbCr, at quality 100 without chroma
# subsampling, which keeps it within a few codes of the original.
to_tiff "$work/pattern-srgb.png" "$fixtures/ycbcr-jpeg.tif" -depth 8 \
    -colorspace YCbCr -compress JPEG -quality 100 -sampling-factor 4:4:4 \
    -define tiff:rows-per-strip=64

# Uncompressed YCbCr that states the default coefficients and levels, as the TIFF
# specification asks for.
to_tiff "$sources/rgb.ppm" "$fixtures/ycbcr.tif" -colorspace YCbCr -compress None
tiffset -s YCbCrCoefficients 0.299 0.587 0.114 "$fixtures/ycbcr.tif"
tiffset -s ReferenceBlackWhite 0 255 128 255 128 255 "$fixtures/ycbcr.tif"

# The stored image of an EXIF orientation of 6, which a viewer turns a
# quarter clockwise. djxl writes the turned image, so turn it back.
djxl "$jxl_fixtures/orientation-6.jxl" "$work/orientation-6-turned.png" \
    --num_threads=1 --quiet
to_tiff "$work/orientation-6-turned.png" "$fixtures/orientation-6.tif" \
    -rotate -90 +repage -orient RightTop -compress None

# The EXIF fields and XMP rating of metadata.jxl. TIFF keeps them in its own
# tags and in EXIF and GPS directories, here in big-endian order. exiv2 moves the image
# data to the end of the file.
to_tiff "$sources/rgb.ppm" "$fixtures/metadata.tif" -compress None \
    -define tiff:endian=msb
exiv2 \
    -m "$root/scripts/fixtures/metadata.exiv2" \
    -M 'set Xmp.xmp.Rating 4' \
    "$fixtures/metadata.tif"

# Linear highlights up to 4.0 as floats: 16-bit BT.2020 with the ICC profile of
# djxl, and 32-bit sRGB without a profile, compressed with the floating-point
# predictor.
djxl "$jxl_fixtures/linear-highlights.jxl" "$work/highlights-2020.pfm" \
    --output_format=pfm --color_space=RGB_D65_202_Rel_Lin \
    --icc_out="$work/linear-2020.icc" --num_threads=1 --quiet
djxl "$jxl_fixtures/linear-highlights.jxl" "$work/highlights-srgb.pfm" \
    --output_format=pfm --color_space=RGB_D65_SRG_Rel_Lin \
    --num_threads=1 --quiet
to_tiff "$work/highlights-2020.pfm" "$fixtures/linear-highlights.tif" \
    -set colorspace RGB -profile "$work/linear-2020.icc" \
    -define quantum:format=floating-point -depth 16 -compress None
to_tiff "$work/highlights-srgb.pfm" "$fixtures/linear-highlights-untagged.tif" \
    -set colorspace sRGB -define quantum:format=floating-point -depth 32 \
    -compress Zip -define tiff:predictor=3

# Scans: 10 pixels, which end within a byte, as black and white fax data, and
# 3 pixels of 4-bit gray (codes 0, 5 and 15).
magick -size 1x1 xc:black xc:white xc:black xc:black xc:white xc:white \
    xc:black xc:white xc:black xc:white +append "$work/bilevel.png"
to_tiff "$work/bilevel.png" "$fixtures/fax4.tif" -type Bilevel \
    -compress Group4 -define quantum:polarity=min-is-white
magick -size 1x1 xc:'gray(0)' xc:'gray(85)' xc:'gray(255)' +append \
    "$work/gray-4-bit.png"
to_tiff "$work/gray-4-bit.png" "$fixtures/gray-4-bit.tif" \
    -type Grayscale -depth 4 -compress None

# A fourth channel that is not alpha, which XL-View ignores.
to_tiff "$sources/rgb.ppm" "$fixtures/extra-channel.tif" -alpha set \
    -channel A -evaluate set 50% +channel -compress LZW \
    -define tiff:alpha=unspecified -define tiff:predictor=1

# The bundled CMYK profile under another name, which tells it from the default.
sed 's/uCMY/test/' "$root/assets/icc/CGATS001Compat-v2-micro.icc" \
    > "$work/cmyk.icc"

# CMYK without a profile, also half transparent and turned by its EXIF
# orientation. With a profile, three 16-bit black inks that share their upper 8
# bits.
to_tiff "$sources/rgb.ppm" "$fixtures/cmyk.tif" -colorspace CMYK -compress None
to_tiff "$sources/rgb.ppm" "$fixtures/cmyk-alpha.tif" -colorspace CMYK \
    -alpha set -channel A -evaluate set 50% +channel -compress None \
    -define tiff:alpha=unassociated
cp "$fixtures/cmyk.tif" "$fixtures/cmyk-orientation-6.tif"
tiffset -s Orientation 6 "$fixtures/cmyk-orientation-6.tif"
printf '\0\0\0\0\0\0\200\0\0\0\0\0\0\0\200\140\0\0\0\0\0\0\200\300' > "$work/inks"
magick -size 3x1 -depth 16 -endian MSB cmyk:"$work/inks" "$work/inks.miff"
to_tiff "$work/inks.miff" "$fixtures/cmyk-16-bit.tif" -profile "$work/cmyk.icc" \
    -compress LZW -define tiff:predictor=2

# Separate color planes, which XL-View rejects.
to_tiff "$sources/rgb.ppm" "$fixtures/planar.tif" -interlace Plane -compress None

# Print each fixture's tags for manual review before committing bytes. The glob
# also lists a .tif file that the script no longer writes, so a stale fixture
# shows up here.
for fixture in "$fixtures"/*.tif
do
    tiffinfo "$fixture"
done

# Print checksums so reviewers can confirm byte-for-byte reproducibility.
sha256sum "$fixtures"/*.tif
