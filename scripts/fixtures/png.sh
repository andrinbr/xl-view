#!/bin/sh
set -eu

root=$(CDPATH='' cd -- "$(dirname -- "$0")/../.." && pwd)
fixtures="$root/tests/fixtures/png"
jxl_fixtures="$root/tests/fixtures/jxl"
sources="$root/tests/fixtures/sources"
work=$(mktemp -d)
trap 'rm -rf "$work"' 0
trap 'exit 1' HUP INT TERM
mkdir -p "$fixtures"

# Emit signed/unsigned 32-bit big-endian integers as octal byte escapes.
be32() {
    for v do
        printf '%b' "$(printf '\\0%03o\\0%03o\\0%03o\\0%03o' \
            $(((v >> 24) & 255)) $(((v >> 16) & 255)) \
            $(((v >> 8) & 255)) $((v & 255)))"
    done
}

# Emit a PNG chunk of type $1 whose payload is the file $2: its length, type,
# payload and the CRC-32 of type and payload.
chunk() {
    crc=$({ printf '%s' "$1"; cat "$2"; } | cksum -a crc32b | cut -d' ' -f1)
    be32 "$(wc -c < "$2")"
    printf '%s' "$1"
    cat "$2"
    be32 "$crc"
}

# Copy PNG $1 to $4 with a chunk of type $2 and payload file $3 after IHDR,
# which ends at byte 33 after the 8-byte signature.
insert_chunk() {
    { head -c 33 "$1"; chunk "$2" "$3"; tail -c +34 "$1"; } > "$4"
}

# Copy PNG $1 to $4 with the chunk before IEND, the last 12 bytes.
append_chunk() {
    size=$(wc -c < "$1")
    { head -c $((size - 12)) "$1"; chunk "$2" "$3"; tail -c 12 "$1"; } > "$4"
}

# Twins of JPEG XL fixtures. The JPEG XL files are lossless, so each PNG holds
# the same samples. djxl writes PQ and HLG as 16-bit cICP images, adds an iCCP
# profile and cHRM for older decoders, and adds cLLI for a 1,000-nit PQ target,
# which XL-View does not read. Their iCCP carries a PQ or HLG CICP tag, which
# XL-View rejects on its own, so these also check that cICP takes priority.
for name in pattern-srgb pattern-pq pattern-hlg hdr-p3-pq hdr-srgb-hlg \
    grayscale alpha icc linear-bt2020 animation
do
    djxl "$jxl_fixtures/$name.jxl" "$fixtures/$name.png" --num_threads=1 --quiet
done

# The stored image of an EXIF orientation of 6, which a viewer turns a
# quarter clockwise. djxl writes the turned image, so turn it back.
djxl "$jxl_fixtures/orientation-6.jxl" "$work/orientation-6-turned.png" \
    --num_threads=1 --quiet
# ImageMagick keeps the orientation in a private orNT chunk unless it is reset.
magick "$work/orientation-6-turned.png" -rotate -90 -strip -orient undefined \
    -define png:exclude-chunks=all "$fixtures/orientation-6.png"
exiv2 -M 'set Exif.Image.Orientation 6' "$fixtures/orientation-6.png"

# The EXIF fields and XMP rating of metadata.jxl. exiv2 writes the EXIF in an
# eXIf chunk before the image data. The XMP follows in an iTXt chunk after the
# image data, which only a decoder that reads to the end finds: keyword, its
# NUL, no compression, compression method 0, and empty language and
# translated keyword.
magick "$sources/rgb.ppm" -define png:exclude-chunks=all "$work/metadata.png"
exiv2 \
    -m "$root/scripts/fixtures/metadata.exiv2" \
    "$work/metadata.png"
{
    printf 'XML:com.adobe.xmp\0\0\0\0\0'
    printf '%s' '<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"><rdf:Description xmlns:xmp="http://ns.adobe.com/xap/1.0/" xmp:Rating="4"/></rdf:RDF></x:xmpmeta>'
} > "$work/xmp"
append_chunk "$work/metadata.png" iTXt "$work/xmp" "$fixtures/metadata.png"

# The test pattern with Adam7 interlacing and no color chunks.
magick "$fixtures/pattern-srgb.png" -interlace PNG \
    -define png:exclude-chunks=all "$fixtures/interlaced.png"

# The pixels of alpha.png as a palette with per-entry alpha in tRNS, at the
# 4-bit index depth that ImageMagick picks for six colors. Leaving out only
# ImageMagick's timestamps keeps its cHRM with the sRGB primaries, the only
# color chunk of this file.
magick "$fixtures/alpha.png" -type PaletteAlpha \
    -define png:exclude-chunks=date,tIME,bKGD "$fixtures/palette-trns.png"

# gAMA alone, as written by older encoders: gamma 1/2.2 in units of 1/100,000.
magick "$sources/rgb.ppm" -define png:exclude-chunks=all "$work/untagged.png"
be32 45455 > "$work/gama"
insert_chunk "$work/untagged.png" gAMA "$work/gama" "$fixtures/gamma.png"

# cICP with unspecified primaries (2), which XL-View does not support. The iCCP
# describes the samples instead.
printf '\2\15\0\1' > "$work/cicp-unsupported"
insert_chunk "$fixtures/icc.png" cICP "$work/cicp-unsupported" \
    "$fixtures/icc-cicp-unsupported.png"

# 8-bit narrow-range HLG gray at white (235) and above it (249 and 255), which
# keeps HLG headroom beyond the nominal peak. cICP: BT.2020 primaries (9),
# HLG (18), RGB (0), narrow range (0).
magick -size 1x1 xc:'gray(235)' xc:'gray(249)' xc:'gray(255)' +append \
    -define png:color-type=0 -define png:bit-depth=8 \
    -define png:exclude-chunks=all "$work/hlg-narrow.png"
printf '\11\22\0\0' > "$work/cicp-hlg-narrow"
insert_chunk "$work/hlg-narrow.png" cICP "$work/cicp-hlg-narrow" \
    "$fixtures/hlg-narrow.png"

# 8-bit narrow-range SDR gray below black (0), at black (16), at white (235)
# and above white (255), which clamp to black and white. cICP: sRGB primaries
# (1), gamma 2.2 (4), RGB (0), narrow range (0).
magick -size 1x1 xc:'gray(0)' xc:'gray(16)' xc:'gray(235)' xc:'gray(255)' \
    +append -define png:color-type=0 -define png:bit-depth=8 \
    -define png:exclude-chunks=all "$work/gamma-narrow.png"
printf '\1\4\0\0' > "$work/cicp-gamma-narrow"
insert_chunk "$work/gamma-narrow.png" cICP "$work/cicp-gamma-narrow" \
    "$fixtures/gamma-narrow.png"

# Print each fixture's header and color chunks for manual review before
# committing bytes. The glob also lists a .png file that the script no longer
# writes, so a stale fixture shows up here.
for fixture in "$fixtures"/*.png
do
    magick identify -format '%f: %wx%h %[bit-depth]-bit %[channels] %[interlace]\n' \
        "${fixture}[0]"
done

# Print checksums so reviewers can confirm byte-for-byte reproducibility.
sha256sum "$fixtures"/*.png
