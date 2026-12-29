#!/bin/sh
set -eu

root=$(CDPATH='' cd -- "$(dirname -- "$0")/../.." && pwd)
fixtures="$root/tests/fixtures/jpeg"
jxl_fixtures="$root/tests/fixtures/jxl"
sources="$root/tests/fixtures/sources"
work=$(mktemp -d)
trap 'rm -rf "$work"' 0
trap 'exit 1' HUP INT TERM
mkdir -p "$fixtures"

# Emit unsigned 16-bit big-endian integers as octal byte escapes.
be16() {
    for v do
        printf '%b' "$(printf '\\0%03o\\0%03o' $(((v >> 8) & 255)) $((v & 255)))"
    done
}

# Emit signed/unsigned 32-bit big-endian integers as octal byte escapes.
be32() {
    for v do
        printf '%b' "$(printf '\\0%03o\\0%03o\\0%03o\\0%03o' \
            $(((v >> 24) & 255)) $(((v >> 16) & 255)) \
            $(((v >> 8) & 255)) $((v & 255)))"
    done
}

# Emit a JPEG marker segment: 0xFF, the marker byte $1 as an octal escape,
# the 2-byte length that counts itself, then the payload file $2.
segment() {
    printf '\377%b' "$1"
    be16 $(($(wc -c < "$2") + 2))
    cat "$2"
}

# Quality 100 without chroma subsampling keeps a JPEG within a few codes of
# its lossless JPEG XL twin.
to_jpeg() {
    magick "$1" -quality 100 -sampling-factor 4:4:4 "$2"
}

# Twins of JPEG XL fixtures: the test pattern, 3x2 grayscale, 3x2 RGB with an
# Adobe RGB profile, and 3x1 HLG with sRGB primaries. ImageMagick copies the ICC
# profile from the PNG's iCCP. JPEG has no other way to name HLG.
for name in pattern-srgb grayscale icc hdr-srgb-hlg
do
    djxl "$jxl_fixtures/$name.jxl" "$work/$name.png" --num_threads=1 --quiet
done
to_jpeg "$work/pattern-srgb.png" "$fixtures/pattern-srgb.jpg"
to_jpeg "$work/icc.png" "$fixtures/icc.jpg"
to_jpeg "$work/hdr-srgb-hlg.png" "$fixtures/hdr-srgb-hlg-icc.jpg"
magick "$work/grayscale.png" -type Grayscale -quality 100 "$fixtures/grayscale.jpg"
magick "$work/pattern-srgb.png" -interlace JPEG -quality 100 \
    -sampling-factor 4:4:4 "$fixtures/progressive.jpg"

# The stored image of an EXIF orientation of 6, which a viewer turns a
# quarter clockwise. djxl writes the turned image, so turn it back.
djxl "$jxl_fixtures/orientation-6.jxl" "$work/orientation-6-turned.png" \
    --num_threads=1 --quiet
magick "$work/orientation-6-turned.png" -rotate -90 -strip -orient undefined \
    -quality 100 -sampling-factor 4:4:4 "$fixtures/orientation-6.jpg"
exiv2 -M 'set Exif.Image.Orientation 6' "$fixtures/orientation-6.jpg"

# The EXIF fields and XMP rating of metadata.jxl, in APP1 segments.
to_jpeg "$sources/rgb.ppm" "$fixtures/metadata.jpg"
exiv2 \
    -m "$root/scripts/fixtures/metadata.exiv2" \
    -M 'set Xmp.xmp.Rating 4' \
    "$fixtures/metadata.jpg"

# The bundled CMYK profile under another name, which tells it from the default.
sed 's/uCMY/test/' "$root/assets/icc/CGATS001Compat-v2-micro.icc" \
    > "$work/cmyk.icc"

# CMYK without and with a profile, stored as YCCK.
magick "$sources/rgb.ppm" -colorspace CMYK -quality 100 "$fixtures/cmyk.jpg"
magick "$sources/rgb.ppm" -colorspace CMYK -profile "$work/cmyk.icc" \
    -quality 100 "$fixtures/cmyk-icc.jpg"

# Gain map files with the base image, gain map and parameters of
# pattern-gain-map.jxl. The base image keeps its BT.2020/BT.709 encoding in the
# ICC profile that djxl writes and ImageMagick copies.
djxl "$jxl_fixtures/pattern-gain-map.jxl" "$work/base.png" --num_threads=1 --quiet
to_jpeg "$work/base.png" "$work/base.jpg"
# The gain map, computed like jxl.sh does: see its formula there.
djxl "$jxl_fixtures/pattern-gain-map.jxl" "$work/base-linear.pfm" \
    --output_format=pfm --color_space=RGB_D65_202_Rel_Lin \
    --num_threads=1 --quiet
djxl "$jxl_fixtures/pattern-hlg.jxl" "$work/hlg-linear.pfm" \
    --output_format=pfm --color_space=RGB_D65_202_Rel_Lin \
    --display_nits=1000 --num_threads=1 --quiet
magick "$work/base-linear.pfm" "$work/hlg-linear.pfm" \
    -set colorspace RGB \
    -channel RGB \
    -fx '(log((v*(1000.0/203.0)+1.0/64.0)/(u+1.0/64.0))/log(2.0)+1.5)/4.0' \
    -channel R -evaluate Pow 1.25 \
    -channel B -evaluate Pow 0.75 \
    +channel -depth 8 \
    "$work/gain-map.ppm"
to_jpeg "$work/gain-map.ppm" "$work/gain-map.jpg"

# The same images stored turned back by a quarter, for EXIF orientation 6.
magick "$work/base.png" -rotate -90 -quality 100 -sampling-factor 4:4:4 \
    "$work/base-orientation-6.jpg"
exiv2 -M 'set Exif.Image.Orientation 6' "$work/base-orientation-6.jpg"
magick "$work/gain-map.ppm" -rotate -90 -quality 100 -sampling-factor 4:4:4 \
    "$work/gain-map-orientation-6.jpg"

# Metadata segments. XMP sits in APP1 (\341) after its namespace and a NUL,
# ISO 21496-1 in APP2 (\342) after its URN and a NUL.
xmp() {
    printf 'http://ns.adobe.com/xap/1.0/\0'
    printf '%s' '<x:xmpmeta xmlns:x="adobe:ns:meta/"><rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">'
    printf '%s' "<rdf:Description xmlns:hdrgm=\"http://ns.adobe.com/hdr-gain-map/1.0/\" $1</rdf:Description>"
    printf '%s' '</rdf:RDF></x:xmpmeta>'
}
iso='urn:iso:std:iso:ts:21496:-1'
# The primary image announces the gain map: hdrgm:Version for Ultra HDR, the
# ISO 21496-1 versions for ISO.
xmp 'hdrgm:Version="1.0">' > "$work/primary-xmp"
{ printf '%s\0' "$iso"; be32 0; } > "$work/primary-iso"
# The parameters of pattern-gain-map.jxl as Ultra HDR XMP, with the per-channel
# gamma in an rdf:Seq: gain range -1.5 to 2.5 stops, gamma 1.25, 1 and 0.75,
# 1/64 offsets and 2.3 stops of headroom.
xmp 'hdrgm:Version="1.0" hdrgm:GainMapMin="-1.5" hdrgm:GainMapMax="2.5"
    hdrgm:OffsetSDR="0.015625" hdrgm:OffsetHDR="0.015625"
    hdrgm:HDRCapacityMin="0" hdrgm:HDRCapacityMax="2.3"><hdrgm:Gamma><rdf:Seq>
    <rdf:li>1.25</rdf:li><rdf:li>1</rdf:li><rdf:li>0.75</rdf:li>
    </rdf:Seq></hdrgm:Gamma>' > "$work/map-xmp"
# Other parameters, which a file with both forms must ignore.
xmp 'hdrgm:Version="1.0" hdrgm:GainMapMax="4" hdrgm:HDRCapacityMax="4">' \
    > "$work/map-xmp-ignored"
# The same parameters as the jhgm box of jxl.sh, see the field list there,
# with the flags $1: \300 for gains in the base color space, \200 for gains in
# the alternate color space.
iso_metadata() {
    printf '%s\0' "$iso"
    printf '\0\0\0\0%b' "$1"
    be32 0 1 23 10 \
        -3 2 5 2 5 4 1 64 1 64 \
        -3 2 5 2 1 1 1 64 1 64 \
        -3 2 5 2 3 4 1 64 1 64
}
iso_metadata '\300' > "$work/map-iso"
iso_metadata '\200' > "$work/map-iso-alternate"
# The alternate color space as the BT.2020 PQ profile of djxl, a LUT profile
# whose CICP tag names its primaries, in an APP2 segment after its name, a
# NUL, and the number of this chunk and of all chunks. BT.2020 is also the
# base image's color space, so the gains do not change.
djxl "$jxl_fixtures/pattern-pq.jxl" "$work/pq.png" --num_threads=1 --quiet
magick "$work/pq.png" "$work/pq.icc"
{ printf 'ICC_PROFILE\0\1\1'; cat "$work/pq.icc"; } > "$work/map-icc"

# Write segment files of metadata payloads: segments OUTPUT MARKER PAYLOAD...
segments() {
    output=$1
    shift
    : > "$output"
    while [ $# -gt 0 ]
    do
        segment "$1" "$2" >> "$output"
        shift 2
    done
}

# Write an Ultra HDR or ISO 21496-1 file $5: base image $1 with the segment
# file $3 and an MPF segment after its SOI, then gain map image $2 with the
# segment file $4 after its SOI.
container() {
    { head -c 2 "$2"; cat "$4"; tail -c +3 "$2"; } > "$work/map-image"
    map_size=$(wc -c < "$work/map-image")
    extra=$(wc -c < "$3")
    # The MPF segment takes 90 bytes: marker and length, MPF and its NUL, and
    # 82 bytes of TIFF data. MPF offsets count from its TIFF header, which
    # follows the SOI, the other segments, the marker, length and MPF\0.
    tiff=$((extra + 10))
    primary_size=$(($(wc -c < "$1") + extra + 90))
    {
        printf 'MPF\0'
        # Big-endian TIFF header with the IFD at byte 8, then three fields:
        # MPF version 0100, two images, and 32 bytes of entries at byte 50.
        printf 'MM\0*'
        be32 8
        be16 3
        be16 45056 7
        be32 4
        printf '0100'
        be16 45057 4
        be32 1 2
        be16 45058 7
        be32 32 50
        be32 0
        # The primary image (a baseline JPEG, 0x030000) at offset 0, then the
        # gain map. Each entry ends with two dependent-image fields.
        be32 196608 "$primary_size" 0
        be16 0 0
        be32 0 "$map_size" $((primary_size - tiff))
        be16 0 0
    } > "$work/mpf"
    {
        head -c 2 "$1"
        cat "$3"
        segment '\342' "$work/mpf"
        tail -c +3 "$1"
        cat "$work/map-image"
    } > "$5"
}

segments "$work/primary-iso-segments" '\342' "$work/primary-iso"
segments "$work/map-iso-segments" '\342' "$work/map-iso"
container "$work/base.jpg" "$work/gain-map.jpg" "$work/primary-iso-segments" \
    "$work/map-iso-segments" "$fixtures/pattern-gain-map.jpg"
container "$work/base-orientation-6.jpg" "$work/gain-map-orientation-6.jpg" \
    "$work/primary-iso-segments" "$work/map-iso-segments" \
    "$fixtures/pattern-gain-map-orientation-6.jpg"
segments "$work/primary-xmp-segments" '\341' "$work/primary-xmp"
segments "$work/map-xmp-segments" '\341' "$work/map-xmp"
container "$work/base.jpg" "$work/gain-map.jpg" "$work/primary-xmp-segments" \
    "$work/map-xmp-segments" "$fixtures/pattern-gain-map-xmp.jpg"
segments "$work/primary-both-segments" '\341' "$work/primary-xmp" \
    '\342' "$work/primary-iso"
segments "$work/map-both-segments" '\341' "$work/map-xmp-ignored" \
    '\342' "$work/map-iso-alternate" '\342' "$work/map-icc"
container "$work/base.jpg" "$work/gain-map.jpg" "$work/primary-both-segments" \
    "$work/map-both-segments" "$fixtures/pattern-gain-map-both.jpg"

# libultrahdr reads both metadata forms. Its probe mode checks that every
# gain map file is one it understands.
for fixture in "$fixtures"/pattern-gain-map*.jpg
do
    ultrahdr_app -m 1 -P -j "$fixture" > "$work/probe" 2>&1 ||
        { cat "$work/probe"; echo "libultrahdr rejects $fixture" >&2; exit 1; }
done

# Print each fixture's size, color space and orientation for manual review
# before committing bytes. The glob also lists a .jpg file that the script no
# longer writes, so a stale fixture shows up here.
for fixture in "$fixtures"/*.jpg
do
    magick identify -format '%f: %wx%h %[colorspace] %[orientation]\n' "$fixture"
done

# Print checksums so reviewers can confirm byte-for-byte reproducibility.
sha256sum "$fixtures"/*.jpg
