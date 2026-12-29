# JPEG fixtures

The JPEG files are inputs for decoder integration tests. Most are ImageMagick
conversions of the lossless JPEG XL fixtures in `../jxl/` at quality 100
without chroma subsampling, so a JPEG lies within two codes of its JPEG XL
twin, and the tests compare their decoded pixels. The gain map files hold the
base image, gain map and parameters of `../jxl/pattern-gain-map.jxl`. The
script writes their MPF index and metadata segments itself.

## Regenerating

From the repository root, run:

```sh
scripts/fixtures/jpeg.sh
```

The script reads the JPEG XL fixtures, so run `scripts/fixtures/jxl.sh` first
when those change. It overwrites every generated fixture, checks every gain
map file with libultrahdr's probe mode, then prints the size, color space and
orientation of every `.jpg` file in this folder and its SHA-256 checksum for
review. A file that the script no longer writes shows up in that list too.
Running it twice writes identical bytes. The fixtures were last generated
with:

- libjxl command-line tools 0.13.0 (`djxl`)
- ImageMagick 7.1.2 (`magick`)
- Exiv2 0.28.9
- libultrahdr 2.0.2 (`ultrahdr_app`), for the probe only

Review the printed list and the Git diff, then run `cargo test`.

## Fixture groups

| Files | Purpose |
| --- | --- |
| `pattern-srgb.jpg`, `grayscale.jpg`, `icc.jpg` | Twins of the JPEG XL fixtures: the test pattern, 3x2 grayscale, and 3x2 RGB with an Adobe RGB profile. |
| `hdr-srgb-hlg-icc.jpg` | The twin of `hdr-srgb-hlg.jxl`, with HLG named by the CICP tag of its ICC profile. |
| `progressive.jpg` | `pattern-srgb.jpg` as a progressive JPEG. |
| `orientation-6.jpg` | The stored image of `orientation-6.jxl`, with EXIF orientation 6. |
| `metadata.jpg` | The EXIF fields and XMP rating of `metadata.jxl`, in APP1 segments. |
| `cmyk.jpg`, `cmyk-icc.jpg` | 3x2 CMYK, stored as YCCK, without a profile, and with the default profile under another name. |
| `pattern-gain-map.jpg` | ISO 21496-1: a version-only APP2 segment in the primary image, and the metadata of `pattern-gain-map.jxl` in an APP2 segment of the gain map JPEG, which the MPF index lists. The base image carries the BT.2020/BT.709 ICC profile that `djxl` writes. |
| `pattern-gain-map-xmp.jpg` | Ultra HDR: `hdrgm:Version` in the primary image's XMP, and the same parameters as `hdrgm` XMP in the gain map JPEG, with the per-channel gamma in an `rdf:Seq`. |
| `pattern-gain-map-both.jpg` | Both forms, with XMP of other parameters, which the ISO 21496-1 segment outranks. Its gains apply in the alternate color space, which the gain map JPEG describes with the BT.2020 PQ profile of `djxl`, a LUT profile that names its primaries only in a CICP tag. |
| `pattern-gain-map-orientation-6.jpg` | `pattern-gain-map.jpg` with both images stored turned back by a quarter, and EXIF orientation 6 in the primary image. |
