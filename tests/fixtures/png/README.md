# PNG fixtures

The PNG files are inputs for decoder integration tests. Most are `djxl`
conversions of the lossless JPEG XL fixtures in `../jxl/`, so a PNG holds the
same samples as its JPEG XL twin, and the tests compare their decoded pixels.
The others are ImageMagick and Exiv2 edits of those conversions or of the
shared `../sources/` images. A few chunks are spliced in by the script itself.

## Regenerating

From the repository root, run:

```sh
scripts/fixtures/png.sh
```

The script reads the JPEG XL fixtures, so run `scripts/fixtures/jxl.sh` first
when those change. It overwrites every generated fixture, then prints the
header of every `.png` file in this folder and its SHA-256 checksum for
review. A file that the script no longer writes shows up in that list too.
Running it twice writes identical bytes. The fixtures were last generated
with:

- libjxl command-line tools 0.13.0 (`djxl`)
- ImageMagick 7.1.2 (`magick`)
- Exiv2 0.28.9
- GNU coreutils 9.11 (`cksum -a crc32b` for chunk CRCs)

Review the printed headers and the Git diff, then run `cargo test`.

## Fixture groups

| Files | Purpose |
| --- | --- |
| `pattern-{srgb,pq,hlg}.png`, `hdr-p3-pq.png`, `hdr-srgb-hlg.png` | `djxl` twins of the JPEG XL fixtures. PQ and HLG are 16-bit with cICP, plus an iCCP whose profile has a PQ or HLG CICP tag. A test removes the cICP to check that the iCCP alone gives the same image. `djxl` adds cLLI to `hdr-p3-pq.png` for its 1,000-nit target, which XL-View does not read. |
| `grayscale.png`, `alpha.png`, `icc.png`, `linear-bt2020.png` | `djxl` twins: 8-bit grayscale, straight alpha, an Adobe RGB iCCP, and linear BT.2020 through cICP. |
| `animation.png` | APNG twin of `animation.jxl`. Its static image is the first frame. |
| `orientation-6.png` | The stored image of `orientation-6.jxl`, with EXIF orientation 6 in an eXIf chunk before the image data. |
| `metadata.png` | The EXIF fields and XMP Rating of `metadata.jxl`: EXIF in an eXIf chunk before the image data, XMP in an iTXt chunk after it. |
| `interlaced.png` | `pattern-srgb.png` with Adam7 interlacing and no color chunks, which makes it sRGB. |
| `palette-trns.png` | `alpha.png` as a 4-bit palette with per-entry alpha in tRNS. Its only color chunk is cHRM. |
| `gamma.png` | `rgb.ppm` with gAMA as its only color chunk. |
| `hlg-narrow.png` | 8-bit narrow-range HLG gray at 235, 249 and 255, with cICP `9/18/0/0`. The last two lie above white and keep their headroom. |
| `gamma-narrow.png` | 8-bit narrow-range gamma 2.2 gray at 0, 16, 235 and 255, with cICP `1/4/0/0`. SDR clamps the first and last to black and white. |
| `icc-cicp-unsupported.png` | `icc.png` with cICP primaries 2 (unspecified), which XL-View does not support. It uses the iCCP instead, so the image decodes like `icc.png`. |
