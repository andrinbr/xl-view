# TIFF fixtures

The TIFF files are inputs for decoder integration tests. Most are ImageMagick
conversions of the lossless JPEG XL fixtures in `../jxl/`, and the tests
compare their decoded pixels. Together they cover the compression schemes that
XL-View reads: none, PackBits, LZW, Deflate, JPEG and Group 4 fax.

## Regenerating

From the repository root, run:

```sh
scripts/fixtures/tiff.sh
```

The script reads the JPEG XL fixtures, so run `scripts/fixtures/jxl.sh` first
when those change. It overwrites every generated fixture, then prints the tags
of every `.tif` file in this folder and its SHA-256 checksum for review. A file
that the script no longer writes shows up in that list too. Running it twice
writes identical bytes. The fixtures were last generated with:

- libjxl command-line tools 0.13.0 (`djxl`)
- ImageMagick 7.1.2 (`magick`)
- Exiv2 0.28.9
- libtiff 4.7.2 (`tiffset`, and `tiffinfo` for the printed tags)

Review the printed list and the Git diff, then run `cargo test`.

## Fixture groups

| Files | Purpose |
| --- | --- |
| `pattern-srgb.tif`, `grayscale.tif`, `icc.tif` | Twins of the JPEG XL fixtures: the 16-bit test pattern in LZW strips with a predictor, 3x2 grayscale, and 3x2 RGB with an Adobe RGB profile. |
| `hdr-p3-pq-icc.tif` | The 16-bit twin of `hdr-p3-pq.jxl`, with PQ named by the CICP tag of its ICC profile. |
| `alpha.tif`, `alpha-associated.tif` | 3x2 RGB with unassociated and associated alpha. |
| `gray-alpha.tif` | `grayscale.tif` with an opaque alpha channel, two samples per pixel. |
| `tiled.tif` | The test pattern as a big-endian BigTIFF in 240x240 tiles, which the right and bottom edges cut. |
| `ycbcr-jpeg.tif` | The test pattern as JPEG data in YCbCr. |
| `ycbcr.tif` | 3x2 uncompressed YCbCr that states the default coefficients and levels. |
| `orientation-6.tif` | The stored image of `orientation-6.jxl`, with orientation 6. |
| `metadata.tif` | The EXIF fields and XMP rating of `metadata.jxl`, in big-endian order. |
| `linear-highlights.tif` | The twin of the JPEG XL fixture as 16-bit floats up to 4.0, with a linear BT.2020 ICC profile. |
| `linear-highlights-untagged.tif` | The same colors as 32-bit linear sRGB floats without a profile, with the floating-point predictor. |
| `fax4.tif`, `gray-4-bit.tif` | Scans: 10 pixels of 1-bit fax data, where 0 is white, and 3 pixels of 4-bit gray. |
| `cmyk.tif`, `cmyk-alpha.tif`, `cmyk-orientation-6.tif` | 3x2 CMYK without a profile, the same with 50% unassociated alpha, and with orientation 6. |
| `cmyk-16-bit.tif` | 3 pixels of black ink that differ only in their lower 8 bits, with the default profile under another name. |
| `extra-channel.tif` | RGB with a fourth channel that is not alpha, which XL-View ignores. |
| `planar.tif` | RGB with separate color planes, which XL-View rejects. |
