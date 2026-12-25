# OpenEXR fixtures

The OpenEXR files are inputs for decoder integration tests, which compare their
decoded pixels with the JPEG XL fixtures in `../jxl/`. The unit tests in
`src/decode/exr/tests.rs` write their own files in memory for what the tools
below cannot write: gray images, layers, alpha and display windows.

## Regenerating

From the repository root, run:

```sh
scripts/fixtures/exr.sh
```

The script reads the JPEG XL fixtures, so run `scripts/fixtures/jxl.sh` first
when those change. It overwrites every generated fixture, then prints the header
of every `.exr` file in this folder and its SHA-256 checksum for review. A file
that the script no longer writes shows up in that list too. Running it twice
writes identical bytes. The fixtures were last generated with:

- libjxl command-line tools 0.13.0 (`djxl`)
- ImageMagick 7.1.2 (`magick`)
- OpenEXR 3.5.5 (`exrstdattr`, `exrmaketiled`, and `exrheader` for the printed
  headers)

Review the printed list and the Git diff, then run `cargo test`.

## Fixture groups

| Files | Purpose |
| --- | --- |
| `linear-highlights.exr` | The twin of the JPEG XL fixture with values up to 4.0, in BT.2020 by its attributes and with run-length encoding. |
| `tiled.exr` | The test pattern in 240x240 tiles, which the right and bottom edges cut, with smaller copies of the image. |
| `metadata.exr` | 3x2 RGB with the attributes that XL-View shows. |
