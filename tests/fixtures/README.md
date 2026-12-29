# Test fixtures

Decoder tests read checked-in images from one folder per codec. Each codec has
its own generator script, so its fixtures can be regenerated without the other
codecs' tools.

| Folder | Contents | Generator |
| --- | --- | --- |
| `sources/` | Small source images shared by every codec. | Checked in by hand. |
| `jxl/` | JPEG XL fixtures and JPEG XL box payloads. See [jxl/README.md](jxl/README.md). | `scripts/fixtures/jxl.sh` |
| `png/` | PNG fixtures, mostly converted from the JPEG XL fixtures. See [png/README.md](png/README.md). | `scripts/fixtures/png.sh` |
| `jpeg/` | JPEG fixtures, mostly converted from the JPEG XL fixtures, and gain map files. See [jpeg/README.md](jpeg/README.md). | `scripts/fixtures/jpeg.sh` |
| `tiff/` | TIFF fixtures, mostly converted from the JPEG XL fixtures. See [tiff/README.md](tiff/README.md). | `scripts/fixtures/tiff.sh` |
| `exr/` | OpenEXR fixtures, mostly converted from the JPEG XL fixtures. See [exr/README.md](exr/README.md). | `scripts/fixtures/exr.sh` |

## Naming

File names are lowercase kebab-case. The image content comes first, then the
primaries, transfer function and feature. `-xyb` comes last and marks lossy
XYB VarDCT JPEG XL files.

When a new codec supports a capability, its fixture reuses the shared name with
its own extension and is encoded from the same source. For example,
`png/alpha.png` matches `jxl/alpha.jxl`. The shared names are:

- `pattern-srgb`, `pattern-hlg`, `pattern-pq`, `pattern-gain-map`
- `grayscale`, `alpha`, `alpha-associated`, `orientation-6`
- `icc`, `metadata`, `animation`, `cmyk`
- `hdr-p3-pq`, `hdr-srgb-hlg`, `hdr-p3-pq-icc`, `linear-bt2020`,
  `linear-highlights`

Fixtures for codec-specific behavior, such as XYB, hidden frames or the HLG
headroom of floating-point JPEG XL, stay in that codec's folder only.

## Sources

| File | Contents |
| --- | --- |
| `rgb.ppm` | 3x2 ASCII RGB: red, green and blue, then white, 50% gray and black. |
| `grayscale.pgm` | 3x2 ASCII grayscale. |
| `hdr.pfm` | 3x1 float RGB HDR signals for the gamut-conversion fixtures. |
| `gray-hdr.pfm` | 3x1 float grayscale HDR signals. |
| `hlg-extended.pfm` | 3x1 float RGB with HLG signals up to 1.2, above the nominal 1.0. |

The generator scripts create the larger inputs, such as the test pattern and
the ramps, from ImageMagick formulas.
