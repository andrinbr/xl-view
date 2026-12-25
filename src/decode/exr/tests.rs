use std::io::Cursor;

use exr::image::write::{WritableImage, layers::WritableLayers};
use exr::prelude::{
    AnyChannel, AnyChannels, Blocks, ChannelDescription, Encoding, FlatSamples, Image,
    ImageAttributes, IntegerBounds, Layer, SpecificChannels,
};

use super::*;
use crate::decode::{DecodeLimits, decode_memory};

fn written<'a, L: WritableLayers<'a>>(image: &'a Image<L>) -> Vec<u8> {
    let mut bytes = Cursor::new(Vec::new());
    image.write().to_buffered(&mut bytes).unwrap();
    bytes.into_inner()
}

fn decode_bytes(bytes: &[u8]) -> DecodeResult {
    decode_memory(bytes, DecodeLimits::from_memory_ceiling_mib(64))
}

#[test]
fn display_window_crops_and_light_without_coverage_shows() {
    // 3x2 pixels at (-1, 1). The upper row has light without coverage, which
    // is the brightest of the image. The lower row is half transparent.
    let channels = SpecificChannels::rgba(|Vec2(x, y): Vec2<usize>| {
        let light = [[4.0, 8.0, 12.0], [1.0, 2.0, 3.0]][y][x];
        (light, light, light, [0.0, 0.5][y])
    });
    let position = LayerAttributes::named("main").with_position(Vec2(-1, 1));
    let layer = Layer::new((3, 2), position, Encoding::FAST_LOSSLESS, channels);
    let mut image = Image::from_layer(layer);
    image.attributes.display_window = IntegerBounds::new((0, 0), (3, 3));
    let decoded = decode_bytes(&written(&image)).unwrap();

    let empty = [0.0; 4];
    let expected = [
        [empty, empty, empty],
        [[8.0, 8.0, 8.0, 0.0], [12.0, 12.0, 12.0, 0.0], empty],
        [[2.0, 2.0, 2.0, 0.5], [3.0, 3.0, 3.0, 0.5], empty],
    ];
    assert_eq!((decoded.width, decoded.height), (3, 3));
    let mut stored = [0.0; 36];
    for (y, row) in (0..).zip(stored.as_chunks_mut::<12>().0) {
        let store = &decoded.store;
        store.read_canonical_row_range_rgba_f32(y, 0, row).unwrap();
    }
    for pixels in [&stored, decoded.store.coarse_pixels()] {
        for (actual, expected) in pixels.iter().zip(expected.as_flattened().as_flattened()) {
            assert!((actual - expected).abs() < 0.01, "{actual} != {expected}");
        }
    }
    assert!((decoded.source_peak.nits() - 12.0 * 203.0).abs() < 1.0);
}

#[test]
fn unnamed_channels_come_before_the_first_layer_with_color() {
    for (names, expected) in [
        (&["A", "B", "G", "R", "Z"][..], Some(vec![3, 2, 1, 0])),
        (&["B", "G", "R", "a.B", "a.G", "a.R"], Some(vec![2, 1, 0])),
        (&["a.Z", "b.x.B", "b.x.G", "b.x.R"], Some(vec![3, 2, 1])),
        // Alpha of another layer does not count.
        (&["Y", "a.A"], Some(vec![0])),
        (&["A", "Y"], Some(vec![1, 0])),
        // Luminance and chroma are a color image.
        (&["BY", "RY", "Y"], None),
        (&["A", "G", "R", "Z"], None),
    ] {
        let channels = names.iter().map(|name| ChannelDescription {
            name: Text::from(*name),
            sample_type: SampleType::F16,
            quantize_linearly: false,
            sampling: Vec2(1, 1),
        });
        let header = Header::new("main".into(), (1, 1), channels.collect());
        assert_eq!(color_channels(&header), expected, "{names:?}");
    }
}

#[test]
fn first_part_with_color_is_shown_and_missing_blocks_are_an_error() {
    // Two parts with a block for each of their two rows.
    let part = |channel: &str, rows: [f32; 2]| {
        let channels = SpecificChannels::build()
            .with_channel(channel)
            .with_pixel_fn(move |Vec2(_, y): Vec2<usize>| (rows[y],));
        let name = LayerAttributes::named(channel);
        Layer::new((1, 2), name, Encoding::UNCOMPRESSED, channels)
    };
    let window = IntegerBounds::from_dimensions((1, 2));
    let image = Image::empty(ImageAttributes::new(window))
        .with_layer(part("Z", [8.0, 9.0]))
        .with_layer(part("Y", [0.25, 0.5]));
    let mut bytes = written(&image);
    assert_eq!(
        decode_bytes(&bytes).unwrap().store.coarse_pixels(),
        [0.25, 0.25, 0.25, 1.0, 0.5, 0.5, 0.5, 1.0]
    );

    // The last block ends with its row, its size and its sample. It now holds
    // the first row again.
    let row = bytes.len() - 12;
    assert_eq!(bytes[row], 1);
    bytes[row] = 0;
    assert!(matches!(decode_bytes(&bytes), Err(DecodeError::Decoder(_))));
}

#[test]
fn sizes_of_damaged_files_do_not_pass_the_memory_limit() {
    let names = "ABCDEFGHIJKLMNOR".chars().map(String::from);
    let channels = names.map(|name| AnyChannel::new(name.as_str(), FlatSamples::F32(vec![0.0])));
    let encoding = Encoding {
        compression: Compression::ZIP16,
        blocks: Blocks::Tiles(Vec2(1, 1)),
        ..Encoding::UNCOMPRESSED
    };
    let channels = AnyChannels::sort(channels.collect());
    let layer = Layer::new((1, 1), LayerAttributes::default(), encoding, channels);
    let bytes = written(&Image::from_layer(layer));
    for (tile, side, blocks) in [
        // The 64 bytes of a pixel times these sizes are 2.9 MB above 2^64.
        ([(1 << 29) + 23_170, (1 << 29) - 23_169], 1 << 20, 1),
        // The offsets of so many blocks take 128 MiB.
        ([1, 1], 1 << 12, 1 << 24),
    ] {
        let mut damaged = bytes.clone();
        for (attribute, values) in [
            (&b"tiles\0tiledesc\0"[..], &tile[..]),
            (b"dataWindow\0box2i\0", &[0, 0, side - 1, side - 1]),
            (b"chunkCount\0int\0", &[blocks]),
        ] {
            let mut names = damaged.windows(attribute.len());
            // The size of the attribute stands between its type and its values.
            let start = names.position(|name| name == attribute).unwrap() + attribute.len() + 4;
            let values: Vec<_> = values.iter().copied().flat_map(i32::to_le_bytes).collect();
            damaged[start..][..values.len()].copy_from_slice(&values);
        }
        assert!(matches!(
            decode_bytes(&damaged),
            Err(DecodeError::DecoderMemoryLimit { .. })
        ));
    }
}

#[test]
fn undefined_samples_do_not_hide_the_image() {
    // Infinite red in primaries wider than BT.2020, which raise it further.
    let mut image = Image::from_channels(
        (2, 1),
        SpecificChannels::rgb(|Vec2(x, _): Vec2<usize>| {
            [(f32::INFINITY, 0.0, 0.0), (f32::NAN, 0.5, 0.5)][x]
        }),
    );
    image.attributes.chromaticities = Some(Chromaticities {
        red: Vec2(0.7347, 0.2653),
        green: Vec2(0.0, 1.0),
        blue: Vec2(0.0001, -0.077),
        white: Vec2(0.32168, 0.33767),
    });
    decode_bytes(&written(&image)).unwrap();
}

#[test]
fn damaged_dwa_counters_are_an_error() {
    let gray_ramp = |size: (usize, usize)| {
        let channels =
            SpecificChannels::build()
                .with_channel("Y")
                .with_pixel_fn(|Vec2(x, _): Vec2<usize>| {
                    (f16::from_f32(f32::from(u8::try_from(x).unwrap()) / 64.0),)
                });
        let encoding = Encoding {
            compression: Compression::DWAA(None),
            ..Encoding::FAST_LOSSLESS
        };
        let layer = Layer::new(size, LayerAttributes::default(), encoding, channels);
        written(&Image::from_layer(layer))
    };
    // The single block of this file is too small to shrink. Its plain samples
    // must not count as counters.
    decode_bytes(&gray_ramp((9, 2))).unwrap();

    let bytes = gray_ramp((64, 32));
    decode_bytes(&bytes).unwrap();
    // The single block starts where the offset table before it says. Its
    // counters follow after its row and its size.
    let block = (8..bytes.len())
        .find(|start| bytes[start - 8..].starts_with(&(*start as u64).to_le_bytes()))
        .unwrap();
    for counter in 0..11 {
        let mut damaged = bytes.clone();
        damaged[block + 8 + counter * 8 + 6] = 1;
        assert!(
            matches!(decode_bytes(&damaged), Err(DecodeError::Decoder(_))),
            "{counter}"
        );
    }
}

#[test]
fn white_luminance_is_the_brightness_of_one() {
    for (declared, unit) in [
        (None, 203.0),
        (Some(100.0), 100.0),
        // The samples are nits.
        (Some(1.0), 1.0),
        (Some(0.0), 203.0),
        (Some(f32::NAN), 203.0),
    ] {
        let attributes = LayerAttributes {
            white_luminance: declared,
            ..LayerAttributes::default()
        };
        let gray = SpecificChannels::build()
            .with_channel("Y")
            .with_pixel_fn(|_: Vec2<usize>| (500.0_f32,));
        let layer = Layer::new((1, 1), attributes, Encoding::UNCOMPRESSED, gray);
        let decoded = decode_bytes(&written(&Image::from_layer(layer))).unwrap();
        assert_eq!(decoded.linear_unit.unwrap().nits, unit, "{declared:?}");
        let nits = decoded.store.coarse_pixels()[0] * 203.0;
        assert!((nits / unit - 500.0).abs() < 0.5, "{declared:?}: {nits}");
    }
}

#[test]
fn integer_color_is_rejected() {
    let channels = SpecificChannels::rgb(|_: Vec2<usize>| (1_u32, 1_u32, 1_u32));
    let bytes = written(&Image::from_channels((1, 1), channels));
    assert!(matches!(decode_bytes(&bytes), Err(DecodeError::Decoder(_))));
}
