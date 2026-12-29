use std::path::PathBuf;

use tiff::encoder::TiffEncoder;
use tiff::encoder::colortype::RGB32Float;
use xl_view::color::HDR_REFERENCE_WHITE_NITS;
use xl_view::decode::{
    DecodeError, DecodeLimits, DecodedImage, HISTOGRAM_BINS_PER_STOP,
    HISTOGRAM_REFERENCE_WHITE_BIN, LinearUnit, SourceColorEncoding, SourceDynamicRange,
    TILE_GUTTER, TILE_SIZE, decode_file, decode_memory,
};
use xl_view::metadata::{Direction, ExifMetadata, Location};

fn fixture(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures")
        .join(name)
}

/// The bytes of a PNG fixture without the chunk of the given type.
fn png_without_chunk(name: &str, chunk_type: &[u8]) -> Vec<u8> {
    let mut bytes = std::fs::read(fixture(name)).unwrap();
    // A chunk is the length of its data, its type, the data and a checksum. All
    // but the data take 4 bytes each.
    let start = bytes
        .windows(4)
        .position(|window| window == chunk_type)
        .unwrap()
        - 4;
    let length = u32::from_be_bytes(*bytes[start..].first_chunk().unwrap());
    bytes.drain(start..start + 12 + usize::try_from(length).unwrap());
    bytes
}

fn assert_near(actual: f32, expected: f32, tolerance: f32) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "expected {expected}, got {actual} (tolerance {tolerance})"
    );
}

fn pixels(image: &DecodedImage) -> &[f32] {
    assert_eq!(
        image.store.coarse_downsample(),
        1,
        "correctness fixtures should retain a full-resolution preview"
    );
    image.store.coarse_pixels()
}

#[test]
fn controlled_transfer_fixtures_preserve_metadata_and_working_space_values() {
    for (name, expected_transfer, expected_range, expected_hdr, intensity_target, expected) in [
        (
            "jxl/pattern-srgb.jxl",
            "sRGB",
            SourceDynamicRange::Sdr,
            false,
            None,
            [0.014_187_302, 0.348_052_9, 1.0],
        ),
        (
            "jxl/pattern-pq.jxl",
            "PQ",
            SourceDynamicRange::Pq,
            true,
            Some(10_000.0),
            [0.002_870_307_3, 1.516_745_8, 49.261_086],
        ),
        (
            "jxl/pattern-hlg.jxl",
            "HLG",
            SourceDynamicRange::Hlg,
            true,
            Some(1_000.0),
            [0.008_818_784, 0.478_998_93, 4.926_109],
        ),
    ] {
        let decoded = decode_file(&fixture(name), DecodeLimits::from_memory_ceiling_mib(64))
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        assert!(decoded.width > 0);
        assert!(decoded.height > 0);
        assert_eq!(
            pixels(&decoded).len(),
            decoded.width as usize * decoded.height as usize * 4
        );
        assert_eq!(decoded.source_dynamic_range, expected_range);
        assert_eq!(decoded.hdr_source, expected_hdr);
        assert!(pixels(&decoded).iter().all(|sample| sample.is_finite()));
        let SourceColorEncoding::Enumerated {
            transfer_function, ..
        } = &decoded.metadata.color_encoding
        else {
            panic!("fixture should use an enumerated color encoding");
        };
        assert_eq!(transfer_function, expected_transfer);

        let final_red = pixels(&decoded)[pixels(&decoded).len() - 4];
        if let Some(intensity_target) = intensity_target {
            assert_near(
                final_red,
                intensity_target / HDR_REFERENCE_WHITE_NITS,
                0.001,
            );
            assert_near(
                decoded
                    .metadata
                    .tone_mapping
                    .as_ref()
                    .unwrap()
                    .intensity_target_nits,
                intensity_target,
                0.5,
            );
        } else {
            // Generated ICC colorants round to s15Fixed16. White differs by
            // 3.1e-5 before final f16 packing (where it still becomes exactly 1.0).
            assert_near(final_red, 1.0, 0.000_05);
        }

        for (x, expected) in [0, decoded.width as usize / 2, decoded.width as usize - 1]
            .into_iter()
            .zip(expected)
        {
            // Encoded samples round to f16 before linearization. Half an ULP
            // produces up to ~0.1% SDR and ~0.25% PQ/HLG luminance error away
            // from black. Keep it relative to luminance instead of granting
            // dark patches a large absolute HDR tolerance.
            // A double-precision sweep of 1,000,001 encoded values in [0.05, 1]
            // measured at most 0.2441% PQ and 0.1598% HLG error from f16 input.
            let relative = if decoded.source_dynamic_range == SourceDynamicRange::Sdr {
                0.001
            } else {
                0.0025
            };
            assert_near(
                pixels(&decoded)[x * 4],
                expected,
                expected.abs() * relative + 0.000_01,
            );
        }
    }
}

#[test]
fn pq_and_hlg_present_their_measured_peak_but_keep_the_target() {
    // (fixture, target, measured peak)
    for (name, target, peak) in [
        ("jxl/pattern-pq.jxl", 10_000.0_f64, 10_000.0),
        ("jxl/ramp-hlg-2000.jxl", 2_000.0, 2_000.0),
        // Content below the target,
        ("jxl/hdr-srgb-hlg.jxl", 1_000.0, 211.2),
        ("jxl/gray-d50-pq-xyb.jxl", 1_000.0, 982.9),
        // or above it, which is not capped.
        ("jxl/hdr-p3-pq.jxl", 1_000.0, 1_531.1),
        ("jxl/hlg-extended.jxl", 1_000.0, 1_927.4),
    ] {
        let image = decode_file(&fixture(name), DecodeLimits::from_memory_ceiling_mib(64)).unwrap();
        let measured = image.source_peak.nits();
        assert!((measured - peak).abs() < 0.1, "{name}: {measured}");
        // None of these fixtures has glints to leave out, so it is the brightest
        // visible channel, before f16 storage rounding.
        let stored = pixels(&image)
            .as_chunks::<4>()
            .0
            .iter()
            .filter(|pixel| pixel[3] > 0.0)
            .map(|pixel| pixel[0].max(pixel[1]).max(pixel[2]))
            .fold(0.0_f32, f32::max);
        let stored = f64::from(stored * HDR_REFERENCE_WHITE_NITS);
        assert!(
            (stored - measured).abs() <= measured / 2_048.0,
            "{name}: {stored}"
        );
        assert_eq!(
            image.intensity_target.unwrap().nits().to_bits(),
            target.to_bits()
        );
        // The target, not the measured peak, supports the HDR claim.
        assert!(image.hdr_source, "{name}");
    }
}

#[test]
fn histogram_ends_in_the_bin_of_the_measured_peak() {
    let path = fixture("jxl/hdr-p3-pq.jxl");
    let image = decode_file(&path, DecodeLimits::from_memory_ceiling_mib(64)).unwrap();
    let highest = image.histogram.iter().rposition(|count| *count > 0);
    // The 1,531-nit peak is 2.9 stops above reference white, in the bin from
    // 1,489 to 1,624 nits.
    assert_eq!(
        highest,
        Some(HISTOGRAM_REFERENCE_WHITE_BIN + 2 * HISTOGRAM_BINS_PER_STOP + 7)
    );
}

#[test]
fn hdr_brightness_ramps_reach_their_declared_peaks() {
    for (name, dynamic_range, peak_nits) in [
        ("jxl/ramp-hlg-1000.jxl", SourceDynamicRange::Hlg, 1_000.0),
        ("jxl/ramp-hlg-2000.jxl", SourceDynamicRange::Hlg, 2_000.0),
        ("jxl/ramp-pq-1000.jxl", SourceDynamicRange::Pq, 1_000.0),
        ("jxl/ramp-pq-10000.jxl", SourceDynamicRange::Pq, 10_000.0),
    ] {
        let decoded =
            decode_file(&fixture(name), DecodeLimits::from_memory_ceiling_mib(4)).unwrap();
        assert_eq!((decoded.width, decoded.height), (1_024, 64));
        assert_eq!(decoded.source_dynamic_range, dynamic_range);
        assert_near(
            decoded
                .metadata
                .tone_mapping
                .as_ref()
                .unwrap()
                .intensity_target_nits,
            peak_nits,
            f32::EPSILON,
        );

        let first_row = &pixels(&decoded)[..decoded.width as usize * 4];
        let mut previous = f32::NEG_INFINITY;
        for pixel in first_row.as_chunks::<4>().0 {
            assert!(previous <= pixel[0]);
            previous = pixel[0];
        }
        let midpoint = decoded.width / 2;
        let midpoint_index = usize::try_from(midpoint).unwrap();
        let midpoint = f32::from(u16::try_from(midpoint).unwrap());
        let maximum_x = f32::from(u16::try_from(decoded.width - 1).unwrap());
        assert_near(
            first_row[midpoint_index * 4],
            peak_nits * midpoint / maximum_x / HDR_REFERENCE_WHITE_NITS,
            // Bound HDR error relative to luminance: f16 quantization occurs
            // before the steep inverse transfer, including for 10,000-nit PQ.
            peak_nits * midpoint / maximum_x / HDR_REFERENCE_WHITE_NITS * 0.0025 + 0.000_01,
        );
        let final_pixel = &first_row[(decoded.width as usize - 1) * 4..];
        for channel in &final_pixel[..3] {
            assert_near(*channel, peak_nits / HDR_REFERENCE_WHITE_NITS, 0.02);
        }
    }
}

#[test]
fn srgb_primaries_are_converted_to_linear_bt2020() {
    let decoded = decode_file(
        &fixture("jxl/pattern-srgb.jxl"),
        DecodeLimits::from_memory_ceiling_mib(64),
    )
    .unwrap();
    assert_eq!((decoded.width, decoded.height), (1_024, 1_024));

    // Independently evaluated columns of the standard D65
    // linear-BT.709/sRGB-to-linear-BT.2020 conversion matrix. The fixture's
    // final column contains full-intensity blue, green, and red ramp pixels.
    for (y, expected) in [
        (576, [0.043_313_067, 0.011_362_316, 0.895_595_25]),
        (640, [0.329_283_03, 0.919_540_4, 0.088_013_31]),
        (768, [0.627_403_9, 0.069_097_29, 0.016_391_44]),
    ] {
        let offset = (y * decoded.width as usize + decoded.width as usize - 1) * 4;
        let actual = &pixels(&decoded)[offset..offset + 4];
        for (actual, expected) in actual[..3].iter().zip(expected) {
            assert_near(*actual, expected, 0.000_1);
        }
        assert_near(actual[3], 1.0, f32::EPSILON);
    }
}

#[test]
fn grayscale_is_expanded_to_rgb() {
    let decoded = decode_file(
        &fixture("jxl/grayscale.jxl"),
        DecodeLimits::from_memory_ceiling_mib(4),
    )
    .unwrap();
    assert_eq!((decoded.width, decoded.height), (3, 2));
    for rgba in pixels(&decoded).as_chunks::<4>().0 {
        assert_near(rgba[0], rgba[1], f32::EPSILON);
        assert_near(rgba[1], rgba[2], f32::EPSILON);
        assert_near(rgba[3], 1.0, f32::EPSILON);
    }
}

#[test]
fn linear_bt2020_passes_through_the_canonical_cms_request() {
    let decoded = decode_file(
        &fixture("jxl/linear-bt2020.jxl"),
        DecodeLimits::from_memory_ceiling_mib(4),
    )
    .unwrap();
    let SourceColorEncoding::Enumerated {
        primaries,
        transfer_function,
        ..
    } = &decoded.metadata.color_encoding
    else {
        panic!("fixture should have an enumerated color encoding");
    };
    assert_eq!(primaries.as_deref(), Some("BT.2020"));
    assert_eq!(transfer_function, "Linear");
    assert_eq!(decoded.source_dynamic_range, SourceDynamicRange::Linear);
    assert_eq!(
        decoded.linear_unit,
        Some(LinearUnit {
            nits: 203.0,
            assumed: true
        })
    );
    assert!(!decoded.hdr_source);
    assert_eq!(decoded.source_peak.nits().to_bits(), 203.0_f64.to_bits());
    assert_near(pixels(&decoded)[0], 1.0, 0.000_01);
    assert_near(pixels(&decoded)[1], 0.0, 0.000_01);
    assert_near(pixels(&decoded)[2], 0.0, 0.000_01);
}

#[test]
fn orientation_is_applied_once_by_the_decoder() {
    let decoded = decode_file(
        &fixture("jxl/orientation-6.jxl"),
        DecodeLimits::from_memory_ceiling_mib(4),
    )
    .unwrap();
    assert_eq!((decoded.width, decoded.height), (2, 3));

    let top_left = &pixels(&decoded)[0..3];
    let bottom_left = &pixels(&decoded)[(2 * decoded.width as usize * 4)..][..3];
    assert!(top_left.iter().all(|channel| *channel > 0.99));
    assert!(bottom_left.iter().all(|channel| channel.abs() < 0.000_01));
}

#[test]
fn straight_and_associated_alpha_return_the_same_working_pixels() {
    let decoded = decode_file(
        &fixture("jxl/alpha.jxl"),
        DecodeLimits::from_memory_ceiling_mib(4),
    )
    .unwrap();
    assert_near(pixels(&decoded)[3], 1.0, f32::EPSILON);
    assert_near(pixels(&decoded)[7], 128.0 / 255.0, 0.000_01);
    assert_near(pixels(&decoded)[11], 0.0, f32::EPSILON);

    let associated = decode_file(
        &fixture("jxl/alpha-associated.jxl"),
        DecodeLimits::from_memory_ceiling_mib(4),
    )
    .unwrap();
    for (straight, associated) in pixels(&decoded)
        .as_chunks::<4>()
        .0
        .iter()
        .zip(pixels(&associated).as_chunks::<4>().0)
    {
        assert_near(straight[3], associated[3], 0.000_01);
        if straight[3] > 0.0 {
            for channel in 0..3 {
                assert_near(straight[channel], associated[channel], 0.005);
            }
        } else {
            assert!(
                associated[..3]
                    .iter()
                    .all(|channel| channel.abs() < f32::EPSILON)
            );
        }
    }
}

#[test]
fn icc_profile_is_reported_and_applied() {
    let icc = decode_file(
        &fixture("jxl/icc.jxl"),
        DecodeLimits::from_memory_ceiling_mib(4),
    )
    .unwrap();
    assert!(matches!(
        &icc.metadata.color_encoding,
        SourceColorEncoding::Icc {
            description: Some(name),
            profile_bytes: 21_012,
            ..
        } if name == "Compatible with Adobe RGB (1998)"
    ));
    assert_eq!((icc.width, icc.height), (3, 2));
    for (actual, expected) in pixels(&icc).as_chunks::<4>().0.iter().zip([
        [0.877_19, 0.096_56, 0.022_83, 1.0],
        [0.077_64_f32, 0.891_48, 0.042_97, 1.0],
        [0.045_05, 0.011_72, 0.933_59, 1.0],
    ]) {
        for channel in 0..4 {
            assert_near(actual[channel], expected[channel], 0.001);
        }
    }
}

#[test]
fn animation_first_frame_pixels_are_stable() {
    // Red then blue. The hidden red frame of the second file shows only blue.
    for (name, expected) in [
        ("jxl/animation.jxl", [0.627_40_f32, 0.069_10, 0.016_39, 1.0]),
        (
            "jxl/animation-hidden-frame.jxl",
            [0.043_32_f32, 0.011_36, 0.895_61, 1.0],
        ),
    ] {
        let animation =
            decode_file(&fixture(name), DecodeLimits::from_memory_ceiling_mib(4)).unwrap();
        assert_eq!((animation.width, animation.height), (2, 2));
        for pixel in pixels(&animation).as_chunks::<4>().0 {
            for (actual, expected) in pixel.iter().zip(expected) {
                assert_near(*actual, expected, 0.001);
            }
        }
    }
}

#[test]
fn common_exif_fixture_is_parsed() {
    for name in [
        "jxl/metadata.jxl",
        "png/metadata.png",
        "jpeg/metadata.jpg",
        "tiff/metadata.tif",
    ] {
        let decoded =
            decode_file(&fixture(name), DecodeLimits::from_memory_ceiling_mib(4)).unwrap();
        assert_eq!((decoded.width, decoded.height), (3, 2));
        let exif = decoded
            .metadata
            .exif
            .as_ref()
            .expect("EXIF metadata should be available");
        assert_eq!(exif.camera_make.as_deref(), Some("ACME"));
        assert_eq!(exif.camera_model.as_deref(), Some("Photon 1"));
        assert_eq!(exif.lens_make.as_deref(), Some("ACME Optics"));
        assert_eq!(exif.lens_model.as_deref(), Some("Prime 50"));
        assert_eq!(exif.captured_at.as_deref(), Some("2026:07:13 12:34:56"));
        assert_eq!(exif.captured_at_offset.as_deref(), Some("+02:00"));
        assert_eq!(exif.exposure_time_seconds, Some(1.0 / 125.0));
        assert_eq!(exif.aperture_f_number, Some(2.8));
        assert_eq!(exif.iso_speed, Some(200));
        assert_eq!(exif.focal_length_mm, Some(50.0));
        assert_eq!(exif.focal_length_35mm_equivalent, Some(75));
        assert_eq!(exif.exposure_bias_ev, Some(-1.0 / 3.0));
        assert_eq!(exif.exposure_program, Some(3));
        assert_eq!(exif.metering_mode, Some(5));
        assert_eq!(exif.white_balance, Some(1));
        assert_eq!(exif.flash, Some(1));
        // The direction reference differs from its default.
        let location = exif.location.unwrap();
        assert!((location.latitude - 47.369_704).abs() < 1e-9, "{name}");
        assert!((location.longitude - 8.538_95).abs() < 1e-9, "{name}");
        assert_eq!(location.altitude_meters, Some(409.2));
        let direction = Direction {
            degrees: 135.0,
            magnetic: true,
        };
        assert_eq!(location.direction, Some(direction));
        assert_eq!(exif.artist.as_deref(), Some("Ada Example"));
        assert_eq!(exif.copyright.as_deref(), Some("CC0 fixture"));
        assert_eq!(exif.software.as_deref(), Some("Fixture Maker 1.0"));
        assert_eq!(exif.parse_error, None);
    }
}

#[test]
fn exr_attributes_are_read_as_exif() {
    let limits = DecodeLimits::from_memory_ceiling_mib(4);
    let decoded = decode_file(&fixture("exr/metadata.exr"), limits).unwrap();
    let text = |text: &str| Some(text.to_owned());
    let expected = ExifMetadata {
        aperture_f_number: Some(2.8_f32.into()),
        camera_make: text("ACME"),
        camera_model: text("Photon 1"),
        captured_at: text("2026:07:13 12:34:56"),
        copyright: text("CC0 fixture"),
        exposure_time_seconds: Some(0.008_f32.into()),
        iso_speed: Some(200),
        lens_make: text("ACME Optics"),
        lens_model: text("Prime 50"),
        location: Some(Location {
            altitude_meters: Some(409.2_f32.into()),
            direction: None,
            latitude: 47.369_704_f32.into(),
            longitude: 8.538_95_f32.into(),
        }),
        software: text("Fixture Maker 1.0"),
        ..ExifMetadata::default()
    };
    assert_eq!(decoded.metadata.exif, Some(expected));
}

#[test]
fn xmp_rating_fixture_is_parsed() {
    // The PNG keeps its XMP after the image data.
    for name in [
        "jxl/metadata.jxl",
        "png/metadata.png",
        "jpeg/metadata.jpg",
        "tiff/metadata.tif",
    ] {
        let decoded =
            decode_file(&fixture(name), DecodeLimits::from_memory_ceiling_mib(4)).unwrap();
        let xmp = decoded
            .metadata
            .xmp
            .as_ref()
            .expect("XMP should be retained");
        assert_eq!(xmp.rating, Some(4.0), "{name}");
        assert_eq!(xmp.parse_error, None, "{name}");
    }
}

#[test]
fn corrupt_and_truncated_inputs_return_typed_errors() {
    let limits = DecodeLimits::from_memory_ceiling_mib(64);
    assert!(matches!(
        decode_memory(b"not an image", limits),
        Err(DecodeError::UnsupportedFormat)
    ));

    let bytes = std::fs::read(fixture("jxl/pattern-srgb.jxl")).unwrap();
    assert!(matches!(
        decode_memory(&bytes[..8], limits),
        Err(DecodeError::Decoder(_))
    ));

    // A PNG that ends within its image data, or just before IEND, fails like
    // a truncated JPEG XL file.
    let bytes = std::fs::read(fixture("png/pattern-srgb.png")).unwrap();
    for end in [8, bytes.len() / 2, bytes.len() - 12] {
        assert!(
            matches!(
                decode_memory(&bytes[..end], limits),
                Err(DecodeError::Decoder(_))
            ),
            "{end}"
        );
    }
    // Without its iCCP chunk, only the unsupported cICP describes the colors.
    let bytes = png_without_chunk("png/icc-cicp-unsupported.png", b"iCCP");
    assert!(matches!(
        decode_memory(&bytes, limits),
        Err(DecodeError::UnsupportedColorProfile(_))
    ));

    // A JPEG that ends within its headers, its scans or just before EOI fails
    // as well, also a progressive one.
    for name in ["jpeg/pattern-srgb.jpg", "jpeg/progressive.jpg"] {
        let bytes = std::fs::read(fixture(name)).unwrap();
        for end in [100, bytes.len() / 2, bytes.len() - 2] {
            assert!(
                matches!(
                    decode_memory(&bytes[..end], limits),
                    Err(DecodeError::Decoder(_))
                ),
                "{name} at {end}"
            );
        }
    }

    // A TIFF or OpenEXR file that ends within its header or its image data,
    // which these store last.
    for name in ["tiff/metadata.tif", "exr/metadata.exr"] {
        let bytes = std::fs::read(fixture(name)).unwrap();
        for end in [8, bytes.len() - 1] {
            assert!(
                matches!(
                    decode_memory(&bytes[..end], limits),
                    Err(DecodeError::Decoder(_))
                ),
                "{name} at {end}"
            );
        }
    }
    // Files that would show wrong pixels without an error. This one stores its
    // color planes separately.
    assert!(matches!(
        decode_file(&fixture("tiff/planar.tif"), limits),
        Err(DecodeError::Decoder(_))
    ));
    // The others are fixtures with one changed tag.
    for (name, tag, value) in [
        // An extra channel with a predictor.
        ("extra-channel", 317_u16, 2),
        // The lowest bit first.
        ("gray-4-bit", 266, 2),
        // YCbCr coefficients that start elsewhere in the file, where other
        // numbers are.
        ("ycbcr", 529, 0),
        // Ink sets other than 1, which is CMYK.
        ("cmyk", 332, 0),
        ("cmyk", 332, 2),
    ] {
        let mut bytes = std::fs::read(fixture(&format!("tiff/{name}.tif"))).unwrap();
        // The directory holds the number of its entries, then 12 bytes for each
        // that start with the tag and end with the value.
        let directory = u32::from_le_bytes(*bytes[4..].first_chunk().unwrap());
        let entry = (usize::try_from(directory).unwrap() + 2..)
            .step_by(12)
            .find(|entry| bytes[*entry..].starts_with(&tag.to_le_bytes()))
            .unwrap();
        bytes[entry + 8] = value;
        assert!(
            matches!(decode_memory(&bytes, limits), Err(DecodeError::Decoder(_))),
            "{name} with tag {tag} = {value}"
        );
    }
}

#[test]
fn output_storage_accounts_for_one_canonical_buffer_without_alpha_when_opaque() {
    for (name, samples_per_pixel) in [
        ("jxl/pattern-srgb.jxl", 3),
        ("jxl/alpha.jxl", 4),
        ("tiff/cmyk.tif", 3),
    ] {
        let decoded =
            decode_file(&fixture(name), DecodeLimits::from_memory_ceiling_mib(64)).unwrap();
        let pixels = usize::try_from(decoded.width * decoded.height).unwrap();
        assert_eq!(
            decoded.memory_cost_bytes,
            pixels * samples_per_pixel * size_of::<u16>()
                + size_of_val(decoded.store.coarse_pixels()),
            "{name}"
        );
    }
}

#[test]
fn unified_store_preserves_canonical_pixels_and_clamps_gutters() {
    let path = fixture("jxl/alpha.jxl");
    let decoded = decode_file(&path, DecodeLimits::from_memory_ceiling_mib(4)).unwrap();
    let store = &decoded.store;
    let expected = pixels(&decoded);
    assert_eq!(store.coarse_dimensions(), (decoded.width, decoded.height));
    assert_eq!(store.coarse_downsample(), 1);

    let mut canonical_row = vec![0.0; usize::try_from(decoded.width).unwrap() * 4];
    store
        .read_canonical_row_range_rgba_f32(0, 0, &mut canonical_row)
        .unwrap();
    for (canonical, expected) in canonical_row.iter().zip(expected) {
        assert_near(*canonical, *expected, 0.001);
    }
    assert!(
        store
            .read_canonical_row_range_rgba_f32(decoded.height, 0, &mut canonical_row)
            .is_err()
    );

    let tile = store.read_tile_rgba16f(0, 0).unwrap();
    let extent = usize::try_from(TILE_SIZE + TILE_GUTTER * 2).unwrap();
    let sample = |x: usize, y: usize| -> [f32; 4] {
        let offset = (y * extent + x) * 8;
        std::array::from_fn(|channel| {
            let offset = offset + channel * 2;
            half::f16::from_bits(u16::from_le_bytes(
                tile[offset..offset + 2].try_into().unwrap(),
            ))
            .to_f32()
        })
    };
    let first = sample(usize::try_from(TILE_GUTTER).unwrap(), 0);
    let first_interior = sample(
        usize::try_from(TILE_GUTTER).unwrap(),
        usize::try_from(TILE_GUTTER).unwrap(),
    );
    for (actual, expected) in first.into_iter().zip(first_interior) {
        assert_near(actual, expected, f32::EPSILON);
    }
    let second = sample(
        usize::try_from(TILE_GUTTER + 1).unwrap(),
        usize::try_from(TILE_GUTTER).unwrap(),
    );
    for (actual, expected) in second.into_iter().zip(&expected[4..]) {
        assert_near(actual, *expected, 0.001);
    }
    let final_pixel = sample(extent - 1, extent - 1);
    assert!(
        final_pixel
            .into_iter()
            .all(|channel| channel.abs() < f32::EPSILON)
    );
}

#[test]
fn hdr_with_srgb_and_p3_primaries_linearizes_before_gamut_conversion() {
    use xl_view::color::{hlg_inverse_oetf, hlg_system_gamma, pq_eotf};
    let samples = [[0.6_f32, 0.4, 0.2], [0.4, 0.6, 0.8], [0.75, 0.5, 0.25]];
    // Independent D65 source-to-BT.2020 matrices.
    let srgb = [
        [0.627_403_9_f32, 0.329_283_03, 0.043_313_067],
        [0.069_097_29, 0.919_540_4, 0.011_362_316],
        [0.016_391_44, 0.088_013_31, 0.895_595_25],
    ];
    let p3 = [
        [0.753_833_03_f32, 0.198_597_37, 0.047_569_6],
        [0.045_743_85, 0.941_777_2, 0.012_478_93],
        [-0.001_210_34, 0.017_601_72, 0.983_608_6],
    ];
    // Each set of primaries and each transfer function appears once.
    for (name, matrix, transfer) in [
        ("jxl/hdr-srgb-hlg.jxl", srgb, "HLG"),
        ("jxl/hdr-p3-pq.jxl", p3, "PQ"),
    ] {
        let image = decode_file(&fixture(name), DecodeLimits::from_memory_ceiling_mib(4)).unwrap();
        for (actual, source) in pixels(&image).as_chunks::<4>().0.iter().zip(samples) {
            let linear = source.map(|v| {
                let quantized = half::f16::from_f32(v).to_f32();
                if transfer == "PQ" {
                    pq_eotf(quantized)
                } else {
                    hlg_inverse_oetf(quantized)
                }
            });
            let mut expected = matrix.map(|row| {
                row[0].mul_add(linear[0], row[1].mul_add(linear[1], row[2] * linear[2]))
            });
            let scale = if transfer == "PQ" {
                10_000.0 / HDR_REFERENCE_WHITE_NITS
            } else {
                let luminance =
                    expected[0].mul_add(0.2627, expected[1].mul_add(0.6780, expected[2] * 0.0593));
                luminance.max(0.0).powf(hlg_system_gamma(1_000.0) - 1.0) * 1_000.0
                    / HDR_REFERENCE_WHITE_NITS
            };
            for channel in &mut expected {
                *channel *= scale;
            }
            for channel in 0..3 {
                assert_near(
                    actual[channel],
                    expected[channel],
                    expected[channel].abs() * 0.0003 + 0.000_01,
                );
            }
        }
    }
}

#[test]
fn floating_point_hlg_preserves_headroom_and_documents_the_decoder_clamp() {
    let image = decode_file(
        &fixture("jxl/hlg-extended.jxl"),
        DecodeLimits::from_memory_ceiling_mib(4),
    )
    .unwrap();
    let values = pixels(&image);
    assert!(values[4] > 1_000.0 / HDR_REFERENCE_WHITE_NITS);
    // Like jxl's XYB output, original-profile HLG keeps 109% headroom and
    // clamps only larger overshoot to 1.1 rounded to f16. Pin that limit.
    let clamped = xl_view::color::hlg_inverse_oetf(half::f16::from_f32(1.1).to_f32()).powf(1.2)
        * 1_000.0
        / HDR_REFERENCE_WHITE_NITS;
    assert_near(values[8], clamped, 0.000_01);
    assert!(values[8] > values[4]);
}

#[test]
fn vardct_uses_actual_output_profile_and_preserves_embedded_icc_metadata() {
    // The embedded Adobe RGB profile describes the source, while XYB VarDCT
    // output is linear sRGB. Reference: djxl 0.12.0, linear BT.2020 output.
    let image = decode_file(
        &fixture("jxl/icc-xyb.jxl"),
        DecodeLimits::from_memory_ceiling_mib(4),
    )
    .unwrap();
    assert!(matches!(
        &image.metadata.color_encoding,
        SourceColorEncoding::Icc {
            description: Some(name),
            ..
        } if name == "Compatible with Adobe RGB (1998)"
    ));
    assert_eq!(image.source_dynamic_range, SourceDynamicRange::Sdr);
    assert_eq!(image.source_peak.nits().to_bits(), 203.0_f64.to_bits());
    assert_eq!(image.linear_unit, None);
    assert!(!image.hdr_source);
    let expected = [
        [0.877_220_4_f32, 0.099_047_89, 0.025_154_68],
        [0.075_885_82, 0.885_276_1, 0.052_365_69],
        [0.048_172_32_f32, 0.014_956_82, 0.895_855_8],
        [0.993_013_8, 0.999_46, 1.008_425_1],
        [0.223_782_78, 0.224_218_55, 0.199_495_75],
        [0.000_203_404_34, -0.000_251_546_47, 0.001_409_266_7],
    ];
    for (actual, expected) in pixels(&image).as_chunks::<4>().0.iter().zip(expected) {
        for channel in 0..3 {
            // Source-channel half rounding propagates through the gamut
            // matrix, so small destination channels need an absolute bound.
            assert_near(actual[channel], expected[channel], 0.0005);
        }
    }
}

#[test]
fn hdr_vardct_and_already_linear_grayscale_use_the_hdr_reference_white() {
    // djxl 0.12.0 linear output is relative to the 1,000-nit intensity target.
    // These reference values are rescaled to the viewer's 203-nit white.
    let cases = [
        (
            "jxl/hdr-p3-pq-xyb.jxl",
            SourceDynamicRange::Pq,
            [
                [0.938_474_6_f32, 0.205_928_52, 0.012_391_346],
                [0.723_969_04, 1.233_772_9, 7.563_636],
                [3.746_620_4, 0.647_619_37, 0.022_240_207],
            ],
            0.0025,
        ),
        (
            "jxl/gray-d50-pq-xyb.jxl",
            SourceDynamicRange::Pq,
            [[0.025_350_263; 3], [0.454_337_78; 3], [4.841_332; 3]],
            0.0005,
        ),
        (
            "jxl/gray-d50-hlg-xyb.jxl",
            SourceDynamicRange::Hlg,
            [[0.047_418_006; 3], [0.249_529_81; 3], [1.000_829_7; 3]],
            0.0005,
        ),
    ];
    for (name, range, expected, relative_error) in cases {
        let image = decode_file(&fixture(name), DecodeLimits::from_memory_ceiling_mib(4)).unwrap();
        assert_eq!(image.source_dynamic_range, range);
        for (actual, expected) in pixels(&image).as_chunks::<4>().0.iter().zip(expected) {
            for channel in 0..3 {
                assert_near(
                    actual[channel],
                    expected[channel],
                    expected[channel].abs() * relative_error + 0.000_01,
                );
            }
        }
    }
}

#[test]
fn native_linear_patterns_match_the_absolute_hlg_reference() {
    let limits = DecodeLimits::from_memory_ceiling_mib(64);
    let reference = decode_file(&fixture("jxl/pattern-hlg.jxl"), limits).unwrap();
    for (name, expected_unit, lossy) in [
        ("jxl/pattern-scrgb.jxl", 80.0, false),
        ("jxl/pattern-scrgb-xyb.jxl", 80.0, true),
        ("jxl/pattern-linear.jxl", 1_000.0, false),
    ] {
        let image = decode_file(&fixture(name), limits).unwrap();
        assert_eq!(image.source_dynamic_range, SourceDynamicRange::Linear);
        let unit = image.linear_unit.unwrap();
        assert_near(unit.nits, expected_unit, 0.01);
        assert!(!unit.assumed, "{name}");
        // Calibrated by their targets, so even the XYB fixture claims HDR.
        assert!(image.hdr_source, "{name}");
        assert!(
            (image.source_peak.nits() - 1_000.0).abs() < if lossy { 10.0 } else { 1.0 },
            "{name}: {:?}",
            image.source_peak
        );
        assert_near(
            image
                .metadata
                .tone_mapping
                .as_ref()
                .unwrap()
                .intensity_target_nits,
            if lossy { 80.0 } else { 1_000.0 },
            0.0,
        );
        for (index, (actual, expected)) in pixels(&image)
            .as_chunks::<4>()
            .0
            .iter()
            .zip(pixels(&reference).as_chunks::<4>().0)
            .enumerate()
        {
            let x = index % 1024;
            let y = index / 1024;
            // Distance-1 VarDCT introduces ringing at patch edges. Compare
            // patch/ramp interiors for the lossy fixture's absolute calibration.
            if lossy
                && (x % 128 < 8
                    || x % 128 >= 120
                    || y % 64 < 8
                    || y % 64 >= 56
                    || (392..409).contains(&y))
            {
                continue;
            }
            let magnitude = expected[..3].iter().copied().fold(0.0_f32, f32::max);
            // HLG input f16 contributes <=0.25%. Linear source f16 and ICC
            // round trips add <=0.1%. XYB distance 1 adds a 1% peak allowance.
            let tolerance = magnitude * 0.0035 + if lossy { 0.05 } else { 0.0005 };
            for channel in 0..3 {
                assert!(
                    (actual[channel] - expected[channel]).abs() <= tolerance,
                    "{name} pixel ({x}, {y}) channel {channel}: {} vs {}, tolerance {tolerance}",
                    actual[channel],
                    expected[channel]
                );
            }
        }
    }
}

#[test]
fn default_target_linear_peaks_are_measured_but_only_exact_samples_claim_hdr() {
    const ASSUMED_UNIT: LinearUnit = LinearUnit {
        nits: HDR_REFERENCE_WHITE_NITS,
        assumed: true,
    };
    let limits = DecodeLimits::from_memory_ceiling_mib(4);
    let exact = decode_file(&fixture("jxl/linear-highlights.jxl"), limits).unwrap();
    assert_eq!(exact.source_dynamic_range, SourceDynamicRange::Linear);
    assert_near(
        exact
            .metadata
            .tone_mapping
            .as_ref()
            .unwrap()
            .intensity_target_nits,
        255.0,
        0.0,
    );
    assert_eq!(exact.linear_unit, Some(ASSUMED_UNIT));
    // Lossless BT.2020 needs no CMS, so the measured 4.0 peak is exact.
    assert_eq!(exact.source_peak.nits().to_bits(), 812.0_f64.to_bits());
    assert!(exact.hdr_source);
    let neutral = [0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 4.0];
    for (pixel, expected) in pixels(&exact).as_chunks::<4>().0.iter().zip(neutral) {
        assert_eq!(*pixel, [expected, expected, expected, 1.0]);
    }

    let lossy = decode_file(&fixture("jxl/linear-stripes-xyb.jxl"), limits).unwrap();
    assert_eq!(lossy.source_dynamic_range, SourceDynamicRange::Linear);
    assert_eq!(lossy.linear_unit, Some(ASSUMED_UNIT));
    // VarDCT overshoot lifts the measured peak past the white snap, but XYB
    // with the default target has no evidence beyond those decoded values.
    assert!(
        lossy.source_peak.nits() > 203.5,
        "fixture no longer overshoots: {:?}",
        lossy.source_peak
    );
    assert!(!lossy.hdr_source);
}

#[test]
fn png_decodes_like_its_jpeg_xl_twin() {
    // (PNG, reference) The JPEG XL twins are lossless, and the other PNGs hold
    // the same samples as their reference in another form.
    for (name, reference) in [
        ("png/pattern-srgb.png", "jxl/pattern-srgb.jxl"),
        ("png/pattern-pq.png", "jxl/pattern-pq.jxl"),
        ("png/pattern-hlg.png", "jxl/pattern-hlg.jxl"),
        ("png/hdr-p3-pq.png", "jxl/hdr-p3-pq.jxl"),
        ("png/hdr-srgb-hlg.png", "jxl/hdr-srgb-hlg.jxl"),
        ("png/grayscale.png", "jxl/grayscale.jxl"),
        ("png/alpha.png", "jxl/alpha.jxl"),
        ("png/icc.png", "jxl/icc.jxl"),
        ("png/linear-bt2020.png", "jxl/linear-bt2020.jxl"),
        // The static image of an APNG is its first frame.
        ("png/animation.png", "jxl/animation.jxl"),
        // EXIF orientation matches the codestream orientation of JPEG XL.
        ("png/orientation-6.png", "jxl/orientation-6.jxl"),
        ("png/interlaced.png", "png/pattern-srgb.png"),
        ("png/palette-trns.png", "png/alpha.png"),
        // An unsupported cICP gives way to the iCCP.
        ("png/icc-cicp-unsupported.png", "png/icc.png"),
    ] {
        let limits = DecodeLimits::from_memory_ceiling_mib(64);
        let decoded = decode_file(&fixture(name), limits).unwrap();
        let expected = decode_file(&fixture(reference), limits).unwrap();
        assert_eq!(
            (decoded.width, decoded.height),
            (expected.width, expected.height),
            "{name}"
        );
        for (actual, expected) in pixels(&decoded).iter().zip(pixels(&expected)) {
            // JPEG XL samples round to f16 before linearization, PNG samples
            // do not. See the PQ and HLG error bound above.
            assert!(
                (actual - expected).abs() <= expected.abs() * 0.0025 + 0.000_02,
                "{name}: {actual} != {expected}"
            );
        }
    }
}

#[test]
fn png_color_follows_the_highest_priority_chunk() {
    use SourceDynamicRange::{Hlg, Pq, Sdr};
    // (fixture, transfer, primaries, range, HDR)
    for (name, transfer, primaries, range, hdr) in [
        // cICP outranks the iCCP and cHRM of these files. PQ and HLG are HDR
        // by their transfer, and the 1,000-nit cLLI of hdr-p3-pq is not read.
        ("pattern-pq", "PQ", "BT.2020", Pq, true),
        ("hdr-p3-pq", "PQ", "P3", Pq, true),
        ("pattern-hlg", "HLG", "BT.2020", Hlg, true),
        ("hdr-srgb-hlg", "HLG", "sRGB", Hlg, true),
        // Linear integer samples cannot exceed white.
        ("linear-bt2020", "Linear", "BT.2020", Sdr, false),
        // sRGB outranks gAMA and cHRM.
        ("pattern-srgb", "sRGB", "sRGB", Sdr, false),
        ("gamma", "Gamma 2.2", "sRGB", Sdr, false),
        ("palette-trns", "sRGB", "custom", Sdr, false),
        // Without a color chunk, samples are sRGB.
        ("interlaced", "sRGB", "sRGB", Sdr, false),
    ] {
        let path = fixture(&format!("png/{name}.png"));
        let decoded = decode_file(&path, DecodeLimits::from_memory_ceiling_mib(64)).unwrap();
        let SourceColorEncoding::Enumerated {
            transfer_function,
            primaries: actual_primaries,
            ..
        } = &decoded.metadata.color_encoding
        else {
            panic!("{name} should use an enumerated color encoding");
        };
        assert_eq!(transfer_function, transfer, "{name}");
        assert_eq!(actual_primaries.as_deref(), Some(primaries), "{name}");
        assert_eq!(decoded.source_dynamic_range, range, "{name}");
        assert_eq!(decoded.hdr_source, hdr, "{name}");
        // PNG declares no intensity target.
        assert!(decoded.intensity_target.is_none(), "{name}");
        assert!(decoded.metadata.tone_mapping.is_none(), "{name}");
    }
    let icc = decode_file(
        &fixture("png/icc.png"),
        DecodeLimits::from_memory_ceiling_mib(4),
    )
    .unwrap();
    assert!(matches!(
        &icc.metadata.color_encoding,
        SourceColorEncoding::Icc { description: Some(name), .. }
            if name == "Compatible with Adobe RGB (1998)"
    ));
}

#[test]
fn hdr_icc_profiles_decode_like_the_encoding_they_name() {
    // The JPEG and TIFF files are compared in the tests of their formats.
    let jxl = std::fs::read(fixture("jxl/hdr-p3-pq-icc.jxl")).unwrap();
    let mut cases = vec![(jxl, "jxl/hdr-p3-pq.jxl")];
    // Without its cICP chunk, a PNG decodes by its ICC profile.
    for name in [
        "png/pattern-pq.png",
        "png/pattern-hlg.png",
        "png/hdr-p3-pq.png",
        "png/hdr-srgb-hlg.png",
    ] {
        cases.push((png_without_chunk(name, b"cICP"), name));
    }
    for (bytes, reference) in cases {
        let limits = DecodeLimits::from_memory_ceiling_mib(64);
        let decoded = decode_memory(&bytes, limits).unwrap();
        let expected = decode_file(&fixture(reference), limits).unwrap();
        assert!(pixels(&decoded) == pixels(&expected), "{reference}");
        assert_eq!(
            (decoded.source_dynamic_range, decoded.hdr_source),
            (expected.source_dynamic_range, expected.hdr_source),
            "{reference}"
        );
        assert_eq!(
            decoded.metadata.color_encoding, expected.metadata.color_encoding,
            "{reference}"
        );
    }
}

#[test]
fn narrow_range_png_keeps_hlg_headroom_and_clamps_sdr() {
    let white = |nits: f32| nits / HDR_REFERENCE_WHITE_NITS;
    // (fixture, working-space red of each pixel)
    for (name, expected) in [
        // Samples 235, 249 and 255 are HLG signals 1.0, 1.064 and 1.091, which
        // the 1,000-nit reference display of BT.2100 shows at these luminances.
        (
            "png/hlg-narrow.png",
            vec![white(1_000.0), white(1_522.5), white(1_824.6)],
        ),
        // Samples 0, 16, 235 and 255 of SDR clamp to black and white, also
        // below black, where a gamma curve has no value.
        ("png/gamma-narrow.png", vec![0.0, 0.0, 1.0, 1.0]),
    ] {
        let decoded =
            decode_file(&fixture(name), DecodeLimits::from_memory_ceiling_mib(4)).unwrap();
        let pixels = pixels(&decoded).as_chunks::<4>().0;
        assert_eq!(pixels.len(), expected.len(), "{name}");
        for (pixel, expected) in pixels.iter().zip(expected) {
            assert_near(pixel[0], expected, expected * 0.002 + 0.000_05);
        }
    }
}

#[test]
fn jpeg_decodes_like_its_jpeg_xl_twin() {
    // (JPEG, lossless reference)
    for (name, reference) in [
        ("jpeg/pattern-srgb.jpg", "jxl/pattern-srgb.jxl"),
        ("jpeg/progressive.jpg", "jxl/pattern-srgb.jxl"),
        ("jpeg/grayscale.jpg", "jxl/grayscale.jxl"),
        // An Adobe RGB profile, which sRGB would miss by far more.
        ("jpeg/icc.jpg", "jxl/icc.jxl"),
        // HLG named by an ICC profile, which decodes for a 1,000-nit display.
        ("jpeg/hdr-srgb-hlg-icc.jpg", "jxl/hdr-srgb-hlg.jxl"),
        // EXIF orientation matches the codestream orientation of JPEG XL.
        ("jpeg/orientation-6.jpg", "jxl/orientation-6.jxl"),
    ] {
        let limits = DecodeLimits::from_memory_ceiling_mib(64);
        let decoded = decode_file(&fixture(name), limits).unwrap();
        let expected = decode_file(&fixture(reference), limits).unwrap();
        assert_eq!(
            (decoded.width, decoded.height),
            (expected.width, expected.height),
            "{name}"
        );
        for (actual, expected) in pixels(&decoded).iter().zip(pixels(&expected)) {
            // At quality 100 a code moves by up to two, about 0.015 in linear
            // light near white, where codes lie furthest apart.
            assert!(
                (actual - expected).abs() <= 0.02,
                "{name}: {actual} != {expected}"
            );
        }
    }

    // The signature selects the codec, whatever the extension says.
    let path = std::env::temp_dir().join(format!("xl-view-jpeg-{}.png", std::process::id()));
    std::fs::copy(fixture("jpeg/grayscale.jpg"), &path).unwrap();
    let decoded = decode_file(&path, DecodeLimits::from_memory_ceiling_mib(4));
    std::fs::remove_file(&path).unwrap();
    assert_eq!(decoded.unwrap().width, 3);
}

#[test]
fn tiff_decodes_like_its_reference() {
    // (TIFF, reference, absolute tolerance)
    for (name, reference, tolerance) in [
        ("pattern-srgb", "jxl/pattern-srgb.jxl", 0.000_02),
        // Tiles in a big-endian BigTIFF.
        ("tiled", "jxl/pattern-srgb.jxl", 0.000_02),
        // JPEG data moves by up to two codes, as in the JPEG test, and so does
        // the rounding to 8-bit YCbCr.
        ("ycbcr-jpeg", "jxl/pattern-srgb.jxl", 0.02),
        ("ycbcr", "png/metadata.png", 0.02),
        ("grayscale", "jxl/grayscale.jxl", 0.000_02),
        ("gray-alpha", "jxl/grayscale.jxl", 0.000_02),
        ("alpha", "jxl/alpha.jxl", 0.000_02),
        ("alpha-associated", "jxl/alpha-associated.jxl", 0.000_02),
        // An extra channel that is not alpha leaves the image opaque.
        ("extra-channel", "png/metadata.png", 0.000_02),
        ("icc", "jxl/icc.jxl", 0.000_02),
        // PQ named by an ICC profile.
        ("hdr-p3-pq-icc", "jxl/hdr-p3-pq.jxl", 0.000_02),
        ("orientation-6", "jxl/orientation-6.jxl", 0.000_02),
        // Linear floats in BT.2020 by an ICC profile, and in sRGB without one.
        ("linear-highlights", "jxl/linear-highlights.jxl", 0.000_02),
        (
            "linear-highlights-untagged",
            "jxl/linear-highlights.jxl",
            0.000_02,
        ),
    ] {
        let limits = DecodeLimits::from_memory_ceiling_mib(64);
        let decoded = decode_file(&fixture(&format!("tiff/{name}.tif")), limits).unwrap();
        let expected = decode_file(&fixture(reference), limits).unwrap();
        assert_eq!(
            (decoded.width, decoded.height),
            (expected.width, expected.height),
            "{name}"
        );
        assert_eq!(
            (decoded.source_dynamic_range, decoded.linear_unit),
            (expected.source_dynamic_range, expected.linear_unit),
            "{name}"
        );
        assert_eq!(decoded.hdr_source, expected.hdr_source, "{name}");
        for (actual, expected) in pixels(&decoded).iter().zip(pixels(&expected)) {
            assert!(
                (actual - expected).abs() <= expected.abs() * 0.0025 + tolerance,
                "{name}: {actual} != {expected}"
            );
        }
    }
}

#[test]
fn exr_decodes_like_its_reference() {
    // The test pattern has no attribute for its primaries.
    for (name, reference, primaries) in [
        ("linear-highlights", "jxl/linear-highlights.jxl", "BT.2020"),
        ("tiled", "jxl/pattern-srgb.jxl", "sRGB"),
    ] {
        let limits = DecodeLimits::from_memory_ceiling_mib(64);
        let decoded = decode_file(&fixture(&format!("exr/{name}.exr")), limits).unwrap();
        let expected = decode_file(&fixture(reference), limits).unwrap();
        assert_eq!(
            (decoded.width, decoded.height, decoded.hdr_source),
            (expected.width, expected.height, expected.hdr_source),
            "{name}"
        );
        assert_eq!(
            decoded.metadata.color_encoding,
            SourceColorEncoding::Enumerated {
                color_space: "RGB".to_owned(),
                white_point: "D65".to_owned(),
                primaries: Some(primaries.to_owned()),
                transfer_function: "Linear".to_owned(),
            },
            "{name}"
        );
        for (actual, expected) in pixels(&decoded).iter().zip(pixels(&expected)) {
            assert!(
                (actual - expected).abs() <= expected.abs() * 0.0025 + 0.000_02,
                "{name}: {actual} != {expected}"
            );
        }
    }
}

#[test]
fn cmyk_matches_reference_values() {
    // Red, green, blue, white, 50% gray and black, for relative colorimetric.
    // The default profile cannot give the inks of black, so its black is not
    // compensated. The values were computed independently of this decoder.
    const DEFAULT: [[f32; 3]; 6] = [
        [0.537_45, 0.069_75, 0.030_86],
        [0.058_89, 0.342_71, 0.104_38],
        [0.039_79, 0.032_89, 0.261_39],
        [1.0, 1.0, 1.0],
        [0.297_64_f32, 0.302_15, 0.313_11],
        [0.015_70, 0.014_06, 0.014_46],
    ];
    let [red, green, blue, white, gray, black] = DEFAULT;
    // (fixture, profile name, pixels)
    for (name, profile, expected) in [
        ("jpeg/cmyk.jpg", "SWOP (assumed)", &DEFAULT[..]),
        ("tiff/cmyk.tif", "SWOP (assumed)", &DEFAULT),
        ("tiff/cmyk-alpha.tif", "SWOP (assumed)", &DEFAULT),
        (
            "tiff/cmyk-orientation-6.tif",
            "SWOP (assumed)",
            &[white, red, gray, green, black, blue],
        ),
        // These embed the default profile under another name.
        ("jpeg/cmyk-icc.jpg", "test", &DEFAULT),
        ("jxl/cmyk.jxl", "test", &DEFAULT),
        (
            "tiff/cmyk-16-bit.tif",
            "test",
            &[
                [0.295_95, 0.300_44, 0.311_36],
                [0.294_70, 0.299_18, 0.310_07],
                [0.293_45, 0.297_92, 0.308_78],
            ],
        ),
    ] {
        let decoded =
            decode_file(&fixture(name), DecodeLimits::from_memory_ceiling_mib(4)).unwrap();
        assert!(
            matches!(
                &decoded.metadata.color_encoding,
                SourceColorEncoding::Icc { color_space, description: Some(description), .. }
                    if color_space == "CMYK" && description == profile
            ),
            "{name}"
        );
        assert!(!decoded.hdr_source, "{name}");
        let pixels = pixels(&decoded).as_chunks::<4>().0;
        assert_eq!(pixels.len(), expected.len(), "{name}");
        let alpha = if name == "tiff/cmyk-alpha.tif" {
            0.5
        } else {
            1.0
        };
        for (pixel, expected) in pixels.iter().zip(expected) {
            let premultiplied = expected.map(|value| value * alpha);
            for (actual, expected) in pixel.iter().zip(premultiplied.iter().chain([&alpha])) {
                assert!(
                    (actual - expected).abs() <= 0.005,
                    "{name}: {actual} != {expected}"
                );
            }
        }
        // The 16-bit inks differ only in their lower 8 bits.
        if name == "tiff/cmyk-16-bit.tif" {
            assert!(pixels[0][0] > pixels[1][0] && pixels[1][0] > pixels[2][0]);
        }
    }
}

#[test]
fn undefined_tiff_samples_do_not_hide_the_image() {
    // A 16-bit fixture that stores its samples at byte 8, and a 32-bit file.
    let mut half_floats = std::fs::read(fixture("tiff/linear-highlights.tif")).unwrap();
    half_floats[8..10].copy_from_slice(&half::f16::NAN.to_le_bytes());
    half_floats[10..12].copy_from_slice(&half::f16::INFINITY.to_le_bytes());
    half_floats[12..14].copy_from_slice(&half::f16::NEG_INFINITY.to_le_bytes());
    let mut floats = std::io::Cursor::new(Vec::new());
    TiffEncoder::new(&mut floats)
        .unwrap()
        .write_image::<RGB32Float>(1, 1, &[f32::NAN, f32::INFINITY, f32::NEG_INFINITY])
        .unwrap();

    for bytes in [half_floats, floats.into_inner()] {
        let decoded = decode_memory(&bytes, DecodeLimits::from_memory_ceiling_mib(4)).unwrap();
        let pixels = pixels(&decoded);
        assert!(pixels.iter().all(|sample| sample.is_finite()));
        // The conversion to BT.2020 mixes the channels of the second file.
        assert!(pixels[1] > 50_000.0 && pixels[2] < -50_000.0);
    }
}

#[test]
fn tiff_scans_expand_packed_samples() {
    // Fax data with a row that ends within a byte, and 4-bit gray with codes
    // 0, 5 and 15.
    for (name, expected) in [
        (
            "fax4",
            &[0.0, 1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1.0, 0.0, 1.0][..],
        ),
        ("gray-4-bit", &[0.0, 0.090_84, 1.0][..]),
    ] {
        let path = fixture(&format!("tiff/{name}.tif"));
        let decoded = decode_file(&path, DecodeLimits::from_memory_ceiling_mib(4)).unwrap();
        let pixels = pixels(&decoded).as_chunks::<4>().0;
        assert_eq!(pixels.len(), expected.len(), "{name}");
        for (pixel, expected) in pixels.iter().zip(expected) {
            for channel in &pixel[..3] {
                assert_near(*channel, *expected, 0.000_1);
            }
        }
    }
}
