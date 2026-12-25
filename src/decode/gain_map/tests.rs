// Parsed ratios and gains of whole stops are exactly representable.
#![expect(clippy::float_cmp)]

use jxl::api::{JxlTransferFunction, RenderingIntent};

use super::*;

const UNIT: [(i32, u32); 5] = [(0, 1), (0, 1), (1, 1), (0, 1), (0, 1)];

fn metadata(flags: u8, headrooms: [(u32, u32); 2], channels: &[[(i32, u32); 5]]) -> Vec<u8> {
    let mut bytes = vec![0, 0, 0, 0, flags];
    for (numerator, denominator) in headrooms {
        bytes.extend_from_slice(&numerator.to_be_bytes());
        bytes.extend_from_slice(&denominator.to_be_bytes());
    }
    for (numerator, denominator) in channels.iter().flatten() {
        bytes.extend_from_slice(&numerator.to_be_bytes());
        bytes.extend_from_slice(&denominator.to_be_bytes());
    }
    bytes
}

fn metadata_error(bytes: &[u8]) -> Reason {
    Metadata::parse_iso21496(bytes)
        .err()
        .expect("metadata should be rejected")
}

#[test]
fn metadata_parses_per_channel_rationals() {
    let red = [(-3, 2), (5, 2), (5, 4), (1, 64), (1, 32)];
    let green = [(-1, 1), (2, 1), (1, 1), (0, 1), (-1, 8)];
    let blue = [(0, 1), (1, 1), (3, 4), (1, 4), (1, 2)];
    let parsed =
        Metadata::parse_iso21496(&metadata(0xc0, [(0, 1), (23, 10)], &[red, green, blue])).unwrap();
    assert!(parsed.base_color_space);
    assert_eq!(parsed.base_headroom, 0.0);
    assert_eq!(parsed.alternate_headroom, 2.3);
    assert_eq!(parsed.channels[0].gain_min, -1.5);
    assert_eq!(parsed.channels[0].gain_max, 2.5);
    assert_eq!(parsed.channels[0].exponent, 0.8);
    assert_eq!(parsed.channels[0].base_offset, 1.0 / 64.0);
    assert_eq!(parsed.channels[0].alternate_offset, 1.0 / 32.0);
    assert_eq!(parsed.channels[1].alternate_offset, -0.125);
    assert_eq!(parsed.channels[2].exponent, 4.0 / 3.0);

    // One set of parameters applies to all three channels.
    let parsed = Metadata::parse_iso21496(&metadata(0, [(1, 2), (3, 1)], &[red])).unwrap();
    assert!(!parsed.base_color_space);
    assert_eq!(parsed.base_headroom, 0.5);
    assert!(
        parsed
            .channels
            .iter()
            .all(|channel| channel.exponent == 0.8)
    );

    // A later writer version may append fields.
    let mut extended = metadata(0x40, [(0, 1), (1, 1)], &[UNIT]);
    extended[3] = 1;
    extended.extend_from_slice(&[0xaa; 8]);
    assert!(Metadata::parse_iso21496(&extended).is_ok());
}

#[test]
fn metadata_rejects_reserved_flags_and_unusable_values() {
    let valid = metadata(0xc0, [(0, 1), (1, 1)], &[UNIT; 3]);
    assert!(Metadata::parse_iso21496(&valid).is_ok());

    // Reserved bits include the legacy common-denominator and direction flags.
    for bit in 0..6 {
        let mut bytes = valid.clone();
        bytes[4] |= 1 << bit;
        assert_eq!(
            metadata_error(&bytes),
            Reason::Unsupported,
            "flag bit {bit}"
        );
    }
    let mut newer = valid.clone();
    newer[1] = 1;
    assert_eq!(metadata_error(&newer), Reason::Unsupported);

    for length in 0..valid.len() {
        assert_eq!(metadata_error(&valid[..length]), Reason::Malformed);
    }
    assert_eq!(
        metadata_error(&metadata(0, [(0, 0), (1, 1)], &[UNIT])),
        Reason::Malformed
    );
    for (field, value) in [
        (0, (0, 0)),    // zero denominator
        (2, (0, 1)),    // gamma of zero
        (0, (1, 1)),    // minimum above the maximum
        (1, (200, 1)),  // maximum gain overflows f32
        (0, (-200, 1)), // minimum gain underflows to zero
        (0, (-130, 1)), // minimum gain overflows f32 when an HDR base divides by it
        (4, (1, 0)),    // offset with a zero denominator
    ] {
        let mut channel = UNIT;
        channel[field] = value;
        assert_eq!(
            metadata_error(&metadata(0, [(0, 1), (1, 1)], &[channel])),
            Reason::Malformed,
            "field {field} = {value:?}"
        );
    }

    // Large but representable gains, negative gains and nonzero offsets are valid.
    let extreme = [
        (-10, 1),
        (12_799_999, 100_000),
        (1, u32::MAX),
        (-1, 3),
        (5, 1),
    ];
    assert!(Metadata::parse_iso21496(&metadata(0, [(0, 1), (1, 1)], &[extreme])).is_ok());
}

fn rgb_profile(primaries: JxlPrimaries) -> JxlColorProfile {
    JxlColorProfile::Simple(JxlColorEncoding::RgbColorSpace {
        white_point: JxlWhitePoint::D65,
        primaries,
        transfer_function: JxlTransferFunction::SRGB,
        rendering_intent: RenderingIntent::Relative,
    })
}

#[test]
fn gain_spaces_are_matrices_to_and_from_linear_bt2020() {
    assert!(
        GainSpace::for_profile(&rgb_profile(JxlPrimaries::BT2100))
            .unwrap()
            .is_none()
    );
    let p3 = GainSpace::for_profile(&rgb_profile(JxlPrimaries::P3))
        .unwrap()
        .unwrap();
    for (actual, expected) in multiply(&p3.from_gain, [80_000.0, 0.0, 0.0])
        .into_iter()
        .zip([60_307.0, 3_659.0, -96.7])
    {
        assert!((actual - expected).abs() < 2.0, "{actual} vs {expected}");
    }
    let srgb = GainSpace::for_profile(&rgb_profile(JxlPrimaries::SRGB))
        .unwrap()
        .unwrap();
    // White stays white, and BT.2020 red lies outside sRGB.
    for value in multiply(&srgb.from_gain, [1.0; 3]) {
        assert!((value - 1.0).abs() < 1e-4);
    }
    let red = multiply(&srgb.to_gain, [1.0, 0.0, 0.0]);
    assert!((red[0] - 1.6605).abs() < 1e-3 && red[1] < 0.0 && red[2] < 0.0);

    assert_eq!(
        GainSpace::for_profile(&JxlColorProfile::Simple(
            JxlColorEncoding::GrayscaleColorSpace {
                white_point: JxlWhitePoint::D65,
                transfer_function: JxlTransferFunction::SRGB,
                rendering_intent: RenderingIntent::Relative,
            }
        ))
        .err(),
        Some(Reason::UnsupportedProfile)
    );
}

#[test]
fn icc_profiles_give_the_gain_space_of_their_encoding() {
    for primaries in [JxlPrimaries::SRGB, JxlPrimaries::P3] {
        let profile = rgb_profile(primaries);
        let icc = JxlColorProfile::Icc(profile.try_as_icc().unwrap().to_vec());
        let expected = GainSpace::for_profile(&profile).unwrap().unwrap();
        let actual = GainSpace::for_profile(&icc).unwrap().unwrap();
        for (actual, expected) in actual
            .from_gain
            .as_flattened()
            .iter()
            .zip(expected.from_gain.as_flattened())
        {
            assert!((actual - expected).abs() < 1e-4, "{actual} vs {expected}");
        }
    }
    // A PQ profile is a LUT profile whose CICP tag names its primaries.
    for primaries in [JxlPrimaries::SRGB, JxlPrimaries::P3, JxlPrimaries::BT2100] {
        let expected = GainSpace::for_profile(&rgb_profile(primaries.clone())).unwrap();
        let pq = JxlColorProfile::Simple(JxlColorEncoding::RgbColorSpace {
            white_point: JxlWhitePoint::D65,
            primaries,
            transfer_function: JxlTransferFunction::PQ,
            rendering_intent: RenderingIntent::Relative,
        });
        let icc = JxlColorProfile::Icc(pq.try_as_icc().unwrap().to_vec());
        let actual = GainSpace::for_profile(&icc).unwrap();
        assert_eq!(
            actual.map(|space| space.from_gain),
            expected.map(|space| space.from_gain)
        );
    }
    // A gray profile has no primaries.
    let gray = JxlColorProfile::Simple(JxlColorEncoding::GrayscaleColorSpace {
        white_point: JxlWhitePoint::D65,
        transfer_function: JxlTransferFunction::SRGB,
        rendering_intent: RenderingIntent::Relative,
    });
    let gray = JxlColorProfile::Icc(gray.try_as_icc().unwrap().to_vec());
    assert_eq!(
        GainSpace::for_profile(&gray).err(),
        Some(Reason::UnsupportedProfile)
    );
}

#[test]
fn cicp_primaries_need_a_well_formed_rgb_profile() {
    let pq = JxlColorProfile::Simple(JxlColorEncoding::RgbColorSpace {
        white_point: JxlWhitePoint::D65,
        primaries: JxlPrimaries::P3,
        transfer_function: JxlTransferFunction::PQ,
        rendering_intent: RenderingIntent::Relative,
    });
    let icc = pq.try_as_icc().unwrap().to_vec();
    assert_eq!(icc_cicp_primaries(&icc), Some(12));

    // The tag table lies before the tag data, so its first `cicp` is the
    // tag's entry: signature, offset and size.
    let entry = 132
        + icc[132..]
            .chunks(12)
            .position(|tag| tag.starts_with(b"cicp"))
            .unwrap()
            * 12;
    let offset = u32::from_be_bytes(icc[entry + 4..entry + 8].try_into().unwrap());
    let edited = |at: usize, bytes: &[u8]| {
        let mut edited = icc.clone();
        edited[at..at + bytes.len()].copy_from_slice(bytes);
        edited
    };
    for (case, icc) in [
        (
            "a tag without room for its code points",
            edited(entry + 8, &8_u32.to_be_bytes()),
        ),
        (
            "a profile that ends before the tag",
            edited(0, &offset.to_be_bytes()),
        ),
        ("no profile signature", edited(36, b"none")),
        ("a CMYK profile", edited(16, b"CMYK")),
        (
            "YCbCr matrix coefficients",
            edited(usize::try_from(offset).unwrap() + 10, &[1]),
        ),
    ] {
        assert_eq!(icc_cicp_primaries(&icc), None, "{case}");
    }
}

fn hdrgm(properties: &[(&str, &[&str])]) -> Result<Metadata, Reason> {
    let properties: Vec<XmpProperty> = properties
        .iter()
        .map(|(name, values)| {
            let values = values.iter().map(|value| (*value).to_owned()).collect();
            ((*name).to_owned(), values)
        })
        .collect();
    Metadata::parse_hdrgm(&properties)
}

#[test]
fn hdrgm_properties_map_to_metadata_with_the_ultra_hdr_defaults() {
    // The properties of a Samsung Galaxy S24 Ultra photo, without the
    // defaults it writes out.
    let parsed = hdrgm(&[
        ("Version", &["1.0"]),
        ("GainMapMax", &["2.5"]),
        ("HDRCapacityMax", &["2.3"]),
    ])
    .unwrap();
    assert!(parsed.base_color_space);
    assert_eq!(parsed.base_headroom, 0.0);
    assert_eq!(parsed.alternate_headroom, 2.3);
    for channel in parsed.channels {
        assert_eq!(channel.gain_min, 0.0);
        assert_eq!(channel.gain_max, 2.5);
        assert_eq!(channel.exponent, 1.0);
        assert_eq!(channel.base_offset, 1.0 / 64.0);
        assert_eq!(channel.alternate_offset, 1.0 / 64.0);
    }

    // Per-channel values, an SDR offset for the base image and an HDR offset
    // for the alternate image.
    let parsed = hdrgm(&[
        ("Version", &["1.0"]),
        ("BaseRenditionIsHDR", &["False"]),
        ("GainMapMin", &["-0.5", "0", "0.25"]),
        ("GainMapMax", &["1", "2", "3"]),
        ("Gamma", &["2", "1", "0.5"]),
        ("OffsetSDR", &["0.5"]),
        ("OffsetHDR", &["0.25"]),
        ("HDRCapacityMin", &["0.5"]),
        ("HDRCapacityMax", &["3"]),
    ])
    .unwrap();
    assert_eq!(parsed.base_headroom, 0.5);
    assert_eq!(parsed.channels[0].gain_min, -0.5);
    assert_eq!(parsed.channels[2].gain_max, 3.0);
    assert_eq!(parsed.channels[0].exponent, 0.5);
    assert_eq!(parsed.channels[2].exponent, 2.0);
    assert_eq!(parsed.channels[1].base_offset, 0.5);
    assert_eq!(parsed.channels[1].alternate_offset, 0.25);
}

#[test]
fn hdrgm_properties_reject_other_versions_hdr_bases_and_bad_values() {
    let valid: &[(&str, &[&str])] = &[
        ("Version", &["1.0"]),
        ("GainMapMax", &["2"]),
        ("HDRCapacityMax", &["2"]),
    ];
    assert!(hdrgm(valid).is_ok());
    for (case, edit, reason) in [
        (
            "another version",
            ("Version", &["2.0"][..]),
            Reason::Unsupported,
        ),
        (
            "an HDR base image",
            ("BaseRenditionIsHDR", &["True"]),
            Reason::Unsupported,
        ),
        (
            "a word for a number",
            ("GainMapMax", &["high"]),
            Reason::Malformed,
        ),
        ("two values", ("Gamma", &["1", "2"]), Reason::Malformed),
        ("zero gamma", ("Gamma", &["0"]), Reason::Malformed),
        (
            "a minimum above the maximum",
            ("GainMapMin", &["3"]),
            Reason::Malformed,
        ),
        (
            "an infinite offset",
            ("OffsetSDR", &["1e300"]),
            Reason::Malformed,
        ),
        (
            "an offset beyond f32",
            ("OffsetHDR", &["1e40"]),
            Reason::Malformed,
        ),
        (
            "a negative offset",
            ("OffsetSDR", &["-0.25"]),
            Reason::Malformed,
        ),
        ("no number", ("HDRCapacityMax", &["NaN"]), Reason::Malformed),
        (
            "an infinite capacity",
            ("HDRCapacityMax", &["inf"]),
            Reason::Malformed,
        ),
        (
            "a capacity per channel",
            ("HDRCapacityMax", &["2", "2", "2"]),
            Reason::Malformed,
        ),
        (
            "a negative capacity",
            ("HDRCapacityMin", &["-1"]),
            Reason::Malformed,
        ),
        (
            "equal capacities",
            ("HDRCapacityMin", &["2"]),
            Reason::Malformed,
        ),
    ] {
        let mut properties = valid.to_vec();
        properties.retain(|(name, _)| *name != edit.0);
        properties.push(edit);
        assert_eq!(hdrgm(&properties).err(), Some(reason), "{case}");
    }
    for required in ["Version", "GainMapMax", "HDRCapacityMax"] {
        let mut properties = valid.to_vec();
        properties.retain(|(name, _)| *name != required);
        assert!(hdrgm(&properties).is_err(), "without {required}");
    }
}

#[test]
fn unusable_matrices_are_rejected() {
    let identity = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    assert!(GainSpace::from_matrix(identity).is_some());

    // A singular matrix has no inverse. The identity is not a substitute.
    let singular = [[1.0, 2.0, 3.0], [2.0, 4.0, 6.0], [0.0, 0.0, 1.0]];
    assert!(inverse(&singular).is_none());
    assert!(GainSpace::from_matrix(singular).is_none());

    // Invertible, but too poorly conditioned to round-trip colors.
    let skewed = [[1.0, 0.0, 0.0], [1_000.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    assert!(inverse(&skewed).is_some());
    assert!(GainSpace::from_matrix(skewed).is_none());

    // Well conditioned, but its rows overflow the intermediate range.
    let huge = identity.map(|row| row.map(|value: f64| value * 1e12));
    assert!(GainSpace::from_matrix(huge).is_none());

    // The f32 inverse of this matrix is not accurate enough.
    let imprecise = [[1.0, 1.0, 0.0], [1.0, 1.0 + 1e-6, 0.0], [0.0, 0.0, 1.0]];
    assert!(GainSpace::from_matrix(imprecise).is_none());
    assert!(GainSpace::from_matrix([[f64::NAN; 3]; 3]).is_none());
}

/// Gain range in stops, gamma, then the base and alternate offsets.
type Parameters = (f64, f64, f64, (f32, f32));

#[expect(clippy::cast_possible_truncation)] // As when metadata is parsed.
fn channel(gain_min: f64, gain_max: f64, gamma: f64, offsets: (f32, f32)) -> Channel {
    Channel {
        gain_min: gain_min as f32,
        gain_max: gain_max as f32,
        exponent: (1.0 / gamma) as f32,
        base_offset: offsets.0,
        alternate_offset: offsets.1,
    }
}

fn gain_map(
    samples: Samples,
    channels: [Channel; 3],
    space: Option<GainSpace>,
    base: (u32, u32),
) -> GainMap {
    gain_map_for(Rendition::Sdr, samples, channels, space, base)
}

/// A gain map for a base image of `base_rendition`, with headrooms and a
/// transfer that agree with it.
fn gain_map_for(
    base_rendition: Rendition,
    samples: Samples,
    channels: [Channel; 3],
    space: Option<GainSpace>,
    base: (u32, u32),
) -> GainMap {
    let (base_headroom, alternate_headroom, dynamic_range) = match base_rendition {
        Rendition::Sdr => (0.0, 1.0, SourceDynamicRange::Sdr),
        Rendition::Hdr => (1.0, 0.0, SourceDynamicRange::Pq),
    };
    let metadata = Metadata {
        base_color_space: true,
        base_headroom,
        alternate_headroom,
        channels,
    };
    let base = BaseImage {
        width: base.0,
        height: base.1,
        profile: None,
        dynamic_range,
        aligned: true,
    };
    GainMap::new(samples, &metadata, space, &base, base_rendition)
}

fn samples(width: usize, height: usize, channels: usize, data: &[u16]) -> Samples {
    assert_eq!(data.len(), width * height * channels);
    Samples {
        data: data.to_vec(),
        width,
        height,
        channels,
    }
}

/// The ISO 21496-1 formula in double precision. `weight` is -1 for an HDR base.
fn reference(base: f64, sample: f64, parameters: Parameters, weight: f64) -> f64 {
    let (gain_min, gain_max, gamma, (base_offset, alternate_offset)) = parameters;
    let log_gain = gain_min + sample.powf(1.0 / gamma) * (gain_max - gain_min);
    (base + f64::from(base_offset)) * (log_gain * weight).exp2() - f64::from(alternate_offset)
}

#[test]
fn full_size_maps_follow_the_gain_formula_per_channel() {
    let parameters: [Parameters; 3] = [
        (-1.5, 2.5, 1.25, (1.0 / 64.0, 1.0 / 64.0)),
        (-2.0, 3.0, 1.0, (0.0, 0.25)),
        (0.0, 1.0, 0.75, (0.5, 0.0)),
    ];
    let channels = parameters
        .map(|(gain_min, gain_max, gamma, offsets)| channel(gain_min, gain_max, gamma, offsets));
    let codes = [
        0, 1, 255, 12_345, 40_000, 65_534, 65_535, 30_000, 77, 9, 65_000, 3,
    ];
    let base = [
        0.0, 0.25, 1.0, 0.5, 0.75, 0.125, 1.0, 1.0, 1.0, 0.01, 0.9, 0.3_f32,
    ];
    // An HDR base image divides by the same gains.
    for (base_rendition, weight) in [(Rendition::Sdr, 1.0), (Rendition::Hdr, -1.0)] {
        let map = gain_map_for(
            base_rendition,
            samples(2, 2, 3, &codes),
            channels,
            None,
            (2, 2),
        );

        // The second row alone, to check the pixel offset.
        let mut row = base[6..].to_vec();
        map.apply(&mut row, 2);
        let mut rgb = base.to_vec();
        map.apply(&mut rgb, 0);
        assert_eq!(rgb[6..], row);

        for (index, actual) in rgb.iter().enumerate() {
            let expected = reference(
                f64::from(base[index]),
                f64::from(codes[index]) / 65_535.0,
                parameters[index % 3],
                weight,
            );
            assert!(
                (f64::from(*actual) - expected).abs() <= expected.abs() * 1e-5 + 1e-6,
                "{base_rendition} base, sample {index}: {actual} vs {expected}"
            );
        }
    }
}

#[test]
fn an_hdr_base_image_divides_by_the_gains() {
    // One stop of gain turns HDR 2 into SDR 1, where an SDR base would give
    // 4.75. The base offset is added before the gain, and the alternate offset
    // is subtracted after it. Swapped offsets would give 0.625.
    let one_stop = channel(1.0, 1.0, 1.0, (0.5, 0.25));
    let map = gain_map_for(
        Rendition::Hdr,
        samples(1, 1, 1, &[0]),
        [one_stop; 3],
        None,
        (1, 1),
    );
    assert!(map.reconstructs_sdr);
    let mut rgb = [2.0_f32; 3];
    map.apply(&mut rgb, 0);
    assert_eq!(rgb, [1.0; 3]);
}

#[test]
fn smaller_maps_are_sampled_bilinearly_at_pixel_centers() {
    let linear = channel(0.0, 4.0, 1.0, (0.0, 0.0));
    // 2x1 map on a 4x2 base: centers fall at -0.25, 0.25, 0.75 and 1.25 map
    // pixels, clamped to the edge samples.
    let map = gain_map(samples(2, 1, 1, &[0, 65_535]), [linear; 3], None, (4, 2));
    let mut rgb = vec![1.0_f32; 4 * 2 * 3];
    map.apply(&mut rgb, 0);
    for (pixel, weight) in rgb
        .as_chunks::<3>()
        .0
        .iter()
        .zip([0.0, 0.25, 0.75, 1.0].repeat(2))
    {
        let expected = (4.0_f32 * weight).exp2();
        for value in pixel {
            assert!(
                (value - expected).abs() <= expected * 2e-4,
                "{value} vs {expected}"
            );
        }
    }

    // Vertical weights use the same rule.
    let map = gain_map(samples(1, 2, 1, &[0, 65_535]), [linear; 3], None, (1, 4));
    let mut rgb = vec![1.0_f32; 4 * 3];
    map.apply(&mut rgb, 0);
    for (pixel, weight) in rgb
        .as_chunks::<3>()
        .0
        .iter()
        .zip([0.0_f32, 0.25, 0.75, 1.0])
    {
        let expected = (4.0 * weight).exp2();
        assert!((pixel[0] - expected).abs() <= expected * 2e-4);
    }
}

#[test]
fn samples_between_codes_follow_the_formula_where_it_is_steep() {
    // With gamma 4, the gain rises a quarter stop between the two lowest
    // codes. Interpolating gains per code there would be 7% too dark.
    let steep: Parameters = (0.0, 4.0, 4.0, (0.0, 0.0));
    let map = gain_map(
        samples(2, 1, 1, &[0, 1]),
        [channel(steep.0, steep.1, steep.2, steep.3); 3],
        None,
        (4, 2),
    );
    let mut rgb = vec![1.0_f32; 4 * 2 * 3];
    map.apply(&mut rgb, 0);

    // Pixel centers fall at 0, 0.25, 0.75 and 1 between the two samples.
    for (pixel, code) in rgb.as_chunks::<3>().0.iter().zip([0.0, 0.25, 0.75, 1.0]) {
        let expected = reference(1.0, code / 65_535.0, steep, 1.0);
        assert!(
            (f64::from(pixel[0]) - expected).abs() <= 1e-5,
            "{} vs {expected}",
            pixel[0]
        );
    }
    assert!((rgb[3] - 1.130_356).abs() < 1e-5);
}

#[test]
fn channel_counts_of_map_and_parameters_broadcast_both_ways() {
    let per_channel = [
        channel(0.0, 1.0, 1.0, (0.0, 0.0)),
        channel(0.0, 2.0, 1.0, (0.0, 0.0)),
        channel(0.0, 3.0, 1.0, (0.0, 0.0)),
    ];
    // One map channel drives all three parameter sets.
    let map = gain_map(samples(1, 1, 1, &[65_535]), per_channel, None, (1, 1));
    let mut rgb = [1.0_f32; 3];
    map.apply(&mut rgb, 0);
    assert_eq!(rgb, [2.0, 4.0, 8.0]);

    // One parameter set applies to all three map channels.
    let map = gain_map(
        samples(1, 1, 3, &[0, 65_535, 0]),
        [per_channel[1]; 3],
        None,
        (1, 1),
    );
    let mut rgb = [1.0_f32; 3];
    map.apply(&mut rgb, 0);
    assert_eq!(rgb, [1.0, 4.0, 1.0]);
}

#[test]
fn gains_apply_in_the_gain_color_space() {
    let space = || {
        GainSpace::for_profile(&rgb_profile(JxlPrimaries::P3))
            .unwrap()
            .unwrap()
    };
    // Unit gain: a valid BT.2020 color far outside P3's f16 range in gain
    // space must come back unclipped.
    let unit = channel(0.0, 0.0, 1.0, (0.0, 0.0));
    let map = gain_map(samples(1, 1, 1, &[0]), [unit; 3], Some(space()), (1, 1));
    let input = multiply(&space().from_gain, [80_000.0, 0.0, 0.0]);
    let mut rgb = input;
    map.apply(&mut rgb, 0);
    for (actual, expected) in rgb.into_iter().zip(input) {
        assert!((actual - expected).abs() <= expected.abs() * 1e-4 + 0.1);
    }

    // Doubling only P3 red is not a per-channel gain in BT.2020.
    let red_only = [channel(1.0, 1.0, 1.0, (0.0, 0.0)), unit, unit];
    let map = gain_map(samples(1, 1, 1, &[0]), red_only, Some(space()), (1, 1));
    let mut rgb = multiply(&space().from_gain, [0.5, 0.25, 0.125]);
    map.apply(&mut rgb, 0);
    for (actual, expected) in rgb
        .into_iter()
        .zip(multiply(&space().from_gain, [1.0, 0.25, 0.125]))
    {
        assert!((actual - expected).abs() < 1e-5, "{actual} vs {expected}");
    }
}

#[test]
fn extreme_parameters_and_pixels_stay_finite() {
    let p3 = GainSpace::for_profile(&rgb_profile(JxlPrimaries::P3)).unwrap();

    // A 2^120 gain on bright float samples saturates at the f16 range.
    let huge = channel(120.0, 120.0, 1.0, (0.0, 0.0));
    let map = gain_map(samples(1, 1, 1, &[65_535]), [huge; 3], p3, (1, 1));
    let mut rgb = [32.0_f32; 3];
    map.apply(&mut rgb, 0);
    assert_eq!(rgb, [MAX_FINITE_F16; 3]);

    // The largest f32 multiplier on a zero sample is zero, not NaN.
    let wide = channel(-10.0, 127.999_99, 1.0, (0.0, 0.0));
    let map = gain_map(samples(1, 1, 1, &[65_535]), [wide; 3], None, (1, 1));
    let mut rgb = [0.0_f32; 3];
    map.apply(&mut rgb, 0);
    assert_eq!(rgb, [0.0; 3]);

    // Interpolating equal maximum samples with an extreme gamma and no gain
    // range must not leave [0, 1].
    let flat = channel(3.0, 3.0, 1.0 / f64::from(u32::MAX), (0.0, 0.0));
    let map = gain_map(samples(2, 2, 1, &[65_535; 4]), [flat; 3], None, (3, 3));
    let mut rgb = [1.0_f32; 27];
    map.apply(&mut rgb, 0);
    assert_eq!(rgb, [8.0; 27]);

    // Infinite pixels are bounded. Only NaN, which the base image conversion
    // rejects as well, stays NaN.
    let unit = channel(0.0, 0.0, 1.0, (0.0, 0.0));
    let map = gain_map(samples(1, 1, 1, &[0]), [unit; 3], None, (1, 1));
    let mut rgb = [f32::INFINITY, f32::NEG_INFINITY, f32::NAN];
    map.apply(&mut rgb, 0);
    assert_eq!(rgb[..2], [MAX_FINITE_F16, -MAX_FINITE_F16]);
    assert!(rgb[2].is_nan());
}
