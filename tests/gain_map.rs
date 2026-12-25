//! ISO 21496-1 gain maps: HDR reconstruction, the untouched SDR base image,
//! box placement, and fallback to the base image.

use xl_view::decode::{
    DecodeError, DecodeLimits, DecodedImage, GainMapSkipReason, GainMapStatus, Rendition,
    SourceDynamicRange, decode_file, decode_memory, decode_memory_with_rendition,
};

const SIGNATURE: &[u8] = b"\0\0\0\x0cJXL \r\n\x87\n";
/// `base_offset` and `alternate_offset` of the fixture.
const OFFSET: f32 = 1.0 / 64.0;
const SDR_BASE_AVAILABLE: GainMapStatus = GainMapStatus::Available {
    base: Rendition::Sdr,
};

fn fixture_bytes(name: &str) -> Vec<u8> {
    std::fs::read(
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures")
            .join(name),
    )
    .unwrap()
}

fn limits() -> DecodeLimits {
    DecodeLimits::from_memory_ceiling_mib(256)
}

fn boxed(box_type: [u8; 4], payload: &[u8]) -> Vec<u8> {
    let mut bytes = u32::try_from(payload.len() + 8)
        .unwrap()
        .to_be_bytes()
        .to_vec();
    bytes.extend_from_slice(&box_type);
    bytes.extend_from_slice(payload);
    bytes
}

/// A box without a declared size, which extends to the end of the file.
fn open_box(box_type: [u8; 4], payload: &[u8]) -> Vec<u8> {
    let mut bytes = 0_u32.to_be_bytes().to_vec();
    bytes.extend_from_slice(&box_type);
    bytes.extend_from_slice(payload);
    bytes
}

/// Splits a container into its top-level boxes, each with its header.
fn boxes(container: &[u8]) -> Vec<Vec<u8>> {
    let mut boxes = Vec::new();
    let mut rest = container;
    while !rest.is_empty() {
        let size = u32::from_be_bytes(rest[..4].try_into().unwrap()) as usize;
        let (head, tail) = rest.split_at(size);
        boxes.push(head.to_vec());
        rest = tail;
    }
    boxes
}

fn is_gain_map(candidate: &[u8]) -> bool {
    &candidate[4..8] == b"jhgm"
}

/// The gain map fixture split into its base image and its `jhgm` payload.
struct Fixture {
    container: Vec<u8>,
    base: Vec<u8>,
    bundle: Vec<u8>,
}

impl Fixture {
    fn load() -> Self {
        let container = fixture_bytes("jxl/pattern-gain-map.jxl");
        let boxes = boxes(&container);
        let bundle = boxes
            .iter()
            .find(|candidate| is_gain_map(candidate))
            .unwrap()[8..]
            .to_vec();
        let base = boxes
            .iter()
            .filter(|candidate| !is_gain_map(candidate))
            .flatten()
            .copied()
            .collect();
        Self {
            container,
            base,
            bundle,
        }
    }

    /// The base image followed by `trailing` boxes.
    fn with(&self, trailing: &[Vec<u8>]) -> Vec<u8> {
        let mut bytes = self.base.clone();
        bytes.extend(trailing.iter().flatten());
        bytes
    }

    fn metadata_len(&self) -> usize {
        usize::from(u16::from_be_bytes([self.bundle[1], self.bundle[2]]))
    }

    /// Offset of the ISO 21496-1 flags within the bundle.
    const FLAGS: usize = 3 + 4;
    /// Offset of the base headroom, followed by the alternate headroom.
    const HEADROOMS: usize = 3 + 5;
    /// Offset of the three channels' parameters, five rationals each.
    const CHANNELS: usize = Self::HEADROOMS + 16;

    /// Exchanges the base and alternate headrooms of a bundle.
    fn swap_headrooms(bundle: &mut [u8]) {
        let (base, alternate) = bundle[Self::HEADROOMS..Self::HEADROOMS + 16].split_at_mut(8);
        base.swap_with_slice(alternate);
    }

    /// Offset of the gain map codestream within the bundle.
    fn codestream_offset(&self) -> usize {
        3 + self.metadata_len() + 1 + 4
    }

    /// The bundle with another gain map codestream.
    fn bundle_with_codestream(&self, codestream: &[u8]) -> Vec<u8> {
        let mut bundle = self.bundle[..self.codestream_offset()].to_vec();
        bundle.extend_from_slice(codestream);
        bundle
    }
}

/// Appends a box to any fixture, wrapping a bare codestream in a container.
fn with_trailing_box(image: &[u8], trailing: &[u8]) -> Vec<u8> {
    let mut bytes = if image.starts_with(SIGNATURE) {
        image.to_vec()
    } else {
        let mut bytes = SIGNATURE.to_vec();
        bytes.extend(boxed(*b"ftyp", b"jxl \0\0\0\0jxl "));
        bytes.extend(boxed(*b"jxlc", image));
        bytes
    };
    bytes.extend_from_slice(trailing);
    bytes
}

/// A Brotli stream of stored, uncompressed meta-blocks.
fn stored_brotli(data: &[u8]) -> Vec<u8> {
    let mut stream = Vec::new();
    for (index, block) in data.chunks(1 << 16).enumerate() {
        // ISLAST = 0, MNIBBLES = 4, MLEN - 1, ISUNCOMPRESSED = 1. The first
        // block also carries the one-bit WBITS = 16 stream header.
        let length = u32::try_from(block.len() - 1).unwrap();
        let header = if index == 0 {
            (length << 4) | (1 << 20)
        } else {
            (length << 3) | (1 << 19)
        };
        stream.extend_from_slice(&header.to_le_bytes()[..3]);
        stream.extend_from_slice(block);
    }
    // ISLAST = 1, ISLASTEMPTY = 1.
    stream.push(3);
    stream
}

fn compressed_gain_map(bundle: &[u8]) -> Vec<u8> {
    let mut payload = b"jhgm".to_vec();
    payload.extend(stored_brotli(bundle));
    payload
}

fn pixels(image: &DecodedImage) -> &[f32] {
    assert_eq!(image.store.coarse_downsample(), 1);
    image.store.coarse_pixels()
}

/// Largest difference in stops, with a floor that keeps noise near black small.
fn max_stops_between(actual: &DecodedImage, expected: &DecodedImage) -> f32 {
    pixels(actual)
        .iter()
        .zip(pixels(expected))
        .map(|(actual, expected)| {
            ((actual.max(0.0) + 0.01) / (expected.max(0.0) + 0.01))
                .log2()
                .abs()
        })
        .fold(0.0, f32::max)
}

fn assert_falls_back(bytes: &[u8], base: &DecodedImage, reason: GainMapSkipReason, case: &str) {
    for rendition in [Rendition::Hdr, Rendition::Sdr] {
        let decoded = decode_memory_with_rendition(bytes, limits(), rendition)
            .unwrap_or_else(|error| panic!("{case}: {error}"));
        assert_eq!(
            decoded.gain_map,
            Some(GainMapStatus::NotApplied(reason)),
            "{case} as {rendition:?}"
        );
        assert_eq!(pixels(&decoded), pixels(base), "{case} as {rendition:?}");
        assert_eq!(decoded.hdr_source, base.hdr_source, "{case}");
        assert_eq!(decoded.source_peak, base.source_peak, "{case}");
    }
}

#[test]
fn hdr_rendition_reconstructs_the_hlg_pattern() {
    let fixture = Fixture::load();
    let hdr = decode_memory(&fixture.container, limits()).unwrap();
    assert_eq!(
        hdr.gain_map,
        Some(GainMapStatus::Applied {
            base: Rendition::Sdr,
            headroom_stops: 2.3
        })
    );
    // The base image's encoding is reported, with the HDR claim of the pixels.
    assert_eq!(hdr.source_dynamic_range, SourceDynamicRange::Sdr);
    assert!(hdr.hdr_source);
    let peak = hdr.source_peak.nits();
    assert!((peak - 1_000.0).abs() < 10.0, "measured peak {peak}");

    // The 8-bit gain map spans four stops, so one code is 0.016 stops.
    let reference = decode_memory(&fixture_bytes("jxl/pattern-hlg.jxl"), limits()).unwrap();
    let error = max_stops_between(&hdr, &reference);
    assert!(error < 0.03, "{error} stops from the HLG pattern");
}

#[test]
fn sdr_rendition_is_the_untouched_base_image() {
    let fixture = Fixture::load();
    let base = decode_memory(&fixture.base, limits()).unwrap();
    assert_eq!(base.gain_map, None);
    assert!(!base.hdr_source);

    let sdr = decode_memory_with_rendition(&fixture.container, limits(), Rendition::Sdr).unwrap();
    assert_eq!(sdr.gain_map, Some(SDR_BASE_AVAILABLE));
    assert_eq!(pixels(&sdr), pixels(&base));
    assert!(!sdr.hdr_source);
    assert_eq!(sdr.source_peak, base.source_peak);
    assert_eq!(sdr.memory_cost_bytes, base.memory_cost_bytes);
}

#[test]
fn hdr_base_images_reconstruct_their_sdr_image() {
    let fixture = Fixture::load();
    let sdr_base = decode_memory(&fixture.base, limits()).unwrap();
    // Gains store log2(HDR / SDR) whichever image is the base. So with swapped
    // headrooms the fixture's gain map turns the HLG pattern back into its SDR
    // base image. The linear pattern describes the same light.
    let mut bundle = fixture.bundle.clone();
    Fixture::swap_headrooms(&mut bundle);
    let gain_map = boxed(*b"jhgm", &bundle);
    for name in ["jxl/pattern-hlg.jxl", "jxl/pattern-linear.jxl"] {
        let image = fixture_bytes(name);
        let hdr_base = decode_memory(&image, limits()).unwrap();
        let bytes = with_trailing_box(&image, &gain_map);

        let sdr = decode_memory_with_rendition(&bytes, limits(), Rendition::Sdr).unwrap();
        let applied = GainMapStatus::Applied {
            base: Rendition::Hdr,
            headroom_stops: 0.0,
        };
        assert_eq!(sdr.gain_map, Some(applied), "{name}");
        assert!(applied.differs_for(Rendition::Hdr) && !applied.differs_for(Rendition::Sdr));
        let error = max_stops_between(&sdr, &sdr_base);
        assert!(
            error < 0.03,
            "{name}: {error} stops from the SDR base image"
        );
        // Presented like the SDR base image, without an HDR claim.
        assert!(!sdr.hdr_source, "{name}");
        assert_eq!(sdr.source_peak, sdr_base.source_peak, "{name}");

        // The HDR rendition is the untouched base image.
        let hdr = decode_memory(&bytes, limits()).unwrap();
        let available = GainMapStatus::Available {
            base: Rendition::Hdr,
        };
        assert_eq!(hdr.gain_map, Some(available), "{name}");
        assert!(available.differs_for(Rendition::Sdr) && !available.differs_for(Rendition::Hdr));
        assert_eq!(pixels(&hdr), pixels(&hdr_base), "{name}");
        assert_eq!(hdr.hdr_source, hdr_base.hdr_source, "{name}");
        assert_eq!(hdr.source_peak, hdr_base.source_peak, "{name}");
    }
}

#[test]
fn pq_base_images_divide_by_a_constant_gain() {
    // The fixture's gain map with swapped headrooms, and a constant gain of
    // 2.3 stops without offsets in every channel. Every reconstructed pixel
    // is then the base pixel divided by 2^2.3. A gain that is equal in all
    // channels commutes with any color matrix, so the P3 gain color space of
    // the XYB file keeps the result exact as well.
    let fixture = Fixture::load();
    let mut bundle = fixture.bundle.clone();
    Fixture::swap_headrooms(&mut bundle);
    let parameters: [(i32, u32); 5] = [(23, 10), (23, 10), (1, 1), (0, 1), (0, 1)];
    for channel in bundle[Fixture::CHANNELS..Fixture::CHANNELS + 3 * 40]
        .as_chunks_mut::<40>()
        .0
    {
        for (field, (numerator, denominator)) in
            channel.as_chunks_mut::<8>().0.iter_mut().zip(parameters)
        {
            field[..4].copy_from_slice(&numerator.to_be_bytes());
            field[4..].copy_from_slice(&denominator.to_be_bytes());
        }
    }
    let gain_map = boxed(*b"jhgm", &bundle);
    let divisor = 2.3_f32.exp2();
    for name in ["jxl/ramp-pq-1000.jxl", "jxl/hdr-p3-pq-xyb.jxl"] {
        let image = fixture_bytes(name);
        let hdr_base = decode_memory(&image, limits()).unwrap();
        let bytes = with_trailing_box(&image, &gain_map);
        let sdr = decode_memory_with_rendition(&bytes, limits(), Rendition::Sdr).unwrap();
        assert!(
            matches!(
                sdr.gain_map,
                Some(GainMapStatus::Applied {
                    base: Rendition::Hdr,
                    ..
                })
            ),
            "{name}: {:?}",
            sdr.gain_map
        );
        for (actual, base) in pixels(&sdr)
            .as_chunks::<4>()
            .0
            .iter()
            .zip(pixels(&hdr_base).as_chunks::<4>().0)
        {
            for (actual, base) in actual[..3].iter().zip(&base[..3]) {
                let expected = base / divisor;
                assert!(
                    (actual - expected).abs() <= expected.abs() * 1e-4 + 1e-6,
                    "{name}: {actual} vs {expected}"
                );
            }
        }
    }
}

#[test]
fn gain_map_boxes_apply_wherever_they_are_stored() {
    let fixture = Fixture::load();
    let expected = decode_memory(&fixture.container, limits()).unwrap();
    let padding = boxed(*b"junk", &[0; 300]);
    for (case, bytes) in [
        (
            "after the codestream",
            fixture.with(&[boxed(*b"jhgm", &fixture.bundle), padding.clone()]),
        ),
        (
            "open at the end of the file",
            fixture.with(&[padding.clone(), open_box(*b"jhgm", &fixture.bundle)]),
        ),
        (
            "compressed",
            fixture.with(&[boxed(*b"brob", &compressed_gain_map(&fixture.bundle))]),
        ),
        (
            "compressed and open at the end of the file",
            fixture.with(&[open_box(*b"brob", &compressed_gain_map(&fixture.bundle))]),
        ),
    ] {
        let decoded =
            decode_memory(&bytes, limits()).unwrap_or_else(|error| panic!("{case}: {error}"));
        assert_eq!(decoded.gain_map, expected.gain_map, "{case}");
        assert_eq!(pixels(&decoded), pixels(&expected), "{case}");

        // Files use a different input than memory and must also default to HDR.
        let path = std::env::temp_dir().join(format!(
            "xl-view-gain-map-{}-{}.jxl",
            std::process::id(),
            case.replace(' ', "-")
        ));
        std::fs::write(&path, &bytes).unwrap();
        let decoded = decode_file(&path, limits());
        std::fs::remove_file(&path).unwrap();
        let decoded = decoded.unwrap_or_else(|error| panic!("{case} from a file: {error}"));
        assert_eq!(decoded.gain_map, expected.gain_map, "{case} from a file");
        assert_eq!(pixels(&decoded), pixels(&expected), "{case} from a file");
    }
}

#[test]
fn unusable_gain_map_metadata_falls_back_to_the_base_image() {
    let fixture = Fixture::load();
    let base = decode_memory(&fixture.base, limits()).unwrap();
    let edited = |edit: &dyn Fn(&mut Vec<u8>)| {
        let mut bundle = fixture.bundle.clone();
        edit(&mut bundle);
        fixture.with(&[boxed(*b"jhgm", &bundle)])
    };

    for (case, bytes, reason) in [
        (
            "reserved metadata flag",
            edited(&|bundle| bundle[Fixture::FLAGS] |= 0x08),
            GainMapSkipReason::Unsupported,
        ),
        (
            "newer bundle version",
            edited(&|bundle| bundle[0] = 1),
            GainMapSkipReason::Unsupported,
        ),
        (
            "SDR base image with the higher headroom",
            edited(&|bundle| Fixture::swap_headrooms(bundle)),
            GainMapSkipReason::Unsupported,
        ),
        (
            "equal headrooms",
            edited(&|bundle| {
                bundle.copy_within(
                    Fixture::HEADROOMS + 8..Fixture::HEADROOMS + 16,
                    Fixture::HEADROOMS,
                );
            }),
            GainMapSkipReason::NoHeadroom,
        ),
        (
            "zero denominator",
            edited(&|bundle| bundle[Fixture::HEADROOMS + 4..Fixture::HEADROOMS + 8].fill(0)),
            GainMapSkipReason::Malformed,
        ),
        (
            "truncated bundle",
            edited(&|bundle| bundle.truncate(100)),
            GainMapSkipReason::Malformed,
        ),
        (
            "alternate ICC profile",
            edited(&|bundle| {
                // Gains in the alternate color space, described by an ICC profile.
                bundle[Fixture::FLAGS] &= !0x40;
                let icc_length = fixture.codestream_offset() - 4;
                bundle[icc_length..icc_length + 4].copy_from_slice(&3_u32.to_be_bytes());
                bundle.splice(icc_length + 4..icc_length + 4, [1, 2, 3]);
            }),
            GainMapSkipReason::UnsupportedProfile,
        ),
    ] {
        assert_falls_back(&bytes, &base, reason, case);
    }
}

#[test]
fn unusable_gain_map_images_and_boxes_fall_back_to_the_base_image() {
    let fixture = Fixture::load();
    let base = decode_memory(&fixture.base, limits()).unwrap();
    let with_codestream = |codestream: &[u8]| {
        fixture.with(&[boxed(*b"jhgm", &fixture.bundle_with_codestream(codestream))])
    };

    for (case, bytes, reason) in [
        (
            "gain map image that is not JPEG XL",
            with_codestream(b"not a codestream"),
            GainMapSkipReason::Malformed,
        ),
        (
            "rotated gain map image",
            with_codestream(&fixture_bytes("jxl/orientation-6.jxl")),
            GainMapSkipReason::Unsupported,
        ),
        (
            "gain map image with alpha",
            with_codestream(&fixture_bytes("jxl/alpha.jxl")),
            GainMapSkipReason::Unsupported,
        ),
        (
            "animated gain map image",
            with_codestream(&fixture_bytes("jxl/animation-hidden-frame.jxl")),
            GainMapSkipReason::Unsupported,
        ),
        (
            "gain map image decoded to another profile",
            with_codestream(&fixture_bytes("jxl/icc-xyb.jxl")),
            GainMapSkipReason::UnsupportedProfile,
        ),
        (
            "two gain maps",
            fixture.with(&[
                boxed(*b"jhgm", &fixture.bundle),
                boxed(*b"jhgm", &fixture.bundle),
            ]),
            GainMapSkipReason::Unsupported,
        ),
        (
            "corrupt compression",
            fixture.with(&[boxed(*b"brob", b"jhgmnot a brotli stream")]),
            GainMapSkipReason::Malformed,
        ),
    ] {
        assert_falls_back(&bytes, &base, reason, case);
    }
}

#[test]
fn a_cut_off_gain_map_image_is_found_when_it_is_decoded() {
    let fixture = Fixture::load();
    let base = decode_memory(&fixture.base, limits()).unwrap();
    let codestream = &fixture.bundle[fixture.codestream_offset()..];
    let bundle = fixture.bundle_with_codestream(&codestream[..codestream.len() / 2]);
    let bytes = fixture.with(&[boxed(*b"jhgm", &bundle)]);

    // The SDR rendition reads only the gain map's header, which is intact.
    let sdr = decode_memory_with_rendition(&bytes, limits(), Rendition::Sdr).unwrap();
    assert_eq!(sdr.gain_map, Some(SDR_BASE_AVAILABLE));
    assert_eq!(pixels(&sdr), pixels(&base));

    // The HDR rendition falls back, and its status asks for no further decode.
    let hdr = decode_memory(&bytes, limits()).unwrap();
    let status = GainMapStatus::NotApplied(GainMapSkipReason::Malformed);
    assert_eq!(hdr.gain_map, Some(status));
    assert_eq!(pixels(&hdr), pixels(&base));
    assert!(!status.differs_for(Rendition::Hdr) && !status.differs_for(Rendition::Sdr));
}

#[test]
fn broken_container_framing_still_fails_the_decode() {
    let fixture = Fixture::load();
    // A gain map box that ends before its declared size is a truncated file.
    let mut truncated = fixture.with(&[boxed(*b"jhgm", &fixture.bundle)]);
    truncated.truncate(truncated.len() - 10);
    assert!(matches!(
        decode_memory(&truncated, limits()),
        Err(DecodeError::Decoder(_))
    ));
}

#[test]
fn unsupported_base_images_keep_their_own_pixels() {
    let gain_map = boxed(*b"jhgm", &Fixture::load().bundle);
    for (name, reason) in [
        ("jxl/pattern-pq.jxl", GainMapSkipReason::Unsupported),
        ("jxl/pattern-hlg.jxl", GainMapSkipReason::Unsupported),
        ("jxl/linear-bt2020.jxl", GainMapSkipReason::Unsupported),
        ("jxl/orientation-6.jxl", GainMapSkipReason::Unsupported),
        ("jxl/grayscale.jxl", GainMapSkipReason::UnsupportedProfile),
        ("jxl/icc-xyb.jxl", GainMapSkipReason::UnsupportedProfile),
    ] {
        let image = fixture_bytes(name);
        let base = decode_memory(&image, limits()).unwrap();
        assert_falls_back(&with_trailing_box(&image, &gain_map), &base, reason, name);
    }
}

#[test]
fn animations_keep_their_first_frame() {
    let gain_map = boxed(*b"jhgm", &Fixture::load().bundle);
    let animation = fixture_bytes("jxl/animation.jxl");
    let base = decode_memory(&animation, limits()).unwrap();

    let mut early = SIGNATURE.to_vec();
    early.extend(boxed(*b"ftyp", b"jxl \0\0\0\0jxl "));
    early.extend_from_slice(&gain_map);
    early.extend(boxed(*b"jxlc", &animation));
    assert_falls_back(&early, &base, GainMapSkipReason::Unsupported, "early box");

    // Boxes after the first frame are not read, so nothing is known about them.
    let late = decode_memory(&with_trailing_box(&animation, &gain_map), limits()).unwrap();
    assert_eq!(late.gain_map, None);
    assert_eq!(pixels(&late), pixels(&base));
}

const SRGB_TO_BT2020: [[f32; 3]; 3] = [
    [0.627_404, 0.329_283, 0.043_313],
    [0.069_097, 0.919_540, 0.011_362],
    [0.016_391, 0.088_013, 0.895_595],
];
const BT2020_TO_SRGB: [[f32; 3]; 3] = [
    [1.660_491, -0.587_641, -0.072_850],
    [-0.124_550, 1.132_9, -0.008_349],
    [-0.018_151, -0.100_579, 1.118_73],
];

fn multiply(matrix: &[[f32; 3]; 3], vector: [f32; 3]) -> [f32; 3] {
    matrix.map(|row| row[0] * vector[0] + row[1] * vector[1] + row[2] * vector[2])
}

/// Checks `actual` against gains applied in linear sRGB to `base`.
///
/// The fixture applies its gains in BT.2020, so its two renditions give the
/// per-channel gain of every pixel without decoding the gain map here.
fn assert_gains_applied_in_srgb(actual: &DecodedImage, base: &DecodedImage, case: &str) {
    let fixture = Fixture::load();
    let hdr = decode_memory(&fixture.container, limits()).unwrap();
    let sdr = decode_memory_with_rendition(&fixture.container, limits(), Rendition::Sdr).unwrap();
    let mut checked = 0;
    let mut differs_from_bt2020_gains = false;
    for (((actual, base), hdr), sdr) in pixels(actual)
        .as_chunks::<4>()
        .0
        .iter()
        .zip(pixels(base).as_chunks::<4>().0)
        .zip(pixels(&hdr).as_chunks::<4>().0)
        .zip(pixels(&sdr).as_chunks::<4>().0)
        .step_by(37)
    {
        let gain: [f32; 3] =
            std::array::from_fn(|channel| (hdr[channel] + OFFSET) / (sdr[channel] + OFFSET));
        let in_srgb = multiply(&BT2020_TO_SRGB, [base[0], base[1], base[2]]);
        let expected = multiply(
            &SRGB_TO_BT2020,
            std::array::from_fn(|channel| (in_srgb[channel] + OFFSET) * gain[channel] - OFFSET),
        );
        for channel in 0..3 {
            let tolerance = expected[channel].abs() * 0.004 + 0.004;
            assert!(
                (actual[channel] - expected[channel]).abs() <= tolerance,
                "{case}: {} vs {}",
                actual[channel],
                expected[channel]
            );
            let in_bt2020 = (base[channel] + OFFSET) * gain[channel] - OFFSET;
            differs_from_bt2020_gains |= (actual[channel] - in_bt2020).abs() > 0.05;
        }
        checked += 1;
    }
    assert!(checked > 10_000);
    // Per-channel gains do not commute with the color matrix.
    assert!(differs_from_bt2020_gains, "{case}");
}

#[test]
fn gains_apply_in_the_base_images_color_space() {
    let fixture = Fixture::load();
    let image = fixture_bytes("jxl/pattern-srgb.jxl");
    let base = decode_memory(&image, limits()).unwrap();
    let decoded = decode_memory(
        &with_trailing_box(&image, &boxed(*b"jhgm", &fixture.bundle)),
        limits(),
    )
    .unwrap();
    assert!(matches!(
        decoded.gain_map,
        Some(GainMapStatus::Applied { .. })
    ));
    assert!(decoded.hdr_source);
    assert_gains_applied_in_srgb(&decoded, &base, "sRGB base image");

    // A base image with a matrix ICC profile, here Adobe RGB, applies it too.
    let image = fixture_bytes("jxl/icc.jxl");
    let decoded = decode_memory(
        &with_trailing_box(&image, &boxed(*b"jhgm", &fixture.bundle)),
        limits(),
    )
    .unwrap();
    assert!(matches!(
        decoded.gain_map,
        Some(GainMapStatus::Applied { .. })
    ));
}

#[test]
fn gains_apply_in_the_alternate_color_space_when_requested() {
    let fixture = Fixture::load();
    let expected = decode_memory(&fixture.container, limits()).unwrap();
    let base = decode_memory(&fixture.base, limits()).unwrap();
    let color_encoding_length = fixture.codestream_offset() - 5;

    // Without its own profile, the alternate image shares the base image's.
    let mut inherited = fixture.bundle.clone();
    inherited[Fixture::FLAGS] &= !0x40;
    let decoded = decode_memory(&fixture.with(&[boxed(*b"jhgm", &inherited)]), limits()).unwrap();
    assert_eq!(pixels(&decoded), pixels(&expected));

    // An all-default color encoding makes the alternate image sRGB.
    let mut srgb = inherited.clone();
    srgb[color_encoding_length] = 1;
    srgb.insert(color_encoding_length + 1, 1);
    let decoded = decode_memory(&fixture.with(&[boxed(*b"jhgm", &srgb)]), limits()).unwrap();
    assert!(matches!(
        decoded.gain_map,
        Some(GainMapStatus::Applied { .. })
    ));
    assert_gains_applied_in_srgb(&decoded, &base, "sRGB alternate image");

    // The alternate profile is ignored when gains use the base color space.
    let mut ignored = fixture.bundle.clone();
    ignored[color_encoding_length] = 1;
    ignored.insert(color_encoding_length + 1, 1);
    let decoded = decode_memory(&fixture.with(&[boxed(*b"jhgm", &ignored)]), limits()).unwrap();
    assert_eq!(pixels(&decoded), pixels(&expected));
}

#[test]
fn smaller_and_single_channel_gain_map_images_are_resampled() {
    let fixture = Fixture::load();
    let base = decode_memory(&fixture.base, limits()).unwrap();
    for name in ["jxl/grayscale.jxl", "jxl/linear-bt2020.jxl", "jxl/icc.jxl"] {
        let bundle = fixture.bundle_with_codestream(&fixture_bytes(name));
        let decoded = decode_memory(&fixture.with(&[boxed(*b"jhgm", &bundle)]), limits()).unwrap();
        assert!(
            matches!(decoded.gain_map, Some(GainMapStatus::Applied { .. })),
            "{name}: {:?}",
            decoded.gain_map
        );
        // Gains span -1.5 to +2.5 stops around the base image.
        for (actual, base) in pixels(&decoded).iter().zip(pixels(&base)) {
            let low = (base + OFFSET) * 0.353 - OFFSET - 1e-3;
            let high = (base + OFFSET) * 5.66 - OFFSET + 1e-3;
            assert!(
                (low..=high).contains(actual),
                "{name}: {actual} from {base}"
            );
        }
    }
}

/// Largest error relative to `expected`, with a floor that keeps the error of
/// 8-bit samples near black small.
fn max_relative_error(actual: &DecodedImage, expected: &DecodedImage) -> f32 {
    pixels(actual)
        .iter()
        .zip(pixels(expected))
        .map(|(actual, expected)| (actual - expected).abs() / (expected.abs() + 0.02))
        .fold(0.0, f32::max)
}

#[test]
fn jpeg_gain_maps_reconstruct_like_the_jpeg_xl_fixture() {
    let container = Fixture::load().container;
    // Read from a file, which takes another input than memory.
    let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/jpeg/pattern-gain-map.jpg");
    let hdr = decode_file(&path, limits()).unwrap();
    assert_eq!(
        hdr.gain_map,
        Some(GainMapStatus::Applied {
            base: Rendition::Sdr,
            headroom_stops: 2.3
        })
    );
    assert!(hdr.hdr_source);
    // The base image and the gain map are 8-bit JPEGs, each within two codes
    // of the lossless JPEG XL samples.
    let reference = decode_memory(&container, limits()).unwrap();
    let error = max_relative_error(&hdr, &reference);
    assert!(error < 0.08, "HDR: {error}");

    let bytes = fixture_bytes("jpeg/pattern-gain-map.jpg");
    let sdr = decode_memory_with_rendition(&bytes, limits(), Rendition::Sdr).unwrap();
    assert_eq!(sdr.gain_map, Some(SDR_BASE_AVAILABLE));
    assert!(!sdr.hdr_source);
    let reference = decode_memory_with_rendition(&container, limits(), Rendition::Sdr).unwrap();
    let error = max_relative_error(&sdr, &reference);
    assert!(error < 0.08, "SDR: {error}");

    for name in [
        // The same parameters as Ultra HDR XMP,
        "jpeg/pattern-gain-map-xmp.jpg",
        // with XMP of other parameters, which the ISO 21496-1 segment outranks,
        // and gains in the alternate color space, which a LUT profile names
        // only by its CICP tag. It is BT.2020 like the base image,
        "jpeg/pattern-gain-map-both.jpg",
        // and both images stored turned back for EXIF orientation 6, which
        // the gain map follows. Turning blocks of 8x8 pixels loses nothing
        // here, so the pixels are identical.
        "jpeg/pattern-gain-map-orientation-6.jpg",
    ] {
        let decoded = decode_memory(&fixture_bytes(name), limits()).unwrap();
        assert_eq!(decoded.gain_map, hdr.gain_map, "{name}");
        assert_eq!(pixels(&decoded), pixels(&hdr), "{name}");
    }

    // Incomplete XMP packets and a padded marker do not hide the packet that
    // describes the gain map, which is the first segment of both images.
    let bytes = fixture_bytes("jpeg/pattern-gain-map-xmp.jpg");
    let gain_map = bytes
        .windows(4)
        .rposition(|bytes| bytes == b"\xff\xd8\xff\xe1")
        .unwrap();
    let mut incomplete = b"\xff\xe1\0\0http://ns.adobe.com/xap/1.0/\0\
        <rdf:RDF xmlns:rdf='http://www.w3.org/1999/02/22-rdf-syntax-ns#'>\
        <rdf:Description xmlns:hdrgm='http://ns.adobe.com/hdr-gain-map/1.0/' hdrgm:Gamma='1'/>\
        </rdf:RDF>"
        .to_vec();
    incomplete[3] = u8::try_from(incomplete.len() - 2).unwrap();
    let surround = |image: &[u8]| {
        let (start, rest) = image.split_at(2);
        let (packet, rest) = rest.split_at(2 + usize::from(u16::from_be_bytes([rest[2], rest[3]])));
        [start, b"\xff", &incomplete, packet, &incomplete, rest].concat()
    };
    let mut surrounded = surround(&bytes[..gain_map]);
    // The MPF index holds the size of the gain map image.
    let size_of = |image: &[u8]| u32::try_from(image.len()).unwrap().to_be_bytes();
    let size = size_of(&bytes[gain_map..]);
    let at = surrounded
        .windows(4)
        .position(|bytes| bytes == size)
        .unwrap();
    let gain_map = surround(&bytes[gain_map..]);
    surrounded[at..at + 4].copy_from_slice(&size_of(&gain_map));
    surrounded.extend(gain_map);
    let decoded = decode_memory(&surrounded, limits()).unwrap();
    assert_eq!(decoded.gain_map, hdr.gain_map);
}

#[test]
fn unusable_jpeg_gain_maps_fall_back_to_the_base_image() {
    let bytes = fixture_bytes("jpeg/pattern-gain-map.jpg");
    let base = decode_memory_with_rendition(&bytes, limits(), Rendition::Sdr).unwrap();
    let urn = b"urn:iso:std:iso:ts:21496:-1\0";
    let find = |needle: &[u8], from: usize| {
        from + bytes[from..]
            .windows(needle.len())
            .position(|window| window == needle)
            .unwrap()
    };
    let edited = |at: usize, value: u8| {
        let mut edited = bytes.clone();
        edited[at] = value;
        edited
    };
    let primary_urn = find(urn, 0);
    let map_urn = find(urn, primary_urn + 1);
    for (case, bytes, reason) in [
        (
            "gain map image cut off",
            bytes[..bytes.len() - 100].to_vec(),
            GainMapSkipReason::Malformed,
        ),
        (
            "no MPF index",
            edited(find(b"MPF\0", 0), b'X'),
            GainMapSkipReason::Malformed,
        ),
        (
            "newer ISO 21496-1 version",
            edited(map_urn + urn.len() + 1, 1),
            GainMapSkipReason::Unsupported,
        ),
    ] {
        assert_falls_back(&bytes, &base, reason, case);
    }

    // An ISO 21496-1 segment of a later version gives way to the XMP of the
    // same gain map, here with 4 stops of headroom.
    let both = fixture_bytes("jpeg/pattern-gain-map-both.jpg");
    let mut later = both.clone();
    let map_urn = both
        .windows(urn.len())
        .enumerate()
        .filter(|(_, window)| window == urn)
        .nth(1)
        .unwrap()
        .0;
    later[map_urn + urn.len() + 1] = 1;
    let decoded = decode_memory(&later, limits()).unwrap();
    assert_eq!(
        decoded.gain_map,
        Some(GainMapStatus::Applied {
            base: Rendition::Sdr,
            headroom_stops: 4.0
        })
    );

    // A primary image of another Ultra HDR version announces nothing that
    // XL-View reads.
    let mut xmp = fixture_bytes("jpeg/pattern-gain-map-xmp.jpg");
    let version = b"hdrgm:Version=\"1.0\"";
    let at = xmp
        .windows(version.len())
        .position(|window| window == version)
        .unwrap();
    xmp[at + version.len() - 4] = b'2';
    let other_version = decode_memory(&xmp, limits()).unwrap();
    assert_eq!(other_version.gain_map, None);
    assert_eq!(pixels(&other_version), pixels(&base));

    // Without the announcement in the primary image, the gain map is not
    // looked for, as in camera files with MPF previews.
    let unannounced = decode_memory(&edited(primary_urn, b'x'), limits()).unwrap();
    assert_eq!(unannounced.gain_map, None);
    assert_eq!(pixels(&unannounced), pixels(&base));
}
