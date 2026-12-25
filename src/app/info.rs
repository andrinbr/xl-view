//! What the info sidebar shows about the loaded image.

use std::path::Path;
use std::time::Duration;

use xl_view::color::{HDR_REFERENCE_WHITE_NITS, SourceIntensityTarget};
use xl_view::decode::{DecodedImage, GainMapStatus, SourceColorEncoding, SourceDynamicRange};
use xl_view::metadata::{Direction, ExifMetadata, XmpMetadata};
use xl_view::units::{
    BYTES_PER_GIB, BYTES_PER_MIB, bytes_to_mib, format_mib, milliseconds, u64_from_usize,
};

use super::files::file_name;
use crate::ui::{InfoRow, InfoSection, InfoSectionKind};

#[derive(Debug)]
pub(super) struct LoadedImageSummary {
    pub(super) dimensions: (u32, u32),
    pub(super) file_name: String,
    pub(super) gain_map: Option<GainMapStatus>,
    pub(super) hdr_source: bool,
    /// What the info sidebar shows below its status line, which describes
    /// the output. The image does not change, so they are built only once.
    pub(super) sections: Vec<InfoSection>,
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum DecodeTiming {
    Measured(Duration),
    CacheHit(Duration),
}

impl LoadedImageSummary {
    /// `file_bytes` is the size of the file that was decoded.
    pub(super) fn from_decoded(
        path: &Path,
        file_bytes: u64,
        image: &DecodedImage,
        decode_timing: DecodeTiming,
    ) -> Self {
        let file_name = file_name(path);
        Self {
            dimensions: (image.width, image.height),
            gain_map: image.gain_map,
            hdr_source: image.hdr_source,
            sections: info_sections(&file_name, file_bytes, image, decode_timing),
            file_name,
        }
    }
}

fn info_sections(
    file_name: &str,
    file_bytes: u64,
    image: &DecodedImage,
    decode_timing: DecodeTiming,
) -> Vec<InfoSection> {
    let (source_color_space, source_transfer) =
        source_encoding_details(&image.metadata.color_encoding);
    let range = source_range_summary(
        image.hdr_source,
        &source_transfer,
        matches!(image.gain_map, Some(GainMapStatus::Applied { .. })),
    );
    let mut source_rows = vec![
        ("Range".to_owned(), range),
        ("Color space".to_owned(), source_color_space),
    ];
    if let Some(status) = image.gain_map {
        source_rows.push(("Gain map".to_owned(), gain_map_summary(status)));
    }
    source_rows.push(("Source peak".to_owned(), source_peak_summary(image)));
    let mut source_rows = text_rows(source_rows);
    source_rows.push(InfoRow::Histogram {
        bins: image.histogram,
        intensity_target: histogram_target(image),
    });
    let mut sections = vec![
        InfoSection {
            kind: InfoSectionKind::Image,
            rows: text_rows(vec![
                ("File".to_owned(), file_summary(file_name, file_bytes)),
                (
                    "Dimensions".to_owned(),
                    dimensions_summary(image.width, image.height),
                ),
                (
                    "Decode".to_owned(),
                    decode_summary(decode_timing, image.memory_cost_bytes),
                ),
            ]),
        },
        InfoSection {
            kind: InfoSectionKind::Source,
            rows: source_rows,
        },
    ];
    let exif = image.metadata.exif.as_ref();
    let xmp = image.metadata.xmp.as_ref();
    for (kind, rows) in [
        (InfoSectionKind::Capture, capture_metadata_rows(exif)),
        (InfoSectionKind::Location, location_metadata_rows(exif)),
        (
            InfoSectionKind::Attribution,
            attribution_metadata_rows(exif, xmp),
        ),
    ] {
        if !rows.is_empty() {
            let rows = text_rows(rows);
            sections.push(InfoSection { kind, rows });
        }
    }
    sections
}

/// The declared intensity target of a PQ or HLG source, or the headroom of
/// the image that a gain map reconstructs. The histogram marks it.
fn histogram_target(image: &DecodedImage) -> Option<SourceIntensityTarget> {
    match image.gain_map {
        Some(GainMapStatus::Applied { headroom_stops, .. }) if headroom_stops > 0.0 => {
            SourceIntensityTarget::new(
                f64::from(HDR_REFERENCE_WHITE_NITS) * f64::from(headroom_stops).exp2(),
            )
        }
        // The SDR image reconstructed from an HDR base has no headroom to mark.
        Some(GainMapStatus::Applied { .. }) => None,
        _ => image.intensity_target.filter(|_| {
            matches!(
                image.source_dynamic_range,
                SourceDynamicRange::Pq | SourceDynamicRange::Hlg
            )
        }),
    }
}

fn source_peak_summary(image: &DecodedImage) -> String {
    let peak = image.source_peak.nits();
    // The base image's target or unit does not describe a reconstructed image.
    if matches!(image.gain_map, Some(GainMapStatus::Applied { .. })) {
        return format!("{peak:.0} nits");
    }
    let reference = match image.source_dynamic_range {
        SourceDynamicRange::Sdr => None,
        SourceDynamicRange::Linear => image.linear_unit.map(|unit| {
            let suffix = if unit.assumed { ", assumed" } else { "" };
            format!("unit {:.0} nits{suffix}", unit.nits)
        }),
        SourceDynamicRange::Pq | SourceDynamicRange::Hlg => image
            .intensity_target
            .map(|target| format!("target {:.0} nits", target.nits())),
    };
    match reference {
        Some(reference) => format!("{peak:.0} nits ({reference})"),
        None => format!("{peak:.0} nits"),
    }
}

fn text_rows(rows: Vec<(String, String)>) -> Vec<InfoRow> {
    rows.into_iter()
        .map(|(label, value)| InfoRow::Text(label, value))
        .collect()
}

fn source_encoding_details(encoding: &SourceColorEncoding) -> (String, String) {
    match encoding {
        SourceColorEncoding::Enumerated {
            color_space,
            white_point,
            primaries,
            transfer_function,
        } => {
            let primaries = primaries
                .as_ref()
                .map_or_else(String::new, |primaries| format!(", {primaries} primaries"));
            (
                format!("{color_space}{primaries}, {white_point} white"),
                transfer_function.clone(),
            )
        }
        SourceColorEncoding::Icc {
            color_space,
            description,
            profile_bytes,
        } => {
            let name = description
                .as_ref()
                .map_or_else(String::new, |name| format!("{name}, "));
            (
                format!("{name}ICC profile ({color_space}, {profile_bytes} bytes)"),
                "ICC-defined".to_owned(),
            )
        }
    }
}

/// Names the transfer function as such, because several share their name
/// with a set of primaries in the color space row. An applied gain map is
/// listed because it, not the transfer function, decides whether the image
/// is HDR. From an SDR base that depends on the reconstructed peak, so a dark
/// image can read "SDR (… + gain map)", like the SDR image of an HDR base.
fn source_range_summary(hdr: bool, transfer_function: &str, gain_map_applied: bool) -> String {
    let range = if hdr { "HDR" } else { "SDR" };
    let gain_map = if gain_map_applied { " + gain map" } else { "" };
    format!("{range} ({transfer_function} transfer{gain_map})")
}

fn gain_map_summary(status: GainMapStatus) -> String {
    match status {
        GainMapStatus::Applied {
            base,
            headroom_stops,
        } if headroom_stops > 0.0 => {
            format!("Applied (from {base} base, {headroom_stops:.1} stops headroom)")
        }
        // The SDR image reconstructed from an HDR base has no headroom to report.
        GainMapStatus::Applied { base, .. } => format!("Applied (from {base} base)"),
        GainMapStatus::Available { base } => format!("Available (showing {base} base)"),
        GainMapStatus::NotApplied(reason) => format!("Not applied ({reason})"),
    }
}

fn decode_summary(decode_timing: DecodeTiming, decoded_bytes: usize) -> String {
    let timing = match decode_timing {
        DecodeTiming::Measured(duration) => {
            format!("{:.1} ms", milliseconds(duration))
        }
        DecodeTiming::CacheHit(duration) => {
            format!("{:.1} ms (cached)", milliseconds(duration))
        }
    };
    format!(
        "{timing}, {} MiB",
        format_mib(u64_from_usize(decoded_bytes)),
    )
}

/// The file name with its size on disk, such as "example.jxl (1.2 MiB)".
/// Files below 1 MiB are given in KiB, and files of 1 GiB or more in GiB.
fn file_summary(file_name: &str, bytes: u64) -> String {
    let size = if bytes < 1024 {
        format!("{bytes} bytes")
    } else if bytes < BYTES_PER_MIB {
        // Rounded to whole KiB.
        format!("{} KiB", (bytes + 512) / 1024)
    } else if bytes < BYTES_PER_GIB {
        format!("{} MiB", format_mib(bytes))
    } else {
        let gib = format!("{:.1}", bytes_to_mib(bytes) / 1024.0);
        format!("{} GiB", gib.strip_suffix(".0").unwrap_or(&gib))
    };
    format!("{file_name} ({size})")
}

fn dimensions_summary(width: u32, height: u32) -> String {
    let megapixels = f64::from(width) * f64::from(height) / 1_000_000.0;
    format!("{width} x {height} ({megapixels:.1} MP)")
}

/// Leaves out zero exposure bias, automatic white balance and an unfired flash,
/// to keep the sidebar short.
fn capture_metadata_rows(exif: Option<&ExifMetadata>) -> Vec<(String, String)> {
    let Some(exif) = exif else {
        return Vec::new();
    };

    let mut rows = Vec::new();
    let mut row = |label: &str, value: Option<String>| {
        if let Some(value) = value {
            rows.push((label.to_owned(), value));
        }
    };
    row(
        "Camera",
        combined_exif_name(exif.camera_make.as_deref(), exif.camera_model.as_deref()),
    );
    row(
        "Lens",
        combined_exif_name(exif.lens_make.as_deref(), exif.lens_model.as_deref()),
    );
    row("Focal length", focal_length_summary(exif));
    row("Exposure", exposure_summary(exif));
    row(
        "Captured",
        exif.captured_at.as_deref().map(|captured_at| {
            format_exif_datetime(captured_at, exif.captured_at_offset.as_deref())
        }),
    );
    row(
        "Exposure bias",
        exif.exposure_bias_ev
            // Smaller values would show as zero.
            .filter(|bias| bias.abs() >= 0.05)
            .map(|bias| format!("{bias:+.1} EV")),
    );
    row(
        "Program",
        exif.exposure_program
            .and_then(exposure_program_name)
            .map(str::to_owned),
    );
    row(
        "Metering",
        exif.metering_mode
            .and_then(metering_mode_name)
            .map(str::to_owned),
    );
    row(
        "White balance",
        (exif.white_balance == Some(1)).then(|| "Manual".to_owned()),
    );
    row(
        "Flash",
        exif.flash
            .filter(|flash| flash & 1 != 0)
            .map(|_| "Fired".to_owned()),
    );
    // Partly parsed EXIF keeps the fields that could be read, so the error
    // follows them instead of replacing them.
    row(
        "Status",
        exif.parse_error
            .as_ref()
            .map(|error| format!("Failed to parse embedded EXIF ({error})")),
    );
    rows
}

/// The focal length with its full-frame equivalent, unless they differ by less
/// than 1 mm. Cameras round the equivalent to whole millimeters, up or down.
fn focal_length_summary(exif: &ExifMetadata) -> Option<String> {
    let focal_length = exif.focal_length_mm.filter(|value| *value > 0.0)?;
    let equivalent = exif
        .focal_length_35mm_equivalent
        .filter(|value| *value > 0 && (f64::from(*value) - focal_length).abs() >= 1.0)
        .map_or_else(String::new, |value| format!(" ({value} mm full frame)"));
    Some(format!("{} mm{equivalent}", format_decimal(focal_length)))
}

/// The shutter speed, aperture and ISO, as far as they are known.
fn exposure_summary(exif: &ExifMetadata) -> Option<String> {
    let positive = |value: &f64| *value > 0.0;
    let parts = [
        exif.exposure_time_seconds
            .filter(positive)
            .map(format_exposure_time),
        exif.aperture_f_number
            .filter(positive)
            .map(|f_number| format!("f/{}", format_decimal(f_number))),
        exif.iso_speed
            .filter(|iso| *iso > 0)
            .map(|iso| format!("ISO {iso}")),
    ];
    let summary = parts.into_iter().flatten().collect::<Vec<_>>().join(", ");
    (!summary.is_empty()).then_some(summary)
}

fn exposure_program_name(program: u32) -> Option<&'static str> {
    Some(match program {
        1 => "Manual",
        2 => "Auto",
        3 => "Aperture priority",
        4 => "Shutter priority",
        5 => "Creative",
        6 => "Action",
        7 => "Portrait",
        8 => "Landscape",
        _ => return None,
    })
}

fn metering_mode_name(mode: u32) -> Option<&'static str> {
    Some(match mode {
        1 => "Average",
        2 => "Center-weighted average",
        3 => "Spot",
        4 => "Multi-spot",
        5 => "Multi-segment",
        6 => "Partial",
        _ => return None,
    })
}

fn location_metadata_rows(exif: Option<&ExifMetadata>) -> Vec<(String, String)> {
    let Some(location) = exif.and_then(|exif| exif.location) else {
        return Vec::new();
    };
    let latitude_reference = if location.latitude < 0.0 { "S" } else { "N" };
    let longitude_reference = if location.longitude < 0.0 { "W" } else { "E" };
    let mut rows = vec![(
        "Coordinates".to_owned(),
        format!(
            "{:.5}° {latitude_reference}, {:.5}° {longitude_reference}",
            location.latitude.abs(),
            location.longitude.abs()
        ),
    )];
    if let Some(altitude) = location.altitude_meters {
        // Adding zero turns a rounded -0 into 0.
        rows.push((
            "Altitude".to_owned(),
            format!("{:.0} m", altitude.round() + 0.0),
        ));
    }
    if let Some(direction) = location.direction {
        rows.push(("Direction".to_owned(), format_direction(direction)));
    }
    rows
}

#[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss)] // 0 to 360 degrees.
fn format_direction(direction: Direction) -> String {
    const COMPASS: [&str; 8] = ["N", "NE", "E", "SE", "S", "SW", "W", "NW"];
    let point = COMPASS[(direction.degrees / 45.0).round() as usize % COMPASS.len()];
    // True north is the usual reference.
    let reference = if direction.magnetic {
        " (magnetic)"
    } else {
        ""
    };
    format!(
        "{:.0}° {point}{reference}",
        direction.degrees.round() % 360.0
    )
}

fn attribution_metadata_rows(
    exif: Option<&ExifMetadata>,
    xmp: Option<&XmpMetadata>,
) -> Vec<(String, String)> {
    let mut rows = Vec::new();
    if let Some(rating) = xmp_rating_row(xmp) {
        rows.push(rating);
    }
    if let Some(exif) = exif {
        if let Some(artist) = &exif.artist {
            rows.push(("Artist".to_owned(), artist.clone()));
        }
        if let Some(copyright) = &exif.copyright {
            rows.push(("Copyright".to_owned(), copyright.clone()));
        }
        if let Some(software) = &exif.software {
            rows.push(("Software".to_owned(), software.clone()));
        }
    }
    rows
}

/// The date and time with its UTC offset, if that is valid.
fn format_exif_datetime(value: &str, offset: Option<&str>) -> String {
    let Ok(date) = exif::DateTime::from_ascii(value.as_bytes()) else {
        return value.to_owned();
    };
    let offset = offset.filter(|offset| {
        matches!(
            offset.as_bytes(),
            [
                b'+' | b'-',
                b'0'..=b'1',
                b'0'..=b'9',
                b':',
                b'0'..=b'5',
                b'0'..=b'9'
            ]
        )
    });
    offset.map_or_else(|| date.to_string(), |offset| format!("{date} {offset}"))
}

fn xmp_rating_row(xmp: Option<&XmpMetadata>) -> Option<(String, String)> {
    let rating = xmp?.rating?;
    let value = if rating < 0.0 {
        "Rejected".to_owned()
    } else if rating.abs() < f64::EPSILON {
        "Unrated".to_owned()
    } else {
        let unit = if (rating - 1.0).abs() < f64::EPSILON {
            "Star"
        } else {
            "Stars"
        };
        format!("{} {unit}", format_decimal(rating))
    };
    Some(("Rating".to_owned(), value))
}

/// The make and model. The make is left out if the model starts with its
/// first word, as in "NIKON CORPORATION" and "NIKON D850".
fn combined_exif_name(make: Option<&str>, model: Option<&str>) -> Option<String> {
    match (make, model) {
        (Some(make), Some(model)) => {
            let brand = make.split_once(' ').map_or(make, |(brand, _)| brand);
            let repeated = model
                .get(..brand.len())
                .is_some_and(|start| start.eq_ignore_ascii_case(brand));
            Some(if repeated {
                model.to_owned()
            } else {
                format!("{make} {model}")
            })
        }
        (Some(value), None) | (None, Some(value)) => Some(value.to_owned()),
        (None, None) => None,
    }
}

fn format_exposure_time(seconds: f64) -> String {
    if seconds < 1.0 {
        let reciprocal = 1.0 / seconds;
        let rounded = reciprocal.round();
        // Short exposures always read as a fraction. Two decimals would show
        // 32/10000 s as "0 s".
        if seconds <= 0.25 || (reciprocal - rounded).abs() < 0.05 {
            return format!("1/{rounded:.0} s");
        }
    }
    format!("{} s", format_decimal(seconds))
}

fn format_decimal(value: f64) -> String {
    let formatted = format!("{value:.2}");
    formatted
        .trim_end_matches('0')
        .trim_end_matches('.')
        .to_owned()
}

#[cfg(test)]
mod tests {
    use xl_view::decode::{DecodeLimits, decode_file};
    use xl_view::metadata::Location;
    use xl_view::units::mib_to_bytes;

    use super::*;
    use crate::test_utils::fixture_path;

    #[test]
    fn source_encoding_details_are_concise() {
        let sdr = SourceColorEncoding::Enumerated {
            color_space: "RGB".to_owned(),
            white_point: "D65".to_owned(),
            primaries: Some("sRGB".to_owned()),
            transfer_function: "sRGB".to_owned(),
        };
        assert_eq!(
            source_encoding_details(&sdr),
            (
                "RGB, sRGB primaries, D65 white".to_owned(),
                "sRGB".to_owned()
            )
        );
        let gray = SourceColorEncoding::Enumerated {
            color_space: "Grayscale".to_owned(),
            white_point: "D50".to_owned(),
            primaries: None,
            transfer_function: "PQ".to_owned(),
        };
        assert_eq!(
            source_encoding_details(&gray).0,
            "Grayscale, D50 white".to_owned()
        );
        let icc = |description: Option<&str>| SourceColorEncoding::Icc {
            color_space: "RGB".to_owned(),
            description: description.map(str::to_owned),
            profile_bytes: 940,
        };
        assert_eq!(
            source_encoding_details(&icc(Some("ProPhoto RGB"))),
            (
                "ProPhoto RGB, ICC profile (RGB, 940 bytes)".to_owned(),
                "ICC-defined".to_owned()
            )
        );
        assert_eq!(
            source_encoding_details(&icc(None)).0,
            "ICC profile (RGB, 940 bytes)"
        );
        assert_eq!(
            source_range_summary(false, "sRGB", false),
            "SDR (sRGB transfer)"
        );
        assert_eq!(
            source_range_summary(true, "HLG", false),
            "HDR (HLG transfer)"
        );
        assert_eq!(source_range_summary(true, "PQ", false), "HDR (PQ transfer)");
        assert_eq!(
            source_range_summary(true, "BT.709", true),
            "HDR (BT.709 transfer + gain map)"
        );
    }

    #[test]
    fn decode_summary_combines_time_and_memory() {
        assert_eq!(
            decode_summary(
                DecodeTiming::Measured(Duration::from_millis(611)),
                usize::try_from(mib_to_bytes(16)).unwrap(),
            ),
            "611.0 ms, 16 MiB"
        );
        assert_eq!(
            decode_summary(DecodeTiming::CacheHit(Duration::from_millis(611)), 0),
            "611.0 ms (cached), 0 MiB"
        );
    }

    #[test]
    fn file_summary_adds_the_size_in_a_fitting_unit() {
        assert_eq!(file_summary("a.jxl", 35), "a.jxl (35 bytes)");
        assert_eq!(file_summary("a.jxl", 1024), "a.jxl (1 KiB)");
        assert_eq!(file_summary("a.jxl", 340 * 1024 + 600), "a.jxl (341 KiB)");
        assert_eq!(
            file_summary("example.jxl", BYTES_PER_MIB * 6 / 5),
            "example.jxl (1.2 MiB)"
        );
        assert_eq!(file_summary("a.jxl", BYTES_PER_MIB * 3), "a.jxl (3 MiB)");
        assert_eq!(
            file_summary("a.jxl", BYTES_PER_GIB * 5 / 2),
            "a.jxl (2.5 GiB)"
        );
    }

    #[test]
    fn dimensions_summary_includes_decimal_megapixels() {
        assert_eq!(dimensions_summary(4000, 3000), "4000 x 3000 (12.0 MP)");
        assert_eq!(dimensions_summary(1024, 1024), "1024 x 1024 (1.0 MP)");
    }

    #[test]
    fn embedded_metadata_is_grouped_and_missing_fields_are_omitted() {
        let text = |text: &str| Some(text.to_owned());
        let rows = |rows: &[(&str, &str)]| {
            rows.iter()
                .map(|(label, value)| ((*label).to_owned(), (*value).to_owned()))
                .collect::<Vec<_>>()
        };
        let exif = ExifMetadata {
            aperture_f_number: Some(2.8),
            artist: text("Ada Example"),
            camera_make: text("ACME"),
            camera_model: text("ACME Photon 1"),
            captured_at: text("2026:07:13 12:34:56"),
            captured_at_offset: text("+02:00"),
            copyright: text("CC0 fixture"),
            exposure_bias_ev: Some(-1.0 / 3.0),
            exposure_program: Some(3),
            exposure_time_seconds: Some(1.0 / 125.0),
            flash: Some(0b1_1001),
            focal_length_35mm_equivalent: Some(75),
            focal_length_mm: Some(50.0),
            iso_speed: Some(200),
            lens_model: text("Prime 50"),
            metering_mode: Some(5),
            software: text("Fixture Maker 1.0"),
            white_balance: Some(1),
            ..ExifMetadata::default()
        };
        assert_eq!(
            capture_metadata_rows(Some(&exif)),
            rows(&[
                ("Camera", "ACME Photon 1"),
                ("Lens", "Prime 50"),
                ("Focal length", "50 mm (75 mm full frame)"),
                ("Exposure", "1/125 s, f/2.8, ISO 200"),
                ("Captured", "2026-07-13 12:34:56 +02:00"),
                ("Exposure bias", "-0.3 EV"),
                ("Program", "Aperture priority"),
                ("Metering", "Multi-segment"),
                ("White balance", "Manual"),
                ("Flash", "Fired"),
            ])
        );
        assert_eq!(
            attribution_metadata_rows(Some(&exif), None),
            rows(&[
                ("Artist", "Ada Example"),
                ("Copyright", "CC0 fixture"),
                ("Software", "Fixture Maker 1.0"),
            ])
        );

        // A lens without aperture and focal length, on a camera at its defaults.
        let defaults = ExifMetadata {
            aperture_f_number: Some(0.0),
            exposure_bias_ev: Some(0.0),
            exposure_program: Some(0),
            exposure_time_seconds: Some(1.0 / 125.0),
            flash: Some(0b1_0000),
            focal_length_35mm_equivalent: Some(0),
            focal_length_mm: Some(0.0),
            iso_speed: Some(200),
            metering_mode: Some(0),
            white_balance: Some(0),
            ..ExifMetadata::default()
        };
        assert_eq!(
            capture_metadata_rows(Some(&defaults)),
            rows(&[("Exposure", "1/125 s, ISO 200")])
        );
        for exif in [None, Some(&ExifMetadata::default())] {
            assert_eq!(capture_metadata_rows(exif), []);
            assert_eq!(location_metadata_rows(exif), []);
            assert_eq!(attribution_metadata_rows(exif, None), []);
        }
    }

    #[test]
    fn exif_values_are_formatted_for_reading() {
        assert_eq!(format_exif_datetime("not a date", None), "not a date");
        for invalid in ["+2", "+99:99"] {
            assert_eq!(
                format_exif_datetime("2026:07:13 12:34:56", Some(invalid)),
                "2026-07-13 12:34:56"
            );
        }
        assert_eq!(format_exposure_time(32.0 / 10_000.0), "1/313 s");
        assert_eq!(format_exposure_time(0.22), "1/5 s");

        let focal_length = |focal_length_mm, equivalent| {
            focal_length_summary(&ExifMetadata {
                focal_length_35mm_equivalent: Some(equivalent),
                focal_length_mm: Some(focal_length_mm),
                ..ExifMetadata::default()
            })
            .unwrap()
        };
        assert_eq!(focal_length(67.6, 67), "67.6 mm");
        assert_eq!(focal_length(6.81, 24), "6.81 mm (24 mm full frame)");

        for (make, model, name) in [
            ("NIKON CORPORATION", "NIKON D850", "NIKON D850"),
            ("FUJIFILM", "Fujifilm X-T5", "Fujifilm X-T5"),
            ("SONY", "ILCE-7RM5", "SONY ILCE-7RM5"),
            // A model shorter than the make, and one cut within a character.
            ("SONY", "A1", "SONY A1"),
            ("ab", "aé", "ab aé"),
        ] {
            assert_eq!(
                combined_exif_name(Some(make), Some(model)).as_deref(),
                Some(name)
            );
        }
    }

    #[test]
    fn location_rows_name_the_hemispheres_and_the_compass_point() {
        let rows = |latitude, longitude, altitude_meters, direction| {
            let exif = ExifMetadata {
                location: Some(Location {
                    altitude_meters,
                    direction,
                    latitude,
                    longitude,
                }),
                ..ExifMetadata::default()
            };
            location_metadata_rows(Some(&exif))
                .into_iter()
                .map(|(label, value)| format!("{label}: {value}"))
                .collect::<Vec<_>>()
        };
        let direction = |degrees, magnetic| Some(Direction { degrees, magnetic });
        assert_eq!(
            rows(46.519_65, 6.632_27, Some(495.4), direction(135.0, false)),
            [
                "Coordinates: 46.51965° N, 6.63227° E",
                "Altitude: 495 m",
                "Direction: 135° SE",
            ]
        );
        assert_eq!(
            rows(-42.4917, -63.5, Some(-40.0), direction(359.9, true)),
            [
                "Coordinates: 42.49170° S, 63.50000° W",
                "Altitude: -40 m",
                "Direction: 0° N (magnetic)",
            ]
        );
        assert_eq!(
            rows(0.0, 0.0, Some(-0.3), None),
            ["Coordinates: 0.00000° N, 0.00000° E", "Altitude: 0 m"]
        );
    }

    #[test]
    fn partly_parsed_exif_keeps_its_fields_and_reports_the_error() {
        let status = |error: &str| {
            (
                "Status".to_owned(),
                format!("Failed to parse embedded EXIF ({error})"),
            )
        };
        let partial = ExifMetadata {
            artist: Some("Ada Example".to_owned()),
            camera_make: Some("ACME".to_owned()),
            parse_error: Some("partially parsed EXIF: Truncated field value".to_owned()),
            ..ExifMetadata::default()
        };
        assert_eq!(
            capture_metadata_rows(Some(&partial)),
            [
                ("Camera".to_owned(), "ACME".to_owned()),
                status("partially parsed EXIF: Truncated field value"),
            ]
        );
        assert_eq!(
            attribution_metadata_rows(Some(&partial), None),
            [("Artist".to_owned(), "Ada Example".to_owned())]
        );

        let unreadable = ExifMetadata {
            parse_error: Some("Invalid format".to_owned()),
            ..ExifMetadata::default()
        };
        assert_eq!(
            capture_metadata_rows(Some(&unreadable)),
            [status("Invalid format")]
        );
        assert_eq!(attribution_metadata_rows(Some(&unreadable), None), []);
    }

    #[test]
    fn xmp_rating_is_the_first_attribution_row() {
        let xmp = XmpMetadata {
            parse_error: None,
            rating: Some(4.5),
        };
        assert_eq!(
            attribution_metadata_rows(None, Some(&xmp)).first(),
            Some(&("Rating".to_owned(), "4.5 Stars".to_owned()))
        );

        let one_star = XmpMetadata {
            parse_error: None,
            rating: Some(1.0),
        };
        assert_eq!(
            xmp_rating_row(Some(&one_star)),
            Some(("Rating".to_owned(), "1 Star".to_owned()))
        );

        let rejected = XmpMetadata {
            parse_error: None,
            rating: Some(-1.0),
        };
        assert_eq!(
            xmp_rating_row(Some(&rejected)),
            Some(("Rating".to_owned(), "Rejected".to_owned()))
        );

        for zero in [0.0, -0.0] {
            let unrated = XmpMetadata {
                parse_error: None,
                rating: Some(zero),
            };
            assert_eq!(
                xmp_rating_row(Some(&unrated)),
                Some(("Rating".to_owned(), "Unrated".to_owned()))
            );
        }
    }

    #[test]
    fn decoded_source_rows_use_the_renderers_peak_with_linear_unit_or_hdr_target() {
        for (name, range, peak, hdr) in [
            (
                "jxl/pattern-scrgb.jxl",
                "HDR (Linear transfer)",
                "1000 nits (unit 80 nits)",
                true,
            ),
            (
                "jxl/linear-bt2020.jxl",
                "SDR (Linear transfer)",
                "203 nits (unit 203 nits, assumed)",
                false,
            ),
            (
                "jxl/linear-highlights.jxl",
                "HDR (Linear transfer)",
                "812 nits (unit 203 nits, assumed)",
                true,
            ),
            // Tone mapping still uses the measured overshoot, without an HDR claim.
            (
                "jxl/linear-stripes-xyb.jxl",
                "SDR (Linear transfer)",
                "204 nits (unit 203 nits, assumed)",
                false,
            ),
            (
                "jxl/pattern-srgb.jxl",
                "SDR (sRGB transfer)",
                "203 nits",
                false,
            ),
            (
                "jxl/pattern-hlg.jxl",
                "HDR (HLG transfer)",
                "1000 nits (target 1000 nits)",
                true,
            ),
            // PQ and HLG content can exceed or stay far below the target that
            // supports their HDR claim.
            (
                "jxl/hdr-p3-pq.jxl",
                "HDR (PQ transfer)",
                "1531 nits (target 1000 nits)",
                true,
            ),
            (
                "jxl/hdr-srgb-hlg.jxl",
                "HDR (HLG transfer)",
                "211 nits (target 1000 nits)",
                true,
            ),
        ] {
            let path = fixture_path(name);
            let image = decode_file(&path, DecodeLimits::from_memory_ceiling_mib(64)).unwrap();
            let summary = LoadedImageSummary::from_decoded(
                &path,
                0,
                &image,
                DecodeTiming::Measured(Duration::ZERO),
            );
            let rows = &summary.sections[1].rows;
            assert_eq!(rows[0], InfoRow::Text("Range".to_owned(), range.to_owned()));
            assert_eq!(source_peak_summary(&image), peak);
            // The histogram marks the target that the peak row names.
            assert_eq!(histogram_target(&image).is_some(), peak.contains("target"));
            // The title warning and range row share this same flag.
            assert_eq!(summary.hdr_source, hdr, "{name}");
        }
    }

    #[test]
    fn gain_map_row_reports_what_was_done_with_the_gain_map() {
        use xl_view::decode::{GainMapSkipReason, Rendition, decode_memory_with_rendition};

        let applied = |base, headroom_stops| GainMapStatus::Applied {
            base,
            headroom_stops,
        };
        for (status, expected) in [
            (
                applied(Rendition::Sdr, 2.299_987_8),
                "Applied (from SDR base, 2.3 stops headroom)",
            ),
            (
                applied(Rendition::Hdr, 1.0),
                "Applied (from HDR base, 1.0 stops headroom)",
            ),
            // The SDR image reconstructed from an HDR base has no headroom.
            (applied(Rendition::Hdr, 0.0), "Applied (from HDR base)"),
            (
                GainMapStatus::Available {
                    base: Rendition::Hdr,
                },
                "Available (showing HDR base)",
            ),
        ] {
            assert_eq!(gain_map_summary(status), expected);
        }
        for (reason, expected) in [
            (
                GainMapSkipReason::NoHeadroom,
                "Not applied (equal headrooms)",
            ),
            (GainMapSkipReason::TooLarge, "Not applied (over budget)"),
            (GainMapSkipReason::Malformed, "Not applied (invalid data)"),
            (GainMapSkipReason::Unsupported, "Not applied (unsupported)"),
            (
                GainMapSkipReason::UnsupportedProfile,
                "Not applied (unsupported profile)",
            ),
            (
                GainMapSkipReason::OutOfMemory,
                "Not applied (out of memory)",
            ),
        ] {
            assert_eq!(
                gain_map_summary(GainMapStatus::NotApplied(reason)),
                expected
            );
        }

        let source_rows = |path: &Path, rendition, intensity_target| {
            let image = decode_memory_with_rendition(
                &std::fs::read(path).unwrap(),
                DecodeLimits::from_memory_ceiling_mib(256),
                rendition,
            )
            .unwrap();
            let summary = LoadedImageSummary::from_decoded(
                path,
                0,
                &image,
                DecodeTiming::Measured(Duration::ZERO),
            );
            // Only the reconstructed HDR rendition may raise the title warning.
            assert_eq!(summary.hdr_source, rendition == Rendition::Hdr);
            let rows = summary
                .sections
                .into_iter()
                .find(|section| section.kind == InfoSectionKind::Source)
                .unwrap()
                .rows;
            let histogram = InfoRow::Histogram {
                bins: image.histogram,
                intensity_target,
            };
            (rows, histogram)
        };
        let row = |label: &str, value: &str| InfoRow::Text(label.to_owned(), value.to_owned());
        let path = fixture_path("jxl/pattern-gain-map.jxl");
        // The reconstructed image names the base image's transfer and the gain
        // map, and reports its measured peak without an intensity target. The
        // histogram of the decoded rendition follows the peak and marks the
        // headroom, 2.3 stops above reference white.
        let headroom = f64::from(HDR_REFERENCE_WHITE_NITS) * f64::from(2.3_f32).exp2();
        let (rows, histogram) =
            source_rows(&path, Rendition::Hdr, SourceIntensityTarget::new(headroom));
        assert_eq!(
            rows,
            [
                row("Range", "HDR (BT.709 transfer + gain map)"),
                row("Color space", "RGB, BT.2020 primaries, D65 white"),
                row("Gain map", "Applied (from SDR base, 2.3 stops headroom)"),
                row("Source peak", "1007 nits"),
                histogram,
            ]
        );
        let (rows, histogram) = source_rows(&path, Rendition::Sdr, None);
        assert_eq!(
            rows,
            [
                row("Range", "SDR (BT.709 transfer)"),
                row("Color space", "RGB, BT.2020 primaries, D65 white"),
                row("Gain map", "Available (showing SDR base)"),
                row("Source peak", "203 nits"),
                histogram,
            ]
        );
        // Files without a gain map have no such row.
        let (rows, _) = source_rows(&fixture_path("jxl/pattern-srgb.jxl"), Rendition::Sdr, None);
        assert_eq!(rows.len(), 4);
    }
}
