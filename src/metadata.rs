//! Normalized source metadata which is independent of the image decoder.

use std::fmt::Write as _;

use exif::{Error as ExifError, In, Tag, Value};
use quick_xml::NsReader;
use quick_xml::escape::unescape;
use quick_xml::events::Event;
use quick_xml::name::{LocalName, Namespace, ResolveResult};

use crate::units::mib_to_usize_bytes;

const MAX_TEXT_CHARACTERS: usize = 256;
/// Largest EXIF or XMP payload parsed. XMP can embed images, such as the
/// depth map and original of a portrait photo, but only its rating is read.
pub(crate) const MAX_METADATA_BYTES: usize = mib_to_usize_bytes(16);
const XMP_BASIC_NAMESPACE: &str = "http://ns.adobe.com/xap/1.0/";

/// EXIF fields of an image, or the matching attributes of an EXR file.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ExifMetadata {
    pub aperture_f_number: Option<f64>,
    pub artist: Option<String>,
    pub camera_make: Option<String>,
    pub camera_model: Option<String>,
    pub captured_at: Option<String>,
    /// The UTC offset of `captured_at`, such as "+02:00".
    pub captured_at_offset: Option<String>,
    pub copyright: Option<String>,
    pub exposure_bias_ev: Option<f64>,
    pub exposure_program: Option<u32>,
    pub exposure_time_seconds: Option<f64>,
    /// Bit flags. The lowest bit is set if the flash fired.
    pub flash: Option<u32>,
    pub focal_length_35mm_equivalent: Option<u32>,
    pub focal_length_mm: Option<f64>,
    pub iso_speed: Option<u32>,
    pub lens_make: Option<String>,
    pub lens_model: Option<String>,
    pub location: Option<Location>,
    pub metering_mode: Option<u32>,
    /// The EXIF orientation, 1 to 8. Only codecs without an orientation of
    /// their own apply it.
    pub orientation: Option<u32>,
    pub parse_error: Option<String>,
    pub software: Option<String>,
    pub white_balance: Option<u32>,
}

/// Where a photo was taken.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Location {
    /// Negative below the reference height, which is usually sea level.
    pub altitude_meters: Option<f64>,
    pub direction: Option<Direction>,
    /// Degrees, negative in the south.
    pub latitude: f64,
    /// Degrees, negative in the west.
    pub longitude: f64,
}

impl Location {
    /// `None` if a coordinate is out of range or not a number.
    pub(crate) fn new(
        latitude: f64,
        longitude: f64,
        altitude_meters: Option<f64>,
        direction: Option<Direction>,
    ) -> Option<Self> {
        let valid = (-90.0..=90.0).contains(&latitude) && (-180.0..=180.0).contains(&longitude);
        valid.then_some(Self {
            altitude_meters,
            direction,
            latitude,
            longitude,
        })
    }
}

/// Where the camera pointed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Direction {
    /// Clockwise from north, 0 to 360.
    pub degrees: f64,
    /// Relative to magnetic north instead of true north.
    pub magnetic: bool,
}

/// XMP fields used by the application.
///
/// The presence of this value records that the file had an XMP packet even
/// when it contained no supported properties or could not be parsed.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct XmpMetadata {
    pub parse_error: Option<String>,
    pub rating: Option<f64>,
}

/// Parses common TIFF/EXIF fields without retaining the source payload.
///
/// Invalid EXIF is returned with `parse_error` set instead of failing image
/// decoding. Valid fields from partially malformed EXIF are retained alongside
/// a description of the ignored errors.
#[must_use]
pub fn parse_exif(raw_payload: &[u8], tiff_header_offset: u32) -> ExifMetadata {
    let mut metadata = ExifMetadata::default();
    if raw_payload.len() > MAX_METADATA_BYTES {
        metadata.parse_error = Some(format!(
            "EXIF payload is {} bytes. The limit is {MAX_METADATA_BYTES} bytes",
            raw_payload.len()
        ));
        return metadata;
    }
    if let Err(error) = parse_exif_fields(&mut metadata, raw_payload, tiff_header_offset) {
        metadata.parse_error = Some(error);
    }
    metadata
}

fn parse_exif_fields(
    metadata: &mut ExifMetadata,
    raw_payload: &[u8],
    tiff_header_offset: u32,
) -> Result<(), String> {
    let header_offset = usize::try_from(tiff_header_offset)
        .map_err(|_| "TIFF header offset is too large".to_owned())?;
    let tiff = raw_payload
        .get(header_offset..)
        .ok_or_else(|| "TIFF header offset is outside the EXIF payload".to_owned())?;

    let mut reader = exif::Reader::new();
    reader.continue_on_error(true);
    let exif = match reader.read_raw(tiff.to_vec()) {
        Ok(exif) => exif,
        Err(ExifError::PartialResult(partial)) => {
            let (exif, errors) = partial.into_inner();
            metadata.parse_error = Some(format_partial_errors(&errors));
            exif
        }
        Err(error) => return Err(error.to_string()),
    };

    read_exif_fields(metadata, |tag| {
        let field = exif.get_field(tag, In::PRIMARY)?;
        Some(field.value.clone())
    });
    Ok(())
}

/// Fills `metadata` from the values that `field` finds. A TIFF file is itself
/// the container of its EXIF tags, so its codec looks them up one by one.
pub(crate) fn read_exif_fields(
    metadata: &mut ExifMetadata,
    mut field: impl FnMut(Tag) -> Option<Value>,
) {
    metadata.camera_make = ascii(field(Tag::Make));
    metadata.camera_model = ascii(field(Tag::Model));
    metadata.software = ascii(field(Tag::Software));
    metadata.artist = ascii(field(Tag::Artist));
    metadata.copyright = ascii(field(Tag::Copyright));
    // `DateTimeDigitized` and `DateTime` can be the date of a scan or an edit.
    // A zero year means the date is unknown.
    metadata.captured_at =
        ascii(field(Tag::DateTimeOriginal)).filter(|date| !date.starts_with("0000"));
    metadata.captured_at_offset = ascii(field(Tag::OffsetTimeOriginal));
    metadata.exposure_time_seconds = unsigned_rational(field(Tag::ExposureTime));
    metadata.aperture_f_number = unsigned_rational(field(Tag::FNumber));
    // `PhotographicSensitivity` has 16 bits, and 65535 means "this or higher".
    // The other tags can hold the actual value.
    metadata.iso_speed = [
        Tag::PhotographicSensitivity,
        Tag::RecommendedExposureIndex,
        Tag::StandardOutputSensitivity,
        Tag::ISOSpeed,
    ]
    .into_iter()
    .find_map(|tag| unsigned(field(tag)).filter(|iso| ![0, 65_535].contains(iso)));
    metadata.exposure_bias_ev = signed_rational(field(Tag::ExposureBiasValue));
    metadata.exposure_program = unsigned(field(Tag::ExposureProgram));
    metadata.metering_mode = unsigned(field(Tag::MeteringMode));
    metadata.white_balance = unsigned(field(Tag::WhiteBalance));
    metadata.flash = unsigned(field(Tag::Flash));
    metadata.focal_length_mm = unsigned_rational(field(Tag::FocalLength));
    metadata.focal_length_35mm_equivalent = unsigned(field(Tag::FocalLengthIn35mmFilm));
    metadata.lens_make = ascii(field(Tag::LensMake));
    metadata.lens_model = ascii(field(Tag::LensModel));
    metadata.orientation =
        unsigned(field(Tag::Orientation)).filter(|orientation| (1..=8).contains(orientation));
    metadata.location = read_location(field);
}

fn read_location(mut field: impl FnMut(Tag) -> Option<Value>) -> Option<Location> {
    let latitude = coordinate(
        field(Tag::GPSLatitude),
        field(Tag::GPSLatitudeRef),
        ["N", "S"],
    )?;
    let longitude = coordinate(
        field(Tag::GPSLongitude),
        field(Tag::GPSLongitudeRef),
        ["E", "W"],
    )?;
    // 1 and 3 mean a negative height. EXIF 3.0 added 3.
    let below = matches!(unsigned(field(Tag::GPSAltitudeRef)), Some(1 | 3));
    let altitude = unsigned_rational(field(Tag::GPSAltitude))
        .map(|altitude| if below { -altitude } else { altitude });
    let magnetic = ascii(field(Tag::GPSImgDirectionRef)).as_deref() == Some("M");
    let direction = unsigned_rational(field(Tag::GPSImgDirection))
        .filter(|degrees| (0.0..=360.0).contains(degrees))
        .map(|degrees| Direction { degrees, magnetic });
    Location::new(latitude, longitude, altitude, direction)
}

/// Converts degrees, minutes and seconds to decimal degrees, which are negative
/// in the south and west.
fn coordinate(
    value: Option<Value>,
    reference: Option<Value>,
    [positive, negative]: [&str; 2],
) -> Option<f64> {
    let Value::Rational(values) = value? else {
        return None;
    };
    let [degrees, minutes, seconds] = values.as_slice() else {
        return None;
    };
    // `Location::new` rejects the result of a zero denominator.
    let degrees = degrees.to_f64() + minutes.to_f64() / 60.0 + seconds.to_f64() / 3600.0;
    let reference = ascii(reference)?;
    if reference == positive {
        Some(degrees)
    } else if reference == negative {
        Some(-degrees)
    } else {
        None
    }
}

fn ascii(value: Option<Value>) -> Option<String> {
    let Value::Ascii(values) = value? else {
        return None;
    };
    let mut text = String::new();
    for value in values {
        if !text.is_empty() {
            text.push(' ');
        }
        text.push_str(&String::from_utf8_lossy(&value));
    }
    normalize_text(&text)
}

/// Text from a file, made safe to display: control characters become
/// spaces, whitespace runs collapse, byte order marks are dropped and the
/// result is capped at 256 characters. `None` if it has no letter or digit,
/// like the "----" of an unknown lens or a blank date.
pub(crate) fn normalize_text(text: &str) -> Option<String> {
    let text = text
        .chars()
        .filter(|&character| character != '\u{feff}')
        .map(|character| {
            if character.is_control() {
                ' '
            } else {
                character
            }
        })
        .collect::<String>();
    let normalized = text
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .chars()
        .take(MAX_TEXT_CHARACTERS)
        .collect::<String>();
    normalized
        .contains(char::is_alphanumeric)
        .then_some(normalized)
}

fn unsigned(value: Option<Value>) -> Option<u32> {
    value?.get_uint(0)
}

fn unsigned_rational(value: Option<Value>) -> Option<f64> {
    let Value::Rational(values) = value? else {
        return None;
    };
    let value = values.first()?;
    (value.denom != 0).then(|| value.to_f64())
}

fn signed_rational(value: Option<Value>) -> Option<f64> {
    let Value::SRational(values) = value? else {
        return None;
    };
    let value = values.first()?;
    (value.denom != 0).then(|| value.to_f64())
}

fn format_partial_errors(errors: &[ExifError]) -> String {
    let mut details = errors
        .iter()
        .take(3)
        .map(ToString::to_string)
        .collect::<Vec<_>>()
        .join(", ");
    if errors.len() > 3 {
        write!(details, ", and {} more", errors.len() - 3).unwrap();
    }
    if details.is_empty() {
        "partially parsed EXIF".to_owned()
    } else {
        format!("partially parsed EXIF: {details}")
    }
}

/// Parses supported fields from an XMP packet.
///
/// XMP is treated as untrusted input: DTDs are rejected, and the payload is
/// read as a stream instead of being built into a tree, so time and memory
/// stay proportional to its size. Reading stops at the rating. Invalid XML up
/// to there, or an invalid value, is retained as a diagnostic instead of
/// failing image decoding. A rating written inside CDATA is not supported and
/// counts as an invalid value. No known XMP writer produces one.
#[must_use]
pub fn parse_xmp(raw_payload: &[u8]) -> XmpMetadata {
    match parse_xmp_rating(raw_payload) {
        Ok(rating) => XmpMetadata {
            rating,
            ..XmpMetadata::default()
        },
        Err(error) => XmpMetadata {
            parse_error: Some(error),
            ..XmpMetadata::default()
        },
    }
}

/// A streaming reader for an XMP packet within the size limit.
fn xmp_reader(raw_payload: &[u8]) -> Result<NsReader<&[u8]>, String> {
    if raw_payload.len() > MAX_METADATA_BYTES {
        return Err(format!(
            "XMP payload is {} bytes. The limit is {MAX_METADATA_BYTES} bytes",
            raw_payload.len()
        ));
    }
    let xml = std::str::from_utf8(raw_payload)
        .map_err(|error| format!("XMP is not valid UTF-8: {error}"))?;
    // The reader rejects more than 128 namespace declarations in scope and
    // more than 65,535 nested elements, which keeps every namespace lookup cheap.
    let mut reader = NsReader::from_str(xml);
    // `<a/>` is read like `<a></a>`, so both forms take the same path.
    reader.config_mut().expand_empty_elements = true;
    Ok(reader)
}

fn parse_xmp_rating(raw_payload: &[u8]) -> Result<Option<f64>, String> {
    let mut reader = xmp_reader(raw_payload)?;
    let mut open_elements = 0_u32;
    loop {
        match reader.read_event().map_err(invalid_xml)? {
            Event::DocType(_) => return Err(invalid_xml("a DTD is not allowed")),
            Event::Start(element) => {
                for attribute in element.attributes() {
                    let attribute = attribute.map_err(invalid_xml)?;
                    if is_xmp_rating(reader.resolver().resolve_attribute(attribute.key)) {
                        let value = unescape(&attribute.value).map_err(invalid_xml)?;
                        return parse_rating_value(&value).map(Some);
                    }
                }
                let name = element.name();
                if is_xmp_rating(reader.resolver().resolve_element(name)) {
                    let text = reader.read_text(name).map_err(invalid_xml)?;
                    let value = unescape(&text).map_err(invalid_xml)?;
                    return parse_rating_value(&value).map(Some);
                }
                open_elements += 1;
            }
            Event::End(_) => open_elements = open_elements.saturating_sub(1),
            Event::Eof if open_elements > 0 => {
                return Err(invalid_xml("an element is not closed"));
            }
            Event::Eof => return Ok(None),
            _ => {}
        }
    }
}

/// `Debug` includes the cause, which the `Display` of `quick-xml` errors leaves out.
fn invalid_xml(error: impl std::fmt::Debug) -> String {
    format!("invalid XMP XML: {error:?}")
}

/// Whether a resolved name is `Rating` in the XMP namespace.
fn is_xmp_rating((namespace, name): (ResolveResult, LocalName)) -> bool {
    name.as_ref() == "Rating" && in_namespace(&namespace, XMP_BASIC_NAMESPACE)
}

/// Whether a resolved namespace is `expected`. The reader keeps namespace
/// names as written, so references in them are resolved here.
fn in_namespace(namespace: &ResolveResult, expected: &str) -> bool {
    // Without leading zeros, a character takes at most six bytes as a
    // reference, like `&#x2F;`. Longer names are not resolved: doing that for
    // every name in question would let one huge namespace name slow the
    // whole payload.
    matches!(
        namespace,
        ResolveResult::Bound(Namespace(namespace))
            if namespace.len() <= expected.len() * 6
                && unescape(namespace).is_ok_and(|namespace| namespace == expected)
    )
}

/// The properties in `namespace` of an XMP packet, by local name, in the
/// order they appear. An attribute gives one value. An element gives the text
/// of each of its innermost elements, such as the items of an `rdf:Seq`, or
/// its own text. Values are trimmed. A character or entity reference within
/// a value is not supported and counts as invalid XML.
pub(crate) fn xmp_properties(
    raw_payload: &[u8],
    namespace: &str,
) -> Result<Vec<(String, Vec<String>)>, String> {
    let mut reader = xmp_reader(raw_payload)?;
    let mut properties = Vec::new();
    // The property element being read, with its values and the text of the
    // innermost element so far, and the depth of open elements below it.
    let mut current: Option<(String, Vec<String>, String)> = None;
    let mut depth = 0_u32;
    let mut open_elements = 0_u32;
    loop {
        let event = reader.read_event().map_err(invalid_xml)?;
        if let Some((name, values, text)) = &mut current {
            match event {
                Event::Start(_) => depth += 1,
                Event::Text(content) => text.push_str(&content.xml10_content()),
                Event::GeneralRef(_) => return Err(invalid_xml("a reference in a value")),
                Event::End(_) => {
                    if !text.trim().is_empty() {
                        values.push(text.trim().to_owned());
                    }
                    text.clear();
                    if depth == 0 {
                        properties.push((std::mem::take(name), std::mem::take(values)));
                        current = None;
                        open_elements = open_elements.saturating_sub(1);
                    } else {
                        depth -= 1;
                    }
                }
                Event::Eof => return Err(invalid_xml("an element is not closed")),
                _ => {}
            }
            continue;
        }
        match event {
            Event::DocType(_) => return Err(invalid_xml("a DTD is not allowed")),
            Event::Start(element) => {
                for attribute in element.attributes() {
                    let attribute = attribute.map_err(invalid_xml)?;
                    let (attribute_namespace, name) =
                        reader.resolver().resolve_attribute(attribute.key);
                    if in_namespace(&attribute_namespace, namespace) {
                        let value = unescape(&attribute.value).map_err(invalid_xml)?;
                        let name = name.as_ref().to_owned();
                        properties.push((name, vec![value.trim().to_owned()]));
                    }
                }
                let (element_namespace, name) = reader.resolver().resolve_element(element.name());
                if in_namespace(&element_namespace, namespace) {
                    let name = name.as_ref().to_owned();
                    current = Some((name, Vec::new(), String::new()));
                    depth = 0;
                }
                open_elements += 1;
            }
            Event::End(_) => open_elements = open_elements.saturating_sub(1),
            Event::Eof if open_elements > 0 => {
                return Err(invalid_xml("an element is not closed"));
            }
            Event::Eof => return Ok(properties),
            _ => {}
        }
    }
}

fn parse_rating_value(value: &str) -> Result<f64, String> {
    let value = value.trim();
    if value.is_empty() {
        return Err("XMP rating has no value".to_owned());
    }
    let rating = value
        .parse::<f64>()
        .map_err(|_| "XMP rating is not numeric".to_owned())?;
    if rating.to_bits() == (-1.0_f64).to_bits() || (0.0..=5.0).contains(&rating) {
        Ok(rating)
    } else {
        Err(format!(
            "XMP rating {rating} is outside the supported -1 or 0..=5 range"
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_little_endian_common_fields() {
        let payload = test_payload();
        let exif = parse_exif(&payload, 0);
        assert_eq!(exif.camera_make.as_deref(), Some("ACME"));
        assert_eq!(exif.camera_model.as_deref(), Some("Photon 1"));
        assert_eq!(exif.lens_model.as_deref(), Some("Prime 50"));
        assert_eq!(exif.captured_at.as_deref(), Some("2026:07:13 12:34:56"));
        assert_eq!(exif.iso_speed, Some(200));
        assert_eq!(exif.exposure_time_seconds, Some(1.0 / 125.0));
        assert_eq!(exif.aperture_f_number, Some(2.8));
        assert_eq!(exif.focal_length_mm, Some(50.0));
        assert_eq!(exif.exposure_bias_ev, Some(-1.0 / 3.0));
        assert_eq!(exif.parse_error, None);
    }

    #[test]
    fn honors_tiff_header_offset() {
        let mut payload = b"JXL prefix".to_vec();
        let offset = u32::try_from(payload.len()).unwrap();
        payload.extend_from_slice(&test_payload());
        let exif = parse_exif(&payload, offset);
        assert_eq!(exif.camera_make.as_deref(), Some("ACME"));
        assert_eq!(exif.parse_error, None);
    }

    #[test]
    fn malformed_exif_is_non_fatal() {
        let exif = parse_exif(b"not TIFF", 0);
        assert!(exif.parse_error.is_some());
    }

    #[test]
    fn partly_malformed_exif_keeps_the_fields_that_could_be_read() {
        let mut payload = test_payload();
        // Point the model string, the second entry of the first IFD, past
        // the end of the payload.
        let outside = u32::try_from(payload.len()).unwrap();
        write_entry(&mut payload, 8 + 14, 0x0110, 2, 9, outside);
        let exif = parse_exif(&payload, 0);
        assert_eq!(exif.camera_make.as_deref(), Some("ACME"));
        assert_eq!(exif.camera_model, None);
        assert_eq!(exif.lens_model.as_deref(), Some("Prime 50"));
        assert!(
            exif.parse_error
                .is_some_and(|error| error.starts_with("partially parsed EXIF"))
        );
    }

    #[test]
    fn oversized_exif_is_not_parsed() {
        let payload = vec![0; MAX_METADATA_BYTES + 1];
        let exif = parse_exif(&payload, 0);
        assert!(exif.parse_error.is_some());
    }

    #[test]
    fn parses_big_endian_inline_ascii() {
        let payload = [
            b'M', b'M', 0, 42, 0, 0, 0, 8, 0, 1, 0x01, 0x0f, 0, 2, 0, 0, 0, 4, b'A', b'C', 0, 0, 0,
            0, 0, 0,
        ];
        let exif = parse_exif(&payload, 0);
        assert_eq!(exif.camera_make.as_deref(), Some("AC"));
        assert_eq!(exif.parse_error, None);
    }

    #[test]
    fn location_needs_two_valid_coordinates() {
        let valid = location_fields();
        let location = parse_fields(&valid).location.unwrap();
        assert!((location.latitude - 46.519_65).abs() < 1e-9);
        assert!((location.longitude + 6.632_27).abs() < 1e-9);
        assert_eq!(location.altitude_meters, Some(495.0));
        assert_eq!(
            location.direction,
            Some(Direction {
                degrees: 135.0,
                magnetic: false,
            })
        );

        for (tag, invalid) in [
            (Tag::GPSLatitude, None),
            (Tag::GPSLatitude, Some(rationals(&[(0, 0), (0, 0), (0, 0)]))),
            (Tag::GPSLatitude, Some(rationals(&[(46, 1), (31, 1)]))),
            (
                Tag::GPSLatitude,
                Some(rationals(&[(91, 1), (0, 1), (0, 1)])),
            ),
            (
                Tag::GPSLongitude,
                Some(rationals(&[(181, 1), (0, 1), (0, 1)])),
            ),
            (Tag::GPSLatitudeRef, None),
            (Tag::GPSLongitudeRef, Some(text("N"))),
        ] {
            let mut fields = valid.clone();
            fields.retain(|(other, _)| *other != tag);
            fields.extend(invalid.clone().map(|value| (tag, value)));
            assert_eq!(parse_fields(&fields).location, None, "{tag} {invalid:?}");
        }
    }

    #[test]
    fn location_applies_the_altitude_and_direction_references() {
        let mut fields = location_fields();
        fields.push((Tag::GPSAltitudeRef, Value::Byte(vec![1])));
        fields.push((Tag::GPSImgDirectionRef, text("M")));
        let location = parse_fields(&fields).location.unwrap();
        assert_eq!(location.altitude_meters, Some(-495.0));
        assert!(location.direction.unwrap().magnetic);

        // An invalid altitude or direction does not affect the coordinates.
        fields.retain(|(tag, _)| ![Tag::GPSAltitude, Tag::GPSImgDirection].contains(tag));
        fields.push((Tag::GPSAltitude, rationals(&[(0, 0)])));
        fields.push((Tag::GPSImgDirection, rationals(&[(361, 1)])));
        let location = parse_fields(&fields).location.unwrap();
        assert_eq!(location.altitude_meters, None);
        assert_eq!(location.direction, None);
    }

    #[test]
    fn only_the_original_date_counts_as_the_capture_date() {
        let date = || text("2026:07:13 12:34:56");
        let edited = parse_fields(&[(Tag::DateTime, date()), (Tag::DateTimeDigitized, date())]);
        assert_eq!(edited.captured_at, None);
        for unset in ["    :  :     :  :  ", "0000:00:00 00:00:00"] {
            let unset = parse_fields(&[(Tag::DateTimeOriginal, text(unset))]);
            assert_eq!(unset.captured_at, None);
        }
    }

    #[test]
    fn iso_falls_back_if_the_usual_tag_is_zero_or_saturated() {
        let usual = |iso| (Tag::PhotographicSensitivity, Value::Short(vec![iso]));
        let other = (Tag::RecommendedExposureIndex, Value::Long(vec![102_400]));
        let iso_speed = |fields: &[(Tag, Value)]| parse_fields(fields).iso_speed;
        assert_eq!(iso_speed(&[usual(200), other.clone()]), Some(200));
        assert_eq!(iso_speed(&[usual(65_535), other.clone()]), Some(102_400));
        assert_eq!(iso_speed(&[usual(0), other]), Some(102_400));
        assert_eq!(iso_speed(&[usual(65_535)]), None);
    }

    #[test]
    fn text_without_a_letter_or_digit_is_missing() {
        let metadata = parse_fields(&[(Tag::LensModel, text("----")), (Tag::Artist, text("李"))]);
        assert_eq!(metadata.lens_model, None);
        assert_eq!(metadata.artist.as_deref(), Some("李"));
    }

    #[test]
    fn parses_xmp_rating_attribute_by_namespace_instead_of_prefix() {
        let xmp = parse_xmp(
            br#"<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
                <rdf:Description xmlns:metadata="http://ns.adobe.com/xap/1.0/"
                    metadata:Rating="4"/>
            </rdf:RDF>"#,
        );
        assert_eq!(xmp.rating, Some(4.0));
        assert_eq!(xmp.parse_error, None);
    }

    #[test]
    fn parses_xmp_rating_element_and_fractional_value() {
        let xmp = parse_xmp(
            br#"<rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#"
                    xmlns:xmp="http://ns.adobe.com/xap/1.0/">
                <rdf:Description><xmp:Rating>4.5</xmp:Rating></rdf:Description>
            </rdf:RDF>"#,
        );
        assert_eq!(xmp.rating, Some(4.5));
        assert_eq!(xmp.parse_error, None);
    }

    #[test]
    fn ignores_rating_from_an_unrelated_xml_namespace() {
        let xmp = parse_xmp(
            br#"<other:Rating xmlns:other="https://example.invalid/not-xmp">5</other:Rating>"#,
        );
        assert_eq!(xmp.rating, None);
        assert_eq!(xmp.parse_error, None);
    }

    #[test]
    fn invalid_xmp_is_non_fatal() {
        let malformed = parse_xmp(b"<xmp:Rating>");
        assert_eq!(malformed.rating, None);
        assert!(malformed.parse_error.is_some());

        let dtd = parse_xmp(b"<!DOCTYPE xmp><xmp/>");
        assert_eq!(dtd.rating, None);
        assert!(dtd.parse_error.is_some());

        let out_of_range =
            parse_xmp(br#"<xmp:Rating xmlns:xmp="http://ns.adobe.com/xap/1.0/">6</xmp:Rating>"#);
        assert_eq!(out_of_range.rating, None);
        assert!(out_of_range.parse_error.is_some());

        let oversized_payload = vec![b' '; MAX_METADATA_BYTES + 1];
        let oversized = parse_xmp(&oversized_payload);
        assert_eq!(oversized.rating, None);
        assert!(oversized.parse_error.is_some());
    }

    #[test]
    fn xmp_reading_stops_at_the_rating_and_rejects_an_empty_one() {
        // Nothing after the rating is read, not even malformed XML.
        let early = parse_xmp(
            br#"<a xmlns:xmp="http://ns.adobe.com/xap/1.0/" xmp:Rating="2"><xmp:Rating>5"#,
        );
        assert_eq!(early.rating, Some(2.0));
        assert_eq!(early.parse_error, None);

        for empty in [
            &br#"<xmp:Rating xmlns:xmp="http://ns.adobe.com/xap/1.0/"/>"#[..],
            br#"<xmp:Rating xmlns:xmp="http://ns.adobe.com/xap/1.0/"> </xmp:Rating>"#,
        ] {
            let empty = parse_xmp(empty);
            assert_eq!(empty.rating, None);
            assert_eq!(
                empty.parse_error.as_deref(),
                Some("XMP rating has no value")
            );
        }

        let unclosed = parse_xmp(br#"<xmp:Rating xmlns:xmp="http://ns.adobe.com/xap/1.0/">4"#);
        assert_eq!(unclosed.rating, None);
        assert!(
            unclosed
                .parse_error
                .is_some_and(|error| error.contains("MissingEndTag"))
        );
    }

    #[test]
    fn xmp_rating_and_namespace_may_use_character_references() {
        for xml in [
            r#"<a xmlns:xmp="http://ns.adobe.com/xap/1.0/" xmp:Rating="&#52;"/>"#,
            r#"<a xmlns:xmp="http://ns.adobe.com/xap/1.0/"><xmp:Rating>&#x34;</xmp:Rating></a>"#,
            r#"<a xmlns:xmp="http://ns.adobe.com/xap/1.0&#47;" xmp:Rating="4"/>"#,
            r#"<a><Rating xmlns="http://ns.adobe.com/xap/1.0&#x2F;">4</Rating></a>"#,
        ] {
            let xmp = parse_xmp(xml.as_bytes());
            assert_eq!(xmp.rating, Some(4.0), "{xml}");
            assert_eq!(xmp.parse_error, None, "{xml}");
        }

        // Not supported: the element's content is read as plain text.
        for xml in [
            r#"<a xmlns:xmp="http://ns.adobe.com/xap/1.0/"><xmp:Rating><![CDATA[4]]></xmp:Rating></a>"#,
            r#"<a xmlns:xmp="http://ns.adobe.com/xap/1.0/"><xmp:Rating><b/>4</xmp:Rating></a>"#,
        ] {
            let xmp = parse_xmp(xml.as_bytes());
            assert_eq!(xmp.rating, None, "{xml}");
            assert_eq!(
                xmp.parse_error.as_deref(),
                Some("XMP rating is not numeric"),
                "{xml}"
            );
        }
    }

    #[test]
    fn xmp_properties_read_attributes_elements_and_sequences_of_one_namespace() {
        let xmp = br#"<x:xmpmeta xmlns:x="adobe:ns:meta/">
            <rdf:RDF xmlns:rdf="http://www.w3.org/1999/02/22-rdf-syntax-ns#">
            <rdf:Description xmlns:g="urn:example:" xmlns:o="urn:other:" g:Scalar=" 1.5 " o:Scalar="2">
            <g:Element>text</g:Element>
            <g:List><rdf:Seq><rdf:li>1</rdf:li><rdf:li> 2 </rdf:li><rdf:li>3</rdf:li></rdf:Seq></g:List>
            <o:List><rdf:Seq><rdf:li>4</rdf:li></rdf:Seq></o:List>
            </rdf:Description></rdf:RDF></x:xmpmeta>"#;
        let owned = |values: &[&str]| values.iter().map(|value| (*value).to_owned()).collect();
        assert_eq!(
            xmp_properties(xmp, "urn:example:").unwrap(),
            vec![
                ("Scalar".to_owned(), owned(&["1.5"])),
                ("Element".to_owned(), owned(&["text"])),
                ("List".to_owned(), owned(&["1", "2", "3"])),
            ]
        );

        // Unclosed elements, DTDs and references within a value are invalid.
        for invalid in [
            &br#"<a xmlns:g="urn:example:"><g:Element>1"#[..],
            b"<!DOCTYPE a><a/>",
            br#"<a xmlns:g="urn:example:"><g:Element>&amp;</g:Element></a>"#,
        ] {
            assert!(xmp_properties(invalid, "urn:example:").is_err());
        }
    }

    #[test]
    fn adversarial_xmp_is_bounded() {
        use std::fmt::Write as _;

        // A tree parser that checks each attribute of an element against all
        // earlier ones needs minutes for this. A rating after it is found.
        let mut attributes = String::from(r#"<a xmlns:xmp="http://ns.adobe.com/xap/1.0/""#);
        for index in 0..200_000 {
            write!(attributes, r#" a{index}="""#).unwrap();
        }
        attributes.push_str(r#" xmp:Rating="1"/>"#);
        assert_eq!(parse_xmp(attributes.as_bytes()).rating, Some(1.0));

        // The XML reader's own limits keep namespace lookups cheap.
        let mut declarations = String::from("<a");
        for index in 0..1_000 {
            write!(declarations, r#" xmlns:p{index}="u""#).unwrap();
        }
        declarations.push_str("/>");
        assert!(
            parse_xmp(declarations.as_bytes())
                .parse_error
                .is_some_and(|error| error.contains("TooManyBindings"))
        );
        assert!(
            parse_xmp("<a>".repeat(100_000).as_bytes())
                .parse_error
                .is_some_and(|error| error.contains("TooDeeplyNested"))
        );
    }

    fn parse_fields(fields: &[(Tag, Value)]) -> ExifMetadata {
        let mut metadata = ExifMetadata::default();
        read_exif_fields(&mut metadata, |tag| {
            let (_, value) = fields.iter().find(|(other, _)| *other == tag)?;
            Some(value.clone())
        });
        metadata
    }

    fn location_fields() -> Vec<(Tag, Value)> {
        vec![
            (
                Tag::GPSLatitude,
                rationals(&[(46, 1), (31, 1), (1_074, 100)]),
            ),
            (Tag::GPSLatitudeRef, text("N")),
            (
                Tag::GPSLongitude,
                rationals(&[(6, 1), (37, 1), (56_172, 1_000)]),
            ),
            (Tag::GPSLongitudeRef, text("W")),
            (Tag::GPSAltitude, rationals(&[(495, 1)])),
            (Tag::GPSImgDirection, rationals(&[(135, 1)])),
        ]
    }

    fn text(value: &str) -> Value {
        Value::Ascii(vec![value.as_bytes().to_vec()])
    }

    fn rationals(values: &[(u32, u32)]) -> Value {
        Value::Rational(values.iter().map(|&value| value.into()).collect())
    }

    fn test_payload() -> Vec<u8> {
        let mut data = vec![b'I', b'I', 42, 0, 8, 0, 0, 0];
        let ifd0 = data.len();
        data.extend_from_slice(&3_u16.to_le_bytes());
        data.resize(data.len() + 3 * 12 + 4, 0);
        let make_offset = append(&mut data, b"ACME\0");
        let model_offset = append(&mut data, b"Photon 1\0");
        let exif_ifd_offset = u32::try_from(data.len()).unwrap();
        write_entry(&mut data, ifd0 + 2, 0x010f, 2, 5, make_offset);
        write_entry(&mut data, ifd0 + 14, 0x0110, 2, 9, model_offset);
        write_entry(&mut data, ifd0 + 26, 0x8769, 4, 1, exif_ifd_offset);

        let exif_ifd = data.len();
        data.extend_from_slice(&7_u16.to_le_bytes());
        data.resize(data.len() + 7 * 12 + 4, 0);
        let exposure = append_rational(&mut data, 1, 125);
        let aperture = append_rational(&mut data, 28, 10);
        let captured = append(&mut data, b"2026:07:13 12:34:56\0");
        let bias = append_signed_rational(&mut data, -1, 3);
        let focal = append_rational(&mut data, 50, 1);
        let lens = append(&mut data, b"Prime 50\0");
        write_entry(&mut data, exif_ifd + 2, 0x829a, 5, 1, exposure);
        write_entry(&mut data, exif_ifd + 14, 0x829d, 5, 1, aperture);
        write_entry(&mut data, exif_ifd + 26, 0x8827, 3, 1, 200);
        write_entry(&mut data, exif_ifd + 38, 0x9003, 2, 20, captured);
        write_entry(&mut data, exif_ifd + 50, 0x9204, 10, 1, bias);
        write_entry(&mut data, exif_ifd + 62, 0x920a, 5, 1, focal);
        write_entry(&mut data, exif_ifd + 74, 0xa434, 2, 9, lens);
        data
    }

    fn append(data: &mut Vec<u8>, value: &[u8]) -> u32 {
        let offset = u32::try_from(data.len()).unwrap();
        data.extend_from_slice(value);
        offset
    }

    fn append_rational(data: &mut Vec<u8>, numerator: u32, denominator: u32) -> u32 {
        let offset = u32::try_from(data.len()).unwrap();
        data.extend_from_slice(&numerator.to_le_bytes());
        data.extend_from_slice(&denominator.to_le_bytes());
        offset
    }

    fn append_signed_rational(data: &mut Vec<u8>, numerator: i32, denominator: i32) -> u32 {
        let offset = u32::try_from(data.len()).unwrap();
        data.extend_from_slice(&numerator.to_le_bytes());
        data.extend_from_slice(&denominator.to_le_bytes());
        offset
    }

    fn write_entry(
        data: &mut [u8],
        offset: usize,
        tag: u16,
        field_type: u16,
        count: u32,
        value: u32,
    ) {
        data[offset..offset + 2].copy_from_slice(&tag.to_le_bytes());
        data[offset + 2..offset + 4].copy_from_slice(&field_type.to_le_bytes());
        data[offset + 4..offset + 8].copy_from_slice(&count.to_le_bytes());
        data[offset + 8..offset + 12].copy_from_slice(&value.to_le_bytes());
    }
}
