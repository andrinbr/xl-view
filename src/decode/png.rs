//! PNG decoding with `png`, including the HDR signaling of PNG-3.
//!
//! The color encoding comes from the highest-priority chunk the file has, in
//! the order of PNG-3: cICP, iCCP, sRGB, then gAMA and cHRM, else sRGB. A cICP
//! with unsupported code points gives way to the next chunk, as PNG-3 asks.
//! Only cICP signals PQ and HLG, and both make an HDR claim by their transfer.
//! cLLI and mDCV are not read: they describe the content and the mastering
//! display rather than a target. Video metadata also counts content light in
//! whole nits, where PNG counts in 0.0001 nits, so copied values are off.
//! HLG always decodes for the 1,000-nit reference display of BT.2100, which
//! puts a 75% signal at reference white. Linear PNG samples stay SDR: as
//! integers they cannot exceed white.
//!
//! Samples stay 16-bit integer codes until linearization. Narrow-range HLG
//! keeps the headroom and footroom beyond its black and white, narrow-range
//! SDR clamps to them, and PQ clamps when it linearizes. An EXIF orientation
//! from an eXIf chunk before the image data, where PNG-3 places it, orients
//! the image. An APNG shows its static image, as PNG-3 asks of viewers that
//! do not animate.

use std::io::{BufRead, Seek};

use jxl::api::{
    JxlColorEncoding, JxlColorProfile, JxlPrimaries, JxlTransferFunction, JxlWhitePoint,
    RenderingIntent,
};
use png::{
    Adam7Info, BitDepth, CodingIndependentCodePoints, ColorType, Decoder, DecodingError, Info,
    InterlaceInfo, Limits, Reader, ScaledFloat, SourceChromaticities, SrgbRenderingIntent,
    Transformations,
};

use crate::color::{SourceDynamicRange, SourceIntensityTarget};
use crate::metadata::{MAX_METADATA_BYTES, XmpMetadata, parse_exif, parse_xmp};

use super::pipeline::{
    AlphaMode, Prepared, SampleFormat, SourceCalibration, SourceHeader, cicp_primaries,
    color_encoding, dynamic_range, icc_profile, profile_error,
};
use super::rows::{Orientation, RowSamples};
use super::{DecodeError, DecodeRequest, DecodeResult, ImageMetadata};

const XMP_KEYWORD: &str = "XML:com.adobe.xmp";
/// Adam7 passes: first column, first row, column step and row step.
const ADAM7_PASSES: [(u32, u32, u32, u32); 7] = [
    (0, 0, 8, 8),
    (4, 0, 8, 8),
    (0, 4, 4, 8),
    (2, 0, 4, 4),
    (0, 2, 2, 4),
    (1, 0, 2, 2),
    (0, 1, 1, 2),
];

pub(super) fn decode(input: impl BufRead + Seek, request: &DecodeRequest<'_>) -> DecodeResult {
    let limits = request.limits;
    // This limit counts the decoder's chunk and row buffers, not the image.
    let decoder_limit = Limits::default().bytes.min(limits.memory_ceiling_bytes);
    let error = |error| decoding_error(error, decoder_limit);
    let mut decoder = Decoder::new_with_limits(
        input,
        Limits {
            bytes: decoder_limit,
        },
    );
    // Palettes, tRNS and bit depths below 8 expand to 8-bit samples. 16-bit
    // samples stay 16-bit.
    decoder.set_transformations(Transformations::EXPAND);
    let mut reader = decoder.read_info().map_err(error)?;
    let (color_type, _) = reader.output_color_type();
    let gray = matches!(color_type, ColorType::Grayscale | ColorType::GrayscaleAlpha);
    let has_alpha = matches!(color_type, ColorType::GrayscaleAlpha | ColorType::Rgba);

    let info = reader.info();
    let (profile, narrow_range) = source_profile(info, gray)?;
    // EXPAND scales samples below 8 bits to the full 8-bit range, where their
    // narrow-range black and white are no longer known. Palette entries are
    // 8-bit samples whatever the index depth.
    if narrow_range
        && info.color_type != ColorType::Indexed
        && matches!(
            info.bit_depth,
            BitDepth::One | BitDepth::Two | BitDepth::Four
        )
    {
        return Err(profile_error(
            "narrow-range samples below 8 bits are not supported",
        ));
    }
    let dynamic_range = match dynamic_range(&profile)? {
        SourceDynamicRange::Linear => SourceDynamicRange::Sdr,
        range => range,
    };
    let exif = info
        .exif_metadata
        .as_deref()
        .map(|bytes| parse_exif(bytes, 0));
    let orientation = Orientation::from_exif(exif.as_ref().and_then(|exif| exif.orientation));
    // The static image is the first frame of the animation only when an fcTL
    // precedes it.
    let more_frames = info
        .animation_control
        .is_some_and(|control| control.num_frames > u32::from(info.frame_control.is_some()));
    let mut prepared = SourceHeader {
        width: info.width,
        height: info.height,
        orientation,
        alpha: has_alpha.then_some(AlphaMode::Straight),
        profile: &profile,
        cmyk: false,
        samples: if narrow_range {
            SampleFormat::Narrow16
        } else {
            SampleFormat::Unorm16
        },
        // HLG decodes for the 1,000-nit reference display, which also makes
        // the HDR claim of PQ and HLG.
        calibration: SourceCalibration::new(dynamic_range, SourceIntensityTarget::FALLBACK),
        // Narrow-range codes beyond black and white keep the headroom and
        // footroom of HLG. An SDR image shows nothing beyond white, and a gamma
        // curve cannot evaluate below black, so SDR clamps. Full-range codes
        // never leave the nominal range, and PQ clamps when it linearizes.
        clamp_to_nominal_range: dynamic_range == SourceDynamicRange::Sdr,
        declared_target: None,
    }
    .prepare(limits, request.maximum_retained_bytes)?;

    read_pixels(&mut reader, &mut prepared, decoder_limit)?;

    // Chunks after the image data are read for still images only, like the
    // boxes after the first frame of a JPEG XL animation. A file that ends
    // early fails, as a truncated JPEG XL file does.
    if !more_frames {
        match reader.finish() {
            // A chunk over the decoder limit drops the metadata from there on,
            // and the image still shows, as with an oversized JPEG XL box.
            Ok(()) | Err(DecodingError::LimitsExceeded) => {}
            Err(other) => return Err(error(other)),
        }
    }
    let info = reader.info();
    let metadata = ImageMetadata {
        color_encoding: color_encoding(&profile),
        tone_mapping: None,
        // An eXIf chunk after the image data still counts as metadata.
        exif: exif.or_else(|| {
            info.exif_metadata
                .as_deref()
                .map(|bytes| parse_exif(bytes, 0))
        }),
        xmp: xmp_metadata(info),
    };
    prepared.finish(metadata, None, None)
}

/// Writes every decoded row of the stored image to its oriented place.
fn read_pixels<R: BufRead + Seek>(
    reader: &mut Reader<R>,
    prepared: &mut Prepared,
    decoder_limit: usize,
) -> Result<(), DecodeError> {
    let (_, bit_depth) = reader.output_color_type();
    let mut rows = prepared.rows(if bit_depth == BitDepth::Sixteen {
        RowSamples::U16Be
    } else {
        RowSamples::U8
    });
    let info = reader.info();
    let mut cursor = RowCursor {
        width: info.width,
        height: info.height,
        interlaced: info.interlaced,
        pass: 0,
        line: 0,
    };
    while let Some(row) = reader
        .next_interlaced_row()
        .map_err(|error| decoding_error(error, decoder_limit))?
    {
        let (y, x, x_step) = cursor.next(row.interlace())?;
        rows.write(x, y, x_step, row.data());
    }
    Ok(())
}

fn decoding_error(error: DecodingError, decoder_limit: usize) -> DecodeError {
    match error {
        DecodingError::LimitsExceeded => DecodeError::DecoderMemoryLimit {
            limit: decoder_limit,
        },
        error => DecodeError::Decoder(Box::new(error)),
    }
}

/// The encoding of the samples, from the highest-priority color chunk, and
/// whether its samples are narrow range.
fn source_profile(info: &Info<'_>, gray: bool) -> Result<(JxlColorProfile, bool), DecodeError> {
    let simple = |white_point, primaries, transfer_function, rendering_intent| {
        JxlColorProfile::Simple(if gray {
            JxlColorEncoding::GrayscaleColorSpace {
                white_point,
                transfer_function,
                rendering_intent,
            }
        } else {
            JxlColorEncoding::RgbColorSpace {
                white_point,
                primaries,
                transfer_function,
                rendering_intent,
            }
        })
    };
    let mut unsupported = None;
    if let Some(cicp) = info.coding_independent_code_points {
        match cicp_encoding(cicp) {
            Ok((white_point, primaries, transfer)) => {
                let profile = simple(white_point, primaries, transfer, RenderingIntent::Relative);
                return Ok((profile, !cicp.is_video_full_range_image));
            }
            Err(error) => unsupported = Some(error),
        }
    }
    // PNG-3 requires a gray profile for gray images and an RGB profile
    // otherwise.
    if let Some(profile) = info
        .icc_profile
        .as_ref()
        .and_then(|icc| icc_profile(icc.to_vec(), if gray { 1 } else { 3 }))
    {
        return Ok((profile, false));
    }
    // PNG-3 moves on from an unsupported cICP to the next chunk the decoder
    // understands. Only without one would the samples have no known encoding.
    if let Some(error) = unsupported
        && info.srgb.is_none()
        && info.gama_chunk.is_none()
        && info.chrm_chunk.is_none()
    {
        return Err(error);
    }
    if let Some(intent) = info.srgb {
        let intent = match intent {
            SrgbRenderingIntent::Perceptual => RenderingIntent::Perceptual,
            SrgbRenderingIntent::RelativeColorimetric => RenderingIntent::Relative,
            SrgbRenderingIntent::Saturation => RenderingIntent::Saturation,
            SrgbRenderingIntent::AbsoluteColorimetric => RenderingIntent::Absolute,
        };
        let profile = simple(
            JxlWhitePoint::D65,
            JxlPrimaries::SRGB,
            JxlTransferFunction::SRGB,
            intent,
        );
        return Ok((profile, false));
    }
    // gAMA and cHRM each stand in for sRGB where the other one is missing.
    // `png` already rejects a gamma of 0.
    let transfer = info.gama_chunk.map_or(JxlTransferFunction::SRGB, |gamma| {
        JxlTransferFunction::Gamma(gamma.into_value())
    });
    let (white_point, primaries) = info
        .chrm_chunk
        .as_ref()
        .map_or((JxlWhitePoint::D65, JxlPrimaries::SRGB), custom_primaries);
    let profile = simple(white_point, primaries, transfer, RenderingIntent::Relative);
    Ok((profile, false))
}

/// The white point, primaries and transfer of supported cICP code points.
/// `png` already rejects matrix coefficients other than RGB.
fn cicp_encoding(
    cicp: CodingIndependentCodePoints,
) -> Result<(JxlWhitePoint, JxlPrimaries, JxlTransferFunction), DecodeError> {
    let (white_point, primaries) = cicp_primaries(cicp.color_primaries).ok_or_else(|| {
        profile_error(format!(
            "unsupported cICP color primaries {}",
            cicp.color_primaries
        ))
    })?;
    let transfer = match cicp.transfer_function {
        1 | 6 | 14 | 15 => JxlTransferFunction::BT709,
        // The encoding exponent of a pure gamma 2.2 or 2.8 display.
        4 => JxlTransferFunction::Gamma(1.0 / 2.2),
        5 => JxlTransferFunction::Gamma(1.0 / 2.8),
        8 => JxlTransferFunction::Linear,
        13 => JxlTransferFunction::SRGB,
        16 => JxlTransferFunction::PQ,
        18 => JxlTransferFunction::HLG,
        code => {
            return Err(profile_error(format!(
                "unsupported cICP transfer characteristics {code}"
            )));
        }
    };
    Ok((white_point, primaries, transfer))
}

/// `jxl` rejects an invalid white point or primaries that span no color space
/// when it builds the profile. A gray image reads only the white point.
fn custom_primaries(chromaticities: &SourceChromaticities) -> (JxlWhitePoint, JxlPrimaries) {
    let point = |(x, y): (ScaledFloat, ScaledFloat)| (x.into_value(), y.into_value());
    let (wx, wy) = point(chromaticities.white);
    let (rx, ry) = point(chromaticities.red);
    let (gx, gy) = point(chromaticities.green);
    let (bx, by) = point(chromaticities.blue);
    (
        JxlWhitePoint::Chromaticity { wx, wy },
        JxlPrimaries::Chromaticities {
            rx,
            ry,
            gx,
            gy,
            bx,
            by,
        },
    )
}

fn xmp_metadata(info: &Info<'_>) -> Option<XmpMetadata> {
    let mut chunk = info
        .utf8_text
        .iter()
        .find(|chunk| chunk.keyword == XMP_KEYWORD)?
        .clone();
    let text = chunk
        .decompress_text_with_limit(MAX_METADATA_BYTES)
        .and_then(|()| chunk.get_text());
    Some(match text {
        Ok(text) => parse_xmp(text.as_bytes()),
        Err(error) => XmpMetadata {
            parse_error: Some(error.to_string()),
            ..XmpMetadata::default()
        },
    })
}

/// Tracks which stored pixels the next decoded row holds.
struct RowCursor {
    width: u32,
    height: u32,
    interlaced: bool,
    /// The Adam7 pass, from 0.
    pass: u8,
    /// The row within the pass, or within the image without interlacing.
    line: u32,
}

impl RowCursor {
    /// The stored row, first column and column step of the next decoded row.
    fn next(&mut self, interlace: &InterlaceInfo) -> Result<(u32, u32, u32), DecodeError> {
        if !self.interlaced {
            let y = self.line;
            self.line += 1;
            return Ok((y, 0, 1));
        }
        // `png` keeps the pass of a row private, so the passes are walked here
        // and checked against each row. Like `png`, skip passes without pixels.
        while let Some(&(x, y, x_step, y_step)) = ADAM7_PASSES.get(usize::from(self.pass)) {
            let columns = self.width.saturating_sub(x).div_ceil(x_step);
            let lines = self.height.saturating_sub(y).div_ceil(y_step);
            if columns > 0 && self.line < lines {
                let line = self.line;
                self.line += 1;
                let expected = Adam7Info::new(self.pass + 1, line, self.width);
                if !matches!(interlace, InterlaceInfo::Adam7(info) if *info == expected) {
                    break;
                }
                return Ok((y + line * y_step, x, x_step));
            }
            self.pass += 1;
            self.line = 0;
        }
        Err(DecodeError::Decoder(Box::new(std::io::Error::other(
            "unexpected interlaced PNG row",
        ))))
    }
}
