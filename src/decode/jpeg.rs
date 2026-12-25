//! JPEG decoding with `zune-jpeg`.
//!
//! Baseline and progressive JPEGs with 8-bit gray, YCbCr or RGB samples
//! decode row by row into the canonical buffer, turned by their EXIF
//! orientation. Samples are sRGB unless an ICC profile describes them. CMYK
//! and YCCK images have a default profile of their own, see [`super::cmyk`]. A
//! truncated file fails, as a truncated JPEG XL or PNG file does.
//!
//! A gain map in Ultra HDR or ISO 21496-1 form reconstructs the HDR image
//! from the SDR primary image, see [`gain_map`].

use std::io::{self, BufRead, Seek};

use zune_jpeg::errors::DecodeErrors;
use zune_jpeg::zune_core::colorspace::ColorSpace;
use zune_jpeg::zune_core::options::DecoderOptions;
use zune_jpeg::{JpegDecoder, ScanlineReadStatus, ScanlineStatus};

use crate::color::SourceIntensityTarget;
use crate::metadata::{parse_exif, parse_xmp};

use super::gain_map::BaseImage;
use super::pipeline::{
    SampleFormat, SourceCalibration, SourceHeader, color_encoding, default_cmyk_profile,
    dynamic_range, icc_profile, srgb_profile,
};
use super::rows::{Orientation, RowSamples};
use super::{DecodeError, DecodeRequest, DecodeResult, ImageMetadata};

mod gain_map;

/// Rows decoded per step. The strip they fill is the only image-sized buffer
/// besides the canonical one, and it stays a few MiB at most.
const STRIP_ROWS: usize = 16;

pub(super) fn decode(input: impl BufRead + Seek, request: &DecodeRequest<'_>) -> DecodeResult {
    let mut decoder = JpegDecoder::new_with_options(input, options());
    decoder.decode_headers().map_err(decoder_error)?;
    // A copy of everything the headers hold, including EXIF, XMP and MPF.
    let info = decoder.info().expect("headers were decoded");
    let channels = select_output(&mut decoder)?;
    let cmyk = channels == 4;
    let embedded = decoder.icc_profile();
    let profile = match embedded.and_then(|icc| icc_profile(icc, channels)) {
        Some(profile) => profile,
        None if cmyk => default_cmyk_profile(),
        None => srgb_profile(channels == 1),
    };
    let exif = info.exif_data.as_deref().map(|bytes| parse_exif(bytes, 0));
    let orientation = Orientation::from_exif(exif.as_ref().and_then(|exif| exif.orientation));
    // HDR ICC profiles fail here, so JPEGs are SDR.
    let dynamic_range = dynamic_range(&profile)?;
    let mut prepared = SourceHeader {
        width: u32::from(info.width),
        height: u32::from(info.height),
        orientation,
        alpha: None,
        profile: &profile,
        cmyk,
        samples: SampleFormat::Unorm16,
        calibration: SourceCalibration::new(dynamic_range, SourceIntensityTarget::REFERENCE_WHITE),
        clamp_to_nominal_range: true,
        declared_target: None,
    }
    .prepare(request.limits, request.maximum_retained_bytes)?;

    let mut rows = prepared.rows(RowSamples::U8);
    read_rows(&mut decoder, |y, row| {
        if cmyk {
            // By convention, CMYK JPEGs store no ink as 255, whether or not
            // they have a marker that says so.
            for ink in row.iter_mut() {
                *ink = !*ink;
            }
        }
        rows.write(0, y, 1, row);
    })?;
    // Releases the decoder's buffers, such as the coefficients of a
    // progressive image, before the gain map is decoded.
    let mut input = decoder.into_inner();

    let metadata = ImageMetadata {
        color_encoding: color_encoding(&profile),
        tone_mapping: None,
        exif,
        xmp: info.xmp_data.as_deref().map(parse_xmp),
    };
    let (width, height) = orientation.oriented_size(u32::from(info.width), u32::from(info.height));
    let base = BaseImage {
        width,
        height,
        profile: Some(profile),
        dynamic_range,
        // The gain map is turned like the primary image.
        aligned: true,
    };
    let (gain_map, gain_map_status) = gain_map::prepare(
        &mut input,
        &info,
        &base,
        orientation,
        prepared.budget_left(),
        request.rendition,
    );
    prepared.finish(metadata, gain_map.as_ref(), gain_map_status)
}

/// JPEG allows 65,535 pixels per side, beyond the decoder's default limit of
/// 16,384. `prepare` checks the memory before any pixel is decoded.
fn options() -> DecoderOptions {
    DecoderOptions::default()
        .set_max_width(usize::from(u16::MAX))
        .set_max_height(usize::from(u16::MAX))
}

/// Has gray images decode to one channel, YCCK to CMYK and the others to RGB,
/// and returns the channel count.
fn select_output<R: BufRead + Seek>(decoder: &mut JpegDecoder<R>) -> Result<usize, DecodeError> {
    let output = match decoder.input_colorspace() {
        Some(ColorSpace::Luma) => ColorSpace::Luma,
        Some(ColorSpace::YCbCr | ColorSpace::RGB) => ColorSpace::RGB,
        Some(ColorSpace::CMYK | ColorSpace::YCCK) => ColorSpace::CMYK,
        other => {
            return Err(DecodeError::Decoder(
                format!("{other:?} JPEG images are not supported").into(),
            ));
        }
    };
    decoder.set_options(options().jpeg_set_out_colorspace(output));
    Ok(output.num_components())
}

/// Decodes the image a strip at a time and passes each row to `write`, with
/// its index in the stored image.
fn read_rows<R: BufRead + Seek>(
    decoder: &mut JpegDecoder<R>,
    mut write: impl FnMut(u32, &mut [u8]),
) -> Result<(), DecodeError> {
    // A scanline session reports a scan that ends early as a need for more
    // input. The input is the whole file, so it was truncated.
    let truncated = || {
        DecodeError::Decoder(Box::new(io::Error::new(
            io::ErrorKind::UnexpectedEof,
            "incomplete JPEG input",
        )))
    };
    let mut scanlines = decoder.scanline_output();
    if scanlines.start().map_err(decoder_error)? != ScanlineStatus::Ready {
        return Err(truncated());
    }
    let row_bytes = scanlines
        .output_row_bytes()
        .ok_or(DecodeError::SizeOverflow)?;
    let mut strip = vec![0; row_bytes * STRIP_ROWS];
    let mut y = 0;
    loop {
        match scanlines
            .read_scanlines(&mut strip, row_bytes)
            .map_err(decoder_error)?
        {
            ScanlineReadStatus::RowsProcessed { rows } => {
                for row in strip.chunks_exact_mut(row_bytes).take(rows) {
                    write(y, row);
                    y += 1;
                }
            }
            ScanlineReadStatus::Complete => break,
            _ => return Err(truncated()),
        }
    }
    match scanlines.finish().map_err(decoder_error)? {
        ScanlineStatus::Complete => Ok(()),
        _ => Err(truncated()),
    }
}

fn decoder_error(error: DecodeErrors) -> DecodeError {
    DecodeError::Decoder(Box::new(error))
}
