//! TIFF and `BigTIFF` decoding with `tiff`.
//!
//! Gray, RGB and YCbCr images decode one strip or tile per thread at a time into
//! the canonical buffer, turned by their EXIF orientation. Samples are 1-bit to
//! 16-bit integers or 16-bit and 32-bit floats. A file with several images
//! shows the first one.
//!
//! Integer samples are SDR, in sRGB unless an ICC profile describes them.
//! Float samples are linear sRGB without a profile. They count as linear HDR
//! with 1.0 at reference white, so the measured peak decides whether the image
//! makes an HDR claim.
//!
//! CMYK images have 8-bit or 16-bit samples and a default profile, see
//! [`super::cmyk`]. Inks premultiplied by alpha are not supported, and neither
//! are Lab images. `tiff` rejects palettes and the rarer compression schemes
//! itself.

use std::error::Error;
use std::io::{self, BufReader, Read, Seek, SeekFrom};
use std::sync::Mutex;

use exif::{Context, Rational, SRational, Value};
use half::f16;
use rayon::prelude::*;
use tiff::decoder::ifd::Value as TagValue;
use tiff::decoder::{
    BufferLayoutPreference, ChunkType, Decoder, DecodingSampleType, IfdDecoder, Limits,
    TiffCodingUnit,
};
use tiff::tags::{ByteOrder, Tag, Type, ValueBuffer};
use tiff::{ColorType, TiffError, TiffResult};

use crate::color::SourceIntensityTarget;
use crate::metadata::{ExifMetadata, MAX_METADATA_BYTES, XmpMetadata, parse_xmp, read_exif_fields};
use crate::units::{u64_from_usize, usize_from_u32};

use super::pipeline::{
    AlphaMode, Prepared, SampleFormat, SourceCalibration, SourceHeader, allocate_vec,
    color_encoding, default_cmyk_profile, dynamic_range, icc_profile, srgb_profile,
};
use super::rows::{Orientation, RowSamples, finite_sample};
use super::{DecodeError, DecodeRequest, DecodeResult, ImageMetadata};

const XMP: Tag = Tag::Unknown(700);
const INK_SET: Tag = Tag::Unknown(332);
const YCBCR_COEFFICIENTS: Tag = Tag::Unknown(529);
const REFERENCE_BLACK_WHITE: Tag = Tag::Unknown(532);
const JPEG_COMPRESSION: u16 = 7;

pub(super) fn decode(input: impl Read + Seek + Send, request: &DecodeRequest<'_>) -> DecodeResult {
    let ceiling = request.limits.memory_ceiling_bytes;
    let mut limits = Limits::default();
    // Bounds each tag value. The pixels go to a buffer of this module instead.
    limits.decoding_buffer_size = ceiling.min(MAX_METADATA_BYTES);
    let error = |error| match error {
        TiffError::LimitsExceeded => DecodeError::DecoderMemoryLimit { limit: ceiling },
        error => decoder_error(error),
    };
    let input = Mutex::new(input);
    let open_decoder = || {
        let input = SharedInput {
            input: &input,
            position: 0,
        };
        Decoder::new(BufReader::new(input)).map_err(error)
    };
    let mut decoder = open_decoder()?.with_limits(limits.clone());

    let (color, alpha) = color_channels(&mut decoder, error)?;
    let channels = match color {
        ColorType::Gray(_) | ColorType::Multiband { .. } => 1,
        ColorType::CMYK(_) | ColorType::CMYKA(_) => 4,
        _ => 3,
    };
    let (gray, cmyk) = (channels == 1, channels == 4);
    let layout = decoder
        .image_coding_unit_layout(TiffCodingUnit(0))
        .map_err(error)?;
    if layout.planes > 1 {
        return Err(decoder_error("separate color planes are not supported"));
    }
    let float = float_samples(&layout, color)?;

    let embedded = raw_tag(decoder.image_ifd(), Tag::IccProfile).map_err(error)?;
    let profile = match embedded.and_then(|icc| icc_profile(icc.as_bytes().to_vec(), channels)) {
        Some(profile) => profile,
        None if cmyk => default_cmyk_profile(),
        None if float => srgb_profile(gray)
            .with_linear_tf()
            .expect("sRGB has a linear form"),
        None => srgb_profile(gray),
    };
    // HDR ICC profiles fail here, so integer samples are SDR.
    let dynamic_range = dynamic_range(&profile)?;
    let exif = exif_metadata(&mut decoder);
    let xmp = xmp_metadata(&mut decoder);
    let orientation = Orientation::from_exif(exif.as_ref().and_then(|exif| exif.orientation));
    let first_shape = shape(&mut decoder).map_err(error)?;
    let (width, height, chunk_width, chunk_height, chunk_bytes) = first_shape;
    let mut prepared = SourceHeader {
        width,
        height,
        orientation,
        alpha,
        profile: &profile,
        cmyk,
        samples: if float {
            SampleFormat::F16
        } else {
            SampleFormat::Unorm16
        },
        // Also for floats with a gamma curve in their profile, which the
        // conversion applies. They may exceed white as well.
        calibration: if float {
            SourceCalibration::uncalibrated_linear()
        } else {
            SourceCalibration::new(dynamic_range, SourceIntensityTarget::REFERENCE_WHITE)
        },
        clamp_to_nominal_range: !float,
        declared_target: None,
    }
    .prepare(request.limits, request.maximum_retained_bytes)?;

    // A file with a single strip needs room for the whole stored image here.
    let budget = prepared.budget_left();
    if chunk_bytes > budget {
        return Err(DecodeError::DecoderMemoryLimit { limit: budget });
    }
    let chunk_count = width.div_ceil(chunk_width) * height.div_ceil(chunk_height);
    // JPEG data loads the stored strip or tile at once and decodes it to a
    // buffer of its own, so each worker counts twice. The first one always runs.
    let stored_bytes = largest_stored_chunk(&mut decoder);
    let worker_count = rayon::current_num_threads()
        .min(budget / 2 / chunk_bytes.max(stored_bytes))
        .min(usize_from_u32(chunk_count))
        .max(1);
    limits.intermediate_buffer_size = budget;
    let decoder = decoder.with_limits(limits.clone());
    let mut workers = vec![(decoder, allocate_vec(chunk_bytes, false)?)];
    for _ in 1..worker_count {
        let mut decoder = open_decoder()?.with_limits(limits.clone());
        // Each worker reads the header again. If the file changed since the
        // first time, the rows may no longer fit the image.
        if shape(&mut decoder).map_err(error)? != first_shape {
            return Err(decoder_error("the file changed while it was read"));
        }
        workers.push((decoder, allocate_vec(chunk_bytes, false)?));
    }
    read_pixels(&mut workers, chunk_count, color, float, &mut prepared).map_err(error)?;
    // Frees the buffers before the conversion allocates its own.
    drop(workers);

    let metadata = ImageMetadata {
        color_encoding: color_encoding(&profile),
        tone_mapping: None,
        exif,
        xmp,
    };
    prepared.finish(metadata, None, None)
}

/// Whether the samples are floats. Float inks have no common scale, so CMYK
/// takes integers only.
fn float_samples(layout: &BufferLayoutPreference, color: ColorType) -> Result<bool, DecodeError> {
    let cmyk = matches!(color, ColorType::CMYK(_) | ColorType::CMYKA(_));
    match (layout.sample_type, color.bit_depth()) {
        (Some(DecodingSampleType::U8), 1 | 2 | 4 | 8) | (Some(DecodingSampleType::U16), 16) => {
            Ok(false)
        }
        (Some(DecodingSampleType::F16 | DecodingSampleType::F32), _) if !cmyk => Ok(true),
        (_, bits) => Err(decoder_error(format!(
            "{bits}-bit {:?} samples are not supported",
            layout.sample_format
        ))),
    }
}

/// The size of the image, and the size and bytes of its first strip or tile,
/// which is the largest.
fn shape<R: Read + Seek>(decoder: &mut Decoder<R>) -> TiffResult<(u32, u32, u32, u32, usize)> {
    let (width, height) = decoder.dimensions()?;
    let (chunk_width, chunk_height) = decoder.chunk_dimensions();
    let chunk_bytes = decoder.image_chunk_buffer_layout(0)?.complete_len;
    Ok((width, height, chunk_width, chunk_height, chunk_bytes))
}

/// The stored bytes of the largest strip or tile. They can exceed the decoded
/// ones, because tiles are stored with the padding beyond the image. A table
/// that is too large to read counts as the maximum, which leaves one worker.
fn largest_stored_chunk<R: Read + Seek>(decoder: &mut Decoder<R>) -> usize {
    let sizes = decoder.find_tag_unsigned_vec(match decoder.get_chunk_type() {
        ChunkType::Strip => Tag::StripByteCounts,
        ChunkType::Tile => Tag::TileByteCounts,
    });
    let sizes = sizes.ok().flatten().into_iter().flatten();
    sizes.max().unwrap_or(usize::MAX)
}

/// Checks the color type and tells what an extra channel means. Gray comes back
/// as `Gray`, or as `Multiband` with two samples if it has alpha.
fn color_channels<R: Read + Seek>(
    decoder: &mut Decoder<R>,
    error: impl Fn(TiffError) -> DecodeError,
) -> Result<(ColorType, Option<AlphaMode>), DecodeError> {
    let color = decoder.colortype().map_err(&error)?;
    let extra_samples = decoder
        .find_tag_unsigned_vec::<u16>(Tag::ExtraSamples)
        .map_err(&error)?;
    let tagged_alpha = match extra_samples.and_then(|kinds| kinds.first().copied()) {
        Some(1) => Some(AlphaMode::Associated),
        Some(2) => Some(AlphaMode::Straight),
        // An unspecified channel is not transparency.
        _ => None,
    };
    let alpha = match color {
        ColorType::Gray(_) | ColorType::RGB(_) | ColorType::CMYK(_) | ColorType::YCbCr(8) => None,
        ColorType::Multiband { num_samples: 2, .. } if tagged_alpha.is_some() => tagged_alpha,
        ColorType::CMYKA(_) if tagged_alpha == Some(AlphaMode::Straight) => tagged_alpha,
        // Four samples without the tag count as RGBA too.
        ColorType::RGBA(_) => tagged_alpha.or(Some(AlphaMode::Straight)),
        other => {
            return Err(decoder_error(format!(
                "{other:?} TIFF images are not supported"
            )));
        }
    };
    // `tiff` 0.11.3 leaves out samples beyond those of the color type, but it
    // does so before it undoes a predictor, which then uses the wrong distance
    // and gives wrong pixels without an error.
    let mut number = |tag| decoder.find_tag_unsigned::<u16>(tag).map_err(&error);
    let stored_samples = number(Tag::SamplesPerPixel)?.unwrap_or(1);
    let predictor = number(Tag::Predictor)?.unwrap_or(1);
    if stored_samples > color.num_samples() && predictor != 1 {
        return Err(decoder_error(
            "extra channels with a predictor are not supported",
        ));
    }
    // `tiff` does not read this tag. The pixels of scans that store the lowest
    // bit first would come out scrambled.
    if number(Tag::FillOrder)? == Some(2) {
        return Err(decoder_error("reversed bit order is not supported"));
    }
    // Only ink set 1, the default, is CMYK. `tiff` does not check that.
    if matches!(color, ColorType::CMYK(_) | ColorType::CMYKA(_))
        && number(INK_SET)?.is_some_and(|set| set != 1)
    {
        return Err(decoder_error("inks other than CMYK are not supported"));
    }
    // The conversion to RGB is fixed. JPEG data uses it whatever these tags
    // say.
    let jpeg = number(Tag::Compression)? == Some(JPEG_COMPRESSION);
    if matches!(color, ColorType::YCbCr(_)) && !jpeg {
        let levels = [0.0, 255.0, 128.0, 255.0, 128.0, 255.0];
        for (tag, supported) in [
            (YCBCR_COEFFICIENTS, &[0.299, 0.587, 0.114][..]),
            (REFERENCE_BLACK_WHITE, &levels),
        ] {
            let value = decoder.find_tag(tag).map_err(&error)?;
            if value.is_some_and(|value| !has_ratios(&value, supported)) {
                return Err(decoder_error(
                    "YCbCr with its own coefficients or levels is not supported",
                ));
            }
        }
    }
    Ok((color, alpha))
}

/// Whether a tag has the `expected` ratios, which writers round differently.
fn has_ratios(value: &TagValue, expected: &[f64]) -> bool {
    let is_near = |(value, expected): (&TagValue, &f64)| {
        matches!(value, TagValue::Rational(numerator, denominator)
            if (f64::from(*numerator) / f64::from(*denominator) - expected).abs() < 0.001)
    };
    matches!(value, TagValue::List(values)
        if values.len() == expected.len() && values.iter().zip(expected).all(is_near))
}

/// Decodes the `count` strips or tiles in rounds. Each worker is a decoder with
/// a buffer and decodes one of them per round, in parallel. The rows then go to
/// their oriented place one after another, which takes little of the time.
fn read_pixels<R: Read + Seek + Send>(
    workers: &mut [(Decoder<R>, Vec<u8>)],
    count: u32,
    color: ColorType,
    float: bool,
    prepared: &mut Prepared,
) -> TiffResult<()> {
    let (width, _) = workers[0].0.dimensions()?;
    let (chunk_width, chunk_height) = workers[0].0.chunk_dimensions();
    let columns = width.div_ceil(chunk_width);
    let mut rows = prepared.rows(if color.bit_depth() > 8 {
        RowSamples::U16Ne
    } else {
        RowSamples::U8
    });
    let mut converted = Vec::new();
    for first in (0..count).step_by(workers.len()) {
        let round = workers.par_iter_mut().zip(first..count);
        round.try_for_each(|((decoder, chunk), index)| {
            // Tiles at the right and bottom edges come without their padding.
            chunk.resize(decoder.image_chunk_buffer_layout(index)?.complete_len, 0);
            decoder.read_chunk_bytes(index, chunk)
        })?;
        for ((decoder, chunk), index) in workers.iter_mut().zip(first..count) {
            let (stored_width, stored_height) = decoder.chunk_data_dimensions(index);
            let x = index % columns * chunk_width;
            let first_row = index / columns * chunk_height;
            let samples = usize_from_u32(stored_width) * usize::from(color.num_samples());
            let row_bytes = chunk.len() / usize_from_u32(stored_height);
            for (y, row) in (first_row..).zip(chunk.chunks_exact_mut(row_bytes)) {
                let row = convert_row(row, color, float, samples, &mut converted);
                rows.write(x, y, 1, row);
            }
        }
    }
    Ok(())
}

/// Lets several decoders read one input in turns, each from its own position.
/// This works for files and memory alike and keeps no copy of the input.
struct SharedInput<'a, R> {
    input: &'a Mutex<R>,
    position: u64,
}

impl<R: Read + Seek> Read for SharedInput<'_, R> {
    fn read(&mut self, buffer: &mut [u8]) -> io::Result<usize> {
        let mut input = self.input.lock().expect("reading does not panic");
        input.seek(SeekFrom::Start(self.position))?;
        let count = input.read(buffer)?;
        self.position += u64_from_usize(count);
        Ok(count)
    }
}

impl<R: Read + Seek> Seek for SharedInput<'_, R> {
    fn seek(&mut self, target: SeekFrom) -> io::Result<u64> {
        self.position = match target {
            SeekFrom::Start(position) => position,
            // Counts from the position of this decoder, not of the input.
            SeekFrom::Current(offset) => self
                .position
                .checked_add_signed(offset)
                .ok_or(io::ErrorKind::InvalidInput)?,
            SeekFrom::End(_) => {
                let mut input = self.input.lock().expect("reading does not panic");
                input.seek(target)?
            }
        };
        Ok(self.position)
    }
}

/// Brings a row of `samples` samples to the 8-bit or 16-bit samples that the
/// row writer takes. 16-bit floats are changed in place, and other layouts are
/// copied to `converted`.
fn convert_row<'a>(
    row: &'a mut [u8],
    color: ColorType,
    float: bool,
    samples: usize,
    converted: &'a mut Vec<u8>,
) -> &'a [u8] {
    converted.clear();
    match (color, usize::from(color.bit_depth())) {
        (ColorType::YCbCr(_), _) => {
            let pixels = row.as_chunks().0;
            converted.extend(pixels.iter().copied().flat_map(rgb_from_ycbcr));
        }
        // Rows of packed samples start at the highest bit and end with padding.
        (_, bits @ 1..8) => {
            let maximum = (1 << bits) - 1;
            converted.extend((0..samples).map(|sample| {
                let bit = sample * bits;
                let code = row[bit / 8] >> (8 - bits - bit % 8) & maximum;
                code * (u8::MAX / maximum)
            }));
        }
        (_, 16) if float => {
            for sample in row.as_chunks_mut().0 {
                *sample = finite_sample(f16::from_ne_bytes(*sample)).to_ne_bytes();
            }
            return row;
        }
        (_, 32) => {
            let samples = row.as_chunks().0.iter().copied().map(f32::from_ne_bytes);
            converted.extend(
                samples.flat_map(|value| finite_sample(f16::from_f32(value)).to_ne_bytes()),
            );
        }
        _ => return row,
    }
    converted
}

/// Full-range BT.601, which is what JPEG data and the defaults of TIFF use.
#[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss)] // The cast saturates.
fn rgb_from_ycbcr([y, cb, cr]: [u8; 3]) -> [u8; 3] {
    let (y, cb, cr) = (f32::from(y), f32::from(cb) - 128.0, f32::from(cr) - 128.0);
    [
        y + 1.402 * cr,
        y - 0.344_136 * cb - 0.714_136 * cr,
        y + 1.772 * cb,
    ]
    .map(|value| value.round() as u8)
}

/// The value of a tag as stored, in the byte order of the host.
fn raw_tag(mut directory: IfdDecoder<'_>, tag: Tag) -> TiffResult<Option<ValueBuffer>> {
    let mut value = ValueBuffer::empty(Type::BYTE);
    let entry = directory.find_tag_buf(tag, &mut value)?;
    value.set_byte_order(ByteOrder::native());
    Ok(entry.map(|_| value))
}

/// Reads the EXIF fields from the directory of the image and the EXIF and GPS
/// directories it points to. A tag that cannot be read becomes a parse error,
/// because metadata never stops the image from showing.
fn exif_metadata<R: Read + Seek>(decoder: &mut Decoder<R>) -> Option<ExifMetadata> {
    let mut parse_error = None;
    let mut directory = |tag| {
        decoder
            .find_tag(tag)
            .and_then(|value| value.map(TagValue::into_ifd_pointer).transpose())
            .and_then(|pointer| {
                pointer
                    .map(|pointer| decoder.read_directory(pointer))
                    .transpose()
            })
            .unwrap_or_else(|error| {
                parse_error.get_or_insert_with(|| error.to_string());
                None
            })
    };
    let exif_directory = directory(Tag::ExifDirectory);
    let gps_directory = directory(Tag::GpsDirectory);
    let mut metadata = ExifMetadata::default();
    read_exif_fields(&mut metadata, |tag| {
        let directory = match tag.context() {
            Context::Exif => decoder.read_directory_tags(exif_directory.as_ref()?),
            Context::Gps => decoder.read_directory_tags(gps_directory.as_ref()?),
            _ => decoder.image_ifd(),
        };
        match raw_tag(directory, Tag::from_u16_exhaustive(tag.number())) {
            Ok(value) => exif_value(&value?),
            Err(error) => {
                parse_error.get_or_insert_with(|| error.to_string());
                None
            }
        }
    });
    metadata.parse_error = parse_error;
    (metadata != ExifMetadata::default()).then_some(metadata)
}

/// Reads the XMP packet. One that cannot be read becomes a parse error too.
fn xmp_metadata<R: Read + Seek>(decoder: &mut Decoder<R>) -> Option<XmpMetadata> {
    match raw_tag(decoder.image_ifd(), XMP) {
        Ok(packet) => packet.map(|packet| parse_xmp(packet.as_bytes())),
        Err(error) => Some(XmpMetadata {
            parse_error: Some(error.to_string()),
            ..XmpMetadata::default()
        }),
    }
}

/// Converts a TIFF value to an EXIF value. A GPS coordinate has three rationals.
/// Of other numbers the fields use only the first.
fn exif_value(value: &ValueBuffer) -> Option<Value> {
    let bytes = value.as_bytes();
    let number = |index: usize| bytes.as_chunks().0.get(index).copied();
    Some(match value.data_type() {
        Type::ASCII => Value::Ascii(vec![bytes.to_vec()]),
        Type::BYTE => Value::Byte(vec![*bytes.first()?]),
        Type::SHORT => Value::Short(vec![u16::from_ne_bytes(*bytes.first_chunk()?)]),
        Type::LONG => Value::Long(vec![u32::from_ne_bytes(number(0)?)]),
        Type::RATIONAL => {
            let (numbers, _) = bytes.as_chunks::<4>();
            let (pairs, _) = numbers.as_chunks::<2>();
            let rational = |&[num, denom]: &[[u8; 4]; 2]| Rational {
                num: u32::from_ne_bytes(num),
                denom: u32::from_ne_bytes(denom),
            };
            Value::Rational(pairs.iter().map(rational).collect())
        }
        Type::SRATIONAL => Value::SRational(vec![SRational {
            num: i32::from_ne_bytes(number(0)?),
            denom: i32::from_ne_bytes(number(1)?),
        }]),
        _ => return None,
    })
}

fn decoder_error(error: impl Into<Box<dyn Error + Send + Sync>>) -> DecodeError {
    DecodeError::Decoder(error.into())
}
