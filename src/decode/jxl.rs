//! JPEG XL decoding with `jxl`.
//!
//! `jxl` applies orientation and writes its output directly into the canonical
//! allocation.
//!
//! Associated (premultiplied) alpha premultiplies color in the embedded
//! encoding. Color is unpremultiplied in that encoding, before linearization
//! and conversion with `moxcms`, with transparent pixels becoming black.
//! XYB with an ICC profile or non-D65 grayscale is unsupported, because `jxl`
//! outputs it in a linear fallback encoding. XYB PQ and HLG are unsupported
//! too, because amplified codec noise would fringe their soft edges. Opaque
//! and straight-alpha images support all of these. XYB with an SDR transfer
//! clamps color to its alpha against that noise, which also drops the
//! extended range of float samples.
//!
//! CMYK images store black as an extra channel and convert in place after
//! decoding. Lossy XYB and associated alpha are unsupported for them, because
//! neither leaves the plain inks that their profile describes.
//!
//! Multi-frame animations stop after the first displayable frame. Complete
//! EXIF/XMP collected by that point is retained, so later metadata may be absent.
//!
//! An ISO 21496-1 gain map in a `jhgm` box reconstructs the HDR image from an
//! SDR base image, or the SDR image from an HDR base image. A
//! [`Rendition`](super::Rendition) selects which of the two a decode produces.

use std::borrow::Cow;
use std::io::{IoSliceMut, Read, Seek, SeekFrom};

use jxl::api::{
    Event, ExtraChannel, JxlAuxBox, JxlAuxBoxType, JxlBasicInfo, JxlBitDepth, JxlBitstreamInput,
    JxlColorProfile, JxlDecoder, JxlDecoderOptions, JxlOutputBuffer, JxlParallelRunner,
    JxlParallelRunnerFun, JxlPixelFormat, Orientation,
};
use rayon::prelude::*;

use crate::color::{SourceDynamicRange, SourceIntensityTarget};
use crate::metadata::{ExifMetadata, MAX_METADATA_BYTES, XmpMetadata, parse_exif, parse_xmp};
use crate::units::{mib_to_usize_bytes, usize_from_u32};

use self::gain_map::CaptureInput;
use super::gain_map::BaseImage;
use super::pipeline::{
    AlphaMode, Prepared, SampleFormat, SourceCalibration, SourceHeader, allocate_vec,
    color_encoding, dynamic_range, hdr_profile,
};
use super::rows;
use super::{
    DecodeError, DecodeLimits, DecodeRequest, DecodeResult, ImageMetadata, ToneMappingMetadata,
};

mod gain_map;

const MAX_TRAILING_METADATA_BYTES: usize = mib_to_usize_bytes(32);
const XML: JxlAuxBoxType = JxlAuxBoxType(*b"xml ");
// An Exif box starts with the big-endian offset of its TIFF header.
const EXIF_OFFSET_BYTES: usize = 4;

pub(super) fn decode(input: impl Read + Seek, request: &DecodeRequest<'_>) -> DecodeResult {
    decode_input(&mut FileInput(input), request)
}

// Use the default read-based skip: seeking past EOF would hide truncated boxes.
struct FileInput<R>(R);
impl<R: Read + Seek> JxlBitstreamInput for FileInput<R> {
    // `jxl` calls this before every section. The input knows its length, so
    // these seeks do not reach the file.
    fn available_bytes(&mut self) -> std::io::Result<usize> {
        let position = self.0.stream_position()?;
        let end = self.0.seek(SeekFrom::End(0))?;
        self.0.seek(SeekFrom::Start(position))?;
        Ok(usize::try_from(end.saturating_sub(position)).unwrap_or(usize::MAX))
    }
    fn read(&mut self, buffers: &mut [IoSliceMut<'_>]) -> std::io::Result<usize> {
        self.0.read_vectored(buffers)
    }
}

pub(super) struct RayonRunner;
impl JxlParallelRunner for RayonRunner {
    fn run(&mut self, count: usize, fun: &JxlParallelRunnerFun<'_>) -> jxl::error::Result<()> {
        (0..count).into_par_iter().try_for_each(fun)
    }
    fn num_threads(&self) -> usize {
        rayon::current_num_threads()
    }
}

// Inputs are complete files, so a request for more input means truncation.
fn advance(
    decoder: &mut JxlDecoder,
    input: &mut impl JxlBitstreamInput,
    buffers: Option<&mut [JxlOutputBuffer<'_>]>,
    limits: DecodeLimits,
) -> Result<Event, DecodeError> {
    match decoder
        .process(input, buffers, Some(&mut RayonRunner))
        .map_err(|error| decoder_error(error, limits))?
    {
        Event::NeedMoreInput { .. } => Err(DecodeError::Decoder(Box::new(std::io::Error::new(
            std::io::ErrorKind::UnexpectedEof,
            "incomplete JPEG XL input",
        )))),
        event => Ok(event),
    }
}

fn expect_event(event: Event, expected: Event) -> Result<(), DecodeError> {
    if event == expected {
        Ok(())
    } else {
        Err(unexpected_event(event))
    }
}

fn unexpected_event(event: Event) -> DecodeError {
    DecodeError::Decoder(Box::new(std::io::Error::other(format!(
        "unexpected JPEG XL decoder event {event:?}"
    ))))
}

fn decoder_error(error: jxl::error::Error, limits: DecodeLimits) -> DecodeError {
    match error {
        jxl::error::Error::ImageSizeTooLarge(..)
        | jxl::error::Error::OutOfMemory(..)
        | jxl::error::Error::ImageOutOfMemory(..) => DecodeError::DecoderMemoryLimit {
            limit: limits.memory_ceiling_bytes,
        },
        _ => DecodeError::Decoder(Box::new(error)),
    }
}

fn decode_input(input: &mut impl JxlBitstreamInput, request: &DecodeRequest<'_>) -> DecodeResult {
    let DecodeRequest {
        limits,
        maximum_retained_bytes,
        rendition,
    } = *request;
    // The gain map box is captured from the input instead of being requested
    // here: `jxl` would buffer it without a limit.
    let input = &mut CaptureInput::new(input, limits.memory_ceiling_bytes);
    let mut options = JxlDecoderOptions::default();
    options.sample_limit = Some(limits.memory_ceiling_bytes / size_of::<f32>());
    options.request_aux_boxes = vec![JxlAuxBoxType::EXIF, XML];
    let mut decoder = JxlDecoder::new(options);
    expect_event(
        advance(&mut decoder, input, None, limits)?,
        Event::BasicInfo,
    )?;
    let info = decoder.basic_info().expect("basic info follows BasicInfo");
    let embedded_profile = decoder
        .embedded_color_profile()
        .expect("color profile follows BasicInfo");
    let embedded_hdr = hdr_profile(embedded_profile);
    let embedded_profile = embedded_hdr.as_ref().unwrap_or(embedded_profile);
    // basic_info().size is already oriented when adjust_orientation is enabled.
    let width = u32::try_from(info.size.0).map_err(|_| DecodeError::SizeOverflow)?;
    let height = u32::try_from(info.size.1).map_err(|_| DecodeError::SizeOverflow)?;
    let mut black_index = None;
    // `None` for opaque images, which are decoded and stored without alpha.
    let mut associated_alpha = None;
    for (index, channel) in info.extra_channels.iter().enumerate() {
        match channel.ec_type {
            ExtraChannel::Alpha => {
                associated_alpha.get_or_insert(channel.alpha_associated);
            }
            // Black needs a CMYK profile, and XYB leaves no inks for it.
            ExtraChannel::Black
                if embedded_profile.is_cmyk()
                    && info.uses_original_profile
                    && black_index.is_none() =>
            {
                black_index = Some(index);
            }
            // `jxl` mixes spot colors into the color channels itself, but for
            // XYB in the wrong space.
            ExtraChannel::SpotColor if info.uses_original_profile => {}
            kind => return Err(DecodeError::UnsupportedExtraChannel(format!("{kind:?}"))),
        }
    }
    let cmyk = black_index.is_some();
    let identity_orientation = info.orientation == Orientation::Identity;
    let mut metadata = source_metadata(info, embedded_profile);
    let calibration = source_calibration(info, embedded_profile)?;
    let extra_count = info.extra_channels.len();
    let mut pixel_format = if associated_alpha.is_some() {
        JxlPixelFormat::rgba_f16(extra_count)
    } else {
        JxlPixelFormat::rgb_f16(extra_count)
    };
    if let Some(index) = black_index {
        pixel_format.extra_channel_format[index] = pixel_format.color_data_format;
    }
    decoder
        .set_pixel_format(pixel_format)
        .map_err(|error| decoder_error(error, limits))?;
    let output_profile = decoder
        .output_color_profile()
        .expect("output profile follows BasicInfo");
    let in_embedded_encoding = Some(output_profile) == decoder.embedded_color_profile();
    let output_hdr = hdr_profile(output_profile);
    let output_profile = output_hdr.as_ref().unwrap_or(output_profile);
    let alpha = associated_alpha
        .map(|associated| alpha_mode(associated, calibration, in_embedded_encoding && !cmyk))
        .transpose()?;
    let mut prepared = SourceHeader {
        width,
        height,
        orientation: rows::Orientation::IDENTITY,
        alpha,
        profile: output_profile,
        cmyk,
        samples: SampleFormat::F16,
        calibration,
        // Integer samples span [0, 1] in their own encoding. Outside it, lossy
        // reconstruction overshoot would reach SDR gamut mapping as fake color.
        // XYB sources with an ICC profile decode to linear sRGB instead, where
        // negative values can be real wide-gamut color.
        clamp_to_nominal_range: !calibration.float_samples && in_embedded_encoding,
        declared_target: Some(calibration.intensity),
    }
    .prepare(limits, maximum_retained_bytes)?;
    let base = BaseImage {
        width,
        height,
        // Gains need the primaries of the file's own encoding.
        profile: in_embedded_encoding.then(|| output_profile.clone()),
        dynamic_range: calibration.dynamic_range,
        aligned: identity_orientation,
    };
    let size = (usize_from_u32(width), usize_from_u32(height));
    let has_more_frames = decode_frame(&mut decoder, input, &mut prepared, size, cmyk, limits)?;
    // Trailing boxes come first: a gain map may follow the codestream, and
    // conversion overwrites the pixels it applies to. This also releases the
    // main decoder before the gain map is decoded.
    finish_metadata(decoder, input, has_more_frames, &mut metadata, limits)?;
    // Boxes after the first frame of an animation are not read.
    let capture = input
        .finish(!has_more_frames)
        .map_err(|error| DecodeError::Decoder(Box::new(error)))?;
    // Everything that can fail for the gain map happens here, so a failure
    // leaves the base image exactly as a decode without the gain map.
    let (gain_map, gain_map_status) = gain_map::prepare(
        capture,
        &base,
        has_more_frames,
        prepared.budget_left(),
        limits,
        rendition,
    );
    prepared.finish(metadata, gain_map.as_ref(), gain_map_status)
}

/// Associated alpha premultiplies color in the embedded encoding, so only
/// output in that encoding can be unpremultiplied. XYB with an ICC profile
/// or non-D65 grayscale decodes to a linear fallback instead. In lossy XYB
/// PQ and HLG, codec noise divided by a small alpha becomes a bright fringe
/// along soft edges.
fn alpha_mode(
    associated: bool,
    source: SourceCalibration,
    in_embedded_encoding: bool,
) -> Result<AlphaMode, DecodeError> {
    if !associated {
        return Ok(AlphaMode::Straight);
    }
    match (in_embedded_encoding, source.xyb, source.dynamic_range) {
        (true, false, _) => Ok(AlphaMode::Associated),
        (true, true, SourceDynamicRange::Sdr) => Ok(AlphaMode::AssociatedXybSdr),
        (true, true, SourceDynamicRange::Linear) => Ok(AlphaMode::AssociatedXybLinear),
        _ => Err(DecodeError::UnsupportedAssociatedAlphaEncoding),
    }
}

/// Decodes the first displayable frame into the buffer of `prepared`, for
/// `cmyk` images by way of their inks. Returns whether more frames follow.
fn decode_frame(
    decoder: &mut JxlDecoder,
    input: &mut CaptureInput<'_, impl JxlBitstreamInput>,
    prepared: &mut Prepared,
    (width, height): (usize, usize),
    cmyk: bool,
    limits: DecodeLimits,
) -> Result<bool, DecodeError> {
    // The plane of black ink counts toward the memory limit.
    let black_samples = if cmyk { width * height } else { 0 };
    let limit = prepared.budget_left();
    let budget = limit
        .checked_sub(black_samples * size_of::<u16>())
        .ok_or(DecodeError::DecoderMemoryLimit { limit })?;
    input.set_budget(budget);
    // Coalescing processes hidden/reference frames internally before this frame.
    expect_event(advance(decoder, input, None, limits)?, Event::FrameHeader)?;
    let mut black = allocate_vec::<u16>(black_samples, true)?;
    let row_bytes = width * size_of::<u16>();
    let channels = prepared.channels();
    let samples = bytemuck::cast_slice_mut(prepared.samples_mut());
    let mut buffers = vec![JxlOutputBuffer::new(samples, height, row_bytes * channels)];
    if cmyk {
        let black = bytemuck::cast_slice_mut(&mut black);
        buffers.push(JxlOutputBuffer::new(black, height, row_bytes));
    }
    match advance(decoder, input, Some(&mut buffers), limits)? {
        Event::FrameComplete { has_more_frames } => {
            prepared.convert_inks(&black);
            Ok(has_more_frames)
        }
        event => Err(unexpected_event(event)),
    }
}

fn finish_metadata(
    mut decoder: JxlDecoder,
    input: &mut impl JxlBitstreamInput,
    has_more_frames: bool,
    metadata: &mut ImageMetadata,
    limits: DecodeLimits,
) -> Result<(), DecodeError> {
    if has_more_frames {
        extract_aux_boxes(&decoder, metadata);
        return Ok(());
    }
    // Always process, even at external EOF: decoder buffers may hold metadata.
    // The input holds the whole file, and closing it lets EOF end the boxes.
    decoder.close_input();
    expect_event(advance(&mut decoder, input, None, limits)?, Event::Complete)?;
    extract_aux_boxes(&decoder, metadata);
    if let Some(aux) = decoder.trailing_box() {
        let limit = limits.memory_ceiling_bytes.min(MAX_TRAILING_METADATA_BYTES);
        let too_large = move |_| Err(format!("the box is larger than the {limit}-byte limit"));
        let mut required = aux.raw_data().len();
        if required > limit {
            store_aux_box(metadata, aux.box_type(), too_large);
            return Ok(());
        }
        let mut remaining = Vec::new();
        let mut buffer = [0_u8; 8192];
        loop {
            // Include buffered bytes and probe only one byte past the cap.
            let read_size = buffer.len().min(limit - required + 1);
            let count = match input.read(&mut [IoSliceMut::new(&mut buffer[..read_size])]) {
                Err(error) if error.kind() == std::io::ErrorKind::Interrupted => continue,
                result => result.map_err(|error| DecodeError::Decoder(Box::new(error)))?,
            };
            if count == 0 {
                break;
            }
            required += count;
            if required > limit {
                store_aux_box(metadata, aux.box_type(), too_large);
                return Ok(());
            }
            remaining
                .try_reserve(count)
                .map_err(|source| DecodeError::ScratchAllocation {
                    required: remaining.len() + count,
                    source,
                })?;
            remaining.extend_from_slice(&buffer[..count]);
        }
        store_aux_box(metadata, aux.box_type(), |limit| {
            read_aux_box(aux, &remaining, limit)
        });
    }
    Ok(())
}

#[expect(clippy::float_cmp)] // The encoder default is an exact binary16 sentinel.
fn source_calibration(
    info: &JxlBasicInfo,
    embedded_profile: &JxlColorProfile,
) -> Result<SourceCalibration, DecodeError> {
    let raw_intensity = info.tone_mapping.intensity_target;
    Ok(SourceCalibration {
        dynamic_range: dynamic_range(embedded_profile)?,
        // libjxl writes 255 when the author set no target. An explicit 255 is
        // indistinguishable and is treated as the default.
        default_target: raw_intensity == 255.0,
        intensity: SourceIntensityTarget::from_jxl_metadata(raw_intensity),
        xyb: !info.uses_original_profile,
        float_samples: matches!(info.bit_depth, JxlBitDepth::Float { .. }),
    })
}

fn source_metadata(info: &JxlBasicInfo, profile: &JxlColorProfile) -> ImageMetadata {
    ImageMetadata {
        color_encoding: color_encoding(profile),
        tone_mapping: Some(ToneMappingMetadata {
            intensity_target_nits: info.tone_mapping.intensity_target,
        }),
        exif: None,
        xmp: None,
    }
}

fn extract_aux_boxes(decoder: &JxlDecoder, metadata: &mut ImageMetadata) {
    for box_type in [JxlAuxBoxType::EXIF, XML] {
        for aux in decoder.aux_boxes(box_type) {
            store_aux_box(metadata, aux.box_type(), |limit| {
                read_aux_box(aux, &[], limit)
            });
        }
    }
}

/// Stores the first EXIF and the first XMP box. `read` gets the size limit
/// for that kind of box. A box that cannot be read becomes a parse error,
/// like invalid content: metadata never stops the image from showing, just
/// as a broken gain map falls back to the base image.
fn store_aux_box<'a>(
    metadata: &mut ImageMetadata,
    box_type: JxlAuxBoxType,
    read: impl FnOnce(usize) -> Result<Cow<'a, [u8]>, String>,
) {
    if box_type == JxlAuxBoxType::EXIF && metadata.exif.is_none() {
        let exif = read(EXIF_OFFSET_BYTES + MAX_METADATA_BYTES).and_then(|data| {
            let (offset, payload) = data
                .split_first_chunk::<EXIF_OFFSET_BYTES>()
                .ok_or_else(|| "the box is shorter than its TIFF offset".to_owned())?;
            Ok(parse_exif(payload, u32::from_be_bytes(*offset)))
        });
        metadata.exif = Some(exif.unwrap_or_else(|error| ExifMetadata {
            parse_error: Some(error),
            ..ExifMetadata::default()
        }));
    } else if box_type == XML && metadata.xmp.is_none() {
        metadata.xmp = Some(read(MAX_METADATA_BYTES).map_or_else(
            |error| XmpMetadata {
                parse_error: Some(error),
                ..XmpMetadata::default()
            },
            |data| parse_xmp(&data),
        ));
    }
}

/// Reads a box payload, decompressing a `brob` box within `limit`.
fn read_aux_box<'a>(
    aux: &'a JxlAuxBox,
    trailing: &[u8],
    limit: usize,
) -> Result<Cow<'a, [u8]>, String> {
    if aux.is_compressed() {
        gain_map::decompress_brotli(aux.raw_data().chain(trailing), limit)
            .map(Cow::Owned)
            .map_err(|reason| format!("compressed box: {reason}"))
    } else {
        aux.data(trailing).map_err(|error| error.to_string())
    }
}

#[cfg(test)]
mod tests;
