//! `OpenEXR` decoding with `exr`.
//!
//! The first part with R, G and B or with Y channels is shown, at its full
//! resolution. Samples are linear floats in the primaries of the file, or in
//! sRGB without any. 1.0 has the luminance that the file declares, or shows at
//! reference white without one. The measured peak decides whether the image
//! makes an HDR claim. Color is premultiplied by alpha.
//!
//! The image has the size of the display window. Pixels outside of it are cut
//! off. Places without pixels are black, or transparent if there is alpha.
//!
//! `exr` rejects deep data and subsampled channels itself.

use std::collections::{BTreeMap, HashSet};
use std::io::{Read, Seek};

use exr::block::chunk::{
    CompressedBlock, CompressedScanLineBlock, CompressedTileBlock, TileCoordinates,
};
use exr::block::{BlockIndex, UncompressedBlock};
use exr::compression::Compression;
use exr::error::Error;
use exr::math::Vec2;
use exr::meta::attribute::{Chromaticities, SampleType, Text};
use exr::meta::header::{Header, LayerAttributes};
use half::f16;
use jxl::api::{
    JxlColorEncoding, JxlColorProfile, JxlPrimaries, JxlTransferFunction, JxlWhitePoint,
    RenderingIntent,
};
use rayon::prelude::*;

use crate::color::{SourceDynamicRange, SourceIntensityTarget};
use crate::metadata::{ExifMetadata, Location, normalize_text};

use super::pipeline::{
    AlphaMode, SampleFormat, SourceCalibration, SourceHeader, cicp_primaries, color_encoding,
    srgb_profile,
};
use super::rows::{Orientation, RowSamples, RowWriter, finite_sample};
use super::{DecodeError, DecodeRequest, DecodeResult, ImageMetadata};

/// Decompression holds up to about this many copies of a block.
const BLOCK_COPIES: usize = 6;
/// Selecting blocks takes up to about this much memory for each block of a file.
const BLOCK_INDEX_BYTES: usize = 64;

pub(super) fn decode(input: impl Read + Seek, request: &DecodeRequest<'_>) -> DecodeResult {
    let reader = exr::block::read(input, false).map_err(error)?;
    let meta = reader.meta_data().clone();
    let (part, channels) = meta
        .headers
        .iter()
        .enumerate()
        .find_map(|(part, header)| Some((part, color_channels(header)?)))
        .ok_or_else(|| unsupported("the file has no RGB or grayscale channels"))?;
    let header = &meta.headers[part];
    let integer = |&index: &usize| header.channels.list[index].sample_type == SampleType::U32;
    if channels.iter().any(integer) {
        return Err(unsupported("integer color samples are not supported"));
    }
    let gray = channels.len() < 3;
    let profile = match header.shared_attributes.chromaticities {
        Some(chromaticities) if !gray => linear_profile(chromaticities),
        _ => srgb_profile(gray)
            .with_linear_tf()
            .expect("sRGB has a linear form"),
    };
    // `whiteLuminance` is the luminance of 1.0 in nits.
    let white = header.own_attributes.white_luminance;
    let calibration = white
        .and_then(|nits| SourceIntensityTarget::new(f64::from(nits)))
        .map_or_else(SourceCalibration::uncalibrated_linear, |unit| {
            SourceCalibration::new(SourceDynamicRange::Linear, unit)
        });
    let display = header.shared_attributes.display_window;
    let size = |value| u32::try_from(value).map_err(|_| DecodeError::SizeOverflow);
    let (width, height) = (size(display.size.0)?, size(display.size.1)?);
    let mut prepared = SourceHeader {
        width,
        height,
        orientation: Orientation::IDENTITY,
        alpha: matches!(channels.len(), 2 | 4).then_some(AlphaMode::AssociatedLinear),
        profile: &profile,
        cmyk: false,
        samples: SampleFormat::F16,
        calibration,
        clamp_to_nominal_range: false,
        declared_target: None,
    }
    .prepare(request.limits, request.maximum_retained_bytes)?;

    let budget = prepared.budget_left();
    // `max_block_byte_size` of `exr` can overflow with the tiles of a damaged
    // file. The small result would let blocks of any size through.
    let Vec2(block_width, block_height) = header.max_block_pixel_size();
    let block_bytes = (header.channels.bytes_per_pixel)
        .saturating_mul(block_width)
        .saturating_mul(block_height);
    let blocks = meta.headers.iter().map(|header| header.chunk_count);
    let index_bytes = blocks
        .fold(0, usize::saturating_add)
        .saturating_mul(BLOCK_INDEX_BYTES);
    if block_bytes.max(index_bytes) > budget {
        return Err(DecodeError::DecoderMemoryLimit { limit: budget });
    }
    let workers = rayon::current_num_threads()
        .min(budget / BLOCK_COPIES / block_bytes.max(1))
        .max(1);
    let mut chunks = reader
        .filter_chunks(false, |_, tile, block| {
            block.layer == part && tile.is_largest_resolution_level()
        })
        .map_err(error)?;
    let mut rows = prepared.rows(RowSamples::U16Ne);
    let mut written = HashSet::new();
    // One block per worker is read, then decompressed in parallel. The rows
    // then go to their place one after another, which takes little of the time.
    loop {
        let round = chunks.by_ref().take(workers).collect::<Result<Vec<_>, _>>();
        let round = round.map_err(error)?;
        if round.is_empty() {
            break;
        }
        let blocks = round
            .into_par_iter()
            .map(|chunk| {
                let tile = header.get_block_data_indices(&chunk.compressed_block)?;
                // The offset table of a damaged file can point to any block.
                if chunk.layer_index != part || !tile.is_largest_resolution_level() {
                    return Err(Error::Invalid("block of another part or level".into()));
                }
                check_dwa_counters(&chunk.compressed_block, header, tile)?;
                let block = UncompressedBlock::decompress_chunk(chunk, &meta, false)?;
                Ok((block.index, interleave(&block, header, &channels)))
            })
            .collect::<Result<Vec<_>, _>>()
            .map_err(error)?;
        for (index, samples) in blocks {
            // Exactly as many blocks are read as the part has. One that comes
            // twice in a damaged file would leave another one black.
            if !written.insert(index.pixel_position) {
                return Err(error(Error::Invalid("block stored twice".into())));
            }
            write_block(&mut rows, header, index, &samples);
        }
    }

    let metadata = ImageMetadata {
        color_encoding: color_encoding(&profile),
        tone_mapping: None,
        exif: exif_metadata(&header.own_attributes),
        xmp: None,
    };
    prepared.finish(metadata, None, None)
}

/// The indices of the R, G and B or the Y channel, and then of A if there is
/// one. Channels without a layer name come first, then those of the first
/// layer that has them. A layer name ends with a dot, as in `diffuse.R`.
fn color_channels(header: &Header) -> Option<Vec<usize>> {
    const NAMES: [&[u8]; 7] = [b"R", b"G", b"B", b"Y", b"RY", b"BY", b"A"];
    // Sorted by name, so the channels without a layer name come first.
    let mut layers = BTreeMap::<&[u8], [Option<usize>; NAMES.len()]>::new();
    for (index, channel) in header.channels.list.iter().enumerate() {
        let name = channel.name.as_slice();
        let dot = name.iter().rposition(|byte| *byte == b'.');
        let (layer, name) = name.split_at(dot.map_or(0, |dot| dot + 1));
        if let Some(place) = NAMES.iter().position(|known| *known == name) {
            layers.entry(layer).or_default()[place] = Some(index);
        }
    }
    layers.into_values().find_map(|layer| {
        let (mut color, alpha) = match layer {
            [Some(red), Some(green), Some(blue), .., alpha] => (vec![red, green, blue], alpha),
            // With RY or BY, Y is only the luminance of a color image.
            [.., Some(gray), None, None, alpha] => (vec![gray], alpha),
            _ => return None,
        };
        color.extend(alpha);
        Some(color)
    })
}

/// The linear encoding of a file's primaries. Common ones get their name, which
/// the info panel shows, however the file rounds them. `jxl` rejects primaries
/// that span no color space when it builds the profile.
fn linear_profile(chromaticities: Chromaticities) -> JxlColorProfile {
    let Chromaticities {
        red,
        green,
        blue,
        white,
    } = chromaticities;
    let near = |(x, y): (f32, f32), point: Vec2<f32>| {
        (x - point.0).abs() < 0.001 && (y - point.1).abs() < 0.001
    };
    let (white_point, primaries) = [1, 9, 11, 12]
        .into_iter()
        .filter_map(cicp_primaries)
        .find(|(white_point, primaries)| {
            let mut colors = primaries.to_xy_coords().into_iter().zip([red, green, blue]);
            near(white_point.to_xy_coords(), white) && colors.all(|(xy, point)| near(xy, point))
        })
        .unwrap_or((
            JxlWhitePoint::Chromaticity {
                wx: white.0,
                wy: white.1,
            },
            JxlPrimaries::Chromaticities {
                rx: red.0,
                ry: red.1,
                gx: green.0,
                gy: green.1,
                bx: blue.0,
                by: blue.1,
            },
        ));
    JxlColorProfile::Simple(JxlColorEncoding::RgbColorSpace {
        white_point,
        primaries,
        transfer_function: JxlTransferFunction::Linear,
        rendering_intent: RenderingIntent::Relative,
    })
}

/// `exr` 1.74.3 allocates what the counters at the start of a DWA block ask
/// for, before it compares them to anything. Memory that cannot be allocated
/// aborts the process, so damaged counters are rejected here.
fn check_dwa_counters(
    block: &CompressedBlock,
    header: &Header,
    tile: TileCoordinates,
) -> Result<(), Error> {
    if !matches!(
        header.compression,
        Compression::DWAA(_) | Compression::DWAB(_)
    ) {
        return Ok(());
    }
    let (CompressedBlock::ScanLine(CompressedScanLineBlock {
        compressed_pixels_le: data,
        ..
    })
    | CompressedBlock::Tile(CompressedTileBlock {
        compressed_pixels_le: data,
        ..
    })) = block
    else {
        return Ok(());
    };
    let Vec2(width, height) = header.get_absolute_block_pixel_coordinates(tile)?.size;
    // A block that would not shrink is stored as plain samples instead.
    if data.len() == width * height * header.channels.bytes_per_pixel {
        return Ok(());
    }
    // The counters give bytes or numbers of samples. Blocks are padded to 8x8
    // pixels, samples have up to 4 bytes, and run lengths can double them.
    let samples = width.next_multiple_of(8) * height.next_multiple_of(8);
    let maximum = 8 * samples * header.channels.list.len();
    let mut counters = data.as_chunks().0.iter().take(11);
    if counters.any(|counter| u64::from_le_bytes(*counter) > maximum as u64) {
        return Err(Error::Invalid("DWA block counters".into()));
    }
    Ok(())
}

/// Interleaves the chosen channels of a block as f16 bits. A block stores each
/// row as one run of samples per channel.
fn interleave(block: &UncompressedBlock, header: &Header, channels: &[usize]) -> Vec<u16> {
    let Vec2(width, height) = block.index.pixel_size;
    let list = &header.channels.list;
    let run_bytes = |channel: usize| width * list[channel].sample_type.bytes_per_sample();
    let mut samples = vec![0; width * height * channels.len()];
    for (position, &channel) in channels.iter().enumerate() {
        let start: usize = (0..channel).map(run_bytes).sum();
        let stored = block
            .data
            .chunks_exact(width * header.channels.bytes_per_pixel);
        for (row, stored) in samples.chunks_exact_mut(width * channels.len()).zip(stored) {
            let run = &stored[start..][..run_bytes(channel)];
            let samples = row.iter_mut().skip(position).step_by(channels.len());
            if list[channel].sample_type == SampleType::F16 {
                for (sample, bytes) in samples.zip(run.as_chunks().0) {
                    *sample = finite_sample(f16::from_ne_bytes(*bytes)).to_bits();
                }
            } else {
                for (sample, bytes) in samples.zip(run.as_chunks().0) {
                    let value = f16::from_f32(f32::from_ne_bytes(*bytes));
                    *sample = finite_sample(value).to_bits();
                }
            }
        }
    }
    samples
}

/// Writes the part of a block that lies in the image. Blocks count from the
/// corner of the data window and the image from that of the display window.
/// Both windows can start anywhere, also at negative positions. `exr` limits
/// their positions to 30 bits, so the differences fit an `i32`.
fn write_block(rows: &mut RowWriter<'_>, header: &Header, index: BlockIndex, samples: &[u16]) {
    let image = header.shared_attributes.display_window;
    let data = header.own_attributes.layer_position;
    let Vec2(left, top) = data + index.pixel_position.to_i32() - image.position;
    let Vec2(image_width, image_height) = image.size.to_i32();
    let Vec2(block_width, _) = index.pixel_size.to_i32();
    let [start, end] = [0, image_width].map(|edge| {
        let column = (edge - left).clamp(0, block_width);
        usize::try_from(column).expect("columns are not negative")
    });
    if start == end {
        return;
    }
    let position = |value| u32::try_from(value).expect("the pixel lies in the image");
    let channels = samples.len() / index.pixel_size.area();
    for (y, row) in (top..).zip(samples.chunks_exact(index.pixel_size.0 * channels)) {
        if (0..image_height).contains(&y) {
            let row = &row[start * channels..end * channels];
            rows.write(
                position(left.max(0)),
                position(y),
                1,
                bytemuck::cast_slice(row),
            );
        }
    }
}

/// The attributes that the info panel has a row for.
#[expect(clippy::cast_possible_truncation, clippy::cast_sign_loss)] // The cast saturates.
fn exif_metadata(attributes: &LayerAttributes) -> Option<ExifMetadata> {
    let finite = |value: Option<f32>| value.filter(|value| value.is_finite());
    let text = |text: &Text| normalize_text(&String::from_utf8_lossy(text.as_slice()));
    let other = |name: &str| text(attributes.other.get(name.as_bytes())?.to_text().ok()?);
    let altitude = finite(attributes.altitude).map(f64::from);
    let coordinates = attributes.latitude.zip(attributes.longitude);
    let metadata = ExifMetadata {
        aperture_f_number: finite(attributes.aperture).map(f64::from),
        camera_make: other("cameraMake"),
        camera_model: other("cameraModel"),
        captured_at: attributes.capture_date.as_ref().and_then(text),
        // The owner of the image, who holds its rights.
        copyright: attributes.owner.as_ref().and_then(text),
        exposure_time_seconds: finite(attributes.exposure).map(f64::from),
        iso_speed: finite(attributes.iso_speed).map(|speed| speed.round() as u32),
        lens_make: other("lensMake"),
        lens_model: other("lensModel"),
        location: coordinates.and_then(|(latitude, longitude)| {
            Location::new(latitude.into(), longitude.into(), altitude, None)
        }),
        software: attributes.software_name.as_ref().and_then(text),
        ..ExifMetadata::default()
    };
    (metadata != ExifMetadata::default()).then_some(metadata)
}

fn error(error: Error) -> DecodeError {
    DecodeError::Decoder(Box::new(error))
}

fn unsupported(message: &str) -> DecodeError {
    DecodeError::Decoder(message.into())
}

#[cfg(test)]
mod tests;
