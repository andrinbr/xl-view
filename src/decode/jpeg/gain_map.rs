//! Gain maps in JPEG files, as Ultra HDR and ISO 21496-1 store them: a second
//! JPEG that the MPF index of the primary image lists, with ISO 21496-1
//! metadata in an APP2 segment or Ultra HDR `hdrgm` properties in its XMP.
//! ISO metadata wins when both are present, as the Ultra HDR specification
//! asks.
//!
//! Only a primary image that announces a gain map is searched, so camera
//! files with MPF previews and stereo images are left alone. The gain map
//! takes the primary image's EXIF orientation, and its own is ignored, as
//! Ultra HDR requires. Its samples are gains, not colors, so they are used as
//! decoded, without color management.

use std::io::{self, Read, Seek, SeekFrom};

use zune_jpeg::{ImageInfo, JpegDecoder};

use super::{options, read_rows, select_output};
use crate::decode::gain_map::{
    self, BaseImage, Candidate, GainMap, Metadata, XmpProperty, hdrgm_properties,
};
use crate::decode::pipeline::icc_profile;
use crate::decode::rows::Orientation;
use crate::decode::{GainMapSkipReason, GainMapStatus, Rendition};
use crate::units::usize_from_u32;

type Reason = GainMapSkipReason;

/// The MPF index tag that lists the images of a file, 16 bytes each.
const MP_ENTRY_TAG: u16 = 0xb002;
const MP_ENTRY_BYTES: usize = 16;
/// Secondary images read in search of the gain map. Ultra HDR and ISO
/// 21496-1 files list one, and each one inspected is read into memory.
const MAX_SECONDARY_IMAGES: usize = 4;
/// The start of an APP1 segment with XMP.
const XMP_NAMESPACE: &[u8] = b"http://ns.adobe.com/xap/1.0/\0";

/// Finds the gain map that the primary image described by `info` announces,
/// and decodes it when `rendition` asks for the image it reconstructs.
/// `budget` bounds the gain map JPEG and its decoded samples together.
pub(super) fn prepare(
    input: &mut (impl Read + Seek),
    info: &ImageInfo,
    base: &BaseImage,
    orientation: Orientation,
    budget: usize,
    rendition: &dyn Fn() -> Rendition,
) -> (Option<GainMap>, Option<GainMapStatus>) {
    if !announces_gain_map(input, info) {
        return (None, None);
    }
    match reconstruction(input, info, base, orientation, budget, rendition) {
        Ok((gain_map, status)) => (gain_map, Some(status)),
        Err(reason) => (None, Some(GainMapStatus::NotApplied(reason))),
    }
}

/// ISO 21496-1 announces a gain map with a version-only APP2 segment in the
/// primary image, Ultra HDR with `hdrgm:Version` 1.0 in its XMP. Another
/// version is not the Ultra HDR that XL-View reads.
fn announces_gain_map(input: &mut (impl Read + Seek), info: &ImageInfo) -> bool {
    !info.gain_map_info.is_empty()
        || find_ultra_hdr(input, info, |properties| {
            properties
                .iter()
                .any(|(name, values)| name == "Version" && *values == ["1.0"])
                .then_some(())
        })
        .is_some()
}

/// The first result of `usable` for the `hdrgm` properties of an XMP packet of
/// the JPEG in `input`. An encoder may add its packet to a photo that already
/// has one, or move the properties to extended XMP.
fn find_ultra_hdr<T>(
    input: &mut (impl Read + Seek),
    info: &ImageInfo,
    mut usable: impl FnMut(&[XmpProperty]) -> Option<T>,
) -> Option<T> {
    const APP1: u8 = 0xe1;
    const START_OF_SCAN: u8 = 0xda;
    let mut find = |xmp: &[u8]| {
        let properties = hdrgm_properties(xmp).ok()?;
        (!properties.is_empty()).then(|| usable(&properties))?
    };
    let mut kept = info.xmp_data.iter().chain(&info.extended_xmp);
    let found = kept.find_map(|xmp| find(xmp));
    if found.is_some() || info.xmp_data.is_none() {
        return found;
    }
    // `zune-jpeg` keeps only the last standard packet, so the segments before
    // the first scan are searched for earlier ones.
    input.seek(SeekFrom::Start(2)).ok()?;
    let mut segment = Vec::new();
    loop {
        let mut marker = [0; 2];
        input.read_exact(&mut marker).ok()?;
        // Any number of 0xff bytes may pad a marker.
        while marker == [0xff; 2] {
            input.read_exact(&mut marker[1..]).ok()?;
        }
        if marker[0] != 0xff || marker[1] == START_OF_SCAN {
            return None;
        }
        // The length counts its own two bytes.
        let mut length = [0; 2];
        input.read_exact(&mut length).ok()?;
        segment.resize(usize::from(u16::from_be_bytes(length).saturating_sub(2)), 0);
        input.read_exact(&mut segment).ok()?;
        if marker[1] == APP1
            && let Some(found) = segment.strip_prefix(XMP_NAMESPACE).and_then(&mut find)
        {
            return Some(found);
        }
    }
}

fn reconstruction(
    input: &mut (impl Read + Seek),
    info: &ImageInfo,
    base: &BaseImage,
    orientation: Orientation,
    budget: usize,
    rendition: &dyn Fn() -> Rendition,
) -> Result<(Option<GainMap>, GainMapStatus), Reason> {
    let mpf = info
        .multi_picture_information
        .as_deref()
        .ok_or(Reason::Malformed)?;
    // The stream position of the MPF TIFF header, where offsets count from.
    let mpf_offset = info
        .multi_picture_information_offset
        .ok_or(Reason::Malformed)?;
    let images = secondary_images(mpf).ok_or(Reason::Malformed)?;
    for (offset, size) in images.into_iter().take(MAX_SECONDARY_IMAGES) {
        let offset = mpf_offset.checked_add(offset).ok_or(Reason::Malformed)?;
        let bytes = read_image(input, offset, size, budget)?;
        let mut decoder =
            JpegDecoder::new_with_options(io::Cursor::new(bytes.as_slice()), options());
        if decoder.decode_headers().is_err() {
            continue;
        }
        let map_info = decoder.info().expect("headers were decoded");
        let Some(metadata) = metadata(&mut io::Cursor::new(&bytes), &map_info)? else {
            continue;
        };
        // Inks cannot hold gains, so CMYK fails here.
        let Ok(channels @ (1 | 3)) = select_output(&mut decoder) else {
            return Err(Reason::Unsupported);
        };
        // ISO 21496-1 describes the alternate image's color space with an ICC
        // profile in the gain map JPEG.
        let alternate = if metadata.base_color_space {
            None
        } else {
            decoder
                .icc_profile()
                .map(|icc| icc_profile(icc, 3).ok_or(Reason::UnsupportedProfile))
                .transpose()?
        };
        let stored = (u32::from(map_info.width), u32::from(map_info.height));
        let (width, height) = orientation.oriented_size(stored.0, stored.1);
        let candidate = Candidate {
            metadata,
            alternate,
            width: usize_from_u32(width),
            height: usize_from_u32(height),
            channels,
            held_bytes: bytes.len(),
        };
        return gain_map::reconstruction(candidate, base, budget, rendition, |data| {
            decode_samples(&mut decoder, orientation, stored, channels, data)
        });
    }
    Err(Reason::Malformed)
}

/// The offsets and sizes of the images after the first in an MPF index: a
/// TIFF header, then an IFD whose MP Entry tag lists the images. Offsets
/// count from the TIFF header, and the first image is the primary one.
fn secondary_images(mpf: &[u8]) -> Option<Vec<(u64, u64)>> {
    let little_endian = match mpf.get(..4)? {
        b"II*\0" => true,
        b"MM\0*" => false,
        _ => return None,
    };
    let u16_of = |bytes: &[u8]| {
        let bytes = bytes.get(..2)?.try_into().ok()?;
        Some(if little_endian {
            u16::from_le_bytes(bytes)
        } else {
            u16::from_be_bytes(bytes)
        })
    };
    let u32_of = |bytes: &[u8]| {
        let bytes = bytes.get(..4)?.try_into().ok()?;
        Some(if little_endian {
            u32::from_le_bytes(bytes)
        } else {
            u32::from_be_bytes(bytes)
        })
    };
    let at = |offset: u32| mpf.get(usize::try_from(offset).ok()?..);
    let ifd = at(u32_of(&mpf[4..])?)?;
    // An IFD field holds its tag, type, count and value or offset. The
    // entries field is an array of bytes, so its count is their length.
    let fields = ifd
        .get(2..)?
        .get(..usize::from(u16_of(ifd)?).checked_mul(12)?)?;
    let field = fields
        .as_chunks::<12>()
        .0
        .iter()
        .find(|field| u16_of(&field[..]) == Some(MP_ENTRY_TAG))?;
    let length = usize::try_from(u32_of(&field[4..])?).ok()?;
    let entries = at(u32_of(&field[8..])?)?.get(..length)?;
    if !length.is_multiple_of(MP_ENTRY_BYTES) {
        return None;
    }
    let images = entries
        .as_chunks::<MP_ENTRY_BYTES>()
        .0
        .iter()
        .skip(1)
        .filter_map(|entry| {
            let size = u32_of(&entry[4..])?;
            let offset = u32_of(&entry[8..])?;
            (size > 0 && offset > 0).then_some((u64::from(offset), u64::from(size)))
        })
        .collect();
    Some(images)
}

/// Reads the `size` bytes at `offset`, which must lie inside the file and
/// within the budget.
fn read_image(
    input: &mut (impl Read + Seek),
    offset: u64,
    size: u64,
    budget: usize,
) -> Result<Vec<u8>, Reason> {
    // An index can claim more bytes than the file holds. Reserving memory for
    // them is checked against the file first.
    let file_length = input
        .seek(SeekFrom::End(0))
        .map_err(|_| Reason::Malformed)?;
    if offset.checked_add(size).is_none_or(|end| end > file_length) {
        return Err(Reason::Malformed);
    }
    let size = usize::try_from(size)
        .ok()
        .filter(|size| *size <= budget)
        .ok_or(Reason::TooLarge)?;
    input
        .seek(SeekFrom::Start(offset))
        .map_err(|_| Reason::Malformed)?;
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(size)
        .map_err(|_| Reason::OutOfMemory)?;
    input
        .take(size as u64)
        .read_to_end(&mut bytes)
        .map_err(|_| Reason::Malformed)?;
    if bytes.len() < size {
        return Err(Reason::Malformed);
    }
    Ok(bytes)
}

/// The gain map metadata of an image, `None` when it carries none.
fn metadata(input: &mut (impl Read + Seek), info: &ImageInfo) -> Result<Option<Metadata>, Reason> {
    // ISO metadata wins. zune-jpeg keeps the first ISO 21496-1 segment, empty
    // when it holds only the version, as in a primary image.
    let mut reason = None;
    if let Some(iso) = info
        .gain_map_info
        .first()
        .filter(|iso| !iso.data.is_empty())
    {
        match Metadata::parse_iso21496(&iso.data) {
            Ok(metadata) => return Ok(Some(metadata)),
            Err(error) => reason = Some(error),
        }
    }
    // XMP stands in for ISO metadata that cannot be used, such as a later
    // version. Without usable XMP, the ISO reason stands.
    let metadata = find_ultra_hdr(input, info, |properties| {
        Metadata::parse_hdrgm(properties)
            .inspect_err(|error| {
                reason.get_or_insert(*error);
            })
            .ok()
    });
    match (metadata, reason) {
        (None, Some(reason)) => Err(reason),
        (metadata, _) => Ok(metadata),
    }
}

/// Decodes the gain map into `data` as 16-bit codes, turned like the primary
/// image.
fn decode_samples(
    decoder: &mut JpegDecoder<io::Cursor<&[u8]>>,
    orientation: Orientation,
    (stored_width, stored_height): (u32, u32),
    channels: usize,
    data: &mut [u16],
) -> Result<(), Reason> {
    let pixel_map = orientation.pixel_map(stored_width, stored_height);
    read_rows(decoder, |y, row| {
        let (mut index, step) = pixel_map.row_start(0, y, 1);
        for pixel in row.chunks_exact(channels) {
            for (sample, code) in data[index * channels..][..channels].iter_mut().zip(pixel) {
                // 255 becomes 65,535 exactly.
                *sample = u16::from(*code) * 257;
            }
            index = index.wrapping_add_signed(step);
        }
    })
    .map_err(|_| Reason::Malformed)
}

#[cfg(test)]
mod tests;
