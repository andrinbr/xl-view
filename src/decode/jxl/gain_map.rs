//! ISO 21496-1 gain maps stored in JPEG XL `jhgm` boxes.
//!
//! [`CaptureInput`] copies the box out of the bytes the main decoder reads,
//! within a byte budget, because `jxl` buffers the boxes it extracts itself
//! without a limit. [`prepare`] parses the capture and the gain map
//! codestream's header, and leaves the rest to the shared reconstruction.

use std::io::{self, IoSliceMut, Read};

use jxl::api::{
    Endianness, Event, JxlBitstreamInput, JxlColorEncoding, JxlColorProfile, JxlColorType,
    JxlDataFormat, JxlDecoder, JxlDecoderOptions, JxlOutputBuffer, JxlPixelFormat, Orientation,
};

use super::RayonRunner;
use crate::decode::gain_map::{self, BaseImage, Candidate, GainMap, Metadata, Reader};
use crate::decode::{DecodeLimits, GainMapSkipReason, GainMapStatus, Rendition};

const SIGNATURE_BOX_HEADER: [u8; 8] = *b"\0\0\0\x0cJXL ";
const GAIN_MAP_BOX: [u8; 4] = *b"jhgm";
const BROTLI_BOX: [u8; 4] = *b"brob";

type Reason = GainMapSkipReason;

/// The bytes of one `jhgm` box, or of the `brob` box that wraps it.
pub(super) struct Payload {
    data: Vec<u8>,
    compressed: bool,
}

/// What the container scan found.
pub(super) enum Capture {
    /// No complete gain map box was seen.
    None,
    Payload(Payload),
    Skipped(Reason),
}

enum Scan {
    /// Collecting a box header.
    Header,
    /// Inside a box payload. `None` extends to the end of the file.
    Payload(Option<u64>),
    /// A bare codestream, or framing the decoder rejects itself.
    Stopped,
}

enum Found {
    Nothing,
    Capturing(Payload),
    Complete(Payload),
    Skipped(Reason),
}

/// Forwards the main decoder's input unchanged and copies the gain map box
/// out of it.
///
/// `jxl` is not asked for the box, so it skips the payload. Skipping uses the
/// provided [`JxlBitstreamInput::skip`], which reads, so every byte still
/// passes through [`Self::read`].
pub(super) struct CaptureInput<'a, I> {
    inner: &'a mut I,
    scan: Scan,
    /// 8 or 16 header bytes, plus the wrapped type of a `brob` box.
    header: [u8; 20],
    header_len: usize,
    first_box: bool,
    end_of_input: bool,
    limit: usize,
    found: Found,
}

impl<'a, I: JxlBitstreamInput> CaptureInput<'a, I> {
    /// `limit` bounds the capture until [`Self::set_budget`] narrows it.
    pub(super) fn new(inner: &'a mut I, limit: usize) -> Self {
        Self {
            inner,
            scan: Scan::Header,
            header: [0; 20],
            header_len: 0,
            first_box: true,
            end_of_input: false,
            limit,
            found: Found::Nothing,
        }
    }

    /// Applies the exact budget once the base image's size is known. A box
    /// that arrived earlier and exceeds it is discarded.
    pub(super) fn set_budget(&mut self, budget: usize) {
        self.limit = self.limit.min(budget);
        if let Found::Capturing(payload) | Found::Complete(payload) = &self.found
            && payload.data.len() > self.limit
        {
            self.found = Found::Skipped(Reason::TooLarge);
        }
    }

    /// Ends the scan. With `read_to_end`, a gain map box that extends to the
    /// end of the file is read completely first: `jxl` stops reading at such
    /// a box because it did not request it.
    pub(super) fn finish(&mut self, read_to_end: bool) -> io::Result<Capture> {
        let mut buffer = [0_u8; 8192];
        while read_to_end
            && !self.end_of_input
            && matches!(self.scan, Scan::Payload(None))
            && matches!(self.found, Found::Capturing(_))
        {
            match self.read(&mut [IoSliceMut::new(&mut buffer)]) {
                Err(error) if error.kind() == io::ErrorKind::Interrupted => {}
                result => {
                    result?;
                }
            }
        }
        Ok(match std::mem::replace(&mut self.found, Found::Nothing) {
            Found::Complete(payload) => Capture::Payload(payload),
            Found::Capturing(payload)
                if self.end_of_input && matches!(self.scan, Scan::Payload(None)) =>
            {
                Capture::Payload(payload)
            }
            Found::Skipped(reason) => Capture::Skipped(reason),
            Found::Nothing | Found::Capturing(_) => Capture::None,
        })
    }

    fn header_needed(&self) -> usize {
        if self.header_len < 8 {
            return 8;
        }
        let large_size = if self.header[..4] == [0, 0, 0, 1] {
            8
        } else {
            0
        };
        let wrapped_type = if self.header[4..8] == BROTLI_BOX {
            4
        } else {
            0
        };
        8 + large_size + wrapped_type
    }

    fn scan_bytes(&mut self, mut bytes: &[u8]) {
        while !bytes.is_empty() {
            match self.scan {
                Scan::Stopped => return,
                Scan::Header => {
                    let take = (self.header_needed() - self.header_len).min(bytes.len());
                    self.header[self.header_len..self.header_len + take]
                        .copy_from_slice(&bytes[..take]);
                    self.header_len += take;
                    bytes = &bytes[take..];
                    if self.header_len == self.header_needed() {
                        self.begin_box();
                    }
                }
                Scan::Payload(remaining) => {
                    let take = remaining
                        .and_then(|remaining| usize::try_from(remaining).ok())
                        .map_or(bytes.len(), |remaining| remaining.min(bytes.len()));
                    self.capture_bytes(&bytes[..take]);
                    bytes = &bytes[take..];
                    if let Some(remaining) = remaining {
                        self.scan = Scan::Payload(Some(remaining - take as u64));
                        self.end_box_if_complete();
                    }
                }
            }
        }
    }

    fn begin_box(&mut self) {
        let large_size = self.header[..4] == [0, 0, 0, 1];
        let header_size = if large_size { 16 } else { 8 };
        let wrapped = self.header[4..8] == BROTLI_BOX;
        let consumed = header_size + if wrapped { 4 } else { 0 };
        let declared = if large_size {
            u64::from_be_bytes(self.header[8..16].try_into().expect("eight size bytes"))
        } else {
            u64::from(u32::from_be_bytes(
                self.header[..4].try_into().expect("four size bytes"),
            ))
        };
        let type_offset = if wrapped { header_size } else { 4 };
        let box_type: [u8; 4] = self.header[type_offset..type_offset + 4]
            .try_into()
            .expect("four type bytes");
        self.header_len = 0;
        if std::mem::take(&mut self.first_box) && self.header[..8] != SIGNATURE_BOX_HEADER {
            self.scan = Scan::Stopped;
            return;
        }
        let remaining = if declared == 0 {
            None
        } else if let Some(remaining) = declared.checked_sub(consumed as u64) {
            Some(remaining)
        } else {
            self.scan = Scan::Stopped;
            return;
        };
        if box_type == GAIN_MAP_BOX {
            self.begin_capture(remaining, wrapped);
        }
        self.scan = Scan::Payload(remaining);
        self.end_box_if_complete();
    }

    fn begin_capture(&mut self, remaining: Option<u64>, compressed: bool) {
        self.found = if !matches!(self.found, Found::Nothing) {
            // Nothing says which of several gain maps applies.
            Found::Skipped(Reason::Unsupported)
        } else if remaining.is_some_and(|remaining| remaining > self.limit as u64) {
            Found::Skipped(Reason::TooLarge)
        } else {
            Found::Capturing(Payload {
                data: Vec::new(),
                compressed,
            })
        };
    }

    fn capture_bytes(&mut self, bytes: &[u8]) {
        let Found::Capturing(payload) = &mut self.found else {
            return;
        };
        if payload.data.len() + bytes.len() > self.limit {
            self.found = Found::Skipped(Reason::TooLarge);
        } else if payload.data.try_reserve(bytes.len()).is_err() {
            self.found = Found::Skipped(Reason::OutOfMemory);
        } else {
            payload.data.extend_from_slice(bytes);
        }
    }

    fn end_box_if_complete(&mut self) {
        if !matches!(self.scan, Scan::Payload(Some(0))) {
            return;
        }
        self.scan = Scan::Header;
        if matches!(self.found, Found::Capturing(_))
            && let Found::Capturing(payload) = std::mem::replace(&mut self.found, Found::Nothing)
        {
            self.found = Found::Complete(payload);
        }
    }
}

impl<I: JxlBitstreamInput> JxlBitstreamInput for CaptureInput<'_, I> {
    fn available_bytes(&mut self) -> io::Result<usize> {
        self.inner.available_bytes()
    }

    fn read(&mut self, buffers: &mut [IoSliceMut<'_>]) -> io::Result<usize> {
        let count = self.inner.read(buffers)?;
        if count == 0 {
            self.end_of_input |= buffers.iter().any(|buffer| !buffer.is_empty());
            return Ok(0);
        }
        let mut unscanned = count;
        for buffer in buffers.iter() {
            let filled = unscanned.min(buffer.len());
            self.scan_bytes(&buffer[..filled]);
            unscanned -= filled;
            if unscanned == 0 {
                break;
            }
        }
        Ok(count)
    }
}

/// Parses a captured gain map and its codestream's header, and decodes it
/// when `rendition` asks for the image it reconstructs. `budget` bounds the
/// box payload, its decompressed form and the decoded samples together.
pub(super) fn prepare(
    capture: Capture,
    base: &BaseImage,
    animated: bool,
    budget: usize,
    limits: DecodeLimits,
    rendition: &dyn Fn() -> Rendition,
) -> (Option<GainMap>, Option<GainMapStatus>) {
    let payload = match capture {
        Capture::None => return (None, None),
        Capture::Skipped(reason) => return (None, Some(GainMapStatus::NotApplied(reason))),
        Capture::Payload(payload) => payload,
    };
    match reconstruction(payload, base, animated, budget, limits, rendition) {
        Ok((gain_map, status)) => (gain_map, Some(status)),
        Err(reason) => (None, Some(GainMapStatus::NotApplied(reason))),
    }
}

fn reconstruction(
    payload: Payload,
    base: &BaseImage,
    animated: bool,
    budget: usize,
    limits: DecodeLimits,
    rendition: &dyn Fn() -> Rendition,
) -> Result<(Option<GainMap>, GainMapStatus), Reason> {
    if animated {
        return Err(Reason::Unsupported);
    }
    let mut held_bytes = payload.data.len();
    let bundle = if payload.compressed {
        let bundle = decompress_brotli(payload.data.as_slice(), budget.saturating_sub(held_bytes))?;
        held_bytes += bundle.len();
        bundle
    } else {
        payload.data
    };
    let bundle = Bundle::parse(&bundle)?;
    let metadata = Metadata::parse_iso21496(bundle.metadata)?;
    let alternate = if metadata.base_color_space {
        None
    } else {
        bundle.alternate_encoding()?.map(JxlColorProfile::Simple)
    };
    let decoder = MapDecoder::open(bundle.codestream, limits)?;
    let candidate = Candidate {
        metadata,
        alternate,
        width: decoder.width,
        height: decoder.height,
        channels: decoder.channels,
        held_bytes,
    };
    gain_map::reconstruction(candidate, base, budget, rendition, |data| {
        decoder.decode(data)
    })
}

/// Decompresses the Brotli stream of a `brob` box, failing once the output
/// would exceed `limit`. Metadata boxes use it too: jxl's own
/// `JxlAuxBox::data` has no limit, and a few hundred bytes can expand to
/// gigabytes.
pub(super) fn decompress_brotli(compressed: impl Read, limit: usize) -> Result<Vec<u8>, Reason> {
    let mut decoder = brotli_decompressor::Decompressor::new(compressed, 4096);
    let mut output = Vec::new();
    let mut buffer = [0_u8; 8192];
    loop {
        let count = match decoder.read(&mut buffer) {
            Ok(0) => return Ok(output),
            Ok(count) => count,
            Err(error) if error.kind() == io::ErrorKind::Interrupted => continue,
            Err(_) => return Err(Reason::Malformed),
        };
        if output.len() + count > limit {
            return Err(Reason::TooLarge);
        }
        output.try_reserve(count).map_err(|_| Reason::OutOfMemory)?;
        output.extend_from_slice(&buffer[..count]);
    }
}

/// The `jhgm` box payload: version, ISO 21496-1 metadata, the alternate
/// image's color profile, then the gain map codestream.
struct Bundle<'a> {
    metadata: &'a [u8],
    color_encoding: &'a [u8],
    has_icc: bool,
    codestream: &'a [u8],
}

impl<'a> Bundle<'a> {
    fn parse(bytes: &'a [u8]) -> Result<Self, Reason> {
        let mut reader = Reader(bytes);
        if reader.u8()? != 0 {
            return Err(Reason::Unsupported);
        }
        let metadata_len = usize::from(reader.u16()?);
        let metadata = reader.take(metadata_len)?;
        let color_encoding_len = usize::from(reader.u8()?);
        let color_encoding = reader.take(color_encoding_len)?;
        let icc_len = usize::try_from(reader.u32()?).map_err(|_| Reason::Malformed)?;
        let has_icc = !reader.take(icc_len)?.is_empty();
        if reader.0.is_empty() {
            return Err(Reason::Malformed);
        }
        Ok(Self {
            metadata,
            color_encoding,
            has_icc,
            codestream: reader.0,
        })
    }

    /// The alternate image's enumerated encoding, or `None` when it inherits
    /// the base image's. An ICC profile is never decoded: `jxl` allocates the
    /// size it declares, up to 256 MiB, before reading it.
    fn alternate_encoding(&self) -> Result<Option<JxlColorEncoding>, Reason> {
        if self.has_icc {
            return Err(Reason::UnsupportedProfile);
        }
        if self.color_encoding.is_empty() {
            return Ok(None);
        }
        match JxlColorProfile::from_raw_bytes(self.color_encoding, &[]) {
            Ok(JxlColorProfile::Simple(encoding @ JxlColorEncoding::RgbColorSpace { .. })) => {
                Ok(Some(encoding))
            }
            Ok(_) => Err(Reason::UnsupportedProfile),
            Err(_) => Err(Reason::Malformed),
        }
    }
}

fn decoder_reason(error: &jxl::error::Error) -> Reason {
    match error {
        jxl::error::Error::OutOfMemory(..) | jxl::error::Error::ImageOutOfMemory(..) => {
            Reason::OutOfMemory
        }
        jxl::error::Error::ImageSizeTooLarge(..) => Reason::TooLarge,
        _ => Reason::Malformed,
    }
}

// The codestream is complete in memory, so a request for more input means truncation.
fn advance(
    decoder: &mut JxlDecoder,
    input: &mut &[u8],
    buffers: Option<&mut [JxlOutputBuffer<'_>]>,
) -> Result<Event, Reason> {
    match decoder
        .process(input, buffers, Some(&mut RayonRunner))
        .map_err(|error| decoder_reason(&error))?
    {
        Event::NeedMoreInput { .. } => Err(Reason::Malformed),
        event => Ok(event),
    }
}

/// A gain map codestream whose header passed every check.
struct MapDecoder<'a> {
    decoder: JxlDecoder,
    input: &'a [u8],
    width: usize,
    height: usize,
    channels: usize,
}

impl<'a> MapDecoder<'a> {
    fn open(codestream: &'a [u8], limits: DecodeLimits) -> Result<Self, Reason> {
        let mut options = JxlDecoderOptions::default();
        // Also bounds frames inside the codestream, which the storage check
        // on the image size does not cover.
        options.sample_limit = Some(limits.memory_ceiling_bytes / size_of::<f32>());
        let mut decoder = JxlDecoder::new(options);
        let mut input = codestream;
        if advance(&mut decoder, &mut input, None)? != Event::BasicInfo {
            return Err(Reason::Malformed);
        }
        let info = decoder.basic_info().ok_or(Reason::Malformed)?;
        let (width, height) = info.size;
        if info.orientation != Orientation::Identity
            || info.animation.is_some()
            || !info.extra_channels.is_empty()
        {
            return Err(Reason::Unsupported);
        }
        let channels = match decoder
            .embedded_color_profile()
            .map(JxlColorProfile::channels)
        {
            Some(1) => 1,
            Some(3) => 3,
            _ => return Err(Reason::UnsupportedProfile),
        };
        decoder
            .set_pixel_format(JxlPixelFormat {
                color_type: if channels == 1 {
                    JxlColorType::Grayscale
                } else {
                    JxlColorType::Rgb
                },
                color_data_format: Some(JxlDataFormat::U16 {
                    endianness: Endianness::native(),
                    bit_depth: 16,
                }),
                extra_channel_format: Vec::new(),
            })
            .map_err(|error| decoder_reason(&error))?;
        // Samples are gains, not colors, and are used exactly as encoded. A
        // conversion to another output profile would change them.
        if decoder.output_color_profile() != decoder.embedded_color_profile() {
            return Err(Reason::UnsupportedProfile);
        }
        if width == 0 || height == 0 {
            return Err(Reason::Malformed);
        }
        Ok(Self {
            decoder,
            input,
            width,
            height,
            channels,
        })
    }

    /// Decodes the samples into `data`, which holds exactly as many.
    fn decode(mut self, data: &mut [u16]) -> Result<(), Reason> {
        if advance(&mut self.decoder, &mut self.input, None)? != Event::FrameHeader {
            return Err(Reason::Malformed);
        }
        let mut buffers = [JxlOutputBuffer::new(
            bytemuck::cast_slice_mut(data),
            self.height,
            self.width * self.channels * size_of::<u16>(),
        )];
        match advance(&mut self.decoder, &mut self.input, Some(&mut buffers))? {
            Event::FrameComplete { .. } => Ok(()),
            _ => Err(Reason::Malformed),
        }
    }
}

#[cfg(test)]
mod tests;
