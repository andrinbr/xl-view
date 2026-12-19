//! Memory-limited, asynchronous JPEG XL decoding.
//!
//! The module boundary is one oriented canonical tile store in linear-light
//! BT.2020. Every image is decoded to one contiguous in-memory row-major
//! premultiplied RGBA16F buffer plus a bounded straight-alpha whole-image
//! preview. Images without an alpha channel store RGB16F instead, and readers
//! add the alpha of 1.
//! `jxl` applies orientation and writes directly into that allocation.
//! Bounded worker-local scratch converts its actual output profile through
//! `moxcms`, samples the straight-alpha preview, and overwrites the allocation.
//! PQ and HLG are linearized before gamut conversion. PQ becomes absolute
//! luminance and HLG receives the source OOTF driven by its intensity target.
//! Linear sources resolve their nits per unit from the intensity target,
//! using peak source luminance for non-XYB floats with a non-default target.
//! All are normalized so working-space `1.0` represents xl-view's fixed
//! 203-nit HDR reference white. SDR remains relative, with encoded white mapped to
//! working-space `1.0`.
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
//! Multi-frame animations stop after the first displayable frame. Complete
//! EXIF/XMP collected by that point is retained, so later metadata may be absent.
//!
//! An ISO 21496-1 gain map in a `jhgm` box reconstructs the HDR image from an
//! SDR base image, or the SDR image from an HDR base image. A [`Rendition`]
//! selects which of the two a decode produces.

use std::io;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::SystemTime;

use half::prelude::{HalfBitsSliceExt, HalfFloatSliceExt};

mod coordinator;
mod gain_map;
mod jxl;

use crate::metadata::{ExifMetadata, XmpMetadata};
use crate::units::{mib_to_bytes, usize_from_u32};

pub use crate::color::SourceDynamicRange;
pub use coordinator::{DecodeCompletion, DecodeCoordinator, DecodePurpose, DecodeQueueDisposition};
pub use jxl::{decode_file, decode_memory, decode_memory_with_rendition};

pub const TILE_SIZE: u32 = 512;
// Eight source pixels preserve one filtering texel through three tile mip
// levels. More deeply minified views continue sampling the coarse preview.
pub const TILE_GUTTER: u32 = 8;
/// Size of one canonical premultiplied RGBA16F pixel, as tiles are read.
pub const CANONICAL_BYTES_PER_PIXEL: usize = size_of::<CanonicalPixel>();
/// Largest finite f16, the range of the canonical pixel format.
pub const MAX_FINITE_F16: f32 = half::f16::MAX.to_f32_const();
pub const HALF_CONVERSION_CHUNK_SAMPLES: usize = 1024;
pub const HISTOGRAM_BINS: usize = 125;
pub const HISTOGRAM_BINS_PER_STOP: usize = 8;
/// The first bin above HDR reference white, ten stops above the start of the
/// axis.
pub const HISTOGRAM_REFERENCE_WHITE_BIN: usize = 10 * HISTOGRAM_BINS_PER_STOP;
/// Counts an image's visible pixels by their largest color channel, the value
/// that the source peak is measured from. The bins lie on a log2 axis from 0.2
/// nits to the bin of PQ's 10,000 nits. A bin includes its upper edge, so SDR
/// white counts below reference white. The first and the last bin also count
/// the pixels beyond the axis.
pub type Histogram = [u64; HISTOGRAM_BINS];
// u16 gives the decoder's f16 output its required alignment without unsafe code.
type CanonicalPixel = [u16; 4];
type CoarsePixel = [f32; 4];

#[derive(Clone, Debug, Eq, Hash, PartialEq)]
pub struct ImageKey {
    pub normalized_path: PathBuf,
    pub source_len: u64,
    pub source_modified: SystemTime,
}

impl ImageKey {
    /// Resolves the filesystem identity of an image.
    ///
    /// # Errors
    ///
    /// Returns an error when the path cannot be normalized or its metadata
    /// cannot be inspected.
    pub fn from_path(path: &Path) -> Result<Self, DecodeError> {
        let normalized_path =
            std::fs::canonicalize(path).map_err(|source| DecodeError::SourceMetadata {
                path: path.to_owned(),
                source,
            })?;
        let metadata =
            std::fs::metadata(&normalized_path).map_err(|source| DecodeError::SourceMetadata {
                path: normalized_path.clone(),
                source,
            })?;
        let source_modified =
            metadata
                .modified()
                .map_err(|source| DecodeError::SourceMetadata {
                    path: normalized_path.clone(),
                    source,
                })?;
        Ok(Self {
            normalized_path,
            source_len: metadata.len(),
            source_modified,
        })
    }
}

/// Limits applied before and during decoding.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub struct DecodeLimits {
    /// Ceiling for application-owned decoded storage plus conversion scratch.
    /// Also determines a decoder sample limit (assuming four bytes per sample),
    /// which bounds dimensions but does not account for decoder allocations.
    /// Also caps the raw payload read for an EOF-sized metadata box.
    ///
    /// This is not a process-wide peak-memory limit.
    pub memory_ceiling_bytes: usize,
}

impl DecodeLimits {
    /// Computes a ceiling using three quarters of the supplied total RAM.
    #[must_use]
    pub fn from_total_memory_bytes(total_memory_bytes: u64) -> Self {
        let bytes = total_memory_bytes / 4 * 3;
        Self {
            memory_ceiling_bytes: usize::try_from(bytes).unwrap_or(usize::MAX),
        }
    }

    /// Constructs decode limits with a custom per-category memory ceiling.
    ///
    /// The ceiling bounds decoded storage and raw trailing metadata, and
    /// determines the decoder sample limit. It is not an exact decoder allocation
    /// budget. The viewer uses [`Self::from_total_memory_bytes`]. This constructor
    /// remains useful for tests that need a small deterministic ceiling.
    #[must_use]
    pub fn from_memory_ceiling_mib(memory_ceiling_mib: u64) -> Self {
        let bytes_u64 = mib_to_bytes(memory_ceiling_mib);
        let bytes = usize::try_from(bytes_u64).unwrap_or(usize::MAX);
        Self {
            memory_ceiling_bytes: bytes,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ToneMappingMetadata {
    pub intensity_target_nits: f32,
}

#[derive(Clone, Debug, Eq, PartialEq)]
pub enum SourceColorEncoding {
    Enumerated {
        color_space: String,
        white_point: String,
        /// `None` for grayscale, which has no RGB primaries.
        primaries: Option<String>,
        transfer_function: String,
    },
    Icc {
        color_space: String,
        /// The profile's own name, which only its author vouches for.
        description: Option<String>,
        profile_bytes: usize,
    },
}

#[derive(Clone, Debug, PartialEq)]
pub struct ImageMetadata {
    pub color_encoding: SourceColorEncoding,
    pub tone_mapping: ToneMappingMetadata,
    pub exif: Option<ExifMetadata>,
    pub xmp: Option<XmpMetadata>,
}

#[derive(Debug)]
pub struct DecodedTileStore {
    /// Row-major canonical f16 bits.
    samples: Vec<u16>,
    /// Samples per pixel. 3 for opaque images, 4 with alpha.
    channels: usize,
    width: u32,
    height: u32,
    coarse_width: u32,
    coarse_height: u32,
    coarse_downsample: u32,
    coarse_pixels: Vec<CoarsePixel>,
}

impl DecodedTileStore {
    #[must_use]
    pub fn coarse_dimensions(&self) -> (u32, u32) {
        (self.coarse_width, self.coarse_height)
    }

    #[must_use]
    pub fn coarse_downsample(&self) -> u32 {
        self.coarse_downsample
    }

    #[must_use]
    pub fn coarse_pixels(&self) -> &[f32] {
        self.coarse_pixels.as_flattened()
    }

    #[must_use]
    pub fn dimensions(&self) -> (u32, u32) {
        (self.width, self.height)
    }

    /// Decodes part of one canonical premultiplied RGBA16F row into `f32`
    /// working values.
    ///
    /// The destination length selects the range width and must contain exactly
    /// four samples per requested source pixel.
    ///
    /// # Errors
    ///
    /// Returns an error when the row or selected column range is outside the
    /// image, or when the destination length is not a multiple of four.
    pub fn read_canonical_row_range_rgba_f32(
        &self,
        row: u32,
        start_column: u32,
        destination: &mut [f32],
    ) -> Result<(), io::Error> {
        if row >= self.height {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "canonical row is outside the decoded image",
            ));
        }
        if !destination.len().is_multiple_of(4) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "canonical row range needs four destination samples per pixel",
            ));
        }
        let range_width = u32::try_from(destination.len() / 4)
            .map_err(|_| io::Error::other("canonical row range width is not representable"))?;
        let end_column = start_column
            .checked_add(range_width)
            .ok_or_else(|| io::Error::other("canonical row range overflowed"))?;
        if end_column > self.width {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "canonical row range is outside the decoded image",
            ));
        }
        let row_start = usize_from_u32(row)
            .checked_mul(usize_from_u32(self.width))
            .ok_or_else(|| io::Error::other("canonical row offset overflowed"))?;
        let range_start = usize_from_u32(start_column)
            .checked_add(row_start)
            .ok_or_else(|| io::Error::other("canonical row range offset overflowed"))?;
        let range_end = range_start
            .checked_add(usize_from_u32(range_width))
            .ok_or_else(|| io::Error::other("canonical row end overflowed"))?;
        let source = self
            .samples
            .get(range_start * self.channels..range_end * self.channels)
            .ok_or_else(|| io::Error::other("canonical row storage is incomplete"))?;
        let mut scratch = [0.0; HALF_CONVERSION_CHUNK_SAMPLES];
        for (encoded, rgba) in source
            .chunks(HALF_CONVERSION_CHUNK_SAMPLES / 4 * self.channels)
            .zip(destination.chunks_mut(HALF_CONVERSION_CHUNK_SAMPLES))
        {
            let encoded = encoded.reinterpret_cast::<half::f16>();
            if self.channels == 4 {
                encoded.convert_to_f32_slice(rgba);
                continue;
            }
            // Converting whole slices uses SIMD, so alpha is added afterwards.
            let rgb = &mut scratch[..encoded.len()];
            encoded.convert_to_f32_slice(rgb);
            for (rgba, rgb) in rgba
                .as_chunks_mut::<4>()
                .0
                .iter_mut()
                .zip(rgb.as_chunks::<3>().0)
            {
                *rgba = [rgb[0], rgb[1], rgb[2], 1.0];
            }
        }
        Ok(())
    }

    /// Size of one stored pixel, which has no alpha in opaque images.
    #[must_use]
    pub fn stored_bytes_per_pixel(&self) -> usize {
        self.channels * size_of::<u16>()
    }

    #[must_use]
    pub fn memory_cost_bytes(&self) -> usize {
        size_of_val(self.samples.as_slice())
            .saturating_add(size_of_val(self.coarse_pixels.as_slice()))
    }

    #[must_use]
    pub fn tile_columns(&self) -> u32 {
        self.width.div_ceil(TILE_SIZE)
    }

    #[must_use]
    pub fn tile_rows(&self) -> u32 {
        self.height.div_ceil(TILE_SIZE)
    }

    /// Reads one fixed-size tile with clamped filtering gutters.
    ///
    /// # Errors
    ///
    /// Returns an error if the requested coordinate is outside the image or
    /// the tile allocation size overflows.
    ///
    /// # Panics
    ///
    /// Panics only if a `u32` tile dimension cannot fit `usize`, which cannot
    /// occur on targets with at least 32-bit pointers.
    pub fn read_tile_rgba16f(&self, tile_x: u32, tile_y: u32) -> Result<Vec<u8>, io::Error> {
        if tile_x >= self.tile_columns() || tile_y >= self.tile_rows() {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                "tile coordinate is outside the decoded image",
            ));
        }

        let extent = TILE_SIZE + TILE_GUTTER * 2;
        let extent_usize = usize_from_u32(extent);
        let row_bytes = extent_usize
            .checked_mul(CANONICAL_BYTES_PER_PIXEL)
            .ok_or_else(|| io::Error::other("tile row size overflowed"))?;
        let mut output = vec![
            0_u8;
            row_bytes
                .checked_mul(extent_usize)
                .ok_or_else(|| io::Error::other("tile size overflowed"))?
        ];
        let origin_x = tile_x * TILE_SIZE;
        let origin_y = tile_y * TILE_SIZE;
        let row_samples = usize_from_u32(self.width) * self.channels;

        for output_y in 0..extent {
            let source_y = origin_y
                .saturating_add(output_y)
                .saturating_sub(TILE_GUTTER)
                .min(self.height - 1);
            let source_row = &self.samples[usize_from_u32(source_y) * row_samples..][..row_samples];
            let destination_row = &mut output[usize_from_u32(output_y) * row_bytes..][..row_bytes];
            let destination_pixels = destination_row
                .as_chunks_mut::<CANONICAL_BYTES_PER_PIXEL>()
                .0;
            for (output_x, destination) in (0..extent).zip(destination_pixels) {
                let source_x = origin_x
                    .saturating_add(output_x)
                    .saturating_sub(TILE_GUTTER)
                    .min(self.width - 1);
                let pixel =
                    &source_row[usize_from_u32(source_x) * self.channels..][..self.channels];
                let alpha = pixel.get(3).copied().unwrap_or(half::f16::ONE.to_bits());
                *destination =
                    bytemuck::cast([pixel[0], pixel[1], pixel[2], alpha].map(u16::to_le));
            }
        }
        Ok(output)
    }
}

/// Absolute luminance of linear source value 1.0, before CMS.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct LinearUnit {
    pub nits: f32,
    /// The default intensity target leaves samples uncalibrated, so `nits` is
    /// HDR reference white by assumption.
    pub assumed: bool,
}

/// Which image of a gain map file a decode produces. Either one can be the
/// base image, and the gain map reconstructs the other one from it.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Rendition {
    /// The HDR image.
    Hdr,
    /// The SDR image.
    Sdr,
}

impl std::fmt::Display for Rendition {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(match self {
            Self::Hdr => "HDR",
            Self::Sdr => "SDR",
        })
    }
}

/// What a decode did with the file's gain map.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum GainMapStatus {
    /// The gain map reconstructed the other rendition from the base image.
    Applied {
        /// The rendition of the base image.
        base: Rendition,
        /// Headroom of the reconstructed image above reference white.
        headroom_stops: f32,
    },
    /// A usable gain map was left out because the base image's rendition was
    /// requested.
    Available {
        /// The rendition of the base image.
        base: Rendition,
    },
    /// The gain map cannot be used, and the base image is shown for every rendition.
    NotApplied(GainMapSkipReason),
}

impl GainMapStatus {
    /// Whether decoding again for `rendition` would produce the other image.
    #[must_use]
    pub fn differs_for(self, rendition: Rendition) -> bool {
        match self {
            // The reconstructed image is shown, so only the base image's own
            // rendition needs another decode.
            Self::Applied { base, .. } => rendition == base,
            Self::Available { base } => rendition != base,
            Self::NotApplied(_) => false,
        }
    }
}

/// Why a gain map was not applied.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum GainMapSkipReason {
    /// Both images have the same headroom.
    NoHeadroom,
    /// The gain map exceeds the memory left beside the base image.
    TooLarge,
    /// The box, its metadata or the gain map image cannot be decoded.
    Malformed,
    /// A valid feature that is not implemented, such as a rotated image.
    Unsupported,
    /// The base image or the gain map uses a color profile without known primaries.
    UnsupportedProfile,
    /// An allocation failed. A later decode may succeed.
    OutOfMemory,
}

impl std::fmt::Display for GainMapSkipReason {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        formatter.write_str(match self {
            Self::NoHeadroom => "equal headrooms",
            Self::TooLarge => "over budget",
            Self::Malformed => "invalid data",
            Self::Unsupported => "unsupported",
            Self::UnsupportedProfile => "unsupported profile",
            Self::OutOfMemory => "out of memory",
        })
    }
}

#[derive(Debug)]
pub struct DecodedImage {
    pub store: Arc<DecodedTileStore>,
    pub width: u32,
    pub height: u32,
    pub source_dynamic_range: SourceDynamicRange,
    /// Peak used for presentation: measured from visible pixels for PQ, HLG,
    /// linear and gain map reconstructed HDR images, and HDR reference white
    /// for SDR images, also for the SDR image of an HDR base.
    /// The measurement leaves out the brightest histogram bins while they hold
    /// no more than 0.01% of the visible pixels, so it is the exact maximum
    /// when no bin is left out. Pixels left out and brighter than the display
    /// clip. The peak is never below HDR reference white or above 10,000 nits.
    pub source_peak: crate::color::SourceIntensityTarget,
    /// Measured for every source, also for SDR ones.
    pub histogram: Histogram,
    /// Header intensity target after the invalid-value fallback. PQ and HLG
    /// decode relative to it, but it only bounds their content.
    pub intensity_target: crate::color::SourceIntensityTarget,
    /// Calibration of linear source samples.
    pub linear_unit: Option<LinearUnit>,
    /// Whether the source supports an HDR claim. PQ and HLG need a target above
    /// HDR reference white. Linear sources need a measured peak above it, and
    /// not XYB with the default target, where codec overshoot alone can produce
    /// such a peak. An image that a gain map reconstructs needs a reconstructed
    /// peak above it, whatever the base transfer, and the SDR image of an HDR
    /// base never makes one. Both peaks are the source peak, so the brightest
    /// 0.01% of the pixels alone do not make an HDR claim.
    pub hdr_source: bool,
    /// `None` when the file has no gain map.
    pub gain_map: Option<GainMapStatus>,
    pub metadata: ImageMetadata,
    pub memory_cost_bytes: usize,
}

#[derive(Debug, thiserror::Error)]
pub enum DecodeError {
    #[error("failed to inspect JPEG XL source {path}: {source}")]
    SourceMetadata {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("failed to read JPEG XL source {path}: {source}")]
    Read {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
    #[error("JPEG XL source changed while it was being opened: {path}")]
    SourceChanged { path: PathBuf },
    #[error("invalid or unsupported JPEG XL data: {0}")]
    Decoder(#[from] Box<dyn std::error::Error + Send + Sync + 'static>),
    #[error("JPEG XL decoder sample or allocation limit exceeded ({limit} byte budget)")]
    DecoderMemoryLimit { limit: usize },
    #[error("invalid image dimensions {width}x{height}")]
    InvalidDimensions { width: u32, height: u32 },
    #[error(
        "decoded image and conversion scratch need {required} bytes. The memory limit is {limit} bytes"
    )]
    OutputMemoryLimit { required: u64, limit: u64 },
    #[error(
        "decoded prefetch needs {required} bytes but only {available} cache bytes are available"
    )]
    PrefetchTooLarge { required: u64, available: u64 },
    #[error("failed to reserve {required} bytes for the decoded image: {source}")]
    OutputAllocation {
        required: usize,
        #[source]
        source: std::collections::TryReserveError,
    },
    #[error("failed to reserve {required} bytes for decode scratch: {source}")]
    ScratchAllocation {
        required: usize,
        #[source]
        source: std::collections::TryReserveError,
    },
    #[error("image size arithmetic overflowed")]
    SizeOverflow,
    #[error("unsupported JPEG XL extra channel: {0}")]
    UnsupportedExtraChannel(String),
    #[error(
        "associated alpha is unsupported for XYB with an ICC profile, non-D65 grayscale, or PQ/HLG"
    )]
    UnsupportedAssociatedAlphaEncoding,
    #[error("color conversion produced a non-finite 16-bit float sample")]
    NonFiniteOutput,
    #[error("unsupported color profile: {0}")]
    UnsupportedColorProfile(String),
    #[error("decode coordinator stopped before completing the request")]
    Canceled,
}

pub type DecodeResult = Result<Arc<DecodedImage>, DecodeError>;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::test_utils::{TestTempDir, fixture_path};

    #[test]
    fn ceiling_conversion_saturates_safely() {
        let limits = DecodeLimits::from_memory_ceiling_mib(u64::MAX);
        assert_eq!(limits.memory_ceiling_bytes, usize::MAX);
    }

    #[test]
    fn automatic_memory_ceiling_is_three_quarters_of_system_memory() {
        use crate::units::BYTES_PER_GIB;

        assert_eq!(
            DecodeLimits::from_total_memory_bytes(8 * BYTES_PER_GIB).memory_ceiling_bytes,
            usize::try_from(6 * BYTES_PER_GIB).unwrap()
        );
        assert_eq!(
            DecodeLimits::from_total_memory_bytes(0).memory_ceiling_bytes,
            0
        );
    }

    fn tile_store(width: u32, height: u32, channels: usize, samples: Vec<u16>) -> DecodedTileStore {
        DecodedTileStore {
            samples,
            channels,
            width,
            height,
            coarse_width: 1,
            coarse_height: 1,
            coarse_downsample: 1,
            coarse_pixels: vec![[0.0; 4]],
        }
    }

    #[test]
    fn opaque_stores_read_like_rgba_with_alpha_one() {
        // Rows cross the 256-pixel conversion batches and end in a partial one.
        let (width, height) = (600_u32, 3_u32);
        let rgb: Vec<[u16; 3]> = (0..1_800_u16).map(|i| [i, i + 5_000, i + 10_000]).collect();
        let rgba = rgb
            .iter()
            .map(|&[red, green, blue]| [red, green, blue, half::f16::ONE.to_bits()])
            .collect::<Vec<_>>()
            .into_flattened();
        let opaque = tile_store(width, height, 3, rgb.into_flattened());
        let rgba = tile_store(width, height, 4, rgba);
        for tile_x in 0..2 {
            assert_eq!(
                opaque.read_tile_rgba16f(tile_x, 0).unwrap(),
                rgba.read_tile_rgba16f(tile_x, 0).unwrap()
            );
        }
        let read_row = |store: &DecodedTileStore| {
            let mut row = vec![0.0; 597 * 4];
            store
                .read_canonical_row_range_rgba_f32(2, 3, &mut row)
                .unwrap();
            row
        };
        assert_eq!(read_row(&opaque), read_row(&rgba));
    }

    #[test]
    fn canonical_row_ranges_decode_only_selected_columns() {
        let pixels = (0..6_u16)
            .map(|pixel| {
                [f32::from(pixel), 0.25, 0.5, 1.0]
                    .map(half::f16::from_f32)
                    .map(half::f16::to_bits)
            })
            .collect::<Vec<_>>();
        let store = tile_store(3, 2, 4, pixels.into_flattened());
        let mut selected = [0.0; 8];
        store
            .read_canonical_row_range_rgba_f32(1, 1, &mut selected)
            .unwrap();
        assert_eq!(&selected[..4], &[4.0, 0.25, 0.5, 1.0]);
        assert_eq!(&selected[4..], &[5.0, 0.25, 0.5, 1.0]);
        assert!(
            store
                .read_canonical_row_range_rgba_f32(1, 2, &mut selected)
                .is_err()
        );
    }

    #[test]
    fn canonical_row_conversion_handles_full_batches_and_tail() {
        let width = 257;
        let sample_count = usize::try_from(width).unwrap() * 4;
        let half_bits = (0..sample_count)
            .map(|index| u16::try_from(index * 61 % 0x7bff).unwrap())
            .collect::<Vec<_>>();
        let store = tile_store(width, 1, 4, half_bits.clone());
        let mut actual = vec![0.0; sample_count];

        store
            .read_canonical_row_range_rgba_f32(0, 0, &mut actual)
            .unwrap();

        for (bits, actual) in half_bits.into_iter().zip(actual) {
            assert_eq!(
                actual.to_bits(),
                half::f16::from_bits(bits).to_f32().to_bits()
            );
        }
    }

    #[test]
    fn image_key_includes_file_identity() {
        let mut bytes = std::fs::read(fixture_path("test_pattern-sRGB.jxl")).unwrap();
        let directory = TestTempDir::new("xl-view-image-key");
        let path = directory.path().join("image.jxl");
        std::fs::write(&path, &bytes).unwrap();

        let original = ImageKey::from_path(&path).unwrap();

        bytes.push(0);
        std::fs::write(&path, bytes).unwrap();
        assert!(matches!(
            jxl::decode_file_for_key(
                &original,
                DecodeLimits::from_memory_ceiling_mib(64),
                None,
                &|| Rendition::Hdr,
            ),
            Err(DecodeError::SourceChanged { .. })
        ));
    }
}
