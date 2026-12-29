//! The codec-independent half of decoding.
//!
//! A codec reads its header into a [`SourceHeader`]. [`SourceHeader::prepare`]
//! rejects unsupported color and oversized images before any pixel is decoded,
//! and allocates the one canonical buffer. The codec decodes its oriented
//! samples into that buffer, in the encoding of its profile, and
//! [`Prepared::finish`] converts them in place to the canonical store.

use std::ops::RangeInclusive;
use std::sync::Arc;

use jxl::api::{
    JxlColorEncoding, JxlColorProfile, JxlPrimaries, JxlTransferFunction, JxlWhitePoint,
    RenderingIntent,
};
use moxcms::{
    BarycentricWeightScale, ColorProfile, DataColorSpace, Layout, ProfileText,
    TransformF32Executor, TransformOptions,
};
use rayon::prelude::*;

use crate::color::{
    BT2020_LUMA_F32, HDR_REFERENCE_WHITE_NITS, PQ_PEAK_NITS, SourceDynamicRange,
    SourceIntensityTarget, hlg_inverse_oetf, hlg_system_gamma, pq_eotf,
};
use crate::metadata::normalize_text;
use crate::units::{mib_to_bytes, mib_to_usize_bytes, u64_from_usize, usize_from_u32};

use super::cmyk::{CmykConverter, DEFAULT_PROFILE};
use super::gain_map::GainMap;
use super::rows::{Orientation, PixelMap, RowSamples, RowWriter};
use super::{
    CANONICAL_BYTES_PER_PIXEL, CoarsePixel, DecodeError, DecodeLimits, DecodeResult, DecodedImage,
    DecodedTileStore, GainMapStatus, HISTOGRAM_BINS, HISTOGRAM_BINS_PER_STOP,
    HISTOGRAM_REFERENCE_WHITE_BIN, Histogram, ImageMetadata, LinearUnit, MAX_FINITE_F16,
    SourceColorEncoding,
};

/// What a codec knows about its image before it decodes the pixels.
pub(super) struct SourceHeader<'a> {
    /// The size of the image as the codec writes it.
    pub(super) width: u32,
    pub(super) height: u32,
    /// How the written image turns into the displayed one.
    pub(super) orientation: Orientation,
    /// `None` for an opaque image, which is stored without alpha.
    pub(super) alpha: Option<AlphaMode>,
    /// The encoding of the samples the codec writes.
    pub(super) profile: &'a JxlColorProfile,
    /// Whether the codec writes CMYK inks.
    pub(super) cmyk: bool,
    pub(super) samples: SampleFormat,
    pub(super) calibration: SourceCalibration,
    /// Whether samples outside [0, 1] in their own encoding are lossy
    /// overshoot rather than color.
    pub(super) clamp_to_nominal_range: bool,
    /// The intensity target the file declares, for the info panel.
    pub(super) declared_target: Option<SourceIntensityTarget>,
}

/// How a codec stores its samples before conversion.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum SampleFormat {
    /// f16 bits, which may leave the nominal range.
    F16,
    /// Integer codes with 65,535 as the nominal maximum. A 16-bit source keeps
    /// its full precision until linearization.
    Unorm16,
    /// Integer codes with black at 4,096 and white at 60,160, the narrow range
    /// of 16-bit video. Color beyond them is signal, as PNG-3 recommends. Alpha
    /// stays full range.
    Narrow16,
}

impl SampleFormat {
    /// The nominal value of a color sample.
    fn value(self, bits: u16) -> f32 {
        match self {
            Self::F16 => half::f16::from_bits(bits).to_f32(),
            Self::Unorm16 => f32::from(bits) / f32::from(u16::MAX),
            Self::Narrow16 => (f32::from(bits) - 4_096.0) / 56_064.0,
        }
    }

    fn alpha(self, bits: u16) -> f32 {
        match self {
            Self::Narrow16 => Self::Unorm16.value(bits),
            format => format.value(bits),
        }
    }
}

impl SourceHeader<'_> {
    /// Rejects unsupported color and images beyond the limits, then allocates
    /// the canonical buffer the codec decodes into.
    pub(super) fn prepare(
        self,
        limits: DecodeLimits,
        maximum_retained_bytes: Option<u64>,
    ) -> Result<Prepared, DecodeError> {
        let (width, height) = self.orientation.oriented_size(self.width, self.height);
        validate_dimensions(width, height)?;
        let channels = if self.alpha.is_some() { 4 } else { 3 };
        let image_bytes =
            validate_image_memory(width, height, channels, limits, maximum_retained_bytes)?;
        let cmyk = self
            .cmyk
            .then(|| CmykConverter::new(self.profile))
            .transpose()?;
        // CMYK rows reach the buffer in the working space already, where values
        // outside [0, 1] are color.
        let working = working_profile();
        let (profile, samples, clamp_to_nominal_range) = if cmyk.is_some() {
            (&working, SampleFormat::F16, false)
        } else {
            (self.profile, self.samples, self.clamp_to_nominal_range)
        };
        let mut conversion = ColorConversion::new(
            profile,
            self.alpha.unwrap_or(AlphaMode::Straight),
            self.calibration.dynamic_range,
            self.calibration.intensity,
        )?;
        conversion.samples = samples;
        conversion.clamp_to_nominal_range = clamp_to_nominal_range;
        let samples = allocate_vec::<u16>(checked_pixel_count(width, height)? * channels, true)?;
        let budget_left = u64_from_usize(limits.memory_ceiling_bytes).saturating_sub(image_bytes);
        Ok(Prepared {
            width,
            height,
            pixel_map: self.orientation.pixel_map(self.width, self.height),
            channels,
            conversion,
            cmyk,
            calibration: self.calibration,
            declared_target: self.declared_target,
            samples,
            budget_left: usize::try_from(budget_left).unwrap_or(usize::MAX),
        })
    }
}

/// An image whose header passed the limits, with its canonical buffer.
pub(super) struct Prepared {
    width: u32,
    height: u32,
    pixel_map: PixelMap,
    channels: usize,
    conversion: ColorConversion,
    cmyk: Option<CmykConverter>,
    calibration: SourceCalibration,
    declared_target: Option<SourceIntensityTarget>,
    samples: Vec<u16>,
    budget_left: usize,
}

impl Prepared {
    /// Samples per pixel: 3 for opaque images, 4 with alpha.
    pub(super) fn channels(&self) -> usize {
        self.channels
    }

    /// The row-major buffer, for a codec that writes displayed pixels itself.
    pub(super) fn samples_mut(&mut self) -> &mut [u16] {
        &mut self.samples
    }

    /// Converts CMYK inks to the working space, for a codec that writes
    /// displayed pixels itself and decodes `black` to a plane of its own. Does
    /// nothing for other images.
    pub(super) fn convert_inks(&mut self, black: &[u16]) {
        if let Some(cmyk) = &self.cmyk {
            cmyk.convert_in_place(&mut self.samples, self.channels, black);
        }
    }

    /// The writer for a codec that decodes stored rows.
    pub(super) fn rows(&mut self, layout: RowSamples) -> RowWriter<'_> {
        RowWriter::new(
            &mut self.samples,
            self.pixel_map,
            layout,
            self.conversion.gray,
            self.channels == 4,
            self.conversion.samples == SampleFormat::Narrow16,
            self.cmyk.as_ref(),
        )
    }

    /// What the image and its conversion scratch leave of the memory ceiling.
    pub(super) fn budget_left(&self) -> usize {
        self.budget_left
    }

    /// Converts the decoded samples in place to the canonical store.
    pub(super) fn finish(
        self,
        metadata: ImageMetadata,
        gain_map: Option<&GainMap>,
        gain_map_status: Option<GainMapStatus>,
    ) -> DecodeResult {
        let calibrated = calibrate_and_convert(
            self.samples,
            self.width,
            self.height,
            self.channels,
            self.conversion,
            self.calibration,
            gain_map,
        )?;
        let memory_cost_bytes = calibrated.store.memory_cost_bytes();
        Ok(Arc::new(DecodedImage {
            store: Arc::new(calibrated.store),
            width: self.width,
            height: self.height,
            source_dynamic_range: self.calibration.dynamic_range,
            source_peak: calibrated.source_peak,
            histogram: calibrated.histogram,
            intensity_target: self.declared_target,
            linear_unit: calibrated.linear_unit,
            hdr_source: calibrated.hdr_source,
            gain_map: gain_map_status,
            metadata,
            memory_cost_bytes,
        }))
    }
}

const CHUNK_PIXELS: usize = 65_536;
const MAX_SCRATCH_BYTES: usize = mib_to_usize_bytes(32);
const MAX_COARSE_BYTES: u64 = mib_to_bytes(64);
const MAX_COARSE_DIMENSION: u32 = 4_096;
// jxl clamps converted HLG output to this range before f16 storage.
const HLG_SIGNAL_MIN: f32 = half::f16::from_f32_const(-0.074).to_f32_const();
const HLG_SIGNAL_MAX: f32 = half::f16::from_f32_const(1.1).to_f32_const();
// Up to this alpha, lossy linear XYB pixels count toward the peak and the
// histogram with their premultiplied color. Files encoded at cjxl distances
// 1 and 3 needed no more.
const NOISY_XYB_ALPHA: f32 = 0.1;
// Conversion input and output: two RGB buffers. A `SampleTable` is not counted.
// Conversions that have one need no input buffers, which are larger in total
// except for tiny images.
const CONVERSION_FLOATS_PER_PIXEL: usize = 6;
// The conversion buffers plus a row of f64 preview accumulators per worker.
const WORKER_SCRATCH_BYTES: usize = CHUNK_PIXELS * CONVERSION_FLOATS_PER_PIXEL * size_of::<f32>()
    + MAX_COARSE_DIMENSION as usize * size_of::<[f64; 4]>();
const MAX_WORKERS: usize = MAX_SCRATCH_BYTES / WORKER_SCRATCH_BYTES;

/// How decoded color relates to alpha.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum AlphaMode {
    /// Opaque or straight alpha.
    Straight,
    /// Color premultiplied in the embedded encoding.
    Associated,
    /// Color premultiplied in linear light, which is kept as it is. Color where
    /// alpha is 0 is light without coverage, such as a flame. It adds to the
    /// background.
    AssociatedLinear,
    /// Premultiplied lossy XYB with an SDR transfer.
    AssociatedXybSdr,
    /// Premultiplied lossy XYB in linear light.
    AssociatedXybLinear,
}

/// Checks that the decoded image and its conversion scratch fit the memory
/// ceiling, and that a prefetched image fits `maximum_retained_bytes`.
/// Returns the bytes the image and its scratch need together.
fn validate_image_memory(
    width: u32,
    height: u32,
    channels: usize,
    limits: DecodeLimits,
    maximum_retained_bytes: Option<u64>,
) -> Result<u64, DecodeError> {
    let required = estimated_memory_cost_bytes(width, height, channels)?;
    let required_with_scratch = required
        .checked_add(estimated_conversion_scratch_bytes(width, height)?)
        .ok_or(DecodeError::SizeOverflow)?;
    validate_output_memory(required_with_scratch, limits)?;
    if let Some(available) = maximum_retained_bytes
        && required > available
    {
        return Err(DecodeError::PrefetchTooLarge {
            required,
            available,
        });
    }
    Ok(required_with_scratch)
}

pub(super) fn allocate_vec<T: Default + Clone + Send>(
    count: usize,
    canonical: bool,
) -> Result<Vec<T>, DecodeError> {
    let required = count
        .checked_mul(size_of::<T>())
        .ok_or(DecodeError::SizeOverflow)?;
    let mut buffer = Vec::new();
    buffer.try_reserve_exact(count).map_err(|source| {
        if canonical {
            DecodeError::OutputAllocation { required, source }
        } else {
            DecodeError::ScratchAllocation { required, source }
        }
    })?;
    // The first write to fresh memory faults its pages in, which costs far
    // more than the zeros. Filling the image and its preview in parallel
    // spreads the faults over the thread pool, which takes a quarter of the
    // time. Scratch fills serially because conversion workers allocate it, and
    // a nested parallel fill there slowed conversion down.
    if canonical {
        buffer.par_extend(rayon::iter::repeat_n(T::default(), count));
    } else {
        buffer.resize_with(count, T::default);
    }
    Ok(buffer)
}

pub(super) fn profile_error(error: impl std::fmt::Display) -> DecodeError {
    DecodeError::UnsupportedColorProfile(error.to_string())
}

/// sRGB, the encoding of samples that declare none.
pub(super) fn srgb_profile(gray: bool) -> JxlColorProfile {
    let white_point = JxlWhitePoint::D65;
    let transfer_function = JxlTransferFunction::SRGB;
    let rendering_intent = RenderingIntent::Relative;
    JxlColorProfile::Simple(if gray {
        JxlColorEncoding::GrayscaleColorSpace {
            white_point,
            transfer_function,
            rendering_intent,
        }
    } else {
        JxlColorEncoding::RgbColorSpace {
            white_point,
            primaries: JxlPrimaries::SRGB,
            transfer_function,
            rendering_intent,
        }
    })
}

/// The encoding of CMYK inks that declare none.
pub(super) fn default_cmyk_profile() -> JxlColorProfile {
    JxlColorProfile::Icc(DEFAULT_PROFILE.to_vec())
}

/// The white point and primaries of a CICP color primaries code point, for
/// the code points XL-View supports.
pub(super) fn cicp_primaries(code: u8) -> Option<(JxlWhitePoint, JxlPrimaries)> {
    match code {
        1 => Some((JxlWhitePoint::D65, JxlPrimaries::SRGB)),
        9 => Some((JxlWhitePoint::D65, JxlPrimaries::BT2100)),
        11 => Some((JxlWhitePoint::DCI, JxlPrimaries::P3)),
        12 => Some((JxlWhitePoint::D65, JxlPrimaries::P3)),
        _ => None,
    }
}

/// Whether an ICC profile converts through lookup tables. Such a profile has
/// no single matrix to its connection space.
pub(super) fn lut_profile(profile: &ColorProfile) -> bool {
    profile.lut_a_to_b_perceptual.is_some()
        || profile.lut_a_to_b_colorimetric.is_some()
        || profile.lut_a_to_b_saturation.is_some()
}

/// An embedded ICC profile, `None` unless it describes as many color channels
/// as the image has. A mismatched profile says nothing about the samples, so
/// the image counts as one without a profile.
pub(super) fn icc_profile(bytes: Vec<u8>, channels: usize) -> Option<JxlColorProfile> {
    let profile = JxlColorProfile::Icc(bytes);
    (profile.channels() == channels).then(|| hdr_profile(&profile).unwrap_or(profile))
}

/// The PQ or HLG encoding that the `cicp` tag of an ICC profile names, `None` for
/// other profiles. It replaces the profile, whose tables may map HDR to SDR,
/// which would show the image flat.
pub(super) fn hdr_profile(profile: &JxlColorProfile) -> Option<JxlColorProfile> {
    let JxlColorProfile::Icc(icc) = profile else {
        return None;
    };
    // Matrix coefficients of 0 mean RGB samples, and a range of 1 is full range.
    let [primaries, transfer, 0, 1] = cicp_tag(icc)? else {
        return None;
    };
    let transfer_function = match transfer {
        16 => JxlTransferFunction::PQ,
        18 => JxlTransferFunction::HLG,
        _ => return None,
    };
    let (white_point, primaries) = cicp_primaries(primaries)?;
    Some(JxlColorProfile::Simple(JxlColorEncoding::RgbColorSpace {
        white_point,
        primaries,
        transfer_function,
        rendering_intent: RenderingIntent::Relative,
    }))
}

/// The code points in the `cicp` tag of an RGB ICC profile: primaries, transfer,
/// matrix coefficients and range. They are read from the bytes, because `moxcms`
/// rejects some profiles that have this tag, such as the PQ profile of
/// libultrahdr, and ignores the tag in some profile classes. The header and the
/// tag are checked as ICC.1:2022 lays them out.
fn cicp_tag(icc: &[u8]) -> Option<[u8; 4]> {
    let u32_of = |bytes: &[u8]| {
        let value = u32::from_be_bytes(bytes.get(..4)?.try_into().ok()?);
        usize::try_from(value).ok()
    };
    // The header starts with the profile size, and holds the data color
    // space at byte 16 and the profile signature at byte 36.
    let icc = icc.get(..u32_of(icc)?)?;
    if icc.get(16..20)? != b"RGB " || icc.get(36..40)? != b"acsp" {
        return None;
    }
    // A tag count follows the 128-byte header, then 12 bytes per tag: its
    // signature, offset and size.
    let tags = icc
        .get(132..)?
        .get(..u32_of(icc.get(128..)?)?.checked_mul(12)?)?;
    let tag = tags
        .as_chunks::<12>()
        .0
        .iter()
        .find(|tag| tag[..4] == *b"cicp")?;
    // The type signature and four reserved bytes precede the code points.
    icc.get(u32_of(&tag[4..])?..)?
        .get(..u32_of(&tag[8..])?)?
        .strip_prefix(b"cicp")?
        .get(4..8)?
        .try_into()
        .ok()
}

fn unsupported_range() -> DecodeError {
    profile_error("extended-range samples with a range-limited ICC profile are not supported")
}

pub(super) fn working_profile() -> JxlColorProfile {
    JxlColorProfile::Simple(JxlColorEncoding::RgbColorSpace {
        white_point: JxlWhitePoint::D65,
        primaries: JxlPrimaries::BT2100,
        transfer_function: JxlTransferFunction::Linear,
        rendering_intent: RenderingIntent::Relative,
    })
}

pub(super) fn dynamic_range(profile: &JxlColorProfile) -> Result<SourceDynamicRange, DecodeError> {
    if let JxlColorProfile::Icc(icc) = profile {
        ColorProfile::new_from_slice(icc).map_err(profile_error)?;
        // `hdr_profile` has already replaced the supported PQ (16) and HLG (18)
        // profiles. The tables of the others may map HDR to SDR, and an error is
        // better than a flat image.
        if let Some([_, 16 | 18, ..]) = cicp_tag(icc) {
            return Err(profile_error("this PQ/HLG ICC profile is not supported"));
        }
    }
    Ok(match profile.transfer_function() {
        Some(JxlTransferFunction::PQ) => SourceDynamicRange::Pq,
        Some(JxlTransferFunction::HLG) => SourceDynamicRange::Hlg,
        Some(JxlTransferFunction::Linear) => SourceDynamicRange::Linear,
        _ => SourceDynamicRange::Sdr,
    })
}

pub(super) fn profile_intent(source_icc: &[u8]) -> moxcms::RenderingIntent {
    let value = source_icc.get(64..68).map_or(1, |bytes| {
        u32::from_be_bytes(bytes.try_into().expect("four-byte intent"))
    });
    match value {
        0 => moxcms::RenderingIntent::Perceptual,
        2 => moxcms::RenderingIntent::Saturation,
        3 => moxcms::RenderingIntent::AbsoluteColorimetric,
        _ => moxcms::RenderingIntent::RelativeColorimetric,
    }
}

#[derive(Clone, Copy, PartialEq)]
enum InverseTransfer {
    None,
    Pq,
    Hlg,
}

// The decoder outputs the embedded encoding, or a linear fallback for XYB.
// Any other pairing is inconsistent and rejected rather than guessed.
fn output_processing(
    source_dynamic_range: SourceDynamicRange,
    transfer: Option<&JxlTransferFunction>,
    intensity: f32,
) -> Result<(InverseTransfer, f32), DecodeError> {
    Ok(match (source_dynamic_range, transfer) {
        (SourceDynamicRange::Sdr, _)
            if !matches!(
                transfer,
                Some(JxlTransferFunction::PQ | JxlTransferFunction::HLG)
            ) =>
        {
            (InverseTransfer::None, 1.0)
        }
        // Calibration sets the scale once the decoded samples are known. The
        // curve of an ICC profile is part of its transform.
        (SourceDynamicRange::Linear, Some(JxlTransferFunction::Linear) | None) => {
            (InverseTransfer::None, 1.0)
        }
        (SourceDynamicRange::Pq, Some(JxlTransferFunction::PQ)) => {
            (InverseTransfer::Pq, PQ_PEAK_NITS / HDR_REFERENCE_WHITE_NITS)
        }
        (SourceDynamicRange::Hlg, Some(JxlTransferFunction::HLG)) => {
            (InverseTransfer::Hlg, intensity / HDR_REFERENCE_WHITE_NITS)
        }
        // XYB fallback output is already display-linear and relative
        // to the intensity target. Do not repeat the HLG OOTF.
        (SourceDynamicRange::Pq | SourceDynamicRange::Hlg, Some(JxlTransferFunction::Linear)) => {
            (InverseTransfer::None, intensity / HDR_REFERENCE_WHITE_NITS)
        }
        _ => {
            return Err(profile_error(format!(
                "unsupported {transfer:?} output for a {source_dynamic_range:?} source"
            )));
        }
    })
}

/// What a color transform applies to unpacked samples before its matrix.
#[derive(Clone, Copy, PartialEq)]
enum SourceCurve {
    /// Nothing. Unpacked samples are already linear.
    Linear,
    /// One curve for all channels.
    Shared,
    /// Different curves per channel, or a transform that is not a curve
    /// followed by a matrix.
    Other,
}

/// The linear value of each stored sample value.
type SampleTable = Box<[f32; 1 << 16]>;

struct ColorConversion {
    transform: Option<Arc<TransformF32Executor>>,
    /// The rows of the matrix from linear source RGB to working-space RGB. Gray
    /// expands its first channel.
    matrix: [[f32; 3]; 3],
    curve: SourceCurve,
    gray: bool,
    alpha: AlphaMode,
    inverse_transfer: InverseTransfer,
    scale: f32,
    hlg_gamma: Option<f32>,
    input_range: Option<RangeInclusive<f32>>,
    samples: SampleFormat,
    clamp_to_nominal_range: bool,
}

impl ColorConversion {
    #[expect(clippy::cast_possible_truncation)] // JXL intensity is f32 metadata.
    fn new(
        profile: &JxlColorProfile,
        alpha: AlphaMode,
        source_dynamic_range: SourceDynamicRange,
        intensity: SourceIntensityTarget,
    ) -> Result<Self, DecodeError> {
        let intensity = intensity.nits() as f32;
        let (inverse_transfer, scale) =
            output_processing(source_dynamic_range, profile.transfer_function(), intensity)?;
        let hlg_gamma =
            (inverse_transfer == InverseTransfer::Hlg).then(|| hlg_system_gamma(intensity));
        let source = if inverse_transfer == InverseTransfer::None {
            profile.clone()
        } else {
            profile
                .with_linear_tf()
                .ok_or_else(|| profile_error("missing linear HDR profile"))?
        };
        let mut conversion = Self {
            transform: None,
            matrix: [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]],
            curve: SourceCurve::Linear,
            gray: source.channels() == 1,
            alpha,
            inverse_transfer,
            scale,
            hlg_gamma,
            input_range: None,
            samples: SampleFormat::F16,
            clamp_to_nominal_range: false,
        };
        let target = working_profile();
        if !source.same_color_encoding(&target) {
            conversion.set_icc_transform(&source, &target)?;
        }
        Ok(conversion)
    }

    /// Sets the ICC transform between two profiles and the fields that describe
    /// it.
    fn set_icc_transform(
        &mut self,
        source: &JxlColorProfile,
        target: &JxlColorProfile,
    ) -> Result<(), DecodeError> {
        let linear = source.transfer_function() == Some(&JxlTransferFunction::Linear);
        let source_icc = source
            .try_as_icc()
            .ok_or_else(|| profile_error("missing source ICC profile"))?;
        let target_icc = target
            .try_as_icc()
            .ok_or_else(|| profile_error("missing target ICC profile"))?;
        let source = ColorProfile::new_from_slice(&source_icc).map_err(profile_error)?;
        let target = ColorProfile::new_from_slice(&target_icc).map_err(profile_error)?;
        if !matches!(
            source.color_space,
            DataColorSpace::Rgb | DataColorSpace::Gray
        ) {
            return Err(profile_error(
                "only RGB and gray ICC profiles are supported",
            ));
        }
        self.matrix = if self.gray {
            [[1.0, 0.0, 0.0]; 3]
        } else {
            source.transform_matrix(&target).to_f32().v
        };
        let lut = lut_profile(&source);
        let same_curves = source.red_trc == source.green_trc && source.green_trc == source.blue_trc;
        self.curve = if linear {
            SourceCurve::Linear
        } else if !lut && source.pcs == DataColorSpace::Xyz && (self.gray || same_curves) {
            SourceCurve::Shared
        } else {
            // moxcms does not use `matrix` with LUTs or a Lab connection space.
            SourceCurve::Other
        };
        let transform = source
            .create_transform_f32(
                if self.gray { Layout::Gray } else { Layout::Rgb },
                &target,
                Layout::Rgb,
                TransformOptions {
                    rendering_intent: profile_intent(&source_icc),
                    prefer_fixed_point: false,
                    allow_extended_range_rgb_xyz: true,
                    // The default rounds the input of lookup tables to 8 bits,
                    // also for 16-bit images.
                    barycentric_weight_scale: BarycentricWeightScale::High,
                    ..Default::default()
                },
            )
            .map_err(profile_error)?;
        // LUT profiles do not promise extended-range behavior.
        let support = supported_input_range(transform.as_ref(), self.input_channels());
        self.input_range = input_range(lut || !support.below_zero, lut || !support.above_one);
        self.transform = Some(transform);
        Ok(())
    }

    fn input_channels(&self) -> usize {
        if self.gray { 1 } else { 3 }
    }

    /// Whether `unpack` divides color by alpha.
    fn unpremultiplies(&self) -> bool {
        !matches!(
            self.alpha,
            AlphaMode::Straight | AlphaMode::AssociatedLinear
        )
    }

    /// Whether `transform` can convert an unpacked sample.
    fn supports(&self, value: f32) -> bool {
        self.input_range
            .as_ref()
            .is_none_or(|range| value.is_finite() && range.contains(&value))
    }

    /// Evaluates `unpack` and the source curve once for every stored sample
    /// value, which is much faster than evaluating them for every sample of
    /// an image. NaN marks values that the profile does not support. `None` if
    /// a sample's linear value depends on more than the sample itself.
    fn sample_table(&self) -> Result<Option<SampleTable>, DecodeError> {
        if self.unpremultiplies() || self.curve == SourceCurve::Other {
            return Ok(None);
        }
        let curve_transform = self
            .transform
            .as_ref()
            .filter(|_| self.curve == SourceCurve::Shared);
        // The transform only exposes the curve together with the matrix. The
        // matrix scales a neutral color by the sum of its row, which is about 1.
        let neutral_scale = self.matrix[0].iter().sum::<f32>();
        let table = (0..=u16::MAX)
            .into_par_iter()
            .map(|bits| {
                let value = self.unpack(&[bits], 0);
                if !self.supports(value) {
                    return Ok(f32::NAN);
                }
                let Some(transform) = curve_transform else {
                    return Ok(value);
                };
                let mut rgb = [0.0; 3];
                transform
                    .transform(&[value; 3][..self.input_channels()], &mut rgb)
                    .map_err(profile_error)?;
                Ok(rgb[0] / neutral_scale)
            })
            .collect::<Result<Vec<_>, DecodeError>>()?;
        Ok(Some(table.try_into().expect("one value per bit pattern")))
    }

    // Writes one chunk of source samples as normalized working-space RGB.
    // `table` is the conversion's own `sample_table`. `input` is only used
    // without it.
    fn convert_chunk(
        &self,
        chunk: &[u16],
        channels: usize,
        table: Option<&SampleTable>,
        input: &mut [f32],
        output: &mut [f32],
    ) -> Result<(), DecodeError> {
        let pixels = chunk.chunks_exact(channels);
        if let Some(table) = table {
            for (pixel, rgb) in pixels.zip(output.as_chunks_mut::<3>().0) {
                let [red, green, blue] =
                    [pixel[0], pixel[1], pixel[2]].map(|bits| table[usize::from(bits)]);
                *rgb = self
                    .matrix
                    .map(|row| red * row[0] + green * row[1] + blue * row[2]);
            }
            // The matrix spreads the table's NaN marks to whole pixels.
            if self.input_range.is_some() && output.iter().any(|value| value.is_nan()) {
                return Err(unsupported_range());
            }
        } else {
            let input_channels = self.input_channels();
            let input = &mut input[..pixels.len() * input_channels];
            for (pixel, samples) in pixels.zip(input.chunks_exact_mut(input_channels)) {
                for (channel, value) in samples.iter_mut().enumerate() {
                    *value = self.unpack(pixel, channel);
                }
            }
            if !input.iter().all(|value| self.supports(*value)) {
                return Err(unsupported_range());
            }
            if let Some(transform) = &self.transform {
                transform.transform(input, output).map_err(profile_error)?;
            } else {
                output.copy_from_slice(input);
            }
        }
        for rgb in output.as_chunks_mut::<3>().0 {
            self.normalize(rgb);
        }
        Ok(())
    }

    fn unpack(&self, pixel: &[u16], channel: usize) -> f32 {
        let mut value = self.samples.value(pixel[channel]);
        let alpha = if self.unpremultiplies() {
            finite_alpha(self.samples.alpha(pixel[3]))
        } else {
            1.0
        };
        // The nominal range bounds stored samples. Unpremultiplication can
        // recover valid above-white color even from integer samples. In lossy
        // XYB with an SDR transfer, color above its alpha is codec noise
        // instead, which linearization would turn into bright speckles along
        // soft edges. This bound also cuts off the extended range of floats.
        if self.alpha == AlphaMode::AssociatedXybSdr {
            value = value.clamp(0.0, alpha);
        } else if self.clamp_to_nominal_range {
            value = value.clamp(0.0, 1.0);
        }
        if self.unpremultiplies() {
            value = if alpha > 0.0 { value / alpha } else { 0.0 };
        }
        // jxl clamps only converted XYB output. Original-profile float
        // samples get the same range: overshoot beyond it is not meaningful
        // luminance and can overflow f16 storage.
        match self.inverse_transfer {
            InverseTransfer::None => value,
            InverseTransfer::Pq => pq_eotf(value.clamp(0.0, 1.0)),
            InverseTransfer::Hlg => hlg_inverse_oetf(value.clamp(HLG_SIGNAL_MIN, HLG_SIGNAL_MAX)),
        }
    }

    // The weights are the Y row of source -> linear BT.2020.
    fn maximum_luminance(&self, samples: &[u16], channels: usize) -> f32 {
        let weights: [f32; 3] =
            std::array::from_fn(|channel| bt2020_luminance(&self.matrix.map(|row| row[channel])));
        samples
            .par_chunks_exact(channels)
            .map(|pixel| {
                // Opaque pixels have no alpha sample and keep the 1.
                let mut rgba = [1.0; 4];
                for (channel, (value, bits)) in rgba.iter_mut().zip(pixel).enumerate() {
                    *value = if channel == 3 {
                        self.samples.alpha(*bits)
                    } else {
                        self.samples.value(*bits)
                    };
                }
                let color = &rgba[..self.input_channels()];
                // Fully transparent pixels never count, in either alpha mode,
                // as in the measurements of `convert_band`. The formats
                // measured here never use `AssociatedLinear`, so color under
                // alpha 0 is invisible and can be arbitrary. It must not
                // change the brightness of the visible image.
                if !rgba[3].is_finite()
                    || rgba[3] <= 0.0
                    || color.iter().any(|value| !value.is_finite())
                {
                    return 0.0;
                }
                let alpha = if self.unpremultiplies() {
                    finite_alpha(rgba[3])
                } else {
                    1.0
                };
                color
                    .iter()
                    .zip(weights)
                    .map(|(value, weight)| value / alpha * weight)
                    .sum::<f32>()
            })
            .reduce(|| 0.0, f32::max)
    }

    fn normalize(&self, rgb: &mut [f32]) {
        let multiplier = self.hlg_gamma.map_or(self.scale, |gamma| {
            // Black stays black, as in the shader's `hlg_input_to_canonical`.
            // Below a target of about 300 nits the system gamma is below 1,
            // and zero to the power gamma - 1 is infinite.
            let luminance = bt2020_luminance(rgb);
            if luminance > 0.0 {
                luminance.powf(gamma - 1.0) * self.scale
            } else {
                0.0
            }
        });
        for value in rgb {
            *value *= multiplier;
        }
    }
}

pub(super) fn bt2020_luminance(rgb: &[f32]) -> f32 {
    rgb[0].mul_add(
        BT2020_LUMA_F32[0],
        rgb[1].mul_add(BT2020_LUMA_F32[1], rgb[2] * BT2020_LUMA_F32[2]),
    )
}

/// Header facts that resolve linear calibration and the HDR claim.
#[derive(Clone, Copy)]
pub(super) struct SourceCalibration {
    pub(super) dynamic_range: SourceDynamicRange,
    /// Whether the file leaves the brightness of linear samples open.
    pub(super) default_target: bool,
    /// Decodes HLG and supports the HDR claim of PQ and HLG.
    pub(super) intensity: SourceIntensityTarget,
    pub(super) xyb: bool,
    pub(super) float_samples: bool,
}

impl SourceCalibration {
    /// The calibration of a codec without the linear calibration of JPEG XL.
    /// `intensity` is the target it declares, and the brightness of 1.0 for
    /// linear samples.
    pub(super) fn new(dynamic_range: SourceDynamicRange, intensity: SourceIntensityTarget) -> Self {
        Self {
            dynamic_range,
            default_target: false,
            intensity,
            xyb: false,
            float_samples: false,
        }
    }

    /// Integer samples of a format that declares no brightness. HLG decodes for a
    /// 1,000-nit display. A target above reference white also makes PQ and HLG
    /// count as HDR. SDR does not use the target.
    pub(super) fn without_target(dynamic_range: SourceDynamicRange) -> Self {
        Self::new(dynamic_range, SourceIntensityTarget::FALLBACK)
    }

    /// Float samples of a format that declares no brightness. 1.0 shows at
    /// reference white, and brighter pixels make the HDR claim.
    pub(super) fn uncalibrated_linear() -> Self {
        Self {
            default_target: true,
            float_samples: true,
            ..Self::new(
                SourceDynamicRange::Linear,
                SourceIntensityTarget::REFERENCE_WHITE,
            )
        }
    }

    // Only non-XYB float sources with an explicit target call `maximum_luminance`.
    #[expect(clippy::cast_possible_truncation)] // Metadata originated as f32.
    fn linear_unit(self, maximum_luminance: impl FnOnce() -> f32) -> LinearUnit {
        let target = self.intensity.nits() as f32;
        let nits = if self.default_target {
            // Uncalibrated: relative, like gamma-encoded SDR.
            HDR_REFERENCE_WHITE_NITS
        } else if self.xyb || !self.float_samples {
            // The XYB transform and the integer maximum-value rule define 1.0.
            target
        } else {
            // For original-profile floats the target only bounds luminance.
            target / maximum_luminance().max(1.0)
        };
        LinearUnit {
            nits,
            assumed: self.default_target,
        }
    }

    fn hdr_source(self, source_peak: SourceIntensityTarget) -> bool {
        let evidence = match self.dynamic_range {
            // XYB samples with the default target carry neither a calibration nor
            // exact values. Codec overshoot alone can lift their peak above white.
            SourceDynamicRange::Linear if self.xyb && self.default_target => return false,
            SourceDynamicRange::Sdr | SourceDynamicRange::Linear => source_peak,
            // The transfer declares HDR intent. The measured peak may sit near
            // white or include codec overshoot.
            SourceDynamicRange::Pq | SourceDynamicRange::Hlg => self.intensity,
        };
        evidence.nits() > f64::from(HDR_REFERENCE_WHITE_NITS)
    }
}

fn measured_source_peak(observed_peak_linear: f32) -> SourceIntensityTarget {
    // Half the f16 spacing above canonical white absorbs CMS coefficient error.
    // Darker content presents at white, where tone mapping is the identity.
    let peak_linear = if observed_peak_linear <= 1.0 + 1.0 / 2048.0 {
        1.0
    } else {
        observed_peak_linear
    };
    let nits = (peak_linear * HDR_REFERENCE_WHITE_NITS).min(PQ_PEAK_NITS);
    SourceIntensityTarget::new(f64::from(nits))
        .expect("measured peaks lie between reference white and 10,000 nits")
}

// Extended-range support is profile dependent even with the feature and runtime
// option enabled. Probe neutral samples on either side of the nominal domain.
// Reject out-of-domain pixels for transforms that clip or cannot evaluate them.
fn supported_input_range(transform: &TransformF32Executor, channels: usize) -> RangeSupport {
    const PROBES: [f32; 4] = [0.0, 1.0, -0.25, 2.0];
    let mut source = [0.0; 3 * PROBES.len()];
    for (pixel, value) in source.chunks_exact_mut(channels).zip(PROBES) {
        pixel.fill(value);
    }
    let mut output = [[0.0_f32; 3]; PROBES.len()];
    if transform
        .transform(
            &source[..channels * PROBES.len()],
            output.as_flattened_mut(),
        )
        .is_err()
        || output.as_flattened().iter().any(|value| !value.is_finite())
    {
        return RangeSupport::default();
    }
    let [zero, one, below_zero, above_one] = output;
    RangeSupport {
        below_zero: (0..3).all(|channel| below_zero[channel] < zero[channel] - 0.0001),
        above_one: (0..3).all(|channel| above_one[channel] > one[channel] + 0.0001),
    }
}

/// Out-of-domain inputs that a color transform preserves instead of clipping.
#[derive(Clone, Copy, Debug, Default)]
struct RangeSupport {
    below_zero: bool,
    above_one: bool,
}

fn input_range(bounded_below: bool, bounded_above: bool) -> Option<RangeInclusive<f32>> {
    (bounded_below || bounded_above).then(|| {
        let lower = if bounded_below {
            0.0
        } else {
            f32::NEG_INFINITY
        };
        let upper = if bounded_above { 1.0 } else { f32::INFINITY };
        lower..=upper
    })
}

fn conversion_workers(width: u32, height: u32) -> usize {
    rayon::current_num_threads()
        .min(MAX_WORKERS)
        .min(
            checked_pixel_count(width, height)
                .unwrap_or(usize::MAX)
                .div_ceil(CHUNK_PIXELS),
        )
        .min(usize_from_u32(
            height.div_ceil(coarse_downsample(width, height)),
        ))
        .max(1)
}

struct CalibratedImage {
    store: DecodedTileStore,
    source_peak: SourceIntensityTarget,
    histogram: Histogram,
    linear_unit: Option<LinearUnit>,
    hdr_source: bool,
}

// Linear calibration needs the decoded samples, and the measured peak exists
// only after conversion. A gain map reconstructs the other rendition on the way.
fn calibrate_and_convert(
    samples: Vec<u16>,
    width: u32,
    height: u32,
    channels: usize,
    mut conversion: ColorConversion,
    source: SourceCalibration,
    gain_map: Option<&GainMap>,
) -> Result<CalibratedImage, DecodeError> {
    let linear_unit = if source.dynamic_range == SourceDynamicRange::Linear {
        let unit = source.linear_unit(|| conversion.maximum_luminance(&samples, channels));
        conversion.scale = unit.nits / HDR_REFERENCE_WHITE_NITS;
        Some(unit)
    } else {
        None
    };
    let (store, stats) = convert_pixels(samples, width, height, channels, &conversion, gain_map)?;
    // An SDR image is presented at reference white and makes no HDR claim,
    // also when a gain map reconstructs it from an HDR base, and tone mapping
    // leaves the authored SDR image alone. Its values may exceed 1 and are not
    // limited here: that is mostly lossy overshoot, but bright saturated
    // colors of gamuts such as ProPhoto RGB do so too, and PQ can show them.
    let shows_sdr = gain_map.map_or(
        source.dynamic_range == SourceDynamicRange::Sdr,
        |gain_map| gain_map.reconstructs_sdr,
    );
    // The PQ and HLG target only bounds the content. Their pixels may stay far
    // below it or exceed it. HLG decoding still uses the target for its OOTF.
    let (source_peak, hdr_source) = if shows_sdr {
        (SourceIntensityTarget::REFERENCE_WHITE, false)
    } else {
        let peak = measured_source_peak(stats.presentation_peak());
        // A reconstructed image's own peak decides its HDR claim, whatever
        // the base image's transfer.
        let hdr_source = if gain_map.is_some() {
            peak.nits() > f64::from(HDR_REFERENCE_WHITE_NITS)
        } else {
            source.hdr_source(peak)
        };
        (peak, hdr_source)
    };
    Ok(CalibratedImage {
        store,
        source_peak,
        histogram: stats.histogram,
        linear_unit,
        hdr_source,
    })
}

/// What conversion measures from the largest color channel of each visible pixel.
struct PixelStats {
    /// The exact maximum, which the bins of the histogram cannot give.
    peak: f32,
    histogram: Histogram,
}

impl PixelStats {
    const EMPTY: Self = Self {
        peak: 0.0,
        histogram: [0; HISTOGRAM_BINS],
    };

    fn add(&mut self, rgb: &[f32]) {
        let value = rgb.iter().copied().fold(0.0, f32::max);
        self.peak = self.peak.max(value);
        self.histogram[histogram_bin(value)] += 1;
    }

    fn merge(mut self, other: &Self) -> Self {
        self.peak = self.peak.max(other.peak);
        for (count, other) in self.histogram.iter_mut().zip(other.histogram) {
            *count += other;
        }
        self
    }

    /// The peak for presentation. A few glints would otherwise set the tone
    /// mapping of the whole image, so the brightest 0.01% of the pixels do not
    /// count. The histogram places them only to an eighth of a stop: the brightest
    /// bins are left out whole while they hold no more than that share, and
    /// the peak is the upper edge of the bin below them. With no bin left out
    /// it is the exact maximum.
    fn presentation_peak(&self) -> f32 {
        let glints = self.histogram.iter().sum::<u64>() / 10_000;
        let mut brighter = 0;
        for (bin, count) in self.histogram.iter().enumerate().rev() {
            if brighter + count > glints {
                return if brighter == 0 {
                    self.peak
                } else {
                    histogram_bin_end(bin)
                };
            }
            brighter += count;
        }
        self.peak
    }
}

/// The bin of a working-space value that is not negative. The exponent of its
/// eighth power counts eighths of a stop, so the bin comes from the float's
/// bits without a logarithm.
fn histogram_bin(value: f32) -> usize {
    const EXPONENT_SHIFT: u32 = f32::MANTISSA_DIGITS - 1;
    // SDR white is 1.0 only up to the rounding of its color conversion. Half a
    // step of the stored f16 lower, which is 1/256 in the eighth power, it
    // counts below reference white.
    const BELOW_EDGE: f32 = 1.0 - 1.0 / 256.0;
    // Biased exponent of 1.0, which starts the bins above reference white.
    let reference_white = usize_from_u32(1.0_f32.to_bits() >> EXPONENT_SHIFT);
    let square = value * value;
    let fourth = square * square;
    let power = fourth * fourth * BELOW_EDGE;
    let eighths = usize_from_u32(power.to_bits() >> EXPONENT_SHIFT);
    (eighths + HISTOGRAM_REFERENCE_WHITE_BIN)
        .saturating_sub(reference_white)
        .min(HISTOGRAM_BINS - 1)
}

/// The upper edge of a bin as a working-space value.
#[expect(clippy::cast_precision_loss)] // A histogram has 125 bins.
fn histogram_bin_end(bin: usize) -> f32 {
    let bins = (bin + 1) as f32 - HISTOGRAM_REFERENCE_WHITE_BIN as f32;
    (bins / HISTOGRAM_BINS_PER_STOP as f32).exp2()
}

fn convert_pixels(
    mut samples: Vec<u16>,
    width: u32,
    height: u32,
    channels: usize,
    conversion: &ColorConversion,
    gain_map: Option<&GainMap>,
) -> Result<(DecodedTileStore, PixelStats), DecodeError> {
    let downsample = coarse_downsample(width, height);
    let coarse_width = width.div_ceil(downsample);
    let coarse_height = height.div_ceil(downsample);
    let mut preview =
        allocate_vec::<CoarsePixel>(checked_pixel_count(coarse_width, coarse_height)?, true)?;
    let coarse_rows_per_worker =
        usize_from_u32(coarse_height).div_ceil(conversion_workers(width, height));
    let rows_per_worker = coarse_rows_per_worker
        .checked_mul(usize_from_u32(downsample))
        .ok_or(DecodeError::SizeOverflow)?;
    let band_pixels = rows_per_worker
        .checked_mul(usize_from_u32(width))
        .ok_or(DecodeError::SizeOverflow)?;
    let table = conversion.sample_table()?;
    let stats = samples
        .par_chunks_mut(band_pixels * channels)
        .zip(preview.par_chunks_mut(coarse_rows_per_worker * usize_from_u32(coarse_width)))
        .enumerate()
        .map(|(band, (samples, preview))| {
            let preview = BandPreview::new(preview, width, downsample)?;
            let gain_map = gain_map.map(|gain_map| (gain_map, band * band_pixels));
            convert_band(
                samples,
                channels,
                preview,
                conversion,
                table.as_ref(),
                gain_map,
            )
        })
        .try_reduce(|| PixelStats::EMPTY, |left, right| Ok(left.merge(&right)))?;
    let store = DecodedTileStore {
        samples,
        channels,
        width,
        height,
        coarse_width,
        coarse_height,
        coarse_downsample: downsample,
        coarse_pixels: preview,
    };
    Ok((store, stats))
}

// `gain_map` carries the index of the band's first pixel within the image.
fn convert_band(
    samples: &mut [u16],
    channels: usize,
    mut preview: BandPreview,
    conversion: &ColorConversion,
    table: Option<&SampleTable>,
    gain_map: Option<(&GainMap, usize)>,
) -> Result<PixelStats, DecodeError> {
    let band_pixels = samples.len() / channels;
    let rows = band_pixels / preview.width;
    let scratch_pixels = band_pixels.min(CHUNK_PIXELS);
    let input_samples = if table.is_some() {
        0
    } else {
        scratch_pixels * conversion.input_channels()
    };
    let mut input = allocate_vec::<f32>(input_samples, false)?;
    let mut output = allocate_vec::<f32>(scratch_pixels * 3, false)?;
    let mut stats = PixelStats::EMPTY;
    // Unpremultiplied lossy XYB color under a small alpha can be amplified
    // codec noise, which would raise the peak and with it the tone mapping of
    // the whole image. In linear light, premultiplying again cancels it, so
    // such pixels count with the color they show over black.
    let noisy_alpha = if conversion.alpha == AlphaMode::AssociatedXybLinear {
        NOISY_XYB_ALPHA
    } else {
        0.0
    };
    let premultiplied = conversion.alpha == AlphaMode::AssociatedLinear;
    for (chunk_index, chunk) in samples.chunks_mut(CHUNK_PIXELS * channels).enumerate() {
        let output = &mut output[..chunk.len() / channels * 3];
        conversion.convert_chunk(chunk, channels, table, &mut input, output)?;
        if let Some((gain_map, first_pixel)) = gain_map {
            gain_map.apply(output, first_pixel + chunk_index * CHUNK_PIXELS);
        }
        for (index, (pixel, rgb)) in chunk
            .chunks_exact_mut(channels)
            .zip(output.as_chunks::<3>().0)
            .enumerate()
        {
            let alpha = pixel
                .get(3)
                .map_or(1.0, |bits| finite_alpha(conversion.samples.alpha(*bits)));
            let color = if premultiplied {
                *rgb
            } else {
                premultiply(rgb, alpha)
            };
            if color.iter().any(|value| !value.is_finite()) {
                return Err(DecodeError::NonFiniteOutput);
            }
            // The primaries or the calibration can raise a channel out of range.
            let color = color.map(|value| value.clamp(-MAX_FINITE_F16, MAX_FINITE_F16));
            // Like the calibration in `maximum_luminance`, only visible
            // pixels count. Light without coverage is visible too.
            if alpha > 0.0 || color.iter().any(|value| *value > 0.0) {
                stats.add(if alpha <= noisy_alpha { &color } else { rgb });
            }
            preview.add(chunk_index * CHUNK_PIXELS + index, color, alpha);
            pack(pixel, color, alpha);
        }
    }
    preview.finish(rows);
    Ok(stats)
}

// Zero alpha also hides color that is not finite.
fn premultiply(rgb: &[f32], alpha: f32) -> [f32; 3] {
    if alpha > 0.0 {
        [rgb[0] * alpha, rgb[1] * alpha, rgb[2] * alpha]
    } else {
        [0.0; 3]
    }
}

// An opaque pixel has three samples, so the zip leaves out its alpha.
fn pack(pixel: &mut [u16], [red, green, blue]: [f32; 3], alpha: f32) {
    for (sample, value) in pixel.iter_mut().zip([red, green, blue, alpha]) {
        *sample = half::f16::from_f32(value).to_bits();
    }
}

// Builds one band's coarse preview while its pixels are converted.
struct BandPreview<'a> {
    preview: &'a mut [CoarsePixel],
    width: usize,
    downsample: usize,
    coarse_width: usize,
    // Premultiplied RGB and alpha of the coarse row being filled.
    sums: Vec<[f64; 4]>,
    coarse_y: usize,
}

impl<'a> BandPreview<'a> {
    fn new(
        preview: &'a mut [CoarsePixel],
        width: u32,
        downsample: u32,
    ) -> Result<Self, DecodeError> {
        let width = usize_from_u32(width);
        let downsample = usize_from_u32(downsample);
        let coarse_width = width.div_ceil(downsample);
        let accumulator_width = if downsample == 1 { 0 } else { coarse_width };
        Ok(Self {
            preview,
            width,
            downsample,
            coarse_width,
            sums: allocate_vec(accumulator_width, false)?,
            coarse_y: 0,
        })
    }

    fn add(&mut self, position: usize, [red, green, blue]: [f32; 3], alpha: f32) {
        let pixel = [red, green, blue, alpha];
        if self.downsample == 1 {
            self.preview[position] = pixel;
            return;
        }
        if position / self.width / self.downsample != self.coarse_y {
            self.finish_row(self.downsample);
        }
        let sum = &mut self.sums[position % self.width / self.downsample];
        for (total, value) in sum.iter_mut().zip(pixel) {
            *total += f64::from(value);
        }
    }

    fn finish(mut self, rows: usize) {
        if self.downsample > 1 {
            self.finish_row(rows - self.coarse_y * self.downsample);
        }
    }

    fn finish_row(&mut self, rows: usize) {
        let start = self.coarse_y * self.coarse_width;
        finish_preview_row(
            &self.sums,
            &mut self.preview[start..start + self.coarse_width],
            self.width,
            self.downsample,
            rows,
        );
        self.sums.fill([0.0; 4]);
        self.coarse_y += 1;
    }
}

#[expect(clippy::cast_possible_truncation, clippy::cast_precision_loss)] // Averaged preview intentionally uses f32.
fn finish_preview_row(
    sums: &[[f64; 4]],
    preview: &mut [CoarsePixel],
    width: usize,
    downsample: usize,
    rows: usize,
) {
    for (x, (sum, pixel)) in sums.iter().zip(preview).enumerate() {
        let count = (width - x * downsample).min(downsample) as f64 * rows as f64;
        *pixel = sum.map(|total| (total / count) as f32);
    }
}

fn finite_alpha(alpha: f32) -> f32 {
    if alpha.is_finite() {
        alpha.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

pub(super) fn estimated_memory_cost_bytes(
    width: u32,
    height: u32,
    channels: usize,
) -> Result<u64, DecodeError> {
    let canonical = u64::from(width)
        .checked_mul(u64::from(height))
        .and_then(|pixels| pixels.checked_mul(u64_from_usize(channels * size_of::<u16>())))
        .ok_or(DecodeError::SizeOverflow)?;
    let downsample = coarse_downsample(width, height);
    canonical
        .checked_add(
            u64::from(width.div_ceil(downsample))
                * u64::from(height.div_ceil(downsample))
                * u64_from_usize(size_of::<CoarsePixel>()),
        )
        .ok_or(DecodeError::SizeOverflow)
}

pub(super) fn estimated_conversion_scratch_bytes(
    width: u32,
    height: u32,
) -> Result<u64, DecodeError> {
    let pixels = checked_pixel_count(width, height)?.min(CHUNK_PIXELS);
    let downsample = coarse_downsample(width, height);
    let row = if downsample == 1 {
        0
    } else {
        usize_from_u32(width.div_ceil(downsample)) * size_of::<[f64; 4]>()
    };
    Ok(u64_from_usize(
        (pixels * CONVERSION_FLOATS_PER_PIXEL * size_of::<f32>() + row)
            * conversion_workers(width, height),
    ))
}

fn coarse_downsample(width: u32, height: u32) -> u32 {
    let mut minimum = 1_u32;
    let mut maximum = width.max(height).max(1);
    while minimum < maximum {
        let candidate = minimum + (maximum - minimum) / 2;
        let (w, h) = (width.div_ceil(candidate), height.div_ceil(candidate));
        if w <= MAX_COARSE_DIMENSION
            && h <= MAX_COARSE_DIMENSION
            && u64::from(w) * u64::from(h) * u64_from_usize(size_of::<CoarsePixel>())
                <= MAX_COARSE_BYTES
        {
            maximum = candidate;
        } else {
            minimum = candidate + 1;
        }
    }
    minimum
}

fn checked_pixel_count(width: u32, height: u32) -> Result<usize, DecodeError> {
    usize_from_u32(width)
        .checked_mul(usize_from_u32(height))
        .ok_or(DecodeError::SizeOverflow)
}

fn validate_dimensions(width: u32, height: u32) -> Result<(), DecodeError> {
    if width == 0 || height == 0 {
        Err(DecodeError::InvalidDimensions { width, height })
    } else {
        checked_pixel_count(width, height)?
            .checked_mul(CANONICAL_BYTES_PER_PIXEL)
            .ok_or(DecodeError::SizeOverflow)
            .map(|_| ())
    }
}

fn validate_output_memory(required: u64, limits: DecodeLimits) -> Result<(), DecodeError> {
    let limit = u64_from_usize(limits.memory_ceiling_bytes);
    if required > limit {
        Err(DecodeError::OutputMemoryLimit { required, limit })
    } else {
        Ok(())
    }
}

/// Describes a source profile for the info panel.
pub(super) fn color_encoding(profile: &JxlColorProfile) -> SourceColorEncoding {
    match profile {
        JxlColorProfile::Icc(bytes) => SourceColorEncoding::Icc {
            color_space: match profile.channels() {
                1 => "Grayscale",
                4 => "CMYK",
                _ => "RGB",
            }
            .to_owned(),
            description: if bytes == DEFAULT_PROFILE {
                Some("SWOP (assumed)".to_owned())
            } else {
                // An unreadable profile fails the decode in `dynamic_range`.
                ColorProfile::new_from_slice(bytes)
                    .ok()
                    .and_then(|icc| icc.description.as_ref().and_then(icc_description))
            },
            profile_bytes: bytes.len(),
        },
        JxlColorProfile::Simple(encoding) => {
            let (space, white, primaries, transfer) = match encoding {
                JxlColorEncoding::RgbColorSpace {
                    white_point,
                    primaries,
                    transfer_function,
                    ..
                } => (
                    "RGB",
                    white_point_label(white_point),
                    Some(primaries_label(primaries)),
                    transfer_label(transfer_function),
                ),
                JxlColorEncoding::GrayscaleColorSpace {
                    white_point,
                    transfer_function,
                    ..
                } => (
                    "Grayscale",
                    white_point_label(white_point),
                    None,
                    transfer_label(transfer_function),
                ),
                JxlColorEncoding::XYB { .. } => (
                    "XYB",
                    "D65".to_owned(),
                    Some("sRGB".to_owned()),
                    "Unknown".to_owned(),
                ),
            };
            SourceColorEncoding::Enumerated {
                color_space: space.to_owned(),
                white_point: white,
                primaries,
                transfer_function: transfer,
            }
        }
    }
}

/// The name in an ICC profile's description tag. A v2 `desc` tag's Unicode
/// name is preferred because its ASCII name cannot hold every character. A
/// localized `mluc` tag gives its first English name, as multi-language
/// profiles may sort English after other languages.
fn icc_description(text: &ProfileText) -> Option<String> {
    match text {
        ProfileText::PlainString(text) => normalize_text(text),
        ProfileText::Description(text) => {
            normalize_text(&text.unicode_string).or_else(|| normalize_text(&text.ascii_string))
        }
        ProfileText::Localizable(records) => {
            let english = records
                .iter()
                .filter(|record| record.language.eq_ignore_ascii_case("en"));
            english
                .chain(records)
                .find_map(|record| normalize_text(&record.value))
        }
    }
}

// Display names follow ITU-R and SMPTE usage rather than the jxl crate's
// identifiers or its compact `Display` codes.
fn primaries_label(primaries: &JxlPrimaries) -> String {
    match primaries {
        JxlPrimaries::SRGB => "sRGB",
        // BT.2100 reuses the BT.2020 primaries.
        JxlPrimaries::BT2100 => "BT.2020",
        JxlPrimaries::P3 => "P3",
        JxlPrimaries::Chromaticities { .. } => "custom",
    }
    .to_owned()
}

fn white_point_label(white_point: &JxlWhitePoint) -> String {
    // ICC-derived encodings signal D50 as a custom chromaticity.
    const D50: (f32, f32) = (0.3457, 0.3585);
    const D50_TOLERANCE: f32 = 5.0e-4;
    match white_point {
        JxlWhitePoint::D65 => "D65".to_owned(),
        JxlWhitePoint::DCI => "DCI".to_owned(),
        JxlWhitePoint::E => "E (equal-energy)".to_owned(),
        JxlWhitePoint::Chromaticity { wx, wy }
            if (wx - D50.0).abs() <= D50_TOLERANCE && (wy - D50.1).abs() <= D50_TOLERANCE =>
        {
            "D50".to_owned()
        }
        JxlWhitePoint::Chromaticity { wx, wy } => format!("x {wx:.4}, y {wy:.4}"),
    }
}

fn transfer_label(transfer: &JxlTransferFunction) -> String {
    match transfer {
        JxlTransferFunction::SRGB => "sRGB".to_owned(),
        JxlTransferFunction::BT709 => "BT.709".to_owned(),
        JxlTransferFunction::Linear => "Linear".to_owned(),
        JxlTransferFunction::PQ => "PQ".to_owned(),
        JxlTransferFunction::HLG => "HLG".to_owned(),
        JxlTransferFunction::DCI => "DCI gamma 2.6".to_owned(),
        // JPEG XL stores the encoding exponent. Display gamma is its inverse.
        JxlTransferFunction::Gamma(exponent) => {
            let gamma = format!("{:.2}", 1.0 / exponent);
            format!(
                "Gamma {}",
                gamma.trim_end_matches('0').trim_end_matches('.')
            )
        }
    }
}

#[cfg(test)]
mod tests;
