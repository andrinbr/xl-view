//! ISO 21496-1 gain maps, whatever container stores them.
//!
//! A codec finds the gain map in its container and describes it with a
//! [`Candidate`]: the parsed [`Metadata`] and the gain map image's header.
//! [`reconstruction`] checks it against the base image and the budget, and
//! has the codec decode the gain map's pixels only when the requested
//! rendition needs them. [`GainMap::apply`] then turns the base image's
//! linear pixels into the alternate image.
//!
//! Both directions are supported: an SDR base image with a higher-headroom
//! HDR alternate image, and a PQ, HLG or linear HDR base image with a
//! lower-headroom alternate image. An unsupported or broken gain map leaves
//! the base image untouched and reports a [`GainMapSkipReason`].

use std::cmp::Ordering;

use jxl::api::{
    JxlColorEncoding, JxlColorProfile, JxlPrimaries, JxlTransferFunction, JxlWhitePoint,
    RenderingIntent,
};
use moxcms::{ColorProfile, DataColorSpace};

use super::pipeline::{cicp_primaries, lut_profile, working_profile};
use super::{GainMapSkipReason, GainMapStatus, MAX_FINITE_F16, Rendition, SourceDynamicRange};
use crate::metadata::xmp_properties;
use crate::units::usize_from_u32;

const FLAG_MULTICHANNEL: u8 = 0x80;
const FLAG_BASE_COLOR_SPACE: u8 = 0x40;

/// Gain map samples are decoded as 16-bit codes.
const MAX_CODE: f32 = 65_535.0;
/// 2^64 keeps both matrix products finite in f32 without clipping any value
/// that fits the canonical format.
const INTERMEDIATE_LIMIT: f32 = 18_446_744_073_709_551_616.0;
/// 2^32 bounds each matrix row so a product with `INTERMEDIATE_LIMIT` stays finite.
const MAX_ROW_SUM: f64 = 4_294_967_296.0;
/// Bound on ‖A‖∞ × ‖B‖∞. Real color spaces stay below 3 relative to BT.2020.
const MAX_CONDITION: f64 = 64.0;
const MAX_INVERSE_RESIDUAL: f64 = 1.0 / 65_536.0;
const HDRGM_NAMESPACE: &str = "http://ns.adobe.com/hdr-gain-map/1.0/";

type Reason = GainMapSkipReason;
type Matrix = [[f32; 3]; 3];

/// Facts about the base image that decide whether its gain map applies.
pub(super) struct BaseImage {
    pub(super) width: u32,
    pub(super) height: u32,
    /// The profile of the decoded samples when it is the file's own. Gains
    /// need its primaries. `None` when the decoder converted the samples.
    pub(super) profile: Option<JxlColorProfile>,
    pub(super) dynamic_range: SourceDynamicRange,
    /// Whether the gain map's pixels line up with the decoded base image.
    pub(super) aligned: bool,
}

/// What a container knows about its gain map before its pixels are decoded.
pub(super) struct Candidate {
    pub(super) metadata: Metadata,
    /// The alternate image's color profile, for gains in its color space.
    /// `None` inherits the base image's.
    pub(super) alternate: Option<JxlColorProfile>,
    /// The dimensions of the gain map as it lines up with the decoded base
    /// image.
    pub(super) width: usize,
    pub(super) height: usize,
    pub(super) channels: usize,
    /// Bytes the codec already holds for the gain map, such as its payload.
    pub(super) held_bytes: usize,
}

/// Decoded gain map samples, as 16-bit codes in row-major order.
struct Samples {
    data: Vec<u16>,
    width: usize,
    height: usize,
    channels: usize,
}

/// Checks a gain map against its base image and the budget, and decodes its
/// pixels with `decode` only when `rendition` asks for the image it
/// reconstructs. `decode` writes the gain map's 16-bit codes in row-major
/// order to a buffer of the candidate's dimensions.
///
/// `budget` bounds the held bytes and the decoded samples together.
/// `rendition` is read once, after every check that does not depend on it, so
/// both renditions classify a file the same way.
#[expect(clippy::cast_possible_truncation)] // The headroom is only reported.
pub(super) fn reconstruction(
    candidate: Candidate,
    base: &BaseImage,
    budget: usize,
    rendition: &dyn Fn() -> Rendition,
    decode: impl FnOnce(&mut [u16]) -> Result<(), Reason>,
) -> Result<(Option<GainMap>, GainMapStatus), Reason> {
    let metadata = candidate.metadata;
    let base_rendition = metadata.base_rendition(base.dynamic_range)?;
    // Nothing defines how a rotated base image aligns with its gain map.
    if !base.aligned {
        return Err(Reason::Unsupported);
    }
    let base_profile = base.profile.as_ref().ok_or(Reason::UnsupportedProfile)?;
    let space = GainSpace::for_profile(if metadata.base_color_space {
        base_profile
    } else {
        candidate.alternate.as_ref().unwrap_or(base_profile)
    })?;
    let Candidate {
        width,
        height,
        channels,
        ..
    } = candidate;
    if width == 0 || height == 0 || !matches!(channels, 1 | 3) {
        return Err(Reason::Malformed);
    }
    let count = width
        .checked_mul(height)
        .and_then(|pixels| pixels.checked_mul(channels))
        .ok_or(Reason::TooLarge)?;
    if count
        .checked_mul(size_of::<u16>())
        .and_then(|storage| storage.checked_add(candidate.held_bytes))
        .is_none_or(|total| total > budget)
    {
        return Err(Reason::TooLarge);
    }
    if rendition() == base_rendition {
        let status = GainMapStatus::Available {
            base: base_rendition,
        };
        return Ok((None, status));
    }
    let mut data = Vec::new();
    data.try_reserve_exact(count)
        .map_err(|_| Reason::OutOfMemory)?;
    data.resize(count, 0);
    decode(&mut data)?;
    let samples = Samples {
        data,
        width,
        height,
        channels,
    };
    let gain_map = GainMap::new(samples, &metadata, space, base, base_rendition);
    let status = GainMapStatus::Applied {
        base: base_rendition,
        headroom_stops: metadata.alternate_headroom as f32,
    };
    Ok((Some(gain_map), status))
}

/// Big-endian reads that report truncation as malformed data.
pub(super) struct Reader<'a>(pub(super) &'a [u8]);

impl<'a> Reader<'a> {
    pub(super) fn take(&mut self, count: usize) -> Result<&'a [u8], Reason> {
        let (head, tail) = self.0.split_at_checked(count).ok_or(Reason::Malformed)?;
        self.0 = tail;
        Ok(head)
    }

    fn array<const N: usize>(&mut self) -> Result<[u8; N], Reason> {
        Ok(self.take(N)?.try_into().expect("the length was checked"))
    }

    pub(super) fn u8(&mut self) -> Result<u8, Reason> {
        Ok(self.array::<1>()?[0])
    }

    pub(super) fn u16(&mut self) -> Result<u16, Reason> {
        Ok(u16::from_be_bytes(self.array()?))
    }

    pub(super) fn u32(&mut self) -> Result<u32, Reason> {
        Ok(u32::from_be_bytes(self.array()?))
    }

    /// A numerator, then a denominator that must not be zero.
    fn ratio(&mut self, signed: bool) -> Result<f64, Reason> {
        let numerator = self.u32()?;
        let numerator = if signed {
            f64::from(numerator.cast_signed())
        } else {
            f64::from(numerator)
        };
        match self.u32()? {
            0 => Err(Reason::Malformed),
            denominator => Ok(numerator / f64::from(denominator)),
        }
    }
}

/// A property of an XMP packet: its local name and its values.
pub(super) type XmpProperty = (String, Vec<String>);

/// The `hdrgm` properties of an XMP packet, empty when it has none.
pub(super) fn hdrgm_properties(xmp: &[u8]) -> Result<Vec<XmpProperty>, Reason> {
    xmp_properties(xmp, HDRGM_NAMESPACE).map_err(|_| Reason::Malformed)
}

/// ISO 21496-1 gain map metadata, version 0.
pub(super) struct Metadata {
    /// Gains apply in the base image's color space, otherwise the alternate's.
    pub(super) base_color_space: bool,
    base_headroom: f64,
    alternate_headroom: f64,
    channels: [Channel; 3],
}

/// One channel's parameters, as the f32 values the pixels are computed with.
#[derive(Clone, Copy)]
struct Channel {
    gain_min: f32,
    gain_max: f32,
    /// 1 / gamma.
    exponent: f32,
    base_offset: f32,
    alternate_offset: f32,
}

impl Metadata {
    /// Parses the binary form, which JPEG XL and JPEG store alike.
    pub(super) fn parse_iso21496(bytes: &[u8]) -> Result<Self, Reason> {
        let mut reader = Reader(bytes);
        let minimum_version = reader.u16()?;
        let _writer_version = reader.u16()?;
        let flags = reader.u8()?;
        // Reserved bits include the legacy layouts, which are not parsed.
        if minimum_version != 0 || flags & !(FLAG_MULTICHANNEL | FLAG_BASE_COLOR_SPACE) != 0 {
            return Err(Reason::Unsupported);
        }
        let base_headroom = reader.ratio(false)?;
        let alternate_headroom = reader.ratio(false)?;
        let first = Channel::parse(&mut reader)?;
        let channels = if flags & FLAG_MULTICHANNEL == 0 {
            [first; 3]
        } else {
            [
                first,
                Channel::parse(&mut reader)?,
                Channel::parse(&mut reader)?,
            ]
        };
        Ok(Self {
            base_color_space: flags & FLAG_BASE_COLOR_SPACE != 0,
            base_headroom,
            alternate_headroom,
            channels,
        })
    }

    /// Parses the `hdrgm` XMP properties of Ultra HDR and Adobe gain maps,
    /// version 1.0, with the defaults of the Ultra HDR specification. They
    /// describe an SDR base image, and gains always apply in its color space.
    #[expect(clippy::cast_possible_truncation)] // Numbers apply as f32.
    pub(super) fn parse_hdrgm(properties: &[XmpProperty]) -> Result<Self, Reason> {
        let values = |name: &str| {
            properties
                .iter()
                .find(|(key, _)| key == name)
                .map(|(_, values)| values.as_slice())
        };
        if !matches!(values("Version"), Some([version]) if version == "1.0") {
            return Err(Reason::Unsupported);
        }
        match values("BaseRenditionIsHDR") {
            None => {}
            Some([value]) if value.eq_ignore_ascii_case("false") => {}
            Some([value]) if value.eq_ignore_ascii_case("true") => {
                return Err(Reason::Unsupported);
            }
            Some(_) => return Err(Reason::Malformed),
        }
        // Numbers must be finite as the f32 values they apply as.
        let number = |value: &String| {
            value
                .parse::<f64>()
                .ok()
                .filter(|value| (*value as f32).is_finite())
                .ok_or(Reason::Malformed)
        };
        let scalar = |name: &str, default: Option<f64>| match values(name) {
            None => default.ok_or(Reason::Malformed),
            Some([value]) => number(value),
            Some(_) => Err(Reason::Malformed),
        };
        // One value for all channels, or one per channel as an `rdf:Seq`.
        let per_channel = |name: &str, default: Option<f64>| match values(name) {
            None => default.map(|value| [value; 3]).ok_or(Reason::Malformed),
            Some([value]) => Ok([number(value)?; 3]),
            Some([red, green, blue]) => Ok([number(red)?, number(green)?, number(blue)?]),
            Some(_) => Err(Reason::Malformed),
        };
        let gain_min = per_channel("GainMapMin", Some(0.0))?;
        let gain_max = per_channel("GainMapMax", None)?;
        let gamma = per_channel("Gamma", Some(1.0))?;
        let base_offset = per_channel("OffsetSDR", Some(1.0 / 64.0))?;
        let alternate_offset = per_channel("OffsetHDR", Some(1.0 / 64.0))?;
        // The capacities are the headrooms of the two images, in stops.
        let base_headroom = scalar("HDRCapacityMin", Some(0.0))?;
        let alternate_headroom = scalar("HDRCapacityMax", None)?;
        // Ultra HDR requires offsets of at least 0 and capacities of at least
        // 0, the maximum above the minimum. ISO 21496-1 allows negative
        // offsets, so only XMP checks them.
        if base_offset
            .iter()
            .chain(&alternate_offset)
            .any(|offset| *offset < 0.0)
            || !(0.0..alternate_headroom).contains(&base_headroom)
        {
            return Err(Reason::Malformed);
        }
        let [red, green, blue] = [0, 1, 2].map(|channel| {
            Channel::new(
                gain_min[channel],
                gain_max[channel],
                gamma[channel],
                base_offset[channel],
                alternate_offset[channel],
            )
        });
        Ok(Self {
            base_color_space: true,
            base_headroom,
            alternate_headroom,
            channels: [red?, green?, blue?],
        })
    }

    /// The rendition of the base image. The image with more headroom is the
    /// HDR one, and the base image's transfer must agree with that. Linear
    /// can encode SDR images too, but linear base images are supported only
    /// as the HDR image.
    fn base_rendition(&self, base_range: SourceDynamicRange) -> Result<Rendition, Reason> {
        // Unsigned ratios are never NaN or -0.0, so the total order is exact.
        match (
            base_range,
            self.alternate_headroom.total_cmp(&self.base_headroom),
        ) {
            (_, Ordering::Equal) => Err(Reason::NoHeadroom),
            (SourceDynamicRange::Sdr, Ordering::Greater) => Ok(Rendition::Sdr),
            (
                SourceDynamicRange::Pq | SourceDynamicRange::Hlg | SourceDynamicRange::Linear,
                Ordering::Less,
            ) => Ok(Rendition::Hdr),
            _ => Err(Reason::Unsupported),
        }
    }
}

impl Channel {
    fn parse(reader: &mut Reader<'_>) -> Result<Self, Reason> {
        Self::new(
            reader.ratio(true)?,
            reader.ratio(true)?,
            reader.ratio(false)?,
            reader.ratio(true)?,
            reader.ratio(true)?,
        )
    }

    #[expect(clippy::cast_possible_truncation)] // Gains apply in f32, like the pixels.
    fn new(
        gain_min: f64,
        gain_max: f64,
        gamma: f64,
        base_offset: f64,
        alternate_offset: f64,
    ) -> Result<Self, Reason> {
        let channel = Self {
            gain_min: gain_min as f32,
            gain_max: gain_max as f32,
            exponent: (1.0 / gamma) as f32,
            base_offset: base_offset as f32,
            alternate_offset: alternate_offset as f32,
        };
        // An HDR base image divides by the gains, so 2^gain and 2^-gain must
        // both be finite and above zero in f32. That holds exactly when
        // 2^|gain| is finite, below 128 stops. Rationals always give finite
        // exponents and offsets, but XMP numbers may not.
        let usable = |gain: f32| gain.abs().exp2().is_finite();
        if gamma <= 0.0
            || gain_min > gain_max
            || !usable(channel.gain_min)
            || !usable(channel.gain_max)
            || !channel.exponent.is_finite()
            || !channel.base_offset.is_finite()
            || !channel.alternate_offset.is_finite()
        {
            return Err(Reason::Malformed);
        }
        Ok(channel)
    }

    /// The linear gain for a normalized gain map sample, raised to `weight`,
    /// which is 1 or -1.
    ///
    /// The clamps keep every step inside the range validated while parsing,
    /// so the result is positive and finite: filtering can round a sample
    /// past 1, and the sum can round past the largest gain.
    fn multiplier(&self, sample: f32, weight: f32) -> f32 {
        let shaped = sample.clamp(0.0, 1.0).powf(self.exponent);
        let log_gain = (self.gain_min + shaped * (self.gain_max - self.gain_min))
            .clamp(self.gain_min, self.gain_max);
        (log_gain * weight).exp2()
    }
}

/// Matrices between linear BT.2020 and the linear color space gains apply in.
struct GainSpace {
    to_gain: Matrix,
    from_gain: Matrix,
}

impl GainSpace {
    /// `None` when gains apply in linear BT.2020 itself.
    fn for_profile(profile: &JxlColorProfile) -> Result<Option<Self>, Reason> {
        let matrix = match profile {
            JxlColorProfile::Simple(
                encoding @ JxlColorEncoding::RgbColorSpace {
                    white_point,
                    primaries,
                    ..
                },
            ) => {
                if *white_point == JxlWhitePoint::D65 && *primaries == JxlPrimaries::BT2100 {
                    return Ok(None);
                }
                // The ICC profile `jxl` writes for the linear form is a
                // matrix with curves, also for PQ and HLG.
                JxlColorProfile::Simple(encoding.with_linear_tf())
                    .try_as_icc()
                    .and_then(|icc| ColorProfile::new_from_slice(&icc).ok())
                    .and_then(|icc| working_space_matrix(&icc))
            }
            JxlColorProfile::Icc(icc) => {
                let matrix = ColorProfile::new_from_slice(icc)
                    .ok()
                    .as_ref()
                    .and_then(working_space_matrix);
                if matrix.is_none() {
                    // A LUT profile, such as the PQ profile libultrahdr gives
                    // an alternate image, may still name its primaries in a
                    // CICP tag. Gains need nothing else of it.
                    let (white_point, primaries) = icc_cicp_primaries(icc)
                        .and_then(cicp_primaries)
                        .ok_or(Reason::UnsupportedProfile)?;
                    let encoding = JxlColorEncoding::RgbColorSpace {
                        white_point,
                        primaries,
                        transfer_function: JxlTransferFunction::Linear,
                        rendering_intent: RenderingIntent::Relative,
                    };
                    return Self::for_profile(&JxlColorProfile::Simple(encoding));
                }
                matrix
            }
            JxlColorProfile::Simple(_) => None,
        };
        matrix
            .and_then(Self::from_matrix)
            .map(Some)
            .ok_or(Reason::UnsupportedProfile)
    }

    /// Rejects matrices that could overflow or lose accuracy. `from_gain`
    /// maps the gain color space to linear BT.2020.
    #[expect(clippy::cast_possible_truncation)] // Checked below on the stored f32 values.
    fn from_matrix(from_gain: [[f64; 3]; 3]) -> Option<Self> {
        let to_gain = inverse(&from_gain)?;
        let narrow = |matrix: [[f64; 3]; 3]| matrix.map(|row| row.map(|value| value as f32));
        let space = Self {
            to_gain: narrow(to_gain),
            from_gain: narrow(from_gain),
        };
        let norms = [row_sum_norm(&space.to_gain), row_sum_norm(&space.from_gain)];
        (norms.iter().all(|norm| *norm <= MAX_ROW_SUM)
            && norms[0] * norms[1] <= MAX_CONDITION
            && inverse_residual(&space.to_gain, &space.from_gain) <= MAX_INVERSE_RESIDUAL
            && inverse_residual(&space.from_gain, &space.to_gain) <= MAX_INVERSE_RESIDUAL)
            .then_some(space)
    }
}

/// The matrix from the linear RGB of a matrix-shaper ICC profile to linear
/// BT.2020, the one `ColorConversion` converts base images with. `None` for
/// other profiles: gray, Lab and LUT profiles reduce to no RGB matrix.
fn working_space_matrix(source: &ColorProfile) -> Option<[[f64; 3]; 3]> {
    if lut_profile(source)
        || source.color_space != DataColorSpace::Rgb
        || source.pcs != DataColorSpace::Xyz
    {
        return None;
    }
    let target = ColorProfile::new_from_slice(&working_profile().try_as_icc()?).ok()?;
    Some(source.transform_matrix(&target).v)
}

/// The color primaries code point of the CICP tag of an RGB ICC profile. It
/// is read from the bytes, because `moxcms` rejects some profiles that carry
/// one, such as the PQ profile of libultrahdr. The header and the tag are
/// checked as ICC.1:2022 lays them out.
fn icc_cicp_primaries(icc: &[u8]) -> Option<u8> {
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
    let cicp = icc
        .get(u32_of(&tag[4..])?..)?
        .get(..u32_of(&tag[8..])?)?
        .get(..12)?;
    // The type signature and four reserved bytes precede the primaries, the
    // transfer, the matrix coefficients, which are 0 for RGB samples, and the
    // range.
    (cicp[..4] == *b"cicp" && cicp[10] == 0).then_some(cicp[8])
}

/// `None` for a singular matrix. `moxcms` would substitute the identity.
#[expect(clippy::many_single_char_names)] // The usual names of a 3x3 matrix's entries.
fn inverse(matrix: &[[f64; 3]; 3]) -> Option<[[f64; 3]; 3]> {
    let [[a, b, c], [d, e, f], [g, h, i]] = *matrix;
    let determinant = a * (e * i - f * h) - b * (d * i - f * g) + c * (d * h - e * g);
    if determinant == 0.0 || !determinant.is_finite() {
        return None;
    }
    let inverse = [
        [e * i - f * h, c * h - b * i, b * f - c * e],
        [f * g - d * i, a * i - c * g, c * d - a * f],
        [d * h - e * g, b * g - a * h, a * e - b * d],
    ]
    .map(|row| row.map(|value| value / determinant));
    inverse
        .as_flattened()
        .iter()
        .all(|value| value.is_finite())
        .then_some(inverse)
}

/// The largest absolute row sum. NaN and infinity compare above every bound.
fn row_sum_norm(matrix: &Matrix) -> f64 {
    matrix
        .iter()
        .map(|row| row.iter().map(|value| f64::from(value.abs())).sum::<f64>())
        .fold(0.0, |norm, sum| {
            if sum > norm || sum.is_nan() {
                sum
            } else {
                norm
            }
        })
}

/// ‖left · right − I‖∞.
fn inverse_residual(left: &Matrix, right: &Matrix) -> f64 {
    (0..3)
        .map(|row| {
            (0..3)
                .map(|column| {
                    let product: f64 = (0..3)
                        .map(|k| f64::from(left[row][k]) * f64::from(right[k][column]))
                        .sum();
                    (product - f64::from(u8::from(row == column))).abs()
                })
                .sum::<f64>()
        })
        .fold(0.0, f64::max)
}

fn multiply(matrix: &Matrix, vector: [f32; 3]) -> [f32; 3] {
    matrix.map(|row| row[0] * vector[0] + row[1] * vector[1] + row[2] * vector[2])
}

/// Maps base image pixel centers onto one axis of the gain map.
struct Axis {
    scale: f64,
    last: usize,
}

impl Axis {
    #[expect(clippy::cast_precision_loss)] // Image dimensions are far below 2^52.
    fn new(map: usize, base: u32) -> Self {
        Self {
            scale: map as f64 / f64::from(base),
            last: map - 1,
        }
    }

    /// The two samples around a base coordinate and the weight of the second.
    #[expect(
        clippy::cast_possible_truncation,
        clippy::cast_precision_loss,
        clippy::cast_sign_loss
    )] // The position is clamped to the map before it is truncated.
    fn locate(&self, base: usize) -> (usize, usize, f32) {
        let position = ((base as f64 + 0.5) * self.scale - 0.5).clamp(0.0, self.last as f64);
        let lower = position as usize;
        (
            lower,
            (lower + 1).min(self.last),
            (position - lower as f64) as f32,
        )
    }
}

/// A decoded gain map, ready to reconstruct the alternate image.
pub(super) struct GainMap {
    samples: Samples,
    channels: [Channel; 3],
    space: Option<GainSpace>,
    base_width: usize,
    /// `None` when the gain map has the base image's dimensions.
    resampling: Option<(Axis, Axis)>,
    /// Gains store log2(HDR / SDR) whichever image is the base. So they
    /// multiply an SDR base image with weight 1 and divide an HDR base image
    /// with weight -1.
    weight: f32,
    /// Whether the alternate image is SDR, without headroom above reference
    /// white. Only an HDR base image can have such an alternate image.
    pub(super) reconstructs_sdr: bool,
}

impl GainMap {
    fn new(
        samples: Samples,
        metadata: &Metadata,
        space: Option<GainSpace>,
        base: &BaseImage,
        base_rendition: Rendition,
    ) -> Self {
        let base_width = usize_from_u32(base.width);
        let base_height = usize_from_u32(base.height);
        let resampling =
            ((samples.width, samples.height) != (base_width, base_height)).then(|| {
                (
                    Axis::new(samples.width, base.width),
                    Axis::new(samples.height, base.height),
                )
            });
        Self {
            samples,
            channels: metadata.channels,
            space,
            base_width,
            resampling,
            weight: match base_rendition {
                Rendition::Sdr => 1.0,
                Rendition::Hdr => -1.0,
            },
            reconstructs_sdr: metadata.alternate_headroom == 0.0,
        }
    }

    /// Reconstructs the alternate image in place.
    ///
    /// `rgb` holds unpremultiplied linear BT.2020 pixels in reference-white
    /// units, in row-major order from pixel `first_pixel` of the base image.
    /// Finite input always gives finite output within the canonical range.
    pub(super) fn apply(&self, rgb: &mut [f32], first_pixel: usize) {
        for (offset, pixel) in rgb.as_chunks_mut::<3>().0.iter_mut().enumerate() {
            let index = first_pixel + offset;
            let gains = self.gains(index % self.base_width, index / self.base_width);
            let mut value = [pixel[0], pixel[1], pixel[2]]
                .map(|value| value.clamp(-INTERMEDIATE_LIMIT, INTERMEDIATE_LIMIT));
            if let Some(space) = &self.space {
                value = multiply(&space.to_gain, value);
            }
            for (channel, parameters) in self.channels.iter().enumerate() {
                value[channel] = ((value[channel] + parameters.base_offset) * gains[channel]
                    - parameters.alternate_offset)
                    .clamp(-INTERMEDIATE_LIMIT, INTERMEDIATE_LIMIT);
            }
            // Gains do not commute with a color matrix, so map back afterwards.
            if let Some(space) = &self.space {
                value = multiply(&space.from_gain, value);
            }
            for (output, value) in pixel.iter_mut().zip(value) {
                *output = value.clamp(-MAX_FINITE_F16, MAX_FINITE_F16);
            }
        }
    }

    fn code(&self, x: usize, y: usize, channel: usize) -> u16 {
        let channel = channel.min(self.samples.channels - 1);
        self.samples.data[(y * self.samples.width + x) * self.samples.channels + channel]
    }

    /// Linear gains at one base image pixel.
    fn gains(&self, x: usize, y: usize) -> [f32; 3] {
        let Some((columns, rows)) = &self.resampling else {
            return std::array::from_fn(|channel| {
                self.gain(channel, f32::from(self.code(x, y, channel)))
            });
        };
        let (x0, x1, tx) = columns.locate(x);
        let (y0, y1, ty) = rows.locate(y);
        let mix = |a: u16, b: u16, weight: f32| {
            let (a, b) = (f32::from(a), f32::from(b));
            a + (b - a) * weight
        };
        std::array::from_fn(|channel| {
            let top = mix(self.code(x0, y0, channel), self.code(x1, y0, channel), tx);
            let bottom = mix(self.code(x0, y1, channel), self.code(x1, y1, channel), tx);
            self.gain(channel, top + (bottom - top) * ty)
        })
    }

    /// The gain for a sample code, which is fractional between gain map pixels.
    fn gain(&self, channel: usize, code: f32) -> f32 {
        self.channels[channel].multiplier(code / MAX_CODE, self.weight)
    }
}

#[cfg(test)]
mod tests;
