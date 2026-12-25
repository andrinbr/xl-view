//! Converting CMYK rows to the working space.
//!
//! The canonical buffer has no room for a fourth ink, so CMYK rows convert on
//! their way into it instead of in place afterwards. They arrive as linear
//! BT.2020, which the shared conversion leaves as it is. JPEG XL has no rows to
//! convert on the way, so it decodes black to a plane of its own and converts
//! in place.

use std::sync::Arc;

use half::slice::{HalfBitsSliceExt, HalfFloatSliceExt};
use jxl::api::JxlColorProfile;
use moxcms::{
    BarycentricWeightScale, ColorProfile, Layout, RenderingIntent, TransformF32Executor,
    TransformOptions,
};
use rayon::prelude::*;

use super::DecodeError;
use super::pipeline::{bt2020_luminance, profile_error, working_profile};
use super::rows::RowSamples;

/// Describes images without a profile, which only a guess can show. It stands
/// for North American magazine printing (SWOP). The common European standard
/// (FOGRA39) is close to it, with a mean Delta E of 4, so one profile serves
/// both. From <https://github.com/saucecontrol/Compact-ICC-Profiles>, CC0.
pub(super) const DEFAULT_PROFILE: &[u8] =
    include_bytes!("../../assets/icc/CGATS001Compat-v2-micro.icc");

/// Pixels per parallel piece of a row, which convert in buffers on the stack.
const PIECE_PIXELS: usize = 1_024;

/// The luminance of L* 50. Black ink prints darker, so a lighter black comes
/// from a broken profile, and compensating all of it would ruin the image.
const MAX_BLACK: f32 = 0.184;

pub(super) struct CmykConverter {
    transform: Arc<TransformF32Executor>,
    /// The luminance of printed black.
    black: f32,
}

impl CmykConverter {
    pub(super) fn new(profile: &JxlColorProfile) -> Result<Self, DecodeError> {
        let parse = |profile: &JxlColorProfile| {
            let icc = profile
                .try_as_icc()
                .ok_or_else(|| profile_error("missing ICC profile"))?;
            ColorProfile::new_from_slice(&icc).map_err(profile_error)
        };
        let source = parse(profile)?;
        let target = parse(&working_profile())?;
        let options = |rendering_intent| TransformOptions {
            rendering_intent,
            prefer_fixed_point: false,
            // The default rounds every ink to 8 bits, also those of 16-bit
            // images.
            barycentric_weight_scale: BarycentricWeightScale::High,
            // Keeps colors outside BT.2020, which have negative components.
            allow_extended_range_rgb_xyz: true,
            ..Default::default()
        };
        // moxcms takes CMYK in the layout of RGBA. The intent in the profile's
        // header is ignored, unlike for RGB. It is a default of the profile
        // maker, and print profiles often name the perceptual one, which is not
        // made for the compensation below.
        let transform = source
            .create_transform_f32(
                Layout::Rgba,
                &target,
                Layout::Rgb,
                options(RenderingIntent::RelativeColorimetric),
            )
            .map_err(profile_error)?;
        // Printed black reflects some light and would look gray on a screen.
        // Black point compensation darkens it to 0, but moxcms has none for
        // CMYK. To find the printed black, ask the profile for the inks of
        // black and convert them back. The perceptual intent gives the inks,
        // because it maps black to the darkest printable color. Some profiles,
        // such as the default one, cannot give inks. Their printed black is
        // unknown, so they stay as they are.
        let mut inks = [0.0; 4];
        let mut black = [0.0; 3];
        let black = target
            .create_transform_f32(
                Layout::Rgb,
                &source,
                Layout::Rgba,
                options(RenderingIntent::Perceptual),
            )
            .and_then(|to_inks| to_inks.transform(&[0.0; 3], &mut inks))
            .and_then(|()| transform.transform(&inks, &mut black))
            .map_or(0.0, |()| bt2020_luminance(&black).clamp(0.0, MAX_BLACK));
        Ok(Self { transform, black })
    }

    /// Converts a row of inks, where 0 is no ink, to the f16 bits of RGB. With
    /// `alpha`, a fifth sample follows the inks, which stays as it is.
    pub(super) fn convert(
        &self,
        row: &[u8],
        layout: RowSamples,
        alpha: bool,
        output: &mut Vec<u16>,
    ) {
        let ink_bytes = if matches!(layout, RowSamples::U8) {
            1
        } else {
            2
        };
        let ink = |bytes: &[u8]| match layout {
            RowSamples::U8 => f32::from(bytes[0]) / 255.0,
            RowSamples::U16Be => f32::from(u16::from_be_bytes([bytes[0], bytes[1]])) / 65_535.0,
            RowSamples::U16Ne => f32::from(u16::from_ne_bytes([bytes[0], bytes[1]])) / 65_535.0,
        };
        let channels = 3 + usize::from(alpha);
        let pixel_bytes = (channels + 1) * ink_bytes;
        output.resize(row.len() / pixel_bytes * channels, 0);
        output
            .par_chunks_mut(PIECE_PIXELS * channels)
            .zip(row.par_chunks(PIECE_PIXELS * pixel_bytes))
            .for_each(|(output, row)| {
                let mut inks = [0.0; PIECE_PIXELS * 4];
                let mut rgb = [0.0; PIECE_PIXELS * 3];
                let pixels = output.len() / channels;
                let inks = &mut inks[..pixels * 4];
                let rgb = &mut rgb[..pixels * 3];
                let stored = row.chunks_exact(pixel_bytes);
                for (inks, pixel) in inks.as_chunks_mut::<4>().0.iter_mut().zip(stored.clone()) {
                    *inks = std::array::from_fn(|index| ink(&pixel[index * ink_bytes..]));
                }
                self.convert_piece(inks, rgb);
                let output = output.reinterpret_cast_mut::<half::f16>();
                if alpha {
                    let pixels = output.as_chunks_mut().0.iter_mut().zip(stored);
                    for ((output, pixel), [red, green, blue]) in pixels.zip(rgb.as_chunks().0) {
                        let alpha = ink(&pixel[4 * ink_bytes..]);
                        *output = [*red, *green, *blue, alpha].map(half::f16::from_f32);
                    }
                } else {
                    output.convert_from_f32_slice(rgb);
                }
            });
    }

    /// Converts displayed pixels in place. `samples` holds f16 bits with CMY
    /// in place of RGB, and 0 is full ink, the polarity of JPEG XL.
    pub(super) fn convert_in_place(&self, samples: &mut [u16], channels: usize, black: &[u16]) {
        let ink = |bits| 1.0 - half::f16::from_bits(bits).to_f32().clamp(0.0, 1.0);
        samples
            .par_chunks_mut(PIECE_PIXELS * channels)
            .zip(black.par_chunks(PIECE_PIXELS))
            .for_each(|(samples, black)| {
                let mut inks = [0.0; PIECE_PIXELS * 4];
                let mut rgb = [0.0; PIECE_PIXELS * 3];
                let inks = &mut inks[..black.len() * 4];
                let rgb = &mut rgb[..black.len() * 3];
                let pixels = samples.chunks_exact(channels).zip(black);
                for (inks, (pixel, black)) in inks.as_chunks_mut().0.iter_mut().zip(pixels) {
                    *inks = [pixel[0], pixel[1], pixel[2], *black].map(ink);
                }
                self.convert_piece(inks, rgb);
                // A fourth channel is alpha and stays as it is.
                let pixels = samples.chunks_exact_mut(channels);
                for (pixel, rgb) in pixels.zip(rgb.as_chunks::<3>().0) {
                    pixel[..3]
                        .copy_from_slice(&rgb.map(|value| half::f16::from_f32(value).to_bits()));
                }
            });
    }

    fn convert_piece(&self, inks: &[f32], rgb: &mut [f32]) {
        self.transform
            .transform(inks, rgb)
            .expect("both sides have the same number of pixels");
        for value in rgb {
            *value = (*value - self.black) / (1.0 - self.black);
        }
    }
}

#[cfg(test)]
mod tests {
    use moxcms::{
        DataColorSpace, LutDataType, LutStore, LutType, LutWarehouse, Matrix3d, ProfileClass,
    };

    use super::*;

    /// A table between CMYK and Lab with straight curves and two nodes per
    /// channel. The moxcms writer damages 8-bit tables, so it has 16 bits.
    fn table(inputs: u8, outputs: u8, nodes: Vec<u16>) -> LutWarehouse {
        let curves = |channels| LutStore::Store16([0, u16::MAX].repeat(usize::from(channels)));
        LutWarehouse::Lut(LutDataType {
            num_input_channels: inputs,
            num_output_channels: outputs,
            num_clut_grid_points: 2,
            matrix: Matrix3d::IDENTITY,
            num_input_table_entries: 2,
            num_output_table_entries: 2,
            input_table: curves(inputs),
            clut_table: LutStore::Store16(nodes),
            output_table: curves(outputs),
            lut_type: LutType::Lut16,
        })
    }

    #[test]
    fn printed_black_shows_as_black() {
        // Only the last ink matters. All of it prints L* 20 instead of the
        // 100 of the paper, and black asks for all of it.
        let lab = |ink| [if ink % 2 == 1 { 0x3300 } else { 0xff00 }, 0x8000, 0x8000];
        let inks = |lab| [0, 0, 0, if lab < 4 { u16::MAX } else { 0 }];
        let mut profile = ColorProfile::new_srgb();
        profile.profile_class = ProfileClass::OutputDevice;
        profile.color_space = DataColorSpace::Cmyk;
        profile.pcs = DataColorSpace::Lab;
        profile.lut_a_to_b_perceptual = Some(table(4, 3, (0..16).flat_map(lab).collect()));
        profile.lut_b_to_a_perceptual = Some(table(3, 4, (0..8).flat_map(inks).collect()));
        let assert_shows = |profile: &ColorProfile, expected: [f32; 3]| {
            let icc = JxlColorProfile::Icc(profile.encode().unwrap());
            let mut output = Vec::new();
            CmykConverter::new(&icc).unwrap().convert(
                &[0, 0, 0, 0, 0, 0, 0, 128, 0, 0, 0, 255],
                RowSamples::U8,
                false,
                &mut output,
            );
            for (pixel, expected) in output.as_chunks::<3>().0.iter().zip(expected) {
                let green = half::f16::from_bits(pixel[1]).to_f32();
                assert!((green - expected).abs() < 0.002, "{green} != {expected}");
            }
        };
        assert_shows(&profile, [1.0, 0.258, 0.0]);
        // A profile that cannot give inks keeps its printed black.
        profile.lut_b_to_a_perceptual = None;
        assert_shows(&profile, [1.0, 0.280, 0.030]);
    }
}
