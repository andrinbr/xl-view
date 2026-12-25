//! Placing the rows a codec decodes in the canonical buffer.
//!
//! Codecs whose decoder leaves the image as stored hand over rows of
//! interleaved samples. A [`RowWriter`] expands them to 16-bit samples, gray
//! to RGB, and turns the image by its EXIF orientation on the way.

use half::f16;

use super::cmyk::CmykConverter;

/// Turns a float sample that is not a finite number into one that is. Files can
/// hold a few infinite or undefined samples, which must not hide the whole
/// image.
pub(super) fn finite_sample(value: f16) -> f16 {
    if value.is_finite() {
        value
    } else if value.is_nan() {
        f16::ZERO
    } else {
        f16::MAX.copysign(value)
    }
}

/// An EXIF orientation, for codecs whose decoder leaves the image as stored.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) struct Orientation(u32);

impl Orientation {
    /// For codecs whose decoder turns the image itself.
    pub(super) const IDENTITY: Self = Self(1);

    /// Values outside 1 to 8 leave the image as stored.
    pub(super) fn from_exif(value: Option<u32>) -> Self {
        Self(value.filter(|value| (1..=8).contains(value)).unwrap_or(1))
    }

    /// Orientations 5 to 8 turn the image by a quarter, which swaps its sides.
    fn transposes(self) -> bool {
        self.0 >= 5
    }

    /// The dimensions of the displayed image.
    pub(super) fn oriented_size(self, width: u32, height: u32) -> (u32, u32) {
        if self.transposes() {
            (height, width)
        } else {
            (width, height)
        }
    }

    /// Where the pixels of a stored `width` by `height` image land in the
    /// displayed image.
    pub(super) fn pixel_map(self, width: u32, height: u32) -> PixelMap {
        let (width, height) = (i64::from(width), i64::from(height));
        let last = width * height - 1;
        // The displayed index of stored pixel (x, y) is origin + x step_x + y
        // step_y. Mirrors start at the far end of a row or column and step
        // backwards. Quarter turns step through displayed columns, whose
        // rows are `height` pixels wide.
        let (origin, step_x, step_y) = match self.0 {
            2 => (width - 1, -1, width),
            3 => (last, -1, -width),
            4 => (last + 1 - width, 1, -width),
            5 => (0, height, 1),
            6 => (height - 1, height, -1),
            7 => (last, -height, -1),
            8 => (last + 1 - height, -height, 1),
            _ => (0, 1, width),
        };
        PixelMap {
            origin,
            step_x,
            step_y,
        }
    }
}

/// Maps stored pixel coordinates to indices of the displayed image.
#[derive(Clone, Copy)]
pub(super) struct PixelMap {
    origin: i64,
    step_x: i64,
    step_y: i64,
}

impl PixelMap {
    /// The displayed index of stored pixel (`x`, `y`), and the step to the
    /// displayed index of the pixel `x_step` further right. (`x`, `y`) must lie
    /// inside the stored image, which is not checked.
    pub(super) fn row_start(&self, x: u32, y: u32, x_step: u32) -> (usize, isize) {
        let index = self.origin + i64::from(x) * self.step_x + i64::from(y) * self.step_y;
        (
            usize::try_from(index).expect("the pixel lies inside the image"),
            isize::try_from(self.step_x * i64::from(x_step)).expect("a step fits the image"),
        )
    }
}

/// How the rows of a codec store their samples.
#[derive(Clone, Copy)]
pub(super) enum RowSamples {
    U8,
    /// Big-endian, as PNG stores them.
    U16Be,
    /// In the byte order of the host. Holds integers or f16 bits.
    U16Ne,
}

/// Writes stored rows to their displayed place in the canonical buffer.
pub(super) struct RowWriter<'a> {
    samples: &'a mut [u16],
    pixel_map: PixelMap,
    write_row: WriteRow,
    narrow_range: bool,
    layout: RowSamples,
    cmyk: Option<&'a CmykConverter>,
    alpha: bool,
    /// The current row after `cmyk`.
    converted: Vec<u16>,
}

type WriteRow = fn(&[u8], &mut [u16], usize, isize, bool);

impl<'a> RowWriter<'a> {
    /// Rows have one gray or three color samples per pixel, then alpha if the
    /// image has it. With `cmyk` four inks take the place of the color, which
    /// it converts them to.
    ///
    /// Picking the row copy once per image keeps the checks for the sample
    /// layout out of the pixel loop, which halves the time of the copy.
    pub(super) fn new(
        samples: &'a mut [u16],
        pixel_map: PixelMap,
        layout: RowSamples,
        gray: bool,
        alpha: bool,
        narrow_range: bool,
        cmyk: Option<&'a CmykConverter>,
    ) -> Self {
        let channels = if gray { 1 } else { 3 } + usize::from(alpha);
        let written = if cmyk.is_some() {
            RowSamples::U16Ne
        } else {
            layout
        };
        let write_row = match written {
            RowSamples::U8 => row_copy::<false, false>(channels),
            RowSamples::U16Be => row_copy::<true, true>(channels),
            RowSamples::U16Ne => row_copy::<true, false>(channels),
        };
        Self {
            samples,
            pixel_map,
            write_row,
            narrow_range,
            layout,
            cmyk,
            alpha,
            converted: Vec::new(),
        }
    }

    /// Writes `row`, which holds the stored pixels from (`x`, `y`) on, each
    /// `x_step` columns right of the one before.
    pub(super) fn write(&mut self, x: u32, y: u32, x_step: u32, row: &[u8]) {
        let (index, step) = self.pixel_map.row_start(x, y, x_step);
        let row = if let Some(cmyk) = self.cmyk {
            cmyk.convert(row, self.layout, self.alpha, &mut self.converted);
            bytemuck::cast_slice(&self.converted)
        } else {
            row
        };
        (self.write_row)(row, self.samples, index, step, self.narrow_range);
    }
}

fn row_copy<const WIDE: bool, const BIG_ENDIAN: bool>(channels: usize) -> WriteRow {
    match channels {
        1 => write_row::<WIDE, BIG_ENDIAN, 1>,
        2 => write_row::<WIDE, BIG_ENDIAN, 2>,
        3 => write_row::<WIDE, BIG_ENDIAN, 3>,
        _ => write_row::<WIDE, BIG_ENDIAN, 4>,
    }
}

/// Writes one decoded row of `SAMPLES` samples per pixel to `samples`, from
/// pixel `index` on in steps of `step` pixels. The samples have 16 bits if
/// `WIDE`.
fn write_row<const WIDE: bool, const BIG_ENDIAN: bool, const SAMPLES: usize>(
    row: &[u8],
    samples: &mut [u16],
    mut index: usize,
    step: isize,
    narrow_range: bool,
) {
    // 8-bit full range scales 255 to 65,535 exactly. 8-bit narrow range scales
    // by 256, which puts black and white at 4,096 and 60,160, where
    // `SampleFormat::Narrow16` expects them. Alpha is always full range.
    let (color_scale, alpha_scale) = match (WIDE, narrow_range) {
        (true, _) => (1, 1),
        (false, true) => (256, 257),
        (false, false) => (257, 257),
    };
    // Gray and gray with alpha have 1 and 2 samples. Alpha is the last one.
    let gray = SAMPLES < 3;
    let alpha = matches!(SAMPLES, 2 | 4);
    let channels = 3 + usize::from(alpha);
    let sample_bytes = if WIDE { 2 } else { 1 };
    let code = |bytes: &[u8]| match (WIDE, BIG_ENDIAN) {
        (false, _) => u16::from(bytes[0]),
        (true, true) => u16::from_be_bytes([bytes[0], bytes[1]]),
        (true, false) => u16::from_ne_bytes([bytes[0], bytes[1]]),
    };
    // A row of an upright color image is one run of samples with one scale,
    // which the compiler vectorizes.
    if step == 1 && !gray && color_scale == alpha_scale {
        let stored = row.chunks_exact(sample_bytes);
        let destination = &mut samples[index * channels..][..stored.len()];
        for (sample, bytes) in destination.iter_mut().zip(stored) {
            *sample = code(bytes) * color_scale;
        }
        return;
    }
    for pixel in row.chunks_exact(SAMPLES * sample_bytes) {
        let code = |channel: usize| code(&pixel[channel * sample_bytes..][..sample_bytes]);
        let destination = &mut samples[index * channels..][..channels];
        if gray {
            destination[..3].fill(code(0) * color_scale);
        } else {
            for (channel, sample) in destination[..3].iter_mut().enumerate() {
                *sample = code(channel) * color_scale;
            }
        }
        if alpha {
            destination[3] = code(SAMPLES - 1) * alpha_scale;
        }
        index = index.wrapping_add_signed(step);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exif_orientations_place_stored_pixels_where_they_display() {
        // The stored 3x2 image is [[0, 1, 2], [3, 4, 5]]. Displayed rows follow
        // the EXIF definitions: mirrors, half turn, transpose, quarter turn
        // clockwise, transverse and quarter turn counterclockwise.
        for (orientation, size, displayed) in [
            (1, (3, 2), [0, 1, 2, 3, 4, 5]),
            (2, (3, 2), [2, 1, 0, 5, 4, 3]),
            (3, (3, 2), [5, 4, 3, 2, 1, 0]),
            (4, (3, 2), [3, 4, 5, 0, 1, 2]),
            (5, (2, 3), [0, 3, 1, 4, 2, 5]),
            (6, (2, 3), [3, 0, 4, 1, 5, 2]),
            (7, (2, 3), [5, 2, 4, 1, 3, 0]),
            (8, (2, 3), [2, 5, 1, 4, 0, 3]),
        ] {
            let orientation = Orientation::from_exif(Some(orientation));
            assert_eq!(orientation.oriented_size(3, 2), size, "{orientation:?}");
            let map = orientation.pixel_map(3, 2);
            let mut actual = [0; 6];
            for y in 0..2 {
                // Rows step two pixels at a time, as an Adam7 pass would.
                for start in 0..2 {
                    let (mut index, step) = map.row_start(start, y, 2);
                    for x in (start..3).step_by(2) {
                        actual[index] = y * 3 + x;
                        index = index.wrapping_add_signed(step);
                    }
                }
            }
            assert_eq!(actual, displayed, "{orientation:?}");
        }
        // Values outside 1 to 8 leave the image as stored.
        assert_eq!(
            Orientation::from_exif(Some(9)),
            Orientation::from_exif(None)
        );
    }
}
