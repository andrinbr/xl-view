use std::fs;

use jxl::api::JxlBitstreamInput;

use super::*;
use crate::decode::Rendition;
use crate::decode::pipeline::{estimated_conversion_scratch_bytes, estimated_memory_cost_bytes};
use crate::test_utils::fixture_path;

fn limits() -> DecodeLimits {
    DecodeLimits::from_memory_ceiling_mib(64)
}

fn request(limits: DecodeLimits, maximum_retained_bytes: Option<u64>) -> DecodeRequest<'static> {
    fn hdr() -> Rendition {
        Rendition::Hdr
    }
    DecodeRequest {
        limits,
        maximum_retained_bytes,
        rendition: &hdr,
    }
}

struct ChunkedInput<'a> {
    remaining: &'a [u8],
    reads: usize,
}
impl JxlBitstreamInput for ChunkedInput<'_> {
    fn available_bytes(&mut self) -> std::io::Result<usize> {
        Ok(self.remaining.len())
    }
    fn read(&mut self, buffers: &mut [IoSliceMut<'_>]) -> std::io::Result<usize> {
        self.reads += 1;
        let Some(buffer) = buffers.first_mut() else {
            return Ok(0);
        };
        let count = 7.min(buffer.len()).min(self.remaining.len());
        buffer[..count].copy_from_slice(&self.remaining[..count]);
        self.remaining = &self.remaining[count..];
        Ok(count)
    }
}

#[test]
fn decoder_handles_short_reads_and_rejects_prefetch_before_frame_decoding() {
    let bytes = fs::read(fixture_path("jxl/pattern-srgb.jxl")).unwrap();
    let mut input = ChunkedInput {
        remaining: &bytes,
        reads: 0,
    };
    let decoded = decode_input(&mut input, &request(limits(), None)).unwrap();
    assert_eq!((decoded.width, decoded.height), (1_024, 1_024));
    assert!(input.reads > 1);
    assert_eq!(
        estimated_memory_cost_bytes(decoded.width, decoded.height, 3).unwrap(),
        decoded.memory_cost_bytes as u64
    );
    let mut input = ChunkedInput {
        remaining: &bytes,
        reads: 0,
    };
    assert!(matches!(
        decode_input(&mut input, &request(limits(), Some(1))),
        Err(DecodeError::PrefetchTooLarge { .. })
    ));
    assert!(input.remaining.len() > bytes.len() / 2);
}

#[test]
fn associated_alpha_needs_the_embedded_encoding_and_no_lossy_hdr_signal() {
    use AlphaMode::{Associated, AssociatedXybLinear, AssociatedXybSdr};
    use SourceDynamicRange::{Hlg, Linear, Pq, Sdr};
    // (range, XYB, decoder output in the embedded encoding, mode if supported)
    for (dynamic_range, xyb, in_embedded_encoding, expected) in [
        // Original-profile RGB and grayscale always output their encoding.
        (Sdr, false, true, Some(Associated)),
        (Linear, false, true, Some(Associated)),
        (Pq, false, true, Some(Associated)),
        (Hlg, false, true, Some(Associated)),
        (Sdr, true, true, Some(AssociatedXybSdr)),
        (Linear, true, true, Some(AssociatedXybLinear)),
        (Pq, true, true, None),
        (Hlg, true, true, None),
        // XYB with an ICC profile or non-D65 grayscale outputs linear.
        (Sdr, true, false, None),
        (Linear, true, false, None),
    ] {
        let source = SourceCalibration {
            dynamic_range,
            default_target: true,
            intensity: SourceIntensityTarget::from_jxl_metadata(255.0),
            xyb,
            float_samples: false,
        };
        let case = format!("{dynamic_range:?} xyb={xyb} embedded={in_embedded_encoding}");
        assert_eq!(
            alpha_mode(true, source, in_embedded_encoding).ok(),
            expected,
            "{case}"
        );
        assert_eq!(
            alpha_mode(false, source, in_embedded_encoding).ok(),
            Some(AlphaMode::Straight),
            "{case}"
        );
    }
}

#[test]
fn gain_map_budget_is_what_the_base_image_leaves_of_the_memory_ceiling() {
    use crate::decode::{GainMapSkipReason, GainMapStatus};

    let bytes = fs::read(fixture_path("jxl/pattern-gain-map.jxl")).unwrap();
    let box_type = bytes.windows(4).position(|ty| ty == b"jhgm").unwrap();
    let box_size = u32::from_be_bytes(bytes[box_type - 4..box_type].try_into().unwrap());
    // The box payload, plus three 16-bit samples per gain map pixel.
    let gain_map_bytes = u64::from(box_size - 8) + 1_024 * 1_024 * 3 * 2;
    let base_bytes = estimated_memory_cost_bytes(1_024, 1_024, 3).unwrap()
        + estimated_conversion_scratch_bytes(1_024, 1_024).unwrap();
    let decode = |gain_map_budget: u64| {
        let limits = DecodeLimits {
            memory_ceiling_bytes: usize::try_from(base_bytes + gain_map_budget).unwrap(),
        };
        decode_input(&mut bytes.as_slice(), &request(limits, None)).unwrap()
    };

    let fits = decode(gain_map_bytes);
    assert!(matches!(fits.gain_map, Some(GainMapStatus::Applied { .. })));
    assert!(fits.hdr_source);

    let over_budget = Some(GainMapStatus::NotApplied(GainMapSkipReason::TooLarge));
    // The decoded samples no longer fit.
    let short = decode(gain_map_bytes - 1);
    assert_eq!(short.gain_map, over_budget);
    // The box was read before the base image's size was known. It is
    // discarded once the exact budget is.
    let none = decode(0);
    assert_eq!(none.gain_map, over_budget);
    for fallback in [short, none] {
        assert!(!fallback.hdr_source);
        assert_eq!(fallback.source_peak, SourceIntensityTarget::REFERENCE_WHITE);
        assert_eq!(fallback.memory_cost_bytes, fits.memory_cost_bytes);
    }
}
